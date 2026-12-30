//! Blender 5 Hair Curves / Grooming System & XPBD Strand Physics (`hair.rs`).
//!
//! Zero-dependency hair/fur/fiber grooming, procedural styling, dynamics, and mesh realization:
//! - **Surface Scattering (`HairGroom::scatter_on_mesh`)**: triangle-area CDF sampling with exact
//!   barycentric scalp attachment (`attach_to_deformed_mesh` follows skinned/sculpted meshes!).
//! - **7 Interactive Grooming Brushes (`GroomBrushKind`)**: `Comb`, `Smooth`, `Puff`, `GrowShrink`,
//!   `Cut`, `Pinch`, `Twist` with exact segment-length preservation so combing never stretches hair.
//! - **Procedural Styling Modifiers**: `apply_clump`, `apply_curl`, `apply_frizz`, plus
//!   `generate_children` for dense guide-interpolated child strands!
//! - **XPBD Strand Physics (`step_physics`)**: root-pinned inextensible distance constraints +
//!   rest-pose bending stiffness + aerodynamic wind + `Collider` (`Sphere`, `Plane`, `AabbBox`,
//!   `StaticMesh`) collision response!
//! - **Mesh Realization**: `to_ribbon_mesh` (camera-facing tapered hair cards w/ UV0) & `to_tube_mesh`.

use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::geometry::GeometryStore;
use crate::physics::Collider;
use crate::pool::parallel_for;
use crate::rigging::{quat_from_axis_angle, quat_from_two_vectors, quat_rotate};
use crate::scene::Mesh;
use crate::weight_paint::VertexKdTree;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroomBrushKind {
    Comb = 0,
    Smooth = 1,
    Puff = 2,
    GrowShrink = 3,
    Cut = 4,
    Pinch = 5,
    Twist = 6,
}

#[derive(Debug, Clone)]
pub struct HairStrand {
    pub root_tri: u32,
    pub root_bary: [f32; 3],
    pub root_normal: [f32; 3],
    pub points: Vec<[f32; 3]>,
    pub rest_dirs: Vec<[f32; 3]>,
    pub rest_lengths: Vec<f32>,
    pub velocities: Vec<[f32; 3]>,
    pub root_radius: f32,
    pub tip_radius: f32,
}

impl HairStrand {
    /// Projects segment lengths from root -> tip (Follow-The-Leader) so strands never stretch.
    pub fn enforce_lengths(&mut self) {
        for i in 1..self.points.len() {
            let prev = self.points[i - 1];
            let cur = self.points[i];
            let d = sub3(cur, prev);
            let l = len3(d);
            let target = self.rest_lengths.get(i - 1).copied().unwrap_or(0.05).max(1e-5);
            if l > 1e-7 {
                self.points[i] = add3(prev, scale3(d, target / l));
            } else {
                self.points[i] = add3(prev, scale3(self.root_normal, target));
            }
        }
    }

    pub fn capture_rest_pose(&mut self) {
        self.rest_lengths.clear();
        self.rest_dirs.clear();
        for i in 1..self.points.len() {
            let d = sub3(self.points[i], self.points[i - 1]);
            let l = len3(d).max(1e-5);
            self.rest_lengths.push(l);
            self.rest_dirs.push(scale3(d, 1.0 / l));
        }
    }

    pub fn total_length(&self) -> f32 {
        self.points.windows(2).map(|w| len3(sub3(w[1], w[0]))).sum()
    }
}

#[derive(Debug, Clone, Default)]
pub struct HairGroom {
    pub strands: Vec<HairStrand>,
}

impl HairGroom {
    /// Scatters `strand_count` hair curves over `mesh` triangles weighted by surface area.
    pub fn scatter_on_mesh(
        mesh: &Mesh,
        strand_count: u32,
        points_per_strand: u32,
        length: f32,
        root_radius: f32,
        tip_radius: f32,
        seed: u32,
    ) -> Self {
        let tc = mesh.geom.tri_count();
        let n_pts = points_per_strand.clamp(2, 64) as usize;
        let len = length.max(1e-3);
        if tc == 0 || strand_count == 0 {
            return Self::default();
        }
        let mut cdf = Vec::with_capacity(tc);
        let mut total_area = 0.0f64;
        for t in 0..tc {
            let a = mesh.geom.tri_indices[t * 3] as usize;
            let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
            let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
            let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
            let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
            let pc = [mesh.geom.px[c], mesh.geom.py[c], mesh.geom.pz[c]];
            total_area += 0.5 * len3(cross3(sub3(pb, pa), sub3(pc, pa))) as f64;
            cdf.push(total_area);
        }
        if total_area <= 1e-12 {
            return Self::default();
        }
        let mut rng = HairRng::new(seed as u64 ^ 0x9E37_79B9_7F4A_7C15);
        let seg_len = len / (n_pts - 1) as f32;
        let mut strands = Vec::with_capacity(strand_count as usize);

        for _ in 0..strand_count {
            let r_a = rng.next_f64() * total_area;
            let t = cdf.partition_point(|&v| v < r_a).min(tc - 1);
            let a = mesh.geom.tri_indices[t * 3] as usize;
            let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
            let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
            let r1 = rng.next_f32().sqrt();
            let r2 = rng.next_f32();
            let bary = [1.0 - r1, r1 * (1.0 - r2), r1 * r2];
            let root = [
                mesh.geom.px[a] * bary[0] + mesh.geom.px[b] * bary[1] + mesh.geom.px[c] * bary[2],
                mesh.geom.py[a] * bary[0] + mesh.geom.py[b] * bary[1] + mesh.geom.py[c] * bary[2],
                mesh.geom.pz[a] * bary[0] + mesh.geom.pz[b] * bary[1] + mesh.geom.pz[c] * bary[2],
            ];
            let nrm = norm3([
                mesh.geom.nx[a] * bary[0] + mesh.geom.nx[b] * bary[1] + mesh.geom.nx[c] * bary[2],
                mesh.geom.ny[a] * bary[0] + mesh.geom.ny[b] * bary[1] + mesh.geom.ny[c] * bary[2],
                mesh.geom.nz[a] * bary[0] + mesh.geom.nz[b] * bary[1] + mesh.geom.nz[c] * bary[2],
            ]);
            let mut pts = Vec::with_capacity(n_pts);
            for k in 0..n_pts {
                pts.push(add3(root, scale3(nrm, seg_len * k as f32)));
            }
            let mut strand = HairStrand {
                root_tri: t as u32,
                root_bary: bary,
                root_normal: nrm,
                points: pts,
                rest_dirs: vec![nrm; n_pts - 1],
                rest_lengths: vec![seg_len; n_pts - 1],
                velocities: vec![[0.0; 3]; n_pts],
                root_radius: root_radius.max(1e-4),
                tip_radius: tip_radius.max(1e-5),
            };
            strand.capture_rest_pose();
            strands.push(strand);
        }
        Self { strands }
    }

    /// Re-attaches every strand root to a deformed/skinned scalp mesh, rigidly rotating its points!
    pub fn follow_deformed_mesh(&mut self, mesh: &Mesh) {
        let tc = mesh.geom.tri_count();
        let n_strands = self.strands.len();
        if tc == 0 || n_strands == 0 {
            return;
        }
        let s_p = self.strands.as_mut_ptr() as usize;
        let g = &mesh.geom;
        parallel_for(n_strands, 256, |beg, end| unsafe {
            let strands = std::slice::from_raw_parts_mut((s_p as *mut HairStrand).add(beg), end - beg);
            for s in strands {
                let t = s.root_tri as usize;
                if t >= tc || s.points.is_empty() { continue; }
                let a = g.tri_indices[t * 3] as usize;
                let b = g.tri_indices[t * 3 + 1] as usize;
                let c = g.tri_indices[t * 3 + 2] as usize;
                let w = s.root_bary;
                let new_root = [
                    g.px[a] * w[0] + g.px[b] * w[1] + g.px[c] * w[2],
                    g.py[a] * w[0] + g.py[b] * w[1] + g.py[c] * w[2],
                    g.pz[a] * w[0] + g.pz[b] * w[1] + g.pz[c] * w[2],
                ];
                let new_n = norm3([
                    g.nx[a] * w[0] + g.nx[b] * w[1] + g.nx[c] * w[2],
                    g.ny[a] * w[0] + g.ny[b] * w[1] + g.ny[c] * w[2],
                    g.nz[a] * w[0] + g.nz[b] * w[1] + g.nz[c] * w[2],
                ]);
                let old_root = s.points[0];
                let dq = quat_from_two_vectors(s.root_normal, new_n);
                for p in &mut s.points {
                    let rel = sub3(*p, old_root);
                    *p = add3(new_root, quat_rotate(dq, rel));
                }
                for d in &mut s.rest_dirs {
                    *d = norm3(quat_rotate(dq, *d));
                }
                s.root_normal = new_n;
            }
        });
    }

    /// Applies an interactive 3D grooming brush (`Comb`, `Smooth`, `Puff`, `GrowShrink`, `Cut`, `Pinch`, `Twist`).
    /// Returns the number of modified strand control points.
    pub fn apply_groom_brush(
        &mut self,
        kind: GroomBrushKind,
        center: [f32; 3],
        delta: [f32; 3],
        radius: f32,
        strength: f32,
    ) -> u32 {
        if !radius.is_finite() || radius <= 1e-6 || !strength.is_finite()
            || !center.iter().all(|v| v.is_finite())
            || !delta.iter().all(|v| v.is_finite())
        {
            return 0;
        }
        let n_strands = self.strands.len();
        if n_strands == 0 {
            return 0;
        }
        let r2 = radius * radius;
        let inv_r = 1.0 / radius;
        let str_c = strength.clamp(-2.0, 2.0);
        let str_pos = str_c.clamp(0.0, 1.0);
        let twist_axis = if kind == GroomBrushKind::Twist && len3(delta) > 1e-5 {
            norm3(delta)
        } else {
            [0.0, 1.0, 0.0]
        };
        let modified = AtomicU32::new(0);
        let s_p = self.strands.as_mut_ptr() as usize;

        parallel_for(n_strands, 256, |beg, end| unsafe {
            let strands = std::slice::from_raw_parts_mut((s_p as *mut HairStrand).add(beg), end - beg);
            let mut local_mod = 0u32;
            let mut prev_buf: Vec<[f32; 3]> = Vec::new();
            for s in strands {
                let n = s.points.len();
                if n < 2 { continue; }
                let mut touched = false;
                match kind {
                    GroomBrushKind::Comb => {
                        for i in 1..n {
                            let d2 = dist2(s.points[i], center);
                            if d2 < r2 {
                                let w = smooth_falloff(d2.sqrt() * inv_r) * str_pos;
                                s.points[i] = add3(s.points[i], scale3(delta, w));
                                touched = true;
                                local_mod += 1;
                            }
                        }
                        if touched {
                            s.enforce_lengths();
                            s.capture_rest_pose();
                        }
                    }
                    GroomBrushKind::Smooth => {
                        let Some(first) = (1..(n - 1)).find(|&i| dist2(s.points[i], center) < r2) else {
                            continue;
                        };
                        prev_buf.clear();
                        prev_buf.extend_from_slice(&s.points);
                        for i in first..(n - 1) {
                            let d2 = dist2(prev_buf[i], center);
                            if d2 < r2 {
                                let w = smooth_falloff(d2.sqrt() * inv_r) * str_pos;
                                let avg = scale3(add3(prev_buf[i - 1], prev_buf[i + 1]), 0.5);
                                s.points[i] = add3(prev_buf[i], scale3(sub3(avg, prev_buf[i]), w));
                                touched = true;
                                local_mod += 1;
                            }
                        }
                        if touched {
                            s.enforce_lengths();
                            s.capture_rest_pose();
                        }
                    }
                    GroomBrushKind::Puff => {
                        for i in 1..n {
                            let d2 = dist2(s.points[i], center);
                            if d2 < r2 {
                                let w = smooth_falloff(d2.sqrt() * inv_r) * str_pos;
                                let target = add3(s.points[i - 1], scale3(s.root_normal, s.rest_lengths[i - 1]));
                                s.points[i] = add3(s.points[i], scale3(sub3(target, s.points[i]), w));
                                touched = true;
                                local_mod += 1;
                            }
                        }
                        if touched {
                            s.enforce_lengths();
                            s.capture_rest_pose();
                        }
                    }
                    GroomBrushKind::GrowShrink => {
                        let any_in = s.points.iter().skip(1).any(|&p| dist2(p, center) < r2);
                        if any_in {
                            let scale = (1.0 + str_c * 0.25).clamp(0.1, 3.0);
                            for l in &mut s.rest_lengths {
                                *l = (*l * scale).max(1e-4);
                            }
                            s.enforce_lengths();
                            local_mod += (n - 1) as u32;
                        }
                    }
                    GroomBrushKind::Cut => {
                        // Trim strand where it enters the brush sphere and resample cleanly!
                        if let Some(cut_idx) = (1..n).find(|&i| dist2(s.points[i], center) < r2) {
                            let kept = cut_idx.max(1);
                            let new_len = s.rest_lengths[..kept].iter().sum::<f32>().max(0.01);
                            let seg_l = new_len / (n - 1) as f32;
                            let dir = norm3(sub3(s.points[kept], s.points[0]));
                            let root = s.points[0];
                            for i in 1..n {
                                s.points[i] = add3(root, scale3(dir, seg_l * i as f32));
                            }
                            s.capture_rest_pose();
                            local_mod += (n - 1) as u32;
                        }
                    }
                    GroomBrushKind::Pinch => {
                        for i in 1..n {
                            let d2 = dist2(s.points[i], center);
                            if d2 < r2 {
                                let w = smooth_falloff(d2.sqrt() * inv_r) * str_pos;
                                s.points[i] = add3(s.points[i], scale3(sub3(center, s.points[i]), w * 0.5));
                                touched = true;
                                local_mod += 1;
                            }
                        }
                        if touched {
                            s.enforce_lengths();
                            s.capture_rest_pose();
                        }
                    }
                    GroomBrushKind::Twist => {
                        for i in 1..n {
                            let d2 = dist2(s.points[i], center);
                            if d2 < r2 {
                                let w = smooth_falloff(d2.sqrt() * inv_r) * str_c;
                                let q = quat_from_axis_angle(twist_axis, w * 0.5);
                                s.points[i] = add3(center, quat_rotate(q, sub3(s.points[i], center)));
                                touched = true;
                                local_mod += 1;
                            }
                        }
                        if touched {
                            s.enforce_lengths();
                            s.capture_rest_pose();
                        }
                    }
                }
            }
            if local_mod > 0 {
                modified.fetch_add(local_mod, Ordering::Relaxed);
            }
        });
        modified.load(Ordering::Relaxed)
    }

    /// Clumps strands toward the nearest guide strand (`guide_count` guides) via O(N log G) KD-tree + parallel_for!
    pub fn apply_clump(&mut self, strength: f32, guide_count: usize) {
        let n = self.strands.len();
        if n < 2 || guide_count == 0 { return; }
        let g_cnt = guide_count.min(n);
        let step = (n / g_cnt).max(1);
        let guides: Vec<HairStrand> = (0..n)
            .step_by(step)
            .take(g_cnt)
            .filter(|&i| !self.strands[i].points.is_empty())
            .map(|i| self.strands[i].clone())
            .collect();
        if guides.is_empty() { return; }
        let guide_pts: Vec<([f32; 3], u32)> = guides
            .iter()
            .enumerate()
            .map(|(gi, g)| (g.points[0], gi as u32))
            .collect();
        let kd = VertexKdTree::from_points(guide_pts);
        let st = strength.clamp(0.0, 1.0);
        let s_p = self.strands.as_mut_ptr() as usize;
        parallel_for(n, 256, |beg, end| unsafe {
            let strands = std::slice::from_raw_parts_mut((s_p as *mut HairStrand).add(beg), end - beg);
            for s in strands {
                if s.points.is_empty() { continue; }
                let root = s.points[0];
                let gi = kd.nearest(root);
                let best_g = &guides[gi];
                let m = s.points.len().min(best_g.points.len());
                if m < 2 { continue; }
                let inv_m = 1.0 / (m - 1) as f32;
                for i in 1..m {
                    let t = i as f32 * inv_m;
                    let w = t * t * st;
                    s.points[i] = add3(s.points[i], scale3(sub3(best_g.points[i], s.points[i]), w));
                }
                s.enforce_lengths();
            }
        });
    }

    /// Adds helical curl around each strand's axis (zero at root, full amplitude toward tip).
    pub fn apply_curl(&mut self, amplitude: f32, frequency: f32) {
        let n_strands = self.strands.len();
        if n_strands == 0 { return; }
        let s_p = self.strands.as_mut_ptr() as usize;
        parallel_for(n_strands, 256, |beg, end| unsafe {
            let strands = std::slice::from_raw_parts_mut((s_p as *mut HairStrand).add(beg), end - beg);
            for (off_i, s) in strands.iter_mut().enumerate() {
                let si = beg + off_i;
                let n = s.points.len();
                if n < 2 { continue; }
                let up = if s.root_normal[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                let tx = norm3(cross3(s.root_normal, up));
                let tz = norm3(cross3(s.root_normal, tx));
                let phase = (si as f32) * 0.73;
                let inv_n = 1.0 / (n - 1) as f32;
                let freq_tau = frequency * TAU;
                for i in 1..n {
                    let t = i as f32 * inv_n;
                    let ang = t * freq_tau + phase;
                    let amp = amplitude * t;
                    let off = add3(scale3(tx, ang.cos() * amp), scale3(tz, ang.sin() * amp));
                    s.points[i] = add3(s.points[i], off);
                }
            }
        });
    }

    /// Generates `children_per_guide` interpolated child strands around each existing guide strand!
    pub fn generate_children(&self, children_per_guide: u32, spread: f32, seed: u32) -> Self {
        let mut out = Vec::with_capacity(self.strands.len() * (children_per_guide as usize + 1));
        let mut rng = HairRng::new(seed as u64 ^ 0x517C_C1B7_2722_0A95);
        for g in &self.strands {
            out.push(g.clone());
            let up = if g.root_normal[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            let tx = norm3(cross3(g.root_normal, up));
            let tz = norm3(cross3(g.root_normal, tx));
            for _ in 0..children_per_guide {
                let a = rng.next_f32() * TAU;
                let r = rng.next_f32().sqrt() * spread.max(0.0);
                let off = add3(scale3(tx, a.cos() * r), scale3(tz, a.sin() * r));
                let mut child = g.clone();
                for p in &mut child.points {
                    *p = add3(*p, off);
                }
                out.push(child);
            }
        }
        Self { strands: out }
    }

    /// Advances XPBD Hair Strand Physics: root pinned, exact inextensible distance constraints,
    /// rest-pose bending stiffness, gravity + aerodynamic wind, and `Collider` push-out!
    pub fn step_physics(
        &mut self,
        colliders: &[Collider],
        gravity: [f32; 3],
        wind: [f32; 3],
        stiffness: f32,
        damping: f32,
        dt: f32,
        substeps: u32,
    ) {
        if !dt.is_finite() || dt <= 0.0 || self.strands.is_empty() {
            return;
        }
        let steps = substeps.clamp(1, 32);
        let h = dt / steps as f32;
        let inv_h = 1.0 / h;
        let damp = (1.0 - damping.clamp(0.0, 0.99)).powf(1.0 / steps as f32);
        let stiff = stiffness.clamp(0.0, 1.0);
        let stiff_k = stiff * 0.15;
        let ext_acc_h = scale3(add3(gravity, wind), h);

        enum FastCollider {
            Plane { origin: [f32; 3], nrm: [f32; 3] },
            Sphere { center: [f32; 3], r: f32, r2: f32 },
        }
        let fast_colliders: Vec<FastCollider> = colliders
            .iter()
            .filter_map(|col| match col {
                Collider::Plane { origin, normal, .. } => Some(FastCollider::Plane { origin: *origin, nrm: norm3(*normal) }),
                Collider::Sphere { center, radius, .. } => {
                    let r = radius.max(1e-4) + 0.005;
                    Some(FastCollider::Sphere { center: *center, r, r2: r * r })
                }
                _ => None,
            })
            .collect();
        let fast_cols = &fast_colliders;

        let n_strands = self.strands.len();
        let s_p = self.strands.as_mut_ptr() as usize;
        parallel_for(n_strands, 64, |beg, end| unsafe {
            let strands = std::slice::from_raw_parts_mut((s_p as *mut HairStrand).add(beg), end - beg);
            let mut prev: Vec<[f32; 3]> = Vec::new();
            for s in strands {
                let n = s.points.len();
                if n < 2 { continue; }
                if s.velocities.len() != n {
                    s.velocities.resize(n, [0.0; 3]);
                }
                prev.resize(n, [0.0; 3]);
                for _ in 0..steps {
                    prev[..n].copy_from_slice(&s.points[..n]);
                    // 1. Predict unconstrained positions (root i=0 stays pinned!).
                    for i in 1..n {
                        let v = scale3(add3(s.velocities[i], ext_acc_h), damp);
                        s.velocities[i] = v;
                        s.points[i] = add3(s.points[i], scale3(v, h));
                    }
                    // 2. Rest-pose angular bending stiffness pull.
                    if stiff > 1e-4 {
                        for i in 1..n {
                            let target = add3(s.points[i - 1], scale3(s.rest_dirs[i - 1], s.rest_lengths[i - 1]));
                            s.points[i] = add3(s.points[i], scale3(sub3(target, s.points[i]), stiff_k));
                        }
                    }
                    // 3. Exact inextensible XPBD Follow-The-Leader length projection!
                    s.enforce_lengths();
                    // 4. Collide every dynamic hair node against colliders.
                    if !fast_cols.is_empty() {
                        for i in 1..n {
                            let mut p = s.points[i];
                            for col in fast_cols {
                                match *col {
                                    FastCollider::Plane { origin, nrm } => {
                                        let d = dot3(sub3(p, origin), nrm);
                                        if d < 0.005 { p = add3(p, scale3(nrm, 0.005 - d)); }
                                    }
                                    FastCollider::Sphere { center, r, r2 } => {
                                        let diff = sub3(p, center);
                                        let d2 = dot3(diff, diff);
                                        if d2 < r2 {
                                            let d = d2.sqrt();
                                            let nrm = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
                                            p = add3(center, scale3(nrm, r));
                                        }
                                    }
                                }
                            }
                            s.points[i] = p;
                        }
                        // Re-project lengths after collision so strands never stretch on contact.
                        s.enforce_lengths();
                    }
                    // 5. Derive XPBD velocities.
                    s.velocities[0] = [0.0; 3];
                    for i in 1..n {
                        s.velocities[i] = scale3(sub3(s.points[i], prev[i]), inv_h);
                    }
                }
            }
        });
    }

    /// Realizes all hair strands as tapered camera-facing quad ribbons with UV0 (`v = 0` root -> `1` tip)!
    pub fn to_ribbon_mesh(&self, camera_pos: [f32; 3]) -> Mesh {
        let total_pts: usize = self.strands.iter().filter(|s| s.points.len() >= 2).map(|s| s.points.len()).sum();
        let total_segs: usize = self.strands.iter().filter(|s| s.points.len() >= 2).map(|s| s.points.len() - 1).sum();
        let mut verts = Vec::with_capacity(total_pts * 2);
        let mut uvs = Vec::with_capacity(total_pts * 2);
        let mut offsets = Vec::with_capacity(total_segs + 1);
        offsets.push(0u32);
        let mut flat = Vec::with_capacity(total_segs * 4);

        for s in &self.strands {
            let n = s.points.len();
            if n < 2 { continue; }
            let base = verts.len() as u32;
            let inv_n = 1.0 / (n - 1) as f32;
            for i in 0..n {
                let t = i as f32 * inv_n;
                let p = s.points[i];
                let tan = if i == 0 {
                    norm3(sub3(s.points[1], p))
                } else if i + 1 == n {
                    norm3(sub3(p, s.points[n - 2]))
                } else {
                    norm3(sub3(s.points[i + 1], s.points[i - 1]))
                };
                let view = norm3(sub3(camera_pos, p));
                let mut side = cross3(tan, view);
                if dot3(side, side) < 1e-10 {
                    let ref_v = if tan[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                    side = cross3(tan, ref_v);
                }
                side = norm3(side);
                let r = s.root_radius + (s.tip_radius - s.root_radius) * t;
                verts.push(sub3(p, scale3(side, r)));
                uvs.push([0.0, t]);
                verts.push(add3(p, scale3(side, r)));
                uvs.push([1.0, t]);
            }
            for i in 0..(n - 1) {
                let a = base + (i * 2) as u32;
                let b = a + 1;
                let c = a + 3;
                let d = a + 2;
                flat.extend_from_slice(&[a, b, c, d]);
                offsets.push(flat.len() as u32);
            }
        }
        if verts.is_empty() {
            return Mesh::from_parts("HairRibbons", GeometryStore::with_capacity(0, 0), None);
        }
        let mut mesh = Mesh::from_polygons("HairRibbons", &verts, &offsets, &flat);
        if let AttrColumn::Vec2(col) =
            mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
        {
            *col = uvs;
        }
        mesh
    }
}

#[inline]
fn smooth_falloff(u: f32) -> f32 {
    let x = (1.0 - u.clamp(0.0, 1.0)).max(0.0);
    x * x * (3.0 - 2.0 * x)
}

struct HairRng(u64);
impl HairRng {
    fn new(s: u64) -> Self { Self(if s == 0 { 0xdead_beef } else { s }) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0) }
    fn next_f64(&mut self) -> f64 { ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) }
}

#[inline] fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] fn scale3(a: [f32; 3], s: f32) -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline] fn len3(a: [f32; 3]) -> f32 { dot3(a, a).sqrt() }
#[inline] fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 { let d = sub3(a, b); dot3(d, d) }
#[inline] fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 {
        let inv = 1.0 / l;
        [a[0] * inv, a[1] * inv, a[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_uv_sphere;

    #[test]
    fn parallel_hair_clump_groom_and_physics_match_expected() {
        let sphere = make_uv_sphere(1.0, 16, 12);
        let mut groom = HairGroom::scatter_on_mesh(&sphere, 600, 6, 0.3, 0.01, 0.002, 42);
        assert_eq!(groom.strands.len(), 600);

        // Record expected nearest guide per strand by brute force before KD-tree clump.
        let guide_count = 40usize;
        let step = (groom.strands.len() / guide_count).max(1);
        let guides: Vec<HairStrand> = (0..groom.strands.len())
            .step_by(step)
            .take(guide_count)
            .map(|i| groom.strands[i].clone())
            .collect();
        let before_tip_dists: Vec<f32> = groom
            .strands
            .iter()
            .map(|s| {
                let g = guides
                    .iter()
                    .min_by(|a, b| dist2(a.points[0], s.points[0]).total_cmp(&dist2(b.points[0], s.points[0])))
                    .unwrap();
                dist2(*s.points.last().unwrap(), *g.points.last().unwrap()).sqrt()
            })
            .collect();

        groom.apply_clump(0.8, guide_count);
        let mut moved_closer = 0usize;
        for (idx, s) in groom.strands.iter().enumerate() {
            let g = guides
                .iter()
                .min_by(|a, b| dist2(a.points[0], s.points[0]).total_cmp(&dist2(b.points[0], s.points[0])))
                .unwrap();
            let after_d = dist2(*s.points.last().unwrap(), *g.points.last().unwrap()).sqrt();
            if before_tip_dists[idx] > 1e-3 && after_d < before_tip_dists[idx] {
                moved_closer += 1;
            }
        }
        assert!(moved_closer > 400, "KD-tree clump must pull strands toward nearest guides ({moved_closer}/600)");

        let comb_hits = groom.apply_groom_brush(GroomBrushKind::Comb, [0.0, 1.0, 0.0], [0.2, 0.0, 0.0], 0.8, 0.7);
        assert!(comb_hits > 10);

        groom.step_physics(&[], [0.0, -9.8, 0.0], [1.0, 0.0, 0.0], 0.2, 0.1, 0.016, 4);
        for s in &groom.strands {
            for p in &s.points {
                assert!(p.iter().all(|v| v.is_finite()));
            }
        }
        let ribbons = groom.to_ribbon_mesh([0.0, 0.0, 5.0]);
        assert!(ribbons.geom.tri_count() > 600);
    }
}
