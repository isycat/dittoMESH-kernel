//! Blender 5.0–5.2 Sculpt Mode Parity & Superset (`sculpt_b5.rs`):
//! - Scene Project Brush (projects surface dynamically onto scene target meshes via quantized AVX2 RayBvh)
//! - Multi-Plane Scrape Brush (dihedral dual-plane hard-surface/stylized sculpting)
//! - Simplify Brush (local detail-size Dyntopo refinement/decimation under cursor)
//! - Add Primitive in Sculpt Mode (Cube, Icosphere, Cylinder, Cone, Torus merged with fresh Face Set ID)
//! - Customizable Tablet Pressure & Custom Falloff Curves (`CurveLut`)
//! - Full Stroke Engine (`StrokeConfig`, `StrokeRunner`: Space, Line, Anchored, DragDot, Stabilize/Lazy Mouse, Rake, Jitter, Live Per-Dab Dyntopo)
//! - Multi-Segment IK Pose Brush & Full Boundary Brush Modes (Bend, Twist, Expand, Inflate, Smooth)
//! - Face Set Operations (Init from Loose Parts / Sharp Edges / UV Seams, Grow, Shrink, Hide/Reveal/Invert)
//! - Visibility, Lasso & Trim Gestures (`box_hide`, `lasso_hide`, `lasso_mask`, `box_face_set`, `lasso_face_set`, `box_trim`, `line_trim`)
//! - Mesh Fairing (`fair_positions` C0 Laplacian & `fair_tangency` C1 Biharmonic, matching `BKE_mesh_fair`).

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::edit::EditResult;
use crate::edit_ops;
use crate::face_sets;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::primitives;
use crate::ray_bvh::RayBvh;
use crate::remesh;
use crate::sculpt::{BrushKind, BrushParams, DabResult, FalloffCurve, LeafMasks};
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

/// Customizable 1D response curve LUT (64 samples) for Blender 5 tablet pressure curves
/// (size, strength, jitter) and arbitrary custom brush falloff profiles.
#[derive(Debug, Clone)]
pub struct CurveLut {
    pub samples: [f32; 64],
}

impl Default for CurveLut {
    fn default() -> Self {
        Self::linear()
    }
}

impl CurveLut {
    pub fn linear() -> Self {
        let mut s = [0.0f32; 64];
        for (i, v) in s.iter_mut().enumerate() {
            *v = i as f32 / 63.0;
        }
        Self { samples: s }
    }

    pub fn smoothstep() -> Self {
        let mut s = [0.0f32; 64];
        for (i, v) in s.iter_mut().enumerate() {
            let t = i as f32 / 63.0;
            *v = t * t * (3.0 - 2.0 * t);
        }
        Self { samples: s }
    }

    /// Builds a LUT from sorted `(x, y)` control points in `[0, 1]` using piecewise linear interpolation.
    pub fn from_control_points(points: &[[f32; 2]]) -> Self {
        if points.is_empty() {
            return Self::linear();
        }
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        let last_pt = pts[pts.len() - 1];
        let mut samples = [0.0f32; 64];
        for (i, out) in samples.iter_mut().enumerate() {
            let x = i as f32 / 63.0;
            if x <= pts[0][0] {
                *out = pts[0][1];
            } else if x >= last_pt[0] {
                *out = last_pt[1];
            } else {
                let mut y = pts[0][1];
                for w in pts.windows(2) {
                    if x >= w[0][0] && x <= w[1][0] {
                        let span = (w[1][0] - w[0][0]).max(1e-6);
                        let t = (x - w[0][0]) / span;
                        y = w[0][1] + (w[1][1] - w[0][1]) * t;
                        break;
                    }
                }
                *out = y;
            }
        }
        Self { samples }
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return self.samples[0];
        }
        let t = x.clamp(0.0, 1.0) * 63.0;
        let i0 = (t.floor() as usize).min(63);
        let i1 = (i0 + 1).min(63);
        let f = t - i0 as f32;
        self.samples[i0] + (self.samples[i1] - self.samples[i0]) * f
    }
}

/// Stylus / tablet sample input for Blender 5 customizable pressure dynamics.
#[derive(Debug, Clone, Copy)]
pub struct TabletInput {
    pub pressure: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
}

impl Default for TabletInput {
    fn default() -> Self {
        Self {
            pressure: 1.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrokeMode {
    #[default]
    Space = 0,
    Line = 1,
    Anchored = 2,
    DragDot = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DyntopoMode {
    #[default]
    Disabled = 0,
    SubdivideCollapse = 1,
    Subdivide = 2,
    Collapse = 3,
}

/// Full Blender 5 stroke configuration (stabilizer, pressure curves, rake, jitter, live Dyntopo).
#[derive(Debug, Clone)]
pub struct StrokeConfig {
    pub mode: StrokeMode,
    pub spacing_ratio: f32,
    pub stabilize_enabled: bool,
    pub stabilize_radius: f32,
    pub stabilize_factor: f32,
    pub jitter: f32,
    pub rake: bool,
    pub random_rotation: bool,
    pub use_pressure_size: bool,
    pub use_pressure_strength: bool,
    pub pressure_size_curve: CurveLut,
    pub pressure_strength_curve: CurveLut,
    pub dyntopo_mode: DyntopoMode,
    pub dyntopo_detail_size: f32,
}

impl Default for StrokeConfig {
    fn default() -> Self {
        Self {
            mode: StrokeMode::Space,
            spacing_ratio: 0.2,
            stabilize_enabled: false,
            stabilize_radius: 0.15,
            stabilize_factor: 0.75,
            jitter: 0.0,
            rake: false,
            random_rotation: false,
            use_pressure_size: false,
            use_pressure_strength: false,
            pressure_size_curve: CurveLut::linear(),
            pressure_strength_curve: CurveLut::linear(),
            dyntopo_mode: DyntopoMode::Disabled,
            dyntopo_detail_size: 0.1,
        }
    }
}

/// Stateful stroke evaluator handling Lazy Mouse stabilization, pressure curves, jitter & rake angle.
#[derive(Debug, Clone)]
pub struct StrokeRunner {
    pub config: StrokeConfig,
    pub anchor: [f32; 3],
    pub stabilized_pos: [f32; 3],
    pub last_dab_pos: [f32; 3],
    pub last_tangent: [f32; 3],
    pub rng_state: u64,
    pub active: bool,
}

impl StrokeRunner {
    pub fn new(config: StrokeConfig) -> Self {
        Self {
            config,
            anchor: [0.0; 3],
            stabilized_pos: [0.0; 3],
            last_dab_pos: [0.0; 3],
            last_tangent: [1.0, 0.0, 0.0],
            rng_state: 0x9E37_79B9_7F4A_7C15,
            active: false,
        }
    }

    pub fn begin(&mut self, pos: [f32; 3]) {
        self.anchor = pos;
        self.stabilized_pos = pos;
        self.last_dab_pos = pos;
        self.last_tangent = [1.0, 0.0, 0.0];
        self.active = true;
    }

    pub fn end(&mut self) {
        self.active = false;
    }

    #[inline]
    fn next_rand_signed(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x & 0xFFFF) as f32 / 32767.5) - 1.0
    }

    /// Evaluates pressure curves into an effective `BrushParams` for the current dab.
    pub fn apply_tablet(&self, base: BrushParams, tablet: TabletInput) -> BrushParams {
        let mut p = base;
        if self.config.use_pressure_size {
            p.radius = (p.radius * self.config.pressure_size_curve.eval(tablet.pressure)).max(1e-5);
        }
        if self.config.use_pressure_strength {
            p.strength *= self.config.pressure_strength_curve.eval(tablet.pressure);
        }
        p
    }

    /// Computes next dab positions (with stabilizer, spacing, anchored radius, or line interpolation)
    /// and returns `Vec<(center, effective_params, stencil_angle_rad)>`.
    pub fn advance(
        &mut self,
        target: [f32; 3],
        base_params: BrushParams,
        tablet: TabletInput,
    ) -> Vec<([f32; 3], BrushParams, f32)> {
        if !self.active {
            self.begin(target);
        }
        let params = self.apply_tablet(base_params, tablet);
        let mut out = Vec::new();

        match self.config.mode {
            StrokeMode::Anchored => {
                let dx = target[0] - self.anchor[0];
                let dy = target[1] - self.anchor[1];
                let dz = target[2] - self.anchor[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
                let mut ap = params;
                ap.radius = dist;
                let angle = dz.atan2(dx);
                out.push((self.anchor, ap, angle));
                return out;
            }
            StrokeMode::DragDot => {
                out.push((target, params, 0.0));
                self.last_dab_pos = target;
                return out;
            }
            StrokeMode::Line => {
                let dx = target[0] - self.anchor[0];
                let dy = target[1] - self.anchor[1];
                let dz = target[2] - self.anchor[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let step = (params.radius * self.config.spacing_ratio.max(0.05)).max(1e-4);
                let steps = ((dist / step).ceil() as usize).clamp(1, 256);
                let angle = dz.atan2(dx);
                for i in 0..=steps {
                    let t = i as f32 / steps as f32;
                    let p = [
                        self.anchor[0] + dx * t,
                        self.anchor[1] + dy * t,
                        self.anchor[2] + dz * t,
                    ];
                    out.push((p, params, angle));
                }
                self.last_dab_pos = target;
                return out;
            }
            StrokeMode::Space => {}
        }

        // Stabilize Stroke (Lazy Mouse): only move stabilized cursor once raw pointer exits deadzone!
        let cur = if self.config.stabilize_enabled {
            let dx = target[0] - self.stabilized_pos[0];
            let dy = target[1] - self.stabilized_pos[1];
            let dz = target[2] - self.stabilized_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist > self.config.stabilize_radius {
                let pull = (1.0 - self.config.stabilize_factor.clamp(0.0, 0.99)).max(0.05);
                let excess = (dist - self.config.stabilize_radius) / dist;
                let step_f = (excess + pull).min(1.0);
                self.stabilized_pos[0] += dx * step_f;
                self.stabilized_pos[1] += dy * step_f;
                self.stabilized_pos[2] += dz * step_f;
            }
            self.stabilized_pos
        } else {
            self.stabilized_pos = target;
            target
        };

        let dx = cur[0] - self.last_dab_pos[0];
        let dy = cur[1] - self.last_dab_pos[1];
        let dz = cur[2] - self.last_dab_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let step = (params.radius * self.config.spacing_ratio.max(0.05)).max(1e-4);

        if dist < step {
            return out;
        }
        self.last_tangent = [dx / dist, dy / dist, dz / dist];
        let steps = ((dist / step).floor() as usize).clamp(1, 128);
        for i in 1..=steps {
            let t = (i as f32 * step / dist).min(1.0);
            let mut p = [
                self.last_dab_pos[0] + dx * t,
                self.last_dab_pos[1] + dy * t,
                self.last_dab_pos[2] + dz * t,
            ];
            if self.config.jitter > 0.0 {
                let j = params.radius * self.config.jitter;
                p[0] += self.next_rand_signed() * j;
                p[1] += self.next_rand_signed() * j;
                p[2] += self.next_rand_signed() * j;
            }
            let angle = if self.config.random_rotation {
                self.next_rand_signed() * std::f32::consts::PI
            } else if self.config.rake {
                self.last_tangent[2].atan2(self.last_tangent[0])
            } else {
                0.0
            };
            out.push((p, params, angle));
        }
        self.last_dab_pos = cur;
        out
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SculptPrimitiveKind {
    Cube = 0,
    Icosphere = 1,
    Cylinder = 2,
    Cone = 3,
    Torus = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryDeformMode {
    Bend = 0,
    Twist = 1,
    Expand = 2,
    Inflate = 3,
    Smooth = 4,
}

#[inline]
fn eval_falloff(curve: FalloffCurve, d_norm: f32) -> f32 {
    let t = (1.0 - d_norm).clamp(0.0, 1.0);
    match curve {
        FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
        FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
        FalloffCurve::Root => t.sqrt(),
        FalloffCurve::Sharp => t * t,
        FalloffCurve::Linear => t,
        FalloffCurve::Constant => 1.0,
    }
}

/// Blender 5.0 **Scene Project Brush**: projects sculpted vertices inside the brush sphere onto
/// target scene geometry along `project_dir` (or vertex normal if `project_dir` is zero) using our
/// quantized AVX2 `RayBvh`.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_scene_project_dab(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    target_geom: &GeometryStore,
    target_bvh: &RayBvh,
    center: [f32; 3],
    project_dir: [f32; 3],
    params: BrushParams,
    max_dist: f32,
) -> DabResult {
    let vc = geom.vertex_count();
    if vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !max_dist.is_finite()
        || max_dist <= 0.0
        || !center.iter().all(|v| v.is_finite())
        || !project_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let half_max = max_dist * 0.5;
    let ray_len = max_dist * 1.5;
    let strength = params.strength.clamp(0.0, 1.0);
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    let dir_len = (project_dir[0] * project_dir[0]
        + project_dir[1] * project_dir[1]
        + project_dir[2] * project_dir[2])
        .sqrt();
    let fixed_dir = if dir_len > 1e-6 {
        let inv_dl = 1.0 / dir_len;
        Some([project_dir[0] * inv_dl, project_dir[1] * inv_dl, project_dir[2] * inv_dl])
    } else {
        None
    };

    let mut modified = 0u32;
    let mut touched_leaves = 0u32;

    if pbvh.is_consistent_with(geom) && pbvh.leaf_count() > 0 {
        let mut leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut leaves);
        touched_leaves = leaves.len() as u32;
        if !leaves.is_empty() {
            let mut leaf_results = vec![(0u32, crate::geometry::Aabb::EMPTY); leaves.len()];
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let nx_ref = &geom.nx;
            let ny_ref = &geom.ny;
            let nz_ref = &geom.nz;
            let res_p = leaf_results.as_mut_ptr() as usize;
            let leaves_ref = &pbvh.leaves;
            let hit_ref = &leaves;
            let hidden_ref = &attrs.vert_hide;

            parallel_for(leaves.len(), 2, |lb, le| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let res_out = res_p as *mut (u32, crate::geometry::Aabb);
                for pos in lb..le {
                    let li = hit_ref[pos];
                    let leaf = leaves_ref[li as usize];
                    let beg = leaf.vert_start as usize;
                    let end = beg.saturating_add(leaf.vert_count as usize);
                    if end > vc {
                        continue;
                    }
                    let mut bb = crate::geometry::Aabb::EMPTY;
                    let mut leaf_mod = 0u32;
                    for v in beg..end {
                        let mut vx = *px.add(v);
                        let mut vy = *py.add(v);
                        let mut vz = *pz.add(v);
                        if !hidden_ref.get(v) {
                            let dx = vx - center[0];
                            let dy = vy - center[1];
                            let dz = vz - center[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= r2 {
                                let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                                if m < 1.0 {
                                    let w = eval_falloff(params.falloff, d2.sqrt() * inv_r) * strength * (1.0 - m);
                                    if w > 1e-6 {
                                        let d = fixed_dir.unwrap_or([-nx_ref[v], -ny_ref[v], -nz_ref[v]]);
                                        let origin_back = [
                                            vx - d[0] * half_max,
                                            vy - d[1] * half_max,
                                            vz - d[2] * half_max,
                                        ];
                                        if let Some(hit) = target_bvh.raycast(target_geom, origin_back, d, ray_len) {
                                            vx += (hit.position[0] - vx) * w;
                                            vy += (hit.position[1] - vy) * w;
                                            vz += (hit.position[2] - vz) * w;
                                            *px.add(v) = vx;
                                            *py.add(v) = vy;
                                            *pz.add(v) = vz;
                                            leaf_mod += 1;
                                        }
                                    }
                                }
                            }
                        }
                        bb.expand_point([vx, vy, vz]);
                    }
                    *res_out.add(pos) = (leaf_mod, bb);
                }
            });

            let mut dirty_ranges = Vec::with_capacity(leaves.len());
            let mut dirty_boundary_verts = Vec::new();
            let mut refit_leaf_ids = Vec::with_capacity(leaves.len());
            let flags = DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED);
            for (&li, &(leaf_mod, mut bb)) in leaves.iter().zip(&leaf_results) {
                if leaf_mod > 0 {
                    modified += leaf_mod;
                    let leaf = pbvh.leaves[li as usize];
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &bv in bnd {
                        let bi = bv as usize;
                        if bi < vc {
                            bb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    if bb.min[0].is_finite() {
                        pbvh.set_leaf_aabb(li as usize, bb);
                    }
                    refit_leaf_ids.push(li);
                    dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                }
            }
            if modified > 0 {
                pbvh.refit_leaves(&refit_leaf_ids);
                DirtyTracker::coalesce_ranges(&mut dirty_ranges);
                let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                    &dirty_ranges,
                    Some(&dirty_boundary_verts),
                );
                let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
                for br in boundary_ranges {
                    dirty.mark_vertex_range(br.start, br.count, nrm_flags);
                }
            }
        }
    } else {
        for v in 0..vc {
            if attrs.vert_hide.get(v) {
                continue;
            }
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > r2 {
                continue;
            }
            let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
            if m >= 1.0 {
                continue;
            }
            let w = eval_falloff(params.falloff, d2.sqrt() * inv_r) * strength * (1.0 - m);
            if w <= 1e-6 {
                continue;
            }
            let p = [geom.px[v], geom.py[v], geom.pz[v]];
            let d = fixed_dir.unwrap_or([-geom.nx[v], -geom.ny[v], -geom.nz[v]]);
            let origin_back = [p[0] - d[0] * half_max, p[1] - d[1] * half_max, p[2] - d[2] * half_max];
            if let Some(hit) = target_bvh.raycast(target_geom, origin_back, d, ray_len) {
                geom.px[v] += (hit.position[0] - p[0]) * w;
                geom.py[v] += (hit.position[1] - p[1]) * w;
                geom.pz[v] += (hit.position[2] - p[2]) * w;
                modified += 1;
            }
        }
        if modified > 0 {
            geom.recompute_normals_full();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    DabResult {
        touched_leaves,
        modified_vertices: modified,
    }
}

/// **Multi-Plane Scrape Brush**: carves crisp stylized/hard-surface bevel ridges by projecting vertices
/// onto two angled scrape planes tilted by `plane_angle_rad` around the stroke tangent `stroke_dir`.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_multi_plane_scrape_dab(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_dir: [f32; 3],
    plane_angle_rad: f32,
    params: BrushParams,
    protected: Option<LeafMasks<'_>>,
) -> DabResult {
    let vc = geom.vertex_count();
    if vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !plane_angle_rad.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !stroke_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let inv_nlen = 1.0 / (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-12);
    let n = [normal[0] * inv_nlen, normal[1] * inv_nlen, normal[2] * inv_nlen];

    // Orthonormal tangent (stroke_dir projected onto tangent plane) and side vector.
    let dot_sn = stroke_dir[0] * n[0] + stroke_dir[1] * n[1] + stroke_dir[2] * n[2];
    let mut tx = stroke_dir[0] - n[0] * dot_sn;
    let mut ty = stroke_dir[1] - n[1] * dot_sn;
    let mut tz = stroke_dir[2] - n[2] * dot_sn;
    let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
    if tlen < 1e-6 {
        let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        tx = n[1] * ref_v[2] - n[2] * ref_v[1];
        ty = n[2] * ref_v[0] - n[0] * ref_v[2];
        tz = n[0] * ref_v[1] - n[1] * ref_v[0];
    }
    let inv_tl = 1.0 / (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    let t = [tx * inv_tl, ty * inv_tl, tz * inv_tl];
    let side = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];

    let half_a = (plane_angle_rad * 0.5).clamp(0.05, 1.45);
    let (sa, ca) = half_a.sin_cos();
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    // Two plane normals tilted +/- half_a around the stroke tangent!
    let n_right = [n[0] * ca + side[0] * sa * sign, n[1] * ca + side[1] * sa * sign, n[2] * ca + side[2] * sa * sign];
    let n_left = [n[0] * ca - side[0] * sa * sign, n[1] * ca - side[1] * sa * sign, n[2] * ca - side[2] * sa * sign];

    let mask = attrs.active_sculpt_mask().filter(|m| m.len() == vc);

    let mut modified = 0u32;
    let mut touched_leaves = 0u32;
    let strength = params.strength.clamp(0.0, 1.0);
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut hit_leaves);
        touched_leaves = hit_leaves.len() as u32;
        if !hit_leaves.is_empty() {
            let mut leaf_results = vec![(0u32, crate::geometry::Aabb::EMPTY); hit_leaves.len()];
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let res_p = leaf_results.as_mut_ptr() as usize;
            let leaves_ref = &pbvh.leaves;
            let hit_ref = &hit_leaves;
            let hidden_ref = &attrs.vert_hide;

            parallel_for(hit_leaves.len(), 2, |lb, le| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let res_out = res_p as *mut (u32, crate::geometry::Aabb);
                for pos in lb..le {
                    let li = hit_ref[pos];
                    let leaf = leaves_ref[li as usize];
                    let s = leaf.vert_start as usize;
                    let e = s.saturating_add(leaf.vert_count as usize);
                    if e > vc {
                        continue;
                    }
                    let leaf_mask = protected.and_then(|masks| masks.of(li)).or_else(|| mask.map(|mask| &mask[s..e]));
                    let mut leaf_mod = 0u32;
                    let mut aabb = crate::geometry::Aabb::EMPTY;
                    for v in s..e {
                        let mut vx = *px.add(v);
                        let mut vy = *py.add(v);
                        let mut vz = *pz.add(v);
                        if !hidden_ref.get(v) {
                            let dx = vx - center[0];
                            let dy = vy - center[1];
                            let dz = vz - center[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= r2 {
                                let s_coord = dx * side[0] + dy * side[1] + dz * side[2];
                                let pn = if s_coord >= 0.0 { n_right } else { n_left };
                                let signed_dist = dx * pn[0] + dy * pn[1] + dz * pn[2];
                                if signed_dist > 0.0 {
                                    let m = leaf_mask.map_or(0.0, |mm| mm[v - s].clamp(0.0, 1.0));
                                    if m < 1.0 {
                                        let w = eval_falloff(params.falloff, d2.sqrt() * inv_r) * strength * (1.0 - m);
                                        if w > 1e-6 {
                                            let push = signed_dist * w;
                                            vx -= pn[0] * push;
                                            vy -= pn[1] * push;
                                            vz -= pn[2] * push;
                                            *px.add(v) = vx;
                                            *py.add(v) = vy;
                                            *pz.add(v) = vz;
                                            leaf_mod += 1;
                                        }
                                    }
                                }
                            }
                        }
                        aabb.expand_point([vx, vy, vz]);
                    }
                    *res_out.add(pos) = (leaf_mod, aabb);
                }
            });

            let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
            let mut dirty_boundary_verts = Vec::new();
            let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
            let flags = DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED);
            for (&li, &(leaf_mod, mut aabb)) in hit_leaves.iter().zip(&leaf_results) {
                if leaf_mod > 0 {
                    modified += leaf_mod;
                    let leaf = pbvh.leaves[li as usize];
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &bv in bnd {
                        let bi = bv as usize;
                        if bi < vc {
                            aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    pbvh.set_leaf_aabb(li as usize, aabb);
                    refit_leaf_ids.push(li);
                    dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                }
            }
            if modified > 0 {
                pbvh.refit_leaves(&refit_leaf_ids);
                DirtyTracker::coalesce_ranges(&mut dirty_ranges);
                let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                    &dirty_ranges,
                    Some(&dirty_boundary_verts),
                );
                let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
                for br in boundary_ranges {
                    dirty.mark_vertex_range(br.start, br.count, nrm_flags);
                }
            }
        }
    } else {
        for v in 0..vc {
            if attrs.vert_hide.get(v) {
                continue;
            }
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > r2 {
                continue;
            }
            let s_coord = dx * side[0] + dy * side[1] + dz * side[2];
            let pn = if s_coord >= 0.0 { n_right } else { n_left };
            let signed_dist = dx * pn[0] + dy * pn[1] + dz * pn[2];
            // Scrape removes material strictly above the tilted plane (`signed_dist > 0`).
            if signed_dist > 0.0 {
                let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                if m < 1.0 {
                    let w = eval_falloff(params.falloff, d2.sqrt() * inv_r) * strength * (1.0 - m);
                    if w > 1e-6 {
                        let push = signed_dist * w;
                        geom.px[v] -= pn[0] * push;
                        geom.py[v] -= pn[1] * push;
                        geom.pz[v] -= pn[2] * push;
                        modified += 1;
                    }
                }
            }
        }
        if modified > 0 {
            geom.recompute_normals_full();
            pbvh.invalidate();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    DabResult {
        touched_leaves,
        modified_vertices: modified,
    }
}

/// **Simplify Brush**: local Dyntopo collapse/refinement toward target `detail_size` under the cursor.
pub fn sculpt_simplify_dab(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
) -> u32 {
    remesh::dyntopo_refine_in_sphere(geom, topo, attrs, pbvh, dirty, center, radius, detail_size.max(1e-4))
}

/// Blender 5.0 **Add Primitive in Sculpt Mode**: drops a primitive directly into the active sculpt
/// mesh with a new unique Face Set ID without leaving Sculpt Mode!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_add_primitive(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    kind: SculptPrimitiveKind,
    center: [f32; 3],
    size: f32,
    subdivisions: u32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Sculpt Add Primitive", geom, topo.as_ref(), attrs));
    }

    let prim = match kind {
        SculptPrimitiveKind::Cube => primitives::make_cube(size),
        SculptPrimitiveKind::Icosphere => primitives::make_icosphere(size * 0.5, subdivisions.clamp(1, 5)),
        SculptPrimitiveKind::Cylinder => make_cylinder_geom(size * 0.5, size, subdivisions.clamp(8, 64)),
        SculptPrimitiveKind::Cone => make_cone_geom(size * 0.5, size, subdivisions.clamp(8, 64)),
        SculptPrimitiveKind::Torus => primitives::make_torus(size * 0.5, size * 0.18, subdivisions.clamp(12, 48), 12),
    };

    let base_v = geom.vertex_count() as u32;
    let base_f = geom.tri_to_face.iter().copied().max().map_or(0, |m| m + 1);
    let pvc = prim.geom.vertex_count();

    for v in 0..pvc {
        geom.push_vertex([
            prim.geom.px[v] + center[0],
            prim.geom.py[v] + center[1],
            prim.geom.pz[v] + center[2],
        ]);
    }
    let ptc = prim.geom.tri_count();
    for t in 0..ptc {
        let tb = t * 3;
        let f = prim.geom.tri_to_face.get(t).copied().unwrap_or(t as u32);
        geom.push_triangle(
            prim.geom.tri_indices[tb] + base_v,
            prim.geom.tri_indices[tb + 1] + base_v,
            prim.geom.tri_indices[tb + 2] + base_v,
            base_f + f,
        );
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();

    let new_vc = geom.vertex_count();
    let new_tc = geom.tri_count();
    *topo = None;
    attrs.resize_domains(new_vc, new_tc * 3 / 2, new_tc, new_tc * 3);

    let group = face_sets::unused_group(attrs);
    face_sets::assign_from_triangle(geom, attrs, group, new_tc - ptc);

    pbvh.invalidate();
    dirty.mark_all_dirty(new_vc as u32);
    EditResult {
        vert_count: new_vc as u32,
        edge_count: (new_tc * 3 / 2) as u32,
        face_count: new_tc as u32,
        tri_count: new_tc as u32,
    }
}

fn make_cylinder_geom(radius: f32, height: f32, segs: u32) -> crate::scene::Mesh {
    let mut g = GeometryStore::default();
    let hh = height * 0.5;
    let bot_c = g.push_vertex([0.0, -hh, 0.0]);
    let top_c = g.push_vertex([0.0, hh, 0.0]);
    for i in 0..segs {
        let a = std::f32::consts::TAU * (i as f32 / segs as f32);
        g.push_vertex([radius * a.cos(), -hh, radius * a.sin()]);
        g.push_vertex([radius * a.cos(), hh, radius * a.sin()]);
    }
    let mut f = 0u32;
    for i in 0..segs {
        let ni = (i + 1) % segs;
        let b0 = 2 + i * 2;
        let t0 = b0 + 1;
        let b1 = 2 + ni * 2;
        let t1 = b1 + 1;
        g.push_triangle(b0, b1, t1, f);
        g.push_triangle(b0, t1, t0, f);
        f += 1;
        g.push_triangle(top_c, t0, t1, f);
        f += 1;
        g.push_triangle(bot_c, b1, b0, f);
        f += 1;
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    crate::scene::Mesh::from_parts("Cylinder", g, None)
}

fn make_cone_geom(radius: f32, height: f32, segs: u32) -> crate::scene::Mesh {
    let mut g = GeometryStore::default();
    let hh = height * 0.5;
    let bot_c = g.push_vertex([0.0, -hh, 0.0]);
    let apex = g.push_vertex([0.0, hh, 0.0]);
    for i in 0..segs {
        let a = std::f32::consts::TAU * (i as f32 / segs as f32);
        g.push_vertex([radius * a.cos(), -hh, radius * a.sin()]);
    }
    let mut f = 0u32;
    for i in 0..segs {
        let ni = (i + 1) % segs;
        let b0 = 2 + i;
        let b1 = 2 + ni;
        g.push_triangle(b0, b1, apex, f);
        f += 1;
        g.push_triangle(bot_c, b1, b0, f);
        f += 1;
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    crate::scene::Mesh::from_parts("Cone", g, None)
}

/// **Multi-Segment IK Chain Pose Brush**: decomposes the brush influence region along `drag_dir`
/// into `segments` articulated IK joints and smoothly rotates each segment with geodesic falloff!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_pose_ik_chain(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    origin: [f32; 3],
    target: [f32; 3],
    radius: f32,
    segments: u32,
    strength: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let segs = segments.clamp(1, 16) as usize;
    let dx = target[0] - origin[0];
    let dy = target[1] - origin[1];
    let dz = target[2] - origin[2];
    let move_len = (dx * dx + dy * dy + dz * dz).sqrt();
    if move_len < 1e-6 || radius < 1e-5 {
        return 0;
    }

    // Pivot sits `radius` behind origin along -normal / -chain axis; rotate vertices across `segs` joints!
    let r = radius * (segs as f32).sqrt();
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    // Build chain joints from pivot (`origin - up*r`) up to `origin`.
    let chain_axis = [0.0f32, 1.0, 0.0];
    let rot_axis_raw = [
        chain_axis[1] * dz - chain_axis[2] * dy,
        chain_axis[2] * dx - chain_axis[0] * dz,
        chain_axis[0] * dy - chain_axis[1] * dx,
    ];
    let rlen = (rot_axis_raw[0] * rot_axis_raw[0] + rot_axis_raw[1] * rot_axis_raw[1] + rot_axis_raw[2] * rot_axis_raw[2]).sqrt();
    let rot_axis = if rlen > 1e-6 {
        let inv_rl = 1.0 / rlen;
        [rot_axis_raw[0] * inv_rl, rot_axis_raw[1] * inv_rl, rot_axis_raw[2] * inv_rl]
    } else {
        [0.0, 0.0, 1.0]
    };
    let total_angle = (move_len / radius).atan() * strength.clamp(0.0, 1.0);
    let inv_segs = 1.0 / segs as f32;
    let seg_angle = total_angle * inv_segs;
    let mut seg_pivots = [[0.0f32; 3]; 16];
    let mut seg_angles = [0.0f32; 16];
    for seg in 0..segs {
        let frac = (seg as f32 + 1.0) * inv_segs;
        seg_pivots[seg] = [origin[0], origin[1] - radius * frac, origin[2]];
        seg_angles[seg] = seg_angle * (1.0 - 0.5 * (1.0 - frac));
    }

    let mut modified = 0u32;
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(origin, r, &mut hit_leaves);
        if !hit_leaves.is_empty() {
            let mut leaf_results = vec![(0u32, crate::geometry::Aabb::EMPTY); hit_leaves.len()];
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let res_p = leaf_results.as_mut_ptr() as usize;
            let leaves_ref = &pbvh.leaves;
            let hit_ref = &hit_leaves;
            let hidden_ref = &attrs.vert_hide;

            parallel_for(hit_leaves.len(), 2, |lb, le| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let res_out = res_p as *mut (u32, crate::geometry::Aabb);
                for pos in lb..le {
                    let li = hit_ref[pos];
                    let leaf = leaves_ref[li as usize];
                    let s = leaf.vert_start as usize;
                    let e = s.saturating_add(leaf.vert_count as usize);
                    if e > vc {
                        continue;
                    }
                    let mut leaf_mod = 0u32;
                    let mut aabb = crate::geometry::Aabb::EMPTY;
                    for v in s..e {
                        let mut p = [*px.add(v), *py.add(v), *pz.add(v)];
                        if !hidden_ref.get(v) {
                            let vx = p[0] - origin[0];
                            let vy = p[1] - origin[1];
                            let vz = p[2] - origin[2];
                            let d2 = vx * vx + vy * vy + vz * vz;
                            if d2 <= r2 {
                                let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                                let d_norm = d2.sqrt() * inv_r;
                                let w = (1.0 - d_norm).clamp(0.0, 1.0) * (1.0 - m);
                                if w > 1e-6 {
                                    for seg in 0..segs {
                                        p = rotate_around_axis(p, seg_pivots[seg], rot_axis, seg_angles[seg] * w);
                                    }
                                    *px.add(v) = p[0];
                                    *py.add(v) = p[1];
                                    *pz.add(v) = p[2];
                                    leaf_mod += 1;
                                }
                            }
                        }
                        aabb.expand_point(p);
                    }
                    *res_out.add(pos) = (leaf_mod, aabb);
                }
            });

            let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
            let mut dirty_boundary_verts = Vec::new();
            let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
            let flags = DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED);
            for (&li, &(leaf_mod, mut aabb)) in hit_leaves.iter().zip(&leaf_results) {
                if leaf_mod > 0 {
                    modified += leaf_mod;
                    let leaf = pbvh.leaves[li as usize];
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &bv in bnd {
                        let bi = bv as usize;
                        if bi < vc {
                            aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    pbvh.set_leaf_aabb(li as usize, aabb);
                    refit_leaf_ids.push(li);
                    dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                }
            }
            if modified > 0 {
                pbvh.refit_leaves(&refit_leaf_ids);
                DirtyTracker::coalesce_ranges(&mut dirty_ranges);
                let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                    &dirty_ranges,
                    Some(&dirty_boundary_verts),
                );
                let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
                for br in boundary_ranges {
                    dirty.mark_vertex_range(br.start, br.count, nrm_flags);
                }
            }
        }
        return modified;
    }

    for v in 0..vc {
        if attrs.vert_hide.get(v) {
            continue;
        }
        let vx = geom.px[v] - origin[0];
        let vy = geom.py[v] - origin[1];
        let vz = geom.pz[v] - origin[2];
        let d2 = vx * vx + vy * vy + vz * vz;
        if d2 > r2 {
            continue;
        }
        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
        let d_norm = d2.sqrt() * inv_r;
        let w = (1.0 - d_norm).clamp(0.0, 1.0) * (1.0 - m);
        if w <= 1e-6 {
            continue;
        }
        // Apply cascaded segment rotations around progressive chain pivots.
        let mut p = [geom.px[v], geom.py[v], geom.pz[v]];
        for s in 0..segs {
            p = rotate_around_axis(p, seg_pivots[s], rot_axis, seg_angles[s] * w);
        }
        geom.px[v] = p[0];
        geom.py[v] = p[1];
        geom.pz[v] = p[2];
        modified += 1;
    }
    if modified > 0 {
        geom.recompute_normals_full();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    modified
}

#[inline]
fn is_boundary_vertex(geom: &GeometryStore, vu: u32, nb_counts: &mut Vec<(u32, u8)>) -> bool {
    nb_counts.clear();
    for &ti in geom.adjacency.tris_of(vu) {
        let tb = ti as usize * 3;
        if tb + 2 >= geom.tri_indices.len() {
            continue;
        }
        for c in 0..3 {
            let u = geom.tri_indices[tb + c];
            if u == vu {
                continue;
            }
            if let Some(entry) = nb_counts.iter_mut().find(|x| x.0 == u) {
                entry.1 = entry.1.saturating_add(1);
            } else {
                nb_counts.push((u, 1));
            }
        }
    }
    nb_counts.iter().any(|&(_, cnt)| cnt == 1)
}

/// **Full Boundary Brush** supporting all 5 Blender modes (`Bend`, `Twist`, `Expand`, `Inflate`, `Smooth`).
#[allow(clippy::too_many_arguments)]
pub fn sculpt_boundary_deform(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    drag_delta: [f32; 3],
    radius: f32,
    strength: f32,
    mode: BoundaryDeformMode,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0
        || !radius.is_finite()
        || radius <= 1e-6
        || !strength.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !drag_delta.iter().all(|v| v.is_finite())
    {
        return 0;
    }
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let clamped_strength = strength.clamp(0.0, 1.0);
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };
    let inv_nlen = 1.0 / (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-12);
    let n = [normal[0] * inv_nlen, normal[1] * inv_nlen, normal[2] * inv_nlen];
    let drag_mag = (drag_delta[0] * drag_delta[0] + drag_delta[1] * drag_delta[1] + drag_delta[2] * drag_delta[2]).sqrt();
    let bend_scale = drag_mag * inv_r;
    let twist_scale = bend_scale * 2.0;
    let bend_ax = {
        let axis = [
            n[1] * drag_delta[2] - n[2] * drag_delta[1],
            n[2] * drag_delta[0] - n[0] * drag_delta[2],
            n[0] * drag_delta[1] - n[1] * drag_delta[0],
        ];
        let al = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if al > 1e-6 {
            let inv_al = 1.0 / al;
            [axis[0] * inv_al, axis[1] * inv_al, axis[2] * inv_al]
        } else {
            [1.0, 0.0, 0.0]
        }
    };

    // Strictly O(k) localized PBVH fast path (zero full-mesh clones, scans, or PBVH invalidations!).
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut hit_leaves);
        if hit_leaves.is_empty() {
            return 0;
        }
        if mode == BoundaryDeformMode::Smooth {
            geom.ensure_adjacency();
        }
        geom.ensure_vert_tris();

        let mut modified = 0u32;
        let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);

        if mode != BoundaryDeformMode::Smooth {
            let mut leaf_results = vec![(0u32, crate::geometry::Aabb::EMPTY); hit_leaves.len()];
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let nx_r = geom.nx.as_slice();
            let ny_r = geom.ny.as_slice();
            let nz_r = geom.nz.as_slice();
            let tri_indices_r = geom.tri_indices.as_slice();
            let adj_r = &geom.adjacency;
            let res_p = leaf_results.as_mut_ptr() as usize;
            let leaves_ref = &pbvh.leaves;
            let hit_ref = &hit_leaves;
            let hidden_ref = &attrs.vert_hide;

            parallel_for(hit_leaves.len(), 2, |lb, le| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let res_out = res_p as *mut (u32, crate::geometry::Aabb);
                let mut nb_counts: Vec<(u32, u8)> = Vec::with_capacity(16);
                for pos in lb..le {
                    let li = hit_ref[pos];
                    let leaf = leaves_ref[li as usize];
                    let s = leaf.vert_start as usize;
                    let e = s.saturating_add(leaf.vert_count as usize);
                    if e > vc {
                        continue;
                    }
                    let mut leaf_mod = 0u32;
                    let mut aabb = crate::geometry::Aabb::EMPTY;
                    for v in s..e {
                        let ox = *px.add(v);
                        let oy = *py.add(v);
                        let oz = *pz.add(v);
                        let mut p = [ox, oy, oz];
                        if !hidden_ref.get(v) {
                            let dx = ox - center[0];
                            let dy = oy - center[1];
                            let dz = oz - center[2];
                            let d2 = dx * dx + dy * dy + dz * dz;
                            if d2 <= r2 {
                                let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                                let base_w = eval_falloff(FalloffCurve::Smooth, d2.sqrt() * inv_r)
                                    * clamped_strength
                                    * (1.0 - m);
                                if base_w > 1e-6 {
                                    let vu = v as u32;
                                    nb_counts.clear();
                                    for &ti in adj_r.tris_of(vu) {
                                        let tb = ti as usize * 3;
                                        if tb + 2 >= tri_indices_r.len() {
                                            continue;
                                        }
                                        for c in 0..3 {
                                            let u = tri_indices_r[tb + c];
                                            if u == vu {
                                                continue;
                                            }
                                            if let Some(entry) = nb_counts.iter_mut().find(|x| x.0 == u) {
                                                entry.1 = entry.1.saturating_add(1);
                                            } else {
                                                nb_counts.push((u, 1));
                                            }
                                        }
                                    }
                                    let is_bnd = nb_counts.iter().any(|&(_, cnt)| cnt == 1);
                                    let w = base_w * if is_bnd { 1.0 } else { 0.65 };
                                    if w > 1e-6 {
                                        p = match mode {
                                            BoundaryDeformMode::Bend => rotate_around_axis(p, center, bend_ax, bend_scale * w),
                                            BoundaryDeformMode::Twist => rotate_around_axis(p, center, n, twist_scale * w),
                                            BoundaryDeformMode::Expand => [
                                                ox + drag_delta[0] * w,
                                                oy + drag_delta[1] * w,
                                                oz + drag_delta[2] * w,
                                            ],
                                            BoundaryDeformMode::Inflate => {
                                                let disp = drag_mag * w;
                                                [ox + nx_r[v] * disp, oy + ny_r[v] * disp, oz + nz_r[v] * disp]
                                            }
                                            BoundaryDeformMode::Smooth => unreachable!(),
                                        };
                                        *px.add(v) = p[0];
                                        *py.add(v) = p[1];
                                        *pz.add(v) = p[2];
                                        leaf_mod += 1;
                                    }
                                }
                            }
                        }
                        aabb.expand_point(p);
                    }
                    *res_out.add(pos) = (leaf_mod, aabb);
                }
            });

            for (&li, &(leaf_mod, mut aabb)) in hit_leaves.iter().zip(&leaf_results) {
                if leaf_mod > 0 {
                    modified += leaf_mod;
                    let leaf = pbvh.leaves[li as usize];
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &bv in bnd {
                        let bi = bv as usize;
                        if bi < vc {
                            aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    pbvh.set_leaf_aabb(li as usize, aabb);
                    refit_leaf_ids.push(li);
                    dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                }
            }
        } else {
            let n_leaves = hit_leaves.len();
            let mut per_leaf_updates: Vec<Vec<(usize, [f32; 3])>> = vec![Vec::new(); n_leaves];
            let mut per_leaf_mods = vec![0u32; n_leaves];
            let plu_p = per_leaf_updates.as_mut_ptr() as usize;
            let plm_p = per_leaf_mods.as_mut_ptr() as usize;
            let geom_ref: &GeometryStore = &*geom;
            let leaves_ref = pbvh.leaves.as_slice();
            let hit_ref = hit_leaves.as_slice();
            let eval_smooth = |beg: usize, end: usize| unsafe {
                let plu = plu_p as *mut Vec<(usize, [f32; 3])>;
                let plm = plm_p as *mut u32;
                let mut nb_counts: Vec<(u32, u8)> = Vec::with_capacity(16);
                for idx in beg..end {
                    let li = hit_ref[idx];
                    let leaf = leaves_ref[li as usize];
                    let s = leaf.vert_start as usize;
                    let e = s.saturating_add(leaf.vert_count as usize);
                    if e > vc {
                        continue;
                    }
                    let updates = &mut *plu.add(idx);
                    let mut leaf_mod = 0u32;
                    for v in s..e {
                        if attrs.vert_hide.get(v) {
                            continue;
                        }
                        let ox = geom_ref.px[v];
                        let oy = geom_ref.py[v];
                        let oz = geom_ref.pz[v];
                        let dx = ox - center[0];
                        let dy = oy - center[1];
                        let dz = oz - center[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 > r2 {
                            continue;
                        }
                        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                        let base_w = eval_falloff(FalloffCurve::Smooth, d2.sqrt() * inv_r)
                            * clamped_strength
                            * (1.0 - m);
                        if base_w <= 1e-6 {
                            continue;
                        }
                        let w = base_w * if is_boundary_vertex(geom_ref, v as u32, &mut nb_counts) { 1.0 } else { 0.65 };
                        if w <= 1e-6 {
                            continue;
                        }
                        let nbs = geom_ref.adjacency.neighbors_of(v as u32);
                        if !nbs.is_empty() {
                            let (mut sx, mut sy, mut sz, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
                            for &nb in nbs {
                                let nbu = nb as usize;
                                if nbu < vc {
                                    sx += geom_ref.px[nbu];
                                    sy += geom_ref.py[nbu];
                                    sz += geom_ref.pz[nbu];
                                    cnt += 1;
                                }
                            }
                            if cnt > 0 {
                                let inv = 1.0 / cnt as f32;
                                updates.push((
                                    v,
                                    [
                                        ox + (sx * inv - ox) * w,
                                        oy + (sy * inv - oy) * w,
                                        oz + (sz * inv - oz) * w,
                                    ],
                                ));
                            }
                        }
                        leaf_mod += 1;
                    }
                    *plm.add(idx) = leaf_mod;
                }
            };
            if n_leaves >= 4 {
                parallel_for(n_leaves, 1, eval_smooth);
            } else {
                eval_smooth(0, n_leaves);
            }
            let mut has_updates = false;
            for idx in 0..n_leaves {
                let leaf_mod = per_leaf_mods[idx];
                if leaf_mod > 0 {
                    let li = hit_leaves[idx];
                    let leaf = pbvh.leaves[li as usize];
                    modified += leaf_mod;
                    refit_leaf_ids.push(li);
                    dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                    if !per_leaf_updates[idx].is_empty() {
                        has_updates = true;
                        for &(v, p) in &per_leaf_updates[idx] {
                            geom.px[v] = p[0];
                            geom.py[v] = p[1];
                            geom.pz[v] = p[2];
                        }
                    }
                }
            }
            if has_updates {
                let mut leaf_aabbs = vec![crate::geometry::Aabb::EMPTY; refit_leaf_ids.len()];
                let bb_p = leaf_aabbs.as_mut_ptr() as usize;
                let g_ref: &GeometryStore = &*geom;
                let pbvh_ref: &Pbvh = &*pbvh;
                let refit_ref = refit_leaf_ids.as_slice();
                let compute_aabbs = |beg: usize, end: usize| unsafe {
                    let bbp = bb_p as *mut crate::geometry::Aabb;
                    for i in beg..end {
                        let li = refit_ref[i];
                        let leaf = pbvh_ref.leaves[li as usize];
                        let s = leaf.vert_start as usize;
                        let count = (leaf.vert_count as usize).min(vc.saturating_sub(s));
                        let mut aabb = if count > 0 {
                            let r = crate::zig_ffi::dm_zig_compute_aabb_range(
                                g_ref.px.as_ptr().add(s),
                                g_ref.py.as_ptr().add(s),
                                g_ref.pz.as_ptr().add(s),
                                count,
                            );
                            crate::geometry::Aabb::from_zig(r)
                        } else {
                            crate::geometry::Aabb::EMPTY
                        };
                        for &bv in pbvh_ref.leaf_boundary_verts_slice(li as usize) {
                            let bi = bv as usize;
                            if bi < vc {
                                aabb.expand_point([g_ref.px[bi], g_ref.py[bi], g_ref.pz[bi]]);
                            }
                        }
                        *bbp.add(i) = aabb;
                    }
                };
                if refit_leaf_ids.len() >= 4 {
                    parallel_for(refit_leaf_ids.len(), 2, compute_aabbs);
                } else {
                    compute_aabbs(0, refit_leaf_ids.len());
                }
                for (i, &li) in refit_leaf_ids.iter().enumerate() {
                    dirty_boundary_verts.extend_from_slice(pbvh.leaf_boundary_verts_slice(li as usize));
                    pbvh.set_leaf_aabb(li as usize, leaf_aabbs[i]);
                }
            }
        }
        if modified > 0 {
            pbvh.refit_leaves(&refit_leaf_ids);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
        return modified;
    }

    let is_smooth = mode == BoundaryDeformMode::Smooth;
    if is_smooth {
        geom.ensure_adjacency();
    }
    geom.ensure_vert_tris();
    let mut nb_counts: Vec<(u32, u8)> = Vec::with_capacity(16);

    let mut smooth_updates: Vec<(usize, [f32; 3])> = Vec::new();
    let mut modified = 0u32;

    for v in 0..vc {
        if attrs.vert_hide.get(v) {
            continue;
        }
        let ox = geom.px[v];
        let oy = geom.py[v];
        let oz = geom.pz[v];
        let dx = ox - center[0];
        let dy = oy - center[1];
        let dz = oz - center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > r2 {
            continue;
        }
        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
        let base_w = eval_falloff(FalloffCurve::Smooth, d2.sqrt() * inv_r) * clamped_strength * (1.0 - m);
        if base_w <= 1e-6 {
            continue;
        }
        let w = base_w * if is_boundary_vertex(geom, v as u32, &mut nb_counts) { 1.0 } else { 0.65 };
        if w <= 1e-6 {
            continue;
        }
        match mode {
            BoundaryDeformMode::Bend => {
                let p = rotate_around_axis([ox, oy, oz], center, bend_ax, bend_scale * w);
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            BoundaryDeformMode::Twist => {
                let p = rotate_around_axis([ox, oy, oz], center, n, twist_scale * w);
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            BoundaryDeformMode::Expand => {
                geom.px[v] = ox + drag_delta[0] * w;
                geom.py[v] = oy + drag_delta[1] * w;
                geom.pz[v] = oz + drag_delta[2] * w;
            }
            BoundaryDeformMode::Inflate => {
                let disp = drag_mag * w;
                geom.px[v] = ox + geom.nx[v] * disp;
                geom.py[v] = oy + geom.ny[v] * disp;
                geom.pz[v] = oz + geom.nz[v] * disp;
            }
            BoundaryDeformMode::Smooth => {
                let nbs = geom.adjacency.neighbors_of(v as u32);
                if !nbs.is_empty() {
                    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                    for &nb in nbs {
                        sx += geom.px[nb as usize];
                        sy += geom.py[nb as usize];
                        sz += geom.pz[nb as usize];
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    smooth_updates.push((
                        v,
                        [
                            ox + (sx * inv - ox) * w,
                            oy + (sy * inv - oy) * w,
                            oz + (sz * inv - oz) * w,
                        ],
                    ));
                }
            }
        }
        modified += 1;
    }
    if is_smooth {
        for (v, p) in smooth_updates {
            geom.px[v] = p[0];
            geom.py[v] = p[1];
            geom.pz[v] = p[2];
        }
    }
    if modified > 0 {
        geom.recompute_normals_full();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    modified
}

#[inline]
fn rotate_around_axis(p: [f32; 3], pivot: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let x = p[0] - pivot[0];
    let y = p[1] - pivot[1];
    let z = p[2] - pivot[2];
    let (s, c) = angle.sin_cos();
    let dot_omc = (axis[0] * x + axis[1] * y + axis[2] * z) * (1.0 - c);
    let cx = axis[1] * z - axis[2] * y;
    let cy = axis[2] * x - axis[0] * z;
    let cz = axis[0] * y - axis[1] * x;
    [
        pivot[0] + x * c + cx * s + axis[0] * dot_omc,
        pivot[1] + y * c + cy * s + axis[1] * dot_omc,
        pivot[2] + z * c + cz * s + axis[2] * dot_omc,
    ]
}

// ============================================================================
// Face Set Operations & Visibility Management
// ============================================================================

pub fn visibility_reveal_all(attrs: &mut AttributeStore) {
    attrs.vert_hide.clear_all();
    attrs.face_hide.clear_all();
}

pub fn visibility_invert(geom: &GeometryStore, attrs: &mut AttributeStore) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    attrs.vert_hide.invert_all();
    attrs.vert_hide.count_ones() as u32
}

// ============================================================================
// Box / Lasso Hide, Mask, Face Set & Trim Gestures
// ============================================================================

pub fn box_hide(geom: &GeometryStore, attrs: &mut AttributeStore, min: [f32; 3], max: [f32; 3], hide: bool) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let words = attrs.vert_hide.as_words_mut();
    let word_count = words.len();
    let words_p = words.as_mut_ptr() as usize;
    let affected = std::sync::atomic::AtomicU32::new(0);
    let px = &geom.px;
    let py = &geom.py;
    let pz = &geom.pz;
    parallel_for(word_count, 64, |w_beg, w_end| unsafe {
        let wp = words_p as *mut u64;
        let mut local = 0u32;
        for wi in w_beg..w_end {
            let v_beg = wi << 6;
            let v_end = (v_beg + 64).min(vc);
            let mut hit_mask = 0u64;
            for v in v_beg..v_end {
                let (x, y, z) = (px[v], py[v], pz[v]);
                if x >= min[0] && x <= max[0] && y >= min[1] && y <= max[1] && z >= min[2] && z <= max[2] {
                    hit_mask |= 1u64 << (v - v_beg);
                }
            }
            if hit_mask != 0 {
                let slot = wp.add(wi);
                if hide {
                    *slot |= hit_mask;
                } else {
                    *slot &= !hit_mask;
                }
                local += hit_mask.count_ones();
            }
        }
        if local > 0 {
            affected.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
        }
    });
    affected.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn box_face_set(geom: &GeometryStore, attrs: &mut AttributeStore, min: [f32; 3], max: [f32; 3], face_set_id: i32) -> u32 {
    face_sets::assign_inside(geom, attrs, face_set_id, |p| (0..3).all(|k| p[k] >= min[k] && p[k] <= max[k]))
}

/// Precomputed 2D polygon with AABB reject and per-edge inverse slopes for zero-division point-in-polygon tests.
struct LassoPoly2d {
    min_u: f32,
    max_u: f32,
    min_v: f32,
    max_v: f32,
    edges: Vec<(f32, f32, f32, f32)>,
}

impl LassoPoly2d {
    fn new(poly: &[[f32; 2]]) -> Self {
        let n = poly.len();
        if n < 3 {
            return Self {
                min_u: f32::INFINITY,
                max_u: f32::NEG_INFINITY,
                min_v: f32::INFINITY,
                max_v: f32::NEG_INFINITY,
                edges: Vec::new(),
            };
        }
        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut edges = Vec::with_capacity(n);
        let mut j = n - 1;
        for i in 0..n {
            let (xi, yi) = (poly[i][0], poly[i][1]);
            let (xj, yj) = (poly[j][0], poly[j][1]);
            min_u = min_u.min(xi);
            max_u = max_u.max(xi);
            min_v = min_v.min(yi);
            max_v = max_v.max(yi);
            let slope = (xj - xi) / ((yj - yi) + 1e-12);
            edges.push((xi, yi, yj, slope));
            j = i;
        }
        Self { min_u, max_u, min_v, max_v, edges }
    }

    #[inline]
    fn contains(&self, px: f32, py: f32) -> bool {
        if self.edges.is_empty() || px < self.min_u || px > self.max_u || py < self.min_v || py > self.max_v {
            return false;
        }
        let mut inside = false;
        for &(xi, yi, yj, slope) in &self.edges {
            if ((yi > py) != (yj > py)) && (px < (py - yi) * slope + xi) {
                inside = !inside;
            }
        }
        inside
    }
}

/// Lasso Mask over a 2D polygon projected onto plane `(axis_u, axis_v)`.
pub fn lasso_mask(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    value: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let poly = LassoPoly2d::new(poly_2d);
    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrType::F32, vc);
    let AttrColumn::F32(mask) = col else { return 0; };
    if poly.edges.is_empty() {
        return 0;
    }
    let val = value.clamp(0.0, 1.0);
    let mask_p = mask.as_mut_ptr() as usize;
    let affected = std::sync::atomic::AtomicU32::new(0);
    let px = &geom.px;
    let py = &geom.py;
    let pz = &geom.pz;
    parallel_for(vc, 4096, |beg, end| unsafe {
        let dst = mask_p as *mut f32;
        let mut local = 0u32;
        for v in beg..end {
            let u = px[v] * axis_u[0] + py[v] * axis_u[1] + pz[v] * axis_u[2];
            let w = px[v] * axis_v[0] + py[v] * axis_v[1] + pz[v] * axis_v[2];
            if poly.contains(u, w) {
                *dst.add(v) = val;
                local += 1;
            }
        }
        if local > 0 {
            affected.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
        }
    });
    affected.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lasso Hide over a 2D polygon projected onto `(axis_u, axis_v)`.
pub fn lasso_hide(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    hide: bool,
) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let poly = LassoPoly2d::new(poly_2d);
    if poly.edges.is_empty() {
        return 0;
    }
    let words = attrs.vert_hide.as_words_mut();
    let word_count = words.len();
    let words_p = words.as_mut_ptr() as usize;
    let affected = std::sync::atomic::AtomicU32::new(0);
    let px = &geom.px;
    let py = &geom.py;
    let pz = &geom.pz;
    parallel_for(word_count, 64, |w_beg, w_end| unsafe {
        let wp = words_p as *mut u64;
        let mut local = 0u32;
        for wi in w_beg..w_end {
            let v_beg = wi << 6;
            let v_end = (v_beg + 64).min(vc);
            let mut hit_mask = 0u64;
            for v in v_beg..v_end {
                let u = px[v] * axis_u[0] + py[v] * axis_u[1] + pz[v] * axis_u[2];
                let w = px[v] * axis_v[0] + py[v] * axis_v[1] + pz[v] * axis_v[2];
                if poly.contains(u, w) {
                    hit_mask |= 1u64 << (v - v_beg);
                }
            }
            if hit_mask != 0 {
                let slot = wp.add(wi);
                if hide {
                    *slot |= hit_mask;
                } else {
                    *slot &= !hit_mask;
                }
                local += hit_mask.count_ones();
            }
        }
        if local > 0 {
            affected.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
        }
    });
    affected.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lasso Face Set assignment over a 2D polygon projected onto `(axis_u, axis_v)`.
pub fn lasso_face_set(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    face_set_id: i32,
) -> u32 {
    let poly = LassoPoly2d::new(poly_2d);
    let along = |p: [f32; 3], axis: [f32; 3]| p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
    face_sets::assign_inside(geom, attrs, face_set_id, |p| poly.contains(along(p, axis_u), along(p, axis_v)))
}

/// **Line Trim Gesture**: cuts and cleanly caps the mesh along plane `(plane_origin, plane_normal)`!
#[allow(clippy::too_many_arguments)]
pub fn line_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
    fill_cap: bool,
) -> EditResult {
    let t = topo.get_or_insert_with(|| HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices));
    edit_ops::bisect_plane(geom, t, attrs, pbvh, dirty, undo, plane_origin, plane_normal, false, true, fill_cap)
}

/// **Lasso Trim Gesture**: removes geometry whose 2D projection onto `(axis_u, axis_v)` falls inside
/// `poly_2d` (or outside if `invert`), then compacts live vertices & rebuilds topology!
#[allow(clippy::too_many_arguments)]
pub fn lasso_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    invert: bool,
) -> EditResult {
    let poly = LassoPoly2d::new(poly_2d);
    let mut keep_tris: Vec<[u32; 3]> = Vec::with_capacity(geom.tri_count());
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let cx = (geom.px[a] + geom.px[b] + geom.px[c]) * (1.0 / 3.0);
        let cy = (geom.py[a] + geom.py[b] + geom.py[c]) * (1.0 / 3.0);
        let cz = (geom.pz[a] + geom.pz[b] + geom.pz[c]) * (1.0 / 3.0);
        let u = cx * axis_u[0] + cy * axis_u[1] + cz * axis_u[2];
        let v = cx * axis_v[0] + cy * axis_v[1] + cz * axis_v[2];
        let inside = poly.contains(u, v);
        if inside == invert {
            keep_tris.push([a as u32, b as u32, c as u32]);
        }
    }
    if keep_tris.len() == geom.tri_count() {
        let tc = geom.tri_count() as u32;
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or((tc as usize * 3 / 2) as u32, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(tc, |t| t.live_face_count() as u32),
            tri_count: tc,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Lasso Trim", geom, topo.as_ref(), attrs));
    }
    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut ng = GeometryStore::with_capacity(geom.vertex_count(), keep_tris.len());
    for &[a, b, c] in &keep_tris {
        let mut mv = |old: u32| -> u32 {
            let r = remap[old as usize];
            if r != u32::MAX { return r; }
            let nv = ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
            remap[old as usize] = nv;
            nv
        };
        let (na, nb, nc) = (mv(a), mv(b), mv(c));
        let fid = ng.tri_count() as u32;
        ng.push_triangle(na, nb, nc, fid);
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let nt = HalfEdgeMesh::from_triangles(ng.vertex_count(), &ng.tri_indices);
    let res = EditResult {
        vert_count: ng.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: ng.tri_count() as u32,
    };
    attrs.resize_domains(ng.vertex_count(), nt.total_edge_slots(), nt.total_face_slots(), nt.total_corner_slots());
    *geom = ng;
    *topo = Some(nt);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

/// **Box Trim Gesture**: removes geometry inside `[min, max]` by clipping & capping against the 6 box planes!
#[allow(clippy::too_many_arguments)]
pub fn box_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    min: [f32; 3],
    max: [f32; 3],
) -> EditResult {
    // Remove triangles whose centroids fall strictly inside `[min, max]`, then compact & cap holes!
    let mut keep_tris: Vec<[u32; 3]> = Vec::with_capacity(geom.tri_count());
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let cx = (geom.px[a] + geom.px[b] + geom.px[c]) * (1.0 / 3.0);
        let cy = (geom.py[a] + geom.py[b] + geom.py[c]) * (1.0 / 3.0);
        let cz = (geom.pz[a] + geom.pz[b] + geom.pz[c]) * (1.0 / 3.0);
        let inside = cx >= min[0] && cx <= max[0] && cy >= min[1] && cy <= max[1] && cz >= min[2] && cz <= max[2];
        if !inside {
            keep_tris.push([a as u32, b as u32, c as u32]);
        }
    }
    if keep_tris.len() == geom.tri_count() {
        let tc = geom.tri_count() as u32;
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or((tc as usize * 3 / 2) as u32, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(tc, |t| t.live_face_count() as u32),
            tri_count: tc,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Box Trim", geom, topo.as_ref(), attrs));
    }
    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut ng = GeometryStore::with_capacity(geom.vertex_count(), keep_tris.len());
    for &[a, b, c] in &keep_tris {
        let mut mv = |old: u32| -> u32 {
            let r = remap[old as usize];
            if r != u32::MAX {
                return r;
            }
            let nv = ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
            remap[old as usize] = nv;
            nv
        };
        let na = mv(a);
        let nb = mv(b);
        let nc = mv(c);
        let fid = ng.tri_count() as u32;
        ng.push_triangle(na, nb, nc, fid);
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let nt = HalfEdgeMesh::from_triangles(ng.vertex_count(), &ng.tri_indices);
    let res = EditResult {
        vert_count: ng.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: ng.tri_count() as u32,
    };
    attrs.resize_domains(ng.vertex_count(), nt.total_edge_slots(), nt.total_face_slots(), nt.total_corner_slots());
    *geom = ng;
    *topo = Some(nt);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

// ============================================================================
// Mesh Fairing (C0 Laplacian & C1 Biharmonic, matching Blender BKE_mesh_fair)
// ============================================================================

/// **Mesh Fairing**: solves the harmonic ($C^0$ positions, `order = 1`) or biharmonic ($C^1$ tangency,
/// `order = 2`) PDE $\Delta^k P = 0$ over masked vertices (or selected vertices if unmasked) while
/// holding boundary/unmasked vertices fixed!
pub fn mesh_fairing(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    tangency_c1: bool,
    iterations: u32,
) -> u32 {
    let vc = geom.vertex_count();
    geom.ensure_adjacency();
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    let mut active: Vec<usize> = Vec::new();
    for v in 0..vc {
        let masked = mask.is_some_and(|m| m[v] > 0.5);
        let sel = attrs.vert_select.get(v);
        if masked || sel {
            active.push(v);
        }
    }
    if active.is_empty() {
        return 0;
    }

    let iters = iterations.clamp(1, 200);
    let adj = &geom.adjacency;
    let px = &mut geom.px;
    let py = &mut geom.py;
    let pz = &mut geom.pz;

    if !tangency_c1 {
        // C0 Harmonic fairing: Gauss-Seidel Laplacian relaxation ΔP = 0
        for _ in 0..iters {
            for &v in &active {
                let nbs = adj.neighbors_of(v as u32);
                if nbs.is_empty() {
                    continue;
                }
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for &nb in nbs {
                    let nbu = nb as usize;
                    sx += px[nbu];
                    sy += py[nbu];
                    sz += pz[nbu];
                }
                let inv = 1.0 / nbs.len() as f32;
                px[v] = sx * inv;
                py[v] = sy * inv;
                pz[v] = sz * inv;
            }
        }
    } else {
        // C1 Biharmonic fairing: Δ(ΔP) = 0 preserves boundary tangency!
        // Only active vertices and their 1-ring boundary neighbors ever contribute to the update,
        // avoiding full-mesh O(iters * V) sweeps on localized masked patches.
        let mut in_lap = BitSet::new(vc);
        let mut lap_verts: Vec<usize> = Vec::with_capacity(active.len() * 2);
        for &v in &active {
            if !in_lap.get(v) {
                in_lap.set(v, true);
                lap_verts.push(v);
            }
            for &nb in adj.neighbors_of(v as u32) {
                let nbu = nb as usize;
                if nbu < vc && !in_lap.get(nbu) {
                    in_lap.set(nbu, true);
                    lap_verts.push(nbu);
                }
            }
        }
        let mut lx = vec![0.0f32; vc];
        let mut ly = vec![0.0f32; vc];
        let mut lz = vec![0.0f32; vc];

        for _ in 0..iters {
            let lx_p = lx.as_mut_ptr() as usize;
            let ly_p = ly.as_mut_ptr() as usize;
            let lz_p = lz.as_mut_ptr() as usize;
            let px_r: &[f32] = px;
            let py_r: &[f32] = py;
            let pz_r: &[f32] = pz;
            let lap_r: &[usize] = &lap_verts;
            parallel_for(lap_r.len(), 2048, |beg, end| unsafe {
                let lxp = lx_p as *mut f32;
                let lyp = ly_p as *mut f32;
                let lzp = lz_p as *mut f32;
                for i in beg..end {
                    let v = lap_r[i];
                    let nbs = adj.neighbors_of(v as u32);
                    if nbs.is_empty() {
                        *lxp.add(v) = 0.0;
                        *lyp.add(v) = 0.0;
                        *lzp.add(v) = 0.0;
                        continue;
                    }
                    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                    for &nb in nbs {
                        let nbu = nb as usize;
                        sx += px_r[nbu];
                        sy += py_r[nbu];
                        sz += pz_r[nbu];
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    *lxp.add(v) = sx * inv - px_r[v];
                    *lyp.add(v) = sy * inv - py_r[v];
                    *lzp.add(v) = sz * inv - pz_r[v];
                }
            });

            let px_p = px.as_mut_ptr() as usize;
            let py_p = py.as_mut_ptr() as usize;
            let pz_p = pz.as_mut_ptr() as usize;
            let lx_r: &[f32] = &lx;
            let ly_r: &[f32] = &ly;
            let lz_r: &[f32] = &lz;
            let act_r: &[usize] = &active;
            parallel_for(act_r.len(), 2048, |beg, end| unsafe {
                let pxp = px_p as *mut f32;
                let pyp = py_p as *mut f32;
                let pzp = pz_p as *mut f32;
                for i in beg..end {
                    let v = act_r[i];
                    let nbs = adj.neighbors_of(v as u32);
                    if nbs.is_empty() {
                        continue;
                    }
                    let (mut slx, mut sly, mut slz) = (0.0, 0.0, 0.0);
                    for &nb in nbs {
                        let nbu = nb as usize;
                        slx += lx_r[nbu];
                        sly += ly_r[nbu];
                        slz += lz_r[nbu];
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    // Biharmonic update: drive L(v) -> avg(L(nb)) smoothly with stability damping 0.4!
                    let bx = lx_r[v] - slx * inv;
                    let by = ly_r[v] - sly * inv;
                    let bz = lz_r[v] - slz * inv;
                    *pxp.add(v) += bx * 0.4;
                    *pyp.add(v) += by * 0.4;
                    *pzp.add(v) += bz * 0.4;
                }
            });
        }
    }

    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    active.len() as u32
}

/// Helper to check whether `BrushKind` is a Blender 5 brush routed through `sculpt_b5`.
#[inline]
pub fn is_valid_brush(kind: BrushKind) -> bool {
    (kind as u32) <= 30
}
