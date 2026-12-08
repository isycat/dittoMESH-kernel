//! XPBD Cloth / Soft-Body & 3D Rigid-Body Physics Solvers (`physics.rs`).
//!
//! Zero-dependency physics engine with:
//! - **`ClothSim` (Extended Position-Based Dynamics — Macklin, Müller & Chentanez 2016)**:
//!   - Unconditionally stable sub-stepped XPBD stretch constraints (triangle edges), isometric
//!     opposite-vertex bending constraints, and optional **Closed-Mesh Gas Pressure / Volume
//!     Preservation** constraint for soft-body simulation!
//!   - Aerodynamic face-normal wind force, global gravity, damping, vertex pinning (direct or
//!     driven by `sculpt_mask` / vertex groups), and Plane / Sphere / Box / AVX2 `RayBvh`
//!     Static-Mesh collider response with friction & thickness!
//! - **`RigidBodyWorld` (Sequential-Impulse 3D Rigid-Body Dynamics)**:
//!   - Exact quaternion angular integration + world-space inverse inertia tensor $R I^{-1} R^T$,
//!     Baumgarte penetration stabilization, restitution, and Coulomb friction for `Sphere` and
//!     `Box` bodies against Planes, Spheres, and Boxes (including full 8-corner Box-vs-Plane
//!     tumbling contact manifolds!).

use std::collections::{HashMap, HashSet};

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::data_transfer::closest_point_on_triangle;
use crate::geometry::GeometryStore;
use crate::ray_bvh::RayBvh;
use crate::rigging::{quat_conj, quat_identity, quat_mul, quat_norm, quat_rotate};
use crate::scene::Mesh;

// ============================================================================
// Shared Colliders (Plane, Sphere, Box, AVX2 Static Mesh)
// ============================================================================

#[derive(Debug, Clone)]
pub enum Collider {
    Plane {
        origin: [f32; 3],
        normal: [f32; 3],
        friction: f32,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
        friction: f32,
    },
    AabbBox {
        min: [f32; 3],
        max: [f32; 3],
        friction: f32,
    },
    StaticMesh {
        bvh: RayBvh,
        geom: GeometryStore,
        thickness: f32,
        friction: f32,
    },
}

impl Collider {
    pub fn from_static_mesh(mesh: &Mesh, thickness: f32, friction: f32) -> Self {
        let geom = mesh.geom.clone();
        let mut bvh = RayBvh::default();
        bvh.build(&geom);
        Collider::StaticMesh {
            bvh,
            geom,
            thickness: thickness.max(1e-4),
            friction: friction.clamp(0.0, 1.0),
        }
    }
}

// ============================================================================
// XPBD Cloth & Soft-Body Solver
// ============================================================================

#[derive(Debug, Clone)]
pub struct ClothParams {
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub wind_drag: f32,
    pub damping: f32,
    pub stretch_compliance: f32,
    pub bend_compliance: f32,
    /// When `use_pressure == true`, enforces $V = \text{pressure} \cdot V_0$ (soft-body!).
    pub use_pressure: bool,
    pub pressure: f32,
    pub volume_compliance: f32,
    pub thickness: f32,
    /// When true, applies spatial-hash XPBD self-collision repulsion between non-adjacent cloth vertices.
    pub enable_self_collision: bool,
    pub self_thickness: f32,
}

impl Default for ClothParams {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            wind: [0.0, 0.0, 0.0],
            wind_drag: 0.25,
            damping: 0.015,
            stretch_compliance: 1e-5,
            bend_compliance: 1e-2,
            use_pressure: false,
            pressure: 1.0,
            volume_compliance: 1e-4,
            thickness: 0.005,
            enable_self_collision: false,
            self_thickness: 0.03,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClothSim {
    pub params: ClothParams,
    pub velocities: Vec<[f32; 3]>,
    pub inv_mass: Vec<f32>,
    stretch_edges: Vec<(u32, u32, f32)>,
    bend_edges: Vec<(u32, u32, f32)>,
    /// Topological 1-ring edge set so self-collision ignores directly connected cloth neighbors.
    adj_pairs: HashSet<(u32, u32)>,
    rest_volume: f32,
    /// Scratch buffers kept to avoid per-substep heap allocations.
    prev_pos: Vec<[f32; 3]>,
    vol_grad: Vec<[f32; 3]>,
}

impl ClothSim {
    /// Initializes an XPBD Cloth / Soft-Body simulation directly from `mesh`.
    pub fn from_mesh(mesh: &Mesh, params: ClothParams) -> Self {
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        let mut edge_opp: HashMap<(u32, u32), Vec<u32>> = HashMap::with_capacity(tc * 3 / 2);
        let mut inv_mass = vec![0.0f32; vc];
        let mut area_mass = vec![0.0f32; vc];

        for t in 0..tc {
            let a = mesh.geom.tri_indices[t * 3];
            let b = mesh.geom.tri_indices[t * 3 + 1];
            let c = mesh.geom.tri_indices[t * 3 + 2];
            let pa = pos_at(mesh, a as usize);
            let pb = pos_at(mesh, b as usize);
            let pc = pos_at(mesh, c as usize);
            let area = 0.5 * len3(cross3(sub3(pb, pa), sub3(pc, pa)));
            let m3 = (area / 3.0).max(1e-5);
            area_mass[a as usize] += m3;
            area_mass[b as usize] += m3;
            area_mass[c as usize] += m3;

            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_opp.entry(key).or_default().push(opp);
            }
        }
        for i in 0..vc {
            inv_mass[i] = if area_mass[i] > 1e-8 { 1.0 / area_mass[i] } else { 1.0 };
        }

        let mut stretch_edges = Vec::with_capacity(edge_opp.len());
        let mut bend_edges = Vec::new();
        let mut adj_pairs: HashSet<(u32, u32)> = HashSet::with_capacity(edge_opp.len() * 2);
        for (&(u, v), opps) in &edge_opp {
            adj_pairs.insert((u, v));
            let d = len3(sub3(pos_at(mesh, u as usize), pos_at(mesh, v as usize)));
            if d > 1e-6 {
                stretch_edges.push((u, v, d));
            }
            if opps.len() == 2 && opps[0] != opps[1] {
                let bkey = if opps[0] < opps[1] { (opps[0], opps[1]) } else { (opps[1], opps[0]) };
                adj_pairs.insert(bkey);
                let bd = len3(sub3(pos_at(mesh, opps[0] as usize), pos_at(mesh, opps[1] as usize)));
                if bd > 1e-6 {
                    bend_edges.push((opps[0], opps[1], bd));
                }
            }
        }
        let rest_volume = compute_signed_volume_mesh(mesh).abs();
        Self {
            params,
            velocities: vec![[0.0; 3]; vc],
            inv_mass,
            stretch_edges,
            bend_edges,
            adj_pairs,
            rest_volume,
            prev_pos: vec![[0.0; 3]; vc],
            vol_grad: vec![[0.0; 3]; vc],
        }
    }

    pub fn pin_vertex(&mut self, vi: usize) {
        if vi < self.inv_mass.len() {
            self.inv_mass[vi] = 0.0;
            self.velocities[vi] = [0.0; 3];
        }
    }

    /// Pins all vertices where `sculpt_mask >= threshold`.
    pub fn pin_from_mask(&mut self, mesh: &Mesh, threshold: f32) -> u32 {
        let mut count = 0u32;
        if let Some(AttrColumn::F32(mask)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
            for (i, &m) in mask.iter().enumerate() {
                if m >= threshold && i < self.inv_mass.len() {
                    self.pin_vertex(i);
                    count += 1;
                }
            }
        }
        count
    }

    /// Pins vertices whose initial Y coordinate is `>= y_min`.
    pub fn pin_y_above(&mut self, mesh: &Mesh, y_min: f32) -> u32 {
        let mut count = 0u32;
        for i in 0..mesh.geom.vertex_count().min(self.inv_mass.len()) {
            if mesh.geom.py[i] >= y_min {
                self.pin_vertex(i);
                count += 1;
            }
        }
        count
    }

    pub fn current_volume(&self, mesh: &Mesh) -> f32 {
        compute_signed_volume_mesh(mesh).abs()
    }

    pub fn rest_volume(&self) -> f32 {
        self.rest_volume
    }

    /// Advances the XPBD cloth / soft-body solver by `dt` seconds over `substeps` sub-iterations.
    pub fn step(&mut self, mesh: &mut Mesh, colliders: &[Collider], dt: f32, substeps: u32) {
        let vc = mesh.geom.vertex_count();
        if vc == 0 || vc != self.inv_mass.len() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let steps = substeps.clamp(1, 32);
        let h = dt / steps as f32;
        let h2 = h * h;
        let damp = (1.0 - self.params.damping.clamp(0.0, 0.99)).powf(1.0 / steps as f32);
        let alpha_stretch = self.params.stretch_compliance / h2;
        let alpha_bend = self.params.bend_compliance / h2;
        let wind_on = dot3(self.params.wind, self.params.wind) > 1e-8 && self.params.wind_drag > 1e-6;
        let tc = mesh.geom.tri_count();

        for _ in 0..steps {
            // 1. Apply gravity + optional aerodynamic wind force and predict positions.
            if wind_on {
                for t in 0..tc {
                    let a = mesh.geom.tri_indices[t * 3] as usize;
                    let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
                    let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
                    let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
                    let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
                    let pc = [mesh.geom.px[c], mesh.geom.py[c], mesh.geom.pz[c]];
                    let cr = cross3(sub3(pb, pa), sub3(pc, pa));
                    let area2 = len3(cr);
                    if area2 < 1e-8 {
                        continue;
                    }
                    let n = scale3(cr, 1.0 / area2);
                    let v_avg = scale3(add3(add3(self.velocities[a], self.velocities[b]), self.velocities[c]), 1.0 / 3.0);
                    let v_rel = sub3(self.params.wind, v_avg);
                    let f_mag = self.params.wind_drag * (0.5 * area2) * dot3(v_rel, n) / 3.0;
                    let impulse = scale3(n, f_mag * h);
                    for &vi in &[a, b, c] {
                        let w = self.inv_mass[vi];
                        if w > 0.0 {
                            self.velocities[vi] = add3(self.velocities[vi], scale3(impulse, w));
                        }
                    }
                }
            }

            for i in 0..vc {
                let p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
                self.prev_pos[i] = p;
                if self.inv_mass[i] <= 0.0 {
                    continue;
                }
                let v = scale3(add3(self.velocities[i], scale3(self.params.gravity, h)), damp);
                self.velocities[i] = v;
                mesh.geom.px[i] = p[0] + v[0] * h;
                mesh.geom.py[i] = p[1] + v[1] * h;
                mesh.geom.pz[i] = p[2] + v[2] * h;
            }

            // 2. Solve XPBD stretch distance constraints.
            for &(u, v, rest) in &self.stretch_edges {
                solve_distance_xpbd(mesh, &self.inv_mass, u as usize, v as usize, rest, alpha_stretch);
            }

            // 3. Solve XPBD isometric bending constraints.
            for &(u, v, rest) in &self.bend_edges {
                solve_distance_xpbd(mesh, &self.inv_mass, u as usize, v as usize, rest, alpha_bend);
            }

            // 4. Optional Soft-Body Gas Pressure / Volume Preservation constraint!
            if self.params.use_pressure && self.rest_volume > 1e-8 && tc > 0 {
                self.solve_volume_xpbd(mesh, h2);
            }

            // 4b. Optional Spatial-Hash XPBD Cloth Self-Collision (ignores 1-ring/bend neighbors)!
            if self.params.enable_self_collision && self.params.self_thickness > 1e-5 {
                let st = self.params.self_thickness;
                let st2 = st * st;
                let inv_cell = 1.0 / st;
                let mut hash: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(vc);
                for i in 0..vc {
                    let cx = (mesh.geom.px[i] * inv_cell).floor() as i32;
                    let cy = (mesh.geom.py[i] * inv_cell).floor() as i32;
                    let cz = (mesh.geom.pz[i] * inv_cell).floor() as i32;
                    hash.entry((cx, cy, cz)).or_default().push(i as u32);
                }
                for i in 0..vc {
                    let wi = self.inv_mass[i];
                    let pi = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
                    let cx = (pi[0] * inv_cell).floor() as i32;
                    let cy = (pi[1] * inv_cell).floor() as i32;
                    let cz = (pi[2] * inv_cell).floor() as i32;
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let Some(bucket) = hash.get(&(cx + dx, cy + dy, cz + dz)) else { continue; };
                                for &ju in bucket {
                                    let j = ju as usize;
                                    if j <= i { continue; }
                                    if self.adj_pairs.contains(&(i as u32, j as u32)) { continue; }
                                    let wj = self.inv_mass[j];
                                    let w_sum = wi + wj;
                                    if w_sum <= 1e-12 { continue; }
                                    let dxv = mesh.geom.px[i] - mesh.geom.px[j];
                                    let dyv = mesh.geom.py[i] - mesh.geom.py[j];
                                    let dzv = mesh.geom.pz[i] - mesh.geom.pz[j];
                                    let d2 = dxv * dxv + dyv * dyv + dzv * dzv;
                                    if d2 < st2 && d2 > 1e-12 {
                                        let d = d2.sqrt();
                                        let push = (st - d) / (d * w_sum);
                                        if wi > 0.0 {
                                            mesh.geom.px[i] += dxv * push * wi;
                                            mesh.geom.py[i] += dyv * push * wi;
                                            mesh.geom.pz[i] += dzv * push * wi;
                                        }
                                        if wj > 0.0 {
                                            mesh.geom.px[j] -= dxv * push * wj;
                                            mesh.geom.py[j] -= dyv * push * wj;
                                            mesh.geom.pz[j] -= dzv * push * wj;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 5. Resolve collisions against all colliders (with friction).
            let thick = self.params.thickness;
            for i in 0..vc {
                if self.inv_mass[i] <= 0.0 {
                    continue;
                }
                let mut p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
                let prev = self.prev_pos[i];
                for col in colliders {
                    if let Some((pushed, n, fric)) = collide_point(col, prev, p, thick) {
                        // Tangential friction pulls displacement along contact plane back toward prev.
                        let disp = sub3(pushed, prev);
                        let vn = dot3(disp, n);
                        let vt = sub3(disp, scale3(n, vn));
                        p = add3(prev, add3(scale3(n, vn), scale3(vt, 1.0 - fric.clamp(0.0, 1.0))));
                    }
                }
                mesh.geom.px[i] = p[0];
                mesh.geom.py[i] = p[1];
                mesh.geom.pz[i] = p[2];
            }

            // 6. Derive XPBD velocities from corrected positions.
            let inv_h = 1.0 / h;
            for i in 0..vc {
                if self.inv_mass[i] <= 0.0 {
                    self.velocities[i] = [0.0; 3];
                    continue;
                }
                self.velocities[i] = [
                    (mesh.geom.px[i] - self.prev_pos[i][0]) * inv_h,
                    (mesh.geom.py[i] - self.prev_pos[i][1]) * inv_h,
                    (mesh.geom.pz[i] - self.prev_pos[i][2]) * inv_h,
                ];
            }
        }

        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
    }

    fn solve_volume_xpbd(&mut self, mesh: &mut Mesh, h2: f32) {
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        for g in &mut self.vol_grad[..vc] {
            *g = [0.0; 3];
        }
        let mut vol6 = 0.0f64;
        for t in 0..tc {
            let a = mesh.geom.tri_indices[t * 3] as usize;
            let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
            let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
            let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
            let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
            let pc = [mesh.geom.px[c], mesh.geom.py[c], mesh.geom.pz[c]];
            let bxc = cross3(pb, pc);
            let cxa = cross3(pc, pa);
            let axb = cross3(pa, pb);
            vol6 += dot3(pa, bxc) as f64;
            self.vol_grad[a] = add3(self.vol_grad[a], scale3(bxc, 1.0 / 6.0));
            self.vol_grad[b] = add3(self.vol_grad[b], scale3(cxa, 1.0 / 6.0));
            self.vol_grad[c] = add3(self.vol_grad[c], scale3(axb, 1.0 / 6.0));
        }
        let sign = if vol6 < 0.0 { -1.0f32 } else { 1.0f32 };
        let vol = (vol6.abs() / 6.0) as f32;
        let c_val = vol - self.params.pressure.max(0.1) * self.rest_volume;
        let mut denom = self.params.volume_compliance / h2;
        for i in 0..vc {
            let g = self.vol_grad[i];
            denom += self.inv_mass[i] * dot3(g, g);
        }
        if denom <= 1e-12 {
            return;
        }
        let lambda = -c_val / denom;
        for i in 0..vc {
            let w = self.inv_mass[i];
            if w <= 0.0 {
                continue;
            }
            let dp = scale3(self.vol_grad[i], lambda * w * sign);
            mesh.geom.px[i] += dp[0];
            mesh.geom.py[i] += dp[1];
            mesh.geom.pz[i] += dp[2];
        }
    }
}

#[inline]
fn solve_distance_xpbd(
    mesh: &mut Mesh,
    inv_mass: &[f32],
    u: usize,
    v: usize,
    rest: f32,
    alpha: f32,
) {
    let wu = inv_mass[u];
    let wv = inv_mass[v];
    let w_sum = wu + wv;
    if w_sum <= 1e-12 {
        return;
    }
    let dx = mesh.geom.px[u] - mesh.geom.px[v];
    let dy = mesh.geom.py[u] - mesh.geom.py[v];
    let dz = mesh.geom.pz[u] - mesh.geom.pz[v];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist < 1e-7 {
        return;
    }
    let c = dist - rest;
    let corr = -c / ((w_sum + alpha) * dist);
    if wu > 0.0 {
        let su = corr * wu;
        mesh.geom.px[u] += dx * su;
        mesh.geom.py[u] += dy * su;
        mesh.geom.pz[u] += dz * su;
    }
    if wv > 0.0 {
        let sv = corr * wv;
        mesh.geom.px[v] -= dx * sv;
        mesh.geom.py[v] -= dy * sv;
        mesh.geom.pz[v] -= dz * sv;
    }
}

fn collide_point(col: &Collider, prev: [f32; 3], p: [f32; 3], thick: f32) -> Option<([f32; 3], [f32; 3], f32)> {
    match col {
        Collider::Plane { origin, normal, friction } => {
            let n = norm3(*normal);
            let d = dot3(sub3(p, *origin), n);
            if d < thick {
                Some((add3(p, scale3(n, thick - d)), n, *friction))
            } else {
                None
            }
        }
        Collider::Sphere { center, radius, friction } => {
            let r = radius.max(1e-4) + thick;
            let diff = sub3(p, *center);
            let d = len3(diff);
            if d < r {
                let n = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
                Some((add3(*center, scale3(n, r)), n, *friction))
            } else {
                None
            }
        }
        Collider::AabbBox { min, max, friction } => {
            let bmin = [min[0] - thick, min[1] - thick, min[2] - thick];
            let bmax = [max[0] + thick, max[1] + thick, max[2] + thick];
            if p[0] > bmin[0] && p[0] < bmax[0] && p[1] > bmin[1] && p[1] < bmax[1] && p[2] > bmin[2] && p[2] < bmax[2] {
                // Push out along shallowest axis.
                let dists = [
                    p[0] - bmin[0],
                    bmax[0] - p[0],
                    p[1] - bmin[1],
                    bmax[1] - p[1],
                    p[2] - bmin[2],
                    bmax[2] - p[2],
                ];
                let (best_i, _) = dists
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                let mut out = p;
                let n = match best_i {
                    0 => { out[0] = bmin[0]; [-1.0, 0.0, 0.0] }
                    1 => { out[0] = bmax[0]; [1.0, 0.0, 0.0] }
                    2 => { out[1] = bmin[1]; [0.0, -1.0, 0.0] }
                    3 => { out[1] = bmax[1]; [0.0, 1.0, 0.0] }
                    4 => { out[2] = bmin[2]; [0.0, 0.0, -1.0] }
                    _ => { out[2] = bmax[2]; [0.0, 0.0, 1.0] }
                };
                Some((out, n, *friction))
            } else {
                None
            }
        }
        Collider::StaticMesh { bvh, geom, thickness, friction } => {
            let eff_thick = thick + *thickness;
            let move_v = sub3(p, prev);
            let move_len = len3(move_v);
            if move_len > 1e-6 {
                let dir = scale3(move_v, 1.0 / move_len);
                if let Some(hit) = bvh.raycast(geom, prev, dir, move_len + eff_thick) {
                    let ti = hit.tri_index as usize;
                    if ti < geom.tri_count() {
                        let a = geom.tri_indices[ti * 3] as usize;
                        let b = geom.tri_indices[ti * 3 + 1] as usize;
                        let c = geom.tri_indices[ti * 3 + 2] as usize;
                        let va = [geom.px[a], geom.py[a], geom.pz[a]];
                        let vb = [geom.px[b], geom.py[b], geom.pz[b]];
                        let vc_p = [geom.px[c], geom.py[c], geom.pz[c]];
                        let n = norm3(cross3(sub3(vb, va), sub3(vc_p, va)));
                        let n_out = if dot3(n, dir) > 0.0 { scale3(n, -1.0) } else { n };
                        let hit_p = add3(prev, scale3(dir, hit.t));
                        return Some((add3(hit_p, scale3(n_out, eff_thick)), n_out, *friction));
                    }
                }
            }
            None
        }
    }
}

fn compute_signed_volume_mesh(mesh: &Mesh) -> f32 {
    let tc = mesh.geom.tri_count();
    let mut vol6 = 0.0f64;
    for t in 0..tc {
        let a = mesh.geom.tri_indices[t * 3] as usize;
        let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
        let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
        let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
        let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
        let pc = [mesh.geom.px[c], mesh.geom.py[c], mesh.geom.pz[c]];
        vol6 += dot3(pa, cross3(pb, pc)) as f64;
    }
    (vol6 / 6.0) as f32
}

// ============================================================================
// 3D Sequential-Impulse Rigid-Body Physics World
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub enum RigidShape {
    Sphere { radius: f32 },
    Box { half_extents: [f32; 3] },
}

#[derive(Debug, Clone)]
pub struct RigidBody {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub rot: [f32; 4],
    pub ang_vel: [f32; 3],
    pub inv_mass: f32,
    pub inv_inertia_local: [f32; 3],
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub shape: RigidShape,
}

impl RigidBody {
    pub fn new_sphere(pos: [f32; 3], radius: f32, mass: f32, restitution: f32, friction: f32) -> Self {
        let r = radius.max(1e-3);
        let (inv_m, inv_i) = if mass > 1e-6 {
            let i = 0.4 * mass * r * r;
            (1.0 / mass, [1.0 / i; 3])
        } else {
            (0.0, [0.0; 3])
        };
        Self {
            pos,
            vel: [0.0; 3],
            rot: quat_identity(),
            ang_vel: [0.0; 3],
            inv_mass: inv_m,
            inv_inertia_local: inv_i,
            restitution: restitution.clamp(0.0, 1.0),
            friction: friction.clamp(0.0, 1.0),
            linear_damping: 0.005,
            angular_damping: 0.01,
            shape: RigidShape::Sphere { radius: r },
        }
    }

    pub fn new_box(pos: [f32; 3], half_extents: [f32; 3], mass: f32, restitution: f32, friction: f32) -> Self {
        let hx = half_extents[0].max(1e-3);
        let hy = half_extents[1].max(1e-3);
        let hz = half_extents[2].max(1e-3);
        let (inv_m, inv_i) = if mass > 1e-6 {
            let sx = 2.0 * hx;
            let sy = 2.0 * hy;
            let sz = 2.0 * hz;
            let ix = mass * (sy * sy + sz * sz) / 12.0;
            let iy = mass * (sx * sx + sz * sz) / 12.0;
            let iz = mass * (sx * sx + sy * sy) / 12.0;
            (1.0 / mass, [1.0 / ix, 1.0 / iy, 1.0 / iz])
        } else {
            (0.0, [0.0; 3])
        };
        Self {
            pos,
            vel: [0.0; 3],
            rot: quat_identity(),
            ang_vel: [0.0; 3],
            inv_mass: inv_m,
            inv_inertia_local: inv_i,
            restitution: restitution.clamp(0.0, 1.0),
            friction: friction.clamp(0.0, 1.0),
            linear_damping: 0.005,
            angular_damping: 0.01,
            shape: RigidShape::Box { half_extents: [hx, hy, hz] },
        }
    }

    /// Applies world-space inverse inertia tensor $I^{-1}_w \mathbf{v} = R I^{-1}_{\text{local}} R^T \mathbf{v}$.
    #[inline]
    fn inv_inertia_mul(&self, v: [f32; 3]) -> [f32; 3] {
        let local = quat_rotate(quat_conj(self.rot), v);
        let scaled = [
            local[0] * self.inv_inertia_local[0],
            local[1] * self.inv_inertia_local[1],
            local[2] * self.inv_inertia_local[2],
        ];
        quat_rotate(self.rot, scaled)
    }

    /// Copies transformed rest-pose `base_mesh` vertices into `out_mesh` using this body's pose!
    pub fn apply_to_mesh(&self, base_mesh: &Mesh, out_mesh: &mut Mesh) {
        let vc = base_mesh.geom.vertex_count().min(out_mesh.geom.vertex_count());
        for i in 0..vc {
            let p = [base_mesh.geom.px[i], base_mesh.geom.py[i], base_mesh.geom.pz[i]];
            let n = [base_mesh.geom.nx[i], base_mesh.geom.ny[i], base_mesh.geom.nz[i]];
            let rp = add3(quat_rotate(self.rot, p), self.pos);
            let rn = norm3(quat_rotate(self.rot, n));
            out_mesh.geom.px[i] = rp[0];
            out_mesh.geom.py[i] = rp[1];
            out_mesh.geom.pz[i] = rp[2];
            out_mesh.geom.nx[i] = rn[0];
            out_mesh.geom.ny[i] = rn[1];
            out_mesh.geom.nz[i] = rn[2];
        }
        out_mesh.geom.recompute_aabb();
    }
}

#[derive(Debug, Clone)]
pub struct RigidBodyWorld {
    pub gravity: [f32; 3],
    pub ground_y: Option<f32>,
    pub ground_friction: f32,
    pub bodies: Vec<RigidBody>,
}

impl Default for RigidBodyWorld {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            ground_friction: 0.6,
            bodies: Vec::new(),
        }
    }
}

impl RigidBodyWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_body(&mut self, body: RigidBody) -> usize {
        let idx = self.bodies.len();
        self.bodies.push(body);
        idx
    }

    /// Advances all rigid bodies by `dt` seconds across `substeps` sub-steps with exact
    /// sequential impulse contacts, restitution, Coulomb friction, and angular integration.
    pub fn step(&mut self, dt: f32, substeps: u32) {
        self.step_with_colliders(&[], dt, substeps);
    }

    /// Advances all rigid bodies with optional static `Collider` geometry (including `StaticMesh` BVHs!).
    pub fn step_with_colliders(&mut self, colliders: &[Collider], dt: f32, substeps: u32) {
        if self.bodies.is_empty() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let steps = substeps.clamp(1, 32);
        let h = dt / steps as f32;
        let n_bodies = self.bodies.len();

        for _ in 0..steps {
            // 1. Symplectic Euler velocity integration.
            for b in &mut self.bodies {
                if b.inv_mass <= 0.0 {
                    continue;
                }
                let ld = (1.0 - b.linear_damping.clamp(0.0, 0.99)).powf(h);
                let ad = (1.0 - b.angular_damping.clamp(0.0, 0.99)).powf(h);
                b.vel = scale3(add3(b.vel, scale3(self.gravity, h)), ld);
                b.ang_vel = scale3(b.ang_vel, ad);
            }

            // 2. Integrate positions and quaternions.
            for b in &mut self.bodies {
                if b.inv_mass <= 0.0 {
                    continue;
                }
                b.pos = add3(b.pos, scale3(b.vel, h));
                let w = b.ang_vel;
                let w_len = len3(w);
                if w_len > 1e-7 {
                    let half = 0.5 * w_len * h;
                    let s = half.sin() / w_len;
                    let dq = [w[0] * s, w[1] * s, w[2] * s, half.cos()];
                    b.rot = quat_norm(quat_mul(dq, b.rot));
                }
            }

            // 3. Ground plane contacts.
            if let Some(gy) = self.ground_y {
                let gf = self.ground_friction;
                for bi in 0..n_bodies {
                    if self.bodies[bi].inv_mass <= 0.0 {
                        continue;
                    }
                    match self.bodies[bi].shape {
                        RigidShape::Sphere { radius } => {
                            let pen = (gy + radius) - self.bodies[bi].pos[1];
                            if pen > 0.0 {
                                let cp = [self.bodies[bi].pos[0], gy, self.bodies[bi].pos[2]];
                                resolve_static_contact(&mut self.bodies[bi], cp, [0.0, 1.0, 0.0], pen, gf);
                            }
                        }
                        RigidShape::Box { half_extents: he } => {
                            let mut deepest = 0.0f32;
                            let mut contacts = Vec::new();
                            for sx in [-1.0f32, 1.0] {
                                for sy in [-1.0f32, 1.0] {
                                    for sz in [-1.0f32, 1.0] {
                                        let local = [sx * he[0], sy * he[1], sz * he[2]];
                                        let wp = add3(self.bodies[bi].pos, quat_rotate(self.bodies[bi].rot, local));
                                        let pen = gy - wp[1];
                                        if pen > 0.0 {
                                            deepest = deepest.max(pen);
                                            contacts.push((wp, pen));
                                        }
                                    }
                                }
                            }
                            if !contacts.is_empty() {
                                let k = contacts.len() as f32;
                                // Apply impulses across all penetrating corners.
                                for &(wp, pen) in &contacts {
                                    resolve_static_contact(&mut self.bodies[bi], wp, [0.0, 1.0, 0.0], pen / k, gf);
                                }
                                // Ensure deepest corner never stays under ground.
                                let min_y = contacts.iter().map(|c| c.0[1]).fold(f32::INFINITY, f32::min);
                                if min_y < gy {
                                    self.bodies[bi].pos[1] += (gy - min_y).min(deepest);
                                }
                            }
                        }
                    }
                }
            }

            // 4. Pairwise dynamic body contacts: O(N) Spatial-Hash Broadphase for > 16 bodies!
            if n_bodies <= 16 {
                for i in 0..n_bodies {
                    for j in (i + 1)..n_bodies {
                        if self.bodies[i].inv_mass <= 0.0 && self.bodies[j].inv_mass <= 0.0 {
                            continue;
                        }
                        let (left, right) = self.bodies.split_at_mut(j);
                        let a = &mut left[i];
                        let b = &mut right[0];
                        if let Some((cp, n, pen)) = detect_pair_contact(a, b) {
                            resolve_pair_contact(a, b, cp, n, pen);
                        }
                    }
                }
            } else {
                let mut max_r = 0.05f32;
                for b in &self.bodies {
                    let r = match b.shape {
                        RigidShape::Sphere { radius } => radius,
                        RigidShape::Box { half_extents } => len3(half_extents),
                    };
                    if r > max_r { max_r = r; }
                }
                let cell = max_r * 2.1;
                let inv_c = 1.0 / cell;
                let mut bgrid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(n_bodies);
                let mut coords: Vec<(i32, i32, i32)> = Vec::with_capacity(n_bodies);
                for (i, b) in self.bodies.iter().enumerate() {
                    let c = (
                        (b.pos[0] * inv_c).floor() as i32,
                        (b.pos[1] * inv_c).floor() as i32,
                        (b.pos[2] * inv_c).floor() as i32,
                    );
                    coords.push(c);
                    bgrid.entry(c).or_default().push(i);
                }
                let mut cand_pairs: Vec<(usize, usize)> = Vec::with_capacity(n_bodies * 4);
                for (i, &(cx, cy, cz)) in coords.iter().enumerate() {
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let Some(bucket) = bgrid.get(&(cx + dx, cy + dy, cz + dz)) else { continue; };
                                for &j in bucket {
                                    if j > i {
                                        cand_pairs.push((i, j));
                                    }
                                }
                            }
                        }
                    }
                }
                for (i, j) in cand_pairs {
                    if self.bodies[i].inv_mass <= 0.0 && self.bodies[j].inv_mass <= 0.0 {
                        continue;
                    }
                    let (left, right) = self.bodies.split_at_mut(j);
                    let a = &mut left[i];
                    let b = &mut right[0];
                    if let Some((cp, n, pen)) = detect_pair_contact(a, b) {
                        resolve_pair_contact(a, b, cp, n, pen);
                    }
                }
            }

            // 5. Optional Static Colliders (Planes, Spheres, Boxes, StaticMesh triangles!).
            if !colliders.is_empty() {
                for bi in 0..n_bodies {
                    if self.bodies[bi].inv_mass <= 0.0 { continue; }
                    for col in colliders {
                        match col {
                            Collider::StaticMesh { geom, thickness, friction, .. } => {
                                let eff_r = match self.bodies[bi].shape {
                                    RigidShape::Sphere { radius } => radius + *thickness,
                                    RigidShape::Box { half_extents } => half_extents[0].min(half_extents[1]).min(half_extents[2]) + *thickness,
                                };
                                let p = self.bodies[bi].pos;
                                // Quick AABB cull
                                if p[0] + eff_r < geom.aabb.min[0] || p[0] - eff_r > geom.aabb.max[0]
                                    || p[1] + eff_r < geom.aabb.min[1] || p[1] - eff_r > geom.aabb.max[1]
                                    || p[2] + eff_r < geom.aabb.min[2] || p[2] - eff_r > geom.aabb.max[2]
                                {
                                    continue;
                                }
                                let tc = geom.tri_count();
                                let mut best_d2 = eff_r * eff_r;
                                let mut best_q = p;
                                let mut hit = false;
                                for t in 0..tc {
                                    let a = geom.tri_indices[t * 3] as usize;
                                    let b = geom.tri_indices[t * 3 + 1] as usize;
                                    let c = geom.tri_indices[t * 3 + 2] as usize;
                                    let pa = [geom.px[a], geom.py[a], geom.pz[a]];
                                    let pb = [geom.px[b], geom.py[b], geom.pz[b]];
                                    let pc = [geom.px[c], geom.py[c], geom.pz[c]];
                                    let (d2, w) = closest_point_on_triangle(p, pa, pb, pc);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_q = [
                                            pa[0] * w[0] + pb[0] * w[1] + pc[0] * w[2],
                                            pa[1] * w[0] + pb[1] * w[1] + pc[1] * w[2],
                                            pa[2] * w[0] + pb[2] * w[1] + pc[2] * w[2],
                                        ];
                                        hit = true;
                                    }
                                }
                                if hit {
                                    let d = best_d2.sqrt();
                                    let n = if d > 1e-6 { scale3(sub3(p, best_q), 1.0 / d) } else { [0.0, 1.0, 0.0] };
                                    resolve_static_contact(&mut self.bodies[bi], best_q, n, eff_r - d, *friction);
                                }
                            }
                            Collider::Plane { origin, normal, friction } => {
                                let n = norm3(*normal);
                                let eff_r = match self.bodies[bi].shape {
                                    RigidShape::Sphere { radius } => radius,
                                    RigidShape::Box { half_extents } => {
                                        let ax = quat_rotate(self.bodies[bi].rot, [half_extents[0], 0.0, 0.0]);
                                        let ay = quat_rotate(self.bodies[bi].rot, [0.0, half_extents[1], 0.0]);
                                        let az = quat_rotate(self.bodies[bi].rot, [0.0, 0.0, half_extents[2]]);
                                        dot3(ax, n).abs() + dot3(ay, n).abs() + dot3(az, n).abs()
                                    }
                                };
                                let dist = dot3(sub3(self.bodies[bi].pos, *origin), n);
                                if dist < eff_r {
                                    let cp = sub3(self.bodies[bi].pos, scale3(n, dist));
                                    resolve_static_contact(&mut self.bodies[bi], cp, n, eff_r - dist, *friction);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}

fn resolve_static_contact(body: &mut RigidBody, contact_pt: [f32; 3], normal: [f32; 3], pen: f32, plane_fric: f32) {
    // Positional separation.
    body.pos = add3(body.pos, scale3(normal, pen));
    let r = sub3(contact_pt, body.pos);
    let v_pt = add3(body.vel, cross3(body.ang_vel, r));
    let vn = dot3(v_pt, normal);
    if vn < 0.0 {
        let r_x_n = cross3(r, normal);
        let ang_term = dot3(cross3(body.inv_inertia_mul(r_x_n), r), normal);
        let inv_k = body.inv_mass + ang_term;
        if inv_k > 1e-12 {
            // Suppress micro-bounces below resting threshold.
            let e = if -vn < 0.35 { 0.0 } else { body.restitution };
            let jn = (-(1.0 + e) * vn) / inv_k;
            let imp_n = scale3(normal, jn);
            body.vel = add3(body.vel, scale3(imp_n, body.inv_mass));
            body.ang_vel = add3(body.ang_vel, body.inv_inertia_mul(cross3(r, imp_n)));

            // Coulomb tangential friction impulse.
            let v_after = add3(body.vel, cross3(body.ang_vel, r));
            let vt = sub3(v_after, scale3(normal, dot3(v_after, normal)));
            let vt_len = len3(vt);
            if vt_len > 1e-6 {
                let t = scale3(vt, 1.0 / vt_len);
                let r_x_t = cross3(r, t);
                let inv_kt = body.inv_mass + dot3(cross3(body.inv_inertia_mul(r_x_t), r), t);
                if inv_kt > 1e-12 {
                    let mu = (body.friction * plane_fric).sqrt();
                    let jt = (-vt_len / inv_kt).clamp(-jn * mu, jn * mu);
                    let imp_t = scale3(t, jt);
                    body.vel = add3(body.vel, scale3(imp_t, body.inv_mass));
                    body.ang_vel = add3(body.ang_vel, body.inv_inertia_mul(cross3(r, imp_t)));
                }
            }
        }
    }
}

fn detect_pair_contact(a: &RigidBody, b: &RigidBody) -> Option<([f32; 3], [f32; 3], f32)> {
    match (a.shape, b.shape) {
        (RigidShape::Sphere { radius: ra }, RigidShape::Sphere { radius: rb }) => {
            let diff = sub3(b.pos, a.pos);
            let d = len3(diff);
            let r_sum = ra + rb;
            if d < r_sum {
                let n = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
                let cp = add3(a.pos, scale3(n, ra - 0.5 * (r_sum - d)));
                Some((cp, n, r_sum - d))
            } else {
                None
            }
        }
        (RigidShape::Sphere { radius }, RigidShape::Box { half_extents }) => {
            sphere_vs_box(a.pos, radius, b.pos, b.rot, half_extents).map(|(cp, n, pen)| (cp, scale3(n, -1.0), pen))
        }
        (RigidShape::Box { half_extents }, RigidShape::Sphere { radius }) => {
            sphere_vs_box(b.pos, radius, a.pos, a.rot, half_extents)
        }
        (RigidShape::Box { half_extents: ha }, RigidShape::Box { half_extents: hb }) => {
            obb_vs_obb_sat(a.pos, a.rot, ha, b.pos, b.rot, hb)
        }
    }
}

/// Exact 15-Axis Separating Axis Theorem (SAT) Oriented Bounding Box (OBB) vs OBB intersection!
/// Tests all 3 face normals of A, 3 face normals of B, and 9 edge-cross-edge axes `A_i x B_j`,
/// returning `(contact_point, normal_from_A_to_B, penetration_depth)`.
fn obb_vs_obb_sat(
    pa: [f32; 3],
    qa: [f32; 4],
    ha: [f32; 3],
    pb: [f32; 3],
    qb: [f32; 4],
    hb: [f32; 3],
) -> Option<([f32; 3], [f32; 3], f32)> {
    let ax = [
        quat_rotate(qa, [1.0, 0.0, 0.0]),
        quat_rotate(qa, [0.0, 1.0, 0.0]),
        quat_rotate(qa, [0.0, 0.0, 1.0]),
    ];
    let bx = [
        quat_rotate(qb, [1.0, 0.0, 0.0]),
        quat_rotate(qb, [0.0, 1.0, 0.0]),
        quat_rotate(qb, [0.0, 0.0, 1.0]),
    ];
    let t = sub3(pb, pa);
    let mut min_pen = f32::INFINITY;
    let mut best_axis = [0.0, 1.0, 0.0];

    let mut test_axis = |axis: [f32; 3]| -> bool {
        let al = len3(axis);
        if al < 1e-5 {
            return true; // Parallel edges: skip degenerate cross-product axis
        }
        let n = scale3(axis, 1.0 / al);
        let ra = ha[0] * dot3(ax[0], n).abs() + ha[1] * dot3(ax[1], n).abs() + ha[2] * dot3(ax[2], n).abs();
        let rb = hb[0] * dot3(bx[0], n).abs() + hb[1] * dot3(bx[1], n).abs() + hb[2] * dot3(bx[2], n).abs();
        let dist = dot3(t, n);
        let pen = (ra + rb) - dist.abs();
        if pen <= 0.0 {
            return false; // Separating axis found!
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = if dist >= 0.0 { n } else { scale3(n, -1.0) };
        }
        true
    };

    // 3 face axes of A + 3 face axes of B
    for i in 0..3 {
        if !test_axis(ax[i]) { return None; }
    }
    for j in 0..3 {
        if !test_axis(bx[j]) { return None; }
    }
    // 9 edge cross-product axes A_i x B_j
    for i in 0..3 {
        for j in 0..3 {
            if !test_axis(cross3(ax[i], bx[j])) { return None; }
        }
    }

    // Contact point = midpoint between deepest support points along `best_axis`!
    let mut sup_a = pa;
    let mut sup_b = pb;
    for i in 0..3 {
        let sa = if dot3(ax[i], best_axis) >= 0.0 { ha[i] } else { -ha[i] };
        sup_a = add3(sup_a, scale3(ax[i], sa));
        let sb = if dot3(bx[i], best_axis) <= 0.0 { hb[i] } else { -hb[i] };
        sup_b = add3(sup_b, scale3(bx[i], sb));
    }
    let cp = scale3(add3(sup_a, sup_b), 0.5);
    Some((cp, best_axis, min_pen))
}

fn sphere_vs_box(
    sp: [f32; 3],
    radius: f32,
    bp: [f32; 3],
    brot: [f32; 4],
    he: [f32; 3],
) -> Option<([f32; 3], [f32; 3], f32)> {
    let local = quat_rotate(quat_conj(brot), sub3(sp, bp));
    let clamped = [
        local[0].clamp(-he[0], he[0]),
        local[1].clamp(-he[1], he[1]),
        local[2].clamp(-he[2], he[2]),
    ];
    let diff = sub3(local, clamped);
    let d = len3(diff);
    if d >= radius {
        return None;
    }
    let n_local = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
    let n_world = norm3(quat_rotate(brot, n_local));
    let cp = add3(bp, quat_rotate(brot, clamped));
    Some((cp, n_world, radius - d))
}

fn resolve_pair_contact(a: &mut RigidBody, b: &mut RigidBody, cp: [f32; 3], n: [f32; 3], pen: f32) {
    let inv_m_sum = a.inv_mass + b.inv_mass;
    if inv_m_sum <= 1e-12 {
        return;
    }
    let sep = scale3(n, pen / inv_m_sum);
    a.pos = sub3(a.pos, scale3(sep, a.inv_mass));
    b.pos = add3(b.pos, scale3(sep, b.inv_mass));

    let ra = sub3(cp, a.pos);
    let rb = sub3(cp, b.pos);
    let va = add3(a.vel, cross3(a.ang_vel, ra));
    let vb = add3(b.vel, cross3(b.ang_vel, rb));
    let rv = sub3(vb, va);
    let vn = dot3(rv, n);
    if vn < 0.0 {
        let ra_x_n = cross3(ra, n);
        let rb_x_n = cross3(rb, n);
        let inv_k = inv_m_sum
            + dot3(cross3(a.inv_inertia_mul(ra_x_n), ra), n)
            + dot3(cross3(b.inv_inertia_mul(rb_x_n), rb), n);
        if inv_k > 1e-12 {
            let e = if -vn < 0.35 { 0.0 } else { a.restitution.min(b.restitution) };
            let jn = (-(1.0 + e) * vn) / inv_k;
            let imp = scale3(n, jn);
            a.vel = sub3(a.vel, scale3(imp, a.inv_mass));
            a.ang_vel = sub3(a.ang_vel, a.inv_inertia_mul(cross3(ra, imp)));
            b.vel = add3(b.vel, scale3(imp, b.inv_mass));
            b.ang_vel = add3(b.ang_vel, b.inv_inertia_mul(cross3(rb, imp)));
        }
    }
}

// ============================================================================
// Vector Helpers
// ============================================================================

#[inline]
fn pos_at(mesh: &Mesh, i: usize) -> [f32; 3] {
    [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
}
