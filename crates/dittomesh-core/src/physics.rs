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

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::data_transfer::closest_point_on_triangle;
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity, det_set_with_capacity};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::rigging::{quat_identity, quat_mul, quat_norm};
use crate::scene::Mesh;
use crate::weight_paint::VertexKdTree;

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
    /// Topological 1-ring edge set (packed `u64` keys) so self-collision ignores directly connected cloth neighbors.
    adj_pairs: DetHashSet<u64>,
    rest_volume: f32,
    /// Scratch buffers kept to avoid per-substep heap allocations.
    prev_pos: Vec<[f32; 3]>,
    vol_grad: Vec<[f32; 3]>,
    self_col_cands: Vec<u32>,
}

impl ClothSim {
    /// Initializes an XPBD Cloth / Soft-Body simulation directly from `mesh`.
    pub fn from_mesh(mesh: &Mesh, params: ClothParams) -> Self {
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        let mut edge_opp: DetHashMap<u64, (u32, u32, u8)> = det_map_with_capacity(tc * 3 / 2);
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
                let key = if u < v { ((u as u64) << 32) | v as u64 } else { ((v as u64) << 32) | u as u64 };
                edge_opp
                    .entry(key)
                    .and_modify(|e| {
                        if e.2 == 1 {
                            e.1 = opp;
                        }
                        e.2 = e.2.saturating_add(1);
                    })
                    .or_insert((opp, 0, 1));
            }
        }
        for i in 0..vc {
            inv_mass[i] = if area_mass[i] > 1e-8 { 1.0 / area_mass[i] } else { 1.0 };
        }

        let mut stretch_edges = Vec::with_capacity(edge_opp.len());
        let mut bend_edges = Vec::new();
        let mut adj_pairs: DetHashSet<u64> = det_set_with_capacity(edge_opp.len() * 2);
        for (&key, &(opp0, opp1, cnt)) in &edge_opp {
            let u = (key >> 32) as u32;
            let v = (key & 0xFFFF_FFFF) as u32;
            adj_pairs.insert(key);
            let d = len3(sub3(pos_at(mesh, u as usize), pos_at(mesh, v as usize)));
            if d > 1e-6 {
                stretch_edges.push((u, v, d));
            }
            if cnt == 2 && opp0 != opp1 {
                let bkey = if opp0 < opp1 {
                    ((opp0 as u64) << 32) | opp1 as u64
                } else {
                    ((opp1 as u64) << 32) | opp0 as u64
                };
                adj_pairs.insert(bkey);
                let bd = len3(sub3(pos_at(mesh, opp0 as usize), pos_at(mesh, opp1 as usize)));
                if bd > 1e-6 {
                    bend_edges.push((opp0, opp1, bd));
                }
            }
        }
        let rest_volume = if params.use_pressure { compute_signed_volume_mesh(mesh).abs() } else { 0.0 };
        let vol_grad = if params.use_pressure { vec![[0.0; 3]; vc] } else { Vec::new() };
        Self {
            params,
            velocities: vec![[0.0; 3]; vc],
            inv_mass,
            stretch_edges,
            bend_edges,
            adj_pairs,
            rest_volume,
            prev_pos: vec![[0.0; 3]; vc],
            vol_grad,
            self_col_cands: Vec::new(),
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
        let thick = self.params.thickness;
        let fast_colliders: Vec<FastClothCollider<'_>> = colliders
            .iter()
            .map(|c| FastClothCollider::from_collider(c, thick))
            .collect();

        for _ in 0..steps {
            // 1. Apply gravity + optional aerodynamic wind force and predict positions.
            if wind_on {
                const INV_3: f32 = 1.0 / 3.0;
                let wind_k = self.params.wind_drag * (0.5 * INV_3) * h;
                for t in 0..tc {
                    let a = mesh.geom.tri_indices[t * 3] as usize;
                    let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
                    let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
                    let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
                    let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
                    let pc = [mesh.geom.px[c], mesh.geom.py[c], mesh.geom.pz[c]];
                    let cr = cross3(sub3(pb, pa), sub3(pc, pa));
                    let area2_sq = dot3(cr, cr);
                    if area2_sq < 1e-16 {
                        continue;
                    }
                    let v_avg = scale3(add3(add3(self.velocities[a], self.velocities[b]), self.velocities[c]), INV_3);
                    let v_rel = sub3(self.params.wind, v_avg);
                    let impulse = scale3(cr, wind_k * dot3(v_rel, cr) / area2_sq.sqrt());
                    for &vi in &[a, b, c] {
                        let w = self.inv_mass[vi];
                        if w > 0.0 {
                            self.velocities[vi] = add3(self.velocities[vi], scale3(impulse, w));
                        }
                    }
                }
            }

            if vc >= 8192 {
                let px_p = mesh.geom.px.as_mut_ptr() as usize;
                let py_p = mesh.geom.py.as_mut_ptr() as usize;
                let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
                let prev_p = self.prev_pos.as_mut_ptr() as usize;
                let vel_p = self.velocities.as_mut_ptr() as usize;
                let inv_m = &self.inv_mass;
                let grav = self.params.gravity;
                parallel_for(vc, 4096, |s, e| unsafe {
                    let px_ptr = px_p as *mut f32;
                    let py_ptr = py_p as *mut f32;
                    let pz_ptr = pz_p as *mut f32;
                    let prev_ptr = prev_p as *mut [f32; 3];
                    let vel_ptr = vel_p as *mut [f32; 3];
                    for i in s..e {
                        let p = [*px_ptr.add(i), *py_ptr.add(i), *pz_ptr.add(i)];
                        *prev_ptr.add(i) = p;
                        if inv_m[i] <= 0.0 {
                            continue;
                        }
                        let v = scale3(add3(*vel_ptr.add(i), scale3(grav, h)), damp);
                        *vel_ptr.add(i) = v;
                        *px_ptr.add(i) = p[0] + v[0] * h;
                        *py_ptr.add(i) = p[1] + v[1] * h;
                        *pz_ptr.add(i) = p[2] + v[2] * h;
                    }
                });
            } else {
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
            }

            // 2. Solve XPBD stretch distance constraints.
            {
                let geom = &mut mesh.geom;
                let px = &mut geom.px;
                let py = &mut geom.py;
                let pz = &mut geom.pz;
                for &(u, v, rest) in &self.stretch_edges {
                    solve_distance_xpbd(px, py, pz, &self.inv_mass, u as usize, v as usize, rest, alpha_stretch);
                }

                // 3. Solve XPBD isometric bending constraints.
                for &(u, v, rest) in &self.bend_edges {
                    solve_distance_xpbd(px, py, pz, &self.inv_mass, u as usize, v as usize, rest, alpha_bend);
                }
            }

            // 4. Optional Soft-Body Gas Pressure / Volume Preservation constraint!
            if self.params.use_pressure && self.rest_volume > 1e-8 && tc > 0 {
                self.solve_volume_xpbd(mesh, h2);
            }

            // 4b. Optional KD-tree XPBD Cloth Self-Collision (ignores 1-ring/bend neighbors)!
            if self.params.enable_self_collision && self.params.self_thickness > 1e-5 {
                let st = self.params.self_thickness;
                let st2 = st * st;
                let tree = VertexKdTree::build(&mesh.geom);
                for i in 0..vc {
                    let wi = self.inv_mass[i];
                    let pi = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
                    let qmin = [pi[0] - st, pi[1] - st, pi[2] - st];
                    let qmax = [pi[0] + st, pi[1] + st, pi[2] + st];
                    tree.query_aabb(qmin, qmax, &mut self.self_col_cands);
                    for &ju in &self.self_col_cands {
                        let j = ju as usize;
                        if j <= i {
                            continue;
                        }
                        let wj = self.inv_mass[j];
                        let w_sum = wi + wj;
                        if w_sum <= 1e-12 {
                            continue;
                        }
                        let dxv = mesh.geom.px[i] - mesh.geom.px[j];
                        let dyv = mesh.geom.py[i] - mesh.geom.py[j];
                        let dzv = mesh.geom.pz[i] - mesh.geom.pz[j];
                        let d2 = dxv * dxv + dyv * dyv + dzv * dzv;
                        if d2 < st2 && d2 > 1e-12 {
                            if self.adj_pairs.contains(&(((i as u64) << 32) | j as u64)) {
                                continue;
                            }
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

            // 5. Resolve collisions against all colliders (with friction).
            if !fast_colliders.is_empty() {
                let cols = &fast_colliders;
                if vc >= 2048 {
                    let px_p = mesh.geom.px.as_mut_ptr() as usize;
                    let py_p = mesh.geom.py.as_mut_ptr() as usize;
                    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
                    let inv_m = &self.inv_mass;
                    let prev_p = &self.prev_pos;
                    parallel_for(vc, 512, |s, e| unsafe {
                        let px_ptr = px_p as *mut f32;
                        let py_ptr = py_p as *mut f32;
                        let pz_ptr = pz_p as *mut f32;
                        for i in s..e {
                            if inv_m[i] <= 0.0 {
                                continue;
                            }
                            let mut p = [*px_ptr.add(i), *py_ptr.add(i), *pz_ptr.add(i)];
                            let prev = prev_p[i];
                            for col in cols {
                                if let Some((pushed, n, one_minus_fric)) = collide_point_fast(col, prev, p) {
                                    let disp = sub3(pushed, prev);
                                    let vn = dot3(disp, n);
                                    let vt = sub3(disp, scale3(n, vn));
                                    p = add3(prev, add3(scale3(n, vn), scale3(vt, one_minus_fric)));
                                }
                            }
                            *px_ptr.add(i) = p[0];
                            *py_ptr.add(i) = p[1];
                            *pz_ptr.add(i) = p[2];
                        }
                    });
                } else {
                    for i in 0..vc {
                        if self.inv_mass[i] <= 0.0 {
                            continue;
                        }
                        let mut p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
                        let prev = self.prev_pos[i];
                        for col in cols {
                            if let Some((pushed, n, one_minus_fric)) = collide_point_fast(col, prev, p) {
                                // Tangential friction pulls displacement along contact plane back toward prev.
                                let disp = sub3(pushed, prev);
                                let vn = dot3(disp, n);
                                let vt = sub3(disp, scale3(n, vn));
                                p = add3(prev, add3(scale3(n, vn), scale3(vt, one_minus_fric)));
                            }
                        }
                        mesh.geom.px[i] = p[0];
                        mesh.geom.py[i] = p[1];
                        mesh.geom.pz[i] = p[2];
                    }
                }
            }

            // 6. Derive XPBD velocities from corrected positions.
            let inv_h = 1.0 / h;
            if vc >= 8192 {
                let px_r = &mesh.geom.px;
                let py_r = &mesh.geom.py;
                let pz_r = &mesh.geom.pz;
                let prev_r = &self.prev_pos;
                let inv_m = &self.inv_mass;
                let vel_p = self.velocities.as_mut_ptr() as usize;
                parallel_for(vc, 4096, |s, e| unsafe {
                    let vel_ptr = vel_p as *mut [f32; 3];
                    for i in s..e {
                        *vel_ptr.add(i) = if inv_m[i] <= 0.0 {
                            [0.0; 3]
                        } else {
                            let prev = prev_r[i];
                            [(px_r[i] - prev[0]) * inv_h, (py_r[i] - prev[1]) * inv_h, (pz_r[i] - prev[2]) * inv_h]
                        };
                    }
                });
            } else {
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
        }

        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
    }

    fn solve_volume_xpbd(&mut self, mesh: &mut Mesh, h2: f32) {
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        if self.vol_grad.len() < vc {
            self.vol_grad.resize(vc, [0.0; 3]);
        }
        self.vol_grad[..vc].fill([0.0; 3]);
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
            self.vol_grad[a] = add3(self.vol_grad[a], bxc);
            self.vol_grad[b] = add3(self.vol_grad[b], cxa);
            self.vol_grad[c] = add3(self.vol_grad[c], axb);
        }
        const INV_6: f32 = 1.0 / 6.0;
        let sign = if vol6 < 0.0 { -1.0f32 } else { 1.0f32 };
        let vol = (vol6.abs() * (1.0 / 6.0)) as f32;
        let c_val = vol - self.params.pressure.max(0.1) * self.rest_volume;
        let mut denom = self.params.volume_compliance / h2;
        for i in 0..vc {
            let g = scale3(self.vol_grad[i], INV_6);
            self.vol_grad[i] = g;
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
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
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
    let dx = px[u] - px[v];
    let dy = py[u] - py[v];
    let dz = pz[u] - pz[v];
    let d2 = dx * dx + dy * dy + dz * dz;
    if d2 < 1e-14 {
        return;
    }
    let dist = d2.sqrt();
    let c = dist - rest;
    let corr = -c / ((w_sum + alpha) * dist);
    if wu > 0.0 {
        let su = corr * wu;
        px[u] += dx * su;
        py[u] += dy * su;
        pz[u] += dz * su;
    }
    if wv > 0.0 {
        let sv = corr * wv;
        px[v] -= dx * sv;
        py[v] -= dy * sv;
        pz[v] -= dz * sv;
    }
}

enum FastClothCollider<'a> {
    Plane {
        origin: [f32; 3],
        normal: [f32; 3],
        thick: f32,
        one_minus_fric: f32,
    },
    Sphere {
        center: [f32; 3],
        r: f32,
        r2: f32,
        one_minus_fric: f32,
    },
    AabbBox {
        bmin: [f32; 3],
        bmax: [f32; 3],
        one_minus_fric: f32,
    },
    StaticMesh {
        bvh: &'a RayBvh,
        geom: &'a GeometryStore,
        eff_thick: f32,
        one_minus_fric: f32,
    },
}

impl<'a> FastClothCollider<'a> {
    fn from_collider(col: &'a Collider, thick: f32) -> Self {
        match col {
            Collider::Plane { origin, normal, friction } => {
                let n2 = dot3(*normal, *normal);
                let n = if (n2 - 1.0).abs() <= 1e-5 { *normal } else { norm3(*normal) };
                Self::Plane {
                    origin: *origin,
                    normal: n,
                    thick,
                    one_minus_fric: 1.0 - friction.clamp(0.0, 1.0),
                }
            }
            Collider::Sphere { center, radius, friction } => {
                let r = radius.max(1e-4) + thick;
                Self::Sphere {
                    center: *center,
                    r,
                    r2: r * r,
                    one_minus_fric: 1.0 - friction.clamp(0.0, 1.0),
                }
            }
            Collider::AabbBox { min, max, friction } => Self::AabbBox {
                bmin: [min[0] - thick, min[1] - thick, min[2] - thick],
                bmax: [max[0] + thick, max[1] + thick, max[2] + thick],
                one_minus_fric: 1.0 - friction.clamp(0.0, 1.0),
            },
            Collider::StaticMesh { bvh, geom, thickness, friction } => Self::StaticMesh {
                bvh,
                geom,
                eff_thick: thick + *thickness,
                one_minus_fric: 1.0 - friction.clamp(0.0, 1.0),
            },
        }
    }
}

#[inline]
fn collide_point_fast(col: &FastClothCollider<'_>, prev: [f32; 3], p: [f32; 3]) -> Option<([f32; 3], [f32; 3], f32)> {
    match col {
        FastClothCollider::Plane { origin, normal, thick, one_minus_fric } => {
            let n = *normal;
            let d = dot3(sub3(p, *origin), n);
            if d < *thick {
                Some((add3(p, scale3(n, *thick - d)), n, *one_minus_fric))
            } else {
                None
            }
        }
        FastClothCollider::Sphere { center, r, r2, one_minus_fric } => {
            let diff = sub3(p, *center);
            let d2 = dot3(diff, diff);
            if d2 < *r2 {
                let d = d2.sqrt();
                let n = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
                Some((add3(*center, scale3(n, *r)), n, *one_minus_fric))
            } else {
                None
            }
        }
        FastClothCollider::AabbBox { bmin, bmax, one_minus_fric } => {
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
                let mut best_i = 0usize;
                let mut best_d = dists[0];
                for (i, &d) in dists.iter().enumerate().skip(1) {
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                let mut out = p;
                let n = match best_i {
                    0 => { out[0] = bmin[0]; [-1.0, 0.0, 0.0] }
                    1 => { out[0] = bmax[0]; [1.0, 0.0, 0.0] }
                    2 => { out[1] = bmin[1]; [0.0, -1.0, 0.0] }
                    3 => { out[1] = bmax[1]; [0.0, 1.0, 0.0] }
                    4 => { out[2] = bmin[2]; [0.0, 0.0, -1.0] }
                    _ => { out[2] = bmax[2]; [0.0, 0.0, 1.0] }
                };
                Some((out, n, *one_minus_fric))
            } else {
                None
            }
        }
        FastClothCollider::StaticMesh { bvh, geom, eff_thick, one_minus_fric } => {
            let move_v = sub3(p, prev);
            let move_len_sq = dot3(move_v, move_v);
            if move_len_sq > 1e-12 {
                let move_len = move_len_sq.sqrt();
                let dir = scale3(move_v, 1.0 / move_len);
                if let Some(hit) = bvh.raycast(geom, prev, dir, move_len + *eff_thick) {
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
                        return Some((add3(hit_p, scale3(n_out, *eff_thick)), n_out, *one_minus_fric));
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

    /// World-space inverse inertia tensor $I^{-1}_w = R \operatorname{diag}(I^{-1}_{\text{local}}) R^T$.
    #[inline]
    fn inv_inertia_world(&self) -> [[f32; 3]; 3] {
        let [c0, c1, c2] = quat_to_mat3(self.rot);
        let [i0, i1, i2] = self.inv_inertia_local;
        let s0 = [c0[0] * i0, c0[1] * i0, c0[2] * i0];
        let s1 = [c1[0] * i1, c1[1] * i1, c1[2] * i1];
        let s2 = [c2[0] * i2, c2[1] * i2, c2[2] * i2];
        let m00 = s0[0] * c0[0] + s1[0] * c1[0] + s2[0] * c2[0];
        let m01 = s0[0] * c0[1] + s1[0] * c1[1] + s2[0] * c2[1];
        let m02 = s0[0] * c0[2] + s1[0] * c1[2] + s2[0] * c2[2];
        let m11 = s0[1] * c0[1] + s1[1] * c1[1] + s2[1] * c2[1];
        let m12 = s0[1] * c0[2] + s1[1] * c1[2] + s2[1] * c2[2];
        let m22 = s0[2] * c0[2] + s1[2] * c1[2] + s2[2] * c2[2];
        [[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]]
    }

    /// Copies transformed rest-pose `base_mesh` vertices into `out_mesh` using this body's pose!
    pub fn apply_to_mesh(&self, base_mesh: &Mesh, out_mesh: &mut Mesh) {
        let vc = base_mesh.geom.vertex_count().min(out_mesh.geom.vertex_count());
        let [c0, c1, c2] = quat_to_mat3(self.rot);
        let pos = self.pos;
        if vc >= 4096 {
            let bg = &base_mesh.geom;
            let ox_p = out_mesh.geom.px.as_mut_ptr() as usize;
            let oy_p = out_mesh.geom.py.as_mut_ptr() as usize;
            let oz_p = out_mesh.geom.pz.as_mut_ptr() as usize;
            let onx_p = out_mesh.geom.nx.as_mut_ptr() as usize;
            let ony_p = out_mesh.geom.ny.as_mut_ptr() as usize;
            let onz_p = out_mesh.geom.nz.as_mut_ptr() as usize;
            parallel_for(vc, 2048, |s, e| unsafe {
                let (ox, oy, oz) = (ox_p as *mut f32, oy_p as *mut f32, oz_p as *mut f32);
                let (onx, ony, onz) = (onx_p as *mut f32, ony_p as *mut f32, onz_p as *mut f32);
                for i in s..e {
                    let (px, py, pz) = (bg.px[i], bg.py[i], bg.pz[i]);
                    *ox.add(i) = c0[0] * px + c1[0] * py + c2[0] * pz + pos[0];
                    *oy.add(i) = c0[1] * px + c1[1] * py + c2[1] * pz + pos[1];
                    *oz.add(i) = c0[2] * px + c1[2] * py + c2[2] * pz + pos[2];
                    let (nx, ny, nz) = (bg.nx[i], bg.ny[i], bg.nz[i]);
                    let rn = norm3([
                        c0[0] * nx + c1[0] * ny + c2[0] * nz,
                        c0[1] * nx + c1[1] * ny + c2[1] * nz,
                        c0[2] * nx + c1[2] * ny + c2[2] * nz,
                    ]);
                    *onx.add(i) = rn[0];
                    *ony.add(i) = rn[1];
                    *onz.add(i) = rn[2];
                }
            });
        } else {
            let bg = &base_mesh.geom;
            let og = &mut out_mesh.geom;
            for i in 0..vc {
                let (px, py, pz) = (bg.px[i], bg.py[i], bg.pz[i]);
                og.px[i] = c0[0] * px + c1[0] * py + c2[0] * pz + pos[0];
                og.py[i] = c0[1] * px + c1[1] * py + c2[1] * pz + pos[1];
                og.pz[i] = c0[2] * px + c1[2] * py + c2[2] * pz + pos[2];
                let (nx, ny, nz) = (bg.nx[i], bg.ny[i], bg.nz[i]);
                let rn = norm3([
                    c0[0] * nx + c1[0] * ny + c2[0] * nz,
                    c0[1] * nx + c1[1] * ny + c2[1] * nz,
                    c0[2] * nx + c1[2] * ny + c2[2] * nz,
                ]);
                og.nx[i] = rn[0];
                og.ny[i] = rn[1];
                og.nz[i] = rn[2];
            }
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
        let mut sap_aabbs: Vec<([f32; 3], [f32; 3], usize)> =
            if n_bodies > 16 { Vec::with_capacity(n_bodies) } else { Vec::new() };
        let mut cand_pairs: Vec<(usize, usize)> =
            if n_bodies > 16 { Vec::with_capacity(n_bodies * 4) } else { Vec::new() };
        // Precompute substep damping factors once instead of calling powf(h) per body per substep.
        let dampings: Vec<(f32, f32)> = self
            .bodies
            .iter()
            .map(|b| {
                if b.inv_mass <= 0.0 {
                    (1.0, 1.0)
                } else {
                    (
                        (1.0 - b.linear_damping.clamp(0.0, 0.99)).powf(h),
                        (1.0 - b.angular_damping.clamp(0.0, 0.99)).powf(h),
                    )
                }
            })
            .collect();
        let grav_h = scale3(self.gravity, h);
        let plane_normals: Vec<[f32; 3]> = colliders
            .iter()
            .map(|col| match col {
                Collider::Plane { normal, .. } => norm3(*normal),
                _ => [0.0; 3],
            })
            .collect();

        for _ in 0..steps {
            // 1. Symplectic Euler velocity integration.
            for (b, &(ld, ad)) in self.bodies.iter_mut().zip(&dampings) {
                if b.inv_mass <= 0.0 {
                    continue;
                }
                b.vel = scale3(add3(b.vel, grav_h), ld);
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
                    let (sh, ch) = half.sin_cos();
                    let s = sh / w_len;
                    let dq = [w[0] * s, w[1] * s, w[2] * s, ch];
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
                            let [rx, ry, rz] = quat_to_mat3(self.bodies[bi].rot);
                            let ex = scale3(rx, he[0]);
                            let ey = scale3(ry, he[1]);
                            let ez = scale3(rz, he[2]);
                            let pos = self.bodies[bi].pos;
                            if pos[1] - (ex[1].abs() + ey[1].abs() + ez[1].abs()) >= gy {
                                continue;
                            }
                            let mut deepest = 0.0f32;
                            let mut contacts = [([0.0f32; 3], 0.0f32); 8];
                            let mut n_contacts = 0usize;
                            for sx in [-1.0f32, 1.0] {
                                let bx = [pos[0] + sx * ex[0], pos[1] + sx * ex[1], pos[2] + sx * ex[2]];
                                for sy in [-1.0f32, 1.0] {
                                    let bxy = [bx[0] + sy * ey[0], bx[1] + sy * ey[1], bx[2] + sy * ey[2]];
                                    for sz in [-1.0f32, 1.0] {
                                        let wy = bxy[1] + sz * ez[1];
                                        let pen = gy - wy;
                                        if pen > 0.0 {
                                            let wp = [bxy[0] + sz * ez[0], wy, bxy[2] + sz * ez[2]];
                                            deepest = deepest.max(pen);
                                            contacts[n_contacts] = (wp, pen);
                                            n_contacts += 1;
                                        }
                                    }
                                }
                            }
                            if n_contacts > 0 {
                                let k = n_contacts as f32;
                                let mut min_y = f32::INFINITY;
                                for &(wp, pen) in &contacts[..n_contacts] {
                                    min_y = min_y.min(wp[1]);
                                    resolve_static_contact(&mut self.bodies[bi], wp, [0.0, 1.0, 0.0], pen / k, gf);
                                }
                                if min_y < gy {
                                    self.bodies[bi].pos[1] += (gy - min_y).min(deepest);
                                }
                            }
                        }
                    }
                }
            }

            // 4. Pairwise dynamic body contacts: O(N log N + K) 3D AABB Sweep-and-Prune for > 16 bodies.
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
                sap_aabbs.clear();
                for (i, b) in self.bodies.iter().enumerate() {
                    let (min, max) = body_world_aabb(b);
                    sap_aabbs.push((min, max, i));
                }
                sap_aabbs.sort_unstable_by(|a, b| a.0[0].total_cmp(&b.0[0]));
                cand_pairs.clear();
                for a in 0..n_bodies {
                    let (amin, amax, ai) = sap_aabbs[a];
                    for b in (a + 1)..n_bodies {
                        let (bmin, bmax, bi) = sap_aabbs[b];
                        if bmin[0] > amax[0] {
                            break;
                        }
                        if amax[1] >= bmin[1] && amin[1] <= bmax[1]
                            && amax[2] >= bmin[2] && amin[2] <= bmax[2]
                        {
                            let (lo, hi) = if ai < bi { (ai, bi) } else { (bi, ai) };
                            if self.bodies[lo].inv_mass > 0.0 || self.bodies[hi].inv_mass > 0.0 {
                                cand_pairs.push((lo, hi));
                            }
                        }
                    }
                }
                for &(i, j) in &cand_pairs {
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
                    for (ci, col) in colliders.iter().enumerate() {
                        match col {
                            Collider::StaticMesh { bvh, geom, thickness, friction } => {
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
                                let hit_opt = if bvh.is_valid() {
                                    bvh.nearest_triangle(p, Some(eff_r)).map(|(t, d2, w)| {
                                        let a = geom.tri_indices[t * 3] as usize;
                                        let b = geom.tri_indices[t * 3 + 1] as usize;
                                        let c = geom.tri_indices[t * 3 + 2] as usize;
                                        let q = [
                                            geom.px[a] * w[0] + geom.px[b] * w[1] + geom.px[c] * w[2],
                                            geom.py[a] * w[0] + geom.py[b] * w[1] + geom.py[c] * w[2],
                                            geom.pz[a] * w[0] + geom.pz[b] * w[1] + geom.pz[c] * w[2],
                                        ];
                                        (d2, q)
                                    })
                                } else {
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
                                    hit.then_some((best_d2, best_q))
                                };
                                if let Some((best_d2, best_q)) = hit_opt {
                                    let d = best_d2.sqrt();
                                    let n = if d > 1e-6 { scale3(sub3(p, best_q), 1.0 / d) } else { [0.0, 1.0, 0.0] };
                                    resolve_static_contact(&mut self.bodies[bi], best_q, n, eff_r - d, *friction);
                                }
                            }
                            Collider::Plane { origin, friction, .. } => {
                                let n = plane_normals[ci];
                                let eff_r = match self.bodies[bi].shape {
                                    RigidShape::Sphere { radius } => radius,
                                    RigidShape::Box { half_extents } => {
                                        let [ax, ay, az] = quat_to_mat3(self.bodies[bi].rot);
                                        dot3(ax, n).abs() * half_extents[0]
                                            + dot3(ay, n).abs() * half_extents[1]
                                            + dot3(az, n).abs() * half_extents[2]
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
        let inv_i = body.inv_inertia_world();
        let r_x_n = cross3(r, normal);
        let ang_term = dot3(cross3(mat3_mul_vec(&inv_i, r_x_n), r), normal);
        let inv_k = body.inv_mass + ang_term;
        if inv_k > 1e-12 {
            // Suppress micro-bounces below resting threshold.
            let e = if -vn < 0.35 { 0.0 } else { body.restitution };
            let jn = (-(1.0 + e) * vn) / inv_k;
            let imp_n = scale3(normal, jn);
            body.vel = add3(body.vel, scale3(imp_n, body.inv_mass));
            body.ang_vel = add3(body.ang_vel, mat3_mul_vec(&inv_i, cross3(r, imp_n)));

            // Coulomb tangential friction impulse.
            let v_after = add3(body.vel, cross3(body.ang_vel, r));
            let vt = sub3(v_after, scale3(normal, dot3(v_after, normal)));
            let vt_len = len3(vt);
            if vt_len > 1e-6 {
                let t = scale3(vt, 1.0 / vt_len);
                let r_x_t = cross3(r, t);
                let inv_kt = body.inv_mass + dot3(cross3(mat3_mul_vec(&inv_i, r_x_t), r), t);
                if inv_kt > 1e-12 {
                    let mu = (body.friction * plane_fric).sqrt();
                    let jt = (-vt_len / inv_kt).clamp(-jn * mu, jn * mu);
                    let imp_t = scale3(t, jt);
                    body.vel = add3(body.vel, scale3(imp_t, body.inv_mass));
                    body.ang_vel = add3(body.ang_vel, mat3_mul_vec(&inv_i, cross3(r, imp_t)));
                }
            }
        }
    }
}

fn detect_pair_contact(a: &RigidBody, b: &RigidBody) -> Option<([f32; 3], [f32; 3], f32)> {
    match (a.shape, b.shape) {
        (RigidShape::Sphere { radius: ra }, RigidShape::Sphere { radius: rb }) => {
            let diff = sub3(b.pos, a.pos);
            let r_sum = ra + rb;
            let d2 = dot3(diff, diff);
            if d2 < r_sum * r_sum {
                let d = d2.sqrt();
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
    let ax = quat_to_mat3(qa);
    let bx = quat_to_mat3(qb);
    let t = sub3(pb, pa);
    let t_a = [dot3(t, ax[0]), dot3(t, ax[1]), dot3(t, ax[2])];
    let mut r_mat = [[0.0f32; 3]; 3];
    let mut abs_r = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let rij = dot3(ax[i], bx[j]);
            r_mat[i][j] = rij;
            abs_r[i][j] = rij.abs();
        }
    }

    let mut min_pen = f32::INFINITY;
    let mut best_axis = [0.0, 1.0, 0.0];

    // 3 face axes of A (unit length, zero sqrt/div).
    for i in 0..3 {
        let ra = ha[i];
        let rb = hb[0] * abs_r[i][0] + hb[1] * abs_r[i][1] + hb[2] * abs_r[i][2];
        let dist = t_a[i];
        let pen = (ra + rb) - dist.abs();
        if pen <= 0.0 {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = if dist >= 0.0 { ax[i] } else { scale3(ax[i], -1.0) };
        }
    }
    // 3 face axes of B (unit length, zero sqrt/div).
    for j in 0..3 {
        let ra = ha[0] * abs_r[0][j] + ha[1] * abs_r[1][j] + ha[2] * abs_r[2][j];
        let rb = hb[j];
        let dist = dot3(t, bx[j]);
        let pen = (ra + rb) - dist.abs();
        if pen <= 0.0 {
            return None;
        }
        if pen < min_pen {
            min_pen = pen;
            best_axis = if dist >= 0.0 { bx[j] } else { scale3(bx[j], -1.0) };
        }
    }
    // 9 edge cross-product axes A_i x B_j (defer cross3 & sqrt unless actually improving min_pen).
    for i in 0..3 {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        for j in 0..3 {
            let rij = r_mat[i][j];
            let al2 = 1.0 - rij * rij;
            if al2 < 1e-10 {
                continue;
            }
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            let ra_u = ha[i1] * abs_r[i2][j] + ha[i2] * abs_r[i1][j];
            let rb_u = hb[j1] * abs_r[i][j2] + hb[j2] * abs_r[i][j1];
            let dist_u = t_a[i2] * r_mat[i1][j] - t_a[i1] * r_mat[i2][j];
            let pen_u = (ra_u + rb_u) - dist_u.abs();
            if pen_u <= 0.0 {
                return None;
            }
            if pen_u * pen_u < min_pen * min_pen * al2 {
                let axis = cross3(ax[i], bx[j]);
                let al = len3(axis);
                if al >= 1e-5 {
                    let inv_al = 1.0 / al;
                    let pen = pen_u * inv_al;
                    if pen < min_pen {
                        min_pen = pen;
                        let s = if dist_u >= 0.0 { inv_al } else { -inv_al };
                        best_axis = scale3(axis, s);
                    }
                }
            }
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
    let [bx, by, bz] = quat_to_mat3(brot);
    let rel = sub3(sp, bp);
    let local = [dot3(bx, rel), dot3(by, rel), dot3(bz, rel)];
    let clamped = [
        local[0].clamp(-he[0], he[0]),
        local[1].clamp(-he[1], he[1]),
        local[2].clamp(-he[2], he[2]),
    ];
    let diff = sub3(local, clamped);
    let d2 = dot3(diff, diff);
    if d2 >= radius * radius {
        return None;
    }
    let d = d2.sqrt();
    let n_local = if d > 1e-6 { scale3(diff, 1.0 / d) } else { [0.0, 1.0, 0.0] };
    let n_world = norm3([
        bx[0] * n_local[0] + by[0] * n_local[1] + bz[0] * n_local[2],
        bx[1] * n_local[0] + by[1] * n_local[1] + bz[1] * n_local[2],
        bx[2] * n_local[0] + by[2] * n_local[1] + bz[2] * n_local[2],
    ]);
    let cp = [
        bp[0] + bx[0] * clamped[0] + by[0] * clamped[1] + bz[0] * clamped[2],
        bp[1] + bx[1] * clamped[0] + by[1] * clamped[1] + bz[1] * clamped[2],
        bp[2] + bx[2] * clamped[0] + by[2] * clamped[1] + bz[2] * clamped[2],
    ];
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
        let inv_ia = a.inv_inertia_world();
        let inv_ib = b.inv_inertia_world();
        let ra_x_n = cross3(ra, n);
        let rb_x_n = cross3(rb, n);
        let inv_k = inv_m_sum
            + dot3(cross3(mat3_mul_vec(&inv_ia, ra_x_n), ra), n)
            + dot3(cross3(mat3_mul_vec(&inv_ib, rb_x_n), rb), n);
        if inv_k > 1e-12 {
            let e = if -vn < 0.35 { 0.0 } else { a.restitution.min(b.restitution) };
            let jn = (-(1.0 + e) * vn) / inv_k;
            let imp = scale3(n, jn);
            a.vel = sub3(a.vel, scale3(imp, a.inv_mass));
            a.ang_vel = sub3(a.ang_vel, mat3_mul_vec(&inv_ia, cross3(ra, imp)));
            b.vel = add3(b.vel, scale3(imp, b.inv_mass));
            b.ang_vel = add3(b.ang_vel, mat3_mul_vec(&inv_ib, cross3(rb, imp)));
        }
    }
}

// ============================================================================
// Vector Helpers
// ============================================================================

#[inline]
fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn quat_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, yy, zz) = (x * x2, y * y2, z * z2);
    let (xy, xz, yz) = (x * y2, x * z2, y * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        [1.0 - (yy + zz), xy + wz, xz - wy],
        [xy - wz, 1.0 - (xx + zz), yz + wx],
        [xz + wy, yz - wx, 1.0 - (xx + yy)],
    ]
}

fn body_world_aabb(b: &RigidBody) -> ([f32; 3], [f32; 3]) {
    let ext = match b.shape {
        RigidShape::Sphere { radius } => [radius, radius, radius],
        RigidShape::Box { half_extents: he } => {
            let [rx, ry, rz] = quat_to_mat3(b.rot);
            [
                rx[0].abs() * he[0] + ry[0].abs() * he[1] + rz[0].abs() * he[2],
                rx[1].abs() * he[0] + ry[1].abs() * he[1] + rz[1].abs() * he[2],
                rx[2].abs() * he[0] + ry[2].abs() * he[1] + rz[2].abs() * he[2],
            ]
        }
    };
    (
        [b.pos[0] - ext[0], b.pos[1] - ext[1], b.pos[2] - ext[2]],
        [b.pos[0] + ext[0], b.pos[1] + ext[1], b.pos[2] + ext[2]],
    )
}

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

#[cfg(test)]
mod sap_tests {
    use super::*;

    #[test]
    fn rigid_body_sap_handles_heterogeneous_sizes_and_resolves_pair() {
        let mut world = RigidBodyWorld::new();
        world.gravity = [0.0, 0.0, 0.0];
        world.ground_y = None;
        // One huge static box + 24 small spheres so broadphase > 16 triggers SAP.
        world.add_body(RigidBody::new_box([0.0, -50.0, 0.0], [100.0, 1.0, 100.0], 0.0, 0.2, 0.5));
        for k in 0..22 {
            world.add_body(RigidBody::new_sphere([10.0 + k as f32 * 3.0, 5.0, 0.0], 0.25, 1.0, 0.8, 0.2));
        }
        // Two overlapping small spheres at origin moving toward each other.
        let mut a = RigidBody::new_sphere([-0.2, 5.0, 0.0], 0.25, 1.0, 0.9, 0.0);
        a.vel = [2.0, 0.0, 0.0];
        let mut b = RigidBody::new_sphere([0.2, 5.0, 0.0], 0.25, 1.0, 0.9, 0.0);
        b.vel = [-2.0, 0.0, 0.0];
        let ia = world.add_body(a);
        let ib = world.add_body(b);
        world.step(1.0 / 60.0, 4);
        assert!(world.bodies[ia].vel[0] < 0.0, "sphere A must bounce left, got {}", world.bodies[ia].vel[0]);
        assert!(world.bodies[ib].vel[0] > 0.0, "sphere B must bounce right, got {}", world.bodies[ib].vel[0]);
        assert!(world.bodies[ib].pos[0] - world.bodies[ia].pos[0] >= 0.49);
    }

    #[test]
    fn rotated_obb_sat_and_mat3_match_quaternion_rotations() {
        let qa = crate::rigging::quat_from_axis_angle([0.3, 0.8, -0.5], 0.7);
        let qb = crate::rigging::quat_from_axis_angle([-0.6, 0.2, 0.77], 1.1);
        let [c0, c1, c2] = quat_to_mat3(qa);
        for (col, basis) in [(c0, [1.0, 0.0, 0.0]), (c1, [0.0, 1.0, 0.0]), (c2, [0.0, 0.0, 1.0])] {
            let ref_v = crate::rigging::quat_rotate(qa, basis);
            for k in 0..3 {
                assert!((col[k] - ref_v[k]).abs() < 1e-6);
            }
        }
        // Edge-edge penetrating rotated boxes
        let hit = obb_vs_obb_sat([0.0, 0.0, 0.0], qa, [0.5, 0.5, 0.5], [0.85, 0.1, 0.05], qb, [0.5, 0.5, 0.5]);
        assert!(hit.is_some(), "overlapping rotated OBBs must collide");
        let (_, n, pen) = hit.unwrap();
        assert!(pen > 0.0 && (len3(n) - 1.0).abs() < 1e-4);
        // Clearly separated rotated boxes
        let miss = obb_vs_obb_sat([0.0, 0.0, 0.0], qa, [0.5, 0.5, 0.5], [2.5, 0.0, 0.0], qb, [0.5, 0.5, 0.5]);
        assert!(miss.is_none(), "separated rotated OBBs must not collide");
    }
}
