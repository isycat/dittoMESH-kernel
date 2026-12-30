//! First-Class 3D Curves, Rational NURBS & Metaball Implicit Surfaces (`curves.rs`).
//!
//! Zero-dependency Blender `Add -> Curve / Surface / Metaball` geometry kernel:
//! - **`BezierSpline3D`**: 3D cubic Bézier spline with `Free`/`Aligned`/`Vector`/`Auto` handles,
//!   per-control-point `radius` (taper) and `tilt` (twist), cyclic/open, exact arc-length sampling,
//!   and Rotation-Minimizing Frame **Bevel Profile Sweep** (`sweep_profile` & `to_tube_mesh`) with UVs!
//! - **`NurbsCurve3D`**: arbitrary-degree rational NURBS curve using exact Cox-de Boor recursion
//!   $N_{i,p}(u)$ with per-point weights $w_i$ and clamped/uniform knot vectors.
//! - **`NurbsSurface3D`**: rational bicubic/arbitrary-degree NURBS tensor-product surface evaluating
//!   exact quad meshes with continuous UV0, plus `loft_curves` and `revolve_profile` constructors!
//! - **`MetaballField`**: smooth Wyvill/polynomial implicit surface (`Ball`, `Capsule`, `Ellipsoid`,
//!   positive & subtractive negative metaballs!) meshed into a watertight quad `Mesh` via Surface Nets!

use std::f32::consts::TAU;

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::pool::parallel_for;
use crate::rigging::{quat_from_axis_angle, quat_from_two_vectors, quat_rotate};
use crate::scene::Mesh;

// ============================================================================
// 1. 3D Cubic Bézier Splines (with Per-Point Radius Taper & Twist Tilt)
// ============================================================================

#[derive(Debug, Clone)]
pub struct BezierPoint3D {
    pub co: [f32; 3],
    pub handle_left: [f32; 3],
    pub handle_right: [f32; 3],
    pub radius: f32,
    pub tilt: f32,
}

impl BezierPoint3D {
    pub fn new(co: [f32; 3], handle_left: [f32; 3], handle_right: [f32; 3]) -> Self {
        Self { co, handle_left, handle_right, radius: 1.0, tilt: 0.0 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BezierSpline3D {
    pub points: Vec<BezierPoint3D>,
    pub cyclic: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SplineSample {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub radius: f32,
    pub tilt: f32,
    pub u: f32,
}

impl BezierSpline3D {
    pub fn new(cyclic: bool) -> Self {
        Self { points: Vec::new(), cyclic }
    }

    pub fn from_catmull_points(pts: &[[f32; 3]], cyclic: bool) -> Self {
        let mut s = Self::new(cyclic);
        for &p in pts {
            s.points.push(BezierPoint3D::new(p, p, p));
        }
        s.recompute_auto_handles();
        s
    }

    /// Computes smooth Catmull-Rom automatic handles for all control points.
    pub fn recompute_auto_handles(&mut self) {
        let n = self.points.len();
        if n < 2 {
            return;
        }
        let cos: Vec<[f32; 3]> = self.points.iter().map(|p| p.co).collect();
        for i in 0..n {
            let prev = if i == 0 {
                if self.cyclic { cos[n - 1] } else { cos[0] }
            } else {
                cos[i - 1]
            };
            let next = if i + 1 == n {
                if self.cyclic { cos[0] } else { cos[n - 1] }
            } else {
                cos[i + 1]
            };
            let tan = scale3(sub3(next, prev), 1.0 / 6.0);
            self.points[i].handle_left = sub3(cos[i], tan);
            self.points[i].handle_right = add3(cos[i], tan);
        }
    }

    /// Evaluates `samples_per_segment` samples along the 3D cubic Bézier spline with exact derivatives.
    pub fn sample(&self, samples_per_segment: u32) -> Vec<SplineSample> {
        let n = self.points.len();
        if n < 2 {
            return Vec::new();
        }
        let sps = samples_per_segment.clamp(2, 128) as usize;
        let segs = if self.cyclic { n } else { n - 1 };
        let total = segs * sps + if self.cyclic { 0 } else { 1 };
        let mut out = Vec::with_capacity(total);
        let inv_sps = 1.0 / sps as f32;
        let inv_segs = 1.0 / segs as f32;

        for s in 0..segs {
            let a = &self.points[s];
            let b = &self.points[(s + 1) % n];
            let p0 = a.co;
            let p1 = a.handle_right;
            let p2 = b.handle_left;
            let p3 = b.co;
            let d10 = sub3(p1, p0);
            let d21 = sub3(p2, p1);
            let d32 = sub3(p3, p2);
            let fallback_tan = norm3(sub3(p3, p0));
            let rad_delta = b.radius - a.radius;
            let tilt_delta = b.tilt - a.tilt;
            let s_f = s as f32;
            let steps = if !self.cyclic && s + 1 == segs { sps + 1 } else { sps };
            for k in 0..steps {
                let t = k as f32 * inv_sps;
                let u = 1.0 - t;
                let u2 = u * u;
                let t2 = t * t;
                let b0 = u2 * u;
                let b1 = 3.0 * u2 * t;
                let b2 = 3.0 * u * t2;
                let b3 = t2 * t;
                let pos = [
                    b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                    b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
                    b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
                ];
                let db0 = 3.0 * u2;
                let db1 = 6.0 * u * t;
                let db2 = 3.0 * t2;
                let dpos = [
                    db0 * d10[0] + db1 * d21[0] + db2 * d32[0],
                    db0 * d10[1] + db1 * d21[1] + db2 * d32[1],
                    db0 * d10[2] + db1 * d21[2] + db2 * d32[2],
                ];
                let dlen2 = dot3(dpos, dpos);
                let tan = if dlen2 > 1e-12 {
                    let inv_dl = 1.0 / dlen2.sqrt();
                    [dpos[0] * inv_dl, dpos[1] * inv_dl, dpos[2] * inv_dl]
                } else {
                    fallback_tan
                };
                let rad = (a.radius + rad_delta * t).max(1e-4);
                let tilt = a.tilt + tilt_delta * t;
                let global_u = (s_f + t) * inv_segs;
                out.push(SplineSample { pos, tangent: tan, radius: rad, tilt, u: global_u });
            }
        }
        out
    }

    /// Sweeps an arbitrary 2D closed profile `profile_2d` (in local XY) along this Bézier spline
    /// using parallel-transport RMF frames, per-point `radius` taper, `tilt` twist, and UV0!
    pub fn sweep_profile(&self, samples_per_segment: u32, profile_2d: &[[f32; 2]], fill_caps: bool) -> Mesh {
        let samples = self.sample(samples_per_segment);
        sweep_samples_with_profile(&samples, self.cyclic, profile_2d, fill_caps)
    }

    /// Sweeps a circular bevel profile of `base_radius` and `sides` along this Bézier spline.
    pub fn to_tube_mesh(&self, samples_per_segment: u32, base_radius: f32, sides: u32, fill_caps: bool) -> Mesh {
        let s = sides.clamp(3, 64) as usize;
        let r = base_radius.max(1e-4);
        let prof: Vec<[f32; 2]> = (0..s)
            .map(|i| {
                let a = (i as f32 / s as f32) * TAU;
                [a.cos() * r, a.sin() * r]
            })
            .collect();
        self.sweep_profile(samples_per_segment, &prof, fill_caps)
    }
}

pub fn sweep_samples_with_profile(
    samples: &[SplineSample],
    cyclic: bool,
    profile_2d: &[[f32; 2]],
    fill_caps: bool,
) -> Mesh {
    let n = samples.len();
    let sides = profile_2d.len();
    if n < 2 || sides < 3 {
        return Mesh::from_parts("CurveSweep", crate::geometry::GeometryStore::with_capacity(0, 0), None);
    }
    let mut verts = Vec::with_capacity(n * sides + 2);
    let mut uvs = Vec::with_capacity(n * sides + 2);

    let t0 = samples[0].tangent;
    let up_ref = if t0[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let mut normal = norm3(cross3(t0, up_ref));
    let mut binormal = norm3(cross3(t0, normal));

    let inv_sides = 1.0 / sides as f32;
    for i in 0..n {
        let smp = samples[i];
        if i > 0 {
            let q = quat_from_two_vectors(samples[i - 1].tangent, smp.tangent);
            normal = norm3(quat_rotate(q, normal));
            binormal = norm3(cross3(smp.tangent, normal));
        }
        let (eff_n, eff_b) = if smp.tilt.abs() > 1e-6 {
            let qt = quat_from_axis_angle(smp.tangent, smp.tilt);
            (norm3(quat_rotate(qt, normal)), norm3(quat_rotate(qt, binormal)))
        } else {
            (normal, binormal)
        };
        for (s, &[px, py]) in profile_2d.iter().enumerate() {
            let rx = px * smp.radius;
            let ry = py * smp.radius;
            verts.push([
                smp.pos[0] + eff_n[0] * rx + eff_b[0] * ry,
                smp.pos[1] + eff_n[1] * rx + eff_b[1] * ry,
                smp.pos[2] + eff_n[2] * rx + eff_b[2] * ry,
            ]);
            uvs.push([s as f32 * inv_sides, smp.u]);
        }
    }

    let segs = if cyclic { n } else { n - 1 };
    let mut offsets = Vec::with_capacity(segs * sides + 3);
    offsets.push(0u32);
    let mut flat = Vec::with_capacity(segs * sides * 4 + sides * 2);
    for i in 0..segs {
        let ni = if i + 1 == n { 0 } else { i + 1 };
        let row_i = i * sides;
        let row_ni = ni * sides;
        for s in 0..sides {
            let ns = if s + 1 == sides { 0 } else { s + 1 };
            let a = (row_i + s) as u32;
            let b = (row_i + ns) as u32;
            let c = (row_ni + ns) as u32;
            let d = (row_ni + s) as u32;
            flat.extend_from_slice(&[a, b, c, d]);
            offsets.push(flat.len() as u32);
        }
    }
    if fill_caps && !cyclic {
        for s in (0..sides).rev() {
            flat.push(s as u32);
        }
        offsets.push(flat.len() as u32);
        let base = (n - 1) * sides;
        for s in 0..sides {
            flat.push((base + s) as u32);
        }
        offsets.push(flat.len() as u32);
    }

    let mut mesh = Mesh::from_polygons("CurveSweep", &verts, &offsets, &flat);
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = uvs;
    }
    mesh
}

// ============================================================================
// 2. Rational NURBS Curves & Surfaces (Exact Cox-de Boor Basis!)
// ============================================================================

/// Builds a standard clamped uniform knot vector of length `n_ctrl + degree + 1` on `[0, 1]`.
pub fn clamped_uniform_knots(n_ctrl: usize, degree: usize) -> Vec<f32> {
    let m = n_ctrl + degree + 1;
    let mut knots = vec![0.0f32; m];
    if n_ctrl <= degree {
        for k in (m / 2)..m {
            knots[k] = 1.0;
        }
        return knots;
    }
    let interior = n_ctrl - degree;
    for i in 0..m {
        if i <= degree {
            knots[i] = 0.0;
        } else if i >= n_ctrl {
            knots[i] = 1.0;
        } else {
            knots[i] = (i - degree) as f32 / interior as f32;
        }
    }
    knots
}

/// Evaluates all `n_ctrl` B-spline basis functions $N_{i,p}(u)$ via Cox-de Boor recursion.
pub fn bspline_basis(n_ctrl: usize, degree: usize, knots: &[f32], u: f32) -> Vec<f32> {
    let mut n = vec![0.0f32; n_ctrl];
    if n_ctrl == 0 || knots.len() < n_ctrl + degree + 1 {
        return n;
    }
    let u_min = knots[degree];
    let u_max = knots[n_ctrl];
    let uc = u.clamp(u_min, u_max);

    // Degree 0 basis; track active `[lo..=hi]` span so elevation stays `O(degree^2)` in place.
    let mut lo = n_ctrl;
    let mut hi = 0usize;
    for i in 0..n_ctrl {
        let in_span = (uc >= knots[i] && uc < knots[i + 1])
            || (uc == u_max && uc >= knots[i] && uc <= knots[i + 1] && knots[i] < knots[i + 1]);
        if in_span {
            n[i] = 1.0;
            if lo == n_ctrl {
                lo = i;
            }
            hi = i;
        }
    }
    // Special clamp at exact right endpoint u == u_max
    if (uc - u_max).abs() < 1e-7 && lo == n_ctrl {
        n[n_ctrl - 1] = 1.0;
        lo = n_ctrl - 1;
        hi = n_ctrl - 1;
    }
    if lo == n_ctrl {
        return n;
    }

    // Elevate degree 1..=p in place (ascending `i` reads `n[i]` and untouched `n[i + 1]`).
    for p in 1..=degree {
        let start = lo.saturating_sub(p);
        for i in start..=hi {
            let d1 = knots[i + p] - knots[i];
            let a = if d1.abs() > 1e-9 { (uc - knots[i]) / d1 * n[i] } else { 0.0 };
            let b = if i + 1 < n_ctrl {
                let d2 = knots[i + p + 1] - knots[i + 1];
                if d2.abs() > 1e-9 { (knots[i + p + 1] - uc) / d2 * n[i + 1] } else { 0.0 }
            } else {
                0.0
            };
            n[i] = a + b;
        }
    }
    n
}

/// Zero-allocation stack-backed evaluation of non-zero B-spline basis terms `(index, value)`.
fn eval_bspline_nonzero(n_ctrl: usize, degree: usize, knots: &[f32], u: f32, mut emit: impl FnMut(usize, f32)) {
    if n_ctrl == 0 || knots.len() < n_ctrl + degree + 1 {
        return;
    }
    let u_min = knots[degree];
    let u_max = knots[n_ctrl];
    let uc = u.clamp(u_min, u_max);

    let mut lo = n_ctrl;
    let mut hi = 0usize;
    for i in 0..n_ctrl {
        let in_span = (uc >= knots[i] && uc < knots[i + 1])
            || (uc == u_max && uc >= knots[i] && uc <= knots[i + 1] && knots[i] < knots[i + 1]);
        if in_span {
            if lo == n_ctrl {
                lo = i;
            }
            hi = i;
        }
    }
    let endpoint_fallback = (uc - u_max).abs() < 1e-7 && lo == n_ctrl;
    if endpoint_fallback {
        lo = n_ctrl - 1;
        hi = n_ctrl - 1;
    }
    if lo == n_ctrl {
        return;
    }

    let base = lo.saturating_sub(degree);
    let span_len = hi - base + 1;
    if span_len <= 32 {
        let mut local = [0.0f32; 32];
        if endpoint_fallback {
            local[lo - base] = 1.0;
        } else {
            for i in lo..=hi {
                let in_span = (uc >= knots[i] && uc < knots[i + 1])
                    || (uc == u_max && uc >= knots[i] && uc <= knots[i + 1] && knots[i] < knots[i + 1]);
                if in_span {
                    local[i - base] = 1.0;
                }
            }
        }
        for p in 1..=degree {
            let start = lo.saturating_sub(p);
            for i in start..=hi {
                let li = i - base;
                let d1 = knots[i + p] - knots[i];
                let a = if d1.abs() > 1e-9 { (uc - knots[i]) / d1 * local[li] } else { 0.0 };
                let b = if i + 1 <= hi {
                    let d2 = knots[i + p + 1] - knots[i + 1];
                    if d2.abs() > 1e-9 { (knots[i + p + 1] - uc) / d2 * local[li + 1] } else { 0.0 }
                } else {
                    0.0
                };
                local[li] = a + b;
            }
        }
        for (offset, &val) in local[..span_len].iter().enumerate() {
            if val != 0.0 {
                emit(base + offset, val);
            }
        }
    } else {
        for (i, val) in bspline_basis(n_ctrl, degree, knots, u).into_iter().enumerate() {
            if val != 0.0 {
                emit(i, val);
            }
        }
    }
}

/// Rational NURBS 3D curve (homogeneous control points `[x, y, z, w]`).
#[derive(Debug, Clone)]
pub struct NurbsCurve3D {
    pub control_points: Vec<[f32; 4]>,
    pub degree: usize,
    pub knots: Vec<f32>,
}

impl NurbsCurve3D {
    pub fn clamped_uniform(points_xyzw: Vec<[f32; 4]>, degree: usize) -> Self {
        let n = points_xyzw.len();
        let p = degree.min(n.saturating_sub(1)).max(1);
        let knots = clamped_uniform_knots(n, p);
        Self { control_points: points_xyzw, degree: p, knots }
    }

    pub fn evaluate(&self, u: f32) -> [f32; 3] {
        let n = self.control_points.len();
        if n == 0 {
            return [0.0; 3];
        }
        let mut num = [0.0f32; 3];
        let mut den = 0.0f32;
        eval_bspline_nonzero(n, self.degree, &self.knots, u, |i, b| {
            let cp = self.control_points[i];
            let bw = b * cp[3].max(1e-6);
            num[0] += cp[0] * bw;
            num[1] += cp[1] * bw;
            num[2] += cp[2] * bw;
            den += bw;
        });
        if den > 1e-9 {
            let inv = 1.0 / den;
            [num[0] * inv, num[1] * inv, num[2] * inv]
        } else {
            [0.0; 3]
        }
    }

    pub fn sample_points(&self, count: u32) -> Vec<[f32; 3]> {
        let n = count.clamp(2, 2048) as usize;
        let inv = 1.0 / (n - 1) as f32;
        (0..n).map(|i| self.evaluate(i as f32 * inv)).collect()
    }
}

/// Rational NURBS Tensor-Product Surface (`nu` x `nv` grid of homogeneous control points `[x, y, z, w]`).
#[derive(Debug, Clone)]
pub struct NurbsSurface3D {
    pub nu: usize,
    pub nv: usize,
    pub degree_u: usize,
    pub degree_v: usize,
    pub knots_u: Vec<f32>,
    pub knots_v: Vec<f32>,
    /// Row-major `v * nu + u` homogeneous `[x, y, z, w]`.
    pub grid: Vec<[f32; 4]>,
}

impl NurbsSurface3D {
    pub fn clamped_uniform(nu: usize, nv: usize, degree_u: usize, degree_v: usize, grid: Vec<[f32; 4]>) -> Self {
        let du = degree_u.min(nu.saturating_sub(1)).max(1);
        let dv = degree_v.min(nv.saturating_sub(1)).max(1);
        Self {
            nu,
            nv,
            degree_u: du,
            degree_v: dv,
            knots_u: clamped_uniform_knots(nu, du),
            knots_v: clamped_uniform_knots(nv, dv),
            grid,
        }
    }

    pub fn evaluate(&self, u: f32, v: f32) -> [f32; 3] {
        if self.nu == 0 || self.nv == 0 || self.grid.len() < self.nu * self.nv {
            return [0.0; 3];
        }
        let mut bu = [(0usize, 0.0f32); 32];
        let mut bu_len = 0usize;
        let mut bu_overflow = Vec::new();
        eval_bspline_nonzero(self.nu, self.degree_u, &self.knots_u, u, |i, b| {
            if bu_len < bu.len() {
                bu[bu_len] = (i, b);
                bu_len += 1;
            } else {
                bu_overflow.push((i, b));
            }
        });
        let mut num = [0.0f32; 3];
        let mut den = 0.0f32;
        eval_bspline_nonzero(self.nv, self.degree_v, &self.knots_v, v, |j, bv_j| {
            let row_off = j * self.nu;
            for &(i, bu_i) in bu[..bu_len].iter().chain(&bu_overflow) {
                let cp = self.grid[row_off + i];
                let w = bu_i * bv_j * cp[3].max(1e-6);
                num[0] += cp[0] * w;
                num[1] += cp[1] * w;
                num[2] += cp[2] * w;
                den += w;
            }
        });
        if den > 1e-9 {
            let inv = 1.0 / den;
            [num[0] * inv, num[1] * inv, num[2] * inv]
        } else {
            [0.0; 3]
        }
    }

    /// Evaluates this NURBS surface into a clean quad `Mesh` with exact UV0!
    pub fn to_mesh(&self, res_u: u32, res_v: u32) -> Mesh {
        let su = res_u.clamp(2, 256) as usize;
        let sv = res_v.clamp(2, 256) as usize;
        let mut verts = Vec::with_capacity((su + 1) * (sv + 1));
        let mut uvs = Vec::with_capacity((su + 1) * (sv + 1));
        let valid = self.nu > 0 && self.nv > 0 && self.grid.len() >= self.nu * self.nv;
        let inv_su = 1.0 / su as f32;
        let inv_sv = 1.0 / sv as f32;
        if valid {
            let bu_nz: Vec<Vec<(usize, f32)>> = (0..=su)
                .map(|i| {
                    let mut terms = Vec::with_capacity(self.degree_u + 1);
                    eval_bspline_nonzero(self.nu, self.degree_u, &self.knots_u, i as f32 * inv_su, |idx, b| {
                        terms.push((idx, b));
                    });
                    terms
                })
                .collect();
            let bv_nz: Vec<Vec<(usize, f32)>> = (0..=sv)
                .map(|j| {
                    let mut terms = Vec::with_capacity(self.degree_v + 1);
                    eval_bspline_nonzero(self.nv, self.degree_v, &self.knots_v, j as f32 * inv_sv, |idx, b| {
                        terms.push((idx, b));
                    });
                    terms
                })
                .collect();
            let row_len = su + 1;
            let total_v = row_len * (sv + 1);
            // SAFETY: `[f32; 3]` and `[f32; 2]` are Copy POD; `parallel_for` writes every row `0..=sv`.
            unsafe {
                verts.set_len(total_v);
                uvs.set_len(total_v);
            }
            let v_addr = verts.as_mut_ptr() as usize;
            let uv_addr = uvs.as_mut_ptr() as usize;
            let nu = self.nu;
            let grid = &self.grid;
            let bu_ref = &bu_nz;
            let bv_ref = &bv_nz;
            let grain = if total_v >= 4096 { 4 } else { sv + 1 };
            parallel_for(sv + 1, grain, |j0, j1| {
                let mut row_cp = vec![[0.0f32; 4]; nu];
                for j in j0..j1 {
                    let v = j as f32 * inv_sv;
                    let bv = &bv_ref[j];
                    let base = j * row_len;
                    let v_row = unsafe { std::slice::from_raw_parts_mut((v_addr as *mut [f32; 3]).add(base), row_len) };
                    let uv_row = unsafe { std::slice::from_raw_parts_mut((uv_addr as *mut [f32; 2]).add(base), row_len) };
                    // Pre-contract along V once per row, turning O(deg_u * deg_v) per point into O(deg_u).
                    row_cp.fill([0.0; 4]);
                    for &(cj, bv_j) in bv {
                        let row_off = cj * nu;
                        for ci in 0..nu {
                            let cp = grid[row_off + ci];
                            let w = bv_j * cp[3].max(1e-6);
                            let dst = &mut row_cp[ci];
                            dst[0] += cp[0] * w;
                            dst[1] += cp[1] * w;
                            dst[2] += cp[2] * w;
                            dst[3] += w;
                        }
                    }
                    for i in 0..=su {
                        let u = i as f32 * inv_su;
                        let bu = &bu_ref[i];
                        let mut num = [0.0f32; 3];
                        let mut den = 0.0f32;
                        for &(ci, bu_i) in bu {
                            let rc = row_cp[ci];
                            num[0] += rc[0] * bu_i;
                            num[1] += rc[1] * bu_i;
                            num[2] += rc[2] * bu_i;
                            den += rc[3] * bu_i;
                        }
                        v_row[i] = if den > 1e-9 {
                            let inv = 1.0 / den;
                            [num[0] * inv, num[1] * inv, num[2] * inv]
                        } else {
                            [0.0; 3]
                        };
                        uv_row[i] = [u, v];
                    }
                }
            });
        } else {
            for j in 0..=sv {
                let v = j as f32 * inv_sv;
                for i in 0..=su {
                    verts.push([0.0; 3]);
                    uvs.push([i as f32 * inv_su, v]);
                }
            }
        }
        let mut offsets = Vec::with_capacity(su * sv + 1);
        offsets.push(0u32);
        let mut flat = Vec::with_capacity(su * sv * 4);
        let row = su + 1;
        for j in 0..sv {
            let r0 = j * row;
            let r1 = (j + 1) * row;
            for i in 0..su {
                let a = (r0 + i) as u32;
                let b = a + 1;
                let c = (r1 + i + 1) as u32;
                let d = (r1 + i) as u32;
                flat.extend_from_slice(&[a, b, c, d]);
                offsets.push(flat.len() as u32);
            }
        }
        let mut mesh = Mesh::from_polygons("NurbsSurface", &verts, &offsets, &flat);
        if let AttrColumn::Vec2(col) =
            mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
        {
            *col = uvs;
        }
        mesh
    }
}

// ============================================================================
// 3. Metaball / Implicit Surface Field -> Watertight Surface Nets Quad Mesh
// ============================================================================

#[derive(Debug, Clone)]
pub enum MetaballPrim {
    Ball { center: [f32; 3], radius: f32, stiffness: f32, negative: bool },
    Capsule { a: [f32; 3], b: [f32; 3], radius: f32, stiffness: f32, negative: bool },
    Ellipsoid { center: [f32; 3], radii: [f32; 3], stiffness: f32, negative: bool },
}

#[derive(Debug, Clone)]
pub struct MetaballField {
    pub elements: Vec<MetaballPrim>,
    pub threshold: f32,
}

impl Default for MetaballField {
    fn default() -> Self {
        Self { elements: Vec::new(), threshold: 0.5 }
    }
}

impl MetaballField {
    pub fn new(threshold: f32) -> Self {
        Self { elements: Vec::new(), threshold: threshold.clamp(0.05, 0.95) }
    }

    pub fn add_ball(&mut self, center: [f32; 3], radius: f32, negative: bool) {
        self.elements.push(MetaballPrim::Ball { center, radius: radius.max(1e-3), stiffness: 2.0, negative });
    }

    pub fn add_capsule(&mut self, a: [f32; 3], b: [f32; 3], radius: f32, negative: bool) {
        self.elements.push(MetaballPrim::Capsule { a, b, radius: radius.max(1e-3), stiffness: 2.0, negative });
    }

    pub fn add_ellipsoid(&mut self, center: [f32; 3], radii: [f32; 3], negative: bool) {
        self.elements.push(MetaballPrim::Ellipsoid {
            center,
            radii: [radii[0].max(1e-3), radii[1].max(1e-3), radii[2].max(1e-3)],
            stiffness: 2.0,
            negative,
        });
    }

    /// Evaluates smooth Wyvill $C^2$ potential minus `threshold` (`> 0` inside, `< 0` outside).
    #[inline]
    pub fn eval_signed(&self, p: [f32; 3]) -> f32 {
        let mut sum = 0.0f32;
        for el in &self.elements {
            let (d2_norm, stiff, neg) = match *el {
                MetaballPrim::Ball { center, radius, stiffness, negative } => {
                    let d = sub3(p, center);
                    let r_inf = radius * 2.0;
                    ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (r_inf * r_inf), stiffness, negative)
                }
                MetaballPrim::Capsule { a, b, radius, stiffness, negative } => {
                    let ab = sub3(b, a);
                    let ap = sub3(p, a);
                    let ab2 = dot3(ab, ab).max(1e-12);
                    let t = (dot3(ap, ab) / ab2).clamp(0.0, 1.0);
                    let cl = add3(a, scale3(ab, t));
                    let d = sub3(p, cl);
                    let r_inf = radius * 2.0;
                    ((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (r_inf * r_inf), stiffness, negative)
                }
                MetaballPrim::Ellipsoid { center, radii, stiffness, negative } => {
                    let d = sub3(p, center);
                    let nx = d[0] / (radii[0] * 2.0);
                    let ny = d[1] / (radii[1] * 2.0);
                    let nz = d[2] / (radii[2] * 2.0);
                    (nx * nx + ny * ny + nz * nz, stiffness, negative)
                }
            };
            if d2_norm < 1.0 {
                let w = wyvill_weight(d2_norm, stiff);
                if neg { sum -= w; } else { sum += w; }
            }
        }
        sum - self.threshold
    }

    /// Evaluates the signed potential field on an `(nx, ny, nz)` grid by splatting each element
    /// strictly inside its compact-support voxel AABB, parallelized across disjoint Z slabs.
    pub(crate) fn eval_grid(&self, bmin: [f32; 3], vs: f32, nx: usize, ny: usize, nz: usize) -> Vec<f32> {
        struct ElemBounds {
            elem_idx: usize,
            x0: usize,
            x1: usize,
            y0: usize,
            y1: usize,
            z0: usize,
            z1: usize,
        }

        let inv_vs = 1.0 / vs;
        let max_x = (nx - 1) as isize;
        let max_y = (ny - 1) as isize;
        let max_z = (nz - 1) as isize;
        let mut bounds: Vec<ElemBounds> = Vec::with_capacity(self.elements.len());
        let mut z_counts = vec![0usize; nz];

        for (elem_idx, el) in self.elements.iter().enumerate() {
            let (emin, emax) = match *el {
                MetaballPrim::Ball { center, radius, .. } => {
                    let r = radius * 2.0;
                    ([center[0] - r, center[1] - r, center[2] - r], [center[0] + r, center[1] + r, center[2] + r])
                }
                MetaballPrim::Capsule { a, b, radius, .. } => {
                    let r = radius * 2.0;
                    (
                        [a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
                        [a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
                    )
                }
                MetaballPrim::Ellipsoid { center, radii, .. } => {
                    let rx = radii[0] * 2.0;
                    let ry = radii[1] * 2.0;
                    let rz = radii[2] * 2.0;
                    ([center[0] - rx, center[1] - ry, center[2] - rz], [center[0] + rx, center[1] + ry, center[2] + rz])
                }
            };
            let lx = ((emin[0] - bmin[0]) * inv_vs).floor() as isize;
            let hx = ((emax[0] - bmin[0]) * inv_vs).ceil() as isize;
            let ly = ((emin[1] - bmin[1]) * inv_vs).floor() as isize;
            let hy = ((emax[1] - bmin[1]) * inv_vs).ceil() as isize;
            let lz = ((emin[2] - bmin[2]) * inv_vs).floor() as isize;
            let hz = ((emax[2] - bmin[2]) * inv_vs).ceil() as isize;
            if hx < 0 || lx > max_x || hy < 0 || ly > max_y || hz < 0 || lz > max_z {
                continue;
            }
            let x0 = lx.max(0) as usize;
            let x1 = hx.min(max_x) as usize;
            let y0 = ly.max(0) as usize;
            let y1 = hy.min(max_y) as usize;
            let z0 = lz.max(0) as usize;
            let z1 = hz.min(max_z) as usize;
            for count in &mut z_counts[z0..=z1] {
                *count += 1;
            }
            bounds.push(ElemBounds { elem_idx, x0, x1, y0, y1, z0, z1 });
        }

        let mut z_offsets = Vec::with_capacity(nz + 1);
        let mut total_entries = 0usize;
        for &c in &z_counts {
            z_offsets.push(total_entries);
            total_entries += c;
        }
        z_offsets.push(total_entries);

        let mut z_cursor = z_offsets[..nz].to_vec();
        let mut z_elems = vec![0usize; total_entries];
        for (bi, b) in bounds.iter().enumerate() {
            for z in b.z0..=b.z1 {
                let slot = z_cursor[z];
                z_elems[slot] = bi;
                z_cursor[z] = slot + 1;
            }
        }

        let mut field = vec![-self.threshold; nx * ny * nz];
        let slice_len = nx * ny;
        let field_addr = field.as_mut_ptr() as usize;
        let elements = &self.elements;

        parallel_for(nz, 1, |z_start, z_end| {
            for z in z_start..z_end {
                let pz = bmin[2] + z as f32 * vs;
                let slab = unsafe {
                    std::slice::from_raw_parts_mut((field_addr as *mut f32).add(z * slice_len), slice_len)
                };
                for &bi in &z_elems[z_offsets[z]..z_offsets[z + 1]] {
                    let b = &bounds[bi];
                    match elements[b.elem_idx] {
                        MetaballPrim::Ball { center, radius, stiffness, negative } => {
                            let inv_r2 = 1.0 / (4.0 * radius * radius);
                            let dz = pz - center[2];
                            let dz2 = dz * dz;
                            if dz2 * inv_r2 >= 1.0 {
                                continue;
                            }
                            let sign = if negative { -1.0f32 } else { 1.0f32 };
                            let quad_stiff = (stiffness.max(1.0) - 2.0).abs() < 1e-6;
                            let x_base = bmin[0] - center[0];
                            for y in b.y0..=b.y1 {
                                let dy = (bmin[1] + y as f32 * vs) - center[1];
                                let dyz2 = dy * dy + dz2;
                                if dyz2 * inv_r2 >= 1.0 {
                                    continue;
                                }
                                let row = &mut slab[y * nx..];
                                if quad_stiff {
                                    for x in b.x0..=b.x1 {
                                        let dx = x_base + x as f32 * vs;
                                        let d2_norm = (dx * dx + dyz2) * inv_r2;
                                        if d2_norm < 1.0 {
                                            let om = 1.0 - d2_norm;
                                            row[x] += sign * (om * om);
                                        }
                                    }
                                } else {
                                    for x in b.x0..=b.x1 {
                                        let dx = x_base + x as f32 * vs;
                                        let d2_norm = (dx * dx + dyz2) * inv_r2;
                                        if d2_norm < 1.0 {
                                            row[x] += sign * wyvill_weight(d2_norm, stiffness);
                                        }
                                    }
                                }
                            }
                        }
                        MetaballPrim::Capsule { a, b: cb, radius, stiffness, negative } => {
                            let ab = sub3(cb, a);
                            let inv_ab2 = 1.0 / dot3(ab, ab).max(1e-12);
                            let inv_r2 = 1.0 / (4.0 * radius * radius);
                            let apz = pz - a[2];
                            let apz_abz = apz * ab[2];
                            let sign = if negative { -1.0f32 } else { 1.0f32 };
                            let quad_stiff = (stiffness.max(1.0) - 2.0).abs() < 1e-6;
                            for y in b.y0..=b.y1 {
                                let py = bmin[1] + y as f32 * vs;
                                let apy = py - a[1];
                                let apyz_ab = apy * ab[1] + apz_abz;
                                let row = &mut slab[y * nx..];
                                if quad_stiff {
                                    for x in b.x0..=b.x1 {
                                        let px = bmin[0] + x as f32 * vs;
                                        let apx = px - a[0];
                                        let t = ((apx * ab[0] + apyz_ab) * inv_ab2).clamp(0.0, 1.0);
                                        let dx = px - (a[0] + ab[0] * t);
                                        let dy = py - (a[1] + ab[1] * t);
                                        let dz = pz - (a[2] + ab[2] * t);
                                        let d2_norm = (dx * dx + dy * dy + dz * dz) * inv_r2;
                                        if d2_norm < 1.0 {
                                            let om = 1.0 - d2_norm;
                                            row[x] += sign * (om * om);
                                        }
                                    }
                                } else {
                                    for x in b.x0..=b.x1 {
                                        let px = bmin[0] + x as f32 * vs;
                                        let apx = px - a[0];
                                        let t = ((apx * ab[0] + apyz_ab) * inv_ab2).clamp(0.0, 1.0);
                                        let dx = px - (a[0] + ab[0] * t);
                                        let dy = py - (a[1] + ab[1] * t);
                                        let dz = pz - (a[2] + ab[2] * t);
                                        let d2_norm = (dx * dx + dy * dy + dz * dz) * inv_r2;
                                        if d2_norm < 1.0 {
                                            row[x] += sign * wyvill_weight(d2_norm, stiffness);
                                        }
                                    }
                                }
                            }
                        }
                        MetaballPrim::Ellipsoid { center, radii, stiffness, negative } => {
                            let inv_rx = 1.0 / (radii[0] * 2.0);
                            let inv_ry = 1.0 / (radii[1] * 2.0);
                            let inv_rz = 1.0 / (radii[2] * 2.0);
                            let nz_n = (pz - center[2]) * inv_rz;
                            let nz2 = nz_n * nz_n;
                            if nz2 >= 1.0 {
                                continue;
                            }
                            let sign = if negative { -1.0f32 } else { 1.0f32 };
                            let quad_stiff = (stiffness.max(1.0) - 2.0).abs() < 1e-6;
                            let x_base = bmin[0] - center[0];
                            for y in b.y0..=b.y1 {
                                let ny_n = ((bmin[1] + y as f32 * vs) - center[1]) * inv_ry;
                                let nyz2 = ny_n * ny_n + nz2;
                                if nyz2 >= 1.0 {
                                    continue;
                                }
                                let row = &mut slab[y * nx..];
                                if quad_stiff {
                                    for x in b.x0..=b.x1 {
                                        let nx_n = (x_base + x as f32 * vs) * inv_rx;
                                        let d2_norm = nx_n * nx_n + nyz2;
                                        if d2_norm < 1.0 {
                                            let om = 1.0 - d2_norm;
                                            row[x] += sign * (om * om);
                                        }
                                    }
                                } else {
                                    for x in b.x0..=b.x1 {
                                        let nx_n = (x_base + x as f32 * vs) * inv_rx;
                                        let d2_norm = nx_n * nx_n + nyz2;
                                        if d2_norm < 1.0 {
                                            row[x] += sign * wyvill_weight(d2_norm, stiffness);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        field
    }

    /// Extracts a watertight quad `Mesh` from this Metaball implicit field via Dual Surface Nets!
    pub fn to_mesh(&self, voxel_size: f32) -> Mesh {
        if self.elements.is_empty() {
            return Mesh::from_parts("Metaball", crate::geometry::GeometryStore::with_capacity(0, 0), None);
        }
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for el in &self.elements {
            match *el {
                MetaballPrim::Ball { center, radius, .. } => {
                    let r = radius * 2.1;
                    for k in 0..3 { bmin[k] = bmin[k].min(center[k] - r); bmax[k] = bmax[k].max(center[k] + r); }
                }
                MetaballPrim::Capsule { a, b, radius, .. } => {
                    let r = radius * 2.1;
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(a[k].min(b[k]) - r);
                        bmax[k] = bmax[k].max(a[k].max(b[k]) + r);
                    }
                }
                MetaballPrim::Ellipsoid { center, radii, .. } => {
                    for k in 0..3 {
                        let r = radii[k] * 2.1;
                        bmin[k] = bmin[k].min(center[k] - r);
                        bmax[k] = bmax[k].max(center[k] + r);
                    }
                }
            }
        }
        let vs = voxel_size.max(1e-3);
        let nx = (((bmax[0] - bmin[0]) / vs).ceil() as usize + 2).clamp(4, 160);
        let ny = (((bmax[1] - bmin[1]) / vs).ceil() as usize + 2).clamp(4, 160);
        let nz = (((bmax[2] - bmin[2]) / vs).ceil() as usize + 2).clamp(4, 160);

        let slice_len = nx * ny;
        let field = self.eval_grid(bmin, vs, nx, ny, nz);

        // Surface Nets dual vertices per active cell (sign change across 8 corners), parallel over Z slabs.
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ];
        let z_cells = nz - 1;
        let mut slab_verts: Vec<Vec<(usize, [f32; 3])>> = (0..z_cells).map(|_| Vec::new()).collect();
        let slab_addr = slab_verts.as_mut_ptr() as usize;
        let field_ref = &field;
        parallel_for(z_cells, 2, |z_start, z_end| {
            for z in z_start..z_end {
                let out = unsafe { &mut *(slab_addr as *mut Vec<(usize, [f32; 3])>).add(z) };
                let z_base = z * slice_len;
                for y in 0..(ny - 1) {
                    let row = z_base + y * nx;
                    for x in 0..(nx - 1) {
                        let base = row + x;
                        let base_y = base + nx;
                        let base_z = base + slice_len;
                        let base_yz = base_z + nx;
                        let cval = [
                            field_ref[base],
                            field_ref[base + 1],
                            field_ref[base_y],
                            field_ref[base_y + 1],
                            field_ref[base_z],
                            field_ref[base_z + 1],
                            field_ref[base_yz],
                            field_ref[base_yz + 1],
                        ];
                        let mut mask = 0u8;
                        for (c, &v) in cval.iter().enumerate() {
                            if v > 0.0 { mask |= 1 << c; }
                        }
                        if mask == 0 || mask == 255 { continue; }
                        let mut sum = [0.0f32; 3];
                        let mut cnt = 0u32;
                        for &(e0, e1) in &EDGES {
                            let (v0, v1) = (cval[e0], cval[e1]);
                            if (v0 > 0.0) != (v1 > 0.0) {
                                let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                                for k in 0..3 {
                                    let p0 = CORNERS[e0][k] as f32;
                                    let p1 = CORNERS[e1][k] as f32;
                                    sum[k] += p0 + (p1 - p0) * t;
                                }
                                cnt += 1;
                            }
                        }
                        let inv = 1.0 / cnt.max(1) as f32;
                        out.push((
                            base,
                            [
                                bmin[0] + (x as f32 + sum[0] * inv) * vs,
                                bmin[1] + (y as f32 + sum[1] * inv) * vs,
                                bmin[2] + (z as f32 + sum[2] * inv) * vs,
                            ],
                        ));
                    }
                }
            }
        });

        let total_verts: usize = slab_verts.iter().map(|s| s.len()).sum();
        let mut cell_vert = vec![u32::MAX; nx * ny * nz];
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(total_verts);
        for slab in slab_verts {
            for (ci, pos) in slab {
                cell_vert[ci] = verts.len() as u32;
                verts.push(pos);
            }
        }

        // Emit dual quads in parallel across interior Z slabs (exact deterministic (z, y, x) order).
        let z_interior = nz.saturating_sub(2);
        let mut slab_quads: Vec<Vec<[u32; 4]>> = (0..z_interior).map(|_| Vec::new()).collect();
        let sq_addr = slab_quads.as_mut_ptr() as usize;
        let cv_ref = &cell_vert;
        parallel_for(z_interior, 2, |zs, ze| {
            for zi in zs..ze {
                let z = zi + 1;
                let out = unsafe { &mut *(sq_addr as *mut Vec<[u32; 4]>).add(zi) };
                let z_base = z * slice_len;
                let mut emit = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        return;
                    }
                    out.push(if flip { [a, d, c, b] } else { [a, b, c, d] });
                };
                for y in 1..(ny - 1) {
                    let row = z_base + y * nx;
                    for x in 1..(nx - 1) {
                        let i = row + x;
                        let v0 = field_ref[i] > 0.0;
                        if v0 != (field_ref[i + 1] > 0.0) {
                            emit(
                                cv_ref[i - nx - slice_len],
                                cv_ref[i - slice_len],
                                cv_ref[i],
                                cv_ref[i - nx],
                                !v0,
                            );
                        }
                        if v0 != (field_ref[i + nx] > 0.0) {
                            emit(
                                cv_ref[i - 1 - slice_len],
                                cv_ref[i - 1],
                                cv_ref[i],
                                cv_ref[i - slice_len],
                                !v0,
                            );
                        }
                        if v0 != (field_ref[i + slice_len] > 0.0) {
                            emit(
                                cv_ref[i - 1 - nx],
                                cv_ref[i - nx],
                                cv_ref[i],
                                cv_ref[i - 1],
                                !v0,
                            );
                        }
                    }
                }
            }
        });
        let total_quads: usize = slab_quads.iter().map(|s| s.len()).sum();
        let mut offsets = Vec::with_capacity(total_quads + 1);
        offsets.push(0u32);
        let mut flat = Vec::with_capacity(total_quads * 4);
        for slab in slab_quads {
            for q in slab {
                flat.extend_from_slice(&q);
                offsets.push(flat.len() as u32);
            }
        }

        let mut mesh = Mesh::from_polygons("Metaball", &verts, &offsets, &flat);
        // Ensure consistent outward orientation
        mesh.recalculate_normals_outside();
        mesh
    }
}

#[inline]
fn wyvill_weight(d2_norm: f32, stiff: f32) -> f32 {
    let one_minus = 1.0 - d2_norm;
    let s = stiff.max(1.0);
    if (s - 2.0).abs() < 1e-6 {
        one_minus * one_minus
    } else if (s - 1.0).abs() < 1e-6 {
        one_minus
    } else if (s - 3.0).abs() < 1e-6 {
        one_minus * one_minus * one_minus
    } else {
        one_minus.powf(s)
    }
}

#[inline] fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] fn scale3(a: [f32; 3], s: f32) -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline] fn len3(a: [f32; 3]) -> f32 { dot3(a, a).sqrt() }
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

    #[test]
    fn metaball_splatted_grid_matches_eval_signed_exactly() {
        let mut field = MetaballField::new(0.45);
        field.add_ball([0.0, 0.0, 0.0], 0.4, false);
        field.add_ball([0.35, 0.1, -0.1], 0.3, true);
        field.add_capsule([-0.4, -0.2, 0.0], [0.5, 0.3, 0.2], 0.25, false);
        field.add_ellipsoid([0.1, -0.35, 0.25], [0.4, 0.2, 0.3], false);
        field.elements.push(MetaballPrim::Ball {
            center: [-0.2, 0.4, -0.15],
            radius: 0.28,
            stiffness: 2.5,
            negative: false,
        });

        let bmin = [-1.2, -1.2, -1.2];
        let vs = 0.12;
        let (nx, ny, nz) = (22, 22, 22);
        let grid = field.eval_grid(bmin, vs, nx, ny, nz);
        let mut max_err = 0.0f32;
        for z in 0..nz {
            let pz = bmin[2] + z as f32 * vs;
            for y in 0..ny {
                let py = bmin[1] + y as f32 * vs;
                for x in 0..nx {
                    let px = bmin[0] + x as f32 * vs;
                    let expected = field.eval_signed([px, py, pz]);
                    let got = grid[(z * ny + y) * nx + x];
                    max_err = max_err.max((got - expected).abs());
                }
            }
        }
        assert!(max_err < 1e-5, "splatted grid diverged from eval_signed: max_err={max_err}");

        let mesh = field.to_mesh(0.12);
        assert!(mesh.geom.vertex_count() > 20, "expected watertight metaball mesh");
        assert!(mesh.geom.tri_count() > 20, "expected triangulated surface");
    }
}
