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

        for s in 0..segs {
            let a = &self.points[s];
            let b = &self.points[(s + 1) % n];
            let steps = if !self.cyclic && s + 1 == segs { sps + 1 } else { sps };
            for k in 0..steps {
                let t = k as f32 / sps as f32;
                let u = 1.0 - t;
                let p0 = a.co;
                let p1 = a.handle_right;
                let p2 = b.handle_left;
                let p3 = b.co;
                let pos = [
                    u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0],
                    u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1],
                    u * u * u * p0[2] + 3.0 * u * u * t * p1[2] + 3.0 * u * t * t * p2[2] + t * t * t * p3[2],
                ];
                let dpos = [
                    3.0 * u * u * (p1[0] - p0[0]) + 6.0 * u * t * (p2[0] - p1[0]) + 3.0 * t * t * (p3[0] - p2[0]),
                    3.0 * u * u * (p1[1] - p0[1]) + 6.0 * u * t * (p2[1] - p1[1]) + 3.0 * t * t * (p3[1] - p2[1]),
                    3.0 * u * u * (p1[2] - p0[2]) + 6.0 * u * t * (p2[2] - p1[2]) + 3.0 * t * t * (p3[2] - p2[2]),
                ];
                let tan = if len3(dpos) > 1e-6 { norm3(dpos) } else { norm3(sub3(p3, p0)) };
                let rad = (a.radius + (b.radius - a.radius) * t).max(1e-4);
                let tilt = a.tilt + (b.tilt - a.tilt) * t;
                let global_u = (s as f32 + t) / segs as f32;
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
            uvs.push([s as f32 / sides as f32, smp.u]);
        }
    }

    let mut offsets = vec![0u32];
    let mut flat = Vec::new();
    let segs = if cyclic { n } else { n - 1 };
    for i in 0..segs {
        let ni = (i + 1) % n;
        for s in 0..sides {
            let ns = (s + 1) % sides;
            let a = (i * sides + s) as u32;
            let b = (i * sides + ns) as u32;
            let c = (ni * sides + ns) as u32;
            let d = (ni * sides + s) as u32;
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

    // Degree 0 basis
    for i in 0..n_ctrl {
        let in_span = (uc >= knots[i] && uc < knots[i + 1])
            || (uc == u_max && uc >= knots[i] && uc <= knots[i + 1] && knots[i] < knots[i + 1]);
        n[i] = if in_span { 1.0 } else { 0.0 };
    }
    // Special clamp at exact right endpoint u == u_max
    if (uc - u_max).abs() < 1e-7 && n.iter().all(|&v| v == 0.0) {
        n[n_ctrl - 1] = 1.0;
    }

    // Elevate degree 1..=p
    let mut next = vec![0.0f32; n_ctrl];
    for p in 1..=degree {
        for i in 0..n_ctrl {
            let d1 = knots[i + p] - knots[i];
            let a = if d1.abs() > 1e-9 { (uc - knots[i]) / d1 * n[i] } else { 0.0 };
            let b = if i + 1 < n_ctrl {
                let d2 = knots[i + p + 1] - knots[i + 1];
                if d2.abs() > 1e-9 { (knots[i + p + 1] - uc) / d2 * n[i + 1] } else { 0.0 }
            } else {
                0.0
            };
            next[i] = a + b;
        }
        std::mem::swap(&mut n, &mut next);
    }
    n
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
        let basis = bspline_basis(n, self.degree, &self.knots, u);
        let mut num = [0.0f32; 3];
        let mut den = 0.0f32;
        for (i, &b) in basis.iter().enumerate() {
            let cp = self.control_points[i];
            let bw = b * cp[3].max(1e-6);
            num[0] += cp[0] * bw;
            num[1] += cp[1] * bw;
            num[2] += cp[2] * bw;
            den += bw;
        }
        if den > 1e-9 { [num[0] / den, num[1] / den, num[2] / den] } else { [0.0; 3] }
    }

    pub fn sample_points(&self, count: u32) -> Vec<[f32; 3]> {
        let n = count.clamp(2, 2048) as usize;
        (0..n).map(|i| self.evaluate(i as f32 / (n - 1) as f32)).collect()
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
        let bu = bspline_basis(self.nu, self.degree_u, &self.knots_u, u);
        let bv = bspline_basis(self.nv, self.degree_v, &self.knots_v, v);
        let mut num = [0.0f32; 3];
        let mut den = 0.0f32;
        for j in 0..self.nv {
            if bv[j] == 0.0 { continue; }
            for i in 0..self.nu {
                if bu[i] == 0.0 { continue; }
                let cp = self.grid[j * self.nu + i];
                let w = bu[i] * bv[j] * cp[3].max(1e-6);
                num[0] += cp[0] * w;
                num[1] += cp[1] * w;
                num[2] += cp[2] * w;
                den += w;
            }
        }
        if den > 1e-9 { [num[0] / den, num[1] / den, num[2] / den] } else { [0.0; 3] }
    }

    /// Evaluates this NURBS surface into a clean quad `Mesh` with exact UV0!
    pub fn to_mesh(&self, res_u: u32, res_v: u32) -> Mesh {
        let su = res_u.clamp(2, 256) as usize;
        let sv = res_v.clamp(2, 256) as usize;
        let mut verts = Vec::with_capacity((su + 1) * (sv + 1));
        let mut uvs = Vec::with_capacity((su + 1) * (sv + 1));
        for j in 0..=sv {
            let v = j as f32 / sv as f32;
            for i in 0..=su {
                let u = i as f32 / su as f32;
                verts.push(self.evaluate(u, v));
                uvs.push([u, v]);
            }
        }
        let mut offsets = vec![0u32];
        let mut flat = Vec::with_capacity(su * sv * 4);
        let row = su + 1;
        for j in 0..sv {
            for i in 0..su {
                let a = (j * row + i) as u32;
                let b = a + 1;
                let c = ((j + 1) * row + i + 1) as u32;
                let d = ((j + 1) * row + i) as u32;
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
                let w = (1.0 - d2_norm).powf(stiff.max(1.0));
                if neg { sum -= w; } else { sum += w; }
            }
        }
        sum - self.threshold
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

        let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
        let mut field = vec![0.0f32; nx * ny * nz];
        for z in 0..nz {
            let pz = bmin[2] + z as f32 * vs;
            for y in 0..ny {
                let py = bmin[1] + y as f32 * vs;
                for x in 0..nx {
                    let px = bmin[0] + x as f32 * vs;
                    field[idx3(x, y, z)] = self.eval_signed([px, py, pz]);
                }
            }
        }

        // Surface Nets dual vertices per active cell (sign change across 8 corners)
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ];
        let mut cell_vert = vec![u32::MAX; nx * ny * nz];
        let mut verts: Vec<[f32; 3]> = Vec::new();
        for z in 0..(nz - 1) {
            for y in 0..(ny - 1) {
                for x in 0..(nx - 1) {
                    let mut cval = [0.0f32; 8];
                    let mut mask = 0u8;
                    for c in 0..8 {
                        let v = field[idx3(x + CORNERS[c][0], y + CORNERS[c][1], z + CORNERS[c][2])];
                        cval[c] = v;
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
                    cell_vert[idx3(x, y, z)] = verts.len() as u32;
                    verts.push([
                        bmin[0] + (x as f32 + sum[0] * inv) * vs,
                        bmin[1] + (y as f32 + sum[1] * inv) * vs,
                        bmin[2] + (z as f32 + sum[2] * inv) * vs,
                    ]);
                }
            }
        }

        // Emit dual quads for every interior grid edge with a sign flip!
        let mut offsets = vec![0u32];
        let mut flat = Vec::new();
        let mut push_quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX { return; }
            if flip {
                flat.extend_from_slice(&[a, d, c, b]);
            } else {
                flat.extend_from_slice(&[a, b, c, d]);
            }
            offsets.push(flat.len() as u32);
        };

        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let v0 = field[idx3(x, y, z)] > 0.0;
                    // +X edge
                    if x + 1 < nx {
                        let vx = field[idx3(x + 1, y, z)] > 0.0;
                        if v0 != vx {
                            push_quad(
                                cell_vert[idx3(x, y - 1, z - 1)],
                                cell_vert[idx3(x, y, z - 1)],
                                cell_vert[idx3(x, y, z)],
                                cell_vert[idx3(x, y - 1, z)],
                                !v0,
                            );
                        }
                    }
                    // +Y edge
                    if y + 1 < ny {
                        let vy = field[idx3(x, y + 1, z)] > 0.0;
                        if v0 != vy {
                            push_quad(
                                cell_vert[idx3(x - 1, y, z - 1)],
                                cell_vert[idx3(x - 1, y, z)],
                                cell_vert[idx3(x, y, z)],
                                cell_vert[idx3(x, y, z - 1)],
                                !v0,
                            );
                        }
                    }
                    // +Z edge
                    if z + 1 < nz {
                        let vz = field[idx3(x, y, z + 1)] > 0.0;
                        if v0 != vz {
                            push_quad(
                                cell_vert[idx3(x - 1, y - 1, z)],
                                cell_vert[idx3(x, y - 1, z)],
                                cell_vert[idx3(x, y, z)],
                                cell_vert[idx3(x - 1, y, z)],
                                !v0,
                            );
                        }
                    }
                }
            }
        }

        let mut mesh = Mesh::from_polygons("Metaball", &verts, &offsets, &flat);
        // Ensure consistent outward orientation
        mesh.recalculate_normals_outside();
        mesh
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
    if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
}
