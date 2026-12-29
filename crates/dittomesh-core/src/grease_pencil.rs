//! Blender 5 Grease Pencil v3 2D/3D Vector Stroke & Animation Engine (`grease_pencil.rs`).
//!
//! Zero-dependency multi-layer, keyframed 3D vector drawing & animation kernel:
//! - **`GpStroke` & `GpPoint`**: per-point 3D position, stylus `pressure`, opacity `strength`,
//!   vertex `color`, `line_width`, `cyclic`, optional `fill_color`.
//! - **Stroke Editing & Sculpting**: exact **Ramer-Douglas-Peucker `simplify_rdp`**, Catmull-Rom
//!   `subdivide`, Laplacian `smooth`, `sculpt_push`, `sculpt_thickness`, and **splitting `erase_sphere`**
//!   (cleanly splits a stroke in two when erasing its interior!).
//! - **Keyframe Layers & Non-Destructive Modifiers (`GpModifier`)**: hold-previous-keyframe lookup,
//!   `Build` (progressive draw-on!), `Noise`, `Thickness`, `Tint`, `Mirror`, `Smooth`, `Simplify`.
//! - **Direct GPU Mesh Realization (`to_render_mesh`)**: triangulates both interior fills AND
//!   variable-pressure stroke ribbons with `COLOR0` + `UV0` ready for `moonshine` rendering!

use std::collections::BTreeMap;

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::geometry::GeometryStore;
use crate::scene::Mesh;

#[derive(Debug, Clone, Copy)]
pub struct GpPoint {
    pub co: [f32; 3],
    pub pressure: f32,
    pub strength: f32,
    pub color: [f32; 4],
}

impl GpPoint {
    pub fn new(co: [f32; 3], pressure: f32, color: [f32; 4]) -> Self {
        Self {
            co,
            pressure: pressure.clamp(0.05, 4.0),
            strength: 1.0,
            color,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpStroke {
    pub points: Vec<GpPoint>,
    pub cyclic: bool,
    pub line_width: f32,
    pub fill_color: Option<[f32; 4]>,
    pub material_idx: u32,
}

impl GpStroke {
    pub fn new(line_width: f32, cyclic: bool) -> Self {
        Self {
            points: Vec::new(),
            cyclic,
            line_width: line_width.max(1e-4),
            fill_color: None,
            material_idx: 0,
        }
    }

    pub fn push(&mut self, co: [f32; 3], pressure: f32, color: [f32; 4]) {
        if co.iter().all(|v| v.is_finite()) {
            self.points.push(GpPoint::new(co, pressure, color));
        }
    }

    /// Laplacian stroke smoothing (preserving endpoints for open strokes).
    pub fn smooth(&mut self, factor: f32, iterations: u32) {
        let n = self.points.len();
        let iters = iterations.min(32);
        if n < 3 || iters == 0 { return; }
        let f = factor.clamp(0.0, 1.0);
        let start = if self.cyclic { 0 } else { 1 };
        let end = if self.cyclic { n } else { n - 1 };
        let mut prev = Vec::with_capacity(n);
        for _ in 0..iters {
            prev.clear();
            prev.extend_from_slice(&self.points);
            for i in start..end {
                let a = prev[(i + n - 1) % n];
                let b = prev[(i + 1) % n];
                for k in 0..3 {
                    let avg = 0.5 * (a.co[k] + b.co[k]);
                    self.points[i].co[k] += (avg - prev[i].co[k]) * f;
                }
                let avg_p = 0.5 * (a.pressure + b.pressure);
                self.points[i].pressure += (avg_p - prev[i].pressure) * f;
            }
        }
    }

    /// Subdivides every segment into `cuts + 1` smooth Catmull-Rom points!
    pub fn subdivide(&mut self, cuts: u32) {
        let n = self.points.len();
        let c = cuts.clamp(1, 8) as usize;
        if n < 2 { return; }
        let segs = if self.cyclic { n } else { n - 1 };
        let mut out = Vec::with_capacity(n * (c + 1));
        for s in 0..segs {
            let p0 = self.points[if s == 0 { if self.cyclic { n - 1 } else { 0 } } else { s - 1 }];
            let p1 = self.points[s];
            let p2 = self.points[(s + 1) % n];
            let p3 = self.points[if s + 2 >= n { if self.cyclic { (s + 2) % n } else { n - 1 } } else { s + 2 }];
            out.push(p1);
            for k in 1..=c {
                let t = k as f32 / (c + 1) as f32;
                let t2 = t * t;
                let t3 = t2 * t;
                let mut co = [0.0f32; 3];
                for ax in 0..3 {
                    co[ax] = 0.5 * ((2.0 * p1.co[ax])
                        + (-p0.co[ax] + p2.co[ax]) * t
                        + (2.0 * p0.co[ax] - 5.0 * p1.co[ax] + 4.0 * p2.co[ax] - p3.co[ax]) * t2
                        + (-p0.co[ax] + 3.0 * p1.co[ax] - 3.0 * p2.co[ax] + p3.co[ax]) * t3);
                }
                let pr = p1.pressure + (p2.pressure - p1.pressure) * t;
                let st = p1.strength + (p2.strength - p1.strength) * t;
                let mut col = [0.0f32; 4];
                for ch in 0..4 { col[ch] = p1.color[ch] + (p2.color[ch] - p1.color[ch]) * t; }
                out.push(GpPoint { co, pressure: pr, strength: st, color: col });
            }
        }
        if !self.cyclic {
            out.push(self.points[n - 1]);
        }
        self.points = out;
    }

    /// Exact 3D Ramer-Douglas-Peucker stroke simplification removing redundant points within `epsilon`!
    pub fn simplify_rdp(&mut self, epsilon: f32) {
        let n = self.points.len();
        if n <= 2 || !epsilon.is_finite() || epsilon <= 0.0 {
            return;
        }
        let mut keep = vec![false; n];
        keep[0] = true;
        keep[n - 1] = true;
        rdp_recurse(&self.points, 0, n - 1, epsilon * epsilon, &mut keep);
        let mut next = Vec::new();
        for (i, &k) in keep.iter().enumerate() {
            if k { next.push(self.points[i]); }
        }
        if next.len() >= 2 {
            self.points = next;
        }
    }

    /// Erases all points inside `(center, radius)` and returns 0, 1, or multiple split sub-strokes!
    pub fn erase_sphere(&self, center: [f32; 3], radius: f32) -> Vec<GpStroke> {
        let r2 = radius.max(0.0).powi(2);
        let mut out = Vec::new();
        let mut cur = Vec::new();
        for &pt in &self.points {
            let d2 = dist2(pt.co, center);
            if d2 <= r2 {
                if cur.len() >= 2 {
                    let mut st = self.clone();
                    st.points = std::mem::take(&mut cur);
                    st.cyclic = false;
                    out.push(st);
                } else {
                    cur.clear();
                }
            } else {
                cur.push(pt);
            }
        }
        if cur.len() >= 2 {
            let mut st = self.clone();
            st.points = cur;
            if out.is_empty() && st.points.len() == self.points.len() {
                st.cyclic = self.cyclic;
            } else {
                st.cyclic = false;
            }
            out.push(st);
        }
        out
    }
}

fn rdp_recurse(pts: &[GpPoint], a: usize, b: usize, eps2: f32, keep: &mut [bool]) {
    if b <= a + 1 { return; }
    let pa = pts[a].co;
    let pb = pts[b].co;
    let ab = sub3(pb, pa);
    let ab2 = dot3(ab, ab);
    let mut best_d2 = -1.0f32;
    let mut best_i = a;
    for i in (a + 1)..b {
        let ap = sub3(pts[i].co, pa);
        let t = if ab2 > 1e-12 { (dot3(ap, ab) / ab2).clamp(0.0, 1.0) } else { 0.0 };
        let proj = add3(pa, scale3(ab, t));
        let d2 = dist2(pts[i].co, proj);
        if d2 > best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    if best_d2 > eps2 {
        keep[best_i] = true;
        rdp_recurse(pts, a, best_i, eps2, keep);
        rdp_recurse(pts, best_i, b, eps2, keep);
    }
}

#[derive(Debug, Clone, Default)]
pub struct GpFrame {
    pub frame_number: i32,
    pub strokes: Vec<GpStroke>,
}

#[derive(Debug, Clone)]
pub struct GpLayer {
    pub name: String,
    pub opacity: f32,
    pub visible: bool,
    pub locked: bool,
    pub onion_skin: bool,
    pub frames: BTreeMap<i32, GpFrame>,
}

impl GpLayer {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            opacity: 1.0,
            visible: true,
            locked: false,
            onion_skin: false,
            frames: BTreeMap::new(),
        }
    }

    pub fn ensure_frame(&mut self, frame_number: i32) -> &mut GpFrame {
        self.frames.entry(frame_number).or_insert_with(|| GpFrame { frame_number, strokes: Vec::new() })
    }

    /// Returns the active keyframe at `frame_number` (holding the latest keyframe `<= frame_number`).
    pub fn active_frame(&self, frame_number: i32) -> Option<&GpFrame> {
        self.frames.range(..=frame_number).next_back().map(|(_, f)| f)
    }
}

#[derive(Debug, Clone)]
pub enum GpModifier {
    /// Progressively draws strokes over `[start_frame, start_frame + length]`.
    Build { start_frame: i32, length: i32 },
    Noise { position_amp: f32, thickness_amp: f32, seed: u32 },
    Thickness { scale: f32 },
    Tint { color: [f32; 4], factor: f32 },
    Mirror { axis: u8 },
    Smooth { factor: f32, iterations: u32 },
    Simplify { epsilon: f32 },
}

#[derive(Debug, Clone, Default)]
pub struct GreasePencilObject {
    pub name: String,
    pub layers: Vec<GpLayer>,
    pub modifiers: Vec<GpModifier>,
}

impl GreasePencilObject {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), layers: Vec::new(), modifiers: Vec::new() }
    }

    pub fn add_layer(&mut self, name: impl Into<String>) -> usize {
        let idx = self.layers.len();
        self.layers.push(GpLayer::new(name));
        idx
    }

    /// Evaluates all visible layers at `frame_number` and applies the non-destructive `GpModifier` stack!
    pub fn evaluate_frame(&self, frame_number: i32) -> Vec<GpStroke> {
        let mut strokes = Vec::new();
        for layer in &self.layers {
            if !layer.visible || layer.opacity <= 1e-4 { continue; }
            let Some(frame) = layer.active_frame(frame_number) else { continue; };
            for s in &frame.strokes {
                let mut st = s.clone();
                if layer.opacity < 1.0 {
                    for pt in &mut st.points { pt.strength *= layer.opacity; }
                    if let Some(ref mut fc) = st.fill_color { fc[3] *= layer.opacity; }
                }
                strokes.push(st);
            }
        }

        for m in &self.modifiers {
            match *m {
                GpModifier::Build { start_frame, length } => {
                    let frac = ((frame_number - start_frame) as f32 / length.max(1) as f32).clamp(0.0, 1.0);
                    let total_pts: usize = strokes.iter().map(|s| s.points.len()).sum();
                    let mut budget = (total_pts as f32 * frac).round() as usize;
                    let mut kept = Vec::new();
                    for mut st in strokes {
                        if budget == 0 { break; }
                        if st.points.len() <= budget {
                            budget -= st.points.len();
                            kept.push(st);
                        } else {
                            if budget >= 2 {
                                st.points.truncate(budget);
                                st.cyclic = false;
                                kept.push(st);
                            }
                            budget = 0;
                        }
                    }
                    strokes = kept;
                }
                GpModifier::Noise { position_amp, thickness_amp, seed } => {
                    for (si, st) in strokes.iter_mut().enumerate() {
                        for (pi, pt) in st.points.iter_mut().enumerate() {
                            let h0 = gp_hash(si as u32, pi as u32, seed);
                            let h1 = gp_hash(si as u32, pi as u32, seed.wrapping_add(17));
                            let h2 = gp_hash(si as u32, pi as u32, seed.wrapping_add(53));
                            let h3 = gp_hash(si as u32, pi as u32, seed.wrapping_add(97));
                            pt.co[0] += h0 * position_amp;
                            pt.co[1] += h1 * position_amp;
                            pt.co[2] += h2 * position_amp;
                            pt.pressure = (pt.pressure + h3 * thickness_amp).max(0.05);
                        }
                    }
                }
                GpModifier::Thickness { scale } => {
                    let sc = scale.max(0.01);
                    for st in &mut strokes {
                        st.line_width *= sc;
                    }
                }
                GpModifier::Tint { color, factor } => {
                    let f = factor.clamp(0.0, 1.0);
                    for st in &mut strokes {
                        for pt in &mut st.points {
                            for k in 0..4 { pt.color[k] += (color[k] - pt.color[k]) * f; }
                        }
                    }
                }
                GpModifier::Mirror { axis } => {
                    let ax = (axis as usize).min(2);
                    let orig = strokes.clone();
                    for mut st in orig {
                        for pt in &mut st.points {
                            pt.co[ax] = -pt.co[ax];
                        }
                        strokes.push(st);
                    }
                }
                GpModifier::Smooth { factor, iterations } => {
                    for st in &mut strokes { st.smooth(factor, iterations); }
                }
                GpModifier::Simplify { epsilon } => {
                    for st in &mut strokes { st.simplify_rdp(epsilon); }
                }
            }
        }
        strokes
    }

    /// Triangulates all evaluated strokes & interior fills into a `COLOR0` + `UV0` render `Mesh`!
    pub fn to_render_mesh(&self, frame_number: i32, camera_pos: [f32; 3]) -> Mesh {
        let strokes = self.evaluate_frame(frame_number);
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut colors: Vec<[f32; 4]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut offsets = vec![0u32];
        let mut flat = Vec::new();

        for st in &strokes {
            let n = st.points.len();
            if n < 2 { continue; }
            // 1. Optional interior polygon fill (triangle fan from centroid).
            if let Some(fc) = st.fill_color {
                if n >= 3 && fc[3] > 1e-4 {
                    let mut cen = [0.0f32; 3];
                    for pt in &st.points {
                        cen[0] += pt.co[0]; cen[1] += pt.co[1]; cen[2] += pt.co[2];
                    }
                    let inv = 1.0 / n as f32;
                    cen = [cen[0] * inv, cen[1] * inv, cen[2] * inv];
                    let c_idx = verts.len() as u32;
                    verts.push(cen);
                    colors.push(fc);
                    uvs.push([0.5, 0.5]);
                    let ring_base = verts.len() as u32;
                    for pt in &st.points {
                        verts.push(pt.co);
                        colors.push(fc);
                        uvs.push([0.5, 0.5]);
                    }
                    for i in 0..n {
                        let ni = (i + 1) % n;
                        flat.extend_from_slice(&[c_idx, ring_base + i as u32, ring_base + ni as u32]);
                        offsets.push(flat.len() as u32);
                    }
                }
            }
            // 2. Variable-pressure camera-facing stroke ribbon!
            let base = verts.len() as u32;
            for i in 0..n {
                let pt = st.points[i];
                let prev = st.points[if i == 0 { if st.cyclic { n - 1 } else { 0 } } else { i - 1 }].co;
                let next = st.points[if i + 1 == n { if st.cyclic { 0 } else { n - 1 } } else { i + 1 }].co;
                let tan = norm3(sub3(next, prev));
                let view = norm3(sub3(camera_pos, pt.co));
                let mut side = cross3(tan, view);
                if len3(side) < 1e-5 {
                    let up = if tan[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                    side = cross3(tan, up);
                }
                side = norm3(side);
                let hw = 0.5 * st.line_width * pt.pressure;
                let col = [pt.color[0], pt.color[1], pt.color[2], (pt.color[3] * pt.strength).clamp(0.0, 1.0)];
                let v_u = i as f32 / (n - 1).max(1) as f32;
                verts.push(sub3(pt.co, scale3(side, hw)));
                colors.push(col);
                uvs.push([0.0, v_u]);
                verts.push(add3(pt.co, scale3(side, hw)));
                colors.push(col);
                uvs.push([1.0, v_u]);
            }
            let segs = if st.cyclic { n } else { n - 1 };
            for i in 0..segs {
                let ni = (i + 1) % n;
                let a = base + (i * 2) as u32;
                let b = a + 1;
                let c = base + (ni * 2 + 1) as u32;
                let d = base + (ni * 2) as u32;
                flat.extend_from_slice(&[a, b, c, d]);
                offsets.push(flat.len() as u32);
            }
        }

        if verts.is_empty() {
            return Mesh::from_parts(&self.name, GeometryStore::with_capacity(0, 0), None);
        }
        let mut mesh = Mesh::from_polygons(&self.name, &verts, &offsets, &flat);
        if let AttrColumn::Vec4(col) =
            mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, verts.len())
        {
            *col = colors;
        }
        if let AttrColumn::Vec2(col) =
            mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
        {
            *col = uvs;
        }
        mesh
    }
}

fn gp_hash(a: u32, b: u32, seed: u32) -> f32 {
    let mut h = a.wrapping_mul(0x27d4_eb2d) ^ b.wrapping_mul(0x85eb_ca6b) ^ seed.wrapping_mul(0x1656_67b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    ((h & 0x00ff_ffff) as f32 / 16_777_215.0) * 2.0 - 1.0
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
    if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
}
