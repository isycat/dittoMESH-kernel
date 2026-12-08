//! Substance Designer-Class Procedural Material Node Graph Engine (`material_graph.rs`).
//!
//! Zero-dependency, 16-core `parallel_for` procedural PBR texture graph with:
//! - Full 24 Photoshop / Substance blend modes (including Reoriented Normal Mapping `NormalCombine`)
//! - 100% seamless tileable atomic generators (`PerlinNoise`, `FbmNoise`, `Voronoi`, `TileGenerator`,
//!   `Shape`, `Gradient`, `Scratches`, `Splatter`, `UniformColor`, `MeshMapInput`, `ExternalInput`)
//! - Full Substance Designer filter & warp suite (`Blend`, `Levels`, `HistogramScan`, `HistogramRange`,
//!   `GradientMap`, `Hsl`, `Blur`, `DirectionalBlur`, `SlopeBlur`, `Warp`, `DirectionalWarp`,
//!   `Transform2D`, `Bevel`, `HeightToNormal`, `CurvatureFromNormal`, `AoFromHeight`, `Invert`,
//!   `Sharpen`, `Quantize`, `MathOp`, `ChannelSplit`, `RgbaMerge`)
//! - Per-node incremental DAG caching: editing node `k` only re-evaluates dirty downstream nodes!

use std::collections::HashMap;

use crate::pool::parallel_for;

pub type NodeId = usize;

/// Baked mesh map kinds produced by `MeshMapBaker` and consumed by `MaterialGraph` & Smart Masks.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshMapKind {
    AmbientOcclusion = 0,
    Curvature = 1,
    WorldNormal = 2,
    TangentNormal = 3,
    Position = 4,
    Thickness = 5,
    BentNormal = 6,
    IdMap = 7,
}

/// Full 24 Photoshop / Substance Painter / Substance Designer blend modes.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerBlendMode {
    #[default]
    Normal = 0,
    PassThrough = 1,
    Multiply = 2,
    Divide = 3,
    Add = 4,
    Subtract = 5,
    Screen = 6,
    Overlay = 7,
    SoftLight = 8,
    HardLight = 9,
    LinearLight = 10,
    VividLight = 11,
    PinLight = 12,
    ColorDodge = 13,
    ColorBurn = 14,
    Darken = 15,
    Lighten = 16,
    Difference = 17,
    Exclusion = 18,
    Hue = 19,
    Saturation = 20,
    Color = 21,
    Luminosity = 22,
    /// Reoriented Normal Mapping (RNM) for tangent-space normal maps (matches Substance's Normal Combine).
    NormalCombine = 23,
}

impl LayerBlendMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::PassThrough,
            2 => Self::Multiply,
            3 => Self::Divide,
            4 => Self::Add,
            5 => Self::Subtract,
            6 => Self::Screen,
            7 => Self::Overlay,
            8 => Self::SoftLight,
            9 => Self::HardLight,
            10 => Self::LinearLight,
            11 => Self::VividLight,
            12 => Self::PinLight,
            13 => Self::ColorDodge,
            14 => Self::ColorBurn,
            15 => Self::Darken,
            16 => Self::Lighten,
            17 => Self::Difference,
            18 => Self::Exclusion,
            19 => Self::Hue,
            20 => Self::Saturation,
            21 => Self::Color,
            22 => Self::Luminosity,
            23 => Self::NormalCombine,
            _ => Self::Normal,
        }
    }
}

/// Linear RGBA floating-point 2D texture tile (seamless tileable operations & zero-copy GPU packing).
#[derive(Debug, Clone)]
pub struct Tex2D {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 4]>,
}

impl Tex2D {
    pub fn new(width: u32, height: u32, fill: [f32; 4]) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            data: vec![fill; (w as usize) * (h as usize)],
        }
    }

    pub fn new_gray(width: u32, height: u32, v: f32) -> Self {
        Self::new(width, height, [v, v, v, 1.0])
    }

    #[inline]
    pub fn get_wrap(&self, x: i32, y: i32) -> [f32; 4] {
        let w = self.width as i32;
        let h = self.height as i32;
        let wx = x.rem_euclid(w) as usize;
        let wy = y.rem_euclid(h) as usize;
        self.data[wy * (self.width as usize) + wx]
    }

    #[inline]
    pub fn sample_wrap(&self, u: f32, v: f32) -> [f32; 4] {
        let fu = u.rem_euclid(1.0) * self.width as f32 - 0.5;
        let fv = v.rem_euclid(1.0) * self.height as f32 - 0.5;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let c00 = self.get_wrap(x0, y0);
        let c10 = self.get_wrap(x0 + 1, y0);
        let c01 = self.get_wrap(x0, y0 + 1);
        let c11 = self.get_wrap(x0 + 1, y0 + 1);
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    #[inline]
    pub fn sample_clamp(&self, u: f32, v: f32) -> [f32; 4] {
        let w = self.width as i32;
        let h = self.height as i32;
        let fu = u.clamp(0.0, 1.0) * (w as f32 - 1.0);
        let fv = v.clamp(0.0, 1.0) * (h as f32 - 1.0);
        let x0 = (fu.floor() as i32).clamp(0, w - 1);
        let y0 = (fv.floor() as i32).clamp(0, h - 1);
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let tw = self.width as usize;
        let c00 = self.data[y0 as usize * tw + x0 as usize];
        let c10 = self.data[y0 as usize * tw + x1 as usize];
        let c01 = self.data[y1 as usize * tw + x0 as usize];
        let c11 = self.data[y1 as usize * tw + x1 as usize];
        let mut out = [0.0f32; 4];
        for k in 0..4 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    #[inline]
    pub fn sample_gray_wrap(&self, u: f32, v: f32) -> f32 {
        self.sample_wrap(u, v)[0]
    }

    /// Packs linear RGBA floats into RGBA8 bytes (`srgb = true` applies 2.2 gamma to RGB, false keeps linear for data maps).
    pub fn pack_rgba8(&self, srgb: bool) -> Vec<u8> {
        let mut out = vec![0u8; self.data.len() * 4];
        for (i, c) in self.data.iter().enumerate() {
            let enc = |v: f32| -> u8 {
                let cl = v.clamp(0.0, 1.0);
                let g = if srgb { cl.powf(1.0 / 2.2) } else { cl };
                (g * 255.0 + 0.5) as u8
            };
            out[i * 4] = enc(c[0]);
            out[i * 4 + 1] = enc(c[1]);
            out[i * 4 + 2] = enc(c[2]);
            out[i * 4 + 3] = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        out
    }
}

/// Complete PBR texture set output from `MaterialGraph` or `MaterialLayerStack`.
#[derive(Debug, Clone)]
pub struct PbrTextureSet {
    pub base_color: Tex2D,
    pub metallic: Tex2D,
    pub roughness: Tex2D,
    pub height: Tex2D,
    pub normal: Tex2D,
    pub ao: Tex2D,
    pub emissive: Tex2D,
}

impl PbrTextureSet {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            base_color: Tex2D::new(width, height, [0.5, 0.5, 0.5, 1.0]),
            metallic: Tex2D::new_gray(width, height, 0.0),
            roughness: Tex2D::new_gray(width, height, 0.5),
            height: Tex2D::new_gray(width, height, 0.5),
            normal: Tex2D::new(width, height, [0.5, 0.5, 1.0, 1.0]),
            ao: Tex2D::new_gray(width, height, 1.0),
            emissive: Tex2D::new(width, height, [0.0, 0.0, 0.0, 1.0]),
        }
    }
}

// ============================================================================
// Photoshop / Substance Color Space & 24-Mode Blending Math
// ============================================================================

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    let mut r = [c[0] + d, c[1] + d, c[2] + d];
    let mn = r[0].min(r[1]).min(r[2]);
    let mx = r[0].max(r[1]).max(r[2]);
    if mn < 0.0 {
        let denom = (l - mn).max(1e-6);
        for v in &mut r {
            *v = l + ((*v - l) * l) / denom;
        }
    }
    if mx > 1.0 {
        let denom = (mx - l).max(1e-6);
        for v in &mut r {
            *v = l + ((*v - l) * (1.0 - l)) / denom;
        }
    }
    r
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] { idx.swap(0, 1); }
    if c[idx[1]] > c[idx[2]] { idx.swap(1, 2); }
    if c[idx[0]] > c[idx[1]] { idx.swap(0, 1); }
    let mut out = [0.0f32; 3];
    let span = c[idx[2]] - c[idx[0]];
    if span > 1e-6 {
        out[idx[1]] = ((c[idx[1]] - c[idx[0]]) * s) / span;
        out[idx[2]] = s;
    }
    out
}

pub fn rgb_to_hsl(c: [f32; 3]) -> [f32; 3] {
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    let l = 0.5 * (mx + mn);
    let d = mx - mn;
    if d < 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = if l > 0.5 { d / (2.0 - mx - mn).max(1e-6) } else { d / (mx + mn).max(1e-6) };
    let mut h = if (mx - c[0]).abs() < 1e-6 {
        (c[1] - c[2]) / d + if c[1] < c[2] { 6.0 } else { 0.0 }
    } else if (mx - c[1]).abs() < 1e-6 {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    h /= 6.0;
    [h.rem_euclid(1.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0)]
}

pub fn hsl_to_rgb(hsl: [f32; 3]) -> [f32; 3] {
    let (h, s, l) = (hsl[0].rem_euclid(1.0), hsl[1].clamp(0.0, 1.0), hsl[2].clamp(0.0, 1.0));
    if s < 1e-6 {
        return [l, l, l];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| -> f32 {
        if t < 0.0 { t += 1.0; }
        if t > 1.0 { t -= 1.0; }
        if t < 1.0 / 6.0 { return p + (q - p) * 6.0 * t; }
        if t < 0.5 { return q; }
        if t < 2.0 / 3.0 { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
        p
    };
    [hue2rgb(h + 1.0 / 3.0), hue2rgb(h), hue2rgb(h - 1.0 / 3.0)]
}

/// Reoriented Normal Mapping (RNM) blending two `[0, 1]` tangent-space normal maps with `opacity`.
#[inline]
pub fn blend_normal_rnm(base: [f32; 4], top: [f32; 4], opacity: f32) -> [f32; 4] {
    let a = opacity.clamp(0.0, 1.0);
    if a <= 1e-6 {
        return base;
    }
    let t = [base[0] * 2.0 - 1.0, base[1] * 2.0 - 1.0, (base[2] * 2.0 - 1.0) + 1.0];
    let ux = (top[0] * 2.0 - 1.0) * a;
    let uy = (top[1] * 2.0 - 1.0) * a;
    let uz = (1.0 - a) + (top[2] * 2.0 - 1.0) * a;
    let u = [-ux, -uy, uz];
    let dot = t[0] * u[0] + t[1] * u[1] + t[2] * u[2];
    let tz = t[2].max(1e-5);
    let r = [
        t[0] * dot / tz - u[0],
        t[1] * dot / tz - u[1],
        (t[2] * dot / tz - u[2]).max(0.05),
    ];
    let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-6);
    [
        (r[0] / l) * 0.5 + 0.5,
        (r[1] / l) * 0.5 + 0.5,
        (r[2] / l) * 0.5 + 0.5,
        base[3],
    ]
}

/// Evaluates any of the 24 Photoshop / Substance blend modes between `base` and `top` with `opacity`.
#[inline]
pub fn blend_layer_rgba(base: [f32; 4], top: [f32; 4], opacity: f32, mode: LayerBlendMode) -> [f32; 4] {
    let a = (opacity * top[3]).clamp(0.0, 1.0);
    if a <= 1e-6 {
        return base;
    }
    if mode == LayerBlendMode::NormalCombine {
        return blend_normal_rnm(base, top, a);
    }
    let b3 = [base[0], base[1], base[2]];
    let t3 = [top[0], top[1], top[2]];

    let blended = match mode {
        LayerBlendMode::Normal | LayerBlendMode::PassThrough => t3,
        LayerBlendMode::Hue => set_lum(set_sat(t3, sat(b3)), lum(b3)),
        LayerBlendMode::Saturation => set_lum(set_sat(b3, sat(t3)), lum(b3)),
        LayerBlendMode::Color => set_lum(t3, lum(b3)),
        LayerBlendMode::Luminosity => set_lum(b3, lum(t3)),
        _ => {
            let mut r = [0.0f32; 3];
            for k in 0..3 {
                let b = b3[k];
                let s = t3[k];
                r[k] = match mode {
                    LayerBlendMode::Multiply => b * s,
                    LayerBlendMode::Divide => (b / s.max(1e-4)).min(1.0),
                    LayerBlendMode::Add => (b + s).min(1.0),
                    LayerBlendMode::Subtract => (b - s).max(0.0),
                    LayerBlendMode::Screen => 1.0 - (1.0 - b) * (1.0 - s),
                    LayerBlendMode::Overlay => if b < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) },
                    LayerBlendMode::SoftLight => (1.0 - 2.0 * s) * b * b + 2.0 * s * b,
                    LayerBlendMode::HardLight => if s < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) },
                    LayerBlendMode::LinearLight => (b + 2.0 * s - 1.0).clamp(0.0, 1.0),
                    LayerBlendMode::VividLight => if s < 0.5 {
                        (1.0 - (1.0 - b) / (2.0 * s).max(1e-4)).clamp(0.0, 1.0)
                    } else {
                        (b / (2.0 * (1.0 - s)).max(1e-4)).clamp(0.0, 1.0)
                    },
                    LayerBlendMode::PinLight => if s < 0.5 { b.min(2.0 * s) } else { b.max(2.0 * s - 1.0) },
                    LayerBlendMode::ColorDodge => (b / (1.0 - s).max(1e-4)).min(1.0),
                    LayerBlendMode::ColorBurn => (1.0 - (1.0 - b) / s.max(1e-4)).max(0.0),
                    LayerBlendMode::Darken => b.min(s),
                    LayerBlendMode::Lighten => b.max(s),
                    LayerBlendMode::Difference => (b - s).abs(),
                    LayerBlendMode::Exclusion => b + s - 2.0 * b * s,
                    _ => s,
                };
            }
            r
        }
    };
    let out_a = (base[3] + a * (1.0 - base[3])).clamp(0.0, 1.0);
    [
        base[0] + (blended[0] - base[0]) * a,
        base[1] + (blended[1] - base[1]) * a,
        base[2] + (blended[2] - base[2]) * a,
        out_a,
    ]
}

// ============================================================================
// Deterministic Seamless 2D & 3D Noise Helpers (Zero Dependencies!)
// ============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash2_f32(ix: i32, iy: i32, seed: u32) -> f32 {
    let h = hash_u32((ix as u32).wrapping_mul(374_761_393) ^ (iy as u32).wrapping_mul(668_265_263) ^ seed.wrapping_mul(2_246_822_519));
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn hash3_f32(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (ix as u32).wrapping_mul(374_761_393)
            ^ (iy as u32).wrapping_mul(668_265_263)
            ^ (iz as u32).wrapping_mul(2_147_483_647)
            ^ seed.wrapping_mul(1_597_334_677),
    );
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn fade5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Seamless periodic 2D gradient Perlin noise in `[0, 1]` with integer tile period `period`.
#[inline]
pub fn perlin_2d_tileable(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let p = period.max(1) as i32;
    let x = u.rem_euclid(1.0) * p as f32;
    let y = v.rem_euclid(1.0) * p as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sx = fade5(fx);
    let sy = fade5(fy);

    let grad = |gx: i32, gy: i32, dx: f32, dy: f32| -> f32 {
        let wx = gx.rem_euclid(p);
        let wy = gy.rem_euclid(p);
        let ang = hash2_f32(wx, wy, seed) * std::f32::consts::TAU;
        dx * ang.cos() + dy * ang.sin()
    };
    let n00 = grad(x0, y0, fx, fy);
    let n10 = grad(x0 + 1, y0, fx - 1.0, fy);
    let n01 = grad(x0, y0 + 1, fx, fy - 1.0);
    let n11 = grad(x0 + 1, y0 + 1, fx - 1.0, fy - 1.0);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    ((nx0 + (nx1 - nx0) * sy) * 0.7071 + 0.5).clamp(0.0, 1.0)
}

/// Seamless 3D value/gradient FBM noise (used by Triplanar Smart Masks & 3D Grunge!).
#[inline]
pub fn fbm_3d(pos: [f32; 3], scale: f32, octaves: u32, seed: u32) -> f32 {
    let mut amp = 0.5f32;
    let mut freq = scale.max(1e-4);
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    for oct in 0..octaves.clamp(1, 8) {
        let px = pos[0] * freq;
        let py = pos[1] * freq;
        let pz = pos[2] * freq;
        let ix = px.floor() as i32;
        let iy = py.floor() as i32;
        let iz = pz.floor() as i32;
        let fx = fade5(px - ix as f32);
        let fy = fade5(py - iy as f32);
        let fz = fade5(pz - iz as f32);
        let s = seed.wrapping_add(oct.wrapping_mul(1013));
        let c000 = hash3_f32(ix, iy, iz, s);
        let c100 = hash3_f32(ix + 1, iy, iz, s);
        let c010 = hash3_f32(ix, iy + 1, iz, s);
        let c110 = hash3_f32(ix + 1, iy + 1, iz, s);
        let c001 = hash3_f32(ix, iy, iz + 1, s);
        let c101 = hash3_f32(ix + 1, iy, iz + 1, s);
        let c011 = hash3_f32(ix, iy + 1, iz + 1, s);
        let c111 = hash3_f32(ix + 1, iy + 1, iz + 1, s);
        let x00 = c000 + (c100 - c000) * fx;
        let x10 = c010 + (c110 - c010) * fx;
        let x01 = c001 + (c101 - c001) * fx;
        let x11 = c011 + (c111 - c011) * fx;
        let y0 = x00 + (x10 - x00) * fy;
        let y1 = x01 + (x11 - x01) * fy;
        let val = y0 + (y1 - y0) * fz;
        sum += val * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    (sum / norm.max(1e-6)).clamp(0.0, 1.0)
}

// ============================================================================
// Substance Designer Node Operations & DAG
// ============================================================================

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoronoiMode {
    F1 = 0,
    F2 = 1,
    EdgeDistance = 2,
    CellId = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    Disc = 0,
    Square = 1,
    Cone = 2,
    Paraboloid = 3,
    Bell = 4,
    Stripes = 5,
    Checker = 6,
    Hexagon = 7,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphGradientKind {
    Linear = 0,
    Radial = 1,
    Reflected = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlopeBlurMode {
    Blur = 0,
    Min = 1,
    Max = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphMathOp {
    Add = 0,
    Subtract = 1,
    Multiply = 2,
    Divide = 3,
    Power = 4,
    Min = 5,
    Max = 6,
    Clamp01 = 7,
}

#[derive(Debug, Clone)]
pub enum GraphNodeOp {
    // --- Generators ---
    UniformColor { color: [f32; 4] },
    PerlinNoise { scale: u32, seed: u32 },
    FbmNoise { scale: u32, octaves: u32, persistence: f32, ridged: bool, seed: u32 },
    Voronoi { scale: u32, jitter: f32, mode: VoronoiMode, seed: u32 },
    TileGenerator {
        cols: u32,
        rows: u32,
        offset_row: f32,
        gap_x: f32,
        gap_y: f32,
        bevel: f32,
        luminance_random: f32,
        slope_random: f32,
        seed: u32,
    },
    Shape { kind: ShapeKind, scale: f32, sharpness: f32, tiling: u32 },
    Gradient { kind: GraphGradientKind, angle_rad: f32, repeat: f32 },
    Scratches {
        count: u32,
        length_min: f32,
        length_max: f32,
        width: f32,
        angle_rad: f32,
        angle_spread: f32,
        seed: u32,
    },
    Splatter { count: u32, radius_min: f32, radius_max: f32, luminance_var: f32, seed: u32 },
    MeshMapInput { map_kind: MeshMapKind },
    ExternalInput { slot: u32 },

    // --- Filters, Adjustments & Warps ---
    Blend { base: NodeId, top: NodeId, mask: Option<NodeId>, mode: LayerBlendMode, opacity: f32 },
    Levels { input: NodeId, in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32 },
    HistogramScan { input: NodeId, position: f32, contrast: f32 },
    HistogramRange { input: NodeId, range: f32, position: f32 },
    GradientMap { input: NodeId, stops: Vec<(f32, [f32; 4])> },
    Hsl { input: NodeId, hue_shift: f32, saturation: f32, lightness: f32 },
    Blur { input: NodeId, radius: f32 },
    DirectionalBlur { input: NodeId, length: f32, angle_rad: f32 },
    SlopeBlur { input: NodeId, slope: NodeId, intensity: f32, samples: u32, mode: SlopeBlurMode },
    Warp { input: NodeId, gradient: NodeId, intensity: f32 },
    DirectionalWarp { input: NodeId, intensity_map: NodeId, intensity: f32, angle_rad: f32 },
    Transform2D { input: NodeId, scale: [f32; 2], rotate_rad: f32, offset: [f32; 2] },
    Bevel { input: NodeId, distance: f32, smooth: f32 },
    HeightToNormal { input: NodeId, strength: f32 },
    CurvatureFromNormal { input: NodeId, intensity: f32 },
    AoFromHeight { input: NodeId, radius: f32, intensity: f32 },
    Invert { input: NodeId },
    Sharpen { input: NodeId, intensity: f32 },
    Quantize { input: NodeId, steps: u32 },
    MathOp { a: NodeId, b: Option<NodeId>, op: GraphMathOp, scalar: f32 },
    ChannelSplit { input: NodeId, channel: u8 },
    RgbaMerge { r: NodeId, g: NodeId, b: NodeId, a: Option<NodeId> },
}

impl GraphNodeOp {
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            Self::Blend { base, top, mask, .. } => {
                let mut v = vec![*base, *top];
                if let Some(m) = mask { v.push(*m); }
                v
            }
            Self::SlopeBlur { input, slope, .. } => vec![*input, *slope],
            Self::Warp { input, gradient, .. } => vec![*input, *gradient],
            Self::DirectionalWarp { input, intensity_map, .. } => vec![*input, *intensity_map],
            Self::MathOp { a, b, .. } => {
                let mut v = vec![*a];
                if let Some(b_id) = b { v.push(*b_id); }
                v
            }
            Self::RgbaMerge { r, g, b, a } => {
                let mut v = vec![*r, *g, *b];
                if let Some(a_id) = a { v.push(*a_id); }
                v
            }
            Self::Levels { input, .. }
            | Self::HistogramScan { input, .. }
            | Self::HistogramRange { input, .. }
            | Self::GradientMap { input, .. }
            | Self::Hsl { input, .. }
            | Self::Blur { input, .. }
            | Self::DirectionalBlur { input, .. }
            | Self::Transform2D { input, .. }
            | Self::Bevel { input, .. }
            | Self::HeightToNormal { input, .. }
            | Self::CurvatureFromNormal { input, .. }
            | Self::AoFromHeight { input, .. }
            | Self::Invert { input }
            | Self::Sharpen { input, .. }
            | Self::Quantize { input, .. }
            | Self::ChannelSplit { input, .. } => vec![*input],
            _ => Vec::new(),
        }
    }
}

/// Complete Substance Designer Material Graph with per-node incremental dirty caching.
#[derive(Debug, Clone, Default)]
pub struct MaterialGraph {
    pub name: String,
    pub nodes: Vec<GraphNodeOp>,
    pub node_names: Vec<String>,
    cache: Vec<Option<Tex2D>>,
    dirty: Vec<bool>,
    cached_res: (u32, u32),
    pub out_base_color: Option<NodeId>,
    pub out_metallic: Option<NodeId>,
    pub out_roughness: Option<NodeId>,
    pub out_height: Option<NodeId>,
    pub out_normal: Option<NodeId>,
    pub out_ao: Option<NodeId>,
    pub out_emissive: Option<NodeId>,
}

impl MaterialGraph {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    pub fn add_node(&mut self, name: impl Into<String>, op: GraphNodeOp) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(op);
        self.node_names.push(name.into());
        self.cache.push(None);
        self.dirty.push(true);
        id
    }

    /// Updates a node's parameters and invalidates ONLY this node and its transitive downstream dependents!
    pub fn set_node_op(&mut self, id: NodeId, op: GraphNodeOp) -> bool {
        if id >= self.nodes.len() {
            return false;
        }
        self.nodes[id] = op;
        self.invalidate_node(id);
        true
    }

    pub fn invalidate_node(&mut self, root: NodeId) {
        if root >= self.nodes.len() {
            return;
        }
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if !self.dirty[cur] {
                self.dirty[cur] = true;
            }
            for (nid, op) in self.nodes.iter().enumerate() {
                if !self.dirty[nid] && op.inputs().contains(&cur) {
                    stack.push(nid);
                }
            }
        }
    }

    pub fn invalidate_all(&mut self) {
        self.dirty.fill(true);
    }

    /// Evaluates a single node (recursively evaluating only dirty upstream dependencies) and returns `(tex, nodes_executed)`.
    pub fn eval_node(
        &mut self,
        id: NodeId,
        width: u32,
        height: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
    ) -> (Tex2D, usize) {
        let w = width.max(1);
        let h = height.max(1);
        if self.cached_res != (w, h) {
            self.invalidate_all();
            self.cached_res = (w, h);
        }
        let mut executed = 0usize;
        let mut visiting = vec![false; self.nodes.len()];
        self.eval_recursive(id, w, h, mesh_maps, externals, &mut visiting, &mut executed);
        let tex = self
            .cache
            .get(id)
            .and_then(|c| c.clone())
            .unwrap_or_else(|| Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0]));
        (tex, executed)
    }

    /// Evaluates all connected PBR outputs with incremental per-node caching; returns `(PbrTextureSet, nodes_executed)`.
    pub fn evaluate_pbr(
        &mut self,
        width: u32,
        height: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
    ) -> (PbrTextureSet, usize) {
        let w = width.max(1);
        let h = height.max(1);
        if self.cached_res != (w, h) {
            self.invalidate_all();
            self.cached_res = (w, h);
        }
        let mut total_exec = 0usize;
        let mut out = PbrTextureSet::new(w, h);
        let mut visiting = vec![false; self.nodes.len()];

        let outs = [
            self.out_base_color,
            self.out_metallic,
            self.out_roughness,
            self.out_height,
            self.out_normal,
            self.out_ao,
            self.out_emissive,
        ];
        for id in outs.into_iter().flatten() {
            if id < self.nodes.len() {
                self.eval_recursive(id, w, h, mesh_maps, externals, &mut visiting, &mut total_exec);
            }
        }
        if let Some(id) = self.out_base_color { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.base_color = t; } }
        if let Some(id) = self.out_metallic { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.metallic = t; } }
        if let Some(id) = self.out_roughness { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.roughness = t; } }
        if let Some(id) = self.out_height { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.height = t; } }
        if let Some(id) = self.out_normal {
            if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.normal = t; }
        } else if self.out_height.is_some() {
            out.normal = eval_height_to_normal(&out.height, 2.0);
        }
        if let Some(id) = self.out_ao { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.ao = t; } }
        if let Some(id) = self.out_emissive { if let Some(t) = self.cache.get(id).and_then(|c| c.clone()) { out.emissive = t; } }
        (out, total_exec)
    }

    fn eval_recursive(
        &mut self,
        id: NodeId,
        w: u32,
        h: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
        visiting: &mut [bool],
        executed: &mut usize,
    ) {
        if id >= self.nodes.len() || (!self.dirty[id] && self.cache[id].is_some()) || visiting[id] {
            return;
        }
        visiting[id] = true;
        let op = self.nodes[id].clone();
        for inp in op.inputs() {
            self.eval_recursive(inp, w, h, mesh_maps, externals, visiting, executed);
        }
        let get = |nid: NodeId, cache: &[Option<Tex2D>]| -> Tex2D {
            cache
                .get(nid)
                .and_then(|c| c.clone())
                .unwrap_or_else(|| Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0]))
        };
        let result = match &op {
            GraphNodeOp::UniformColor { color } => Tex2D::new(w, h, *color),
            GraphNodeOp::PerlinNoise { scale, seed } => eval_perlin(w, h, *scale, *seed),
            GraphNodeOp::FbmNoise { scale, octaves, persistence, ridged, seed } => {
                eval_fbm(w, h, *scale, *octaves, *persistence, *ridged, *seed)
            }
            GraphNodeOp::Voronoi { scale, jitter, mode, seed } => {
                eval_voronoi(w, h, *scale, *jitter, *mode, *seed)
            }
            GraphNodeOp::TileGenerator { cols, rows, offset_row, gap_x, gap_y, bevel, luminance_random, slope_random, seed } => {
                eval_tile_generator(w, h, *cols, *rows, *offset_row, *gap_x, *gap_y, *bevel, *luminance_random, *slope_random, *seed)
            }
            GraphNodeOp::Shape { kind, scale, sharpness, tiling } => {
                eval_shape(w, h, *kind, *scale, *sharpness, *tiling)
            }
            GraphNodeOp::Gradient { kind, angle_rad, repeat } => eval_gradient(w, h, *kind, *angle_rad, *repeat),
            GraphNodeOp::Scratches { count, length_min, length_max, width, angle_rad, angle_spread, seed } => {
                eval_scratches(w, h, *count, *length_min, *length_max, *width, *angle_rad, *angle_spread, *seed)
            }
            GraphNodeOp::Splatter { count, radius_min, radius_max, luminance_var, seed } => {
                eval_splatter(w, h, *count, *radius_min, *radius_max, *luminance_var, *seed)
            }
            GraphNodeOp::MeshMapInput { map_kind } => {
                if let Some(m) = mesh_maps.get(map_kind) {
                    if m.width == w && m.height == h { m.clone() } else { eval_resample(m, w, h) }
                } else {
                    match map_kind {
                        MeshMapKind::AmbientOcclusion | MeshMapKind::Thickness => Tex2D::new_gray(w, h, 1.0),
                        MeshMapKind::Curvature => Tex2D::new_gray(w, h, 0.5),
                        MeshMapKind::WorldNormal | MeshMapKind::TangentNormal | MeshMapKind::BentNormal => {
                            Tex2D::new(w, h, [0.5, 0.5, 1.0, 1.0])
                        }
                        _ => Tex2D::new(w, h, [0.5, 0.5, 0.5, 1.0]),
                    }
                }
            }
            GraphNodeOp::ExternalInput { slot } => {
                if let Some(m) = externals.get(slot) {
                    if m.width == w && m.height == h { m.clone() } else { eval_resample(m, w, h) }
                } else {
                    Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0])
                }
            }
            GraphNodeOp::Blend { base, top, mask, mode, opacity } => {
                let b = get(*base, &self.cache);
                let t = get(*top, &self.cache);
                let m = mask.map(|mid| get(mid, &self.cache));
                eval_blend(&b, &t, m.as_ref(), *mode, *opacity)
            }
            GraphNodeOp::Levels { input, in_low, in_mid, in_high, out_low, out_high } => {
                eval_levels(&get(*input, &self.cache), *in_low, *in_mid, *in_high, *out_low, *out_high)
            }
            GraphNodeOp::HistogramScan { input, position, contrast } => {
                eval_histogram_scan(&get(*input, &self.cache), *position, *contrast)
            }
            GraphNodeOp::HistogramRange { input, range, position } => {
                eval_histogram_range(&get(*input, &self.cache), *range, *position)
            }
            GraphNodeOp::GradientMap { input, stops } => eval_gradient_map(&get(*input, &self.cache), stops),
            GraphNodeOp::Hsl { input, hue_shift, saturation, lightness } => {
                eval_hsl(&get(*input, &self.cache), *hue_shift, *saturation, *lightness)
            }
            GraphNodeOp::Blur { input, radius } => eval_gaussian_blur(&get(*input, &self.cache), *radius),
            GraphNodeOp::DirectionalBlur { input, length, angle_rad } => {
                eval_directional_blur(&get(*input, &self.cache), *length, *angle_rad)
            }
            GraphNodeOp::SlopeBlur { input, slope, intensity, samples, mode } => {
                eval_slope_blur(&get(*input, &self.cache), &get(*slope, &self.cache), *intensity, *samples, *mode)
            }
            GraphNodeOp::Warp { input, gradient, intensity } => {
                eval_warp(&get(*input, &self.cache), &get(*gradient, &self.cache), *intensity)
            }
            GraphNodeOp::DirectionalWarp { input, intensity_map, intensity, angle_rad } => {
                eval_directional_warp(&get(*input, &self.cache), &get(*intensity_map, &self.cache), *intensity, *angle_rad)
            }
            GraphNodeOp::Transform2D { input, scale, rotate_rad, offset } => {
                eval_transform_2d(&get(*input, &self.cache), *scale, *rotate_rad, *offset)
            }
            GraphNodeOp::Bevel { input, distance, smooth } => eval_bevel(&get(*input, &self.cache), *distance, *smooth),
            GraphNodeOp::HeightToNormal { input, strength } => eval_height_to_normal(&get(*input, &self.cache), *strength),
            GraphNodeOp::CurvatureFromNormal { input, intensity } => {
                eval_curvature_from_normal(&get(*input, &self.cache), *intensity)
            }
            GraphNodeOp::AoFromHeight { input, radius, intensity } => {
                eval_ao_from_height(&get(*input, &self.cache), *radius, *intensity)
            }
            GraphNodeOp::Invert { input } => eval_invert(&get(*input, &self.cache)),
            GraphNodeOp::Sharpen { input, intensity } => eval_sharpen(&get(*input, &self.cache), *intensity),
            GraphNodeOp::Quantize { input, steps } => eval_quantize(&get(*input, &self.cache), *steps),
            GraphNodeOp::MathOp { a, b, op, scalar } => {
                let ta = get(*a, &self.cache);
                let tb = b.map(|bid| get(bid, &self.cache));
                eval_math_op(&ta, tb.as_ref(), *op, *scalar)
            }
            GraphNodeOp::ChannelSplit { input, channel } => eval_channel_split(&get(*input, &self.cache), *channel),
            GraphNodeOp::RgbaMerge { r, g, b, a } => {
                let tr = get(*r, &self.cache);
                let tg = get(*g, &self.cache);
                let tb = get(*b, &self.cache);
                let ta = a.map(|aid| get(aid, &self.cache));
                eval_rgba_merge(&tr, &tg, &tb, ta.as_ref())
            }
        };
        self.cache[id] = Some(result);
        self.dirty[id] = false;
        visiting[id] = false;
        *executed += 1;
    }
}

// ============================================================================
// 16-Core Parallel Tileable Generators & Filters
// ============================================================================

fn eval_resample(src: &Tex2D, w: u32, h: u32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for x in 0..wu {
                let u = (x as f32 + 0.5) * inv_w;
                *dst.add(row + x) = src.sample_wrap(u, v);
            }
        }
    });
    out
}

pub fn eval_perlin(w: u32, h: u32, scale: u32, seed: u32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for x in 0..wu {
                let u = (x as f32 + 0.5) * inv_w;
                let n = perlin_2d_tileable(u, v, scale.max(1), seed);
                *dst.add(row + x) = [n, n, n, 1.0];
            }
        }
    });
    out
}

pub fn eval_fbm(w: u32, h: u32, scale: u32, octaves: u32, persistence: f32, ridged: bool, seed: u32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let octs = octaves.clamp(1, 10);
    let pers = persistence.clamp(0.1, 0.9);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for x in 0..wu {
                let u = (x as f32 + 0.5) * inv_w;
                let mut sum = 0.0f32;
                let mut norm = 0.0f32;
                let mut amp = 1.0f32;
                let mut freq = scale.max(1);
                for o in 0..octs {
                    let mut n = perlin_2d_tileable(u, v, freq, seed.wrapping_add(o.wrapping_mul(7919)));
                    if ridged {
                        n = 1.0 - (n * 2.0 - 1.0).abs();
                        n *= n;
                    }
                    sum += n * amp;
                    norm += amp;
                    amp *= pers;
                    freq = freq.saturating_mul(2);
                }
                let val = (sum / norm.max(1e-6)).clamp(0.0, 1.0);
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

pub fn eval_voronoi(w: u32, h: u32, scale: u32, jitter: f32, mode: VoronoiMode, seed: u32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let sc = scale.max(1) as i32;
    let jit = jitter.clamp(0.0, 1.0);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let py = ((y as f32 + 0.5) * inv_h) * sc as f32;
            let iy = py.floor() as i32;
            let row = y * wu;
            for x in 0..wu {
                let px = ((x as f32 + 0.5) * inv_w) * sc as f32;
                let ix = px.floor() as i32;
                let mut d1 = f32::INFINITY;
                let mut d2 = f32::INFINITY;
                let mut cid = 0.0f32;
                for oy in -1..=1 {
                    let ny = iy + oy;
                    let wy = ny.rem_euclid(sc);
                    for ox in -1..=1 {
                        let nx = ix + ox;
                        let wx = nx.rem_euclid(sc);
                        let rx = hash2_f32(wx, wy, seed) * jit + (1.0 - jit) * 0.5;
                        let ry = hash2_f32(wx, wy, seed.wrapping_add(1337)) * jit + (1.0 - jit) * 0.5;
                        let dx = (nx as f32 + rx) - px;
                        let dy = (ny as f32 + ry) - py;
                        let d = (dx * dx + dy * dy).sqrt();
                        if d < d1 {
                            d2 = d1;
                            d1 = d;
                            cid = hash2_f32(wx, wy, seed.wrapping_add(9001));
                        } else if d < d2 {
                            d2 = d;
                        }
                    }
                }
                let val = match mode {
                    VoronoiMode::F1 => d1.clamp(0.0, 1.0),
                    VoronoiMode::F2 => d2.clamp(0.0, 1.0),
                    VoronoiMode::EdgeDistance => (d2 - d1).clamp(0.0, 1.0),
                    VoronoiMode::CellId => cid,
                };
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub fn eval_tile_generator(
    w: u32,
    h: u32,
    cols: u32,
    rows: u32,
    offset_row: f32,
    gap_x: f32,
    gap_y: f32,
    bevel: f32,
    luminance_random: f32,
    slope_random: f32,
    seed: u32,
) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let cx = cols.max(1) as f32;
    let cy = rows.max(1) as f32;
    let gx = gap_x.clamp(0.0, 0.48);
    let gy = gap_y.clamp(0.0, 0.48);
    let bev = bevel.clamp(1e-4, 0.48);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let fy = ((y as f32 + 0.5) * inv_h) * cy;
            let ri = (fy.floor() as i32).rem_euclid(rows.max(1) as i32);
            let ly = fy.fract();
            let row_shift = (ri as f32 * offset_row).rem_euclid(1.0);
            let row = y * wu;
            for x in 0..wu {
                let fx = (((x as f32 + 0.5) * inv_w) * cx + row_shift).rem_euclid(cx);
                let ci = (fx.floor() as i32).rem_euclid(cols.max(1) as i32);
                let lx = fx.fract();

                let dx = lx.min(1.0 - lx) - gx * 0.5;
                let dy = ly.min(1.0 - ly) - gy * 0.5;
                let val = if dx <= 0.0 || dy <= 0.0 {
                    0.0
                } else {
                    let bx = (dx / bev).clamp(0.0, 1.0);
                    let by = (dy / bev).clamp(0.0, 1.0);
                    let shape = bx.min(by);
                    let lum = 1.0 - luminance_random.clamp(0.0, 0.9) * hash2_f32(ci, ri, seed);
                    let ang = hash2_f32(ci, ri, seed.wrapping_add(41)) * std::f32::consts::TAU;
                    let tilt = ((lx - 0.5) * ang.cos() + (ly - 0.5) * ang.sin()) * slope_random.clamp(0.0, 1.0);
                    (shape * (lum + tilt)).clamp(0.0, 1.0)
                };
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

pub fn eval_shape(w: u32, h: u32, kind: ShapeKind, scale: f32, sharpness: f32, tiling: u32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let tile = tiling.max(1) as f32;
    let sc = scale.max(0.05);
    let sharp = sharpness.clamp(0.01, 1.0);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let fv = (((y as f32 + 0.5) * inv_h) * tile).fract();
            let row = y * wu;
            for x in 0..wu {
                let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                let dx = (fu - 0.5) * 2.0 / sc;
                let dy = (fv - 0.5) * 2.0 / sc;
                let val = match kind {
                    ShapeKind::Disc => {
                        let d = (dx * dx + dy * dy).sqrt();
                        ((1.0 - d) / (1.0 - sharp).max(0.02)).clamp(0.0, 1.0)
                    }
                    ShapeKind::Square => {
                        let d = dx.abs().max(dy.abs());
                        ((1.0 - d) / (1.0 - sharp).max(0.02)).clamp(0.0, 1.0)
                    }
                    ShapeKind::Cone => (1.0 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0),
                    ShapeKind::Paraboloid => (1.0 - (dx * dx + dy * dy)).clamp(0.0, 1.0),
                    ShapeKind::Bell => (-2.5 * (dx * dx + dy * dy)).exp(),
                    ShapeKind::Stripes => if fu < 0.5 { 1.0 } else { 0.0 },
                    ShapeKind::Checker => if (fu < 0.5) ^ (fv < 0.5) { 1.0 } else { 0.0 },
                    ShapeKind::Hexagon => {
                        let ax = dx.abs();
                        let ay = dy.abs();
                        let d = (ax * 0.866_025_4 + ay * 0.5).max(ay);
                        ((1.0 - d) / (1.0 - sharp).max(0.02)).clamp(0.0, 1.0)
                    }
                };
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

pub fn eval_gradient(w: u32, h: u32, kind: GraphGradientKind, angle_rad: f32, repeat: f32) -> Tex2D {
    let mut out = Tex2D::new(w, h, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let (ca, sa) = (angle_rad.cos(), angle_rad.sin());
    let rep = repeat.max(0.01);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for x in 0..wu {
                let u = (x as f32 + 0.5) * inv_w;
                let val = match kind {
                    GraphGradientKind::Linear => (((u - 0.5) * ca + (v - 0.5) * sa + 0.5) * rep).rem_euclid(1.0),
                    GraphGradientKind::Radial => 1.0 - ((u - 0.5).hypot(v - 0.5) * 2.0 * rep).clamp(0.0, 1.0),
                    GraphGradientKind::Reflected => {
                        let t = (((u - 0.5) * ca + (v - 0.5) * sa + 0.5) * rep).rem_euclid(1.0);
                        1.0 - (t * 2.0 - 1.0).abs()
                    }
                };
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub fn eval_scratches(
    w: u32,
    h: u32,
    count: u32,
    length_min: f32,
    length_max: f32,
    width: f32,
    angle_rad: f32,
    angle_spread: f32,
    seed: u32,
) -> Tex2D {
    let mut out = Tex2D::new_gray(w, h, 0.0);
    let wu = w as i32;
    let hu = h as i32;
    let line_w = (width.max(0.0005) * w.max(h) as f32).max(0.75);
    let rad_i = (line_w * 2.0).ceil() as i32;

    for i in 0..count {
        let cx = hash2_f32(i as i32, 0, seed) * w as f32;
        let cy = hash2_f32(i as i32, 1, seed) * h as f32;
        let len = (length_min + (length_max - length_min) * hash2_f32(i as i32, 2, seed)).max(0.005) * w.max(h) as f32;
        let ang = angle_rad + (hash2_f32(i as i32, 3, seed) - 0.5) * 2.0 * angle_spread;
        let lum = 0.45 + 0.55 * hash2_f32(i as i32, 4, seed);
        let dx = ang.cos();
        let dy = ang.sin();
        let steps = (len * 1.5).ceil().max(2.0) as i32;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let taper = (1.0 - (t * 2.0 - 1.0).abs()).powf(0.4);
            let px = cx + (t - 0.5) * len * dx;
            let py = cy + (t - 0.5) * len * dy;
            let ix0 = px.floor() as i32;
            let iy0 = py.floor() as i32;
            for oy in -rad_i..=rad_i {
                for ox in -rad_i..=rad_i {
                    let gx = ix0 + ox;
                    let gy = iy0 + oy;
                    let d = ((gx as f32 + 0.5 - px).hypot(gy as f32 + 0.5 - py)) / line_w;
                    if d < 1.0 {
                        let v = (1.0 - d) * taper * lum;
                        let wx = gx.rem_euclid(wu) as usize;
                        let wy = gy.rem_euclid(hu) as usize;
                        let cell = &mut out.data[wy * w as usize + wx];
                        if v > cell[0] {
                            *cell = [v, v, v, 1.0];
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn eval_splatter(w: u32, h: u32, count: u32, radius_min: f32, radius_max: f32, luminance_var: f32, seed: u32) -> Tex2D {
    let mut out = Tex2D::new_gray(w, h, 0.0);
    let wu = w as i32;
    let hu = h as i32;
    let dim = w.max(h) as f32;
    for i in 0..count {
        let cx = hash2_f32(i as i32, 10, seed) * w as f32;
        let cy = hash2_f32(i as i32, 11, seed) * h as f32;
        let r = (radius_min + (radius_max - radius_min) * hash2_f32(i as i32, 12, seed)).max(0.002) * dim;
        let lum = 1.0 - luminance_var.clamp(0.0, 0.9) * hash2_f32(i as i32, 13, seed);
        let ri = r.ceil() as i32;
        let ix0 = cx.floor() as i32;
        let iy0 = cy.floor() as i32;
        for oy in -ri..=ri {
            for ox in -ri..=ri {
                let gx = ix0 + ox;
                let gy = iy0 + oy;
                let d = ((gx as f32 + 0.5 - cx).hypot(gy as f32 + 0.5 - cy)) / r;
                if d < 1.0 {
                    let v = ((1.0 - d * d) * lum).clamp(0.0, 1.0);
                    let wx = gx.rem_euclid(wu) as usize;
                    let wy = gy.rem_euclid(hu) as usize;
                    let cell = &mut out.data[wy * w as usize + wx];
                    if v > cell[0] {
                        *cell = [v, v, v, 1.0];
                    }
                }
            }
        }
    }
    out
}

pub fn eval_blend(base: &Tex2D, top: &Tex2D, mask: Option<&Tex2D>, mode: LayerBlendMode, opacity: f32) -> Tex2D {
    let mut out = Tex2D::new(base.width, base.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let n = base.data.len();
    parallel_for(n, 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let m = mask.map(|mk| mk.data[i][0].clamp(0.0, 1.0)).unwrap_or(1.0);
            *dst.add(i) = blend_layer_rgba(base.data[i], top.data[i], opacity * m, mode);
        }
    });
    out
}

pub fn eval_levels(src: &Tex2D, in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let inv_span = 1.0 / (in_high - in_low).max(1e-5);
    let gamma = 1.0 / in_mid.clamp(0.05, 10.0);
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let mut r = c;
            for k in 0..3 {
                let n = ((c[k] - in_low) * inv_span).clamp(0.0, 1.0).powf(gamma);
                r[k] = (out_low + (out_high - out_low) * n).clamp(0.0, 1.0);
            }
            *dst.add(i) = r;
        }
    });
    out
}

/// Iconic Substance Designer **Histogram Scan** (`position` = threshold center, `contrast` = crispness in `[0, 1]`).
pub fn eval_histogram_scan(src: &Tex2D, position: f32, contrast: f32) -> Tex2D {
    let pos = position.clamp(0.0, 1.0);
    let con = contrast.clamp(0.0, 0.999);
    let half = (1.0 - con) * 0.5;
    let lo = (1.0 - pos) - half;
    let hi = (1.0 - pos) + half;
    eval_levels(src, lo, 1.0, hi.max(lo + 1e-4), 0.0, 1.0)
}

pub fn eval_histogram_range(src: &Tex2D, range: f32, position: f32) -> Tex2D {
    let r = range.clamp(0.0, 1.0);
    let p = position.clamp(0.0, 1.0);
    let lo = (p - r * 0.5).clamp(0.0, 1.0);
    let hi = (p + r * 0.5).clamp(0.0, 1.0);
    eval_levels(src, 0.0, 1.0, 1.0, lo, hi)
}

pub fn eval_gradient_map(src: &Tex2D, stops: &[(f32, [f32; 4])]) -> Tex2D {
    if stops.is_empty() {
        return src.clone();
    }
    let mut sorted = stops.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let t = lum([src.data[i][0], src.data[i][1], src.data[i][2]]).clamp(0.0, 1.0);
            let col = if t <= sorted[0].0 {
                sorted[0].1
            } else if t >= sorted[sorted.len() - 1].0 {
                sorted[sorted.len() - 1].1
            } else {
                let mut res = sorted[0].1;
                for w in sorted.windows(2) {
                    if t >= w[0].0 && t <= w[1].0 {
                        let u = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
                        res = [
                            w[0].1[0] + (w[1].1[0] - w[0].1[0]) * u,
                            w[0].1[1] + (w[1].1[1] - w[0].1[1]) * u,
                            w[0].1[2] + (w[1].1[2] - w[0].1[2]) * u,
                            w[0].1[3] + (w[1].1[3] - w[0].1[3]) * u,
                        ];
                        break;
                    }
                }
                res
            };
            *dst.add(i) = col;
        }
    });
    out
}

pub fn eval_hsl(src: &Tex2D, hue_shift: f32, saturation: f32, lightness: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let mut hsl = rgb_to_hsl([c[0], c[1], c[2]]);
            hsl[0] = (hsl[0] + hue_shift).rem_euclid(1.0);
            hsl[1] = (hsl[1] * saturation).clamp(0.0, 1.0);
            hsl[2] = (hsl[2] + lightness).clamp(0.0, 1.0);
            let rgb = hsl_to_rgb(hsl);
            *dst.add(i) = [rgb[0], rgb[1], rgb[2], c[3]];
        }
    });
    out
}

/// Fast 2-pass separable tileable Gaussian blur!
pub fn eval_gaussian_blur(src: &Tex2D, radius: f32) -> Tex2D {
    let r = (radius.ceil() as i32).clamp(0, 64);
    if r == 0 {
        return src.clone();
    }
    let sigma = (radius * 0.5).max(0.5);
    let mut kernel = Vec::with_capacity((2 * r + 1) as usize);
    let mut ksum = 0.0f32;
    for i in -r..=r {
        let w = (-((i * i) as f32) / (2.0 * sigma * sigma)).exp();
        kernel.push(w);
        ksum += w;
    }
    for w in &mut kernel {
        *w /= ksum;
    }

    let w = src.width as usize;
    let h = src.height as usize;
    let mut tmp = Tex2D::new(src.width, src.height, [0.0; 4]);
    let tmp_p = tmp.data.as_mut_ptr() as usize;
    let k_ref = &kernel;

    // Horizontal pass
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = tmp_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * w;
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for oi in -r..=r {
                    let kw = k_ref[(oi + r) as usize];
                    let sx = (x as i32 + oi).rem_euclid(w as i32) as usize;
                    let c = src.data[row + sx];
                    for ch in 0..4 { acc[ch] += c[ch] * kw; }
                }
                *dst.add(row + x) = acc;
            }
        }
    });

    // Vertical pass
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let tmp_ref = &tmp;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * w;
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for oi in -r..=r {
                    let kw = k_ref[(oi + r) as usize];
                    let sy = (y as i32 + oi).rem_euclid(h as i32) as usize;
                    let c = tmp_ref.data[sy * w + x];
                    for ch in 0..4 { acc[ch] += c[ch] * kw; }
                }
                *dst.add(row + x) = acc;
            }
        }
    });
    out
}

pub fn eval_directional_blur(src: &Tex2D, length: f32, angle_rad: f32) -> Tex2D {
    let steps = (length.ceil() as i32).clamp(1, 32);
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let dx = angle_rad.cos() / src.width as f32;
    let dy = angle_rad.sin() / src.height as f32;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let norm = 1.0 / (2 * steps + 1) as f32;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * w;
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let mut acc = [0.0f32; 4];
                for s in -steps..=steps {
                    let c = src.sample_wrap(u + dx * s as f32, v + dy * s as f32);
                    for ch in 0..4 { acc[ch] += c[ch]; }
                }
                *dst.add(row + x) = [acc[0] * norm, acc[1] * norm, acc[2] * norm, acc[3] * norm];
            }
        }
    });
    out
}

/// Iconic Substance Designer **Slope Blur** (`Blur` / `Min` / `Max` iterative advection along slope gradient!).
pub fn eval_slope_blur(src: &Tex2D, slope: &Tex2D, intensity: f32, samples: u32, mode: SlopeBlurMode) -> Tex2D {
    let n_samp = samples.clamp(1, 32);
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let step_scale = (intensity * 0.04) / n_samp as f32;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let v0 = (y as f32 + 0.5) * inv_h;
            let row = y * w;
            for x in 0..w {
                let u0 = (x as f32 + 0.5) * inv_w;
                let mut cu = u0;
                let mut cv = v0;
                let base = src.data[row + x];
                let mut acc = base;
                for _ in 0..n_samp {
                    let gx = slope.sample_gray_wrap(cu + inv_w, cv) - slope.sample_gray_wrap(cu - inv_w, cv);
                    let gy = slope.sample_gray_wrap(cu, cv + inv_h) - slope.sample_gray_wrap(cu, cv - inv_h);
                    cu += gx * step_scale;
                    cv += gy * step_scale;
                    let s = src.sample_wrap(cu, cv);
                    match mode {
                        SlopeBlurMode::Blur => for ch in 0..4 { acc[ch] += s[ch]; },
                        SlopeBlurMode::Min => for ch in 0..3 { acc[ch] = acc[ch].min(s[ch]); },
                        SlopeBlurMode::Max => for ch in 0..3 { acc[ch] = acc[ch].max(s[ch]); },
                    }
                }
                if mode == SlopeBlurMode::Blur {
                    let inv = 1.0 / (n_samp + 1) as f32;
                    for ch in 0..4 { acc[ch] *= inv; }
                }
                *dst.add(row + x) = acc;
            }
        }
    });
    out
}

pub fn eval_warp(src: &Tex2D, gradient: &Tex2D, intensity: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let str = intensity * 0.25;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * w;
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let gx = gradient.sample_gray_wrap(u + inv_w, v) - gradient.sample_gray_wrap(u - inv_w, v);
                let gy = gradient.sample_gray_wrap(u, v + inv_h) - gradient.sample_gray_wrap(u, v - inv_h);
                *dst.add(row + x) = src.sample_wrap(u + gx * str, v + gy * str);
            }
        }
    });
    out
}

pub fn eval_directional_warp(src: &Tex2D, intensity_map: &Tex2D, intensity: f32, angle_rad: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let dx = angle_rad.cos() * intensity * 0.1;
    let dy = angle_rad.sin() * intensity * 0.1;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * w;
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let k = intensity_map.data[row + x][0] - 0.5;
                *dst.add(row + x) = src.sample_wrap(u + dx * k, v + dy * k);
            }
        }
    });
    out
}

pub fn eval_transform_2d(src: &Tex2D, scale: [f32; 2], rotate_rad: f32, offset: [f32; 2]) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let (ca, sa) = ((-rotate_rad).cos(), (-rotate_rad).sin());
    let sx = if scale[0].abs() > 1e-4 { scale[0] } else { 1.0 };
    let sy = if scale[1].abs() > 1e-4 { scale[1] } else { 1.0 };
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h - 0.5 - offset[1];
            let row = y * w;
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w - 0.5 - offset[0];
                let ru = (u * ca - v * sa) * sx + 0.5;
                let rv = (u * sa + v * ca) * sy + 0.5;
                *dst.add(row + x) = src.sample_wrap(ru, rv);
            }
        }
    });
    out
}

/// 2D Chamfer Distance-Field Bevel + optional smoothing!
pub fn eval_bevel(src: &Tex2D, distance: f32, smooth: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    let max_d = (distance.abs() * src.width.max(src.height) as f32).clamp(1.0, 64.0);
    let mut dist = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        dist[i] = if src.data[i][0] >= 0.5 { max_d } else { 0.0 };
    }
    // 2-pass Chamfer 3-4 distance transform
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut d = dist[idx];
            if x > 0 { d = d.min(dist[idx - 1] + 1.0); }
            if y > 0 { d = d.min(dist[idx - w] + 1.0); }
            if x > 0 && y > 0 { d = d.min(dist[idx - w - 1] + 1.4142); }
            if x + 1 < w && y > 0 { d = d.min(dist[idx - w + 1] + 1.4142); }
            dist[idx] = d;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            let mut d = dist[idx];
            if x + 1 < w { d = d.min(dist[idx + 1] + 1.0); }
            if y + 1 < h { d = d.min(dist[idx + w] + 1.0); }
            if x + 1 < w && y + 1 < h { d = d.min(dist[idx + w + 1] + 1.4142); }
            if x > 0 && y + 1 < h { d = d.min(dist[idx + w - 1] + 1.4142); }
            dist[idx] = d;
        }
    }
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let inv = 1.0 / max_d;
    for i in 0..(w * h) {
        let v = (dist[i] * inv).clamp(0.0, 1.0);
        out.data[i] = [v, v, v, 1.0];
    }
    if smooth > 0.01 {
        eval_gaussian_blur(&out, smooth * 4.0)
    } else {
        out
    }
}

/// Scharr 3x3 Height-to-Normal synthesis (OpenGL +Y tangent space in `[0, 1]^3`).
pub fn eval_height_to_normal(src: &Tex2D, strength: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.5, 0.5, 1.0, 1.0]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let st = strength * 0.25;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * w;
            for x in 0..w {
                let ix = x as i32;
                let iy = y as i32;
                let tl = src.get_wrap(ix - 1, iy - 1)[0];
                let t = src.get_wrap(ix, iy - 1)[0];
                let tr = src.get_wrap(ix + 1, iy - 1)[0];
                let l = src.get_wrap(ix - 1, iy)[0];
                let r = src.get_wrap(ix + 1, iy)[0];
                let bl = src.get_wrap(ix - 1, iy + 1)[0];
                let b = src.get_wrap(ix, iy + 1)[0];
                let br = src.get_wrap(ix + 1, iy + 1)[0];
                let dx = (3.0 * tr + 10.0 * r + 3.0 * br) - (3.0 * tl + 10.0 * l + 3.0 * bl);
                let dy = (3.0 * bl + 10.0 * b + 3.0 * br) - (3.0 * tl + 10.0 * t + 3.0 * tr);
                let nx = -dx * st;
                let ny = -dy * st;
                let nz = 1.0f32;
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                *dst.add(row + x) = [nx / len * 0.5 + 0.5, ny / len * 0.5 + 0.5, nz / len * 0.5 + 0.5, 1.0];
            }
        }
    });
    out
}

/// Derives crisp `[0, 1]` Curvature (`0.5 = flat`, `>0.5 = convex`, `<0.5 = concave`) from a tangent normal map.
pub fn eval_curvature_from_normal(src: &Tex2D, intensity: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.5, 0.5, 0.5, 1.0]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * w;
            for x in 0..w {
                let ix = x as i32;
                let iy = y as i32;
                let dx = (src.get_wrap(ix + 1, iy)[0] - src.get_wrap(ix - 1, iy)[0]) * 2.0;
                let dy = (src.get_wrap(ix, iy + 1)[1] - src.get_wrap(ix, iy - 1)[1]) * 2.0;
                let c = (0.5 + (dx + dy) * 0.25 * intensity).clamp(0.0, 1.0);
                *dst.add(row + x) = [c, c, c, 1.0];
            }
        }
    });
    out
}

/// 8-direction Horizon-Based Ambient Occlusion (HBAO) synthesized from a 2D heightmap!
pub fn eval_ao_from_height(src: &Tex2D, radius: f32, intensity: f32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [1.0; 4]);
    let out_p = out.data.as_mut_ptr() as usize;
    let w = src.width as usize;
    let h = src.height as usize;
    let steps = (radius.ceil() as i32).clamp(2, 16);
    const DIRS: [[f32; 2]; 8] = [
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7071, 0.7071], [-0.7071, 0.7071], [0.7071, -0.7071], [-0.7071, -0.7071],
    ];
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * w;
            for x in 0..w {
                let h0 = src.data[row + x][0];
                let mut occ = 0.0f32;
                for d in &DIRS {
                    let mut max_slope = 0.0f32;
                    for s in 1..=steps {
                        let sx = (x as f32 + d[0] * s as f32).round() as i32;
                        let sy = (y as f32 + d[1] * s as f32).round() as i32;
                        let hs = src.get_wrap(sx, sy)[0];
                        let slope = (hs - h0) / (s as f32 * 0.15);
                        if slope > max_slope { max_slope = slope; }
                    }
                    occ += (max_slope / (1.0 + max_slope * max_slope).sqrt()).clamp(0.0, 1.0);
                }
                let ao = (1.0 - (occ / 8.0) * intensity).clamp(0.0, 1.0);
                *dst.add(row + x) = [ao, ao, ao, 1.0];
            }
        }
    });
    out
}

pub fn eval_invert(src: &Tex2D) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            *dst.add(i) = [1.0 - c[0], 1.0 - c[1], 1.0 - c[2], c[3]];
        }
    });
    out
}

pub fn eval_sharpen(src: &Tex2D, intensity: f32) -> Tex2D {
    let blurred = eval_gaussian_blur(src, 1.5);
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let b = blurred.data[i];
            *dst.add(i) = [
                (c[0] + (c[0] - b[0]) * intensity).clamp(0.0, 1.0),
                (c[1] + (c[1] - b[1]) * intensity).clamp(0.0, 1.0),
                (c[2] + (c[2] - b[2]) * intensity).clamp(0.0, 1.0),
                c[3],
            ];
        }
    });
    out
}

pub fn eval_quantize(src: &Tex2D, steps: u32) -> Tex2D {
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    let st = steps.max(2) as f32 - 1.0;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            *dst.add(i) = [
                ((c[0] * st).round() / st).clamp(0.0, 1.0),
                ((c[1] * st).round() / st).clamp(0.0, 1.0),
                ((c[2] * st).round() / st).clamp(0.0, 1.0),
                c[3],
            ];
        }
    });
    out
}

pub fn eval_math_op(a: &Tex2D, b: Option<&Tex2D>, op: GraphMathOp, scalar: f32) -> Tex2D {
    let mut out = Tex2D::new(a.width, a.height, [0.0; 4]);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(a.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let ca = a.data[i];
            let cb = b.map(|tb| tb.data[i]).unwrap_or([scalar, scalar, scalar, 1.0]);
            let mut r = ca;
            for k in 0..3 {
                r[k] = match op {
                    GraphMathOp::Add => ca[k] + cb[k],
                    GraphMathOp::Subtract => ca[k] - cb[k],
                    GraphMathOp::Multiply => ca[k] * cb[k],
                    GraphMathOp::Divide => ca[k] / cb[k].max(1e-5),
                    GraphMathOp::Power => ca[k].max(0.0).powf(cb[k].max(1e-4)),
                    GraphMathOp::Min => ca[k].min(cb[k]),
                    GraphMathOp::Max => ca[k].max(cb[k]),
                    GraphMathOp::Clamp01 => ca[k].clamp(0.0, 1.0),
                };
            }
            *dst.add(i) = r;
        }
    });
    out
}

pub fn eval_channel_split(src: &Tex2D, channel: u8) -> Tex2D {
    let ch = (channel as usize).min(3);
    let mut out = Tex2D::new(src.width, src.height, [0.0; 4]);
    for (dst, c) in out.data.iter_mut().zip(src.data.iter()) {
        let v = c[ch];
        *dst = [v, v, v, 1.0];
    }
    out
}

pub fn eval_rgba_merge(r: &Tex2D, g: &Tex2D, b: &Tex2D, a: Option<&Tex2D>) -> Tex2D {
    let mut out = Tex2D::new(r.width, r.height, [0.0; 4]);
    for i in 0..out.data.len() {
        out.data[i] = [
            r.data[i][0],
            g.data[i][0],
            b.data[i][0],
            a.map(|ta| ta.data[i][0]).unwrap_or(1.0),
        ];
    }
    out
}
