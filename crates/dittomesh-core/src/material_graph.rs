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

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use std::sync::{Arc, OnceLock};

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
    /// Its alpha holds the distance that white and black stand for, in mesh units.
    Height = 8,
    /// The face groups of the mesh itself. `IdMap` has those of the high-poly mesh when it comes from one.
    FaceGroups = 9,
}

impl MeshMapKind {
    /// Colours that stand for numbers, so that a mix of two means nothing.
    pub(crate) fn holds_ids(self) -> bool {
        matches!(self, Self::IdMap | Self::FaceGroups)
    }

    /// What a baked map holds where there is no surface.
    pub(crate) fn nothing_baked(self) -> [f32; 4] {
        match self {
            Self::AmbientOcclusion | Self::Thickness => [1.0; 4],
            Self::Curvature => [0.5, 0.5, 0.5, 1.0],
            Self::WorldNormal | Self::TangentNormal | Self::BentNormal => [0.5, 0.5, 1.0, 1.0],
            Self::Position => [0.5, 0.5, 0.5, 0.0],
            Self::IdMap | Self::FaceGroups => [0.0, 0.0, 0.0, 1.0],
            Self::Height => [0.0; 4],
        }
    }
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

/// Target pixel storage / export bit depth for painting & PBR texture channels.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorDepth {
    /// 8-bit per channel sRGB (32 bpp) — standard display albedo.
    U8Srgb = 0,
    /// 8-bit per channel linear (32 bpp) — compact data masks.
    U8Linear = 1,
    /// 16-bit unsigned integer per channel (64 bpp, 65,536 levels) — high-precision height/displacement/Photoshop 16-bit.
    U16Unorm = 2,
    /// 16-bit IEEE 754 half-float per channel (64 bpp HDR) — GPU `RGBA16F` / OpenEXR half-float painting.
    #[default]
    F16Half = 3,
    /// 32-bit IEEE 754 float per channel (128 bpp HDR) — unclamped linear VFX / signed vector displacement.
    F32Float = 4,
}

impl ColorDepth {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::U8Srgb,
            1 => Self::U8Linear,
            2 => Self::U16Unorm,
            3 => Self::F16Half,
            _ => Self::F32Float,
        }
    }

    pub fn is_hdr(self) -> bool {
        matches!(self, Self::F16Half | Self::F32Float)
    }
}

/// Working / interchange color space for high-bit-depth painting & material authoring.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpace {
    /// Linear sRGB / Rec.709 primaries (standard PBR rendering space).
    #[default]
    LinearSrgb = 0,
    /// Non-linear IEC 61966-2-1 sRGB transfer curve.
    Srgb = 1,
    /// ACEScg (AP1 primaries, D60 whitepoint adapted to D65 via Bradford) wide-gamut linear VFX space.
    AcesCg = 2,
    /// Linear Rec.2020 wide-gamut HDR display space.
    LinearRec2020 = 3,
    /// No colour: one number, such as a mask.
    Data = 4,
}

impl ColorSpace {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Srgb,
            2 => Self::AcesCg,
            3 => Self::LinearRec2020,
            4 => Self::Data,
            _ => Self::LinearSrgb,
        }
    }
}

/// Exact IEC 61966-2-1 sRGB -> Linear EOTF (supports signed HDR via sign preservation).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let s = c.signum();
    let a = c.abs();
    let lin = if a <= 0.04045 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    s * lin
}

/// Exact IEC 61966-2-1 Linear -> sRGB OETF (supports signed HDR via sign preservation).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let s = c.signum();
    let a = c.abs();
    let enc = if a <= 0.003_130_8 {
        a * 12.92
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    };
    s * enc
}

pub(crate) const SRGB_LUT_STEPS: usize = 512;

pub(crate) fn linear_to_srgb_sqrt_lut() -> &'static [f32; SRGB_LUT_STEPS + 1] {
    static LUT: OnceLock<[f32; SRGB_LUT_STEPS + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let t = i as f32 / SRGB_LUT_STEPS as f32;
            1.055 * t.powf(5.0 / 6.0) - 0.055
        })
    })
}

#[inline(always)]
pub(crate) fn linear_to_srgb_with_lut(c: f32, lut: &[f32; SRGB_LUT_STEPS + 1]) -> f32 {
    if c <= 0.0 {
        return 0.0;
    }
    if c >= 1.0 {
        return 1.0;
    }
    if c <= 0.003_130_8 {
        return c * 12.92;
    }
    let x = c.sqrt() * SRGB_LUT_STEPS as f32;
    let i = (x as usize).min(SRGB_LUT_STEPS - 1);
    let f = x - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * f
}

/// Fast IEC 61966-2-1 Linear -> sRGB OETF for `[0, 1]` using a 2KB sqrt-domain LUT (max error < 3e-6).
#[inline]
pub fn linear_to_srgb_lut(c: f32) -> f32 {
    linear_to_srgb_with_lut(c, linear_to_srgb_sqrt_lut())
}

/// Exact IEEE 754-2008 binary32 (`f32`) -> binary16 (`u16` half-float) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        // Inf or NaN
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16).max(1)
        };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // Underflow -> signed zero
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round_bit = 0x0000_1000u32;
        let rounded = if (m & round_bit) != 0 && ((m & (round_bit - 1)) != 0 || ((m >> 13) & 1) != 0) {
            (m >> 13) + 1
        } else {
            m >> 13
        };
        return sign | (rounded as u16);
    }
    let round_bit = 0x0000_1000u32;
    let mut half_mant = mant >> 13;
    let mut half_exp = new_exp as u32;
    if (mant & round_bit) != 0 && ((mant & (round_bit - 1)) != 0 || (half_mant & 1) != 0) {
        half_mant += 1;
        if half_mant == 0x0400 {
            half_mant = 0;
            half_exp += 1;
            if half_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((half_exp as u16) << 10) | (half_mant as u16)
}

/// Exact IEEE 754-2008 binary16 (`u16` half-float) -> binary32 (`f32`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal -> normalize
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[inline]
fn mat3_mul(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Converts an RGB triplet between `LinearSrgb`, `Srgb`, `AcesCg` (AP1), and `LinearRec2020`.
#[inline]
pub fn convert_color_space(rgb: [f32; 3], from: ColorSpace, to: ColorSpace) -> [f32; 3] {
    if from == to {
        return rgb;
    }
    // Linear sRGB (D65) <-> ACEScg (AP1, Bradford D60->D65)
    const SRGB_TO_ACESCG: [[f32; 3]; 3] = [
        [0.613_097_4, 0.339_523_1, 0.047_379_5],
        [0.070_193_7, 0.916_353_9, 0.013_452_4],
        [0.020_615_6, 0.109_569_8, 0.869_814_6],
    ];
    const ACESCG_TO_SRGB: [[f32; 3]; 3] = [
        [1.704_858_7, -0.621_716_0, -0.083_142_7],
        [-0.130_076_8, 1.140_735_8, -0.010_659_0],
        [-0.023_964_0, -0.128_975_5, 1.152_939_5],
    ];
    // Linear sRGB (D65) <-> Linear Rec.2020 (D65)
    const SRGB_TO_REC2020: [[f32; 3]; 3] = [
        [0.627_403_9, 0.329_283_0, 0.043_313_1],
        [0.069_097_3, 0.919_540_4, 0.011_362_3],
        [0.016_391_4, 0.088_013_3, 0.895_595_3],
    ];
    const REC2020_TO_SRGB: [[f32; 3]; 3] = [
        [1.660_491_0, -0.587_641_1, -0.072_849_9],
        [-0.124_550_5, 1.132_899_9, -0.008_349_4],
        [-0.018_150_8, -0.100_578_9, 1.118_729_7],
    ];

    let lin_srgb = match from {
        ColorSpace::LinearSrgb | ColorSpace::Data => rgb,
        ColorSpace::Srgb => [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2])],
        ColorSpace::AcesCg => mat3_mul(ACESCG_TO_SRGB, rgb),
        ColorSpace::LinearRec2020 => mat3_mul(REC2020_TO_SRGB, rgb),
    };
    match to {
        ColorSpace::LinearSrgb | ColorSpace::Data => lin_srgb,
        ColorSpace::Srgb => [linear_to_srgb(lin_srgb[0]), linear_to_srgb(lin_srgb[1]), linear_to_srgb(lin_srgb[2])],
        ColorSpace::AcesCg => mat3_mul(SRGB_TO_ACESCG, lin_srgb),
        ColorSpace::LinearRec2020 => mat3_mul(SRGB_TO_REC2020, lin_srgb),
    }
}

/// Linear RGBA 32-bit floating-point 2D texture tile (full 128-bpp HDR working precision;
/// exports losslessly to 8-bit dithered sRGB/linear, 16-bit UNORM, 16-bit IEEE half-float, or 32-bit float!).
#[derive(Debug, Clone)]
pub struct Texture<const N: usize> {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; N]>,
}

pub type Tex2D = Texture<4>;

/// Cached 8-bit linear lookup table (`0..=255 -> i / 255.0`).
pub(crate) fn u8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|b| b as f32 * (1.0 / 255.0)))
}

/// Cached 8-bit sRGB-to-linear lookup table.
pub(crate) fn srgb8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|b| srgb_to_linear(b as f32 * (1.0 / 255.0))))
}

/// Cached 16-bit sRGB-to-linear lookup table (`65,536` entries, initialized once).
pub(crate) fn srgb16_to_linear_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        const INV_65535: f32 = 1.0 / 65535.0;
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = srgb_to_linear(i as f32 * INV_65535);
        }
        table.try_into().unwrap()
    })
}

impl Tex2D {
    /// The first number of each texel, which is all that a mask uses.
    pub(crate) fn first_channel(&self) -> Texture<1> {
        Texture { width: self.width, height: self.height, data: self.data.iter().map(|&[v, ..]| [v]).collect() }
    }
}

impl<const N: usize> Texture<N> {
    pub fn new(width: u32, height: u32, fill: [f32; N]) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            data: vec![fill; (w as usize) * (h as usize)],
        }
    }

    /// Allocates pixel storage without single-threaded zero-fill; caller must write every element before any read.
    pub(crate) unsafe fn new_uninit(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let len = (w as usize) * (h as usize);
        let mut data = Vec::with_capacity(len);
        unsafe { data.set_len(len) };
        Self { width: w, height: h, data }
    }

    pub fn empty(width: u32, height: u32) -> Self {
        Self {
            width: width.max(1),
            height: height.max(1),
            data: Vec::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn ensure_allocated(&mut self, fill: [f32; N]) {
        let needed = (self.width as usize) * (self.height as usize);
        if self.data.len() != needed {
            self.data.clear();
            self.data.resize(needed, fill);
        }
    }

    #[inline]
    pub fn get_wrap(&self, x: i32, y: i32) -> [f32; N] {
        let w = self.width as usize;
        let h = self.height as usize;
        let wx = if w.is_power_of_two() {
            (x as usize) & (w - 1)
        } else {
            x.rem_euclid(w as i32) as usize
        };
        let wy = if h.is_power_of_two() {
            (y as usize) & (h - 1)
        } else {
            y.rem_euclid(h as i32) as usize
        };
        self.data[wy * w + wx]
    }

    #[inline]
    pub fn sample_wrap(&self, u: f32, v: f32) -> [f32; N] {
        let w = self.width as usize;
        let h = self.height as usize;
        let fu = (u - u.floor()) * w as f32 - 0.5;
        let fv = (v - v.floor()) * h as f32 - 0.5;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let (wx0, wx1) = if w.is_power_of_two() {
            let mask = w - 1;
            ((x0 as usize) & mask, ((x0 + 1) as usize) & mask)
        } else {
            let wi = w as i32;
            (x0.rem_euclid(wi) as usize, (x0 + 1).rem_euclid(wi) as usize)
        };
        let (wy0, wy1) = if h.is_power_of_two() {
            let mask = h - 1;
            ((y0 as usize) & mask, ((y0 + 1) as usize) & mask)
        } else {
            let hi = h as i32;
            (y0.rem_euclid(hi) as usize, (y0 + 1).rem_euclid(hi) as usize)
        };
        let r0 = wy0 * w;
        let r1 = wy1 * w;
        let c00 = self.data[r0 + wx0];
        let c10 = self.data[r0 + wx1];
        let c01 = self.data[r1 + wx0];
        let c11 = self.data[r1 + wx1];
        let mut out = [0.0f32; N];
        for k in 0..N {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    /// Branchless wrap bilinear sample for power-of-two dimensions (`w.is_power_of_two() && h.is_power_of_two()`).
    #[inline(always)]
    pub(crate) fn sample_wrap_pow2(&self, u: f32, v: f32, w_shift: u32, w_mask: usize, h_mask: usize) -> [f32; N] {
        let fu = (u - u.floor()) * self.width as f32 - 0.5;
        let fv = (v - v.floor()) * self.height as f32 - 0.5;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let wx0 = (x0 as usize) & w_mask;
        let wx1 = ((x0 + 1) as usize) & w_mask;
        let r0 = ((y0 as usize) & h_mask) << w_shift;
        let r1 = (((y0 + 1) as usize) & h_mask) << w_shift;
        let c00 = self.data[r0 | wx0];
        let c10 = self.data[r0 | wx1];
        let c01 = self.data[r1 | wx0];
        let c11 = self.data[r1 | wx1];
        let mut out = [0.0f32; N];
        for k in 0..N {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    #[inline]
    pub fn sample_clamp(&self, u: f32, v: f32) -> [f32; N] {
        let w = self.width as i32;
        let h = self.height as i32;
        let fu = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
        let fv = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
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
        let mut out = [0.0f32; N];
        for k in 0..N {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }

    /// Every texel as a color. One number gives a gray.
    pub fn to_tex2d(&self) -> Tex2D {
        let n = self.data.len();
        if n == 0 {
            return Tex2D::empty(self.width, self.height);
        }
        let mut data = Vec::with_capacity(n);
        unsafe { data.set_len(n) };
        let dst_p = data.as_mut_ptr() as usize;
        let src = &self.data;
        let run = |beg: usize, end: usize| unsafe {
            let dst = dst_p as *mut [f32; 4];
            if N == 1 {
                for i in beg..end {
                    let v = src[i][0];
                    *dst.add(i) = [v, v, v, 1.0];
                }
            } else if N == 3 {
                for i in beg..end {
                    let c = &src[i];
                    *dst.add(i) = [c[0], c[1], c[2], 1.0];
                }
            } else if N >= 4 {
                for i in beg..end {
                    let c = &src[i];
                    *dst.add(i) = [c[0], c[1], c[2], c[3]];
                }
            } else {
                for i in beg..end {
                    let texel = &src[i];
                    *dst.add(i) = std::array::from_fn(|k| if k == 3 { 1.0 } else { texel[k.min(N - 1)] });
                }
            }
        };
        if n >= 4096 {
            parallel_for(n, 4096, run);
        } else {
            run(0, n);
        }
        Tex2D { width: self.width, height: self.height, data }
    }
}

impl Tex2D {
    /// Rows in the opposite order. `Tex2D` keeps V = 0 in the first row, image files keep V = 1 there.
    pub fn flipped_v(&self) -> Self {
        let w = self.width.max(1) as usize;
        let rows = self.data.len() / w;
        let out_len = rows * w;
        if out_len == 0 {
            return Self { width: self.width, height: self.height, data: Vec::new() };
        }
        let mut data = Vec::with_capacity(out_len);
        // SAFETY: `[f32; 4]` is `Copy` and every row `0..rows` is fully copied below.
        unsafe { data.set_len(out_len) };
        let src = self.data.as_ptr() as usize;
        let dst = data.as_mut_ptr() as usize;
        let min_rows = (16_384 / w).max(1);
        parallel_for(rows, min_rows, |beg, end| unsafe {
            let sp = src as *const [f32; 4];
            let dp = dst as *mut [f32; 4];
            for y in beg..end {
                let sy = rows - 1 - y;
                std::ptr::copy_nonoverlapping(sp.add(sy * w), dp.add(y * w), w);
            }
        });
        Self { width: self.width, height: self.height, data }
    }

    /// Reverses rows in place without allocating a second texture buffer.
    pub fn flip_v_in_place(&mut self) {
        let w = self.width.max(1) as usize;
        let rows = self.data.len() / w;
        self.data.truncate(rows * w);
        let half = rows / 2;
        if half == 0 {
            return;
        }
        let ptr = self.data.as_mut_ptr() as usize;
        let min_rows = (8_192 / w).max(1);
        parallel_for(half, min_rows, |beg, end| unsafe {
            let p = ptr as *mut [f32; 4];
            for y in beg..end {
                let sy = rows - 1 - y;
                std::ptr::swap_nonoverlapping(p.add(y * w), p.add(sy * w), w);
            }
        });
    }

    /// Packs `kept` channels (`1`, `3`, or `4`) into 8-bit bytes directly, with optional vertical flip and dithering.
    pub(crate) fn pack_channels_8(&self, flip_v: bool, kept: usize, srgb: bool, dither: bool) -> Vec<u8> {
        debug_assert!(kept == 1 || kept == 3 || kept == 4);
        let w = self.width.max(1) as usize;
        let rows = self.data.len() / w;
        let n = rows * w;
        if n == 0 {
            return Vec::new();
        }
        let row_bytes = w * kept;
        let out_len = rows * row_bytes;
        let mut out = Vec::with_capacity(out_len);
        // SAFETY: `u8` is `Copy` and every output row `0..rows` writes all `row_bytes`.
        unsafe { out.set_len(out_len) };
        let out_p = out.as_mut_ptr() as usize;
        let data = &self.data[..n];
        let min_rows = (4096 / w).max(1);

        let all_even = if dither {
            let first = data[0];
            let mut even = [true; 3];
            for c in &data[1..] {
                if c[0] != first[0] { even[0] = false; }
                if kept > 1 {
                    if c[1] != first[1] { even[1] = false; }
                    if c[2] != first[2] { even[2] = false; }
                }
                if !even[0] && (kept == 1 || (!even[1] && !even[2])) {
                    break;
                }
            }
            Some(even)
        } else {
            None
        };

        let even = match all_even {
            None => None,
            Some(e) if e[0] && (kept == 1 || (e[1] && e[2])) => None,
            Some(e) => Some(e),
        };

        let lut = linear_to_srgb_sqrt_lut();
        let Some(even) = even else {
            parallel_for(rows, min_rows, |beg, end| unsafe {
                let dst = out_p as *mut u8;
                for y in beg..end {
                    let sy = if flip_v { rows - 1 - y } else { y };
                    let src_row = &data[sy * w..(sy + 1) * w];
                    let mut d = dst.add(y * row_bytes);
                    match (kept, srgb) {
                        (1, true) => {
                            for c in src_row {
                                *d = (linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                d = d.add(1);
                            }
                        }
                        (1, false) => {
                            for c in src_row {
                                *d = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                d = d.add(1);
                            }
                        }
                        (3, true) => {
                            for c in src_row {
                                *d = (linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                *d.add(1) = (linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                *d.add(2) = (linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                d = d.add(3);
                            }
                        }
                        (3, false) => {
                            for c in src_row {
                                *d = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *d.add(1) = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *d.add(2) = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                d = d.add(3);
                            }
                        }
                        (_, true) => {
                            for c in src_row {
                                *d = (linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                *d.add(1) = (linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                *d.add(2) = (linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                                *d.add(3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                d = d.add(4);
                            }
                        }
                        (_, false) => {
                            for c in src_row {
                                *d = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *d.add(1) = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *d.add(2) = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *d.add(3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                d = d.add(4);
                            }
                        }
                    }
                }
            });
            return out;
        };

        const EXACT: f32 = 0.02;
        #[inline(always)]
        fn enc_dith<const SRGB: bool>(v: f32, is_even: bool, dith: f32, lut: &[f32; SRGB_LUT_STEPS + 1]) -> u8 {
            let cl = v.clamp(0.0, 1.0);
            let g = if SRGB { linear_to_srgb_with_lut(cl, lut) } else { cl };
            let off = if is_even || (g * 255.0 - (g * 255.0).round()).abs() < EXACT { 0.0 } else { dith };
            ((g + off).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
        #[inline(always)]
        fn pixel_dith(x: usize, ym: u32) -> f32 {
            let h1 = hash_u32((x as u32).wrapping_mul(374_761_393) ^ ym);
            let h2 = hash_u32(h1 ^ 0x9E37_79B9);
            let u1 = (h1 & 0xFFFF) as f32 * (1.0 / 65536.0);
            let u2 = (h2 & 0xFFFF) as f32 * (1.0 / 65536.0);
            (u1 + u2 - 1.0) * (1.0 / 255.0)
        }
        parallel_for(rows, min_rows, |beg, end| unsafe {
            let dst = out_p as *mut u8;
            for y in beg..end {
                let sy = if flip_v { rows - 1 - y } else { y };
                let src_row = &data[sy * w..(sy + 1) * w];
                let mut d = dst.add(y * row_bytes);
                let ym = (y as u32).wrapping_mul(668_265_263);
                match (kept, srgb) {
                    (1, true) => {
                        for (x, c) in src_row.iter().enumerate() {
                            *d = enc_dith::<true>(c[0], even[0], pixel_dith(x, ym), lut);
                            d = d.add(1);
                        }
                    }
                    (1, false) => {
                        for (x, c) in src_row.iter().enumerate() {
                            *d = enc_dith::<false>(c[0], even[0], pixel_dith(x, ym), lut);
                            d = d.add(1);
                        }
                    }
                    (3, true) => {
                        for (x, c) in src_row.iter().enumerate() {
                            let dith = pixel_dith(x, ym);
                            *d = enc_dith::<true>(c[0], even[0], dith, lut);
                            *d.add(1) = enc_dith::<true>(c[1], even[1], dith, lut);
                            *d.add(2) = enc_dith::<true>(c[2], even[2], dith, lut);
                            d = d.add(3);
                        }
                    }
                    (3, false) => {
                        for (x, c) in src_row.iter().enumerate() {
                            let dith = pixel_dith(x, ym);
                            *d = enc_dith::<false>(c[0], even[0], dith, lut);
                            *d.add(1) = enc_dith::<false>(c[1], even[1], dith, lut);
                            *d.add(2) = enc_dith::<false>(c[2], even[2], dith, lut);
                            d = d.add(3);
                        }
                    }
                    (_, true) => {
                        for (x, c) in src_row.iter().enumerate() {
                            let dith = pixel_dith(x, ym);
                            *d = enc_dith::<true>(c[0], even[0], dith, lut);
                            *d.add(1) = enc_dith::<true>(c[1], even[1], dith, lut);
                            *d.add(2) = enc_dith::<true>(c[2], even[2], dith, lut);
                            *d.add(3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            d = d.add(4);
                        }
                    }
                    (_, false) => {
                        for (x, c) in src_row.iter().enumerate() {
                            let dith = pixel_dith(x, ym);
                            *d = enc_dith::<false>(c[0], even[0], dith, lut);
                            *d.add(1) = enc_dith::<false>(c[1], even[1], dith, lut);
                            *d.add(2) = enc_dith::<false>(c[2], even[2], dith, lut);
                            *d.add(3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            d = d.add(4);
                        }
                    }
                }
            }
        });
        out
    }

    /// Packs `kept` channels (`1`, `3`, or `4`) into 16-bit big-endian UNORM bytes directly, with optional vertical flip.
    pub(crate) fn pack_channels_16be(&self, flip_v: bool, kept: usize, srgb: bool) -> Vec<u8> {
        debug_assert!(kept == 1 || kept == 3 || kept == 4);
        let w = self.width.max(1) as usize;
        let rows = self.data.len() / w;
        let n = rows * w;
        if n == 0 {
            return Vec::new();
        }
        let bpp = kept * 2;
        let row_bytes = w * bpp;
        let out_len = rows * row_bytes;
        let mut out = Vec::with_capacity(out_len);
        // SAFETY: `u8` is `Copy` and every output row `0..rows` writes all `row_bytes`.
        unsafe { out.set_len(out_len) };
        let out_p = out.as_mut_ptr() as usize;
        let data = &self.data[..n];
        let min_rows = (4096 / w).max(1);
        let lut = linear_to_srgb_sqrt_lut();
        #[inline(always)]
        unsafe fn write_be16(d: *mut u8, v: f32) {
            let be = ((v * 65535.0 + 0.5) as u16).to_be_bytes();
            unsafe {
                *d = be[0];
                *d.add(1) = be[1];
            }
        }
        parallel_for(rows, min_rows, |beg, end| unsafe {
            let dst = out_p as *mut u8;
            for y in beg..end {
                let sy = if flip_v { rows - 1 - y } else { y };
                let src_row = &data[sy * w..(sy + 1) * w];
                let mut d = dst.add(y * row_bytes);
                match (kept, srgb) {
                    (1, true) => {
                        for c in src_row {
                            write_be16(d, linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut));
                            d = d.add(2);
                        }
                    }
                    (1, false) => {
                        for c in src_row {
                            write_be16(d, c[0].clamp(0.0, 1.0));
                            d = d.add(2);
                        }
                    }
                    (3, true) => {
                        for c in src_row {
                            write_be16(d, linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut));
                            write_be16(d.add(2), linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut));
                            write_be16(d.add(4), linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut));
                            d = d.add(6);
                        }
                    }
                    (3, false) => {
                        for c in src_row {
                            write_be16(d, c[0].clamp(0.0, 1.0));
                            write_be16(d.add(2), c[1].clamp(0.0, 1.0));
                            write_be16(d.add(4), c[2].clamp(0.0, 1.0));
                            d = d.add(6);
                        }
                    }
                    (_, true) => {
                        for c in src_row {
                            write_be16(d, linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut));
                            write_be16(d.add(2), linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut));
                            write_be16(d.add(4), linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut));
                            write_be16(d.add(6), c[3].clamp(0.0, 1.0));
                            d = d.add(8);
                        }
                    }
                    (_, false) => {
                        for c in src_row {
                            write_be16(d, c[0].clamp(0.0, 1.0));
                            write_be16(d.add(2), c[1].clamp(0.0, 1.0));
                            write_be16(d.add(4), c[2].clamp(0.0, 1.0));
                            write_be16(d.add(6), c[3].clamp(0.0, 1.0));
                            d = d.add(8);
                        }
                    }
                }
            }
        });
        out
    }

    pub fn new_gray(width: u32, height: u32, v: f32) -> Self {
        Self::new(width, height, [v, v, v, 1.0])
    }

    #[inline]
    pub fn sample_gray_wrap(&self, u: f32, v: f32) -> f32 {
        let w = self.width as usize;
        let h = self.height as usize;
        let fu = (u - u.floor()) * w as f32 - 0.5;
        let fv = (v - v.floor()) * h as f32 - 0.5;
        let x0 = fu.floor() as i32;
        let y0 = fv.floor() as i32;
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let (wx0, wx1) = if w.is_power_of_two() {
            let mask = w - 1;
            ((x0 as usize) & mask, ((x0 + 1) as usize) & mask)
        } else {
            let wi = w as i32;
            (x0.rem_euclid(wi) as usize, (x0 + 1).rem_euclid(wi) as usize)
        };
        let (wy0, wy1) = if h.is_power_of_two() {
            let mask = h - 1;
            ((y0 as usize) & mask, ((y0 + 1) as usize) & mask)
        } else {
            let hi = h as i32;
            (y0.rem_euclid(hi) as usize, (y0 + 1).rem_euclid(hi) as usize)
        };
        let r0 = wy0 * w;
        let r1 = wy1 * w;
        let c00 = self.data[r0 + wx0][0];
        let c10 = self.data[r0 + wx1][0];
        let c01 = self.data[r1 + wx0][0];
        let c11 = self.data[r1 + wx1][0];
        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    }

    /// Packs linear RGBA floats into RGBA8 bytes using exact IEC sRGB curve (optional triangular dithering to eliminate banding).
    /// Dithering leaves alone what has no banding: channels with one value, and numbers that 8 bits hold as they are.
    pub fn pack_rgba8_dithered(&self, srgb: bool, dither: bool) -> Vec<u8> {
        let n = self.data.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n * 4);
        unsafe { out.set_len(n * 4) };
        let out_p = out.as_mut_ptr() as usize;
        let data = &self.data;
        let even = if dither {
            // Only of the whole picture: equal texels side by side can be a step of a soft gradient.
            let first = data[0];
            let mut e = [true; 3];
            for c in &data[1..] {
                if c[0] != first[0] { e[0] = false; }
                if c[1] != first[1] { e[1] = false; }
                if c[2] != first[2] { e[2] = false; }
                if !e[0] && !e[1] && !e[2] {
                    break;
                }
            }
            if e[0] && e[1] && e[2] { None } else { Some(e) }
        } else {
            None
        };
        let lut = linear_to_srgb_sqrt_lut();
        let Some(even) = even else {
            if srgb {
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = out_p as *mut u8;
                    for i in beg..end {
                        let c = data[i];
                        let b = i * 4;
                        *dst.add(b) = (linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                        *dst.add(b + 1) = (linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                        *dst.add(b + 2) = (linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut) * 255.0 + 0.5) as u8;
                        *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                });
            } else {
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = out_p as *mut u8;
                    for i in beg..end {
                        let c = data[i];
                        let b = i * 4;
                        *dst.add(b) = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        *dst.add(b + 1) = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        *dst.add(b + 2) = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                });
            }
            return out;
        };
        let w = self.width.max(1) as usize;
        // What is off by less comes from calculating in linear light.
        const EXACT: f32 = 0.02;
        #[inline(always)]
        fn enc_rgba_dith<const SRGB: bool>(v: f32, is_even: bool, d: f32, lut: &[f32; SRGB_LUT_STEPS + 1]) -> u8 {
            let cl = v.clamp(0.0, 1.0);
            let g = if SRGB { linear_to_srgb_with_lut(cl, lut) } else { cl };
            let off = if is_even || (g * 255.0 - (g * 255.0).round()).abs() < EXACT { 0.0 } else { d };
            ((g + off).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
        let run_dith = |beg: usize, end: usize| unsafe {
            let dst = out_p as *mut u8;
            let mut x = beg % w;
            let mut y = beg / w;
            let mut ym = (y as u32).wrapping_mul(668_265_263);
            if srgb {
                for i in beg..end {
                    let c = data[i];
                    let h1 = hash_u32((x as u32).wrapping_mul(374_761_393) ^ ym);
                    let h2 = hash_u32(h1 ^ 0x9E37_79B9);
                    let u1 = (h1 & 0xFFFF) as f32 * (1.0 / 65536.0);
                    let u2 = (h2 & 0xFFFF) as f32 * (1.0 / 65536.0);
                    let d = (u1 + u2 - 1.0) * (1.0 / 255.0);
                    let b = i * 4;
                    *dst.add(b) = enc_rgba_dith::<true>(c[0], even[0], d, lut);
                    *dst.add(b + 1) = enc_rgba_dith::<true>(c[1], even[1], d, lut);
                    *dst.add(b + 2) = enc_rgba_dith::<true>(c[2], even[2], d, lut);
                    *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    x += 1;
                    if x == w {
                        x = 0;
                        y += 1;
                        ym = (y as u32).wrapping_mul(668_265_263);
                    }
                }
            } else {
                for i in beg..end {
                    let c = data[i];
                    let h1 = hash_u32((x as u32).wrapping_mul(374_761_393) ^ ym);
                    let h2 = hash_u32(h1 ^ 0x9E37_79B9);
                    let u1 = (h1 & 0xFFFF) as f32 * (1.0 / 65536.0);
                    let u2 = (h2 & 0xFFFF) as f32 * (1.0 / 65536.0);
                    let d = (u1 + u2 - 1.0) * (1.0 / 255.0);
                    let b = i * 4;
                    *dst.add(b) = enc_rgba_dith::<false>(c[0], even[0], d, lut);
                    *dst.add(b + 1) = enc_rgba_dith::<false>(c[1], even[1], d, lut);
                    *dst.add(b + 2) = enc_rgba_dith::<false>(c[2], even[2], d, lut);
                    *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    x += 1;
                    if x == w {
                        x = 0;
                        y += 1;
                        ym = (y as u32).wrapping_mul(668_265_263);
                    }
                }
            }
        };
        parallel_for(n, 4096, run_dith);
        out
    }

    /// Packs linear RGBA floats into RGBA8 bytes (`srgb = true` applies exact IEC sRGB OETF to RGB).
    pub fn pack_rgba8(&self, srgb: bool) -> Vec<u8> {
        self.pack_rgba8_dithered(srgb, false)
    }

    /// Packs RGBA floats into **16-bit unsigned integer (`u16`, 0..65535)** per channel (64 bpp, zero 8-bit banding!).
    pub fn pack_rgba16_unorm(&self, srgb: bool) -> Vec<u16> {
        let n = self.data.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n * 4);
        unsafe { out.set_len(n * 4) };
        let out_p = out.as_mut_ptr() as usize;
        let data = &self.data;
        if srgb {
            let lut = linear_to_srgb_sqrt_lut();
            parallel_for(n, 4096, |beg, end| unsafe {
                let dst = out_p as *mut u16;
                for i in beg..end {
                    let c = data[i];
                    let b = i * 4;
                    *dst.add(b) = (linear_to_srgb_with_lut(c[0].clamp(0.0, 1.0), lut) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 1) = (linear_to_srgb_with_lut(c[1].clamp(0.0, 1.0), lut) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 2) = (linear_to_srgb_with_lut(c[2].clamp(0.0, 1.0), lut) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                }
            });
        } else {
            parallel_for(n, 4096, |beg, end| unsafe {
                let dst = out_p as *mut u16;
                for i in beg..end {
                    let c = data[i];
                    let b = i * 4;
                    *dst.add(b) = (c[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 1) = (c[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 2) = (c[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    *dst.add(b + 3) = (c[3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                }
            });
        }
        out
    }

    /// Packs unclamped HDR RGBA floats into **16-bit IEEE 754 half-float (`u16` bits)** per channel (64 bpp HDR `RGBA16F`).
    pub fn pack_rgba16f(&self) -> Vec<u16> {
        let n = self.data.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n * 4);
        unsafe { out.set_len(n * 4) };
        let out_p = out.as_mut_ptr() as usize;
        let data = &self.data;
        parallel_for(n, 4096, |beg, end| unsafe {
            let dst = out_p as *mut u16;
            for i in beg..end {
                let c = data[i];
                let b = i * 4;
                *dst.add(b) = f32_to_f16(c[0]);
                *dst.add(b + 1) = f32_to_f16(c[1]);
                *dst.add(b + 2) = f32_to_f16(c[2]);
                *dst.add(b + 3) = f32_to_f16(c[3]);
            }
        });
        out
    }

    /// Zero-copy 32-bit float RGBA view (`width * height * 4` floats, 128 bpp HDR).
    #[inline]
    pub fn as_rgba32f(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<f32>(), self.data.len() * 4) }
    }

    /// Imports RGBA8 bytes into 32-bit linear float `Tex2D`.
    pub fn from_rgba8(width: u32, height: u32, rgba: &[u8], srgb: bool) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w as usize) * (h as usize);
        let count = n.min(rgba.len() / 4);
        let mut out = unsafe { Self::new_uninit(w, h) };
        let lut = if srgb { srgb8_to_linear_lut() } else { u8_to_linear_lut() };
        let lin = u8_to_linear_lut();
        let data_p = out.data.as_mut_ptr() as usize;
        parallel_for(count, 4096, |beg, end| unsafe {
            let dst = data_p as *mut [f32; 4];
            for i in beg..end {
                let b = i * 4;
                *dst.add(i) = [
                    lut[rgba[b] as usize],
                    lut[rgba[b + 1] as usize],
                    lut[rgba[b + 2] as usize],
                    lin[rgba[b + 3] as usize],
                ];
            }
        });
        if count < n {
            out.data[count..n].fill([0.0; 4]);
        }
        out
    }

    /// Imports 16-bit UNORM (`u16`) RGBA samples into 32-bit linear float `Tex2D`.
    pub fn from_rgba16_unorm(width: u32, height: u32, rgba: &[u16], srgb: bool) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w as usize) * (h as usize);
        let count = n.min(rgba.len() / 4);
        let mut out = unsafe { Self::new_uninit(w, h) };
        let data_p = out.data.as_mut_ptr() as usize;
        const INV_65535: f32 = 1.0 / 65535.0;
        if srgb {
            let lut = srgb16_to_linear_lut();
            parallel_for(count, 4096, |beg, end| unsafe {
                let dst = data_p as *mut [f32; 4];
                for i in beg..end {
                    let b = i * 4;
                    *dst.add(i) = [
                        lut[rgba[b] as usize],
                        lut[rgba[b + 1] as usize],
                        lut[rgba[b + 2] as usize],
                        rgba[b + 3] as f32 * INV_65535,
                    ];
                }
            });
        } else {
            parallel_for(count, 4096, |beg, end| unsafe {
                let dst = data_p as *mut [f32; 4];
                for i in beg..end {
                    let b = i * 4;
                    *dst.add(i) = [
                        rgba[b] as f32 * INV_65535,
                        rgba[b + 1] as f32 * INV_65535,
                        rgba[b + 2] as f32 * INV_65535,
                        rgba[b + 3] as f32 * INV_65535,
                    ];
                }
            });
        }
        if count < n {
            out.data[count..n].fill([0.0; 4]);
        }
        out
    }

    /// Imports 16-bit IEEE half-float (`u16` bits) HDR RGBA samples into 32-bit float `Tex2D`.
    pub fn from_rgba16f(width: u32, height: u32, rgba: &[u16]) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w as usize) * (h as usize);
        let count = n.min(rgba.len() / 4);
        let mut out = unsafe { Self::new_uninit(w, h) };
        let data_p = out.data.as_mut_ptr() as usize;
        parallel_for(count, 4096, |beg, end| unsafe {
            let dst = data_p as *mut [f32; 4];
            for i in beg..end {
                let b = i * 4;
                *dst.add(i) = [
                    f16_to_f32(rgba[b]),
                    f16_to_f32(rgba[b + 1]),
                    f16_to_f32(rgba[b + 2]),
                    f16_to_f32(rgba[b + 3]),
                ];
            }
        });
        if count < n {
            out.data[count..n].fill([0.0; 4]);
        }
        out
    }

    /// Converts all RGB pixels in place between working color spaces (`LinearSrgb`, `Srgb`, `AcesCg`, `LinearRec2020`).
    pub fn convert_space_in_place(&mut self, from: ColorSpace, to: ColorSpace) {
        if from == to
            || (matches!(from, ColorSpace::LinearSrgb | ColorSpace::Data)
                && matches!(to, ColorSpace::LinearSrgb | ColorSpace::Data))
        {
            return;
        }
        fn apply<F: Fn([f32; 3]) -> [f32; 3] + Sync>(data: &mut [[f32; 4]], f: F) {
            let n = data.len();
            let data_p = data.as_mut_ptr() as usize;
            parallel_for(n, 4096, |beg, end| unsafe {
                let dst = data_p as *mut [f32; 4];
                for i in beg..end {
                    let c = &mut *dst.add(i);
                    let r = f([c[0], c[1], c[2]]);
                    c[0] = r[0];
                    c[1] = r[1];
                    c[2] = r[2];
                }
            });
        }
        match (from, to) {
            (ColorSpace::Srgb, ColorSpace::LinearSrgb | ColorSpace::Data) => {
                apply(&mut self.data, |rgb| [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2])]);
            }
            (ColorSpace::LinearSrgb | ColorSpace::Data, ColorSpace::Srgb) => {
                apply(&mut self.data, |rgb| [linear_to_srgb(rgb[0]), linear_to_srgb(rgb[1]), linear_to_srgb(rgb[2])]);
            }
            (ColorSpace::LinearSrgb | ColorSpace::Data, ColorSpace::AcesCg) => {
                apply(&mut self.data, |rgb| convert_color_space(rgb, ColorSpace::LinearSrgb, ColorSpace::AcesCg));
            }
            (ColorSpace::AcesCg, ColorSpace::LinearSrgb | ColorSpace::Data) => {
                apply(&mut self.data, |rgb| convert_color_space(rgb, ColorSpace::AcesCg, ColorSpace::LinearSrgb));
            }
            (ColorSpace::LinearSrgb | ColorSpace::Data, ColorSpace::LinearRec2020) => {
                apply(&mut self.data, |rgb| convert_color_space(rgb, ColorSpace::LinearSrgb, ColorSpace::LinearRec2020));
            }
            (ColorSpace::LinearRec2020, ColorSpace::LinearSrgb | ColorSpace::Data) => {
                apply(&mut self.data, |rgb| convert_color_space(rgb, ColorSpace::LinearRec2020, ColorSpace::LinearSrgb));
            }
            _ => apply(&mut self.data, |rgb| convert_color_space(rgb, from, to)),
        }
    }
}

/// Complete PBR texture set output from `MaterialGraph` or `MaterialLayerStack`,
/// including arbitrary user-defined **Custom Channels** (`Opacity`, `Subsurface`, `Coat`, `Sheen`, `User0..N`, etc.).
#[derive(Debug, Clone)]
pub struct PbrTextureSet {
    pub base_color: Tex2D,
    pub metallic: Tex2D,
    pub roughness: Tex2D,
    pub height: Tex2D,
    pub normal: Tex2D,
    pub ao: Tex2D,
    pub emissive: Tex2D,
    /// Arbitrary user-defined custom channels keyed by channel name.
    pub custom: BTreeMap<String, Tex2D>,
}

impl PbrTextureSet {
    pub const DEFAULT_NORMAL: [f32; 4] = [0.5, 0.5, 1.0, 1.0];
    pub const DEFAULT_AO: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
    pub const DEFAULT_EMISSIVE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    pub const DEFAULT_PAINT_EMISSIVE: [f32; 4] = [0.0, 0.0, 0.0, 0.0];

    pub fn new(width: u32, height: u32) -> Self {
        Self {
            base_color: Tex2D::new(width, height, [0.5, 0.5, 0.5, 1.0]),
            metallic: Tex2D::new_gray(width, height, 0.0),
            roughness: Tex2D::new_gray(width, height, 0.5),
            height: Tex2D::new_gray(width, height, 0.5),
            normal: Tex2D::new(width, height, Self::DEFAULT_NORMAL),
            ao: Tex2D::new(width, height, Self::DEFAULT_AO),
            emissive: Tex2D::new(width, height, Self::DEFAULT_EMISSIVE),
            custom: BTreeMap::new(),
        }
    }

    /// Allocates only the channels actively painted by default (`base_color`, `metallic`, `roughness`, `height`);
    /// leaves `normal`, `ao`, and `emissive` empty until imported or painted with `PbrChannelMask::EMISSIVE`.
    pub fn new_for_paint(width: u32, height: u32) -> Self {
        Self {
            base_color: Tex2D::new(width, height, [0.5, 0.5, 0.5, 1.0]),
            // metallic[3] carries per-pixel Opacity coverage alpha on Paint layers (0.0 until OPACITY is painted).
            metallic: Tex2D::new(width, height, [0.0, 0.0, 0.0, 0.0]),
            roughness: Tex2D::new_gray(width, height, 0.5),
            height: Tex2D::new_gray(width, height, 0.5),
            normal: Tex2D::empty(width, height),
            ao: Tex2D::empty(width, height),
            emissive: Tex2D::empty(width, height),
            custom: BTreeMap::new(),
        }
    }
}

/// What the layers of a stack look like together. Gray channels take one number per texel.
#[derive(Debug, Clone)]
pub struct Composite {
    pub base_color: Tex2D,
    pub metallic: Texture<1>,
    pub roughness: Texture<1>,
    pub height: Texture<1>,
    pub normal: Texture<3>,
    pub ao: Texture<1>,
    pub emissive: Texture<3>,
    pub custom: BTreeMap<String, Tex2D>,
}

impl Composite {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            base_color: Tex2D::new(width, height, [0.5, 0.5, 0.5, 1.0]),
            metallic: Texture::new(width, height, [0.0]),
            roughness: Texture::new(width, height, [0.5]),
            height: Texture::new(width, height, [0.5]),
            normal: Texture::new(width, height, [0.5, 0.5, 1.0]),
            ao: Texture::new(width, height, [1.0]),
            emissive: Texture::new(width, height, [0.0; 3]),
            custom: BTreeMap::new(),
        }
    }

    pub fn to_pbr(&self) -> PbrTextureSet {
        PbrTextureSet {
            base_color: self.base_color.clone(),
            metallic: self.metallic.to_tex2d(),
            roughness: self.roughness.to_tex2d(),
            height: self.height.to_tex2d(),
            normal: self.normal.to_tex2d(),
            ao: self.ao.to_tex2d(),
            emissive: self.emissive.to_tex2d(),
            custom: self.custom.clone(),
        }
    }

    /// Base color, metallic, roughness, height, normal, AO and emissive, counted from 0.
    pub fn channel(&self, code: u32) -> Option<Cow<'_, Tex2D>> {
        Some(match code {
            0 => Cow::Borrowed(&self.base_color),
            1 => Cow::Owned(self.metallic.to_tex2d()),
            2 => Cow::Owned(self.roughness.to_tex2d()),
            3 => Cow::Owned(self.height.to_tex2d()),
            4 => Cow::Owned(self.normal.to_tex2d()),
            5 => Cow::Owned(self.ao.to_tex2d()),
            6 => Cow::Owned(self.emissive.to_tex2d()),
            _ => return None,
        })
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

/// Shifts the hue and saturation of colors, like [`eval_hsl`], without branches so that it runs on several at once.
pub(crate) fn shift_hsl([r, g, b]: [&mut [f32]; 3], hue_shift: f32, saturation: f32, lightness: f32) {
    let wrap = |v: f32| v - v.floor();
    for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
        let (mx, mn) = (r.max(*g).max(*b), r.min(*g).min(*b));
        let (l, d) = (0.5 * (mx + mn), mx - mn);
        let gray = d < 1e-6;
        let span = if gray { 1.0 } else { d };
        let s = span / (if l > 0.5 { 2.0 - mx - mn } else { mx + mn }).max(1e-6);
        let from_red = (*g - *b) / span + if *g < *b { 6.0 } else { 0.0 };
        let from_green = (*b - *r) / span + 2.0;
        let from_blue = (*r - *g) / span + 4.0;
        let sector = if (mx - *g).abs() < 1e-6 { from_green } else { from_blue };
        let sector = if (mx - *r).abs() < 1e-6 { from_red } else { sector };
        let h = wrap(wrap(sector * (1.0 / 6.0)) + hue_shift);
        let s = if gray { 0.0 } else { (s.clamp(0.0, 1.0) * saturation).clamp(0.0, 1.0) };
        let l = (if gray { l } else { l.clamp(0.0, 1.0) } + lightness).clamp(0.0, 1.0);
        let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
        let p = 2.0 * l - q;
        let channel = |t: f32| {
            let t = wrap(t);
            p + (q - p) * (6.0 * t).min(4.0 - 6.0 * t).clamp(0.0, 1.0)
        };
        (*r, *g, *b) = (channel(h + 1.0 / 3.0), channel(h), channel(h - 1.0 / 3.0));
    }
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
    let scale = dot / t[2].max(1e-5);
    let r = [
        t[0] * scale - u[0],
        t[1] * scale - u[1],
        (t[2] * scale - u[2]).max(0.05),
    ];
    let inv_l = 0.5 / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-6);
    [
        r[0] * inv_l + 0.5,
        r[1] * inv_l + 0.5,
        r[2] * inv_l + 0.5,
        base[3],
    ]
}

/// Evaluates any of the 24 Photoshop / Substance blend modes between `base` and `top` with `opacity`.
/// When `hdr_unclamped = true`, preserves HDR values `> 1.0` and signed negative float values `< 0.0`!
#[inline]
pub fn blend_layer_rgba_ex(base: [f32; 4], top: [f32; 4], opacity: f32, mode: LayerBlendMode, hdr_unclamped: bool) -> [f32; 4] {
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
                    LayerBlendMode::Divide => {
                        let d = b / if s.abs() > 1e-4 { s } else { 1e-4 };
                        if hdr_unclamped { d } else { d.min(1.0) }
                    }
                    LayerBlendMode::Add => if hdr_unclamped { b + s } else { (b + s).min(1.0) },
                    LayerBlendMode::Subtract => if hdr_unclamped { b - s } else { (b - s).max(0.0) },
                    LayerBlendMode::Screen => 1.0 - (1.0 - b) * (1.0 - s),
                    LayerBlendMode::Overlay => if b < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) },
                    LayerBlendMode::SoftLight => (1.0 - 2.0 * s) * b * b + 2.0 * s * b,
                    LayerBlendMode::HardLight => if s < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) },
                    LayerBlendMode::LinearLight => {
                        let v = b + 2.0 * s - 1.0;
                        if hdr_unclamped { v } else { v.clamp(0.0, 1.0) }
                    }
                    LayerBlendMode::VividLight => if s < 0.5 {
                        (1.0 - (1.0 - b) / (2.0 * s).max(1e-4)).clamp(0.0, 1.0)
                    } else {
                        (b / (2.0 * (1.0 - s)).max(1e-4)).clamp(0.0, 1.0)
                    },
                    LayerBlendMode::PinLight => if s < 0.5 { b.min(2.0 * s) } else { b.max(2.0 * s - 1.0) },
                    LayerBlendMode::ColorDodge => {
                        let v = b / (1.0 - s).max(1e-4);
                        if hdr_unclamped { v } else { v.min(1.0) }
                    }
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

/// Evaluates any of the 24 Photoshop / Substance blend modes between `base` and `top` with `opacity` (LDR clamped).
#[inline]
pub fn blend_layer_rgba(base: [f32; 4], top: [f32; 4], opacity: f32, mode: LayerBlendMode) -> [f32; 4] {
    blend_layer_rgba_ex(base, top, opacity, mode, false)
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
    // As a signed number, which converts in one step.
    (h & 0x00FF_FFFF) as i32 as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn fade5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Seamless periodic 2D gradient Perlin noise in `[0, 1]` with integer tile period `period`.
#[inline]
pub fn perlin_2d_tileable(u: f32, v: f32, period: u32, seed: u32) -> f32 {
    let p = period.max(1) as i32;
    let x = (u - u.floor()) * p as f32;
    let y = (v - v.floor()) * p as f32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sx = fade5(fx);
    let sy = fade5(fy);
    let wx0 = if x0 >= p { 0 } else { x0 };
    let wx1 = if wx0 + 1 >= p { 0 } else { wx0 + 1 };
    let wy0 = if y0 >= p { 0 } else { y0 };
    let wy1 = if wy0 + 1 >= p { 0 } else { wy0 + 1 };

    let grad = |wx: i32, wy: i32, dx: f32, dy: f32| -> f32 {
        let (s, c) = (hash2_f32(wx, wy, seed) * std::f32::consts::TAU).sin_cos();
        dx * c + dy * s
    };
    let n00 = grad(wx0, wy0, fx, fy);
    let n10 = grad(wx1, wy0, fx - 1.0, fy);
    let n01 = grad(wx0, wy1, fx, fy - 1.0);
    let n11 = grad(wx1, wy1, fx - 1.0, fy - 1.0);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    ((nx0 + (nx1 - nx0) * sy) * 0.7071 + 0.5).clamp(0.0, 1.0)
}

/// Precomputed lattice gradient table `(cos, sin)` for periodic 2D Perlin noise when `period <= 256`.
struct PerlinGrid {
    p: usize,
    p_f: f32,
    grads: Vec<(f32, f32)>,
}

struct PerlinRow {
    p: usize,
    p_f: f32,
    /// Row-folded `(cx, ys)` pairs with `terms[p] = terms[0]` so `x1 = x0 + 1` needs no wrap.
    terms: Vec<[f32; 2]>,
}

impl PerlinRow {
    fn new(p: usize, p_f: f32) -> Self {
        Self { p, p_f, terms: vec![[0.0; 2]; p + 1] }
    }

    #[inline(always)]
    fn sample_u(&self, u: f32) -> f32 {
        let x = u * self.p_f;
        let x0 = (x as usize).min(self.p - 1);
        let fx = x - x0 as f32;
        let sx = fade5(fx);
        let [cx0, ys0] = self.terms[x0];
        let [cx1, ys1] = self.terms[x0 + 1];
        let n0 = fx * cx0 + ys0;
        let n1 = (fx - 1.0) * cx1 + ys1;
        ((n0 + (n1 - n0) * sx) * 0.7071 + 0.5).clamp(0.0, 1.0)
    }
}

impl PerlinGrid {
    const MAX_TABLE_PERIOD: u32 = 256;

    fn try_new(period: u32, seed: u32) -> Option<Self> {
        let p = period.max(1);
        if p > Self::MAX_TABLE_PERIOD {
            return None;
        }
        let pu = p as usize;
        let mut grads = Vec::with_capacity(pu * pu);
        for wy in 0..p as i32 {
            for wx in 0..p as i32 {
                let (s, c) = (hash2_f32(wx, wy, seed) * std::f32::consts::TAU).sin_cos();
                grads.push((c, s));
            }
        }
        Some(Self { p: pu, p_f: p as f32, grads })
    }

    fn alloc_row(&self) -> PerlinRow {
        PerlinRow::new(self.p, self.p_f)
    }

    #[inline(always)]
    fn fill_row(&self, v: f32, out: &mut PerlinRow) {
        let y = v * self.p_f;
        let y0 = (y as usize).min(self.p - 1);
        let fy = y - y0 as f32;
        let fy_m1 = fy - 1.0;
        let sy = fade5(fy);
        let inv_sy = 1.0 - sy;
        let y1 = if y0 + 1 >= self.p { 0 } else { y0 + 1 };
        let r0 = &self.grads[y0 * self.p..y0 * self.p + self.p];
        let r1 = &self.grads[y1 * self.p..y1 * self.p + self.p];
        let fy_inv_sy = fy * inv_sy;
        let fym1_sy = fy_m1 * sy;
        for wx in 0..self.p {
            let (c0, s0) = r0[wx];
            let (c1, s1) = r1[wx];
            out.terms[wx] = [c0 * inv_sy + c1 * sy, s0 * fy_inv_sy + s1 * fym1_sy];
        }
        out.terms[self.p] = out.terms[0];
    }
}

/// Seamless 3D value noise in several octaves, for smart masks and grunge, at `N` points given as one array per axis.
#[inline]
pub fn fbm_3d<const N: usize>([x, y, z]: &[[f32; N]; 3], scale: f32, octaves: u32, seed: u32) -> [f32; N] {
    let mut amp = 0.5f32;
    let mut freq = scale.max(1e-4);
    let mut sum = [0.0f32; N];
    let mut norm = 0.0f32;
    for oct in 0..octaves.clamp(1, 8) {
        let salt = seed.wrapping_add(oct.wrapping_mul(1013));
        for s in 0..N {
            sum[s] += value_noise_3d([x[s] * freq, y[s] * freq, z[s] * freq], salt) * amp;
        }
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum.map(|sum| (sum / norm.max(1e-6)).clamp(0.0, 1.0))
}

#[inline(always)]
fn value_noise_3d([px, py, pz]: [f32; 3], seed: u32) -> f32 {
    let (bx, by, bz) = (px.floor(), py.floor(), pz.floor());
    let (ix, iy, iz) = (bx as i32, by as i32, bz as i32);
    let (fx, fy, fz) = (fade5(px - bx), fade5(py - by), fade5(pz - bz));
    let corner = |x: i32, y: i32, z: i32| hash3_f32(ix.wrapping_add(x), iy.wrapping_add(y), iz.wrapping_add(z), seed);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let edge = |y: i32, z: i32| mix(corner(0, y, z), corner(1, y, z), fx);
    let face = |z: i32| mix(edge(0, z), edge(1, z), fy);
    mix(face(0), face(1), fz)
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

/// Safe, zero-dependency per-pixel instruction set for Substance Designer's `PixelProcessor` node!
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PixelOp {
    /// Push pixel U coordinate `[0, 1]` onto stack.
    PushU,
    /// Push pixel V coordinate `[0, 1]` onto stack.
    PushV,
    /// Push constant scalar onto stack.
    PushConst(f32),
    /// Pop `(u, v)` and sample `inputs[idx]` (pushing its luminance or channel `ch`).
    SampleInput { input_idx: usize, channel: u8 },
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Sin,
    Cos,
    Abs,
    Sqrt,
    Pow,
    Clamp01,
    /// Pop `(t, b, a)` and push `a + (b - a) * t`.
    Lerp,
    Floor,
    /// Fractional part, always in `[0, 1)`.
    Fract,
    /// Pop `(x, edge)` and push 1 where `x >= edge`, else 0.
    Step,
    Exp,
}

/// Which quantity a [`GraphNodeOp::Weave`] writes.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeaveOutput {
    Height = 0,
    /// 1 where the lengthwise thread is on top.
    LengthwiseMask = 1,
    /// One random value for each thread.
    ThreadTone = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeavePattern {
    Plain = 0,
    Basket = 1,
    Twill = 2,
    Satin = 3,
}

impl WeavePattern {
    /// Threads until the pattern repeats.
    pub fn repeat(self) -> u32 {
        match self {
            Self::Plain => 2,
            Self::Basket | Self::Twill => 4,
            Self::Satin => 5,
        }
    }

    fn lengthwise_on_top(self, column: i32, row: i32) -> bool {
        match self {
            Self::Plain => (column + row).rem_euclid(2) == 0,
            Self::Basket => (column.div_euclid(2) + row.div_euclid(2)).rem_euclid(2) == 0,
            Self::Twill => (column + row).rem_euclid(4) < 2,
            Self::Satin => (column + row * 2).rem_euclid(5) != 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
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
    /// Substance Designer **Tile Sampler**: map-driven pattern scattering & tiling!
    TileSampler {
        pattern: NodeId,
        cols: u32,
        rows: u32,
        scale: f32,
        scale_random: f32,
        rotation_random: f32,
        pos_random: f32,
        scale_map: Option<NodeId>,
        rotation_map: Option<NodeId>,
        mask_map: Option<NodeId>,
        color_map: Option<NodeId>,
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
    /// Over-and-under woven threads. Thread counts round up to whole pattern repeats so the result tiles.
    Weave { pattern: WeavePattern, columns: u32, rows: u32, gap: f32, roundness: f32, fibers: f32, output: WeaveOutput, seed: u32 },
    /// Growth rings cut lengthwise, running along V, with knots and fine fibers.
    WoodGrain { rings: u32, waviness: f32, knots: u32, knot_size: f32, fibers: f32, seed: u32 },
    MeshMapInput { map_kind: MeshMapKind },
    ExternalInput { slot: u32 },

    // --- Flood Fill Family (Core Substance Designer Island Tools!) ---
    /// Connected-component island labeler storing `(bbox_min_u, bbox_min_v, bbox_size, island_id)` per pixel!
    FloodFill { input: NodeId, threshold: f32 },
    FloodFillToRandomGrayscale { flood_fill: NodeId, seed: u32 },
    FloodFillToRandomColor { flood_fill: NodeId, seed: u32 },
    FloodFillToGradient { flood_fill: NodeId, angle_rad: f32, angle_random: f32, seed: u32 },
    FloodFillToBBoxSize { flood_fill: NodeId },
    FloodFillToPosition { flood_fill: NodeId },

    // --- Filters, Adjustments, Warps & Programmable Nodes ---
    Blend { base: NodeId, top: NodeId, mask: Option<NodeId>, mode: LayerBlendMode, opacity: f32 },
    Levels { input: NodeId, in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32 },
    AutoLevels { input: NodeId },
    HistogramScan { input: NodeId, position: f32, contrast: f32 },
    HistogramRange { input: NodeId, range: f32, position: f32 },
    /// Selects the values around `position` as a mask.
    HistogramSelect { input: NodeId, position: f32, range: f32, contrast: f32 },
    /// Lets the higher of two surfaces show, as paint chips off raised metal. Writes the mask when `mask_only`.
    HeightBlend { base: NodeId, top: NodeId, base_height: NodeId, top_height: NodeId, balance: f32, contrast: f32, mask_only: bool },
    NormalCombine { base: NodeId, detail: NodeId, opacity: f32 },
    Curve { input: NodeId, lut: [f32; 64] },
    ColorToMask { input: NodeId, target_rgb: [f32; 3], range: f32, softness: f32 },
    GradientMap { input: NodeId, stops: Vec<(f32, [f32; 4])> },
    Hsl { input: NodeId, hue_shift: f32, saturation: f32, lightness: f32 },
    Blur { input: NodeId, radius: f32 },
    DirectionalBlur { input: NodeId, length: f32, angle_rad: f32 },
    NonUniformBlur { input: NodeId, intensity_map: NodeId, max_radius: f32 },
    SlopeBlur { input: NodeId, slope: NodeId, intensity: f32, samples: u32, mode: SlopeBlurMode },
    Warp { input: NodeId, gradient: NodeId, intensity: f32 },
    DirectionalWarp { input: NodeId, intensity_map: NodeId, intensity: f32, angle_rad: f32 },
    MultiDirectionalWarp { input: NodeId, intensity_map: NodeId, intensity: f32, directions: u32, mode: SlopeBlurMode },
    Transform2D { input: NodeId, scale: [f32; 2], rotate_rad: f32, offset: [f32; 2] },
    /// Exact O(W*H) 2D Euclidean Distance Transform + Voronoi cell propagation!
    Distance { mask: NodeId, source: Option<NodeId>, max_distance: f32, combine_source: bool },
    EdgeDetect { input: NodeId, edge_width: f32, roundness: f32, invert: bool },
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
    /// Nested reusable Substance Designer Sub-Graph (`output_channel`: 0=BaseColor..6=Emissive).
    SubGraph { graph: Box<MaterialGraph>, output_channel: u8 },
    /// Programmable per-pixel VM node (Substance Designer Pixel Processor!).
    PixelProcessor { inputs: Vec<NodeId>, program: Vec<PixelOp> },
}

impl GraphNodeOp {
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            Self::Blend { base, top, mask, .. } => {
                let mut v = vec![*base, *top];
                if let Some(m) = mask { v.push(*m); }
                v
            }
            Self::TileSampler { pattern, scale_map, rotation_map, mask_map, color_map, .. } => {
                let mut v = vec![*pattern];
                for opt in [scale_map, rotation_map, mask_map, color_map] {
                    if let Some(id) = opt { v.push(*id); }
                }
                v
            }
            Self::Distance { mask, source, .. } => {
                let mut v = vec![*mask];
                if let Some(s) = source { v.push(*s); }
                v
            }
            Self::NonUniformBlur { input, intensity_map, .. }
            | Self::DirectionalWarp { input, intensity_map, .. }
            | Self::MultiDirectionalWarp { input, intensity_map, .. } => vec![*input, *intensity_map],
            Self::HeightBlend { base, top, base_height, top_height, .. } => vec![*base, *top, *base_height, *top_height],
            Self::NormalCombine { base, detail, .. } => vec![*base, *detail],
            Self::SlopeBlur { input, slope, .. } => vec![*input, *slope],
            Self::Warp { input, gradient, .. } => vec![*input, *gradient],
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
            Self::PixelProcessor { inputs, .. } => inputs.clone(),
            Self::FloodFill { input, .. }
            | Self::AutoLevels { input }
            | Self::Curve { input, .. }
            | Self::ColorToMask { input, .. }
            | Self::EdgeDetect { input, .. }
            | Self::Levels { input, .. }
            | Self::HistogramScan { input, .. }
            | Self::HistogramRange { input, .. }
            | Self::HistogramSelect { input, .. }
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
            Self::FloodFillToRandomGrayscale { flood_fill, .. }
            | Self::FloodFillToRandomColor { flood_fill, .. }
            | Self::FloodFillToGradient { flood_fill, .. }
            | Self::FloodFillToBBoxSize { flood_fill }
            | Self::FloodFillToPosition { flood_fill } => vec![*flood_fill],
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
    cache: Vec<Option<Arc<Tex2D>>>,
    dirty: Vec<bool>,
    cached_res: (u32, u32),
    pub out_base_color: Option<NodeId>,
    pub out_metallic: Option<NodeId>,
    pub out_roughness: Option<NodeId>,
    pub out_height: Option<NodeId>,
    pub out_normal: Option<NodeId>,
    pub out_ao: Option<NodeId>,
    pub out_emissive: Option<NodeId>,
    /// Arbitrary named custom channel outputs (e.g. `"subsurface"`, `"coat"`, `"sheen"`, `"opacity"`, `"user0"`).
    pub out_custom: BTreeMap<String, NodeId>,
}

/// Graphs are equal when they make the same material.
impl PartialEq for MaterialGraph {
    fn eq(&self, other: &Self) -> bool {
        let outputs = |g: &Self| {
            [g.out_base_color, g.out_metallic, g.out_roughness, g.out_height, g.out_normal, g.out_ao, g.out_emissive]
        };
        outputs(self) == outputs(other) && self.out_custom == other.out_custom && self.nodes == other.nodes
    }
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

    /// The up-to-date texture of a node, if it has one.
    pub(crate) fn cached_texture(&self, id: NodeId) -> Option<&Arc<Tex2D>> {
        if *self.dirty.get(id)? { None } else { self.cache[id].as_ref() }
    }

    /// Supplies a node's texture, already evaluated at `width` by `height`, so that it is not computed again.
    pub(crate) fn supply_texture(&mut self, id: NodeId, width: u32, height: u32, texture: Arc<Tex2D>) {
        self.cached_res = (width, height);
        self.cache[id] = Some(texture);
        self.dirty[id] = false;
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
        self.eval_recursive(id, w, h, mesh_maps, externals, &|| false, &mut visiting, &mut executed);
        let tex = self
            .cache
            .get(id)
            .and_then(|c| c.as_deref().cloned())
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
        let (textures, executed) = self.evaluate_pbr_until(width, height, mesh_maps, externals, &|| false);
        (textures.expect("an evaluation that is never stopped has a result"), executed)
    }

    /// Evaluates all connected outputs into `self.cache` without cloning or allocating a `PbrTextureSet`.
    /// Returns `(completed, nodes_executed)`; `completed` is `false` when `stop()` fired.
    pub(crate) fn evaluate_outputs_until(
        &mut self,
        width: u32,
        height: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
        stop: &dyn Fn() -> bool,
    ) -> (bool, usize) {
        let w = width.max(1);
        let h = height.max(1);
        if self.cached_res != (w, h) {
            self.invalidate_all();
            self.cached_res = (w, h);
        }
        let mut total_exec = 0usize;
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
                self.eval_recursive(id, w, h, mesh_maps, externals, stop, &mut visiting, &mut total_exec);
            }
        }
        if !self.out_custom.is_empty() {
            let custom_ids: Vec<NodeId> = self.out_custom.values().copied().collect();
            for cid in custom_ids {
                if cid < self.nodes.len() {
                    self.eval_recursive(cid, w, h, mesh_maps, externals, stop, &mut visiting, &mut total_exec);
                }
            }
        }
        (!stop(), total_exec)
    }

    /// Like [`Self::evaluate_pbr`], but asks `stop` before every node. Returns no textures once `stop` is true;
    /// the nodes finished by then stay cached for the next evaluation.
    pub fn evaluate_pbr_until(
        &mut self,
        width: u32,
        height: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
        stop: &dyn Fn() -> bool,
    ) -> (Option<PbrTextureSet>, usize) {
        let w = width.max(1);
        let h = height.max(1);
        let (completed, total_exec) = self.evaluate_outputs_until(w, h, mesh_maps, externals, stop);
        if !completed {
            return (None, total_exec);
        }
        let cached = |slot: Option<NodeId>| -> Option<Tex2D> {
            slot.and_then(|id| self.cache.get(id)).and_then(|c| c.as_deref().cloned())
        };
        let height = cached(self.out_height).unwrap_or_else(|| Tex2D::new_gray(w, h, 0.5));
        let normal = match cached(self.out_normal) {
            Some(t) => t,
            None if self.out_height.is_some() => eval_height_to_normal(&height, 2.0),
            None => Tex2D::new(w, h, PbrTextureSet::DEFAULT_NORMAL),
        };
        let mut custom = BTreeMap::new();
        for (cname, &cid) in &self.out_custom {
            if let Some(t) = self.cache.get(cid).and_then(|c| c.as_deref().cloned()) {
                custom.insert(cname.clone(), t);
            }
        }
        let out = PbrTextureSet {
            base_color: cached(self.out_base_color).unwrap_or_else(|| Tex2D::new(w, h, [0.5, 0.5, 0.5, 1.0])),
            metallic: cached(self.out_metallic).unwrap_or_else(|| Tex2D::new_gray(w, h, 0.0)),
            roughness: cached(self.out_roughness).unwrap_or_else(|| Tex2D::new_gray(w, h, 0.5)),
            height,
            normal,
            ao: cached(self.out_ao).unwrap_or_else(|| Tex2D::new(w, h, PbrTextureSet::DEFAULT_AO)),
            emissive: cached(self.out_emissive).unwrap_or_else(|| Tex2D::new(w, h, PbrTextureSet::DEFAULT_EMISSIVE)),
            custom,
        };
        (Some(out), total_exec)
    }

    fn eval_recursive(
        &mut self,
        id: NodeId,
        w: u32,
        h: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        externals: &HashMap<u32, Tex2D>,
        stop: &dyn Fn() -> bool,
        visiting: &mut [bool],
        executed: &mut usize,
    ) {
        if id >= self.nodes.len() || (!self.dirty[id] && self.cache[id].is_some()) || visiting[id] {
            return;
        }
        visiting[id] = true;
        let op = self.nodes[id].clone();
        for inp in op.inputs() {
            self.eval_recursive(inp, w, h, mesh_maps, externals, stop, visiting, executed);
        }
        if stop() {
            visiting[id] = false;
            return;
        }
        let get = |nid: NodeId, cache: &[Option<Arc<Tex2D>>]| -> Arc<Tex2D> {
            cache
                .get(nid)
                .and_then(|c| c.clone())
                .unwrap_or_else(|| Arc::new(Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0])))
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
            GraphNodeOp::Weave { pattern, columns, rows, gap, roundness, fibers, output, seed } => {
                eval_weave(w, h, *pattern, [*columns, *rows], *gap, *roundness, *fibers, *output, *seed)
            }
            GraphNodeOp::WoodGrain { rings, waviness, knots, knot_size, fibers, seed } => {
                eval_wood_grain(w, h, *rings, *waviness, *knots, *knot_size, *fibers, *seed)
            }
            GraphNodeOp::MeshMapInput { map_kind } => {
                if let Some(m) = mesh_maps.get(map_kind) {
                    let mut map = if m.width == w && m.height == h { m.clone() } else { eval_resample(m, w, h) };
                    if matches!(map_kind, MeshMapKind::Position | MeshMapKind::Height) {
                        // Their alpha holds a distance, not an opacity.
                        map.data.iter_mut().for_each(|texel| texel[3] = 1.0);
                    }
                    map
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
                eval_blend(&b, &t, m.as_deref(), *mode, *opacity)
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
            GraphNodeOp::HistogramSelect { input, position, range, contrast } => {
                eval_histogram_select(&get(*input, &self.cache), *position, *range, *contrast)
            }
            GraphNodeOp::HeightBlend { base, top, base_height, top_height, balance, contrast, mask_only } => eval_height_blend(
                [&get(*base, &self.cache), &get(*top, &self.cache)],
                [&get(*base_height, &self.cache), &get(*top_height, &self.cache)],
                *balance,
                *contrast,
                *mask_only,
            ),
            GraphNodeOp::NormalCombine { base, detail, opacity } => {
                eval_normal_combine(&get(*base, &self.cache), &get(*detail, &self.cache), *opacity)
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
                eval_math_op(&ta, tb.as_deref(), *op, *scalar)
            }
            GraphNodeOp::ChannelSplit { input, channel } => eval_channel_split(&get(*input, &self.cache), *channel),
            GraphNodeOp::RgbaMerge { r, g, b, a } => {
                let tr = get(*r, &self.cache);
                let tg = get(*g, &self.cache);
                let tb = get(*b, &self.cache);
                let ta = a.map(|aid| get(aid, &self.cache));
                eval_rgba_merge(&tr, &tg, &tb, ta.as_deref())
            }
            GraphNodeOp::TileSampler {
                pattern, cols, rows, scale, scale_random, rotation_random, pos_random,
                scale_map, rotation_map, mask_map, color_map, seed,
            } => {
                let pat = get(*pattern, &self.cache);
                let sm = scale_map.map(|id| get(id, &self.cache));
                let rm = rotation_map.map(|id| get(id, &self.cache));
                let mm = mask_map.map(|id| get(id, &self.cache));
                let cm = color_map.map(|id| get(id, &self.cache));
                eval_tile_sampler(
                    w, h, &pat, *cols, *rows, *scale, *scale_random, *rotation_random, *pos_random,
                    sm.as_deref(), rm.as_deref(), mm.as_deref(), cm.as_deref(), *seed,
                )
            }
            GraphNodeOp::FloodFill { input, threshold } => eval_flood_fill(&get(*input, &self.cache), *threshold),
            GraphNodeOp::FloodFillToRandomGrayscale { flood_fill, seed } => {
                eval_flood_fill_random(&get(*flood_fill, &self.cache), *seed, false)
            }
            GraphNodeOp::FloodFillToRandomColor { flood_fill, seed } => {
                eval_flood_fill_random(&get(*flood_fill, &self.cache), *seed, true)
            }
            GraphNodeOp::FloodFillToGradient { flood_fill, angle_rad, angle_random, seed } => {
                eval_flood_fill_gradient(&get(*flood_fill, &self.cache), *angle_rad, *angle_random, *seed)
            }
            GraphNodeOp::FloodFillToBBoxSize { flood_fill } => eval_flood_fill_bbox_size(&get(*flood_fill, &self.cache)),
            GraphNodeOp::FloodFillToPosition { flood_fill } => eval_flood_fill_position(&get(*flood_fill, &self.cache)),
            GraphNodeOp::AutoLevels { input } => eval_auto_levels(&get(*input, &self.cache)),
            GraphNodeOp::Curve { input, lut } => eval_curve(&get(*input, &self.cache), lut),
            GraphNodeOp::ColorToMask { input, target_rgb, range, softness } => {
                eval_color_to_mask(&get(*input, &self.cache), *target_rgb, *range, *softness)
            }
            GraphNodeOp::NonUniformBlur { input, intensity_map, max_radius } => {
                eval_non_uniform_blur(&get(*input, &self.cache), &get(*intensity_map, &self.cache), *max_radius)
            }
            GraphNodeOp::MultiDirectionalWarp { input, intensity_map, intensity, directions, mode } => {
                eval_multi_directional_warp(&get(*input, &self.cache), &get(*intensity_map, &self.cache), *intensity, *directions, *mode)
            }
            GraphNodeOp::Distance { mask, source, max_distance, combine_source } => {
                let m = get(*mask, &self.cache);
                let s = source.map(|sid| get(sid, &self.cache));
                eval_distance(&m, s.as_deref(), *max_distance, *combine_source)
            }
            GraphNodeOp::EdgeDetect { input, edge_width, roundness, invert } => {
                eval_edge_detect(&get(*input, &self.cache), *edge_width, *roundness, *invert)
            }
            GraphNodeOp::SubGraph { graph, output_channel } => {
                let mut sg = (**graph).clone();
                let (pbr, _) = sg.evaluate_pbr(w, h, mesh_maps, externals);
                match output_channel {
                    1 => pbr.metallic,
                    2 => pbr.roughness,
                    3 => pbr.height,
                    4 => pbr.normal,
                    5 => pbr.ao,
                    6 => pbr.emissive,
                    _ => pbr.base_color,
                }
            }
            GraphNodeOp::PixelProcessor { inputs, program } => {
                let ins: Vec<Arc<Tex2D>> = inputs.iter().map(|&nid| get(nid, &self.cache)).collect();
                eval_pixel_processor(w, h, &ins, program)
            }
        };
        self.cache[id] = Some(Arc::new(result));
        self.dirty[id] = false;
        visiting[id] = false;
        *executed += 1;
    }
}

// ============================================================================
// 16-Core Parallel Tileable Generators & Filters
// ============================================================================

fn eval_resample(src: &Tex2D, w: u32, h: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let sw = src.width as usize;
    let sh = src.height as usize;
    if sw == 0 || sh == 0 || src.data.len() < sw * sh {
        return Tex2D::new(w, h, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let sw_f = sw as f32;
    let sh_f = sh as f32;
    let sw_pow2 = sw.is_power_of_two();
    let sw_mask = sw.wrapping_sub(1);
    let sw_i = sw as i32;
    let sh_pow2 = sh.is_power_of_two();
    let sh_mask = sh.wrapping_sub(1);
    let sh_i = sh as i32;
    // Precompute X sample taps once instead of recomputing floor/wrap per pixel.
    let mut x_taps = Vec::with_capacity(wu);
    for x in 0..wu {
        let u = (x as f32 + 0.5) * inv_w;
        let fu = (u - u.floor()) * sw_f - 0.5;
        let x0 = fu.floor() as i32;
        let tx = fu - x0 as f32;
        let (wx0, wx1) = if sw_pow2 {
            ((x0 as usize) & sw_mask, ((x0 + 1) as usize) & sw_mask)
        } else {
            (x0.rem_euclid(sw_i) as usize, (x0 + 1).rem_euclid(sw_i) as usize)
        };
        x_taps.push((wx0, wx1, tx));
    }
    let x_taps_ref = &x_taps;
    let sdata = &src.data;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let fv = (v - v.floor()) * sh_f - 0.5;
            let iy0 = fv.floor() as i32;
            let ty = fv - iy0 as f32;
            let (wy0, wy1) = if sh_pow2 {
                ((iy0 as usize) & sh_mask, ((iy0 + 1) as usize) & sh_mask)
            } else {
                (iy0.rem_euclid(sh_i) as usize, (iy0 + 1).rem_euclid(sh_i) as usize)
            };
            let srow0 = &sdata[wy0 * sw..wy0 * sw + sw];
            let srow1 = &sdata[wy1 * sw..wy1 * sw + sw];
            let row = y * wu;
            for (x, &(wx0, wx1, tx)) in x_taps_ref.iter().enumerate() {
                let c00 = srow0[wx0];
                let c10 = srow0[wx1];
                let c01 = srow1[wx0];
                let c11 = srow1[wx1];
                let a0 = c00[0] + (c10[0] - c00[0]) * tx;
                let a1 = c00[1] + (c10[1] - c00[1]) * tx;
                let a2 = c00[2] + (c10[2] - c00[2]) * tx;
                let a3 = c00[3] + (c10[3] - c00[3]) * tx;
                let b0 = c01[0] + (c11[0] - c01[0]) * tx;
                let b1 = c01[1] + (c11[1] - c01[1]) * tx;
                let b2 = c01[2] + (c11[2] - c01[2]) * tx;
                let b3 = c01[3] + (c11[3] - c01[3]) * tx;
                *dst.add(row + x) = [
                    a0 + (b0 - a0) * ty,
                    a1 + (b1 - a1) * ty,
                    a2 + (b2 - a2) * ty,
                    a3 + (b3 - a3) * ty,
                ];
            }
        }
    });
    out
}

pub fn eval_perlin(w: u32, h: u32, scale: u32, seed: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let period = scale.max(1);
    let grid = PerlinGrid::try_new(period, seed);
    let grid_ref = grid.as_ref();
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        if let Some(g) = grid_ref {
            let mut prow = g.alloc_row();
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * wu;
                g.fill_row(v, &mut prow);
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    let n = prow.sample_u(u);
                    *dst.add(row + x) = [n, n, n, 1.0];
                }
            }
        } else {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * wu;
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    let n = perlin_2d_tileable(u, v, period, seed);
                    *dst.add(row + x) = [n, n, n, 1.0];
                }
            }
        }
    });
    out
}

pub fn eval_fbm(w: u32, h: u32, scale: u32, octaves: u32, persistence: f32, ridged: bool, seed: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let octs = octaves.clamp(1, 10);
    let pers = persistence.clamp(0.1, 0.9);
    struct OctaveSpec {
        amp: f32,
        freq: u32,
        seed: u32,
        grid: Option<PerlinGrid>,
    }
    let mut specs = Vec::with_capacity(octs as usize);
    let mut norm = 0.0f32;
    let mut amp = 1.0f32;
    let mut freq = scale.max(1);
    for o in 0..octs {
        let oct_seed = seed.wrapping_add(o.wrapping_mul(7919));
        specs.push(OctaveSpec { amp, freq, seed: oct_seed, grid: PerlinGrid::try_new(freq, oct_seed) });
        norm += amp;
        amp *= pers;
        freq = freq.saturating_mul(2);
    }
    let inv_norm = 1.0 / norm.max(1e-6);
    let specs_ref = &specs;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let count = specs_ref.len();
        let mut rows: [Option<PerlinRow>; 10] = std::array::from_fn(|i| {
            specs_ref.get(i).and_then(|oct| oct.grid.as_ref().map(PerlinGrid::alloc_row))
        });
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for i in 0..count {
                if let (Some(g), Some(prow)) = (&specs_ref[i].grid, &mut rows[i]) {
                    g.fill_row(v, prow);
                }
            }
            if ridged {
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    let mut sum = 0.0f32;
                    for i in 0..count {
                        let oct = &specs_ref[i];
                        let mut n = match &rows[i] {
                            Some(prow) => prow.sample_u(u),
                            None => perlin_2d_tileable(u, v, oct.freq, oct.seed),
                        };
                        n = 1.0 - (n * 2.0 - 1.0).abs();
                        sum += n * n * oct.amp;
                    }
                    let val = (sum * inv_norm).clamp(0.0, 1.0);
                    *dst.add(row + x) = [val, val, val, 1.0];
                }
            } else {
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    let mut sum = 0.0f32;
                    for i in 0..count {
                        let oct = &specs_ref[i];
                        let n = match &rows[i] {
                            Some(prow) => prow.sample_u(u),
                            None => perlin_2d_tileable(u, v, oct.freq, oct.seed),
                        };
                        sum += n * oct.amp;
                    }
                    let val = (sum * inv_norm).clamp(0.0, 1.0);
                    *dst.add(row + x) = [val, val, val, 1.0];
                }
            }
        }
    });
    out
}

pub fn eval_voronoi(w: u32, h: u32, scale: u32, jitter: f32, mode: VoronoiMode, seed: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let sc = scale.max(1) as i32;
    let scu = sc as usize;
    let jit = jitter.clamp(0.0, 1.0);
    let jit_bias = (1.0 - jit) * 0.5;
    let sites: Option<Vec<[f32; 2]>> = if sc <= 256 {
        let mut v = Vec::with_capacity(scu * scu);
        for wy in 0..sc {
            for wx in 0..sc {
                let rx = hash2_f32(wx, wy, seed) * jit + jit_bias;
                let ry = hash2_f32(wx, wy, seed.wrapping_add(1337)) * jit + jit_bias;
                v.push([rx, ry]);
            }
        }
        Some(v)
    } else {
        None
    };
    let sites_ref = sites.as_deref();
    let wrap_cell = move |v: i32| -> i32 {
        if sc == 1 {
            0
        } else if v < 0 {
            v + sc
        } else if v >= sc {
            v - sc
        } else {
            v
        }
    };
    let sc_f = sc as f32;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let fill_sites = |ix: i32, y_rows: &[(i32, i32, usize); 3], py: f32, out_sites: &mut [(f32, f32, i32, i32); 9]| {
            let x_cols = [
                (ix - 1, wrap_cell(ix - 1)),
                (ix, wrap_cell(ix)),
                (ix + 1, wrap_cell(ix + 1)),
            ];
            let mut idx = 0usize;
            if let Some(tbl) = sites_ref {
                for &(ny, wy, site_row) in y_rows {
                    let ny_rel = ny as f32 - py;
                    for &(nx, wx) in &x_cols {
                        let [rx, ry] = tbl[site_row + wx as usize];
                        let dy = ny_rel + ry;
                        out_sites[idx] = (nx as f32 + rx, dy * dy, wx, wy);
                        idx += 1;
                    }
                }
            } else {
                for &(ny, wy, _) in y_rows {
                    let ny_rel = ny as f32 - py;
                    for &(nx, wx) in &x_cols {
                        let rx = hash2_f32(wx, wy, seed) * jit + jit_bias;
                        let ry = hash2_f32(wx, wy, seed.wrapping_add(1337)) * jit + jit_bias;
                        let dy = ny_rel + ry;
                        out_sites[idx] = (nx as f32 + rx, dy * dy, wx, wy);
                        idx += 1;
                    }
                }
            }
        };
        for y in y0..y1 {
            let py = ((y as f32 + 0.5) * inv_h) * sc_f;
            let iy = py.floor() as i32;
            let row = y * wu;
            let y_rows = [
                (iy - 1, wrap_cell(iy - 1), wrap_cell(iy - 1) as usize * scu),
                (iy, wrap_cell(iy), wrap_cell(iy) as usize * scu),
                (iy + 1, wrap_cell(iy + 1), wrap_cell(iy + 1) as usize * scu),
            ];
            let mut cached_ix = i32::MIN;
            let mut cell_sites = [(0.0f32, 0.0f32, 0i32, 0i32); 9];
            match mode {
                VoronoiMode::F1 => {
                    for x in 0..wu {
                        let px = ((x as f32 + 0.5) * inv_w) * sc_f;
                        let ix = px.floor() as i32;
                        if ix != cached_ix {
                            cached_ix = ix;
                            fill_sites(ix, &y_rows, py, &mut cell_sites);
                        }
                        let mut d1_sq = f32::INFINITY;
                        for &(sx, dy2, _, _) in &cell_sites {
                            let dx = sx - px;
                            let d2 = dx * dx + dy2;
                            if d2 < d1_sq {
                                d1_sq = d2;
                            }
                        }
                        let val = d1_sq.sqrt().clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                VoronoiMode::F2 => {
                    for x in 0..wu {
                        let px = ((x as f32 + 0.5) * inv_w) * sc_f;
                        let ix = px.floor() as i32;
                        if ix != cached_ix {
                            cached_ix = ix;
                            fill_sites(ix, &y_rows, py, &mut cell_sites);
                        }
                        let mut d1_sq = f32::INFINITY;
                        let mut d2_sq = f32::INFINITY;
                        for &(sx, dy2, _, _) in &cell_sites {
                            let dx = sx - px;
                            let d2 = dx * dx + dy2;
                            if d2 < d1_sq {
                                d2_sq = d1_sq;
                                d1_sq = d2;
                            } else if d2 < d2_sq {
                                d2_sq = d2;
                            }
                        }
                        let val = d2_sq.sqrt().clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                VoronoiMode::EdgeDistance => {
                    for x in 0..wu {
                        let px = ((x as f32 + 0.5) * inv_w) * sc_f;
                        let ix = px.floor() as i32;
                        if ix != cached_ix {
                            cached_ix = ix;
                            fill_sites(ix, &y_rows, py, &mut cell_sites);
                        }
                        let mut d1_sq = f32::INFINITY;
                        let mut d2_sq = f32::INFINITY;
                        for &(sx, dy2, _, _) in &cell_sites {
                            let dx = sx - px;
                            let d2 = dx * dx + dy2;
                            if d2 < d1_sq {
                                d2_sq = d1_sq;
                                d1_sq = d2;
                            } else if d2 < d2_sq {
                                d2_sq = d2;
                            }
                        }
                        let val = (d2_sq.sqrt() - d1_sq.sqrt()).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                VoronoiMode::CellId => {
                    let id_seed = seed.wrapping_add(9001);
                    for x in 0..wu {
                        let px = ((x as f32 + 0.5) * inv_w) * sc_f;
                        let ix = px.floor() as i32;
                        if ix != cached_ix {
                            cached_ix = ix;
                            fill_sites(ix, &y_rows, py, &mut cell_sites);
                        }
                        let mut d1_sq = f32::INFINITY;
                        let mut best_wx = 0i32;
                        let mut best_wy = 0i32;
                        for &(sx, dy2, wx, wy) in &cell_sites {
                            let dx = sx - px;
                            let d2 = dx * dx + dy2;
                            if d2 < d1_sq {
                                d1_sq = d2;
                                best_wx = wx;
                                best_wy = wy;
                            }
                        }
                        let val = hash2_f32(best_wx, best_wy, id_seed);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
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
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let cols_i = cols.max(1) as i32;
    let rows_i = rows.max(1) as i32;
    let cx = cols_i as f32;
    let cy = rows_i as f32;
    let half_gx = gap_x.clamp(0.0, 0.48) * 0.5;
    let half_gy = gap_y.clamp(0.0, 0.48) * 0.5;
    let inv_bev = 1.0 / bevel.clamp(1e-4, 0.48);
    let lum_rand = luminance_random.clamp(0.0, 0.9);
    let slope_rand = slope_random.clamp(0.0, 1.0);
    let tile_props: Option<Vec<[f32; 3]>> = if (cols_i as u64) * (rows_i as u64) <= 65536 {
        let mut tbl = Vec::with_capacity((cols_i * rows_i) as usize);
        for ri in 0..rows_i {
            for ci in 0..cols_i {
                let lum = 1.0 - lum_rand * hash2_f32(ci, ri, seed);
                let (s, c) = (hash2_f32(ci, ri, seed.wrapping_add(41)) * std::f32::consts::TAU).sin_cos();
                tbl.push([lum, c * slope_rand, s * slope_rand]);
            }
        }
        Some(tbl)
    } else {
        None
    };
    let tile_props_ref = tile_props.as_deref();
    let cols_u = cols_i as usize;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let fy = ((y as f32 + 0.5) * inv_h) * cy;
            let ri = (fy.floor() as i32).rem_euclid(rows_i);
            let ly = fy.fract();
            let dy = ly.min(1.0 - ly) - half_gy;
            let row = y * wu;
            if dy <= 0.0 {
                for x in 0..wu {
                    *dst.add(row + x) = [0.0, 0.0, 0.0, 1.0];
                }
                continue;
            }
            let by = (dy * inv_bev).clamp(0.0, 1.0);
            let row_shift = (ri as f32 * offset_row).rem_euclid(1.0);
            let tile_row = ri as usize * cols_u;
            let ly_c = ly - 0.5;
            let mut last_ci = i32::MIN;
            let mut tile_lum = 1.0f32;
            let mut tile_sc_x = 0.0f32;
            let mut tile_ly_term = 0.0f32;
            for x in 0..wu {
                let mut fx = ((x as f32 + 0.5) * inv_w) * cx + row_shift;
                if fx >= cx { fx -= cx; }
                let ci = (fx as i32).min(cols_i - 1);
                let lx = fx - ci as f32;
                let dx = lx.min(1.0 - lx) - half_gx;
                let val = if dx <= 0.0 {
                    0.0
                } else {
                    let shape = (dx * inv_bev).clamp(0.0, 1.0).min(by);
                    if ci != last_ci {
                        last_ci = ci;
                        let [lum, sc_x, sc_y] = match tile_props_ref {
                            Some(tbl) => tbl[tile_row + ci as usize],
                            None => {
                                let lum = 1.0 - lum_rand * hash2_f32(ci, ri, seed);
                                let (s, c) = (hash2_f32(ci, ri, seed.wrapping_add(41)) * std::f32::consts::TAU).sin_cos();
                                [lum, c * slope_rand, s * slope_rand]
                            }
                        };
                        tile_lum = lum;
                        tile_sc_x = sc_x;
                        tile_ly_term = ly_c * sc_y;
                    }
                    let tilt = (lx - 0.5) * tile_sc_x + tile_ly_term;
                    (shape * (tile_lum + tilt)).clamp(0.0, 1.0)
                };
                *dst.add(row + x) = [val, val, val, 1.0];
            }
        }
    });
    out
}

pub fn eval_shape(w: u32, h: u32, kind: ShapeKind, scale: f32, sharpness: f32, tiling: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let tile = tiling.max(1) as f32;
    let inv_sc2 = 2.0 / scale.max(0.05);
    let inv_soft = 1.0 / (1.0 - sharpness.clamp(0.01, 1.0)).max(0.02);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let fv = (((y as f32 + 0.5) * inv_h) * tile).fract();
            let dy = (fv - 0.5) * inv_sc2;
            let dy2 = dy * dy;
            let ay = dy.abs();
            let row = y * wu;
            match kind {
                ShapeKind::Disc => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let val = ((1.0 - (dx * dx + dy2).sqrt()) * inv_soft).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Square => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let val = ((1.0 - dx.abs().max(ay)) * inv_soft).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Cone => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let val = (1.0 - (dx * dx + dy2).sqrt()).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Paraboloid => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let val = (1.0 - (dx * dx + dy2)).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Bell => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let val = (-2.5 * (dx * dx + dy2)).exp();
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Stripes => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let val = if fu < 0.5 { 1.0 } else { 0.0 };
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Checker => {
                    let v_hi = fv < 0.5;
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let val = if (fu < 0.5) ^ v_hi { 1.0 } else { 0.0 };
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
                ShapeKind::Hexagon => {
                    for x in 0..wu {
                        let fu = (((x as f32 + 0.5) * inv_w) * tile).fract();
                        let dx = (fu - 0.5) * inv_sc2;
                        let d = (dx.abs() * 0.866_025_4 + ay * 0.5).max(ay);
                        let val = ((1.0 - d) * inv_soft).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
            }
        }
    });
    out
}

pub fn eval_gradient(w: u32, h: u32, kind: GraphGradientKind, angle_rad: f32, repeat: f32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let (sa, ca) = angle_rad.sin_cos();
    let rep = repeat.max(0.01);
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        match kind {
            GraphGradientKind::Linear => {
                for y in y0..y1 {
                    let v_term = ((y as f32 + 0.5) * inv_h - 0.5) * sa + 0.5;
                    let row = y * wu;
                    for x in 0..wu {
                        let u = (x as f32 + 0.5) * inv_w;
                        let val = (((u - 0.5) * ca + v_term) * rep).rem_euclid(1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
            }
            GraphGradientKind::Radial => {
                for y in y0..y1 {
                    let dv = (y as f32 + 0.5) * inv_h - 0.5;
                    let dv2 = dv * dv;
                    let row = y * wu;
                    for x in 0..wu {
                        let du = (x as f32 + 0.5) * inv_w - 0.5;
                        let val = 1.0 - ((du * du + dv2).sqrt() * 2.0 * rep).clamp(0.0, 1.0);
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
            }
            GraphGradientKind::Reflected => {
                for y in y0..y1 {
                    let v_term = ((y as f32 + 0.5) * inv_h - 0.5) * sa + 0.5;
                    let row = y * wu;
                    for x in 0..wu {
                        let u = (x as f32 + 0.5) * inv_w;
                        let t = (((u - 0.5) * ca + v_term) * rep).rem_euclid(1.0);
                        let val = 1.0 - (t * 2.0 - 1.0).abs();
                        *dst.add(row + x) = [val, val, val, 1.0];
                    }
                }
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
    use std::sync::atomic::{AtomicU32, Ordering};
    let wu = w as i32;
    let hu = h as i32;
    let w_usize = w as usize;
    let h_usize = h as usize;
    let total = w_usize * h_usize;
    if total == 0 || count == 0 {
        return Tex2D::new_gray(w, h, 0.0);
    }
    let w_pow2 = w_usize.is_power_of_two();
    let h_pow2 = h_usize.is_power_of_two();
    let w_mask = w_usize.wrapping_sub(1);
    let h_mask = h_usize.wrapping_sub(1);
    let line_w = (width.max(0.0005) * w.max(h) as f32).max(0.75);
    let line_w2 = line_w * line_w;
    let inv_line_w = 1.0 / line_w;
    let pad = line_w.ceil() as i32 + 1;
    let dim = w.max(h) as f32;

    const {
        assert!(std::mem::size_of::<AtomicU32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());
    }
    let mut gray_raw = vec![0u32; total];
    // SAFETY: `AtomicU32` has identical size and alignment to `u32`; no non-atomic access runs until `parallel_for` joins.
    let bits_ref: &[AtomicU32] = unsafe { std::slice::from_raw_parts(gray_raw.as_mut_ptr().cast::<AtomicU32>(), total) };
    parallel_for(count as usize, 16, |i0, i1| {
        for i in i0..i1 {
            let cx = hash2_f32(i as i32, 0, seed) * w as f32;
            let cy = hash2_f32(i as i32, 1, seed) * h as f32;
            let len = (length_min + (length_max - length_min) * hash2_f32(i as i32, 2, seed)).max(0.005) * dim;
            let ang = angle_rad + (hash2_f32(i as i32, 3, seed) - 0.5) * 2.0 * angle_spread;
            let lum = 0.45 + 0.55 * hash2_f32(i as i32, 4, seed);
            let (dy, dx) = ang.sin_cos();
            let half = 0.5 * len;
            let p0x = cx - half * dx;
            let p0y = cy - half * dy;
            let p1x = cx + half * dx;
            let p1y = cy + half * dy;
            let inv_len = 1.0 / len.max(1e-6);
            let len_dx = len * dx;
            let len_dy = len * dy;

            let min_x = p0x.min(p1x).floor() as i32 - pad;
            let max_x = p0x.max(p1x).ceil() as i32 + pad;
            let min_y = p0y.min(p1y).floor() as i32 - pad;
            let max_y = p0y.max(p1y).ceil() as i32 + pad;
            let use_row_clip = dy.abs() > 1e-4;
            let slope_x = if use_row_clip { dx / dy } else { 0.0 };
            let half_x = if use_row_clip { line_w / dy.abs() } else { 0.0 };
            for gy in min_y..=max_y {
                let py = gy as f32 + 0.5 - p0y;
                let (gx_lo, gx_hi) = if use_row_clip {
                    let cx_row = p0x + py * slope_x - 0.5;
                    let lo = ((cx_row - half_x).floor() as i32 - 1).max(min_x);
                    let hi = ((cx_row + half_x).ceil() as i32 + 1).min(max_x);
                    if lo > hi {
                        continue;
                    }
                    (lo, hi)
                } else {
                    (min_x, max_x)
                };
                let wy = if h_pow2 { (gy as usize) & h_mask } else { gy.rem_euclid(hu) as usize };
                let row = wy * w_usize;
                for gx in gx_lo..=gx_hi {
                    let px = gx as f32 + 0.5 - p0x;
                    let proj = px * dx + py * dy;
                    let t = (proj * inv_len).clamp(0.0, 1.0);
                    let ex = px - t * len_dx;
                    let ey = py - t * len_dy;
                    let d2 = ex * ex + ey * ey;
                    if d2 < line_w2 {
                        let d = d2.sqrt() * inv_line_w;
                        let taper = (1.0 - (t * 2.0 - 1.0).abs()).powf(0.4);
                        let v = (1.0 - d) * taper * lum;
                        if v > 0.0 {
                            let wx = if w_pow2 { (gx as usize) & w_mask } else { gx.rem_euclid(wu) as usize };
                            let bits = v.to_bits();
                            let slot = &bits_ref[row + wx];
                            if bits > slot.load(Ordering::Relaxed) {
                                slot.fetch_max(bits, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
    });

    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let raw_ref = &gray_raw;
    parallel_for(total, 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let v = f32::from_bits(raw_ref[i]);
            *dst.add(i) = [v, v, v, 1.0];
        }
    });
    out
}

pub fn eval_splatter(w: u32, h: u32, count: u32, radius_min: f32, radius_max: f32, luminance_var: f32, seed: u32) -> Tex2D {
    use std::sync::atomic::{AtomicU32, Ordering};
    let wu = w as i32;
    let hu = h as i32;
    let w_usize = w as usize;
    let h_usize = h as usize;
    let total = w_usize * h_usize;
    if total == 0 || count == 0 {
        return Tex2D::new_gray(w, h, 0.0);
    }
    let w_pow2 = w_usize.is_power_of_two();
    let h_pow2 = h_usize.is_power_of_two();
    let w_mask = w_usize.wrapping_sub(1);
    let h_mask = h_usize.wrapping_sub(1);
    let dim = w.max(h) as f32;
    let lum_var = luminance_var.clamp(0.0, 0.9);

    const {
        assert!(std::mem::size_of::<AtomicU32>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());
    }
    let mut gray_raw = vec![0u32; total];
    // SAFETY: `AtomicU32` has identical size and alignment to `u32`; no non-atomic access runs until `parallel_for` joins.
    let bits_ref: &[AtomicU32] = unsafe { std::slice::from_raw_parts(gray_raw.as_mut_ptr().cast::<AtomicU32>(), total) };
    parallel_for(count as usize, 16, |i0, i1| {
        for i in i0..i1 {
            let cx = hash2_f32(i as i32, 10, seed) * w as f32;
            let cy = hash2_f32(i as i32, 11, seed) * h as f32;
            let r = (radius_min + (radius_max - radius_min) * hash2_f32(i as i32, 12, seed)).max(0.002) * dim;
            let r2 = r * r;
            let inv_r2 = 1.0 / r2;
            let lum = 1.0 - lum_var * hash2_f32(i as i32, 13, seed);
            let ri = r.ceil() as i32;
            let ix0 = cx.floor() as i32;
            let iy0 = cy.floor() as i32;
            for oy in -ri..=ri {
                let gy = iy0 + oy;
                let dy = gy as f32 + 0.5 - cy;
                let dy2 = dy * dy;
                if dy2 >= r2 { continue; }
                let wy = if h_pow2 { (gy as usize) & h_mask } else { gy.rem_euclid(hu) as usize };
                let row = wy * w_usize;
                let max_dx = (r2 - dy2).sqrt();
                let gx_lo = ((cx - max_dx - 0.5).floor() as i32).max(ix0 - ri);
                let gx_hi = ((cx + max_dx - 0.5).ceil() as i32).min(ix0 + ri);
                for gx in gx_lo..=gx_hi {
                    let dx = gx as f32 + 0.5 - cx;
                    let d2 = (dx * dx + dy2) * inv_r2;
                    if d2 < 1.0 {
                        let v = ((1.0 - d2) * lum).clamp(0.0, 1.0);
                        if v > 0.0 {
                            let wx = if w_pow2 { (gx as usize) & w_mask } else { gx.rem_euclid(wu) as usize };
                            let bits = v.to_bits();
                            let slot = &bits_ref[row + wx];
                            if bits > slot.load(Ordering::Relaxed) {
                                slot.fetch_max(bits, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
    });

    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let raw_ref = &gray_raw;
    parallel_for(total, 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let v = f32::from_bits(raw_ref[i]);
            *dst.add(i) = [v, v, v, 1.0];
        }
    });
    out
}

pub fn eval_blend(base: &Tex2D, top: &Tex2D, mask: Option<&Tex2D>, mode: LayerBlendMode, opacity: f32) -> Tex2D {
    let n = base.data.len();
    if n == 0 || n != (base.width as usize) * (base.height as usize) {
        return Tex2D::new(base.width, base.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(base.width, base.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    match (mask, mode) {
        (None, LayerBlendMode::Normal | LayerBlendMode::PassThrough) => {
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let b = base.data[i];
                    let t = top.data[i];
                    let a = (opacity * t[3]).clamp(0.0, 1.0);
                    *dst.add(i) = if a <= 1e-6 {
                        b
                    } else {
                        [
                            b[0] + (t[0] - b[0]) * a,
                            b[1] + (t[1] - b[1]) * a,
                            b[2] + (t[2] - b[2]) * a,
                            (b[3] + a * (1.0 - b[3])).clamp(0.0, 1.0),
                        ]
                    };
                }
            });
        }
        (Some(mk), LayerBlendMode::Normal | LayerBlendMode::PassThrough) => {
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let b = base.data[i];
                    let t = top.data[i];
                    let a = (opacity * mk.data[i][0].clamp(0.0, 1.0) * t[3]).clamp(0.0, 1.0);
                    *dst.add(i) = if a <= 1e-6 {
                        b
                    } else {
                        [
                            b[0] + (t[0] - b[0]) * a,
                            b[1] + (t[1] - b[1]) * a,
                            b[2] + (t[2] - b[2]) * a,
                            (b[3] + a * (1.0 - b[3])).clamp(0.0, 1.0),
                        ]
                    };
                }
            });
        }
        (None, _) => {
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    *dst.add(i) = blend_layer_rgba(base.data[i], top.data[i], opacity, mode);
                }
            });
        }
        (Some(mk), _) => {
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let m = mk.data[i][0].clamp(0.0, 1.0);
                    *dst.add(i) = blend_layer_rgba(base.data[i], top.data[i], opacity * m, mode);
                }
            });
        }
    }
    out
}

pub fn eval_levels(src: &Tex2D, in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32) -> Tex2D {
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let inv_span = 1.0 / (in_high - in_low).max(1e-5);
    let gamma = 1.0 / in_mid.clamp(0.05, 10.0);
    let out_span = out_high - out_low;
    if (gamma - 1.0).abs() <= 1e-6 {
        parallel_for(src.data.len(), 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let c = src.data[i];
                let mut r = c;
                for k in 0..3 {
                    let n = ((c[k] - in_low) * inv_span).clamp(0.0, 1.0);
                    r[k] = (out_low + out_span * n).clamp(0.0, 1.0);
                }
                *dst.add(i) = r;
            }
        });
    } else {
        parallel_for(src.data.len(), 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let c = src.data[i];
                let mut r = c;
                for k in 0..3 {
                    let n = ((c[k] - in_low) * inv_span).clamp(0.0, 1.0).powf(gamma);
                    r[k] = (out_low + out_span * n).clamp(0.0, 1.0);
                }
                *dst.add(i) = r;
            }
        });
    }
    out
}

/// Iconic Substance Designer **Histogram Scan** (`position` = threshold center, `contrast` = crispness in `[0, 1]`).
pub fn eval_histogram_scan(src: &Tex2D, position: f32, contrast: f32) -> Tex2D {
    let (low, high) = histogram_scan_range(position, contrast);
    eval_levels(src, low, 1.0, high, 0.0, 1.0)
}

/// The input levels that a histogram scan stretches to black and white.
pub(crate) fn histogram_scan_range(position: f32, contrast: f32) -> (f32, f32) {
    let pos = position.clamp(0.0, 1.0);
    let con = contrast.clamp(0.0, 0.999);
    let half = (1.0 - con) * 0.5;
    let lo = (1.0 - pos) - half;
    let hi = (1.0 - pos) + half;
    (lo, hi.max(lo + 1e-4))
}

/// [`eval_levels`] for one channel.
pub(crate) fn levels_lane(lane: &mut [f32], in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32) {
    let inv_span = 1.0 / (in_high - in_low).max(1e-5);
    let gamma = 1.0 / in_mid.clamp(0.05, 10.0);
    let level = |v: f32| ((v - in_low) * inv_span).clamp(0.0, 1.0);
    let stretch = |v: f32| (out_low + (out_high - out_low) * v).clamp(0.0, 1.0);
    if gamma == 1.0 {
        lane.iter_mut().for_each(|v| *v = stretch(level(*v)));
    } else {
        lane.iter_mut().for_each(|v| *v = stretch(level(*v).powf(gamma)));
    }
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
    let inv_spans: Vec<f32> = sorted.windows(2).map(|w| 1.0 / (w[1].0 - w[0].0).max(1e-6)).collect();
    let mut out = if src.data.len() == (src.width as usize) * (src.height as usize) {
        unsafe { Tex2D::new_uninit(src.width, src.height) }
    } else {
        Tex2D::new(src.width, src.height, [0.0; 4])
    };
    let dst_p = out.data.as_mut_ptr() as usize;
    if sorted.len() == 2 {
        let (t0, c0) = sorted[0];
        let (t1, c1) = sorted[1];
        let inv = inv_spans[0];
        let dc = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
        parallel_for(src.data.len(), 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let t = lum([src.data[i][0], src.data[i][1], src.data[i][2]]).clamp(0.0, 1.0);
                *dst.add(i) = if t <= t0 {
                    c0
                } else if t >= t1 {
                    c1
                } else {
                    let u = (t - t0) * inv;
                    [c0[0] + dc[0] * u, c0[1] + dc[1] * u, c0[2] + dc[2] * u, c0[3] + dc[3] * u]
                };
            }
        });
        return out;
    }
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
                for (seg, w) in sorted.windows(2).enumerate() {
                    if t >= w[0].0 && t <= w[1].0 {
                        let u = (t - w[0].0) * inv_spans[seg];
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
    let mut out = if src.data.len() == (src.width as usize) * (src.height as usize) {
        unsafe { Tex2D::new_uninit(src.width, src.height) }
    } else {
        Tex2D::new(src.width, src.height, [0.0; 4])
    };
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
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let ru = r as usize;
    let mut tmp = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let tmp_p = tmp.data.as_mut_ptr() as usize;
    let k_ref = &kernel;
    let w_pow2 = w.is_power_of_two();
    let w_mask = w.wrapping_sub(1);

    // Horizontal pass: branchless interior + wrapped margins.
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = tmp_p as *mut [f32; 4];
        let wi = w as i32;
        for y in y0..y1 {
            let row = y * w;
            let src_row = &src.data[row..row + w];
            let mid_start = ru.min(w);
            let mid_end = w.saturating_sub(ru).max(mid_start);
            for x in 0..mid_start {
                let mut acc = [0.0f32; 4];
                for (ki, &kw) in k_ref.iter().enumerate() {
                    let ox = x as i32 + ki as i32 - r;
                    let sx = if w_pow2 { (ox as usize) & w_mask } else { ox.rem_euclid(wi) as usize };
                    let c = src_row[sx];
                    acc[0] += c[0] * kw;
                    acc[1] += c[1] * kw;
                    acc[2] += c[2] * kw;
                    acc[3] += c[3] * kw;
                }
                *dst.add(row + x) = acc;
            }
            for x in mid_start..mid_end {
                let kw0 = k_ref[ru];
                let c0 = src_row[x];
                let mut acc = [c0[0] * kw0, c0[1] * kw0, c0[2] * kw0, c0[3] * kw0];
                for d in 1..=ru {
                    let kw = k_ref[ru + d];
                    let cl = src_row[x - d];
                    let cr = src_row[x + d];
                    acc[0] += (cl[0] + cr[0]) * kw;
                    acc[1] += (cl[1] + cr[1]) * kw;
                    acc[2] += (cl[2] + cr[2]) * kw;
                    acc[3] += (cl[3] + cr[3]) * kw;
                }
                *dst.add(row + x) = acc;
            }
            for x in mid_end..w {
                let mut acc = [0.0f32; 4];
                for (ki, &kw) in k_ref.iter().enumerate() {
                    let ox = x as i32 + ki as i32 - r;
                    let sx = if w_pow2 { (ox as usize) & w_mask } else { ox.rem_euclid(wi) as usize };
                    let c = src_row[sx];
                    acc[0] += c[0] * kw;
                    acc[1] += c[1] * kw;
                    acc[2] += c[2] * kw;
                    acc[3] += c[3] * kw;
                }
                *dst.add(row + x) = acc;
            }
        }
    });

    // Vertical pass: sequential row-by-row accumulation (hoisted sy, cache-line streaming).
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let tmp_ref = &tmp;
    let h_pow2 = h.is_power_of_two();
    let h_mask = h.wrapping_sub(1);
    parallel_for(h, 16, |y0, y1| unsafe {
        let hi = h as i32;
        let kw0 = k_ref[ru];
        for y in y0..y1 {
            let dst_row = std::slice::from_raw_parts_mut((out_p as *mut [f32; 4]).add(y * w), w);
            let center_row = &tmp_ref.data[y * w..y * w + w];
            for (d, s) in dst_row.iter_mut().zip(center_row.iter()) {
                d[0] = s[0] * kw0;
                d[1] = s[1] * kw0;
                d[2] = s[2] * kw0;
                d[3] = s[3] * kw0;
            }
            for dist in 1..=ru {
                let kw = k_ref[ru + dist];
                let oy_u = y as i32 - dist as i32;
                let oy_d = y as i32 + dist as i32;
                let sy_u = if h_pow2 { (oy_u as usize) & h_mask } else { oy_u.rem_euclid(hi) as usize };
                let sy_d = if h_pow2 { (oy_d as usize) & h_mask } else { oy_d.rem_euclid(hi) as usize };
                let row_u = &tmp_ref.data[sy_u * w..sy_u * w + w];
                let row_d = &tmp_ref.data[sy_d * w..sy_d * w + w];
                for ((d, su), sd) in dst_row.iter_mut().zip(row_u.iter()).zip(row_d.iter()) {
                    d[0] += (su[0] + sd[0]) * kw;
                    d[1] += (su[1] + sd[1]) * kw;
                    d[2] += (su[2] + sd[2]) * kw;
                    d[3] += (su[3] + sd[3]) * kw;
                }
            }
        }
    });
    out
}

pub fn eval_directional_blur(src: &Tex2D, length: f32, angle_rad: f32) -> Tex2D {
    let steps = (length.ceil() as i32).clamp(1, 32);
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let (sa, ca) = angle_rad.sin_cos();
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let norm = 1.0 / (2 * steps + 1) as f32;
    if sa.abs() < 1e-6 {
        // O(w*h) horizontal sliding-window average (e.g. brushed metal): f64 accumulator prevents drift.
        let w_pow2 = w.is_power_of_two();
        let w_mask = w.wrapping_sub(1);
        let wi = w as i32;
        let norm64 = 1.0 / (2 * steps + 1) as f64;
        parallel_for(h, 16, |y0, y1| unsafe {
            let dst = out_p as *mut [f32; 4];
            let wrap_x = |v: i32| if w_pow2 { (v as usize) & w_mask } else { v.rem_euclid(wi) as usize };
            for y in y0..y1 {
                let row = y * w;
                let srow = &src.data[row..row + w];
                let mut acc = [0.0f64; 4];
                for s in -steps..=steps {
                    let c = srow[wrap_x(s)];
                    acc[0] += c[0] as f64;
                    acc[1] += c[1] as f64;
                    acc[2] += c[2] as f64;
                    acc[3] += c[3] as f64;
                }
                *dst.add(row) = [
                    (acc[0] * norm64) as f32,
                    (acc[1] * norm64) as f32,
                    (acc[2] * norm64) as f32,
                    (acc[3] * norm64) as f32,
                ];
                for x in 1..w {
                    let xi = x as i32;
                    let sub = srow[wrap_x(xi - steps - 1)];
                    let add = srow[wrap_x(xi + steps)];
                    acc[0] += add[0] as f64 - sub[0] as f64;
                    acc[1] += add[1] as f64 - sub[1] as f64;
                    acc[2] += add[2] as f64 - sub[2] as f64;
                    acc[3] += add[3] as f64 - sub[3] as f64;
                    *dst.add(row + x) = [
                        (acc[0] * norm64) as f32,
                        (acc[1] * norm64) as f32,
                        (acc[2] * norm64) as f32,
                        (acc[3] * norm64) as f32,
                    ];
                }
            }
        });
        return out;
    }
    if ca.abs() < 1e-6 {
        // O(w*h) vertical sliding-window average per worker band: f64 accumulator prevents drift.
        let h_pow2 = h.is_power_of_two();
        let h_mask = h.wrapping_sub(1);
        let hi = h as i32;
        let norm64 = 1.0 / (2 * steps + 1) as f64;
        parallel_for(h, 16, |y0, y1| unsafe {
            if y0 >= y1 {
                return;
            }
            let wrap_y = |v: i32| if h_pow2 { (v as usize) & h_mask } else { v.rem_euclid(hi) as usize };
            let mut acc_row = vec![[0.0f64; 4]; w];
            let yi0 = y0 as i32;
            for s in -steps..=steps {
                let sy = wrap_y(yi0 + s);
                let srow = &src.data[sy * w..sy * w + w];
                for (a, sc) in acc_row.iter_mut().zip(srow.iter()) {
                    a[0] += sc[0] as f64;
                    a[1] += sc[1] as f64;
                    a[2] += sc[2] as f64;
                    a[3] += sc[3] as f64;
                }
            }
            let first_dst = std::slice::from_raw_parts_mut((out_p as *mut [f32; 4]).add(y0 * w), w);
            for (d, a) in first_dst.iter_mut().zip(acc_row.iter()) {
                *d = [
                    (a[0] * norm64) as f32,
                    (a[1] * norm64) as f32,
                    (a[2] * norm64) as f32,
                    (a[3] * norm64) as f32,
                ];
            }
            for y in (y0 + 1)..y1 {
                let yi = y as i32;
                let sub_row = &src.data[wrap_y(yi - steps - 1) * w..][..w];
                let add_row = &src.data[wrap_y(yi + steps) * w..][..w];
                let dst_row = std::slice::from_raw_parts_mut((out_p as *mut [f32; 4]).add(y * w), w);
                for (((d, a), sc_sub), sc_add) in dst_row.iter_mut().zip(acc_row.iter_mut()).zip(sub_row.iter()).zip(add_row.iter()) {
                    a[0] += sc_add[0] as f64 - sc_sub[0] as f64;
                    a[1] += sc_add[1] as f64 - sc_sub[1] as f64;
                    a[2] += sc_add[2] as f64 - sc_sub[2] as f64;
                    a[3] += sc_add[3] as f64 - sc_sub[3] as f64;
                    *d = [
                        (a[0] * norm64) as f32,
                        (a[1] * norm64) as f32,
                        (a[2] * norm64) as f32,
                        (a[3] * norm64) as f32,
                    ];
                }
            }
        });
        return out;
    }
    let dx = ca * inv_w;
    let dy = sa * inv_h;
    let steps_f = steps as f32;
    let pow2 = w.is_power_of_two() && h.is_power_of_two();
    let w_shift = w.trailing_zeros();
    let w_mask = w.wrapping_sub(1);
    let h_mask = h.wrapping_sub(1);
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        if pow2 {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let start_v = v - dy * steps_f;
                let row = y * w;
                for x in 0..w {
                    let u = (x as f32 + 0.5) * inv_w;
                    let mut su = u - dx * steps_f;
                    let mut sv = start_v;
                    let mut acc = [0.0f32; 4];
                    for _ in -steps..=steps {
                        let c = src.sample_wrap_pow2(su, sv, w_shift, w_mask, h_mask);
                        acc[0] += c[0];
                        acc[1] += c[1];
                        acc[2] += c[2];
                        acc[3] += c[3];
                        su += dx;
                        sv += dy;
                    }
                    *dst.add(row + x) = [acc[0] * norm, acc[1] * norm, acc[2] * norm, acc[3] * norm];
                }
            }
        } else {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let start_v = v - dy * steps_f;
                let row = y * w;
                for x in 0..w {
                    let u = (x as f32 + 0.5) * inv_w;
                    let mut su = u - dx * steps_f;
                    let mut sv = start_v;
                    let mut acc = [0.0f32; 4];
                    for _ in -steps..=steps {
                        let c = src.sample_wrap(su, sv);
                        acc[0] += c[0];
                        acc[1] += c[1];
                        acc[2] += c[2];
                        acc[3] += c[3];
                        su += dx;
                        sv += dy;
                    }
                    *dst.add(row + x) = [acc[0] * norm, acc[1] * norm, acc[2] * norm, acc[3] * norm];
                }
            }
        }
    });
    out
}

/// Iconic Substance Designer **Slope Blur** (`Blur` / `Min` / `Max` iterative advection along slope gradient!).
pub fn eval_slope_blur(src: &Tex2D, slope: &Tex2D, intensity: f32, samples: u32, mode: SlopeBlurMode) -> Tex2D {
    let n_samp = samples.clamp(1, 32);
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let step_scale = (intensity * 0.04) / n_samp as f32;
    let inv_blur = 1.0 / (n_samp + 1) as f32;

    // Precompute central-difference slope gradients into a compact 2-channel plane when dimensions match:
    // bilinear interpolation is linear, so 1 Texture<2> lookup replaces 4 Tex2D lookups per advection step.
    if slope.width == src.width && slope.height == src.height {
        let mut grad = unsafe { Texture::<2>::new_uninit(slope.width, slope.height) };
        let grad_p = grad.data.as_mut_ptr() as usize;
        let sdata = &slope.data;
        parallel_for(h, 16, |y0, y1| unsafe {
            let gdst = grad_p as *mut [f32; 2];
            for y in y0..y1 {
                let row = y * w;
                let row_u = (if y == 0 { h - 1 } else { y - 1 }) * w;
                let row_d = (if y + 1 == h { 0 } else { y + 1 }) * w;
                if w == 1 {
                    *gdst.add(row) = [0.0, sdata[row_d][0] - sdata[row_u][0]];
                } else {
                    *gdst.add(row) = [sdata[row + 1][0] - sdata[row + w - 1][0], sdata[row_d][0] - sdata[row_u][0]];
                    for x in 1..w - 1 {
                        *gdst.add(row + x) = [
                            sdata[row + x + 1][0] - sdata[row + x - 1][0],
                            sdata[row_d + x][0] - sdata[row_u + x][0],
                        ];
                    }
                    let last = w - 1;
                    *gdst.add(row + last) = [
                        sdata[row][0] - sdata[row + last - 1][0],
                        sdata[row_d + last][0] - sdata[row_u + last][0],
                    ];
                }
            }
        });
        let grad_ref = &grad;
        let pow2 = w.is_power_of_two() && h.is_power_of_two();
        let w_shift = w.trailing_zeros();
        let w_mask = w - 1;
        let h_mask = h - 1;
        parallel_for(h, 16, |y0, y1| unsafe {
            let dst = out_p as *mut [f32; 4];
            match (mode, pow2) {
                (SlopeBlurMode::Blur, true) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                acc[0] += s[0];
                                acc[1] += s[1];
                                acc[2] += s[2];
                                acc[3] += s[3];
                            }
                            *dst.add(row + x) = [
                                acc[0] * inv_blur,
                                acc[1] * inv_blur,
                                acc[2] * inv_blur,
                                acc[3] * inv_blur,
                            ];
                        }
                    }
                }
                (SlopeBlurMode::Blur, false) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap(cu, cv);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap(cu, cv);
                                acc[0] += s[0];
                                acc[1] += s[1];
                                acc[2] += s[2];
                                acc[3] += s[3];
                            }
                            *dst.add(row + x) = [
                                acc[0] * inv_blur,
                                acc[1] * inv_blur,
                                acc[2] * inv_blur,
                                acc[3] * inv_blur,
                            ];
                        }
                    }
                }
                (SlopeBlurMode::Min, true) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                acc[0] = acc[0].min(s[0]);
                                acc[1] = acc[1].min(s[1]);
                                acc[2] = acc[2].min(s[2]);
                            }
                            *dst.add(row + x) = acc;
                        }
                    }
                }
                (SlopeBlurMode::Min, false) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap(cu, cv);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap(cu, cv);
                                acc[0] = acc[0].min(s[0]);
                                acc[1] = acc[1].min(s[1]);
                                acc[2] = acc[2].min(s[2]);
                            }
                            *dst.add(row + x) = acc;
                        }
                    }
                }
                (SlopeBlurMode::Max, true) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap_pow2(cu, cv, w_shift, w_mask, h_mask);
                                acc[0] = acc[0].max(s[0]);
                                acc[1] = acc[1].max(s[1]);
                                acc[2] = acc[2].max(s[2]);
                            }
                            *dst.add(row + x) = acc;
                        }
                    }
                }
                (SlopeBlurMode::Max, false) => {
                    for y in y0..y1 {
                        let v0 = (y as f32 + 0.5) * inv_h;
                        let row = y * w;
                        for x in 0..w {
                            let mut cu = (x as f32 + 0.5) * inv_w;
                            let mut cv = v0;
                            let mut acc = src.data[row + x];
                            for _ in 0..n_samp {
                                let [gx, gy] = grad_ref.sample_wrap(cu, cv);
                                cu += gx * step_scale;
                                cv += gy * step_scale;
                                let s = src.sample_wrap(cu, cv);
                                acc[0] = acc[0].max(s[0]);
                                acc[1] = acc[1].max(s[1]);
                                acc[2] = acc[2].max(s[2]);
                            }
                            *dst.add(row + x) = acc;
                        }
                    }
                }
            }
        });
        return out;
    }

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
                    for ch in 0..4 { acc[ch] *= inv_blur; }
                }
                *dst.add(row + x) = acc;
            }
        }
    });
    out
}

pub fn eval_warp(src: &Tex2D, gradient: &Tex2D, intensity: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let str = intensity * 0.25;
    if gradient.width == src.width && gradient.height == src.height && w > 0 && h > 0 {
        let gdata = &gradient.data;
        let pow2 = w.is_power_of_two() && h.is_power_of_two();
        let w_shift = w.trailing_zeros();
        let w_mask = w - 1;
        let h_mask = h - 1;
        parallel_for(h, 16, |y0, y1| unsafe {
            let dst = out_p as *mut [f32; 4];
            if pow2 {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    let row_u = (if y == 0 { h - 1 } else { y - 1 }) * w;
                    let row_d = (if y + 1 == h { 0 } else { y + 1 }) * w;
                    if w == 1 {
                        let gy = gdata[row_d][0] - gdata[row_u][0];
                        *dst.add(row) = src.sample_wrap_pow2(0.5 * inv_w, v + gy * str, w_shift, w_mask, h_mask);
                    } else {
                        let last = w - 1;
                        let gx0 = gdata[row + 1][0] - gdata[row + last][0];
                        let gy0 = gdata[row_d][0] - gdata[row_u][0];
                        *dst.add(row) = src.sample_wrap_pow2(0.5 * inv_w + gx0 * str, v + gy0 * str, w_shift, w_mask, h_mask);
                        for x in 1..last {
                            let u = (x as f32 + 0.5) * inv_w;
                            let gx = gdata[row + x + 1][0] - gdata[row + x - 1][0];
                            let gy = gdata[row_d + x][0] - gdata[row_u + x][0];
                            *dst.add(row + x) = src.sample_wrap_pow2(u + gx * str, v + gy * str, w_shift, w_mask, h_mask);
                        }
                        let u_last = (last as f32 + 0.5) * inv_w;
                        let gxl = gdata[row][0] - gdata[row + last - 1][0];
                        let gyl = gdata[row_d + last][0] - gdata[row_u + last][0];
                        *dst.add(row + last) = src.sample_wrap_pow2(u_last + gxl * str, v + gyl * str, w_shift, w_mask, h_mask);
                    }
                }
            } else {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    let row_u = (if y == 0 { h - 1 } else { y - 1 }) * w;
                    let row_d = (if y + 1 == h { 0 } else { y + 1 }) * w;
                    if w == 1 {
                        let gy = gdata[row_d][0] - gdata[row_u][0];
                        *dst.add(row) = src.sample_wrap(0.5 * inv_w, v + gy * str);
                    } else {
                        let last = w - 1;
                        let gx0 = gdata[row + 1][0] - gdata[row + last][0];
                        let gy0 = gdata[row_d][0] - gdata[row_u][0];
                        *dst.add(row) = src.sample_wrap(0.5 * inv_w + gx0 * str, v + gy0 * str);
                        for x in 1..last {
                            let u = (x as f32 + 0.5) * inv_w;
                            let gx = gdata[row + x + 1][0] - gdata[row + x - 1][0];
                            let gy = gdata[row_d + x][0] - gdata[row_u + x][0];
                            *dst.add(row + x) = src.sample_wrap(u + gx * str, v + gy * str);
                        }
                        let u_last = (last as f32 + 0.5) * inv_w;
                        let gxl = gdata[row][0] - gdata[row + last - 1][0];
                        let gyl = gdata[row_d + last][0] - gdata[row_u + last][0];
                        *dst.add(row + last) = src.sample_wrap(u_last + gxl * str, v + gyl * str);
                    }
                }
            }
        });
        return out;
    }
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
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let dx = angle_rad.cos() * intensity * 0.1;
    let dy = angle_rad.sin() * intensity * 0.1;
    let pow2 = w.is_power_of_two() && h.is_power_of_two();
    let w_shift = w.trailing_zeros();
    let w_mask = w - 1;
    let h_mask = h - 1;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        if pow2 {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * w;
                for x in 0..w {
                    let u = (x as f32 + 0.5) * inv_w;
                    let k = intensity_map.data[row + x][0] - 0.5;
                    *dst.add(row + x) = src.sample_wrap_pow2(u + dx * k, v + dy * k, w_shift, w_mask, h_mask);
                }
            }
        } else {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * w;
                for x in 0..w {
                    let u = (x as f32 + 0.5) * inv_w;
                    let k = intensity_map.data[row + x][0] - 0.5;
                    *dst.add(row + x) = src.sample_wrap(u + dx * k, v + dy * k);
                }
            }
        }
    });
    out
}

pub fn eval_transform_2d(src: &Tex2D, scale: [f32; 2], rotate_rad: f32, offset: [f32; 2]) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let (sa, ca) = (-rotate_rad).sin_cos();
    let sx = if scale[0].abs() > 1e-4 { scale[0] } else { 1.0 };
    let sy = if scale[1].abs() > 1e-4 { scale[1] } else { 1.0 };
    let u0 = 0.5 * inv_w - 0.5 - offset[0];
    let du_x = ca * sx * inv_w;
    let dv_x = sa * sy * inv_w;
    if sa == 0.0 {
        let w_pow2 = w.is_power_of_two();
        let w_mask = w.wrapping_sub(1);
        let wi = w as i32;
        let h_pow2 = h.is_power_of_two();
        let h_mask = h.wrapping_sub(1);
        let hi = h as i32;
        let w_f = w as f32;
        let h_f = h as f32;
        let mut x_taps = Vec::with_capacity(w);
        let mut ru = u0 * ca * sx + 0.5;
        for _ in 0..w {
            let fu = (ru - ru.floor()) * w_f - 0.5;
            let x0 = fu.floor() as i32;
            let tx = fu - x0 as f32;
            let (wx0, wx1) = if w_pow2 {
                ((x0 as usize) & w_mask, ((x0 + 1) as usize) & w_mask)
            } else {
                (x0.rem_euclid(wi) as usize, (x0 + 1).rem_euclid(wi) as usize)
            };
            x_taps.push((wx0, wx1, tx));
            ru += du_x;
        }
        let x_taps_ref = &x_taps;
        let sdata = &src.data;
        parallel_for(h, 16, |y0, y1| unsafe {
            let dst = out_p as *mut [f32; 4];
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h - 0.5 - offset[1];
                let rv = v * ca * sy + 0.5;
                let fv = (rv - rv.floor()) * h_f - 0.5;
                let iy0 = fv.floor() as i32;
                let ty = fv - iy0 as f32;
                let (wy0, wy1) = if h_pow2 {
                    ((iy0 as usize) & h_mask, ((iy0 + 1) as usize) & h_mask)
                } else {
                    (iy0.rem_euclid(hi) as usize, (iy0 + 1).rem_euclid(hi) as usize)
                };
                let srow0 = &sdata[wy0 * w..wy0 * w + w];
                let srow1 = &sdata[wy1 * w..wy1 * w + w];
                let row = y * w;
                for (x, &(wx0, wx1, tx)) in x_taps_ref.iter().enumerate() {
                    let c00 = srow0[wx0];
                    let c10 = srow0[wx1];
                    let c01 = srow1[wx0];
                    let c11 = srow1[wx1];
                    let a0 = c00[0] + (c10[0] - c00[0]) * tx;
                    let a1 = c00[1] + (c10[1] - c00[1]) * tx;
                    let a2 = c00[2] + (c10[2] - c00[2]) * tx;
                    let a3 = c00[3] + (c10[3] - c00[3]) * tx;
                    let b0 = c01[0] + (c11[0] - c01[0]) * tx;
                    let b1 = c01[1] + (c11[1] - c01[1]) * tx;
                    let b2 = c01[2] + (c11[2] - c01[2]) * tx;
                    let b3 = c01[3] + (c11[3] - c01[3]) * tx;
                    *dst.add(row + x) = [
                        a0 + (b0 - a0) * ty,
                        a1 + (b1 - a1) * ty,
                        a2 + (b2 - a2) * ty,
                        a3 + (b3 - a3) * ty,
                    ];
                }
            }
        });
        return out;
    }
    let pow2 = w.is_power_of_two() && h.is_power_of_two();
    let w_shift = w.trailing_zeros();
    let w_mask = w.wrapping_sub(1);
    let h_mask = h.wrapping_sub(1);
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        if pow2 {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h - 0.5 - offset[1];
                let mut ru = (u0 * ca - v * sa) * sx + 0.5;
                let mut rv = (u0 * sa + v * ca) * sy + 0.5;
                let row = y * w;
                for x in 0..w {
                    *dst.add(row + x) = src.sample_wrap_pow2(ru, rv, w_shift, w_mask, h_mask);
                    ru += du_x;
                    rv += dv_x;
                }
            }
        } else {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h - 0.5 - offset[1];
                let mut ru = (u0 * ca - v * sa) * sx + 0.5;
                let mut rv = (u0 * sa + v * ca) * sy + 0.5;
                let row = y * w;
                for x in 0..w {
                    *dst.add(row + x) = src.sample_wrap(ru, rv);
                    ru += du_x;
                    rv += dv_x;
                }
            }
        }
    });
    out
}

/// Parallel exact Euclidean Distance-Field Bevel + optional smoothing!
pub fn eval_bevel(src: &Tex2D, distance: f32, smooth: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let max_d = (distance.abs() * src.width.max(src.height) as f32).clamp(1.0, 64.0);
    let inf = 1e12f32;
    let mut col_d: Vec<f32> = Vec::with_capacity(w * h);
    unsafe { col_d.set_len(w * h) };

    let col_d_p = col_d.as_mut_ptr() as usize;
    const STRIP: usize = 16;
    let n_strips = w.div_ceil(STRIP);
    parallel_for(n_strips, 1, |s0, s1| unsafe {
        let cd = col_d_p as *mut f32;
        let mut mask_buf = vec![0u8; STRIP * h];
        let mut d_buf = vec![0.0f32; STRIP * h];
        let mut scratch = vec![0i32; h];
        for s in s0..s1 {
            let x_beg = s * STRIP;
            let len = (w - x_beg).min(STRIP);
            // Row-major load of `len` contiguous columns avoids stride-`w` cache-line waste.
            for y in 0..h {
                let srow = &src.data[y * w + x_beg..y * w + x_beg + len];
                for lane in 0..len {
                    mask_buf[lane * h + y] = u8::from(srow[lane][0] < 0.5);
                }
            }
            for lane in 0..len {
                let off = lane * h;
                edt_1d_binary(&mask_buf[off..off + h], &mut d_buf[off..off + h], None, &mut scratch, inf);
            }
            // Row-major scatter writes full 64-byte cache lines into `col_d`.
            for y in 0..h {
                let drow = cd.add(y * w + x_beg);
                for lane in 0..len {
                    *drow.add(lane) = d_buf[lane * h + y];
                }
            }
        }
    });

    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let inv = 1.0 / max_d;
    let dst_p = out.data.as_mut_ptr() as usize;
    let col_d_ref = &col_d;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let mut dx = vec![0.0f32; w];
        let mut argx = vec![0usize; w];
        let mut vx = vec![0usize; w];
        let mut zx = vec![0.0f32; w + 1];
        for y in y0..y1 {
            let row = y * w;
            edt_1d(&col_d_ref[row..row + w], &mut dx, &mut argx, &mut vx, &mut zx);
            for x in 0..w {
                let v = if dx[x] >= inf * 0.5 {
                    1.0
                } else {
                    (dx[x].max(0.0).sqrt() * inv).clamp(0.0, 1.0)
                };
                *dst.add(row + x) = [v, v, v, 1.0];
            }
        }
    });
    if smooth > 0.01 {
        eval_gaussian_blur(&out, smooth * 4.0)
    } else {
        out
    }
}

/// Scharr 3x3 Height-to-Normal synthesis (OpenGL +Y tangent space in `[0, 1]^3`).
pub fn eval_height_to_normal(src: &Tex2D, strength: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.5, 0.5, 1.0, 1.0]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let st = strength * 0.25;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        #[inline(always)]
        fn normal_from_grad(dx: f32, dy: f32, st: f32) -> [f32; 4] {
            if dx == 0.0 && dy == 0.0 {
                return [0.5, 0.5, 1.0, 1.0];
            }
            let nx = -dx * st;
            let ny = -dy * st;
            let inv_len = 0.5 / (nx * nx + ny * ny + 1.0).sqrt().max(1e-6);
            [nx * inv_len + 0.5, ny * inv_len + 0.5, inv_len + 0.5, 1.0]
        }
        for y in y0..y1 {
            let ym1 = if y == 0 { h - 1 } else { y - 1 };
            let yp1 = if y + 1 >= h { 0 } else { y + 1 };
            let r_up = &src.data[ym1 * w..ym1 * w + w];
            let r_md = &src.data[y * w..y * w + w];
            let r_dn = &src.data[yp1 * w..yp1 * w + w];
            let row = y * w;
            if w == 1 {
                let (t, b) = (r_up[0][0], r_dn[0][0]);
                let dy = (3.0 * b + 10.0 * b + 3.0 * b) - (3.0 * t + 10.0 * t + 3.0 * t);
                *dst.add(row) = normal_from_grad(0.0, dy, st);
            } else {
                let last = w - 1;
                let (mut tl, mut l, mut bl) = (r_up[last][0], r_md[last][0], r_dn[last][0]);
                let (mut t, mut c, mut b) = (r_up[0][0], r_md[0][0], r_dn[0][0]);
                let mut col_prev = 3.0 * tl + 10.0 * l + 3.0 * bl;
                let mut col_cur = 3.0 * t + 10.0 * c + 3.0 * b;
                let col_first = col_cur;
                let (tr0, r0, br0) = (r_up[0][0], r_md[0][0], r_dn[0][0]);
                let _ = r0;
                for x in 0..last {
                    let (tr, r, br) = (r_up[x + 1][0], r_md[x + 1][0], r_dn[x + 1][0]);
                    let col_next = 3.0 * tr + 10.0 * r + 3.0 * br;
                    let dx = col_next - col_prev;
                    let dy = (3.0 * bl + 10.0 * b + 3.0 * br) - (3.0 * tl + 10.0 * t + 3.0 * tr);
                    *dst.add(row + x) = normal_from_grad(dx, dy, st);
                    tl = t;
                    l = c;
                    bl = b;
                    t = tr;
                    c = r;
                    b = br;
                    col_prev = col_cur;
                    col_cur = col_next;
                }
                let _ = (l, c);
                let dx = col_first - col_prev;
                let dy = (3.0 * bl + 10.0 * b + 3.0 * br0) - (3.0 * tl + 10.0 * t + 3.0 * tr0);
                *dst.add(row + last) = normal_from_grad(dx, dy, st);
            }
        }
    });
    out
}

/// Derives crisp `[0, 1]` Curvature (`0.5 = flat`, `>0.5 = convex`, `<0.5 = concave`) from a tangent normal map.
pub fn eval_curvature_from_normal(src: &Tex2D, intensity: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.5, 0.5, 0.5, 1.0]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let scale = 0.5 * intensity;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let ym1 = if y == 0 { h - 1 } else { y - 1 };
            let yp1 = if y + 1 >= h { 0 } else { y + 1 };
            let r_up = &src.data[ym1 * w..ym1 * w + w];
            let r_md = &src.data[y * w..y * w + w];
            let r_dn = &src.data[yp1 * w..yp1 * w + w];
            let row = y * w;
            if w == 1 {
                let dy = r_dn[0][1] - r_up[0][1];
                let c = (0.5 + dy * scale).clamp(0.0, 1.0);
                *dst.add(row) = [c, c, c, 1.0];
            } else {
                let last = w - 1;
                let c0 = (0.5 + ((r_md[1][0] - r_md[last][0]) + (r_dn[0][1] - r_up[0][1])) * scale).clamp(0.0, 1.0);
                *dst.add(row) = [c0, c0, c0, 1.0];
                for x in 1..last {
                    let dx = r_md[x + 1][0] - r_md[x - 1][0];
                    let dy = r_dn[x][1] - r_up[x][1];
                    let c = (0.5 + (dx + dy) * scale).clamp(0.0, 1.0);
                    *dst.add(row + x) = [c, c, c, 1.0];
                }
                let cl = (0.5 + ((r_md[0][0] - r_md[last - 1][0]) + (r_dn[last][1] - r_up[last][1])) * scale).clamp(0.0, 1.0);
                *dst.add(row + last) = [cl, cl, cl, 1.0];
            }
        }
    });
    out
}

/// 8-direction Horizon-Based Ambient Occlusion (HBAO) synthesized from a 2D heightmap!
pub fn eval_ao_from_height(src: &Tex2D, radius: f32, intensity: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [1.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let out_p = out.data.as_mut_ptr() as usize;
    let steps = (radius.ceil() as usize).clamp(2, 16);
    const DIRS: [[f32; 2]; 8] = [
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7071, 0.7071], [-0.7071, 0.7071], [0.7071, -0.7071], [-0.7071, -0.7071],
    ];
    let mut taps = [[(0i32, 0i32, 0.0f32); 16]; 8];
    let mut max_dx = 0usize;
    for (di, d) in DIRS.iter().enumerate() {
        for s in 0..steps {
            let sf = (s + 1) as f32;
            let dx_i = (d[0] * sf).round() as i32;
            let dy_i = (d[1] * sf).round() as i32;
            max_dx = max_dx.max(dx_i.unsigned_abs() as usize);
            taps[di][s] = (dx_i, dy_i, 1.0 / (sf * 0.15));
        }
    }
    // Extract compact scalar height plane once so 8*steps random reads stay 4x denser in L1/L2 cache.
    let mut heights: Vec<f32> = Vec::with_capacity(w * h);
    unsafe { heights.set_len(w * h) };
    let h_p = heights.as_mut_ptr() as usize;
    parallel_for(w * h, 4096, |s, e| unsafe {
        let dst = h_p as *mut f32;
        for i in s..e {
            *dst.add(i) = src.data[i][0];
        }
    });
    let h_ref = &heights;
    let w_pow2 = w.is_power_of_two();
    let w_mask = w.wrapping_sub(1);
    let h_pow2 = h.is_power_of_two();
    let h_mask = h.wrapping_sub(1);
    let wi = w as i32;
    let hi = h as i32;
    let mid_start = max_dx.min(w);
    let mid_end = w.saturating_sub(max_dx).max(mid_start);
    let scale = intensity * (1.0 / 8.0);
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = out_p as *mut [f32; 4];
        let wrap_x = |v: i32| if w_pow2 { (v as usize) & w_mask } else { v.rem_euclid(wi) as usize };
        let wrap_y = |v: i32| if h_pow2 { (v as usize) & h_mask } else { v.rem_euclid(hi) as usize };
        let mut row_taps = [[(0i32, 0usize, 0.0f32); 16]; 8];
        for y in y0..y1 {
            let iy = y as i32;
            let row = y * w;
            for di in 0..8 {
                for s in 0..steps {
                    let (dx_i, dy_i, inv_dist) = taps[di][s];
                    row_taps[di][s] = (dx_i, wrap_y(iy + dy_i) * w, inv_dist);
                }
            }
            for x in 0..mid_start {
                let ix = x as i32;
                let h0 = h_ref[row + x];
                let mut occ = 0.0f32;
                for dir_taps in &row_taps {
                    let mut max_slope = 0.0f32;
                    for &(dx_i, ry, inv_dist) in &dir_taps[..steps] {
                        let slope = (h_ref[ry + wrap_x(ix + dx_i)] - h0) * inv_dist;
                        if slope > max_slope { max_slope = slope; }
                    }
                    if max_slope > 0.0 {
                        occ += (max_slope / (1.0 + max_slope * max_slope).sqrt()).clamp(0.0, 1.0);
                    }
                }
                let ao = (1.0 - occ * scale).clamp(0.0, 1.0);
                *dst.add(row + x) = [ao, ao, ao, 1.0];
            }
            for x in mid_start..mid_end {
                let h0 = h_ref[row + x];
                let mut occ = 0.0f32;
                for dir_taps in &row_taps {
                    let mut max_slope = 0.0f32;
                    for &(dx_i, ry, inv_dist) in &dir_taps[..steps] {
                        let sx = (x as isize + dx_i as isize) as usize;
                        let slope = (h_ref[ry + sx] - h0) * inv_dist;
                        if slope > max_slope { max_slope = slope; }
                    }
                    if max_slope > 0.0 {
                        occ += (max_slope / (1.0 + max_slope * max_slope).sqrt()).clamp(0.0, 1.0);
                    }
                }
                let ao = (1.0 - occ * scale).clamp(0.0, 1.0);
                *dst.add(row + x) = [ao, ao, ao, 1.0];
            }
            for x in mid_end..w {
                let ix = x as i32;
                let h0 = h_ref[row + x];
                let mut occ = 0.0f32;
                for dir_taps in &row_taps {
                    let mut max_slope = 0.0f32;
                    for &(dx_i, ry, inv_dist) in &dir_taps[..steps] {
                        let slope = (h_ref[ry + wrap_x(ix + dx_i)] - h0) * inv_dist;
                        if slope > max_slope { max_slope = slope; }
                    }
                    if max_slope > 0.0 {
                        occ += (max_slope / (1.0 + max_slope * max_slope).sqrt()).clamp(0.0, 1.0);
                    }
                }
                let ao = (1.0 - occ * scale).clamp(0.0, 1.0);
                *dst.add(row + x) = [ao, ao, ao, 1.0];
            }
        }
    });
    out
}

pub fn eval_invert(src: &Tex2D) -> Tex2D {
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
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
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = eval_gaussian_blur(src, 1.5);
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let slot = dst.add(i);
            let b = *slot;
            *slot = [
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
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let st = steps.max(2) as f32 - 1.0;
    let inv_st = 1.0 / st;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            *dst.add(i) = [
                ((c[0] * st).round() * inv_st).clamp(0.0, 1.0),
                ((c[1] * st).round() * inv_st).clamp(0.0, 1.0),
                ((c[2] * st).round() * inv_st).clamp(0.0, 1.0),
                c[3],
            ];
        }
    });
    out
}

#[inline(always)]
fn eval_math_binary<F: Fn(f32, f32) -> f32 + Sync>(a: &Tex2D, b: Option<&Tex2D>, scalar: f32, dst_p: usize, apply: F) {
    let n = a.data.len();
    if let Some(tb) = b {
        parallel_for(n, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let ca = a.data[i];
                let cb = tb.data[i];
                *dst.add(i) = [apply(ca[0], cb[0]), apply(ca[1], cb[1]), apply(ca[2], cb[2]), ca[3]];
            }
        });
    } else {
        parallel_for(n, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let ca = a.data[i];
                *dst.add(i) = [apply(ca[0], scalar), apply(ca[1], scalar), apply(ca[2], scalar), ca[3]];
            }
        });
    }
}

pub fn eval_math_op(a: &Tex2D, b: Option<&Tex2D>, op: GraphMathOp, scalar: f32) -> Tex2D {
    let n = a.data.len();
    if n != (a.width as usize) * (a.height as usize) {
        return Tex2D::new(a.width, a.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(a.width, a.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    match op {
        GraphMathOp::Add => eval_math_binary(a, b, scalar, dst_p, |x, y| x + y),
        GraphMathOp::Subtract => eval_math_binary(a, b, scalar, dst_p, |x, y| x - y),
        GraphMathOp::Multiply => eval_math_binary(a, b, scalar, dst_p, |x, y| x * y),
        GraphMathOp::Divide => eval_math_binary(a, b, scalar, dst_p, |x, y| x / y.max(1e-5)),
        GraphMathOp::Power => eval_math_binary(a, b, scalar, dst_p, |x, y| x.max(0.0).powf(y.max(1e-4))),
        GraphMathOp::Min => eval_math_binary(a, b, scalar, dst_p, |x, y| x.min(y)),
        GraphMathOp::Max => eval_math_binary(a, b, scalar, dst_p, |x, y| x.max(y)),
        GraphMathOp::Clamp01 => {
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let ca = a.data[i];
                    *dst.add(i) = [ca[0].clamp(0.0, 1.0), ca[1].clamp(0.0, 1.0), ca[2].clamp(0.0, 1.0), ca[3]];
                }
            });
        }
    }
    out
}

pub fn eval_channel_split(src: &Tex2D, channel: u8) -> Tex2D {
    let ch = (channel as usize).min(3);
    combine_pixels(src, |i| {
        let v = src.data[i][ch];
        [v, v, v, 1.0]
    })
}

pub fn eval_rgba_merge(r: &Tex2D, g: &Tex2D, b: &Tex2D, a: Option<&Tex2D>) -> Tex2D {
    combine_pixels(r, |i| [
        r.data[i][0],
        g.data[i][0],
        b.data[i][0],
        a.map(|ta| ta.data[i][0]).unwrap_or(1.0),
    ])
}

/// Fast dirty-rect Scharr 3x3 Height-to-Normal update writing directly into `dst` on `[x0..x1, y0..y1]`!
pub fn eval_height_to_normal_rect(src: &Tex2D, dst: &mut Tex2D, rect: [u32; 4], strength: f32) {
    let [x0, y0, x1, y1] = rect;
    if x0 >= x1 || y0 >= y1 { return; }
    let w = src.width as usize;
    let h = src.height as usize;
    let rows = (y1 - y0) as usize;
    let dirty_px = rows * (x1 - x0) as usize;
    let dst_p = dst.data.as_mut_ptr() as usize;
    let src_data = &src.data;
    let st = strength * 0.25;
    let x0u = x0 as usize;
    let x1u = x1 as usize;
    let run_rows = |r0: usize, r1: usize| unsafe {
        let dptr = dst_p as *mut [f32; 4];
        #[inline(always)]
        fn normal_from_grad(dx: f32, dy: f32, st: f32) -> [f32; 4] {
            if dx == 0.0 && dy == 0.0 {
                return [0.5, 0.5, 1.0, 1.0];
            }
            let nx = -dx * st;
            let ny = -dy * st;
            let inv_len = 0.5 / (nx * nx + ny * ny + 1.0).sqrt().max(1e-6);
            [nx * inv_len + 0.5, ny * inv_len + 0.5, inv_len + 0.5, 1.0]
        }
        let inner_end = x1u.min(w.saturating_sub(1));
        for ry in r0..r1 {
            let y = y0 as usize + ry;
            let ym1 = if y == 0 { h - 1 } else { y - 1 };
            let yp1 = if y + 1 >= h { 0 } else { y + 1 };
            let r_up = &src_data[ym1 * w..ym1 * w + w];
            let r_md = &src_data[y * w..y * w + w];
            let r_dn = &src_data[yp1 * w..yp1 * w + w];
            let row = y * w;
            let xl0 = if x0u == 0 { w - 1 } else { x0u - 1 };
            let (mut tl, mut l, mut bl) = (r_up[xl0][0], r_md[xl0][0], r_dn[xl0][0]);
            let (mut t, mut c, mut b) = (r_up[x0u][0], r_md[x0u][0], r_dn[x0u][0]);
            let mut col_prev = 3.0 * tl + 10.0 * l + 3.0 * bl;
            let mut col_cur = 3.0 * t + 10.0 * c + 3.0 * b;
            for x in x0u..inner_end {
                let (tr, r, br) = (r_up[x + 1][0], r_md[x + 1][0], r_dn[x + 1][0]);
                let col_next = 3.0 * tr + 10.0 * r + 3.0 * br;
                let dx = col_next - col_prev;
                let dy = (3.0 * bl + 10.0 * b + 3.0 * br) - (3.0 * tl + 10.0 * t + 3.0 * tr);
                *dptr.add(row + x) = normal_from_grad(dx, dy, st);
                tl = t;
                l = c;
                bl = b;
                t = tr;
                c = r;
                b = br;
                col_prev = col_cur;
                col_cur = col_next;
            }
            if x1u == w && x0u < w {
                let last = w - 1;
                let (tr, r, br) = (r_up[0][0], r_md[0][0], r_dn[0][0]);
                let col_next = 3.0 * tr + 10.0 * r + 3.0 * br;
                let dx = col_next - col_prev;
                let dy = (3.0 * bl + 10.0 * b + 3.0 * br) - (3.0 * tl + 10.0 * t + 3.0 * tr);
                *dptr.add(row + last) = normal_from_grad(dx, dy, st);
            }
            let _ = (l, c, col_cur);
        }
    };
    if dirty_px >= 4_096 {
        parallel_for(rows, 8, run_rows);
    } else {
        run_rows(0, rows);
    }
}

/// Fused zero-division Scharr 3x3 Height-to-Normal + RNM blend directly into `dst_normal` over `rects`
/// in ONE pass (skips flat-height texels with zero `sqrt`/write and avoids `scratch_height_nrm` DRAM traffic!).
pub fn eval_height_to_normal_and_blend_rnm_rects(src: &Tex2D, dst_normal: &mut Tex2D, rects: &[[u32; 4]], strength: f32) {
    eval_height_to_normal_and_blend_rnm_rects_masked(src, dst_normal, rects, strength, None);
}

/// Texels that [`shade_slopes`] shades at once.
const SLOPE_SPAN: usize = 64;

/// Bends normals by the slope of the heights in the rows above, at and below them, which start one texel earlier.
fn shade_slopes<const N: usize>(near: &[[f32; SLOPE_SPAN + 2]; 3], shown: &[bool; SLOPE_SPAN], strength: f32, normals: &mut [[f32; N]]) {
    let len = normals.len().min(SLOPE_SPAN);
    if len == 0 {
        return;
    }
    let [above, at, below] = near;
    let mut dxs = [0.0f32; SLOPE_SPAN];
    let mut dys = [0.0f32; SLOPE_SPAN];
    let mut sloped_mask = [false; SLOPE_SPAN];
    let mut any_sloped = false;
    let mut all_gentle = true;
    for s in 0..len {
        let (l, m, r) = (s, s + 1, s + 2);
        let dx = (3.0 * above[r] + 10.0 * at[r] + 3.0 * below[r]) - (3.0 * above[l] + 10.0 * at[l] + 3.0 * below[l]);
        let dy = (3.0 * below[l] + 10.0 * below[m] + 3.0 * below[r]) - (3.0 * above[l] + 10.0 * above[m] + 3.0 * above[r]);
        dxs[s] = dx;
        dys[s] = dy;
        let sl = shown[s] & ((dx.abs() > 1e-7) | (dy.abs() > 1e-7));
        sloped_mask[s] = sl;
        any_sloped |= sl;
        let (nx, ny) = (-dx * strength, -dy * strength);
        all_gentle &= nx * nx + ny * ny <= 398.0;
    }
    if !any_sloped {
        return;
    }
    let mut base = [[0.0f32; SLOPE_SPAN]; 3];
    let mut all_flat_base = true;
    for s in 0..len {
        let normal = &normals[s];
        let (bx, by, bz) = (normal[0], normal[1], normal[2]);
        base[0][s] = bx;
        base[1][s] = by;
        base[2][s] = bz;
        all_flat_base &= ((bx - 0.5).abs() <= 1e-6) & ((by - 0.5).abs() <= 1e-6) & ((bz - 1.0).abs() <= 1e-6);
    }
    let mut out = base;
    if all_flat_base && all_gentle {
        for s in 0..len {
            let (nx, ny) = (-dxs[s] * strength, -dys[s] * strength);
            let inv_len = 1.0 / (nx * nx + ny * ny + 1.0).sqrt().max(1e-6);
            let half = 0.5 * inv_len;
            let slope = [nx * half + 0.5, ny * half + 0.5, half + 0.5];
            let sl = sloped_mask[s];
            for k in 0..3 {
                out[k][s] = if sl { slope[k] } else { base[k][s] };
            }
        }
    } else {
        for s in 0..len {
            let sloped = sloped_mask[s];
            let (nx, ny) = (-dxs[s] * strength, -dys[s] * strength);
            let inv_len = 1.0 / (nx * nx + ny * ny + 1.0).sqrt().max(1e-6);
            let [bx, by, bz] = [base[0][s], base[1][s], base[2][s]];
            // On a flat normal the blend below gives the slope itself.
            let flat = (inv_len >= 0.05) & ((bx - 0.5).abs() <= 1e-6) & ((by - 0.5).abs() <= 1e-6) & ((bz - 1.0).abs() <= 1e-6);
            let half = 0.5 * inv_len;
            let slope = [nx * half + 0.5, ny * half + 0.5, half + 0.5];
            // Reoriented normal mapping.
            let (ux, uy, uz) = (-nx * inv_len, -ny * inv_len, inv_len);
            let (tx, ty, tz) = (bx * 2.0 - 1.0, by * 2.0 - 1.0, (bz * 2.0 - 1.0) + 1.0);
            let scale = (tx * ux + ty * uy + tz * uz) * (1.0 / tz.max(1e-5));
            let (rx, ry, rz) = (tx * scale - ux, ty * scale - uy, (tz * scale - uz).max(0.05));
            let inv_rl = 0.5 / (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
            let bent = [rx * inv_rl + 0.5, ry * inv_rl + 0.5, rz * inv_rl + 0.5];
            for k in 0..3 {
                let shaded = if flat { slope[k] } else { bent[k] };
                out[k][s] = if sloped { shaded } else { base[k][s] };
            }
        }
    }
    for s in 0..len {
        normals[s][0] = out[0][s];
        normals[s][1] = out[1][s];
        normals[s][2] = out[2][s];
    }
}

/// Masked variant of `eval_height_to_normal_and_blend_rnm_rects`: when `inside_mask` (`len == w * h`) is
/// provided, skips non-island pixels (`inside_mask[i] == 0`, i.e. UV gutters overwritten by post-pad and empty
/// background beyond gutters that would otherwise synthesize spurious normal cliffs from pre-padded gutter height).
pub fn eval_height_to_normal_and_blend_rnm_rects_masked<const H: usize, const N: usize>(
    src: &Texture<H>,
    dst_normal: &mut Texture<N>,
    rects: &[[u32; 4]],
    strength: f32,
    inside_mask: Option<&[u8]>,
) {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || rects.is_empty() {
        return;
    }
    let src_data = &src.data;
    let dst_p = dst_normal.data.as_mut_ptr() as usize;
    let st = strength * 0.25;
    let total_rows: usize = rects.iter().map(|r| (r[3] - r[1]) as usize).sum();
    let total_px: usize = rects.iter().map(|r| ((r[2] - r[0]) as usize) * ((r[3] - r[1]) as usize)).sum();
    if total_px == 0 {
        return;
    }

    let mask = inside_mask.filter(|m| m.len() == w * h);
    let process_row = |y: usize, x0: usize, x1: usize, dptr: *mut [f32; N]| {
        let row = |y: usize| &src_data[y * w..(y + 1) * w];
        let rows = [row(if y == 0 { h - 1 } else { y - 1 }), row(y), row(if y + 1 >= h { 0 } else { y + 1 })];
        for from in (x0..x1).step_by(SLOPE_SPAN) {
            let len = (x1 - from).min(SLOPE_SPAN);
            let mut shown = [true; SLOPE_SPAN];
            if let Some(mask) = mask {
                let mut any_shown = false;
                for (s, &inside) in mask[y * w + from..][..len].iter().enumerate() {
                    let is_in = inside != 0;
                    shown[s] = is_in;
                    any_shown |= is_in;
                }
                if !any_shown {
                    continue;
                }
            }
            // The heights around the run. The texture repeats.
            let near = rows.map(|row| {
                let mut near = [0.0; SLOPE_SPAN + 2];
                near[0] = row[if from == 0 { w - 1 } else { from - 1 }][0];
                near[1..=len].iter_mut().zip(&row[from..from + len]).for_each(|(near, px)| *near = px[0]);
                near[len + 1] = row[if from + len >= w { 0 } else { from + len }][0];
                near
            });
            // SAFETY: the run lies within the normals, and each row of a rectangle is given to one thread.
            let normals = unsafe { std::slice::from_raw_parts_mut(dptr.add(y * w + from), len) };
            shade_slopes(&near, &shown, st, normals);
        }
    };

    if total_px >= 4_096 {
        let mut prefix: Vec<(usize, usize, [u32; 4])> = Vec::with_capacity(rects.len());
        let mut acc = 0usize;
        for &rect in rects {
            let r = (rect[3] - rect[1]) as usize;
            if r > 0 {
                prefix.push((acc, acc + r, rect));
                acc += r;
            }
        }
        parallel_for(total_rows, 8, |g0, g1| {
            let dptr = dst_p as *mut [f32; N];
            for &(s, e, rect) in &prefix {
                let lo = g0.max(s);
                let hi = g1.min(e);
                if lo < hi {
                    let x0 = rect[0] as usize;
                    let x1 = rect[2] as usize;
                    for gi in lo..hi {
                        let y = rect[1] as usize + (gi - s);
                        process_row(y, x0, x1, dptr);
                    }
                }
            }
        });
    } else {
        let dptr = dst_p as *mut [f32; N];
        for &rect in rects {
            let x0 = rect[0] as usize;
            let x1 = rect[2] as usize;
            for y in (rect[1] as usize)..(rect[3] as usize) {
                process_row(y, x0, x1, dptr);
            }
        }
    }
}

// ============================================================================
// Complete Substance Designer Atomic Extensions:
// FloodFill Family, Exact 2D EDT Distance, TileSampler, EdgeDetect,
// NonUniformBlur, MultiDirectionalWarp, Curve, ColorToMask, AutoLevels, PixelProcessor
// ============================================================================

/// Substance Designer **Flood Fill**: O(W*H) union-find connected-component labeling encoding
/// `[bbox_min_u, bbox_min_v, bbox_w, island_id_f32]` for every foreground pixel (`alpha = 1`),
/// and `[0, 0, 0, 0]` for background!
pub fn eval_flood_fill(src: &Tex2D, threshold: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    let n = w * h;
    let mut parent = vec![u32::MAX; n];
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            let gp = p[x as usize];
            p[x as usize] = p[gp as usize];
            x = gp;
        }
        x
    }
    fn union(p: &mut [u32], a: u32, b: u32) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb { p[rb as usize] = ra; }
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if src.data[idx][0] >= threshold {
                parent[idx] = idx as u32;
                if x > 0 && parent[idx - 1] != u32::MAX {
                    union(&mut parent, idx as u32, (idx - 1) as u32);
                }
                if y > 0 && parent[idx - w] != u32::MAX {
                    union(&mut parent, idx as u32, (idx - w) as u32);
                }
            }
        }
    }
    // Compute per-island bounding box + compact island ID using O(1) flat root table (zero HashMap lookups).
    struct BBox { min_x: usize, min_y: usize, max_x: usize, max_y: usize }
    let mut root_to_id = vec![0u32; n];
    let mut bboxes: Vec<BBox> = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if parent[idx] == u32::MAX { continue; }
            let r = find(&mut parent, idx as u32);
            parent[idx] = r;
            let slot = root_to_id[r as usize];
            if slot == 0 {
                let id = bboxes.len() as u32 + 1;
                root_to_id[r as usize] = id;
                bboxes.push(BBox { min_x: x, min_y: y, max_x: x, max_y: y });
            } else {
                let b = &mut bboxes[(slot - 1) as usize];
                b.min_x = b.min_x.min(x);
                b.min_y = b.min_y.min(y);
                b.max_x = b.max_x.max(x);
                b.max_y = b.max_y.max(y);
            }
        }
    }
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let encoded: Vec<[f32; 4]> = bboxes
        .iter()
        .enumerate()
        .map(|(i, bb)| {
            let bw = ((bb.max_x - bb.min_x + 1) as f32 * inv_w).max(inv_w);
            let bh = ((bb.max_y - bb.min_y + 1) as f32 * inv_h).max(inv_h);
            [bb.min_x as f32 * inv_w, bb.min_y as f32 * inv_h, bw.max(bh), (i + 1) as f32]
        })
        .collect();
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let parent_ref = &parent;
    let root_id_ref = &root_to_id;
    let enc_ref = &encoded;
    parallel_for(n, 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let r = parent_ref[i];
            *dst.add(i) = if r != u32::MAX {
                let id = root_id_ref[r as usize];
                enc_ref[(id - 1) as usize]
            } else {
                [0.0, 0.0, 0.0, 0.0]
            };
        }
    });
    out
}

pub fn eval_flood_fill_random(ff: &Tex2D, seed: u32, color: bool) -> Tex2D {
    combine_pixels(ff, |i| {
        let id = ff.data[i][3] as i32;
        if id <= 0 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        if color {
            [hash2_f32(id, 1, seed), hash2_f32(id, 2, seed), hash2_f32(id, 3, seed), 1.0]
        } else {
            let v = hash2_f32(id, 0, seed);
            [v, v, v, 1.0]
        }
    })
}

pub fn eval_flood_fill_gradient(ff: &Tex2D, angle_rad: f32, angle_random: f32, seed: u32) -> Tex2D {
    let w = ff.width as usize;
    let h = ff.height as usize;
    if w == 0 || h == 0 || ff.data.len() != w * h {
        return Tex2D::new_gray(ff.width, ff.height, 0.0);
    }
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let rand_clamped = angle_random.clamp(0.0, 1.0);
    let (base_sin, base_cos) = angle_rad.sin_cos();
    let mut out = unsafe { Tex2D::new_uninit(ff.width, ff.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        if rand_clamped == 0.0 {
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * w;
                for x in 0..w {
                    let idx = row + x;
                    let px = ff.data[idx];
                    let id = px[3] as i32;
                    if id <= 0 {
                        *dst.add(idx) = [0.0, 0.0, 0.0, 1.0];
                        continue;
                    }
                    let u = (x as f32 + 0.5) * inv_w;
                    let inv_sz = 1.0 / px[2].max(1e-4);
                    let lu = ((u - px[0]) * inv_sz - 0.5).clamp(-0.5, 0.5);
                    let lv = ((v - px[1]) * inv_sz - 0.5).clamp(-0.5, 0.5);
                    let g = (lu * base_cos + lv * base_sin + 0.5).clamp(0.0, 1.0);
                    *dst.add(idx) = [g, g, g, 1.0];
                }
            }
        } else {
            let mut last_id = i32::MIN;
            let mut last_sa = base_sin;
            let mut last_ca = base_cos;
            for y in y0..y1 {
                let v = (y as f32 + 0.5) * inv_h;
                let row = y * w;
                for x in 0..w {
                    let idx = row + x;
                    let px = ff.data[idx];
                    let id = px[3] as i32;
                    if id <= 0 {
                        *dst.add(idx) = [0.0, 0.0, 0.0, 1.0];
                        continue;
                    }
                    if id != last_id {
                        last_id = id;
                        let ang = angle_rad + (hash2_f32(id, 5, seed) - 0.5) * std::f32::consts::TAU * rand_clamped;
                        (last_sa, last_ca) = ang.sin_cos();
                    }
                    let u = (x as f32 + 0.5) * inv_w;
                    let inv_sz = 1.0 / px[2].max(1e-4);
                    let lu = ((u - px[0]) * inv_sz - 0.5).clamp(-0.5, 0.5);
                    let lv = ((v - px[1]) * inv_sz - 0.5).clamp(-0.5, 0.5);
                    let g = (lu * last_ca + lv * last_sa + 0.5).clamp(0.0, 1.0);
                    *dst.add(idx) = [g, g, g, 1.0];
                }
            }
        }
    });
    out
}

pub fn eval_flood_fill_bbox_size(ff: &Tex2D) -> Tex2D {
    combine_pixels(ff, |i| {
        let px = ff.data[i];
        if px[3] > 0.0 {
            let s = px[2].clamp(0.0, 1.0);
            [s, s, s, 1.0]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    })
}

pub fn eval_flood_fill_position(ff: &Tex2D) -> Tex2D {
    combine_pixels(ff, |i| {
        let px = ff.data[i];
        if px[3] > 0.0 {
            let half = px[2] * 0.5;
            [(px[0] + half).clamp(0.0, 1.0), (px[1] + half).clamp(0.0, 1.0), 0.0, 1.0]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    })
}

/// Division-free exact 1D squared Euclidean Distance Transform for binary `{0, inf}` inputs
/// (matches `edt_1d` bit-for-bit including left tie-breaking on `arg`).
fn edt_1d_binary(seeds: &[u8], d: &mut [f32], mut arg: Option<&mut [u32]>, dists_i: &mut [i32], inf: f32) {
    let n = seeds.len();
    if n == 0 {
        return;
    }
    let mut last_seed: i32 = -1;
    for y in 0..n {
        if seeds[y] != 0 {
            last_seed = y as i32;
            dists_i[y] = 0;
            if let Some(a) = arg.as_deref_mut() {
                a[y] = y as u32;
            }
        } else if last_seed >= 0 {
            dists_i[y] = y as i32 - last_seed;
            if let Some(a) = arg.as_deref_mut() {
                a[y] = last_seed as u32;
            }
        } else {
            dists_i[y] = i32::MAX;
        }
    }
    if last_seed < 0 {
        d.fill(inf);
        if let Some(a) = arg {
            a.fill(0);
        }
        return;
    }
    let mut next_seed: i32 = -1;
    for y in (0..n).rev() {
        if seeds[y] != 0 {
            next_seed = y as i32;
            d[y] = 0.0;
        } else {
            let mut best = dists_i[y];
            if next_seed >= 0 {
                let right = next_seed - y as i32;
                if right < best {
                    best = right;
                    if let Some(a) = arg.as_deref_mut() {
                        a[y] = next_seed as u32;
                    }
                }
            }
            d[y] = (best as f32) * (best as f32);
        }
    }
}

/// Exact O(W*H) 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher 1D parabola envelope)!
fn edt_1d(f: &[f32], d: &mut [f32], arg: &mut [usize], v: &mut [usize], z: &mut [f32]) {
    const INF_CUTOFF: f32 = 1e11;
    let n = f.len();
    let Some(first) = f.iter().position(|&val| val < INF_CUTOFF) else {
        d.fill(if n > 0 { f[0] } else { 0.0 });
        arg.fill(0);
        return;
    };
    let mut k = 0usize;
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in (first + 1)..n {
        let fq = f[q];
        if fq >= INF_CUTOFF {
            continue;
        }
        let fq_q2 = fq + (q * q) as f32;
        loop {
            let r = v[k];
            let s = (fq_q2 - (f[r] + (r * r) as f32)) / (2.0 * (q as f32 - r as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let vk = v[k];
        let dq = q as f32 - vk as f32;
        d[q] = dq * dq + f[vk];
        arg[q] = vk;
    }
}

/// Substance Designer **Distance** Node: exact parallel O(W*H) Euclidean distance falloff OR nearest-source Voronoi fill!
pub fn eval_distance(mask: &Tex2D, source: Option<&Tex2D>, max_distance: f32, combine_source: bool) -> Tex2D {
    let w = mask.width as usize;
    let h = mask.height as usize;
    if w == 0 || h == 0 || mask.data.len() != w * h {
        return Tex2D::new(mask.width, mask.height, [0.0, 0.0, 0.0, 1.0]);
    }
    let inf = 1e12f32;
    let has_source = source.is_some();
    let mut col_d: Vec<f32> = Vec::with_capacity(w * h);
    // SAFETY: `f32` is `Copy`; Pass 1 initializes every index `0..w * h` before Pass 2 reads it.
    unsafe { col_d.set_len(w * h) };
    let mut col_y: Vec<u32> = if has_source {
        let mut v = Vec::with_capacity(w * h);
        // SAFETY: `u32` is `Copy`; Pass 1 initializes every index `0..w * h` when `has_source` is true.
        unsafe { v.set_len(w * h) };
        v
    } else {
        Vec::new()
    };

    // Pass 1: Parallel 16-column strip-transposed division-free binary 1D EDT (cache-line friendly).
    let col_d_p = col_d.as_mut_ptr() as usize;
    let col_y_p = col_y.as_mut_ptr() as usize;
    const STRIP: usize = 16;
    let n_strips = w.div_ceil(STRIP);
    parallel_for(n_strips, 1, |s0, s1| unsafe {
        let cd = col_d_p as *mut f32;
        let cy = col_y_p as *mut u32;
        let mut mask_buf = vec![0u8; STRIP * h];
        let mut d_buf = vec![0.0f32; STRIP * h];
        let mut arg_buf = if has_source { vec![0u32; STRIP * h] } else { Vec::new() };
        let mut scratch = vec![0i32; h];
        for s in s0..s1 {
            let x_beg = s * STRIP;
            let len = (w - x_beg).min(STRIP);
            for y in 0..h {
                let srow = &mask.data[y * w + x_beg..y * w + x_beg + len];
                for lane in 0..len {
                    mask_buf[lane * h + y] = u8::from(srow[lane][0] >= 0.5);
                }
            }
            for lane in 0..len {
                let off = lane * h;
                if has_source {
                    edt_1d_binary(
                        &mask_buf[off..off + h],
                        &mut d_buf[off..off + h],
                        Some(&mut arg_buf[off..off + h]),
                        &mut scratch,
                        inf,
                    );
                } else {
                    edt_1d_binary(&mask_buf[off..off + h], &mut d_buf[off..off + h], None, &mut scratch, inf);
                }
            }
            if has_source {
                for y in 0..h {
                    let row_off = y * w + x_beg;
                    let drow = cd.add(row_off);
                    let yrow = cy.add(row_off);
                    for lane in 0..len {
                        *drow.add(lane) = d_buf[lane * h + y];
                        *yrow.add(lane) = arg_buf[lane * h + y];
                    }
                }
            } else {
                for y in 0..h {
                    let drow = cd.add(y * w + x_beg);
                    for lane in 0..len {
                        *drow.add(lane) = d_buf[lane * h + y];
                    }
                }
            }
        }
    });

    // Pass 2: Parallel 1D EDT along every row (disjoint row slices).
    let mut out = unsafe { Tex2D::new_uninit(mask.width, mask.height) };
    let max_d_px = (max_distance.clamp(0.005, 1.0) * w.max(h) as f32).max(1.0);
    let inv_max = 1.0 / max_d_px;
    let dst_p = out.data.as_mut_ptr() as usize;
    let col_d_ref = &col_d;
    let col_y_ref = &col_y;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let mut dx = vec![0.0f32; w];
        let mut argx = vec![0usize; w];
        let mut vx = vec![0usize; w];
        let mut zx = vec![0.0f32; w + 1];
        for y in y0..y1 {
            let row = y * w;
            edt_1d(&col_d_ref[row..row + w], &mut dx, &mut argx, &mut vx, &mut zx);
            for x in 0..w {
                if dx[x] >= inf * 0.5 {
                    *dst.add(row + x) = [0.0, 0.0, 0.0, 1.0];
                    continue;
                }
                let dist = dx[x].max(0.0).sqrt();
                let falloff = (1.0 - dist * inv_max).clamp(0.0, 1.0);
                *dst.add(row + x) = if let Some(src) = source {
                    let sw = src.width as usize;
                    let sh = src.height as usize;
                    let nx = argx[x].min(sw.saturating_sub(1));
                    let ny = (col_y_ref[row + argx[x]] as usize).min(sh.saturating_sub(1));
                    let sc = src.data.get(ny * sw + nx).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
                    if combine_source {
                        [sc[0] * falloff, sc[1] * falloff, sc[2] * falloff, 1.0]
                    } else if dist <= max_d_px {
                        sc
                    } else {
                        [0.0, 0.0, 0.0, 1.0]
                    }
                } else {
                    [falloff, falloff, falloff, 1.0]
                };
            }
        }
    });
    out
}

/// Substance Designer **Tile Sampler**: scatters `pattern` across a `cols x rows` grid driven by
/// optional `scale_map`, `rotation_map`, `mask_map`, and `color_map`!
#[allow(clippy::too_many_arguments)]
pub fn eval_tile_sampler(
    w: u32,
    h: u32,
    pattern: &Tex2D,
    cols: u32,
    rows: u32,
    scale: f32,
    scale_random: f32,
    rotation_random: f32,
    pos_random: f32,
    scale_map: Option<&Tex2D>,
    rotation_map: Option<&Tex2D>,
    mask_map: Option<&Tex2D>,
    color_map: Option<&Tex2D>,
    seed: u32,
) -> Tex2D {
    let w_us = w as usize;
    let h_us = h as usize;
    if w_us == 0 || h_us == 0 {
        return Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0]);
    }
    let nx = cols.max(1);
    let ny = rows.max(1);
    let wu = w as i32;
    let hu = h as i32;
    let cell_w = w as f32 / nx as f32;
    let cell_h = h as f32 / ny as f32;
    let w_pow2 = w_us.is_power_of_two();
    let h_pow2 = h_us.is_power_of_two();
    let w_mask = w_us.wrapping_sub(1);
    let h_mask = h_us.wrapping_sub(1);

    struct TileStamp {
        cx: f32,
        cy: f32,
        ca: f32,
        sa: f32,
        half_w: f32,
        inv_hw: f32,
        inv_hh: f32,
        ix0: i32,
        iy0: i32,
        rad: i32,
        tint: [f32; 4],
    }

    let mut tiles = Vec::with_capacity((nx as usize).saturating_mul(ny as usize));
    for ry in 0..ny as i32 {
        for rx in 0..nx as i32 {
            let cu = (rx as f32 + 0.5) / nx as f32;
            let cv = (ry as f32 + 0.5) / ny as f32;
            if let Some(mm) = mask_map {
                if mm.sample_gray_wrap(cu, cv) < hash2_f32(rx, ry, seed.wrapping_add(7)) {
                    continue;
                }
            }
            let s_map = scale_map.map(|m| m.sample_gray_wrap(cu, cv)).unwrap_or(1.0);
            let s_rand = 1.0 - scale_random.clamp(0.0, 0.9) * hash2_f32(rx, ry, seed.wrapping_add(13));
            let eff_scale = (scale * s_map * s_rand).clamp(0.05, 4.0);
            let rot_map = rotation_map.map(|m| m.sample_gray_wrap(cu, cv) * std::f32::consts::TAU).unwrap_or(0.0);
            let rot = rot_map + (hash2_f32(rx, ry, seed.wrapping_add(29)) - 0.5) * std::f32::consts::TAU * rotation_random;
            let (sa, ca) = (-rot).sin_cos();
            let jx = (hash2_f32(rx, ry, seed.wrapping_add(43)) - 0.5) * pos_random * cell_w;
            let jy = (hash2_f32(rx, ry, seed.wrapping_add(59)) - 0.5) * pos_random * cell_h;
            let cx = (rx as f32 + 0.5) * cell_w + jx;
            let cy = (ry as f32 + 0.5) * cell_h + jy;
            let half_w = cell_w * 0.5 * eff_scale;
            let half_h = cell_h * 0.5 * eff_scale;
            let rad = half_w.hypot(half_h).ceil() as i32;
            let tint = color_map.map(|cm| cm.sample_wrap(cu, cv)).unwrap_or([1.0, 1.0, 1.0, 1.0]);
            tiles.push(TileStamp {
                cx,
                cy,
                ca,
                sa,
                half_w: half_w.max(1e-4),
                inv_hw: 1.0 / half_w.max(1e-4),
                inv_hh: 1.0 / half_h.max(1e-4),
                ix0: cx.floor() as i32,
                iy0: cy.floor() as i32,
                rad,
                tint,
            });
        }
    }

    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let tiles_ref = &tiles;
    parallel_for(h_us, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let band_start = y0 * w_us;
        let band_len = (y1 - y0) * w_us;
        std::slice::from_raw_parts_mut(dst.add(band_start), band_len).fill([0.0, 0.0, 0.0, 1.0]);
        let wrap_y = |gy: i32| -> usize {
            if h_pow2 { (gy as usize) & h_mask } else { gy.rem_euclid(hu) as usize }
        };
        for t in tiles_ref {
            if (2 * t.rad + 1) < hu {
                let wy_lo = wrap_y(t.iy0 - t.rad);
                let wy_hi = wrap_y(t.iy0 + t.rad);
                if wy_lo <= wy_hi {
                    if wy_hi < y0 || wy_lo >= y1 {
                        continue;
                    }
                } else if wy_hi < y0 && wy_lo >= y1 {
                    continue;
                }
            }
            let gx_min_bound = t.ix0 - t.rad;
            let gx_max_bound = t.ix0 + t.rad;
            for oy in -t.rad..=t.rad {
                let gy = t.iy0 + oy;
                let wy = wrap_y(gy);
                if wy < y0 || wy >= y1 {
                    continue;
                }
                let dy = (gy as f32 + 0.5 - t.cy) * t.inv_hh;
                let neg_dy_sa = -dy * t.sa;
                let dy_ca = dy * t.ca;
                // Clip horizontal scan to the conservative X span where both `pu` and `pv` lie in `[0, 1]`.
                let mut dx_lo = f32::NEG_INFINITY;
                let mut dx_hi = f32::INFINITY;
                if t.ca.abs() > 1e-6 {
                    let inv_ca = 1.0 / t.ca;
                    let a = (-1.0 - neg_dy_sa) * inv_ca;
                    let b = (1.0 - neg_dy_sa) * inv_ca;
                    dx_lo = dx_lo.max(a.min(b));
                    dx_hi = dx_hi.min(a.max(b));
                } else if neg_dy_sa.abs() > 1.0001 {
                    continue;
                }
                if t.sa.abs() > 1e-6 {
                    let inv_sa = 1.0 / t.sa;
                    let a = (-1.0 - dy_ca) * inv_sa;
                    let b = (1.0 - dy_ca) * inv_sa;
                    dx_lo = dx_lo.max(a.min(b));
                    dx_hi = dx_hi.min(a.max(b));
                } else if dy_ca.abs() > 1.0001 {
                    continue;
                }
                if dx_lo > dx_hi {
                    continue;
                }
                let gx_lo = ((dx_lo * t.half_w + t.cx - 0.5).floor() as i32 - 1).max(gx_min_bound);
                let gx_hi = ((dx_hi * t.half_w + t.cx - 0.5).ceil() as i32 + 1).min(gx_max_bound);
                if gx_lo > gx_hi {
                    continue;
                }
                let row = wy * w_us;
                for gx in gx_lo..=gx_hi {
                    let dx = (gx as f32 + 0.5 - t.cx) * t.inv_hw;
                    let pu = (dx * t.ca + neg_dy_sa) * 0.5 + 0.5;
                    let pv = (dx * t.sa + dy_ca) * 0.5 + 0.5;
                    if pu < 0.0 || pu > 1.0 || pv < 0.0 || pv > 1.0 {
                        continue;
                    }
                    let s = pattern.sample_clamp(pu, pv);
                    let wx = if w_pow2 { (gx as usize) & w_mask } else { gx.rem_euclid(wu) as usize };
                    let cell = &mut *dst.add(row + wx);
                    let c = [s[0] * t.tint[0], s[1] * t.tint[1], s[2] * t.tint[2], 1.0];
                    if c[0] + c[1] + c[2] > cell[0] + cell[1] + cell[2] {
                        *cell = c;
                    }
                }
            }
        }
    });
    out
}

pub fn eval_edge_detect(src: &Tex2D, edge_width: f32, roundness: f32, invert: bool) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new_gray(src.width, src.height, 0.0);
    }
    let blurred = if roundness > 0.01 { Some(eval_gaussian_blur(src, roundness * 3.0)) } else { None };
    let b_ref = blurred.as_ref().unwrap_or(src);
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let step = (edge_width.ceil() as i32).clamp(1, 8);
    let step_u = step as usize;
    let dst_p = out.data.as_mut_ptr() as usize;
    let w_pow2 = w.is_power_of_two();
    let h_pow2 = h.is_power_of_two();
    let w_mask = w.wrapping_sub(1);
    let h_mask = h.wrapping_sub(1);
    let wi = w as i32;
    let hi = h as i32;
    let mid_start = step_u.min(w);
    let mid_end = w.saturating_sub(step_u).max(mid_start);
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let wrap_x = |v: i32| if w_pow2 { (v as usize) & w_mask } else { v.rem_euclid(wi) as usize };
        let wrap_y = |v: i32| if h_pow2 { (v as usize) & h_mask } else { v.rem_euclid(hi) as usize };
        let finish = |gx: f32, gy: f32| -> [f32; 4] {
            let mut e = ((gx * gx + gy * gy).sqrt() * 2.5).clamp(0.0, 1.0);
            if invert { e = 1.0 - e; }
            [e, e, e, 1.0]
        };
        for y in y0..y1 {
            let iy = y as i32;
            let row = y * w;
            let r_md = &b_ref.data[row..row + w];
            let r_dn = &b_ref.data[wrap_y(iy + step) * w..][..w];
            let r_up = &b_ref.data[wrap_y(iy - step) * w..][..w];
            for x in 0..mid_start {
                let ix = x as i32;
                let gx = r_md[wrap_x(ix + step)][0] - r_md[wrap_x(ix - step)][0];
                let gy = r_dn[x][0] - r_up[x][0];
                *dst.add(row + x) = finish(gx, gy);
            }
            for x in mid_start..mid_end {
                let gx = r_md[x + step_u][0] - r_md[x - step_u][0];
                let gy = r_dn[x][0] - r_up[x][0];
                *dst.add(row + x) = finish(gx, gy);
            }
            for x in mid_end..w {
                let ix = x as i32;
                let gx = r_md[wrap_x(ix + step)][0] - r_md[wrap_x(ix - step)][0];
                let gy = r_dn[x][0] - r_up[x][0];
                *dst.add(row + x) = finish(gx, gy);
            }
        }
    });
    out
}

pub fn eval_auto_levels(src: &Tex2D) -> Tex2D {
    let n = src.data.len();
    let (lo, hi) = if n >= 32_768 {
        let bounds = std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY));
        parallel_for(n, 8192, |s, e| {
            let mut l_lo = f32::INFINITY;
            let mut l_hi = f32::NEG_INFINITY;
            for c in &src.data[s..e] {
                l_lo = l_lo.min(c[0]).min(c[1]).min(c[2]);
                l_hi = l_hi.max(c[0]).max(c[1]).max(c[2]);
            }
            let mut g = bounds.lock().unwrap();
            g.0 = g.0.min(l_lo);
            g.1 = g.1.max(l_hi);
        });
        bounds.into_inner().unwrap()
    } else {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for c in &src.data {
            lo = lo.min(c[0]).min(c[1]).min(c[2]);
            hi = hi.max(c[0]).max(c[1]).max(c[2]);
        }
        (lo, hi)
    };
    if !lo.is_finite() || (hi - lo) < 1e-6 {
        return src.clone();
    }
    eval_levels(src, lo, 1.0, hi, 0.0, 1.0)
}

pub fn eval_curve(src: &Tex2D, lut: &[f32; 64]) -> Tex2D {
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let mut r = c;
            for k in 0..3 {
                let f = c[k].clamp(0.0, 1.0) * 63.0;
                let i0 = (f.floor() as usize).min(62);
                let t = f - i0 as f32;
                r[k] = (lut[i0] + (lut[i0 + 1] - lut[i0]) * t).clamp(0.0, 1.0);
            }
            *dst.add(i) = r;
        }
    });
    out
}

pub fn eval_color_to_mask(src: &Tex2D, target_rgb: [f32; 3], range: f32, softness: f32) -> Tex2D {
    if src.data.len() != (src.width as usize) * (src.height as usize) {
        return Tex2D::new_gray(src.width, src.height, 0.0);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let r = range.max(1e-4);
    let soft = softness.max(1e-4);
    let inv_soft = 1.0 / soft;
    let r2 = r * r;
    let outer = r + soft;
    let outer2 = outer * outer;
    parallel_for(src.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let c = src.data[i];
            let dr = c[0] - target_rgb[0];
            let dg = c[1] - target_rgb[1];
            let db = c[2] - target_rgb[2];
            let d2 = dr * dr + dg * dg + db * db;
            let v = if d2 <= r2 {
                1.0
            } else if d2 >= outer2 {
                0.0
            } else {
                (1.0 - (d2.sqrt() - r) * inv_soft).clamp(0.0, 1.0)
            };
            *dst.add(i) = [v, v, v, 1.0];
        }
    });
    out
}

pub fn eval_non_uniform_blur(src: &Tex2D, intensity_map: &Tex2D, max_radius: f32) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let mr = max_radius.clamp(0.5, 16.0);
    let max_r = mr.round() as i32;
    let mut step_lut = [1usize; 17];
    let mut inv_area_lut = [1.0f32; 17];
    for rad in 1usize..=16 {
        let step_u = (rad / 3).max(1);
        let taps_1d = (2 * rad) / step_u + 1;
        step_lut[rad] = step_u;
        inv_area_lut[rad] = 1.0 / ((taps_1d * taps_1d).max(1) as f32);
    }
    let w_pow2 = w.is_power_of_two();
    let h_pow2 = h.is_power_of_two();
    let w_mask = w.wrapping_sub(1);
    let h_mask = h.wrapping_sub(1);
    let wi = w as i32;
    let hi = h as i32;
    parallel_for(h, 8, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let mut row_offsets = [0usize; 33];
        for y in y0..y1 {
            let row = y * w;
            let yi = y as i32;
            for oy in -max_r..=max_r {
                let wy = if h_pow2 {
                    ((yi + oy) as usize) & h_mask
                } else {
                    (yi + oy).rem_euclid(hi) as usize
                };
                row_offsets[(oy + max_r) as usize] = wy * w;
            }
            for x in 0..w {
                let rad = (intensity_map.data[row + x][0].clamp(0.0, 1.0) * mr).round() as i32;
                if rad <= 0 {
                    *dst.add(row + x) = src.data[row + x];
                    continue;
                }
                let rad_u = rad as usize;
                let step_u = step_lut[rad_u];
                let step = step_u as i32;
                let mut acc = [0.0f32; 4];
                if x >= rad_u && x + rad_u < w {
                    let start_x = x - rad_u;
                    let end_x = x + rad_u;
                    let mut oy = -rad;
                    while oy <= rad {
                        let srow = &src.data[row_offsets[(oy + max_r) as usize]..][..w];
                        let mut sx = start_x;
                        while sx <= end_x {
                            let c = srow[sx];
                            acc[0] += c[0];
                            acc[1] += c[1];
                            acc[2] += c[2];
                            acc[3] += c[3];
                            sx += step_u;
                        }
                        oy += step;
                    }
                    let inv = inv_area_lut[rad_u];
                    *dst.add(row + x) = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                } else {
                    let mut wx_buf = [0usize; 16];
                    let mut wx_len = 0usize;
                    let mut ox = -rad;
                    while ox <= rad {
                        wx_buf[wx_len] = if w_pow2 {
                            ((x as i32 + ox) as usize) & w_mask
                        } else {
                            (x as i32 + ox).rem_euclid(wi) as usize
                        };
                        wx_len += 1;
                        ox += step;
                    }
                    let mut oy = -rad;
                    while oy <= rad {
                        let srow = &src.data[row_offsets[(oy + max_r) as usize]..][..w];
                        for &wx in &wx_buf[..wx_len] {
                            let c = srow[wx];
                            acc[0] += c[0];
                            acc[1] += c[1];
                            acc[2] += c[2];
                            acc[3] += c[3];
                        }
                        oy += step;
                    }
                    let inv = inv_area_lut[rad_u];
                    *dst.add(row + x) = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                }
            }
        }
    });
    out
}

pub fn eval_multi_directional_warp(src: &Tex2D, intensity_map: &Tex2D, intensity: f32, directions: u32, mode: SlopeBlurMode) -> Tex2D {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 || src.data.len() != w * h {
        return Tex2D::new(src.width, src.height, [0.0; 4]);
    }
    let nd = directions.clamp(2, 8) as usize;
    let mut dirs = [(0.0f32, 0.0f32); 8];
    for (d, slot) in dirs.iter_mut().take(nd).enumerate() {
        let (s, c) = ((d as f32 / nd as f32) * std::f32::consts::TAU).sin_cos();
        *slot = (c, s);
    }
    let dirs_slice = &dirs[..nd];
    let inv_nd = 1.0 / nd as f32;
    let mut out = unsafe { Tex2D::new_uninit(src.width, src.height) };
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let dst_p = out.data.as_mut_ptr() as usize;
    let scale = intensity * 0.08;
    let pow2 = w.is_power_of_two() && h.is_power_of_two();
    let w_shift = w.trailing_zeros();
    let w_mask = w - 1;
    let h_mask = h - 1;
    parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        match (mode, pow2) {
            (SlopeBlurMode::Blur, true) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [0.0f32; 4];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap_pow2(u + dc * k, v + ds * k, w_shift, w_mask, h_mask);
                            acc[0] += s[0];
                            acc[1] += s[1];
                            acc[2] += s[2];
                            acc[3] += s[3];
                        }
                        *dst.add(row + x) = [acc[0] * inv_nd, acc[1] * inv_nd, acc[2] * inv_nd, acc[3] * inv_nd];
                    }
                }
            }
            (SlopeBlurMode::Blur, false) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [0.0f32; 4];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap(u + dc * k, v + ds * k);
                            acc[0] += s[0];
                            acc[1] += s[1];
                            acc[2] += s[2];
                            acc[3] += s[3];
                        }
                        *dst.add(row + x) = [acc[0] * inv_nd, acc[1] * inv_nd, acc[2] * inv_nd, acc[3] * inv_nd];
                    }
                }
            }
            (SlopeBlurMode::Min, true) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [1.0f32; 4];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap_pow2(u + dc * k, v + ds * k, w_shift, w_mask, h_mask);
                            acc[0] = acc[0].min(s[0]);
                            acc[1] = acc[1].min(s[1]);
                            acc[2] = acc[2].min(s[2]);
                        }
                        *dst.add(row + x) = acc;
                    }
                }
            }
            (SlopeBlurMode::Min, false) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [1.0f32; 4];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap(u + dc * k, v + ds * k);
                            acc[0] = acc[0].min(s[0]);
                            acc[1] = acc[1].min(s[1]);
                            acc[2] = acc[2].min(s[2]);
                        }
                        *dst.add(row + x) = acc;
                    }
                }
            }
            (SlopeBlurMode::Max, true) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [0.0f32, 0.0, 0.0, 1.0];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap_pow2(u + dc * k, v + ds * k, w_shift, w_mask, h_mask);
                            acc[0] = acc[0].max(s[0]);
                            acc[1] = acc[1].max(s[1]);
                            acc[2] = acc[2].max(s[2]);
                        }
                        *dst.add(row + x) = acc;
                    }
                }
            }
            (SlopeBlurMode::Max, false) => {
                for y in y0..y1 {
                    let v = (y as f32 + 0.5) * inv_h;
                    let row = y * w;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let k = (intensity_map.data[row + x][0] - 0.5) * scale;
                        let mut acc = [0.0f32, 0.0, 0.0, 1.0];
                        for &(dc, ds) in dirs_slice {
                            let s = src.sample_wrap(u + dc * k, v + ds * k);
                            acc[0] = acc[0].max(s[0]);
                            acc[1] = acc[1].max(s[1]);
                            acc[2] = acc[2].max(s[2]);
                        }
                        *dst.add(row + x) = acc;
                    }
                }
            }
        }
    });
    out
}

pub fn eval_pixel_processor(w: u32, h: u32, inputs: &[Arc<Tex2D>], program: &[PixelOp]) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let wu = w as usize;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(h as usize, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        let mut stack = [0.0f32; 32];
        for y in y0..y1 {
            let v = (y as f32 + 0.5) * inv_h;
            let row = y * wu;
            for x in 0..wu {
                let u = (x as f32 + 0.5) * inv_w;
                let mut sp = 0usize;
                for &op in program {
                    match op {
                        PixelOp::PushU => if sp < 32 { stack[sp] = u; sp += 1; },
                        PixelOp::PushV => if sp < 32 { stack[sp] = v; sp += 1; },
                        PixelOp::PushConst(c) => if sp < 32 { stack[sp] = c; sp += 1; },
                        PixelOp::SampleInput { input_idx, channel } => {
                            if sp >= 2 {
                                let sv = stack[sp - 1];
                                let su = stack[sp - 2];
                                sp -= 2;
                                let val = if su.is_finite() && sv.is_finite() {
                                    inputs.get(input_idx).map(|t| t.sample_wrap(su, sv)[(channel as usize).min(3)]).unwrap_or(0.0)
                                } else {
                                    0.0
                                };
                                stack[sp] = val;
                                sp += 1;
                            }
                        }
                        PixelOp::Add => if sp >= 2 { sp -= 1; stack[sp - 1] += stack[sp]; },
                        PixelOp::Sub => if sp >= 2 { sp -= 1; stack[sp - 1] -= stack[sp]; },
                        PixelOp::Mul => if sp >= 2 { sp -= 1; stack[sp - 1] *= stack[sp]; },
                        PixelOp::Div => if sp >= 2 {
                            sp -= 1;
                            let d = stack[sp];
                            stack[sp - 1] /= if d.abs() > 1e-6 { d } else if d < 0.0 { -1e-6 } else { 1e-6 };
                        },
                        PixelOp::Min => if sp >= 2 { sp -= 1; stack[sp - 1] = stack[sp - 1].min(stack[sp]); },
                        PixelOp::Max => if sp >= 2 { sp -= 1; stack[sp - 1] = stack[sp - 1].max(stack[sp]); },
                        PixelOp::Sin => if sp >= 1 { stack[sp - 1] = stack[sp - 1].sin(); },
                        PixelOp::Cos => if sp >= 1 { stack[sp - 1] = stack[sp - 1].cos(); },
                        PixelOp::Abs => if sp >= 1 { stack[sp - 1] = stack[sp - 1].abs(); },
                        PixelOp::Sqrt => if sp >= 1 { stack[sp - 1] = stack[sp - 1].max(0.0).sqrt(); },
                        PixelOp::Pow => if sp >= 2 { sp -= 1; stack[sp - 1] = stack[sp - 1].max(0.0).powf(stack[sp]); },
                        PixelOp::Floor => if sp >= 1 { stack[sp - 1] = stack[sp - 1].floor(); },
                        PixelOp::Fract => if sp >= 1 { stack[sp - 1] -= stack[sp - 1].floor(); },
                        PixelOp::Exp => if sp >= 1 { stack[sp - 1] = stack[sp - 1].exp(); },
                        PixelOp::Step => if sp >= 2 { sp -= 1; stack[sp - 1] = if stack[sp - 1] >= stack[sp] { 1.0 } else { 0.0 }; },
                        PixelOp::Clamp01 => if sp >= 1 { stack[sp - 1] = stack[sp - 1].clamp(0.0, 1.0); },
                        PixelOp::Lerp => if sp >= 3 {
                            let t = stack[sp - 1];
                            let b = stack[sp - 2];
                            let a = stack[sp - 3];
                            sp -= 2;
                            stack[sp - 1] = a + (b - a) * t;
                        },
                    }
                }
                let res = if sp > 0 && stack[sp - 1].is_finite() { stack[sp - 1] } else { 0.0 };
                *dst.add(row + x) = [res, res, res, 1.0];
            }
        }
    });
    out
}

struct TileableValueGrid {
    pu: usize,
    pv: usize,
    vals: Vec<f32>,
    cols: Vec<(u16, u16, f32)>,
}

impl TileableValueGrid {
    fn new(w: u32, period_u: u32, period_v: u32, seed: u32) -> Self {
        let pu = period_u.max(1) as usize;
        let pv = period_v.max(1) as usize;
        let mut vals = Vec::with_capacity(pu * pv);
        for wy in 0..pv {
            for wx in 0..pu {
                vals.push(hash2_f32(wx as i32, wy as i32, seed));
            }
        }
        let wu = w.max(1) as usize;
        let inv_w = 1.0 / wu as f32;
        let pu_i = pu as i32;
        let pu_f = pu as f32;
        let mut cols = Vec::with_capacity(wu);
        for x_px in 0..wu {
            let u = (x_px as f32 + 0.5) * inv_w;
            let x = u * pu_f;
            let x0 = x.floor();
            let sx = fade5(x - x0);
            let ix0 = x0 as i32;
            let (wx0, wx1) = if ix0 >= 0 && ix0 < pu_i {
                (ix0 as u16, if ix0 + 1 == pu_i { 0 } else { (ix0 + 1) as u16 })
            } else {
                (ix0.rem_euclid(pu_i) as u16, (ix0 + 1).rem_euclid(pu_i) as u16)
            };
            cols.push((wx0, wx1, sx));
        }
        Self { pu, pv, vals, cols }
    }

    #[inline]
    fn fill_row(&self, v: f32, out: &mut [f32]) {
        let pv_i = self.pv as i32;
        let y = v * self.pv as f32;
        let y0 = y.floor();
        let sy = fade5(y - y0);
        let iy0 = y0 as i32;
        let (wy0, wy1) = if iy0 >= 0 && iy0 < pv_i {
            (iy0 as usize, if iy0 + 1 == pv_i { 0 } else { (iy0 + 1) as usize })
        } else {
            (iy0.rem_euclid(pv_i) as usize, (iy0 + 1).rem_euclid(pv_i) as usize)
        };
        let row0 = &self.vals[wy0 * self.pu..wy0 * self.pu + self.pu];
        let row1 = &self.vals[wy1 * self.pu..wy1 * self.pu + self.pu];
        for i in 0..self.pu {
            out[i] = row0[i] + (row1[i] - row0[i]) * sy;
        }
    }

    #[inline(always)]
    fn sample_folded(&self, blended: &[f32], x: usize) -> f32 {
        let (wx0, wx1, sx) = self.cols[x];
        let a = blended[wx0 as usize];
        let b = blended[wx1 as usize];
        a + (b - a) * sx
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_weave(
    w: u32,
    h: u32,
    pattern: WeavePattern,
    [columns, rows]: [u32; 2],
    gap: f32,
    roundness: f32,
    fibers: f32,
    output: WeaveOutput,
    seed: u32,
) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let wu = w as usize;
    let hu = h as usize;
    let repeat = pattern.repeat();
    let columns = columns.max(1).next_multiple_of(repeat);
    let rows = rows.max(1).next_multiple_of(repeat);
    let cols_f = columns as f32;
    let rows_f = rows as f32;
    let half = 1.0 - gap.clamp(0.0, 0.9);
    let inv_half = 1.0 / half;
    let roundness = roundness.clamp(0.0, 1.0);
    let fibers_w = fibers.clamp(0.0, 1.0) * 0.4;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let row_seed = seed.wrapping_add(977);
    #[derive(Clone, Copy)]
    struct WeaveCol {
        column: i32,
        inside_x: bool,
        x: f32,
        side_x: f32,
        profile_x: f32,
        crown_x_top: f32,
        tone: f32,
    }
    let mut col_lut: Vec<WeaveCol> = Vec::with_capacity(wu);
    let mut last_col = i32::MIN;
    let mut last_tone = 0.0f32;
    for x_px in 0..wu {
        let x = ((x_px as f32 + 0.5) * inv_w) * cols_f;
        let column = x.floor() as i32;
        let across_x = (x.fract() - 0.5) * 2.0;
        let inside_x = across_x.abs() < half;
        let side_x = across_x * inv_half;
        let profile_x = if inside_x && output == WeaveOutput::Height {
            1.0 - roundness * (1.0 - (1.0 - side_x * side_x).max(0.0).sqrt())
        } else {
            0.0
        };
        let crown_x_top = 0.75 + 0.25 * (1.0 - across_x * across_x);
        if output == WeaveOutput::ThreadTone && column != last_col {
            last_col = column;
            last_tone = (0.25 + 0.75 * hash2_f32(column, 0, seed)).clamp(0.0, 1.0);
        }
        col_lut.push(WeaveCol { column, inside_x, x, side_x, profile_x, crown_x_top, tone: last_tone });
    }
    let col_lut_ref = &col_lut;
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(hu, 16, |y0, y1| {
        for y_px in y0..y1 {
            // SAFETY: rows are disjoint between workers and lie inside `out.data`.
            let out_row = unsafe { std::slice::from_raw_parts_mut((dst_p as *mut [f32; 4]).add(y_px * wu), wu) };
            let v = (y_px as f32 + 0.5) * inv_h;
            let y = v * rows_f;
            let row = y.floor() as i32;
            let across_y = (y.fract() - 0.5) * 2.0;
            let inside_y = across_y.abs() < half;
            match output {
                WeaveOutput::LengthwiseMask => {
                    for (col, pixel) in col_lut_ref.iter().zip(out_row.iter_mut()) {
                        let lengthwise_top = pattern.lengthwise_on_top(col.column, row);
                        let g = if col.inside_x && (lengthwise_top || !inside_y) { 1.0 } else { 0.0 };
                        *pixel = [g, g, g, 1.0];
                    }
                }
                WeaveOutput::ThreadTone => {
                    let row_tone = (0.25 + 0.75 * hash2_f32(row, 0, row_seed)).clamp(0.0, 1.0);
                    for (col, pixel) in col_lut_ref.iter().zip(out_row.iter_mut()) {
                        let lengthwise_top = pattern.lengthwise_on_top(col.column, row);
                        let g = if col.inside_x && (lengthwise_top || !inside_y) {
                            col.tone
                        } else if inside_y {
                            row_tone
                        } else {
                            0.0
                        };
                        *pixel = [g, g, g, 1.0];
                    }
                }
                WeaveOutput::Height => {
                    let side_y = across_y * inv_half;
                    let profile_y = 1.0 - roundness * (1.0 - (1.0 - side_y * side_y).max(0.0).sqrt());
                    let crown_y_top = 0.75 + 0.25 * (1.0 - across_y * across_y);
                    for (col, pixel) in col_lut_ref.iter().zip(out_row.iter_mut()) {
                        let lengthwise_top = pattern.lengthwise_on_top(col.column, row);
                        let lengthwise = if lengthwise_top {
                            if col.inside_x {
                                true
                            } else if inside_y {
                                false
                            } else {
                                *pixel = [0.0, 0.0, 0.0, 1.0];
                                continue;
                            }
                        } else if inside_y {
                            false
                        } else if col.inside_x {
                            true
                        } else {
                            *pixel = [0.0, 0.0, 0.0, 1.0];
                            continue;
                        };
                        let on_top = lengthwise == lengthwise_top;
                        let g = if lengthwise {
                            let crown = if on_top { crown_y_top } else { 0.35 };
                            let h_base = col.profile_x * crown;
                            let shaded = if fibers_w > 0.0 {
                                let strands = 0.5 + 0.5 * ((col.side_x * 1.5 + y) * std::f32::consts::TAU).sin();
                                h_base * (1.0 - fibers_w * strands)
                            } else {
                                h_base
                            };
                            shaded.clamp(0.0, 1.0)
                        } else {
                            let crown = if on_top { col.crown_x_top } else { 0.35 };
                            let h_base = profile_y * crown;
                            let shaded = if fibers_w > 0.0 {
                                let strands = 0.5 + 0.5 * ((side_y * 1.5 + col.x) * std::f32::consts::TAU).sin();
                                h_base * (1.0 - fibers_w * strands)
                            } else {
                                h_base
                            };
                            shaded.clamp(0.0, 1.0)
                        };
                        *pixel = [g, g, g, 1.0];
                    }
                }
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub fn eval_wood_grain(w: u32, h: u32, rings: u32, waviness: f32, knots: u32, knot_size: f32, fibers: f32, seed: u32) -> Tex2D {
    let w = w.max(1);
    let h = h.max(1);
    let wu = w as usize;
    let hu = h as usize;
    let rings = rings.clamp(1, 64);
    let rings_i = rings as i32;
    let rings_f = rings as f32;
    let waviness = waviness.clamp(0.0, 1.0);
    let fibers = fibers.clamp(0.0, 1.0);
    let radius = knot_size.clamp(0.01, 0.4);
    let knot_count = knots.min(16) as usize;
    // [cu, cv, inv_size, inv_size_v, knot_phase_scale]
    let mut centers = [[0.0f32; 5]; 16];
    for (idx, c) in centers.iter_mut().enumerate().take(knot_count) {
        let k = idx as i32;
        let size = radius * (0.6 + 0.8 * hash2_f32(k, 3, seed));
        *c = [hash2_f32(k, 1, seed), hash2_f32(k, 2, seed), 1.0 / size, 1.0 / (size * 1.5), 0.95 * rings_f * size];
    }
    let mut ring_tones = [0.0f32; 64];
    for (r, tone) in ring_tones.iter_mut().enumerate().take(rings as usize) {
        *tone = 0.85 + 0.15 * hash2_f32(r as i32, 7, seed);
    }
    let broad_grid = TileableValueGrid::new(w, 3, 2, seed.wrapping_add(11));
    let fine_grid = TileableValueGrid::new(w, 12, 5, seed.wrapping_add(23));
    let fiber_grid = (fibers > 0.0).then(|| TileableValueGrid::new(w, 160, 6, seed.wrapping_add(37)));
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let mut out = unsafe { Tex2D::new_uninit(w, h) };
    let dst_p = out.data.as_mut_ptr() as usize;
    let nearest = |d: f32| d - d.round();
    parallel_for(hu, 16, |y0, y1| {
        let mut active_knots = [[0.0f32; 4]; 16];
        let mut broad_row = [0.0f32; 3];
        let mut fine_row = [0.0f32; 12];
        let mut fiber_row = [0.0f32; 160];
        for y in y0..y1 {
            // SAFETY: rows are disjoint between workers and lie inside `out.data`.
            let out_row = unsafe { std::slice::from_raw_parts_mut((dst_p as *mut [f32; 4]).add(y * wu), wu) };
            let v = (y as f32 + 0.5) * inv_h;
            broad_grid.fill_row(v, &mut broad_row);
            fine_grid.fill_row(v, &mut fine_row);
            if let Some(g) = &fiber_grid {
                g.fill_row(v, &mut fiber_row);
            }
            let mut active_len = 0usize;
            for &[cu, cv, inv_size, inv_size_v, knot_w] in &centers[..knot_count] {
                let dv = nearest(v - cv) * inv_size_v;
                let dv_sq = dv * dv;
                if dv_sq < 40.0 {
                    active_knots[active_len] = [cu, inv_size, knot_w, dv_sq];
                    active_len += 1;
                }
            }
            let row_knots = &active_knots[..active_len];
            for (x, pixel) in out_row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * inv_w;
                let broad = broad_grid.sample_folded(&broad_row, x) - 0.5;
                let fine = fine_grid.sample_folded(&fine_row, x) - 0.5;
                let mut phase = u * rings_f + waviness * (broad * rings_f * 0.5 + fine * 0.8);
                let (mut knot, mut knot_phase) = (0.0f32, 0.0f32);
                for &[cu, inv_size, knot_w, dv_sq] in row_knots {
                    let du = nearest(u - cu) * inv_size;
                    let dist_sq = du * du + dv_sq;
                    if dist_sq < 40.0 {
                        phase -= knot_w * du * (-dist_sq * 0.5).exp();
                    }
                    if dist_sq < 0.5625 {
                        let distance = dist_sq.sqrt();
                        let inside = 1.0 - fade5(((distance - 0.6) * (1.0 / 0.15)).clamp(0.0, 1.0));
                        if inside > knot {
                            knot = inside;
                            knot_phase = (distance + 0.25 * fine) * 5.0;
                        }
                    }
                }
                let ring = phase.floor();
                let t = phase - ring;
                let late = if t < 0.88 { (t * (1.0 / 0.88)).powi(3) } else { 1.0 - fade5((t - 0.88) * (1.0 / 0.12)) };
                let tone = ring_tones[(ring as i32).rem_euclid(rings_i) as usize];
                let fiber = match &fiber_grid {
                    Some(g) => g.sample_folded(&fiber_row, x),
                    None => 0.0,
                };
                let wood = (0.92 - 0.6 * late) * tone * (1.0 - fibers * 0.35 * fiber);
                let g = if knot == 0.0 {
                    wood
                } else {
                    let knot_ring = 0.5 - 0.5 * (knot_phase * std::f32::consts::TAU).cos();
                    let knot_wood = (0.2 + 0.22 * knot_ring) * (1.0 - fibers * 0.2 * fiber);
                    wood + (knot_wood - wood) * knot
                }
                .clamp(0.0, 1.0);
                *pixel = [g, g, g, 1.0];
            }
        }
    });
    out
}

/// Combines pixel `i` of several equally sized textures.
fn combine_pixels(like: &Tex2D, value: impl Fn(usize) -> [f32; 4] + Sync) -> Tex2D {
    let n = like.data.len();
    if n != (like.width as usize) * (like.height as usize) {
        return Tex2D::new(like.width, like.height, [0.0; 4]);
    }
    let mut out = unsafe { Tex2D::new_uninit(like.width, like.height) };
    let dst_p = out.data.as_mut_ptr() as usize;
    parallel_for(n, 4096, |i0, i1| {
        for i in i0..i1 {
            // SAFETY: every index is written by one worker only and lies inside `out.data`.
            unsafe { *(dst_p as *mut [f32; 4]).add(i) = value(i) };
        }
    });
    out
}

pub fn eval_histogram_select(src: &Tex2D, position: f32, range: f32, contrast: f32) -> Tex2D {
    let half = (range.clamp(0.0, 1.0) * 0.5).max(1e-4);
    let inv_falloff = 1.0 / (half * (1.0 - contrast.clamp(0.0, 1.0))).max(1e-4);
    combine_pixels(src, |i| {
        let g = ((half - (src.data[i][0] - position).abs()) * inv_falloff).clamp(0.0, 1.0);
        [g, g, g, 1.0]
    })
}

pub fn eval_height_blend(colors: [&Tex2D; 2], heights: [&Tex2D; 2], balance: f32, contrast: f32, mask_only: bool) -> Tex2D {
    let softness = (1.0 - contrast.clamp(0.0, 1.0)).max(0.01);
    let inv_soft = 1.0 / softness;
    // At the ends of the slider one surface covers the other, whatever the heights are.
    let bias = (balance.clamp(0.0, 1.0) * 2.0 - 1.0) * (1.0 + softness);
    if mask_only {
        combine_pixels(colors[0], |i| {
            let mask = ((heights[1].data[i][0] - heights[0].data[i][0] + bias) * inv_soft + 0.5).clamp(0.0, 1.0);
            [mask, mask, mask, 1.0]
        })
    } else {
        combine_pixels(colors[0], |i| {
            let mask = ((heights[1].data[i][0] - heights[0].data[i][0] + bias) * inv_soft + 0.5).clamp(0.0, 1.0);
            let (base, top) = (colors[0].data[i], colors[1].data[i]);
            [
                base[0] + (top[0] - base[0]) * mask,
                base[1] + (top[1] - base[1]) * mask,
                base[2] + (top[2] - base[2]) * mask,
                base[3] + (top[3] - base[3]) * mask,
            ]
        })
    }
}

pub fn eval_normal_combine(base: &Tex2D, detail: &Tex2D, opacity: f32) -> Tex2D {
    combine_pixels(base, |i| blend_normal_rnm(base.data[i], detail.data[i], opacity))
}

#[cfg(test)]
mod tests {
    use super::{Tex2D, eval_hsl, shift_hsl};

    #[test]
    fn hsl_shift_of_many_colors_equals_one_at_a_time() {
        let steps = [0.0, 1e-7, 0.2, 0.499, 0.5, 0.73, 1.0];
        let colors: Vec<[f32; 3]> = (0..343).map(|i| [i / 49, i / 7 % 7, i % 7].map(|k| steps[k])).collect();
        for (hue, saturation, lightness) in [(0.0, 1.0, 0.0), (0.2, 0.7, -0.1), (-0.4, 1.8, 0.3), (0.02, 1.1, 1.0)] {
            for &color in &colors {
                let [r, g, b] = color;
                let expected = eval_hsl(&Tex2D::new(1, 1, [r, g, b, 1.0]), hue, saturation, lightness).data[0];
                let mut out = color.map(|v| [v; 5]);
                shift_hsl(out.each_mut().map(|lane| &mut lane[..]), hue, saturation, lightness);
                for k in 0..3 {
                    assert!((out[k][3] - expected[k]).abs() < 2e-5, "{color:?} {out:?} {expected:?}");
                }
            }
        }
    }

    #[test]
    fn parallel_distance_flood_fill_scratches_and_splatter_produce_exact_results() {
        let px = |t: &Tex2D, x: usize, y: usize| t.data[y * t.width as usize + x];
        // 1. Exact 2D Euclidean distance transform from two seeds.
        let mut mask = Tex2D::new_gray(32, 32, 0.0);
        mask.data[8 * 32 + 8] = [1.0, 1.0, 1.0, 1.0];
        mask.data[24 * 32 + 24] = [1.0, 1.0, 1.0, 1.0];
        let dist = super::eval_distance(&mask, None, 0.5, false); // max_d_px = 16
        assert!((px(&dist, 8, 8)[0] - 1.0).abs() < 1e-5);
        assert!((px(&dist, 12, 11)[0] - (1.0 - 5.0 / 16.0)).abs() < 1e-4, "3-4-5 triangle must be exact");
        assert!((px(&dist, 24, 24)[0] - 1.0).abs() < 1e-5);

        // 2. FloodFill connected components + flat root lookup on two disjoint rectangles.
        let mut islands = Tex2D::new_gray(32, 32, 0.0);
        for y in 2..6 {
            for x in 3..7 {
                islands.data[y * 32 + x] = [1.0; 4];
            }
        }
        for y in 16..24 {
            for x in 18..26 {
                islands.data[y * 32 + x] = [1.0; 4];
            }
        }
        let ff = super::eval_flood_fill(&islands, 0.5);
        assert_eq!(px(&ff, 0, 0)[3], 0.0);
        let id_a = px(&ff, 4, 3)[3];
        let id_b = px(&ff, 20, 20)[3];
        assert!(id_a > 0.0 && id_b > 0.0 && id_a != id_b);
        assert!((px(&ff, 4, 3)[2] - 4.0 / 32.0).abs() < 1e-5);
        assert!((px(&ff, 20, 20)[2] - 8.0 / 32.0).abs() < 1e-5);
        let ff_rand = super::eval_flood_fill_random(&ff, 42, true);
        assert_eq!(px(&ff_rand, 3, 2), px(&ff_rand, 6, 5));
        assert_ne!(px(&ff_rand, 3, 2), px(&ff_rand, 20, 20));
        let ff_grad = super::eval_flood_fill_gradient(&ff, 0.0, 0.0, 1);
        assert!(px(&ff_grad, 25, 20)[0] > px(&ff_grad, 18, 20)[0]);

        // 3. Analytic scratches & splatter stay bounded in [0, 1] and produce non-empty patterns.
        let scr = super::eval_scratches(64, 64, 12, 0.15, 0.4, 0.03, 0.25, 0.5, 7);
        assert!(scr.data.iter().any(|p| p[0] > 0.2));
        assert!(scr.data.iter().all(|p| p[0] >= 0.0 && p[0] <= 1.0));
        let spl = super::eval_splatter(64, 64, 16, 0.04, 0.12, 0.3, 9);
        assert!(spl.data.iter().any(|p| p[0] > 0.5));
        assert!(spl.data.iter().all(|p| p[0] >= 0.0 && p[0] <= 1.0));

        // 4. Parallel Euclidean bevel & auto-levels produce exact bounds.
        let bevel = super::eval_bevel(&islands, 0.25, 0.0); // max_d = 8
        assert_eq!(px(&bevel, 0, 0)[0], 0.0);
        assert!((px(&bevel, 21, 20)[0] - (4.0 / 8.0)).abs() < 1e-4, "4 px inside 8x8 island = 0.5");
        let mut low_contrast = Tex2D::new_gray(256, 256, 0.3);
        low_contrast.data[100] = [0.2, 0.2, 0.2, 1.0];
        low_contrast.data[40_000] = [0.8, 0.8, 0.8, 1.0];
        let stretched = super::eval_auto_levels(&low_contrast);
        assert!((stretched.data[100][0] - 0.0).abs() < 1e-5);
        assert!((stretched.data[40_000][0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn linear_to_srgb_lut_matches_exact_across_unit_range() {
        let mut max_err = 0.0f32;
        for i in 0..=65_535u32 {
            let v = i as f32 / 65_535.0;
            let err = (super::linear_to_srgb_lut(v) - super::linear_to_srgb(v)).abs();
            max_err = max_err.max(err);
        }
        assert!(max_err < 5e-6, "max linear_to_srgb_lut error {max_err} exceeded 5e-6");
    }

    #[test]
    fn sliding_directional_blur_gaussian_and_warp_match_reference() {
        let (w, h) = (32u32, 32u32);
        let src = super::eval_perlin(w, h, 5, 11);
        let grad = super::eval_perlin(w, h, 3, 29);
        let steps = 5i32;
        let norm = 1.0 / (2 * steps + 1) as f32;

        // Horizontal directional blur matches brute-force average
        let h_out = super::eval_directional_blur(&src, steps as f32, 0.0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut acc = [0.0f32; 4];
                for s in -steps..=steps {
                    let sx = (x as i32 + s).rem_euclid(w as i32) as usize;
                    let c = src.data[y * w as usize + sx];
                    for k in 0..4 { acc[k] += c[k]; }
                }
                let got = h_out.data[y * w as usize + x];
                for k in 0..4 {
                    assert!((got[k] - acc[k] * norm).abs() < 1e-5, "hblur ({x},{y}) ch {k}");
                }
            }
        }

        // Vertical directional blur matches brute-force average
        let v_out = super::eval_directional_blur(&src, steps as f32, std::f32::consts::FRAC_PI_2);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut acc = [0.0f32; 4];
                for s in -steps..=steps {
                    let sy = (y as i32 + s).rem_euclid(h as i32) as usize;
                    let c = src.data[sy * w as usize + x];
                    for k in 0..4 { acc[k] += c[k]; }
                }
                let got = v_out.data[y * w as usize + x];
                for k in 0..4 {
                    assert!((got[k] - acc[k] * norm).abs() < 1e-5, "vblur ({x},{y}) ch {k}");
                }
            }
        }

        // Direct same-size eval_warp matches sample_gray_wrap reference
        let warped = super::eval_warp(&src, &grad, 0.6);
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        let str = 0.6 * 0.25;
        for y in 0..h as usize {
            let v = (y as f32 + 0.5) * inv_h;
            for x in 0..w as usize {
                let u = (x as f32 + 0.5) * inv_w;
                let gx = grad.sample_gray_wrap(u + inv_w, v) - grad.sample_gray_wrap(u - inv_w, v);
                let gy = grad.sample_gray_wrap(u, v + inv_h) - grad.sample_gray_wrap(u, v - inv_h);
                let want = src.sample_wrap(u + gx * str, v + gy * str);
                let got = warped.data[y * w as usize + x];
                for k in 0..4 {
                    assert!((got[k] - want[k]).abs() < 1e-5, "warp ({x},{y}) ch {k}");
                }
            }
        }

        // Gaussian blur preserves constant image and sums to same mean
        let blurred = super::eval_gaussian_blur(&src, 4.0);
        let mean_in: f64 = src.data.iter().map(|p| p[0] as f64).sum::<f64>() / src.data.len() as f64;
        let mean_out: f64 = blurred.data.iter().map(|p| p[0] as f64).sum::<f64>() / blurred.data.len() as f64;
        assert!((mean_in - mean_out).abs() < 1e-4, "gaussian blur mean drift: {mean_in} vs {mean_out}");

        // Precomputed gradient eval_slope_blur matches 4-tap reference across all 3 modes
        use super::SlopeBlurMode;
        let intensity = 0.8f32;
        let samples = 6u32;
        let step_scale = (intensity * 0.04) / samples as f32;
        for mode in [SlopeBlurMode::Blur, SlopeBlurMode::Min, SlopeBlurMode::Max] {
            let got = super::eval_slope_blur(&src, &grad, intensity, samples, mode);
            for y in 0..h as usize {
                let v0 = (y as f32 + 0.5) * inv_h;
                for x in 0..w as usize {
                    let mut cu = (x as f32 + 0.5) * inv_w;
                    let mut cv = v0;
                    let mut acc = src.data[y * w as usize + x];
                    for _ in 0..samples {
                        let gx = grad.sample_gray_wrap(cu + inv_w, cv) - grad.sample_gray_wrap(cu - inv_w, cv);
                        let gy = grad.sample_gray_wrap(cu, cv + inv_h) - grad.sample_gray_wrap(cu, cv - inv_h);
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
                        let inv = 1.0 / (samples + 1) as f32;
                        for ch in 0..4 { acc[ch] *= inv; }
                    }
                    let px = got.data[y * w as usize + x];
                    for k in 0..4 {
                        assert!((px[k] - acc[k]).abs() < 1e-4, "slope_blur {mode:?} ({x},{y}) ch {k}: {} vs {}", px[k], acc[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn pack_unpack_to_tex2d_and_specialized_generators_match_reference() {
        use super::{GraphGradientKind, GraphMathOp, ShapeKind, Texture, VoronoiMode};

        // Texture::to_tex2d across N = 1 and N = 3 (including parallel path >= 4096 pixels).
        let gray: Texture<1> = Texture::new(64, 64, [0.35]);
        let gray4 = gray.to_tex2d();
        assert_eq!(gray4.data.len(), 4096);
        assert_eq!(gray4.data[0], [0.35, 0.35, 0.35, 1.0]);
        assert_eq!(gray4.data[4095], [0.35, 0.35, 0.35, 1.0]);
        let empty: Texture<1> = Texture::empty(16, 16);
        assert!(empty.to_tex2d().is_empty());

        // pack_rgba8 / pack_rgba8_dithered / pack_rgba16_unorm / pack_rgba16f round-trips.
        let grad = super::eval_gradient(64, 64, GraphGradientKind::Linear, 0.35, 1.0);
        let p8_lin = grad.pack_rgba8(false);
        let p8_srgb = grad.pack_rgba8(true);
        let p8_dith = grad.pack_rgba8_dithered(true, true);
        assert_eq!(p8_lin.len(), 64 * 64 * 4);
        assert_eq!(p8_srgb.len(), 64 * 64 * 4);
        assert_eq!(p8_dith.len(), 64 * 64 * 4);
        let back8 = Tex2D::from_rgba8(64, 64, &p8_lin, false);
        for (a, b) in grad.data.iter().zip(&back8.data) {
            assert!((a[0] - b[0]).abs() <= 1.0 / 255.0 + 1e-5);
        }
        // Constant texture leaves dithering untouched.
        let flat = Tex2D::new(32, 32, [0.3, 0.6, 0.9, 1.0]);
        assert_eq!(flat.pack_rgba8(true), flat.pack_rgba8_dithered(true, true));
        // 16-bit unorm and half-float round-trips.
        let p16 = grad.pack_rgba16_unorm(false);
        let back16 = Tex2D::from_rgba16_unorm(64, 64, &p16, false);
        for (a, b) in grad.data.iter().zip(&back16.data) {
            assert!((a[0] - b[0]).abs() <= 1.0 / 65535.0 + 1e-5);
        }
        let p16f = grad.pack_rgba16f();
        let back16f = Tex2D::from_rgba16f(64, 64, &p16f);
        for (a, b) in grad.data.iter().zip(&back16f.data) {
            assert!((a[0] - b[0]).abs() < 2e-3);
        }

        // Voronoi F1 specialized fast path matches F2/EdgeDistance invariants (F1 <= F2, Edge == F2 - F1).
        let vf1 = super::eval_voronoi(32, 32, 5, 0.85, VoronoiMode::F1, 17);
        let vf2 = super::eval_voronoi(32, 32, 5, 0.85, VoronoiMode::F2, 17);
        let ved = super::eval_voronoi(32, 32, 5, 0.85, VoronoiMode::EdgeDistance, 17);
        for i in 0..vf1.data.len() {
            let f1 = vf1.data[i][0];
            let f2 = vf2.data[i][0];
            assert!(f1 <= f2 + 1e-5, "voronoi F1 {f1} > F2 {f2}");
            if f2 < 0.999 {
                assert!((ved.data[i][0] - (f2 - f1).clamp(0.0, 1.0)).abs() < 1e-5);
            }
        }

        // Edge detect zero-clone path matches get_wrap reference.
        let src = super::eval_shape(32, 32, ShapeKind::Disc, 0.8, 0.9, 1);
        let ed = super::eval_edge_detect(&src, 2.0, 0.0, false);
        for y in 0..32i32 {
            for x in 0..32i32 {
                let gx = (src.get_wrap(x + 2, y)[0] - src.get_wrap(x - 2, y)[0]).abs();
                let gy = (src.get_wrap(x, y + 2)[0] - src.get_wrap(x, y - 2)[0]).abs();
                let want = ((gx * gx + gy * gy).sqrt() * 2.5).clamp(0.0, 1.0);
                let got = ed.data[y as usize * 32 + x as usize][0];
                assert!((got - want).abs() < 1e-5, "edge_detect ({x},{y}): {got} vs {want}");
            }
        }

        // Math op, wood grain, and height blend stay finite and in range.
        let sum = super::eval_math_op(&src, Some(&grad), GraphMathOp::Add, 0.0);
        assert!((sum.data[0][0] - (src.data[0][0] + grad.data[0][0])).abs() < 1e-5);
        let wood = super::eval_wood_grain(32, 32, 8, 0.4, 2, 0.12, 0.5, 99);
        assert!(wood.data.iter().all(|p| p[0].is_finite() && p[0] >= 0.0 && p[0] <= 1.0));
        let hb = super::eval_height_blend([&src, &grad], [&src, &grad], 0.5, 0.5, false);
        let hbm = super::eval_height_blend([&src, &grad], [&src, &grad], 0.5, 0.5, true);
        assert_eq!(hb.data.len(), hbm.data.len());

        // Row-folded PerlinGrid matches perlin_2d_tileable reference across odd and power-of-two scales.
        for scale in [1u32, 3, 4, 7, 16] {
            let perlin = super::eval_perlin(37, 29, scale, 42);
            for y in 0..29u32 {
                let v = (y as f32 + 0.5) / 29.0;
                for x in 0..37u32 {
                    let u = (x as f32 + 0.5) / 37.0;
                    let want = super::perlin_2d_tileable(u, v, scale, 42);
                    let got = perlin.data[(y * 37 + x) as usize][0];
                    assert!((got - want).abs() < 1e-5, "perlin s={scale} ({x},{y}): {got} vs {want}");
                }
            }
        }

        // Division-free binary 1D EDT matches Felzenszwalb-Huttenlocher edt_1d bit-for-bit on d and arg.
        let inf = 1e12f32;
        for seeds in [
            vec![0u8; 32],
            vec![0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
            vec![1, 0, 0, 0, 0, 0, 0, 1],
        ] {
            let n = seeds.len();
            let f: Vec<f32> = seeds.iter().map(|&s| if s != 0 { 0.0 } else { inf }).collect();
            let (mut d_ref, mut arg_ref, mut v, mut z) = (vec![0.0; n], vec![0usize; n], vec![0usize; n], vec![0.0; n + 1]);
            super::edt_1d(&f, &mut d_ref, &mut arg_ref, &mut v, &mut z);
            let (mut d_bin, mut arg_bin, mut scratch) = (vec![0.0; n], vec![0u32; n], vec![0i32; n]);
            super::edt_1d_binary(&seeds, &mut d_bin, Some(&mut arg_bin), &mut scratch, inf);
            assert_eq!(d_bin, d_ref);
            if seeds.iter().any(|&s| s != 0) {
                for i in 0..n {
                    assert_eq!(arg_bin[i] as usize, arg_ref[i], "tie-break mismatch at {i}");
                }
            }
        }

        // Precomputed-tap eval_resample matches sample_wrap reference on non-power-of-two sizes.
        let res = super::eval_resample(&grad, 23, 19);
        for y in 0..19u32 {
            let vv = (y as f32 + 0.5) / 19.0;
            for x in 0..23u32 {
                let uu = (x as f32 + 0.5) / 23.0;
                let want = grad.sample_wrap(uu, vv);
                let got = res.data[(y * 23 + x) as usize];
                for k in 0..4 {
                    assert!((got[k] - want[k]).abs() < 1e-6);
                }
            }
        }
    }
}
