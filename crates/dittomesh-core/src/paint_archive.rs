//! Portable material stack archive. No native layouts, pointers, caches or history are serialized.
//! All numbers are little endian. Texture runs compare bit patterns to preserve HDR and signed zero.

use super::*;
use crate::material_graph::{
    GraphGradientKind, GraphMathOp, GraphNodeOp, PixelOp, ShapeKind, VoronoiMode, WeaveOutput, WeavePattern,
};
use crate::sculpt_b5_ext::TextureMappingMode;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"DMPAINT1";
type Result<T> = std::result::Result<T, &'static str>;
const INVALID: &str = "Invalid material stack archive";
const LARGE: &str = "Paint archive exceeds memory budget";
const MAX_PIXELS: usize = 8192 * 8192;

struct Reader<'a> {
    bytes: &'a [u8],
    budget: usize,
    depth: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.bytes.split_at_checked(n).ok_or(INVALID)?;
        self.bytes = tail;
        Ok(head)
    }
    fn charge(&mut self, n: usize) -> Result<()> {
        self.budget = self.budget.checked_sub(n).ok_or(LARGE)?;
        Ok(())
    }
    fn count(&mut self) -> Result<usize> {
        let count = usize::get(self)?;
        if count > self.bytes.len() || count > MAX_PIXELS {
            return Err(INVALID);
        }
        Ok(count)
    }
    fn nested<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth >= 16 {
            return Err(INVALID);
        }
        self.depth += 1;
        let v = read(self)?;
        self.depth -= 1;
        Ok(v)
    }
}

trait Codec: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(r: &mut Reader<'_>) -> Result<Self>;
}

macro_rules! number {
    ($t:ty) => {
        impl Codec for $t {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn get(r: &mut Reader<'_>) -> Result<Self> {
                Ok(Self::from_le_bytes(
                    r.take(size_of::<Self>())?.try_into().map_err(|_| INVALID)?,
                ))
            }
        }
    };
}
number!(u8);
number!(i32);
number!(u32);
number!(f32);

impl Codec for usize {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u32).put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(u32::get(r)? as usize)
    }
}
impl Codec for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(*self as u8)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        match u8::get(r)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(INVALID),
        }
    }
}
impl Codec for String {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let n = r.count()?;
        r.charge(n)?;
        String::from_utf8(r.take(n)?.to_vec()).map_err(|_| INVALID)
    }
}
impl<T: Codec> Codec for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        if let Some(v) = self {
            v.put(out)
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        bool::get(r)?.then(|| T::get(r)).transpose()
    }
}
impl<T: Codec> Codec for Box<T> {
    fn put(&self, out: &mut Vec<u8>) {
        (**self).put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Box::new(T::get(r)?))
    }
}
impl<T: Codec> Codec for Arc<T> {
    fn put(&self, out: &mut Vec<u8>) {
        (**self).put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Arc::new(T::get(r)?))
    }
}
impl<A: Codec, B: Codec> Codec for (A, B) {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out);
        self.1.put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok((A::get(r)?, B::get(r)?))
    }
}
impl<const N: usize> Codec for [f32; N] {
    fn put(&self, out: &mut Vec<u8>) {
        for x in self {
            x.put(out)
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let mut v = [0.; N];
        for x in &mut v {
            *x = f32::get(r)?;
        }
        Ok(v)
    }
}
impl<T: Codec> Codec for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        for e in self {
            e.put(out)
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let n = r.count()?;
        r.charge(n.checked_mul(size_of::<T>()).ok_or(LARGE)?)?;
        let mut values = Vec::new();
        for _ in 0..n {
            values.push(T::get(r)?);
        }
        Ok(values)
    }
}
impl<T: Codec> Codec for BTreeMap<String, T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        for (key, v) in self {
            key.put(out);
            v.put(out)
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let n = r.count()?;
        if n > 65536 {
            return Err(LARGE);
        }
        let mut values = BTreeMap::new();
        for _ in 0..n {
            if values.insert(String::get(r)?, T::get(r)?).is_some() {
                return Err(INVALID);
            }
        }
        Ok(values)
    }
}

// Tags and record field order are part of DMPAINT1. Do not reuse or reorder them.
macro_rules! tagged {
    ($name:ident { $($tag:literal => $variant:ident $( { $($field:ident),* } )? $(($inner:ident))? ,)* }) => {
        impl Codec for $name {
            fn put(&self,out:&mut Vec<u8>) {
                match self {
                    $( Self::$variant $({ $($field),* })? $(($inner))? => {
                        out.push($tag);
                        $( $( $field.put(out); )* )?
                        $( $inner.put(out); )?
                    }, )*
                }
            }
            fn get(r:&mut Reader<'_>) -> Result<Self> {
                match u8::get(r)? {
                    $( $tag => Ok(Self::$variant $({ $($field: Codec::get(r)?),* })? $(({ let $inner=Codec::get(r)?; $inner }))?), )*
                    _ => Err(INVALID)
                }
            }
        }
    }
}
macro_rules! record {
    ($name:ident { $($field:ident),* } $(; $($extra:ident : $default:expr),*)?) => {
        impl Codec for $name {
            fn put(&self,out:&mut Vec<u8>) { $( self.$field.put(out); )* }
            fn get(r:&mut Reader<'_>) -> Result<Self> {
                r.nested(|r| Ok(Self { $($field:Codec::get(r)?,)* $( $($extra:$default,)* )? }))
            }
        }
    }
}

impl Codec for PbrTextureSet {
    fn put(&self, out: &mut Vec<u8>) {
        self.base_color.put(out);
        self.metallic.put(out);
        self.roughness.put(out);
        self.height.put(out);
        put_tex_or_default(&self.normal, PbrTextureSet::DEFAULT_NORMAL, out);
        put_tex_or_default(&self.ao, PbrTextureSet::DEFAULT_AO, out);
        put_tex_or_default(&self.emissive, PbrTextureSet::DEFAULT_EMISSIVE, out);
        self.custom.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        r.nested(|r| {
            Ok(Self {
                base_color: Codec::get(r)?,
                metallic: Codec::get(r)?,
                roughness: Codec::get(r)?,
                height: Codec::get(r)?,
                normal: Codec::get(r)?,
                ao: Codec::get(r)?,
                emissive: Codec::get(r)?,
                custom: Codec::get(r)?,
            })
        })
    }
}

impl Codec for PaintChannels {
    fn put(&self, out: &mut Vec<u8>) {
        self.base_color.put(out);
        self.metallic.put(out);
        self.roughness.put(out);
        self.height.put(out);
        put_tiled_or_default(&self.normal, PbrTextureSet::DEFAULT_NORMAL, out);
        put_tiled_or_default(&self.ao, PbrTextureSet::DEFAULT_AO, out);
        put_tiled_or_default(&self.emissive, PbrTextureSet::DEFAULT_EMISSIVE, out);
        self.custom.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        r.nested(|r| {
            Ok(Self {
                base_color: get_tiled(r, Some(Self::BLANK_BASE_COLOR))?,
                metallic: get_tiled(r, Some(Self::BLANK_METALLIC))?,
                roughness: get_tiled(r, Some(Self::BLANK_GRAY))?,
                height: get_tiled(r, Some(Self::BLANK_GRAY))?,
                normal: get_tiled_or_lazy(r, PbrTextureSet::DEFAULT_NORMAL)?,
                ao: get_tiled_or_lazy(r, PbrTextureSet::DEFAULT_AO)?,
                emissive: get_tiled_or_lazy(r, PbrTextureSet::DEFAULT_EMISSIVE)?,
                custom: Codec::get(r)?,
            })
        })
    }
}
record!(CustomChannelSpec {
    name,
    default_value,
    color_depth,
    color_space,
    hdr_unclamped
});
record!(ChannelBlendOverrides {
    base_color,
    metallic,
    roughness,
    height,
    normal,
    ao,
    emissive,
    custom
});
record!(MaskEffect {
    op,
    blend,
    opacity,
    enabled
});
record!(MaskStack {
    enabled,
    invert_final,
    bitmap,
    effects
});
record!(MultiChannelBrush {
    channels,
    base_color,
    metallic,
    roughness,
    height,
    emissive,
    radius,
    strength,
    falloff,
    symmetry,
    front_face_normal,
    front_face_min_dot
});
record!(RecordedPaintStroke {
    layer_id,
    brush,
    hardness,
    alignment,
    tiling,
    sym_origin,
    radial_count,
    radial_axis,
    eraser,
    face_group,
    brush_alpha,
    brush_angle_rad,
    maps,
    dabs
}; continues: false);
// Derived compositor caches are rebuilt from layer content after loading.
record!(MaterialLayer {
    id, name, visible, opacity, blend_mode, channels, channel_overrides, projection,
    triplanar_hardness, projection_tiling, uv_offset, uv_rotation_rad, tile_edge_blend,
    kind, mask, filters, anchor_name
}; cached_mask: None, cached_pbr: None, cache_dirty: true, mask_touched: false);

impl Codec for PbrChannelMask {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Self(u32::get(r)?))
    }
}
impl Codec for SymmetryFlags {
    fn put(&self, out: &mut Vec<u8>) {
        self.0.put(out)
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Self(u32::get(r)?))
    }
}
tagged!(MaskEffectOp {
    0 => CurvatureGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed },
    1 => AoGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed },
    2 => WorldNormalGenerator { direction, balance, contrast },
    3 => PositionGenerator { axis, min_val, max_val, invert },
    4 => TriplanarNoise { scale, octaves, balance, contrast, seed },
    5 => AnchorRef { anchor_name, channel, levels_lo, levels_hi, invert },
    6 => IdColorSelect { target_color, tolerance },
    7 => FaceGroupSelect { group_id, feather_px },
    8 => Filter(inner),
    9 => ThicknessGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed },
    10 => RunoffGenerator { balance, contrast, scale, length, crevices, seed },
    11 => GradientGenerator { direction, start, end, invert },
    12 => DistanceGenerator { center, radius, softness, invert },
    13 => UvEdgeGenerator { width, softness, invert, grunge_amount, grunge_scale, seed },
});
tagged!(LayerFilter {
    0 => Levels { in_low, in_mid, in_high, out_low, out_high },
    1 => HistogramScan { position, contrast },
    2 => Hsl { hue_shift, saturation, lightness },
    3 => Blur { radius },
    4 => SlopeBlur { intensity, samples, mode, noise_scale, seed },
    5 => Sharpen { intensity },
    6 => GradientMap { stops },
    7 => Invert,
});
/// Layer kind of a Fill layer with [`PackedPbrMaps`]. Kind 0 holds float maps or none.
const PACKED_FILL: u8 = 5;

impl Codec for PackedPbrMaps {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        out.push(u8::from(!self.aorm.is_empty()) | u8::from(!self.emissive.is_empty()) << 1);
        for map in [&self.base, &self.aorm, &self.emissive] {
            out.extend(map.iter().flat_map(|px| px.to_le_bytes()));
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        let present = u8::get(r)?;
        if present > 3 {
            return Err(INVALID);
        }
        let mut map = |present: bool| -> Result<Vec<u32>> {
            if !present {
                return Ok(Vec::new());
            }
            r.charge(len * 4)?;
            Ok(r.take(len * 4)?.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        Ok(Self { width, height, base: map(true)?, aorm: map(present & 1 != 0)?, emissive: map(present & 2 != 0)? })
    }
}

impl Codec for MaterialLayerKind {
    fn put(&self, out: &mut Vec<u8>) {
        match self {
            Self::Fill {
                base_color,
                metallic,
                roughness,
                height,
                emissive,
                projection,
                tiling,
                custom,
                maps,
            } => {
                out.push(if matches!(maps, Some(FillMaps::Packed(_))) { PACKED_FILL } else { 0 });
                base_color.put(out);
                metallic.put(out);
                roughness.put(out);
                height.put(out);
                emissive.put(out);
                projection.put(out);
                tiling.put(out);
                custom.put(out);
                match maps {
                    None => out.push(0),
                    Some(FillMaps::Float(maps)) => {
                        out.push(1);
                        maps.put(out);
                    }
                    Some(FillMaps::Packed(maps)) => maps.put(out),
                }
            }
            Self::Paint {
                channels,
                paint_alpha,
            } => {
                out.push(1);
                channels.put(out);
                paint_alpha.put(out);
            }
            Self::ProceduralGraph { graph } => {
                out.push(2);
                graph.put(out);
            }
            Self::Adjustment { filter } => {
                out.push(3);
                filter.put(out);
            }
            Self::Group {
                children,
                pass_through,
            } => {
                out.push(4);
                children.put(out);
                pass_through.put(out);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        match u8::get(r)? {
            kind @ (0 | PACKED_FILL) => Ok(Self::Fill {
                base_color: Codec::get(r)?,
                metallic: Codec::get(r)?,
                roughness: Codec::get(r)?,
                height: Codec::get(r)?,
                emissive: Codec::get(r)?,
                projection: Codec::get(r)?,
                tiling: Codec::get(r)?,
                custom: Codec::get(r)?,
                maps: if kind == PACKED_FILL {
                    Some(FillMaps::Packed(Codec::get(r)?))
                } else {
                    Option::<Arc<PbrTextureSet>>::get(r)?.map(FillMaps::Float)
                },
            }),
            1 => Ok(Self::Paint {
                channels: Codec::get(r)?,
                paint_alpha: Codec::get(r)?,
            }),
            2 => Ok(Self::ProceduralGraph {
                graph: Codec::get(r)?,
            }),
            3 => Ok(Self::Adjustment {
                filter: Codec::get(r)?,
            }),
            4 => Ok(Self::Group {
                children: Codec::get(r)?,
                pass_through: Codec::get(r)?,
            }),
            _ => Err(INVALID),
        }
    }
}
tagged!(GraphNodeOp {
    0 => UniformColor { color },
    1 => PerlinNoise { scale, seed },
    2 => FbmNoise { scale, octaves, persistence, ridged, seed },
    3 => Voronoi { scale, jitter, mode, seed },
    4 => TileGenerator { cols, rows, offset_row, gap_x, gap_y, bevel, luminance_random, slope_random, seed },
    5 => TileSampler { pattern, cols, rows, scale, scale_random, rotation_random, pos_random, scale_map, rotation_map, mask_map, color_map, seed },
    6 => Shape { kind, scale, sharpness, tiling },
    7 => Gradient { kind, angle_rad, repeat },
    8 => Scratches { count, length_min, length_max, width, angle_rad, angle_spread, seed },
    9 => Splatter { count, radius_min, radius_max, luminance_var, seed },
    10 => MeshMapInput { map_kind },
    11 => ExternalInput { slot },
    12 => FloodFill { input, threshold },
    13 => FloodFillToRandomGrayscale { flood_fill, seed },
    14 => FloodFillToRandomColor { flood_fill, seed },
    15 => FloodFillToGradient { flood_fill, angle_rad, angle_random, seed },
    16 => FloodFillToBBoxSize { flood_fill },
    17 => FloodFillToPosition { flood_fill },
    18 => Blend { base, top, mask, mode, opacity },
    19 => Levels { input, in_low, in_mid, in_high, out_low, out_high },
    20 => AutoLevels { input },
    21 => HistogramScan { input, position, contrast },
    22 => HistogramRange { input, range, position },
    23 => Curve { input, lut },
    24 => ColorToMask { input, target_rgb, range, softness },
    25 => GradientMap { input, stops },
    26 => Hsl { input, hue_shift, saturation, lightness },
    27 => Blur { input, radius },
    28 => DirectionalBlur { input, length, angle_rad },
    29 => NonUniformBlur { input, intensity_map, max_radius },
    30 => SlopeBlur { input, slope, intensity, samples, mode },
    31 => Warp { input, gradient, intensity },
    32 => DirectionalWarp { input, intensity_map, intensity, angle_rad },
    33 => MultiDirectionalWarp { input, intensity_map, intensity, directions, mode },
    34 => Transform2D { input, scale, rotate_rad, offset },
    35 => Distance { mask, source, max_distance, combine_source },
    36 => EdgeDetect { input, edge_width, roundness, invert },
    37 => Bevel { input, distance, smooth },
    38 => HeightToNormal { input, strength },
    39 => CurvatureFromNormal { input, intensity },
    40 => AoFromHeight { input, radius, intensity },
    41 => Invert { input },
    42 => Sharpen { input, intensity },
    43 => Quantize { input, steps },
    44 => MathOp { a, b, op, scalar },
    45 => ChannelSplit { input, channel },
    46 => RgbaMerge { r, g, b, a },
    47 => SubGraph { graph, output_channel },
    48 => PixelProcessor { inputs, program },
    49 => Weave { pattern, columns, rows, gap, roundness, fibers, output, seed },
    50 => WoodGrain { rings, waviness, knots, knot_size, fibers, seed },
    51 => HistogramSelect { input, position, range, contrast },
    52 => HeightBlend { base, top, base_height, top_height, balance, contrast, mask_only },
    53 => NormalCombine { base, detail, opacity },
});
tagged!(PixelOp {
    0 => PushU,
    1 => PushV,
    2 => PushConst(inner),
    3 => SampleInput { input_idx, channel },
    4 => Add,
    5 => Sub,
    6 => Mul,
    7 => Div,
    8 => Min,
    9 => Max,
    10 => Sin,
    11 => Cos,
    12 => Abs,
    13 => Sqrt,
    14 => Pow,
    15 => Clamp01,
    16 => Lerp,
    17 => Floor,
    18 => Fract,
    19 => Step,
    20 => Exp,
});
tagged!(WeavePattern {
    0 => Plain,
    1 => Basket,
    2 => Twill,
    3 => Satin,
});
tagged!(WeaveOutput {
    0 => Height,
    1 => LengthwiseMask,
    2 => ThreadTone,
});
tagged!(AnchorChannel {
    0 => Mask,
    1 => BaseColor,
    2 => Height,
    3 => Roughness,
    4 => Metallic,
    5 => Custom(inner),
});
tagged!(MeshMapKind {
    0 => AmbientOcclusion,
    1 => Curvature,
    2 => WorldNormal,
    3 => TangentNormal,
    4 => Position,
    5 => Thickness,
    6 => BentNormal,
    7 => IdMap,
    8 => Height,
});
tagged!(ColorDepth {
    0 => U8Srgb,
    1 => U8Linear,
    2 => U16Unorm,
    3 => F16Half,
    4 => F32Float,
});
tagged!(ColorSpace {
    0 => LinearSrgb,
    1 => Srgb,
    2 => AcesCg,
    3 => LinearRec2020,
});
tagged!(ProjectionMode {
    0 => Uv,
    1 => Triplanar,
    2 => Planar,
    3 => Cylindrical,
    4 => Spherical,
});
tagged!(BrushAlignment {
    0 => BrushAligned,
    1 => ModelAligned,
    2 => WorldAligned,
    3 => Uv,
});
tagged!(LayerBlendMode {
    0 => Normal,
    1 => PassThrough,
    2 => Multiply,
    3 => Divide,
    4 => Add,
    5 => Subtract,
    6 => Screen,
    7 => Overlay,
    8 => SoftLight,
    9 => HardLight,
    10 => LinearLight,
    11 => VividLight,
    12 => PinLight,
    13 => ColorDodge,
    14 => ColorBurn,
    15 => Darken,
    16 => Lighten,
    17 => Difference,
    18 => Exclusion,
    19 => Hue,
    20 => Saturation,
    21 => Color,
    22 => Luminosity,
    23 => NormalCombine,
});
tagged!(SlopeBlurMode {
    0 => Blur,
    1 => Min,
    2 => Max,
});
tagged!(TextureMappingMode {
    0 => AreaPlane,
    1 => ViewPlane,
    2 => Tiled,
    3 => Stencil,
    4 => Rake,
});
tagged!(FalloffCurve {
    0 => Smooth,
    1 => Sphere,
    2 => Root,
    3 => Sharp,
    4 => Linear,
    5 => Constant,
});
tagged!(VoronoiMode {
    0 => F1,
    1 => F2,
    2 => EdgeDistance,
    3 => CellId,
});
tagged!(ShapeKind {
    0 => Disc,
    1 => Square,
    2 => Cone,
    3 => Paraboloid,
    4 => Bell,
    5 => Stripes,
    6 => Checker,
    7 => Hexagon,
});
tagged!(GraphGradientKind {
    0 => Linear,
    1 => Radial,
    2 => Reflected,
});
tagged!(GraphMathOp {
    0 => Add,
    1 => Subtract,
    2 => Multiply,
    3 => Divide,
    4 => Power,
    5 => Min,
    6 => Max,
    7 => Clamp01,
});
fn pixels(width: u32, height: u32) -> Result<usize> {
    let n = (width as usize).checked_mul(height as usize).ok_or(LARGE)?;
    if n == 0 || n > MAX_PIXELS || width > 20480 || height > 8192 {
        return Err(INVALID);
    }
    Ok(n)
}

fn put_tex_or_default(tex: &Tex2D, default_fill: [f32; 4], out: &mut Vec<u8>) {
    if tex.data.is_empty() {
        tex.width.put(out);
        tex.height.put(out);
        let len = (tex.width as usize) * (tex.height as usize);
        len.put(out);
        default_fill.put(out);
    } else {
        tex.put(out);
    }
}

impl Codec for Tex2D {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        let mut data = self.data.as_slice();
        while let Some(first) = data.first() {
            let bits = first.map(f32::to_bits);
            let len = data
                .iter()
                .take_while(|px| px.map(f32::to_bits) == bits)
                .count();
            len.put(out);
            first.put(out);
            data = &data[len..];
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        r.charge(len * 16)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| LARGE)?;
        while data.len() < len {
            let n = usize::get(r)?;
            if n == 0 || n > len - data.len() {
                return Err(INVALID);
            }
            let color = Codec::get(r)?;
            data.resize(data.len() + n, color);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}
/// Same bytes as for a [`Tex2D`] with the same texels.
impl Codec for TiledTex {
    fn put(&self, out: &mut Vec<u8>) {
        put_tiles(self, |texel| texel, out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        get_tiled(r, None)
    }
}

/// A mask is stored like a gray color texture.
impl Codec for TiledTex<1> {
    fn put(&self, out: &mut Vec<u8>) {
        put_tiles(self, |[v]| [v, v, v, 1.0], out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let (width, height) = (u32::get(r)?, u32::get(r)?);
        get_tiles(r, width, height, None, |[v, ..]| [v])
    }
}

fn put_tiles<const N: usize>(tex: &TiledTex<N>, color: impl Fn([f32; N]) -> [f32; 4], out: &mut Vec<u8>) {
    tex.width.put(out);
    tex.height.put(out);
    let mut run: Option<(usize, [f32; N])> = None;
    tex.for_each_span(|span| {
        for &px in span {
            match &mut run {
                Some((len, texel)) if texel.map(f32::to_bits) == px.map(f32::to_bits) => *len += 1,
                _ => {
                    if let Some((len, texel)) = run.replace((1, px)) {
                        len.put(out);
                        color(texel).put(out);
                    }
                }
            }
        }
    });
    if let Some((len, texel)) = run {
        len.put(out);
        color(texel).put(out);
    }
}

/// Reads a texture into tiles. Without a known `blank`, the first run gives the value of unpainted tiles.
fn get_tiled(r: &mut Reader<'_>, blank: Option<[f32; 4]>) -> Result<TiledTex> {
    let width = u32::get(r)?;
    let height = u32::get(r)?;
    get_tiles(r, width, height, blank, |color| color)
}

fn get_tiles<const N: usize>(
    r: &mut Reader<'_>,
    width: u32,
    height: u32,
    blank: Option<[f32; N]>,
    texel: impl Fn([f32; 4]) -> [f32; N],
) -> Result<TiledTex<N>> {
    let len = pixels(width, height)?;
    let mut tex: Option<TiledTex<N>> = None;
    let mut at = 0;
    while at < len {
        let n = usize::get(r)?;
        if n == 0 || n > len - at {
            return Err(INVALID);
        }
        let value = texel(Codec::get(r)?);
        let tex = tex.get_or_insert_with(|| TiledTex::new(width, height, blank.unwrap_or(value)));
        if value.map(f32::to_bits) != tex.blank_value().map(f32::to_bits) {
            let new_tiles = tex.write_run(at, n, value);
            r.charge(new_tiles * std::mem::size_of::<Tile<N>>())?;
        }
        at += n;
    }
    tex.ok_or(INVALID)
}

fn put_tiled_or_default(tex: &TiledTex, default_fill: [f32; 4], out: &mut Vec<u8>) {
    if tex.is_empty() {
        tex.width.put(out);
        tex.height.put(out);
        ((tex.width as usize) * (tex.height as usize)).put(out);
        default_fill.put(out);
    } else {
        tex.put(out);
    }
}

fn get_tiled_or_lazy(r: &mut Reader<'_>, default_fill: [f32; 4]) -> Result<TiledTex> {
    let width = u32::get(r)?;
    let height = u32::get(r)?;
    let len = pixels(width, height)?;
    let mut ahead = r.bytes;
    let (Some((n, rest)), true) = (ahead.split_at_checked(4), ahead.len() >= 20) else { return Err(INVALID) };
    ahead = rest;
    let uniform = n == (len as u32).to_le_bytes()
        && ahead.chunks_exact(4).zip(default_fill).all(|(bytes, v)| bytes == v.to_le_bytes());
    if uniform {
        r.take(20)?;
        return Ok(TiledTex::empty(width, height));
    }
    get_tiles(r, width, height, None, |color| color)
}

impl Codec for BrushTextureStamp {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        self.data.put(out);
        self.mapping.put(out);
        self.angle.put(out);
        self.scale.put(out);
        self.offset.put(out);
        self.mid_level.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let data = Vec::<f32>::get(r)?;
        if data.len() != pixels(width, height)? {
            return Err(INVALID);
        }
        Ok(Self {
            width,
            height,
            data,
            mapping: Codec::get(r)?,
            angle: Codec::get(r)?,
            scale: Codec::get(r)?,
            offset: Codec::get(r)?,
            mid_level: Codec::get(r)?,
        })
    }
}
impl Codec for MaterialGraph {
    fn put(&self, out: &mut Vec<u8>) {
        self.name.put(out);
        self.nodes.put(out);
        self.node_names.put(out);
        for id in [
            self.out_base_color,
            self.out_metallic,
            self.out_roughness,
            self.out_height,
            self.out_normal,
            self.out_ao,
            self.out_emissive,
        ] {
            id.put(out)
        }
        self.out_custom.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        r.nested(|r| {
            let mut g = Self::new(String::get(r)?);
            let nodes = Vec::<GraphNodeOp>::get(r)?;
            let names = Vec::<String>::get(r)?;
            if nodes.len() != names.len() || nodes.len() > 1024 {
                return Err(INVALID);
            }
            for (name, node) in names.into_iter().zip(nodes) {
                if node.inputs().iter().any(|&i| i >= g.nodes.len()) {
                    return Err(INVALID);
                }
                g.add_node(name, node);
            }
            for out in [
                &mut g.out_base_color,
                &mut g.out_metallic,
                &mut g.out_roughness,
                &mut g.out_height,
                &mut g.out_normal,
                &mut g.out_ao,
                &mut g.out_emissive,
            ] {
                *out = Codec::get(r)?;
                if out.is_some_and(|id| id >= g.nodes.len()) {
                    return Err(INVALID);
                }
            }
            g.out_custom = Codec::get(r)?;
            if g.out_custom.values().any(|&id| id >= g.nodes.len()) {
                return Err(INVALID);
            }
            Ok(g)
        })
    }
}

fn check_maps<S: PbrPlanes>(set: &S, width: u32, height: u32) -> Result<()> {
    for t in set.planes().into_iter().chain(set.custom().values()) {
        if t.size() != (width, height) {
            return Err(INVALID);
        }
    }
    Ok(())
}

fn check_layers(layers: &[MaterialLayer], width: u32, height: u32, next: u32) -> Result<()> {
    let mut ids = std::collections::BTreeSet::new();
    for layer in layers {
        if layer.id == 0 || layer.id >= next || !ids.insert(layer.id) {
            return Err(INVALID);
        }
        if layer
            .mask
            .bitmap
            .as_ref()
            .is_some_and(|t| (t.width, t.height) != (width, height))
        {
            return Err(INVALID);
        }
        match &layer.kind {
            MaterialLayerKind::Paint {
                channels,
                paint_alpha,
            } => {
                if (paint_alpha.width, paint_alpha.height) != (width, height) {
                    return Err(INVALID);
                }
                check_maps(&**channels, width, height)?;
            }
            MaterialLayerKind::Fill { maps: Some(FillMaps::Float(m)), .. } => {
                check_maps(&**m, m.base_color.width, m.base_color.height)?
            }
            MaterialLayerKind::Group { children, .. } => {
                check_layers(children, width, height, next)?
            }
            _ => {}
        }
    }
    Ok(())
}

impl MaterialLayerStack {
    pub fn to_archive(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        let out = &mut bytes;
        self.width.put(out);
        self.height.put(out);
        self.udim_cols.put(out);
        self.udim_rows.put(out);
        self.next_id.put(out);
        self.active_face_group.put(out);
        self.seam_blend_px.put(out);
        self.color_depth.put(out);
        self.color_space.put(out);
        self.hdr_unclamped.put(out);
        self.height_normal_strength.put(out);
        self.custom_channels.put(out);
        self.layers.put(out);
        // A record that continues a stroke shares the brush images of the one before it, which are stored only once.
        self.recorded_strokes.len().put(out);
        for stroke in &self.recorded_strokes {
            if stroke.continues {
                RecordedPaintStroke { maps: None, brush_alpha: None, ..stroke.clone() }.put(out);
            } else {
                stroke.put(out);
            }
        }
        // Keep baked maps verbatim. Their generation may depend on a mesh no longer present.
        let mut maps: Vec<_> = self.mesh_maps.iter().collect();
        maps.sort_by_key(|(kind, _)| **kind as u32);
        maps.len().put(out);
        for (kind, map) in maps {
            kind.put(out);
            map.to_tex2d().put(out);
        }
        // Archives without divided strokes end here, as all did before strokes could be divided.
        let continued: Vec<usize> = (0..self.recorded_strokes.len()).filter(|&i| self.recorded_strokes[i].continues).collect();
        if !continued.is_empty() {
            continued.put(out);
        }
        bytes
    }

    pub fn from_archive(bytes: &[u8]) -> Result<Self> {
        let r = &mut Reader {
            bytes,
            depth: 0,
            budget: if cfg!(target_arch = "wasm32") {
                1536 * 1024 * 1024
            } else {
                usize::try_from(8_589_934_592u64).unwrap_or(usize::MAX)
            },
        };
        if r.take(8)? != MAGIC {
            return Err(INVALID);
        }
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let cols = u32::get(r)?;
        let rows = u32::get(r)?;
        if !(1..=10).contains(&cols)
            || !(1..=4).contains(&rows)
            || !width.is_multiple_of(cols)
            || !height.is_multiple_of(rows)
        {
            return Err(INVALID);
        }
        r.charge(pixels(width, height)?.checked_mul(128).ok_or(LARGE)?)?;
        let next = u32::get(r)?;
        if next == 0 || next == u32::MAX {
            return Err(INVALID);
        }
        let active_face_group = Codec::get(r)?;
        let seam_blend_px = u32::get(r)?;
        if seam_blend_px > 8 {
            return Err(INVALID);
        }
        let color_depth = Codec::get(r)?;
        let color_space = Codec::get(r)?;
        let hdr_unclamped = Codec::get(r)?;
        let height_normal_strength = Codec::get(r)?;
        let custom_channels = Codec::get(r)?;
        let layers = Vec::<MaterialLayer>::get(r)?;
        check_layers(&layers, width, height, next)?;
        let mut recorded_strokes = Vec::<RecordedPaintStroke>::get(r)?;
        for s in &recorded_strokes {
            if let Some(m) = &s.maps {
                check_maps(&**m, m.base_color.width, m.base_color.height)?;
            }
        }
        let count = r.count()?;
        if count > 9 {
            return Err(INVALID);
        }
        let mut mesh_maps = HashMap::new();
        for _ in 0..count {
            let kind = MeshMapKind::get(r)?;
            let map = Tex2D::get(r)?;
            if (map.width, map.height) != (width, height) || mesh_maps.insert(kind, map.into()).is_some() {
                return Err(INVALID);
            }
        }
        if !r.bytes.is_empty() {
            for i in Vec::<usize>::get(r)? {
                let before = i.checked_sub(1).and_then(|before| recorded_strokes.get(before)).ok_or(INVALID)?;
                let (maps, brush_alpha) = (before.maps.clone(), before.brush_alpha.clone());
                let stroke = recorded_strokes.get_mut(i).ok_or(INVALID)?;
                (stroke.maps, stroke.brush_alpha, stroke.continues) = (maps, brush_alpha, true);
            }
        }
        if !r.bytes.is_empty() {
            return Err(INVALID);
        }
        let mut stack = Self::new_udim(width / cols, height / rows, cols, rows);
        stack.next_id = next;
        stack.active_face_group = active_face_group;
        stack.seam_blend_px = seam_blend_px;
        stack.color_depth = color_depth;
        stack.color_space = color_space;
        stack.hdr_unclamped = hdr_unclamped;
        stack.height_normal_strength = height_normal_strength;
        stack.custom_channels = custom_channels;
        stack.layers = layers;
        stack.recorded_strokes = recorded_strokes;
        stack.mesh_maps = mesh_maps;
        Ok(stack)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paint_archive_preserves_editable_layers_and_rejects_malformed_input() {
        let mut stack = MaterialLayerStack::new_udim(16, 8, 2, 1);
        let id = stack.add_fill_layer("Métal", [1.1, 0.2, 0.3, 1.0], 0.4, 0.5, 0.6);
        stack.add_paint_layer("Paint");
        let layer = stack.get_layer_mut(id).unwrap();
        layer.mask = MaskStack::black(32, 8);
        layer.mask.effects.push(MaskEffect {
            op: MaskEffectOp::PositionGenerator {
                axis: 1,
                min_val: 0.1,
                max_val: 0.9,
                invert: false,
            },
            blend: LayerBlendMode::Multiply,
            opacity: 0.5,
            enabled: true,
        });
        layer.filters.push(LayerFilter::Levels {
            in_low: 0.1,
            in_mid: 0.5,
            in_high: 0.8,
            out_low: 0.,
            out_high: 1.,
        });
        layer.anchor_name = Some("Anchor".to_owned());
        layer.channel_overrides.normal = Some((LayerBlendMode::NormalCombine, 0.75));
        if let MaterialLayerKind::Paint {
            channels,
            paint_alpha,
        } = &mut stack.layers[1].kind
        {
            std::sync::Arc::make_mut(channels).base_color.data[3] = [0.8, -0.0, 7.5, 1.];
            std::sync::Arc::make_mut(paint_alpha).data[3] = [1.; 4];
        }
        let bytes = stack.to_archive();
        let mut copy = MaterialLayerStack::from_archive(&bytes).unwrap();
        assert_eq!(copy.to_archive(), bytes);
        assert_eq!(copy.add_paint_layer("Next"), 3);
        for n in 0..bytes.len() {
            assert!(MaterialLayerStack::from_archive(&bytes[..n]).is_err());
        }
        let mut invalid = bytes.clone();
        invalid[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(MaterialLayerStack::from_archive(&invalid).is_err());
        let mut invalid = bytes;
        invalid.push(0);
        assert!(MaterialLayerStack::from_archive(&invalid).is_err());
    }

    #[test]
    fn a_mask_is_stored_like_a_gray_texture() {
        let mut mask = TiledTex::new(130, 70, [0.0]);
        let mut gray = Tex2D::new(130, 70, [0.0, 0.0, 0.0, 1.0]);
        for (texel, value) in [(5, 0.25), (6, 0.25), (129, 1.0), (9000, -0.0)] {
            mask.data[texel] = [value];
            gray.data[texel] = [value, value, value, 1.0];
        }
        let (mut bytes, mut expected) = (Vec::new(), Vec::new());
        mask.put(&mut bytes);
        gray.put(&mut expected);
        assert_eq!(bytes, expected);
        let copy = <TiledTex<1>>::get(&mut Reader { bytes: &bytes, budget: usize::MAX, depth: 0 }).unwrap();
        assert_eq!(copy.to_texture().data, mask.to_texture().data);
    }
}
