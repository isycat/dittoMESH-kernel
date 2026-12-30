//! Portable material stack archive. No native layouts, pointers, caches or history are serialized.
//! All numbers are little endian. Texels are compared by their bit patterns to preserve HDR and signed zero.
//!
//! Archives are written as version 4, `DMPAINT4`, with all texels in packed blocks and the steps of layers after all else. The older
//! ones are still read. Version 1 stored four numbers for every texel of every texture, and the brush images of every stroke once
//! more. Version 2 stored repeated texels once. Version 3 was the same for layers that keep how they were painted, with their steps.

use super::layer_steps::{LayerStep, StepPatch, StepPicture, StepPixels, all_steps};
use super::steps_blob;
use super::*;
use crate::material_graph::{
    GraphGradientKind, GraphMathOp, GraphNodeOp, PixelOp, ShapeKind, VoronoiMode, WeaveOutput, WeavePattern,
};
use crate::mask_pictures::PictureChannel;
use crate::sculpt_b5_ext::TextureMappingMode;
use crate::baked_map::Texels;
use crate::strokes::{StoredValues, StrokePicture};
use crate::paint_tile_engine::DIRTY_TILE_SIZE;
use crate::packed_blocks::{find_blocks, get_blocks, get_bytes_into, put_block_slices, put_blocks, put_bytes};
use crate::tiled_tex::TILE_TEXELS;
use std::sync::Arc;

const MAGIC_1: &[u8; 8] = b"DMPAINT1";
const MAGIC_2: &[u8; 8] = b"DMPAINT2";
/// The first with steps, which come last.
const MAGIC_3: &[u8; 8] = b"DMPAINT3";
/// The first with packed texels.
const MAGIC: &[u8; 8] = b"DMPAINT4";
type Result<T> = std::result::Result<T, &'static str>;
const INVALID: &str = "Invalid material stack archive";
const LARGE: &str = "Paint archive exceeds memory budget";
/// Ten by four tiles of 4096 texels, the most that a stack can have.
const MAX_WIDTH: u32 = 40960;
const MAX_HEIGHT: u32 = 16384;
const MAX_PIXELS: usize = MAX_WIDTH as usize * MAX_HEIGHT as usize;
/// The memory that reading an archive may take.
const BUDGET: u64 = if cfg!(target_pointer_width = "32") { 3584 << 20 } else { 64 << 30 };
/// Bytes per texel that a stack needs besides its layers.
const COMPOSITE_BYTES: usize = 56;

struct Reader<'a> {
    bytes: &'a [u8],
    budget: usize,
    depth: usize,
    version: u8,
    seen_maps: Seen<'a, PbrTextureSet>,
    seen_alphas: Seen<'a, BrushTextureStamp>,
}

/// The images read so far, with the bytes that each was read from.
type Seen<'a, T> = Vec<(&'a [u8], Arc<T>)>;

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], version: u8) -> Self {
        let budget = usize::try_from(BUDGET).unwrap_or(usize::MAX);
        Self { bytes, budget, depth: 0, version, seen_maps: Vec::new(), seen_alphas: Vec::new() }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.bytes.split_at_checked(n).ok_or(INVALID)?;
        self.bytes = tail;
        Ok(head)
    }
    /// Reads `len` little-endian values directly into a `Vec<T>`, unpacking v4 blocks in place.
    fn read_le_vec<T: Copy>(&mut self, len: usize) -> Result<Vec<T>> {
        const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
        let byte_len = len.checked_mul(size_of::<T>()).ok_or(LARGE)?;
        self.charge(byte_len)?;
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(len).map_err(|_| LARGE)?;
        // SAFETY: `out` has reserved `len` elements (`byte_len` bytes) of plain little-endian `T`,
        // and all `byte_len` bytes are initialized before `set_len(len)`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), byte_len) };
        if self.version >= 4 {
            let taken = get_bytes_into(self.bytes, dst, size_of::<T>()).ok_or(INVALID)?;
            self.take(taken)?;
        } else {
            dst.copy_from_slice(self.take(byte_len)?);
        }
        unsafe { out.set_len(len) };
        Ok(out)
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
    /// Where the reader keeps values of this type, if equal ones share memory.
    fn seen<'r, 'a>(_: &'r mut Reader<'a>) -> Option<&'r mut Seen<'a, Self>> {
        None
    }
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
number!(u16);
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
        let bytes = r.bytes;
        // The same bytes always read as the same value, and tell their own length.
        let known = T::seen(r).and_then(|seen| seen.iter().find(|(known, _)| bytes.starts_with(known)).cloned());
        if let Some((known, value)) = known {
            r.take(known.len())?;
            return Ok(value);
        }
        let value = Arc::new(T::get(r)?);
        let used = &bytes[..bytes.len() - r.bytes.len()];
        if let Some(seen) = T::seen(r) {
            seen.push((used, Arc::clone(&value)));
        }
        Ok(value)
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
macro_rules! numbers {
    ($t:ty) => {
        impl<const N: usize> Codec for [$t; N] {
            fn put(&self, out: &mut Vec<u8>) {
                for x in self {
                    x.put(out)
                }
            }
            fn get(r: &mut Reader<'_>) -> Result<Self> {
                let mut v = [<$t>::default(); N];
                for x in &mut v {
                    *x = Codec::get(r)?;
                }
                Ok(v)
            }
        }
    };
}
numbers!(f32);
numbers!(u16);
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
        values.try_reserve_exact(n).map_err(|_| LARGE)?;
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

// Tags and record field order are part of both versions. Do not reuse or reorder them.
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
        self.normal.put(out);
        self.ao.put(out);
        self.emissive.put(out);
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
    fn seen<'r, 'a>(r: &'r mut Reader<'a>) -> Option<&'r mut Seen<'a, Self>> {
        Some(&mut r.seen_maps)
    }
}

impl Codec for PaintChannels {
    fn put(&self, out: &mut Vec<u8>) {
        self.base_color.put(out);
        self.metallic.put(out);
        self.roughness.put(out);
        self.height.put(out);
        self.normal.put(out);
        self.ao.put(out);
        self.emissive.put(out);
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
                emissive: with_blank(get_tiled_or_lazy(r, PbrTextureSet::DEFAULT_EMISSIVE)?, PbrTextureSet::DEFAULT_PAINT_EMISSIVE),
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
}; steps: None);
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
}; steps: None, cached_mask: None, cached_pbr: None, cache_dirty: true, mask_touched: false);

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
    14 => Picture(inner),
});
record!(MaskPicture {
    maps, name, material, channel, projection, tiling, offset, rotation_rad, triplanar_hardness, tile_edge_blend, invert
});
tagged!(PictureChannel {
    0 => Brightness,
    1 => Red,
    2 => Green,
    3 => Blue,
    4 => Alpha,
    5 => Height,
    6 => Roughness,
    7 => Metallic,
    8 => Ao,
    9 => Glow,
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
    8 => PerceptiveHsl { hue_shift, saturation, lightness },
});
/// Stands in place of the filter's own tag before a filter with channels. Without them it changes the base color, as it did
/// before filters had channels.
const FILTERED_CHANNELS: u8 = 64;

impl Codec for ChannelFilter {
    fn put(&self, out: &mut Vec<u8>) {
        if !self.enabled || self.channels != PbrChannelMask::BASE_COLOR {
            out.push(FILTERED_CHANNELS);
            self.channels.put(out);
            self.enabled.put(out);
        }
        self.filter.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        if r.bytes.first() != Some(&FILTERED_CHANNELS) {
            return Ok(LayerFilter::get(r)?.into());
        }
        r.take(1)?;
        Ok(Self { channels: Codec::get(r)?, enabled: Codec::get(r)?, filter: Codec::get(r)? })
    }
}
/// Layer kind of a Fill layer with [`PackedPbrMaps`]. Kind 0 holds float maps or none.
const PACKED_FILL: u8 = 5;

impl Codec for PackedPbrMaps {
    fn put(&self, out: &mut Vec<u8>) {
        const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
        self.width.put(out);
        self.height.put(out);
        out.push(u8::from(!self.aorm.is_empty()) | u8::from(!self.emissive.is_empty()) << 1 | u8::from(!self.normal.is_empty()) << 2 | u8::from(self.glow != 1.0) << 3);
        for map in [&self.base, &self.aorm, &self.emissive, &self.normal] {
            if map.is_empty() {
                put_bytes(&[], 4, out);
            } else {
                // SAFETY: little-endian platform asserted above; u32 slice has no padding or invalid bit patterns.
                let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<u8>(), map.len() * 4) };
                put_bytes(bytes, 4, out);
            }
        }
        if self.glow != 1.0 {
            self.glow.put(out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        let present = u8::get(r)?;
        if present > 15 {
            return Err(INVALID);
        }
        let mut map = |present: bool| -> Result<Vec<u32>> {
            if !present {
                return Ok(Vec::new());
            }
            r.read_le_vec::<u32>(len)
        };
        let (base, aorm, emissive, normal) = (map(true)?, map(present & 1 != 0)?, map(present & 2 != 0)?, map(present & 4 != 0)?);
        let glow = if present & 8 != 0 { f32::get(r)? } else { 1.0 };
        Ok(Self { width, height, base, aorm, emissive, glow, normal })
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
                paint_alpha: std::sync::Arc::new(get_unpainted_at(r, [0.0; 4])?),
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
    9 => FaceGroups,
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
    4 => Data,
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
    if n == 0 || n > MAX_PIXELS || width > MAX_WIDTH || height > MAX_HEIGHT {
        return Err(INVALID);
    }
    Ok(n)
}

/// A texel whose bits tell whether it is the same as the one before it.
trait Texel: Codec + Copy + Sync {
    /// The texels as they are stored.
    fn bytes(texels: &[Self]) -> &[u8] {
        const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
        // SAFETY: only arrays of plain numbers are texels, and any of their bytes can be read.
        unsafe { std::slice::from_raw_parts(texels.as_ptr().cast(), size_of_val(texels)) }
    }
    fn of(bytes: &[u8]) -> Self;
    fn same(self, other: Self) -> bool;
}
impl<const N: usize> Texel for [f32; N] {
    #[inline]
    fn of(bytes: &[u8]) -> Self {
        std::array::from_fn(|k| f32::from_le_bytes([bytes[k * 4], bytes[k * 4 + 1], bytes[k * 4 + 2], bytes[k * 4 + 3]]))
    }
    fn same(self, other: Self) -> bool {
        self.map(f32::to_bits) == other.map(f32::to_bits)
    }
}
impl<const N: usize> Texel for [u16; N] {
    #[inline]
    fn of(bytes: &[u8]) -> Self {
        std::array::from_fn(|k| u16::from_le_bytes([bytes[k * 2], bytes[k * 2 + 1]]))
    }
    fn same(self, other: Self) -> bool {
        self == other
    }
}

/// The texels of a block.
const BLOCK: usize = 1 << 14;

fn put_texels<T: Texel>(texels: &[T], out: &mut Vec<u8>) {
    put_block_slices(texels.len().div_ceil(BLOCK), size_of::<T>(), out, |i| {
        T::bytes(&texels[i * BLOCK..((i + 1) * BLOCK).min(texels.len())])
    });
}

/// Writes what `texel` makes of each one.
fn put_texels_as<T: Texel, U: Sync>(texels: &[U], out: &mut Vec<u8>, texel: impl Fn(&U) -> T + Sync) {
    const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
    put_blocks(texels.len().div_ceil(BLOCK), size_of::<T>(), out, |i, raw| {
        let chunk = &texels[i * BLOCK..((i + 1) * BLOCK).min(texels.len())];
        let bytes_len = chunk.len() * size_of::<T>();
        raw.reserve_exact(bytes_len);
        let start = raw.len();
        // SAFETY: `raw` has capacity for `bytes_len` additional bytes, and `T` is plain little-endian numbers.
        unsafe {
            let mut dst = raw.as_mut_ptr().add(start);
            for u in chunk {
                let t = texel(u);
                std::ptr::copy_nonoverlapping((&t as *const T).cast::<u8>(), dst, size_of::<T>());
                dst = dst.add(size_of::<T>());
            }
            raw.set_len(start + bytes_len);
        }
    });
}

/// Reads the packets of `len` texels, as they were written up to version 3. The first bit of a packet's head tells whether it holds one
/// texel to repeat or a list, and the other bits for how many texels it stands. `write` gets the index of the first one, how many there are, and their value.
fn get_packets<T: Texel>(r: &mut Reader<'_>, len: usize, mut write: impl FnMut(&mut Reader<'_>, usize, usize, T) -> Result<()>) -> Result<()> {
    let mut at = 0;
    while at < len {
        let head = usize::get(r)?;
        let n = head >> 1;
        if n == 0 || n > len - at {
            return Err(INVALID);
        }
        if head & 1 == 0 {
            let value = T::get(r)?;
            write(r, at, n, value)?;
        } else {
            for i in at..at + n {
                let value = T::get(r)?;
                write(r, i, 1, value)?;
            }
        }
        at += n;
    }
    Ok(())
}

fn get_texels<T: Texel + Send>(r: &mut Reader<'_>, len: usize) -> Result<Vec<T>> {
    const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
    if r.version < 4 {
        return get_texels_as(r, len, |texel: T| texel);
    }
    r.charge(len.saturating_mul(size_of::<T>()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| LARGE)?;
    let (places, taken) = find_blocks(r.bytes, len.div_ceil(BLOCK)).ok_or(INVALID)?;
    if places.iter().any(std::ops::Range::is_empty) {
        return Err(INVALID);
    }
    let start = data.as_mut_ptr() as usize;
    let width = size_of::<T>();
    get_blocks(r.bytes, &places, width, |i| BLOCK.min(len - i * BLOCK) * width, |i, raw| {
        // SAFETY: each block has its own part of `data`'s reserved memory, and `raw` holds little-endian `T` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), (start as *mut T).add(i * BLOCK).cast::<u8>(), raw.len());
        }
    })
    .ok_or(INVALID)?;
    // SAFETY: all blocks are there and have been written.
    unsafe { data.set_len(len) };
    r.take(taken)?;
    Ok(data)
}

fn get_texels_as<T: Texel, U: Copy + Send>(r: &mut Reader<'_>, len: usize, make: impl Fn(T) -> U + Sync) -> Result<Vec<U>> {
    r.charge(len.saturating_mul(size_of::<U>()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| LARGE)?;
    if r.version < 4 {
        get_packets(r, len, |_, _, n, value| {
            data.resize(data.len() + n, make(value));
            Ok(())
        })?;
        return Ok(data);
    }
    let (places, taken) = find_blocks(r.bytes, len.div_ceil(BLOCK)).ok_or(INVALID)?;
    if places.iter().any(std::ops::Range::is_empty) {
        return Err(INVALID);
    }
    let start = data.as_mut_ptr() as usize;
    let width = size_of::<T>();
    get_blocks(r.bytes, &places, width, |i| BLOCK.min(len - i * BLOCK) * width, |i, raw| {
        for (at, bytes) in raw.chunks_exact(width).enumerate() {
            // SAFETY: each block has its own part of the memory that is reserved for `len` texels, and is as long as that.
            unsafe { (start as *mut U).add(i * BLOCK + at).write(make(T::of(bytes))) };
        }
    })
    .ok_or(INVALID)?;
    // SAFETY: all blocks are there and have been written.
    unsafe { data.set_len(len) };
    r.take(taken)?;
    Ok(data)
}

/// How many numbers a texture keeps for each texel: 1 for a gray, 3 for opaque colors. 0 is a texture without texels.
fn numbers_needed(tex: &Tex2D) -> u8 {
    if tex.data.is_empty() {
        return 0;
    }
    const OPAQUE: u8 = 1 << 0;
    const GRAY: u8 = 1 << 1;
    let one_bits = 1f32.to_bits();
    let flags = std::sync::atomic::AtomicU8::new(OPAQUE | GRAY);
    crate::pool::parallel_for(tex.data.len(), 1 << 15, |from, to| {
        let mut keep = flags.load(std::sync::atomic::Ordering::Relaxed);
        if keep == 0 {
            return;
        }
        for px in &tex.data[from..to] {
            if (keep & OPAQUE) != 0 && px[3].to_bits() != one_bits {
                keep = 0;
                break;
            }
            if (keep & GRAY) != 0 && (px[1].to_bits() != px[0].to_bits() || px[2].to_bits() != px[0].to_bits()) {
                keep &= !GRAY;
            }
        }
        flags.fetch_and(keep, std::sync::atomic::Ordering::Relaxed);
    });
    let keep = flags.into_inner();
    match (keep & OPAQUE != 0, keep & GRAY != 0) {
        (true, true) => 1,
        (true, false) => 3,
        (false, _) => 4,
    }
}

impl Codec for Tex2D {
    fn put(&self, out: &mut Vec<u8>) {
        fn part<const N: usize>(tex: &Tex2D, out: &mut Vec<u8>) {
            put_texels_as::<[f32; N], _>(&tex.data, out, |px| std::array::from_fn(|k| px[k]));
        }
        self.width.put(out);
        self.height.put(out);
        let numbers = numbers_needed(self);
        numbers.put(out);
        match numbers {
            0 => {}
            1 => part::<1>(self, out),
            3 => part::<3>(self, out),
            _ => put_texels(&self.data, out),
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        if r.version == 1 {
            return Ok(Self { width, height, data: get_colors_1(r, len)? });
        }
        let data = match u8::get(r)? {
            0 => Vec::new(),
            1 => get_texels_as(r, len, |[v]: [f32; 1]| [v, v, v, 1.0])?,
            3 => get_texels_as(r, len, |[x, y, z]: [f32; 3]| [x, y, z, 1.0])?,
            4 => get_texels(r, len)?,
            _ => return Err(INVALID),
        };
        Ok(Self { width, height, data })
    }
}

fn get_colors_1(r: &mut Reader<'_>, len: usize) -> Result<Vec<[f32; 4]>> {
    r.charge(len.saturating_mul(16))?;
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
    Ok(data)
}

impl<const N: usize> Codec for TiledTex<N> {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        out.push(if self.is_empty() { 0 } else { N as u8 });
        if !self.is_empty() {
            self.blank_value().put(out);
            let blank = self.blank_value();
            // A tile that is blank all over is left out.
            put_blocks(self.tile_count(), size_of::<[f32; N]>(), out, |tile, raw| {
                if self.is_unpainted(tile) || self.tile_rows(tile).flatten().all(|px| px.same(blank)) {
                    return;
                }
                raw.reserve_exact(size_of::<Tile<N>>());
                self.tile_rows(tile).for_each(|row| raw.extend_from_slice(Texel::bytes(row)));
            });
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        get_tiled(r, None)
    }
}

/// Reads a texture into tiles. Without a known `blank`, the first run gives the value of unpainted tiles.
fn get_tiled<const N: usize>(r: &mut Reader<'_>, blank: Option<[f32; N]>) -> Result<TiledTex<N>> {
    let width = u32::get(r)?;
    let height = u32::get(r)?;
    if r.version == 1 { get_tiles_1(r, width, height, blank) } else { get_tiles(r, width, height) }
}

fn get_tiles<const N: usize>(r: &mut Reader<'_>, width: u32, height: u32) -> Result<TiledTex<N>> {
    let len = pixels(width, height)?;
    match u8::get(r)? {
        0 => return Ok(TiledTex::empty(width, height)),
        n if usize::from(n) == N => {}
        _ => return Err(INVALID),
    }
    let blank = <[f32; N]>::get(r)?;
    let mut tex = TiledTex::new(width, height, blank);
    if r.version >= 4 {
        let (places, taken) = find_blocks(r.bytes, tex.tile_count()).ok_or(INVALID)?;
        r.charge(places.iter().filter(|place| !place.is_empty()).count() * size_of::<Tile<N>>())?;
        let slots = tex.slots();
        let (columns, side) = (width.div_ceil(DIRTY_TILE_SIZE) as usize, DIRTY_TILE_SIZE as usize);
        let across = |tile: usize| (width as usize - tile % columns * side).min(side);
        let texels = |tile: usize| across(tile) * (height as usize - tile / columns * side).min(side);
        get_blocks(r.bytes, &places, size_of::<[f32; N]>(), |tile| texels(tile) * size_of::<[f32; N]>(), |tile, raw| {
            const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
            // SAFETY: each block has its own tile, and `tex` outlives the loop.
            let dst = unsafe { &mut *slots.write(tile) };
            let w_tile = across(tile);
            if w_tile == side {
                // SAFETY: interior tile rows are contiguous in `dst` (`raw.len() <= size_of_val(dst)`).
                unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), dst.as_mut_ptr().cast::<u8>(), raw.len()) };
            } else {
                let rows = dst.chunks_exact_mut(side);
                let row_bytes = w_tile * size_of::<[f32; N]>();
                for (row, bytes) in rows.zip(raw.chunks_exact(row_bytes)) {
                    // SAFETY: little-endian `[f32; N]` bytes; `row_bytes <= size_of_val(row)`.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), row.as_mut_ptr().cast::<u8>(), row_bytes) };
                }
            }
        })
        .ok_or(INVALID)?;
        r.take(taken)?;
        return Ok(tex);
    }
    get_packets(r, len, |r, at, n, value: [f32; N]| {
        if value.same(blank) {
            return Ok(());
        }
        let new_tiles = tex.write_run(at, n, value);
        r.charge(new_tiles * size_of::<Tile<N>>())
    })?;
    Ok(tex)
}

fn get_tiles_1<const N: usize>(
    r: &mut Reader<'_>,
    width: u32,
    height: u32,
    blank: Option<[f32; N]>,
) -> Result<TiledTex<N>> {
    let len = pixels(width, height)?;
    let mut tex: Option<TiledTex<N>> = None;
    let mut at = 0;
    while at < len {
        let n = usize::get(r)?;
        if n == 0 || n > len - at {
            return Err(INVALID);
        }
        let value = narrow::<N>(Codec::get(r)?);
        let tex = tex.get_or_insert_with(|| TiledTex::new(width, height, blank.unwrap_or(value)));
        if value.map(f32::to_bits) != tex.blank_value().map(f32::to_bits) {
            let new_tiles = tex.write_run(at, n, value);
            r.charge(new_tiles * std::mem::size_of::<Tile<N>>())?;
        }
        at += n;
    }
    tex.ok_or(INVALID)
}

fn get_tiled_or_lazy<const N: usize>(r: &mut Reader<'_>, default_fill: [f32; 4]) -> Result<TiledTex<N>> {
    let width = u32::get(r)?;
    let height = u32::get(r)?;
    if r.version != 1 {
        return get_tiles(r, width, height);
    }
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
    get_tiles_1(r, width, height, None)
}

/// A plane whose tiles count as unpainted where they hold `blank`. Older archives took the first texel for that value, painted or not,
/// and the eraser passes over unpainted tiles.
fn get_unpainted_at<const N: usize>(r: &mut Reader<'_>, blank: [f32; N]) -> Result<TiledTex<N>> {
    Ok(with_blank(get_tiled(r, Some(blank))?, blank))
}

fn with_blank<const N: usize>(tex: TiledTex<N>, blank: [f32; N]) -> TiledTex<N> {
    if tex.is_empty() || tex.blank_value().same(blank) { tex } else { TiledTex::from_tex2d(&tex.to_texture(), blank) }
}

impl Codec for BakedMap {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        match self.texels() {
            Texels::Even(color) => {
                out.push(0);
                color.put(out);
            }
            Texels::Gray(data, alpha) => {
                out.push(1);
                alpha.put(out);
                put_texels(data, out);
            }
            Texels::Color(data, alpha) => {
                out.push(2);
                alpha.put(out);
                put_texels(data, out);
            }
            Texels::Full(data) => {
                out.push(3);
                put_texels(data, out);
            }
            Texels::Wide(data) => {
                out.push(4);
                put_texels(data, out);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        if r.version == 1 {
            return Ok(Tex2D::get(r)?.into());
        }
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        let texels = match u8::get(r)? {
            0 => Texels::Even(Codec::get(r)?),
            kind @ (1 | 2) => {
                let alpha = f32::get(r)?;
                if kind == 1 { Texels::Gray(get_texels(r, len)?, alpha) } else { Texels::Color(get_texels(r, len)?, alpha) }
            }
            3 => Texels::Full(get_texels(r, len)?),
            4 => Texels::Wide(get_texels(r, len)?),
            _ => return Err(INVALID),
        };
        Ok(Self::from_texels(width, height, texels))
    }
}

impl Codec for BrushTextureStamp {
    fn put(&self, out: &mut Vec<u8>) {
        self.width.put(out);
        self.height.put(out);
        put_texels_as(&self.data, out, |&value| [value]);
        self.mapping.put(out);
        self.angle.put(out);
        self.scale.put(out);
        self.offset.put(out);
        self.mid_level.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let width = u32::get(r)?;
        let height = u32::get(r)?;
        let len = pixels(width, height)?;
        let data = if r.version >= 4 { get_texels_as(r, len, |[value]: [f32; 1]| value)? } else { Vec::<f32>::get(r)? };
        if data.len() != len {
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
    fn seen<'r, 'a>(r: &'r mut Reader<'a>) -> Option<&'r mut Seen<'a, Self>> {
        Some(&mut r.seen_alphas)
    }
}

/// Stands for no image in the lists that [`put_images`] returns.
const NO_IMAGE: u32 = u32::MAX;

/// Stores each distinct image once, and returns the place of every one of `images`.
fn put_images<'a, T: Codec + 'a>(images: impl Iterator<Item = Option<&'a Arc<T>>>, out: &mut Vec<u8>) -> Vec<u32> {
    let mut places = HashMap::new();
    let mut stored: Vec<std::ops::Range<usize>> = Vec::new();
    let mut by_hash: HashMap<(usize, u64), Vec<u32>> = HashMap::new();
    let mut bytes = Vec::new();
    let hash_slice = |s: &[u8]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let chunks = s.chunks_exact(8);
        let rem = chunks.remainder();
        for c in chunks {
            h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x1000_0000_01b3);
        }
        for &b in rem {
            h = (h ^ u64::from(b)).wrapping_mul(0x1000_0000_01b3);
        }
        h
    };
    let of_images = images
        .map(|image| {
            let Some(image) = image else { return NO_IMAGE };
            *places.entry(Arc::as_ptr(image)).or_insert_with(|| {
                let start = bytes.len();
                image.put(&mut bytes);
                let slice = &bytes[start..];
                let key = (slice.len(), hash_slice(slice));
                let bucket = by_hash.entry(key).or_default();
                if let Some(&place) = bucket.iter().find(|&&place| &bytes[stored[place as usize].clone()] == slice) {
                    bytes.truncate(start);
                    return place;
                }
                let place = stored.len() as u32;
                stored.push(start..bytes.len());
                bucket.push(place);
                place
            })
        })
        .collect();
    stored.len().put(out);
    out.append(&mut bytes);
    of_images
}

fn image_at<T>(images: &[Arc<T>], place: u32) -> Result<Option<Arc<T>>> {
    if place == NO_IMAGE {
        return Ok(None);
    }
    images.get(place as usize).cloned().map(Some).ok_or(INVALID)
}

fn put_strokes(strokes: &[RecordedPaintStroke], out: &mut Vec<u8>) {
    let refs: Vec<&RecordedPaintStroke> = strokes.iter().collect();
    put_stroke_refs(&refs, out);
}

fn put_stroke_refs(strokes: &[&RecordedPaintStroke], out: &mut Vec<u8>) {
    let maps = put_images(strokes.iter().map(|stroke| stroke.maps.as_ref()), out);
    let alphas = put_images(strokes.iter().map(|stroke| stroke.brush_alpha.as_ref()), out);
    strokes.len().put(out);
    for ((stroke, maps), alpha) in strokes.iter().zip(maps).zip(alphas) {
        // Match `record!(RecordedPaintStroke { ... })` wire layout with `brush_alpha = None` and `maps = None` without cloning `dabs`.
        stroke.layer_id.put(out);
        stroke.brush.put(out);
        stroke.hardness.put(out);
        stroke.alignment.put(out);
        stroke.tiling.put(out);
        stroke.sym_origin.put(out);
        stroke.radial_count.put(out);
        stroke.radial_axis.put(out);
        stroke.eraser.put(out);
        stroke.face_group.put(out);
        false.put(out);
        stroke.brush_angle_rad.put(out);
        false.put(out);
        stroke.dabs.put(out);
        maps.put(out);
        alpha.put(out);
        stroke.continues.put(out);
    }
}

fn get_strokes(r: &mut Reader<'_>) -> Result<Vec<RecordedPaintStroke>> {
    if r.version == 1 {
        return Codec::get(r);
    }
    let maps = Vec::<Arc<PbrTextureSet>>::get(r)?;
    let alphas = Vec::<Arc<BrushTextureStamp>>::get(r)?;
    let count = r.count()?;
    r.charge(count * size_of::<RecordedPaintStroke>())?;
    (0..count)
        .map(|i| {
            let mut stroke = RecordedPaintStroke::get(r)?;
            stroke.maps = image_at(&maps, Codec::get(r)?)?;
            stroke.brush_alpha = image_at(&alphas, Codec::get(r)?)?;
            stroke.continues = Codec::get(r)?;
            if stroke.continues && i == 0 { Err(INVALID) } else { Ok(stroke) }
        })
        .collect()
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
    for size in set.planes().map(|plane| plane.size()).into_iter().chain(set.custom().values().map(TexelPlane::size)) {
        if size != (width, height) {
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

impl Codec for StrokePicture {
    fn put(&self, out: &mut Vec<u8>) {
        [self.width, self.height, self.components].into_iter().for_each(|n| n.put(out));
        self.srgb.put(out);
        match &self.values {
            StoredValues::Bits8(values) => {
                out.push(0);
                put_bytes(values, 1, out);
            }
            StoredValues::Bits16(values) => {
                const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
                out.push(1);
                // SAFETY: little-endian platform asserted above; `[u16]` has no padding.
                let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values.as_slice())) };
                put_bytes(bytes, 2, out);
            }
            StoredValues::Float(values) => {
                const { assert!(cfg!(target_endian = "little"), "Archives are little endian") };
                out.push(2);
                // SAFETY: little-endian platform asserted above; `[f32]` has no padding.
                let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values.as_slice())) };
                put_bytes(bytes, 4, out);
            }
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let (width, height, components, srgb) = (u32::get(r)?, u32::get(r)?, u32::get(r)?, bool::get(r)?);
        if !(1..=4).contains(&components) {
            return Err(INVALID);
        }
        let len = pixels(width, height)?.checked_mul(components as usize).ok_or(LARGE)?;
        let depth = u8::get(r)?;
        let values = match depth {
            0 => StoredValues::Bits8(r.read_le_vec(len)?),
            1 => StoredValues::Bits16(r.read_le_vec(len)?),
            2 => StoredValues::Float(r.read_le_vec(len)?),
            _ => return Err(INVALID),
        };
        Ok(Self { width, height, components, srgb, values })
    }
}

impl Codec for StepContent {
    fn put(&self, out: &mut Vec<u8>) {
        self.channels.put(out);
        self.alpha.blank_value().put(out);
        self.alpha.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let channels = Codec::get(r)?;
        let blank = Codec::get(r)?;
        Ok(Self { channels, alpha: Arc::new(with_blank(TiledTex::get(r)?, blank)) })
    }
}

record!(MaskStroke {
    dabs, value, radius, strength, falloff, symmetry, sym_origin, radial_count, radial_axis, front_face, hardness, face_group,
    brush_angle_rad
}; brush_alpha: None);

/// The place of a picture that is not there.
const NO_PICTURE: u32 = u32::MAX;

/// Writes the steps of all layers. What `steps_blob` only names comes before: pictures, finished texels, and the strokes of the
/// brush, whose images are stored once for all of them.
fn put_steps(lists: &[(u32, bool, Arc<LayerSteps>)], out: &mut Vec<u8>) {
    let steps = || lists.iter().flat_map(|(.., steps)| &steps.steps);
    let (mut painted, mut masked) = (Vec::new(), Vec::new());
    for step in steps() {
        match &step.kind {
            StepKind::Painted(records) => painted.extend(records.iter()),
            StepKind::PaintedMask(records) => masked.extend(records.iter()),
            _ => {}
        }
    }
    put_stroke_refs(&painted, out);
    let alphas = put_images(masked.iter().map(|stroke| stroke.brush_alpha.as_ref()), out);
    masked.len().put(out);
    for (stroke, alpha) in masked.iter().zip(alphas) {
        stroke.put(out);
        alpha.put(out);
    }
    let pictures = steps_blob::pictures_of(&steps().cloned().collect::<Vec<_>>());
    pictures.put(out);
    let mut picture_places: crate::det_hash::DetHashMap<usize, u32> =
        crate::det_hash::det_map_with_capacity(pictures.len());
    for (at, known) in pictures.iter().enumerate() {
        picture_places.entry(Arc::as_ptr(known) as usize).or_insert(at as u32);
    }
    let place = |picture: &Arc<StrokePicture>| {
        picture_places.get(&(Arc::as_ptr(picture) as usize)).copied().unwrap_or(NO_PICTURE)
    };
    lists.len().put(out);
    for (layer_id, of_mask, steps) in lists {
        layer_id.put(out);
        of_mask.put(out);
        steps_blob::pictures_of(&steps.steps).iter().map(place).collect::<Vec<_>>().put(out);
        steps.steps.len().put(out);
        for step in &steps.steps {
            match &step.kind {
                StepKind::Strokes(_) => out.push(0),
                StepKind::Pixels(pixels) => match &**pixels {
                    StepPixels::Texels(content) => {
                        out.push(1);
                        content.put(out);
                    }
                    StepPixels::Pictures(shown) => {
                        out.push(2);
                        shown.len().put(out);
                        for picture in shown {
                            steps_blob::plane_code(&picture.plane).put(out);
                            steps_blob::plane_name(&picture.plane).to_owned().put(out);
                            place(&picture.pixels).put(out);
                            picture.coverage.as_ref().map_or(NO_PICTURE, place).put(out);
                        }
                    }
                },
                StepKind::Patch(patch) => {
                    out.push(3);
                    patch.after.put(out);
                    patch.which.len().put(out);
                    out.reserve(patch.which.len() * (4 + TILE_TEXELS / 8));
                    for (tile, bits) in &patch.which {
                        tile.put(out);
                        #[cfg(target_endian = "little")]
                        {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(bits.as_ptr() as *const u8, TILE_TEXELS / 8)
                            };
                            out.extend_from_slice(bytes);
                        }
                        #[cfg(not(target_endian = "little"))]
                        out.extend(bits.iter().flat_map(|word| word.to_le_bytes()));
                    }
                }
                StepKind::Painted(records) => {
                    out.push(4);
                    records.len().put(out);
                }
                StepKind::PaintedMask(records) => {
                    out.push(5);
                    records.len().put(out);
                }
            }
        }
        let bytes = steps_blob::write_steps(steps.start, &steps.steps);
        bytes.len().put(out);
        out.extend_from_slice(&bytes);
    }
}

fn get_content(r: &mut Reader<'_>, size: (u32, u32)) -> Result<StepContent> {
    let content = StepContent::get(r)?;
    check_maps(&*content.channels, size.0, size.1)?;
    if content.size() == size { Ok(content) } else { Err(INVALID) }
}

fn get_patch(r: &mut Reader<'_>, size: (u32, u32)) -> Result<StepPatch> {
    let after = get_content(r, size)?;
    let mut which = Vec::new();
    for _ in 0..r.count()? {
        let tile = u32::get(r)?;
        if tile as usize >= after.alpha.tile_count() {
            return Err(INVALID);
        }
        let mut bits = Box::new([0u64; TILE_TEXELS / 64]);
        let raw = r.take(TILE_TEXELS / 8)?;
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), bits.as_mut_ptr() as *mut u8, TILE_TEXELS / 8);
        }
        #[cfg(not(target_endian = "little"))]
        for (word, bytes) in bits.iter_mut().zip(raw.chunks_exact(8)) {
            *word = bytes.try_into().map(u64::from_le_bytes).map_err(|_| INVALID)?;
        }
        which.push((tile, bits));
    }
    Ok(StepPatch { after, which })
}

/// The next records of a step that has `count` of them.
fn next_records<T>(records: &mut std::vec::IntoIter<T>, count: usize) -> Result<Arc<Vec<T>>> {
    if count == 0 || count > records.len() { Err(INVALID) } else { Ok(Arc::new(records.by_ref().take(count).collect())) }
}

fn get_steps(r: &mut Reader<'_>, layers: &mut [MaterialLayer], size: (u32, u32)) -> Result<()> {
    let mut painted = get_strokes(r)?.into_iter();
    let alphas = Vec::<Arc<BrushTextureStamp>>::get(r)?;
    let count = r.count()?;
    r.charge(count * size_of::<MaskStroke>())?;
    let mut masked = Vec::new();
    for _ in 0..count {
        let stroke = MaskStroke::get(r)?;
        masked.push(MaskStroke { brush_alpha: image_at(&alphas, Codec::get(r)?)?, ..stroke });
    }
    let mut masked = masked.into_iter();
    let pictures = Vec::<Arc<StrokePicture>>::get(r)?;
    let picture = |at: u32| pictures.get(at as usize).cloned().ok_or(INVALID);
    for _ in 0..r.count()? {
        let (layer_id, of_mask) = (u32::get(r)?, bool::get(r)?);
        let shown = Vec::<u32>::get(r)?.into_iter().map(picture).collect::<Result<Vec<_>>>()?;
        let mut known = Vec::new();
        for _ in 0..r.count()? {
            let kind = match u8::get(r)? {
                0 => StepKind::Strokes(Arc::default()),
                1 => StepKind::Pixels(Arc::new(StepPixels::Texels(get_content(r, size)?))),
                2 => {
                    let mut all = Vec::new();
                    for _ in 0..r.count()? {
                        let (code, name) = (u32::get(r)?, String::get(r)?);
                        let plane = steps_blob::plane_of(code, &name).ok_or(INVALID)?;
                        let pixels = picture(Codec::get(r)?)?;
                        let coverage = Some(u32::get(r)?).filter(|&at| at != NO_PICTURE).map(picture).transpose()?;
                        all.push(StepPicture { plane, pixels, coverage });
                    }
                    StepKind::Pixels(Arc::new(StepPixels::Pictures(all)))
                }
                3 => StepKind::Patch(Arc::new(get_patch(r, size)?)),
                4 => StepKind::Painted(next_records(&mut painted, usize::get(r)?)?),
                5 => StepKind::PaintedMask(next_records(&mut masked, usize::get(r)?)?),
                _ => return Err(INVALID),
            };
            known.push(LayerStep::new("", kind));
        }
        let bytes = r.count()?;
        let read = steps_blob::read_kept(r.take(bytes)?, &known, &shown, of_mask).ok_or(INVALID)?;
        let layer = find_layer_mut(layers, layer_id).ok_or(INVALID)?;
        if !layer.keep_steps(of_mask, read.start, read.steps) {
            return Err(INVALID);
        }
    }
    Ok(())
}

/// The paint of a stack as it was at one moment, to be archived while the stack is painted on. It shares its texels with the
/// stack, so taking one takes no time to speak of.
pub struct PaintSnapshot {
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    next_id: u32,
    active_face_group: Option<i32>,
    seam_blend_px: u32,
    color_depth: ColorDepth,
    color_space: ColorSpace,
    hdr_unclamped: bool,
    height_normal_strength: f32,
    custom_channels: BTreeMap<String, CustomChannelSpec>,
    layers: Vec<MaterialLayer>,
    recorded_strokes: Vec<RecordedPaintStroke>,
    mesh_maps: HashMap<MeshMapKind, BakedMap>,
}

/// The layers without what is only worked out from them.
fn without_caches(layers: &[MaterialLayer]) -> Vec<MaterialLayer> {
    let kind = |layer: &MaterialLayer| match &layer.kind {
        MaterialLayerKind::Group { children, pass_through } => {
            MaterialLayerKind::Group { children: without_caches(children), pass_through: *pass_through }
        }
        other => other.clone(),
    };
    let copy = |layer: &MaterialLayer| MaterialLayer {
        id: layer.id,
        name: layer.name.clone(),
        visible: layer.visible,
        opacity: layer.opacity,
        blend_mode: layer.blend_mode,
        channels: layer.channels,
        channel_overrides: layer.channel_overrides.clone(),
        projection: layer.projection,
        triplanar_hardness: layer.triplanar_hardness,
        projection_tiling: layer.projection_tiling,
        uv_offset: layer.uv_offset,
        uv_rotation_rad: layer.uv_rotation_rad,
        tile_edge_blend: layer.tile_edge_blend,
        kind: kind(layer),
        mask: layer.mask.clone(),
        filters: layer.filters.clone(),
        anchor_name: layer.anchor_name.clone(),
        steps: layer.steps.clone(),
        cached_mask: None,
        cached_pbr: None,
        cache_dirty: true,
        mask_touched: false,
    };
    layers.iter().map(copy).collect()
}

impl PaintSnapshot {
    pub fn to_archive(&self) -> Vec<u8> {
        let steps = all_steps(&self.layers);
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
        put_strokes(&self.recorded_strokes, out);
        // Keep baked maps verbatim. Their generation may depend on a mesh no longer present.
        let mut maps: Vec<_> = self.mesh_maps.iter().collect();
        maps.sort_by_key(|(kind, _)| **kind as u32);
        maps.len().put(out);
        for (kind, map) in maps {
            kind.put(out);
            map.put(out);
        }
        put_steps(&steps, out);
        bytes
    }
}

impl MaterialLayerStack {
    pub fn to_archive(&self) -> Vec<u8> {
        self.snapshot().to_archive()
    }

    pub fn snapshot(&self) -> PaintSnapshot {
        PaintSnapshot {
            width: self.width,
            height: self.height,
            udim_cols: self.udim_cols,
            udim_rows: self.udim_rows,
            next_id: self.next_id,
            active_face_group: self.active_face_group,
            seam_blend_px: self.seam_blend_px,
            color_depth: self.color_depth,
            color_space: self.color_space,
            hdr_unclamped: self.hdr_unclamped,
            height_normal_strength: self.height_normal_strength,
            custom_channels: self.custom_channels.clone(),
            layers: without_caches(&self.layers),
            recorded_strokes: self.recorded_strokes.clone(),
            mesh_maps: self.mesh_maps.clone(),
        }
    }

    pub fn from_archive(bytes: &[u8]) -> Result<Self> {
        let version = match bytes.split_first_chunk() {
            Some((MAGIC_1, _)) => 1,
            Some((MAGIC_2, _)) => 2,
            Some((MAGIC_3, _)) => 3,
            Some((MAGIC, _)) => 4,
            _ => return Err(INVALID),
        };
        let r = &mut Reader::new(&bytes[MAGIC.len()..], version);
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
        let composite = pixels(width, height)?.checked_mul(COMPOSITE_BYTES).ok_or(LARGE)?;
        r.charge(composite)?;
        // Creating the stack ends the program if there is no memory for it, so ask first.
        Vec::<u8>::new().try_reserve_exact(composite).map_err(|_| LARGE)?;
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
        let mut layers = Vec::<MaterialLayer>::get(r)?;
        check_layers(&layers, width, height, next)?;
        let mut recorded_strokes = get_strokes(r)?;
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
            let map = BakedMap::get(r)?;
            if (map.width, map.height) != (width, height) || mesh_maps.insert(kind, map).is_some() {
                return Err(INVALID);
            }
        }
        // Version 1 lists the records that go on with the stroke before them at the end, and stores no images for them.
        if version == 1 && !r.bytes.is_empty() {
            for i in Vec::<usize>::get(r)? {
                let before = i.checked_sub(1).and_then(|before| recorded_strokes.get(before)).ok_or(INVALID)?;
                let (maps, brush_alpha) = (before.maps.clone(), before.brush_alpha.clone());
                let stroke = recorded_strokes.get_mut(i).ok_or(INVALID)?;
                (stroke.maps, stroke.brush_alpha, stroke.continues) = (maps, brush_alpha, true);
            }
        }
        if version >= 3 {
            get_steps(r, &mut layers, (width, height))?;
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
        }.into());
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

    fn sample() -> MaterialLayerStack {
        let mut stack = MaterialLayerStack::new_udim(16, 8, 2, 1);
        let id = stack.add_fill_layer("Metal", [1.1, 0.2, 0.3, 1.0], 0.4, 0.5, 0.6);
        let paint = stack.add_paint_layer("Paint");
        stack.get_layer_mut(id).unwrap().mask = MaskStack::black(32, 8);
        if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut stack.get_layer_mut(paint).unwrap().kind {
            Arc::make_mut(channels).base_color.data[3] = [0.8, -0.0, 7.5, 1.];
            Arc::make_mut(paint_alpha).data[3] = [1.; 4];
        }
        let mut occlusion = Tex2D::new(32, 8, [0.0, 0.0, 0.0, 1.0]);
        occlusion.data.iter_mut().enumerate().for_each(|(i, px)| *px = [i as f32 / 256.0, i as f32 / 256.0, i as f32 / 256.0, 1.0]);
        stack.mesh_maps.insert(MeshMapKind::AmbientOcclusion, occlusion.into());
        let alpha = Arc::new(BrushTextureStamp {
            width: 4, height: 2, data: (0..8).map(|i| i as f32 / 8.0).collect(),
            mapping: TextureMappingMode::Tiled, angle: 0.5, scale: [1.0; 2], offset: [0.0; 2], mid_level: 0.25,
        });
        let maps = Arc::new(PbrTextureSet::new(4, 4));
        for (layer_id, continues) in [(paint, false), (paint, true), (paint, false)] {
            stack.recorded_strokes.push(RecordedPaintStroke {
                layer_id, brush: Default::default(), hardness: 0.5, alignment: BrushAlignment::Uv, tiling: 2.0,
                sym_origin: [0.0; 3], radial_count: 1, radial_axis: 2, eraser: false, face_group: None,
                brush_alpha: Some(alpha.clone()), brush_angle_rad: 0.1, maps: Some(maps.clone()), dabs: Vec::new(), continues,
            });
        }
        stack
    }

    /// [`sample`] with a layer and a mask that keep their steps.
    fn sample_with_steps() -> MaterialLayerStack {
        let mut stack = sample();
        let picture = |components: u32, values: StoredValues| Arc::new(StrokePicture { width: 3, height: 2, components, srgb: false, values });
        let colors = picture(3, StoredValues::Bits16((0..18).map(|i| i * 3000).collect()));
        let gray = picture(1, StoredValues::Float(vec![0.0, 0.5, 0.5, 0.5, 1.0, 0.25]));
        let cover = picture(1, StoredValues::Bits8(vec![0, 9, 9, 9, 255, 3]));
        let step = |plane, pixels: &Arc<StrokePicture>| {
            let shown = StepPicture { plane, pixels: pixels.clone(), coverage: Some(cover.clone()) };
            LayerStep::new("Step", StepKind::Pixels(Arc::new(StepPixels::Pictures(vec![shown]))))
        };
        let paint = stack.layers[1].id;
        assert!(stack.get_layer_mut(paint).unwrap().keep_steps(false, 0.0, vec![step(LayerPlane::BaseColor, &colors)]));
        assert!(stack.layers[0].keep_steps(true, 0.5, vec![step(LayerPlane::Mask, &gray)]));
        stack
    }

    /// `paint-v2.bin` and `paint-v3.bin` are what the last version that wrote them made of [`sample`] and [`sample_with_steps`].
    /// What is painted while a snapshot is being archived is not in it.
    #[test]
    fn a_snapshot_stays_as_it_was_taken() {
        let mut stack = sample();
        let before = stack.to_archive();
        let snapshot = stack.snapshot();
        stack.add_paint_layer("Later");
        for layer in &mut stack.layers {
            if let MaterialLayerKind::Paint { channels, .. } = &mut layer.kind {
                std::sync::Arc::make_mut(channels).base_color.data[3] = [0.1, 0.2, 0.3, 1.];
            }
        }
        assert!(stack.to_archive() != before);
        assert!(snapshot.to_archive() == before);
    }

    #[test]
    fn archives_without_packed_blocks_still_open() {
        let (v2, v3) = (include_bytes!("fixtures/paint-v2.bin"), include_bytes!("fixtures/paint-v3.bin"));
        assert!(v2.starts_with(MAGIC_2) && v3.starts_with(MAGIC_3));
        for (old, new) in [(&v2[..], sample()), (&v3[..], sample_with_steps())] {
            let new = new.to_archive();
            assert!(MaterialLayerStack::from_archive(old).unwrap().to_archive() == new);
            assert!(MaterialLayerStack::from_archive(&new).unwrap().to_archive() == new);
            for n in 0..old.len() {
                assert!(MaterialLayerStack::from_archive(&old[..n]).is_err());
            }
            for n in 0..new.len() {
                assert!(MaterialLayerStack::from_archive(&new[..n]).is_err());
            }
        }
    }

    /// `paint-v1.bin` is what the last version that wrote `DMPAINT1` made of [`sample`].
    #[test]
    fn a_version_1_archive_still_opens() {
        let old = include_bytes!("fixtures/paint-v1.bin");
        assert!(old.starts_with(MAGIC_1));
        let stack = MaterialLayerStack::from_archive(old).unwrap();
        assert_eq!(stack.to_archive(), MaterialLayerStack::from_archive(&sample().to_archive()).unwrap().to_archive());
        let [first, second, third] = &stack.recorded_strokes[..] else { panic!("three strokes") };
        assert!(second.continues && !third.continues);
        for other in [second, third] {
            assert!(Arc::ptr_eq(first.maps.as_ref().unwrap(), other.maps.as_ref().unwrap()));
            assert!(Arc::ptr_eq(first.brush_alpha.as_ref().unwrap(), other.brush_alpha.as_ref().unwrap()));
        }
        for n in 0..old.len() {
            assert!(MaterialLayerStack::from_archive(&old[..n]).is_err() || n + 8 == old.len());
        }
    }

    #[test]
    fn strokes_store_their_images_once() {
        let mut stack = sample();
        let once = stack.to_archive().len();
        let mut again = stack.recorded_strokes[0].clone();
        // Equal images count as one, even if each stroke loaded its own.
        again.maps = again.maps.map(|maps| Arc::new((*maps).clone()));
        again.brush_alpha = again.brush_alpha.map(|alpha| Arc::new((*alpha).clone()));
        stack.recorded_strokes.extend(std::iter::repeat_n(again, 50));
        let bytes = stack.to_archive();
        assert!(bytes.len() < once + 50 * 250, "{} from {once}", bytes.len());
        let loaded = MaterialLayerStack::from_archive(&bytes).unwrap();
        assert_eq!(loaded.recorded_strokes.len(), 53);
        assert!(Arc::ptr_eq(loaded.recorded_strokes[0].maps.as_ref().unwrap(), loaded.recorded_strokes[52].maps.as_ref().unwrap()));
        assert_eq!(loaded.to_archive(), bytes);
    }

    #[test]
    fn forty_tiles_of_the_largest_size_fit() {
        assert_eq!(pixels(4096 * 10, 4096 * 4), Ok(MAX_PIXELS));
        assert!(MAX_PIXELS * COMPOSITE_BYTES < 64 << 30);
        assert!(pixels(4096 * 10 + 1, 4096).is_err());
    }

    #[test]
    fn textures_come_back_bit_by_bit_and_take_only_the_numbers_they_need() {
        fn same(tex: Tex2D, bytes_per_texel: usize) {
            let mut bytes = Vec::new();
            tex.put(&mut bytes);
            assert!(bytes.len() <= 80 + tex.data.len() * bytes_per_texel, "{}", bytes.len());
            let copy = Tex2D::get(&mut Reader::new(&bytes, 4)).unwrap();
            assert_eq!((copy.width, copy.height), (tex.width, tex.height));
            let bits = |tex: &Tex2D| tex.data.iter().map(|px| px.map(f32::to_bits)).collect::<Vec<_>>();
            assert_eq!(bits(&copy), bits(&tex));
        }
        let of = |texel: fn(f32) -> [f32; 4]| {
            let mut tex = Tex2D::new(70, 9, [0.0; 4]);
            tex.data.iter_mut().enumerate().for_each(|(i, px)| *px = texel((i / 3) as f32));
            tex
        };
        same(of(|v| [v, v, v, 1.0]), 4);
        same(of(|v| [v, -0.0, 2.0, 1.0]), 6);
        same(of(|v| [v, 0.0, f32::NAN, v]), 8);
        same(Tex2D::new(70, 9, [0.25; 4]), 0);
        same(Tex2D::empty(70, 9), 0);

        let mut mask = TiledTex::new(130, 70, [0.0]);
        for (texel, value) in [(5, 0.25), (6, 0.25), (129, 1.0), (9000, -0.0)] {
            mask.data[texel] = [value];
        }
        let mut bytes = Vec::new();
        mask.put(&mut bytes);
        assert!(bytes.len() < 400, "{}", bytes.len());
        let copy = <TiledTex<1>>::get(&mut Reader::new(&bytes, 4)).unwrap();
        assert_eq!(copy.painted_tile_count(), mask.painted_tile_count());
        assert!((0..130 * 70).all(|i| copy.data[i][0].to_bits() == mask.data[i][0].to_bits()));
    }
}
