//! The texels that the steps of a layer work on, and how one step is laid over another.

use super::*;
use crate::strokes::{TileAmounts, V3};
use crate::tiled_tex::{TILE_TEXELS, TileSlots};
use std::sync::Arc;

/// How a step is mixed with those below it in the same layer or mask.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepBlend {
    #[default]
    Normal = 0,
    Darken = 1,
    Multiply = 2,
    ColorBurn = 3,
    LinearBurn = 4,
    Lighten = 5,
    Screen = 6,
    ColorDodge = 7,
    Add = 8,
    Overlay = 9,
    SoftLight = 10,
    HardLight = 11,
    VividLight = 12,
    LinearLight = 13,
    PinLight = 14,
    Difference = 15,
    Exclusion = 16,
    Divide = 17,
    InverseDivide = 18,
    Subtract = 19,
    InverseSubtract = 20,
    SignedAdd = 21,
}

fn divided(a: f32, b: f32) -> f32 {
    if b == 0.0 { 1.0 } else { (a / b).clamp(0.0, 1.0) }
}

fn burnt(below: f32, new: f32) -> f32 {
    if new <= 0.0 { 0.0 } else { (1.0 - (1.0 - below) / new).clamp(0.0, 1.0) }
}

fn dodged(below: f32, new: f32) -> f32 {
    if new >= 1.0 { 1.0 } else { (below / (1.0 - new)).clamp(0.0, 1.0) }
}

fn hard_light(below: f32, new: f32) -> f32 {
    if new < 0.5 { 2.0 * below * new } else { 1.0 - 2.0 * (1.0 - below) * (1.0 - new) }
}

impl StepBlend {
    pub fn from_u32(code: u32) -> Option<Self> {
        use StepBlend::*;
        const ALL: [StepBlend; 22] = [
            Normal, Darken, Multiply, ColorBurn, LinearBurn, Lighten, Screen, ColorDodge, Add, Overlay, SoftLight, HardLight, VividLight,
            LinearLight, PinLight, Difference, Exclusion, Divide, InverseDivide, Subtract, InverseSubtract, SignedAdd,
        ];
        ALL.get(code as usize).copied()
    }

    fn mix(self, below: f32, new: f32) -> f32 {
        match self {
            Self::Normal => new,
            Self::Darken => below.min(new),
            Self::Multiply => below * new,
            Self::ColorBurn => burnt(below, new),
            Self::LinearBurn => below + new - 1.0,
            Self::Lighten => below.max(new),
            Self::Screen => below + new - below * new,
            Self::ColorDodge => dodged(below, new),
            Self::Add => below + new,
            Self::Overlay => hard_light(new, below),
            Self::SoftLight if new < 0.5 => 2.0 * below * new + below * below * (1.0 - 2.0 * new),
            Self::SoftLight => below.max(0.0).sqrt() * (2.0 * new - 1.0) + 2.0 * below * (1.0 - new),
            Self::HardLight => hard_light(below, new),
            Self::VividLight if new < 0.5 => burnt(below, 2.0 * new),
            Self::VividLight => dodged(below, 2.0 * new - 1.0),
            Self::LinearLight => (below + 2.0 * new - 1.0).clamp(0.0, 1.0),
            Self::PinLight if new < 0.5 => below.min(2.0 * new),
            Self::PinLight => below.max(2.0 * new - 1.0),
            Self::Difference => (below - new).abs(),
            Self::Exclusion => below + new - 2.0 * below * new,
            Self::Divide => divided(below, new),
            Self::InverseDivide => divided(new, below),
            Self::Subtract => below - new,
            Self::InverseSubtract => new - below,
            Self::SignedAdd => below + 2.0 * new - 1.0,
        }
    }
}

/// Texels in the form of a paint layer. A mask is its roughness, with the coverage that goes with it.
#[derive(Debug, Clone)]
pub struct StepContent {
    pub(super) channels: Arc<PaintChannels>,
    pub(super) alpha: Arc<TiledTex>,
}

/// A single number per texel, taken from a tile whose texels have `stride` numbers.
#[derive(Clone, Copy)]
struct Column {
    stride: usize,
    offset: usize,
}

/// Where the numbers of a plane are in a tile, and where its coverage is.
#[derive(Clone, Copy)]
struct Place {
    values: Column,
    count: usize,
    coverage: Column,
}

fn place_of(plane: &LayerPlane) -> Option<Place> {
    let of = |stride, offset, count, coverage| Place { values: Column { stride, offset }, count, coverage: Column { stride: 4, offset: coverage } };
    Some(match plane {
        LayerPlane::Mask | LayerPlane::Roughness => of(1, 0, 1, 2),
        LayerPlane::BaseColor => of(4, 0, 3, 0),
        LayerPlane::Ao => of(1, 0, 1, 0),
        LayerPlane::Metallic => of(2, 0, 1, 1),
        LayerPlane::Height => of(1, 0, 1, 3),
        LayerPlane::Normal => of(4, 0, 3, 3),
        LayerPlane::Emissive | LayerPlane::Custom(_) => of(4, 0, 3, 3),
        LayerPlane::Alpha => Place { values: Column { stride: 4, offset: 3 }, count: 1, coverage: Column { stride: 2, offset: 1 } },
    })
}

/// The number in [`PaintChannels::alpha`] or the plane that holds the coverage of `plane`. Planes with the same one share it.
fn coverage_plane(plane: &LayerPlane) -> (u32, &str) {
    match plane {
        LayerPlane::BaseColor | LayerPlane::Ao => (0, ""),
        LayerPlane::Metallic => (1, ""),
        LayerPlane::Roughness | LayerPlane::Mask => (2, ""),
        LayerPlane::Height | LayerPlane::Normal => (3, ""),
        LayerPlane::Alpha => (4, ""),
        LayerPlane::Emissive => (5, ""),
        LayerPlane::Custom(name) => (6, name),
    }
}

/// Unchecked access to the tiles of a content, for threads that each keep to their own tiles.
struct ContentSlots {
    alpha: TileSlots,
    base_color: TileSlots,
    metallic: TileSlots<2>,
    roughness: TileSlots<1>,
    height: TileSlots<1>,
    normal: TileSlots,
    ao: TileSlots<1>,
    emissive: TileSlots,
    custom: Vec<(String, TileSlots)>,
}

impl ContentSlots {
    /// The numbers of a tile, or none for a plane without texels.
    ///
    /// # Safety
    /// The content is alive and unborrowed, no other thread uses the tile, and an earlier result for it is no longer used.
    #[allow(clippy::mut_from_ref)]
    unsafe fn values(&self, plane: &LayerPlane, tile: usize) -> Option<&mut [f32]> {
        fn flat<'a, const N: usize>(slots: TileSlots<N>, tile: usize) -> Option<&'a mut [f32]> {
            // SAFETY: as the caller promises.
            (tile < slots.len()).then(|| unsafe { (*slots.write(tile)).as_flattened_mut() })
        }
        match plane {
            LayerPlane::Mask | LayerPlane::Roughness => flat(self.roughness, tile),
            LayerPlane::BaseColor | LayerPlane::Alpha => flat(self.base_color, tile),
            LayerPlane::Metallic => flat(self.metallic, tile),
            LayerPlane::Height => flat(self.height, tile),
            LayerPlane::Normal => flat(self.normal, tile),
            LayerPlane::Ao => flat(self.ao, tile),
            LayerPlane::Emissive => flat(self.emissive, tile),
            LayerPlane::Custom(name) => flat(self.custom.iter().find(|(known, _)| **known == **name)?.1, tile),
        }
    }

    /// # Safety
    /// As for [`Self::values`].
    #[allow(clippy::mut_from_ref)]
    unsafe fn coverage(&self, plane: &LayerPlane, tile: usize) -> Option<&mut [f32]> {
        // SAFETY: as the caller promises.
        unsafe {
            match plane {
                LayerPlane::Alpha => self.values(&LayerPlane::Metallic, tile),
                LayerPlane::Emissive | LayerPlane::Custom(_) => self.values(plane, tile),
                _ => (tile < self.alpha.len()).then(|| (*self.alpha.write(tile)).as_flattened_mut()),
            }
        }
    }
}

/// What is laid over a tile of one plane.
enum Source<'a> {
    Plain([f32; 3]),
    Colors(&'a [V3; TILE_TEXELS]),
    Texels(&'a [f32], Column),
}

struct Laid<'a> {
    plane: &'a LayerPlane,
    source: Source<'a>,
    /// How much of the new paint covers each texel, before `opacity`.
    amounts: (&'a [f32], Column),
    opacity: f32,
    blend: StepBlend,
    rows: (usize, usize),
}

const SIDE: usize = 1 << DIRTY_TILE_SHIFT;
const AMOUNTS: Column = Column { stride: 1, offset: 0 };

/// Lays several planes over a tile that cover it together: each is mixed with what was below all of them.
///
/// # Safety
/// As for [`ContentSlots::values`].
unsafe fn lay(slots: &ContentSlots, tile: usize, laid: &[Laid], is_mask: bool) {
    let mut done_mask = 0u8;
    let mut done_custom: Vec<&str> = Vec::new();
    let (mut before, mut after) = ([0.0f32; TILE_TEXELS], [0.0f32; TILE_TEXELS]);
    for first in laid {
        let shared = coverage_plane(first.plane);
        if shared.0 < 6 {
            let bit = 1u8 << shared.0;
            if (done_mask & bit) != 0 {
                continue;
            }
            done_mask |= bit;
        } else {
            if done_custom.contains(&shared.1) {
                continue;
            }
            done_custom.push(shared.1);
        }
        let Some(place) = place_of(first.plane) else { continue };
        let (mut row_min, mut row_max) = first.rows;
        for other in laid {
            if coverage_plane(other.plane) == shared {
                row_min = row_min.min(other.rows.0);
                row_max = row_max.max(other.rows.1);
            }
        }
        let span_start = (row_min * SIDE).min(TILE_TEXELS);
        let span_end = ((row_max + 1) * SIDE).min(TILE_TEXELS);
        if span_start >= span_end {
            continue;
        }
        // SAFETY: as the caller promises. No two of the borrowed tiles are in use at the same time.
        let Some(coverage) = (unsafe { slots.coverage(first.plane, tile) }) else { continue };
        let at = |texel: usize, column: Column| texel * column.stride + column.offset;
        for texel in span_start..span_end {
            before[texel] = coverage[at(texel, place.coverage)];
        }
        after[span_start..span_end].copy_from_slice(&before[span_start..span_end]);
        for laid in laid.iter().filter(|laid| coverage_plane(laid.plane) == shared) {
            let Some(place) = place_of(laid.plane) else { continue };
            let Some(values) = (unsafe { slots.values(laid.plane, tile) }) else { continue };
            let is_normal = laid.blend == StepBlend::Normal;
            let blend = laid.blend;
            let opacity = laid.opacity;
            let t_start = (laid.rows.0 * SIDE).min(TILE_TEXELS);
            let t_end = ((laid.rows.1 + 1) * SIDE).min(TILE_TEXELS);
            let amounts_slice = laid.amounts.0;
            let amount_stride = laid.amounts.1.stride;
            let amount_offset = laid.amounts.1.offset;
            let val_stride = place.values.stride;
            let val_offset = place.values.offset;
            let count = place.count;
            #[inline(always)]
            fn mix_one(cur: f32, new: f32, bef: f32, amount: f32, kept: f32, covered: f32, is_normal: bool, blend: StepBlend, is_mask: bool) -> f32 {
                let mut mixed = if is_normal { new } else { new * (1.0 - bef) + blend.mix(cur, new) * bef };
                if is_mask {
                    mixed = mixed.clamp(0.0, 1.0);
                }
                if kept > 0.0 { (mixed * amount + cur * kept) / covered } else { mixed }
            }
            macro_rules! run_source {
                ($read_new:expr) => {
                    if is_normal && !is_mask {
                        if count == 1 {
                            for texel in t_start..t_end {
                                let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                                if !(amount > 0.0) {
                                    continue;
                                }
                                let bef = before[texel];
                                let kept = bef * (1.0 - amount);
                                let covered = amount + kept;
                                let into = texel * val_stride + val_offset;
                                let new = $read_new(texel, 0);
                                values[into] = if kept > 0.0 {
                                    (new * amount + values[into] * kept) / covered
                                } else {
                                    new
                                };
                                after[texel] = after[texel].max(covered);
                            }
                        } else if count == 3 {
                            for texel in t_start..t_end {
                                let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                                if !(amount > 0.0) {
                                    continue;
                                }
                                let bef = before[texel];
                                let kept = bef * (1.0 - amount);
                                let covered = amount + kept;
                                let into = texel * val_stride + val_offset;
                                let n0 = $read_new(texel, 0);
                                let n1 = $read_new(texel, 1);
                                let n2 = $read_new(texel, 2);
                                if kept > 0.0 {
                                    values[into] = (n0 * amount + values[into] * kept) / covered;
                                    values[into + 1] = (n1 * amount + values[into + 1] * kept) / covered;
                                    values[into + 2] = (n2 * amount + values[into + 2] * kept) / covered;
                                } else {
                                    values[into] = n0;
                                    values[into + 1] = n1;
                                    values[into + 2] = n2;
                                }
                                after[texel] = after[texel].max(covered);
                            }
                        } else {
                            for texel in t_start..t_end {
                                let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                                if !(amount > 0.0) {
                                    continue;
                                }
                                let bef = before[texel];
                                let kept = bef * (1.0 - amount);
                                let covered = amount + kept;
                                let into = texel * val_stride + val_offset;
                                if kept > 0.0 {
                                    for (k, value) in values[into..into + count].iter_mut().enumerate() {
                                        *value = ($read_new(texel, k) * amount + *value * kept) / covered;
                                    }
                                } else {
                                    for (k, value) in values[into..into + count].iter_mut().enumerate() {
                                        *value = $read_new(texel, k);
                                    }
                                }
                                after[texel] = after[texel].max(covered);
                            }
                        }
                    } else if count == 1 {
                        for texel in t_start..t_end {
                            let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                            if !(amount > 0.0) {
                                continue;
                            }
                            let bef = before[texel];
                            let kept = bef * (1.0 - amount);
                            let covered = amount + kept;
                            let into = texel * val_stride + val_offset;
                            let new = $read_new(texel, 0);
                            values[into] = mix_one(values[into], new, bef, amount, kept, covered, is_normal, blend, is_mask);
                            after[texel] = after[texel].max(covered);
                        }
                    } else if count == 3 {
                        for texel in t_start..t_end {
                            let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                            if !(amount > 0.0) {
                                continue;
                            }
                            let bef = before[texel];
                            let kept = bef * (1.0 - amount);
                            let covered = amount + kept;
                            let into = texel * val_stride + val_offset;
                            values[into] = mix_one(values[into], $read_new(texel, 0), bef, amount, kept, covered, is_normal, blend, is_mask);
                            values[into + 1] = mix_one(values[into + 1], $read_new(texel, 1), bef, amount, kept, covered, is_normal, blend, is_mask);
                            values[into + 2] = mix_one(values[into + 2], $read_new(texel, 2), bef, amount, kept, covered, is_normal, blend, is_mask);
                            after[texel] = after[texel].max(covered);
                        }
                    } else {
                        for texel in t_start..t_end {
                            let amount = amounts_slice[texel * amount_stride + amount_offset] * opacity;
                            if !(amount > 0.0) {
                                continue;
                            }
                            let bef = before[texel];
                            let kept = bef * (1.0 - amount);
                            let covered = amount + kept;
                            let into = texel * val_stride + val_offset;
                            for (k, value) in values[into..into + count].iter_mut().enumerate() {
                                *value = mix_one(*value, $read_new(texel, k), bef, amount, kept, covered, is_normal, blend, is_mask);
                            }
                            after[texel] = after[texel].max(covered);
                        }
                    }
                };
            }
            match &laid.source {
                Source::Plain(color) => run_source!(|_texel: usize, k: usize| color[k]),
                Source::Colors(colors) => run_source!(|texel: usize, k: usize| colors[texel][k]),
                Source::Texels(texels, column) => {
                    let cs = column.stride;
                    let co = column.offset;
                    run_source!(|texel: usize, k: usize| texels[texel * cs + co + k]);
                }
            }
        }
        let Some(coverage) = (unsafe { slots.coverage(first.plane, tile) }) else { continue };
        for texel in span_start..span_end {
            coverage[at(texel, place.coverage)] = after[texel];
        }
    }
}

/// One layer of paint from a stroke, for [`StepContent::lay_strokes`].
pub(super) enum StrokeLaying<'a> {
    Paint { plane: &'a LayerPlane, color: [f32; 3], opacity: f32, texels: &'a TileAmounts },
    /// Takes away paint in a plane, or in all of them.
    Erase { plane: Option<&'a LayerPlane>, opacity: f32, texels: &'a TileAmounts },
}

impl StepContent {
    /// Without paint. With `backdrop`, a mask that has this value everywhere.
    pub(super) fn blank((w, h): (u32, u32), custom: &BTreeMap<String, CustomChannelSpec>, backdrop: Option<f32>) -> Self {
        let mut channels = PaintChannels::new(w, h, custom);
        if let Some(value) = backdrop {
            channels.roughness = TiledTex::new(w, h, [value]);
        }
        let covered = f32::from(u8::from(backdrop.is_some()));
        Self { channels: Arc::new(channels), alpha: Arc::new(TiledTex::new(w, h, [covered; 4])) }
    }

    pub(super) fn new(channels: Arc<PaintChannels>, alpha: Arc<TiledTex>) -> Self {
        Self { channels, alpha }
    }

    pub(super) fn of_mask(bitmap: &TiledTex<1>) -> Self {
        let size = (bitmap.width, bitmap.height);
        let mut content = Self::blank(size, &BTreeMap::new(), Some(0.0));
        Arc::make_mut(&mut content.channels).roughness = bitmap.clone();
        content
    }

    pub(super) fn of_layer(layer: &MaterialLayer) -> Option<Self> {
        match &layer.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => Some(Self { channels: channels.clone(), alpha: paint_alpha.clone() }),
            _ => None,
        }
    }

    pub(super) fn size(&self) -> (u32, u32) {
        (self.alpha.width, self.alpha.height)
    }

    pub(super) fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.channels, &other.channels) && Arc::ptr_eq(&self.alpha, &other.alpha)
    }

    /// Whether [`Self::of_mask`] of a bitmap is this content, with the same tiles.
    pub(super) fn is_mask(&self, bitmap: &TiledTex<1>) -> bool {
        let known = &self.channels.roughness;
        self.size() == (bitmap.width, bitmap.height) && known.blank_value() == bitmap.blank_value() && known.shares_all_tiles(bitmap)
    }

    /// The tiles that aren't the same as in `other`, or nothing when the two can't be compared.
    pub(super) fn changed_tiles(&self, other: &StepContent, is_mask: bool) -> Option<Vec<usize>> {
        let known = &self.channels.roughness;
        if is_mask {
            let slots = known.tile_count();
            return (self.size() == other.size()).then(|| (0..slots).filter(|&tile| !Arc::ptr_eq(&known.tiles()[tile], &other.channels.roughness.tiles()[tile])).collect());
        }
        let planes = self.planes();
        if self.size() != other.size() || planes != other.planes() {
            return None;
        }
        let same = |a: Option<&[f32]>, b: Option<&[f32]>| a.map(<[f32]>::as_ptr) == b.map(<[f32]>::as_ptr);
        let is_changed = |tile: &usize| planes.iter().any(|plane| !same(self.values(plane, *tile), other.values(plane, *tile)) || !same(self.coverage(plane, *tile), other.coverage(plane, *tile)));
        Some((0..self.alpha.tile_count()).filter(is_changed).collect())
    }

    pub(super) fn has_normals(&self) -> bool {
        self.channels.normal.painted_tile_count() > 0
    }

    pub(super) fn is_unpainted(&self) -> bool {
        let slots = self.alpha.tile_count();
        let clear = |tex: &TiledTex| (0..slots).all(|slot| tex.is_unpainted(slot));
        clear(&self.alpha) && self.channels.planes().into_iter().all(|plane| (0..slots).all(|slot| plane.is_unpainted(slot))) && self.channels.custom.values().all(clear)
    }

    /// Makes sure that the planes have texels.
    pub(super) fn open(&mut self, planes: impl IntoIterator<Item = LayerPlane>) {
        for plane in planes {
            let missing = match &plane {
                LayerPlane::Normal => self.channels.normal.is_empty(),
                LayerPlane::Ao => self.channels.ao.is_empty(),
                LayerPlane::Emissive => self.channels.emissive.is_empty(),
                LayerPlane::Custom(name) => !self.channels.custom.contains_key(&**name),
                _ => false,
            };
            if !missing {
                continue;
            }
            let (w, h) = self.size();
            let channels = Arc::make_mut(&mut self.channels);
            match plane {
                LayerPlane::Normal => channels.normal.ensure_allocated(PbrTextureSet::DEFAULT_NORMAL),
                LayerPlane::Ao => channels.ao.ensure_allocated([1.0]),
                LayerPlane::Emissive => channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE),
                LayerPlane::Custom(name) => {
                    channels.custom.insert(name.to_string(), TiledTex::new(w, h, [0.0; 4]));
                }
                _ => {}
            }
        }
    }

    fn slots(&mut self) -> ContentSlots {
        let channels = Arc::make_mut(&mut self.channels);
        ContentSlots {
            alpha: Arc::make_mut(&mut self.alpha).slots(),
            base_color: channels.base_color.slots(),
            metallic: channels.metallic.slots(),
            roughness: channels.roughness.slots(),
            height: channels.height.slots(),
            normal: channels.normal.slots(),
            ao: channels.ao.slots(),
            emissive: channels.emissive.slots(),
            custom: channels.custom.iter_mut().map(|(name, tex)| (name.clone(), tex.slots())).collect(),
        }
    }

    /// The planes with texels.
    fn planes(&self) -> Vec<LayerPlane> {
        let c = &*self.channels;
        let mut planes = vec![LayerPlane::BaseColor, LayerPlane::Metallic, LayerPlane::Roughness, LayerPlane::Height, LayerPlane::Alpha];
        planes.extend([(LayerPlane::Normal, &c.normal), (LayerPlane::Emissive, &c.emissive)].into_iter().filter(|(_, tex)| !tex.is_empty()).map(|(plane, _)| plane));
        planes.extend((!c.ao.is_empty()).then_some(LayerPlane::Ao));
        planes.extend(c.custom.keys().map(|name| LayerPlane::Custom(name.as_str().into())));
        planes
    }

    fn values(&self, plane: &LayerPlane, tile: usize) -> Option<&[f32]> {
        fn flat<const N: usize>(tex: &TiledTex<N>, tile: usize) -> Option<&[f32]> {
            tex.tiles().get(tile).map(|tile| tile.as_flattened())
        }
        let c = &*self.channels;
        match plane {
            LayerPlane::Mask | LayerPlane::Roughness => flat(&c.roughness, tile),
            LayerPlane::BaseColor | LayerPlane::Alpha => flat(&c.base_color, tile),
            LayerPlane::Metallic => flat(&c.metallic, tile),
            LayerPlane::Height => flat(&c.height, tile),
            LayerPlane::Normal => flat(&c.normal, tile),
            LayerPlane::Ao => flat(&c.ao, tile),
            LayerPlane::Emissive => flat(&c.emissive, tile),
            LayerPlane::Custom(name) => flat(c.custom.get(&**name)?, tile),
        }
    }

    fn is_plane_unpainted(&self, plane: &LayerPlane, tile: usize) -> bool {
        let c = &*self.channels;
        match plane {
            LayerPlane::Mask | LayerPlane::Roughness => c.roughness.is_unpainted(tile),
            LayerPlane::BaseColor | LayerPlane::Alpha => c.base_color.is_unpainted(tile),
            LayerPlane::Metallic => c.metallic.is_unpainted(tile),
            LayerPlane::Height => c.height.is_unpainted(tile),
            LayerPlane::Normal => c.normal.is_unpainted(tile),
            LayerPlane::Ao => c.ao.is_unpainted(tile),
            LayerPlane::Emissive => c.emissive.is_unpainted(tile),
            LayerPlane::Custom(name) => c.custom.get(&**name).is_none_or(|tex| tex.is_unpainted(tile)),
        }
    }

    fn is_coverage_zero(&self, plane: &LayerPlane, tile: usize) -> bool {
        let c = &*self.channels;
        match plane {
            LayerPlane::Alpha => c.metallic.is_unpainted(tile) && c.metallic.blank_value()[1] <= 0.0,
            LayerPlane::Emissive => c.emissive.is_unpainted(tile) && c.emissive.blank_value()[3] <= 0.0,
            LayerPlane::Custom(name) => c.custom.get(&**name).is_none_or(|tex| tex.is_unpainted(tile) && tex.blank_value()[3] <= 0.0),
            _ => {
                let Some(place) = place_of(plane) else { return true };
                self.alpha.is_unpainted(tile) && self.alpha.blank_value()[place.coverage.offset] <= 0.0
            }
        }
    }

    fn coverage(&self, plane: &LayerPlane, tile: usize) -> Option<&[f32]> {
        match plane {
            LayerPlane::Alpha => self.values(&LayerPlane::Metallic, tile),
            LayerPlane::Emissive | LayerPlane::Custom(_) => self.values(plane, tile),
            _ => self.alpha.tiles().get(tile).map(|tile| tile.as_flattened()),
        }
    }

    /// Puts strokes on the tiles that they touch, in their order. The parts of a stroke in one entry are laid at once.
    pub(super) fn lay_strokes(&mut self, tiles: &[(u32, Vec<Vec<StrokeLaying>>)], is_mask: bool) {
        let planes = self.planes();
        let slots = self.slots();
        parallel_for(tiles.len(), 1, |from, to| {
            let mut laid = Vec::new();
            let mut done_custom: Vec<&str> = Vec::new();
            for (tile, strokes) in &tiles[from..to] {
                let tile = *tile as usize;
                for stroke in strokes {
                    laid.clear();
                    for part in stroke {
                        match part {
                            StrokeLaying::Paint { plane, color, opacity, texels } => laid.push(Laid {
                                plane,
                                source: texels.colors.as_deref().map_or(Source::Plain(*color), Source::Colors),
                                amounts: (&texels.amounts[..], AMOUNTS),
                                opacity: *opacity,
                                blend: StepBlend::Normal,
                                rows: texels.rows,
                            }),
                            StrokeLaying::Erase { plane, opacity, texels } => {
                                let all = planes.iter();
                                let mut done_mask = 0u8;
                                done_custom.clear();
                                for plane in all.filter(|known| plane.is_none_or(|plane| coverage_plane(plane) == coverage_plane(known))) {
                                    let cp = coverage_plane(plane);
                                    if cp.0 < 6 {
                                        let bit = 1u8 << cp.0;
                                        if (done_mask & bit) != 0 {
                                            continue;
                                        }
                                        done_mask |= bit;
                                    } else {
                                        if done_custom.contains(&cp.1) {
                                            continue;
                                        }
                                        done_custom.push(cp.1);
                                    }
                                    // SAFETY: each tile is given to one thread, and the content outlives the loop.
                                    let (Some(place), Some(coverage)) = (place_of(plane), unsafe { slots.coverage(plane, tile) }) else { continue };
                                    for texel in texels.rows.0 * SIDE..(texels.rows.1 + 1) * SIDE {
                                        coverage[texel * place.coverage.stride + place.coverage.offset] *= 1.0 - texels.amounts[texel] * opacity;
                                    }
                                }
                            }
                        }
                    }
                    if !laid.is_empty() {
                        // SAFETY: as above.
                        unsafe { lay(&slots, tile, &laid, is_mask) };
                    }
                }
            }
        });
    }

    /// Lays all that another content of the same size covers over this one.
    pub(super) fn lay_over(&mut self, other: &StepContent, opacity: f32, blend: StepBlend, is_mask: bool) {
        let planes: Vec<LayerPlane> = if is_mask { vec![LayerPlane::Mask] } else { other.planes() };
        if !is_mask {
            let used = |plane: &&LayerPlane| (0..other.alpha.tile_count()).any(|tile| !other.is_plane_unpainted(plane, tile));
            let own = |plane: &LayerPlane| !matches!(plane, LayerPlane::Custom(name) if !self.channels.custom.contains_key(&**name));
            let opened: Vec<_> = planes.iter().filter(used).filter(|plane| own(plane)).cloned().collect();
            self.open(opened);
        }
        let count = other.alpha.tile_count();
        let slots = self.slots();
        let is_covered = |plane: &LayerPlane, tile: usize| {
            if other.is_coverage_zero(plane, tile) {
                return false;
            }
            let (Some(place), Some(coverage)) = (place_of(plane), other.coverage(plane, tile)) else { return false };
            coverage.iter().skip(place.coverage.offset).step_by(place.coverage.stride).any(|&amount| amount > 0.0)
        };
        parallel_for(count, 4, |from, to| {
            let mut laid = Vec::with_capacity(planes.len());
            for tile in from..to {
                laid.clear();
                for plane in &planes {
                    // Color and occlusion are covered together, and so are height and normal: one that has no paint stays out.
                    if !is_mask && other.is_plane_unpainted(plane, tile) && planes.iter().any(|p| p != plane && coverage_plane(p) == coverage_plane(plane) && !other.is_plane_unpainted(p, tile)) {
                        continue;
                    }
                    if !is_covered(plane, tile) {
                        continue;
                    }
                    let (Some(place), Some(values), Some(coverage)) = (place_of(plane), other.values(plane, tile), other.coverage(plane, tile)) else { continue };
                    laid.push(Laid { plane, source: Source::Texels(values, place.values), amounts: (coverage, place.coverage), opacity, blend, rows: (0, SIDE - 1) });
                }
                if !laid.is_empty() {
                    // SAFETY: each tile is given to one thread, and the content outlives the loop.
                    unsafe { lay(&slots, tile, &laid, is_mask) };
                }
            }
        });
    }

    /// The texels of each tile in which this content is not as `other`, one bit each.
    pub(super) fn difference(&self, other: &StepContent) -> Vec<(u32, Box<[u64; TILE_TEXELS / 64]>)> {
        fn compare<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>, tile: usize, bits: &mut [u64; TILE_TEXELS / 64]) {
            let (one, two) = match (a.tiles().get(tile), b.tiles().get(tile)) {
                (Some(one), Some(two)) if !Arc::ptr_eq(one, two) => (one, two),
                // A plane gets its texels with the first paint in it.
                (Some(one), None) if !a.is_unpainted(tile) => (one, a.blank_tile()),
                (None, Some(two)) if !b.is_unpainted(tile) => (b.blank_tile(), two),
                _ => return,
            };
            for (at, (one, two)) in one.iter().zip(two.iter()).enumerate() {
                if one.map(f32::to_bits) != two.map(f32::to_bits) {
                    bits[at / 64] |= 1 << (at % 64);
                }
            }
        }
        let (a, b) = (&*self.channels, &*other.channels);
        let tile_count = self.alpha.tile_count();
        let diff_tile = |tile: usize| -> Option<Box<[u64; TILE_TEXELS / 64]>> {
            let mut bits = [0u64; TILE_TEXELS / 64];
            compare(&self.alpha, &other.alpha, tile, &mut bits);
            compare(&a.metallic, &b.metallic, tile, &mut bits);
            for (a, b) in [(&a.roughness, &b.roughness), (&a.height, &b.height), (&a.ao, &b.ao)] {
                compare(a, b, tile, &mut bits);
            }
            for (a, b) in [(&a.base_color, &b.base_color), (&a.normal, &b.normal), (&a.emissive, &b.emissive)] {
                compare(a, b, tile, &mut bits);
            }
            a.custom.iter().filter_map(|(name, tex)| Some((tex, b.custom.get(name)?))).for_each(|(a, b)| compare(a, b, tile, &mut bits));
            bits.iter().any(|&word| word != 0).then(|| Box::new(bits))
        };
        if tile_count < 16 {
            return (0..tile_count).filter_map(|tile| diff_tile(tile).map(|bits| (tile as u32, bits))).collect();
        }
        let mut results: Vec<Option<Box<[u64; TILE_TEXELS / 64]>>> = (0..tile_count).map(|_| None).collect();
        let res_p = results.as_mut_ptr() as usize;
        parallel_for(tile_count, 8, |from, to| {
            for tile in from..to {
                if let Some(bits) = diff_tile(tile) {
                    // SAFETY: disjoint ranges within `0..tile_count`.
                    unsafe { *(res_p as *mut Option<Box<[u64; TILE_TEXELS / 64]>>).add(tile) = Some(bits); }
                }
            }
        });
        results.into_iter().enumerate().filter_map(|(tile, bits)| bits.map(|b| (tile as u32, b))).collect()
    }

    /// Takes over the texels of `other` that have their bit set.
    pub(super) fn copy_from(&mut self, other: &StepContent, which: &[(u32, Box<[u64; TILE_TEXELS / 64]>)]) {
        fn copy<const N: usize>(to: &mut TiledTex<N>, from: &TiledTex<N>, which: &[(u32, Box<[u64; TILE_TEXELS / 64]>)]) {
            if from.is_empty() || which.is_empty() {
                return;
            }
            to.ensure_allocated(from.blank_value());
            if which.len() < 16 {
                for (tile, bits) in which {
                    let tile = *tile as usize;
                    let Some(source) = from.tiles().get(tile) else { continue };
                    if bits.iter().all(|&word| word == u64::MAX) {
                        to.swap_tile(tile, source.clone());
                        continue;
                    }
                    let Some(mut texels) = to.tiles().get(tile).cloned() else { continue };
                    let into = Arc::make_mut(&mut texels);
                    for (w, &word_init) in bits.iter().enumerate() {
                        let mut word = word_init;
                        let base = w << 6;
                        while word != 0 {
                            let at = base + word.trailing_zeros() as usize;
                            into[at] = source[at];
                            word &= word - 1;
                        }
                    }
                    to.swap_tile(tile, texels);
                }
                return;
            }
            let mut partial: Vec<usize> = Vec::new();
            for (idx, (tile, bits)) in which.iter().enumerate() {
                let tile = *tile as usize;
                let Some(source) = from.tiles().get(tile) else { continue };
                if bits.iter().all(|&word| word == u64::MAX) {
                    to.swap_tile(tile, source.clone());
                } else if tile < to.tiles().len() {
                    partial.push(idx);
                }
            }
            if !partial.is_empty() {
                let to_slots = to.slots();
                let from_tiles = from.tiles();
                parallel_for(partial.len(), 4, |beg, end| {
                    for &idx in &partial[beg..end] {
                        let (tile_u32, bits) = &which[idx];
                        let tile = *tile_u32 as usize;
                        let source = &from_tiles[tile];
                        // SAFETY: each entry in `which` has a unique tile index, and `to` outlives the loop.
                        let into = unsafe { &mut *to_slots.write(tile) };
                        for (w, &word_init) in bits.iter().enumerate() {
                            let mut word = word_init;
                            let base = w << 6;
                            while word != 0 {
                                let at = base + word.trailing_zeros() as usize;
                                into[at] = source[at];
                                word &= word - 1;
                            }
                        }
                    }
                });
            }
        }
        copy(Arc::make_mut(&mut self.alpha), &other.alpha, which);
        let (to, from) = (Arc::make_mut(&mut self.channels), &*other.channels);
        copy(&mut to.metallic, &from.metallic, which);
        for (to, from) in [(&mut to.roughness, &from.roughness), (&mut to.height, &from.height), (&mut to.ao, &from.ao)] {
            copy(to, from, which);
        }
        for (to, from) in [(&mut to.base_color, &from.base_color), (&mut to.normal, &from.normal), (&mut to.emissive, &from.emissive)] {
            copy(to, from, which);
        }
        for (name, to) in &mut to.custom {
            if let Some(from) = from.custom.get(name) {
                copy(to, from, which);
            }
        }
    }

    /// How many tiles have paint, over all planes.
    pub(super) fn painted_tiles(&self) -> usize {
        let c = &*self.channels;
        let colors = [&c.base_color, &c.normal, &c.emissive, &*self.alpha].into_iter().chain(c.custom.values());
        let grays = [&c.roughness, &c.height, &c.ao];
        colors.map(TiledTex::painted_tile_count).sum::<usize>() + (grays.map(TiledTex::painted_tile_count).iter().sum::<usize>() + c.metallic.painted_tile_count()) / 2
    }

    /// Something between this content, at 0, and `other`, at 1. What is painted more counts more for the color.
    pub(super) fn mixed_with(&self, other: &StepContent, part: f32) -> StepContent {
        let mut mixed = other.clone();
        let planes = other.planes();
        let slots = mixed.slots();
        parallel_for(other.alpha.tile_count(), 4, |from, to| {
            let mut totals = [0.0f32; TILE_TEXELS];
            for tile in from..to {
                for plane in &planes {
                    let (Some(place), Some(now), Some(covered)) = (place_of(plane), other.values(plane, tile), other.coverage(plane, tile)) else { continue };
                    let was = self.values(plane, tile).zip(self.coverage(plane, tile));
                    if was.is_some_and(|(was, before)| std::ptr::eq(was, now) && std::ptr::eq(before, covered)) {
                        continue;
                    }
                    let inv_part = 1.0 - part;
                    let cov_stride = place.coverage.stride;
                    let cov_offset = place.coverage.offset;
                    let val_stride = place.values.stride;
                    let val_offset = place.values.offset;
                    let val_count = place.count;
                    let before_cov = was.map(|(_, before)| before);
                    let before_val = was.map(|(w, _)| w);
                    // SAFETY: each tile is given to one thread, `mixed` outlives the loop, and only one of the borrows is in use.
                    let had_values = if let Some(values) = unsafe { slots.values(plane, tile) } {
                        for texel in 0..TILE_TEXELS {
                            let cov_at = texel * cov_stride + cov_offset;
                            let below = before_cov.map_or(0.0, |c| c[cov_at]) * inv_part;
                            let above = covered[cov_at] * part;
                            let total = below + above;
                            totals[texel] = total;
                            if total > 0.0 {
                                let at = texel * val_stride + val_offset;
                                if let Some(wv) = before_val {
                                    for k in at..at + val_count {
                                        let old = wv[k];
                                        if old.to_bits() != now[k].to_bits() {
                                            values[k] = (old * below + now[k] * above) / total;
                                        }
                                    }
                                }
                            }
                        }
                        true
                    } else {
                        false
                    };
                    if let Some(coverage) = unsafe { slots.coverage(plane, tile) } {
                        if had_values {
                            for texel in 0..TILE_TEXELS {
                                coverage[texel * cov_stride + cov_offset] = totals[texel];
                            }
                        } else {
                            for texel in 0..TILE_TEXELS {
                                let cov_at = texel * cov_stride + cov_offset;
                                let below = before_cov.map_or(0.0, |c| c[cov_at]) * inv_part;
                                coverage[cov_at] = below + covered[cov_at] * part;
                            }
                        }
                    }
                }
            }
        });
        mixed
    }

    /// Shares the tiles with `other` that came out the same, so that they take no memory twice and count as unchanged.
    pub(super) fn share_with(&mut self, other: &StepContent) {
        fn share<const N: usize>(now: &mut TiledTex<N>, was: &TiledTex<N>) {
            let n = now.tiles().len();
            if n != was.tiles().len() || (now.width, now.height) != (was.width, was.height) {
                return;
            }
            if n < 16 {
                let alike: Vec<usize> = (0..n)
                    .filter(|&tile| {
                        let (a, b) = (&now.tiles()[tile], &was.tiles()[tile]);
                        !Arc::ptr_eq(a, b) && a.iter().zip(b.iter()).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits))
                    })
                    .collect();
                for tile in alike {
                    now.swap_tile(tile, was.tiles()[tile].clone());
                }
                return;
            }
            let now_tiles = now.tiles();
            let was_tiles = was.tiles();
            let mut flags = vec![0u8; n];
            let fp = flags.as_mut_ptr() as usize;
            parallel_for(n, 8, |from, to| {
                for tile in from..to {
                    let (a, b) = (&now_tiles[tile], &was_tiles[tile]);
                    if !Arc::ptr_eq(a, b) && a.iter().zip(b.iter()).all(|(x, y)| x.map(f32::to_bits) == y.map(f32::to_bits)) {
                        // SAFETY: disjoint ranges within `0..n`.
                        unsafe { *(fp as *mut u8).add(tile) = 1; }
                    }
                }
            });
            for (tile, &same) in flags.iter().enumerate() {
                if same != 0 {
                    now.swap_tile(tile, was.tiles()[tile].clone());
                }
            }
        }
        share(Arc::make_mut(&mut self.alpha), &other.alpha);
        let (now, was) = (Arc::make_mut(&mut self.channels), &*other.channels);
        share(&mut now.metallic, &was.metallic);
        for (now, was) in [(&mut now.roughness, &was.roughness), (&mut now.height, &was.height), (&mut now.ao, &was.ao)] {
            share(now, was);
        }
        for (now, was) in [(&mut now.base_color, &was.base_color), (&mut now.normal, &was.normal), (&mut now.emissive, &was.emissive)] {
            share(now, was);
        }
        for (name, now) in &mut now.custom {
            if let Some(was) = was.custom.get(name) {
                share(now, was);
            }
        }
    }
}
