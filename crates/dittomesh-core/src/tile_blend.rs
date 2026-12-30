//! Blends the layers of a stack for one piece of the texture at a time.
//!
//! A piece is a tile of 64×64 texels at most, unless a filter needs its surroundings. One thread takes it through
//! all layers, as one number per channel and texel, so that the work stays in the core's own cache.

use crate::material_graph::{Composite, LayerBlendMode, MeshMapKind, Tex2D, Texture, blend_layer_rgba_ex, blend_normal_rnm, eval_blend};
use crate::material_layers::{
    AnchorSnapshot, ChannelBlendOverrides, CustomChannelSpec, LayerFilter, MaterialLayer, MaterialLayerKind, PbrChannelMask, PbrPlanes,
};
use crate::baked_map::BakedMap;
use crate::fill_maps::{
    FILL_AO, FILL_BASE, FILL_EMISSIVE, FILL_HEIGHT, FILL_METALLIC, FILL_NORMAL, FILL_ROUGHNESS, FillSampler, FillTexel, Placement,
};
use crate::layer_filters::{ChannelFilter, FILTERED};
use crate::mask_lanes::MaskView;
use crate::paint_tile_engine::{
    BelowLayerCache, DirtyTileGrid, DIRTY_TILE_SHIFT, DIRTY_TILE_SIZE, PACK_CH_ALL, PACK_CH_AORM, PACK_CH_BASE,
    PACK_CH_EMISSIVE, PACK_CH_NORMAL,
};
use crate::pool::parallel_for;
use crate::rect_tex::{MaskPlane, Rect, crop};
use crate::tiled_tex::{PlaneRow, TexelPlane, TiledTex, tile_columns};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

const BASE: usize = 0;
const OPACITY: usize = 3;
const METALLIC: usize = 4;
const ROUGHNESS: usize = 5;
const HEIGHT: usize = 6;
const AO: usize = 7;
const NORMAL: usize = 8;
const EMISSIVE: usize = 11;
const PLANES: usize = 14;

const SPAN: usize = DIRTY_TILE_SIZE as usize;
const TILE_TEXELS: usize = SPAN * SPAN;
/// Numbers in one tile of a [`BelowLayerCache`].
pub(crate) const BELOW_FLOATS: usize = PLANES * TILE_TEXELS;
/// Weaker paint than this changes nothing.
const FAINT: f32 = 1e-6;
/// How far painted color reaches into the unpainted texels beside it before a filter blends the two.
const BLEED: f32 = 8.0;

type Lane = [f32; SPAN];

/// Which of the two channels that make up the relief to store.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Relief {
    Both,
    Height,
    Normal,
}

/// What every layer of a stack is blended with.
#[derive(Clone, Copy)]
pub(crate) struct StackView<'a> {
    pub size: (u32, u32),
    pub udims: (u32, u32),
    pub mesh_maps: &'a HashMap<MeshMapKind, BakedMap>,
    pub hdr: bool,
    pub custom: &'a BTreeMap<String, CustomChannelSpec>,
    /// The packed channels to composite.
    pub gate: u32,
    pub pass: Pass,
}

/// What blending a group's layers is for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    /// All channels.
    Channels,
    /// The heights of an isolated group, on level ground.
    Heights,
    /// How much of what is below those heights cover, in place of the heights.
    HeightCover,
}

impl<'a> StackView<'a> {
    pub fn masks(&self) -> MaskView<'a> {
        MaskView { mesh_maps: self.mesh_maps, size: self.size, udims: self.udims }
    }
}

/// Channels that blend in a way of their own. The opacity follows the base color's.
#[derive(Clone, Copy)]
enum Group {
    Base,
    Opacity,
    Metallic,
    Roughness,
    Height,
    Normal,
    Ao,
    Emissive,
}
const GROUPS: usize = 8;

/// How a layer blends each group.
struct Rules {
    on: [bool; GROUPS],
    mode: [LayerBlendMode; GROUPS],
    opacity: [f32; GROUPS],
    hdr: bool,
    pass: Pass,
}

impl Rules {
    fn of(layer: &MaterialLayer, view: &StackView) -> Self {
        let ChannelBlendOverrides { base_color, metallic, roughness, height, normal, ao, emissive, .. } = &layer.channel_overrides;
        let own = (layer.blend_mode, layer.opacity);
        let base = base_color.unwrap_or(own);
        let rules = [
            base,
            base,
            metallic.unwrap_or(own),
            roughness.unwrap_or(own),
            height.unwrap_or(own),
            normal.unwrap_or((LayerBlendMode::NormalCombine, layer.opacity)),
            ao.unwrap_or((LayerBlendMode::Multiply, layer.opacity)),
            emissive.unwrap_or((LayerBlendMode::Add, layer.opacity)),
        ];
        let on = |gate: u32, channel| view.gate & gate != 0 && layer.channels.contains(channel);
        Self {
            on: [
                on(PACK_CH_BASE, PbrChannelMask::BASE_COLOR),
                on(PACK_CH_BASE, PbrChannelMask::OPACITY),
                on(PACK_CH_AORM, PbrChannelMask::METALLIC),
                on(PACK_CH_AORM, PbrChannelMask::ROUGHNESS),
                on(PACK_CH_NORMAL, PbrChannelMask::HEIGHT),
                on(PACK_CH_NORMAL, PbrChannelMask::NORMAL),
                on(PACK_CH_AORM, PbrChannelMask::AO),
                on(PACK_CH_EMISSIVE, PbrChannelMask::EMISSIVE),
            ],
            mode: rules.map(|(mode, _)| mode),
            opacity: rules.map(|(_, opacity)| opacity),
            hdr: view.hdr,
            pass: view.pass,
        }
        .for_pass()
    }

    fn for_pass(mut self) -> Self {
        if self.pass != Pass::Channels {
            (0..GROUPS).filter(|&group| group != Group::Height as usize).for_each(|group| self.on[group] = false);
        }
        self
    }

    fn off(mut self, groups: &[Group]) -> Self {
        groups.iter().for_each(|&group| self.on[group as usize] = false);
        self
    }

    /// The weights of a row, from the mask, a component of the painted coverage, and the texels' own fourth component.
    /// Returns `(any_nonzero, all_one)` in a single pass so callers skip redundant scans over `weights`.
    #[inline]
    fn weigh(
        &self,
        group: Group,
        weights: &mut [f32],
        mask: Option<&[[f32; 1]]>,
        cover: Option<(PlaneRow, usize)>,
        own: Option<&[[f32; 4]]>,
    ) -> (bool, bool) {
        let opacity = self.opacity[group as usize];
        let settle = |alpha: f32, own_a: f32| {
            let weight = (opacity * alpha * own_a).clamp(0.0, 1.0);
            if (alpha > FAINT) & (weight > FAINT) { weight } else { 0.0 }
        };
        if mask.is_none() && own.is_none() {
            match cover {
                None => {
                    let w = settle(1.0, 1.0);
                    weights.fill(w);
                    return (w > 0.0, w == 1.0);
                }
                Some((cover, k)) => {
                    let mut any = false;
                    let mut all = true;
                    cover.zip(weights, k, |w, c| {
                        let out = settle(c.clamp(0.0, 1.0), 1.0);
                        *w = out;
                        any |= out > 0.0;
                        all &= out == 1.0;
                    });
                    return (any, all);
                }
            }
        }
        if mask.is_none() {
            let own = own.unwrap();
            let mut any = false;
            let mut all = true;
            match cover {
                None => {
                    for (w, own) in weights.iter_mut().zip(own) {
                        let out = settle(1.0, own[3]);
                        *w = out;
                        any |= out > 0.0;
                        all &= out == 1.0;
                    }
                }
                Some((cover, k)) => {
                    cover.zip(weights, k, |w, c| *w = c.clamp(0.0, 1.0));
                    for (w, own) in weights.iter_mut().zip(own) {
                        let out = settle(*w, own[3]);
                        *w = out;
                        any |= out > 0.0;
                        all &= out == 1.0;
                    }
                }
            }
            return (any, all);
        }
        let mask = mask.unwrap();
        for (w, m) in weights.iter_mut().zip(mask) {
            *w = if m[0] > FAINT { m[0] } else { 0.0 };
        }
        if let Some((cover, k)) = cover {
            cover.zip(weights, k, |w, c| *w = (*w * c).clamp(0.0, 1.0));
        }
        let mut any = false;
        let mut all = true;
        match own {
            Some(own) => {
                for (w, own) in weights.iter_mut().zip(own) {
                    let out = settle(*w, own[3]);
                    *w = out;
                    any |= out > 0.0;
                    all &= out == 1.0;
                }
            }
            None => {
                for w in weights.iter_mut() {
                    let out = settle(*w, 1.0);
                    *w = out;
                    any |= out > 0.0;
                    all &= out == 1.0;
                }
            }
        }
        (any, all)
    }

    /// The weight of a texel with the coverage `alpha`, whose own fourth component is `own`.
    #[inline]
    fn weight(&self, group: Group, alpha: f32, own: f32) -> f32 {
        let weight = (self.opacity[group as usize] * alpha * own).clamp(0.0, 1.0);
        if (alpha > FAINT) & (weight > FAINT) { weight } else { 0.0 }
    }
}

/// Up to [`SPAN`] texels of a layer, to be blended over a piece.
struct Source {
    planes: [Lane; PLANES],
    weights: [Lane; GROUPS],
}

impl Source {
    fn new() -> Self {
        Self { planes: [[0.0; SPAN]; PLANES], weights: [[0.0; SPAN]; GROUPS] }
    }

    #[inline]
    fn set<const N: usize>(&mut self, first: usize, s: usize, value: [f32; N]) {
        for (k, v) in value.into_iter().enumerate() {
            self.planes[first + k][s] = v;
        }
    }

    #[inline]
    fn hide(&mut self, s: usize) {
        self.weights.iter_mut().for_each(|lane| lane[s] = 0.0);
    }

    fn weigh_evenly(&mut self, rules: &Rules, mask: Option<&[[f32; 1]]>, len: usize) -> (u8, u8) {
        let mut active = 0u8;
        let mut full = 0u8;
        for group in 0..GROUPS {
            if !rules.on[group] {
                continue;
            }
            let bit = 1u8 << group;
            let opacity = rules.opacity[group];
            let (done, rest) = self.weights.split_at_mut(group);
            let lane = &mut rest[0][..len];
            // Most layers have one opacity for all groups.
            if let Some(same) = (0..group).find(|&before| rules.on[before] && rules.opacity[before] == opacity) {
                lane.copy_from_slice(&done[same][..len]);
                let prev_bit = 1u8 << same;
                if active & prev_bit != 0 {
                    active |= bit;
                }
                if full & prev_bit != 0 {
                    full |= bit;
                }
                continue;
            }
            let weight = |mask: f32| {
                let weight = (opacity * mask).clamp(0.0, 1.0);
                if (mask > FAINT) & (weight > FAINT) { weight } else { 0.0 }
            };
            match mask {
                Some(mask) => {
                    let mut any = false;
                    let mut all = true;
                    for (w, m) in lane.iter_mut().zip(mask) {
                        let out = weight(m[0]);
                        *w = out;
                        any |= out > 0.0;
                        all &= out == 1.0;
                    }
                    if any {
                        active |= bit;
                    }
                    if all {
                        full |= bit;
                    }
                }
                None => {
                    let out = weight(1.0);
                    lane.fill(out);
                    if out > 0.0 {
                        active |= bit;
                    }
                    if out == 1.0 {
                        full |= bit;
                    }
                }
            }
        }
        (active, full)
    }
}

/// A run of texels within one row and one column of tiles.
#[derive(Clone, Copy)]
struct Span {
    y: usize,
    x0: usize,
    x1: usize,
}

/// The texels of a [`Span`] in every plane of a piece.
struct Row {
    first: *mut f32,
    /// Texels from one plane to the next.
    stride: usize,
    len: usize,
}

impl Row {
    #[inline]
    fn planes<const N: usize>(&mut self, first: usize) -> [&mut [f32]; N] {
        debug_assert!(first + N <= PLANES);
        // SAFETY: planes don't overlap, `self` is borrowed for as long as they are, and each row belongs to one thread.
        std::array::from_fn(|k| unsafe { std::slice::from_raw_parts_mut(self.first.add((first + k) * self.stride), self.len) })
    }

    fn blend(&mut self, source: &Source, rules: &Rules) {
        self.blend_masked(source, rules, None, None);
    }

    fn blend_masked(&mut self, source: &Source, rules: &Rules, active_mask: Option<u8>, full_mask: Option<u8>) {
        let len = self.len;
        let weights = |group: Group| -> Option<(&[f32], bool)> {
            let idx = group as usize;
            let bit = 1u8 << idx;
            let lane = &source.weights[idx][..len];
            let active = match active_mask {
                Some(mask) => mask & bit != 0,
                None => rules.on[idx] && any_above_zero(lane),
            };
            if !active {
                return None;
            }
            let full = match full_mask {
                Some(mask) => mask & bit != 0,
                None => all_one(lane),
            };
            Some((lane, full))
        };
        if let Some((w, full)) = weights(Group::Base) {
            blend_planes(self.planes::<3>(BASE), source, BASE, w, full, rules.mode[Group::Base as usize], rules.hdr);
        }
        if let Some((w, full)) = weights(Group::Opacity) {
            let [dst] = self.planes(OPACITY);
            if full {
                for (d, &s) in dst.iter_mut().zip(&source.planes[OPACITY]) {
                    *d = s.clamp(0.0, 1.0);
                }
            } else {
                for ((d, &s), &w) in dst.iter_mut().zip(&source.planes[OPACITY]).zip(w) {
                    *d = (s * w + *d * (1.0 - w)).clamp(0.0, 1.0);
                }
            }
        }
        for (group, plane) in [(Group::Metallic, METALLIC), (Group::Roughness, ROUGHNESS), (Group::Ao, AO)] {
            if let Some((w, full)) = weights(group) {
                blend_planes(self.planes::<1>(plane), source, plane, w, full, rules.mode[group as usize], false);
            }
        }
        if let Some((w, full)) = weights(Group::Height) {
            if rules.pass == Pass::HeightCover {
                mix(self.planes::<1>(HEIGHT), source, HEIGHT, w, full, |_, _| 1.0);
            } else {
                blend_heights(self.planes(HEIGHT), source, w, full, rules.mode[Group::Height as usize], rules.hdr);
            }
        }
        if let Some((w, _)) = weights(Group::Normal) {
            combine_normals(self.planes(NORMAL), source, w);
        }
        if let Some((w, full)) = weights(Group::Emissive) {
            blend_planes(self.planes::<3>(EMISSIVE), source, EMISSIVE, w, full, rules.mode[Group::Emissive as usize], true);
        }
    }
}

/// Without an early exit, so that it takes a few wide steps.
#[inline]
fn any_above_zero(weights: &[f32]) -> bool {
    weights.iter().fold(false, |any, &weight| any | (weight > 0.0))
}

#[inline]
fn all_one(weights: &[f32]) -> bool {
    weights.iter().fold(true, |all, &weight| all & (weight == 1.0))
}

#[inline]
fn mix<const N: usize>(
    dst: [&mut [f32]; N],
    source: &Source,
    first: usize,
    weights: &[f32],
    full: bool,
    blend: impl Fn(f32, f32) -> f32,
) {
    if full {
        for (k, dst) in dst.into_iter().enumerate() {
            for (d, &s) in dst.iter_mut().zip(&source.planes[first + k]) {
                *d = blend(*d, s);
            }
        }
        return;
    }
    for (k, dst) in dst.into_iter().enumerate() {
        for ((d, &s), &w) in dst.iter_mut().zip(&source.planes[first + k]).zip(weights) {
            let b = blend(*d, s);
            *d = b * w + *d * (1.0 - w);
        }
    }
}

/// Blends a color of three planes, or one gray plane.
fn blend_planes<const N: usize>(
    mut dst: [&mut [f32]; N],
    source: &Source,
    first: usize,
    weights: &[f32],
    full: bool,
    mode: LayerBlendMode,
    hdr: bool,
) {
    match mode {
        LayerBlendMode::Normal | LayerBlendMode::PassThrough if full => {
            let len = weights.len();
            for (k, dst) in dst.into_iter().enumerate() {
                dst.copy_from_slice(&source.planes[first + k][..len]);
            }
        }
        LayerBlendMode::Normal | LayerBlendMode::PassThrough => mix(dst, source, first, weights, false, |_, s| s),
        LayerBlendMode::Multiply => mix(dst, source, first, weights, full, |b, s| b * s),
        LayerBlendMode::Add if hdr => mix(dst, source, first, weights, full, |b, s| b + s),
        LayerBlendMode::Add => mix(dst, source, first, weights, full, |b, s| (b + s).min(1.0)),
        LayerBlendMode::Subtract if hdr => mix(dst, source, first, weights, full, |b, s| b - s),
        LayerBlendMode::Subtract => mix(dst, source, first, weights, full, |b, s| (b - s).max(0.0)),
        LayerBlendMode::Screen => mix(dst, source, first, weights, full, |b, s| 1.0 - (1.0 - b) * (1.0 - s)),
        LayerBlendMode::Overlay => mix(dst, source, first, weights, full, |b, s| {
            if b < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) }
        }),
        LayerBlendMode::SoftLight => mix(dst, source, first, weights, full, |b, s| (1.0 - 2.0 * s) * b * b + 2.0 * s * b),
        LayerBlendMode::HardLight => mix(dst, source, first, weights, full, |b, s| {
            if s < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) }
        }),
        LayerBlendMode::Darken => mix(dst, source, first, weights, full, |b, s| b.min(s)),
        LayerBlendMode::Lighten => mix(dst, source, first, weights, full, |b, s| b.max(s)),
        LayerBlendMode::Difference => mix(dst, source, first, weights, full, |b, s| (b - s).abs()),
        LayerBlendMode::Exclusion => mix(dst, source, first, weights, full, |b, s| b + s - 2.0 * b * s),
        _ => {
            for (s, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                let below: [f32; 3] = std::array::from_fn(|k| dst[k.min(N - 1)][s]);
                let above: [f32; 3] = std::array::from_fn(|k| source.planes[first + k.min(N - 1)][s]);
                let opaque = |[r, g, b]: [f32; 3]| [r, g, b, 1.0];
                let out = blend_layer_rgba_ex(opaque(below), opaque(above), w, mode, hdr);
                dst.iter_mut().zip(out).for_each(|(dst, v)| dst[s] = v);
            }
        }
    }
}

/// Blends heights, whose middle 0.5 is the level surface: a layer at that height raises and lowers nothing.
fn blend_heights(dst: [&mut [f32]; 1], source: &Source, weights: &[f32], full: bool, mode: LayerBlendMode, hdr: bool) {
    let range = |v: f32| if hdr { v } else { v.clamp(0.0, 1.0) };
    match mode {
        LayerBlendMode::Add => mix(dst, source, HEIGHT, weights, full, |b, s| range(b + (s - 0.5))),
        LayerBlendMode::Subtract => mix(dst, source, HEIGHT, weights, full, |b, s| range(b - (s - 0.5))),
        _ => blend_planes(dst, source, HEIGHT, weights, full, mode, hdr),
    }
}

fn combine_normals([x, y, z]: [&mut [f32]; 3], source: &Source, weights: &[f32]) {
    let [sx, sy, sz] = std::array::from_fn(|k| &source.planes[NORMAL + k][..weights.len()]);
    let (x, y, z) = (&mut x[..weights.len()], &mut y[..weights.len()], &mut z[..weights.len()]);
    for s in 0..weights.len() {
        let w = weights[s];
        if w <= FAINT {
            continue;
        }
        let (tx, ty, tz) = (sx[s], sy[s], sz[s]);
        if tx == 0.5 && ty == 0.5 && tz == 1.0 {
            continue;
        }
        let below = [x[s], y[s], z[s], 1.0];
        let combined = blend_normal_rnm(below, [tx, ty, tz, 1.0], w);
        [x[s], y[s], z[s]] = [combined[0], combined[1], combined[2]];
    }
}

thread_local! {
    /// Buffers of finished tiles. Fresh ones would cost page faults that take longer than the blending.
    static SPARE: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}
const MAX_SPARE: usize = 8;

/// The texels of a rectangle in every channel.
pub(crate) struct Piece {
    rect: Rect,
    planes: Vec<f32>,
    custom: BTreeMap<String, Vec<[f32; 4]>>,
}

impl Drop for Piece {
    fn drop(&mut self) {
        let planes = std::mem::take(&mut self.planes);
        if planes.capacity() == PLANES * TILE_TEXELS {
            SPARE.with_borrow_mut(|spare| {
                if spare.len() < MAX_SPARE {
                    spare.push(planes);
                }
            });
        }
    }
}

impl Clone for Piece {
    fn clone(&self) -> Self {
        let mut copy = Self::uninit(self.rect);
        copy.planes.copy_from_slice(&self.planes);
        copy.custom.clone_from(&self.custom);
        copy
    }
}

impl Piece {
    /// A piece whose texels hold anything.
    fn uninit(rect: Rect) -> Self {
        let len = PLANES * texels(rect);
        let mut planes = SPARE.with_borrow_mut(Vec::pop).unwrap_or_else(|| Vec::with_capacity(PLANES * TILE_TEXELS));
        planes.resize(len, 0.0);
        Self { rect, planes, custom: BTreeMap::new() }
    }

    /// What the lowest layer lies on.
    pub fn ground(rect: Rect, view: &StackView) -> Self {
        let mut piece = Self::uninit(rect);
        let count = texels(rect);
        const GROUND: [f32; PLANES] = [0.5, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0];
        if view.gate == PACK_CH_ALL {
            for (plane, value) in piece.planes.chunks_exact_mut(count).zip(GROUND) {
                plane.fill(value);
            }
        } else {
            for plane in planes_of(view.gate) {
                piece.planes[plane * count..(plane + 1) * count].fill(GROUND[plane]);
            }
        }
        if view.gate & PACK_CH_AORM != 0 {
            if let Some(map) = view.mesh_maps.get(&MeshMapKind::AmbientOcclusion) {
                piece.lay(map, AO, 1);
            }
        }
        if view.gate & PACK_CH_NORMAL != 0 {
            if let Some(map) = view.mesh_maps.get(&MeshMapKind::TangentNormal) {
                piece.lay(map, NORMAL, 3);
            }
        }
        piece.custom = view.custom.iter().map(|(name, spec)| (name.clone(), vec![spec.default_value; count])).collect();
        piece
    }

    /// Copies the first `channels` components of a texture's texels directly into planes without allocating a crop.
    fn lay(&mut self, src: &BakedMap, first: usize, channels: usize) {
        let [x0, y0, x1, y1] = self.rect;
        let width = (x1 - x0) as usize;
        let count = texels(self.rect);
        let stride = src.width as usize;
        if channels == 3 {
            let (p0, rest) = self.planes[first * count..(first + 3) * count].split_at_mut(count);
            let (p1, p2) = rest.split_at_mut(count);
            for (row_i, y) in (y0..y1).enumerate() {
                let off = row_i * width;
                let end = off + width;
                src.lanes3(y as usize * stride + x0 as usize, &mut p0[off..end], &mut p1[off..end], &mut p2[off..end]);
            }
            return;
        }
        for k in 0..channels {
            let plane = &mut self.planes[(first + k) * count..(first + k + 1) * count];
            for (row_i, y) in (y0..y1).enumerate() {
                src.lane(k, y as usize * stride + x0 as usize, &mut plane[row_i * width..(row_i + 1) * width]);
            }
        }
    }

    /// The part of a cached tile within `rect`, in the channels of `gate`.
    pub fn from_below(tile: &[f32], rect: Rect, gate: u32) -> Self {
        let mut piece = Self::uninit(rect);
        let count = texels(rect);
        let width = (rect[2] - rect[0]) as usize;
        for plane in planes_of(gate) {
            let rows = piece.planes[plane * count..(plane + 1) * count].chunks_exact_mut(width);
            for (row, at) in rows.zip(tile_rows(rect)) {
                row.copy_from_slice(&tile[plane * TILE_TEXELS + at..][..width]);
            }
        }
        piece
    }

    pub fn to_below(&self, tile: &mut [f32]) {
        let count = texels(self.rect);
        let width = (self.rect[2] - self.rect[0]) as usize;
        for plane in 0..PLANES {
            let rows = self.planes[plane * count..(plane + 1) * count].chunks_exact(width);
            for (row, at) in rows.zip(tile_rows(self.rect)) {
                tile[plane * TILE_TEXELS + at..][..width].copy_from_slice(row);
            }
        }
    }

    /// Calls `work` for each run of texels, on several threads when the piece is larger than a tile.
    fn for_spans(&mut self, work: impl Fn(Span, &mut Row, &mut Source) + Sync) {
        self.for_spans_from(Source::new, work);
    }

    fn for_spans_from(&mut self, source: impl Fn() -> Source + Sync, work: impl Fn(Span, &mut Row, &mut Source) + Sync) {
        let [x0, y0, x1, y1] = self.rect.map(|v| v as usize);
        let (width, count) = (x1 - x0, texels(self.rect));
        let planes = self.planes.as_mut_ptr() as usize;
        let run = |from: usize, to: usize| {
            let mut source = source();
            for y in y0 + from..y0 + to {
                for (left, right) in tile_columns(x0, x1) {
                    // SAFETY: the texel lies within the first plane, and each row is given to one thread.
                    let first = unsafe { (planes as *mut f32).add((y - y0) * width + left - x0) };
                    work(Span { y, x0: left, x1: right }, &mut Row { first, stride: count, len: right - left }, &mut source);
                }
            }
        };
        if count > TILE_TEXELS { parallel_for(y1 - y0, 8, run) } else { run(0, y1 - y0) }
    }

    /// Three planes of a color, or one gray plane, as a texture.
    fn texture(&self, first: usize) -> Tex2D {
        let count = texels(self.rect);
        let plane = |k: usize| &self.planes[(first + k) * count..(first + k + 1) * count];
        let data = if first == BASE {
            let (r, g, b, a) = (plane(0), plane(1), plane(2), plane(3));
            (0..count).map(|i| [r[i], g[i], b[i], a[i]]).collect()
        } else {
            plane(0).iter().map(|&v| [v, v, v, 1.0]).collect()
        };
        Tex2D { width: self.rect[2] - self.rect[0], height: self.rect[3] - self.rect[1], data }
    }

    fn set_texture(&mut self, first: usize, tex: &Tex2D) {
        let count = texels(self.rect);
        for k in 0..if first == BASE { 4 } else { 1 } {
            let plane = &mut self.planes[(first + k) * count..(first + k + 1) * count];
            plane.iter_mut().zip(&tex.data).for_each(|(dst, px)| *dst = px[k]);
        }
    }

    pub fn blend_layers(&mut self, layers: &[MaterialLayer], view: &StackView) {
        let mut anchors = HashMap::new();
        layers.iter().for_each(|layer| self.blend_layer(layer, view, &mut anchors));
    }

    fn blend_layer(&mut self, layer: &MaterialLayer, view: &StackView, anchors: &mut HashMap<String, AnchorSnapshot>) {
        if !layer.shows() {
            return;
        }
        let rect = self.rect;
        let mask = layer.mask_within(rect, view.masks(), anchors);
        let mask = mask.as_ref();
        let rules = Rules::of(layer, view);
        if let Some(name) = &layer.anchor_name {
            if let Some(snapshot) = anchor_of(layer, view, rect, mask) {
                anchors.insert(name.clone(), snapshot);
            }
        }
        if mask.is_some_and(|mask| hides(mask, rect)) && !layer.has_anchor() {
            return;
        }
        match &layer.kind {
            MaterialLayerKind::Fill { custom, .. } => {
                self.blend_fill(layer, view, mask, rules);
                for (name, &value) in custom {
                    self.blend_custom(name, layer, view, mask, |_, _| (value, 1.0));
                }
            }
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                let filtered = filtered_paint(layer, rect, |group| rules.on[group as usize]);
                self.blend_maps(&**channels, Some(paint_alpha), &filtered, layer, view, mask, rules);
            }
            MaterialLayerKind::ProceduralGraph { .. } => {
                if let Some(maps) = &layer.cached_pbr {
                    self.blend_maps(maps, None, &[], layer, view, mask, rules);
                }
            }
            // An adjustment covers nothing by itself.
            MaterialLayerKind::Adjustment { .. } if view.pass == Pass::HeightCover => {}
            MaterialLayerKind::Adjustment { filter } => self.adjust(filter, layer, mask, &rules),
            MaterialLayerKind::Group { children, pass_through: true } => {
                let even = layer.opacity >= 1.0 && mask.is_none() && layer.channels.0 == PbrChannelMask::ALL.0;
                if even {
                    children.iter().for_each(|child| self.blend_layer(child, view, anchors));
                } else {
                    let mut inner = self.clone();
                    children.iter().for_each(|child| inner.blend_layer(child, view, anchors));
                    self.fade_to(&inner, layer.opacity, mask, &rules);
                }
            }
            MaterialLayerKind::Group { children, pass_through: false } => {
                let raised = rules.on[Group::Height as usize] && children.iter().any(sets_height);
                let relief = raised && (view.pass == Pass::HeightCover || blends(rules.mode[Group::Height as usize]) || children.iter().any(adds_height));
                if relief {
                    self.blend_group_heights(children, layer, view, mask, anchors);
                }
                let rules = if raised && !relief { rules } else { rules.off(&[Group::Height]) };
                if view.pass != Pass::Channels && !rules.on[Group::Height as usize] {
                    return;
                }
                // Normals, occlusion and glow add to what is there, so a group collects its own from nothing. Occlusion and glow of a
                // group that takes the place of what is below start with that, or it would be gone where the group covers nothing.
                let nothing = [
                    (Group::Ao, AO, 1.0),
                    (Group::Normal, NORMAL, 0.5),
                    (Group::Normal, NORMAL + 1, 0.5),
                    (Group::Normal, NORMAL + 2, 1.0),
                    (Group::Emissive, EMISSIVE, 0.0),
                    (Group::Emissive, EMISSIVE + 1, 0.0),
                    (Group::Emissive, EMISSIVE + 2, 0.0),
                ];
                let adds = |group: Group| matches!(group, Group::Normal) || blends(rules.mode[group as usize]);
                let alone = |ground: Option<f32>| {
                    let mut inner = self.clone();
                    let count = texels(rect);
                    let mut fill = |plane: usize, value: f32| inner.planes[plane * count..(plane + 1) * count].fill(value);
                    nothing.into_iter().filter(|(group, ..)| adds(*group)).for_each(|(_, plane, value)| fill(plane, value));
                    if let Some(ground) = ground {
                        (BASE..=HEIGHT).for_each(|plane| fill(plane, ground));
                        inner.custom.values_mut().for_each(|texels| texels.fill([ground; 4]));
                    }
                    inner
                };
                let own = [Group::Base, Group::Metallic, Group::Roughness].iter().any(|&group| blends(rules.mode[group as usize]));
                if own || (!self.custom.is_empty() && blends(layer.blend_mode)) {
                    // On black and on white, the group's layers differ by what they let through.
                    let (mut black, mut white) = (alone(Some(0.0)), alone(Some(1.0)));
                    let mut seen = anchors.clone();
                    children.iter().for_each(|child| black.blend_layer(child, view, &mut seen));
                    children.iter().for_each(|child| white.blend_layer(child, view, anchors));
                    self.blend_piece(&black, Some(&white), layer, view, mask, &rules);
                } else {
                    let mut inner = alone(None);
                    children.iter().for_each(|child| inner.blend_layer(child, view, anchors));
                    self.blend_piece(&inner, None, layer, view, mask, &rules);
                }
            }
        }
    }

    /// Blends the heights of an isolated group. They count from the level surface, so the group adds up its own on level ground and
    /// lays them over what is below as far as they cover it.
    fn blend_group_heights(
        &mut self,
        children: &[MaterialLayer],
        layer: &MaterialLayer,
        view: &StackView,
        mask: Option<&MaskPlane>,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) {
        let count = texels(self.rect);
        let collect = |pass: Pass, ground: f32| {
            let mut inner = Self::uninit(self.rect);
            inner.planes[HEIGHT * count..(HEIGHT + 1) * count].fill(ground);
            let view = StackView { pass, ..*view };
            let mut seen = anchors.clone();
            children.iter().for_each(|child| inner.blend_layer(child, &view, &mut seen));
            inner
        };
        let cover = collect(Pass::HeightCover, 0.0);
        let heights = (view.pass != Pass::HeightCover).then(|| collect(Pass::Heights, 0.5));
        let mut rules = Rules::of(layer, view);
        (0..GROUPS).for_each(|group| rules.on[group] &= group == Group::Height as usize);
        let [left, top, right, _] = self.rect.map(|v| v as usize);
        self.for_spans(|span, row, source| {
            let at = HEIGHT * count + (span.y - top) * (right - left) + span.x0 - left;
            let covered = &cover.planes[at..][..row.len];
            source.weigh_evenly(&rules, mask.map(|mask| mask.row(span.y, span.x0, span.x1)), row.len);
            source.weights[Group::Height as usize].iter_mut().zip(covered).for_each(|(w, covered)| *w *= covered);
            if let Some(heights) = &heights {
                let lane = source.planes[HEIGHT].iter_mut().zip(&heights.planes[at..][..row.len]).zip(covered);
                lane.for_each(|((value, height), covered)| *value = 0.5 + (height - 0.5) / covered.max(FAINT));
            }
            row.blend(source, &rules);
        });
    }

    /// Goes part of the way to `other`, which has the layers of a group on top of this.
    fn fade_to(&mut self, other: &Self, opacity: f32, mask: Option<&MaskPlane>, rules: &Rules) {
        let count = texels(self.rect);
        let [left, top, right, _] = self.rect.map(|v| v as usize);
        let groups = [
            (Group::Base, BASE, 3),
            (Group::Opacity, OPACITY, 1),
            (Group::Metallic, METALLIC, 1),
            (Group::Roughness, ROUGHNESS, 1),
            (Group::Height, HEIGHT, 1),
            (Group::Ao, AO, 1),
            (Group::Normal, NORMAL, 3),
            (Group::Emissive, EMISSIVE, 3),
        ];
        let weight = |mask: Option<&[[f32; 1]]>, s: usize| (opacity * mask.map_or(1.0, |mask| mask[s][0])).clamp(0.0, 1.0);
        self.for_spans(|span, row, source| {
            let len = row.len;
            let weights = &mut source.weights[0][..len];
            let any = match mask {
                Some(mask) => {
                    let mrow = mask.row(span.y, span.x0, span.x1);
                    let mut any = false;
                    for (w, m) in weights.iter_mut().zip(mrow) {
                        let v = (opacity * m[0]).clamp(0.0, 1.0);
                        *w = v;
                        any |= v > 0.0;
                    }
                    any
                }
                None => {
                    let v = opacity.clamp(0.0, 1.0);
                    weights.fill(v);
                    v > 0.0
                }
            };
            if !any {
                return;
            }
            let at = (span.y - top) * (right - left) + span.x0 - left;
            for (_, first, planes) in groups.into_iter().filter(|(group, ..)| rules.on[*group as usize]) {
                for plane in first..first + planes {
                    let [lane] = row.planes(plane);
                    let to = &other.planes[plane * count + at..][..len];
                    for ((value, to), &w) in lane.iter_mut().zip(to).zip(weights.iter()) {
                        *value += (to - *value) * w;
                    }
                }
            }
        });
        for (name, texels) in &mut self.custom {
            let Some(to) = other.custom.get(name) else { continue };
            let mut at = 0;
            for span in spans(self.rect) {
                let mask = mask.map(|mask| mask.row(span.y, span.x0, span.x1));
                for s in 0..span.x1 - span.x0 {
                    let w = weight(mask, s);
                    let to = to[at + s];
                    texels[at + s].iter_mut().zip(to).for_each(|(value, to)| *value += (to - *value) * w);
                }
                at += span.x1 - span.x0;
            }
        }
    }

    /// Runs a filter over what lies below.
    fn adjust(&mut self, filter: &LayerFilter, layer: &MaterialLayer, mask: Option<&MaskPlane>, rules: &Rules) {
        // A channel outside the gate is not composited anew, so it is adjusted already.
        let adjusted = [(Group::Base, BASE), (Group::Roughness, ROUGHNESS), (Group::Height, HEIGHT)];
        let adjusted = adjusted.into_iter().filter(|(group, _)| rules.on[*group as usize]);
        if !filter.runs_on_lanes() {
            let mask = mask.map(|mask| crop(mask, self.rect).to_tex2d());
            for (_, first) in adjusted {
                let below = self.texture(first);
                let filtered = filter.apply(&below);
                self.set_texture(first, &eval_blend(&below, &filtered, mask.as_ref(), layer.blend_mode, layer.opacity));
            }
            return;
        }
        let mut rules = Rules { on: [false; GROUPS], mode: [layer.blend_mode; GROUPS], opacity: [layer.opacity; GROUPS], hdr: false, pass: rules.pass };
        adjusted.for_each(|(group, _)| rules.on[group as usize] = true);
        rules.on[Group::Opacity as usize] = rules.on[Group::Base as usize];
        self.for_spans(|span, row, source| {
            let len = row.len;
            source.weigh_evenly(&rules, mask.map(|mask| mask.row(span.y, span.x0, span.x1)), len);
            let below = row.planes::<PLANES>(0);
            if rules.on[Group::Base as usize] {
                for k in 0..3 {
                    source.planes[BASE + k][..len].copy_from_slice(below[BASE + k]);
                }
                let [r, g, b, opacity, ..] = &mut source.planes;
                filter.apply_lanes([&mut r[..len], &mut g[..len], &mut b[..len]]);
                opacity[..len].fill(1.0);
                for group in [Group::Base, Group::Opacity] {
                    source.weights[group as usize][..len].iter_mut().zip(&*below[OPACITY]).for_each(|(w, own)| *w *= own);
                }
            }
            for (group, plane) in [(Group::Roughness, ROUGHNESS), (Group::Height, HEIGHT)] {
                if rules.on[group as usize] {
                    source.planes[plane][..len].copy_from_slice(below[plane]);
                    filter.apply_gray_lane(&mut source.planes[plane][..len]);
                }
            }
            row.blend(source, &rules);
        });
    }

    fn blend_fill(&mut self, layer: &MaterialLayer, view: &StackView, mask: Option<&MaskPlane>, rules: Rules) {
        let MaterialLayerKind::Fill { base_color, metallic, roughness, height, emissive, maps, .. } = &layer.kind else { return };
        let mask_row = |span: Span| mask.map(|mask| mask.row(span.y, span.x0, span.x1));
        let uniform_masks = |rules: &Rules| -> (u8, u8) {
            let (mut active, mut full) = (0u8, 0u8);
            for g in 0..GROUPS {
                if !rules.on[g] {
                    continue;
                }
                let w = rules.opacity[g].clamp(0.0, 1.0);
                if w > FAINT {
                    active |= 1u8 << g;
                    if w == 1.0 {
                        full |= 1u8 << g;
                    }
                }
            }
            (active, full)
        };
        if maps.is_none() && !layer.is_filtered() {
            let rules = rules.off(&[Group::Normal, Group::Ao]);
            let has_mask = mask.is_some();
            let (u_active, u_full) = if !has_mask { uniform_masks(&rules) } else { (0, 0) };
            if !has_mask && u_active == 0 {
                return;
            }
            let uniform = || {
                let mut source = Source::new();
                let [r, g, b, a] = *base_color;
                let [er, eg, eb] = *emissive;
                let values = [r, g, b, a, *metallic, *roughness, *height, 1.0, 0.5, 0.5, 1.0, er, eg, eb];
                source.planes.iter_mut().zip(values).for_each(|(lane, value)| lane.fill(value));
                if !has_mask {
                    source.weigh_evenly(&rules, None, SPAN);
                }
                source
            };
            self.for_spans_from(uniform, |span, row, source| {
                if has_mask {
                    let (active, full) = source.weigh_evenly(&rules, mask_row(span), row.len);
                    if active != 0 {
                        row.blend_masked(source, &rules, Some(active), Some(full));
                    }
                } else {
                    row.blend_masked(source, &rules, Some(u_active), Some(u_full));
                }
            });
            return;
        }
        let rules = if maps.is_some() { rules.off(&[Group::Opacity]) } else { rules.off(&[Group::Opacity, Group::Normal, Group::Ao]) };
        let sampler = fill_sampler(layer, view);
        let direct = sampler.as_ref().filter(|_| !layer.is_filtered());
        if let Some(sampler) = direct.filter(|sampler| sampler.runs_on_rows()) {
            let rules = if sampler.has_normal() { rules } else { rules.off(&[Group::Normal]) };
            let mut fill_ch = 0u8;
            if rules.on[Group::Base as usize] { fill_ch |= FILL_BASE; }
            if rules.on[Group::Ao as usize] { fill_ch |= FILL_AO; }
            if rules.on[Group::Roughness as usize] { fill_ch |= FILL_ROUGHNESS; }
            if rules.on[Group::Metallic as usize] { fill_ch |= FILL_METALLIC; }
            if rules.on[Group::Height as usize] { fill_ch |= FILL_HEIGHT; }
            if rules.on[Group::Emissive as usize] { fill_ch |= FILL_EMISSIVE; }
            if rules.on[Group::Normal as usize] { fill_ch |= FILL_NORMAL; }
            if fill_ch == 0 {
                return;
            }
            let has_mask = mask.is_some();
            let (u_active, u_full) = if !has_mask { uniform_masks(&rules) } else { (0, 0) };
            if !has_mask && u_active == 0 {
                return;
            }
            // Packed maps without normals leave these as they are.
            let flat = || {
                let mut source = Source::new();
                source.planes[NORMAL..EMISSIVE].iter_mut().zip([0.5, 0.5, 1.0]).for_each(|(lane, value)| lane.fill(value));
                if !has_mask {
                    source.weigh_evenly(&rules, None, SPAN);
                }
                source
            };
            self.for_spans_from(flat, |span, row, source| {
                let mask = mask_row(span);
                if mask.is_some_and(|mask| !mask.iter().any(|[shown]| *shown > FAINT)) {
                    return;
                }
                let [r, g, b, _, metallic, roughness, height, ao, nx, ny, nz, er, eg, eb] = &mut source.planes;
                sampler.row(span.y, span.x0, row.len, fill_ch, [r, g, b, ao, roughness, metallic, height, er, eg, eb], [nx, ny, nz]);
                if has_mask {
                    let (active, full) = source.weigh_evenly(&rules, mask, row.len);
                    if active != 0 {
                        row.blend_masked(source, &rules, Some(active), Some(full));
                    }
                } else {
                    row.blend_masked(source, &rules, Some(u_active), Some(u_full));
                }
            });
            return;
        }
        let width = view.size.0 as usize;
        self.for_spans(|span, row, source| {
            let mask = mask_row(span);
            for s in 0..row.len {
                let alpha = mask.map_or(1.0, |mask| mask[s][0]);
                let i = span.y * width + span.x0 + s;
                let texel = match (direct, &layer.cached_pbr) {
                    _ if alpha <= FAINT => None,
                    (Some(sampler), _) => Some(sampler.texel(i)),
                    (None, Some(set)) => Some(FillTexel::of(set, i)),
                    (None, None) => None,
                };
                let Some(texel) = texel else {
                    source.hide(s);
                    continue;
                };
                source.set::<4>(BASE, s, texel.base_color);
                for (group, plane, value) in [
                    (Group::Metallic, METALLIC, texel.metallic),
                    (Group::Roughness, ROUGHNESS, texel.roughness),
                    (Group::Height, HEIGHT, texel.height),
                    (Group::Ao, AO, texel.ao),
                ] {
                    source.planes[plane][s] = value[0];
                    source.weights[group as usize][s] = rules.weight(group, alpha, value[3]);
                }
                let ([nx, ny, nz, _], [er, eg, eb, glow]) = (texel.normal, texel.emissive);
                source.set(NORMAL, s, [nx, ny, nz]);
                source.set(EMISSIVE, s, [er, eg, eb]);
                source.weights[Group::Base as usize][s] = rules.weight(Group::Base, alpha, texel.base_color[3]);
                source.weights[Group::Normal as usize][s] = rules.weight(Group::Normal, alpha, 1.0);
                source.weights[Group::Emissive as usize][s] = rules.weight(Group::Emissive, alpha, glow);
            }
            row.blend(source, &rules);
        });
    }

    fn blend_maps<'t, S: PbrPlanes>(
        &mut self,
        maps: &'t S,
        paint_alpha: Option<&TiledTex>,
        filtered: &[(usize, Tex2D)],
        layer: &MaterialLayer,
        view: &StackView,
        mask: Option<&MaskPlane>,
        rules: Rules,
    ) {
        let [base, metallic, roughness, height, normal, ao, emissive] = maps.planes();
        let missing = [(Group::Normal, normal), (Group::Ao, ao), (Group::Emissive, emissive)];
        let rules = missing.into_iter().filter(|(_, plane)| !plane.has_texels()).fold(rules, |rules, (group, _)| rules.off(&[group]));
        let glows = rules.on[Group::Emissive as usize];
        let [left, top, right, _] = self.rect.map(|v| v as usize);
        let has_filtered = !filtered.is_empty();
        self.for_spans(|span, row, source| {
            let Span { y, x0, x1 } = span;
            let alpha_zero = paint_alpha.is_some_and(|alpha| alpha.zero_at(x0, y));
            if alpha_zero && metallic.zero_at(x0, y) && (!glows || emissive.zero_at(x0, y)) {
                return;
            }
            let mask = mask.map(|mask| mask.row(y, x0, x1));
            // Painted texels carry their coverage per channel. Those of a graph cover everything.
            let alpha = if alpha_zero { None } else { paint_alpha.map(|alpha| PlaneRow::Color(alpha.row(y, x0, x1))) };
            let mut active_mask = 0u8;
            let mut full_mask = 0u8;
            // Cover source: 0..4 = component of `paint_alpha`, 4 = `metallic.w`, 5 = `emissive.w`.
            for (group, plane, (first, count), component, cover_src, own) in [
                (Group::Base, base, (BASE, 3), 0, 0u8, false),
                (Group::Opacity, base, (OPACITY, 1), 3, 4u8, false),
                (Group::Metallic, metallic, (METALLIC, 1), 0, 1u8, false),
                (Group::Roughness, roughness, (ROUGHNESS, 1), 0, 2u8, true),
                (Group::Height, height, (HEIGHT, 1), 0, 3u8, true),
                (Group::Normal, normal, (NORMAL, 3), 0, 3u8, false),
                (Group::Ao, ao, (AO, 1), 0, 0u8, true),
                (Group::Emissive, emissive, (EMISSIVE, 3), 0, 5u8, false),
            ] {
                if !rules.on[group as usize] {
                    continue;
                }
                if alpha_zero && cover_src < 4 {
                    continue;
                }
                let cover = if paint_alpha.is_some() {
                    match cover_src {
                        0..=3 => alpha.map(|a| (a, cover_src as usize)),
                        4 => Some((metallic.row(y, x0, x1), 3)),
                        _ => Some((emissive.row(y, x0, x1), 3)),
                    }
                } else {
                    None
                };
                let mut cached_texels = if own { Some(plane.row(y, x0, x1)) } else { None };
                let weights = &mut source.weights[group as usize][..row.len];
                let (any, full) = rules.weigh(group, weights, mask, cover, cached_texels.as_ref().and_then(|t| t.colors()));
                if any {
                    let bit = 1u8 << (group as usize);
                    active_mask |= bit;
                    if full {
                        full_mask |= bit;
                    }
                    let filtered = if has_filtered {
                        filtered.iter().find(|(p, _)| *p == first).map(|(_, tex)| &tex.data[(y - top) * (right - left) + x0 - left..][..row.len])
                    } else {
                        None
                    };
                    if let Some(colors) = filtered {
                        if count == 3 && component == 0 {
                            let [p0, p1, p2, ..] = &mut source.planes[first..] else { unreachable!() };
                            for (s, color) in colors.iter().enumerate() {
                                p0[s] = color[0];
                                p1[s] = color[1];
                                p2[s] = color[2];
                            }
                        } else {
                            for k in 0..count {
                                let lane = &mut source.planes[first + k][..row.len];
                                lane.iter_mut().zip(colors).for_each(|(value, color)| *value = color[k]);
                            }
                        }
                        continue;
                    }
                    let texels = *cached_texels.get_or_insert_with(|| plane.row(y, x0, x1));
                    if count == 3 && component == 0 {
                        if let Some(colors) = texels.colors() {
                            let [p0, p1, p2, ..] = &mut source.planes[first..] else { unreachable!() };
                            for (s, color) in colors[..row.len].iter().enumerate() {
                                p0[s] = color[0];
                                p1[s] = color[1];
                                p2[s] = color[2];
                            }
                            continue;
                        }
                    }
                    for k in 0..count {
                        let lane = &mut source.planes[first + k][..row.len];
                        texels.zip(lane, component + k, |value, texel| *value = texel);
                    }
                }
            }
            if active_mask != 0 {
                row.blend_masked(source, &rules, Some(active_mask), Some(full_mask));
            }
        });
        for (name, tex) in maps.custom() {
            self.blend_custom(name, layer, view, mask, |span, s| {
                let [r, g, b, a] = tex.row(span.y, span.x0, span.x1)[s];
                ([r, g, b, 1.0], if paint_alpha.is_some() { a } else { 1.0 })
            });
        }
    }

    /// Blends an isolated group, whose layers were blended among themselves in `inner`. With `white` they lie on black there and on
    /// white in it, which tells how much of what is below they cover.
    fn blend_piece(&mut self, inner: &Self, white: Option<&Self>, layer: &MaterialLayer, view: &StackView, mask: Option<&MaskPlane>, rules: &Rules) {
        let count = texels(self.rect);
        let [left, top, right, _] = self.rect.map(|v| v as usize);
        let cover = |black: f32, white: f32| (1.0 - (white - black)).clamp(0.0, 1.0);
        const GROUP_PLANES: [(Group, usize, usize); GROUPS] = [
            (Group::Base, BASE, 3),
            (Group::Opacity, OPACITY, 1),
            (Group::Metallic, METALLIC, 1),
            (Group::Roughness, ROUGHNESS, 1),
            (Group::Height, HEIGHT, 1),
            (Group::Ao, AO, 1),
            (Group::Normal, NORMAL, 3),
            (Group::Emissive, EMISSIVE, 3),
        ];
        self.for_spans(|span, row, source| {
            let (active, full) = source.weigh_evenly(rules, mask.map(|mask| mask.row(span.y, span.x0, span.x1)), row.len);
            if active == 0 {
                return;
            }
            let at = (span.y - top) * (right - left) + span.x0 - left;
            for (group, first, planes) in GROUP_PLANES {
                if active & (1u8 << (group as usize)) == 0 {
                    continue;
                }
                for plane in first..first + planes {
                    source.planes[plane][..row.len].copy_from_slice(&inner.planes[plane * count + at..][..row.len]);
                }
            }
            if let Some(white) = white {
                for (group, first, planes) in
                    [(Group::Base, BASE, 3), (Group::Opacity, OPACITY, 1), (Group::Metallic, METALLIC, 1), (Group::Roughness, ROUGHNESS, 1), (Group::Height, HEIGHT, 1)]
                {
                    if active & (1u8 << (group as usize)) == 0 {
                        continue;
                    }
                    for s in 0..row.len {
                        let covered = cover(source.planes[first][s], white.planes[first * count + at + s]);
                        source.weights[group as usize][s] *= covered;
                        let inv = 1.0 / covered.max(FAINT);
                        for plane in first..first + planes {
                            source.planes[plane][s] *= inv;
                        }
                    }
                }
                row.blend(source, rules);
            } else {
                row.blend_masked(source, rules, Some(active), Some(full));
            }
        });
        for (name, texels) in &inner.custom {
            let white = white.and_then(|white| white.custom.get(name));
            self.blend_custom(name, layer, view, mask, |span, s| {
                let at = (span.y - top) * (right - left) + span.x0 - left + s;
                let [r, g, b, _] = texels[at];
                let covered = white.map_or(1.0, |white| cover(r, white[at][0]));
                let [r, g, b] = if white.is_some() {
                    let inv = 1.0 / covered.max(FAINT);
                    [r * inv, g * inv, b * inv]
                } else {
                    [r, g, b]
                };
                ([r, g, b, 1.0], covered)
            });
        }
    }

    /// Blends a custom channel. `texel` gives the color and coverage of the texel at an index of a span.
    fn blend_custom(
        &mut self,
        name: &str,
        layer: &MaterialLayer,
        view: &StackView,
        mask: Option<&MaskPlane>,
        texel: impl Fn(Span, usize) -> ([f32; 4], f32),
    ) {
        let Some(dst) = self.custom.get_mut(name) else { return };
        let (mode, opacity) = layer.channel_overrides.custom.get(name).copied().unwrap_or((layer.blend_mode, layer.opacity));
        let hdr = view.custom.get(name).map_or(view.hdr, |spec| spec.hdr_unclamped);
        let mut at = 0;
        for span in spans(self.rect) {
            let mask = mask.map(|mask| mask.row(span.y, span.x0, span.x1));
            for s in 0..span.x1 - span.x0 {
                let (color, coverage) = texel(span, s);
                let alpha = (mask.map_or(1.0, |mask| mask[s][0]) * coverage).clamp(0.0, 1.0);
                if alpha > FAINT {
                    dst[at + s] = blend_layer_rgba_ex(dst[at + s], color, opacity * alpha, mode, hdr);
                }
            }
            at += span.x1 - span.x0;
        }
    }
}

/// Whether a mask is zero in all of `rect`.
fn hides(mask: &MaskPlane, rect: Rect) -> bool {
    let is_clear = |span: Span| match mask {
        MaskPlane::Whole(tex) if tex.zero_at(span.x0, span.y) => true,
        _ => mask.row(span.y, span.x0, span.x1).iter().all(|[shown]| *shown == 0.0),
    };
    spans(rect).all(is_clear)
}

/// Whether a blend mode takes what is below into account.
fn blends(mode: LayerBlendMode) -> bool {
    !matches!(mode, LayerBlendMode::Normal | LayerBlendMode::PassThrough)
}

/// Whether a layer, or one within it, has heights.
fn sets_height(layer: &MaterialLayer) -> bool {
    layer.shows()
        && layer.channels.contains(PbrChannelMask::HEIGHT)
        && match &layer.kind {
            MaterialLayerKind::Group { children, .. } => children.iter().any(sets_height),
            _ => true,
        }
}

/// Whether a layer's heights change those below it in its group instead of taking their place.
fn adds_height(layer: &MaterialLayer) -> bool {
    sets_height(layer)
        && match &layer.kind {
            MaterialLayerKind::Group { children, pass_through: true } => children.iter().any(adds_height),
            _ => blends(layer.channel_overrides.height.map_or(layer.blend_mode, |(mode, _)| mode)),
        }
}

fn texels([x0, y0, x1, y1]: Rect) -> usize {
    (x1 - x0) as usize * (y1 - y0) as usize
}

fn spans([x0, y0, x1, y1]: Rect) -> impl Iterator<Item = Span> {
    (y0 as usize..y1 as usize).flat_map(move |y| tile_columns(x0 as usize, x1 as usize).map(move |(x0, x1)| Span { y, x0, x1 }))
}

/// Where the rows of a rectangle within one tile start in that tile.
fn tile_rows([x0, y0, _, y1]: Rect) -> impl Iterator<Item = usize> {
    let within = |v: u32| v as usize & (SPAN - 1);
    (y0..y1).map(move |y| within(y) * SPAN + within(x0))
}

/// The planes that belong to the packed channels of `gate`.
fn planes_of(gate: u32) -> impl Iterator<Item = usize> {
    (0..PLANES).filter(move |&plane| {
        let channel = match plane {
            BASE..=OPACITY => PACK_CH_BASE,
            METALLIC | ROUGHNESS | AO => PACK_CH_AORM,
            EMISSIVE.. => PACK_CH_EMISSIVE,
            _ => PACK_CH_NORMAL,
        };
        gate & channel != 0
    })
}

/// Lays the maps of a Fill layer over the texture.
pub(crate) fn fill_sampler<'a>(layer: &'a MaterialLayer, view: &StackView<'a>) -> Option<FillSampler<'a>> {
    let MaterialLayerKind::Fill { maps: Some(maps), emissive, .. } = &layer.kind else { return None };
    Some(FillSampler {
        maps,
        place: Placement {
            projection: layer.projection,
            tiling: layer.projection_tiling.max(0.05),
            rotation: layer.uv_rotation_rad.sin_cos(),
            offset: layer.uv_offset,
            hardness: layer.triplanar_hardness.clamp(0.5, 16.0),
            edge_blend: layer.tile_edge_blend,
            ..Placement::over(view.mesh_maps, view.size, view.udims)
        },
        emissive: *emissive,
    })
}

/// What masks above can read of `layer`.
fn anchor_of(layer: &MaterialLayer, view: &StackView, rect: Rect, mask: Option<&MaskPlane>) -> Option<AnchorSnapshot> {
    let even = |value| Tex2D::new(rect[2] - rect[0], rect[3] - rect[1], value);
    let gray = |v: f32| even([v, v, v, 1.0]);
    let shape = || mask.map_or_else(|| gray(1.0), |mask| crop(mask, rect).to_tex2d());
    match &layer.kind {
        MaterialLayerKind::Fill { base_color, metallic, roughness, height, custom, maps, .. } => {
            let mut snapshot = AnchorSnapshot {
                mask: shape(),
                base_color: even(*base_color),
                height: gray(*height),
                roughness: gray(*roughness),
                metallic: gray(*metallic),
                custom: custom.iter().map(|(name, &value)| (name.clone(), even(value))).collect(),
            };
            if maps.is_none() && !layer.is_filtered() {
                return Some(snapshot);
            }
            let sampler = fill_sampler(layer, view).filter(|_| !layer.is_filtered());
            let width = view.size.0 as usize;
            let texels = spans(rect).flat_map(|span| span.y * width + span.x0..span.y * width + span.x1);
            for (at, i) in texels.enumerate() {
                let texel = match (&sampler, &layer.cached_pbr) {
                    (Some(sampler), _) => sampler.texel(i),
                    (None, Some(set)) => FillTexel::of(set, i),
                    (None, None) => break,
                };
                snapshot.base_color.data[at] = texel.base_color;
                snapshot.height.data[at] = texel.height;
                snapshot.roughness.data[at] = texel.roughness;
                snapshot.metallic.data[at] = texel.metallic;
            }
            Some(snapshot)
        }
        MaterialLayerKind::Paint { channels, paint_alpha } => {
            // Paint in any channel counts. The four are kept apart in the coverage.
            let mut shape = crop(&**paint_alpha, rect);
            shape.data.iter_mut().for_each(|px| {
                let most = px.iter().copied().fold(0.0, f32::max);
                *px = [most, most, most, 1.0];
            });
            let mut snapshot = anchor_of_maps(&**channels, shape, rect);
            for (plane, tex) in filtered_paint(layer, rect, |_| true) {
                match plane {
                    BASE => snapshot.base_color = tex,
                    METALLIC => snapshot.metallic = tex,
                    ROUGHNESS => snapshot.roughness = tex,
                    HEIGHT => snapshot.height = tex,
                    _ => {}
                }
            }
            Some(snapshot)
        }
        MaterialLayerKind::ProceduralGraph { .. } => layer.cached_pbr.as_ref().map(|maps| anchor_of_maps(maps, shape(), rect)),
        _ => None,
    }
}

/// What the mask of layer `id` can read of the layers blended before it. They have to be prepared.
pub(crate) fn anchors_below(layers: &[MaterialLayer], id: u32, view: &StackView, rect: Rect) -> HashMap<String, AnchorSnapshot> {
    fn gather(layers: &[MaterialLayer], id: u32, view: &StackView, rect: Rect, anchors: &mut HashMap<String, AnchorSnapshot>) -> bool {
        layers.iter().any(|layer| {
            if layer.id == id {
                return true;
            }
            if let Some(name) = layer.anchor_name.as_ref().filter(|_| layer.shows()) {
                let mask = layer.mask_within(rect, view.masks(), anchors);
                if let Some(snapshot) = anchor_of(layer, view, rect, mask.as_ref()) {
                    anchors.insert(name.clone(), snapshot);
                }
            }
            matches!(&layer.kind, MaterialLayerKind::Group { children, .. } if gather(children, id, view, rect, anchors))
        })
    }
    let mut anchors = HashMap::new();
    gather(layers, id, view, rect, &mut anchors);
    anchors
}

/// What a painted layer shows within `rect` in the `wanted` channels that its filters change, each with its first plane.
fn filtered_paint(layer: &MaterialLayer, rect: Rect, wanted: impl Fn(Group) -> bool) -> Vec<(usize, Tex2D)> {
    let MaterialLayerKind::Paint { channels, paint_alpha } = &layer.kind else { return Vec::new() };
    if !layer.is_filtered() {
        return Vec::new();
    }
    let [base, metallic, roughness, height, _, ao, emissive] = channels.planes();
    // With where the coverage of each channel is kept.
    let covered = [
        (Group::Base, BASE, base, Some(0)),
        (Group::Metallic, METALLIC, metallic, Some(1)),
        (Group::Roughness, ROUGHNESS, roughness, Some(2)),
        (Group::Height, HEIGHT, height, Some(3)),
        (Group::Ao, AO, ao, Some(0)),
        (Group::Emissive, EMISSIVE, emissive, None),
    ];
    let mut alpha = None;
    let mut out = Vec::new();
    for (channel, (group, first, plane, cover)) in FILTERED.into_iter().zip(covered) {
        let filters: Vec<&ChannelFilter> = layer.filters.iter().filter(|filter| filter.changes(channel)).collect();
        if filters.is_empty() || !plane.has_texels() || !wanted(group) {
            continue;
        }
        let mut colors = plane.crop(rect);
        if filters.iter().any(|filter| !filter.filter.is_local()) {
            let coverage: Vec<f32> = match cover {
                Some(k) => alpha.get_or_insert_with(|| crop(&**paint_alpha, rect)).data.iter().map(|px| px[k]).collect(),
                None => colors.data.iter().map(|px| px[3]).collect(),
            };
            bleed(&mut colors, &coverage);
        }
        out.push((first, filters.iter().fold(colors, |colors, filter| filter.apply(channel, &colors))));
    }
    out
}

/// Gives texels without paint the color of the paint around, or a filter that reads neighbours would mix them in.
fn bleed(colors: &mut Tex2D, coverage: &[f32]) {
    let around = Tex2D {
        width: colors.width,
        height: colors.height,
        data: colors
            .data
            .iter()
            .zip(coverage)
            .map(|(px, &a)| [px[0] * a, px[1] * a, px[2] * a, a])
            .collect(),
    };
    let spread = LayerFilter::Blur { radius: BLEED }.apply(&around);
    for (i, (px, &a)) in colors.data.iter_mut().zip(coverage).enumerate() {
        let s = spread.data[i];
        if a <= FAINT && s[3] > 1e-4 {
            let inv = 1.0 / s[3];
            px[0] = s[0] * inv;
            px[1] = s[1] * inv;
            px[2] = s[2] * inv;
        }
    }
}

fn anchor_of_maps<S: PbrPlanes>(maps: &S, mask: Tex2D, rect: Rect) -> AnchorSnapshot {
    let [base_color, metallic, roughness, height, ..] = maps.planes().map(|plane| if plane.has_texels() { plane.crop(rect) } else { Tex2D::empty(1, 1) });
    let custom = maps.custom().iter().map(|(name, tex)| (name.clone(), crop(tex, rect))).collect();
    AnchorSnapshot { mask, base_color, height, roughness, metallic, custom }
}

/// The parts of `rects` that lie in different tiles.
pub(crate) fn tiles_of(rects: &[Rect]) -> Vec<Rect> {
    let cuts = |from: u32, to: u32| tile_columns(from as usize, to as usize).map(|(from, to)| (from as u32, to as u32));
    rects
        .iter()
        .flat_map(|&[x0, y0, x1, y1]| cuts(y0, y1).flat_map(move |(top, bottom)| cuts(x0, x1).map(move |(left, right)| [left, top, right, bottom])))
        .collect()
}

fn prepare(layers: &mut [MaterialLayer], rects: &[Rect], view: &StackView) {
    for &rect in rects {
        layers.iter_mut().for_each(|layer| layer.prepare(rect, view));
    }
}

/// A composite that threads write to in separate places.
struct Canvas {
    base_color: usize,
    /// Metallic, roughness, height and AO.
    grays: [usize; 4],
    normal: usize,
    emissive: usize,
    custom: BTreeMap<String, usize>,
    width: usize,
}

impl Canvas {
    fn new(dst: &mut Composite, view: &StackView) -> Self {
        let (w, h) = view.size;
        for (name, spec) in view.custom {
            dst.custom.entry(name.clone()).or_insert_with(|| Tex2D::new(w, h, spec.default_value));
        }
        fn address<const N: usize>(tex: &mut Texture<N>) -> usize {
            tex.data.as_mut_ptr() as usize
        }
        Self {
            base_color: address(&mut dst.base_color),
            grays: [&mut dst.metallic, &mut dst.roughness, &mut dst.height, &mut dst.ao].map(address),
            normal: address(&mut dst.normal),
            emissive: address(&mut dst.emissive),
            custom: dst.custom.iter_mut().map(|(name, tex)| (name.clone(), address(tex))).collect(),
            width: w as usize,
        }
    }

    /// Stores the channels in `gate`, and returns whether a height changed. Of heights and normals, those of `relief`.
    ///
    /// # Safety
    /// The composite must be alive and unborrowed, and no other thread may write within the piece's rectangle.
    unsafe fn store(&self, piece: &Piece, gate: u32, relief: Relief) -> bool {
        let count = texels(piece.rect);
        let plane = |plane: usize| &piece.planes[plane * count..(plane + 1) * count];
        let color = |first: usize| [plane(first), plane(first + 1), plane(first + 2)];
        let [metallic, roughness, height, ao] = self.grays;
        let mut height_changed = false;
        if gate & PACK_CH_BASE != 0 {
            let ([r, g, b], a) = (color(BASE), plane(OPACITY));
            self.rows(piece.rect, self.base_color, |row: &mut [[f32; 4]], at| {
                let part = |plane: &[f32]| -> *const f32 { plane[at..at + row.len()].as_ptr() };
                let (r, g, b, a) = (part(r), part(g), part(b), part(a));
                for (s, px) in row.iter_mut().enumerate() {
                    // SAFETY: each part is as long as the row.
                    *px = unsafe { [*r.add(s), *g.add(s), *b.add(s), *a.add(s)] };
                }
            });
        }
        if gate & PACK_CH_AORM != 0 {
            for (dst, src) in [(metallic, METALLIC), (roughness, ROUGHNESS), (ao, AO)] {
                let plane = plane(src);
                self.rows(piece.rect, dst, |row: &mut [[f32; 1]], at| {
                    // SAFETY: `[f32; 1]` has the exact same layout as `f32`, and `plane` has at least `at + row.len()` elements.
                    unsafe { std::ptr::copy_nonoverlapping(plane.as_ptr().add(at), row.as_mut_ptr().cast::<f32>(), row.len()) };
                });
            }
        }
        if gate & PACK_CH_NORMAL != 0 {
            if relief != Relief::Normal {
                let plane = plane(HEIGHT);
                self.rows(piece.rect, height, |row: &mut [[f32; 1]], at| {
                    let src = &plane[at..at + row.len()];
                    if height_changed {
                        // SAFETY: `[f32; 1]` has the exact same layout as `f32`.
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), row.as_mut_ptr().cast::<f32>(), row.len()) };
                    } else {
                        for ([old], &new) in row.iter_mut().zip(src) {
                            height_changed |= (*old - new).abs() > 1e-6;
                            *old = new;
                        }
                    }
                });
            }
            if relief != Relief::Height {
                self.colors(piece.rect, self.normal, color(NORMAL));
            }
        }
        if gate & PACK_CH_EMISSIVE != 0 {
            self.colors(piece.rect, self.emissive, color(EMISSIVE));
        }
        for (name, texels) in &piece.custom {
            if let Some(&dst) = self.custom.get(name) {
                self.rows(piece.rect, dst, |row: &mut [[f32; 4]], at| row.copy_from_slice(&texels[at..at + row.len()]));
            }
        }
        height_changed
    }

    fn colors(&self, rect: Rect, dst: usize, [r, g, b]: [&[f32]; 3]) {
        self.rows(rect, dst, |row: &mut [[f32; 3]], at| {
            let part = |plane: &[f32]| -> *const f32 { plane[at..at + row.len()].as_ptr() };
            let (r, g, b) = (part(r), part(g), part(b));
            for (s, px) in row.iter_mut().enumerate() {
                // SAFETY: each part is as long as the row.
                *px = unsafe { [*r.add(s), *g.add(s), *b.add(s)] };
            }
        });
    }

    fn rows<const N: usize>(&self, [x0, y0, x1, y1]: Rect, dst: usize, mut write: impl FnMut(&mut [[f32; N]], usize)) {
        let len = (x1 - x0) as usize;
        for (row, y) in (y0 as usize..y1 as usize).enumerate() {
            // SAFETY: only `store` leads here. The rectangle lies within the composite.
            let texels = unsafe { std::slice::from_raw_parts_mut((dst as *mut [f32; N]).add(y * self.width + x0 as usize), len) };
            write(texels, row * len);
        }
    }
}

/// Composites `layers` within `rects`, on what the cache holds of the layers below them if there is one.
/// With `whole`, each rectangle is blended in one piece, for layers that read the surroundings of a texel.
/// Returns whether a height changed.
pub(crate) fn composite(
    layers: &mut [MaterialLayer],
    dst: &mut Composite,
    rects: &[Rect],
    below: Option<&BelowLayerCache>,
    whole: bool,
    relief: Relief,
    view: &StackView,
) -> bool {
    prepare(layers, rects, view);
    let layers = &*layers;
    let canvas = Canvas::new(dst, view);
    let height_changed = AtomicBool::new(false);
    let blend = |rect: Rect| {
        let tile = below.and_then(|cache| {
            let slot = (rect[1] >> DIRTY_TILE_SHIFT) * cache.cols + (rect[0] >> DIRTY_TILE_SHIFT);
            cache.tiles[slot as usize].as_deref()
        });
        let mut piece = tile.map_or_else(|| Piece::ground(rect, view), |tile| Piece::from_below(tile, rect, view.gate));
        piece.blend_layers(layers, view);
        // SAFETY: `dst` is borrowed for the whole call, and the rectangles don't overlap.
        if unsafe { canvas.store(&piece, view.gate, relief) } {
            height_changed.store(true, Ordering::Relaxed);
        }
    };
    if whole {
        rects.iter().copied().for_each(blend);
    } else {
        let tiles = tiles_of(rects);
        parallel_for(tiles.len(), 1, |from, to| tiles[from..to].iter().copied().for_each(&blend));
    }
    height_changed.into_inner()
}

/// Composites the layers below the edited one in the tiles of `rects` that the cache doesn't hold yet.
pub(crate) fn fill_below(layers: &mut [MaterialLayer], cache: &mut BelowLayerCache, wanted: &[Rect], view: &StackView) {
    let (w, h) = view.size;
    let mut missing = DirtyTileGrid::new(w, h);
    let mut slots = Vec::new();
    cache.begin_step();
    for [x, y, ..] in tiles_of(wanted) {
        let (column, row) = (x >> DIRTY_TILE_SHIFT, y >> DIRTY_TILE_SHIFT);
        if !cache.wants(column, row) {
            cache.valid_tiles.mark_tile(column, row);
            missing.mark_tile(column, row);
            slots.push((column, row, std::mem::take(&mut cache.tiles[(row * cache.cols + column) as usize])));
        }
    }
    if slots.is_empty() {
        return;
    }
    let mut rects = Vec::new();
    missing.collect_merged_rects(&mut rects);
    // Later edits read other channels from the same tiles.
    let view = &StackView { gate: PACK_CH_ALL, ..*view };
    prepare(layers, &rects, view);
    let layers = &*layers;
    let tiles = slots.as_mut_ptr() as usize;
    parallel_for(slots.len(), 1, |from, to| {
        // SAFETY: each slot is given to one thread, and `slots` outlives the loop.
        let slots = unsafe { std::slice::from_raw_parts_mut((tiles as *mut (u32, u32, Option<Box<[f32]>>)).add(from), to - from) };
        for (column, row, tile) in slots {
            let (x, y) = (*column << DIRTY_TILE_SHIFT, *row << DIRTY_TILE_SHIFT);
            let mut piece = Piece::ground([x, y, (x + DIRTY_TILE_SIZE).min(w), (y + DIRTY_TILE_SIZE).min(h)], view);
            piece.blend_layers(layers, view);
            // Allocated here, so that threads share the work of getting fresh memory.
            piece.to_below(tile.get_or_insert_with(|| vec![0.0; BELOW_FLOATS].into()));
        }
    });
    for (column, row, tile) in slots {
        cache.tiles[(row * cache.cols + column) as usize] = tile;
    }
    cache.trim();
}
