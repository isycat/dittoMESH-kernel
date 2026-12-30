//! A small copy of a layer stack that keeps up while a slider moves. It has the same layers and settings, with every
//! painted plane, fill texture and baked map reduced, so it blends in a fraction of the time.

use super::*;
use crate::material_graph::{linear_to_srgb_sqrt_lut, linear_to_srgb_with_lut, srgb8_to_linear_lut};
use crate::tiled_tex::TILE_TEXELS;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

const SIDE: u32 = crate::paint_tile_engine::DIRTY_TILE_SIZE;
const MAX_FACTOR: u32 = 8;
/// What a texel outside the UV islands counts for next to one inside.
const OUTSIDE: f32 = 1e-6;

/// Reduced copies, each with the original it was made from. A copy counts as long as its original is alive and unchanged.
type Copies<K, T> = HashMap<K, (Weak<T>, Arc<T>)>;

/// The parts of a [`MaterialLayerStack`] that its small copy takes over as they are.
#[derive(Debug, Clone, PartialEq)]
struct Frame {
    size: [u32; 4],
    factor: u32,
    surface: u64,
    hdr: bool,
    custom: Vec<(String, [f32; 4], bool)>,
}

/// Makes and updates the small copy of one stack.
#[derive(Debug, Default)]
pub struct LivePreview {
    frame: Option<Frame>,
    masks: Copies<usize, TiledTex<1>>,
    alphas: Copies<usize, TiledTex>,
    paints: Copies<(usize, usize), PaintChannels>,
    fills: Copies<(usize, u32), PackedPbrMaps>,
    /// Apart from the fills, since masks read the bytes of a color as they are.
    pictures: Copies<(usize, u32), PackedPbrMaps>,
}

/// A number that no other call returns.
pub(super) fn new_surface_version() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed)
}

impl LivePreview {
    /// How many times smaller the copy is so that no edge is longer than `max_edge`, if that makes it smaller at all.
    fn factor(stack: &MaterialLayerStack, max_edge: u32) -> Option<u32> {
        let (w, h) = (stack.width, stack.height);
        let (tile_w, tile_h) = (stack.tile_width(), stack.tile_height());
        let mut factor = 1;
        while factor < MAX_FACTOR && w.max(h) / factor > max_edge {
            factor *= 2;
        }
        let fits = |edge: u32| edge.is_multiple_of(factor) && edge / factor >= SIDE;
        (factor > 1 && max_edge > 0 && fits(tile_w) && fits(tile_h)).then_some(factor)
    }

    /// Brings `small` up to date with `stack`. What that changes stays pending in `small`.
    /// Returns false when `stack` needs no smaller copy.
    pub fn sync(&mut self, small: &mut MaterialLayerStack, stack: &MaterialLayerStack, max_edge: u32) -> bool {
        let Some(factor) = Self::factor(stack, max_edge) else { return false };
        let frame = Frame {
            size: [stack.width, stack.height, stack.udim_cols, stack.udim_rows],
            factor,
            surface: stack.surface_version,
            hdr: stack.hdr_unclamped,
            custom: stack.custom_channels.iter().map(|(name, spec)| (name.clone(), spec.default_value, spec.hdr_unclamped)).collect(),
        };
        let mut last = std::mem::take(self);
        if last.frame.as_ref() != Some(&frame) {
            *small = small_frame(stack, factor);
            last = Self::default();
        }
        self.frame = Some(frame);
        let mut layers: Vec<MaterialLayer> = stack.layers.iter().map(MaterialLayer::clone_for_undo).collect();
        let reduce = Reduce { factor, tile_width: small.tile_width(), inside: stack.inside_texels(), width: stack.width as usize };
        layers.iter_mut().for_each(|layer| self.reduce_layer(layer, &last, &reduce));
        small.next_id = stack.next_id;
        small.replace_layers(layers);
        small.set_height_normal_strength(stack.height_normal_strength);
        true
    }

    fn reduce_layer(&mut self, layer: &mut MaterialLayer, last: &Self, by: &Reduce) {
        layer.filters.iter_mut().for_each(|filter| by.reduce_filter(&mut filter.filter));
        for effect in &mut layer.mask.effects {
            match &mut effect.op {
                MaskEffectOp::Filter(filter) => by.reduce_filter(filter),
                MaskEffectOp::Picture(MaskPicture { maps: Some(maps), tiling, .. }) => {
                    let factor = by.fill_factor(maps, *tiling);
                    if factor > 1 {
                        let key = (Arc::as_ptr(maps) as usize, factor);
                        *maps = keep(&mut self.pictures, &last.pictures, key, maps, || reduce_maps(maps, factor, false));
                    }
                }
                MaskEffectOp::FaceGroupSelect { feather_px, .. } => *feather_px /= by.factor as f32,
                _ => {}
            }
        }
        if let Some(mask) = &mut layer.mask.bitmap {
            let key = Arc::as_ptr(mask) as usize;
            *mask = keep(&mut self.masks, &last.masks, key, mask, || by.plane(mask, None));
        }
        let detail = layer.projection_tiling;
        match &mut layer.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                let (alpha_key, key) = (Arc::as_ptr(paint_alpha) as usize, Arc::as_ptr(channels) as usize);
                // The colors depend on the alpha too, so a new alpha makes the old colors useless.
                let known = alive(&last.alphas, &alpha_key, paint_alpha);
                let old_paints = if known { &last.paints } else { &HashMap::new() };
                let small = keep(&mut self.paints, old_paints, (key, alpha_key), channels, || by.channels(channels, paint_alpha));
                *paint_alpha = keep(&mut self.alphas, &last.alphas, alpha_key, paint_alpha, || by.plane(paint_alpha, None));
                *channels = small;
            }
            MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), tiling, .. } => {
                let factor = by.fill_factor(maps, tiling.abs().max(detail.abs()));
                if factor > 1 {
                    let key = (Arc::as_ptr(maps) as usize, factor);
                    *maps = keep(&mut self.fills, &last.fills, key, maps, || reduce_maps(maps, factor, true));
                }
            }
            MaterialLayerKind::Adjustment { filter } => by.reduce_filter(filter),
            MaterialLayerKind::Group { children, .. } => children.iter_mut().for_each(|child| self.reduce_layer(child, last, by)),
            _ => {}
        }
    }
}

fn alive<K: std::hash::Hash + Eq, T>(copies: &Copies<K, T>, key: &K, original: &Arc<T>) -> bool {
    // A painted original moves out of its block, which leaves this reference without a target.
    copies.get(key).and_then(|(from, _)| from.upgrade()).is_some_and(|from| Arc::ptr_eq(&from, original))
}

fn keep<K: std::hash::Hash + Eq + Copy, T>(now: &mut Copies<K, T>, last: &Copies<K, T>, key: K, original: &Arc<T>, make: impl FnOnce() -> T) -> Arc<T> {
    if let Some((_, copy)) = now.get(&key) {
        return Arc::clone(copy);
    }
    let copy = if alive(last, &key, original) { Arc::clone(&last[&key].1) } else { Arc::new(make()) };
    now.insert(key, (Arc::downgrade(original), Arc::clone(&copy)));
    copy
}

pub(crate) struct Reduce<'a> {
    factor: u32,
    /// Texels across one UDIM tile of the small stack.
    tile_width: u32,
    /// Not zero inside the UV islands. Empty when they are unknown.
    inside: &'a [u8],
    width: usize,
}

impl<'a> Reduce<'a> {
    /// Blocks of `factor` × `factor` texels, a power of two up to a tile, of textures `width` wide.
    pub(crate) fn blocks(factor: u32, inside: &'a [u8], width: usize) -> Self {
        Self { factor, tile_width: 0, inside, width }
    }

    /// Settings in texels cover the same area with fewer of them.
    fn reduce_filter(&self, filter: &mut LayerFilter) {
        match filter {
            LayerFilter::Blur { radius } => *radius /= self.factor as f32,
            LayerFilter::SlopeBlur { intensity, .. } => *intensity /= self.factor as f32,
            _ => {}
        }
    }

    /// How far a fill texture can shrink before the small stack would show it blurred.
    fn fill_factor(&self, maps: &PackedPbrMaps, tiling: f32) -> u32 {
        let mut factor = 1;
        while factor < self.factor
            && maps.width.is_multiple_of(factor * 2)
            && maps.height.is_multiple_of(factor * 2)
            && (maps.width.min(maps.height) / (factor * 2)) as f32 * tiling.max(1e-3) >= self.tile_width as f32
        {
            factor *= 2;
        }
        factor
    }

    pub(crate) fn channels(&self, channels: &PaintChannels, alpha: &TiledTex) -> PaintChannels {
        let PaintChannels { base_color, metallic, roughness, height, normal, ao, emissive, custom } = channels;
        let alpha = Some(alpha);
        PaintChannels {
            base_color: self.plane(base_color, alpha),
            metallic: self.plane(metallic, alpha),
            roughness: self.plane(roughness, alpha),
            height: self.plane(height, alpha),
            normal: self.plane(normal, alpha),
            ao: self.plane(ao, alpha),
            emissive: self.plane(emissive, alpha),
            custom: custom.iter().map(|(name, tex)| (name.clone(), self.plane(tex, alpha))).collect(),
        }
    }

    /// Averages blocks of texels. Those with paint count by how much of it they have, so that unpainted ones don't tint the edge.
    pub(crate) fn plane<const N: usize>(&self, tex: &TiledTex<N>, alpha: Option<&TiledTex>) -> TiledTex<N> {
        let factor = self.factor;
        let (w, h) = (tex.width / factor, tex.height / factor);
        if tex.is_empty() {
            return TiledTex::empty(w, h);
        }
        let blank = tex.blank_value();
        let alpha = alpha.filter(|alpha| !alpha.is_empty());
        let columns = tex.width.div_ceil(SIDE);
        TiledTex::from_tile_buf_opt(w, h, blank, |[x0, y0, x1, y1], buf| {
            let (from, to) = ([x0 * factor, y0 * factor], [x1 * factor, y1 * factor]);
            let ty_end = to[1].div_ceil(SIDE);
            let tx_end = to[0].div_ceil(SIDE);
            let mut any = false;
            'scan: for tile_y in from[1] / SIDE..ty_end {
                for tile_x in from[0] / SIDE..tx_end {
                    if !tex.is_unpainted((tile_y * columns + tile_x) as usize) {
                        any = true;
                        break 'scan;
                    }
                }
            }
            if !any {
                return false;
            }
            buf.fill(blank);
            let out_w = x1 - x0;
            for tile_y in from[1] / SIDE..ty_end {
                for tile_x in from[0] / SIDE..tx_end {
                    if !tex.is_unpainted((tile_y * columns + tile_x) as usize) {
                        let area = [tile_x * SIDE, tile_y * SIDE, ((tile_x + 1) * SIDE).min(to[0]), ((tile_y + 1) * SIDE).min(to[1])];
                        self.average(tex, alpha, area, from, out_w, buf);
                    }
                }
            }
            true
        })
    }

    /// Writes the blocks of one tile, whose edge is a multiple of the block's.
    fn average<const N: usize>(&self, tex: &TiledTex<N>, alpha: Option<&TiledTex>, [x0, y0, x1, y1]: Rect, origin: [u32; 2], out_w: u32, out: &mut [[f32; N]]) {
        let factor = self.factor as usize;
        let factor_shift = factor.trailing_zeros();
        let count = (x1 - x0) as usize;
        let out_count = count >> factor_shift;
        let mut sums = [([0.0f32; N], 0.0f32); SIDE as usize];
        for row in (y0..y1).step_by(factor) {
            sums[..out_count].fill(([0.0; N], 0.0));
            for y in row as usize..(row as usize + factor) {
                let texels = tex.data.span(y, x0 as usize, x1 as usize);
                let paint = alpha.map(|alpha| alpha.data.span(y, x0 as usize, x1 as usize));
                let first = y * self.width + x0 as usize;
                let inside = self.inside.get(first..first + count);
                match (inside, paint) {
                    (Some(inside), Some(paint)) => {
                        for i in 0..count {
                            let base_w = if inside[i] != 0 { 1.0 } else { OUTSIDE };
                            let p = paint[i];
                            let weight = base_w * p[0].max(p[1]).max(p[2]).max(p[3]).max(0.0);
                            let texel = texels[i];
                            let (sum, total) = &mut sums[i >> factor_shift];
                            for k in 0..N {
                                sum[k] += texel[k] * weight;
                            }
                            *total += weight;
                        }
                    }
                    (None, Some(paint)) => {
                        for i in 0..count {
                            let p = paint[i];
                            let weight = p[0].max(p[1]).max(p[2]).max(p[3]).max(0.0);
                            let texel = texels[i];
                            let (sum, total) = &mut sums[i >> factor_shift];
                            for k in 0..N {
                                sum[k] += texel[k] * weight;
                            }
                            *total += weight;
                        }
                    }
                    (Some(inside), None) => {
                        for i in 0..count {
                            let weight = if inside[i] != 0 { 1.0 } else { OUTSIDE };
                            let texel = texels[i];
                            let (sum, total) = &mut sums[i >> factor_shift];
                            for k in 0..N {
                                sum[k] += texel[k] * weight;
                            }
                            *total += weight;
                        }
                    }
                    (None, None) => {
                        for i in 0..count {
                            let texel = texels[i];
                            let (sum, total) = &mut sums[i >> factor_shift];
                            for k in 0..N {
                                sum[k] += texel[k];
                            }
                            *total += 1.0;
                        }
                    }
                }
            }
            let at = (((row - origin[1]) >> factor_shift) * out_w + ((x0 - origin[0]) >> factor_shift)) as usize;
            for (out, (sum, total)) in out[at..].iter_mut().zip(&sums[..out_count]) {
                if *total > 0.0 {
                    let inv = 1.0 / *total;
                    *out = sum.map(|sum| sum * inv);
                }
            }
        }
    }
}

/// Averages blocks of texels. With `color`, those of the base color by the light they stand for.
fn reduce_maps(maps: &PackedPbrMaps, factor: u32, color: bool) -> PackedPbrMaps {
    let (w, h) = (maps.width / factor, maps.height / factor);
    let src_w = maps.width as usize;
    let f = factor as usize;
    let out_w = w as usize;
    let block_count = factor * factor;
    let inv_count = 1.0 / block_count as f32;
    let half_block = block_count >> 1;
    let block_shift = block_count.trailing_zeros();
    let reduce = |map: &[u32], color: bool| -> Vec<u32> {
        if map.is_empty() {
            return Vec::new();
        }
        let total = (w * h) as usize;
        let mut out: Vec<u32> = Vec::with_capacity(total);
        // SAFETY: every row belongs to one call, and all `w * h` pixels are written before read.
        unsafe { out.set_len(total) };
        let texels = out.as_mut_ptr() as usize;
        let span_w = out_w * f;
        if color {
            let to_linear = srgb8_to_linear_lut();
            let srgb_lut = linear_to_srgb_sqrt_lut();
            parallel_for(h as usize, 8, |from, to| {
                for y in from..to {
                    let base_row = y * f * src_w;
                    // SAFETY: each row `y` is exclusively owned in `from..to`, and `out` outlives the loop.
                    let dst_row = unsafe { std::slice::from_raw_parts_mut((texels as *mut u32).add(y * out_w), out_w) };
                    if f == 2 {
                        let r0 = &map[base_row..base_row + span_w];
                        let r1 = &map[base_row + src_w..base_row + src_w + span_w];
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let i = x * 2;
                            let (p0, p1, p2, p3) = (r0[i], r0[i + 1], r1[i], r1[i + 1]);
                            if p0 == p1 && p0 == p2 && p0 == p3 {
                                *dst = p0;
                                continue;
                            }
                            let s0 = to_linear[(p0 >> 24) as usize]
                                + to_linear[(p1 >> 24) as usize]
                                + to_linear[(p2 >> 24) as usize]
                                + to_linear[(p3 >> 24) as usize];
                            let s1 = to_linear[((p0 >> 16) & 0xFF) as usize]
                                + to_linear[((p1 >> 16) & 0xFF) as usize]
                                + to_linear[((p2 >> 16) & 0xFF) as usize]
                                + to_linear[((p3 >> 16) & 0xFF) as usize];
                            let s2 = to_linear[((p0 >> 8) & 0xFF) as usize]
                                + to_linear[((p1 >> 8) & 0xFF) as usize]
                                + to_linear[((p2 >> 8) & 0xFF) as usize]
                                + to_linear[((p3 >> 8) & 0xFF) as usize];
                            let s3 = to_linear[(p0 & 0xFF) as usize]
                                + to_linear[(p1 & 0xFF) as usize]
                                + to_linear[(p2 & 0xFF) as usize]
                                + to_linear[(p3 & 0xFF) as usize];
                            let c0 = (linear_to_srgb_with_lut(s0 * 0.25, srgb_lut) * 255.0 + 0.5) as u32;
                            let c1 = (linear_to_srgb_with_lut(s1 * 0.25, srgb_lut) * 255.0 + 0.5) as u32;
                            let c2 = (linear_to_srgb_with_lut(s2 * 0.25, srgb_lut) * 255.0 + 0.5) as u32;
                            let c3 = (linear_to_srgb_with_lut(s3 * 0.25, srgb_lut) * 255.0 + 0.5) as u32;
                            *dst = (c0 << 24) | (c1 << 16) | (c2 << 8) | c3;
                        }
                    } else {
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let x_off = x * f;
                            let first = map[base_row + x_off];
                            let mut all_same = true;
                            'same: for sy in 0..f {
                                let row_start = base_row + sy * src_w + x_off;
                                for &px in &map[row_start..row_start + f] {
                                    if px != first {
                                        all_same = false;
                                        break 'same;
                                    }
                                }
                            }
                            if all_same {
                                *dst = first;
                                continue;
                            }
                            let mut sums = [0.0f32; 4];
                            for sy in 0..f {
                                let row_start = base_row + sy * src_w + x_off;
                                for &px in &map[row_start..row_start + f] {
                                    sums[0] += to_linear[(px >> 24) as usize];
                                    sums[1] += to_linear[((px >> 16) & 0xFF) as usize];
                                    sums[2] += to_linear[((px >> 8) & 0xFF) as usize];
                                    sums[3] += to_linear[(px & 0xFF) as usize];
                                }
                            }
                            let mut px = 0u32;
                            for sum in sums {
                                let value = linear_to_srgb_with_lut(sum * inv_count, srgb_lut);
                                px = (px << 8) | (value * 255.0 + 0.5) as u32;
                            }
                            *dst = px;
                        }
                    }
                }
            });
        } else if block_count.is_power_of_two() && factor <= MAX_FACTOR {
            // For `factor <= 8`, each byte sum is at most 64 * 255 = 16320 < 65536, so two channels fit in one u32.
            parallel_for(h as usize, 8, |from, to| {
                for y in from..to {
                    let base_row = y * f * src_w;
                    // SAFETY: each row `y` is exclusively owned in `from..to`, and `out` outlives the loop.
                    let dst_row = unsafe { std::slice::from_raw_parts_mut((texels as *mut u32).add(y * out_w), out_w) };
                    if f == 2 {
                        let r0 = &map[base_row..base_row + span_w];
                        let r1 = &map[base_row + src_w..base_row + src_w + span_w];
                        for x in 0..out_w {
                            let i = x * 2;
                            let (p0, p1, p2, p3) = (r0[i], r0[i + 1], r1[i], r1[i + 1]);
                            let ag = ((p0 >> 8) & 0x00FF_00FF)
                                + ((p1 >> 8) & 0x00FF_00FF)
                                + ((p2 >> 8) & 0x00FF_00FF)
                                + ((p3 >> 8) & 0x00FF_00FF);
                            let rb = (p0 & 0x00FF_00FF)
                                + (p1 & 0x00FF_00FF)
                                + (p2 & 0x00FF_00FF)
                                + (p3 & 0x00FF_00FF);
                            dst_row[x] = ((((ag >> 16) + 2) >> 2) << 24)
                                | ((((rb >> 16) + 2) >> 2) << 16)
                                | ((((ag & 0xFFFF) + 2) >> 2) << 8)
                                | (((rb & 0xFFFF) + 2) >> 2);
                        }
                    } else {
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let x_off = x * f;
                            let mut ag = 0u32;
                            let mut rb = 0u32;
                            for sy in 0..f {
                                let row_start = base_row + sy * src_w + x_off;
                                for &px in &map[row_start..row_start + f] {
                                    ag += (px >> 8) & 0x00FF_00FF;
                                    rb += px & 0x00FF_00FF;
                                }
                            }
                            *dst = ((((ag >> 16) + half_block) >> block_shift) << 24)
                                | ((((rb >> 16) + half_block) >> block_shift) << 16)
                                | ((((ag & 0xFFFF) + half_block) >> block_shift) << 8)
                                | (((rb & 0xFFFF) + half_block) >> block_shift);
                        }
                    }
                }
            });
        } else {
            parallel_for(h as usize, 8, |from, to| {
                for y in from..to {
                    let base_row = y * f * src_w;
                    // SAFETY: each row `y` is exclusively owned in `from..to`, and `out` outlives the loop.
                    let dst_row = unsafe { std::slice::from_raw_parts_mut((texels as *mut u32).add(y * out_w), out_w) };
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let x_off = x * f;
                        let mut s0 = 0u32;
                        let mut s1 = 0u32;
                        let mut s2 = 0u32;
                        let mut s3 = 0u32;
                        for sy in 0..f {
                            let row_start = base_row + sy * src_w + x_off;
                            for &px in &map[row_start..row_start + f] {
                                s0 += px >> 24;
                                s1 += (px >> 16) & 0xFF;
                                s2 += (px >> 8) & 0xFF;
                                s3 += px & 0xFF;
                            }
                        }
                        *dst = (((s0 + half_block) / block_count) << 24)
                            | (((s1 + half_block) / block_count) << 16)
                            | (((s2 + half_block) / block_count) << 8)
                            | ((s3 + half_block) / block_count);
                    }
                }
            });
        }
        out
    };
    PackedPbrMaps { width: w, height: h, base: reduce(&maps.base, color), aorm: reduce(&maps.aorm, false), emissive: reduce(&maps.emissive, false), glow: maps.glow, normal: reduce(&maps.normal, false) }
}

/// A small stack without layers that shows the same surface as `stack`.
fn small_frame(stack: &MaterialLayerStack, factor: u32) -> MaterialLayerStack {
    let mut small = MaterialLayerStack::new_udim(stack.tile_width() / factor, stack.tile_height() / factor, stack.udim_cols, stack.udim_rows);
    small.color_depth = stack.color_depth;
    small.color_space = stack.color_space;
    small.hdr_unclamped = stack.hdr_unclamped;
    small.normal_flip_green = stack.normal_flip_green;
    small.custom_channels = stack.custom_channels.clone();
    for (name, spec) in &small.custom_channels {
        small.composite.custom.insert(name.clone(), Tex2D::new(small.width, small.height, spec.default_value));
    }
    let (width, wide) = (small.width as usize, stack.width as usize);
    let height = small.height as usize;
    let count = width * height;
    let f = factor as usize;
    let inside = stack.inside_texels();
    // The texel of each block that stands for it, inside an island if the block touches one.
    let half = f / 2;
    let mut picked: Vec<usize> = Vec::with_capacity(count);
    // SAFETY: `usize` is Copy and every index `0..count` is written in `parallel_for` below before read.
    unsafe { picked.set_len(count) };
    let picked_ptr = picked.as_mut_ptr() as usize;
    parallel_for(height, 16, |from, to| {
        let out = picked_ptr as *mut usize;
        for y in from..to {
            let row_base = y * width;
            let src_y = y * f * wide;
            for x in 0..width {
                let first = src_y + x * f;
                let middle = first + half * wide + half;
                let pick = if inside.is_empty() || inside[middle] != 0 {
                    middle
                } else {
                    let mut found = middle;
                    'block: for dy in 0..f {
                        let row = first + dy * wide;
                        for dx in 0..f {
                            if inside[row + dx] != 0 {
                                found = row + dx;
                                break 'block;
                            }
                        }
                    }
                    found
                };
                // SAFETY: each row `y` belongs to one chunk, and `picked` outlives the loop.
                unsafe { *out.add(row_base + x) = pick };
            }
        }
    });
    let size = (stack.width, stack.height);
    let picked_ref = &picked;
    small.mesh_maps = stack
        .mesh_maps
        .iter()
        .filter(|(_, map)| (map.width, map.height) == size)
        .map(|(kind, map)| (*kind, map.gather(picked_ref, small.width, small.height)))
        .collect();
    if !inside.is_empty() && stack.uv_gutter_source.len() == inside.len() {
        let mut mask: Vec<u8> = Vec::with_capacity(count);
        let mut sources: Vec<u32> = Vec::with_capacity(count);
        // SAFETY: `u8` and `u32` are Copy and every index `0..count` is written in `parallel_for` below before read.
        unsafe {
            mask.set_len(count);
            sources.set_len(count);
        }
        let mask_ptr = mask.as_mut_ptr() as usize;
        let src_ptr = sources.as_mut_ptr() as usize;
        let gutter_src = &stack.uv_gutter_source;
        let f_shift = f.trailing_zeros();
        let wide_pow2 = wide.is_power_of_two();
        let wide_mask = wide.wrapping_sub(1);
        let wide_shift = wide.trailing_zeros();
        parallel_for(height, 16, |from, to| {
            let m_out = mask_ptr as *mut u8;
            let s_out = src_ptr as *mut u32;
            for y in from..to {
                let row_base = y * width;
                let src_y = y * f * wide;
                for x in 0..width {
                    let i = row_base + x;
                    let in_island = u8::from(inside[picked_ref[i]] != 0);
                    let source = if in_island == 0 {
                        let first = src_y + x * f;
                        let mut found = u32::MAX;
                        'block: for dy in 0..f {
                            let row = first + dy * wide;
                            for dx in 0..f {
                                let s = gutter_src[row + dx];
                                if s != u32::MAX {
                                    let su = s as usize;
                                    let (sy, sx) = if wide_pow2 { (su >> wide_shift, su & wide_mask) } else { (su / wide, su % wide) };
                                    found = ((sy >> f_shift) * width + (sx >> f_shift)) as u32;
                                    break 'block;
                                }
                            }
                        }
                        found
                    } else {
                        u32::MAX
                    };
                    // SAFETY: each row `y` belongs to one chunk, and both vectors outlive the loop.
                    unsafe {
                        *m_out.add(i) = in_island;
                        *s_out.add(i) = source;
                    }
                }
            }
        });
        small.uv_inside_mask = mask;
        small.index_gutter((0u32..).zip(sources.iter().copied()).filter(|(_, source)| *source != u32::MAX));
        small.uv_gutter_source = sources;
    }
    small
}

impl MaterialLayerStack {
    /// Which texels lie inside a UV island, or nothing when that is unknown.
    fn inside_texels(&self) -> &[u8] {
        if self.uv_inside_mask.len() == self.width as usize * self.height as usize { &self.uv_inside_mask } else { &[] }
    }
}

const _: () = assert!(TILE_TEXELS == (SIDE * SIDE) as usize && SIDE.is_multiple_of(MAX_FACTOR));
