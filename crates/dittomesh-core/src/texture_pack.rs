//! Turns the blended texture into the 8-bit images that a renderer shows. Their first row is the top one.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::material_graph::Composite;
use crate::paint_tile_engine::{DIRTY_TILE_SHIFT, PACK_CH_AORM, PACK_CH_BASE, PACK_CH_EMISSIVE, PACK_CH_NORMAL};
use crate::pool::parallel_for;
use crate::rect_tex::Rect;
use crate::tile_blend::tiles_of;

const SPAN: usize = 1 << DIRTY_TILE_SHIFT;
const SRGB_STEPS: usize = 4096;
const STRONGEST_GLOW: f32 = 16.0;

/// `0xAARRGGBB` images to write, all of the texture's size. An image that is `None` is left out.
pub(crate) struct Images<'a> {
    /// sRGB, with the opacity in its alpha.
    pub base: Option<&'a mut [u32]>,
    /// AO, roughness and metallic, with the height in its alpha.
    pub aorm: Option<&'a mut [u32]>,
    /// With its green turned over, like the rows.
    pub normal: Option<&'a mut [u32]>,
    /// sRGB. Its alpha tells how bright it is: the colour as it is at 255, up to [`STRONGEST_GLOW`] times that at 0.
    pub emissive: Option<&'a mut [u32]>,
}

impl Images<'_> {
    pub fn fit(&self, (w, h): (u32, u32)) -> bool {
        let needed = w as usize * h as usize;
        [&self.base, &self.aorm, &self.normal, &self.emissive].into_iter().flatten().all(|image| image.len() >= needed)
    }
}

/// Packs `rects`, which do not overlap, directly into `images` without reading destination pixels or tracking tile changes.
pub(crate) fn pack_direct(composite: &Composite, (w, h): (u32, u32), rects: &[Rect], images: &mut Images, opaque: bool) {
    let tiles = tiles_of(rects);
    if tiles.is_empty() {
        return;
    }
    let at = |image: &mut Option<&mut [u32]>| image.as_deref_mut().map(|pixels| pixels.as_mut_ptr() as usize);
    let (base, aorm, normal, emissive) = (at(&mut images.base), at(&mut images.aorm), at(&mut images.normal), at(&mut images.emissive));
    let srgb = srgb_table();
    let alpha = if opaque { 0xFF00_0000 } else { 0 };
    parallel_for(tiles.len(), 2, |from, to| {
        for &[x0, y0, x1, y1] in &tiles[from..to] {
            let count = (x1 - x0) as usize;
            let stride = w as usize;
            let x0 = x0 as usize;
            if let Some(image) = base {
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    pack_color(srgb, &composite.base_color.data[src..src + count], alpha, row);
                }
            }
            if let Some(image) = aorm {
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    let planes = [
                        &composite.height.data[src..src + count],
                        &composite.ao.data[src..src + count],
                        &composite.roughness.data[src..src + count],
                        &composite.metallic.data[src..src + count],
                    ];
                    pack_planes(planes, row);
                }
            }
            if let Some(image) = normal {
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    pack_normal(&composite.normal.data[src..src + count], row);
                }
            }
            if let Some(image) = emissive {
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    pack_glow(srgb, &composite.emissive.data[src..src + count], row);
                }
            }
        }
    });
}

/// Packs `rects`, which do not overlap, and returns their tiles with the `PACK_CH_*` bits of the images that got other pixels there.
pub(crate) fn pack(composite: &Composite, (w, h): (u32, u32), rects: &[Rect], images: &mut Images, opaque: bool) -> Vec<(Rect, u32)> {
    let tiles = tiles_of(rects);
    let changed: Vec<AtomicU32> = tiles.iter().map(|_| AtomicU32::new(0)).collect();
    let at = |image: &mut Option<&mut [u32]>| image.as_deref_mut().map(|pixels| pixels.as_mut_ptr() as usize);
    let (base, aorm, normal, emissive) = (at(&mut images.base), at(&mut images.aorm), at(&mut images.normal), at(&mut images.emissive));
    let srgb = srgb_table();
    let alpha = if opaque { 0xFF00_0000 } else { 0 };
    parallel_for(tiles.len(), 2, |from, to| {
        for (&[x0, y0, x1, y1], changed) in tiles[from..to].iter().zip(&changed[from..to]) {
            let count = (x1 - x0) as usize;
            let stride = w as usize;
            let x0 = x0 as usize;
            let mut touched = 0u32;
            if let Some(image) = base {
                let mut dirty = false;
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    let colors = &composite.base_color.data[src..src + count];
                    if dirty {
                        pack_color(srgb, colors, alpha, row);
                    } else if write_if_changed(row, |out| pack_color(srgb, colors, alpha, out)) {
                        dirty = true;
                        touched |= PACK_CH_BASE;
                    }
                }
            }
            if let Some(image) = aorm {
                let mut dirty = false;
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    let planes = [
                        &composite.height.data[src..src + count],
                        &composite.ao.data[src..src + count],
                        &composite.roughness.data[src..src + count],
                        &composite.metallic.data[src..src + count],
                    ];
                    if dirty {
                        pack_planes(planes, row);
                    } else if write_if_changed(row, |out| pack_planes(planes, out)) {
                        dirty = true;
                        touched |= PACK_CH_AORM;
                    }
                }
            }
            if let Some(image) = normal {
                let mut dirty = false;
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    let normals = &composite.normal.data[src..src + count];
                    if dirty {
                        pack_normal(normals, row);
                    } else if write_if_changed(row, |out| pack_normal(normals, out)) {
                        dirty = true;
                        touched |= PACK_CH_NORMAL;
                    }
                }
            }
            if let Some(image) = emissive {
                let mut dirty = false;
                for y in y0..y1 {
                    let src = y as usize * stride + x0;
                    let dst = (h - 1 - y) as usize * stride + x0;
                    // SAFETY: the images hold a pixel for every texel, and no two tiles share one.
                    let row = unsafe { std::slice::from_raw_parts_mut((image as *mut u32).add(dst), count) };
                    let colors = &composite.emissive.data[src..src + count];
                    if dirty {
                        pack_glow(srgb, colors, row);
                    } else if write_if_changed(row, |out| pack_glow(srgb, colors, out)) {
                        dirty = true;
                        touched |= PACK_CH_EMISSIVE;
                    }
                }
            }
            changed.store(touched, Ordering::Relaxed);
        }
    });
    tiles.into_iter().zip(changed).map(|(tile, changed)| (tile, changed.into_inner())).collect()
}

/// Packs into a stack buffer and writes into `row` only if any pixel changed.
#[inline(always)]
fn write_if_changed(row: &mut [u32], fill: impl FnOnce(&mut [u32])) -> bool {
    let mut fresh = [0u32; SPAN];
    let fresh = &mut fresh[..row.len()];
    fill(fresh);
    if row != &*fresh {
        row.copy_from_slice(fresh);
        true
    } else {
        false
    }
}

/// `v` from 0 to 1 as a whole number up to `top`.
#[inline(always)]
fn whole(v: f32, top: f32) -> u32 {
    let scaled = v.max(0.0).min(1.0) * top + 0.5;
    // SAFETY: `max` turned NaN into 0, so the number lies between 0.5 and `top + 0.5`.
    unsafe { scaled.to_int_unchecked::<i32>() as u32 }
}

#[inline(always)]
fn byte(v: f32) -> u32 {
    whole(v, 255.0)
}

/// Texels may have a fourth number, the opacity. `alpha` is laid over it.
#[inline(always)]
fn pack_color<const N: usize>(srgb: &[u8; SRGB_STEPS + 1], colors: &[[f32; N]], alpha: u32, out: &mut [u32]) {
    let len = out.len().min(colors.len());
    let (out, colors) = (&mut out[..len], &colors[..len]);
    if N <= 3 || alpha == 0xFF00_0000 {
        for i in 0..len {
            let color = colors[i];
            out[i] = alpha | tones(srgb, [color[0], color[1], color[2]]);
        }
    } else {
        for i in 0..len {
            let color = colors[i];
            out[i] = alpha | (byte(color[N - 1]) << 24) | tones(srgb, [color[0], color[1], color[2]]);
        }
    }
}

#[inline(always)]
fn tones(srgb: &[u8; SRGB_STEPS + 1], color: [f32; 3]) -> u32 {
    // SAFETY: `whole(v, SRGB_STEPS as f32)` clamps `v` to `[0.0, 1.0]`, producing `0..=SRGB_STEPS`, and `srgb` has length `SRGB_STEPS + 1`.
    let [r, g, b] = color.map(|v| u32::from(unsafe { *srgb.get_unchecked(whole(v, SRGB_STEPS as f32) as usize) }));
    (r << 16) | (g << 8) | b
}

/// How many times brighter than its colour a glow with this alpha is.
pub(crate) fn glow_of(alpha: u32) -> f32 {
    1.0 + (255 - alpha.min(255)) as f32 * (STRONGEST_GLOW - 1.0) / 255.0
}

const INV_GLOW_SPAN: f32 = 1.0 / (STRONGEST_GLOW - 1.0);

#[inline(always)]
fn pack_glow(srgb: &[u8; SRGB_STEPS + 1], colors: &[[f32; 3]], out: &mut [u32]) {
    for (out, &color) in out.iter_mut().zip(colors) {
        let peak = color[0].max(color[1]).max(color[2]);
        if peak <= 0.0 {
            *out = 0xFF00_0000;
        } else if peak <= 1.0 {
            *out = 0xFF00_0000 | tones(srgb, color);
        } else {
            let strength = peak.min(STRONGEST_GLOW);
            let inv_s = 1.0 / strength;
            let alpha = byte((STRONGEST_GLOW - strength) * INV_GLOW_SPAN);
            *out = (alpha << 24) | tones(srgb, [color[0] * inv_s, color[1] * inv_s, color[2] * inv_s]);
        }
    }
}

#[inline(always)]
fn pack_planes([a, r, g, b]: [&[[f32; 1]]; 4], out: &mut [u32]) {
    let len = out.len().min(a.len()).min(r.len()).min(g.len()).min(b.len());
    let (out, a, r, g, b) = (&mut out[..len], &a[..len], &r[..len], &g[..len], &b[..len]);
    for i in 0..len {
        out[i] = (byte(a[i][0]) << 24) | (byte(r[i][0]) << 16) | (byte(g[i][0]) << 8) | byte(b[i][0]);
    }
}

#[inline(always)]
fn pack_normal(normals: &[[f32; 3]], out: &mut [u32]) {
    let len = out.len().min(normals.len());
    let (out, normals) = (&mut out[..len], &normals[..len]);
    for i in 0..len {
        let n = normals[i];
        out[i] = 0xFF00_0000 | (byte(n[0]) << 16) | (byte(1.0 - n[1]) << 8) | byte(n[2]);
    }
}

fn srgb_table() -> &'static [u8; SRGB_STEPS + 1] {
    static TABLE: std::sync::OnceLock<[u8; SRGB_STEPS + 1]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            let x = i as f32 / SRGB_STEPS as f32;
            let s = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
        })
    })
}

/// Joins neighbours in a list of rectangles until at most `most` are left. They may cover more than before.
pub(crate) fn join(rects: &mut Vec<Rect>, most: usize) {
    if rects.len() > most {
        let group = rects.len().div_ceil(most.max(1));
        let around = |rects: &[Rect]| {
            rects.iter().copied().reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]).unwrap_or_default()
        };
        *rects = rects.chunks(group).map(around).collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_graph::LayerBlendMode;
    use crate::material_layers::{MaterialLayerStack, MultiChannelBrush, PbrChannelMask};

    type Four = [Vec<u32>; 4];

    fn pack_stack(stack: &mut MaterialLayerStack, [base, aorm, normal, emissive]: &mut Four, full: bool) -> (Vec<[u32; 4]>, u32) {
        let mut rects = [[0; 4]; 5];
        let (count, channels) = stack.pack_dirty_pbr_tiles_argb_flipped(base, aorm, Some(normal), Some(emissive), &mut rects, full);
        (rects[..count as usize].to_vec(), channels)
    }

    #[test]
    fn only_images_and_tiles_with_other_pixels_are_reported() {
        const SIZE: u32 = 300;
        let blank = || -> Four { std::array::from_fn(|_| vec![0; (SIZE * SIZE) as usize]) };
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        stack.add_fill_layer("Base", [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
        let paint = stack.add_paint_layer("Paint");
        let brush = MultiChannelBrush { base_color: [0.9, 0.1, 0.1, 1.0], channels: PbrChannelMask::BASE_COLOR, strength: 1.0, ..Default::default() };
        for u in [0.1, 0.9] {
            stack.paint_2d_dab(paint, u, 0.1, brush, 0.05, false);
        }
        let mut kept = blank();
        assert_eq!(pack_stack(&mut stack, &mut kept, true).0, [[0, 0, SIZE, SIZE]]);
        assert_eq!(pack_stack(&mut stack, &mut kept, false).0.len(), 0);

        let props = |stack: &mut MaterialLayerStack, opacity| stack.set_layer_props(paint, true, opacity, LayerBlendMode::Normal, PbrChannelMask::ALL);
        props(&mut stack, 0.5);
        let (rects, channels) = pack_stack(&mut stack, &mut kept, false);
        assert_eq!(channels, PACK_CH_BASE);
        assert!(rects.len() >= 2 && rects.iter().map(|r| r[2] * r[3]).sum::<u32>() < SIZE * SIZE / 4, "{rects:?}");
        let mut whole = blank();
        pack_stack(&mut stack, &mut whole, true);
        assert!(kept == whole);

        props(&mut stack, 0.5001);
        assert_eq!(pack_stack(&mut stack, &mut kept, false), (vec![], 0));
    }

    #[test]
    fn glow_above_one_keeps_its_colour_and_tells_its_strength() {
        let mut out = [0; 4];
        pack_glow(srgb_table(), &[[1.0, 0.0, 0.0], [4.0, 0.0, 4.0], [16.0, 16.0, 0.0], [40.0, 0.0, 0.0]], &mut out);
        assert_eq!(out, [0xFFFF_0000, 0xCCFF_00FF, 0x00FF_FF00, 0x00FF_0000]);
    }

    #[test]
    fn many_rectangles_are_joined_into_few_that_cover_them() {
        let all: Vec<Rect> = (0..11).map(|i| [i * 10, i, i * 10 + 5, i + 1]).collect();
        let mut few = all.clone();
        join(&mut few, 4);
        assert_eq!(few.len(), 4);
        assert!(all.iter().all(|r| few.iter().any(|f| f[0] <= r[0] && f[1] <= r[1] && f[2] >= r[2] && f[3] >= r[3])));
    }
}
