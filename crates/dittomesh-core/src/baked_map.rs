//! Baked mesh maps, stored in 16 bits a number and with only the channels that differ from texel to texel.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::material_graph::Tex2D;
use crate::pool::parallel_for;
use crate::rect_tex::Rect;

/// A map baked from a mesh, read as colors. Copies share the texels.
#[derive(Debug, Clone)]
pub struct BakedMap {
    pub width: u32,
    pub height: u32,
    texels: Arc<Texels>,
    /// Baked from the mesh it is for, so it can be baked again at any time. A map from a high-poly mesh cannot.
    pub(crate) own: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum Texels {
    Even([f32; 4]),
    /// The same number for red, green and blue, and one alpha for the whole map.
    Gray(Vec<[u16; 1]>, f32),
    Color(Vec<[u16; 3]>, f32),
    Full(Vec<[u16; 4]>),
    /// Numbers outside 0 to 1.
    Wide(Vec<[f32; 4]>),
}

/// What stands for 1. It is even, so that the 0.5 of a flat normal or height stays exact.
const ONE: f32 = 65534.0;
const INV_ONE: f32 = 1.0 / ONE;

#[inline]
fn number(stored: u16) -> f32 {
    f32::from(stored) * INV_ONE
}

impl From<Tex2D> for BakedMap {
    fn from(map: Tex2D) -> Self {
        const ONE_ALPHA: u8 = 1 << 0;
        const GRAY: u8 = 1 << 1;
        const EVEN: u8 = 1 << 2;
        const IN_UNIT: u8 = 1 << 3;
        let first = map.data.first().copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let f_bits = first.map(f32::to_bits);
        let flags = AtomicU8::new(ONE_ALPHA | GRAY | EVEN | IN_UNIT);
        parallel_for(map.data.len(), 1 << 15, |from, to| {
            let mut keep = flags.load(Ordering::Relaxed);
            if keep == 0 {
                return;
            }
            for px in &map.data[from..to] {
                if (keep & ONE_ALPHA) != 0 && px[3].to_bits() != f_bits[3] {
                    keep &= !(ONE_ALPHA | GRAY | EVEN);
                }
                if (keep & GRAY) != 0 {
                    let b0 = px[0].to_bits();
                    if b0 != px[1].to_bits() || b0 != px[2].to_bits() {
                        keep &= !GRAY;
                    }
                }
                if (keep & EVEN) != 0
                    && (px[0].to_bits() != f_bits[0] || px[1].to_bits() != f_bits[1] || px[2].to_bits() != f_bits[2])
                {
                    keep &= !EVEN;
                }
                if (keep & IN_UNIT) != 0 && !px.iter().all(|v| (0.0..=1.0).contains(v)) {
                    keep &= !IN_UNIT;
                }
                if keep == 0 {
                    break;
                }
            }
            flags.fetch_and(keep, Ordering::Relaxed);
        });
        let keep = flags.into_inner();
        let texels = if (keep & (ONE_ALPHA | EVEN)) == (ONE_ALPHA | EVEN) {
            Texels::Even(first)
        } else if (keep & IN_UNIT) == 0 {
            return Self { width: map.width, height: map.height, texels: Arc::new(Texels::Wide(map.data)), own: false };
        } else if (keep & (ONE_ALPHA | GRAY)) == (ONE_ALPHA | GRAY) {
            Texels::Gray(narrow(&map), first[3])
        } else if (keep & ONE_ALPHA) != 0 {
            Texels::Color(narrow(&map), first[3])
        } else {
            Texels::Full(narrow(&map))
        };
        Self { width: map.width, height: map.height, texels: Arc::new(texels), own: false }
    }
}

impl BakedMap {
    pub(crate) fn from_texels(width: u32, height: u32, texels: Texels) -> Self {
        Self { width, height, texels: Arc::new(texels), own: false }
    }

    pub(crate) fn texels(&self) -> &Texels {
        &self.texels
    }

    /// Whether it is the same everywhere.
    pub(crate) fn is_even(&self) -> bool {
        matches!(&*self.texels, Texels::Even(_))
    }

    #[inline]
    pub fn texel(&self, i: usize) -> [f32; 4] {
        match &*self.texels {
            Texels::Even(color) => *color,
            Texels::Gray(data, alpha) => widen(data[i], *alpha),
            Texels::Color(data, alpha) => widen(data[i], *alpha),
            Texels::Full(data) => data[i].map(number),
            Texels::Wide(data) => data[i],
        }
    }

    /// Channel `k` of the texels from `first` on.
    pub(crate) fn lane(&self, k: usize, first: usize, out: &mut [f32]) {
        fn read<T>(data: &[T], first: usize, out: &mut [f32], value: impl Fn(&T) -> f32) {
            out.iter_mut().zip(&data[first..]).for_each(|(out, px)| *out = value(px));
        }
        match &*self.texels {
            Texels::Even(color) => out.fill(color[k]),
            Texels::Gray(_, alpha) | Texels::Color(_, alpha) if k == 3 => out.fill(*alpha),
            Texels::Gray(data, _) => read(data, first, out, |px| number(px[0])),
            Texels::Color(data, _) => read(data, first, out, |px| number(px[k])),
            Texels::Full(data) => read(data, first, out, |px| number(px[k])),
            Texels::Wide(data) => read(data, first, out, |px| px[k]),
        }
    }

    /// RGB channels of the texels from `first` on in a single linear pass.
    pub(crate) fn lanes3(&self, first: usize, r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
        let len = r.len();
        let (r, g, b) = (&mut r[..len], &mut g[..len], &mut b[..len]);
        match &*self.texels {
            Texels::Even(color) => {
                r.fill(color[0]);
                g.fill(color[1]);
                b.fill(color[2]);
            }
            Texels::Gray(data, _) => {
                let slice = &data[first..first + len];
                for i in 0..len {
                    let v = number(slice[i][0]);
                    r[i] = v;
                    g[i] = v;
                    b[i] = v;
                }
            }
            Texels::Color(data, _) => {
                let slice = &data[first..first + len];
                for i in 0..len {
                    let px = slice[i];
                    r[i] = number(px[0]);
                    g[i] = number(px[1]);
                    b[i] = number(px[2]);
                }
            }
            Texels::Full(data) => {
                let slice = &data[first..first + len];
                for i in 0..len {
                    let px = slice[i];
                    r[i] = number(px[0]);
                    g[i] = number(px[1]);
                    b[i] = number(px[2]);
                }
            }
            Texels::Wide(data) => {
                let slice = &data[first..first + len];
                for i in 0..len {
                    let px = slice[i];
                    r[i] = px[0];
                    g[i] = px[1];
                    b[i] = px[2];
                }
            }
        }
    }

    /// Gathers texels at `indices` into a `width` × `height` map, preserving compact storage without a float round-trip.
    pub(crate) fn gather(&self, indices: &[usize], width: u32, height: u32) -> Self {
        fn gather_slice<T: Copy + Sync + Send>(src: &[T], indices: &[usize]) -> Vec<T> {
            let count = indices.len();
            let mut out: Vec<T> = Vec::with_capacity(count);
            // SAFETY: `T: Copy` and every index `0..count` is written below before read.
            unsafe { out.set_len(count) };
            let out_ptr = out.as_mut_ptr() as usize;
            parallel_for(count, 4096, |from, to| {
                let dst = out_ptr as *mut T;
                for i in from..to {
                    // SAFETY: disjoint `[from..to)` ranges and `out` outlives the loop.
                    unsafe { *dst.add(i) = src[indices[i]] };
                }
            });
            out
        }
        let texels = match &*self.texels {
            Texels::Even(color) => Texels::Even(*color),
            Texels::Gray(src, alpha) => Texels::Gray(gather_slice(src, indices), *alpha),
            Texels::Color(src, alpha) => Texels::Color(gather_slice(src, indices), *alpha),
            Texels::Full(src) => Texels::Full(gather_slice(src, indices)),
            Texels::Wide(src) => Texels::Wide(gather_slice(src, indices)),
        };
        Self::from_texels(width, height, texels)
    }

    pub(crate) fn crop(&self, [x0, y0, x1, y1]: Rect) -> Tex2D {
        let (w, h) = (x1 - x0, y1 - y0);
        let (cw, ch) = (w as usize, h as usize);
        let total = cw * ch;
        let mut data: Vec<[f32; 4]> = Vec::with_capacity(total);
        let dst_ptr = data.as_mut_ptr() as usize;
        let src_w = self.width as usize;
        let x0 = x0 as usize;
        let y0 = y0 as usize;
        let grain = (16_384 / cw.max(1)).max(1);
        parallel_for(ch, grain, |from, to| {
            let base = dst_ptr as *mut [f32; 4];
            match &*self.texels {
                Texels::Even(color) => {
                    let c = *color;
                    for dy in from..to {
                        // SAFETY: each worker owns disjoint rows in `data`'s capacity `total`.
                        let row_dst = unsafe { base.add(dy * cw) };
                        for dx in 0..cw {
                            unsafe { row_dst.add(dx).write(c) };
                        }
                    }
                }
                Texels::Gray(src, alpha) => {
                    let a = *alpha;
                    for dy in from..to {
                        let start = (y0 + dy) * src_w + x0;
                        let row_src = &src[start..start + cw];
                        let row_dst = unsafe { base.add(dy * cw) };
                        for (dx, px) in row_src.iter().enumerate() {
                            let v = number(px[0]);
                            unsafe { row_dst.add(dx).write([v, v, v, a]) };
                        }
                    }
                }
                Texels::Color(src, alpha) => {
                    let a = *alpha;
                    for dy in from..to {
                        let start = (y0 + dy) * src_w + x0;
                        let row_src = &src[start..start + cw];
                        let row_dst = unsafe { base.add(dy * cw) };
                        for (dx, px) in row_src.iter().enumerate() {
                            unsafe { row_dst.add(dx).write([number(px[0]), number(px[1]), number(px[2]), a]) };
                        }
                    }
                }
                Texels::Full(src) => {
                    for dy in from..to {
                        let start = (y0 + dy) * src_w + x0;
                        let row_src = &src[start..start + cw];
                        let row_dst = unsafe { base.add(dy * cw) };
                        for (dx, px) in row_src.iter().enumerate() {
                            unsafe { row_dst.add(dx).write(px.map(number)) };
                        }
                    }
                }
                Texels::Wide(src) => {
                    for dy in from..to {
                        let start = (y0 + dy) * src_w + x0;
                        let row_src = &src[start..start + cw];
                        let row_dst = unsafe { base.add(dy * cw) };
                        // SAFETY: disjoint row slices within `data`'s capacity `total`.
                        unsafe { std::ptr::copy_nonoverlapping(row_src.as_ptr(), row_dst, cw) };
                    }
                }
            }
        });
        // SAFETY: `parallel_for` wrote every row in `0..ch` (all `total` elements).
        unsafe { data.set_len(total) };
        Tex2D { width: w, height: h, data }
    }

    pub fn to_tex2d(&self) -> Tex2D {
        self.crop([0, 0, self.width, self.height])
    }

    /// The texels that copies of this map share.
    pub(crate) fn shared(&self) -> usize {
        Arc::as_ptr(&self.texels) as usize
    }

    /// Bytes of texels in memory.
    pub fn bytes(&self) -> usize {
        let texel = match &*self.texels {
            Texels::Even(_) => 0,
            Texels::Gray(..) => 2,
            Texels::Color(..) => 6,
            Texels::Full(_) => 8,
            Texels::Wide(_) => 16,
        };
        texel * self.width as usize * self.height as usize
    }
}

#[inline]
fn widen<const N: usize>(px: [u16; N], alpha: f32) -> [f32; 4] {
    std::array::from_fn(|k| if k == 3 { alpha } else { number(px[k.min(N - 1)]) })
}

fn narrow<const N: usize>(map: &Tex2D) -> Vec<[u16; N]> {
    let n = map.data.len();
    let mut out: Vec<[u16; N]> = Vec::with_capacity(n);
    let texels = out.as_mut_ptr() as usize;
    parallel_for(n, 1 << 15, |from, to| {
        let dst = texels as *mut [u16; N];
        for (i, px) in map.data[from..to].iter().enumerate() {
            // SAFETY: every texel belongs to the one call whose range holds it, and `out` has capacity `n`.
            unsafe { dst.add(from + i).write(std::array::from_fn(|k| (px[k] * ONE + 0.5) as u16)) };
        }
    });
    // SAFETY: `parallel_for` wrote every element in `0..n`.
    unsafe { out.set_len(n) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_keeps_its_texels_and_takes_only_the_channels_it_needs() {
        let of = |texel: fn(f32) -> [f32; 4]| {
            let mut map = Tex2D::new(7, 5, [0.0; 4]);
            map.data.iter_mut().enumerate().for_each(|(i, px)| *px = texel(i as f32 / 35.0));
            map
        };
        for (map, bytes) in [
            (of(|_| [0.5, 0.5, 1.0, 1.0]), 0),
            (of(|v| [v, v, v, 0.3]), 2),
            (of(|v| [v, 0.5, 1.0 - v, 1.0]), 6),
            (of(|v| [0.2, 0.2, 0.2, v]), 8),
            (of(|v| [v, 0.0, 2.0, 1.0]), 16),
        ] {
            let baked = BakedMap::from(map.clone());
            assert_eq!(baked.bytes(), bytes * 35);
            let texels = baked.to_tex2d();
            for (px, original) in texels.data.iter().zip(&map.data) {
                assert!(px.iter().zip(original).all(|(a, b)| (a - b).abs() <= 0.51 / ONE && (*b != 0.5 || a == b)), "{px:?} {original:?}");
            }
            assert_eq!(BakedMap::from(texels.clone()).to_tex2d().data, texels.data);
            assert!((0..35).all(|i| baked.texel(i) == texels.data[i]));
            for k in 0..4 {
                let mut lane = [0.0; 9];
                baked.lane(k, 20, &mut lane);
                assert!(lane.iter().zip(&texels.data[20..]).all(|(value, px)| *value == px[k]));
            }
            assert_eq!(baked.crop([2, 1, 6, 3]).data, crate::rect_tex::crop(&texels, [2, 1, 6, 3]).data);
        }
    }
}
