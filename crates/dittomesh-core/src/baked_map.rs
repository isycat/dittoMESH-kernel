//! Baked mesh maps, stored with only the channels that differ from texel to texel.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::material_graph::{Tex2D, Texture};
use crate::pool::parallel_for;
use crate::rect_tex::Rect;

/// A map baked from a mesh, read as colors.
#[derive(Debug, Clone)]
pub struct BakedMap {
    pub width: u32,
    pub height: u32,
    texels: Texels,
}

#[derive(Debug, Clone)]
enum Texels {
    Even([f32; 4]),
    /// The same number for red, green and blue, and one alpha for the whole map.
    Gray(Vec<[f32; 1]>, f32),
    Color(Vec<[f32; 3]>, f32),
    Full(Vec<[f32; 4]>),
}

impl From<Tex2D> for BakedMap {
    fn from(map: Tex2D) -> Self {
        let first = map.data.first().copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let one_alpha = all(&map.data, |px| same(px[3], first[3]));
        let gray = one_alpha && all(&map.data, |px| same(px[0], px[1]) && same(px[0], px[2]));
        let texels = if one_alpha && all(&map.data, |px| (0..3).all(|k| same(px[k], first[k]))) {
            Texels::Even(first)
        } else if gray {
            Texels::Gray(narrow(&map), first[3])
        } else if one_alpha {
            Texels::Color(narrow(&map), first[3])
        } else {
            return Self { width: map.width, height: map.height, texels: Texels::Full(map.data) };
        };
        Self { width: map.width, height: map.height, texels }
    }
}

impl BakedMap {
    #[inline]
    pub fn texel(&self, i: usize) -> [f32; 4] {
        match &self.texels {
            Texels::Even(color) => *color,
            Texels::Gray(data, alpha) => widen(data[i], *alpha),
            Texels::Color(data, alpha) => widen(data[i], *alpha),
            Texels::Full(data) => data[i],
        }
    }

    pub(crate) fn crop(&self, [x0, y0, x1, y1]: Rect) -> Tex2D {
        let mut out = Tex2D::empty(x1 - x0, y1 - y0);
        out.data.reserve_exact((x1 - x0) as usize * (y1 - y0) as usize);
        for y in y0..y1 {
            let row = (y * self.width + x0) as usize..(y * self.width + x1) as usize;
            match &self.texels {
                Texels::Even(color) => out.data.extend(row.map(|_| *color)),
                Texels::Gray(data, alpha) => out.data.extend(data[row].iter().map(|px| widen(*px, *alpha))),
                Texels::Color(data, alpha) => out.data.extend(data[row].iter().map(|px| widen(*px, *alpha))),
                Texels::Full(data) => out.data.extend_from_slice(&data[row]),
            }
        }
        out
    }

    pub fn to_tex2d(&self) -> Tex2D {
        self.crop([0, 0, self.width, self.height])
    }

    /// Bytes of texels in memory.
    pub fn bytes(&self) -> usize {
        let texel = match &self.texels {
            Texels::Even(_) => 0,
            Texels::Gray(..) => 4,
            Texels::Color(..) => 12,
            Texels::Full(_) => 16,
        };
        texel * self.width as usize * self.height as usize
    }
}

#[inline]
fn widen<const N: usize>(px: [f32; N], alpha: f32) -> [f32; 4] {
    std::array::from_fn(|k| if k == 3 { alpha } else { px[k.min(N - 1)] })
}

fn all(data: &[[f32; 4]], test: impl Fn(&[f32; 4]) -> bool + Sync) -> bool {
    let holds = AtomicBool::new(true);
    parallel_for(data.len(), 1 << 15, |from, to| {
        if holds.load(Ordering::Relaxed) && !data[from..to].iter().all(&test) {
            holds.store(false, Ordering::Relaxed);
        }
    });
    holds.into_inner()
}

fn narrow<const N: usize>(map: &Tex2D) -> Vec<[f32; N]> {
    let mut out = Texture::<N>::new(map.width, map.height, [0.0; N]).data;
    let texels = out.as_mut_ptr() as usize;
    parallel_for(map.data.len(), 1 << 15, |from, to| {
        for (i, px) in map.data[from..to].iter().enumerate() {
            // SAFETY: every texel belongs to the one call whose range holds it, and `out` outlives the loop.
            unsafe { *(texels as *mut [f32; N]).add(from + i) = std::array::from_fn(|k| px[k]) };
        }
    });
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
            (of(|v| [v, v, v, 0.3]), 4),
            (of(|v| [v, 0.0, 1.0 - v, 1.0]), 12),
            (of(|v| [0.2, 0.2, 0.2, v]), 16),
        ] {
            let baked = BakedMap::from(map.clone());
            assert_eq!(baked.bytes(), bytes * 35);
            assert_eq!(baked.to_tex2d().data, map.data);
            assert!((0..35).all(|i| baked.texel(i) == map.data[i]));
            assert_eq!(baked.crop([2, 1, 6, 3]).data, crate::rect_tex::crop(&map, [2, 1, 6, 3]).data);
        }
    }
}
