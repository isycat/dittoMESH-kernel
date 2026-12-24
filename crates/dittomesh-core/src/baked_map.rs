//! Baked mesh maps, stored in 16 bits a number and with only the channels that differ from texel to texel.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

#[inline]
fn number(stored: u16) -> f32 {
    f32::from(stored) / ONE
}

impl From<Tex2D> for BakedMap {
    fn from(map: Tex2D) -> Self {
        let first = map.data.first().copied().unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let one_alpha = all(&map.data, |px| same(px[3], first[3]));
        let gray = one_alpha && all(&map.data, |px| same(px[0], px[1]) && same(px[0], px[2]));
        let texels = if one_alpha && all(&map.data, |px| (0..3).all(|k| same(px[k], first[k]))) {
            Texels::Even(first)
        } else if !all(&map.data, |px| px.iter().all(|v| (0.0..=1.0).contains(v))) {
            return Self { width: map.width, height: map.height, texels: Arc::new(Texels::Wide(map.data)), own: false };
        } else if gray {
            Texels::Gray(narrow(&map), first[3])
        } else if one_alpha {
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

    pub(crate) fn crop(&self, [x0, y0, x1, y1]: Rect) -> Tex2D {
        let mut out = Tex2D::empty(x1 - x0, y1 - y0);
        out.data.reserve_exact((x1 - x0) as usize * (y1 - y0) as usize);
        for y in y0..y1 {
            let row = (y * self.width + x0) as usize..(y * self.width + x1) as usize;
            match &*self.texels {
                Texels::Even(color) => out.data.extend(row.map(|_| *color)),
                Texels::Gray(data, alpha) => out.data.extend(data[row].iter().map(|px| widen(*px, *alpha))),
                Texels::Color(data, alpha) => out.data.extend(data[row].iter().map(|px| widen(*px, *alpha))),
                Texels::Full(data) => out.data.extend(data[row].iter().map(|px| px.map(number))),
                Texels::Wide(data) => out.data.extend_from_slice(&data[row]),
            }
        }
        out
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

fn all(data: &[[f32; 4]], test: impl Fn(&[f32; 4]) -> bool + Sync) -> bool {
    let holds = AtomicBool::new(true);
    parallel_for(data.len(), 1 << 15, |from, to| {
        if holds.load(Ordering::Relaxed) && !data[from..to].iter().all(&test) {
            holds.store(false, Ordering::Relaxed);
        }
    });
    holds.into_inner()
}

fn narrow<const N: usize>(map: &Tex2D) -> Vec<[u16; N]> {
    let mut out = vec![[0; N]; map.data.len()];
    let texels = out.as_mut_ptr() as usize;
    parallel_for(map.data.len(), 1 << 15, |from, to| {
        for (i, px) in map.data[from..to].iter().enumerate() {
            // SAFETY: every texel belongs to the one call whose range holds it, and `out` outlives the loop.
            unsafe { *(texels as *mut [u16; N]).add(from + i) = std::array::from_fn(|k| (px[k] * ONE + 0.5) as u16) };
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
