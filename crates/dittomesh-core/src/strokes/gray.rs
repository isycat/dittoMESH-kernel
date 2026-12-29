//! A picture with one number for each pixel, read between its pixels.

use super::texel::{READINGS, Texel};
use crate::pool::parallel_for;

/// Much faster than the one of the standard library where the processor has no instruction for it.
#[inline(always)]
fn floor(value: f32) -> i32 {
    let whole = value as i32;
    whole - i32::from(whole as f32 > value)
}

/// This many empty pixels lie around a [`Gray`], so that a place beside it reads nothing without a check of its own.
const BORDER: usize = 2;

pub struct Gray {
    pub width: usize,
    pub height: usize,
    /// For each pixel, with the border, itself and the next ones: to the right, below, and below to the right. So what lies
    /// between them takes one look into the memory.
    values: Vec<[f32; 4]>,
    painted: Painted,
}

/// Where a picture has anything but zeros, in squares of pixels. Most of a tip is often empty.
struct Painted {
    /// How many pixels a square is wide, as a power of 2.
    shift: u32,
    across: usize,
    down: usize,
    /// Whether there is anything in a square or within [`AROUND`] of it.
    squares: Vec<bool>,
    /// The pixels furthest from the middle, to the sides and up or down, in half widths and heights.
    furthest: [f32; 2],
}

/// So many pixels around a place decide whether nothing can be read there.
const AROUND: usize = 8;

impl Painted {
    fn of_raw(width: usize, height: usize, raw_stride: usize, raw: &[f32]) -> Self {
        let shift = (width.max(height) / 64).max(4).ilog2();
        let [across, down] = [width, height].map(|side| (side >> shift) + 1);
        let mut squares = vec![false; across * down];
        let mut furthest = [0.0f32; 2];
        let inv_w = 1.0 / width as f32;
        let inv_h = 1.0 / height as f32;
        let mut row_hit = vec![false; across];
        for y in 0..height {
            let row = &raw[(y + 1) * raw_stride + 1..(y + 1) * raw_stride + 1 + width];
            let mut min_x = usize::MAX;
            let mut max_x = 0usize;
            let mut prev_r: Option<usize> = None;
            row_hit.fill(false);
            for (x, &v) in row.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                if min_x == usize::MAX {
                    min_x = x;
                }
                max_x = x;
                let left = x.saturating_sub(AROUND) >> shift;
                let right = ((x + AROUND) >> shift).min(across - 1);
                let start = match prev_r {
                    Some(pr) => left.max(pr + 1),
                    None => left,
                };
                if start <= right {
                    row_hit[start..=right].fill(true);
                }
                prev_r = Some(right);
            }
            if min_x != usize::MAX {
                let fy = ((2 * y + 1) as f32 * inv_h - 1.0).abs() + inv_h;
                furthest[1] = furthest[1].max(fy);
                let fx_min = ((2 * min_x + 1) as f32 * inv_w - 1.0).abs() + inv_w;
                let fx_max = ((2 * max_x + 1) as f32 * inv_w - 1.0).abs() + inv_w;
                furthest[0] = furthest[0].max(fx_min).max(fx_max);
                let row_start = y.saturating_sub(AROUND) >> shift;
                let row_end = ((y + AROUND) >> shift).min(down - 1);
                for sq_row in row_start..=row_end {
                    let dst = &mut squares[sq_row * across..(sq_row + 1) * across];
                    for (d, &h) in dst.iter_mut().zip(row_hit.iter()) {
                        *d |= h;
                    }
                }
            }
        }
        Self { shift, across, down, squares, furthest }
    }
}

impl Gray {
    pub fn of(width: usize, height: usize, value: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let across = width + 2 * BORDER;
        let rows = height + 2 * BORDER;
        let rw = width + 2;
        let rh = height + 2;
        let mut raw = vec![0.0f32; rw * rh];
        if width * height >= 4096 {
            let raw_ptr = raw.as_mut_ptr() as usize;
            parallel_for(height, 16, |y_start, y_end| {
                // SAFETY: each chunk owns disjoint rows `(y + 1) * rw .. (y + 2) * rw` of `raw`.
                let base = raw_ptr as *mut f32;
                for y in y_start..y_end {
                    let row = unsafe { std::slice::from_raw_parts_mut(base.add((y + 1) * rw + 1), width) };
                    for (x, dst) in row.iter_mut().enumerate() {
                        *dst = value(x, y);
                    }
                }
            });
        } else {
            for y in 0..height {
                let row = &mut raw[(y + 1) * rw + 1..(y + 1) * rw + 1 + width];
                for (x, dst) in row.iter_mut().enumerate() {
                    *dst = value(x, y);
                }
            }
        }

        let total = across * rows;
        let mut values: Vec<[f32; 4]> = Vec::with_capacity(total);
        // SAFETY: every row `0..rows` of `values` is completely initialized below before read.
        unsafe { values.set_len(total) };
        let pack_row = |r: usize, dst: &mut [[f32; 4]]| {
            if r < BORDER - 1 || r >= height + BORDER {
                dst.fill([0.0; 4]);
                return;
            }
            let ry0 = (r - (BORDER - 1)) * rw;
            let r0 = &raw[ry0..ry0 + rw];
            let r1 = &raw[ry0 + rw..ry0 + 2 * rw];
            dst[0] = [0.0; 4];
            for c in 1..=(width + 1) {
                let rx = c - 1;
                dst[c] = [r0[rx], r0[rx + 1], r1[rx], r1[rx + 1]];
            }
            dst[width + 2..across].fill([0.0; 4]);
        };
        if width * height >= 4096 {
            let val_ptr = values.as_mut_ptr() as usize;
            parallel_for(rows, 16, |r_start, r_end| {
                // SAFETY: each chunk owns disjoint rows `r * across .. (r + 1) * across` of `values`.
                let base = val_ptr as *mut [f32; 4];
                for r in r_start..r_end {
                    let dst = unsafe { std::slice::from_raw_parts_mut(base.add(r * across), across) };
                    pack_row(r, dst);
                }
            });
        } else {
            for r in 0..rows {
                pack_row(r, &mut values[r * across..(r + 1) * across]);
            }
        }

        let painted = Painted::of_raw(width, height, rw, &raw);
        Self { width, height, values, painted }
    }

    pub fn half(&self) -> Option<Self> {
        if self.width < 2 || self.height < 2 {
            return None;
        }
        let self_across = self.width + 2 * BORDER;
        let values = &self.values;
        Some(Self::of(self.width / 2, self.height / 2, |x, y| {
            let [a, b, c, d] = values[(y * 2 + BORDER) * self_across + (x * 2 + BORDER)];
            (a + b + c + d) * 0.25
        }))
    }

    pub fn pixel(&self, x: usize, y: usize) -> f32 {
        self.values[(y + BORDER) * (self.width + 2 * BORDER) + x + BORDER][0]
    }

    /// Whether all pixels are zero that lie less than [`Self::AROUND`] pixels from a place.
    #[inline(always)]
    pub fn is_empty_around(&self, u: f32, v: f32) -> bool {
        let painted = &self.painted;
        // Beside the picture it is as empty as at its edge, or more.
        let square = |part: f32, side: usize, last: usize| (((part * side as f32) as i32).max(0) as usize >> painted.shift).min(last);
        !painted.squares[square(v, self.height, painted.down - 1) * painted.across + square(u, self.width, painted.across - 1)]
    }

    pub const AROUND: f32 = (AROUND - 2) as f32;

    /// How far from the middle its pixels lie that aren't zero, to the sides and up or down, in half widths and heights.
    pub fn furthest(&self) -> [f32; 2] {
        self.painted.furthest
    }

    /// Between the pixels at one place, with nothing outside of the picture.
    #[inline(always)]
    pub fn at(&self, u: f32, v: f32) -> f32 {
        let (u, v) = (Between::of(u, self.width), Between::of(v, self.height));
        let [a, b, c, d] = self.values[v.first * (self.width + 2 * BORDER) + u.first];
        (a * u.before + b * u.after) * v.before + (c * u.before + d * u.after) * v.after
    }

    /// The same at all places that a texel reads, each as much as it counts.
    #[inline(always)]
    pub fn total(&self, u: &[f32; READINGS], v: &[f32; READINGS]) -> f32 {
        // SAFETY: the processor has AVX2.
        #[cfg(target_feature = "avx2")]
        return unsafe { eight::total(self, u, v) };
        #[cfg(not(target_feature = "avx2"))]
        self.sum(u, v)
    }

    #[cfg(any(test, not(target_feature = "avx2")))]
    fn sum(&self, u: &[f32; READINGS], v: &[f32; READINGS]) -> f32 {
        let mut sums = [[0.0; 4]; 2];
        for k in 0..READINGS {
            let (u, v) = (Between::of(u[k], self.width), Between::of(v[k], self.height));
            let four = &self.values[v.first * (self.width + 2 * BORDER) + u.first];
            let (above, below) = (v.before * Texel::SHARES[k], v.after * Texel::SHARES[k]);
            let shares = [u.before * above, u.after * above, u.before * below, u.after * below];
            for j in 0..4 {
                sums[k / 4][j] += four[j] * shares[j];
            }
        }
        let [one, other] = sums;
        ((one[0] + other[0]) + (one[2] + other[2])) + ((one[1] + other[1]) + (one[3] + other[3]))
    }
}

/// A place between two pixels of a row or a column, and how much of each it shows.
struct Between {
    /// Counted from the start of the border, and never more than the pixels and two.
    first: usize,
    before: f32,
    after: f32,
}

impl Between {
    #[inline(always)]
    fn of(part: f32, size: usize) -> Self {
        let place = part * size as f32 - 0.5;
        let first = floor(place);
        // What lies further out reads the border, too.
        let kept = first.clamp(-(BORDER as i32), size as i32) + BORDER as i32;
        Self { first: kept as usize, before: first as f32 + 1.0 - place, after: place - first as f32 }
    }
}

/// The same as the rest of [`Gray::total`], to the last bit, with all places in each step.
#[cfg(target_feature = "avx2")]
mod eight {
    use super::{BORDER, Gray, READINGS, Texel};
    use std::arch::x86_64::*;

    /// Which pixels of a row or column come before the places, how much of them they show, and how much of the next ones.
    ///
    /// # Safety
    /// The processor has AVX2.
    #[inline(always)]
    unsafe fn between(parts: &[f32; READINGS], size: usize) -> (__m256i, __m256, __m256) {
        unsafe {
            let size = _mm256_set1_ps(size as f32);
            let place = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(parts.as_ptr()), size), _mm256_set1_ps(0.5));
            let first = _mm256_floor_ps(place);
            let border = _mm256_set1_ps(BORDER as f32);
            // What isn't a number reads the border.
            let kept = _mm256_min_ps(_mm256_max_ps(first, _mm256_sub_ps(_mm256_setzero_ps(), border)), size);
            let before = _mm256_sub_ps(_mm256_add_ps(first, _mm256_set1_ps(1.0)), place);
            (_mm256_cvttps_epi32(_mm256_add_ps(kept, border)), before, _mm256_sub_ps(place, first))
        }
    }

    /// # Safety
    /// The processor has AVX2.
    #[inline(always)]
    pub unsafe fn total(gray: &Gray, u: &[f32; READINGS], v: &[f32; READINGS]) -> f32 {
        unsafe {
            let (column, before, after) = between(u, gray.width);
            let (row, above, below) = between(v, gray.height);
            let across = _mm256_set1_epi32((gray.width + 2 * BORDER) as i32);
            let mut places = [0u32; READINGS];
            _mm256_storeu_si256(places.as_mut_ptr().cast(), _mm256_add_epi32(_mm256_mullo_epi32(row, across), column));
            let shares = _mm256_loadu_ps(Texel::SHARES.as_ptr());
            let (above, below) = (_mm256_mul_ps(above, shares), _mm256_mul_ps(below, shares));
            let (a, b) = (_mm256_mul_ps(before, above), _mm256_mul_ps(after, above));
            let (c, d) = (_mm256_mul_ps(before, below), _mm256_mul_ps(after, below));
            // From one number of each place to the four numbers of a place, with the one that is four later in the upper half.
            let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
            let (ab_after, cd_after) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
            // SAFETY: no place is after the next to last one of a row or column with its border.
            let pixels = |k: usize| {
                let four = |k: usize| gray.values.as_ptr().add(places[k] as usize).cast::<f32>();
                _mm256_loadu2_m128(four(k + 4), four(k))
            };
            let sum = _mm256_mul_ps(pixels(0), _mm256_shuffle_ps::<0x44>(ab, cd));
            let sum = _mm256_add_ps(sum, _mm256_mul_ps(pixels(1), _mm256_shuffle_ps::<0xee>(ab, cd)));
            let sum = _mm256_add_ps(sum, _mm256_mul_ps(pixels(2), _mm256_shuffle_ps::<0x44>(ab_after, cd_after)));
            let sum = _mm256_add_ps(sum, _mm256_mul_ps(pixels(3), _mm256_shuffle_ps::<0xee>(ab_after, cd_after)));
            let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
            let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps::<1>(sum, sum)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_places_at_once_are_the_same_as_one_by_one() {
        let gray = Gray::of(7, 5, |x, y| ((x * 37 + y * 11) % 10) as f32 / 9.0);
        for step in -40..80 {
            let (u, v) = ([0, 1, 2, 3, 4, 5, 6, 7].map(|k| step as f32 * 0.031 + k as f32 * 0.07), [3, 1, 2, 0, 5, 4, 7, 6].map(|k| 1.2 - step as f32 * 0.023 - k as f32 * 0.05));
            let one_by_one: f32 = (0..READINGS).map(|k| gray.at(u[k], v[k]) * Texel::SHARES[k]).sum();
            assert_eq!(gray.total(&u, &v).to_bits(), gray.sum(&u, &v).to_bits());
            assert!((gray.total(&u, &v) - one_by_one).abs() < 1e-6);
        }
        assert_eq!(gray.total(&[f32::NAN; READINGS], &[1e30; READINGS]).max(0.0), 0.0);
    }
}
