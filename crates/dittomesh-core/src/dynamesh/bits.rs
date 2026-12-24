//! A box of the lattice as one bit per node or cell, in rows of words along X, so that signs,
//! crossings and neighbourhoods are worked out 64 at a time.

use super::rays::{SendPtr, par_fill};
use crate::pool::parallel_for;

/// Where a box lies on the lattice: its lowest index on each axis, the words of a row and the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub lo: [i32; 3],
    pub words: usize,
    pub ny: usize,
    pub nz: usize,
}

impl Frame {
    /// The box from `lo` to `hi`, both included, or `None` when it has more than `max_words` words.
    pub fn around(lo: [i32; 3], hi: [i32; 3], max_words: usize) -> Option<Self> {
        let n = [0, 1, 2].map(|a| (hi[a] as i64 - lo[a] as i64 + 1).max(1) as usize);
        let f = Self { lo, words: n[0].div_ceil(64), ny: n[1], nz: n[2] };
        (f.words.checked_mul(f.ny)?.checked_mul(f.nz)? <= max_words).then_some(f)
    }
    pub fn rows(&self) -> usize {
        self.ny * self.nz
    }
    /// Sets the nodes inside a row of transitions in the words of a row. Says whether all of them
    /// lie in the box.
    pub fn fill(&self, transitions: &[i32], row: &mut [u64]) -> bool {
        for pair in transitions.chunks_exact(2) {
            let (Some(from), Some(to)) = (self.bit(pair[0] + 1), self.bit(pair[1])) else { return false };
            for w in from / 64..=to / 64 {
                let low = if w == from / 64 { u64::MAX << (from % 64) } else { u64::MAX };
                let high = if w == to / 64 { u64::MAX >> (63 - to % 64) } else { u64::MAX };
                row[w] |= low & high;
            }
        }
        true
    }
    #[inline(always)]
    pub fn row(&self, j: i32, k: i32) -> Option<usize> {
        let (r, s) = (j.wrapping_sub(self.lo[1]) as u32 as usize, k.wrapping_sub(self.lo[2]) as u32 as usize);
        (r < self.ny && s < self.nz).then_some(s * self.ny + r)
    }
    #[inline(always)]
    pub fn bit(&self, i: i32) -> Option<usize> {
        let b = i.wrapping_sub(self.lo[0]) as u32 as usize;
        (b < self.words * 64).then_some(b)
    }
}

#[derive(Clone)]
pub struct Bits {
    pub f: Frame,
    pub w: Vec<u64>,
    /// Rows that may have a bit set.
    pub live: Vec<bool>,
}

/// `row` moved one bit down: bit `i` of the result is bit `i + 1` of the row.
#[inline(always)]
pub fn above(row: &[u64], w: usize) -> u64 {
    (row[w] >> 1) | (row.get(w + 1).copied().unwrap_or(0) << 63)
}

/// `row` moved one bit up: bit `i` of the result is bit `i - 1` of the row.
#[inline(always)]
pub fn below(row: &[u64], w: usize) -> u64 {
    (row[w] << 1) | if w > 0 { row[w - 1] >> 63 } else { 0 }
}

impl Bits {
    pub fn new(f: Frame) -> Self {
        Self { f, w: vec![0; f.words * f.rows()], live: vec![false; f.rows()] }
    }
    #[inline(always)]
    pub fn row(&self, r: usize) -> &[u64] {
        &self.w[r * self.f.words..(r + 1) * self.f.words]
    }
    /// Sets a bit. Says whether it lies in the box.
    #[inline(always)]
    pub fn set(&mut self, i: i32, j: i32, k: i32) -> bool {
        let (Some(r), Some(b)) = (self.f.row(j, k), self.f.bit(i)) else { return false };
        self.w[r * self.f.words + b / 64] |= 1 << (b % 64);
        self.live[r] = true;
        true
    }
    #[inline(always)]
    pub fn get(&self, i: i32, j: i32, k: i32) -> bool {
        let (Some(r), Some(b)) = (self.f.row(j, k), self.f.bit(i)) else { return false };
        self.w[r * self.f.words + b / 64] >> (b % 64) & 1 == 1
    }
    /// The transitions along a row: edge `e` where the states of nodes `e` and `e + 1` differ.
    pub fn transitions(&self, r: usize, out: &mut Vec<i32>) {
        let row = self.row(r);
        for w in 0..row.len() {
            for_bits(row[w] ^ below(row, w), |b| out.push(self.f.lo[0] + (w * 64 + b) as i32 - 1));
        }
    }
    /// Works out every row from others: `make(row, words)` fills the words and says whether any is set.
    pub fn from_rows(f: Frame, make: impl Fn(usize, &mut [u64]) -> bool + Sync) -> Self {
        let mut out = Self::new(f);
        let (pw, pl) = (SendPtr(out.w.as_mut_ptr()), SendPtr(out.live.as_mut_ptr()));
        parallel_for(f.nz, 1, |a, b| {
            let (pw, pl) = (pw, pl);
            for r in a * f.ny..b * f.ny {
                // SAFETY: each slab, and so each row, is handed out once.
                unsafe {
                    let words = std::slice::from_raw_parts_mut(pw.0.add(r * f.words), f.words);
                    *pl.0.add(r) = make(r, words);
                }
            }
        });
        out
    }
    /// The bits within `reach` of a set bit on every axis.
    pub fn grown(&self, reach: usize) -> Self {
        let f = self.f;
        let along_x = Self::from_rows(f, |r, out| {
            if !self.live[r] {
                return false;
            }
            out.copy_from_slice(self.row(r));
            for _ in 0..reach {
                let mut before = 0u64;
                for w in 0..out.len() {
                    let here = out[w];
                    let next = out.get(w + 1).copied().unwrap_or(0);
                    out[w] = here | here << 1 | before >> 63 | here >> 1 | next << 63;
                    before = here;
                }
            }
            true
        });
        let spread = |from: &Self, stride: usize, at: &(dyn Fn(usize) -> (usize, usize) + Sync)| {
            Self::from_rows(f, |r, out| {
                // `place` is the position of the row along the axis of the spread, of `len`.
                let (place, len) = at(r);
                let (a, b) = (place.saturating_sub(reach), (place + reach).min(len - 1));
                let mut any = false;
                for p in a..=b {
                    let other = r - place * stride + p * stride;
                    if from.live[other] {
                        any = true;
                        for (o, x) in out.iter_mut().zip(from.row(other)) {
                            *o |= x;
                        }
                    }
                }
                any
            })
        };
        let along_y = spread(&along_x, 1, &|r| (r % f.ny, f.ny));
        spread(&along_y, f.ny, &|r| (r / f.ny, f.nz))
    }
    pub fn count(&self) -> usize {
        let f = self.f;
        par_fill(f.nz, |s| {
            (s * f.ny..(s + 1) * f.ny).filter(|&r| self.live[r]).map(|r| self.row(r).iter().map(|w| w.count_ones() as usize).sum::<usize>()).sum::<usize>()
        })
        .into_iter()
        .sum()
    }
    /// Calls `visit(i, j, k)` for every set bit.
    #[cfg(test)]
    pub fn for_each(&self, mut visit: impl FnMut(i32, i32, i32)) {
        for r in (0..self.f.rows()).filter(|&r| self.live[r]) {
            let (j, k) = (self.f.lo[1] + (r % self.f.ny) as i32, self.f.lo[2] + (r / self.f.ny) as i32);
            for (w, &word) in self.row(r).iter().enumerate() {
                for_bits(word, |b| visit(self.f.lo[0] + (w * 64 + b) as i32, j, k));
            }
        }
    }
}

/// Calls `f` with the index of every set bit of a word.
#[inline(always)]
pub fn for_bits(mut word: u64, mut f: impl FnMut(usize)) {
    while word != 0 {
        f(word.trailing_zeros() as usize);
        word &= word - 1;
    }
}

/// Numbers the set bits of a box from 0, in order.
pub struct Ranks {
    before: Vec<u32>,
    pub total: usize,
}

impl Ranks {
    pub fn of(bits: &Bits) -> Self {
        let mut before = vec![0u32; bits.w.len()];
        let mut total = 0usize;
        for r in 0..bits.f.rows() {
            if bits.live[r] {
                for w in r * bits.f.words..(r + 1) * bits.f.words {
                    before[w] = total as u32;
                    total += bits.w[w].count_ones() as usize;
                }
            }
        }
        Self { before, total }
    }
    /// The number of a set bit, or `None` for a clear one or one outside the box.
    #[inline(always)]
    pub fn get(&self, bits: &Bits, i: i32, j: i32, k: i32) -> Option<usize> {
        let (r, b) = (bits.f.row(j, k)?, bits.f.bit(i)?);
        let at = r * bits.f.words + b / 64;
        let word = bits.w[at];
        (word >> (b % 64) & 1 == 1).then(|| self.before[at] as usize + (word & ((1u64 << (b % 64)) - 1)).count_ones() as usize)
    }
}
