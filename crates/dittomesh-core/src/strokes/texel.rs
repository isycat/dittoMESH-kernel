//! In how many places a texel reads a tip or a picture, and where.

use super::V3;
use crate::steady_math::log2;

/// The places are a third of a texel apart.
const APART: f32 = 3.0;
/// Pictures at their own size are read once, and at 2.4 pixels to a texel in several places. In between it isn't known.
const SHRUNK: f32 = 1.5;
pub const READINGS: usize = 8;
/// Each place in steps of a third of a texel to the right and down, and how much it counts. The lower right corner really doesn't.
const PLACES: [(f32, f32, f32); READINGS] = [
    (-1.0, -1.0, 0.0625),
    (0.0, -1.0, 0.125),
    (1.0, -1.0, 0.0625),
    (-1.0, 0.0, 0.125),
    (0.0, 0.0, 0.3125),
    (1.0, 0.0, 0.125),
    (-1.0, 1.0, 0.0625),
    (0.0, 1.0, 0.125),
];

/// What a texel covers of a tip, in half widths of the tip.
#[derive(Debug, Clone, Copy)]
pub struct Texel {
    /// The steps to the next texel on the right and to the one below, on the axes of the tip.
    pub right: [f32; 2],
    pub down: [f32; 2],
}

impl Texel {
    /// The steps to the right and upwards, as far as they lie on the tip.
    pub fn of(across: V3, up: V3) -> Self {
        Self { right: [across[0], across[1]], down: [-up[0], -up[1]] }
    }

    /// How large it is on average.
    pub fn size(&self) -> f32 {
        let ([a, b], [c, d]) = (self.right, self.down);
        ((a * a + b * b + c * c + d * d) / 2.0).sqrt()
    }

    /// Whether a picture that is `pixels` wide gets so small on it that it is read in several places.
    pub fn shrinks(&self, pixels: usize) -> bool {
        self.size() / 2.0 * pixels as f32 > SHRUNK
    }

    /// Which of the smaller versions of a picture that is `pixels` wide the places are read in, each half as wide as the one before.
    pub fn version_of(&self, pixels: usize) -> f32 {
        log2(self.size() / 2.0 * pixels as f32 / APART).max(0.0)
    }

    /// How far each place is from the middle of the texel, on both axes of the tip.
    pub fn places(&self) -> [[f32; READINGS]; 2] {
        [0, 1].map(|axis| PLACES.map(|(right, down, _)| (right * self.right[axis] + down * self.down[axis]) / APART))
    }

    /// How far to the sides any of the places may be.
    pub fn spread(&self) -> [f32; 2] {
        [0, 1].map(|axis| (self.right[axis].abs() + self.down[axis].abs()) / APART)
    }

    /// The part of the whole that each place is.
    pub const SHARES: [f32; READINGS] = {
        let (mut shares, mut k) = ([0.0; READINGS], 0);
        while k < READINGS {
            shares[k] = PLACES[k].2;
            k += 1;
        }
        shares
    };

    /// One that lies on the tip without being turned.
    #[cfg(test)]
    pub fn upright(size: f32) -> Self {
        Self { right: [size, 0.0], down: [0.0, -size] }
    }
}

/// All readings together, each as much as it counts.
#[inline(always)]
pub fn total(readings: &[f32; READINGS]) -> f32 {
    let mut parts = [0.0; READINGS];
    for k in 0..READINGS {
        parts[k] = readings[k] * Texel::SHARES[k];
    }
    let mut halves = [0.0; 4];
    for k in 0..4 {
        halves[k] = parts[k] + parts[k + 4];
    }
    (halves[0] + halves[2]) + (halves[1] + halves[3])
}
