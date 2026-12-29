//! The shape that a brush leaves with one stamp.

use super::gray::Gray;
use super::texel::{READINGS, Texel};
use super::{BrushTip, StrokePicture, smooth_step};

const DIAGONAL: f32 = 1.4143;
/// The round tip is at its full strength up to this distance from its edge.
const FADE: f32 = 0.8;
/// Goes a little over the edge of the round tip, where the texels of small ones do too.
const ROUND_REACH: f32 = 1.1;
/// How many pixels beside a picture still blend with its edge, in half pixels and a little more than that.
const BESIDE: f32 = 1.5;
/// Shrunk round tips lie this much of a texel to the right, and hard ones also this much further down.
const OFF_RIGHT: f32 = 0.0085;
const OFF_DOWN: f32 = 0.01;
/// This many pixels inside of the edge of its full strength, a round tip isn't blended with what fades any more.
const PIXELS_AROUND: f32 = 6.0;

/// Brings half tones nearer to full strength.
pub fn harden(value: f32, hardness: f32) -> f32 {
    if value <= 0.0 {
        0.0
    } else if hardness >= 1.0 {
        1.0
    } else {
        (value / (1.0 - hardness)).min(1.0)
    }
}

/// A picture, and smaller versions of it, each half as large as the one before.
pub struct Drawn {
    sizes: Vec<Gray>,
    /// Below 1 it squeezes the height.
    roundness: f32,
}

impl Drawn {
    fn width(&self) -> usize {
        self.sizes[0].width
    }

    /// The version before a number that isn't whole, and the one after it with how much of that is mixed in.
    fn versions(&self, version: f32) -> (usize, Option<(usize, f32)>) {
        let version = version.min((self.sizes.len() - 1) as f32);
        (version as usize, (version.fract() != 0.0).then(|| (version as usize + 1, version.fract())))
    }

    fn shown_on(&self, texel: &Texel) -> SizedTip<'_> {
        let shrinks = texel.shrinks(self.width());
        let (at, next) = if shrinks { self.versions(texel.version_of(self.width())) } else { (0, None) };
        let coarsest = &self.sizes[next.map_or(at, |(next, _)| next)];
        let [wide, high] = if shrinks { texel.spread() } else { [0.0; 2] };
        // An odd last row or column has no place in the next smaller version.
        let [far, up] = [0, 1].map(|axis| self.sizes[at].furthest()[axis].max(coarsest.furthest()[axis]));
        let reach = [far + BESIDE / coarsest.width as f32 + wide, self.roundness * (up + BESIDE / coarsest.height as f32) + high];
        // In pixels of the version where that is the most.
        let around = [wide * self.sizes[at].width as f32, high / self.roundness * self.sizes[at].height as f32].map(|spread| spread / 2.0);
        let finds_nothing = around.iter().all(|&around| around < Gray::AROUND);
        let shown = if shrinks {
            // On the picture, where the rows go down.
            let [x, y] = texel.places();
            let places = [x.map(|x| x / 2.0), y.map(|y| -y / (2.0 * self.roundness))];
            Shown::Shrunk { larger: &self.sizes[at], smaller: next.map(|(next, part)| (&self.sizes[next], part)), places }
        } else {
            Shown::Picture(&self.sizes[0])
        };
        SizedTip { shown, reach, half_inv_roundness: 0.5 / self.roundness, shift: [0.0; 2], inside: 0.0, finds_nothing }
    }
}

struct Round {
    drawn: Drawn,
    hardness: f32,
    /// How far from the middle it is at its full strength.
    full: f32,
}

impl Round {
    fn of(hardness: f32, thinnest_rim: f32, size: usize) -> Self {
        let drawn = Drawn { sizes: sizes_of(round(hardness, thinnest_rim, size)), roundness: 1.0 };
        let half = size / 2;
        let full = (half..size).take_while(|&x| drawn.sizes[0].pixel(x, half) == 1.0).count();
        Self { hardness, full: (full as f32 - 1.0) * 2.0 / size as f32, drawn }
    }

    fn shown_on(&self, texel: &Texel) -> SizedTip<'_> {
        let mut tip = self.drawn.shown_on(texel);
        let width = self.drawn.width();
        if !texel.shrinks(width) {
            return tip;
        }
        let (at, next) = self.drawn.versions(texel.version_of(width));
        let coarsest = next.map_or(at, |(next, _)| next);
        let inside = self.full - texel.size() - PIXELS_AROUND * (1u32 << coarsest) as f32 / width as f32;
        tip.inside = inside.max(0.0).powi(2);
        tip.shift = [0, 1].map(|axis| OFF_RIGHT * texel.right[axis] + OFF_DOWN * self.hardness * texel.down[axis]);
        tip
    }
}

enum Shape {
    Round(Round),
    Square,
    Picture(Drawn),
}

/// A [`BrushTip`] ready to be stamped.
pub struct TipShape(Shape);

/// How a tip is read for texels of one kind. `places` are those of all readings, as seen from the middle of the texel.
enum Shown<'a> {
    Square,
    /// At its own size.
    Picture(&'a Gray),
    /// From a version and maybe the next smaller one, with how much of that is mixed in.
    Shrunk { larger: &'a Gray, smaller: Option<(&'a Gray, f32)>, places: [[f32; READINGS]; 2] },
}

/// A tip for stamps on texels of one kind.
pub struct SizedTip<'a> {
    shown: Shown<'a>,
    /// Further from its middle than this it reads nothing.
    reach: [f32; 2],
    half_inv_roundness: f32,
    /// Where its middle lies.
    shift: [f32; 2],
    /// Nearer to its middle than the root of this it is at its full strength.
    inside: f32,
    /// Whether the places that a texel reads lie near enough to each other to tell at once that all of them are empty.
    finds_nothing: bool,
}

impl TipShape {
    pub fn of(tip: &BrushTip) -> Self {
        Self(match tip {
            &BrushTip::Round { hardness, thinnest_rim, size } => Shape::Round(Round::of(hardness, thinnest_rim, size as usize)),
            BrushTip::Square => Shape::Square,
            BrushTip::Picture { picture, hardness, roundness } => {
                Shape::Picture(Drawn { sizes: sizes_of(gray_of(picture, *hardness)), roundness: *roundness })
            }
        })
    }

    /// How far the tip reaches from its middle, as a part of its half width.
    pub fn reach(&self) -> f32 {
        if matches!(self.0, Shape::Round(..)) { ROUND_REACH } else { DIAGONAL }
    }

    pub fn shown_on(&self, texel: &Texel) -> SizedTip<'_> {
        match &self.0 {
            Shape::Round(round) => round.shown_on(texel),
            Shape::Picture(drawn) => drawn.shown_on(texel),
            Shape::Square => SizedTip { shown: Shown::Square, reach: [1.0; 2], half_inv_roundness: 0.5, shift: [0.0; 2], inside: 0.0, finds_nothing: false },
        }
    }
}

#[inline(always)]
fn moved(from: f32, by: &[f32; READINGS]) -> [f32; READINGS] {
    let mut places = [from; READINGS];
    for k in 0..READINGS {
        places[k] += by[k];
    }
    places
}

impl SizedTip<'_> {
    /// How far to the sides, and up and down, the tip paints anything.
    pub fn reach(&self) -> [f32; 2] {
        [0, 1].map(|axis| self.reach[axis] + self.shift[axis].abs())
    }

    /// Whether the tip surely paints nothing at a place that counts like those of [`Self::strength`]. It takes much less time.
    #[inline(always)]
    pub fn is_empty(&self, x: f32, y: f32) -> bool {
        let (x, y) = (x - self.shift[0], y - self.shift[1]);
        if x.abs() > self.reach[0] || y.abs() > self.reach[1] {
            return true;
        }
        let (u, v) = ((x + 1.0) * 0.5, 0.5 - y * self.half_inv_roundness);
        self.finds_nothing
            && match &self.shown {
                Shown::Square => false,
                Shown::Picture(picture) => picture.is_empty_around(u, v),
                Shown::Shrunk { larger, smaller, .. } => larger.is_empty_around(u, v) && smaller.is_none_or(|(smaller, _)| smaller.is_empty_around(u, v)),
            }
    }

    /// How strongly the tip paints at a place between -1 and 1 on both of its axes, with `y` going up.
    #[inline(always)]
    pub fn strength(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (x - self.shift[0], y - self.shift[1]);
        if x.abs() > self.reach[0] || y.abs() > self.reach[1] {
            return 0.0;
        }
        if x * x + y * y < self.inside {
            return 1.0;
        }
        let on_picture = || ((x + 1.0) * 0.5, 0.5 - y * self.half_inv_roundness);
        match &self.shown {
            Shown::Square => 1.0,
            Shown::Picture(picture) => {
                let (u, v) = on_picture();
                picture.at(u, v)
            }
            Shown::Shrunk { larger, smaller, places: [right, down] } => {
                let (u, v) = on_picture();
                let (u, v) = (moved(u, right), moved(v, down));
                let first = larger.total(&u, &v);
                match smaller {
                    Some((smaller, part)) => first + (smaller.total(&u, &v) - first) * part,
                    None => first,
                }
            }
        }
    }
}

fn round(hardness: f32, thinnest_rim: f32, size: usize) -> Gray {
    const INV_FADE: f32 = 1.0 / FADE;
    const INV_65535: f32 = 1.0 / 65535.0;
    const INNER_R2: f32 = (1.0 - FADE) * (1.0 - FADE);
    let inv_size = 1.0 / size as f32;
    let inv_rim = 1.0 / (1.0 - hardness).max(thinnest_rim);
    Gray::of(size, size, |x, y| {
        let px = (x * 2 + 1) as f32 * inv_size - 1.0;
        let py = (y * 2 + 1) as f32 * inv_size - 1.0;
        let r2 = px * px + py * py;
        if r2 >= 1.0 {
            return 0.0;
        }
        if r2 <= INNER_R2 {
            return 1.0;
        }
        // The fading is kept in 16 bits.
        let left = (smooth_step((1.0 - r2.sqrt()) * INV_FADE) * 65535.0).round() * INV_65535;
        (left * inv_rim).min(1.0)
    })
}

fn gray_of(picture: &StrokePicture, hardness: f32) -> Gray {
    let (width, height) = (picture.width as usize, picture.height as usize);
    Gray::of(width, height, |x, y| {
        let pixel = y * width + x;
        harden(picture.gray(pixel) * picture.opacity(pixel), hardness)
    })
}

fn sizes_of(largest: Gray) -> Vec<Gray> {
    std::iter::successors(Some(largest), Gray::half).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strokes::StoredValues;
    use std::sync::Arc;

    #[test]
    fn the_round_tip_falls_off_smoothly() {
        let soft = TipShape::of(&BrushTip::round(0.0));
        for (distance, value) in [(0.2, 1.0), (0.3, 0.957), (0.4, 0.844), (0.6, 0.5), (0.8, 0.156), (0.9, 0.043)] {
            assert!((soft.shown_on(&Texel::upright(0.0)).strength(distance, 0.0) - value).abs() < 1e-3, "{distance}");
        }
        assert!((TipShape::of(&BrushTip::round(0.5)).shown_on(&Texel::upright(0.0)).strength(0.6, 0.0) - 1.0).abs() < 2e-3);
        let hard = TipShape::of(&BrushTip::round(1.0));
        assert_eq!([hard.shown_on(&Texel::upright(0.0)).strength(0.0, 0.985), hard.shown_on(&Texel::upright(0.0)).strength(0.0, 1.01)], [1.0, 0.0]);
        // One version of the tip has a rim about 0.03 wide.
        let rim = TipShape::of(&BrushTip::Round { hardness: 1.0, thinnest_rim: 5e-3, size: 1024 });
        assert_eq!(rim.shown_on(&Texel::upright(0.0)).strength(0.96, 0.0), 1.0);
        assert!((0.2..0.6).contains(&rim.shown_on(&Texel::upright(0.0)).strength(0.98, 0.0)));
    }

    #[test]
    fn small_round_tips_stay_close_to_their_shape() {
        let soft = TipShape::of(&BrushTip::round(0.0));
        for (distance, value) in [(0.2, 1.0), (0.3, 0.957), (0.4, 0.844), (0.6, 0.5), (0.8, 0.156), (0.9, 0.043)] {
            assert!((soft.shown_on(&Texel::upright(0.1)).strength(distance, 0.0) - value).abs() < 6e-3, "{distance}");
        }
    }

    #[test]
    fn small_stamps_of_a_picture_show_its_average() {
        let values = StoredValues::Float((0..64 * 64).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect());
        let picture = Arc::new(StrokePicture { width: 64, height: 64, components: 1, srgb: false, values });
        let stripes = TipShape::of(&BrushTip::Picture { picture, hardness: 0.0, roundness: 1.0 });
        assert!((stripes.shown_on(&Texel::upright(0.25)).strength(0.1, 0.1) - 0.5).abs() < 1e-3);
        assert!((stripes.shown_on(&Texel::upright(0.0)).strength(1.0 / 64.0, 0.0) - 1.0).abs() < 1e-3);
    }
}
