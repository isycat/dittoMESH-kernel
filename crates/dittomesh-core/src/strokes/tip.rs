//! The shape that a brush leaves with one stamp.

use super::{BrushTip, StrokePicture, smooth_step};
use crate::steady_math::log2;
use std::sync::OnceLock;

const DIAGONAL: f32 = 1.4143;
/// The round tip is at its full strength up to this distance from its edge.
const FADE: f32 = 0.8;
/// Goes a little over the edge of the round tip, where the texels of small ones do too.
const ROUND_REACH: f32 = 1.1;
/// How far around the middle of a texel the tip is read, and in how much larger a version than one that fits.
const AROUND: f32 = 0.35;
const AROUND_SIZE: f32 = 1.5;
/// How many pixels beside a picture still blend with its edge, in half pixels and a little more than that.
const BESIDE: f32 = 1.5;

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

/// Much faster than the one of the standard library where the processor has no instruction for it.
fn floor(value: f32) -> i32 {
    let whole = value as i32;
    whole - i32::from(whole as f32 > value)
}

struct Gray {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl Gray {
    fn half(&self) -> Option<Self> {
        if self.width < 2 || self.height < 2 {
            return None;
        }
        let (width, height) = (self.width / 2, self.height / 2);
        let value = |x: usize, y: usize| self.values[y * self.width + x];
        let values = (0..width * height)
            .map(|at| {
                let (x, y) = (at % width * 2, at / width * 2);
                (value(x, y) + value(x + 1, y) + value(x, y + 1) + value(x + 1, y + 1)) / 4.0
            })
            .collect();
        Some(Self { width, height, values })
    }

    /// Between the pixels, with nothing outside of the picture.
    fn at(&self, u: f32, v: f32) -> f32 {
        let (x, y) = (u * self.width as f32 - 0.5, v * self.height as f32 - 0.5);
        let (column, row) = (floor(x), floor(y));
        let (left, top) = (column as f32, row as f32);
        let blended = |[a, b, c, d]: [f32; 4]| {
            let upper = a * (left + 1.0 - x) + b * (x - left);
            let lower = c * (left + 1.0 - x) + d * (x - left);
            upper * (top + 1.0 - y) + lower * (y - top)
        };
        if column >= 0 && row >= 0 && column + 1 < self.width as i32 && row + 1 < self.height as i32 {
            let first = row as usize * self.width + column as usize;
            let (upper, lower) = (&self.values[first..][..2], &self.values[first + self.width..][..2]);
            return blended([upper[0], upper[1], lower[0], lower[1]]);
        }
        let value = |dx: i32, dy: i32| {
            let (x, y) = (column + dx, row + dy);
            let inside = (0..self.width as i32).contains(&x) && (0..self.height as i32).contains(&y);
            if inside { self.values[y as usize * self.width + x as usize] } else { 0.0 }
        };
        blended([value(0, 0), value(1, 0), value(0, 1), value(1, 1)])
    }
}

/// A picture, and smaller versions of it, each half as large as the one before.
pub struct Drawn {
    sizes: Vec<Gray>,
    /// Below 1 it squeezes the height.
    roundness: f32,
}

impl Drawn {
    /// Whether a texel shows less than one pixel of the picture.
    fn is_larger_than(&self, detail: f32) -> bool {
        detail / 2.0 * self.sizes[0].width as f32 <= 1.0
    }

    fn at_detail(&self, detail: f32) -> SizedPicture<'_> {
        let (size, step) = if self.is_larger_than(detail) {
            (0.0, 0.0)
        } else {
            let pixels = detail / 2.0 * self.sizes[0].width as f32;
            ((log2(pixels) - AROUND_SIZE).clamp(0.0, (self.sizes.len() - 1) as f32), detail * AROUND)
        };
        let coarsest = &self.sizes[size.ceil() as usize];
        let reach = [1.0 + BESIDE / coarsest.width as f32 + step, self.roundness * (1.0 + BESIDE / coarsest.height as f32) + step];
        SizedPicture { drawn: self, size, step, reach }
    }

    /// Between the pixels and, for a `size` that isn't whole, between two of the versions.
    fn read(&self, x: f32, y: f32, size: f32) -> f32 {
        let (u, v) = ((x + 1.0) / 2.0, (1.0 - y / self.roundness) / 2.0);
        let part = size.fract();
        let value = self.sizes[size as usize].at(u, v);
        if part == 0.0 { value } else { value + (self.sizes[size as usize + 1].at(u, v) - value) * part }
    }
}

/// A picture for stamps where one texel shows a certain part of it.
pub struct SizedPicture<'a> {
    drawn: &'a Drawn,
    size: f32,
    /// Where the picture shrinks, a texel is the average of its middle and of four places this far around it.
    step: f32,
    /// Further from the middle than this it reads nothing.
    reach: [f32; 2],
}

impl SizedPicture<'_> {
    fn strength(&self, x: f32, y: f32) -> f32 {
        if x.abs() > self.reach[0] || y.abs() > self.reach[1] {
            return 0.0;
        }
        let (size, step) = (self.size, self.step);
        if step == 0.0 {
            return self.drawn.read(x, y, size);
        }
        let places = [(x, y), (x - step, y), (x + step, y), (x, y - step), (x, y + step)];
        places.iter().map(|&(x, y)| self.drawn.read(x, y, size)).sum::<f32>() / places.len() as f32
    }
}

/// How strong a round tip is from its middle to its edge at one size. It is the same in every direction, so that shrinking it has to
/// be worked out only once.
type Slope = Box<[f32]>;

const FAR: usize = 1024;
const WIDEST: f32 = 1.5;
/// Slopes are kept for sixteen sizes from one to its half, the largest first.
const PER_HALVING: i32 = 16;
const LARGEST: i32 = -12 * PER_HALVING;
const SMALLEST: i32 = 8 * PER_HALVING;

struct Slopes(Vec<OnceLock<Slope>>);

impl Slopes {
    fn of(&self, drawn: &Drawn, detail: f32) -> &[f32] {
        let size = ((log2(detail) * PER_HALVING as f32 + 0.5).floor() as i32).clamp(LARGEST, SMALLEST);
        self.0[(size - LARGEST) as usize].get_or_init(|| {
            // Two to the power of this size, by roots that are the same on every platform.
            let whole = size.div_euclid(PER_HALVING);
            let mut fitting = if whole < 0 { 1.0 / (1u32 << -whole) as f32 } else { (1u32 << whole) as f32 };
            let mut root = 2.0f32;
            for bit in [8, 4, 2, 1] {
                root = root.sqrt();
                if size.rem_euclid(PER_HALVING) & bit != 0 {
                    fitting *= root;
                }
            }
            // Halfway between the axes and the diagonals.
            let [across, up] = [0.92388, 0.38268];
            let distance = |at: usize| at as f32 * WIDEST / FAR as f32;
            let sized = drawn.at_detail(fitting);
            (0..=FAR).map(|at| sized.strength(distance(at) * across, distance(at) * up)).collect()
        })
    }
}

enum Shape {
    Round(Drawn, Slopes),
    Square,
    Picture(Drawn),
}

/// A [`BrushTip`] ready to be stamped.
pub struct TipShape(Shape);

/// A tip for stamps of one size.
pub enum SizedTip<'a> {
    Slope(&'a [f32]),
    Picture(SizedPicture<'a>),
    Square,
}

impl TipShape {
    pub fn of(tip: &BrushTip) -> Self {
        Self(match tip {
            &BrushTip::Round { hardness, thinnest_rim, size } => {
                let slopes = (LARGEST..=SMALLEST).map(|_| OnceLock::new()).collect();
                Shape::Round(Drawn { sizes: sizes_of(round(hardness, thinnest_rim, size as usize)), roundness: 1.0 }, Slopes(slopes))
            }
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

    /// The tip where one texel shows `detail` of it, in half widths.
    pub fn at_detail(&self, detail: f32) -> SizedTip<'_> {
        match &self.0 {
            Shape::Round(drawn, slopes) if !drawn.is_larger_than(detail) => SizedTip::Slope(slopes.of(drawn, detail)),
            Shape::Round(drawn, _) | Shape::Picture(drawn) => SizedTip::Picture(drawn.at_detail(detail)),
            Shape::Square => SizedTip::Square,
        }
    }
}

impl SizedTip<'_> {
    /// How strongly the tip paints at a place between -1 and 1 on both of its axes, with `y` going up.
    #[inline]
    pub fn strength(&self, x: f32, y: f32) -> f32 {
        match self {
            Self::Slope(slope) => {
                let at = (x * x + y * y).sqrt() * (FAR as f32 / WIDEST);
                let before = at as usize;
                if before >= FAR { 0.0 } else { slope[before] + (slope[before + 1] - slope[before]) * (at - before as f32) }
            }
            Self::Picture(picture) => picture.strength(x, y),
            Self::Square => f32::from(u8::from(x.abs() <= 1.0 && y.abs() <= 1.0)),
        }
    }
}

fn round(hardness: f32, thinnest_rim: f32, size: usize) -> Gray {
    let place = |at: usize| (at * 2 + 1) as f32 / size as f32 - 1.0;
    let values = (0..size * size)
        .map(|at| {
            let (x, y) = (place(at % size), place(at / size));
            // The fading is kept in 16 bits.
            let left = (smooth_step((1.0 - (x * x + y * y).sqrt()) / FADE) * 65535.0).round() / 65535.0;
            (left / (1.0 - hardness).max(thinnest_rim)).min(1.0)
        })
        .collect();
    Gray { width: size, height: size, values }
}

fn gray_of(picture: &StrokePicture, hardness: f32) -> Gray {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let values = (0..width * height).map(|pixel| harden(picture.gray(pixel) * picture.opacity(pixel), hardness)).collect();
    Gray { width, height, values }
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
            assert!((soft.at_detail(0.0).strength(distance, 0.0) - value).abs() < 1e-3, "{distance}");
        }
        assert!((TipShape::of(&BrushTip::round(0.5)).at_detail(0.0).strength(0.6, 0.0) - 1.0).abs() < 2e-3);
        let hard = TipShape::of(&BrushTip::round(1.0));
        assert_eq!([hard.at_detail(0.0).strength(0.0, 0.985), hard.at_detail(0.0).strength(0.0, 1.01)], [1.0, 0.0]);
        // One version of the tip has a rim about 0.03 wide.
        let rim = TipShape::of(&BrushTip::Round { hardness: 1.0, thinnest_rim: 5e-3, size: 1024 });
        assert_eq!(rim.at_detail(0.0).strength(0.96, 0.0), 1.0);
        assert!((0.2..0.6).contains(&rim.at_detail(0.0).strength(0.98, 0.0)));
    }

    #[test]
    fn small_round_tips_stay_close_to_their_shape() {
        let soft = TipShape::of(&BrushTip::round(0.0));
        for (distance, value) in [(0.2, 1.0), (0.3, 0.957), (0.4, 0.844), (0.6, 0.5), (0.8, 0.156), (0.9, 0.043)] {
            assert!((soft.at_detail(0.1).strength(distance, 0.0) - value).abs() < 6e-3, "{distance}");
        }
    }

    #[test]
    fn small_stamps_of_a_picture_show_its_average() {
        let values = StoredValues::Float((0..64 * 64).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect());
        let picture = Arc::new(StrokePicture { width: 64, height: 64, components: 1, srgb: false, values });
        let stripes = TipShape::of(&BrushTip::Picture { picture, hardness: 0.0, roundness: 1.0 });
        assert!((stripes.at_detail(0.25).strength(0.1, 0.1) - 0.5).abs() < 1e-3);
        assert!((stripes.at_detail(0.0).strength(1.0 / 64.0, 0.0) - 1.0).abs() < 1e-3);
    }
}
