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
#[inline(always)]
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

    /// Between the pixels, with nothing outside of the picture: where the first `u` and `v` cross, and at the four places where one of
    /// them is another. These are worked out side by side.
    #[inline(always)]
    fn cross_at(&self, u: &Between<3>, v: &Between<3>) -> (f32, [f32; 4]) {
        let is_inside = |at: &[i32; 3], size: usize| at[0].min(at[1]).min(at[2]) >= 0 && at[0].max(at[1]).max(at[2]) < size as i32 - 1;
        let is_inside = is_inside(&u.first, self.width) && is_inside(&v.first, self.height);
        let corners = |column: i32, row: i32| {
            // SAFETY: only where it was just checked.
            if is_inside { unsafe { self.corners_inside(column, row) } } else { self.corners(column, row) }
        };
        let [a, b, c, d] = corners(u.first[0], v.first[0]);
        let middle = (a * u.before[0] + b * u.after[0]) * v.before[0] + (c * u.before[0] + d * u.after[0]) * v.after[0];
        let one = corners(u.first[1], v.first[0]);
        let two = corners(u.first[2], v.first[0]);
        let three = corners(u.first[0], v.first[1]);
        let four = corners(u.first[0], v.first[2]);
        let sides = |of: &[f32; 3]| [of[1], of[2], of[0], of[0]];
        let levels = |of: &[f32; 3]| [of[0], of[0], of[1], of[2]];
        let (left, right, above, below) = (sides(&u.before), sides(&u.after), levels(&v.before), levels(&v.after));
        let lane = |k: usize| [one[k], two[k], three[k], four[k]];
        let (a, b, c, d) = (lane(0), lane(1), lane(2), lane(3));
        let mut around = [0.0; 4];
        for k in 0..4 {
            around[k] = (a[k] * left[k] + b[k] * right[k]) * above[k] + (c[k] * left[k] + d[k] * right[k]) * below[k];
        }
        (middle, around)
    }

    /// A pixel, the next one, and the two below.
    ///
    /// # Safety
    /// The pixel must be in the picture, and not in its last column or row.
    #[inline(always)]
    unsafe fn corners_inside(&self, column: i32, row: i32) -> [f32; 4] {
        let first = row as usize * self.width + column as usize;
        // SAFETY: as the caller promises, and `values` holds `width` times `height` numbers.
        let at = |at: usize| unsafe { *self.values.get_unchecked(at) };
        [at(first), at(first + 1), at(first + self.width), at(first + self.width + 1)]
    }

    #[inline(never)]
    fn corners(&self, column: i32, row: i32) -> [f32; 4] {
        [self.pixel(column, row), self.pixel(column + 1, row), self.pixel(column, row + 1), self.pixel(column + 1, row + 1)]
    }

    #[inline]
    fn pixel(&self, x: i32, y: i32) -> f32 {
        let is_inside = x >= 0 && y >= 0 && x < self.width as i32 && y < self.height as i32;
        if is_inside { self.values[y as usize * self.width + x as usize] } else { 0.0 }
    }

    /// Between the pixels at a single place.
    #[inline]
    fn at(&self, u: f32, v: f32) -> f32 {
        let (u, v) = (Between::of([u], self.width), Between::of([v], self.height));
        let ([column], [row]) = (u.first, v.first);
        let upper = self.pixel(column, row) * u.before[0] + self.pixel(column + 1, row) * u.after[0];
        let lower = self.pixel(column, row + 1) * u.before[0] + self.pixel(column + 1, row + 1) * u.after[0];
        upper * v.before[0] + lower * v.after[0]
    }
}

/// Places between two pixels of a row or a column, and how much of each they show.
struct Between<const N: usize> {
    first: [i32; N],
    before: [f32; N],
    after: [f32; N],
}

impl<const N: usize> Between<N> {
    #[inline]
    fn of(parts: [f32; N], size: usize) -> Self {
        let mut found = Self { first: [0; N], before: [0.0; N], after: [0.0; N] };
        for (k, part) in parts.into_iter().enumerate() {
            let place = part * size as f32 - 0.5;
            let first = floor(place);
            found.first[k] = first;
            found.before[k] = first as f32 + 1.0 - place;
            found.after[k] = place - first as f32;
        }
        found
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
        let (at, part) = (size as usize, size.fract());
        let smaller = (part != 0.0).then(|| (&self.sizes[at + 1], part));
        SizedPicture { roundness: self.roundness, larger: &self.sizes[at], smaller, step, reach }
    }
}

/// A picture for stamps where one texel shows a certain part of it.
pub struct SizedPicture<'a> {
    roundness: f32,
    larger: &'a Gray,
    /// The next smaller version, and how much of it is mixed in.
    smaller: Option<(&'a Gray, f32)>,
    /// Where the picture shrinks, a texel is the average of its middle and of four places this far around it.
    step: f32,
    /// Further from the middle than this it reads nothing.
    reach: [f32; 2],
}

impl SizedPicture<'_> {
    #[inline]
    fn strength(&self, x: f32, y: f32) -> f32 {
        if x.abs() > self.reach[0] || y.abs() > self.reach[1] {
            return 0.0;
        }
        let step = self.step;
        let across = |x: f32| (x + 1.0) / 2.0;
        let down = |y: f32| (1.0 - y / self.roundness) / 2.0;
        if step == 0.0 {
            return self.larger.at(across(x), down(y));
        }
        let (u, v) = ([across(x), across(x - step), across(x + step)], [down(y), down(y - step), down(y + step)]);
        let read = |from: &Gray| from.cross_at(&Between::of(u, from.width), &Between::of(v, from.height));
        let (mut middle, mut around) = read(self.larger);
        if let Some((smaller, part)) = self.smaller {
            let (smaller_middle, smaller_around) = read(smaller);
            middle += (smaller_middle - middle) * part;
            for k in 0..4 {
                around[k] += (smaller_around[k] - around[k]) * part;
            }
        }
        (middle + around[0] + around[1] + around[2] + around[3]) / 5.0
    }
}

/// How strong a round tip is from its middle to its edge at one size. It is the same in every direction, so that shrinking it has to
/// be worked out only once.
pub struct Slope {
    strengths: Box<[f32]>,
    /// Further from the middle than this it is 0.
    reach: f32,
}

const FAR: usize = 1024;
const WIDEST: f32 = 1.5;
/// Slopes are kept for sixteen sizes from one to its half, the largest first.
const PER_HALVING: i32 = 16;
const LARGEST: i32 = -12 * PER_HALVING;
const SMALLEST: i32 = 8 * PER_HALVING;

struct Slopes(Vec<OnceLock<Slope>>);

impl Slopes {
    fn of(&self, drawn: &Drawn, detail: f32) -> &Slope {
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
            let strengths: Box<[f32]> = (0..=FAR).map(|at| sized.strength(distance(at) * across, distance(at) * up)).collect();
            let reach = strengths.iter().rposition(|&strength| strength != 0.0).map_or(0.0, |last| distance(last + 1));
            Slope { strengths, reach }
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
    Slope(&'a Slope),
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
    /// How far to the sides, and up and down, the tip paints anything.
    pub fn reach(&self) -> [f32; 2] {
        match self {
            Self::Slope(slope) => [slope.reach; 2],
            Self::Picture(picture) => picture.reach,
            Self::Square => [1.0; 2],
        }
    }

    /// How strongly the tip paints at a place between -1 and 1 on both of its axes, with `y` going up.
    #[inline]
    pub fn strength(&self, x: f32, y: f32) -> f32 {
        match self {
            Self::Slope(Slope { strengths: slope, .. }) => {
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
