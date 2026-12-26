//! The shape that a brush leaves with one stamp.

use super::texel::{READINGS, Texel, total};
use super::{BrushTip, StrokePicture, smooth_step};
use std::sync::OnceLock;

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
/// From this many texels for the fading on, it is the same in every direction, less than 0.001 off. Then a line through the tip is enough.
const SOFT: f32 = 40.0;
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

/// Much faster than the one of the standard library where the processor has no instruction for it.
#[inline(always)]
fn floor(value: f32) -> i32 {
    let whole = value as i32;
    whole - i32::from(whole as f32 > value)
}

/// This many empty pixels lie around a [`Gray`], so that a place beside it reads nothing without a check of its own.
const BORDER: usize = 2;

struct Gray {
    width: usize,
    height: usize,
    /// With the border.
    values: Vec<f32>,
}

impl Gray {
    fn of(width: usize, height: usize, value: impl Fn(usize, usize) -> f32) -> Self {
        let across = width + 2 * BORDER;
        let mut values = vec![0.0; across * (height + 2 * BORDER)];
        for y in 0..height {
            for x in 0..width {
                values[(y + BORDER) * across + x + BORDER] = value(x, y);
            }
        }
        Self { width, height, values }
    }

    fn half(&self) -> Option<Self> {
        if self.width < 2 || self.height < 2 {
            return None;
        }
        let four = |x: usize, y: usize| self.pixel(x, y) + self.pixel(x + 1, y) + self.pixel(x, y + 1) + self.pixel(x + 1, y + 1);
        Some(Self::of(self.width / 2, self.height / 2, |x, y| four(x * 2, y * 2) / 4.0))
    }

    fn pixel(&self, x: usize, y: usize) -> f32 {
        self.values[(y + BORDER) * (self.width + 2 * BORDER) + x + BORDER]
    }

    /// Between the pixels at several places, with nothing outside of the picture. The places are worked out side by side.
    #[inline(always)]
    fn at<const N: usize>(&self, u: &[f32; N], v: &[f32; N]) -> [f32; N] {
        let (u, v) = (Between::of(u, self.width), Between::of(v, self.height));
        let across = self.width + 2 * BORDER;
        let mut corners = [[0.0; N]; 4];
        for k in 0..N {
            let first = v.first[k] as usize * across + u.first[k] as usize;
            for (corner, at) in [first, first + 1, first + across, first + across + 1].into_iter().enumerate() {
                // SAFETY: `Between` gives no place after the next to last one of a row or column with its border.
                corners[corner][k] = unsafe { *self.values.get_unchecked(at) };
            }
        }
        let [a, b, c, d] = &corners;
        let mut found = [0.0; N];
        for k in 0..N {
            found[k] = (a[k] * u.before[k] + b[k] * u.after[k]) * v.before[k] + (c[k] * u.before[k] + d[k] * u.after[k]) * v.after[k];
        }
        found
    }
}

/// Places between two pixels of a row or a column, and how much of each they show.
struct Between<const N: usize> {
    /// Counted from the start of the border, and never more than the pixels and three.
    first: [u32; N],
    before: [f32; N],
    after: [f32; N],
}

impl<const N: usize> Between<N> {
    #[inline(always)]
    fn of(parts: &[f32; N], size: usize) -> Self {
        let mut found = Self { first: [0; N], before: [0.0; N], after: [0.0; N] };
        for k in 0..N {
            let place = parts[k] * size as f32 - 0.5;
            let first = floor(place);
            // What lies further out reads the border, too.
            found.first[k] = (first.clamp(-(BORDER as i32), size as i32) + BORDER as i32) as u32;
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
        let reach = [1.0 + BESIDE / coarsest.width as f32 + wide, self.roundness * (1.0 + BESIDE / coarsest.height as f32) + high];
        let shown = if shrinks {
            // On the picture, where the rows go down.
            let [x, y] = texel.places();
            let places = [x.map(|x| x / 2.0), y.map(|y| -y / (2.0 * self.roundness))];
            Shown::Shrunk { larger: &self.sizes[at], smaller: next.map(|(next, part)| (&self.sizes[next], part)), places }
        } else {
            Shown::Picture(&self.sizes[0])
        };
        SizedTip { shown, reach, roundness: self.roundness, shift: [0.0; 2], inside: 0.0 }
    }

    /// Between the pixels of one version.
    fn read(&self, version: usize, x: f32, y: f32) -> f32 {
        self.sizes[version].at(&[(x + 1.0) / 2.0], &[(1.0 - y / self.roundness) / 2.0])[0]
    }
}

/// How strong a version of a round tip is from its middle outwards.
struct Line {
    strengths: Box<Strengths>,
    /// Further from the middle than this it is 0.
    reach: f32,
}

const FAR: usize = 2048;
const WIDEST: f32 = 2.0;
/// The last two are 0.
type Strengths = [f32; FAR + 2];

struct Round {
    drawn: Drawn,
    hardness: f32,
    /// How far from the middle it is at its full strength.
    full: f32,
    lines: Vec<OnceLock<Line>>,
}

impl Round {
    fn of(hardness: f32, thinnest_rim: f32, size: usize) -> Self {
        let drawn = Drawn { sizes: sizes_of(round(hardness, thinnest_rim, size)), roundness: 1.0 };
        let half = size / 2;
        let full = (half..size).take_while(|&x| drawn.sizes[0].pixel(x, half) == 1.0).count();
        let lines = drawn.sizes.iter().map(|_| OnceLock::new()).collect();
        Self { hardness, full: (full as f32 - 1.0) * 2.0 / size as f32, lines, drawn }
    }

    fn line(&self, version: usize) -> &Line {
        self.lines[version].get_or_init(|| {
            // Halfway between the axes and the diagonals.
            let [across, up] = [0.92388, 0.38268];
            let distance = |at: usize| at as f32 * WIDEST / FAR as f32;
            let mut strengths = Box::new([0.0; FAR + 2]);
            for (at, strength) in strengths[..FAR].iter_mut().enumerate() {
                *strength = self.drawn.read(version, distance(at) * across, distance(at) * up);
            }
            let reach = strengths.iter().rposition(|&strength| strength != 0.0).map_or(0.0, |last| distance(last + 1));
            Line { strengths, reach }
        })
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
        if (1.0 - self.hardness) * 2.0 >= SOFT * texel.size() {
            let (larger, smaller) = (self.line(at), next.map(|(next, part)| (self.line(next), part)));
            let reach = smaller.map_or(larger.reach, |(smaller, _)| smaller.reach.max(larger.reach));
            tip.reach = texel.spread().map(|spread| reach + spread);
            tip.shown = Shown::Line { larger: &larger.strengths, smaller: smaller.map(|(line, part)| (&*line.strengths, part)), places: texel.places() };
        }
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
    /// The same for a round tip, by the distance from its middle.
    Line { larger: &'a Strengths, smaller: Option<(&'a Strengths, f32)>, places: [[f32; READINGS]; 2] },
}

/// A tip for stamps on texels of one kind.
pub struct SizedTip<'a> {
    shown: Shown<'a>,
    /// Further from its middle than this it reads nothing.
    reach: [f32; 2],
    roundness: f32,
    /// Where its middle lies.
    shift: [f32; 2],
    /// Nearer to its middle than the root of this it is at its full strength.
    inside: f32,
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
            Shape::Square => SizedTip { shown: Shown::Square, reach: [1.0; 2], roundness: 1.0, shift: [0.0; 2], inside: 0.0 },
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

/// Between the numbers of a line at several places, none of them after `FAR`.
#[inline(always)]
fn along(line: &Strengths, places: &[f32; READINGS]) -> [f32; READINGS] {
    let mut found = [0.0; READINGS];
    for k in 0..READINGS {
        let before = (places[k] as usize).min(FAR);
        found[k] = line[before] + (line[before + 1] - line[before]) * (places[k] - before as f32);
    }
    found
}

#[inline(always)]
fn mixed(mut larger: [f32; READINGS], smaller: Option<([f32; READINGS], f32)>) -> f32 {
    if let Some((smaller, part)) = smaller {
        for k in 0..READINGS {
            larger[k] += (smaller[k] - larger[k]) * part;
        }
    }
    total(&larger)
}

impl SizedTip<'_> {
    /// How far to the sides, and up and down, the tip paints anything.
    pub fn reach(&self) -> [f32; 2] {
        [0, 1].map(|axis| self.reach[axis] + self.shift[axis].abs())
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
        let on_picture = || ((x + 1.0) / 2.0, (1.0 - y / self.roundness) / 2.0);
        match &self.shown {
            Shown::Square => 1.0,
            Shown::Picture(picture) => {
                let (u, v) = on_picture();
                picture.at(&[u], &[v])[0]
            }
            Shown::Shrunk { larger, smaller, places: [right, down] } => {
                let (u, v) = on_picture();
                let (u, v) = (moved(u, right), moved(v, down));
                mixed(larger.at(&u, &v), smaller.map(|(smaller, part)| (smaller.at(&u, &v), part)))
            }
            Shown::Line { larger, smaller, places: [right, up] } => {
                let mut far = [0.0; READINGS];
                for k in 0..READINGS {
                    let (x, y) = (x + right[k], y + up[k]);
                    far[k] = ((x * x + y * y).sqrt() * (FAR as f32 / WIDEST)).min(FAR as f32);
                }
                mixed(along(larger, &far), smaller.map(|(smaller, part)| (along(smaller, &far), part)))
            }
        }
    }
}

fn round(hardness: f32, thinnest_rim: f32, size: usize) -> Gray {
    let place = |at: usize| (at * 2 + 1) as f32 / size as f32 - 1.0;
    Gray::of(size, size, |x, y| {
        let (x, y) = (place(x), place(y));
        // The fading is kept in 16 bits.
        let left = (smooth_step((1.0 - (x * x + y * y).sqrt()) / FADE) * 65535.0).round() / 65535.0;
        (left / (1.0 - hardness).max(thinnest_rim)).min(1.0)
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

    #[test]
    fn round_tips_are_the_same_read_along_a_line_or_all_around() {
        for (hardness, size) in [(0.0, 0.049), (0.5, 0.024), (1.0, 0.1)] {
            let texel = Texel::upright(size);
            let round = Round::of(hardness, 1e-4, 1024);
            let (picture, shown) = (round.drawn.shown_on(&texel), round.shown_on(&texel));
            assert_eq!(matches!(shown.shown, Shown::Line { .. }), hardness < 1.0);
            for place in -60..=60 {
                let x = place as f32 / 50.0;
                // The disc itself lies a hundredth of a texel further to the right and down.
                let expected = picture.strength(x - 0.0085 * size, 0.3 + 0.01 * hardness * size);
                assert!((expected - shown.strength(x, 0.3)).abs() < 1e-3, "{hardness} at {x}");
            }
        }
    }
}
