//! The shape that a brush leaves with one stamp.

use super::{BrushTip, StrokePicture, smooth_step};
use crate::steady_math::log2;

const DIAGONAL: f32 = 1.4143;
/// The round tip is at its full strength up to this distance from its edge.
const FADE: f32 = 0.8;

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
        let (left, top) = (x.floor(), y.floor());
        let value = |dx: i32, dy: i32| {
            let (x, y) = (left as i32 + dx, top as i32 + dy);
            let inside = (0..self.width as i32).contains(&x) && (0..self.height as i32).contains(&y);
            if inside { self.values[y as usize * self.width + x as usize] } else { 0.0 }
        };
        let upper = value(0, 0) * (left + 1.0 - x) + value(1, 0) * (x - left);
        let lower = value(0, 1) * (left + 1.0 - x) + value(1, 1) * (x - left);
        upper * (top + 1.0 - y) + lower * (y - top)
    }
}

enum Shape {
    Round(Gray),
    Square,
    /// The picture, and smaller versions of it, each half as large as the one before.
    Picture { sizes: Vec<Gray>, roundness: f32 },
}

/// A [`BrushTip`] ready to be stamped.
pub struct TipShape(Shape);

impl TipShape {
    pub fn of(tip: &BrushTip) -> Self {
        Self(match tip {
            &BrushTip::Round { hardness, thinnest_rim, size } => Shape::Round(round(hardness, thinnest_rim, size as usize)),
            BrushTip::Square => Shape::Square,
            BrushTip::Picture { picture, hardness, roundness } => {
                Shape::Picture { sizes: sizes_of(picture, *hardness), roundness: *roundness }
            }
        })
    }

    /// How far the tip reaches from its middle, as a part of its half width.
    pub fn reach(&self) -> f32 {
        match &self.0 {
            // The reading between the pixels goes a little over the edge.
            Shape::Round(drawn) => 1.0 + 2.0 / drawn.width as f32,
            _ => DIAGONAL,
        }
    }

    /// How strongly the tip paints at a place between -1 and 1 on both of its axes, with `y` going up. `detail` is the size of
    /// what one texel shows of it, in the same measure.
    #[inline]
    pub fn strength(&self, x: f32, y: f32, detail: f32) -> f32 {
        match &self.0 {
            Shape::Round(drawn) => drawn.at((x + 1.0) / 2.0, (1.0 - y) / 2.0),
            Shape::Square => f32::from(u8::from(x.abs() <= 1.0 && y.abs() <= 1.0)),
            Shape::Picture { sizes, roundness } => {
                let high = y / roundness;
                if x.abs() >= 1.0 || high.abs() >= 1.0 {
                    return 0.0;
                }
                let pixels = detail / 2.0 * sizes[0].width as f32;
                let size = if pixels <= 1.0 { 0 } else { ((log2(pixels) + 0.5).floor() as usize).min(sizes.len() - 1) };
                sizes[size].at((x + 1.0) / 2.0, (1.0 - high) / 2.0)
            }
        }
    }
}

fn round(hardness: f32, thinnest_rim: f32, size: usize) -> Gray {
    let place = |at: usize| (at * 2 + 1) as f32 / size as f32 - 1.0;
    let values = (0..size * size)
        .map(|at| {
            let (x, y) = (place(at % size), place(at / size));
            let left = smooth_step((1.0 - (x * x + y * y).sqrt()) / FADE);
            (left / (1.0 - hardness).max(thinnest_rim)).min(1.0)
        })
        .collect();
    Gray { width: size, height: size, values }
}

fn sizes_of(picture: &StrokePicture, hardness: f32) -> Vec<Gray> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let values = (0..width * height).map(|pixel| harden(picture.gray(pixel) * picture.opacity(pixel), hardness)).collect();
    let mut sizes = vec![Gray { width, height, values }];
    while let Some(next) = sizes[sizes.len() - 1].half() {
        sizes.push(next);
    }
    sizes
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
            assert!((soft.strength(distance, 0.0, 0.0) - value).abs() < 1e-3, "{distance}");
        }
        assert!((TipShape::of(&BrushTip::round(0.5)).strength(0.6, 0.0, 0.0) - 1.0).abs() < 2e-3);
        let hard = TipShape::of(&BrushTip::round(1.0));
        assert_eq!([hard.strength(0.0, 0.985, 0.0), hard.strength(0.0, 1.01, 0.0)], [1.0, 0.0]);
        // One version of the tip has a rim about 0.03 wide.
        let rim = TipShape::of(&BrushTip::Round { hardness: 1.0, thinnest_rim: 5e-3, size: 512 });
        assert_eq!(rim.strength(0.96, 0.0, 0.0), 1.0);
        assert!((0.2..0.6).contains(&rim.strength(0.98, 0.0, 0.0)));
    }

    #[test]
    fn small_stamps_of_a_picture_show_its_average() {
        let values = StoredValues::Float((0..64 * 64).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect());
        let picture = Arc::new(StrokePicture { width: 64, height: 64, components: 1, srgb: false, values });
        let stripes = TipShape::of(&BrushTip::Picture { picture, hardness: 0.0, roundness: 1.0 });
        assert!((stripes.strength(0.1, 0.1, 0.25) - 0.5).abs() < 1e-3);
        assert!((stripes.strength(1.0 / 64.0, 0.0, 0.0) - 1.0).abs() < 1e-3);
    }
}
