//! Strokes that a paint layer or a mask keeps, so that they can be changed and painted again.
//!
//! A stroke is where the pen went in a view of the model or on the flat texture, not where the paint landed. Painting it
//! casts that path onto the model again, sets the stamps of the brush along it and lays them out through the UVs. The same
//! strokes on the same model give the same bits on every platform.

mod camera;
mod gray;
mod path;
mod stamper;
mod surface;
mod texel;
mod tip;

pub use camera::StrokeCamera;
pub use path::{Stamp, StampPose, Ground, stamps_of};
pub use stamper::{Footprint, Landing, Meeting, Owned, RowShare, Sampler, Stamper, TileAmounts, meetings_of};
pub use surface::PaintSurface;
pub use tip::{SizedTip, TipShape, harden};

use std::sync::Arc;

use crate::material_layers::LayerPlane;

pub(crate) type V3 = [f32; 3];

pub(crate) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scaled(a: V3, by: f32) -> V3 {
    [a[0] * by, a[1] * by, a[2] * by]
}

pub(crate) fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}

/// As long as 1, or zero if there is no direction.
#[inline]
pub(crate) fn unit(a: V3) -> V3 {
    let length = length(a);
    if length > 1e-8 {
        let inv = 1.0 / length;
        [a[0] * inv, a[1] * inv, a[2] * inv]
    } else {
        [0.0; 3]
    }
}

/// How a picture stores its numbers.
#[derive(Debug, Clone, PartialEq)]
pub enum StoredValues {
    Bits8(Vec<u8>),
    Bits16(Vec<u16>),
    Float(Vec<f32>),
}

/// A picture that a tip or a paint shows, with the top row first. With 2 or 4 components the last one is the opacity.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokePicture {
    pub width: u32,
    pub height: u32,
    pub components: u32,
    /// Colors are in sRGB instead of linear light.
    pub srgb: bool,
    pub values: StoredValues,
}

impl StrokePicture {
    pub fn is_whole(&self) -> bool {
        let count = match &self.values {
            StoredValues::Bits8(values) => values.len(),
            StoredValues::Bits16(values) => values.len(),
            StoredValues::Float(values) => values.len(),
        };
        let wanted = u64::from(self.width) * u64::from(self.height) * u64::from(self.components);
        self.width > 0 && self.height > 0 && (1..=4).contains(&self.components) && count as u64 == wanted
    }

    pub(crate) fn bytes(&self) -> usize {
        match &self.values {
            StoredValues::Bits8(values) => values.len(),
            StoredValues::Bits16(values) => values.len() * 2,
            StoredValues::Float(values) => values.len() * 4,
        }
    }

    pub(crate) fn colors(&self) -> usize {
        if self.components.is_multiple_of(2) { self.components as usize - 1 } else { self.components as usize }
    }

    #[inline]
    pub(crate) fn value(&self, pixel: usize, component: usize) -> f32 {
        const U8_TO_F32: [f32; 256] = {
            let mut t = [0.0f32; 256];
            let mut i = 0usize;
            while i < 256 {
                t[i] = i as f32 / 255.0;
                i += 1;
            }
            t
        };
        let at = pixel * self.components as usize + component;
        match &self.values {
            StoredValues::Bits8(values) => U8_TO_F32[usize::from(values[at])],
            StoredValues::Bits16(values) => f32::from(values[at]) / 65535.0,
            StoredValues::Float(values) => values[at],
        }
    }

    pub(crate) fn opacity(&self, pixel: usize) -> f32 {
        if self.colors() < self.components as usize { self.value(pixel, self.colors()) } else { 1.0 }
    }

    /// All colors count alike, as they are stored.
    pub(crate) fn gray(&self, pixel: usize) -> f32 {
        let colors = self.colors();
        (0..colors).map(|c| self.value(pixel, c)).sum::<f32>() / colors as f32
    }
}

/// How a tip lies on the model.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TipLaying {
    /// Flat to the view.
    View = 0,
    /// Flat on the surface at its middle.
    Tangent = 1,
    /// Flat on the texture.
    Texture = 2,
    /// Along the surface as it bends.
    Wrapped = 3,
}

/// What the size of a brush is measured by.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeSpace {
    /// A part of the height of the view.
    View = 0,
    /// A length on the model.
    Model = 1,
    /// A part of the side of the texture.
    Texture = 2,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BrushTip {
    /// A disc that fades out towards its edge, the less so the nearer the hardness is to 1, but never within less than
    /// `thinnest_rim`. It is read from a picture `size` pixels wide, which shows at its rim.
    Round { hardness: f32, thinnest_rim: f32, size: u32 },
    /// The whole square, as for stamping a picture.
    Square,
    /// How bright a picture is. A roundness below 1 squeezes its height.
    Picture { picture: Arc<StrokePicture>, hardness: f32, roundness: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct StrokeBrush {
    pub tip: BrushTip,
    /// From edge to edge, in the measure that `size_space` says.
    pub size: f32,
    pub size_space: SizeSpace,
    pub laying: TipLaying,
    /// How strongly one stamp paints.
    pub flow: f32,
    /// The way from one stamp to the next, as a part of the first one's size.
    pub spacing: f32,
    /// In radians.
    pub rotation: f32,
    /// Whether the top of the tip points ahead on the path.
    pub follows_path: bool,
    /// The angle in radians around which the brush stops to paint surfaces that face away from it, or nothing if it paints all.
    pub culling: Option<f32>,
    /// The part of the size and of the flow that is left without any pressure.
    pub least_size: f32,
    pub least_flow: f32,
    /// How much less deep than they are places count, as a length on the model. It is taken 0.375 times, and once more where the surface
    /// faces the stamp, less by the cosine where it turns away.
    pub depth_slack: f32,
    pub size_jitter: f32,
    pub flow_jitter: f32,
    pub rotation_jitter: f32,
    pub position_jitter: f32,
    /// Whether most stamps stay near the path and a few go far, instead of all distances being as likely.
    pub jitters_nearby: bool,
    /// Whether stamps also move ahead and back on the path, not only to its sides.
    pub jitters_along_path: bool,
}

/// The brush fades within this much of the cosine at which it stops.
pub(crate) const CULLING_EDGE: f32 = 0.25;

/// Goes from 0 to 1 while `part` does, slowly at both ends.
pub(crate) fn smooth_step(part: f32) -> f32 {
    let limited = part.clamp(0.0, 1.0);
    limited * limited * (1.0 + 2.0 * (1.0 - limited))
}

impl BrushTip {
    /// The round tip as brushes usually have it.
    pub fn round(hardness: f32) -> Self {
        Self::Round { hardness, thinnest_rim: 1e-4, size: 1024 }
    }

    /// Whether it is surely the same tip. Pictures are not looked into.
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Picture { picture, hardness, roundness }, Self::Picture { picture: picture_b, hardness: hardness_b, roundness: roundness_b }) => {
                Arc::ptr_eq(picture, picture_b) && (hardness, roundness) == (hardness_b, roundness_b)
            }
            (Self::Picture { .. }, _) | (_, Self::Picture { .. }) => false,
            _ => self == other,
        }
    }
}

impl StrokeBrush {
    /// How much of the tip is left where `facing` is the cosine of the angle between the surface and the brush.
    #[inline]
    pub fn share_at(culling: Option<f32>, facing: f32) -> f32 {
        const INV_SPAN: f32 = 1.0 / (2.0 * CULLING_EDGE);
        culling.map_or(1.0, |stop| smooth_step((facing - stop + CULLING_EDGE) * INV_SPAN))
    }

    /// The cosine at which the brush stops.
    pub(crate) fn culling_cosine(&self) -> Option<f32> {
        self.culling.map(crate::steady_math::cos)
    }

    fn numbers(&self) -> [f32; 14] {
        let [hardness, roundness] = match &self.tip {
            BrushTip::Round { hardness, .. } => [*hardness, 1.0],
            BrushTip::Square => [1.0, 1.0],
            BrushTip::Picture { hardness, roundness, .. } => [*hardness, *roundness],
        };
        [
            hardness,
            roundness,
            self.size,
            self.flow,
            self.spacing,
            self.rotation,
            self.culling.unwrap_or(0.0),
            self.least_size,
            self.least_flow,
            self.depth_slack,
            self.size_jitter,
            self.flow_jitter,
            self.rotation_jitter,
            self.position_jitter,
        ]
    }

    pub fn is_sound(&self) -> bool {
        let unit = 0.0..=1.0;
        let parts = [self.flow, self.least_size, self.least_flow, self.size_jitter, self.flow_jitter];
        self.numbers().iter().all(|n| n.is_finite())
            && self.size >= 0.0
            && self.spacing > 0.0
            && self.position_jitter >= 0.0
            && self.depth_slack >= 0.0
            && self.numbers()[..2].iter().chain(&parts).all(|part| unit.contains(part))
            && self.numbers()[1] > 0.0
            && match &self.tip {
                BrushTip::Round { thinnest_rim, size, .. } => unit.contains(thinnest_rim) && *thinnest_rim > 0.0 && (1..=4096).contains(size),
                BrushTip::Square => true,
                BrushTip::Picture { picture, .. } => picture.is_whole(),
            }
    }
}

/// What a run of strokes paints into one plane.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokePaint {
    pub plane: LayerPlane,
    pub opacity: f32,
    pub source: PaintSource,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PaintSource {
    /// Planes with a single number take the first one.
    Color([f32; 3]),
    /// Each stamp shows the whole picture upright. Its numbers are multiplied by `gain` before `bias` is added.
    Picture { picture: Arc<StrokePicture>, gain: f32, bias: f32 },
}

/// The view a stroke was painted in. The matrices are for row vectors: a point is multiplied from the left.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeView {
    pub view: [f32; 16],
    pub projection: [f32; 16],
    /// Moves the model before it is looked at, for the second half of a stroke with symmetry.
    pub mirror: Option<[f32; 16]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stroke {
    /// Where the pen was, both from 0 to 1 with y going up, and when.
    pub points: Vec<[f32; 3]>,
    /// How hard the pen was pressed at some moments, from 0 to 1. Without any it was pressed fully.
    pub pressure: Vec<[f32; 2]>,
    /// Without one, the stroke lies on the flat texture.
    pub view: Option<StrokeView>,
    /// The jitter is the same each time for the same seed.
    pub seed: u32,
}

/// Strokes with the same brush and paint.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeRun {
    pub brush: StrokeBrush,
    /// Takes away what the group has painted so far, in the planes of `paints`, or in all of them without any.
    pub erases: bool,
    pub opacity: f32,
    pub paints: Vec<StrokePaint>,
    pub strokes: Vec<Stroke>,
}

impl StrokeRun {
    pub fn is_sound(&self) -> bool {
        let finite = |numbers: &[f32]| numbers.iter().all(|n| n.is_finite());
        self.brush.is_sound()
            && (0.0..=1.0).contains(&self.opacity)
            && self.paints.iter().all(|paint| {
                (0.0..=1.0).contains(&paint.opacity)
                    && match &paint.source {
                        PaintSource::Color(color) => finite(color),
                        PaintSource::Picture { picture, gain, bias } => picture.is_whole() && gain.is_finite() && bias.is_finite(),
                    }
            })
    }
}
