//! Finds the stamps of a stroke along its path.

use super::camera::StrokeCamera;
use super::surface::{PaintSurface, SurfaceHit};
use super::{SizeSpace, Stroke, StrokeBrush, TipLaying, V3, add, cross, dot, length, scaled, sub, unit};
use crate::steady_math::{HALF_TURN, cos, ln, sin_cos};

const MAX_STAMPS: usize = 200_000;
const MAX_PIECES: usize = 256;
/// How long a straight piece of the path may be, in parts of the brush's width and on the model.
const PIECE: f32 = 0.25;
const SHORTEST_PIECE: f32 = 1e-4;
/// The least way between two stamps, as a part of the usual one, so that the smallest stamps don't hold up the stroke.
const SHORTEST_STEP: f32 = 0.02;
/// How much of a step may be missing before the last stamp.
const END_TOLERANCE: f32 = 1e-3;
/// How far the stamps spread that mostly stay near the path.
const NEARBY: f32 = 0.68;

/// Evenly spread numbers from 0 to 1 that are the same each time for the same seed (SplitMix64).
struct SteadyRandom(u64);

impl SteadyRandom {
    const STEP: u64 = 0x9E37_79B9_7F4A_7C15;

    fn new(seed: u32) -> Self {
        Self((i64::from(seed as i32) as u64).wrapping_mul(Self::STEP).wrapping_add(1))
    }

    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(Self::STEP);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed >> 31;
        (mixed >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Spread like the errors of a measurement, mostly between -1 and 1 (Box and Muller).
    fn next_normal(&mut self) -> f32 {
        let far = (-2.0 * ln(1.0 - self.next())).sqrt();
        far * cos(2.0 * HALF_TURN * self.next())
    }

    /// From -1 to 1.
    fn next_to_both_sides(&mut self) -> f32 {
        self.next() * 2.0 - 1.0
    }
}

/// What a stroke is painted on: the model as seen through a camera, or the flat texture.
pub enum Ground<'a> {
    Model { surface: &'a PaintSurface, camera: StrokeCamera },
    /// `scale` is how long a side of the texture is on the model.
    Texture { scale: f32 },
}

impl Ground<'_> {
    fn is_texture(&self) -> bool {
        matches!(self, Self::Texture { .. })
    }

    /// Right, up and towards the artist.
    fn axes(&self) -> [V3; 3] {
        match self {
            Self::Model { camera, .. } => [camera.right, camera.up, camera.back],
            Self::Texture { .. } => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    fn hit(&self, x: f32, y: f32) -> Option<SurfaceHit> {
        match self {
            Self::Model { surface, camera } => camera.hit(surface, x, y),
            Self::Texture { .. } => Some(SurfaceHit { position: [x, y, 0.0], normal: [0.0, 0.0, 1.0], uv: [x, y], texture_scale: 1.0 }),
        }
    }

    /// The full width of a stamp, as lengths count on this ground.
    fn width_of(&self, brush: &StrokeBrush, hit: &SurfaceHit) -> f32 {
        match (self, brush.size_space) {
            (Self::Texture { scale }, SizeSpace::Model) => brush.size / scale,
            (Self::Texture { .. }, _) | (_, SizeSpace::Model) => brush.size,
            (Self::Model { camera, .. }, SizeSpace::View) => brush.size * camera.height_at(hit.position),
            (_, SizeSpace::Texture) => brush.size * hit.texture_scale,
        }
    }
}

/// Which way a stamp faces, and how it is turned.
#[derive(Debug, Clone, Copy)]
pub struct StampPose {
    pub normal: V3,
    pub right: V3,
    pub up: V3,
}

/// One stamp with its middle at `center`, on the model or, for [`TipLaying::Texture`], at a place u and v of the texture.
#[derive(Debug, Clone, Copy)]
pub struct Stamp {
    pub center: V3,
    pub pose: StampPose,
    pub radius: f32,
    pub strength: f32,
    pub laying: TipLaying,
    /// From where a brush with culling judges what faces away: the normal of the surface under its middle.
    pub axis: V3,
}

/// A place in the view, both from 0 to 1, and when the stroke was there.
type ViewPoint = [f32; 3];

fn towards(from: ViewPoint, to: ViewPoint, part: f32) -> ViewPoint {
    std::array::from_fn(|k| from[k] + (to[k] - from[k]) * part)
}

fn pressure_at(moments: &[[f32; 2]], time: f32) -> f32 {
    if moments.is_empty() {
        return 1.0;
    }
    let next = moments.partition_point(|moment| moment[0] < time);
    let [from, before] = moments[next.saturating_sub(1)];
    let [to, after] = moments[next.min(moments.len() - 1)];
    let part = if to > from { ((time - from) / (to - from)).clamp(0.0, 1.0) } else { 1.0 };
    (before + (after - before) * part).clamp(0.0, 1.0)
}

/// The part of `direction` that lies on a surface with this normal.
fn flat(direction: V3, normal: V3) -> V3 {
    unit(sub(direction, scaled(normal, dot(direction, normal))))
}

struct Walker<'a, F> {
    ground: &'a Ground<'a>,
    brush: &'a StrokeBrush,
    pressure: Vec<[f32; 2]>,
    random: SteadyRandom,
    stamps: usize,
    has_begun: bool,
    stamp: F,
}

/// Gives `stamp` the stamps of a stroke, in order.
pub fn stamps_of(ground: &Ground, brush: &StrokeBrush, stroke: &Stroke, stamp: impl FnMut(Stamp)) {
    let mut pressure: Vec<[f32; 2]> = stroke.pressure.iter().copied().filter(|moment| moment.iter().all(|n| n.is_finite())).collect();
    pressure.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut walker = Walker { ground, brush, pressure, random: SteadyRandom::new(stroke.seed), stamps: 0, has_begun: false, stamp };
    let mut run: Vec<(ViewPoint, SurfaceHit)> = Vec::new();
    let mut last: Option<ViewPoint> = None;
    for &point in stroke.points.iter().filter(|point| point.iter().all(|n| n.is_finite())) {
        let from = last.zip(run.last().map(|(_, hit)| *hit));
        let count = from.map_or(1, |(_, hit)| walker.pieces(&hit, point));
        for piece in 1..=count {
            let step = from.map_or(point, |(from, _)| if count == 1 { point } else { towards(from, point, piece as f32 / count as f32) });
            if let Some(hit) = ground.hit(step[0], step[1]) {
                run.push((step, hit));
            } else {
                // The stroke leaves the model, and starts anew where it comes back.
                walker.walk(&run);
                run.clear();
            }
        }
        last = Some(point);
    }
    walker.walk(&run);
}

impl<F: FnMut(Stamp)> Walker<'_, F> {
    /// In how many pieces the way to `next` is cut, so that they are short enough to follow the surface.
    fn pieces(&self, from: &SurfaceHit, next: ViewPoint) -> usize {
        if self.ground.is_texture() {
            return 1;
        }
        let Some(to) = self.ground.hit(next[0], next[1]) else { return 1 };
        let piece = (self.ground.width_of(self.brush, from) * PIECE).max(SHORTEST_PIECE);
        ((length(sub(to.position, from.position)) / piece).ceil() as usize).clamp(1, MAX_PIECES)
    }

    fn walk(&mut self, run: &[(ViewPoint, SurfaceHit)]) {
        let Some((point, first)) = run.first() else { return };
        let ahead = run.iter().find(|(_, hit)| hit.position != first.position).map_or([0.0; 3], |(_, hit)| sub(hit.position, first.position));
        let mut step = self.place(first, ahead, point[2]);
        let mut until_next = step;
        for (index, pair) in run.windows(2).enumerate() {
            let [(from, from_hit), (to, to_hit)] = [pair[0], pair[1]];
            let way = sub(to_hit.position, from_hit.position);
            let whole = length(way);
            let mut at = until_next;
            // A stamp that falls right on the end must not get lost to rounding.
            let spare = if index + 2 == run.len() { END_TOLERANCE } else { 0.0 };
            while at <= whole + step * spare && self.stamps < MAX_STAMPS {
                let between = towards(from, to, if whole > 0.0 { (at / whole).min(1.0) } else { 0.0 });
                let hit = self.ground.hit(between[0], between[1]).unwrap_or(to_hit);
                step = self.place(&hit, way, between[2]);
                at += step;
            }
            until_next = at - whole;
        }
    }

    /// Sets a stamp at `hit`, and tells how far away the next one is.
    fn place(&mut self, hit: &SurfaceHit, way: V3, time: f32) -> f32 {
        self.stamps += 1;
        let brush = self.brush;
        let pressed = pressure_at(&self.pressure, time);
        let full = self.ground.width_of(brush, hit);
        let size_left = brush.least_size + (1.0 - brush.least_size) * pressed;
        let flow_left = brush.least_flow + (1.0 - brush.least_flow) * pressed;
        let shortest = (full * brush.spacing * SHORTEST_STEP).max(SHORTEST_PIECE * SHORTEST_STEP);
        if !self.has_begun && size_left.min(flow_left) < brush.start {
            return shortest;
        }
        self.has_begun = true;
        let width = full * size_left * (1.0 - brush.size_jitter * self.random.next());
        let strength = brush.flow * flow_left * (1.0 - brush.flow_jitter * self.random.next());
        let (sin, cos) = sin_cos(brush.rotation + brush.rotation_jitter * self.random.next_to_both_sides());
        let upright = self.pose_at(hit, way);
        let center = add(hit.position, scaled(self.jitter_from(&upright, way), full));
        if width > 0.0 && strength > 0.0 {
            // Clockwise, as the artist sees it.
            let pose = StampPose {
                normal: upright.normal,
                right: sub(scaled(upright.right, cos), scaled(upright.up, sin)),
                up: add(scaled(upright.up, cos), scaled(upright.right, sin)),
            };
            if let Some(stamp) = self.stamp_at(hit, center, pose, width / 2.0, strength) {
                (self.stamp)(stamp);
            }
        }
        (width * brush.spacing).max(shortest)
    }

    fn stamp_at(&self, hit: &SurfaceHit, center: V3, pose: StampPose, radius: f32, strength: f32) -> Option<Stamp> {
        if self.ground.is_texture() {
            return Some(Stamp { center, pose, radius, strength, laying: TipLaying::Texture, axis: pose.normal });
        }
        if self.brush.laying != TipLaying::Texture {
            return Some(Stamp { center, pose, radius, strength, laying: self.brush.laying, axis: hit.normal });
        }
        // From the model onto the texture, where the tip stands upright.
        let scale = hit.texture_scale;
        if scale <= 0.0 {
            return None;
        }
        let [right, up, _] = self.ground.axes();
        let moved = sub(center, hit.position);
        let on_texture = |way: V3| unit([dot(way, right), dot(way, up), 0.0]);
        Some(Stamp {
            center: [hit.uv[0] + dot(moved, right) / scale, hit.uv[1] + dot(moved, up) / scale, 0.0],
            pose: StampPose { normal: [0.0, 0.0, 1.0], right: on_texture(pose.right), up: on_texture(pose.up) },
            radius: radius / scale,
            strength,
            laying: TipLaying::Texture,
            axis: [0.0, 0.0, 1.0],
        })
    }

    /// How the tip lies before it is turned by the brush's own angle: with its right along the view's, or with its top ahead on
    /// the path.
    fn pose_at(&self, hit: &SurfaceHit, way: V3) -> StampPose {
        let [view_right, _, back] = self.ground.axes();
        let normal = if matches!(self.brush.laying, TipLaying::View | TipLaying::Texture) { back } else { hit.normal };
        // On the other side of a mirrored stroke the tip is mirrored too.
        let side = if matches!(self.ground, Ground::Model { camera, .. } if camera.is_mirrored) { -1.0 } else { 1.0 };
        let ahead = if self.brush.follows_path { flat(way, back) } else { [0.0; 3] };
        let level = flat(if ahead == [0.0; 3] { view_right } else { scaled(cross(ahead, back), side) }, normal);
        let right = if level == [0.0; 3] {
            unit(cross(normal, if normal[0].abs() < 0.5 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }))
        } else {
            level
        };
        StampPose { normal, right, up: scaled(cross(normal, right), side) }
    }

    /// How far a stamp is off the path, in parts of the brush's width.
    fn jitter_from(&mut self, pose: &StampPose, way: V3) -> V3 {
        let brush = self.brush;
        let distance = if brush.jitters_nearby { self.random.next_normal() * NEARBY } else { self.random.next_to_both_sides() };
        let angle = self.random.next() * HALF_TURN;
        if brush.position_jitter == 0.0 {
            return [0.0; 3];
        }
        let across = cross(flat(way, pose.normal), pose.normal);
        let direction = if brush.jitters_along_path || across == [0.0; 3] {
            let (sin, cos) = sin_cos(angle);
            add(scaled(pose.right, cos), scaled(pose.up, sin))
        } else {
            across
        };
        scaled(direction, distance * brush.position_jitter)
    }
}
