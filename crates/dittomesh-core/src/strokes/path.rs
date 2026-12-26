//! Finds the stamps of a stroke along its path.

use super::camera::StrokeCamera;
use super::surface::{PaintSurface, SurfaceHit};
use super::{SizeSpace, Stroke, StrokeBrush, TipLaying, V3, add, cross, dot, length, scaled, sub, unit};
use crate::steady_math::{HALF_TURN, cos, ln, sin_cos};

const MAX_STAMPS: usize = 200_000;
const MAX_PIECES: usize = 256;
/// How long a straight piece of the path may be, in parts of the brush's width and of the size of the model.
const PIECE: f32 = 0.25;
const SHORTEST_PIECE: f32 = 1e-4;
/// Flat stamps are at their full strength no deeper than this, in half widths.
const DEEPEST_SLACK: f32 = 0.0093;
/// The same in parts of the view, where the stroke is beside the model.
const PIECE_OF_VIEW: f32 = 0.0125;
/// The least way between two stamps, as a part of the usual one, so that the smallest stamps don't hold up the stroke.
const SHORTEST_STEP: f32 = 1e-3;
/// Where there is no surface or no pressure for a stamp, the next try is this much of the view further.
const RETRY: f32 = 0.05;
/// The most by which the view may change a step.
const MOST_CHANGE: f32 = 0.25;
/// How well the way to a stamp must fit, as a part of it.
const WAY_TOLERANCE: f32 = 1e-4;
/// Stamps are not laid along a view that is more slanted than this cosine.
const LEAST_ALONG: f32 = 0.05;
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

    /// The direction from `place` to the eye.
    fn towards_eye(&self, place: V3) -> V3 {
        match self {
            Self::Model { camera, .. } => camera.towards_eye(place),
            Self::Texture { .. } => [0.0, 0.0, 1.0],
        }
    }

    /// How wide the ground is that can be seen at the depth of `place`.
    fn view_width_at(&self, place: V3) -> f32 {
        match self {
            Self::Model { camera, .. } => camera.height_at(place),
            Self::Texture { .. } => 1.0,
        }
    }

    /// Painting programs measure a step in two halves, each by the scale of the view where it begins. So a `step` is a little short where
    /// the surface comes nearer.
    fn step_as_seen(&self, place: V3, direction: V3, step: f32) -> f32 {
        let width = self.view_width_at(place);
        if width <= 0.0 {
            return step;
        }
        let change = (self.view_width_at(add(place, scaled(direction, step))) / width - 1.0) / 2.0;
        step * (1.0 + change.clamp(-MOST_CHANGE, MOST_CHANGE))
    }

    fn shortest_piece(&self) -> f32 {
        match self {
            Self::Model { surface, .. } => SHORTEST_PIECE * surface.radius(),
            Self::Texture { .. } => SHORTEST_PIECE,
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

/// Which way a stamp faces, and how it is turned. The way from its middle to a place, multiplied by `right` and `up`, tells where
/// that is on the tip, and by `normal` how deep. A stamp that is laid along a slanted view has them longer than 1 for that.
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
    /// How deep a flat stamp is at its full strength, in half widths of it.
    pub slack: f32,
}

/// A place in the view, both from 0 to 1, and when the stroke was there.
type ViewPoint = [f32; 3];

fn towards(from: ViewPoint, to: ViewPoint, part: f32) -> ViewPoint {
    std::array::from_fn(|k| from[k] + (to[k] - from[k]) * part)
}

fn distance(from: ViewPoint, to: ViewPoint) -> f32 {
    let (x, y) = (to[0] - from[0], to[1] - from[1]);
    (x * x + y * y).sqrt()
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

/// The tip stays flat to the screen, but comes down on the surface in the direction `towards_eye`.
fn along_view(pose: StampPose, towards_eye: V3) -> StampPose {
    let along = dot(towards_eye, pose.normal);
    if along < LEAST_ALONG {
        return pose;
    }
    let normal = scaled(pose.normal, 1.0 / along);
    let slanted = |side: V3| sub(side, scaled(normal, dot(towards_eye, side)));
    StampPose { normal, right: slanted(pose.right), up: slanted(pose.up) }
}

struct Walker<'a, F> {
    ground: &'a Ground<'a>,
    brush: &'a StrokeBrush,
    pressure: Vec<[f32; 2]>,
    random: SteadyRandom,
    stamps: usize,
    /// The way left to the next stamp, on the model.
    until_next: f32,
    /// The way left until the next try after one that set no stamp, in the view. Nothing while the stroke is under way.
    until_try: Option<f32>,
    last_step: f32,
    last_hit: Option<SurfaceHit>,
    stamp: F,
}

/// Gives `stamp` the stamps of a stroke, in order.
pub fn stamps_of(ground: &Ground, brush: &StrokeBrush, stroke: &Stroke, stamp: impl FnMut(Stamp)) {
    let mut pressure: Vec<[f32; 2]> = stroke.pressure.iter().copied().filter(|moment| moment.iter().all(|n| n.is_finite())).collect();
    pressure.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let random = SteadyRandom::new(stroke.seed);
    let mut walker =
        Walker { ground, brush, pressure, random, stamps: 0, until_next: 0.0, until_try: Some(0.0), last_step: 0.0, last_hit: None, stamp };
    let points: Vec<ViewPoint> = stroke.points.iter().copied().filter(|point| point.iter().all(|n| n.is_finite())).collect();
    let mut last = None;
    for pair in points.windows(2).filter(|pair| distance(pair[0], pair[1]) > 0.0) {
        let mut leg = Leg::of(&walker, pair[0], pair[1]);
        while walker.stamps < MAX_STAMPS && leg.go_on(&mut walker) {
            leg.try_at(&mut walker);
        }
        last = Some(leg);
    }
    let Some(&end) = points.last() else { return };
    // A single dab, or a stamp right on the end that must not get lost to rounding.
    let is_due = if walker.until_try.is_none() { walker.until_next <= walker.last_step * END_TOLERANCE } else { last.is_none() };
    if is_due && walker.stamps < MAX_STAMPS {
        if let Some(hit) = ground.hit(end[0], end[1]) {
            walker.place(&hit, last.map_or([0.0; 3], |leg| leg.direction(ground)), end[2]);
        }
    }
}

/// The straight way in the view from one point of the path to the next, in pieces that are short enough to follow the surface.
struct Leg {
    from: ViewPoint,
    to: ViewPoint,
    count: usize,
    /// What lies between the pieces, as far as it was looked for.
    hits: Vec<Option<Option<SurfaceHit>>>,
    /// How far the leg goes, counted across or up the view, whichever is more.
    in_view: f32,
    /// Where on the leg the stroke has got to, in pieces.
    piece: usize,
    part: f32,
}

impl Leg {
    fn of<F>(walker: &Walker<F>, from: ViewPoint, to: ViewPoint) -> Self {
        let count = Self::pieces(walker, from, to);
        let in_view = (to[0] - from[0]).abs().max((to[1] - from[1]).abs());
        Self { from, to, count, hits: vec![None; count + 1], in_view, piece: 0, part: 0.0 }
    }

    fn pieces<F>(walker: &Walker<F>, from: ViewPoint, to: ViewPoint) -> usize {
        if walker.ground.is_texture() {
            return 1;
        }
        let ends = walker.ground.hit(from[0], from[1]).zip(walker.ground.hit(to[0], to[1]));
        let count = ends.map_or(distance(from, to) / PIECE_OF_VIEW, |(start, end)| {
            let piece = (walker.ground.width_of(walker.brush, &start) * PIECE).max(walker.ground.shortest_piece());
            length(sub(end.position, start.position)) / piece
        });
        (count.ceil() as usize).clamp(1, MAX_PIECES)
    }

    fn direction(&self, ground: &Ground) -> V3 {
        let [right, up, _] = ground.axes();
        add(scaled(right, self.to[0] - self.from[0]), scaled(up, self.to[1] - self.from[1]))
    }

    fn point(&self, index: usize, part: f32) -> ViewPoint {
        towards(self.from, self.to, (index as f32 + part) / self.count as f32)
    }

    fn hit(&mut self, ground: &Ground, index: usize) -> Option<SurfaceHit> {
        let point = self.point(index, 0.0);
        *self.hits[index].get_or_insert_with(|| ground.hit(point[0], point[1]))
    }

    /// The places on the surface where a piece begins and ends.
    fn ends(&mut self, ground: &Ground, index: usize) -> [Option<V3>; 2] {
        [index, index + 1].map(|at| self.hit(ground, at).map(|hit| hit.position))
    }

    /// Goes to the next stamp, or to the next try for one. False if that is after this leg.
    fn go_on<F>(&mut self, walker: &mut Walker<F>) -> bool {
        match walker.until_try {
            Some(left) => self.skip(walker, left),
            None => self.follow_surface(walker),
        }
    }

    fn skip<F>(&mut self, walker: &mut Walker<F>, left: f32) -> bool {
        let count = self.count as f32;
        let now = (self.piece as f32 + self.part) / count;
        let next = now + left / self.in_view;
        if next > 1.0 {
            walker.until_try = Some(left - (1.0 - now) * self.in_view);
            return false;
        }
        let place = next * count;
        self.piece = (place as usize).min(self.count - 1);
        self.part = place - self.piece as f32;
        true
    }

    fn follow_surface<F>(&mut self, walker: &mut Walker<F>) -> bool {
        loop {
            let whole = self.length_of(walker, self.piece);
            let left = whole * (1.0 - self.part);
            if walker.until_next <= left {
                if whole > 0.0 {
                    self.part = (self.part + walker.until_next / whole).min(1.0);
                }
                return true;
            }
            walker.until_next -= left;
            if self.piece == self.count - 1 {
                return false;
            }
            self.piece += 1;
            self.part = 0.0;
        }
    }

    fn length_of<F>(&mut self, walker: &Walker<F>, index: usize) -> f32 {
        if let [Some(start), Some(end)] = self.ends(walker.ground, index) {
            return length(sub(end, start));
        }
        // Beside the model it goes on at the depth where it was.
        let width = walker.last_hit.map_or(0.0, |hit| walker.ground.view_width_at(hit.position));
        distance(self.point(index, 0.0), self.point(index + 1, 0.0)) * width
    }

    fn try_at<F: FnMut(Stamp)>(&mut self, walker: &mut Walker<F>) {
        let hit = self.hit_there(walker);
        walker.last_hit = hit.or(walker.last_hit);
        let time = self.point(self.piece, self.part)[2];
        let way = match self.ends(walker.ground, self.piece) {
            [Some(start), Some(end)] => sub(end, start),
            _ => self.direction(walker.ground),
        };
        if let Some((step, place)) = hit.and_then(|hit| walker.place(&hit, way, time).map(|step| (step, hit.position))) {
            let step = walker.ground.step_as_seen(place, unit(way), step);
            walker.until_try = None;
            walker.until_next = step;
            walker.last_step = step;
        } else {
            walker.until_try = Some(RETRY);
        }
    }

    /// What the stroke meets where it has got to.
    fn hit_there<F>(&mut self, walker: &Walker<F>) -> Option<SurfaceHit> {
        let ground = walker.ground;
        let point = self.point(self.piece, self.part);
        let hit = ground.hit(point[0], point[1])?;
        if ground.is_texture() || walker.until_try.is_some() {
            return Some(hit);
        }
        let [Some(start), Some(end)] = self.ends(ground, self.piece) else { return Some(hit) };
        // Seen at a slant, equal parts of the view aren't equal on the surface.
        let wanted = self.part * length(sub(end, start));
        let reached = length(sub(hit.position, start));
        if reached <= 0.0 || (reached - wanted).abs() <= wanted * WAY_TOLERANCE {
            return Some(hit);
        }
        let point = self.point(self.piece, (self.part * wanted / reached).min(1.0));
        // The piece may lead over an edge, where this makes it worse.
        let better = ground.hit(point[0], point[1]);
        Some(better.filter(|better| (length(sub(better.position, start)) - wanted).abs() < (reached - wanted).abs()).unwrap_or(hit))
    }
}

impl<F: FnMut(Stamp)> Walker<'_, F> {
    /// Sets a stamp at `hit`, and tells how far away the next one is. Nothing if there is no pressure for one.
    fn place(&mut self, hit: &SurfaceHit, way: V3, time: f32) -> Option<f32> {
        self.stamps += 1;
        let brush = self.brush;
        let pressed = pressure_at(&self.pressure, time);
        let full = self.ground.width_of(brush, hit);
        let size_left = brush.least_size + (1.0 - brush.least_size) * pressed;
        let flow_left = brush.least_flow + (1.0 - brush.least_flow) * pressed;
        if size_left.min(flow_left) <= 0.0 {
            return None;
        }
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
        Some((width * brush.spacing).max(full * brush.spacing * SHORTEST_STEP).max(self.ground.shortest_piece() * SHORTEST_STEP))
    }

    fn stamp_at(&self, hit: &SurfaceHit, center: V3, pose: StampPose, radius: f32, strength: f32) -> Option<Stamp> {
        if self.ground.is_texture() {
            return Some(Stamp { center, pose, radius, strength, laying: TipLaying::Texture, axis: pose.normal, slack: 0.0 });
        }
        if self.brush.laying != TipLaying::Texture {
            let pose = if self.brush.laying == TipLaying::View { along_view(pose, self.ground.towards_eye(hit.position)) } else { pose };
            return Some(Stamp { center, pose, radius, strength, laying: self.brush.laying, axis: hit.normal, slack: DEEPEST_SLACK.min(self.brush.depth_slack / radius) });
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
            slack: 0.0,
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
