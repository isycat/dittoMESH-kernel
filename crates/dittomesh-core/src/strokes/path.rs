//! Finds the stamps of a stroke along its path.

use super::camera::StrokeCamera;
use super::surface::{PaintSurface, SurfaceHit, TriangleHit};
use super::{SizeSpace, Stroke, StrokeBrush, TipLaying, V3, add, cross, dot, scaled, sub, unit};
use crate::steady_math::{HALF_TURN, cos, ln, sin_cos};

const MAX_STAMPS: usize = 200_000;
/// The least way between two stamps, in parts of the size of the model.
const SHORTEST_WAY: f32 = 1e-7;
/// The least way between two stamps, as a part of the usual one, so that the smallest stamps don't hold up the stroke.
const SHORTEST_STEP: f32 = 1e-3;
/// Where there is no surface or no pressure for a stamp, the next try is this much of the view further.
const RETRY: f32 = 0.05;
/// The most by which the view may change a step.
const MOST_CHANGE: f32 = 0.25;
/// Views that are more slanted than this cosine count as if they weren't: no stamp is laid along them, and no step gets longer.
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
    pub(crate) fn axes(&self) -> [V3; 3] {
        match self {
            Self::Model { camera, .. } => [camera.right, camera.up, camera.back],
            Self::Texture { .. } => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// The way from one place of the view to another, flat to the screen.
    fn direction(&self, from: ViewPoint, to: ViewPoint) -> V3 {
        let [right, up, _] = self.axes();
        add(scaled(right, to[0] - from[0]), scaled(up, to[1] - from[1]))
    }

    fn hit(&self, x: f32, y: f32) -> Option<SurfaceHit> {
        match self {
            Self::Model { surface, camera } => camera.hit(surface, x, y),
            Self::Texture { .. } => Some(SurfaceHit { position: [x, y, 0.0], normal: [0.0, 0.0, 1.0], uv: [x, y], texture_scale: 1.0 }),
        }
    }

    /// The triangle that lies behind a place of the view, with a `guess` which one that is.
    pub(crate) fn first_met(&self, [x, y]: [f32; 2], guess: Option<usize>) -> Option<TriangleHit> {
        let Self::Model { surface, camera } = self else { return None };
        let (origin, direction) = camera.ray(x, y)?;
        surface.first_met(origin, direction, guess)
    }

    /// The direction from `place` to the eye.
    pub(crate) fn towards_eye(&self, place: V3) -> V3 {
        match self {
            Self::Model { camera, .. } => camera.towards_eye(place),
            Self::Texture { .. } => [0.0, 0.0, 1.0],
        }
    }

    /// Where `place` is seen, from 0 to 1 across and up. Nothing if it can't be.
    pub(crate) fn seen_at(&self, place: V3) -> Option<[f32; 2]> {
        match self {
            Self::Model { camera, .. } => camera.seen_at(place),
            Self::Texture { .. } => Some([place[0], place[1]]),
        }
    }

    /// How wide the ground is that can be seen at the depth of `place`.
    pub(crate) fn view_width_at(&self, place: V3) -> f32 {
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

    fn shortest_way(&self) -> f32 {
        match self {
            Self::Model { surface, .. } => SHORTEST_WAY * surface.radius(),
            Self::Texture { .. } => SHORTEST_WAY,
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

impl StampPose {
    /// The cosine of the angle between the stamp and a surface with the normal `of`, as it is on the tip, slanted like the places there.
    pub fn facing(&self, of: V3) -> f32 {
        let (across, along, towards) = (dot(of, self.right), dot(of, self.up), dot(of, self.normal));
        let length = (across * across + along * along + towards * towards).sqrt();
        if length > 0.0 { towards / length } else { 1.0 }
    }

    /// Whether [`Self::facing`] is less than `limit`, apart from rounding.
    #[inline]
    pub(super) fn faces_less_than(&self, limit: f32, of: V3) -> bool {
        let (across, along, towards) = (dot(of, self.right), dot(of, self.up), dot(of, self.normal));
        let (part, whole) = (towards * towards, limit * limit * (across * across + along * along + towards * towards));
        if limit < 0.0 { towards < 0.0 && part > whole } else { towards < 0.0 || part < whole }
    }
}

/// One stamp with its middle at `center`, on the model or, for [`TipLaying::Texture`], at a place u and v of the texture.
#[derive(Debug, Clone, Copy)]
pub struct Stamp {
    pub center: V3,
    pub pose: StampPose,
    pub radius: f32,
    pub strength: f32,
    pub laying: TipLaying,
    /// The brush's slack in depth, in half widths of the stamp.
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
    /// Where in the view the last stamp is. Nothing at the start, and after a try that set no stamp.
    last_seen: Option<ViewPoint>,
    foot: Foot,
    stamp: F,
}

/// Where the way to the next stamp begins: at the last stamp, or behind the last corner of the path after it. That corner lies on the plane
/// of the stamp too, and not on the surface.
#[derive(Clone, Copy)]
struct Foot {
    place: V3,
    /// Of the plane that touches the model at the last stamp.
    normal: V3,
}

impl Foot {
    fn at(hit: &SurfaceHit) -> Self {
        Self { place: hit.position, normal: hit.normal }
    }
}

/// Gives `stamp` the stamps of a stroke, in order.
pub fn stamps_of(ground: &Ground, brush: &StrokeBrush, stroke: &Stroke, stamp: impl FnMut(Stamp)) {
    let mut pressure: Vec<[f32; 2]> = stroke.pressure.iter().copied().filter(|moment| moment.iter().all(|n| n.is_finite())).collect();
    pressure.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let random = SteadyRandom::new(stroke.seed);
    let foot = Foot { place: [0.0; 3], normal: [0.0; 3] };
    let mut walker = Walker { ground, brush, pressure, random, stamps: 0, until_next: 0.0, until_try: Some(0.0), last_step: 0.0, last_seen: None, foot, stamp };
    let points: Vec<ViewPoint> = stroke.points.iter().copied().filter(|point| point.iter().all(|n| n.is_finite())).collect();
    let mut last: Option<Leg> = None;
    for pair in points.windows(2).filter(|pair| distance(pair[0], pair[1]) > 0.0) {
        let mut leg = Leg::of(ground, pair[0], pair[1]);
        // Where the path turns back, the tries begin anew.
        if walker.until_try.is_some() && last.as_ref().is_some_and(|last| last.is_turned_back_by(&leg)) {
            walker.until_try = Some(RETRY);
        }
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
            let way = last.map_or([0.0; 3], |leg| leg.direction);
            walker.place(&hit, way, walker.ahead_at(end, way), end[2]);
        }
    }
}

/// The straight way in the view from one point of the path to the next.
struct Leg {
    from: ViewPoint,
    to: ViewPoint,
    direction: V3,
    /// How far the leg goes, counted across or up the view, whichever is more.
    in_view: f32,
    /// Where on the leg the stroke has got to, from 0 to 1.
    part: f32,
}

impl Leg {
    fn of(ground: &Ground, from: ViewPoint, to: ViewPoint) -> Self {
        let in_view = (to[0] - from[0]).abs().max((to[1] - from[1]).abs());
        Self { from, to, direction: ground.direction(from, to), in_view, part: 0.0 }
    }

    fn is_turned_back_by(&self, next: &Self) -> bool {
        let [one, other] = [self, next].map(|leg| [leg.to[0] - leg.from[0], leg.to[1] - leg.from[1]]);
        one[0] * other[0] + one[1] * other[1] < 0.0
    }

    /// Goes to the next stamp, or to the next try for one. False if that is after this leg.
    fn go_on<F>(&mut self, walker: &mut Walker<F>) -> bool {
        match walker.until_try {
            Some(left) => self.skip(walker, left),
            None => self.step(walker),
        }
    }

    fn skip<F>(&mut self, walker: &mut Walker<F>, left: f32) -> bool {
        let next = self.part + left / self.in_view;
        if next > 1.0 {
            walker.until_try = Some(left - (1.0 - self.part) * self.in_view);
            return false;
        }
        self.part = next;
        true
    }

    /// Painting programs step along the plane that touches the surface at the last stamp, and take what is seen behind the place where
    /// that ends.
    fn step<F>(&mut self, walker: &mut Walker<F>) -> bool {
        let (ground, foot) = (walker.ground, walker.foot);
        let way = self.way_from(ground, foot);
        let next = add(foot.place, scaled(way, walker.until_next));
        let reached = self.part_at(ground, next).max(self.part);
        if reached <= 1.0 {
            self.part = reached;
            return true;
        }
        // Things further away look smaller, so the end of the leg isn't at the same part of the way on the plane as in the view.
        let before = (1.0 - self.part) * ground.view_width_at(foot.place);
        let after = (reached - 1.0) * ground.view_width_at(next);
        let done = if before + after > 0.0 { before / (before + after) } else { 1.0 };
        walker.foot.place = add(foot.place, scaled(way, walker.until_next * done));
        walker.until_next *= 1.0 - done;
        false
    }

    /// The direction of the leg along the plane at `from`.
    fn way_from(&self, ground: &Ground, from: Foot) -> V3 {
        let eye = ground.towards_eye(from.place);
        unit(sub(self.direction, scaled(eye, dot(self.direction, from.normal) / dot(eye, from.normal).max(LEAST_ALONG))))
    }

    /// Where on the leg `place` is seen.
    fn part_at(&self, ground: &Ground, place: V3) -> f32 {
        let Some([x, y]) = ground.seen_at(place) else { return self.part };
        let (across, up) = (self.to[0] - self.from[0], self.to[1] - self.from[1]);
        ((x - self.from[0]) * across + (y - self.from[1]) * up) / (across * across + up * up)
    }

    fn try_at<F: FnMut(Stamp)>(&mut self, walker: &mut Walker<F>) {
        let ground = walker.ground;
        let point @ [x, y, time] = towards(self.from, self.to, self.part);
        let ahead = walker.ahead_at(point, self.direction);
        walker.until_try = Some(RETRY);
        walker.last_seen = None;
        let Some(hit) = ground.hit(x, y) else { return };
        let here = Foot::at(&hit);
        let way = self.way_from(ground, here);
        let Some(step) = walker.place(&hit, way, ahead, time) else { return };
        walker.last_seen = Some(point);
        walker.foot = here;
        walker.until_try = None;
        walker.until_next = ground.step_as_seen(here.place, way, step);
        walker.last_step = walker.until_next;
    }
}

impl<F: FnMut(Stamp)> Walker<'_, F> {
    /// Where the stroke is heading at `point`, as the artist sees it: away from the last stamp. Recorded points stand so close together
    /// that a single leg zigzags, so only a stamp without one before it takes the direction of its own `leg`.
    fn ahead_at(&self, point: ViewPoint, leg: V3) -> V3 {
        self.last_seen.filter(|&last| distance(last, point) > 0.0).map_or(leg, |last| self.ground.direction(last, point))
    }

    /// Sets a stamp at `hit`, from where the stroke goes along `way` on the surface and `ahead` in the view, and tells how far away the
    /// next one is. Nothing if there is no pressure for one.
    fn place(&mut self, hit: &SurfaceHit, way: V3, ahead: V3, time: f32) -> Option<f32> {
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
        let upright = self.pose_at(hit, ahead);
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
        Some((width * brush.spacing).max(full * brush.spacing * SHORTEST_STEP).max(self.ground.shortest_way()))
    }

    fn stamp_at(&self, hit: &SurfaceHit, center: V3, pose: StampPose, radius: f32, strength: f32) -> Option<Stamp> {
        if self.ground.is_texture() {
            return Some(Stamp { center, pose, radius, strength, laying: TipLaying::Texture, slack: 0.0 });
        }
        if self.brush.laying != TipLaying::Texture {
            let pose = if self.brush.laying == TipLaying::View { along_view(pose, self.ground.towards_eye(hit.position)) } else { pose };
            return Some(Stamp { center, pose, radius, strength, laying: self.brush.laying, slack: self.brush.depth_slack / radius });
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
            slack: 0.0,
        })
    }

    /// How the tip lies before it is turned by the brush's own angle: with its right along the view's, or with its top ahead on
    /// the path.
    fn pose_at(&self, hit: &SurfaceHit, ahead: V3) -> StampPose {
        let [view_right, _, back] = self.ground.axes();
        let normal = if matches!(self.brush.laying, TipLaying::View | TipLaying::Texture) { back } else { hit.normal };
        // On the other side of a mirrored stroke the tip is mirrored too.
        let side = if matches!(self.ground, Ground::Model { camera, .. } if camera.is_mirrored) { -1.0 } else { 1.0 };
        let top = if self.brush.follows_path { flat(ahead, normal) } else { [0.0; 3] };
        if top != [0.0; 3] {
            return StampPose { normal, right: scaled(cross(top, normal), side), up: top };
        }
        let level = flat(view_right, normal);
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
        if brush.position_jitter == 0.0 {
            // Preserve the exact RNG state advancement without computing Box-Muller `ln`/`sqrt`/`cos`.
            let _ = self.random.next();
            if brush.jitters_nearby {
                let _ = self.random.next();
            }
            let _ = self.random.next();
            return [0.0; 3];
        }
        let distance = if brush.jitters_nearby { self.random.next_normal() * NEARBY } else { self.random.next_to_both_sides() };
        let angle = self.random.next() * HALF_TURN;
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
