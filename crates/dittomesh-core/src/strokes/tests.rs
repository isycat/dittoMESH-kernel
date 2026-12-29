//! The numbers that are expected here were measured on another painting program, and the same as in ditto3D's importer.

use super::super::path::{Ground, stamps_of};
use super::super::{BrushTip, SizeSpace, Stroke, StrokeView, cross, length};
use super::*;

const PIXELS: u32 = 256;

fn brush(tip: BrushTip) -> StrokeBrush {
    StrokeBrush {
        tip,
        size: 0.2,
        size_space: SizeSpace::Texture,
        laying: TipLaying::Wrapped,
        flow: 1.0,
        spacing: 0.2,
        rotation: 0.0,
        follows_path: false,
        culling: None,
        least_size: 1.0,
        least_flow: 1.0,
        depth_slack: 0.0016,
        size_jitter: 0.0,
        flow_jitter: 0.0,
        rotation_jitter: 0.0,
        position_jitter: 0.0,
        jitters_nearby: false,
        jitters_along_path: true,
    }
}

/// A stroke on the flat texture along the middle, with the pressure rising evenly from its first to its last number.
fn stroke(pressure: &[f32]) -> Stroke {
    let pressure = pressure.iter().enumerate().map(|(i, &value)| [i as f32, value]).collect();
    Stroke { points: vec![[0.2, 0.5, 0.0], [0.8, 0.5, 1.0]], pressure, view: None, seed: 0 }
}

fn stamps(brush: &StrokeBrush, stroke: &Stroke) -> Vec<Stamp> {
    let mut stamps = Vec::new();
    stamps_of(&Ground::Texture { scale: 2.0 }, brush, stroke, |stamp| stamps.push(stamp));
    stamps
}

/// A ball with a radius of 1. Its front, towards +z, is in the middle of the texture.
fn ball() -> PaintSurface {
    ball_of(64)
}

fn ball_of(rows: usize) -> PaintSurface {
    let place = |i: usize| ((i % (rows + 1)) as f32 / rows as f32, (i / (rows + 1)) as f32 / rows as f32);
    let position = |i: usize| {
        let (u, v) = place(i);
        let (around, up) = ((u - 0.5) * std::f32::consts::TAU, (v - 0.5) * std::f32::consts::PI);
        [up.cos() * around.sin(), up.sin(), up.cos() * around.cos()]
    };
    let corners: Vec<usize> = (0..rows * rows)
        .flat_map(|q| {
            let a = q / rows * (rows + 1) + q % rows;
            [a, a + 1, a + rows + 2, a, a + rows + 2, a + rows + 1]
        })
        .collect();
    let positions: Vec<V3> = corners.iter().map(|&i| position(i)).collect();
    let uvs = corners.iter().map(|&i| place(i).into()).collect();
    PaintSurface::new(positions.clone(), positions, uvs, vec![0; rows * rows * 2])
}

fn close(expected: f32, found: f32, by: f32) {
    assert!((expected - found).abs() <= by, "expected {expected}, found {found}");
}

fn amounts(stamper: &mut Stamper) -> Vec<f32> {
    let mut all = vec![0.0; (PIXELS * PIXELS) as usize];
    let columns = PIXELS as usize / SIDE;
    for (tile, texels) in stamper.finish() {
        for (at, &amount) in texels.amounts.iter().enumerate() {
            let (x, y) = (tile as usize % columns * SIDE + at % SIDE, tile as usize / columns * SIDE + at / SIDE);
            all[y * PIXELS as usize + x] = amount;
        }
    }
    all
}

#[test]
fn stamps_of_a_stroke_add_up() {
    let brush = StrokeBrush { spacing: 0.1, flow: 0.3, ..brush(BrushTip::round(0.0)) };
    let surface = ball();
    let owned = Owned::of(&surface, None, (PIXELS, PIXELS), (1, 1));
    let mut stamper = Stamper::new(&surface, &owned, (PIXELS, PIXELS), (1, 1), RowShare::ALL);
    let tip = TipShape::of(&brush.tip);
    stamps(&brush, &stroke(&[])).iter().for_each(|stamp| stamper.add(stamp, &tip, None, None));
    close(0.874, amounts(&mut stamper)[(PIXELS * PIXELS / 2 + PIXELS / 2) as usize], 2e-3);
}

#[test]
fn the_next_stamp_is_as_far_away_as_this_one_is_large() {
    let half = StrokeBrush { spacing: 0.5, least_size: 0.5, ..brush(BrushTip::Square) };
    let found = stamps(&half, &stroke(&[0.0, 1.0]));
    close(0.05, found[0].radius, 1e-5);
    found.windows(2).for_each(|pair| close(pair[0].radius, pair[1].center[0] - pair[0].center[0], 1e-4));
    assert!(found.last().unwrap().radius > 0.09);
}

#[test]
fn a_stroke_ends_with_a_stamp_where_its_length_is_a_whole_number_of_steps() {
    // The way is 0.6 long and a step 0.01 or 0.04, which rounding must not cut short.
    for (spacing, count) in [(0.05, 61), (0.2, 16)] {
        let found = stamps(&StrokeBrush { spacing, size: 0.2, ..brush(BrushTip::Square) }, &stroke(&[]));
        assert_eq!(found.len(), count);
        close(0.8, found[count - 1].center[0], 1e-4);
    }
}

#[test]
fn rotation_turns_clockwise() {
    let turned = StrokeBrush { rotation: std::f32::consts::FRAC_PI_2, ..brush(BrushTip::Square) };
    let pose = stamps(&turned, &stroke(&[]))[0].pose;
    close(1.0, pose.up[0], 1e-5);
    close(-1.0, pose.right[1], 1e-5);
}

#[test]
fn jitter_stays_within_its_limits_and_is_the_same_each_time() {
    let brush = StrokeBrush {
        spacing: 0.05,
        size: 0.02,
        position_jitter: 0.5,
        rotation_jitter: 0.3,
        flow_jitter: 1.0,
        size_jitter: 0.5,
        ..brush(BrushTip::Square)
    };
    let found = stamps(&brush, &stroke(&[]));
    close(0.5, found.iter().map(|stamp| stamp.strength).sum::<f32>() / found.len() as f32, 0.05);
    for stamp in &found {
        assert!((0.005..=0.01).contains(&stamp.radius) && (stamp.center[1] - 0.5).abs() <= 0.01);
        assert!(stamp.pose.up[1] >= 0.3f32.cos() - 1e-4);
    }
    assert!(found.iter().any(|stamp| (stamp.center[1] - 0.5).abs() > 0.008));
    let again = stamps(&brush, &stroke(&[]));
    assert!(found.iter().zip(&again).all(|(a, b)| a.center == b.center && a.radius == b.radius));
    let other = stamps(&brush, &Stroke { seed: 7, ..stroke(&[]) });
    assert!(found.iter().zip(&other).any(|(a, b)| a.center != b.center));
}

#[test]
fn surfaces_that_face_away_are_culled() {
    let share = |angle: f32, degrees: f32| {
        let brush = StrokeBrush { culling: Some(angle * std::f32::consts::PI), ..brush(BrushTip::Square) };
        StrokeBrush::share_at(brush.culling_cosine(), degrees.to_radians().cos())
    };
    for (degrees, value) in [(20.0, 0.996), (30.0, 0.912), (40.0, 0.676), (60.0, 0.022)] {
        close(value, share(0.25, degrees), 5e-3);
    }
    for (degrees, value) in [(80.0, 0.937), (92.0, 0.398), (100.0, 0.06)] {
        close(value, share(0.5, degrees), 5e-3);
    }
    assert_eq!(StrokeBrush::share_at(None, -1.0), 1.0);
    let straight = StampPose { normal: [0.0, 0.0, 1.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0] };
    close(0.6, straight.facing([0.8, 0.0, 0.6]), 1e-6);
    // A stamp along the view counts the angle on its slanted tip, here with the eye at 45 degrees to the side.
    let slanted = StampPose { normal: [0.0, 0.0, std::f32::consts::SQRT_2], right: [1.0, 0.0, -1.0], ..straight };
    close((2.0f32 / 3.0).sqrt(), slanted.facing([0.0, 0.0, 1.0]), 1e-6);
}

/// How strong a square stamp on the front of the ball is at some angles to the side.
fn on_ball(laying: TipLaying, radius: f32, degrees: &[f32]) -> Vec<f32> {
    let pose = StampPose { normal: [0.0, 0.0, 1.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0] };
    posed_on_ball(laying, radius, pose, degrees)
}

fn posed_on_ball(laying: TipLaying, radius: f32, pose: StampPose, degrees: &[f32]) -> Vec<f32> {
    let surface = ball();
    let owned = Owned::of(&surface, None, (PIXELS, PIXELS), (1, 1));
    let mut stamper = Stamper::new(&surface, &owned, (PIXELS, PIXELS), (1, 1), RowShare::ALL);
    let stamp = Stamp { center: [0.0, 0.0, 1.0], pose, radius, strength: 1.0, laying, slack: 0.002 };
    stamper.add(&stamp, &TipShape::of(&BrushTip::Square), None, None);
    let all = amounts(&mut stamper);
    degrees.iter().map(|d| all[(PIXELS / 2 * PIXELS) as usize + ((d / 360.0 + 0.5) * PIXELS as f32) as usize]).collect()
}

#[test]
fn flat_stamps_fade_with_depth_and_wrapped_ones_keep_their_length() {
    // As far as the surface lies behind the tip, in half widths of the tip, so much is lost.
    let found = on_ball(TipLaying::Tangent, 0.8, &[20.0, 40.0]);
    for (degrees, found) in [20.0f32, 40.0].into_iter().zip(found) {
        close(1.0093 - (1.0 - degrees.to_radians().cos()) / 0.8, found, 0.02);
    }
    assert_eq!(on_ball(TipLaying::View, 0.8, &[1.0]), [1.0]);
    // The edge was seen at 73.3 degrees, and 1.3 along the surface are 74.5.
    assert_eq!(on_ball(TipLaying::Wrapped, 1.3, &[71.0, 77.0]), [1.0, 0.0]);
    assert_eq!(on_ball(TipLaying::Wrapped, 0.8, &[40.0]), [1.0]);
}

#[test]
fn stamps_come_down_along_a_slanted_view() {
    // The eye is far to the side, so that a place behind the middle counts as further to that side.
    let slope = std::f32::consts::SQRT_2;
    let pose = StampPose { normal: [0.0, 0.0, slope], right: [1.0, 0.0, -1.0], up: [0.0, 1.0, 0.0] };
    let found = posed_on_ball(TipLaying::View, 0.5, pose, &[28.0, -28.0]);
    // At 24 degrees to the right it is 0.41 to the side and 0.09 deep, and to the left it reaches further.
    assert!(found[0] == 0.0 && found[1] > 0.5, "{found:?}");
}

/// The view of most of the measured rows, straight on.
const STRAIGHT_ON: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.285_714, 0.0, -1.70199, 1.0];

/// The stamps of a stroke from one place to another on a square.
fn row_of(from: f32, to: f32, pressure: &[f32], change: impl FnOnce(&mut StrokeBrush)) -> Vec<Stamp> {
    row_on_square(STRAIGHT_ON, &[[from, 0.0], [to, 0.0]], pressure, change)
}

fn row_on_square(view: [f32; 16], path: &[[f32; 2]], pressure: &[f32], change: impl FnOnce(&mut StrokeBrush)) -> Vec<Stamp> {
    let corners = [[-1.0f32, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let uvs = corners.map(|[x, y]| [(x + 1.0) / 2.0, (y + 1.0) / 2.0]).to_vec();
    let surface = PaintSurface::new(corners.map(|[x, y]| [x, y, 0.0]).to_vec(), vec![[0.0, 0.0, 1.0]; 6], uvs, vec![0; 2]);
    let path: Vec<V3> = path.iter().map(|&[x, y]| [x, y, 0.0]).collect();
    row_seen(&surface, view, &path, pressure, change)
}

fn row_seen(surface: &PaintSurface, view: [f32; 16], path: &[V3], pressure: &[f32], change: impl FnOnce(&mut StrokeBrush)) -> Vec<Stamp> {
    let zoom = 2.144_506_9;
    let seen = |[x, y, z]: V3| {
        let [across, up, back] = std::array::from_fn(|k| x * view[k] + y * view[4 + k] + z * view[8 + k] + view[12 + k]);
        [across, up].map(|way| (way * zoom / -back + 1.0) / 2.0)
    };
    let points = path.iter().enumerate().map(|(i, &place)| (i as f32, seen(place))).map(|(time, [x, y])| [x, y, time]).collect();
    #[rustfmt::skip]
    let projection = [
        zoom, 0.0, 0.0, 0.0, 0.0, zoom, 0.0, 0.0,
        0.0, 0.0, -1.000_628_5, -1.0, 0.0, 0.0, -0.020_791_14, 0.0,
    ];
    let view = StrokeView { view, projection, mirror: None };
    let camera = crate::strokes::StrokeCamera::of(&view, false).unwrap();
    let mut brush = StrokeBrush { size: 0.05, size_space: SizeSpace::Model, spacing: 1.1, ..brush(BrushTip::Square) };
    change(&mut brush);
    let mut stamps = Vec::new();
    let stroke = Stroke { points, view: Some(view), ..stroke(pressure) };
    stamps_of(&Ground::Model { surface, camera }, &brush, &stroke, |stamp| stamps.push(stamp));
    stamps
}

#[test]
fn steps_are_short_where_the_surface_comes_nearer() {
    #[rustfmt::skip]
    let view = [
        0.621_61, 0.0, 0.783_326_9, 0.0, 0.0, 1.0, 0.0, 0.0,
        -0.783_326_9, 0.0, 0.621_61, 0.0, 0.177_602_84, 0.0, -2.276_192_4, 1.0,
    ];
    let start = -0.642_857_1;
    let found = row_on_square(view, &[[start, 0.357_142_9], [0.071_428_6, 0.357_142_9]], &[], |brush| (brush.size, brush.spacing) = (0.03, 1.5));
    let measured = [
        0.0, 0.044818, 0.089597, 0.134289, 0.178954, 0.223696, 0.268418, 0.313071, 0.357838, 0.402496, 0.447098, 0.491823, 0.53661, 0.581385,
        0.626032, 0.670717,
    ];
    assert_eq!(measured.len(), found.len());
    // Even steps of 0.045 would be 0.0043 too far at the end.
    measured.iter().zip(&found).for_each(|(place, stamp)| close(*place, stamp.center[0] - start, 7e-4));
}

#[test]
fn steps_follow_the_plane_that_touches_a_ball() {
    let ball = ball_of(96);
    let view = |side: f32| [side, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, side, 0.0, 0.0, 0.0, -4.0, 1.0];
    let distances = |side: f32, ends: [V3; 2]| -> Vec<f32> {
        let found = row_seen(&ball, view(side), &ends, &[], |brush| (brush.size, brush.spacing) = (0.08, 1.5));
        found.windows(2).map(|pair| length(sub(pair[1].center, pair[0].center))).collect()
    };
    let alike = |expected: &[f32], found: &[f32]| {
        assert_eq!(expected.len(), found.len());
        expected.iter().zip(found).for_each(|(one, other)| close(*one, *other, 2e-3));
    };
    alike(&[0.1167, 0.1182, 0.1196, 0.1215, 0.1228], &distances(-1.0, [[0.3, 0.1, -0.9487], [-0.3, 0.1, -0.9487]]));
    let mut across = distances(1.0, [[-0.8, -0.3, 0.5196], [0.8, 0.3, 0.5196]]);
    alike(&[0.1037, 0.1083, 0.1081, 0.112, 0.1128, 0.1145, 0.116, 0.1173], &across[..8]);
    across.reverse();
    alike(&[0.1415, 0.1344, 0.1311, 0.1277, 0.1257, 0.1235, 0.1223], &across[..7]);
    // The path ends beside the ball. Close to its outline, a step on the plane is a long way on the surface.
    let outwards = distances(1.0, [[0.0, 0.2, 1.0], [1.5, 0.2, 1.0]]);
    alike(&[0.1205, 0.1225, 0.1243, 0.1265, 0.1288, 0.1322, 0.1368], &outwards[..7]);
    close(0.1477, outwards[7], 3e-3);
    // The last measured step, 0.2108 further and almost on the outline, ends just beside this ball.
    assert!((8..=9).contains(&outwards.len()));
}

#[test]
fn a_step_goes_round_a_corner_on_the_plane_of_its_stamp() {
    const EYE: V3 = [0.0, 0.0, 4.0];
    let ball = ball_of(96);
    let view = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -EYE[2], 1.0];
    let centers = |path: &[V3]| -> Vec<V3> {
        let found = row_seen(&ball, view, path, &[], |brush| (brush.size, brush.spacing) = (0.08, 1.5));
        found.iter().map(|stamp| stamp.center).collect()
    };
    // Points on a straight way make no difference.
    let straight = centers(&[[0.0, 0.2, 1.0], [0.75, 0.2, 1.0]]);
    let dense = centers(&std::array::from_fn::<V3, 51, _>(|i| [i as f32 * 0.015, 0.2, 1.0]));
    assert_eq!(straight.len(), dense.len());
    straight.iter().zip(&dense).for_each(|(&one, &other)| close(0.0, length(sub(one, other)), 1e-4));

    let corner = [0.55, 0.2, 1.0];
    let stamps = centers(&[[0.5, 0.2, 1.0], corner, [0.55, 0.8, 1.0]]);
    let (start, normal) = (stamps[0], unit(stamps[0]));
    let on_plane = |seen: V3| {
        let ray = sub(seen, EYE);
        add(EYE, scaled(ray, dot(sub(start, EYE), normal) / dot(ray, normal)))
    };
    let bend = on_plane(corner);
    let step = 0.12;
    let nearer = (EYE[2] - start[2] - unit(sub(bend, start))[2] * step) / (EYE[2] - start[2]);
    let way = length(sub(bend, start)) + length(sub(on_plane(stamps[1]), bend));
    close(step * (1.0 + (nearer - 1.0) / 2.0), way, 1e-3);
}

/// The path leaves the ball at its side in small zigzags, as a recorded one does, and comes back on a straight way below.
#[test]
fn a_tip_that_follows_its_path_lays_its_top_into_the_surface() {
    const EYE: f32 = 4.0;
    let ball = ball_of(96);
    let view = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -EYE, 1.0];
    let mut path: Vec<V3> = (0..41).map(|i| [i as f32 * 0.03, if i % 2 == 0 { 0.1 } else { 0.13 }, 1.0]).collect();
    let back = [[1.2, -0.3, 1.0], [0.0, -0.1, 1.0]];
    path.extend(back);
    let row = |follows: bool| row_seen(&ball, view, &path, &[], |brush| (brush.size, brush.spacing, brush.follows_path) = (0.08, 1.0, follows));
    let on_screen = |[x, y, z]: V3| [x / (EYE - z), y / (EYE - z), 0.0];
    let assert_pose = |top: V3, stamp: &Stamp| {
        let StampPose { normal, right, up } = stamp.pose;
        let expected = unit(sub(top, scaled(normal, dot(top, normal))));
        close(0.0, length(sub(expected, up)), 1e-2);
        close(0.0, length(sub(cross(expected, normal), right)), 1e-2);
    };
    let following = row(true);
    let again = following.iter().position(|stamp| stamp.center[1] < 0.0).unwrap();
    assert!((8..following.len() - 5).contains(&again));
    // The first stamp has only its piece of the path to go by, and so has the first one after the gap beside the ball.
    assert_pose(sub(path[1], path[0]), &following[0]);
    assert_pose(sub(back[1], back[0]), &following[again]);
    for (_, pair) in following.windows(2).enumerate().filter(|(at, _)| at + 1 != again) {
        assert_pose(unit(sub(on_screen(pair[1].center), on_screen(pair[0].center))), &pair[1]);
    }
    // Close to the outline, a way straight out goes down into the depth.
    let outwards = row_seen(&ball, view, &[[0.0, 0.0, 1.0], [1.5, 0.0, 1.0]], &[], |brush| {
        (brush.size, brush.spacing, brush.follows_path) = (0.08, 1.0, true);
    });
    assert!(outwards.last().unwrap().pose.up[2] < -0.8);

    let upright = row(false);
    assert_eq!(following.len(), upright.len());
    for (one, other) in following.iter().zip(&upright) {
        assert_eq!(one.center, other.center);
        let StampPose { normal, right, .. } = other.pose;
        close(0.0, length(sub(unit(sub([1.0, 0.0, 0.0], scaled(normal, normal[0]))), right)), 1e-3);
    }
}

#[test]
fn tries_begin_anew_where_the_path_turns_back() {
    // The square ends at -1, beside the corner of the path.
    let path = [[-0.857_143, 0.214_286], [-1.142_857, 0.178_571], [-0.857_143, 0.142_857]];
    let found = row_on_square(STRAIGHT_ON, &path, &[], |brush| (brush.size, brush.spacing) = (0.03, 1.5));
    let measured = [-0.857129, -0.901778, -0.946413, -0.991, -0.9839, -0.93926, -0.894631];
    assert_eq!(measured.len(), found.len());
    measured.iter().zip(&found).for_each(|(place, stamp)| close(*place, stamp.center[0], 5e-4));
    close(0.158692, found[4].center[1], 5e-4);
}

#[test]
fn stamps_stand_where_they_were_measured() {
    let (start, end) = (-0.928_571_4, -0.328_571_4);
    let places = |expected: &[f32], found: &[Stamp]| {
        assert!(found.len() >= expected.len());
        expected.iter().zip(found).for_each(|(place, stamp)| close(*place, stamp.center[0] - start, 2e-4));
    };
    let even = row_of(start, 0.357_142_9, &[], |brush| brush.spacing = 1.25);
    assert_eq!(even.len(), 21);
    places(&std::array::from_fn::<f32, 21, _>(|i| i as f32 * 0.0625), &even);
    // Without any pressure there is no stamp, and the next try is a part of the view further.
    let flow = row_of(start, end, &[0.0, 1.0], |brush| brush.least_flow = 0.0);
    places(&[0.07936, 0.13434, 0.18932, 0.24431], &flow);
    [0.132, 0.224, 0.316, 0.407].iter().zip(&flow).for_each(|(peak, stamp)| close(*peak, stamp.strength, 1e-3));
    let size = row_of(start, end, &[0.0, 1.0], |brush| brush.least_size = 0.0);
    places(&[0.11271, 0.12303, 0.13431, 0.14662, 0.16005, 0.17472, 0.19073, 0.2082], &size[4..]);
    // A stroke that begins beside the model tries again in the same way.
    let outside = row_of(-1.15, 0.0, &[], |brush| brush.spacing = 1.0);
    close(-1.15 + 0.05 * 2.0 * 1.5873, outside[0].center[0], 1e-3);
}

/// Looks at the front of the ball from 4 away, with a field of view of 90 degrees.
pub(super) fn front_view(mirror: Option<[f32; 16]>) -> StrokeView {
    #[rustfmt::skip]
    let view = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -4.0, 1.0];
    let (near, far) = (0.1f32, 100.0f32);
    #[rustfmt::skip]
    let projection = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, (far + near) / (near - far), -1.0, 0.0, 0.0, 2.0 * far * near / (near - far), 0.0,
    ];
    StrokeView { view, projection, mirror }
}

#[test]
fn a_stroke_in_a_view_lands_on_the_model_and_its_mirror_image_on_the_other_side() {
    let surface = ball();
    #[rustfmt::skip]
    let flip = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let view = front_view(Some(flip));
    let brush = StrokeBrush { size: 0.1, size_space: SizeSpace::Model, follows_path: true, ..brush(BrushTip::round(1.0)) };
    let stroke = Stroke { points: vec![[0.55, 0.45, 0.0], [0.6, 0.55, 1.0]], pressure: Vec::new(), view: Some(view.clone()), seed: 0 };
    let ends = |mirrored: bool| {
        let camera = crate::strokes::StrokeCamera::of(&view, mirrored).unwrap();
        assert_eq!(camera.is_mirrored, mirrored);
        let mut stamps = Vec::new();
        stamps_of(&Ground::Model { surface: &surface, camera }, &brush, &stroke, |stamp| stamps.push(stamp));
        assert!(stamps.iter().all(|stamp| (length(stamp.center) - 1.0).abs() < 2e-3), "every stamp is on the ball");
        stamps
    };
    let (one, other) = (ends(false), ends(true));
    assert_eq!(one.len(), other.len());
    for (a, b) in one.iter().zip(&other) {
        assert!(a.center[0] > 0.2);
        close(-a.center[0], b.center[0], 1e-5);
        close(a.center[1], b.center[1], 1e-5);
        for (tip, image) in [(a.pose.right, b.pose.right), (a.pose.up, b.pose.up)] {
            close(0.0, length(sub([-tip[0], tip[1], tip[2]], image)), 1e-4);
        }
    }
}

#[test]
fn no_texel_that_a_stamp_can_paint_is_left_out() {
    let surface = ball_of(24);
    let owned = Owned::of(&surface, None, (PIXELS, PIXELS), (1, 1));
    let everywhere = ([0; 2], [PIXELS as i32 - 1; 2]);
    let mut painted = 0;
    for (seed, laying) in [TipLaying::Wrapped, TipLaying::Tangent, TipLaying::View].into_iter().enumerate() {
        let brush = StrokeBrush { size_space: SizeSpace::Model, size: 0.3, spacing: 0.5, rotation: 0.4, laying, ..brush(BrushTip::round(0.0)) };
        let tip = TipShape::of(&brush.tip);
        let stroke = Stroke { points: vec![[0.42, 0.45, 0.0], [0.6, 0.57, 1.0]], pressure: Vec::new(), view: Some(front_view(None)), seed: seed as u32 };
        let camera = crate::strokes::StrokeCamera::of(&front_view(None), false).unwrap();
        stamps_of(&Ground::Model { surface: &surface, camera }, &brush, &stroke, |stamp| {
            for triangle in &owned.triangles {
                let on_tip = OnTip::of(&stamp, triangle);
                let tip = tip.shown_on(&on_tip.texel);
                let mut visited = std::collections::HashSet::new();
                triangle.each_texel(everywhere.0, everywhere.1, &on_tip.strips(tip.reach(), triangle), |_| true, |x, y, _| {
                    visited.insert((x, y));
                });
                let may_reach = [tip.reach()[0], tip.reach()[1], on_tip.deepest()].into_iter().enumerate().all(|(axis, limit)| on_tip.may_reach(axis, limit, triangle));
                triangle.each_texel(everywhere.0, everywhere.1, &[], |_| true, |x, y, _| {
                    let (tip_x, tip_y, left) = on_tip.place(x, y);
                    if left > 0.0 && tip.strength(tip_x, tip_y) > 0.0 {
                        assert!(may_reach && visited.contains(&(x, y)));
                        painted += 1;
                    }
                });
            }
        });
    }
    assert!(painted > 10_000, "{painted}");
}

#[test]
fn pictures_are_read_in_eight_places_around_the_texel() {
    // The brightness of each pixel tells its place, so that the average of the places comes out.
    let values = StoredValues::Bits8((0..64 * 64).map(|i| (i % 64 + 3 * (i / 64)) as u8).collect());
    let slope = StrokePicture { width: 64, height: 64, components: 1, srgb: false, values };
    let sampler = Sampler::of(&slope, true, 1.0, 0.0);
    let brightness = |texel: Texel| {
        let ([value, ..], alpha) = sampler.stamp(0.0, 0.0, &texel);
        close(1.0, alpha, 1e-5);
        value * 255.0
    };
    let middle = 31.5 * 4.0;
    close(middle, brightness(Texel::upright(1.01 / 32.0)), 1e-3);
    // Without the lower right corner, the average lies a 48th of a texel to the upper left.
    close(middle - 4.0 * 6.0 / 48.0, brightness(Texel::upright(6.0 / 32.0)), 1e-3);
    close(middle + 2.0 * 6.0 / 48.0, brightness(Texel { right: [0.0, 6.0 / 32.0], down: [6.0 / 32.0, 0.0] }), 1e-3);
}

/// A picture with a few small dots in it.
fn dots() -> BrushTip {
    let is_dot = |i: usize| [(20, 30), (100, 90), (64, 5)].iter().any(|&(x, y)| (i % 128).abs_diff(x) < 3 && (i / 128).abs_diff(y) < 2);
    let values = StoredValues::Bits8((0..128 * 128).map(|i| if is_dot(i) { 200 } else { 0 }).collect());
    BrushTip::Picture { picture: std::sync::Arc::new(StrokePicture { width: 128, height: 128, components: 1, srgb: false, values }), hardness: 1.0, roundness: 0.8 }
}

#[test]
fn a_tip_is_only_called_empty_where_it_paints_nothing() {
    for tip in [dots(), BrushTip::round(0.3)] {
        let tip = TipShape::of(&tip);
        for per_texel in [0.004, 0.02, 0.05, 0.3] {
            let sized = tip.shown_on(&Texel::upright(per_texel));
            let (mut empty, mut painted) = (0, 0);
            for (x, y) in (0..300 * 300).map(|i| ((i % 300) as f32 / 125.0 - 1.2, (i / 300) as f32 / 125.0 - 1.2)) {
                let is_painted = sized.strength(x, y) != 0.0;
                assert!(!(is_painted && sized.is_empty(x, y)), "{x} {y} at {per_texel}");
                empty += usize::from(sized.is_empty(x, y));
                painted += usize::from(is_painted);
            }
            assert!(empty > 0 && painted > 0, "{empty} {painted}");
        }
    }
}

#[test]
fn a_stroke_painted_in_shares_is_the_same() {
    let surface = ball_of(24);
    let owned = Owned::of(&surface, None, (PIXELS, PIXELS), (1, 1));
    for (laying, tip) in [(TipLaying::Wrapped, dots()), (TipLaying::Tangent, BrushTip::round(0.5)), (TipLaying::View, dots())] {
        let brush = StrokeBrush { size_space: SizeSpace::Model, size: 0.5, laying, ..brush(tip) };
        let stroke = Stroke { points: vec![[0.42, 0.45, 0.0], [0.6, 0.57, 1.0]], pressure: Vec::new(), view: Some(front_view(None)), seed: 1 };
        let camera = crate::strokes::StrokeCamera::of(&front_view(None), false).unwrap();
        let (mut stamps, tip) = (Vec::new(), TipShape::of(&brush.tip));
        stamps_of(&Ground::Model { surface: &surface, camera }, &brush, &stroke, |stamp| stamps.push(stamp));
        let mut whole = Stamper::new(&surface, &owned, (PIXELS, PIXELS), (1, 1), RowShare::ALL);
        stamps.iter().for_each(|stamp| whole.add(stamp, &tip, Some(0.2), None));
        let whole = amounts(&mut whole);
        let meetings: Vec<Vec<Meeting>> = stamps.chunks(2).enumerate().map(|(k, few)| meetings_of(&owned, few, 2 * k, &tip, Some(0.2))).collect();
        let (mut together, mut painting) = (vec![0.0; whole.len()], 0);
        for at in 0..3 {
            let mut stamper = Stamper::new(&surface, &owned, (PIXELS, PIXELS), (1, 1), RowShare { at, of: 3 });
            stamper.add_met(&stamps, meetings.iter().flatten(), &tip, Some(0.2), None);
            let share = amounts(&mut stamper);
            painting += usize::from(share.iter().any(|&amount| amount > 0.0));
            together.iter_mut().zip(share).for_each(|(sum, amount)| *sum += amount);
        }
        assert!(painting > 1 && whole == together);
    }
}
