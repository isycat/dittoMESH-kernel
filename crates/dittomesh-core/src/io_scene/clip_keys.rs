//! What the readers and writers of clips have in common: how the places of a file's nodes become poses of bones, and when
//! a clip needs a key.

use std::collections::BTreeMap;

use super::{mat4_det3, mat4_inverse, mat4_mul};
use crate::rigging::{BoneKeyframe, BoneTransform, KeyframeInterp, RigAction, Skeleton, quat_slerp};

pub(super) type Mat4 = [f64; 16];

/// A jump between two keys is a straight way that takes this many seconds. Blender takes keys for one that are closer than
/// a hundredth of a frame.
const JUMP: f64 = 1e-3;
/// Keys closer than this are one.
const TOGETHER: f64 = 2e-5;
/// Curves are followed at this many keys a second, where the file's own keys are further apart than `CLOSE` seconds.
const RATE: f64 = 60.0;
const CLOSE: f64 = 0.05;
/// The most keys that stand for one stretch of a curve.
const MOST: f64 = 4096.0;

/// How a value goes from one key to the next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Between {
    Jump,
    Straight,
    Curved,
}

/// Collects the moments at which a bone needs keys, so that straight lines between them show what the file does.
#[derive(Default)]
pub(super) struct KeyTimes {
    times: Vec<f64>,
    jumps: Vec<f64>,
    smooth: bool,
}

impl KeyTimes {
    /// Adds the keys of one value. `between` tells how it goes on after a key.
    pub(super) fn add(&mut self, times: &[f64], between: impl Fn(usize) -> Between) {
        self.times.extend(times);
        for (i, pair) in times.windows(2).enumerate() {
            let way = between(i);
            self.smooth |= way != Between::Jump;
            let length = pair[1] - pair[0];
            if way == Between::Jump && length > 2.0 * JUMP {
                self.jumps.push(pair[1] - JUMP);
            } else if way == Between::Curved && length > CLOSE {
                let parts = (length * RATE).ceil().min(MOST) as usize;
                self.times.extend((1..parts).map(|k| pair[0] + length * k as f64 / parts as f64));
            }
        }
    }

    /// The moments in order, and how to go from one to the next.
    pub(super) fn finish(mut self) -> (Vec<f64>, KeyframeInterp) {
        let interp = if self.smooth || self.jumps.is_empty() { KeyframeInterp::Linear } else { KeyframeInterp::Step };
        if self.smooth {
            self.times.append(&mut self.jumps);
        }
        self.times.retain(|t| t.is_finite());
        self.times.sort_by(f64::total_cmp);
        self.times.dedup_by(|later, kept| *later - *kept < TOGETHER);
        (self.times, interp)
    }
}

pub(super) fn matrix_of(place: &BoneTransform) -> Mat4 {
    let m = place.to_mat3x4().to_floats().map(f64::from);
    [m[0], m[4], m[8], 0.0, m[1], m[5], m[9], 0.0, m[2], m[6], m[10], 0.0, m[3], m[7], m[11], 1.0]
}

/// The turn that a matrix makes, whose columns are square to each other and of length one.
fn turn_of([x, y, z]: [[f64; 3]; 3]) -> [f32; 4] {
    let trace = x[0] + y[1] + z[2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, 0.25 * s]
    } else if x[0] > y[1] && x[0] > z[2] {
        let s = (1.0 + x[0] - y[1] - z[2]).sqrt() * 2.0;
        [0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s]
    } else if y[1] > z[2] {
        let s = (1.0 + y[1] - x[0] - z[2]).sqrt() * 2.0;
        [(y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s, (z[0] - x[2]) / s]
    } else {
        let s = (1.0 + z[2] - x[0] - y[1]).sqrt() * 2.0;
        [(z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s, (x[1] - y[0]) / s]
    };
    q.map(|v| v as f32)
}

/// Place, turn and size of a matrix. A skewed one keeps the direction of its Y axis, which is that of a bone.
fn parts_of(m: &Mat4) -> Option<BoneTransform> {
    let column = |c: usize| [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let unit = |v: [f64; 3]| {
        let length = dot(v, v).sqrt();
        (length > 1e-12).then(|| v.map(|c| c / length))
    };
    let size = [0, 1, 2].map(|c| dot(column(c), column(c)).sqrt());
    let side = if mat4_det3(m) < 0.0 { -1.0 } else { 1.0 };
    let y = unit(column(1))?;
    let x = column(0).map(|v| v * side);
    let along = dot(x, y);
    let x = unit(std::array::from_fn(|k| x[k] - y[k] * along))?;
    let place = BoneTransform {
        translation: [m[12], m[13], m[14]].map(|v| v as f32),
        rotation: turn_of([x, y, cross(x, y)]),
        scale: [size[0] * side, size[1], size[2]].map(|v| v as f32),
    };
    let finite = place.translation.iter().chain(&place.rotation).chain(&place.scale).all(|v| v.is_finite());
    finite.then_some(place)
}

/// How the place of a file's node, seen from that of the bone above it, becomes the pose of a bone.
pub(super) struct BonePlace {
    bone: u16,
    before: Mat4,
    after: Mat4,
}

impl BonePlace {
    /// `own` is the place of the node when the mesh is at rest, and `above` that of the node of the bone above it.
    pub(super) fn new(skeleton: &Skeleton, bone: u16, above: &Mat4, own: &Mat4) -> Option<Self> {
        let rest = matrix_of(&skeleton.bones.get(usize::from(bone))?.rest_transform());
        Some(Self { bone, before: mat4_mul(&mat4_inverse(&rest)?, above), after: mat4_mul(&mat4_inverse(own)?, &rest) })
    }

    /// The keys at `times`, where `local` tells the place of the node seen from that of the bone above.
    pub(super) fn keys(&self, (times, interp): (Vec<f64>, KeyframeInterp), local: impl Fn(f64) -> Mat4) -> Vec<BoneKeyframe> {
        let mut size = [1.0; 3];
        let mut turn = [0.0, 0.0, 0.0, 1.0];
        let mut keys: Vec<BoneKeyframe> = Vec::with_capacity(times.len());
        for time in times {
            let m = mat4_mul(&mat4_mul(&self.before, &local(time)), &self.after);
            // A bone of no size has no direction, so it keeps the last one.
            let place = parts_of(&m).unwrap_or(BoneTransform {
                translation: [m[12], m[13], m[14]].map(|v| if v.is_finite() { v as f32 } else { 0.0 }),
                rotation: turn,
                scale: [0.0; 3],
            });
            let same_side: f32 = turn.iter().zip(place.rotation).map(|(a, b)| a * b).sum();
            turn = if same_side < 0.0 { place.rotation.map(|v| -v) } else { place.rotation };
            size = std::array::from_fn(|k| if (place.scale[k] - size[k]).abs() < 1e-6 { size[k] } else { place.scale[k] });
            keys.push(BoneKeyframe { time: time as f32, bone_id: self.bone, location: place.translation, rotation: turn, scale: size, interp });
        }
        without_repeats(keys)
    }
}

/// Leaves out the keys between others that show the same.
fn without_repeats(keys: Vec<BoneKeyframe>) -> Vec<BoneKeyframe> {
    let same = |a: &BoneKeyframe, b: &BoneKeyframe| {
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-7);
        near(&a.location, &b.location) && near(&a.rotation, &b.rotation) && near(&a.scale, &b.scale)
    };
    let needed: Vec<bool> = (0..keys.len())
        .map(|i| i == 0 || i + 1 == keys.len() || !same(&keys[i - 1], &keys[i]) || !same(&keys[i], &keys[i + 1]))
        .collect();
    keys.into_iter().zip(needed).filter_map(|(key, needed)| needed.then_some(key)).collect()
}

/// A clip from its keys. None if it moves no bone.
pub(super) fn clip(name: &str, index: usize, keys: Vec<BoneKeyframe>) -> Option<RigAction> {
    let name = if name.trim().is_empty() { format!("Animation {}", index + 1) } else { name.to_string() };
    (!keys.is_empty()).then(|| crate::clips::in_order(name, keys))
}

/// One moment of a bone in a file, seen from the bone above it.
pub(super) struct FileKey {
    pub(super) time: f32,
    pub(super) place: BoneTransform,
}

/// The keys of a bone for a file.
pub(super) struct FileKeys {
    pub(super) bone: usize,
    /// Whether values jump from key to key. Otherwise they go straight.
    pub(super) jumps: bool,
    pub(super) keys: Vec<FileKey>,
}

/// Where a bone rests, seen from the one above it.
fn rest_from_above(skeleton: &Skeleton, bone: usize) -> BoneTransform {
    let rest = skeleton.bones[bone].rest_transform();
    match skeleton.bones[bone].parent.and_then(|p| skeleton.bones.get(usize::from(p))) {
        Some(above) => above.rest_transform().inverse().mul(rest),
        None => rest,
    }
}

/// Where a bone is as it is posed now, seen from the one above it.
pub(super) fn posed_from_above(skeleton: &Skeleton, bone: usize) -> BoneTransform {
    let own = &skeleton.bones[bone];
    let pose = BoneTransform { translation: own.pose_location, rotation: crate::rigging::quat_norm(own.pose_rotation), scale: own.pose_scale };
    rest_from_above(skeleton, bone).mul(pose)
}

/// The keys of a clip bone by bone, as a file has them. A turn between two of them is no wider than `widest`, in radians.
/// Bones that are posed and that the clip doesn't move get one key, as programs differ in where they leave such bones.
/// With `held`, a value that jumps also has a key right before that, for programs that only know straight lines.
pub(super) fn file_keys(skeleton: &Skeleton, clip: &RigAction, widest: f32, held: bool) -> Vec<FileKeys> {
    let mut of_bone: BTreeMap<usize, Vec<&BoneKeyframe>> = BTreeMap::new();
    for key in clip.keyframes.iter().filter(|key| usize::from(key.bone_id) < skeleton.bones.len()) {
        of_bone.entry(usize::from(key.bone_id)).or_default().push(key);
    }
    let posed: Vec<(usize, BoneKeyframe)> = (0..skeleton.bones.len())
        .filter(|bone| !of_bone.is_empty() && !of_bone.contains_key(bone))
        .filter_map(|bone| {
            let own = &skeleton.bones[bone];
            let (location, rotation, scale) = (own.pose_location, crate::rigging::quat_norm(own.pose_rotation), own.pose_scale);
            let rests = location == [0.0; 3] && rotation[..3] == [0.0; 3] && scale == [1.0; 3];
            (!rests).then_some((bone, BoneKeyframe { time: 0.0, bone_id: bone as u16, location, rotation, scale, interp: KeyframeInterp::Linear }))
        })
        .collect();
    of_bone.extend(posed.iter().map(|(bone, key)| (*bone, vec![key])));
    let read = |(bone, own): (usize, Vec<&BoneKeyframe>)| {
        let jumps = own.len() > 1 && own[..own.len() - 1].iter().all(|key| key.interp == KeyframeInterp::Step);
        let rest = rest_from_above(skeleton, bone);
        let mut keys: Vec<FileKey> = Vec::with_capacity(own.len());
        let mut add = |time: f32, place: BoneTransform| {
            // The times in a file have to rise.
            if keys.last().is_none_or(|last| time > last.time) {
                keys.push(FileKey { time, place: rest.mul(place) });
            }
        };
        let place = |key: &BoneKeyframe| BoneTransform { translation: key.location, rotation: key.rotation, scale: key.scale };
        for (i, key) in own.iter().enumerate() {
            add(key.time, place(key));
            let Some(next) = own.get(i + 1).filter(|_| held || !jumps) else { continue };
            let length = next.time - key.time;
            if key.interp == KeyframeInterp::Step {
                if length > 2.0 * JUMP as f32 {
                    add(next.time - JUMP as f32, place(key));
                }
                continue;
            }
            let dot: f32 = key.rotation.iter().zip(next.rotation).map(|(a, b)| a * b).sum();
            let turn = 2.0 * dot.abs().min(1.0).acos();
            let mut parts = (turn / widest).ceil();
            if key.interp == KeyframeInterp::SmoothStep {
                parts = parts.max((length * RATE as f32).ceil());
            }
            let parts = if length > 1.0 / RATE as f32 { parts.clamp(1.0, MOST as f32) as usize } else { 1 };
            for k in 1..parts {
                let way = k as f32 / parts as f32;
                let u = if key.interp == KeyframeInterp::SmoothStep { way * way * (3.0 - 2.0 * way) } else { way };
                let mix = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u);
                add(key.time + length * way, BoneTransform {
                    translation: mix(key.location, next.location),
                    rotation: quat_slerp(key.rotation, next.rotation, u),
                    scale: mix(key.scale, next.scale),
                });
            }
        }
        FileKeys { bone, jumps, keys }
    };
    of_bone.into_iter().map(read).collect()
}
