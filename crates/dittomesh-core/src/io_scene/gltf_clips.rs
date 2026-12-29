//! The animations of a glTF file.

use std::collections::BTreeMap;

use super::clip_keys::{Between, BonePlace, KeyTimes, Mat4, clip, file_keys, posed_from_above};
use super::gltf_read::{Accessors, Nodes, Rig, numbers, transform};
use super::{Json, json_escape, mat4_identity, mat4_mul, push_bv};
use crate::rigging::{BoneKeyframe, BoneTransform, RigAction, Skeleton};

/// The values of one property of a node over time, `N` numbers each.
struct Track<const N: usize> {
    times: Vec<f64>,
    /// With curves, each key has the slope before it, its value and the slope after it.
    values: Vec<[f64; N]>,
    between: Between,
}

impl<const N: usize> Track<N> {
    fn read(sampler: &Json, data: &Accessors) -> Option<Self> {
        let index = |key: &str| sampler.get(key).and_then(Json::as_usize);
        let times: Vec<f64> = data.floats(index("input")?, 1).ok()?.into_iter().map(f64::from).collect();
        let numbers = data.floats(index("output")?, N).ok()?;
        let values: Vec<[f64; N]> = numbers.chunks_exact(N).map(|v| std::array::from_fn(|k| f64::from(v[k]))).collect();
        let between = match sampler.get("interpolation").and_then(Json::as_str) {
            Some("STEP") => Between::Jump,
            Some("CUBICSPLINE") => Between::Curved,
            _ => Between::Straight,
        };
        let each = if between == Between::Curved { 3 } else { 1 };
        let whole = !times.is_empty() && values.len() == times.len() * each && times.is_sorted() && times.iter().all(|t| t.is_finite());
        whole.then_some(Self { times, values, between })
    }

    fn value(&self, key: usize) -> [f64; N] {
        self.values[if self.between == Between::Curved { key * 3 + 1 } else { key }]
    }

    /// The value at `time`. `mix` goes straight from one to another.
    fn at(&self, time: f64, mix: impl Fn([f64; N], [f64; N], f64) -> [f64; N]) -> [f64; N] {
        let after = self.times.partition_point(|&t| t <= time);
        if after == 0 || after == self.times.len() {
            return self.value(after.saturating_sub(1));
        }
        let (from, to) = (self.value(after - 1), self.value(after));
        let length = self.times[after] - self.times[after - 1];
        let u = (time - self.times[after - 1]) / length;
        match self.between {
            Between::Jump => from,
            Between::Straight => mix(from, to, u),
            Between::Curved => {
                let (out, into) = (self.values[after * 3 - 1], self.values[after * 3]);
                let (u2, u3) = (u * u, u * u * u);
                std::array::from_fn(|k| {
                    (2.0 * u3 - 3.0 * u2 + 1.0) * from[k]
                        + length * (u3 - 2.0 * u2 + u) * out[k]
                        + (3.0 * u2 - 2.0 * u3) * to[k]
                        + length * (u3 - u2) * into[k]
                })
            }
        }
    }
}

fn straight(a: [f64; 3], b: [f64; 3], u: f64) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u)
}

fn turning(a: [f64; 4], b: [f64; 4], u: f64) -> [f64; 4] {
    let dot: f64 = a.iter().zip(b).map(|(a, b)| a * b).sum();
    let b = if dot < 0.0 { b.map(|v| -v) } else { b };
    let angle = dot.abs().min(1.0).acos();
    let (from, to) = if angle < 1e-4 { (1.0 - u, u) } else { (((1.0 - u) * angle).sin() / angle.sin(), (u * angle).sin() / angle.sin()) };
    std::array::from_fn(|k| a[k] * from + b[k] * to)
}

/// What an animation changes about a node.
#[derive(Default)]
struct Moved {
    translation: Option<Track<3>>,
    rotation: Option<Track<4>>,
    scale: Option<Track<3>>,
}

impl Moved {
    fn note_times(&self, times: &mut KeyTimes) {
        let tracks = [
            self.translation.as_ref().map(|t| (&t.times, t.between)),
            self.rotation.as_ref().map(|t| (&t.times, t.between)),
            self.scale.as_ref().map(|t| (&t.times, t.between)),
        ];
        for (own, between) in tracks.into_iter().flatten() {
            times.add(own, |_| between);
        }
    }

    fn matrix(&self, node: &Json, time: f64) -> Mat4 {
        let t = self.translation.as_ref().map_or_else(|| numbers(node, "translation", [0.0; 3]), |t| t.at(time, straight));
        let r = self.rotation.as_ref().map_or_else(|| numbers(node, "rotation", [0.0, 0.0, 0.0, 1.0]), |r| r.at(time, turning));
        let s = self.scale.as_ref().map_or_else(|| numbers(node, "scale", [1.0; 3]), |s| s.at(time, straight));
        let length = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        transform(t, if length > 0.0 { r.map(|v| v / length) } else { [0.0, 0.0, 0.0, 1.0] }, s)
    }
}

/// The animations of a file, as far as they move the bones.
pub(super) fn read(root: &Json, nodes: &Nodes, rig: &Rig, data: &Accessors) -> Vec<RigAction> {
    let list = |of: &Json, key: &str| of.get(key).and_then(Json::as_arr).map(<[Json]>::to_vec).unwrap_or_default();
    let bones: Vec<(usize, Vec<usize>, BonePlace)> = rig
        .bone_of_node
        .iter()
        .filter_map(|(&node, &bone)| {
            let above = nodes.above(node).find(|n| rig.bone_of_node.contains_key(n));
            // The nodes from the bone above down to this one.
            let mut way: Vec<usize> = std::iter::once(node).chain(nodes.above(node)).take_while(|&n| Some(n) != above).collect();
            way.reverse();
            let from = above.map_or_else(mat4_identity, |n| nodes.world[n]);
            Some((node, way, BonePlace::new(&rig.skeleton, bone, &from, &nodes.world[node])?))
        })
        .collect();
    let read = |(index, animation): (usize, &Json)| {
        let samplers = list(animation, "samplers");
        let mut moved: BTreeMap<usize, Moved> = BTreeMap::new();
        for channel in &list(animation, "channels") {
            let Some(sampler) = channel.get("sampler").and_then(Json::as_usize).and_then(|s| samplers.get(s)) else { continue };
            let Some(target) = channel.get("target") else { continue };
            let Some(node) = target.get("node").and_then(Json::as_usize) else { continue };
            let own = moved.entry(node).or_default();
            match target.get("path").and_then(Json::as_str) {
                Some("translation") => own.translation = Track::read(sampler, data),
                Some("rotation") => own.rotation = Track::read(sampler, data),
                Some("scale") => own.scale = Track::read(sampler, data),
                _ => {}
            }
        }
        let mut keys: Vec<BoneKeyframe> = Vec::new();
        for (_, way, place) in &bones {
            let mut times = KeyTimes::default();
            way.iter().filter_map(|n| moved.get(n)).for_each(|m| m.note_times(&mut times));
            let local = |time: f64| {
                way.iter().fold(mat4_identity(), |m, n| {
                    let own = moved.get(n).map_or_else(|| nodes.local(*n), |moved| moved.matrix(&nodes.nodes[*n], time));
                    mat4_mul(&m, &own)
                })
            };
            keys.extend(place.keys(times.finish(), local));
        }
        clip(animation.get("name").and_then(Json::as_str).unwrap_or(""), index, keys)
    };
    list(root, "animations").iter().enumerate().filter_map(read).collect()
}

fn list_of(values: &[f32]) -> String {
    values.iter().map(f32::to_string).collect::<Vec<_>>().join(",")
}

/// The place of a bone's node as the bone is posed.
pub(super) fn node_place(skeleton: &Skeleton, bone: usize) -> String {
    let BoneTransform { translation, rotation, scale } = posed_from_above(skeleton, bone);
    let size = if scale == [1.0; 3] { String::new() } else { format!(",\"scale\":[{}]", list_of(&scale)) };
    format!("\"translation\":[{}],\"rotation\":[{}]{size}", list_of(&translation), list_of(&rotation))
}

/// Writes the clips as the `animations` of a file, whose bones start at node `first`.
pub(super) fn write(
    skeleton: &Skeleton,
    clips: &[&RigAction],
    first: usize,
    bin: &mut Vec<u8>,
    views: &mut Vec<String>,
    accessors: &mut Vec<String>,
) -> String {
    let mut number_list = |values: &[f32], kind: &str, count: usize, range: String| {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = push_bv(bin, views, &bytes, None);
        accessors.push(format!("{{\"bufferView\":{view},\"componentType\":5126,\"count\":{count},\"type\":\"{kind}\"{range}}}"));
        accessors.len() - 1
    };
    let mut animations = Vec::new();
    for clip in clips {
        let (mut channels, mut samplers) = (Vec::new(), Vec::new());
        // Players turn bones the shortest way from key to key, but some, as Blender, not at a steady speed when it is far.
        for own in file_keys(skeleton, clip, 30f32.to_radians(), false) {
            let count = own.keys.len();
            let times: Vec<f32> = own.keys.iter().map(|key| key.time.max(0.0)).collect();
            let input = number_list(&times, "SCALAR", count, format!(",\"min\":[{}],\"max\":[{}]", times[0], times[count - 1]));
            let stays = posed_from_above(skeleton, own.bone);
            let mut add = |path: &str, kind: &str, values: Vec<f32>| {
                let output = number_list(&values, kind, count, String::new());
                let how = if own.jumps { "STEP" } else { "LINEAR" };
                channels.push(format!("{{\"sampler\":{},\"target\":{{\"node\":{},\"path\":\"{path}\"}}}}", samplers.len(), first + own.bone));
                samplers.push(format!("{{\"input\":{input},\"interpolation\":\"{how}\",\"output\":{output}}}"));
            };
            add("rotation", "VEC4", own.keys.iter().flat_map(|key| key.place.rotation).collect());
            if own.keys.iter().any(|key| key.place.translation != stays.translation) {
                add("translation", "VEC3", own.keys.iter().flat_map(|key| key.place.translation).collect());
            }
            if own.keys.iter().any(|key| key.place.scale != stays.scale) {
                add("scale", "VEC3", own.keys.iter().flat_map(|key| key.place.scale).collect());
            }
        }
        if !channels.is_empty() {
            let (name, channels, samplers) = (json_escape(&clip.name), channels.join(","), samplers.join(","));
            animations.push(format!("{{\"name\":\"{name}\",\"channels\":[{channels}],\"samplers\":[{samplers}]}}"));
        }
    }
    if animations.is_empty() { String::new() } else { format!(",\"animations\":[{}]", animations.join(",")) }
}
