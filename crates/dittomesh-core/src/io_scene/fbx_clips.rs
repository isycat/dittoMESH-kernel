//! The animations of an FBX file, which are curves of the angles, places and sizes of its objects.

use std::collections::BTreeMap;

use super::clip_keys::{Between, BonePlace, KeyTimes, clip, file_keys, posed_from_above};
use super::fbx_write::{integers, node, number, object, properties, property, text, word};
use super::{FbxNode, FbxProp, FbxTransform, fbx_clean_name, fbx_floats, fbx_integers, fbx_node_id, fbx_number, mat4_identity, mat4_mul};
use crate::animation::eval_cubic_bezier_segment;
use crate::det_hash::DetHashMap;
use crate::rigging::{BoneKeyframe, BoneTransform, RigAction, Skeleton};

/// The parts of a second that times are counted in.
const TICKS: f64 = 46_186_158_000.0;

const JUMP: i32 = 0x2;
const STRAIGHT: i32 = 0x4;
const CURVED: i32 = 0x8;
/// With [`JUMP`], the value of the next key holds up to it.
const NEXT_VALUE: i32 = 0x100;
const OUT_WEIGHTED: i32 = 0x0100_0000;
const INTO_WEIGHTED: i32 = 0x0200_0000;

/// One number over time.
struct Curve {
    times: Vec<f64>,
    values: Vec<f64>,
    /// How each key goes on: its flags, its slope, that at the next key, and how far both reach.
    ways: Vec<(i32, [f64; 2], [f64; 2])>,
}

impl Curve {
    fn read(object: &FbxNode) -> Option<Self> {
        let child = |name: &str| object.children.iter().find(|n| n.name == name);
        let times: Vec<f64> = fbx_floats(child("KeyTime")?)?.into_iter().map(|t| t / TICKS).collect();
        let values = fbx_floats(child("KeyValueFloat")?)?;
        if times.is_empty() || times.len() != values.len() || !times.is_sorted() || !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        let flags = child("KeyAttrFlags").and_then(fbx_integers).unwrap_or_default();
        let data = child("KeyAttrDataFloat").and_then(fbx_floats).unwrap_or_default();
        let counts = child("KeyAttrRefCount").and_then(fbx_integers).unwrap_or_default();
        let mut ways = Vec::with_capacity(times.len());
        for (i, &flags) in flags.iter().enumerate() {
            let own = data.get(i * 4..i * 4 + 4).unwrap_or(&[0.0; 4]);
            // Two whole numbers of 16 bits in the place of a float. Text files write them as one of 32 bits.
            let packed = if own[2].abs() >= 1.0 { own[2] as u32 } else { (own[2] as f32).to_bits() };
            let reach = |weighted: i32, part: u32| if flags & weighted != 0 { f64::from(part & 0xffff) / 9999.0 } else { 1.0 / 3.0 };
            let way = (flags, [own[0], own[1]], [reach(OUT_WEIGHTED, packed), reach(INTO_WEIGHTED, packed >> 16)]);
            let count = counts.get(i).map_or(1, |&c| c.max(0) as usize);
            ways.extend(std::iter::repeat_n(way, count.min(times.len() - ways.len())));
        }
        ways.resize(times.len(), ways.last().copied().unwrap_or((STRAIGHT, [0.0; 2], [0.0; 2])));
        Some(Self { times, values, ways })
    }

    fn between(&self, key: usize) -> Between {
        match self.ways[key].0 {
            flags if flags & JUMP != 0 => Between::Jump,
            flags if flags & CURVED != 0 => Between::Curved,
            _ => Between::Straight,
        }
    }

    fn at(&self, time: f64) -> f64 {
        let after = self.times.partition_point(|&t| t <= time);
        if after == 0 || after == self.times.len() {
            return self.values[after.saturating_sub(1)];
        }
        let from = after - 1;
        let (a, b) = (self.values[from], self.values[after]);
        let length = self.times[after] - self.times[from];
        let (flags, slopes, reach) = self.ways[from];
        match self.between(from) {
            Between::Jump => if flags & NEXT_VALUE != 0 { b } else { a },
            Between::Straight => a + (b - a) * (time - self.times[from]) / length,
            Between::Curved => {
                let handle = |k: usize| (length * reach[k], slopes[k] * length * reach[k]);
                let ((out, rise), (into, fall)) = (handle(0), handle(1));
                let point = |x: f64, y: f64| [x as f32, y as f32];
                f64::from(eval_cubic_bezier_segment(point(0.0, a), point(out, a + rise), point(length - into, b - fall), point(length, b), (time - self.times[from]) as f32))
            }
        }
    }
}

/// A bone of the file: the objects from the bone above down to it, and how their place becomes its pose.
pub(super) struct FileBone {
    pub(super) way: Vec<i64>,
    pub(super) place: BonePlace,
}

/// What an animation changes about an object, by property and axis.
type Moved<'a> = BTreeMap<(&'static str, usize), &'a Curve>;

const PROPERTIES: [&str; 3] = ["Lcl Translation", "Lcl Rotation", "Lcl Scaling"];

/// The animations of a file, as far as they move the bones.
pub(super) fn read(roots: &[FbxNode], models: &BTreeMap<i64, &FbxTransform>, bones: &[FileBone]) -> Vec<RigAction> {
    let children = |name: &str| roots.iter().filter(|n| n.name == name).flat_map(|n| &n.children).collect::<Vec<_>>();
    let objects = children("Objects");
    let curves: DetHashMap<i64, Curve> =
        objects.iter().filter(|o| o.name == "AnimationCurve").filter_map(|o| Some((fbx_node_id(o), Curve::read(o)?))).collect();
    let id = |prop: Option<&FbxProp>| match prop {
        Some(FbxProp::I64(v)) => Some(*v),
        Some(FbxProp::I32(v)) => Some(i64::from(*v)),
        _ => None,
    };
    // What hangs on what, with the property it hangs on.
    let mut below: DetHashMap<i64, Vec<(i64, &str)>> = DetHashMap::default();
    let mut above: DetHashMap<i64, Vec<(i64, &str)>> = DetHashMap::default();
    for link in children("Connections") {
        let (Some(from), Some(to)) = (id(link.props.get(1)), id(link.props.get(2))) else { continue };
        let property = if let Some(FbxProp::Str(p)) = link.props.get(3) { p.as_str() } else { "" };
        below.entry(to).or_default().push((from, property));
        above.entry(from).or_default().push((to, property));
    }
    let nodes: DetHashMap<i64, &FbxNode> = objects.iter().map(|o| (fbx_node_id(o), *o)).collect();
    let kind = |id: i64, name: &str| nodes.get(&id).is_some_and(|n| n.name == name);

    let read = |(index, stack): (usize, &&FbxNode)| {
        let mut moved: BTreeMap<i64, Moved> = BTreeMap::new();
        // The first layer is the animation itself. Those above it change it.
        for &(layer, _) in below.get(&fbx_node_id(stack)).into_iter().flatten().filter(|(l, _)| kind(*l, "AnimationLayer")) {
            for &(curve_node, _) in below.get(&layer).into_iter().flatten().filter(|(n, _)| kind(*n, "AnimationCurveNode")) {
                let targets = above.get(&curve_node).into_iter().flatten();
                let target = targets.filter(|(m, _)| models.contains_key(m)).find_map(|&(m, p)| Some((m, PROPERTIES.into_iter().find(|&q| q == p)?)));
                let Some((model, property)) = target else { continue };
                for &(curve, axis) in below.get(&curve_node).into_iter().flatten() {
                    let axis = ["d|X", "d|Y", "d|Z"].iter().position(|a| *a == axis);
                    if let (Some(axis), Some(curve)) = (axis, curves.get(&curve)) {
                        moved.entry(model).or_default().entry((property, axis)).or_insert(curve);
                    }
                }
            }
        }
        let (start, stop) = span(stack);
        let (mut keys, mut posed): (Vec<BoneKeyframe>, Vec<BoneKeyframe>) = Default::default();
        for bone in bones {
            let mut times = KeyTimes::default();
            for (&(property, _), curve) in bone.way.iter().filter_map(|m| moved.get(m)).flatten() {
                times.add(&curve.times, |key| match curve.between(key) {
                    // Angles that change steadily by much don't turn a bone the shortest way.
                    Between::Straight if property == PROPERTIES[1] && (curve.values[key] - curve.values[key + 1]).abs() > 6.0 => Between::Curved,
                    between => between,
                });
            }
            let (mut at, interp) = times.finish();
            let still = at.is_empty();
            let (first, last) = (at.first().copied().unwrap_or(0.0), at.last().copied().unwrap_or(0.0));
            // A stack can show a part of its curves only, or hold their ends longer.
            let (start, stop) = (start.unwrap_or(first), stop.filter(|&s| s > start.unwrap_or(first)).unwrap_or(last));
            at.retain(|&t| t > start && t < stop);
            at.insert(0, start);
            if stop > start && !still {
                at.push(stop);
            }
            let local = |time: f64| {
                bone.way.iter().filter_map(|m| Some((m, models.get(m)?))).fold(mat4_identity(), |m, (id, model)| {
                    let mut own = (*model).clone();
                    for (&(property, axis), curve) in moved.get(id).into_iter().flatten() {
                        let slot = match property {
                            "Lcl Translation" => &mut own.translation,
                            "Lcl Rotation" => &mut own.rotation,
                            _ => &mut own.scaling,
                        };
                        slot[axis] = curve.at(time + start);
                    }
                    mat4_mul(&m, &own.matrix())
                })
            };
            let own = bone.place.keys((at.iter().map(|t| t - start).collect(), interp), local);
            if still {
                // The bones rest where the mesh was bound. The file can have posed them since.
                posed.extend(own.into_iter().filter(|key| !rests(key)));
            } else {
                keys.extend(own);
            }
        }
        if !keys.is_empty() {
            keys.append(&mut posed);
        }
        clip(&fbx_clean_name(stack, ""), index, keys)
    };
    objects.iter().filter(|o| o.name == "AnimationStack").enumerate().filter_map(read).collect()
}

fn rests(key: &BoneKeyframe) -> bool {
    let near = |values: &[f32], to: f32| values.iter().all(|v| (v - to).abs() < 1e-5);
    near(&key.location, 0.0) && near(&key.rotation[..3], 0.0) && near(&key.scale, 1.0)
}

/// The seconds at which a stack starts and stops, if it says so.
fn span(stack: &FbxNode) -> (Option<f64>, Option<f64>) {
    let list = stack.children.iter().filter(|n| n.name == "Properties70").flat_map(|n| &n.children);
    let (mut start, mut stop) = (None, None);
    for property in list {
        let value = property.props.last().and_then(fbx_number).map(|t| t / TICKS);
        match property.props.first() {
            Some(FbxProp::Str(name)) if name == "LocalStart" => start = value,
            Some(FbxProp::Str(name)) if name == "LocalStop" => stop = value,
            _ => {}
        }
    }
    // Files that leave the start out mean nought.
    (start.or(stop.map(|_| 0.0)), stop)
}

/// The angles, in degrees, by which to turn around X, then Y, then Z. Of the ways to say so, the nearest to `last`.
pub(super) fn angles(q: [f32; 4], last: [f64; 3]) -> [f64; 3] {
    let [x, y, z, w] = q.map(f64::from);
    let length = (x * x + y * y + z * z + w * w).sqrt().max(1e-12);
    let [x, y, z, w] = [x, y, z, w].map(|v| v / length);
    let up = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let first = if up.abs() > 0.999_999_9 {
        // X and Z turn around the same axis here, so Z stays where it was.
        let both = 2.0 * x.atan2(w).to_degrees();
        [both + last[2] * up.signum(), up.asin().to_degrees(), last[2]]
    } else {
        let about_x = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
        let about_z = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
        [about_x, up.asin(), about_z].map(f64::to_degrees)
    };
    let near = |angles: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| angles[k] + ((last[k] - angles[k]) / 360.0).round() * 360.0) };
    let far = |angles: &[f64; 3]| (0..3).map(|k| (angles[k] - last[k]).abs()).sum::<f64>();
    let (one, other) = (near(first), near([first[0] + 180.0, 180.0 - first[1], first[2] + 180.0]));
    if far(&other) < far(&one) { other } else { one }
}

/// The place, angles and size of a bone as it is posed.
pub(super) fn bone_place(skeleton: &Skeleton, bone: usize) -> [[f64; 3]; 3] {
    let BoneTransform { translation, rotation, scale } = posed_from_above(skeleton, bone);
    [translation.map(f64::from), angles(rotation, [0.0; 3]), scale.map(f64::from)]
}

/// The objects of the animations of a file and how they are connected.
#[derive(Default)]
pub(super) struct Written {
    pub(super) objects: Vec<FbxNode>,
    pub(super) links: Vec<(i64, i64)>,
    /// Links to a property of an object.
    pub(super) property_links: Vec<(i64, i64, &'static str)>,
    pub(super) takes: Vec<FbxNode>,
}

const FIRST: i64 = 10_000_000;

/// Writes the clips of a skeleton, whose bones have the ids from `first_bone` on.
pub(super) fn write(skeleton: &Skeleton, first_bone: i64) -> Written {
    let mut out = Written::default();
    let mut next = FIRST;
    let mut id = || {
        next += 1;
        next
    };
    let ticks = |time: f32| (f64::from(time) * TICKS).round() as i64;
    for clip in &skeleton.actions {
        // Angles between two keys change steadily, which is the shortest turn only while that is small.
        let bones = file_keys(skeleton, clip, 5f32.to_radians(), true);
        if bones.is_empty() {
            continue;
        }
        let (stack, layer) = (id(), id());
        let end = ticks(clip.length());
        let time = |name: &str, value: i64| property(name, "KTime", "Time", "", vec![FbxProp::I64(value)]);
        let span = vec![time("LocalStart", 0), time("LocalStop", end), time("ReferenceStart", 0), time("ReferenceStop", end)];
        out.objects.push(object("AnimationStack", stack, &clip.name, "", vec![properties(span)]));
        out.objects.push(object("AnimationLayer", layer, "BaseLayer", "", Vec::new()));
        out.links.push((layer, stack));
        let both = || vec![FbxProp::I64(0), FbxProp::I64(end)];
        let take = vec![word("FileName", &format!("{}.tak", clip.name)), node("LocalTime", both(), Vec::new()), node("ReferenceTime", both(), Vec::new())];
        out.takes.push(node("Take", vec![text(&clip.name)], take));
        for own in bones {
            let stays = bone_place(skeleton, own.bone);
            let mut last = stays[1];
            let mut places: [Vec<[f64; 3]>; 3] = Default::default();
            for key in &own.keys {
                last = angles(key.place.rotation, last);
                places[0].push(key.place.translation.map(f64::from));
                places[1].push(last);
                places[2].push(key.place.scale.map(f64::from));
            }
            let times: Vec<i64> = own.keys.iter().map(|key| ticks(key.time.max(0.0))).collect();
            for (kind, values) in places.iter().enumerate() {
                if kind != 1 && values.iter().all(|v| *v == stays[kind]) {
                    continue;
                }
                let curve_node = id();
                let axes = ["d|X", "d|Y", "d|Z"];
                let first = (0..3).map(|k| property(axes[k], "Number", "", "A", vec![FbxProp::F64(values[0][k])])).collect();
                out.objects.push(object("AnimationCurveNode", curve_node, ["T", "R", "S"][kind], "", vec![properties(first)]));
                out.links.push((curve_node, layer));
                out.property_links.push((curve_node, first_bone + own.bone as i64, PROPERTIES[kind]));
                for (k, axis) in axes.into_iter().enumerate() {
                    let curve = id();
                    out.objects.push(object("AnimationCurve", curve, "", "", curve_parts(&times, values.iter().map(|v| v[k]), own.jumps)));
                    out.property_links.push((curve, curve_node, axis));
                }
            }
        }
    }
    out
}

fn curve_parts(times: &[i64], values: impl Iterator<Item = f64>, jumps: bool) -> Vec<FbxNode> {
    let values: Vec<f32> = values.map(|v| v as f32).collect();
    // How far slopes reach, which straight lines don't use: a third of the way, in the form that `Curve::read` tells of.
    let reach = f32::from_bits(0x0d05_0d05);
    let array = |name: &str, values: Vec<f32>| node(name, vec![FbxProp::ArrF32(values)], Vec::new());
    vec![
        node("Default", vec![FbxProp::F64(f64::from(values[0]))], Vec::new()),
        number("KeyVer", 4008),
        node("KeyTime", vec![FbxProp::ArrI64(times.to_vec())], Vec::new()),
        array("KeyValueFloat", values),
        integers("KeyAttrFlags", vec![if jumps { JUMP } else { STRAIGHT | 0x6100 }]),
        array("KeyAttrDataFloat", vec![0.0, 0.0, reach, 0.0]),
        integers("KeyAttrRefCount", vec![times.len() as i32]),
    ]
}
