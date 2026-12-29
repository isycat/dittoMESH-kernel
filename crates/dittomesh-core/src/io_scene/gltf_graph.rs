//! Reads the channels that a `.glb` holds as outputs of a MaterialX graph (`KHR_texture_procedurals`).

use super::Json;
use crate::material_graph::Tex2D;

const GRAPHS: &str = "KHR_texture_procedurals";
const DEEPEST: usize = 32;

/// Reads the picture of a glTF texture. The second value is whether it is in sRGB.
type Decode<'a> = &'a dyn Fn(usize, bool) -> Option<Tex2D>;

/// The number of the graph that a material draws from.
fn graph_of(material: &Json) -> Option<usize> {
    if let Some(index) = material.get(GRAPHS).and_then(|g| g.get("index")).and_then(Json::as_usize) {
        return Some(index);
    }
    match material {
        Json::Obj(fields) => fields.values().find_map(graph_of),
        Json::Arr(values) => values.iter().find_map(graph_of),
        _ => None,
    }
}

/// The name of the height, which ditto3D keeps with the maps that every material has.
pub(super) const HEIGHT: &str = "height";

/// The channels of `material` that no field of glTF holds, by the names that people read.
pub(super) fn read_channels(root: &Json, material: &Json, decode: Decode) -> Vec<(String, Tex2D)> {
    let Some(graphs) = root.get("extensions").and_then(|e| e.get(GRAPHS)).and_then(|g| g.get("procedurals")).and_then(Json::as_arr) else {
        return Vec::new();
    };
    let Some(graph) = graph_of(material).and_then(|index| graphs.get(index)) else { return Vec::new() };
    let nodes = graph.get("nodes").and_then(Json::as_arr).unwrap_or(&[]);
    let mut channels = Vec::new();
    for (key, output) in named(graph.get("outputs")) {
        let label = output.get("uiname").and_then(Json::as_str);
        // A graph names these for the texture that glTF has anyway.
        if label.is_none() && matches!(key, "base_color" | "subsurface_color") {
            continue;
        }
        let name = if key == "subsurface_weight" { "subsurface" } else { label.unwrap_or(key) };
        if let Some(tex) = output.get("node").and_then(Json::as_usize).and_then(|node| value_of(nodes, node, decode, 0)) {
            channels.push((name.to_string(), tex));
        }
    }
    channels
}

/// Inputs or outputs: one draft has them by name, the other in a list.
fn named(all: Option<&Json>) -> Vec<(&str, &Json)> {
    match all {
        Some(Json::Obj(fields)) => fields.iter().map(|(name, value)| (name.as_str(), value)).collect(),
        Some(Json::Arr(values)) => values.iter().filter_map(|v| Some((v.get("name")?.as_str()?, v))).collect(),
        _ => Vec::new(),
    }
}

/// What a node gives, for the nodes that bring a channel from its picture to its numbers.
fn value_of(nodes: &[Json], index: usize, decode: Decode, depth: usize) -> Option<Tex2D> {
    let node = nodes.get(index).filter(|_| depth < DEEPEST)?;
    let inputs = named(node.get("inputs"));
    let input = |name: &str| inputs.iter().find(|(key, _)| *key == name).map(|(_, input)| *input);
    let read = |name: &str| {
        let input = input(name)?;
        match input.get("node").and_then(Json::as_usize) {
            Some(from) => value_of(nodes, from, decode, depth + 1),
            None => constant(input),
        }
    };
    let both = |act: fn(f32, f32) -> f32| {
        let (a, b) = (read("in1")?, read("in2")?);
        let (mut out, other) = if a.data.len() >= b.data.len() { (a, b) } else { (b, a) };
        let n = out.data.len();
        let other_len = other.data.len();
        if n >= 16_384 && other_len > 0 {
            let dst = out.data.as_mut_ptr() as usize;
            if other_len == 1 {
                let by = other.data[0];
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    for i in beg..end {
                        let px = &mut *dp.add(i);
                        px[0] = act(px[0], by[0]);
                        px[1] = act(px[1], by[1]);
                        px[2] = act(px[2], by[2]);
                    }
                });
            } else if other_len >= n {
                let src = other.data.as_ptr() as usize;
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    let sp = src as *const [f32; 4];
                    for i in beg..end {
                        let px = &mut *dp.add(i);
                        let by = *sp.add(i);
                        px[0] = act(px[0], by[0]);
                        px[1] = act(px[1], by[1]);
                        px[2] = act(px[2], by[2]);
                    }
                });
            } else {
                let src = other.data.as_ptr() as usize;
                let fallback = other.data[0];
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    let sp = src as *const [f32; 4];
                    for i in beg..end {
                        let px = &mut *dp.add(i);
                        let by = if i < other_len { *sp.add(i) } else { fallback };
                        px[0] = act(px[0], by[0]);
                        px[1] = act(px[1], by[1]);
                        px[2] = act(px[2], by[2]);
                    }
                });
            }
        } else {
            for (i, px) in out.data.iter_mut().enumerate() {
                let by = other.data.get(i).unwrap_or(&other.data[0]);
                (0..3).for_each(|k| px[k] = act(px[k], by[k]));
            }
        }
        Some(out)
    };
    match node.get("nodetype").and_then(Json::as_str)? {
        "image" => {
            let file = input("file")?;
            decode(file.get("texture").and_then(Json::as_usize)?, file.get("colorspace").and_then(Json::as_str) == Some("srgb_texture"))
        }
        "constant" => read("value"),
        "multiply" => both(|a, b| a * b),
        "add" => both(|a, b| a + b),
        "extract" => {
            let place = input("index").and_then(first_number).unwrap_or(0.0).clamp(0.0, 3.0) as usize;
            let mut tex = read("in")?;
            let n = tex.data.len();
            if n >= 16_384 {
                let dst = tex.data.as_mut_ptr() as usize;
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    for i in beg..end {
                        let v = (*dp.add(i))[place];
                        *dp.add(i) = [v, v, v, 1.0];
                    }
                });
            } else {
                tex.data.iter_mut().for_each(|px| *px = [px[place], px[place], px[place], 1.0]);
            }
            Some(tex)
        }
        _ => None,
    }
}

fn first_number(input: &Json) -> Option<f64> {
    let value = input.get("value")?;
    value.as_f64().or_else(|| value.as_arr()?.first()?.as_f64())
}

fn constant(input: &Json) -> Option<Tex2D> {
    let first = first_number(input)? as f32;
    let all: Vec<f32> = input.get("value").and_then(Json::as_arr).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
    let at = |k: usize| if all.len() > 1 { all.get(k).copied().unwrap_or(0.0) } else { first };
    Some(Tex2D::new(1, 1, [at(0), at(1), at(2), 1.0]))
}
