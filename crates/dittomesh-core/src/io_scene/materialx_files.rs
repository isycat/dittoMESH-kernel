//! A MaterialX document with an OpenPBR material for every material slot of a mesh, and its textures beside it.
//!
//! Every channel is a named output of the node graph of its material, so other programs can offer it: the ones that OpenPBR
//! has are connected to the surface as well.

use super::gltf_materials::udim;
use super::surface::{self, Channel, Kind, Look, Tile};
use super::{SceneMaps, triangle_places, xml_escape_attr};
use crate::image_io::{PngPixels, encode_png_as_flipped};
use crate::material_graph::Tex2D;
use crate::material_layers::MaterialLayerStack;
use crate::scene::Mesh;
use std::fmt::Write;

/// One of the files, with its path from the folder of the document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialFile {
    pub path: String,
    pub bytes: Vec<u8>,
}

/// Not part of MaterialX, whose readers skip it: what a layer with a single value shows in place of a texture.
const AVERAGE: &str = "ditto3d_average";

/// A texture of a material.
enum Map {
    /// One that every material has, with its name, by the codes of `Tile::map`.
    Own(&'static str, u32, Kind),
    /// The alpha of the base colour.
    Opacity,
    Emission(f32),
    Added(Channel),
}

impl Map {
    fn name(&self) -> &str {
        match self {
            Self::Own(name, ..) => name,
            Self::Opacity => "geometry_opacity",
            Self::Emission(_) => "emission_color",
            Self::Added(channel) => &channel.name,
        }
    }

    fn kind(&self) -> Kind {
        match self {
            Self::Own(.., kind) => *kind,
            Self::Opacity => Kind::Float,
            Self::Emission(_) => Kind::Color3,
            Self::Added(channel) => channel.kind,
        }
    }

    /// Whether OpenPBR has an input of this name.
    fn on_surface(&self) -> bool {
        match self {
            Self::Own(_, code, _) => !matches!(*code, surface::OCCLUSION | surface::HEIGHT),
            Self::Added(channel) => channel.standard,
            Self::Opacity | Self::Emission(_) => true,
        }
    }

    fn range(&self) -> (f32, f32) {
        if let Self::Added(channel) = self { channel.range } else { (0.0, 1.0) }
    }

    fn read(&self, tile: &Tile) -> Tex2D {
        match self {
            Self::Own(_, code, _) => tile.map(*code),
            Self::Opacity => {
                let mut tex = tile.map(surface::BASE_COLOR);
                let n = tex.data.len();
                if n >= 16_384 {
                    let dst = tex.data.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                        let dp = dst as *mut [f32; 4];
                        for i in beg..end {
                            let a = (*dp.add(i))[3];
                            *dp.add(i) = [a, a, a, 1.0];
                        }
                    });
                } else {
                    tex.data.iter_mut().for_each(|px| *px = [px[3], px[3], px[3], 1.0]);
                }
                tex
            }
            Self::Emission(strength) => tile.emission(*strength),
            Self::Added(channel) => tile.channel(channel),
        }
    }

    fn encode(&self, tile: &Tile) -> Vec<u8> {
        let tex = self.read(tile);
        let (pixels, fine, srgb, dither) = match self {
            Self::Added(channel) => return surface::encode_channel(&tex, channel),
            Self::Own(_, surface::BASE_COLOR, _) => (PngPixels::Rgb, false, true, true),
            Self::Own(_, surface::NORMAL, _) => (PngPixels::Rgb, false, false, true),
            Self::Own(_, surface::HEIGHT, _) => (PngPixels::Gray, true, false, false),
            Self::Own(..) | Self::Opacity => (PngPixels::Gray, false, false, false),
            Self::Emission(_) => (PngPixels::Rgb, false, true, false),
        };
        encode_png_as_flipped(&tex, true, pixels, fine, srgb, dither)
    }
}

/// What one or several materials show, with its textures.
struct Shown<'a> {
    look: Look<'a>,
    /// The beginning of the names of its textures.
    name: String,
    tiles: Vec<(u32, u32)>,
    maps: Vec<Map>,
}

impl Shown<'_> {
    fn is_tiled(&self) -> bool {
        self.look.grid() != (1, 1)
    }

    fn path(&self, folder: &str, map: &Map, tile: &str) -> String {
        let folder = if folder.is_empty() { String::new() } else { format!("{folder}/") };
        let tile = if self.is_tiled() { format!(".{tile}") } else { String::new() };
        format!("{folder}{}_{}{tile}.png", self.name, map.name())
    }
}

fn maps_of(look: Look) -> Vec<Map> {
    if look.is_flat() {
        return Vec::new();
    }
    let mut maps = vec![
        Map::Own("base_color", surface::BASE_COLOR, Kind::Color3),
        Map::Own("base_metalness", surface::METALNESS, Kind::Float),
        Map::Own("specular_roughness", surface::ROUGHNESS, Kind::Float),
        Map::Own("geometry_normal", surface::NORMAL, Kind::Vector3),
        Map::Own("ambient_occlusion", surface::OCCLUSION, Kind::Float),
        Map::Own("height", surface::HEIGHT, Kind::Float),
    ];
    let glow = look.glow();
    if glow > 1e-3 {
        maps.push(Map::Emission(glow.max(1.0)));
    }
    let channels = look.channels();
    if look.is_see_through() && !channels.iter().any(|c| c.name == "geometry_opacity") {
        maps.push(Map::Opacity);
    }
    maps.extend(channels.into_iter().map(Map::Added));
    maps
}

/// File `index` of a MaterialX document for `mesh`: the document `<name>.mtlx` first, then every texture, which goes into
/// `folder` beside it. None after the last one. They come one at a time because large textures fill the memory.
pub fn export_material_file(
    mesh: &Mesh,
    stacks: &[(Option<u32>, &MaterialLayerStack)],
    name: &str,
    folder: &str,
    index: usize,
) -> Option<MaterialFile> {
    let maps = SceneMaps::of(stacks);
    let places = triangle_places(mesh, &maps);
    let used = places.iter().map(|place| place.slot as usize + 1).max().unwrap_or(1);
    let count = used.max(mesh.material_names.len());
    let labels: Vec<String> = (0..count)
        .map(|slot| match mesh.material_names.get(slot) {
            Some(name) => name.clone(),
            None if count == 1 => name.to_string(),
            None => format!("Material_{slot}"),
        })
        .collect();
    let names = surface::file_names(labels.iter().map(String::as_str));

    let mut shown: Vec<Shown> = Vec::new();
    let mut of_slot: Vec<Option<usize>> = Vec::with_capacity(count);
    for (slot, slot_name) in names.iter().enumerate() {
        let mut tiles: Vec<(u32, u32)> = places.iter().filter(|p| p.slot as usize == slot).map(|p| (p.v, p.u)).collect();
        tiles.sort_unstable();
        tiles.dedup();
        let tiles = tiles.into_iter().map(|(v, u)| (u, v));
        let look = maps.look(slot as u32);
        of_slot.push(look.map(|look| match shown.iter().position(|s| s.look == look) {
            Some(at) => {
                shown[at].tiles.extend(tiles);
                shown[at].name = surface::valid_name(name);
                at
            }
            None => {
                shown.push(Shown { look, name: slot_name.clone(), tiles: tiles.collect(), maps: maps_of(look) });
                shown.len() - 1
            }
        }));
    }
    for one in &mut shown {
        one.tiles.sort_unstable_by_key(|&(u, v)| (v, u));
        one.tiles.dedup();
        if one.tiles.is_empty() {
            one.tiles.push((0, 0));
        }
    }
    // Several sets can each be on more than one material.
    let texture_names = surface::file_names(shown.iter().map(|s| s.name.as_str()));
    shown.iter_mut().zip(texture_names).for_each(|(one, name)| one.name = name);

    let Some(texture) = index.checked_sub(1) else {
        let xml = document(&shown, &of_slot, &names, &labels, folder);
        return Some(MaterialFile { path: format!("{}.mtlx", file_name(name)), bytes: xml.into_bytes() });
    };
    let (one, map, tile) = shown.iter().flat_map(|s| s.maps.iter().flat_map(move |map| s.tiles.iter().map(move |tile| (s, map, *tile)))).nth(texture)?;
    Some(MaterialFile { path: one.path(folder, map, &udim(tile).to_string()), bytes: map.encode(&one.look.tile(tile)) })
}

/// A name without what file systems refuse.
fn file_name(name: &str) -> String {
    let name: String = name.trim().chars().map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { '_' } else { c }).collect();
    if name.is_empty() { "material".to_string() } else { name }
}

fn document(shown: &[Shown], of_slot: &[Option<usize>], names: &[String], labels: &[String], folder: &str) -> String {
    let mut out = String::from("<?xml version=\"1.0\"?>\n<materialx version=\"1.39\" colorspace=\"lin_rec709\">\n");
    for one in shown.iter().filter(|s| !s.maps.is_empty()) {
        graph(&mut out, one, folder);
    }
    for ((slot, name), label) in of_slot.iter().zip(names).zip(labels) {
        let uiname = if name == label { String::new() } else { format!(" uiname=\"{}\"", xml_escape_attr(label)) };
        let _ = writeln!(out, "  <open_pbr_surface name=\"SR_{name}\" type=\"surfaceshader\">");
        match slot.map(|at| &shown[at]) {
            None => inputs(&mut out, &[("base_color", "color3", "1, 1, 1"), ("specular_roughness", "float", "0.5")]),
            Some(one) if one.maps.is_empty() => flat_surface(&mut out, one),
            Some(one) => surface_inputs(&mut out, one),
        }
        let _ = write!(
            out,
            "  </open_pbr_surface>\n  <surfacematerial name=\"{name}\" type=\"material\"{uiname}>\n    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"SR_{name}\" />\n  </surfacematerial>\n"
        );
    }
    out.push_str("</materialx>\n");
    out
}

/// The textures of a material, with an output for each.
fn graph(out: &mut String, one: &Shown, folder: &str) {
    let _ = writeln!(out, "  <nodegraph name=\"NG_{}\">", one.name);
    let mut outputs = String::new();
    for map in &one.maps {
        let (name, kind) = (map.name(), map.kind().name());
        let file = xml_escape_attr(&one.path(folder, map, "<UDIM>"));
        let space = if map.kind() == Kind::Color3 { " colorspace=\"srgb_texture\"" } else { "" };
        let mut last = format!("{name}__image");
        let _ = write!(out, "    <image name=\"{last}\" type=\"{kind}\">\n      <input name=\"file\" type=\"filename\" value=\"{file}\"{space} />\n    </image>\n");
        let (low, high) = map.range();
        for (step, by, nothing) in [("multiply", high - low, 1.0), ("add", low, 0.0)] {
            if by != nothing {
                let by = vec![by.to_string(); if map.kind() == Kind::Float { 1 } else { 3 }].join(", ");
                let _ = write!(
                    out,
                    "    <{step} name=\"{name}__{step}\" type=\"{kind}\">\n      <input name=\"in1\" type=\"{kind}\" nodename=\"{last}\" />\n      <input name=\"in2\" type=\"{kind}\" value=\"{by}\" />\n    </{step}>\n"
                );
                last = format!("{name}__{step}");
            }
        }
        if matches!(map, Map::Own(_, surface::NORMAL, _)) {
            let _ = write!(out, "    <normalmap name=\"{name}__map\" type=\"vector3\">\n      <input name=\"in\" type=\"vector3\" nodename=\"{last}\" />\n    </normalmap>\n");
            last = format!("{name}__map");
        }
        let label = match map {
            Map::Added(channel) => format!(" uiname=\"{}\"", xml_escape_attr(&channel.label)),
            _ => String::new(),
        };
        let _ = writeln!(outputs, "    <output name=\"{name}\" type=\"{kind}\" nodename=\"{last}\"{label} />");
    }
    out.push_str(&outputs);
    out.push_str("  </nodegraph>\n");
}

fn inputs(out: &mut String, values: &[(&str, &str, &str)]) {
    for (name, kind, value) in values {
        let _ = writeln!(out, "    <input name=\"{name}\" type=\"{kind}\" value=\"{value}\" />");
    }
}

/// A surface that reads the textures of its graph.
fn surface_inputs(out: &mut String, one: &Shown) {
    let has = |name: &str| one.maps.iter().any(|map| map.name() == name);
    for map in one.maps.iter().filter(|map| map.on_surface()) {
        let (name, kind) = (map.name(), map.kind().name());
        let average = if map.kind() == Kind::Vector3 { String::new() } else { format!(" {AVERAGE}=\"{}\"", average(one, map)) };
        let _ = writeln!(out, "    <input name=\"{name}\" type=\"{kind}\" nodegraph=\"NG_{}\" output=\"{name}\"{average} />", one.name);
        if let Map::Emission(strength) = map {
            inputs(out, &[("emission_luminance", "float", &strength.to_string())]);
        }
    }
    // What the viewport shows where nothing is painted.
    if has("coat_weight") && !has("coat_roughness") {
        inputs(out, &[("coat_roughness", "float", "0.1")]);
    }
    if has("subsurface_weight") && !has("subsurface_color") {
        let _ = writeln!(out, "    <input name=\"subsurface_color\" type=\"color3\" nodegraph=\"NG_{}\" output=\"base_color\" />", one.name);
    }
}

/// A surface with a single value for each input.
fn flat_surface(out: &mut String, one: &Shown) {
    let tile = one.look.tile((0, 0));
    let value = |code| tile.map(code).data[0];
    let three = |[r, g, b, _]: [f32; 4], by: f32| format!("{}, {}, {}", r / by, g / by, b / by);
    let glow = one.look.glow();
    inputs(
        out,
        &[
            ("base_color", "color3", &three(value(surface::BASE_COLOR), 1.0)),
            ("base_metalness", "float", &value(surface::METALNESS)[0].to_string()),
            ("specular_roughness", "float", &value(surface::ROUGHNESS)[0].to_string()),
        ],
    );
    if glow > 1e-3 {
        let strength = glow.max(1.0);
        inputs(out, &[("emission_color", "color3", &three(value(surface::EMISSION), strength)), ("emission_luminance", "float", &strength.to_string())]);
    }
}

fn sum_rgb_f64(data: &[[f32; 4]]) -> [f64; 3] {
    if data.len() >= 16_384 {
        let partials = crate::pool::map_parts(data.len(), 16_384, |range| {
            let mut s = [0.0f64; 3];
            for px in &data[range] {
                s[0] += f64::from(px[0]);
                s[1] += f64::from(px[1]);
                s[2] += f64::from(px[2]);
            }
            vec![s]
        });
        let mut total = [0.0f64; 3];
        for s in partials {
            total[0] += s[0];
            total[1] += s[1];
            total[2] += s[2];
        }
        return total;
    }
    let mut sum = [0.0f64; 3];
    for px in data {
        sum[0] += f64::from(px[0]);
        sum[1] += f64::from(px[1]);
        sum[2] += f64::from(px[2]);
    }
    sum
}

fn average(one: &Shown, map: &Map) -> String {
    let (mut sum, mut count) = ([0.0f64; 3], 0usize);
    for tile in &one.tiles {
        let tex = map.read(&one.look.tile(*tile));
        count += tex.data.len();
        let tile_sum = sum_rgb_f64(&tex.data);
        for k in 0..3 {
            sum[k] += tile_sum[k];
        }
    }
    let (low, high) = map.range();
    let mean = sum.map(|v| f64::from(low) + v / count.max(1) as f64 * f64::from(high - low));
    let numbers = if map.kind() == Kind::Float { &mean[..1] } else { &mean[..] };
    numbers.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(", ")
}
