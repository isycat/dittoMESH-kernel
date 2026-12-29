//! The materials of a `.glb`: one for every material slot of the mesh, in the order of the slots. A slot that lies on
//! several UV tiles has one for each, since a glTF texture is a single picture. UVs go on past 1 there, so textures repeat,
//! as they do in glTF without a sampler.
//!
//! Nothing that is painted stays out. The height, and channels that glTF has no place for, are outputs of a MaterialX graph
//! (`KHR_texture_procedurals`), where other programs find them by name.

use super::surface::{self, Channel, Kind, Look, Tile};
use super::{SceneMaps, SlotPart, TextureFormat, json_escape, push_bv};
use crate::image_io::{self, PngPixels};
use crate::jpeg_encode::{self, encode_jpeg_rgba8};
use crate::material_graph::Tex2D;
use crate::scene::Mesh;
use crate::webp_encode::{self, encode_webp_rgba8};

/// What a material without textures looks like, the same as an unpainted mesh.
const PLAIN: &str = ",\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":0.5}";
/// Little of a picture is lost at this one.
const JPEG_QUALITY: u32 = 95;
const GRAPHS: &str = "KHR_texture_procedurals";
const GRAPH_NODES: &str = "EXT_texture_procedurals_mx_1_39";

/// Parts of the file's JSON. Each begins with a comma, or is empty.
pub(super) struct Materials {
    /// The material of every part of the mesh. Empty when the file has no materials.
    pub(super) of_parts: Vec<usize>,
    pub(super) extensions: String,
    pub(super) json: String,
}

/// Everything of a material but its name, which others can share.
#[derive(Clone)]
struct Body {
    /// The texture of the base colour, if it has textures.
    base: Option<usize>,
    json: String,
    /// The nodes and the outputs of its graph.
    graph: Option<(String, String)>,
}

struct Writer<'a> {
    bin: &'a mut Vec<u8>,
    views: &'a mut Vec<String>,
    format: TextureFormat,
    images: Vec<String>,
    textures: Vec<String>,
    extensions: Vec<&'static str>,
}

/// Writes the materials of `mesh`, and their textures into `bin`.
pub(super) fn write(mesh: &Mesh, parts: &[SlotPart], maps: &SceneMaps, format: TextureFormat, bin: &mut Vec<u8>, views: &mut Vec<String>) -> Materials {
    let shown = parts.iter().map(|part| part.slot as usize + 1).max().unwrap_or(1);
    let painted = !matches!(maps, SceneMaps::None);
    if !painted && mesh.material_names.is_empty() && mesh.hidden_backs.is_empty() && shown == 1 {
        return Materials { of_parts: Vec::new(), extensions: String::new(), json: String::new() };
    }
    let count = shown.max(mesh.material_names.len());
    let slot_name = |slot: usize| match mesh.material_names.get(slot) {
        Some(name) => name.clone(),
        None if count == 1 => "Material".to_string(),
        None => format!("Material_{slot}"),
    };
    // Programs keep materials by their number, so that of a slot stays the same: its further tiles come behind all slots.
    let mut wanted: Vec<(u32, (u32, u32), String)> = Vec::new();
    let mut further = Vec::new();
    for slot in 0..count {
        let mut tiles: Vec<(u32, u32)> = parts.iter().filter(|part| part.slot as usize == slot).map(|part| part.tile).collect();
        tiles.sort_unstable_by_key(|&(u, v)| (v, u));
        tiles.dedup();
        let several = tiles.len() > 1;
        let mut materials = tiles.iter().map(|&tile| {
            let name = if several { format!("{}.{}", slot_name(slot), udim(tile)) } else { slot_name(slot) };
            (slot as u32, tile, name)
        });
        wanted.push(materials.next().unwrap_or_else(|| (slot as u32, (0, 0), slot_name(slot))));
        further.extend(materials);
    }
    wanted.append(&mut further);
    let of_parts = parts.iter().map(|part| wanted.iter().position(|(slot, tile, _)| (*slot, *tile) == (part.slot, part.tile)).unwrap_or(0)).collect();

    let mut writer = Writer { bin, views, format, images: Vec::new(), textures: Vec::new(), extensions: Vec::new() };
    let image_names = surface::file_names(wanted.iter().map(|(_, _, name)| name.as_str()));
    // Materials that show the same share their textures. Unpacked maps are large, so there is one set at a time.
    let mut written: Vec<(Look, (u32, u32), Body)> = Vec::new();
    let mut graphs: Vec<String> = Vec::new();
    let mut materials: Vec<String> = Vec::with_capacity(wanted.len());
    for ((slot, tile, name), image_name) in wanted.iter().zip(&image_names) {
        let body = match maps.look(*slot) {
            None => Body { base: None, json: PLAIN.to_string(), graph: None },
            Some(look) => match written.iter().find(|(other, on, _)| on == tile && *other == look) {
                Some((_, _, body)) => body.clone(),
                None => {
                    let body = if look.is_flat() { flat_body(&look.tile(*tile)) } else { writer.body(look, *tile, image_name) };
                    written.push((look, *tile, body.clone()));
                    body
                }
            },
        };
        let name = json_escape(name);
        let drawn = body.graph.map_or_else(String::new, |(nodes, outputs)| {
            graphs.push(format!("{{\"name\":\"{name}\",\"nodetype\":\"nodegraph\",\"type\":\"multioutput\",\"nodes\":[{nodes}],\"outputs\":{{{outputs}}}}}"));
            format!(",\"extensions\":{{\"{GRAPHS}\":{{\"index\":{},\"output\":\"base_color\"}}}}", graphs.len() - 1)
        });
        let base = body.base.map_or_else(String::new, |texture| {
            format!(",\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":{texture}{drawn}}}")
        });
        let sides = if mesh.hidden_backs.contains(*slot) { "" } else { ",\"doubleSided\":true" };
        materials.push(format!("{{\"name\":\"{name}\"{base}{}{sides}}}", body.json));
    }
    let mut json = format!(",\"materials\":[{}]", materials.join(","));
    if !writer.textures.is_empty() {
        json.push_str(&format!(",\"textures\":[{}],\"images\":[{}]", writer.textures.join(","), writer.images.join(",")));
    }
    if !graphs.is_empty() {
        writer.uses(GRAPHS);
        writer.uses(GRAPH_NODES);
        json.push_str(&format!(",\"extensions\":{{\"{GRAPHS}\":{{\"procedurals\":[{}]}}}}", graphs.join(",")));
    }
    Materials { of_parts, extensions: writer.extensions_json(), json }
}

/// The number that files have for a UV tile.
pub(super) fn udim((u, v): (u32, u32)) -> u32 {
    1001 + u + v * 10
}

/// A material that is the same all over, without textures.
fn flat_body(tile: &Tile) -> Body {
    let first = |code| tile.map(code).data[0];
    let ([r, g, b, _], [er, eg, eb, _]) = (first(surface::BASE_COLOR), first(surface::EMISSION));
    let (metallic, roughness) = (first(surface::METALNESS)[0], first(surface::ROUGHNESS)[0]);
    let glow = if er.max(eg).max(eb) > 1e-3 { format!(",\"emissiveFactor\":[{er},{eg},{eb}]") } else { String::new() };
    let json = format!(",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{r},{g},{b},1],\"metallicFactor\":{metallic},\"roughnessFactor\":{roughness}}}{glow}");
    Body { base: None, json, graph: None }
}

/// The graph of a material while it is written.
#[derive(Default)]
struct Graph {
    nodes: Vec<String>,
    outputs: Vec<String>,
}

impl Graph {
    fn node(&mut self, name: &str, of: &str, kind: &str, inputs: &str) -> usize {
        self.nodes.push(format!(
            "{{\"name\":\"{name}\",\"nodetype\":\"{of}\",\"type\":\"{kind}\",\"inputs\":{{{inputs}}},\"outputs\":{{\"out\":{{\"nodetype\":\"output\",\"type\":\"{kind}\"}}}}}}"
        ));
        self.nodes.len() - 1
    }

    fn image(&mut self, name: &str, kind: &str, texture: usize) -> usize {
        let space = if kind.starts_with("color") { ",\"colorspace\":\"srgb_texture\"" } else { "" };
        self.node(name, "image", kind, &format!("\"file\":{{\"nodetype\":\"input\",\"type\":\"filename\",\"texture\":{texture}{space}}}"))
    }

    fn output(&mut self, name: &str, kind: &str, node: usize, label: Option<&str>) {
        let label = label.map_or_else(String::new, |label| format!(",\"uiname\":\"{}\"", json_escape(label)));
        self.outputs.push(format!("\"{name}\":{{\"nodetype\":\"output\",\"type\":\"{kind}\",\"node\":{node}{label}}}"));
    }

    /// A channel as an output, with its numbers as they were painted.
    fn channel(&mut self, channel: &Channel, texture: usize) {
        let (name, kind) = (&channel.name, channel.kind.name());
        let mut node = self.image(&format!("{name}__image"), kind, texture);
        let (low, high) = channel.range;
        for (step, by) in [("multiply", (high - low, 1.0)), ("add", (low, 0.0))] {
            if by.0 != by.1 {
                let by = vec![by.0.to_string(); if channel.kind == Kind::Float { 1 } else { 3 }].join(",");
                let inputs = format!(
                    "\"in1\":{{\"nodetype\":\"input\",\"type\":\"{kind}\",\"node\":{node}}},\"in2\":{{\"nodetype\":\"input\",\"type\":\"{kind}\",\"value\":[{by}]}}"
                );
                node = self.node(&format!("{name}__{step}"), step, kind, &inputs);
            }
        }
        self.output(name, kind, node, Some(channel.label.as_str()).filter(|label| !label.is_empty()));
    }
}

fn take(channels: &mut Vec<Channel>, input: &str) -> Option<Channel> {
    channels.iter().position(|c| c.standard && c.name == input).map(|at| channels.remove(at))
}

/// The channel for an input if it is more than nothing somewhere.
fn take_used(channels: &mut Vec<Channel>, input: &str) -> Option<Channel> {
    channels.iter().any(|c| c.standard && c.name == input && c.most > 1e-3).then(|| take(channels, input)).flatten()
}

/// The number of a channel that is the same all over and not below `least`. It stays among the channels otherwise.
fn take_even(channels: &mut Vec<Channel>, tile: &Tile, input: &str, least: f32) -> Option<f32> {
    let at = channels.iter().position(|c| c.standard && c.name == input && c.flat)?;
    let (low, high) = channels[at].range;
    let value = low + tile.channel(&channels[at]).data[0][0] * (high - low);
    (value >= least).then(|| {
        channels.remove(at);
        value
    })
}

/// Where the red number of a colour goes for textures that are read in another place.
fn moved(tex: &Tex2D, to: impl Fn(f32) -> [f32; 4] + Sync) -> Tex2D {
    let n = tex.data.len();
    if n < 16_384 {
        return Tex2D { width: tex.width, height: tex.height, data: tex.data.iter().map(|px| to(px[0])).collect() };
    }
    let mut data = Vec::with_capacity(n);
    // SAFETY: `[f32; 4]` is `Copy` and every index `0..n` is written below.
    unsafe { data.set_len(n) };
    let dst = data.as_mut_ptr() as usize;
    let src = &tex.data;
    crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
        let dp = dst as *mut [f32; 4];
        for i in beg..end {
            *dp.add(i) = to(src[i][0]);
        }
    });
    Tex2D { width: tex.width, height: tex.height, data }
}

impl Writer<'_> {
    fn uses(&mut self, extension: &'static str) {
        if !self.extensions.contains(&extension) {
            self.extensions.push(extension);
        }
    }

    fn extensions_json(&self) -> String {
        if self.extensions.is_empty() {
            return String::new();
        }
        let used: Vec<String> = self.extensions.iter().map(|e| format!("\"{e}\"")).collect();
        let required = if self.extensions.contains(&"EXT_texture_webp") { ",\"extensionsRequired\":[\"EXT_texture_webp\"]" } else { "" };
        format!(",\"extensionsUsed\":[{}]{required}", used.join(","))
    }

    /// Embeds a picture and returns the number of its texture.
    fn embed(&mut self, name: &str, encoded: &[u8], mime: &str) -> usize {
        let view = push_bv(self.bin, self.views, encoded, None);
        let image = self.images.len();
        let webp = mime == "image/webp";
        self.images.push(format!("{{\"name\":\"{name}\",\"bufferView\":{view},\"mimeType\":\"{mime}\"}}"));
        if webp {
            self.uses("EXT_texture_webp");
        }
        self.textures.push(if webp {
            format!("{{\"extensions\":{{\"EXT_texture_webp\":{{\"source\":{image}}}}}}}")
        } else {
            format!("{{\"source\":{image}}}")
        });
        self.textures.len() - 1
    }

    /// `fine` is for pictures that 256 steps are too few for.
    fn picture(&mut self, name: &str, tex: &Tex2D, pixels: PngPixels, fine: bool, srgb: bool, dither: bool) -> usize {
        let side = tex.width.max(tex.height);
        // WebP and JPEG have 256 steps at most.
        match self.format {
            TextureFormat::Webp if !fine && side <= webp_encode::MAX_SIDE => {
                let bytes = tex.pack_channels_8(true, 4, srgb, dither);
                self.embed(name, &encode_webp_rgba8(tex.width, tex.height, &bytes), "image/webp")
            }
            // Only for colours: a JPEG has no alpha, and its faults show in normals and in numbers. A single pixel stays exact.
            TextureFormat::Jpeg if !fine && srgb && matches!(pixels, PngPixels::Rgb) && (2..=jpeg_encode::MAX_SIDE).contains(&side) => {
                let bytes = tex.pack_channels_8(true, 4, srgb, false);
                self.embed(name, &encode_jpeg_rgba8(tex.width, tex.height, &bytes, JPEG_QUALITY), "image/jpeg")
            }
            _ => self.embed(name, &image_io::encode_png_as_flipped(tex, true, pixels, fine, srgb, dither), "image/png"),
        }
    }

    /// The picture of a channel. One that is the same all over needs a single pixel.
    fn channel(&mut self, image_name: &str, tile: &Tile, channel: &Channel) -> usize {
        let tex = tile.channel(channel);
        self.channel_tex(image_name, &tex, channel)
    }

    fn channel_tex(&mut self, image_name: &str, tex: &Tex2D, channel: &Channel) -> usize {
        let single;
        let tex = if channel.flat {
            single = Tex2D { width: 1, height: 1, data: vec![tex.data[0]] };
            &single
        } else {
            tex
        };
        let name = format!("{image_name}_{}", channel.name);
        let pixels = if channel.kind == Kind::Float { PngPixels::Gray } else { PngPixels::Rgb };
        self.picture(&name, tex, pixels, channel.fine, channel.kind == Kind::Color3, false)
    }

    /// A material with textures. The names of its images begin with `name`.
    fn body(&mut self, look: Look, on: (u32, u32), name: &str) -> Body {
        let tile = look.tile(on);
        let mut channels = look.channels();

        let mut base = tile.map(surface::BASE_COLOR);
        let mut fine = false;
        if let Some(opacity) = take(&mut channels, "geometry_opacity") {
            fine = opacity.fine;
            let opacity = tile.channel(&opacity);
            let n = base.data.len().min(opacity.data.len());
            if n >= 16_384 {
                let dst = base.data.as_mut_ptr() as usize;
                let op = &opacity.data;
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    for i in beg..end {
                        (*dp.add(i))[3] = op[i][0];
                    }
                });
            } else {
                base.data.iter_mut().zip(&opacity.data).for_each(|(px, opacity)| px[3] = opacity[0]);
            }
        }
        let see_through = base.data.iter().any(|px| px[3] < 0.995);
        let pixels = if see_through { PngPixels::Rgba } else { PngPixels::Rgb };
        let base = self.picture(&format!("{name}_base_color"), &base, pixels, fine && see_through, true, true);

        // Occlusion in red, roughness in green, metalness in blue.
        let [occlusion, roughness, metalness] = [surface::OCCLUSION, surface::ROUGHNESS, surface::METALNESS].map(|code| tile.map(code));
        let mut orm = roughness;
        let orm_n = orm.data.len();
        if orm_n >= 16_384 {
            let dst = orm.data.as_mut_ptr() as usize;
            let occ = &occlusion.data;
            let met = &metalness.data;
            let exact = occ.len() >= orm_n && met.len() >= orm_n;
            crate::pool::parallel_for(orm_n, 4096, |beg, end| unsafe {
                let dp = dst as *mut [f32; 4];
                if exact {
                    for i in beg..end {
                        let px = dp.add(i);
                        *px = [occ[i][0], (*px)[0], met[i][0], 1.0];
                    }
                } else {
                    for i in beg..end {
                        let px = dp.add(i);
                        *px = [occ.get(i).map_or(1.0, |p| p[0]), (*px)[0], met.get(i).map_or(0.0, |p| p[0]), 1.0];
                    }
                }
            });
        } else {
            for (i, px) in orm.data.iter_mut().enumerate() {
                *px = [occlusion.data.get(i).map_or(1.0, |p| p[0]), px[0], metalness.data.get(i).map_or(0.0, |p| p[0]), 1.0];
            }
        }
        let orm = self.picture(&format!("{name}_occlusion_roughness_metalness"), &orm, PngPixels::Rgb, false, false, false);
        let normal = self.picture(&format!("{name}_geometry_normal"), &tile.map(surface::NORMAL), PngPixels::Rgb, false, false, true);

        let mut extensions: Vec<String> = Vec::new();
        let glow = look.glow();
        let emission = if glow > 1e-3 {
            let strength = glow.max(1.0);
            let texture = self.picture(&format!("{name}_emission_color"), &tile.emission(strength), PngPixels::Rgb, false, true, false);
            if strength > 1.0 {
                self.uses("KHR_materials_emissive_strength");
                extensions.push(format!("\"KHR_materials_emissive_strength\":{{\"emissiveStrength\":{strength}}}"));
            }
            format!(",\"emissiveTexture\":{{\"index\":{texture}}},\"emissiveFactor\":[1,1,1]")
        } else {
            String::new()
        };

        // What has no effect is only listed in the graph.
        if let Some(weight) = take_used(&mut channels, "coat_weight") {
            let others = [take(&mut channels, "coat_roughness"), take(&mut channels, "coat_color")];
            self.coat(name, &tile, &weight, others, &mut extensions);
        }
        if let Some(weight) = take_used(&mut channels, "fuzz_weight") {
            let others = [take(&mut channels, "fuzz_roughness"), take(&mut channels, "fuzz_color")];
            self.fuzz(name, &tile, &weight, others, &mut extensions);
        }
        if let Some(anisotropy) = take_used(&mut channels, "specular_roughness_anisotropy") {
            self.uses("KHR_materials_anisotropy");
            // The direction in red and green is that of the tangent.
            let tex = moved(&tile.channel(&anisotropy), |v| [1.0, 0.5, v, 1.0]);
            let texture = self.picture(&format!("{name}_{}", anisotropy.name), &tex, PngPixels::Rgb, anisotropy.fine, false, false);
            extensions.push(format!("\"KHR_materials_anisotropy\":{{\"anisotropyStrength\":1,\"anisotropyTexture\":{{\"index\":{texture}}}}}"));
        }
        let single = [
            ("transmission_weight", "KHR_materials_transmission", "transmission"),
            ("base_diffuse_roughness", "KHR_materials_diffuse_roughness", "diffuseRoughness"),
        ];
        for (input, extension, field) in single {
            if let Some(channel) = take_used(&mut channels, input) {
                self.uses(extension);
                let texture = self.channel(name, &tile, &channel);
                extensions.push(format!("\"{extension}\":{{\"{field}Factor\":1,\"{field}Texture\":{{\"index\":{texture}}}}}"));
            }
        }

        self.specular(name, &tile, &mut channels, &mut extensions);
        if let Some(weight) = take_used(&mut channels, "thin_film_weight") {
            self.thin_film(name, &tile, &weight, &mut channels, &mut extensions);
        }
        channels.extend(look.height());
        let graph = (!channels.is_empty()).then(|| self.graph(name, &tile, &channels, base, see_through));
        let extensions = if extensions.is_empty() { String::new() } else { format!(",\"extensions\":{{{}}}", extensions.join(",")) };
        let alpha = if see_through { ",\"alphaMode\":\"BLEND\"" } else { "" };
        let json = format!(
            ",\"metallicRoughnessTexture\":{{\"index\":{orm}}},\"metallicFactor\":1,\"roughnessFactor\":1}},\"occlusionTexture\":{{\"index\":{orm}}},\"normalTexture\":{{\"index\":{normal}}}{emission}{alpha}{extensions}"
        );
        Body { base: Some(base), json, graph }
    }

    /// The channels that have no place in glTF. `subsurface_weight` is one: the drafts for it need a transparent material,
    /// so programs that don't know them would draw a solid object as glass.
    fn graph(&mut self, name: &str, tile: &Tile, channels: &[Channel], base: usize, see_through: bool) -> (String, String) {
        let mut graph = Graph::default();
        // A graph belongs to the material that draws something from it.
        let kind = if see_through { "color4" } else { "color3" };
        let drawn = graph.image("base_color__image", kind, base);
        graph.output("base_color", kind, drawn, None);
        for channel in channels {
            let texture = self.channel(name, tile, channel);
            graph.channel(channel, texture);
        }
        let has = |name: &str| channels.iter().any(|c| c.standard && c.name == name);
        if has("subsurface_weight") && !has("subsurface_color") {
            let below = if see_through { graph.image("subsurface_color__image", "color3", base) } else { drawn };
            graph.output("subsurface_color", "color3", below, None);
        }
        (graph.nodes.join(","), graph.outputs.join(","))
    }

    /// How strong the reflection is, its colour, and the index of refraction, for which glTF has no picture.
    fn specular(&mut self, name: &str, tile: &Tile, channels: &mut Vec<Channel>, extensions: &mut Vec<String>) {
        if let Some(ior) = take_even(channels, tile, "specular_ior", 1.0) {
            self.uses("KHR_materials_ior");
            extensions.push(format!("\"KHR_materials_ior\":{{\"ior\":{ior}}}"));
        }
        let mut fields = Vec::new();
        // Only the alpha of its picture counts.
        if let Some(weight) = take(channels, "specular_weight") {
            let tex = moved(&tile.channel(&weight), |v| [1.0, 1.0, 1.0, v]);
            let texture = self.picture(&format!("{name}_specular_weight"), &tex, PngPixels::Rgba, weight.fine, false, false);
            fields.push(format!("\"specularTexture\":{{\"index\":{texture}}}"));
        }
        if let Some(color) = take(channels, "specular_color") {
            fields.push(format!("\"specularColorTexture\":{{\"index\":{}}}", self.channel(name, tile, &color)));
        }
        if !fields.is_empty() {
            self.uses("KHR_materials_specular");
            extensions.push(format!("\"KHR_materials_specular\":{{{}}}", fields.join(",")));
        }
    }

    /// The thin film, whose thickness is in micrometres in OpenPBR and in nanometres in glTF.
    fn thin_film(&mut self, name: &str, tile: &Tile, weight: &Channel, channels: &mut Vec<Channel>, extensions: &mut Vec<String>) {
        // What OpenPBR takes when nothing says otherwise.
        const THICKNESS: f32 = 0.5;
        const IOR: f32 = 1.4;
        let weight = self.channel(name, tile, weight);
        let ior = take_even(channels, tile, "thin_film_ior", 1.0).unwrap_or(IOR);
        let mut film = format!("\"iridescenceFactor\":1,\"iridescenceTexture\":{{\"index\":{weight}}},\"iridescenceIor\":{ior}");
        let is_thickness = |c: &Channel| c.standard && c.name == "thin_film_thickness" && c.range.0 >= 0.0;
        if let Some(at) = channels.iter().position(is_thickness) {
            let thickness = channels.remove(at);
            let (low, high) = (thickness.range.0 * 1000.0, thickness.range.1 * 1000.0);
            let texture = self.channel(name, tile, &thickness);
            film.push_str(&format!(
                ",\"iridescenceThicknessMinimum\":{low},\"iridescenceThicknessMaximum\":{high},\"iridescenceThicknessTexture\":{{\"index\":{texture}}}"
            ));
        } else {
            film.push_str(&format!(",\"iridescenceThicknessMaximum\":{}", THICKNESS * 1000.0));
        }
        self.uses("KHR_materials_iridescence");
        extensions.push(format!("\"KHR_materials_iridescence\":{{{film}}}"));
    }

    /// The coat, as the draft has it and as programs without the draft read it.
    fn coat(&mut self, name: &str, tile: &Tile, weight: &Channel, [roughness, color]: [Option<Channel>; 2], extensions: &mut Vec<String>) {
        let weight = self.channel(name, tile, weight);
        let (mut coat, mut clear) = (format!("\"coatFactor\":1,\"coatTexture\":{{\"index\":{weight}}}"), format!("\"clearcoatFactor\":1,\"clearcoatTexture\":{{\"index\":{weight}}}"));
        if let Some(roughness) = roughness {
            let texture = self.channel(name, tile, &roughness);
            coat.push_str(&format!(",\"coatRoughnessFactor\":1,\"coatRoughnessTexture\":{{\"index\":{texture}}}"));
            clear.push_str(&format!(",\"clearcoatRoughnessFactor\":1,\"clearcoatRoughnessTexture\":{{\"index\":{texture}}}"));
        } else {
            coat.push_str(",\"coatRoughnessFactor\":0.1");
            clear.push_str(",\"clearcoatRoughnessFactor\":0.1");
        }
        if let Some(color) = color {
            let texture = self.channel(name, tile, &color);
            coat.push_str(&format!(",\"coatColorTexture\":{{\"index\":{texture}}}"));
        }
        self.uses("KHR_materials_coat");
        self.uses("KHR_materials_clearcoat");
        extensions.push(format!("\"KHR_materials_coat\":{{{coat}}},\"KHR_materials_clearcoat\":{{{clear}}}"));
    }

    /// The fuzz, as the draft has it and as programs without the draft read it.
    fn fuzz(&mut self, name: &str, tile: &Tile, weight: &Channel, [roughness, color]: [Option<Channel>; 2], extensions: &mut Vec<String>) {
        let mut sheen = tile.channel(weight);
        let texture = self.channel_tex(name, &sheen, weight);
        let mut fuzz = format!("\"fuzzFactor\":1,\"fuzzTexture\":{{\"index\":{texture}}}");
        // Sheen has one colour for how much there is and what colour it has, with its roughness in the alpha.
        if let Some(color) = &color {
            let color_tex = tile.channel(color);
            let texture = self.channel_tex(name, &color_tex, color);
            fuzz.push_str(&format!(",\"fuzzColorTexture\":{{\"index\":{texture}}}"));
            let n = sheen.data.len().min(color_tex.data.len());
            if n >= 16_384 {
                let dst = sheen.data.as_mut_ptr() as usize;
                let src = &color_tex.data;
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    for i in beg..end {
                        let px = &mut *dp.add(i);
                        let c = src[i];
                        px[0] *= c[0];
                        px[1] *= c[1];
                        px[2] *= c[2];
                    }
                });
            } else {
                sheen.data.iter_mut().zip(&color_tex.data).for_each(|(px, color)| (0..3).for_each(|k| px[k] *= color[k]));
            }
        }
        if let Some(roughness) = &roughness {
            let rough_tex = tile.channel(roughness);
            let n = sheen.data.len().min(rough_tex.data.len());
            if n >= 16_384 {
                let dst = sheen.data.as_mut_ptr() as usize;
                let src = &rough_tex.data;
                crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    for i in beg..end {
                        (*dp.add(i))[3] = src[i][0];
                    }
                });
            } else {
                sheen.data.iter_mut().zip(&rough_tex.data).for_each(|(px, roughness)| px[3] = roughness[0]);
            }
        }
        let pixels = if roughness.is_some() { PngPixels::Rgba } else { PngPixels::Rgb };
        let sheen = self.picture(&format!("{name}_sheen_color"), &sheen, pixels, roughness.as_ref().is_some_and(|r| r.fine), true, false);
        let mut fallback = format!("\"sheenColorFactor\":[1,1,1],\"sheenColorTexture\":{{\"index\":{sheen}}}");
        if roughness.is_some() {
            fuzz.push_str(&format!(",\"fuzzRoughnessFactor\":1,\"fuzzRoughnessTexture\":{{\"index\":{sheen}}}"));
            fallback.push_str(&format!(",\"sheenRoughnessFactor\":1,\"sheenRoughnessTexture\":{{\"index\":{sheen}}}"));
        } else {
            fuzz.push_str(",\"fuzzRoughnessFactor\":0.5");
            fallback.push_str(",\"sheenRoughnessFactor\":0.5");
        }
        self.uses("KHR_materials_fuzz");
        self.uses("KHR_materials_sheen");
        extensions.push(format!("\"KHR_materials_fuzz\":{{{fuzz}}},\"KHR_materials_sheen\":{{{fallback}}}"));
    }
}
