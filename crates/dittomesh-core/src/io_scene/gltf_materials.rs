//! The materials of a `.glb`: one for every material slot of the mesh, in the order of the slots.

use super::{SceneMaps, SlotPart, json_escape, push_bv};
use crate::fill_maps::PackedPbrMaps;
use crate::image_io;
use crate::material_graph::{PbrTextureSet, Tex2D};
use crate::scene::Mesh;

/// What a material without textures looks like, the same as an unpainted mesh.
const PLAIN: &str = ",\"pbrMetallicRoughness\":{\"metallicFactor\":0,\"roughnessFactor\":0.5}";

/// Parts of the file's JSON. Each begins with a comma, or is empty.
pub(super) struct Materials {
    /// Whether the file has materials at all.
    pub(super) any: bool,
    pub(super) extensions: String,
    pub(super) json: String,
}

struct Writer<'a> {
    bin: &'a mut Vec<u8>,
    views: &'a mut Vec<String>,
    use_webp: bool,
    images: Vec<String>,
    textures: Vec<String>,
    extensions: Vec<&'static str>,
}

/// Writes the materials of `mesh`, and their textures into `bin`.
pub(super) fn write(mesh: &Mesh, parts: &[SlotPart], maps: &SceneMaps, use_webp: bool, bin: &mut Vec<u8>, views: &mut Vec<String>) -> Materials {
    let shown = parts.iter().map(|part| part.slot as usize + 1).max().unwrap_or(1);
    let painted = !matches!(maps, SceneMaps::None);
    if !painted && mesh.material_names.is_empty() && shown == 1 {
        return Materials { any: false, extensions: String::new(), json: String::new() };
    }
    let mut writer = Writer { bin, views, use_webp, images: Vec::new(), textures: Vec::new(), extensions: Vec::new() };
    let count = shown.max(mesh.material_names.len());
    let looks: Vec<String> = match maps {
        SceneMaps::None => vec![PLAIN.to_string(); count],
        SceneMaps::One(set) => vec![writer.look(set); count],
        SceneMaps::Slots(slots) => {
            // Slots with the same maps share their textures. Unpacked maps are large, so there is one set at a time.
            let mut written: Vec<(&PackedPbrMaps, String)> = Vec::new();
            (0..count as u32)
                .map(|slot| {
                    let Some(maps) = slots.of(slot) else { return PLAIN.to_string() };
                    if let Some((_, look)) = written.iter().find(|(other, _)| *other == maps) {
                        return look.clone();
                    }
                    let set = maps.to_pbr();
                    let look = if (maps.width, maps.height) == (1, 1) { flat_look(&set) } else { writer.look(&set) };
                    written.push((maps, look.clone()));
                    look
                })
                .collect()
        }
        SceneMaps::Layers(stacks) => (0..count as u32)
            .map(|slot| {
                let set = crate::slot_part::set_for(stacks, slot);
                set.map_or_else(|| PLAIN.to_string(), |set| writer.look(&stacks[set].1.composite.to_pbr()))
            })
            .collect(),
    };
    let name = |slot: usize| match mesh.material_names.get(slot) {
        Some(name) => json_escape(name),
        None if count == 1 => "Material".to_string(),
        None => format!("Material_{slot}"),
    };
    let materials: Vec<String> = looks.iter().enumerate().map(|(slot, look)| format!("{{\"name\":\"{}\"{look}}}", name(slot))).collect();
    let mut json = format!(",\"materials\":[{}]", materials.join(","));
    if !writer.textures.is_empty() {
        json.push_str(&format!(",\"textures\":[{}],\"images\":[{}]", writer.textures.join(","), writer.images.join(",")));
    }
    Materials { any: true, extensions: writer.extensions_json(), json }
}

/// The look of a material that is the same all over, without textures.
fn flat_look(set: &PbrTextureSet) -> String {
    let ([r, g, b, _], [er, eg, eb, _]) = (set.base_color.data[0], set.emissive.data[0]);
    let (metallic, roughness) = (set.metallic.data[0][0], set.roughness.data[0][0]);
    let glow = if er.max(eg).max(eb) > 1e-3 { format!(",\"emissiveFactor\":[{er},{eg},{eb}]") } else { String::new() };
    format!(",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{r},{g},{b},1],\"metallicFactor\":{metallic},\"roughnessFactor\":{roughness}}}{glow}")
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
        let required = if self.use_webp { ",\"extensionsRequired\":[\"EXT_texture_webp\"]" } else { "" };
        format!(",\"extensionsUsed\":[{}]{required}", used.join(","))
    }

    /// Embeds a picture and returns the number of its texture.
    fn texture(&mut self, tex: &Tex2D, srgb: bool) -> usize {
        let tex = tex.flipped_v();
        let (encoded, mime) = if self.use_webp {
            self.uses("EXT_texture_webp");
            (image_io::encode_webp_lossless(&tex, srgb), "image/webp")
        } else {
            (image_io::encode_png(&tex, false, srgb), "image/png")
        };
        let view = push_bv(self.bin, self.views, &encoded, None);
        let image = self.images.len();
        self.images.push(format!("{{\"bufferView\":{view},\"mimeType\":\"{mime}\"}}"));
        self.textures.push(if self.use_webp {
            format!("{{\"extensions\":{{\"EXT_texture_webp\":{{\"source\":{image}}}}}}}")
        } else {
            format!("{{\"source\":{image}}}")
        });
        self.textures.len() - 1
    }

    /// Everything of a material but its name, with the maps of `set` as textures.
    fn look(&mut self, set: &PbrTextureSet) -> String {
        let find_custom = |names: &[&str]| -> Option<&Tex2D> {
            set.custom.iter().find_map(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                if names.iter().any(|&n| kl == n) { Some(v) } else { None }
            })
        };
        let opacity_custom = find_custom(&["opacity"]);
        let mut base_for_glb = set.base_color.clone();
        let mut has_alpha = false;
        for (i, p) in base_for_glb.data.iter_mut().enumerate() {
            if let Some(op) = opacity_custom {
                let a = op.data.get(i).map_or(p[3], |o| o[0]).clamp(0.0, 1.0);
                p[3] = a;
            }
            if p[3] < 0.995 {
                has_alpha = true;
            }
        }
        let bc_tex = self.texture(&base_for_glb, true);
        // glTF standard ORM packing: R = AO, G = Roughness, B = Metallic, A = 1
        let mut orm = Tex2D::new(set.roughness.width, set.roughness.height, [1.0, 0.5, 0.0, 1.0]);
        for i in 0..orm.data.len() {
            let ao = set.ao.data.get(i).map_or(1.0, |p| p[0]);
            let rg = set.roughness.data.get(i).map_or(0.5, |p| p[0]);
            let mt = set.metallic.data.get(i).map_or(0.0, |p| p[0]);
            orm.data[i] = [ao, rg, mt, 1.0];
        }
        let orm_tex = self.texture(&orm, false);
        let nrm_tex = self.texture(&set.normal, false);
        let has_emissive = set.emissive.data.iter().any(|p| p[0] > 1e-3 || p[1] > 1e-3 || p[2] > 1e-3);
        let em_part = if has_emissive {
            let em_tex = self.texture(&set.emissive, true);
            format!(",\"emissiveTexture\":{{\"index\":{em_tex}}},\"emissiveFactor\":[1,1,1]")
        } else {
            String::new()
        };

        let mut mat_exts: Vec<String> = Vec::new();
        if let Some(coat_tex_data) = find_custom(&["coat", "clearcoat"]) {
            if coat_tex_data.data.iter().any(|p| p[0] > 1e-3) {
                self.uses("KHR_materials_clearcoat");
                let cc_tex = self.texture(coat_tex_data, false);
                let mut cc_fields = format!("\"clearcoatFactor\":1,\"clearcoatTexture\":{{\"index\":{cc_tex}}}");
                if let Some(cr_data) = find_custom(&["coat_roughness", "coat roughness", "clearcoat_roughness"]) {
                    let mut cr_g = Tex2D::new(cr_data.width, cr_data.height, [0.0, 0.1, 0.0, 1.0]);
                    for (dst, src) in cr_g.data.iter_mut().zip(cr_data.data.iter()) {
                        let v = src[0].clamp(0.0, 1.0);
                        *dst = [v, v, v, 1.0];
                    }
                    let cr_tex = self.texture(&cr_g, false);
                    cc_fields.push_str(&format!(
                        ",\"clearcoatRoughnessFactor\":1,\"clearcoatRoughnessTexture\":{{\"index\":{cr_tex}}}"
                    ));
                } else {
                    cc_fields.push_str(",\"clearcoatRoughnessFactor\":0.1");
                }
                mat_exts.push(format!("\"KHR_materials_clearcoat\":{{{cc_fields}}}"));
            }
        }
        if let Some(sheen_data) = find_custom(&["sheen", "fuzz"]) {
            if sheen_data.data.iter().any(|p| p[0] > 1e-3) {
                self.uses("KHR_materials_sheen");
                let sh_tex = self.texture(sheen_data, true);
                mat_exts.push(format!(
                    "\"KHR_materials_sheen\":{{\"sheenColorFactor\":[1,1,1],\"sheenRoughnessFactor\":0.5,\"sheenColorTexture\":{{\"index\":{sh_tex}}}}}"
                ));
            }
        }
        // No glTF extension covers subsurface yet: KHR_materials_diffuse_transmission is for thin sheets and would make
        // a solid object translucent. `extras` keeps the painted weight for readers that look for it (red channel).
        let extras_part = match find_custom(&["subsurface"]) {
            Some(sss) if sss.data.iter().any(|p| p[0] > 1e-3) => {
                let sss_tex = self.texture(sss, false);
                format!(",\"extras\":{{\"open_pbr_surface\":{{\"subsurface_weight\":1,\"subsurface_weight_texture\":{{\"index\":{sss_tex}}}}}}}")
            }
            _ => String::new(),
        };
        let mat_ext_part = if mat_exts.is_empty() {
            String::new()
        } else {
            format!(",\"extensions\":{{{}}}", mat_exts.join(","))
        };
        let alpha_part = if has_alpha { ",\"alphaMode\":\"BLEND\"" } else { "" };
        format!(
            ",\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":{bc_tex}}},\"metallicRoughnessTexture\":{{\"index\":{orm_tex}}},\"metallicFactor\":1,\"roughnessFactor\":1}},\"occlusionTexture\":{{\"index\":{orm_tex}}},\"normalTexture\":{{\"index\":{nrm_tex}}}{em_part}{alpha_part}{mat_ext_part}{extras_part}"
        )
    }
}
