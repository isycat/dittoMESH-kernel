//! What the materials of an imported file look like: plain colours, and the pictures that lie in the file itself.

use std::sync::Arc;

use super::{FbxNode, FbxProp, Json, fbx_number, fbx_prop_f64_triple};

/// Channels are linear, as both glTF and FBX store them.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedMaterial {
    /// With opacity, which counts only if the material is not `opaque`.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub opaque: bool,
    /// The places of its pictures in [`ImportedMaterials::pictures`]. The values above multiply them.
    pub base_picture: Option<u32>,
    /// Roughness in green and metal in blue.
    pub metal_rough_picture: Option<u32>,
    /// In red.
    pub occlusion_picture: Option<u32>,
    pub normal_picture: Option<u32>,
    pub emissive_picture: Option<u32>,
}

impl Default for ImportedMaterial {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            opaque: true,
            base_picture: None,
            metal_rough_picture: None,
            occlusion_picture: None,
            normal_picture: None,
            emissive_picture: None,
        }
    }
}

/// A picture as it lies in the file: PNG, JPEG, WebP or another format, not decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedPicture {
    /// With an ending that tells the format.
    pub name: String,
    pub bytes: Vec<u8>,
}

/// The materials of the file that a mesh was read from, until [`crate::Mesh`] is told to let go of them.
#[derive(Debug, Clone, Default)]
pub struct ImportedMaterials {
    /// One for each material slot, None where the file says nothing.
    pub slots: Vec<Option<ImportedMaterial>>,
    /// Shared by all meshes of the file.
    pub pictures: Arc<Vec<ImportedPicture>>,
}

impl ImportedMaterials {
    pub fn slot(&self, slot: usize) -> Option<&ImportedMaterial> {
        self.slots.get(slot)?.as_ref()
    }

    /// Those of the slots that `used` lists, in this order.
    pub(super) fn only(&self, used: &[u32]) -> Self {
        Self { slots: used.iter().map(|&slot| self.slot(slot as usize).cloned()).collect(), pictures: self.pictures.clone() }
    }
}

fn ending(bytes: &[u8]) -> &'static str {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => "png",
        [0xff, 0xd8, ..] => "jpg",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "webp",
        _ => "bin",
    }
}

/// Reads the pictures of a `.glb` that its materials use, each once.
struct Pictures<'a> {
    root: &'a Json,
    bin: &'a [u8],
    /// The image that each picture was made from.
    images: Vec<usize>,
    found: Vec<ImportedPicture>,
}

impl Pictures<'_> {
    /// The picture that `owner` names under `key`.
    fn of(&mut self, owner: Option<&Json>, key: &str) -> Option<u32> {
        let list = |key: &str| self.root.get(key).and_then(Json::as_arr);
        let texture = list("textures")?.get(owner?.get(key)?.get("index")?.as_usize()?)?;
        let webp = texture.get("extensions").and_then(|e| e.get("EXT_texture_webp")).and_then(|w| w.get("source"));
        let at = webp.or_else(|| texture.get("source"))?.as_usize()?;
        if let Some(known) = self.images.iter().position(|&image| image == at) {
            return Some(known as u32);
        }
        let image = list("images")?.get(at)?;
        let view = list("bufferViews")?.get(image.get("bufferView")?.as_usize()?)?;
        let first = view.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let bytes = self.bin.get(first..first.checked_add(view.get("byteLength")?.as_usize()?)?)?.to_vec();
        let name = image.get("name").and_then(Json::as_str).map(str::trim).filter(|name| !name.is_empty());
        let mut name = name.map_or_else(|| format!("picture_{at}"), str::to_string);
        let ending = ending(&bytes);
        if name.rsplit_once('.').is_none_or(|(_, had)| !had.eq_ignore_ascii_case(ending)) {
            name = format!("{name}.{ending}");
        }
        self.images.push(at);
        self.found.push(ImportedPicture { name, bytes });
        Some(self.found.len() as u32 - 1)
    }
}

fn number(owner: Option<&Json>, key: &str, otherwise: f32) -> f32 {
    owner.and_then(|o| o.get(key)).and_then(Json::as_f64).map_or(otherwise, |v| v as f32)
}

fn channels<const N: usize>(owner: Option<&Json>, key: &str, otherwise: [f32; N]) -> [f32; N] {
    let values = owner.and_then(|o| o.get(key)).and_then(Json::as_arr).unwrap_or(&[]);
    std::array::from_fn(|k| values.get(k).and_then(Json::as_f64).map_or(otherwise[k], |v| v as f32))
}

pub(super) fn of_gltf(root: &Json, bin: &[u8]) -> ImportedMaterials {
    let mut pictures = Pictures { root, bin, images: Vec::new(), found: Vec::new() };
    let mut read = |material: &Json| {
        let look = material.get("pbrMetallicRoughness");
        let extension = |name: &str| material.get("extensions").and_then(|e| e.get(name));
        let glow = number(extension("KHR_materials_emissive_strength"), "emissiveStrength", 1.0);
        let mut read = ImportedMaterial {
            base_color: channels(look, "baseColorFactor", [1.0; 4]),
            metallic: number(look, "metallicFactor", 1.0),
            roughness: number(look, "roughnessFactor", 1.0),
            emissive: channels(Some(material), "emissiveFactor", [0.0; 3]).map(|c| c * glow),
            normal_scale: number(material.get("normalTexture"), "scale", 1.0),
            occlusion_strength: number(material.get("occlusionTexture"), "strength", 1.0),
            opaque: material.get("alphaMode").and_then(Json::as_str).is_none_or(|mode| mode == "OPAQUE"),
            base_picture: pictures.of(look, "baseColorTexture"),
            metal_rough_picture: pictures.of(look, "metallicRoughnessTexture"),
            occlusion_picture: pictures.of(Some(material), "occlusionTexture"),
            normal_picture: pictures.of(Some(material), "normalTexture"),
            emissive_picture: pictures.of(Some(material), "emissiveTexture"),
        };
        // Older files describe shine instead of metal. Its strength per texel has no place here.
        if let (None, Some(shine)) = (look, extension("KHR_materials_pbrSpecularGlossiness")) {
            read.base_color = channels(Some(shine), "diffuseFactor", [1.0; 4]);
            read.base_picture = pictures.of(Some(shine), "diffuseTexture");
            read.metallic = 0.0;
            read.roughness = 1.0 - number(Some(shine), "glossinessFactor", 1.0);
        }
        Some(read)
    };
    let slots = root.get("materials").and_then(Json::as_arr).unwrap_or(&[]).iter().map(&mut read).collect();
    ImportedMaterials { slots, pictures: Arc::new(pictures.found) }
}

/// The plain colours of an FBX material. `template` has the values that its file leaves out. The format knows neither
/// metal nor roughness, and what programs put in their place differs, so these stay as on an unpainted mesh.
pub(super) fn of_fbx(material: &FbxNode, template: Option<&FbxNode>) -> ImportedMaterial {
    let (mut diffuse, mut diffuse_factor) = ([0.8; 3], 1.0);
    let (mut glow, mut glow_factor) = ([0.0; 3], 1.0);
    for property in [template, Some(material)].into_iter().flatten().flat_map(properties) {
        let Some(FbxProp::Str(name)) = property.props.first() else { continue };
        let triple = |into: &mut [f64; 3]| *into = fbx_prop_f64_triple(property).unwrap_or(*into);
        let single = |into: &mut f64| *into = property.props.last().and_then(fbx_number).unwrap_or(*into);
        match name.as_str() {
            "DiffuseColor" => triple(&mut diffuse),
            "DiffuseFactor" => single(&mut diffuse_factor),
            "EmissiveColor" => triple(&mut glow),
            "EmissiveFactor" => single(&mut glow_factor),
            _ => {}
        }
    }
    let [r, g, b] = diffuse.map(|c| (c * diffuse_factor).clamp(0.0, 1.0) as f32);
    ImportedMaterial { base_color: [r, g, b, 1.0], emissive: glow.map(|c| (c * glow_factor).max(0.0) as f32), ..Default::default() }
}

fn properties(node: &FbxNode) -> impl Iterator<Item = &FbxNode> {
    node.children.iter().filter(|n| n.name == "Properties70").flat_map(|n| &n.children)
}

/// The values that the materials of a file have unless they say otherwise.
pub(super) fn fbx_template(roots: &[FbxNode]) -> Option<&FbxNode> {
    let is_material = |n: &&FbxNode| n.name == "ObjectType" && matches!(n.props.first(), Some(FbxProp::Str(kind)) if kind == "Material");
    let kind = roots.iter().find(|n| n.name == "Definitions")?.children.iter().find(is_material)?;
    kind.children.iter().find(|n| n.name == "PropertyTemplate")
}
