//! What a material shows, under the names that other programs know: those of OpenPBR, and the user's own for the rest.

use super::SceneMaps;
use crate::det_hash::DetHashSet;
use crate::fill_maps::PackedPbrMaps;
use crate::image_io::{PngPixels, encode_png_as_flipped};
use crate::material_graph::{ColorDepth, ColorSpace, PbrTextureSet, Tex2D};
use crate::material_layers::MaterialLayerStack;
use std::borrow::Cow;

/// The types that a channel can have in MaterialX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Float,
    /// Pictures of it are in sRGB.
    Color3,
    /// Three plain numbers.
    Vector3,
}

impl Kind {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Color3 => "color3",
            Self::Vector3 => "vector3",
        }
    }
}

/// An input of `open_pbr_surface` that a channel of the user's can drive.
struct Input {
    name: &'static str,
    kind: Kind,
    /// Whether it goes from 0 to 1.
    unit: bool,
    /// Other names for it, without spaces and underscores.
    also: &'static [&'static str],
}

const fn input(name: &'static str, kind: Kind, unit: bool, also: &'static [&'static str]) -> Input {
    Input { name, kind, unit, also }
}

/// MaterialX 1.39.
const INPUTS: &[Input] = &[
    input("base_weight", Kind::Float, true, &[]),
    input("base_diffuse_roughness", Kind::Float, true, &["diffuseroughness"]),
    input("specular_weight", Kind::Float, true, &[]),
    input("specular_color", Kind::Color3, true, &[]),
    input("specular_ior", Kind::Float, false, &["ior"]),
    input("specular_roughness_anisotropy", Kind::Float, true, &["anisotropy", "specularanisotropy"]),
    input("transmission_weight", Kind::Float, true, &["transmission"]),
    input("transmission_color", Kind::Color3, true, &[]),
    input("transmission_depth", Kind::Float, false, &[]),
    input("transmission_scatter", Kind::Color3, true, &[]),
    input("transmission_scatter_anisotropy", Kind::Float, false, &[]),
    input("transmission_dispersion_scale", Kind::Float, true, &[]),
    input("transmission_dispersion_abbe_number", Kind::Float, false, &[]),
    input("subsurface_weight", Kind::Float, true, &["subsurface"]),
    input("subsurface_color", Kind::Color3, true, &[]),
    input("subsurface_radius", Kind::Float, false, &[]),
    input("subsurface_radius_scale", Kind::Color3, true, &[]),
    input("subsurface_scatter_anisotropy", Kind::Float, false, &[]),
    input("fuzz_weight", Kind::Float, true, &["fuzz", "sheen"]),
    input("fuzz_color", Kind::Color3, true, &["sheencolor"]),
    input("fuzz_roughness", Kind::Float, true, &["sheenroughness"]),
    input("coat_weight", Kind::Float, true, &["coat", "clearcoat"]),
    input("coat_color", Kind::Color3, true, &["clearcoatcolor"]),
    input("coat_roughness", Kind::Float, true, &["clearcoatroughness"]),
    input("coat_roughness_anisotropy", Kind::Float, true, &["coatanisotropy"]),
    input("coat_ior", Kind::Float, false, &["clearcoatior"]),
    input("coat_darkening", Kind::Float, true, &[]),
    input("thin_film_weight", Kind::Float, true, &["thinfilm"]),
    input("thin_film_thickness", Kind::Float, false, &[]),
    input("thin_film_ior", Kind::Float, false, &[]),
    input("geometry_opacity", Kind::Float, true, &["opacity"]),
];

/// Names that every material has already.
const TAKEN: &[&str] = &[
    "base_color",
    "base_metalness",
    "specular_roughness",
    "geometry_normal",
    "emission_color",
    "emission_luminance",
    "ambient_occlusion",
    "height",
];

/// The maps of every material, by the codes of `Composite::channel`.
pub(super) const BASE_COLOR: u32 = 0;
pub(super) const METALNESS: u32 = 1;
pub(super) const ROUGHNESS: u32 = 2;
pub(super) const HEIGHT: u32 = 3;
pub(super) const NORMAL: u32 = 4;
pub(super) const OCCLUSION: u32 = 5;
pub(super) const EMISSION: u32 = 6;

/// A channel that the user added.
#[derive(Debug, Clone)]
pub(super) struct Channel {
    /// The input of OpenPBR that it drives, or the user's name in the letters that MaterialX allows.
    pub(super) name: String,
    /// The name that the user gave. Empty for the height, which every material has.
    pub(super) label: String,
    /// Whether `name` is one of OpenPBR's.
    pub(super) standard: bool,
    pub(super) kind: Kind,
    /// What black and white stand for in a picture of it.
    pub(super) range: (f32, f32),
    /// Whether 256 steps are too few for it.
    pub(super) fine: bool,
    /// Its number when it has the same value everywhere.
    pub(super) flat: bool,
    /// The largest number in it.
    pub(super) most: f32,
}

/// Where what a material shows comes from.
#[derive(Clone, Copy)]
pub(super) enum Look<'a> {
    Set(&'a PbrTextureSet),
    Packed(&'a PackedPbrMaps),
    Layers(&'a MaterialLayerStack),
}

impl PartialEq for Look<'_> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Set(a), Self::Set(b)) => std::ptr::eq(*a, *b),
            (Self::Packed(a), Self::Packed(b)) => a == b,
            (Self::Layers(a), Self::Layers(b)) => std::ptr::eq(*a, *b),
            _ => false,
        }
    }
}

impl<'a> SceneMaps<'a> {
    /// What the material of a slot shows. None without paint.
    pub(super) fn look(&self, slot: u32) -> Option<Look<'a>> {
        match *self {
            SceneMaps::None => None,
            SceneMaps::One(set) => Some(Look::Set(set)),
            SceneMaps::Slots(slots) => slots.of(slot).map(Look::Packed),
            SceneMaps::Layers(stacks) => crate::slot_part::set_for(stacks, slot).map(|set| Look::Layers(stacks[set].1)),
        }
    }
}

impl<'a> Look<'a> {
    /// How many UV tiles it has, across and up.
    pub(super) fn grid(&self) -> (u32, u32) {
        match self {
            Self::Layers(stack) => (stack.udim_cols.max(1), stack.udim_rows.max(1)),
            _ => (1, 1),
        }
    }

    /// Whether it has no pictures, only one value for each channel.
    pub(super) fn is_flat(&self) -> bool {
        matches!(self, Self::Packed(maps) if (maps.width, maps.height) == (1, 1))
    }

    /// The largest number of its glow, which pictures leave out: they end at 1.
    pub(super) fn glow(&self) -> f32 {
        let most = |values: &mut dyn Iterator<Item = &f32>| values.copied().filter(|v| v.is_finite()).fold(0.0, f32::max);
        match self {
            Self::Set(set) => most(&mut set.emissive.data.iter().flat_map(|px| &px[..3])),
            Self::Packed(maps) => {
                if maps.emissive.is_empty() || !maps.glow.is_finite() {
                    return 0.0;
                }
                let max_b = maps.emissive.iter().fold(0u32, |acc, &px| {
                    acc.max((px >> 16) & 0xFF).max((px >> 8) & 0xFF).max(px & 0xFF)
                });
                (max_b as f32 * (1.0 / 255.0) * maps.glow).max(0.0)
            }
            Self::Layers(stack) => most(&mut stack.composite.emissive.data.iter().flatten()),
        }
    }

    /// Whether the base colour itself is transparent somewhere.
    pub(super) fn is_see_through(&self) -> bool {
        let base = match self {
            Self::Set(set) => &set.base_color,
            Self::Packed(_) => return false,
            Self::Layers(stack) => &stack.composite.base_color,
        };
        base.data.iter().any(|px| px[3] < 0.995)
    }

    fn customs(&self) -> impl Iterator<Item = (&'a String, &'a Tex2D)> + use<'a> {
        let customs = match *self {
            Self::Set(set) => Some(&set.custom),
            Self::Packed(_) => None,
            Self::Layers(stack) => Some(&stack.composite.custom),
        };
        customs.into_iter().flatten().filter(|(_, tex)| !tex.data.is_empty())
    }

    /// The channels that the user added, each with a name of its own.
    pub(super) fn channels(&self) -> Vec<Channel> {
        let mut taken: DetHashSet<String> = TAKEN.iter().map(|name| plain(name)).collect();
        let mut out = Vec::new();
        for (label, tex) in self.customs() {
            let spec = match self {
                Self::Layers(stack) => stack.custom_channels.get(label),
                _ => None,
            };
            let name = plain(label);
            let input = INPUTS.iter().find(|input| plain(input.name) == name || input.also.contains(&name.as_str()));
            let input = input.filter(|input| taken.insert(plain(input.name)));
            let kind = input.map_or_else(|| kind_of(tex, spec.map(|s| (s.color_depth, s.color_space))), |input| input.kind);
            let (mut low, mut high) = (0.0f32, 1.0f32);
            let mut most = f32::NEG_INFINITY;
            for v in tex.data.iter().flat_map(|px| if kind == Kind::Float { &px[..1] } else { &px[..3] }).filter(|v| v.is_finite()) {
                (low, high, most) = (low.min(*v), high.max(*v), most.max(*v));
            }
            if input.is_some_and(|input| input.unit) {
                (low, high) = (0.0, 1.0);
            }
            let first = tex.data[0];
            out.push(Channel {
                name: input.map_or_else(|| own_name(label, &mut taken), |input| input.name.to_string()),
                label: label.clone(),
                standard: input.is_some(),
                kind,
                range: (low, high),
                fine: (low, high) != (0.0, 1.0) || spec.is_some_and(|s| !matches!(s.color_depth, ColorDepth::U8Srgb | ColorDepth::U8Linear)),
                flat: tex.data.iter().all(|px| px[..3] == first[..3]),
                most,
            });
        }
        out
    }

    /// The height, if there is any.
    pub(super) fn height(&self) -> Option<Channel> {
        const NONE: f32 = 0.5;
        let (first, low, high, most, flat) = match *self {
            Self::Packed(maps) => {
                if maps.aorm.is_empty() {
                    return None;
                }
                let first_b = (maps.aorm[0] >> 24) & 0xFF;
                let mut min_b = first_b;
                let mut max_b = first_b;
                let mut is_flat = true;
                for &px in &maps.aorm[1..] {
                    let b = (px >> 24) & 0xFF;
                    if b != first_b { is_flat = false; }
                    if b < min_b { min_b = b; }
                    if b > max_b { max_b = b; }
                }
                let first = first_b as f32 * (1.0 / 255.0);
                let low = (min_b as f32 * (1.0 / 255.0)).min(0.0);
                let high = (max_b as f32 * (1.0 / 255.0)).max(1.0);
                let most = max_b as f32 * (1.0 / 255.0);
                (first, low, high, most, is_flat)
            }
            Self::Set(set) => {
                let first = set.height.data.first()?[0];
                let (mut low, mut high, mut most, mut is_flat) = (0.0f32, 1.0f32, f32::NEG_INFINITY, true);
                for px in &set.height.data {
                    let v = px[0];
                    if v != first { is_flat = false; }
                    if v.is_finite() {
                        (low, high, most) = (low.min(v), high.max(v), most.max(v));
                    }
                }
                (first, low, high, most, is_flat)
            }
            Self::Layers(stack) => {
                let data = &stack.composite.height.data;
                let first = data.first()?[0];
                let (mut low, mut high, mut most, mut is_flat) = (0.0f32, 1.0f32, f32::NEG_INFINITY, true);
                for &[v] in data {
                    if v != first { is_flat = false; }
                    if v.is_finite() {
                        (low, high, most) = (low.min(v), high.max(v), most.max(v));
                    }
                }
                (first, low, high, most, is_flat)
            }
        };
        let fine = !matches!(self, Self::Packed(_));
        let is_none = flat && (first - NONE).abs() < 1.0 / 255.0;
        (!is_none).then(|| Channel { name: "height".into(), label: String::new(), standard: false, kind: Kind::Float, range: (low, high), fine, flat, most })
    }

    /// What it shows on one UV tile.
    pub(super) fn tile(self, tile: (u32, u32)) -> Tile<'a> {
        let set = match self {
            Self::Set(set) => Some(Cow::Borrowed(set)),
            Self::Packed(maps) => Some(Cow::Owned(maps.to_pbr())),
            Self::Layers(_) => None,
        };
        Tile { look: self, set, tile }
    }
}

/// The maps of a look on one UV tile, with V up like all textures here.
pub(super) struct Tile<'a> {
    look: Look<'a>,
    set: Option<Cow<'a, PbrTextureSet>>,
    tile: (u32, u32),
}

impl Tile<'_> {
    pub(super) fn map(&self, code: u32) -> Tex2D {
        let found = match (&self.look, &self.set) {
            (Look::Layers(stack), _) => stack.extract_udim_tile_tex(code, self.tile.0, self.tile.1),
            (_, Some(set)) => Some(match code {
                BASE_COLOR => set.base_color.clone(),
                METALNESS => set.metallic.clone(),
                ROUGHNESS => set.roughness.clone(),
                HEIGHT => set.height.clone(),
                NORMAL => set.normal.clone(),
                OCCLUSION => set.ao.clone(),
                _ => set.emissive.clone(),
            }),
            _ => None,
        };
        let blank = match code {
            BASE_COLOR | ROUGHNESS | HEIGHT => [0.5, 0.5, 0.5, 1.0],
            NORMAL => PbrTextureSet::DEFAULT_NORMAL,
            OCCLUSION => PbrTextureSet::DEFAULT_AO,
            _ => PbrTextureSet::DEFAULT_EMISSIVE,
        };
        found.filter(|tex| !tex.data.is_empty()).unwrap_or_else(|| Tex2D::new(1, 1, blank))
    }

    /// The glow, with its brightest number at 1 when that is more.
    pub(super) fn emission(&self, strength: f32) -> Tex2D {
        let mut tex = self.map(EMISSION);
        let inv = 1.0 / strength;
        let n = tex.data.len();
        if n >= 16_384 {
            let dst = tex.data.as_mut_ptr() as usize;
            crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                let dp = dst as *mut [f32; 4];
                for i in beg..end {
                    let px = *dp.add(i);
                    *dp.add(i) = [px[0] * inv, px[1] * inv, px[2] * inv, 1.0];
                }
            });
        } else {
            tex.data.iter_mut().for_each(|px| *px = [px[0] * inv, px[1] * inv, px[2] * inv, 1.0]);
        }
        tex
    }

    /// A channel as its picture holds it, from 0 to 1.
    pub(super) fn channel(&self, channel: &Channel) -> Tex2D {
        let mut tex = if channel.label.is_empty() {
            self.map(HEIGHT)
        } else {
            let Some((_, whole)) = self.look.customs().find(|(label, _)| **label == channel.label) else { return Tex2D::new_gray(1, 1, 0.0) };
            match self.look {
                Look::Layers(stack) => stack.tile_of(whole, self.tile),
                _ => whole.clone(),
            }
        };
        let (low, high) = channel.range;
        let inv_span = 1.0 / (high - low);
        let gray = channel.kind == Kind::Float;
        let n = tex.data.len();
        if n >= 16_384 {
            let dst = tex.data.as_mut_ptr() as usize;
            crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                let dp = dst as *mut [f32; 4];
                if gray {
                    for i in beg..end {
                        let r = (((*dp.add(i))[0] - low) * inv_span).clamp(0.0, 1.0);
                        *dp.add(i) = [r, r, r, 1.0];
                    }
                } else {
                    for i in beg..end {
                        let px = *dp.add(i);
                        *dp.add(i) = [
                            ((px[0] - low) * inv_span).clamp(0.0, 1.0),
                            ((px[1] - low) * inv_span).clamp(0.0, 1.0),
                            ((px[2] - low) * inv_span).clamp(0.0, 1.0),
                            1.0,
                        ];
                    }
                }
            });
        } else {
            let place = |v: f32| ((v - low) * inv_span).clamp(0.0, 1.0);
            tex.data.iter_mut().for_each(|px| {
                let [r, g, b] = [place(px[0]), place(px[1]), place(px[2])];
                *px = if gray { [r, r, r, 1.0] } else { [r, g, b, 1.0] };
            });
        }
        tex
    }
}

/// A name without what doesn't count when names are compared.
fn plain(name: &str) -> String {
    name.chars().filter(|c| !c.is_whitespace() && !matches!(c, '_' | '-')).flat_map(char::to_lowercase).collect()
}

/// A name in the letters that MaterialX allows, which also suit every file system.
pub(super) fn valid_name(name: &str) -> String {
    let out: String = name.trim().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    match out.chars().next() {
        Some(c) if !c.is_ascii_digit() => out,
        _ => format!("_{out}"),
    }
}

/// `name`, or with a number behind it when `taken` has it. Capitals and underscores make no difference.
fn numbered(name: String, taken: &mut DetHashSet<String>) -> String {
    if taken.insert(plain(&name)) {
        return name;
    }
    (2..).map(|n| format!("{name}_{n}")).find(|name| taken.insert(plain(name))).unwrap_or(name)
}

fn own_name(label: &str, taken: &mut DetHashSet<String>) -> String {
    numbered(valid_name(label), taken)
}

/// Names for the materials that differ from each other in files.
pub(super) fn file_names<'n>(names: impl Iterator<Item = &'n str>) -> Vec<String> {
    let mut taken = DetHashSet::default();
    names.map(|name| numbered(valid_name(name), &mut taken)).collect()
}

/// The type of a channel that OpenPBR doesn't have.
fn kind_of(tex: &Tex2D, declared: Option<(ColorDepth, ColorSpace)>) -> Kind {
    let gray = || tex.data.iter().all(|px| px[0] == px[1] && px[1] == px[2]);
    match declared {
        Some((_, ColorSpace::Srgb)) => Kind::Color3,
        Some((_, ColorSpace::Data)) => Kind::Float,
        // Older layers say this of every channel.
        Some((ColorDepth::U8Srgb, _)) | None if gray() => Kind::Float,
        _ => Kind::Vector3,
    }
}

/// A PNG of a channel that [`Tile::channel`] gave, with the first row at the top.
pub(super) fn encode_channel(tex: &Tex2D, channel: &Channel) -> Vec<u8> {
    let pixels = if channel.kind == Kind::Float { PngPixels::Gray } else { PngPixels::Rgb };
    encode_png_as_flipped(tex, true, pixels, channel.fine, channel.kind == Kind::Color3, false)
}
