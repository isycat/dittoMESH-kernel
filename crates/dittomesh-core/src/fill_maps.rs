//! Material maps of a Fill layer, and how they are laid over a texture set.

use crate::baked_map::BakedMap;
use crate::material_graph::{MeshMapKind, PbrTextureSet, Tex2D};
use crate::material_layers::{ProjectionMode, smoothstep01};
use crate::texture_pack::glow_of;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// The longest run of texels sampled together: a row of a tile.
pub(crate) const SPAN: usize = 64;
pub(crate) type Lane = [f32; SPAN];

/// Maps as an editor hands them over: 12 bytes per texel at most, decoded where they are sampled.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedPbrMaps {
    pub width: u32,
    pub height: u32,
    /// `0x__RRGGBB` in sRGB.
    pub(crate) base: Vec<u32>,
    /// Height, AO, roughness and metallic from the top byte down. Empty for a neutral material.
    pub(crate) aorm: Vec<u32>,
    /// `0x__RRGGBB`, linear. Empty without a glow.
    pub(crate) emissive: Vec<u32>,
    /// How many times brighter the glow is than `emissive`.
    pub(crate) glow: f32,
    /// Tangent normals, `0x__XXYYZZ` with green along V. Empty for a smooth surface.
    pub(crate) normal: Vec<u32>,
}

/// The planes of [`PackedPbrMaps`] with the texel that stands for nothing in each: mid grey; half
/// height, no occlusion, half rough, no metal; no glow; straight up.
pub(crate) type PackedPlane = (fn(&PackedPbrMaps) -> &Vec<u32>, u32);
pub(crate) const BASE_PLANE: PackedPlane = (|maps| &maps.base, 0x0080_8080);
pub(crate) const AORM_PLANE: PackedPlane = (|maps| &maps.aorm, 0x80FF_8000);
pub(crate) const EMISSIVE_PLANE: PackedPlane = (|maps| &maps.emissive, 0);
pub(crate) const NORMAL_PLANE: PackedPlane = (|maps| &maps.normal, FLAT_NORMAL);
const FLAT_NORMAL: u32 = 0x0080_80FF;

/// The source maps of a Fill layer.
#[derive(Debug, Clone)]
pub enum FillMaps {
    Float(Arc<PbrTextureSet>),
    Packed(Arc<PackedPbrMaps>),
}

/// One sample of every channel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FillTexel {
    pub base_color: [f32; 4],
    pub metallic: [f32; 4],
    pub roughness: [f32; 4],
    pub height: [f32; 4],
    pub normal: [f32; 4],
    pub ao: [f32; 4],
    pub emissive: [f32; 4],
}

impl FillTexel {
    #[inline]
    pub fn of(set: &PbrTextureSet, i: usize) -> Self {
        Self {
            base_color: set.base_color.data[i],
            metallic: set.metallic.data[i],
            roughness: set.roughness.data[i],
            height: set.height.data[i],
            normal: set.normal.data[i],
            ao: set.ao.data[i],
            emissive: set.emissive.data[i],
        }
    }
}

impl PackedPbrMaps {
    /// Copies maps of `width * height` texels. Returns nothing when a length doesn't fit. The alpha of `emissive` tells
    /// how bright it is, as in packed textures.
    pub fn new(width: u32, height: u32, base: &[i32], aorm: Option<&[i32]>, emissive: Option<&[i32]>) -> Option<Self> {
        let count = (width as usize).checked_mul(height as usize)?;
        let fits = |map: Option<&[i32]>| map.is_none_or(|m| m.len() == count);
        if count == 0 || !fits(Some(base)) || !fits(aorm) || !fits(emissive) {
            return None;
        }
        let copy = |map: &[i32]| map.iter().map(|&px| px as u32).collect::<Vec<u32>>();
        let (emissive, glow) = emissive.map_or((Vec::new(), 1.0), |map| even_glow(copy(map)));
        Some(Self {
            width,
            height,
            base: copy(base),
            aorm: aorm.map(copy).unwrap_or_default(),
            emissive,
            glow,
            normal: Vec::new(),
        })
    }

    /// These maps with a normal map of the same size. Returns nothing when the length doesn't fit.
    pub fn with_normals(mut self, normal: &[i32]) -> Option<Self> {
        if normal.len() != self.base.len() {
            return None;
        }
        let bumpy = normal.iter().any(|&px| px as u32 & 0x00FF_FFFF != FLAT_NORMAL);
        self.normal = if bumpy { normal.iter().map(|&px| px as u32).collect() } else { Vec::new() };
        Some(self)
    }

    pub fn to_pbr(&self) -> PbrTextureSet {
        let mut set = PbrTextureSet::new(self.width, self.height);
        for i in 0..self.base.len() {
            let texel = expand([self.base_at(i), self.aorm_at(i), self.emissive_at(i)]);
            set.base_color.data[i] = texel.base_color;
            set.metallic.data[i] = texel.metallic;
            set.roughness.data[i] = texel.roughness;
            set.height.data[i] = texel.height;
            set.ao.data[i] = texel.ao;
            set.emissive.data[i] = texel.emissive;
        }
        if !self.normal.is_empty() {
            set.normal = Tex2D { width: self.width, height: self.height, data: (0..self.normal.len()).map(|i| self.normal_at(i)).collect() };
        }
        set
    }

    #[inline]
    fn base_at(&self, i: usize) -> [f32; 4] {
        self.base_with(srgb_to_linear(), i)
    }

    #[inline]
    fn base_with(&self, lut: &[f32; 256], i: usize) -> [f32; 4] {
        let px = self.base[i];
        [lut[(px >> 16 & 0xFF) as usize], lut[(px >> 8 & 0xFF) as usize], lut[(px & 0xFF) as usize], 1.0]
    }

    /// AO, roughness, metallic and height.
    #[inline]
    fn aorm_at(&self, i: usize) -> [f32; 4] {
        self.aorm.get(i).map_or([1.0, 0.5, 0.0, 0.5], |px| [byte(px >> 16), byte(px >> 8), byte(*px), byte(px >> 24)])
    }

    #[inline]
    fn emissive_at(&self, i: usize) -> [f32; 4] {
        self.emissive.get(i).map_or(PbrTextureSet::DEFAULT_EMISSIVE, |px| {
            let lit = |shift: u32| byte(px >> shift) * self.glow;
            [lit(16), lit(8), lit(0), 1.0]
        })
    }

    #[inline]
    fn normal_at(&self, i: usize) -> [f32; 4] {
        self.normal.get(i).map_or(PbrTextureSet::DEFAULT_NORMAL, |px| [byte(px >> 16), byte(px >> 8), byte(*px), 1.0])
    }

    /// The normal, bilinear and wrapping. Straight up without a normal map.
    fn sample_normal(&self, u: f32, v: f32, edge_blend: f32) -> [f32; 4] {
        if self.normal.is_empty() {
            return PbrTextureSet::DEFAULT_NORMAL;
        }
        let [normal] = sample_seamless(u, v, edge_blend, |u, v| {
            let (left, right, tx) = neighbors(u, self.width);
            let (top, bottom, ty) = neighbors(v, self.height);
            let (upper, lower) = (top * self.width as usize, bottom * self.width as usize);
            if tx == 0.0 && ty == 0.0 {
                return [self.normal_at(upper + left)];
            }
            [bilinear([upper + left, upper + right, lower + left, lower + right].map(|i| self.normal_at(i)), tx, ty)]
        });
        normal
    }

    /// One plane of the maps as shades of gray, which `read` takes from a texel. Bilinear and wrapping.
    #[inline]
    pub(crate) fn sample_gray(&self, plane: &[u32], read: fn(u32) -> f32, u: f32, v: f32) -> f32 {
        let (left, right, tx) = neighbors(u, self.width);
        let (top, bottom, ty) = neighbors(v, self.height);
        let (upper, lower) = (top * self.width as usize, bottom * self.width as usize);
        let [c00, c10, c01, c11] = [upper + left, upper + right, lower + left, lower + right].map(|i| read(plane[i]));
        let (a, b) = (c00 + (c10 - c00) * tx, c01 + (c11 - c01) * tx);
        a + (b - a) * ty
    }

    /// Bilinear and wrapping, like [`Tex2D::sample_wrap`].
    #[inline]
    fn sample_wrap(&self, u: f32, v: f32) -> [[f32; 4]; 3] {
        let (left, right, tx) = neighbors(u, self.width);
        let (top, bottom, ty) = neighbors(v, self.height);
        let (upper, lower) = (top * self.width as usize, bottom * self.width as usize);
        let lut = srgb_to_linear();
        // Maps as detailed as the texture are read texel by texel.
        if tx == 0.0 && ty == 0.0 {
            let i = upper + left;
            return [self.base_with(lut, i), self.aorm_at(i), self.emissive_at(i)];
        }
        let taps = [upper + left, upper + right, lower + left, lower + right];
        [
            bilinear(taps.map(|i| self.base_with(lut, i)), tx, ty),
            if self.aorm.is_empty() { self.aorm_at(0) } else { bilinear(taps.map(|i| self.aorm_at(i)), tx, ty) },
            if self.emissive.is_empty() { self.emissive_at(0) } else { bilinear(taps.map(|i| self.emissive_at(i)), tx, ty) },
        ]
    }

    /// [`Self::sample_wrap`] for a run of texels, with the same results.
    fn sample_lanes(&self, u: &Lane, v: &Lane, len: usize, out: &mut [&mut Lane; 10]) {
        let (left, right, tx) = neighbor_lanes(u, self.width);
        let (top, bottom, ty) = neighbor_lanes(v, self.height);
        // Maps as detailed as the texture are read texel by texel.
        let exact = tx[..len].iter().chain(&ty[..len]).fold(true, |exact, &t| exact & (t == 0.0));
        let at = |rows: &[u32; SPAN], columns: &[u32; SPAN]| {
            let mut at = [0; SPAN];
            for s in 0..len {
                at[s] = rows[s] as usize * self.width as usize + columns[s] as usize;
            }
            at
        };
        let taps = [at(&top, &left), at(&top, &right), at(&bottom, &left), at(&bottom, &right)];
        let [r, g, b, ao, roughness, metallic, height, er, eg, eb] = out;
        let lut = srgb_to_linear();
        let lay = |map: &[u32], channels: &mut [(&mut Lane, u32)], decode: &dyn Fn(&[u32; SPAN], u32, &mut Lane)| {
            let fetch = |at: &[usize; SPAN]| {
                let mut texels = [0; SPAN];
                texels[..len].iter_mut().zip(at).for_each(|(texel, &at)| *texel = map[at]);
                texels
            };
            let first = fetch(&taps[0]);
            if exact {
                channels.iter_mut().for_each(|(lane, shift)| decode(&first, *shift, lane));
                return;
            }
            let texels = [first, fetch(&taps[1]), fetch(&taps[2]), fetch(&taps[3])];
            for (lane, shift) in channels {
                let mut corners = [[0.0; SPAN]; 4];
                corners.iter_mut().zip(&texels).for_each(|(corner, texels)| decode(texels, *shift, corner));
                let [c00, c10, c01, c11] = &corners;
                for s in 0..SPAN {
                    let a = c00[s] + (c10[s] - c00[s]) * tx[s];
                    let b = c01[s] + (c11[s] - c01[s]) * tx[s];
                    lane[s] = a + (b - a) * ty[s];
                }
            }
        };
        let linear = |texels: &[u32; SPAN], shift: u32, lane: &mut Lane| {
            lane.iter_mut().zip(texels).for_each(|(value, texel)| *value = byte(texel >> shift));
        };
        lay(&self.base, &mut [(r, 16), (g, 8), (b, 0)], &|texels, shift, lane| {
            lane.iter_mut().zip(texels).for_each(|(value, texel)| *value = lut[(texel >> shift & 0xFF) as usize]);
        });
        if self.aorm.is_empty() {
            [ao, roughness, metallic, height].into_iter().zip(self.aorm_at(0)).for_each(|(lane, value)| lane.fill(value));
        } else {
            lay(&self.aorm, &mut [(ao, 16), (roughness, 8), (metallic, 0), (height, 24)], &linear);
        }
        if self.emissive.is_empty() {
            [er, eg, eb].into_iter().zip(self.emissive_at(0)).for_each(|(lane, value)| lane.fill(value));
        } else {
            lay(&self.emissive, &mut [(er, 16), (eg, 8), (eb, 0)], &|texels, shift, lane| {
                lane.iter_mut().zip(texels).for_each(|(value, texel)| *value = byte(texel >> shift) * self.glow);
            });
        }
    }
}

/// A glow whose texels all have the same strength, and that strength. No texels for no glow.
fn even_glow(mut map: Vec<u32>) -> (Vec<u32>, f32) {
    let lit = map.iter().filter(|&px| px & 0x00FF_FFFF != 0);
    let Some(strongest) = lit.map(|px| glow_of(px >> 24)).reduce(f32::max) else { return (Vec::new(), 1.0) };
    if strongest > 1.0 {
        map.iter_mut().for_each(|px| *px = dimmed(*px, glow_of(*px >> 24) / strongest));
    }
    (map, strongest)
}

/// Linear colours with less light.
pub(crate) fn dimmed(px: u32, by: f32) -> u32 {
    if by == 1.0 {
        return px;
    }
    let part = |shift: u32| (((px >> shift & 0xFF) as f32 * by + 0.5) as u32) << shift;
    px & 0xFF00_0000 | part(16) | part(8) | part(0)
}

fn srgb_to_linear() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| (i as f32 / 255.0).powf(2.2)))
}

/// The texels on both sides of a coordinate that repeats from 0 to 1, and how far it lies towards the second one.
#[inline]
fn neighbors(coordinate: f32, size: u32) -> (usize, usize, f32) {
    // Same as `rem_euclid(1.0)`, which is a slow library call.
    let wrapped = if (0.0..1.0).contains(&coordinate) { coordinate } else { coordinate.rem_euclid(1.0) };
    let at = wrapped * size as f32 - 0.5;
    let below = at.floor();
    let first = below as i32;
    let last = size as i32 - 1;
    let wrap = |i: i32| if i < 0 { last } else if i > last { i - last - 1 } else { i } as usize;
    (wrap(first), wrap(first + 1), at - below)
}

/// [`neighbors`] for a run of texels.
fn neighbor_lanes(coordinates: &Lane, size: u32) -> ([u32; SPAN], [u32; SPAN], Lane) {
    let (mut first, mut second, mut between) = ([0; SPAN], [0; SPAN], [0.0; SPAN]);
    let last = size as i32 - 1;
    let wrap = |i: i32| if i < 0 { last } else if i > last { i - last - 1 } else { i } as u32;
    for s in 0..SPAN {
        // Same as `rem_euclid(1.0)`.
        let rest = coordinates[s] - coordinates[s].trunc();
        let at = (if rest < 0.0 { rest + 1.0 } else { rest }) * size as f32 - 0.5;
        let below = at.floor();
        first[s] = wrap(below as i32);
        second[s] = wrap(below as i32 + 1);
        between[s] = at - below;
    }
    (first, second, between)
}

/// Whether a coordinate lies where a tile blends into the next one.
#[inline]
fn near_edge(coordinate: f32, edge_blend: f32) -> bool {
    let within = coordinate.rem_euclid(1.0);
    within.min(1.0 - within) < edge_blend.clamp(0.0, 0.45)
}

#[inline]
fn bilinear([c00, c10, c01, c11]: [[f32; 4]; 4], tx: f32, ty: f32) -> [f32; 4] {
    std::array::from_fn(|k| {
        let a = c00[k] + (c10[k] - c00[k]) * tx;
        let b = c01[k] + (c11[k] - c01[k]) * tx;
        a + (b - a) * ty
    })
}

#[inline]
fn byte(v: u32) -> f32 {
    // As a signed number, which converts in one step.
    (v & 0xFF) as i32 as f32 * (1.0 / 255.0)
}

fn expand([base_color, [ao, roughness, metallic, height], emissive]: [[f32; 4]; 3]) -> FillTexel {
    let gray = |v: f32| [v, v, v, 1.0];
    FillTexel {
        base_color,
        metallic: gray(metallic),
        roughness: gray(roughness),
        height: gray(height),
        normal: PbrTextureSet::DEFAULT_NORMAL,
        ao: gray(ao),
        emissive,
    }
}

impl FillMaps {
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::Float(set) => (set.base_color.width, set.base_color.height),
            Self::Packed(maps) => (maps.width, maps.height),
        }
    }

    /// These maps, when they are the same as `other` texel for texel.
    pub(crate) fn same_packed(&self, other: &PackedPbrMaps) -> Option<&Arc<PackedPbrMaps>> {
        match self {
            Self::Packed(maps) if **maps == *other => Some(maps),
            _ => None,
        }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32, edge_blend: f32) -> FillTexel {
        match self {
            Self::Packed(maps) => FillTexel {
                normal: maps.sample_normal(u, v, edge_blend),
                ..expand(sample_seamless(u, v, edge_blend, |u, v| maps.sample_wrap(u, v)))
            },
            Self::Float(set) => {
                let at = |tex: &Tex2D| sample_seamless(u, v, edge_blend, |u, v| [tex.sample_wrap(u, v)])[0];
                let or = |tex: &Tex2D, blank| if tex.data.is_empty() { blank } else { at(tex) };
                FillTexel {
                    base_color: at(&set.base_color),
                    metallic: at(&set.metallic),
                    roughness: at(&set.roughness),
                    height: at(&set.height),
                    normal: or(&set.normal, PbrTextureSet::DEFAULT_NORMAL),
                    ao: or(&set.ao, PbrTextureSet::DEFAULT_AO),
                    emissive: at(&set.emissive),
                }
            }
        }
    }
}

/// Samples `N` textures at once and blends across the borders of the repeating tile.
#[inline]
pub(crate) fn sample_seamless<const N: usize>(
    u: f32,
    v: f32,
    edge_blend: f32,
    sample: impl Fn(f32, f32) -> [[f32; 4]; N],
) -> [[f32; 4]; N] {
    if edge_blend <= 1e-4 {
        return sample(u, v);
    }
    let b = edge_blend.clamp(0.0, 0.45);
    let fu = u.rem_euclid(1.0);
    let fv = v.rem_euclid(1.0);
    let du = fu.min(1.0 - fu);
    let dv = fv.min(1.0 - fv);
    let wu = if du < b { 0.5 * (1.0 - smoothstep01(du / b)) } else { 0.0 };
    let wv = if dv < b { 0.5 * (1.0 - smoothstep01(dv / b)) } else { 0.0 };
    let c00 = sample(fu, fv);
    if wu <= 1e-5 && wv <= 1e-5 {
        return c00;
    }
    let c10 = if wu > 1e-5 { sample(fu + 0.5, fv) } else { c00 };
    let c01 = if wv > 1e-5 { sample(fu, fv + 0.5) } else { c00 };
    let c11 = if wu > 1e-5 && wv > 1e-5 { sample(fu + 0.5, fv + 0.5) } else { c00 };
    std::array::from_fn(|n| {
        std::array::from_fn(|k| {
            let a = c00[n][k] * (1.0 - wu) + c10[n][k] * wu;
            let c = c01[n][k] * (1.0 - wu) + c11[n][k] * wu;
            a * (1.0 - wv) + c * wv
        })
    })
}

/// Lays [`FillMaps`] over the texels of a stack with a layer's projection and UV transform.
pub(crate) struct FillSampler<'a> {
    pub maps: &'a FillMaps,
    pub place: Placement<'a>,
    pub emissive: [f32; 3],
}

/// Where a repeating picture lies on the texels of a stack.
pub(crate) struct Placement<'a> {
    pub projection: ProjectionMode,
    pub position: Option<&'a BakedMap>,
    pub world_normal: Option<&'a BakedMap>,
    pub tiling: f32,
    pub rotation: (f32, f32),
    pub offset: [f32; 2],
    pub hardness: f32,
    pub edge_blend: f32,
    pub width: usize,
    /// Texels of one UDIM tile.
    pub tile: (usize, usize),
}

impl<'a> Placement<'a> {
    /// The picture once over each UDIM tile of a stack of `size` texels.
    pub fn over(mesh_maps: &'a HashMap<MeshMapKind, BakedMap>, (width, height): (u32, u32), (columns, rows): (u32, u32)) -> Self {
        Self {
            projection: ProjectionMode::Uv,
            position: mesh_maps.get(&MeshMapKind::Position),
            world_normal: mesh_maps.get(&MeshMapKind::WorldNormal),
            tiling: 1.0,
            rotation: (0.0, 1.0),
            offset: [0.0; 2],
            hardness: 4.0,
            edge_blend: 0.0,
            width: width as usize,
            tile: ((width / columns.max(1)).max(1) as usize, (height / rows.max(1)).max(1) as usize),
        }
    }

    #[inline]
    fn transform(&self, u: f32, v: f32) -> (f32, f32) {
        let (sin, cos) = self.rotation;
        let (cu, cv) = (u - 0.5, v - 0.5);
        (
            (cu * cos - cv * sin) * self.tiling + 0.5 + self.offset[0],
            (cu * sin + cv * cos) * self.tiling + 0.5 + self.offset[1],
        )
    }

    /// What the texel in column `x` of row `y` shows of a picture that `at` reads at its own coordinates.
    #[inline]
    pub fn sample<const N: usize>(&self, x: usize, y: usize, at: impl Fn(f32, f32) -> [f32; N]) -> [f32; N] {
        let i = y * self.width + x;
        let at = |(u, v): (f32, f32)| {
            let (u, v) = self.transform(u, v);
            at(u, v)
        };
        if self.projection == ProjectionMode::Triplanar {
            if let Some(p) = self.surface(i) {
                let weights = self.triplanar_weights(i);
                let sides = triplanar_sides(p).map(at);
                return std::array::from_fn(|k| (0..3).map(|side| sides[side][k] * weights[side]).sum());
            }
        }
        at(self.projected(i).unwrap_or_else(|| self.centre(x % self.tile.0, y % self.tile.1)))
    }

    /// Where texel `i` lies on the object, if a projection needs that and the texel is on the surface.
    #[inline]
    fn surface(&self, i: usize) -> Option<[f32; 4]> {
        let position = if self.projection == ProjectionMode::Uv { None } else { self.position };
        position.map(|m| m.texel(i)).filter(|p| p[3] >= 0.5)
    }

    /// The coordinates of a texel in a UDIM tile.
    #[inline]
    fn centre(&self, x: usize, y: usize) -> (f32, f32) {
        let (tw, th) = self.tile;
        ((x as f32 + 0.5) * (1.0 / tw as f32), (y as f32 + 0.5) * (1.0 / th as f32))
    }

    /// The coordinates that a flat, cylindrical or spherical projection gives texel `i`.
    #[inline]
    fn projected(&self, i: usize) -> Option<(f32, f32)> {
        let p = self.surface(i)?;
        Some(match self.projection {
            ProjectionMode::Uv | ProjectionMode::Triplanar => return None,
            ProjectionMode::Planar => (p[0], p[1]),
            ProjectionMode::Cylindrical => ((p[2] - 0.5).atan2(p[0] - 0.5) / std::f32::consts::TAU + 0.5, p[1]),
            ProjectionMode::Spherical => {
                let (dx, dy, dz) = (p[0] - 0.5, p[1] - 0.5, p[2] - 0.5);
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                (
                    dz.atan2(dx) / std::f32::consts::TAU + 0.5,
                    (dy / r).clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5,
                )
            }
        })
    }

    /// How much of each side of the object texel `i` shows. They add up to one.
    fn triplanar_weights(&self, i: usize) -> [f32; 3] {
        let n = self.world_normal.map_or([0.0, 1.0, 0.0], |m| {
            let n = m.texel(i);
            [n[0] * 2.0 - 1.0, n[1] * 2.0 - 1.0, n[2] * 2.0 - 1.0]
        });
        let weights = n.map(|c| c.abs().powf(self.hardness));
        let inv = 1.0 / weights.iter().sum::<f32>().max(1e-6);
        weights.map(|w| w * inv)
    }
}

/// The coordinates at a point of the object on the pictures laid over it from the side, the top and the front.
#[inline]
fn triplanar_sides(p: [f32; 4]) -> [(f32, f32); 3] {
    [(p[2], p[1]), (p[0], p[2]), (p[0], p[1])]
}

impl FillSampler<'_> {
    /// The material at texel `i` of the stack.
    #[inline]
    pub fn texel(&self, i: usize) -> FillTexel {
        let mut texel = self.source(i);
        let [r, g, b, _] = texel.emissive;
        texel.emissive = [r + self.emissive[0], g + self.emissive[1], b + self.emissive[2], 1.0];
        texel
    }

    #[inline]
    fn source(&self, i: usize) -> FillTexel {
        let place = &self.place;
        if place.projection == ProjectionMode::Triplanar {
            if let Some(p) = place.surface(i) {
                return self.triplanar(i, p);
            }
        }
        let (u, v) = place.projected(i).unwrap_or_else(|| {
            let (tw, th) = place.tile;
            place.centre((i % place.width) % tw, (i / place.width) % th)
        });
        self.at(u, v)
    }

    /// Whether [`Self::row`] gives the same as [`Self::texel`].
    pub fn runs_on_rows(&self) -> bool {
        let triplanar = self.place.projection == ProjectionMode::Triplanar && self.place.position.is_some();
        matches!(self.maps, FillMaps::Packed(_)) && !triplanar
    }

    /// Samples the `len` texels from column `x0` of row `y` on, into one lane per channel:
    /// red, green, blue, AO, roughness, metallic, height, and the glow's red, green and blue. `normal`
    /// is left as it is by maps without normals.
    pub fn row(&self, y: usize, x0: usize, len: usize, mut out: [&mut Lane; 10], normal: [&mut Lane; 3]) {
        let FillMaps::Packed(maps) = self.maps else { return };
        let place = &self.place;
        let edge_blend = place.edge_blend;
        let (tw, th) = place.tile;
        let tile_y = y % th;
        let (mut u, mut v) = ([0.0; SPAN], [0.0; SPAN]);
        for s in 0..len {
            (u[s], v[s]) = place.projected(y * place.width + x0 + s).unwrap_or_else(|| place.centre((x0 + s) % tw, tile_y));
        }
        for s in 0..SPAN {
            (u[s], v[s]) = place.transform(u[s], v[s]);
        }
        if edge_blend > 1e-4 && (0..len).any(|s| near_edge(u[s], edge_blend) | near_edge(v[s], edge_blend)) {
            for s in 0..len {
                let [[r, g, b, _], aorm, [er, eg, eb, _]] = sample_seamless(u[s], v[s], edge_blend, |u, v| maps.sample_wrap(u, v));
                for (lane, value) in out.iter_mut().zip([r, g, b].into_iter().chain(aorm).chain([er, eg, eb])) {
                    lane[s] = value;
                }
            }
        } else {
            maps.sample_lanes(&u, &v, len, &mut out);
        }
        for (lane, glow) in out[7..].iter_mut().zip(self.emissive) {
            lane.iter_mut().for_each(|value| *value += glow);
        }
        if !maps.normal.is_empty() {
            for s in 0..len {
                let texel = maps.sample_normal(u[s], v[s], edge_blend);
                (normal[0][s], normal[1][s], normal[2][s]) = (texel[0], texel[1], texel[2]);
            }
        }
    }

    #[inline]
    fn at(&self, u: f32, v: f32) -> FillTexel {
        let (u, v) = self.place.transform(u, v);
        self.maps.sample(u, v, self.place.edge_blend)
    }

    fn triplanar(&self, i: usize, p: [f32; 4]) -> FillTexel {
        let [wx, wy, wz] = self.place.triplanar_weights(i);
        let [x, y, z] = triplanar_sides(p).map(|(u, v)| self.at(u, v));
        let mix = |channel: fn(&FillTexel) -> [f32; 4]| {
            let (x, y, z) = (channel(&x), channel(&y), channel(&z));
            let at = |k: usize| x[k] * wx + y[k] * wy + z[k] * wz;
            [at(0), at(1), at(2), 1.0]
        };
        FillTexel {
            base_color: mix(|t| t.base_color),
            metallic: mix(|t| t.metallic),
            roughness: mix(|t| t.roughness),
            height: mix(|t| t.height),
            normal: mix(|t| t.normal),
            ao: mix(|t| t.ao),
            emissive: mix(|t| t.emissive),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_layers::{LayerFilter, MaterialLayerKind, MaterialLayerStack};

    const SIZE: u32 = 32;

    fn packed() -> PackedPbrMaps {
        let noise = |seed: u32| (0..SIZE * SIZE).map(move |i| (i.wrapping_mul(2_654_435_761) ^ seed).wrapping_mul(0x9E37_79B1) as i32);
        let [base, aorm, emissive] = [1, 2, 3].map(|seed| noise(seed).collect::<Vec<i32>>());
        PackedPbrMaps::new(SIZE, SIZE, &base, Some(&aorm), Some(&emissive)).unwrap()
    }

    fn stack_with(projection: ProjectionMode, edge_blend: f32, set_maps: impl Fn(&mut MaterialLayerStack, u32)) -> MaterialLayerStack {
        let mut stack = MaterialLayerStack::new(96, 96);
        let ramp = |a: usize, b: usize| {
            let mut tex = Tex2D::new(96, 96, [0.0; 4]);
            for (i, px) in tex.data.iter_mut().enumerate() {
                *px = [(i % a) as f32 / a as f32, (i / b) as f32 / 96.0, (i % 7) as f32 / 7.0, f32::from(i % 11 != 0)];
            }
            tex
        };
        stack.mesh_maps.insert(MeshMapKind::Position, ramp(96, 96).into());
        stack.mesh_maps.insert(MeshMapKind::WorldNormal, ramp(50, 100).into());
        let id = stack.add_fill_layer("Fill", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        set_maps(&mut stack, id);
        let layer = stack.get_layer_mut(id).unwrap();
        layer.projection = projection;
        layer.projection_tiling = 2.7;
        layer.tile_edge_blend = edge_blend;
        layer.uv_rotation_rad = 0.4;
        layer.uv_offset = [0.1, 0.3];
        stack.evaluate_full();
        stack
    }

    fn assert_same(a: &MaterialLayerStack, b: &MaterialLayerStack, what: &str) {
        let (a, b) = (&a.composite.to_pbr(), &b.composite.to_pbr());
        for (a, b) in [
            (&a.base_color, &b.base_color),
            (&a.metallic, &b.metallic),
            (&a.roughness, &b.roughness),
            (&a.height, &b.height),
            (&a.normal, &b.normal),
            (&a.ao, &b.ao),
            (&a.emissive, &b.emissive),
        ] {
            assert!(a.data == b.data, "{what}");
        }
    }

    #[test]
    fn a_glow_above_one_comes_back_from_its_alpha() {
        let glow = |texels: [u32; 2]| {
            let maps = PackedPbrMaps::new(2, 1, &[0; 2], None, Some(&texels.map(|px| px as i32))).unwrap();
            maps.to_pbr().emissive.data.iter().map(|px| px[0]).collect::<Vec<f32>>()
        };
        assert_eq!(glow([0xFFFF_0000, 0]), [1.0, 0.0]);
        assert_eq!(glow([0xCCFF_0000, 0xCC00_00FF]), [4.0, 0.0]);
        assert_eq!(glow([0xCCFF_0000, 0xFFFF_0000]), [4.0, 4.0 * 64.0 / 255.0], "One strength for both");
    }

    #[test]
    fn packed_maps_look_exactly_like_float_maps_in_every_projection() {
        for projection in [
            ProjectionMode::Uv,
            ProjectionMode::Triplanar,
            ProjectionMode::Planar,
            ProjectionMode::Cylindrical,
            ProjectionMode::Spherical,
        ] {
            for edge_blend in [0.0, 0.2] {
                let small = stack_with(projection, edge_blend, |s, id| assert!(s.set_fill_packed_maps(id, packed())));
                let float = stack_with(projection, edge_blend, |s, id| assert!(s.set_fill_pbr_maps(id, Some(packed().to_pbr()))));
                let whole = stack_with(projection, edge_blend, |s, id| {
                    assert!(s.set_fill_packed_maps(id, packed()));
                    s.get_layer_mut(id).unwrap().anchor_name = Some("whole layer".into());
                });
                assert_same(&small, &float, "packed against float");
                assert_same(&small, &whole, "sampled directly against the whole layer");
            }
        }
    }

    #[test]
    fn packed_maps_are_shared_and_survive_saving() {
        let mut stack = MaterialLayerStack::new(64, 64);
        let ids = ["A", "B"].map(|name| stack.add_fill_layer(name, [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5));
        for id in ids {
            assert!(stack.set_fill_packed_maps(id, packed()));
        }
        let maps = ids.map(|id| match &stack.get_layer_mut(id).unwrap().kind {
            MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } => maps.clone(),
            _ => panic!("packed maps expected"),
        });
        assert!(Arc::ptr_eq(&maps[0], &maps[1]));
        stack.get_layer_mut(ids[1]).unwrap().filters.push(LayerFilter::Invert.into());
        stack.evaluate_full();
        let bytes = stack.to_archive();
        let mut loaded = MaterialLayerStack::from_archive(&bytes).unwrap();
        loaded.evaluate_full();
        assert_same(&stack, &loaded, "reloaded");
        assert!(loaded.to_archive() == bytes);
    }

    #[test]
    fn wanted_detail_follows_texture_size_and_tiling() {
        let mut stack = MaterialLayerStack::new(2048, 2048);
        let id = stack.add_fill_layer("Fill", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        assert_eq!(stack.fill_map_detail(id), None);
        assert!(stack.set_fill_packed_maps(id, packed()));
        assert_eq!(stack.fill_map_detail(id), Some((SIZE, 2048)));
        stack.get_layer_mut(id).unwrap().projection_tiling = 3.0;
        assert_eq!(stack.fill_map_detail(id), Some((SIZE, 1024)));
    }
}
