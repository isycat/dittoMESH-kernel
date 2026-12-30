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

pub(crate) const FILL_BASE: u8 = 1 << 0;
pub(crate) const FILL_AO: u8 = 1 << 1;
pub(crate) const FILL_ROUGHNESS: u8 = 1 << 2;
pub(crate) const FILL_METALLIC: u8 = 1 << 3;
pub(crate) const FILL_HEIGHT: u8 = 1 << 4;
pub(crate) const FILL_EMISSIVE: u8 = 1 << 5;
pub(crate) const FILL_NORMAL: u8 = 1 << 6;
const FILL_AORM_ALL: u8 = FILL_AO | FILL_ROUGHNESS | FILL_METALLIC | FILL_HEIGHT;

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
        let copy = |map: &[i32]| -> Vec<u32> {
            let mut out = Vec::with_capacity(map.len());
            // SAFETY: `i32` and `u32` have identical size and alignment; copying raw bits matches `px as u32`.
            unsafe {
                std::ptr::copy_nonoverlapping(map.as_ptr().cast::<u32>(), out.as_mut_ptr(), map.len());
                out.set_len(map.len());
            }
            out
        };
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
        self.normal = if bumpy {
            let mut out = Vec::with_capacity(normal.len());
            // SAFETY: `i32` and `u32` have identical size and alignment.
            unsafe {
                std::ptr::copy_nonoverlapping(normal.as_ptr().cast::<u32>(), out.as_mut_ptr(), normal.len());
                out.set_len(normal.len());
            }
            out
        } else {
            Vec::new()
        };
        Some(self)
    }

    pub fn to_pbr(&self) -> PbrTextureSet {
        let n = self.base.len();
        let uninit_tex = || -> Tex2D {
            let mut data = Vec::with_capacity(n);
            // SAFETY: `[f32; 4]` is `Copy`; `parallel_for` below writes every index `0..n`.
            unsafe { data.set_len(n) };
            Tex2D { width: self.width, height: self.height, data }
        };
        let mut base_color = uninit_tex();
        let mut metallic = uninit_tex();
        let mut roughness = uninit_tex();
        let mut height = uninit_tex();
        let mut normal = uninit_tex();
        let mut ao = uninit_tex();
        let mut emissive = uninit_tex();

        let lut = srgb_to_linear();
        let base_src = &self.base;
        let aorm_src = &self.aorm;
        let emis_src = &self.emissive;
        let norm_src = &self.normal;
        let glow = self.glow;
        let has_aorm = aorm_src.len() >= n;
        let has_emis = emis_src.len() >= n;
        let has_norm = norm_src.len() >= n;

        let p_bc = base_color.data.as_mut_ptr() as usize;
        let p_met = metallic.data.as_mut_ptr() as usize;
        let p_rgh = roughness.data.as_mut_ptr() as usize;
        let p_hgt = height.data.as_mut_ptr() as usize;
        let p_nrm = normal.data.as_mut_ptr() as usize;
        let p_ao = ao.data.as_mut_ptr() as usize;
        let p_ems = emissive.data.as_mut_ptr() as usize;

        crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
            let d_bc = p_bc as *mut [f32; 4];
            let d_met = p_met as *mut [f32; 4];
            let d_rgh = p_rgh as *mut [f32; 4];
            let d_hgt = p_hgt as *mut [f32; 4];
            let d_nrm = p_nrm as *mut [f32; 4];
            let d_ao = p_ao as *mut [f32; 4];
            let d_ems = p_ems as *mut [f32; 4];
            for i in beg..end {
                let bpx = base_src[i];
                *d_bc.add(i) = [
                    lut[(bpx >> 16 & 0xFF) as usize],
                    lut[(bpx >> 8 & 0xFF) as usize],
                    lut[(bpx & 0xFF) as usize],
                    1.0,
                ];
            }
            if has_aorm {
                for i in beg..end {
                    let apx = aorm_src[i];
                    let a = byte(apx >> 16);
                    let r = byte(apx >> 8);
                    let m = byte(apx);
                    let h = byte(apx >> 24);
                    *d_ao.add(i) = [a, a, a, 1.0];
                    *d_rgh.add(i) = [r, r, r, 1.0];
                    *d_met.add(i) = [m, m, m, 1.0];
                    *d_hgt.add(i) = [h, h, h, 1.0];
                }
            } else {
                let len = end - beg;
                std::slice::from_raw_parts_mut(d_ao.add(beg), len).fill([1.0, 1.0, 1.0, 1.0]);
                std::slice::from_raw_parts_mut(d_rgh.add(beg), len).fill([0.5, 0.5, 0.5, 1.0]);
                std::slice::from_raw_parts_mut(d_met.add(beg), len).fill([0.0, 0.0, 0.0, 1.0]);
                std::slice::from_raw_parts_mut(d_hgt.add(beg), len).fill([0.5, 0.5, 0.5, 1.0]);
            }
            if has_emis {
                for i in beg..end {
                    let epx = emis_src[i];
                    *d_ems.add(i) = [byte(epx >> 16) * glow, byte(epx >> 8) * glow, byte(epx) * glow, 1.0];
                }
            } else {
                std::slice::from_raw_parts_mut(d_ems.add(beg), end - beg).fill(PbrTextureSet::DEFAULT_EMISSIVE);
            }
            if has_norm {
                for i in beg..end {
                    let npx = norm_src[i];
                    *d_nrm.add(i) = [byte(npx >> 16), byte(npx >> 8), byte(npx), 1.0];
                }
            } else {
                std::slice::from_raw_parts_mut(d_nrm.add(beg), end - beg).fill(PbrTextureSet::DEFAULT_NORMAL);
            }
        });
        PbrTextureSet {
            base_color,
            metallic,
            roughness,
            height,
            normal,
            ao,
            emissive,
            custom: std::collections::BTreeMap::new(),
        }
    }

    #[inline]
    fn base3_with(&self, lut: &[f32; 256], i: usize) -> [f32; 3] {
        let px = self.base[i];
        [lut[(px >> 16 & 0xFF) as usize], lut[(px >> 8 & 0xFF) as usize], lut[(px & 0xFF) as usize]]
    }

    #[inline]
    fn base_with(&self, lut: &[f32; 256], i: usize) -> [f32; 4] {
        let [r, g, b] = self.base3_with(lut, i);
        [r, g, b, 1.0]
    }

    /// AO, roughness, metallic and height.
    #[inline]
    fn aorm_at(&self, i: usize) -> [f32; 4] {
        self.aorm.get(i).map_or([1.0, 0.5, 0.0, 0.5], |px| [byte(px >> 16), byte(px >> 8), byte(*px), byte(px >> 24)])
    }

    #[inline]
    fn emissive3_at(&self, i: usize) -> [f32; 3] {
        self.emissive.get(i).map_or([0.0, 0.0, 0.0], |px| {
            let lit = |shift: u32| byte(px >> shift) * self.glow;
            [lit(16), lit(8), lit(0)]
        })
    }

    #[inline]
    fn emissive_at(&self, i: usize) -> [f32; 4] {
        let [r, g, b] = self.emissive3_at(i);
        [r, g, b, 1.0]
    }

    #[inline]
    fn normal3_at(&self, i: usize) -> [f32; 3] {
        self.normal.get(i).map_or([0.5, 0.5, 1.0], |px| [byte(px >> 16), byte(px >> 8), byte(*px)])
    }

    #[inline]
    fn normal_at(&self, i: usize) -> [f32; 4] {
        let [x, y, z] = self.normal3_at(i);
        [x, y, z, 1.0]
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

    /// [`Self::sample_gray`] for a run of texels, vectorized across `SPAN` lanes.
    pub(crate) fn sample_gray_lanes(&self, plane: &[u32], read: fn(u32) -> f32, u: &Lane, v: &Lane, len: usize, out: &mut Lane) {
        let n = len.min(SPAN);
        let (left, right, tx) = neighbor_lanes(u, self.width, n);
        let (top, bottom, ty) = neighbor_lanes(v, self.height, n);
        let exact = tx[..n].iter().chain(&ty[..n]).fold(true, |exact, &t| exact & (t == 0.0));
        let stride = self.width as usize;
        if exact {
            for s in 0..n {
                out[s] = read(plane[top[s] as usize * stride + left[s] as usize]);
            }
            return;
        }
        for s in 0..n {
            let upper = top[s] as usize * stride;
            let lower = bottom[s] as usize * stride;
            let l = left[s] as usize;
            let r = right[s] as usize;
            let c00 = read(plane[upper + l]);
            let c10 = read(plane[upper + r]);
            let c01 = read(plane[lower + l]);
            let c11 = read(plane[lower + r]);
            let a = c00 + (c10 - c00) * tx[s];
            let b = c01 + (c11 - c01) * tx[s];
            out[s] = a + (b - a) * ty[s];
        }
    }

    /// Bilinear and wrapping, returning `[base, aorm, emissive, normal]` from one shared neighbor lookup.
    #[inline]
    fn sample_all_wrap(&self, u: f32, v: f32) -> [[f32; 4]; 4] {
        let (left, right, tx) = neighbors(u, self.width);
        let (top, bottom, ty) = neighbors(v, self.height);
        let (upper, lower) = (top * self.width as usize, bottom * self.width as usize);
        let lut = srgb_to_linear();
        if tx == 0.0 && ty == 0.0 {
            let i = upper + left;
            return [
                self.base_with(lut, i),
                self.aorm_at(i),
                self.emissive_at(i),
                if self.normal.is_empty() { PbrTextureSet::DEFAULT_NORMAL } else { self.normal_at(i) },
            ];
        }
        let taps = [upper + left, upper + right, lower + left, lower + right];
        let [br, bg, bb] = bilinear3(taps.map(|i| self.base3_with(lut, i)), tx, ty);
        let em = if self.emissive.is_empty() {
            PbrTextureSet::DEFAULT_EMISSIVE
        } else {
            let [er, eg, eb] = bilinear3(taps.map(|i| self.emissive3_at(i)), tx, ty);
            [er, eg, eb, 1.0]
        };
        let nrm = if self.normal.is_empty() {
            PbrTextureSet::DEFAULT_NORMAL
        } else {
            let [nx, ny, nz] = bilinear3(taps.map(|i| self.normal3_at(i)), tx, ty);
            [nx, ny, nz, 1.0]
        };
        [
            [br, bg, bb, 1.0],
            if self.aorm.is_empty() { self.aorm_at(0) } else { bilinear(taps.map(|i| self.aorm_at(i)), tx, ty) },
            em,
            nrm,
        ]
    }

    /// Samples only the channels enabled in `channels` at `(u, v)` with one shared neighbor lookup,
    /// accumulating `sample * weight` into the lane slot `s`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn accum_wrap_channels(
        &self,
        lut: &[f32; 256],
        u: f32,
        v: f32,
        weight: f32,
        s: usize,
        channels: u8,
        out: &mut [&mut Lane; 10],
        normal: Option<&mut [&mut Lane; 3]>,
    ) {
        let (left, right, tx) = neighbors(u, self.width);
        let (top, bottom, ty) = neighbors(v, self.height);
        let (upper, lower) = (top * self.width as usize, bottom * self.width as usize);
        let exact = tx == 0.0 && ty == 0.0;
        let taps = [upper + left, upper + right, lower + left, lower + right];
        if (channels & FILL_BASE) != 0 {
            let [r, g, b] = if exact {
                self.base3_with(lut, taps[0])
            } else {
                bilinear3(taps.map(|i| self.base3_with(lut, i)), tx, ty)
            };
            out[0][s] += r * weight;
            out[1][s] += g * weight;
            out[2][s] += b * weight;
        }
        if (channels & FILL_AORM_ALL) != 0 {
            let [ao, rough, met, h] = if self.aorm.is_empty() {
                self.aorm_at(0)
            } else if exact {
                self.aorm_at(taps[0])
            } else {
                bilinear(taps.map(|i| self.aorm_at(i)), tx, ty)
            };
            if (channels & FILL_AO) != 0 { out[3][s] += ao * weight; }
            if (channels & FILL_ROUGHNESS) != 0 { out[4][s] += rough * weight; }
            if (channels & FILL_METALLIC) != 0 { out[5][s] += met * weight; }
            if (channels & FILL_HEIGHT) != 0 { out[6][s] += h * weight; }
        }
        if (channels & FILL_EMISSIVE) != 0 && !self.emissive.is_empty() {
            let [er, eg, eb] = if exact {
                self.emissive3_at(taps[0])
            } else {
                bilinear3(taps.map(|i| self.emissive3_at(i)), tx, ty)
            };
            out[7][s] += er * weight;
            out[8][s] += eg * weight;
            out[9][s] += eb * weight;
        }
        if let Some(nrm) = normal {
            let [nx, ny, nz] = if self.normal.is_empty() {
                [0.5, 0.5, 1.0]
            } else if exact {
                self.normal3_at(taps[0])
            } else {
                bilinear3(taps.map(|i| self.normal3_at(i)), tx, ty)
            };
            nrm[0][s] += nx * weight;
            nrm[1][s] += ny * weight;
            nrm[2][s] += nz * weight;
        }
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
        let [br, bg, bb] = bilinear3(taps.map(|i| self.base3_with(lut, i)), tx, ty);
        let em = if self.emissive.is_empty() {
            PbrTextureSet::DEFAULT_EMISSIVE
        } else {
            let [er, eg, eb] = bilinear3(taps.map(|i| self.emissive3_at(i)), tx, ty);
            [er, eg, eb, 1.0]
        };
        [
            [br, bg, bb, 1.0],
            if self.aorm.is_empty() { self.aorm_at(0) } else { bilinear(taps.map(|i| self.aorm_at(i)), tx, ty) },
            em,
        ]
    }

    /// Decodes a contiguous 1:1 row slice directly without UV coordinate generation or gather indices.
    fn decode_contiguous_row(
        &self,
        row_off: usize,
        len: usize,
        channels: u8,
        out: &mut [&mut Lane; 10],
        normal: Option<[&mut Lane; 3]>,
    ) {
        let n = len.min(SPAN);
        let [r, g, b, ao, roughness, metallic, height, er, eg, eb] = out;
        if (channels & FILL_BASE) != 0 {
            let lut = srgb_to_linear();
            let src = &self.base[row_off..row_off + n];
            for s in 0..n {
                let px = src[s];
                r[s] = lut[(px >> 16 & 0xFF) as usize];
                g[s] = lut[(px >> 8 & 0xFF) as usize];
                b[s] = lut[(px & 0xFF) as usize];
            }
        }
        if (channels & FILL_AORM_ALL) != 0 {
            if self.aorm.is_empty() {
                let [a0, r0, m0, h0] = self.aorm_at(0);
                if (channels & FILL_AO) != 0 { ao[..n].fill(a0); }
                if (channels & FILL_ROUGHNESS) != 0 { roughness[..n].fill(r0); }
                if (channels & FILL_METALLIC) != 0 { metallic[..n].fill(m0); }
                if (channels & FILL_HEIGHT) != 0 { height[..n].fill(h0); }
            } else {
                let src = &self.aorm[row_off..row_off + n];
                if (channels & FILL_AORM_ALL) == FILL_AORM_ALL {
                    for s in 0..n {
                        let px = src[s];
                        ao[s] = byte(px >> 16);
                        roughness[s] = byte(px >> 8);
                        metallic[s] = byte(px);
                        height[s] = byte(px >> 24);
                    }
                } else {
                    for s in 0..n {
                        let px = src[s];
                        if (channels & FILL_AO) != 0 { ao[s] = byte(px >> 16); }
                        if (channels & FILL_ROUGHNESS) != 0 { roughness[s] = byte(px >> 8); }
                        if (channels & FILL_METALLIC) != 0 { metallic[s] = byte(px); }
                        if (channels & FILL_HEIGHT) != 0 { height[s] = byte(px >> 24); }
                    }
                }
            }
        }
        if (channels & FILL_EMISSIVE) != 0 {
            if self.emissive.is_empty() {
                [er, eg, eb].into_iter().zip(self.emissive_at(0)).for_each(|(lane, value)| lane[..n].fill(value));
            } else {
                let glow = self.glow;
                let src = &self.emissive[row_off..row_off + n];
                for s in 0..n {
                    let px = src[s];
                    er[s] = byte(px >> 16) * glow;
                    eg[s] = byte(px >> 8) * glow;
                    eb[s] = byte(px) * glow;
                }
            }
        }
        if (channels & FILL_NORMAL) != 0 && !self.normal.is_empty() {
            if let Some([nx, ny, nz]) = normal {
                let src = &self.normal[row_off..row_off + n];
                for s in 0..n {
                    let px = src[s];
                    nx[s] = byte(px >> 16);
                    ny[s] = byte(px >> 8);
                    nz[s] = byte(px);
                }
            }
        }
    }

    /// [`Self::sample_wrap`] for a run of texels, with the same results (including normals when present).
    /// Only decodes and filters the channels selected in `channels`.
    /// When `const_v` is `Some(v0)`, all `len` lanes share the same V coordinate (e.g. unrotated UV fill rows),
    /// skipping 64x redundant V wrapping and enabling a 2-tap horizontal fast path whenever `ty == 0`.
    fn sample_lanes(
        &self,
        u: &Lane,
        v: &Lane,
        const_v: Option<f32>,
        len: usize,
        channels: u8,
        out: &mut [&mut Lane; 10],
        normal: Option<[&mut Lane; 3]>,
    ) {
        let want_base = (channels & FILL_BASE) != 0;
        let want_aorm = (channels & FILL_AORM_ALL) != 0;
        let want_emissive = (channels & FILL_EMISSIVE) != 0;
        let want_normal = (channels & FILL_NORMAL) != 0 && normal.is_some() && !self.normal.is_empty();
        if !want_base && !want_aorm && !want_emissive && !want_normal {
            return;
        }
        let n = len.min(SPAN);
        let (left, right, tx) = neighbor_lanes(u, self.width, n);
        let stride = self.width as usize;
        let mut tap00 = [0usize; SPAN];
        let (top, bottom, ty, ty_zero) = if let Some(v0) = const_v {
            let (t0, b0, ty0) = neighbors_lane_scalar(v0, self.height);
            let r_top = t0 as usize * stride;
            for s in 0..n {
                tap00[s] = r_top + left[s] as usize;
            }
            ([t0; SPAN], [b0; SPAN], [ty0; SPAN], ty0 == 0.0)
        } else {
            let (top, bottom, ty) = neighbor_lanes(v, self.height, n);
            for s in 0..n {
                tap00[s] = top[s] as usize * stride + left[s] as usize;
            }
            let ty_zero = ty[..n].iter().fold(true, |z, &t| z & (t == 0.0));
            (top, bottom, ty, ty_zero)
        };
        // Maps as detailed as the texture are read texel by texel.
        let exact = ty_zero && tx[..n].iter().fold(true, |exact, &t| exact & (t == 0.0));
        let [r, g, b, ao, roughness, metallic, height, er, eg, eb] = out;
        let lut = srgb_to_linear();
        if exact {
            if want_base {
                for s in 0..n {
                    let px = self.base[tap00[s]];
                    r[s] = lut[(px >> 16 & 0xFF) as usize];
                    g[s] = lut[(px >> 8 & 0xFF) as usize];
                    b[s] = lut[(px & 0xFF) as usize];
                }
            }
            if want_aorm {
                if self.aorm.is_empty() {
                    let [a0, r0, m0, h0] = self.aorm_at(0);
                    if (channels & FILL_AO) != 0 { ao[..n].fill(a0); }
                    if (channels & FILL_ROUGHNESS) != 0 { roughness[..n].fill(r0); }
                    if (channels & FILL_METALLIC) != 0 { metallic[..n].fill(m0); }
                    if (channels & FILL_HEIGHT) != 0 { height[..n].fill(h0); }
                } else if (channels & FILL_AORM_ALL) == FILL_AORM_ALL {
                    for s in 0..n {
                        let px = self.aorm[tap00[s]];
                        ao[s] = byte(px >> 16);
                        roughness[s] = byte(px >> 8);
                        metallic[s] = byte(px);
                        height[s] = byte(px >> 24);
                    }
                } else {
                    for s in 0..n {
                        let px = self.aorm[tap00[s]];
                        if (channels & FILL_AO) != 0 { ao[s] = byte(px >> 16); }
                        if (channels & FILL_ROUGHNESS) != 0 { roughness[s] = byte(px >> 8); }
                        if (channels & FILL_METALLIC) != 0 { metallic[s] = byte(px); }
                        if (channels & FILL_HEIGHT) != 0 { height[s] = byte(px >> 24); }
                    }
                }
            }
            if want_emissive {
                if self.emissive.is_empty() {
                    [er, eg, eb].into_iter().zip(self.emissive_at(0)).for_each(|(lane, value)| lane[..n].fill(value));
                } else {
                    let glow = self.glow;
                    for s in 0..n {
                        let px = self.emissive[tap00[s]];
                        er[s] = byte(px >> 16) * glow;
                        eg[s] = byte(px >> 8) * glow;
                        eb[s] = byte(px) * glow;
                    }
                }
            }
            if want_normal {
                if let Some([nx, ny, nz]) = normal {
                    for s in 0..n {
                        let px = self.normal[tap00[s]];
                        nx[s] = byte(px >> 16);
                        ny[s] = byte(px >> 8);
                        nz[s] = byte(px);
                    }
                }
            }
            return;
        }
        let mut tap10 = [0usize; SPAN];
        if ty_zero {
            if const_v.is_some() {
                let r_top = top[0] as usize * stride;
                for s in 0..n {
                    tap10[s] = r_top + right[s] as usize;
                }
            } else {
                for s in 0..n {
                    tap10[s] = top[s] as usize * stride + right[s] as usize;
                }
            }
            #[inline(always)]
            fn lay_lerp_x<F: Fn(u32) -> f32>(
                map: &[u32],
                tap00: &[usize; SPAN],
                tap10: &[usize; SPAN],
                tx: &Lane,
                n: usize,
                channels: &mut [(&mut Lane, u32)],
                decode: F,
            ) {
                let mut t00 = [0u32; SPAN];
                let mut t10 = [0u32; SPAN];
                for s in 0..n {
                    t00[s] = map[tap00[s]];
                    t10[s] = map[tap10[s]];
                }
                for (lane, shift) in channels {
                    let sh = *shift;
                    for s in 0..n {
                        let c00 = decode(t00[s] >> sh);
                        let c10 = decode(t10[s] >> sh);
                        lane[s] = c00 + (c10 - c00) * tx[s];
                    }
                }
            }
            if want_base {
                lay_lerp_x(&self.base, &tap00, &tap10, &tx, n, &mut [(r, 16), (g, 8), (b, 0)], |v| lut[(v & 0xFF) as usize]);
            }
            if want_aorm {
                if self.aorm.is_empty() {
                    let [a0, r0, m0, h0] = self.aorm_at(0);
                    if (channels & FILL_AO) != 0 { ao[..n].fill(a0); }
                    if (channels & FILL_ROUGHNESS) != 0 { roughness[..n].fill(r0); }
                    if (channels & FILL_METALLIC) != 0 { metallic[..n].fill(m0); }
                    if (channels & FILL_HEIGHT) != 0 { height[..n].fill(h0); }
                } else if (channels & FILL_AORM_ALL) == FILL_AORM_ALL {
                    lay_lerp_x(&self.aorm, &tap00, &tap10, &tx, n, &mut [(ao, 16), (roughness, 8), (metallic, 0), (height, 24)], byte);
                } else {
                    let mut t00 = [0u32; SPAN];
                    let mut t10 = [0u32; SPAN];
                    for s in 0..n {
                        t00[s] = self.aorm[tap00[s]];
                        t10[s] = self.aorm[tap10[s]];
                    }
                    for (bit, lane, sh) in [
                        (FILL_AO, ao, 16u32),
                        (FILL_ROUGHNESS, roughness, 8),
                        (FILL_METALLIC, metallic, 0),
                        (FILL_HEIGHT, height, 24),
                    ] {
                        if (channels & bit) == 0 {
                            continue;
                        }
                        for s in 0..n {
                            let c00 = byte(t00[s] >> sh);
                            let c10 = byte(t10[s] >> sh);
                            lane[s] = c00 + (c10 - c00) * tx[s];
                        }
                    }
                }
            }
            if want_emissive {
                if self.emissive.is_empty() {
                    [er, eg, eb].into_iter().zip(self.emissive_at(0)).for_each(|(lane, value)| lane[..n].fill(value));
                } else {
                    let glow = self.glow;
                    lay_lerp_x(&self.emissive, &tap00, &tap10, &tx, n, &mut [(er, 16), (eg, 8), (eb, 0)], |v| byte(v) * glow);
                }
            }
            if want_normal {
                if let Some([nx, ny, nz]) = normal {
                    lay_lerp_x(&self.normal, &tap00, &tap10, &tx, n, &mut [(nx, 16), (ny, 8), (nz, 0)], byte);
                }
            }
            return;
        }
        let mut tap01 = [0usize; SPAN];
        let mut tap11 = [0usize; SPAN];
        if const_v.is_some() {
            let r_top = top[0] as usize * stride;
            let r_bot = bottom[0] as usize * stride;
            for s in 0..n {
                let l = left[s] as usize;
                let r = right[s] as usize;
                tap10[s] = r_top + r;
                tap01[s] = r_bot + l;
                tap11[s] = r_bot + r;
            }
        } else {
            for s in 0..n {
                let r_top = top[s] as usize * stride;
                let r_bot = bottom[s] as usize * stride;
                tap10[s] = r_top + right[s] as usize;
                tap01[s] = r_bot + left[s] as usize;
                tap11[s] = r_bot + right[s] as usize;
            }
        }
        let taps = [&tap00, &tap10, &tap01, &tap11];
        #[inline(always)]
        fn lay_bilerp<F: Fn(u32) -> f32>(
            map: &[u32],
            taps: [&[usize; SPAN]; 4],
            tx: &Lane,
            ty: &Lane,
            n: usize,
            channels: &mut [(&mut Lane, u32)],
            decode: F,
        ) {
            let mut t00 = [0u32; SPAN];
            let mut t10 = [0u32; SPAN];
            let mut t01 = [0u32; SPAN];
            let mut t11 = [0u32; SPAN];
            for s in 0..n {
                t00[s] = map[taps[0][s]];
                t10[s] = map[taps[1][s]];
                t01[s] = map[taps[2][s]];
                t11[s] = map[taps[3][s]];
            }
            for (lane, shift) in channels {
                let sh = *shift;
                for s in 0..n {
                    let c00 = decode(t00[s] >> sh);
                    let c10 = decode(t10[s] >> sh);
                    let c01 = decode(t01[s] >> sh);
                    let c11 = decode(t11[s] >> sh);
                    let a = c00 + (c10 - c00) * tx[s];
                    let b = c01 + (c11 - c01) * tx[s];
                    lane[s] = a + (b - a) * ty[s];
                }
            }
        }
        if want_base {
            lay_bilerp(&self.base, taps, &tx, &ty, n, &mut [(r, 16), (g, 8), (b, 0)], |v| lut[(v & 0xFF) as usize]);
        }
        if want_aorm {
            if self.aorm.is_empty() {
                let [a0, r0, m0, h0] = self.aorm_at(0);
                if (channels & FILL_AO) != 0 { ao[..n].fill(a0); }
                if (channels & FILL_ROUGHNESS) != 0 { roughness[..n].fill(r0); }
                if (channels & FILL_METALLIC) != 0 { metallic[..n].fill(m0); }
                if (channels & FILL_HEIGHT) != 0 { height[..n].fill(h0); }
            } else if (channels & FILL_AORM_ALL) == FILL_AORM_ALL {
                lay_bilerp(&self.aorm, taps, &tx, &ty, n, &mut [(ao, 16), (roughness, 8), (metallic, 0), (height, 24)], byte);
            } else {
                let mut t00 = [0u32; SPAN];
                let mut t10 = [0u32; SPAN];
                let mut t01 = [0u32; SPAN];
                let mut t11 = [0u32; SPAN];
                for s in 0..n {
                    t00[s] = self.aorm[taps[0][s]];
                    t10[s] = self.aorm[taps[1][s]];
                    t01[s] = self.aorm[taps[2][s]];
                    t11[s] = self.aorm[taps[3][s]];
                }
                for (bit, lane, sh) in [
                    (FILL_AO, ao, 16u32),
                    (FILL_ROUGHNESS, roughness, 8),
                    (FILL_METALLIC, metallic, 0),
                    (FILL_HEIGHT, height, 24),
                ] {
                    if (channels & bit) == 0 {
                        continue;
                    }
                    for s in 0..n {
                        let c00 = byte(t00[s] >> sh);
                        let c10 = byte(t10[s] >> sh);
                        let c01 = byte(t01[s] >> sh);
                        let c11 = byte(t11[s] >> sh);
                        let a = c00 + (c10 - c00) * tx[s];
                        let b = c01 + (c11 - c01) * tx[s];
                        lane[s] = a + (b - a) * ty[s];
                    }
                }
            }
        }
        if want_emissive {
            if self.emissive.is_empty() {
                [er, eg, eb].into_iter().zip(self.emissive_at(0)).for_each(|(lane, value)| lane[..n].fill(value));
            } else {
                let glow = self.glow;
                lay_bilerp(&self.emissive, taps, &tx, &ty, n, &mut [(er, 16), (eg, 8), (eb, 0)], |v| byte(v) * glow);
            }
        }
        if want_normal {
            if let Some([nx, ny, nz]) = normal {
                lay_bilerp(&self.normal, taps, &tx, &ty, n, &mut [(nx, 16), (ny, 8), (nz, 0)], byte);
            }
        }
    }
}

/// A glow whose texels all have the same strength, and that strength. No texels for no glow.
fn even_glow(mut map: Vec<u32>) -> (Vec<u32>, f32) {
    let lit = map.iter().filter(|&px| px & 0x00FF_FFFF != 0);
    let Some(strongest) = lit.map(|px| glow_of(px >> 24)).reduce(f32::max) else { return (Vec::new(), 1.0) };
    if strongest > 1.0 {
        for px in &mut map {
            if (*px & 0x00FF_FFFF) != 0 {
                *px = dimmed(*px, glow_of(*px >> 24) / strongest);
            }
        }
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
    let wrapped = if (0.0..1.0).contains(&coordinate) { coordinate } else { coordinate - coordinate.floor() };
    let at = wrapped * size as f32 - 0.5;
    let below = at.floor();
    let first = below as i32;
    let last = size as i32 - 1;
    let wrap = |i: i32| if i < 0 { last } else if i > last { i - last - 1 } else { i } as usize;
    (wrap(first), wrap(first + 1), at - below)
}

/// Scalar counterpart of [`neighbor_lanes`] for a constant-V row.
#[inline]
fn neighbors_lane_scalar(coord: f32, size: u32) -> (u32, u32, f32) {
    let rest = coord - coord.trunc();
    let at = (if rest < 0.0 { rest + 1.0 } else { rest }) * size as f32 - 0.5;
    let below = at.floor();
    let i0 = below as i32;
    if size.is_power_of_two() {
        let mask = size - 1;
        ((i0 as u32) & mask, ((i0 + 1) as u32) & mask, at - below)
    } else {
        let last = size as i32 - 1;
        let wrap = |i: i32| if i < 0 { last } else if i > last { i - last - 1 } else { i } as u32;
        (wrap(i0), wrap(i0 + 1), at - below)
    }
}

/// [`neighbors`] for a run of texels.
fn neighbor_lanes(coordinates: &Lane, size: u32, len: usize) -> ([u32; SPAN], [u32; SPAN], Lane) {
    let (mut first, mut second, mut between) = ([0; SPAN], [0; SPAN], [0.0; SPAN]);
    let size_f = size as f32;
    let n = len.min(SPAN);
    if size.is_power_of_two() {
        let mask = size - 1;
        for s in 0..n {
            // Same as `rem_euclid(1.0)`.
            let rest = coordinates[s] - coordinates[s].trunc();
            let at = (if rest < 0.0 { rest + 1.0 } else { rest }) * size_f - 0.5;
            let below = at.floor();
            let i0 = below as i32;
            first[s] = (i0 as u32) & mask;
            second[s] = ((i0 + 1) as u32) & mask;
            between[s] = at - below;
        }
    } else {
        let last = size as i32 - 1;
        let wrap = |i: i32| if i < 0 { last } else if i > last { i - last - 1 } else { i } as u32;
        for s in 0..n {
            // Same as `rem_euclid(1.0)`.
            let rest = coordinates[s] - coordinates[s].trunc();
            let at = (if rest < 0.0 { rest + 1.0 } else { rest }) * size_f - 0.5;
            let below = at.floor();
            let i0 = below as i32;
            first[s] = wrap(i0);
            second[s] = wrap(i0 + 1);
            between[s] = at - below;
        }
    }
    (first, second, between)
}

/// Whether a coordinate lies where a tile blends into the next one.
#[inline]
fn near_edge(coordinate: f32, edge_blend: f32) -> bool {
    let within = coordinate - coordinate.floor();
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
fn bilinear3([c00, c10, c01, c11]: [[f32; 3]; 4], tx: f32, ty: f32) -> [f32; 3] {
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
            Self::Packed(maps) => {
                let [base_color, aorm, emissive, normal] =
                    sample_seamless(u, v, edge_blend, |u, v| maps.sample_all_wrap(u, v));
                FillTexel { normal, ..expand([base_color, aorm, emissive]) }
            }
            Self::Float(set) => {
                let [base_color, metallic, roughness, height, normal, ao, emissive] = sample_seamless(u, v, edge_blend, |su, sv| {
                    [
                        set.base_color.sample_wrap(su, sv),
                        set.metallic.sample_wrap(su, sv),
                        set.roughness.sample_wrap(su, sv),
                        set.height.sample_wrap(su, sv),
                        if set.normal.data.is_empty() { PbrTextureSet::DEFAULT_NORMAL } else { set.normal.sample_wrap(su, sv) },
                        if set.ao.data.is_empty() { PbrTextureSet::DEFAULT_AO } else { set.ao.sample_wrap(su, sv) },
                        set.emissive.sample_wrap(su, sv),
                    ]
                });
                FillTexel { base_color, metallic, roughness, height, normal, ao, emissive }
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
    let fu = u - u.floor();
    let fv = v - v.floor();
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
                let sides = triplanar_sides(p);
                for s in 0..3 {
                    if weights[s] >= 0.9999 {
                        return at(sides[s]);
                    }
                }
                let mut acc = [0.0f32; N];
                for s in 0..3 {
                    let w = weights[s];
                    if w > 0.0 {
                        let sample = at(sides[s]);
                        for k in 0..N {
                            acc[k] += sample[k] * w;
                        }
                    }
                }
                return acc;
            }
        }
        let tx = if self.tile.0.is_power_of_two() { x & (self.tile.0 - 1) } else { x % self.tile.0 };
        let ty = if self.tile.1.is_power_of_two() { y & (self.tile.1 - 1) } else { y % self.tile.1 };
        at(self.projected(i).unwrap_or_else(|| self.centre(tx, ty)))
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
        const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
        const INV_PI: f32 = 1.0 / std::f32::consts::PI;
        let p = self.surface(i)?;
        Some(match self.projection {
            ProjectionMode::Uv | ProjectionMode::Triplanar => return None,
            ProjectionMode::Planar => (p[0], p[1]),
            ProjectionMode::Cylindrical => ((p[2] - 0.5).atan2(p[0] - 0.5) * INV_TAU + 0.5, p[1]),
            ProjectionMode::Spherical => {
                let (dx, dy, dz) = (p[0] - 0.5, p[1] - 0.5, p[2] - 0.5);
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                (
                    dz.atan2(dx) * INV_TAU + 0.5,
                    (dy / r).clamp(-1.0, 1.0).asin() * INV_PI + 0.5,
                )
            }
        })
    }

    /// How much of each side of the object texel `i` shows. They add up to one.
    #[inline]
    fn triplanar_weights(&self, i: usize) -> [f32; 3] {
        let n = self.world_normal.map_or([0.0, 1.0, 0.0], |m| {
            let n = m.texel(i);
            [n[0] * 2.0 - 1.0, n[1] * 2.0 - 1.0, n[2] * 2.0 - 1.0]
        });
        let h = self.hardness;
        let weights = if (h - 4.0).abs() < 1e-4 {
            n.map(|c| {
                let c2 = c * c;
                c2 * c2
            })
        } else if (h - h.round()).abs() < 1e-4 {
            let p = h.round() as i32;
            n.map(|c| c.abs().powi(p))
        } else {
            n.map(|c| c.abs().powf(h))
        };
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
        let triplanar_edge = self.place.projection == ProjectionMode::Triplanar
            && self.place.position.is_some()
            && self.place.edge_blend > 1e-4;
        matches!(self.maps, FillMaps::Packed(_)) && !triplanar_edge
    }

    pub fn has_normal(&self) -> bool {
        match self.maps {
            FillMaps::Packed(maps) => !maps.normal.is_empty(),
            FillMaps::Float(_) => true,
        }
    }

    /// Samples the `len` texels from column `x0` of row `y` on, into one lane per channel:
    /// red, green, blue, AO, roughness, metallic, height, and the glow's red, green and blue. `normal`
    /// is left as it is by maps without normals. Only channels selected in `channels` are decoded.
    pub fn row(&self, y: usize, x0: usize, len: usize, channels: u8, mut out: [&mut Lane; 10], normal: [&mut Lane; 3]) {
        let FillMaps::Packed(maps) = self.maps else { return };
        if channels == 0 {
            return;
        }
        let place = &self.place;
        let edge_blend = place.edge_blend;
        let (tw, th) = place.tile;
        let tile_y = if th.is_power_of_two() { y & (th - 1) } else { y % th };
        if place.projection == ProjectionMode::Triplanar {
            if let Some(pos) = place.position {
                self.row_triplanar(maps, pos, y, x0, len, tile_y, channels, out, normal);
                return;
            }
        }
        let (mut u, mut v) = ([0.0; SPAN], [0.0; SPAN]);
        let mut const_v: Option<f32> = None;
        if place.projection == ProjectionMode::Uv {
            // Bit-exact 1:1 contiguous fast path for unrotated, unit-tiled, power-of-two UV fills.
            if edge_blend <= 1e-4
                && place.rotation == (0.0, 1.0)
                && place.tiling == 1.0
                && place.offset == [0.0, 0.0]
                && tw == maps.width as usize
                && th == maps.height as usize
                && tw.is_power_of_two()
                && th.is_power_of_two()
            {
                let tile_x = x0 & (tw - 1);
                if tile_x + len <= tw {
                    let has_normal = (channels & FILL_NORMAL) != 0 && !maps.normal.is_empty();
                    maps.decode_contiguous_row(tile_y * tw + tile_x, len, channels, &mut out, has_normal.then_some(normal));
                    if (channels & FILL_EMISSIVE) != 0 {
                        for (lane, glow) in out[7..].iter_mut().zip(self.emissive) {
                            if glow != 0.0 {
                                lane[..len].iter_mut().for_each(|value| *value += glow);
                            }
                        }
                    }
                    return;
                }
            }
            let inv_tw = 1.0 / tw as f32;
            let cv = (tile_y as f32 + 0.5) * (1.0 / th as f32);
            let (sin, cos) = place.rotation;
            if sin == 0.0 {
                let v_tr = ((cv - 0.5) * cos) * place.tiling + 0.5 + place.offset[1];
                const_v = Some(v_tr);
                let scale_u = cos * place.tiling;
                let base_u = 0.5 + place.offset[0];
                let need_v = edge_blend > 1e-4;
                if tw.is_power_of_two() {
                    let mask = tw - 1;
                    for s in 0..len {
                        let cu = (((x0 + s) & mask) as f32 + 0.5) * inv_tw - 0.5;
                        u[s] = cu * scale_u + base_u;
                    }
                } else {
                    for s in 0..len {
                        let cu = (((x0 + s) % tw) as f32 + 0.5) * inv_tw - 0.5;
                        u[s] = cu * scale_u + base_u;
                    }
                }
                if need_v {
                    v[..len].fill(v_tr);
                }
            } else {
                if tw.is_power_of_two() {
                    let mask = tw - 1;
                    for s in 0..len {
                        u[s] = (((x0 + s) & mask) as f32 + 0.5) * inv_tw;
                        v[s] = cv;
                    }
                } else {
                    for s in 0..len {
                        u[s] = (((x0 + s) % tw) as f32 + 0.5) * inv_tw;
                        v[s] = cv;
                    }
                }
                for s in 0..len {
                    (u[s], v[s]) = place.transform(u[s], v[s]);
                }
            }
        } else if let Some(pos) = place.position.filter(|_| place.projection != ProjectionMode::Triplanar) {
            const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
            const INV_PI: f32 = 1.0 / std::f32::consts::PI;
            let row_base = y * place.width + x0;
            let (mut px, mut py, mut pz, mut pa) = ([0.0f32; SPAN], [0.0f32; SPAN], [0.0f32; SPAN], [0.0f32; SPAN]);
            pos.lanes3(row_base, &mut px[..len], &mut py[..len], &mut pz[..len]);
            pos.lane(3, row_base, &mut pa[..len]);
            let inv_tw = 1.0 / tw as f32;
            let fallback_v = (tile_y as f32 + 0.5) * (1.0 / th as f32);
            let tw_pow2 = tw.is_power_of_two();
            let tw_mask = tw.wrapping_sub(1);
            let (sin, cos) = place.rotation;
            let (tiling, off_u, off_v) = (place.tiling, place.offset[0], place.offset[1]);
            match place.projection {
                ProjectionMode::Planar => {
                    for s in 0..len {
                        let (pu, pv) = if pa[s] >= 0.5 {
                            (px[s], py[s])
                        } else {
                            let tx = if tw_pow2 { (x0 + s) & tw_mask } else { (x0 + s) % tw };
                            ((tx as f32 + 0.5) * inv_tw, fallback_v)
                        };
                        let (cu, cv) = (pu - 0.5, pv - 0.5);
                        u[s] = (cu * cos - cv * sin) * tiling + 0.5 + off_u;
                        v[s] = (cu * sin + cv * cos) * tiling + 0.5 + off_v;
                    }
                }
                ProjectionMode::Cylindrical => {
                    for s in 0..len {
                        let (pu, pv) = if pa[s] >= 0.5 {
                            ((pz[s] - 0.5).atan2(px[s] - 0.5) * INV_TAU + 0.5, py[s])
                        } else {
                            let tx = if tw_pow2 { (x0 + s) & tw_mask } else { (x0 + s) % tw };
                            ((tx as f32 + 0.5) * inv_tw, fallback_v)
                        };
                        let (cu, cv) = (pu - 0.5, pv - 0.5);
                        u[s] = (cu * cos - cv * sin) * tiling + 0.5 + off_u;
                        v[s] = (cu * sin + cv * cos) * tiling + 0.5 + off_v;
                    }
                }
                ProjectionMode::Spherical => {
                    for s in 0..len {
                        let (pu, pv) = if pa[s] >= 0.5 {
                            let (dx, dy, dz) = (px[s] - 0.5, py[s] - 0.5, pz[s] - 0.5);
                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                            (dz.atan2(dx) * INV_TAU + 0.5, (dy / r).clamp(-1.0, 1.0).asin() * INV_PI + 0.5)
                        } else {
                            let tx = if tw_pow2 { (x0 + s) & tw_mask } else { (x0 + s) % tw };
                            ((tx as f32 + 0.5) * inv_tw, fallback_v)
                        };
                        let (cu, cv) = (pu - 0.5, pv - 0.5);
                        u[s] = (cu * cos - cv * sin) * tiling + 0.5 + off_u;
                        v[s] = (cu * sin + cv * cos) * tiling + 0.5 + off_v;
                    }
                }
                ProjectionMode::Uv | ProjectionMode::Triplanar => unreachable!(),
            }
        } else {
            let inv_tw = 1.0 / tw as f32;
            let fallback_v = (tile_y as f32 + 0.5) * (1.0 / th as f32);
            let tw_pow2 = tw.is_power_of_two();
            let tw_mask = tw.wrapping_sub(1);
            for s in 0..len {
                let tx = if tw_pow2 { (x0 + s) & tw_mask } else { (x0 + s) % tw };
                (u[s], v[s]) = place.transform((tx as f32 + 0.5) * inv_tw, fallback_v);
            }
        }
        let has_normal = (channels & FILL_NORMAL) != 0 && !maps.normal.is_empty();
        if edge_blend > 1e-4 && (0..len).any(|s| near_edge(u[s], edge_blend) | near_edge(v[s], edge_blend)) {
            if (channels & (FILL_BASE | FILL_AORM_ALL | FILL_EMISSIVE)) != 0 {
                for s in 0..len {
                    let [[r, g, b, _], aorm, [er, eg, eb, _]] = sample_seamless(u[s], v[s], edge_blend, |u, v| maps.sample_wrap(u, v));
                    for (lane, value) in out.iter_mut().zip([r, g, b].into_iter().chain(aorm).chain([er, eg, eb])) {
                        lane[s] = value;
                    }
                }
            }
            if has_normal {
                for s in 0..len {
                    let texel = maps.sample_normal(u[s], v[s], edge_blend);
                    (normal[0][s], normal[1][s], normal[2][s]) = (texel[0], texel[1], texel[2]);
                }
            }
        } else {
            maps.sample_lanes(&u, &v, const_v, len, channels, &mut out, has_normal.then_some(normal));
        }
        if (channels & FILL_EMISSIVE) != 0 {
            for (lane, glow) in out[7..].iter_mut().zip(self.emissive) {
                if glow != 0.0 {
                    lane[..len].iter_mut().for_each(|value| *value += glow);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn row_triplanar(
        &self,
        maps: &PackedPbrMaps,
        pos: &BakedMap,
        y: usize,
        x0: usize,
        len: usize,
        tile_y: usize,
        channels: u8,
        mut out: [&mut Lane; 10],
        mut normal: [&mut Lane; 3],
    ) {
        let place = &self.place;
        let (tw, th) = place.tile;
        let inv_tw = 1.0 / tw as f32;
        let fallback_v = (tile_y as f32 + 0.5) * (1.0 / th as f32);
        let tw_pow2 = tw.is_power_of_two();
        let tw_mask = tw.wrapping_sub(1);
        let row_base = y * place.width + x0;
        let (mut px, mut py, mut pz, mut pa) = ([0.0f32; SPAN], [0.0f32; SPAN], [0.0f32; SPAN], [0.0f32; SPAN]);
        pos.lanes3(row_base, &mut px[..len], &mut py[..len], &mut pz[..len]);
        pos.lane(3, row_base, &mut pa[..len]);
        let (mut nrx, mut nry, mut nrz) = ([0.5f32; SPAN], [1.0f32; SPAN], [0.5f32; SPAN]);
        if let Some(wn) = place.world_normal {
            wn.lanes3(row_base, &mut nrx[..len], &mut nry[..len], &mut nrz[..len]);
        }
        let h = place.hardness;
        let hard_4 = (h - 4.0).abs() < 1e-4;
        let hard_int = (!hard_4 && (h - h.round()).abs() < 1e-4).then_some(h.round() as i32);
        let has_normal = (channels & FILL_NORMAL) != 0 && !maps.normal.is_empty();
        let lut = srgb_to_linear();
        if (channels & FILL_BASE) != 0 {
            out[0][..len].fill(0.0);
            out[1][..len].fill(0.0);
            out[2][..len].fill(0.0);
        }
        if (channels & FILL_AO) != 0 { out[3][..len].fill(0.0); }
        if (channels & FILL_ROUGHNESS) != 0 { out[4][..len].fill(0.0); }
        if (channels & FILL_METALLIC) != 0 { out[5][..len].fill(0.0); }
        if (channels & FILL_HEIGHT) != 0 { out[6][..len].fill(0.0); }
        if (channels & FILL_EMISSIVE) != 0 {
            out[7][..len].fill(0.0);
            out[8][..len].fill(0.0);
            out[9][..len].fill(0.0);
        }
        if has_normal {
            normal[0][..len].fill(0.0);
            normal[1][..len].fill(0.0);
            normal[2][..len].fill(0.0);
        }
        let (sin, cos) = place.rotation;
        let (tiling, off_u, off_v) = (place.tiling, place.offset[0], place.offset[1]);
        let xform = |u: f32, v: f32| {
            let (cu, cv) = (u - 0.5, v - 0.5);
            ((cu * cos - cv * sin) * tiling + 0.5 + off_u, (cu * sin + cv * cos) * tiling + 0.5 + off_v)
        };
        for s in 0..len {
            if pa[s] < 0.5 {
                let tx = if tw_pow2 { (x0 + s) & tw_mask } else { (x0 + s) % tw };
                let (su, sv) = xform((tx as f32 + 0.5) * inv_tw, fallback_v);
                maps.accum_wrap_channels(lut, su, sv, 1.0, s, channels, &mut out, has_normal.then_some(&mut normal));
                continue;
            }
            let n = [nrx[s] * 2.0 - 1.0, nry[s] * 2.0 - 1.0, nrz[s] * 2.0 - 1.0];
            let weights = if hard_4 {
                n.map(|c| {
                    let c2 = c * c;
                    c2 * c2
                })
            } else if let Some(p_int) = hard_int {
                n.map(|c| c.abs().powi(p_int))
            } else {
                n.map(|c| c.abs().powf(h))
            };
            let inv = 1.0 / (weights[0] + weights[1] + weights[2]).max(1e-6);
            let sides = [(pz[s], py[s]), (px[s], pz[s]), (px[s], py[s])];
            for side in 0..3 {
                let w = weights[side] * inv;
                if w <= 0.0 {
                    continue;
                }
                let (su, sv) = xform(sides[side].0, sides[side].1);
                maps.accum_wrap_channels(lut, su, sv, w, s, channels, &mut out, has_normal.then_some(&mut normal));
            }
        }
        if (channels & FILL_EMISSIVE) != 0 {
            for (lane, glow) in out[7..].iter_mut().zip(self.emissive) {
                if glow != 0.0 {
                    lane[..len].iter_mut().for_each(|value| *value += glow);
                }
            }
        }
    }

    #[inline]
    fn at(&self, u: f32, v: f32) -> FillTexel {
        let (u, v) = self.place.transform(u, v);
        self.maps.sample(u, v, self.place.edge_blend)
    }

    fn triplanar(&self, i: usize, p: [f32; 4]) -> FillTexel {
        let weights = self.place.triplanar_weights(i);
        let sides = triplanar_sides(p);
        let mut out = FillTexel {
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: [0.0, 0.0, 0.0, 1.0],
            roughness: [0.0, 0.0, 0.0, 1.0],
            height: [0.0, 0.0, 0.0, 1.0],
            normal: [0.0, 0.0, 0.0, 1.0],
            ao: [0.0, 0.0, 0.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 1.0],
        };
        for s in 0..3 {
            let w = weights[s];
            if w <= 0.0 {
                continue;
            }
            let (u, v) = sides[s];
            let t = self.at(u, v);
            for k in 0..3 {
                out.base_color[k] += t.base_color[k] * w;
                out.metallic[k] += t.metallic[k] * w;
                out.roughness[k] += t.roughness[k] * w;
                out.height[k] += t.height[k] * w;
                out.normal[k] += t.normal[k] * w;
                out.ao[k] += t.ao[k] * w;
                out.emissive[k] += t.emissive[k] * w;
            }
        }
        out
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
    fn packed_maps_unrotated_uv_constant_v_and_ty_zero_match_float_exact() {
        for (stack_w, stack_h, tiling) in [(64u32, 32u32, 1.0f32), (96, 32, 1.0), (64, 64, 2.0), (48, 32, 1.5)] {
            let make = |use_packed: bool| {
                let mut stack = MaterialLayerStack::new(stack_w, stack_h);
                let id = stack.add_fill_layer("Fill", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
                if use_packed {
                    assert!(stack.set_fill_packed_maps(id, packed()));
                } else {
                    assert!(stack.set_fill_pbr_maps(id, Some(packed().to_pbr())));
                }
                let layer = stack.get_layer_mut(id).unwrap();
                layer.projection = ProjectionMode::Uv;
                layer.projection_tiling = tiling;
                layer.uv_rotation_rad = 0.0;
                layer.uv_offset = [0.0, 0.0];
                stack.evaluate_full();
                stack
            };
            assert_same(&make(true), &make(false), &format!("unrotated {stack_w}x{stack_h} tiling={tiling}"));
        }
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
