//! How brushes put paint on the texels that the surface map finds: the planes they write, and what they leave to blend.

use super::*;
use crate::tiled_tex::{Tile, TileSlots};

/// The numbers a brush lays on a texel.
#[derive(Clone, Copy)]
pub(super) struct Paint {
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub height: f32,
    pub emissive: [f32; 3],
}

impl Paint {
    pub fn of(brush: &MultiChannelBrush) -> Self {
        let [r, g, b, _] = brush.base_color;
        Self { base_color: [r, g, b], metallic: brush.metallic, roughness: brush.roughness, height: brush.height, emissive: brush.emissive }
    }
}

/// The planes of a paint layer, which many threads write one tile each.
pub(super) struct PaintSlots {
    alpha: TileSlots,
    base: TileSlots,
    metallic: TileSlots<2>,
    roughness: TileSlots<1>,
    height: TileSlots<1>,
    emissive: TileSlots,
    channels: PbrChannelMask,
    opacity: f32,
}

impl PaintSlots {
    /// The planes of `kind` for `brush`, or nothing if it is no paint layer. The layer gets its own copy of what it shares.
    pub fn of(kind: &mut MaterialLayerKind, brush: &MultiChannelBrush, eraser: bool) -> Option<Self> {
        let MaterialLayerKind::Paint { channels, paint_alpha } = kind else { return None };
        let (planes, alpha) = (std::sync::Arc::make_mut(channels), std::sync::Arc::make_mut(paint_alpha));
        if !eraser && brush.channels.contains(PbrChannelMask::EMISSIVE) {
            planes.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }
        Some(Self {
            alpha: alpha.slots(),
            base: planes.base_color.slots(),
            metallic: planes.metallic.slots(),
            roughness: planes.roughness.slots(),
            height: planes.height.slots(),
            emissive: planes.emissive.slots(),
            channels: brush.channels,
            opacity: brush.base_color[3].clamp(0.0, 1.0),
        })
    }

    /// Opens the planes of a tile that the brush paints.
    ///
    /// # Safety
    /// The layer must be alive and unborrowed for as long as the tile is used, and no other thread may use the same tile.
    #[inline(always)]
    pub unsafe fn open(&self, slot: usize) -> PaintTile {
        let has = |channel| self.channels.contains(channel);
        let opacity = has(PbrChannelMask::OPACITY);
        // SAFETY: passed on to the caller.
        unsafe {
            PaintTile {
                alpha: self.alpha.write(slot),
                base: open(self.base, slot, has(PbrChannelMask::BASE_COLOR) || opacity),
                metallic: open(self.metallic, slot, has(PbrChannelMask::METALLIC) || opacity),
                roughness: open(self.roughness, slot, has(PbrChannelMask::ROUGHNESS)),
                height: open(self.height, slot, has(PbrChannelMask::HEIGHT)),
                emissive: open(self.emissive, slot, has(PbrChannelMask::EMISSIVE)),
                has_base: has(PbrChannelMask::BASE_COLOR),
                has_metallic: has(PbrChannelMask::METALLIC),
                opacity: opacity.then_some(self.opacity),
            }
        }
    }

    /// Takes the `share` of the brush that each texel gets off its paint. Planes that were never painted here stay as they are.
    ///
    /// # Safety
    /// As for [`Self::open`].
    pub unsafe fn erase(&self, slot: usize, hits: &Hits, share: impl Fn(usize) -> f32) {
        // SAFETY: passed on to the caller. A pointer that isn't null leads to a tile of this layer's own.
        let mut alpha = unsafe { self.alpha.write_painted(slot).as_mut() };
        let mut metallic = unsafe { self.metallic.write_painted(slot).as_mut() };
        let mut emissive = unsafe { self.emissive.write_painted(slot).as_mut() };
        hits.for_each(|texel, weight| {
            let keep = (1.0 - weight * share(texel)).clamp(0.0, 1.0);
            let fade = |value: &mut f32| *value = (*value * keep).clamp(0.0, 1.0);
            if let Some(alpha) = &mut alpha {
                alpha[texel].iter_mut().for_each(fade);
            }
            if let Some(metallic) = &mut metallic {
                fade(&mut metallic[texel][1]);
            }
            if let Some(emissive) = &mut emissive {
                fade(&mut emissive[texel][3]);
            }
        });
    }
}

/// # Safety
/// As for [`PaintSlots::open`].
#[inline(always)]
unsafe fn open<const N: usize>(slots: TileSlots<N>, slot: usize, wanted: bool) -> *mut Tile<N> {
    // SAFETY: passed on to the caller.
    if wanted { unsafe { slots.write(slot) } } else { std::ptr::null_mut() }
}

/// The planes of one tile. Those of channels that the brush leaves alone are null.
pub(super) struct PaintTile {
    alpha: *mut Tile,
    base: *mut Tile,
    metallic: *mut Tile<2>,
    roughness: *mut Tile<1>,
    height: *mut Tile<1>,
    emissive: *mut Tile,
    has_base: bool,
    has_metallic: bool,
    opacity: Option<f32>,
}

impl PaintTile {
    #[inline(always)]
    pub fn is_standard_pbr4(&self) -> bool {
        self.has_base
            && self.has_metallic
            && !self.roughness.is_null()
            && !self.height.is_null()
            && self.opacity.is_none()
            && self.emissive.is_null()
    }

    /// Fast-path for standard 4-channel PBR brushes (BaseColor + Metallic + Roughness + Height, no Opacity/Emissive):
    /// computes `accum_channel_alpha` once instead of 4× whenever all 4 channels share the same accumulated alpha.
    ///
    /// # Safety
    /// As for [`Self::lay`], with [`Self::is_standard_pbr4`] true.
    #[inline(always)]
    pub unsafe fn lay_pbr4(
        &mut self,
        texel: usize,
        weight: f32,
        base_color: [f32; 3],
        metallic: f32,
        roughness: f32,
        height: f32,
    ) {
        // SAFETY: the tile is this thread's alone, and `is_standard_pbr4` guarantees all four planes are non-null.
        unsafe {
            let alphas = &mut (*self.alpha)[texel];
            let a0 = alphas[0];
            let (s0, s1, s2, s3) = if a0 == alphas[1] && a0 == alphas[2] && a0 == alphas[3] {
                let (alpha, share) = accum_channel_alpha(a0, weight);
                *alphas = [alpha; 4];
                (share, share, share, share)
            } else {
                let (na0, sh0) = accum_channel_alpha(a0, weight);
                let (na1, sh1) = if alphas[1] == a0 { (na0, sh0) } else { accum_channel_alpha(alphas[1], weight) };
                let (na2, sh2) = if alphas[2] == alphas[1] {
                    (na1, sh1)
                } else if alphas[2] == a0 {
                    (na0, sh0)
                } else {
                    accum_channel_alpha(alphas[2], weight)
                };
                let (na3, sh3) = if alphas[3] == alphas[2] {
                    (na2, sh2)
                } else if alphas[3] == a0 {
                    (na0, sh0)
                } else {
                    accum_channel_alpha(alphas[3], weight)
                };
                *alphas = [na0, na1, na2, na3];
                (sh0, sh1, sh2, sh3)
            };
            let color = &mut (*self.base)[texel];
            color[0] += (base_color[0] - color[0]) * s0;
            color[1] += (base_color[1] - color[1]) * s0;
            color[2] += (base_color[2] - color[2]) * s0;
            let [mt, _] = &mut (*self.metallic)[texel];
            *mt += (metallic - *mt) * s1;
            let [rg] = &mut (*self.roughness)[texel];
            *rg += (roughness - *rg) * s2;
            let [ht] = &mut (*self.height)[texel];
            *ht += (height - *ht) * s3;
        }
    }

    /// Lays paint over a texel.
    ///
    /// # Safety
    /// As for [`PaintSlots::open`], which gave this tile.
    #[inline(always)]
    pub unsafe fn lay(&mut self, texel: usize, weight: f32, paint: &Paint) {
        // SAFETY: the tile is this thread's alone, and `open` gave a plane for every channel that is asked for here.
        unsafe {
            let alphas = &mut (*self.alpha)[texel];
            let a0 = alphas[0];
            if self.has_base
                && self.has_metallic
                && !self.roughness.is_null()
                && !self.height.is_null()
                && a0 == alphas[1]
                && a0 == alphas[2]
                && a0 == alphas[3]
            {
                let (alpha, share) = accum_channel_alpha(a0, weight);
                *alphas = [alpha; 4];
                let color = &mut (*self.base)[texel];
                color[0] += (paint.base_color[0] - color[0]) * share;
                color[1] += (paint.base_color[1] - color[1]) * share;
                color[2] += (paint.base_color[2] - color[2]) * share;
                if let Some(opacity) = self.opacity {
                    let [_, painted] = &mut (*self.metallic)[texel];
                    let (oa, os) = accum_channel_alpha(*painted, weight);
                    *painted = oa;
                    color[3] += (opacity - color[3]) * os;
                }
                let [metallic, _] = &mut (*self.metallic)[texel];
                *metallic += (paint.metallic - *metallic) * share;
                let [roughness] = &mut (*self.roughness)[texel];
                *roughness += (paint.roughness - *roughness) * share;
                let [height] = &mut (*self.height)[texel];
                *height += (paint.height - *height) * share;
                if !self.emissive.is_null() {
                    let glow = &mut (*self.emissive)[texel];
                    let (ea, es) = accum_channel_alpha(glow[3], weight);
                    glow[0] += (paint.emissive[0] - glow[0]) * es;
                    glow[1] += (paint.emissive[1] - glow[1]) * es;
                    glow[2] += (paint.emissive[2] - glow[2]) * es;
                    glow[3] = ea;
                }
                return;
            }
            if self.has_base {
                let (alpha, share) = accum_channel_alpha(alphas[0], weight);
                alphas[0] = alpha;
                let color = &mut (*self.base)[texel];
                color[0] += (paint.base_color[0] - color[0]) * share;
                color[1] += (paint.base_color[1] - color[1]) * share;
                color[2] += (paint.base_color[2] - color[2]) * share;
            }
            if let Some(opacity) = self.opacity {
                let [_, painted] = &mut (*self.metallic)[texel];
                let (alpha, share) = accum_channel_alpha(*painted, weight);
                *painted = alpha;
                let color = &mut (*self.base)[texel];
                color[3] += (opacity - color[3]) * share;
            }
            if self.has_metallic {
                let (alpha, share) = accum_channel_alpha(alphas[1], weight);
                alphas[1] = alpha;
                let [metallic, _] = &mut (*self.metallic)[texel];
                *metallic += (paint.metallic - *metallic) * share;
            }
            if !self.roughness.is_null() {
                let (alpha, share) = accum_channel_alpha(alphas[2], weight);
                alphas[2] = alpha;
                let [roughness] = &mut (*self.roughness)[texel];
                *roughness += (paint.roughness - *roughness) * share;
            }
            if !self.height.is_null() {
                let (alpha, share) = accum_channel_alpha(alphas[3], weight);
                alphas[3] = alpha;
                let [height] = &mut (*self.height)[texel];
                *height += (paint.height - *height) * share;
            }
            if !self.emissive.is_null() {
                let glow = &mut (*self.emissive)[texel];
                let (alpha, share) = accum_channel_alpha(glow[3], weight);
                glow[0] += (paint.emissive[0] - glow[0]) * share;
                glow[1] += (paint.emissive[1] - glow[1]) * share;
                glow[2] += (paint.emissive[2] - glow[2]) * share;
                glow[3] = alpha;
            }
        }
    }
}

impl PaintTile {
    /// Mixes a color straight into what a texel holds, painted or not.
    ///
    /// # Safety
    /// As for [`Self::lay`], with a brush that paints the base color.
    pub unsafe fn mix_color(&mut self, texel: usize, weight: f32, color: [f32; 3]) {
        // SAFETY: passed on to the caller.
        let (alpha, base) = unsafe { (&mut (*self.alpha)[texel], &mut (*self.base)[texel]) };
        alpha[0] = accum_channel_alpha(alpha[0], weight).0;
        for k in 0..3 {
            base[k] += (color[k] - base[k]) * weight;
        }
    }
}

/// Where symmetry puts the copies of a single dab. Unlike those of a stroke they are not moved onto the surface.
pub(super) fn dab_copies(center: [f32; 3], symmetry: SymmetryFlags, origin: [f32; 3], radial_count: u32, radial_axis: u32) -> Vec<Vec<[f32; 3]>> {
    let [x, y, z] = std::array::from_fn(|k| center[k] - origin[k]);
    let copy = |(sin, cos, sign): (f32, f32, [f32; 3])| {
        let turned = match radial_axis {
            0 => [x, y * cos - z * sin, y * sin + z * cos],
            2 => [x * cos - y * sin, x * sin + y * cos, z],
            _ => [x * cos + z * sin, y, -x * sin + z * cos],
        };
        vec![std::array::from_fn(|k| turned[k] * sign[k] + origin[k])]
    };
    symmetry_copies(symmetry, radial_count).into_iter().map(copy).collect()
}

/// The way the faces under each of the [`dab_copies`] must look, where the ones under the dab itself must look to `front`.
pub(super) fn dab_fronts(front: Option<[f32; 3]>, symmetry: SymmetryFlags, radial_count: u32, radial_axis: u32) -> Vec<Option<[f32; 3]>> {
    symmetry_copies(symmetry, radial_count).into_iter().map(|copy| front.map(|front| copied_direction(copy, radial_axis, front))).collect()
}

/// A dab that symmetry mirrors at the middle of the mesh, together with the way its faces must look.
pub(super) struct MirroredDab {
    copies: Vec<Vec<[f32; 3]>>,
    fronts: Vec<Option<[f32; 3]>>,
}

impl MirroredDab {
    pub fn new(center: [f32; 3], symmetry: SymmetryFlags, front: Option<[f32; 3]>) -> Self {
        Self { copies: dab_copies(center, symmetry, [0.0; 3], 1, 1), fronts: dab_fronts(front, symmetry, 1, 1) }
    }

    /// All copies as one step. Right for paint that is the same wherever copies overlap.
    pub fn whole(&self, front_min: f32, radius: f32, strength: f32, falloff: FalloffCurve, face_group: Option<i32>) -> Dabs<'_> {
        Dabs {
            copies: &self.copies,
            fronts: &self.fronts,
            front_min,
            frames: &[],
            radius: radius.max(1e-5),
            falloff,
            hardness: 0.0,
            strength,
            flow: 1.0,
            stamp: None,
            angle: 0.0,
            face_group,
        }
    }
}

/// Whether a dab has a place and a size at all.
pub(super) fn is_sound(center: [f32; 3], radius: f32, strength: f32) -> bool {
    center.iter().chain([&radius, &strength]).all(|number| number.is_finite())
}

impl MaterialLayerStack {
    /// Paints layer `layer_id` with `dabs`: calls `apply` with the open planes of each tile and what is hit in it, from many
    /// threads. Returns the painted tiles, or nothing if it is no paint layer.
    pub(super) fn paint_tiles(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        dabs: &Dabs,
        brush: &MultiChannelBrush,
        apply: impl Fn(u32, &mut PaintTile, &Hits) + Sync,
    ) -> Option<Vec<Painted>> {
        self.ensure_cached_tri_uvs(mesh);
        let source = uv_mesh(mesh, &self.cached_tri_uvs, (self.width, self.height), (self.udim_cols, self.udim_rows));
        let slots = PaintSlots::of(&mut find_layer_mut(&mut self.layers, layer_id)?.kind, brush, false)?;
        Some(self.surface.paint(&source, dabs, |tile, hits| {
            // SAFETY: a tile is painted by one thread at a time, and the layer stays as it is until the call ends.
            apply(tile, &mut unsafe { slots.open(tile as usize) }, hits);
        }))
    }

    /// Erases layer `layer_id` with `dabs`. Each texel gets a `share` of the brush, by its place in the texture.
    pub(super) fn erase_tiles(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        dabs: &Dabs,
        brush: &MultiChannelBrush,
        share: impl Fn(usize, usize) -> f32 + Sync,
    ) -> Option<Vec<Painted>> {
        self.ensure_cached_tri_uvs(mesh);
        let source = uv_mesh(mesh, &self.cached_tri_uvs, (self.width, self.height), (self.udim_cols, self.udim_rows));
        let slots = PaintSlots::of(&mut find_layer_mut(&mut self.layers, layer_id)?.kind, brush, true)?;
        let columns = self.dirty_tiles.cols as usize;
        Some(self.surface.paint(&source, dabs, |tile, hits| {
            let tile = tile as usize;
            let share = |texel: usize| share(tile % columns * 64 + texel % 64, tile / columns * 64 + texel / 64);
            // SAFETY: a tile is painted by one thread at a time, and the layer stays as it is until the call ends.
            unsafe { slots.erase(tile, hits, share) };
        }))
    }

    /// Lays the same paint on all texels under `dabs`, or erases them.
    pub(super) fn paint_evenly(&mut self, mesh: &Mesh, layer_id: u32, dabs: &Dabs, brush: &MultiChannelBrush, eraser: bool) -> u32 {
        let paint = Paint::of(brush);
        let painted = if eraser {
            self.erase_tiles(mesh, layer_id, dabs, brush, |_, _| 1.0)
        } else {
            // SAFETY: the tile is the one that `paint_tiles` opened for this thread.
            self.paint_tiles(mesh, layer_id, dabs, brush, |_, tile, hits| {
                if tile.is_standard_pbr4() {
                    hits.for_each(|texel, weight| unsafe {
                        tile.lay_pbr4(texel, weight, paint.base_color, paint.metallic, paint.roughness, paint.height)
                    });
                } else {
                    hits.for_each(|texel, weight| unsafe { tile.lay(texel, weight, &paint) });
                }
            })
        };
        let texels = self.note_painted(layer_id, &painted.unwrap_or_default(), pack_channels_for_pbr_mask(brush.channels, eraser));
        self.dirty_height_varied |= texels > 0 && brush.channels.contains(PbrChannelMask::HEIGHT) && (brush.height - 0.5).abs() > 1e-4;
        texels
    }

    /// Leaves painted tiles of a layer to be blended, and to be taken back with the open stroke. Returns how many texels it were.
    pub(super) fn note_painted(&mut self, layer_id: u32, painted: &[Painted], channels: u32) -> u32 {
        let (size, columns) = ((self.width, self.height), self.dirty_tiles.cols);
        let joined = |a: Option<[u32; 4]>, [x0, y0, x1, y1]: [u32; 4]| {
            Some(a.map_or([x0, y0, x1, y1], |[ax0, ay0, ax1, ay1]| [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)]))
        };
        let (mut texels, mut rect) = (0u32, None);
        for &Painted { tile, texels: within, bounds: [x0, y0, x1, y1] } in painted {
            texels = texels.saturating_add(within);
            self.dirty_tiles.mark_tile_local_rect(tile, x0, y0, x1, y1);
            let (left, top) = ((tile % columns) << DIRTY_TILE_SHIFT, (tile / columns) << DIRTY_TILE_SHIFT);
            let ends = [(left + u32::from(x1)).min(size.0), (top + u32::from(y1)).min(size.1)];
            rect = joined(rect, [left + u32::from(x0), top + u32::from(y0), ends[0], ends[1]]);
        }
        if let Some(rect) = rect {
            self.dirty_channels |= channels;
            self.note_layer_edit(layer_id);
            self.dirty_rect = joined(self.dirty_rect, rect);
            if let Some(stroke) = self.stroke_undo.as_mut().filter(|stroke| stroke.layer_id == layer_id) {
                stroke.rect = joined(stroke.rect, rect);
            }
        }
        texels
    }
}

/// A mesh with its UVs in a texture. `expanded` is `cached_tri_uvs`, which is empty where the mesh needs none.
pub(super) fn uv_mesh<'a>(mesh: &'a Mesh, expanded: &'a [[f32; 2]], size: (u32, u32), udims: (u32, u32)) -> UvMesh<'a> {
    UvMesh { mesh, expanded: (!expanded.is_empty()).then_some(expanded), size, udims }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    const SIZE: u32 = 256;

    /// How much of a dab each texel gets, worked out from every triangle of the mesh.
    fn searched(mesh: &Mesh, center: [f32; 3], radius: f32, strength: f32, front: Option<[f32; 3]>) -> Vec<f32> {
        let (geom, uvs) = (&mesh.geom, mesh.extract_triangle_uvs());
        let mut weights = vec![0.0f32; (SIZE * SIZE) as usize];
        for tri in 0..geom.tri_count() {
            let vertices: [usize; 3] = std::array::from_fn(|k| geom.tri_indices[tri * 3 + k] as usize);
            let [a, b, c] = tri_uvs_to_atlas_px([uvs[tri * 3], uvs[tri * 3 + 1], uvs[tri * 3 + 2]], SIZE, SIZE, 1, 1);
            let area = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
            if area.abs() < 1e-8 {
                continue;
            }
            let own = crate::paint_tile_engine::triangle_normal(geom, vertices[0], vertices[1], vertices[2]);
            for texel in 0..weights.len() {
                let (x, y) = ((texel as u32 % SIZE) as f32 + 0.5 - c[0], (texel as u32 / SIZE) as f32 + 0.5 - c[1]);
                let (l0, l1) = (((b[1] - c[1]) * x + (c[0] - b[0]) * y) / area, ((c[1] - a[1]) * x + (a[0] - c[0]) * y) / area);
                let shares = [l0, l1, 1.0 - l0 - l1];
                if shares.iter().any(|&share| share < -1e-4) || weights[texel] > 0.0 {
                    continue;
                }
                let mix = |values: [&Vec<f32>; 3]| values.map(|values| (0..3).map(|k| values[vertices[k]] * shares[k]).sum::<f32>());
                let (at, normal) = (mix([&geom.px, &geom.py, &geom.pz]), mix([&geom.nx, &geom.ny, &geom.nz]));
                let distance = (0..3).map(|k| (at[k] - center[k]).powi(2)).sum::<f32>().sqrt() / radius;
                let facing = front.map_or(1.0, |front| ((dot3(normal, front).max(dot3(own, front)) - 0.05) / 0.15).clamp(0.0, 1.0));
                if distance < 1.0 {
                    weights[texel] = smoothstep01(1.0 - distance) * strength * facing;
                }
            }
        }
        weights
    }

    #[test]
    fn dabs_paint_what_a_search_of_all_triangles_finds() {
        let mut mesh = primitives::make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let front = normalize3([0.8, 0.5, 0.3]);
        let (center, radius) = ([0.7, 0.5, 0.45], 0.5);
        for (is_turned, is_mirrored) in [(false, false), (true, false), (true, true)] {
            let front = is_turned.then_some(front);
            let mut expected = searched(&mesh, center, radius, 0.8, front);
            if is_mirrored {
                let across = |[x, y, z]: [f32; 3]| [-x, y, z];
                let other = searched(&mesh, across(center), radius, 0.8, front.map(across));
                expected.iter_mut().zip(other).for_each(|(weight, other)| *weight = 1.0 - (1.0 - *weight) * (1.0 - other));
            }
            assert!(expected.iter().filter(|&&weight| weight > 0.1).count() > 300);
            let symmetry = if is_mirrored { SymmetryFlags::X } else { SymmetryFlags::NONE };
            let mut stack = MaterialLayerStack::new(SIZE, SIZE);
            stack.sync_uv_gutter(&mesh);
            let layer = stack.add_paint_layer("Paint");
            stack.brush_front_face = front;
            stack.paint_custom_3d_dab(&mesh, layer, "Wear", center, [1.0; 4], radius, 0.8, FalloffCurve::Smooth, symmetry);
            let brush = MultiChannelBrush { radius, strength: 0.8, symmetry, front_face_normal: front, front_face_min_dot: 0.05, ..Default::default() };
            stack.paint_3d_dab(&mesh, layer, center, brush);
            let Some(MaterialLayerKind::Paint { channels, paint_alpha }) = stack.get_layer(layer).map(|layer| &layer.kind) else { panic!("a paint layer") };
            let wear = &channels.custom["Wear"];
            for (texel, &weight) in expected.iter().enumerate() {
                for (what, painted) in [("custom channel", wear.data[texel][3]), ("color", paint_alpha.data[texel][0])] {
                    assert!((painted - weight).abs() < 1e-4, "{what}, texel {texel}: {painted} instead of {weight}, mirrored {is_mirrored}");
                }
            }
        }
    }

    /// A copy counts as facing the brush where a dab at its place does that is seen from the copied direction.
    #[test]
    fn copies_of_a_dab_look_from_their_own_side() {
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 24);
        mesh.ensure_ray_bvh();
        let front = normalize3([0.5, 0.3, 0.8]);
        let (center, radius) = (normalize3([0.55, 0.35, 0.75]), 0.3);
        let all = SymmetryFlags(SymmetryFlags::X.0 | SymmetryFlags::Y.0 | SymmetryFlags::Z.0);
        let paint = |tool: &str, center: [f32; 3], front: [f32; 3], symmetry: SymmetryFlags, turns: u32, axis: u32| -> Vec<f32> {
            let mut stack = MaterialLayerStack::new(SIZE, SIZE);
            stack.add_fill_layer("Base", [0.5; 4], 0.0, 0.5, 0.5);
            let layer = stack.add_paint_layer("Paint");
            stack.brush_front_face = Some(front);
            (stack.brush_sym_origin, stack.brush_radial_count, stack.brush_radial_axis) = ([0.0; 3], turns, axis);
            let brush = MultiChannelBrush { radius, strength: 0.8, symmetry, ..Default::default() };
            let (falloff, origin) = (FalloffCurve::Smooth, [0.0; 3]);
            let texels = match tool {
                "material" => stack.paint_3d_material_dab(&mesh, layer, center, brush, None, 1.0, origin, turns, axis, false),
                "clone" => stack.paint_3d_clone_dab(&mesh, layer, [0.0, 1.0, 0.0], center, radius, 0.8, falloff, symmetry, origin, turns, axis),
                "smudge" => stack.paint_3d_smudge_dab_ex(&mesh, layer, [0.0, 1.0, 0.0], center, radius, 0.8, falloff, symmetry, origin, turns, axis),
                _ => stack.paint_mask_3d_dab(&mesh, layer, center, 1.0, radius, 0.8, falloff, symmetry),
            };
            assert!(texels > 0, "{tool} paints nothing at {center:?}");
            let layer = stack.get_layer(layer).expect("the painted layer");
            match (&layer.mask.bitmap, &layer.kind) {
                (Some(mask), _) => (0..(SIZE * SIZE) as usize).map(|texel| mask.data[texel][0]).collect(),
                (None, MaterialLayerKind::Paint { paint_alpha, .. }) => (0..(SIZE * SIZE) as usize).map(|texel| paint_alpha.data[texel][0]).collect(),
                _ => panic!("a paint layer"),
            }
        };
        let mut wrong = Vec::new();
        for tool in ["material", "clone", "smudge", "mask"] {
            for (symmetry, turns, axis) in [(SymmetryFlags::X, 1, 1), (SymmetryFlags::Z, 1, 1), (all, 1, 1), (SymmetryFlags::NONE, 3, 0), (SymmetryFlags::X, 2, 2)] {
                let mut expected = vec![0.0f32; (SIZE * SIZE) as usize];
                for copy in symmetry_copies(symmetry, turns) {
                    let place = |at| copied_direction(copy, axis, at);
                    let alone = paint(tool, place(center), place(front), SymmetryFlags::NONE, 1, axis);
                    expected.iter_mut().zip(alone).for_each(|(sum, weight)| *sum = 1.0 - (1.0 - *sum) * (1.0 - weight));
                }
                let together = paint(tool, center, front, symmetry, turns, axis);
                let off = expected.iter().zip(&together).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                if off >= 1e-3 {
                    wrong.push(format!("{tool}, symmetry {}, {turns} turns on axis {axis}: off by {off}", symmetry.0));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn baking_after_painting_follows_changes_of_the_mesh() {
        let mut mesh = primitives::make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = stack.add_paint_layer("Paint");
        let brush = MultiChannelBrush { radius: 0.4, ..Default::default() };
        for stretch in [1.0, 1.5] {
            mesh.geom.py.iter_mut().for_each(|y| *y *= stretch);
            mesh.geom.recompute_normals_full();
            mesh.geom.recompute_aabb();
            mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
            mesh.geom.ensure_adjacency();
            assert!(stack.paint_3d_dab(&mesh, layer, [1.0, 0.0, 0.0], brush) > 0);
            let mask = BAKE_MAP_POSITION | BAKE_MAP_WORLD_NORMAL | BAKE_MAP_CURVATURE;
            let shared = stack.bake_maps_of(&mesh, None, 0.0, 1, 2, mask);
            let alone = bake_from_highpoly_udim(&mesh, None, SIZE, SIZE, 1, 1, 0.0, 1, 2, mask, false);
            assert_eq!(shared.len(), 3);
            assert!(shared.iter().all(|(kind, map)| map.data == alone[kind].data), "Maps differ after a stretch by {stretch}");
        }
    }
}
