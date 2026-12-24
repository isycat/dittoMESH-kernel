//! Paint through a change of the texture size, the UDIM tiles or the UVs.

use super::*;
use crate::dynamesh::paint::{Move, Sheet, has_normals, move_fills, take_sharper};

/// The UVs that the paint lies on.
struct Before {
    uv: Vec<[f32; 2]>,
    /// The triangle of `uv` that each triangle of the mesh was, if they were not the same.
    was: Option<Vec<u32>>,
}

/// The triangles of `new` in `old`, found by the positions of their corners.
fn same_triangles(old: &GeometryStore, new: &GeometryStore) -> Option<Vec<u32>> {
    let corner = |g: &GeometryStore, v: u32| [&g.px, &g.py, &g.pz].map(|axis| axis[v as usize].to_bits());
    let key = |g: &GeometryStore, t: usize| [0, 1, 2].map(|k| corner(g, g.tri_indices[t * 3 + k]));
    let known: HashMap<_, u32> = (0..old.tri_count()).map(|t| (key(old, t), t as u32)).collect();
    let was: Vec<u32> = (0..new.tri_count()).map(|t| known.get(&key(new, t)).copied().unwrap_or(u32::MAX)).collect();
    was.iter().any(|&t| t != u32::MAX).then_some(was)
}

fn has_strokes(layers: &[MaterialLayer], strokes: &[RecordedPaintStroke]) -> bool {
    strokes.iter().any(|stroke| find_layer_ref(layers, stroke.layer_id).is_some())
}

/// Leaves the paint layers without paint, at another size.
fn blank(layers: &mut [MaterialLayer], custom: &BTreeMap<String, CustomChannelSpec>, size: (u32, u32)) {
    for layer in layers {
        match &mut layer.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                *channels = std::sync::Arc::new(PaintChannels::new(size.0, size.1, custom));
                *paint_alpha = std::sync::Arc::new(TiledTex::new(size.0, size.1, [0.0; 4]));
            }
            MaterialLayerKind::Group { children, .. } => blank(children, custom, size),
            _ => {}
        }
    }
}

fn resize_masks(layers: &mut [MaterialLayer], size: (u32, u32)) {
    for layer in layers {
        if let Some(mask) = &layer.mask.bitmap {
            let resized = resample_tex(&mask.to_texture().to_tex2d(), size.0, size.1).first_channel();
            layer.mask.bitmap = Some(std::sync::Arc::new(TiledTex::from_tex2d(&resized, mask.blank_value())));
        }
        if let MaterialLayerKind::Group { children, .. } = &mut layer.kind {
            resize_masks(children, size);
        }
    }
}

impl MaterialLayerStack {
    /// The UVs the paint was made for: those the open edit of the mesh found, or those the mesh has. `None` if the mesh got others
    /// without an edit.
    fn uvs_before(&self, mesh: &Mesh) -> Option<Before> {
        let Some(edit) = &mesh.open_edit else {
            let known = self.uv_gutter_key == (0, 0, 0) || self.uv_gutter_key == Self::uv_fingerprint(mesh);
            return (known && mesh.has_uvs()).then(|| Before { uv: mesh.extract_triangle_uvs(), was: None });
        };
        if !edit.has_uvs() || !mesh.has_uvs() {
            return None;
        }
        let same = edit.geometry().tri_indices == mesh.geom.tri_indices;
        let was = if same { None } else { Some(same_triangles(edit.geometry(), &mesh.geom)?) };
        Some(Before { uv: edit.triangle_uvs(), was })
    }

    /// Gives the texture set `new_tile_w` × `new_tile_h` texels in each of `new_cols` × `new_rows` UDIM tiles and moves
    /// all paint, masks and baked maps to the UVs that the mesh has now. Paint moves texel by texel. Where recorded strokes are all
    /// there is, they are painted again, which keeps them sharp. An edit of the UVs has to be open on the mesh for the old ones to be
    /// known: without them only recorded strokes come back.
    ///
    /// Returns the number of recorded dabs.
    pub fn reproject_strokes(&mut self, mesh: &mut Mesh, new_tile_w: u32, new_tile_h: u32, new_cols: u32, new_rows: u32) -> u32 {
        let was = (self.width, self.height, self.udim_cols, self.udim_rows);
        let (cols, rows) = (new_cols.clamp(1, 10), new_rows.clamp(1, 4));
        let size = (new_tile_w.max(16) * cols, new_tile_h.max(16) * rows);
        let resized = was != (size.0, size.1, cols, rows);
        let before = self.uvs_before(mesh);
        let uv = mesh.extract_triangle_uvs();
        let dabs = self.recorded_strokes.iter().map(|stroke| stroke.dabs.len() as u32).sum();
        let moved = before.as_ref().is_none_or(|before| before.was.is_some() || before.uv != uv);
        if !resized && !moved {
            self.sync_uv_gutter(mesh);
            self.keep_mesh_maps_for_undo();
            self.bake_mesh_maps_again(mesh);
            self.evaluate_dirty();
            return dabs;
        }

        let sheets = before.as_ref().map(|before| {
            let old = Sheet { uv: &before.uv, size: (was.0, was.1), grid: (was.2, was.3) };
            let from = |t: usize| before.was.as_ref().map_or(t as u32, |was| was[t]);
            (old, Sheet { uv: &uv, size, grid: (cols, rows) }, from)
        });
        self.take_size(size, (cols, rows));
        self.keep_mesh_maps_for_undo();
        // How much larger an old texel is now.
        let grows = (size.0 as f32 / cols as f32 / (was.0 as f32 / was.2.max(1) as f32)).max(size.1 as f32 / rows as f32 / (was.1 as f32 / was.3.max(1) as f32));
        let mut blanks = None;
        if (moved || grows > 1.0) && has_strokes(&self.layers, &self.recorded_strokes) {
            let mut layers = self.layers.clone();
            blank(&mut layers, &self.custom_channels, size);
            blanks = Some(layers);
        }
        if let Some((old, new, from)) = &sheets {
            let turns = moved && (has_normals(&self.layers) || self.has_foreign_normals());
            let texels = Move::between(&mesh.geom, *old, *new, from, turns);
            texels.move_layers(&mut self.layers);
            self.move_foreign_maps(|kind, map| texels.move_map(kind, map));
            drop(texels);
            if moved {
                move_fills(self, &mesh.geom, *old, *new, from);
            }
        } else {
            resize_masks(&mut self.layers, size);
            blank(&mut self.layers, &self.custom_channels, size);
            self.fit_mesh_maps();
        }
        self.invalidate_layer_caches();
        self.sync_uv_gutter(mesh);
        self.bake_mesh_maps_again(mesh);
        if let Some(layers) = blanks {
            let texels = std::mem::replace(&mut self.layers, layers);
            self.paint_strokes_again(mesh);
            let painted = std::mem::replace(&mut self.layers, texels);
            if sheets.is_some() {
                let reach = (2.0 * grows.max(1.0)).ceil().min(16.0) as usize + 1;
                take_sharper(&mut self.layers, &painted, reach);
            } else {
                self.layers = painted;
            }
            self.invalidate_layer_caches();
        }

        let has_dim_snapshot = self.undo_stack.last().is_some_and(|p| matches!(p.change, UndoChange::Structure { .. }));
        if resized && !has_dim_snapshot && self.open_edit.is_none() {
            self.forget_oldest_edits(self.undo_stack.len());
        }
        self.set_redo_aside(self.history_position());
        self.evaluate_full();
        dabs
    }

    fn take_size(&mut self, size: (u32, u32), grid: (u32, u32)) {
        (self.udim_cols, self.udim_rows) = grid;
        (self.width, self.height) = size;
        self.dirty_tiles = DirtyTileGrid::new(size.0, size.1);
        self.dirty_tiles.mark_all();
        self.last_eval_tiles = DirtyTileGrid::new(size.0, size.1);
        self.last_eval_tiles.mark_all();
        self.dirty_channels = PACK_CH_ALL;
        self.last_eval_channels = PACK_CH_ALL;
        self.below_cache = None;
        self.last_edited_layer_id = None;
        self.seams = UvSeams::default();
        self.tile_has_gutter.clear();
        self.gutter_by_tile.clear();
        self.dirty_height_varied = false;
        self.uv_gutter_key = (0, 0, 0);
        self.composite = Composite::new(size.0, size.1);
        for (name, spec) in &self.custom_channels {
            self.composite.custom.insert(name.clone(), Tex2D::new(size.0, size.1, spec.default_value));
        }
    }

    /// Paints every recorded stroke on the layers as they are.
    fn paint_strokes_again(&mut self, mesh: &Mesh) {
        let strokes = self.recorded_strokes.clone();
        let saved_align = self.brush_alignment;
        let saved_alpha = self.brush_alpha.clone();
        let saved_angle = self.brush_angle_rad;
        let saved_hardness = self.brush_falloff_hardness;
        let saved_fg = self.active_face_group;
        self.replaying_strokes = true;
        for st in &strokes {
            self.brush_alignment = st.alignment;
            self.brush_alpha = st.brush_alpha.as_deref().cloned();
            self.brush_angle_rad = st.brush_angle_rad;
            self.brush_falloff_hardness = st.hardness;
            self.active_face_group = st.face_group;
            if !st.continues {
                self.stroke_anchors.clear();
            }
            if !st.dabs.is_empty() {
                self.paint_3d_material_ribbon(
                    mesh,
                    st.layer_id,
                    &st.dabs,
                    st.brush,
                    st.maps.as_deref(),
                    st.tiling,
                    st.sym_origin,
                    st.radial_count,
                    st.radial_axis,
                    st.eraser,
                );
            }
        }
        self.stroke_anchors.clear();
        self.replaying_strokes = false;
        self.brush_alignment = saved_align;
        self.brush_alpha = saved_alpha;
        self.brush_angle_rad = saved_angle;
        self.brush_falloff_hardness = saved_hardness;
        self.active_face_group = saved_fg;
    }
}

#[cfg(test)]
#[path = "relayout_tests.rs"]
mod tests;
