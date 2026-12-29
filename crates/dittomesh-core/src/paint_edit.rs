//! One step of history for one edit of the layers, whatever the edit does inside.
//!
//! The counterpart of `edit_history.rs` for painted materials: settings of layers save nothing by
//! themselves, and other operations save the layers once or more. Between
//! [`MaterialLayerStack::begin_edit`] and [`MaterialLayerStack::end_edit`] they make one step.
//! Layers share their tiles with their copies, so a copy of the list costs next to nothing.

use super::*;

/// The layers as an open edit found them.
#[derive(Debug, Clone)]
pub(super) struct OpenPaintEdit {
    layers: Vec<MaterialLayer>,
    next_id: u32,
    dims: (u32, u32, u32, u32),
    position: u64,
    strokes: usize,
    /// The baked maps, if the edit gives the mesh another UV layout.
    mesh_maps: Option<HashMap<MeshMapKind, BakedMap>>,
    height_normal_strength: f32,
}

fn settle_all(layers: &mut [MaterialLayer]) {
    for layer in layers {
        layer.settle_steps();
        if let MaterialLayerKind::Group { children, .. } = &mut layer.kind {
            settle_all(children);
        }
    }
}

impl MaterialLayerStack {
    /// How many edits lie behind the layers, counting the ones forgotten for memory.
    pub fn history_position(&self) -> u64 {
        self.forgotten_edits + self.undo_stack.len() as u64
    }

    /// A copy of the layers that starts a history of its own.
    pub fn clone_without_history(&self) -> Self {
        let step = self.history_position();
        let slot_maps = self.slot_maps.as_ref().filter(|slots| slots.step == step).map(|slots| {
            let mut cloned = (**slots).clone();
            cloned.step = 0;
            std::sync::Arc::new(cloned)
        });
        let mut dirty_tiles = DirtyTileGrid::new(self.width, self.height);
        dirty_tiles.mark_all();
        Self {
            width: self.width,
            height: self.height,
            udim_cols: self.udim_cols,
            udim_rows: self.udim_rows,
            active_face_group: self.active_face_group,
            seam_blend_px: self.seam_blend_px,
            normal_flip_green: self.normal_flip_green,
            color_depth: self.color_depth,
            color_space: self.color_space,
            hdr_unclamped: self.hdr_unclamped,
            custom_channels: self.custom_channels.clone(),
            layers: self.layers.clone(),
            mesh_maps: self.mesh_maps.clone(),
            composite: self.composite.clone(),
            height_normal_strength: self.height_normal_strength,
            slot_maps,
            next_id: self.next_id,
            dirty_rect: Some([0, 0, self.width, self.height]),
            last_eval_rect: self.last_eval_rect,
            // What was worked out about the surface belongs to the other mesh.
            uv_gutter_source: Vec::new(),
            uv_inside_mask: Vec::new(),
            uv_strict_inside: Vec::new(),
            seams: UvSeams::default(),
            uv_gutter_key: (0, 0, 0),
            surface_version: super::live_preview::new_surface_version(),
            cached_tri_uvs: Vec::new(),
            cached_tri_uvs_key: (0, 0, 0),
            stroke_undo: None,
            stroke_anchors: Vec::new(),
            brush_alignment: self.brush_alignment,
            brush_alpha: self.brush_alpha.clone(),
            brush_angle_rad: self.brush_angle_rad,
            brush_emissive: self.brush_emissive,
            brush_front_face: self.brush_front_face,
            brush_sym_origin: self.brush_sym_origin,
            brush_radial_count: self.brush_radial_count,
            brush_radial_axis: self.brush_radial_axis,
            brush_falloff_hardness: self.brush_falloff_hardness,
            dirty_tiles,
            last_eval_tiles: self.last_eval_tiles.clone(),
            dirty_channels: super::PACK_CH_ALL,
            last_eval_channels: self.last_eval_channels,
            tile_has_gutter: Vec::new(),
            gutter_by_tile: Vec::new(),
            dirty_height_varied: self.dirty_height_varied,
            eval_gutter_scratch: Vec::new(),
            eval_tiles_scratch: None,
            eval_dirty_ids_scratch: Vec::new(),
            eval_rects_scratch: Vec::new(),
            surface: Default::default(),
            below_cache: None,
            last_edited_layer_id: None,
            last_eval_layer_passes: 0,
            recorded_strokes: self.recorded_strokes.clone(),
            active_records: Vec::new(),
            active_mask_records: Vec::new(),
            steps_cache: super::layer_steps::StepsCache::default(),
            replaying_strokes: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            forgotten_edits: 0,
            cleared_redo: None,
            open_edit: None,
            history_budget: self.history_budget,
        }
    }

    pub(super) fn forget_oldest_edits(&mut self, count: usize) {
        self.undo_stack.drain(..count);
        self.forgotten_edits += count as u64;
    }

    /// A new edit takes the place of what could be repeated at the position `at`.
    pub(super) fn set_redo_aside(&mut self, at: u64) {
        if !self.redo_stack.is_empty() {
            self.cleared_redo = Some((at, std::mem::take(&mut self.redo_stack)));
        }
    }

    /// Starts an edit: what follows, up to [`Self::end_edit`], is one step of the history.
    pub fn begin_edit(&mut self) {
        if self.stroke_undo.is_some() {
            self.end_paint_stroke();
        }
        self.cleared_redo = None;
        settle_all(&mut self.layers);
        self.open_edit = Some(OpenPaintEdit {
            layers: clone_layers_for_undo(&self.layers),
            next_id: self.next_id,
            dims: (self.width, self.height, self.udim_cols, self.udim_rows),
            position: self.history_position(),
            strokes: self.recorded_strokes.len(),
            mesh_maps: None,
            height_normal_strength: self.height_normal_strength,
        });
    }

    /// Lets undoing the open edit bring back the baked maps as they are now. An edit calls it before it
    /// gives the mesh another UV layout.
    pub(crate) fn keep_mesh_maps_for_undo(&mut self) {
        if let Some(edit) = &mut self.open_edit {
            edit.mesh_maps.get_or_insert_with(|| self.mesh_maps.clone());
        }
    }

    /// Ends an edit and says whether it left a step: it does when it changed the material, and with
    /// `always` also when it changed only something such as a name. Otherwise what could be
    /// repeated before it still can be.
    pub fn end_edit(&mut self, always: bool) -> bool {
        if self.stroke_undo.is_some() {
            self.end_paint_stroke();
        }
        let Some(edit) = self.open_edit.take() else { return false };
        settle_all(&mut self.layers);
        self.undo_stack.truncate(edit.position.saturating_sub(self.forgotten_edits) as usize);
        let dims = (self.width, self.height, self.udim_cols, self.udim_rows);
        let changed = always
            || dims != edit.dims
            || edit.height_normal_strength != self.height_normal_strength
            || edit.mesh_maps.as_ref().is_some_and(|maps| !maps.is_empty())
            || layer_diff::changed_tiles(&self.layers, &edit.layers, self.dirty_tiles.tile_count()).is_none_or(|slots| !slots.is_empty());
        if changed {
            let change = UndoChange::Structure {
                layers: edit.layers,
                next_id: edit.next_id,
                dims: edit.dims,
                mesh_maps: edit.mesh_maps,
                height_normal_strength: edit.height_normal_strength,
            };
            let strokes = StrokeRecords::Kept(self.recorded_strokes.len().saturating_sub(edit.strokes));
            self.undo_stack.push(MaterialUndoPatch { layer_id: 0, change, strokes, steps: None });
            self.redo_stack.clear();
            self.trim_history();
        } else if let Some((at, steps)) = self.cleared_redo.take() {
            if at == edit.position {
                self.redo_stack = steps;
            }
        }
        self.cleared_redo = None;
        changed
    }

    /// Goes back or forward to a position in the history. If the history no longer reaches it, the
    /// layers stay as they are.
    pub fn seek_history(&mut self, position: u64) -> bool {
        if !(self.forgotten_edits..=self.history_position() + self.redo_stack.len() as u64).contains(&position) {
            return false;
        }
        while self.history_position() > position && self.undo() {}
        while self.history_position() < position && self.redo() {}
        self.history_position() == position
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_stay_as_they_are_when_the_history_no_longer_reaches_a_position() {
        let mut stack = MaterialLayerStack::new(64, 64);
        let start = stack.history_position();
        for name in ["One", "Two", "Three"] {
            stack.begin_edit();
            stack.add_paint_layer(name);
            assert!(stack.end_edit(true));
        }
        stack.forget_oldest_edits(1);
        let layers = stack.layers.len();
        assert!(!stack.seek_history(start));
        assert_eq!((stack.history_position(), stack.layers.len()), (start + 3, layers));
        assert!(stack.seek_history(start + 1));
        assert_eq!(stack.layers.len(), layers - 2);
    }

    fn painted() -> (MaterialLayerStack, u32) {
        let mut stack = MaterialLayerStack::new(128, 128);
        let id = stack.add_paint_layer("Paint");
        stack.begin_paint_stroke(id);
        stack.paint_2d_dab(id, 0.5, 0.5, MultiChannelBrush { base_color: [1.0, 0.0, 0.0, 1.0], ..Default::default() }, 0.3, false);
        assert!(stack.end_paint_stroke());
        stack.evaluate_full();
        (stack, id)
    }

    fn shown(stack: &mut MaterialLayerStack) -> Vec<[u32; 4]> {
        stack.evaluate_dirty();
        stack.composite.base_color.data.iter().map(|texel| texel.map(f32::to_bits)).collect()
    }

    #[test]
    fn a_setting_is_one_step_that_undo_and_redo_repeat_exactly() {
        let (mut stack, id) = painted();
        let (position, before) = (stack.history_position(), shown(&mut stack));
        stack.begin_edit();
        for opacity in [0.75, 0.5, 0.25] {
            stack.push_structural_undo_snapshot();
            find_layer_mut(&mut stack.layers, id).unwrap().opacity = opacity;
        }
        stack.mark_full_dirty();
        assert!(stack.end_edit(false));
        let after = shown(&mut stack);
        assert_ne!(before, after);
        assert!(stack.seek_history(position));
        assert_eq!(shown(&mut stack), before);
        assert!(stack.seek_history(position + 1));
        assert_eq!(shown(&mut stack), after);
    }

    #[test]
    fn the_strength_of_bumps_is_a_step_that_changes_only_the_normals() {
        let mut stack = MaterialLayerStack::new(64, 64);
        let id = stack.add_paint_layer("Paint");
        stack.paint_2d_dab(id, 0.5, 0.5, MultiChannelBrush { height: 1.0, ..Default::default() }, 0.3, false);
        let relief = |stack: &mut MaterialLayerStack| {
            stack.evaluate_dirty();
            (stack.composite.normal.data.clone(), stack.composite.height.data.clone())
        };
        let (usual, height) = relief(&mut stack);
        let position = stack.history_position();
        stack.begin_edit();
        assert!(stack.set_height_normal_strength(0.0) && !stack.set_height_normal_strength(f32::NAN));
        assert!(stack.end_edit(false));
        let (smooth, same_height) = relief(&mut stack);
        assert!(usual != smooth && height == same_height);
        assert!(smooth.iter().all(|n| (n[2] - 1.0).abs() < 1e-3));
        assert!(stack.seek_history(position));
        assert!(relief(&mut stack).0 == usual);
        assert!(stack.seek_history(position + 1));
        assert!(relief(&mut stack).0 == smooth);
        assert_eq!(MaterialLayerStack::from_archive(&stack.to_archive()).unwrap().height_normal_strength, 0.0);
    }

    #[test]
    fn an_edit_that_changes_nothing_leaves_no_step_and_keeps_what_can_be_repeated() {
        let (mut stack, _) = painted();
        let after = shown(&mut stack);
        assert!(stack.undo());
        let position = stack.history_position();
        stack.begin_edit();
        stack.push_structural_undo_snapshot();
        assert!(!stack.end_edit(false));
        assert_eq!(stack.history_position(), position);
        assert!(stack.redo());
        assert_eq!(shown(&mut stack), after);
    }
}
