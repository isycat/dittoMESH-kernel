//! One step of history for one edit, whatever the edit does inside.
//!
//! An operation of the kernel may save the mesh for undo once, several times or not at all, and may
//! do so even when it then changes nothing. An application that calls it between
//! [`Mesh::begin_edit`] and [`Mesh::end_edit`] gets exactly one step when the mesh changed, and
//! none otherwise. The step brings back everything the mesh holds, its layers, keys and modifiers
//! included. Steps are named by their position in the history, which stays right when old steps are
//! given up for memory.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore};
use crate::geometry::GeometryStore;
use crate::hidden_backs::HiddenBacks;
use crate::mesh_delta::{looks_the_same, same_attributes};
use crate::modifiers::ModifierStack;
use crate::multires::MultiresStack;
use crate::scene::{Mesh, MeshMode};
use crate::sculpt_layers::SculptLayerStack;
use crate::shapekeys::ShapeKeyStack;
use crate::skin::SkinData;
use crate::topology::HalfEdgeMesh;
use crate::undo::UndoEntry;

/// What a mesh holds beside its geometry, topology and attributes.
#[derive(Debug, Clone)]
pub struct MeshExtras {
    transform: [f32; 16],
    placement: Option<[f32; 16]>,
    material_names: Vec<String>,
    hidden_backs: HiddenBacks,
    multires: MultiresStack,
    sculpt_layers: SculptLayerStack,
    shape_keys: ShapeKeyStack,
    modifiers: ModifierStack,
    skin: SkinData,
}

impl MeshExtras {
    pub(crate) fn of(mesh: &Mesh) -> Self {
        Self {
            transform: mesh.transform,
            placement: mesh.placement,
            material_names: mesh.material_names.clone(),
            hidden_backs: mesh.hidden_backs.clone(),
            multires: mesh.multires.clone(),
            sculpt_layers: mesh.sculpt_layers.clone(),
            shape_keys: mesh.shape_keys.clone(),
            modifiers: mesh.modifiers.clone_without_cache(),
            skin: mesh.skin.clone(),
        }
    }

    fn swap(&mut self, mesh: &mut Mesh) {
        std::mem::swap(&mut self.transform, &mut mesh.transform);
        std::mem::swap(&mut self.placement, &mut mesh.placement);
        std::mem::swap(&mut self.material_names, &mut mesh.material_names);
        std::mem::swap(&mut self.hidden_backs, &mut mesh.hidden_backs);
        std::mem::swap(&mut self.multires, &mut mesh.multires);
        std::mem::swap(&mut self.sculpt_layers, &mut mesh.sculpt_layers);
        std::mem::swap(&mut self.shape_keys, &mut mesh.shape_keys);
        std::mem::swap(&mut self.skin, &mut mesh.skin);
        // The revision tells render caches of a change, so it must never go back.
        let revision = self.modifiers.revision.max(mesh.modifiers.revision);
        std::mem::swap(&mut self.modifiers, &mut mesh.modifiers);
        mesh.modifiers.revision = revision;
        mesh.modifiers.invalidate_from(0);
    }

    fn matches(&self, mesh: &Mesh) -> bool {
        self.transform == mesh.transform
            && self.placement == mesh.placement
            && self.material_names == mesh.material_names
            && self.hidden_backs == mesh.hidden_backs
            && self.multires.same_as(&mesh.multires)
            && self.sculpt_layers == mesh.sculpt_layers
            && self.shape_keys == mesh.shape_keys
            && self.modifiers.revision == mesh.modifiers.revision
            && self.skin == mesh.skin
    }

    /// The bytes that the arrays of the layers, keys and levels take, near enough for a budget.
    pub fn approx_bytes(&self) -> usize {
        let (layers, keys) = (&self.sculpt_layers, &self.shape_keys);
        let floats = layers.base_px.len() * 3
            + layers.layers.iter().map(|layer| layer.dx.len() * 3).sum::<usize>()
            + keys.basis_px.len() * 3
            + keys.keys.iter().map(|key| key.dx.len() * 3).sum::<usize>()
            + keys.shown.as_ref().map_or(0, |shown| shown[0].len() * 3)
            + self.skin.rest_px.len() * 9;
        floats * 4 + self.multires.approx_bytes()
    }
}

/// The mesh as an open edit found it.
#[derive(Debug)]
pub struct OpenEdit {
    geom: GeometryStore,
    topo: Option<HalfEdgeMesh>,
    attrs: AttributeStore,
    extras: Box<MeshExtras>,
    position: u64,
    mode: MeshMode,
    generations: [u64; 3],
}

impl OpenEdit {
    pub(crate) fn geometry(&self) -> &GeometryStore {
        &self.geom
    }

    pub(crate) fn topology(&self) -> Option<&HalfEdgeMesh> {
        self.topo.as_ref()
    }

    pub(crate) fn attributes(&self) -> &AttributeStore {
        &self.attrs
    }

    /// An edit of `mesh` that found this.
    pub(crate) fn found(mesh: &Mesh, geom: GeometryStore, attrs: AttributeStore) -> Self {
        Self {
            geom,
            topo: None,
            attrs,
            extras: Box::new(MeshExtras::of(mesh)),
            position: mesh.undo.position(),
            mode: mesh.mode,
            generations: mesh.change_counters(),
        }
    }

    pub(crate) fn triangle_uvs(&self) -> Vec<[f32; 2]> {
        crate::scene::triangle_uvs(&self.geom, self.topo.as_ref(), &self.attrs)
    }

    pub(crate) fn has_uvs(&self) -> bool {
        let filled = |uv: Option<&[[f32; 2]]>| uv.is_some_and(|uv| !uv.is_empty());
        filled(self.attrs.uv0_corner()) || filled(self.attrs.uv0_vertex())
    }
}

impl Mesh {
    fn change_counters(&self) -> [u64; 3] {
        [self.dirty.geometry_generation, self.dirty.topology_generation, self.dirty.attribute_generation]
    }

    /// Starts an edit: what follows, up to [`Self::end_edit`], is one step of the history.
    pub fn begin_edit(&mut self) {
        self.end_clip();
        self.end_open_stroke();
        self.undo.forget_cleared();
        self.open_edit = Some(Box::new(OpenEdit {
            geom: self.geom.clone_for_undo(),
            topo: self.topo.as_ref().map(HalfEdgeMesh::clone_for_undo),
            attrs: self.attrs.clone_for_undo(),
            extras: Box::new(MeshExtras::of(self)),
            position: self.undo.position(),
            mode: self.mode,
            generations: self.change_counters(),
        }));
    }

    /// Ends an edit and says whether it left a step. One that changed nothing but the selection
    /// leaves none, and what could be redone before it still can be. A mesh being sculpted stays in
    /// sculpt mode, with its smooth shading, even if the edit needed another mode.
    pub fn end_edit(&mut self) -> bool {
        self.end_open_stroke();
        self.pending_dyntopo_undo = false;
        let Some(edit) = self.open_edit.take() else { return false };
        if edit.mode == MeshMode::Sculpt {
            self.mode = MeshMode::Sculpt;
        }
        let same_extras = edit.extras.matches(self);
        if same_extras && looks_the_same(&self.geom, &self.topo, &self.attrs, &edit.geom, &edit.topo, &edit.attrs) {
            self.undo.give_up_since(edit.position);
            return false;
        }
        // The entry of a stroke knows the places of the vertices it moved. Whatever else the edit
        // changed, such as the colors of a stroke that goes on with another brush, it does not.
        let own_step = self.undo.position() == edit.position + 1
            && self.undo.next_names_vertices(false)
            && self.geom.tri_indices == edit.geom.tri_indices
            && same_attributes(&self.attrs, &edit.attrs);
        if !(own_step && same_extras) {
            let label = self.undo.label_since(edit.position).unwrap_or("Edit");
            self.undo.truncate(edit.position);
            let entry = UndoEntry::FullSnapshot { label, geom: edit.geom, topo: edit.topo, attrs: edit.attrs };
            self.undo.push_with_extras(entry, edit.extras);
        } else if self.sculpt_layers.is_active() {
            self.undo.note_layer(self.sculpt_layers.active_layer);
        }
        true
    }

    /// Whether an edit or a drag of vertices, which records itself, is under way.
    pub(crate) fn is_being_edited(&self) -> bool {
        self.open_edit.is_some() || self.transform_session.active
    }

    /// Whether an open edit has changed nothing yet. Renumbering the vertices for an index then
    /// belongs to the state the edit found, not to the edit.
    pub(crate) fn open_edit_is_untouched(&self) -> bool {
        self.open_edit.as_ref().is_some_and(|edit| edit.generations == self.change_counters())
    }

    /// Takes the state of the mesh at hand as the one the open edit found.
    pub(crate) fn renew_open_edit(&mut self) {
        let began = self.open_edit.as_ref().map(|edit| (edit.position, edit.mode));
        self.begin_edit();
        if let (Some(edit), Some(began)) = (&mut self.open_edit, began) {
            (edit.position, edit.mode) = began;
        }
    }

    /// Goes back or forward to a position in the history. If the history no longer reaches it, the
    /// mesh stays as it is.
    pub fn seek_history(&mut self, position: u64) -> bool {
        if !self.undo.reaches(position) {
            return false;
        }
        while self.undo.position() > position && self.undo() {}
        while self.undo.position() < position && self.redo() {}
        self.undo.position() == position
    }

    /// Takes back everything since a position as if it had never been done: it can't be redone, and
    /// what could be redone at that position can be again.
    pub fn cancel_history(&mut self, position: u64) {
        self.end_open_stroke();
        if self.undo.position() <= position {
            return;
        }
        while self.undo.position() > position && self.step_history(false) {}
        self.undo.give_up_undone();
    }

    /// Swaps what a step holds beside the geometry with what the mesh holds, after the step itself.
    /// A step without it is a stroke, and a stroke on a sculpt layer is a change of that layer.
    pub(crate) fn finish_history_step(&mut self, redone: bool) {
        if self.undo.last_step_smoothed(redone) {
            self.set_shades_smooth(redone);
        }
        if let Some(mut extras) = self.undo.take_extras_of_last_step(redone) {
            extras.swap(self);
            self.undo.put_extras_of_last_step(redone, extras);
            return;
        }
        if self.sculpt_layers.is_active() {
            let layer = self.undo.layer_of_last_step(redone);
            let active = self.sculpt_layers.active_layer;
            self.sculpt_layers.active_layer = layer.or(active);
            self.sculpt_layers.record_current_to_active(&self.geom);
            self.sculpt_layers.active_layer = active;
        }
        if self.multires.is_active() {
            self.multires.sync_from_active_geom(&self.geom);
        }
    }

    /// Whether the mesh says itself how sharp an edge must be to show as a crease, which the first
    /// stroke on it sets to never.
    pub(crate) fn shades_smooth(&self) -> bool {
        self.attrs.get_f32(AttrDomain::Mesh, "auto_smooth_cos").is_some()
    }

    fn set_shades_smooth(&mut self, smooth: bool) {
        if smooth {
            self.attrs.set_column(AttrDomain::Mesh, "auto_smooth_cos", AttrColumn::F32(vec![-1.1]));
        } else {
            self.attrs.remove(AttrDomain::Mesh, "auto_smooth_cos");
        }
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
    }

    fn end_open_stroke(&mut self) {
        if self.stroke.active {
            self.end_sculpt_stroke();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::sculpt::{BrushKind, BrushParams};

    fn shape(mesh: &Mesh) -> Vec<[u32; 3]> {
        let mut places: Vec<_> = (0..mesh.geom.vertex_count()).map(|v| [mesh.geom.px[v].to_bits(), mesh.geom.py[v].to_bits(), mesh.geom.pz[v].to_bits()]).collect();
        places.sort_unstable();
        places
    }

    fn dab(mesh: &mut Mesh) {
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.5, ..BrushParams::default() };
        assert!(mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], params).modified_vertices > 0);
        mesh.end_sculpt_stroke();
    }

    #[test]
    fn an_edit_is_one_step_whatever_it_saves_itself() {
        for saves in 0..3 {
            let mut mesh = primitives::make_icosphere(1.0, 3);
            let (position, before) = (mesh.undo.position(), shape(&mesh));
            mesh.begin_edit();
            for _ in 0..saves {
                mesh.push_undo_snapshot("Saved by the operation");
            }
            mesh.geom.px[0] += 1.0;
            assert!(mesh.end_edit());
            let after = shape(&mesh);
            assert_eq!(mesh.undo.position(), position + 1);
            assert!(mesh.undo());
            assert_eq!(shape(&mesh), before);
            assert!(mesh.redo());
            assert_eq!(shape(&mesh), after);
        }
    }

    #[test]
    fn what_steps_hold_counts_the_topology_and_the_scene_keeps_to_its_limit() {
        let mut scene = crate::scene::Scene::new();
        let ids: Vec<u64> = (0..2).map(|_| scene.add_mesh(primitives::make_icosphere(1.0, 4))).collect();
        for &id in &ids {
            let mesh = scene.get_mut(id).unwrap();
            mesh.ensure_topology();
            for _ in 0..10 {
                mesh.begin_edit();
                mesh.geom.px[0] += 1.0;
                assert!(mesh.end_edit());
            }
        }
        let mesh = scene.get(ids[0]).unwrap();
        let step = mesh.undo.held_bytes() / 10;
        let corners = mesh.geom.tri_indices.len();
        assert!(step > mesh.geom.clone_for_undo().held_bytes() + corners * 7 * 4);
        scene.limit_history(step * 13);
        let left = ids.iter().map(|id| scene.get(*id).unwrap().undo.held_bytes()).sum::<usize>();
        assert!(left <= step * 13 && left >= step * 11, "{left} of {step} each");
        let mesh = scene.get_mut(ids[1]).unwrap();
        assert!(mesh.undo());
        let topo = mesh.topo.as_ref().unwrap();
        assert!((0..topo.total_edge_slots()).all(|e| topo.find_edge(topo.edge_v0[e], topo.edge_v1[e]) == Some(e as u32)));
    }

    #[test]
    fn an_edit_that_changes_nothing_leaves_no_step_and_keeps_what_can_be_redone() {
        let mut mesh = primitives::make_icosphere(1.0, 3);
        mesh.begin_edit();
        mesh.geom.px[0] += 1.0;
        assert!(mesh.end_edit());
        let edited = shape(&mesh);
        assert!(mesh.undo());
        let position = mesh.undo.position();
        mesh.begin_edit();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.push_undo_snapshot("Nothing");
        mesh.attrs.vert_select.set(0, true);
        assert!(!mesh.end_edit());
        assert_eq!(mesh.undo.position(), position);
        assert!(mesh.redo());
        assert_eq!(shape(&mesh), edited);
    }

    fn shading(mesh: &mut Mesh) -> Vec<[u32; 4]> {
        let mut cache = std::mem::take(&mut mesh.surface_cache);
        cache.sync_with_modifiers(mesh);
        mesh.clear_gpu_dirty_ranges();
        let corners = cache.tri_indices.iter().map(|&v| &cache.vertices[v as usize]);
        let seen = corners.map(|v| [v.px.to_bits(), v.py.to_bits(), v.pz.to_bits(), v.oct_normal]).collect();
        mesh.surface_cache = cache;
        seen
    }

    #[test]
    fn a_mesh_looks_the_same_after_an_edit_as_when_the_history_gives_it_back() {
        for moved_every in [1, 7, 40] {
            let mut mesh = primitives::make_quad_sphere(1.0, 6);
            shading(&mut mesh);
            let mut states = Vec::new();
            for step in 0..3 {
                mesh.begin_edit();
                for _ in 0..4 {
                    let moved: Vec<u32> = (step..mesh.geom.vertex_count() as u32).step_by(moved_every).collect();
                    for &v in &moved {
                        mesh.geom.py[v as usize] *= 1.3;
                    }
                    mesh.geom.update_touched_vertices_local(&moved, &mut mesh.dirty);
                    shading(&mut mesh);
                }
                assert!(mesh.end_edit());
                states.push(shading(&mut mesh));
                mesh.surface_cache.invalidate();
                assert!(states.last() == Some(&shading(&mut mesh)), "a rebuild changes nothing");
            }
            assert!(mesh.undo());
            assert!(shading(&mut mesh) == states[1]);
            assert!(mesh.undo());
            assert!(shading(&mut mesh) == states[0]);
            assert!(mesh.redo());
            assert!(shading(&mut mesh) == states[1]);
        }
    }

    #[test]
    fn undoing_the_first_stroke_gives_the_creases_back() {
        let mut mesh = primitives::make_cube(1.0);
        mesh.subdivide_catmull_clark(3);
        let creased = shading(&mut mesh);
        for _ in 0..2 {
            dab(&mut mesh);
        }
        mesh.set_mode(MeshMode::Object);
        let smooth = shading(&mut mesh);
        assert!(mesh.undo() && mesh.shades_smooth());
        assert!(mesh.undo());
        assert!(shading(&mut mesh).len() == creased.len() && !mesh.shades_smooth());
        assert!(mesh.redo() && mesh.redo());
        assert!(shading(&mut mesh) == smooth);
    }

    #[test]
    fn a_sculpted_mesh_stays_in_sculpt_mode_after_an_edit() {
        let mut mesh = primitives::make_quad_sphere(1.0, 3);
        mesh.topo = None;
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_edit();
        mesh.set_mode(MeshMode::Edit);
        mesh.geom.px[0] += 1.0;
        assert!(mesh.end_edit());
        assert_eq!(mesh.mode, MeshMode::Sculpt);
    }

    #[test]
    fn faces_and_edges_are_counted_alike_with_and_without_a_topology() {
        let mut mesh = primitives::make_quad_sphere(1.0, 4);
        mesh.topo = None;
        let count = |mesh: &Mesh| {
            let mut overlay = crate::viewport::EditOverlayCache::default();
            overlay.sync(mesh);
            let mut edges: Vec<_> = overlay
                .edge_pairs
                .chunks(2)
                .zip(&overlay.edge_flags)
                .map(|(e, &flags)| (e[0].min(e[1]), e[0].max(e[1]), flags))
                .collect();
            edges.sort_unstable();
            (edges, mesh.list_face_groups())
        };
        let without = count(&mesh);
        assert!(without.0.len() < mesh.geom.tri_count() * 3 / 2, "the cuts inside faces are left out");
        mesh.ensure_topology();
        assert!(without == count(&mesh));
    }

    #[test]
    fn faces_keep_what_they_carry_when_a_sculpted_mesh_gets_a_topology() {
        use crate::attr::semantic;
        let mut mesh = primitives::make_quad_sphere(1.0, 4);
        let faces = mesh.ensure_topology().total_face_slots();
        mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..faces as i32).map(|f| f % 5).collect()));
        let stroke = |mesh: &mut Mesh| {
            mesh.set_mode(MeshMode::Sculpt);
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
            let params = BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.5, ..BrushParams::default() };
            for step in 0..6 {
                let at = [step as f32 * 0.05, 1.0, 0.0];
                mesh.dyntopo_refine_in_sphere(at, 0.6, 0.05);
                mesh.sculpt_dab(at, [0.0, 1.0, 0.0], params);
            }
            mesh.end_sculpt_stroke();
        };
        stroke(&mut mesh);
        let groups = |mesh: &Mesh| (0..mesh.geom.tri_count()).map(|t| mesh.face_group_at_tri(t)).collect::<Vec<_>>();
        let (once, groups_once, counted_once) = (shape(&mesh), groups(&mesh), mesh.list_face_groups());
        stroke(&mut mesh);
        assert!(mesh.topo.is_none(), "dynamic topology gives the topology up");
        let (before, counted) = (groups(&mesh), mesh.list_face_groups());
        mesh.set_mode(MeshMode::Sculpt);
        dab(&mut mesh);
        let twice = shape(&mesh);
        mesh.ensure_topology();
        assert_eq!(groups(&mesh), before);
        assert_eq!(mesh.list_face_groups(), counted);
        let topo = mesh.topo.as_ref().unwrap();
        let mut rim = Vec::new();
        for (tri, corners) in mesh.geom.tri_indices.chunks(3).enumerate() {
            topo.face_vertices(mesh.geom.tri_to_face[tri], &mut rim);
            assert!(corners.iter().all(|v| rim.contains(v)), "triangle {tri} is part of its face");
        }
        assert!(mesh.undo() && mesh.undo());
        assert_eq!(shape(&mesh), once);
        assert_eq!(groups(&mesh).len(), groups_once.len());
        assert_eq!(mesh.list_face_groups(), counted_once);
        assert!(mesh.redo() && mesh.redo());
        assert_eq!(shape(&mesh), twice);
        assert_eq!(groups(&mesh), before);
    }

    #[test]
    fn a_gesture_that_is_cancelled_keeps_what_could_be_redone() {
        for (opens_edit, moves) in [(false, false), (true, false), (true, true)] {
            let mut mesh = primitives::make_icosphere(1.0, 3);
            mesh.begin_edit();
            mesh.geom.px[0] += 1.0;
            assert!(mesh.end_edit());
            let edited = shape(&mesh);
            assert!(mesh.undo());
            let (position, before) = (mesh.undo.position(), shape(&mesh));
            if opens_edit {
                mesh.begin_edit();
                if moves {
                    mesh.push_undo_snapshot("By the operation");
                    mesh.geom.px[1] += 1.0;
                }
                assert_eq!(mesh.end_edit(), moves);
            }
            mesh.cancel_history(position);
            assert_eq!(shape(&mesh), before);
            assert!(mesh.redo(), "{opens_edit} {moves}");
            assert_eq!(shape(&mesh), edited);
        }
    }

    /// Whether a ray at the middle of every triangle from outside finds it.
    fn every_triangle_is_hit(mesh: &mut Mesh) -> bool {
        let middles: Vec<[f32; 3]> = mesh
            .geom
            .tri_indices
            .chunks(3)
            .map(|t| {
                let sum = |a: &[f32]| t.iter().map(|&v| a[v as usize]).sum::<f32>() / 3.0;
                [sum(&mesh.geom.px), sum(&mesh.geom.py), sum(&mesh.geom.pz)]
            })
            .collect();
        middles.iter().all(|m| {
            let length = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
            let away = m.map(|c| c / length);
            let from = std::array::from_fn(|k| m[k] + away[k]);
            mesh.raycast(from, away.map(|c| -c), 10.0).is_some_and(|hit| (hit.t - 1.0).abs() < 1e-3)
        })
    }

    #[test]
    fn rays_find_every_triangle_after_a_stroke_is_undone() {
        let mut mesh = primitives::make_icosphere(1.0, 5);
        dab(&mut mesh);
        assert!(every_triangle_is_hit(&mut mesh));
        assert!(mesh.undo());
        assert!(every_triangle_is_hit(&mut mesh));
        assert!(mesh.redo());
        assert!(every_triangle_is_hit(&mut mesh));
    }

    #[test]
    fn a_stroke_that_first_moves_and_then_refines_gets_its_normals_back() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.9, ..BrushParams::default() };
        for _ in 0..4 {
            mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], params);
        }
        mesh.dyntopo_refine_in_sphere([0.0, 1.0, 0.0], 0.6, 0.02);
        mesh.end_sculpt_stroke();
        assert!(mesh.undo());
        for v in 0..mesh.geom.vertex_count() {
            // On a sphere of radius 1 a normal is almost the place itself.
            let along = mesh.geom.px[v] * mesh.geom.nx[v] + mesh.geom.py[v] * mesh.geom.ny[v] + mesh.geom.pz[v] * mesh.geom.nz[v];
            assert!(along > 0.998, "{v}: {along}");
        }
    }

    #[test]
    fn a_stroke_that_changes_its_brush_is_undone_whole() {
        for kinds in [[BrushKind::Mask, BrushKind::Smooth], [BrushKind::Smooth, BrushKind::Mask]] {
            let mut mesh = primitives::make_icosphere(1.0, 4);
            mesh.set_mode(MeshMode::Sculpt);
            let state = |mesh: &Mesh| (shape(mesh), mesh.attrs.active_sculpt_mask().map(|m| m.iter().sum::<f32>()).unwrap_or(0.0));
            let (position, before) = (mesh.undo.position(), state(&mesh));
            mesh.begin_sculpt_stroke(kinds[0], [0.0, 1.0, 0.0]);
            for kind in kinds {
                let params = BrushParams { kind, radius: 0.6, strength: 0.9, ..BrushParams::default() };
                mesh.sculpt_dab([0.1, 1.0, 0.0], [0.0, 1.0, 0.0], params);
            }
            mesh.end_sculpt_stroke();
            let (end, after) = (mesh.undo.position(), state(&mesh));
            assert!(after.0 != before.0 && after.1 > 0.0);
            assert!(mesh.seek_history(position) && state(&mesh) == before);
            assert!(mesh.seek_history(end) && state(&mesh) == after);
        }
    }

    #[test]
    fn aligning_edges_beside_the_dab_is_undone_with_the_stroke() {
        let mut mesh = primitives::make_icosphere(1.0, 5);
        mesh.set_mode(MeshMode::Sculpt);
        let before = shape(&mesh);
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.1, strength: 0.5, ..BrushParams::default() };
        mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], params);
        assert!(mesh.sculpt_topology_rake([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 0.8, 0.8) > 0);
        mesh.sculpt_dab([0.4, 0.9, 0.0], [0.0, 1.0, 0.0], params);
        mesh.end_sculpt_stroke();
        let after = shape(&mesh);
        assert!(mesh.undo());
        assert!(shape(&mesh) == before);
        assert!(mesh.redo());
        assert!(shape(&mesh) == after);
    }

    #[test]
    fn face_sets_made_between_two_strokes_stay_when_the_second_is_undone() {
        use crate::attr::semantic;
        let mut mesh = primitives::make_icosphere(1.0, 4);
        let stroke = |mesh: &mut Mesh, x: f32| {
            mesh.set_mode(MeshMode::Sculpt);
            mesh.begin_sculpt_stroke(BrushKind::Draw, [x, 1.0, 0.0]);
            mesh.dyntopo_refine_in_sphere([x, 1.0, 0.0], 0.4, 0.03);
            let params = BrushParams { kind: BrushKind::Draw, radius: 0.4, strength: 0.5, ..BrushParams::default() };
            mesh.sculpt_dab([x, 1.0, 0.0], [0.0, 1.0, 0.0], params);
            mesh.end_sculpt_stroke();
        };
        stroke(&mut mesh, 0.0);
        mesh.begin_edit();
        assert!(mesh.face_set_init_from_loose_parts() > 0);
        assert!(mesh.end_edit());
        stroke(&mut mesh, 0.5);
        assert!(mesh.undo());
        assert!(mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET).is_some());
    }

    #[test]
    fn colors_painted_after_smoothing_in_one_stroke_are_undone_with_it() {
        use crate::attr::semantic;
        let mut mesh = primitives::make_icosphere(1.0, 4);
        mesh.set_mode(MeshMode::Sculpt);
        let colors = |mesh: &Mesh| {
            mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::COLOR0).map(<[_]>::to_vec)
        };
        let (before, plain) = (shape(&mesh), colors(&mesh));
        mesh.begin_edit();
        mesh.begin_sculpt_stroke(BrushKind::Smooth, [0.0, 1.0, 0.0]);
        for kind in [BrushKind::Smooth, BrushKind::VertexPaint] {
            let params = BrushParams { kind, radius: 0.5, strength: 0.9, ..BrushParams::default() };
            mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], params);
        }
        mesh.end_sculpt_stroke();
        assert!(mesh.end_edit());
        let (after, painted) = (shape(&mesh), colors(&mesh));
        assert!(after != before && painted != plain);
        assert!(mesh.undo());
        assert!(shape(&mesh) == before && colors(&mesh) == plain);
        assert!(mesh.redo());
        assert!(shape(&mesh) == after && colors(&mesh) == painted);
    }

    #[test]
    fn a_soft_drag_is_one_step_and_can_be_cancelled() {
        for cancel in [false, true] {
            let mut mesh = primitives::make_icosphere(1.0, 4);
            mesh.ensure_topology();
            mesh.attrs.vert_select.set(0, true);
            let (position, before) = (mesh.undo.position(), shape(&mesh));
            let mut session = std::mem::take(&mut mesh.transform_session);
            session.begin(&mesh);
            mesh.transform_session = session;
            for _ in 0..20 {
                assert!(mesh.proportional_translate([0.02, 0.01, 0.0], 0.7, crate::sculpt::FalloffCurve::Smooth, false) > 1);
            }
            assert_eq!(mesh.undo.position(), position, "steps of a drag are not steps of the history");
            let after = shape(&mesh);
            let mut session = std::mem::take(&mut mesh.transform_session);
            assert!(if cancel { session.cancel(&mut mesh) } else { session.end(&mut mesh) });
            mesh.transform_session = session;
            if !cancel {
                assert_eq!(mesh.undo.position(), position + 1);
                assert!(mesh.undo());
                assert_eq!(shape(&mesh), before);
                assert!(mesh.redo());
                assert_eq!(shape(&mesh), after);
                assert!(mesh.undo());
            }
            assert_eq!(shape(&mesh), before);
        }
    }

    #[test]
    fn a_cancelled_stroke_leaves_the_history_as_it_was() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        dab(&mut mesh);
        dab(&mut mesh);
        let twice = shape(&mesh);
        assert!(mesh.undo());
        let (once, position) = (shape(&mesh), mesh.undo.position());
        dab(&mut mesh);
        mesh.cancel_history(position);
        assert_eq!(shape(&mesh), once);
        assert!(mesh.redo());
        assert_eq!(shape(&mesh), twice);
        assert!(!mesh.redo());
    }

    #[test]
    fn undoing_a_stroke_takes_it_out_of_its_own_sculpt_layer() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_edit();
        mesh.sculpt_layer_add("First");
        assert!(mesh.end_edit());
        dab(&mut mesh);
        mesh.sculpt_layer_record_active();
        mesh.begin_edit();
        mesh.sculpt_layer_add("Second");
        assert!(mesh.end_edit());
        mesh.sculpt_layers.active_layer = Some(0);
        dab(&mut mesh);
        mesh.sculpt_layer_record_active();
        mesh.sculpt_layers.active_layer = Some(1);
        assert!(mesh.undo());
        let moved = |layer: usize| mesh.sculpt_layers.layers[layer].dy.iter().any(|d| d.abs() > 1e-5);
        assert!(moved(0) && !moved(1), "the first stroke stays in the first layer, and the second layer is empty");
        assert!(mesh.undo());
        assert_eq!(mesh.sculpt_layers.layers.len(), 1);
    }

    #[test]
    fn a_position_names_the_same_step_after_old_ones_were_given_up() {
        let mut mesh = primitives::make_icosphere(1.0, 2);
        mesh.undo.max_steps = 3;
        let mut states = vec![shape(&mesh)];
        let first = mesh.undo.position();
        for _ in 0..5 {
            mesh.begin_edit();
            mesh.geom.px[0] += 1.0;
            assert!(mesh.end_edit());
            states.push(shape(&mesh));
        }
        assert!(!mesh.seek_history(first), "that step was given up");
        assert_eq!(shape(&mesh), states[5]);
        assert!(mesh.seek_history(first + 2));
        assert_eq!(shape(&mesh), states[2]);
        assert!(mesh.seek_history(first + 4));
        assert_eq!(shape(&mesh), states[4]);
    }

    #[test]
    fn a_stroke_redone_without_an_index_is_shaded_as_it_was() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        dab(&mut mesh);
        let normals = |mesh: &Mesh| (mesh.geom.nx.clone(), mesh.geom.ny.clone(), mesh.geom.nz.clone());
        let stroked = normals(&mesh);
        assert!(mesh.undo());
        mesh.pbvh.valid = false;
        assert!(mesh.redo());
        let redone = normals(&mesh);
        for (was, is) in [(stroked.0, redone.0), (stroked.1, redone.1), (stroked.2, redone.2)] {
            assert!(was.iter().zip(&is).all(|(was, is)| (was - is).abs() < 1e-3));
        }
    }
}
