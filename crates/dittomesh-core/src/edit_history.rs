//! One step of history for one edit, whatever the edit does inside.
//!
//! An operation of the kernel may save the mesh for undo once, several times or not at all, and may
//! do so even when it then changes nothing. An application that calls it between
//! [`Mesh::begin_edit`] and [`Mesh::end_edit`] gets exactly one step when the mesh changed, and
//! none otherwise. The step brings back everything the mesh holds, its layers, keys and modifiers
//! included. Steps are named by their position in the history, which stays right when old steps are
//! given up for memory.

use crate::attr::AttributeStore;
use crate::geometry::GeometryStore;
use crate::mesh_delta::looks_the_same;
use crate::modifiers::ModifierStack;
use crate::multires::MultiresStack;
use crate::scene::Mesh;
use crate::sculpt_layers::SculptLayerStack;
use crate::shapekeys::ShapeKeyStack;
use crate::skin::SkinData;
use crate::topology::HalfEdgeMesh;
use crate::undo::UndoEntry;

/// What a mesh holds beside its geometry, topology and attributes.
#[derive(Debug, Clone)]
pub struct MeshExtras {
    transform: [f32; 16],
    material_names: Vec<String>,
    multires: MultiresStack,
    sculpt_layers: SculptLayerStack,
    shape_keys: ShapeKeyStack,
    modifiers: ModifierStack,
    skin: SkinData,
}

impl MeshExtras {
    fn of(mesh: &Mesh) -> Self {
        Self {
            transform: mesh.transform,
            material_names: mesh.material_names.clone(),
            multires: mesh.multires.clone(),
            sculpt_layers: mesh.sculpt_layers.clone(),
            shape_keys: mesh.shape_keys.clone(),
            modifiers: mesh.modifiers.clone_without_cache(),
            skin: mesh.skin.clone(),
        }
    }

    fn swap(&mut self, mesh: &mut Mesh) {
        std::mem::swap(&mut self.transform, &mut mesh.transform);
        std::mem::swap(&mut self.material_names, &mut mesh.material_names);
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
            && self.material_names == mesh.material_names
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
            + self.skin.rest_px.len() * 6;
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
    generations: [u64; 3],
}

impl Mesh {
    fn change_counters(&self) -> [u64; 3] {
        [self.dirty.geometry_generation, self.dirty.topology_generation, self.dirty.attribute_generation]
    }

    /// Starts an edit: what follows, up to [`Self::end_edit`], is one step of the history.
    pub fn begin_edit(&mut self) {
        self.end_open_stroke();
        self.undo.forget_cleared();
        self.open_edit = Some(Box::new(OpenEdit {
            geom: self.geom.clone_for_undo(),
            topo: self.topo.clone(),
            attrs: self.attrs.clone_for_undo(),
            extras: Box::new(MeshExtras::of(self)),
            position: self.undo.position(),
            generations: self.change_counters(),
        }));
    }

    /// Ends an edit and says whether it left a step. One that changed nothing but the selection
    /// leaves none, and what could be redone before it still can be.
    pub fn end_edit(&mut self) -> bool {
        self.end_open_stroke();
        self.pending_dyntopo_undo = false;
        let Some(edit) = self.open_edit.take() else { return false };
        let same_extras = edit.extras.matches(self);
        if same_extras && looks_the_same(&self.geom, &self.topo, &self.attrs, &edit.geom, &edit.topo, &edit.attrs) {
            self.undo.give_up_since(edit.position);
            return false;
        }
        let own_step = self.undo.position() == edit.position + 1 && self.undo.next_names_vertices(false);
        if !(own_step && same_extras) {
            let label = self.undo.label_since(edit.position).unwrap_or("Edit");
            self.undo.truncate(edit.position);
            let entry = UndoEntry::FullSnapshot { label, geom: edit.geom, topo: edit.topo, attrs: edit.attrs };
            self.undo.push_with_extras(entry, edit.extras);
        }
        self.undo.forget_cleared();
        true
    }

    /// Whether an open edit has changed nothing yet. Renumbering the vertices for an index then
    /// belongs to the state the edit found, not to the edit.
    pub(crate) fn open_edit_is_untouched(&self) -> bool {
        self.open_edit.as_ref().is_some_and(|edit| edit.generations == self.change_counters())
    }

    /// Takes the state of the mesh at hand as the one the open edit found.
    pub(crate) fn renew_open_edit(&mut self) {
        let position = self.open_edit.as_ref().map(|edit| edit.position);
        self.begin_edit();
        if let (Some(edit), Some(position)) = (&mut self.open_edit, position) {
            edit.position = position;
        }
    }

    /// Goes back or forward to a position in the history, as far as the history reaches.
    pub fn seek_history(&mut self, position: u64) -> bool {
        while self.undo.position() > position && self.undo() {}
        while self.undo.position() < position && self.redo() {}
        self.undo.position() == position
    }

    /// Takes back everything since a position as if it had never been done: it can't be redone, and
    /// what could be redone at that position can be again.
    pub fn cancel_history(&mut self, position: u64) {
        self.end_open_stroke();
        while self.undo.position() > position && self.step_history(false) {}
        self.undo.give_up_undone();
    }

    /// Swaps what a step holds beside the geometry with what the mesh holds, after the step itself.
    /// A step without it is a stroke, and a stroke on a sculpt layer is a change of that layer.
    pub(crate) fn finish_history_step(&mut self, redone: bool) {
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
    use crate::scene::MeshMode;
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
