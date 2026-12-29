//! Takes what a mesh keeps beside its attributes, with a value for every vertex, through a remesh:
//! shape keys and sculpt layers. The offsets travel as vertex columns, so both the remesh in full and
//! the one after a stroke move them like any other column. Multires levels cannot follow, because
//! they are subdivisions of a mesh that is gone.

use super::rays::par_fill;
use crate::Mesh;
use crate::attr::{AttrColumn, AttrDomain};
use crate::edit_history::MeshExtras;
use crate::multires::MultiresStack;
use crate::sculpt_layers::SculptLayerStack;
use crate::shapekeys::ShapeKeyStack;

/// What the names of the travelling columns begin with.
pub(crate) const COLUMN: &str = "dyna_layer_";

/// What a remesh did to the mesh.
pub(crate) enum Outcome {
    /// It failed, or there was nothing to redo.
    Same,
    New,
}

type Offsets<'a> = [&'a mut Vec<f32>; 3];

/// The arrays of a stack of layers: its base, then the offsets of each layer.
fn arrays_of_layers(stack: &mut SculptLayerStack) -> (Offsets<'_>, Vec<Offsets<'_>>) {
    (
        [&mut stack.base_px, &mut stack.base_py, &mut stack.base_pz],
        stack.layers.iter_mut().map(|l| [&mut l.dx, &mut l.dy, &mut l.dz]).collect(),
    )
}

fn arrays_of_keys(stack: &mut ShapeKeyStack) -> (Offsets<'_>, Vec<Offsets<'_>>) {
    (
        [&mut stack.basis_px, &mut stack.basis_py, &mut stack.basis_pz],
        stack.keys.iter_mut().map(|k| [&mut k.dx, &mut k.dy, &mut k.dz]).collect(),
    )
}

impl Mesh {
    /// Moves what sculpt layers, shape keys and a skin hold for each vertex to the numbers the vertices
    /// have now. `from` gives the number each had before.
    pub(crate) fn renumber_values_of_vertices(&mut self, from: &[u32]) {
        let mut shown = self.shape_keys.shown.take();
        let (base, layers) = arrays_of_layers(&mut self.sculpt_layers);
        let (basis, keys) = arrays_of_keys(&mut self.shape_keys);
        let mut lists: Vec<&mut Vec<f32>> = base.into_iter().chain(basis).chain(layers.into_iter().chain(keys).flatten()).collect();
        lists.extend(shown.iter_mut().flatten());
        let skin = &mut self.skin;
        lists.extend([&mut skin.rest_px, &mut skin.rest_py, &mut skin.rest_pz, &mut skin.rest_nx, &mut skin.rest_ny, &mut skin.rest_nz]);
        if let Some(posed) = &mut skin.posed {
            lists.extend(&mut std::sync::Arc::make_mut(posed).at);
        }
        for list in lists.into_iter().filter(|list| list.len() == from.len()) {
            *list = from.iter().map(|&v| list[v as usize]).collect();
        }
        self.shape_keys.shown = shown;
    }

    /// Runs a remesh and brings shape keys, sculpt layers and multires levels in line with the mesh
    /// it leaves. The undo step of the remesh, if it made one, brings them back too.
    pub(crate) fn with_layers_following<R>(&mut self, run: impl FnOnce(&mut Self) -> (R, Outcome)) -> R {
        if !(self.multires.is_active() || self.sculpt_layers.is_active() || self.shape_keys.is_active()) {
            return run(self).0;
        }
        let before = Box::new(MeshExtras::of(self));
        let position = self.undo.position();
        self.send_off();
        let (result, outcome) = run(self);
        let arrived = self.take_columns();
        if self.undo.position() != position {
            self.undo.drop_columns_of_last_step(COLUMN);
        }
        if let Outcome::New = outcome {
            self.multires = MultiresStack::default();
            self.settle(&arrived);
            if self.undo.position() != position {
                self.undo.put_extras_of_last_step(true, before);
            }
        }
        result
    }

    /// Puts the offsets of both stacks in vertex columns. The first of each stack is that of the mesh
    /// from the base, which also holds what no layer has recorded.
    fn send_off(&mut self) {
        self.shape_keys.take_in_edits(&self.geom);
        let vc = self.geom.vertex_count();
        let geom = &self.geom;
        let mut columns = Vec::new();
        let stacks = [arrays_of_layers(&mut self.sculpt_layers), arrays_of_keys(&mut self.shape_keys)];
        for (s, (base, layers)) in stacks.into_iter().enumerate() {
            // One that does not match the mesh already did nothing before.
            if vc == 0 || base.iter().any(|b| b.len() != vc) {
                continue;
            }
            let at = [&geom.px, &geom.py, &geom.pz];
            columns.push((format!("{COLUMN}{s}"), par_fill(vc, |v| [0, 1, 2].map(|a| at[a][v] - base[a][v]))));
            for (l, layer) in layers.into_iter().enumerate() {
                if layer.iter().all(|d| d.len() == vc) {
                    columns.push((format!("{COLUMN}{s}_{l}"), par_fill(vc, |v| [0, 1, 2].map(|a| layer[a][v]))));
                }
            }
        }
        for (name, values) in columns {
            self.attrs.set_column(AttrDomain::Vertex, &name, AttrColumn::Vec3(values));
        }
    }

    fn take_columns(&mut self) -> Vec<(String, Vec<[f32; 3]>)> {
        let names: Vec<String> = self.attrs.columns.keys().filter(|(_, name)| name.starts_with(COLUMN)).map(|(_, name)| name.clone()).collect();
        names
            .into_iter()
            .filter_map(|name| match self.attrs.remove(AttrDomain::Vertex, &name) {
                Some(AttrColumn::Vec3(values)) => Some((name, values)),
                _ => None,
            })
            .collect()
    }

    /// Gives both stacks the offsets that `arrived` and a base from which they make the new mesh.
    fn settle(&mut self, arrived: &[(String, Vec<[f32; 3]>)]) {
        let vc = self.geom.vertex_count();
        let geom = &self.geom;
        let found = |name: String| arrived.iter().find(|(n, values)| *n == name && values.len() == vc).map(|(_, values)| values);
        let stacks = [arrays_of_layers(&mut self.sculpt_layers), arrays_of_keys(&mut self.shape_keys)];
        for (s, (base, layers)) in stacks.into_iter().enumerate() {
            let Some(offset) = found(format!("{COLUMN}{s}")) else { continue };
            let at = [&geom.px, &geom.py, &geom.pz];
            for (a, base) in base.into_iter().enumerate() {
                *base = par_fill(vc, |v| at[a][v] - offset[v][a]);
            }
            for (l, layer) in layers.into_iter().enumerate() {
                let values = found(format!("{COLUMN}{s}_{l}"));
                for (a, d) in layer.into_iter().enumerate() {
                    *d = values.map_or_else(|| vec![0.0; vc], |values| par_fill(vc, |v| values[v][a]));
                }
            }
        }
        if self.shape_keys.basis_px.len() == vc {
            self.shape_keys.note_shown(&self.geom);
        }
    }
}
