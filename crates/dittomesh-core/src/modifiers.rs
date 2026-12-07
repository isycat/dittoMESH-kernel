//! Non-Destructive Modifier Stack (`ModifierStack`):
//! Evaluates ordered procedural modifiers (Subsurf, Mirror, Solidify, Bevel, Array, Displace, Smooth, Decimate, VoxelRemesh)
//! without mutating the base control cage, matching Blender's non-destructive modeling workflow.

use crate::scene::Mesh;
use crate::sculpt_filters::MeshFilterKind;

#[derive(Debug, Clone)]
pub enum Modifier {
    Subsurf { levels: u32 },
    Mirror { axis: u32, bisect: bool, weld_threshold: f32 },
    Solidify { thickness: f32, offset: f32 },
    Bevel { width: f32, segments: u32, profile: f32 },
    Array { count: u32, offset: [f32; 3] },
    Displace { strength: f32 },
    Smooth { strength: f32, iterations: u32 },
    Decimate { ratio: f32, preserve_boundaries: bool },
    VoxelRemesh { voxel_size: f32, smooth_iterations: u32 },
}

#[derive(Debug, Clone)]
pub struct ModifierEntry {
    pub name: String,
    pub enabled: bool,
    pub modifier: Modifier,
}

#[derive(Debug, Clone, Default)]
pub struct ModifierStack {
    pub entries: Vec<ModifierEntry>,
}

impl ModifierStack {
    pub fn push(&mut self, name: impl Into<String>, modifier: Modifier) -> usize {
        let idx = self.entries.len();
        self.entries.push(ModifierEntry {
            name: name.into(),
            enabled: true,
            modifier,
        });
        idx
    }

    pub fn remove(&mut self, idx: usize) -> Option<ModifierEntry> {
        if idx < self.entries.len() {
            Some(self.entries.remove(idx))
        } else {
            None
        }
    }

    pub fn set_enabled(&mut self, idx: usize, enabled: bool) {
        if let Some(e) = self.entries.get_mut(idx) {
            e.enabled = enabled;
        }
    }

    /// Evaluates the entire enabled modifier stack non-destructively, returning a new evaluated `Mesh`.
    pub fn evaluate(&self, base: &Mesh) -> Mesh {
        let mut out = Mesh::from_parts(
            format!("{}_Eval", base.name),
            base.geom.clone(),
            base.topo.clone(),
        );
        out.attrs = base.attrs.clone();
        self.apply_in_place(&mut out);
        out
    }

    /// Applies every enabled modifier in order directly onto `mesh`.
    pub fn apply_in_place(&self, mesh: &mut Mesh) {
        for entry in &self.entries {
            if !entry.enabled {
                continue;
            }
            match entry.modifier {
                Modifier::Subsurf { levels } => {
                    mesh.subdivide_catmull_clark(levels);
                }
                Modifier::Mirror { axis, bisect, weld_threshold } => {
                    mesh.mirror_mesh(axis, bisect, weld_threshold);
                }
                Modifier::Solidify { thickness, offset } => {
                    mesh.solidify(thickness, offset);
                }
                Modifier::Bevel { width, segments, profile } => {
                    mesh.ensure_topology();
                    mesh.attrs.edge_select.set_all();
                    mesh.bevel_edges_profile(width, segments, profile);
                }
                Modifier::Array { count, offset } => {
                    if count > 1 {
                        let template = Mesh::from_parts("ArrayTile", mesh.geom.clone(), mesh.topo.clone());
                        for c in 1..count {
                            let mut tile = Mesh::from_parts("ArrayTile", template.geom.clone(), template.topo.clone());
                            let shift = [
                                offset[0] * c as f32,
                                offset[1] * c as f32,
                                offset[2] * c as f32,
                            ];
                            for v in 0..tile.geom.vertex_count() {
                                tile.geom.px[v] += shift[0];
                                tile.geom.py[v] += shift[1];
                                tile.geom.pz[v] += shift[2];
                            }
                            mesh.join_mesh(&tile);
                        }
                    }
                }
                Modifier::Displace { strength } => {
                    mesh.apply_mesh_filter(MeshFilterKind::Inflate, strength, 1);
                }
                Modifier::Smooth { strength, iterations } => {
                    mesh.apply_mesh_filter(MeshFilterKind::Smooth, strength, iterations);
                }
                Modifier::Decimate { ratio, preserve_boundaries } => {
                    mesh.decimate_qem(ratio, preserve_boundaries);
                }
                Modifier::VoxelRemesh { voxel_size, smooth_iterations } => {
                    mesh.voxel_remesh(voxel_size, smooth_iterations);
                }
            }
        }
    }
}
