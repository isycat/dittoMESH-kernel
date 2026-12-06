//! Hierarchical Multiresolution Sculpting (`MultiresStack`):
//! Sculpt fine details at high subdivision levels while preserving full editability at coarse levels.

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;

#[derive(Debug, Clone)]
pub struct MultiresLevel {
    pub level: u32,
    /// Smooth subdivided base positions from level `level - 1`.
    pub base_px: Vec<f32>,
    pub base_py: Vec<f32>,
    pub base_pz: Vec<f32>,
    /// Sculpted displacement offsets relative to `base_p` (`final = base + disp`).
    pub disp_x: Vec<f32>,
    pub disp_y: Vec<f32>,
    pub disp_z: Vec<f32>,
    pub topo: HalfEdgeMesh,
    pub tri_indices: Vec<u32>,
    pub tri_to_face: Vec<u32>,
}

/// Multi-level Catmull-Clark displacement hierarchy supporting bidirectional coarse <-> fine sculpting.
#[derive(Debug, Clone, Default)]
pub struct MultiresStack {
    pub levels: Vec<MultiresLevel>,
    pub active_level: u32,
}

impl MultiresStack {
    pub fn is_active(&self) -> bool {
        !self.levels.is_empty()
    }

    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// Initializes level 0 from the current mesh's geometry and topology.
    pub fn init_from_mesh(&mut self, geom: &GeometryStore, topo: &HalfEdgeMesh) {
        let vc = geom.vertex_count();
        self.levels.clear();
        self.levels.push(MultiresLevel {
            level: 0,
            base_px: geom.px.clone(),
            base_py: geom.py.clone(),
            base_pz: geom.pz.clone(),
            disp_x: vec![0.0; vc],
            disp_y: vec![0.0; vc],
            disp_z: vec![0.0; vc],
            topo: topo.clone(),
            tri_indices: geom.tri_indices.clone(),
            tri_to_face: geom.tri_to_face.clone(),
        });
        self.active_level = 0;
    }

    /// Syncs any sculpted vertex edits on `geom` back into the active multires level's displacement vectors.
    pub fn sync_from_active_geom(&mut self, geom: &GeometryStore) {
        let idx = self.active_level as usize;
        if let Some(lvl) = self.levels.get_mut(idx)
            && lvl.base_px.len() == geom.vertex_count()
        {
            for v in 0..geom.vertex_count() {
                lvl.disp_x[v] = geom.px[v] - lvl.base_px[v];
                lvl.disp_y[v] = geom.py[v] - lvl.base_py[v];
                lvl.disp_z[v] = geom.pz[v] - lvl.base_pz[v];
            }
        }
    }

    /// Adds one new Catmull-Clark subdivision level above the current highest level and switches to it.
    pub fn add_subdivision_level(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> u32 {
        if self.levels.is_empty() {
            let t = topo
                .clone()
                .unwrap_or_else(|| HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices));
            self.init_from_mesh(geom, &t);
        } else {
            self.sync_from_active_geom(geom);
            let top = (self.levels.len() - 1) as u32;
            if self.active_level != top {
                self.switch_level(top, geom, topo, attrs, pbvh, dirty);
            }
        }

        // Subdivide the current top level by 1 Catmull-Clark step.
        let top_idx = self.levels.len() - 1;
        let mut sub_geom = geom.clone();
        let mut sub_topo = self.levels[top_idx].topo.clone();
        let mut dummy_attrs = AttributeStore::default();
        let mut dummy_pbvh = Pbvh::new();
        let mut dummy_dirty = DirtyTracker::new();
        edit::subdivide_catmull_clark(
            &mut sub_geom,
            &mut sub_topo,
            &mut dummy_attrs,
            &mut dummy_pbvh,
            &mut dummy_dirty,
            None,
            1,
        );

        let new_level_id = self.levels.len() as u32;
        let vc = sub_geom.vertex_count();
        self.levels.push(MultiresLevel {
            level: new_level_id,
            base_px: sub_geom.px.clone(),
            base_py: sub_geom.py.clone(),
            base_pz: sub_geom.pz.clone(),
            disp_x: vec![0.0; vc],
            disp_y: vec![0.0; vc],
            disp_z: vec![0.0; vc],
            topo: sub_topo.clone(),
            tri_indices: sub_geom.tri_indices.clone(),
            tri_to_face: sub_geom.tri_to_face.clone(),
        });

        self.active_level = new_level_id;
        *geom = sub_geom;
        *topo = Some(sub_topo);
        attrs.resize_domains(
            geom.vertex_count(),
            topo.as_ref().unwrap().total_edge_slots(),
            topo.as_ref().unwrap().total_face_slots(),
            topo.as_ref().unwrap().total_corner_slots(),
        );
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
        new_level_id
    }

    /// Switches active sculpting/display level to `target_level`, propagating coarse edits upward
    /// while preserving all higher-level sculpted displacements!
    pub fn switch_level(
        &mut self,
        target_level: u32,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        let target = target_level as usize;
        if target >= self.levels.len() {
            return false;
        }
        self.sync_from_active_geom(geom);
        let from = self.active_level as usize;

        if target > from {
            // Propagate any coarse edits upward from `from` -> `target` by re-evaluating smooth Catmull-Clark
            // base surfaces and re-applying each level's stored sculpted displacements!
            for lvl_i in from..target {
                let mut cur_geom = GeometryStore::with_capacity(
                    self.levels[lvl_i].base_px.len(),
                    self.levels[lvl_i].tri_indices.len() / 3,
                );
                let vc = self.levels[lvl_i].base_px.len();
                for v in 0..vc {
                    cur_geom.push_vertex([
                        self.levels[lvl_i].base_px[v] + self.levels[lvl_i].disp_x[v],
                        self.levels[lvl_i].base_py[v] + self.levels[lvl_i].disp_y[v],
                        self.levels[lvl_i].base_pz[v] + self.levels[lvl_i].disp_z[v],
                    ]);
                }
                let mut cur_topo = self.levels[lvl_i].topo.clone();
                let mut dummy_attrs = AttributeStore::default();
                let mut dummy_pbvh = Pbvh::new();
                let mut dummy_dirty = DirtyTracker::new();
                edit::subdivide_catmull_clark(
                    &mut cur_geom,
                    &mut cur_topo,
                    &mut dummy_attrs,
                    &mut dummy_pbvh,
                    &mut dummy_dirty,
                    None,
                    1,
                );
                let next = &mut self.levels[lvl_i + 1];
                if cur_geom.vertex_count() == next.base_px.len() {
                    next.base_px = cur_geom.px;
                    next.base_py = cur_geom.py;
                    next.base_pz = cur_geom.pz;
                }
            }
        }
        // Note: switching down (`target < from`) preserves the coarse control cage intact so
        // Catmull-Clark shrinkage never compounds when toggling between coarse and fine levels.

        // Materialize `target` level into `geom` & `topo`.
        let lvl = &self.levels[target];
        let vc = lvl.base_px.len();
        let mut out_geom = GeometryStore::with_capacity(vc, lvl.tri_indices.len() / 3);
        for v in 0..vc {
            out_geom.push_vertex([
                lvl.base_px[v] + lvl.disp_x[v],
                lvl.base_py[v] + lvl.disp_y[v],
                lvl.base_pz[v] + lvl.disp_z[v],
            ]);
        }
        out_geom.tri_indices = lvl.tri_indices.clone();
        out_geom.tri_to_face = lvl.tri_to_face.clone();
        out_geom.recompute_normals_full();
        out_geom.recompute_aabb();

        let out_topo = lvl.topo.clone();
        attrs.resize_domains(
            vc,
            out_topo.total_edge_slots(),
            out_topo.total_face_slots(),
            out_topo.total_corner_slots(),
        );
        *geom = out_geom;
        *topo = Some(out_topo);
        self.active_level = target_level;
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
        true
    }
}
