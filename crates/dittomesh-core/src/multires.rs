//! Hierarchical Tangent-Space Multiresolution Sculpting (`MultiresStack`):
//! Stores fine sculpted displacements in each vertex's local orthonormal tangent frame `(T, B, N)`
//! so editing or posing Level 0 properly rotates and carries all fine Level 1..N sculpted details!

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;

#[derive(Debug, Clone)]
pub struct MultiresLevel {
    pub level: u32,
    /// Smooth subdivided base positions & normals from level `level - 1`.
    pub base_px: Vec<f32>,
    pub base_py: Vec<f32>,
    pub base_pz: Vec<f32>,
    pub base_nx: Vec<f32>,
    pub base_ny: Vec<f32>,
    pub base_nz: Vec<f32>,
    /// Tangent-space local displacements `(dt, db, dn)` in each vertex's orthonormal frame `(T, B, N)`.
    pub disp_t: Vec<f32>,
    pub disp_b: Vec<f32>,
    pub disp_n: Vec<f32>,
    pub topo: HalfEdgeMesh,
    pub tri_indices: Vec<u32>,
    pub tri_to_face: Vec<u32>,
}

/// Multi-level Catmull-Clark tangent-space displacement hierarchy.
#[derive(Debug, Clone, Default)]
pub struct MultiresStack {
    pub levels: Vec<MultiresLevel>,
    pub active_level: u32,
}

#[inline]
fn vertex_frame(nx: f32, ny: f32, nz: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let n = [nx, ny, nz];
    let ref_v = if nx.abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let tx = ny * ref_v[2] - nz * ref_v[1];
    let ty = nz * ref_v[0] - nx * ref_v[2];
    let tz = nx * ref_v[1] - ny * ref_v[0];
    let len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    let t = [tx / len, ty / len, tz / len];
    let b = [
        ny * t[2] - nz * t[1],
        nz * t[0] - nx * t[2],
        nx * t[1] - ny * t[0],
    ];
    (t, b, n)
}

impl MultiresStack {
    pub fn is_active(&self) -> bool {
        !self.levels.is_empty()
    }

    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    pub fn init_from_mesh(&mut self, geom: &GeometryStore, topo: &HalfEdgeMesh) {
        let vc = geom.vertex_count();
        self.levels.clear();
        self.levels.push(MultiresLevel {
            level: 0,
            base_px: geom.px.clone(),
            base_py: geom.py.clone(),
            base_pz: geom.pz.clone(),
            base_nx: geom.nx.clone(),
            base_ny: geom.ny.clone(),
            base_nz: geom.nz.clone(),
            disp_t: vec![0.0; vc],
            disp_b: vec![0.0; vc],
            disp_n: vec![0.0; vc],
            topo: topo.clone(),
            tri_indices: geom.tri_indices.clone(),
            tri_to_face: geom.tri_to_face.clone(),
        });
        self.active_level = 0;
    }

    /// Projects active sculpted world positions into each vertex's tangent-space frame `(dt, db, dn)`.
    pub fn sync_from_active_geom(&mut self, geom: &GeometryStore) {
        let idx = self.active_level as usize;
        if let Some(lvl) = self.levels.get_mut(idx)
            && lvl.base_px.len() == geom.vertex_count()
        {
            for v in 0..geom.vertex_count() {
                let wx = geom.px[v] - lvl.base_px[v];
                let wy = geom.py[v] - lvl.base_py[v];
                let wz = geom.pz[v] - lvl.base_pz[v];
                let (t, b, n) = vertex_frame(lvl.base_nx[v], lvl.base_ny[v], lvl.base_nz[v]);
                lvl.disp_t[v] = wx * t[0] + wy * t[1] + wz * t[2];
                lvl.disp_b[v] = wx * b[0] + wy * b[1] + wz * b[2];
                lvl.disp_n[v] = wx * n[0] + wy * n[1] + wz * n[2];
            }
        }
    }

    fn eval_world_pos(lvl: &MultiresLevel, v: usize) -> [f32; 3] {
        let (t, b, n) = vertex_frame(lvl.base_nx[v], lvl.base_ny[v], lvl.base_nz[v]);
        let dt = lvl.disp_t[v];
        let db = lvl.disp_b[v];
        let dn = lvl.disp_n[v];
        [
            lvl.base_px[v] + t[0] * dt + b[0] * db + n[0] * dn,
            lvl.base_py[v] + t[1] * dt + b[1] * db + n[1] * dn,
            lvl.base_pz[v] + t[2] * dt + b[2] * db + n[2] * dn,
        ]
    }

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
            base_nx: sub_geom.nx.clone(),
            base_ny: sub_geom.ny.clone(),
            base_nz: sub_geom.nz.clone(),
            disp_t: vec![0.0; vc],
            disp_b: vec![0.0; vc],
            disp_n: vec![0.0; vc],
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
            for lvl_i in from..target {
                let vc = self.levels[lvl_i].base_px.len();
                let mut cur_geom = GeometryStore::with_capacity(vc, self.levels[lvl_i].tri_indices.len() / 3);
                for v in 0..vc {
                    cur_geom.push_vertex(Self::eval_world_pos(&self.levels[lvl_i], v));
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
                    next.base_nx = cur_geom.nx;
                    next.base_ny = cur_geom.ny;
                    next.base_nz = cur_geom.nz;
                }
            }
        }

        let lvl = &self.levels[target];
        let vc = lvl.base_px.len();
        let mut out_geom = GeometryStore::with_capacity(vc, lvl.tri_indices.len() / 3);
        for v in 0..vc {
            out_geom.push_vertex(Self::eval_world_pos(lvl, v));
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
