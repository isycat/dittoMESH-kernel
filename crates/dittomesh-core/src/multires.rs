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

impl MultiresLevel {
    /// The displacements that give this level the positions of `geom`.
    pub(crate) fn detail_of(&self, geom: &GeometryStore) -> [Vec<f32>; 3] {
        let mut detail = [const { Vec::new() }; 3];
        for v in 0..geom.vertex_count() {
            let moved = [geom.px[v] - self.base_px[v], geom.py[v] - self.base_py[v], geom.pz[v] - self.base_pz[v]];
            let (t, b, n) = vertex_frame(self.base_nx[v], self.base_ny[v], self.base_nz[v]);
            for (along, axis) in detail.iter_mut().zip([t, b, n]) {
                along.push(moved[0] * axis[0] + moved[1] * axis[1] + moved[2] * axis[2]);
            }
        }
        detail
    }

    /// The next finer level, without detail of its own.
    pub(crate) fn subdivided(&self) -> Self {
        let vc = self.base_px.len();
        let mut geom = GeometryStore::with_capacity(vc, self.tri_indices.len() / 3);
        for v in 0..vc {
            geom.push_vertex(MultiresStack::eval_world_pos(self, v));
        }
        let mut topo = self.topo.clone();
        let (mut attrs, mut pbvh, mut dirty) = (AttributeStore::default(), Pbvh::new(), DirtyTracker::new());
        edit::subdivide_catmull_clark(&mut geom, &mut topo, &mut attrs, &mut pbvh, &mut dirty, None, 1);
        let none = vec![0.0; geom.vertex_count()];
        Self {
            level: self.level + 1,
            base_px: geom.px,
            base_py: geom.py,
            base_pz: geom.pz,
            base_nx: geom.nx,
            base_ny: geom.ny,
            base_nz: geom.nz,
            disp_t: none.clone(),
            disp_b: none.clone(),
            disp_n: none,
            topo,
            tri_indices: geom.tri_indices,
            tri_to_face: geom.tri_to_face,
        }
    }
}

impl MultiresStack {
    /// Whether two stacks have the same levels with the same detail, and the same one in use.
    pub fn same_as(&self, other: &Self) -> bool {
        self.active_level == other.active_level
            && self.levels.len() == other.levels.len()
            && self.levels.iter().zip(&other.levels).all(|(a, b)| {
                a.base_px == b.base_px
                    && a.base_py == b.base_py
                    && a.base_pz == b.base_pz
                    && a.disp_t == b.disp_t
                    && a.disp_b == b.disp_b
                    && a.disp_n == b.disp_n
                    && a.tri_indices == b.tri_indices
            })
    }

    /// The bytes the levels hold, near enough for a budget.
    pub fn approx_bytes(&self) -> usize {
        self.levels.iter().map(|level| (level.base_px.len() * 9 + level.tri_indices.len() * 4) * 4).sum()
    }

    pub fn is_active(&self) -> bool {
        !self.levels.is_empty()
    }

    pub fn level_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// Whether the level in use has the vertices and triangles of the mesh. If an operation has given
    /// the mesh other ones since, the levels describe a mesh that is gone.
    pub fn fits(&self, geom: &GeometryStore) -> bool {
        self.levels
            .get(self.active_level as usize)
            .is_some_and(|level| level.base_px.len() == geom.vertex_count() && level.tri_indices.len() == geom.tri_indices.len())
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
        if !self.fits(geom) {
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
        if target >= self.levels.len() || !self.fits(geom) {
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

    /// Blender 5.0 `Conform Base`: moves Level 0 base cage vertices directly to their subdivided
    /// (top-level) surface positions, then recomputes all higher levels' tangent-space displacements
    /// so the high-resolution surface stays visually identical while the base cage hugs the sculpt!
    pub fn conform_base(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        if self.levels.len() < 2 || !self.fits(geom) {
            return false;
        }
        self.sync_from_active_geom(geom);
        let top_idx = self.levels.len() - 1;
        let base_vc = self.levels[0].base_px.len();

        // Capture exact world positions of every level before moving the base cage.
        let saved_worlds: Vec<Vec<[f32; 3]>> = self
            .levels
            .iter()
            .map(|l| (0..l.base_px.len()).map(|v| Self::eval_world_pos(l, v)).collect())
            .collect();

        // In Catmull-Clark, original vertices `0..base_vc` persist at indices `0..base_vc` across every level!
        for v in 0..base_vc {
            let p = saved_worlds[top_idx][v];
            self.levels[0].base_px[v] = p[0];
            self.levels[0].base_py[v] = p[1];
            self.levels[0].base_pz[v] = p[2];
            self.levels[0].disp_t[v] = 0.0;
            self.levels[0].disp_b[v] = 0.0;
            self.levels[0].disp_n[v] = 0.0;
        }

        // Re-subdivide from conformed Level 0 up through every level and re-project saved world positions!
        self.reproject_from_base(&saved_worlds);
        let cur = self.active_level;
        self.switch_level(cur, geom, topo, attrs, pbvh, dirty)
    }

    /// Blender `Apply Base`: iteratively adjusts Level 0 base cage vertices so that Catmull-Clark
    /// subdivision matches the top-level sculpted silhouette, reducing displacement magnitudes!
    pub fn apply_base(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        if self.levels.len() < 2 || !self.fits(geom) {
            return false;
        }
        self.sync_from_active_geom(geom);
        let top_idx = self.levels.len() - 1;
        let base_vc = self.levels[0].base_px.len();

        let saved_worlds: Vec<Vec<[f32; 3]>> = self
            .levels
            .iter()
            .map(|l| (0..l.base_px.len()).map(|v| Self::eval_world_pos(l, v)).collect())
            .collect();

        // 3 Gauss-Seidel residual iterations: `P0 += (P_top_target - Subdiv(P0)[v])` converges tightly!
        for _ in 0..3 {
            let mut cur_geom = GeometryStore::with_capacity(base_vc, self.levels[0].tri_indices.len() / 3);
            for v in 0..base_vc {
                cur_geom.push_vertex([
                    self.levels[0].base_px[v],
                    self.levels[0].base_py[v],
                    self.levels[0].base_pz[v],
                ]);
            }
            let mut cur_topo = self.levels[0].topo.clone();
            let mut da = AttributeStore::default();
            let mut dp = Pbvh::new();
            let mut dd = DirtyTracker::new();
            edit::subdivide_catmull_clark(&mut cur_geom, &mut cur_topo, &mut da, &mut dp, &mut dd, None, top_idx as u32);
            for v in 0..base_vc {
                let target = saved_worlds[top_idx][v];
                self.levels[0].base_px[v] += target[0] - cur_geom.px[v];
                self.levels[0].base_py[v] += target[1] - cur_geom.py[v];
                self.levels[0].base_pz[v] += target[2] - cur_geom.pz[v];
                self.levels[0].disp_t[v] = 0.0;
                self.levels[0].disp_b[v] = 0.0;
                self.levels[0].disp_n[v] = 0.0;
            }
        }

        self.reproject_from_base(&saved_worlds);
        let cur = self.active_level;
        self.switch_level(cur, geom, topo, attrs, pbvh, dirty)
    }

    /// Blender `Reshape`: copies vertex positions from an external mesh with matching vertex count
    /// into the active Multires level and recomputes its tangent-space displacements!
    pub fn reshape_from(
        &mut self,
        source_geom: &GeometryStore,
        geom: &mut GeometryStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        let idx = self.active_level as usize;
        let Some(lvl) = self.levels.get_mut(idx) else {
            return false;
        };
        if source_geom.vertex_count() != lvl.base_px.len() {
            return false;
        }
        geom.px.copy_from_slice(&source_geom.px);
        geom.py.copy_from_slice(&source_geom.py);
        geom.pz.copy_from_slice(&source_geom.pz);
        geom.recompute_normals_full();
        geom.recompute_aabb();
        self.sync_from_active_geom(geom);
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
        true
    }

    /// Blender `Rebuild Subdivisions`: detects a regular Catmull-Clark quad grid hierarchy by pairing
    /// 2x2 quad blocks around valence-4 face centers, reconstructs coarse base levels, and builds
    /// a valid tangent-space `MultiresStack` preserving every fine vertex position!
    pub fn rebuild_subdivisions(
        &mut self,
        geom: &GeometryStore,
        topo: &HalfEdgeMesh,
        max_levels: u32,
    ) -> u32 {
        if max_levels == 0 || topo.live_face_count() < 4 {
            return 0;
        }
        // Check if every face is a quad and can be coarsened by merging 2x2 quad neighborhoods around face-center verts.
        let mut cur_geom = geom.clone();
        let mut cur_topo = topo.clone();
        let mut chain: Vec<(GeometryStore, HalfEdgeMesh)> = vec![(cur_geom.clone(), cur_topo.clone())];

        for _ in 0..max_levels {
            let Some((coarse_g, coarse_t)) = coarsen_quad_grid_once(&cur_geom, &cur_topo) else {
                break;
            };
            chain.push((coarse_g.clone(), coarse_t.clone()));
            cur_geom = coarse_g;
            cur_topo = coarse_t;
        }

        if chain.len() < 2 {
            return 0;
        }
        // Reverse so index 0 is coarsest base cage, last is original fine mesh!
        chain.reverse();
        let built_levels = (chain.len() - 1) as u32;

        self.levels.clear();
        let (base_g, base_t) = &chain[0];
        self.init_from_mesh(base_g, base_t);

        let mut work_g = base_g.clone();
        let mut work_t = Some(base_t.clone());
        let mut da = AttributeStore::default();
        let mut dp = Pbvh::new();
        let mut dd = DirtyTracker::new();

        for lvl_i in 1..chain.len() {
            self.add_subdivision_level(&mut work_g, &mut work_t, &mut da, &mut dp, &mut dd);
            let (target_g, _) = &chain[lvl_i];
            if target_g.vertex_count() == work_g.vertex_count() {
                // Match each subdivided vertex to its closest target vertex to capture exact fine displacements!
                let n = work_g.vertex_count();
                let mut used = vec![false; n];
                for v in 0..n {
                    let wx = work_g.px[v];
                    let wy = work_g.py[v];
                    let wz = work_g.pz[v];
                    let mut best = v;
                    let mut bd2 = f32::INFINITY;
                    for tv in 0..n {
                        if used[tv] { continue; }
                        let dx = target_g.px[tv] - wx;
                        let dy = target_g.py[tv] - wy;
                        let dz = target_g.pz[tv] - wz;
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 < bd2 {
                            bd2 = d2;
                            best = tv;
                            if d2 < 1e-10 { break; }
                        }
                    }
                    used[best] = true;
                    work_g.px[v] = target_g.px[best];
                    work_g.py[v] = target_g.py[best];
                    work_g.pz[v] = target_g.pz[best];
                }
                self.sync_from_active_geom(&work_g);
            }
        }
        built_levels
    }

    fn reproject_from_base(&mut self, saved_worlds: &[Vec<[f32; 3]>]) {
        for lvl_i in 0..(self.levels.len() - 1) {
            let vc = self.levels[lvl_i].base_px.len();
            let mut cur_geom = GeometryStore::with_capacity(vc, self.levels[lvl_i].tri_indices.len() / 3);
            for v in 0..vc {
                cur_geom.push_vertex(Self::eval_world_pos(&self.levels[lvl_i], v));
            }
            let mut cur_topo = self.levels[lvl_i].topo.clone();
            let mut da = AttributeStore::default();
            let mut dp = Pbvh::new();
            let mut dd = DirtyTracker::new();
            edit::subdivide_catmull_clark(&mut cur_geom, &mut cur_topo, &mut da, &mut dp, &mut dd, None, 1);

            let next = &mut self.levels[lvl_i + 1];
            if cur_geom.vertex_count() == next.base_px.len() {
                next.base_px = cur_geom.px;
                next.base_py = cur_geom.py;
                next.base_pz = cur_geom.pz;
                next.base_nx = cur_geom.nx;
                next.base_ny = cur_geom.ny;
                next.base_nz = cur_geom.nz;
                for v in 0..next.base_px.len() {
                    let target = saved_worlds[lvl_i + 1][v];
                    let wx = target[0] - next.base_px[v];
                    let wy = target[1] - next.base_py[v];
                    let wz = target[2] - next.base_pz[v];
                    let (t, b, n) = vertex_frame(next.base_nx[v], next.base_ny[v], next.base_nz[v]);
                    next.disp_t[v] = wx * t[0] + wy * t[1] + wz * t[2];
                    next.disp_b[v] = wx * b[0] + wy * b[1] + wz * b[2];
                    next.disp_n[v] = wx * n[0] + wy * n[1] + wz * n[2];
                }
            }
        }
    }
}

/// Attempts one 2x2 quad coarsening step (inverse Catmull-Clark topology) on a pure-quad mesh.
fn coarsen_quad_grid_once(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Option<(GeometryStore, HalfEdgeMesh)> {
    let vc = geom.vertex_count();
    let fc = topo.live_face_count();
    if fc < 4 || !fc.is_multiple_of(4) {
        return None;
    }

    let mut quads: Vec<[u32; 4]> = Vec::with_capacity(fc);
    let mut vert_quads: Vec<Vec<usize>> = vec![Vec::new(); vc];
    let mut ring = Vec::with_capacity(4);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() != 4 {
            return None;
        }
        let qi = quads.len();
        let q = [ring[0], ring[1], ring[2], ring[3]];
        quads.push(q);
        for &v in &q {
            vert_quads[v as usize].push(qi);
        }
    }

    // Build candidate `(seed_vertex, seed_role)` trials:
    // Any extraordinary vertex (`valence != 4`, e.g. valence-3 cube corner) is GUARANTEED to be an Original vertex (role 3)!
    // On an all-valence-4 mesh (e.g. torus/grid), trying vertex `0` as role 1, its edge neighbor as role 1,
    // and its opposite quad diagonal as role 1 exhaustively covers all 3 sub-lattices!
    let mut candidates: Vec<(usize, u8)> = Vec::with_capacity(4);
    if let Some(extra) = (0..vc).find(|&v| vert_quads[v].len() != 4 && !vert_quads[v].is_empty()) {
        candidates.push((extra, 3));
    } else if !quads.is_empty() {
        let q0 = quads[0];
        candidates.push((q0[0] as usize, 1));
        candidates.push((q0[1] as usize, 1));
        candidates.push((q0[2] as usize, 1));
        candidates.push((q0[3] as usize, 1));
    }

    let mut chosen_role: Option<Vec<u8>> = None;
    for (seed, seed_role) in candidates {
        let mut role = vec![0u8; vc]; // 0=unknown, 1=face_center, 2=edge_mid, 3=original
        role[seed] = seed_role;
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(seed);
        let mut ok = true;
        while let Some(u) = queue.pop_front() {
            let ru = role[u];
            if ru == 1 && vert_quads[u].len() != 4 {
                ok = false;
                break;
            }
            for &qi in &vert_quads[u] {
                let q = quads[qi];
                let Some(pos) = q.iter().position(|&x| x as usize == u) else { ok = false; break; };
                let adj1 = q[(pos + 1) & 3] as usize;
                let opp = q[(pos + 2) & 3] as usize;
                let adj2 = q[(pos + 3) & 3] as usize;
                match ru {
                    1 => {
                        for w in [adj1, adj2] {
                            if role[w] == 0 { role[w] = 2; queue.push_back(w); }
                            else if role[w] != 2 { ok = false; }
                        }
                        if role[opp] == 0 { role[opp] = 3; queue.push_back(opp); }
                        else if role[opp] != 3 { ok = false; }
                    }
                    3 => {
                        for w in [adj1, adj2] {
                            if role[w] == 0 { role[w] = 2; queue.push_back(w); }
                            else if role[w] != 2 { ok = false; }
                        }
                        if role[opp] == 0 { role[opp] = 1; queue.push_back(opp); }
                        else if role[opp] != 1 { ok = false; }
                    }
                    2 => {
                        if role[opp] == 0 { role[opp] = 2; queue.push_back(opp); }
                        else if role[opp] != 2 { ok = false; }
                    }
                    _ => {}
                }
                if !ok { break; }
            }
            if !ok { break; }
        }
        if ok && role.iter().all(|&r| r != 0) && role.iter().filter(|&&r| r == 1).count() * 4 == fc {
            chosen_role = Some(role);
            break;
        }
    }
    let role = chosen_role?;

    // Collect every face-center vertex (role == 1, valence == 4) and emit its coarse parent quad from its 4 opposite corners!
    let mut old_to_new = vec![u32::MAX; vc];
    let mut coarse_geom = GeometryStore::default();
    for (v, &r) in role.iter().enumerate() {
        if r == 3 {
            old_to_new[v] = coarse_geom.push_vertex([geom.px[v], geom.py[v], geom.pz[v]]);
        }
    }
    if coarse_geom.vertex_count() < 4 {
        return None;
    }

    let mut offsets = vec![0u32];
    let mut corners = Vec::new();
    for (fc_v, &r) in role.iter().enumerate() {
        if r != 1 {
            continue;
        }
        if vert_quads[fc_v].len() != 4 {
            return None;
        }
        // Order the 4 quads cyclically around `fc_v` by matching shared edge-mid vertices!
        let mut qs = vert_quads[fc_v].clone();
        let mut ordered = vec![qs.remove(0)];
        while !qs.is_empty() {
            let last_q = quads[*ordered.last().unwrap()];
            let p = last_q.iter().position(|&x| x as usize == fc_v)?;
            let next_edge_mid = last_q[(p + 3) & 3];
            let next_i = qs.iter().position(|&qi| {
                let q = quads[qi];
                let pp = q.iter().position(|&x| x as usize == fc_v).unwrap_or(0);
                q[(pp + 1) & 3] == next_edge_mid
            })?;
            ordered.push(qs.remove(next_i));
        }
        for &qi in &ordered {
            let q = quads[qi];
            let p = q.iter().position(|&x| x as usize == fc_v)?;
            let orig_v = q[(p + 2) & 3] as usize;
            let nv = old_to_new[orig_v];
            if nv == u32::MAX {
                return None;
            }
            corners.push(nv);
        }
        offsets.push(corners.len() as u32);
    }

    let coarse_faces = offsets.len() - 1;
    if coarse_faces * 4 != fc {
        return None;
    }
    let coarse_topo = HalfEdgeMesh::from_polygons(coarse_geom.vertex_count(), &offsets, &corners);
    coarse_geom.tri_indices.reserve(coarse_faces * 6);
    coarse_geom.tri_to_face.reserve(coarse_faces * 2);
    for f in 0..coarse_faces {
        let b = f * 4;
        let (a, b1, c, d) = (corners[b], corners[b + 1], corners[b + 2], corners[b + 3]);
        coarse_geom.push_triangle(a, b1, c, f as u32);
        coarse_geom.push_triangle(a, c, d, f as u32);
    }
    coarse_geom.recompute_normals_full();
    coarse_geom.recompute_aabb();
    Some((coarse_geom, coarse_topo))
}
