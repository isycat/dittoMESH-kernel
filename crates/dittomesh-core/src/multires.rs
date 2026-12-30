//! Hierarchical Tangent-Space Multiresolution Sculpting (`MultiresStack`):
//! Stores fine sculpted displacements in each vertex's local orthonormal tangent frame `(T, B, N)`
//! so editing or posing Level 0 properly rotates and carries all fine Level 1..N sculpted details!

use std::sync::Arc;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::det_hash::DetHashMap;
use crate::dirty::DirtyTracker;
use crate::edit;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::refine_attrs::{Faces, Origins, with_changes};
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
    /// The masks, UVs, groups and flags the mesh had on this level when it was left for a coarser one,
    /// which cannot hold all of it.
    pub attrs: Option<Arc<AttributeStore>>,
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
    let inv_len = 1.0 / (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    let t = [tx * inv_len, ty * inv_len, tz * inv_len];
    let b = [
        ny * t[2] - nz * t[1],
        nz * t[0] - nx * t[2],
        nx * t[1] - ny * t[0],
    ];
    (t, b, n)
}

impl MultiresLevel {
    fn faces(&self) -> Faces<'_> {
        Faces { topo: &self.topo, tri_indices: &self.tri_indices, tri_to_face: &self.tri_to_face }
    }

    /// The shape of this level, without its triangles.
    fn shape(&self) -> GeometryStore {
        let vc = self.base_px.len();
        let mut geom = GeometryStore::with_capacity(vc, self.tri_indices.len() / 3);
        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        let nx_p = geom.nx.as_mut_ptr() as usize;
        let ny_p = geom.ny.as_mut_ptr() as usize;
        let nz_p = geom.nz.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let nx = nx_p as *mut f32;
            let ny = ny_p as *mut f32;
            let nz = nz_p as *mut f32;
            for v in beg..end {
                let p = MultiresStack::eval_world_pos(self, v);
                *px.add(v) = p[0];
                *py.add(v) = p[1];
                *pz.add(v) = p[2];
                *nx.add(v) = 0.0;
                *ny.add(v) = 1.0;
                *nz.add(v) = 0.0;
            }
        });
        unsafe {
            geom.px.set_len(vc);
            geom.py.set_len(vc);
            geom.pz.set_len(vc);
            geom.nx.set_len(vc);
            geom.ny.set_len(vc);
            geom.nz.set_len(vc);
        }
        geom.recompute_aabb();
        geom
    }

    /// Puts the smooth surface this level's detail stands on in place, and keeps the detail.
    fn put_base(&mut self, smooth: GeometryStore) {
        if smooth.vertex_count() == self.base_px.len() {
            (self.base_px, self.base_py, self.base_pz) = (smooth.px, smooth.py, smooth.pz);
            (self.base_nx, self.base_ny, self.base_nz) = (smooth.nx, smooth.ny, smooth.nz);
        }
    }

    /// The displacements that give this level the positions of `geom`.
    pub(crate) fn detail_of(&self, geom: &GeometryStore) -> [Vec<f32>; 3] {
        let vc = geom.vertex_count();
        let mut dt: Vec<f32> = Vec::with_capacity(vc);
        let mut db: Vec<f32> = Vec::with_capacity(vc);
        let mut dn: Vec<f32> = Vec::with_capacity(vc);
        let dt_p = dt.as_mut_ptr() as usize;
        let db_p = db.as_mut_ptr() as usize;
        let dn_p = dn.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let out_t = dt_p as *mut f32;
            let out_b = db_p as *mut f32;
            let out_n = dn_p as *mut f32;
            for v in beg..end {
                let mx = geom.px[v] - self.base_px[v];
                let my = geom.py[v] - self.base_py[v];
                let mz = geom.pz[v] - self.base_pz[v];
                let (t, b, n) = vertex_frame(self.base_nx[v], self.base_ny[v], self.base_nz[v]);
                *out_t.add(v) = mx * t[0] + my * t[1] + mz * t[2];
                *out_b.add(v) = mx * b[0] + my * b[1] + mz * b[2];
                *out_n.add(v) = mx * n[0] + my * n[1] + mz * n[2];
            }
        });
        unsafe {
            dt.set_len(vc);
            db.set_len(vc);
            dn.set_len(vc);
        }
        [dt, db, dn]
    }

    /// The next finer level, without detail of its own.
    pub(crate) fn subdivided(&self) -> Self {
        let (geom, topo) = self.smoothed(1);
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
            attrs: None,
        }
    }

    /// The shape of this level, subdivided. Creases play no part in it.
    fn smoothed(&self, times: u32) -> (GeometryStore, HalfEdgeMesh) {
        let (mut geom, mut topo) = (self.shape(), self.topo.clone());
        let (mut attrs, mut pbvh, mut dirty) = (AttributeStore::default(), Pbvh::new(), DirtyTracker::new());
        edit::subdivide_catmull_clark(&mut geom, &mut topo, &mut attrs, &mut pbvh, &mut dirty, None, times);
        (geom, topo)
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
        let attrs = |level: &MultiresLevel| level.attrs.as_ref().map_or(0, |attrs| attrs.held_bytes());
        self.levels.iter().map(|level| (level.base_px.len() * 9 + level.tri_indices.len() * 4) * 4 + level.topo.held_bytes() + attrs(level)).sum()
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
            attrs: None,
        });
        self.active_level = 0;
    }

    /// Projects active sculpted world positions into each vertex's tangent-space frame `(dt, db, dn)`.
    pub fn sync_from_active_geom(&mut self, geom: &GeometryStore) {
        let idx = self.active_level as usize;
        if let Some(lvl) = self.levels.get_mut(idx)
            && lvl.base_px.len() == geom.vertex_count()
        {
            let vc = geom.vertex_count();
            let base_px = &lvl.base_px;
            let base_py = &lvl.base_py;
            let base_pz = &lvl.base_pz;
            let base_nx = &lvl.base_nx;
            let base_ny = &lvl.base_ny;
            let base_nz = &lvl.base_nz;
            let dt_p = lvl.disp_t.as_mut_ptr() as usize;
            let db_p = lvl.disp_b.as_mut_ptr() as usize;
            let dn_p = lvl.disp_n.as_mut_ptr() as usize;
            parallel_for(vc, 4096, |beg, end| unsafe {
                let dt = dt_p as *mut f32;
                let db = db_p as *mut f32;
                let dn = dn_p as *mut f32;
                for v in beg..end {
                    let wx = geom.px[v] - base_px[v];
                    let wy = geom.py[v] - base_py[v];
                    let wz = geom.pz[v] - base_pz[v];
                    let (t, b, n) = vertex_frame(base_nx[v], base_ny[v], base_nz[v]);
                    *dt.add(v) = wx * t[0] + wy * t[1] + wz * t[2];
                    *db.add(v) = wx * b[0] + wy * b[1] + wz * b[2];
                    *dn.add(v) = wx * n[0] + wy * n[1] + wz * n[2];
                }
            });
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

        let new_level_id = self.levels.len() as u32;
        let coarse = &self.levels[new_level_id as usize - 1];
        let (mut fine_geom, fine_topo) = coarse.smoothed(1);
        let fine = MultiresLevel {
            level: new_level_id,
            base_px: fine_geom.px.clone(),
            base_py: fine_geom.py.clone(),
            base_pz: fine_geom.pz.clone(),
            base_nx: fine_geom.nx.clone(),
            base_ny: fine_geom.ny.clone(),
            base_nz: fine_geom.nz.clone(),
            disp_t: vec![0.0; fine_geom.vertex_count()],
            disp_b: vec![0.0; fine_geom.vertex_count()],
            disp_n: vec![0.0; fine_geom.vertex_count()],
            topo: fine_topo,
            tri_indices: fine_geom.tri_indices.clone(),
            tri_to_face: fine_geom.tri_to_face.clone(),
            attrs: None,
        };
        *attrs = in_numbers_of(coarse, geom, topo.as_ref(), std::mem::take(attrs));
        let normals = own_normals_alone(attrs);
        *attrs = Origins::finer(&coarse.faces(), &fine.faces()).carry(attrs, &coarse.faces(), &fine.faces());
        fine_geom.recompute_aabb();
        *topo = Some(fine.topo.clone());
        *geom = fine_geom;
        self.levels[new_level_id as usize - 1].attrs = normals;
        self.levels.push(fine);
        self.active_level = new_level_id;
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
        self.rebase(from, target);
        if from != target {
            let carried = in_numbers_of(&self.levels[from], geom, topo.as_ref(), std::mem::take(attrs));
            *attrs = self.carry_attrs(from, target, carried);
        }
        self.show_level(target_level, geom, topo, pbvh, dirty);
        true
    }

    /// Lets the levels above `from`, up to `to`, stand on the shape of the one below them.
    fn rebase(&mut self, from: usize, to: usize) {
        for below in from..to {
            let (smooth, _) = self.levels[below].smoothed(1);
            self.levels[below + 1].put_base(smooth);
        }
    }

    /// What the mesh carries on level `to`, given what it carries on level `from`. On the way down each
    /// level remembers its own. On the way up only what has changed since then takes its place.
    fn carry_attrs(&mut self, from: usize, to: usize, mut attrs: AttributeStore) -> AttributeStore {
        for level in (to..from).rev() {
            let (fine, coarse) = (self.levels[level + 1].faces(), self.levels[level].faces());
            let mut below = Origins::coarser(&fine, &coarse).carry(&attrs, &fine, &coarse);
            if let Some(normals) = self.levels[level].attrs.take() {
                below.columns.extend(Arc::unwrap_or_clone(normals).columns);
            }
            self.levels[level + 1].attrs = Some(Arc::new(std::mem::replace(&mut attrs, below)));
        }
        for level in from..to {
            let own = self.levels[level + 1].attrs.take();
            self.levels[level].attrs = own_normals_alone(&attrs);
            let (coarse, fine) = (self.levels[level].faces(), self.levels[level + 1].faces());
            let up = Origins::finer(&coarse, &fine);
            let now = up.carry(&attrs, &coarse, &fine);
            attrs = match own {
                Some(own) => {
                    let then = up.carry(&Origins::coarser(&fine, &coarse).carry(&own, &fine, &coarse), &coarse, &fine);
                    with_changes(Arc::unwrap_or_clone(own), &then, now)
                }
                None => now,
            };
        }
        attrs
    }

    /// Gives the mesh the shape and the topology of a level, whatever it had before.
    fn show_level(&mut self, level: u32, geom: &mut GeometryStore, topo: &mut Option<HalfEdgeMesh>, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) {
        let shown = &self.levels[level as usize];
        *geom = shown.shape();
        geom.tri_indices = shown.tri_indices.clone();
        geom.tri_to_face = shown.tri_to_face.clone();
        geom.recompute_normals_full();
        geom.recompute_aabb();
        *topo = Some(shown.topo.clone());
        self.active_level = level;
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
    }

    /// Every level's vertices where they are now.
    fn all_positions(&mut self) -> Vec<Vec<[f32; 3]>> {
        // Levels above the one in use still stand on the shape it had when they were last shown.
        self.rebase(self.active_level as usize, self.levels.len() - 1);
        self.levels
            .iter()
            .map(|level| {
                let vc = level.base_px.len();
                if vc >= 8192 {
                    let mut out: Vec<[f32; 3]> = Vec::with_capacity(vc);
                    let out_p = out.as_mut_ptr() as usize;
                    parallel_for(vc, 4096, |beg, end| unsafe {
                        let dst = out_p as *mut [f32; 3];
                        for v in beg..end {
                            *dst.add(v) = Self::eval_world_pos(level, v);
                        }
                    });
                    unsafe { out.set_len(vc) };
                    out
                } else {
                    (0..vc).map(|v| Self::eval_world_pos(level, v)).collect()
                }
            })
            .collect()
    }

    /// Moves the vertices of the base, which then has no detail of its own.
    fn put_base_positions(&mut self, positions: &[[f32; 3]]) {
        let base = &mut self.levels[0];
        for (v, p) in positions.iter().enumerate() {
            (base.base_px[v], base.base_py[v], base.base_pz[v]) = (p[0], p[1], p[2]);
            (base.disp_t[v], base.disp_b[v], base.disp_n[v]) = (0.0, 0.0, 0.0);
        }
        // Its later detail is kept in frames around the normals of its new shape.
        let mut shape = base.shape();
        shape.tri_indices = base.tri_indices.clone();
        shape.recompute_normals_full();
        (base.base_nx, base.base_ny, base.base_nz) = (shape.nx, shape.ny, shape.nz);
    }

    /// Blender 5.0 `Conform Base`: moves Level 0 base cage vertices directly to their subdivided
    /// (top-level) surface positions, then recomputes all higher levels' tangent-space displacements
    /// so the high-resolution surface stays visually identical while the base cage hugs the sculpt!
    pub fn conform_base(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        if self.levels.len() < 2 || !self.fits(geom) {
            return false;
        }
        self.sync_from_active_geom(geom);
        let positions = self.all_positions();
        // The first vertices of every level are those of the base.
        let base = self.levels[0].base_px.len();
        self.put_base_positions(&positions[self.levels.len() - 1][..base]);
        self.reproject_from_base(&positions);
        self.show_level(self.active_level, geom, topo, pbvh, dirty);
        true
    }

    /// Blender `Apply Base`: iteratively adjusts Level 0 base cage vertices so that Catmull-Clark
    /// subdivision matches the top-level sculpted silhouette, reducing displacement magnitudes!
    pub fn apply_base(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        if self.levels.len() < 2 || !self.fits(geom) {
            return false;
        }
        self.sync_from_active_geom(geom);
        let positions = self.all_positions();
        let top = self.levels.len() - 1;
        let mut base: Vec<[f32; 3]> = positions[0].clone();
        for _ in 0..3 {
            self.put_base_positions(&base);
            let (smooth, _) = self.levels[0].smoothed(top as u32);
            for (v, p) in base.iter_mut().enumerate() {
                let target = positions[top][v];
                p[0] += target[0] - smooth.px[v];
                p[1] += target[1] - smooth.py[v];
                p[2] += target[2] - smooth.pz[v];
            }
        }
        self.put_base_positions(&base);
        self.reproject_from_base(&positions);
        self.show_level(self.active_level, geom, topo, pbvh, dirty);
        true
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

    /// Blender `Rebuild Subdivisions`: finds the coarser meshes that this one is a subdivision of, and
    /// makes it the finest of their levels. Every vertex stays in its place, but gets the number that
    /// the subdivision gives it: the result has the old number of each. `None` changes nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn rebuild_subdivisions(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut HalfEdgeMesh,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
        max_levels: u32,
    ) -> Option<Vec<u32>> {
        let mut steps: Vec<Coarser> = Vec::new();
        for _ in 0..max_levels {
            let (geom, topo) = steps.last().map_or((&*geom, &*topo), |step| (&step.geom, &step.topo));
            let Some(step) = coarsen_quad_grid_once(geom, topo) else { break };
            steps.push(step);
        }
        let base = steps.last()?;
        let mut rebuilt = Self::default();
        rebuilt.init_from_mesh(&base.geom, &base.topo);
        // For each vertex of the top level so far, its number in the mesh that was found.
        let mut found: Vec<u32> = (0..base.geom.vertex_count() as u32).collect();
        for (at, step) in steps.iter().enumerate().rev() {
            let shape = if at == 0 { &*geom } else { &steps[at - 1].geom };
            let below = rebuilt.levels.last()?;
            let mut next = below.subdivided();
            found = step.numbers_of_finer(&below.topo, &found)?;
            if found.len() != shape.vertex_count() || next.base_px.len() != found.len() {
                return None;
            }
            let mut placed = GeometryStore::with_capacity(found.len(), 0);
            for &v in &found {
                placed.push_vertex([shape.px[v as usize], shape.py[v as usize], shape.pz[v as usize]]);
            }
            [next.disp_t, next.disp_b, next.disp_n] = next.detail_of(&placed);
            rebuilt.levels.push(next);
        }
        let mut seen = vec![false; found.len()];
        if found.iter().any(|&v| std::mem::replace(&mut seen[v as usize], true)) {
            return None;
        }

        let top = rebuilt.levels.last_mut()?;
        let old = Faces { topo, tri_indices: &geom.tri_indices, tri_to_face: &geom.tri_to_face };
        let origins = Origins::renumbered(&old, &top.faces(), &found);
        // The faces stay cut into triangles the way they were, so the surface looks the same.
        (top.tri_indices, top.tri_to_face) = origins.triangles(&old, &found)?;
        let carried = origins.carry(attrs, &old, &top.faces());
        let mut placed = GeometryStore::with_capacity(found.len(), top.tri_to_face.len());
        for &v in &found {
            placed.push_vertex([geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]]);
        }
        placed.tri_indices = top.tri_indices.clone();
        placed.tri_to_face = top.tri_to_face.clone();
        placed.recompute_normals_full();
        placed.recompute_aabb();
        *attrs = carried;
        *topo = top.topo.clone();
        *geom = placed;
        rebuilt.active_level = rebuilt.levels.len() as u32 - 1;
        *self = rebuilt;
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
        Some(found)
    }

    fn reproject_from_base(&mut self, saved_worlds: &[Vec<[f32; 3]>]) {
        for lvl_i in 0..(self.levels.len() - 1) {
            let (smooth, _) = self.levels[lvl_i].smoothed(1);
            let next = &mut self.levels[lvl_i + 1];
            let vc = next.base_px.len();
            if smooth.vertex_count() == vc {
                next.put_base(smooth);
                let targets = &saved_worlds[lvl_i + 1];
                let base_px = &next.base_px;
                let base_py = &next.base_py;
                let base_pz = &next.base_pz;
                let base_nx = &next.base_nx;
                let base_ny = &next.base_ny;
                let base_nz = &next.base_nz;
                let dt_p = next.disp_t.as_mut_ptr() as usize;
                let db_p = next.disp_b.as_mut_ptr() as usize;
                let dn_p = next.disp_n.as_mut_ptr() as usize;
                parallel_for(vc, 4096, |beg, end| unsafe {
                    let dt = dt_p as *mut f32;
                    let db = db_p as *mut f32;
                    let dn = dn_p as *mut f32;
                    for v in beg..end {
                        let target = targets[v];
                        let wx = target[0] - base_px[v];
                        let wy = target[1] - base_py[v];
                        let wz = target[2] - base_pz[v];
                        let (t, b, n) = vertex_frame(base_nx[v], base_ny[v], base_nz[v]);
                        *dt.add(v) = wx * t[0] + wy * t[1] + wz * t[2];
                        *db.add(v) = wx * b[0] + wy * b[1] + wz * b[2];
                        *dn.add(v) = wx * n[0] + wy * n[1] + wz * n[2];
                    }
                });
            }
        }
    }
}

/// The normals that a mesh came with, for its level to remember: finer ones are smooth and have no use for them.
fn own_normals_alone(attrs: &AttributeStore) -> Option<Arc<AttributeStore>> {
    let key = (AttrDomain::Corner, semantic::OWN_NORMAL.to_string());
    let column = attrs.columns.get(&key).filter(|column| matches!(column, AttrColumn::U32(codes) if codes.iter().any(|&code| code != 0)))?.clone();
    Some(Arc::new(AttributeStore { columns: [(key, column)].into(), ..Default::default() }))
}

/// `attrs` with the edges and corners numbered as in `level`. A mesh that was opened from a file can
/// number them in another order than the subdivision that made the level.
fn in_numbers_of(level: &MultiresLevel, geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: AttributeStore) -> AttributeStore {
    let Some(topo) = topo else { return attrs };
    let same = topo.edge_v0 == level.topo.edge_v0
        && topo.edge_v1 == level.topo.edge_v1
        && topo.he_origin == level.topo.he_origin
        && topo.face_first_he == level.topo.face_first_he
        && geom.tri_indices == level.tri_indices;
    if same {
        return attrs;
    }
    let old = Faces { topo, tri_indices: &geom.tri_indices, tri_to_face: &geom.tri_to_face };
    let same_vertices: Vec<u32> = (0..geom.vertex_count() as u32).collect();
    Origins::renumbered(&old, &level.faces(), &same_vertices).carry(&attrs, &old, &level.faces())
}

/// The mesh that another one is a subdivision of.
struct Coarser {
    geom: GeometryStore,
    topo: HalfEdgeMesh,
    /// The vertices of the finer mesh that stand for the vertices, the faces and the edges of this one.
    corners: Vec<u32>,
    centres: DetHashMap<[u32; 4], u32>,
    middles: DetHashMap<(u32, u32), u32>,
}

impl Coarser {
    /// The numbers that the vertices of a subdivision have in the finer mesh. `topo` is this mesh with
    /// other numbers, and `found` says for each of its vertices which one it is here.
    fn numbers_of_finer(&self, topo: &HalfEdgeMesh, found: &[u32]) -> Option<Vec<u32>> {
        let mut numbers: Vec<u32> = found.iter().map(|&v| self.corners[v as usize]).collect();
        let mut ring = Vec::with_capacity(4);
        for face in topo.face_alive.iter_ones() {
            topo.face_vertices(face, &mut ring);
            let mut quad: [u32; 4] = ring.as_slice().try_into().ok()?;
            quad = quad.map(|v| found[v as usize]);
            quad.sort_unstable();
            numbers.push(*self.centres.get(&quad)?);
        }
        for edge in topo.edge_alive.iter_ones() {
            let (a, b) = (found[topo.edge_v0[edge as usize] as usize], found[topo.edge_v1[edge as usize] as usize]);
            numbers.push(*self.middles.get(&(a.min(b), a.max(b)))?);
        }
        Some(numbers)
    }
}

/// Attempts one 2x2 quad coarsening step (inverse Catmull-Clark topology) on a pure-quad mesh.
fn coarsen_quad_grid_once(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Option<Coarser> {
    let vc = geom.vertex_count();
    let fc = topo.live_face_count();
    if fc < 4 || !fc.is_multiple_of(4) {
        return None;
    }

    let mut quads: Vec<[u32; 4]> = Vec::with_capacity(fc);
    let mut vert_deg: Vec<u32> = vec![0u32; vc];
    let mut ring = Vec::with_capacity(4);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() != 4 {
            return None;
        }
        let q = [ring[0], ring[1], ring[2], ring[3]];
        quads.push(q);
        for &v in &q {
            vert_deg[v as usize] += 1;
        }
    }
    let mut vert_quad_off = vec![0u32; vc + 1];
    for v in 0..vc {
        vert_quad_off[v + 1] = vert_quad_off[v] + vert_deg[v];
    }
    let mut vert_quad_flat = vec![0usize; vert_quad_off[vc] as usize];
    let mut cursor = vert_quad_off[..vc].to_vec();
    for (qi, q) in quads.iter().enumerate() {
        for &v in q {
            let vu = v as usize;
            vert_quad_flat[cursor[vu] as usize] = qi;
            cursor[vu] += 1;
        }
    }
    let vq_slice = |v: usize| -> &[usize] { &vert_quad_flat[vert_quad_off[v] as usize..vert_quad_off[v + 1] as usize] };

    // Build candidate `(seed_vertex, seed_role)` trials:
    // Any extraordinary vertex (`valence != 4`, e.g. valence-3 cube corner) is GUARANTEED to be an Original vertex (role 3)!
    // On an all-valence-4 mesh (e.g. torus/grid), trying vertex `0` as role 1, its edge neighbor as role 1,
    // and its opposite quad diagonal as role 1 exhaustively covers all 3 sub-lattices!
    let mut candidates: Vec<(usize, u8)> = Vec::with_capacity(4);
    if let Some(extra) = (0..vc).find(|&v| vert_deg[v] != 4 && vert_deg[v] != 0) {
        candidates.push((extra, 3));
    } else if !quads.is_empty() {
        let q0 = quads[0];
        candidates.push((q0[0] as usize, 1));
        candidates.push((q0[1] as usize, 1));
        candidates.push((q0[2] as usize, 1));
        candidates.push((q0[3] as usize, 1));
    }

    let mut chosen_role: Option<Vec<u8>> = None;
    let mut role = vec![0u8; vc]; // 0=unknown, 1=face_center, 2=edge_mid, 3=original
    let mut queue = Vec::with_capacity(vc);
    for (seed, seed_role) in candidates {
        role.fill(0);
        role[seed] = seed_role;
        queue.clear();
        queue.push(seed);
        let mut head = 0usize;
        let mut ok = true;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let ru = role[u];
            let u_quads = vq_slice(u);
            if ru == 1 && u_quads.len() != 4 {
                ok = false;
                break;
            }
            for &qi in u_quads {
                let q = quads[qi];
                let Some(pos) = q.iter().position(|&x| x as usize == u) else { ok = false; break; };
                let adj1 = q[(pos + 1) & 3] as usize;
                let opp = q[(pos + 2) & 3] as usize;
                let adj2 = q[(pos + 3) & 3] as usize;
                match ru {
                    1 => {
                        for w in [adj1, adj2] {
                            if role[w] == 0 { role[w] = 2; queue.push(w); }
                            else if role[w] != 2 { ok = false; }
                        }
                        if role[opp] == 0 { role[opp] = 3; queue.push(opp); }
                        else if role[opp] != 3 { ok = false; }
                    }
                    3 => {
                        for w in [adj1, adj2] {
                            if role[w] == 0 { role[w] = 2; queue.push(w); }
                            else if role[w] != 2 { ok = false; }
                        }
                        if role[opp] == 0 { role[opp] = 1; queue.push(opp); }
                        else if role[opp] != 1 { ok = false; }
                    }
                    2 => {
                        if role[opp] == 0 { role[opp] = 2; queue.push(opp); }
                        else if role[opp] != 2 { ok = false; }
                    }
                    _ => {}
                }
                if !ok { break; }
            }
            if !ok { break; }
        }
        if ok && role.iter().all(|&r| r != 0) && role.iter().filter(|&&r| r == 1).count() * 4 == fc {
            chosen_role = Some(std::mem::take(&mut role));
            break;
        }
    }
    let role = chosen_role?;

    // Collect every face-center vertex (role == 1, valence == 4) and emit its coarse parent quad from its 4 opposite corners!
    let coarse_face_est = fc / 4;
    let mut old_to_new = vec![u32::MAX; vc];
    let mut coarse_geom = GeometryStore::with_capacity(vc / 4 + 4, coarse_face_est * 2);
    let mut finer_corners = Vec::with_capacity(vc / 4 + 4);
    for (v, &r) in role.iter().enumerate() {
        if r == 3 {
            old_to_new[v] = coarse_geom.push_vertex([geom.px[v], geom.py[v], geom.pz[v]]);
            finer_corners.push(v as u32);
        }
    }
    if coarse_geom.vertex_count() < 4 {
        return None;
    }

    let mut offsets = Vec::with_capacity(coarse_face_est + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(coarse_face_est * 4);
    let mut centres = crate::det_hash::det_map_with_capacity(coarse_face_est);
    let mut middles: DetHashMap<(u32, u32), u32> = crate::det_hash::det_map_with_capacity(coarse_face_est * 2);
    for (fc_v, &r) in role.iter().enumerate() {
        if r != 1 {
            continue;
        }
        let fq = vq_slice(fc_v);
        if fq.len() != 4 {
            return None;
        }
        // Order the 4 quads cyclically around `fc_v` by matching shared edge-mid vertices (stack-allocated)!
        let mut ordered = [fq[0], 0, 0, 0];
        let mut used = [true, false, false, false];
        for step in 1..4 {
            let last_q = quads[ordered[step - 1]];
            let p = last_q.iter().position(|&x| x as usize == fc_v)?;
            let next_edge_mid = last_q[(p + 3) & 3];
            let mut found = None;
            for cand in 1..4 {
                if used[cand] {
                    continue;
                }
                let q = quads[fq[cand]];
                let pp = q.iter().position(|&x| x as usize == fc_v).unwrap_or(0);
                if q[(pp + 1) & 3] == next_edge_mid {
                    found = Some(cand);
                    break;
                }
            }
            let next_i = found?;
            used[next_i] = true;
            ordered[step] = fq[next_i];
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
        let quad: [u32; 4] = corners[corners.len() - 4..].try_into().ok()?;
        for (at, &qi) in ordered.iter().enumerate() {
            let p = quads[qi].iter().position(|&x| x as usize == fc_v)?;
            let (a, b, middle) = (quad[at], quad[(at + 1) & 3], quads[qi][(p + 3) & 3]);
            // Two edges between the same vertices are one to a topology.
            if *middles.entry((a.min(b), a.max(b))).or_insert(middle) != middle {
                return None;
            }
        }
        let mut sorted = quad;
        sorted.sort_unstable();
        if centres.insert(sorted, fc_v as u32).is_some() {
            return None;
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
    Some(Coarser { geom: coarse_geom, topo: coarse_topo, corners: finer_corners, centres, middles })
}
