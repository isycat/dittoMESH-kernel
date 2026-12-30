//! Non-Destructive Sculpt Layers (`sculpt_layers.rs`) — Beyond Blender 5 (ZBrush-class workflow)!
//!
//! Blender 5 still lacks native non-destructive sculpt layers. `SculptLayerStack` stores named
//! per-vertex displacement layers (`dx, dy, dz`) with independent strength/weight sliders
//! (including negative / overdriven values), mute toggles, mask-aware recording, merge-down,
//! bake-to-base, and parallel evaluation directly into `GeometryStore`.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore};
use crate::dirty::DirtyTracker;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;

#[derive(Debug, Clone, PartialEq)]
pub struct SculptLayer {
    pub name: String,
    pub strength: f32,
    pub muted: bool,
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SculptLayerStack {
    pub base_px: Vec<f32>,
    pub base_py: Vec<f32>,
    pub base_pz: Vec<f32>,
    pub layers: Vec<SculptLayer>,
    pub active_layer: Option<usize>,
}

impl SculptLayer {
    /// Whether the layer shows on the mesh, with offsets for all `count` vertices.
    fn shows(&self, count: usize) -> bool {
        // Offsets are found by dividing by the strength, so next to nothing counts as nothing.
        !self.muted && self.strength.is_finite() && self.strength.abs() >= 1e-4 && [&self.dx, &self.dy, &self.dz].iter().all(|d| d.len() == count)
    }
}

impl SculptLayerStack {
    pub fn is_active(&self) -> bool {
        !self.layers.is_empty()
    }

    /// Whether the layers have a value for each vertex of the mesh. If an operation has changed the
    /// topology since, they describe a mesh that is gone.
    pub fn fits(&self, geom: &GeometryStore) -> bool {
        self.is_active() && [&self.base_px, &self.base_py, &self.base_pz].iter().all(|base| base.len() == geom.vertex_count())
    }

    pub fn init_base(&mut self, geom: &GeometryStore) {
        self.base_px = geom.px.clone();
        self.base_py = geom.py.clone();
        self.base_pz = geom.pz.clone();
    }

    /// Creates a new empty sculpt layer and selects it as the active recording layer. What was sculpted
    /// before stays where it was.
    pub fn add_layer(&mut self, name: impl Into<String>, geom: &GeometryStore) -> usize {
        let vc = geom.vertex_count();
        if self.fits(geom) {
            self.record_current_to_active(geom);
        } else {
            self.init_base(geom);
            self.layers.clear();
        }
        let idx = self.layers.len();
        self.layers.push(SculptLayer {
            name: name.into(),
            strength: 1.0,
            muted: false,
            dx: vec![0.0; vc],
            dy: vec![0.0; vc],
            dz: vec![0.0; vc],
        });
        self.active_layer = Some(idx);
        idx
    }

    /// Resizes base and all sculpt layers safely when topology (e.g. Dyntopo) changes vertex count.
    pub fn sync_to_vertex_count(&mut self, geom: &GeometryStore) {
        let vc = geom.vertex_count();
        if self.base_px.len() != vc || self.base_py.len() != vc || self.base_pz.len() != vc {
            self.init_base(geom);
            for l in &mut self.layers {
                l.dx.resize(vc, 0.0);
                l.dy.resize(vc, 0.0);
                l.dz.resize(vc, 0.0);
            }
        } else {
            for l in &mut self.layers {
                if l.dx.len() != vc || l.dy.len() != vc || l.dz.len() != vc {
                    l.dx.resize(vc, 0.0);
                    l.dy.resize(vc, 0.0);
                    l.dz.resize(vc, 0.0);
                }
            }
        }
    }

    /// Commits what was sculpted into `geom` since the last evaluation into the active layer. If that
    /// one is hidden or there is none, it goes into the base, so that it stays on the mesh.
    pub fn record_current_to_active(&mut self, geom: &GeometryStore) -> bool {
        if !self.fits(geom) {
            return false;
        }
        let vc = geom.vertex_count();
        let target = self.active_layer.filter(|&at| self.layers.get(at).is_some_and(|layer| layer.shows(vc)));
        let inv_strength = 1.0 / target.map_or(1.0, |at| self.layers[at].strength);

        // Snapshot raw pointers to all visible layers once so `parallel_for` runs zero-alloc in registers.
        let shown_layers: Vec<(usize, usize, usize, f32)> = self
            .layers
            .iter()
            .filter(|layer| layer.shows(vc))
            .map(|layer| (layer.dx.as_ptr() as usize, layer.dy.as_ptr() as usize, layer.dz.as_ptr() as usize, layer.strength))
            .collect();
        let base_ptrs = (
            self.base_px.as_ptr() as usize,
            self.base_py.as_ptr() as usize,
            self.base_pz.as_ptr() as usize,
        );
        let (dst_x_p, dst_y_p, dst_z_p) = match target {
            Some(at) => {
                let l = &mut self.layers[at];
                (l.dx.as_mut_ptr() as usize, l.dy.as_mut_ptr() as usize, l.dz.as_mut_ptr() as usize)
            }
            None => (
                self.base_px.as_mut_ptr() as usize,
                self.base_py.as_mut_ptr() as usize,
                self.base_pz.as_mut_ptr() as usize,
            ),
        };
        let now_x = &geom.px;
        let now_y = &geom.py;
        let now_z = &geom.pz;
        let layers_ref = &shown_layers;

        parallel_for(vc, 4096, |beg, end| unsafe {
            let bx = base_ptrs.0 as *const f32;
            let by = base_ptrs.1 as *const f32;
            let bz = base_ptrs.2 as *const f32;
            let dx_out = dst_x_p as *mut f32;
            let dy_out = dst_y_p as *mut f32;
            let dz_out = dst_z_p as *mut f32;
            for v in beg..end {
                let mut sx = *bx.add(v);
                let mut sy = *by.add(v);
                let mut sz = *bz.add(v);
                for &(lx_p, ly_p, lz_p, s) in layers_ref {
                    sx += *(lx_p as *const f32).add(v) * s;
                    sy += *(ly_p as *const f32).add(v) * s;
                    sz += *(lz_p as *const f32).add(v) * s;
                }
                // Vertices that did not move keep their exact offsets, however weak the layer is.
                if now_x[v] != sx {
                    *dx_out.add(v) += (now_x[v] - sx) * inv_strength;
                }
                if now_y[v] != sy {
                    *dy_out.add(v) += (now_y[v] - sy) * inv_strength;
                }
                if now_z[v] != sz {
                    *dz_out.add(v) += (now_z[v] - sz) * inv_strength;
                }
            }
        });
        true
    }

    pub fn set_strength(&mut self, idx: usize, strength: f32) -> bool {
        let Some(l) = self.layers.get_mut(idx) else { return false; };
        l.strength = strength;
        true
    }

    pub fn set_muted(&mut self, idx: usize, muted: bool) -> bool {
        let Some(l) = self.layers.get_mut(idx) else { return false; };
        l.muted = muted;
        true
    }

    pub fn set_active_layer(&mut self, idx: usize) -> bool {
        if idx >= self.layers.len() {
            return false;
        }
        self.active_layer = Some(idx);
        true
    }

    /// Removes layer `idx` without baking its deltas into base or neighboring layers.
    pub fn remove_layer(&mut self, idx: usize) -> bool {
        if idx >= self.layers.len() {
            return false;
        }
        self.layers.remove(idx);
        self.active_layer = if self.layers.is_empty() {
            None
        } else {
            match self.active_layer {
                Some(a) if a == idx => Some(idx.min(self.layers.len() - 1)),
                Some(a) if a > idx => Some(a - 1),
                other => other,
            }
        };
        true
    }

    /// Reorders layer `from_idx` to `to_idx`, keeping `active_layer` tracking the same layer.
    pub fn move_layer(&mut self, from_idx: usize, to_idx: usize) -> bool {
        if from_idx >= self.layers.len() || to_idx >= self.layers.len() {
            return false;
        }
        if from_idx == to_idx {
            return true;
        }
        let layer = self.layers.remove(from_idx);
        self.layers.insert(to_idx, layer);
        self.active_layer = match self.active_layer {
            Some(a) if a == from_idx => Some(to_idx),
            Some(a) if from_idx < to_idx && a > from_idx && a <= to_idx => Some(a - 1),
            Some(a) if from_idx > to_idx && a >= to_idx && a < from_idx => Some(a + 1),
            other => other,
        };
        true
    }

    /// Merges layer `idx` into `idx - 1`, or into the base if `idx == 0`, with its current strength. The
    /// mesh keeps its look: a hidden layer adds nothing, and one that lies on a hidden layer replaces it.
    pub fn merge_down(&mut self, idx: usize) -> bool {
        if idx >= self.layers.len() {
            return false;
        }
        let vc = self.base_px.len();
        let layer = self.layers.remove(idx);
        if layer.shows(vc) {
            let below = idx.checked_sub(1).map(|at| &mut self.layers[at]);
            let (into, strength) = match below {
                None => ([&mut self.base_px, &mut self.base_py, &mut self.base_pz], 1.0),
                Some(below) => {
                    if !below.shows(vc) {
                        (below.muted, below.strength) = (false, layer.strength);
                        [&mut below.dx, &mut below.dy, &mut below.dz].into_iter().for_each(|d| *d = vec![0.0; vc]);
                    }
                    ([&mut below.dx, &mut below.dy, &mut below.dz], below.strength)
                }
            };
            let ratio = layer.strength / strength;
            if vc >= 16_384 {
                let [ix, iy, iz] = into;
                let (ixp, iyp, izp) = (ix.as_mut_ptr() as usize, iy.as_mut_ptr() as usize, iz.as_mut_ptr() as usize);
                let (ox, oy, oz) = (&layer.dx, &layer.dy, &layer.dz);
                parallel_for(vc, 8192, |beg, end| unsafe {
                    let dx = ixp as *mut f32;
                    let dy = iyp as *mut f32;
                    let dz = izp as *mut f32;
                    for v in beg..end {
                        *dx.add(v) += ox[v] * ratio;
                        *dy.add(v) += oy[v] * ratio;
                        *dz.add(v) += oz[v] * ratio;
                    }
                });
            } else {
                for (into, offsets) in into.into_iter().zip([&layer.dx, &layer.dy, &layer.dz]) {
                    into.iter_mut().zip(offsets).for_each(|(into, offset)| *into += offset * ratio);
                }
            }
        }
        self.active_layer = if self.layers.is_empty() {
            None
        } else {
            Some(idx.saturating_sub(1).min(self.layers.len() - 1))
        };
        true
    }

    /// Evaluates Base + all unmuted sculpt layers in parallel directly into `geom`.
    pub fn evaluate(&self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        let vc = self.base_px.len();
        if vc == 0
            || vc != geom.vertex_count()
            || self.base_py.len() != vc
            || self.base_pz.len() != vc
        {
            return false;
        }
        let shown_layers: Vec<(usize, usize, usize, f32)> = self
            .layers
            .iter()
            .filter(|layer| layer.shows(vc))
            .map(|layer| (layer.dx.as_ptr() as usize, layer.dy.as_ptr() as usize, layer.dz.as_ptr() as usize, layer.strength))
            .collect();
        if shown_layers.is_empty() {
            geom.px.copy_from_slice(&self.base_px);
            geom.py.copy_from_slice(&self.base_py);
            geom.pz.copy_from_slice(&self.base_pz);
        } else {
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let bx = &self.base_px;
            let by = &self.base_py;
            let bz = &self.base_pz;
            let layers_ref = &shown_layers;
            parallel_for(vc, 8192, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                for v in beg..end {
                    let mut x = bx[v];
                    let mut y = by[v];
                    let mut z = bz[v];
                    for &(dx_p, dy_p, dz_p, s) in layers_ref {
                        x += *(dx_p as *const f32).add(v) * s;
                        y += *(dy_p as *const f32).add(v) * s;
                        z += *(dz_p as *const f32).add(v) * s;
                    }
                    *px.add(v) = x;
                    *py.add(v) = y;
                    *pz.add(v) = z;
                }
            });
        }

        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
        true
    }

    /// Bakes all unmuted layers, and what was sculpted since, permanently into Base and clears the layer stack.
    pub fn bake_all(&mut self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        self.record_current_to_active(geom);
        if !self.evaluate(geom, pbvh, dirty) {
            return false;
        }
        self.init_base(geom);
        self.layers.clear();
        self.active_layer = None;
        true
    }
}

// ============================================================================
// Procedural Sculpt Masking (Mask by Cavity, Normal, Face Set) & Topology Rake
// ============================================================================

/// Procedural **Mask by Cavity / Curvature** (one-shot ZBrush/Blender mask generator).
pub fn mask_by_cavity(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    factor: f32,
    invert: bool,
) -> u32 {
    let vc = geom.vertex_count();
    geom.ensure_adjacency();
    let geom_ref: &GeometryStore = geom;
    let mask = attrs.ensure_sculpt_mask(vc);
    let mask_p = mask.as_mut_ptr() as usize;
    let non_zero = AtomicU32::new(0);
    parallel_for(vc, 2048, |beg, end| {
        let out = unsafe { std::slice::from_raw_parts_mut((mask_p as *mut f32).add(beg), end - beg) };
        let mut local_nz = 0u32;
        for local in 0..(end - beg) {
            let v = beg + local;
            let nbs = geom_ref.adjacency.neighbors_of(v as u32);
            if nbs.is_empty() {
                out[local] = 0.0;
                continue;
            }
            let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
            for &nb in nbs {
                let nu = nb as usize;
                sx += geom_ref.px[nu];
                sy += geom_ref.py[nu];
                sz += geom_ref.pz[nu];
            }
            let inv = 1.0 / nbs.len() as f32;
            let lx = sx * inv - geom_ref.px[v];
            let ly = sy * inv - geom_ref.py[v];
            let lz = sz * inv - geom_ref.pz[v];
            let curv = (lx * geom_ref.nx[v] + ly * geom_ref.ny[v] + lz * geom_ref.nz[v]) * factor;
            let mut m = curv.clamp(0.0, 1.0);
            if invert {
                m = 1.0 - m;
            }
            out[local] = m;
            if m > 1e-4 {
                local_nz += 1;
            }
        }
        if local_nz > 0 {
            non_zero.fetch_add(local_nz, Ordering::Relaxed);
        }
    });
    dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
    non_zero.load(Ordering::Relaxed)
}

/// Procedural **Mask by Normal Direction** (masks vertices aligned with `dir` within `threshold_cos`).
pub fn mask_by_normal(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    dir: [f32; 3],
    falloff_power: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let dl = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-12);
    let d = [dir[0] / dl, dir[1] / dl, dir[2] / dl];
    let p = falloff_power.max(0.1);
    let mask = attrs.ensure_sculpt_mask(vc);
    let mask_p = mask.as_mut_ptr() as usize;
    let non_zero = AtomicU32::new(0);
    parallel_for(vc, 4096, |beg, end| {
        let out = unsafe { std::slice::from_raw_parts_mut((mask_p as *mut f32).add(beg), end - beg) };
        let mut local_nz = 0u32;
        for local in 0..(end - beg) {
            let v = beg + local;
            let dot = (geom.nx[v] * d[0] + geom.ny[v] * d[1] + geom.nz[v] * d[2]).clamp(0.0, 1.0);
            let m = dot.powf(p);
            out[local] = m;
            if m > 1e-4 {
                local_nz += 1;
            }
        }
        if local_nz > 0 {
            non_zero.fetch_add(local_nz, Ordering::Relaxed);
        }
    });
    dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
    non_zero.load(Ordering::Relaxed)
}

/// **Topology Rake**: slides interior vertices tangentially inside `(center, radius)` so mesh edges
/// align cleanly with the brush stroke direction `stroke_dir` without losing volume!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_topology_rake(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    stroke_dir: [f32; 3],
    radius: f32,
    strength: f32,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0
        || !radius.is_finite()
        || !strength.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !stroke_dir.iter().all(|v| v.is_finite())
    {
        return 0;
    }
    let sl = (stroke_dir[0] * stroke_dir[0] + stroke_dir[1] * stroke_dir[1] + stroke_dir[2] * stroke_dir[2]).sqrt();
    if sl < 1e-6 || radius < 1e-5 {
        return 0;
    }
    let sd = [stroke_dir[0] / sl, stroke_dir[1] / sl, stroke_dir[2] / sl];
    let r2 = radius * radius;
    geom.ensure_adjacency();
    let mask = attrs.active_sculpt_mask().filter(|m| m.len() == vc);

    // Strictly O(k) PBVH fast path: touches ONLY leaves inside `(center, radius)`, zero full-mesh clones!
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, radius, &mut hit_leaves);
        if hit_leaves.is_empty() {
            return 0;
        }
        let n_leaves = hit_leaves.len();
        let mut leaf_updates: Vec<Vec<(usize, [f32; 3])>> = (0..n_leaves).map(|_| Vec::new()).collect();
        let leaf_upd_p = leaf_updates.as_mut_ptr() as usize;
        let hit_ref = &hit_leaves;
        let pbvh_leaves = &pbvh.leaves;
        let geom_ref: &GeometryStore = geom;
        let clamped_strength = strength.clamp(0.0, 1.0);
        let inv_radius = 1.0 / radius;

        parallel_for(n_leaves, 1, |l_beg, l_end| {
            for idx in l_beg..l_end {
                let li = hit_ref[idx];
                let leaf = pbvh_leaves[li as usize];
                let s = leaf.vert_start as usize;
                let e = s.saturating_add(leaf.vert_count as usize);
                if e > vc {
                    continue;
                }
                let out = unsafe { &mut *(leaf_upd_p as *mut Vec<(usize, [f32; 3])>).add(idx) };
                for v in s..e {
                    let dx = geom_ref.px[v] - center[0];
                    let dy = geom_ref.py[v] - center[1];
                    let dz = geom_ref.pz[v] - center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > r2 {
                        continue;
                    }
                    let t = (1.0 - d2.sqrt() * inv_radius).clamp(0.0, 1.0);
                    let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                    let f = t * t * (3.0 - 2.0 * t) * clamped_strength * (1.0 - m);
                    if f <= 0.0 {
                        continue;
                    }
                    let nbs = geom_ref.adjacency.neighbors_of(v as u32);
                    if nbs.len() < 3 {
                        continue;
                    }
                    let (mut wx, mut wy, mut wz, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for &nb in nbs {
                        let nu = nb as usize;
                        if nu >= vc {
                            continue;
                        }
                        let ex = geom_ref.px[nu] - geom_ref.px[v];
                        let ey = geom_ref.py[nu] - geom_ref.py[v];
                        let ez = geom_ref.pz[nu] - geom_ref.pz[v];
                        let el = (ex * ex + ey * ey + ez * ez).sqrt().max(1e-6);
                        let align = ((ex * sd[0] + ey * sd[1] + ez * sd[2]) / el).abs();
                        let wt = 0.25 + align;
                        wx += geom_ref.px[nu] * wt;
                        wy += geom_ref.py[nu] * wt;
                        wz += geom_ref.pz[nu] * wt;
                        wsum += wt;
                    }
                    if wsum <= 1e-8 {
                        continue;
                    }
                    let mx = wx / wsum - geom_ref.px[v];
                    let my = wy / wsum - geom_ref.py[v];
                    let mz = wz / wsum - geom_ref.pz[v];
                    let dot_n = mx * geom_ref.nx[v] + my * geom_ref.ny[v] + mz * geom_ref.nz[v];
                    let tx = mx - geom_ref.nx[v] * dot_n;
                    let ty = my - geom_ref.ny[v] * dot_n;
                    let tz = mz - geom_ref.nz[v] * dot_n;
                    out.push((v, [geom_ref.px[v] + tx * f, geom_ref.py[v] + ty * f, geom_ref.pz[v] + tz * f]));
                }
            }
        });

        let mut touched_leaves = Vec::with_capacity(n_leaves);
        let mut dirty_ranges = Vec::with_capacity(n_leaves);
        let mut dirty_boundary_verts = Vec::new();
        let flags = crate::dirty::DirtyFlags::POSITIONS
            .union(crate::dirty::DirtyFlags::NORMALS)
            .union(crate::dirty::DirtyFlags::RENDER_PACKED);
        let mut moved = 0u32;
        for (idx, updates) in leaf_updates.into_iter().enumerate() {
            if updates.is_empty() {
                continue;
            }
            let li = hit_leaves[idx];
            let leaf = pbvh.leaves[li as usize];
            moved += updates.len() as u32;
            for (v, p) in updates {
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            touched_leaves.push(li);
            dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
            dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
        }
        if moved > 0 {
            let mut leaf_aabbs = vec![crate::geometry::Aabb::EMPTY; touched_leaves.len()];
            let bb_p = leaf_aabbs.as_mut_ptr() as usize;
            let g_ref: &GeometryStore = &*geom;
            let pbvh_ref: &Pbvh = &*pbvh;
            let tl_ref = touched_leaves.as_slice();
            let compute_aabbs = |beg: usize, end: usize| unsafe {
                let bbp = bb_p as *mut crate::geometry::Aabb;
                for i in beg..end {
                    let li = tl_ref[i];
                    let leaf = pbvh_ref.leaves[li as usize];
                    let s = leaf.vert_start as usize;
                    let e = s.saturating_add(leaf.vert_count as usize).min(vc);
                    let mut aabb = crate::geometry::Aabb::EMPTY;
                    for v in s..e {
                        aabb.expand_point([g_ref.px[v], g_ref.py[v], g_ref.pz[v]]);
                    }
                    for &bv in pbvh_ref.leaf_boundary_verts_slice(li as usize) {
                        let bi = bv as usize;
                        if bi < vc {
                            aabb.expand_point([g_ref.px[bi], g_ref.py[bi], g_ref.pz[bi]]);
                        }
                    }
                    *bbp.add(i) = aabb;
                }
            };
            if touched_leaves.len() >= 4 {
                parallel_for(touched_leaves.len(), 2, compute_aabbs);
            } else {
                compute_aabbs(0, touched_leaves.len());
            }
            for (i, &li) in touched_leaves.iter().enumerate() {
                dirty_boundary_verts.extend_from_slice(pbvh.leaf_boundary_verts_slice(li as usize));
                pbvh.set_leaf_aabb(li as usize, leaf_aabbs[i]);
            }
            pbvh.refit_leaves(&touched_leaves);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = crate::dirty::DirtyFlags::NORMALS.union(crate::dirty::DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
        return moved;
    }

    let old_px = geom.px.clone();
    let old_py = geom.py.clone();
    let old_pz = geom.pz.clone();
    let clamped_strength = strength.clamp(0.0, 1.0);
    let inv_radius = 1.0 / radius;
    let moved_atomic = AtomicU32::new(0);
    let px_p = geom.px.as_mut_ptr() as usize;
    let py_p = geom.py.as_mut_ptr() as usize;
    let pz_p = geom.pz.as_mut_ptr() as usize;
    let nx_r = &geom.nx;
    let ny_r = &geom.ny;
    let nz_r = &geom.nz;
    let adj_r = &geom.adjacency;
    let old_px_r = &old_px;
    let old_py_r = &old_py;
    let old_pz_r = &old_pz;

    parallel_for(vc, 2048, |beg, end| unsafe {
        let px_out = px_p as *mut f32;
        let py_out = py_p as *mut f32;
        let pz_out = pz_p as *mut f32;
        let mut local_moved = 0u32;
        for v in beg..end {
            let dx = old_px_r[v] - center[0];
            let dy = old_py_r[v] - center[1];
            let dz = old_pz_r[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > r2 {
                continue;
            }
            let t = (1.0 - d2.sqrt() * inv_radius).clamp(0.0, 1.0);
            let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
            let f = t * t * (3.0 - 2.0 * t) * clamped_strength * (1.0 - m);
            if f <= 0.0 {
                continue;
            }
            let nbs = adj_r.neighbors_of(v as u32);
            if nbs.len() < 3 {
                continue;
            }
            let (mut wx, mut wy, mut wz, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &nb in nbs {
                let nu = nb as usize;
                let ex = old_px_r[nu] - old_px_r[v];
                let ey = old_py_r[nu] - old_py_r[v];
                let ez = old_pz_r[nu] - old_pz_r[v];
                let el = (ex * ex + ey * ey + ez * ez).sqrt().max(1e-6);
                let align = ((ex * sd[0] + ey * sd[1] + ez * sd[2]) / el).abs();
                let wt = 0.25 + align;
                wx += old_px_r[nu] * wt;
                wy += old_py_r[nu] * wt;
                wz += old_pz_r[nu] * wt;
                wsum += wt;
            }
            let mx = wx / wsum - old_px_r[v];
            let my = wy / wsum - old_py_r[v];
            let mz = wz / wsum - old_pz_r[v];
            let dot_n = mx * nx_r[v] + my * ny_r[v] + mz * nz_r[v];
            let tx = mx - nx_r[v] * dot_n;
            let ty = my - ny_r[v] * dot_n;
            let tz = mz - nz_r[v] * dot_n;

            *px_out.add(v) += tx * f;
            *py_out.add(v) += ty * f;
            *pz_out.add(v) += tz * f;
            local_moved += 1;
        }
        if local_moved > 0 {
            moved_atomic.fetch_add(local_moved, Ordering::Relaxed);
        }
    });
    let moved = moved_atomic.load(Ordering::Relaxed);
    if moved > 0 {
        geom.recompute_normals_full();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    moved
}

/// **Curve Stroke Sampler**: evaluates a Catmull-Rom spline through `control_points` at `spacing` intervals!
pub fn sample_curve_stroke(control_points: &[[f32; 3]], spacing: f32) -> Vec<[f32; 3]> {
    let n = control_points.len();
    if n < 2 || spacing <= 1e-5 {
        return control_points.to_vec();
    }
    let mut out = Vec::new();
    for i in 0..(n - 1) {
        let p0 = control_points[i.saturating_sub(1)];
        let p1 = control_points[i];
        let p2 = control_points[i + 1];
        let p3 = control_points[(i + 2).min(n - 1)];
        let seg_len = ((p2[0] - p1[0]).powi(2) + (p2[1] - p1[1]).powi(2) + (p2[2] - p1[2]).powi(2)).sqrt();
        let steps = ((seg_len / spacing).ceil() as usize).clamp(1, 256);
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut pt = [0.0f32; 3];
            for k in 0..3 {
                pt[k] = 0.5
                    * ((2.0 * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3);
            }
            out.push(pt);
        }
    }
    if let Some(&last) = control_points.last() {
        out.push(last);
    }
    out
}

/// **Mesh Diagnostics / 3D-Print Manifold Audit** (built straight into the kernel!).
#[derive(Debug, Clone, Copy, Default)]
pub struct MeshAudit {
    pub vertex_count: u32,
    pub tri_count: u32,
    pub boundary_edges: u32,
    pub non_manifold_edges: u32,
    pub degenerate_tris: u32,
    pub is_watertight: bool,
    pub surface_area: f32,
    pub signed_volume: f32,
}

pub fn audit_mesh(geom: &GeometryStore) -> MeshAudit {
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if tc == 0 {
        return MeshAudit {
            vertex_count: vc as u32,
            tri_count: 0,
            boundary_edges: 0,
            non_manifold_edges: 0,
            degenerate_tris: 0,
            is_watertight: false,
            surface_area: 0.0,
            signed_volume: 0.0,
        };
    }

    // Flat open-addressed u64 edge frequency table (zero SipHash overhead).
    let cap = (tc * 4).next_power_of_two().max(64);
    let mask = cap - 1;
    let shift = 64 - cap.trailing_zeros();
    let mut edge_keys = vec![u64::MAX; cap];
    let mut edge_counts = vec![0u32; cap];
    let mut area = 0.0f64;
    let mut vol6 = 0.0f64;
    let mut degen = 0u32;

    for t in 0..tc {
        let tb = t * 3;
        let a = geom.tri_indices[tb];
        let b = geom.tri_indices[tb + 1];
        let c = geom.tri_indices[tb + 2];
        if (a as usize) >= vc || (b as usize) >= vc || (c as usize) >= vc {
            degen += 1;
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            let key = ((lo as u64) << 32) | (hi as u64);
            let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
            loop {
                if edge_keys[slot] == u64::MAX {
                    edge_keys[slot] = key;
                    edge_counts[slot] = 1;
                    break;
                }
                if edge_keys[slot] == key {
                    edge_counts[slot] = edge_counts[slot].saturating_add(1);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        let pa = [geom.px[a as usize], geom.py[a as usize], geom.pz[a as usize]];
        let pb = [geom.px[b as usize], geom.py[b as usize], geom.pz[b as usize]];
        let pc = [geom.px[c as usize], geom.py[c as usize], geom.pz[c as usize]];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let a_tri = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        if a_tri < 1e-10 {
            degen += 1;
        }
        area += a_tri as f64;
        let bc = [pb[1] * pc[2] - pb[2] * pc[1], pb[2] * pc[0] - pb[0] * pc[2], pb[0] * pc[1] - pb[1] * pc[0]];
        vol6 += (pa[0] * bc[0] + pa[1] * bc[1] + pa[2] * bc[2]) as f64;
    }

    let mut boundary = 0u32;
    let mut non_manifold = 0u32;
    for &cnt in &edge_counts {
        if cnt == 1 {
            boundary += 1;
        } else if cnt > 2 {
            non_manifold += 1;
        }
    }

    MeshAudit {
        vertex_count: vc as u32,
        tri_count: tc as u32,
        boundary_edges: boundary,
        non_manifold_edges: non_manifold,
        degenerate_tris: degen,
        is_watertight: boundary == 0 && non_manifold == 0 && tc > 0,
        surface_area: area as f32,
        signed_volume: (vol6 / 6.0) as f32,
    }
}

/// **Cross-Topology Attribute Transfer** (transfers vertex colors, masks, UVs, or skin weights
/// from `source` onto `target` via spatial-hash nearest surface lookup!).
pub fn transfer_vertex_attribute(
    source_geom: &GeometryStore,
    source_attrs: &AttributeStore,
    target_geom: &GeometryStore,
    target_attrs: &mut AttributeStore,
    attr_name: &str,
) -> bool {
    let Some(src_col) = source_attrs.get(AttrDomain::Vertex, attr_name) else {
        return false;
    };
    let svc = source_geom.vertex_count();
    let tvc = target_geom.vertex_count();
    if svc == 0 || tvc == 0 {
        return false;
    }

    // Exact O((tvc + svc) log svc) parallel nearest-vertex mapping via balanced 3D KD-tree.
    let tree = crate::weight_paint::VertexKdTree::build(source_geom);
    let mut nearest = vec![0u32; tvc];
    let n_p = nearest.as_mut_ptr() as usize;
    parallel_for(tvc, 256, |beg, end| unsafe {
        let out = n_p as *mut u32;
        for tv in beg..end {
            let p = [target_geom.px[tv], target_geom.py[tv], target_geom.pz[tv]];
            *out.add(tv) = tree.nearest(p) as u32;
        }
    });

    let new_col = match src_col {
        AttrColumn::F32(v) => AttrColumn::F32(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::Vec2(v) => AttrColumn::Vec2(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::Vec3(v) => AttrColumn::Vec3(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::Vec4(v) => AttrColumn::Vec4(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::U32(v) => AttrColumn::U32(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::I32(v) => AttrColumn::I32(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::U8(v) => AttrColumn::U8(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::U16x4(v) => AttrColumn::U16x4(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
        AttrColumn::U64(v) => AttrColumn::U64(nearest.iter().map(|&i| v.get(i as usize).copied().unwrap_or_default()).collect()),
    };
    target_attrs.columns.insert((AttrDomain::Vertex, attr_name.to_string()), new_col);
    true
}

#[cfg(test)]
mod transfer_tests {
    use super::*;
    use crate::attr::semantic;
    use crate::primitives;

    #[test]
    fn transfer_vertex_attribute_kdtree_matches_bruteforce_at_far_offset() {
        let mut src = primitives::make_icosphere(1.0, 2);
        let svc = src.geom.vertex_count();
        let src_vals: Vec<f32> = (0..svc).map(|i| (i as f32) * 0.125 + 1.0).collect();
        src.attrs.set_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrColumn::F32(src_vals.clone()));

        let mut dst = primitives::make_icosphere(1.0, 1);
        for v in 0..dst.geom.vertex_count() {
            dst.geom.px[v] += 15.0;
            dst.geom.py[v] -= 8.0;
        }
        assert!(transfer_vertex_attribute(&src.geom, &src.attrs, &dst.geom, &mut dst.attrs, semantic::SCULPT_MASK));
        let got = dst.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).expect("transferred mask");
        assert_eq!(got.len(), dst.geom.vertex_count());
        for tv in 0..dst.geom.vertex_count() {
            let p = [dst.geom.px[tv], dst.geom.py[tv], dst.geom.pz[tv]];
            let mut best = 0usize;
            let mut bd2 = f32::INFINITY;
            for sv in 0..svc {
                let d2 = (src.geom.px[sv] - p[0]).powi(2)
                    + (src.geom.py[sv] - p[1]).powi(2)
                    + (src.geom.pz[sv] - p[2]).powi(2);
                if d2 < bd2 {
                    bd2 = d2;
                    best = sv;
                }
            }
            assert!((got[tv] - src_vals[best]).abs() < 1e-6);
        }
    }
}
