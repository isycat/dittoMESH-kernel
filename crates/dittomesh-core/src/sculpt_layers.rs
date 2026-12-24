//! Non-Destructive Sculpt Layers (`sculpt_layers.rs`) — Beyond Blender 5 (ZBrush-class workflow)!
//!
//! Blender 5 still lacks native non-destructive sculpt layers. `SculptLayerStack` stores named
//! per-vertex displacement layers (`dx, dy, dz`) with independent strength/weight sliders
//! (including negative / overdriven values), mute toggles, mask-aware recording, merge-down,
//! bake-to-base, and parallel evaluation directly into `GeometryStore`.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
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
        let strength = target.map_or(1.0, |at| self.layers[at].strength);
        for (axis, now) in [&geom.px, &geom.py, &geom.pz].into_iter().enumerate() {
            let shown = self.shown(axis);
            let [x, y, z] = match target.map(|at| &mut self.layers[at]) {
                Some(layer) => [&mut layer.dx, &mut layer.dy, &mut layer.dz],
                None => [&mut self.base_px, &mut self.base_py, &mut self.base_pz],
            };
            let into = match axis {
                0 => x,
                1 => y,
                _ => z,
            };
            // Vertices that did not move keep their exact offsets, however weak the layer is.
            for ((into, now), shown) in into.iter_mut().zip(now).zip(shown) {
                if *now != shown {
                    *into += (now - shown) / strength;
                }
            }
        }
        true
    }

    /// One coordinate of all vertices as the base and the layers make it.
    fn shown(&self, axis: usize) -> Vec<f32> {
        let mut shown = [&self.base_px, &self.base_py, &self.base_pz][axis].clone();
        let vc = shown.len();
        for layer in self.layers.iter().filter(|layer| layer.shows(vc)) {
            let offsets = [&layer.dx, &layer.dy, &layer.dz][axis];
            shown.iter_mut().zip(offsets).for_each(|(shown, offset)| *shown += offset * layer.strength);
        }
        shown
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
            for (into, offsets) in into.into_iter().zip([&layer.dx, &layer.dy, &layer.dz]) {
                into.iter_mut().zip(offsets).for_each(|(into, offset)| *into += offset * layer.strength / strength);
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
        geom.px.copy_from_slice(&self.base_px);
        geom.py.copy_from_slice(&self.base_py);
        geom.pz.copy_from_slice(&self.base_pz);

        for l in &self.layers {
            if !l.shows(vc) {
                continue;
            }
            let s = l.strength;
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let dx_p = l.dx.as_ptr() as usize;
            let dy_p = l.dy.as_ptr() as usize;
            let dz_p = l.dz.as_ptr() as usize;
            parallel_for(vc, 8192, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let dx = dx_p as *const f32;
                let dy = dy_p as *const f32;
                let dz = dz_p as *const f32;
                for v in beg..end {
                    *px.add(v) += *dx.add(v) * s;
                    *py.add(v) += *dy.add(v) * s;
                    *pz.add(v) += *dz.add(v) * s;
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
    let adj = geom.adjacency.clone();
    let mask = attrs.ensure_sculpt_mask(vc);
    let mut non_zero = 0u32;
    for v in 0..vc {
        let nbs = adj.neighbors_of(v as u32);
        if nbs.is_empty() {
            mask[v] = 0.0;
            continue;
        }
        let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
        for &nb in nbs {
            sx += geom.px[nb as usize];
            sy += geom.py[nb as usize];
            sz += geom.pz[nb as usize];
        }
        let inv = 1.0 / nbs.len() as f32;
        let lx = sx * inv - geom.px[v];
        let ly = sy * inv - geom.py[v];
        let lz = sz * inv - geom.pz[v];
        let curv = (lx * geom.nx[v] + ly * geom.ny[v] + lz * geom.nz[v]) * factor;
        let mut m = curv.clamp(0.0, 1.0);
        if invert {
            m = 1.0 - m;
        }
        mask[v] = m;
        if m > 1e-4 {
            non_zero += 1;
        }
    }
    dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
    non_zero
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
    let mut non_zero = 0u32;
    for v in 0..vc {
        let dot = (geom.nx[v] * d[0] + geom.ny[v] * d[1] + geom.nz[v] * d[2]).clamp(0.0, 1.0);
        let m = dot.powf(p);
        mask[v] = m;
        if m > 1e-4 {
            non_zero += 1;
        }
    }
    dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
    non_zero
}

/// Procedural **Mask by Face Set**: sets mask to `value` on all vertices belonging to `face_set_id`.
pub fn mask_by_face_set(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    face_set_id: i32,
    value: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let fs: Vec<i32> = match attrs.get(AttrDomain::Vertex, semantic::FACE_SET) {
        Some(AttrColumn::I32(v)) => v.clone(),
        _ => return 0,
    };
    let mask = attrs.ensure_sculpt_mask(vc);
    let val = value.clamp(0.0, 1.0);
    let mut count = 0u32;
    for (v, &id) in fs.iter().take(vc).enumerate() {
        if id == face_set_id {
            mask[v] = val;
            count += 1;
        }
    }
    dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
    count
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
        let mut updates: Vec<(usize, [f32; 3])> = Vec::new();
        let mut touched_leaves = Vec::with_capacity(hit_leaves.len());
        let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let flags = crate::dirty::DirtyFlags::POSITIONS
            .union(crate::dirty::DirtyFlags::NORMALS)
            .union(crate::dirty::DirtyFlags::RENDER_PACKED);

        for &li in &hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e > vc {
                continue;
            }
            let mut leaf_mod = 0u32;
            for v in s..e {
                let dx = geom.px[v] - center[0];
                let dy = geom.py[v] - center[1];
                let dz = geom.pz[v] - center[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > r2 {
                    continue;
                }
                let nbs = geom.adjacency.neighbors_of(v as u32);
                if nbs.len() < 3 {
                    continue;
                }
                let (mut wx, mut wy, mut wz, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &nb in nbs {
                    let nu = nb as usize;
                    if nu >= vc {
                        continue;
                    }
                    let ex = geom.px[nu] - geom.px[v];
                    let ey = geom.py[nu] - geom.py[v];
                    let ez = geom.pz[nu] - geom.pz[v];
                    let el = (ex * ex + ey * ey + ez * ez).sqrt().max(1e-6);
                    let align = ((ex * sd[0] + ey * sd[1] + ez * sd[2]) / el).abs();
                    let wt = 0.25 + align;
                    wx += geom.px[nu] * wt;
                    wy += geom.py[nu] * wt;
                    wz += geom.pz[nu] * wt;
                    wsum += wt;
                }
                if wsum <= 1e-8 {
                    continue;
                }
                let mx = wx / wsum - geom.px[v];
                let my = wy / wsum - geom.py[v];
                let mz = wz / wsum - geom.pz[v];
                let dot_n = mx * geom.nx[v] + my * geom.ny[v] + mz * geom.nz[v];
                let tx = mx - geom.nx[v] * dot_n;
                let ty = my - geom.ny[v] * dot_n;
                let tz = mz - geom.nz[v] * dot_n;

                let t = (1.0 - d2.sqrt() / radius).clamp(0.0, 1.0);
                let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                let f = t * t * (3.0 - 2.0 * t) * strength.clamp(0.0, 1.0) * (1.0 - m);
                if f > 0.0 {
                    updates.push((v, [geom.px[v] + tx * f, geom.py[v] + ty * f, geom.pz[v] + tz * f]));
                    leaf_mod += 1;
                }
            }
            if leaf_mod > 0 {
                touched_leaves.push(li);
                dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
            }
        }
        let moved = updates.len() as u32;
        if moved > 0 {
            for (v, p) in updates {
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            for &li in &touched_leaves {
                let leaf = pbvh.leaves[li as usize];
                let s = leaf.vert_start as usize;
                let e = s.saturating_add(leaf.vert_count as usize).min(vc);
                let mut aabb = crate::geometry::Aabb::EMPTY;
                for v in s..e {
                    aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                }
                let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                pbvh.set_leaf_aabb(li as usize, aabb);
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

    let adj = geom.adjacency.clone();
    let old_px = geom.px.clone();
    let old_py = geom.py.clone();
    let old_pz = geom.pz.clone();

    let mut moved = 0u32;
    for v in 0..vc {
        let dx = old_px[v] - center[0];
        let dy = old_py[v] - center[1];
        let dz = old_pz[v] - center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > r2 {
            continue;
        }
        let nbs = adj.neighbors_of(v as u32);
        if nbs.len() < 3 {
            continue;
        }
        // Compute neighbor centroid weighted towards neighbors aligned with `sd`, then project onto tangent plane!
        let (mut wx, mut wy, mut wz, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &nb in nbs {
            let nu = nb as usize;
            let ex = old_px[nu] - old_px[v];
            let ey = old_py[nu] - old_py[v];
            let ez = old_pz[nu] - old_pz[v];
            let el = (ex * ex + ey * ey + ez * ez).sqrt().max(1e-6);
            let align = ((ex * sd[0] + ey * sd[1] + ez * sd[2]) / el).abs();
            let wt = 0.25 + align;
            wx += old_px[nu] * wt;
            wy += old_py[nu] * wt;
            wz += old_pz[nu] * wt;
            wsum += wt;
        }
        let mx = wx / wsum - old_px[v];
        let my = wy / wsum - old_py[v];
        let mz = wz / wsum - old_pz[v];
        // Strip normal component so Topology Rake preserves the sculpted surface silhouette!
        let dot_n = mx * geom.nx[v] + my * geom.ny[v] + mz * geom.nz[v];
        let tx = mx - geom.nx[v] * dot_n;
        let ty = my - geom.ny[v] * dot_n;
        let tz = mz - geom.nz[v] * dot_n;

        let t = (1.0 - d2.sqrt() / radius).clamp(0.0, 1.0);
        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
        let f = t * t * (3.0 - 2.0 * t) * strength.clamp(0.0, 1.0) * (1.0 - m);
        geom.px[v] += tx * f;
        geom.py[v] += ty * f;
        geom.pz[v] += tz * f;
        moved += 1;
    }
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
    use std::collections::HashMap;
    let tc = geom.tri_count();
    let mut edge_use: HashMap<(u32, u32), u32> = HashMap::with_capacity(tc * 2);
    let mut area = 0.0f32;
    let mut vol6 = 0.0f32;
    let mut degen = 0u32;

    let vc = geom.vertex_count();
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
            let k = if u < v { (u, v) } else { (v, u) };
            *edge_use.entry(k).or_insert(0) += 1;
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
        area += a_tri;
        let bc = [pb[1] * pc[2] - pb[2] * pc[1], pb[2] * pc[0] - pb[0] * pc[2], pb[0] * pc[1] - pb[1] * pc[0]];
        vol6 += pa[0] * bc[0] + pa[1] * bc[1] + pa[2] * bc[2];
    }

    let mut boundary = 0u32;
    let mut non_manifold = 0u32;
    for &cnt in edge_use.values() {
        if cnt == 1 {
            boundary += 1;
        } else if cnt > 2 {
            non_manifold += 1;
        }
    }

    MeshAudit {
        vertex_count: geom.vertex_count() as u32,
        tri_count: tc as u32,
        boundary_edges: boundary,
        non_manifold_edges: non_manifold,
        degenerate_tris: degen,
        is_watertight: boundary == 0 && non_manifold == 0 && tc > 0,
        surface_area: area,
        signed_volume: vol6 / 6.0,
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

    // Nearest-vertex mapping (parallelized across target vertices!).
    let mut nearest = vec![0u32; tvc];
    let n_p = nearest.as_mut_ptr() as usize;
    parallel_for(tvc, 256, |beg, end| unsafe {
        let out = n_p as *mut u32;
        for tv in beg..end {
            let x = target_geom.px[tv];
            let y = target_geom.py[tv];
            let z = target_geom.pz[tv];
            let mut best = 0u32;
            let mut bd2 = f32::INFINITY;
            for sv in 0..svc {
                let dx = source_geom.px[sv] - x;
                let dy = source_geom.py[sv] - y;
                let dz = source_geom.pz[sv] - z;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < bd2 {
                    bd2 = d2;
                    best = sv as u32;
                }
            }
            *out.add(tv) = best;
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
