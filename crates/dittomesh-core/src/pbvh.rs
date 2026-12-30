//! Spatially sorted PBVH (Partitioned Bounding Volume Hierarchy) for lock-free multi-threaded SIMD sculpting and O(log N) raycasting.
//!
//! Key architectural advantages over Blender's PBVH:
//! - Vertices are spatially sorted along a 30-bit space-filling curve (Hilbert, or Morton with the
//!   thorough dyntopo refine) using an O(N) 3-pass radix sort,
//!   so every PBVH leaf is a 100% contiguous slice `[vert_start .. vert_start + vert_count)` in SoA memory.
//! - Leaf AABBs are stored in SoA arrays (`min_x/y/z`, `max_x/y/z`) and culled 8-wide in Zig AVX2/SIMD,
//!   fronted by a flat binary BVH hierarchy for O(log N) culling on multi-million-vertex meshes.
//! - Disjoint leaf vertex ranges enable completely lock-free parallel brush evaluation across CPU cores
//!   and direct O(dirty) GPU dirty-range streaming without per-vertex indirection.

use std::collections::BinaryHeap;

use crate::det_hash::{DetHashMap as HashMap, DetHashSet as HashSet, det_set_with_capacity};

use crate::attr::AttributeStore;
use crate::geometry::{Aabb, GeometryStore};
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;
use crate::zig_ffi::{
    ZIG_NO_HIT, dm_zig_compute_aabb_range, dm_zig_ray_aabb_cull, dm_zig_ray_tris_subset,
    dm_zig_sphere_aabb_cull,
};

/// Target vertex count per PBVH leaf (512 * 4B = 2KB per SoA axis -> 6KB xyz fits hot in L1 cache).
pub const DEFAULT_LEAF_SIZE: u32 = 512;

#[derive(Debug, Clone, Copy)]
pub struct PbvhLeaf {
    pub vert_start: u32,
    pub vert_count: u32,
    pub tri_offset: u32,
    pub tri_count: u32,
}

const LEAF_FLAG: u32 = 0x8000_0000;

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: Aabb,
    /// Internal: left child node index. Leaf cluster: first leaf index in `leaves`.
    left: u32,
    /// If `LEAF_FLAG` bit is set: leaf cluster with `right_or_count & !LEAF_FLAG` consecutive leaves.
    /// Otherwise: right child node index.
    right_or_count: u32,
}

impl BvhNode {
    #[inline]
    fn is_leaf(self) -> bool {
        (self.right_or_count & LEAF_FLAG) != 0
    }
    #[inline]
    fn leaf_count(self) -> u32 {
        self.right_or_count & !LEAF_FLAG
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    pub t: f32,
    pub tri_index: u32,
    pub face_index: u32,
    pub u: f32,
    pub v: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

#[derive(Debug, Clone, Default)]
pub struct Pbvh {
    pub leaves: Vec<PbvhLeaf>,
    /// SoA leaf AABBs for 8-wide SIMD culling in Zig.
    pub leaf_min_x: Vec<f32>,
    pub leaf_min_y: Vec<f32>,
    pub leaf_min_z: Vec<f32>,
    pub leaf_max_x: Vec<f32>,
    pub leaf_max_y: Vec<f32>,
    pub leaf_max_z: Vec<f32>,
    /// Flat per-leaf incident triangle list for exact raycasting and localized normal updates.
    pub leaf_tris: Vec<u32>,
    /// Precomputed 1-ring exterior boundary vertices per leaf (O(perimeter) normal updates across PBVH borders!).
    pub leaf_boundary_verts: Vec<u32>,
    pub leaf_boundary_offsets: Vec<u32>,
    /// Sparse O(k) per-leaf overrides populated by incremental Dyntopo patches (empty on clean builds).
    leaf_tris_override: HashMap<u32, Vec<u32>>,
    leaf_boundary_override: HashMap<u32, Vec<u32>>,
    /// Flat binary hierarchy built over contiguous leaf ranges (speeds up culling when leaf_count > 64).
    nodes: Vec<BvhNode>,
    /// Parent node index for each node in `nodes` (`u32::MAX` for root) for O(k log L) incremental refit.
    node_parent: Vec<u32>,
    /// Maps each leaf index to its owning leaf-cluster node in `nodes`.
    leaf_to_node: Vec<u32>,
    /// Reusable scratch max-heap for zero-alloc incremental `refit_leaves`.
    refit_heap: BinaryHeap<u32>,
    /// Number of BVH nodes visited by the most recent refit (for O(k log L) scale assertions).
    pub last_refit_nodes: usize,
    pub valid: bool,
    pub leaf_size: u32,
    /// Dyntopo steps patched in since [`Pbvh::sort_leaves_by_position`] last ran.
    patches_since_sort: u32,
    /// Where each vertex went in the sort at hand, `u32::MAX` for the rest. Kept between sorts so
    /// that a sort costs what it moves and not the size of the mesh.
    sort_scratch: Vec<u32>,
    /// Reusable all-zero vertex bitset scratch (`u64` words) for O(k) dyntopo patching and local sorts.
    seen_scratch: Vec<u64>,
    /// Reusable all-zero triangle bitset scratch (`u64` words) for O(k) dyntopo patching and local sorts.
    tri_scratch: Vec<u64>,
    /// Reusable `u32::MAX`-filled leaf-index scratch for O(k) local sorts.
    leaf_place_scratch: Vec<u32>,
    /// How often [`Pbvh::sort_leaves_by_position`] moved vertices, for tests and measurements.
    pub position_sorts: u32,
}

/// Dyntopo steps between two sorts of the vertices under the brush. A sort that does not help,
/// because the leaves there are large for another reason, then costs a fraction of a step.
const STEPS_BETWEEN_POSITION_SORTS: u32 = 8;

impl Pbvh {
    pub fn new() -> Self {
        Self {
            leaf_size: DEFAULT_LEAF_SIZE,
            ..Self::default()
        }
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    #[inline]
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    #[inline]
    pub fn is_consistent_with(&self, geom: &GeometryStore) -> bool {
        let lc = self.leaves.len();
        let vc = geom.vertex_count();
        if !self.valid
            || self.leaf_min_x.len() != lc
            || self.leaf_min_y.len() != lc
            || self.leaf_min_z.len() != lc
            || self.leaf_max_x.len() != lc
            || self.leaf_max_y.len() != lc
            || self.leaf_max_z.len() != lc
            || geom.py.len() != vc
            || geom.pz.len() != vc
            || geom.nx.len() != vc
            || geom.ny.len() != vc
            || geom.nz.len() != vc
        {
            return false;
        }
        if let Some(last) = self.leaves.last() {
            let end = (last.vert_start as usize).saturating_add(last.vert_count as usize);
            end <= vc
        } else {
            vc == 0
        }
    }

    #[inline]
    pub fn root_aabb(&self) -> Option<Aabb> {
        self.nodes.first().map(|n| n.aabb)
    }

    #[inline]
    pub fn leaf_aabb(&self, leaf_idx: usize) -> Aabb {
        if leaf_idx >= self.leaf_min_x.len()
            || leaf_idx >= self.leaf_min_y.len()
            || leaf_idx >= self.leaf_min_z.len()
            || leaf_idx >= self.leaf_max_x.len()
            || leaf_idx >= self.leaf_max_y.len()
            || leaf_idx >= self.leaf_max_z.len()
        {
            return Aabb::EMPTY;
        }
        Aabb {
            min: [
                self.leaf_min_x[leaf_idx],
                self.leaf_min_y[leaf_idx],
                self.leaf_min_z[leaf_idx],
            ],
            max: [
                self.leaf_max_x[leaf_idx],
                self.leaf_max_y[leaf_idx],
                self.leaf_max_z[leaf_idx],
            ],
        }
    }

    #[inline]
    pub fn set_leaf_aabb(&mut self, leaf_idx: usize, aabb: Aabb) {
        if leaf_idx >= self.leaf_min_x.len()
            || !aabb.min.iter().all(|v| v.is_finite())
            || !aabb.max.iter().all(|v| v.is_finite())
        {
            return;
        }
        self.leaf_min_x[leaf_idx] = aabb.min[0];
        self.leaf_min_y[leaf_idx] = aabb.min[1];
        self.leaf_min_z[leaf_idx] = aabb.min[2];
        self.leaf_max_x[leaf_idx] = aabb.max[0];
        self.leaf_max_y[leaf_idx] = aabb.max[1];
        self.leaf_max_z[leaf_idx] = aabb.max[2];
    }

    #[inline]
    pub fn leaf_tris_slice(&self, leaf_idx: usize) -> &[u32] {
        if !self.leaf_tris_override.is_empty() {
            if let Some(ov) = self.leaf_tris_override.get(&(leaf_idx as u32)) {
                return ov.as_slice();
            }
        }
        let Some(&leaf) = self.leaves.get(leaf_idx) else {
            return &[];
        };
        let s = leaf.tri_offset as usize;
        let e = s.saturating_add(leaf.tri_count as usize);
        if e > self.leaf_tris.len() {
            return &[];
        }
        &self.leaf_tris[s..e]
    }

    #[inline]
    pub fn leaf_boundary_verts_slice(&self, leaf_idx: usize) -> &[u32] {
        if !self.leaf_boundary_override.is_empty() {
            if let Some(ov) = self.leaf_boundary_override.get(&(leaf_idx as u32)) {
                return ov.as_slice();
            }
        }
        if leaf_idx + 1 >= self.leaf_boundary_offsets.len() {
            return &[];
        }
        let s = self.leaf_boundary_offsets[leaf_idx] as usize;
        let e = self.leaf_boundary_offsets[leaf_idx + 1] as usize;
        if s > e || e > self.leaf_boundary_verts.len() {
            return &[];
        }
        &self.leaf_boundary_verts[s..e]
    }

    /// Rebuilds the PBVH with optional O(N) spatial vertex reordering along a space-filling curve so each leaf is
    /// cache-contiguous in SoA memory.
    pub fn build(
        &mut self,
        geom: &mut GeometryStore,
        topo: Option<&mut HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        morton_reorder: bool,
    ) {
        let n = geom.vertex_count();
        self.leaves.clear();
        self.leaf_min_x.clear();
        self.leaf_min_y.clear();
        self.leaf_min_z.clear();
        self.leaf_max_x.clear();
        self.leaf_max_y.clear();
        self.leaf_max_z.clear();
        self.leaf_tris.clear();
        self.leaf_boundary_verts.clear();
        self.leaf_boundary_offsets.clear();
        self.leaf_tris_override.clear();
        self.leaf_boundary_override.clear();
        self.nodes.clear();
        self.node_parent.clear();
        self.leaf_to_node.clear();
        self.seen_scratch.clear();
        self.tri_scratch.clear();
        self.leaf_place_scratch.clear();
        self.last_refit_nodes = 0;

        if n == 0 {
            self.valid = true;
            return;
        }

        let global_aabb = geom.recompute_aabb();
        let leaf_size = self.leaf_size.max(64) as usize;

        if morton_reorder && n > leaf_size {
            let (new_to_old, old_to_new) = compute_spatial_permutation(geom, global_aabb);
            geom.permute_vertices(&new_to_old, &old_to_new);
            attrs.permute_vertices(&new_to_old);
            if let Some(t) = topo {
                t.permute_vertices(&old_to_new);
            }
        }

        let leaf_count = n.div_ceil(leaf_size);
        for buf in [
            &mut self.leaf_min_x,
            &mut self.leaf_min_y,
            &mut self.leaf_min_z,
            &mut self.leaf_max_x,
            &mut self.leaf_max_y,
            &mut self.leaf_max_z,
        ] {
            buf.reserve(leaf_count);
            // SAFETY: `f32` is `Copy` and every index `0..leaf_count` is written below before read.
            unsafe { buf.set_len(leaf_count) };
        }

        // List each triangle in the leaf of each of its vertices, and for each leaf the vertices
        // of its triangles that lie in other leaves. The triangles are cut into one run per core.
        // A first pass counts what each run adds to each leaf's two lists, which says where in the
        // lists each run writes, and a second pass writes. A leaf's triangles come out in rising
        // order, as one pass over all triangles lists them.
        let tri_total = geom.tri_count();
        let tri_indices: &[u32] = &geom.tri_indices;
        let runs = if tri_total < (1 << 16) { 1 } else { std::thread::available_parallelism().map_or(1, std::num::NonZero::get).clamp(1, 16) };
        let per_run = tri_total.div_ceil(runs).max(1);
        let triangles_of = |run: usize| (run * per_run).min(tri_total)..((run + 1) * per_run).min(tri_total);
        // The leaf of a vertex. Leaves usually hold a power of two of vertices, and a shift costs
        // a fraction of the division.
        let shift = if leaf_size.is_power_of_two() { Some(leaf_size.trailing_zeros()) } else { None };
        let leaf_of = |v: u32| -> usize {
            match shift {
                Some(shift) => (v >> shift) as usize,
                None => v as usize / leaf_size,
            }
        };
        // The leaves of a triangle's corners, or nothing for a triangle that names a vertex past the end.
        let leaves_of = |t: usize| -> Option<([u32; 3], [usize; 3])> {
            let v = [tri_indices[t * 3], tri_indices[t * 3 + 1], tri_indices[t * 3 + 2]];
            if v.iter().any(|&v| v as usize >= n) {
                return None;
            }
            Some((v, [leaf_of(v[0]), leaf_of(v[1]), leaf_of(v[2])]))
        };
        // One row per run, one entry per leaf: first how many the run adds, then where it writes next.
        let mut tris_at = vec![0u32; runs * leaf_count];
        let mut outside_at = vec![0u32; runs * leaf_count];
        let (tris_at_p, outside_at_p) = (tris_at.as_mut_ptr() as usize, outside_at.as_mut_ptr() as usize);
        // SAFETY (for both passes): `parallel_for` hands out each run once, and a run touches only its own rows.
        let rows_of = |run: usize| unsafe {
            (
                std::slice::from_raw_parts_mut((tris_at_p as *mut u32).add(run * leaf_count), leaf_count),
                std::slice::from_raw_parts_mut((outside_at_p as *mut u32).add(run * leaf_count), leaf_count),
            )
        };
        parallel_for(runs, 1, |from, to| {
            for run in from..to {
                let (tris, outside) = rows_of(run);
                for t in triangles_of(run) {
                    let Some((_, [la, lb, lc])) = leaves_of(t) else { continue };
                    tris[la] += 1;
                    if la == lb && la == lc {
                        continue;
                    }
                    if lb != la {
                        tris[lb] += 1;
                    }
                    if lc != la && lc != lb {
                        tris[lc] += 1;
                    }
                    // Each corner is outside the leaf of each other corner that lies in another leaf.
                    for (l, other) in [(la, lb), (lb, la), (la, lc), (lc, la), (lb, lc), (lc, lb)] {
                        if l != other {
                            outside[l] += 1;
                        }
                    }
                }
            }
        });

        let mut tri_counts = vec![0u32; leaf_count];
        let mut offsets = vec![0u32; leaf_count + 1];
        let mut outside_offsets = vec![0u32; leaf_count + 1];
        for l in 0..leaf_count {
            let (mut tris_next, mut outside_next) = (offsets[l], outside_offsets[l]);
            for run in 0..runs {
                let at = run * leaf_count + l;
                let (tris, outside) = (tris_at[at], outside_at[at]);
                tris_at[at] = tris_next;
                outside_at[at] = outside_next;
                tris_next += tris;
                outside_next += outside;
            }
            tri_counts[l] = tris_next - offsets[l];
            offsets[l + 1] = tris_next;
            outside_offsets[l + 1] = outside_next;
        }
        let total_leaf_tris = offsets[leaf_count] as usize;
        self.leaf_tris.clear();
        self.leaf_tris.reserve(total_leaf_tris);
        // SAFETY: `u32` is `Copy` and every index `0..total_leaf_tris` is written in the parallel scatter below.
        unsafe { self.leaf_tris.set_len(total_leaf_tris) };
        let total_outside = outside_offsets[leaf_count] as usize;
        let mut outside_verts: Vec<u32> = Vec::with_capacity(total_outside);
        // SAFETY: `u32` is `Copy` and every index `0..total_outside` is written in the parallel scatter below.
        unsafe { outside_verts.set_len(total_outside) };
        let (lists_p, outside_p) = (self.leaf_tris.as_mut_ptr() as usize, outside_verts.as_mut_ptr() as usize);
        parallel_for(runs, 1, |from, to| {
            for run in from..to {
                let (tris_next, outside_next) = rows_of(run);
                for t in triangles_of(run) {
                    let Some(([va, vb, vc], [la, lb, lc])) = leaves_of(t) else { continue };
                    // SAFETY: the first pass set aside the places a run writes in each leaf's lists.
                    let mut list = |l: usize| unsafe {
                        *(lists_p as *mut u32).add(tris_next[l] as usize) = t as u32;
                        tris_next[l] += 1;
                    };
                    list(la);
                    if la == lb && la == lc {
                        continue;
                    }
                    if lb != la {
                        list(lb);
                    }
                    if lc != la && lc != lb {
                        list(lc);
                    }
                    for (l, other, vertex) in [(la, lb, vb), (lb, la, va), (la, lc, vc), (lc, la, va), (lb, lc, vc), (lc, lb, vb)] {
                        if l != other {
                            // SAFETY: as above.
                            unsafe { *(outside_p as *mut u32).add(outside_next[l] as usize) = vertex };
                            outside_next[l] += 1;
                        }
                    }
                }
            }
        });

        // Each leaf's outside vertices once each, in rising order: sculpt dabs update normals across
        // leaves from these in O(perimeter) instead of scanning every interior vertex.
        let mut outside_kept = vec![0u32; leaf_count];
        let kept_p = outside_kept.as_mut_ptr() as usize;
        let outside_offsets_ref: &[u32] = &outside_offsets;
        parallel_for(leaf_count, 16, |from, to| {
            for l in from..to {
                let (start, end) = (outside_offsets_ref[l] as usize, outside_offsets_ref[l + 1] as usize);
                // SAFETY: the lists of different leaves don't overlap, and each leaf is handed out once.
                let list = unsafe { std::slice::from_raw_parts_mut((outside_p as *mut u32).add(start), end - start) };
                list.sort_unstable();
                let mut kept = 0;
                for i in 0..list.len() {
                    if i == 0 || list[i] != list[kept - 1] {
                        list[kept] = list[i];
                        kept += 1;
                    }
                }
                // SAFETY: as above.
                unsafe { *(kept_p as *mut u32).add(l) = kept as u32 };
            }
        });
        self.leaf_boundary_verts.clear();
        self.leaf_boundary_offsets.clear();
        self.leaf_boundary_offsets.reserve(leaf_count + 1);
        self.leaf_boundary_offsets.push(0);
        for l in 0..leaf_count {
            let start = outside_offsets[l] as usize;
            self.leaf_boundary_verts.extend_from_slice(&outside_verts[start..start + outside_kept[l] as usize]);
            self.leaf_boundary_offsets.push(self.leaf_boundary_verts.len() as u32);
        }

        self.leaves.reserve(leaf_count);
        // SAFETY: `PbvhLeaf` is `Copy` and every index `0..leaf_count` is written in the parallel loop below.
        unsafe { self.leaves.set_len(leaf_count) };
        let leaves_p = self.leaves.as_mut_ptr() as usize;
        let min_xp = self.leaf_min_x.as_mut_ptr() as usize;
        let min_yp = self.leaf_min_y.as_mut_ptr() as usize;
        let min_zp = self.leaf_min_z.as_mut_ptr() as usize;
        let max_xp = self.leaf_max_x.as_mut_ptr() as usize;
        let max_yp = self.leaf_max_y.as_mut_ptr() as usize;
        let max_zp = self.leaf_max_z.as_mut_ptr() as usize;
        let px_p = geom.px.as_ptr() as usize;
        let py_p = geom.py.as_ptr() as usize;
        let pz_p = geom.pz.as_ptr() as usize;
        let bnd_v_p = self.leaf_boundary_verts.as_ptr() as usize;
        let bnd_o_p = self.leaf_boundary_offsets.as_ptr() as usize;

        parallel_for(leaf_count, 32, |beg, end| {
            for li in beg..end {
                let v_start = li * leaf_size;
                let v_count = (n - v_start).min(leaf_size);
                unsafe {
                    *(leaves_p as *mut PbvhLeaf).add(li) = PbvhLeaf {
                        vert_start: v_start as u32,
                        vert_count: v_count as u32,
                        tri_offset: offsets[li],
                        tri_count: tri_counts[li],
                    };
                    let r = dm_zig_compute_aabb_range(
                        (px_p as *const f32).add(v_start),
                        (py_p as *const f32).add(v_start),
                        (pz_p as *const f32).add(v_start),
                        v_count,
                    );
                    let mut aabb = Aabb::from_zig(r);
                    // `leaf_boundary_verts` is already the deduplicated set of exterior vertices
                    // referenced by triangles in this leaf.
                    let b_beg = *(bnd_o_p as *const u32).add(li) as usize;
                    let b_end = *(bnd_o_p as *const u32).add(li + 1) as usize;
                    let bnd_v = bnd_v_p as *const u32;
                    let px = px_p as *const f32;
                    let py = py_p as *const f32;
                    let pz = pz_p as *const f32;
                    for k in b_beg..b_end {
                        let vi = *bnd_v.add(k) as usize;
                        aabb.expand_point([*px.add(vi), *py.add(vi), *pz.add(vi)]);
                    }
                    *(min_xp as *mut f32).add(li) = aabb.min[0];
                    *(min_yp as *mut f32).add(li) = aabb.min[1];
                    *(min_zp as *mut f32).add(li) = aabb.min[2];
                    *(max_xp as *mut f32).add(li) = aabb.max[0];
                    *(max_yp as *mut f32).add(li) = aabb.max[1];
                    *(max_zp as *mut f32).add(li) = aabb.max[2];
                }
            }
        });

        self.rebuild_hierarchy();
        self.valid = true;
    }

    /// Rebuilds the lightweight binary BVH over the leaves (O(L), < 50 microseconds even for 10M verts).
    pub fn rebuild_hierarchy(&mut self) {
        self.nodes.clear();
        self.node_parent.clear();
        self.leaf_to_node.clear();
        let lc = self.leaves.len();
        if lc == 0 {
            return;
        }
        self.nodes.reserve(lc / 4 + 4);
        self.node_parent.reserve(lc / 4 + 4);
        self.leaf_to_node.resize(lc, u32::MAX);
        self.build_node(0, lc as u32, u32::MAX);
    }

    fn build_node(&mut self, first: u32, count: u32, parent: u32) -> u32 {
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            aabb: Aabb::EMPTY,
            left: first,
            right_or_count: LEAF_FLAG | count,
        });
        self.node_parent.push(parent);

        // Leaf cluster threshold = 8 leaves -> matches Zig's 8-wide SIMD culling register width!
        if count <= 8 {
            let mut aabb = Aabb::EMPTY;
            for li in first..(first + count) {
                aabb = aabb.union(self.leaf_aabb(li as usize));
                self.leaf_to_node[li as usize] = node_idx;
            }
            self.nodes[node_idx as usize].aabb = aabb;
            return node_idx;
        }

        let mid = count / 2;
        let left_idx = self.build_node(first, mid, node_idx);
        let right_idx = self.build_node(first + mid, count - mid, node_idx);
        let combined = self.nodes[left_idx as usize]
            .aabb
            .union(self.nodes[right_idx as usize].aabb);
        self.nodes[node_idx as usize] = BvhNode {
            aabb: combined,
            left: left_idx,
            right_or_count: right_idx,
        };
        node_idx
    }

    /// Incrementally refits ONLY the touched leaf cluster nodes and their ancestor chain to the root
    /// in O(k_leaves * log L) time with ZERO heap allocations (instead of scanning all O(L) nodes).
    pub fn refit_leaves(&mut self, touched_leaves: &[u32]) {
        if self.nodes.is_empty() || touched_leaves.is_empty() {
            self.last_refit_nodes = 0;
            return;
        }
        if self.leaf_to_node.len() != self.leaves.len()
            || self.node_parent.len() != self.nodes.len()
            || touched_leaves.len().saturating_mul(4) >= self.nodes.len()
        {
            self.refit_hierarchy();
            return;
        }

        let mut heap = std::mem::take(&mut self.refit_heap);
        heap.clear();
        for &li in touched_leaves {
            if let Some(&ni) = self.leaf_to_node.get(li as usize) {
                if ni != u32::MAX {
                    heap.push(ni);
                }
            }
        }

        // Pre-order DFS numbering guarantees `parent < child`, so popping max node index from a BinaryHeap
        // visits every affected ancestor strictly bottom-up in O(k log k) after both children have been refit.
        let mut visited = 0usize;
        let mut last_popped = u32::MAX;
        while let Some(max_ni) = heap.pop() {
            if max_ni == last_popped {
                continue;
            }
            last_popped = max_ni;
            let i = max_ni as usize;
            if i >= self.nodes.len() {
                continue;
            }
            let n = self.nodes[i];
            if n.is_leaf() {
                let mut aabb = Aabb::EMPTY;
                for li in n.left..(n.left + n.leaf_count()) {
                    aabb = aabb.union(self.leaf_aabb(li as usize));
                }
                self.nodes[i].aabb = aabb;
            } else {
                self.nodes[i].aabb = self.nodes[n.left as usize]
                    .aabb
                    .union(self.nodes[n.right_or_count as usize].aabb);
            }
            visited += 1;
            let parent = self.node_parent[i];
            if parent != u32::MAX {
                heap.push(parent);
            }
        }
        self.refit_heap = heap;
        self.last_refit_nodes = visited;
    }

    /// Whether the leaves a brush touches have grown loose: together they list `listed` triangles
    /// where the brush works on `in_brush`. Dyntopo files new vertices in the order it makes them
    /// and fills the place of a removed vertex with the last one, so the leaves under a stroke come
    /// to span the whole brush each, and every step then reads many times the triangles it needs.
    pub fn is_loose_under_brush(&self, listed: usize, in_brush: usize) -> bool {
        // A sound index lists each triangle once per leaf it touches, plus the leaves at the rim of
        // the brush, which are read whole.
        self.patches_since_sort >= STEPS_BETWEEN_POSITION_SORTS
            && listed > 3 * in_brush + 16 * self.leaf_size.max(64) as usize
    }

    /// Sorts the vertices of `leaves` by position among the places those leaves hold, so that each
    /// leaf covers a small region again. Only these vertices move: their positions, normals and
    /// attributes go with them, the triangles that use them are renumbered, and the leaves and
    /// their neighbours are listed afresh. Triangles keep their slots.
    ///
    /// Returns the leaves whose vertices changed place, which the caller marks for whoever keeps a
    /// copy of the vertices. Empty when nothing moved. The caller must hold no vertex index of
    /// these leaves across the call, and vertex adjacency is no longer valid after it.
    pub fn sort_leaves_by_position(
        &mut self,
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        leaves: &[u32],
    ) -> Vec<u32> {
        let lc = self.leaves.len();
        if !self.valid || lc == 0 {
            return Vec::new();
        }
        let mut leaves: Vec<u32> = leaves.iter().copied().filter(|&l| (l as usize) < lc).collect();
        leaves.sort_unstable();
        leaves.dedup();
        let mut places: Vec<u32> = Vec::new();
        for &l in &leaves {
            let leaf = self.leaves[l as usize];
            places.extend(leaf.vert_start..leaf.vert_start + leaf.vert_count);
        }
        let vc = geom.vertex_count();
        if places.len() < 2 || places.last().is_some_and(|&v| v as usize >= vc) {
            return Vec::new();
        }

        // Order along a Hilbert curve through the box of these vertices, the vertex index deciding
        // between equals. A run of a Morton curve jumps wherever it crosses a middle plane of the
        // box, and with only tens of leaves many of them would hold such a jump and span the brush.
        let mut aabb = Aabb::EMPTY;
        for &v in &places {
            aabb.expand_point([geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]]);
        }
        let ext = aabb.extent();
        let scale = |e: f32| if e > 1e-12 { 1023.0 / e } else { 0.0 };
        let (sx, sy, sz) = (scale(ext[0]), scale(ext[1]), scale(ext[2]));
        let mut keyed: Vec<u64> = places
            .iter()
            .map(|&v| {
                let i = v as usize;
                let qx = ((geom.px[i] - aabb.min[0]) * sx).clamp(0.0, 1023.0) as u32;
                let qy = ((geom.py[i] - aabb.min[1]) * sy).clamp(0.0, 1023.0) as u32;
                let qz = ((geom.pz[i] - aabb.min[2]) * sz).clamp(0.0, 1023.0) as u32;
                u64::from(hilbert3d(qx, qy, qz, 10)) << 32 | u64::from(v)
            })
            .collect();
        keyed.sort_unstable();
        let from: Vec<u32> = keyed.iter().map(|&k| k as u32).collect();
        if from == places {
            self.patches_since_sort = 0;
            return Vec::new();
        }

        // Every triangle that uses one of these vertices is listed by one of these leaves. One bit
        // each drops the repeats and gives them back in slot order.
        let tc = geom.tri_count();
        let mut listed = std::mem::take(&mut self.tri_scratch);
        let t_words = tc.div_ceil(64);
        if listed.len() < t_words {
            listed.resize(t_words, 0);
        }
        let (mut lowest, mut highest) = (usize::MAX, 0usize);
        for &l in &leaves {
            for &t in self.leaf_tris_slice(l as usize) {
                let t = t as usize;
                if t < tc {
                    listed[t >> 6] |= 1 << (t & 63);
                    lowest = lowest.min(t >> 6);
                    highest = highest.max(t >> 6);
                }
            }
        }
        let mut tris: Vec<u32> = Vec::new();
        if lowest <= highest {
            for (w, word) in listed[lowest..=highest].iter_mut().enumerate() {
                let mut bits = *word;
                *word = 0;
                while bits != 0 {
                    tris.push(((lowest + w) * 64 + bits.trailing_zeros() as usize) as u32);
                    bits &= bits - 1;
                }
            }
        }
        self.tri_scratch = listed;

        geom.permute_vertex_places(&places, &from);
        attrs.permute_vertex_places(&places, &from);
        let mut moved_to = std::mem::take(&mut self.sort_scratch);
        moved_to.resize(vc, u32::MAX);
        for (&to, &was) in places.iter().zip(&from) {
            moved_to[was as usize] = to;
        }
        for &t in &tris {
            let t = t as usize * 3;
            for v in &mut geom.tri_indices[t..t + 3] {
                let to = moved_to[*v as usize];
                if to != u32::MAX {
                    *v = to;
                }
            }
        }

        // Each of the leaves lists the triangles that now have a vertex in it. A leaf outside them
        // keeps its triangles, since its own vertices stayed, but names the moved vertices anew.
        let ls = self.leaf_size.max(64) as usize;
        let ls_shift = ls.is_power_of_two().then(|| ls.trailing_zeros());
        let leaf_of = |v: u32| -> usize {
            match ls_shift {
                Some(sh) => (v >> sh) as usize,
                None => v as usize / ls,
            }
        };
        let mut place_of_leaf = std::mem::take(&mut self.leaf_place_scratch);
        if place_of_leaf.len() < lc {
            place_of_leaf.resize(lc, u32::MAX);
        }
        for (at, &l) in leaves.iter().enumerate() {
            place_of_leaf[l as usize] = at as u32;
        }
        let mut lists: Vec<Vec<u32>> = leaves
            .iter()
            .map(|&l| Vec::with_capacity(self.leaf_tris_slice(l as usize).len()))
            .collect();
        let mut beside: Vec<u32> = Vec::new();
        for &t in &tris {
            let at = t as usize * 3;
            let of = [0, 1, 2].map(|k| leaf_of(geom.tri_indices[at + k]));
            for k in 0..3 {
                if of[..k].contains(&of[k]) || of[k] >= lc {
                    continue;
                }
                match place_of_leaf[of[k]] {
                    u32::MAX => {
                        place_of_leaf[of[k]] = u32::MAX - 1;
                        beside.push(of[k] as u32);
                    }
                    place if place < u32::MAX - 1 => lists[place as usize].push(t),
                    _ => {}
                }
            }
        }
        for &l in &leaves {
            place_of_leaf[l as usize] = u32::MAX;
        }
        for &l in &beside {
            place_of_leaf[l as usize] = u32::MAX;
        }
        self.leaf_place_scratch = place_of_leaf;
        for &l in &beside {
            let mut outside = self.leaf_boundary_verts_slice(l as usize).to_vec();
            for v in &mut outside {
                let to = moved_to.get(*v as usize).copied().unwrap_or(u32::MAX);
                if to != u32::MAX {
                    *v = to;
                }
            }
            outside.sort_unstable();
            self.leaf_boundary_override.insert(l, outside);
        }
        for &was in &from {
            moved_to[was as usize] = u32::MAX;
        }
        self.sort_scratch = moved_to;

        let mut noted = std::mem::take(&mut self.seen_scratch);
        let v_words = vc.div_ceil(64);
        if noted.len() < v_words {
            noted.resize(v_words, 0);
        }
        for (&l, list) in leaves.iter().zip(lists) {
            let leaf = self.leaves[l as usize];
            let own = leaf.vert_start..leaf.vert_start + leaf.vert_count;
            let mut aabb = Aabb::from_zig(unsafe {
                dm_zig_compute_aabb_range(
                    geom.px.as_ptr().add(own.start as usize),
                    geom.py.as_ptr().add(own.start as usize),
                    geom.pz.as_ptr().add(own.start as usize),
                    own.len(),
                )
            });
            let mut outside: Vec<u32> = Vec::new();
            for &t in &list {
                let at = t as usize * 3;
                for &v in &geom.tri_indices[at..at + 3] {
                    let i = v as usize;
                    if !own.contains(&v) && i < vc && noted[i >> 6] >> (i & 63) & 1 == 0 {
                        noted[i >> 6] |= 1 << (i & 63);
                        outside.push(v);
                    }
                }
            }
            outside.sort_unstable();
            for &v in &outside {
                let i = v as usize;
                noted[i >> 6] &= !(1 << (i & 63));
                aabb.expand_point([geom.px[i], geom.py[i], geom.pz[i]]);
            }
            self.set_leaf_aabb(l as usize, aabb);
            self.leaf_tris_override.insert(l, list);
            self.leaf_boundary_override.insert(l, outside);
        }
        self.seen_scratch = noted;
        self.refit_leaves(&leaves);
        self.patches_since_sort = 0;
        self.position_sorts += 1;
        leaves
    }

    /// Incrementally patches ONLY the touched leaves after a local Dyntopo mutation (splits, flips,
    /// and/or collapses) in `O(k)` time, preserving `self.valid == true` and the exact `v / leaf_size`
    /// partitioning invariant so subsequent raycasts and sculpt dabs never trigger an `O(N)` rebuild.
    /// Returns `true` on success, or `false` if the caller should fall back to `self.invalidate()`.
    ///
    /// `changed_tris` are the current slots of the triangles the step made or changed (other vertices,
    /// another slot, or a moved vertex), and `leaves_before` the leaves that listed those triangles before
    /// the step. Leaves outside both are left as they are.
    pub fn patch_after_dyntopo(
        &mut self,
        geom: &GeometryStore,
        changed_tris: &[usize],
        leaves_before: &[u32],
        orig_tri_slot: &HashMap<usize, usize>,
        remapped_tri_slots: &[usize],
        vert_swaps: &[(u32, u32)],
        rebuild_when_many_patched: bool,
    ) -> bool {
        if !self.valid || self.leaves.is_empty() {
            return false;
        }
        let ls = self.leaf_size.max(64) as usize;
        let ls_shift = ls.is_power_of_two().then(|| ls.trailing_zeros());
        let leaf_of = |v: usize| match ls_shift {
            Some(sh) => v >> sh,
            None => v / ls,
        };
        let final_vc = geom.vertex_count();
        let final_tc = geom.tri_count();
        if final_vc == 0 || final_tc == 0 {
            self.invalidate();
            return false;
        }
        let old_lc = self.leaves.len();
        let new_lc = final_vc.div_ceil(ls);
        // Periodic amortized compaction when >40% of leaves have been patched over many strokes. It
        // renumbers every vertex, so everyone with a copy of the mesh takes all of it again. A
        // caller that keeps the patched leaves in order itself, with `sort_leaves_by_position`,
        // does without it.
        if rebuild_when_many_patched && old_lc >= 16 && self.leaf_tris_override.len() * 5 > old_lc * 2 {
            self.invalidate();
            return false;
        }

        // Gather any triangles from tail leaves whose vertices were swap-removed during collapses.
        let mut dirty_leaf_set: HashSet<usize> = det_set_with_capacity(leaves_before.len() + 16);
        let mut candidate_tris: Vec<usize> = Vec::with_capacity(changed_tris.len() + remapped_tri_slots.len() + 64);
        for &li in leaves_before {
            if (li as usize) < new_lc {
                dirty_leaf_set.insert(li as usize);
            }
        }
        for &t in changed_tris {
            if t < final_tc {
                candidate_tris.push(t);
            }
        }
        for &t in remapped_tri_slots {
            if t < final_tc {
                candidate_tris.push(t);
            }
        }
        if !vert_swaps.is_empty() {
            let mut tail_leaves: Vec<usize> = Vec::new();
            for &(old_last_v, dead_v) in vert_swaps {
                let ol = leaf_of(old_last_v as usize);
                let dl = leaf_of(dead_v as usize);
                if ol < old_lc && !tail_leaves.contains(&ol) {
                    tail_leaves.push(ol);
                }
                if dl < new_lc {
                    dirty_leaf_set.insert(dl);
                }
                if ol < new_lc {
                    dirty_leaf_set.insert(ol);
                }
            }
            for ol in tail_leaves {
                let old_slice = self.leaf_tris_slice(ol);
                for &orig_t in old_slice {
                    let cur_t = orig_tri_slot.get(&(orig_t as usize)).copied().unwrap_or(orig_t as usize);
                    if cur_t < final_tc {
                        candidate_tris.push(cur_t);
                    }
                }
            }
        }

        // Also mark newly added leaves and the previous last leaf if vertex count grew.
        if new_lc > old_lc {
            if old_lc > 0 {
                dirty_leaf_set.insert(old_lc - 1);
            }
            for li in old_lc..new_lc {
                dirty_leaf_set.insert(li);
            }
        } else if old_lc > 0 && new_lc > 0 {
            dirty_leaf_set.insert(new_lc - 1);
        }

        candidate_tris.sort_unstable();
        candidate_tris.dedup();

        // Map each candidate triangle to all leaves of its current 3 vertices.
        let mut add_by_leaf: HashMap<usize, Vec<u32>> = HashMap::default();
        for &t in &candidate_tris {
            let tb = t * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            if a >= final_vc || b >= final_vc || c >= final_vc {
                continue;
            }
            let la = leaf_of(a);
            let lb = leaf_of(b);
            let lc = leaf_of(c);
            let tu = t as u32;
            dirty_leaf_set.insert(la);
            add_by_leaf.entry(la).or_default().push(tu);
            if lb != la {
                dirty_leaf_set.insert(lb);
                add_by_leaf.entry(lb).or_default().push(tu);
            }
            if lc != la && lc != lb {
                dirty_leaf_set.insert(lc);
                add_by_leaf.entry(lc).or_default().push(tu);
            }
        }

        // Resize leaf arrays to cover `[0..final_vc)` with exact `li * ls` alignment.
        if new_lc > old_lc {
            self.leaves.resize(
                new_lc,
                PbvhLeaf {
                    vert_start: 0,
                    vert_count: 0,
                    tri_offset: 0,
                    tri_count: 0,
                },
            );
            self.leaf_min_x.resize(new_lc, 0.0);
            self.leaf_min_y.resize(new_lc, 0.0);
            self.leaf_min_z.resize(new_lc, 0.0);
            self.leaf_max_x.resize(new_lc, 0.0);
            self.leaf_max_y.resize(new_lc, 0.0);
            self.leaf_max_z.resize(new_lc, 0.0);
        } else if new_lc < old_lc {
            for dead_li in new_lc..old_lc {
                self.leaf_tris_override.remove(&(dead_li as u32));
                self.leaf_boundary_override.remove(&(dead_li as u32));
            }
            self.leaves.truncate(new_lc);
            self.leaf_min_x.truncate(new_lc);
            self.leaf_min_y.truncate(new_lc);
            self.leaf_min_z.truncate(new_lc);
            self.leaf_max_x.truncate(new_lc);
            self.leaf_max_y.truncate(new_lc);
            self.leaf_max_z.truncate(new_lc);
        }

        // Update vertex ranges on affected tail leaves.
        for li in old_lc.saturating_sub(1)..new_lc {
            let v_start = li * ls;
            let v_count = (final_vc - v_start).min(ls);
            self.leaves[li].vert_start = v_start as u32;
            self.leaves[li].vert_count = v_count as u32;
        }
        if new_lc > 0 {
            let last_li = new_lc - 1;
            let v_start = last_li * ls;
            self.leaves[last_li].vert_start = v_start as u32;
            self.leaves[last_li].vert_count = (final_vc - v_start).min(ls) as u32;
        }

        // Rebuild `leaf_tris_override`, `leaf_boundary_override`, and exact AABB strictly for dirty leaves!
        let mut dirty_leaves: Vec<u32> = dirty_leaf_set.into_iter().filter(|&li| li < new_lc).map(|li| li as u32).collect();
        dirty_leaves.sort_unstable();

        // Triangles that moved to another slot, one bit per old slot, so that the common case of a
        // triangle that stayed costs no hash lookup. Reuses `tri_scratch` and `seen_scratch` to stay O(k).
        let mut moved = std::mem::take(&mut self.tri_scratch);
        let moved_words = orig_tri_slot.keys().max().map_or(0, |&t| t / 64 + 1);
        if moved.len() < moved_words {
            moved.resize(moved_words, 0);
        }
        for &t in orig_tri_slot.keys() {
            moved[t >> 6] |= 1u64 << (t & 63);
        }
        // Vertices already noted as outside the leaf at hand, one bit per vertex, cleared after each leaf.
        let mut seen = std::mem::take(&mut self.seen_scratch);
        let seen_words = final_vc.div_ceil(64);
        if seen.len() < seen_words {
            seen.resize(seen_words, 0);
        }
        let mut added_sorted: Vec<u32> = Vec::new();
        let mut kept: Vec<u32> = Vec::new();

        for &li_u32 in &dirty_leaves {
            let li = li_u32 as usize;
            let v_start = self.leaves[li].vert_start as usize;
            let v_count = self.leaves[li].vert_count as usize;
            let v_end = v_start + v_count;

            // Each vertex outside the leaf is noted once, while its triangle's corners are at hand.
            let mut bnd: Vec<u32> = Vec::new();
            let note_outside = |v: usize, seen: &mut [u64], bnd: &mut Vec<u32>| {
                if v < final_vc && (v < v_start || v >= v_end) && seen[v >> 6] >> (v & 63) & 1 == 0 {
                    seen[v >> 6] |= 1u64 << (v & 63);
                    bnd.push(v as u32);
                }
            };

            // The leaf's triangles that still have a vertex in it, at their current slots.
            kept.clear();
            let mut ascending = true;
            if li < old_lc {
                let existing = self.leaf_tris_slice(li);
                kept.reserve(existing.len());
                let mut last = 0u32;
                for &orig_t in existing {
                    let orig = orig_t as usize;
                    let cur_t = if moved.get(orig >> 6).is_some_and(|w| w >> (orig & 63) & 1 == 1) {
                        orig_tri_slot.get(&orig).copied().unwrap_or(orig)
                    } else {
                        orig
                    };
                    if cur_t < final_tc {
                        let tb = cur_t * 3;
                        let a = geom.tri_indices[tb] as usize;
                        let b = geom.tri_indices[tb + 1] as usize;
                        let c = geom.tri_indices[tb + 2] as usize;
                        let inside = |v: usize| v >= v_start && v < v_end;
                        if inside(a) || inside(b) || inside(c) {
                            ascending &= kept.is_empty() || cur_t as u32 > last;
                            last = cur_t as u32;
                            kept.push(cur_t as u32);
                            for v in [a, b, c] {
                                note_outside(v, &mut seen, &mut bnd);
                            }
                        }
                    }
                }
            }
            added_sorted.clear();
            if let Some(added) = add_by_leaf.get(&li) {
                added_sorted.extend_from_slice(added);
                added_sorted.sort_unstable();
                for &tid in added {
                    let tb = tid as usize * 3;
                    for k in 0..3 {
                        note_outside(geom.tri_indices[tb + k] as usize, &mut seen, &mut bnd);
                    }
                }
            }
            // Sorted and without repeats. The kept triangles nearly always are already, so the few added
            // ones are merged in instead of sorting the whole list again.
            let mut new_tris: Vec<u32> = Vec::with_capacity(kept.len() + added_sorted.len());
            if ascending {
                let (mut i, mut j) = (0, 0);
                while i < kept.len() || j < added_sorted.len() {
                    let next = if j >= added_sorted.len() || (i < kept.len() && kept[i] <= added_sorted[j]) {
                        i += 1;
                        kept[i - 1]
                    } else {
                        j += 1;
                        added_sorted[j - 1]
                    };
                    if new_tris.last() != Some(&next) {
                        new_tris.push(next);
                    }
                }
            } else {
                new_tris.extend_from_slice(&kept);
                new_tris.extend_from_slice(&added_sorted);
                new_tris.sort_unstable();
                new_tris.dedup();
            }

            let mut aabb = if v_count > 0 {
                let r = unsafe {
                    dm_zig_compute_aabb_range(
                        geom.px.as_ptr().add(v_start),
                        geom.py.as_ptr().add(v_start),
                        geom.pz.as_ptr().add(v_start),
                        v_count,
                    )
                };
                Aabb::from_zig(r)
            } else {
                Aabb::EMPTY
            };

            // The position of each outside vertex is read once, in index order.
            bnd.sort_unstable();
            for &v in &bnd {
                let vu = v as usize;
                seen[vu >> 6] &= !(1u64 << (vu & 63));
                aabb.expand_point([geom.px[vu], geom.py[vu], geom.pz[vu]]);
            }

            self.set_leaf_aabb(li, aabb);
            self.leaf_tris_override.insert(li_u32, new_tris);
            self.leaf_boundary_override.insert(li_u32, bnd);
        }

        for &t in orig_tri_slot.keys() {
            moved[t >> 6] = 0;
        }
        self.tri_scratch = moved;
        self.seen_scratch = seen;

        if new_lc != old_lc {
            self.rebuild_hierarchy();
        } else {
            self.refit_leaves(&dirty_leaves);
        }
        self.valid = true;
        self.patches_since_sort = self.patches_since_sort.saturating_add(1);
        true
    }

    /// Refits hierarchy AABBs bottom-up after sculpting leaves move (O(L), zero allocation).
    pub fn refit_hierarchy(&mut self) {
        if self.nodes.is_empty() {
            self.last_refit_nodes = 0;
            return;
        }
        for i in (0..self.nodes.len()).rev() {
            let n = self.nodes[i];
            if n.is_leaf() {
                let mut aabb = Aabb::EMPTY;
                for li in n.left..(n.left + n.leaf_count()) {
                    aabb = aabb.union(self.leaf_aabb(li as usize));
                }
                self.nodes[i].aabb = aabb;
            } else {
                self.nodes[i].aabb = self.nodes[n.left as usize]
                    .aabb
                    .union(self.nodes[n.right_or_count as usize].aabb);
            }
        }
        self.last_refit_nodes = self.nodes.len();
    }

    /// Finds all PBVH leaves intersecting sphere `(center, radius)` in O(log L + k) using hierarchy + Zig 8-wide SIMD.
    pub fn query_sphere(&self, center: [f32; 3], radius: f32, out_leaves: &mut Vec<u32>) {
        out_leaves.clear();
        if !self.valid
            || self.leaves.is_empty()
            || !radius.is_finite()
            || radius < 0.0
            || !center.iter().all(|v| v.is_finite())
        {
            return;
        }
        let r2 = radius * radius;
        let lc = self.leaves.len();

        // Small meshes: direct 8-wide SIMD sweep beats stack traversal overhead.
        if lc <= 64 || self.nodes.is_empty() {
            out_leaves.resize(lc, 0);
            let hits = unsafe {
                dm_zig_sphere_aabb_cull(
                    self.leaf_min_x.as_ptr(),
                    self.leaf_min_y.as_ptr(),
                    self.leaf_min_z.as_ptr(),
                    self.leaf_max_x.as_ptr(),
                    self.leaf_max_y.as_ptr(),
                    self.leaf_max_z.as_ptr(),
                    lc,
                    center[0],
                    center[1],
                    center[2],
                    r2,
                    out_leaves.as_mut_ptr(),
                )
            } as usize;
            out_leaves.truncate(hits);
            return;
        }

        // Large meshes: hierarchical BVH traversal -> 8-wide SIMD leaf cluster culling!
        if !self.nodes[0].aabb.intersects_sphere(center, r2) {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        let mut tmp_hits = [0u32; 8];
        let mut cur = 0u32;
        loop {
            let node = self.nodes[cur as usize];
            if node.is_leaf() {
                let start = node.left as usize;
                let cnt = node.leaf_count() as usize;
                let hits = unsafe {
                    dm_zig_sphere_aabb_cull(
                        self.leaf_min_x.as_ptr().add(start),
                        self.leaf_min_y.as_ptr().add(start),
                        self.leaf_min_z.as_ptr().add(start),
                        self.leaf_max_x.as_ptr().add(start),
                        self.leaf_max_y.as_ptr().add(start),
                        self.leaf_max_z.as_ptr().add(start),
                        cnt,
                        center[0],
                        center[1],
                        center[2],
                        r2,
                        tmp_hits.as_mut_ptr(),
                    )
                } as usize;
                for &h in &tmp_hits[..hits] {
                    out_leaves.push(node.left + h);
                }
            } else {
                let left = node.left;
                let right = node.right_or_count;
                let hit_l = (left as usize) < self.nodes.len()
                    && self.nodes[left as usize].aabb.intersects_sphere(center, r2);
                let hit_r = (right as usize) < self.nodes.len()
                    && self.nodes[right as usize].aabb.intersects_sphere(center, r2);
                if hit_l {
                    if hit_r && sp < stack.len() {
                        stack[sp] = right;
                        sp += 1;
                    }
                    cur = left;
                    continue;
                }
                if hit_r {
                    cur = right;
                    continue;
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            cur = stack[sp];
        }
    }

    /// Exact O(log N) raycast against all triangles via hierarchy + Zig 8-wide ray-AABB + Möller–Trumbore.
    pub fn raycast(
        &self,
        geom: &GeometryStore,
        origin: [f32; 3],
        dir: [f32; 3],
        t_max: f32,
    ) -> Option<RayHit> {
        if !self.is_consistent_with(geom)
            || self.leaves.is_empty()
            || geom.tri_indices.is_empty()
            || !origin.iter().all(|v| v.is_finite())
            || !dir.iter().all(|v| v.is_finite())
            || !t_max.is_finite()
            || t_max <= 0.0
        {
            return None;
        }
        let inv_dir = [
            if dir[0].abs() > 1e-20 { 1.0 / dir[0] } else { 1e20_f32.copysign(dir[0]) },
            if dir[1].abs() > 1e-20 { 1.0 / dir[1] } else { 1e20_f32.copysign(dir[1]) },
            if dir[2].abs() > 1e-20 { 1.0 / dir[2] } else { 1e20_f32.copysign(dir[2]) },
        ];

        let inv_dir_len = 1.0 / (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let lc = self.leaves.len();
        let vc = geom.vertex_count();
        let mut best_t = t_max;
        let mut best_hit = None;

        let test_leaf = |t_near: f32, leaf_idx: u32, best_t: &mut f32, best_hit: &mut Option<RayHit>| {
            if t_near > *best_t {
                return;
            }
            let tris = self.leaf_tris_slice(leaf_idx as usize);
            if tris.is_empty() {
                return;
            }
            // The triangles are tested from a point of the ray just before the leaf. From a far origin
            // the offsets to a small triangle lose their low bits, each triangle rounds its own way,
            // and a ray near a shared edge can miss both triangles and go on to the back of the model.
            let li = leaf_idx as usize;
            let size = [
                self.leaf_max_x[li] - self.leaf_min_x[li],
                self.leaf_max_y[li] - self.leaf_min_y[li],
                self.leaf_max_z[li] - self.leaf_min_z[li],
            ];
            let diagonal = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt();
            // A triangle may reach out of its leaf's box, so the start stays a box away from it.
            let lead = t_near - diagonal * inv_dir_len;
            let t0 = if lead.is_finite() && lead > 0.0 { lead } else { 0.0 };
            let mut r = unsafe {
                dm_zig_ray_tris_subset(
                    geom.px.as_ptr(),
                    geom.py.as_ptr(),
                    geom.pz.as_ptr(),
                    geom.tri_indices.as_ptr(),
                    tris.as_ptr(),
                    tris.len(),
                    origin[0] + dir[0] * t0,
                    origin[1] + dir[1] * t0,
                    origin[2] + dir[2] * t0,
                    dir[0],
                    dir[1],
                    dir[2],
                    *best_t - t0,
                )
            };
            r.t += t0;
            if r.tri_index != ZIG_NO_HIT && r.t.is_finite() && r.t < *best_t {
                let base = r.tri_index as usize * 3;
                if base + 2 >= geom.tri_indices.len() {
                    return;
                }
                let a = geom.tri_indices[base] as usize;
                let b = geom.tri_indices[base + 1] as usize;
                let c = geom.tri_indices[base + 2] as usize;
                if a >= vc || b >= vc || c >= vc {
                    return;
                }
                *best_t = r.t;
                let w = 1.0 - r.u - r.v;
                let nx = geom.nx[a] * w + geom.nx[b] * r.u + geom.nx[c] * r.v;
                let ny = geom.ny[a] * w + geom.ny[b] * r.u + geom.ny[c] * r.v;
                let nz = geom.nz[a] * w + geom.nz[b] * r.u + geom.nz[c] * r.v;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                let normal = if len.is_finite() && len > 1e-12 {
                    [nx / len, ny / len, nz / len]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let face_index = geom
                    .tri_to_face
                    .get(r.tri_index as usize)
                    .copied()
                    .unwrap_or(r.tri_index);
                *best_hit = Some(RayHit {
                    t: r.t,
                    tri_index: r.tri_index,
                    face_index,
                    u: r.u,
                    v: r.v,
                    position: [
                        origin[0] + dir[0] * r.t,
                        origin[1] + dir[1] * r.t,
                        origin[2] + dir[2] * r.t,
                    ],
                    normal,
                });
            }
        };

        if lc <= 64 || self.nodes.is_empty() {
            let mut small_candidates = [(0.0f32, 0u32); 64];
            let mut heap_candidates: Vec<(f32, u32)> = Vec::new();
            let candidates: &mut [(f32, u32)] = if lc <= 64 {
                let mut hit_ids = [0u32; 64];
                let mut hit_t = [0.0f32; 64];
                let n_hits = unsafe {
                    dm_zig_ray_aabb_cull(
                        self.leaf_min_x.as_ptr(),
                        self.leaf_min_y.as_ptr(),
                        self.leaf_min_z.as_ptr(),
                        self.leaf_max_x.as_ptr(),
                        self.leaf_max_y.as_ptr(),
                        self.leaf_max_z.as_ptr(),
                        lc,
                        origin[0],
                        origin[1],
                        origin[2],
                        inv_dir[0],
                        inv_dir[1],
                        inv_dir[2],
                        t_max,
                        hit_ids.as_mut_ptr(),
                        hit_t.as_mut_ptr(),
                    )
                } as usize;
                for k in 0..n_hits {
                    small_candidates[k] = (hit_t[k], hit_ids[k]);
                }
                &mut small_candidates[..n_hits]
            } else {
                let mut hit_ids = vec![0u32; lc];
                let mut hit_t = vec![0.0f32; lc];
                let n_hits = unsafe {
                    dm_zig_ray_aabb_cull(
                        self.leaf_min_x.as_ptr(),
                        self.leaf_min_y.as_ptr(),
                        self.leaf_min_z.as_ptr(),
                        self.leaf_max_x.as_ptr(),
                        self.leaf_max_y.as_ptr(),
                        self.leaf_max_z.as_ptr(),
                        lc,
                        origin[0],
                        origin[1],
                        origin[2],
                        inv_dir[0],
                        inv_dir[1],
                        inv_dir[2],
                        t_max,
                        hit_ids.as_mut_ptr(),
                        hit_t.as_mut_ptr(),
                    )
                } as usize;
                heap_candidates.reserve(n_hits);
                for k in 0..n_hits {
                    heap_candidates.push((hit_t[k], hit_ids[k]));
                }
                &mut heap_candidates
            };
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for &(t_near, leaf_idx) in candidates.iter() {
                if t_near > best_t {
                    break;
                }
                test_leaf(t_near, leaf_idx, &mut best_t, &mut best_hit);
            }
            return best_hit;
        }

        // Zero-allocation front-to-back BVH traversal with live `best_t` pruning and direct near-child descent.
        let Some(t_root) = ray_hits_aabb(origin, inv_dir, best_t, self.nodes[0].aabb) else {
            return None;
        };
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 0usize;
        let mut tmp_ids = [0u32; 8];
        let mut tmp_t = [0.0f32; 8];
        let mut leaf_hits = [(0.0f32, 0u32); 8];
        let mut cur = (0u32, t_root);
        loop {
            let (ni, t_node) = cur;
            if t_node <= best_t {
                let node = self.nodes[ni as usize];
                if node.is_leaf() {
                    let start = node.left as usize;
                    let cnt = node.leaf_count() as usize;
                    let n_hits = unsafe {
                        dm_zig_ray_aabb_cull(
                            self.leaf_min_x.as_ptr().add(start),
                            self.leaf_min_y.as_ptr().add(start),
                            self.leaf_min_z.as_ptr().add(start),
                            self.leaf_max_x.as_ptr().add(start),
                            self.leaf_max_y.as_ptr().add(start),
                            self.leaf_max_z.as_ptr().add(start),
                            cnt,
                            origin[0],
                            origin[1],
                            origin[2],
                            inv_dir[0],
                            inv_dir[1],
                            inv_dir[2],
                            best_t,
                            tmp_ids.as_mut_ptr(),
                            tmp_t.as_mut_ptr(),
                        )
                    } as usize;
                    for k in 0..n_hits {
                        leaf_hits[k] = (tmp_t[k], node.left + tmp_ids[k]);
                    }
                    if n_hits > 1 {
                        leaf_hits[..n_hits].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    }
                    for &(t_near, leaf_idx) in &leaf_hits[..n_hits] {
                        if t_near > best_t {
                            break;
                        }
                        test_leaf(t_near, leaf_idx, &mut best_t, &mut best_hit);
                    }
                } else {
                    let left = node.left;
                    let right = node.right_or_count;
                    let tl = ray_hits_aabb(origin, inv_dir, best_t, self.nodes[left as usize].aabb);
                    let tr = ray_hits_aabb(origin, inv_dir, best_t, self.nodes[right as usize].aabb);
                    match (tl, tr) {
                        (Some(a), Some(b)) if a < b => {
                            if sp < stack.len() {
                                stack[sp] = (right, b);
                                sp += 1;
                            }
                            cur = (left, a);
                            continue;
                        }
                        (Some(a), Some(b)) => {
                            if sp < stack.len() {
                                stack[sp] = (left, a);
                                sp += 1;
                            }
                            cur = (right, b);
                            continue;
                        }
                        (Some(a), None) => {
                            cur = (left, a);
                            continue;
                        }
                        (None, Some(b)) => {
                            cur = (right, b);
                            continue;
                        }
                        (None, None) => {}
                    }
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            cur = stack[sp];
        }
        best_hit
    }
}

#[inline]
fn ray_hits_aabb(origin: [f32; 3], inv_dir: [f32; 3], t_max: f32, aabb: Aabb) -> Option<f32> {
    let tx1 = (aabb.min[0] - origin[0]) * inv_dir[0];
    let tx2 = (aabb.max[0] - origin[0]) * inv_dir[0];
    let ty1 = (aabb.min[1] - origin[1]) * inv_dir[1];
    let ty2 = (aabb.max[1] - origin[1]) * inv_dir[1];
    let tz1 = (aabb.min[2] - origin[2]) * inv_dir[2];
    let tz2 = (aabb.max[2] - origin[2]) * inv_dir[2];
    let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2)).max(0.0);
    let tmax = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2)).min(t_max);
    (tmin <= tmax).then_some(tmin)
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

#[inline]
fn morton3d_10bit(x: u32, y: u32, z: u32) -> u32 {
    expand_bits_10(x) | (expand_bits_10(y) << 1) | (expand_bits_10(z) << 2)
}

/// How far along a Hilbert curve through a grid of `bits` bits per axis the cell `(x, y, z)` lies
/// (Skilling's transform). Cells that follow each other on the curve share a face, so any run of
/// the curve is one compact piece of space, which a run of a Morton curve is not.
fn hilbert3d(x: u32, y: u32, z: u32, bits: u32) -> u32 {
    let mut c = [x, y, z];
    let top = 1u32 << (bits - 1);
    let mut q = top;
    while q > 1 {
        let low = q - 1;
        for i in 0..3 {
            if c[i] & q != 0 {
                c[0] ^= low;
            } else {
                let swap = (c[0] ^ c[i]) & low;
                c[0] ^= swap;
                c[i] ^= swap;
            }
        }
        q >>= 1;
    }
    c[1] ^= c[0];
    c[2] ^= c[1];
    let mut flip = 0;
    let mut q = top;
    while q > 1 {
        if c[2] & q != 0 {
            flip ^= q - 1;
        }
        q >>= 1;
    }
    if bits == 10 {
        return (expand_bits_10(c[0] ^ flip) << 2)
            | (expand_bits_10(c[1] ^ flip) << 1)
            | expand_bits_10(c[2] ^ flip);
    }
    let mut along = 0u32;
    for bit in (0..bits).rev() {
        for axis in c {
            along = along << 1 | ((axis ^ flip) >> bit & 1);
        }
    }
    along
}

/// O(N) 3-pass 10-bit radix sort on 30-bit codes of a space-filling curve, Hilbert or Morton
/// -> returns `(new_to_old, old_to_new)`.
fn compute_spatial_permutation(geom: &GeometryStore, aabb: Aabb) -> (Vec<u32>, Vec<u32>) {
    let n = geom.vertex_count();
    let ext = aabb.extent();
    let sx = if ext[0] > 1e-12 { 1023.0 / ext[0] } else { 0.0 };
    let sy = if ext[1] > 1e-12 { 1023.0 / ext[1] } else { 0.0 };
    let sz = if ext[2] > 1e-12 { 1023.0 / ext[2] } else { 0.0 };

    // A run of the Hilbert curve is one compact piece of space, where a run of the Morton curve
    // jumps at every middle plane it crosses: leaves cut from it are smaller, so a brush or a pick
    // reads fewer of them. The order decides how vertices are numbered, which the thorough dyntopo
    // refine's results depend on, so that refine keeps the Morton order it always had.
    let hilbert = crate::remesh::dyntopo_refine() == crate::remesh::DyntopoRefine::Focused;
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(n);
    unsafe { pairs.set_len(n) };
    let pairs_ptr = pairs.as_mut_ptr() as usize;
    let px_p = geom.px.as_ptr() as usize;
    let py_p = geom.py.as_ptr() as usize;
    let pz_p = geom.pz.as_ptr() as usize;
    parallel_for(n, 16384, |beg, end| {
        unsafe {
            let pp = pairs_ptr as *mut (u32, u32);
            let px = px_p as *const f32;
            let py = py_p as *const f32;
            let pz = pz_p as *const f32;
            if hilbert {
                for i in beg..end {
                    let qx = ((*px.add(i) - aabb.min[0]) * sx).clamp(0.0, 1023.0) as u32;
                    let qy = ((*py.add(i) - aabb.min[1]) * sy).clamp(0.0, 1023.0) as u32;
                    let qz = ((*pz.add(i) - aabb.min[2]) * sz).clamp(0.0, 1023.0) as u32;
                    *pp.add(i) = (hilbert3d(qx, qy, qz, 10), i as u32);
                }
            } else {
                for i in beg..end {
                    let qx = ((*px.add(i) - aabb.min[0]) * sx).clamp(0.0, 1023.0) as u32;
                    let qy = ((*py.add(i) - aabb.min[1]) * sy).clamp(0.0, 1023.0) as u32;
                    let qz = ((*pz.add(i) - aabb.min[2]) * sz).clamp(0.0, 1023.0) as u32;
                    *pp.add(i) = (morton3d_10bit(qx, qy, qz), i as u32);
                }
            }
        }
    });

    crate::ray_bvh::parallel_radix_sort_pairs(&mut pairs);

    let mut new_to_old: Vec<u32> = Vec::with_capacity(n);
    let mut old_to_new: Vec<u32> = Vec::with_capacity(n);
    unsafe {
        new_to_old.set_len(n);
        old_to_new.set_len(n);
    }
    let nto_p = new_to_old.as_mut_ptr() as usize;
    let otn_p = old_to_new.as_mut_ptr() as usize;
    let pairs_ro = pairs.as_ptr() as usize;
    parallel_for(n, 16384, |beg, end| unsafe {
        let pp = pairs_ro as *const (u32, u32);
        let nto = nto_p as *mut u32;
        let otn = otn_p as *mut u32;
        for new_i in beg..end {
            let old_i = (*pp.add(new_i)).1;
            *nto.add(new_i) = old_i;
            *otn.add(old_i as usize) = new_i as u32;
        }
    });
    (new_to_old, old_to_new)
}

#[cfg(test)]
mod scaling_tests {
    use crate::primitives::make_grid;

    /// The Hilbert order visits every cell of the grid once and each step goes to a cell that
    /// shares a face with the last.
    #[test]
    fn hilbert_order_walks_the_grid_one_neighbour_at_a_time() {
        const BITS: u32 = 4;
        let side = 1u32 << BITS;
        let mut cells: Vec<(u32, [u32; 3])> = Vec::new();
        for x in 0..side {
            for y in 0..side {
                for z in 0..side {
                    cells.push((super::hilbert3d(x, y, z, BITS), [x, y, z]));
                }
            }
        }
        cells.sort_unstable();
        for (place, cell) in cells.iter().enumerate() {
            assert_eq!(cell.0 as usize, place, "cell {:?} must have a place of its own", cell.1);
        }
        for pair in cells.windows(2) {
            let step: u32 = (0..3).map(|k| pair[0].1[k].abs_diff(pair[1].1[k])).sum();
            assert_eq!(step, 1, "{:?} and {:?} follow each other and must share a face", pair[0].1, pair[1].1);
        }
    }

    /// A fresh index ordered along the Hilbert curve has smaller leaves than one ordered along the
    /// Morton curve: brushes at many places of a sphere read fewer leaves and fewer listed triangles.
    #[test]
    fn a_fresh_index_in_hilbert_order_lists_fewer_triangles_under_a_brush_than_morton_order() {
        use crate::remesh::{DyntopoRefine, with_test_refine};
        let read_by_brushes = |refine| {
            with_test_refine(refine, || {
                let mut mesh = crate::primitives::make_icosphere(1.0, 7);
                mesh.geom.recompute_normals_full();
                mesh.set_mode(crate::MeshMode::Sculpt);
                mesh.ensure_pbvh(true);
                let (mut leaves, mut listed) = (0usize, 0usize);
                let mut near = Vec::new();
                for i in 0..200 {
                    let z = 1.0 - 2.0 * (i as f32 + 0.5) / 200.0;
                    let (r, turn) = ((1.0 - z * z).sqrt(), i as f32 * 2.399_963);
                    mesh.pbvh.query_sphere([r * turn.cos(), r * turn.sin(), z], 0.1, &mut near);
                    leaves += near.len();
                    listed += near.iter().map(|&l| mesh.pbvh.leaf_tris_slice(l as usize).len()).sum::<usize>();
                }
                (leaves, listed)
            })
        };
        let (morton_leaves, morton_listed) = read_by_brushes(DyntopoRefine::Thorough);
        let (hilbert_leaves, hilbert_listed) = read_by_brushes(DyntopoRefine::Focused);
        assert!(hilbert_leaves * 100 < morton_leaves * 95, "leaves read: {hilbert_leaves} in Hilbert order, {morton_leaves} in Morton order");
        assert!(hilbert_listed * 100 < morton_listed * 95, "triangles listed: {hilbert_listed} in Hilbert order, {morton_listed} in Morton order");
    }

    /// A pick ray aimed at a point of an edge stops there. The camera is far away and the triangles
    /// are small, as when sculpting a dense mesh, so each triangle's test rounds differently: with
    /// no allowance at the edges, a ray slips between the two triangles and hits the back.
    #[test]
    fn a_ray_at_a_shared_edge_does_not_slip_between_its_two_triangles() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 7);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let tc = mesh.geom.tri_count();
        let (mut rays, mut slipped) = (0u32, 0u32);
        for t in (0..tc).step_by(23) {
            for e in 0..3 {
                let corner = |k: usize| {
                    let v = mesh.geom.tri_indices[t * 3 + k] as usize;
                    [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]
                };
                let (a, b) = (corner(e), corner((e + 1) % 3));
                for along in [0.5f32, 0.31, 0.77] {
                    let at = [a[0] + (b[0] - a[0]) * along, a[1] + (b[1] - a[1]) * along, a[2] + (b[2] - a[2]) * along];
                    let len = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
                    let out = [at[0] / len, at[1] / len, at[2] / len];
                    let origin = [out[0] * 6.0, out[1] * 6.0, out[2] * 6.0];
                    let hit = mesh.raycast(origin, [-out[0], -out[1], -out[2]], 20.0);
                    let stopped = hit.is_some_and(|h| {
                        (h.position[0] - at[0]).abs() + (h.position[1] - at[1]).abs() + (h.position[2] - at[2]).abs() < 1e-3
                    });
                    rays += 1;
                    slipped += u32::from(!stopped);
                }
            }
        }
        assert_eq!(slipped, 0, "of {rays} rays aimed at edges");
    }

    /// A pick ray that runs exactly along mesh edges, or along the face of a leaf's box, still stops
    /// at the surface. Rays in the three planes of symmetry of an icosphere do both: its edges lie in
    /// those planes and the boxes of the leaves on either side end there.
    #[test]
    fn a_ray_along_mesh_edges_does_not_slip_through_the_surface() {
        for subdivisions in [3u32, 5, 6] {
            let mut mesh = crate::primitives::make_icosphere(1.0, subdivisions);
            mesh.geom.recompute_normals_full();
            mesh.set_mode(crate::MeshMode::Sculpt);
            mesh.ensure_pbvh(true);
            let mut slipped = 0;
            for plane in 0..3 {
                for step in 0..3000 {
                    let angle = step as f32 / 3000.0 * std::f32::consts::TAU;
                    let (c, s) = (angle.cos(), angle.sin());
                    let toward = match plane {
                        0 => [c, 0.0, s],
                        1 => [0.0, c, s],
                        _ => [c, s, 0.0],
                    };
                    let origin = [toward[0] * 4.0, toward[1] * 4.0, toward[2] * 4.0];
                    let hit = mesh.raycast(origin, [-toward[0], -toward[1], -toward[2]], 10.0);
                    let near = hit.is_some_and(|h| {
                        h.position[0] * toward[0] + h.position[1] * toward[1] + h.position[2] * toward[2] > 0.9
                    });
                    slipped += u32::from(!near);
                }
            }
            assert_eq!(slipped, 0, "rays that passed through the near side of an icosphere of {subdivisions} subdivisions");
        }
    }

    #[test]
    fn refit_leaves_heap_updates_ancestors_exact_and_matches_full_build() {
        let mut mesh = make_grid(4.0, 4.0, 256, 256);
        mesh.ensure_pbvh(true);
        assert!(mesh.pbvh.valid);
        let mut hit_leaves = Vec::new();
        mesh.pbvh.query_sphere([0.2, 0.0, -0.3], 0.08, &mut hit_leaves);
        assert!(!hit_leaves.is_empty());
        assert!(
            hit_leaves.len() * 4 < mesh.pbvh.nodes.len(),
            "localized query must hit < 1/4 of nodes so BinaryHeap refit path runs (hits={}, nodes={})",
            hit_leaves.len(),
            mesh.pbvh.nodes.len()
        );

        for &li in &hit_leaves {
            let leaf = mesh.pbvh.leaves[li as usize];
            let mut b = mesh.pbvh.leaf_aabb(li as usize);
            for v in leaf.vert_start..(leaf.vert_start + leaf.vert_count) {
                mesh.geom.py[v as usize] += 0.35;
                b.expand_point([mesh.geom.px[v as usize], mesh.geom.py[v as usize], mesh.geom.pz[v as usize]]);
            }
            mesh.pbvh.set_leaf_aabb(li as usize, b);
        }
        let mut reference = mesh.pbvh.clone();
        reference.refit_hierarchy();
        mesh.pbvh.refit_leaves(&hit_leaves);
        assert!(
            mesh.pbvh.last_refit_nodes > 0 && mesh.pbvh.last_refit_nodes < mesh.pbvh.nodes.len(),
            "BinaryHeap refit must visit strictly fewer than all nodes (visited={}, total={})",
            mesh.pbvh.last_refit_nodes,
            mesh.pbvh.nodes.len()
        );
        for i in 0..mesh.pbvh.nodes.len() {
            let a = mesh.pbvh.nodes[i].aabb;
            let b = reference.nodes[i].aabb;
            for k in 0..3 {
                assert_eq!(a.min[k], b.min[k], "node {i} min[{k}] mismatch");
                assert_eq!(a.max[k], b.max[k], "node {i} max[{k}] mismatch");
            }
        }
        let hit = mesh.pbvh.raycast(&mesh.geom, [0.2, 3.0, -0.3], [0.0, -1.0, 0.0], 10.0);
        assert!(hit.is_some(), "refitted PBVH must still hit displaced region");
        assert!(hit.unwrap().position[1] > 0.25, "raycast must hit raised surface");
    }
}
