//! Cross-Topology `Data Transfer`, Exact Topological `Dual Mesh`, & Transform Baking (`data_transfer.rs`).
//!
//! - **`transfer_mesh_data`**: Blender's `Data Transfer` modifier / operator using a spatial triangle
//!   acceleration grid + exact barycentric closest-point-on-triangle projection (`closest_point_on_tri`),
//!   transferring **Normals**, **UV0**, **Vertex Colors (`COLOR0`)**, **Skin Weights (`SKIN_INDICES4` +
//!   `SKIN_WEIGHTS4` with barycentric top-4 merge & re-normalization)**, **Sculpt Mask**, and **Face Sets**
//!   across arbitrary differing topologies (retopology, garment weight transfer, foliage normal transfer)!
//! - **`dual_mesh`**: exact topological dual of any manifold `HalfEdgeMesh` (faces -> centroid vertices,
//!   interior vertices -> ordered 1-ring dual polygons: Cube -> Octahedron, Icosphere -> Goldberg polyhedron!).
//! - **`apply_mesh_transform`**: bakes `mesh.transform` column-major 4×4 matrix into vertex positions &
//!   exact cofactor (inverse-transpose) normals, resetting `mesh.transform` to identity.

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::geometry::GeometryStore;
use crate::own_normals;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::topology::NONE;

/// Bitmask controlling which attributes `transfer_mesh_data` copies from `source` to `target`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataTransferFlags(pub u32);

impl DataTransferFlags {
    pub const NORMALS: u32 = 1 << 0;
    pub const UV0: u32 = 1 << 1;
    pub const COLOR0: u32 = 1 << 2;
    pub const SKIN_WEIGHTS: u32 = 1 << 3;
    pub const SCULPT_MASK: u32 = 1 << 4;
    pub const FACE_SET: u32 = 1 << 5;
    pub const ALL: Self = Self(0x3F);
}

pub(crate) struct ClosestTriHit {
    pub(crate) tri: usize,
    pub(crate) bary: [f32; 3],
}

#[derive(Clone, Copy)]
struct TriBvhNode {
    min: [f32; 3],
    max: [f32; 3],
    /// Leaf (`count > 0`): start index into `tri_ids`.
    /// Internal (`count == 0`): right child node index (left child is always `node_idx + 1`).
    right_or_first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct TriBuildEntry {
    tri: u32,
    min: [f32; 3],
    max: [f32; 3],
    centroid: [f32; 3],
}

#[inline]
fn aabb_point_dist2(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let dx = (min[0] - p[0]).max(p[0] - max[0]).max(0.0);
    let dy = (min[1] - p[1]).max(p[1] - max[1]).max(0.0);
    let dz = (min[2] - p[2]).max(p[2] - max[2]).max(0.0);
    dx * dx + dy * dy + dz * dz
}

#[derive(Clone, Copy)]
struct LeafTri {
    tri: u32,
    pa: [f32; 3],
    pb: [f32; 3],
    pc: [f32; 3],
}

#[derive(Clone, Copy)]
enum TopSkeleton {
    Internal { min: [f32; 3], max: [f32; 3], left: usize, right: usize },
    Subtree(usize),
}

/// Flat DFS pre-order Binary AABB BVH over source triangles for exact O(log T) nearest-surface queries
/// at any distance and across arbitrary mixes of large and small triangles.
pub(crate) struct TriSpatialIndex<'a> {
    geom: &'a GeometryStore,
    nodes: Vec<TriBvhNode>,
    leaf_tris: Vec<LeafTri>,
}

impl<'a> TriSpatialIndex<'a> {
    const LEAF_SIZE: usize = 4;

    pub(crate) fn build(geom: &'a GeometryStore) -> Self {
        let tc = geom.tri_count();
        if tc == 0 {
            return Self { geom, nodes: Vec::new(), leaf_tris: Vec::new() };
        }
        let mut entries: Vec<TriBuildEntry> = Vec::with_capacity(tc);
        // SAFETY: `TriBuildEntry` is `Copy`; every slot `0..tc` is initialized below.
        unsafe { entries.set_len(tc) };
        let ep = entries.as_mut_ptr() as usize;
        parallel_for(tc, 4096, |start, end| {
            let dst = ep as *mut TriBuildEntry;
            for t in start..end {
                let entry = Self::make_entry(geom, t);
                // SAFETY: disjoint `[start..end)` within `0..tc`.
                unsafe { *dst.add(t) = entry };
            }
        });
        Self::build_from_entries(geom, entries)
    }

    pub(crate) fn build_subset(geom: &'a GeometryStore, tris: &[usize]) -> Self {
        let tc = tris.len();
        if tc == 0 {
            return Self { geom, nodes: Vec::new(), leaf_tris: Vec::new() };
        }
        let mut entries: Vec<TriBuildEntry> = Vec::with_capacity(tc);
        // SAFETY: `TriBuildEntry` is `Copy`; every slot `0..tc` is initialized below.
        unsafe { entries.set_len(tc) };
        let ep = entries.as_mut_ptr() as usize;
        parallel_for(tc, 4096, |start, end| {
            let dst = ep as *mut TriBuildEntry;
            for i in start..end {
                let entry = Self::make_entry(geom, tris[i]);
                // SAFETY: disjoint `[start..end)` within `0..tc`.
                unsafe { *dst.add(i) = entry };
            }
        });
        Self::build_from_entries(geom, entries)
    }

    #[inline(always)]
    fn make_entry(geom: &GeometryStore, t: usize) -> TriBuildEntry {
        let a = geom.tri_indices[t * 3] as usize;
        let b = geom.tri_indices[t * 3 + 1] as usize;
        let c = geom.tri_indices[t * 3 + 2] as usize;
        let min = [
            geom.px[a].min(geom.px[b]).min(geom.px[c]),
            geom.py[a].min(geom.py[b]).min(geom.py[c]),
            geom.pz[a].min(geom.pz[b]).min(geom.pz[c]),
        ];
        let max = [
            geom.px[a].max(geom.px[b]).max(geom.px[c]),
            geom.py[a].max(geom.py[b]).max(geom.py[c]),
            geom.pz[a].max(geom.pz[b]).max(geom.pz[c]),
        ];
        let centroid = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        TriBuildEntry { tri: t as u32, min, max, centroid }
    }

    #[inline(always)]
    fn make_leaf_tri(geom: &GeometryStore, tri: u32) -> LeafTri {
        let t = tri as usize;
        let a = geom.tri_indices[t * 3] as usize;
        let b = geom.tri_indices[t * 3 + 1] as usize;
        let c = geom.tri_indices[t * 3 + 2] as usize;
        LeafTri {
            tri,
            pa: [geom.px[a], geom.py[a], geom.pz[a]],
            pb: [geom.px[b], geom.py[b], geom.pz[b]],
            pc: [geom.px[c], geom.py[c], geom.pz[c]],
        }
    }

    fn build_from_entries(geom: &'a GeometryStore, mut entries: Vec<TriBuildEntry>) -> Self {
        let tc = entries.len();
        if tc == 0 {
            return Self { geom, nodes: Vec::new(), leaf_tris: Vec::new() };
        }
        if tc < 16_384 {
            let mut nodes = Vec::with_capacity(tc.div_ceil(2) + 1);
            let mut leaf_tris = Vec::with_capacity(tc);
            Self::build_node(geom, &mut entries, &mut nodes, &mut leaf_tris);
            return Self { geom, nodes, leaf_tris };
        }

        // Partition top 4 levels into up to 16 balanced subtrees, build all subtrees in parallel,
        // then stitch into the identical flat DFS pre-order BVH layout.
        const TOP_DEPTH: usize = 4;
        let mut skeleton: Vec<TopSkeleton> = Vec::with_capacity(32);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(1 << TOP_DEPTH);
        Self::partition_top(&mut entries, 0, TOP_DEPTH, &mut skeleton, &mut ranges);

        let n_tasks = ranges.len();
        let mut sub_nodes: Vec<Vec<TriBvhNode>> = (0..n_tasks).map(|_| Vec::new()).collect();
        let mut sub_tris: Vec<Vec<LeafTri>> = (0..n_tasks).map(|_| Vec::new()).collect();
        let entries_ptr = entries.as_mut_ptr() as usize;
        let sn_ptr = sub_nodes.as_mut_ptr() as usize;
        let st_ptr = sub_tris.as_mut_ptr() as usize;
        let ranges_ref = &ranges;
        parallel_for(n_tasks, 1, |start, end| {
            for ti in start..end {
                let (s, len) = ranges_ref[ti];
                // SAFETY: `ranges` partition `entries` into disjoint slices; `sub_nodes[ti]`/`sub_tris[ti]` are exclusive to `ti`.
                unsafe {
                    let slice = std::slice::from_raw_parts_mut((entries_ptr as *mut TriBuildEntry).add(s), len);
                    let nodes = &mut *(sn_ptr as *mut Vec<TriBvhNode>).add(ti);
                    let tris = &mut *(st_ptr as *mut Vec<LeafTri>).add(ti);
                    nodes.reserve(len.div_ceil(2) + 1);
                    tris.reserve(len);
                    Self::build_node(geom, slice, nodes, tris);
                }
            }
        });

        let total_nodes = skeleton.len().saturating_sub(n_tasks) + sub_nodes.iter().map(Vec::len).sum::<usize>();
        let mut nodes = Vec::with_capacity(total_nodes);
        let mut leaf_tris = Vec::with_capacity(tc);
        Self::stitch_top(&skeleton, 0, &sub_nodes, &sub_tris, &mut nodes, &mut leaf_tris);
        Self { geom, nodes, leaf_tris }
    }

    fn partition_top(
        slice: &mut [TriBuildEntry],
        base: usize,
        depth_left: usize,
        skeleton: &mut Vec<TopSkeleton>,
        ranges: &mut Vec<(usize, usize)>,
    ) -> usize {
        if depth_left == 0 || slice.len() <= Self::LEAF_SIZE {
            let task_id = ranges.len();
            ranges.push((base, slice.len()));
            let idx = skeleton.len();
            skeleton.push(TopSkeleton::Subtree(task_id));
            return idx;
        }
        let mut bmin = slice[0].min;
        let mut bmax = slice[0].max;
        let mut cmin = slice[0].centroid;
        let mut cmax = slice[0].centroid;
        for e in slice.iter().skip(1) {
            for k in 0..3 {
                bmin[k] = bmin[k].min(e.min[k]);
                bmax[k] = bmax[k].max(e.max[k]);
                cmin[k] = cmin[k].min(e.centroid[k]);
                cmax[k] = cmax[k].max(e.centroid[k]);
            }
        }
        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[1] > ext[0] && ext[1] >= ext[2] {
            1usize
        } else if ext[2] > ext[0] {
            2usize
        } else {
            0usize
        };
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
        let idx = skeleton.len();
        skeleton.push(TopSkeleton::Internal { min: bmin, max: bmax, left: 0, right: 0 });
        let (left_slice, right_slice) = slice.split_at_mut(mid);
        let left = Self::partition_top(left_slice, base, depth_left - 1, skeleton, ranges);
        let right = Self::partition_top(right_slice, base + mid, depth_left - 1, skeleton, ranges);
        skeleton[idx] = TopSkeleton::Internal { min: bmin, max: bmax, left, right };
        idx
    }

    fn stitch_top(
        skeleton: &[TopSkeleton],
        idx: usize,
        sub_nodes: &[Vec<TriBvhNode>],
        sub_tris: &[Vec<LeafTri>],
        nodes: &mut Vec<TriBvhNode>,
        leaf_tris: &mut Vec<LeafTri>,
    ) {
        match skeleton[idx] {
            TopSkeleton::Internal { min, max, left, right } => {
                let node_idx = nodes.len();
                nodes.push(TriBvhNode { min, max, right_or_first: 0, count: 0 });
                Self::stitch_top(skeleton, left, sub_nodes, sub_tris, nodes, leaf_tris);
                let right_idx = nodes.len() as u32;
                nodes[node_idx].right_or_first = right_idx;
                Self::stitch_top(skeleton, right, sub_nodes, sub_tris, nodes, leaf_tris);
            }
            TopSkeleton::Subtree(ti) => {
                let node_base = nodes.len() as u32;
                let tri_base = leaf_tris.len() as u32;
                leaf_tris.extend_from_slice(&sub_tris[ti]);
                nodes.extend(sub_nodes[ti].iter().map(|n| TriBvhNode {
                    min: n.min,
                    max: n.max,
                    right_or_first: n.right_or_first + if n.count > 0 { tri_base } else { node_base },
                    count: n.count,
                }));
            }
        }
    }

    fn build_node(
        geom: &GeometryStore,
        slice: &mut [TriBuildEntry],
        nodes: &mut Vec<TriBvhNode>,
        leaf_tris: &mut Vec<LeafTri>,
    ) -> ([f32; 3], [f32; 3]) {
        let mut bmin = slice[0].min;
        let mut bmax = slice[0].max;
        let mut cmin = slice[0].centroid;
        let mut cmax = slice[0].centroid;
        for e in slice.iter().skip(1) {
            for k in 0..3 {
                bmin[k] = bmin[k].min(e.min[k]);
                bmax[k] = bmax[k].max(e.max[k]);
                cmin[k] = cmin[k].min(e.centroid[k]);
                cmax[k] = cmax[k].max(e.centroid[k]);
            }
        }
        if slice.len() <= Self::LEAF_SIZE {
            let first = leaf_tris.len() as u32;
            for e in slice.iter() {
                leaf_tris.push(Self::make_leaf_tri(geom, e.tri));
            }
            nodes.push(TriBvhNode {
                min: bmin,
                max: bmax,
                right_or_first: first,
                count: slice.len() as u32,
            });
            return (bmin, bmax);
        }

        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[1] > ext[0] && ext[1] >= ext[2] {
            1usize
        } else if ext[2] > ext[0] {
            2usize
        } else {
            0usize
        };
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));

        let node_idx = nodes.len();
        nodes.push(TriBvhNode { min: bmin, max: bmax, right_or_first: 0, count: 0 });
        let (left_slice, right_slice) = slice.split_at_mut(mid);
        Self::build_node(geom, left_slice, nodes, leaf_tris);
        let right_idx = nodes.len() as u32;
        nodes[node_idx].right_or_first = right_idx;
        Self::build_node(geom, right_slice, nodes, leaf_tris);
        (bmin, bmax)
    }

    pub(crate) fn nearest(&self, p: [f32; 3], max_dist: Option<f32>) -> Option<ClosestTriHit> {
        self.nearest_inner(p, max_dist).0
    }

    #[cfg(test)]
    pub(crate) fn nearest_counted(&self, p: [f32; 3], max_dist: Option<f32>) -> (Option<ClosestTriHit>, usize) {
        self.nearest_inner(p, max_dist)
    }

    fn nearest_inner(&self, p: [f32; 3], max_dist: Option<f32>) -> (Option<ClosestTriHit>, usize) {
        if self.nodes.is_empty() {
            return (None, 0);
        }
        let mut best_d2 = match max_dist {
            Some(d) if d < 0.0 => return (None, 0),
            Some(d) => d * d,
            None => f32::INFINITY,
        };
        let root_lb = aabb_point_dist2(p, self.nodes[0].min, self.nodes[0].max);
        if root_lb >= best_d2 {
            return (None, 0);
        }
        let mut best_tri = usize::MAX;
        let mut best_bary = [1.0, 0.0, 0.0];
        let mut tested = 0usize;

        let mut stack = [(0u32, 0.0f32); 64];
        let mut overflow: Vec<(u32, f32)> = Vec::new();
        let mut sp = 0usize;
        let mut cur = Some((0u32, root_lb));

        while let Some((mut idx, mut lb_d2)) = cur {
            loop {
                if lb_d2 >= best_d2 {
                    break;
                }
                let node = self.nodes[idx as usize];
                if node.count > 0 {
                    let first = node.right_or_first as usize;
                    let end = first + node.count as usize;
                    for lt in &self.leaf_tris[first..end] {
                        tested += 1;
                        let (d2, bary) = closest_point_on_triangle(p, lt.pa, lt.pb, lt.pc);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_tri = lt.tri as usize;
                            best_bary = bary;
                        }
                    }
                    break;
                }
                let left_idx = idx + 1;
                let right_idx = node.right_or_first;
                let dl = aabb_point_dist2(p, self.nodes[left_idx as usize].min, self.nodes[left_idx as usize].max);
                let dr = aabb_point_dist2(p, self.nodes[right_idx as usize].min, self.nodes[right_idx as usize].max);

                let (near_idx, near_d2, far_idx, far_d2) = if dl <= dr {
                    (left_idx, dl, right_idx, dr)
                } else {
                    (right_idx, dr, left_idx, dl)
                };
                if far_d2 < best_d2 {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = (far_idx, far_d2);
                        sp += 1;
                    } else {
                        overflow.push((far_idx, far_d2));
                    }
                }
                if near_d2 < best_d2 {
                    idx = near_idx;
                    lb_d2 = near_d2;
                } else {
                    break;
                }
            }
            cur = if let Some(entry) = overflow.pop() {
                Some(entry)
            } else if sp > 0 {
                sp -= 1;
                Some(stack[sp])
            } else {
                None
            };
        }

        let hit = (best_tri != usize::MAX).then_some(ClosestTriHit { tri: best_tri, bary: best_bary });
        (hit, tested)
    }

    #[inline]
    fn tri_dist2(&self, t: usize, p: [f32; 3]) -> (f32, [f32; 3]) {
        let g = self.geom;
        let a = g.tri_indices[t * 3] as usize;
        let b = g.tri_indices[t * 3 + 1] as usize;
        let c = g.tri_indices[t * 3 + 2] as usize;
        let pa = [g.px[a], g.py[a], g.pz[a]];
        let pb = [g.px[b], g.py[b], g.pz[b]];
        let pc = [g.px[c], g.py[c], g.pz[c]];
        closest_point_on_triangle(p, pa, pb, pc)
    }
}

fn mix_uvs(corners: [[f32; 2]; 3], w: [f32; 3]) -> [f32; 2] {
    [0, 1].map(|k| corners[0][k] * w[0] + corners[1][k] * w[1] + corners[2][k] * w[2])
}

/// Gives every triangle corner of `target` the UVs of the indexed surface below it, on the side of a
/// seam that the triangle is on. `from` has the UVs of that surface per triangle corner. Corners further than `max_distance` keep theirs.
fn transfer_corner_uvs(from: &[[f32; 2]], target: &mut Mesh, index: &TriSpatialIndex<'_>, max_distance: Option<f32>) {
    let mut uvs = target.extract_triangle_uvs();
    let geom = &target.geom;
    let out = uvs.as_mut_ptr() as usize;
    parallel_for(geom.tri_count(), 256, |begin, end| {
        for t in begin..end {
            let points = [0, 1, 2].map(|k| geom.vertex_pos(geom.tri_indices[t * 3 + k]));
            let middle = [0, 1, 2].map(|k| (points[0][k] + points[1][k] + points[2][k]) / 3.0);
            for (k, p) in points.into_iter().enumerate() {
                let inward = [0, 1, 2].map(|k| p[k] + (middle[k] - p[k]) * 0.02);
                let Some(hit) = index.nearest(inward, max_distance) else { continue };
                let (_, weights) = index.tri_dist2(hit.tri, p);
                let uv = mix_uvs([0, 1, 2].map(|k| from[hit.tri * 3 + k]), weights);
                // SAFETY: every corner belongs to one triangle, and each triangle to one range.
                unsafe { *(out as *mut [f32; 2]).add(t * 3 + k) = uv };
            }
        }
    });
    target.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
}

/// Transfers selected attributes from `source` onto `target` via exact nearest-surface barycentric projection.
/// Returns the number of target vertices successfully projected within `max_distance`.
pub fn transfer_mesh_data(
    source: &Mesh,
    target: &mut Mesh,
    flags: DataTransferFlags,
    max_distance: Option<f32>,
) -> u32 {
    let svc = source.geom.vertex_count();
    let stc = source.geom.tri_count();
    let tvc = target.geom.vertex_count();
    if svc == 0 || stc == 0 || tvc == 0 {
        return 0;
    }
    let index = TriSpatialIndex::build(&source.geom);
    let mut hits: Vec<Option<(usize, [f32; 3])>> = Vec::with_capacity(tvc);
    // SAFETY: `Option<(usize, [f32; 3])>` is `Copy`; every slot `0..tvc` is written in `parallel_for` below.
    unsafe { hits.set_len(tvc) };
    let tpx = &target.geom.px;
    let tpy = &target.geom.py;
    let tpz = &target.geom.pz;

    // Parallel nearest-surface lookup across all target vertices!
    let hit_ptr = hits.as_mut_ptr() as usize;
    parallel_for(tvc, 256, |start, end| {
        for i in start..end {
            let p = [tpx[i], tpy[i], tpz[i]];
            let res = index.nearest(p, max_distance).map(|h| (h.tri, h.bary));
            unsafe { *(hit_ptr as *mut Option<(usize, [f32; 3])>).add(i) = res; }
        }
    });

    let matched = hits.iter().filter(|h| h.is_some()).count() as u32;
    let sg = &source.geom;

    // 1. Normals (parallel)
    if (flags.0 & DataTransferFlags::NORMALS) != 0 {
        let hits_ref = &hits;
        let tnx = target.geom.nx.as_mut_ptr() as usize;
        let tny = target.geom.ny.as_mut_ptr() as usize;
        let tnz = target.geom.nz.as_mut_ptr() as usize;
        parallel_for(tvc, 4096, |start, end| unsafe {
            let nx_out = tnx as *mut f32;
            let ny_out = tny as *mut f32;
            let nz_out = tnz as *mut f32;
            for vi in start..end {
                let Some((t, w)) = hits_ref[vi] else { continue; };
                let a = sg.tri_indices[t * 3] as usize;
                let b = sg.tri_indices[t * 3 + 1] as usize;
                let c = sg.tri_indices[t * 3 + 2] as usize;
                let nx = sg.nx[a] * w[0] + sg.nx[b] * w[1] + sg.nx[c] * w[2];
                let ny = sg.ny[a] * w[0] + sg.ny[b] * w[1] + sg.ny[c] * w[2];
                let nz = sg.nz[a] * w[0] + sg.nz[b] * w[1] + sg.nz[c] * w[2];
                let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
                *nx_out.add(vi) = nx * inv;
                *ny_out.add(vi) = ny * inv;
                *nz_out.add(vi) = nz * inv;
            }
        });
    }

    // 2. UV0. Seams need UVs per corner; so does a target that has them, as they come before those per vertex.
    if (flags.0 & DataTransferFlags::UV0) != 0 {
        let per_corner = source.attrs.uv0_corner().is_some();
        if per_corner || source.attrs.uv0_vertex().is_some() {
            let from = source.borrow_triangle_uvs();
            if per_corner || target.attrs.uv0_corner().is_some() {
                transfer_corner_uvs(&from, target, &index, max_distance);
            }
            if let AttrColumn::Vec2(dst) = target.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, tvc) {
                let hits_ref = &hits;
                let from_ref: &[[f32; 2]] = &from;
                let dst_ptr = dst.as_mut_ptr() as usize;
                parallel_for(tvc, 4096, |start, end| unsafe {
                    let out = dst_ptr as *mut [f32; 2];
                    for vi in start..end {
                        if let Some((t, w)) = hits_ref[vi] {
                            let c0 = from_ref[t * 3];
                            let c1 = from_ref[t * 3 + 1];
                            let c2 = from_ref[t * 3 + 2];
                            *out.add(vi) = [
                                c0[0] * w[0] + c1[0] * w[1] + c2[0] * w[2],
                                c0[1] * w[0] + c1[1] * w[1] + c2[1] * w[2],
                            ];
                        }
                    }
                });
            }
        }
    }

    // 3. COLOR0 (supports Vertex COLOR0 and Corner COLOR0 fallback, parallel)
    if (flags.0 & DataTransferFlags::COLOR0) != 0 {
        if let Some(src_cols) = source.attrs.color0_vertex() {
            if src_cols.len() == svc {
                if let AttrColumn::Vec4(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, tvc)
                {
                    let hits_ref = &hits;
                    let dst_ptr = dst.as_mut_ptr() as usize;
                    parallel_for(tvc, 4096, |start, end| unsafe {
                        let out = dst_ptr as *mut [f32; 4];
                        for vi in start..end {
                            let Some((t, w)) = hits_ref[vi] else { continue; };
                            let a = sg.tri_indices[t * 3] as usize;
                            let b = sg.tri_indices[t * 3 + 1] as usize;
                            let c = sg.tri_indices[t * 3 + 2] as usize;
                            let ca = src_cols[a];
                            let cb = src_cols[b];
                            let cc = src_cols[c];
                            *out.add(vi) = [
                                ca[0] * w[0] + cb[0] * w[1] + cc[0] * w[2],
                                ca[1] * w[0] + cb[1] * w[1] + cc[1] * w[2],
                                ca[2] * w[0] + cb[2] * w[1] + cc[2] * w[2],
                                ca[3] * w[0] + cb[3] * w[1] + cc[3] * w[2],
                            ];
                        }
                    });
                }
            }
        } else if let Some(AttrColumn::Vec4(src_ccols)) = source.attrs.get(AttrDomain::Corner, semantic::COLOR0) {
            if src_ccols.len() == stc * 3 {
                if let AttrColumn::Vec4(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, tvc)
                {
                    let hits_ref = &hits;
                    let dst_ptr = dst.as_mut_ptr() as usize;
                    parallel_for(tvc, 4096, |start, end| unsafe {
                        let out = dst_ptr as *mut [f32; 4];
                        for vi in start..end {
                            let Some((t, w)) = hits_ref[vi] else { continue; };
                            let c0 = src_ccols[t * 3];
                            let c1 = src_ccols[t * 3 + 1];
                            let c2 = src_ccols[t * 3 + 2];
                            *out.add(vi) = [
                                c0[0] * w[0] + c1[0] * w[1] + c2[0] * w[2],
                                c0[1] * w[0] + c1[1] * w[1] + c2[1] * w[2],
                                c0[2] * w[0] + c1[2] * w[1] + c2[2] * w[2],
                                c0[3] * w[0] + c1[3] * w[1] + c2[3] * w[2],
                            ];
                        }
                    });
                }
            }
        }
    }

    // 4. Skin Weights (SKIN_INDICES4 + SKIN_WEIGHTS4) with barycentric top-4 merge & re-normalization!
    if (flags.0 & DataTransferFlags::SKIN_WEIGHTS) != 0 {
        let s_idx = match source.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            Some(AttrColumn::U16x4(v)) if v.len() == svc => Some(v.as_slice()),
            _ => None,
        };
        let s_wts = match source.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            Some(AttrColumn::Vec4(v)) if v.len() == svc => Some(v.as_slice()),
            _ => None,
        };
        if let (Some(si), Some(sw)) = (s_idx, s_wts) {
            // Vertices out of reach of the source keep the weights they have.
            let (mut dst_i, mut dst_w) = match (
                target.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4),
                target.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4),
            ) {
                (Some(AttrColumn::U16x4(i)), Some(AttrColumn::Vec4(w))) if i.len() == tvc && w.len() == tvc => (i.clone(), w.clone()),
                _ => (vec![[0u16; 4]; tvc], vec![[0.0f32; 4]; tvc]),
            };
            let di_ptr = dst_i.as_mut_ptr() as usize;
            let dw_ptr = dst_w.as_mut_ptr() as usize;
            let hits_ref = &hits;
            parallel_for(tvc, 2048, |start, end| unsafe {
                let di = di_ptr as *mut [u16; 4];
                let dw = dw_ptr as *mut [f32; 4];
                for vi in start..end {
                    let Some((t, w)) = hits_ref[vi] else { continue; };
                    let mut out_i = [0u16; 4];
                    let mut out_w = [0.0f32; 4];
                    let tri_v = [
                        sg.tri_indices[t * 3] as usize,
                        sg.tri_indices[t * 3 + 1] as usize,
                        sg.tri_indices[t * 3 + 2] as usize,
                    ];
                    let mut acc = [(0u16, 0.0f32); 12];
                    let mut acc_len = 0usize;
                    for corner in 0..3 {
                        let bw = w[corner];
                        if bw <= 1e-6 { continue; }
                        let v = tri_v[corner];
                        let sv_w = sw[v];
                        let sv_i = si[v];
                        for slot in 0..4 {
                            let wt = sv_w[slot] * bw;
                            if wt <= 1e-6 { continue; }
                            let bid = sv_i[slot];
                            let mut found = false;
                            for entry in &mut acc[..acc_len] {
                                if entry.0 == bid {
                                    entry.1 += wt;
                                    found = true;
                                    break;
                                }
                            }
                            if !found && acc_len < 12 {
                                acc[acc_len] = (bid, wt);
                                acc_len += 1;
                            }
                        }
                    }
                    let slice = &mut acc[..acc_len];
                    let keep = acc_len.min(4);
                    // Partial top-4 selection (descending weight) avoids full 12-element sort.
                    for k in 0..keep {
                        let mut best = k;
                        let mut best_w = slice[k].1;
                        for j in (k + 1)..acc_len {
                            if slice[j].1 > best_w {
                                best = j;
                                best_w = slice[j].1;
                            }
                        }
                        if best != k {
                            slice.swap(k, best);
                        }
                    }
                    let mut sum = 0.0f32;
                    for k in 0..keep {
                        sum += slice[k].1;
                    }
                    if sum > 1e-6 {
                        let inv = 1.0 / sum;
                        for k in 0..keep {
                            out_i[k] = slice[k].0;
                            out_w[k] = slice[k].1 * inv;
                        }
                    }
                    *di.add(vi) = out_i;
                    *dw.add(vi) = out_w;
                }
            });
            target.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(dst_i));
            target.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(dst_w));
        }
    }

    // 5. Sculpt Mask (parallel)
    if (flags.0 & DataTransferFlags::SCULPT_MASK) != 0 {
        if let Some(src_mask) = source.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK) {
            if src_mask.len() == svc {
                if let AttrColumn::F32(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrType::F32, tvc)
                {
                    let hits_ref = &hits;
                    let dst_ptr = dst.as_mut_ptr() as usize;
                    parallel_for(tvc, 4096, |start, end| unsafe {
                        let out = dst_ptr as *mut f32;
                        for vi in start..end {
                            let Some((t, w)) = hits_ref[vi] else { continue; };
                            let a = sg.tri_indices[t * 3] as usize;
                            let b = sg.tri_indices[t * 3 + 1] as usize;
                            let c = sg.tri_indices[t * 3 + 2] as usize;
                            *out.add(vi) = (src_mask[a] * w[0] + src_mask[b] * w[1] + src_mask[c] * w[2]).clamp(0.0, 1.0);
                        }
                    });
                }
            }
        }
    }

    // 6. Face Sets (parallel nearest-surface query across target triangles)
    if (flags.0 & DataTransferFlags::FACE_SET) != 0 {
        if let Some(src_fs) = source.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET) {
            let ttc = target.geom.tri_count();
            let tfc = target.topo.as_ref().map(|t| t.face_alive.len()).unwrap_or(ttc).max(ttc);
            let mut tri_fs: Vec<Option<i32>> = Vec::with_capacity(ttc);
            // SAFETY: `Option<i32>` is `Copy`; every slot `0..ttc` is initialized in `parallel_for` below.
            unsafe { tri_fs.set_len(ttc) };
            let tf_ptr = tri_fs.as_mut_ptr() as usize;
            let tg = &target.geom;
            parallel_for(ttc, 256, |start, end| unsafe {
                let dst = tf_ptr as *mut Option<i32>;
                for t in start..end {
                    let a = tg.tri_indices[t * 3] as usize;
                    let b = tg.tri_indices[t * 3 + 1] as usize;
                    let c = tg.tri_indices[t * 3 + 2] as usize;
                    let cen = [
                        (tg.px[a] + tg.px[b] + tg.px[c]) * (1.0 / 3.0),
                        (tg.py[a] + tg.py[b] + tg.py[c]) * (1.0 / 3.0),
                        (tg.pz[a] + tg.pz[b] + tg.pz[c]) * (1.0 / 3.0),
                    ];
                    let val = index.nearest(cen, max_distance).and_then(|hit| {
                        let sf = sg.tri_to_face.get(hit.tri).copied().unwrap_or(hit.tri as u32) as usize;
                        src_fs.get(sf).copied()
                    });
                    *dst.add(t) = val;
                }
            });
            if let AttrColumn::I32(dst) =
                target.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, tfc)
            {
                for (t, fs_opt) in tri_fs.into_iter().enumerate() {
                    if let Some(val) = fs_opt {
                        let tf = target.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                        if tf < dst.len() {
                            dst[tf] = val;
                        }
                    }
                }
            }
        }
    }

    target.dirty.mark_all_dirty(tvc as u32);
    matched
}

/// Exact topological **Dual Mesh** (Blender Geometry Nodes `Dual Mesh` parity):
/// each live face becomes a dual vertex at its centroid, and each interior vertex
/// becomes an oriented dual polygon connecting its incident faces in cyclic order!
pub fn dual_mesh(src: &Mesh) -> Mesh {
    let mut work = src.clone();
    work.ensure_topology();
    let Some(hm) = work.topo.as_ref() else {
        return Mesh::from_parts("DualMesh", GeometryStore::with_capacity(0, 0), None);
    };
    let fc = hm.face_alive.len();
    let vc = work.geom.vertex_count();
    if fc == 0 || vc == 0 {
        return Mesh::from_parts("DualMesh", GeometryStore::with_capacity(0, 0), None);
    }

    // 1. Create one dual vertex per live face at the face centroid.
    let mut face_to_dv = vec![u32::MAX; fc];
    let mut dual_verts: Vec<[f32; 3]> = Vec::with_capacity(fc);
    let mut f_verts = Vec::with_capacity(8);
    for fu in hm.face_alive.iter_ones() {
        let f = fu as usize;
        if f >= fc {
            break;
        }
        hm.face_vertices(fu, &mut f_verts);
        if f_verts.is_empty() { continue; }
        let mut sum = [0.0f32; 3];
        for &v in &f_verts {
            let vi = v as usize;
            if vi < vc {
                sum[0] += work.geom.px[vi];
                sum[1] += work.geom.py[vi];
                sum[2] += work.geom.pz[vi];
            }
        }
        let inv = 1.0 / f_verts.len() as f32;
        face_to_dv[f] = dual_verts.len() as u32;
        dual_verts.push([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
    }

    // 2. For each interior vertex, walk outgoing half-edges around the vertex star via `radial_next(prev(he))`!
    let mut offsets = Vec::with_capacity(vc + 1);
    offsets.push(0u32);
    let mut flat = Vec::with_capacity(vc * 4);
    let mut ring_faces = Vec::with_capacity(16);
    let v_lim = vc.min(hm.vert_he.len());
    for vu in hm.vert_alive.iter_ones() {
        let v = vu as usize;
        if v >= v_lim {
            break;
        }
        let start = hm.vert_he[v];
        if start == NONE { continue; }
        ring_faces.clear();
        let mut cur = start;
        let mut closed = false;
        for _ in 0..128 {
            let f = hm.he_face[cur as usize];
            if f == NONE || (f as usize) >= fc || face_to_dv[f as usize] == u32::MAX {
                break;
            }
            ring_faces.push(face_to_dv[f as usize]);
            // Step to next outgoing half-edge around `v`: prev(cur) enters `v`, its radial twin leaves `v`!
            let prev = hm.he_prev[cur as usize];
            if prev == NONE { break; }
            let next_out = hm.he_radial_next[prev as usize];
            if next_out == NONE || next_out == prev { break; }
            if next_out == start {
                closed = true;
                break;
            }
            cur = next_out;
        }
        if closed && ring_faces.len() >= 3 {
            // Reverse ring so outward winding matches original mesh orientation.
            ring_faces.reverse();
            flat.extend_from_slice(&ring_faces);
            offsets.push(flat.len() as u32);
        }
    }

    let mut out = Mesh::from_polygons("DualMesh", &dual_verts, &offsets, &flat);
    out.recalculate_normals_outside();
    out
}

/// Bakes `mesh.transform` (column-major 4×4 matrix) directly into vertex positions & normals
/// and resets `mesh.transform` to identity (Blender `Ctrl+A -> Apply All Transforms`).
pub fn apply_mesh_transform(mesh: &mut Mesh) {
    let m = mesh.transform;
    let vc = mesh.geom.vertex_count();
    // Upper-left 3x3 cofactor matrix (inverse-transpose * det) for exact normal transformation!
    let c00 = m[5] * m[10] - m[6] * m[9];
    let c01 = m[6] * m[8] - m[4] * m[10];
    let c02 = m[4] * m[9] - m[5] * m[8];
    let c10 = m[2] * m[9] - m[1] * m[10];
    let c11 = m[0] * m[10] - m[2] * m[8];
    let c12 = m[1] * m[8] - m[0] * m[9];
    let c20 = m[1] * m[6] - m[2] * m[5];
    let c21 = m[2] * m[4] - m[0] * m[6];
    let c22 = m[0] * m[5] - m[1] * m[4];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    let n_sign = if det < 0.0 { -1.0f32 } else { 1.0f32 };
    let own_normals = own_normals::read(&mesh.geom, &mesh.attrs);
    let px_ptr = mesh.geom.px.as_mut_ptr() as usize;
    let py_ptr = mesh.geom.py.as_mut_ptr() as usize;
    let pz_ptr = mesh.geom.pz.as_mut_ptr() as usize;
    let nx_ptr = mesh.geom.nx.as_mut_ptr() as usize;
    let ny_ptr = mesh.geom.ny.as_mut_ptr() as usize;
    let nz_ptr = mesh.geom.nz.as_mut_ptr() as usize;
    parallel_for(vc, 4096, |start, end| unsafe {
        let px = px_ptr as *mut f32;
        let py = py_ptr as *mut f32;
        let pz = pz_ptr as *mut f32;
        let nx_p = nx_ptr as *mut f32;
        let ny_p = ny_ptr as *mut f32;
        let nz_p = nz_ptr as *mut f32;
        for i in start..end {
            let (x, y, z) = (*px.add(i), *py.add(i), *pz.add(i));
            *px.add(i) = m[0] * x + m[4] * y + m[8] * z + m[12];
            *py.add(i) = m[1] * x + m[5] * y + m[9] * z + m[13];
            *pz.add(i) = m[2] * x + m[6] * y + m[10] * z + m[14];

            let (nx, ny, nz) = (*nx_p.add(i), *ny_p.add(i), *nz_p.add(i));
            let rnx = (c00 * nx + c10 * ny + c20 * nz) * n_sign;
            let rny = (c01 * nx + c11 * ny + c21 * nz) * n_sign;
            let rnz = (c02 * nx + c12 * ny + c22 * nz) * n_sign;
            let inv = 1.0 / (rnx * rnx + rny * rny + rnz * rnz).sqrt().max(1e-12);
            *nx_p.add(i) = rnx * inv;
            *ny_p.add(i) = rny * inv;
            *nz_p.add(i) = rnz * inv;
        }
    });
    if det < 0.0 {
        // Flip triangle winding if negative scale mirrored the mesh!
        let tc = mesh.geom.tri_count();
        for t in 0..tc {
            mesh.geom.tri_indices.swap(t * 3 + 1, t * 3 + 2);
        }
        mesh.topo = None;
    }
    if let Some(mut normals) = own_normals {
        for n in &mut normals {
            let [x, y, z] = *n;
            *n = [c00 * x + c10 * y + c20 * z, c01 * x + c11 * y + c21 * z, c02 * x + c12 * y + c22 * z].map(|c| c * n_sign);
        }
        if det < 0.0 {
            normals.chunks_exact_mut(3).for_each(|corners| corners.swap(1, 2));
        }
        own_normals::write(&mesh.geom, &mut mesh.attrs, &normals);
    }
    mesh.transform = Mesh::IDENTITY_MAT4;
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
}

/// Exact Christer Ericson (Real-Time Collision Detection §5.1.5) closest point on triangle `(a, b, c)`
/// returning `(squared_distance, [w_a, w_b, w_c])`.
#[inline]
pub fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    closest_point_on_triangle_edges(p, a, sub3(b, a), sub3(c, a))
}

/// Exact Christer Ericson (§5.1.5) closest point on triangle `(a, a + ab, a + ac)` when edges are already cached.
#[inline]
pub(crate) fn closest_point_on_triangle_edges(
    p: [f32; 3],
    a: [f32; 3],
    ab: [f32; 3],
    ac: [f32; 3],
) -> (f32, [f32; 3]) {
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dot3(ap, ap), [1.0, 0.0, 0.0]);
    }
    let bp = sub3(ap, ab);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dot3(bp, bp), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let d = [ap[0] - ab[0] * v, ap[1] - ab[1] * v, ap[2] - ab[2] * v];
        return (dot3(d, d), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(ap, ac);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dot3(cp, cp), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let d = [ap[0] - ac[0] * w, ap[1] - ac[1] * w, ap[2] - ac[2] * w];
        return (dot3(d, d), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let bc = sub3(ac, ab);
        let d = [bp[0] - bc[0] * w, bp[1] - bc[1] * w, bp[2] - bc[2] * w];
        return (dot3(d, d), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = (1.0 - v - w).max(0.0);
    let d = [
        ap[0] - ab[0] * v - ac[0] * w,
        ap[1] - ab[1] * v - ac[1] * w,
        ap[2] - ab[2] * v - ac[2] * w,
    ];
    (dot3(d, d), [u, v, w])
}

#[inline] fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn vertices_out_of_reach_keep_their_weights() {
        let weigh = |mesh: &mut Mesh, bone: u16| {
            let n = mesh.geom.vertex_count();
            mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(vec![[bone, 0, 0, 0]; n]));
            mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(vec![[1.0, 0.0, 0.0, 0.0]; n]));
        };
        let (mut source, mut target) = (primitives::make_cube(2.0), primitives::make_cube(2.0));
        target.geom.px.iter_mut().filter(|x| **x > 0.0).for_each(|x| *x += 5.0);
        weigh(&mut source, 7);
        weigh(&mut target, 3);
        transfer_mesh_data(&source, &mut target, DataTransferFlags(DataTransferFlags::SKIN_WEIGHTS), Some(0.1));
        let Some(AttrColumn::U16x4(bones)) = target.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(weights)) = target.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        for (v, x) in target.geom.px.iter().enumerate() {
            assert_eq!(bones[v][0], if *x > 0.0 { 3 } else { 7 });
            assert!((weights[v][0] - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn tri_spatial_index_bvh_matches_bruteforce_and_scales_sublinearly_at_near_and_far_distances() {
        let dense = primitives::make_icosphere(1.0, 5); // 20,480 tris
        let index = TriSpatialIndex::build(&dense.geom);
        let queries = [
            [0.01f32, -0.02, 1.02],
            [0.5, 0.5, 0.5],
            [60.0, -45.0, 30.0],
        ];
        for &q in &queries {
            let (hit, tested) = index.nearest_counted(q, None);
            let hit = hit.expect("nearest triangle must exist");
            assert!(
                tested < dense.geom.tri_count() / 25,
                "TriSpatialIndex BVH must prune >96% of triangles for {q:?}, tested {tested} of {}",
                dense.geom.tri_count()
            );
            let (got_d2, _) = index.tri_dist2(hit.tri, q);
            let mut brute_d2 = f32::INFINITY;
            for t in 0..dense.geom.tri_count() {
                let (td2, _) = index.tri_dist2(t, q);
                if td2 < brute_d2 {
                    brute_d2 = td2;
                }
            }
            assert!(
                (got_d2 - brute_d2).abs() <= 1e-4 * brute_d2.max(1.0),
                "BVH d2={got_d2} drifted from brute_d2={brute_d2} for {q:?}"
            );
        }
    }
}
