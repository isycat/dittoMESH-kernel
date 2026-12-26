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

use std::collections::HashMap;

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

/// Fast uniform spatial hash over source triangles for $O(1)$ local nearest-surface queries.
pub(crate) struct TriSpatialIndex<'a> {
    geom: &'a GeometryStore,
    cell: f32,
    grid: HashMap<(i32, i32, i32), Vec<u32>>,
    /// Triangles too large to be entered in every cell they cross. Every query looks at them all.
    large: Vec<u32>,
    all_tris: usize,
}

impl<'a> TriSpatialIndex<'a> {
    pub(crate) fn build(geom: &'a GeometryStore) -> Self {
        let tc = geom.tri_count();
        let ext = geom.aabb.extent();
        let diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-3);
        let target_cells = (tc as f32).cbrt().clamp(4.0, 48.0);
        let cell = (diag / target_cells).max(1e-4);
        let inv = 1.0 / cell;
        let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(tc.min(65536));
        let mut large = Vec::new();
        for t in 0..tc {
            let a = geom.tri_indices[t * 3] as usize;
            let b = geom.tri_indices[t * 3 + 1] as usize;
            let c = geom.tri_indices[t * 3 + 2] as usize;
            let min_x = (geom.px[a].min(geom.px[b]).min(geom.px[c]) * inv).floor() as i32;
            let max_x = (geom.px[a].max(geom.px[b]).max(geom.px[c]) * inv).floor() as i32;
            let min_y = (geom.py[a].min(geom.py[b]).min(geom.py[c]) * inv).floor() as i32;
            let max_y = (geom.py[a].max(geom.py[b]).max(geom.py[c]) * inv).floor() as i32;
            let min_z = (geom.pz[a].min(geom.pz[b]).min(geom.pz[c]) * inv).floor() as i32;
            let max_z = (geom.pz[a].max(geom.pz[b]).max(geom.pz[c]) * inv).floor() as i32;
            if (max_x - min_x).max(max_y - min_y).max(max_z - min_z) > 6 {
                large.push(t as u32);
                continue;
            }
            for cz in min_z..=max_z {
                for cy in min_y..=max_y {
                    for cx in min_x..=max_x {
                        grid.entry((cx, cy, cz)).or_default().push(t as u32);
                    }
                }
            }
        }
        Self { geom, cell, grid, large, all_tris: tc }
    }

    pub(crate) fn nearest(&self, p: [f32; 3], max_dist: Option<f32>) -> Option<ClosestTriHit> {
        if self.all_tris == 0 {
            return None;
        }
        let inv = 1.0 / self.cell;
        let cx = (p[0] * inv).floor() as i32;
        let cy = (p[1] * inv).floor() as i32;
        let cz = (p[2] * inv).floor() as i32;
        let mut best_d2 = max_dist.map(|d| d * d).unwrap_or(f32::INFINITY);
        let mut best_tri = usize::MAX;
        let mut best_bary = [1.0, 0.0, 0.0];

        for &t in &self.large {
            let (d2, bary) = self.tri_dist2(t as usize, p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_tri = t as usize;
                best_bary = bary;
            }
        }
        // Look in shells around the point until the next can't hold anything closer.
        let mut proven = false;
        let mut in_reach = false;
        for r in 0..=10i32 {
            let min_shell_d = ((r - 1).max(0) as f32) * self.cell;
            proven = min_shell_d * min_shell_d >= best_d2;
            if proven || (r > 4 && !in_reach) {
                break;
            }
            for dz in -r..=r {
                for dy in -r..=r {
                    for dx in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r && dz.abs() != r {
                            continue;
                        }
                        if let Some(bucket) = self.grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            in_reach = true;
                            for &ti in bucket {
                                let t = ti as usize;
                                let (d2, bary) = self.tri_dist2(t, p);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_tri = t;
                                    best_bary = bary;
                                }
                            }
                        }
                    }
                }
            }
        }
        // With nothing near, only a look at everything finds the closest.
        if !proven {
            for t in 0..self.all_tris {
                let (d2, bary) = self.tri_dist2(t, p);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_tri = t;
                    best_bary = bary;
                }
            }
        }
        if best_tri == usize::MAX {
            None
        } else {
            Some(ClosestTriHit { tri: best_tri, bary: best_bary })
        }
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
    let mut hits: Vec<Option<(usize, [f32; 3])>> = vec![None; tvc];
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

    // 1. Normals
    if (flags.0 & DataTransferFlags::NORMALS) != 0 {
        for (vi, h) in hits.iter().enumerate() {
            let Some((t, w)) = *h else { continue; };
            let a = sg.tri_indices[t * 3] as usize;
            let b = sg.tri_indices[t * 3 + 1] as usize;
            let c = sg.tri_indices[t * 3 + 2] as usize;
            let nx = sg.nx[a] * w[0] + sg.nx[b] * w[1] + sg.nx[c] * w[2];
            let ny = sg.ny[a] * w[0] + sg.ny[b] * w[1] + sg.ny[c] * w[2];
            let nz = sg.nz[a] * w[0] + sg.nz[b] * w[1] + sg.nz[c] * w[2];
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
            target.geom.nx[vi] = nx / l;
            target.geom.ny[vi] = ny / l;
            target.geom.nz[vi] = nz / l;
        }
    }

    // 2. UV0. Seams need UVs per corner; so does a target that has them, as they come before those per vertex.
    if (flags.0 & DataTransferFlags::UV0) != 0 {
        let per_corner = source.attrs.uv0_corner().is_some();
        if per_corner || source.attrs.uv0_vertex().is_some() {
            let from = source.extract_triangle_uvs();
            if per_corner || target.attrs.uv0_corner().is_some() {
                transfer_corner_uvs(&from, target, &index, max_distance);
            }
            if let AttrColumn::Vec2(dst) = target.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, tvc) {
                for (uv, hit) in dst.iter_mut().zip(&hits) {
                    if let Some((t, w)) = *hit {
                        *uv = mix_uvs([0, 1, 2].map(|k| from[t * 3 + k]), w);
                    }
                }
            }
        }
    }

    // 3. COLOR0 (supports Vertex COLOR0 and Corner COLOR0 fallback)
    if (flags.0 & DataTransferFlags::COLOR0) != 0 {
        if let Some(src_cols) = source.attrs.color0_vertex().map(|s| s.to_vec()) {
            if src_cols.len() == svc {
                if let AttrColumn::Vec4(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, tvc)
                {
                    for (vi, h) in hits.iter().enumerate() {
                        let Some((t, w)) = *h else { continue; };
                        let a = sg.tri_indices[t * 3] as usize;
                        let b = sg.tri_indices[t * 3 + 1] as usize;
                        let c = sg.tri_indices[t * 3 + 2] as usize;
                        let mut out = [0.0f32; 4];
                        for k in 0..4 {
                            out[k] = src_cols[a][k] * w[0] + src_cols[b][k] * w[1] + src_cols[c][k] * w[2];
                        }
                        dst[vi] = out;
                    }
                }
            }
        } else if let Some(AttrColumn::Vec4(src_ccols)) = source.attrs.get(AttrDomain::Corner, semantic::COLOR0) {
            if src_ccols.len() == stc * 3 {
                let src_ccols = src_ccols.clone();
                if let AttrColumn::Vec4(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, tvc)
                {
                    for (vi, h) in hits.iter().enumerate() {
                        let Some((t, w)) = *h else { continue; };
                        let c0 = src_ccols[t * 3];
                        let c1 = src_ccols[t * 3 + 1];
                        let c2 = src_ccols[t * 3 + 2];
                        let mut out = [0.0f32; 4];
                        for k in 0..4 {
                            out[k] = c0[k] * w[0] + c1[k] * w[1] + c2[k] * w[2];
                        }
                        dst[vi] = out;
                    }
                }
            }
        }
    }

    // 4. Skin Weights (SKIN_INDICES4 + SKIN_WEIGHTS4) with barycentric top-4 merge & re-normalization!
    if (flags.0 & DataTransferFlags::SKIN_WEIGHTS) != 0 {
        let s_idx = match source.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            Some(AttrColumn::U16x4(v)) if v.len() == svc => Some(v.clone()),
            _ => None,
        };
        let s_wts = match source.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            Some(AttrColumn::Vec4(v)) if v.len() == svc => Some(v.clone()),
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
            for (vi, h) in hits.iter().enumerate() {
                let Some((t, w)) = *h else { continue; };
                (dst_i[vi], dst_w[vi]) = ([0; 4], [0.0; 4]);
                let tri_v = [
                    sg.tri_indices[t * 3] as usize,
                    sg.tri_indices[t * 3 + 1] as usize,
                    sg.tri_indices[t * 3 + 2] as usize,
                ];
                let mut acc: Vec<(u16, f32)> = Vec::with_capacity(12);
                for corner in 0..3 {
                    let bw = w[corner];
                    if bw <= 1e-6 { continue; }
                    let v = tri_v[corner];
                    for slot in 0..4 {
                        let wt = sw[v][slot] * bw;
                        if wt <= 1e-6 { continue; }
                        let bid = si[v][slot];
                        if let Some(e) = acc.iter_mut().find(|x| x.0 == bid) {
                            e.1 += wt;
                        } else {
                            acc.push((bid, wt));
                        }
                    }
                }
                acc.sort_by(|a, b| b.1.total_cmp(&a.1));
                acc.truncate(4);
                let sum: f32 = acc.iter().map(|x| x.1).sum();
                if sum > 1e-6 {
                    for (k, &(bid, wt)) in acc.iter().enumerate() {
                        dst_i[vi][k] = bid;
                        dst_w[vi][k] = wt / sum;
                    }
                }
            }
            target.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(dst_i));
            target.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(dst_w));
        }
    }

    // 5. Sculpt Mask
    if (flags.0 & DataTransferFlags::SCULPT_MASK) != 0 {
        if let Some(src_mask) = source.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).map(|s| s.to_vec()) {
            if src_mask.len() == svc {
                if let AttrColumn::F32(dst) =
                    target.attrs.ensure_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrType::F32, tvc)
                {
                    for (vi, h) in hits.iter().enumerate() {
                        let Some((t, w)) = *h else { continue; };
                        let a = sg.tri_indices[t * 3] as usize;
                        let b = sg.tri_indices[t * 3 + 1] as usize;
                        let c = sg.tri_indices[t * 3 + 2] as usize;
                        dst[vi] = (src_mask[a] * w[0] + src_mask[b] * w[1] + src_mask[c] * w[2]).clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    // 6. Face Sets
    if (flags.0 & DataTransferFlags::FACE_SET) != 0 {
        if let Some(src_fs) = source.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET).map(|s| s.to_vec()) {
            let ttc = target.geom.tri_count();
            let tfc = target.topo.as_ref().map(|t| t.face_alive.len()).unwrap_or(ttc).max(ttc);
            if let AttrColumn::I32(dst) =
                target.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, tfc)
            {
                for t in 0..ttc {
                    let a = target.geom.tri_indices[t * 3] as usize;
                    let b = target.geom.tri_indices[t * 3 + 1] as usize;
                    let c = target.geom.tri_indices[t * 3 + 2] as usize;
                    let cen = [
                        (target.geom.px[a] + target.geom.px[b] + target.geom.px[c]) / 3.0,
                        (target.geom.py[a] + target.geom.py[b] + target.geom.py[c]) / 3.0,
                        (target.geom.pz[a] + target.geom.pz[b] + target.geom.pz[c]) / 3.0,
                    ];
                    if let Some(hit) = index.nearest(cen, max_distance) {
                        let sf = sg.tri_to_face.get(hit.tri).copied().unwrap_or(hit.tri as u32) as usize;
                        let tf = target.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                        if sf < src_fs.len() && tf < dst.len() {
                            dst[tf] = src_fs[sf];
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
    for f in 0..fc {
        if !hm.face_alive.get(f) { continue; }
        hm.face_vertices(f as u32, &mut f_verts);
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
    let mut offsets = vec![0u32];
    let mut flat = Vec::new();
    for v in 0..vc {
        if v >= hm.vert_he.len() || !hm.vert_alive.get(v) { continue; }
        let start = hm.vert_he[v];
        if start == NONE { continue; }
        let mut ring_faces = Vec::new();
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

    for i in 0..vc {
        let (x, y, z) = (mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]);
        mesh.geom.px[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
        mesh.geom.py[i] = m[1] * x + m[5] * y + m[9] * z + m[13];
        mesh.geom.pz[i] = m[2] * x + m[6] * y + m[10] * z + m[14];

        let (nx, ny, nz) = (mesh.geom.nx[i], mesh.geom.ny[i], mesh.geom.nz[i]);
        let rnx = (c00 * nx + c10 * ny + c20 * nz) * n_sign;
        let rny = (c01 * nx + c11 * ny + c21 * nz) * n_sign;
        let rnz = (c02 * nx + c12 * ny + c22 * nz) * n_sign;
        let nl = (rnx * rnx + rny * rny + rnz * rnz).sqrt().max(1e-12);
        mesh.geom.nx[i] = rnx / nl;
        mesh.geom.ny[i] = rny / nl;
        mesh.geom.nz[i] = rnz / nl;
    }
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
pub fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (dist2(p, a), [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (dist2(p, b), [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let q = [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
        return (dist2(p, q), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (dist2(p, c), [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let q = [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
        return (dist2(p, q), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let q = [b[0] + (c[0] - b[0]) * w, b[1] + (c[1] - b[1]) * w, b[2] + (c[2] - b[2]) * w];
        return (dist2(p, q), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = (1.0 - v - w).max(0.0);
    let q = [a[0] * u + b[0] * v + c[0] * w, a[1] * u + b[1] * v + c[1] * w, a[2] * u + b[2] * v + c[2] * w];
    (dist2(p, q), [u, v, w])
}

#[inline] fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d)
}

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
}
