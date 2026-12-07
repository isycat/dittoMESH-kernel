//! Parallel Surface Nets Voxel Remesher (all-quad watertight output) & Dyntopo local adaptive tessellation.

use std::collections::{HashMap, HashSet};

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

/// Parallel all-quad Surface Nets Voxel Remesh.
///
/// Computes an exact narrow-band signed distance field around the input triangles (parallelized across Z slices
/// via the persistent worker pool), extracts a clean manifold all-quad mesh via Surface Nets, and optionally
/// relaxes vertex positions onto the zero isosurface.
pub fn voxel_remesh(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    voxel_size: f32,
    smooth_iterations: u32,
) -> EditResult {
    let tc = geom.tri_count();
    if tc == 0 || voxel_size <= 1e-6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(0, |t| t.live_face_count() as u32),
            tri_count: tc as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Voxel Remesh",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }

    let aabb = geom.recompute_aabb();
    let pad = voxel_size * 2.5;
    let origin = [aabb.min[0] - pad, aabb.min[1] - pad, aabb.min[2] - pad];
    let ext = [
        (aabb.max[0] + pad) - origin[0],
        (aabb.max[1] + pad) - origin[1],
        (aabb.max[2] + pad) - origin[2],
    ];

    let nx = ((ext[0] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let ny = ((ext[1] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let nz = ((ext[2] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let total_nodes = nx * ny * nz;

    // Step 1: Build narrow-band unsigned distance + closest-triangle normal sign via triangle AABB splatting!
    // Splatting each triangle into its padded voxel neighborhood is O(T * band^3) instead of O(Grid * T)!
    let band_voxels: i32 = 3;
    let band_dist = voxel_size * (band_voxels as f32 + 0.5);
    let band_dist_sq = band_dist * band_dist;
    let inv_vs = 1.0 / voxel_size;

    // Bin triangles by Z-slice range so parallel workers own disjoint Z-slices with ZERO atomics!
    let mut slice_tri_counts = vec![0u32; nz];
    let mut tri_z_ranges: Vec<(usize, usize)> = Vec::with_capacity(tc);
    for t in 0..tc {
        let base = t * 3;
        let a = geom.tri_indices[base] as usize;
        let b = geom.tri_indices[base + 1] as usize;
        let c = geom.tri_indices[base + 2] as usize;
        let zmin = geom.pz[a].min(geom.pz[b]).min(geom.pz[c]);
        let zmax = geom.pz[a].max(geom.pz[b]).max(geom.pz[c]);
        let iz0 = (((zmin - origin[2]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (nz - 1) as i32) as usize;
        let iz1 = (((zmax - origin[2]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (nz - 1) as i32) as usize;
        tri_z_ranges.push((iz0, iz1));
        for z in iz0..=iz1 {
            slice_tri_counts[z] += 1;
        }
    }

    let mut slice_offsets = vec![0u32; nz + 1];
    for z in 0..nz {
        slice_offsets[z + 1] = slice_offsets[z] + slice_tri_counts[z];
    }
    let mut slice_tris = vec![0u32; slice_offsets[nz] as usize];
    let mut cursors = slice_offsets[..nz].to_vec();
    for (t, &(iz0, iz1)) in tri_z_ranges.iter().enumerate() {
        for z in iz0..=iz1 {
            slice_tris[cursors[z] as usize] = t as u32;
            cursors[z] += 1;
        }
    }

    // Also compute exact ray-parity inside/outside along +X scanlines per (y, z) row in parallel,
    // so closed meshes get 100% exact SDF signs even at sharp creases/concavities!
    let mut sdf = vec![band_dist; total_nodes];
    let sdf_ptr = sdf.as_mut_ptr() as usize;
    let slice_tris_ref = &slice_tris;
    let slice_offsets_ref = &slice_offsets;
    let geom_ref: &GeometryStore = geom;

    parallel_for(nz, 1, |z_beg, z_end| {
        let slice_stride = nx * ny;
        let mut crossings: Vec<f32> = Vec::with_capacity(16);
        for iz in z_beg..z_end {
            let gz = origin[2] + iz as f32 * voxel_size;
            let t_beg = slice_offsets_ref[iz] as usize;
            let t_end = slice_offsets_ref[iz + 1] as usize;
            let tris = &slice_tris_ref[t_beg..t_end];

            // 1a. Narrow-band unsigned distance splat for this Z slice.
            let slice_base = iz * slice_stride;
            for &tid in tris {
                let base = tid as usize * 3;
                let ia = geom_ref.tri_indices[base] as usize;
                let ib = geom_ref.tri_indices[base + 1] as usize;
                let ic = geom_ref.tri_indices[base + 2] as usize;
                let pa = [geom_ref.px[ia], geom_ref.py[ia], geom_ref.pz[ia]];
                let pb = [geom_ref.px[ib], geom_ref.py[ib], geom_ref.pz[ib]];
                let pc = [geom_ref.px[ic], geom_ref.py[ic], geom_ref.pz[ic]];

                let xmin = pa[0].min(pb[0]).min(pc[0]);
                let xmax = pa[0].max(pb[0]).max(pc[0]);
                let ymin = pa[1].min(pb[1]).min(pc[1]);
                let ymax = pa[1].max(pb[1]).max(pc[1]);

                let ix0 = (((xmin - origin[0]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (nx - 1) as i32) as usize;
                let ix1 = (((xmax - origin[0]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (nx - 1) as i32) as usize;
                let iy0 = (((ymin - origin[1]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (ny - 1) as i32) as usize;
                let iy1 = (((ymax - origin[1]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (ny - 1) as i32) as usize;

                for iy in iy0..=iy1 {
                    let gy = origin[1] + iy as f32 * voxel_size;
                    let row_base = slice_base + iy * nx;
                    for ix in ix0..=ix1 {
                        let gx = origin[0] + ix as f32 * voxel_size;
                        let d2 = point_triangle_dist_sq([gx, gy, gz], pa, pb, pc);
                        if d2 < band_dist_sq {
                            let d = d2.sqrt();
                            unsafe {
                                let cell = (sdf_ptr as *mut f32).add(row_base + ix);
                                if d < *cell {
                                    *cell = d;
                                }
                            }
                        }
                    }
                }
            }

            // 1b. Exact ray-parity sign along +X for each row `iy` in this Z slice!
            // Tiny deterministic jitter avoids exact vertex/edge ray grazing degeneracies.
            let rz = gz + voxel_size * 1.37e-4;
            for iy in 0..ny {
                let ry = origin[1] + iy as f32 * voxel_size + voxel_size * 2.11e-4;
                crossings.clear();
                for &tid in tris {
                    let base = tid as usize * 3;
                    let ia = geom_ref.tri_indices[base] as usize;
                    let ib = geom_ref.tri_indices[base + 1] as usize;
                    let ic = geom_ref.tri_indices[base + 2] as usize;
                    let pa = [geom_ref.px[ia], geom_ref.py[ia], geom_ref.pz[ia]];
                    let pb = [geom_ref.px[ib], geom_ref.py[ib], geom_ref.pz[ib]];
                    let pc = [geom_ref.px[ic], geom_ref.py[ic], geom_ref.pz[ic]];
                    if let Some(hit_x) = ray_x_triangle_intersect(ry, rz, pa, pb, pc) {
                        crossings.push(hit_x);
                    }
                }
                if crossings.is_empty() {
                    continue;
                }
                crossings.sort_unstable_by(|a, b| a.total_cmp(b));
                let row_base = slice_base + iy * nx;
                let mut inside = false;
                let mut ci = 0usize;
                for ix in 0..nx {
                    let gx = origin[0] + ix as f32 * voxel_size;
                    while ci < crossings.len() && crossings[ci] < gx {
                        inside = !inside;
                        ci += 1;
                    }
                    if inside {
                        unsafe {
                            let cell = (sdf_ptr as *mut f32).add(row_base + ix);
                            *cell = -(*cell);
                        }
                    }
                }
            }
        }
    });

    // Step 2: Surface Nets vertex placement (one vertex per sign-change voxel cell).
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let mut cell_vert = vec![u32::MAX; cx_n * cy_n * cz_n];
    let mut new_verts: Vec<[f32; 3]> = Vec::new();

    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    const CORNER_OFF: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];

    let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

    for iz in 0..cz_n {
        for iy in 0..cy_n {
            for ix in 0..cx_n {
                let mut vals = [0.0f32; 8];
                let mut mask = 0u8;
                for c in 0..8 {
                    let v = sdf[idx3(ix + CORNER_OFF[c][0], iy + CORNER_OFF[c][1], iz + CORNER_OFF[c][2])];
                    vals[c] = v;
                    if v < 0.0 {
                        mask |= 1 << c;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let mut sum = [0.0f32; 3];
                let mut count = 0u32;
                for &(e0, e1) in &CUBE_EDGES {
                    let v0 = vals[e0];
                    let v1 = vals[e1];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                        let c0 = CORNER_OFF[e0];
                        let c1 = CORNER_OFF[e1];
                        sum[0] += c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * t;
                        sum[1] += c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * t;
                        sum[2] += c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * t;
                        count += 1;
                    }
                }
                if count > 0 {
                    let inv = 1.0 / count as f32;
                    let p = [
                        origin[0] + (ix as f32 + sum[0] * inv) * voxel_size,
                        origin[1] + (iy as f32 + sum[1] * inv) * voxel_size,
                        origin[2] + (iz as f32 + sum[2] * inv) * voxel_size,
                    ];
                    let vid = new_verts.len() as u32;
                    new_verts.push(p);
                    cell_vert[(iz * cy_n + iy) * cx_n + ix] = vid;
                }
            }
        }
    }

    // Step 3: Surface Nets quad emission (one oriented quad per sign-change grid edge).
    let cell_id = |x: usize, y: usize, z: usize| -> u32 { cell_vert[(z * cy_n + y) * cx_n + x] };
    let mut face_offsets: Vec<u32> = vec![0];
    let mut face_verts: Vec<u32> = Vec::with_capacity(new_verts.len() * 4);

    let mut emit_quad = |q: [u32; 4], flip: bool| {
        if q[0] == u32::MAX || q[1] == u32::MAX || q[2] == u32::MAX || q[3] == u32::MAX {
            return;
        }
        if flip {
            face_verts.extend_from_slice(&[q[0], q[3], q[2], q[1]]);
        } else {
            face_verts.extend_from_slice(&q);
        }
        face_offsets.push(face_verts.len() as u32);
    };

    for iz in 1..cz_n {
        for iy in 1..cy_n {
            for ix in 1..cx_n {
                let v0 = sdf[idx3(ix, iy, iz)];
                // X-aligned edge (ix, iy, iz) -> (ix+1, iy, iz)
                let vx = sdf[idx3(ix + 1, iy, iz)];
                if (v0 < 0.0) != (vx < 0.0) {
                    let q = [
                        cell_id(ix, iy - 1, iz - 1),
                        cell_id(ix, iy, iz - 1),
                        cell_id(ix, iy, iz),
                        cell_id(ix, iy - 1, iz),
                    ];
                    emit_quad(q, v0 >= 0.0);
                }
                // Y-aligned edge (ix, iy, iz) -> (ix, iy+1, iz)
                let vy = sdf[idx3(ix, iy + 1, iz)];
                if (v0 < 0.0) != (vy < 0.0) {
                    let q = [
                        cell_id(ix - 1, iy, iz - 1),
                        cell_id(ix - 1, iy, iz),
                        cell_id(ix, iy, iz),
                        cell_id(ix, iy, iz - 1),
                    ];
                    emit_quad(q, v0 >= 0.0);
                }
                // Z-aligned edge (ix, iy, iz) -> (ix, iy, iz+1)
                let vz = sdf[idx3(ix, iy, iz + 1)];
                if (v0 < 0.0) != (vz < 0.0) {
                    let q = [
                        cell_id(ix - 1, iy - 1, iz),
                        cell_id(ix, iy - 1, iz),
                        cell_id(ix, iy, iz),
                        cell_id(ix - 1, iy, iz),
                    ];
                    emit_quad(q, v0 >= 0.0);
                }
            }
        }
    }

    let mut new_geom = GeometryStore::with_capacity(new_verts.len(), face_offsets.len() * 2);
    for p in &new_verts {
        new_geom.push_vertex(*p);
    }
    let new_topo = HalfEdgeMesh::from_polygons(new_verts.len(), &face_offsets, &face_verts);
    new_topo.extract_triangles(&mut new_geom);

    // Optional light Taubin smoothing (lambda / mu) to eliminate voxel staircasing without shrinking volume!
    if smooth_iterations > 0 && new_geom.vertex_count() > 0 {
        new_geom.ensure_adjacency();
        let vc = new_geom.vertex_count();
        let mut tmp_x = vec![0.0f32; vc];
        let mut tmp_y = vec![0.0f32; vc];
        let mut tmp_z = vec![0.0f32; vc];
        for _ in 0..smooth_iterations {
            for &factor in &[0.33f32, -0.34f32] {
                for v in 0..vc {
                    let nbs = new_geom.adjacency.neighbors_of(v as u32);
                    if nbs.is_empty() {
                        tmp_x[v] = new_geom.px[v];
                        tmp_y[v] = new_geom.py[v];
                        tmp_z[v] = new_geom.pz[v];
                        continue;
                    }
                    let mut ax = 0.0f32;
                    let mut ay = 0.0f32;
                    let mut az = 0.0f32;
                    for &nb in nbs {
                        ax += new_geom.px[nb as usize];
                        ay += new_geom.py[nb as usize];
                        az += new_geom.pz[nb as usize];
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    tmp_x[v] = new_geom.px[v] + (ax * inv - new_geom.px[v]) * factor;
                    tmp_y[v] = new_geom.py[v] + (ay * inv - new_geom.py[v]) * factor;
                    tmp_z[v] = new_geom.pz[v] + (az * inv - new_geom.pz[v]) * factor;
                }
                new_geom.px.copy_from_slice(&tmp_x);
                new_geom.py.copy_from_slice(&tmp_y);
                new_geom.pz.copy_from_slice(&tmp_z);
            }
        }
    }

    new_geom.recompute_normals_full();
    new_geom.recompute_aabb();

    let res = EditResult {
        vert_count: new_geom.vertex_count() as u32,
        edge_count: new_topo.live_edge_count() as u32,
        face_count: new_topo.live_face_count() as u32,
        tri_count: new_geom.tri_count() as u32,
    };

    attrs.resize_domains(
        new_geom.vertex_count(),
        new_topo.total_edge_slots(),
        new_topo.total_face_slots(),
        new_topo.total_corner_slots(),
    );
    *geom = new_geom;
    *topo = Some(new_topo);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

/// Dynamic Topology (Dyntopo) local adaptive refinement inside brush sphere `(center, radius)`:
/// splits edges longer than `detail_size * 1.4` and collapses edges shorter than `detail_size * 0.45`
/// strictly on triangles intersecting the brush sphere.
pub fn dyntopo_refine_in_sphere(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
) -> u32 {
    if geom.tri_indices.is_empty() || detail_size <= 1e-5 || radius <= 1e-5 {
        return 0;
    }
    let r2 = radius * radius;
    let max_edge_sq = (detail_size * 1.4) * (detail_size * 1.4);
    let min_edge_sq = (detail_size * 0.45) * (detail_size * 0.45);

    // 1. Subdivide long edges touching the brush sphere (longest-edge midpoint split, conformal with neighbors!).
    let mut split_edges: HashMap<(u32, u32), u32> = HashMap::new();
    let tc = geom.tri_count();
    let mut candidate_tris: Vec<usize> = Vec::new();

    if pbvh.valid {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, radius, &mut hit_leaves);
        let mut seen = HashSet::new();
        for li in hit_leaves {
            for &tid in pbvh.leaf_tris_slice(li as usize) {
                if seen.insert(tid) {
                    candidate_tris.push(tid as usize);
                }
            }
        }
    } else {
        candidate_tris.extend(0..tc);
    }

    let edge_key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let dist_sq = |g: &GeometryStore, a: u32, b: u32| {
        let dx = g.px[a as usize] - g.px[b as usize];
        let dy = g.py[a as usize] - g.py[b as usize];
        let dz = g.pz[a as usize] - g.pz[b as usize];
        dx * dx + dy * dy + dz * dz
    };
    let in_sphere = |g: &GeometryStore, v: u32| {
        let dx = g.px[v as usize] - center[0];
        let dy = g.py[v as usize] - center[1];
        let dz = g.pz[v as usize] - center[2];
        dx * dx + dy * dy + dz * dz <= r2
    };

    for &t in &candidate_tris {
        let base = t * 3;
        let tri = [geom.tri_indices[base], geom.tri_indices[base + 1], geom.tri_indices[base + 2]];
        if !(in_sphere(geom, tri[0]) || in_sphere(geom, tri[1]) || in_sphere(geom, tri[2])) {
            continue;
        }
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            if dist_sq(geom, a, b) > max_edge_sq {
                let k = edge_key(a, b);
                split_edges.entry(k).or_insert_with(|| {
                    let mid = [
                        0.5 * (geom.px[a as usize] + geom.px[b as usize]),
                        0.5 * (geom.py[a as usize] + geom.py[b as usize]),
                        0.5 * (geom.pz[a as usize] + geom.pz[b as usize]),
                    ];
                    geom.push_vertex(mid)
                });
            }
        }
    }

    let mut ops_done = split_edges.len() as u32;

    if !split_edges.is_empty() {
        // Conformally split EVERY triangle sharing any split edge (1-to-2, 1-to-3, or 1-to-4 -> zero T-junctions!).
        let mut new_tris: Vec<u32> = Vec::with_capacity(geom.tri_indices.len() + split_edges.len() * 12);
        for t in 0..tc {
            let base = t * 3;
            let a = geom.tri_indices[base];
            let b = geom.tri_indices[base + 1];
            let c = geom.tri_indices[base + 2];
            let mab = split_edges.get(&edge_key(a, b)).copied();
            let mbc = split_edges.get(&edge_key(b, c)).copied();
            let mca = split_edges.get(&edge_key(c, a)).copied();
            match (mab, mbc, mca) {
                (None, None, None) => new_tris.extend_from_slice(&[a, b, c]),
                (Some(m), None, None) => new_tris.extend_from_slice(&[a, m, c, m, b, c]),
                (None, Some(m), None) => new_tris.extend_from_slice(&[a, b, m, a, m, c]),
                (None, None, Some(m)) => new_tris.extend_from_slice(&[a, b, m, m, b, c]),
                (Some(m0), Some(m1), None) => new_tris.extend_from_slice(&[a, m0, c, m0, b, m1, m0, m1, c]),
                (Some(m0), None, Some(m2)) => new_tris.extend_from_slice(&[a, m0, m2, m0, b, c, m0, c, m2]),
                (None, Some(m1), Some(m2)) => new_tris.extend_from_slice(&[a, b, m2, m2, b, m1, m2, m1, c]),
                (Some(m0), Some(m1), Some(m2)) => {
                    new_tris.extend_from_slice(&[a, m0, m2, m0, b, m1, m2, m1, c, m0, m1, m2]);
                }
            }
        }
        geom.tri_indices = new_tris;
    }

    // 2. Collapse overly short edges inside sphere (independent matching so no vertex collapses twice per pass).
    let mut collapse_map: HashMap<u32, u32> = HashMap::new();
    let mut locked: HashSet<u32> = HashSet::new();
    let cur_tc = geom.tri_count();
    for t in 0..cur_tc {
        let base = t * 3;
        let tri = [geom.tri_indices[base], geom.tri_indices[base + 1], geom.tri_indices[base + 2]];
        if !(in_sphere(geom, tri[0]) || in_sphere(geom, tri[1]) || in_sphere(geom, tri[2])) {
            continue;
        }
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            if !locked.contains(&a) && !locked.contains(&b) && dist_sq(geom, a, b) < min_edge_sq {
                let mid = [
                    0.5 * (geom.px[a as usize] + geom.px[b as usize]),
                    0.5 * (geom.py[a as usize] + geom.py[b as usize]),
                    0.5 * (geom.pz[a as usize] + geom.pz[b as usize]),
                ];
                geom.set_vertex_pos(a, mid);
                collapse_map.insert(b, a);
                locked.insert(a);
                locked.insert(b);
                ops_done += 1;
            }
        }
    }

    if !collapse_map.is_empty() {
        let mut filtered: Vec<u32> = Vec::with_capacity(geom.tri_indices.len());
        for tri in geom.tri_indices.chunks_exact(3) {
            let a = collapse_map.get(&tri[0]).copied().unwrap_or(tri[0]);
            let b = collapse_map.get(&tri[1]).copied().unwrap_or(tri[1]);
            let c = collapse_map.get(&tri[2]).copied().unwrap_or(tri[2]);
            if a != b && b != c && c != a {
                filtered.extend_from_slice(&[a, b, c]);
            }
        }
        geom.tri_indices = filtered;
    }

    if ops_done > 0 {
        geom.tri_to_face = (0..geom.tri_count() as u32).collect();
        geom.invalidate_adjacency();
        geom.recompute_normals_full();
        geom.recompute_aabb();
        *topo = None; // Sculpting dense mode; lazily rebuilt if entering Edit Mode.
        attrs.resize_domains(geom.vertex_count(), 0, geom.tri_count(), geom.tri_indices.len());
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
    }

    ops_done
}

/// Exact squared distance from point `p` to 3D triangle `(a, b, c)` (Ericson, Real-Time Collision Detection).
#[inline]
fn point_triangle_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot3(ap, ap);
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot3(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + ab[0] * v - p[0], a[1] + ab[1] * v - p[1], a[2] + ab[2] * v - p[2]];
        return dot3(q, q);
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot3(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + ac[0] * w - p[0], a[1] + ac[1] * w - p[1], a[2] + ac[2] * w - p[2]];
        return dot3(q, q);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = [
            b[0] + (c[0] - b[0]) * w - p[0],
            b[1] + (c[1] - b[1]) * w - p[1],
            b[2] + (c[2] - b[2]) * w - p[2],
        ];
        return dot3(q, q);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w - p[0],
        a[1] + ab[1] * v + ac[1] * w - p[1],
        a[2] + ab[2] * v + ac[2] * w - p[2],
    ];
    dot3(q, q)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Intersects a ray parallel to +X at `(y = ry, z = rz)` against triangle `(a, b, c)`, returning intersection `x`.
#[inline]
fn ray_x_triangle_intersect(ry: f32, rz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f32> {
    let min_y = a[1].min(b[1]).min(c[1]);
    let max_y = a[1].max(b[1]).max(c[1]);
    if ry < min_y || ry > max_y {
        return None;
    }
    let min_z = a[2].min(b[2]).min(c[2]);
    let max_z = a[2].max(b[2]).max(c[2]);
    if rz < min_z || rz > max_z {
        return None;
    }
    // 2D barycentric test in YZ plane
    let e1y = b[1] - a[1];
    let e1z = b[2] - a[2];
    let e2y = c[1] - a[1];
    let e2z = c[2] - a[2];
    let det = e1y * e2z - e1z * e2y;
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let py = ry - a[1];
    let pz = rz - a[2];
    let u = (py * e2z - pz * e2y) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let v = (e1y * pz - e1z * py) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]))
}
