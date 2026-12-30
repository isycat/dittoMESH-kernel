//! Surface-snapped Retopology & 16-Core Shrinkwrap engine (`retopo.rs`).
//!
//! - `ShrinkwrapMode::NearestSurface`: exact O(1)-local closest-point-on-triangle projection
//!   using `TriSpatialIndex` across all cores (never misses silhouettes or steep curvature).
//! - `ShrinkwrapMode::Project`: bidirectional `RayBvh` normal raycast with seamless nearest-surface fallback.
//! - `retopo_add_quad`: snaps 4 corners onto the high-poly reference surface, auto-welds to nearby
//!   existing vertices within `weld_radius`, cyclically orders corners in the local tangent plane to
//!   prevent bow-tie/inverted quads, and inserts a clean quad face into `HalfEdgeMesh`.
//! - `retopo_extrude_boundary_edge`: locates the nearest open boundary edge (`edge_radial_count == 1`),
//!   projects two new corners onto the reference surface, auto-welds nearby vertices, and appends a
//!   manifold quad strip face.
//! - `retopo_snap_and_relax`: tangential Laplacian surface relaxation with per-iteration surface re-snap.

use crate::data_transfer::TriSpatialIndex;
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::topology::HalfEdgeMesh;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShrinkwrapMode {
    NearestSurface = 0,
    Project = 1,
}

impl ShrinkwrapMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Project,
            _ => Self::NearestSurface,
        }
    }
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1e-12 {
        let inv = l2.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dist_sq3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn eval_tri_hit(target: &GeometryStore, tri: usize, bary: [f32; 3], offset: f32) -> ([f32; 3], [f32; 3]) {
    let a = target.tri_indices[tri * 3] as usize;
    let b = target.tri_indices[tri * 3 + 1] as usize;
    let c = target.tri_indices[tri * 3 + 2] as usize;
    let pa = [target.px[a], target.py[a], target.pz[a]];
    let pb = [target.px[b], target.py[b], target.pz[b]];
    let pc = [target.px[c], target.py[c], target.pz[c]];
    let pos = [
        pa[0] * bary[0] + pb[0] * bary[1] + pc[0] * bary[2],
        pa[1] * bary[0] + pb[1] * bary[1] + pc[1] * bary[2],
        pa[2] * bary[0] + pb[2] * bary[1] + pc[2] * bary[2],
    ];
    let raw_n = [
        target.nx[a] * bary[0] + target.nx[b] * bary[1] + target.nx[c] * bary[2],
        target.ny[a] * bary[0] + target.ny[b] * bary[1] + target.ny[c] * bary[2],
        target.nz[a] * bary[0] + target.nz[b] * bary[1] + target.nz[c] * bary[2],
    ];
    let nrm = if dot3(raw_n, raw_n) > 1e-8 {
        normalize3(raw_n)
    } else {
        normalize3(cross3(sub3(pb, pa), sub3(pc, pa)))
    };
    (
        [pos[0] + nrm[0] * offset, pos[1] + nrm[1] * offset, pos[2] + nrm[2] * offset],
        nrm,
    )
}

/// Single-point nearest triangle scan without allocating an index.
fn nearest_tri_single_pass(geom: &GeometryStore, p: [f32; 3], max_d2: f32) -> Option<(usize, [f32; 3])> {
    let tc = geom.tri_count();
    const CHUNK: usize = 8192;
    if tc < CHUNK * 2 {
        let mut best_d2 = max_d2;
        let mut best_tri = usize::MAX;
        let mut best_bary = [1.0f32, 0.0, 0.0];
        for t in 0..tc {
            let a = geom.vertex_pos(geom.tri_indices[t * 3]);
            let b = geom.vertex_pos(geom.tri_indices[t * 3 + 1]);
            let c = geom.vertex_pos(geom.tri_indices[t * 3 + 2]);
            let (d2, bary) = crate::data_transfer::closest_point_on_triangle(p, a, b, c);
            if d2 < best_d2 {
                best_d2 = d2;
                best_tri = t;
                best_bary = bary;
            }
        }
        return (best_tri != usize::MAX).then_some((best_tri, best_bary));
    }
    let n_chunks = tc.div_ceil(CHUNK);
    let mut chunk_best = vec![(max_d2, usize::MAX, [1.0f32, 0.0, 0.0]); n_chunks];
    let out_p = chunk_best.as_mut_ptr() as usize;
    parallel_for(n_chunks, 1, |beg, end| unsafe {
        let out = out_p as *mut (f32, usize, [f32; 3]);
        for ci in beg..end {
            let t0 = ci * CHUNK;
            let t1 = (t0 + CHUNK).min(tc);
            let mut best_d2 = max_d2;
            let mut best_tri = usize::MAX;
            let mut best_bary = [1.0f32, 0.0, 0.0];
            for t in t0..t1 {
                let a = geom.vertex_pos(geom.tri_indices[t * 3]);
                let b = geom.vertex_pos(geom.tri_indices[t * 3 + 1]);
                let c = geom.vertex_pos(geom.tri_indices[t * 3 + 2]);
                let (d2, bary) = crate::data_transfer::closest_point_on_triangle(p, a, b, c);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_tri = t;
                    best_bary = bary;
                }
            }
            *out.add(ci) = (best_d2, best_tri, best_bary);
        }
    });
    let mut best_d2 = max_d2;
    let mut best_tri = usize::MAX;
    let mut best_bary = [1.0f32, 0.0, 0.0];
    for (d2, tri, bary) in chunk_best {
        if tri != usize::MAX && d2 < best_d2 {
            best_d2 = d2;
            best_tri = tri;
            best_bary = bary;
        }
    }
    (best_tri != usize::MAX).then_some((best_tri, best_bary))
}

/// Batch nearest-triangle scan for a small fixed set of points without allocating a spatial index.
fn nearest_tris_batch<const N: usize>(geom: &GeometryStore, pts: &[[f32; 3]; N]) -> [Option<(usize, [f32; 3])>; N] {
    let tc = geom.tri_count();
    const CHUNK: usize = 8192;
    if tc < CHUNK * 2 {
        let mut best_d2 = [f32::INFINITY; N];
        let mut best_tri = [usize::MAX; N];
        let mut best_bary = [[1.0f32, 0.0, 0.0]; N];
        for t in 0..tc {
            let a = geom.vertex_pos(geom.tri_indices[t * 3]);
            let b = geom.vertex_pos(geom.tri_indices[t * 3 + 1]);
            let c = geom.vertex_pos(geom.tri_indices[t * 3 + 2]);
            for i in 0..N {
                let (d2, bary) = crate::data_transfer::closest_point_on_triangle(pts[i], a, b, c);
                if d2 < best_d2[i] {
                    best_d2[i] = d2;
                    best_tri[i] = t;
                    best_bary[i] = bary;
                }
            }
        }
        return std::array::from_fn(|i| (best_tri[i] != usize::MAX).then_some((best_tri[i], best_bary[i])));
    }
    let n_chunks = tc.div_ceil(CHUNK);
    let mut chunk_best = vec![([f32::INFINITY; N], [usize::MAX; N], [[1.0f32, 0.0, 0.0]; N]); n_chunks];
    let out_p = chunk_best.as_mut_ptr() as usize;
    parallel_for(n_chunks, 1, |beg, end| unsafe {
        let out = out_p as *mut ([f32; N], [usize; N], [[f32; 3]; N]);
        for ci in beg..end {
            let t0 = ci * CHUNK;
            let t1 = (t0 + CHUNK).min(tc);
            let mut best_d2 = [f32::INFINITY; N];
            let mut best_tri = [usize::MAX; N];
            let mut best_bary = [[1.0f32, 0.0, 0.0]; N];
            for t in t0..t1 {
                let a = geom.vertex_pos(geom.tri_indices[t * 3]);
                let b = geom.vertex_pos(geom.tri_indices[t * 3 + 1]);
                let c = geom.vertex_pos(geom.tri_indices[t * 3 + 2]);
                for i in 0..N {
                    let (d2, bary) = crate::data_transfer::closest_point_on_triangle(pts[i], a, b, c);
                    if d2 < best_d2[i] {
                        best_d2[i] = d2;
                        best_tri[i] = t;
                        best_bary[i] = bary;
                    }
                }
            }
            *out.add(ci) = (best_d2, best_tri, best_bary);
        }
    });
    let mut best_d2 = [f32::INFINITY; N];
    let mut best_tri = [usize::MAX; N];
    let mut best_bary = [[1.0f32, 0.0, 0.0]; N];
    for (cd2, ctri, cbary) in chunk_best {
        for i in 0..N {
            if ctri[i] != usize::MAX && cd2[i] < best_d2[i] {
                best_d2[i] = cd2[i];
                best_tri[i] = ctri[i];
                best_bary[i] = cbary[i];
            }
        }
    }
    std::array::from_fn(|i| (best_tri[i] != usize::MAX).then_some((best_tri[i], best_bary[i])))
}

/// Snaps a single 3D point onto the nearest point of `target` offset by `offset` along its surface normal.
pub fn snap_point_to_surface(target: &GeometryStore, p: [f32; 3], offset: f32) -> Option<([f32; 3], [f32; 3])> {
    if target.tri_count() == 0 {
        return None;
    }
    let (tri, bary) = nearest_tri_single_pass(target, p, f32::INFINITY)?;
    Some(eval_tri_hit(target, tri, bary, offset))
}

/// Snaps a single 3D point onto `target`, using its cached `ray_bvh` in O(log T) when up to date.
pub fn snap_point_on_mesh(target: &Mesh, p: [f32; 3], offset: f32) -> Option<([f32; 3], [f32; 3])> {
    if target.geom.tri_count() == 0 {
        return None;
    }
    if target
        .ray_bvh
        .is_valid_for(target.dirty.geometry_generation, target.dirty.topology_generation)
    {
        let (tri, _, bary) = target.ray_bvh.nearest_triangle(p, None)?;
        Some(eval_tri_hit(&target.geom, tri, bary, offset))
    } else {
        snap_point_to_surface(&target.geom, p, offset)
    }
}

/// Snaps a single 3D point onto `target` in O(log T), building its cached `ray_bvh` once if needed.
pub fn snap_point_to_mesh(target: &mut Mesh, p: [f32; 3], offset: f32) -> Option<([f32; 3], [f32; 3])> {
    if target.geom.tri_count() == 0 {
        return None;
    }
    target.ensure_ray_bvh();
    let (tri, _, bary) = target.ray_bvh.nearest_triangle(p, None)?;
    Some(eval_tri_hit(&target.geom, tri, bary, offset))
}

/// 16-core Shrinkwrap projection of all vertices in `mesh` onto `target`.
pub fn shrinkwrap_vertices(mesh: &mut Mesh, target: &GeometryStore, offset: f32, mode: ShrinkwrapMode) -> u32 {
    if target.tri_count() == 0 || mesh.geom.vertex_count() == 0 {
        return 0;
    }
    let vc = mesh.geom.vertex_count();
    let (index, ray_bvh) = if mode == ShrinkwrapMode::Project {
        let mut b = RayBvh::new();
        b.build(target);
        (None, Some(b))
    } else {
        (Some(TriSpatialIndex::build(target)), None)
    };
    let max_d = target.aabb.extent().iter().copied().fold(10.0f32, f32::max) * 4.0;

    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    let nx = &mesh.geom.nx;
    let ny = &mesh.geom.ny;
    let nz = &mesh.geom.nz;

    parallel_for(vc, 64, |v0, v1| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        for v in v0..v1 {
            let p = [*px.add(v), *py.add(v), *pz.add(v)];
            let mut snapped: Option<[f32; 3]> = None;
            if let Some(ref bvh) = ray_bvh {
                let n = normalize3([nx[v], ny[v], nz[v]]);
                let mut best_d = f32::INFINITY;
                for dir in [[-n[0], -n[1], -n[2]], n] {
                    if let Some(hit) = bvh.raycast(target, p, dir, max_d)
                        && hit.t < best_d
                    {
                        best_d = hit.t;
                        snapped = Some([
                            hit.position[0] + hit.normal[0] * offset,
                            hit.position[1] + hit.normal[1] * offset,
                            hit.position[2] + hit.normal[2] * offset,
                        ]);
                    }
                }
                if snapped.is_none()
                    && let Some((tri, _, bary)) = bvh.nearest_triangle(p, None)
                {
                    snapped = Some(eval_tri_hit(target, tri, bary, offset).0);
                }
            } else if let Some(ref idx) = index
                && let Some(hit) = idx.nearest(p, None)
            {
                snapped = Some(eval_tri_hit(target, hit.tri, hit.bary, offset).0);
            }
            if let Some(sp) = snapped {
                *px.add(v) = sp[0];
                *py.add(v) = sp[1];
                *pz.add(v) = sp[2];
            }
        }
    });
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
    vc as u32
}

fn find_or_push_vertex(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    p: [f32; 3],
    weld_r2: f32,
    excluded: &[u32],
) -> u32 {
    if weld_r2 > 0.0 {
        let mut best_d2 = weld_r2;
        let mut best_v = None;
        let n = geom.vertex_count().min(topo.vert_count);
        for vu in topo.vert_alive.iter_ones() {
            let v = vu as usize;
            if v >= n {
                break;
            }
            if excluded.contains(&vu) {
                continue;
            }
            let vp = [geom.px[v], geom.py[v], geom.pz[v]];
            let d2 = dist_sq3(vp, p);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_v = Some(vu);
            }
        }
        if let Some(v) = best_v {
            return v;
        }
    }
    let gid = geom.push_vertex(p);
    let tid = topo.add_vertex();
    debug_assert_eq!(gid, tid);
    gid
}

fn order_quad_ccw(corners: &[[f32; 3]; 4], ref_normal: [f32; 3]) -> [usize; 4] {
    let c = [
        0.25 * (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]),
        0.25 * (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]),
        0.25 * (corners[0][2] + corners[1][2] + corners[2][2] + corners[3][2]),
    ];
    let n = normalize3(ref_normal);
    let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let u_ax = normalize3(cross3(up, n));
    let v_ax = cross3(n, u_ax);
    let mut indexed: [(usize, f32); 4] = [0, 1, 2, 3].map(|i| {
        let d = sub3(corners[i], c);
        (i, dot3(d, v_ax).atan2(dot3(d, u_ax)))
    });
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    [indexed[0].0, indexed[1].0, indexed[2].0, indexed[3].0]
}

fn sync_retopo_mesh(mesh: &mut Mesh) -> EditResult {
    if let Some(ref topo) = mesh.topo {
        topo.extract_triangles(&mut mesh.geom);
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
    EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: mesh.topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
        face_count: mesh.topo.as_ref().map_or(mesh.geom.tri_count() as u32, |t| t.live_face_count() as u32),
        tri_count: mesh.geom.tri_count() as u32,
    }
}

/// Adds a surface-snapped, auto-welded quad to `mesh` using 4 clicked points.
/// Corners are cyclically sorted in the tangent plane so bow-tie click orders still build clean quads.
pub fn retopo_add_quad(
    mesh: &mut Mesh,
    target: Option<&GeometryStore>,
    corners: [[f32; 3]; 4],
    weld_radius: f32,
    offset: f32,
) -> EditResult {
    let mut snapped = corners;
    let mut avg_n = [0.0f32; 3];
    if let Some(tg) = target
        && tg.tri_count() > 0
    {
        let hits = nearest_tris_batch(tg, &corners);
        for i in 0..4 {
            if let Some((tri, bary)) = hits[i] {
                let (sp, sn) = eval_tri_hit(tg, tri, bary, offset);
                snapped[i] = sp;
                avg_n[0] += sn[0];
                avg_n[1] += sn[1];
                avg_n[2] += sn[2];
            }
        }
    }
    let ref_n = if dot3(avg_n, avg_n) > 1e-8 {
        normalize3(avg_n)
    } else {
        normalize3(cross3(sub3(snapped[1], snapped[0]), sub3(snapped[2], snapped[0])))
    };
    let order = order_quad_ccw(&snapped, ref_n);
    let ordered = order.map(|i| snapped[i]);

    mesh.ensure_topology();
    let weld_r2 = weld_radius.max(0.0) * weld_radius.max(0.0);
    let mut v_ids = Vec::with_capacity(4);
    if let Some(mut topo) = mesh.topo.take() {
        for &p in &ordered {
            let vid = find_or_push_vertex(&mut mesh.geom, &mut topo, p, weld_r2, &v_ids);
            v_ids.push(vid);
        }
        if v_ids.len() == 4 {
            topo.add_face(&v_ids);
        }
        mesh.topo = Some(topo);
    }
    sync_retopo_mesh(mesh)
}

/// Extrudes a clean quad strip from the nearest open boundary edge of `mesh` toward `click_pos`,
/// snapping the new vertices onto `target` (offset by `offset`) and auto-welding within `weld_radius`.
pub fn retopo_extrude_boundary_edge(
    mesh: &mut Mesh,
    target: Option<&GeometryStore>,
    click_pos: [f32; 3],
    weld_radius: f32,
    offset: f32,
) -> EditResult {
    mesh.ensure_topology();
    let Some(mut topo) = mesh.topo.take() else {
        return sync_retopo_mesh(mesh);
    };

    let active_target = target.filter(|tg| tg.tri_count() > 0);
    let (snapped_click, click_n) = active_target
        .and_then(|tg| nearest_tri_single_pass(tg, click_pos, f32::INFINITY).map(|(tri, bary)| eval_tri_hit(tg, tri, bary, offset)))
        .unwrap_or((click_pos, [0.0, 1.0, 0.0]));

    // Find closest open boundary edge (radial_count == 1).
    let mut best_edge: Option<(u32, u32, f32)> = None;
    let edge_slots = topo.total_edge_slots();
    for eu in topo.edge_alive.iter_ones() {
        let e = eu as usize;
        if e >= edge_slots {
            break;
        }
        if topo.edge_radial_count(eu) != 1 {
            continue;
        }
        let v0 = topo.edge_v0[e];
        let v1 = topo.edge_v1[e];
        let p0 = mesh.geom.vertex_pos(v0);
        let p1 = mesh.geom.vertex_pos(v1);
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        let d2 = dist_sq3(mid, snapped_click);
        if best_edge.is_none_or(|b| d2 < b.2) {
            best_edge = Some((v0, v1, d2));
        }
    }

    if let Some((v0, v1, _)) = best_edge {
        let p0 = mesh.geom.vertex_pos(v0);
        let p1 = mesh.geom.vertex_pos(v1);
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        let delta = sub3(snapped_click, mid);
        let raw_p2 = [p1[0] + delta[0], p1[1] + delta[1], p1[2] + delta[2]];
        let raw_p3 = [p0[0] + delta[0], p0[1] + delta[1], p0[2] + delta[2]];
        let (p2, p3) = if let Some(tg) = active_target {
            let hits = nearest_tris_batch(tg, &[raw_p2, raw_p3]);
            (
                hits[0].map_or(raw_p2, |(tri, bary)| eval_tri_hit(tg, tri, bary, offset).0),
                hits[1].map_or(raw_p3, |(tri, bary)| eval_tri_hit(tg, tri, bary, offset).0),
            )
        } else {
            (raw_p2, raw_p3)
        };

        let weld_r2 = weld_radius.max(0.0) * weld_radius.max(0.0);
        let v2 = find_or_push_vertex(&mut mesh.geom, &mut topo, p2, weld_r2, &[v0, v1]);
        let v3 = find_or_push_vertex(&mut mesh.geom, &mut topo, p3, weld_r2, &[v0, v1, v2]);

        // Orient quad outward matching target surface normal.
        let quad_n = cross3(sub3(p1, p0), sub3(p2, p0));
        if dot3(quad_n, click_n) >= 0.0 {
            topo.add_face(&[v0, v1, v2, v3]);
        } else {
            topo.add_face(&[v1, v0, v3, v2]);
        }
    }

    mesh.topo = Some(topo);
    sync_retopo_mesh(mesh)
}

/// Snaps vertices of `mesh` onto `target` with optional tangential Laplacian relaxation (Shift-Relax).
pub fn retopo_snap_and_relax(
    mesh: &mut Mesh,
    target: &GeometryStore,
    offset: f32,
    relax_strength: f32,
    iterations: u32,
    selected_only: bool,
) -> u32 {
    if target.tri_count() == 0 || mesh.geom.vertex_count() == 0 {
        return 0;
    }
    let vc = mesh.geom.vertex_count();
    let use_sel = selected_only && mesh.attrs.vert_select.count_ones() > 0;
    let index = TriSpatialIndex::build(target);
    let touched = std::sync::atomic::AtomicU32::new(0);

    // 1. Initial snap of target vertices onto the surface (in-place across cores).
    {
        let px_p = mesh.geom.px.as_mut_ptr() as usize;
        let py_p = mesh.geom.py.as_mut_ptr() as usize;
        let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
        let sel = &mesh.attrs.vert_select;
        parallel_for(vc, 64, |v0, v1| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let mut local_touched = 0u32;
            for v in v0..v1 {
                if use_sel && !sel.get(v) {
                    continue;
                }
                let p = [*px.add(v), *py.add(v), *pz.add(v)];
                if let Some(hit) = index.nearest(p, None) {
                    let sp = eval_tri_hit(target, hit.tri, hit.bary, offset).0;
                    *px.add(v) = sp[0];
                    *py.add(v) = sp[1];
                    *pz.add(v) = sp[2];
                    local_touched += 1;
                }
            }
            if local_touched > 0 {
                touched.fetch_add(local_touched, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }
    let touched = touched.into_inner();

    // 2. Optional tangential Laplacian relaxation + per-pass surface re-snap (parallelized, swap-buffer, zero copy-back).
    let strength = relax_strength.clamp(0.0, 1.0);
    if strength > 1e-4 && iterations > 0 {
        mesh.geom.ensure_adjacency();
        let mut next_px: Vec<f32> = Vec::with_capacity(vc);
        let mut next_py: Vec<f32> = Vec::with_capacity(vc);
        let mut next_pz: Vec<f32> = Vec::with_capacity(vc);
        for _ in 0..iterations.min(20) {
            {
                let px = &mesh.geom.px;
                let py = &mesh.geom.py;
                let pz = &mesh.geom.pz;
                let offsets = &mesh.geom.adjacency.offsets;
                let neighbors = &mesh.geom.adjacency.neighbors;
                let sel = &mesh.attrs.vert_select;
                let dst_x_p = next_px.as_mut_ptr() as usize;
                let dst_y_p = next_py.as_mut_ptr() as usize;
                let dst_z_p = next_pz.as_mut_ptr() as usize;
                parallel_for(vc, 64, |v0, v1| unsafe {
                    let dst_x = dst_x_p as *mut f32;
                    let dst_y = dst_y_p as *mut f32;
                    let dst_z = dst_z_p as *mut f32;
                    for v in v0..v1 {
                        let p = [px[v], py[v], pz[v]];
                        if use_sel && !sel.get(v) {
                            *dst_x.add(v) = p[0];
                            *dst_y.add(v) = p[1];
                            *dst_z.add(v) = p[2];
                            continue;
                        }
                        let s = offsets[v] as usize;
                        let e = offsets[v + 1] as usize;
                        if e <= s {
                            *dst_x.add(v) = p[0];
                            *dst_y.add(v) = p[1];
                            *dst_z.add(v) = p[2];
                            continue;
                        }
                        let mut avg = [0.0f32; 3];
                        for &nb in &neighbors[s..e] {
                            let nbu = nb as usize;
                            avg[0] += px[nbu];
                            avg[1] += py[nbu];
                            avg[2] += pz[nbu];
                        }
                        let inv = 1.0 / (e - s) as f32;
                        let cand = [
                            p[0] + (avg[0] * inv - p[0]) * strength,
                            p[1] + (avg[1] * inv - p[1]) * strength,
                            p[2] + (avg[2] * inv - p[2]) * strength,
                        ];
                        let np = index
                            .nearest(cand, None)
                            .map_or(cand, |h| eval_tri_hit(target, h.tri, h.bary, offset).0);
                        *dst_x.add(v) = np[0];
                        *dst_y.add(v) = np[1];
                        *dst_z.add(v) = np[2];
                    }
                });
            }
            unsafe {
                next_px.set_len(vc);
                next_py.set_len(vc);
                next_pz.set_len(vc);
            }
            std::mem::swap(&mut mesh.geom.px, &mut next_px);
            std::mem::swap(&mut mesh.geom.py, &mut next_py);
            std::mem::swap(&mut mesh.geom.pz, &mut next_pz);
        }
    }

    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
    touched
}

/// Exact scene geometry snap result (`kind`: `1` = Vertex, `2` = Edge, `4` = Face).
#[derive(Debug, Clone, Copy)]
pub struct SnapHit {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub kind: u32,
    pub mesh_id: u64,
}

pub const SNAP_MASK_VERTEX: u32 = 1;
pub const SNAP_MASK_EDGE: u32 = 2;
pub const SNAP_MASK_FACE: u32 = 4;

#[inline]
fn closest_point_on_segment(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> ([f32; 3], f32) {
    let ab = sub3(b, a);
    let len2 = dot3(ab, ab);
    if len2 <= 1e-12 {
        return (a, 0.0);
    }
    let t = (dot3(sub3(p, a), ab) / len2).clamp(0.0, 1.0);
    ([a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t], t)
}

#[inline]
fn aabb_dist_sq(min: [f32; 3], max: [f32; 3], p: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for i in 0..3 {
        if p[i] < min[i] {
            let d = min[i] - p[i];
            d2 += d * d;
        } else if p[i] > max[i] {
            let d = p[i] - max[i];
            d2 += d * d;
        }
    }
    d2
}

/// Exact O(1)-local spatial-index Vertex / Edge / Face snap query across all visible meshes in `scene`
/// (excluding `ignore_mesh_id` when non-zero). Uses AABB distance culling before building local spatial queries.
pub fn snap_query_scene(
    scene: &crate::scene::Scene,
    ignore_mesh_id: u64,
    point: [f32; 3],
    snap_mask: u32,
    max_dist: f32,
) -> Option<SnapHit> {
    if snap_mask == 0 || max_dist <= 0.0 {
        return None;
    }
    let mut best_d2 = max_dist * max_dist;
    let mut best_hit: Option<SnapHit> = None;

    for (&id, mesh) in &scene.meshes {
        if !mesh.visible || (ignore_mesh_id != 0 && id == ignore_mesh_id) {
            continue;
        }
        let geom = &mesh.geom;
        if geom.tri_count() == 0 {
            continue;
        }
        if aabb_dist_sq(geom.aabb.min, geom.aabb.max, point) > best_d2 {
            continue;
        }
        let Some((t, bary)) = (if mesh
            .ray_bvh
            .is_valid_for(mesh.dirty.geometry_generation, mesh.dirty.topology_generation)
        {
            mesh.ray_bvh
                .nearest_triangle(point, Some(best_d2.sqrt()))
                .map(|(tri, _, w)| (tri, w))
        } else {
            nearest_tri_single_pass(geom, point, best_d2)
        }) else {
            continue;
        };
        let a = geom.tri_indices[t * 3] as usize;
        let b = geom.tri_indices[t * 3 + 1] as usize;
        let c = geom.tri_indices[t * 3 + 2] as usize;
        let pa = [geom.px[a], geom.py[a], geom.pz[a]];
        let pb = [geom.px[b], geom.py[b], geom.pz[b]];
        let pc = [geom.px[c], geom.py[c], geom.pz[c]];
        let face_nrm = normalize3(cross3(sub3(pb, pa), sub3(pc, pa)));

        if (snap_mask & SNAP_MASK_VERTEX) != 0 {
            for &(vi, vp) in &[(a, pa), (b, pb), (c, pc)] {
                let d2 = dist_sq3(point, vp);
                if d2 < best_d2 {
                    best_d2 = d2;
                    let vn = [geom.nx[vi], geom.ny[vi], geom.nz[vi]];
                    let nrm = if dot3(vn, vn) > 1e-8 { normalize3(vn) } else { face_nrm };
                    best_hit = Some(SnapHit { position: vp, normal: nrm, kind: SNAP_MASK_VERTEX, mesh_id: id });
                }
            }
        }
        if (snap_mask & SNAP_MASK_EDGE) != 0 {
            for &(e0, e1) in &[(pa, pb), (pb, pc), (pc, pa)] {
                let (mut ep, param) = closest_point_on_segment(point, e0, e1);
                // Magnetic edge midpoint snap within 12% of midpoint.
                if (param - 0.5).abs() < 0.12 {
                    ep = [(e0[0] + e1[0]) * 0.5, (e0[1] + e1[1]) * 0.5, (e0[2] + e1[2]) * 0.5];
                }
                let d2 = dist_sq3(point, ep);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_hit = Some(SnapHit { position: ep, normal: face_nrm, kind: SNAP_MASK_EDGE, mesh_id: id });
                }
            }
        }
        if (snap_mask & SNAP_MASK_FACE) != 0 {
            let (fp, _) = eval_tri_hit(geom, t, bary, 0.0);
            let d2 = dist_sq3(point, fp);
            if d2 < best_d2 {
                best_d2 = d2;
                best_hit = Some(SnapHit { position: fp, normal: face_nrm, kind: SNAP_MASK_FACE, mesh_id: id });
            }
        }
    }
    best_hit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_icosphere;

    #[test]
    fn retopo_quad_draw_welds_snaps_and_extrudes_strip_on_sphere() {
        let mut high = make_icosphere(1.0, 3);
        high.geom.recompute_normals_full();
        high.geom.recompute_aabb();

        let mut retopo = Mesh::from_parts("Retopo", GeometryStore::default(), None);
        let offset = 0.01f32;
        // Intentionally click in non-cyclic Z-order to verify automatic convex CCW sorting!
        let corners = [
            [-0.2, 0.2, 1.2],
            [0.2, -0.2, 1.2],
            [0.2, 0.2, 1.2],
            [-0.2, -0.2, 1.2],
        ];
        let r1 = retopo_add_quad(&mut retopo, Some(&high.geom), corners, 0.05, offset);
        assert_eq!(r1.vert_count, 4);
        assert_eq!(r1.face_count, 1);
        assert_eq!(r1.tri_count, 2);

        // Every vertex must sit at radius ~ 1.0 + offset on the sphere!
        for v in 0..retopo.geom.vertex_count() {
            let p = retopo.geom.vertex_pos(v as u32);
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - (1.0 + offset)).abs() < 0.03, "Quad vert {v} not snapped to sphere: r={r}");
        }

        // Extrude boundary edge toward +X: adds 2 new vertices (6 total) and 1 welded quad (2 faces, 4 tris)!
        let r2 = retopo_extrude_boundary_edge(&mut retopo, Some(&high.geom), [0.55, 0.0, 1.1], 0.05, offset);
        assert_eq!(r2.vert_count, 6, "Extruding boundary edge must share 2 existing verts and add 2 new");
        assert_eq!(r2.face_count, 2);
        assert_eq!(r2.tri_count, 4);

        // Snap & relax must keep every vertex glued to the sphere!
        let relaxed = retopo_snap_and_relax(&mut retopo, &high.geom, offset, 0.5, 3, false);
        assert_eq!(relaxed, 6);
        for v in 0..retopo.geom.vertex_count() {
            let p = retopo.geom.vertex_pos(v as u32);
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - (1.0 + offset)).abs() < 0.03, "Relaxed vert {v} drifted off sphere: r={r}");
        }
    }

    #[test]
    fn shrinkwrap_nearest_and_project_snap_cube_onto_sphere() {
        let mut high = make_icosphere(1.0, 3);
        high.geom.recompute_normals_full();
        high.geom.recompute_aabb();

        for mode in [ShrinkwrapMode::NearestSurface, ShrinkwrapMode::Project] {
            let mut low = crate::primitives::make_cube(3.0);
            let count = shrinkwrap_vertices(&mut low, &high.geom, 0.02, mode);
            assert_eq!(count, low.geom.vertex_count() as u32);
            for v in 0..low.geom.vertex_count() {
                let p = low.geom.vertex_pos(v as u32);
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                assert!((r - 1.02).abs() < 0.04, "Shrinkwrap {mode:?} vert {v} missed sphere: r={r}");
            }
        }
    }

    #[test]
    fn snap_query_hits_vertex_edge_and_face_and_bridges_open_loops() {
        let mut scene = crate::scene::Scene::new();
        let mut cube = crate::primitives::make_cube(2.0);
        cube.geom.recompute_aabb();
        let cube_id = scene.add_mesh(cube);

        // Vertex snap near corner (1, 1, 1)
        let vhit = snap_query_scene(&scene, 0, [1.05, 0.96, 1.04], SNAP_MASK_VERTEX, 0.5).expect("vertex snap");
        assert_eq!(vhit.kind, SNAP_MASK_VERTEX);
        assert!((vhit.position[0] - 1.0).abs() < 1e-4 && (vhit.position[1] - 1.0).abs() < 1e-4);

        // Edge midpoint snap near top-front edge (0.03, 1.02, 1.01) -> snaps to exact midpoint (0, 1, 1)
        let ehit = snap_query_scene(&scene, 0, [0.03, 1.02, 1.01], SNAP_MASK_EDGE, 0.5).expect("edge snap");
        assert_eq!(ehit.kind, SNAP_MASK_EDGE);
        assert!(ehit.position[0].abs() < 1e-4 && (ehit.position[1] - 1.0).abs() < 1e-4);

        // Face snap above top face (0.2, 1.15, -0.3) -> snaps to (0.2, 1.0, -0.3)
        let fhit = snap_query_scene(&scene, 0, [0.2, 1.15, -0.3], SNAP_MASK_FACE, 0.5).expect("face snap");
        assert_eq!(fhit.kind, SNAP_MASK_FACE);
        assert!((fhit.position[1] - 1.0).abs() < 1e-4 && (fhit.normal[1] - 1.0).abs() < 1e-4);

        // Ignoring cube_id returns None
        assert!(snap_query_scene(&scene, cube_id, [1.0, 1.0, 1.0], SNAP_MASK_VERTEX, 0.5).is_none());

        // Bridge two disjoint open quad loops automatically with 2 segments -> adds 8 quad faces!
        let mut g = GeometryStore::with_capacity(8, 4);
        for p in [
            [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0],
        ] {
            g.push_vertex(p);
        }
        let topo = HalfEdgeMesh::from_polygons(8, &[0, 4, 8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        let mut bm = Mesh::from_parts("BridgeTwoQuads", g, Some(topo));
        let before_faces = bm.topo.as_ref().unwrap().live_face_count() as u32;
        let res = bm.bridge_selected_edge_loops(2);
        assert_eq!(before_faces, 2);
        assert_eq!(res.face_count, 2 + 8, "2 segments x 4 sides = 8 new bridge quads");
    }
}
