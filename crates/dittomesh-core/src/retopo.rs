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

/// Snaps a single 3D point onto the nearest point of `target` offset by `offset` along its surface normal.
pub fn snap_point_to_surface(target: &GeometryStore, p: [f32; 3], offset: f32) -> Option<([f32; 3], [f32; 3])> {
    if target.tri_count() == 0 {
        return None;
    }
    let idx = TriSpatialIndex::build(target);
    let hit = idx.nearest(p, None)?;
    Some(eval_tri_hit(target, hit.tri, hit.bary, offset))
}

/// 16-core Shrinkwrap projection of all vertices in `mesh` onto `target`.
pub fn shrinkwrap_vertices(mesh: &mut Mesh, target: &GeometryStore, offset: f32, mode: ShrinkwrapMode) -> u32 {
    if target.tri_count() == 0 || mesh.geom.vertex_count() == 0 {
        return 0;
    }
    let vc = mesh.geom.vertex_count();
    let index = TriSpatialIndex::build(target);
    let ray_bvh = if mode == ShrinkwrapMode::Project {
        let mut b = RayBvh::new();
        b.build(target);
        Some(b)
    } else {
        None
    };
    let max_d = target.aabb.extent().iter().copied().fold(10.0f32, f32::max) * 4.0;

    let mut out_pos = vec![[0.0f32; 3]; vc];
    let px = &mesh.geom.px;
    let py = &mesh.geom.py;
    let pz = &mesh.geom.pz;
    let nx = &mesh.geom.nx;
    let ny = &mesh.geom.ny;
    let nz = &mesh.geom.nz;
    let out_ptr = out_pos.as_mut_ptr() as usize;

    parallel_for(vc, 64, |v0, v1| unsafe {
        let dst = out_ptr as *mut [f32; 3];
        for v in v0..v1 {
            let p = [px[v], py[v], pz[v]];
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
            }
            if snapped.is_none()
                && let Some(hit) = index.nearest(p, None)
            {
                snapped = Some(eval_tri_hit(target, hit.tri, hit.bary, offset).0);
            }
            *dst.add(v) = snapped.unwrap_or(p);
        }
    });

    for (v, p) in out_pos.into_iter().enumerate() {
        mesh.geom.px[v] = p[0];
        mesh.geom.py[v] = p[1];
        mesh.geom.pz[v] = p[2];
    }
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
        for v in 0..n {
            if !topo.vert_alive.get(v) {
                continue;
            }
            let vu = v as u32;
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
        let idx = TriSpatialIndex::build(tg);
        for i in 0..4 {
            if let Some(hit) = idx.nearest(corners[i], None) {
                let (sp, sn) = eval_tri_hit(tg, hit.tri, hit.bary, offset);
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

    let target_index = target.filter(|tg| tg.tri_count() > 0).map(TriSpatialIndex::build);
    let (snapped_click, click_n) = match (target, target_index.as_ref()) {
        (Some(tg), Some(idx)) => idx
            .nearest(click_pos, None)
            .map(|h| eval_tri_hit(tg, h.tri, h.bary, offset))
            .unwrap_or((click_pos, [0.0, 1.0, 0.0])),
        _ => (click_pos, [0.0, 1.0, 0.0]),
    };

    // Find closest open boundary edge (radial_count == 1).
    let mut best_edge: Option<(u32, u32, f32)> = None;
    for e in 0..topo.total_edge_slots() {
        if !topo.edge_alive.get(e) {
            continue;
        }
        if topo.edge_radial_count(e as u32) != 1 {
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
        let p2 = match (target, target_index.as_ref()) {
            (Some(tg), Some(idx)) => idx.nearest(raw_p2, None).map_or(raw_p2, |h| eval_tri_hit(tg, h.tri, h.bary, offset).0),
            _ => raw_p2,
        };
        let p3 = match (target, target_index.as_ref()) {
            (Some(tg), Some(idx)) => idx.nearest(raw_p3, None).map_or(raw_p3, |h| eval_tri_hit(tg, h.tri, h.bary, offset).0),
            _ => raw_p3,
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
    let mut touched = 0u32;

    // 1. Initial snap of target vertices onto the surface.
    for v in 0..vc {
        if use_sel && !mesh.attrs.vert_select.get(v) {
            continue;
        }
        let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        if let Some(hit) = index.nearest(p, None) {
            let (sp, _) = eval_tri_hit(target, hit.tri, hit.bary, offset);
            mesh.geom.px[v] = sp[0];
            mesh.geom.py[v] = sp[1];
            mesh.geom.pz[v] = sp[2];
            touched += 1;
        }
    }

    // 2. Optional tangential Laplacian relaxation + per-pass surface re-snap.
    let strength = relax_strength.clamp(0.0, 1.0);
    if strength > 1e-4 && iterations > 0 {
        mesh.geom.ensure_adjacency();
        let offsets = mesh.geom.adjacency.offsets.clone();
        let neighbors = mesh.geom.adjacency.neighbors.clone();
        let mut next_pos = vec![[0.0f32; 3]; vc];
        for _ in 0..iterations.min(20) {
            for v in 0..vc {
                let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
                if use_sel && !mesh.attrs.vert_select.get(v) {
                    next_pos[v] = p;
                    continue;
                }
                let s = offsets[v] as usize;
                let e = offsets[v + 1] as usize;
                if e <= s {
                    next_pos[v] = p;
                    continue;
                }
                let mut avg = [0.0f32; 3];
                for &nb in &neighbors[s..e] {
                    let nbu = nb as usize;
                    avg[0] += mesh.geom.px[nbu];
                    avg[1] += mesh.geom.py[nbu];
                    avg[2] += mesh.geom.pz[nbu];
                }
                let inv = 1.0 / (e - s) as f32;
                let cand = [
                    p[0] + (avg[0] * inv - p[0]) * strength,
                    p[1] + (avg[1] * inv - p[1]) * strength,
                    p[2] + (avg[2] * inv - p[2]) * strength,
                ];
                next_pos[v] = index
                    .nearest(cand, None)
                    .map_or(cand, |h| eval_tri_hit(target, h.tri, h.bary, offset).0);
            }
            for (v, p) in next_pos.iter().enumerate() {
                mesh.geom.px[v] = p[0];
                mesh.geom.py[v] = p[1];
                mesh.geom.pz[v] = p[2];
            }
        }
    }

    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
    touched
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
}
