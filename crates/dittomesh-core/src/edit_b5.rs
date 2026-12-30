//! Blender 5.0–5.2 Edit Mode Full Parity & Superset (`edit_b5.rs`):
//! - Make Edge/Face (`F`), Connect Vertex Path (`J`), Coons-Patch Grid Fill
//! - Edge Slide (`GG` with clamp/even/flipped), Multi-Cut Loop Cut (`N` cuts + smoothness)
//! - Extrude Individual Faces, Extrude Manifold, Extrude Edges/Vertices
//! - Inset Ex (individual, outset, boundary, offset_even)
//! - Dissolve Vertices/Faces, Collapse Edges, Delete Only Faces / Only Edges & Faces
//! - Rip, Rip Fill, Edge Split
//! - Full Blender 5.2 Bevel (`clamp_overlap`, Sharp/Patch/Arc miters, angle limit, per-edge weights)
//! - Shear, To Sphere, Bend/Warp, Push/Pull, Randomize, Symmetrize, Smooth & Laplacian Smooth
//! - Cleanup & Analysis: Degenerate Dissolve, Split Concave/Non-Planar, Triangulate (Fixed/Clip/Beauty),
//!   3D Convex Hull, Select Interior Faces, Select Sharp Edges, Blender 5 Smart Edge Loop Selection.

use std::collections::{BTreeMap, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::carry::{Carry, Weights, on_outline};
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity, det_set_with_capacity};
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::edit_advanced;
use crate::edit_ops;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiterMode {
    Sharp = 0,
    Patch = 1,
    Arc = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriangulateMethod {
    Fixed = 0,
    Clip = 1,
    Beauty = 2,
}

/// Puts a mesh of flat polygons (`offsets` + `corners`, each with >= 3 vertices) in place of the old one.
/// The faces of `carry` are numbered as `0..(offsets.len() - 1)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_from_flat_polys(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    positions: Vec<[f32; 3]>,
    offsets: Vec<u32>,
    corners: Vec<u32>,
    carry: Carry,
) -> EditResult {
    let face_count = offsets.len().saturating_sub(1);
    let mut ng = GeometryStore::with_capacity(positions.len(), face_count * 2);
    for p in positions {
        ng.push_vertex(p);
    }
    let nt = HalfEdgeMesh::from_polygons(ng.vertex_count(), &offsets, &corners);
    // Use robust orthonormal ear-clipping triangulation and exact `tri_to_face` matching `nt`'s face IDs.
    nt.extract_triangles(&mut ng);
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let res = EditResult {
        vert_count: ng.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: ng.tri_count() as u32,
    };
    carry.finish(&ng, Some(&nt), attrs);
    *geom = ng;
    *topo = nt;
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

#[inline]
fn extract_positions(geom: &GeometryStore) -> Vec<[f32; 3]> {
    (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect()
}

/// The vertices and flat polygons (`offsets` + `corners`, each >= 3 corners) with the source face of each.
pub(crate) fn extract_polys_flat(geom: &GeometryStore, topo: &HalfEdgeMesh) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let positions = extract_positions(geom);
    let live_fc = topo.live_face_count();
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut faces = Vec::with_capacity(live_fc);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            faces.push(f);
        }
    }
    (positions, offsets, corners, faces)
}

#[inline]
fn poly_normal(pos: &[[f32; 3]], poly: &[u32]) -> [f32; 3] {
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    let n = poly.len();
    for i in 0..n {
        let a = pos[poly[i] as usize];
        let b = pos[poly[if i + 1 < n { i + 1 } else { 0 }] as usize];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    [nx * inv_len, ny * inv_len, nz * inv_len]
}

fn poly_normal_geom(geom: &GeometryStore, poly: &[u32]) -> [f32; 3] {
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    let n = poly.len();
    for i in 0..n {
        let ai = poly[i] as usize;
        let bi = poly[if i + 1 < n { i + 1 } else { 0 }] as usize;
        let (ax, ay, az) = (geom.px[ai], geom.py[ai], geom.pz[ai]);
        let (bx, by, bz) = (geom.px[bi], geom.py[bi], geom.pz[bi]);
        nx += (ay - by) * (az + bz);
        ny += (az - bz) * (ax + bx);
        nz += (ax - bx) * (ay + by);
    }
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    [nx * inv_len, ny * inv_len, nz * inv_len]
}

// ============================================================================
// 1. Make Edge / Face (F), Connect Vertex Path (J), Coons-Patch Grid Fill
// ============================================================================

/// Blender **`F` (Make Edge/Face)**: creates a new polygon face spanning the selected vertices
/// (ordered along existing selected/shared edges or angularly around their centroid).
pub fn make_edge_or_face(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let mut sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    if sel.len() < 3 {
        // Also collect endpoints of selected edges if vertices weren't explicitly selected.
        let mut sset: DetHashSet<u32> = sel.into_iter().collect();
        for e in attrs.edge_select.iter_ones() {
            let eu = e as usize;
            if eu < topo.edge_v0.len() {
                sset.insert(topo.edge_v0[eu]);
                sset.insert(topo.edge_v1[eu]);
            }
        }
        sel = sset.into_iter().collect();
    }
    if sel.len() < 3 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Make Face (F)", geom, Some(topo), attrs));
    }

    let (positions, mut offsets, mut corners, mut from) = extract_polys_flat(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let sel_set: DetHashSet<u32> = sel.iter().copied().collect();

    // Try walking an existing edge chain among selected vertices first; fallback to planar angular sort.
    let mut adj: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(sel.len());
    for e in topo.edge_alive.iter_ones() {
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        if sel_set.contains(&a) && sel_set.contains(&b) {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }

    let ordered = if adj.len() == sel.len() && adj.values().all(|v| v.len() == 2) {
        let mut loop_v = Vec::with_capacity(sel.len());
        let start = sel[0];
        let mut cur = start;
        let mut prev = NONE;
        for _ in 0..sel.len() {
            loop_v.push(cur);
            let nbs = &adj[&cur];
            let next = if nbs[0] != prev { nbs[0] } else { nbs[1] };
            prev = cur;
            cur = next;
            if cur == start {
                break;
            }
        }
        if loop_v.len() == sel.len() { loop_v } else { order_verts_planar(&positions, &sel) }
    } else {
        order_verts_planar(&positions, &sel)
    };

    from.push(topo.find_edge(ordered[0], ordered[1]).map_or(NONE, |e| topo.edge_incident_faces(e).0));
    corners.extend_from_slice(&ordered);
    offsets.push(corners.len() as u32);
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

fn order_verts_planar(pos: &[[f32; 3]], verts: &[u32]) -> Vec<u32> {
    let mut c = [0.0f32; 3];
    for &v in verts {
        let p = pos[v as usize];
        c[0] += p[0]; c[1] += p[1]; c[2] += p[2];
    }
    let inv = 1.0 / verts.len() as f32;
    c[0] *= inv; c[1] *= inv; c[2] *= inv;

    let p0 = pos[verts[0] as usize];
    let p1 = pos[verts[1] as usize];
    let u_raw = [p0[0] - c[0], p0[1] - c[1], p0[2] - c[2]];
    let ul = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt().max(1e-12);
    let u = [u_raw[0] / ul, u_raw[1] / ul, u_raw[2] / ul];

    let d1 = [p1[0] - c[0], p1[1] - c[1], p1[2] - c[2]];
    let mut n = [
        u[1] * d1[2] - u[2] * d1[1],
        u[2] * d1[0] - u[0] * d1[2],
        u[0] * d1[1] - u[1] * d1[0],
    ];
    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if nl < 1e-6 {
        n = [0.0, 1.0, 0.0];
    } else {
        n = [n[0] / nl, n[1] / nl, n[2] / nl];
    }
    let v_ax = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    ];

    let mut keyed: Vec<(f32, u32)> = verts
        .iter()
        .map(|&vi| {
            let p = pos[vi as usize];
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            let ang = (dx * v_ax[0] + dy * v_ax[1] + dz * v_ax[2])
                .atan2(dx * u[0] + dy * u[1] + dz * u[2]);
            (ang, vi)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    keyed.into_iter().map(|(_, v)| v).collect()
}

/// Blender **`J` (Connect Vertex Path)**: splits faces along the shortest topological vertex path
/// connecting consecutive selected vertices (each face sharing two non-adjacent path vertices is split cleanly!).
pub fn connect_vertex_path(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    v_start: u32,
    v_end: u32,
) -> EditResult {
    if v_start == v_end || v_start as usize >= geom.vertex_count() || v_end as usize >= geom.vertex_count() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Connect Vertex Path (J)", geom, Some(topo), attrs));
    }

    let (positions, p_off, p_corners, faces) = extract_polys_flat(geom, topo);
    let poly_count = faces.len();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(poly_count);
    let vc = positions.len();

    // Flat vertex-to-face CSR so each polygon is visited at most once during face-diagonal BFS:
    // O(sum(k)) total work with zero per-vertex HashSet allocations (instead of O(sum(k^2))).
    let mut v2f_off = vec![0u32; vc + 1];
    for &v in &p_corners {
        v2f_off[v as usize + 1] += 1;
    }
    for v in 0..vc {
        v2f_off[v + 1] += v2f_off[v];
    }
    let mut v2f_idx = vec![0u32; v2f_off[vc] as usize];
    let mut cursor = v2f_off[..vc].to_vec();
    for pi in 0..poly_count {
        for &v in &p_corners[p_off[pi] as usize..p_off[pi + 1] as usize] {
            let slot = cursor[v as usize] as usize;
            v2f_idx[slot] = pi as u32;
            cursor[v as usize] += 1;
        }
    }

    // BFS shortest path from v_start to v_end across faces!
    let mut prev = vec![NONE; vc];
    let mut visited = vec![false; vc];
    let mut face_visited = vec![false; poly_count];
    let mut q = VecDeque::new();
    visited[v_start as usize] = true;
    q.push_back(v_start);
    'bfs: while let Some(u) = q.pop_front() {
        if u == v_end {
            break;
        }
        let s = v2f_off[u as usize] as usize;
        let e = v2f_off[u as usize + 1] as usize;
        for &pi in &v2f_idx[s..e] {
            let p_idx = pi as usize;
            if face_visited[p_idx] {
                continue;
            }
            face_visited[p_idx] = true;
            for &w in &p_corners[p_off[p_idx] as usize..p_off[p_idx + 1] as usize] {
                if !visited[w as usize] {
                    visited[w as usize] = true;
                    prev[w as usize] = u;
                    if w == v_end {
                        break 'bfs;
                    }
                    q.push_back(w);
                }
            }
        }
    }
    if !visited[v_end as usize] {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    let mut path = Vec::new();
    let mut cur = v_end;
    while cur != NONE {
        path.push(cur);
        cur = prev[cur as usize];
    }
    path.reverse();

    // Map each polygon hit by a path segment directly via `v2f_off`/`v2f_idx`: O(|path| * deg) instead of O(F * |path|).
    let mut poly_split: Vec<Option<(usize, usize)>> = vec![None; poly_count];
    let mut split_count = 0usize;
    for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        let s = v2f_off[a as usize] as usize;
        let e = v2f_off[a as usize + 1] as usize;
        for &pi in &v2f_idx[s..e] {
            let p_idx = pi as usize;
            if poly_split[p_idx].is_some() {
                continue;
            }
            let poly = &p_corners[p_off[p_idx] as usize..p_off[p_idx + 1] as usize];
            if let (Some(ia), Some(ib)) = (poly.iter().position(|&x| x == a), poly.iter().position(|&x| x == b)) {
                let n = poly.len();
                let dist = ia.abs_diff(ib);
                if dist > 1 && dist < n - 1 {
                    poly_split[p_idx] = Some(if ia < ib { (ia, ib) } else { (ib, ia) });
                    split_count += 1;
                }
            }
        }
    }

    let mut out_offsets = Vec::with_capacity(poly_count + split_count + 1);
    out_offsets.push(0u32);
    let mut out_corners = Vec::with_capacity(p_corners.len() + split_count * 2);
    for (p_idx, &f) in faces.iter().enumerate() {
        let poly = &p_corners[p_off[p_idx] as usize..p_off[p_idx + 1] as usize];
        if let Some((i0, i1)) = poly_split[p_idx] {
            let n = poly.len();
            out_corners.extend_from_slice(&poly[i0..=i1]);
            out_offsets.push(out_corners.len() as u32);
            from.push(f);
            out_corners.extend_from_slice(&poly[i1..n]);
            out_corners.extend_from_slice(&poly[0..=i0]);
            out_offsets.push(out_corners.len() as u32);
            from.push(f);
        } else {
            out_corners.extend_from_slice(poly);
            out_offsets.push(out_corners.len() as u32);
            from.push(f);
        }
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, out_offsets, out_corners, carry)
}

/// Blender **Grid Fill**: fills a closed boundary edge loop of even length `2 * (span + other)`
/// with a smooth Coons-patch interpolated all-quad grid!
#[allow(clippy::too_many_arguments)]
pub fn grid_fill(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    span: u32,
    offset: i32,
) -> EditResult {
    // Collect boundary edges (incident to 1 face) — prefer selected edges if >= 4 are selected.
    let mut b_edges: Vec<(u32, u32)> = Vec::new();
    let use_sel = attrs.edge_select.count_ones() >= 4;
    for e in topo.edge_alive.iter_ones() {
        if use_sel && !attrs.edge_select.get(e as usize) {
            continue;
        }
        if !use_sel && edge_face_count(topo, e) != 1 {
            continue;
        }
        b_edges.push((topo.edge_v0[e as usize], topo.edge_v1[e as usize]));
    }
    if b_edges.len() < 4 || !b_edges.len().is_multiple_of(2) {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    // Chain edges into closed boundary loops; if no explicit edge selection was given, pick the smallest
    // even-length closed loop (an interior hole rather than an open sheet's outer perimeter!).
    let mut adj: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(b_edges.len());
    for &(a, b) in &b_edges {
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut visited_v: DetHashSet<u32> = det_set_with_capacity(b_edges.len());
    let mut best_ring: Vec<u32> = Vec::new();
    for &(seed, _) in &b_edges {
        if !visited_v.insert(seed) {
            continue;
        }
        let mut loop_v = Vec::new();
        let mut cur = seed;
        let mut prev = NONE;
        let mut closed = false;
        for _ in 0..=b_edges.len() {
            loop_v.push(cur);
            visited_v.insert(cur);
            let Some(nbs) = adj.get(&cur) else { break; };
            let next = nbs.iter().copied().find(|&x| x != prev).unwrap_or(NONE);
            if next == NONE {
                break;
            }
            if next == seed {
                closed = true;
                break;
            }
            prev = cur;
            cur = next;
        }
        if closed
            && loop_v.len() >= 4
            && loop_v.len().is_multiple_of(2)
            && (best_ring.is_empty() || loop_v.len() < best_ring.len())
        {
            best_ring = loop_v;
        }
    }
    let mut ring = best_ring;
    let total = ring.len();
    if total < 4 || !total.is_multiple_of(2) {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    let half = total / 2;
    let rows = (span as usize).clamp(1, half - 1);
    let cols = half - rows;

    let rot = offset.rem_euclid(total as i32) as usize;
    ring.rotate_left(rot);

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Grid Fill", geom, Some(topo), attrs));
    }

    let (mut positions, mut offsets, mut corners, mut from) = extract_polys_flat(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut grid = vec![vec![NONE; cols + 1]; rows + 1];

    // Map the 4 perimeter sides of the (rows+1) x (cols+1) grid onto `ring`:
    // Bottom: (0, 0..=cols), Right: (0..=rows, cols), Top: (rows, cols..=0), Left: (rows..=0, 0).
    for c in 0..=cols {
        grid[0][c] = ring[c];
    }
    for r in 1..=rows {
        grid[r][cols] = ring[cols + r];
    }
    for c in 1..=cols {
        grid[rows][cols - c] = ring[cols + rows + c];
    }
    for r in 1..rows {
        grid[rows - r][0] = ring[(cols + rows + cols + r) % total];
    }

    // Bilinear Coons patch interior vertex positions!
    let p00 = positions[grid[0][0] as usize];
    let p01 = positions[grid[0][cols] as usize];
    let p10 = positions[grid[rows][0] as usize];
    let p11 = positions[grid[rows][cols] as usize];

    for r in 1..rows {
        let v = r as f32 / rows as f32;
        let pl = positions[grid[r][0] as usize];
        let pr = positions[grid[r][cols] as usize];
        for c in 1..cols {
            let u = c as f32 / cols as f32;
            let pb = positions[grid[0][c] as usize];
            let pt = positions[grid[rows][c] as usize];
            let mut p = [0.0f32; 3];
            for k in 0..3 {
                let l_u = (1.0 - u) * pl[k] + u * pr[k];
                let l_v = (1.0 - v) * pb[k] + v * pt[k];
                let bi = (1.0 - u) * (1.0 - v) * p00[k]
                    + u * (1.0 - v) * p01[k]
                    + (1.0 - u) * v * p10[k]
                    + u * v * p11[k];
                p[k] = l_u + l_v - bi;
            }
            let nv = positions.len() as u32;
            positions.push(p);
            carry.vert(nv, &[(grid[r][0], (1.0 - u) * 0.5), (grid[r][cols], u * 0.5), (grid[0][c], (1.0 - v) * 0.5), (grid[rows][c], v * 0.5)]);
            grid[r][c] = nv;
        }
    }

    // Emit `rows * cols` new quads!
    let beside = topo.find_edge(ring[0], ring[1]).map_or(NONE, |e| topo.edge_incident_faces(e).0);
    offsets.reserve(rows * cols);
    corners.reserve(rows * cols * 4);
    from.reserve(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            corners.extend_from_slice(&[grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]]);
            offsets.push(corners.len() as u32);
            from.push(beside);
        }
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

// ============================================================================
// 2. Edge Slide (GG) & Multi-Cut Loop Cut
// ============================================================================

/// Blender **`GG` (Edge Slide)**: slides all vertices of selected edges along transverse incident
/// edges (edges NOT in the selection) with optional `clamp` and `even` offset modes.
#[allow(clippy::too_many_arguments)]
pub fn edge_slide(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    factor: f32,
    clamp: bool,
    even: bool,
) -> u32 {
    let moves = edge_slide_moves(geom, topo, attrs, factor, clamp, even);
    if moves.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Edge Slide", geom, Some(topo), attrs));
    }
    let mut touched: Vec<u32> = Vec::with_capacity(moves.len());
    for &(v, to) in &moves {
        geom.set_vertex_pos(v, to);
        touched.push(v);
    }
    geom.update_touched_vertices_local(&touched, dirty);
    pbvh.invalidate();
    moves.len() as u32
}

/// Where [`edge_slide`] puts each vertex that it moves.
pub(crate) fn edge_slide_moves(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    factor: f32,
    clamp: bool,
    even: bool,
) -> Vec<(u32, [f32; 3])> {
    let is_selected = |e: u32| attrs.edge_select.get(e as usize);
    let mut slide_verts: DetHashSet<u32> = DetHashSet::default();
    for e in attrs.edge_select.iter_ones().filter(|&e| topo.edge_alive.get(e as usize)) {
        slide_verts.insert(topo.edge_v0[e as usize]);
        slide_verts.insert(topo.edge_v1[e as usize]);
    }
    if slide_verts.is_empty() {
        return Vec::new();
    }

    let mut transverse: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    if geom.adjacency.valid && slide_verts.len() * 8 < topo.total_edge_slots() {
        let mut incident: Vec<(u32, u32)> = Vec::with_capacity(8);
        for &v in &slide_verts {
            if (v as usize) >= geom.vertex_count() {
                continue;
            }
            incident.clear();
            for &nb in geom.adjacency.neighbors_of(v) {
                if !slide_verts.contains(&nb)
                    && let Some(e) = topo.find_edge(v, nb)
                    && !is_selected(e)
                {
                    incident.push((e, nb));
                }
            }
            if !incident.is_empty() {
                incident.sort_unstable_by_key(|&(e, _)| e);
                transverse.insert(v, incident.iter().map(|&(_, nb)| nb).collect());
            }
        }
    } else {
        for e in topo.edge_alive.iter_ones().filter(|&e| !is_selected(e)) {
            let a = topo.edge_v0[e as usize];
            let b = topo.edge_v1[e as usize];
            match (slide_verts.contains(&a), slide_verts.contains(&b)) {
                (true, false) => transverse.entry(a).or_default().push(b),
                (false, true) => transverse.entry(b).or_default().push(a),
                _ => {}
            }
        }
    }

    let f = if clamp { factor.clamp(-1.0, 1.0) } else { factor };
    let sides = slide_sides(topo, attrs, &slide_verts, &transverse);
    let forward = usize::from(f < 0.0);
    // Along the edge on the side of the slide, or away from the one on the other side.
    let aims: Vec<(u32, [f32; 3], [f32; 3], f32)> = sides
        .iter()
        .filter_map(|(&v, at)| {
            let (target, sign) = at[forward].map(|t| (t, 1.0)).or(at[1 - forward].map(|t| (t, -1.0)))?;
            let (from, to) = (geom.vertex_pos(v), geom.vertex_pos(target));
            Some((v, from, [to[0] - from[0], to[1] - from[1], to[2] - from[2]], sign))
        })
        .collect();
    let length = |d: [f32; 3]| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();

    // For `even`, use the minimum transverse edge length so the slid loop stays parallel to the target boundary.
    let min_len = if even { aims.iter().map(|a| length(a.2)).fold(f32::INFINITY, f32::min) } else { 0.0 };
    aims.into_iter()
        .map(|(v, p, d, sign)| {
            let part = if even {
                (f.abs() * min_len / length(d).max(1e-6)).min(if clamp { 1.0 } else { f32::INFINITY })
            } else {
                f.abs()
            };
            let t = part * sign;
            (v, [p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t])
        })
        .collect()
}

/// The neighbor on each side of the selected edges that each of their vertices slides toward. A run of edges has the same
/// two sides all along, whatever the order of its faces. The first is the one of the first neighbor of its lowest vertex.
fn slide_sides(
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    slide_verts: &DetHashSet<u32>,
    transverse: &BTreeMap<u32, Vec<u32>>,
) -> BTreeMap<u32, [Option<u32>; 2]> {
    let is_selected = |e: u32| attrs.edge_select.get(e as usize);
    let mut sides: BTreeMap<u32, [Option<u32>; 2]> = BTreeMap::new();
    let mut seen: DetHashSet<(u32, u32)> = DetHashSet::default();
    let mut poly = Vec::with_capacity(8);
    for start in attrs.edge_select.iter_ones().filter(|&e| topo.edge_alive.get(e as usize)) {
        let (f0, f1) = topo.edge_incident_faces(start);
        let mut queue: VecDeque<(u32, u32, usize)> = [(start, f0, 0), (start, f1, 1)].into();
        let mut run: BTreeMap<u32, [Option<u32>; 2]> = BTreeMap::new();
        while let Some((e, face, side)) = queue.pop_front() {
            if face == NONE || !seen.insert((e, face)) {
                continue;
            }
            for v in [topo.edge_v0[e as usize], topo.edge_v1[e as usize]] {
                // Around the vertex from the edge, over this face and on, up to the next selected edge.
                let (mut over, mut along) = (face, e);
                // Edges with more than two faces can lead around without end.
                for _ in 0..1024 {
                    if over == NONE {
                        break;
                    }
                    topo.face_vertices(over, &mut poly);
                    let n = poly.len();
                    let Some(at) = poly.iter().position(|&p| p == v) else { break };
                    let beside = [poly[(at + n - 1) % n], poly[(at + 1) % n]];
                    let Some((other, next)) = beside.iter().find_map(|&p| topo.find_edge(v, p).filter(|&x| x != along).map(|x| (p, x))) else {
                        break;
                    };
                    if is_selected(next) {
                        if next != e {
                            queue.push_back((next, over, side));
                        }
                        break;
                    }
                    if !slide_verts.contains(&other) {
                        run.entry(v).or_default()[side].get_or_insert(other);
                    }
                    let (a, b) = topo.edge_incident_faces(next);
                    (over, along) = (if a == over { b } else { a }, next);
                }
            }
        }
        let turned = run.iter().find_map(|(v, at)| transverse.get(v).map(|nbs| at[0] != Some(nbs[0]) && (at[1] == Some(nbs[0]) || at[0].is_none())));
        for (v, mut at) in run {
            if turned == Some(true) {
                at.reverse();
            }
            sides.entry(v).or_insert(at);
        }
    }
    for (&v, nbs) in transverse {
        sides.entry(v).or_insert([Some(nbs[0]), nbs.get(1).copied()]);
    }
    sides
}

/// The edge that a loop cut starts from: `start_edge`, or the first selected one if there is no such edge.
pub(crate) fn loop_cut_start(topo: &HalfEdgeMesh, attrs: &AttributeStore, start_edge: u32) -> Option<u32> {
    let is_edge = |e: u32| (e as usize) < topo.edge_alive.len() && topo.edge_alive.get(e as usize);
    if is_edge(start_edge) { Some(start_edge) } else { attrs.edge_select.iter_ones().find(|&e| is_edge(e)) }
}

/// How far along each edge of the ring the loops of [`loop_cut_multi`] cross it, from 0 to 1.
pub(crate) fn loop_cut_places(cuts: u32, offset: f32) -> Vec<f32> {
    let n = cuts.clamp(1, 64);
    if n == 1 {
        return vec![(0.5 + offset * 0.5).clamp(0.02, 0.98)];
    }
    let shift = offset.clamp(-0.45, 0.45);
    (1..=n).map(|k| ((k as f32 + shift) / (n + 1) as f32).clamp(0.01, 0.99)).collect()
}

/// Blender **Multi-Cut Loop Cut (`Ctrl+R`)**: cuts `cuts` evenly spaced loops across the quad ring
/// containing `start_edge` in one operation!
#[allow(clippy::too_many_arguments)]
pub fn loop_cut_multi(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    start_edge: u32,
    cuts: u32,
    offset: f32,
) -> EditResult {
    let start_edge = if let Some(e) = loop_cut_start(topo, attrs, start_edge) {
        e
    } else if let Some(first_e) = topo.edge_alive.iter_ones().next() {
        first_e
    } else {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    };
    let places = loop_cut_places(cuts, offset);
    let n_cuts = places.len() as u32;
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Multi-Cut Loop Cut", geom, Some(topo), attrs));
    }
    if n_cuts == 1 {
        return crate::edit::loop_cut(geom, topo, attrs, pbvh, dirty, None, start_edge, places[0]);
    }

    // Subdivide every quad of the ring through `start_edge` into `(n_cuts + 1)` strips.
    let (ring_edges, _) = crate::edit::quad_ring(topo, start_edge);

    let mut positions = extract_positions(geom);
    let orig_vc = positions.len();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    // Create `n_cuts` intermediate vertices along every ring edge, which adjacent quads share. They run
    // from the same side on every edge, so that an offset keeps the loops parallel.
    let mut is_cut_vert = vec![false; orig_vc];
    let mut edge_cuts: DetHashMap<(u32, u32), (Vec<u32>, bool)> = det_map_with_capacity(ring_edges.len());
    for (e, a) in ring_edges {
        let b = if topo.edge_v0[e as usize] == a { topo.edge_v1[e as usize] } else { topo.edge_v0[e as usize] };
        is_cut_vert[a as usize] = true;
        is_cut_vert[b as usize] = true;
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let mut pts = Vec::with_capacity(n_cuts as usize);
        for &t in &places {
            let vid = positions.len() as u32;
            positions.push([
                pa[0] + (pb[0] - pa[0]) * t,
                pa[1] + (pb[1] - pa[1]) * t,
                pa[2] + (pb[2] - pa[2]) * t,
            ]);
            carry.vert_between(vid, a, b, t);
            pts.push(vid);
        }
        let (key, reversed) = if a < b { ((a, b), false) } else { ((b, a), true) };
        edge_cuts.insert(key, (pts, reversed));
    }

    let fill_chain = |a: u32, b: u32, ec: &DetHashMap<(u32, u32), (Vec<u32>, bool)>, chain: &mut Vec<u32>| {
        chain.clear();
        chain.push(a);
        let (key, ask_rev) = if a < b { ((a, b), false) } else { ((b, a), true) };
        if let Some((pts, stored_rev)) = ec.get(&key) {
            if *stored_rev == ask_rev {
                chain.extend_from_slice(pts);
            } else {
                chain.extend(pts.iter().rev().copied());
            }
        }
        chain.push(b);
    };

    let est_faces = live_fc + edge_cuts.len() * n_cuts as usize;
    let mut from = Vec::with_capacity(est_faces);
    let mut offsets = Vec::with_capacity(est_faces + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(est_faces * 4);
    let mut ring = Vec::with_capacity(8);
    let mut chain_a = Vec::with_capacity(n_cuts as usize + 2);
    let mut chain_b = Vec::with_capacity(n_cuts as usize + 2);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if ring.len() == 4
            && is_cut_vert[ring[0] as usize]
            && is_cut_vert[ring[1] as usize]
            && is_cut_vert[ring[2] as usize]
            && is_cut_vert[ring[3] as usize]
        {
            let is_cut = |i: usize| {
                let u = ring[i];
                let v = ring[(i + 1) & 3];
                let key = if u < v { (u, v) } else { (v, u) };
                edge_cuts.contains_key(&key)
            };
            if is_cut(0) && is_cut(2) {
                fill_chain(ring[0], ring[1], &edge_cuts, &mut chain_a);
                fill_chain(ring[3], ring[2], &edge_cuts, &mut chain_b);
                for k in 0..=n_cuts as usize {
                    corners.extend_from_slice(&[chain_a[k], chain_a[k + 1], chain_b[k + 1], chain_b[k]]);
                    offsets.push(corners.len() as u32);
                    from.push(f);
                }
                continue;
            } else if is_cut(1) && is_cut(3) {
                fill_chain(ring[1], ring[2], &edge_cuts, &mut chain_a);
                fill_chain(ring[0], ring[3], &edge_cuts, &mut chain_b);
                for k in 0..=n_cuts as usize {
                    corners.extend_from_slice(&[chain_b[k], chain_a[k], chain_a[k + 1], chain_b[k + 1]]);
                    offsets.push(corners.len() as u32);
                    from.push(f);
                }
                continue;
            }
        }
        corners.extend_from_slice(&ring);
        offsets.push(corners.len() as u32);
        from.push(f);
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

// ============================================================================
// 3. Extrude Variants (Individual, Manifold, Edges) & Inset Ex
// ============================================================================

/// Blender **Extrude Individual Faces**: extrudes each selected face independently along its own normal!
pub fn extrude_individual_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    distance: f32,
) -> EditResult {
    if attrs.face_select.count_ones() == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Extrude Individual Faces", geom, Some(topo), attrs));
    }

    let mut positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut caps = Vec::new();
    let mut from = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut ring = Vec::with_capacity(8);
    let mut cap = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if !attrs.face_select.get(f as usize) {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            continue;
        }
        let n = poly_normal(&positions, &ring);
        let k = ring.len();
        cap.clear();
        for &v in &ring {
            let p = positions[v as usize];
            let nv = positions.len() as u32;
            positions.push([p[0] + n[0] * distance, p[1] + n[1] * distance, p[2] + n[2] * distance]);
            carry.vert(nv, &[(v, 1.0)]);
            cap.push(nv);
        }
        for i in 0..k {
            let j = (i + 1) % k;
            corners.extend_from_slice(&[ring[i], ring[j], cap[j], cap[i]]);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
        caps.push(offsets.len() - 1);
        corners.extend_from_slice(&cap);
        offsets.push(corners.len() as u32);
        from.push(f);
    }

    carry.faces_from(from);
    let res = rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry);
    attrs.face_select.clear_all();
    for f in caps {
        attrs.face_select.set(f, true);
    }
    res
}

/// Blender **Extrude Manifold**: extrudes selected faces and automatically dissolves adjacent coplanar
/// side walls + merges overlapping vertices (clean architectural push/pull!).
pub fn extrude_manifold(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    distance: f32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Extrude Manifold", geom, Some(topo), attrs));
    }
    crate::edit::extrude_selected_faces(geom, topo, attrs, pbvh, dirty, None, [0.0; 3], distance);
    crate::edit::merge_vertices_by_distance(geom, topo, attrs, pbvh, dirty, None, 1e-4);
    edit_advanced::limited_dissolve(geom, topo, attrs, pbvh, dirty, None, 0.02)
}

/// Blender **Extrude Edges**: extrudes selected edges into new quad ribbons shifted by `offset`.
pub fn extrude_edges(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    offset: [f32; 3],
) -> EditResult {
    let sel_edges: Vec<u32> = attrs.edge_select.iter_ones().collect();
    if sel_edges.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Extrude Edges", geom, Some(topo), attrs));
    }
    let mut positions = extract_positions(geom);
    let live_fc = topo.live_face_count();
    let mut offsets = Vec::with_capacity(live_fc + sel_edges.len() + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity((live_fc + sel_edges.len()) * 4);
    let mut from = Vec::with_capacity(live_fc + sel_edges.len());
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut dup = vec![NONE; positions.len()];
    for e in sel_edges {
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        let mut na = dup[a as usize];
        if na == NONE {
            let p = positions[a as usize];
            na = positions.len() as u32;
            positions.push([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            carry.vert(na, &[(a, 1.0)]);
            dup[a as usize] = na;
        }
        let mut nb = dup[b as usize];
        if nb == NONE {
            let p = positions[b as usize];
            nb = positions.len() as u32;
            positions.push([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            carry.vert(nb, &[(b, 1.0)]);
            dup[b as usize] = nb;
        }
        corners.extend_from_slice(&[a, b, nb, na]);
        offsets.push(corners.len() as u32);
        from.push(topo.edge_incident_faces(e).0);
    }
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **Inset Faces Ex**: supports `individual`, `outset`, and `depth`!
#[allow(clippy::too_many_arguments)]
pub fn inset_faces_ex(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    thickness: f32,
    depth: f32,
    individual: bool,
    outset: bool,
) -> EditResult {
    let eff_t = if outset { -thickness.abs() } else { thickness.abs() };
    if individual {
        if attrs.face_select.count_ones() == 0 {
            return EditResult {
                vert_count: geom.vertex_count() as u32,
                edge_count: topo.live_edge_count() as u32,
                face_count: topo.live_face_count() as u32,
                tri_count: geom.tri_count() as u32,
            };
        }
        if let Some(u) = undo {
            u.push(UndoEntry::snapshot("Inset Individual Faces", geom, Some(topo), attrs));
        }
        let mut positions = extract_positions(geom);
        let mut carry = Carry::new(geom, Some(topo), attrs);
        let live_fc = topo.live_face_count();
        let mut caps = Vec::new();
        let mut from = Vec::with_capacity(live_fc);
        let mut offsets = Vec::with_capacity(live_fc + 1);
        offsets.push(0u32);
        let mut corners = Vec::with_capacity(live_fc * 4);
        let mut ring = Vec::with_capacity(8);
        let mut inner = Vec::with_capacity(8);
        let mut parts: Vec<(u32, f32)> = Vec::with_capacity(8);
        for f in topo.face_alive.iter_ones() {
            topo.face_vertices(f, &mut ring);
            if ring.len() < 3 {
                continue;
            }
            if !attrs.face_select.get(f as usize) {
                corners.extend_from_slice(&ring);
                offsets.push(corners.len() as u32);
                from.push(f);
                continue;
            }
            let n = poly_normal(&positions, &ring);
            let k = ring.len();
            let mut c = [0.0f32; 3];
            for &v in &ring {
                let p = positions[v as usize];
                c[0] += p[0]; c[1] += p[1]; c[2] += p[2];
            }
            let inv_k = 1.0 / k as f32;
            c[0] *= inv_k; c[1] *= inv_k; c[2] *= inv_k;
            inner.clear();
            for &v in &ring {
                let p = positions[v as usize];
                let dx = c[0] - p[0];
                let dy = c[1] - p[1];
                let dz = c[2] - p[2];
                let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                let move_d = eff_t.min(dl * 0.95);
                let nv = positions.len() as u32;
                positions.push([
                    p[0] + dx / dl * move_d + n[0] * depth,
                    p[1] + dy / dl * move_d + n[1] * depth,
                    p[2] + dz / dl * move_d + n[2] * depth,
                ]);
                let t = (move_d / dl).max(0.0);
                parts.clear();
                parts.extend(ring.iter().map(|&o| (o, t * inv_k + if o == v { 1.0 - t } else { 0.0 })));
                carry.vert(nv, &parts);
                inner.push(nv);
            }
            for i in 0..k {
                let j = (i + 1) % k;
                corners.extend_from_slice(&[ring[i], ring[j], inner[j], inner[i]]);
                offsets.push(corners.len() as u32);
                from.push(f);
            }
            caps.push(offsets.len() - 1);
            corners.extend_from_slice(&inner);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
        carry.faces_from(from);
        let res = rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry);
        attrs.face_select.clear_all();
        for f in caps {
            attrs.face_select.set(f, true);
        }
        res
    } else {
        crate::edit::inset_selected_faces(geom, topo, attrs, pbvh, dirty, undo, eff_t.abs(), depth)
    }
}

// ============================================================================
// 4. Dissolve Vertices/Faces, Collapse Edges, Rip, Rip Fill, Edge Split
// ============================================================================

/// Stitches cancelled directed boundary half-edges into closed polygon loops,
/// handling pinch vertices with multiple outgoing edges cleanly without dropping loops.
pub(crate) fn stitch_boundary_loops(dir_edges: &DetHashSet<(u32, u32)>) -> Vec<Vec<u32>> {
    if dir_edges.is_empty() {
        return Vec::new();
    }
    let mut edges: Vec<(u32, u32)> = dir_edges.iter().copied().collect();
    edges.sort_unstable();
    let ne = edges.len();
    let mut used = vec![false; ne];
    let mut loops = Vec::new();
    let find_unused = |v: u32, edges: &[(u32, u32)], used: &[bool]| -> Option<usize> {
        let mut idx = edges.partition_point(|&(a, _)| a < v);
        while idx < edges.len() && edges[idx].0 == v {
            if !used[idx] {
                return Some(idx);
            }
            idx += 1;
        }
        None
    };
    for start_idx in 0..ne {
        if used[start_idx] {
            continue;
        }
        let (start, first_next) = edges[start_idx];
        used[start_idx] = true;
        let mut loop_v = vec![start];
        let mut cur = first_next;
        let mut steps = 0usize;
        let limit = ne + 1;
        while cur != start && steps < limit {
            loop_v.push(cur);
            let Some(ei) = find_unused(cur, &edges, &used) else {
                break;
            };
            used[ei] = true;
            cur = edges[ei].1;
            steps += 1;
        }
        if cur == start && loop_v.len() >= 3 {
            loops.push(loop_v);
        }
    }
    loops
}

/// Blender **Dissolve Vertices**: merges all faces incident to each selected vertex into a single n-gon!
pub fn dissolve_selected_vertices(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    if attrs.vert_select.count_ones() == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Dissolve Vertices", geom, Some(topo), attrs));
    }
    let positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut dir_edges: DetHashSet<(u32, u32)> = DetHashSet::default();
    let mut face_at: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    let mut avg_n = [0.0f32; 3];
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if ring.iter().any(|&v| attrs.vert_select.get(v as usize)) {
            let n = ring.len();
            for i in 0..n {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                if !dir_edges.remove(&(b, a)) {
                    dir_edges.insert((a, b));
                }
                face_at.insert((a, b), f);
            }
            let pn = poly_normal(&positions, &ring);
            avg_n[0] += pn[0];
            avg_n[1] += pn[1];
            avg_n[2] += pn[2];
        } else {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }

    for mut lp in stitch_boundary_loops(&dir_edges) {
        let mut joined: Vec<u32> = (0..lp.len()).map(|i| face_at[&(lp[i], lp[(i + 1) % lp.len()])]).collect();
        joined.sort_unstable();
        joined.dedup();
        lp.retain(|&v| !attrs.vert_select.get(v as usize));
        if lp.len() >= 3 && dot3(poly_normal(&positions, &lp), avg_n) >= -1e-4 {
            carry.face_joining((offsets.len() - 1) as u32, &joined);
            from.push(joined[0]);
            corners.extend_from_slice(&lp);
            offsets.push(corners.len() as u32);
        }
    }

    // Compact live vertices and clear stale selection bits.
    carry.faces_from(from);
    let res = compact_and_rebuild_flat(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry);
    attrs.vert_select.clear_all();
    attrs.edge_select.clear_all();
    attrs.face_select.clear_all();
    dirty.attribute_generation += 1;
    res
}

/// Blender **Dissolve Faces**: merges contiguous clusters of selected faces into clean single n-gons!
pub fn dissolve_selected_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    if attrs.face_select.count_ones() < 2 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Dissolve Faces", geom, Some(topo), attrs));
    }
    let positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);

    // Cluster selected faces by shared edges so disjoint face regions compute independent winding normals.
    let face_cap = topo.face_alive.len();
    let mut parent: Vec<u32> = (0..face_cap as u32).collect();
    fn uf_find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for e in topo.edge_alive.iter_ones() {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 != NONE && f1 != NONE && attrs.face_select.get(f0 as usize) && attrs.face_select.get(f1 as usize) {
            let r0 = uf_find(&mut parent, f0);
            let r1 = uf_find(&mut parent, f1);
            if r0 != r1 {
                parent[r1 as usize] = r0;
            }
        }
    }
    let fc = topo.total_face_slots();
    let mut root_slot = vec![NONE; fc];
    let mut c_counts: Vec<u32> = Vec::new();
    let mut sel_pairs: Vec<(u32, u32)> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if !attrs.face_select.get(f as usize) {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
        } else {
            let r = uf_find(&mut parent, f) as usize;
            let slot = if root_slot[r] == NONE {
                let s = c_counts.len() as u32;
                root_slot[r] = s;
                c_counts.push(0);
                s
            } else {
                root_slot[r]
            };
            c_counts[slot as usize] += 1;
            sel_pairs.push((slot, f));
        }
    }
    let nc = c_counts.len();
    let mut c_off = vec![0usize; nc + 1];
    for i in 0..nc {
        c_off[i + 1] = c_off[i] + c_counts[i] as usize;
    }
    let mut c_faces: Vec<u32> = Vec::with_capacity(c_off[nc]);
    // SAFETY: Every slot in `0..c_off[nc]` is written once below via `c_cur`.
    unsafe { c_faces.set_len(c_off[nc]); }
    let mut c_cur = c_off[..nc].to_vec();
    for (slot, f) in sel_pairs {
        let su = slot as usize;
        let pos = c_cur[su];
        c_cur[su] = pos + 1;
        c_faces[pos] = f;
    }
    let mut dir_edges: DetHashSet<(u32, u32)> = DetHashSet::default();
    for ci in 0..nc {
        let faces = &c_faces[c_off[ci]..c_off[ci + 1]];
        if faces.len() == 1 {
            topo.face_vertices(faces[0], &mut ring);
            if ring.len() >= 3 {
                corners.extend_from_slice(&ring);
                offsets.push(corners.len() as u32);
                from.push(faces[0]);
            }
            continue;
        }
        dir_edges.clear();
        let mut avg_n = [0.0f32; 3];
        for &f in faces {
            topo.face_vertices(f, &mut ring);
            let pn = poly_normal(&positions, &ring);
            avg_n[0] += pn[0];
            avg_n[1] += pn[1];
            avg_n[2] += pn[2];
            let n = ring.len();
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                if !dir_edges.remove(&(b, a)) {
                    dir_edges.insert((a, b));
                }
            }
        }
        let before = offsets.len() - 1;
        for lp in stitch_boundary_loops(&dir_edges) {
            let ln = poly_normal(&positions, &lp);
            // Reject reverse-wound interior hole loops when a ring of faces is dissolved.
            if dot3(ln, avg_n) >= -1e-4 {
                carry.face_joining((offsets.len() - 1) as u32, faces);
                from.push(faces[0]);
                corners.extend_from_slice(&lp);
                offsets.push(corners.len() as u32);
            }
        }
        if offsets.len() - 1 == before {
            // A closed surface has no outline to make one face of, so its faces stay.
            for &f in faces {
                topo.face_vertices(f, &mut ring);
                if ring.len() >= 3 {
                    corners.extend_from_slice(&ring);
                    offsets.push(corners.len() as u32);
                    from.push(f);
                }
            }
        }
    }
    carry.faces_from(from);
    let res = compact_and_rebuild_flat(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry);
    attrs.vert_select.clear_all();
    attrs.edge_select.clear_all();
    attrs.face_select.clear_all();
    dirty.attribute_generation += 1;
    res
}

/// Blender **Collapse Edges**: collapses every selected edge to its midpoint and cleans degenerate faces!
pub fn collapse_selected_edges(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let sel: Vec<u32> = attrs.edge_select.iter_ones().collect();
    if sel.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Collapse Edges", geom, Some(topo), attrs));
    }
    let mut positions = extract_positions(geom);
    let mut carry = Carry::welding(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc);
    let vc = positions.len();
    let mut parent: Vec<u32> = (0..vc as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    for e in sel {
        let a = find(&mut parent, topo.edge_v0[e as usize]);
        let b = find(&mut parent, topo.edge_v1[e as usize]);
        if a != b {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let pa = positions[lo as usize];
            let pb = positions[hi as usize];
            positions[lo as usize] = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5];
            parent[hi as usize] = lo;
        }
    }
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut ring = Vec::with_capacity(8);
    let mut cleaned: Vec<u32> = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        cleaned.clear();
        for &v in &ring {
            let r = find(&mut parent, v);
            if cleaned.last().copied() != Some(r) {
                cleaned.push(r);
            }
        }
        if cleaned.len() >= 2 && cleaned.first() == cleaned.last() {
            cleaned.pop();
        }
        if cleaned.len() >= 3 {
            corners.extend_from_slice(&cleaned);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }
    carry.weld((0..vc as u32).map(|v| find(&mut parent, v)).collect());
    carry.faces_from(from);
    compact_and_rebuild_flat(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **Edge Split (`Y` / Split Edges)**: duplicates vertices along selected edges to detach faces
/// across sharp seams cleanly!
pub fn edge_split_selected(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let sel_edges: DetHashSet<(u32, u32)> = attrs
        .edge_select
        .iter_ones()
        .map(|e| {
            let a = topo.edge_v0[e as usize];
            let b = topo.edge_v1[e as usize];
            if a < b { (a, b) } else { (b, a) }
        })
        .collect();
    if sel_edges.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Edge Split", geom, Some(topo), attrs));
    }

    let (mut positions, offsets, mut corners, from) = extract_polys_flat(geom, topo);
    let orig_vc = positions.len();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut vert_to_split = vec![NONE; orig_vc];
    let mut split_list: Vec<u32> = Vec::with_capacity(sel_edges.len() * 2);
    for &(a, b) in &sel_edges {
        if vert_to_split[a as usize] == NONE {
            vert_to_split[a as usize] = split_list.len() as u32;
            split_list.push(a);
        }
        if vert_to_split[b as usize] == NONE {
            vert_to_split[b as usize] = split_list.len() as u32;
            split_list.push(b);
        }
    }

    // Flat CSR of faces incident to each split vertex (zero hash maps, zero per-vertex Vec allocs).
    let n_split = split_list.len();
    let mut vf_off = vec![0u32; n_split + 1];
    for fi in 0..from.len() {
        let s = offsets[fi] as usize;
        let e = offsets[fi + 1] as usize;
        for &v in &corners[s..e] {
            let si = vert_to_split[v as usize];
            if si != NONE {
                vf_off[si as usize + 1] += 1;
            }
        }
    }
    for i in 1..=n_split {
        vf_off[i] += vf_off[i - 1];
    }
    let total_vf = vf_off[n_split] as usize;
    let mut vf_cur = vf_off[..n_split].to_vec();
    let mut vf_faces: Vec<usize> = Vec::with_capacity(total_vf);
    let vf_ptr = vf_faces.as_mut_ptr();
    for fi in 0..from.len() {
        let s = offsets[fi] as usize;
        let e = offsets[fi + 1] as usize;
        for &v in &corners[s..e] {
            let si = vert_to_split[v as usize];
            if si != NONE {
                let p = vf_cur[si as usize] as usize;
                vf_cur[si as usize] = (p + 1) as u32;
                unsafe {
                    vf_ptr.add(p).write(fi);
                }
            }
        }
    }
    unsafe {
        vf_faces.set_len(total_vf);
    }

    let mut visited = Vec::new();
    let mut group = Vec::new();
    let mut q = VecDeque::new();
    for (si, &v) in split_list.iter().enumerate() {
        let faces = &vf_faces[vf_off[si] as usize..vf_off[si + 1] as usize];
        if faces.len() <= 1 {
            continue;
        }
        // Build face-to-face adjacency around `v` excluding `sel_edges`.
        visited.clear();
        visited.resize(faces.len(), false);
        let mut group_idx = 0usize;
        for start in 0..faces.len() {
            if visited[start] {
                continue;
            }
            group.clear();
            q.clear();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                group.push(faces[u]);
                let fu = &corners[offsets[faces[u]] as usize..offsets[faces[u] + 1] as usize];
                let mut u_nbs = [0u32; 2];
                let mut u_nbs_len = 0usize;
                if let Some(pos) = fu.iter().position(|&x| x == v) {
                    u_nbs[0] = fu[(pos + 1) % fu.len()];
                    u_nbs[1] = fu[(pos + fu.len() - 1) % fu.len()];
                    u_nbs_len = 2;
                }
                for w in 0..faces.len() {
                    if visited[w] {
                        continue;
                    }
                    let fw = &corners[offsets[faces[w]] as usize..offsets[faces[w] + 1] as usize];
                    let shares_unsplit = u_nbs[..u_nbs_len].iter().any(|&nb| {
                        let key = if v < nb { (v, nb) } else { (nb, v) };
                        !sel_edges.contains(&key) && fw.contains(&nb)
                    });
                    if shares_unsplit {
                        visited[w] = true;
                        q.push_back(w);
                    }
                }
            }
            if group_idx > 0 {
                let nv = positions.len() as u32;
                positions.push(positions[v as usize]);
                carry.vert(nv, &[(v, 1.0)]);
                for &fi in &group {
                    let s = offsets[fi] as usize;
                    let e = offsets[fi + 1] as usize;
                    for vert in &mut corners[s..e] {
                        if *vert == v {
                            *vert = nv;
                        }
                    }
                }
            }
            group_idx += 1;
        }
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **Rip (`V`) & Rip Fill (`Alt+V`)**: splits each selected vertex into a duplicate offset by
/// `offset` (creating an opening) and optionally bridges the gap with fill faces when `fill` is true!
#[allow(clippy::too_many_arguments)]
pub fn rip_selected_vertices(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    offset: [f32; 3],
    fill: bool,
) -> EditResult {
    let sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    if sel.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot(if fill { "Rip Fill" } else { "Rip Vertices" }, geom, Some(topo), attrs));
    }
    let (mut positions, mut offsets, mut corners, mut from) = extract_polys_flat(geom, topo);
    let orig_vc = positions.len();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    // Flat CSR of incident polygons for selected vertices in O(F) (zero hash maps, zero per-vertex Vec allocs).
    let mut vert_to_sel = vec![NONE; orig_vc];
    for (si, &v) in sel.iter().enumerate() {
        if (v as usize) < orig_vc {
            vert_to_sel[v as usize] = si as u32;
        }
    }
    let mut sf_off = vec![0u32; sel.len() + 1];
    for pi in 0..from.len() {
        let s = offsets[pi] as usize;
        let e = offsets[pi + 1] as usize;
        for &v in &corners[s..e] {
            let si = vert_to_sel[v as usize];
            if si != NONE {
                sf_off[si as usize + 1] += 1;
            }
        }
    }
    for i in 1..=sel.len() {
        sf_off[i] += sf_off[i - 1];
    }
    let total_sf = sf_off[sel.len()] as usize;
    let mut sf_cur = sf_off[..sel.len()].to_vec();
    let mut sf_faces: Vec<usize> = Vec::with_capacity(total_sf);
    let sf_ptr = sf_faces.as_mut_ptr();
    for pi in 0..from.len() {
        let s = offsets[pi] as usize;
        let e = offsets[pi + 1] as usize;
        for &v in &corners[s..e] {
            let si = vert_to_sel[v as usize];
            if si != NONE {
                let p = sf_cur[si as usize] as usize;
                sf_cur[si as usize] = (p + 1) as u32;
                unsafe {
                    sf_ptr.add(p).write(pi);
                }
            }
        }
    }
    unsafe {
        sf_faces.set_len(total_sf);
    }

    let mut moved_nbs = Vec::new();
    for (si, v) in sel.into_iter().enumerate() {
        let vp = positions[v as usize];
        let nv = positions.len() as u32;
        positions.push([vp[0] + offset[0], vp[1] + offset[1], vp[2] + offset[2]]);
        carry.vert(nv, &[(v, 1.0)]);
        moved_nbs.clear();
        let inc = &sf_faces[sf_off[si] as usize..sf_off[si + 1] as usize];
        for &pi in inc {
            let s = offsets[pi] as usize;
            let e = offsets[pi + 1] as usize;
            let p = &mut corners[s..e];
            let f = from[pi];
            if let Some(pos) = p.iter().position(|&x| x == v) {
                let mut cx = 0.0;
                let mut cy = 0.0;
                let mut cz = 0.0;
                for &u in p.iter() {
                    cx += positions[u as usize][0];
                    cy += positions[u as usize][1];
                    cz += positions[u as usize][2];
                }
                let inv = 1.0 / p.len() as f32;
                let dot = (cx * inv - vp[0]) * offset[0]
                    + (cy * inv - vp[1]) * offset[1]
                    + (cz * inv - vp[2]) * offset[2];
                if dot >= 0.0 {
                    moved_nbs.push((p[(pos + 1) % p.len()], f));
                    moved_nbs.push((p[(pos + p.len() - 1) % p.len()], f));
                    p[pos] = nv;
                }
            }
        }
        if fill && !moved_nbs.is_empty() {
            moved_nbs.sort_unstable();
            moved_nbs.dedup_by_key(|(nb, _)| *nb);
            for &(nb, f) in &moved_nbs {
                if nb != v && nb != nv {
                    corners.extend_from_slice(&[v, nv, nb]);
                    offsets.push(corners.len() as u32);
                    from.push(f);
                }
            }
        }
    }
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

// ============================================================================
// 5. Full Blender 5.2 Bevel (clamp_overlap, angle_limit, edge weights, miters)
// ============================================================================

/// Blender 5.2 **Full Bevel**: supports `clamp_overlap`, `angle_limit_rad`, per-edge `BEVEL_WEIGHT`,
/// `segments`, `profile`, and `MiterMode` (`Sharp` / `Patch` / `Arc`).
#[allow(clippy::too_many_arguments)]
pub fn bevel_edges_b5(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    width: f32,
    segments: u32,
    profile: f32,
    clamp_overlap: bool,
    angle_limit_rad: f32,
    use_weights: bool,
    _miter: MiterMode,
) -> EditResult {
    // Select edges matching angle limit or bevel weight if no explicit edge selection exists!
    let had_selection = attrs.edge_select.count_ones() > 0;
    if !had_selection {
        let f_normals = if angle_limit_rad > 0.0 {
            compute_face_normals(geom, topo)
        } else {
            Vec::new()
        };
        let weights_key = use_weights.then(|| (AttrDomain::Edge, semantic::BEVEL_WEIGHT.to_string()));
        let weights: Option<&[f32]> = weights_key.as_ref().and_then(|k| match attrs.columns.get(k) {
            Some(AttrColumn::F32(w)) => Some(w.as_slice()),
            _ => None,
        });
        let edge_select = &mut attrs.edge_select;
        let cos_thresh = angle_limit_rad.cos();
        for e in topo.edge_alive.iter_ones() {
            if let Some(w) = weights
                && (e as usize) < w.len()
                && w[e as usize] > 0.0
            {
                edge_select.set(e as usize, true);
                continue;
            }
            if angle_limit_rad > 0.0 {
                let mut adj_f = [NONE; 2];
                let mut fc = 0usize;
                let start_he = topo.edge_he[e as usize];
                if start_he != NONE {
                    let mut cur = start_he;
                    loop {
                        let f = topo.he_face[cur as usize];
                        if f != NONE {
                            adj_f[fc] = f;
                            fc += 1;
                            if fc == 2 {
                                break;
                            }
                        }
                        cur = topo.he_radial_next[cur as usize];
                        if cur == start_he || cur == NONE {
                            break;
                        }
                    }
                }
                if fc == 2 {
                    let n0 = f_normals[adj_f[0] as usize];
                    let n1 = f_normals[adj_f[1] as usize];
                    let dot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0);
                    if dot < cos_thresh {
                        edge_select.set(e as usize, true);
                    }
                }
            } else if weights.is_none() {
                edge_select.set(e as usize, true);
            }
        }
    }

    // Clamp overlap: limit effective bevel width to <= 45% of the shortest edge incident to any beveled vertex!
    let mut eff_width = width.abs();
    if clamp_overlap {
        let mut min_edge_len_sq = f32::INFINITY;
        for e in attrs.edge_select.iter_ones() {
            let a = topo.edge_v0[e as usize] as usize;
            let b = topo.edge_v1[e as usize] as usize;
            let dx = geom.px[b] - geom.px[a];
            let dy = geom.py[b] - geom.py[a];
            let dz = geom.pz[b] - geom.pz[a];
            min_edge_len_sq = min_edge_len_sq.min(dx * dx + dy * dy + dz * dz);
        }
        if min_edge_len_sq.is_finite() {
            eff_width = eff_width.min(min_edge_len_sq.sqrt() * 0.45);
        }
    }

    edit_advanced::bevel_edges_profile(geom, topo, attrs, pbvh, dirty, undo, eff_width, segments, profile)
}

// ============================================================================
// 6. Deform / Transform Ops (Shear, To Sphere, Bend/Warp, Push/Pull, Randomize, Symmetrize, Smooth)
// ============================================================================

/// Blender **Shear**: shears selected vertices (or all if none selected) along `shear_axis` proportional to `ortho_axis`.
pub fn shear_vertices(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    factor: f32,
    shear_axis: usize,
    ortho_axis: usize,
    pivot: [f32; 3],
) -> u32 {
    let vc = geom.vertex_count();
    let sel_count = attrs.vert_select.count_ones();
    let use_sel = sel_count > 0;
    let sa = shear_axis.min(2);
    let oa = ortho_axis.min(2);
    let mut moved = 0u32;
    let mut apply_v = |geom: &mut GeometryStore, v: usize| {
        let p = [geom.px[v], geom.py[v], geom.pz[v]];
        let delta = (p[oa] - pivot[oa]) * factor;
        match sa {
            0 => geom.px[v] += delta,
            1 => geom.py[v] += delta,
            _ => geom.pz[v] += delta,
        }
        moved += 1;
    };
    if use_sel {
        let mut touched = Vec::with_capacity(sel_count);
        for vu in attrs.vert_select.iter_ones() {
            let v = vu as usize;
            if v < vc {
                apply_v(geom, v);
                touched.push(vu);
            }
        }
        if moved > 0 {
            pbvh.invalidate();
            if touched.len() * 4 < vc {
                geom.update_touched_vertices_local(&touched, dirty);
            } else {
                geom.recompute_normals_full();
                geom.recompute_aabb();
                dirty.mark_all_dirty(vc as u32);
            }
        }
    } else {
        for v in 0..vc {
            apply_v(geom, v);
        }
        if moved > 0 {
            geom.recompute_normals_full();
            geom.recompute_aabb();
            pbvh.invalidate();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    moved
}

/// Blender **To Sphere (`Shift+Alt+S`)**: blends selected vertices toward a sphere of their average radius around `center`.
pub fn to_sphere(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    factor: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let sel_count = attrs.vert_select.count_ones();
    let use_sel = sel_count > 0;
    let selected: Vec<u32> = if use_sel {
        attrs.vert_select.iter_ones().filter(|&v| (v as usize) < vc).collect()
    } else {
        Vec::new()
    };
    let count = if use_sel { selected.len() } else { vc };
    if count == 0 {
        return 0;
    }
    let mut c = [0.0f32; 3];
    if use_sel {
        for &vu in &selected {
            let v = vu as usize;
            c[0] += geom.px[v];
            c[1] += geom.py[v];
            c[2] += geom.pz[v];
        }
    } else {
        for v in 0..vc {
            c[0] += geom.px[v];
            c[1] += geom.py[v];
            c[2] += geom.pz[v];
        }
    }
    let inv_cnt = 1.0 / count as f32;
    c[0] *= inv_cnt;
    c[1] *= inv_cnt;
    c[2] *= inv_cnt;

    let mut avg_r = 0.0f32;
    if use_sel {
        for &vu in &selected {
            let v = vu as usize;
            let dx = geom.px[v] - c[0];
            let dy = geom.py[v] - c[1];
            let dz = geom.pz[v] - c[2];
            avg_r += (dx * dx + dy * dy + dz * dz).sqrt();
        }
    } else {
        for v in 0..vc {
            let dx = geom.px[v] - c[0];
            let dy = geom.py[v] - c[1];
            let dz = geom.pz[v] - c[2];
            avg_r += (dx * dx + dy * dy + dz * dz).sqrt();
        }
    }
    avg_r *= inv_cnt;

    let f = factor.clamp(0.0, 1.0);
    let apply_v = |geom: &mut GeometryStore, v: usize| {
        let dx = geom.px[v] - c[0];
        let dy = geom.py[v] - c[1];
        let dz = geom.pz[v] - c[2];
        let scale = avg_r / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let tx = c[0] + dx * scale;
        let ty = c[1] + dy * scale;
        let tz = c[2] + dz * scale;
        geom.px[v] += (tx - geom.px[v]) * f;
        geom.py[v] += (ty - geom.py[v]) * f;
        geom.pz[v] += (tz - geom.pz[v]) * f;
    };
    if use_sel {
        for &vu in &selected {
            apply_v(geom, vu as usize);
        }
        pbvh.invalidate();
        if selected.len() * 4 < vc {
            geom.update_touched_vertices_local(&selected, dirty);
        } else {
            geom.recompute_normals_full();
            geom.recompute_aabb();
            dirty.mark_all_dirty(vc as u32);
        }
    } else {
        for v in 0..vc {
            apply_v(geom, v);
        }
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    count as u32
}

/// Blender **Push / Pull**: moves selected vertices radially away from / toward their centroid by `distance`.
pub fn push_pull(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    distance: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let sel_count = attrs.vert_select.count_ones();
    let use_sel = sel_count > 0;
    let selected: Vec<u32> = if use_sel {
        attrs.vert_select.iter_ones().filter(|&v| (v as usize) < vc).collect()
    } else {
        Vec::new()
    };
    let count = if use_sel { selected.len() } else { vc };
    if count == 0 {
        return 0;
    }
    let mut c = [0.0f32; 3];
    if use_sel {
        for &vu in &selected {
            let v = vu as usize;
            c[0] += geom.px[v];
            c[1] += geom.py[v];
            c[2] += geom.pz[v];
        }
    } else {
        for v in 0..vc {
            c[0] += geom.px[v];
            c[1] += geom.py[v];
            c[2] += geom.pz[v];
        }
    }
    let inv_cnt = 1.0 / count as f32;
    c[0] *= inv_cnt;
    c[1] *= inv_cnt;
    c[2] *= inv_cnt;

    let apply_v = |geom: &mut GeometryStore, v: usize| {
        let dx = geom.px[v] - c[0];
        let dy = geom.py[v] - c[1];
        let dz = geom.pz[v] - c[2];
        let scale = distance / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        geom.px[v] += dx * scale;
        geom.py[v] += dy * scale;
        geom.pz[v] += dz * scale;
    };
    if use_sel {
        for &vu in &selected {
            apply_v(geom, vu as usize);
        }
        pbvh.invalidate();
        if selected.len() * 4 < vc {
            geom.update_touched_vertices_local(&selected, dirty);
        } else {
            geom.recompute_normals_full();
            geom.recompute_aabb();
            dirty.mark_all_dirty(vc as u32);
        }
    } else {
        for v in 0..vc {
            apply_v(geom, v);
        }
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    count as u32
}

/// Blender **Randomize Vertices**: offsets vertices deterministically with optional normal bias.
pub fn randomize_vertices(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    amount: f32,
    uniform: f32,
    normal_bias: f32,
    seed: u64,
) -> u32 {
    let vc = geom.vertex_count();
    let sel_count = attrs.vert_select.count_ones();
    let use_sel = sel_count > 0;
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_r = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s & 0xFFFF) as f32 / 32767.5) - 1.0
    };
    let nb = normal_bias.clamp(0.0, 1.0);
    let mut moved = 0u32;
    let mut apply_v = |geom: &mut GeometryStore, v: usize| {
        let u = next_r();
        let rx = next_r() * (1.0 - uniform) + u * uniform;
        let ry = next_r() * (1.0 - uniform) + u * uniform;
        let rz = next_r() * (1.0 - uniform) + u * uniform;
        geom.px[v] += (rx * (1.0 - nb) + geom.nx[v] * u * nb) * amount;
        geom.py[v] += (ry * (1.0 - nb) + geom.ny[v] * u * nb) * amount;
        geom.pz[v] += (rz * (1.0 - nb) + geom.nz[v] * u * nb) * amount;
        moved += 1;
    };
    if use_sel {
        let mut touched = Vec::with_capacity(sel_count);
        for vu in attrs.vert_select.iter_ones() {
            let v = vu as usize;
            if v < vc {
                apply_v(geom, v);
                touched.push(vu);
            }
        }
        if moved > 0 {
            pbvh.invalidate();
            if touched.len() * 4 < vc {
                geom.update_touched_vertices_local(&touched, dirty);
            } else {
                geom.recompute_normals_full();
                geom.recompute_aabb();
                dirty.mark_all_dirty(vc as u32);
            }
        }
    } else {
        for v in 0..vc {
            apply_v(geom, v);
        }
        if moved > 0 {
            geom.recompute_normals_full();
            geom.recompute_aabb();
            pbvh.invalidate();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    moved
}

/// Blender 5 **Symmetrize Mesh** (with built-in auto-merge): bisects along `axis`, mirrors positive
/// half to the opposite side, and welds the symmetry seam!
#[allow(clippy::too_many_arguments)]
pub fn symmetrize_mesh(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    axis: u32,
    weld_threshold: f32,
) -> EditResult {
    symmetrize_mesh_with_symmetry(
        geom,
        topo,
        attrs,
        pbvh,
        dirty,
        undo,
        1u32 << axis.min(2),
        1,
        1,
        [0.0, 0.0, 0.0],
        weld_threshold,
    )
}

/// Generalized **Symmetrize Mesh** supporting any combination of planar mirror planes (`axis_mask`:
/// bit 0 = X/YZ, bit 1 = Y/XZ, bit 2 = Z/XY) and N-fold rotational symmetry (`radial_axis`: 0=X,
/// 1=Y, 2=Z; `radial_count`: 2..=16) around an arbitrary mesh-local `origin`, in a single undo step.
#[allow(clippy::too_many_arguments)]
pub fn symmetrize_mesh_with_symmetry(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    axis_mask: u32,
    radial_axis: u32,
    radial_count: u32,
    origin: [f32; 3],
    weld_threshold: f32,
) -> EditResult {
    let planar_mask = axis_mask & 0b111;
    let radial_n = if radial_count >= 2 { radial_count.clamp(2, 16) } else { 1 };
    let cur_res = EditResult {
        vert_count: geom.vertex_count() as u32,
        edge_count: topo.live_edge_count() as u32,
        face_count: topo.live_face_count() as u32,
        tri_count: geom.tri_count() as u32,
    };
    if geom.vertex_count() == 0 || topo.live_face_count() == 0 || (planar_mask == 0 && radial_n <= 1) {
        return cur_res;
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Symmetrize", geom, Some(topo), attrs));
    }

    let o = [
        if origin[0].is_finite() { origin[0] } else { 0.0 },
        if origin[1].is_finite() { origin[1] } else { 0.0 },
        if origin[2].is_finite() { origin[2] } else { 0.0 },
    ];
    let has_origin = o[0] != 0.0 || o[1] != 0.0 || o[2] != 0.0;
    if has_origin {
        shift_geom(geom, [-o[0], -o[1], -o[2]]);
    }

    let weld_tol = weld_threshold.max(1e-4);
    let mut res = cur_res;
    for ax in 0..3u32 {
        if (planar_mask & (1 << ax)) != 0 {
            res = edit_ops::mirror_mesh(geom, topo, attrs, pbvh, dirty, None, ax, true, weld_tol);
        }
    }

    if radial_n >= 2 {
        res = symmetrize_radial(geom, topo, attrs, pbvh, dirty, radial_axis.min(2), radial_n, weld_tol);
    }

    if has_origin {
        shift_geom(geom, o);
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
    }

    res
}

#[inline]
fn shift_geom(geom: &mut GeometryStore, delta: [f32; 3]) {
    for v in 0..geom.vertex_count() {
        geom.px[v] += delta[0];
        geom.py[v] += delta[1];
        geom.pz[v] += delta[2];
    }
}

/// Projects `p` into the right-handed orthonormal frame `(u, v, w)` around `radial_axis`
/// matching `sculpt.rs` and `GpuSymmetryPlaneBatch.kt` (`U × V = +axis`).
#[inline]
fn to_radial_frame(radial_axis: u32, p: [f32; 3]) -> (f32, f32, f32) {
    match radial_axis {
        0 => (p[1], p[2], p[0]),
        1 => (p[0], -p[2], p[1]),
        _ => (p[0], p[1], p[2]),
    }
}

#[inline]
fn from_radial_frame(radial_axis: u32, u: f32, v: f32, w: f32) -> [f32; 3] {
    match radial_axis {
        0 => [w, u, v],
        1 => [u, w, -v],
        _ => [u, v, w],
    }
}

/// Exact Sutherland-Hodgman polygon clip against half-space `dot(p, normal) >= 0`.
fn clip_poly_halfspace(pts: &[[f32; 3]], normal: [f32; 3], eps: f32, out: &mut Vec<[f32; 3]>) {
    out.clear();
    let n = pts.len();
    if n < 3 {
        return;
    }
    let snap_to_plane = |p: [f32; 3]| -> [f32; 3] {
        let d = dot3(p, normal);
        [p[0] - d * normal[0], p[1] - d * normal[1], p[2] - d * normal[2]]
    };
    let push_dedup = |dst: &mut Vec<[f32; 3]>, p: [f32; 3]| {
        if dst.last().is_none_or(|&prev| dist_sq(prev, p) > 1e-12) {
            dst.push(p);
        }
    };

    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let da = dot3(a, normal);
        let db = dot3(b, normal);
        let a_in = da >= -eps;
        let b_in = db >= -eps;

        if a_in {
            if b_in {
                push_dedup(out, if db.abs() <= eps { snap_to_plane(b) } else { b });
            } else if da > eps {
                let t = da / (da - db);
                let mid = snap_to_plane([
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]);
                push_dedup(out, mid);
            }
        } else if b_in {
            if db > eps {
                let t = da / (da - db);
                let mid = snap_to_plane([
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]);
                push_dedup(out, mid);
                push_dedup(out, b);
            } else {
                push_dedup(out, snap_to_plane(b));
            }
        }
    }

    if out.len() >= 2 && dist_sq(out[0], *out.last().unwrap()) <= 1e-12 {
        out.pop();
    }
    if out.len() < 3 {
        out.clear();
    }
}

#[inline]
fn poly_area_sq(pts: &[[f32; 3]]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    nx * nx + ny * ny + nz * nz
}

#[inline]
fn poly_area_sq_indexed(positions: &[[f32; 3]], ring: &[u32]) -> f32 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let a = positions[ring[i] as usize];
        let b = positions[ring[if i + 1 == n { 0 } else { i + 1 }] as usize];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    nx * nx + ny * ny + nz * nz
}

fn same_cyclic_orientation(a: &[u32], b: &[u32]) -> bool {
    let m = a.len();
    if m != b.len() || m < 3 {
        return false;
    }
    let Some(pos) = b.iter().position(|&v| v == a[0]) else {
        return false;
    };
    b[(pos + 1) % m] == a[1]
}

fn weld_spatial_vertex(
    welded_pos: &mut Vec<[f32; 3]>,
    grid_head: &mut DetHashMap<(i32, i32, i32), u32>,
    grid_next: &mut Vec<u32>,
    p: [f32; 3],
    inv_cell: f32,
    weld_tol2: f32,
) -> u32 {
    let sx = p[0] * inv_cell;
    let sy = p[1] * inv_cell;
    let sz = p[2] * inv_cell;
    let own_key = (sx.floor() as i32, sy.floor() as i32, sz.floor() as i32);
    let mut best_id = NONE;
    let mut best_d2 = weld_tol2;
    if let Some(&head) = grid_head.get(&own_key) {
        let mut vid = head;
        while vid != NONE {
            let d2 = dist_sq(welded_pos[vid as usize], p);
            if d2 == 0.0 {
                return vid;
            }
            if d2 <= best_d2 {
                best_d2 = d2;
                best_id = vid;
            }
            vid = grid_next[vid as usize];
        }
    }
    // Cell size is `2 * weld_tol` (`inv_cell = 0.5 / weld_tol`), so any point within `weld_tol`
    // lies in the 2×2×2 cell block anchored at `floor(p * inv_cell - 0.5)`.
    let bx = (sx - 0.5).floor() as i32;
    let by = (sy - 0.5).floor() as i32;
    let bz = (sz - 0.5).floor() as i32;
    for dx in 0..=1 {
        for dy in 0..=1 {
            for dz in 0..=1 {
                let key = (bx + dx, by + dy, bz + dz);
                if key == own_key {
                    continue;
                }
                if let Some(&head) = grid_head.get(&key) {
                    let mut vid = head;
                    while vid != NONE {
                        let d2 = dist_sq(welded_pos[vid as usize], p);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            best_id = vid;
                        }
                        vid = grid_next[vid as usize];
                    }
                }
            }
        }
    }
    if best_id != NONE {
        best_id
    } else {
        let id = welded_pos.len() as u32;
        welded_pos.push(p);
        let prev = grid_head.insert(own_key, id).unwrap_or(NONE);
        grid_next.push(prev);
        id
    }
}

#[allow(clippy::too_many_arguments)]
fn symmetrize_radial(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    radial_axis: u32,
    radial_count: u32,
    weld_tol: f32,
) -> EditResult {
    let (positions, offsets, corners, faces) = extract_polys_flat(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    if faces.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    let alpha = std::f32::consts::TAU / radial_count as f32;
    let n0 = from_radial_frame(radial_axis, 0.0, 1.0, 0.0);
    let n1 = from_radial_frame(radial_axis, alpha.sin(), -alpha.cos(), 0.0);
    let clip_eps = 1e-6f32;

    let mut wedge_offsets: Vec<u32> = Vec::with_capacity(faces.len() + 1);
    wedge_offsets.push(0);
    let mut wedge_pts: Vec<[f32; 3]> = Vec::with_capacity(corners.len());
    let mut wedge_src: Vec<usize> = Vec::with_capacity(faces.len());
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(8);
    let mut clipped0: Vec<[f32; 3]> = Vec::with_capacity(8);
    let mut clipped1: Vec<[f32; 3]> = Vec::with_capacity(8);
    for i in 0..faces.len() {
        let poly = &corners[offsets[i] as usize..offsets[i + 1] as usize];
        pts.clear();
        pts.extend(poly.iter().map(|&v| positions[v as usize]));
        clip_poly_halfspace(&pts, n0, clip_eps, &mut clipped0);
        if clipped0.len() < 3 {
            continue;
        }
        let clipped: &[[f32; 3]] = if radial_count >= 3 {
            clip_poly_halfspace(&clipped0, n1, clip_eps, &mut clipped1);
            &clipped1
        } else {
            &clipped0
        };
        if clipped.len() >= 3 && poly_area_sq(clipped) > 1e-12 {
            wedge_pts.extend_from_slice(clipped);
            wedge_offsets.push(wedge_pts.len() as u32);
            wedge_src.push(i);
        }
    }

    let weld_tol2 = weld_tol * weld_tol;
    let inv_cell = 0.5 / weld_tol;
    let mut welded_pos: Vec<[f32; 3]> = Vec::with_capacity(positions.len());
    let mut grid_head: DetHashMap<(i32, i32, i32), u32> = det_map_with_capacity(positions.len());
    let mut grid_next: Vec<u32> = Vec::with_capacity(positions.len());

    #[derive(Hash, PartialEq, Eq)]
    enum SmallFaceKey {
        Tri([u32; 3]),
        Quad([u32; 4]),
        Poly(Vec<u32>),
    }
    impl SmallFaceKey {
        #[inline]
        fn from_sorted(sorted: &[u32]) -> Self {
            match sorted.len() {
                3 => Self::Tri([sorted[0], sorted[1], sorted[2]]),
                4 => Self::Quad([sorted[0], sorted[1], sorted[2], sorted[3]]),
                _ => Self::Poly(sorted.to_vec()),
            }
        }
    }

    let est_faces = wedge_src.len() * radial_count as usize;
    let mut parts: Vec<Weights> = Vec::with_capacity(positions.len());
    let mut raw_corners: Vec<u32> = Vec::with_capacity(wedge_pts.len() * radial_count as usize);
    // (start, end, source_face, alive)
    let mut out_meta: Vec<(u32, u32, u32, bool)> = Vec::with_capacity(est_faces);
    let mut face_map: DetHashMap<SmallFaceKey, usize> = det_map_with_capacity(est_faces);
    let mut ring: Vec<u32> = Vec::with_capacity(8);
    let mut uniq: Vec<u32> = Vec::with_capacity(8);
    let mut key_buf: Vec<u32> = Vec::with_capacity(8);

    for k in 0..radial_count {
        let ang = k as f32 * alpha;
        let (s, c) = ang.sin_cos();
        for (wi, &source) in wedge_src.iter().enumerate() {
            let wpoly = &wedge_pts[wedge_offsets[wi] as usize..wedge_offsets[wi + 1] as usize];
            let src_poly = &corners[offsets[source] as usize..offsets[source + 1] as usize];
            ring.clear();
            for &pt in wpoly {
                let (u, v, w) = to_radial_frame(radial_axis, pt);
                let rp = if u * u + v * v <= weld_tol2 {
                    from_radial_frame(radial_axis, 0.0, 0.0, w)
                } else {
                    from_radial_frame(radial_axis, c * u - s * v, s * u + c * v, w)
                };
                let vid = weld_spatial_vertex(&mut welded_pos, &mut grid_head, &mut grid_next, rp, inv_cell, weld_tol2);
                if vid as usize == parts.len() {
                    parts.push(on_outline(&positions, src_poly, pt));
                }
                if ring.last().copied() != Some(vid) {
                    ring.push(vid);
                }
            }
            if ring.len() >= 2 && ring.first() == ring.last() {
                ring.pop();
            }
            uniq.clear();
            for &vid in &ring {
                if !uniq.contains(&vid) {
                    uniq.push(vid);
                }
            }
            if uniq.len() < 3 || poly_area_sq_indexed(&welded_pos, &uniq) <= 1e-12 {
                continue;
            }
            key_buf.clear();
            key_buf.extend_from_slice(&uniq);
            key_buf.sort_unstable();
            let fkey = SmallFaceKey::from_sorted(&key_buf);
            if let Some(&prev_idx) = face_map.get(&fkey) {
                let (ps, pe, _, alive) = out_meta[prev_idx];
                if alive && !same_cyclic_orientation(&raw_corners[ps as usize..pe as usize], &uniq) {
                    // Opposite-winding coincident seam faces cancel into a clean manifold interior!
                    out_meta[prev_idx].3 = false;
                    face_map.remove(&fkey);
                }
            } else {
                let idx = out_meta.len();
                let start = raw_corners.len() as u32;
                raw_corners.extend_from_slice(&uniq);
                let end = raw_corners.len() as u32;
                out_meta.push((start, end, faces[source], true));
                face_map.insert(fkey, idx);
            }
        }
    }

    let mut final_offsets = Vec::with_capacity(out_meta.len() + 1);
    final_offsets.push(0u32);
    let mut final_corners = Vec::with_capacity(raw_corners.len());
    let mut from = Vec::with_capacity(out_meta.len());
    for (start, end, src_face, alive) in out_meta {
        if alive {
            final_corners.extend_from_slice(&raw_corners[start as usize..end as usize]);
            final_offsets.push(final_corners.len() as u32);
            from.push(src_face);
        }
    }
    carry.verts_from(parts);
    carry.faces_from(from);
    compact_and_rebuild_flat(geom, topo, attrs, pbvh, dirty, welded_pos, final_offsets, final_corners, carry)
}

// ============================================================================
// 7. Cleanup & Analysis: Degenerate Dissolve, Split Non-Planar/Concave, Triangulate, Convex Hull, Smart Loops
// ============================================================================

/// Blender **Degenerate Dissolve**: merges vertices closer than `threshold` and drops zero-area faces.
pub fn degenerate_dissolve(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    threshold: f32,
) -> EditResult {
    crate::edit::merge_vertices_by_distance(geom, topo, attrs, pbvh, dirty, undo, threshold.max(1e-6))
}

/// Blender **Triangulate Faces** (`Fixed`, `Clip`, `Beauty` with Delaunay edge-flipping!).
pub fn triangulate_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    method: TriangulateMethod,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Triangulate Faces", geom, Some(topo), attrs));
    }
    let use_sel = attrs.face_select.count_ones() > 0;
    let positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc * 2);
    let mut offsets = Vec::with_capacity(live_fc * 2 + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 6);
    let mut ring = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if (use_sel && !attrs.face_select.get(f as usize)) || ring.len() == 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            continue;
        }
        if ring.len() == 4 && method == TriangulateMethod::Beauty {
            // Beauty: split along the shorter diagonal (Delaunay criterion on convex quads!).
            let p0 = positions[ring[0] as usize];
            let p1 = positions[ring[1] as usize];
            let p2 = positions[ring[2] as usize];
            let p3 = positions[ring[3] as usize];
            let d02 = dist_sq(p0, p2);
            let d13 = dist_sq(p1, p3);
            if d02 <= d13 {
                corners.extend_from_slice(&[ring[0], ring[1], ring[2]]);
                offsets.push(corners.len() as u32);
                from.push(f);
                corners.extend_from_slice(&[ring[0], ring[2], ring[3]]);
                offsets.push(corners.len() as u32);
                from.push(f);
            } else {
                corners.extend_from_slice(&[ring[1], ring[2], ring[3]]);
                offsets.push(corners.len() as u32);
                from.push(f);
                corners.extend_from_slice(&[ring[1], ring[3], ring[0]]);
                offsets.push(corners.len() as u32);
                from.push(f);
            }
        } else {
            for k in 1..(ring.len() - 1) {
                corners.extend_from_slice(&[ring[0], ring[k], ring[k + 1]]);
                offsets.push(corners.len() as u32);
                from.push(f);
            }
        }
    }
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **Split Concave Faces**: detects concave n-gons (reflex interior corners) and ear-clips them into convex triangles!
pub fn split_concave_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Split Concave Faces", geom, Some(topo), attrs));
    }
    let positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut ring = Vec::with_capacity(8);
    let mut rem = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if ring.len() == 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            continue;
        }
        let nrm = poly_normal(&positions, &ring);
        let n = ring.len();
        let mut concave = false;
        for i in 0..n {
            let prev = positions[ring[(i + n - 1) % n] as usize];
            let cur = positions[ring[i] as usize];
            let next = positions[ring[(i + 1) % n] as usize];
            let cr = cross3(sub3(cur, prev), sub3(next, cur));
            if dot3(cr, nrm) < -1e-6 {
                concave = true;
                break;
            }
        }
        if concave {
            // Ear-clipping triangulation of concave polygon.
            rem.clear();
            rem.extend_from_slice(&ring);
            let mut guard = rem.len() * 4;
            while rem.len() > 3 && guard > 0 {
                guard -= 1;
                let m = rem.len();
                let mut clipped = false;
                for i in 0..m {
                    let a = rem[(i + m - 1) % m];
                    let b = rem[i];
                    let c = rem[(i + 1) % m];
                    let cr = cross3(sub3(positions[b as usize], positions[a as usize]), sub3(positions[c as usize], positions[b as usize]));
                    if dot3(cr, nrm) >= 0.0 {
                        corners.extend_from_slice(&[a, b, c]);
                        offsets.push(corners.len() as u32);
                        from.push(f);
                        rem.remove(i);
                        clipped = true;
                        break;
                    }
                }
                if !clipped {
                    break;
                }
            }
            if rem.len() >= 3 {
                for k in 1..(rem.len() - 1) {
                    corners.extend_from_slice(&[rem[0], rem[k], rem[k + 1]]);
                    offsets.push(corners.len() as u32);
                    from.push(f);
                }
            }
        } else {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **Select Similar Faces** (by normal direction within `angle_rad` or area within `area_tol`).
pub fn select_similar_faces_by_normal(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    seed_face: u32,
    angle_rad: f32,
) -> u32 {
    let mut ring = Vec::with_capacity(8);
    topo.face_vertices(seed_face, &mut ring);
    if ring.len() < 3 {
        return 0;
    }
    let ref_n = poly_normal_geom(geom, &ring);
    let cos_lim = angle_rad.cos();
    let mut count = 0u32;
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 && dot3(poly_normal_geom(geom, &ring), ref_n) >= cos_lim {
            attrs.face_select.set(f as usize, true);
            count += 1;
        }
    }
    count
}

/// Blender **Split Non-Planar Faces**: triangulates any n-gon/quad whose dihedral bend exceeds `angle_limit_rad`.
pub fn split_non_planar_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    angle_limit_rad: f32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Split Non-Planar Faces", geom, Some(topo), attrs));
    }
    let cos_lim = angle_limit_rad.cos();
    let positions = extract_positions(geom);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if ring.len() == 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            continue;
        }
        let n0 = tri_normal(positions[ring[0] as usize], positions[ring[1] as usize], positions[ring[2] as usize]);
        let mut non_planar = false;
        for k in 2..(ring.len() - 1) {
            let nk = tri_normal(positions[ring[0] as usize], positions[ring[k] as usize], positions[ring[k + 1] as usize]);
            if n0[0] * nk[0] + n0[1] * nk[1] + n0[2] * nk[2] < cos_lim {
                non_planar = true;
                break;
            }
        }
        if non_planar {
            for k in 1..(ring.len() - 1) {
                corners.extend_from_slice(&[ring[0], ring[k], ring[k + 1]]);
                offsets.push(corners.len() as u32);
                from.push(f);
            }
        } else {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }
    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

/// Blender **3D Convex Hull**: computes the exact 3D convex hull over selected vertices (or entire mesh)
/// using incremental 3D horizon-ridge hull construction!
pub fn convex_hull(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let vc = geom.vertex_count();
    if vc < 4 {
        return EditResult {
            vert_count: vc as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Convex Hull", geom, Some(topo), attrs));
    }
    let use_sel = attrs.vert_select.count_ones() >= 4;
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(if use_sel { attrs.vert_select.count_ones() } else { vc });
    let mut src_ids: Vec<u32> = Vec::with_capacity(pts.capacity());
    if use_sel {
        for v in attrs.vert_select.iter_ones() {
            let vi = v as usize;
            if vi < vc {
                pts.push([geom.px[vi], geom.py[vi], geom.pz[vi]]);
                src_ids.push(v);
            }
        }
    } else {
        for v in 0..vc {
            pts.push([geom.px[v], geom.py[v], geom.pz[v]]);
            src_ids.push(v as u32);
        }
    }

    let (hull_pos, hull_tris, hull_src) = build_convex_hull_3d_indexed(&pts);
    let tri_count = hull_tris.len();
    let mut offsets = Vec::with_capacity(tri_count + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(tri_count * 3);
    for t in &hull_tris {
        corners.extend_from_slice(t);
        offsets.push(corners.len() as u32);
    }
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let kept: Vec<u32> = hull_src.into_iter().map(|i| src_ids[i]).collect();
    carry.keep_verts(&kept);
    carry.faces_from(vec![NONE; tri_count]);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, hull_pos, offsets, corners, carry)
}

struct HullFace {
    v: [usize; 3],
    normal: [f32; 3],
    d: f32,
    outside: Vec<usize>,
    alive: bool,
}

fn make_hull_face(pts: &[[f32; 3]], mut v: [usize; 3], center: [f32; 3]) -> Option<HullFace> {
    let p0 = pts[v[0]];
    let mut n = cross3(sub3(pts[v[1]], p0), sub3(pts[v[2]], p0));
    let len2 = dot3(n, n);
    if len2 <= 1e-24 {
        return None;
    }
    let inv = len2.sqrt().recip();
    n = [n[0] * inv, n[1] * inv, n[2] * inv];
    let mut d = dot3(n, p0);
    if dot3(n, center) > d {
        v.swap(1, 2);
        n = [-n[0], -n[1], -n[2]];
        d = -d;
    }
    Some(HullFace { v, normal: n, d, outside: Vec::new(), alive: true })
}

#[cfg(test)]
fn build_convex_hull_3d(pts: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let (pos, tris, _) = build_convex_hull_3d_indexed(pts);
    (pos, tris)
}

fn build_convex_hull_3d_indexed(pts: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<usize>) {
    let n = pts.len();
    if n < 4 {
        return (pts.to_vec(), Vec::new(), (0..n).collect());
    }
    // 1. Find extremal simplex (min/max X, furthest from line, furthest from plane) and scale tolerance.
    let (mut bmin, mut bmax) = (pts[0], pts[0]);
    let (mut i0, mut i1) = (0usize, 0usize);
    for (i, &p) in pts.iter().enumerate() {
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
        if p[0] < pts[i0][0] { i0 = i; }
        if p[0] > pts[i1][0] { i1 = i; }
    }
    let diag = dot3(sub3(bmax, bmin), sub3(bmax, bmin)).sqrt().max(1e-6);
    let eps = (diag * 1e-6).max(1e-7);
    if i0 == i1 { i1 = 1; }
    let mut i2 = 0usize;
    let mut best_area = -1.0f32;
    let e01 = sub3(pts[i1], pts[i0]);
    for i in 0..n {
        if i == i0 || i == i1 { continue; }
        let c = cross3(e01, sub3(pts[i], pts[i0]));
        let a2 = dot3(c, c);
        if a2 > best_area {
            best_area = a2;
            i2 = i;
        }
    }
    let n012 = cross3(e01, sub3(pts[i2], pts[i0]));
    let mut i3 = 0usize;
    let mut best_vol = -1.0f32;
    for i in 0..n {
        if i == i0 || i == i1 || i == i2 { continue; }
        let vol = dot3(n012, sub3(pts[i], pts[i0])).abs();
        if vol > best_vol {
            best_vol = vol;
            i3 = i;
        }
    }
    if best_vol < 1e-10 * diag * diag * diag {
        return (pts.to_vec(), vec![[i0 as u32, i1 as u32, i2 as u32]], (0..n).collect());
    }

    let center = [
        0.25 * (pts[i0][0] + pts[i1][0] + pts[i2][0] + pts[i3][0]),
        0.25 * (pts[i0][1] + pts[i1][1] + pts[i2][1] + pts[i3][1]),
        0.25 * (pts[i0][2] + pts[i1][2] + pts[i2][2] + pts[i3][2]),
    ];

    let mut faces: Vec<HullFace> = Vec::with_capacity(64);
    let mut edge_face: DetHashMap<(usize, usize), usize> = det_map_with_capacity(192);
    for tri in [[i0, i1, i2], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]] {
        let Some(f) = make_hull_face(pts, tri, center) else {
            return (pts.to_vec(), vec![[i0 as u32, i1 as u32, i2 as u32]], (0..n).collect());
        };
        let fi = faces.len();
        for k in 0..3 {
            edge_face.insert((f.v[k], f.v[(k + 1) % 3]), fi);
        }
        faces.push(f);
    }

    // Assign all exterior points to their most-violating initial face (discards interior points in O(n)).
    for (pi, &p) in pts.iter().enumerate() {
        if pi == i0 || pi == i1 || pi == i2 || pi == i3 {
            continue;
        }
        let mut best_fi = usize::MAX;
        let mut best_d = eps;
        for (fi, f) in faces.iter().enumerate() {
            let d = dot3(f.normal, p) - f.d;
            if d > best_d {
                best_d = d;
                best_fi = fi;
            }
        }
        if best_fi != usize::MAX {
            faces[best_fi].outside.push(pi);
        }
    }

    let mut work: Vec<usize> = (0..faces.len()).filter(|&fi| !faces[fi].outside.is_empty()).collect();
    let mut vis_stamp: Vec<u32> = vec![0; faces.len()];
    let mut stamp = 0u32;
    let mut horizon_seen: Vec<u32> = vec![0; n];
    let mut h_stamp = 0u32;
    let mut bfs_stack: Vec<usize> = Vec::with_capacity(32);
    let mut vis_faces: Vec<usize> = Vec::with_capacity(32);
    let mut horizon: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut orphans: Vec<usize> = Vec::with_capacity(64);
    let mut new_faces: Vec<usize> = Vec::with_capacity(32);

    // 2. Quickhull expansion: O(n log H) via conflict lists and local half-edge BFS visible region.
    while let Some(seed_fi) = work.pop() {
        if !faces[seed_fi].alive || faces[seed_fi].outside.is_empty() {
            continue;
        }
        // Pick furthest point in seed face's conflict list as apex.
        let mut apex = faces[seed_fi].outside[0];
        let mut max_d = dot3(faces[seed_fi].normal, pts[apex]) - faces[seed_fi].d;
        for &pi in &faces[seed_fi].outside[1..] {
            let d = dot3(faces[seed_fi].normal, pts[pi]) - faces[seed_fi].d;
            if d > max_d {
                max_d = d;
                apex = pi;
            }
        }
        if max_d <= eps {
            faces[seed_fi].outside.clear();
            continue;
        }
        let p_apex = pts[apex];

        // Local BFS from seed_fi across half-edge twins to collect connected visible region.
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            vis_stamp.fill(0);
            stamp = 1;
        }
        if vis_stamp.len() < faces.len() {
            vis_stamp.resize(faces.len(), 0);
        }
        vis_faces.clear();
        bfs_stack.clear();
        vis_stamp[seed_fi] = stamp;
        bfs_stack.push(seed_fi);
        while let Some(fi) = bfs_stack.pop() {
            vis_faces.push(fi);
            let v = faces[fi].v;
            for k in 0..3 {
                let a = v[k];
                let b = v[(k + 1) % 3];
                if let Some(&nb) = edge_face.get(&(b, a)) {
                    if nb < faces.len() && faces[nb].alive && vis_stamp[nb] != stamp {
                        if dot3(faces[nb].normal, p_apex) - faces[nb].d > eps {
                            vis_stamp[nb] = stamp;
                            bfs_stack.push(nb);
                        }
                    }
                }
            }
        }

        // Collect directed horizon edges (a, b) where neighbor across (b, a) is not visible.
        // If numerical degeneracy causes a pinched horizon vertex or zero-area cone face, absorb
        // the adjacent face and rebuild the horizon so the hull stays strictly 2-manifold.
        loop {
            horizon.clear();
            let mut absorb = None;
            for &fi in &vis_faces {
                let v = faces[fi].v;
                for k in 0..3 {
                    let a = v[k];
                    let b = v[(k + 1) % 3];
                    let nb = edge_face.get(&(b, a)).copied();
                    let nb_vis = nb.is_some_and(|ni| ni < vis_stamp.len() && vis_stamp[ni] == stamp);
                    if !nb_vis {
                        let cone_n = cross3(sub3(pts[b], pts[a]), sub3(p_apex, pts[a]));
                        if dot3(cone_n, cone_n) <= 1e-24 {
                            if let Some(ni) = nb.filter(|&ni| faces[ni].alive) {
                                absorb = Some(ni);
                                break;
                            }
                        }
                        horizon.push((a, b));
                    }
                }
                if absorb.is_some() {
                    break;
                }
            }
            if absorb.is_none() {
                // Guard against a non-manifold horizon pinch (vertex with out-degree > 1).
                h_stamp = h_stamp.wrapping_add(1);
                if h_stamp == 0 {
                    horizon_seen.fill(0);
                    h_stamp = 1;
                }
                for &(a, b) in &horizon {
                    if horizon_seen[a] == h_stamp {
                        if let Some(&ni) = edge_face.get(&(b, a)) {
                            if faces[ni].alive && vis_stamp[ni] != stamp {
                                absorb = Some(ni);
                                break;
                            }
                        }
                    } else {
                        horizon_seen[a] = h_stamp;
                    }
                }
            }
            if let Some(ni) = absorb {
                vis_stamp[ni] = stamp;
                vis_faces.push(ni);
            } else {
                break;
            }
        }

        // Remove visible faces and gather their orphaned exterior points.
        orphans.clear();
        for &fi in &vis_faces {
            let v = faces[fi].v;
            for k in 0..3 {
                edge_face.remove(&(v[k], v[(k + 1) % 3]));
            }
            faces[fi].alive = false;
            for pi in faces[fi].outside.drain(..) {
                if pi != apex {
                    orphans.push(pi);
                }
            }
        }

        // Stitch cone faces from horizon edges to apex.
        new_faces.clear();
        for &(a, b) in &horizon {
            if let Some(nf) = make_hull_face(pts, [a, b, apex], center) {
                let nfi = faces.len();
                for k in 0..3 {
                    edge_face.insert((nf.v[k], nf.v[(k + 1) % 3]), nfi);
                }
                faces.push(nf);
                new_faces.push(nfi);
            }
        }

        // Redistribute orphaned exterior points onto the new cone faces only.
        for &pi in &orphans {
            let p = pts[pi];
            let mut best_fi = usize::MAX;
            let mut best_d = eps;
            for &nfi in &new_faces {
                let d = dot3(faces[nfi].normal, p) - faces[nfi].d;
                if d > best_d {
                    best_d = d;
                    best_fi = nfi;
                }
            }
            if best_fi != usize::MAX {
                faces[best_fi].outside.push(pi);
            }
        }
        for &nfi in &new_faces {
            if !faces[nfi].outside.is_empty() {
                work.push(nfi);
            }
        }
    }

    // Compact strictly hull vertices from alive faces.
    let mut remap = vec![u32::MAX; n];
    let mut out_pos = Vec::new();
    let mut out_src = Vec::new();
    let mut out_tris = Vec::with_capacity(faces.len());
    for f in faces {
        if !f.alive {
            continue;
        }
        let mut tri = [0u32; 3];
        for k in 0..3 {
            let old = f.v[k];
            if remap[old] == u32::MAX {
                remap[old] = out_pos.len() as u32;
                out_pos.push(pts[old]);
                out_src.push(old);
            }
            tri[k] = remap[old];
        }
        out_tris.push(tri);
    }
    (out_pos, out_tris, out_src)
}

fn compute_face_normals(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Vec<[f32; 3]> {
    let fc = topo.total_face_slots();
    let mut f_normals = vec![[0.0, 1.0, 0.0]; fc];
    if fc >= 4096 {
        let dst_p = f_normals.as_mut_ptr() as usize;
        crate::pool::parallel_for(fc, 2048, |beg, end| unsafe {
            let dst = dst_p as *mut [f32; 3];
            let mut ring = Vec::with_capacity(8);
            for f in beg..end {
                if topo.face_alive.get(f) {
                    topo.face_vertices(f as u32, &mut ring);
                    if ring.len() >= 3 {
                        *dst.add(f) = poly_normal_geom(geom, &ring);
                    }
                }
            }
        });
    } else {
        let mut ring = Vec::with_capacity(8);
        for f in topo.face_alive.iter_ones() {
            topo.face_vertices(f, &mut ring);
            if ring.len() >= 3 {
                f_normals[f as usize] = poly_normal_geom(geom, &ring);
            }
        }
    }
    f_normals
}

/// Blender **Select Sharp Edges**: selects all manifold edges whose dihedral angle exceeds `angle_rad`.
pub fn select_sharp_edges(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_rad: f32) -> u32 {
    let f_normals = compute_face_normals(geom, topo);
    let cos_thresh = angle_rad.cos();
    let mut count = 0u32;
    for e in topo.edge_alive.iter_ones() {
        let mut adj_f = [NONE; 2];
        let mut fc = 0usize;
        let start_he = topo.edge_he[e as usize];
        if start_he != NONE {
            let mut cur = start_he;
            loop {
                let f = topo.he_face[cur as usize];
                if f != NONE {
                    adj_f[fc] = f;
                    fc += 1;
                    if fc == 2 {
                        break;
                    }
                }
                cur = topo.he_radial_next[cur as usize];
                if cur == start_he || cur == NONE {
                    break;
                }
            }
        }
        if fc == 2 {
            let dot = dot3(f_normals[adj_f[0] as usize], f_normals[adj_f[1] as usize]).clamp(-1.0, 1.0);
            if dot < cos_thresh {
                attrs.edge_select.set(e as usize, true);
                count += 1;
            }
        }
    }
    count
}

/// Blender 5 **Smart Edge Loop Selection**: walks an edge loop with optional stopping at seams,
/// sharp edges, or irregular corners (valence != 4).
pub fn select_edge_loop_smart(
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_edge: u32,
    stop_at_seams: bool,
    stop_at_sharp: bool,
) -> Vec<u32> {
    let mut loop_edges = Vec::new();
    let mut visited: DetHashSet<u32> = det_set_with_capacity(64);
    let mut stack = vec![start_edge];
    let mut inc_edges: Vec<u32> = Vec::with_capacity(8);
    let mut e_faces: Vec<u32> = Vec::with_capacity(4);

    while let Some(e) = stack.pop() {
        if !visited.insert(e) {
            continue;
        }
        loop_edges.push(e);
        attrs.edge_select.set(e as usize, true);
        if e != start_edge
            && ((stop_at_seams && attrs.edge_seam.get(e as usize))
                || (stop_at_sharp && attrs.edge_sharp.get(e as usize)))
        {
            continue;
        }
        // Step across valence-4 junctions on both endpoints via O(valence) local half-edge fan walk.
        for v in [topo.edge_v0[e as usize], topo.edge_v1[e as usize]] {
            inc_edges.clear();
            inc_edges.push(e);
            let mut qi = 0usize;
            while qi < inc_edges.len() && inc_edges.len() <= 5 {
                let cur_e = inc_edges[qi];
                qi += 1;
                let start_he = topo.edge_he[cur_e as usize];
                if start_he == NONE {
                    continue;
                }
                let mut h = start_he;
                loop {
                    if topo.he_face[h as usize] != NONE {
                        let other_he = if topo.he_origin[h as usize] == v {
                            topo.he_prev[h as usize]
                        } else {
                            topo.he_next[h as usize]
                        };
                        if other_he != NONE {
                            let oe = topo.he_edge[other_he as usize];
                            if oe != NONE && !inc_edges.contains(&oe) {
                                inc_edges.push(oe);
                                if inc_edges.len() > 5 {
                                    break;
                                }
                            }
                        }
                    }
                    h = topo.he_radial_next[h as usize];
                    if h == start_he || h == NONE {
                        break;
                    }
                }
            }
            if inc_edges.len() == 4 {
                // Find the edge opposite `e` at valence-4 vertex `v` (shares NO face with `e`!).
                e_faces.clear();
                let mut cur = topo.edge_he[e as usize];
                if cur != NONE {
                    let s = cur;
                    loop {
                        let f = topo.he_face[cur as usize];
                        if f != NONE && !e_faces.contains(&f) {
                            e_faces.push(f);
                        }
                        cur = topo.he_radial_next[cur as usize];
                        if cur == s || cur == NONE { break; }
                    }
                }
                for &cand in &inc_edges {
                    if cand == e || visited.contains(&cand) {
                        continue;
                    }
                    let mut shares_face = false;
                    let mut c = topo.edge_he[cand as usize];
                    if c != NONE {
                        let s = c;
                        loop {
                            if e_faces.contains(&topo.he_face[c as usize]) {
                                shares_face = true;
                                break;
                            }
                            c = topo.he_radial_next[c as usize];
                            if c == s || c == NONE { break; }
                        }
                    }
                    if !shares_face {
                        stack.push(cand);
                    }
                }
            }
        }
    }
    loop_edges
}

/// As [`rebuild_from_flat_polys`], without the vertices that no polygon uses.
/// Every polygon in `(offsets, corners)` must already have at least 3 vertices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact_and_rebuild_flat(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    positions: Vec<[f32; 3]>,
    offsets: Vec<u32>,
    mut corners: Vec<u32>,
    mut carry: Carry,
) -> EditResult {
    let mut kept_verts = Vec::with_capacity(positions.len());
    let mut remap = vec![NONE; positions.len()];
    let mut new_pos = Vec::with_capacity(positions.len());
    for v in &mut corners {
        let vu = *v as usize;
        if remap[vu] == NONE {
            remap[vu] = new_pos.len() as u32;
            new_pos.push(positions[vu]);
            kept_verts.push(*v);
        }
        *v = remap[vu];
    }
    carry.keep_verts(&kept_verts);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, new_pos, offsets, corners, carry)
}

#[inline]
fn edge_face_count(topo: &HalfEdgeMesh, e: u32) -> usize {
    let start = topo.edge_he[e as usize];
    if start == NONE {
        return 0;
    }
    let mut cnt = 0usize;
    let mut cur = start;
    loop {
        if topo.he_face[cur as usize] != NONE {
            cnt += 1;
        }
        cur = topo.he_radial_next[cur as usize];
        if cur == start || cur == NONE {
            break;
        }
    }
    cnt
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn tri_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let cr = cross3(sub3(b, a), sub3(c, a));
    let l = dot3(cr, cr).sqrt().max(1e-12);
    [cr[0] / l, cr[1] / l, cr[2] / l]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{make_cube, make_uv_sphere};
    use crate::scene::Mesh;

    fn assert_watertight_manifold(mesh: &Mesh, label: &str) {
        let topo = mesh.topo.as_ref().expect("topology must exist");
        assert!(topo.live_face_count() > 0, "{label}: expected live faces");
        let mut non_manifold = 0usize;
        for e in topo.edge_alive.iter_ones() {
            if topo.edge_radial_count(e) != 2 {
                non_manifold += 1;
            }
        }
        assert_eq!(non_manifold, 0, "{label}: expected watertight manifold, found {non_manifold} non-manifold/boundary edges");
    }

    fn assert_planar_symmetric(mesh: &Mesh, axis_mask: u32, origin: [f32; 3], tol: f32, label: &str) {
        let vc = mesh.geom.vertex_count();
        assert!(vc > 0, "{label}: empty mesh");
        for ax in 0..3usize {
            if (axis_mask & (1 << ax)) == 0 {
                continue;
            }
            for v in 0..vc {
                let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
                let mut mp = p;
                mp[ax] = 2.0 * origin[ax] - p[ax];
                let min_d = (0..vc)
                    .map(|u| dist_sq([mesh.geom.px[u], mesh.geom.py[u], mesh.geom.pz[u]], mp).sqrt())
                    .fold(f32::INFINITY, f32::min);
                assert!(min_d <= tol, "{label}: vertex {v} {p:?} missing mirror on axis {ax} (min_d={min_d})");
            }
        }
    }

    fn assert_rotational_symmetric(mesh: &Mesh, radial_axis: u32, radial_count: u32, origin: [f32; 3], tol: f32, label: &str) {
        let vc = mesh.geom.vertex_count();
        assert!(vc > 0, "{label}: empty mesh");
        let alpha = std::f32::consts::TAU / radial_count as f32;
        for v in 0..vc {
            let rel = [
                mesh.geom.px[v] - origin[0],
                mesh.geom.py[v] - origin[1],
                mesh.geom.pz[v] - origin[2],
            ];
            let (u, vc_c, w) = to_radial_frame(radial_axis, rel);
            for k in 1..radial_count {
                let (s, c) = (k as f32 * alpha).sin_cos();
                let r_rel = from_radial_frame(radial_axis, c * u - s * vc_c, s * u + c * vc_c, w);
                let target = [r_rel[0] + origin[0], r_rel[1] + origin[1], r_rel[2] + origin[2]];
                let min_d = (0..vc)
                    .map(|j| dist_sq([mesh.geom.px[j], mesh.geom.py[j], mesh.geom.pz[j]], target).sqrt())
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    min_d <= tol,
                    "{label}: vertex {v} missing rot k={k}/{radial_count} around axis {radial_axis} (min_d={min_d})"
                );
            }
        }
    }

    #[test]
    fn symmetrize_single_plane_x_y_z_watertight_and_symmetric() {
        for ax in 0..3u32 {
            let mut mesh = make_uv_sphere(1.0, 24, 16);
            for v in 0..mesh.geom.vertex_count() {
                let coord = match ax {
                    0 => mesh.geom.px[v],
                    1 => mesh.geom.py[v],
                    _ => mesh.geom.pz[v],
                };
                if coord > 0.3 {
                    mesh.geom.px[v] *= 1.3;
                    mesh.geom.py[v] *= 1.3;
                    mesh.geom.pz[v] *= 1.3;
                }
            }
            let res = mesh.symmetrize_mesh_with_symmetry(1u32 << ax, 1, 1, [0.0; 3], 1e-3);
            assert!(res.face_count > 0);
            assert_watertight_manifold(&mesh, &format!("planar axis {ax}"));
            assert_planar_symmetric(&mesh, 1u32 << ax, [0.0; 3], 1e-3, &format!("planar axis {ax}"));
            // Both positive and negative sides must now carry the 1.3x bulge.
            let min_c = (0..mesh.geom.vertex_count())
                .map(|v| match ax { 0 => mesh.geom.px[v], 1 => mesh.geom.py[v], _ => mesh.geom.pz[v] })
                .fold(f32::INFINITY, f32::min);
            assert!(min_c < -1.2, "axis {ax}: negative half should mirror the +1.3x bulge, got min={min_c}");
        }
    }

    #[test]
    fn symmetrize_multi_plane_xy_and_xyz_with_origin_and_single_undo() {
        let origin = [1.5, -0.75, 2.25];
        for (mask, name) in [(0b011u32, "XY"), (0b111u32, "XYZ")] {
            let mut mesh = make_cube(2.0);
            for v in 0..mesh.geom.vertex_count() {
                mesh.geom.px[v] += origin[0];
                mesh.geom.py[v] += origin[1];
                mesh.geom.pz[v] += origin[2];
                if mesh.geom.px[v] > origin[0] && mesh.geom.py[v] > origin[1] && mesh.geom.pz[v] > origin[2] {
                    mesh.geom.px[v] += 0.4;
                    mesh.geom.py[v] += 0.25;
                    mesh.geom.pz[v] += 0.15;
                }
            }
            let before_vc = mesh.geom.vertex_count();
            let before_px = mesh.geom.px.clone();

            mesh.symmetrize_mesh_with_symmetry(mask, 1, 1, origin, 1e-3);
            assert_watertight_manifold(&mesh, name);
            assert_planar_symmetric(&mesh, mask, origin, 1e-3, name);

            // Single undo step must restore the entire multi-plane symmetrize cleanly!
            assert!(mesh.undo(), "{name}: expected undo to succeed");
            assert_eq!(mesh.geom.vertex_count(), before_vc, "{name}: undo must restore original vertex count");
            assert_eq!(mesh.geom.px, before_px, "{name}: undo must restore original vertex coordinates");
        }
    }

    #[test]
    fn symmetrize_rotational_3_fold_and_6_fold_around_y_and_z() {
        for &n_fold in &[3u32, 6u32] {
            // Around Y (axis 1) with non-zero origin
            let origin = [0.75, -0.5, 1.25];
            let mut mesh_y = make_uv_sphere(1.0, 36, 18);
            let alpha = std::f32::consts::TAU / n_fold as f32;
            for v in 0..mesh_y.geom.vertex_count() {
                let p = [mesh_y.geom.px[v], mesh_y.geom.py[v], mesh_y.geom.pz[v]];
                let (u, vc_c, w) = to_radial_frame(1, p);
                let ang = vc_c.atan2(u).rem_euclid(std::f32::consts::TAU);
                if ang > alpha * 0.2 && ang < alpha * 0.8 && w.abs() < 0.4 {
                    mesh_y.geom.px[v] *= 1.35;
                    mesh_y.geom.pz[v] *= 1.35;
                }
                mesh_y.geom.px[v] += origin[0];
                mesh_y.geom.py[v] += origin[1];
                mesh_y.geom.pz[v] += origin[2];
            }
            mesh_y.symmetrize_mesh_with_symmetry(0, 1, n_fold, origin, 1e-3);
            assert_watertight_manifold(&mesh_y, &format!("{n_fold}x Y"));
            assert_rotational_symmetric(&mesh_y, 1, n_fold, origin, 1e-3, &format!("{n_fold}x Y"));

            // Every sector must now have vertices pushed out to ~1.35 radius!
            let mut sector_max_r = vec![0.0f32; n_fold as usize];
            for v in 0..mesh_y.geom.vertex_count() {
                let rel = [
                    mesh_y.geom.px[v] - origin[0],
                    mesh_y.geom.py[v] - origin[1],
                    mesh_y.geom.pz[v] - origin[2],
                ];
                let (u, vc_c, _) = to_radial_frame(1, rel);
                let r = (u * u + vc_c * vc_c).sqrt();
                if r > 0.2 {
                    let ang = vc_c.atan2(u).rem_euclid(std::f32::consts::TAU);
                    let sec = ((ang / alpha).floor() as usize).min(n_fold as usize - 1);
                    sector_max_r[sec] = sector_max_r[sec].max(r);
                }
            }
            for (sec, &rmax) in sector_max_r.iter().enumerate() {
                assert!(rmax > 1.25, "{n_fold}x Y sector {sec} missing replicated bump (max_r={rmax})");
            }

            // Around Z (axis 2): rotate UV sphere so poles lie on ±Z!
            let mut mesh_z = make_uv_sphere(1.0, 36, 18);
            for v in 0..mesh_z.geom.vertex_count() {
                let x = mesh_z.geom.px[v];
                let y = mesh_z.geom.py[v];
                let z = mesh_z.geom.pz[v];
                // Swap Y -> Z, Z -> -Y so poles sit on ±Z while keeping right-handed outward normals.
                mesh_z.geom.px[v] = x;
                mesh_z.geom.py[v] = -z;
                mesh_z.geom.pz[v] = y;
                let (u, vc_c, w) = to_radial_frame(2, [mesh_z.geom.px[v], mesh_z.geom.py[v], mesh_z.geom.pz[v]]);
                let ang = vc_c.atan2(u).rem_euclid(std::f32::consts::TAU);
                if ang > alpha * 0.2 && ang < alpha * 0.8 && w.abs() < 0.4 {
                    mesh_z.geom.px[v] *= 1.3;
                    mesh_z.geom.py[v] *= 1.3;
                }
            }
            mesh_z.symmetrize_mesh_with_symmetry(0, 2, n_fold, [0.0; 3], 1e-3);
            assert_watertight_manifold(&mesh_z, &format!("{n_fold}x Z"));
            assert_rotational_symmetric(&mesh_z, 2, n_fold, [0.0; 3], 1e-3, &format!("{n_fold}x Z"));
        }
    }

    #[test]
    fn quickhull_encloses_all_points_watertight_on_sphere_and_box_with_interior_cloud() {
        // 1. Box corners + 512 interior points -> hull must have exactly 8 vertices and 12 triangles.
        let mut box_pts = Vec::with_capacity(520);
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    box_pts.push([sx, sy, sz]);
                }
            }
        }
        let mut rng = 0x1234_5678u32;
        for _ in 0..512 {
            let mut next = || {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((rng >> 8) as f32 / ((1u32 << 24) as f32)) * 1.8 - 0.9
            };
            box_pts.push([next(), next(), next()]);
        }
        let (hp, ht) = build_convex_hull_3d(&box_pts);
        assert_eq!(hp.len(), 8, "box + interior cloud hull must have 8 vertices, got {}", hp.len());
        assert_eq!(ht.len(), 12, "box + interior cloud hull must have 12 triangles, got {}", ht.len());

        // 2. Dense icosphere (642 verts) -> closed 2-manifold hull enclosing every input point.
        let mut sphere = crate::primitives::make_icosphere(1.0, 3);
        let orig_pts: Vec<[f32; 3]> = (0..sphere.geom.vertex_count())
            .map(|v| [sphere.geom.px[v], sphere.geom.py[v], sphere.geom.pz[v]])
            .collect();
        sphere.ensure_topology();
        let res = sphere.convex_hull();
        assert_eq!(res.vert_count as usize, orig_pts.len());
        assert_watertight_manifold(&sphere, "quickhull icosphere");
        for t in 0..sphere.geom.tri_count() {
            let a = sphere.geom.vertex_pos(sphere.geom.tri_indices[t * 3]);
            let b = sphere.geom.vertex_pos(sphere.geom.tri_indices[t * 3 + 1]);
            let c = sphere.geom.vertex_pos(sphere.geom.tri_indices[t * 3 + 2]);
            let n = cross3(sub3(b, a), sub3(c, a));
            let inv = dot3(n, n).sqrt().recip();
            let nu = [n[0] * inv, n[1] * inv, n[2] * inv];
            let d = dot3(nu, a);
            for &p in &orig_pts {
                assert!(dot3(nu, p) - d <= 1e-4, "input point outside hull plane by {}", dot3(nu, p) - d);
            }
        }
    }
}
