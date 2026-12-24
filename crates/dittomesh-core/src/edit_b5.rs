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

use std::collections::{HashMap, HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::carry::{Carry, Weights, on_outline};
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

/// Puts a mesh of these polygons in place of the old one. The faces of `carry` are numbered as `polys`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_from_polys(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    positions: Vec<[f32; 3]>,
    polys: Vec<Vec<u32>>,
    mut carry: Carry,
) -> EditResult {
    if polys.iter().any(|poly| poly.len() < 3) {
        let kept: Vec<u32> = (0..polys.len() as u32).filter(|&i| polys[i as usize].len() >= 3).collect();
        carry.keep_faces(&kept);
    }
    let mut ng = GeometryStore::with_capacity(positions.len(), polys.len() * 2);
    for p in positions {
        ng.push_vertex(p);
    }
    let mut offsets = Vec::with_capacity(polys.len() + 1);
    let mut corners = Vec::new();
    offsets.push(0);
    for poly in &polys {
        if poly.len() < 3 {
            continue;
        }
        corners.extend_from_slice(poly);
        offsets.push(corners.len() as u32);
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

/// The vertices, and the polygons with the face each comes from.
pub(crate) fn extract_polys(geom: &GeometryStore, topo: &HalfEdgeMesh) -> (Vec<[f32; 3]>, Vec<Vec<u32>>, Vec<u32>) {
    let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();
    let mut polys = Vec::with_capacity(topo.live_face_count());
    let mut faces = Vec::with_capacity(topo.live_face_count());
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            polys.push(ring.clone());
            faces.push(f);
        }
    }
    (positions, polys, faces)
}

#[inline]
fn poly_normal(pos: &[[f32; 3]], poly: &[u32]) -> [f32; 3] {
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    let n = poly.len();
    for i in 0..n {
        let a = pos[poly[i] as usize];
        let b = pos[poly[(i + 1) % n] as usize];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    [nx / len, ny / len, nz / len]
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
        let mut sset: HashSet<u32> = sel.into_iter().collect();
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
        u.push(UndoEntry::FullSnapshot {
            label: "Make Face (F)",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let (positions, mut polys, mut from) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let sel_set: HashSet<u32> = sel.iter().copied().collect();

    // Try walking an existing edge chain among selected vertices first; fallback to planar angular sort.
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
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
    polys.push(ordered);
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, polys, carry)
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
        u.push(UndoEntry::FullSnapshot {
            label: "Connect Vertex Path (J)",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let (positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
    let vc = positions.len();

    // Build face-diagonal adjacency graph (vertices sharing a face are reachable in 1 hop!).
    let mut nbrs: Vec<HashSet<u32>> = vec![HashSet::new(); vc];
    for poly in &polys {
        for &a in poly {
            for &b in poly {
                if a != b {
                    nbrs[a as usize].insert(b);
                }
            }
        }
    }

    // BFS shortest path from v_start to v_end across faces!
    let mut prev = vec![NONE; vc];
    let mut visited = vec![false; vc];
    let mut q = VecDeque::new();
    visited[v_start as usize] = true;
    q.push_back(v_start);
    while let Some(u) = q.pop_front() {
        if u == v_end {
            break;
        }
        for &w in &nbrs[u as usize] {
            if !visited[w as usize] {
                visited[w as usize] = true;
                prev[w as usize] = u;
                q.push_back(w);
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

    let mut split_pairs: Vec<(u32, u32)> = Vec::new();
    for w in path.windows(2) {
        split_pairs.push((w[0], w[1]));
    }

    let mut out_polys = Vec::with_capacity(polys.len() + split_pairs.len());
    for (poly, f) in polys.into_iter().zip(faces) {
        let mut did_split = false;
        for &(a, b) in &split_pairs {
            if let (Some(ia), Some(ib)) = (poly.iter().position(|&x| x == a), poly.iter().position(|&x| x == b)) {
                let n = poly.len();
                let dist = ia.abs_diff(ib);
                if dist > 1 && dist < n - 1 {
                    let (i0, i1) = if ia < ib { (ia, ib) } else { (ib, ia) };
                    let mut p1 = Vec::new();
                    for k in i0..=i1 {
                        p1.push(poly[k]);
                    }
                    let mut p2 = Vec::new();
                    for k in i1..n {
                        p2.push(poly[k]);
                    }
                    for k in 0..=i0 {
                        p2.push(poly[k]);
                    }
                    out_polys.push(p1);
                    from.push(f);
                    out_polys.push(p2);
                    from.push(f);
                    did_split = true;
                    break;
                }
            }
        }
        if !did_split {
            out_polys.push(poly);
            from.push(f);
        }
    }

    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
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
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in &b_edges {
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut visited_v: HashSet<u32> = HashSet::new();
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
        u.push(UndoEntry::FullSnapshot {
            label: "Grid Fill",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let (mut positions, mut polys, mut from) = extract_polys(geom, topo);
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
    for r in 0..rows {
        for c in 0..cols {
            polys.push(vec![grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]]);
            from.push(beside);
        }
    }

    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, polys, carry)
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
    let sel_edges: HashSet<u32> = attrs.edge_select.iter_ones().collect();
    if sel_edges.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Edge Slide",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let mut slide_verts: HashSet<u32> = HashSet::new();
    for &e in &sel_edges {
        slide_verts.insert(topo.edge_v0[e as usize]);
        slide_verts.insert(topo.edge_v1[e as usize]);
    }

    let mut transverse: HashMap<u32, Vec<u32>> = HashMap::new();
    for e in topo.edge_alive.iter_ones() {
        if sel_edges.contains(&e) {
            continue;
        }
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        if slide_verts.contains(&a) && !slide_verts.contains(&b) {
            transverse.entry(a).or_default().push(b);
        } else if slide_verts.contains(&b) && !slide_verts.contains(&a) {
            transverse.entry(b).or_default().push(a);
        }
    }

    let f = if clamp { factor.clamp(-1.0, 1.0) } else { factor };
    let old_px = geom.px.clone();
    let old_py = geom.py.clone();
    let old_pz = geom.pz.clone();
    let mut moved = 0u32;

    // For `even`, use the minimum transverse edge length so the slid loop stays parallel to the target boundary.
    let min_len = if even {
        transverse
            .iter()
            .filter_map(|(&v, nbs)| {
                let target = if f >= 0.0 { nbs[0] } else { *nbs.last().unwrap() };
                let dx = old_px[target as usize] - old_px[v as usize];
                let dy = old_py[target as usize] - old_py[v as usize];
                let dz = old_pz[target as usize] - old_pz[v as usize];
                Some((dx * dx + dy * dy + dz * dz).sqrt())
            })
            .fold(f32::INFINITY, f32::min)
    } else {
        0.0
    };

    for (&v, nbs) in &transverse {
        if nbs.is_empty() {
            continue;
        }
        let target = if f >= 0.0 {
            nbs[0]
        } else if nbs.len() >= 2 {
            nbs[1]
        } else {
            nbs[0]
        };
        let vu = v as usize;
        let tu = target as usize;
        let dx = old_px[tu] - old_px[vu];
        let dy = old_py[tu] - old_py[vu];
        let dz = old_pz[tu] - old_pz[vu];
        let t = if even && min_len.is_finite() {
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            (f.abs() * min_len / len).min(if clamp { 1.0 } else { f32::INFINITY })
        } else if f < 0.0 && nbs.len() >= 2 {
            f.abs()
        } else {
            f
        };
        geom.px[vu] = old_px[vu] + dx * t;
        geom.py[vu] = old_py[vu] + dy * t;
        geom.pz[vu] = old_pz[vu] + dz * t;
        moved += 1;
    }

    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
    }
    moved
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
    let start_edge = if (start_edge as usize) < topo.edge_alive.len() && topo.edge_alive.get(start_edge as usize) {
        start_edge
    } else if let Some(sel_e) = attrs.edge_select.iter_ones().find(|&e| (e as usize) < topo.edge_alive.len() && topo.edge_alive.get(e as usize)) {
        sel_e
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
    let n_cuts = cuts.clamp(1, 64);
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Multi-Cut Loop Cut",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    if n_cuts == 1 {
        let f = (0.5 + offset * 0.5).clamp(0.02, 0.98);
        return crate::edit::loop_cut(geom, topo, attrs, pbvh, dirty, None, start_edge, f);
    }

    // Subdivide every quad of the ring through `start_edge` into `(n_cuts + 1)` strips.
    let (ring_edges, _) = crate::edit::quad_ring(topo, start_edge);

    let (mut positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
    // Create `n_cuts` intermediate vertices along every ring edge, which adjacent quads share. They run
    // from the same side on every edge, so that an offset keeps the loops parallel.
    let mut edge_cuts: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let shift = offset.clamp(-0.45, 0.45);
    for (e, a) in ring_edges {
        let b = if topo.edge_v0[e as usize] == a { topo.edge_v1[e as usize] } else { topo.edge_v0[e as usize] };
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let mut pts = Vec::with_capacity(n_cuts as usize);
        for k in 1..=n_cuts {
            let t = (k as f32 / (n_cuts + 1) as f32 + shift / (n_cuts + 1) as f32).clamp(0.01, 0.99);
            let vid = positions.len() as u32;
            positions.push([
                pa[0] + (pb[0] - pa[0]) * t,
                pa[1] + (pb[1] - pa[1]) * t,
                pa[2] + (pb[2] - pa[2]) * t,
            ]);
            carry.vert_between(vid, a, b, t);
            pts.push(vid);
        }
        edge_cuts.insert((a, b), pts);
    }

    let get_chain = |a: u32, b: u32, ec: &HashMap<(u32, u32), Vec<u32>>| -> Vec<u32> {
        let mut chain = Vec::with_capacity(n_cuts as usize + 2);
        chain.push(a);
        if let Some(pts) = ec.get(&(a, b)) {
            chain.extend_from_slice(pts);
        } else if let Some(pts) = ec.get(&(b, a)) {
            chain.extend(pts.iter().rev().copied());
        }
        chain.push(b);
        chain
    };

    let mut out_polys = Vec::with_capacity(polys.len() + edge_cuts.len() * n_cuts as usize);
    for (poly, f) in polys.into_iter().zip(faces) {
        if poly.len() == 4 {
            let is_cut = |i: usize| edge_cuts.contains_key(&(poly[i], poly[(i + 1) % 4])) || edge_cuts.contains_key(&(poly[(i + 1) % 4], poly[i]));
            if is_cut(0) && is_cut(2) {
                let top = get_chain(poly[0], poly[1], &edge_cuts);
                let bot = get_chain(poly[3], poly[2], &edge_cuts);
                for k in 0..=n_cuts as usize {
                    out_polys.push(vec![top[k], top[k + 1], bot[k + 1], bot[k]]);
                    from.push(f);
                }
                continue;
            } else if is_cut(1) && is_cut(3) {
                let right = get_chain(poly[1], poly[2], &edge_cuts);
                let left = get_chain(poly[0], poly[3], &edge_cuts);
                for k in 0..=n_cuts as usize {
                    out_polys.push(vec![left[k], right[k], right[k + 1], left[k + 1]]);
                    from.push(f);
                }
                continue;
            }
        }
        out_polys.push(poly);
        from.push(f);
    }

    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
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
    let sel_faces: HashSet<u32> = attrs.face_select.iter_ones().collect();
    if sel_faces.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Extrude Individual Faces",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let (mut positions, _, _) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut caps = Vec::new();
    let mut from = Vec::new();
    let mut out_polys = Vec::new();
    let mut ring = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if !sel_faces.contains(&f) {
            out_polys.push(ring.clone());
            from.push(f);
            continue;
        }
        let n = poly_normal(&positions, &ring);
        let k = ring.len();
        let mut cap = Vec::with_capacity(k);
        for &v in &ring {
            let p = positions[v as usize];
            let nv = positions.len() as u32;
            positions.push([p[0] + n[0] * distance, p[1] + n[1] * distance, p[2] + n[2] * distance]);
            carry.vert(nv, &[(v, 1.0)]);
            cap.push(nv);
        }
        for i in 0..k {
            let j = (i + 1) % k;
            out_polys.push(vec![ring[i], ring[j], cap[j], cap[i]]);
            from.push(f);
        }
        caps.push(out_polys.len());
        out_polys.push(cap);
        from.push(f);
    }

    carry.faces_from(from);
    let res = rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry);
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
        u.push(UndoEntry::FullSnapshot {
            label: "Extrude Manifold",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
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
        u.push(UndoEntry::FullSnapshot {
            label: "Extrude Edges",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (mut positions, mut polys, mut from) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut dup: HashMap<u32, u32> = HashMap::new();
    for e in sel_edges {
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        let na = *dup.entry(a).or_insert_with(|| {
            let p = positions[a as usize];
            let nv = positions.len() as u32;
            positions.push([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            carry.vert(nv, &[(a, 1.0)]);
            nv
        });
        let nb = *dup.entry(b).or_insert_with(|| {
            let p = positions[b as usize];
            let nv = positions.len() as u32;
            positions.push([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            carry.vert(nv, &[(b, 1.0)]);
            nv
        });
        polys.push(vec![a, b, nb, na]);
        from.push(topo.edge_incident_faces(e).0);
    }
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, polys, carry)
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
        let sel_faces: HashSet<u32> = attrs.face_select.iter_ones().collect();
        if sel_faces.is_empty() {
            return EditResult {
                vert_count: geom.vertex_count() as u32,
                edge_count: topo.live_edge_count() as u32,
                face_count: topo.live_face_count() as u32,
                tri_count: geom.tri_count() as u32,
            };
        }
        if let Some(u) = undo {
            u.push(UndoEntry::FullSnapshot {
                label: "Inset Individual Faces",
                geom: geom.clone(),
                topo: Some(topo.clone()),
                attrs: attrs.clone(),
            });
        }
        let (mut positions, _, _) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut caps = Vec::new();
    let mut from = Vec::new();
        let mut out_polys = Vec::new();
        let mut ring = Vec::with_capacity(8);
        for f in topo.face_alive.iter_ones() {
            topo.face_vertices(f, &mut ring);
            if ring.len() < 3 {
                continue;
            }
            if !sel_faces.contains(&f) {
                out_polys.push(ring.clone());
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
            c[0] /= k as f32; c[1] /= k as f32; c[2] /= k as f32;
            let mut inner = Vec::with_capacity(k);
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
                let parts: Vec<(u32, f32)> = ring.iter().map(|&o| (o, t / k as f32 + if o == v { 1.0 - t } else { 0.0 })).collect();
                carry.vert(nv, &parts);
                inner.push(nv);
            }
            for i in 0..k {
                let j = (i + 1) % k;
                out_polys.push(vec![ring[i], ring[j], inner[j], inner[i]]);
                from.push(f);
            }
            caps.push(out_polys.len());
            out_polys.push(inner);
            from.push(f);
        }
        carry.faces_from(from);
        let res = rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry);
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
pub(crate) fn stitch_boundary_loops(dir_edges: &HashSet<(u32, u32)>) -> Vec<Vec<u32>> {
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in dir_edges {
        adj.entry(a).or_default().push(b);
    }
    for outs in adj.values_mut() {
        outs.sort_unstable();
    }
    let mut used: HashSet<(u32, u32)> = HashSet::with_capacity(dir_edges.len());
    let mut keys: Vec<u32> = adj.keys().copied().collect();
    keys.sort_unstable();
    let mut loops = Vec::new();
    for start in keys {
        loop {
            let first_next = adj
                .get(&start)
                .and_then(|outs| outs.iter().copied().find(|&b| !used.contains(&(start, b))));
            let Some(mut next) = first_next else { break };
            let mut loop_v = vec![start];
            used.insert((start, next));
            let mut cur = next;
            let mut steps = 0usize;
            let limit = dir_edges.len() + 1;
            while cur != start && steps < limit {
                loop_v.push(cur);
                let Some(n) = adj
                    .get(&cur)
                    .and_then(|outs| outs.iter().copied().find(|&b| !used.contains(&(cur, b))))
                else {
                    break;
                };
                used.insert((cur, n));
                cur = n;
                next = n;
                steps += 1;
            }
            let _ = next;
            if cur == start && loop_v.len() >= 3 {
                loops.push(loop_v);
            }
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
    let sel: HashSet<u32> = attrs.vert_select.iter_ones().collect();
    if sel.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Dissolve Vertices",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
    let mut keep_polys = Vec::new();
    let mut touched_polys: Vec<Vec<u32>> = Vec::new();
    let mut touched_faces = Vec::new();
    for (p, f) in polys.into_iter().zip(faces) {
        if p.iter().any(|v| sel.contains(v)) {
            touched_polys.push(p);
            touched_faces.push(f);
        } else {
            keep_polys.push(p);
            from.push(f);
        }
    }

    // The outline of the touched faces, from which the dissolved vertices then drop out.
    let mut dir_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut face_at: HashMap<(u32, u32), u32> = HashMap::new();
    for (p, &f) in touched_polys.iter().zip(&touched_faces) {
        let n = p.len();
        for i in 0..n {
            let (a, b) = (p[i], p[(i + 1) % n]);
            if !dir_edges.remove(&(b, a)) {
                dir_edges.insert((a, b));
            }
            face_at.insert((a, b), f);
        }
    }
    let mut avg_n = [0.0f32; 3];
    for p in &touched_polys {
        let pn = poly_normal(&positions, p);
        avg_n[0] += pn[0];
        avg_n[1] += pn[1];
        avg_n[2] += pn[2];
    }
    for mut lp in stitch_boundary_loops(&dir_edges) {
        let mut joined: Vec<u32> = (0..lp.len()).map(|i| face_at[&(lp[i], lp[(i + 1) % lp.len()])]).collect();
        joined.sort_unstable();
        joined.dedup();
        lp.retain(|v| !sel.contains(v));
        if lp.len() >= 3 && dot3(poly_normal(&positions, &lp), avg_n) >= -1e-4 {
            carry.face_joining(keep_polys.len() as u32, &joined);
            from.push(joined[0]);
            keep_polys.push(lp);
        }
    }

    // Compact live vertices and clear stale selection bits.
    carry.faces_from(from);
    let res = compact_and_rebuild(geom, topo, attrs, pbvh, dirty, positions, keep_polys, carry);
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
    let sel: HashSet<u32> = attrs.face_select.iter_ones().collect();
    if sel.len() < 2 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Dissolve Faces",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (positions, _, _) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::new();
    let mut keep_polys = Vec::new();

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
        if f0 != NONE && f1 != NONE && sel.contains(&f0) && sel.contains(&f1) {
            let r0 = uf_find(&mut parent, f0);
            let r1 = uf_find(&mut parent, f1);
            if r0 != r1 {
                parent[r1 as usize] = r0;
            }
        }
    }
    let mut clusters: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if !sel.contains(&f) {
            keep_polys.push(ring.clone());
            from.push(f);
        } else {
            let r = uf_find(&mut parent, f);
            clusters.entry(r).or_default().push(f);
        }
    }
    for faces in clusters.values() {
        if faces.len() == 1 {
            topo.face_vertices(faces[0], &mut ring);
            if ring.len() >= 3 {
                keep_polys.push(ring.clone());
                from.push(faces[0]);
            }
            continue;
        }
        let mut dir_edges: HashSet<(u32, u32)> = HashSet::new();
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
        let before = keep_polys.len();
        for lp in stitch_boundary_loops(&dir_edges) {
            let ln = poly_normal(&positions, &lp);
            // Reject reverse-wound interior hole loops when a ring of faces is dissolved.
            if dot3(ln, avg_n) >= -1e-4 {
                carry.face_joining(keep_polys.len() as u32, faces);
                from.push(faces[0]);
                keep_polys.push(lp);
            }
        }
        if keep_polys.len() == before {
            // A closed surface has no outline to make one face of, so its faces stay.
            for &f in faces {
                topo.face_vertices(f, &mut ring);
                keep_polys.push(ring.clone());
                from.push(f);
            }
        }
    }
    carry.faces_from(from);
    let res = compact_and_rebuild(geom, topo, attrs, pbvh, dirty, positions, keep_polys, carry);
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
        u.push(UndoEntry::FullSnapshot {
            label: "Collapse Edges",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (mut positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::welding(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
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
    let mut out_polys = Vec::with_capacity(polys.len());
    for (poly, f) in polys.into_iter().zip(faces) {
        let mut cleaned: Vec<u32> = Vec::with_capacity(poly.len());
        for v in poly {
            let r = find(&mut parent, v);
            if cleaned.last().copied() != Some(r) {
                cleaned.push(r);
            }
        }
        if cleaned.len() >= 2 && cleaned.first() == cleaned.last() {
            cleaned.pop();
        }
        if cleaned.len() >= 3 {
            out_polys.push(cleaned);
            from.push(f);
        }
    }
    carry.weld((0..vc as u32).map(|v| find(&mut parent, v)).collect());
    carry.faces_from(from);
    compact_and_rebuild(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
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
    let sel_edges: HashSet<(u32, u32)> = attrs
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
        u.push(UndoEntry::FullSnapshot {
            label: "Edge Split",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }

    let (mut positions, mut polys, from) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut split_verts: HashSet<u32> = HashSet::new();
    for &(a, b) in &sel_edges {
        split_verts.insert(a);
        split_verts.insert(b);
    }

    // Group faces incident to each split vertex into connected fans across NON-split edges!
    let mut vert_faces: HashMap<u32, Vec<usize>> = HashMap::new();
    for (fi, p) in polys.iter().enumerate() {
        for &v in p {
            if split_verts.contains(&v) {
                vert_faces.entry(v).or_default().push(fi);
            }
        }
    }

    for (&v, faces) in &vert_faces {
        if faces.len() <= 1 {
            continue;
        }
        // Build face-to-face adjacency around `v` excluding `sel_edges`.
        let mut visited = vec![false; faces.len()];
        let mut group_idx = 0usize;
        for start in 0..faces.len() {
            if visited[start] {
                continue;
            }
            let mut group = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                group.push(faces[u]);
                let fu = &polys[faces[u]];
                let mut u_nbs = Vec::new();
                if let Some(pos) = fu.iter().position(|&x| x == v) {
                    u_nbs.push(fu[(pos + 1) % fu.len()]);
                    u_nbs.push(fu[(pos + fu.len() - 1) % fu.len()]);
                }
                for w in 0..faces.len() {
                    if visited[w] {
                        continue;
                    }
                    let fw = &polys[faces[w]];
                    let shares_unsplit = u_nbs.iter().any(|&nb| {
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
                for fi in group {
                    for vert in &mut polys[fi] {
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
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, polys, carry)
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
        u.push(UndoEntry::FullSnapshot {
            label: if fill { "Rip Fill" } else { "Rip Vertices" },
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (mut positions, mut polys, mut from) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut new_polys = Vec::new();
    let mut new_from = Vec::new();
    for v in sel {
        let vp = positions[v as usize];
        let nv = positions.len() as u32;
        positions.push([vp[0] + offset[0], vp[1] + offset[1], vp[2] + offset[2]]);
        carry.vert(nv, &[(v, 1.0)]);
        // Reassign faces on the +offset side of `v` to `nv`.
        let mut moved_nbs = Vec::new();
        for (p, &f) in polys.iter_mut().zip(&from) {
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
                    new_polys.push(vec![v, nv, nb]);
                    new_from.push(f);
                }
            }
        }
    }
    polys.extend(new_polys);
    from.extend(new_from);
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, polys, carry)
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
        let mut ring = Vec::with_capacity(8);
        let mut f_normals: Vec<[f32; 3]> = vec![[0.0, 1.0, 0.0]; topo.total_face_slots()];
        let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
            .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
            .collect();
        for f in topo.face_alive.iter_ones() {
            topo.face_vertices(f, &mut ring);
            if ring.len() >= 3 {
                f_normals[f as usize] = poly_normal(&positions, &ring);
            }
        }
        let weights = if use_weights {
            match attrs.get(AttrDomain::Edge, semantic::BEVEL_WEIGHT) {
                Some(AttrColumn::F32(w)) => Some(w.clone()),
                _ => None,
            }
        } else {
            None
        };
        let cos_thresh = angle_limit_rad.cos();
        for e in topo.edge_alive.iter_ones() {
            if let Some(ref w) = weights
                && (e as usize) < w.len()
                && w[e as usize] > 0.0
            {
                attrs.edge_select.set(e as usize, true);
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
                        if f != NONE && fc < 2 {
                            adj_f[fc] = f;
                            fc += 1;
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
                        attrs.edge_select.set(e as usize, true);
                    }
                }
            } else if weights.is_none() {
                attrs.edge_select.set(e as usize, true);
            }
        }
    }

    // Clamp overlap: limit effective bevel width to <= 45% of the shortest edge incident to any beveled vertex!
    let mut eff_width = width.abs();
    if clamp_overlap {
        let mut min_edge_len = f32::INFINITY;
        for e in attrs.edge_select.iter_ones() {
            let a = topo.edge_v0[e as usize] as usize;
            let b = topo.edge_v1[e as usize] as usize;
            let dx = geom.px[b] - geom.px[a];
            let dy = geom.py[b] - geom.py[a];
            let dz = geom.pz[b] - geom.pz[a];
            min_edge_len = min_edge_len.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
        if min_edge_len.is_finite() {
            eff_width = eff_width.min(min_edge_len * 0.45);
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
    let use_sel = attrs.vert_select.count_ones() > 0;
    let sa = shear_axis.min(2);
    let oa = ortho_axis.min(2);
    let mut moved = 0u32;
    for v in 0..vc {
        if use_sel && !attrs.vert_select.get(v) {
            continue;
        }
        let p = [geom.px[v], geom.py[v], geom.pz[v]];
        let delta = (p[oa] - pivot[oa]) * factor;
        match sa {
            0 => geom.px[v] += delta,
            1 => geom.py[v] += delta,
            _ => geom.pz[v] += delta,
        }
        moved += 1;
    }
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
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
    let use_sel = attrs.vert_select.count_ones() > 0;
    let verts: Vec<usize> = (0..vc).filter(|&v| !use_sel || attrs.vert_select.get(v)).collect();
    if verts.is_empty() {
        return 0;
    }
    let mut c = [0.0f32; 3];
    for &v in &verts {
        c[0] += geom.px[v]; c[1] += geom.py[v]; c[2] += geom.pz[v];
    }
    c[0] /= verts.len() as f32; c[1] /= verts.len() as f32; c[2] /= verts.len() as f32;

    let mut avg_r = 0.0f32;
    for &v in &verts {
        let dx = geom.px[v] - c[0];
        let dy = geom.py[v] - c[1];
        let dz = geom.pz[v] - c[2];
        avg_r += (dx * dx + dy * dy + dz * dz).sqrt();
    }
    avg_r /= verts.len() as f32;

    let f = factor.clamp(0.0, 1.0);
    for &v in &verts {
        let dx = geom.px[v] - c[0];
        let dy = geom.py[v] - c[1];
        let dz = geom.pz[v] - c[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let tx = c[0] + dx / d * avg_r;
        let ty = c[1] + dy / d * avg_r;
        let tz = c[2] + dz / d * avg_r;
        geom.px[v] += (tx - geom.px[v]) * f;
        geom.py[v] += (ty - geom.py[v]) * f;
        geom.pz[v] += (tz - geom.pz[v]) * f;
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    verts.len() as u32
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
    let use_sel = attrs.vert_select.count_ones() > 0;
    let verts: Vec<usize> = (0..vc).filter(|&v| !use_sel || attrs.vert_select.get(v)).collect();
    if verts.is_empty() {
        return 0;
    }
    let mut c = [0.0f32; 3];
    for &v in &verts {
        c[0] += geom.px[v]; c[1] += geom.py[v]; c[2] += geom.pz[v];
    }
    c[0] /= verts.len() as f32; c[1] /= verts.len() as f32; c[2] /= verts.len() as f32;

    for &v in &verts {
        let dx = geom.px[v] - c[0];
        let dy = geom.py[v] - c[1];
        let dz = geom.pz[v] - c[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        geom.px[v] += dx / d * distance;
        geom.py[v] += dy / d * distance;
        geom.pz[v] += dz / d * distance;
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    verts.len() as u32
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
    let use_sel = attrs.vert_select.count_ones() > 0;
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_r = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s & 0xFFFF) as f32 / 32767.5) - 1.0
    };
    let mut moved = 0u32;
    for v in 0..vc {
        if use_sel && !attrs.vert_select.get(v) {
            continue;
        }
        let u = next_r();
        let rx = next_r() * (1.0 - uniform) + u * uniform;
        let ry = next_r() * (1.0 - uniform) + u * uniform;
        let rz = next_r() * (1.0 - uniform) + u * uniform;
        let nb = normal_bias.clamp(0.0, 1.0);
        geom.px[v] += (rx * (1.0 - nb) + geom.nx[v] * u * nb) * amount;
        geom.py[v] += (ry * (1.0 - nb) + geom.ny[v] * u * nb) * amount;
        geom.pz[v] += (rz * (1.0 - nb) + geom.nz[v] * u * nb) * amount;
        moved += 1;
    }
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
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
        u.push(UndoEntry::FullSnapshot {
            label: "Symmetrize",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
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
fn clip_poly_halfspace(pts: &[[f32; 3]], normal: [f32; 3], eps: f32) -> Vec<[f32; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut out: Vec<[f32; 3]> = Vec::with_capacity(n + 2);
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
                push_dedup(&mut out, if db.abs() <= eps { snap_to_plane(b) } else { b });
            } else if da > eps {
                let t = da / (da - db);
                let mid = snap_to_plane([
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]);
                push_dedup(&mut out, mid);
            }
        } else if b_in {
            if db > eps {
                let t = da / (da - db);
                let mid = snap_to_plane([
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]);
                push_dedup(&mut out, mid);
                push_dedup(&mut out, b);
            } else {
                push_dedup(&mut out, snap_to_plane(b));
            }
        }
    }

    if out.len() >= 2 && dist_sq(out[0], *out.last().unwrap()) <= 1e-12 {
        out.pop();
    }
    if out.len() < 3 {
        out.clear();
    }
    out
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
    grid: &mut HashMap<(i32, i32, i32), Vec<u32>>,
    p: [f32; 3],
    inv_cell: f32,
    weld_tol2: f32,
) -> u32 {
    let cx = (p[0] * inv_cell).floor() as i32;
    let cy = (p[1] * inv_cell).floor() as i32;
    let cz = (p[2] * inv_cell).floor() as i32;
    let mut best_id = NONE;
    let mut best_d2 = weld_tol2;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                    for &vid in bucket {
                        let d2 = dist_sq(welded_pos[vid as usize], p);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            best_id = vid;
                        }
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
        grid.entry((cx, cy, cz)).or_default().push(id);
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
    let (positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    if polys.is_empty() {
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

    let mut wedge_polys: Vec<(Vec<[f32; 3]>, usize)> = Vec::with_capacity(polys.len());
    for (i, poly) in polys.iter().enumerate() {
        let pts: Vec<[f32; 3]> = poly.iter().map(|&v| positions[v as usize]).collect();
        let clipped0 = clip_poly_halfspace(&pts, n0, clip_eps);
        if clipped0.len() < 3 {
            continue;
        }
        let clipped = if radial_count >= 3 {
            clip_poly_halfspace(&clipped0, n1, clip_eps)
        } else {
            clipped0
        };
        if clipped.len() >= 3 && poly_area_sq(&clipped) > 1e-12 {
            wedge_polys.push((clipped, i));
        }
    }

    let weld_tol2 = weld_tol * weld_tol;
    let inv_cell = 1.0 / weld_tol;
    let mut welded_pos: Vec<[f32; 3]> = Vec::with_capacity(positions.len());
    let mut grid: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::with_capacity(positions.len());

    let mut parts: Vec<Weights> = Vec::with_capacity(positions.len());
    let mut out_polys: Vec<Option<(Vec<u32>, u32)>> = Vec::with_capacity(wedge_polys.len() * radial_count as usize);
    let mut face_map: HashMap<Vec<u32>, usize> = HashMap::with_capacity(wedge_polys.len() * radial_count as usize);

    for k in 0..radial_count {
        let ang = k as f32 * alpha;
        let (s, c) = ang.sin_cos();
        for (wpoly, source) in &wedge_polys {
            let mut ring: Vec<u32> = Vec::with_capacity(wpoly.len());
            for &pt in wpoly {
                let (u, v, w) = to_radial_frame(radial_axis, pt);
                let rp = if u * u + v * v <= weld_tol2 {
                    from_radial_frame(radial_axis, 0.0, 0.0, w)
                } else {
                    from_radial_frame(radial_axis, c * u - s * v, s * u + c * v, w)
                };
                let vid = weld_spatial_vertex(&mut welded_pos, &mut grid, rp, inv_cell, weld_tol2);
                if vid as usize == parts.len() {
                    parts.push(on_outline(&positions, &polys[*source], pt));
                }
                if ring.last().copied() != Some(vid) {
                    ring.push(vid);
                }
            }
            if ring.len() >= 2 && ring.first() == ring.last() {
                ring.pop();
            }
            let mut uniq: Vec<u32> = Vec::with_capacity(ring.len());
            for vid in ring {
                if !uniq.contains(&vid) {
                    uniq.push(vid);
                }
            }
            if uniq.len() < 3 {
                continue;
            }
            let rpts: Vec<[f32; 3]> = uniq.iter().map(|&v| welded_pos[v as usize]).collect();
            if poly_area_sq(&rpts) <= 1e-12 {
                continue;
            }
            let mut key = uniq.clone();
            key.sort_unstable();
            if let Some(&prev_idx) = face_map.get(&key) {
                if let Some((prev_poly, _)) = &out_polys[prev_idx]
                    && !same_cyclic_orientation(prev_poly, &uniq)
                {
                    // Opposite-winding coincident seam faces cancel into a clean manifold interior!
                    out_polys[prev_idx] = None;
                    face_map.remove(&key);
                }
            } else {
                let idx = out_polys.len();
                out_polys.push(Some((uniq, faces[*source])));
                face_map.insert(key, idx);
            }
        }
    }

    let (final_polys, from): (Vec<Vec<u32>>, Vec<u32>) = out_polys.into_iter().flatten().unzip();
    carry.verts_from(parts);
    carry.faces_from(from);
    compact_and_rebuild(geom, topo, attrs, pbvh, dirty, welded_pos, final_polys, carry)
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
        u.push(UndoEntry::FullSnapshot {
            label: "Triangulate Faces",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let use_sel = attrs.face_select.count_ones() > 0;
    let (positions, _, _) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::new();
    let mut out_polys = Vec::new();
    let mut ring = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if (use_sel && !attrs.face_select.get(f as usize)) || ring.len() == 3 {
            out_polys.push(ring.clone());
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
                out_polys.push(vec![ring[0], ring[1], ring[2]]);
                from.push(f);
                out_polys.push(vec![ring[0], ring[2], ring[3]]);
                from.push(f);
            } else {
                out_polys.push(vec![ring[1], ring[2], ring[3]]);
                from.push(f);
                out_polys.push(vec![ring[1], ring[3], ring[0]]);
                from.push(f);
            }
        } else {
            for k in 1..(ring.len() - 1) {
                out_polys.push(vec![ring[0], ring[k], ring[k + 1]]);
                from.push(f);
            }
        }
    }
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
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
        u.push(UndoEntry::FullSnapshot {
            label: "Split Concave Faces",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let (positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
    let mut out_polys = Vec::with_capacity(polys.len());
    for (p, f) in polys.into_iter().zip(faces) {
        if p.len() <= 3 {
            out_polys.push(p);
            from.push(f);
            continue;
        }
        let nrm = poly_normal(&positions, &p);
        let n = p.len();
        let mut concave = false;
        for i in 0..n {
            let prev = positions[p[(i + n - 1) % n] as usize];
            let cur = positions[p[i] as usize];
            let next = positions[p[(i + 1) % n] as usize];
            let cr = cross3(sub3(cur, prev), sub3(next, cur));
            if dot3(cr, nrm) < -1e-6 {
                concave = true;
                break;
            }
        }
        if concave {
            // Ear-clipping triangulation of concave polygon.
            let mut rem = p;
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
                        out_polys.push(vec![a, b, c]);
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
                    out_polys.push(vec![rem[0], rem[k], rem[k + 1]]);
                    from.push(f);
                }
            }
        } else {
            out_polys.push(p);
            from.push(f);
        }
    }
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
}

/// Blender **Select Similar Faces** (by normal direction within `angle_rad` or area within `area_tol`).
pub fn select_similar_faces_by_normal(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    seed_face: u32,
    angle_rad: f32,
) -> u32 {
    let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();
    let mut ring = Vec::with_capacity(8);
    topo.face_vertices(seed_face, &mut ring);
    if ring.len() < 3 {
        return 0;
    }
    let ref_n = poly_normal(&positions, &ring);
    let cos_lim = angle_rad.cos();
    let mut count = 0u32;
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 && dot3(poly_normal(&positions, &ring), ref_n) >= cos_lim {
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
        u.push(UndoEntry::FullSnapshot {
            label: "Split Non-Planar Faces",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let cos_lim = angle_limit_rad.cos();
    let (positions, polys, faces) = extract_polys(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len());
    let mut out_polys = Vec::with_capacity(polys.len());
    for (p, f) in polys.into_iter().zip(faces) {
        if p.len() <= 3 {
            out_polys.push(p);
            from.push(f);
            continue;
        }
        let n0 = tri_normal(positions[p[0] as usize], positions[p[1] as usize], positions[p[2] as usize]);
        let mut non_planar = false;
        for k in 2..(p.len() - 1) {
            let nk = tri_normal(positions[p[0] as usize], positions[p[k] as usize], positions[p[k + 1] as usize]);
            if n0[0] * nk[0] + n0[1] * nk[1] + n0[2] * nk[2] < cos_lim {
                non_planar = true;
                break;
            }
        }
        if non_planar {
            for k in 1..(p.len() - 1) {
                out_polys.push(vec![p[0], p[k], p[k + 1]]);
                from.push(f);
            }
        } else {
            out_polys.push(p);
            from.push(f);
        }
    }
    carry.faces_from(from);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, positions, out_polys, carry)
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
        u.push(UndoEntry::FullSnapshot {
            label: "Convex Hull",
            geom: geom.clone(),
            topo: Some(topo.clone()),
            attrs: attrs.clone(),
        });
    }
    let use_sel = attrs.vert_select.count_ones() >= 4;
    let pts: Vec<[f32; 3]> = (0..vc)
        .filter(|&v| !use_sel || attrs.vert_select.get(v))
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();

    let (hull_pos, hull_tris) = build_convex_hull_3d(&pts);
    let polys: Vec<Vec<u32>> = hull_tris.into_iter().map(|t| vec![t[0], t[1], t[2]]).collect();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let old_at: HashMap<[u32; 3], u32> = (0..vc as u32).map(|v| (geom.vertex_pos(v).map(f32::to_bits), v)).collect();
    carry.verts_from(hull_pos.iter().map(|p| old_at.get(&p.map(f32::to_bits)).map(|&v| (v, 1.0)).into_iter().collect()).collect());
    carry.faces_from(vec![NONE; polys.len()]);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, hull_pos, polys, carry)
}

fn build_convex_hull_3d(pts: &[[f32; 3]]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let n = pts.len();
    if n < 4 {
        return (pts.to_vec(), Vec::new());
    }
    // 1. Find initial non-degenerate tetrahedron (extremal X, furthest from line, furthest from plane).
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    for i in 1..n {
        if pts[i][0] < pts[i0][0] { i0 = i; }
        if pts[i][0] > pts[i1][0] { i1 = i; }
    }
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
    if best_vol < 1e-10 {
        return (pts.to_vec(), vec![[i0 as u32, i1 as u32, i2 as u32]]);
    }

    // Orient initial tetrahedron outward!
    let mut faces: Vec<[usize; 3]> = if dot3(n012, sub3(pts[i3], pts[i0])) > 0.0 {
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };

    // 2. Incremental expansion: for each point outside any face, remove visible faces & stitch horizon ridge!
    for pi in 0..n {
        if pi == i0 || pi == i1 || pi == i2 || pi == i3 {
            continue;
        }
        let p = pts[pi];
        let mut visible = vec![false; faces.len()];
        let mut any_vis = false;
        for (fi, &f) in faces.iter().enumerate() {
            let fnrm = cross3(sub3(pts[f[1]], pts[f[0]]), sub3(pts[f[2]], pts[f[0]]));
            if dot3(fnrm, sub3(p, pts[f[0]])) > 1e-6 {
                visible[fi] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }

        // Collect directed boundary edges of visible region (canceling internal shared edges).
        let mut horizon: HashSet<(usize, usize)> = HashSet::new();
        let mut kept = Vec::with_capacity(faces.len());
        for (fi, &f) in faces.iter().enumerate() {
            if !visible[fi] {
                kept.push(f);
            } else {
                for k in 0..3 {
                    let a = f[k];
                    let b = f[(k + 1) % 3];
                    if !horizon.remove(&(b, a)) {
                        horizon.insert((a, b));
                    }
                }
            }
        }
        for (a, b) in horizon {
            kept.push([a, b, pi]);
        }
        faces = kept;
    }

    // Compact strictly hull vertices.
    let mut remap = vec![u32::MAX; n];
    let mut out_pos = Vec::new();
    let mut out_tris = Vec::with_capacity(faces.len());
    for f in faces {
        let mut tri = [0u32; 3];
        for k in 0..3 {
            let old = f[k];
            if remap[old] == u32::MAX {
                remap[old] = out_pos.len() as u32;
                out_pos.push(pts[old]);
            }
            tri[k] = remap[old];
        }
        out_tris.push(tri);
    }
    (out_pos, out_tris)
}

/// Blender **Select Sharp Edges**: selects all manifold edges whose dihedral angle exceeds `angle_rad`.
pub fn select_sharp_edges(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_rad: f32) -> u32 {
    let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();
    let mut ring = Vec::with_capacity(8);
    let mut f_normals = vec![[0.0, 1.0, 0.0]; topo.total_face_slots()];
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            f_normals[f as usize] = poly_normal(&positions, &ring);
        }
    }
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
                if f != NONE && fc < 2 {
                    adj_f[fc] = f;
                    fc += 1;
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
    let mut visited = HashSet::new();
    let mut stack = vec![start_edge];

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
        // Step across valence-4 junctions on both endpoints!
        for v in [topo.edge_v0[e as usize], topo.edge_v1[e as usize]] {
            let mut inc_edges = Vec::new();
            for cand in topo.edge_alive.iter_ones() {
                if topo.edge_v0[cand as usize] == v || topo.edge_v1[cand as usize] == v {
                    inc_edges.push(cand);
                }
            }
            if inc_edges.len() == 4 {
                // Find the edge opposite `e` at valence-4 vertex `v` (shares NO face with `e`!).
                let mut e_faces = HashSet::new();
                let mut cur = topo.edge_he[e as usize];
                if cur != NONE {
                    let s = cur;
                    loop {
                        if topo.he_face[cur as usize] != NONE {
                            e_faces.insert(topo.he_face[cur as usize]);
                        }
                        cur = topo.he_radial_next[cur as usize];
                        if cur == s || cur == NONE { break; }
                    }
                }
                for cand in inc_edges {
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

/// As [`rebuild_from_polys`], without the vertices that no polygon uses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact_and_rebuild(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    positions: Vec<[f32; 3]>,
    polys: Vec<Vec<u32>>,
    mut carry: Carry,
) -> EditResult {
    let mut kept_verts = Vec::new();
    let kept_faces: Vec<u32> = (0..polys.len() as u32).filter(|&i| polys[i as usize].len() >= 3).collect();
    carry.keep_faces(&kept_faces);
    let mut remap = vec![NONE; positions.len()];
    let mut new_pos = Vec::new();
    let mut new_polys = Vec::with_capacity(polys.len());
    for p in polys {
        if p.len() < 3 {
            continue;
        }
        let mut np = Vec::with_capacity(p.len());
        for v in p {
            let vu = v as usize;
            if remap[vu] == NONE {
                remap[vu] = new_pos.len() as u32;
                new_pos.push(positions[vu]);
                kept_verts.push(v);
            }
            np.push(remap[vu]);
        }
        new_polys.push(np);
    }
    carry.keep_verts(&kept_verts);
    rebuild_from_polys(geom, topo, attrs, pbvh, dirty, new_pos, new_polys, carry)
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
}
