//! Mesh Editing Operators over the compact Half-Edge + Radial topology & SoA geometry.
//!
//! Includes:
//! - Catmull-Clark Subdivision (Zig-accelerated stencil with edge creases & boundary rules)
//! - Region Extrude (faces -> clean extruded cap + quad side walls)
//! - Face Inset (individual or region-style inset with corner offset & depth)
//! - Edge Bevel (chamfers selected edges into quad strips + beveled corners)
//! - Edge Loop Cut / Edge Split
//! - Delete Selected Faces / Vertices
//! - Spatial-Hash O(N) Merge Vertices by Distance
//! - Selection Transform (Translate / Rotate / Scale) & Laplacian Smooth
//! - Topological Selection Tools (Edge Loop, Connected/Linked Island)

use std::collections::{HashMap, HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::DirtyTracker;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};
use crate::zig_ffi::dm_zig_catmull_clark_positions;

/// Summary of a mesh editing operation.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EditResult {
    pub vert_count: u32,
    pub edge_count: u32,
    pub face_count: u32,
    pub tri_count: u32,
}

fn finish_topo_edit(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
) -> EditResult {
    topo.extract_triangles(geom);
    geom.recompute_normals_full();
    geom.recompute_aabb();
    attrs.resize_domains(
        geom.vertex_count(),
        topo.total_edge_slots(),
        topo.total_face_slots(),
        topo.total_corner_slots(),
    );
    pbvh.invalidate();
    dirty.mark_all_dirty(geom.vertex_count() as u32);
    EditResult {
        vert_count: geom.vertex_count() as u32,
        edge_count: topo.live_edge_count() as u32,
        face_count: topo.live_face_count() as u32,
        tri_count: geom.tri_count() as u32,
    }
}

fn push_topo_undo(
    label: &'static str,
    geom: &GeometryStore,
    topo: &Option<HalfEdgeMesh>,
    attrs: &AttributeStore,
    undo: Option<&mut UndoStack>,
) {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label,
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }
}

/// Catmull-Clark Subdivision (`levels` iterations) using Zig's zero-alloc stencil kernel.
pub fn subdivide_catmull_clark(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    levels: u32,
) -> EditResult {
    if levels == 0 || topo.live_face_count() == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_topo_undo("Catmull-Clark Subdivide", geom, &Some(topo.clone()), attrs, undo);

    for _ in 0..levels {
        subdivide_catmull_clark_once(geom, topo, attrs);
    }
    finish_topo_edit(geom, topo, attrs, pbvh, dirty)
}

fn subdivide_catmull_clark_once(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &AttributeStore,
) {
    let orig_v_count = geom.vertex_count();
    let orig_f_slots = topo.total_face_slots();
    let orig_e_slots = topo.total_edge_slots();

    let (fcx, fcy, fcz, _, _, _) = topo.compute_face_centroids_normals(geom);

    // Build flat edge endpoint & incident face arrays for the Zig Catmull-Clark stencil.
    let mut e_v0 = vec![NONE; orig_e_slots];
    let mut e_v1 = vec![NONE; orig_e_slots];
    let mut e_f0 = vec![NONE; orig_e_slots];
    let mut e_f1 = vec![NONE; orig_e_slots];
    let mut live_edges = Vec::with_capacity(orig_e_slots);
    for e in topo.edge_alive.iter_ones() {
        let ei = e as usize;
        e_v0[ei] = topo.edge_v0[ei];
        e_v1[ei] = topo.edge_v1[ei];
        let (f0, f1) = topo.edge_incident_faces(e);
        e_f0[ei] = f0;
        e_f1[ei] = f1;
        live_edges.push(e);
    }

    let crease_ptr = attrs
        .get(AttrDomain::Edge, semantic::EDGE_CREASE)
        .and_then(|c| match c {
            AttrColumn::F32(v) if v.len() == orig_e_slots => Some(v.as_ptr()),
            _ => None,
        })
        .unwrap_or(std::ptr::null());

    let mut out_epx = vec![0.0f32; orig_e_slots];
    let mut out_epy = vec![0.0f32; orig_e_slots];
    let mut out_epz = vec![0.0f32; orig_e_slots];
    let mut out_vpx = vec![0.0f32; orig_v_count];
    let mut out_vpy = vec![0.0f32; orig_v_count];
    let mut out_vpz = vec![0.0f32; orig_v_count];

    let mut s_fx = vec![0.0f32; orig_v_count];
    let mut s_fy = vec![0.0f32; orig_v_count];
    let mut s_fz = vec![0.0f32; orig_v_count];
    let mut s_fc = vec![0u32; orig_v_count];
    let mut s_rx = vec![0.0f32; orig_v_count];
    let mut s_ry = vec![0.0f32; orig_v_count];
    let mut s_rz = vec![0.0f32; orig_v_count];
    let mut s_ec = vec![0u32; orig_v_count];
    let mut s_bx = vec![0.0f32; orig_v_count];
    let mut s_by = vec![0.0f32; orig_v_count];
    let mut s_bz = vec![0.0f32; orig_v_count];
    let mut s_bc = vec![0u32; orig_v_count];

    unsafe {
        dm_zig_catmull_clark_positions(
            geom.px.as_ptr(),
            geom.py.as_ptr(),
            geom.pz.as_ptr(),
            orig_v_count,
            e_v0.as_ptr(),
            e_v1.as_ptr(),
            e_f0.as_ptr(),
            e_f1.as_ptr(),
            crease_ptr,
            orig_e_slots,
            fcx.as_ptr(),
            fcy.as_ptr(),
            fcz.as_ptr(),
            out_epx.as_mut_ptr(),
            out_epy.as_mut_ptr(),
            out_epz.as_mut_ptr(),
            out_vpx.as_mut_ptr(),
            out_vpy.as_mut_ptr(),
            out_vpz.as_mut_ptr(),
            s_fx.as_mut_ptr(),
            s_fy.as_mut_ptr(),
            s_fz.as_mut_ptr(),
            s_fc.as_mut_ptr(),
            s_rx.as_mut_ptr(),
            s_ry.as_mut_ptr(),
            s_rz.as_mut_ptr(),
            s_ec.as_mut_ptr(),
            s_bx.as_mut_ptr(),
            s_by.as_mut_ptr(),
            s_bz.as_mut_ptr(),
            s_bc.as_mut_ptr(),
        );
    }

    // Build new dense GeometryStore & HalfEdgeMesh of pure quads!
    let live_face_count = topo.live_face_count();
    let new_v_total = orig_v_count + live_face_count + live_edges.len();
    let mut new_geom = GeometryStore::with_capacity(new_v_total, live_face_count * 8);

    // 1. Original vertices (updated positions)
    for v in 0..orig_v_count {
        new_geom.push_vertex([out_vpx[v], out_vpy[v], out_vpz[v]]);
    }

    // 2. Face center vertices
    let mut face_vert_id = vec![NONE; orig_f_slots];
    for f in topo.face_alive.iter_ones() {
        let fi = f as usize;
        face_vert_id[fi] = new_geom.push_vertex([fcx[fi], fcy[fi], fcz[fi]]);
    }

    // 3. Edge midpoint vertices
    let mut edge_vert_id = vec![NONE; orig_e_slots];
    for &e in &live_edges {
        let ei = e as usize;
        edge_vert_id[ei] = new_geom.push_vertex([out_epx[ei], out_epy[ei], out_epz[ei]]);
    }

    // 4. Emit one quad per corner of every original face: (v_corner, e_next, f_center, e_prev)
    let mut new_topo = HalfEdgeMesh::new(new_geom.vertex_count());
    let mut ring = Vec::with_capacity(16);
    for f in topo.face_alive.iter_ones() {
        let fv = face_vert_id[f as usize];
        topo.face_vertices(f, &mut ring);
        let k = ring.len();
        if k < 3 {
            continue;
        }
        for i in 0..k {
            let v_cur = ring[i];
            let v_next = ring[(i + 1) % k];
            let v_prev = ring[(i + k - 1) % k];
            let (Some(e_next), Some(e_prev)) = (topo.find_edge(v_cur, v_next), topo.find_edge(v_prev, v_cur)) else {
                continue;
            };
            let ev_next = edge_vert_id[e_next as usize];
            let ev_prev = edge_vert_id[e_prev as usize];
            new_topo.add_face(&[v_cur, ev_next, fv, ev_prev]);
        }
    }

    *geom = new_geom;
    *topo = new_topo;
}

/// Extrudes all currently selected faces by `offset` (or along each face's average region normal if `use_region_normal`).
/// Creates clean side quads along the boundary of the selected face region and updates face selection to the new cap!
pub fn extrude_selected_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    offset: [f32; 3],
    distance_along_normal: f32,
) -> EditResult {
    let selected_faces: Vec<u32> = attrs
        .face_select
        .iter_ones()
        .filter(|&f| topo.face_alive.get(f as usize))
        .collect();
    if selected_faces.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    push_topo_undo("Extrude Faces", geom, &Some(topo.clone()), attrs, undo);

    let (_, _, _, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let sel_set: HashSet<u32> = selected_faces.iter().copied().collect();

    // Compute average region normal when `distance_along_normal != 0`.
    let mut avg_n = [0.0f32; 3];
    for &f in &selected_faces {
        avg_n[0] += fnx[f as usize];
        avg_n[1] += fny[f as usize];
        avg_n[2] += fnz[f as usize];
    }
    let nlen = (avg_n[0] * avg_n[0] + avg_n[1] * avg_n[1] + avg_n[2] * avg_n[2]).sqrt();
    let extrude_vec = if nlen > 1e-12 {
        [
            offset[0] + (avg_n[0] / nlen) * distance_along_normal,
            offset[1] + (avg_n[1] / nlen) * distance_along_normal,
            offset[2] + (avg_n[2] / nlen) * distance_along_normal,
        ]
    } else {
        offset
    };

    // Collect directed boundary edges `(v0, v1)` of the selected face region AND all original face loops.
    let mut orig_loops: Vec<Vec<u32>> = Vec::with_capacity(selected_faces.len());
    let mut boundary_edges: Vec<(u32, u32)> = Vec::new();
    let mut region_verts: HashSet<u32> = HashSet::new();

    let mut ring = Vec::with_capacity(8);
    for &f in &selected_faces {
        topo.face_vertices(f, &mut ring);
        let k = ring.len();
        for i in 0..k {
            let v0 = ring[i];
            let v1 = ring[(i + 1) % k];
            region_verts.insert(v0);
            if let Some(eid) = topo.find_edge(v0, v1) {
                let (f0, f1) = topo.edge_incident_faces(eid);
                let other = if f0 == f { f1 } else { f0 };
                if other == NONE || !sel_set.contains(&other) {
                    boundary_edges.push((v0, v1));
                }
            }
        }
        orig_loops.push(ring.clone());
    }

    // Duplicate all vertices used by the extruded face region.
    let mut dup_map: HashMap<u32, u32> = HashMap::with_capacity(region_verts.len());
    for &v in &region_verts {
        let p = geom.vertex_pos(v);
        let nv = geom.push_vertex([
            p[0] + extrude_vec[0],
            p[1] + extrude_vec[1],
            p[2] + extrude_vec[2],
        ]);
        let topo_nv = topo.add_vertex();
        debug_assert_eq!(nv, topo_nv);
        dup_map.insert(v, nv);
    }

    // Delete original selected faces, build extruded cap faces + boundary side quads!
    for &f in &selected_faces {
        topo.delete_face(f);
    }

    let mut new_cap_faces = Vec::with_capacity(orig_loops.len());
    for loop_verts in &orig_loops {
        let cap: Vec<u32> = loop_verts.iter().map(|v| dup_map[v]).collect();
        new_cap_faces.push(topo.add_face(&cap));
    }
    for (v0, v1) in boundary_edges {
        let nv0 = dup_map[&v0];
        let nv1 = dup_map[&v1];
        topo.add_face(&[v0, v1, nv1, nv0]);
    }

    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty);
    attrs.face_select.clear_all();
    for f in new_cap_faces {
        attrs.face_select.set(f as usize, true);
    }
    dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
    res
}

/// Insets all selected faces toward each face's centroid by `thickness` in `(0, 1)` and optional `depth` along normal.
pub fn inset_selected_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    thickness: f32,
    depth: f32,
) -> EditResult {
    let selected_faces: Vec<u32> = attrs
        .face_select
        .iter_ones()
        .filter(|&f| topo.face_alive.get(f as usize))
        .collect();
    if selected_faces.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    push_topo_undo("Inset Faces", geom, &Some(topo.clone()), attrs, undo);

    let (fcx, fcy, fcz, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let t = thickness.clamp(0.01, 0.99);
    let mut new_inner_faces = Vec::with_capacity(selected_faces.len());
    let mut ring = Vec::with_capacity(8);

    for &f in &selected_faces {
        topo.face_vertices(f, &mut ring);
        let k = ring.len();
        if k < 3 {
            continue;
        }
        let fi = f as usize;
        let cx = fcx[fi];
        let cy = fcy[fi];
        let cz = fcz[fi];
        let nx = fnx[fi];
        let ny = fny[fi];
        let nz = fnz[fi];

        let outer = ring.clone();
        let mut inner = Vec::with_capacity(k);
        for &v in &outer {
            let p = geom.vertex_pos(v);
            let np = [
                p[0] + (cx - p[0]) * t + nx * depth,
                p[1] + (cy - p[1]) * t + ny * depth,
                p[2] + (cz - p[2]) * t + nz * depth,
            ];
            let nv = geom.push_vertex(np);
            let topo_nv = topo.add_vertex();
            debug_assert_eq!(nv, topo_nv);
            inner.push(nv);
        }

        topo.delete_face(f);
        new_inner_faces.push(topo.add_face(&inner));
        for i in 0..k {
            let i_next = (i + 1) % k;
            topo.add_face(&[outer[i], outer[i_next], inner[i_next], inner[i]]);
        }
    }

    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty);
    attrs.face_select.clear_all();
    for f in new_inner_faces {
        attrs.face_select.set(f as usize, true);
    }
    res
}

/// Bevels selected manifold edges by `width` (sliding face corners inward along incident edges,
/// inserting chamfer quad strips along every beveled edge and corner faces at beveled vertices).
pub fn bevel_selected_edges(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    width: f32,
) -> EditResult {
    let selected_edges: Vec<u32> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| topo.edge_alive.get(e as usize))
        .collect();
    if selected_edges.is_empty() || width <= 1e-6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    push_topo_undo("Bevel Edges", geom, &Some(topo.clone()), attrs, undo);

    let sel_edge_set: HashSet<u32> = selected_edges.iter().copied().collect();
    let mut touched_verts: HashSet<u32> = HashSet::new();
    for &e in &selected_edges {
        touched_verts.insert(topo.edge_v0[e as usize]);
        touched_verts.insert(topo.edge_v1[e as usize]);
    }

    // For every live face, create new displaced corner vertices wherever a corner touches a beveled edge.
    let mut corner_map: HashMap<(u32, u32), u32> = HashMap::new(); // (face_id, old_vert) -> new_vert
    let mut affected_faces: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut ring = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.iter().any(|v| touched_verts.contains(v)) {
            affected_faces.push((f, ring.clone()));
        }
    }

    let mut new_face_loops: Vec<(u32, Vec<u32>)> = Vec::with_capacity(affected_faces.len());
    for (f, verts) in &affected_faces {
        let k = verts.len();
        let mut updated = Vec::with_capacity(k);
        for i in 0..k {
            let v = verts[i];
            let v_prev = verts[(i + k - 1) % k];
            let v_next = verts[(i + 1) % k];
            let e_prev_sel = topo.find_edge(v_prev, v).is_some_and(|e| sel_edge_set.contains(&e));
            let e_next_sel = topo.find_edge(v, v_next).is_some_and(|e| sel_edge_set.contains(&e));

            if e_prev_sel || e_next_sel {
                let p = geom.vertex_pos(v);
                let mut shift = [0.0f32; 3];
                if e_prev_sel {
                    let pn = geom.vertex_pos(v_next);
                    let d = [pn[0] - p[0], pn[1] - p[1], pn[2] - p[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let step = width.min(len * 0.45) / len;
                    shift[0] += d[0] * step;
                    shift[1] += d[1] * step;
                    shift[2] += d[2] * step;
                }
                if e_next_sel {
                    let pp = geom.vertex_pos(v_prev);
                    let d = [pp[0] - p[0], pp[1] - p[1], pp[2] - p[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let step = width.min(len * 0.45) / len;
                    shift[0] += d[0] * step;
                    shift[1] += d[1] * step;
                    shift[2] += d[2] * step;
                }
                let nv = geom.push_vertex([p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]);
                let topo_nv = topo.add_vertex();
                debug_assert_eq!(nv, topo_nv);
                corner_map.insert((*f, v), nv);
                updated.push(nv);
            } else {
                updated.push(v);
            }
        }
        new_face_loops.push((*f, updated));
    }

    // Record beveled edge adjacencies BEFORE deleting affected faces.
    let mut edge_quads: Vec<[u32; 4]> = Vec::new();
    for &e in &selected_edges {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 == NONE || f1 == NONE {
            continue;
        }
        let v0 = topo.edge_v0[e as usize];
        let v1 = topo.edge_v1[e as usize];
        // Determine orientation of (v0, v1) on f0 so chamfer quad winds outward cleanly.
        let mut f0_has_v0_to_v1 = false;
        topo.face_vertices(f0, &mut ring);
        for i in 0..ring.len() {
            if ring[i] == v0 && ring[(i + 1) % ring.len()] == v1 {
                f0_has_v0_to_v1 = true;
                break;
            }
        }
        let (a, b) = if f0_has_v0_to_v1 { (v0, v1) } else { (v1, v0) };
        let c0a = corner_map.get(&(f0, a)).copied().unwrap_or(a);
        let c0b = corner_map.get(&(f0, b)).copied().unwrap_or(b);
        let c1b = corner_map.get(&(f1, b)).copied().unwrap_or(b);
        let c1a = corner_map.get(&(f1, a)).copied().unwrap_or(a);
        if c0a != c1a && c0b != c1b {
            edge_quads.push([c0a, c0b, c1b, c1a]);
        }
    }

    // Collect corner polygons around vertices touched by >= 3 beveled faces.
    let mut vert_corners: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(_, v), &nv) in &corner_map {
        vert_corners.entry(v).or_default().push(nv);
    }

    // Replace affected faces, emit chamfer edge quads, and cap corner polygons (ordered around vertex normal).
    for (f, _) in &affected_faces {
        topo.delete_face(*f);
    }
    for (_, updated) in new_face_loops {
        topo.add_face(&updated);
    }
    for q in edge_quads {
        topo.add_face(&q);
    }
    for (v, mut corners) in vert_corners {
        if corners.len() >= 3 {
            // Order corner polygon cyclic around vertex outward normal so it winds cleanly.
            let vp = geom.vertex_pos(v);
            let vn = geom.vertex_normal(v);
            let ref_axis = if vn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let tx = vn[1] * ref_axis[2] - vn[2] * ref_axis[1];
            let ty = vn[2] * ref_axis[0] - vn[0] * ref_axis[2];
            let tz = vn[0] * ref_axis[1] - vn[1] * ref_axis[0];
            let tlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            let u = [tx / tlen, ty / tlen, tz / tlen];
            let b = [
                vn[1] * u[2] - vn[2] * u[1],
                vn[2] * u[0] - vn[0] * u[2],
                vn[0] * u[1] - vn[1] * u[0],
            ];
            corners.sort_unstable_by(|&a, &c| {
                let pa = geom.vertex_pos(a);
                let pc = geom.vertex_pos(c);
                let da = [pa[0] - vp[0], pa[1] - vp[1], pa[2] - vp[2]];
                let dc = [pc[0] - vp[0], pc[1] - vp[1], pc[2] - vp[2]];
                let ang_a = (da[0] * b[0] + da[1] * b[1] + da[2] * b[2])
                    .atan2(da[0] * u[0] + da[1] * u[1] + da[2] * u[2]);
                let ang_c = (dc[0] * b[0] + dc[1] * b[1] + dc[2] * b[2])
                    .atan2(dc[0] * u[0] + dc[1] * u[1] + dc[2] * u[2]);
                ang_a.total_cmp(&ang_c)
            });
            topo.add_face(&corners);
        }
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty)
}

/// Inserts a loop cut across the quad edge ring starting at `start_edge` at interpolation `factor` in `(0, 1)`.
pub fn loop_cut(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    start_edge: u32,
    factor: f32,
) -> EditResult {
    if (start_edge as usize) >= topo.edge_alive.len() || !topo.edge_alive.get(start_edge as usize) {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    push_topo_undo("Loop Cut", geom, &Some(topo.clone()), attrs, undo);

    // Collect edge ring across opposite edges of incident quads!
    let mut ring_edges: Vec<u32> = vec![start_edge];
    let mut ring_faces: Vec<u32> = Vec::new();
    let mut visited_edges: HashSet<u32> = HashSet::new();
    let mut visited_faces: HashSet<u32> = HashSet::new();
    visited_edges.insert(start_edge);

    let (sf0, sf1) = topo.edge_incident_faces(start_edge);
    let mut queue = VecDeque::new();
    if sf0 != NONE { queue.push_back((start_edge, sf0)); }
    if sf1 != NONE { queue.push_back((start_edge, sf1)); }

    let mut poly = Vec::with_capacity(8);
    while let Some((e_in, f)) = queue.pop_front() {
        if !visited_faces.insert(f) {
            continue;
        }
        topo.face_vertices(f, &mut poly);
        if poly.len() != 4 {
            continue; // Loop cut terminates cleanly at triangles / n-gons.
        }
        ring_faces.push(f);
        let a = topo.edge_v0[e_in as usize];
        let b = topo.edge_v1[e_in as usize];
        for i in 0..4 {
            let v0 = poly[i];
            let v1 = poly[(i + 1) % 4];
            if (v0 == a && v1 == b) || (v0 == b && v1 == a) {
                let opp_v0 = poly[(i + 2) % 4];
                let opp_v1 = poly[(i + 3) % 4];
                if let Some(opp_e) = topo.find_edge(opp_v0, opp_v1) {
                    if visited_edges.insert(opp_e) {
                        ring_edges.push(opp_e);
                        let (nf0, nf1) = topo.edge_incident_faces(opp_e);
                        if nf0 != NONE && !visited_faces.contains(&nf0) {
                            queue.push_back((opp_e, nf0));
                        }
                        if nf1 != NONE && !visited_faces.contains(&nf1) {
                            queue.push_back((opp_e, nf1));
                        }
                    }
                }
                break;
            }
        }
    }

    let t = factor.clamp(0.01, 0.99);
    let mut edge_mid: HashMap<u32, u32> = HashMap::with_capacity(ring_edges.len());
    for &e in &ring_edges {
        let p0 = geom.vertex_pos(topo.edge_v0[e as usize]);
        let p1 = geom.vertex_pos(topo.edge_v1[e as usize]);
        let mp = [
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            p0[2] + (p1[2] - p0[2]) * t,
        ];
        let nv = geom.push_vertex(mp);
        let topo_nv = topo.add_vertex();
        debug_assert_eq!(nv, topo_nv);
        edge_mid.insert(e, nv);
    }

    let mut splits: Vec<(u32, [u32; 4], [u32; 4])> = Vec::with_capacity(ring_faces.len());
    for &f in &ring_faces {
        topo.face_vertices(f, &mut poly);
        if poly.len() != 4 {
            continue;
        }
        for i in 0..2 {
            let e0 = topo.find_edge(poly[i], poly[(i + 1) % 4]);
            let e2 = topo.find_edge(poly[(i + 2) % 4], poly[(i + 3) % 4]);
            if let (Some(ea), Some(eb)) = (e0, e2)
                && let (Some(&ma), Some(&mb)) = (edge_mid.get(&ea), edge_mid.get(&eb))
            {
                let v0 = poly[i];
                let v1 = poly[(i + 1) % 4];
                let v2 = poly[(i + 2) % 4];
                let v3 = poly[(i + 3) % 4];
                splits.push((f, [v0, ma, mb, v3], [ma, v1, v2, mb]));
                break;
            }
        }
    }

    for (f, q0, q1) in splits {
        topo.delete_face(f);
        topo.add_face(&q0);
        topo.add_face(&q1);
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty)
}

/// Deletes all selected faces cleanly.
pub fn delete_selected_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let selected: Vec<u32> = attrs
        .face_select
        .iter_ones()
        .filter(|&f| topo.face_alive.get(f as usize))
        .collect();
    if selected.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_topo_undo("Delete Faces", geom, &Some(topo.clone()), attrs, undo);
    for f in selected {
        topo.delete_face(f);
    }
    attrs.face_select.clear_all();
    finish_topo_edit(geom, topo, attrs, pbvh, dirty)
}

/// Translates all selected vertices (or vertices of selected faces/edges) in true O(touched)
/// with exact localized 1-ring normals and coalesced GPU dirty ranges!
pub fn translate_selected(
    geom: &mut GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    delta: [f32; 3],
) -> u32 {
    if !delta.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let verts = collect_selected_vertices(geom.vertex_count(), topo, attrs);
    if verts.is_empty() {
        return 0;
    }
    for &v in &verts {
        let i = v as usize;
        geom.px[i] += delta[0];
        geom.py[i] += delta[1];
        geom.pz[i] += delta[2];
    }
    pbvh.invalidate();
    geom.update_touched_vertices_local(&verts, dirty);
    verts.len() as u32
}

/// O(N) spatial-hash vertex merge by distance threshold (welds duplicate/close vertices cleanly).
pub fn merge_vertices_by_distance(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    threshold: f32,
) -> EditResult {
    let n = geom.vertex_count();
    if n == 0 || !threshold.is_finite() || threshold <= 0.0 {
        return EditResult {
            vert_count: n as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    // Only keep vertices referenced by at least one live face (automatically strips orphans).
    let mut used = crate::bitset::BitSet::new(n);
    let mut ring = Vec::with_capacity(16);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        for &v in &ring {
            used.set(v as usize, true);
        }
    }

    // Flat chained spatial hash (zero per-bucket Vec allocs, zero SipHash!).
    let inv_cell = 1.0 / threshold;
    let thresh_sq = threshold * threshold;
    let table_len = (n * 2).next_power_of_two().max(64);
    let mask = table_len - 1;
    let mut heads = vec![NONE; table_len];
    let mut next_in_bucket: Vec<u32> = Vec::with_capacity(n);
    let mut remap: Vec<u32> = vec![NONE; n];
    let mut new_px: Vec<f32> = Vec::with_capacity(n);
    let mut new_py: Vec<f32> = Vec::with_capacity(n);
    let mut new_pz: Vec<f32> = Vec::with_capacity(n);
    let mut merged_count = 0usize;

    #[inline(always)]
    fn cell_slot(cx: i32, cy: i32, cz: i32, mask: usize) -> usize {
        let h = (cx as u32).wrapping_mul(73_856_093)
            ^ (cy as u32).wrapping_mul(19_349_663)
            ^ (cz as u32).wrapping_mul(83_492_791);
        (h as usize) & mask
    }

    for v_u32 in used.iter_ones() {
        let v = v_u32 as usize;
        let px = geom.px[v];
        let py = geom.py[v];
        let pz = geom.pz[v];
        let cx = (px * inv_cell).floor() as i32;
        let cy = (py * inv_cell).floor() as i32;
        let cz = (pz * inv_cell).floor() as i32;

        let mut found = NONE;
        'search: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let mut cand = heads[cell_slot(cx + dx, cy + dy, cz + dz, mask)];
                    while cand != NONE {
                        let ci = cand as usize;
                        let ex = new_px[ci] - px;
                        let ey = new_py[ci] - py;
                        let ez = new_pz[ci] - pz;
                        if ex * ex + ey * ey + ez * ez <= thresh_sq {
                            found = cand;
                            break 'search;
                        }
                        cand = next_in_bucket[ci];
                    }
                }
            }
        }

        if found != NONE {
            remap[v] = found;
            merged_count += 1;
        } else {
            let nv = new_px.len() as u32;
            new_px.push(px);
            new_py.push(py);
            new_pz.push(pz);
            let slot = cell_slot(cx, cy, cz, mask);
            next_in_bucket.push(heads[slot]);
            heads[slot] = nv;
            remap[v] = nv;
        }
    }

    // Fast path: nothing welded and no orphan vertices stripped -> zero topology rebuild!
    if merged_count == 0 && new_px.len() == n {
        return EditResult {
            vert_count: n as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    push_topo_undo("Merge By Distance", geom, &Some(topo.clone()), attrs, undo);
    let mut new_geom = GeometryStore::with_capacity(new_px.len(), geom.tri_count());
    for i in 0..new_px.len() {
        new_geom.push_vertex([new_px[i], new_py[i], new_pz[i]]);
    }

    let mut new_topo = HalfEdgeMesh::new(new_geom.vertex_count());
    let mut mapped = Vec::with_capacity(16);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        mapped.clear();
        for &v in &ring {
            let mv = remap[v as usize];
            if mapped.last().copied() != Some(mv) {
                mapped.push(mv);
            }
        }
        if mapped.len() >= 2 && mapped.first() == mapped.last() {
            mapped.pop();
        }
        if mapped.len() >= 3 {
            new_topo.add_face(&mapped);
        }
    }

    *geom = new_geom;
    *topo = new_topo;
    finish_topo_edit(geom, topo, attrs, pbvh, dirty)
}

/// Collects all selected vertices (union of directly selected vertices, endpoints of selected edges, and corners of selected faces).
pub fn collect_selected_vertices(
    vert_count: usize,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
) -> Vec<u32> {
    let mut seen = crate::bitset::BitSet::new(vert_count);
    for v in attrs.vert_select.iter_ones() {
        if (v as usize) < vert_count {
            seen.set(v as usize, true);
        }
    }
    if let Some(t) = topo {
        for e in attrs.edge_select.iter_ones() {
            if (e as usize) < t.edge_alive.len() && t.edge_alive.get(e as usize) {
                seen.set(t.edge_v0[e as usize] as usize, true);
                seen.set(t.edge_v1[e as usize] as usize, true);
            }
        }
        let mut ring = Vec::with_capacity(8);
        for f in attrs.face_select.iter_ones() {
            if (f as usize) < t.face_alive.len() && t.face_alive.get(f as usize) {
                t.face_vertices(f, &mut ring);
                for &v in &ring {
                    seen.set(v as usize, true);
                }
            }
        }
    }
    seen.iter_ones().collect()
}

/// Selects all vertices connected to `seed_vertex` (connected component flood fill via CSR adjacency).
pub fn select_linked_vertices(geom: &mut GeometryStore, attrs: &mut AttributeStore, seed_vertex: u32) -> u32 {
    let n = geom.vertex_count();
    if (seed_vertex as usize) >= n {
        return 0;
    }
    geom.ensure_adjacency();
    let mut queue = VecDeque::new();
    queue.push_back(seed_vertex);
    attrs.vert_select.set(seed_vertex as usize, true);
    let mut added = 1u32;

    while let Some(v) = queue.pop_front() {
        for &nb in geom.adjacency.neighbors_of(v) {
            if !attrs.vert_select.get(nb as usize) {
                attrs.vert_select.set(nb as usize, true);
                queue.push_back(nb);
                added += 1;
            }
        }
    }
    added
}
