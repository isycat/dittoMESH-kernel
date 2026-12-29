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

use std::collections::VecDeque;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::carry::Carry;
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity};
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

impl EditResult {
    /// The counts of a mesh as it is.
    pub(crate) fn of(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Self {
        Self {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        }
    }
}

/// Triangulates the edited topology and gives its elements the attributes of those they come from.
pub(crate) fn finish_topo_edit(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    carry: Carry,
) -> EditResult {
    topo.extract_triangles(geom);
    geom.recompute_normals_full();
    geom.recompute_aabb();
    carry.finish(geom, Some(topo), attrs);
    pbvh.invalidate();
    dirty.mark_all_dirty(geom.vertex_count() as u32);
    EditResult {
        vert_count: geom.vertex_count() as u32,
        edge_count: topo.live_edge_count() as u32,
        face_count: topo.live_face_count() as u32,
        tri_count: geom.tri_count() as u32,
    }
}

pub(crate) fn push_topo_undo(
    label: &'static str,
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    undo: Option<&mut UndoStack>,
) {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot(label, geom, topo, attrs));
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
    if undo.is_some() {
        push_topo_undo("Catmull-Clark Subdivide", geom, Some(topo), attrs, undo);
    }

    let mut res = EditResult::default();
    for _ in 0..levels {
        let mut carry = Carry::new(geom, Some(topo), attrs);
        (*geom, *topo) = subdivide_catmull_clark_once(geom, topo, attrs, &mut carry);
        res = finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
    }
    res
}

/// The mesh refined once, without triangles yet.
pub(crate) fn subdivide_catmull_clark_once(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    carry: &mut Carry,
) -> (GeometryStore, HalfEdgeMesh) {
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
    let mut ring = Vec::with_capacity(16);
    let mut face_vert_id = vec![NONE; orig_f_slots];
    for f in topo.face_alive.iter_ones() {
        let fi = f as usize;
        face_vert_id[fi] = new_geom.push_vertex([fcx[fi], fcy[fi], fcz[fi]]);
        topo.face_vertices(f, &mut ring);
        carry.vert_amid(face_vert_id[fi], &ring);
    }

    // 3. Edge midpoint vertices
    let mut edge_vert_id = vec![NONE; orig_e_slots];
    for &e in &live_edges {
        let ei = e as usize;
        edge_vert_id[ei] = new_geom.push_vertex([out_epx[ei], out_epy[ei], out_epz[ei]]);
        carry.vert_between(edge_vert_id[ei], topo.edge_v0[ei], topo.edge_v1[ei], 0.5);
    }

    // 4. Emit one quad per corner of every original face: (v_corner, e_next, f_center, e_prev)
    // Walk face half-edges directly (`he_edge` / `he_prev`) in O(1) per corner instead of `find_edge` star walks.
    let mut quads = Vec::with_capacity(live_face_count * 16);
    let mut faces_from = Vec::with_capacity(live_face_count * 4);
    for f in topo.face_alive.iter_ones() {
        let fv = face_vert_id[f as usize];
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        let mut h = start;
        let mut guard = 0usize;
        loop {
            let hu = h as usize;
            let v_cur = topo.he_origin[hu];
            let e_next = topo.he_edge[hu];
            let prev_h = topo.he_prev[hu];
            let e_prev = if prev_h != NONE { topo.he_edge[prev_h as usize] } else { NONE };
            if e_next != NONE && e_prev != NONE {
                let ev_next = edge_vert_id[e_next as usize];
                let ev_prev = edge_vert_id[e_prev as usize];
                quads.extend_from_slice(&[v_cur, ev_next, fv, ev_prev]);
                faces_from.push(f);
            }
            h = topo.he_next[hu];
            guard += 1;
            if h == start || h == NONE || guard > 65536 {
                break;
            }
        }
    }
    let offsets: Vec<u32> = (0..=quads.len() as u32 / 4).map(|q| q * 4).collect();
    let new_topo = HalfEdgeMesh::from_polygons(new_geom.vertex_count(), &offsets, &quads);
    carry.faces_from(faces_from);
    (new_geom, new_topo)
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

    push_topo_undo("Extrude Faces", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    let (_, _, _, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);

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

    // Collect directed boundary edges `(v0, v1)` of the selected face region AND all original face loops in flat CSR.
    let mut orig_loop_starts: Vec<u32> = Vec::with_capacity(selected_faces.len() + 1);
    orig_loop_starts.push(0);
    let mut orig_loop_verts: Vec<u32> = Vec::with_capacity(selected_faces.len() * 4);
    let mut boundary_edges: Vec<(u32, u32, u32)> = Vec::new();
    let mut dup_of: Vec<u32> = vec![NONE; geom.vertex_count()];
    let mut region_verts: Vec<u32> = Vec::with_capacity(selected_faces.len() * 2);

    for &f in &selected_faces {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            orig_loop_starts.push(orig_loop_verts.len() as u32);
            continue;
        }
        let mut h = start;
        let mut guard = 0usize;
        loop {
            let hu = h as usize;
            let v0 = topo.he_origin[hu];
            let next_h = topo.he_next[hu];
            let v1 = topo.he_origin[next_h as usize];
            orig_loop_verts.push(v0);
            if dup_of[v0 as usize] == NONE {
                dup_of[v0 as usize] = 0;
                region_verts.push(v0);
            }
            let eid = topo.he_edge[hu];
            if eid != NONE {
                let (f0, f1) = topo.edge_incident_faces(eid);
                let other = if f0 == f { f1 } else { f0 };
                if other == NONE || !attrs.face_select.get(other as usize) || !topo.face_alive.get(other as usize) {
                    boundary_edges.push((v0, v1, f));
                }
            }
            h = next_h;
            guard += 1;
            if h == start || h == NONE || guard > 65536 {
                break;
            }
        }
        orig_loop_starts.push(orig_loop_verts.len() as u32);
    }

    // Duplicate all vertices used by the extruded face region.
    for &v in &region_verts {
        let p = geom.vertex_pos(v);
        let nv = geom.push_vertex([
            p[0] + extrude_vec[0],
            p[1] + extrude_vec[1],
            p[2] + extrude_vec[2],
        ]);
        let topo_nv = topo.add_vertex();
        debug_assert_eq!(nv, topo_nv);
        carry.vert(nv, &[(v, 1.0)]);
        dup_of[v as usize] = nv;
    }

    // Delete original selected faces, build extruded cap faces + boundary side quads!
    for &f in &selected_faces {
        topo.delete_face(f);
    }

    let mut new_cap_faces = Vec::with_capacity(selected_faces.len());
    let mut cap = Vec::with_capacity(8);
    for (idx, &f) in selected_faces.iter().enumerate() {
        let beg = orig_loop_starts[idx] as usize;
        let end = orig_loop_starts[idx + 1] as usize;
        if beg == end {
            continue;
        }
        cap.clear();
        cap.extend(orig_loop_verts[beg..end].iter().map(|&v| dup_of[v as usize]));
        let nf = topo.add_face(&cap);
        carry.face(nf, f);
        new_cap_faces.push(nf);
    }
    for (v0, v1, f) in boundary_edges {
        let nv0 = dup_of[v0 as usize];
        let nv1 = dup_of[v1 as usize];
        carry.face(topo.add_face(&[v0, v1, nv1, nv0]), f);
    }

    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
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

    push_topo_undo("Inset Faces", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    let (fcx, fcy, fcz, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let t = thickness.clamp(0.01, 0.99);
    let mut new_inner_faces = Vec::with_capacity(selected_faces.len());
    let mut ring = Vec::with_capacity(8);
    let mut inner = Vec::with_capacity(8);
    let mut parts: Vec<(u32, f32)> = Vec::with_capacity(8);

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

        inner.clear();
        let toward_center = t / k as f32;
        for &v in &ring {
            let p = geom.vertex_pos(v);
            let np = [
                p[0] + (cx - p[0]) * t + nx * depth,
                p[1] + (cy - p[1]) * t + ny * depth,
                p[2] + (cz - p[2]) * t + nz * depth,
            ];
            let nv = geom.push_vertex(np);
            let topo_nv = topo.add_vertex();
            debug_assert_eq!(nv, topo_nv);
            parts.clear();
            parts.extend(ring.iter().map(|&o| (o, if o == v { 1.0 - t + toward_center } else { toward_center })));
            carry.vert(nv, &parts);
            inner.push(nv);
        }

        topo.delete_face(f);
        let nf = topo.add_face(&inner);
        carry.face(nf, f);
        new_inner_faces.push(nf);
        for i in 0..k {
            let i_next = (i + 1) % k;
            carry.face(topo.add_face(&[ring[i], ring[i_next], inner[i_next], inner[i]]), f);
        }
    }

    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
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
    crate::bevel::bevel_edges("Bevel Edges", geom, topo, attrs, pbvh, dirty, undo, width, 1, 0.5)
}

/// The edges that a loop cut through `start_edge` crosses, and the quads between them. Each edge comes
/// with its end on the same side of the cut, the one that a cut off the middle is measured from.
pub(crate) fn quad_ring(topo: &HalfEdgeMesh, start_edge: u32) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut ring_edges: Vec<(u32, u32)> = vec![(start_edge, topo.edge_v0[start_edge as usize])];
    let mut ring_faces: Vec<u32> = Vec::new();
    let mut visited_edges: DetHashSet<u32> = DetHashSet::default();
    let mut visited_faces: DetHashSet<u32> = DetHashSet::default();
    visited_edges.insert(start_edge);

    let (sf0, sf1) = topo.edge_incident_faces(start_edge);
    let mut queue = VecDeque::new();
    let start_from = topo.edge_v0[start_edge as usize];
    if sf0 != NONE { queue.push_back((start_edge, start_from, sf0)); }
    if sf1 != NONE { queue.push_back((start_edge, start_from, sf1)); }

    let mut poly = Vec::with_capacity(8);
    while let Some((e_in, from, f)) = queue.pop_front() {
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
                        // Across a quad `[v0, v1, opp_v0, opp_v1]`, `v0` faces `opp_v1`.
                        let opp_from = if v0 == from { opp_v1 } else { opp_v0 };
                        ring_edges.push((opp_e, opp_from));
                        let (nf0, nf1) = topo.edge_incident_faces(opp_e);
                        if nf0 != NONE && !visited_faces.contains(&nf0) {
                            queue.push_back((opp_e, opp_from, nf0));
                        }
                        if nf1 != NONE && !visited_faces.contains(&nf1) {
                            queue.push_back((opp_e, opp_from, nf1));
                        }
                    }
                }
                break;
            }
        }
    }
    (ring_edges, ring_faces)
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

    push_topo_undo("Loop Cut", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    let (ring_edges, ring_faces) = quad_ring(topo, start_edge);
    let mut poly = Vec::with_capacity(8);
    let t = factor.clamp(0.01, 0.99);
    let mut edge_mid: DetHashMap<u32, u32> = det_map_with_capacity(ring_edges.len());
    for &(e, from) in &ring_edges {
        let to = if topo.edge_v0[e as usize] == from { topo.edge_v1[e as usize] } else { topo.edge_v0[e as usize] };
        let p0 = geom.vertex_pos(from);
        let p1 = geom.vertex_pos(to);
        let mp = [
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            p0[2] + (p1[2] - p0[2]) * t,
        ];
        let nv = geom.push_vertex(mp);
        let topo_nv = topo.add_vertex();
        debug_assert_eq!(nv, topo_nv);
        carry.vert_between(nv, from, to, t);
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
        carry.face(topo.add_face(&q0), f);
        carry.face(topo.add_face(&q1), f);
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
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
    push_topo_undo("Delete Faces", geom, Some(topo), attrs, undo);
    let carry = Carry::new(geom, Some(topo), attrs);
    for f in selected {
        topo.delete_face(f);
    }
    attrs.face_select.clear_all();
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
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

    // Flat chained spatial hash with cell size `2 * threshold` (8-cell 2×2×2 probe instead of 27-cell,
    // zero per-bucket Vec allocs, zero SipHash!).
    let inv_cell = 0.5 / threshold;
    let thresh_sq = threshold * threshold;
    let table_len = (n * 2).next_power_of_two().max(64);
    let mask = table_len - 1;
    let mut heads = vec![NONE; table_len];
    let mut next_in_bucket: Vec<u32> = Vec::with_capacity(n);
    let mut remap: Vec<u32> = vec![NONE; n];
    let mut new_px: Vec<f32> = Vec::with_capacity(n);
    let mut new_py: Vec<f32> = Vec::with_capacity(n);
    let mut new_pz: Vec<f32> = Vec::with_capacity(n);
    let mut kept: Vec<u32> = Vec::with_capacity(n);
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
        let sx = px * inv_cell;
        let sy = py * inv_cell;
        let sz = pz * inv_cell;
        let bx = (sx - 0.5).floor() as i32;
        let by = (sy - 0.5).floor() as i32;
        let bz = (sz - 0.5).floor() as i32;

        let mut found = NONE;
        'search: for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let mut cand = heads[cell_slot(bx + dx, by + dy, bz + dz, mask)];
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
            kept.push(v_u32);
            new_px.push(px);
            new_py.push(py);
            new_pz.push(pz);
            let slot = cell_slot(sx.floor() as i32, sy.floor() as i32, sz.floor() as i32, mask);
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

    push_topo_undo("Merge By Distance", geom, Some(topo), attrs, undo);
    let mut carry = Carry::welding(geom, Some(topo), attrs);
    let mut new_geom = GeometryStore::with_capacity(new_px.len(), geom.tri_count());
    for i in 0..new_px.len() {
        new_geom.push_vertex([new_px[i], new_py[i], new_pz[i]]);
    }

    let live_fc = topo.live_face_count();
    let mut face_offsets = Vec::with_capacity(live_fc + 1);
    let mut face_verts = Vec::with_capacity(live_fc * 4);
    let mut faces_from = Vec::with_capacity(live_fc);
    face_offsets.push(0u32);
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
            face_verts.extend_from_slice(&mapped);
            face_offsets.push(face_verts.len() as u32);
            faces_from.push(f);
        }
    }
    let new_topo = HalfEdgeMesh::from_polygons(new_geom.vertex_count(), &face_offsets, &face_verts);
    carry.keep_verts(&kept);
    carry.weld(remap);
    carry.faces_from(faces_from);

    *geom = new_geom;
    *topo = new_topo;
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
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
