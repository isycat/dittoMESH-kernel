//! Extended Edit Mode modeling operators, proportional (soft-selection) editing, normal tools, and topological selections.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use crate::attr::AttributeStore;
use crate::carry::Carry;
use crate::det_hash::DetHashMap;
use crate::dirty::DirtyTracker;
use crate::edit::{self, EditResult, finish_topo_edit};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::sculpt::FalloffCurve;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};
use crate::weight_paint::VertexKdTree;
use crate::zig_ffi::dm_zig_transform_mat4_range;

fn push_undo(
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

/// Slices the mesh cleanly along plane `(plane_origin, plane_normal)` with optional `clear_inner` (negative side),
/// `clear_outer` (positive side), and `fill_cap` (caps the cut cross-section).
#[allow(clippy::too_many_arguments)]
pub fn bisect_plane(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
    clear_inner: bool,
    clear_outer: bool,
    fill_cap: bool,
) -> EditResult {
    let nlen = (plane_normal[0] * plane_normal[0]
        + plane_normal[1] * plane_normal[1]
        + plane_normal[2] * plane_normal[2])
        .sqrt();
    if nlen < 1e-12 || topo.live_face_count() == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Bisect Plane", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    let n = [plane_normal[0] / nlen, plane_normal[1] / nlen, plane_normal[2] / nlen];
    let eps = 1e-5f32;

    let orig_vc = geom.vertex_count();
    // Precompute signed plane distances once per original vertex (parallel on dense meshes).
    let mut vert_dist: Vec<f32> = Vec::with_capacity(orig_vc);
    unsafe { vert_dist.set_len(orig_vc); }
    if orig_vc >= 16_384 {
        let vd_p = vert_dist.as_mut_ptr() as usize;
        let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
        crate::pool::parallel_for(orig_vc, 4096, |s, e| unsafe {
            let dst = vd_p as *mut f32;
            for v in s..e {
                *dst.add(v) = (px[v] - plane_origin[0]) * n[0]
                    + (py[v] - plane_origin[1]) * n[1]
                    + (pz[v] - plane_origin[2]) * n[2];
            }
        });
    } else {
        for v in 0..orig_vc {
            vert_dist[v] = (geom.px[v] - plane_origin[0]) * n[0]
                + (geom.py[v] - plane_origin[1]) * n[1]
                + (geom.pz[v] - plane_origin[2]) * n[2];
        }
    }
    let live_fc = topo.live_face_count();
    let mut cut_verts: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    let mut raw_offsets: Vec<u32> = Vec::with_capacity(live_fc + 65);
    let mut raw_verts: Vec<u32> = Vec::with_capacity(live_fc * 4 + 256);
    let mut raw_sources: Vec<u32> = Vec::with_capacity(live_fc + 64);
    raw_offsets.push(0u32);
    // The edges on the plane of the side that gets the cap: how many faces use each, the direction
    // the last one runs in, and that face, or `NONE` if it lies in the plane as a whole.
    let mut rim: DetHashMap<(u32, u32), (u32, (u32, u32), u32)> = DetHashMap::default();
    let mut ring = Vec::with_capacity(16);
    let mut pos_poly: Vec<u32> = Vec::with_capacity(16);
    let mut neg_poly: Vec<u32> = Vec::with_capacity(16);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        let k = ring.len();
        if k < 3 {
            continue;
        }
        // Fast path: faces strictly on one side of the cut plane need zero edge cuts or cap rim checks.
        let mut all_pos = true;
        let mut all_neg = true;
        for &v in &ring {
            let d = vert_dist[v as usize];
            all_pos &= d > eps;
            all_neg &= d < -eps;
        }
        if all_pos {
            if !clear_outer {
                raw_verts.extend_from_slice(&ring);
                raw_offsets.push(raw_verts.len() as u32);
                raw_sources.push(f);
            }
            continue;
        }
        if all_neg {
            if !clear_inner {
                raw_verts.extend_from_slice(&ring);
                raw_offsets.push(raw_verts.len() as u32);
                raw_sources.push(f);
            }
            continue;
        }
        pos_poly.clear();
        neg_poly.clear();
        let mut in_plane = true;

        for i in 0..k {
            let v0 = ring[i];
            let v1 = ring[(i + 1) % k];
            let d0 = vert_dist[v0 as usize];
            let d1 = vert_dist[v1 as usize];
            in_plane &= d0.abs() <= eps;

            if d0 >= -eps {
                pos_poly.push(v0);
            }
            if d0 <= eps {
                neg_poly.push(v0);
            }
            if (d0 > eps && d1 < -eps) || (d0 < -eps && d1 > eps) {
                let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                let mid_v = *cut_verts.entry(key).or_insert_with(|| {
                    let p0 = geom.vertex_pos(v0);
                    let p1 = geom.vertex_pos(v1);
                    let t = d0 / (d0 - d1);
                    let mp = [
                        p0[0] + (p1[0] - p0[0]) * t,
                        p0[1] + (p1[1] - p0[1]) * t,
                        p0[2] + (p1[2] - p0[2]) * t,
                    ];
                    let nv = geom.push_vertex(mp);
                    carry.vert_between(nv, v0, v1, t);
                    nv
                });
                pos_poly.push(mid_v);
                neg_poly.push(mid_v);
            }
        }

        dedup_ring(&mut pos_poly);
        dedup_ring(&mut neg_poly);

        if fill_cap && !(clear_inner && clear_outer) {
            let side = if clear_outer { &neg_poly } else { &pos_poly };
            for i in 0..if side.len() >= 3 { side.len() } else { 0 } {
                let (v0, v1) = (side[i], side[(i + 1) % side.len()]);
                let on_plane = |v: u32| v as usize >= orig_vc || vert_dist[v as usize].abs() <= eps;
                if on_plane(v0) && on_plane(v1) {
                    let used = rim.entry((v0.min(v1), v0.max(v1))).or_insert((0, (v0, v1), f));
                    used.0 += 1;
                    if in_plane {
                        used.2 = NONE;
                    }
                }
            }
        }
        // A face that lies in the plane is on both sides, but there is only one of it.
        let twice = in_plane && !clear_outer && !clear_inner;
        if pos_poly.len() >= 3 && !clear_outer {
            raw_verts.extend_from_slice(&pos_poly);
            raw_offsets.push(raw_verts.len() as u32);
            raw_sources.push(f);
        }
        if neg_poly.len() >= 3 && !clear_inner && !twice {
            raw_verts.extend_from_slice(&neg_poly);
            raw_offsets.push(raw_verts.len() as u32);
            raw_sources.push(f);
        }
    }

    // The cap runs against the faces that end at the plane, so it faces the cleared side.
    let open: DetHashMap<(u32, u32), u32> =
        rim.into_values().filter(|&(uses, _, f)| uses == 1 && f != NONE).map(|(_, (a, b), f)| ((b, a), f)).collect();
    for cap in crate::edit_b5::stitch_boundary_loops(&open.keys().copied().collect()) {
        if cap.len() >= 3 {
            let beside = open[&(cap[0], cap[1])];
            raw_verts.extend_from_slice(&cap);
            raw_offsets.push(raw_verts.len() as u32);
            raw_sources.push(beside);
        }
    }

    // Compact only vertices referenced by surviving faces in place and build HalfEdgeMesh in bulk parallel.
    let mut remap = vec![NONE; geom.vertex_count()];
    let mut compact_geom = GeometryStore::with_capacity(geom.vertex_count(), raw_sources.len() * 2);
    let mut kept = Vec::with_capacity(geom.vertex_count());
    for v in &mut raw_verts {
        let vi = *v as usize;
        if remap[vi] == NONE {
            remap[vi] = compact_geom.push_vertex(geom.vertex_pos(*v));
            kept.push(*v);
        }
        *v = remap[vi];
    }
    let compact_topo = HalfEdgeMesh::from_polygons(compact_geom.vertex_count(), &raw_offsets, &raw_verts);
    carry.keep_verts(&kept);
    carry.faces_from(raw_sources);
    *geom = compact_geom;
    *topo = compact_topo;
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Solidifies (shells) the mesh by extruding a thickness copy along vertex normals and stitching all open rims.
pub fn solidify(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    thickness: f32,
    offset: f32,
) -> EditResult {
    if topo.live_face_count() == 0 || thickness.abs() < 1e-6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Solidify", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    geom.recompute_normals_full();

    let orig_vc = geom.vertex_count();
    let shift_a = thickness * (offset - 1.0) * 0.5;
    let shift_b = thickness * (offset + 1.0) * 0.5;

    geom.px.reserve(orig_vc);
    geom.py.reserve(orig_vc);
    geom.pz.reserve(orig_vc);
    geom.nx.reserve(orig_vc);
    geom.ny.reserve(orig_vc);
    geom.nz.reserve(orig_vc);
    let mut inner_map = vec![NONE; orig_vc];
    for v in 0..orig_vc {
        let p = geom.vertex_pos(v as u32);
        let n = geom.vertex_normal(v as u32);
        geom.set_vertex_pos(
            v as u32,
            [p[0] + n[0] * shift_b, p[1] + n[1] * shift_b, p[2] + n[2] * shift_b],
        );
        let nv = geom.push_vertex([
            p[0] + n[0] * shift_a,
            p[1] + n[1] * shift_a,
            p[2] + n[2] * shift_a,
        ]);
        carry.vert(nv, &[(v as u32, 1.0)]);
        inner_map[v] = nv;
    }

    // Walk face half-edges directly (`O(1)` boundary check via `he_edge`) and build the whole
    // solidified shell (outer + reversed inner + rim quads) in one parallel `from_polygons` pass.
    let live_fc = topo.live_face_count();
    let mut face_offsets = Vec::with_capacity(live_fc * 2 + 64);
    let mut face_verts = Vec::with_capacity(live_fc * 8 + 256);
    let mut face_sources = Vec::with_capacity(live_fc * 2 + 64);
    face_offsets.push(0u32);
    let mut boundary_edges: Vec<(u32, u32, u32)> = Vec::new();
    let mut ring = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        ring.clear();
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        let mut h = start;
        let mut guard = 0usize;
        loop {
            let hu = h as usize;
            let v0 = topo.he_origin[hu];
            let next_h = topo.he_next[hu];
            let v1 = topo.he_origin[next_h as usize];
            ring.push(v0);
            let eid = topo.he_edge[hu];
            if eid != NONE && topo.edge_radial_count(eid) == 1 {
                boundary_edges.push((v0, v1, f));
            }
            h = next_h;
            guard += 1;
            if h == start || h == NONE || guard > 1024 {
                break;
            }
        }
        if ring.len() < 3 {
            continue;
        }
        // Outer shell face
        face_verts.extend_from_slice(&ring);
        face_offsets.push(face_verts.len() as u32);
        face_sources.push(f);
        // Reversed inner shell face
        for &v in ring.iter().rev() {
            face_verts.push(inner_map[v as usize]);
        }
        face_offsets.push(face_verts.len() as u32);
        face_sources.push(f);
    }

    // Stitch boundary rims with clean quads.
    for (v0, v1, f) in boundary_edges {
        let iv0 = inner_map[v0 as usize];
        let iv1 = inner_map[v1 as usize];
        let rim = if thickness > 0.0 { [v1, v0, iv0, iv1] } else { [v0, v1, iv1, iv0] };
        face_verts.extend_from_slice(&rim);
        face_offsets.push(face_verts.len() as u32);
        face_sources.push(f);
    }

    *topo = HalfEdgeMesh::from_polygons(geom.vertex_count(), &face_offsets, &face_verts);
    carry.faces_from(face_sources);
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Mirrors the mesh across axis `0=X, 1=Y, 2=Z`, optionally bisecting the negative side first and welding seam vertices.
pub fn mirror_mesh(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    axis: u32,
    bisect_first: bool,
    weld_threshold: f32,
) -> EditResult {
    let ax = (axis as usize).min(2);
    push_undo("Mirror Mesh", geom, Some(topo), attrs, undo);

    if bisect_first {
        // Snap near-seam vertices onto the mirror plane before bisecting so edges crossing near zero
        // do not produce micro-sliver duplicate seam vertices.
        for v in 0..geom.vertex_count() {
            let mut p = geom.vertex_pos(v as u32);
            if p[ax].abs() <= weld_threshold {
                p[ax] = 0.0;
                geom.set_vertex_pos(v as u32, p);
            }
        }
        let mut normal = [0.0f32; 3];
        normal[ax] = 1.0;
        bisect_plane(geom, topo, attrs, pbvh, dirty, None, [0.0; 3], normal, true, false, false);
    }

    let mut carry = Carry::new(geom, Some(topo), attrs);
    let orig_vc = geom.vertex_count();
    let extra_vc = (0..orig_vc).filter(|&v| geom.vertex_pos(v as u32)[ax].abs() > weld_threshold).count();
    geom.px.reserve(extra_vc);
    geom.py.reserve(extra_vc);
    geom.pz.reserve(extra_vc);
    geom.nx.reserve(extra_vc);
    geom.ny.reserve(extra_vc);
    geom.nz.reserve(extra_vc);
    let mut mirror_map = vec![NONE; orig_vc];
    for v in 0..orig_vc {
        let mut p = geom.vertex_pos(v as u32);
        if p[ax].abs() <= weld_threshold {
            p[ax] = 0.0;
            geom.set_vertex_pos(v as u32, p);
            mirror_map[v] = v as u32;
        } else {
            p[ax] = -p[ax];
            let nv = geom.push_vertex(p);
            carry.vert(nv, &[(v as u32, 1.0)]);
            mirror_map[v] = nv;
        }
    }

    let live_fc = topo.live_face_count();
    let mut face_offsets = Vec::with_capacity(live_fc * 2 + 1);
    let mut face_verts = Vec::with_capacity(live_fc * 8);
    let mut face_sources = Vec::with_capacity(live_fc * 2);
    face_offsets.push(0u32);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        face_verts.extend_from_slice(&ring);
        face_offsets.push(face_verts.len() as u32);
        face_sources.push(f);

        if !ring.iter().all(|&v| mirror_map[v as usize] == v) {
            // Flip winding on mirrored side so normals stay outward!
            for &v in ring.iter().rev() {
                face_verts.push(mirror_map[v as usize]);
            }
            face_offsets.push(face_verts.len() as u32);
            face_sources.push(f);
        }
    }

    *topo = HalfEdgeMesh::from_polygons(geom.vertex_count(), &face_offsets, &face_verts);
    carry.faces_from(face_sources);
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// A face on the edge from `a` to `b`, or [`NONE`].
fn face_beside(topo: &HalfEdgeMesh, a: u32, b: u32) -> u32 {
    topo.find_edge(a, b).map_or(NONE, |e| topo.edge_incident_faces(e).0)
}

/// Bridges two ordered vertex loops (`loop_a`, `loop_b`) of equal length with `segments` intermediate quad rings,
/// automatically finding the minimum-twist cyclic rotation & orientation alignment!
pub fn bridge_edge_loops(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    loop_a: &[u32],
    loop_b: &[u32],
    segments: u32,
) -> EditResult {
    let k = loop_a.len();
    if k < 3 || loop_b.len() != k {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Bridge Edge Loops", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    // Find optimal cyclic shift & direction on `loop_b` minimizing total squared bridge edge length.
    let pos_a: Vec<[f32; 3]> = loop_a.iter().map(|&v| geom.vertex_pos(v)).collect();
    let pos_b: Vec<[f32; 3]> = loop_b.iter().map(|&v| geom.vertex_pos(v)).collect();
    let mut best_cost = f32::INFINITY;
    let mut best_shift = 0usize;
    let mut best_rev = false;
    for rev in [false, true] {
        for shift in 0..k {
            let mut cost = 0.0f32;
            for i in 0..k {
                let b_idx = if rev { (k + shift - i) % k } else { (i + shift) % k };
                let pa = pos_a[i];
                let pb = pos_b[b_idx];
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                cost += dx * dx + dy * dy + dz * dz;
                if cost >= best_cost {
                    break;
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_shift = shift;
                best_rev = rev;
            }
        }
    }

    let aligned_b: Vec<u32> = (0..k)
        .map(|i| {
            let idx = if best_rev { (k + best_shift - i) % k } else { (i + best_shift) % k };
            loop_b[idx]
        })
        .collect();

    let segs = segments.max(1) as usize;
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(segs + 1);
    rings.push(loop_a.to_vec());
    for s in 1..segs {
        let t = s as f32 / segs as f32;
        let mut mid_ring = Vec::with_capacity(k);
        for i in 0..k {
            let pa = geom.vertex_pos(loop_a[i]);
            let pb = geom.vertex_pos(aligned_b[i]);
            let nv = geom.push_vertex([
                pa[0] + (pb[0] - pa[0]) * t,
                pa[1] + (pb[1] - pa[1]) * t,
                pa[2] + (pb[2] - pa[2]) * t,
            ]);
            let _ = topo.add_vertex();
            carry.vert_between(nv, loop_a[i], aligned_b[i], t);
            mid_ring.push(nv);
        }
        rings.push(mid_ring);
    }
    rings.push(aligned_b);

    let beside: Vec<u32> = (0..k).map(|i| face_beside(topo, loop_a[i], loop_a[(i + 1) % k])).collect();
    for s in 0..segs {
        let r0 = &rings[s];
        let r1 = &rings[s + 1];
        for i in 0..k {
            let ni = (i + 1) % k;
            carry.face(topo.add_face(&[r0[i], r0[ni], r1[ni], r1[i]]), beside[i]);
        }
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Automatically extracts two disjoint edge loops from `attrs.edge_select` (or open boundary loops
/// when no edges are selected) and bridges them with `segments` quad rings!
pub fn bridge_selected_edge_loops(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    segments: u32,
) -> EditResult {
    let mut candidate_edges: Vec<u32> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| (e as usize) < topo.edge_alive.len() && topo.edge_alive.get(e as usize))
        .collect();
    if candidate_edges.is_empty() {
        candidate_edges = topo
            .edge_alive
            .iter_ones()
            .filter(|&e| topo.edge_radial_count(e) == 1)
            .collect();
    }
    if candidate_edges.len() < 6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    let vc = topo.vert_count.max(geom.vertex_count());
    let mut deg = vec![0u32; vc + 1];
    for &e in &candidate_edges {
        let a = topo.edge_v0[e as usize] as usize;
        let b = topo.edge_v1[e as usize] as usize;
        if a < vc && b < vc {
            deg[a + 1] += 1;
            deg[b + 1] += 1;
        }
    }
    for i in 1..=vc {
        deg[i] += deg[i - 1];
    }
    let total_adj = deg[vc] as usize;
    let mut cur_off = deg[..vc].to_vec();
    let mut adj_flat: Vec<u32> = Vec::with_capacity(total_adj);
    let adj_ptr = adj_flat.as_mut_ptr();
    for &e in &candidate_edges {
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        if (a as usize) < vc && (b as usize) < vc {
            let pa = cur_off[a as usize] as usize;
            cur_off[a as usize] = (pa + 1) as u32;
            let pb = cur_off[b as usize] as usize;
            cur_off[b as usize] = (pb + 1) as u32;
            unsafe {
                adj_ptr.add(pa).write(b);
                adj_ptr.add(pb).write(a);
            }
        }
    }
    unsafe {
        adj_flat.set_len(total_adj);
    }

    let mut visited = crate::bitset::BitSet::new(vc);
    let mut loops: Vec<Vec<u32>> = Vec::new();
    for start_u in 0..vc {
        if deg[start_u] == deg[start_u + 1] || visited.get(start_u) {
            continue;
        }
        let start = start_u as u32;
        let mut chain = vec![start];
        visited.set(start_u, true);
        let mut prev = NONE;
        let mut cur = start;
        loop {
            let nbs = &adj_flat[deg[cur as usize] as usize..deg[cur as usize + 1] as usize];
            let next = nbs.iter().copied().find(|&nb| nb != prev && !visited.get(nb as usize));
            let Some(nx) = next else { break };
            visited.set(nx as usize, true);
            chain.push(nx);
            prev = cur;
            cur = nx;
        }
        if chain.len() >= 3 {
            loops.push(chain);
        }
    }

    if loops.len() < 2 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    let mut pair: Option<(usize, usize)> = None;
    for i in 0..loops.len() {
        for j in (i + 1)..loops.len() {
            if loops[i].len() == loops[j].len() {
                pair = Some((i, j));
                break;
            }
        }
        if pair.is_some() {
            break;
        }
    }
    let (ia, ib) = pair.unwrap_or((0, 1));
    if loops[ia].len() == loops[ib].len() {
        return bridge_edge_loops(geom, topo, attrs, pbvh, dirty, undo, &loops[ia], &loops[ib], segments);
    }

    push_undo("Bridge Edge Loops", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let (la, lb) = if loops[ia].len() >= loops[ib].len() {
        (&loops[ia], &loops[ib])
    } else {
        (&loops[ib], &loops[ia])
    };
    let ka = la.len();
    let kb = lb.len();
    let mut best_b = 0usize;
    let mut best_d = f32::INFINITY;
    let pa0 = geom.vertex_pos(la[0]);
    for (j, &vb) in lb.iter().enumerate() {
        let pb = geom.vertex_pos(vb);
        let d = (pa0[0] - pb[0]).powi(2) + (pa0[1] - pb[1]).powi(2) + (pa0[2] - pb[2]).powi(2);
        if d < best_d {
            best_d = d;
            best_b = j;
        }
    }
    let mut prev_j = 0usize;
    for i in 0..ka {
        let ni = (i + 1) % ka;
        let next_j = ((i + 1) * kb / ka) % kb;
        let b0 = lb[(best_b + prev_j) % kb];
        let b1 = lb[(best_b + next_j) % kb];
        let beside = face_beside(topo, la[i], la[ni]);
        let nf = if b0 == b1 { topo.add_face(&[la[i], la[ni], b0]) } else { topo.add_face(&[la[i], la[ni], b1, b0]) };
        carry.face(nf, beside);
        prev_j = next_j;
    }
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Converts coplanar adjacent triangle pairs into clean quads (`max_angle_rad` = max dihedral normal angle).
pub fn tris_to_quads(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    max_angle_rad: f32,
) -> EditResult {
    push_undo("Tris to Quads", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let (_, _, _, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let cos_limit = max_angle_rad.cos();

    // Score every interior edge separating two triangles by coplanarity.
    let mut candidates: Vec<(f32, u32, u32, u32)> = Vec::new();
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) != 2 {
            continue;
        }
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 == NONE || f1 == NONE {
            continue;
        }
        if topo.face_vert_count[f0 as usize] != 3 || topo.face_vert_count[f1 as usize] != 3 {
            continue;
        }
        let dot = fnx[f0 as usize] * fnx[f1 as usize]
            + fny[f0 as usize] * fny[f1 as usize]
            + fnz[f0 as usize] * fnz[f1 as usize];
        if dot >= cos_limit {
            // Prefer merging across the longest shared edge (quad diagonal) + highest coplanarity!
            let p0 = geom.vertex_pos(topo.edge_v0[e as usize]);
            let p1 = geom.vertex_pos(topo.edge_v1[e as usize]);
            let edge_len = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
            let score = dot * 10.0 + edge_len;
            candidates.push((score, e, f0, f1));
        }
    }
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let old_face_smooth: Option<Vec<u32>> = attrs
        .get_u32(crate::attr::AttrDomain::Face, "face_smooth")
        .map(|s| s.to_vec());
    let mut consumed = crate::bitset::BitSet::new(topo.face_alive.len());
    let mut r0 = Vec::with_capacity(4);
    let mut r1 = Vec::with_capacity(4);
    let mut quads_to_add: Vec<([u32; 4], u32, [u32; 2])> = Vec::new();
    let mut faces_to_delete: Vec<u32> = Vec::new();

    for (_, e, f0, f1) in candidates {
        if consumed.get(f0 as usize) || consumed.get(f1 as usize) {
            continue;
        }
        let v0 = topo.edge_v0[e as usize];
        let v1 = topo.edge_v1[e as usize];
        topo.face_vertices(f0, &mut r0);
        topo.face_vertices(f1, &mut r1);
        let Some(opp0) = r0.iter().copied().find(|&v| v != v0 && v != v1) else { continue };
        let Some(opp1) = r1.iter().copied().find(|&v| v != v0 && v != v1) else { continue };

        // Preserve f0's winding order across the merged diagonal.
        let mut forward = false;
        for i in 0..3 {
            if r0[i] == v0 && r0[(i + 1) % 3] == v1 {
                forward = true;
                break;
            }
        }
        let quad = if forward {
            [opp0, v0, opp1, v1]
        } else {
            [opp0, v1, opp1, v0]
        };
        let smooth_val = old_face_smooth
            .as_ref()
            .map(|fs| {
                let s0 = fs.get(f0 as usize).copied().unwrap_or(1);
                let s1 = fs.get(f1 as usize).copied().unwrap_or(1);
                if s0 != 0 || s1 != 0 { 1u32 } else { 0u32 }
            })
            .unwrap_or(1u32);
        consumed.set(f0 as usize, true);
        consumed.set(f1 as usize, true);
        faces_to_delete.push(f0);
        faces_to_delete.push(f1);
        quads_to_add.push((quad, smooth_val, [f0, f1]));
    }

    for f in faces_to_delete {
        topo.delete_face(f);
    }
    let mut added_smooth: Vec<(u32, u32)> = Vec::with_capacity(quads_to_add.len());
    for (q, smooth_val, from) in quads_to_add {
        let nf = topo.add_face(&q);
        carry.face_joining(nf, &from);
        added_smooth.push((nf, smooth_val));
    }

    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
    if old_face_smooth.is_some()
        && let Some(crate::attr::AttrColumn::U32(smooth)) = attrs.get_mut(crate::attr::AttrDomain::Face, "face_smooth")
    {
        for (nf, value) in added_smooth {
            smooth[nf as usize] = value;
        }
    }
    res
}

/// Pokes all selected faces by splitting each face into triangles around its centroid + optional normal offset.
pub fn poke_selected_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    offset: f32,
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
    push_undo("Poke Faces", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut ring = Vec::with_capacity(16);

    for f in selected {
        topo.face_vertices(f, &mut ring);
        let k = ring.len();
        if k < 3 {
            continue;
        }
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        let mut sz = 0.0f32;
        let mut nx = 0.0f32;
        let mut ny = 0.0f32;
        let mut nz = 0.0f32;
        for i in 0..k {
            let v0 = ring[i] as usize;
            let x0 = geom.px[v0];
            let y0 = geom.py[v0];
            let z0 = geom.pz[v0];
            sx += x0;
            sy += y0;
            sz += z0;
            if offset != 0.0 {
                let v1 = ring[if i + 1 < k { i + 1 } else { 0 }] as usize;
                let x1 = geom.px[v1];
                let y1 = geom.py[v1];
                let z1 = geom.pz[v1];
                nx += (y0 - y1) * (z0 + z1);
                ny += (z0 - z1) * (x0 + x1);
                nz += (x0 - x1) * (y0 + y1);
            }
        }
        let inv_k = 1.0 / k as f32;
        let (cx, cy, cz) = (sx * inv_k, sy * inv_k, sz * inv_k);
        let center_pos = if offset != 0.0 {
            let len_sq = nx * nx + ny * ny + nz * nz;
            let (unx, uny, unz) = if len_sq > 1e-20 {
                let inv_len = 1.0 / len_sq.sqrt();
                (nx * inv_len, ny * inv_len, nz * inv_len)
            } else {
                (0.0, 1.0, 0.0)
            };
            [cx + unx * offset, cy + uny * offset, cz + unz * offset]
        } else {
            [cx, cy, cz]
        };
        let center_v = geom.push_vertex(center_pos);
        let _ = topo.add_vertex();
        carry.vert_amid(center_v, &ring);
        topo.delete_face(f);
        for i in 0..k {
            carry.face(topo.add_face(&[ring[i], ring[(i + 1) % k], center_v]), f);
        }
    }
    attrs.face_select.clear_all();
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Flips face winding of all selected faces (or all faces if none selected) and recomputes normals.
pub fn flip_normals(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    push_undo("Flip Normals", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let some = attrs.face_select.iter_ones().any(|f| topo.face_alive.get(f as usize));
    let live_fc = topo.live_face_count();
    let mut face_offsets = Vec::with_capacity(live_fc + 1);
    let mut face_verts = Vec::with_capacity(live_fc * 4);
    let mut from = Vec::with_capacity(live_fc);
    face_offsets.push(0u32);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if !some || attrs.face_select.get(f as usize) {
            ring.reverse();
        }
        face_verts.extend_from_slice(&ring);
        face_offsets.push(face_verts.len() as u32);
        from.push(f);
    }
    let flipped = HalfEdgeMesh::from_polygons(geom.vertex_count(), &face_offsets, &face_verts);
    carry.faces_from(from);
    *topo = flipped;
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Unifies winding across connected face shells via BFS and ensures outward orientation via signed volume!
pub fn recalculate_normals_outside(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let face_slots = topo.face_alive.len();
    let live_fc = topo.live_face_count();
    let mut visited = crate::bitset::BitSet::new(face_slots);
    let mut flipped = vec![false; face_slots];
    let mut queue = VecDeque::with_capacity(live_fc.min(4096));
    let mut comp_faces = Vec::with_capacity(live_fc.min(4096));
    let mut ring = Vec::with_capacity(8);
    let mut any_flipped = false;

    for seed in topo.face_alive.iter_ones() {
        if visited.get(seed as usize) {
            continue;
        }
        visited.set(seed as usize, true);
        comp_faces.clear();
        comp_faces.push(seed);
        queue.clear();
        queue.push_back(seed);

        while let Some(f) = queue.pop_front() {
            let f_flip = flipped[f as usize];
            let start = topo.face_first_he[f as usize];
            if start == NONE {
                continue;
            }
            let mut he = start;
            let mut guard = 0usize;
            loop {
                let twin = topo.he_radial_next[he as usize];
                if twin != he && twin != NONE {
                    let nb = topo.he_face[twin as usize];
                    if nb != NONE && topo.face_alive.get(nb as usize) && !visited.get(nb as usize) {
                        visited.set(nb as usize, true);
                        // Consistent manifold orientation requires radial twin to run in opposite direction.
                        let same_dir = topo.he_origin[twin as usize] == topo.he_origin[he as usize];
                        flipped[nb as usize] = f_flip ^ same_dir;
                        comp_faces.push(nb);
                        queue.push_back(nb);
                    }
                }
                he = topo.he_next[he as usize];
                guard += 1;
                if he == start || he == NONE || guard > 65536 {
                    break;
                }
            }
        }

        // Compute signed volume of this connected shell; invert shell flips if volume < 0.
        let mut signed_vol6 = 0.0f64;
        for &f in &comp_faces {
            topo.face_vertices(f, &mut ring);
            if ring.len() < 3 {
                continue;
            }
            let p0 = geom.vertex_pos(ring[0]);
            let mut face_vol = 0.0f64;
            for i in 1..(ring.len() - 1) {
                let p1 = geom.vertex_pos(ring[i]);
                let p2 = geom.vertex_pos(ring[i + 1]);
                face_vol += (p0[0] as f64) * ((p1[1] as f64) * (p2[2] as f64) - (p1[2] as f64) * (p2[1] as f64))
                    + (p0[1] as f64) * ((p1[2] as f64) * (p2[0] as f64) - (p1[0] as f64) * (p2[2] as f64))
                    + (p0[2] as f64) * ((p1[0] as f64) * (p2[1] as f64) - (p1[1] as f64) * (p2[0] as f64));
            }
            if flipped[f as usize] {
                signed_vol6 -= face_vol;
            } else {
                signed_vol6 += face_vol;
            }
        }
        let invert_shell = signed_vol6 < 0.0;
        for &f in &comp_faces {
            if invert_shell {
                flipped[f as usize] = !flipped[f as usize];
            }
            any_flipped |= flipped[f as usize];
        }
    }

    if !any_flipped {
        geom.recompute_normals_full();
        dirty.mark_all_dirty(geom.vertex_count() as u32);
        return EditResult::of(geom, topo);
    }

    push_undo("Recalculate Normals Outside", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut face_offsets: Vec<u32> = Vec::with_capacity(live_fc + 1);
    let mut face_verts: Vec<u32> = Vec::with_capacity(live_fc * 4);
    let mut from: Vec<u32> = Vec::with_capacity(live_fc);
    face_offsets.push(0);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if flipped[f as usize] {
            ring.reverse();
        }
        face_verts.extend_from_slice(&ring);
        face_offsets.push(face_verts.len() as u32);
        from.push(f);
    }
    let new_topo = HalfEdgeMesh::from_polygons(geom.vertex_count(), &face_offsets, &face_verts);
    carry.faces_from(from);
    *topo = new_topo;
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Applies a 4x4 column-major transform matrix to selected vertices in true O(touched)
/// (or the entire mesh via Zig 8-wide SIMD if none selected), with O(touched) delta undo!
pub fn transform_selected_mat4(
    geom: &mut GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    mat4: &[f32; 16],
) -> u32 {
    if !mat4.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let selected = edit::collect_selected_vertices(geom.vertex_count(), topo, attrs);
    if selected.is_empty() {
        push_undo("Transform", geom, topo, attrs, undo);
        let n = geom.vertex_count();
        if n > 0 {
            unsafe {
                dm_zig_transform_mat4_range(
                    geom.px.as_mut_ptr(),
                    geom.py.as_mut_ptr(),
                    geom.pz.as_mut_ptr(),
                    n,
                    mat4.as_ptr(),
                );
            }
        }
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_positions_all_dirty(n as u32);
        return n as u32;
    }
    if let Some(u) = undo {
        let positions: Vec<[f32; 3]> = selected
            .iter()
            .map(|&v| {
                let i = v as usize;
                [geom.px[i], geom.py[i], geom.pz[i]]
            })
            .collect();
        u.push(UndoEntry::VertexPositionsDelta {
            label: "Transform",
            verts: selected.clone(),
            positions,
        });
    }
    for &v in &selected {
        let i = v as usize;
        let x = geom.px[i];
        let y = geom.py[i];
        let z = geom.pz[i];
        geom.px[i] = mat4[0] * x + mat4[4] * y + mat4[8] * z + mat4[12];
        geom.py[i] = mat4[1] * x + mat4[5] * y + mat4[9] * z + mat4[13];
        geom.pz[i] = mat4[2] * x + mat4[6] * y + mat4[10] * z + mat4[14];
    }
    pbvh.invalidate();
    geom.update_touched_vertices_local(&selected, dirty);
    selected.len() as u32
}

/// Proportional Editing (Soft Selection) translate with Spatial-Hash O(S + N_local) Euclidean
/// or Dijkstra Geodesic/Connected falloff + O(touched) normal/GPU/undo updates!
#[allow(clippy::too_many_arguments)]
pub fn proportional_translate(
    geom: &mut GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    delta: [f32; 3],
    radius: f32,
    falloff: FalloffCurve,
    connected_only: bool,
) -> u32 {
    if !radius.is_finite() || radius <= 1e-6 || !delta.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let selected = edit::collect_selected_vertices(geom.vertex_count(), topo, attrs);
    if selected.is_empty() {
        return 0;
    }
    let vc = geom.vertex_count();
    let mut touched_verts: Vec<u32> = Vec::new();
    let mut touched_weights: Vec<f32> = Vec::new();

    if connected_only {
        geom.ensure_adjacency();
        let mut dist = vec![f32::INFINITY; vc];
        let mut touched: Vec<u32> = Vec::with_capacity(selected.len() * 4);
        let mut heap: BinaryHeap<DistNode> = BinaryHeap::with_capacity(selected.len() * 4);
        for &v in &selected {
            let vu = v as usize;
            if vu < vc && dist[vu] == f32::INFINITY {
                dist[vu] = 0.0;
                touched.push(v);
                heap.push(DistNode { dist: 0.0, v });
            }
        }
        while let Some(DistNode { dist: d, v }) = heap.pop() {
            if d > dist[v as usize] || d >= radius {
                continue;
            }
            let pv = geom.vertex_pos(v);
            for &nb in geom.adjacency.neighbors_of(v) {
                let nbu = nb as usize;
                let pn = geom.vertex_pos(nb);
                let dx = pn[0] - pv[0];
                let dy = pn[1] - pv[1];
                let dz = pn[2] - pv[2];
                let nd = d + (dx * dx + dy * dy + dz * dz).sqrt();
                if nd < radius && nd < dist[nbu] {
                    if dist[nbu] == f32::INFINITY {
                        touched.push(nb);
                    }
                    dist[nbu] = nd;
                    heap.push(DistNode { dist: nd, v: nb });
                }
            }
        }
        for v in touched {
            let d = dist[v as usize];
            if d < radius {
                let w = eval_falloff(d / radius, falloff);
                if w > 0.0 {
                    touched_verts.push(v);
                    touched_weights.push(w);
                }
            }
        }
    } else {
        // 16-Core O(V log S) KD-tree proportional falloff (immune to O(V*S) cell clumping at large radius) + AABB cull.
        let inv_r = 1.0 / radius;
        let r2 = radius * radius;
        let mut smin = [f32::INFINITY; 3];
        let mut smax = [f32::NEG_INFINITY; 3];
        let mut is_sel = crate::bitset::BitSet::new(vc);
        let mut sel_items: Vec<([f32; 3], u32)> = Vec::with_capacity(selected.len());
        for &v in &selected {
            let p = geom.vertex_pos(v);
            for k in 0..3 {
                smin[k] = smin[k].min(p[k]);
                smax[k] = smax[k].max(p[k]);
            }
            if (v as usize) < vc {
                is_sel.set(v as usize, true);
            }
            sel_items.push((p, v));
        }
        let tree = VertexKdTree::from_points(sel_items);
        let bmin = [smin[0] - radius, smin[1] - radius, smin[2] - radius];
        let bmax = [smax[0] + radius, smax[1] + radius, smax[2] + radius];
        let zero_w = eval_falloff(0.0, falloff);
        let mut weights = vec![0.0f32; vc];
        let w_ptr = weights.as_mut_ptr() as usize;
        let px_s = &geom.px;
        let py_s = &geom.py;
        let pz_s = &geom.pz;
        let sel_ref = &is_sel;
        crate::pool::parallel_for(vc, 2048, |start, end| {
            let dst = w_ptr as *mut f32;
            for v in start..end {
                if sel_ref.get(v) {
                    if zero_w > 0.0 {
                        unsafe { *dst.add(v) = zero_w; }
                    }
                    continue;
                }
                let px = px_s[v];
                let py = py_s[v];
                let pz = pz_s[v];
                if px < bmin[0] || px > bmax[0] || py < bmin[1] || py > bmax[1] || pz < bmin[2] || pz > bmax[2] {
                    continue;
                }
                if let Some((_, min_d2)) = tree.nearest_filtered([px, py, pz], r2, |_| true) {
                    let w = eval_falloff(min_d2.sqrt() * inv_r, falloff);
                    if w > 0.0 {
                        unsafe { *dst.add(v) = w; }
                    }
                }
            }
        });
        for (v, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                touched_verts.push(v as u32);
                touched_weights.push(w);
            }
        }
    }

    if touched_verts.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        let positions: Vec<[f32; 3]> = touched_verts
            .iter()
            .map(|&v| {
                let i = v as usize;
                [geom.px[i], geom.py[i], geom.pz[i]]
            })
            .collect();
        u.push(UndoEntry::VertexPositionsDelta {
            label: "Proportional Translate",
            verts: touched_verts.clone(),
            positions,
        });
    }
    for (&v, &w) in touched_verts.iter().zip(touched_weights.iter()) {
        let i = v as usize;
        geom.px[i] += delta[0] * w;
        geom.py[i] += delta[1] * w;
        geom.pz[i] += delta[2] * w;
    }

    pbvh.invalidate();
    geom.update_touched_vertices_local(&touched_verts, dirty);
    touched_verts.len() as u32
}

/// Topological Selection Tools: Grow (Select More) and Shrink (Select Less) vertex selections.
pub fn select_more_vertices(geom: &mut GeometryStore, attrs: &mut AttributeStore) -> u32 {
    geom.ensure_adjacency();
    let cur: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let mut added = 0u32;
    for v in cur {
        for &nb in geom.adjacency.neighbors_of(v) {
            if !attrs.vert_select.get(nb as usize) {
                attrs.vert_select.set(nb as usize, true);
                added += 1;
            }
        }
    }
    added
}

pub fn select_less_vertices(geom: &mut GeometryStore, attrs: &mut AttributeStore) -> u32 {
    geom.ensure_adjacency();
    let cur: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let mut to_deselect = Vec::new();
    for v in cur {
        if geom.adjacency.neighbors_of(v).iter().any(|&nb| !attrs.vert_select.get(nb as usize)) {
            to_deselect.push(v);
        }
    }
    for v in &to_deselect {
        attrs.vert_select.set(*v as usize, false);
    }
    to_deselect.len() as u32
}

/// Dijkstra geodesic shortest edge path between `start_vert` and `end_vert`, selecting all vertices on the path.
pub fn select_shortest_path(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    start_vert: u32,
    end_vert: u32,
) -> Vec<u32> {
    let vc = geom.vertex_count();
    if (start_vert as usize) >= vc || (end_vert as usize) >= vc {
        return Vec::new();
    }
    geom.ensure_adjacency();
    let end_p = geom.vertex_pos(end_vert);
    let heuristic = |p: [f32; 3]| -> f32 {
        let dx = p[0] - end_p[0];
        let dy = p[1] - end_p[1];
        let dz = p[2] - end_p[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let mut dist = vec![f32::INFINITY; vc];
    let mut prev = vec![NONE; vc];
    let mut heap = BinaryHeap::new();
    dist[start_vert as usize] = 0.0;
    heap.push(DistNode { dist: heuristic(geom.vertex_pos(start_vert)), v: start_vert });

    while let Some(DistNode { dist: f_score, v }) = heap.pop() {
        if v == end_vert {
            break;
        }
        let g = dist[v as usize];
        let pv = geom.vertex_pos(v);
        if f_score > g + heuristic(pv) + 1e-5 {
            continue;
        }
        for &nb in geom.adjacency.neighbors_of(v) {
            let pn = geom.vertex_pos(nb);
            let w = ((pn[0] - pv[0]).powi(2) + (pn[1] - pv[1]).powi(2) + (pn[2] - pv[2]).powi(2)).sqrt();
            let nd = g + w;
            if nd < dist[nb as usize] {
                dist[nb as usize] = nd;
                prev[nb as usize] = v;
                heap.push(DistNode { dist: nd + heuristic(pn), v: nb });
            }
        }
    }

    if !dist[end_vert as usize].is_finite() {
        return Vec::new();
    }
    let mut path = Vec::new();
    let mut cur = end_vert;
    while cur != NONE {
        path.push(cur);
        attrs.vert_select.set(cur as usize, true);
        if cur == start_vert {
            break;
        }
        cur = prev[cur as usize];
    }
    path.reverse();
    path
}

/// Selects all open boundary edges (`radial_count == 1`).
pub fn select_boundary_edges(topo: &HalfEdgeMesh, attrs: &mut AttributeStore) -> u32 {
    let mut count = 0u32;
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) == 1 {
            attrs.edge_select.set(e as usize, true);
            count += 1;
        }
    }
    count
}

/// Selects all non-manifold edges (`radial_count != 2`).
pub fn select_non_manifold_edges(topo: &HalfEdgeMesh, attrs: &mut AttributeStore) -> u32 {
    let mut count = 0u32;
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) != 2 {
            attrs.edge_select.set(e as usize, true);
            count += 1;
        }
    }
    count
}

/// Marks edges whose dihedral angle exceeds `angle_rad` as sharp (`attrs.edge_sharp`).
pub fn mark_sharp_by_angle(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_rad: f32) -> u32 {
    let (_, _, _, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let cos_thresh = angle_rad.cos();
    attrs.edge_sharp.clear_all();
    let mut marked = 0u32;
    for e in topo.edge_alive.iter_ones() {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 != NONE && f1 != NONE {
            let dot = fnx[f0 as usize] * fnx[f1 as usize]
                + fny[f0 as usize] * fny[f1 as usize]
                + fnz[f0 as usize] * fnz[f1 as usize];
            if dot < cos_thresh {
                attrs.edge_sharp.set(e as usize, true);
                marked += 1;
            }
        }
    }
    marked
}

/// Linked-flat / coplanar face selection flood fill from `seed_face` within `max_angle_rad`.
pub fn select_coplanar_faces(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    seed_face: u32,
    max_angle_rad: f32,
) -> u32 {
    let seed_face = if (seed_face as usize) < topo.face_alive.len() && topo.face_alive.get(seed_face as usize) {
        seed_face
    } else if let Some(sel_f) = attrs.face_select.iter_ones().find(|&f| (f as usize) < topo.face_alive.len() && topo.face_alive.get(f as usize)) {
        sel_f
    } else if let Some(first_f) = topo.face_alive.iter_ones().next() {
        first_f
    } else {
        return 0;
    };
    let face_normal = |f: u32| -> [f32; 3] {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            return [0.0, 1.0, 0.0];
        }
        let mut he = start;
        let mut nx = 0.0f32;
        let mut ny = 0.0f32;
        let mut nz = 0.0f32;
        let mut guard = 0usize;
        loop {
            let v0 = topo.he_origin[he as usize] as usize;
            let next = topo.he_next[he as usize];
            if next == NONE {
                break;
            }
            let v1 = topo.he_origin[next as usize] as usize;
            let (x0, y0, z0) = (geom.px[v0], geom.py[v0], geom.pz[v0]);
            let (x1, y1, z1) = (geom.px[v1], geom.py[v1], geom.pz[v1]);
            nx += (y0 - y1) * (z0 + z1);
            ny += (z0 - z1) * (x0 + x1);
            nz += (x0 - x1) * (y0 + y1);
            he = next;
            guard += 1;
            if he == start || guard > 65536 {
                break;
            }
        }
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-12 { [nx / len, ny / len, nz / len] } else { [0.0, 1.0, 0.0] }
    };
    let sn = face_normal(seed_face);
    let cos_lim = max_angle_rad.cos();
    let mut visited = crate::bitset::BitSet::new(topo.face_alive.len());
    let mut queue = VecDeque::new();
    visited.set(seed_face as usize, true);
    queue.push_back(seed_face);
    attrs.face_select.set(seed_face as usize, true);
    let mut count = 1u32;

    while let Some(f) = queue.pop_front() {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        let mut he = start;
        let mut guard = 0usize;
        loop {
            let hu = he as usize;
            let twin = topo.he_radial_next[hu];
            if twin != he && twin != NONE {
                let nb = topo.he_face[twin as usize];
                if nb != NONE && topo.face_alive.get(nb as usize) && !visited.get(nb as usize) {
                    visited.set(nb as usize, true);
                    let nn = face_normal(nb);
                    let dot = nn[0] * sn[0] + nn[1] * sn[1] + nn[2] * sn[2];
                    if dot >= cos_lim {
                        attrs.face_select.set(nb as usize, true);
                        queue.push_back(nb);
                        count += 1;
                    }
                }
            }
            he = topo.he_next[hu];
            guard += 1;
            if he == start || he == NONE || guard > 65536 {
                break;
            }
        }
    }
    count
}

#[derive(Clone, Copy)]
struct DistNode {
    dist: f32,
    v: u32,
}
impl PartialEq for DistNode {
    fn eq(&self, other: &Self) -> bool { self.dist == other.dist }
}
impl Eq for DistNode {}
impl PartialOrd for DistNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for DistNode {
    fn cmp(&self, other: &Self) -> Ordering { other.dist.total_cmp(&self.dist) }
}

#[inline]
fn eval_falloff(t: f32, curve: FalloffCurve) -> f32 {
    if t >= 1.0 { return 0.0; }
    if t <= 0.0 { return 1.0; }
    match curve {
        FalloffCurve::Sphere => (1.0 - t * t).max(0.0).sqrt(),
        FalloffCurve::Root => 1.0 - t.sqrt(),
        FalloffCurve::Sharp => (1.0 - t) * (1.0 - t),
        FalloffCurve::Linear => 1.0 - t,
        FalloffCurve::Constant => 1.0,
        FalloffCurve::Smooth => {
            let omt = 1.0 - t;
            omt * omt * (1.0 + 2.0 * t)
        }
    }
}

fn dedup_ring(ring: &mut Vec<u32>) {
    ring.dedup();
    if ring.len() >= 2 && ring.first() == ring.last() {
        ring.pop();
    }
}
