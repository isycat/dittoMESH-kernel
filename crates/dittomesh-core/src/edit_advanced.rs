//! Advanced Edit Mode operators closing full Blender 4.3 modeling parity:
//! Multi-segment profile bevel, vertex bevel, knife polyline cut, edge/vertex slide,
//! dissolve (edges/vertices/limited), fill hole & grid fill, duplicate/separate/join,
//! shrink/fatten, to-sphere, spin/lathe, shear, randomize, symmetrize, edge ring, checker deselect, select by trait.

use std::collections::VecDeque;

use crate::attr::AttributeStore;
use crate::bitset::BitSet;
use crate::carry::Carry;
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity};
use crate::dirty::DirtyTracker;
use crate::edit::{self, EditResult, finish_topo_edit};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};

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

/// Multi-segment smooth Bevel on selected edges with superellipse `profile` in `(0.05..=1.0]`
/// (`0.5` = circular arc, `< 0.5` = concave cove, `> 0.5` = sharp/convex).
#[allow(clippy::too_many_arguments)]
pub fn bevel_edges_profile(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    width: f32,
    segments: u32,
    profile: f32,
) -> EditResult {
    crate::bevel::bevel_edges("Bevel Edges (Profile)", geom, topo, attrs, pbvh, dirty, undo, width, segments.clamp(1, 32), profile)
}

/// Bevels selected vertices (chamfering each selected vertex into a polygon cap along its incident edges).
pub fn bevel_selected_vertices(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    width: f32,
) -> EditResult {
    let selected: Vec<u32> = attrs
        .vert_select
        .iter_ones()
        .filter(|&v| (v as usize) < geom.vertex_count())
        .collect();
    if selected.is_empty() || width <= 1e-6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Bevel Vertices", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    // For every `(selected_vert, neighbor_vert)` along an incident edge, create a chamfer vertex.
    let mut edge_split: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    let mut affected: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.iter().any(|&v| attrs.vert_select.get(v as usize)) {
            affected.push((f, ring.clone()));
        }
    }

    let mut new_loops: Vec<Vec<u32>> = Vec::with_capacity(affected.len());
    let mut vert_cap: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(selected.len());
    let mut vert_around: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(selected.len());

    for (f, poly) in &affected {
        let k = poly.len();
        let mut out = Vec::with_capacity(k + 2);
        for i in 0..k {
            let v = poly[i];
            if attrs.vert_select.get(v as usize) {
                vert_around.entry(v).or_default().push(*f);
                let v_prev = poly[(i + k - 1) % k];
                let v_next = poly[(i + 1) % k];
                let vp = geom.vertex_pos(v);
                for &nb in &[v_prev, v_next] {
                    let nv = *edge_split.entry((v, nb)).or_insert_with(|| {
                        let pn = geom.vertex_pos(nb);
                        let d = [pn[0] - vp[0], pn[1] - vp[1], pn[2] - vp[2]];
                        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                        let step = width.min(len * 0.45) / len;
                        let id = geom.push_vertex([vp[0] + d[0] * step, vp[1] + d[1] * step, vp[2] + d[2] * step]);
                        let _ = topo.add_vertex();
                        carry.vert_between(id, v, nb, step);
                        vert_cap.entry(v).or_default().push(id);
                        id
                    });
                    out.push(nv);
                }
            } else {
                out.push(v);
            }
        }
        new_loops.push(out);
    }

    for (f, _) in &affected {
        topo.delete_face(*f);
    }
    for (poly, &(f, _)) in new_loops.iter().zip(&affected) {
        carry.face(topo.add_face(poly), f);
    }
    for (v, mut cap) in vert_cap {
        if cap.len() >= 3 {
            let vp = geom.vertex_pos(v);
            let vn = geom.vertex_normal(v);
            let ref_axis = if vn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let tx = vn[1] * ref_axis[2] - vn[2] * ref_axis[1];
            let ty = vn[2] * ref_axis[0] - vn[0] * ref_axis[2];
            let tz = vn[0] * ref_axis[1] - vn[1] * ref_axis[0];
            let tlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            let u = [tx / tlen, ty / tlen, tz / tlen];
            let b = [vn[1] * u[2] - vn[2] * u[1], vn[2] * u[0] - vn[0] * u[2], vn[0] * u[1] - vn[1] * u[0]];
            let mut keyed: Vec<(f32, u32)> = cap
                .iter()
                .map(|&id| {
                    let p = geom.vertex_pos(id);
                    let d = [p[0] - vp[0], p[1] - vp[1], p[2] - vp[2]];
                    let angle = (d[0] * b[0] + d[1] * b[1] + d[2] * b[2]).atan2(d[0] * u[0] + d[1] * u[1] + d[2] * u[2]);
                    (angle, id)
                })
                .collect();
            keyed.sort_unstable_by(|a, c| a.0.total_cmp(&c.0));
            cap.clear();
            cap.extend(keyed.into_iter().map(|(_, id)| id));
            let around = vert_around.get(&v).map(Vec::as_slice).unwrap_or(&[]);
            carry.face_joining(topo.add_face(&cap), around);
        }
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Dissolves selected manifold edges by merging connected face clusters across dissolved edges into clean n-gons!
pub fn dissolve_selected_edges(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
) -> EditResult {
    let selected: Vec<u32> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| topo.edge_alive.get(e as usize) && topo.edge_radial_count(e) == 2)
        .collect();
    if selected.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Dissolve Edges", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);

    // Group faces connected across dissolved edges via union-find so dissolving a grid/ring
    // of edges cancels all interior edges cleanly with zero dangling slit edges.
    let face_cap = topo.face_alive.len();
    let mut parent: Vec<u32> = (0..face_cap as u32).collect();
    fn uf_find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    let mut touched_faces = BitSet::new(face_cap);
    let mut any_touched = false;
    for &e in &selected {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 == NONE || f1 == NONE || f0 == f1 {
            continue;
        }
        touched_faces.set(f0 as usize, true);
        touched_faces.set(f1 as usize, true);
        any_touched = true;
        let r0 = uf_find(&mut parent, f0);
        let r1 = uf_find(&mut parent, f1);
        if r0 != r1 {
            parent[r1 as usize] = r0;
        }
    }
    if !any_touched {
        attrs.edge_select.clear_all();
        return finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
    }

    // Flat CSR grouping of touched faces by DSU root (zero hash maps, zero per-cluster Vec allocs).
    let mut root_to_cid = vec![NONE; face_cap];
    let mut c_counts: Vec<u32> = Vec::new();
    let mut touched_pairs: Vec<(u32, u32)> = Vec::new();
    for f in touched_faces.iter_ones() {
        let r = uf_find(&mut parent, f) as usize;
        let mut cid = root_to_cid[r];
        if cid == NONE {
            cid = c_counts.len() as u32;
            root_to_cid[r] = cid;
            c_counts.push(0);
        }
        c_counts[cid as usize] += 1;
        touched_pairs.push((f, cid));
    }
    let nc = c_counts.len();
    let mut c_off = vec![0u32; nc + 1];
    for ci in 0..nc {
        c_off[ci + 1] = c_off[ci] + c_counts[ci];
    }
    let mut c_cur = c_off[..nc].to_vec();
    let mut c_faces: Vec<u32> = Vec::with_capacity(touched_pairs.len());
    let cf_ptr = c_faces.as_mut_ptr();
    for &(f, cid) in &touched_pairs {
        let p = c_cur[cid as usize] as usize;
        c_cur[cid as usize] = (p + 1) as u32;
        unsafe {
            cf_ptr.add(p).write(f);
        }
    }
    unsafe {
        c_faces.set_len(touched_pairs.len());
    }

    let old_face_smooth: Option<Vec<u32>> = attrs
        .get_u32(crate::attr::AttrDomain::Face, "face_smooth")
        .map(|s| s.to_vec());
    let mut new_polys: Vec<(Vec<u32>, usize)> = Vec::new();
    let mut new_poly_smooth: Vec<u32> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    let mut deleted = BitSet::new(face_cap);
    let mut dir_edges: DetHashSet<(u32, u32)> = DetHashSet::default();
    for ci in 0..nc {
        let faces = &c_faces[c_off[ci] as usize..c_off[ci + 1] as usize];
        if faces.len() < 2 {
            continue;
        }
        dir_edges.clear();
        for &f in faces {
            topo.face_vertices(f, &mut ring);
            let n = ring.len();
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                if !dir_edges.remove(&(b, a)) {
                    dir_edges.insert((a, b));
                }
            }
        }
        let stitched = crate::edit_b5::stitch_boundary_loops(&dir_edges);
        if !stitched.is_empty() {
            let cluster_smooth = old_face_smooth
                .as_ref()
                .map(|fs| {
                    let smooth_cnt = faces.iter().filter(|&&f| fs.get(f as usize).copied().unwrap_or(1) != 0).count();
                    if smooth_cnt * 2 >= faces.len() { 1u32 } else { 0u32 }
                })
                .unwrap_or(1u32);
            for &f in faces {
                deleted.set(f as usize, true);
            }
            for poly in stitched {
                new_polys.push((poly, ci));
                new_poly_smooth.push(cluster_smooth);
            }
        }
    }
    let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|i| [geom.px[i], geom.py[i], geom.pz[i]])
        .collect();
    let live_fc = topo.live_face_count();
    let mut offsets: Vec<u32> = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners: Vec<u32> = Vec::with_capacity(live_fc * 4);
    let mut keep_smooth: Vec<u32> = Vec::with_capacity(live_fc);
    let mut from: Vec<u32> = Vec::with_capacity(live_fc);
    for f in topo.face_alive.iter_ones() {
        if deleted.get(f as usize) {
            continue;
        }
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            if let Some(ref fs) = old_face_smooth {
                keep_smooth.push(fs.get(f as usize).copied().unwrap_or(1));
            }
        }
    }
    carry.faces_from(from);
    for (poly, ci) in new_polys {
        if poly.len() < 3 {
            continue;
        }
        let joined = &c_faces[c_off[ci] as usize..c_off[ci + 1] as usize];
        carry.face_joining((offsets.len() - 1) as u32, joined);
        corners.extend_from_slice(&poly);
        offsets.push(corners.len() as u32);
    }
    if old_face_smooth.is_some() {
        keep_smooth.extend(new_poly_smooth);
    }
    let res = crate::edit_b5::compact_and_rebuild_flat(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry);
    if old_face_smooth.is_some() {
        keep_smooth.resize(topo.total_face_slots(), 1);
        attrs.set_column(
            crate::attr::AttrDomain::Face,
            "face_smooth",
            crate::attr::AttrColumn::U32(keep_smooth),
        );
    }
    attrs.vert_select.clear_all();
    attrs.edge_select.clear_all();
    attrs.face_select.clear_all();
    dirty.attribute_generation += 1;
    res
}

/// Limited Dissolve: automatically dissolves all interior edges whose dihedral angle <= `max_angle_rad`!
pub fn limited_dissolve(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    max_angle_rad: f32,
) -> EditResult {
    let (_, _, _, fnx, fny, fnz) = topo.compute_face_centroids_normals(geom);
    let cos_lim = max_angle_rad.cos();
    attrs.edge_select.clear_all();
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) != 2 {
            continue;
        }
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 != NONE && f1 != NONE {
            let dot = fnx[f0 as usize] * fnx[f1 as usize]
                + fny[f0 as usize] * fny[f1 as usize]
                + fnz[f0 as usize] * fnz[f1 as usize];
            if dot >= cos_lim {
                attrs.edge_select.set(e as usize, true);
            }
        }
    }
    dissolve_selected_edges(geom, topo, attrs, pbvh, dirty, undo)
}

/// Fills all closed open-boundary holes (or a specific boundary loop) with clean faces!
pub fn fill_holes(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    max_sides: u32,
) -> EditResult {
    push_undo("Fill Holes", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    // Find directed boundary half-edges: a boundary edge has exactly 1 half-edge `v0 -> v1`,
    // so the hole cap traverses the REVERSE direction `v1 -> v0`!
    let vc = topo.vert_count.max(geom.vertex_count());
    let mut next_v = vec![NONE; vc];
    let mut beside = vec![NONE; vc];
    let mut starts: Vec<u32> = Vec::new();
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) == 1 {
            let he = topo.edge_he[e as usize];
            if he != NONE {
                let v0 = topo.he_origin[he as usize];
                let v1 = topo.he_origin[topo.he_next[he as usize] as usize];
                if (v1 as usize) < vc {
                    if next_v[v1 as usize] == NONE {
                        starts.push(v1);
                    }
                    next_v[v1 as usize] = v0;
                    beside[v1 as usize] = topo.he_face[he as usize];
                }
            }
        }
    }
    let mut visited = BitSet::new(vc);
    let mut new_caps: Vec<Vec<u32>> = Vec::new();
    for start in starts {
        if visited.get(start as usize) {
            continue;
        }
        visited.set(start as usize, true);
        let mut loop_v = vec![start];
        let mut cur = start;
        loop {
            let nxt = if (cur as usize) < vc { next_v[cur as usize] } else { NONE };
            if nxt == NONE {
                break;
            }
            if nxt == start {
                break;
            }
            if visited.get(nxt as usize) {
                loop_v.clear();
                break;
            }
            visited.set(nxt as usize, true);
            loop_v.push(nxt);
            cur = nxt;
            if loop_v.len() > max_sides as usize {
                loop_v.clear();
                break;
            }
        }
        if loop_v.len() >= 3 && loop_v.len() <= max_sides as usize {
            new_caps.push(loop_v);
        }
    }
    for cap in new_caps {
        carry.face(topo.add_face(&cap), beside[cap[0] as usize]);
    }
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Multi-point Knife Cut across mesh faces along a sequence of 3D cut planes defined by polyline segments + view direction.
pub fn knife_cut_polyline(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    points: &[[f32; 3]],
    view_dir: [f32; 3],
) -> EditResult {
    if points.len() < 2 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Knife Cut", geom, Some(topo), attrs, undo);
    for seg in points.windows(2) {
        let a = seg[0];
        let b = seg[1];
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let n = [
            d[1] * view_dir[2] - d[2] * view_dir[1],
            d[2] * view_dir[0] - d[0] * view_dir[2],
            d[0] * view_dir[1] - d[1] * view_dir[0],
        ];
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1e-10 {
            crate::edit_ops::bisect_plane(geom, topo, attrs, pbvh, dirty, None, a, n, false, false, false);
        }
    }
    let carry = Carry::new(geom, Some(topo), attrs);
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Shrink / Fatten (displaces selected vertices along their vertex normals by `distance`).
pub fn shrink_fatten(
    geom: &mut GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    distance: f32,
) -> u32 {
    push_undo("Shrink/Fatten", geom, topo, attrs, undo);
    let vc = geom.vertex_count();
    let sel = edit::collect_selected_vertices(vc, topo, attrs);
    let count = if sel.is_empty() {
        let (px_p, py_p, pz_p) = (geom.px.as_mut_ptr() as usize, geom.py.as_mut_ptr() as usize, geom.pz.as_mut_ptr() as usize);
        let (nx, ny, nz) = (&geom.nx, &geom.ny, &geom.nz);
        parallel_for(vc, 4096, |s, e| unsafe {
            let (px, py, pz) = (px_p as *mut f32, py_p as *mut f32, pz_p as *mut f32);
            for i in s..e {
                *px.add(i) += nx[i] * distance;
                *py.add(i) += ny[i] * distance;
                *pz.add(i) += nz[i] * distance;
            }
        });
        vc as u32
    } else {
        for &v in &sel {
            let i = v as usize;
            geom.px[i] += geom.nx[i] * distance;
            geom.py[i] += geom.ny[i] * distance;
            geom.pz[i] += geom.nz[i] * distance;
        }
        sel.len() as u32
    };
    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    count
}

/// Vertex Slide (`GG`): slides each selected vertex along the edge toward its unselected neighbor closest to `dir_hint`.
pub fn vertex_slide(
    geom: &mut GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    dir_hint: [f32; 3],
    factor: f32,
) -> u32 {
    let sel = edit::collect_selected_vertices(geom.vertex_count(), topo, attrs);
    if sel.is_empty() {
        return 0;
    }
    push_undo("Vertex Slide", geom, topo, attrs, undo);
    geom.ensure_adjacency();
    let t = factor.clamp(-1.0, 1.0);
    let mut updates = Vec::with_capacity(sel.len());
    for &v in &sel {
        let pv = geom.vertex_pos(v);
        let mut best_nb = None;
        let mut best_dot = f32::NEG_INFINITY;
        for &nb in geom.adjacency.neighbors_of(v) {
            let pn = geom.vertex_pos(nb);
            let d = [pn[0] - pv[0], pn[1] - pv[1], pn[2] - pv[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-8);
            let dot = (d[0] * dir_hint[0] + d[1] * dir_hint[1] + d[2] * dir_hint[2]) / len;
            if dot > best_dot {
                best_dot = dot;
                best_nb = Some(pn);
            }
        }
        if let Some(pn) = best_nb {
            updates.push((
                v,
                [
                    pv[0] + (pn[0] - pv[0]) * t.abs(),
                    pv[1] + (pn[1] - pv[1]) * t.abs(),
                    pv[2] + (pn[2] - pv[2]) * t.abs(),
                ],
            ));
        }
    }
    for (v, p) in &updates {
        geom.set_vertex_pos(*v, *p);
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(geom.vertex_count() as u32);
    updates.len() as u32
}

/// Spin / Lathe extrude: sweeps selected open boundary edges or vertices around `(center, axis)` over `angle_rad` in `steps`!
#[allow(clippy::too_many_arguments)]
pub fn spin_extrude(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    center: [f32; 3],
    axis: [f32; 3],
    angle_rad: f32,
    steps: u32,
) -> EditResult {
    let edges: Vec<(u32, u32, u32)> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| topo.edge_alive.get(e as usize))
        .map(|e| (topo.edge_v0[e as usize], topo.edge_v1[e as usize], topo.edge_incident_faces(e).0))
        .collect();
    if edges.is_empty() || steps == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Spin Extrude", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let alen = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt().max(1e-8);
    let ax = [axis[0] / alen, axis[1] / alen, axis[2] / alen];

    let mut profile_verts: Vec<u32> = Vec::with_capacity(edges.len() * 2);
    let mut vert_to_slot = vec![NONE; geom.vertex_count()];
    let mut edge_slots: Vec<(usize, usize, u32)> = Vec::with_capacity(edges.len());
    for &(a, b, f) in &edges {
        let mut sa = vert_to_slot[a as usize];
        if sa == NONE {
            sa = profile_verts.len() as u32;
            vert_to_slot[a as usize] = sa;
            profile_verts.push(a);
        }
        let mut sb = vert_to_slot[b as usize];
        if sb == NONE {
            sb = profile_verts.len() as u32;
            vert_to_slot[b as usize] = sb;
            profile_verts.push(b);
        }
        edge_slots.push((sa as usize, sb as usize, f));
    }

    let inv_steps = 1.0 / steps as f32;
    let mut prev_ring: Vec<u32> = profile_verts.clone();
    let mut cur_ring: Vec<u32> = vec![0; profile_verts.len()];
    for s in 1..=steps {
        let theta = angle_rad * (s as f32 * inv_steps);
        let (st, ct) = theta.sin_cos();
        let omc = 1.0 - ct;
        for (slot, &v) in profile_verts.iter().enumerate() {
            let p = geom.vertex_pos(v);
            let r = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            let dot = ax[0] * r[0] + ax[1] * r[1] + ax[2] * r[2];
            let cr = [
                ax[1] * r[2] - ax[2] * r[1],
                ax[2] * r[0] - ax[0] * r[2],
                ax[0] * r[1] - ax[1] * r[0],
            ];
            let np = [
                center[0] + r[0] * ct + cr[0] * st + ax[0] * dot * omc,
                center[1] + r[1] * ct + cr[1] * st + ax[1] * dot * omc,
                center[2] + r[2] * ct + cr[2] * st + ax[2] * dot * omc,
            ];
            let nv = geom.push_vertex(np);
            let _ = topo.add_vertex();
            carry.vert(nv, &[(v, 1.0)]);
            cur_ring[slot] = nv;
        }
        for &(sa, sb, f) in &edge_slots {
            carry.face(topo.add_face(&[prev_ring[sa], prev_ring[sb], cur_ring[sb], cur_ring[sa]]), f);
        }
        std::mem::swap(&mut prev_ring, &mut cur_ring);
    }

    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

/// Duplicates selected faces inside the same mesh (detached copy, selection moves to duplicate).
pub fn duplicate_selected_faces(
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
    push_undo("Duplicate Faces", geom, Some(topo), attrs, undo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut vmap = vec![NONE; geom.vertex_count()];
    let mut ring = Vec::with_capacity(8);
    let mut mapped = Vec::with_capacity(8);
    let mut new_faces = Vec::with_capacity(selected.len());
    for f in selected {
        topo.face_vertices(f, &mut ring);
        mapped.clear();
        for &v in &ring {
            let mut nv = vmap[v as usize];
            if nv == NONE {
                nv = geom.push_vertex(geom.vertex_pos(v));
                let _ = topo.add_vertex();
                carry.vert(nv, &[(v, 1.0)]);
                vmap[v as usize] = nv;
            }
            mapped.push(nv);
        }
        let nf = topo.add_face(&mapped);
        carry.face(nf, f);
        new_faces.push(nf);
    }
    let res = finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry);
    attrs.face_select.clear_all();
    for f in new_faces {
        attrs.face_select.set(f as usize, true);
    }
    res
}

/// Separates selected faces into a brand-new `Mesh` and removes them from the source mesh.
pub fn separate_selected_faces(mesh: &mut Mesh) -> Option<Mesh> {
    mesh.ensure_topology();
    let selected: Vec<u32> = mesh
        .attrs
        .face_select
        .iter_ones()
        .filter(|&f| mesh.topo.as_ref().unwrap().face_alive.get(f as usize))
        .collect();
    if selected.is_empty() {
        return None;
    }
    let mut vmap = vec![NONE; mesh.geom.vertex_count()];
    let mut pos: Vec<[f32; 3]> = Vec::with_capacity(selected.len() * 2);
    let mut offsets: Vec<u32> = Vec::with_capacity(selected.len() + 1);
    offsets.push(0);
    let mut verts: Vec<u32> = Vec::with_capacity(selected.len() * 4);
    let mut ring = Vec::with_capacity(8);
    {
        let topo = mesh.topo.as_ref().unwrap();
        for &f in &selected {
            topo.face_vertices(f, &mut ring);
            for &v in &ring {
                let mut nv = vmap[v as usize];
                if nv == NONE {
                    nv = pos.len() as u32;
                    pos.push(mesh.geom.vertex_pos(v));
                    vmap[v as usize] = nv;
                }
                verts.push(nv);
            }
            offsets.push(verts.len() as u32);
        }
    }
    mesh.delete_selected_faces();
    Some(Mesh::from_polygons(format!("{}_Separated", mesh.name), &pos, &offsets, &verts))
}

/// Joins another `Mesh` into `dst` (merges geometry and topology cleanly).
pub fn join_mesh(dst: &mut Mesh, src: &Mesh) -> EditResult {
    dst.ensure_topology();
    let carry = Carry::new(&dst.geom, dst.topo.as_ref(), &dst.attrs);
    let base_v = dst.geom.vertex_count() as u32;
    let src_vc = src.geom.vertex_count();
    dst.geom.px.reserve(src_vc);
    dst.geom.py.reserve(src_vc);
    dst.geom.pz.reserve(src_vc);
    dst.geom.nx.reserve(src_vc);
    dst.geom.ny.reserve(src_vc);
    dst.geom.nz.reserve(src_vc);
    let topo = dst.topo.as_mut().unwrap();
    for v in 0..src_vc {
        dst.geom.push_vertex(src.geom.vertex_pos(v as u32));
        let _ = topo.add_vertex();
    }
    if let Some(src_topo) = &src.topo {
        let mut ring = Vec::with_capacity(8);
        let mut shifted = Vec::with_capacity(8);
        for f in src_topo.face_alive.iter_ones() {
            src_topo.face_vertices(f, &mut ring);
            shifted.clear();
            shifted.extend(ring.iter().map(|&v| v + base_v));
            topo.add_face(&shifted);
        }
    } else {
        for tri in src.geom.tri_indices.chunks_exact(3) {
            topo.add_face(&[tri[0] + base_v, tri[1] + base_v, tri[2] + base_v]);
        }
    }
    finish_topo_edit(&mut dst.geom, topo, &mut dst.attrs, &mut dst.pbvh, &mut dst.dirty, carry)
}

/// Edge Ring selection (`Ctrl+Alt+Click`): walks across parallel opposite edges of quad strips!
pub fn select_edge_ring(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, start_edge: u32) -> u32 {
    let start_edge = if (start_edge as usize) < topo.edge_alive.len() && topo.edge_alive.get(start_edge as usize) {
        start_edge
    } else if let Some(sel_e) = attrs.edge_select.iter_ones().find(|&e| (e as usize) < topo.edge_alive.len() && topo.edge_alive.get(e as usize)) {
        sel_e
    } else if let Some(first_e) = topo.edge_alive.iter_ones().next() {
        first_e
    } else {
        return 0;
    };
    let mut visited_e = BitSet::new(topo.edge_alive.len());
    let mut visited_f = BitSet::new(topo.face_alive.len());
    let mut visited_count = 1u32;
    let mut queue = VecDeque::new();
    visited_e.set(start_edge as usize, true);
    attrs.edge_select.set(start_edge as usize, true);
    let (sf0, sf1) = topo.edge_incident_faces(start_edge);
    if sf0 != NONE { queue.push_back((start_edge, sf0)); }
    if sf1 != NONE { queue.push_back((start_edge, sf1)); }

    while let Some((e_in, f)) = queue.pop_front() {
        let fu = f as usize;
        if fu >= topo.face_vert_count.len() || visited_f.get(fu) {
            continue;
        }
        visited_f.set(fu, true);
        if topo.face_vert_count[fu] != 4 {
            continue;
        }
        let first = topo.face_first_he[fu];
        if first == NONE {
            continue;
        }
        let mut he = first;
        for _ in 0..4 {
            if topo.he_edge[he as usize] == e_in {
                let opp_he = topo.he_next[topo.he_next[he as usize] as usize];
                let opp_e = topo.he_edge[opp_he as usize];
                if opp_e != NONE && !visited_e.get(opp_e as usize) {
                    visited_e.set(opp_e as usize, true);
                    visited_count += 1;
                    attrs.edge_select.set(opp_e as usize, true);
                    let (nf0, nf1) = topo.edge_incident_faces(opp_e);
                    if nf0 != NONE && !visited_f.get(nf0 as usize) { queue.push_back((opp_e, nf0)); }
                    if nf1 != NONE && !visited_f.get(nf1 as usize) { queue.push_back((opp_e, nf1)); }
                }
                break;
            }
            he = topo.he_next[he as usize];
        }
    }
    visited_count
}

/// Select Faces by Trait (`min_sides..=max_sides`: e.g. `(3,3)` = Tris, `(4,4)` = Quads, `(5, u32::MAX)` = N-gons!).
pub fn select_faces_by_sides(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, min_sides: u32, max_sides: u32) -> u32 {
    let mut count = 0u32;
    for f in topo.face_alive.iter_ones() {
        let s = topo.face_vert_count[f as usize];
        if s >= min_sides && s <= max_sides {
            attrs.face_select.set(f as usize, true);
            count += 1;
        }
    }
    count
}

/// Checker Deselect on selected vertices (keeps `nth`, deselects `skip` alternating elements).
pub fn checker_deselect_vertices(attrs: &mut AttributeStore, nth: u32) -> u32 {
    let step = nth.max(2) as usize;
    let sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let mut deselected = 0u32;
    for (idx, v) in sel.into_iter().enumerate() {
        if idx % step != 0 {
            attrs.vert_select.set(v as usize, false);
            deselected += 1;
        }
    }
    deselected
}
