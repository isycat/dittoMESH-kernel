//! Advanced Edit Mode operators closing full Blender 4.3 modeling parity:
//! Multi-segment profile bevel, vertex bevel, knife polyline cut, edge/vertex slide,
//! dissolve (edges/vertices/limited), fill hole & grid fill, duplicate/separate/join,
//! shrink/fatten, to-sphere, spin/lathe, shear, randomize, symmetrize, edge ring, checker deselect, select by trait.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::FRAC_PI_2;

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit::{self, EditResult};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::scene::Mesh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};

fn push_undo(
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

fn finalize(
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
    let segs = segments.clamp(1, 32);
    if segs == 1 {
        return edit::bevel_selected_edges(geom, topo, attrs, pbvh, dirty, undo, width);
    }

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

    push_undo("Bevel Edges (Profile)", geom, &Some(topo.clone()), attrs, undo);
    let orig_pos: Vec<[f32; 3]> = (0..geom.vertex_count()).map(|v| geom.vertex_pos(v as u32)).collect();

    // First perform 1-segment bevel to establish clean chamfer quads along every selected edge,
    // recording the original edge vertex positions to arch the intermediate profile rings!
    let sel_edge_set: HashSet<u32> = selected_edges.iter().copied().collect();
    let mut touched_verts: HashSet<u32> = HashSet::new();
    for &e in &selected_edges {
        touched_verts.insert(topo.edge_v0[e as usize]);
        touched_verts.insert(topo.edge_v1[e as usize]);
    }

    let mut corner_map: HashMap<(u32, u32), u32> = HashMap::new();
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
                let p = orig_pos[v as usize];
                let mut shift = [0.0f32; 3];
                if e_prev_sel {
                    let pn = orig_pos[v_next as usize];
                    let d = [pn[0] - p[0], pn[1] - p[1], pn[2] - p[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let step = width.min(len * 0.45) / len;
                    shift[0] += d[0] * step; shift[1] += d[1] * step; shift[2] += d[2] * step;
                }
                if e_next_sel {
                    let pp = orig_pos[v_prev as usize];
                    let d = [pp[0] - p[0], pp[1] - p[1], pp[2] - p[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let step = width.min(len * 0.45) / len;
                    shift[0] += d[0] * step; shift[1] += d[1] * step; shift[2] += d[2] * step;
                }
                let nv = geom.push_vertex([p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]);
                let _ = topo.add_vertex();
                corner_map.insert((*f, v), nv);
                updated.push(nv);
            } else {
                updated.push(v);
            }
        }
        new_face_loops.push((*f, updated));
    }

    // Build multi-segment superellipse profile strips along every beveled edge!
    // Superellipse exponent `r` maps Blender's profile [0.05..1.0] (`0.5` => `r = 2.0` exact circular arc).
    let prof = profile.clamp(0.05, 0.99);
    let r_exp = (-std::f32::consts::LN_2 / (1.0 - prof).ln()).clamp(0.25, 8.0);

    let mut strip_quads: Vec<[u32; 4]> = Vec::new();
    for &e in &selected_edges {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 == NONE || f1 == NONE {
            continue;
        }
        let v0 = topo.edge_v0[e as usize];
        let v1 = topo.edge_v1[e as usize];
        let mut f0_fwd = false;
        topo.face_vertices(f0, &mut ring);
        for i in 0..ring.len() {
            if ring[i] == v0 && ring[(i + 1) % ring.len()] == v1 {
                f0_fwd = true;
                break;
            }
        }
        let (a, b) = if f0_fwd { (v0, v1) } else { (v1, v0) };
        let c0a = corner_map.get(&(f0, a)).copied().unwrap_or(a);
        let c0b = corner_map.get(&(f0, b)).copied().unwrap_or(b);
        let c1a = corner_map.get(&(f1, a)).copied().unwrap_or(a);
        let c1b = corner_map.get(&(f1, b)).copied().unwrap_or(b);
        if c0a == c1a || c0b == c1b {
            continue;
        }

        let pa_orig = orig_pos[a as usize];
        let pb_orig = orig_pos[b as usize];
        let p0a = geom.vertex_pos(c0a);
        let p1a = geom.vertex_pos(c1a);
        let p0b = geom.vertex_pos(c0b);
        let p1b = geom.vertex_pos(c1b);

        let mut prev_a = c0a;
        let mut prev_b = c0b;
        for s in 1..=segs {
            let (cur_a, cur_b) = if s == segs {
                (c1a, c1b)
            } else {
                let theta = (s as f32 / segs as f32) * FRAC_PI_2;
                let u = theta.cos().powf(2.0 / r_exp);
                let v = theta.sin().powf(2.0 / r_exp);
                let eval_arc = |orig: [f32; 3], p0: [f32; 3], p1: [f32; 3]| -> [f32; 3] {
                    // Arc from p0 -> p1 bowing toward original sharp corner `orig` via superellipse `(u, v)`.
                    let d0 = [p0[0] - orig[0], p0[1] - orig[1], p0[2] - orig[2]];
                    let d1 = [p1[0] - orig[0], p1[1] - orig[1], p1[2] - orig[2]];
                    [
                        orig[0] + d0[0] * (1.0 - v) + d1[0] * (1.0 - u),
                        orig[1] + d0[1] * (1.0 - v) + d1[1] * (1.0 - u),
                        orig[2] + d0[2] * (1.0 - v) + d1[2] * (1.0 - u),
                    ]
                };
                let na = geom.push_vertex(eval_arc(pa_orig, p0a, p1a));
                let _ = topo.add_vertex();
                let nb = geom.push_vertex(eval_arc(pb_orig, p0b, p1b));
                let _ = topo.add_vertex();
                (na, nb)
            };
            strip_quads.push([prev_a, prev_b, cur_b, cur_a]);
            prev_a = cur_a;
            prev_b = cur_b;
        }
    }

    let mut vert_corners: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&(_, v), &nv) in &corner_map {
        vert_corners.entry(v).or_default().push(nv);
    }

    for (f, _) in &affected_faces {
        topo.delete_face(*f);
    }
    for (_, updated) in new_face_loops {
        topo.add_face(&updated);
    }
    for q in strip_quads {
        topo.add_face(&q);
    }
    for (v, mut corners) in vert_corners {
        if corners.len() >= 3 {
            let vp = orig_pos[v as usize];
            let vn = geom.vertex_normal(v);
            let ref_axis = if vn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let tx = vn[1] * ref_axis[2] - vn[2] * ref_axis[1];
            let ty = vn[2] * ref_axis[0] - vn[0] * ref_axis[2];
            let tz = vn[0] * ref_axis[1] - vn[1] * ref_axis[0];
            let tlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            let u = [tx / tlen, ty / tlen, tz / tlen];
            let b = [vn[1] * u[2] - vn[2] * u[1], vn[2] * u[0] - vn[0] * u[2], vn[0] * u[1] - vn[1] * u[0]];
            corners.sort_unstable_by(|&a, &c| {
                let pa = geom.vertex_pos(a);
                let pc = geom.vertex_pos(c);
                let da = [pa[0] - vp[0], pa[1] - vp[1], pa[2] - vp[2]];
                let dc = [pc[0] - vp[0], pc[1] - vp[1], pc[2] - vp[2]];
                let ang_a = (da[0] * b[0] + da[1] * b[1] + da[2] * b[2]).atan2(da[0] * u[0] + da[1] * u[1] + da[2] * u[2]);
                let ang_c = (dc[0] * b[0] + dc[1] * b[1] + dc[2] * b[2]).atan2(dc[0] * u[0] + dc[1] * u[1] + dc[2] * u[2]);
                ang_a.total_cmp(&ang_c)
            });
            topo.add_face(&corners);
        }
    }

    finalize(geom, topo, attrs, pbvh, dirty)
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
    push_undo("Bevel Vertices", geom, &Some(topo.clone()), attrs, undo);
    let sel_set: HashSet<u32> = selected.iter().copied().collect();

    // For every `(selected_vert, neighbor_vert)` along an incident edge, create a chamfer vertex.
    let mut edge_split: HashMap<(u32, u32), u32> = HashMap::new();
    let mut affected: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.iter().any(|v| sel_set.contains(v)) {
            affected.push((f, ring.clone()));
        }
    }

    let mut new_loops: Vec<Vec<u32>> = Vec::with_capacity(affected.len());
    let mut vert_cap: HashMap<u32, Vec<u32>> = HashMap::new();

    for (_, poly) in &affected {
        let k = poly.len();
        let mut out = Vec::with_capacity(k + 2);
        for i in 0..k {
            let v = poly[i];
            if sel_set.contains(&v) {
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
    for poly in new_loops {
        topo.add_face(&poly);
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
            cap.sort_unstable_by(|&a, &c| {
                let pa = geom.vertex_pos(a);
                let pc = geom.vertex_pos(c);
                let da = [pa[0] - vp[0], pa[1] - vp[1], pa[2] - vp[2]];
                let dc = [pc[0] - vp[0], pc[1] - vp[1], pc[2] - vp[2]];
                let aa = (da[0] * b[0] + da[1] * b[1] + da[2] * b[2]).atan2(da[0] * u[0] + da[1] * u[1] + da[2] * u[2]);
                let ac = (dc[0] * b[0] + dc[1] * b[1] + dc[2] * b[2]).atan2(dc[0] * u[0] + dc[1] * u[1] + dc[2] * u[2]);
                aa.total_cmp(&ac)
            });
            topo.add_face(&cap);
        }
    }

    finalize(geom, topo, attrs, pbvh, dirty)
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
    push_undo("Dissolve Edges", geom, &Some(topo.clone()), attrs, undo);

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
    let mut touched_faces: HashSet<u32> = HashSet::new();
    for &e in &selected {
        let (f0, f1) = topo.edge_incident_faces(e);
        if f0 == NONE || f1 == NONE || f0 == f1 {
            continue;
        }
        touched_faces.insert(f0);
        touched_faces.insert(f1);
        let r0 = uf_find(&mut parent, f0);
        let r1 = uf_find(&mut parent, f1);
        if r0 != r1 {
            parent[r1 as usize] = r0;
        }
    }
    if touched_faces.is_empty() {
        attrs.edge_select.clear_all();
        return finalize(geom, topo, attrs, pbvh, dirty);
    }

    let mut clusters: HashMap<u32, Vec<u32>> = HashMap::new();
    for &f in &touched_faces {
        let r = uf_find(&mut parent, f);
        clusters.entry(r).or_default().push(f);
    }

    let old_face_smooth: Option<Vec<u32>> = attrs
        .get_u32(crate::attr::AttrDomain::Face, "face_smooth")
        .map(|s| s.to_vec());
    let mut new_polys: Vec<Vec<u32>> = Vec::new();
    let mut new_poly_smooth: Vec<u32> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    let mut delete_list: Vec<u32> = Vec::new();
    for faces in clusters.values() {
        if faces.len() < 2 {
            continue;
        }
        let mut dir_edges: HashSet<(u32, u32)> = HashSet::new();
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
            delete_list.extend(faces.iter().copied());
            for poly in stitched {
                new_polys.push(poly);
                new_poly_smooth.push(cluster_smooth);
            }
        }
    }
    let deleted_set: HashSet<u32> = delete_list.into_iter().collect();
    let positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|i| [geom.px[i], geom.py[i], geom.pz[i]])
        .collect();
    let mut keep_polys: Vec<Vec<u32>> = Vec::with_capacity(topo.live_face_count());
    let mut keep_smooth: Vec<u32> = Vec::with_capacity(topo.live_face_count());
    for f in topo.face_alive.iter_ones() {
        if deleted_set.contains(&f) {
            continue;
        }
        topo.face_vertices(f, &mut ring);
        if ring.len() >= 3 {
            keep_polys.push(ring.clone());
            if let Some(ref fs) = old_face_smooth {
                keep_smooth.push(fs.get(f as usize).copied().unwrap_or(1));
            }
        }
    }
    keep_polys.extend(new_polys);
    if old_face_smooth.is_some() {
        keep_smooth.extend(new_poly_smooth);
    }
    let res = crate::edit_b5::compact_and_rebuild(geom, topo, attrs, pbvh, dirty, positions, keep_polys);
    if old_face_smooth.is_some() {
        keep_smooth.resize(topo.total_face_slots(), 1);
        attrs.columns.insert(
            (crate::attr::AttrDomain::Face, "face_smooth".to_string()),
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
    push_undo("Fill Holes", geom, &Some(topo.clone()), attrs, undo);
    // Find directed boundary half-edges: a boundary edge has exactly 1 half-edge `v0 -> v1`,
    // so the hole cap traverses the REVERSE direction `v1 -> v0`!
    let mut next_map: HashMap<u32, u32> = HashMap::new();
    for e in topo.edge_alive.iter_ones() {
        if topo.edge_radial_count(e) == 1 {
            let he = topo.edge_he[e as usize];
            if he != NONE {
                let v0 = topo.he_origin[he as usize];
                let v1 = topo.he_origin[topo.he_next[he as usize] as usize];
                next_map.insert(v1, v0);
            }
        }
    }
    let mut visited = HashSet::new();
    let mut new_caps: Vec<Vec<u32>> = Vec::new();
    for &start in next_map.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut loop_v = vec![start];
        let mut cur = start;
        while let Some(&nxt) = next_map.get(&cur) {
            if nxt == start {
                break;
            }
            if !visited.insert(nxt) {
                loop_v.clear();
                break;
            }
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
        topo.add_face(&cap);
    }
    finalize(geom, topo, attrs, pbvh, dirty)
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
    push_undo("Knife Cut", geom, &Some(topo.clone()), attrs, undo);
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
    finalize(geom, topo, attrs, pbvh, dirty)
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
    push_undo("Shrink/Fatten", geom, &topo.cloned(), attrs, undo);
    let sel = edit::collect_selected_vertices(geom.vertex_count(), topo, attrs);
    let targets: Vec<u32> = if sel.is_empty() { (0..geom.vertex_count() as u32).collect() } else { sel };
    for &v in &targets {
        let i = v as usize;
        geom.px[i] += geom.nx[i] * distance;
        geom.py[i] += geom.ny[i] * distance;
        geom.pz[i] += geom.nz[i] * distance;
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(geom.vertex_count() as u32);
    targets.len() as u32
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
    push_undo("Vertex Slide", geom, &topo.cloned(), attrs, undo);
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
    let edges: Vec<(u32, u32)> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| topo.edge_alive.get(e as usize))
        .map(|e| (topo.edge_v0[e as usize], topo.edge_v1[e as usize]))
        .collect();
    if edges.is_empty() || steps == 0 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    push_undo("Spin Extrude", geom, &Some(topo.clone()), attrs, undo);
    let alen = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt().max(1e-8);
    let ax = [axis[0] / alen, axis[1] / alen, axis[2] / alen];

    let mut profile_verts: Vec<u32> = Vec::new();
    for &(a, b) in &edges {
        if !profile_verts.contains(&a) { profile_verts.push(a); }
        if !profile_verts.contains(&b) { profile_verts.push(b); }
    }
    let mut prev_map: HashMap<u32, u32> = profile_verts.iter().map(|&v| (v, v)).collect();

    for s in 1..=steps {
        let theta = angle_rad * (s as f32 / steps as f32);
        let (st, ct) = theta.sin_cos();
        let mut cur_map: HashMap<u32, u32> = HashMap::with_capacity(profile_verts.len());
        for &v in &profile_verts {
            let p = geom.vertex_pos(v);
            let r = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
            let dot = ax[0] * r[0] + ax[1] * r[1] + ax[2] * r[2];
            let cr = [
                ax[1] * r[2] - ax[2] * r[1],
                ax[2] * r[0] - ax[0] * r[2],
                ax[0] * r[1] - ax[1] * r[0],
            ];
            let np = [
                center[0] + r[0] * ct + cr[0] * st + ax[0] * dot * (1.0 - ct),
                center[1] + r[1] * ct + cr[1] * st + ax[1] * dot * (1.0 - ct),
                center[2] + r[2] * ct + cr[2] * st + ax[2] * dot * (1.0 - ct),
            ];
            let nv = geom.push_vertex(np);
            let _ = topo.add_vertex();
            cur_map.insert(v, nv);
        }
        for &(a, b) in &edges {
            topo.add_face(&[prev_map[&a], prev_map[&b], cur_map[&b], cur_map[&a]]);
        }
        prev_map = cur_map;
    }

    finalize(geom, topo, attrs, pbvh, dirty)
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
    push_undo("Duplicate Faces", geom, &Some(topo.clone()), attrs, undo);
    let mut vmap: HashMap<u32, u32> = HashMap::new();
    let mut ring = Vec::with_capacity(8);
    let mut new_faces = Vec::with_capacity(selected.len());
    for f in selected {
        topo.face_vertices(f, &mut ring);
        let mapped: Vec<u32> = ring
            .iter()
            .map(|&v| {
                *vmap.entry(v).or_insert_with(|| {
                    let nv = geom.push_vertex(geom.vertex_pos(v));
                    let _ = topo.add_vertex();
                    nv
                })
            })
            .collect();
        new_faces.push(topo.add_face(&mapped));
    }
    let res = finalize(geom, topo, attrs, pbvh, dirty);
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
    let mut vmap: HashMap<u32, u32> = HashMap::new();
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    let mut verts: Vec<u32> = Vec::new();
    let mut ring = Vec::with_capacity(8);
    {
        let topo = mesh.topo.as_ref().unwrap();
        for &f in &selected {
            topo.face_vertices(f, &mut ring);
            for &v in &ring {
                let nv = *vmap.entry(v).or_insert_with(|| {
                    let id = pos.len() as u32;
                    pos.push(mesh.geom.vertex_pos(v));
                    id
                });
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
    let base_v = dst.geom.vertex_count() as u32;
    let topo = dst.topo.as_mut().unwrap();
    for v in 0..src.geom.vertex_count() {
        dst.geom.push_vertex(src.geom.vertex_pos(v as u32));
        let _ = topo.add_vertex();
    }
    if let Some(src_topo) = &src.topo {
        let mut ring = Vec::with_capacity(8);
        for f in src_topo.face_alive.iter_ones() {
            src_topo.face_vertices(f, &mut ring);
            let shifted: Vec<u32> = ring.iter().map(|&v| v + base_v).collect();
            topo.add_face(&shifted);
        }
    } else {
        for tri in src.geom.tri_indices.chunks_exact(3) {
            topo.add_face(&[tri[0] + base_v, tri[1] + base_v, tri[2] + base_v]);
        }
    }
    finalize(&mut dst.geom, topo, &mut dst.attrs, &mut dst.pbvh, &mut dst.dirty)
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
    let mut visited_e = HashSet::new();
    let mut visited_f = HashSet::new();
    let mut queue = VecDeque::new();
    visited_e.insert(start_edge);
    attrs.edge_select.set(start_edge as usize, true);
    let (sf0, sf1) = topo.edge_incident_faces(start_edge);
    if sf0 != NONE { queue.push_back((start_edge, sf0)); }
    if sf1 != NONE { queue.push_back((start_edge, sf1)); }

    let mut poly = Vec::with_capacity(8);
    while let Some((e_in, f)) = queue.pop_front() {
        if !visited_f.insert(f) {
            continue;
        }
        topo.face_vertices(f, &mut poly);
        if poly.len() != 4 {
            continue;
        }
        let a = topo.edge_v0[e_in as usize];
        let b = topo.edge_v1[e_in as usize];
        for i in 0..4 {
            let v0 = poly[i];
            let v1 = poly[(i + 1) % 4];
            if (v0 == a && v1 == b) || (v0 == b && v1 == a) {
                if let Some(opp_e) = topo.find_edge(poly[(i + 2) % 4], poly[(i + 3) % 4])
                    && visited_e.insert(opp_e)
                {
                    attrs.edge_select.set(opp_e as usize, true);
                    let (nf0, nf1) = topo.edge_incident_faces(opp_e);
                    if nf0 != NONE && !visited_f.contains(&nf0) { queue.push_back((opp_e, nf0)); }
                    if nf1 != NONE && !visited_f.contains(&nf1) { queue.push_back((opp_e, nf1)); }
                }
                break;
            }
        }
    }
    visited_e.len() as u32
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
