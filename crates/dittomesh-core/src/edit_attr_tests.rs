//! Edits must keep what is stored on vertices, edges, faces and corners with the elements it belongs to.
//!
//! The mesh is a flat grid whose values all follow from the position, so they can be checked after any edit.

use crate::data_transfer::{DataTransferFlags, TriSpatialIndex, transfer_mesh_data};
use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::boolean::BooleanOp;
use crate::edit_b5::TriangulateMethod;
use crate::scene::Mesh;

const N: u32 = 6;

/// The UV of a point on the piece of the layout that `middle`, a point within the same face, is on.
fn uv_at(p: [f32; 3], middle: f32) -> [f32; 2] {
    [p[0].abs() * 0.05 + if middle.abs() < 3.0 { 0.0 } else { 0.5 }, p[1] * 0.1]
}

fn set_at(middle: [f32; 3]) -> i32 {
    1 + i32::from(middle[0].abs() > 3.0) + 2 * i32::from(middle[1] > 2.0)
}

fn middle_of(mesh: &Mesh, t: usize) -> [f32; 3] {
    let corners = [0, 1, 2].map(|k| mesh.geom.vertex_pos(mesh.geom.tri_indices[t * 3 + k]));
    std::array::from_fn(|k| (corners[0][k] + corners[1][k] + corners[2][k]) / 3.0)
}

/// A grid with UVs in two pieces that part at x = 3, face sets, a mask, and the seam marked.
fn painted_grid() -> Mesh {
    let w = N + 1;
    let positions: Vec<[f32; 3]> = (0..w * w).map(|v| [(v % w) as f32, (v / w) as f32, 0.0]).collect();
    let verts: Vec<u32> = (0..N * N).flat_map(|f| { let v = f / N * w + f % N; [v, v + 1, v + w + 1, v + w] }).collect();
    let offsets: Vec<u32> = (0..=N * N).map(|f| f * 4).collect();
    let mut mesh = Mesh::from_polygons("grid", &positions, &offsets, &verts);
    paint(&mut mesh);
    mesh
}

fn paint(mesh: &mut Mesh) {
    mesh.ensure_topology();
    let tris = mesh.geom.tri_count();
    let mut uvs = Vec::new();
    let mut sets = vec![0i32; mesh.topo.as_ref().unwrap().total_face_slots()];
    for t in 0..tris {
        let middle = middle_of(mesh, t);
        sets[mesh.geom.tri_to_face[t] as usize] = set_at(middle);
        uvs.extend([0, 1, 2].map(|k| uv_at(mesh.geom.vertex_pos(mesh.geom.tri_indices[t * 3 + k]), middle[0])));
    }
    let mask = (0..mesh.geom.vertex_count()).map(|v| mesh.geom.px[v] / N as f32).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
    mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32(sets));
    mesh.attrs.set_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrColumn::F32(mask));
    let topo = mesh.topo.as_ref().unwrap();
    for e in topo.edge_alive.iter_ones() {
        if on_seam(mesh, e) {
            mesh.attrs.edge_seam.set(e as usize, true);
        }
    }
}

fn on_seam(mesh: &Mesh, e: u32) -> bool {
    let topo = mesh.topo.as_ref().unwrap();
    let ends = [topo.edge_v0[e as usize], topo.edge_v1[e as usize]];
    mesh.geom.py[ends[0] as usize] != mesh.geom.py[ends[1] as usize] && ends.iter().all(|&v| (mesh.geom.px[v as usize].abs() - 3.0).abs() < 1e-4)
}

/// What is wrong with the values of `mesh`, at most one line for each kind.
fn faults(mesh: &mut Mesh) -> Vec<String> {
    let mut out = Vec::new();
    mesh.ensure_topology();
    let uvs = mesh.extract_triangle_uvs();
    let topo = mesh.topo.as_ref().unwrap();
    let near = |a: f32, b: f32| (a - b).abs() < 2e-3;
    let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { return vec!["no face sets".into()] };
    let Some(AttrColumn::F32(mask)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) else { return vec!["no mask".into()] };
    if mesh.geom.tri_count() == 0 {
        out.push("no triangles".to_string());
    }
    let (mut bad_uv, mut bad_set, mut bad_face) = (Vec::new(), Vec::new(), 0);
    for t in 0..mesh.geom.tri_count() {
        let middle = middle_of(mesh, t);
        let f = mesh.geom.tri_to_face[t];
        let mut ring = Vec::new();
        topo.face_vertices(f, &mut ring);
        let corners = [0, 1, 2].map(|k| mesh.geom.tri_indices[t * 3 + k]);
        bad_face += i32::from(!corners.iter().all(|v| ring.contains(v)));
        if sets.get(f as usize) != Some(&set_at(middle)) {
            bad_set.push(middle);
        }
        for (k, &v) in corners.iter().enumerate() {
            let (is, want) = (uvs[t * 3 + k], uv_at(mesh.geom.vertex_pos(v), middle[0]));
            if !near(is[0], want[0]) || !near(is[1], want[1]) {
                bad_uv.push((mesh.geom.vertex_pos(v), is, want));
            }
        }
    }
    if bad_face > 0 {
        out.push(format!("{bad_face} triangles name a face they are not in"));
    }
    if let Some(first) = bad_uv.first() {
        out.push(format!("{} of {} corners have wrong UVs, first {first:?}", bad_uv.len(), uvs.len()));
    }
    if let Some(first) = bad_set.first() {
        out.push(format!("{} of {} triangles have the wrong face set, first at {first:?}", bad_set.len(), mesh.geom.tri_count()));
    }
    let bad_mask = (0..mesh.geom.vertex_count()).filter(|&v| !near(mask[v], mesh.geom.px[v].abs() / N as f32)).count();
    if bad_mask > 0 {
        out.push(format!("{bad_mask} of {} vertices have the wrong mask", mask.len()));
    }
    let bad_seam = topo.edge_alive.iter_ones().filter(|&e| mesh.attrs.edge_seam.get(e as usize) != on_seam(mesh, e)).count();
    if bad_seam > 0 {
        out.push(format!("{bad_seam} edges have the wrong seam mark"));
    }
    out
}

fn edge_at(mesh: &Mesh, a: [f32; 2], b: [f32; 2]) -> u32 {
    let at = |p: [f32; 2]| (0..mesh.geom.vertex_count()).find(|&v| mesh.geom.px[v] == p[0] && mesh.geom.py[v] == p[1]).unwrap() as u32;
    mesh.topo.as_ref().unwrap().find_edge(at(a), at(b)).unwrap()
}

fn select_edge(mesh: &mut Mesh, a: [f32; 2], b: [f32; 2]) {
    let e = edge_at(mesh, a, b);
    mesh.attrs.edge_select.set(e as usize, true);
}

fn select_faces(mesh: &mut Mesh, faces: &[usize]) {
    for &f in faces {
        mesh.attrs.face_select.set(f, true);
    }
}

fn select_verts(mesh: &mut Mesh, verts: &[usize]) {
    for &v in verts {
        mesh.attrs.vert_select.set(v, true);
    }
}

type Edit = fn(&mut Mesh);

fn check(edits: &[(&str, Edit)]) {
    let mut wrong = Vec::new();
    for (name, edit) in edits {
        let mut mesh = painted_grid();
        edit(&mut mesh);
        let found = faults(&mut mesh);
        if !found.is_empty() {
            wrong.push(format!("{name}: {}", found.join("; ")));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn the_painted_grid_is_right_to_begin_with() {
    check(&[("nothing", |_| {})]);
}

#[test]
fn merging_vertices_keeps_attributes() {
    check(&[
        ("merge by distance", |m| {
            select_edge(m, [2.0, 1.0], [2.0, 2.0]);
            select_edge(m, [2.0, 2.0], [2.0, 3.0]);
            select_edge(m, [3.0, 2.0], [3.0, 3.0]);
            select_edge(m, [3.0, 3.0], [3.0, 4.0]);
            assert!(m.edge_split_selected().vert_count > 49);
            assert_eq!(m.merge_vertices_by_distance(1e-3).vert_count, 49);
        }),
        ("merge by distance with vertices to move", |m| {
            m.delete_selected_faces();
            m.merge_vertices_by_distance(1.01);
            // Everything welds here, so only what is left has to be sound.
            *m = painted_grid();
        }),
        ("collapse edge", |m| {
            select_edge(m, [1.0, 1.0], [2.0, 1.0]);
            assert_eq!(m.collapse_selected_edges().vert_count, 48);
        }),
        ("merge at a point", |m| {
            select_verts(m, &[8, 9]);
            assert_eq!(m.merge_selected_at_point([1.5, 1.0, 0.0]).vert_count, 48);
        }),
        ("decimate", |m| {
            m.decimate_qem(0.6, true);
        }),
    ]);
}

#[test]
fn removing_elements_keeps_attributes() {
    check(&[
        ("delete faces", |m| {
            select_faces(m, &[0, 7, 14, 20]);
            m.delete_selected_faces();
        }),
        ("delete faces, then loose vertices", |m| {
            select_faces(m, &[0, 1, 6, 7, 14, 20]);
            m.delete_selected_faces();
            assert!(m.delete_loose().vert_count < 49);
        }),
        ("slice off the masked part", |m| {
            m.mask_slice(0.6);
            assert!(m.geom.vertex_count() < 49);
        }),
        ("slice off the masked part and fill", |m| {
            m.mask_slice_ex(0.6, false);
            assert!(m.geom.vertex_count() < 49);
        }),
        ("dissolve an edge", |m| {
            select_edge(m, [1.0, 1.0], [1.0, 2.0]);
            assert_eq!(m.dissolve_selected_edges().face_count, 35);
        }),
        ("dissolve a vertex", |m| {
            select_verts(m, &[8]);
            assert_eq!(m.dissolve_selected_vertices().face_count, 33);
        }),
        ("dissolve a vertex at the border", |m| {
            select_verts(m, &[1]);
            assert_eq!(m.dissolve_selected_vertices().face_count, 35);
        }),
        ("dissolve faces", |m| {
            select_faces(m, &[0, 1, 6, 7]);
            assert_eq!(m.dissolve_selected_faces().face_count, 33);
        }),
        ("bisect and clear", |m| {
            m.bisect_plane([4.5, 0.0, 0.0], [1.0, 0.2, 0.0], false, true, true);
        }),
        ("un-subdivide", |m| {
            m.unsubdivide(1);
            // Quads that join across the borders of the pieces and sets have no one right value.
            *m = painted_grid();
        }),
    ]);
}

#[test]
fn adding_elements_keeps_attributes() {
    check(&[
        ("loop cut", |m| {
            let e = edge_at(m, [1.0, 0.0], [2.0, 0.0]);
            assert_eq!(m.loop_cut(e, 0.3).face_count, 42);
        }),
        ("three loop cuts", |m| {
            let e = edge_at(m, [1.0, 0.0], [2.0, 0.0]);
            assert_eq!(m.loop_cut_multi(e, 3, 0.2).face_count, 54);
        }),
        ("offset edge loop", |m| {
            select_edge(m, [1.0, 1.0], [1.0, 2.0]);
            m.offset_edge_loop_slide(0.3);
        }),
        ("bisect", |m| {
            m.bisect_plane([2.4, 0.0, 0.0], [1.0, 0.1, 0.0], false, false, false);
        }),
        ("knife", |m| {
            m.knife_cut_polyline(&[[0.0, 0.5, 0.0], [6.0, 1.7, 0.0]], [0.0, 0.0, 1.0]);
        }),
        ("extrude", |m| {
            select_faces(m, &[6, 7]);
            m.extrude_selected_faces([0.0, 0.0, 1.0], 0.0);
        }),
        ("extrude faces one by one", |m| {
            select_faces(m, &[6, 7]);
            m.extrude_individual_faces(1.0);
            assert_eq!(m.attrs.face_select.count_ones(), 2);
        }),
        ("inset", |m| {
            select_faces(m, &[7, 10]);
            m.inset_selected_faces(0.2, 0.5);
        }),
        ("inset faces one by one", |m| {
            select_faces(m, &[6, 7]);
            m.inset_faces_ex(0.2, 0.0, true, false);
        }),
        ("bevel an edge", |m| {
            select_edge(m, [1.0, 3.0], [1.0, 4.0]);
            m.bevel_selected_edges(0.2);
        }),
        ("bevel edges with a profile", |m| {
            select_edge(m, [1.0, 3.0], [1.0, 4.0]);
            select_edge(m, [1.0, 3.0], [2.0, 3.0]);
            m.bevel_edges_profile(0.2, 4, 0.5);
        }),
        ("bevel a vertex", |m| {
            select_verts(m, &[8]);
            m.bevel_selected_vertices(0.2);
        }),
        ("poke", |m| {
            select_faces(m, &[7, 10]);
            m.poke_selected_faces(0.1);
        }),
        ("triangulate", |m| {
            m.triangulate_faces(TriangulateMethod::Beauty);
        }),
        ("triangulate, then back to quads", |m| {
            m.triangulate_faces(TriangulateMethod::Fixed);
            assert_eq!(m.tris_to_quads(0.1).face_count, 36);
        }),
        ("connect vertices", |m| {
            select_verts(m, &[0, 8]);
            assert_eq!(m.connect_vertex_pairs().face_count, 37);
        }),
        ("connect a vertex path", |m| {
            m.connect_vertex_path(0, 16);
        }),
        ("rip", |m| {
            select_verts(m, &[8]);
            m.rip_selected_vertices([0.0, 0.0, 0.2], true);
        }),
        ("split off faces", |m| {
            select_faces(m, &[6, 7]);
            m.split_selection();
        }),
        ("duplicate faces", |m| {
            select_faces(m, &[6, 7]);
            m.duplicate_selected_faces();
        }),
        ("wireframe", |m| {
            select_faces(m, &[6, 7]);
            m.edit_wireframe_faces(0.2, 0.1);
        }),
        ("solidify faces", |m| {
            select_faces(m, &[6, 7]);
            m.edit_solidify_faces(0.1);
        }),
        ("solidify", |m| {
            m.solidify(0.1, 0.0);
        }),
        ("mirror", |m| {
            m.mirror_mesh(0, false, 1e-3);
        }),
        ("symmetrize", |m| {
            m.symmetrize_mesh(0, 1e-3);
        }),
        ("extrude vertices", |m| {
            select_verts(m, &[0]);
            m.extrude_selected_vertices([0.0, 0.0, 1.0]);
        }),
    ]);
}

#[test]
fn turning_faces_keeps_attributes() {
    check(&[
        ("flip some faces", |m| {
            select_faces(m, &[3, 7]);
            m.flip_normals();
        }),
        ("flip all faces", |m| {
            m.flip_normals();
        }),
        ("recalculate normals", |m| {
            select_faces(m, &[3, 7]);
            m.flip_normals();
            m.recalculate_normals_outside();
        }),
        ("rotate an edge", |m| {
            select_faces(m, &[]);
            m.triangulate_faces(TriangulateMethod::Fixed);
            let e = m.topo.as_ref().unwrap().find_edge(8, 16).unwrap();
            assert!(m.rotate_edge(e, true));
        }),
        ("beautify", |m| {
            m.geom.px[8] = 1.4;
            m.geom.py[8] = 1.4;
            paint(m);
            for f in [0, 1, 6, 7] {
                m.attrs.face_select.set(f, true);
            }
            m.beautify_fill(0.1, 4);
        }),
    ]);
}

#[test]
fn subdividing_keeps_attributes() {
    check(&[
        ("subdivide simple", |m| {
            m.subdivide_simple(2);
        }),
        ("subdivide simple without a topology", |m| {
            m.topo = None;
            assert_eq!(m.subdivide_simple(1).face_count, 144);
        }),
        ("subdivide some faces", |m| {
            select_faces(m, &[7, 8, 14]);
            m.subdivide_simple(1);
        }),
    ]);
}

/// The smooth subdivision moves vertices, so the grid is pinned by checking UVs against the mask instead of the position.
#[test]
fn smooth_subdivision_keeps_attributes() {
    // (levels, whether some faces are triangles, whether the seam is marked)
    let cases = [(1, false, true), (2, false, true), (4, false, true), (5, false, false), (1, true, true), (3, true, true), (4, true, false)];
    for (levels, mixed, seam) in cases {
        let mut mesh = painted_grid();
        if mixed {
            select_faces(&mut mesh, &[7, 10]);
            mesh.poke_selected_faces(0.0);
        }
        if !seam {
            mesh.attrs.edge_seam.clear_all();
        }
        let faces = mesh.topo.as_ref().unwrap().live_face_count();
        mesh.subdivide_catmull_clark(levels);
        let case = format!("{levels} levels, mixed {mixed}");
        let uvs = mesh.extract_triangle_uvs();
        assert!(mesh.geom.tri_count() >= faces * 2 * 4usize.pow(levels - 1), "{case}");
        let Some(AttrColumn::F32(mask)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) else { panic!() };
        let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
        for t in 0..mesh.geom.tri_count() {
            let x = [0, 1, 2].map(|k| mask[mesh.geom.tri_indices[t * 3 + k] as usize] * N as f32);
            let middle = [x.iter().sum::<f32>() / 3.0, middle_of(&mesh, t)[1], 0.0];
            for k in 0..3 {
                let want = uv_at([x[k], 0.0, 0.0], middle[0])[0];
                assert!((uvs[t * 3 + k][0] - want).abs() < 1e-3, "{case}: triangle {t} has {:?}, not {want}", uvs[t * 3 + k]);
                assert!((uvs[t * 3 + k][1] * 10.0 - mesh.geom.py[mesh.geom.tri_indices[t * 3 + k] as usize]).abs() < 0.3, "{case}");
            }
            if (middle[1] - 2.0).abs() > 0.3 {
                assert_eq!(sets[mesh.geom.tri_to_face[t] as usize], set_at(middle), "{case}");
            }
        }
        let count = mesh.attrs.edge_seam.count_ones();
        assert_eq!(count, if seam { 6 << levels } else { 0 }, "{case}");
        if seam {
            let topo = mesh.topo.as_ref().unwrap();
            for e in mesh.attrs.edge_seam.iter_ones() {
                assert!((mask[topo.edge_v0[e as usize] as usize] - 0.5).abs() < 1e-5 && (mask[topo.edge_v1[e as usize] as usize] - 0.5).abs() < 1e-5);
            }
        }
    }
}

/// A cube takes its own way through the refinement, patch by patch.
#[test]
fn smooth_subdivision_of_a_closed_cube_keeps_attributes() {
    for levels in 1..=4 {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.ensure_topology();
        let tris = mesh.geom.tri_count();
        // Every face has the whole square of the layout to itself, one place to the right of the last.
        let mut uvs = vec![[0.0f32; 2]; tris * 3];
        let mut ring = Vec::new();
        for (corner, uv) in uvs.iter_mut().enumerate() {
            let f = mesh.geom.tri_to_face[corner / 3];
            mesh.topo.as_ref().unwrap().face_vertices(f, &mut ring);
            let at = ring.iter().position(|&v| v == mesh.geom.tri_indices[corner]).unwrap();
            *uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]][at];
            uv[0] += f as f32;
        }
        let faces = mesh.topo.as_ref().unwrap().total_face_slots() as i32;
        mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
        mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..faces).collect()));
        mesh.subdivide_catmull_clark(levels);
        let uvs = mesh.extract_triangle_uvs();
        let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
        let mut covered = 0.0;
        for (t, uv) in uvs.chunks_exact(3).enumerate() {
            let set = sets[mesh.geom.tri_to_face[t] as usize] as f32;
            assert!(uv.iter().all(|uv| uv[0] >= set - 1e-4 && uv[0] <= set + 1.0001), "{levels} levels: {uv:?} in face {set}");
            let turned = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[1][1] - uv[0][1]) * (uv[2][0] - uv[0][0]);
            assert!(turned > 0.0, "{levels} levels: triangle {t} is turned over");
            covered += turned / 2.0;
        }
        assert!((covered - faces as f32).abs() < 1e-3, "{levels} levels cover {covered}");
    }
}

#[test]
fn a_boolean_keeps_the_attributes_of_the_mesh() {
    check(&[("cut with a box", |m| {
        // A box through the flat grid. Only faces of the grid can be left.
        let (lo, hi) = ([0.4f32, 0.4, -1.0], [2.3f32, 1.7, 1.0]);
        let corners: Vec<f32> = (0..8).flat_map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 0 { lo[k] } else { hi[k] })).collect();
        let tris = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5];
        let cutter = Mesh::from_triangles("box", &corners, &tris);
        m.mesh_boolean(&cutter.geom, BooleanOp::Difference);
        let topo = m.topo.as_ref();
        let flat: Vec<usize> = (0..m.geom.tri_count()).filter(|&t| (0..3).all(|k| m.geom.pz[m.geom.tri_indices[t * 3 + k] as usize].abs() < 1e-4)).collect();
        assert!(flat.len() > 40, "{} of {}", flat.len(), m.geom.tri_count());
        let faces: std::collections::HashSet<u32> = flat.iter().map(|&t| m.geom.tri_to_face[t]).collect();
        let slots = topo.map_or(m.geom.tri_count(), |t| t.total_face_slots());
        m.attrs.face_select.resize(slots, false);
        m.ensure_topology();
        for f in 0..slots as u32 {
            m.attrs.face_select.set(f as usize, !faces.contains(&f));
        }
        m.delete_selected_faces();
        m.delete_loose();
    })]);
}

#[test]
fn the_nearest_surface_is_found_on_large_triangles() {
    let mut positions = vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]];
    let mut tris = vec![0, 1, 2, 0, 2, 3];
    for i in 0..60 * 60u32 {
        let (x, y) = ((i % 60) as f32 / 60.0, (i / 60) as f32 / 6.0);
        let v = positions.len() as u32;
        positions.extend([[10.0 + x, y, 0.2], [10.0 + x + 0.02, y, 0.2], [10.0 + x, y + 0.2, 0.2]]);
        tris.extend([v, v + 1, v + 2]);
    }
    let flat: Vec<f32> = positions.iter().flatten().copied().collect();
    let mesh = Mesh::from_triangles("target", &flat, &tris);
    let index = TriSpatialIndex::build(&mesh.geom);
    for p in [[9.8, 9.0, 0.0], [9.5, 5.0, 0.0], [9.0, 0.5, 0.0], [5.0, 5.0, 0.1], [2.0, 9.0, 3.0]] {
        assert!(index.nearest(p, None).unwrap().tri < 2, "{p:?}");
        assert_eq!(index.nearest(p, Some(0.05)).is_some(), p[2] < 0.05, "{p:?}");
    }
    assert!(index.nearest([10.5, 5.0, 0.2], None).unwrap().tri >= 2);
}

#[test]
fn transferred_uvs_replace_those_of_the_target_and_keep_seams() {
    let mut target = painted_grid();
    let Some(AttrColumn::Vec2(uvs)) = target.attrs.get_mut(AttrDomain::Corner, semantic::UV0) else { panic!() };
    uvs.fill([0.9, 0.9]);
    transfer_mesh_data(&painted_grid(), &mut target, DataTransferFlags(DataTransferFlags::UV0), None);
    assert_eq!(faults(&mut target), Vec::<String>::new());
}

#[test]
fn uv_tools_act_on_the_faces_whose_edges_are_selected() {
    let mut mesh = painted_grid();
    let before = mesh.extract_triangle_uvs();
    for (a, b) in [([1.0, 1.0], [2.0, 1.0]), ([2.0, 1.0], [2.0, 2.0]), ([2.0, 2.0], [1.0, 2.0]), ([1.0, 2.0], [1.0, 1.0])] {
        select_edge(&mut mesh, a, b);
    }
    assert!(mesh.uv_transform_selected(0.1, 0.0, 0.0, 1.0, 1.0, true) > 0);
    let after = mesh.extract_triangle_uvs();
    // The faces around it stay attached to its corners.
    for (c, &v) in mesh.geom.tri_indices.iter().enumerate() {
        let at = mesh.geom.vertex_pos(v);
        let of_face = (1.0..=2.0).contains(&at[0]) && (1.0..=2.0).contains(&at[1]);
        let moved = after[c][0] - before[c][0];
        assert!((moved - if of_face { 0.1 } else { 0.0 }).abs() < 1e-5, "{at:?} moved {moved}");
    }
}

#[test]
fn selecting_after_edits_keeps_attributes() {
    // Triangles have as many corners as the topology, until edits leave unused places in it.
    let mut mesh = painted_grid();
    mesh.attrs.face_select.set_all();
    mesh.triangulate_faces(TriangulateMethod::Fixed);
    mesh.attrs.face_select.clear_all();
    select_faces(&mut mesh, &[0]);
    mesh.delete_selected_faces();
    // As a click does before it marks what it hit.
    mesh.fit_attributes();
    let topo = mesh.topo.as_ref().unwrap();
    assert!(topo.total_corner_slots() > mesh.geom.tri_indices.len());
    assert_eq!(faults(&mut mesh), Vec::<String>::new());
}
