use super::*;
use crate::io_d3d::{export_d3d, import_d3d};
use crate::io_scene::{export_fbx_binary, export_glb_scene, import_fbx_binary, import_glb_scene};
use crate::primitives::{make_cube, make_grid};
use crate::scene::Scene;
use crate::viewport::SurfaceRenderCache;

/// A cube that is shaded like a ball, which its angles would never give.
fn round_cube() -> Mesh {
    let mut mesh = make_cube(2.0);
    let normals: Vec<V3> = mesh.geom.tri_indices.iter().map(|&v| unit(mesh.geom.vertex_pos(v)).unwrap()).collect();
    keep_imported(&mut mesh, &normals);
    mesh
}

fn saved(mesh: &Mesh) -> Mesh {
    let mut scene = Scene::default();
    let ids = import_d3d(&mut scene, &export_d3d(&[mesh], &[])).unwrap().0;
    scene.meshes.remove(&ids[0]).unwrap()
}

fn assert_round(mesh: &Mesh, what: &str) {
    let own = codes(&mesh.geom, &mesh.attrs).unwrap_or_else(|| panic!("{what}: no normals of its own"));
    assert!(own.iter().all(|&code| code != 0), "{what}: some corners lost theirs");
    for (n, &v) in mesh.shown_corner_normals().iter().zip(&mesh.geom.tri_indices) {
        let round = unit(mesh.geom.vertex_pos(v)).unwrap();
        assert!(dot(*n, round) > 0.9999, "{what}: {n:?} instead of {round:?}");
    }
}

fn near(a: &[V3], b: &[V3]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| dot(*a, *b) > 0.9999)
}

/// What the view draws at every triangle corner: the vertex in the mesh, and the normal.
fn drawn(cache: &SurfaceRenderCache) -> Vec<(u32, V3)> {
    let normal = |packed| crate::viewport::unpack_oct_normal(packed);
    cache.tri_indices.iter().map(|&v| (cache.source_verts[v as usize], normal(cache.vertices[v as usize].oct_normal))).collect()
}

#[test]
fn numbers_hold_any_direction_whichever_corner_is_first() {
    let p = [[0.0, 0.0, 0.0], [2.0, 0.1, 0.3], [0.4, 1.5, -0.2]];
    let tri: Vec<f32> = p.concat();
    for step in 0..500u32 {
        let (a, b) = (step as f32 * 2.399, step as f32 / 250.0 - 1.0);
        let r = (1.0 - b * b).max(0.0).sqrt();
        let n = [a.cos() * r, a.sin() * r, b];
        for order in [[0, 1, 2], [1, 2, 0]] {
            let mesh = Mesh::from_triangles("t", &tri, &order);
            let codes = codes_for(&mesh.geom, &[n; 3]);
            assert!(codes.iter().all(|&code| code != 0));
            for m in normals_of(&mesh.geom, &codes) {
                assert!(dot(m, n) > 0.999_999, "{m:?} instead of {n:?}");
            }
        }
        let first = codes_for(&Mesh::from_triangles("t", &tri, &[0, 1, 2]).geom, &[n; 3]);
        let turned = codes_for(&Mesh::from_triangles("t", &tri, &[1, 2, 0]).geom, &[n; 3]);
        assert_eq!([first[1], first[2], first[0]], turned[..]);
    }
}

#[test]
fn a_mesh_that_looks_the_same_without_keeps_none() {
    let mut cube = make_cube(2.0);
    let shaded = cube.shown_corner_normals();
    keep_imported(&mut cube, &shaded);
    assert!(codes(&cube.geom, &cube.attrs).is_none());
    assert_round(&round_cube(), "imported");
}

#[test]
fn files_keep_the_shading() {
    let mesh = round_cube();
    let flat = make_cube(2.0);
    let fbx = |mesh: &Mesh| import_fbx_binary(&export_fbx_binary(mesh, None)).unwrap().mesh;
    let glb = |mesh: &Mesh| import_glb_scene(&export_glb_scene(mesh, None, &[])).unwrap().mesh;
    let d3d = |mesh: &Mesh| saved(mesh);
    for (name, read) in [("fbx", &fbx as &dyn Fn(&Mesh) -> Mesh), ("glb", &glb), ("d3d", &d3d)] {
        assert_round(&read(&mesh), name);
        let flat_again = read(&flat);
        for (n, t) in flat_again.shown_corner_normals().iter().zip(0..) {
            let [a, b, c] = around(&flat_again.geom, t / 3 * 3);
            assert!(dot(*n, unit(cross(sub(b, a), sub(c, a))).unwrap()) > 0.9999, "{name}: a cube stays a cube");
        }
    }
}

#[test]
fn they_turn_with_the_mesh_and_mirror_with_it() {
    let mut mesh = round_cube();
    let (s, c) = 0.7f32.sin_cos();
    mesh.transform = [c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    crate::data_transfer::apply_mesh_transform(&mut mesh);
    assert_round(&mesh, "turned and mirrored");
    for v in 0..mesh.geom.vertex_count() {
        let [x, y, z] = mesh.geom.vertex_pos(v as u32);
        (mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]) = (z, x, y);
    }
    assert_round(&mesh, "moved without anyone telling");
}

#[test]
fn a_drag_shows_what_a_rebuild_shows() {
    let mut mesh = make_grid(2.0, 2.0, 12, 12);
    // Creased along x = 0 though it is flat, and leaning elsewhere.
    let normals: Vec<V3> = (0..mesh.geom.tri_indices.len())
        .map(|corner| {
            let middle: f32 = around(&mesh.geom, corner).iter().map(|p| p[0]).sum();
            unit([if middle < 0.0 { -0.5 } else { 0.5 }, 1.0, 0.1]).unwrap()
        })
        .collect();
    keep_imported(&mut mesh, &normals);
    let mut cache = SurfaceRenderCache::default();
    cache.sync(&mut mesh);
    assert!(near(&drawn(&cache).iter().map(|d| d.1).collect::<Vec<_>>(), &normals));
    for few in [true, false] {
        let moved: Vec<u32> = (0..mesh.geom.vertex_count() as u32).filter(|v| !few || *v < 20).collect();
        for &v in &moved {
            mesh.geom.py[v as usize] += 0.05 * (v % 5) as f32;
            mesh.dirty.mark_vertex_range(v, 1, crate::dirty::DirtyFlags::POSITIONS.union(crate::dirty::DirtyFlags::RENDER_PACKED));
        }
        cache.sync_changes(&mut mesh);
        let dragged = drawn(&cache);
        let mut fresh = SurfaceRenderCache::default();
        fresh.sync(&mut mesh);
        for (a, b) in dragged.iter().zip(drawn(&fresh)) {
            assert!(a.0 == b.0 && dot(a.1, b.1) > 0.9999, "{a:?} instead of {b:?}");
        }
        assert!(!near(&dragged.iter().map(|d| d.1).collect::<Vec<_>>(), &normals), "they bend along");
    }
}

#[test]
fn edits_keep_them_where_the_faces_are_still_there() {
    let mut mesh = round_cube();
    mesh.ensure_topology();
    mesh.attrs.face_select.set(0, true);
    mesh.delete_selected_faces();
    assert_round(&mesh, "a face deleted");

    let mut mesh = round_cube();
    mesh.ensure_topology();
    mesh.attrs.face_select.set(0, true);
    let kept = mesh.geom.tri_count();
    mesh.extrude_selected_faces([0.0; 3], 0.5);
    let own = codes(&mesh.geom, &mesh.attrs).unwrap();
    let with = own.chunks_exact(3).filter(|corners| !corners.contains(&0)).count();
    assert!(with >= kept - 2 && with < mesh.geom.tri_count(), "{with} of {} triangles", mesh.geom.tri_count());
    assert!(mesh.shown_corner_normals().iter().all(|n| (dot(*n, *n) - 1.0).abs() < 1e-3));

    mesh.shade_faces(false);
    assert!(codes(&mesh.geom, &mesh.attrs).is_some(), "only the selected faces");
    mesh.attrs.face_select.clear_all();
    mesh.shade_faces(false);
    assert!(codes(&mesh.geom, &mesh.attrs).is_none());
}

#[test]
fn welding_the_seams_of_a_file_leaves_the_shading() {
    // Six separate sides, as in a file with a vertex for each side.
    let cube = make_cube(2.0);
    let points: Vec<f32> = cube.geom.tri_indices.iter().flat_map(|&v| cube.geom.vertex_pos(v)).collect();
    let mut mesh = Mesh::from_triangles("sides", &points, &(0..36).collect::<Vec<u32>>());
    let normals: Vec<V3> = points.as_chunks::<3>().0.iter().map(|p| unit(*p).unwrap()).collect();
    keep_imported(&mut mesh, &normals);
    assert_round(&mesh, "in pieces");
    mesh.merge_vertices_by_distance(1e-4);
    assert_eq!(mesh.geom.vertex_count(), 8);
    assert_round(&mesh, "welded");
    let shared = codes(&mesh.geom, &mesh.attrs).unwrap().iter().filter(|&&code| code >> (2 * HALF_BITS) != 0).count();
    assert_eq!(shared, 36, "corners at one vertex go together from now on");
}

#[test]
fn finer_levels_are_smooth_and_the_way_back_brings_them_back() {
    let mut mesh = round_cube();
    mesh.ensure_topology();
    let before = mesh.shown_corner_normals();
    mesh.multires_add_level();
    mesh.multires_add_level();
    assert!(codes(&mesh.geom, &mesh.attrs).is_none_or(|codes| codes.iter().all(|&code| code == 0)));
    mesh.multires_switch_level(0);
    assert!(near(&mesh.shown_corner_normals(), &before));
    mesh.multires_switch_level(2);
    let mut again = saved(&mesh);
    again.multires_switch_level(0);
    assert_round(&again, "saved on a finer level");
}
