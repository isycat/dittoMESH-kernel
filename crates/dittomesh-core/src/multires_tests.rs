//! What the levels of a mesh keep when it moves between them, and when they are made or changed.

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::primitives;
use crate::scene::Mesh;

fn positions(mesh: &Mesh) -> Vec<[f32; 3]> {
    (0..mesh.geom.vertex_count()).map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]).collect()
}

fn farthest(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max)).fold(0.0, f32::max)
}

/// The corners of each triangle in space, in an order that does not depend on any number.
fn soup(mesh: &Mesh) -> Vec<Vec<[i32; 3]>> {
    let at = positions(mesh);
    let mut triangles: Vec<Vec<[i32; 3]>> = mesh
        .geom
        .tri_indices
        .chunks_exact(3)
        .map(|t| {
            let mut t: Vec<[i32; 3]> = t.iter().map(|&v| at[v as usize].map(|x| (x * 1e4).round() as i32)).collect();
            let first = (0..3).min_by_key(|&k| t[k]).unwrap();
            t.rotate_left(first);
            t
        })
        .collect();
    triangles.sort();
    triangles
}

fn longest_edge(mesh: &Mesh) -> f32 {
    let at = positions(mesh);
    let edges = mesh.geom.tri_indices.chunks_exact(3).flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]);
    edges.map(|(a, b)| (0..3).map(|k| (at[a as usize][k] - at[b as usize][k]).powi(2)).sum::<f32>().sqrt()).fold(0.0, f32::max)
}

fn two_levels() -> Mesh {
    let mut mesh = primitives::make_cube(2.0);
    mesh.multires_add_level();
    mesh.multires_add_level();
    mesh
}

#[test]
fn conforming_or_applying_the_base_keeps_it_and_the_sculpt() {
    for apply in [false, true] {
        for level in 0..=2 {
            let mut mesh = two_levels();
            mesh.geom.py[0] += 0.4;
            mesh.geom.px[60] += 0.2;
            let top = positions(&mesh);
            assert!(mesh.multires_switch_level(level));
            assert!(if apply { mesh.multires_apply_base() } else { mesh.multires_conform_base() });
            assert_eq!(mesh.multires.active_level, level);
            assert!(mesh.multires_switch_level(0));
            if !apply {
                assert!(farthest(&positions(&mesh), &top[..8]) < 1e-4, "the base from level {level}");
            }
            let base = positions(&mesh);
            assert!(mesh.multires_switch_level(2));
            assert!(farthest(&positions(&mesh), &top) < 1e-3, "the sculpt from level {level}, apply {apply}");
            assert!(mesh.multires_switch_level(0));
            assert!(farthest(&positions(&mesh), &base) < 1e-5);
        }
    }
}

#[test]
fn changes_below_reach_the_sculpt_before_the_base_conforms_to_it() {
    let mut mesh = two_levels();
    mesh.multires_switch_level(0);
    mesh.geom.px.iter_mut().for_each(|x| *x += 5.0);
    assert!(mesh.multires_conform_base());
    assert!(mesh.geom.px.iter().all(|&x| x > 3.0), "the base went back to where the sculpt was: {:?}", mesh.geom.px);
    mesh.multires_switch_level(2);
    assert!(mesh.geom.px.iter().all(|&x| x > 3.0));
}

#[test]
fn rebuilt_levels_keep_the_shape_and_can_be_left_and_entered() {
    let mut mesh = primitives::make_cube(2.0);
    mesh.subdivide_catmull_clark(4);
    for v in 0..mesh.geom.vertex_count() {
        mesh.geom.py[v] += 0.6 * (mesh.geom.px[v] * 5.0).sin();
    }
    // Numbers that a subdivision would not give.
    let given = mesh.geom.px.clone();
    mesh.ensure_pbvh(true);
    assert_ne!(mesh.geom.px, given);
    mesh.ensure_topology();
    let faces = mesh.topo.as_ref().unwrap().live_face_count() as i32;
    let vertices = mesh.geom.vertex_count();
    let height: Vec<f32> = mesh.geom.py.clone();
    mesh.attrs.set_column(AttrDomain::Vertex, "height", AttrColumn::F32(height));
    mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..faces).collect()));
    mesh.sculpt_layer_add("Pores");
    let (before, longest) = (soup(&mesh), longest_edge(&mesh));

    assert_eq!(mesh.multires_rebuild_subdivisions(8), 4);
    assert_eq!((mesh.multires_level_count(), mesh.multires.active_level), (5, 4));
    assert_eq!(mesh.geom.vertex_count(), vertices);
    assert_eq!(soup(&mesh), before);
    assert_eq!(mesh.attrs.get_f32(AttrDomain::Vertex, "height").unwrap(), mesh.geom.py);
    assert_eq!(mesh.sculpt_layers.base_py, mesh.geom.py);
    let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
    let mut sets = sets.clone();
    sets.sort_unstable();
    assert_eq!(sets, (0..faces).collect::<Vec<_>>());

    let placed = positions(&mesh);
    assert!(mesh.multires_switch_level(0));
    assert_eq!(mesh.geom.vertex_count(), 8);
    assert!(mesh.multires_switch_level(4));
    assert!(farthest(&positions(&mesh), &placed) < 1e-4);
    assert!((longest_edge(&mesh) - longest).abs() < 1e-3, "triangles between vertices that lie apart");
}

#[test]
fn a_mesh_that_is_no_subdivision_is_left_alone() {
    let mut mesh = primitives::make_icosphere(1.0, 2);
    let before = positions(&mesh);
    assert_eq!(mesh.multires_rebuild_subdivisions(4), 0);
    assert!(!mesh.multires.is_active());
    assert_eq!(positions(&mesh), before);
}

fn corner_uvs(mesh: &Mesh) -> Vec<[f32; 2]> {
    match mesh.attrs.get(AttrDomain::Corner, semantic::UV0) {
        Some(AttrColumn::Vec2(uvs)) => uvs.clone(),
        _ => panic!("no corner UVs"),
    }
}

#[test]
fn masks_groups_uvs_and_flags_follow_to_a_new_level() {
    let mut mesh = primitives::make_grid(2.0, 2.0, 4, 4);
    mesh.ensure_topology();
    let (vc, faces) = (mesh.geom.vertex_count(), mesh.topo.as_ref().unwrap().total_face_slots());
    let edges = mesh.topo.as_ref().unwrap().total_edge_slots();
    mesh.attrs.ensure_sculpt_mask(vc).fill(1.0);
    mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..faces as i32).collect()));
    mesh.attrs.face_hide.resize(faces, false);
    mesh.attrs.face_hide.set(3, true);
    mesh.attrs.edge_seam.resize(edges, false);
    mesh.attrs.edge_seam.set(5, true);
    let uvs = mesh.geom.tri_indices.iter().map(|&v| [mesh.geom.px[v as usize], mesh.geom.pz[v as usize]]).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));

    mesh.multires_add_level();
    let topo = mesh.topo.as_ref().unwrap();
    assert!(mesh.attrs.sculpt_mask().unwrap().iter().all(|&m| m == 1.0));
    let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
    assert_eq!(*sets, (0..faces as i32 * 4).map(|f| f / 4).collect::<Vec<_>>());
    assert_eq!(mesh.attrs.face_hide.iter_ones().collect::<Vec<_>>(), [12, 13, 14, 15]);
    assert_eq!(mesh.attrs.edge_seam.count_ones(), 2);
    assert_eq!(mesh.attrs.edge_seam.len(), topo.total_edge_slots());
    let uvs = corner_uvs(&mesh);
    assert_eq!(uvs.len(), mesh.geom.tri_indices.len());
    for (uv, &v) in uvs.iter().zip(&mesh.geom.tri_indices) {
        // Only the border shrinks when a flat grid is subdivided.
        let at = [mesh.geom.px[v as usize], mesh.geom.pz[v as usize]];
        assert!((uv[0] - at[0]).abs() < 0.2 && (uv[1] - at[1]).abs() < 0.2, "{uv:?} at {at:?}");
    }
}

#[test]
fn a_mask_painted_on_a_fine_level_survives_a_visit_to_a_coarse_one() {
    let mut mesh = two_levels();
    let vc = mesh.geom.vertex_count();
    let painted: Vec<f32> = (0..vc).map(|v| (v % 7) as f32 / 7.0).collect();
    mesh.attrs.ensure_sculpt_mask(vc).copy_from_slice(&painted);
    let uvs: Vec<[f32; 2]> = (0..mesh.geom.tri_indices.len()).map(|c| [c as f32, 0.5]).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs.clone()));
    let faces = mesh.topo.as_ref().unwrap().total_face_slots();
    mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..faces as i32).collect()));

    mesh.multires_switch_level(0);
    assert_eq!(mesh.attrs.sculpt_mask().unwrap(), &painted[..8]);
    mesh.multires_switch_level(2);
    assert_eq!(mesh.attrs.sculpt_mask().unwrap(), &painted);
    assert_eq!(corner_uvs(&mesh), uvs);

    // A change below reaches the fine level where it was made, and nowhere else.
    mesh.multires_switch_level(0);
    mesh.attrs.ensure_sculpt_mask(8)[0] = 1.0;
    let Some(AttrColumn::I32(sets)) = mesh.attrs.columns.get_mut(&(AttrDomain::Face, semantic::FACE_SET.to_string())) else { panic!() };
    sets[2] = 500;
    mesh.multires_switch_level(2);
    let mask = mesh.attrs.sculpt_mask().unwrap();
    assert_eq!(mask[0], 1.0);
    assert_eq!(mask[1..8], painted[1..8]);
    let kept = mask.iter().zip(&painted).filter(|(a, b)| a == b).count();
    assert!(kept > vc / 2 && kept < vc, "{kept} of {vc} kept");
    let Some(AttrColumn::I32(sets)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
    for (face, &set) in sets.iter().enumerate() {
        assert_eq!(set, if face / 16 == 2 { 500 } else { face as i32 });
    }
}

#[test]
fn a_mask_that_is_cleared_below_is_cleared_above() {
    let mut mesh = two_levels();
    let vc = mesh.geom.vertex_count();
    mesh.attrs.ensure_sculpt_mask(vc).fill(1.0);
    mesh.multires_switch_level(1);
    mesh.mask_clear();
    mesh.multires_switch_level(2);
    assert!(mesh.attrs.sculpt_mask().is_none_or(|mask| mask.iter().all(|&m| m == 0.0)));
}

#[test]
fn undoing_a_change_of_level_brings_the_mask_back() {
    let mut mesh = two_levels();
    let vc = mesh.geom.vertex_count();
    let painted: Vec<f32> = (0..vc).map(|v| (v % 5) as f32 / 5.0).collect();
    mesh.attrs.ensure_sculpt_mask(vc).copy_from_slice(&painted);
    mesh.begin_edit();
    mesh.multires_switch_level(0);
    mesh.end_edit();
    assert!(mesh.undo());
    assert_eq!(mesh.attrs.sculpt_mask().unwrap(), &painted);
    assert!(mesh.redo());
    mesh.multires_switch_level(2);
    assert_eq!(mesh.attrs.sculpt_mask().unwrap(), &painted);
}
