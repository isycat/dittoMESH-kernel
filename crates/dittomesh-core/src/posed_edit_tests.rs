//! Edits of a mesh that follows bones or has shape keys must outlast the next pose or slider.

use crate::sculpt::{BrushKind, BrushParams};
use crate::primitives;
use crate::rigging::{Skeleton, quat_from_axis_angle};
use crate::scene::{Mesh, MeshMode};

const TURN: [f32; 16] = [0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.5, -2.0, 1.0];

fn at(mesh: &Mesh, v: usize) -> [f32; 3] {
    [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]
}

fn shape(mesh: &Mesh) -> Vec<[f32; 3]> {
    (0..mesh.geom.vertex_count()).map(|v| at(mesh, v)).collect()
}

fn turned(p: [f32; 3]) -> [f32; 3] {
    [3.0 - p[1], 0.5 + p[0], p[2] - 2.0]
}

fn assert_close(a: &[[f32; 3]], b: &[[f32; 3]], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let far = a.iter().zip(b).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max)).fold(0.0, f32::max);
    assert!(far < 1e-3, "{what}: off by {far}");
}

fn bound_ball() -> (Mesh, Skeleton) {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    let mut bones = Skeleton::new("Rig");
    let lower = bones.add_bone("Lower", None, [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], 0.0);
    bones.add_bone("Upper", Some(lower), [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
    assert!(bones.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, 4));
    mesh.capture_skin_rest_pose();
    (mesh, bones)
}

fn pose(mesh: &mut Mesh, bones: &mut Skeleton, angle: f32) {
    bones.bones[1].pose_rotation = quat_from_axis_angle([0.0, 0.0, 1.0], angle);
    assert!(mesh.evaluate_skin_dqs(&bones.evaluate().skin_dqs));
}

fn stroke(mesh: &mut Mesh, dyntopo: bool) {
    mesh.set_mode(MeshMode::Sculpt);
    let top = (0..mesh.geom.vertex_count()).max_by(|&a, &b| mesh.geom.py[a].total_cmp(&mesh.geom.py[b])).unwrap();
    let center = at(mesh, top);
    mesh.begin_sculpt_stroke(BrushKind::Draw, center);
    if dyntopo {
        mesh.dyntopo_refine_in_sphere(center, 0.4, 0.03);
    }
    let params = BrushParams { kind: BrushKind::Draw, radius: 0.4, strength: 0.5, ..BrushParams::default() };
    mesh.sculpt_dab(center, [0.0, 1.0, 0.0], params);
    mesh.end_sculpt_stroke();
}

#[test]
fn a_stroke_and_a_move_outlast_the_next_pose() {
    let (mut mesh, mut bones) = bound_ball();
    stroke(&mut mesh, false);
    pose(&mut mesh, &mut bones, 0.0);
    let sculpted = shape(&mesh);
    assert!(sculpted.iter().any(|p| p[1] > 1.01), "the first pose after binding lost the stroke");
    pose(&mut mesh, &mut bones, 0.9);
    assert!(mesh.transform_selected_mat4(&TURN) > 0);
    stroke(&mut mesh, false);
    let edited = shape(&mesh);
    pose(&mut mesh, &mut bones, 0.9);
    assert_close(&shape(&mesh), &edited, "posing as before changed the edited mesh");
    pose(&mut mesh, &mut bones, 0.2);
    pose(&mut mesh, &mut bones, 0.9);
    assert_close(&shape(&mesh), &edited, "the edits did not follow the bone and come back");
}

#[test]
fn a_mesh_with_new_vertices_goes_on_following_its_bones() {
    let (mut mesh, mut bones) = bound_ball();
    pose(&mut mesh, &mut bones, 0.7);
    let before = mesh.geom.vertex_count();
    stroke(&mut mesh, true);
    assert_ne!(mesh.geom.vertex_count(), before);
    let edited = shape(&mesh);
    pose(&mut mesh, &mut bones, 0.7);
    assert_close(&shape(&mesh), &edited, "posing as before changed the mesh");
    pose(&mut mesh, &mut bones, 0.0);
    assert!(shape(&mesh).iter().zip(&edited).any(|(a, b)| (a[0] - b[0]).abs() > 0.1), "the mesh stopped following");
}

#[test]
fn undo_of_a_pose_after_an_edit_gives_both_states_back() {
    let (mut mesh, mut bones) = bound_ball();
    pose(&mut mesh, &mut bones, 0.5);
    let posed = shape(&mesh);
    stroke(&mut mesh, false);
    let edited = shape(&mesh);
    mesh.begin_edit();
    pose(&mut mesh, &mut bones, 0.0);
    assert!(mesh.end_edit());
    let straight = shape(&mesh);
    assert!(mesh.undo());
    assert!(shape(&mesh) == edited);
    assert!(mesh.undo());
    assert!(shape(&mesh) == posed);
    pose(&mut mesh, &mut bones, 0.5);
    assert_close(&shape(&mesh), &posed, "the undone stroke came back with the pose");
    assert!(mesh.redo() && mesh.redo());
    assert!(shape(&mesh) == straight);
}

#[test]
fn painting_weights_does_not_change_the_shape_at_rest() {
    let (mut mesh, mut bones) = bound_ball();
    pose(&mut mesh, &mut bones, 0.0);
    let straight = shape(&mesh);
    pose(&mut mesh, &mut bones, 0.8);
    let count = mesh.geom.vertex_count();
    for v in 0..count as u32 / 2 {
        crate::skin::SkinData::set_vertex_weight(&mut mesh.attrs, count, v, 1, 0.5);
    }
    pose(&mut mesh, &mut bones, 0.0);
    assert_close(&shape(&mesh), &straight, "painted weights moved the mesh at rest");
}

/// Building the index sorts the vertices, which the shape at rest did not follow.
#[test]
fn the_first_stroke_on_a_bound_mesh_does_not_scramble_the_next_pose() {
    let (mut mesh, mut bones) = bound_ball();
    mesh.pbvh.invalidate();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    let before = shape(&mesh);
    pose(&mut mesh, &mut bones, 0.0);
    assert_close(&shape(&mesh), &before, "posing at rest scrambled the mesh");
}

#[test]
fn the_sculpt_index_follows_a_pose() {
    let (mut mesh, mut bones) = bound_ball();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    pose(&mut mesh, &mut bones, 1.2);
    assert!(!mesh.pbvh.valid, "the index still has the boxes of the shape before the pose");
}

fn keyed_ball() -> (Mesh, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let mut mesh = primitives::make_icosphere(1.0, 3);
    let basis = shape(&mesh);
    mesh.shape_keys.capture_basis(&mesh.geom);
    for x in &mut mesh.geom.px {
        *x *= 1.5;
    }
    let wide = shape(&mesh);
    mesh.add_shape_key_from_current("Wide");
    (mesh, basis, wide)
}

#[test]
fn a_captured_key_is_not_baked_into_the_basis() {
    let (mut mesh, basis, wide) = keyed_ball();
    mesh.shape_keys.set_weight(0, 0.0);
    assert!(mesh.evaluate_shape_keys());
    assert_close(&shape(&mesh), &basis, "weight 0 is the basis");
    mesh.shape_keys.set_weight(0, 1.0);
    assert!(mesh.evaluate_shape_keys());
    assert_close(&shape(&mesh), &wide, "weight 1 is the key");
}

#[test]
fn shape_keys_follow_a_moved_and_turned_object() {
    for drag in [false, true] {
        let (mut mesh, basis, wide) = keyed_ball();
        let position = mesh.undo.position();
        if drag {
            let mut session = std::mem::take(&mut mesh.transform_session);
            session.begin(&mesh);
            session.update(&mut mesh, &TURN);
            assert!(session.end(&mut mesh));
            mesh.transform_session = session;
        } else {
            assert!(mesh.transform_selected_mat4(&TURN) > 0);
        }
        assert_eq!(mesh.undo.position(), position + 1);
        let check = |mesh: &mut Mesh, place: fn([f32; 3]) -> [f32; 3], what: &str| {
            for (weight, plain) in [(1.0, &wide), (0.0, &basis)] {
                mesh.shape_keys.set_weight(0, weight);
                assert!(mesh.evaluate_shape_keys());
                assert_close(&shape(mesh), &plain.iter().map(|&p| place(p)).collect::<Vec<_>>(), what);
            }
        };
        mesh.begin_edit();
        check(&mut mesh, turned, "after the move");
        mesh.end_edit();
        assert!(mesh.seek_history(position));
        assert_close(&shape(&mesh), &wide, "undo");
        check(&mut mesh, |p| p, "after undoing the move");
    }
}

#[test]
fn sculpting_that_no_key_holds_outlasts_the_slider() {
    let (mut mesh, _, _) = keyed_ball();
    mesh.shape_keys.set_weight(0, 0.5);
    assert!(mesh.evaluate_shape_keys());
    let plain = shape(&mesh);
    stroke(&mut mesh, false);
    let sculpted = shape(&mesh);
    assert!(plain != sculpted);
    mesh.shape_keys.set_weight(0, 0.0);
    assert!(mesh.evaluate_shape_keys());
    mesh.shape_keys.set_weight(0, 0.5);
    assert!(mesh.evaluate_shape_keys());
    assert_close(&shape(&mesh), &sculpted, "the stroke is gone");
}

#[test]
fn a_file_keeps_what_was_edited_since_the_last_pose_and_slider() {
    let (mut mesh, mut bones) = bound_ball();
    mesh.shape_keys.capture_basis(&mesh.geom);
    pose(&mut mesh, &mut bones, 0.6);
    assert!(mesh.transform_selected_mat4(&TURN) > 0);
    stroke(&mut mesh, false);
    let edited = shape(&mesh);
    let mut scene = crate::scene::Scene::new();
    let (ids, _) = crate::io_d3d::import_d3d(&mut scene, &crate::io_d3d::export_d3d(&[&mesh], &[])).unwrap();
    let loaded = scene.get_mut(ids[0]).unwrap();
    assert!(loaded.evaluate_shape_keys());
    assert_close(&shape(loaded), &edited, "a slider after loading");
    pose(loaded, &mut bones, 0.0);
    pose(loaded, &mut bones, 0.6);
    assert_close(&shape(loaded), &edited, "a pose after loading");
}

#[test]
fn a_retired_bone_takes_no_weights_and_leaves_its_own_to_its_parent() {
    let (mut mesh, mut bones) = bound_ball();
    let tip = bones.add_bone("Tip", Some(1), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
    assert!(bones.retire_bone(1));
    assert_eq!(bones.bones[tip as usize].parent, Some(0));
    let before = shape(&mesh);
    bones.bones[0].pose_location = [2.0, 0.0, 0.0];
    assert!(mesh.evaluate_skin_dqs(&bones.evaluate().skin_dqs));
    let now = shape(&mesh);
    let by = [0, 1, 2].map(|k| now[0][k] - before[0][k]);
    assert!((by.iter().map(|d| d * d).sum::<f32>().sqrt() - 2.0).abs() < 1e-3);
    let along: Vec<_> = before.iter().map(|p| [0, 1, 2].map(|k| p[k] + by[k])).collect();
    assert_close(&shape(&mesh), &along, "part of the mesh stayed behind");
    assert!(bones.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, 4));
    let (indices, weights) = crate::skin_rest::influences(&mesh.attrs, before.len()).unwrap();
    assert!(indices.iter().zip(weights).all(|(i, w)| (0..4).all(|k| w[k] == 0.0 || i[k] != 1)));
}

#[test]
fn weight_colors_are_drawn_without_touching_the_colors_of_the_mesh() {
    let mut mesh = primitives::make_icosphere(1.0, 1);
    let count = mesh.geom.vertex_count();
    let color = |mesh: &mut Mesh| {
        mesh.sync_moonshine_render_buffer();
        let packed = mesh.geom.moonshine_vertices[0];
        mesh.dirty.clear_gpu_dirty_ranges();
        format!("{packed:?}")
    };
    let paint = |mesh: &mut Mesh, value: [f32; 4]| {
        use crate::attr::{AttrColumn, AttrDomain, semantic};
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(vec![value; count]));
        mesh.note_new_colors();
    };
    paint(&mut mesh, [1.0, 0.0, 0.0, 1.0]);
    let own = color(&mut mesh);
    let step = mesh.dirty.attribute_generation;
    mesh.show_weight_colors(None);
    assert_eq!(mesh.dirty.attribute_generation, step, "nothing to clear is no change");
    mesh.show_weight_colors(Some(vec![[0.0, 0.0, 1.0, 1.0]; count]));
    let weights = color(&mut mesh);
    assert_ne!(weights, own);
    assert_eq!(mesh.attrs.color0_vertex().unwrap()[0], [1.0, 0.0, 0.0, 1.0]);
    mesh.show_weight_colors(None);
    assert_eq!(color(&mut mesh), own);
}

#[test]
fn hidden_colors_leave_the_mask_and_the_weights() {
    use crate::attr::{AttrColumn, AttrDomain, semantic};
    const WHITE: u32 = 0xFFFF_FFFF;
    let mut mesh = primitives::make_icosphere(1.0, 1);
    let count = mesh.geom.vertex_count();
    let red = AttrColumn::Vec4(vec![[1.0, 0.0, 0.0, 1.0]; count]);
    let color = |mesh: &mut Mesh| {
        let mut surface = crate::viewport::SurfaceRenderCache::default();
        surface.sync_with_modifiers(mesh);
        surface.vertices[0].unorm8_color
    };
    mesh.show_colors(false);
    mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, red);
    mesh.note_new_colors();
    assert_eq!(color(&mut mesh), WHITE);
    mesh.show_colors(true);
    let own = color(&mut mesh);
    assert_ne!(own, WHITE);

    mesh.show_colors(false);
    let step = mesh.dirty.attribute_generation;
    mesh.show_colors(false);
    assert_eq!(mesh.dirty.attribute_generation, step, "nothing to hide is no change");
    assert_eq!(color(&mut mesh), WHITE);
    assert_eq!(mesh.attrs.color0_vertex().unwrap()[0], [1.0, 0.0, 0.0, 1.0]);

    let mut plain = primitives::make_icosphere(1.0, 1);
    for mesh in [&mut mesh, &mut plain] {
        mesh.mask_fill(1.0);
    }
    let masked = color(&mut mesh);
    assert!(masked != WHITE && masked == color(&mut plain), "the mask shows as on a mesh without colors");
    mesh.mask_fill(0.0);

    mesh.show_weight_colors(Some(vec![[0.0, 0.0, 1.0, 1.0]; count]));
    assert_ne!(color(&mut mesh), WHITE);
    mesh.show_weight_colors(None);

    mesh.modifiers.push("Mirror", crate::modifiers::Modifier::Mirror { axis: 0, bisect: false, weld_threshold: 1e-4 });
    assert_eq!(color(&mut mesh), WHITE);
    mesh.show_colors(true);
    assert_eq!(color(&mut mesh), own);
}
