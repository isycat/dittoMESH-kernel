use std::sync::Arc;

use super::*;
use crate::primitives;
use crate::rigging::{KeyframeInterp, RigAction};
use crate::scene::Mesh;

/// Turned about a slanted axis, one and a half times as large, and moved.
fn slanted(size: f32) -> [f32; 16] {
    let turn = quat_from_axis_angle([0.48, 0.6, 0.64], 1.1);
    let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|axis| times(quat_rotate(turn, axis), size));
    [x[0], x[1], x[2], 0.0, y[0], y[1], y[2], 0.0, z[0], z[1], z[2], 0.0, 3.0, -2.0, 0.5, 1.0]
}

fn apart(a: V3, b: V3) -> f32 {
    let d = minus(a, b);
    dot(d, d).sqrt()
}

fn shape(mesh: &Mesh) -> Vec<V3> {
    (0..mesh.geom.vertex_count()).map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]).collect()
}

fn assert_moved(before: &[V3], now: &[V3], by: &Move, what: &str) {
    let far = before.iter().zip(now).map(|(b, n)| apart(by.point(*b), *n)).fold(0.0, f32::max);
    assert!(far < 2e-3, "{what}: off by {far}");
}

fn posed_arm() -> (Mesh, Skeleton) {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    let mut bones = Skeleton::new("Rig");
    let root = bones.add_bone("Root", None, [0.0, -1.0, 0.0], [0.1, 0.0, 0.2], 0.4);
    let arm = bones.add_bone("Arm", Some(root), [0.1, 0.0, 0.2], [0.6, 0.8, 0.0], -0.7);
    let mut wave = RigAction::new("Wave");
    wave.add_keyframe(0.0, arm, [0.1, 0.2, 0.0], quat_from_axis_angle([1.0, 0.0, 0.0], 0.5), [1.0; 3], KeyframeInterp::Linear);
    bones.actions.push(Arc::new(wave));
    assert!(bones.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, 6));
    mesh.capture_skin_rest_pose();
    bones.bones[1].pose_rotation = quat_from_axis_angle([0.0, 0.6, 0.8], 0.8);
    bones.bones[1].pose_location = [0.0, 0.1, 0.05];
    (mesh, bones)
}

fn skin(mesh: &mut Mesh, bones: &Skeleton, dual: bool) {
    let pose = bones.evaluate();
    assert!(if dual { mesh.evaluate_skin_dqs(&pose.skin_dqs) } else { mesh.evaluate_skin_lbs(&pose.skin_lbs) });
}

#[test]
fn bones_go_where_the_matrix_takes_them_and_keep_their_pose() {
    for size in [1.0, 1.5] {
        let (_, mut bones) = posed_arm();
        let matrix = slanted(size);
        let by = Move::of(&matrix).unwrap();
        let constraint = BoneConstraint::StretchTo {
            target_pos: [1.0, 1.5, 0.3], volume_preserve: false, bulge_min: 0.0, bulge_max: 9.0, influence: 0.5,
        };
        let limit = BoneConstraint::ChildOf {
            parent_bone: 0, influence: 0.5,
            inverse_offset: BoneTransform { translation: [0.2, 0.1, 0.0], ..BoneTransform::IDENTITY },
        };
        bones.bones[1].constraints.extend([constraint, limit]);
        let (before, clip) = (bones.evaluate(), bones.clip_pose(0, 0.0).unwrap());
        assert!(bones.transform(&matrix));
        let (after, clip_after) = (bones.evaluate(), bones.clip_pose(0, 0.0).unwrap());
        for bone in 0..2 {
            let head = by.point(before.world_transforms[bone].translation);
            assert!(apart(head, after.world_transforms[bone].translation) < 1e-3, "head of {bone} at {size}");
            assert!(apart(by.point(before.world_tails[bone]), after.world_tails[bone]) < 1e-3, "tail of {bone} at {size}");
            assert!(apart(by.point(clip.heads[bone]), clip_after.heads[bone]) < 1e-3, "clip of {bone} at {size}");
            assert!(apart(by.point(clip.tails[bone]), clip_after.tails[bone]) < 1e-3, "clip of {bone} at {size}");
            let side = quat_rotate(before.world_transforms[bone].rotation, [1.0, 0.0, 0.0]);
            let side_after = quat_rotate(after.world_transforms[bone].rotation, [1.0, 0.0, 0.0]);
            assert!(apart(quat_rotate(by.turn, side), side_after) < 1e-3, "roll of {bone} at {size}");
        }
    }
}

#[test]
fn a_posed_mesh_moved_with_its_bones_keeps_its_shape_through_later_poses() {
    for (size, dual) in [(1.0, true), (1.5, true), (1.0, false), (1.5, false)] {
        let (mut mesh, mut bones) = posed_arm();
        let rest = shape(&mesh);
        skin(&mut mesh, &bones, dual);
        // What was changed since the last pose has to come along too.
        mesh.geom.px[7] += 0.05;
        let posed = shape(&mesh);
        let matrix = slanted(size);
        let by = Move::of(&matrix).unwrap();
        let before = bones.clone();
        mesh.begin_edit();
        assert!(mesh.transform_selected_mat4(&matrix) > 0);
        assert!(mesh.skin.transform(&matrix) && bones.transform(&matrix));
        assert!(mesh.end_edit());
        skin(&mut mesh, &bones, dual);
        assert_moved(&posed, &shape(&mesh), &by, &format!("posed as before, size {size}, dual {dual}"));
        let kept = bones.clone();
        bones.reset_pose();
        skin(&mut mesh, &bones, dual);
        let straight = shape(&mesh);
        let changed = rest.iter().zip(&straight).filter(|(b, n)| apart(by.point(**b), **n) > 2e-3).count();
        assert!(changed <= 1, "{changed} vertices are not back at rest");
        skin(&mut mesh, &kept, dual);
        assert_moved(&posed, &shape(&mesh), &by, &format!("posed again, size {size}, dual {dual}"));

        assert!(mesh.undo());
        assert!(shape(&mesh) == posed);
        skin(&mut mesh, &before, dual);
        let still = Move::of(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        assert_moved(&posed, &shape(&mesh), &still, "posed after undo");
    }
}

#[test]
fn a_matrix_that_flattens_space_changes_nothing() {
    let (mut mesh, mut bones) = posed_arm();
    let (skin, before) = (mesh.skin.clone(), bones.clone());
    let mut flat = slanted(1.0);
    flat[8..11].fill(0.0);
    assert!(!bones.transform(&flat) && !mesh.skin.transform(&flat));
    assert!(bones == before && mesh.skin == skin);
}

#[test]
fn a_move_and_the_way_back_leave_a_straight_skeleton_as_it_was() {
    let (_, mut bones) = posed_arm();
    let before = bones.clone();
    let mut matrix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0];
    assert!(bones.transform(&matrix));
    matrix[12] = -2.0;
    assert!(bones.transform(&matrix));
    for (now, then) in bones.bones.iter().zip(&before.bones) {
        assert!(apart(now.head, then.head) < 1e-5 && apart(now.tail, then.tail) < 1e-5);
        assert!((now.roll - then.roll).abs() < 1e-4 && now.pose_location == then.pose_location);
    }
}
