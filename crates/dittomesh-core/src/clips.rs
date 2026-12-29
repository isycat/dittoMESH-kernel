//! The animations of a skeleton: how long they are, where they take the bones, and a mesh shown in one of them.

use std::borrow::Cow;
use std::sync::Arc;

use crate::geometry::GeometryStore;
use crate::rigging::{BoneKeyframe, BoneTransform, RigAction, Skeleton, quat_norm};
use crate::scene::Mesh;
use crate::skin::SkinData;
use crate::zig_ffi::BoneMat3x4;

/// The bones of a skeleton at one moment of a clip.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipPose {
    pub heads: Vec<[f32; 3]>,
    pub tails: Vec<[f32; 3]>,
    /// How each bone moves what is bound to it, from the shape at rest.
    pub palette: Vec<BoneMat3x4>,
}

/// A mesh as it was before a clip was shown on it.
#[derive(Debug, Clone)]
pub(crate) struct ShapeBeforeClip {
    shape: [Vec<f32>; 6],
    /// The shape at rest, with what was edited since the last pose.
    skin: SkinData,
}

/// `a * b`, both without their last row, which is `0 0 0 1`.
fn joined(a: BoneMat3x4, b: BoneMat3x4) -> BoneMat3x4 {
    let (a, b) = (a.to_floats(), b.to_floats());
    BoneMat3x4::from_floats(std::array::from_fn(|i| {
        let (row, column) = (i / 4 * 4, i % 4);
        let sum: f32 = (0..3).map(|k| a[row + k] * b[k * 4 + column]).sum();
        if column == 3 { sum + a[row + 3] } else { sum }
    }))
}

fn moved(m: BoneMat3x4, p: [f32; 3]) -> [f32; 3] {
    let m = m.to_floats();
    std::array::from_fn(|r| m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3])
}

impl RigAction {
    /// The seconds from the start of the clip to its last key.
    pub fn length(&self) -> f32 {
        self.keyframes.iter().fold(0.0, |longest, key| key.time.max(longest))
    }

    /// Leaves out the keys of a bone, and renumbers those of the bones after it when it is `gone` from the list.
    fn forget_bone(&mut self, bone: u16, gone: bool) {
        self.keyframes.retain(|key| key.bone_id != bone);
        if gone {
            self.keyframes.iter_mut().filter(|key| key.bone_id > bone).for_each(|key| key.bone_id -= 1);
        }
    }
}

impl Skeleton {
    /// The bones `time` seconds into a clip. Those that it doesn't move stay as they are posed.
    pub fn clip_pose(&self, clip: usize, time: f32) -> Option<ClipPose> {
        let mut at = Skeleton { bones: self.bones.clone(), ..Skeleton::default() };
        self.actions.get(clip)?.apply_to_skeleton(&mut at, time, 1.0);
        let bones = &at.bones;
        let rest: Vec<BoneTransform> = bones.iter().map(|b| b.rest_transform()).collect();
        let mut world: Vec<Option<BoneMat3x4>> = vec![None; bones.len()];
        let parent = |b: usize| bones[b].parent.map(usize::from).filter(|&p| p < bones.len());
        let mut open = Vec::with_capacity(bones.len());
        for bone in 0..bones.len() {
            if world[bone].is_some() {
                continue;
            }
            // A parent can come after its child in the list.
            open.clear();
            open.push(bone);
            while let Some(&b) = open.last() {
                let above = parent(b).filter(|_| open.len() <= bones.len());
                if world[b].is_none()
                    && let Some(p) = above.filter(|&p| world[p].is_none())
                {
                    open.push(p);
                    continue;
                }
                open.pop();
                if world[b].is_some() {
                    continue;
                }
                let bone = &bones[b];
                let pose = BoneTransform { translation: bone.pose_location, rotation: quat_norm(bone.pose_rotation), scale: bone.pose_scale };
                let own = match above {
                    Some(p) => joined(rest[p].inverse().mul(rest[b]).to_mat3x4(), pose.to_mat3x4()),
                    None => joined(rest[b].to_mat3x4(), pose.to_mat3x4()),
                };
                world[b] = Some(above.and_then(|p| world[p]).map_or(own, |up| joined(up, own)));
            }
        }
        let world: Vec<BoneMat3x4> = world.into_iter().map(|m| m.unwrap_or(BoneMat3x4::IDENTITY)).collect();
        Some(ClipPose {
            heads: world.iter().map(|&m| moved(m, [0.0; 3])).collect(),
            tails: world.iter().zip(bones).map(|(&m, bone)| moved(m, [0.0, bone.length(), 0.0])).collect(),
            palette: world.iter().zip(&rest).map(|(&m, rest)| joined(m, rest.inverse().to_mat3x4())).collect(),
        })
    }

    pub(crate) fn forget_bone_in_clips(&mut self, bone: u16, gone: bool) {
        for clip in &mut self.actions {
            if gone || clip.keyframes.iter().any(|key| key.bone_id == bone) {
                Arc::make_mut(clip).forget_bone(bone, gone);
            }
        }
    }

    /// Keeps the clips taking the bones to the same places after their rest changed. `before` is the skeleton with the
    /// old one, posed as the bones rest now.
    pub(crate) fn rebase_clips(&mut self, before: &Skeleton) {
        if self.actions.is_empty() {
            return;
        }
        let local = |bones: &Skeleton, b: usize| {
            let rest = bones.bones[b].rest_transform();
            match bones.bones[b].parent.map(usize::from).filter(|&p| p < bones.bones.len()) {
                Some(p) => bones.bones[p].rest_transform().inverse().mul(rest),
                None => rest,
            }
        };
        let posed = before.evaluate().world_transforms;
        let change: Vec<(BoneTransform, [f32; 3])> = (0..self.bones.len().min(before.bones.len()))
            .map(|b| {
                // A rest has no scale, so the pose's own goes into the places of the keys and out of their scale.
                let above = before.bones[b].parent.and_then(|p| posed.get(usize::from(p)));
                let size = BoneTransform { scale: above.map_or([1.0; 3], |p| p.scale), ..BoneTransform::IDENTITY };
                (local(self, b).inverse().mul(size).mul(local(before, b)), before.bones[b].pose_scale)
            })
            .collect();
        for clip in &mut self.actions {
            for key in &mut Arc::make_mut(clip).keyframes {
                let Some((change, posed)) = change.get(usize::from(key.bone_id)) else { continue };
                let place = change.mul(BoneTransform { translation: key.location, rotation: key.rotation, scale: [1.0; 3] });
                (key.location, key.rotation) = (place.translation, place.rotation);
                key.scale = std::array::from_fn(|k| if posed[k].abs() > 1e-6 { key.scale[k] / posed[k] } else { key.scale[k] });
            }
        }
    }
}

/// Puts the keys of a clip in the order that playing expects.
pub(crate) fn in_order(name: String, mut keyframes: Vec<BoneKeyframe>) -> RigAction {
    keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    RigAction { name, keyframes }
}

fn columns(geom: &mut GeometryStore) -> [&mut Vec<f32>; 6] {
    [&mut geom.px, &mut geom.py, &mut geom.pz, &mut geom.nx, &mut geom.ny, &mut geom.nz]
}

impl Mesh {
    /// Shows the mesh as a pose of a clip bends it, until [`Self::end_clip`]. That is no edit: the mesh keeps the shape that
    /// it had, and gets it back to the last bit.
    pub fn show_clip(&mut self, pose: &ClipPose) -> bool {
        let before = self.before_clip.take().unwrap_or_else(|| {
            let mut skin = self.skin.clone();
            skin.take_in_edits(&self.geom, &self.attrs);
            Box::new(ShapeBeforeClip { shape: columns(&mut self.geom).map(|c| c.clone()), skin })
        });
        if before.shape[0].len() != self.geom.vertex_count() {
            return false;
        }
        let shown = before.skin.evaluate_lbs(&mut self.geom, &self.attrs, &mut self.dirty, &pose.palette);
        self.before_clip = Some(before);
        if shown {
            self.pbvh.invalidate();
            self.ray_bvh.invalidate();
        } else {
            self.end_clip();
        }
        shown
    }

    /// Gives the mesh back the shape that it had before [`Self::show_clip`]. False if no clip is shown on it.
    pub fn end_clip(&mut self) -> bool {
        let Some(before) = self.before_clip.take() else { return false };
        let count = self.geom.vertex_count();
        if before.shape.iter().any(|c| c.len() != count) {
            return false;
        }
        for (now, then) in columns(&mut self.geom).into_iter().zip(before.shape) {
            *now = then;
        }
        self.geom.recompute_aabb();
        self.dirty.mark_positions_all_dirty(count as u32);
        self.pbvh.invalidate();
        self.ray_bvh.invalidate();
        true
    }

    /// The mesh with the shape that it has when no clip is shown on it.
    pub fn without_clip(&self) -> Cow<'_, Mesh> {
        if self.before_clip.is_none() {
            return Cow::Borrowed(self);
        }
        let mut mesh = self.clone();
        mesh.end_clip();
        Cow::Owned(mesh)
    }

    /// The mesh as it is at rest. None if it hangs on no bones.
    pub fn at_rest(&self) -> Option<Mesh> {
        let mut mesh = self.without_clip().into_owned();
        mesh.skin.take_in_edits(&mesh.geom, &mesh.attrs);
        if mesh.skin.rest_px.len() != mesh.geom.vertex_count() {
            return None;
        }
        let skin = &mesh.skin;
        let rest = [&skin.rest_px, &skin.rest_py, &skin.rest_pz, &skin.rest_nx, &skin.rest_ny, &skin.rest_nz].map(Vec::clone);
        for (now, then) in columns(&mut mesh.geom).into_iter().zip(rest) {
            *now = then;
        }
        mesh.geom.recompute_aabb();
        Some(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::rigging::{KeyframeInterp, quat_from_axis_angle};

    /// A ball on two bones that lean, bound and posed, and a clip that moves both bones.
    fn waving_ball() -> (Mesh, Skeleton) {
        let mut mesh = primitives::make_icosphere(1.0, 3);
        let mut bones = Skeleton::new("Rig");
        let lower = bones.add_bone("Lower", None, [0.0, -1.0, 0.0], [0.1, 0.0, 0.0], 0.3);
        let upper = bones.add_bone("Upper", Some(lower), [0.1, 0.0, 0.0], [0.0, 1.0, 0.2], -0.5);
        assert!(bones.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, 4));
        mesh.capture_skin_rest_pose();
        let mut clip = RigAction::new("Wave");
        clip.add_keyframe(0.0, lower, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Linear);
        clip.add_keyframe(1.0, lower, [0.1, 0.2, 0.3], quat_from_axis_angle([0.6, 0.0, 0.8], 1.0), [1.0; 3], KeyframeInterp::Linear);
        clip.add_keyframe(1.0, upper, [0.0; 3], quat_from_axis_angle([0.0, 0.6, 0.8], 1.5), [1.0; 3], KeyframeInterp::Linear);
        bones.actions.push(Arc::new(clip));
        bones.bones[1].pose_rotation = quat_from_axis_angle([1.0, 0.0, 0.0], 0.7);
        assert!(mesh.evaluate_skin_dqs(&bones.evaluate().skin_dqs));
        (mesh, bones)
    }

    fn shape(mesh: &Mesh) -> Vec<Vec<u32>> {
        let g = &mesh.geom;
        [&g.px, &g.py, &g.pz, &g.nx, &g.ny, &g.nz].map(|c| c.iter().map(|v| v.to_bits()).collect()).to_vec()
    }

    #[test]
    fn a_clip_leaves_no_trace_on_the_mesh() {
        let (mut mesh, bones) = waving_ball();
        // An edit of the posed mesh, which belongs to its shape at rest too.
        mesh.geom.px[7] += 0.25;
        let (before, skin) = (shape(&mesh), mesh.skin.clone());
        let rest = mesh.at_rest().unwrap();
        for time in [0.0, 0.5, 1.0] {
            assert!(mesh.show_clip(&bones.clip_pose(0, time).unwrap()));
            assert_ne!(shape(&mesh), before);
        }
        assert_eq!(shape(&mesh.without_clip()), before);
        assert_eq!(shape(&mesh.at_rest().unwrap()), shape(&rest));
        assert_eq!(crate::io_d3d::export_d3d(&[&mesh], &[]), crate::io_d3d::export_d3d(&[&mesh.without_clip()], &[]));
        assert!(mesh.end_clip());
        assert!(!mesh.end_clip());
        assert_eq!(shape(&mesh), before);
        assert_eq!(mesh.skin, skin);
        let p = |mesh: &Mesh| [mesh.geom.px[7], mesh.geom.py[7], mesh.geom.pz[7]];
        assert!(p(&rest).iter().zip(p(&mesh)).any(|(a, b)| (a - b).abs() > 1e-3), "the rest is not the pose");
    }

    #[test]
    fn a_pose_ends_the_clip_first() {
        let (mut mesh, bones) = waving_ball();
        let before = shape(&mesh);
        assert!(mesh.show_clip(&bones.clip_pose(0, 1.0).unwrap()));
        assert!(mesh.evaluate_skin_dqs(&bones.evaluate().skin_dqs));
        assert!(!mesh.end_clip());
        for (now, then) in shape(&mesh).iter().zip(&before).take(3) {
            assert!(now.iter().zip(then).all(|(a, b)| (f32::from_bits(*a) - f32::from_bits(*b)).abs() < 1e-5));
        }
    }

    #[test]
    fn bones_go_the_same_way_when_their_pose_becomes_the_rest() {
        let (_, bones) = waving_ball();
        let mut applied = bones.clone();
        applied.apply_pose_as_rest();
        assert!(applied.bones[1].pose_rotation[3] > 0.999);
        for time in [0.0, 0.3, 1.0] {
            let (a, b) = (applied.clip_pose(0, time).unwrap(), bones.clip_pose(0, time).unwrap());
            for (a, b) in a.heads.iter().chain(&a.tails).zip(b.heads.iter().chain(&b.tails)) {
                assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4), "{a:?} instead of {b:?} at {time}");
            }
        }
    }

    #[test]
    fn a_bone_that_goes_takes_its_keys_along() {
        let (_, bones) = waving_ball();
        let mut deleted = bones.clone();
        assert!(deleted.delete_bone(0));
        let left: Vec<u16> = deleted.actions[0].keyframes.iter().map(|key| key.bone_id).collect();
        assert_eq!(left, [0], "the upper bone has the number of the lower one now");
        assert_eq!(bones.actions[0].keyframes.len(), 3, "the skeleton that this one was copied from keeps its clip");
    }
}
