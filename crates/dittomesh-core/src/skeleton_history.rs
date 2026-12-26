//! The states a skeleton has been in, so that undo can put any of them back.

use std::sync::Arc;

use crate::rigging::{Bone, BoneCollection, CorrectiveShapeDriver, RigAction, Skeleton};

/// One state of a skeleton. Bones that did not change since the state before are shared with it.
#[derive(Debug)]
struct SkeletonState {
    name: String,
    bones: Vec<Arc<Bone>>,
    collections: Vec<BoneCollection>,
    drivers: Vec<CorrectiveShapeDriver>,
    actions: Vec<Arc<RigAction>>,
}

impl SkeletonState {
    fn of(skeleton: &Skeleton, before: Option<&SkeletonState>) -> Self {
        let bones = skeleton
            .bones
            .iter()
            .enumerate()
            .map(|(i, bone)| match before.and_then(|state| state.bones.get(i)) {
                Some(kept) if **kept == *bone => Arc::clone(kept),
                _ => Arc::new(bone.clone()),
            })
            .collect();
        Self {
            name: skeleton.name.clone(),
            bones,
            collections: skeleton.collections.clone(),
            drivers: skeleton.drivers.clone(),
            actions: skeleton.actions.clone(),
        }
    }

    fn describes(&self, skeleton: &Skeleton) -> bool {
        self.name == skeleton.name
            && self.bones.len() == skeleton.bones.len()
            && self.bones.iter().zip(&skeleton.bones).all(|(kept, bone)| **kept == *bone)
            && self.collections == skeleton.collections
            && self.drivers == skeleton.drivers
            && self.actions.len() == skeleton.actions.len()
            && self.actions.iter().zip(&skeleton.actions).all(|(kept, clip)| Arc::ptr_eq(kept, clip) || kept == clip)
    }

    fn skeleton(&self) -> Skeleton {
        Skeleton {
            name: self.name.clone(),
            bones: self.bones.iter().map(|bone| (**bone).clone()).collect(),
            collections: self.collections.clone(),
            drivers: self.drivers.clone(),
            actions: self.actions.clone(),
        }
    }
}

/// Positions are numbered from 0, the skeleton as it was created or loaded, and are never given to another state.
#[derive(Debug)]
pub struct SkeletonHistory {
    states: Vec<SkeletonState>,
    at: usize,
}

impl SkeletonHistory {
    pub fn new(skeleton: &Skeleton) -> Self {
        Self { states: vec![SkeletonState::of(skeleton, None)], at: 0 }
    }

    /// The position of `skeleton` as it is now, which is a new one if it changed since the last call.
    pub fn position(&mut self, skeleton: &Skeleton) -> u64 {
        let last = &self.states[self.at];
        if !last.describes(skeleton) {
            let state = SkeletonState::of(skeleton, Some(last));
            self.states.push(state);
            self.at = self.states.len() - 1;
        }
        self.at as u64
    }

    /// Puts `skeleton` back as it was at `position`. False, with nothing changed, if there is no such position.
    pub fn seek(&mut self, skeleton: &mut Skeleton, position: u64) -> bool {
        let Some(at) = usize::try_from(position).ok().filter(|&at| at < self.states.len()) else {
            return false;
        };
        *skeleton = self.states[at].skeleton();
        self.at = at;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigging::{KeyframeInterp, RollRecalcMode};

    fn arm() -> Skeleton {
        let mut skeleton = Skeleton::new("Rig");
        let root = skeleton.add_bone("Root", None, [0.0; 3], [0.0, 1.0, 0.0], 0.0);
        let arm = skeleton.add_bone("Arm.L", Some(root), [0.0, 1.0, 0.0], [1.0, 1.5, 0.0], 0.3);
        let mut wave = RigAction::new("Wave");
        for bone in [root, arm] {
            wave.add_keyframe(1.0, bone, [0.0; 3], [0.0, 0.6, 0.0, 0.8], [1.0; 3], KeyframeInterp::Linear);
        }
        skeleton.actions.push(Arc::new(wave));
        skeleton
    }

    #[test]
    fn every_edit_is_undone_and_redone() {
        let mut skeleton = arm();
        let mut history = SkeletonHistory::new(&skeleton);
        let edits: [fn(&mut Skeleton); 7] = [
            |s| assert_eq!(s.subdivide_bone(0, 1).len(), 2),
            |s| assert_eq!(s.symmetrize_x(), 1),
            |s| assert!(s.recalculate_roll(RollRecalcMode::GlobalPosX, [0.0; 3]) > 0),
            |s| s.bones[1].pose_rotation = [0.6, 0.0, 0.0, 0.8],
            |s| assert!(s.rename_bone(0, "Hip")),
            |s| assert!(s.delete_bone(1)),
            |s| s.actions.clear(),
        ];
        let mut seen = vec![(history.position(&skeleton), skeleton.clone())];
        for edit in edits {
            edit(&mut skeleton);
            seen.push((history.position(&skeleton), skeleton.clone()));
        }
        for (position, expected) in seen.iter().rev().chain(&seen) {
            assert!(history.seek(&mut skeleton, *position));
            assert_eq!(skeleton, *expected);
            assert_eq!(history.position(&skeleton), *position);
        }
    }

    #[test]
    fn a_position_is_new_only_after_a_change() {
        let mut skeleton = arm();
        let mut history = SkeletonHistory::new(&skeleton);
        assert_eq!(history.position(&skeleton), 0);
        skeleton.bones[0].roll = 1.0;
        assert_eq!(history.position(&skeleton), 1);
        assert_eq!(history.position(&skeleton), 1);
        assert!(Arc::ptr_eq(&history.states[0].bones[1], &history.states[1].bones[1]));
        assert!(history.seek(&mut skeleton, 0));
        skeleton.bones[0].roll = 2.0;
        assert_eq!(history.position(&skeleton), 2);
        assert!(!history.seek(&mut skeleton, 3));
        assert_eq!(skeleton.bones[0].roll, 2.0);
    }
}
