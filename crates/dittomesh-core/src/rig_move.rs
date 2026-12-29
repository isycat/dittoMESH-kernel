//! Moves, turns and scales a skeleton as a whole, and what a mesh keeps of the pose that its bones gave it.

use std::sync::Arc;

use crate::pool::parallel_for;
use crate::rigging::{
    BoneConstraint, BoneTransform, Skeleton, quat_from_axis_angle, quat_from_two_vectors, quat_mul, quat_norm, quat_rotate,
};
use crate::skin::SkinData;
use crate::skin_rest::Palette;
use crate::zig_ffi::{BoneMat3x4, DualQuat};

const FLAT: f32 = 1e-12;
const SAME: f32 = 1e-5;
const CHUNK: usize = 1 << 14;

type V3 = [f32; 3];

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn plus(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] + b[k])
}

fn minus(a: V3, b: V3) -> V3 {
    std::array::from_fn(|k| a[k] - b[k])
}

fn times(a: V3, by: f32) -> V3 {
    a.map(|v| v * by)
}

fn unit(a: V3) -> V3 {
    times(a, 1.0 / dot(a, a).sqrt().max(1e-20))
}

/// A matrix that moves, turns and scales the space of a scene, taken apart.
struct Move {
    /// Where the axes go.
    axes: [V3; 3],
    by: V3,
    /// The turn alone.
    turn: [f32; 4],
    /// How much lengths grow, on average over the axes.
    size: f32,
}

impl Move {
    /// None if the matrix flattens space, or holds what is no number.
    fn of(matrix: &[f32; 16]) -> Option<Self> {
        let column = |c: usize| [matrix[c * 4], matrix[c * 4 + 1], matrix[c * 4 + 2]];
        let axes = [column(0), column(1), column(2)];
        let volume = dot(axes[0], cross(axes[1], axes[2]));
        if !matrix.iter().all(|v| v.is_finite()) || volume.abs() < FLAT {
            return None;
        }
        let x = unit(axes[0]);
        let y = unit(minus(axes[1], times(x, dot(axes[1], x))));
        let first = quat_from_two_vectors([1.0, 0.0, 0.0], x);
        let y_now = quat_rotate(first, [0.0, 1.0, 0.0]);
        let about_x = dot(x, cross(y_now, y)).atan2(dot(y_now, y));
        let turn = quat_norm(quat_mul(quat_from_axis_angle(x, about_x), first));
        Some(Self { axes, by: column(3), turn, size: volume.abs().cbrt() })
    }

    fn vector(&self, v: V3) -> V3 {
        std::array::from_fn(|k| self.axes[0][k] * v[0] + self.axes[1][k] * v[1] + self.axes[2][k] * v[2])
    }

    fn point(&self, p: V3) -> V3 {
        plus(self.vector(p), self.by)
    }

    /// The inverse of what [`Self::vector`] does.
    fn vector_back(&self, v: V3) -> V3 {
        let [x, y, z] = self.axes;
        let volume = dot(x, cross(y, z));
        [dot(v, cross(y, z)) / volume, dot(v, cross(z, x)) / volume, dot(v, cross(x, y)) / volume]
    }

    fn similar(&self) -> BoneTransform {
        BoneTransform { translation: self.by, rotation: self.turn, scale: [self.size; 3] }
    }

    fn move_points<'a>(&self, points: impl IntoIterator<Item = &'a mut V3>) {
        points.into_iter().for_each(|p| *p = self.point(*p));
    }

    /// Takes the places that a constraint has in the scene along. `head` is where its bone was at rest.
    fn move_constraint(&self, constraint: &mut BoneConstraint, head: V3) {
        match constraint {
            BoneConstraint::Ik { target_pos, pole_target, .. } => self.move_points(std::iter::once(target_pos).chain(pole_target)),
            BoneConstraint::SplineIk { control_points: points, .. }
            | BoneConstraint::ClampTo { curve_points: points, .. }
            | BoneConstraint::FollowPath { curve_points: points, .. } => self.move_points(points),
            BoneConstraint::DampedTrack { target_pos, .. }
            | BoneConstraint::LockedTrack { target_pos, .. }
            | BoneConstraint::StretchTo { target_pos, .. } => self.move_points([target_pos]),
            BoneConstraint::TrackTo { target_pos, up_vec, .. } => {
                self.move_points([target_pos]);
                *up_vec = quat_rotate(self.turn, *up_vec);
            }
            BoneConstraint::LimitDistance { target_pos, distance, .. } => {
                self.move_points([target_pos]);
                *distance *= self.size;
            }
            BoneConstraint::LimitLocation { min, max, .. } => {
                // The limits lie along the axes of the scene, so they can move but not turn.
                let way = minus(self.point(head), head);
                for limits in [min, max] {
                    for (limit, way) in limits.iter_mut().zip(way) {
                        *limit = limit.map(|at| at + way);
                    }
                }
            }
            BoneConstraint::Floor { plane_origin, plane_normal, offset, .. } => {
                self.move_points([plane_origin]);
                *plane_normal = quat_rotate(self.turn, *plane_normal);
                *offset *= self.size;
            }
            BoneConstraint::ChildOf { inverse_offset, .. } => {
                let size = BoneTransform { scale: [self.size; 3], ..BoneTransform::IDENTITY };
                *inverse_offset = size.mul(*inverse_offset).mul(self.similar().inverse());
            }
            BoneConstraint::Action { target_loc, .. } => *target_loc = self.vector(*target_loc),
            BoneConstraint::Shrinkwrap { project_dir, distance_offset, .. } => {
                *project_dir = quat_rotate(self.turn, *project_dir);
                *distance_offset *= self.size;
            }
            BoneConstraint::CopyLocation { .. }
            | BoneConstraint::CopyRotation { .. }
            | BoneConstraint::CopyScale { .. }
            | BoneConstraint::CopyTransforms { .. }
            | BoneConstraint::MaintainVolume { .. }
            | BoneConstraint::LimitRotation { .. }
            | BoneConstraint::LimitScale { .. }
            | BoneConstraint::Transformation { .. } => {}
        }
    }

    /// What the bones did to a point, done where the point and the bones are now.
    fn move_linear(&self, bone: &BoneMat3x4) -> BoneMat3x4 {
        let b = bone;
        let turned = |v: V3| {
            [
                b.m00 * v[0] + b.m01 * v[1] + b.m02 * v[2],
                b.m10 * v[0] + b.m11 * v[1] + b.m12 * v[2],
                b.m20 * v[0] + b.m21 * v[1] + b.m22 * v[2],
            ]
        };
        let around = |v: V3| self.vector(turned(self.vector_back(v)));
        let [x, y, z] = [around([1.0, 0.0, 0.0]), around([0.0, 1.0, 0.0]), around([0.0, 0.0, 1.0])];
        let t = minus(self.point([b.tx, b.ty, b.tz]), around(self.by));
        BoneMat3x4 {
            m00: x[0], m01: y[0], m02: z[0], tx: t[0],
            m10: x[1], m11: y[1], m12: z[1], ty: t[1],
            m20: x[2], m21: y[2], m22: z[2], tz: t[2],
        }
    }

    fn move_dual(&self, bone: &DualQuat) -> DualQuat {
        let [x, y, z, w, dx, dy, dz, dw] = bone.to_floats();
        let place = [
            2.0 * (-dw * x + dx * w - dy * z + dz * y),
            2.0 * (-dw * y + dx * z + dy * w - dz * x),
            2.0 * (-dw * z - dx * y + dy * x + dz * w),
        ];
        let [tx, ty, tz, tw] = self.turn;
        let turn = quat_mul(quat_mul(self.turn, [x, y, z, w]), [-tx, -ty, -tz, tw]);
        let turn = quat_norm(turn);
        DualQuat::from_rotation_translation(turn, minus(self.point(place), quat_rotate(turn, self.by)))
    }
}

impl Skeleton {
    /// Moves, turns and scales all bones at rest with a column-major matrix. They keep their pose, and their clips and
    /// constraints go along. False, with nothing changed, if the matrix flattens space.
    pub fn transform(&mut self, matrix: &[f32; 16]) -> bool {
        let Some(by) = Move::of(matrix) else { return false };
        // How places in the space of each bone grow.
        let mut grown = Vec::with_capacity(self.bones.len());
        for bone in &mut self.bones {
            let (before, length, head) = (bone.rest_transform().rotation, bone.length(), bone.head);
            bone.head = by.point(bone.head);
            bone.tail = by.point(bone.tail);
            let along = unit(minus(bone.tail, bone.head));
            let up = by.vector(quat_rotate(before, [0.0, 0.0, 1.0]));
            let up = minus(up, times(along, dot(up, along)));
            if dot(up, up) > FLAT {
                let unrolled = quat_from_two_vectors([0.0, 1.0, 0.0], along);
                let (x, z) = (quat_rotate(unrolled, [1.0, 0.0, 0.0]), quat_rotate(unrolled, [0.0, 0.0, 1.0]));
                bone.roll = dot(up, x).atan2(dot(up, z));
            }
            let longer = bone.length() / length;
            bone.head_radius *= longer;
            bone.tail_radius *= longer;
            bone.envelope_distance *= longer;
            let [x, y, z, w] = bone.rest_transform().rotation;
            let local = |v: V3| quat_rotate([-x, -y, -z, w], by.vector(quat_rotate(before, v)));
            let axes = [local([1.0, 0.0, 0.0]), local([0.0, 1.0, 0.0]), local([0.0, 0.0, 1.0])];
            let same = (0..3).all(|a| (0..3).all(|k| (axes[a][k] - f32::from(u8::from(a == k))).abs() < SAME));
            let grows = (!same).then_some(axes);
            bone.pose_location = in_axes(grows.as_ref(), bone.pose_location);
            bone.constraints.iter_mut().for_each(|constraint| by.move_constraint(constraint, head));
            grown.push(grows);
        }
        if grown.iter().any(Option::is_some) {
            for clip in &mut self.actions {
                for key in &mut Arc::make_mut(clip).keyframes {
                    key.location = in_axes(grown.get(usize::from(key.bone_id)).and_then(Option::as_ref), key.location);
                }
            }
        }
        true
    }
}

fn in_axes(axes: Option<&[V3; 3]>, v: V3) -> V3 {
    axes.map_or(v, |a| std::array::from_fn(|k| a[0][k] * v[0] + a[1][k] * v[1] + a[2][k] * v[2]))
}

/// Applies `change` to three columns, on all cores.
fn change_all(columns: [&mut Vec<f32>; 3], change: impl Fn(V3) -> V3 + Sync) {
    let count = columns[0].len();
    if columns.iter().any(|column| column.len() != count) {
        return;
    }
    let at = columns.map(|column| column.as_mut_ptr() as usize);
    parallel_for(count.div_ceil(CHUNK), 1, |first, last| {
        for v in first * CHUNK..(last * CHUNK).min(count) {
            // SAFETY: each vertex belongs to one chunk, and the columns outlive the loop.
            unsafe {
                let place = at.map(|column| (column as *mut f32).add(v));
                let changed = change(place.map(|p| *p));
                place.into_iter().zip(changed).for_each(|(p, value)| *p = value);
            }
        }
    });
}

impl SkinData {
    /// Takes the shape at rest along when a mesh was moved together with its bones, so that its pose stays as it is. Without
    /// this the next pose would bend the mesh about where the bones were. False if the matrix flattens space.
    pub fn transform(&mut self, matrix: &[f32; 16]) -> bool {
        let Some(by) = Move::of(matrix) else { return false };
        change_all([&mut self.rest_px, &mut self.rest_py, &mut self.rest_pz], |p| by.point(p));
        // Normals stay square to the surface, which the cofactors of the matrix see to.
        let [x, y, z] = by.axes;
        let side = dot(x, cross(y, z)).signum();
        let square = [cross(y, z), cross(z, x), cross(x, y)].map(|axis| times(axis, side));
        change_all([&mut self.rest_nx, &mut self.rest_ny, &mut self.rest_nz], |n| {
            if n == [0.0; 3] { n } else { unit(in_axes(Some(&square), n)) }
        });
        if let Some(posed) = &mut self.posed {
            let posed = Arc::make_mut(posed);
            change_all(posed.at.each_mut(), |p| by.point(p));
            match &mut posed.palette {
                Palette::Rest => {}
                Palette::Linear(bones) => bones.iter_mut().for_each(|bone| *bone = by.move_linear(bone)),
                Palette::Dual(bones) => bones.iter_mut().for_each(|bone| *bone = by.move_dual(bone)),
            }
        }
        true
    }
}

#[cfg(test)]
#[path = "rig_move_tests.rs"]
mod tests;
