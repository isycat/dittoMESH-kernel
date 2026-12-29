//! Full Blender 5.3+ Rigging & Skeleton Engine (`rigging.rs`).
//!
//! Complete zero-dependency skeleton & constraint solver feeding directly into Zig SIMD LBS/DQS skinning:
//! - **Hierarchical `Skeleton` (`Bone`, `BoneCollection`)**: rest head/tail/roll, parent-child inheritance,
//!   edit-mode `subdivide_bone`, `symmetrize_x` (`.L` <-> `.R`), `recalculate_roll`, hierarchical collections.
//! - **Pose-Mode FK & Complete Blender 5 Constraint Stack (22 Constraints!)**:
//!   - **Inverse Kinematics (IK)**: exact Analytical 2-Bone IK w/ Pole Target + Multi-Bone FABRIK IK
//!     with per-bone **IK Joint Limits, Axis Locks & Stiffness** (`IkLimits`)!
//!   - **Spline IK**: aligns any bone chain smoothly along a Catmull-Rom curve!
//!   - `CopyLocation`, `CopyRotation`, `CopyScale`, `CopyTransforms`, `DampedTrack`, `TrackTo`,
//!     `LockedTrack`, `StretchTo`, `MaintainVolume`, `LimitLocation`, `LimitRotation`, `LimitScale`,
//!     `LimitDistance`, `Floor`, `ChildOf`, `ClampTo`, `FollowPath`, `Action`, `Transformation`, `Shrinkwrap`.
//! - **Bendy Bones (B-Bones)**: curved cubic-Hermite segment evaluation + **live B-Bone mesh skinning** (`deform_mesh_with_bbones`)!
//! - **Unlimited Sparse Per-Vertex Weights (`SparseWeightTable`)**: lossless arbitrary-count authoring + GPU Top-4 bake!
//! - **Rig Actions & Pose Keyframe Interpolation (`RigAction`)** + **Pose-Space Corrective Shape Drivers**!
//! - **Zero-Alloc Skin Output**: `evaluate()` outputs `Vec<BoneMat3x4>` (LBS) and `Vec<DualQuat>` (DQS)!

use std::sync::Arc;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::shapekeys::ShapeKeyStack;
use crate::skin::SkinData;
use crate::zig_ffi::{BoneMat3x4, DualQuat};

// ============================================================================
// Math Primitives (Quat, Mat4 column-major, Vec3)
// ============================================================================

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let inv = 1.0 / len3(a).max(1e-12);
    [a[0] * inv, a[1] * inv, a[2] * inv]
}

/// Unit quaternion `[x, y, z, w]`.
#[inline]
pub fn quat_identity() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

#[inline]
pub fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l < 1e-12 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / l;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

#[inline]
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
pub fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline]
pub fn quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [q[0], q[1], q[2]];
    let t = scale3(cross3(qv, v), 2.0);
    add3(add3(v, scale3(t, q[3])), cross3(qv, t))
}

#[inline]
pub fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let a = norm3(axis);
    let h = 0.5 * angle_rad;
    let s = h.sin();
    [a[0] * s, a[1] * s, a[2] * s, h.cos()]
}

#[inline]
pub fn quat_from_two_vectors(from: [f32; 3], to: [f32; 3]) -> [f32; 4] {
    let f = norm3(from);
    let t = norm3(to);
    // One plus their dot product, which would lose its digits where they point almost opposite ways.
    let sum = add3(f, t);
    let w = 0.5 * dot3(sum, sum);
    if w < 1e-12 {
        let ortho = if f[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let ax = norm3(cross3(f, ortho));
        return [ax[0], ax[1], ax[2], 0.0];
    }
    let c = cross3(f, t);
    quat_norm([c[0], c[1], c[2], w])
}

#[inline]
pub fn quat_slerp(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_norm([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let inv_sin = 1.0 / theta.sin();
    let s0 = ((1.0 - t) * theta).sin() * inv_sin;
    let s1 = (t * theta).sin() * inv_sin;
    quat_norm([
        a[0] * s0 + b[0] * s1,
        a[1] * s0 + b[1] * s1,
        a[2] * s0 + b[2] * s1,
        a[3] * s0 + b[3] * s1,
    ])
}

pub fn quat_from_euler_xyz(e: [f32; 3]) -> [f32; 4] {
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], e[0]);
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], e[1]);
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], e[2]);
    quat_norm(quat_mul(qz, quat_mul(qy, qx)))
}

pub fn quat_to_euler_xyz(q: [f32; 4]) -> [f32; 3] {
    let [x, y, z, w] = quat_norm(q);
    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    let rx = sinr_cosp.atan2(cosr_cosp);
    let sinp = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let ry = sinp.asin();
    let siny_cosp = 2.0 * (w * z + x * y);
    let cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    let rz = siny_cosp.atan2(cosy_cosp);
    [rx, ry, rz]
}

/// Rigid + non-uniform scale transform for bone pose evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneTransform {
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for BoneTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl BoneTransform {
    pub const IDENTITY: Self = Self {
        translation: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
    };

    #[inline]
    pub fn mul(self, child: Self) -> Self {
        let scaled_t = [
            child.translation[0] * self.scale[0],
            child.translation[1] * self.scale[1],
            child.translation[2] * self.scale[2],
        ];
        Self {
            translation: add3(self.translation, quat_rotate(self.rotation, scaled_t)),
            rotation: quat_norm(quat_mul(self.rotation, child.rotation)),
            scale: [
                self.scale[0] * child.scale[0],
                self.scale[1] * child.scale[1],
                self.scale[2] * child.scale[2],
            ],
        }
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_q = quat_conj(self.rotation);
        let inv_s = [
            if self.scale[0].abs() > 1e-6 { 1.0 / self.scale[0] } else { 1.0 },
            if self.scale[1].abs() > 1e-6 { 1.0 / self.scale[1] } else { 1.0 },
            if self.scale[2].abs() > 1e-6 { 1.0 / self.scale[2] } else { 1.0 },
        ];
        let rt = quat_rotate(inv_q, [-self.translation[0], -self.translation[1], -self.translation[2]]);
        Self {
            translation: [rt[0] * inv_s[0], rt[1] * inv_s[1], rt[2] * inv_s[2]],
            rotation: inv_q,
            scale: inv_s,
        }
    }

    #[inline]
    pub fn transform_point(self, p: [f32; 3]) -> [f32; 3] {
        let sp = [p[0] * self.scale[0], p[1] * self.scale[1], p[2] * self.scale[2]];
        add3(self.translation, quat_rotate(self.rotation, sp))
    }

    pub fn to_mat3x4(self) -> BoneMat3x4 {
        let [x, y, z, w] = quat_norm(self.rotation);
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        let [sx, sy, sz] = self.scale;
        BoneMat3x4 {
            m00: (1.0 - 2.0 * (yy + zz)) * sx,
            m01: 2.0 * (xy - wz) * sy,
            m02: 2.0 * (xz + wy) * sz,
            tx: self.translation[0],
            m10: 2.0 * (xy + wz) * sx,
            m11: (1.0 - 2.0 * (xx + zz)) * sy,
            m12: 2.0 * (yz - wx) * sz,
            ty: self.translation[1],
            m20: 2.0 * (xz - wy) * sx,
            m21: 2.0 * (yz + wx) * sy,
            m22: (1.0 - 2.0 * (xx + yy)) * sz,
            tz: self.translation[2],
        }
    }

    pub fn to_dual_quat(self) -> DualQuat {
        DualQuat::from_rotation_translation(quat_norm(self.rotation), self.translation)
    }
}

// ============================================================================
// Bone, B-Bone, Constraints & Corrective Drivers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BendyBoneParams {
    pub segments: u32,
    pub curve_in_x: f32,
    pub curve_in_z: f32,
    pub curve_out_x: f32,
    pub curve_out_z: f32,
    pub roll_in: f32,
    pub roll_out: f32,
    pub ease_in: f32,
    pub ease_out: f32,
    pub scale_in: [f32; 2],
    pub scale_out: [f32; 2],
}

impl Default for BendyBoneParams {
    fn default() -> Self {
        Self {
            segments: 1,
            curve_in_x: 0.0,
            curve_in_z: 0.0,
            curve_out_x: 0.0,
            curve_out_z: 0.0,
            roll_in: 0.0,
            roll_out: 0.0,
            ease_in: 1.0,
            ease_out: 1.0,
            scale_in: [1.0, 1.0],
            scale_out: [1.0, 1.0],
        }
    }
}

/// Per-bone IK angular limits, axis locks & stiffness (e.g. hinge-only knee/elbow!).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IkLimits {
    pub lock: [bool; 3],
    pub use_limit: [bool; 3],
    pub min_rad: [f32; 3],
    pub max_rad: [f32; 3],
    pub stiffness: [f32; 3],
}

impl Default for IkLimits {
    fn default() -> Self {
        Self {
            lock: [false; 3],
            use_limit: [false; 3],
            min_rad: [-std::f32::consts::PI; 3],
            max_rad: [std::f32::consts::PI; 3],
            stiffness: [0.0; 3],
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitDistanceMode {
    Inside = 0,
    Outside = 1,
    OnSurface = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollRecalcMode {
    GlobalPosX = 0,
    GlobalNegX = 1,
    GlobalPosY = 2,
    GlobalNegY = 3,
    GlobalPosZ = 4,
    GlobalNegZ = 5,
    Cursor = 6,
}

/// Complete Blender 5 Bone Constraint stack (all 22 constraints!).
#[derive(Debug, Clone, PartialEq)]
pub enum BoneConstraint {
    /// Analytical 2-Bone IK (exact closed-form with Pole Target!) or Multi-Bone FABRIK IK when `chain_len != 2`!
    Ik {
        target_pos: [f32; 3],
        pole_target: Option<[f32; 3]>,
        chain_len: u32,
        iterations: u32,
        allow_stretch: bool,
        influence: f32,
    },
    /// Aligns a bone chain smoothly along a 3D Catmull-Rom spline curve!
    SplineIk {
        control_points: Vec<[f32; 3]>,
        chain_len: u32,
        even_divisions: bool,
        influence: f32,
    },
    CopyLocation { target_bone: u16, axes: [bool; 3], offset: bool, influence: f32 },
    CopyRotation { target_bone: u16, axes: [bool; 3], invert: [bool; 3], influence: f32 },
    CopyScale { target_bone: u16, axes: [bool; 3], influence: f32 },
    CopyTransforms { target_bone: u16, influence: f32 },
    DampedTrack { target_pos: [f32; 3], influence: f32 },
    TrackTo { target_pos: [f32; 3], up_vec: [f32; 3], influence: f32 },
    /// Single-axis locked aim constraint (rotates only around `lock_axis`: `0=X, 1=Y, 2=Z`).
    LockedTrack { target_pos: [f32; 3], lock_axis: u8, influence: f32 },
    StretchTo { target_pos: [f32; 3], volume_preserve: bool, bulge_min: f32, bulge_max: f32, influence: f32 },
    /// Squash-and-stretch volume preservation along `free_axis` (`0=X, 1=Y, 2=Z`).
    MaintainVolume { free_axis: u8, volume: f32, influence: f32 },
    LimitLocation { min: [Option<f32>; 3], max: [Option<f32>; 3], influence: f32 },
    LimitRotation { min_rad: [Option<f32>; 3], max_rad: [Option<f32>; 3], influence: f32 },
    LimitScale { min: [Option<f32>; 3], max: [Option<f32>; 3], influence: f32 },
    LimitDistance { target_pos: [f32; 3], distance: f32, mode: LimitDistanceMode, influence: f32 },
    /// Stops bone from penetrating past a plane (crucial for feet/ground contact!).
    Floor { plane_origin: [f32; 3], plane_normal: [f32; 3], offset: f32, influence: f32 },
    /// Dynamic parent switching with stored inverse offset!
    ChildOf { parent_bone: u16, inverse_offset: BoneTransform, influence: f32 },
    /// Projects bone location onto the nearest point of a 3D curve!
    ClampTo { curve_points: Vec<[f32; 3]>, cyclic: bool, influence: f32 },
    /// Animates bone along a 3D Catmull-Rom path at parameter `offset_t in [0, 1]`!
    FollowPath { curve_points: Vec<[f32; 3]>, offset_t: f32, follow_curve: bool, influence: f32 },
    /// Action Constraint: drives a target pose from another bone's Euler rotation channel!
    Action {
        driver_bone: u16,
        driver_axis: u8,
        min_rad: f32,
        max_rad: f32,
        target_loc: [f32; 3],
        target_rot: [f32; 4],
        target_scale: [f32; 3],
        influence: f32,
    },
    /// Transformation Constraint: remaps one bone's translation/rotation axis to another!
    Transformation {
        source_bone: u16,
        from_axis: u8,
        from_min: f32,
        from_max: f32,
        to_axis: u8,
        to_min: f32,
        to_max: f32,
        clamp: bool,
        influence: f32,
    },
    /// Shrinkwrap bone head onto a scene target surface along `project_dir` via AVX2 RayBvh!
    Shrinkwrap { target_index: usize, project_dir: [f32; 3], distance_offset: f32, influence: f32 },
}

/// Hierarchical Blender 5 Bone Collection (replaces legacy fixed 32 bone layers!).
#[derive(Debug, Clone, PartialEq)]
pub struct BoneCollection {
    pub name: String,
    pub parent: Option<usize>,
    pub visible: bool,
    pub solo: bool,
    pub bones: Vec<u16>,
}

/// Keyframe interpolation mode for `RigAction` pose libraries & animation clips.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyframeInterp {
    Step = 0,
    #[default]
    Linear = 1,
    SmoothStep = 2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoneKeyframe {
    pub time: f32,
    pub bone_id: u16,
    pub location: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub interp: KeyframeInterp,
}

/// Reusable Pose Library / Animation Action clip evaluated at any timestamp `t`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RigAction {
    pub name: String,
    pub keyframes: Vec<BoneKeyframe>,
}

impl RigAction {
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), keyframes: Vec::new() }
    }

    pub fn add_keyframe(
        &mut self,
        time: f32,
        bone_id: u16,
        location: [f32; 3],
        rotation: [f32; 4],
        scale: [f32; 3],
        interp: KeyframeInterp,
    ) {
        self.keyframes.push(BoneKeyframe { time, bone_id, location, rotation, scale, interp });
        self.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Evaluates this action at `time` in single-pass `O(K + B)` time (zero per-bone allocations)
    /// and applies interpolated TRS onto `skeleton`.
    pub fn apply_to_skeleton(&self, skeleton: &mut Skeleton, time: f32, weight: f32) -> u32 {
        let w = weight.clamp(0.0, 1.0);
        if w <= 1e-6 || self.keyframes.is_empty() || !time.is_finite() {
            return 0;
        }
        let nb = skeleton.bones.len();
        // Single-pass O(K) bracket search: keyframes are sorted by ascending `time`.
        let mut before: Vec<Option<&BoneKeyframe>> = vec![None; nb];
        let mut after: Vec<Option<&BoneKeyframe>> = vec![None; nb];
        for k in &self.keyframes {
            let bi = k.bone_id as usize;
            if bi >= nb { continue; }
            if k.time <= time {
                before[bi] = Some(k);
            } else if after[bi].is_none() {
                after[bi] = Some(k);
            }
        }
        let mut applied = 0u32;
        for bi in 0..nb {
            let (loc, rot, scl) = match (before[bi], after[bi]) {
                (None, None) => continue,
                (Some(a), None) => (a.location, a.rotation, a.scale),
                (None, Some(b)) => (b.location, b.rotation, b.scale),
                (Some(a), Some(b)) => {
                    let raw_u = ((time - a.time) / (b.time - a.time).max(1e-6)).clamp(0.0, 1.0);
                    let u = match a.interp {
                        KeyframeInterp::Step => 0.0,
                        KeyframeInterp::Linear => raw_u,
                        KeyframeInterp::SmoothStep => raw_u * raw_u * (3.0 - 2.0 * raw_u),
                    };
                    (
                        [
                            a.location[0] + (b.location[0] - a.location[0]) * u,
                            a.location[1] + (b.location[1] - a.location[1]) * u,
                            a.location[2] + (b.location[2] - a.location[2]) * u,
                        ],
                        quat_slerp(a.rotation, b.rotation, u),
                        [
                            a.scale[0] + (b.scale[0] - a.scale[0]) * u,
                            a.scale[1] + (b.scale[1] - a.scale[1]) * u,
                            a.scale[2] + (b.scale[2] - a.scale[2]) * u,
                        ],
                    )
                }
            };
            let bone = &mut skeleton.bones[bi];
            for k in 0..3 {
                bone.pose_location[k] += (loc[k] - bone.pose_location[k]) * w;
                bone.pose_scale[k] += (scl[k] - bone.pose_scale[k]) * w;
            }
            bone.pose_rotation = quat_slerp(bone.pose_rotation, rot, w);
            applied += 1;
        }
        applied
    }
}

/// Lossless **Unlimited Per-Vertex Sparse Weight Table** for authoring complex rigs (>4 influences/vert),
/// baking cleanly down to GPU Top-4 (`SKIN_INDICES4` + `SKIN_WEIGHTS4`) on demand!
#[derive(Debug, Clone, Default)]
pub struct SparseWeightTable {
    pub per_vertex: Vec<Vec<(u16, f32)>>,
}

impl SparseWeightTable {
    pub fn new(vert_count: usize) -> Self {
        Self { per_vertex: vec![Vec::new(); vert_count] }
    }

    pub fn set_weight(&mut self, v: usize, bone: u16, weight: f32) {
        if v >= self.per_vertex.len() { return; }
        let list = &mut self.per_vertex[v];
        if let Some(entry) = list.iter_mut().find(|(b, _)| *b == bone) {
            entry.1 = weight.clamp(0.0, 1.0);
        } else if weight > 0.0 {
            list.push((bone, weight.clamp(0.0, 1.0)));
        }
    }

    pub fn get_weight(&self, v: usize, bone: u16) -> f32 {
        self.per_vertex
            .get(v)
            .and_then(|l| l.iter().find(|(b, _)| *b == bone).map(|&(_, w)| w))
            .unwrap_or(0.0)
    }

    pub fn normalize_all(&mut self) {
        for list in &mut self.per_vertex {
            list.retain(|&(_, w)| w > 1e-6);
            let sum: f32 = list.iter().map(|&(_, w)| w).sum();
            if sum > 1e-8 {
                let inv = 1.0 / sum;
                for (_, w) in list.iter_mut() {
                    *w *= inv;
                }
            }
        }
    }

    /// Bakes top-4 strongest influences per vertex into GPU-ready `SKIN_INDICES4` + `SKIN_WEIGHTS4` (zero per-vertex alloc!).
    pub fn bake_to_gpu_top4(&self, attrs: &mut AttributeStore) {
        let vc = self.per_vertex.len();
        let mut indices: Vec<[u16; 4]> = Vec::with_capacity(vc);
        let mut weights: Vec<[f32; 4]> = Vec::with_capacity(vc);
        for list in &self.per_vertex {
            let mut top_b = [0u16; 4];
            let mut top_w = [0.0f32; 4];
            for &(bid, w) in list {
                if w <= 0.0 {
                    continue;
                }
                let mut min_k = 0usize;
                for k in 1..4 {
                    if top_w[k] < top_w[min_k] {
                        min_k = k;
                    }
                }
                if w > top_w[min_k] {
                    top_w[min_k] = w;
                    top_b[min_k] = bid;
                }
            }
            for a in 0..3 {
                for b_idx in (a + 1)..4 {
                    if top_w[b_idx] > top_w[a] {
                        top_w.swap(a, b_idx);
                        top_b.swap(a, b_idx);
                    }
                }
            }
            let sum = top_w[0] + top_w[1] + top_w[2] + top_w[3];
            if sum > 1e-8 {
                let inv = 1.0 / sum;
                for k in 0..4 {
                    top_w[k] *= inv;
                }
            }
            indices.push(top_b);
            weights.push(top_w);
        }
        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(indices));
        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(weights));
    }
}

/// Pose-Space Corrective Shape Key Driver (drives `ShapeKeyStack` weight from a bone's local bend angle!).
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectiveShapeDriver {
    pub bone_id: u16,
    pub shape_key_idx: usize,
    /// Local rotation axis `(0=X, 1=Y, 2=Z)` monitored on `bone_id`.
    pub axis: u8,
    pub angle_start_rad: f32,
    pub angle_full_rad: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: Option<u16>,
    pub connected: bool,
    pub deform: bool,
    pub inherit_rotation: bool,
    pub inherit_scale: bool,
    /// Rest-pose head & tail in skeleton space.
    pub head: [f32; 3],
    pub tail: [f32; 3],
    pub roll: f32,
    /// Envelope capsule parameters for Envelope Auto-Weighting.
    pub head_radius: f32,
    pub tail_radius: f32,
    pub envelope_distance: f32,
    /// Pose-mode local delta TRS (relative to rest pose).
    pub pose_location: [f32; 3],
    pub pose_rotation: [f32; 4],
    pub pose_scale: [f32; 3],
    /// Bendy Bone (B-Bone) parameters.
    pub bbone: BendyBoneParams,
    /// Per-bone IK angular limits, axis locks & stiffness.
    pub ik_limits: IkLimits,
    /// Ordered constraint stack evaluated during `Skeleton::evaluate`.
    pub constraints: Vec<BoneConstraint>,
}

impl Bone {
    pub fn length(&self) -> f32 {
        len3(sub3(self.tail, self.head)).max(1e-5)
    }

    /// Computes this bone's rest-pose world transform (Y-axis aligned along `tail - head` with `roll`).
    pub fn rest_transform(&self) -> BoneTransform {
        let dir = norm3(sub3(self.tail, self.head));
        let base_q = quat_from_two_vectors([0.0, 1.0, 0.0], dir);
        let roll_q = quat_from_axis_angle([0.0, 1.0, 0.0], self.roll);
        BoneTransform {
            translation: self.head,
            rotation: quat_norm(quat_mul(base_q, roll_q)),
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Complete Evaluated Skeleton Result ready for Zig SIMD LBS / DQS Skinning!
#[derive(Debug, Clone, Default)]
pub struct EvaluatedPose {
    pub world_transforms: Vec<BoneTransform>,
    pub world_tails: Vec<[f32; 3]>,
    pub skin_lbs: Vec<BoneMat3x4>,
    pub skin_dqs: Vec<DualQuat>,
}

/// Hierarchical Blender 5.3+ Skeleton & Constraint Solver.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Skeleton {
    pub name: String,
    pub bones: Vec<Bone>,
    pub collections: Vec<BoneCollection>,
    pub drivers: Vec<CorrectiveShapeDriver>,
    /// The animations of this skeleton. Their keys are in seconds, relative to the bones at rest.
    pub actions: Vec<Arc<RigAction>>,
}

impl Skeleton {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            bones: Vec::new(),
            collections: Vec::new(),
            drivers: Vec::new(),
            actions: Vec::new(),
        }
    }

    pub fn add_collection(&mut self, name: impl Into<String>, parent: Option<usize>) -> usize {
        let id = self.collections.len();
        self.collections.push(BoneCollection {
            name: name.into(),
            parent,
            visible: true,
            solo: false,
            bones: Vec::new(),
        });
        id
    }

    /// Edit-Mode **Recalculate Bone Roll** (`+X/-X/+Y/-Y/+Z/-Z/Cursor`) so local Z-axes align consistently!
    pub fn recalculate_roll(&mut self, mode: RollRecalcMode, cursor: [f32; 3]) -> u32 {
        let mut updated = 0u32;
        for b in &mut self.bones {
            let y_ax = norm3(sub3(b.tail, b.head));
            let target_z = match mode {
                RollRecalcMode::GlobalPosX => [1.0, 0.0, 0.0],
                RollRecalcMode::GlobalNegX => [-1.0, 0.0, 0.0],
                RollRecalcMode::GlobalPosY => [0.0, 1.0, 0.0],
                RollRecalcMode::GlobalNegY => [0.0, -1.0, 0.0],
                RollRecalcMode::GlobalPosZ => [0.0, 0.0, 1.0],
                RollRecalcMode::GlobalNegZ => [0.0, 0.0, -1.0],
                RollRecalcMode::Cursor => norm3(sub3(cursor, b.head)),
            };
            // Project target_z orthogonal to bone Y axis and compare to unrolled Z axis.
            let proj = sub3(target_z, scale3(y_ax, dot3(target_z, y_ax)));
            if len3(proj) < 1e-5 { continue; }
            let des_z = norm3(proj);
            let base_q = quat_from_two_vectors([0.0, 1.0, 0.0], y_ax);
            let base_z = quat_rotate(base_q, [0.0, 0.0, 1.0]);
            let base_x = quat_rotate(base_q, [1.0, 0.0, 0.0]);
            b.roll = dot3(des_z, base_x).atan2(dot3(des_z, base_z));
            updated += 1;
        }
        updated
    }

    pub fn add_bone(
        &mut self,
        name: impl Into<String>,
        parent: Option<u16>,
        head: [f32; 3],
        tail: [f32; 3],
        roll: f32,
    ) -> u16 {
        let id = self.bones.len() as u16;
        let len = len3(sub3(tail, head)).max(0.05);
        self.bones.push(Bone {
            name: name.into(),
            parent,
            connected: parent.is_some(),
            deform: true,
            inherit_rotation: true,
            inherit_scale: true,
            head,
            tail,
            roll,
            head_radius: len * 0.15,
            tail_radius: len * 0.10,
            envelope_distance: len * 0.45,
            pose_location: [0.0; 3],
            pose_rotation: quat_identity(),
            pose_scale: [1.0, 1.0, 1.0],
            bbone: BendyBoneParams::default(),
            ik_limits: IkLimits::default(),
            constraints: Vec::new(),
        });
        id
    }

    pub fn reset_pose(&mut self) {
        for b in &mut self.bones {
            b.pose_location = [0.0; 3];
            b.pose_rotation = quat_identity();
            b.pose_scale = [1.0, 1.0, 1.0];
        }
    }

    /// Takes a bone out of use. Its number stays, and what it already moves follows its parent, as do its children.
    pub fn retire_bone(&mut self, bone_id: u16) -> bool {
        let Some(bone) = self.bones.get_mut(bone_id as usize) else { return false };
        let parent = bone.parent;
        bone.name.clear();
        bone.deform = false;
        bone.constraints.clear();
        bone.pose_location = [0.0; 3];
        bone.pose_rotation = quat_identity();
        bone.pose_scale = [1.0; 3];
        for child in self.bones.iter_mut().filter(|b| b.parent == Some(bone_id)) {
            child.parent = parent;
            child.connected = false;
        }
        self.forget_bone_in_clips(bone_id, false);
        true
    }

    /// Renames `bone_id` in place. Returns `false` if out of range or `new_name` is blank.
    pub fn rename_bone(&mut self, bone_id: u16, new_name: impl Into<String>) -> bool {
        let trimmed = new_name.into().trim().to_string();
        if trimmed.is_empty() {
            return false;
        }
        let Some(b) = self.bones.get_mut(bone_id as usize) else {
            return false;
        };
        b.name = trimmed;
        true
    }

    /// Updates a bone's rest-pose head, tail, and roll. Rejects non-finite or zero-length segments.
    pub fn set_bone_rest(&mut self, bone_id: u16, head: [f32; 3], tail: [f32; 3], roll: f32) -> bool {
        if !head.iter().all(|v| v.is_finite()) || !tail.iter().all(|v| v.is_finite()) || !roll.is_finite() {
            return false;
        }
        let len = len3(sub3(tail, head));
        if len < 1e-4 {
            return false;
        }
        let Some(b) = self.bones.get_mut(bone_id as usize) else {
            return false;
        };
        b.head = head;
        b.tail = tail;
        b.roll = roll;
        true
    }

    /// Changes the rest of a bone so that, in the pose it has now, it goes from `head` to `tail`. In rest that is
    /// [`Self::set_bone_rest`]. `roll` is the roll at rest.
    pub fn place_bone(&mut self, bone_id: u16, head: [f32; 3], tail: [f32; 3], roll: f32) -> bool {
        if !head.iter().chain(&tail).all(|v| v.is_finite()) || !roll.is_finite() || len3(sub3(tail, head)) < 1e-4 {
            return false;
        }
        let Some(bone) = self.bones.get(bone_id as usize).cloned() else {
            return false;
        };
        let to_rest = match bone.parent.map(usize::from).filter(|&p| p < self.bones.len()) {
            Some(p) => self.bones[p].rest_transform().mul(self.evaluate().world_transforms[p].inverse()),
            None => BoneTransform::IDENTITY,
        };
        let from = to_rest.transform_point(head);
        let along = sub3(to_rest.transform_point(tail), from);
        let wanted = norm3(along);
        let up = [0.0, 1.0, 0.0];
        // At rest a bone is turned from upright about a level axis. The turn sought takes `shown`, where the roll and
        // the pose point an upright bone, to `wanted`, so its axis is also square to the line between those two.
        let shown = quat_rotate(quat_mul(quat_from_axis_angle(up, roll), quat_norm(bone.pose_rotation)), up);
        let mut axis = cross3(up, sub3(shown, wanted));
        if len3(axis) < 1e-7 {
            axis = cross3(up, shown);
        }
        let axis = if len3(axis) < 1e-7 { [1.0, 0.0, 0.0] } else { norm3(axis) };
        let square = |v: [f32; 3]| sub3(v, scale3(axis, dot3(v, axis)));
        let (shown, turned) = (square(shown), square(wanted));
        let angle = dot3(axis, cross3(shown, turned)).atan2(dot3(shown, turned));
        let direction = quat_rotate(quat_from_axis_angle(axis, angle), up);
        let bone = &mut self.bones[bone_id as usize];
        bone.roll = roll;
        bone.head = from;
        bone.tail = add3(from, direction);
        let moved = quat_rotate(bone.rest_transform().rotation, bone.pose_location);
        let stretch = if bone.pose_scale[1].abs() > 1e-6 { bone.pose_scale[1] } else { 1.0 };
        bone.head = sub3(from, moved);
        bone.tail = add3(bone.head, scale3(direction, len3(along) / stretch));
        true
    }

    /// Deletes `bone_id`, reparenting direct children to the removed bone's parent and remapping all indices.
    pub fn delete_bone(&mut self, bone_id: u16) -> bool {
        let bi = bone_id as usize;
        if bi >= self.bones.len() {
            return false;
        }
        let removed_parent = self.bones[bi].parent;
        self.bones.remove(bi);

        let remap_opt = |opt: Option<u16>| -> Option<u16> {
            match opt {
                None => None,
                Some(id) if id == bone_id => removed_parent.map(|p| if p > bone_id { p - 1 } else { p }),
                Some(id) if id > bone_id => Some(id - 1),
                Some(id) => Some(id),
            }
        };
        let remap_ref = |id: u16| -> Option<u16> {
            if id == bone_id {
                None
            } else if id > bone_id {
                Some(id - 1)
            } else {
                Some(id)
            }
        };

        for b in &mut self.bones {
            let was_child = b.parent == Some(bone_id);
            b.parent = remap_opt(b.parent);
            if was_child && b.parent.is_none() {
                b.connected = false;
            }
            b.constraints.retain_mut(|c| match c {
                BoneConstraint::CopyLocation { target_bone, .. }
                | BoneConstraint::CopyRotation { target_bone, .. }
                | BoneConstraint::CopyScale { target_bone, .. }
                | BoneConstraint::CopyTransforms { target_bone, .. } => {
                    if let Some(next) = remap_ref(*target_bone) {
                        *target_bone = next;
                        true
                    } else {
                        false
                    }
                }
                BoneConstraint::ChildOf { parent_bone, .. } => {
                    if let Some(next) = remap_ref(*parent_bone) {
                        *parent_bone = next;
                        true
                    } else {
                        false
                    }
                }
                BoneConstraint::Action { driver_bone, .. } => {
                    if let Some(next) = remap_ref(*driver_bone) {
                        *driver_bone = next;
                        true
                    } else {
                        false
                    }
                }
                BoneConstraint::Transformation { source_bone, .. } => {
                    if let Some(next) = remap_ref(*source_bone) {
                        *source_bone = next;
                        true
                    } else {
                        false
                    }
                }
                _ => true,
            });
        }
        for col in &mut self.collections {
            col.bones.retain_mut(|id| {
                if *id == bone_id {
                    false
                } else {
                    if *id > bone_id {
                        *id -= 1;
                    }
                    true
                }
            });
        }
        self.drivers.retain_mut(|d| {
            if d.bone_id == bone_id {
                false
            } else {
                if d.bone_id > bone_id {
                    d.bone_id -= 1;
                }
                true
            }
        });
        self.forget_bone_in_clips(bone_id, true);
        true
    }

    /// Bakes the current evaluated pose into each bone's rest head/tail/roll and resets pose deltas.
    pub fn apply_pose_as_rest(&mut self) -> bool {
        if self.bones.is_empty() {
            return false;
        }
        let pose = self.evaluate();
        let before = Skeleton { bones: self.bones.clone(), ..Skeleton::default() };
        for (i, b) in self.bones.iter_mut().enumerate() {
            let wt = pose.world_transforms[i];
            let new_head = wt.translation;
            let new_tail = pose.world_tails[i];
            let y_ax = norm3(sub3(new_tail, new_head));
            let posed_z = quat_rotate(wt.rotation, [0.0, 0.0, 1.0]);
            let proj = sub3(posed_z, scale3(y_ax, dot3(posed_z, y_ax)));
            let new_roll = if len3(proj) > 1e-5 {
                let des_z = norm3(proj);
                let base_q = quat_from_two_vectors([0.0, 1.0, 0.0], y_ax);
                let base_z = quat_rotate(base_q, [0.0, 0.0, 1.0]);
                let base_x = quat_rotate(base_q, [1.0, 0.0, 0.0]);
                dot3(des_z, base_x).atan2(dot3(des_z, base_z))
            } else {
                b.roll
            };
            b.head = new_head;
            b.tail = new_tail;
            b.roll = new_roll;
        }
        self.reset_pose();
        self.rebase_clips(&before);
        true
    }

    /// Finds the mirrored `.L`/`.R` or `_L`/`_R` counterpart bone index for `bone_id`, if present.
    pub fn find_mirror_bone(&self, bone_id: u16) -> Option<u16> {
        let name = &self.bones.get(bone_id as usize)?.name;
        let mirror = mirror_bone_name(name)?;
        self.bones.iter().position(|b| b.name == mirror).map(|i| i as u16)
    }

    /// Edit-Mode **Subdivide Bone** into `cuts + 1` connected chain bones!
    pub fn subdivide_bone(&mut self, bone_id: u16, cuts: u32) -> Vec<u16> {
        let bi = bone_id as usize;
        let n = cuts.clamp(1, 32) as usize;
        if bi >= self.bones.len() {
            return Vec::new();
        }
        let orig = self.bones[bi].clone();
        let segs = n + 1;
        let step = scale3(sub3(orig.tail, orig.head), 1.0 / segs as f32);
        self.bones[bi].tail = add3(orig.head, step);
        let mut prev_id = bone_id;
        let mut created = vec![bone_id];
        for s in 1..segs {
            let h = add3(orig.head, scale3(step, s as f32));
            let t = add3(orig.head, scale3(step, (s + 1) as f32));
            let nid = self.add_bone(format!("{}.{:03}", orig.name, s), Some(prev_id), h, t, orig.roll);
            prev_id = nid;
            created.push(nid);
        }
        // Re-parent any existing children of `bone_id` to the final tail bone.
        for (idx, b) in self.bones.iter_mut().enumerate() {
            if idx != bi && !created.contains(&(idx as u16)) && b.parent == Some(bone_id) {
                b.parent = Some(prev_id);
            }
        }
        created
    }

    /// Edit-Mode **Symmetrize Skeleton** across X: mirrors every `.L`/`.R` (and `_L`/`_R`) bone to its missing counterpart!
    pub fn symmetrize_x(&mut self) -> u32 {
        let orig_len = self.bones.len();
        let mut map_src_to_dst = vec![None; orig_len];
        let mut created = 0u32;
        for i in 0..orig_len {
            let Some(mirrored_name) = mirror_bone_name(&self.bones[i].name) else {
                continue;
            };
            if let Some(existing) = self.bones.iter().position(|b| b.name == mirrored_name) {
                map_src_to_dst[i] = Some(existing as u16);
                continue;
            }
            let src = self.bones[i].clone();
            let parent_m = src.parent.map(|p| {
                if let Some(mapped) = map_src_to_dst.get(p as usize).and_then(|&x| x) {
                    mapped
                } else if let Some(p_mirror) = self.find_mirror_bone(p) {
                    p_mirror
                } else {
                    p
                }
            });
            let nid = self.add_bone(
                mirrored_name,
                parent_m,
                [-src.head[0], src.head[1], src.head[2]],
                [-src.tail[0], src.tail[1], src.tail[2]],
                -src.roll,
            );
            let dst = &mut self.bones[nid as usize];
            dst.connected = src.connected;
            dst.deform = src.deform;
            dst.inherit_rotation = src.inherit_rotation;
            dst.inherit_scale = src.inherit_scale;
            dst.head_radius = src.head_radius;
            dst.tail_radius = src.tail_radius;
            dst.envelope_distance = src.envelope_distance;
            map_src_to_dst[i] = Some(nid);
            created += 1;
        }
        created
    }

    /// Evaluates hierarchical FK, all 22 Bone Constraints, and emits LBS + DQS skinning palettes!
    pub fn evaluate(&self) -> EvaluatedPose {
        self.evaluate_with_targets(&[])
    }

    /// Evaluates FK + all 22 Bone Constraints including AVX2 `RayBvh` `Shrinkwrap` surface targets!
    pub fn evaluate_with_targets(&self, shrinkwrap_targets: &[(&GeometryStore, &RayBvh)]) -> EvaluatedPose {
        let n = self.bones.len();
        if n == 0 {
            return EvaluatedPose::default();
        }
        let rest_world: Vec<BoneTransform> = self.bones.iter().map(Bone::rest_transform).collect();
        let inv_bind: Vec<BoneTransform> = rest_world.iter().map(|t| t.inverse()).collect();

        // 1. Hierarchical FK evaluation (topological order: parent index < child index or iterative settle).
        let mut world = vec![BoneTransform::IDENTITY; n];
        let mut computed = vec![false; n];
        for _pass in 0..n.max(1) {
            let mut progress = false;
            for i in 0..n {
                if computed[i] { continue; }
                let b = &self.bones[i];
                let local_pose = BoneTransform {
                    translation: b.pose_location,
                    rotation: quat_norm(b.pose_rotation),
                    scale: b.pose_scale,
                };
                if let Some(p) = b.parent {
                    let pu = p as usize;
                    if pu < n && !computed[pu] { continue; }
                    let p_world = if pu < n { world[pu] } else { BoneTransform::IDENTITY };
                    let p_rest_inv = if pu < n { inv_bind[pu] } else { BoneTransform::IDENTITY };
                    let rest_local = p_rest_inv.mul(rest_world[i]);
                    let mut posed_local = rest_local.mul(local_pose);
                    if !b.inherit_rotation {
                        posed_local.rotation = quat_norm(quat_mul(quat_conj(p_world.rotation), quat_mul(rest_world[i].rotation, local_pose.rotation)));
                    }
                    if !b.inherit_scale {
                        let inv_ps = [
                            1.0 / p_world.scale[0].max(1e-6),
                            1.0 / p_world.scale[1].max(1e-6),
                            1.0 / p_world.scale[2].max(1e-6),
                        ];
                        posed_local.scale = [
                            local_pose.scale[0] * inv_ps[0],
                            local_pose.scale[1] * inv_ps[1],
                            local_pose.scale[2] * inv_ps[2],
                        ];
                    }
                    world[i] = p_world.mul(posed_local);
                } else {
                    world[i] = rest_world[i].mul(local_pose);
                }
                computed[i] = true;
                progress = true;
            }
            if !progress { break; }
        }

        // 2. Evaluate Bone Constraints (FK constraints first, then IK & Spline IK chains!).
        for i in 0..n {
            for c in &self.bones[i].constraints {
                match c {
                    BoneConstraint::CopyLocation { target_bone, axes, offset, influence } => {
                        let tu = *target_bone as usize;
                        if tu >= n { continue; }
                        let inf = influence.clamp(0.0, 1.0);
                        let src = world[tu].translation;
                        for k in 0..3 {
                            if axes[k] {
                                let tgt = if *offset { world[i].translation[k] + src[k] } else { src[k] };
                                world[i].translation[k] += (tgt - world[i].translation[k]) * inf;
                            }
                        }
                    }
                    BoneConstraint::CopyRotation { target_bone, axes, invert, influence } => {
                        let tu = *target_bone as usize;
                        if tu >= n { continue; }
                        let inf = influence.clamp(0.0, 1.0);
                        if axes.iter().all(|&a| a) && invert.iter().all(|&v| !v) {
                            world[i].rotation = quat_slerp(world[i].rotation, world[tu].rotation, inf);
                        } else {
                            let mut cur_e = quat_to_euler_xyz(world[i].rotation);
                            let tgt_e = quat_to_euler_xyz(world[tu].rotation);
                            for k in 0..3 {
                                if axes[k] {
                                    let v = if invert[k] { -tgt_e[k] } else { tgt_e[k] };
                                    cur_e[k] += (v - cur_e[k]) * inf;
                                }
                            }
                            world[i].rotation = quat_from_euler_xyz(cur_e);
                        }
                    }
                    BoneConstraint::CopyScale { target_bone, axes, influence } => {
                        let tu = *target_bone as usize;
                        if tu >= n { continue; }
                        let inf = influence.clamp(0.0, 1.0);
                        for k in 0..3 {
                            if axes[k] {
                                world[i].scale[k] += (world[tu].scale[k] - world[i].scale[k]) * inf;
                            }
                        }
                    }
                    BoneConstraint::CopyTransforms { target_bone, influence } => {
                        let tu = *target_bone as usize;
                        if tu >= n { continue; }
                        let inf = influence.clamp(0.0, 1.0);
                        for k in 0..3 {
                            world[i].translation[k] += (world[tu].translation[k] - world[i].translation[k]) * inf;
                            world[i].scale[k] += (world[tu].scale[k] - world[i].scale[k]) * inf;
                        }
                        world[i].rotation = quat_slerp(world[i].rotation, world[tu].rotation, inf);
                    }
                    BoneConstraint::DampedTrack { target_pos, influence } => {
                        let dir = sub3(*target_pos, world[i].translation);
                        if len3(dir) > 1e-6 {
                            let cur_y = quat_rotate(world[i].rotation, [0.0, 1.0, 0.0]);
                            let delta = quat_from_two_vectors(cur_y, dir);
                            let full = quat_norm(quat_mul(delta, world[i].rotation));
                            world[i].rotation = quat_slerp(world[i].rotation, full, influence.clamp(0.0, 1.0));
                        }
                    }
                    BoneConstraint::TrackTo { target_pos, up_vec, influence } => {
                        let y_ax = norm3(sub3(*target_pos, world[i].translation));
                        let mut x_ax = cross3(y_ax, norm3(*up_vec));
                        if len3(x_ax) < 1e-5 { x_ax = [1.0, 0.0, 0.0]; }
                        x_ax = norm3(x_ax);
                        let z_ax = cross3(x_ax, y_ax);
                        let q_aim = quat_from_basis(x_ax, y_ax, z_ax);
                        world[i].rotation = quat_slerp(world[i].rotation, q_aim, influence.clamp(0.0, 1.0));
                    }
                    BoneConstraint::StretchTo { target_pos, volume_preserve, bulge_min, bulge_max, influence } => {
                        let vec = sub3(*target_pos, world[i].translation);
                        let dist = len3(vec);
                        let rest_l = self.bones[i].length();
                        if dist > 1e-5 {
                            let inf = influence.clamp(0.0, 1.0);
                            let cur_y = quat_rotate(world[i].rotation, [0.0, 1.0, 0.0]);
                            let q_aim = quat_norm(quat_mul(quat_from_two_vectors(cur_y, vec), world[i].rotation));
                            world[i].rotation = quat_slerp(world[i].rotation, q_aim, inf);
                            let sy = dist / rest_l;
                            let sxz = if *volume_preserve { (1.0 / sy.sqrt()).clamp(*bulge_min, *bulge_max) } else { 1.0 };
                            world[i].scale[1] += (sy - world[i].scale[1]) * inf;
                            world[i].scale[0] += (sxz - world[i].scale[0]) * inf;
                            world[i].scale[2] += (sxz - world[i].scale[2]) * inf;
                        }
                    }
                    BoneConstraint::LimitLocation { min, max, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        for k in 0..3 {
                            let mut v = world[i].translation[k];
                            if let Some(lo) = min[k] { v = v.max(lo); }
                            if let Some(hi) = max[k] { v = v.min(hi); }
                            world[i].translation[k] += (v - world[i].translation[k]) * inf;
                        }
                    }
                    BoneConstraint::LimitRotation { min_rad, max_rad, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        let mut e = quat_to_euler_xyz(world[i].rotation);
                        for k in 0..3 {
                            if let Some(lo) = min_rad[k] { e[k] = e[k].max(lo); }
                            if let Some(hi) = max_rad[k] { e[k] = e[k].min(hi); }
                        }
                        world[i].rotation = quat_slerp(world[i].rotation, quat_from_euler_xyz(e), inf);
                    }
                    BoneConstraint::LimitScale { min, max, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        for k in 0..3 {
                            let mut v = world[i].scale[k];
                            if let Some(lo) = min[k] { v = v.max(lo); }
                            if let Some(hi) = max[k] { v = v.min(hi); }
                            world[i].scale[k] += (v - world[i].scale[k]) * inf;
                        }
                    }
                    BoneConstraint::Ik { target_pos, pole_target, chain_len, iterations, allow_stretch, influence } => {
                        solve_ik_chain(
                            &self.bones,
                            &mut world,
                            i,
                            *target_pos,
                            *pole_target,
                            *chain_len,
                            *iterations,
                            *allow_stretch,
                            influence.clamp(0.0, 1.0),
                        );
                    }
                    BoneConstraint::SplineIk { control_points, chain_len, even_divisions, influence } => {
                        solve_spline_ik(
                            &self.bones,
                            &mut world,
                            i,
                            control_points,
                            *chain_len,
                            *even_divisions,
                            influence.clamp(0.0, 1.0),
                        );
                    }
                    BoneConstraint::LockedTrack { target_pos, lock_axis, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        let ax_local = match lock_axis % 3 {
                            0 => [1.0, 0.0, 0.0],
                            1 => [0.0, 1.0, 0.0],
                            _ => [0.0, 0.0, 1.0],
                        };
                        let lock_w = norm3(quat_rotate(world[i].rotation, ax_local));
                        let to_t = sub3(*target_pos, world[i].translation);
                        let proj_t = sub3(to_t, scale3(lock_w, dot3(to_t, lock_w)));
                        let cur_track = quat_rotate(world[i].rotation, if *lock_axis % 3 == 1 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] });
                        let proj_c = sub3(cur_track, scale3(lock_w, dot3(cur_track, lock_w)));
                        if len3(proj_t) > 1e-5 && len3(proj_c) > 1e-5 {
                            let dq = quat_from_two_vectors(proj_c, proj_t);
                            let full = quat_norm(quat_mul(dq, world[i].rotation));
                            world[i].rotation = quat_slerp(world[i].rotation, full, inf);
                        }
                    }
                    BoneConstraint::MaintainVolume { free_axis, volume, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        let ax = (*free_axis as usize) % 3;
                        let s_free = world[i].scale[ax].abs().max(1e-4);
                        let s_other = (volume.max(0.01) / s_free).sqrt();
                        for k in 0..3 {
                            if k != ax {
                                world[i].scale[k] += (s_other - world[i].scale[k]) * inf;
                            }
                        }
                    }
                    BoneConstraint::LimitDistance { target_pos, distance, mode, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        let v = sub3(world[i].translation, *target_pos);
                        let d = len3(v);
                        let desired_d = match mode {
                            LimitDistanceMode::Inside => d.min(*distance),
                            LimitDistanceMode::Outside => d.max(*distance),
                            LimitDistanceMode::OnSurface => *distance,
                        };
                        if (desired_d - d).abs() > 1e-6 && d > 1e-6 {
                            let tgt = add3(*target_pos, scale3(v, desired_d / d));
                            world[i].translation = add3(world[i].translation, scale3(sub3(tgt, world[i].translation), inf));
                        }
                    }
                    BoneConstraint::Floor { plane_origin, plane_normal, offset, influence } => {
                        let inf = influence.clamp(0.0, 1.0);
                        let n = norm3(*plane_normal);
                        let signed = dot3(sub3(world[i].translation, *plane_origin), n);
                        if signed < *offset {
                            let push = (*offset - signed) * inf;
                            world[i].translation = add3(world[i].translation, scale3(n, push));
                        }
                    }
                    BoneConstraint::ChildOf { parent_bone, inverse_offset, influence } => {
                        let pu = *parent_bone as usize;
                        if pu < n {
                            let inf = influence.clamp(0.0, 1.0);
                            let target = world[pu].mul(*inverse_offset).mul(rest_world[i]);
                            for k in 0..3 {
                                world[i].translation[k] += (target.translation[k] - world[i].translation[k]) * inf;
                                world[i].scale[k] += (target.scale[k] - world[i].scale[k]) * inf;
                            }
                            world[i].rotation = quat_slerp(world[i].rotation, target.rotation, inf);
                        }
                    }
                    BoneConstraint::ClampTo { curve_points, cyclic, influence } => {
                        if curve_points.len() >= 2 {
                            let inf = influence.clamp(0.0, 1.0);
                            let p = world[i].translation;
                            let mut best = curve_points[0];
                            let mut best_d2 = f32::INFINITY;
                            let seg_count = if *cyclic { curve_points.len() } else { curve_points.len() - 1 };
                            for s in 0..seg_count {
                                let a = curve_points[s];
                                let b = curve_points[(s + 1) % curve_points.len()];
                                let ab = sub3(b, a);
                                let ab2 = dot3(ab, ab).max(1e-8);
                                let t = (dot3(sub3(p, a), ab) / ab2).clamp(0.0, 1.0);
                                let q = add3(a, scale3(ab, t));
                                let d2 = dot3(sub3(p, q), sub3(p, q));
                                if d2 < best_d2 { best_d2 = d2; best = q; }
                            }
                            world[i].translation = add3(p, scale3(sub3(best, p), inf));
                        }
                    }
                    BoneConstraint::FollowPath { curve_points, offset_t, follow_curve, influence } => {
                        if curve_points.len() >= 2 {
                            let inf = influence.clamp(0.0, 1.0);
                            let u = offset_t.clamp(0.0, 1.0) * (curve_points.len() - 1) as f32;
                            let idx = (u.floor() as usize).min(curve_points.len() - 2);
                            let frac = u - idx as f32;
                            let pos = add3(curve_points[idx], scale3(sub3(curve_points[idx + 1], curve_points[idx]), frac));
                            world[i].translation = add3(world[i].translation, scale3(sub3(pos, world[i].translation), inf));
                            if *follow_curve {
                                let dir = sub3(curve_points[idx + 1], curve_points[idx]);
                                if len3(dir) > 1e-5 {
                                    let cur_y = quat_rotate(world[i].rotation, [0.0, 1.0, 0.0]);
                                    let q_tgt = quat_norm(quat_mul(quat_from_two_vectors(cur_y, dir), world[i].rotation));
                                    world[i].rotation = quat_slerp(world[i].rotation, q_tgt, inf);
                                }
                            }
                        }
                    }
                    BoneConstraint::Action { driver_bone, driver_axis, min_rad, max_rad, target_loc, target_rot, target_scale, influence } => {
                        let du = *driver_bone as usize;
                        if du < n {
                            let e = quat_to_euler_xyz(self.bones[du].pose_rotation);
                            let ang = e[(*driver_axis as usize) % 3];
                            let span = (*max_rad - *min_rad).abs().max(1e-5);
                            let fac = (((ang - *min_rad) / span).clamp(0.0, 1.0)) * influence.clamp(0.0, 1.0);
                            for k in 0..3 {
                                world[i].translation[k] += target_loc[k] * fac;
                                world[i].scale[k] += (target_scale[k] - 1.0) * fac;
                            }
                            let delta_r = quat_slerp(quat_identity(), *target_rot, fac);
                            world[i].rotation = quat_norm(quat_mul(world[i].rotation, delta_r));
                        }
                    }
                    BoneConstraint::Transformation { source_bone, from_axis, from_min, from_max, to_axis, to_min, to_max, clamp, influence } => {
                        let su = *source_bone as usize;
                        if su < n {
                            let val = world[su].translation[(*from_axis as usize) % 3];
                            let mut u = (val - *from_min) / (*from_max - *from_min).max(1e-5);
                            if *clamp { u = u.clamp(0.0, 1.0); }
                            let mapped = *to_min + (*to_max - *to_min) * u;
                            let ta = (*to_axis as usize) % 3;
                            world[i].translation[ta] += (mapped - world[i].translation[ta]) * influence.clamp(0.0, 1.0);
                        }
                    }
                    BoneConstraint::Shrinkwrap { target_index, project_dir, distance_offset, influence } => {
                        if let Some(&(tg, tbvh)) = shrinkwrap_targets.get(*target_index) {
                            let dir = norm3(*project_dir);
                            let orig = sub3(world[i].translation, scale3(dir, 0.5));
                            if let Some(hit) = tbvh.raycast(tg, orig, dir, 100.0) {
                                let tgt = add3(hit.position, scale3(hit.normal, *distance_offset));
                                let inf = influence.clamp(0.0, 1.0);
                                world[i].translation = add3(world[i].translation, scale3(sub3(tgt, world[i].translation), inf));
                            }
                        }
                    }
                }
            }
        }

        // 3. Emit world tails + LBS `BoneMat3x4` + DQS `DualQuat` palettes (`world_pose * inv_bind`).
        let mut world_tails = Vec::with_capacity(n);
        let mut skin_lbs = Vec::with_capacity(n);
        let mut skin_dqs = Vec::with_capacity(n);
        for i in 0..n {
            let tail = world[i].transform_point([0.0, self.bones[i].length(), 0.0]);
            world_tails.push(tail);
            let skin_t = world[i].mul(inv_bind[i]);
            skin_lbs.push(skin_t.to_mat3x4());
            skin_dqs.push(skin_t.to_dual_quat());
        }
        EvaluatedPose {
            world_transforms: world,
            world_tails,
            skin_lbs,
            skin_dqs,
        }
    }

    /// Evaluates curved **Bendy Bone (B-Bone)** segment transforms along `bone_id` via cubic Hermite interpolation!
    pub fn evaluate_bbone_segments(&self, pose: &EvaluatedPose, bone_id: u16) -> Vec<BoneTransform> {
        let bi = bone_id as usize;
        if bi >= self.bones.len() || bi >= pose.world_transforms.len() {
            return Vec::new();
        }
        let b = &self.bones[bi];
        let segs = b.bbone.segments.clamp(1, 32) as usize;
        let base = pose.world_transforms[bi];
        let len = b.length();
        let p0 = [0.0f32, 0.0, 0.0];
        let p1 = [0.0f32, len, 0.0];
        let t0 = [b.bbone.curve_in_x * len, b.bbone.ease_in * len, b.bbone.curve_in_z * len];
        let t1 = [-b.bbone.curve_out_x * len, b.bbone.ease_out * len, -b.bbone.curve_out_z * len];

        let mut out = Vec::with_capacity(segs);
        for s in 0..segs {
            let u = (s as f32 + 0.5) / segs as f32;
            let u2 = u * u;
            let u3 = u2 * u;
            let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            let h10 = u3 - 2.0 * u2 + u;
            let h01 = -2.0 * u3 + 3.0 * u2;
            let h11 = u3 - u2;
            let local_pos = [
                h00 * p0[0] + h10 * t0[0] + h01 * p1[0] + h11 * t1[0],
                h00 * p0[1] + h10 * t0[1] + h01 * p1[1] + h11 * t1[1],
                h00 * p0[2] + h10 * t0[2] + h01 * p1[2] + h11 * t1[2],
            ];
            let dh00 = 6.0 * u2 - 6.0 * u;
            let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
            let dh01 = -6.0 * u2 + 6.0 * u;
            let dh11 = 3.0 * u2 - 2.0 * u;
            let tang = norm3([
                dh00 * p0[0] + dh10 * t0[0] + dh01 * p1[0] + dh11 * t1[0],
                dh00 * p0[1] + dh10 * t0[1] + dh01 * p1[1] + dh11 * t1[1],
                dh00 * p0[2] + dh10 * t0[2] + dh01 * p1[2] + dh11 * t1[2],
            ]);
            let roll = b.bbone.roll_in + (b.bbone.roll_out - b.bbone.roll_in) * u;
            let q_seg = quat_norm(quat_mul(quat_from_two_vectors([0.0, 1.0, 0.0], tang), quat_from_axis_angle([0.0, 1.0, 0.0], roll)));
            let sx = b.bbone.scale_in[0] + (b.bbone.scale_out[0] - b.bbone.scale_in[0]) * u;
            let sz = b.bbone.scale_in[1] + (b.bbone.scale_out[1] - b.bbone.scale_in[1]) * u;
            out.push(base.mul(BoneTransform {
                translation: local_pos,
                rotation: q_seg,
                scale: [sx, 1.0, sz],
            }));
        }
        out
    }

    /// Curved **Bendy Bone (B-Bone) Mesh Skinning**: deforms rest-pose vertices along curved Hermite B-Bone
    /// segments for every bone with `bbone.segments > 1` (and rigid LBS for single-segment bones), parallelized across 16 cores!
    pub fn deform_mesh_with_bbones(
        &self,
        pose: &EvaluatedPose,
        skin: &SkinData,
        geom: &mut GeometryStore,
        attrs: &AttributeStore,
        dirty: &mut DirtyTracker,
    ) -> bool {
        let vc = geom.vertex_count();
        if vc == 0 || skin.rest_px.len() != vc || self.bones.is_empty() {
            return false;
        }
        let Some(AttrColumn::U16x4(bone_ids)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { return false; };
        let Some(AttrColumn::Vec4(weights)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { return false; };

        let nb = self.bones.len();
        // Precomputed linear row `(y_row[0..3] . rp + y_row[3]) = local_y / bone_len` for B-bones.
        let mut bbone_u_row = vec![[0.0f32; 4]; nb];
        let mut seg_starts = Vec::with_capacity(nb + 1);
        let mut seg_mats = Vec::with_capacity(nb * 2);
        seg_starts.push(0u32);
        for bi in 0..nb {
            if self.bones[bi].bbone.segments <= 1 {
                seg_mats.push(pose.skin_lbs[bi]);
            } else {
                let rw = self.bones[bi].rest_transform();
                let inv_rw = rw.inverse().to_mat3x4();
                let len = self.bones[bi].length();
                let inv_len = 1.0 / len;
                bbone_u_row[bi] = [
                    inv_rw.m10 * inv_len,
                    inv_rw.m11 * inv_len,
                    inv_rw.m12 * inv_len,
                    inv_rw.ty * inv_len,
                ];
                let segs = self.evaluate_bbone_segments(pose, bi as u16);
                let ns = segs.len();
                for (s, st) in segs.into_iter().enumerate() {
                    let u = (s as f32 + 0.5) / ns as f32;
                    let seg_rest = rw.mul(BoneTransform {
                        translation: [0.0, u * len, 0.0],
                        rotation: quat_identity(),
                        scale: [1.0, 1.0, 1.0],
                    });
                    seg_mats.push(st.mul(seg_rest.inverse()).to_mat3x4());
                }
            }
            seg_starts.push(seg_mats.len() as u32);
        }

        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        let u_row_ref = &bbone_u_row;
        let starts_ref = &seg_starts;
        let mats_ref = &seg_mats;

        parallel_for(vc, 2048, |s, e| unsafe {
            let dpx = px_p as *mut f32;
            let dpy = py_p as *mut f32;
            let dpz = pz_p as *mut f32;
            for v in s..e {
                let rp = [skin.rest_px[v], skin.rest_py[v], skin.rest_pz[v]];
                let bs = bone_ids[v];
                let ws = weights[v];
                let (mut ox, mut oy, mut oz, mut wsum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..4 {
                    let w = ws[k];
                    if w <= 1e-6 { continue; }
                    let bi = bs[k] as usize;
                    if bi >= nb { continue; }
                    let sb = starts_ref[bi] as usize;
                    let se = starts_ref[bi + 1] as usize;
                    let seg_len = se - sb;
                    let m = if seg_len == 1 {
                        mats_ref[sb]
                    } else {
                        let r = u_row_ref[bi];
                        let u = (r[0] * rp[0] + r[1] * rp[1] + r[2] * rp[2] + r[3]).clamp(0.0, 0.9999);
                        let si = ((u * seg_len as f32) as usize).min(seg_len - 1);
                        mats_ref[sb + si]
                    };
                    ox += (m.m00 * rp[0] + m.m01 * rp[1] + m.m02 * rp[2] + m.tx) * w;
                    oy += (m.m10 * rp[0] + m.m11 * rp[1] + m.m12 * rp[2] + m.ty) * w;
                    oz += (m.m20 * rp[0] + m.m21 * rp[1] + m.m22 * rp[2] + m.tz) * w;
                    wsum += w;
                }
                if wsum > 1e-6 {
                    let inv = 1.0 / wsum;
                    *dpx.add(v) = ox * inv;
                    *dpy.add(v) = oy * inv;
                    *dpz.add(v) = oz * inv;
                }
            }
        });
        geom.recompute_aabb();
        dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED));
        true
    }

    /// Evaluates Pose-Space Corrective Shape Key Drivers from current bone pose rotations into `shape_keys`!
    pub fn apply_corrective_drivers(&self, shape_keys: &mut ShapeKeyStack) -> u32 {
        let mut updated = 0u32;
        for drv in &self.drivers {
            let Some(b) = self.bones.get(drv.bone_id as usize) else { continue; };
            let e = quat_to_euler_xyz(b.pose_rotation);
            let ang = e[(drv.axis as usize).min(2)];
            let span = drv.angle_full_rad - drv.angle_start_rad;
            let w = if span.abs() > 1e-6 {
                ((ang - drv.angle_start_rad) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if shape_keys.set_weight(drv.shape_key_idx, w) {
                updated += 1;
            }
        }
        updated
    }

    /// Computes **Blender Envelope Auto-Weights** (tapered capsule distance falloff) in tight flat L1-cache loops!
    pub fn compute_envelope_weights(&self, geom: &GeometryStore, attrs: &mut AttributeStore) -> bool {
        #[derive(Clone, Copy)]
        struct EnvBone {
            bid: u16,
            hx: f32,
            hy: f32,
            hz: f32,
            abx: f32,
            aby: f32,
            abz: f32,
            inv_ab2: f32,
            head_r: f32,
            dr: f32,
            env_d: f32,
            inv_env_d: f32,
        }

        let vc = geom.vertex_count();
        let env_bones: Vec<EnvBone> = self
            .bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.deform)
            .map(|(i, b)| {
                let abx = b.tail[0] - b.head[0];
                let aby = b.tail[1] - b.head[1];
                let abz = b.tail[2] - b.head[2];
                let ab2 = (abx * abx + aby * aby + abz * abz).max(1e-8);
                let env_d = b.envelope_distance.max(1e-5);
                EnvBone {
                    bid: i as u16,
                    hx: b.head[0],
                    hy: b.head[1],
                    hz: b.head[2],
                    abx,
                    aby,
                    abz,
                    inv_ab2: 1.0 / ab2,
                    head_r: b.head_radius,
                    dr: b.tail_radius - b.head_radius,
                    env_d,
                    inv_env_d: 1.0 / env_d,
                }
            })
            .collect();
        if vc == 0 || env_bones.is_empty() {
            return false;
        }
        let mut indices: Vec<[u16; 4]> = Vec::with_capacity(vc);
        let mut weights: Vec<[f32; 4]> = Vec::with_capacity(vc);
        // SAFETY: Copy POD types; `parallel_for(vc, ...)` below writes every index `0..vc` unconditionally.
        unsafe {
            indices.set_len(vc);
            weights.set_len(vc);
        }
        let idx_p = indices.as_mut_ptr() as usize;
        let wts_p = weights.as_mut_ptr() as usize;
        let bones_ref = &env_bones;

        parallel_for(vc, 2048, |s, e| unsafe {
            let di = idx_p as *mut [u16; 4];
            let dw = wts_p as *mut [f32; 4];
            for v in s..e {
                let px = geom.px[v];
                let py = geom.py[v];
                let pz = geom.pz[v];
                let mut top_b = [0u16; 4];
                let mut top_w = [0.0f32; 4];
                let mut min_k = 0usize;
                let mut min_w = 0.0f32;
                let mut nearest_b = bones_ref[0].bid;
                let mut nearest_d2 = f32::INFINITY;

                for b in bones_ref {
                    let apx = px - b.hx;
                    let apy = py - b.hy;
                    let apz = pz - b.hz;
                    let t = ((apx * b.abx + apy * b.aby + apz * b.abz) * b.inv_ab2).clamp(0.0, 1.0);
                    let dx = apx - b.abx * t;
                    let dy = apy - b.aby * t;
                    let dz = apz - b.abz * t;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < nearest_d2 {
                        nearest_d2 = d2;
                        nearest_b = b.bid;
                    }
                    let rad = b.head_r + b.dr * t;
                    let outer = rad + b.env_d;
                    let raw_w = if d2 <= rad * rad {
                        1.0
                    } else if d2 < outer * outer {
                        let dist = d2.sqrt();
                        let u = 1.0 - (dist - rad) * b.inv_env_d;
                        u * u
                    } else {
                        // Far falloff is strictly <= 0.05; skip sqrt completely when top-4 already beat 0.05!
                        if min_w >= 0.05 {
                            continue;
                        }
                        let excess = d2.sqrt() - rad;
                        0.05 / (1.0 + excess * excess * 8.0)
                    };
                    let w = if raw_w.is_finite() { raw_w.clamp(0.0, 1.0) } else { 0.0 };
                    if w > min_w {
                        top_w[min_k] = w;
                        top_b[min_k] = b.bid;
                        let mut nk = 0usize;
                        let mut nw = top_w[0];
                        for k in 1..4 {
                            if top_w[k] < nw {
                                nw = top_w[k];
                                nk = k;
                            }
                        }
                        min_k = nk;
                        min_w = nw;
                    }
                }
                let sum = top_w[0] + top_w[1] + top_w[2] + top_w[3];
                if sum.is_finite() && sum > 1e-8 {
                    let inv = 1.0 / sum;
                    for k in 0..4 {
                        top_w[k] *= inv;
                    }
                    for a in 0..3 {
                        for b_idx in (a + 1)..4 {
                            if top_w[b_idx] > top_w[a] {
                                top_w.swap(a, b_idx);
                                top_b.swap(a, b_idx);
                            }
                        }
                    }
                } else {
                    top_b = [nearest_b, 0, 0, 0];
                    top_w = [1.0, 0.0, 0.0, 0.0];
                }
                *di.add(v) = top_b;
                *dw.add(v) = top_w;
            }
        });

        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(indices));
        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(weights));
        true
    }

    /// **True Baran & Popović Geodesic Bone Heat Auto-Weights** on all deform bones of this `Skeleton`:
    /// uses AVX2 BVH8 line-of-sight visibility + cotangent heat diffusion so adjacent limbs/fingers never bleed!
    pub fn compute_heat_weights(&self, geom: &mut GeometryStore, attrs: &mut AttributeStore, diffusion_strength: u32) -> bool {
        let deform: Vec<(u16, ([f32; 3], [f32; 3]))> = self
            .bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.deform)
            .map(|(i, b)| (i as u16, (b.head, b.tail)))
            .collect();
        if deform.is_empty() {
            return false;
        }
        let segs: Vec<([f32; 3], [f32; 3])> = deform.iter().map(|&(_, s)| s).collect();
        if !crate::skin::SkinData::compute_automatic_weights(geom, attrs, &segs, diffusion_strength) {
            return false;
        }
        // Remap compact deform-bone indices back to original Skeleton bone indices if any non-deform bones exist.
        if deform.len() != self.bones.len() {
            if let Some(AttrColumn::U16x4(idx4)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
                for row in idx4.iter_mut() {
                    for slot in row.iter_mut() {
                        let di = (*slot as usize).min(deform.len() - 1);
                        *slot = deform[di].0;
                    }
                }
            }
        }
        true
    }
}

fn quat_from_basis(x: [f32; 3], y: [f32; 3], z: [f32; 3]) -> [f32; 4] {
    let m00 = x[0]; let m01 = y[0]; let m02 = z[0];
    let m10 = x[1]; let m11 = y[1]; let m12 = z[1];
    let m20 = x[2]; let m21 = y[2]; let m22 = z[2];
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    quat_norm(q)
}

/// Exact Analytical 2-Bone IK (with Pole Target!) + Multi-Bone FABRIK IK Solver!
#[allow(clippy::too_many_arguments)]
fn solve_ik_chain(
    bones: &[Bone],
    world: &mut [BoneTransform],
    tip_bone: usize,
    target_pos: [f32; 3],
    pole_target: Option<[f32; 3]>,
    chain_len: u32,
    iterations: u32,
    allow_stretch: bool,
    influence: f32,
) {
    if influence <= 1e-6 {
        return;
    }
    // Gather chain from root -> tip (`chain[0]` = root, `chain.last()` = `tip_bone`).
    let mut chain = vec![tip_bone];
    let max_c = if chain_len == 0 { bones.len() } else { chain_len as usize };
    let mut cur = tip_bone;
    while chain.len() < max_c {
        let Some(p) = bones[cur].parent else { break; };
        let pu = p as usize;
        if pu >= bones.len() || chain.contains(&pu) { break; }
        chain.push(pu);
        cur = pu;
    }
    chain.reverse();
    let m = chain.len();
    if m == 0 {
        return;
    }
    let lengths: Vec<f32> = chain.iter().map(|&bi| bones[bi].length()).collect();
    let total_len: f32 = lengths.iter().sum();

    // Build joint positions `pts[0..=m]`.
    let mut pts = Vec::with_capacity(m + 1);
    for &bi in &chain {
        pts.push(world[bi].translation);
    }
    let last_bi = chain[m - 1];
    pts.push(world[last_bi].transform_point([0.0, lengths[m - 1], 0.0]));
    let root_pos = pts[0];

    // Fast exact Analytical 2-Bone IK when `m == 2`!
    if m == 2 {
        let a = lengths[0];
        let b = lengths[1];
        let to_t = sub3(target_pos, root_pos);
        let dist = len3(to_t).max(1e-5);
        let dir = scale3(to_t, 1.0 / dist);
        let d_clamped = if allow_stretch { dist } else { dist.clamp((a - b).abs() + 1e-4, a + b - 1e-4) };
        let cos_a = ((a * a + d_clamped * d_clamped - b * b) / (2.0 * a * d_clamped)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

        // Bend plane normal from pole target (or current knee/elbow bend direction)
        let pole_hint = pole_target
            .map(|pt| sub3(pt, root_pos))
            .unwrap_or_else(|| sub3(pts[1], root_pos));
        let proj = sub3(pole_hint, scale3(dir, dot3(pole_hint, dir)));
        let bend_dir = if len3(proj) > 1e-5 {
            norm3(proj)
        } else {
            let ref_v = if dir[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
            norm3(cross3(dir, ref_v))
        };
        let eff_a = if allow_stretch && dist > a + b { a * (dist / (a + b)) } else { a };
        pts[1] = add3(root_pos, add3(scale3(dir, cos_a * eff_a), scale3(bend_dir, sin_a * eff_a)));
        pts[2] = if allow_stretch || dist <= a + b { target_pos } else { add3(root_pos, scale3(dir, a + b)) };
    } else {
        // Multi-Bone FABRIK (Forward And Backward Reaching Inverse Kinematics)!
        let dist_root = len3(sub3(target_pos, root_pos));
        if dist_root >= total_len && !allow_stretch {
            let dir = norm3(sub3(target_pos, root_pos));
            for k in 0..m {
                pts[k + 1] = add3(pts[k], scale3(dir, lengths[k]));
            }
        } else {
            for _ in 0..iterations.clamp(1, 64) {
                // Backward pass (tip -> root)
                pts[m] = target_pos;
                for k in (0..m).rev() {
                    let d = norm3(sub3(pts[k], pts[k + 1]));
                    pts[k] = add3(pts[k + 1], scale3(d, lengths[k]));
                }
                // Forward pass (root -> tip)
                pts[0] = root_pos;
                for k in 0..m {
                    let d = norm3(sub3(pts[k + 1], pts[k]));
                    pts[k + 1] = add3(pts[k], scale3(d, lengths[k]));
                }
                // Optional pole attraction on intermediate joints
                if let Some(pole) = pole_target {
                    let axis = norm3(sub3(pts[m], root_pos));
                    let p_dir = sub3(pole, root_pos);
                    let p_orth = sub3(p_dir, scale3(axis, dot3(p_dir, axis)));
                    if len3(p_orth) > 1e-5 {
                        let pn = norm3(p_orth);
                        for k in 1..m {
                            pts[k] = add3(pts[k], scale3(pn, 0.02 * lengths[k]));
                        }
                    }
                }
                if len3(sub3(pts[m], target_pos)) < 1e-4 {
                    break;
                }
            }
        }
    }

    // Apply solved joint positions back into `world[chain[k]]` rotations & translations!
    for k in 0..m {
        let bi = chain[k];
        let desired_dir = sub3(pts[k + 1], pts[k]);
        let desired_len = len3(desired_dir).max(1e-5);
        let cur_y = quat_rotate(world[bi].rotation, [0.0, 1.0, 0.0]);
        let dq = quat_from_two_vectors(cur_y, desired_dir);
        let solved_rot = quat_norm(quat_mul(dq, world[bi].rotation));
        // Enforce per-bone IK angular limits, axis locks & stiffness!
        let lim = bones[bi].ik_limits;
        let final_rot = if lim.lock.iter().any(|&x| x) || lim.use_limit.iter().any(|&x| x) || lim.stiffness.iter().any(|&s| s > 1e-4) {
            let parent_rot = bones[bi].parent.map(|p| world[p as usize].rotation).unwrap_or(quat_identity());
            let rel_q = quat_norm(quat_mul(quat_conj(parent_rot), solved_rot));
            let base_rel = quat_norm(quat_mul(quat_conj(parent_rot), world[bi].rotation));
            let mut e = quat_to_euler_xyz(rel_q);
            let eb = quat_to_euler_xyz(base_rel);
            for ax in 0..3 {
                if lim.lock[ax] {
                    e[ax] = eb[ax];
                } else {
                    if lim.stiffness[ax] > 1e-4 {
                        e[ax] = eb[ax] + (e[ax] - eb[ax]) * (1.0 - lim.stiffness[ax].clamp(0.0, 0.99));
                    }
                    if lim.use_limit[ax] {
                        e[ax] = e[ax].clamp(lim.min_rad[ax], lim.max_rad[ax]);
                    }
                }
            }
            quat_norm(quat_mul(parent_rot, quat_from_euler_xyz(e)))
        } else {
            solved_rot
        };
        world[bi].translation = add3(world[bi].translation, scale3(sub3(pts[k], world[bi].translation), influence));
        world[bi].rotation = quat_slerp(world[bi].rotation, final_rot, influence);
        if allow_stretch && desired_len > lengths[k] {
            let sy = desired_len / lengths[k];
            world[bi].scale[1] += (sy - world[bi].scale[1]) * influence;
        }
    }
}

/// Spline IK: samples a smooth Catmull-Rom curve and aligns the bone chain cleanly along it!
fn solve_spline_ik(
    bones: &[Bone],
    world: &mut [BoneTransform],
    tip_bone: usize,
    pts: &[[f32; 3]],
    chain_len: u32,
    even_divisions: bool,
    influence: f32,
) {
    if pts.len() < 2 || influence <= 1e-6 {
        return;
    }
    let mut chain = vec![tip_bone];
    let max_c = if chain_len == 0 { bones.len() } else { chain_len as usize };
    let mut cur = tip_bone;
    while chain.len() < max_c {
        let Some(p) = bones[cur].parent else { break; };
        let pu = p as usize;
        if pu >= bones.len() || chain.contains(&pu) { break; }
        chain.push(pu);
        cur = pu;
    }
    chain.reverse();
    let m = chain.len();

    // Sample dense polyline along Catmull-Rom spline & build cumulative arc-length table.
    let samples_per_seg = 16usize;
    let mut poly = Vec::new();
    let n_ctrl = pts.len();
    for s in 0..(n_ctrl - 1) {
        let p0 = pts[s.saturating_sub(1)];
        let p1 = pts[s];
        let p2 = pts[s + 1];
        let p3 = pts[(s + 2).min(n_ctrl - 1)];
        for k in 0..samples_per_seg {
            let t = k as f32 / samples_per_seg as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut p = [0.0f32; 3];
            for ax in 0..3 {
                p[ax] = 0.5
                    * ((2.0 * p1[ax])
                        + (-p0[ax] + p2[ax]) * t
                        + (2.0 * p0[ax] - 5.0 * p1[ax] + 4.0 * p2[ax] - p3[ax]) * t2
                        + (-p0[ax] + 3.0 * p1[ax] - 3.0 * p2[ax] + p3[ax]) * t3);
            }
            poly.push(p);
        }
    }
    poly.push(pts[n_ctrl - 1]);

    let mut cum = vec![0.0f32; poly.len()];
    for i in 1..poly.len() {
        cum[i] = cum[i - 1] + len3(sub3(poly[i], poly[i - 1]));
    }
    let total_arc = cum[poly.len() - 1].max(1e-5);
    let sample_at = |arc: f32| -> [f32; 3] {
        let a = arc.clamp(0.0, total_arc);
        let idx = cum.partition_point(|&v| v < a).saturating_sub(1).min(poly.len() - 2);
        let span = (cum[idx + 1] - cum[idx]).max(1e-6);
        let u = ((a - cum[idx]) / span).clamp(0.0, 1.0);
        add3(poly[idx], scale3(sub3(poly[idx + 1], poly[idx]), u))
    };

    let bone_lens: Vec<f32> = chain.iter().map(|&bi| bones[bi].length()).collect();
    let total_bone_l: f32 = bone_lens.iter().sum::<f32>().max(1e-5);
    let mut s_cur = 0.0f32;
    for (k, &bi) in chain.iter().enumerate() {
        let seg_arc = if even_divisions {
            total_arc / m as f32
        } else {
            total_arc * (bone_lens[k] / total_bone_l)
        };
        let p_head = sample_at(s_cur);
        let p_tail = sample_at(s_cur + seg_arc);
        s_cur += seg_arc;
        let dir = sub3(p_tail, p_head);
        let cur_y = quat_rotate(world[bi].rotation, [0.0, 1.0, 0.0]);
        let q_solved = quat_norm(quat_mul(quat_from_two_vectors(cur_y, dir), world[bi].rotation));
        world[bi].translation = add3(world[bi].translation, scale3(sub3(p_head, world[bi].translation), influence));
        world[bi].rotation = quat_slerp(world[bi].rotation, q_solved, influence);
        let sy = (len3(dir) / bone_lens[k]).max(0.05);
        world[bi].scale[1] += (sy - world[bi].scale[1]) * influence;
    }
}

/// Returns the mirrored counterpart bone name for `.L`/`.R`, `_L`/`_R`, `.l`/`.r`, or `_l`/`_r` suffixes.
pub fn mirror_bone_name(name: &str) -> Option<String> {
    const PAIRS: &[(&str, &str)] = &[
        (".L", ".R"),
        (".R", ".L"),
        ("_L", "_R"),
        ("_R", "_L"),
        (".l", ".r"),
        (".r", ".l"),
        ("_l", "_r"),
        ("_r", "_l"),
    ];
    for &(from, to) in PAIRS {
        if let Some(stem) = name.strip_suffix(from) {
            return Some(format!("{stem}{to}"));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_placed_bone_shows_where_it_was_put_in_any_pose() {
        let mut state = 7u32;
        let mut next = |scale: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 8_388_608.0 - 1.0) * scale
        };
        for case in 0..2000 {
            let posed = case % 4 != 0;
            let mut skel = Skeleton::new("Rig");
            for i in 0..3u16 {
                let head = [next(1.0), next(1.0), next(1.0)];
                let tail = add3(head, [next(1.0), 1.5 + next(1.0), next(1.0)]);
                skel.add_bone("Bone", i.checked_sub(1), head, tail, next(3.0));
                if posed {
                    skel.bones[i as usize].pose_rotation = quat_norm([next(1.0), next(1.0), next(1.0), 1.0]);
                }
            }
            let (head, roll) = ([next(2.0), next(2.0), next(2.0)], next(3.1));
            // Every fifth is almost upright, where a small tilt is easily lost.
            let tail = if case % 5 == 0 { add3(head, [0.001, 1.0, 0.0]) } else { add3(head, [next(1.0), next(1.0), next(1.0) + 0.1]) };
            assert!(skel.place_bone(1, head, tail, roll));
            let pose = skel.evaluate();
            assert!(len3(sub3(pose.world_transforms[1].translation, head)) < 1e-4, "{case}");
            let off = len3(sub3(pose.world_tails[1], tail));
            assert!(off < 2e-4, "{case}: {off}");
            assert_eq!(skel.bones[1].roll, roll);
        }
    }

    #[test]
    fn delete_bone_reparents_children_and_remaps_indices() {
        let mut skel = Skeleton::new("TestRig");
        let root = skel.add_bone("Root", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let mid = skel.add_bone("Spine", Some(root), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        let head = skel.add_bone("Head", Some(mid), [0.0, 2.0, 0.0], [0.0, 2.8, 0.0], 0.0);
        let ear = skel.add_bone("Ear.L", Some(head), [0.2, 2.5, 0.0], [0.4, 2.6, 0.0], 0.0);
        skel.bones[ear as usize].constraints.push(BoneConstraint::CopyRotation {
            target_bone: head,
            axes: [true; 3],
            invert: [false; 3],
            influence: 0.5,
        });
        assert!(skel.delete_bone(mid));
        assert_eq!(skel.bones.len(), 3);
        assert_eq!(skel.bones[1].name, "Head");
        assert_eq!(skel.bones[1].parent, Some(0));
        assert_eq!(skel.bones[2].name, "Ear.L");
        assert_eq!(skel.bones[2].parent, Some(1));
        match &skel.bones[2].constraints[0] {
            BoneConstraint::CopyRotation { target_bone, .. } => assert_eq!(*target_bone, 1),
            other => panic!("unexpected constraint: {other:?}"),
        }
        assert!(skel.delete_bone(0));
        assert_eq!(skel.bones.len(), 2);
        assert_eq!(skel.bones[0].name, "Head");
        assert_eq!(skel.bones[0].parent, None);
        assert!(!skel.bones[0].connected);
    }

    #[test]
    fn symmetrize_x_mirrors_both_sides_and_find_mirror_bone() {
        let mut skel = Skeleton::new("SymRig");
        let spine = skel.add_bone("Spine", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let arm_l = skel.add_bone("Arm.L", Some(spine), [0.3, 1.0, 0.0], [0.9, 1.0, 0.0], 0.25);
        let leg_r = skel.add_bone("Leg_R", Some(spine), [-0.2, 0.0, 0.0], [-0.2, -1.0, 0.0], -0.1);
        assert_eq!(skel.symmetrize_x(), 2);
        let arm_r = skel.find_mirror_bone(arm_l).expect("Arm.R must exist");
        let leg_l = skel.find_mirror_bone(leg_r).expect("Leg_L must exist");
        assert_eq!(skel.bones[arm_r as usize].name, "Arm.R");
        assert!((skel.bones[arm_r as usize].head[0] + 0.3).abs() < 1e-5);
        assert!((skel.bones[arm_r as usize].roll + 0.25).abs() < 1e-5);
        assert_eq!(skel.bones[leg_l as usize].name, "Leg_L");
        assert!((skel.bones[leg_l as usize].head[0] - 0.2).abs() < 1e-5);
        assert_eq!(skel.find_mirror_bone(spine), None);
        // Second call is idempotent.
        assert_eq!(skel.symmetrize_x(), 0);
    }

    #[test]
    fn rename_set_rest_and_apply_pose_as_rest() {
        let mut skel = Skeleton::new("PoseRig");
        let b0 = skel.add_bone("Bone.0", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        assert!(skel.rename_bone(b0, "UpperArm.L"));
        assert!(!skel.rename_bone(b0, "   "));
        assert_eq!(skel.bones[0].name, "UpperArm.L");
        assert!(skel.set_bone_rest(b0, [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], 0.0));
        assert!(!skel.set_bone_rest(b0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0));

        skel.bones[0].pose_rotation = quat_from_axis_angle([0.0, 0.0, 1.0], -std::f32::consts::FRAC_PI_2);
        assert!(skel.apply_pose_as_rest());
        assert!((skel.bones[0].tail[0] - 2.0).abs() < 1e-4, "tail should rotate to +X (got {:?})", skel.bones[0].tail);
        assert!(skel.bones[0].tail[1].abs() < 1e-4);
        assert!((skel.bones[0].pose_rotation[3] - 1.0).abs() < 1e-5, "pose must reset to identity");
    }

    #[test]
    fn envelope_and_heat_weights_normalized_without_nan_or_holes() {
        let mut mesh = crate::primitives::make_cylinder(0.4, 2.0, 16, true);
        let mut skel = Skeleton::new("CylRig");
        let b0 = skel.add_bone("Lower", None, [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        let _b1 = skel.add_bone("Upper", Some(b0), [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);

        assert!(skel.compute_envelope_weights(&mesh.geom, &mut mesh.attrs));
        let Some(AttrColumn::Vec4(env_w)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            panic!("missing envelope SKIN_WEIGHTS4");
        };
        for (v, row) in env_w.iter().enumerate() {
            assert!(row.iter().all(|w| w.is_finite() && *w >= 0.0), "non-finite envelope weight at {v}: {row:?}");
            let s: f32 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "envelope weight sum at {v} != 1.0 (got {s})");
        }

        assert!(skel.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, 6));
        let Some(AttrColumn::Vec4(heat_w)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            panic!("missing heat SKIN_WEIGHTS4");
        };
        for (v, row) in heat_w.iter().enumerate() {
            assert!(row.iter().all(|w| w.is_finite() && *w >= 0.0), "non-finite heat weight at {v}: {row:?}");
            let s: f32 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "heat weight sum at {v} != 1.0 (got {s})");
        }
    }
}
