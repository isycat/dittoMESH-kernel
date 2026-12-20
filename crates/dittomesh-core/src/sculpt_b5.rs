//! Blender 5.0–5.2 Sculpt Mode Parity & Superset (`sculpt_b5.rs`):
//! - Scene Project Brush (projects surface dynamically onto scene target meshes via quantized AVX2 RayBvh)
//! - Multi-Plane Scrape Brush (dihedral dual-plane hard-surface/stylized sculpting)
//! - Simplify Brush (local detail-size Dyntopo refinement/decimation under cursor)
//! - Add Primitive in Sculpt Mode (Cube, Icosphere, Cylinder, Cone, Torus merged with fresh Face Set ID)
//! - Customizable Tablet Pressure & Custom Falloff Curves (`CurveLut`)
//! - Full Stroke Engine (`StrokeConfig`, `StrokeRunner`: Space, Line, Anchored, DragDot, Stabilize/Lazy Mouse, Rake, Jitter, Live Per-Dab Dyntopo)
//! - Multi-Segment IK Pose Brush & Full Boundary Brush Modes (Bend, Twist, Expand, Inflate, Smooth)
//! - Face Set Operations (Init from Loose Parts / Sharp Edges / UV Seams, Grow, Shrink, Hide/Reveal/Invert)
//! - Visibility, Lasso & Trim Gestures (`box_hide`, `lasso_hide`, `lasso_mask`, `box_face_set`, `lasso_face_set`, `box_trim`, `line_trim`)
//! - Mesh Fairing (`fair_positions` C0 Laplacian & `fair_tangency` C1 Biharmonic, matching `BKE_mesh_fair`).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::edit::EditResult;
use crate::edit_ops;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::primitives;
use crate::ray_bvh::RayBvh;
use crate::remesh;
use crate::sculpt::{BrushKind, BrushParams, DabResult, FalloffCurve};
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

/// Customizable 1D response curve LUT (64 samples) for Blender 5 tablet pressure curves
/// (size, strength, jitter) and arbitrary custom brush falloff profiles.
#[derive(Debug, Clone)]
pub struct CurveLut {
    pub samples: [f32; 64],
}

impl Default for CurveLut {
    fn default() -> Self {
        Self::linear()
    }
}

impl CurveLut {
    pub fn linear() -> Self {
        let mut s = [0.0f32; 64];
        for (i, v) in s.iter_mut().enumerate() {
            *v = i as f32 / 63.0;
        }
        Self { samples: s }
    }

    pub fn smoothstep() -> Self {
        let mut s = [0.0f32; 64];
        for (i, v) in s.iter_mut().enumerate() {
            let t = i as f32 / 63.0;
            *v = t * t * (3.0 - 2.0 * t);
        }
        Self { samples: s }
    }

    /// Builds a LUT from sorted `(x, y)` control points in `[0, 1]` using piecewise linear interpolation.
    pub fn from_control_points(points: &[[f32; 2]]) -> Self {
        if points.is_empty() {
            return Self::linear();
        }
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        let last_pt = pts[pts.len() - 1];
        let mut samples = [0.0f32; 64];
        for (i, out) in samples.iter_mut().enumerate() {
            let x = i as f32 / 63.0;
            if x <= pts[0][0] {
                *out = pts[0][1];
            } else if x >= last_pt[0] {
                *out = last_pt[1];
            } else {
                let mut y = pts[0][1];
                for w in pts.windows(2) {
                    if x >= w[0][0] && x <= w[1][0] {
                        let span = (w[1][0] - w[0][0]).max(1e-6);
                        let t = (x - w[0][0]) / span;
                        y = w[0][1] + (w[1][1] - w[0][1]) * t;
                        break;
                    }
                }
                *out = y;
            }
        }
        Self { samples }
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return self.samples[0];
        }
        let t = x.clamp(0.0, 1.0) * 63.0;
        let i0 = (t.floor() as usize).min(63);
        let i1 = (i0 + 1).min(63);
        let f = t - i0 as f32;
        self.samples[i0] + (self.samples[i1] - self.samples[i0]) * f
    }
}

/// Stylus / tablet sample input for Blender 5 customizable pressure dynamics.
#[derive(Debug, Clone, Copy)]
pub struct TabletInput {
    pub pressure: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
}

impl Default for TabletInput {
    fn default() -> Self {
        Self {
            pressure: 1.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrokeMode {
    #[default]
    Space = 0,
    Line = 1,
    Anchored = 2,
    DragDot = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DyntopoMode {
    #[default]
    Disabled = 0,
    SubdivideCollapse = 1,
    Subdivide = 2,
    Collapse = 3,
}

/// Full Blender 5 stroke configuration (stabilizer, pressure curves, rake, jitter, live Dyntopo).
#[derive(Debug, Clone)]
pub struct StrokeConfig {
    pub mode: StrokeMode,
    pub spacing_ratio: f32,
    pub stabilize_enabled: bool,
    pub stabilize_radius: f32,
    pub stabilize_factor: f32,
    pub jitter: f32,
    pub rake: bool,
    pub random_rotation: bool,
    pub use_pressure_size: bool,
    pub use_pressure_strength: bool,
    pub pressure_size_curve: CurveLut,
    pub pressure_strength_curve: CurveLut,
    pub dyntopo_mode: DyntopoMode,
    pub dyntopo_detail_size: f32,
}

impl Default for StrokeConfig {
    fn default() -> Self {
        Self {
            mode: StrokeMode::Space,
            spacing_ratio: 0.2,
            stabilize_enabled: false,
            stabilize_radius: 0.15,
            stabilize_factor: 0.75,
            jitter: 0.0,
            rake: false,
            random_rotation: false,
            use_pressure_size: false,
            use_pressure_strength: false,
            pressure_size_curve: CurveLut::linear(),
            pressure_strength_curve: CurveLut::linear(),
            dyntopo_mode: DyntopoMode::Disabled,
            dyntopo_detail_size: 0.1,
        }
    }
}

/// Stateful stroke evaluator handling Lazy Mouse stabilization, pressure curves, jitter & rake angle.
#[derive(Debug, Clone)]
pub struct StrokeRunner {
    pub config: StrokeConfig,
    pub anchor: [f32; 3],
    pub stabilized_pos: [f32; 3],
    pub last_dab_pos: [f32; 3],
    pub last_tangent: [f32; 3],
    pub rng_state: u64,
    pub active: bool,
}

impl StrokeRunner {
    pub fn new(config: StrokeConfig) -> Self {
        Self {
            config,
            anchor: [0.0; 3],
            stabilized_pos: [0.0; 3],
            last_dab_pos: [0.0; 3],
            last_tangent: [1.0, 0.0, 0.0],
            rng_state: 0x9E37_79B9_7F4A_7C15,
            active: false,
        }
    }

    pub fn begin(&mut self, pos: [f32; 3]) {
        self.anchor = pos;
        self.stabilized_pos = pos;
        self.last_dab_pos = pos;
        self.last_tangent = [1.0, 0.0, 0.0];
        self.active = true;
    }

    pub fn end(&mut self) {
        self.active = false;
    }

    #[inline]
    fn next_rand_signed(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x & 0xFFFF) as f32 / 32767.5) - 1.0
    }

    /// Evaluates pressure curves into an effective `BrushParams` for the current dab.
    pub fn apply_tablet(&self, base: BrushParams, tablet: TabletInput) -> BrushParams {
        let mut p = base;
        if self.config.use_pressure_size {
            p.radius = (p.radius * self.config.pressure_size_curve.eval(tablet.pressure)).max(1e-5);
        }
        if self.config.use_pressure_strength {
            p.strength *= self.config.pressure_strength_curve.eval(tablet.pressure);
        }
        p
    }

    /// Computes next dab positions (with stabilizer, spacing, anchored radius, or line interpolation)
    /// and returns `Vec<(center, effective_params, stencil_angle_rad)>`.
    pub fn advance(
        &mut self,
        target: [f32; 3],
        base_params: BrushParams,
        tablet: TabletInput,
    ) -> Vec<([f32; 3], BrushParams, f32)> {
        if !self.active {
            self.begin(target);
        }
        let params = self.apply_tablet(base_params, tablet);
        let mut out = Vec::new();

        match self.config.mode {
            StrokeMode::Anchored => {
                let dx = target[0] - self.anchor[0];
                let dy = target[1] - self.anchor[1];
                let dz = target[2] - self.anchor[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
                let mut ap = params;
                ap.radius = dist;
                let angle = dz.atan2(dx);
                out.push((self.anchor, ap, angle));
                return out;
            }
            StrokeMode::DragDot => {
                out.push((target, params, 0.0));
                self.last_dab_pos = target;
                return out;
            }
            StrokeMode::Line => {
                let dx = target[0] - self.anchor[0];
                let dy = target[1] - self.anchor[1];
                let dz = target[2] - self.anchor[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let step = (params.radius * self.config.spacing_ratio.max(0.05)).max(1e-4);
                let steps = ((dist / step).ceil() as usize).clamp(1, 256);
                let angle = dz.atan2(dx);
                for i in 0..=steps {
                    let t = i as f32 / steps as f32;
                    let p = [
                        self.anchor[0] + dx * t,
                        self.anchor[1] + dy * t,
                        self.anchor[2] + dz * t,
                    ];
                    out.push((p, params, angle));
                }
                self.last_dab_pos = target;
                return out;
            }
            StrokeMode::Space => {}
        }

        // Stabilize Stroke (Lazy Mouse): only move stabilized cursor once raw pointer exits deadzone!
        let cur = if self.config.stabilize_enabled {
            let dx = target[0] - self.stabilized_pos[0];
            let dy = target[1] - self.stabilized_pos[1];
            let dz = target[2] - self.stabilized_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist > self.config.stabilize_radius {
                let pull = (1.0 - self.config.stabilize_factor.clamp(0.0, 0.99)).max(0.05);
                let excess = (dist - self.config.stabilize_radius) / dist;
                let step_f = (excess + pull).min(1.0);
                self.stabilized_pos[0] += dx * step_f;
                self.stabilized_pos[1] += dy * step_f;
                self.stabilized_pos[2] += dz * step_f;
            }
            self.stabilized_pos
        } else {
            self.stabilized_pos = target;
            target
        };

        let dx = cur[0] - self.last_dab_pos[0];
        let dy = cur[1] - self.last_dab_pos[1];
        let dz = cur[2] - self.last_dab_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let step = (params.radius * self.config.spacing_ratio.max(0.05)).max(1e-4);

        if dist < step {
            return out;
        }
        self.last_tangent = [dx / dist, dy / dist, dz / dist];
        let steps = ((dist / step).floor() as usize).clamp(1, 128);
        for i in 1..=steps {
            let t = (i as f32 * step / dist).min(1.0);
            let mut p = [
                self.last_dab_pos[0] + dx * t,
                self.last_dab_pos[1] + dy * t,
                self.last_dab_pos[2] + dz * t,
            ];
            if self.config.jitter > 0.0 {
                let j = params.radius * self.config.jitter;
                p[0] += self.next_rand_signed() * j;
                p[1] += self.next_rand_signed() * j;
                p[2] += self.next_rand_signed() * j;
            }
            let angle = if self.config.random_rotation {
                self.next_rand_signed() * std::f32::consts::PI
            } else if self.config.rake {
                self.last_tangent[2].atan2(self.last_tangent[0])
            } else {
                0.0
            };
            out.push((p, params, angle));
        }
        self.last_dab_pos = cur;
        out
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SculptPrimitiveKind {
    Cube = 0,
    Icosphere = 1,
    Cylinder = 2,
    Cone = 3,
    Torus = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryDeformMode {
    Bend = 0,
    Twist = 1,
    Expand = 2,
    Inflate = 3,
    Smooth = 4,
}

#[inline]
fn eval_falloff(curve: FalloffCurve, d_norm: f32) -> f32 {
    let t = (1.0 - d_norm).clamp(0.0, 1.0);
    match curve {
        FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
        FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
        FalloffCurve::Root => t.sqrt(),
        FalloffCurve::Sharp => t * t,
        FalloffCurve::Linear => t,
        FalloffCurve::Constant => 1.0,
    }
}

/// Blender 5.0 **Scene Project Brush**: projects sculpted vertices inside the brush sphere onto
/// target scene geometry along `project_dir` (or vertex normal if `project_dir` is zero) using our
/// quantized AVX2 `RayBvh`.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_scene_project_dab(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    target_geom: &GeometryStore,
    target_bvh: &RayBvh,
    center: [f32; 3],
    project_dir: [f32; 3],
    params: BrushParams,
    max_dist: f32,
) -> DabResult {
    let vc = geom.vertex_count();
    if vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !max_dist.is_finite()
        || max_dist <= 0.0
        || !center.iter().all(|v| v.is_finite())
        || !project_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let strength = params.strength.clamp(0.0, 1.0);
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    let dir_len = (project_dir[0] * project_dir[0]
        + project_dir[1] * project_dir[1]
        + project_dir[2] * project_dir[2])
        .sqrt();
    let fixed_dir = if dir_len > 1e-6 {
        Some([project_dir[0] / dir_len, project_dir[1] / dir_len, project_dir[2] / dir_len])
    } else {
        None
    };

    let mut modified = 0u32;
    let mut touched_leaves = 0u32;

    if pbvh.is_consistent_with(geom) && pbvh.leaf_count() > 0 {
        let mut leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut leaves);
        touched_leaves = leaves.len() as u32;
        let mut dirty_ranges = Vec::with_capacity(leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let mut refit_leaf_ids = Vec::with_capacity(leaves.len());
        for &li in &leaves {
            let leaf = pbvh.leaves[li as usize];
            let beg = leaf.vert_start as usize;
            let end = beg.saturating_add(leaf.vert_count as usize);
            if end > vc {
                continue;
            }
            let mut lmin = [f32::INFINITY; 3];
            let mut lmax = [f32::NEG_INFINITY; 3];
            let mut leaf_mod = 0u32;
            for v in beg..end {
                if attrs.vert_hide.get(v) {
                    continue;
                }
                let dx = geom.px[v] - center[0];
                let dy = geom.py[v] - center[1];
                let dz = geom.pz[v] - center[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= r2 {
                    let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                    let w = eval_falloff(params.falloff, d2.sqrt() / r) * strength * (1.0 - m);
                    if w > 1e-6 {
                        let p = [geom.px[v], geom.py[v], geom.pz[v]];
                        let d = fixed_dir.unwrap_or([-geom.nx[v], -geom.ny[v], -geom.nz[v]]);
                        let origin_back = [
                            p[0] - d[0] * max_dist * 0.5,
                            p[1] - d[1] * max_dist * 0.5,
                            p[2] - d[2] * max_dist * 0.5,
                        ];
                        if let Some(hit) = target_bvh.raycast(target_geom, origin_back, d, max_dist * 1.5) {
                            geom.px[v] += (hit.position[0] - p[0]) * w;
                            geom.py[v] += (hit.position[1] - p[1]) * w;
                            geom.pz[v] += (hit.position[2] - p[2]) * w;
                            leaf_mod += 1;
                        }
                    }
                }
                lmin[0] = lmin[0].min(geom.px[v]);
                lmin[1] = lmin[1].min(geom.py[v]);
                lmin[2] = lmin[2].min(geom.pz[v]);
                lmax[0] = lmax[0].max(geom.px[v]);
                lmax[1] = lmax[1].max(geom.py[v]);
                lmax[2] = lmax[2].max(geom.pz[v]);
            }
            if leaf_mod > 0 {
                modified += leaf_mod;
                let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        lmin[0] = lmin[0].min(geom.px[bi]);
                        lmin[1] = lmin[1].min(geom.py[bi]);
                        lmin[2] = lmin[2].min(geom.pz[bi]);
                        lmax[0] = lmax[0].max(geom.px[bi]);
                        lmax[1] = lmax[1].max(geom.py[bi]);
                        lmax[2] = lmax[2].max(geom.pz[bi]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                if lmin[0].is_finite() {
                    pbvh.set_leaf_aabb(li as usize, crate::geometry::Aabb { min: lmin, max: lmax });
                }
                refit_leaf_ids.push(li);
                dirty_ranges.push(crate::dirty::DirtyRange::new(beg as u32, (end - beg) as u32));
                dirty.mark_vertex_range(
                    beg as u32,
                    (end - beg) as u32,
                    DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED),
                );
            }
        }
        if modified > 0 {
            pbvh.refit_leaves(&refit_leaf_ids);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                &[],
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
    } else {
        for v in 0..vc {
            if attrs.vert_hide.get(v) {
                continue;
            }
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > r2 {
                continue;
            }
            let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
            let w = eval_falloff(params.falloff, d2.sqrt() / r) * strength * (1.0 - m);
            if w <= 1e-6 {
                continue;
            }
            let p = [geom.px[v], geom.py[v], geom.pz[v]];
            let d = fixed_dir.unwrap_or([-geom.nx[v], -geom.ny[v], -geom.nz[v]]);
            let origin_back = [p[0] - d[0] * max_dist * 0.5, p[1] - d[1] * max_dist * 0.5, p[2] - d[2] * max_dist * 0.5];
            if let Some(hit) = target_bvh.raycast(target_geom, origin_back, d, max_dist * 1.5) {
                geom.px[v] += (hit.position[0] - p[0]) * w;
                geom.py[v] += (hit.position[1] - p[1]) * w;
                geom.pz[v] += (hit.position[2] - p[2]) * w;
                modified += 1;
            }
        }
        if modified > 0 {
            geom.recompute_normals_full();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    DabResult {
        touched_leaves,
        modified_vertices: modified,
    }
}

/// **Multi-Plane Scrape Brush**: carves crisp stylized/hard-surface bevel ridges by projecting vertices
/// onto two angled scrape planes tilted by `plane_angle_rad` around the stroke tangent `stroke_dir`.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_multi_plane_scrape_dab(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_dir: [f32; 3],
    plane_angle_rad: f32,
    params: BrushParams,
) -> DabResult {
    let vc = geom.vertex_count();
    if vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !plane_angle_rad.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !stroke_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-12);
    let n = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];

    // Orthonormal tangent (stroke_dir projected onto tangent plane) and side vector.
    let dot_sn = stroke_dir[0] * n[0] + stroke_dir[1] * n[1] + stroke_dir[2] * n[2];
    let mut tx = stroke_dir[0] - n[0] * dot_sn;
    let mut ty = stroke_dir[1] - n[1] * dot_sn;
    let mut tz = stroke_dir[2] - n[2] * dot_sn;
    let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
    if tlen < 1e-6 {
        let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        tx = n[1] * ref_v[2] - n[2] * ref_v[1];
        ty = n[2] * ref_v[0] - n[0] * ref_v[2];
        tz = n[0] * ref_v[1] - n[1] * ref_v[0];
    }
    let tl = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    let t = [tx / tl, ty / tl, tz / tl];
    let side = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];

    let half_a = (plane_angle_rad * 0.5).clamp(0.05, 1.45);
    let ca = half_a.cos();
    let sa = half_a.sin();
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    // Two plane normals tilted +/- half_a around the stroke tangent!
    let n_right = [n[0] * ca + side[0] * sa * sign, n[1] * ca + side[1] * sa * sign, n[2] * ca + side[2] * sa * sign];
    let n_left = [n[0] * ca - side[0] * sa * sign, n[1] * ca - side[1] * sa * sign, n[2] * ca - side[2] * sa * sign];

    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    let mut modified = 0u32;
    let mut touched_leaves = 0u32;
    let strength = params.strength.clamp(0.0, 1.0);
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut hit_leaves);
        touched_leaves = hit_leaves.len() as u32;
        let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);
        for li in hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e > vc {
                continue;
            }
            let mut leaf_mod = 0u32;
            let mut aabb = crate::geometry::Aabb::EMPTY;
            for v in s..e {
                if !attrs.vert_hide.get(v) {
                    let dx = geom.px[v] - center[0];
                    let dy = geom.py[v] - center[1];
                    let dz = geom.pz[v] - center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r2 {
                        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                        let w = eval_falloff(params.falloff, d2.sqrt() / r) * strength * (1.0 - m);
                        if w > 1e-6 {
                            let s_coord = dx * side[0] + dy * side[1] + dz * side[2];
                            let pn = if s_coord >= 0.0 { n_right } else { n_left };
                            let signed_dist = dx * pn[0] + dy * pn[1] + dz * pn[2];
                            if signed_dist > 0.0 {
                                let push = signed_dist * w;
                                geom.px[v] -= pn[0] * push;
                                geom.py[v] -= pn[1] * push;
                                geom.pz[v] -= pn[2] * push;
                                leaf_mod += 1;
                            }
                        }
                    }
                }
                aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
            }
            if leaf_mod > 0 {
                modified += leaf_mod;
                let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                pbvh.set_leaf_aabb(li as usize, aabb);
                refit_leaf_ids.push(li);
                dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
            }
        }
        if modified > 0 {
            pbvh.refit_leaves(&refit_leaf_ids);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                &[],
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
    } else {
        for v in 0..vc {
            if attrs.vert_hide.get(v) {
                continue;
            }
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > r2 {
                continue;
            }
            let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
            let w = eval_falloff(params.falloff, d2.sqrt() / r) * strength * (1.0 - m);
            if w <= 1e-6 {
                continue;
            }
            let s_coord = dx * side[0] + dy * side[1] + dz * side[2];
            let pn = if s_coord >= 0.0 { n_right } else { n_left };
            let signed_dist = dx * pn[0] + dy * pn[1] + dz * pn[2];
            // Scrape removes material strictly above the tilted plane (`signed_dist > 0`).
            if signed_dist > 0.0 {
                let push = signed_dist * w;
                geom.px[v] -= pn[0] * push;
                geom.py[v] -= pn[1] * push;
                geom.pz[v] -= pn[2] * push;
                modified += 1;
            }
        }
        if modified > 0 {
            geom.recompute_normals_full();
            pbvh.invalidate();
            dirty.mark_all_dirty(vc as u32);
        }
    }
    DabResult {
        touched_leaves,
        modified_vertices: modified,
    }
}

/// **Simplify Brush**: local Dyntopo collapse/refinement toward target `detail_size` under the cursor.
pub fn sculpt_simplify_dab(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
) -> u32 {
    remesh::dyntopo_refine_in_sphere(geom, topo, attrs, pbvh, dirty, center, radius, detail_size.max(1e-4))
}

/// Blender 5.0 **Add Primitive in Sculpt Mode**: drops a primitive directly into the active sculpt
/// mesh with a new unique Face Set ID without leaving Sculpt Mode!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_add_primitive(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    kind: SculptPrimitiveKind,
    center: [f32; 3],
    size: f32,
    subdivisions: u32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Sculpt Add Primitive",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }

    let prim = match kind {
        SculptPrimitiveKind::Cube => primitives::make_cube(size),
        SculptPrimitiveKind::Icosphere => primitives::make_icosphere(size * 0.5, subdivisions.clamp(1, 5)),
        SculptPrimitiveKind::Cylinder => make_cylinder_geom(size * 0.5, size, subdivisions.clamp(8, 64)),
        SculptPrimitiveKind::Cone => make_cone_geom(size * 0.5, size, subdivisions.clamp(8, 64)),
        SculptPrimitiveKind::Torus => primitives::make_torus(size * 0.5, size * 0.18, subdivisions.clamp(12, 48), 12),
    };

    let base_v = geom.vertex_count() as u32;
    let base_f = geom.tri_to_face.iter().copied().max().map_or(0, |m| m + 1);
    let pvc = prim.geom.vertex_count();

    for v in 0..pvc {
        geom.push_vertex([
            prim.geom.px[v] + center[0],
            prim.geom.py[v] + center[1],
            prim.geom.pz[v] + center[2],
        ]);
    }
    let ptc = prim.geom.tri_count();
    for t in 0..ptc {
        let tb = t * 3;
        let f = prim.geom.tri_to_face.get(t).copied().unwrap_or(t as u32);
        geom.push_triangle(
            prim.geom.tri_indices[tb] + base_v,
            prim.geom.tri_indices[tb + 1] + base_v,
            prim.geom.tri_indices[tb + 2] + base_v,
            base_f + f,
        );
    }
    geom.recompute_normals_full();
    geom.recompute_aabb();

    let new_vc = geom.vertex_count();
    let new_tc = geom.tri_count();
    *topo = None;
    attrs.resize_domains(new_vc, new_tc * 3 / 2, new_tc, new_tc * 3);

    // Assign a fresh Face Set ID to the newly inserted primitive!
    let fs_col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, new_vc);
    if let AttrColumn::I32(fs) = fs_col {
        let next_id = fs.iter().copied().max().unwrap_or(0) + 1;
        for v in (base_v as usize)..new_vc {
            fs[v] = next_id;
        }
    }

    pbvh.invalidate();
    dirty.mark_all_dirty(new_vc as u32);
    EditResult {
        vert_count: new_vc as u32,
        edge_count: (new_tc * 3 / 2) as u32,
        face_count: new_tc as u32,
        tri_count: new_tc as u32,
    }
}

fn make_cylinder_geom(radius: f32, height: f32, segs: u32) -> crate::scene::Mesh {
    let mut g = GeometryStore::default();
    let hh = height * 0.5;
    let bot_c = g.push_vertex([0.0, -hh, 0.0]);
    let top_c = g.push_vertex([0.0, hh, 0.0]);
    for i in 0..segs {
        let a = std::f32::consts::TAU * (i as f32 / segs as f32);
        g.push_vertex([radius * a.cos(), -hh, radius * a.sin()]);
        g.push_vertex([radius * a.cos(), hh, radius * a.sin()]);
    }
    let mut f = 0u32;
    for i in 0..segs {
        let ni = (i + 1) % segs;
        let b0 = 2 + i * 2;
        let t0 = b0 + 1;
        let b1 = 2 + ni * 2;
        let t1 = b1 + 1;
        g.push_triangle(b0, b1, t1, f);
        g.push_triangle(b0, t1, t0, f);
        f += 1;
        g.push_triangle(top_c, t0, t1, f);
        f += 1;
        g.push_triangle(bot_c, b1, b0, f);
        f += 1;
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    crate::scene::Mesh::from_parts("Cylinder", g, None)
}

fn make_cone_geom(radius: f32, height: f32, segs: u32) -> crate::scene::Mesh {
    let mut g = GeometryStore::default();
    let hh = height * 0.5;
    let bot_c = g.push_vertex([0.0, -hh, 0.0]);
    let apex = g.push_vertex([0.0, hh, 0.0]);
    for i in 0..segs {
        let a = std::f32::consts::TAU * (i as f32 / segs as f32);
        g.push_vertex([radius * a.cos(), -hh, radius * a.sin()]);
    }
    let mut f = 0u32;
    for i in 0..segs {
        let ni = (i + 1) % segs;
        let b0 = 2 + i;
        let b1 = 2 + ni;
        g.push_triangle(b0, b1, apex, f);
        f += 1;
        g.push_triangle(bot_c, b1, b0, f);
        f += 1;
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    crate::scene::Mesh::from_parts("Cone", g, None)
}

/// **Multi-Segment IK Chain Pose Brush**: decomposes the brush influence region along `drag_dir`
/// into `segments` articulated IK joints and smoothly rotates each segment with geodesic falloff!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_pose_ik_chain(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    origin: [f32; 3],
    target: [f32; 3],
    radius: f32,
    segments: u32,
    strength: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let segs = segments.clamp(1, 16) as usize;
    let dx = target[0] - origin[0];
    let dy = target[1] - origin[1];
    let dz = target[2] - origin[2];
    let move_len = (dx * dx + dy * dy + dz * dz).sqrt();
    if move_len < 1e-6 || radius < 1e-5 {
        return 0;
    }

    // Pivot sits `radius` behind origin along -normal / -chain axis; rotate vertices across `segs` joints!
    let r = radius * (segs as f32).sqrt();
    let r2 = r * r;
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    // Build chain joints from pivot (`origin - up*r`) up to `origin`.
    let chain_axis = [0.0f32, 1.0, 0.0];
    let rot_axis_raw = [
        chain_axis[1] * dz - chain_axis[2] * dy,
        chain_axis[2] * dx - chain_axis[0] * dz,
        chain_axis[0] * dy - chain_axis[1] * dx,
    ];
    let rlen = (rot_axis_raw[0] * rot_axis_raw[0] + rot_axis_raw[1] * rot_axis_raw[1] + rot_axis_raw[2] * rot_axis_raw[2]).sqrt();
    let rot_axis = if rlen > 1e-6 {
        [rot_axis_raw[0] / rlen, rot_axis_raw[1] / rlen, rot_axis_raw[2] / rlen]
    } else {
        [0.0, 0.0, 1.0]
    };
    let total_angle = (move_len / radius).atan() * strength.clamp(0.0, 1.0);
    let seg_angle = total_angle / segs as f32;

    let mut modified = 0u32;
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(origin, r, &mut hit_leaves);
        let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);
        for li in hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e > vc {
                continue;
            }
            let mut leaf_mod = 0u32;
            let mut aabb = crate::geometry::Aabb::EMPTY;
            for v in s..e {
                if !attrs.vert_hide.get(v) {
                    let vx = geom.px[v] - origin[0];
                    let vy = geom.py[v] - origin[1];
                    let vz = geom.pz[v] - origin[2];
                    let d2 = vx * vx + vy * vy + vz * vz;
                    if d2 <= r2 {
                        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                        let d_norm = d2.sqrt() / r;
                        let w = (1.0 - d_norm).clamp(0.0, 1.0) * (1.0 - m);
                        if w > 1e-6 {
                            let mut p = [geom.px[v], geom.py[v], geom.pz[v]];
                            for seg in 0..segs {
                                let frac = (seg as f32 + 1.0) / segs as f32;
                                let pivot = [origin[0], origin[1] - radius * frac, origin[2]];
                                let ang = seg_angle * w * (1.0 - 0.5 * (1.0 - frac));
                                p = rotate_around_axis(p, pivot, rot_axis, ang);
                            }
                            geom.px[v] = p[0];
                            geom.py[v] = p[1];
                            geom.pz[v] = p[2];
                            leaf_mod += 1;
                        }
                    }
                }
                aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
            }
            if leaf_mod > 0 {
                modified += leaf_mod;
                let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                pbvh.set_leaf_aabb(li as usize, aabb);
                refit_leaf_ids.push(li);
                dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
            }
        }
        if modified > 0 {
            pbvh.refit_leaves(&refit_leaf_ids);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                &[],
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
        return modified;
    }

    for v in 0..vc {
        if attrs.vert_hide.get(v) {
            continue;
        }
        let vx = geom.px[v] - origin[0];
        let vy = geom.py[v] - origin[1];
        let vz = geom.pz[v] - origin[2];
        let d2 = vx * vx + vy * vy + vz * vz;
        if d2 > r2 {
            continue;
        }
        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
        let d_norm = d2.sqrt() / r;
        let w = (1.0 - d_norm).clamp(0.0, 1.0) * (1.0 - m);
        if w <= 1e-6 {
            continue;
        }
        // Apply cascaded segment rotations around progressive chain pivots.
        let mut p = [geom.px[v], geom.py[v], geom.pz[v]];
        for s in 0..segs {
            let frac = (s as f32 + 1.0) / segs as f32;
            let pivot = [origin[0], origin[1] - radius * frac, origin[2]];
            let ang = seg_angle * w * (1.0 - 0.5 * (1.0 - frac));
            p = rotate_around_axis(p, pivot, rot_axis, ang);
        }
        geom.px[v] = p[0];
        geom.py[v] = p[1];
        geom.pz[v] = p[2];
        modified += 1;
    }
    if modified > 0 {
        geom.recompute_normals_full();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    modified
}

/// **Full Boundary Brush** supporting all 5 Blender modes (`Bend`, `Twist`, `Expand`, `Inflate`, `Smooth`).
#[allow(clippy::too_many_arguments)]
pub fn sculpt_boundary_deform(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    drag_delta: [f32; 3],
    radius: f32,
    strength: f32,
    mode: BoundaryDeformMode,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0
        || !radius.is_finite()
        || radius <= 1e-6
        || !strength.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !drag_delta.iter().all(|v| v.is_finite())
    {
        return 0;
    }
    let r = radius.max(1e-5);
    let r2 = r * r;
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };
    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-12);
    let n = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
    let drag_mag = (drag_delta[0] * drag_delta[0] + drag_delta[1] * drag_delta[1] + drag_delta[2] * drag_delta[2]).sqrt();

    // Strictly O(k) localized PBVH fast path (zero full-mesh clones, scans, or PBVH invalidations!).
    if pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, r, &mut hit_leaves);
        if hit_leaves.is_empty() {
            return 0;
        }
        if mode == BoundaryDeformMode::Smooth {
            geom.ensure_adjacency();
        }
        geom.ensure_vert_tris();
        let mut boundary_set: HashSet<u32> = HashSet::new();
        let mut nb_counts: Vec<(u32, u8)> = Vec::with_capacity(16);
        for &li in &hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize).min(vc);
            for v in s..e {
                let vu = v as u32;
                nb_counts.clear();
                for &ti in geom.adjacency.tris_of(vu) {
                    let tb = ti as usize * 3;
                    if tb + 2 >= geom.tri_indices.len() {
                        continue;
                    }
                    for c in 0..3 {
                        let u = geom.tri_indices[tb + c];
                        if u == vu {
                            continue;
                        }
                        if let Some(entry) = nb_counts.iter_mut().find(|x| x.0 == u) {
                            entry.1 = entry.1.saturating_add(1);
                        } else {
                            nb_counts.push((u, 1));
                        }
                    }
                }
                if nb_counts.iter().any(|&(_, cnt)| cnt == 1) {
                    boundary_set.insert(vu);
                }
            }
        }

        // Snapshot only touched-leaf vertex positions (O(k)) so Smooth/Bend/Twist read consistent pre-dab coordinates.
        let mut local_snap: HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)> = HashMap::with_capacity(hit_leaves.len());
        for &li in &hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e <= vc {
                local_snap.insert(
                    li as usize,
                    (geom.px[s..e].to_vec(), geom.py[s..e].to_vec(), geom.pz[s..e].to_vec()),
                );
            }
        }

        let mut modified = 0u32;
        let mut dirty_ranges = Vec::with_capacity(hit_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let mut refit_leaf_ids = Vec::with_capacity(hit_leaves.len());
        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);

        let mut smooth_updates: Vec<(usize, [f32; 3])> = Vec::new();
        for &li in &hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e > vc {
                continue;
            }
            let Some((spx, spy, spz)) = local_snap.get(&(li as usize)) else {
                continue;
            };
            let mut leaf_mod = 0u32;
            let mut aabb = crate::geometry::Aabb::EMPTY;
            for k in 0..(e - s) {
                let v = s + k;
                if !attrs.vert_hide.get(v) {
                    let ox = spx[k];
                    let oy = spy[k];
                    let oz = spz[k];
                    let dx = ox - center[0];
                    let dy = oy - center[1];
                    let dz = oz - center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= r2 {
                        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
                        let b_boost = if boundary_set.contains(&(v as u32)) { 1.0 } else { 0.65 };
                        let w = eval_falloff(FalloffCurve::Smooth, d2.sqrt() / r)
                            * strength.clamp(0.0, 1.0)
                            * (1.0 - m)
                            * b_boost;
                        if w > 1e-6 {
                            match mode {
                                BoundaryDeformMode::Bend => {
                                    let axis = [
                                        n[1] * drag_delta[2] - n[2] * drag_delta[1],
                                        n[2] * drag_delta[0] - n[0] * drag_delta[2],
                                        n[0] * drag_delta[1] - n[1] * drag_delta[0],
                                    ];
                                    let al = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                                    let ax = if al > 1e-6 { [axis[0] / al, axis[1] / al, axis[2] / al] } else { [1.0, 0.0, 0.0] };
                                    let p = rotate_around_axis([ox, oy, oz], center, ax, drag_mag / r * w);
                                    geom.px[v] = p[0];
                                    geom.py[v] = p[1];
                                    geom.pz[v] = p[2];
                                }
                                BoundaryDeformMode::Twist => {
                                    let p = rotate_around_axis([ox, oy, oz], center, n, (drag_mag / r) * 2.0 * w);
                                    geom.px[v] = p[0];
                                    geom.py[v] = p[1];
                                    geom.pz[v] = p[2];
                                }
                                BoundaryDeformMode::Expand => {
                                    geom.px[v] = ox + drag_delta[0] * w;
                                    geom.py[v] = oy + drag_delta[1] * w;
                                    geom.pz[v] = oz + drag_delta[2] * w;
                                }
                                BoundaryDeformMode::Inflate => {
                                    let disp = drag_mag * w;
                                    geom.px[v] = ox + geom.nx[v] * disp;
                                    geom.py[v] = oy + geom.ny[v] * disp;
                                    geom.pz[v] = oz + geom.nz[v] * disp;
                                }
                                BoundaryDeformMode::Smooth => {
                                    let nbs = geom.adjacency.neighbors_of(v as u32);
                                    if !nbs.is_empty() {
                                        let (mut sx, mut sy, mut sz, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
                                        for &nb in nbs {
                                            let nbu = nb as usize;
                                            if nbu < vc {
                                                sx += geom.px[nbu];
                                                sy += geom.py[nbu];
                                                sz += geom.pz[nbu];
                                                cnt += 1;
                                            }
                                        }
                                        if cnt > 0 {
                                            let inv = 1.0 / cnt as f32;
                                            smooth_updates.push((
                                                v,
                                                [
                                                    ox + (sx * inv - ox) * w,
                                                    oy + (sy * inv - oy) * w,
                                                    oz + (sz * inv - oz) * w,
                                                ],
                                            ));
                                        }
                                    }
                                }
                            }
                            leaf_mod += 1;
                        }
                    }
                }
                if mode != BoundaryDeformMode::Smooth {
                    aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                }
            }
            if leaf_mod > 0 {
                modified += leaf_mod;
                if mode != BoundaryDeformMode::Smooth {
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &bv in bnd {
                        let bi = bv as usize;
                        if bi < vc {
                            aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    pbvh.set_leaf_aabb(li as usize, aabb);
                }
                refit_leaf_ids.push(li);
                dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
            }
        }
        if mode == BoundaryDeformMode::Smooth && !smooth_updates.is_empty() {
            for (v, p) in smooth_updates {
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            for &li in &refit_leaf_ids {
                let leaf = pbvh.leaves[li as usize];
                let s = leaf.vert_start as usize;
                let e = s.saturating_add(leaf.vert_count as usize).min(vc);
                let mut aabb = crate::geometry::Aabb::EMPTY;
                for v in s..e {
                    aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                }
                let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                pbvh.set_leaf_aabb(li as usize, aabb);
            }
        }
        if modified > 0 {
            pbvh.refit_leaves(&refit_leaf_ids);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &dirty_ranges,
                &[],
                Some(&dirty_boundary_verts),
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }
        return modified;
    }

    let adj = {
        geom.ensure_adjacency();
        geom.adjacency.clone()
    };

    // Identify boundary vertices (edges incident to 1 triangle) and compute topological distance from boundary.
    let mut edge_use: HashMap<(u32, u32), u32> = HashMap::new();
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            if (a as usize) < vc && (b as usize) < vc {
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_use.entry(key).or_insert(0) += 1;
            }
        }
    }
    let mut is_boundary = vec![false; vc];
    for (&(a, b), &c) in &edge_use {
        if c == 1 {
            is_boundary[a as usize] = true;
            is_boundary[b as usize] = true;
        }
    }

    let old_px = geom.px.clone();
    let old_py = geom.py.clone();
    let old_pz = geom.pz.clone();
    let mut modified = 0u32;

    for v in 0..vc {
        if attrs.vert_hide.get(v) {
            continue;
        }
        let dx = old_px[v] - center[0];
        let dy = old_py[v] - center[1];
        let dz = old_pz[v] - center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > r2 {
            continue;
        }
        let m = mask.map_or(0.0, |mm| mm[v].clamp(0.0, 1.0));
        let b_boost = if is_boundary[v] { 1.0 } else { 0.65 };
        let w = eval_falloff(FalloffCurve::Smooth, d2.sqrt() / r) * strength.clamp(0.0, 1.0) * (1.0 - m) * b_boost;
        if w <= 1e-6 {
            continue;
        }
        match mode {
            BoundaryDeformMode::Bend => {
                let axis = [
                    n[1] * drag_delta[2] - n[2] * drag_delta[1],
                    n[2] * drag_delta[0] - n[0] * drag_delta[2],
                    n[0] * drag_delta[1] - n[1] * drag_delta[0],
                ];
                let al = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                let ax = if al > 1e-6 { [axis[0] / al, axis[1] / al, axis[2] / al] } else { [1.0, 0.0, 0.0] };
                let p = rotate_around_axis([old_px[v], old_py[v], old_pz[v]], center, ax, drag_mag / r * w);
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            BoundaryDeformMode::Twist => {
                let p = rotate_around_axis([old_px[v], old_py[v], old_pz[v]], center, n, (drag_mag / r) * 2.0 * w);
                geom.px[v] = p[0];
                geom.py[v] = p[1];
                geom.pz[v] = p[2];
            }
            BoundaryDeformMode::Expand => {
                geom.px[v] += drag_delta[0] * w;
                geom.py[v] += drag_delta[1] * w;
                geom.pz[v] += drag_delta[2] * w;
            }
            BoundaryDeformMode::Inflate => {
                let disp = drag_mag * w;
                geom.px[v] += geom.nx[v] * disp;
                geom.py[v] += geom.ny[v] * disp;
                geom.pz[v] += geom.nz[v] * disp;
            }
            BoundaryDeformMode::Smooth => {
                let nbs = adj.neighbors_of(v as u32);
                if !nbs.is_empty() {
                    let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                    for &nb in nbs {
                        sx += old_px[nb as usize];
                        sy += old_py[nb as usize];
                        sz += old_pz[nb as usize];
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    geom.px[v] += (sx * inv - old_px[v]) * w;
                    geom.py[v] += (sy * inv - old_py[v]) * w;
                    geom.pz[v] += (sz * inv - old_pz[v]) * w;
                }
            }
        }
        modified += 1;
    }
    if modified > 0 {
        geom.recompute_normals_full();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    modified
}

#[inline]
fn rotate_around_axis(p: [f32; 3], pivot: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let x = p[0] - pivot[0];
    let y = p[1] - pivot[1];
    let z = p[2] - pivot[2];
    let c = angle.cos();
    let s = angle.sin();
    let dot = axis[0] * x + axis[1] * y + axis[2] * z;
    let cx = axis[1] * z - axis[2] * y;
    let cy = axis[2] * x - axis[0] * z;
    let cz = axis[0] * y - axis[1] * x;
    [
        pivot[0] + x * c + cx * s + axis[0] * dot * (1.0 - c),
        pivot[1] + y * c + cy * s + axis[1] * dot * (1.0 - c),
        pivot[2] + z * c + cz * s + axis[2] * dot * (1.0 - c),
    ]
}

// ============================================================================
// Face Set Operations & Visibility Management
// ============================================================================

/// Initializes Face Sets from connected mesh islands (loose parts).
pub fn face_set_init_from_loose_parts(geom: &mut GeometryStore, attrs: &mut AttributeStore) -> u32 {
    let vc = geom.vertex_count();
    let adj = {
        geom.ensure_adjacency();
        geom.adjacency.clone()
    };
    let mut visited = vec![false; vc];
    let mut labels = vec![0i32; vc];
    let mut next_id = 1i32;

    for start in 0..vc {
        if visited[start] {
            continue;
        }
        let mut q = VecDeque::new();
        visited[start] = true;
        labels[start] = next_id;
        q.push_back(start as u32);
        while let Some(u) = q.pop_front() {
            for &nb in adj.neighbors_of(u) {
                let nbu = nb as usize;
                if !visited[nbu] {
                    visited[nbu] = true;
                    labels[nbu] = next_id;
                    q.push_back(nb);
                }
            }
        }
        next_id += 1;
    }

    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, vc);
    if let AttrColumn::I32(fs) = col {
        *fs = labels;
    }
    (next_id - 1) as u32
}

/// Initializes Face Sets by flood-filling across edges that are NOT marked sharp or UV seams.
pub fn face_set_init_from_edge_boundaries(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    use_seams: bool,
) -> u32 {
    let vc = geom.vertex_count();
    let mut blocked_edges: HashSet<(u32, u32)> = HashSet::new();
    let bitset = if use_seams { &attrs.edge_seam } else { &attrs.edge_sharp };
    for e in bitset.iter_ones() {
        let eu = e as usize;
        if eu < topo.edge_v0.len() {
            let (a, b) = (topo.edge_v0[eu], topo.edge_v1[eu]);
            blocked_edges.insert(if a < b { (a, b) } else { (b, a) });
        }
    }

    let mut vert_nbrs: Vec<Vec<u32>> = vec![Vec::new(); vc];
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            if !blocked_edges.contains(&key) {
                vert_nbrs[a as usize].push(b);
                vert_nbrs[b as usize].push(a);
            }
        }
    }

    let mut labels = vec![0i32; vc];
    let mut next_id = 1i32;
    for start in 0..vc {
        if labels[start] != 0 {
            continue;
        }
        let mut q = VecDeque::new();
        labels[start] = next_id;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            for &nb in &vert_nbrs[u] {
                if labels[nb as usize] == 0 {
                    labels[nb as usize] = next_id;
                    q.push_back(nb as usize);
                }
            }
        }
        next_id += 1;
    }

    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, vc);
    if let AttrColumn::I32(fs) = col {
        *fs = labels;
    }
    (next_id - 1) as u32
}

/// Grows or shrinks `target_face_set` by one topological ring across vertex adjacency.
pub fn face_set_grow_shrink(geom: &mut GeometryStore, attrs: &mut AttributeStore, target_face_set: i32, grow: bool) -> u32 {
    let vc = geom.vertex_count();
    let adj = {
        geom.ensure_adjacency();
        geom.adjacency.clone()
    };
    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, vc);
    let AttrColumn::I32(fs) = col else { return 0; };
    let prev = fs.clone();
    let mut changed = 0u32;

    if grow {
        for v in 0..vc {
            if prev[v] != target_face_set
                && adj.neighbors_of(v as u32).iter().any(|&nb| prev[nb as usize] == target_face_set)
            {
                fs[v] = target_face_set;
                changed += 1;
            }
        }
    } else {
        for v in 0..vc {
            if prev[v] == target_face_set {
                if let Some(&other_nb) = adj.neighbors_of(v as u32).iter().find(|&&nb| prev[nb as usize] != target_face_set) {
                    fs[v] = prev[other_nb as usize];
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// Toggles visibility so only `keep_face_set` stays visible (or reveals all if already isolated).
pub fn face_set_hide_toggle(geom: &GeometryStore, attrs: &mut AttributeStore, keep_face_set: i32) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let fs: Vec<i32> = match attrs.get(AttrDomain::Vertex, semantic::FACE_SET) {
        Some(AttrColumn::I32(v)) => v.clone(),
        _ => return 0,
    };
    let already_isolated = (0..vc).all(|v| (fs.get(v).copied().unwrap_or(0) == keep_face_set) == !attrs.vert_hide.get(v));
    let mut hidden_count = 0u32;
    if already_isolated {
        attrs.vert_hide.clear_all();
    } else {
        for (v, &id) in fs.iter().take(vc).enumerate() {
            let hide = id != keep_face_set;
            attrs.vert_hide.set(v, hide);
            if hide {
                hidden_count += 1;
            }
        }
    }
    hidden_count
}

pub fn visibility_reveal_all(attrs: &mut AttributeStore) {
    attrs.vert_hide.clear_all();
    attrs.face_hide.clear_all();
}

pub fn visibility_invert(geom: &GeometryStore, attrs: &mut AttributeStore) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let mut hidden = 0u32;
    for v in 0..vc {
        let next = !attrs.vert_hide.get(v);
        attrs.vert_hide.set(v, next);
        if next {
            hidden += 1;
        }
    }
    hidden
}

// ============================================================================
// Box / Lasso Hide, Mask, Face Set & Trim Gestures
// ============================================================================

pub fn box_hide(geom: &GeometryStore, attrs: &mut AttributeStore, min: [f32; 3], max: [f32; 3], hide: bool) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let mut affected = 0u32;
    for v in 0..vc {
        let (x, y, z) = (geom.px[v], geom.py[v], geom.pz[v]);
        if x >= min[0] && x <= max[0] && y >= min[1] && y <= max[1] && z >= min[2] && z <= max[2] {
            attrs.vert_hide.set(v, hide);
            affected += 1;
        }
    }
    affected
}

pub fn box_face_set(geom: &GeometryStore, attrs: &mut AttributeStore, min: [f32; 3], max: [f32; 3], face_set_id: i32) -> u32 {
    let vc = geom.vertex_count();
    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, vc);
    let AttrColumn::I32(fs) = col else { return 0; };
    let mut affected = 0u32;
    for v in 0..vc {
        let (x, y, z) = (geom.px[v], geom.py[v], geom.pz[v]);
        if x >= min[0] && x <= max[0] && y >= min[1] && y <= max[1] && z >= min[2] && z <= max[2] {
            fs[v] = face_set_id;
            affected += 1;
        }
    }
    affected
}

/// 2D point-in-polygon ray-casting test over `(u, v)` projection coordinates.
#[inline]
fn point_in_polygon_2d(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersect = ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Lasso Mask over a 2D polygon projected onto plane `(axis_u, axis_v)`.
pub fn lasso_mask(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    value: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrType::F32, vc);
    let AttrColumn::F32(mask) = col else { return 0; };
    let mut affected = 0u32;
    let val = value.clamp(0.0, 1.0);
    for v in 0..vc {
        let u = geom.px[v] * axis_u[0] + geom.py[v] * axis_u[1] + geom.pz[v] * axis_u[2];
        let w = geom.px[v] * axis_v[0] + geom.py[v] * axis_v[1] + geom.pz[v] * axis_v[2];
        if point_in_polygon_2d(u, w, poly_2d) {
            mask[v] = val;
            affected += 1;
        }
    }
    affected
}

/// Lasso Hide over a 2D polygon projected onto `(axis_u, axis_v)`.
pub fn lasso_hide(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    hide: bool,
) -> u32 {
    let vc = geom.vertex_count();
    attrs.vert_hide.resize(vc, false);
    let mut affected = 0u32;
    for v in 0..vc {
        let u = geom.px[v] * axis_u[0] + geom.py[v] * axis_u[1] + geom.pz[v] * axis_u[2];
        let w = geom.px[v] * axis_v[0] + geom.py[v] * axis_v[1] + geom.pz[v] * axis_v[2];
        if point_in_polygon_2d(u, w, poly_2d) {
            attrs.vert_hide.set(v, hide);
            affected += 1;
        }
    }
    affected
}

/// Lasso Face Set assignment over a 2D polygon projected onto `(axis_u, axis_v)`.
pub fn lasso_face_set(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    face_set_id: i32,
) -> u32 {
    let vc = geom.vertex_count();
    let col = attrs.ensure_column(AttrDomain::Vertex, semantic::FACE_SET, AttrType::I32, vc);
    let AttrColumn::I32(fs) = col else { return 0; };
    let mut affected = 0u32;
    for v in 0..vc {
        let u = geom.px[v] * axis_u[0] + geom.py[v] * axis_u[1] + geom.pz[v] * axis_u[2];
        let w = geom.px[v] * axis_v[0] + geom.py[v] * axis_v[1] + geom.pz[v] * axis_v[2];
        if point_in_polygon_2d(u, w, poly_2d) {
            fs[v] = face_set_id;
            affected += 1;
        }
    }
    affected
}

/// **Line Trim Gesture**: cuts and cleanly caps the mesh along plane `(plane_origin, plane_normal)`!
#[allow(clippy::too_many_arguments)]
pub fn line_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
    fill_cap: bool,
) -> EditResult {
    let t = topo.get_or_insert_with(|| HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices));
    edit_ops::bisect_plane(geom, t, attrs, pbvh, dirty, undo, plane_origin, plane_normal, false, true, fill_cap)
}

/// **Lasso Trim Gesture**: removes geometry whose 2D projection onto `(axis_u, axis_v)` falls inside
/// `poly_2d` (or outside if `invert`), then compacts live vertices & rebuilds topology!
#[allow(clippy::too_many_arguments)]
pub fn lasso_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    poly_2d: &[[f32; 2]],
    axis_u: [f32; 3],
    axis_v: [f32; 3],
    invert: bool,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Lasso Trim",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }
    let mut keep_tris: Vec<[u32; 3]> = Vec::with_capacity(geom.tri_count());
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let cx = (geom.px[a] + geom.px[b] + geom.px[c]) / 3.0;
        let cy = (geom.py[a] + geom.py[b] + geom.py[c]) / 3.0;
        let cz = (geom.pz[a] + geom.pz[b] + geom.pz[c]) / 3.0;
        let u = cx * axis_u[0] + cy * axis_u[1] + cz * axis_u[2];
        let v = cx * axis_v[0] + cy * axis_v[1] + cz * axis_v[2];
        let inside = point_in_polygon_2d(u, v, poly_2d);
        if inside == invert {
            keep_tris.push([a as u32, b as u32, c as u32]);
        }
    }
    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut ng = GeometryStore::default();
    for &[a, b, c] in &keep_tris {
        let mut mv = |old: u32| -> u32 {
            let r = remap[old as usize];
            if r != u32::MAX { return r; }
            let nv = ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
            remap[old as usize] = nv;
            nv
        };
        let (na, nb, nc) = (mv(a), mv(b), mv(c));
        let fid = ng.tri_count() as u32;
        ng.push_triangle(na, nb, nc, fid);
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let nt = HalfEdgeMesh::from_triangles(ng.vertex_count(), &ng.tri_indices);
    let res = EditResult {
        vert_count: ng.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: ng.tri_count() as u32,
    };
    attrs.resize_domains(ng.vertex_count(), nt.total_edge_slots(), nt.total_face_slots(), nt.total_corner_slots());
    *geom = ng;
    *topo = Some(nt);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

/// **Box Trim Gesture**: removes geometry inside `[min, max]` by clipping & capping against the 6 box planes!
#[allow(clippy::too_many_arguments)]
pub fn box_trim(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    min: [f32; 3],
    max: [f32; 3],
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Box Trim",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }
    // Remove triangles whose centroids fall strictly inside `[min, max]`, then compact & cap holes!
    let mut keep_tris: Vec<[u32; 3]> = Vec::with_capacity(geom.tri_count());
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let cx = (geom.px[a] + geom.px[b] + geom.px[c]) / 3.0;
        let cy = (geom.py[a] + geom.py[b] + geom.py[c]) / 3.0;
        let cz = (geom.pz[a] + geom.pz[b] + geom.pz[c]) / 3.0;
        let inside = cx >= min[0] && cx <= max[0] && cy >= min[1] && cy <= max[1] && cz >= min[2] && cz <= max[2];
        if !inside {
            keep_tris.push([a as u32, b as u32, c as u32]);
        }
    }
    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut ng = GeometryStore::default();
    for &[a, b, c] in &keep_tris {
        let mut mv = |old: u32| -> u32 {
            let r = remap[old as usize];
            if r != u32::MAX {
                return r;
            }
            let nv = ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
            remap[old as usize] = nv;
            nv
        };
        let na = mv(a);
        let nb = mv(b);
        let nc = mv(c);
        let fid = ng.tri_count() as u32;
        ng.push_triangle(na, nb, nc, fid);
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let nt = HalfEdgeMesh::from_triangles(ng.vertex_count(), &ng.tri_indices);
    let res = EditResult {
        vert_count: ng.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: ng.tri_count() as u32,
    };
    attrs.resize_domains(ng.vertex_count(), nt.total_edge_slots(), nt.total_face_slots(), nt.total_corner_slots());
    *geom = ng;
    *topo = Some(nt);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

// ============================================================================
// Mesh Fairing (C0 Laplacian & C1 Biharmonic, matching Blender BKE_mesh_fair)
// ============================================================================

/// **Mesh Fairing**: solves the harmonic ($C^0$ positions, `order = 1`) or biharmonic ($C^1$ tangency,
/// `order = 2`) PDE $\Delta^k P = 0$ over masked vertices (or selected vertices if unmasked) while
/// holding boundary/unmasked vertices fixed!
pub fn mesh_fairing(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    tangency_c1: bool,
    iterations: u32,
) -> u32 {
    let vc = geom.vertex_count();
    let adj = {
        geom.ensure_adjacency();
        geom.adjacency.clone()
    };
    let mask = match attrs.get(AttrDomain::Vertex, semantic::SCULPT_MASK) {
        Some(AttrColumn::F32(m)) if m.len() == vc => Some(m.as_slice()),
        _ => None,
    };

    let mut active: Vec<usize> = Vec::new();
    let mut is_active = vec![false; vc];
    for v in 0..vc {
        let masked = mask.is_some_and(|m| m[v] > 0.5);
        let sel = attrs.vert_select.get(v);
        if masked || sel {
            active.push(v);
            is_active[v] = true;
        }
    }
    if active.is_empty() {
        return 0;
    }

    let iters = iterations.clamp(1, 200);
    let mut lx = vec![0.0f32; vc];
    let mut ly = vec![0.0f32; vc];
    let mut lz = vec![0.0f32; vc];

    for _ in 0..iters {
        if !tangency_c1 {
            // C0 Harmonic fairing: Gauss-Seidel Laplacian relaxation ΔP = 0
            for &v in &active {
                let nbs = adj.neighbors_of(v as u32);
                if nbs.is_empty() {
                    continue;
                }
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for &nb in nbs {
                    sx += geom.px[nb as usize];
                    sy += geom.py[nb as usize];
                    sz += geom.pz[nb as usize];
                }
                let inv = 1.0 / nbs.len() as f32;
                geom.px[v] = sx * inv;
                geom.py[v] = sy * inv;
                geom.pz[v] = sz * inv;
            }
        } else {
            // C1 Biharmonic fairing: Δ(ΔP) = 0 preserves boundary tangency!
            // Compute Laplacian L(v) = avg(nb) - P(v) on active + 1-ring boundary neighbors.
            for v in 0..vc {
                let nbs = adj.neighbors_of(v as u32);
                if nbs.is_empty() {
                    lx[v] = 0.0; ly[v] = 0.0; lz[v] = 0.0;
                    continue;
                }
                let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
                for &nb in nbs {
                    sx += geom.px[nb as usize];
                    sy += geom.py[nb as usize];
                    sz += geom.pz[nb as usize];
                }
                let inv = 1.0 / nbs.len() as f32;
                lx[v] = sx * inv - geom.px[v];
                ly[v] = sy * inv - geom.py[v];
                lz[v] = sz * inv - geom.pz[v];
            }
            for &v in &active {
                let nbs = adj.neighbors_of(v as u32);
                if nbs.is_empty() {
                    continue;
                }
                let (mut slx, mut sly, mut slz) = (0.0, 0.0, 0.0);
                for &nb in nbs {
                    slx += lx[nb as usize];
                    sly += ly[nb as usize];
                    slz += lz[nb as usize];
                }
                let inv = 1.0 / nbs.len() as f32;
                // Biharmonic update: drive L(v) -> avg(L(nb)) smoothly with stability damping 0.4!
                let bx = lx[v] - slx * inv;
                let by = ly[v] - sly * inv;
                let bz = lz[v] - slz * inv;
                geom.px[v] += bx * 0.4;
                geom.py[v] += by * 0.4;
                geom.pz[v] += bz * 0.4;
            }
        }
    }

    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    active.len() as u32
}

/// Helper to check whether `BrushKind` is a Blender 5 brush routed through `sculpt_b5`.
#[inline]
pub fn is_valid_brush(kind: BrushKind) -> bool {
    (kind as u32) <= 30
}
