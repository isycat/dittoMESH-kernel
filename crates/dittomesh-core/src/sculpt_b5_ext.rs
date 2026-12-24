//! Full Blender 5.3+ Sculpt Mode Completion (`sculpt_b5_ext.rs`):
//! - 2D Alpha / Heightmap Stamps (`BrushTextureStamp`: AreaPlane, ViewPlane, Tiled, Stencil, Rake)
//! - 3D VDM (Vector Displacement Map) Tangent-Space Stamps (`VdmStamp`)
//! - Sculpt Pivot & Masked Transform Tools (`SculptPivotMode`, `compute_sculpt_pivot`, `sculpt_transform`)
//! - Mask Extract (solidified new mesh from masked region), Mask Slice & Mask Slice + Fill Holes
//! - Line Project (projects unmasked vertices onto a drawn half-space plane)
//! - Dyntopo Detail Flood Fill (uniformly subdivides & collapses entire unmasked mesh to target edge length).

use std::collections::{HashMap, HashSet};

use crate::attr::{AttrDomain, AttributeStore, semantic};
use crate::carry::Carry;
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::remesh;
use crate::scene::Mesh;
use crate::sculpt::{BrushParams, DabResult, FalloffCurve, SymmetryFlags};
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextureMappingMode {
    #[default]
    AreaPlane = 0,
    ViewPlane = 1,
    Tiled = 2,
    Stencil = 3,
    Rake = 4,
}

/// 2D single-channel float alpha / heightmap stamp for brush texturing & stencils.
#[derive(Debug, Clone)]
pub struct BrushTextureStamp {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` values in `[0, 1]` (or `[-1, 1]` with `mid_level`).
    pub data: Vec<f32>,
    pub mapping: TextureMappingMode,
    pub angle: f32,
    pub scale: [f32; 2],
    pub offset: [f32; 2],
    pub mid_level: f32,
}

impl BrushTextureStamp {
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), (width * height) as usize);
        Self {
            width,
            height,
            data,
            mapping: TextureMappingMode::AreaPlane,
            angle: 0.0,
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
            mid_level: 0.0,
        }
    }

    /// Bilinear sample at normalized `(u, v)` (`[0, 1]` inside stamp; wraps if `Tiled`).
    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 || self.data.is_empty() || !u.is_finite() || !v.is_finite() {
            return 1.0;
        }
        let (su, sv) = match self.mapping {
            TextureMappingMode::Tiled => {
                let tu = (u * self.scale[0] + self.offset[0]).rem_euclid(1.0);
                let tv = (v * self.scale[1] + self.offset[1]).rem_euclid(1.0);
                (tu, tv)
            }
            _ => {
                let tu = (u - 0.5) * self.scale[0] + 0.5 + self.offset[0];
                let tv = (v - 0.5) * self.scale[1] + 0.5 + self.offset[1];
                if !(0.0..=1.0).contains(&tu) || !(0.0..=1.0).contains(&tv) {
                    return 0.0;
                }
                (tu, tv)
            }
        };
        let fx = su * (self.width - 1) as f32;
        let fy = sv * (self.height - 1) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let len = self.data.len();
        let get = |x: u32, y: u32| -> f32 { self.data.get(y as usize * w + x as usize).copied().unwrap_or(0.0) };
        let c00 = get(x0, y0);
        let c10 = get(x1, y0);
        let c01 = get(x0, y1);
        let c11 = get(x1, y1);
        let _ = len;
        let c0 = c00 + (c10 - c00) * tx;
        let c1 = c01 + (c11 - c01) * tx;
        (c0 + (c1 - c0) * ty) - self.mid_level
    }
}

/// 3D Vector Displacement Map (VDM) brush stamp (tangent-space `[du, dv, dn]` per texel).
#[derive(Debug, Clone)]
pub struct VdmStamp {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` tangent-space displacement vectors `[tangent, bitangent, normal]`.
    pub vectors: Vec<[f32; 3]>,
    pub angle: f32,
}

impl VdmStamp {
    pub fn new(width: u32, height: u32, vectors: Vec<[f32; 3]>) -> Self {
        assert_eq!(vectors.len(), (width * height) as usize);
        Self { width, height, vectors, angle: 0.0 }
    }

    #[inline]
    pub fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        if self.width == 0
            || self.height == 0
            || self.vectors.is_empty()
            || !u.is_finite()
            || !v.is_finite()
            || !(0.0..=1.0).contains(&u)
            || !(0.0..=1.0).contains(&v)
        {
            return [0.0; 3];
        }
        let fx = u * (self.width - 1) as f32;
        let fy = v * (self.height - 1) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let get = |x: u32, y: u32| -> [f32; 3] { self.vectors.get(y as usize * w + x as usize).copied().unwrap_or([0.0; 3]) };
        let c00 = get(x0, y0);
        let c10 = get(x1, y0);
        let c01 = get(x0, y1);
        let c11 = get(x1, y1);
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let a = c00[k] + (c10[k] - c00[k]) * tx;
            let b = c01[k] + (c11[k] - c01[k]) * tx;
            out[k] = a + (b - a) * ty;
        }
        out
    }
}

#[inline]
fn ortho_tangent_frame(normal: [f32; 3], stroke_dir: [f32; 3], angle: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-12);
    let n = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
    let sd_dot = stroke_dir[0] * n[0] + stroke_dir[1] * n[1] + stroke_dir[2] * n[2];
    let mut t = [stroke_dir[0] - n[0] * sd_dot, stroke_dir[1] - n[1] * sd_dot, stroke_dir[2] - n[2] * sd_dot];
    let tlen = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    if tlen < 1e-6 {
        let up = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        t = [
            up[1] * n[2] - up[2] * n[1],
            up[2] * n[0] - up[0] * n[2],
            up[0] * n[1] - up[1] * n[0],
        ];
        let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-12);
        t = [t[0] / l, t[1] / l, t[2] / l];
    } else {
        t = [t[0] / tlen, t[1] / tlen, t[2] / tlen];
    }
    let b = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    let (s, c) = angle.sin_cos();
    let rt = [t[0] * c + b[0] * s, t[1] * c + b[1] * s, t[2] * c + b[2] * s];
    let rb = [-t[0] * s + b[0] * c, -t[1] * s + b[1] * c, -t[2] * s + b[2] * c];
    (rt, rb, n)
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

/// Applies a 2D Alpha/Heightmap textured sculpt dab via PBVH with symmetry & mask support.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_dab_textured(
    geom: &mut GeometryStore,
    pbvh: &mut Pbvh,
    attrs: &AttributeStore,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_dir: [f32; 3],
    params: BrushParams,
    stamp: &BrushTextureStamp,
) -> DabResult {
    let vc = geom.vertex_count();
    if !pbvh.is_consistent_with(geom)
        || vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !stroke_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let hidden = &attrs.vert_hide;

    let sym_masks = symmetry_sign_list(params.symmetry);
    let mut hits = Vec::new();
    let mut dirty_ranges = Vec::new();
    let mut dirty_boundary_verts = Vec::new();
    let mut refit_leaf_ids = Vec::new();
    let mut total_mod = 0u32;
    let mut total_leaves = 0u32;
    let flags = DirtyFlags::POSITIONS
        .union(DirtyFlags::NORMALS)
        .union(DirtyFlags::RENDER_PACKED);

    for sym in sym_masks {
        let sc = [center[0] * sym[0], center[1] * sym[1], center[2] * sym[2]];
        let sn = [normal[0] * sym[0], normal[1] * sym[1], normal[2] * sym[2]];
        let sd = [stroke_dir[0] * sym[0], stroke_dir[1] * sym[1], stroke_dir[2] * sym[2]];
        let (t_axis, b_axis, n_axis) = ortho_tangent_frame(sn, sd, stamp.angle);

        hits.clear();
        pbvh.query_sphere(sc, r, &mut hits);
        total_leaves += hits.len() as u32;

        for &leaf_idx in &hits {
            let mut leaf_mod = 0u32;
            let leaf = pbvh.leaves[leaf_idx as usize];
            let s = leaf.vert_start as usize;
            let e = s.saturating_add(leaf.vert_count as usize);
            if e > vc {
                continue;
            }
            let mut bb = crate::geometry::Aabb::EMPTY;
            for v in s..e {
                bb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                if hidden.get(v) {
                    continue;
                }
                let dx = geom.px[v] - sc[0];
                let dy = geom.py[v] - sc[1];
                let dz = geom.pz[v] - sc[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= r2 {
                    continue;
                }
                let m = mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0));
                let unmasked = (1.0 - m).clamp(0.0, 1.0);
                if unmasked <= 1e-6 {
                    continue;
                }
                let u = 0.5 + (dx * t_axis[0] + dy * t_axis[1] + dz * t_axis[2]) * (0.5 * inv_r);
                let vv = 0.5 + (dx * b_axis[0] + dy * b_axis[1] + dz * b_axis[2]) * (0.5 * inv_r);
                let tex = stamp.sample(u, vv);
                if tex.abs() <= 1e-7 {
                    continue;
                }
                let fall = eval_falloff(params.falloff, d2.sqrt() * inv_r);
                let disp = sign * params.strength * r * fall * unmasked * tex;
                geom.px[v] += n_axis[0] * disp;
                geom.py[v] += n_axis[1] * disp;
                geom.pz[v] += n_axis[2] * disp;
                bb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                leaf_mod += 1;
            }
            if leaf_mod > 0 {
                let bnd = pbvh.leaf_boundary_verts_slice(leaf_idx as usize);
                for &bv in bnd {
                    let bi = bv as usize;
                    if bi < vc {
                        bb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                    }
                }
                dirty_boundary_verts.extend_from_slice(bnd);
                pbvh.set_leaf_aabb(leaf_idx as usize, bb);
                refit_leaf_ids.push(leaf_idx);
                dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
                dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
                total_mod += leaf_mod;
            }
        }
    }

    if total_mod > 0 {
        pbvh.refit_leaves(&refit_leaf_ids);
        DirtyTracker::coalesce_ranges(&mut dirty_ranges);
        let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
            &dirty_ranges,
            Some(&dirty_boundary_verts),
        );
        let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
        for br in boundary_ranges {
            dirty.mark_vertex_range(br.start, br.count, nrm_flags);
        }
    }
    DabResult { modified_vertices: total_mod, touched_leaves: total_leaves }
}

/// Applies a 3D Vector Displacement Map (VDM) sculpt stamp along the local tangent frame `(T, B, N)`.
#[allow(clippy::too_many_arguments)]
pub fn sculpt_dab_vdm(
    geom: &mut GeometryStore,
    pbvh: &mut Pbvh,
    attrs: &AttributeStore,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_dir: [f32; 3],
    params: BrushParams,
    vdm: &VdmStamp,
) -> DabResult {
    let vc = geom.vertex_count();
    if !pbvh.is_consistent_with(geom)
        || vc == 0
        || !params.radius.is_finite()
        || params.radius <= 1e-6
        || !params.strength.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || !normal.iter().all(|v| v.is_finite())
        || !stroke_dir.iter().all(|v| v.is_finite())
    {
        return DabResult::default();
    }
    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let hidden = &attrs.vert_hide;
    let (t_axis, b_axis, n_axis) = ortho_tangent_frame(normal, stroke_dir, vdm.angle);

    let mut hits = Vec::new();
    let mut dirty_ranges = Vec::new();
    let mut dirty_boundary_verts = Vec::new();
    let mut refit_leaf_ids = Vec::new();
    pbvh.query_sphere(center, r, &mut hits);
    let mut total_mod = 0u32;
    let flags = DirtyFlags::POSITIONS
        .union(DirtyFlags::NORMALS)
        .union(DirtyFlags::RENDER_PACKED);

    for &leaf_idx in &hits {
        let mut leaf_mod = 0u32;
        let leaf = pbvh.leaves[leaf_idx as usize];
        let s = leaf.vert_start as usize;
        let e = s.saturating_add(leaf.vert_count as usize);
        if e > vc {
            continue;
        }
        let mut bb = crate::geometry::Aabb::EMPTY;
        for v in s..e {
            bb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
            if hidden.get(v) {
                continue;
            }
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 >= r2 {
                continue;
            }
            let unmasked = (1.0 - mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0))).clamp(0.0, 1.0);
            if unmasked <= 1e-6 {
                continue;
            }
            let u = 0.5 + (dx * t_axis[0] + dy * t_axis[1] + dz * t_axis[2]) * (0.5 * inv_r);
            let vv = 0.5 + (dx * b_axis[0] + dy * b_axis[1] + dz * b_axis[2]) * (0.5 * inv_r);
            let dv = vdm.sample(u, vv);
            let fall = eval_falloff(params.falloff, d2.sqrt() * inv_r);
            let w = sign * params.strength * r * fall * unmasked;
            geom.px[v] += (t_axis[0] * dv[0] + b_axis[0] * dv[1] + n_axis[0] * dv[2]) * w;
            geom.py[v] += (t_axis[1] * dv[0] + b_axis[1] * dv[1] + n_axis[1] * dv[2]) * w;
            geom.pz[v] += (t_axis[2] * dv[0] + b_axis[2] * dv[1] + n_axis[2] * dv[2]) * w;
            bb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
            leaf_mod += 1;
        }
        if leaf_mod > 0 {
            let bnd = pbvh.leaf_boundary_verts_slice(leaf_idx as usize);
            for &bv in bnd {
                let bi = bv as usize;
                if bi < vc {
                    bb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                }
            }
            dirty_boundary_verts.extend_from_slice(bnd);
            pbvh.set_leaf_aabb(leaf_idx as usize, bb);
            refit_leaf_ids.push(leaf_idx);
            dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
            dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
            total_mod += leaf_mod;
        }
    }

    if total_mod > 0 {
        pbvh.refit_leaves(&refit_leaf_ids);
        DirtyTracker::coalesce_ranges(&mut dirty_ranges);
        let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
            &dirty_ranges,
            Some(&dirty_boundary_verts),
        );
        let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
        for br in boundary_ranges {
            dirty.mark_vertex_range(br.start, br.count, nrm_flags);
        }
    }
    DabResult { modified_vertices: total_mod, touched_leaves: hits.len() as u32 }
}

// ============================================================================
// Sculpt Pivot & Masked Transform (Move / Rotate / Scale)
// ============================================================================

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SculptPivotMode {
    Origin = 0,
    UnmaskedCenter = 1,
    MaskBorder = 2,
    ActiveVertex = 3,
    SurfacePoint = 4,
}

/// Computes the Blender 5 Sculpt Mode pivot point for gizmo transforms.
pub fn compute_sculpt_pivot(
    geom: &GeometryStore,
    attrs: &AttributeStore,
    mode: SculptPivotMode,
    active_vertex: Option<u32>,
    surface_point: [f32; 3],
) -> [f32; 3] {
    let vc = geom.vertex_count();
    if vc == 0 {
        return [0.0; 3];
    }
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    match mode {
        SculptPivotMode::Origin => [0.0, 0.0, 0.0],
        SculptPivotMode::SurfacePoint => surface_point,
        SculptPivotMode::ActiveVertex => {
            let v = active_vertex.unwrap_or(0).min(vc as u32 - 1) as usize;
            [geom.px[v], geom.py[v], geom.pz[v]]
        }
        SculptPivotMode::UnmaskedCenter => {
            let (mut sx, mut sy, mut sz, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0u64);
            for v in 0..vc {
                if attrs.vert_hide.get(v) {
                    continue;
                }
                let m = mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0));
                if m < 0.5 {
                    sx += geom.px[v] as f64;
                    sy += geom.py[v] as f64;
                    sz += geom.pz[v] as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 { [0.0; 3] } else { [(sx / cnt as f64) as f32, (sy / cnt as f64) as f32, (sz / cnt as f64) as f32] }
        }
        SculptPivotMode::MaskBorder => {
            let (mut sx, mut sy, mut sz, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0u64);
            for t in 0..geom.tri_count() {
                let tb = t * 3;
                let vs = [geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize];
                let mut any_m = false;
                let mut any_u = false;
                for &v in &vs {
                    let m = mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0));
                    if m >= 0.5 { any_m = true; } else { any_u = true; }
                }
                if any_m && any_u {
                    for &v in &vs {
                        sx += geom.px[v] as f64;
                        sy += geom.py[v] as f64;
                        sz += geom.pz[v] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt == 0 {
                compute_sculpt_pivot(geom, attrs, SculptPivotMode::UnmaskedCenter, active_vertex, surface_point)
            } else {
                [(sx / cnt as f64) as f32, (sy / cnt as f64) as f32, (sz / cnt as f64) as f32]
            }
        }
    }
}

/// Applies Blender 5 Sculpt Mode masked Move / Rotate (axis-angle) / Scale around `pivot` in parallel!
#[allow(clippy::too_many_arguments)]
pub fn sculpt_transform(
    geom: &mut GeometryStore,
    pbvh: &mut Pbvh,
    attrs: &AttributeStore,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    pivot: [f32; 3],
    translate: [f32; 3],
    rot_axis: [f32; 3],
    rot_angle: f32,
    scale: [f32; 3],
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Sculpt Transform",
            geom: geom.clone(),
            topo: None,
            attrs: attrs.clone(),
        });
    }

    let alen = (rot_axis[0] * rot_axis[0] + rot_axis[1] * rot_axis[1] + rot_axis[2] * rot_axis[2]).sqrt();
    let has_rot = rot_angle.abs() > 1e-7 && alen > 1e-7;
    let ax = if has_rot { [rot_axis[0] / alen, rot_axis[1] / alen, rot_axis[2] / alen] } else { [0.0, 1.0, 0.0] };
    let (sa, ca) = rot_angle.sin_cos();

    let mask_opt = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let mask_ptr = mask_opt.map_or(0usize, |s| s.as_ptr() as usize);
    let mask_len = mask_opt.map_or(0usize, |s| s.len());
    let px_p = geom.px.as_mut_ptr() as usize;
    let py_p = geom.py.as_mut_ptr() as usize;
    let pz_p = geom.pz.as_mut_ptr() as usize;
    let hidden_ref = &attrs.vert_hide;

    parallel_for(vc, 4096, |beg, end| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        let mp = mask_ptr as *const f32;
        for v in beg..end {
            if hidden_ref.get(v) {
                continue;
            }
            let m = if mask_ptr != 0 && v < mask_len { *mp.add(v) } else { 0.0 };
            let w = (1.0 - m).clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let ox = *px.add(v);
            let oy = *py.add(v);
            let oz = *pz.add(v);
            // Scale around pivot
            let rx = (ox - pivot[0]) * scale[0];
            let ry = (oy - pivot[1]) * scale[1];
            let rz = (oz - pivot[2]) * scale[2];
            // Rotate around pivot (Rodrigues)
            let (tx, ty, tz) = if has_rot {
                let dot = ax[0] * rx + ax[1] * ry + ax[2] * rz;
                let cx = ax[1] * rz - ax[2] * ry;
                let cy = ax[2] * rx - ax[0] * rz;
                let cz = ax[0] * ry - ax[1] * rx;
                (
                    rx * ca + cx * sa + ax[0] * dot * (1.0 - ca),
                    ry * ca + cy * sa + ax[1] * dot * (1.0 - ca),
                    rz * ca + cz * sa + ax[2] * dot * (1.0 - ca),
                )
            } else {
                (rx, ry, rz)
            };
            let nx = pivot[0] + tx + translate[0];
            let ny = pivot[1] + ty + translate[1];
            let nz = pivot[2] + tz + translate[2];
            *px.add(v) = ox + (nx - ox) * w;
            *py.add(v) = oy + (ny - oy) * w;
            *pz.add(v) = oz + (nz - oz) * w;
        }
    });

    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    vc as u32
}

// ============================================================================
// Mask Extract, Mask Slice (+ Fill Holes), Line Project, Dyntopo Flood Fill
// ============================================================================

/// Blender 5 **Mask Extract**: extracts masked triangles (`avg_mask >= threshold`) into a new standalone `Mesh`,
/// optionally solidified with `thickness` (positive = outward along vertex normals) and closed rim walls!
pub fn mask_extract(
    geom: &GeometryStore,
    attrs: &AttributeStore,
    threshold: f32,
    thickness: f32,
    smooth_boundary_iters: u32,
) -> Mesh {
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let mut kept_tris = Vec::new();
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let avg = mask.map_or(0.0, |ms| {
            (ms.get(a).copied().unwrap_or(0.0)
                + ms.get(b).copied().unwrap_or(0.0)
                + ms.get(c).copied().unwrap_or(0.0))
                / 3.0
        });
        if avg >= threshold {
            kept_tris.push([a as u32, b as u32, c as u32]);
        }
    }
    if kept_tris.is_empty() {
        return Mesh::from_parts("MaskExtract", GeometryStore::with_capacity(0, 0), None);
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut local_tris = Vec::with_capacity(kept_tris.len());
    for tri in kept_tris {
        let mut out_t = [0u32; 3];
        for k in 0..3 {
            let old = tri[k];
            let nv = *remap.entry(old).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
                normals.push([geom.nx[old as usize], geom.ny[old as usize], geom.nz[old as usize]]);
                id
            });
            out_t[k] = nv;
        }
        local_tris.push(out_t);
    }

    let base_vc = positions.len();
    // Find directed boundary edges of extracted sheet.
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
    for &[a, b, c] in &local_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut boundary_edges = Vec::new();
    let mut boundary_nbrs: HashMap<u32, Vec<u32>> = HashMap::new();
    for &[a, b, c] in &local_tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                boundary_edges.push((u, v));
                boundary_nbrs.entry(u).or_default().push(v);
                boundary_nbrs.entry(v).or_default().push(u);
            }
        }
    }

    // Optional boundary smoothing.
    for _ in 0..smooth_boundary_iters {
        let prev = positions.clone();
        for (&v, nbrs) in &boundary_nbrs {
            if nbrs.is_empty() {
                continue;
            }
            let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
            for &nb in nbrs {
                sx += prev[nb as usize][0];
                sy += prev[nb as usize][1];
                sz += prev[nb as usize][2];
            }
            let inv = 1.0 / nbrs.len() as f32;
            let p = prev[v as usize];
            positions[v as usize] = [
                p[0] + (sx * inv - p[0]) * 0.4,
                p[1] + (sy * inv - p[1]) * 0.4,
                p[2] + (sz * inv - p[2]) * 0.4,
            ];
        }
    }

    let mut ng = GeometryStore::with_capacity(if thickness.abs() > 1e-6 { base_vc * 2 } else { base_vc }, local_tris.len() * 3);
    for p in &positions {
        ng.push_vertex(*p);
    }
    if thickness.abs() > 1e-6 {
        for i in 0..base_vc {
            let p = positions[i];
            let n = normals[i];
            ng.push_vertex([p[0] + n[0] * thickness, p[1] + n[1] * thickness, p[2] + n[2] * thickness]);
        }
        let mut fi = 0u32;
        for &[a, b, c] in &local_tris {
            // Outer shell (shifted)
            let (a2, b2, c2) = (a + base_vc as u32, b + base_vc as u32, c + base_vc as u32);
            if thickness > 0.0 {
                ng.push_triangle(a2, b2, c2, fi);
                fi += 1;
                ng.push_triangle(a, c, b, fi);
                fi += 1;
            } else {
                ng.push_triangle(a, b, c, fi);
                fi += 1;
                ng.push_triangle(a2, c2, b2, fi);
                fi += 1;
            }
        }
        // Rim bridge walls along boundary edges
        for (u, v) in boundary_edges {
            let u2 = u + base_vc as u32;
            let v2 = v + base_vc as u32;
            if thickness > 0.0 {
                ng.push_triangle(u, v, v2, fi);
                ng.push_triangle(u, v2, u2, fi);
            } else {
                ng.push_triangle(u, v2, v, fi);
                ng.push_triangle(u, u2, v2, fi);
            }
            fi += 1;
        }
    } else {
        for (fi, &[a, b, c]) in local_tris.iter().enumerate() {
            ng.push_triangle(a, b, c, fi as u32);
        }
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    Mesh::from_parts("MaskExtract", ng, None)
}

/// Blender 5 **Mask Slice / Mask Slice & Fill Holes**: removes masked faces from `geom`;
/// if `fill_holes` is true, caps every newly opened boundary loop cleanly!
pub fn mask_slice(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    threshold: f32,
    fill_holes: bool,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: if fill_holes { "Mask Slice & Fill Holes" } else { "Mask Slice" },
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }

    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let mut kept_tris = Vec::new();
    let mut from = Vec::new();
    let mut carry = Carry::new(geom, topo.as_ref(), attrs);
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let avg = mask.map_or(0.0, |ms| {
            (ms.get(a).copied().unwrap_or(0.0)
                + ms.get(b).copied().unwrap_or(0.0)
                + ms.get(c).copied().unwrap_or(0.0))
                / 3.0
        });
        if avg < threshold {
            kept_tris.push([a as u32, b as u32, c as u32]);
            from.push(geom.tri_to_face.get(t).copied().unwrap_or(t as u32));
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut ng = GeometryStore::with_capacity(geom.vertex_count(), kept_tris.len() + 64);
    let mut new_tris = Vec::with_capacity(kept_tris.len());
    let mut kept = Vec::new();
    for tri in kept_tris {
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let old = tri[k];
            let nv = *remap.entry(old).or_insert_with(|| {
                kept.push(old);
                ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]])
            });
            nt[k] = nv;
        }
        new_tris.push(nt);
    }

    let mut fi = 0u32;
    for &[a, b, c] in &new_tris {
        ng.push_triangle(a, b, c, fi);
        fi += 1;
    }

    carry.keep_verts(&kept);

    if fill_holes && !new_tris.is_empty() {
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in &new_tris {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let mut next_map: HashMap<u32, (u32, u32)> = HashMap::new();
        for (&[a, b, c], &f) in new_tris.iter().zip(&from) {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                    // Reversed half-edge `(v -> u)` closes the hole with outward winding!
                    next_map.insert(v, (u, f));
                }
            }
        }
        let mut visited: HashSet<u32> = HashSet::new();
        let keys: Vec<u32> = next_map.keys().copied().collect();
        for start in keys {
            if visited.contains(&start) {
                continue;
            }
            let mut loop_vs = Vec::new();
            let mut cur = start;
            while !visited.contains(&cur) {
                visited.insert(cur);
                loop_vs.push(cur);
                if let Some(&(nx, _)) = next_map.get(&cur) {
                    cur = nx;
                    if cur == start {
                        break;
                    }
                } else {
                    break;
                }
            }
            if loop_vs.len() >= 3 {
                let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
                for &v in &loop_vs {
                    cx += ng.px[v as usize];
                    cy += ng.py[v as usize];
                    cz += ng.pz[v as usize];
                }
                let inv = 1.0 / loop_vs.len() as f32;
                let center_v = ng.push_vertex([cx * inv, cy * inv, cz * inv]);
                carry.vert_amid(center_v, &loop_vs);
                for i in 0..loop_vs.len() {
                    let a = loop_vs[i];
                    let b = loop_vs[(i + 1) % loop_vs.len()];
                    ng.push_triangle(a, b, center_v, fi);
                    from.push(next_map.get(&a).map_or(NONE, |&(_, f)| f));
                    fi += 1;
                }
            }
        }
    }

    ng.recompute_normals_full();
    ng.recompute_aabb();
    let vc = ng.vertex_count();
    let tc = ng.tri_count();
    carry.faces_from(from);
    carry.finish_triangles(&ng, topo, attrs);
    *geom = ng;
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    EditResult {
        vert_count: vc as u32,
        edge_count: (tc * 3 / 2) as u32,
        face_count: tc as u32,
        tri_count: tc as u32,
    }
}

/// Blender 5 **Line Project**: projects every unmasked vertex on the positive side of plane `(plane_origin, plane_normal)`
/// flat onto the plane in parallel!
pub fn sculpt_line_project(
    geom: &mut GeometryStore,
    pbvh: &mut Pbvh,
    attrs: &AttributeStore,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    let len = (plane_normal[0] * plane_normal[0] + plane_normal[1] * plane_normal[1] + plane_normal[2] * plane_normal[2]).sqrt();
    if len < 1e-12 {
        return 0;
    }
    let n = [plane_normal[0] / len, plane_normal[1] / len, plane_normal[2] / len];

    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Line Project",
            geom: geom.clone(),
            topo: None,
            attrs: attrs.clone(),
        });
    }

    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let mut moved = 0u32;
    for v in 0..vc {
        if attrs.vert_hide.get(v) {
            continue;
        }
        let unmasked = (1.0 - mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0))).clamp(0.0, 1.0);
        if unmasked <= 1e-6 {
            continue;
        }
        let dist = (geom.px[v] - plane_origin[0]) * n[0]
            + (geom.py[v] - plane_origin[1]) * n[1]
            + (geom.pz[v] - plane_origin[2]) * n[2];
        if dist > 0.0 {
            let d = dist * unmasked;
            geom.px[v] -= n[0] * d;
            geom.py[v] -= n[1] * d;
            geom.pz[v] -= n[2] * d;
            moved += 1;
        }
    }
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    moved
}

/// Blender 5 **Dyntopo Detail Flood Fill**: uniformly refines long edges & collapses short edges across the
/// whole mesh until the mesh converges to `target_edge_length` (up to `max_passes` passes).
pub fn dyntopo_detail_flood_fill(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    target_edge_length: f32,
    max_passes: u32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Dyntopo Detail Flood Fill",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }
    let aabb = geom.recompute_aabb();
    let center = aabb.center();
    let ext = aabb.extent();
    let big_radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt() + 1.0;
    let passes = max_passes.clamp(1, 6);
    for _ in 0..passes {
        let before = geom.tri_count();
        remesh::dyntopo_refine_in_sphere(geom, topo, attrs, pbvh, dirty, center, big_radius, target_edge_length);
        if geom.tri_count() == before {
            break;
        }
    }
    EditResult {
        vert_count: geom.vertex_count() as u32,
        edge_count: topo.as_ref().map_or((geom.tri_count() * 3 / 2) as u32, |t| t.live_edge_count() as u32),
        face_count: topo.as_ref().map_or(geom.tri_count() as u32, |t| t.live_face_count() as u32),
        tri_count: geom.tri_count() as u32,
    }
}

fn symmetry_sign_list(sym: SymmetryFlags) -> Vec<[f32; 3]> {
    let xs: &[f32] = if (sym.0 & SymmetryFlags::X.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let ys: &[f32] = if (sym.0 & SymmetryFlags::Y.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let zs: &[f32] = if (sym.0 & SymmetryFlags::Z.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let mut out = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &x in xs {
        for &y in ys {
            for &z in zs {
                out.push([x, y, z]);
            }
        }
    }
    out
}

/// Generates a built-in procedural 3D tangent-space VDM stamp (`0=Horn`, `1=Ear`, `2=Scale`, `3=Rivet`).
pub fn vdm_preset(preset_id: u32, size: u32) -> VdmStamp {
    let n = size.clamp(16, 128) as usize;
    let mut vecs = vec![[0.0f32; 3]; n * n];
    for y in 0..n {
        let v = (y as f32 / (n - 1) as f32) * 2.0 - 1.0;
        for x in 0..n {
            let u = (x as f32 / (n - 1) as f32) * 2.0 - 1.0;
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let r = r2.sqrt();
            let env = (1.0 - r2) * (1.0 - r2);
            vecs[y * n + x] = match preset_id {
                // 0: Curved overhanging horn (strong tangential hook along +T + upward normal!)
                0 => {
                    let h = env * 1.1;
                    let overhang = env * (1.0 - r * 0.4) * 0.65;
                    [overhang, v * env * 0.15, h]
                }
                // 1: Organic ear shell (outer raised helix ridge + inner concave cup)
                1 => {
                    let ring = (-(r - 0.55).powi(2) * 18.0).exp() * (0.5 + 0.5 * u).clamp(0.15, 1.0);
                    let cup = (-(r * r) * 8.0).exp() * -0.45;
                    [u * ring * 0.35, v * ring * 0.25, (ring * 0.85 + cup) * env]
                }
                // 2: Overlapping armor/reptile scale (lifted overhanging front lip)
                2 => {
                    let lip = ((v + 0.35).clamp(0.0, 1.0)) * env;
                    [0.0, lip * 0.55, lip * 0.8]
                }
                // 3: Hard-surface raised rivet with recessed collar groove
                _ => {
                    let dome = if r < 0.55 { (1.0 - (r / 0.55).powi(2)).sqrt() * 0.75 } else { 0.0 };
                    let groove = (-(r - 0.68).powi(2) * 65.0).exp() * -0.35;
                    [u * groove * 0.2, v * groove * 0.2, (dome + groove) * (1.0 - r2).clamp(0.0, 1.0)]
                }
            };
        }
    }
    VdmStamp::new(n as u32, n as u32, vecs)
}

/// Generates a built-in procedural 2D Stencil / Rake / Tiled alpha stamp (`0=RakeLines`, `1=Scales`, `2=Pores`, `3=BrickTile`).
pub fn alpha_stamp_preset(
    preset_id: u32,
    size: u32,
    mapping: TextureMappingMode,
    angle: f32,
    scale: f32,
) -> BrushTextureStamp {
    let n = size.clamp(16, 128) as usize;
    let mut data = vec![0.0f32; n * n];
    for y in 0..n {
        let vf = y as f32 / (n - 1) as f32;
        let v = vf * 2.0 - 1.0;
        for x in 0..n {
            let uf = x as f32 / (n - 1) as f32;
            let u = uf * 2.0 - 1.0;
            let r2 = u * u + v * v;
            let mask = if mapping == TextureMappingMode::Tiled { 1.0 } else { (1.0 - r2).clamp(0.0, 1.0) };
            let val = match preset_id {
                // 0: Parallel claw / chisel rake grooves perpendicular to stroke direction
                0 => (0.5 + 0.5 * (vf * std::f32::consts::TAU * 5.0).sin()) * mask,
                // 1: Diamond / reptile scales
                1 => {
                    let sx = (uf * 4.0).fract() - 0.5;
                    let sy = (vf * 4.0 + if ((uf * 4.0).floor() as i32) % 2 == 0 { 0.0 } else { 0.5 }).fract() - 0.5;
                    (1.0 - (sx.abs() + sy.abs()) * 2.0).clamp(0.0, 1.0) * mask
                }
                // 2: Organic skin pores (multi-frequency cellular dots)
                2 => {
                    let gx = (uf * 7.0).sin() * (vf * 7.0).cos();
                    let gy = ((uf + vf) * 11.0).sin() * ((uf - vf) * 11.0).cos();
                    ((gx * gy).abs() * 1.4).clamp(0.0, 1.0) * mask
                }
                // 3: Beveled brick / tile relief
                _ => {
                    let row = (vf * 4.0).floor() as i32;
                    let bx = (uf * 3.0 + if row % 2 == 0 { 0.0 } else { 0.5 }).fract();
                    let by = (vf * 4.0).fract();
                    let edge = bx.min(1.0 - bx).min(by.min(1.0 - by));
                    (edge * 8.0).clamp(0.0, 1.0) * mask
                }
            };
            data[y * n + x] = val;
        }
    }
    let s = scale.clamp(0.2, 8.0);
    BrushTextureStamp {
        width: n as u32,
        height: n as u32,
        data,
        mapping,
        angle,
        scale: [s, s],
        offset: [0.0, 0.0],
        mid_level: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_sculpt_grid;

    #[test]
    fn vdm_horn_creates_tangential_overhang_and_rake_stencil_carves_grooves() {
        let mut grid = make_sculpt_grid(4.0, 4.0, 24, 24);
        grid.ensure_pbvh(false);
        let before_x = grid.geom.px.clone();
        let before_y = grid.geom.py.clone();
        let vdm = vdm_preset(0, 32);
        let params = BrushParams {
            radius: 1.0,
            strength: 0.8,
            falloff: FalloffCurve::Smooth,
            ..BrushParams::default()
        };
        let r_vdm = grid.sculpt_dab_vdm([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], params, &vdm);
        assert!(r_vdm.modified_vertices > 20);
        let max_dx = (0..grid.geom.vertex_count())
            .map(|i| (grid.geom.px[i] - before_x[i]).abs())
            .fold(0.0f32, f32::max);
        let max_dy = (0..grid.geom.vertex_count())
            .map(|i| (grid.geom.py[i] - before_y[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_dx > 0.05 && max_dy > 0.1, "VDM horn must displace both tangentially ({max_dx}) and normally ({max_dy})");

        let mut grid2 = make_sculpt_grid(4.0, 4.0, 24, 24);
        grid2.ensure_pbvh(false);
        let stamp = alpha_stamp_preset(0, 32, TextureMappingMode::Rake, 0.0, 1.0);
        let r_tex = grid2.sculpt_dab_textured([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], params, &stamp);
        assert!(r_tex.modified_vertices > 20);
    }
}
