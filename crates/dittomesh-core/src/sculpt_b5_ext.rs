//! Full Blender 5.3+ Sculpt Mode Completion (`sculpt_b5_ext.rs`):
//! - 2D Alpha / Heightmap Stamps (`BrushTextureStamp`: AreaPlane, ViewPlane, Tiled, Stencil, Rake)
//! - 3D VDM (Vector Displacement Map) Tangent-Space Stamps (`VdmStamp`)
//! - Sculpt Pivot & Masked Transform Tools (`SculptPivotMode`, `compute_sculpt_pivot`, `sculpt_transform`)
//! - Mask Extract (solidified new mesh from masked region), Mask Slice & Mask Slice + Fill Holes
//! - Line Project (projects unmasked vertices onto a drawn half-space plane)
//! - Dyntopo Detail Flood Fill (uniformly subdivides & collapses entire unmasked mesh to target edge length).

use std::sync::atomic::{AtomicU32, Ordering};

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
                let ru = u * self.scale[0] + self.offset[0];
                let rv = v * self.scale[1] + self.offset[1];
                (ru - ru.floor(), rv - rv.floor())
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
    let half_inv_r = 0.5 * inv_r;
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    let base_disp = sign * params.strength * r;
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).filter(|m| m.len() >= vc);
    let hidden = &attrs.vert_hide;
    let has_hidden = !hidden.is_empty();
    let sw = stamp.width as usize;
    let sh = stamp.height as usize;
    let stamp_valid = sw > 0 && sh > 0 && stamp.data.len() >= sw.saturating_mul(sh);
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);
    let max_xf = max_x as f32;
    let max_yf = max_y as f32;
    let is_tiled = stamp.mapping == TextureMappingMode::Tiled;
    let s_scale = stamp.scale;
    let s_offset = stamp.offset;
    let s_mid = stamp.mid_level;
    let s_data = stamp.data.as_slice();

    let (sym_buf, sym_len) = symmetry_sign_list(params.symmetry);
    let mut hits = Vec::new();
    let mut leaf_results: Vec<(u32, crate::geometry::Aabb)> = Vec::new();
    let mut dirty_ranges = Vec::new();
    let mut dirty_boundary_verts = Vec::new();
    let mut refit_leaf_ids = Vec::new();
    let mut total_mod = 0u32;
    let mut total_leaves = 0u32;
    let flags = DirtyFlags::POSITIONS
        .union(DirtyFlags::NORMALS)
        .union(DirtyFlags::RENDER_PACKED);

    for &sym in &sym_buf[..sym_len] {
        let sc = [center[0] * sym[0], center[1] * sym[1], center[2] * sym[2]];
        let sn = [normal[0] * sym[0], normal[1] * sym[1], normal[2] * sym[2]];
        let sd = [stroke_dir[0] * sym[0], stroke_dir[1] * sym[1], stroke_dir[2] * sym[2]];
        let (t_axis, mut b_axis, n_axis) = ortho_tangent_frame(sn, sd, stamp.angle);
        if sym[0] * sym[1] * sym[2] < 0.0 {
            b_axis = [-b_axis[0], -b_axis[1], -b_axis[2]];
        }
        let t_uv = [t_axis[0] * half_inv_r, t_axis[1] * half_inv_r, t_axis[2] * half_inv_r];
        let b_uv = [b_axis[0] * half_inv_r, b_axis[1] * half_inv_r, b_axis[2] * half_inv_r];

        hits.clear();
        pbvh.query_sphere(sc, r, &mut hits);
        total_leaves += hits.len() as u32;
        if hits.is_empty() {
            continue;
        }

        leaf_results.clear();
        leaf_results.resize(hits.len(), (0, crate::geometry::Aabb::EMPTY));
        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        let res_p = leaf_results.as_mut_ptr() as usize;
        let leaves_ref = &pbvh.leaves;
        let hits_ref = &hits;

        parallel_for(hits.len(), 2, |beg, end| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let res_out = res_p as *mut (u32, crate::geometry::Aabb);
            for li_pos in beg..end {
                let leaf_idx = hits_ref[li_pos];
                let leaf = leaves_ref[leaf_idx as usize];
                let s = leaf.vert_start as usize;
                let e = s.saturating_add(leaf.vert_count as usize);
                if e > vc {
                    continue;
                }
                let mut leaf_mod = 0u32;
                let mut bb = crate::geometry::Aabb::EMPTY;
                for v in s..e {
                    let vx = *px.add(v);
                    let vy = *py.add(v);
                    let vz = *pz.add(v);
                    if has_hidden && hidden.get(v) {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let dx = vx - sc[0];
                    let dy = vy - sc[1];
                    let dz = vz - sc[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 >= r2 {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let unmasked = match mask {
                        Some(ms) => (1.0 - ms[v]).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    if unmasked <= 1e-6 {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let u = 0.5 + dx * t_uv[0] + dy * t_uv[1] + dz * t_uv[2];
                    let vv = 0.5 + dx * b_uv[0] + dy * b_uv[1] + dz * b_uv[2];
                    let tex = if !stamp_valid || !u.is_finite() || !vv.is_finite() {
                        1.0
                    } else if is_tiled {
                        let ru = u * s_scale[0] + s_offset[0];
                        let rv = vv * s_scale[1] + s_offset[1];
                        let fx = (ru - ru.floor()) * max_xf;
                        let fy = (rv - rv.floor()) * max_yf;
                        let x0 = (fx as usize).min(max_x);
                        let y0 = (fy as usize).min(max_y);
                        let x1 = (x0 + 1).min(max_x);
                        let y1 = (y0 + 1).min(max_y);
                        let tx = fx - x0 as f32;
                        let ty = fy - y0 as f32;
                        let r0 = y0 * sw;
                        let r1 = y1 * sw;
                        let c0 = s_data[r0 + x0] + (s_data[r0 + x1] - s_data[r0 + x0]) * tx;
                        let c1 = s_data[r1 + x0] + (s_data[r1 + x1] - s_data[r1 + x0]) * tx;
                        (c0 + (c1 - c0) * ty) - s_mid
                    } else {
                        let tu = (u - 0.5) * s_scale[0] + 0.5 + s_offset[0];
                        let tv = (vv - 0.5) * s_scale[1] + 0.5 + s_offset[1];
                        if !(0.0..=1.0).contains(&tu) || !(0.0..=1.0).contains(&tv) {
                            0.0
                        } else {
                            let fx = tu * max_xf;
                            let fy = tv * max_yf;
                            let x0 = (fx as usize).min(max_x);
                            let y0 = (fy as usize).min(max_y);
                            let x1 = (x0 + 1).min(max_x);
                            let y1 = (y0 + 1).min(max_y);
                            let tx = fx - x0 as f32;
                            let ty = fy - y0 as f32;
                            let r0 = y0 * sw;
                            let r1 = y1 * sw;
                            let c0 = s_data[r0 + x0] + (s_data[r0 + x1] - s_data[r0 + x0]) * tx;
                            let c1 = s_data[r1 + x0] + (s_data[r1 + x1] - s_data[r1 + x0]) * tx;
                            (c0 + (c1 - c0) * ty) - s_mid
                        }
                    };
                    if tex.abs() <= 1e-7 {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let fall = eval_falloff(params.falloff, d2.sqrt() * inv_r);
                    let disp = base_disp * fall * unmasked * tex;
                    let nx = vx + n_axis[0] * disp;
                    let ny = vy + n_axis[1] * disp;
                    let nz = vz + n_axis[2] * disp;
                    *px.add(v) = nx;
                    *py.add(v) = ny;
                    *pz.add(v) = nz;
                    bb.expand_point([nx, ny, nz]);
                    leaf_mod += 1;
                }
                *res_out.add(li_pos) = (leaf_mod, bb);
            }
        });

        for (&leaf_idx, &(leaf_mod, mut bb)) in hits.iter().zip(&leaf_results) {
            if leaf_mod > 0 {
                let leaf = pbvh.leaves[leaf_idx as usize];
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
    let half_inv_r = 0.5 * inv_r;
    let sign = if params.invert != 0 { -1.0 } else { 1.0 };
    let base_w = sign * params.strength * r;
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).filter(|m| m.len() >= vc);
    let hidden = &attrs.vert_hide;
    let has_hidden = !hidden.is_empty();
    let vw = vdm.width as usize;
    let vh = vdm.height as usize;
    if vw == 0 || vh == 0 || vdm.vectors.len() < vw.saturating_mul(vh) {
        return DabResult::default();
    }
    let max_x = vw - 1;
    let max_y = vh - 1;
    let max_xf = max_x as f32;
    let max_yf = max_y as f32;
    let vecs = vdm.vectors.as_slice();
    let (sym_buf, sym_len) = symmetry_sign_list(params.symmetry);
    let mut hits = Vec::new();
    let mut leaf_results: Vec<(u32, crate::geometry::Aabb)> = Vec::new();
    let mut dirty_ranges = Vec::new();
    let mut dirty_boundary_verts = Vec::new();
    let mut refit_leaf_ids = Vec::new();
    let mut total_mod = 0u32;
    let mut total_leaves = 0u32;
    let flags = DirtyFlags::POSITIONS
        .union(DirtyFlags::NORMALS)
        .union(DirtyFlags::RENDER_PACKED);

    for &sym in &sym_buf[..sym_len] {
        let sc = [center[0] * sym[0], center[1] * sym[1], center[2] * sym[2]];
        let sn = [normal[0] * sym[0], normal[1] * sym[1], normal[2] * sym[2]];
        let sd = [stroke_dir[0] * sym[0], stroke_dir[1] * sym[1], stroke_dir[2] * sym[2]];
        let (t_axis, mut b_axis, n_axis) = ortho_tangent_frame(sn, sd, vdm.angle);
        if sym[0] * sym[1] * sym[2] < 0.0 {
            b_axis = [-b_axis[0], -b_axis[1], -b_axis[2]];
        }
        let t_uv = [t_axis[0] * half_inv_r, t_axis[1] * half_inv_r, t_axis[2] * half_inv_r];
        let b_uv = [b_axis[0] * half_inv_r, b_axis[1] * half_inv_r, b_axis[2] * half_inv_r];

        hits.clear();
        pbvh.query_sphere(sc, r, &mut hits);
        total_leaves += hits.len() as u32;
        if hits.is_empty() {
            continue;
        }

        leaf_results.clear();
        leaf_results.resize(hits.len(), (0, crate::geometry::Aabb::EMPTY));
        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        let res_p = leaf_results.as_mut_ptr() as usize;
        let leaves_ref = &pbvh.leaves;
        let hits_ref = &hits;

        parallel_for(hits.len(), 2, |beg, end| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let res_out = res_p as *mut (u32, crate::geometry::Aabb);
            for li_pos in beg..end {
                let leaf_idx = hits_ref[li_pos];
                let leaf = leaves_ref[leaf_idx as usize];
                let s = leaf.vert_start as usize;
                let e = s.saturating_add(leaf.vert_count as usize);
                if e > vc {
                    continue;
                }
                let mut leaf_mod = 0u32;
                let mut bb = crate::geometry::Aabb::EMPTY;
                for v in s..e {
                    let vx = *px.add(v);
                    let vy = *py.add(v);
                    let vz = *pz.add(v);
                    if has_hidden && hidden.get(v) {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let dx = vx - sc[0];
                    let dy = vy - sc[1];
                    let dz = vz - sc[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 >= r2 {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let unmasked = match mask {
                        Some(ms) => (1.0 - ms[v]).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    if unmasked <= 1e-6 {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let u = 0.5 + dx * t_uv[0] + dy * t_uv[1] + dz * t_uv[2];
                    let vv = 0.5 + dx * b_uv[0] + dy * b_uv[1] + dz * b_uv[2];
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&vv) {
                        bb.expand_point([vx, vy, vz]);
                        continue;
                    }
                    let fx = u * max_xf;
                    let fy = vv * max_yf;
                    let x0 = (fx as usize).min(max_x);
                    let y0 = (fy as usize).min(max_y);
                    let x1 = (x0 + 1).min(max_x);
                    let y1 = (y0 + 1).min(max_y);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let r0 = y0 * vw;
                    let r1 = y1 * vw;
                    let c00 = vecs[r0 + x0];
                    let c10 = vecs[r0 + x1];
                    let c01 = vecs[r1 + x0];
                    let c11 = vecs[r1 + x1];
                    let dv0 = (c00[0] + (c10[0] - c00[0]) * tx) + ((c01[0] + (c11[0] - c01[0]) * tx) - (c00[0] + (c10[0] - c00[0]) * tx)) * ty;
                    let dv1 = (c00[1] + (c10[1] - c00[1]) * tx) + ((c01[1] + (c11[1] - c01[1]) * tx) - (c00[1] + (c10[1] - c00[1]) * tx)) * ty;
                    let dv2 = (c00[2] + (c10[2] - c00[2]) * tx) + ((c01[2] + (c11[2] - c01[2]) * tx) - (c00[2] + (c10[2] - c00[2]) * tx)) * ty;
                    let fall = eval_falloff(params.falloff, d2.sqrt() * inv_r);
                    let w = base_w * fall * unmasked;
                    let nx = vx + (t_axis[0] * dv0 + b_axis[0] * dv1 + n_axis[0] * dv2) * w;
                    let ny = vy + (t_axis[1] * dv0 + b_axis[1] * dv1 + n_axis[1] * dv2) * w;
                    let nz = vz + (t_axis[2] * dv0 + b_axis[2] * dv1 + n_axis[2] * dv2) * w;
                    *px.add(v) = nx;
                    *py.add(v) = ny;
                    *pz.add(v) = nz;
                    bb.expand_point([nx, ny, nz]);
                    leaf_mod += 1;
                }
                *res_out.add(li_pos) = (leaf_mod, bb);
            }
        });

        for (&leaf_idx, &(leaf_mod, mut bb)) in hits.iter().zip(&leaf_results) {
            if leaf_mod > 0 {
                let leaf = pbvh.leaves[leaf_idx as usize];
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
            if vc >= 16_384 {
                const BLOCK: usize = 8192;
                let nb = vc.div_ceil(BLOCK);
                let mut partials = vec![(0.0f64, 0.0f64, 0.0f64, 0u64); nb];
                let pp = partials.as_mut_ptr() as usize;
                let hide = &attrs.vert_hide;
                parallel_for(nb, 1, |bb, be| unsafe {
                    let dst = pp as *mut (f64, f64, f64, u64);
                    for b in bb..be {
                        let s = b * BLOCK;
                        let e = (s + BLOCK).min(vc);
                        let (mut lsx, mut lsy, mut lsz, mut lcnt) = (0.0f64, 0.0f64, 0.0f64, 0u64);
                        for v in s..e {
                            if hide.get(v) {
                                continue;
                            }
                            let m = mask.map_or(0.0, |ms| ms.get(v).copied().unwrap_or(0.0));
                            if m < 0.5 {
                                lsx += geom.px[v] as f64;
                                lsy += geom.py[v] as f64;
                                lsz += geom.pz[v] as f64;
                                lcnt += 1;
                            }
                        }
                        *dst.add(b) = (lsx, lsy, lsz, lcnt);
                    }
                });
                for (lsx, lsy, lsz, lcnt) in partials {
                    sx += lsx;
                    sy += lsy;
                    sz += lsz;
                    cnt += lcnt;
                }
            } else {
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
            }
            if cnt == 0 { [0.0; 3] } else { [(sx / cnt as f64) as f32, (sy / cnt as f64) as f32, (sz / cnt as f64) as f32] }
        }
        SculptPivotMode::MaskBorder => {
            let (mut sx, mut sy, mut sz, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0u64);
            let tc = geom.tri_count();
            if let Some(ms) = mask {
                if tc >= 16_384 {
                    const BLOCK: usize = 8192;
                    let nb = tc.div_ceil(BLOCK);
                    let mut partials = vec![(0.0f64, 0.0f64, 0.0f64, 0u64); nb];
                    let pp = partials.as_mut_ptr() as usize;
                    parallel_for(nb, 1, |bb, be| unsafe {
                        let dst = pp as *mut (f64, f64, f64, u64);
                        for b in bb..be {
                            let s = b * BLOCK;
                            let e = (s + BLOCK).min(tc);
                            let (mut lsx, mut lsy, mut lsz, mut lcnt) = (0.0f64, 0.0f64, 0.0f64, 0u64);
                            for t in s..e {
                                let tb = t * 3;
                                let vs = [
                                    geom.tri_indices[tb] as usize,
                                    geom.tri_indices[tb + 1] as usize,
                                    geom.tri_indices[tb + 2] as usize,
                                ];
                                let mut any_m = false;
                                let mut any_u = false;
                                for &v in &vs {
                                    let m = ms.get(v).copied().unwrap_or(0.0);
                                    if m >= 0.5 { any_m = true; } else { any_u = true; }
                                }
                                if any_m && any_u {
                                    for &v in &vs {
                                        lsx += geom.px[v] as f64;
                                        lsy += geom.py[v] as f64;
                                        lsz += geom.pz[v] as f64;
                                        lcnt += 1;
                                    }
                                }
                            }
                            *dst.add(b) = (lsx, lsy, lsz, lcnt);
                        }
                    });
                    for (lsx, lsy, lsz, lcnt) in partials {
                        sx += lsx;
                        sy += lsy;
                        sz += lsz;
                        cnt += lcnt;
                    }
                } else {
                    for t in 0..tc {
                        let tb = t * 3;
                        let vs = [
                            geom.tri_indices[tb] as usize,
                            geom.tri_indices[tb + 1] as usize,
                            geom.tri_indices[tb + 2] as usize,
                        ];
                        let mut any_m = false;
                        let mut any_u = false;
                        for &v in &vs {
                            let m = ms.get(v).copied().unwrap_or(0.0);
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
        u.push(UndoEntry::snapshot("Sculpt Transform", geom, None, attrs));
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
/// Marks each directed triangle half-edge `t * 3 + k` with `1` iff its undirected edge `(u, v)`
/// occurs exactly once across `tris`, using O(V + T) lower-vertex bucketing (zero hash maps).
fn mark_boundary_tri_edges(vc: usize, tris: &[[u32; 3]]) -> Vec<u8> {
    let total = tris.len() * 3;
    if total == 0 || vc == 0 {
        return Vec::new();
    }
    let mut offsets = vec![0u32; vc + 1];
    for &[a, b, c] in tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let lo = u.min(v) as usize;
            offsets[lo + 1] += 1;
        }
    }
    for i in 1..=vc {
        offsets[i] += offsets[i - 1];
    }
    let mut cur = offsets[..vc].to_vec();
    let mut entries: Vec<(u32, u32)> = Vec::with_capacity(total);
    // Every slot `0..total` is written once in the loop below.
    let entries_ptr = entries.as_mut_ptr();
    for (t, &[a, b, c]) in tris.iter().enumerate() {
        let base = (t * 3) as u32;
        for (k, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
            let p = cur[lo] as usize;
            cur[lo] = (p + 1) as u32;
            unsafe {
                entries_ptr.add(p).write((hi, base + k as u32));
            }
        }
    }
    unsafe {
        entries.set_len(total);
    }

    let mut is_bnd = vec![0u8; total];
    let mark_bucket = |slice: &mut [(u32, u32)], out: *mut u8| unsafe {
        if slice.len() == 1 {
            *out.add(slice[0].1 as usize) = 1;
            return;
        }
        if slice.is_empty() {
            return;
        }
        slice.sort_unstable_by_key(|&(hi, _)| hi);
        let mut i = 0usize;
        while i < slice.len() {
            let hi = slice[i].0;
            let mut j = i + 1;
            while j < slice.len() && slice[j].0 == hi {
                j += 1;
            }
            if j - i == 1 {
                *out.add(slice[i].1 as usize) = 1;
            }
            i = j;
        }
    };

    if vc >= 4096 {
        let entries_p = entries.as_mut_ptr() as usize;
        let bnd_p = is_bnd.as_mut_ptr() as usize;
        let offs_ref = &offsets;
        parallel_for(vc, 512, |vs, ve| unsafe {
            let ep = entries_p as *mut (u32, u32);
            let bp = bnd_p as *mut u8;
            for lo in vs..ve {
                let s = offs_ref[lo] as usize;
                let e = offs_ref[lo + 1] as usize;
                if s < e {
                    let slice = std::slice::from_raw_parts_mut(ep.add(s), e - s);
                    mark_bucket(slice, bp);
                }
            }
        });
    } else {
        let bp = is_bnd.as_mut_ptr();
        for lo in 0..vc {
            let s = offsets[lo] as usize;
            let e = offsets[lo + 1] as usize;
            if s < e {
                mark_bucket(&mut entries[s..e], bp);
            }
        }
    }
    is_bnd
}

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

    let mut remap = vec![NONE; geom.vertex_count()];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut local_tris = Vec::with_capacity(kept_tris.len());
    for tri in kept_tris {
        let mut out_t = [0u32; 3];
        for k in 0..3 {
            let old = tri[k] as usize;
            let mut nv = remap[old];
            if nv == NONE {
                nv = positions.len() as u32;
                remap[old] = nv;
                positions.push([geom.px[old], geom.py[old], geom.pz[old]]);
                normals.push([geom.nx[old], geom.ny[old], geom.nz[old]]);
            }
            out_t[k] = nv;
        }
        local_tris.push(out_t);
    }

    let base_vc = positions.len();
    // Find directed boundary edges of extracted sheet in O(V + T) without hashing.
    let is_bnd = mark_boundary_tri_edges(base_vc, &local_tris);
    let mut boundary_edges = Vec::new();
    for (t, &[a, b, c]) in local_tris.iter().enumerate() {
        let tb = t * 3;
        for (k, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            if is_bnd[tb + k] != 0 {
                boundary_edges.push((u, v));
            }
        }
    }

    // Optional boundary smoothing (flat CSR over boundary vertices only, zero per-vertex Vec allocs).
    if smooth_boundary_iters > 0 && !boundary_edges.is_empty() {
        let mut bnd_deg = vec![0u32; base_vc];
        for &(u, v) in &boundary_edges {
            bnd_deg[u as usize] += 1;
            bnd_deg[v as usize] += 1;
        }
        let mut vert_to_bnd = vec![NONE; base_vc];
        let mut bnd_verts = Vec::new();
        let mut bnd_offsets = vec![0u32];
        for (v, &d) in bnd_deg.iter().enumerate() {
            if d > 0 {
                vert_to_bnd[v] = bnd_verts.len() as u32;
                bnd_verts.push(v as u32);
                bnd_offsets.push(*bnd_offsets.last().unwrap() + d);
            }
        }
        let total_nbrs = *bnd_offsets.last().unwrap() as usize;
        let mut bnd_cur = bnd_offsets[..bnd_verts.len()].to_vec();
        let mut bnd_nbrs = vec![0u32; total_nbrs];
        for &(u, v) in &boundary_edges {
            let bu = vert_to_bnd[u as usize] as usize;
            let pu = bnd_cur[bu] as usize;
            bnd_cur[bu] = (pu + 1) as u32;
            bnd_nbrs[pu] = v;

            let bv = vert_to_bnd[v as usize] as usize;
            let pv = bnd_cur[bv] as usize;
            bnd_cur[bv] = (pv + 1) as u32;
            bnd_nbrs[pv] = u;
        }

        let mut next_pos: Vec<[f32; 3]> = vec![[0.0; 3]; bnd_verts.len()];
        for _ in 0..smooth_boundary_iters {
            for (idx, &v) in bnd_verts.iter().enumerate() {
                let nbrs = &bnd_nbrs[bnd_offsets[idx] as usize..bnd_offsets[idx + 1] as usize];
                let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                for &nb in nbrs {
                    let p = positions[nb as usize];
                    sx += p[0];
                    sy += p[1];
                    sz += p[2];
                }
                let inv = 1.0 / nbrs.len() as f32;
                let p = positions[v as usize];
                next_pos[idx] = [
                    p[0] + (sx * inv - p[0]) * 0.4,
                    p[1] + (sy * inv - p[1]) * 0.4,
                    p[2] + (sz * inv - p[2]) * 0.4,
                ];
            }
            for (idx, &v) in bnd_verts.iter().enumerate() {
                positions[v as usize] = next_pos[idx];
            }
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
    let mask = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let tc_before = geom.tri_count();
    let mut kept_tris = Vec::with_capacity(tc_before);
    let mut from = Vec::with_capacity(tc_before);
    for t in 0..tc_before {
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
    if kept_tris.len() == tc_before {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or((tc_before * 3 / 2) as u32, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(tc_before as u32, |t| t.live_face_count() as u32),
            tri_count: tc_before as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot(if fill_holes { "Mask Slice & Fill Holes" } else { "Mask Slice" }, geom, topo.as_ref(), attrs));
    }
    let mut carry = Carry::new(geom, topo.as_ref(), attrs);

    let mut remap = vec![NONE; geom.vertex_count()];
    let mut ng = GeometryStore::with_capacity(geom.vertex_count(), kept_tris.len() + 64);
    let mut new_tris = Vec::with_capacity(kept_tris.len());
    let mut kept = Vec::new();
    for tri in kept_tris {
        let mut nt = [0u32; 3];
        for k in 0..3 {
            let old = tri[k];
            let mut nv = remap[old as usize];
            if nv == NONE {
                kept.push(old);
                nv = ng.push_vertex([geom.px[old as usize], geom.py[old as usize], geom.pz[old as usize]]);
                remap[old as usize] = nv;
            }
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
        let vc_before_fill = ng.vertex_count();
        let is_bnd = mark_boundary_tri_edges(vc_before_fill, &new_tris);
        let mut next_edge = vec![(NONE, NONE); vc_before_fill];
        let mut starts = Vec::new();
        for (t, (&[a, b, c], &f)) in new_tris.iter().zip(&from).enumerate() {
            let tb = t * 3;
            for (k, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
                if is_bnd[tb + k] != 0 {
                    // Reversed half-edge `(v -> u)` closes the hole with outward winding!
                    if next_edge[v as usize].0 == NONE {
                        starts.push(v);
                    }
                    next_edge[v as usize] = (u, f);
                }
            }
        }
        let mut visited = vec![false; vc_before_fill];
        for start in starts {
            if visited[start as usize] {
                continue;
            }
            let mut loop_vs = Vec::new();
            let mut cur = start;
            while !visited[cur as usize] {
                visited[cur as usize] = true;
                loop_vs.push(cur);
                let (nx, _) = next_edge[cur as usize];
                if nx != NONE {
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
                    from.push(next_edge[a as usize].1);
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
        u.push(UndoEntry::snapshot("Line Project", geom, None, attrs));
    }

    let mask_opt = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let mask_ptr = mask_opt.map_or(0usize, |s| s.as_ptr() as usize);
    let mask_len = mask_opt.map_or(0usize, |s| s.len());
    let px_p = geom.px.as_mut_ptr() as usize;
    let py_p = geom.py.as_mut_ptr() as usize;
    let pz_p = geom.pz.as_mut_ptr() as usize;
    let hidden_ref = &attrs.vert_hide;
    let moved = AtomicU32::new(0);

    parallel_for(vc, 4096, |beg, end| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        let mp = mask_ptr as *const f32;
        let mut local_moved = 0u32;
        for v in beg..end {
            if hidden_ref.get(v) {
                continue;
            }
            let m = if mask_ptr != 0 && v < mask_len { *mp.add(v) } else { 0.0 };
            let unmasked = (1.0 - m).clamp(0.0, 1.0);
            if unmasked <= 1e-6 {
                continue;
            }
            let vx = *px.add(v);
            let vy = *py.add(v);
            let vz = *pz.add(v);
            let dist = (vx - plane_origin[0]) * n[0]
                + (vy - plane_origin[1]) * n[1]
                + (vz - plane_origin[2]) * n[2];
            if dist > 0.0 {
                let d = dist * unmasked;
                *px.add(v) = vx - n[0] * d;
                *py.add(v) = vy - n[1] * d;
                *pz.add(v) = vz - n[2] * d;
                local_moved += 1;
            }
        }
        if local_moved > 0 {
            moved.fetch_add(local_moved, Ordering::Relaxed);
        }
    });
    let moved = moved.load(Ordering::Relaxed);
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    moved
}

/// About how many triangles a flood fill may make of a mesh.
const MOST_FLOOD_FILL_TRIANGLES: f32 = 2_000_000.0;

/// The finest edge a flood fill of the mesh goes to. The triangles come out about half as large as even ones
/// with that edge, which the factor of two makes up for.
fn least_flood_fill_edge(geom: &GeometryStore) -> f32 {
    let tc = geom.tri_count();
    let tri_area = |t: usize| -> f64 {
        let tb = t * 3;
        let (a, b, c) = (
            geom.tri_indices[tb] as usize,
            geom.tri_indices[tb + 1] as usize,
            geom.tri_indices[tb + 2] as usize,
        );
        let ux = geom.px[b] - geom.px[a];
        let uy = geom.py[b] - geom.py[a];
        let uz = geom.pz[b] - geom.pz[a];
        let vx = geom.px[c] - geom.px[a];
        let vy = geom.py[c] - geom.py[a];
        let vz = geom.pz[c] - geom.pz[a];
        let cx = uy * vz - uz * vy;
        let cy = uz * vx - ux * vz;
        let cz = ux * vy - uy * vx;
        0.5 * f64::from((cx * cx + cy * cy + cz * cz).sqrt())
    };
    let area: f64 = if tc >= 16_384 {
        const BLOCK: usize = 8192;
        let nb = tc.div_ceil(BLOCK);
        let mut partials = vec![0.0f64; nb];
        let pp = partials.as_mut_ptr() as usize;
        parallel_for(nb, 1, |bb, be| unsafe {
            let dst = pp as *mut f64;
            for b in bb..be {
                let s = b * BLOCK;
                let e = (s + BLOCK).min(tc);
                let mut sum = 0.0f64;
                for t in s..e {
                    sum += tri_area(t);
                }
                *dst.add(b) = sum;
            }
        });
        partials.into_iter().sum()
    } else {
        (0..tc).map(tri_area).sum()
    };
    let even = 3f32.sqrt() / 4.0;
    (2.0 * area as f32 / (even * MOST_FLOOD_FILL_TRIANGLES)).sqrt()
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
        u.push(UndoEntry::snapshot("Dyntopo Detail Flood Fill", geom, topo.as_ref(), attrs));
    }
    let aabb = geom.recompute_aabb();
    let center = aabb.center();
    let ext = aabb.extent();
    let big_radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt() + 1.0;
    let target_edge_length = target_edge_length.max(least_flood_fill_edge(geom));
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

fn symmetry_sign_list(sym: SymmetryFlags) -> ([[f32; 3]; 8], usize) {
    let xs: &[f32] = if (sym.0 & SymmetryFlags::X.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let ys: &[f32] = if (sym.0 & SymmetryFlags::Y.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let zs: &[f32] = if (sym.0 & SymmetryFlags::Z.0) != 0 { &[1.0, -1.0] } else { &[1.0] };
    let mut out = [[1.0f32; 3]; 8];
    let mut len = 0usize;
    for &x in xs {
        for &y in ys {
            for &z in zs {
                out[len] = [x, y, z];
                len += 1;
            }
        }
    }
    (out, len)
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

    #[test]
    fn parallel_textured_vdm_symmetry_and_line_project_multi_chunk() {
        // Dense grid spans many PBVH leaves and multiple parallel_for chunks (>8192 verts).
        let mut grid = make_sculpt_grid(8.0, 8.0, 96, 96);
        assert!(grid.geom.vertex_count() > 8192);
        grid.ensure_pbvh(false);
        let vdm = vdm_preset(0, 32);
        let sym_params = BrushParams {
            radius: 1.5,
            strength: 0.6,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::X,
            ..BrushParams::default()
        };
        let r_vdm = grid.sculpt_dab_vdm([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], sym_params, &vdm);
        assert!(r_vdm.touched_leaves >= 4 && r_vdm.modified_vertices > 200);
        let pos_side_max_y = (0..grid.geom.vertex_count())
            .filter(|&v| grid.geom.px[v] > 0.5)
            .map(|v| grid.geom.py[v])
            .fold(0.0f32, f32::max);
        let neg_side_max_y = (0..grid.geom.vertex_count())
            .filter(|&v| grid.geom.px[v] < -0.5)
            .map(|v| grid.geom.py[v])
            .fold(0.0f32, f32::max);
        assert!(
            (pos_side_max_y - neg_side_max_y).abs() < 1e-3 && pos_side_max_y > 0.1,
            "X-symmetric VDM dab must match on both sides: +{pos_side_max_y} vs -{neg_side_max_y}"
        );

        // Mask one half of the +y displaced vertices and run parallel line_project at y = 0.05.
        let vc = grid.geom.vertex_count();
        let mut mask = vec![0.0f32; vc];
        let mut expected_moved = 0u32;
        for v in 0..vc {
            if grid.geom.px[v] < 0.0 {
                mask[v] = 1.0;
            } else if grid.geom.py[v] > 0.05 {
                expected_moved += 1;
            }
        }
        grid.attrs.columns.insert(
            (AttrDomain::Vertex, semantic::SCULPT_MASK.to_string()),
            crate::attr::AttrColumn::F32(mask),
        );
        let moved = grid.sculpt_line_project([0.0, 0.05, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(moved, expected_moved);
        assert!(moved > 20);
        for v in 0..vc {
            if grid.geom.px[v] >= 0.0 {
                assert!(grid.geom.py[v] <= 0.05 + 1e-4, "unmasked vertex remained above plane: {}", grid.geom.py[v]);
            }
        }
        let masked_neg_max_y = (0..vc)
            .filter(|&v| grid.geom.px[v] < -0.5)
            .map(|v| grid.geom.py[v])
            .fold(0.0f32, f32::max);
        assert!(
            (masked_neg_max_y - neg_side_max_y).abs() < 1e-5,
            "masked side must remain untouched"
        );
    }
}
