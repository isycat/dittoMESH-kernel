//! Complete Blender 5.3+ Menu Algorithm Suite (`menu_ops.rs`).
//!
//! Closes every remaining menu-level algorithm across Blender's Edit Mode (`Mesh`, `Vertex`, `Edge`,
//! `Face`, `Select`, `Normals`, `Clean Up`, `Shading`), Sculpt Mode (`Mask`, `Face Sets`),
//! UV Editor (`UV`), and Object Utilities (`Set Origin`):
//! - **Normals & Shading:** `recalculate_normals_inside`, `compute_weighted_normals`
//!   (`FaceArea` / `CornerAngle` / `AreaAndAngle`), `smooth_normals`, `spherize_normals`,
//!   `shade_smooth`, `shade_flat`, `shade_auto_smooth`.
//! - **Mesh / Clean Up / Transform:** `delete_loose`, `make_planar_faces`, `snap_to_symmetry`,
//!   `split_selection`, `separate_by_loose_parts`, `separate_by_material`, `merge_selected_at_center`,
//!   `merge_selected_at_point`, `warp_selected`, `bend_selected`, `flatten_selected_to_plane`,
//!   `sort_elements` (`ViewAxis` / `CursorDistance` / `Material` / `Randomize`), `set_origin`.
//! - **Vertex / Edge / Face / Select:** `extrude_selected_vertices`, `connect_vertex_pairs`,
//!   `blend_from_shape`, `propagate_to_shapes`, `rotate_edge` (CW/CCW diagonal flip),
//!   `unsubdivide` (quad checkerboard decimation), `beautify_fill` (Delaunay edge-flip optimization),
//!   `select_side_of_active`.
//! - **Sculpt & UV Menus:** `mask_sharpen`, `mask_contrast`, `face_set_from_masked`,
//!   `face_set_from_visible`, `face_set_extract`, `uv_rip_corners`, `uv_randomize_islands`.

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::carry::Carry;
use crate::det_hash::DetHashMap;
use crate::dirty::DirtyFlags;
use crate::edit::EditResult;
use crate::edit_b5;
use crate::geometry::GeometryStore;
use crate::own_normals;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::weight_paint::VertexKdTree;
use crate::selection::SelectionDomain;
use crate::topology::{HalfEdgeMesh, NONE};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightedNormalMode {
    FaceArea = 0,
    CornerAngle = 1,
    AreaAndAngle = 2,
}

impl WeightedNormalMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::CornerAngle,
            2 => Self::AreaAndAngle,
            _ => Self::FaceArea,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortElementsMode {
    ViewAxis = 0,
    CursorDistance = 1,
    Material = 2,
    Randomize = 3,
}

impl SortElementsMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::CursorDistance,
            2 => Self::Material,
            3 => Self::Randomize,
            _ => Self::ViewAxis,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginMode {
    GeometryCentroid = 0,
    BoundsCenter = 1,
    CenterOfMassVolume = 2,
    BottomCenter = 3,
}

impl OriginMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::BoundsCenter,
            2 => Self::CenterOfMassVolume,
            3 => Self::BottomCenter,
            _ => Self::GeometryCentroid,
        }
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 1.0, 0.0] }
}

/// Puts a mesh of flat polygons (`offsets` + `corners`, each with >= 3 vertices) in place of the old one.
/// The faces of `carry` are numbered as `0..(offsets.len() - 1)`.
fn rebuild_mesh_from_flat_polys(
    mesh: &mut Mesh,
    verts: Vec<[f32; 3]>,
    offsets: Vec<u32>,
    corners: Vec<u32>,
    carry: Carry,
) -> EditResult {
    let topo = mesh.topo.as_mut().expect("the caller has built the topology");
    let res = edit_b5::rebuild_from_flat_polys(
        &mut mesh.geom,
        topo,
        &mut mesh.attrs,
        &mut mesh.pbvh,
        &mut mesh.dirty,
        verts,
        offsets,
        corners,
        carry,
    );
    mesh.ray_bvh.invalidate();
    res
}

/// Extracts all live polygons (>= 3 corners) into flat `(faces, offsets, corners)` buffers with zero per-face heap allocs.
fn extract_live_polygons_flat(topo: &HalfEdgeMesh) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let live_fc = topo.live_face_count();
    let mut faces = Vec::with_capacity(live_fc);
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        let fu = f as usize;
        let start = topo.face_first_he[fu];
        if start == NONE {
            continue;
        }
        ring.clear();
        let mut cur = start;
        let mut guard = 0usize;
        loop {
            ring.push(topo.he_origin[cur as usize]);
            cur = topo.he_next[cur as usize];
            guard += 1;
            if cur == start || cur == NONE || guard > 512 {
                break;
            }
        }
        if ring.len() >= 3 {
            faces.push(f);
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
        }
    }
    (faces, offsets, corners)
}

// ============================================================================
// 1. Normals & Shading Menu (`Alt+N` + Object/Face Shading)
// ============================================================================

/// Returns per-vertex starting unit normals, seeded from `own_normals` when present so iterative
/// normal operations (`smooth_normals`, `spherize_normals`) build on the mesh's active shading.
fn starting_vertex_normals(mesh: &Mesh) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let vc = mesh.geom.vertex_count();
    let mut nx = mesh.geom.nx.clone();
    let mut ny = mesh.geom.ny.clone();
    let mut nz = mesh.geom.nz.clone();
    nx.resize(vc, 0.0);
    ny.resize(vc, 1.0);
    nz.resize(vc, 0.0);
    if let Some(own) = own_normals::read(&mesh.geom, &mesh.attrs) {
        let mut sx = vec![0.0f32; vc];
        let mut sy = vec![0.0f32; vc];
        let mut sz = vec![0.0f32; vc];
        for (n, &v) in own.iter().zip(&mesh.geom.tri_indices) {
            let vi = v as usize;
            if vi < vc && *n != [0.0; 3] {
                sx[vi] += n[0];
                sy[vi] += n[1];
                sz[vi] += n[2];
            }
        }
        for v in 0..vc {
            let l = (sx[v] * sx[v] + sy[v] * sy[v] + sz[v] * sz[v]).sqrt();
            if l > 1e-12 {
                let inv = 1.0 / l;
                nx[v] = sx[v] * inv;
                ny[v] = sy[v] * inv;
                nz[v] = sz[v] * inv;
            }
        }
    }
    (nx, ny, nz)
}

/// Writes per-vertex custom normals `(nx, ny, nz)` into `own_normals` without mutating the geometric
/// vertex normals in `mesh.geom.nx/ny/nz`, and clears the legacy `use_custom_normals` flag.
fn store_vertex_normals_as_own(mesh: &mut Mesh, nx: &[f32], ny: &[f32], nz: &[f32], only_selected: bool) {
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    let mut corners = if only_selected {
        own_normals::read(&mesh.geom, &mesh.attrs).unwrap_or_else(|| vec![[0.0; 3]; tc * 3])
    } else {
        vec![[0.0; 3]; tc * 3]
    };
    for (c, &v) in mesh.geom.tri_indices.iter().enumerate() {
        let vi = v as usize;
        if vi < vc && (!only_selected || mesh.attrs.vert_select.get(vi)) {
            corners[c] = [nx[vi], ny[vi], nz[vi]];
        }
    }
    own_normals::write(&mesh.geom, &mut mesh.attrs, &corners);
    if let Some(AttrColumn::U32(col)) = mesh.attrs.get_mut(AttrDomain::Mesh, "use_custom_normals") {
        if let Some(flag) = col.first_mut() {
            *flag = 0;
        }
    }
    mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
}

/// **Mesh → Normals → Reset Vectors**: clears custom normals and recomputes geometric vertex normals.
pub fn reset_normals(mesh: &mut Mesh) {
    own_normals::forget(&mut mesh.attrs);
    if let Some(AttrColumn::U32(col)) = mesh.attrs.get_mut(AttrDomain::Mesh, "use_custom_normals") {
        if let Some(flag) = col.first_mut() {
            *flag = 0;
        }
    }
    mesh.geom.recompute_normals_full();
    let vc = mesh.geom.vertex_count() as u32;
    mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
    mesh.dirty.mark_vertex_range(0, vc, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
}

/// **Mesh → Normals → Recalculate Inside (`Shift+Ctrl+N`)**: orients every closed shell inward!
pub fn recalculate_normals_inside(mesh: &mut Mesh) -> EditResult {
    mesh.recalculate_normals_outside();
    mesh.flip_normals()
}

/// **Mesh → Normals → Weighted Normals**: computes area-, corner-angle-, or area*angle-weighted
/// smooth vertex normals with configurable `weight_power` (Blender's Weighted Normal modifier/operator)!
pub fn compute_weighted_normals(mesh: &mut Mesh, mode: WeightedNormalMode, weight_power: f32) -> u32 {
    let g = &mut mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    if vc == 0 || tc == 0 { return 0; }
    let mut ax = vec![0.0f32; vc];
    let mut ay = vec![0.0f32; vc];
    let mut az = vec![0.0f32; vc];
    let pw = weight_power.clamp(0.1, 10.0);
    let pow_w = |x: f32| -> f32 {
        if (pw - 1.0).abs() < 1e-6 {
            x
        } else if (pw - 2.0).abs() < 1e-6 {
            x * x
        } else {
            x.powf(pw)
        }
    };

    if tc >= 8192 {
        match mode {
            WeightedNormalMode::FaceArea => {
                let mut tri_w: Vec<[f32; 3]> = Vec::with_capacity(tc);
                // SAFETY: `[f32; 3]` is `Copy`; `parallel_for` writes every slot `0..tc`.
                unsafe { tri_w.set_len(tc) };
                let out_p = tri_w.as_mut_ptr() as usize;
                let tri_idx = &g.tri_indices;
                let (px, py, pz) = (&g.px, &g.py, &g.pz);
                parallel_for(tc, 2048, |s, e| unsafe {
                    let dst = out_p as *mut [f32; 3];
                    for t in s..e {
                        let tb = t * 3;
                        let i0 = tri_idx[tb] as usize;
                        let i1 = tri_idx[tb + 1] as usize;
                        let i2 = tri_idx[tb + 2] as usize;
                        let p0 = [px[i0], py[i0], pz[i0]];
                        let e01 = [px[i1] - p0[0], py[i1] - p0[1], pz[i1] - p0[2]];
                        let e02 = [px[i2] - p0[0], py[i2] - p0[1], pz[i2] - p0[2]];
                        let cr = cross3(e01, e02);
                        let area2 = dot3(cr, cr).sqrt();
                        if area2 < 1e-12 {
                            *dst.add(t) = [0.0; 3];
                        } else {
                            let scale = pow_w(0.5 * area2) / area2;
                            *dst.add(t) = [cr[0] * scale, cr[1] * scale, cr[2] * scale];
                        }
                    }
                });
                for (t, w) in tri_w.iter().enumerate() {
                    if w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0 {
                        continue;
                    }
                    let tb = t * 3;
                    for k in 0..3 {
                        let vi = g.tri_indices[tb + k] as usize;
                        ax[vi] += w[0];
                        ay[vi] += w[1];
                        az[vi] += w[2];
                    }
                }
            }
            WeightedNormalMode::CornerAngle | WeightedNormalMode::AreaAndAngle => {
                let mut tri_w: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(tc);
                // SAFETY: `([f32; 3], [f32; 3])` is `Copy`; `parallel_for` writes every slot `0..tc`.
                unsafe { tri_w.set_len(tc) };
                let out_p = tri_w.as_mut_ptr() as usize;
                let tri_idx = &g.tri_indices;
                let (px, py, pz) = (&g.px, &g.py, &g.pz);
                let is_area_angle = mode == WeightedNormalMode::AreaAndAngle;
                parallel_for(tc, 1024, |s, e| unsafe {
                    let dst = out_p as *mut ([f32; 3], [f32; 3]);
                    for t in s..e {
                        let tb = t * 3;
                        let i0 = tri_idx[tb] as usize;
                        let i1 = tri_idx[tb + 1] as usize;
                        let i2 = tri_idx[tb + 2] as usize;
                        let p0 = [px[i0], py[i0], pz[i0]];
                        let p1 = [px[i1], py[i1], pz[i1]];
                        let p2 = [px[i2], py[i2], pz[i2]];
                        let e01 = sub3(p1, p0);
                        let e02 = sub3(p2, p0);
                        let cr = cross3(e01, e02);
                        let area2 = dot3(cr, cr).sqrt();
                        if area2 < 1e-12 {
                            *dst.add(t) = ([0.0; 3], [0.0; 3]);
                            continue;
                        }
                        let inv_a2 = 1.0 / area2;
                        let fnrm = [cr[0] * inv_a2, cr[1] * inv_a2, cr[2] * inv_a2];
                        let u01 = norm3(e01);
                        let u02 = norm3(e02);
                        let u12 = norm3(sub3(p2, p1));
                        let a0 = dot3(u01, u02).clamp(-1.0, 1.0).acos().max(1e-4);
                        let a1 = (-dot3(u01, u12)).clamp(-1.0, 1.0).acos().max(1e-4);
                        let a2 = dot3(u02, u12).clamp(-1.0, 1.0).acos().max(1e-4);
                        let ws = if is_area_angle {
                            let area_w = pow_w(0.5 * area2);
                            [area_w * a0, area_w * a1, area_w * a2]
                        } else {
                            [pow_w(a0), pow_w(a1), pow_w(a2)]
                        };
                        *dst.add(t) = (fnrm, ws);
                    }
                });
                for (t, &(fnrm, ws)) in tri_w.iter().enumerate() {
                    if ws[0] == 0.0 && ws[1] == 0.0 && ws[2] == 0.0 {
                        continue;
                    }
                    let tb = t * 3;
                    for k in 0..3 {
                        let vi = g.tri_indices[tb + k] as usize;
                        let w = ws[k];
                        ax[vi] += fnrm[0] * w;
                        ay[vi] += fnrm[1] * w;
                        az[vi] += fnrm[2] * w;
                    }
                }
            }
        }
    } else {
        for t in 0..tc {
            let tb = t * 3;
            let ids = [g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize];
            let pts = [
                [g.px[ids[0]], g.py[ids[0]], g.pz[ids[0]]],
                [g.px[ids[1]], g.py[ids[1]], g.pz[ids[1]]],
                [g.px[ids[2]], g.py[ids[2]], g.pz[ids[2]]],
            ];
            let e01 = sub3(pts[1], pts[0]);
            let e02 = sub3(pts[2], pts[0]);
            let cr = cross3(e01, e02);
            let area2 = dot3(cr, cr).sqrt();
            if area2 < 1e-12 { continue; }
            let inv_a2 = 1.0 / area2;
            let fnrm = [cr[0] * inv_a2, cr[1] * inv_a2, cr[2] * inv_a2];

            match mode {
                WeightedNormalMode::FaceArea => {
                    let w = pow_w(0.5 * area2);
                    let wx = fnrm[0] * w;
                    let wy = fnrm[1] * w;
                    let wz = fnrm[2] * w;
                    for &vi in &ids {
                        ax[vi] += wx;
                        ay[vi] += wy;
                        az[vi] += wz;
                    }
                }
                WeightedNormalMode::CornerAngle | WeightedNormalMode::AreaAndAngle => {
                    let u01 = norm3(e01);
                    let u02 = norm3(e02);
                    let u12 = norm3(sub3(pts[2], pts[1]));
                    let angs = [
                        dot3(u01, u02).clamp(-1.0, 1.0).acos().max(1e-4),
                        (-dot3(u01, u12)).clamp(-1.0, 1.0).acos().max(1e-4),
                        dot3(u02, u12).clamp(-1.0, 1.0).acos().max(1e-4),
                    ];
                    let area_w = if mode == WeightedNormalMode::AreaAndAngle { pow_w(0.5 * area2) } else { 0.0 };
                    for k in 0..3 {
                        let w = if mode == WeightedNormalMode::CornerAngle {
                            pow_w(angs[k])
                        } else {
                            area_w * angs[k]
                        };
                        let vi = ids[k];
                        ax[vi] += fnrm[0] * w;
                        ay[vi] += fnrm[1] * w;
                        az[vi] += fnrm[2] * w;
                    }
                }
            }
        }
    }

    let mut out_nx = Vec::with_capacity(vc);
    let mut out_ny = Vec::with_capacity(vc);
    let mut out_nz = Vec::with_capacity(vc);
    // SAFETY: `f32` is `Copy`; every slot `0..vc` is initialized in `parallel_for` below.
    unsafe {
        out_nx.set_len(vc);
        out_ny.set_len(vc);
        out_nz.set_len(vc);
    }
    let nxp = out_nx.as_mut_ptr() as usize;
    let nyp = out_ny.as_mut_ptr() as usize;
    let nzp = out_nz.as_mut_ptr() as usize;
    parallel_for(vc, 4096, |s, e| unsafe {
        let dx = nxp as *mut f32;
        let dy = nyp as *mut f32;
        let dz = nzp as *mut f32;
        for i in s..e {
            let l = (ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]).sqrt();
            if l > 1e-12 {
                let inv = 1.0 / l;
                *dx.add(i) = ax[i] * inv;
                *dy.add(i) = ay[i] * inv;
                *dz.add(i) = az[i] * inv;
            } else {
                *dx.add(i) = 0.0;
                *dy.add(i) = 1.0;
                *dz.add(i) = 0.0;
            }
        }
    });
    store_vertex_normals_as_own(mesh, &out_nx, &out_ny, &out_nz, false);
    vc as u32
}

/// **Mesh → Normals → Smooth Vectors**: blends each vertex normal with its 1-ring neighbors!
pub fn smooth_normals(mesh: &mut Mesh, factor: f32, iterations: u32) -> u32 {
    mesh.geom.ensure_adjacency();
    let vc = mesh.geom.vertex_count();
    if vc == 0 { return 0; }
    let f = factor.clamp(0.0, 1.0);
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let targets: Vec<usize> = if any_sel {
        mesh.attrs.vert_select.iter_ones().map(|v| v as usize).filter(|&v| v < vc).collect()
    } else {
        (0..vc).collect()
    };
    if targets.is_empty() { return 0; }
    let (mut cur_nx, mut cur_ny, mut cur_nz) = starting_vertex_normals(mesh);
    let mut dst_nx = cur_nx.clone();
    let mut dst_ny = cur_ny.clone();
    let mut dst_nz = cur_nz.clone();
    let adj = &mesh.geom.adjacency;
    let mut count = 0u32;

    for _ in 0..iterations.clamp(1, 32) {
        let src_nx: &[f32] = &cur_nx;
        let src_ny: &[f32] = &cur_ny;
        let src_nz: &[f32] = &cur_nz;
        let dnx_p = dst_nx.as_mut_ptr() as usize;
        let dny_p = dst_ny.as_mut_ptr() as usize;
        let dnz_p = dst_nz.as_mut_ptr() as usize;
        let moved = std::sync::atomic::AtomicU32::new(0);
        let t_ref: &[usize] = &targets;
        parallel_for(t_ref.len(), 2048, |beg, end| unsafe {
            let dnx = dnx_p as *mut f32;
            let dny = dny_p as *mut f32;
            let dnz = dnz_p as *mut f32;
            let mut local = 0u32;
            for i in beg..end {
                let v = t_ref[i];
                let nbs = adj.neighbors_of(v as u32);
                if nbs.is_empty() { continue; }
                let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                for &nb in nbs {
                    let nu = nb as usize;
                    sx += src_nx[nu];
                    sy += src_ny[nu];
                    sz += src_nz[nu];
                }
                let avg = norm3([sx, sy, sz]);
                let blended = norm3([
                    src_nx[v] + (avg[0] - src_nx[v]) * f,
                    src_ny[v] + (avg[1] - src_ny[v]) * f,
                    src_nz[v] + (avg[2] - src_nz[v]) * f,
                ]);
                *dnx.add(v) = blended[0];
                *dny.add(v) = blended[1];
                *dnz.add(v) = blended[2];
                local += 1;
            }
            if local > 0 {
                moved.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
            }
        });
        count = moved.load(std::sync::atomic::Ordering::Relaxed);
        std::mem::swap(&mut cur_nx, &mut dst_nx);
        std::mem::swap(&mut cur_ny, &mut dst_ny);
        std::mem::swap(&mut cur_nz, &mut dst_nz);
        if any_sel {
            for &v in &targets {
                dst_nx[v] = cur_nx[v];
                dst_ny[v] = cur_ny[v];
                dst_nz[v] = cur_nz[v];
            }
        }
    }
    store_vertex_normals_as_own(mesh, &cur_nx, &cur_ny, &cur_nz, any_sel);
    count
}

/// **Mesh → Normals → Spherize Normals**: blends vertex normals radially outward from `center` (foliage/stylized shading!).
pub fn spherize_normals(mesh: &mut Mesh, center: [f32; 3], factor: f32) -> u32 {
    let vc = mesh.geom.vertex_count();
    if vc == 0 { return 0; }
    let f = factor.clamp(0.0, 1.0);
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let targets: Vec<usize> = if any_sel {
        mesh.attrs.vert_select.iter_ones().map(|v| v as usize).filter(|&v| v < vc).collect()
    } else {
        (0..vc).collect()
    };
    if targets.is_empty() { return 0; }
    let (mut out_nx, mut out_ny, mut out_nz) = starting_vertex_normals(mesh);
    let px: &[f32] = &mesh.geom.px;
    let py: &[f32] = &mesh.geom.py;
    let pz: &[f32] = &mesh.geom.pz;
    let nxp = out_nx.as_mut_ptr() as usize;
    let nyp = out_ny.as_mut_ptr() as usize;
    let nzp = out_nz.as_mut_ptr() as usize;
    let t_ref: &[usize] = &targets;
    parallel_for(t_ref.len(), 4096, |beg, end| unsafe {
        let nx = nxp as *mut f32;
        let ny = nyp as *mut f32;
        let nz = nzp as *mut f32;
        for i in beg..end {
            let v = t_ref[i];
            let radial = norm3([px[v] - center[0], py[v] - center[1], pz[v] - center[2]]);
            let ox = *nx.add(v);
            let oy = *ny.add(v);
            let oz = *nz.add(v);
            let n = norm3([
                ox + (radial[0] - ox) * f,
                oy + (radial[1] - oy) * f,
                oz + (radial[2] - oz) * f,
            ]);
            *nx.add(v) = n[0];
            *ny.add(v) = n[1];
            *nz.add(v) = n[2];
        }
    });
    store_vertex_normals_as_own(mesh, &out_nx, &out_ny, &out_nz, any_sel);
    targets.len() as u32
}

/// **Face → Shade Smooth / Shade Flat**: sets per-face smooth shading flag (`FACE_SMOOTH`) on selected (or all) faces.
pub fn shade_faces(mesh: &mut Mesh, smooth: bool) -> u32 {
    mesh.ensure_topology();
    let fc = mesh.topo.as_ref().unwrap().face_first_he.len();
    let any_sel = mesh.attrs.face_select.count_ones() > 0;
    let face_sel = any_sel.then(|| mesh.attrs.face_select.clone());
    let mut updated = 0u32;
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Face, "face_smooth", AttrType::U32, fc) {
        let val = if smooth { 1u32 } else { 0u32 };
        if let Some(sel) = &face_sel {
            for f in sel.iter_ones() {
                let fi = f as usize;
                if fi < fc {
                    col[fi] = val;
                    updated += 1;
                }
            }
        } else {
            col.fill(val);
            updated = fc as u32;
        }
    }
    // What the model came with gives way to what was asked for.
    let faces = &mesh.geom.tri_to_face;
    if let Some(sel) = &face_sel {
        own_normals::forget_triangles(&mut mesh.attrs, |t| faces.get(t).is_some_and(|&f| sel.get(f as usize)));
    } else {
        own_normals::forget_triangles(&mut mesh.attrs, |_| true);
    }
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "use_custom_normals", AttrType::U32, 1) {
        col[0] = 0;
    }
    if let AttrColumn::F32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "auto_smooth_cos", AttrType::F32, 1) {
        col[0] = if smooth { -1.1 } else { 1.1 };
    }
    mesh.dirty.attribute_generation += 1;
    mesh.dirty.mark_vertex_range(0, mesh.geom.vertex_count() as u32, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
    updated
}

/// **Object/Face → Shade Auto Smooth (by Angle)**: marks faces smooth and marks sharp edges above `angle_rad`!
pub fn shade_auto_smooth(mesh: &mut Mesh, angle_rad: f32) -> u32 {
    shade_faces(mesh, true);
    if let AttrColumn::F32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "auto_smooth_cos", AttrType::F32, 1) {
        col[0] = angle_rad.clamp(0.0, std::f32::consts::PI).cos();
    }
    mesh.dirty.attribute_generation += 1;
    mesh.mark_sharp_by_angle(angle_rad)
}

// ============================================================================
// 2. Clean Up, Symmetry, Split, Separate, Merge, Warp/Bend, Sort & Set Origin
// ============================================================================

/// **Mesh → Clean Up → Delete Loose**: removes all vertices not referenced by any live face!
pub fn delete_loose(mesh: &mut Mesh) -> EditResult {
    mesh.ensure_topology();
    let mut carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let (faces, offsets, mut corners) = extract_live_polygons_flat(mesh.topo.as_ref().unwrap());
    let mut used = vec![false; mesh.geom.vertex_count()];
    for &v in &corners {
        if (v as usize) < used.len() {
            used[v as usize] = true;
        }
    }
    let mut remap = vec![u32::MAX; mesh.geom.vertex_count()];
    let mut kept = Vec::with_capacity(mesh.geom.vertex_count());
    let mut new_verts = Vec::with_capacity(mesh.geom.vertex_count());
    for (v, &u) in used.iter().enumerate() {
        if u {
            remap[v] = new_verts.len() as u32;
            kept.push(v as u32);
            new_verts.push([mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]);
        }
    }
    carry.keep_verts(&kept);
    carry.faces_from(faces);
    for v in &mut corners {
        *v = remap[*v as usize];
    }
    rebuild_mesh_from_flat_polys(mesh, new_verts, offsets, corners, carry)
}

/// **Mesh → Clean Up → Make Planar Faces**: iteratively projects non-planar quad/n-gon vertices
/// onto their best-fit Newell face planes!
pub fn make_planar_faces(mesh: &mut Mesh, factor: f32, iterations: u32) -> u32 {
    mesh.ensure_topology();
    let any_sel = mesh.attrs.face_select.count_ones() > 0;
    let vc = mesh.geom.vertex_count();
    let mut poly_offsets: Vec<u32> = Vec::new();
    let mut poly_corners: Vec<usize> = Vec::new();
    let mut touched_verts: Vec<usize> = Vec::new();
    let mut vert_to_local: DetHashMap<usize, usize> = DetHashMap::default();
    let mut ring = Vec::with_capacity(8);
    {
        let topo = mesh.topo.as_ref().unwrap();
        let face_hint = if any_sel {
            mesh.attrs.face_select.count_ones()
        } else {
            topo.face_alive.count_ones()
        };
        poly_offsets.reserve(face_hint + 1);
        poly_offsets.push(0);
        poly_corners.reserve(face_hint * 4);
        touched_verts.reserve(face_hint.min(vc));
        vert_to_local.reserve(face_hint.min(vc));

        let mut push_ring = |ring: &[u32]| {
            let start = poly_corners.len();
            for &v in ring {
                let vu = v as usize;
                if vu < vc {
                    let li = *vert_to_local.entry(vu).or_insert_with(|| {
                        let id = touched_verts.len();
                        touched_verts.push(vu);
                        id
                    });
                    poly_corners.push(li);
                }
            }
            if poly_corners.len() - start >= 4 {
                poly_offsets.push(poly_corners.len() as u32);
            } else {
                poly_corners.truncate(start);
            }
        };

        if any_sel {
            for f in mesh.attrs.face_select.iter_ones() {
                let fi = f as usize;
                if fi < topo.face_alive.len() && topo.face_alive.get(fi) && topo.face_vert_count[fi] >= 4 {
                    topo.face_vertices(f, &mut ring);
                    if ring.len() >= 4 {
                        push_ring(&ring);
                    }
                }
            }
        } else {
            for f in topo.face_alive.iter_ones() {
                if topo.face_vert_count[f as usize] >= 4 {
                    topo.face_vertices(f, &mut ring);
                    if ring.len() >= 4 {
                        push_ring(&ring);
                    }
                }
            }
        }
    }
    let poly_count = poly_offsets.len().saturating_sub(1);
    if poly_count == 0 {
        return 0;
    }
    let f = factor.clamp(0.0, 1.0);
    let k = touched_verts.len();
    let mut pos: Vec<[f32; 3]> = touched_verts
        .iter()
        .map(|&v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    let mut acc = vec![[0.0f32; 3]; k];
    let mut cnt = vec![0u32; k];
    let mut moved = 0u32;

    for _ in 0..iterations.clamp(1, 64) {
        acc.fill([0.0; 3]);
        cnt.fill(0);
        for p_idx in 0..poly_count {
            let verts = &poly_corners[poly_offsets[p_idx] as usize..poly_offsets[p_idx + 1] as usize];
            let n = verts.len();
            let mut c = [0.0f32; 3];
            let mut nrm = [0.0f32; 3];
            for i in 0..n {
                let pa = pos[verts[i]];
                let pb = pos[verts[if i + 1 < n { i + 1 } else { 0 }]];
                c[0] += pa[0]; c[1] += pa[1]; c[2] += pa[2];
                // Newell's method exact best-fit normal!
                nrm[0] += (pa[1] - pb[1]) * (pa[2] + pb[2]);
                nrm[1] += (pa[2] - pb[2]) * (pa[0] + pb[0]);
                nrm[2] += (pa[0] - pb[0]) * (pa[1] + pb[1]);
            }
            let inv = 1.0 / n as f32;
            c = [c[0] * inv, c[1] * inv, c[2] * inv];
            let nrm = norm3(nrm);
            for &li in verts {
                let p = pos[li];
                let dist = dot3(sub3(p, c), nrm);
                acc[li][0] -= nrm[0] * dist;
                acc[li][1] -= nrm[1] * dist;
                acc[li][2] -= nrm[2] * dist;
                cnt[li] += 1;
            }
        }
        moved = 0;
        for li in 0..k {
            if cnt[li] > 0 {
                let s = f / cnt[li] as f32;
                pos[li][0] += acc[li][0] * s;
                pos[li][1] += acc[li][1] * s;
                pos[li][2] += acc[li][2] * s;
                moved += 1;
            }
        }
    }
    for (&v, p) in touched_verts.iter().zip(&pos) {
        mesh.geom.px[v] = p[0];
        mesh.geom.py[v] = p[1];
        mesh.geom.pz[v] = p[2];
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED));
    moved
}

/// **Mesh → Snap to Symmetry**: finds mirrored pairs within `threshold` across X (`0`), Y (`1`), or Z (`2`)
/// and snaps them into exact mirror symmetry (`factor` in `[0, 1]`, `positive_to_negative` favors +side -> -side or averages)!
pub fn snap_to_symmetry(mesh: &mut Mesh, axis: u32, threshold: f32, factor: f32, positive_to_negative: bool) -> u32 {
    snap_to_symmetry_with_symmetry(
        mesh,
        1u32 << axis.min(2),
        1,
        1,
        [0.0, 0.0, 0.0],
        threshold,
        factor,
        positive_to_negative,
    )
}

#[inline]
fn to_radial_frame(radial_axis: u32, p: [f32; 3]) -> (f32, f32, f32) {
    match radial_axis {
        0 => (p[1], p[2], p[0]),
        1 => (p[0], -p[2], p[1]),
        _ => (p[0], p[1], p[2]),
    }
}

#[inline]
fn from_radial_frame(radial_axis: u32, u: f32, v: f32, w: f32) -> [f32; 3] {
    match radial_axis {
        0 => [w, u, v],
        1 => [u, w, -v],
        _ => [u, v, w],
    }
}

#[cfg(test)]
#[inline]
fn rotate_radial(radial_axis: u32, p: [f32; 3], angle_rad: f32) -> [f32; 3] {
    let (s, c) = angle_rad.sin_cos();
    rotate_radial_sc(radial_axis, p, s, c)
}

#[inline]
fn rotate_radial_sc(radial_axis: u32, p: [f32; 3], s: f32, c: f32) -> [f32; 3] {
    let (u, v, w) = to_radial_frame(radial_axis, p);
    from_radial_frame(radial_axis, c * u - s * v, s * u + c * v, w)
}

/// Generalized **Snap to Symmetry**: snaps vertex pairs/orbits into exact symmetry for any active
/// combination of planar mirror planes (`axis_mask`), N-fold rotational symmetry (`radial_axis`,
/// `radial_count` in `2..=16`), and mesh-local `origin` in a single undo step.
#[allow(clippy::too_many_arguments)]
pub fn snap_to_symmetry_with_symmetry(
    mesh: &mut Mesh,
    axis_mask: u32,
    radial_axis: u32,
    radial_count: u32,
    origin: [f32; 3],
    threshold: f32,
    factor: f32,
    positive_to_negative: bool,
) -> u32 {
    let vc = mesh.geom.vertex_count();
    let planar_mask = axis_mask & 0b111;
    let radial_n = if radial_count >= 2 { radial_count.clamp(2, 16) } else { 1 };
    if vc == 0 || (planar_mask == 0 && radial_n <= 1) {
        return 0;
    }

    let o = [
        if origin[0].is_finite() { origin[0] } else { 0.0 },
        if origin[1].is_finite() { origin[1] } else { 0.0 },
        if origin[2].is_finite() { origin[2] } else { 0.0 },
    ];
    let f = factor.clamp(0.0, 1.0);
    let th = threshold.max(1e-5);
    let th2 = th * th;

    mesh.push_undo_snapshot("Snap to Symmetry");

    let mut snapped = 0u32;

    let active_axes: Vec<usize> = (0..3).filter(|&ax| (planar_mask & (1 << ax)) != 0).collect();
    if !active_axes.is_empty() {
        let passes = if active_axes.len() > 1 { 2 } else { 1 };
        for _ in 0..passes {
            for &ax in &active_axes {
                let kd = VertexKdTree::build_shifted(&mesh.geom, o);

                let mut visited = vec![false; vc];
                for v in 0..vc {
                    if visited[v] {
                        continue;
                    }
                    let p = [mesh.geom.px[v] - o[0], mesh.geom.py[v] - o[1], mesh.geom.pz[v] - o[2]];
                    if p[ax].abs() <= th * 0.5 {
                        let mut np = p;
                        np[ax] *= 1.0 - f;
                        mesh.geom.px[v] = np[0] + o[0];
                        mesh.geom.py[v] = np[1] + o[1];
                        mesh.geom.pz[v] = np[2] + o[2];
                        visited[v] = true;
                        snapped += 1;
                        continue;
                    }
                    let mut mp = p;
                    mp[ax] = -mp[ax];
                    let best_u = kd
                        .nearest_filtered(mp, th2, |u| {
                            let ui = u as usize;
                            ui != v && !visited[ui]
                        })
                        .map_or(usize::MAX, |(u, _)| u as usize);
                    if best_u != usize::MAX {
                        let pu = [
                            mesh.geom.px[best_u] - o[0],
                            mesh.geom.py[best_u] - o[1],
                            mesh.geom.pz[best_u] - o[2],
                        ];
                        if positive_to_negative {
                            let (src, dst, target_idx) = if p[ax] >= 0.0 {
                                (p, pu, best_u)
                            } else {
                                (pu, p, v)
                            };
                            let mut target = src;
                            target[ax] = -target[ax];
                            mesh.geom.px[target_idx] = dst[0] + (target[0] - dst[0]) * f + o[0];
                            mesh.geom.py[target_idx] = dst[1] + (target[1] - dst[1]) * f + o[1];
                            mesh.geom.pz[target_idx] = dst[2] + (target[2] - dst[2]) * f + o[2];
                            visited[v] = true;
                            visited[best_u] = true;
                            snapped += 1;
                        } else {
                            let mut avg = [
                                0.5 * (p[0] + pu[0]),
                                0.5 * (p[1] + pu[1]),
                                0.5 * (p[2] + pu[2]),
                            ];
                            avg[ax] = 0.5 * (p[ax].abs() + pu[ax].abs()) * p[ax].signum();
                            let mut mavg = avg;
                            mavg[ax] = -mavg[ax];
                            mesh.geom.px[v] = p[0] + (avg[0] - p[0]) * f + o[0];
                            mesh.geom.py[v] = p[1] + (avg[1] - p[1]) * f + o[1];
                            mesh.geom.pz[v] = p[2] + (avg[2] - p[2]) * f + o[2];
                            mesh.geom.px[best_u] = pu[0] + (mavg[0] - pu[0]) * f + o[0];
                            mesh.geom.py[best_u] = pu[1] + (mavg[1] - pu[1]) * f + o[1];
                            mesh.geom.pz[best_u] = pu[2] + (mavg[2] - pu[2]) * f + o[2];
                            visited[v] = true;
                            visited[best_u] = true;
                            snapped += 2;
                        }
                    }
                }
            }
        }
    }

    if radial_n >= 2 {
        let r_ax = radial_axis.min(2);
        let alpha = std::f32::consts::TAU / radial_n as f32;

        let kd = VertexKdTree::build_shifted(&mesh.geom, o);

        // Prioritize vertices in the canonical sector [0, 2pi/N) as orbit sources in O(V) (1 atan2/vert, stable order).
        let mut order: Vec<usize> = Vec::with_capacity(vc);
        let mut rest: Vec<usize> = Vec::with_capacity(vc);
        for v in 0..vc {
            let p = [mesh.geom.px[v] - o[0], mesh.geom.py[v] - o[1], mesh.geom.pz[v] - o[2]];
            let (u, vc_coord, _) = to_radial_frame(r_ax, p);
            let ang = vc_coord.atan2(u).rem_euclid(std::f32::consts::TAU);
            if ang <= alpha + 1e-5 {
                order.push(v);
            } else {
                rest.push(v);
            }
        }
        order.extend(rest);

        let rot_sc: Vec<(f32, f32)> = (0..radial_n).map(|k| (k as f32 * alpha).sin_cos()).collect();

        let mut visited = vec![false; vc];
        let mut orbit: Vec<(u32, usize)> = Vec::with_capacity(radial_n as usize);
        for v in order {
            if visited[v] {
                continue;
            }
            let p = [mesh.geom.px[v] - o[0], mesh.geom.py[v] - o[1], mesh.geom.pz[v] - o[2]];
            let (u, vc_coord, w) = to_radial_frame(r_ax, p);
            let radial_dist = (u * u + vc_coord * vc_coord).sqrt();
            if radial_dist <= th * 0.5 {
                let np = from_radial_frame(r_ax, u * (1.0 - f), vc_coord * (1.0 - f), w);
                mesh.geom.px[v] = np[0] + o[0];
                mesh.geom.py[v] = np[1] + o[1];
                mesh.geom.pz[v] = np[2] + o[2];
                visited[v] = true;
                snapped += 1;
                continue;
            }

            orbit.clear();
            orbit.push((0, v));
            for k in 1..radial_n {
                let (s, c) = rot_sc[k as usize];
                let expected = rotate_radial_sc(r_ax, p, s, c);
                if let Some((cand, _)) = kd.nearest_filtered(expected, th2, |c| {
                    let ci = c as usize;
                    ci != v && !visited[ci] && !orbit.iter().any(|&(_, idx)| idx == ci)
                }) {
                    orbit.push((k, cand as usize));
                }
            }

            for &(_, idx) in &orbit {
                visited[idx] = true;
            }
            if orbit.len() <= 1 {
                continue;
            }

            let canon = if positive_to_negative {
                p
            } else {
                let mut sum = [0.0f32; 3];
                for &(k, idx) in &orbit {
                    let pi = [mesh.geom.px[idx] - o[0], mesh.geom.py[idx] - o[1], mesh.geom.pz[idx] - o[2]];
                    let (s, c) = rot_sc[k as usize];
                    let unrot = rotate_radial_sc(r_ax, pi, -s, c);
                    sum[0] += unrot[0];
                    sum[1] += unrot[1];
                    sum[2] += unrot[2];
                }
                let inv = 1.0 / orbit.len() as f32;
                [sum[0] * inv, sum[1] * inv, sum[2] * inv]
            };

            for &(k, idx) in &orbit {
                if positive_to_negative && k == 0 {
                    continue;
                }
                let (s, c) = rot_sc[k as usize];
                let target = rotate_radial_sc(r_ax, canon, s, c);
                let cur = [mesh.geom.px[idx] - o[0], mesh.geom.py[idx] - o[1], mesh.geom.pz[idx] - o[2]];
                mesh.geom.px[idx] = cur[0] + (target[0] - cur[0]) * f + o[0];
                mesh.geom.py[idx] = cur[1] + (target[1] - cur[1]) * f + o[1];
                mesh.geom.pz[idx] = cur[2] + (target[2] - cur[2]) * f + o[2];
                snapped += 1;
            }
        }
    }

    if snapped > 0 {
        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.dirty.mark_all_dirty(vc as u32);
    }
    snapped
}

/// **Mesh → Split → Selection (`Y`)**: detaches currently selected faces into an independent unwelded shell
/// inside the same mesh (duplicating shared boundary vertices)!
pub fn split_selection(mesh: &mut Mesh) -> EditResult {
    mesh.ensure_topology();
    let mut carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let (faces, offsets, mut corners) = extract_live_polygons_flat(mesh.topo.as_ref().unwrap());
    let mut verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    let mut used_unsel = vec![false; verts.len()];
    for (pi, &fid) in faces.iter().enumerate() {
        if !mesh.attrs.face_select.get(fid as usize) {
            let s = offsets[pi] as usize;
            let e = offsets[pi + 1] as usize;
            for &v in &corners[s..e] {
                used_unsel[v as usize] = true;
            }
        }
    }
    let mut dup_map = vec![NONE; verts.len()];
    for (pi, &fid) in faces.iter().enumerate() {
        if mesh.attrs.face_select.get(fid as usize) {
            let s = offsets[pi] as usize;
            let e = offsets[pi + 1] as usize;
            for v in &mut corners[s..e] {
                if used_unsel[*v as usize] {
                    let old_v = *v;
                    let mut nv = dup_map[old_v as usize];
                    if nv == NONE {
                        nv = verts.len() as u32;
                        verts.push(verts[old_v as usize]);
                        carry.vert(nv, &[(old_v, 1.0)]);
                        dup_map[old_v as usize] = nv;
                    }
                    *v = nv;
                }
            }
        }
    }
    carry.faces_from(faces);
    rebuild_mesh_from_flat_polys(mesh, verts, offsets, corners, carry)
}

/// **Mesh → Separate → By Loose Parts**: splits disconnected topological shells into individual `Mesh` objects!
pub fn separate_by_loose_parts(mesh: &Mesh) -> Vec<Mesh> {
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    if vc == 0 || tc == 0 { return Vec::new(); }
    let mut parent: Vec<u32> = (0..vc as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x { p[x as usize] = p[p[x as usize] as usize]; x = p[x as usize]; }
        x
    }
    for t in 0..tc {
        let tb = t * 3;
        let a = find(&mut parent, mesh.geom.tri_indices[tb]);
        let b = find(&mut parent, mesh.geom.tri_indices[tb + 1]);
        let c = find(&mut parent, mesh.geom.tri_indices[tb + 2]);
        if a != b { parent[b as usize] = a; }
        let r = find(&mut parent, a);
        if r != c { parent[c as usize] = r; }
    }
    // Flat CSR grouping of triangles by DSU root (zero hash maps, zero per-part Vec allocs).
    let mut root_to_gid = vec![NONE; vc];
    let mut g_counts: Vec<u32> = Vec::new();
    let mut tri_gid: Vec<u32> = Vec::with_capacity(tc);
    for t in 0..tc {
        let r = find(&mut parent, mesh.geom.tri_indices[t * 3]) as usize;
        let mut gid = root_to_gid[r];
        if gid == NONE {
            gid = g_counts.len() as u32;
            root_to_gid[r] = gid;
            g_counts.push(0);
        }
        g_counts[gid as usize] += 1;
        tri_gid.push(gid);
    }
    let ng = g_counts.len();
    let mut g_off = vec![0u32; ng + 1];
    for gi in 0..ng {
        g_off[gi + 1] = g_off[gi] + g_counts[gi];
    }
    let mut g_cur = g_off[..ng].to_vec();
    let mut g_tris: Vec<usize> = Vec::with_capacity(tc);
    let gt_ptr = g_tris.as_mut_ptr();
    for (t, &gid) in tri_gid.iter().enumerate() {
        let p = g_cur[gid as usize] as usize;
        g_cur[gid as usize] = (p + 1) as u32;
        unsafe {
            gt_ptr.add(p).write(t);
        }
    }
    unsafe {
        g_tris.set_len(tc);
    }
    let mut vert_remap = vec![0u32; vc];
    let mut vert_stamp = vec![0u32; vc];
    let mut stamp = 0u32;
    let mut out = Vec::with_capacity(ng);
    for gi in 0..ng {
        let tris = &g_tris[g_off[gi] as usize..g_off[gi + 1] as usize];
        out.push(extract_submesh_stamped(
            mesh,
            &format!("{}_part_{gi}", mesh.name),
            tris,
            &mut vert_remap,
            &mut vert_stamp,
            &mut stamp,
        ));
    }
    out
}

/// **Mesh → Separate → By Material**: splits mesh faces by `MATERIAL_SLOT` into separate `Mesh` objects!
pub fn separate_by_material(mesh: &Mesh) -> Vec<Mesh> {
    let tc = mesh.geom.tri_count();
    if tc == 0 { return Vec::new(); }
    let mat_col = match mesh.attrs.get(AttrDomain::Face, semantic::MATERIAL_SLOT) {
        Some(AttrColumn::U32(v)) => Some(v.as_slice()),
        _ => None,
    };
    let mut groups: DetHashMap<u32, Vec<usize>> = DetHashMap::default();
    for t in 0..tc {
        let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
        let mat = mat_col.and_then(|m| m.get(fid).copied()).unwrap_or(0);
        groups.entry(mat).or_default().push(t);
    }
    let mut keys: Vec<u32> = groups.keys().copied().collect();
    keys.sort_unstable();
    let vc = mesh.geom.vertex_count();
    let mut vert_remap = vec![0u32; vc];
    let mut vert_stamp = vec![0u32; vc];
    let mut stamp = 0u32;
    keys.into_iter()
        .map(|k| {
            extract_submesh_stamped(
                mesh,
                &format!("{}_mat_{k}", mesh.name),
                &groups[&k],
                &mut vert_remap,
                &mut vert_stamp,
                &mut stamp,
            )
        })
        .collect()
}

fn extract_submesh_stamped(
    src: &Mesh,
    name: &str,
    tris: &[usize],
    vert_remap: &mut [u32],
    vert_stamp: &mut [u32],
    stamp: &mut u32,
) -> Mesh {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        vert_stamp.fill(0);
        *stamp = 1;
    }
    let cur = *stamp;
    let mut pos = Vec::with_capacity(tris.len() * 3);
    let mut idx = Vec::with_capacity(tris.len() * 3);
    for &t in tris {
        let tb = t * 3;
        for k in 0..3 {
            let ou = src.geom.tri_indices[tb + k] as usize;
            let nv = if vert_stamp[ou] == cur {
                vert_remap[ou]
            } else {
                let id = (pos.len() / 3) as u32;
                vert_stamp[ou] = cur;
                vert_remap[ou] = id;
                pos.push(src.geom.px[ou]);
                pos.push(src.geom.py[ou]);
                pos.push(src.geom.pz[ou]);
                id
            };
            idx.push(nv);
        }
    }
    Mesh::from_triangles(name.to_string(), &pos, &idx)
}

fn extract_submesh(src: &Mesh, name: &str, tris: &[usize]) -> Mesh {
    let vc = src.geom.vertex_count();
    let mut vert_remap = vec![0u32; vc];
    let mut vert_stamp = vec![0u32; vc];
    let mut stamp = 0u32;
    extract_submesh_stamped(src, name, tris, &mut vert_remap, &mut vert_stamp, &mut stamp)
}

/// **Mesh → Merge (`M`) → At Center / At Cursor / At Point**: collapses all selected vertices into one vertex at `target`!
pub fn merge_selected_at_point(mesh: &mut Mesh, target: [f32; 3]) -> EditResult {
    mesh.ensure_topology();
    let sel_count = mesh.attrs.vert_select.count_ones();
    let Some(keep_u32) = mesh.attrs.vert_select.iter_ones().next() else {
        return EditResult {
            vert_count: mesh.geom.vertex_count() as u32,
            edge_count: mesh.topo.as_ref().unwrap().live_edge_count() as u32,
            face_count: mesh.topo.as_ref().unwrap().live_face_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
        };
    };
    if sel_count < 2 {
        return EditResult {
            vert_count: mesh.geom.vertex_count() as u32,
            edge_count: mesh.topo.as_ref().unwrap().live_edge_count() as u32,
            face_count: mesh.topo.as_ref().unwrap().live_face_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
        };
    }
    let mut carry = Carry::welding(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let keep = keep_u32 as usize;
    let vert_select = &mesh.attrs.vert_select;
    let mut verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    verts[keep] = target;

    let topo = mesh.topo.as_ref().unwrap();
    let live_fc = topo.live_face_count();
    let mut offsets = Vec::with_capacity(live_fc + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4);
    let mut from = Vec::with_capacity(live_fc);
    let mut ring = Vec::with_capacity(8);
    let mut cleaned = Vec::with_capacity(8);
    let mut uniq = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        ring.clear();
        let mut cur = start;
        let mut guard = 0usize;
        loop {
            ring.push(topo.he_origin[cur as usize]);
            cur = topo.he_next[cur as usize];
            guard += 1;
            if cur == start || cur == NONE || guard > 512 {
                break;
            }
        }
        if ring.len() < 3 {
            continue;
        }
        cleaned.clear();
        for &v in &ring {
            let rv = if vert_select.get(v as usize) { keep_u32 } else { v };
            if cleaned.last().copied() != Some(rv) {
                cleaned.push(rv);
            }
        }
        if cleaned.len() >= 2 && cleaned.first() == cleaned.last() {
            cleaned.pop();
        }
        // Remove duplicate vertices inside same face
        uniq.clear();
        for &v in &cleaned {
            if !uniq.contains(&v) {
                uniq.push(v);
            }
        }
        if uniq.len() >= 3 {
            corners.extend_from_slice(&uniq);
            offsets.push(corners.len() as u32);
            from.push(f);
        }
    }
    // Compact unused merged vertices
    let mut remap = vec![u32::MAX; verts.len()];
    let mut kept = Vec::with_capacity(verts.len());
    let mut compact_v = Vec::with_capacity(verts.len());
    for (v, &pt) in verts.iter().enumerate() {
        if v == keep || !vert_select.get(v) {
            remap[v] = compact_v.len() as u32;
            compact_v.push(pt);
            kept.push(v as u32);
        }
    }
    carry.keep_verts(&kept);
    carry.weld((0..verts.len()).map(|v| remap[if vert_select.get(v) { keep } else { v }]).collect());
    carry.faces_from(from);
    for v in &mut corners {
        *v = remap[*v as usize];
    }
    rebuild_mesh_from_flat_polys(mesh, compact_v, offsets, corners, carry)
}

/// **Mesh → Merge (`M`) → At Center**: collapses all selected vertices to their average centroid!
pub fn merge_selected_at_center(mesh: &mut Mesh) -> EditResult {
    let sel: Vec<u32> = mesh.attrs.vert_select.iter_ones().collect();
    if sel.len() < 2 {
        return merge_selected_at_point(mesh, [0.0; 3]);
    }
    let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
    for &v in &sel {
        let vu = v as usize;
        cx += mesh.geom.px[vu];
        cy += mesh.geom.py[vu];
        cz += mesh.geom.pz[vu];
    }
    let inv = 1.0 / sel.len() as f32;
    merge_selected_at_point(mesh, [cx * inv, cy * inv, cz * inv])
}

/// **Mesh → Transform → Warp / Bend (`Shift+W`)**: bends selected (or all) vertices smoothly around
/// `pivot` along `bend_axis` (turning `tangent_axis` toward `normal_axis` by total `angle_rad`)!
pub fn bend_selected(
    mesh: &mut Mesh,
    pivot: [f32; 3],
    tangent_axis: [f32; 3],
    normal_axis: [f32; 3],
    angle_rad: f32,
) -> u32 {
    let vc = mesh.geom.vertex_count();
    if vc == 0 || angle_rad.abs() < 1e-6 { return 0; }
    let t_ax = norm3(tangent_axis);
    let n_ax = norm3(normal_axis);
    let b_ax = norm3(cross3(t_ax, n_ax));
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        let u = dot3(sub3([mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]], pivot), t_ax);
        min_t = min_t.min(u);
        max_t = max_t.max(u);
    }
    let span = (max_t - min_t).max(1e-5);
    let radius = span / angle_rad;
    let moved = if vc >= 16_384 {
        let pxp = mesh.geom.px.as_mut_ptr() as usize;
        let pyp = mesh.geom.py.as_mut_ptr() as usize;
        let pzp = mesh.geom.pz.as_mut_ptr() as usize;
        let sel = &mesh.attrs.vert_select;
        let cnt = std::sync::atomic::AtomicU32::new(0);
        parallel_for(vc, 4096, |beg, end| unsafe {
            let dx = pxp as *mut f32;
            let dy = pyp as *mut f32;
            let dz = pzp as *mut f32;
            let mut local = 0u32;
            for v in beg..end {
                if any_sel && !sel.get(v) { continue; }
                let rel = sub3([*dx.add(v), *dy.add(v), *dz.add(v)], pivot);
                let u = dot3(rel, t_ax);
                let h = dot3(rel, n_ax);
                let z = dot3(rel, b_ax);
                let theta = u / radius;
                let r = radius - h;
                let (st, ct) = theta.sin_cos();
                let nu = r * st;
                let nh = radius - r * ct;
                *dx.add(v) = pivot[0] + t_ax[0] * nu + n_ax[0] * nh + b_ax[0] * z;
                *dy.add(v) = pivot[1] + t_ax[1] * nu + n_ax[1] * nh + b_ax[1] * z;
                *dz.add(v) = pivot[2] + t_ax[2] * nu + n_ax[2] * nh + b_ax[2] * z;
                local += 1;
            }
            if local > 0 {
                cnt.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
            }
        });
        cnt.into_inner()
    } else {
        let mut moved = 0u32;
        for v in 0..vc {
            if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
            let rel = sub3([mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]], pivot);
            let u = dot3(rel, t_ax);
            let h = dot3(rel, n_ax);
            let z = dot3(rel, b_ax);
            let theta = u / radius;
            let r = radius - h;
            let (st, ct) = theta.sin_cos();
            let nu = r * st;
            let nh = radius - r * ct;
            mesh.geom.px[v] = pivot[0] + t_ax[0] * nu + n_ax[0] * nh + b_ax[0] * z;
            mesh.geom.py[v] = pivot[1] + t_ax[1] * nu + n_ax[1] * nh + b_ax[1] * z;
            mesh.geom.pz[v] = pivot[2] + t_ax[2] * nu + n_ax[2] * nh + b_ax[2] * z;
            moved += 1;
        }
        moved
    };
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED));
    moved
}

/// **Flatten Selected to Plane**: projects selected vertices onto `(plane_origin, plane_normal)` by `factor`!
pub fn flatten_selected_to_plane(mesh: &mut Mesh, plane_origin: [f32; 3], plane_normal: [f32; 3], factor: f32) -> u32 {
    let vc = mesh.geom.vertex_count();
    let pn = norm3(plane_normal);
    let f = factor.clamp(0.0, 1.0);
    let sel_count = mesh.attrs.vert_select.count_ones();
    let any_sel = sel_count > 0;
    let cnt = if any_sel && sel_count < 16_384 {
        let mut cnt = 0u32;
        for vu in mesh.attrs.vert_select.iter_ones() {
            let v = vu as usize;
            if v >= vc { continue; }
            let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
            let d = dot3(sub3(p, plane_origin), pn) * f;
            mesh.geom.px[v] -= pn[0] * d;
            mesh.geom.py[v] -= pn[1] * d;
            mesh.geom.pz[v] -= pn[2] * d;
            cnt += 1;
        }
        cnt
    } else if vc >= 16_384 {
        let pxp = mesh.geom.px.as_mut_ptr() as usize;
        let pyp = mesh.geom.py.as_mut_ptr() as usize;
        let pzp = mesh.geom.pz.as_mut_ptr() as usize;
        let sel = &mesh.attrs.vert_select;
        let moved = std::sync::atomic::AtomicU32::new(0);
        parallel_for(vc, 4096, |beg, end| unsafe {
            let dx = pxp as *mut f32;
            let dy = pyp as *mut f32;
            let dz = pzp as *mut f32;
            let mut local = 0u32;
            for v in beg..end {
                if any_sel && !sel.get(v) { continue; }
                let p = [*dx.add(v), *dy.add(v), *dz.add(v)];
                let d = dot3(sub3(p, plane_origin), pn) * f;
                *dx.add(v) -= pn[0] * d;
                *dy.add(v) -= pn[1] * d;
                *dz.add(v) -= pn[2] * d;
                local += 1;
            }
            if local > 0 {
                moved.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
            }
        });
        moved.into_inner()
    } else {
        for v in 0..vc {
            let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
            let d = dot3(sub3(p, plane_origin), pn) * f;
            mesh.geom.px[v] -= pn[0] * d;
            mesh.geom.py[v] -= pn[1] * d;
            mesh.geom.pz[v] -= pn[2] * d;
        }
        vc as u32
    };
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED));
    cnt
}

/// **Mesh → Sort Elements**: deterministically reorders mesh vertices or faces by View Axis, Cursor Distance,
/// Material Slot, or Random Seed!
pub fn sort_elements(mesh: &mut Mesh, domain: SelectionDomain, mode: SortElementsMode, axis_or_cursor: [f32; 3], seed: u32) -> u32 {
    let hash_u = |i: u32| -> u32 {
        let mut x = i.wrapping_mul(747_796_405) ^ seed.wrapping_mul(2_891_336_453);
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^ (x >> 15)
    };
    match domain {
        SelectionDomain::Vertex => {
            let vc = mesh.geom.vertex_count();
            if vc < 2 { return vc as u32; }
            let mut order: Vec<usize> = (0..vc).collect();
            match mode {
                SortElementsMode::ViewAxis => {
                    let ax = norm3(axis_or_cursor);
                    let mut keys: Vec<f32> = Vec::with_capacity(vc);
                    // SAFETY: `f32` is `Copy`; every slot `0..vc` is written before sorting.
                    unsafe { keys.set_len(vc) };
                    let kp = keys.as_mut_ptr() as usize;
                    let (px, py, pz) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz);
                    parallel_for(vc, 4096, |s, e| unsafe {
                        let kd = kp as *mut f32;
                        for i in s..e {
                            *kd.add(i) = px[i] * ax[0] + py[i] * ax[1] + pz[i] * ax[2];
                        }
                    });
                    order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap_or(std::cmp::Ordering::Equal));
                }
                SortElementsMode::CursorDistance => {
                    let mut keys: Vec<f32> = Vec::with_capacity(vc);
                    // SAFETY: `f32` is `Copy`; every slot `0..vc` is written before sorting.
                    unsafe { keys.set_len(vc) };
                    let kp = keys.as_mut_ptr() as usize;
                    let (px, py, pz) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz);
                    parallel_for(vc, 4096, |s, e| unsafe {
                        let kd = kp as *mut f32;
                        for i in s..e {
                            let dx = px[i] - axis_or_cursor[0];
                            let dy = py[i] - axis_or_cursor[1];
                            let dz = pz[i] - axis_or_cursor[2];
                            *kd.add(i) = dx * dx + dy * dy + dz * dz;
                        }
                    });
                    order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap_or(std::cmp::Ordering::Equal));
                }
                SortElementsMode::Randomize => {
                    let keys: Vec<u32> = (0..vc as u32).map(hash_u).collect();
                    order.sort_by_key(|&a| keys[a]);
                }
                SortElementsMode::Material => {}
            }
            let mut inv = vec![0u32; vc];
            for (new_i, &old_i) in order.iter().enumerate() { inv[old_i] = new_i as u32; }
            let new_px: Vec<f32> = order.iter().map(|&i| mesh.geom.px[i]).collect();
            let new_py: Vec<f32> = order.iter().map(|&i| mesh.geom.py[i]).collect();
            let new_pz: Vec<f32> = order.iter().map(|&i| mesh.geom.pz[i]).collect();
            mesh.geom.px = new_px;
            mesh.geom.py = new_py;
            mesh.geom.pz = new_pz;
            for idx in &mut mesh.geom.tri_indices { *idx = inv[*idx as usize]; }
            mesh.topo = None;
            mesh.geom.recompute_normals_full();
            mesh.geom.recompute_aabb();
            mesh.pbvh.invalidate();
            mesh.ray_bvh.invalidate();
            mesh.dirty.mark_all_dirty(vc as u32);
            vc as u32
        }
        SelectionDomain::Face | SelectionDomain::Edge => {
            let tc = mesh.geom.tri_count();
            if tc < 2 { return tc as u32; }
            let mat_col = match mesh.attrs.get(AttrDomain::Face, semantic::MATERIAL_SLOT) {
                Some(AttrColumn::U32(v)) => Some(v.as_slice()),
                _ => None,
            };
            let mut order: Vec<usize> = (0..tc).collect();
            match mode {
                SortElementsMode::ViewAxis => {
                    let ax = norm3(axis_or_cursor);
                    let mut keys: Vec<f32> = Vec::with_capacity(tc);
                    // SAFETY: `f32` is `Copy`; every slot `0..tc` is written before sorting.
                    unsafe { keys.set_len(tc) };
                    let kp = keys.as_mut_ptr() as usize;
                    let (px, py, pz, tris) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz, &mesh.geom.tri_indices);
                    parallel_for(tc, 4096, |s, e| unsafe {
                        let kd = kp as *mut f32;
                        for t in s..e {
                            let tb = t * 3;
                            let (a, b, c) = (tris[tb] as usize, tris[tb + 1] as usize, tris[tb + 2] as usize);
                            let cx = (px[a] + px[b] + px[c]) / 3.0;
                            let cy = (py[a] + py[b] + py[c]) / 3.0;
                            let cz = (pz[a] + pz[b] + pz[c]) / 3.0;
                            *kd.add(t) = cx * ax[0] + cy * ax[1] + cz * ax[2];
                        }
                    });
                    order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap_or(std::cmp::Ordering::Equal));
                }
                SortElementsMode::CursorDistance => {
                    let mut keys: Vec<f32> = Vec::with_capacity(tc);
                    // SAFETY: `f32` is `Copy`; every slot `0..tc` is written before sorting.
                    unsafe { keys.set_len(tc) };
                    let kp = keys.as_mut_ptr() as usize;
                    let (px, py, pz, tris) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz, &mesh.geom.tri_indices);
                    parallel_for(tc, 4096, |s, e| unsafe {
                        let kd = kp as *mut f32;
                        for t in s..e {
                            let tb = t * 3;
                            let (a, b, c) = (tris[tb] as usize, tris[tb + 1] as usize, tris[tb + 2] as usize);
                            let dx = (px[a] + px[b] + px[c]) / 3.0 - axis_or_cursor[0];
                            let dy = (py[a] + py[b] + py[c]) / 3.0 - axis_or_cursor[1];
                            let dz = (pz[a] + pz[b] + pz[c]) / 3.0 - axis_or_cursor[2];
                            *kd.add(t) = dx * dx + dy * dy + dz * dz;
                        }
                    });
                    order.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap_or(std::cmp::Ordering::Equal));
                }
                SortElementsMode::Material => {
                    let keys: Vec<u32> = (0..tc)
                        .map(|t| {
                            let f = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                            mat_col.and_then(|m| m.get(f).copied()).unwrap_or(0)
                        })
                        .collect();
                    order.sort_by_key(|&t| keys[t]);
                }
                SortElementsMode::Randomize => {
                    let keys: Vec<u32> = (0..tc as u32).map(hash_u).collect();
                    order.sort_by_key(|&t| keys[t]);
                }
            }
            let mut new_idx = Vec::with_capacity(tc * 3);
            let mut new_t2f = Vec::with_capacity(tc);
            for &t in &order {
                let tb = t * 3;
                new_idx.extend_from_slice(&mesh.geom.tri_indices[tb..tb + 3]);
                new_t2f.push(mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32));
            }
            mesh.geom.tri_indices = new_idx;
            mesh.geom.tri_to_face = new_t2f;
            mesh.geom.invalidate_adjacency();
            mesh.topo = None;
            mesh.ray_bvh.invalidate();
            mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
            tc as u32
        }
    }
}

/// **Object → Set Origin**: recenters mesh geometry to its centroid, bounding-box center, exact
/// volume-weighted center of mass, or bottom center, returning the world-space offset applied!
pub fn set_origin(mesh: &mut Mesh, mode: OriginMode) -> [f32; 3] {
    let vc = mesh.geom.vertex_count();
    if vc == 0 { return [0.0; 3]; }
    mesh.geom.recompute_aabb();
    let origin = match mode {
        OriginMode::GeometryCentroid => {
            let (mut x, mut y, mut z) = (0.0f64, 0.0f64, 0.0f64);
            if vc >= 16_384 {
                const BLOCK: usize = 8192;
                let nb = vc.div_ceil(BLOCK);
                let mut partials = vec![[0.0f64; 3]; nb];
                let pp = partials.as_mut_ptr() as usize;
                let (px, py, pz) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz);
                parallel_for(nb, 1, |bb, be| unsafe {
                    let dst = pp as *mut [f64; 3];
                    for b in bb..be {
                        let s = b * BLOCK;
                        let e = (s + BLOCK).min(vc);
                        let (mut lx, mut ly, mut lz) = (0.0f64, 0.0f64, 0.0f64);
                        for v in s..e {
                            lx += px[v] as f64;
                            ly += py[v] as f64;
                            lz += pz[v] as f64;
                        }
                        *dst.add(b) = [lx, ly, lz];
                    }
                });
                for p in partials {
                    x += p[0];
                    y += p[1];
                    z += p[2];
                }
            } else {
                for v in 0..vc {
                    x += mesh.geom.px[v] as f64;
                    y += mesh.geom.py[v] as f64;
                    z += mesh.geom.pz[v] as f64;
                }
            }
            let inv = 1.0 / vc as f64;
            [(x * inv) as f32, (y * inv) as f32, (z * inv) as f32]
        }
        OriginMode::BoundsCenter => mesh.geom.aabb.center(),
        OriginMode::BottomCenter => {
            let c = mesh.geom.aabb.center();
            [c[0], mesh.geom.aabb.min[1], c[2]]
        }
        OriginMode::CenterOfMassVolume => {
            let tc = mesh.geom.tri_count();
            let mut vol6 = 0.0f64;
            let mut com = [0.0f64; 3];
            if tc >= 16_384 {
                const BLOCK: usize = 8192;
                let nb = tc.div_ceil(BLOCK);
                let mut partials = vec![[0.0f64; 4]; nb];
                let pp = partials.as_mut_ptr() as usize;
                let (px, py, pz, tris) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz, &mesh.geom.tri_indices);
                parallel_for(nb, 1, |bb, be| unsafe {
                    let dst = pp as *mut [f64; 4];
                    for b in bb..be {
                        let s = b * BLOCK;
                        let e = (s + BLOCK).min(tc);
                        let mut lv6 = 0.0f64;
                        let mut lcom = [0.0f64; 3];
                        for t in s..e {
                            let tb = t * 3;
                            let (a, b_i, c) = (tris[tb] as usize, tris[tb + 1] as usize, tris[tb + 2] as usize);
                            let pa = [px[a] as f64, py[a] as f64, pz[a] as f64];
                            let pb = [px[b_i] as f64, py[b_i] as f64, pz[b_i] as f64];
                            let pc = [px[c] as f64, py[c] as f64, pz[c] as f64];
                            let v6 = pa[0] * (pb[1] * pc[2] - pb[2] * pc[1])
                                - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                                + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0]);
                            lv6 += v6;
                            for k in 0..3 { lcom[k] += v6 * 0.25 * (pa[k] + pb[k] + pc[k]); }
                        }
                        *dst.add(b) = [lv6, lcom[0], lcom[1], lcom[2]];
                    }
                });
                for p in partials {
                    vol6 += p[0];
                    com[0] += p[1];
                    com[1] += p[2];
                    com[2] += p[3];
                }
            } else {
                for t in 0..tc {
                    let tb = t * 3;
                    let (a, b, c) = (mesh.geom.tri_indices[tb] as usize, mesh.geom.tri_indices[tb + 1] as usize, mesh.geom.tri_indices[tb + 2] as usize);
                    let pa = [mesh.geom.px[a] as f64, mesh.geom.py[a] as f64, mesh.geom.pz[a] as f64];
                    let pb = [mesh.geom.px[b] as f64, mesh.geom.py[b] as f64, mesh.geom.pz[b] as f64];
                    let pc = [mesh.geom.px[c] as f64, mesh.geom.py[c] as f64, mesh.geom.pz[c] as f64];
                    let v6 = pa[0] * (pb[1] * pc[2] - pb[2] * pc[1])
                        - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
                        + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0]);
                    vol6 += v6;
                    for k in 0..3 { com[k] += v6 * 0.25 * (pa[k] + pb[k] + pc[k]); }
                }
            }
            if vol6.abs() > 1e-12 {
                [(com[0] / vol6) as f32, (com[1] / vol6) as f32, (com[2] / vol6) as f32]
            } else {
                mesh.geom.aabb.center()
            }
        }
    };
    if vc >= 16_384 {
        let pxp = mesh.geom.px.as_mut_ptr() as usize;
        let pyp = mesh.geom.py.as_mut_ptr() as usize;
        let pzp = mesh.geom.pz.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |s, e| unsafe {
            let dx = pxp as *mut f32;
            let dy = pyp as *mut f32;
            let dz = pzp as *mut f32;
            for v in s..e {
                *dx.add(v) -= origin[0];
                *dy.add(v) -= origin[1];
                *dz.add(v) -= origin[2];
            }
        });
    } else {
        for v in 0..vc {
            mesh.geom.px[v] -= origin[0];
            mesh.geom.py[v] -= origin[1];
            mesh.geom.pz[v] -= origin[2];
        }
    }
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::RENDER_PACKED));
    origin
}

// ============================================================================
// 3. Vertex / Edge / Face / Select Menu Completions
// ============================================================================

/// **Vertex → Extrude Vertices**: duplicates each selected vertex translated by `offset` and connects them with wire edges!
pub fn extrude_selected_vertices(mesh: &mut Mesh, offset: [f32; 3]) -> EditResult {
    mesh.ensure_topology();
    let sel: Vec<u32> = mesh.attrs.vert_select.iter_ones().collect();
    if sel.is_empty() {
        return EditResult {
            vert_count: mesh.geom.vertex_count() as u32,
            edge_count: mesh.topo.as_ref().unwrap().live_edge_count() as u32,
            face_count: mesh.topo.as_ref().unwrap().live_face_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
        };
    }
    mesh.attrs.vert_select.clear_all();
    let mut carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let mut new_verts = Vec::with_capacity(sel.len());
    for &v in &sel {
        let vu = v as usize;
        let np = [mesh.geom.px[vu] + offset[0], mesh.geom.py[vu] + offset[1], mesh.geom.pz[vu] + offset[2]];
        let nv = mesh.geom.push_vertex(np);
        carry.vert(nv, &[(v, 1.0)]);
        new_verts.push((v, nv));
    }
    let topo = mesh.topo.as_mut().unwrap();
    topo.vert_count = mesh.geom.vertex_count();
    topo.vert_he.resize(topo.vert_count, NONE);
    topo.vert_alive.resize(topo.vert_count, true);
    for &(ov, nv) in &new_verts {
        let eid = topo.edge_v0.len();
        topo.edge_v0.push(ov);
        topo.edge_v1.push(nv);
        topo.edge_he.push(NONE);
        topo.edge_alive.push(true);
        let _ = eid;
    }
    carry.finish(&mesh.geom, Some(topo), &mut mesh.attrs);
    for &(_, nv) in &new_verts {
        mesh.attrs.vert_select.set(nv as usize, true);
    }
    mesh.geom.recompute_aabb();
    let res = EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: topo.live_edge_count() as u32,
        face_count: topo.live_face_count() as u32,
        tri_count: mesh.geom.tri_count() as u32,
    };
    mesh.dirty.mark_all_dirty(res.vert_count);
    res
}

/// **Vertex → Connect Vertex Pairs**: splits any polygon containing two non-adjacent selected vertices with a new chord edge!
pub fn connect_vertex_pairs(mesh: &mut Mesh) -> EditResult {
    mesh.ensure_topology();
    let mut carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    let topo = mesh.topo.as_ref().unwrap();
    let live_fc = topo.live_face_count();
    let mut offsets = Vec::with_capacity(live_fc + 9);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 4 + 32);
    let mut from = Vec::with_capacity(live_fc + 8);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        ring.clear();
        let mut cur = start;
        let mut guard = 0usize;
        loop {
            ring.push(topo.he_origin[cur as usize]);
            cur = topo.he_next[cur as usize];
            guard += 1;
            if cur == start || cur == NONE || guard > 512 {
                break;
            }
        }
        if ring.len() < 3 {
            continue;
        }
        let mut sel_cnt = 0usize;
        let (mut i0, mut i1) = (0usize, 0usize);
        for (i, &v) in ring.iter().enumerate() {
            if mesh.attrs.vert_select.get(v as usize) {
                if sel_cnt == 0 {
                    i0 = i;
                } else if sel_cnt == 1 {
                    i1 = i;
                }
                sel_cnt += 1;
                if sel_cnt > 2 {
                    break;
                }
            }
        }
        if sel_cnt == 2 {
            let n = ring.len();
            let adj = (i1 == i0 + 1) || (i0 == 0 && i1 == n - 1);
            if !adj {
                corners.extend_from_slice(&ring[i0..=i1]);
                offsets.push(corners.len() as u32);
                corners.extend_from_slice(&ring[i1..n]);
                corners.extend_from_slice(&ring[0..=i0]);
                offsets.push(corners.len() as u32);
                from.extend([f, f]);
                continue;
            }
        }
        corners.extend_from_slice(&ring);
        offsets.push(corners.len() as u32);
        from.push(f);
    }
    carry.faces_from(from);
    rebuild_mesh_from_flat_polys(mesh, verts, offsets, corners, carry)
}

/// **Vertex → Blend From Shape**: blends selected (or all) vertex positions toward Shape Key `key_index` by `factor`!
pub fn blend_from_shape(mesh: &mut Mesh, key_index: usize, factor: f32, add_mode: bool) -> u32 {
    let vc = mesh.geom.vertex_count();
    let Some(key) = mesh.shape_keys.keys.get(key_index) else { return 0; };
    if key.dx.len() != vc { return 0; }
    let base_x = &mesh.shape_keys.basis_px;
    let base_y = &mesh.shape_keys.basis_py;
    let base_z = &mesh.shape_keys.basis_pz;
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut cnt = 0u32;
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        if add_mode {
            mesh.geom.px[v] += key.dx[v] * factor;
            mesh.geom.py[v] += key.dy[v] * factor;
            mesh.geom.pz[v] += key.dz[v] * factor;
        } else if v < base_x.len() {
            let tx = base_x[v] + key.dx[v];
            let ty = base_y[v] + key.dy[v];
            let tz = base_z[v] + key.dz[v];
            mesh.geom.px[v] += (tx - mesh.geom.px[v]) * factor;
            mesh.geom.py[v] += (ty - mesh.geom.py[v]) * factor;
            mesh.geom.pz[v] += (tz - mesh.geom.pz[v]) * factor;
        }
        cnt += 1;
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::RENDER_PACKED));
    cnt
}

/// **Vertex → Propagate to Shapes**: writes current selected vertex positions into the basis and zeros their
/// delta across all Shape Keys so the edit carries into every shape!
pub fn propagate_to_shapes(mesh: &mut Mesh) -> u32 {
    let vc = mesh.geom.vertex_count();
    if mesh.shape_keys.basis_px.len() != vc { return 0; }
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut cnt = 0u32;
    mesh.shape_keys.take_in_edits(&mesh.geom);
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        mesh.shape_keys.basis_px[v] = mesh.geom.px[v];
        mesh.shape_keys.basis_py[v] = mesh.geom.py[v];
        mesh.shape_keys.basis_pz[v] = mesh.geom.pz[v];
        for key in &mut mesh.shape_keys.keys {
            if v < key.dx.len() {
                key.dx[v] = 0.0;
                key.dy[v] = 0.0;
                key.dz[v] = 0.0;
            }
        }
        cnt += 1;
    }
    cnt
}

/// Makes every triangle a face of its own after the edge between the triangles of each pair in `flips` was turned.
fn finish_flips(mesh: &mut Mesh, mut carry: Carry, flips: &[(usize, usize)]) {
    let own = (0..mesh.geom.tri_count() as u32).collect();
    let from = std::mem::replace(&mut mesh.geom.tri_to_face, own);
    for &(t0, t1) in flips {
        carry.face_joining(t0 as u32, &[from[t0], from[t1]]);
        carry.face_joining(t1 as u32, &[from[t1], from[t0]]);
    }
    carry.faces_from(from);
    let topo = HalfEdgeMesh::from_triangles(mesh.geom.vertex_count(), &mesh.geom.tri_indices);
    mesh.geom.invalidate_adjacency();
    mesh.geom.recompute_normals_full();
    carry.finish(&mesh.geom, Some(&topo), &mut mesh.attrs);
    mesh.topo = Some(topo);
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
}

/// **Edge → Rotate Edge CW / CCW**: flips the shared diagonal between two adjacent triangles!
pub fn rotate_edge(mesh: &mut Mesh, edge_id: u32, cw: bool) -> bool {
    mesh.ensure_topology();
    let topo = mesh.topo.as_ref().unwrap();
    let eu = edge_id as usize;
    if eu >= topo.edge_v0.len() || !topo.edge_alive.get(eu) { return false; }
    let va = topo.edge_v0[eu];
    let vb = topo.edge_v1[eu];
    let tc = mesh.geom.tri_count();
    // Find the two triangles sharing `(va, vb)` in O(deg) when vertex-tri adjacency is available.
    let mut found = Vec::with_capacity(2);
    let vc = mesh.geom.vertex_count();
    if mesh.geom.adjacency.vert_tri_offsets.len() == vc + 1 && (va as usize) < vc {
        for &tu in mesh.geom.adjacency.tris_of(va) {
            let t = tu as usize;
            let tb = t * 3;
            let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
            if vs.contains(&vb) {
                found.push((t, vs));
                if found.len() > 2 {
                    break;
                }
            }
        }
    } else {
        for t in 0..tc {
            let tb = t * 3;
            let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
            if vs.contains(&va) && vs.contains(&vb) {
                found.push((t, vs));
            }
        }
    }
    if found.len() != 2 { return false; }
    let (t0, vs0) = found[0];
    let (t1, vs1) = found[1];
    // Find directed edge orientation in t0: `(u -> v)` with opposite `c0`, and opposite `c1` in t1.
    let mut u = va;
    let mut v = vb;
    let mut c0 = NONE;
    for k in 0..3 {
        if (vs0[k] == va && vs0[(k + 1) % 3] == vb) || (vs0[k] == vb && vs0[(k + 1) % 3] == va) {
            u = vs0[k];
            v = vs0[(k + 1) % 3];
            c0 = vs0[(k + 2) % 3];
            break;
        }
    }
    let c1 = vs1.iter().copied().find(|&x| x != u && x != v).unwrap_or(NONE);
    if c0 == NONE || c1 == NONE || c0 == c1 { return false; }
    // Quad around the diagonal in CCW order is `[u, c1, v, c0]`. Flip diagonal `(u, v)` -> `(c0, c1)`!
    let (nt0, nt1) = if cw { ([c0, u, c1], [c1, v, c0]) } else { ([c1, v, c0], [c0, u, c1]) };
    let carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    mesh.geom.tri_indices[t0 * 3..t0 * 3 + 3].copy_from_slice(&nt0);
    mesh.geom.tri_indices[t1 * 3..t1 * 3 + 3].copy_from_slice(&nt1);
    finish_flips(mesh, carry, &[(t0, t1)]);
    true
}

/// **Face → Beautify Fill (`Shift+Alt+F`)**: performs iterative **Delaunay edge-flip optimization** on
/// selected (or all) manifold triangles, maximizing the minimum triangle interior angle to eliminate skinny slivers!
pub fn beautify_fill(mesh: &mut Mesh, max_angle_rad: f32, max_passes: u32) -> u32 {
    let tc = mesh.geom.tri_count();
    if tc < 2 { return 0; }
    let cos_lim = max_angle_rad.cos();
    let any_sel = mesh.attrs.face_select.count_ones() > 0;
    let mut total_flips = 0u32;
    let mut flipped = Vec::new();
    let carry = Carry::new(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);

    let max_corner_cos = |g: &GeometryStore, a: u32, b: u32, c: u32| -> f32 {
        let pa = [g.px[a as usize], g.py[a as usize], g.pz[a as usize]];
        let pb = [g.px[b as usize], g.py[b as usize], g.pz[b as usize]];
        let pc = [g.px[c as usize], g.py[c as usize], g.pz[c as usize]];
        let ab = norm3(sub3(pb, pa));
        let ac = norm3(sub3(pc, pa));
        let bc = norm3(sub3(pc, pb));
        let ba = [-ab[0], -ab[1], -ab[2]];
        let ca = [-ac[0], -ac[1], -ac[2]];
        let cb = [-bc[0], -bc[1], -bc[2]];
        // Minimum interior angle corresponds to maximum cosine among the three corners.
        dot3(ab, ac).max(dot3(ba, bc)).max(dot3(ca, cb)).clamp(-1.0, 1.0)
    };
    let tri_nrm = |g: &GeometryStore, a: u32, b: u32, c: u32| -> [f32; 3] {
        let pa = [g.px[a as usize], g.py[a as usize], g.pz[a as usize]];
        let pb = [g.px[b as usize], g.py[b as usize], g.pz[b as usize]];
        let pc = [g.px[c as usize], g.py[c as usize], g.pz[c as usize]];
        norm3(cross3(sub3(pb, pa), sub3(pc, pa)))
    };

    // Precompute triangle normals once (parallel on dense meshes) and update only flipped pairs in place.
    let mut tri_nrms: Vec<[f32; 3]> = if tc >= 8192 {
        let mut out = Vec::with_capacity(tc);
        // SAFETY: Copy POD; `parallel_for` writes every index `0..tc` below.
        unsafe { out.set_len(tc); }
        let dst_p = out.as_mut_ptr() as usize;
        let g = &mesh.geom;
        crate::pool::parallel_for(tc, 2048, |beg, end| unsafe {
            let dst = dst_p as *mut [f32; 3];
            for t in beg..end {
                let tb = t * 3;
                *dst.add(t) = tri_nrm(g, g.tri_indices[tb], g.tri_indices[tb + 1], g.tri_indices[tb + 2]);
            }
        });
        out
    } else {
        (0..tc)
            .map(|t| {
                let tb = t * 3;
                tri_nrm(&mesh.geom, mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2])
            })
            .collect()
    };

    // Zero-hash lower-vertex CSR of `(hi, tri)` half-edges reused across passes.
    let vc = mesh.geom.vertex_count();
    let mut deg = vec![0u32; vc];
    let mut off = vec![0usize; vc + 1];
    let mut cursor = vec![0usize; vc];
    let mut hi_tri: Vec<(u32, u32)> = Vec::with_capacity(tc * 3);
    let mut flipped_tri = vec![false; tc];

    for _ in 0..max_passes.clamp(1, 16) {
        deg.fill(0);
        for t in 0..tc {
            let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            if any_sel && !mesh.attrs.face_select.get(fid) { continue; }
            let tb = t * 3;
            let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
            for k in 0..3 {
                let lo = vs[k].min(vs[(k + 1) % 3]) as usize;
                if lo < vc {
                    deg[lo] += 1;
                }
            }
        }
        off[0] = 0;
        for v in 0..vc {
            off[v + 1] = off[v] + deg[v] as usize;
        }
        let total = off[vc];
        hi_tri.clear();
        if hi_tri.capacity() < total {
            hi_tri.reserve(total - hi_tri.capacity());
        }
        // SAFETY: Every slot in `0..total` is written once below via `cursor`.
        unsafe { hi_tri.set_len(total); }
        cursor.copy_from_slice(&off[..vc]);
        for t in 0..tc {
            let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            if any_sel && !mesh.attrs.face_select.get(fid) { continue; }
            let tb = t * 3;
            let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
            for k in 0..3 {
                let u = vs[k];
                let v = vs[(k + 1) % 3];
                let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                if lo < vc {
                    let pos = cursor[lo];
                    cursor[lo] = pos + 1;
                    hi_tri[pos] = (hi, t as u32);
                }
            }
        }
        for lo in 0..vc {
            let s = off[lo];
            let e = off[lo + 1];
            if e - s > 1 {
                hi_tri[s..e].sort_unstable_by_key(|&(h, _)| h);
            }
        }
        flipped_tri.fill(false);
        let mut flips = 0u32;
        for lo in 0..vc {
            let s = off[lo];
            let e = off[lo + 1];
            if s == e { continue; }
            let va = lo as u32;
            let mut i = s;
            while i < e {
                let vb = hi_tri[i].0;
                let mut j = i + 1;
                while j < e && hi_tri[j].0 == vb {
                    j += 1;
                }
                if j - i != 2 {
                    i = j;
                    continue;
                }
                let (t0, t1) = (hi_tri[i].1 as usize, hi_tri[i + 1].1 as usize);
                i = j;
                if flipped_tri[t0] || flipped_tri[t1] { continue; }
                let n0 = tri_nrms[t0];
                let n1 = tri_nrms[t1];
                if dot3(n0, n1) < cos_lim { continue; } // Preserve sharp crease edges!
                let vs0 = [mesh.geom.tri_indices[t0 * 3], mesh.geom.tri_indices[t0 * 3 + 1], mesh.geom.tri_indices[t0 * 3 + 2]];
                let vs1 = [mesh.geom.tri_indices[t1 * 3], mesh.geom.tri_indices[t1 * 3 + 1], mesh.geom.tri_indices[t1 * 3 + 2]];
                let mut u = va;
                let mut v = vb;
                let mut c0 = NONE;
                for k in 0..3 {
                    if (vs0[k] == va && vs0[(k + 1) % 3] == vb) || (vs0[k] == vb && vs0[(k + 1) % 3] == va) {
                        u = vs0[k];
                        v = vs0[(k + 1) % 3];
                        c0 = vs0[(k + 2) % 3];
                        break;
                    }
                }
                let c1 = vs1.iter().copied().find(|&x| x != u && x != v).unwrap_or(NONE);
                if c0 == NONE || c1 == NONE || c0 == c1 { continue; }
                // Check proposed flip doesn't create an existing edge or invert normal!
                let (nlo, nhi) = if c0 < c1 { (c0 as usize, c1) } else { (c1 as usize, c0) };
                if nlo < vc && hi_tri[off[nlo]..off[nlo + 1]].iter().any(|&(h, _)| h == nhi) { continue; }
                let fn0 = tri_nrm(&mesh.geom, c0, u, c1);
                let fn1 = tri_nrm(&mesh.geom, c1, v, c0);
                if dot3(fn0, n0) < 0.7 || dot3(fn1, n1) < 0.7 { continue; }
                // acos is strictly decreasing on [-1, 1]: reject non-improving flips without calling acos().
                let cur_max_cos = max_corner_cos(&mesh.geom, u, v, c0).max(max_corner_cos(&mesh.geom, v, u, c1));
                let new_max_cos = max_corner_cos(&mesh.geom, c0, u, c1).max(max_corner_cos(&mesh.geom, c1, v, c0));
                if new_max_cos < cur_max_cos && new_max_cos.acos() > cur_max_cos.acos() + 1e-4 {
                    mesh.geom.tri_indices[t0 * 3..t0 * 3 + 3].copy_from_slice(&[c0, u, c1]);
                    mesh.geom.tri_indices[t1 * 3..t1 * 3 + 3].copy_from_slice(&[c1, v, c0]);
                    tri_nrms[t0] = fn0;
                    tri_nrms[t1] = fn1;
                    flipped_tri[t0] = true;
                    flipped_tri[t1] = true;
                    flips += 1;
                    flipped.push((t0, t1));
                }
            }
        }
        total_flips += flips;
        if flips == 0 { break; }
    }
    if total_flips > 0 {
        finish_flips(mesh, carry, &flipped);
    }
    total_flips
}

/// **Edge → Un-Subdivide**: removes alternating checkerboard vertices of a regular quad grid,
/// collapsing each 4-quad star into 1 coarser quad (the exact topological inverse of subdivision!)!
pub fn unsubdivide(mesh: &mut Mesh, iterations: u32) -> EditResult {
    mesh.ensure_topology();
    for _ in 0..iterations.clamp(1, 6) {
        let topo = mesh.topo.as_ref().unwrap();
        let mut carry = Carry::new(&mesh.geom, Some(topo), &mesh.attrs);
        let vc = topo.vert_count;
        let (faces, p_off, p_corners) = extract_live_polygons_flat(topo);
        let poly_count = faces.len();
        // Flat CSR vertex->quad incidence (zero per-vertex Vec allocs); BFS derives quad-edge neighbors directly.
        let mut q_off = vec![0u32; vc + 1];
        for pi in 0..poly_count {
            let s = p_off[pi] as usize;
            let e = p_off[pi + 1] as usize;
            if e - s != 4 {
                continue;
            }
            for &u in &p_corners[s..e] {
                q_off[u as usize + 1] += 1;
            }
        }
        for v in 0..vc {
            q_off[v + 1] += q_off[v];
        }
        let total_q = q_off[vc] as usize;
        let mut q_idx: Vec<usize> = Vec::with_capacity(total_q);
        let q_ptr = q_idx.as_mut_ptr();
        let mut q_cur = q_off[..vc].to_vec();
        for pi in 0..poly_count {
            let s = p_off[pi] as usize;
            let e = p_off[pi + 1] as usize;
            if e - s != 4 {
                continue;
            }
            for &u in &p_corners[s..e] {
                let slot = q_cur[u as usize] as usize;
                q_cur[u as usize] += 1;
                unsafe {
                    q_ptr.add(slot).write(pi);
                }
            }
        }
        unsafe {
            q_idx.set_len(total_q);
        }
        // BFS 2-color the regular quad grid; color 1 interior 4-valent vertices become collapsed quad centers!
        let mut color = vec![-1i8; vc];
        let mut q = Vec::new();
        for start in 0..vc {
            if color[start] != -1 || q_off[start] == q_off[start + 1] { continue; }
            color[start] = 0;
            q.clear();
            q.push(start);
            let mut h = 0usize;
            while h < q.len() {
                let u = q[h];
                h += 1;
                let nc = 1 - color[u];
                for &pi in &q_idx[q_off[u] as usize..q_off[u + 1] as usize] {
                    let p = &p_corners[p_off[pi] as usize..p_off[pi + 1] as usize];
                    if let Some(pos) = p.iter().position(|&x| x as usize == u) {
                        for nb in [p[(pos + 3) & 3] as usize, p[(pos + 1) & 3] as usize] {
                            if color[nb] == -1 {
                                color[nb] = nc;
                                q.push(nb);
                            }
                        }
                    }
                }
            }
        }
        let mut consumed = vec![false; poly_count];
        let mut from = Vec::with_capacity(poly_count / 2 + 4);
        let mut new_offsets = Vec::with_capacity(poly_count / 2 + 5);
        new_offsets.push(0u32);
        let mut new_corners = Vec::with_capacity(p_corners.len() / 2 + 16);
        for v in 0..vc {
            let v_qs = &q_idx[q_off[v] as usize..q_off[v + 1] as usize];
            if color[v] != 1 || v_qs.len() != 4 { continue; }
            if v_qs.iter().any(|&pi| consumed[pi]) { continue; }
            // Collect the 4 opposite diagonal corner vertices in cyclic order around `v`!
            let mut ring_edges = [(0u32, 0u32); 4];
            let mut valid = true;
            for (ei, &pi) in v_qs.iter().enumerate() {
                let p = &p_corners[p_off[pi] as usize..p_off[pi + 1] as usize];
                let Some(pos) = p.iter().position(|&x| x as usize == v) else { valid = false; break; };
                let prev = p[(pos + 3) & 3];
                let next = p[(pos + 1) & 3];
                ring_edges[ei] = (next, prev);
            }
            if !valid { continue; }
            // Chain the 4 outer corners around `v` on the stack (zero alloc on rejected vertices).
            let mut used_e = [false; 4];
            used_e[0] = true;
            let mut ordered = [0u32; 4];
            ordered[0] = ring_edges[0].0;
            let mut prev_target = ring_edges[0].1;
            for slot in &mut ordered[1..] {
                if let Some(j) = (0..4).find(|&j| !used_e[j] && ring_edges[j].0 == prev_target) {
                    used_e[j] = true;
                    *slot = ring_edges[j].0;
                    prev_target = ring_edges[j].1;
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid { continue; }
            for &pi in v_qs { consumed[pi] = true; }
            let joined = [faces[v_qs[0]], faces[v_qs[1]], faces[v_qs[2]], faces[v_qs[3]]];
            carry.face_joining((new_offsets.len() - 1) as u32, &joined);
            from.push(joined[0]);
            new_corners.extend_from_slice(&ordered);
            new_offsets.push(new_corners.len() as u32);
        }
        // Keep any unconsumed faces (boundaries/non-quads) directly into flat corners.
        for (pi, &f) in faces.iter().enumerate() {
            if !consumed[pi] {
                new_corners.extend_from_slice(&p_corners[p_off[pi] as usize..p_off[pi + 1] as usize]);
                new_offsets.push(new_corners.len() as u32);
                from.push(f);
            }
        }
        // Compact remaining vertices
        let mut used_v = vec![false; vc];
        for &v in &new_corners {
            used_v[v as usize] = true;
        }
        let mut remap = vec![u32::MAX; vc];
        let mut kept = Vec::with_capacity(vc);
        let mut verts = Vec::with_capacity(vc);
        for (v, &u) in used_v.iter().enumerate() {
            if u {
                remap[v] = verts.len() as u32;
                kept.push(v as u32);
                verts.push([mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]);
            }
        }
        for v in &mut new_corners {
            *v = remap[*v as usize];
        }
        carry.keep_verts(&kept);
        carry.faces_from(from);
        rebuild_mesh_from_flat_polys(mesh, verts, new_offsets, new_corners, carry);
    }
    EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: mesh.topo.as_ref().unwrap().live_edge_count() as u32,
        face_count: mesh.topo.as_ref().unwrap().live_face_count() as u32,
        tri_count: mesh.geom.tri_count() as u32,
    }
}

/// **Select → Side of Active**: selects all vertices/edges/faces on the `+` or `-` side of `active_idx`
/// along `axis` (`0=X, 1=Y, 2=Z`)!
pub fn select_side_of_active(
    mesh: &mut Mesh,
    domain: SelectionDomain,
    active_idx: u32,
    axis: u32,
    positive_side: bool,
    threshold: f32,
) -> u32 {
    mesh.ensure_topology();
    let topo = mesh.topo.as_ref().unwrap();
    let ax = (axis as usize).min(2);
    let coord = |v: usize| -> f32 {
        match ax { 0 => mesh.geom.px[v], 1 => mesh.geom.py[v], _ => mesh.geom.pz[v] }
    };
    let matches = |val: f32, pivot: f32| -> bool {
        if positive_side { val >= pivot - threshold } else { val <= pivot + threshold }
    };
    match domain {
        SelectionDomain::Vertex => {
            if (active_idx as usize) >= topo.vert_count { return 0; }
            let piv = coord(active_idx as usize);
            mesh.attrs.vert_select.resize(topo.vert_count, false);
            mesh.attrs.vert_select.clear_all();
            for vu in topo.vert_alive.iter_ones() {
                let v = vu as usize;
                if v < topo.vert_count && matches(coord(v), piv) {
                    mesh.attrs.vert_select.set(v, true);
                }
            }
            mesh.attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            let ec = topo.edge_v0.len();
            if (active_idx as usize) >= ec { return 0; }
            let piv = 0.5 * (coord(topo.edge_v0[active_idx as usize] as usize) + coord(topo.edge_v1[active_idx as usize] as usize));
            mesh.attrs.edge_select.resize(ec, false);
            mesh.attrs.edge_select.clear_all();
            for eu in topo.edge_alive.iter_ones() {
                let e = eu as usize;
                if e >= ec { break; }
                let m = 0.5 * (coord(topo.edge_v0[e] as usize) + coord(topo.edge_v1[e] as usize));
                if matches(m, piv) { mesh.attrs.edge_select.set(e, true); }
            }
            mesh.attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            let fc = topo.face_first_he.len();
            if (active_idx as usize) >= fc { return 0; }
            let face_c = |f: usize| -> f32 {
                let start = topo.face_first_he[f];
                if start == NONE { return 0.0; }
                let (mut s, mut n, mut cur) = (0.0f32, 0u32, start);
                loop {
                    s += coord(topo.he_origin[cur as usize] as usize);
                    n += 1;
                    cur = topo.he_next[cur as usize];
                    if cur == start || cur == NONE || n > 256 { break; }
                }
                s / n.max(1) as f32
            };
            let piv = face_c(active_idx as usize);
            mesh.attrs.face_select.resize(fc, false);
            mesh.attrs.face_select.clear_all();
            for fu in topo.face_alive.iter_ones() {
                let f = fu as usize;
                if f < fc && matches(face_c(f), piv) {
                    mesh.attrs.face_select.set(f, true);
                }
            }
            mesh.attrs.face_select.count_ones() as u32
        }
    }
}

// ============================================================================
// 4. Sculpt Mask / Face Sets & UV Menu Completions
// ============================================================================

/// **Sculpt → Mask → Sharpen Mask / Increase-Decrease Contrast**: pushes mask values smoothly toward 0 or 1!
pub fn mask_sharpen(mesh: &mut Mesh, contrast: f32) -> u32 {
    let vc = mesh.geom.vertex_count();
    let Some(AttrColumn::F32(m)) = mesh.attrs.get_mut(AttrDomain::Vertex, semantic::SCULPT_MASK) else { return 0; };
    let gain = 1.0 + contrast.clamp(-0.9, 5.0);
    if m.len() >= 16_384 {
        let len = m.len();
        let mp = m.as_mut_ptr() as usize;
        parallel_for(len, 4096, |s, e| unsafe {
            let dst = mp as *mut f32;
            for i in s..e {
                let v = *dst.add(i);
                *dst.add(i) = ((v - 0.5) * gain + 0.5).clamp(0.0, 1.0);
            }
        });
    } else {
        for v in m.iter_mut() {
            *v = ((*v - 0.5) * gain + 0.5).clamp(0.0, 1.0);
        }
    }
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::MASK.union(DirtyFlags::RENDER_PACKED));
    vc as u32
}

/// **Sculpt → Face Sets → Face Set from Masked**: assigns `new_face_set_id` to every face whose vertices average `mask >= threshold`!
pub fn face_set_from_masked(mesh: &mut Mesh, threshold: f32, new_face_set_id: i32) -> u32 {
    mesh.ensure_topology();
    let fc = mesh.topo.as_ref().unwrap().face_first_he.len();
    mesh.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, fc);
    let fs_key = (AttrDomain::Face, semantic::FACE_SET.to_string());
    let Some(mut fs_col) = mesh.attrs.columns.remove(&fs_key) else {
        return 0;
    };
    let mask = mesh.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).unwrap_or(&[]);
    let mut updated = 0u32;
    let topo = mesh.topo.as_ref().unwrap();
    if let AttrColumn::I32(ref mut fs) = fs_col {
        for fid in topo.face_alive.iter_ones() {
            let f = fid as usize;
            let start = topo.face_first_he[f];
            if start == NONE {
                continue;
            }
            let mut sum = 0.0f32;
            let mut n = 0u32;
            let mut cur = start;
            loop {
                let v = topo.he_origin[cur as usize] as usize;
                sum += mask.get(v).copied().unwrap_or(0.0);
                n += 1;
                cur = topo.he_next[cur as usize];
                if cur == start || cur == NONE || n > 256 {
                    break;
                }
            }
            if n >= 3 && sum / (n as f32) >= threshold {
                fs[f] = new_face_set_id;
                updated += 1;
            }
        }
    }
    mesh.attrs.columns.insert(fs_key, fs_col);
    updated
}

/// **Sculpt → Face Sets → Extract Face Set**: extracts all triangles belonging to `face_set_id` as a standalone `Mesh`!
pub fn face_set_extract(mesh: &Mesh, face_set_id: i32) -> Option<Mesh> {
    let fs = match mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) {
        Some(AttrColumn::I32(v)) => v,
        _ => return None,
    };
    let tris: Vec<usize> = (0..mesh.geom.tri_count())
        .filter(|&t| {
            let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            fs.get(fid).copied().unwrap_or(0) == face_set_id
        })
        .collect();
    if tris.is_empty() { return None; }
    Some(extract_submesh(mesh, &format!("{}_faceset_{face_set_id}", mesh.name), &tris))
}

/// **UV → Rip UVs**: offsets selected face-corner UVs by `delta_uv` cleanly in corner domain (detaching them from neighbors)!
pub fn uv_rip_corners(mesh: &mut Mesh, selected_corners: &[u32], delta_uv: [f32; 2]) -> usize {
    let mut uvs = crate::uv_ext::ensure_corner_uvs(&mesh.geom, &mut mesh.attrs);
    let mut moved = 0usize;
    for &c in selected_corners {
        let cu = c as usize;
        if cu < uvs.len() {
            uvs[cu][0] += delta_uv[0];
            uvs[cu][1] += delta_uv[1];
            moved += 1;
        }
    }
    crate::uv_ext::store_corner_uvs(&mesh.geom, &mut mesh.attrs, &mut mesh.dirty, uvs);
    moved
}

/// **UV → Randomize Islands**: applies deterministic random translation, rotation, and scale per UV island!
pub fn uv_randomize_islands(
    mesh: &mut Mesh,
    max_offset: [f32; 2],
    max_rot_rad: f32,
    scale_range: [f32; 2],
    seed: u32,
) -> usize {
    let islands = crate::uv::extract_uv_islands(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let mut uvs = crate::uv_ext::ensure_corner_uvs(&mesh.geom, &mut mesh.attrs);
    let rand01 = |k: u32| -> f32 {
        let mut x = k.wrapping_mul(747_796_405) ^ seed.wrapping_mul(2_891_336_453);
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        (x as f32) / (u32::MAX as f32)
    };
    for (ii, isl) in islands.iter().enumerate() {
        let base = (ii as u32) * 7 + 1;
        let dx = (rand01(base) * 2.0 - 1.0) * max_offset[0];
        let dy = (rand01(base + 1) * 2.0 - 1.0) * max_offset[1];
        let ang = (rand01(base + 2) * 2.0 - 1.0) * max_rot_rad;
        let sc = scale_range[0] + rand01(base + 3) * (scale_range[1] - scale_range[0]);
        let (sn, cs) = ang.sin_cos();
        let (mut cu, mut cv, mut cnt) = (0.0f32, 0.0f32, 0u32);
        for &t in &isl.tris {
            for k in 0..3 {
                let p = uvs[t as usize * 3 + k];
                cu += p[0]; cv += p[1]; cnt += 1;
            }
        }
        if cnt == 0 { continue; }
        cu /= cnt as f32;
        cv /= cnt as f32;
        for &t in &isl.tris {
            for k in 0..3 {
                let idx = t as usize * 3 + k;
                let rx = (uvs[idx][0] - cu) * sc;
                let ry = (uvs[idx][1] - cv) * sc;
                uvs[idx] = [cu + rx * cs - ry * sn + dx, cv + rx * sn + ry * cs + dy];
            }
        }
    }
    crate::uv_ext::store_corner_uvs(&mesh.geom, &mut mesh.attrs, &mut mesh.dirty, uvs);
    islands.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{make_cube, make_uv_sphere};

    fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    fn assert_planar_snapped(mesh: &Mesh, axis_mask: u32, origin: [f32; 3], tol: f32, label: &str) {
        let vc = mesh.geom.vertex_count();
        for ax in 0..3usize {
            if (axis_mask & (1 << ax)) == 0 {
                continue;
            }
            for v in 0..vc {
                let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
                let mut mp = p;
                mp[ax] = 2.0 * origin[ax] - p[ax];
                let min_d = (0..vc)
                    .map(|u| dist([mesh.geom.px[u], mesh.geom.py[u], mesh.geom.pz[u]], mp))
                    .fold(f32::INFINITY, f32::min);
                assert!(min_d <= tol, "{label}: vertex {v} missing mirror on axis {ax} (min_d={min_d})");
            }
        }
    }

    fn assert_radial_snapped(mesh: &Mesh, radial_axis: u32, radial_count: u32, origin: [f32; 3], tol: f32, label: &str) {
        let vc = mesh.geom.vertex_count();
        let alpha = std::f32::consts::TAU / radial_count as f32;
        for v in 0..vc {
            let rel = [
                mesh.geom.px[v] - origin[0],
                mesh.geom.py[v] - origin[1],
                mesh.geom.pz[v] - origin[2],
            ];
            for k in 1..radial_count {
                let r_rel = rotate_radial(radial_axis, rel, k as f32 * alpha);
                let target = [r_rel[0] + origin[0], r_rel[1] + origin[1], r_rel[2] + origin[2]];
                let min_d = (0..vc)
                    .map(|u| dist([mesh.geom.px[u], mesh.geom.py[u], mesh.geom.pz[u]], target))
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    min_d <= tol,
                    "{label}: vertex {v} missing radial counterpart k={k}/{radial_count} (min_d={min_d})"
                );
            }
        }
    }

    #[test]
    fn snap_to_symmetry_single_plane_x_y_z_and_undo() {
        for ax in 0..3u32 {
            let mut mesh = make_cube(2.0);
            for v in 0..mesh.geom.vertex_count() {
                let c = match ax { 0 => mesh.geom.px[v], 1 => mesh.geom.py[v], _ => mesh.geom.pz[v] };
                if c < 0.0 {
                    mesh.geom.px[v] += 0.012;
                    mesh.geom.py[v] -= 0.008;
                    mesh.geom.pz[v] += 0.006;
                }
            }
            let before_px = mesh.geom.px.clone();
            let snapped = mesh.snap_to_symmetry_with_symmetry(1u32 << ax, 1, 1, [0.0; 3], 0.05, 1.0, true);
            assert!(snapped > 0, "axis {ax}: expected snapped vertices");
            assert_planar_snapped(&mesh, 1u32 << ax, [0.0; 3], 1e-5, &format!("snap axis {ax}"));
            assert!(mesh.undo(), "axis {ax}: expected single undo");
            assert_eq!(mesh.geom.px, before_px, "axis {ax}: undo must restore positions");
        }
    }

    #[test]
    fn snap_to_symmetry_multi_plane_xy_and_xyz_with_nonzero_origin() {
        let origin = [2.0, -1.0, 0.5];
        for (mask, pos_to_neg, name) in [
            (0b011u32, true, "XY pos->neg"),
            (0b011u32, false, "XY avg"),
            (0b111u32, true, "XYZ pos->neg"),
            (0b111u32, false, "XYZ avg"),
        ] {
            let mut mesh = make_cube(2.0);
            for v in 0..mesh.geom.vertex_count() {
                mesh.geom.px[v] += origin[0] + (v as f32 * 0.003 - 0.01);
                mesh.geom.py[v] += origin[1] + ((v % 3) as f32 * 0.004 - 0.005);
                mesh.geom.pz[v] += origin[2] + ((v % 2) as f32 * 0.005 - 0.002);
            }
            let snapped = mesh.snap_to_symmetry_with_symmetry(mask, 1, 1, origin, 0.08, 1.0, pos_to_neg);
            assert!(snapped > 0, "{name}: expected snapped vertices");
            assert_planar_snapped(&mesh, mask, origin, 1e-4, name);
        }
    }

    #[test]
    fn snap_to_symmetry_rotational_3_fold_and_6_fold_around_y_and_z() {
        let origin = [-0.5, 1.25, 0.75];
        for &n_fold in &[3u32, 6u32] {
            for &pos_to_neg in &[true, false] {
                // Around Y (axis 1) with non-zero origin
                let mut mesh_y = make_uv_sphere(1.0, 36, 12);
                let alpha = std::f32::consts::TAU / n_fold as f32;
                for v in 0..mesh_y.geom.vertex_count() {
                    let p = [mesh_y.geom.px[v], mesh_y.geom.py[v], mesh_y.geom.pz[v]];
                    let (u, vc_c, _) = to_radial_frame(1, p);
                    let r = (u * u + vc_c * vc_c).sqrt();
                    let ang = vc_c.atan2(u).rem_euclid(std::f32::consts::TAU);
                    if r < 1e-4 {
                        // Slightly nudge pole off-axis so axis-snap is exercised!
                        mesh_y.geom.px[v] += 0.01;
                        mesh_y.geom.pz[v] -= 0.008;
                    } else if ang > alpha + 0.05 {
                        mesh_y.geom.px[v] += 0.012;
                        mesh_y.geom.py[v] -= 0.007;
                        mesh_y.geom.pz[v] += 0.009;
                    }
                    mesh_y.geom.px[v] += origin[0];
                    mesh_y.geom.py[v] += origin[1];
                    mesh_y.geom.pz[v] += origin[2];
                }
                let snapped = mesh_y.snap_to_symmetry_with_symmetry(0, 1, n_fold, origin, 0.06, 1.0, pos_to_neg);
                assert!(snapped > 0, "{n_fold}x Y (pos_to_neg={pos_to_neg}): expected snapped vertices");
                assert_radial_snapped(
                    &mesh_y,
                    1,
                    n_fold,
                    origin,
                    1e-4,
                    &format!("snap {n_fold}x Y (pos_to_neg={pos_to_neg})"),
                );
            }

            // Around Z (axis 2): perturb both primary and non-primary sectors within Voronoi half-spacing
            let mut mesh_z = make_uv_sphere(1.0, 36, 12);
            for v in 0..mesh_z.geom.vertex_count() {
                let x = mesh_z.geom.px[v];
                let y = mesh_z.geom.py[v];
                let z = mesh_z.geom.pz[v];
                mesh_z.geom.px[v] = x;
                mesh_z.geom.py[v] = -z;
                mesh_z.geom.pz[v] = y;
                if mesh_z.geom.px[v] < 0.0 {
                    mesh_z.geom.px[v] += 0.005;
                    mesh_z.geom.py[v] -= 0.005;
                }
            }
            let snapped = mesh_z.snap_to_symmetry_with_symmetry(0, 2, n_fold, [0.0; 3], 0.04, 1.0, true);
            assert!(snapped > 0, "{n_fold}x Z: expected snapped vertices");
            assert_radial_snapped(&mesh_z, 2, n_fold, [0.0; 3], 1e-4, &format!("snap {n_fold}x Z"));
        }
    }

    #[test]
    fn spherize_then_dragged_scale_undo_restores_exact_normals() {
        let mut mesh = make_cube(2.0);
        mesh.subdivide_catmull_clark(2);
        mesh.begin_edit();
        assert!(mesh.spherize_normals([0.0; 3], 1.0) > 0);
        mesh.end_edit();
        assert!(own_normals::codes(&mesh.geom, &mesh.attrs).is_some());
        let expected = mesh.shown_corner_normals();

        // Simulate "values dragged in a field": VertexPositionsDelta scale along Y.
        let mat = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.5, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        assert!(mesh.transform_selected_mat4(&mat) > 0);
        let scaled = mesh.shown_corner_normals();
        assert!(
            expected.iter().zip(&scaled).any(|(a, b)| dot3(*a, *b) < 0.999),
            "custom normals must bend with scale"
        );

        assert!(mesh.undo(), "undo scale");
        let after_undo = mesh.shown_corner_normals();
        for (a, b) in expected.iter().zip(&after_undo) {
            assert!(dot3(*a, *b) > 0.9999, "normal mismatch after undo: wanted {a:?}, got {b:?}");
        }

        assert!(mesh.redo(), "redo scale");
        let after_redo = mesh.shown_corner_normals();
        for (a, b) in scaled.iter().zip(&after_redo) {
            assert!(dot3(*a, *b) > 0.9999, "normal mismatch after redo: wanted {a:?}, got {b:?}");
        }
    }

    #[test]
    fn smooth_weighted_and_reset_normals_preserve_undo_across_sculpt() {
        let mut mesh = make_cube(2.0);
        mesh.subdivide_catmull_clark(2);
        let initial = mesh.shown_corner_normals();

        mesh.begin_edit();
        assert!(mesh.smooth_normals(0.5, 2) > 0);
        mesh.end_edit();
        let smoothed = mesh.shown_corner_normals();

        // Sculpt stroke pushes a SculptPositions entry (overwriting geom.nx/ny/nz on do & undo).
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(false);
        mesh.begin_sculpt_stroke(crate::BrushKind::Flatten, [0.0, 0.0, 1.0]);
        let params = crate::BrushParams {
            kind: crate::BrushKind::Flatten,
            radius: 0.6,
            strength: 0.5,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], params);
        mesh.end_sculpt_stroke();
        mesh.set_mode(crate::MeshMode::Edit);

        assert!(mesh.undo(), "undo sculpt stroke");
        let after_undo_sculpt = mesh.shown_corner_normals();
        for (a, b) in smoothed.iter().zip(&after_undo_sculpt) {
            assert!(dot3(*a, *b) > 0.9999, "smooth_normals lost after sculpt undo: wanted {a:?}, got {b:?}");
        }

        mesh.begin_edit();
        assert!(mesh.compute_weighted_normals(WeightedNormalMode::FaceArea, 1.0) > 0);
        mesh.end_edit();
        let weighted = mesh.shown_corner_normals();

        mesh.begin_edit();
        reset_normals(&mut mesh);
        mesh.end_edit();
        assert!(own_normals::codes(&mesh.geom, &mesh.attrs).is_none());
        let reset = mesh.shown_corner_normals();
        for (a, b) in initial.iter().zip(&reset) {
            assert!(dot3(*a, *b) > 0.9999, "reset_normals must match initial shading: wanted {a:?}, got {b:?}");
        }

        assert!(mesh.undo(), "undo reset normals");
        let after_undo_reset = mesh.shown_corner_normals();
        for (a, b) in weighted.iter().zip(&after_undo_reset) {
            assert!(dot3(*a, *b) > 0.9999, "undo reset must restore weighted normals: wanted {a:?}, got {b:?}");
        }
    }

    #[test]
    fn sculpt_undo_restores_exact_aabb_and_smooth_normals_do_not_corrupt_sculpt_mode() {
        let mut mesh = make_cube(2.0);
        mesh.subdivide_catmull_clark(2);
        mesh.geom.recompute_aabb();
        let before_aabb = mesh.geom.aabb;

        // smooth_normals stores custom normals in own_normals without mutating geom.nx/ny/nz.
        let geom_n_before: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
            .map(|i| [mesh.geom.nx[i], mesh.geom.ny[i], mesh.geom.nz[i]])
            .collect();
        mesh.begin_edit();
        assert!(mesh.smooth_normals(0.5, 2) > 0);
        mesh.end_edit();
        for (i, n) in geom_n_before.iter().enumerate() {
            assert_eq!(
                [mesh.geom.nx[i], mesh.geom.ny[i], mesh.geom.nz[i]],
                *n,
                "smooth_normals must not mutate geometric vertex normal {i}"
            );
        }

        // Sculpt Draw pushes vertices outward; undo must restore exact geom.aabb and SurfaceRenderCache bounds.
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(false);
        let mut cache = crate::viewport::SurfaceRenderCache::default();
        cache.sync_changes(&mut mesh);
        mesh.begin_sculpt_stroke(crate::BrushKind::Draw, [0.0, 0.0, 1.0]);
        let params = crate::BrushParams {
            kind: crate::BrushKind::Draw,
            radius: 0.8,
            strength: 0.6,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, before_aabb.max[2]], [0.0, 0.0, 1.0], params);
        mesh.end_sculpt_stroke();
        cache.sync_changes(&mut mesh);
        assert!(cache.bounds_max[2] > before_aabb.max[2] + 0.01, "sculpt must expand +Z");

        // Also test patched topology-change undo path (Mix 40): bump topology_generation across undo.
        mesh.dirty.topology_generation = mesh.dirty.topology_generation.wrapping_add(1);
        assert!(mesh.undo(), "undo sculpt Draw");
        cache.sync_changes(&mut mesh);
        for axis in 0..3 {
            assert!(
                (mesh.geom.aabb.min[axis] - before_aabb.min[axis]).abs() < 1e-5
                    && (mesh.geom.aabb.max[axis] - before_aabb.max[axis]).abs() < 1e-5,
                "sculpt undo must restore exact geom.aabb on axis {axis}: wanted {:?}..{:?}, got {:?}..{:?}",
                before_aabb.min,
                before_aabb.max,
                mesh.geom.aabb.min,
                mesh.geom.aabb.max
            );
            assert!(
                (cache.bounds_min[axis] - before_aabb.min[axis]).abs() < 1e-5
                    && (cache.bounds_max[axis] - before_aabb.max[axis]).abs() < 1e-5,
                "patched sculpt undo must shrink SurfaceRenderCache bounds on axis {axis}: wanted {:?}..{:?}, got {:?}..{:?}",
                before_aabb.min,
                before_aabb.max,
                cache.bounds_min,
                cache.bounds_max
            );
        }
    }

    #[test]
    fn beautify_fill_invalidates_adjacency_before_subsequent_sculpt_normals() {
        let mut mesh = make_cube(2.0);
        mesh.subdivide_catmull_clark(2);
        // Slightly deform so beautify_fill flips diagonals.
        for v in 0..mesh.geom.vertex_count() {
            if mesh.geom.pz[v] > 0.3 {
                mesh.geom.px[v] += mesh.geom.py[v] * 0.35;
                mesh.geom.pz[v] += 0.15 * (mesh.geom.px[v] * mesh.geom.px[v]);
            }
        }
        mesh.geom.recompute_normals_full();
        mesh.geom.ensure_vert_tris();
        assert!(mesh.geom.adjacency.vert_tris_valid);

        mesh.begin_edit();
        let flips = beautify_fill(&mut mesh, 1.2, 4);
        mesh.end_edit();
        assert!(flips > 0, "expected beautify_fill to flip at least one diagonal");
        assert!(!mesh.geom.adjacency.vert_tris_valid, "finish_flips must invalidate vert_tris");

        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(false);
        mesh.begin_sculpt_stroke(crate::BrushKind::ClayStrips, [0.0, 0.0, 1.0]);
        let params = crate::BrushParams {
            kind: crate::BrushKind::ClayStrips,
            radius: 0.7,
            strength: 0.4,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], params);
        mesh.end_sculpt_stroke();

        let sculpt_n: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
            .map(|i| [mesh.geom.nx[i], mesh.geom.ny[i], mesh.geom.nz[i]])
            .collect();
        mesh.geom.recompute_normals_full();
        for (i, a) in sculpt_n.iter().enumerate() {
            let b = [mesh.geom.nx[i], mesh.geom.ny[i], mesh.geom.nz[i]];
            assert!(
                dot3(*a, b) > 0.9999,
                "post-beautify sculpt normal diverged at vertex {i}: sculpt={a:?} vs full={b:?}"
            );
        }
    }
}
