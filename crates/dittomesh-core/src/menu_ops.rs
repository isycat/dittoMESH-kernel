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

use std::collections::{HashMap, HashSet};

use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
use crate::carry::Carry;
use crate::dirty::DirtyFlags;
use crate::edit::EditResult;
use crate::edit_b5;
use crate::geometry::GeometryStore;
use crate::own_normals;
use crate::pool::parallel_for;
use crate::scene::Mesh;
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

/// Puts a mesh of these polygons in place of the old one. The faces of `carry` are numbered as `polys`.
fn rebuild_mesh_from_polys(mesh: &mut Mesh, verts: Vec<[f32; 3]>, polys: Vec<Vec<u32>>, carry: Carry) -> EditResult {
    let topo = mesh.topo.as_mut().expect("the caller has built the topology");
    let res = edit_b5::rebuild_from_polys(&mut mesh.geom, topo, &mut mesh.attrs, &mut mesh.pbvh, &mut mesh.dirty, verts, polys, carry);
    mesh.ray_bvh.invalidate();
    res
}

fn extract_live_polygons(topo: &HalfEdgeMesh) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    for f in topo.face_alive.iter_ones() {
        let fu = f as usize;
        let start = topo.face_first_he[fu];
        if start == NONE { continue; }
        let mut verts = Vec::new();
        let mut cur = start;
        let mut guard = 0usize;
        loop {
            verts.push(topo.he_origin[cur as usize]);
            cur = topo.he_next[cur as usize];
            guard += 1;
            if cur == start || cur == NONE || guard > 512 { break; }
        }
        if verts.len() >= 3 {
            out.push((f, verts));
        }
    }
    out
}

// ============================================================================
// 1. Normals & Shading Menu (`Alt+N` + Object/Face Shading)
// ============================================================================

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
        let fnrm = [cr[0] / area2, cr[1] / area2, cr[2] / area2];
        let area_w = (0.5 * area2).powf(pw);

        for k in 0..3 {
            let p = pts[k];
            let u = norm3(sub3(pts[(k + 1) % 3], p));
            let v = norm3(sub3(pts[(k + 2) % 3], p));
            let ang = dot3(u, v).clamp(-1.0, 1.0).acos().max(1e-4);
            let w = match mode {
                WeightedNormalMode::FaceArea => area_w,
                WeightedNormalMode::CornerAngle => ang.powf(pw),
                WeightedNormalMode::AreaAndAngle => area_w * ang,
            };
            let vi = ids[k];
            ax[vi] += fnrm[0] * w;
            ay[vi] += fnrm[1] * w;
            az[vi] += fnrm[2] * w;
        }
    }

    g.nx.resize(vc, 0.0);
    g.ny.resize(vc, 1.0);
    g.nz.resize(vc, 0.0);
    let nxp = g.nx.as_mut_ptr() as usize;
    let nyp = g.ny.as_mut_ptr() as usize;
    let nzp = g.nz.as_mut_ptr() as usize;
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
            }
        }
    });
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "use_custom_normals", AttrType::U32, 1) {
        col[0] = 1;
    }
    mesh.dirty.attribute_generation += 1;
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
    vc as u32
}

/// **Mesh → Normals → Smooth Vectors**: blends each vertex normal with its 1-ring neighbors!
pub fn smooth_normals(mesh: &mut Mesh, factor: f32, iterations: u32) -> u32 {
    mesh.geom.ensure_adjacency();
    let vc = mesh.geom.vertex_count();
    if vc == 0 { return 0; }
    let f = factor.clamp(0.0, 1.0);
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut nx = mesh.geom.nx.clone();
    let mut ny = mesh.geom.ny.clone();
    let mut nz = mesh.geom.nz.clone();
    let mut count = 0u32;

    for _ in 0..iterations.clamp(1, 32) {
        count = 0;
        for v in 0..vc {
            if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
            let nbs = mesh.geom.adjacency.neighbors_of(v as u32);
            if nbs.is_empty() { continue; }
            let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
            for &nb in nbs {
                let nu = nb as usize;
                sx += mesh.geom.nx[nu];
                sy += mesh.geom.ny[nu];
                sz += mesh.geom.nz[nu];
            }
            let avg = norm3([sx, sy, sz]);
            let blended = norm3([
                mesh.geom.nx[v] + (avg[0] - mesh.geom.nx[v]) * f,
                mesh.geom.ny[v] + (avg[1] - mesh.geom.ny[v]) * f,
                mesh.geom.nz[v] + (avg[2] - mesh.geom.nz[v]) * f,
            ]);
            nx[v] = blended[0];
            ny[v] = blended[1];
            nz[v] = blended[2];
            count += 1;
        }
        mesh.geom.nx.copy_from_slice(&nx);
        mesh.geom.ny.copy_from_slice(&ny);
        mesh.geom.nz.copy_from_slice(&nz);
    }
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "use_custom_normals", AttrType::U32, 1) {
        col[0] = 1;
    }
    mesh.dirty.attribute_generation += 1;
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
    count
}

/// **Mesh → Normals → Spherize Normals**: blends vertex normals radially outward from `center` (foliage/stylized shading!).
pub fn spherize_normals(mesh: &mut Mesh, center: [f32; 3], factor: f32) -> u32 {
    let vc = mesh.geom.vertex_count();
    let f = factor.clamp(0.0, 1.0);
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut cnt = 0u32;
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        let radial = norm3([mesh.geom.px[v] - center[0], mesh.geom.py[v] - center[1], mesh.geom.pz[v] - center[2]]);
        let n = norm3([
            mesh.geom.nx[v] + (radial[0] - mesh.geom.nx[v]) * f,
            mesh.geom.ny[v] + (radial[1] - mesh.geom.ny[v]) * f,
            mesh.geom.nz[v] + (radial[2] - mesh.geom.nz[v]) * f,
        ]);
        mesh.geom.nx[v] = n[0];
        mesh.geom.ny[v] = n[1];
        mesh.geom.nz[v] = n[2];
        cnt += 1;
    }
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Mesh, "use_custom_normals", AttrType::U32, 1) {
        col[0] = 1;
    }
    mesh.dirty.attribute_generation += 1;
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED));
    cnt
}

/// **Face → Shade Smooth / Shade Flat**: sets per-face smooth shading flag (`FACE_SMOOTH`) on selected (or all) faces.
pub fn shade_faces(mesh: &mut Mesh, smooth: bool) -> u32 {
    mesh.ensure_topology();
    let fc = mesh.topo.as_ref().unwrap().face_first_he.len();
    let any_sel = mesh.attrs.face_select.count_ones() > 0;
    let face_sel = mesh.attrs.face_select.clone();
    let mut updated = 0u32;
    if let AttrColumn::U32(col) = mesh.attrs.ensure_column(AttrDomain::Face, "face_smooth", AttrType::U32, fc) {
        let val = if smooth { 1u32 } else { 0u32 };
        for f in 0..fc {
            if !any_sel || face_sel.get(f) {
                col[f] = val;
                updated += 1;
            }
        }
    }
    // What the model came with gives way to what was asked for.
    let faces = &mesh.geom.tri_to_face;
    own_normals::forget_triangles(&mut mesh.attrs, |t| !any_sel || faces.get(t).is_some_and(|&f| face_sel.get(f as usize)));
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
    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let mut used = vec![false; mesh.geom.vertex_count()];
    for (_, p) in &polys {
        for &v in p {
            if (v as usize) < used.len() { used[v as usize] = true; }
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
    carry.faces_from(polys.iter().map(|&(f, _)| f).collect());
    let new_polys: Vec<Vec<u32>> = polys
        .into_iter()
        .map(|(_, p)| p.into_iter().map(|v| remap[v as usize]).collect())
        .collect();
    rebuild_mesh_from_polys(mesh, new_verts, new_polys, carry)
}

/// **Mesh → Clean Up → Make Planar Faces**: iteratively projects non-planar quad/n-gon vertices
/// onto their best-fit Newell face planes!
pub fn make_planar_faces(mesh: &mut Mesh, factor: f32, iterations: u32) -> u32 {
    mesh.ensure_topology();
    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let any_sel = mesh.attrs.face_select.count_ones() > 0;
    let f = factor.clamp(0.0, 1.0);
    let vc = mesh.geom.vertex_count();
    let mut acc = vec![[0.0f32; 3]; vc];
    let mut cnt = vec![0u32; vc];
    let mut moved = 0u32;

    for _ in 0..iterations.clamp(1, 64) {
        acc.fill([0.0; 3]);
        cnt.fill(0);
        for (fid, verts) in &polys {
            if verts.len() < 4 { continue; }
            if any_sel && !mesh.attrs.face_select.get(*fid as usize) { continue; }
            let n = verts.len();
            let mut c = [0.0f32; 3];
            let mut nrm = [0.0f32; 3];
            for i in 0..n {
                let a = verts[i] as usize;
                let b = verts[(i + 1) % n] as usize;
                let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
                let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
                c[0] += pa[0]; c[1] += pa[1]; c[2] += pa[2];
                // Newell's method exact best-fit normal!
                nrm[0] += (pa[1] - pb[1]) * (pa[2] + pb[2]);
                nrm[1] += (pa[2] - pb[2]) * (pa[0] + pb[0]);
                nrm[2] += (pa[0] - pb[0]) * (pa[1] + pb[1]);
            }
            let inv = 1.0 / n as f32;
            c = [c[0] * inv, c[1] * inv, c[2] * inv];
            let nrm = norm3(nrm);
            for &v in verts {
                let vu = v as usize;
                let p = [mesh.geom.px[vu], mesh.geom.py[vu], mesh.geom.pz[vu]];
                let dist = dot3(sub3(p, c), nrm);
                acc[vu][0] -= nrm[0] * dist;
                acc[vu][1] -= nrm[1] * dist;
                acc[vu][2] -= nrm[2] * dist;
                cnt[vu] += 1;
            }
        }
        moved = 0;
        for v in 0..vc {
            if cnt[v] > 0 {
                let s = f / cnt[v] as f32;
                mesh.geom.px[v] += acc[v][0] * s;
                mesh.geom.py[v] += acc[v][1] * s;
                mesh.geom.pz[v] += acc[v][2] * s;
                moved += 1;
            }
        }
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

#[inline]
fn rotate_radial(radial_axis: u32, p: [f32; 3], angle_rad: f32) -> [f32; 3] {
    let (u, v, w) = to_radial_frame(radial_axis, p);
    let (s, c) = angle_rad.sin_cos();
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
    let cell = threshold.max(1e-4);
    let inv_c = 1.0 / cell;

    mesh.push_undo_snapshot("Snap to Symmetry");

    let mut snapped = 0u32;

    let active_axes: Vec<usize> = (0..3).filter(|&ax| (planar_mask & (1 << ax)) != 0).collect();
    if !active_axes.is_empty() {
        let passes = if active_axes.len() > 1 { 2 } else { 1 };
        for _ in 0..passes {
            for &ax in &active_axes {
                let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(vc);
                for v in 0..vc {
                    let rx = mesh.geom.px[v] - o[0];
                    let ry = mesh.geom.py[v] - o[1];
                    let rz = mesh.geom.pz[v] - o[2];
                    let k = (
                        (rx * inv_c).floor() as i32,
                        (ry * inv_c).floor() as i32,
                        (rz * inv_c).floor() as i32,
                    );
                    grid.entry(k).or_default().push(v);
                }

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
                    let cx = (mp[0] * inv_c).floor() as i32;
                    let cy = (mp[1] * inv_c).floor() as i32;
                    let cz = (mp[2] * inv_c).floor() as i32;
                    let mut best_u = usize::MAX;
                    let mut best_d2 = th2;
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if let Some(list) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                    for &u in list {
                                        if u == v || visited[u] {
                                            continue;
                                        }
                                        let d2 = (mesh.geom.px[u] - o[0] - mp[0]).powi(2)
                                            + (mesh.geom.py[u] - o[1] - mp[1]).powi(2)
                                            + (mesh.geom.pz[u] - o[2] - mp[2]).powi(2);
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            best_u = u;
                                        }
                                    }
                                }
                            }
                        }
                    }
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

        let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(vc);
        for v in 0..vc {
            let rx = mesh.geom.px[v] - o[0];
            let ry = mesh.geom.py[v] - o[1];
            let rz = mesh.geom.pz[v] - o[2];
            let k = (
                (rx * inv_c).floor() as i32,
                (ry * inv_c).floor() as i32,
                (rz * inv_c).floor() as i32,
            );
            grid.entry(k).or_default().push(v);
        }

        // Prioritize vertices in the canonical sector [0, 2pi/N) as orbit sources.
        let mut order: Vec<usize> = (0..vc).collect();
        order.sort_by_key(|&v| {
            let p = [mesh.geom.px[v] - o[0], mesh.geom.py[v] - o[1], mesh.geom.pz[v] - o[2]];
            let (u, vc_coord, _) = to_radial_frame(r_ax, p);
            let ang = vc_coord.atan2(u).rem_euclid(std::f32::consts::TAU);
            if ang <= alpha + 1e-5 { 0u8 } else { 1u8 }
        });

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
                let expected = rotate_radial(r_ax, p, k as f32 * alpha);
                let cx = (expected[0] * inv_c).floor() as i32;
                let cy = (expected[1] * inv_c).floor() as i32;
                let cz = (expected[2] * inv_c).floor() as i32;
                let mut best_u = usize::MAX;
                let mut best_d2 = th2;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(list) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &cand in list {
                                    if cand == v || visited[cand] || orbit.iter().any(|&(_, idx)| idx == cand) {
                                        continue;
                                    }
                                    let d2 = (mesh.geom.px[cand] - o[0] - expected[0]).powi(2)
                                        + (mesh.geom.py[cand] - o[1] - expected[1]).powi(2)
                                        + (mesh.geom.pz[cand] - o[2] - expected[2]).powi(2);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_u = cand;
                                    }
                                }
                            }
                        }
                    }
                }
                if best_u != usize::MAX {
                    orbit.push((k, best_u));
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
                    let unrot = rotate_radial(r_ax, pi, -(k as f32 * alpha));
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
                let target = rotate_radial(r_ax, canon, k as f32 * alpha);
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
    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let mut verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    let mut used_unsel = vec![false; verts.len()];
    for (fid, p) in &polys {
        if !mesh.attrs.face_select.get(*fid as usize) {
            for &v in p { used_unsel[v as usize] = true; }
        }
    }
    let mut dup_map: HashMap<u32, u32> = HashMap::new();
    let mut new_polys = Vec::with_capacity(polys.len());
    carry.faces_from(polys.iter().map(|&(f, _)| f).collect());
    for (fid, p) in polys {
        if mesh.attrs.face_select.get(fid as usize) {
            let np = p
                .into_iter()
                .map(|v| {
                    if used_unsel[v as usize] {
                        *dup_map.entry(v).or_insert_with(|| {
                            let id = verts.len() as u32;
                            verts.push(verts[v as usize]);
                            carry.vert(id, &[(v, 1.0)]);
                            id
                        })
                    } else {
                        v
                    }
                })
                .collect();
            new_polys.push(np);
        } else {
            new_polys.push(p);
        }
    }
    rebuild_mesh_from_polys(mesh, verts, new_polys, carry)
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
    let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
    for t in 0..tc {
        let r = find(&mut parent, mesh.geom.tri_indices[t * 3]);
        groups.entry(r).or_default().push(t);
    }
    let mut out = Vec::with_capacity(groups.len());
    for (gi, (_, tris)) in groups.into_iter().enumerate() {
        out.push(extract_submesh(mesh, &format!("{}_part_{gi}", mesh.name), &tris));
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
    let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
    for t in 0..tc {
        let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
        let mat = mat_col.and_then(|m| m.get(fid).copied()).unwrap_or(0);
        groups.entry(mat).or_default().push(t);
    }
    let mut keys: Vec<u32> = groups.keys().copied().collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| extract_submesh(mesh, &format!("{}_mat_{k}", mesh.name), &groups[&k]))
        .collect()
}

fn extract_submesh(src: &Mesh, name: &str, tris: &[usize]) -> Mesh {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut pos = Vec::with_capacity(tris.len() * 3);
    let mut idx = Vec::with_capacity(tris.len() * 3);
    for &t in tris {
        let tb = t * 3;
        for k in 0..3 {
            let ov = src.geom.tri_indices[tb + k];
            let nv = *map.entry(ov).or_insert_with(|| {
                let id = (pos.len() / 3) as u32;
                let ou = ov as usize;
                pos.push(src.geom.px[ou]);
                pos.push(src.geom.py[ou]);
                pos.push(src.geom.pz[ou]);
                id
            });
            idx.push(nv);
        }
    }
    Mesh::from_triangles(name.to_string(), &pos, &idx)
}

/// **Mesh → Merge (`M`) → At Center / At Cursor / At Point**: collapses all selected vertices into one vertex at `target`!
pub fn merge_selected_at_point(mesh: &mut Mesh, target: [f32; 3]) -> EditResult {
    mesh.ensure_topology();
    let sel: Vec<u32> = mesh.attrs.vert_select.iter_ones().collect();
    if sel.len() < 2 {
        return EditResult {
            vert_count: mesh.geom.vertex_count() as u32,
            edge_count: mesh.topo.as_ref().unwrap().live_edge_count() as u32,
            face_count: mesh.topo.as_ref().unwrap().live_face_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
        };
    }
    let mut carry = Carry::welding(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
    let keep = sel[0] as usize;
    let is_sel: HashSet<u32> = sel.iter().copied().collect();
    let mut verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    verts[keep] = target;

    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let mut new_polys = Vec::with_capacity(polys.len());
    let mut from = Vec::with_capacity(polys.len());
    for (f, p) in polys {
        let mut cleaned = Vec::with_capacity(p.len());
        for v in p {
            let rv = if is_sel.contains(&v) { keep as u32 } else { v };
            if cleaned.last().copied() != Some(rv) {
                cleaned.push(rv);
            }
        }
        if cleaned.len() >= 2 && cleaned.first() == cleaned.last() {
            cleaned.pop();
        }
        // Remove duplicate vertices inside same face
        let mut uniq = Vec::with_capacity(cleaned.len());
        for v in cleaned {
            if !uniq.contains(&v) { uniq.push(v); }
        }
        if uniq.len() >= 3 {
            new_polys.push(uniq);
            from.push(f);
        }
    }
    // Compact unused merged vertices
    let mut remap = vec![u32::MAX; verts.len()];
    let mut kept = Vec::with_capacity(verts.len());
    let mut compact_v = Vec::with_capacity(verts.len());
    for (v, &pt) in verts.iter().enumerate() {
        if v == keep || !is_sel.contains(&(v as u32)) {
            remap[v] = compact_v.len() as u32;
            compact_v.push(pt);
            kept.push(v as u32);
        }
    }
    carry.keep_verts(&kept);
    carry.weld((0..verts.len() as u32).map(|v| remap[if is_sel.contains(&v) { keep } else { v as usize }]).collect());
    carry.faces_from(from);
    let remapped_polys: Vec<Vec<u32>> = new_polys
        .into_iter()
        .map(|p| p.into_iter().map(|v| remap[v as usize]).collect())
        .collect();
    rebuild_mesh_from_polys(mesh, compact_v, remapped_polys, carry)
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
    let mut moved = 0u32;
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        let rel = sub3([mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]], pivot);
        let u = dot3(rel, t_ax);
        let h = dot3(rel, n_ax);
        let z = dot3(rel, b_ax);
        let theta = u / radius;
        let r = radius - h;
        let nu = r * theta.sin();
        let nh = radius - r * theta.cos();
        mesh.geom.px[v] = pivot[0] + t_ax[0] * nu + n_ax[0] * nh + b_ax[0] * z;
        mesh.geom.py[v] = pivot[1] + t_ax[1] * nu + n_ax[1] * nh + b_ax[1] * z;
        mesh.geom.pz[v] = pivot[2] + t_ax[2] * nu + n_ax[2] * nh + b_ax[2] * z;
        moved += 1;
    }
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
    let any_sel = mesh.attrs.vert_select.count_ones() > 0;
    let mut cnt = 0u32;
    for v in 0..vc {
        if any_sel && !mesh.attrs.vert_select.get(v) { continue; }
        let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        let d = dot3(sub3(p, plane_origin), pn) * f;
        mesh.geom.px[v] -= pn[0] * d;
        mesh.geom.py[v] -= pn[1] * d;
        mesh.geom.pz[v] -= pn[2] * d;
        cnt += 1;
    }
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
            let ax = norm3(axis_or_cursor);
            order.sort_by(|&a, &b| {
                let pa = [mesh.geom.px[a], mesh.geom.py[a], mesh.geom.pz[a]];
                let pb = [mesh.geom.px[b], mesh.geom.py[b], mesh.geom.pz[b]];
                match mode {
                    SortElementsMode::ViewAxis => dot3(pa, ax).partial_cmp(&dot3(pb, ax)).unwrap_or(std::cmp::Ordering::Equal),
                    SortElementsMode::CursorDistance => {
                        let da = dot3(sub3(pa, axis_or_cursor), sub3(pa, axis_or_cursor));
                        let db = dot3(sub3(pb, axis_or_cursor), sub3(pb, axis_or_cursor));
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    }
                    SortElementsMode::Randomize => hash_u(a as u32).cmp(&hash_u(b as u32)),
                    SortElementsMode::Material => a.cmp(&b),
                }
            });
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
            let ax = norm3(axis_or_cursor);
            let mut order: Vec<usize> = (0..tc).collect();
            let centroid = |t: usize| -> [f32; 3] {
                let tb = t * 3;
                let (a, b, c) = (mesh.geom.tri_indices[tb] as usize, mesh.geom.tri_indices[tb + 1] as usize, mesh.geom.tri_indices[tb + 2] as usize);
                [
                    (mesh.geom.px[a] + mesh.geom.px[b] + mesh.geom.px[c]) / 3.0,
                    (mesh.geom.py[a] + mesh.geom.py[b] + mesh.geom.py[c]) / 3.0,
                    (mesh.geom.pz[a] + mesh.geom.pz[b] + mesh.geom.pz[c]) / 3.0,
                ]
            };
            order.sort_by(|&a, &b| match mode {
                SortElementsMode::ViewAxis => dot3(centroid(a), ax).partial_cmp(&dot3(centroid(b), ax)).unwrap_or(std::cmp::Ordering::Equal),
                SortElementsMode::CursorDistance => {
                    let da = sub3(centroid(a), axis_or_cursor);
                    let db = sub3(centroid(b), axis_or_cursor);
                    dot3(da, da).partial_cmp(&dot3(db, db)).unwrap_or(std::cmp::Ordering::Equal)
                }
                SortElementsMode::Material => {
                    let fa = mesh.geom.tri_to_face.get(a).copied().unwrap_or(a as u32) as usize;
                    let fb = mesh.geom.tri_to_face.get(b).copied().unwrap_or(b as u32) as usize;
                    let ma = mat_col.and_then(|m| m.get(fa).copied()).unwrap_or(0);
                    let mb = mat_col.and_then(|m| m.get(fb).copied()).unwrap_or(0);
                    ma.cmp(&mb)
                }
                SortElementsMode::Randomize => hash_u(a as u32).cmp(&hash_u(b as u32)),
            });
            let mut new_idx = Vec::with_capacity(tc * 3);
            let mut new_t2f = Vec::with_capacity(tc);
            for &t in &order {
                let tb = t * 3;
                new_idx.extend_from_slice(&mesh.geom.tri_indices[tb..tb + 3]);
                new_t2f.push(mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32));
            }
            mesh.geom.tri_indices = new_idx;
            mesh.geom.tri_to_face = new_t2f;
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
            for v in 0..vc { x += mesh.geom.px[v] as f64; y += mesh.geom.py[v] as f64; z += mesh.geom.pz[v] as f64; }
            let inv = 1.0 / vc as f64;
            [(x * inv) as f32, (y * inv) as f32, (z * inv) as f32]
        }
        OriginMode::BoundsCenter => mesh.geom.aabb.center(),
        OriginMode::BottomCenter => {
            let c = mesh.geom.aabb.center();
            [c[0], mesh.geom.aabb.min[1], c[2]]
        }
        OriginMode::CenterOfMassVolume => {
            let mut vol6 = 0.0f64;
            let mut com = [0.0f64; 3];
            for t in 0..mesh.geom.tri_count() {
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
            if vol6.abs() > 1e-12 {
                [(com[0] / vol6) as f32, (com[1] / vol6) as f32, (com[2] / vol6) as f32]
            } else {
                mesh.geom.aabb.center()
            }
        }
    };
    for v in 0..vc {
        mesh.geom.px[v] -= origin[0];
        mesh.geom.py[v] -= origin[1];
        mesh.geom.pz[v] -= origin[2];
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
    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let verts: Vec<[f32; 3]> = (0..mesh.geom.vertex_count())
        .map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]])
        .collect();
    let mut new_polys = Vec::with_capacity(polys.len() + 8);
    let mut from = Vec::with_capacity(polys.len() + 8);
    for (f, p) in polys {
        let sel_pos: Vec<usize> = p
            .iter()
            .enumerate()
            .filter(|&(_, &v)| mesh.attrs.vert_select.get(v as usize))
            .map(|(i, _)| i)
            .collect();
        if sel_pos.len() == 2 {
            let (i0, i1) = (sel_pos[0], sel_pos[1]);
            let n = p.len();
            let adj = (i1 == i0 + 1) || (i0 == 0 && i1 == n - 1);
            if !adj {
                let mut f1 = Vec::new();
                for k in i0..=i1 { f1.push(p[k]); }
                let mut f2 = Vec::new();
                for k in i1..n { f2.push(p[k]); }
                for k in 0..=i0 { f2.push(p[k]); }
                new_polys.push(f1);
                new_polys.push(f2);
                from.extend([f, f]);
                continue;
            }
        }
        new_polys.push(p);
        from.push(f);
    }
    carry.faces_from(from);
    rebuild_mesh_from_polys(mesh, verts, new_polys, carry)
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
    // Find the two triangles sharing `(va, vb)`.
    let mut found = Vec::with_capacity(2);
    for t in 0..tc {
        let tb = t * 3;
        let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
        if vs.contains(&va) && vs.contains(&vb) {
            found.push((t, vs));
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

    let min_angle_score = |g: &GeometryStore, a: u32, b: u32, c: u32| -> f32 {
        let pa = [g.px[a as usize], g.py[a as usize], g.pz[a as usize]];
        let pb = [g.px[b as usize], g.py[b as usize], g.pz[b as usize]];
        let pc = [g.px[c as usize], g.py[c as usize], g.pz[c as usize]];
        let ab = norm3(sub3(pb, pa));
        let ac = norm3(sub3(pc, pa));
        let bc = norm3(sub3(pc, pb));
        let ba = [-ab[0], -ab[1], -ab[2]];
        let ca = [-ac[0], -ac[1], -ac[2]];
        let cb = [-bc[0], -bc[1], -bc[2]];
        let a0 = dot3(ab, ac).clamp(-1.0, 1.0).acos();
        let a1 = dot3(ba, bc).clamp(-1.0, 1.0).acos();
        let a2 = dot3(ca, cb).clamp(-1.0, 1.0).acos();
        a0.min(a1).min(a2)
    };
    let tri_nrm = |g: &GeometryStore, a: u32, b: u32, c: u32| -> [f32; 3] {
        let pa = [g.px[a as usize], g.py[a as usize], g.pz[a as usize]];
        let pb = [g.px[b as usize], g.py[b as usize], g.pz[b as usize]];
        let pc = [g.px[c as usize], g.py[c as usize], g.pz[c as usize]];
        norm3(cross3(sub3(pb, pa), sub3(pc, pa)))
    };

    for _ in 0..max_passes.clamp(1, 16) {
        let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(tc * 2);
        for t in 0..tc {
            let fid = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            if any_sel && !mesh.attrs.face_select.get(fid) { continue; }
            let tb = t * 3;
            let vs = [mesh.geom.tri_indices[tb], mesh.geom.tri_indices[tb + 1], mesh.geom.tri_indices[tb + 2]];
            for k in 0..3 {
                let u = vs[k];
                let v = vs[(k + 1) % 3];
                edge_tris.entry(if u < v { (u, v) } else { (v, u) }).or_default().push(t);
            }
        }
        let mut flipped_tri = vec![false; tc];
        let mut flips = 0u32;
        for (&(va, vb), ts) in &edge_tris {
            if ts.len() != 2 { continue; }
            let (t0, t1) = (ts[0], ts[1]);
            if flipped_tri[t0] || flipped_tri[t1] { continue; }
            let vs0 = [mesh.geom.tri_indices[t0 * 3], mesh.geom.tri_indices[t0 * 3 + 1], mesh.geom.tri_indices[t0 * 3 + 2]];
            let vs1 = [mesh.geom.tri_indices[t1 * 3], mesh.geom.tri_indices[t1 * 3 + 1], mesh.geom.tri_indices[t1 * 3 + 2]];
            let n0 = tri_nrm(&mesh.geom, vs0[0], vs0[1], vs0[2]);
            let n1 = tri_nrm(&mesh.geom, vs1[0], vs1[1], vs1[2]);
            if dot3(n0, n1) < cos_lim { continue; } // Preserve sharp crease edges!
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
            let new_key = if c0 < c1 { (c0, c1) } else { (c1, c0) };
            if edge_tris.contains_key(&new_key) { continue; }
            let fn0 = tri_nrm(&mesh.geom, c0, u, c1);
            let fn1 = tri_nrm(&mesh.geom, c1, v, c0);
            if dot3(fn0, n0) < 0.7 || dot3(fn1, n1) < 0.7 { continue; }
            let cur_min = min_angle_score(&mesh.geom, u, v, c0).min(min_angle_score(&mesh.geom, v, u, c1));
            let new_min = min_angle_score(&mesh.geom, c0, u, c1).min(min_angle_score(&mesh.geom, c1, v, c0));
            if new_min > cur_min + 1e-4 {
                mesh.geom.tri_indices[t0 * 3..t0 * 3 + 3].copy_from_slice(&[c0, u, c1]);
                mesh.geom.tri_indices[t1 * 3..t1 * 3 + 3].copy_from_slice(&[c1, v, c0]);
                flipped_tri[t0] = true;
                flipped_tri[t1] = true;
                flips += 1;
                flipped.push((t0, t1));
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
        let polys = extract_live_polygons(topo);
        // Build vertex->quad incident lists & vertex adjacency for 2-coloring checkerboard!
        let mut v_quads: Vec<Vec<usize>> = vec![Vec::new(); vc];
        let mut v_adj: Vec<Vec<usize>> = vec![Vec::new(); vc];
        for (pi, (_, p)) in polys.iter().enumerate() {
            if p.len() != 4 { continue; }
            for k in 0..4 {
                let u = p[k] as usize;
                let v = p[(k + 1) % 4] as usize;
                v_quads[u].push(pi);
                v_adj[u].push(v);
                v_adj[v].push(u);
            }
        }
        // BFS 2-color the regular quad grid; color 1 interior 4-valent vertices become collapsed quad centers!
        let mut color = vec![-1i8; vc];
        let mut q = Vec::new();
        for start in 0..vc {
            if color[start] != -1 || v_adj[start].is_empty() { continue; }
            color[start] = 0;
            q.clear();
            q.push(start);
            let mut h = 0usize;
            while h < q.len() {
                let u = q[h];
                h += 1;
                let nc = 1 - color[u];
                for &nb in &v_adj[u] {
                    if color[nb] == -1 {
                        color[nb] = nc;
                        q.push(nb);
                    }
                }
            }
        }
        let mut consumed = vec![false; polys.len()];
        let mut from = Vec::with_capacity(polys.len() / 2);
        let mut new_polys: Vec<Vec<u32>> = Vec::with_capacity(polys.len() / 2);
        for v in 0..vc {
            if color[v] != 1 || v_quads[v].len() != 4 { continue; }
            if v_quads[v].iter().any(|&pi| consumed[pi]) { continue; }
            // Collect the 4 opposite diagonal corner vertices in cyclic order around `v`!
            let mut ring_edges: Vec<(u32, u32)> = Vec::with_capacity(4);
            let mut valid = true;
            for &pi in &v_quads[v] {
                let p = &polys[pi].1;
                let Some(pos) = p.iter().position(|&x| x as usize == v) else { valid = false; break; };
                let prev = p[(pos + 3) % 4];
                let next = p[(pos + 1) % 4];
                ring_edges.push((next, prev));
            }
            if !valid || ring_edges.len() != 4 { continue; }
            // Chain the 4 outer corners around `v`!
            let mut used_e = [false; 4];
            used_e[0] = true;
            // Find quads sharing `next` / `prev` to order the 4 neighbors cyclically
            let mut ordered = vec![ring_edges[0].0];
            let mut prev_target = ring_edges[0].1;
            for _ in 0..3 {
                if let Some(j) = (0..4).find(|&j| !used_e[j] && ring_edges[j].0 == prev_target) {
                    used_e[j] = true;
                    ordered.push(ring_edges[j].0);
                    prev_target = ring_edges[j].1;
                } else {
                    valid = false;
                    break;
                }
            }
            if !valid || ordered.len() != 4 { continue; }
            for &pi in &v_quads[v] { consumed[pi] = true; }
            let joined: Vec<u32> = v_quads[v].iter().map(|&pi| polys[pi].0).collect();
            carry.face_joining(new_polys.len() as u32, &joined);
            from.push(joined[0]);
            new_polys.push(ordered);
        }
        // Keep any unconsumed faces (boundaries/non-quads).
        for (pi, (f, p)) in polys.iter().enumerate() {
            if !consumed[pi] {
                new_polys.push(p.clone());
                from.push(*f);
            }
        }
        // Compact remaining vertices
        let mut used_v = vec![false; vc];
        for p in &new_polys { for &v in p { used_v[v as usize] = true; } }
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
        let remapped: Vec<Vec<u32>> = new_polys
            .into_iter()
            .map(|p| p.into_iter().map(|v| remap[v as usize]).collect())
            .collect();
        carry.keep_verts(&kept);
        carry.faces_from(from);
        rebuild_mesh_from_polys(mesh, verts, remapped, carry);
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
            for v in 0..topo.vert_count {
                if topo.vert_alive.get(v) && matches(coord(v), piv) {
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
            for e in 0..ec {
                if !topo.edge_alive.get(e) { continue; }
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
            for f in 0..fc {
                if topo.face_alive.get(f) && matches(face_c(f), piv) {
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
    for v in m.iter_mut() {
        *v = ((*v - 0.5) * gain + 0.5).clamp(0.0, 1.0);
    }
    mesh.dirty.mark_vertex_range(0, vc as u32, DirtyFlags::MASK.union(DirtyFlags::RENDER_PACKED));
    vc as u32
}

/// **Sculpt → Face Sets → Face Set from Masked**: assigns `new_face_set_id` to every face whose vertices average `mask >= threshold`!
pub fn face_set_from_masked(mesh: &mut Mesh, threshold: f32, new_face_set_id: i32) -> u32 {
    mesh.ensure_topology();
    let polys = extract_live_polygons(mesh.topo.as_ref().unwrap());
    let fc = mesh.topo.as_ref().unwrap().face_first_he.len();
    let mask = mesh.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).map(|s| s.to_vec()).unwrap_or_default();
    let mut updated = 0u32;
    if let AttrColumn::I32(fs) = mesh.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, fc) {
        for (fid, verts) in polys {
            let avg: f32 = verts.iter().map(|&v| mask.get(v as usize).copied().unwrap_or(0.0)).sum::<f32>() / verts.len().max(1) as f32;
            if avg >= threshold {
                fs[fid as usize] = new_face_set_id;
                updated += 1;
            }
        }
    }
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
}
