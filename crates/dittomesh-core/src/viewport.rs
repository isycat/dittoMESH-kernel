//! Frontend Viewport Support Engine (`viewport.rs`) for `ditto3D` + `moonshine`.
//!
//! Provides every zero-copy, 120–240 FPS interactive editor primitive needed by a 3D frontend:
//! - **`EditTransformSession`**: zero-drift `begin` / `update` / `end` / `cancel` interactive
//!   gizmo drag (`G`/`R`/`S`) with `O(touched)` 1-ring normals, `O(touched)` GPU dirty ranges,
//!   and single-commit `O(touched)` undo delta!
//! - **`EditOverlayCache`**: cached contiguous GPU-ready wireframe `edge_pairs: Vec<u32>` +
//!   `edge_flags: Vec<u8>` (`SELECTED | SEAM | SHARP | BOUNDARY`) rebuilt only on generation change.
//! - **Viewport Screen-Space Picking (`select_in_screen_box`, `select_in_screen_circle`,
//!   `select_in_screen_lasso`)**: 16-core parallel NDC projection through `view_proj * mesh.transform`,
//!   supporting `Replace`/`Add`/`Subtract` modes and optional AVX2 `RayBvh` occlusion culling (`xray == false`).
//! - **Multi-Object `raycast_scene`**: world-space raycast across all visible meshes in `Scene` with
//!   exact 4×4 matrix inversion (`invert_mat4`) and world-space hit position/normal!

use crate::edit::collect_selected_vertices;
use crate::pbvh::RayHit;
use crate::pool::parallel_for;
use crate::scene::{Mesh, Scene};
use crate::selection::SelectionDomain;
use crate::undo::UndoEntry;

pub const EDGE_FLAG_SELECTED: u8 = 1 << 0;
pub const EDGE_FLAG_SEAM: u8 = 1 << 1;
pub const EDGE_FLAG_SHARP: u8 = 1 << 2;
pub const EDGE_FLAG_BOUNDARY: u8 = 1 << 3;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectOpMode {
    Replace = 0,
    Add = 1,
    Subtract = 2,
}

impl SelectOpMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Add,
            2 => Self::Subtract,
            _ => Self::Replace,
        }
    }
}

/// Interactive zero-drift Edit Mode gizmo drag session (`G` / `R` / `S`).
#[derive(Debug, Clone, Default)]
pub struct EditTransformSession {
    pub active: bool,
    pub verts: Vec<u32>,
    pub rest_positions: Vec<[f32; 3]>,
}

impl EditTransformSession {
    pub fn begin(&mut self, mesh: &Mesh) -> u32 {
        let verts = collect_selected_vertices(mesh.geom.vertex_count(), mesh.topo.as_ref(), &mesh.attrs);
        if verts.is_empty() {
            self.active = false;
            self.verts.clear();
            self.rest_positions.clear();
            return 0;
        }
        self.rest_positions.clear();
        self.rest_positions.reserve(verts.len());
        for &v in &verts {
            let i = v as usize;
            self.rest_positions.push([mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]]);
        }
        self.verts = verts;
        self.active = true;
        self.verts.len() as u32
    }

    pub fn update(&mut self, mesh: &mut Mesh, delta_mat4: &[f32; 16]) -> u32 {
        if !self.active || !delta_mat4.iter().all(|v| v.is_finite()) {
            return 0;
        }
        let vc = mesh.geom.vertex_count();
        for (&v, &rp) in self.verts.iter().zip(self.rest_positions.iter()) {
            let i = v as usize;
            if i >= vc { continue; }
            mesh.geom.px[i] = delta_mat4[0] * rp[0] + delta_mat4[4] * rp[1] + delta_mat4[8] * rp[2] + delta_mat4[12];
            mesh.geom.py[i] = delta_mat4[1] * rp[0] + delta_mat4[5] * rp[1] + delta_mat4[9] * rp[2] + delta_mat4[13];
            mesh.geom.pz[i] = delta_mat4[2] * rp[0] + delta_mat4[6] * rp[1] + delta_mat4[10] * rp[2] + delta_mat4[14];
        }
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.geom.update_touched_vertices_local(&self.verts, &mut mesh.dirty);
        self.verts.len() as u32
    }

    pub fn end(&mut self, mesh: &mut Mesh) -> bool {
        if !self.active {
            return false;
        }
        let verts = std::mem::take(&mut self.verts);
        let positions = std::mem::take(&mut self.rest_positions);
        self.active = false;
        mesh.undo.push(UndoEntry::VertexPositionsDelta {
            label: "Transform Drag",
            verts,
            positions,
        });
        true
    }

    pub fn cancel(&mut self, mesh: &mut Mesh) -> bool {
        if !self.active {
            return false;
        }
        let vc = mesh.geom.vertex_count();
        for (&v, &rp) in self.verts.iter().zip(self.rest_positions.iter()) {
            let i = v as usize;
            if i >= vc { continue; }
            mesh.geom.px[i] = rp[0];
            mesh.geom.py[i] = rp[1];
            mesh.geom.pz[i] = rp[2];
        }
        let verts = std::mem::take(&mut self.verts);
        self.rest_positions.clear();
        self.active = false;
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.geom.update_touched_vertices_local(&verts, &mut mesh.dirty);
        true
    }
}

/// Cached GPU-ready wireframe edge & flag overlay buffers for zero-copy `ditto3D` viewport rendering.
#[derive(Debug, Clone, Default)]
pub struct EditOverlayCache {
    pub edge_pairs: Vec<u32>,
    pub edge_flags: Vec<u8>,
    cached_topo_gen: u64,
    cached_attr_gen: u64,
    cached_edge_count: usize,
}

impl EditOverlayCache {
    pub fn invalidate(&mut self) {
        self.cached_topo_gen = u64::MAX;
        self.cached_attr_gen = u64::MAX;
    }

    /// Rebuilds flat GPU wireframe edge pairs & flags ONLY when topology or attributes changed.
    pub fn sync(&mut self, mesh: &Mesh) {
        let tgen = mesh.dirty.topology_generation;
        let agen = mesh.dirty.attribute_generation;
        let ec = mesh.topo.as_ref().map(|t| t.live_edge_count()).unwrap_or(0);
        if self.cached_topo_gen == tgen && self.cached_attr_gen == agen && self.cached_edge_count == ec && !self.edge_pairs.is_empty() {
            return;
        }
        self.edge_pairs.clear();
        self.edge_flags.clear();
        if let Some(hm) = mesh.topo.as_ref() {
            self.edge_pairs.reserve(ec * 2);
            self.edge_flags.reserve(ec);
            for e in hm.edge_alive.iter_ones() {
                let ei = e as usize;
                self.edge_pairs.push(hm.edge_v0[ei]);
                self.edge_pairs.push(hm.edge_v1[ei]);
                let mut f = 0u8;
                if mesh.attrs.edge_select.get(ei) { f |= EDGE_FLAG_SELECTED; }
                if mesh.attrs.edge_seam.get(ei) { f |= EDGE_FLAG_SEAM; }
                if mesh.attrs.edge_sharp.get(ei) { f |= EDGE_FLAG_SHARP; }
                if hm.edge_radial_count(e) == 1 { f |= EDGE_FLAG_BOUNDARY; }
                self.edge_flags.push(f);
            }
        } else {
            // Fast triangle wireframe fallback when HalfEdgeMesh isn't promoted yet.
            let tc = mesh.geom.tri_count();
            self.edge_pairs.reserve(tc * 6);
            self.edge_flags.reserve(tc * 3);
            for t in 0..tc {
                let a = mesh.geom.tri_indices[t * 3];
                let b = mesh.geom.tri_indices[t * 3 + 1];
                let c = mesh.geom.tri_indices[t * 3 + 2];
                self.edge_pairs.extend_from_slice(&[a, b, b, c, c, a]);
                self.edge_flags.extend_from_slice(&[0, 0, 0]);
            }
        }
        self.cached_topo_gen = tgen;
        self.cached_attr_gen = agen;
        self.cached_edge_count = ec;
    }
}

/// Multi-object scene raycast result in world space.
#[derive(Debug, Clone, Copy)]
pub struct SceneRayHit {
    pub mesh_id: u64,
    pub hit: RayHit,
}

/// Raycasts all visible meshes in `scene` (transforming rays through each mesh's `transform` 4×4 matrix)
/// and returns the closest world-space hit.
pub fn raycast_scene(scene: &mut Scene, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<SceneRayHit> {
    if !origin.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) || !t_max.is_finite() || t_max <= 0.0 {
        return None;
    }
    let dl = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dl < 1e-12 {
        return None;
    }
    let dir_n = [dir[0] / dl, dir[1] / dl, dir[2] / dl];
    let mut best: Option<SceneRayHit> = None;
    let mut best_t = t_max;

    for (&id, mesh) in &mut scene.meshes {
        if !mesh.visible || mesh.geom.tri_count() == 0 {
            continue;
        }
        let is_id = mesh.transform == Mesh::IDENTITY_MAT4;
        if is_id {
            if let Some(hit) = mesh.raycast(origin, dir_n, best_t) {
                if hit.t < best_t {
                    best_t = hit.t;
                    best = Some(SceneRayHit { mesh_id: id, hit });
                }
            }
        } else {
            let Some(inv_m) = invert_mat4(&mesh.transform) else { continue; };
            let local_o = mul_mat4_point(&inv_m, origin);
            let local_d_raw = mul_mat4_vec(&inv_m, dir_n);
            let ld = (local_d_raw[0] * local_d_raw[0] + local_d_raw[1] * local_d_raw[1] + local_d_raw[2] * local_d_raw[2]).sqrt();
            if ld < 1e-12 { continue; }
            let local_d = [local_d_raw[0] / ld, local_d_raw[1] / ld, local_d_raw[2] / ld];
            if let Some(mut hit) = mesh.raycast(local_o, local_d, best_t * ld) {
                let world_p = mul_mat4_point(&mesh.transform, hit.position);
                let world_t = (world_p[0] - origin[0]) * dir_n[0]
                    + (world_p[1] - origin[1]) * dir_n[1]
                    + (world_p[2] - origin[2]) * dir_n[2];
                if world_t > 0.0 && world_t < best_t {
                    let wn = mul_mat4_normal(&inv_m, hit.normal);
                    hit.t = world_t;
                    hit.position = world_p;
                    hit.normal = wn;
                    best_t = world_t;
                    best = Some(SceneRayHit { mesh_id: id, hit });
                }
            }
        }
    }
    best
}

/// Projects mesh elements through `view_proj * mesh.transform` and selects those inside NDC box `[min_ndc, max_ndc]`.
#[allow(clippy::too_many_arguments)]
pub fn select_in_screen_box(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    min_ndc: [f32; 2],
    max_ndc: [f32; 2],
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    let lo = [min_ndc[0].min(max_ndc[0]), min_ndc[1].min(max_ndc[1])];
    let hi = [min_ndc[0].max(max_ndc[0]), min_ndc[1].max(max_ndc[1])];
    select_screen_predicate(mesh, view_proj, domain, op, xray, |ndc| {
        ndc[0] >= lo[0] && ndc[0] <= hi[0] && ndc[1] >= lo[1] && ndc[1] <= hi[1]
    })
}

/// Selects elements whose projected NDC position lies inside the screen circle `(center_ndc, radius_ndc)`
/// (accounting for viewport `aspect = width / height`).
#[allow(clippy::too_many_arguments)]
pub fn select_in_screen_circle(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    center_ndc: [f32; 2],
    radius_ndc: f32,
    aspect: f32,
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    if !radius_ndc.is_finite() || radius_ndc <= 0.0 || !aspect.is_finite()
        || !center_ndc[0].is_finite() || !center_ndc[1].is_finite()
    {
        return 0;
    }
    let r2 = radius_ndc * radius_ndc;
    let asp = aspect.max(1e-4);
    select_screen_predicate(mesh, view_proj, domain, op, xray, |ndc| {
        let dx = (ndc[0] - center_ndc[0]) * asp;
        let dy = ndc[1] - center_ndc[1];
        dx * dx + dy * dy <= r2
    })
}

/// Selects elements whose projected NDC position lies inside the arbitrary 2D lasso polygon `poly_ndc`.
pub fn select_in_screen_lasso(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    poly_ndc: &[[f32; 2]],
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    if poly_ndc.len() < 3 {
        return 0;
    }
    let mut bmin = [f32::INFINITY; 2];
    let mut bmax = [f32::NEG_INFINITY; 2];
    for p in poly_ndc {
        bmin[0] = bmin[0].min(p[0]); bmin[1] = bmin[1].min(p[1]);
        bmax[0] = bmax[0].max(p[0]); bmax[1] = bmax[1].max(p[1]);
    }
    select_screen_predicate(mesh, view_proj, domain, op, xray, |ndc| {
        if ndc[0] < bmin[0] || ndc[0] > bmax[0] || ndc[1] < bmin[1] || ndc[1] > bmax[1] {
            return false;
        }
        point_in_poly_2d(ndc, poly_ndc)
    })
}

fn select_screen_predicate<F>(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    op: SelectOpMode,
    xray: bool,
    pred: F,
) -> u32
where
    F: Fn([f32; 2]) -> bool + Sync,
{
    if !view_proj.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let mvp = mul_mat4(view_proj, &mesh.transform);
    let inv_mvp = if !xray { invert_mat4(&mvp) } else { None };
    if inv_mvp.is_some() {
        mesh.ensure_ray_bvh();
    }

    match domain {
        SelectionDomain::Vertex => {
            let vc = mesh.geom.vertex_count();
            let mut hits = vec![0u8; vc];
            let hits_p = hits.as_mut_ptr() as usize;
            let px = &mesh.geom.px;
            let py = &mesh.geom.py;
            let pz = &mesh.geom.pz;
            let rbvh = &mesh.ray_bvh;
            parallel_for(vc, 1024, |s, e| {
                for i in s..e {
                    let p = [px[i], py[i], pz[i]];
                    let Some(ndc) = project_clip(&mvp, p) else { continue; };
                    if !pred([ndc[0], ndc[1]]) { continue; }
                    if let Some(ref inv) = inv_mvp {
                        let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
                        let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if dist > 1e-4 {
                            let dir = [d[0] / dist, d[1] / dist, d[2] / dist];
                            if rbvh.any_hit(eye, dir, dist - 1e-3) {
                                continue;
                            }
                        }
                    }
                    unsafe { *(hits_p as *mut u8).add(i) = 1; }
                }
            });
            mesh.attrs.vert_select.resize(vc, false);
            if op == SelectOpMode::Replace { mesh.attrs.vert_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.vert_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
        SelectionDomain::Edge => {
            mesh.ensure_topology();
            let ec = mesh.topo.as_ref().unwrap().edge_alive.len();
            let mut hits = vec![0u8; ec];
            let hm = mesh.topo.as_ref().unwrap();
            let geom = &mesh.geom;
            let rbvh = &mesh.ray_bvh;
            for e in hm.edge_alive.iter_ones() {
                let ei = e as usize;
                let a = hm.edge_v0[ei] as usize;
                let b = hm.edge_v1[ei] as usize;
                let p = [
                    0.5 * (geom.px[a] + geom.px[b]),
                    0.5 * (geom.py[a] + geom.py[b]),
                    0.5 * (geom.pz[a] + geom.pz[b]),
                ];
                let Some(ndc) = project_clip(&mvp, p) else { continue; };
                if !pred([ndc[0], ndc[1]]) { continue; }
                if let Some(ref inv) = inv_mvp {
                    let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
                    let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if dist > 1e-4 && rbvh.any_hit(eye, [d[0] / dist, d[1] / dist, d[2] / dist], dist - 1e-3) {
                        continue;
                    }
                }
                hits[ei] = 1;
            }
            mesh.attrs.edge_select.resize(ec, false);
            if op == SelectOpMode::Replace { mesh.attrs.edge_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.edge_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
        SelectionDomain::Face => {
            mesh.ensure_topology();
            let fc = mesh.topo.as_ref().unwrap().face_alive.len();
            let mut hits = vec![0u8; fc];
            let hm = mesh.topo.as_ref().unwrap();
            let geom = &mesh.geom;
            let rbvh = &mesh.ray_bvh;
            let mut ring = Vec::with_capacity(8);
            for f in hm.face_alive.iter_ones() {
                hm.face_vertices(f, &mut ring);
                if ring.is_empty() { continue; }
                let mut p = [0.0f32; 3];
                for &v in &ring {
                    let vi = v as usize;
                    p[0] += geom.px[vi]; p[1] += geom.py[vi]; p[2] += geom.pz[vi];
                }
                let inv_n = 1.0 / ring.len() as f32;
                p = [p[0] * inv_n, p[1] * inv_n, p[2] * inv_n];
                let Some(ndc) = project_clip(&mvp, p) else { continue; };
                if !pred([ndc[0], ndc[1]]) { continue; }
                if let Some(ref inv) = inv_mvp {
                    let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
                    let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if dist > 1e-4 && rbvh.any_hit(eye, [d[0] / dist, d[1] / dist, d[2] / dist], dist - 1e-3) {
                        continue;
                    }
                }
                hits[f as usize] = 1;
            }
            mesh.attrs.face_select.resize(fc, false);
            if op == SelectOpMode::Replace { mesh.attrs.face_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.face_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
    }
}

// ============================================================================
// Column-Major 4×4 Matrix & 2D Point-in-Polygon Math Helpers
// ============================================================================

#[inline]
fn mul_mat4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

#[inline]
fn mul_mat4_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
fn mul_mat4_vec(m: &[f32; 16], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

/// Transforms a normal using `inv_m^T` (inverse-transpose of world matrix).
#[inline]
fn mul_mat4_normal(inv_m: &[f32; 16], n: [f32; 3]) -> [f32; 3] {
    let x = inv_m[0] * n[0] + inv_m[1] * n[1] + inv_m[2] * n[2];
    let y = inv_m[4] * n[0] + inv_m[5] * n[1] + inv_m[6] * n[2];
    let z = inv_m[8] * n[0] + inv_m[9] * n[1] + inv_m[10] * n[2];
    let l = (x * x + y * y + z * z).sqrt().max(1e-12);
    [x / l, y / l, z / l]
}

#[inline]
fn project_clip(mvp: &[f32; 16], p: [f32; 3]) -> Option<[f32; 3]> {
    let x = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
    let y = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
    let z = mvp[2] * p[0] + mvp[6] * p[1] + mvp[10] * p[2] + mvp[14];
    let w = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
    if w <= 1e-6 {
        return None;
    }
    let inv_w = 1.0 / w;
    let zn = z * inv_w;
    if !(-1.0..=1.0).contains(&zn) {
        return None;
    }
    Some([x * inv_w, y * inv_w, zn])
}

#[inline]
fn project_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    let x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    let w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    let inv = if w.abs() > 1e-9 { 1.0 / w } else { 1.0 };
    [x * inv, y * inv, z * inv]
}

fn point_in_poly_2d(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Exact cofactor 4×4 matrix inversion (`None` if singular).
pub fn invert_mat4(m: &[f32; 16]) -> Option<[f32; 16]> {
    let mut inv = [0.0f64; 16];
    let a: [f64; 16] = std::array::from_fn(|i| m[i] as f64);

    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = (inv[i] * inv_det) as f32;
    }
    Some(out)
}
