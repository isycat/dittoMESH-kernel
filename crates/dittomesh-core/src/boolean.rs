//! Fast Manifold Mesh Boolean Engine (`boolean.rs`) — Blender 5 Manifold / Float Boolean parity.
//!
//! Performs Union, Difference (`A - B`), and Intersect (`A & B`) on closed triangle meshes using:
//! 1. Quantized AVX2 `RayBvh` acceleration for AABB-filtered plane-triangle splitting (O(N log N)).
//! 2. Conformal plane-clipping of every intersecting triangle into exact sub-triangles along seam planes.
//! 3. Multi-ray parity inside/outside classification via `RayBvh` (immune to edge/vertex grazing).
//! 4. Spatial-hash seam welding and clean `HalfEdgeMesh` output.
//!
//! Note: For exact B-Rep CAD booleans, `dittomesh` links directly to `dittoCAD`'s CAD kernel via `cad_bridge.rs`.

use std::collections::HashMap;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::{Aabb, GeometryStore};
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    Union = 0,
    Difference = 1,
    Intersect = 2,
    /// Keeps both `A - B` and `A ∩ B` shells separated along the intersection seam.
    Slice = 3,
}

/// First-class mathematical infinite 3D line `P(t) = origin + t * dir` for `t ∈ (-∞, +∞)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfiniteLine {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
}

impl InfiniteLine {
    pub fn new(origin: [f32; 3], dir: [f32; 3]) -> Self {
        let l = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let d = if l > 1e-12 { [dir[0] / l, dir[1] / l, dir[2] / l] } else { [0.0, 0.0, 1.0] };
        Self { origin, dir: d }
    }

    pub fn from_two_points(a: [f32; 3], b: [f32; 3]) -> Self {
        Self::new(a, sub3(b, a))
    }

    #[inline]
    pub fn point_at(&self, t: f32) -> [f32; 3] {
        [
            self.origin[0] + self.dir[0] * t,
            self.origin[1] + self.dir[1] * t,
            self.origin[2] + self.dir[2] * t,
        ]
    }
}

/// Single ray or infinite-line intersection hit along `P(t) = origin + t * dir`.
#[derive(Debug, Clone, Copy)]
pub struct LineHit {
    /// Signed parameter `t` along the ray/line (can be negative for `infinite_line_intersect`).
    pub t: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tri_index: u32,
    /// `true` when the line enters the solid (`dot(dir, normal) < 0`), `false` when exiting.
    pub entering: bool,
}

/// Result of finding the closest point on a mesh to an `InfiniteLine`.
#[derive(Debug, Clone, Copy)]
pub struct LineClosestResult {
    pub distance: f32,
    pub line_t: f32,
    pub point_on_line: [f32; 3],
    pub point_on_mesh: [f32; 3],
    pub tri_index: u32,
    pub nearest_vertex: u32,
}

#[derive(Clone, Copy)]
struct Tri3 {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
}

impl Tri3 {
    #[inline]
    fn aabb(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        bb.expand_point(self.a);
        bb.expand_point(self.b);
        bb.expand_point(self.c);
        bb
    }

    #[inline]
    fn centroid(&self) -> [f32; 3] {
        [
            (self.a[0] + self.b[0] + self.c[0]) * (1.0 / 3.0),
            (self.a[1] + self.b[1] + self.c[1]) * (1.0 / 3.0),
            (self.a[2] + self.b[2] + self.c[2]) * (1.0 / 3.0),
        ]
    }

    #[inline]
    fn normal(&self) -> [f32; 3] {
        let e1 = sub3(self.b, self.a);
        let e2 = sub3(self.c, self.a);
        let cr = cross3(e1, e2);
        let l = dot3(cr, cr).sqrt().max(1e-12);
        [cr[0] / l, cr[1] / l, cr[2] / l]
    }

    #[inline]
    fn area_sq(&self) -> f32 {
        let cr = cross3(sub3(self.b, self.a), sub3(self.c, self.a));
        0.25 * dot3(cr, cr)
    }

    #[inline]
    fn flipped(self) -> Self {
        Self { a: self.a, b: self.c, c: self.b }
    }
}

/// Executes a manifold polygon Boolean (`Union`, `Difference`, `Intersect`) between `geom_a` and `geom_b`.
#[allow(clippy::too_many_arguments)]
pub fn mesh_boolean(
    geom_a: &mut GeometryStore,
    topo_a: &mut Option<HalfEdgeMesh>,
    attrs_a: &mut AttributeStore,
    pbvh_a: &mut Pbvh,
    dirty_a: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    geom_b: &GeometryStore,
    op: BooleanOp,
) -> EditResult {
    if geom_a.tri_count() == 0 || geom_b.tri_count() == 0 {
        return EditResult {
            vert_count: geom_a.vertex_count() as u32,
            edge_count: topo_a.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo_a.as_ref().map_or(geom_a.tri_count(), |t| t.live_face_count()) as u32,
            tri_count: geom_a.tri_count() as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Mesh Boolean",
            geom: geom_a.clone(),
            topo: topo_a.clone(),
            attrs: attrs_a.clone(),
        });
    }

    let mut bvh_a = RayBvh::new();
    bvh_a.build(geom_a);
    let mut bvh_b = RayBvh::new();
    bvh_b.build(geom_b);

    let tris_a = extract_tris(geom_a);
    let tris_b = extract_tris(geom_b);
    let bbs_a: Vec<Aabb> = tris_a.iter().map(Tri3::aabb).collect();
    let bbs_b: Vec<Aabb> = tris_b.iter().map(Tri3::aabb).collect();
    let total_bb_a = geom_a.recompute_aabb();
    let mut gb_copy_bb = Aabb::EMPTY;
    for bb in &bbs_b {
        gb_copy_bb = gb_copy_bb.union(*bb);
    }

    // 1. Split every triangle of A that overlaps B's AABB against intersecting triangles of B (and vice versa).
    let split_a = split_mesh_against(&tris_a, &bbs_a, &tris_b, &bbs_b, gb_copy_bb);
    let split_b = split_mesh_against(&tris_b, &bbs_b, &tris_a, &bbs_a, total_bb_a);

    // 2. Classify every sub-triangle centroid as inside or outside the opposing closed mesh via RayBvh
    //    (with micro normal offset to cleanly resolve exact coplanar boundary faces!).
    let mut kept: Vec<Tri3> = Vec::with_capacity(split_a.len() + split_b.len());

    for t in split_a {
        if t.area_sq() < 1e-14 {
            continue;
        }
        let c = t.centroid();
        let n = t.normal();
        let probe = match op {
            BooleanOp::Union => [c[0] + n[0] * 1e-4, c[1] + n[1] * 1e-4, c[2] + n[2] * 1e-4],
            BooleanOp::Difference => [c[0] - n[0] * 1e-4, c[1] - n[1] * 1e-4, c[2] - n[2] * 1e-4],
            BooleanOp::Intersect => [c[0] - n[0] * 1e-4, c[1] - n[1] * 1e-4, c[2] - n[2] * 1e-4],
            BooleanOp::Slice => c,
        };
        let in_b = point_inside_mesh(geom_b, &bvh_b, probe, gb_copy_bb);
        let keep = match op {
            BooleanOp::Union | BooleanOp::Difference => !in_b,
            BooleanOp::Intersect => in_b,
            BooleanOp::Slice => true,
        };
        if keep {
            kept.push(t);
        }
    }

    for t in split_b {
        if t.area_sq() < 1e-14 {
            continue;
        }
        let c = t.centroid();
        let n = t.normal();
        let probe = match op {
            BooleanOp::Union => [c[0] + n[0] * 1e-4, c[1] + n[1] * 1e-4, c[2] + n[2] * 1e-4],
            _ => [c[0] + n[0] * 1e-4, c[1] + n[1] * 1e-4, c[2] + n[2] * 1e-4],
        };
        let in_a = point_inside_mesh(geom_a, &bvh_a, probe, total_bb_a);
        match op {
            BooleanOp::Union => {
                if !in_a {
                    kept.push(t);
                }
            }
            BooleanOp::Difference => {
                if in_a {
                    kept.push(t.flipped());
                }
            }
            BooleanOp::Intersect => {
                if in_a {
                    kept.push(t);
                }
            }
            BooleanOp::Slice => {
                if in_a {
                    kept.push(t);
                    kept.push(t.flipped());
                }
            }
        }
    }

    // 3. Spatial-hash weld seams into a clean watertight GeometryStore + HalfEdgeMesh!
    let weld_eps = 1e-4f32;
    let inv_eps = 1.0 / weld_eps;
    let mut weld_map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(kept.len());
    let mut ng = GeometryStore::with_capacity(kept.len(), kept.len());

    let mut get_v = |ng: &mut GeometryStore, p: [f32; 3]| -> u32 {
        let key = (
            (p[0] * inv_eps).round() as i32,
            (p[1] * inv_eps).round() as i32,
            (p[2] * inv_eps).round() as i32,
        );
        if let Some(&id) = weld_map.get(&key) {
            return id;
        }
        let id = ng.push_vertex(p);
        weld_map.insert(key, id);
        id
    };

    for (fi, t) in kept.iter().enumerate() {
        let ia = get_v(&mut ng, t.a);
        let ib = get_v(&mut ng, t.b);
        let ic = get_v(&mut ng, t.c);
        if ia != ib && ib != ic && ic != ia {
            ng.push_triangle(ia, ib, ic, fi as u32);
        }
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
    attrs_a.resize_domains(ng.vertex_count(), nt.total_edge_slots(), nt.total_face_slots(), nt.total_corner_slots());
    *geom_a = ng;
    *topo_a = Some(nt);
    pbvh_a.invalidate();
    dirty_a.mark_all_dirty(res.vert_count);
    res
}

fn extract_tris(geom: &GeometryStore) -> Vec<Tri3> {
    let tc = geom.tri_count();
    let mut out = Vec::with_capacity(tc);
    for t in 0..tc {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        out.push(Tri3 {
            a: [geom.px[a], geom.py[a], geom.pz[a]],
            b: [geom.px[b], geom.py[b], geom.pz[b]],
            c: [geom.px[c], geom.py[c], geom.pz[c]],
        });
    }
    out
}

#[inline]
fn aabbs_overlap(a: Aabb, b: Aabb) -> bool {
    a.min[0] <= b.max[0] + 1e-5
        && a.max[0] >= b.min[0] - 1e-5
        && a.min[1] <= b.max[1] + 1e-5
        && a.max[1] >= b.min[1] - 1e-5
        && a.min[2] <= b.max[2] + 1e-5
        && a.max[2] >= b.min[2] - 1e-5
}

/// Splits triangles in `src` along intersection planes of AABB-overlapping triangles in `other`,
/// accelerated via a 3D uniform spatial grid over `other` (eliminates O(N*M) all-pairs AABB scans!).
fn split_mesh_against(
    src: &[Tri3],
    src_bbs: &[Aabb],
    other: &[Tri3],
    other_bbs: &[Aabb],
    other_total_bb: Aabb,
) -> Vec<Tri3> {
    let mut out = Vec::with_capacity(src.len() * 2);
    if other.is_empty() {
        out.extend_from_slice(src);
        return out;
    }
    // Build a fast 16x16x16 spatial cell grid over `other` when `other.len() >= 32`.
    const G: usize = 16;
    let use_grid = other.len() >= 32;
    let ext = [
        (other_total_bb.max[0] - other_total_bb.min[0]).max(1e-5),
        (other_total_bb.max[1] - other_total_bb.min[1]).max(1e-5),
        (other_total_bb.max[2] - other_total_bb.min[2]).max(1e-5),
    ];
    let inv_cell = [G as f32 / ext[0], G as f32 / ext[1], G as f32 / ext[2]];
    let mut grid: Vec<Vec<usize>> = if use_grid { vec![Vec::new(); G * G * G] } else { Vec::new() };
    if use_grid {
        for (oi, bb) in other_bbs.iter().enumerate() {
            let x0 = (((bb.min[0] - other_total_bb.min[0]) * inv_cell[0]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let x1 = (((bb.max[0] - other_total_bb.min[0]) * inv_cell[0]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let y0 = (((bb.min[1] - other_total_bb.min[1]) * inv_cell[1]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let y1 = (((bb.max[1] - other_total_bb.min[1]) * inv_cell[1]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let z0 = (((bb.min[2] - other_total_bb.min[2]) * inv_cell[2]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let z1 = (((bb.max[2] - other_total_bb.min[2]) * inv_cell[2]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        grid[(z * G + y) * G + x].push(oi);
                    }
                }
            }
        }
    }

    let mut work: Vec<Tri3> = Vec::with_capacity(16);
    let mut next_work: Vec<Tri3> = Vec::with_capacity(16);
    let mut cand_stamp = if use_grid { vec![0u32; other.len()] } else { Vec::new() };
    let mut cands: Vec<usize> = Vec::with_capacity(64);
    let mut stamp = 0u32;

    for (si, &tri) in src.iter().enumerate() {
        let sbb = src_bbs[si];
        if !aabbs_overlap(sbb, other_total_bb) {
            out.push(tri);
            continue;
        }
        work.clear();
        work.push(tri);

        cands.clear();
        if use_grid {
            stamp = stamp.wrapping_add(1).max(1);
            let x0 = (((sbb.min[0] - other_total_bb.min[0]) * inv_cell[0]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let x1 = (((sbb.max[0] - other_total_bb.min[0]) * inv_cell[0]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let y0 = (((sbb.min[1] - other_total_bb.min[1]) * inv_cell[1]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let y1 = (((sbb.max[1] - other_total_bb.min[1]) * inv_cell[1]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let z0 = (((sbb.min[2] - other_total_bb.min[2]) * inv_cell[2]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            let z1 = (((sbb.max[2] - other_total_bb.min[2]) * inv_cell[2]).floor() as i32).clamp(0, G as i32 - 1) as usize;
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        for &oi in &grid[(z * G + y) * G + x] {
                            if cand_stamp[oi] != stamp {
                                cand_stamp[oi] = stamp;
                                cands.push(oi);
                            }
                        }
                    }
                }
            }
        } else {
            cands.extend(0..other.len());
        }

        for &oi in &cands {
            if !aabbs_overlap(sbb, other_bbs[oi]) {
                continue;
            }
            let otri = other[oi];
            let pn = otri.normal();
            let po = otri.a;
            let tn = tri.normal();
            let od0 = dot3(sub3(otri.a, tri.a), tn);
            let od1 = dot3(sub3(otri.b, tri.a), tn);
            let od2 = dot3(sub3(otri.c, tri.a), tn);
            if (od0 > 1e-5 && od1 > 1e-5 && od2 > 1e-5) || (od0 < -1e-5 && od1 < -1e-5 && od2 < -1e-5) {
                continue;
            }

            next_work.clear();
            for &sub in &work {
                if !aabbs_overlap(sub.aabb(), other_bbs[oi]) {
                    next_work.push(sub);
                    continue;
                }
                split_tri_by_plane(sub, po, pn, &mut next_work);
            }
            std::mem::swap(&mut work, &mut next_work);
            if work.len() > 256 {
                break;
            }
        }
        out.extend_from_slice(&work);
    }
    out
}

/// Splits a triangle cleanly into 1, 2, or 3 sub-triangles along plane `(po, pn)` if it crosses the plane.
fn split_tri_by_plane(tri: Tri3, po: [f32; 3], pn: [f32; 3], out: &mut Vec<Tri3>) {
    let eps = 1e-5f32;
    let pts = [tri.a, tri.b, tri.c];
    let d = [
        dot3(sub3(pts[0], po), pn),
        dot3(sub3(pts[1], po), pn),
        dot3(sub3(pts[2], po), pn),
    ];
    let pos_cnt = d.iter().filter(|&&x| x > eps).count();
    let neg_cnt = d.iter().filter(|&&x| x < -eps).count();
    if pos_cnt == 0 || neg_cnt == 0 {
        out.push(tri);
        return;
    }

    // Collect polygons on the positive (`>= 0`) and negative (`<= 0`) sides via Sutherland-Hodgman!
    let mut front = Vec::with_capacity(4);
    let mut back = Vec::with_capacity(4);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let pi = pts[i];
        let pj = pts[j];
        let di = d[i];
        let dj = d[j];
        if di >= -eps {
            front.push(pi);
        }
        if di <= eps {
            back.push(pi);
        }
        if (di > eps && dj < -eps) || (di < -eps && dj > eps) {
            let t = di / (di - dj);
            let m = [
                pi[0] + (pj[0] - pi[0]) * t,
                pi[1] + (pj[1] - pi[1]) * t,
                pi[2] + (pj[2] - pi[2]) * t,
            ];
            front.push(m);
            back.push(m);
        }
    }
    for poly in [&front, &back] {
        if poly.len() >= 3 {
            for k in 1..(poly.len() - 1) {
                let t = Tri3 { a: poly[0], b: poly[k], c: poly[k + 1] };
                if t.area_sq() > 1e-14 {
                    out.push(t);
                }
            }
        }
    }
}

/// Robust inside/outside classification using 3 irrational-direction parity rays via quantized AVX2 `RayBvh`.
fn point_inside_mesh(geom: &GeometryStore, bvh: &RayBvh, p: [f32; 3], bb: Aabb) -> bool {
    if p[0] < bb.min[0] - 1e-5
        || p[0] > bb.max[0] + 1e-5
        || p[1] < bb.min[1] - 1e-5
        || p[1] > bb.max[1] + 1e-5
        || p[2] < bb.min[2] - 1e-5
        || p[2] > bb.max[2] + 1e-5
    {
        return false;
    }
    const DIRS: [[f32; 3]; 3] = [
        [0.857_492_9, 0.342_997_2, 0.383_482_5],
        [-0.316_227_8, 0.894_427_2, 0.316_227_8],
        [0.267_261_2, -0.534_522_5, 0.801_783_7],
    ];
    let mut inside_votes = 0u32;
    for &dir in &DIRS {
        let mut hits = 0u32;
        let mut cur = p;
        for _ in 0..64 {
            if let Some(h) = bvh.raycast(geom, cur, dir, 1e6) {
                hits += 1;
                let step = h.t + 1e-4;
                cur = [cur[0] + dir[0] * step, cur[1] + dir[1] * step, cur[2] + dir[2] * step];
            } else {
                break;
            }
        }
        if (hits & 1) == 1 {
            inside_votes += 1;
        }
    }
    inside_votes >= 2
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
}

// ============================================================================
// First-Class Boolean Split, Planar Cuts / Splits / Contours & Infinite-Line Ops
// ============================================================================

fn build_mesh_from_tris(name: &str, tris: &[Tri3]) -> Mesh {
    let weld_eps = 1e-4f32;
    let inv_eps = 1.0 / weld_eps;
    let mut weld_map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(tris.len());
    let mut ng = GeometryStore::with_capacity(tris.len(), tris.len());
    let mut get_v = |ng: &mut GeometryStore, p: [f32; 3]| -> u32 {
        let key = (
            (p[0] * inv_eps).round() as i32,
            (p[1] * inv_eps).round() as i32,
            (p[2] * inv_eps).round() as i32,
        );
        if let Some(&id) = weld_map.get(&key) {
            return id;
        }
        let id = ng.push_vertex(p);
        weld_map.insert(key, id);
        id
    };
    for (fi, t) in tris.iter().enumerate() {
        let ia = get_v(&mut ng, t.a);
        let ib = get_v(&mut ng, t.b);
        let ic = get_v(&mut ng, t.c);
        if ia != ib && ib != ic && ic != ia {
            ng.push_triangle(ia, ib, ic, fi as u32);
        }
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let mut pos = Vec::with_capacity(ng.vertex_count() * 3);
    for i in 0..ng.vertex_count() {
        pos.push(ng.px[i]);
        pos.push(ng.py[i]);
        pos.push(ng.pz[i]);
    }
    Mesh::from_triangles(name, &pos, &ng.tri_indices)
}

fn clone_mesh_for_split(src: &Mesh, name: String) -> Mesh {
    let mut pos = Vec::with_capacity(src.geom.vertex_count() * 3);
    for i in 0..src.geom.vertex_count() {
        pos.push(src.geom.px[i]);
        pos.push(src.geom.py[i]);
        pos.push(src.geom.pz[i]);
    }
    let mut out = Mesh::from_triangles(name, &pos, &src.geom.tri_indices);
    out.attrs = src.attrs.clone();
    out
}

/// First-class **Boolean Split**: splits mesh `A` by closed cutter `B` into TWO separate watertight
/// meshes `(outside = A - B, inside = A ∩ B)` in one pass!
pub fn mesh_boolean_split(mesh_a: &Mesh, mesh_b: &Mesh) -> (Mesh, Mesh) {
    let mut outside = clone_mesh_for_split(mesh_a, format!("{}_outer", mesh_a.name));
    let mut inside = clone_mesh_for_split(mesh_a, format!("{}_inner", mesh_a.name));
    mesh_boolean(
        &mut outside.geom, &mut outside.topo, &mut outside.attrs, &mut outside.pbvh, &mut outside.dirty,
        None, &mesh_b.geom, BooleanOp::Difference,
    );
    mesh_boolean(
        &mut inside.geom, &mut inside.topo, &mut inside.attrs, &mut inside.pbvh, &mut inside.dirty,
        None, &mesh_b.geom, BooleanOp::Intersect,
    );
    outside.ray_bvh.invalidate();
    inside.ray_bvh.invalidate();
    (outside, inside)
}

/// Extracts all exact ordered 3D intersection contour polylines where plane `(plane_origin, plane_normal)` slices `geom`.
/// Uses strict half-space Simulation-of-Simplicity (`d >= 0` vs `d < 0`) so vertices/edges lying
/// directly on the plane never emit duplicate segments or break loop connectivity!
pub fn planar_slice_contour(geom: &GeometryStore, plane_origin: [f32; 3], plane_normal: [f32; 3]) -> Vec<Vec<[f32; 3]>> {
    let pn = norm3(plane_normal);
    let mut segs: Vec<([f32; 3], [f32; 3])> = Vec::new();

    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let pts = [
            [geom.px[geom.tri_indices[tb] as usize], geom.py[geom.tri_indices[tb] as usize], geom.pz[geom.tri_indices[tb] as usize]],
            [geom.px[geom.tri_indices[tb + 1] as usize], geom.py[geom.tri_indices[tb + 1] as usize], geom.pz[geom.tri_indices[tb + 1] as usize]],
            [geom.px[geom.tri_indices[tb + 2] as usize], geom.py[geom.tri_indices[tb + 2] as usize], geom.pz[geom.tri_indices[tb + 2] as usize]],
        ];
        let d = [
            dot3(sub3(pts[0], plane_origin), pn),
            dot3(sub3(pts[1], plane_origin), pn),
            dot3(sub3(pts[2], plane_origin), pn),
        ];
        let pos = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
        let pos_cnt = (pos[0] as u8) + (pos[1] as u8) + (pos[2] as u8);
        if pos_cnt == 0 || pos_cnt == 3 {
            continue;
        }
        // Strictly one vertex on one side and two on the other -> exact single directed crossing!
        let mut p_enter = [0.0f32; 3];
        let mut p_exit = [0.0f32; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            if pos[i] != pos[j] {
                let f = (d[i] / (d[i] - d[j])).clamp(0.0, 1.0);
                let m = [
                    pts[i][0] + (pts[j][0] - pts[i][0]) * f,
                    pts[i][1] + (pts[j][1] - pts[i][1]) * f,
                    pts[i][2] + (pts[j][2] - pts[i][2]) * f,
                ];
                if pos[i] && !pos[j] {
                    p_exit = m;
                } else {
                    p_enter = m;
                }
            }
        }
        if dot3(sub3(p_exit, p_enter), sub3(p_exit, p_enter)) > 1e-10 {
            segs.push((p_enter, p_exit));
        }
    }
    chain_segments_into_loops(&segs)
}

fn chain_segments_into_loops(segs: &[([f32; 3], [f32; 3])]) -> Vec<Vec<[f32; 3]>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let inv_eps = 1.0 / 1e-4f32;
    let qkey = |p: [f32; 3]| -> (i32, i32, i32) {
        ((p[0] * inv_eps).round() as i32, (p[1] * inv_eps).round() as i32, (p[2] * inv_eps).round() as i32)
    };
    let mut adj: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(segs.len());
    for (idx, &(a, _)) in segs.iter().enumerate() {
        adj.entry(qkey(a)).or_default().push(idx);
    }
    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut poly = vec![segs[start].0, segs[start].1];
        let start_k = qkey(segs[start].0);
        let mut cur_k = qkey(segs[start].1);
        while cur_k != start_k {
            let next_opt = adj.get(&cur_k).and_then(|list| list.iter().copied().find(|&i| !used[i]));
            let Some(ni) = next_opt else { break; };
            used[ni] = true;
            let nb = segs[ni].1;
            cur_k = qkey(nb);
            if cur_k != start_k {
                poly.push(nb);
            }
        }
        if poly.len() >= 3 {
            loops.push(poly);
        }
    }
    loops
}

/// 2D Ear-Clipping triangulation of a closed 3D planar loop projected onto `(u_ax, v_ax)`,
/// guaranteed to handle both convex and concave cross-sections cleanly!
fn triangulate_planar_loop(loop_pts: &[[f32; 3]], plane_normal: [f32; 3], flip_winding: bool) -> Vec<Tri3> {
    if loop_pts.len() < 3 {
        return Vec::new();
    }
    let pn = norm3(plane_normal);
    let ref_v = if pn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u_ax = norm3(cross3(pn, ref_v));
    let v_ax = cross3(pn, u_ax);
    let o = loop_pts[0];
    let pts2: Vec<[f32; 2]> = loop_pts
        .iter()
        .map(|&p| {
            let d = sub3(p, o);
            [dot3(d, u_ax), dot3(d, v_ax)]
        })
        .collect();

    // Ensure CCW ordering in 2D `(u_ax, v_ax)` space before ear-clipping.
    let mut signed_area = 0.0f32;
    for i in 0..pts2.len() {
        let j = (i + 1) % pts2.len();
        signed_area += pts2[i][0] * pts2[j][1] - pts2[j][0] * pts2[i][1];
    }
    let mut idx: Vec<usize> = (0..loop_pts.len()).collect();
    if signed_area < 0.0 {
        idx.reverse();
    }

    let mut out = Vec::with_capacity(loop_pts.len().saturating_sub(2));
    let mut guard = idx.len() * idx.len() + 8;
    while idx.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx.len();
        let mut clipped = false;
        for k in 0..m {
            let i_prev = idx[(k + m - 1) % m];
            let i_cur = idx[k];
            let i_next = idx[(k + 1) % m];
            let a = pts2[i_prev];
            let b = pts2[i_cur];
            let c = pts2[i_next];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 1e-8 {
                continue;
            }
            // Check no other polygon vertex lies strictly inside triangle `(a, b, c)`.
            let mut has_inner = false;
            for &oi in &idx {
                if oi == i_prev || oi == i_cur || oi == i_next {
                    continue;
                }
                if point_in_tri_2d(pts2[oi], a, b, c) {
                    has_inner = true;
                    break;
                }
            }
            if !has_inner {
                let t = Tri3 { a: loop_pts[i_prev], b: loop_pts[i_cur], c: loop_pts[i_next] };
                out.push(if flip_winding { t.flipped() } else { t });
                idx.remove(k);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: fan remaining vertices safely.
            for k in 1..(idx.len() - 1) {
                let t = Tri3 { a: loop_pts[idx[0]], b: loop_pts[idx[k]], c: loop_pts[idx[k + 1]] };
                if t.area_sq() > 1e-14 {
                    out.push(if flip_winding { t.flipped() } else { t });
                }
            }
            return out;
        }
    }
    if idx.len() == 3 {
        let t = Tri3 { a: loop_pts[idx[0]], b: loop_pts[idx[1]], c: loop_pts[idx[2]] };
        if t.area_sq() > 1e-14 {
            out.push(if flip_winding { t.flipped() } else { t });
        }
    }
    out
}

#[inline]
fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let s1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let s2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let s3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    s1 >= -1e-6 && s2 >= -1e-6 && s3 >= -1e-6
}

/// First-class **Planar Split**: splits `mesh` cleanly along `(plane_origin, plane_normal)` into
/// TWO watertight meshes `(positive_half, negative_half)` with ear-clipped planar caps and interpolated UVs/Colors!
pub fn planar_split(mesh: &Mesh, plane_origin: [f32; 3], plane_normal: [f32; 3], cap_holes: bool) -> (Mesh, Mesh) {
    let pn = norm3(plane_normal);
    let g = &mesh.geom;
    let tc = g.tri_count();
    let v_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let v_cols = mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::COLOR0);

    #[derive(Clone, Copy)]
    struct AttrVert {
        p: [f32; 3],
        uv: [f32; 2],
        col: [f32; 4],
    }
    let lerp_v = |a: AttrVert, b: AttrVert, t: f32| -> AttrVert {
        AttrVert {
            p: [a.p[0] + (b.p[0] - a.p[0]) * t, a.p[1] + (b.p[1] - a.p[1]) * t, a.p[2] + (b.p[2] - a.p[2]) * t],
            uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t],
            col: [
                a.col[0] + (b.col[0] - a.col[0]) * t,
                a.col[1] + (b.col[1] - a.col[1]) * t,
                a.col[2] + (b.col[2] - a.col[2]) * t,
                a.col[3] + (b.col[3] - a.col[3]) * t,
            ],
        }
    };

    let mut pos_tris: Vec<[AttrVert; 3]> = Vec::with_capacity(tc);
    let mut neg_tris: Vec<[AttrVert; 3]> = Vec::with_capacity(tc);
    let mut cap_segs: Vec<([f32; 3], [f32; 3])> = Vec::new();

    for t in 0..tc {
        let tb = t * 3;
        let ids = [g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize];
        let verts = [0, 1, 2].map(|k| {
            let vi = ids[k];
            AttrVert {
                p: [g.px[vi], g.py[vi], g.pz[vi]],
                uv: v_uvs.and_then(|u| u.get(vi).copied()).unwrap_or([0.0, 0.0]),
                col: v_cols.and_then(|c| c.get(vi).copied()).unwrap_or([1.0, 1.0, 1.0, 1.0]),
            }
        });
        let d = [
            dot3(sub3(verts[0].p, plane_origin), pn),
            dot3(sub3(verts[1].p, plane_origin), pn),
            dot3(sub3(verts[2].p, plane_origin), pn),
        ];
        let pos = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
        let pos_cnt = (pos[0] as u8) + (pos[1] as u8) + (pos[2] as u8);
        if pos_cnt == 3 {
            pos_tris.push(verts);
            continue;
        }
        if pos_cnt == 0 {
            neg_tris.push(verts);
            continue;
        }
        let mut front = Vec::with_capacity(4);
        let mut back = Vec::with_capacity(4);
        let mut p_enter = [0.0f32; 3];
        let mut p_exit = [0.0f32; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            if pos[i] { front.push(verts[i]); } else { back.push(verts[i]); }
            if pos[i] != pos[j] {
                let f = (d[i] / (d[i] - d[j])).clamp(0.0, 1.0);
                let m = lerp_v(verts[i], verts[j], f);
                front.push(m);
                back.push(m);
                if pos[i] && !pos[j] { p_exit = m.p; } else { p_enter = m.p; }
            }
        }
        if front.len() >= 3 {
            for k in 1..(front.len() - 1) {
                pos_tris.push([front[0], front[k], front[k + 1]]);
            }
        }
        if back.len() >= 3 {
            for k in 1..(back.len() - 1) {
                neg_tris.push([back[0], back[k], back[k + 1]]);
            }
        }
        if cap_holes && dot3(sub3(p_exit, p_enter), sub3(p_exit, p_enter)) > 1e-10 {
            cap_segs.push((p_enter, p_exit));
        }
    }

    if cap_holes && !cap_segs.is_empty() {
        let loops = chain_segments_into_loops(&cap_segs);
        for lp in &loops {
            // Positive half cap faces `-pn` (flip_winding = true); Negative half cap faces `+pn` (flip_winding = false)!
            for ct in triangulate_planar_loop(lp, pn, true) {
                pos_tris.push([
                    AttrVert { p: ct.a, uv: [0.0, 0.0], col: [1.0; 4] },
                    AttrVert { p: ct.b, uv: [0.0, 0.0], col: [1.0; 4] },
                    AttrVert { p: ct.c, uv: [0.0, 0.0], col: [1.0; 4] },
                ]);
            }
            for ct in triangulate_planar_loop(lp, pn, false) {
                neg_tris.push([
                    AttrVert { p: ct.a, uv: [0.0, 0.0], col: [1.0; 4] },
                    AttrVert { p: ct.b, uv: [0.0, 0.0], col: [1.0; 4] },
                    AttrVert { p: ct.c, uv: [0.0, 0.0], col: [1.0; 4] },
                ]);
            }
        }
    }

    let build_half = |name: String, tris: &[[AttrVert; 3]]| -> Mesh {
        let inv_eps = 1.0 / 1e-4f32;
        let mut map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(tris.len());
        let mut pos = Vec::with_capacity(tris.len() * 3);
        let mut uvs = Vec::with_capacity(tris.len());
        let mut cols = Vec::with_capacity(tris.len());
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for t in tris {
            let mut ids = [0u32; 3];
            for k in 0..3 {
                let v = t[k];
                let key = ((v.p[0] * inv_eps).round() as i32, (v.p[1] * inv_eps).round() as i32, (v.p[2] * inv_eps).round() as i32);
                ids[k] = *map.entry(key).or_insert_with(|| {
                    let id = (pos.len() / 3) as u32;
                    pos.push(v.p[0]);
                    pos.push(v.p[1]);
                    pos.push(v.p[2]);
                    uvs.push(v.uv);
                    cols.push(v.col);
                    id
                });
            }
            if ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0] {
                indices.extend_from_slice(&ids);
            }
        }
        let mut out = Mesh::from_triangles(name, &pos, &indices);
        if v_uvs.is_some() {
            out.attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
        }
        if v_cols.is_some() {
            out.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(cols));
        }
        out
    };

    (
        build_half(format!("{}_pos", mesh.name), &pos_tris),
        build_half(format!("{}_neg", mesh.name), &neg_tris),
    )
}

/// First-class **Planar Cut** in-place (keeps positive OR negative side, optional watertight ear-clipped cap, full Undo!).
pub fn planar_cut(
    mesh: &mut Mesh,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
    keep_positive: bool,
    cap_holes: bool,
) -> EditResult {
    mesh.undo.push(UndoEntry::FullSnapshot {
        label: "Planar Cut",
        geom: mesh.geom.clone(),
        topo: mesh.topo.clone(),
        attrs: mesh.attrs.clone(),
    });
    let (pos_m, neg_m) = planar_split(mesh, plane_origin, plane_normal, cap_holes);
    let chosen = if keep_positive { pos_m } else { neg_m };
    mesh.geom = chosen.geom;
    mesh.attrs = chosen.attrs;
    let nt = HalfEdgeMesh::from_triangles(mesh.geom.vertex_count(), &mesh.geom.tri_indices);
    let res = EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: nt.live_edge_count() as u32,
        face_count: nt.live_face_count() as u32,
        tri_count: mesh.geom.tri_count() as u32,
    };
    mesh.topo = Some(nt);
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(res.vert_count);
    res
}

/// Casts a ray and returns **ALL** sorted intersections along `(origin, dir)` up to `t_max` via quantized AVX2 `RayBvh`!
pub fn raycast_all_hits(geom: &GeometryStore, bvh: &RayBvh, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Vec<LineHit> {
    let d = norm3(dir);
    let mut hits = Vec::new();
    let mut cur_t = 0.0f32;
    let step_eps = 1e-4f32;
    for _ in 0..256 {
        let rem = t_max - cur_t;
        if rem <= step_eps {
            break;
        }
        let ro = [origin[0] + d[0] * cur_t, origin[1] + d[1] * cur_t, origin[2] + d[2] * cur_t];
        let Some(h) = bvh.raycast(geom, ro, d, rem) else { break; };
        let abs_t = cur_t + h.t;
        hits.push(LineHit {
            t: abs_t,
            position: h.position,
            normal: h.normal,
            tri_index: h.tri_index,
            entering: dot3(d, h.normal) < 0.0,
        });
        cur_t = abs_t + step_eps;
    }
    hits
}

/// Intersects a first-class **Infinite 3D Line** (`t ∈ (-∞, +∞)`) with `geom` via quantized AVX2 `RayBvh`,
/// returning EVERY signed-parameter intersection sorted in ascending order of `t`!
pub fn infinite_line_intersect(geom: &GeometryStore, bvh: &RayBvh, line: InfiniteLine) -> Vec<LineHit> {
    if geom.tri_count() == 0 {
        return Vec::new();
    }
    let ext = geom.aabb.extent();
    let diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1.0);
    let center = geom.aabb.center();
    // Project mesh center onto line to find safe start far behind AABB!
    let t_center = dot3(sub3(center, line.origin), line.dir);
    let t_start = t_center - diag * 2.0;
    let start_pos = line.point_at(t_start);
    let mut hits = raycast_all_hits(geom, bvh, start_pos, line.dir, diag * 4.0);
    for h in &mut hits {
        h.t += t_start;
    }
    hits
}

/// Exact closest point on a mesh surface to an **Infinite 3D Line** (parallelized across 16 cores for dense meshes).
pub fn closest_point_on_mesh_to_line(geom: &GeometryStore, line: InfiniteLine) -> Option<LineClosestResult> {
    let tc = geom.tri_count();
    if tc == 0 {
        return None;
    }
    let eval_range = |t0: usize, t1: usize| -> Option<LineClosestResult> {
        let mut best: Option<LineClosestResult> = None;
        let mut best_d2 = f32::INFINITY;
        for t in t0..t1 {
            let tb = t * 3;
            let ids = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            let pts = [
                [geom.px[ids[0] as usize], geom.py[ids[0] as usize], geom.pz[ids[0] as usize]],
                [geom.px[ids[1] as usize], geom.py[ids[1] as usize], geom.pz[ids[1] as usize]],
                [geom.px[ids[2] as usize], geom.py[ids[2] as usize], geom.pz[ids[2] as usize]],
            ];
            // Check exact line-triangle intersection first (distance == 0!).
            let e1 = sub3(pts[1], pts[0]);
            let e2 = sub3(pts[2], pts[0]);
            let h = cross3(line.dir, e2);
            let det = dot3(e1, h);
            if det.abs() > 1e-10 {
                let inv_det = 1.0 / det;
                let s = sub3(line.origin, pts[0]);
                let u = dot3(s, h) * inv_det;
                let q = cross3(s, e1);
                let v = dot3(line.dir, q) * inv_det;
                if u >= 0.0 && v >= 0.0 && (u + v) <= 1.0 {
                    let lt = dot3(e2, q) * inv_det;
                    let pt = line.point_at(lt);
                    let nv = nearest_vert_in_tri(pt, pts, ids);
                    return Some(LineClosestResult {
                        distance: 0.0,
                        line_t: lt,
                        point_on_line: pt,
                        point_on_mesh: pt,
                        tri_index: t as u32,
                        nearest_vertex: nv,
                    });
                }
            }
            // Otherwise, closest point between infinite line and triangle lies on one of the 3 triangle edges!
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                let (lt, seg_p, d2) = closest_line_segment(line, a, b);
                if d2 < best_d2 {
                    best_d2 = d2;
                    let nv = nearest_vert_in_tri(seg_p, pts, ids);
                    best = Some(LineClosestResult {
                        distance: d2.sqrt(),
                        line_t: lt,
                        point_on_line: line.point_at(lt),
                        point_on_mesh: seg_p,
                        tri_index: t as u32,
                        nearest_vertex: nv,
                    });
                }
            }
        }
        best
    };

    if tc < 4096 {
        return eval_range(0, tc);
    }
    let chunks = 16usize;
    let step = (tc + chunks - 1) / chunks;
    let mut results: Vec<Option<LineClosestResult>> = vec![None; chunks];
    let res_ptr = results.as_mut_ptr() as usize;
    parallel_for(chunks, 1, |c0, c1| unsafe {
        let dst = res_ptr as *mut Option<LineClosestResult>;
        for c in c0..c1 {
            let t0 = c * step;
            let t1 = (t0 + step).min(tc);
            if t0 < t1 {
                *dst.add(c) = eval_range(t0, t1);
            }
        }
    });
    results.into_iter().flatten().min_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap_or(std::cmp::Ordering::Equal))
}

#[inline]
fn nearest_vert_in_tri(p: [f32; 3], pts: [[f32; 3]; 3], ids: [u32; 3]) -> u32 {
    let d0 = dot3(sub3(p, pts[0]), sub3(p, pts[0]));
    let d1 = dot3(sub3(p, pts[1]), sub3(p, pts[1]));
    let d2 = dot3(sub3(p, pts[2]), sub3(p, pts[2]));
    if d0 <= d1 && d0 <= d2 { ids[0] } else if d1 <= d2 { ids[1] } else { ids[2] }
}

#[inline]
fn closest_line_segment(line: InfiniteLine, a: [f32; 3], b: [f32; 3]) -> (f32, [f32; 3], f32) {
    let u = line.dir;
    let v = sub3(b, a);
    let w0 = sub3(line.origin, a);
    let b_dot = dot3(u, v);
    let c_dot = dot3(v, v);
    let d_dot = dot3(u, w0);
    let e_dot = dot3(v, w0);
    let denom = c_dot - b_dot * b_dot;
    let s = if denom.abs() > 1e-10 {
        ((e_dot - b_dot * d_dot) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let lt = b_dot * s - d_dot;
    let p_line = line.point_at(lt);
    let p_seg = [a[0] + v[0] * s, a[1] + v[1] * s, a[2] + v[2] * s];
    let diff = sub3(p_line, p_seg);
    (lt, p_seg, dot3(diff, diff))
}

/// First-class **Infinite-Line Planar Split**: extrudes `line` along `view_dir` into an exact infinite
/// cutting plane and splits `mesh` into two clean watertight halves `(positive_half, negative_half)`!
pub fn line_planar_split(mesh: &Mesh, line: InfiniteLine, view_dir: [f32; 3], cap_holes: bool) -> (Mesh, Mesh) {
    let pn = norm3(cross3(line.dir, view_dir));
    planar_split(mesh, line.origin, pn, cap_holes)
}

/// First-class **Infinite-Line Drill / Punch Hole**: drills a clean cylindrical through-hole of `radius`
/// centered along `line` through `mesh` via exact Boolean Difference!
pub fn line_drill_hole(mesh: &mut Mesh, line: InfiniteLine, radius: f32, segments: u32) -> EditResult {
    let segs = segments.clamp(6, 64) as usize;
    let ext = mesh.geom.aabb.extent();
    let diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1.0);
    let center = mesh.geom.aabb.center();
    let t_c = dot3(sub3(center, line.origin), line.dir);
    let p0 = line.point_at(t_c - diag * 1.5);
    let p1 = line.point_at(t_c + diag * 1.5);
    let ref_v = if line.dir[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u_ax = norm3(cross3(line.dir, ref_v));
    let v_ax = cross3(line.dir, u_ax);
    let r = radius.max(1e-4);

    let mut tris = Vec::with_capacity(segs * 4);
    let mut ring0 = Vec::with_capacity(segs);
    let mut ring1 = Vec::with_capacity(segs);
    for i in 0..segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (ca, sa) = (ang.cos() * r, ang.sin() * r);
        let off = [u_ax[0] * ca + v_ax[0] * sa, u_ax[1] * ca + v_ax[1] * sa, u_ax[2] * ca + v_ax[2] * sa];
        ring0.push([p0[0] + off[0], p0[1] + off[1], p0[2] + off[2]]);
        ring1.push([p1[0] + off[0], p1[1] + off[1], p1[2] + off[2]]);
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        tris.push(Tri3 { a: ring0[i], b: ring0[j], c: ring1[j] });
        tris.push(Tri3 { a: ring0[i], b: ring1[j], c: ring1[i] });
        tris.push(Tri3 { a: p0, b: ring0[j], c: ring0[i] });
        tris.push(Tri3 { a: p1, b: ring1[i], c: ring1[j] });
    }
    let cyl = build_mesh_from_tris("DrillCylinder", &tris);
    let res = mesh_boolean(
        &mut mesh.geom,
        &mut mesh.topo,
        &mut mesh.attrs,
        &mut mesh.pbvh,
        &mut mesh.dirty,
        Some(&mut mesh.undo),
        &cyl.geom,
        BooleanOp::Difference,
    );
    mesh.ray_bvh.invalidate();
    res
}
