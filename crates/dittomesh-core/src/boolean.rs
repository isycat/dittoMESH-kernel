//! Fast Manifold Mesh Boolean Engine (`boolean.rs`) — Blender 5 Manifold / Float Boolean parity.
//!
//! Performs Union, Difference (`A - B`), and Intersect (`A & B`) on closed triangle meshes using:
//! 1. Quantized AVX2 `RayBvh` acceleration for AABB-filtered plane-triangle splitting (O(N log N)).
//! 2. Conformal plane-clipping of every intersecting triangle into exact sub-triangles along seam planes.
//! 3. Multi-ray parity inside/outside classification via `RayBvh` (immune to edge/vertex grazing).
//! 4. Spatial-hash seam welding and clean `HalfEdgeMesh` output.
//!
//! Note: For exact B-Rep CAD booleans, `dittomesh` links directly to `dittoCAD`'s CAD kernel via `cad_bridge.rs`.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::carry::Carry;
use crate::data_transfer::closest_point_on_triangle;
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity};
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::{Aabb, GeometryStore};
use crate::pbvh::Pbvh;
use crate::pool::{map_parts, parallel_for};
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};
use crate::weight_paint::VertexKdTree;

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
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    /// The triangle of its mesh that this is a piece of, or [`NONE`].
    from: u32,
}

#[inline]
fn to_f64(p: [f32; 3]) -> [f64; 3] {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

#[inline]
fn to_f32(p: [f64; 3]) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

#[inline]
fn sub3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Tri3 {
    #[inline]
    fn aabb(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        bb.expand_point(to_f32(self.a));
        bb.expand_point(to_f32(self.b));
        bb.expand_point(to_f32(self.c));
        bb
    }

    #[inline]
    fn centroid(&self) -> [f64; 3] {
        [
            (self.a[0] + self.b[0] + self.c[0]) * (1.0 / 3.0),
            (self.a[1] + self.b[1] + self.c[1]) * (1.0 / 3.0),
            (self.a[2] + self.b[2] + self.c[2]) * (1.0 / 3.0),
        ]
    }

    #[inline]
    fn normal(&self) -> [f64; 3] {
        let e1 = sub3_f64(self.b, self.a);
        let e2 = sub3_f64(self.c, self.a);
        let cr = cross3_f64(e1, e2);
        let inv = 1.0 / dot3_f64(cr, cr).sqrt().max(1e-20);
        [cr[0] * inv, cr[1] * inv, cr[2] * inv]
    }

    #[inline]
    fn area_sq(&self) -> f64 {
        let cr = cross3_f64(sub3_f64(self.b, self.a), sub3_f64(self.c, self.a));
        0.25 * dot3_f64(cr, cr)
    }

    #[inline]
    fn flipped(self) -> Self {
        Self { b: self.c, c: self.b, ..self }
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
        u.push(UndoEntry::snapshot("Mesh Boolean", geom_a, topo_a.as_ref(), attrs_a));
    }

    let (ng, nt, res) = combine(geom_a, topo_a.as_ref(), attrs_a, None, geom_b, op);
    *geom_a = ng;
    *topo_a = Some(nt);
    pbvh_a.invalidate();
    dirty_a.mark_all_dirty(res.vert_count);
    res
}

/// Builds the result of `op` between a mesh and the solid `geom_b`, and moves the attributes over to
/// it. With `part`, only those triangles of the mesh take part and the others are left out.
pub(crate) fn combine(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    part: Option<&[u32]>,
    geom_b: &GeometryStore,
    op: BooleanOp,
) -> (GeometryStore, HalfEdgeMesh, EditResult) {
    let only = part.map(|part| {
        let mut only = geom.clone_for_undo();
        only.tri_indices = part.iter().flat_map(|&t| geom.tri_indices[t as usize * 3..][..3].iter().copied()).collect();
        only.tri_to_face = (0..part.len() as u32).collect();
        only
    });
    let geom_a = only.as_ref().unwrap_or(geom);
    let mut bvh_a = RayBvh::new();
    bvh_a.build(geom_a);
    let mut bvh_b = RayBvh::new();
    bvh_b.build(geom_b);

    let (tris_a, bbs_a, normals_a, total_bb_a) = extract_tris_with_meta(geom_a);
    let (tris_b, bbs_b, normals_b, gb_copy_bb) = extract_tris_with_meta(geom_b);

    // 1. Split every triangle of A that overlaps B's AABB against intersecting triangles of B (and vice versa).
    let split_a = split_mesh_against(&tris_a, &bbs_a, &normals_a, &tris_b, &bbs_b, &normals_b, &bvh_b, gb_copy_bb);
    let split_b = split_mesh_against(&tris_b, &bbs_b, &normals_b, &tris_a, &bbs_a, &normals_a, &bvh_a, total_bb_a);

    // 2. Classify every sub-triangle centroid via exact two-sided normal probing so flush/same-normal
    //    AND opposite-normal coplanar boundary faces resolve cleanly with ZERO duplicate overlapping triangles!
    let mut kept: Vec<Tri3> = Vec::with_capacity(split_a.len() + split_b.len());

    for (t, [in_pos, in_neg]) in sides_inside(split_a, &tris_b, &normals_b, &bvh_b, gb_copy_bb) {
        let keep = if in_pos == in_neg {
            let in_b = in_pos;
            match op {
                BooleanOp::Union | BooleanOp::Difference => !in_b,
                BooleanOp::Intersect => in_b,
                BooleanOp::Slice => true,
            }
        } else if !in_pos && in_neg {
            // Same-orientation coplanar boundary (tie-broken to A -> zero duplicate faces!).
            match op {
                BooleanOp::Union | BooleanOp::Intersect | BooleanOp::Slice => true,
                BooleanOp::Difference => false,
            }
        } else {
            // Opposite-orientation coplanar boundary (kissing flush face!).
            match op {
                BooleanOp::Union | BooleanOp::Intersect => false,
                BooleanOp::Difference | BooleanOp::Slice => true,
            }
        };
        if keep {
            kept.push(t);
        }
    }

    for (t, [in_pos, in_neg]) in sides_inside(split_b, &tris_a, &normals_a, &bvh_a, total_bb_a) {
        let t = Tri3 { from: NONE, ..t };
        if in_pos == in_neg {
            let in_a = in_pos;
            match op {
                BooleanOp::Union => {
                    if !in_a { kept.push(t); }
                }
                BooleanOp::Difference => {
                    if in_a { kept.push(t.flipped()); }
                }
                BooleanOp::Intersect => {
                    if in_a { kept.push(t); }
                }
                BooleanOp::Slice => {
                    if in_a {
                        kept.push(t);
                        kept.push(t.flipped());
                    }
                }
            }
        }
        // Coplanar B triangles are already tie-broken cleanly by A above (zero duplicates!).
    }

    // 3. Weld the pieces along the seams, and give what is left of A its attributes back. The faces
    //    that come from B get none: its surface is not that of this mesh.
    finish_combine(geom, geom_a, topo, attrs, part, &tris_a, &kept)
}

fn finish_combine(
    geom: &GeometryStore,
    geom_a: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    part: Option<&[u32]>,
    tris_a: &[Tri3],
    kept: &[Tri3],
) -> (GeometryStore, HalfEdgeMesh, EditResult) {
    let mut carry = Carry::new(geom, topo, attrs);
    let whole = |t: u32| part.map_or(t, |part| part[t as usize]);
    let (mut ng, corners) = weld_tris(kept);
    if carry.is_active() {
        let vc = ng.vertex_count();
        let mut seen = BitSet::new(vc);
        carry.reset_verts(vc);
        let mut buf = [(0u32, 0.0f32); 3];
        for (t, ids) in kept.iter().zip(&corners).filter(|(t, _)| t.from != NONE) {
            let tri = tris_a[t.from as usize];
            let base = t.from as usize * 3;
            for (&v, p) in ids.iter().zip([t.a, t.b, t.c]) {
                if !seen.get(v as usize) {
                    // A vertex on an edge or a corner takes nothing from the rest of the triangle.
                    let weights = closest_point_on_triangle(to_f32(p), to_f32(tri.a), to_f32(tri.b), to_f32(tri.c))
                        .1
                        .map(|w| if w < 1e-4 { 0.0 } else { w });
                    let sum: f32 = weights.iter().sum();
                    let mut n = 0usize;
                    for k in 0..3 {
                        if weights[k] > 0.0 {
                            buf[n] = (geom_a.tri_indices[base + k], weights[k] / sum);
                            n += 1;
                        }
                    }
                    if n > 0 {
                        seen.set(v as usize, true);
                        carry.set_vert_slice(v, &buf[..n]);
                    }
                }
            }
        }
    }
    heal_t_junctions(&mut ng);
    carry.faces_from(
        ng.tri_to_face
            .iter()
            .map(|&piece| match kept[piece as usize].from {
                NONE => NONE,
                t => geom.tri_to_face.get(whole(t) as usize).copied().unwrap_or(whole(t)),
            })
            .collect(),
    );
    ng.tri_to_face = (0..ng.tri_count() as u32).collect();
    ng.recompute_normals_full();
    ng.recompute_aabb();
    let nt = HalfEdgeMesh::from_triangles(ng.vertex_count(), &ng.tri_indices);
    let res = EditResult::of(&ng, &nt);
    carry.finish(&ng, Some(&nt), attrs);
    (ng, nt, res)
}

/// The triangles that have an area, each with whether the places just in front of it and just behind it are inside the
/// mesh. Genuine coplanar boundary triangles are detected directly against triangles of `geom` (never via a fixed
/// normal-offset probe that could step across a nearby non-coplanar wall).
fn sides_inside(
    mut tris: Vec<(Tri3, bool)>,
    other_tris: &[Tri3],
    other_normals: &[[f64; 3]],
    bvh: &RayBvh,
    bb: Aabb,
) -> impl Iterator<Item = (Tri3, [bool; 2])> {
    const COPLANAR_EPS: f64 = 1e-5;
    const COPLANAR_EPS2: f32 = (COPLANAR_EPS * COPLANAR_EPS) as f32;
    const COPLANAR_NORMAL_DOT: f64 = 0.9999;
    tris.retain(|(t, _)| t.area_sq() > 1e-24);
    let pad_min = [bb.min[0] as f64 - COPLANAR_EPS, bb.min[1] as f64 - COPLANAR_EPS, bb.min[2] as f64 - COPLANAR_EPS];
    let pad_max = [bb.max[0] as f64 + COPLANAR_EPS, bb.max[1] as f64 + COPLANAR_EPS, bb.max[2] as f64 + COPLANAR_EPS];
    let use_bvh = bvh.is_valid();
    let sides = map_parts(tris.len(), 256, |range| {
        let mut cands: Vec<u32> = Vec::with_capacity(16);
        tris[range]
            .iter()
            .map(|&(t, near_other)| {
                let c = t.centroid();
                if c[0] < pad_min[0]
                    || c[0] > pad_max[0]
                    || c[1] < pad_min[1]
                    || c[1] > pad_max[1]
                    || c[2] < pad_min[2]
                    || c[2] > pad_max[2]
                {
                    return [false, false];
                }
                if near_other && use_bvh {
                    let cf = to_f32(c);
                    let qeps = COPLANAR_EPS as f32 * 2.0;
                    cands.clear();
                    bvh.query_aabb(
                        [cf[0] - qeps, cf[1] - qeps, cf[2] - qeps],
                        [cf[0] + qeps, cf[1] + qeps, cf[2] + qeps],
                        &mut cands,
                    );
                    if !cands.is_empty() {
                        let n = t.normal();
                        let mut best_d2 = COPLANAR_EPS2;
                        let mut best_dot = 0.0f64;
                        for &oi_u32 in &cands {
                            let oi = oi_u32 as usize;
                            let d = dot3_f64(n, other_normals[oi]);
                            if d.abs() < COPLANAR_NORMAL_DOT {
                                continue;
                            }
                            let ot = other_tris[oi];
                            let (dist2, _) = closest_point_on_triangle(cf, to_f32(ot.a), to_f32(ot.b), to_f32(ot.c));
                            if dist2 < best_d2 {
                                best_d2 = dist2;
                                best_dot = d;
                            }
                        }
                        if best_dot != 0.0 {
                            return if best_dot > 0.0 { [false, true] } else { [true, false] };
                        }
                    }
                }
                let inside = point_inside_mesh(bvh, c, bb);
                [inside, inside]
            })
            .collect()
    });
    tris.into_iter().map(|(t, _)| t).zip(sides)
}

/// Joins triangles where their corners meet within Euclidean `WELD_EPS`. Every triangle of the result has the place of
/// its source in `tris` as its face. Also returns the vertices of each source triangle.
fn weld_tris(tris: &[Tri3]) -> (GeometryStore, Vec<[u32; 3]>) {
    const WELD_EPS: f64 = 8e-6;
    const WELD_EPS2: f64 = WELD_EPS * WELD_EPS;
    const CELL: f64 = 1.6e-5;
    const INV_CELL: f64 = 1.0 / CELL;
    let mut heads: DetHashMap<[i32; 3], u32> = det_map_with_capacity(tris.len());
    let mut next: Vec<u32> = Vec::with_capacity(tris.len());
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(tris.len());
    let mut geom = GeometryStore::with_capacity(tris.len(), tris.len());
    let mut vertex = |geom: &mut GeometryStore, p: [f64; 3]| -> u32 {
        let own_key = [
            (p[0] * INV_CELL).floor() as i32,
            (p[1] * INV_CELL).floor() as i32,
            (p[2] * INV_CELL).floor() as i32,
        ];
        let mut best_id = NONE;
        let mut best_d2 = WELD_EPS2;
        let mut cur = heads.get(&own_key).copied().unwrap_or(NONE);
        while cur != NONE {
            let q = pts[cur as usize];
            let d = sub3_f64(p, q);
            let d2 = dot3_f64(d, d);
            if d2 == 0.0 {
                return cur;
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = cur;
            }
            cur = next[cur as usize];
        }
        let base = [
            (p[0] * INV_CELL - 0.5).floor() as i32,
            (p[1] * INV_CELL - 0.5).floor() as i32,
            (p[2] * INV_CELL - 0.5).floor() as i32,
        ];
        for dz in 0..=1 {
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let key = [base[0] + dx, base[1] + dy, base[2] + dz];
                    if key == own_key {
                        continue;
                    }
                    let mut cur = heads.get(&key).copied().unwrap_or(NONE);
                    while cur != NONE {
                        let q = pts[cur as usize];
                        let d = sub3_f64(p, q);
                        let d2 = dot3_f64(d, d);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_id = cur;
                        }
                        cur = next[cur as usize];
                    }
                }
            }
        }
        if best_id != NONE {
            return best_id;
        }
        let id = geom.push_vertex(to_f32(p));
        pts.push(p);
        let prev = heads.insert(own_key, id).unwrap_or(NONE);
        next.push(prev);
        id
    };
    const MIN_WELDED_ALTITUDE: f64 = 1e-7;
    const MIN_WELDED_ALTITUDE_SQ: f64 = MIN_WELDED_ALTITUDE * MIN_WELDED_ALTITUDE;
    let mut corners = Vec::with_capacity(tris.len());
    for (i, t) in tris.iter().enumerate() {
        let [a, b, c] = [t.a, t.b, t.c].map(|p| vertex(&mut geom, p));
        if a != b && b != c && c != a {
            let pa = to_f64(geom.vertex_pos(a));
            let pb = to_f64(geom.vertex_pos(b));
            let pc = to_f64(geom.vertex_pos(c));
            let e0 = sub3_f64(pb, pa);
            let e1 = sub3_f64(pc, pb);
            let e2 = sub3_f64(pa, pc);
            let cross = cross3_f64(e0, [-e2[0], -e2[1], -e2[2]]);
            let area2_sq = dot3_f64(cross, cross);
            let max_e2 = dot3_f64(e0, e0).max(dot3_f64(e1, e1)).max(dot3_f64(e2, e2));
            // Drop triangles collapsed into a collinear cap or flipped inside-out by seam welding;
            // their interior vertex lies within MIN_WELDED_ALTITUDE of the long edge and is healed by heal_t_junctions.
            let t_cross = cross3_f64(sub3_f64(t.b, t.a), sub3_f64(t.c, t.a));
            if area2_sq > max_e2 * MIN_WELDED_ALTITUDE_SQ && dot3_f64(cross, t_cross) > 0.0 {
                geom.push_triangle(a, b, c, i as u32);
            }
        }
        corners.push([a, b, c]);
    }
    (geom, corners)
}

/// Splits triangles along open boundary edges that contain another mesh vertex strictly inside `(a, b)`,
/// healing Boolean intersection T-junctions into clean conformal manifold edges!
/// Tracks directed half-edges live per split so two adjacent open edges can never cross-split each other
/// or create duplicate same-direction half-edges.
fn heal_t_junctions(geom: &mut GeometryStore) {
    type DirEdge = (u32, u32);
    let dir_sides = |v: [u32; 3]| [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])];

    let mut dir_uses: DetHashMap<DirEdge, i32> = det_map_with_capacity(geom.tri_indices.len());
    for v in geom.tri_indices.chunks_exact(3) {
        for e in dir_sides([v[0], v[1], v[2]]) {
            *dir_uses.entry(e).or_insert(0) += 1;
        }
    }
    let mut open: DetHashSet<DirEdge> = dir_uses
        .iter()
        .filter_map(|(&(a, b), &c)| {
            let opp = dir_uses.get(&(b, a)).copied().unwrap_or(0);
            (c > opp).then_some((a, b))
        })
        .collect();
    if open.is_empty() {
        return;
    }

    // Heal exact collinear T-junctions first before relaxing tolerance, so a near-miss vertex on an
    // adjacent edge can never hijack a split before the true collinear edge claims it.
    for near in [2e-6f64, 1e-5f64, 5e-5f64] {
        let near2 = near * near;
        let tight2 = (near * 0.25).min(2e-6).powi(2);
        for _pass in 0..32 {
            // Only vertices of open edges can lie on one.
            let mut rim: Vec<u32> = open.iter().flat_map(|&(a, b)| [a, b]).collect();
            if rim.is_empty() {
                return;
            }
            rim.sort_unstable();
            rim.dedup();
            let mut on_rim = BitSet::new(geom.vertex_count());
            rim.iter().for_each(|&v| on_rim.set(v as usize, true));
            let rim_kd = VertexKdTree::from_points(
                rim.iter().map(|&v| (geom.vertex_pos(v), v)).collect(),
            );
            let mut cand_verts: Vec<u32> = Vec::with_capacity(16);

            let mut splits: Vec<(usize, [u32; 4])> = Vec::new();
            let mut drop_cap: Vec<usize> = Vec::new();
            for (t, v) in geom.tri_indices.chunks_exact(3).enumerate() {
                if v.iter().filter(|&&v| on_rim.get(v as usize)).count() < 2 {
                    continue;
                }
                // First check if this triangle is a collinear cap/needle whose own opposite vertex `c` lies
                // strictly inside its own long edge `(a -> b)`:
                // - If `(a -> b)` is open: dropping `(a, b, c)` splits `(a -> b)` at `c` into `(a -> c) + (c -> b)`.
                // - If both `(b -> c)` and `(c -> a)` are open: dropping `(a, b, c)` collapses the 2-edge tooth
                //   back into the single seam edge `(b -> a)`, strictly reducing open edges by 1.
                // - If any edge is open and `c` lies within 1e-6 of `(a, b)` (sub-micron needle): dropping it
                //   exposes the real non-degenerate triangle behind it so T-junction splitting is not blocked.
                let mut is_collinear_cap = false;
                for k in 0..3 {
                    let [a, b, c] = [0, 1, 2].map(|i| v[(k + i) % 3]);
                    let ab_open = open.contains(&(a, b));
                    let bc_open = open.contains(&(b, c));
                    let ca_open = open.contains(&(c, a));
                    let two_short_open = bc_open && ca_open;
                    if !ab_open && !bc_open && !ca_open {
                        continue;
                    }
                    let (pa, pb, pc) = (
                        to_f64(geom.vertex_pos(a)),
                        to_f64(geom.vertex_pos(b)),
                        to_f64(geom.vertex_pos(c)),
                    );
                    let ab = sub3_f64(pb, pa);
                    let ab2 = dot3_f64(ab, ab);
                    if ab2 < 1e-16 {
                        continue;
                    }
                    let u = dot3_f64(sub3_f64(pc, pa), ab) / ab2;
                    if u <= 0.0 || u >= 1.0 {
                        continue;
                    }
                    let d = sub3_f64(pc, [pa[0] + ab[0] * u, pa[1] + ab[1] * u, pa[2] + ab[2] * u]);
                    let d2 = dot3_f64(d, d);
                    let drop_ok = if ab_open || two_short_open {
                        d2 < near2 && (two_short_open || d2 <= tight2 || on_rim.get(c as usize) || bc_open || ca_open)
                    } else {
                        d2 < near2.min(1e-12)
                    };
                    if drop_ok {
                        is_collinear_cap = true;
                        drop_cap.push(t);
                        let mut touch = |u: u32, w: u32, delta: i32| {
                            let entry = dir_uses.entry((u, w)).or_insert(0);
                            *entry += delta;
                            let fwd = *entry;
                            let rev = dir_uses.get(&(w, u)).copied().unwrap_or(0);
                            if fwd > rev {
                                open.insert((u, w));
                            } else {
                                open.remove(&(u, w));
                            }
                            if rev > fwd {
                                open.insert((w, u));
                            } else {
                                open.remove(&(w, u));
                            }
                        };
                        touch(a, b, -1);
                        touch(b, c, -1);
                        touch(c, a, -1);
                        break;
                    }
                }
                if is_collinear_cap {
                    continue;
                }
                let mut best_edge: Option<(bool, bool, f64, f64, [u32; 4])> = None;
                for k in 0..3 {
                    let [a, b, c] = [0, 1, 2].map(|i| v[(k + i) % 3]);
                    if !open.contains(&(a, b)) {
                        continue;
                    }
                    let (pa_f, pb_f, pc_f) = (geom.vertex_pos(a), geom.vertex_pos(b), geom.vertex_pos(c));
                    let (pa, pb, pc) = (to_f64(pa_f), to_f64(pb_f), to_f64(pc_f));
                    let ab = sub3_f64(pb, pa);
                    let ab2 = dot3_f64(ab, ab);
                    if ab2 < 1e-12 {
                        continue;
                    }
                    let n_orig = cross3_f64(ab, sub3_f64(pc, pa));
                    let n_orig2 = dot3_f64(n_orig, n_orig);
                    let qmin = [0, 1, 2].map(|axis| {
                        let slack = (near * 2.0) as f32 + (pa_f[axis].abs() + pb_f[axis].abs()) * 1e-5;
                        pa_f[axis].min(pb_f[axis]) - slack
                    });
                    let qmax = [0, 1, 2].map(|axis| {
                        let slack = (near * 2.0) as f32 + (pa_f[axis].abs() + pb_f[axis].abs()) * 1e-5;
                        pa_f[axis].max(pb_f[axis]) + slack
                    });
                    rim_kd.query_aabb(qmin, qmax, &mut cand_verts);
                    for &mid in &cand_verts {
                        if mid == a || mid == b || mid == c {
                            continue;
                        }
                        // Manifold orientation invariant: never create an unbalanced duplicate same-direction half-edge
                        // (allow if the opposite directed edge is currently open and needs cancellation),
                        // and never split into an interior chord whose directed half-edge already exists.
                        if (dir_uses.get(&(a, mid)).copied().unwrap_or(0) > 0 && !open.contains(&(mid, a)))
                            || (dir_uses.get(&(mid, b)).copied().unwrap_or(0) > 0 && !open.contains(&(b, mid)))
                            || dir_uses.get(&(mid, c)).copied().unwrap_or(0) > 0
                            || dir_uses.get(&(c, mid)).copied().unwrap_or(0) > 0
                        {
                            continue;
                        }
                        let pv = to_f64(geom.vertex_pos(mid));
                        let u = dot3_f64(sub3_f64(pv, pa), ab) / ab2;
                        if u <= 0.0 || u >= 1.0 {
                            continue;
                        }
                        let d = sub3_f64(pv, [pa[0] + ab[0] * u, pa[1] + ab[1] * u, pa[2] + ab[2] * u]);
                        let d2 = dot3_f64(d, d);
                        if d2 >= near2 {
                            continue;
                        }
                        let closes_both = open.contains(&(mid, a)) && open.contains(&(b, mid));
                        let closes_mate = closes_both || open.contains(&(mid, a)) || open.contains(&(b, mid));
                        let is_tight = d2 <= tight2;
                        if n_orig2 > 1e-24 && !(closes_both || (closes_mate && is_tight)) {
                            let n1 = cross3_f64(sub3_f64(pv, pa), sub3_f64(pc, pa));
                            let n2 = cross3_f64(sub3_f64(pb, pv), sub3_f64(pc, pv));
                            let inv_tol = if closes_mate { n_orig2 * 1e-3 } else { 0.0 };
                            if dot3_f64(n_orig, n1) < -inv_tol || dot3_f64(n_orig, n2) < -inv_tol {
                                continue;
                            }
                        }
                        let off_middle = (u - 0.5).abs();
                        let better = match best_edge {
                            None => true,
                            Some((b_mate, b_tight, b_d2, b_off, b_split)) => {
                                if is_tight != b_tight {
                                    is_tight
                                } else if closes_mate != b_mate {
                                    closes_mate
                                } else if is_tight {
                                    off_middle < b_off || (off_middle == b_off && mid < b_split[3])
                                } else {
                                    d2 < b_d2 || (d2 == b_d2 && (off_middle < b_off || (off_middle == b_off && mid < b_split[3])))
                                }
                            }
                        };
                        if better {
                            best_edge = Some((closes_mate, is_tight, d2, off_middle, [a, b, c, mid]));
                        }
                    }
                }
                if let Some((_, _, _, _, split)) = best_edge {
                    let [a, b, c, mid] = split;
                    splits.push((t, split));
                    // Update directed edge uses and open set live so subsequent triangles in this pass never cross-split.
                    let mut touch = |u: u32, w: u32, delta: i32| {
                        let entry = dir_uses.entry((u, w)).or_insert(0);
                        *entry += delta;
                        let fwd = *entry;
                        let rev = dir_uses.get(&(w, u)).copied().unwrap_or(0);
                        if fwd > rev {
                            open.insert((u, w));
                        } else {
                            open.remove(&(u, w));
                        }
                        if rev > fwd {
                            open.insert((w, u));
                        } else {
                            open.remove(&(w, u));
                        }
                    };
                    touch(a, b, -1);
                    touch(a, mid, 1);
                    touch(mid, b, 1);
                    touch(mid, c, 1);
                    touch(c, mid, 1);
                }
            }
            if splits.is_empty() && drop_cap.is_empty() {
                break;
            }

            let mut indices = Vec::with_capacity(geom.tri_indices.len() + splits.len() * 3);
            let mut faces = Vec::with_capacity(geom.tri_count() + splits.len());
            let (mut si, mut di, mut done) = (0usize, 0usize, 0usize);
            while si < splits.len() || di < drop_cap.len() {
                let next_s = splits.get(si).map_or(usize::MAX, |&(t, _)| t);
                let next_d = drop_cap.get(di).copied().unwrap_or(usize::MAX);
                if next_d < next_s {
                    indices.extend_from_slice(&geom.tri_indices[done * 3..next_d * 3]);
                    faces.extend((done..next_d).map(|t| geom.face_of_tri(t)));
                    done = next_d + 1;
                    di += 1;
                } else {
                    let (t, [a, b, c, middle]) = splits[si];
                    indices.extend_from_slice(&geom.tri_indices[done * 3..t * 3]);
                    faces.extend((done..t).map(|t| geom.face_of_tri(t)));
                    indices.extend_from_slice(&[a, middle, c, middle, b, c]);
                    faces.extend([geom.face_of_tri(t); 2]);
                    done = t + 1;
                    si += 1;
                }
            }
            indices.extend_from_slice(&geom.tri_indices[done * 3..]);
            faces.extend((done..geom.tri_count()).map(|t| geom.face_of_tri(t)));
            geom.tri_indices = indices;
            geom.tri_to_face = faces;
        }
    }

    // Final seam reconciliation for any remaining microscopic open loops:
    // 1. Snap 2-open-edge flap tips `(u, a, v)` onto a nearby matching open corner `b` when `(v->b)` and `(b->u)`
    //    close the exact 4-edge slit without inverting the triangle or creating duplicate half-edges.
    // 2. Drop detached single-triangle slivers whose all 3 edges are open (0 shared edges with the closed solid).
    if !open.is_empty() {
        let touch_edge = |dir_uses: &mut DetHashMap<DirEdge, i32>, open: &mut DetHashSet<DirEdge>, u: u32, w: u32, delta: i32| {
            let entry = dir_uses.entry((u, w)).or_insert(0);
            *entry += delta;
            let fwd = *entry;
            let rev = dir_uses.get(&(w, u)).copied().unwrap_or(0);
            if fwd > rev {
                open.insert((u, w));
            } else {
                open.remove(&(u, w));
            }
            if rev > fwd {
                open.insert((w, u));
            } else {
                open.remove(&(w, u));
            }
        };

        for _ in 0..8 {
            if open.is_empty() {
                break;
            }
            let mut open_out: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(open.len());
            let mut on_open = BitSet::new(geom.vertex_count());
            for &(u, v) in &open {
                open_out.entry(u).or_default().push(v);
                on_open.set(u as usize, true);
                on_open.set(v as usize, true);
            }
            let mut changed = false;
            let mut drop_tri = vec![false; geom.tri_count()];
            for t in 0..geom.tri_count() {
                let tb = t * 3;
                let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
                if !on_open.get(tri[0] as usize) || !on_open.get(tri[1] as usize) || !on_open.get(tri[2] as usize) {
                    continue;
                }
                let e_open = [
                    open.contains(&(tri[0], tri[1])),
                    open.contains(&(tri[1], tri[2])),
                    open.contains(&(tri[2], tri[0])),
                ];
                let n_open = e_open[0] as u8 + e_open[1] as u8 + e_open[2] as u8;
                if n_open == 3 {
                    // Isolated 1-triangle sliver with 0 shared edges.
                    if dir_uses.get(&(tri[1], tri[0])).copied().unwrap_or(0) == 0
                        && dir_uses.get(&(tri[2], tri[1])).copied().unwrap_or(0) == 0
                        && dir_uses.get(&(tri[0], tri[2])).copied().unwrap_or(0) == 0
                    {
                        touch_edge(&mut dir_uses, &mut open, tri[0], tri[1], -1);
                        touch_edge(&mut dir_uses, &mut open, tri[1], tri[2], -1);
                        touch_edge(&mut dir_uses, &mut open, tri[2], tri[0], -1);
                        drop_tri[t] = true;
                        changed = true;
                    }
                    continue;
                }
                if n_open == 2 {
                    // Rotate so `(u -> a)` and `(a -> v)` are the two open edges.
                    let (u, a, v) = if e_open[0] && e_open[1] {
                        (tri[0], tri[1], tri[2])
                    } else if e_open[1] && e_open[2] {
                        (tri[1], tri[2], tri[0])
                    } else {
                        (tri[2], tri[0], tri[1])
                    };
                    let Some(cands_b) = open_out.get(&v) else { continue; };
                    let (pu, pa, pv) = (
                        to_f64(geom.vertex_pos(u)),
                        to_f64(geom.vertex_pos(a)),
                        to_f64(geom.vertex_pos(v)),
                    );
                    let n_old = cross3_f64(sub3_f64(pa, pu), sub3_f64(pv, pu));
                    let max_d = 0.25 * (dot3_f64(sub3_f64(pa, pu), sub3_f64(pa, pu)).sqrt()
                        + dot3_f64(sub3_f64(pv, pa), sub3_f64(pv, pa)).sqrt());
                    let max_d2 = max_d * max_d;
                    let mut best_b: Option<(f64, u32)> = None;
                    for &b in cands_b {
                        if b == u || b == a || b == v {
                            continue;
                        }
                        if !open.contains(&(v, b)) || !open.contains(&(b, u)) {
                            continue;
                        }
                        if dir_uses.get(&(u, b)).copied().unwrap_or(0) > 0
                            || dir_uses.get(&(b, v)).copied().unwrap_or(0) > 0
                        {
                            continue;
                        }
                        let pb = to_f64(geom.vertex_pos(b));
                        let d = sub3_f64(pb, pa);
                        let d2 = dot3_f64(d, d);
                        if d2 > max_d2 {
                            continue;
                        }
                        let n_new = cross3_f64(sub3_f64(pb, pu), sub3_f64(pv, pu));
                        if dot3_f64(n_old, n_new) <= 0.0 {
                            continue;
                        }
                        if best_b.is_none_or(|(bd2, _)| d2 < bd2) {
                            best_b = Some((d2, b));
                        }
                    }
                    if let Some((_, b)) = best_b {
                        touch_edge(&mut dir_uses, &mut open, u, a, -1);
                        touch_edge(&mut dir_uses, &mut open, a, v, -1);
                        touch_edge(&mut dir_uses, &mut open, u, b, 1);
                        touch_edge(&mut dir_uses, &mut open, b, v, 1);
                        geom.tri_indices[tb] = u;
                        geom.tri_indices[tb + 1] = b;
                        geom.tri_indices[tb + 2] = v;
                        changed = true;
                    }
                }
            }
            if drop_tri.iter().any(|&d| d) {
                let mut indices = Vec::with_capacity(geom.tri_indices.len());
                let mut faces = Vec::with_capacity(geom.tri_count());
                for t in 0..geom.tri_count() {
                    if !drop_tri[t] {
                        let tb = t * 3;
                        indices.extend_from_slice(&geom.tri_indices[tb..tb + 3]);
                        faces.push(geom.face_of_tri(t));
                    }
                }
                geom.tri_indices = indices;
                geom.tri_to_face = faces;
            }
            if !changed {
                break;
            }
        }

        // 3. Close any remaining microscopic seam-slit loops (3..=16 edges) via minimum-area ear capping.
        //    Handles pinched figure-8 boundaries by extracting simple sub-cycles at the first repeated vertex.
        //    Only caps thin slits whose ear triangles have microscopic altitude (<= 5e-4), preserving any
        //    genuinely open non-manifold/open-shell input boundaries.
        if !open.is_empty() {
            const MAX_SLIT_ALT: f64 = 5e-4;
            const MAX_SLIT_ALT2: f64 = MAX_SLIT_ALT * MAX_SLIT_ALT;
            let mut extra_tris: Vec<[u32; 3]> = Vec::new();
            for _round in 0..8 {
                if open.is_empty() {
                    break;
                }
                let mut open_out: DetHashMap<u32, Vec<u32>> = det_map_with_capacity(open.len());
                for &(u, v) in &open {
                    open_out.entry(u).or_default().push(v);
                }
                let mut visited: DetHashSet<DirEdge> = crate::det_hash::det_set_with_capacity(open.len());
                let mut open_list: Vec<DirEdge> = open.iter().copied().collect();
                open_list.sort_unstable();
                let mut round_added = 0usize;
                for (u0, v0) in open_list {
                    if !open.contains(&(u0, v0)) || !visited.insert((u0, v0)) {
                        continue;
                    }
                    let mut path = vec![u0, v0];
                    let mut cur = v0;
                    let mut simple_ring: Option<Vec<u32>> = None;
                    for _ in 0..32 {
                        let Some(next) = open_out
                            .get(&cur)
                            .and_then(|ns| ns.iter().copied().find(|&w| open.contains(&(cur, w)) && !visited.contains(&(cur, w))))
                        else {
                            break;
                        };
                        visited.insert((cur, next));
                        if let Some(pos) = path.iter().position(|&x| x == next) {
                            let sub = path[pos..].to_vec();
                            if (3..=16).contains(&sub.len()) {
                                simple_ring = Some(sub);
                            }
                            break;
                        }
                        path.push(next);
                        cur = next;
                    }
                    let Some(ring) = simple_ring else {
                        continue;
                    };
                    // Tentatively ear-clip the simple loop from smallest-altitude ears first; commit only if the entire loop closes cleanly!
                    let mut local_ring = ring;
                    let mut planned: Vec<[u32; 3]> = Vec::with_capacity(local_ring.len() - 2);
                    let mut local_added: DetHashSet<DirEdge> = DetHashSet::default();
                    let can_use_dir = |a: u32, b: u32, dir_uses: &DetHashMap<DirEdge, i32>, open: &DetHashSet<DirEdge>, local_added: &DetHashSet<DirEdge>| -> bool {
                        if local_added.contains(&(a, b)) {
                            return false;
                        }
                        dir_uses.get(&(a, b)).copied().unwrap_or(0) == 0 || open.contains(&(b, a))
                    };
                    let mut ok = true;
                    while local_ring.len() > 3 {
                        let m = local_ring.len();
                        let mut best: Option<(f64, usize)> = None;
                        for i in 0..m {
                            let prev = local_ring[(i + m - 1) % m];
                            let mid = local_ring[i];
                            let next = local_ring[(i + 1) % m];
                            if prev == next || prev == mid || mid == next {
                                continue;
                            }
                            // Adding triangle `(next, mid, prev)` adds edges `(next->mid)`, `(mid->prev)`, `(prev->next)`.
                            if !can_use_dir(next, mid, &dir_uses, &open, &local_added)
                                || !can_use_dir(mid, prev, &dir_uses, &open, &local_added)
                                || !can_use_dir(prev, next, &dir_uses, &open, &local_added)
                            {
                                continue;
                            }
                            let (pp, pm, pn) = (
                                to_f64(geom.vertex_pos(prev)),
                                to_f64(geom.vertex_pos(mid)),
                                to_f64(geom.vertex_pos(next)),
                            );
                            let e0 = sub3_f64(pm, pp);
                            let e1 = sub3_f64(pn, pm);
                            let e2 = sub3_f64(pp, pn);
                            let max_e2 = dot3_f64(e0, e0).max(dot3_f64(e1, e1)).max(dot3_f64(e2, e2));
                            if max_e2 <= 1e-24 {
                                continue;
                            }
                            let cr = cross3_f64(e0, sub3_f64(pn, pp));
                            let alt2 = dot3_f64(cr, cr) / max_e2;
                            if alt2 <= MAX_SLIT_ALT2 && best.is_none_or(|(b_alt2, _)| alt2 < b_alt2) {
                                best = Some((alt2, i));
                            }
                        }
                        let Some((_, bi)) = best else {
                            ok = false;
                            break;
                        };
                        let prev = local_ring[(bi + m - 1) % m];
                        let mid = local_ring[bi];
                        let next = local_ring[(bi + 1) % m];
                        planned.push([next, mid, prev]);
                        local_added.insert((next, mid));
                        local_added.insert((mid, prev));
                        local_added.insert((prev, next));
                        local_ring.remove(bi);
                    }
                    if ok && local_ring.len() == 3 {
                        let [a, b, c] = [local_ring[0], local_ring[1], local_ring[2]];
                        if a != b && b != c && c != a
                            && can_use_dir(c, b, &dir_uses, &open, &local_added)
                            && can_use_dir(b, a, &dir_uses, &open, &local_added)
                            && can_use_dir(a, c, &dir_uses, &open, &local_added)
                        {
                            let (pa, pb, pc) = (
                                to_f64(geom.vertex_pos(a)),
                                to_f64(geom.vertex_pos(b)),
                                to_f64(geom.vertex_pos(c)),
                            );
                            let e0 = sub3_f64(pb, pa);
                            let e1 = sub3_f64(pc, pb);
                            let e2 = sub3_f64(pa, pc);
                            let max_e2 = dot3_f64(e0, e0).max(dot3_f64(e1, e1)).max(dot3_f64(e2, e2));
                            let cr = cross3_f64(e0, sub3_f64(pc, pa));
                            let alt2 = if max_e2 > 1e-24 { dot3_f64(cr, cr) / max_e2 } else { 0.0 };
                            if alt2 <= MAX_SLIT_ALT2 {
                                planned.push([c, b, a]);
                                for tri in planned {
                                    touch_edge(&mut dir_uses, &mut open, tri[0], tri[1], 1);
                                    touch_edge(&mut dir_uses, &mut open, tri[1], tri[2], 1);
                                    touch_edge(&mut dir_uses, &mut open, tri[2], tri[0], 1);
                                    extra_tris.push(tri);
                                    round_added += 1;
                                }
                            }
                        }
                    }
                }
                if round_added == 0 {
                    break;
                }
            }
            let fallback_face = geom.tri_to_face.first().copied().unwrap_or(0);
            for [a, b, c] in extra_tris {
                geom.tri_indices.extend_from_slice(&[a, b, c]);
                geom.tri_to_face.push(fallback_face);
            }
        }
    }
}

fn extract_tris_with_meta(geom: &GeometryStore) -> (Vec<Tri3>, Vec<Aabb>, Vec<[f64; 3]>, Aabb) {
    let tc = geom.tri_count();
    let mut tris: Vec<Tri3> = Vec::with_capacity(tc);
    let mut bbs: Vec<Aabb> = Vec::with_capacity(tc);
    let mut normals: Vec<[f64; 3]> = Vec::with_capacity(tc);
    let mut total_bb = Aabb::EMPTY;
    if tc < 4096 {
        for t in 0..tc {
            let tb = t * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let tri = Tri3 {
                a: [geom.px[a] as f64, geom.py[a] as f64, geom.pz[a] as f64],
                b: [geom.px[b] as f64, geom.py[b] as f64, geom.pz[b] as f64],
                c: [geom.px[c] as f64, geom.py[c] as f64, geom.pz[c] as f64],
                from: t as u32,
            };
            let bb = tri.aabb();
            total_bb = total_bb.union(bb);
            normals.push(tri.normal());
            bbs.push(bb);
            tris.push(tri);
        }
        return (tris, bbs, normals, total_bb);
    }
    let tris_p = tris.as_mut_ptr() as usize;
    let bbs_p = bbs.as_mut_ptr() as usize;
    let nrms_p = normals.as_mut_ptr() as usize;
    let ti = &geom.tri_indices;
    let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
    let total_bb_mu = std::sync::Mutex::new(Aabb::EMPTY);
    parallel_for(tc, 2048, |beg, end| unsafe {
        let dt = tris_p as *mut Tri3;
        let db = bbs_p as *mut Aabb;
        let dn = nrms_p as *mut [f64; 3];
        let mut local_bb = Aabb::EMPTY;
        for t in beg..end {
            let tb = t * 3;
            let a = ti[tb] as usize;
            let b = ti[tb + 1] as usize;
            let c = ti[tb + 2] as usize;
            let tri = Tri3 {
                a: [px[a] as f64, py[a] as f64, pz[a] as f64],
                b: [px[b] as f64, py[b] as f64, pz[b] as f64],
                c: [px[c] as f64, py[c] as f64, pz[c] as f64],
                from: t as u32,
            };
            let bb = tri.aabb();
            local_bb = local_bb.union(bb);
            *dt.add(t) = tri;
            *db.add(t) = bb;
            *dn.add(t) = tri.normal();
        }
        let mut g = total_bb_mu.lock().unwrap_or_else(|e| e.into_inner());
        *g = g.union(local_bb);
    });
    // SAFETY: `parallel_for` wrote every slot in `0..tc`.
    unsafe {
        tris.set_len(tc);
        bbs.set_len(tc);
        normals.set_len(tc);
    }
    total_bb = total_bb_mu.into_inner().unwrap_or_else(|e| e.into_inner());
    (tris, bbs, normals, total_bb)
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
/// reusing `other_bvh` (`RayBvh::query_aabb`) for exact O(N log M) overlap lookup with zero grid or per-thread stamp allocations.
#[allow(clippy::too_many_arguments)]
fn split_mesh_against(
    src: &[Tri3],
    src_bbs: &[Aabb],
    src_normals: &[[f64; 3]],
    other: &[Tri3],
    other_bbs: &[Aabb],
    other_normals: &[[f64; 3]],
    other_bvh: &RayBvh,
    other_total_bb: Aabb,
) -> Vec<(Tri3, bool)> {
    const PLANE_EPS: f64 = 1e-9;
    if other.is_empty() {
        return src.iter().map(|&t| (t, false)).collect();
    }
    let use_bvh = other.len() >= 32 && other_bvh.is_valid();

    let per_part = src.len().div_ceil(32).max(1024);
    map_parts(src.len(), per_part, |range| {
        let mut out: Vec<(Tri3, bool)> = Vec::with_capacity(range.len() * 2);
        let mut work: Vec<Tri3> = Vec::with_capacity(16);
        let mut next_work: Vec<Tri3> = Vec::with_capacity(16);
        let mut cands: Vec<u32> = Vec::with_capacity(64);

        for (si, &tri) in src.iter().enumerate().take(range.end).skip(range.start) {
            let sbb = src_bbs[si];
            if !aabbs_overlap(sbb, other_total_bb) {
                out.push((tri, false));
                continue;
            }
            let tn = src_normals[si];
            let tri_d = dot3_f64(tri.a, tn);
            work.clear();
            work.push(tri);

            cands.clear();
            if use_bvh {
                let qmin = [sbb.min[0] - 1e-5, sbb.min[1] - 1e-5, sbb.min[2] - 1e-5];
                let qmax = [sbb.max[0] + 1e-5, sbb.max[1] + 1e-5, sbb.max[2] + 1e-5];
                other_bvh.query_aabb(qmin, qmax, &mut cands);
                if cands.len() > 1 {
                    cands.sort_unstable();
                }
            } else {
                cands.extend(0..other.len() as u32);
            }

            let mut near_other = false;
            for &oi_u32 in &cands {
                let oi = oi_u32 as usize;
                if !aabbs_overlap(sbb, other_bbs[oi]) {
                    continue;
                }
                near_other = true;
                let otri = other[oi];
                let od = [
                    dot3_f64(otri.a, tn) - tri_d,
                    dot3_f64(otri.b, tn) - tri_d,
                    dot3_f64(otri.c, tn) - tri_d,
                ];
                if od.iter().all(|&d| d > PLANE_EPS) || od.iter().all(|&d| d < -PLANE_EPS) {
                    continue;
                }
                let pn = other_normals[oi];
                let otri_d = dot3_f64(otri.a, pn);
                let td = [
                    dot3_f64(tri.a, pn) - otri_d,
                    dot3_f64(tri.b, pn) - otri_d,
                    dot3_f64(tri.c, pn) - otri_d,
                ];
                if td.iter().all(|&d| d > PLANE_EPS) || td.iter().all(|&d| d < -PLANE_EPS) {
                    continue;
                }
                // Where the other triangle meets the plane of this one: a piece beyond is not cut by it.
                let line = cross3_f64(tn, pn);
                let line_len = dot3_f64(line, line).sqrt();
                if line_len < 1e-12 {
                    continue;
                }
                let reach = span_on_plane([otri.a, otri.b, otri.c], od, line);
                // A single-point tangent touch has zero segment length on this plane and must not slice the face.
                if !reach[0].is_finite() || reach[1] - reach[0] <= 1e-7 * line_len {
                    continue;
                }
                let slack = 1e-4 * line_len;

                next_work.clear();
                if work.len() == 1 {
                    let sub = work[0];
                    let own = span_on_plane([sub.a, sub.b, sub.c], td, line);
                    if own[0] <= reach[1] + slack && reach[0] <= own[1] + slack {
                        split_tri_by_plane_with_d(sub, td, &mut next_work);
                    } else {
                        next_work.push(sub);
                    }
                } else {
                    for &sub in &work {
                        if aabbs_overlap(sub.aabb(), other_bbs[oi]) {
                            let d = [
                                dot3_f64(sub.a, pn) - otri_d,
                                dot3_f64(sub.b, pn) - otri_d,
                                dot3_f64(sub.c, pn) - otri_d,
                            ];
                            let own = span_on_plane([sub.a, sub.b, sub.c], d, line);
                            if own[0] <= reach[1] + slack && reach[0] <= own[1] + slack {
                                split_tri_by_plane_with_d(sub, d, &mut next_work);
                                continue;
                            }
                        }
                        next_work.push(sub);
                    }
                }
                std::mem::swap(&mut work, &mut next_work);
            }
            out.extend(work.iter().map(|&t| (t, near_other)));
        }
        out
    })
}

/// How far along `line` the triangle `pts` meets a plane that its corners are `d` away from.
fn span_on_plane(pts: [[f64; 3]; 3], d: [f64; 3], line: [f64; 3]) -> [f64; 2] {
    const PLANE_EPS: f64 = 1e-9;
    let mut span = [f64::INFINITY, f64::NEG_INFINITY];
    let mut add = |x: f64| span = [span[0].min(x), span[1].max(x)];
    let along = pts.map(|p| dot3_f64(p, line));
    for i in 0..3 {
        let j = (i + 1) % 3;
        if d[i].abs() <= PLANE_EPS {
            add(along[i]);
        }
        if (d[i] > 0.0) != (d[j] > 0.0) {
            add(along[i] + (along[j] - along[i]) * (d[i] / (d[i] - d[j])));
        }
    }
    span
}

/// Splits a triangle cleanly into 1, 2, or 3 sub-triangles along a plane given precomputed signed corner distances `d`.
fn split_tri_by_plane_with_d(tri: Tri3, d: [f64; 3], out: &mut Vec<Tri3>) {
    const EPS: f64 = 1e-9;
    let pts = [tri.a, tri.b, tri.c];
    let pos_cnt = (d[0] > EPS) as u8 + (d[1] > EPS) as u8 + (d[2] > EPS) as u8;
    let neg_cnt = (d[0] < -EPS) as u8 + (d[1] < -EPS) as u8 + (d[2] < -EPS) as u8;
    if pos_cnt == 0 || neg_cnt == 0 {
        out.push(tri);
        return;
    }

    // Collect polygons on the positive (`>= 0`) and negative (`<= 0`) sides via Sutherland-Hodgman on stack arrays.
    let mut front = [[0.0f64; 3]; 5];
    let mut front_n = 0usize;
    let mut back = [[0.0f64; 3]; 5];
    let mut back_n = 0usize;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let pi = pts[i];
        let pj = pts[j];
        let di = d[i];
        let dj = d[j];
        if di >= -EPS {
            front[front_n] = pi;
            front_n += 1;
        }
        if di <= EPS {
            back[back_n] = pi;
            back_n += 1;
        }
        if (di > EPS && dj < -EPS) || (di < -EPS && dj > EPS) {
            let t = di / (di - dj);
            let m = [
                pi[0] + (pj[0] - pi[0]) * t,
                pi[1] + (pj[1] - pi[1]) * t,
                pi[2] + (pj[2] - pi[2]) * t,
            ];
            front[front_n] = m;
            front_n += 1;
            back[back_n] = m;
            back_n += 1;
        }
    }
    for (poly, len) in [(&front, front_n), (&back, back_n)] {
        if len >= 3 {
            for k in 1..(len - 1) {
                let t = Tri3 { a: poly[0], b: poly[k], c: poly[k + 1], from: tri.from };
                let e0 = sub3_f64(t.b, t.a);
                let e1 = sub3_f64(t.c, t.b);
                let e2 = sub3_f64(t.a, t.c);
                let max_e2 = dot3_f64(e0, e0).max(dot3_f64(e1, e1)).max(dot3_f64(e2, e2));
                let cr = cross3_f64(e0, [-e2[0], -e2[1], -e2[2]]);
                let area_sq = 0.25 * dot3_f64(cr, cr);
                if area_sq > 1e-24 && 4.0 * area_sq > max_e2 * 1e-16 {
                    out.push(t);
                }
            }
        }
    }
}

/// Robust inside/outside classification using 3 irrational-direction single-pass `f64` parity rays via `RayBvh`.
fn point_inside_mesh(bvh: &RayBvh, p: [f64; 3], bb: Aabb) -> bool {
    if p[0] < bb.min[0] as f64 - 1e-5
        || p[0] > bb.max[0] as f64 + 1e-5
        || p[1] < bb.min[1] as f64 - 1e-5
        || p[1] > bb.max[1] as f64 + 1e-5
        || p[2] < bb.min[2] as f64 - 1e-5
        || p[2] > bb.max[2] as f64 + 1e-5
    {
        return false;
    }
    const DIRS: [[f64; 3]; 3] = [
        [0.857_492_925_712_544_1, 0.342_997_170_285_017_64, 0.383_482_494_423_685_2],
        [-0.316_227_766_016_837_94, 0.894_427_190_999_915_9, 0.316_227_766_016_837_94],
        [0.267_261_241_912_424_4, -0.534_522_483_824_848_8, 0.801_783_725_737_273_2],
    ];
    let mut inside_votes = 0u32;
    for (ri, &dir) in DIRS.iter().enumerate() {
        let hits = bvh.count_ray_hits_f64(p, dir);
        if (hits & 1) == 1 {
            inside_votes += 1;
            if inside_votes == 2 {
                return true;
            }
        } else if ri == 1 && inside_votes == 0 {
            return false;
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
    if l > 1e-12 {
        let inv = 1.0 / l;
        [a[0] * inv, a[1] * inv, a[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

// ============================================================================
// First-Class Boolean Split, Planar Cuts / Splits / Contours & Infinite-Line Ops
// ============================================================================

fn build_mesh_from_tris(name: &str, tris: &[Tri3]) -> Mesh {
    let (ng, _) = weld_tris(tris);
    let mut pos = Vec::with_capacity(ng.vertex_count() * 3);
    for i in 0..ng.vertex_count() {
        pos.push(ng.px[i]);
        pos.push(ng.py[i]);
        pos.push(ng.pz[i]);
    }
    Mesh::from_triangles(name, &pos, &ng.tri_indices)
}

/// First-class **Boolean Split**: splits mesh `A` by closed cutter `B` into TWO separate watertight
/// meshes `(outside = A - B, inside = A ∩ B)` in one pass (sharing BVH build, triangle splitting, and classification)!
pub fn mesh_boolean_split(mesh_a: &Mesh, mesh_b: &Mesh) -> (Mesh, Mesh) {
    let outer_name = format!("{}_outer", mesh_a.name);
    let inner_name = format!("{}_inner", mesh_a.name);
    if mesh_a.geom.tri_count() == 0 || mesh_b.geom.tri_count() == 0 {
        let mut outside = Mesh::from_parts(outer_name, mesh_a.geom.clone_for_undo(), mesh_a.topo.clone());
        outside.attrs = mesh_a.attrs.clone();
        let mut inside = Mesh::from_parts(inner_name, mesh_a.geom.clone_for_undo(), mesh_a.topo.clone());
        inside.attrs = mesh_a.attrs.clone();
        return (outside, inside);
    }

    let geom_a = &mesh_a.geom;
    let geom_b = &mesh_b.geom;
    let mut bvh_a = RayBvh::new();
    bvh_a.build(geom_a);
    let mut bvh_b = RayBvh::new();
    bvh_b.build(geom_b);

    let (tris_a, bbs_a, normals_a, total_bb_a) = extract_tris_with_meta(geom_a);
    let (tris_b, bbs_b, normals_b, gb_copy_bb) = extract_tris_with_meta(geom_b);

    let split_a = split_mesh_against(&tris_a, &bbs_a, &normals_a, &tris_b, &bbs_b, &normals_b, &bvh_b, gb_copy_bb);
    let split_b = split_mesh_against(&tris_b, &bbs_b, &normals_b, &tris_a, &bbs_a, &normals_a, &bvh_a, total_bb_a);

    let mut kept_outer: Vec<Tri3> = Vec::with_capacity(split_a.len());
    let mut kept_inner: Vec<Tri3> = Vec::with_capacity(split_a.len() / 2 + split_b.len() / 2);

    for (t, [in_pos, in_neg]) in sides_inside(split_a, &tris_b, &normals_b, &bvh_b, gb_copy_bb) {
        if in_pos == in_neg {
            if !in_pos {
                kept_outer.push(t);
            } else {
                kept_inner.push(t);
            }
        } else if !in_pos && in_neg {
            kept_inner.push(t);
        } else {
            kept_outer.push(t);
        }
    }

    for (t, [in_pos, in_neg]) in sides_inside(split_b, &tris_a, &normals_a, &bvh_a, total_bb_a) {
        if in_pos == in_neg && in_pos {
            let t = Tri3 { from: NONE, ..t };
            kept_outer.push(t.flipped());
            kept_inner.push(t);
        }
    }

    let mut attrs_outer = mesh_a.attrs.clone();
    let (ng_outer, nt_outer, _) = finish_combine(geom_a, geom_a, mesh_a.topo.as_ref(), &mut attrs_outer, None, &tris_a, &kept_outer);
    let mut outside = Mesh::from_parts(outer_name, ng_outer, Some(nt_outer));
    outside.attrs = attrs_outer;

    let mut attrs_inner = mesh_a.attrs.clone();
    let (ng_inner, nt_inner, _) = finish_combine(geom_a, geom_a, mesh_a.topo.as_ref(), &mut attrs_inner, None, &tris_a, &kept_inner);
    let mut inside = Mesh::from_parts(inner_name, ng_inner, Some(nt_inner));
    inside.attrs = attrs_inner;

    (outside, inside)
}

/// Extracts all exact ordered 3D intersection contour polylines where plane `(plane_origin, plane_normal)` slices `geom`.
/// Uses strict half-space Simulation-of-Simplicity (`d >= 0` vs `d < 0`) so vertices/edges lying
/// directly on the plane never emit duplicate segments or break loop connectivity!
pub fn planar_slice_contour(geom: &GeometryStore, plane_origin: [f32; 3], plane_normal: [f32; 3]) -> Vec<Vec<[f32; 3]>> {
    let pn = norm3(plane_normal);
    let plane_d = dot3(plane_origin, pn);
    let tc = geom.tri_count();
    let slice_tri = |t: usize| -> Option<([f32; 3], [f32; 3])> {
        let tb = t * 3;
        let i0 = geom.tri_indices[tb] as usize;
        let i1 = geom.tri_indices[tb + 1] as usize;
        let i2 = geom.tri_indices[tb + 2] as usize;
        let pts = [
            [geom.px[i0], geom.py[i0], geom.pz[i0]],
            [geom.px[i1], geom.py[i1], geom.pz[i1]],
            [geom.px[i2], geom.py[i2], geom.pz[i2]],
        ];
        let d = [
            dot3(pts[0], pn) - plane_d,
            dot3(pts[1], pn) - plane_d,
            dot3(pts[2], pn) - plane_d,
        ];
        let pos = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
        let pos_cnt = (pos[0] as u8) + (pos[1] as u8) + (pos[2] as u8);
        if pos_cnt == 0 || pos_cnt == 3 {
            return None;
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
        (dot3(sub3(p_exit, p_enter), sub3(p_exit, p_enter)) > 1e-10).then_some((p_enter, p_exit))
    };
    let segs: Vec<([f32; 3], [f32; 3])> = if tc >= 8_192 {
        map_parts(tc, 4096, |range| range.filter_map(&slice_tri).collect())
    } else {
        (0..tc).filter_map(slice_tri).collect()
    };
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
    let mut heads: DetHashMap<(i32, i32, i32), (usize, usize)> = det_map_with_capacity(segs.len());
    let mut next_seg = vec![usize::MAX; segs.len()];
    for (idx, &(a, _)) in segs.iter().enumerate() {
        match heads.entry(qkey(a)) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert((idx, idx));
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let (_, tail) = slot.get_mut();
                next_seg[*tail] = idx;
                *tail = idx;
            }
        }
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
            let mut next_opt = None;
            if let Some(&(mut i, _)) = heads.get(&cur_k) {
                while i != usize::MAX {
                    if !used[i] {
                        next_opt = Some(i);
                        break;
                    }
                    i = next_seg[i];
                }
            }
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

/// 2D point-in-polygon ray-casting test in `f64` for classifying nested hole loops inside outer loops.
fn point_in_polygon_2d(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let yi = poly[i][1];
        let yj = poly[j][1];
        if (yi > p[1]) != (yj > p[1]) {
            let x_int = poly[i][0] + (p[1] - yi) * (poly[j][0] - poly[i][0]) / (yj - yi);
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[inline]
fn signed_area_2d(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut a = 0.0f64;
    for i in 0..n {
        let j = (i + 1) % n;
        a += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    0.5 * a
}

#[inline]
fn point_in_tri_2d_f64(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let s1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let s2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let s3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    s1 >= -1e-10 && s2 >= -1e-10 && s3 >= -1e-10
}

/// **Eberly Outer-to-Hole Bridge + `f64` Ear-Clipping Triangulation** of arbitrary 3D planar cross-section loops
/// (handles convex, concave, AND hollow ring/pipe/torus cross-sections with arbitrary nested holes cleanly!).
fn triangulate_planar_loops_with_holes(loops: &[Vec<[f32; 3]>], plane_normal: [f32; 3], flip_winding: bool) -> Vec<Tri3> {
    let valid_loops: Vec<&Vec<[f32; 3]>> = loops.iter().filter(|l| l.len() >= 3).collect();
    if valid_loops.is_empty() {
        return Vec::new();
    }
    let pn = norm3(plane_normal);
    let ref_v = if pn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u_ax = norm3(cross3(pn, ref_v));
    let v_ax = cross3(pn, u_ax);
    let origin = valid_loops[0][0];

    let proj = |p: [f32; 3]| -> [f64; 2] {
        let d = sub3(p, origin);
        [
            (d[0] * u_ax[0] + d[1] * u_ax[1] + d[2] * u_ax[2]) as f64,
            (d[0] * v_ax[0] + d[1] * v_ax[1] + d[2] * v_ax[2]) as f64,
        ]
    };

    let nl = valid_loops.len();
    let mut polys2: Vec<Vec<[f64; 2]>> = valid_loops.iter().map(|l| l.iter().map(|&p| proj(p)).collect()).collect();
    let mut polys3: Vec<Vec<[f32; 3]>> = valid_loops.iter().map(|l| (*l).clone()).collect();
    let abs_areas: Vec<f64> = polys2.iter().map(|p| signed_area_2d(p).abs()).collect();

    // Determine containment hierarchy: even depth = outer CCW boundary, odd depth = CW hole inside smallest enclosing parent!
    let mut depth = vec![0usize; nl];
    let mut parent = vec![usize::MAX; nl];
    for i in 0..nl {
        let probe = polys2[i][0];
        let mut best_parent = usize::MAX;
        let mut best_area = f64::INFINITY;
        for j in 0..nl {
            if i == j || abs_areas[j] <= abs_areas[i] { continue; }
            if point_in_polygon_2d(probe, &polys2[j]) {
                depth[i] += 1;
                if abs_areas[j] < best_area {
                    best_area = abs_areas[j];
                    best_parent = j;
                }
            }
        }
        parent[i] = best_parent;
    }

    // Normalize windings: outer loops CCW (area > 0), hole loops CW (area < 0).
    for i in 0..nl {
        let area = signed_area_2d(&polys2[i]);
        let want_ccw = (depth[i] & 1) == 0;
        if (want_ccw && area < 0.0) || (!want_ccw && area > 0.0) {
            polys2[i].reverse();
            polys3[i].reverse();
        }
    }

    let mut out = Vec::new();
    for oi in 0..nl {
        if (depth[oi] & 1) != 0 { continue; } // hole; will be bridged into its parent outer loop!
        let mut ring2 = polys2[oi].clone();
        let mut ring3 = polys3[oi].clone();

        // Collect all direct child holes of `oi`, sorted by descending rightmost X (Eberly's algorithm!).
        let mut holes: Vec<(usize, usize, f64)> = Vec::new();
        for hi in 0..nl {
            if (depth[hi] & 1) == 1 && parent[hi] == oi {
                let (rm_idx, rm_x) = polys2[hi]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1[0].partial_cmp(&b.1[0]).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, p)| (idx, p[0]))
                    .unwrap_or((0, f64::NEG_INFINITY));
                holes.push((hi, rm_idx, rm_x));
            }
        }
        holes.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        // Splice each hole into `ring2`/`ring3` via a valid mutually-visible Eberly bridge edge!
        for (hi, rm_idx, _) in holes {
            let m = polys2[hi][rm_idx];
            let n = ring2.len();
            // Cast +X horizontal ray from `m` to find closest intersection with outer ring edges.
            let mut best_x = f64::INFINITY;
            let mut best_edge = 0usize;
            for k in 0..n {
                let a = ring2[k];
                let b = ring2[(k + 1) % n];
                if (a[1] <= m[1] && b[1] > m[1]) || (b[1] <= m[1] && a[1] > m[1]) {
                    let t = (m[1] - a[1]) / (b[1] - a[1]);
                    let ix = a[0] + t * (b[0] - a[0]);
                    if ix >= m[0] - 1e-10 && ix < best_x {
                        best_x = ix;
                        best_edge = k;
                    }
                }
            }
            let bridge_idx = if best_x.is_finite() {
                let ea = best_edge;
                let eb = (best_edge + 1) % n;
                let mut cand = if ring2[ea][0] >= ring2[eb][0] { ea } else { eb };
                let p_int = [best_x, m[1]];
                let p_cand = ring2[cand];
                // Check if any reflex vertex of outer ring lies strictly inside triangle `(m, p_int, p_cand)`.
                let mut best_cos = -2.0f64;
                for k in 0..n {
                    if k == cand { continue; }
                    let pk = ring2[k];
                    if pk[0] >= m[0] - 1e-10 && point_in_tri_2d_f64(pk, m, p_int, p_cand) {
                        let dx = pk[0] - m[0];
                        let dy = pk[1] - m[1];
                        let len = (dx * dx + dy * dy).sqrt().max(1e-12);
                        let cs = dx / len;
                        if cs > best_cos {
                            best_cos = cs;
                            cand = k;
                        }
                    }
                }
                cand
            } else {
                // Fallback: closest outer vertex to `m`.
                (0..n)
                    .min_by(|&a, &b| {
                        let da = (ring2[a][0] - m[0]).powi(2) + (ring2[a][1] - m[1]).powi(2);
                        let db = (ring2[b][0] - m[0]).powi(2) + (ring2[b][1] - m[1]).powi(2);
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0)
            };

            // Splice hole `hi` (starting at `rm_idx`) into outer ring at `bridge_idx`!
            let hlen = polys2[hi].len();
            let mut new2 = Vec::with_capacity(n + hlen + 2);
            let mut new3 = Vec::with_capacity(n + hlen + 2);
            new2.extend_from_slice(&ring2[..=bridge_idx]);
            new3.extend_from_slice(&ring3[..=bridge_idx]);
            for step in 0..=hlen {
                let hk = (rm_idx + step) % hlen;
                new2.push(polys2[hi][hk]);
                new3.push(polys3[hi][hk]);
            }
            new2.push(ring2[bridge_idx]);
            new3.push(ring3[bridge_idx]);
            new2.extend_from_slice(&ring2[(bridge_idx + 1)..]);
            new3.extend_from_slice(&ring3[(bridge_idx + 1)..]);
            ring2 = new2;
            ring3 = new3;
        }

        // Ear-clip the merged simple CCW polygon in `f64`!
        let mut idx: Vec<usize> = (0..ring2.len()).collect();
        let mut guard = idx.len() * idx.len() + 16;
        while idx.len() > 3 && guard > 0 {
            guard -= 1;
            let m = idx.len();
            let mut clipped = false;
            for k in 0..m {
                let i_prev = idx[(k + m - 1) % m];
                let i_cur = idx[k];
                let i_next = idx[(k + 1) % m];
                let a = ring2[i_prev];
                let b = ring2[i_cur];
                let c = ring2[i_next];
                let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                if cross <= 1e-11 {
                    continue;
                }
                let min_x = a[0].min(b[0]).min(c[0]) - 1e-9;
                let max_x = a[0].max(b[0]).max(c[0]) + 1e-9;
                let min_y = a[1].min(b[1]).min(c[1]) - 1e-9;
                let max_y = a[1].max(b[1]).max(c[1]) + 1e-9;
                let mut has_inner = false;
                for &oi_v in &idx {
                    if oi_v == i_prev || oi_v == i_cur || oi_v == i_next { continue; }
                    let p = ring2[oi_v];
                    if p[0] < min_x || p[0] > max_x || p[1] < min_y || p[1] > max_y { continue; }
                    // Ignore duplicate bridge endpoints sitting exactly on `(a, b, c)`.
                    let eq = |u: [f64; 2], v: [f64; 2]| (u[0] - v[0]).abs() < 1e-9 && (u[1] - v[1]).abs() < 1e-9;
                    if eq(p, a) || eq(p, b) || eq(p, c) { continue; }
                    if point_in_tri_2d_f64(p, a, b, c) {
                        has_inner = true;
                        break;
                    }
                }
                if !has_inner {
                    let t = Tri3 { a: to_f64(ring3[i_prev]), b: to_f64(ring3[i_cur]), c: to_f64(ring3[i_next]), from: NONE };
                    if t.area_sq() > 1e-14 {
                        out.push(if flip_winding { t.flipped() } else { t });
                    }
                    idx.remove(k);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                // Remove collinear/degenerate zero-area bridge vertices first, else fan safely.
                if let Some(k) = (0..m).find(|&k| {
                    let a = ring2[idx[(k + m - 1) % m]];
                    let b = ring2[idx[k]];
                    let c = ring2[idx[(k + 1) % m]];
                    ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() <= 1e-9
                }) {
                    idx.remove(k);
                } else {
                    for k in 1..(idx.len() - 1) {
                        let t = Tri3 { a: to_f64(ring3[idx[0]]), b: to_f64(ring3[idx[k]]), c: to_f64(ring3[idx[k + 1]]), from: NONE };
                        if t.area_sq() > 1e-14 {
                            out.push(if flip_winding { t.flipped() } else { t });
                        }
                    }
                    idx.clear();
                    break;
                }
            }
        }
        if idx.len() == 3 {
            let t = Tri3 { a: to_f64(ring3[idx[0]]), b: to_f64(ring3[idx[1]]), c: to_f64(ring3[idx[2]]), from: NONE };
            if t.area_sq() > 1e-14 {
                out.push(if flip_winding { t.flipped() } else { t });
            }
        }
    }
    out
}

/// First-class **Planar Split**: splits `mesh` cleanly along `(plane_origin, plane_normal)` into
/// TWO watertight meshes `(positive_half, negative_half)` with ear-clipped planar caps and interpolated UVs/Colors!
pub fn planar_split(mesh: &Mesh, plane_origin: [f32; 3], plane_normal: [f32; 3], cap_holes: bool) -> (Mesh, Mesh) {
    let (pos, neg) = planar_split_sides(mesh, plane_origin, plane_normal, cap_holes, true, true);
    (pos.expect("positive half requested"), neg.expect("negative half requested"))
}

fn planar_split_sides(
    mesh: &Mesh,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
    cap_holes: bool,
    want_pos: bool,
    want_neg: bool,
) -> (Option<Mesh>, Option<Mesh>) {
    let pn = norm3(plane_normal);
    let plane_d = dot3(plane_origin, pn);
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

    let mut pos_tris: Vec<[AttrVert; 3]> = if want_pos { Vec::with_capacity(tc) } else { Vec::new() };
    let mut neg_tris: Vec<[AttrVert; 3]> = if want_neg { Vec::with_capacity(tc) } else { Vec::new() };
    let mut cap_segs: Vec<([f32; 3], [f32; 3])> = Vec::new();

    for t in 0..tc {
        let tb = t * 3;
        let ids = [g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize];
        let pts = [
            [g.px[ids[0]], g.py[ids[0]], g.pz[ids[0]]],
            [g.px[ids[1]], g.py[ids[1]], g.pz[ids[1]]],
            [g.px[ids[2]], g.py[ids[2]], g.pz[ids[2]]],
        ];
        let d = [
            dot3(pts[0], pn) - plane_d,
            dot3(pts[1], pn) - plane_d,
            dot3(pts[2], pn) - plane_d,
        ];
        let pos = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
        let pos_cnt = (pos[0] as u8) + (pos[1] as u8) + (pos[2] as u8);
        if pos_cnt == 3 {
            if want_pos {
                pos_tris.push([0, 1, 2].map(|k| {
                    let vi = ids[k];
                    AttrVert {
                        p: pts[k],
                        uv: v_uvs.and_then(|u| u.get(vi).copied()).unwrap_or([0.0, 0.0]),
                        col: v_cols.and_then(|c| c.get(vi).copied()).unwrap_or([1.0, 1.0, 1.0, 1.0]),
                    }
                }));
            }
            continue;
        }
        if pos_cnt == 0 {
            if want_neg {
                neg_tris.push([0, 1, 2].map(|k| {
                    let vi = ids[k];
                    AttrVert {
                        p: pts[k],
                        uv: v_uvs.and_then(|u| u.get(vi).copied()).unwrap_or([0.0, 0.0]),
                        col: v_cols.and_then(|c| c.get(vi).copied()).unwrap_or([1.0, 1.0, 1.0, 1.0]),
                    }
                }));
            }
            continue;
        }
        let verts = [0, 1, 2].map(|k| {
            let vi = ids[k];
            AttrVert {
                p: pts[k],
                uv: v_uvs.and_then(|u| u.get(vi).copied()).unwrap_or([0.0, 0.0]),
                col: v_cols.and_then(|c| c.get(vi).copied()).unwrap_or([1.0, 1.0, 1.0, 1.0]),
            }
        });
        let mut front = [verts[0]; 4];
        let mut front_n = 0usize;
        let mut back = [verts[0]; 4];
        let mut back_n = 0usize;
        let mut p_enter = [0.0f32; 3];
        let mut p_exit = [0.0f32; 3];
        for i in 0..3 {
            let j = (i + 1) % 3;
            if pos[i] {
                if want_pos {
                    front[front_n] = verts[i];
                    front_n += 1;
                }
            } else if want_neg {
                back[back_n] = verts[i];
                back_n += 1;
            }
            if pos[i] != pos[j] {
                let f = (d[i] / (d[i] - d[j])).clamp(0.0, 1.0);
                let m = lerp_v(verts[i], verts[j], f);
                if want_pos {
                    front[front_n] = m;
                    front_n += 1;
                }
                if want_neg {
                    back[back_n] = m;
                    back_n += 1;
                }
                if pos[i] && !pos[j] { p_exit = m.p; } else { p_enter = m.p; }
            }
        }
        if want_pos && front_n >= 3 {
            for k in 1..(front_n - 1) {
                pos_tris.push([front[0], front[k], front[k + 1]]);
            }
        }
        if want_neg && back_n >= 3 {
            for k in 1..(back_n - 1) {
                neg_tris.push([back[0], back[k], back[k + 1]]);
            }
        }
        if cap_holes && dot3(sub3(p_exit, p_enter), sub3(p_exit, p_enter)) > 1e-10 {
            cap_segs.push((p_enter, p_exit));
        }
    }

    if cap_holes && !cap_segs.is_empty() {
        let loops = chain_segments_into_loops(&cap_segs);
        // Positive half cap faces `-pn` (flipped winding); Negative half cap faces `+pn`!
        let cap_tris = triangulate_planar_loops_with_holes(&loops, pn, false);
        if want_pos {
            pos_tris.reserve(cap_tris.len());
        }
        if want_neg {
            neg_tris.reserve(cap_tris.len());
        }
        for ct in cap_tris {
            let a = AttrVert { p: to_f32(ct.a), uv: [0.0, 0.0], col: [1.0; 4] };
            let b = AttrVert { p: to_f32(ct.b), uv: [0.0, 0.0], col: [1.0; 4] };
            let c = AttrVert { p: to_f32(ct.c), uv: [0.0, 0.0], col: [1.0; 4] };
            if want_pos {
                pos_tris.push([a, c, b]);
            }
            if want_neg {
                neg_tris.push([a, b, c]);
            }
        }
    }

    let build_half = |name: String, tris: &[[AttrVert; 3]]| -> Mesh {
        let inv_eps = 1.0 / 1e-4f32;
        let mut map: DetHashMap<(i32, i32, i32), u32> = det_map_with_capacity(tris.len());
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
        want_pos.then(|| build_half(format!("{}_pos", mesh.name), &pos_tris)),
        want_neg.then(|| build_half(format!("{}_neg", mesh.name), &neg_tris)),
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
    mesh.undo.push(UndoEntry::snapshot("Planar Cut", &mesh.geom, mesh.topo.as_ref(), &mesh.attrs));
    let (pos_m, neg_m) = planar_split_sides(mesh, plane_origin, plane_normal, cap_holes, keep_positive, !keep_positive);
    let chosen = if keep_positive {
        pos_m.expect("positive half requested")
    } else {
        neg_m.expect("negative half requested")
    };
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
        tris.push(Tri3 { a: to_f64(ring0[i]), b: to_f64(ring0[j]), c: to_f64(ring1[j]), from: NONE });
        tris.push(Tri3 { a: to_f64(ring0[i]), b: to_f64(ring1[j]), c: to_f64(ring1[i]), from: NONE });
        tris.push(Tri3 { a: to_f64(p0), b: to_f64(ring0[j]), c: to_f64(ring0[i]), from: NONE });
        tris.push(Tri3 { a: to_f64(p1), b: to_f64(ring1[i]), c: to_f64(ring1[j]), from: NONE });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{make_cube, make_torus, make_uv_sphere};

    fn transform_geom(g: &mut GeometryStore, ry: f32, rx: f32, shift: [f32; 3]) {
        let (sy, cy) = ry.sin_cos();
        let (sx, cx) = rx.sin_cos();
        for v in 0..g.vertex_count() {
            let (x0, y0, z0) = (g.px[v], g.py[v], g.pz[v]);
            // Turn about y then about x, then shift.
            let (x1, y1, z1) = (x0 * cy + z0 * sy, y0, -x0 * sy + z0 * cy);
            let (x2, y2, z2) = (x1, y1 * cx - z1 * sx, y1 * sx + z1 * cx);
            g.px[v] = x2 + shift[0];
            g.py[v] = y2 + shift[1];
            g.pz[v] = z2 + shift[2];
        }
        g.recompute_normals_full();
        g.recompute_aabb();
    }

    fn assert_watertight_manifold(geom: &GeometryStore, label: &str) {
        assert!(geom.tri_count() >= 4, "{label}: empty boolean result");
        let mut dir_counts: DetHashMap<(u32, u32), i32> = DetHashMap::default();
        let mut undir_counts: DetHashMap<(u32, u32), u32> = DetHashMap::default();
        let mut vol6 = 0.0f64;
        for t in geom.tri_indices.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]];
            let pa = to_f64(geom.vertex_pos(a));
            let pb = to_f64(geom.vertex_pos(b));
            let pc = to_f64(geom.vertex_pos(c));
            vol6 += dot3_f64(pa, cross3_f64(pb, pc));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u < v {
                    *dir_counts.entry((u, v)).or_insert(0) += 1;
                } else {
                    *dir_counts.entry((v, u)).or_insert(0) -= 1;
                }
                *undir_counts.entry((u.min(v), u.max(v))).or_insert(0) += 1;
            }
        }
        let open_directed = dir_counts.values().filter(|&&c| c != 0).count();
        let non_manifold = undir_counts.values().filter(|&&c| c != 2).count();
        assert_eq!(open_directed, 0, "{label}: {open_directed} open directed edges");
        assert_eq!(non_manifold, 0, "{label}: {non_manifold} non-manifold edges");
        assert!(vol6 > 0.0, "{label}: non-positive enclosed volume {}", vol6 / 6.0);
    }

    #[test]
    fn cube_uv_sphere_boolean_is_watertight_across_40_offsets() {
        for (op_name, op) in [
            ("union", BooleanOp::Union),
            ("difference", BooleanOp::Difference),
            ("intersect", BooleanOp::Intersect),
        ] {
            for i in 0..40usize {
                let mut a = make_cube(2.0);
                let mut b = make_uv_sphere(1.0, 32, 16);
                let dx = 0.5 + 0.013 * i as f32;
                let dy = 0.007 * (i % 7) as f32;
                let dz = 0.011 * (i % 5) as f32;
                for v in 0..b.geom.vertex_count() {
                    b.geom.px[v] += dx;
                    b.geom.py[v] += dy;
                    b.geom.pz[v] += dz;
                }
                b.geom.recompute_aabb();
                mesh_boolean(
                    &mut a.geom,
                    &mut a.topo,
                    &mut a.attrs,
                    &mut a.pbvh,
                    &mut a.dirty,
                    None,
                    &b.geom,
                    op,
                );
                assert_watertight_manifold(&a.geom, &format!("{op_name} i={i}"));
            }
        }
    }

    #[test]
    fn coplanar_cubes_and_offset_spheres_booleans_are_watertight() {
        for (op_name, op) in [
            ("union", BooleanOp::Union),
            ("difference", BooleanOp::Difference),
            ("intersect", BooleanOp::Intersect),
        ] {
            // Coplanar overlapping cubes (sharing top, bottom, front, back planes).
            let mut ca = make_cube(2.0);
            let mut cb = make_cube(2.0);
            for v in 0..cb.geom.vertex_count() {
                cb.geom.px[v] += 1.0;
            }
            cb.geom.recompute_aabb();
            mesh_boolean(&mut ca.geom, &mut ca.topo, &mut ca.attrs, &mut ca.pbvh, &mut ca.dirty, None, &cb.geom, op);
            assert_watertight_manifold(&ca.geom, &format!("coplanar cubes {op_name}"));

            // Overlapping UV spheres.
            let mut sa = make_uv_sphere(1.0, 24, 12);
            let mut sb = make_uv_sphere(1.0, 24, 12);
            for v in 0..sb.geom.vertex_count() {
                sb.geom.px[v] += 0.73;
                sb.geom.py[v] += 0.19;
                sb.geom.pz[v] -= 0.11;
            }
            sb.geom.recompute_aabb();
            mesh_boolean(&mut sa.geom, &mut sa.topo, &mut sa.attrs, &mut sa.pbvh, &mut sa.dirty, None, &sb.geom, op);
            assert_watertight_manifold(&sa.geom, &format!("offset spheres {op_name}"));
        }
    }

    #[test]
    fn rotated_meshes_and_torus_booleans_are_watertight() {
        for (op_name, op) in [
            ("union", BooleanOp::Union),
            ("difference", BooleanOp::Difference),
            ("intersect", BooleanOp::Intersect),
        ] {
            // Case 1: rotated cubes (both rotation conventions).
            for sign in [1.0f32, -1.0f32] {
                let mut ca = make_cube(2.0);
                let mut cb = make_cube(1.5);
                transform_geom(&mut cb.geom, 0.124 * sign, 0.124 * sign, [0.6, 0.32, 0.2]);
                mesh_boolean(&mut ca.geom, &mut ca.topo, &mut ca.attrs, &mut ca.pbvh, &mut ca.dirty, None, &cb.geom, op);
                assert_watertight_manifold(&ca.geom, &format!("rot_cubes(s={sign}) {op_name}"));
            }

            // Case 2: rotated high-res UV spheres (shift y=0.1 and y=0.13).
            for sy in [0.1f32, 0.13f32] {
                let mut sa = make_uv_sphere(1.0, 256, 128);
                let mut sb = make_uv_sphere(1.0, 256, 128);
                transform_geom(&mut sb.geom, 0.4, 0.4, [0.6, sy, 0.05]);
                mesh_boolean(&mut sa.geom, &mut sa.topo, &mut sa.attrs, &mut sa.pbvh, &mut sa.dirty, None, &sb.geom, op);
                assert_watertight_manifold(&sa.geom, &format!("rot_spheres_256 sy={sy} {op_name}"));
            }

            // Case 3: torus x cube (with positive-volume outward torus winding).
            let mut ta = make_torus(1.0, 0.35, 48, 24);
            let mut tb = make_cube(1.2);
            transform_geom(&mut tb.geom, 0.2, 0.1, [0.8, 0.05, 0.1]);
            mesh_boolean(&mut ta.geom, &mut ta.topo, &mut ta.attrs, &mut ta.pbvh, &mut ta.dirty, None, &tb.geom, op);
            assert_watertight_manifold(&ta.geom, &format!("torus_cube {op_name}"));
        }
    }

    #[test]
    fn angle_sweeps_on_torus_icosphere_and_dense_spheres_are_watertight() {
        // Full 40-angle x 3-op torus x icosphere sweep (120 cases).
        for i in 0..40 {
            let r = 0.03 * i as f32;
            let shift = [0.7f32, 0.02 * i as f32, 0.1];
            for (op_name, op) in [
                ("union", BooleanOp::Union),
                ("diff", BooleanOp::Difference),
                ("inter", BooleanOp::Intersect),
            ] {
                let mut ta = make_torus(1.0, 0.35, 48, 24);
                let mut ib = crate::primitives::make_icosphere(0.8, 3);
                transform_geom(&mut ib.geom, r, r, shift);
                mesh_boolean(&mut ta.geom, &mut ta.topo, &mut ta.attrs, &mut ta.pbvh, &mut ta.dirty, None, &ib.geom, op);
                assert_watertight_manifold(&ta.geom, &format!("torus_ico i={i} {op_name}"));
            }
        }

        // Dense 130k-tri rotated UV-sphere angles covering collinear caps, figure-8 pinch slits, pole fans, and sub-micron needles.
        for i in [1usize, 2, 4, 7] {
            let r = 0.4 + 0.05 * i as f32;
            let shift = [0.6f32, 0.1 + 0.03 * i as f32, 0.05];
            for (op_name, op) in [
                ("union", BooleanOp::Union),
                ("diff", BooleanOp::Difference),
                ("inter", BooleanOp::Intersect),
            ] {
                let mut sa = make_uv_sphere(1.0, 256, 128);
                let mut sb = make_uv_sphere(1.0, 256, 128);
                transform_geom(&mut sb.geom, r, r, shift);
                mesh_boolean(&mut sa.geom, &mut sa.topo, &mut sa.attrs, &mut sa.pbvh, &mut sa.dirty, None, &sb.geom, op);
                assert_watertight_manifold(&sa.geom, &format!("spheres256 i={i} {op_name}"));
            }
        }
    }

    #[test]
    fn mesh_boolean_split_matches_difference_and_intersect_watertight() {
        let a = make_cube(2.0);
        let mut b = make_uv_sphere(1.0, 24, 12);
        transform_geom(&mut b.geom, 0.25, 0.15, [0.65, 0.12, 0.08]);
        let (outer, inner) = mesh_boolean_split(&a, &b);
        assert_watertight_manifold(&outer.geom, "split outer");
        assert_watertight_manifold(&inner.geom, "split inner");

        let mut diff = make_cube(2.0);
        mesh_boolean(&mut diff.geom, &mut diff.topo, &mut diff.attrs, &mut diff.pbvh, &mut diff.dirty, None, &b.geom, BooleanOp::Difference);
        let mut inter = make_cube(2.0);
        mesh_boolean(&mut inter.geom, &mut inter.topo, &mut inter.attrs, &mut inter.pbvh, &mut inter.dirty, None, &b.geom, BooleanOp::Intersect);
        assert_eq!(outer.geom.tri_count(), diff.geom.tri_count());
        assert_eq!(inner.geom.tri_count(), inter.geom.tri_count());
    }

    #[test]
    fn planar_cut_matches_planar_split_on_both_sides() {
        let base = make_uv_sphere(1.0, 24, 12);
        let origin = [0.15, -0.05, 0.0];
        let normal = [0.6, 0.8, 0.0];
        for cap_holes in [true, false] {
            let (split_pos, split_neg) = planar_split(&base, origin, normal, cap_holes);
            let mut cut_pos = base.clone();
            planar_cut(&mut cut_pos, origin, normal, true, cap_holes);
            assert_eq!(cut_pos.geom.px, split_pos.geom.px);
            assert_eq!(cut_pos.geom.py, split_pos.geom.py);
            assert_eq!(cut_pos.geom.pz, split_pos.geom.pz);
            assert_eq!(cut_pos.geom.tri_indices, split_pos.geom.tri_indices);

            let mut cut_neg = base.clone();
            planar_cut(&mut cut_neg, origin, normal, false, cap_holes);
            assert_eq!(cut_neg.geom.px, split_neg.geom.px);
            assert_eq!(cut_neg.geom.py, split_neg.geom.py);
            assert_eq!(cut_neg.geom.pz, split_neg.geom.pz);
            assert_eq!(cut_neg.geom.tri_indices, split_neg.geom.tri_indices);
        }
    }
}
