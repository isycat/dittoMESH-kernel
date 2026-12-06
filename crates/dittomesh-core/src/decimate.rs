//! Garland–Heckbert Quadric Error Metrics (QEM) Mesh Decimation with boundary preservation & flip guards.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

/// Symmetric 4x4 error quadric stored as 10 upper-triangular doubles for numerical stability.
#[derive(Debug, Clone, Copy, Default)]
struct Quadric {
    a00: f64, a01: f64, a02: f64, a03: f64,
    a11: f64, a12: f64, a13: f64,
    a22: f64, a23: f64,
    a33: f64,
}

impl Quadric {
    #[inline]
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64) -> Self {
        Self {
            a00: a * a * weight, a01: a * b * weight, a02: a * c * weight, a03: a * d * weight,
            a11: b * b * weight, a12: b * c * weight, a13: b * d * weight,
            a22: c * c * weight, a23: c * d * weight,
            a33: d * d * weight,
        }
    }

    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.a00 += o.a00; self.a01 += o.a01; self.a02 += o.a02; self.a03 += o.a03;
        self.a11 += o.a11; self.a12 += o.a12; self.a13 += o.a13;
        self.a22 += o.a22; self.a23 += o.a23;
        self.a33 += o.a33;
    }

    #[inline]
    fn add(mut self, o: Self) -> Self {
        self.add_assign(o);
        self
    }

    #[inline]
    fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
        (self.a00 * x * x
            + 2.0 * self.a01 * x * y
            + 2.0 * self.a02 * x * z
            + 2.0 * self.a03 * x
            + self.a11 * y * y
            + 2.0 * self.a12 * y * z
            + 2.0 * self.a13 * y
            + self.a22 * z * z
            + 2.0 * self.a23 * z
            + self.a33)
            .max(0.0)
    }

    /// Computes optimal collapse target position `(x, y, z)` and its quadric error.
    fn optimal_point(&self, p0: [f64; 3], p1: [f64; 3]) -> ([f64; 3], f64) {
        let det = self.a00 * (self.a11 * self.a22 - self.a12 * self.a12)
            - self.a01 * (self.a01 * self.a22 - self.a12 * self.a02)
            + self.a02 * (self.a01 * self.a12 - self.a11 * self.a02);

        if det.abs() > 1e-10 {
            let inv = 1.0 / det;
            let c00 = self.a11 * self.a22 - self.a12 * self.a12;
            let c01 = -(self.a01 * self.a22 - self.a12 * self.a02);
            let c02 = self.a01 * self.a12 - self.a11 * self.a02;
            let c11 = self.a00 * self.a22 - self.a02 * self.a02;
            let c12 = -(self.a00 * self.a12 - self.a01 * self.a02);
            let c22 = self.a00 * self.a11 - self.a01 * self.a01;

            let x = -(c00 * self.a03 + c01 * self.a13 + c02 * self.a23) * inv;
            let y = -(c01 * self.a03 + c11 * self.a13 + c12 * self.a23) * inv;
            let z = -(c02 * self.a03 + c12 * self.a13 + c22 * self.a23) * inv;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                return ([x, y, z], self.eval(x, y, z));
            }
        }

        // Singular quadric fallback: pick lowest-error among p0, p1, and midpoint.
        let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
        let e0 = self.eval(p0[0], p0[1], p0[2]);
        let e1 = self.eval(p1[0], p1[1], p1[2]);
        let em = self.eval(mid[0], mid[1], mid[2]);
        if em <= e0 && em <= e1 {
            (mid, em)
        } else if e0 <= e1 {
            (p0, e0)
        } else {
            (p1, e1)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CollapseCandidate {
    cost: f64,
    v0: u32,
    v1: u32,
    gen0: u32,
    gen1: u32,
    pos: [f32; 3],
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost
    }
}
impl Eq for CollapseCandidate {}
impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: reverse ordering.
        other.cost.total_cmp(&self.cost)
    }
}

/// Decimates the mesh to `target_ratio` in `(0, 1)` of its current triangle count using QEM edge collapse.
pub fn decimate_qem(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    target_ratio: f32,
    preserve_boundaries: bool,
) -> EditResult {
    let orig_tc = geom.tri_count();
    let vc = geom.vertex_count();
    let ratio = target_ratio.clamp(0.01, 0.99);
    let target_tris = ((orig_tc as f32 * ratio).round() as usize).max(4);
    if orig_tc <= target_tris || vc < 4 {
        return EditResult {
            vert_count: vc as u32,
            edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(0, |t| t.live_face_count() as u32),
            tri_count: orig_tc as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Decimate QEM",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }

    let mut pos: Vec<[f64; 3]> = (0..vc)
        .map(|i| [geom.px[i] as f64, geom.py[i] as f64, geom.pz[i] as f64])
        .collect();
    let mut tris: Vec<[u32; 3]> = geom
        .tri_indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let mut tri_alive = vec![true; orig_tc];
    let mut vert_alive = vec![true; vc];
    let mut vert_gen = vec![0u32; vc];
    let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); vc];
    let mut quadrics = vec![Quadric::default(); vc];
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(orig_tc * 3 / 2);

    let edge_key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };

    for (ti, &[a, b, c]) in tris.iter().enumerate() {
        let tu = ti as u32;
        vert_tris[a as usize].push(tu);
        vert_tris[b as usize].push(tu);
        vert_tris[c as usize].push(tu);
        *edge_counts.entry(edge_key(a, b)).or_insert(0) += 1;
        *edge_counts.entry(edge_key(b, c)).or_insert(0) += 1;
        *edge_counts.entry(edge_key(c, a)).or_insert(0) += 1;

        let pa = pos[a as usize];
        let pb = pos[b as usize];
        let pc = pos[c as usize];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-12 {
            let inv = 1.0 / len;
            let (na, nb, nc) = (nx * inv, ny * inv, nz * inv);
            let d = -(na * pa[0] + nb * pa[1] + nc * pa[2]);
            let q = Quadric::from_plane(na, nb, nc, d, 1.0);
            quadrics[a as usize].add_assign(q);
            quadrics[b as usize].add_assign(q);
            quadrics[c as usize].add_assign(q);
        }
    }

    // Add boundary penalty planes so open borders stay crisp when `preserve_boundaries` is enabled.
    let mut is_boundary_vert = vec![false; vc];
    if preserve_boundaries {
        for (&(a, b), &cnt) in &edge_counts {
            if cnt == 1 {
                is_boundary_vert[a as usize] = true;
                is_boundary_vert[b as usize] = true;
                // Find the incident triangle to build a perpendicular boundary wall plane.
                if let Some(&ti) = vert_tris[a as usize].iter().find(|&&t| {
                    let tr = tris[t as usize];
                    tr.contains(&a) && tr.contains(&b)
                }) {
                    let tr = tris[ti as usize];
                    let pa = pos[tr[0] as usize];
                    let pb = pos[tr[1] as usize];
                    let pc = pos[tr[2] as usize];
                    let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                    let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                    let fn_v = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let va = pos[a as usize];
                    let vb = pos[b as usize];
                    let ed = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
                    let wn = [
                        ed[1] * fn_v[2] - ed[2] * fn_v[1],
                        ed[2] * fn_v[0] - ed[0] * fn_v[2],
                        ed[0] * fn_v[1] - ed[1] * fn_v[0],
                    ];
                    let wlen = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]).sqrt();
                    if wlen > 1e-12 {
                        let inv = 1.0 / wlen;
                        let (na, nb, nc) = (wn[0] * inv, wn[1] * inv, wn[2] * inv);
                        let d = -(na * va[0] + nb * va[1] + nc * va[2]);
                        let q = Quadric::from_plane(na, nb, nc, d, 100.0);
                        quadrics[a as usize].add_assign(q);
                        quadrics[b as usize].add_assign(q);
                    }
                }
            }
        }
    }

    let make_candidate = |a: u32, b: u32, quadrics: &[Quadric], pos: &[[f64; 3]], gens: &[u32]| {
        let q = quadrics[a as usize].add(quadrics[b as usize]);
        let (p, cost) = q.optimal_point(pos[a as usize], pos[b as usize]);
        CollapseCandidate {
            cost,
            v0: a,
            v1: b,
            gen0: gens[a as usize],
            gen1: gens[b as usize],
            pos: [p[0] as f32, p[1] as f32, p[2] as f32],
        }
    };

    let mut heap = BinaryHeap::with_capacity(edge_counts.len());
    for &(a, b) in edge_counts.keys() {
        heap.push(make_candidate(a, b, &quadrics, &pos, &vert_gen));
    }

    let mut live_tris = orig_tc;
    let mut neighbor_verts: Vec<u32> = Vec::with_capacity(32);

    while live_tris > target_tris {
        let Some(cand) = heap.pop() else { break };
        let v0 = cand.v0 as usize;
        let v1 = cand.v1 as usize;
        if !vert_alive[v0] || !vert_alive[v1] || vert_gen[v0] != cand.gen0 || vert_gen[v1] != cand.gen1 {
            continue;
        }
        if preserve_boundaries && is_boundary_vert[v0] && is_boundary_vert[v1] {
            // Keep corner-to-corner boundary collapses only if they share a boundary edge; skip interior bridges.
            let shared_tris = vert_tris[v0]
                .iter()
                .filter(|&&t| tri_alive[t as usize] && tris[t as usize].contains(&cand.v1))
                .count();
            if shared_tris != 1 {
                continue;
            }
        }

        let new_p = [cand.pos[0] as f64, cand.pos[1] as f64, cand.pos[2] as f64];

        // Normal-flip guard: reject collapse if any surviving incident triangle flips orientation!
        if would_flip_normal(cand.v0, cand.v1, new_p, &vert_tris[v0], &tris, &tri_alive, &pos)
            || would_flip_normal(cand.v1, cand.v0, new_p, &vert_tris[v1], &tris, &tri_alive, &pos)
        {
            continue;
        }

        // Perform collapse: merge `v1` into `v0`.
        pos[v0] = new_p;
        quadrics[v0] = quadrics[v0].add(quadrics[v1]);
        vert_alive[v1] = false;
        vert_gen[v0] += 1;
        is_boundary_vert[v0] |= is_boundary_vert[v1];

        // Update triangles incident to `v1`, removing degenerate triangles sharing `(v0, v1)`.
        let moved_tris = std::mem::take(&mut vert_tris[v1]);
        for ti in moved_tris {
            if !tri_alive[ti as usize] {
                continue;
            }
            let tr = &mut tris[ti as usize];
            if tr.contains(&cand.v0) {
                tri_alive[ti as usize] = false;
                live_tris = live_tris.saturating_sub(1);
            } else {
                for corner in tr.iter_mut() {
                    if *corner == cand.v1 {
                        *corner = cand.v0;
                    }
                }
                vert_tris[v0].push(ti);
            }
        }
        vert_tris[v0].retain(|&t| tri_alive[t as usize]);

        // Re-enqueue updated incident edges around `v0`.
        neighbor_verts.clear();
        for &ti in &vert_tris[v0] {
            for &c in &tris[ti as usize] {
                if c != cand.v0 && vert_alive[c as usize] {
                    neighbor_verts.push(c);
                }
            }
        }
        neighbor_verts.sort_unstable();
        neighbor_verts.dedup();
        for &nb in &neighbor_verts {
            let (a, b) = edge_key(cand.v0, nb);
            heap.push(make_candidate(a, b, &quadrics, &pos, &vert_gen));
        }
    }

    // Compact surviving vertices & triangles into dense `GeometryStore`.
    let mut remap = vec![u32::MAX; vc];
    let mut new_geom = GeometryStore::with_capacity(vc, live_tris);
    for (ti, &alive) in tri_alive.iter().enumerate() {
        if !alive {
            continue;
        }
        let tr = tris[ti];
        let mut mapped = [0u32; 3];
        for k in 0..3 {
            let old = tr[k] as usize;
            if remap[old] == u32::MAX {
                let p = pos[old];
                remap[old] = new_geom.push_vertex([p[0] as f32, p[1] as f32, p[2] as f32]);
            }
            mapped[k] = remap[old];
        }
        if mapped[0] != mapped[1] && mapped[1] != mapped[2] && mapped[2] != mapped[0] {
            new_geom.tri_indices.extend_from_slice(&mapped);
        }
    }
    new_geom.tri_to_face = (0..new_geom.tri_count() as u32).collect();
    new_geom.recompute_normals_full();
    new_geom.recompute_aabb();

    let new_topo = HalfEdgeMesh::from_triangles(new_geom.vertex_count(), &new_geom.tri_indices);
    let res = EditResult {
        vert_count: new_geom.vertex_count() as u32,
        edge_count: new_topo.live_edge_count() as u32,
        face_count: new_topo.live_face_count() as u32,
        tri_count: new_geom.tri_count() as u32,
    };

    attrs.resize_domains(
        new_geom.vertex_count(),
        new_topo.total_edge_slots(),
        new_topo.total_face_slots(),
        new_topo.total_corner_slots(),
    );
    *geom = new_geom;
    *topo = Some(new_topo);
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

fn would_flip_normal(
    moving_v: u32,
    other_v: u32,
    new_p: [f64; 3],
    inc_tris: &[u32],
    tris: &[[u32; 3]],
    tri_alive: &[bool],
    pos: &[[f64; 3]],
) -> bool {
    for &ti in inc_tris {
        if !tri_alive[ti as usize] {
            continue;
        }
        let tr = tris[ti as usize];
        if tr.contains(&other_v) {
            continue; // Triangle will be collapsed away.
        }
        let p0 = pos[tr[0] as usize];
        let p1 = pos[tr[1] as usize];
        let p2 = pos[tr[2] as usize];
        let old_n = tri_cross(p0, p1, p2);
        let q0 = if tr[0] == moving_v { new_p } else { p0 };
        let q1 = if tr[1] == moving_v { new_p } else { p1 };
        let q2 = if tr[2] == moving_v { new_p } else { p2 };
        let new_n = tri_cross(q0, q1, q2);
        let dot = old_n[0] * new_n[0] + old_n[1] * new_n[1] + old_n[2] * new_n[2];
        if dot <= 0.0 {
            return true;
        }
    }
    false
}

#[inline]
fn tri_cross(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ]
}
