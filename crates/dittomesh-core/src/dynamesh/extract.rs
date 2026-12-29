//! From the runs to a quad mesh: every lattice edge with one node inside and one outside gives a
//! quad between the four cells around it, and every such cell gets one vertex.

use super::rays::{Hit, Hits, SendPtr, Source, par_fill};
use super::runs::{NO_TRI, SlabRuns, xor_runs};
use crate::pool::parallel_for;

/// A lattice edge the surface crosses, in the slab it is stored with.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub i: i32,
    pub j: i32,
    /// Bits 0-1: axis. Bit 2: the lower node is inside.
    pub flags: u8,
    /// Where on the edge the surface crosses.
    pub t: f32,
    /// The source triangle crossed, or [`NO_TRI`].
    pub tri: u32,
}

/// The crossing edges of one slab: X and Y edges between its own nodes, Z edges up to the next slab.
#[derive(Default)]
pub struct SlabEdges {
    pub edges: Vec<Edge>,
    /// Edges whose crossing no ray recorded.
    pub unplaced: u32,
}

/// Advances `cur` to the subslice of `hits` (sorted by `(h.a, h.e)`) where `h.a == a`,
/// assuming `a` increases monotonically across calls.
#[inline]
pub(super) fn advance_hits_a<'a>(hits: &'a [Hit], cur: &mut usize, a: i32) -> &'a [Hit] {
    let mut i = *cur;
    let n = hits.len();
    if i < n && hits[i].a < a {
        let mut step = 1usize;
        while i + step < n && hits[i + step].a < a {
            i += step;
            step <<= 1;
        }
        let hi = (i + step).min(n);
        i += hits[i..hi].partition_point(|h| h.a < a);
    }
    let start = i;
    while i < n && hits[i].a == a {
        i += 1;
    }
    *cur = i;
    &hits[start..i]
}

/// Advances `cur` to the subslice of `row` (all with identical `h.a`, sorted by `h.e`) where
/// `h.e == e`, assuming `e` increases monotonically across calls.
#[inline]
pub(super) fn advance_hits_e<'a>(row: &'a [Hit], cur: &mut usize, e: i32) -> &'a [Hit] {
    let mut i = *cur;
    let n = row.len();
    if i < n && row[i].e < e {
        let mut step = 1usize;
        while i + step < n && row[i + step].e < e {
            i += step;
            step <<= 1;
        }
        let hi = (i + step).min(n);
        i += row[i..hi].partition_point(|h| h.e < e);
    }
    let start = i;
    while i < n && row[i].e == e {
        i += 1;
    }
    *cur = i;
    &row[start..i]
}

/// Picks the crossing from `hits` (all on one lattice edge), preferring one that passes in
/// `want_enter`.
#[inline]
pub(super) fn hit_on_slice(hits: &[Hit], want_enter: bool) -> Option<(f32, u32)> {
    let mut first = None;
    for h in hits {
        if h.enters() == want_enter {
            return Some((h.t, h.triangle()));
        }
        if first.is_none() {
            first = Some((h.t, h.triangle()));
        }
    }
    first
}

/// The crossing a ray recorded on the lattice edge `(a, e)` of its slab, preferring one that passes
/// in the direction the node signs ask for.
#[inline]
pub(super) fn hit_on(hits: &[Hit], a: i32, e: i32, want_enter: bool) -> Option<(f32, u32)> {
    let lo = hits.partition_point(|h| (h.a, h.e) < (a, e));
    let mut first = None;
    for h in &hits[lo..] {
        if h.a != a || h.e != e {
            break;
        }
        if h.enters() == want_enter {
            return Some((h.t, h.triangle()));
        }
        if first.is_none() {
            first = Some((h.t, h.triangle()));
        }
    }
    first
}

/// A hit on `(a, e)` in the lower or the upper half of its edge.
#[inline]
pub(super) fn hit_near(hits: &[Hit], a: i32, e: i32, upper_half: bool) -> Option<u32> {
    let lo = hits.partition_point(|h| (h.a, h.e) < (a, e));
    hits[lo..].iter().take_while(|h| h.a == a && h.e == e).find(|h| (h.t >= 0.5) == upper_half).map(Hit::triangle)
}

/// Where the surface crosses the Y edge between nodes `(i, j)` and `(i, j + 1)`, and on which
/// triangle. `yh` are the Y hits of the slab. When the rays and the runs disagree by rounding about
/// the side of a node the surface passes on, the crossing is at the near end of the edge beside
/// this one.
#[inline]
pub(super) fn place_y(yh: &[Hit], i: i32, j: i32, low_in: bool) -> Option<(f32, u32)> {
    hit_on(yh, i, j, !low_in)
        .or_else(|| hit_near(yh, i, j + 1, false).map(|tri| (0.999_999_9, tri)))
        .or_else(|| hit_near(yh, i, j - 1, true).map(|tri| (0.0, tri)))
}

/// [`place_y`] for the Z edge from node `(i, j)` of a slab to the next slab. `z_at` are the Z hits
/// on `(j, i)` between the two, `below` and `above` those of the slabs beside them.
#[inline]
pub(super) fn place_z_at(z_at: &[Hit], below: &[Hit], above: &[Hit], i: i32, j: i32, low_in: bool) -> Option<(f32, u32)> {
    hit_on_slice(z_at, !low_in)
        .or_else(|| hit_near(above, j, i, false).map(|tri| (0.999_999_9, tri)))
        .or_else(|| hit_near(below, j, i, true).map(|tri| (0.0, tri)))
}

/// Builds the crossing edges of slab `s`. `runs` are the node signs; the hits only place the crossings.
pub fn slab_edges(hits: &Hits, runs: &[SlabRuns], s: usize) -> SlabEdges {
    let nk = runs.len();
    let r = &runs[s];
    let mut out = SlabEdges { edges: Vec::with_capacity(r.tr_e.len() * 3), unplaced: 0 };
    // X edges are the transitions themselves.
    for (idx, &j) in r.rows_j.iter().enumerate() {
        for (n, q) in r.row(idx).enumerate() {
            out.edges.push(Edge { i: r.tr_e[q], j, flags: u8::from(n % 2 == 1) << 2, t: r.tr_t[q], tri: r.tr_tri[q] });
        }
    }
    // Y edges: where rows j and j + 1 of this slab differ.
    let yh = hits.slab(1, s);
    let y_pair = |ja: i32, a: &[i32], b: &[i32], out: &mut SlabEdges| {
        let mut yi = 0usize;
        xor_runs(a, b, |i, a_in| {
            let col = advance_hits_a(yh, &mut yi, i);
            let (t, tri) = if col.is_empty() { None } else { place_y(col, i, ja, a_in) }.unwrap_or_else(|| {
                out.unplaced += 1;
                (0.5, NO_TRI)
            });
            out.edges.push(Edge { i, j: ja, flags: 1 | (u8::from(a_in) << 2), t, tri });
        });
    };
    for (idx, &j) in r.rows_j.iter().enumerate() {
        let this = &r.tr_e[r.row(idx)];
        if idx == 0 || r.rows_j[idx - 1] != j - 1 {
            y_pair(j - 1, &[], this, &mut out);
        }
        let next: &[i32] = if idx + 1 < r.rows_j.len() && r.rows_j[idx + 1] == j + 1 { &r.tr_e[r.row(idx + 1)] } else { &[] };
        y_pair(j, this, next, &mut out);
    }
    // Z edges: where row j of this slab and row j of the next differ.
    if s + 1 < nk {
        let up = &runs[s + 1];
        let zh = hits.slab(2, s);
        let z_below: &[Hit] = if s > 0 { hits.slab(2, s - 1) } else { &[] };
        let z_above: &[Hit] = if s + 1 < nk { hits.slab(2, s + 1) } else { &[] };
        let (mut ia, mut ib, mut z_cur) = (0usize, 0usize, 0usize);
        while ia < r.rows_j.len() || ib < up.rows_j.len() {
            let ja = if ia < r.rows_j.len() { r.rows_j[ia] } else { i32::MAX };
            let jb = if ib < up.rows_j.len() { up.rows_j[ib] } else { i32::MAX };
            let j = ja.min(jb);
            let a: &[i32] = if ja == j { &r.tr_e[r.row(ia)] } else { &[] };
            let b: &[i32] = if jb == j { &up.tr_e[up.row(ib)] } else { &[] };
            let z_row = advance_hits_a(zh, &mut z_cur, j);
            let mut ze_cur = 0usize;
            xor_runs(a, b, |i, a_in| {
                let z_at = advance_hits_e(z_row, &mut ze_cur, i);
                let (t, tri) = place_z_at(z_at, z_below, z_above, i, j, a_in)
                    .unwrap_or_else(|| {
                        out.unplaced += 1;
                        (0.5, NO_TRI)
                    });
                out.edges.push(Edge { i, j, flags: 2 | (u8::from(a_in) << 2), t, tri });
            });
            if ja == j {
                ia += 1;
            }
            if jb == j {
                ib += 1;
            }
        }
    }
    out
}

/// Closest point to `p` on the triangle, as the point and its weights on the three corners.
#[inline]
pub fn closest_on_triangle(p: [f64; 3], t: &[[f64; 3]; 3]) -> ([f64; 3], [f64; 3]) {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let w = if d1 <= 0.0 && d2 <= 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        if d3 >= 0.0 && d4 <= d3 {
            [0.0, 1.0, 0.0]
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = if d1 - d3 != 0.0 { d1 / (d1 - d3) } else { 0.0 };
                [1.0 - v, v, 0.0]
            } else {
                let cp = sub(p, c);
                let (d5, d6) = (dot(ab, cp), dot(ac, cp));
                if d6 >= 0.0 && d5 <= d6 {
                    [0.0, 0.0, 1.0]
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                        let w = if d2 - d6 != 0.0 { d2 / (d2 - d6) } else { 0.0 };
                        [1.0 - w, 0.0, w]
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                            let den = (d4 - d3) + (d5 - d6);
                            let w = if den != 0.0 { (d4 - d3) / den } else { 0.0 };
                            [0.0, 1.0 - w, w]
                        } else {
                            let den = va + vb + vc;
                            if den != 0.0 {
                                let (v, w) = (vb / den, vc / den);
                                [1.0 - v - w, v, w]
                            } else {
                                [1.0, 0.0, 0.0]
                            }
                        }
                    }
                }
            }
        }
    };
    let q = [
        a[0] * w[0] + b[0] * w[1] + c[0] * w[2],
        a[1] * w[0] + b[1] * w[1] + c[1] * w[2],
        a[2] * w[0] + b[2] * w[1] + c[2] * w[2],
    ];
    (q, w)
}

/// The vertices of one slab of cells, and where each quad corner in it goes.
#[derive(Default)]
pub struct SlabVerts {
    pub pos: Vec<[f32; 3]>,
    /// Source triangle the vertex lies on, or [`NO_TRI`].
    pub tri: Vec<u32>,
    /// Weights of the vertex on the second and third corner of that triangle.
    pub bary: Vec<[f32; 2]>,
    /// Quad corners that use a vertex of this slab: global quad index shifted left by two, plus the corner.
    pub refs: Vec<u32>,
    /// The slab-local vertex each of those corners uses.
    pub locals: Vec<u32>,
    /// The cell of each vertex along X and Y, when the cells were filtered.
    pub cells: Vec<[i32; 2]>,
}

/// Which cells get a vertex.
pub(super) trait Cells: Sync {
    /// Whether [`SlabVerts::cells`] is wanted.
    const NAMED: bool;
    fn wants(&self, i: i32, j: i32, k: i32) -> bool;
}

/// Every cell the surface passes through.
pub(super) struct AllCells;

impl Cells for AllCells {
    const NAMED: bool = false;
    #[inline(always)]
    fn wants(&self, _: i32, _: i32, _: i32) -> bool {
        true
    }
}

/// Looks the corners of a source triangle up.
pub(super) trait Corners: Sync {
    fn tri_points(&self, t: u32) -> Option<[[f64; 3]; 3]>;
}

/// The corners as [`Hits`] packed them.
pub(super) struct PackedCorners<'a> {
    pub hits: &'a Hits,
    pub tris: &'a [u32],
}

impl Corners for PackedCorners<'_> {
    #[inline(always)]
    fn tri_points(&self, t: u32) -> Option<[[f64; 3]; 3]> {
        self.hits.tri_points(self.tris, t)
    }
}

/// Maps a cell of one slab to its slab-local vertex. A flat table while the slab is small enough to
/// stay in cache, an open-addressed table otherwise. Both number vertices in the order cells are
/// first seen, so the output is the same either way.
pub(super) struct CellTable {
    width: usize,
    dense: Vec<u32>,
    touched: Vec<u32>,
    keys: Vec<u64>,
    vals: Vec<u32>,
    used: usize,
}

const DENSE_LIMIT: usize = 1 << 22;
const EMPTY_KEY: u64 = u64::MAX;

impl CellTable {
    pub fn new(ni: usize, nj: usize) -> Self {
        let width = ni + 2;
        let len = width.saturating_mul(nj + 2);
        let dense = if len <= DENSE_LIMIT { vec![u32::MAX; len] } else { Vec::new() };
        Self { width, dense, touched: Vec::new(), keys: Vec::new(), vals: Vec::new(), used: 0 }
    }
    /// The local vertex of cell `(ci, cj)` (offsets from the padded lower bound), or `next` after
    /// recording it as new.
    #[inline(always)]
    fn get_or_insert(&mut self, ci: usize, cj: usize, next: u32) -> u32 {
        if !self.dense.is_empty() {
            let cell = cj * self.width + ci;
            let v = self.dense[cell];
            if v != u32::MAX {
                return v;
            }
            self.dense[cell] = next;
            self.touched.push(cell as u32);
            return next;
        }
        if (self.used + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let key = ((cj as u64) << 32) | ci as u64;
        let mask = self.keys.len() - 1;
        let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize & mask;
        loop {
            let k = self.keys[slot];
            if k == key {
                return self.vals[slot];
            }
            if k == EMPTY_KEY {
                self.keys[slot] = key;
                self.vals[slot] = next;
                self.used += 1;
                return next;
            }
            slot = (slot + 1) & mask;
        }
    }
    fn grow(&mut self) {
        let cap = (self.keys.len() * 2).max(1024);
        let (old_k, old_v) = (std::mem::replace(&mut self.keys, vec![EMPTY_KEY; cap]), std::mem::replace(&mut self.vals, vec![0; cap]));
        let mask = cap - 1;
        for (k, v) in old_k.into_iter().zip(old_v) {
            if k != EMPTY_KEY {
                let mut slot = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize & mask;
                while self.keys[slot] != EMPTY_KEY {
                    slot = (slot + 1) & mask;
                }
                self.keys[slot] = k;
                self.vals[slot] = v;
            }
        }
    }
    fn clear(&mut self) {
        for &c in &self.touched {
            self.dense[c as usize] = u32::MAX;
        }
        self.touched.clear();
        if self.used > 0 {
            self.keys.fill(EMPTY_KEY);
            self.used = 0;
        }
    }
}

/// Scratch arrays one thread reuses from slab to slab.
pub(super) struct VertScratch {
    table: CellTable,
    sum: Vec<[f64; 3]>,
    count: Vec<u32>,
    cell: Vec<[i32; 2]>,
    cand: Vec<[u32; 4]>,
}

impl VertScratch {
    pub fn new(ni: usize, nj: usize) -> Self {
        Self { table: CellTable::new(ni, nj), sum: Vec::new(), count: Vec::new(), cell: Vec::new(), cand: Vec::new() }
    }
}

pub(super) struct VertInput<'a, C, F> {
    pub corners: C,
    pub cells: F,
    pub edges: &'a [SlabEdges],
    pub edge_base: &'a [usize],
    pub lo: [i32; 3],
    pub h: f64,
    /// 0 keeps the vertex at the mean of its crossings, 1 puts it on the source surface.
    pub project: f32,
}

/// Builds the vertices of the cells of slab `s`: each at the mean of the crossings on the edges of
/// its cell, then moved onto the source surface. The crossings lie on the source surface, so the
/// mean is already within a fraction of a voxel of it.
pub(super) fn slab_verts<C: Corners, F: Cells>(inp: &VertInput<C, F>, s: usize, sc: &mut VertScratch) -> SlabVerts {
    let mut out = SlabVerts::default();
    sc.sum.clear();
    sc.count.clear();
    sc.cell.clear();
    sc.cand.clear();
    let (h, lo) = (inp.h, inp.lo);
    let k = lo[2] + s as i32;
    let nk = inp.edges.len();
    let mut add = |ci: i32, cj: i32, gid: usize, slot: u32, p: [f64; 3], tri: u32, out: &mut SlabVerts| {
        if !inp.cells.wants(ci, cj, k) {
            return;
        }
        let next = sc.sum.len() as u32;
        let local = sc.table.get_or_insert((ci - lo[0] + 1) as usize, (cj - lo[1] + 1) as usize, next);
        if local == next {
            sc.sum.push([0.0; 3]);
            sc.count.push(0);
            sc.cell.push([ci, cj]);
            sc.cand.push([NO_TRI; 4]);
        }
        let a = &mut sc.sum[local as usize];
        a[0] += p[0];
        a[1] += p[1];
        a[2] += p[2];
        sc.count[local as usize] += 1;
        if tri != NO_TRI {
            let cand = &mut sc.cand[local as usize];
            for c in cand.iter_mut() {
                if *c == tri {
                    break;
                }
                if *c == NO_TRI {
                    *c = tri;
                    break;
                }
            }
        }
        out.refs.push(((gid as u32) << 2) | slot);
        out.locals.push(local);
    };
    // `upper` is 0 for the edges stored with this slab and 1 for those of the next one. A quad's
    // corners are listed around its edge; when the lower node is outside the order is reversed, so
    // every quad faces out of the solid.
    for upper in 0..2usize {
        if s + upper >= nk {
            break;
        }
        let base = inp.edge_base[s + upper];
        let kk = k + upper as i32;
        for (n, e) in inp.edges[s + upper].edges.iter().enumerate() {
            let gid = base + n;
            let flip = e.flags & 4 == 0;
            let fs = |slot: u32| if flip && slot & 1 == 1 { slot ^ 2 } else { slot };
            match e.flags & 3 {
                0 => {
                    let p = [(e.i as f64 + e.t as f64) * h, e.j as f64 * h, kk as f64 * h];
                    if upper == 0 {
                        add(e.i, e.j, gid, fs(2), p, e.tri, &mut out);
                        add(e.i, e.j - 1, gid, fs(3), p, e.tri, &mut out);
                    } else {
                        add(e.i, e.j - 1, gid, fs(0), p, e.tri, &mut out);
                        add(e.i, e.j, gid, fs(1), p, e.tri, &mut out);
                    }
                }
                1 => {
                    let p = [e.i as f64 * h, (e.j as f64 + e.t as f64) * h, kk as f64 * h];
                    if upper == 0 {
                        add(e.i - 1, e.j, gid, fs(1), p, e.tri, &mut out);
                        add(e.i, e.j, gid, fs(2), p, e.tri, &mut out);
                    } else {
                        add(e.i - 1, e.j, gid, fs(0), p, e.tri, &mut out);
                        add(e.i, e.j, gid, fs(3), p, e.tri, &mut out);
                    }
                }
                _ => {
                    if upper == 0 {
                        let p = [e.i as f64 * h, e.j as f64 * h, (kk as f64 + e.t as f64) * h];
                        add(e.i - 1, e.j - 1, gid, fs(0), p, e.tri, &mut out);
                        add(e.i, e.j - 1, gid, fs(1), p, e.tri, &mut out);
                        add(e.i, e.j, gid, fs(2), p, e.tri, &mut out);
                        add(e.i - 1, e.j, gid, fs(3), p, e.tri, &mut out);
                    }
                }
            }
        }
    }
    let nv = sc.sum.len();
    out.pos.reserve_exact(nv);
    out.tri.reserve_exact(nv);
    out.bary.reserve_exact(nv);
    let project = inp.project.clamp(0.0, 1.0) as f64;
    // The corners of the candidate triangles are scattered over memory. Fetching them for a batch
    // of vertices before any arithmetic lets the processor wait for many of them at once.
    const BATCH: usize = 16;
    let mut corners = [[None::<[[f64; 3]; 3]>; 4]; BATCH];
    for from in (0..nv).step_by(BATCH) {
        let to = (from + BATCH).min(nv);
        for v in from..to {
            for (slot, &tri) in corners[v - from].iter_mut().zip(sc.cand[v].iter()) {
                *slot = if tri == NO_TRI { None } else { inp.corners.tri_points(tri) };
            }
        }
        for v in from..to {
            let inv = 1.0 / sc.count[v] as f64;
            let mean = [sc.sum[v][0] * inv, sc.sum[v][1] * inv, sc.sum[v][2] * inv];
            // The closest point on the triangles that made this cell's crossings.
            let mut best: Option<(f64, [f64; 3], [f64; 3], u32)> = None;
            for (n, &tri) in sc.cand[v].iter().enumerate().take_while(|(_, t)| **t != NO_TRI) {
                let Some(pts) = corners[v - from][n] else { continue };
                let (q, w) = closest_on_triangle(mean, &pts);
                let d = (q[0] - mean[0]).powi(2) + (q[1] - mean[1]).powi(2) + (q[2] - mean[2]).powi(2);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, q, w, tri));
                }
            }
            let (mut p, tri, bary) = match best {
                Some((_, q, w, tri)) => (
                    [mean[0] + (q[0] - mean[0]) * project, mean[1] + (q[1] - mean[1]) * project, mean[2] + (q[2] - mean[2]) * project],
                    tri,
                    [w[1] as f32, w[2] as f32],
                ),
                None => (mean, NO_TRI, [0.0, 0.0]),
            };
            // A vertex stays inside its own cell, so neighbouring quads cannot fold over each other.
            let cell_lo = [sc.cell[v][0] as f64 * h, sc.cell[v][1] as f64 * h, k as f64 * h];
            for c in 0..3 {
                p[c] = p[c].clamp(cell_lo[c], cell_lo[c] + h);
            }
            out.pos.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            out.tri.push(tri);
            out.bary.push(bary);
        }
    }
    sc.table.clear();
    if F::NAMED {
        out.cells.extend_from_slice(&sc.cell);
    }
    out
}

/// Marks a quad corner that has no vertex.
pub(super) const NO_VERT: u32 = u32::MAX;

/// The remeshed surface.
#[derive(Default)]
pub struct Surface {
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub quads: Vec<[u32; 4]>,
    /// Source triangle each quad's lattice edge crossed, or [`NO_TRI`].
    pub quad_tri: Vec<u32>,
    /// Source triangle each vertex lies on, or [`NO_TRI`].
    pub vert_tri: Vec<u32>,
    /// Weights of each vertex on the second and third corner of its source triangle.
    pub vert_bary: Vec<[f32; 2]>,
}

/// Builds all vertices and quads from the crossing edges.
pub(super) fn build_surface(src: &Source, hits: &Hits, edges: &[SlabEdges], h: f64, project: f32) -> Surface {
    let edge_base = edge_bases(edges);
    let inp = VertInput { corners: PackedCorners { hits, tris: src.tris }, cells: AllCells, edges, edge_base: &edge_base, lo: hits.lo, h, project };
    let slabs = all_slab_verts(&inp, hits.n[0], hits.n[1]);
    let mut out = join_slabs(&slabs, edges, &edge_base);
    drop(slabs);
    adopt_orphans(&inp.corners, &mut out, h, project);
    out
}

/// The index of the first edge of each slab, with the number of edges at the end.
pub(super) fn edge_bases(edges: &[SlabEdges]) -> Vec<usize> {
    let mut base = vec![0usize; edges.len() + 1];
    for s in 0..edges.len() {
        base[s + 1] = base[s] + edges[s].edges.len();
    }
    base
}

/// [`slab_verts`] for every slab, on a lattice of `ni` by `nj` nodes a slab.
pub(super) fn all_slab_verts<C: Corners, F: Cells>(inp: &VertInput<C, F>, ni: usize, nj: usize) -> Vec<SlabVerts> {
    let nk = inp.edges.len();
    let mut slabs: Vec<SlabVerts> = Vec::with_capacity(nk);
    {
        let p = SendPtr(slabs.as_mut_ptr());
        parallel_for(nk, 1, |b, e| {
            let p = p;
            let mut sc = VertScratch::new(ni, nj);
            for s in b..e {
                unsafe { p.0.add(s).write(slab_verts(inp, s, &mut sc)) };
            }
        });
        unsafe { slabs.set_len(nk) };
    }
    slabs
}

/// Numbers the vertices of all slabs in one go and joins them into quads. A quad corner whose cell
/// got no vertex is [`NO_VERT`].
pub(super) fn join_slabs(slabs: &[SlabVerts], edges: &[SlabEdges], edge_base: &[usize]) -> Surface {
    let nk = edges.len();
    let total_quads = edge_base[nk];
    let mut vert_base = vec![0usize; nk + 1];
    for s in 0..nk {
        vert_base[s + 1] = vert_base[s] + slabs[s].pos.len();
    }
    let total_verts = vert_base[nk];
    // SAFETY: `px`, `py`, `pz`, `vert_tri`, `vert_bary`, and `quad_tri` are Copy types and every
    // element `0..total_verts` / `0..total_quads` is written across disjoint slab ranges below.
    let uninit = |len: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        unsafe { v.set_len(len) };
        v
    };
    let mut quad_tri = Vec::with_capacity(total_quads);
    let mut vert_tri = Vec::with_capacity(total_verts);
    let mut vert_bary = Vec::with_capacity(total_verts);
    unsafe {
        quad_tri.set_len(total_quads);
        vert_tri.set_len(total_verts);
        vert_bary.set_len(total_verts);
    }
    let mut out = Surface {
        px: uninit(total_verts),
        py: uninit(total_verts),
        pz: uninit(total_verts),
        quads: vec![[NO_VERT; 4]; total_quads],
        quad_tri,
        vert_tri,
        vert_bary,
    };
    {
        let (ppx, ppy, ppz) = (SendPtr(out.px.as_mut_ptr()), SendPtr(out.py.as_mut_ptr()), SendPtr(out.pz.as_mut_ptr()));
        let (pvt, pvb) = (SendPtr(out.vert_tri.as_mut_ptr()), SendPtr(out.vert_bary.as_mut_ptr()));
        let (pq, pqt) = (SendPtr(out.quads.as_mut_ptr()), SendPtr(out.quad_tri.as_mut_ptr()));
        let vert_base = &vert_base;
        parallel_for(nk, 1, |b, e| {
            let (ppx, ppy, ppz, pvt, pvb, pq, pqt) = (ppx, ppy, ppz, pvt, pvb, pq, pqt);
            for s in b..e {
                let sv = &slabs[s];
                let base = vert_base[s];
                for (n, p) in sv.pos.iter().enumerate() {
                    unsafe {
                        *ppx.0.add(base + n) = p[0];
                        *ppy.0.add(base + n) = p[1];
                        *ppz.0.add(base + n) = p[2];
                        *pvt.0.add(base + n) = sv.tri[n];
                        *pvb.0.add(base + n) = sv.bary[n];
                    }
                }
                // Each corner of each quad belongs to one cell, so to one slab: no two threads write it.
                for (&r, &l) in sv.refs.iter().zip(sv.locals.iter()) {
                    unsafe { (*pq.0.add((r >> 2) as usize))[(r & 3) as usize] = base as u32 + l };
                }
                let eb = edge_base[s];
                for (n, ed) in edges[s].edges.iter().enumerate() {
                    unsafe { *pqt.0.add(eb + n) = ed.tri };
                }
            }
        });
    }
    out
}

/// Places the vertices none of whose own crossings named a triangle. That happens where the
/// surface runs exactly along lattice lines, as on the edges of a box aligned with the lattice:
/// such a vertex is projected onto the triangles of the vertices it shares a quad with.
pub(super) fn adopt_orphans(corners: &impl Corners, out: &mut Surface, h: f64, project: f32) {
    let project = project.clamp(0.0, 1.0) as f64;
    if !out.vert_tri.contains(&NO_TRI) {
        return;
    }
    // A vertex all of whose quads cross no source triangle is on a cap over a hole. It has no
    // surface to be put on: the cap is evened out instead.
    let mut on_cap: Vec<bool> = out.vert_tri.iter().map(|&t| t == NO_TRI).collect();
    for (q, &tri) in out.quads.iter().zip(&out.quad_tri) {
        if tri != NO_TRI {
            for &v in q {
                on_cap[v as usize] = false;
            }
        }
    }
    even_caps(out, &on_cap, h);
    if project == 0.0 {
        return;
    }
    // Ring by ring, each ring reading only what the ring before it settled.
    for _ in 0..4 {
        let mut cand: Vec<(u32, u32)> = Vec::new();
        for q in &out.quads {
            if q.iter().all(|&v| out.vert_tri[v as usize] != NO_TRI) {
                continue;
            }
            for &v in q {
                if out.vert_tri[v as usize] != NO_TRI || on_cap[v as usize] {
                    continue;
                }
                cand.extend(q.iter().map(|&n| out.vert_tri[n as usize]).filter(|&t| t != NO_TRI).map(|t| (v, t)));
            }
        }
        if cand.is_empty() {
            return;
        }
        cand.sort_unstable();
        cand.dedup();
        let mut at = 0;
        while at < cand.len() {
            let v = cand[at].0 as usize;
            let p = [out.px[v] as f64, out.py[v] as f64, out.pz[v] as f64];
            let mut best: Option<(f64, [f64; 3], [f64; 3], u32)> = None;
            while at < cand.len() && cand[at].0 as usize == v {
                let tri = cand[at].1;
                at += 1;
                let Some(pts) = corners.tri_points(tri) else { continue };
                let (q, w) = closest_on_triangle(p, &pts);
                let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, q, w, tri));
                }
            }
            let Some((_, q, w, tri)) = best else { continue };
            // The unplaced vertex is in the middle of its cell, and stays in that cell.
            let mut to = [0.0f64; 3];
            for c in 0..3 {
                let cell_lo = (p[c] / h).floor() * h;
                to[c] = (p[c] + (q[c] - p[c]) * project).clamp(cell_lo, cell_lo + h);
            }
            (out.px[v], out.py[v], out.pz[v]) = (to[0] as f32, to[1] as f32, to[2] as f32);
            out.vert_tri[v] = tri;
            out.vert_bary[v] = [w[1] as f32, w[2] as f32];
        }
    }
}

/// Moves each vertex of a cap to the mean of the vertices it shares an edge with, over and over,
/// while it stays in its own lattice cell. The steps of the lattice even out into a taut sheet,
/// and the surface stays free of folds because no vertex leaves its cell.
fn even_caps(out: &mut Surface, on_cap: &[bool], h: f64) {
    let mut ids: Vec<u32> = (0..on_cap.len() as u32).filter(|&v| on_cap[v as usize]).collect();
    if ids.is_empty() {
        return;
    }
    let mut slot = vec![u32::MAX; on_cap.len()];
    for (s, &v) in ids.iter().enumerate() {
        slot[v as usize] = s as u32;
    }
    // Every vertex of a closed quad surface sees each edge neighbour from two quads.
    let mut links: Vec<(u32, u32)> = Vec::new();
    for q in &out.quads {
        for c in 0..4 {
            let v = q[c];
            if on_cap[v as usize] {
                links.push((slot[v as usize], q[(c + 1) % 4]));
                links.push((slot[v as usize], q[(c + 3) % 4]));
            }
        }
    }
    links.sort_unstable();
    links.dedup();
    let cell: Vec<[f64; 3]> = ids.iter().map(|&v| [out.px[v as usize], out.py[v as usize], out.pz[v as usize]].map(|x| (x as f64 / h).floor() * h)).collect();
    let mut next = vec![[0.0f32; 3]; ids.len()];
    for _ in 0..24 {
        let mut at = 0usize;
        for s in 0..ids.len() {
            let (mut sum, mut n) = ([0.0f64; 3], 0.0f64);
            while at < links.len() && links[at].0 as usize == s {
                let o = links[at].1 as usize;
                sum = [sum[0] + out.px[o] as f64, sum[1] + out.py[o] as f64, sum[2] + out.pz[o] as f64];
                n += 1.0;
                at += 1;
            }
            let v = ids[s] as usize;
            next[s] = if n == 0.0 {
                [out.px[v], out.py[v], out.pz[v]]
            } else {
                std::array::from_fn(|c| (sum[c] / n).clamp(cell[s][c], cell[s][c] + h) as f32)
            };
        }
        for (s, &v) in ids.iter().enumerate() {
            (out.px[v as usize], out.py[v as usize], out.pz[v as usize]) = (next[s][0], next[s][1], next[s][2]);
        }
    }
    ids.clear();
}

/// All crossing edges, slab by slab.
pub(super) fn all_edges(hits: &Hits, runs: &[SlabRuns]) -> Vec<SlabEdges> {
    par_fill(runs.len(), |s| slab_edges(hits, runs, s))
}
