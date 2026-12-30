//! Inside and outside for a surface with holes. A closed surface gives every lattice node the
//! same state whichever ray reads it. Through a hole the rays disagree, so each node is read six
//! ways, along X, Y and Z from both ends, and is inside when at least four agree. That caps a hole
//! where the rest of the surface says the solid ends, and the answer does not depend on which way
//! the hole faces.

use super::extract::{advance_hits_a, advance_hits_e};
use super::rays::{Hit, Hits, par_fill};
use super::runs::{NO_TRI, SlabRuns};

/// Whether the rays disagree somewhere, so that the nodes need a vote. The volume under the hits
/// of each axis is the same for a closed surface, apart from what the lattice rounds off; a row
/// that enters without leaving, or a surface open along one axis, changes one of the three.
pub fn needed(hits: &Hits, leaking_rows: u32) -> bool {
    if leaking_rows > 0 {
        return true;
    }
    let nk = hits.n[2];
    let per_slab: Vec<[f64; 3]> = par_fill(nk, |s| {
        let mut v = [0.0f64; 3];
        for axis in 0..3 {
            for h in hits.slab(axis, s) {
                let along = if axis == 2 { h.slab as f64 } else { h.e as f64 } + h.t as f64;
                v[axis] += if h.enters() { -along } else { along };
            }
        }
        v
    });
    let mut v = [0.0f64; 3];
    for s in &per_slab {
        for axis in 0..3 {
            v[axis] += s[axis];
        }
    }
    let (low, high) = (v[0].min(v[1]).min(v[2]), v[0].max(v[1]).max(v[2]));
    high - low > 0.002 * high.abs().max(low.abs()) + 4.0
}

/// Rows of nodes along X in one slab, each a list of the lattice edges where the state changes,
/// starting outside. Rows that are outside everywhere are left out.
#[derive(Default, Clone)]
struct Rows {
    rows_j: Vec<i32>,
    start: Vec<u32>,
    tr: Vec<i32>,
}

impl Rows {
    fn row(&mut self, j: i32, fill: impl FnOnce(&mut Vec<i32>)) {
        let begin = self.tr.len();
        fill(&mut self.tr);
        if self.tr.len() > begin {
            self.rows_j.push(j);
            self.start.push(begin as u32);
        }
    }
    #[inline]
    fn row_slice(&self, idx: usize) -> &[i32] {
        let end = self.start.get(idx + 1).map_or(self.tr.len(), |&e| e as usize);
        &self.tr[self.start[idx] as usize..end]
    }
}

/// The two readings of one axis: counted from the low end and from the high end.
type Pair = [Rows; 2];

#[inline(always)]
fn sign(h: &Hit) -> i32 {
    if h.enters() { 1 } else { -1 }
}

/// Winding counts of the rays that cross a sheet of nodes, with the state of each node from both
/// ends as bits. Node `i` of row `r` is inside from the low end when the count below it is above
/// zero, and from the high end when the count above it says so.
struct Sheet {
    nx: usize,
    words: usize,
    below: Vec<i32>,
    total: Vec<i32>,
    bits: [Vec<u64>; 2],
    /// Nodes set in each row.
    set: [Vec<u32>; 2],
}

impl Sheet {
    fn new(nx: usize, rows: usize) -> Self {
        let words = nx.div_ceil(64);
        Self {
            nx,
            words,
            below: vec![0; nx * rows],
            total: vec![0; nx * rows],
            bits: [vec![0; words * rows], vec![0; words * rows]],
            set: [vec![0; rows], vec![0; rows]],
        }
    }
    /// After the totals are in: a ray that leaves more often than it enters is inside from the
    /// high end before its first hit.
    fn start(&mut self) {
        if self.nx == 0 {
            return;
        }
        for (r, row) in self.total.chunks_exact(self.nx).enumerate() {
            let word_base = r * self.words;
            let mut row_set = 0u32;
            for (i, &tot) in row.iter().enumerate() {
                if tot < 0 {
                    self.bits[1][word_base + (i >> 6)] |= 1u64 << (i & 63);
                    row_set += 1;
                }
            }
            self.set[1][r] += row_set;
        }
    }
    #[inline]
    fn pass(&mut self, r: usize, i: usize, s: i32) {
        let cell = r * self.nx + i;
        self.below[cell] += s;
        let now = [self.below[cell] > 0, self.below[cell] - self.total[cell] > 0];
        for side in 0..2 {
            let word = &mut self.bits[side][r * self.words + i / 64];
            let mask = 1u64 << (i % 64);
            if (*word & mask != 0) != now[side] {
                *word ^= mask;
                if now[side] {
                    self.set[side][r] += 1;
                } else {
                    self.set[side][r] -= 1;
                }
            }
        }
    }
    /// The changes along row `r`. Bit `i` is node `lo + i`.
    fn changes(&self, side: usize, r: usize, lo: i32, out: &mut Vec<i32>) {
        if self.set[side][r] == 0 {
            return;
        }
        let mut before = 0u64;
        for (w, &word) in self.bits[side][r * self.words..(r + 1) * self.words].iter().enumerate() {
            let mut flips = word ^ (word << 1 | before);
            before = word >> 63;
            while flips != 0 {
                out.push(lo + w as i32 * 64 + flips.trailing_zeros() as i32 - 1);
                flips &= flips - 1;
            }
        }
        if before == 1 {
            out.push(lo + self.words as i32 * 64 - 1);
        }
    }
}

/// The X rays of one slab, read from both ends.
fn x_rows(hs: &[Hit], lo: i32, nx: usize) -> Pair {
    let mut out = Pair::default();
    let mut p = 0usize;
    while p < hs.len() {
        let j = hs[p].a;
        let end = p + hs[p..].partition_point(|h| h.a == j);
        let row = &hs[p..end];
        p = end;
        let total: i32 = row.iter().map(sign).sum();
        for side in 0..2 {
            let inside = |w: i32| if side == 0 { w > 0 } else { w - total > 0 };
            out[side].row(j, |tr| {
                let (mut w, mut state) = (0i32, inside(0));
                if state {
                    tr.push(lo - 1);
                }
                let mut q = 0usize;
                while q < row.len() {
                    let e = row[q].e;
                    while q < row.len() && row[q].e == e {
                        w += sign(&row[q]);
                        q += 1;
                    }
                    if inside(w) != state {
                        state = !state;
                        tr.push(e);
                    }
                }
                if state {
                    tr.push(lo + nx as i32 - 1);
                }
            });
        }
    }
    out
}

/// The Y rays of one slab, as rows along X.
fn y_rows(hs: &[Hit], lo: [i32; 3], n: [usize; 3]) -> Pair {
    let mut out = Pair::default();
    if hs.is_empty() {
        return out;
    }
    let mut sheet = Sheet::new(n[0], 1);
    let mut order: Vec<(i32, u32, i32)> = hs.iter().map(|h| (h.e, (h.a - lo[0]) as u32, sign(h))).collect();
    for &(_, i, s) in &order {
        sheet.total[i as usize] += s;
    }
    sheet.start();
    order.sort_unstable();
    // A ray that never leaves is inside to the end of the lattice, one that never enters from its start.
    let first = if sheet.set[1][0] > 0 { lo[1] } else { order[0].0 + 1 };
    let last = if sheet.total.iter().any(|&t| t > 0) { lo[1] + n[1] as i32 - 1 } else { order[order.len() - 1].0 + 1 };
    let mut p = 0usize;
    for j in first..=last {
        // Node `j` is past every edge below it.
        while p < order.len() && order[p].0 < j {
            sheet.pass(0, order[p].1 as usize, order[p].2);
            p += 1;
        }
        for side in 0..2 {
            out[side].row(j, |tr| sheet.changes(side, 0, lo[0], tr));
        }
    }
    out
}

/// The Z rays, as rows along X for every slab of nodes. The count runs up the slabs, so this goes
/// slab by slab in order.
fn z_rows(hits: &Hits) -> Vec<Pair> {
    let (lo, n) = (hits.lo, hits.n);
    let mut sheet = Sheet::new(n[0], n[1]);
    let cell = |h: &Hit| ((h.a - lo[1]) as usize, (h.e - lo[0]) as usize);
    for h in &hits.hits[2] {
        let (r, i) = cell(h);
        sheet.total[r * n[0] + i] += sign(h);
    }
    sheet.start();
    let mut out = Vec::with_capacity(n[2]);
    for k in 0..n[2] {
        if k > 0 {
            // Slab `k - 1` of the Z hits is the edge below node `k`.
            for h in hits.slab(2, k - 1) {
                let (r, i) = cell(h);
                sheet.pass(r, i, sign(h));
            }
        }
        let mut pair = Pair::default();
        for side in 0..2 {
            for r in 0..n[1] {
                if sheet.set[side][r] > 0 {
                    pair[side].row(lo[1] + r as i32, |tr| sheet.changes(side, r, lo[0], tr));
                }
            }
        }
        out.push(pair);
    }
    out
}

/// One slab of the solid by vote. A change of state where the swept solid has the same change
/// keeps that crossing; another takes the hit on its edge, or stands in the middle of the edge
/// with no source triangle: a cap over a hole.
fn vote_slab(swept: &SlabRuns, x: &Pair, y: &Pair, z: &Pair, hs: &[Hit]) -> (SlabRuns, u32) {
    let lists = [&x[0], &x[1], &y[0], &y[1], &z[0], &z[1]];
    let mut out = SlabRuns::default();
    let mut caps = 0u32;
    let mut list_cur = [0usize; 6];
    let mut swept_cur = 0usize;
    let mut hs_cur = 0usize;
    loop {
        let mut j = i32::MAX;
        for l in 0..6 {
            let cur = list_cur[l];
            if cur < lists[l].rows_j.len() {
                j = j.min(lists[l].rows_j[cur]);
            }
        }
        if j == i32::MAX {
            break;
        }
        let rows: [&[i32]; 6] = std::array::from_fn(|l| {
            let idx = list_cur[l];
            if idx < lists[l].rows_j.len() && lists[l].rows_j[idx] == j {
                list_cur[l] = idx + 1;
                lists[l].row_slice(idx)
            } else {
                &[]
            }
        });
        let begin = out.tr_e.len();
        let (mut at, mut votes, mut inside) = ([0usize; 6], 0u32, false);
        loop {
            let next = (0..6).filter_map(|l| rows[l].get(at[l]).copied()).min();
            let Some(e) = next else { break };
            for l in 0..6 {
                if rows[l].get(at[l]) == Some(&e) {
                    // Entries of a row alternate between entering and leaving.
                    votes = if at[l] % 2 == 0 { votes + 1 } else { votes - 1 };
                    at[l] += 1;
                }
            }
            if (votes >= 4) != inside {
                inside = !inside;
                out.tr_e.push(e);
            }
        }
        if out.tr_e.len() == begin {
            continue;
        }
        out.rows_j.push(j);
        out.row_start.push(begin as u32);
        while swept_cur < swept.rows_j.len() && swept.rows_j[swept_cur] < j {
            swept_cur += 1;
        }
        let old = if swept_cur < swept.rows_j.len() && swept.rows_j[swept_cur] == j {
            swept.row(swept_cur)
        } else {
            0..0
        };
        let old_tr = &swept.tr_e[old.clone()];
        let row = advance_hits_a(hs, &mut hs_cur, j);
        let mut old_at = 0usize;
        let mut row_cur = 0usize;
        for (nth, idx) in (begin..out.tr_e.len()).enumerate() {
            let (e, enters) = (out.tr_e[idx], nth % 2 == 0);
            while old_at < old_tr.len() && old_tr[old_at] < e {
                old_at += 1;
            }
            if old_at < old_tr.len() && old_tr[old_at] == e && (old_at % 2 == 0) == enters {
                out.tr_t.push(swept.tr_t[old.start + old_at]);
                out.tr_tri.push(swept.tr_tri[old.start + old_at]);
                continue;
            }
            let at_e = advance_hits_e(row, &mut row_cur, e);
            let hit = at_e.iter().rev().find(|h| h.enters() == enters);
            match hit {
                Some(h) => {
                    out.tr_t.push(h.t);
                    out.tr_tri.push(h.triangle());
                }
                None => {
                    caps += 1;
                    out.tr_t.push(0.5);
                    out.tr_tri.push(NO_TRI);
                }
            }
        }
    }
    out.row_start.push(out.tr_e.len() as u32);
    out.leaks = swept.leaks;
    (out, caps)
}

/// The solid by vote, in place of the swept one, and the number of crossings that cap a hole.
pub fn vote(hits: &Hits, swept: &[SlabRuns]) -> (Vec<SlabRuns>, u32) {
    let (lo, n) = (hits.lo, hits.n);
    let z = z_rows(hits);
    let slabs: Vec<(SlabRuns, u32)> = par_fill(n[2], |s| {
        let x = x_rows(hits.slab(0, s), lo[0], n[0]);
        let y = y_rows(hits.slab(1, s), lo, n);
        vote_slab(&swept[s], &x, &y, &z[s], hits.slab(0, s))
    });
    let caps = slabs.iter().map(|s| s.1).sum();
    (slabs.into_iter().map(|s| s.0).collect(), caps)
}
