//! The solid as runs: for every lattice row along X, the lattice edges where the row passes from
//! outside to inside and back. The runs are the only source of node signs, so everything built
//! from them is one consistent solid.

use super::rays::{Hit, Hits, par_fill};

/// Marks a crossing with no source triangle: a node filled by the sign repair, or a cap over a hole.
pub const NO_TRI: u32 = u32::MAX;

/// The runs of one slab (one lattice index along Z).
#[derive(Default, Clone)]
pub struct SlabRuns {
    /// Row indices along Y that have at least one run, ascending.
    pub rows_j: Vec<i32>,
    /// Start of each row in the transition arrays, with one extra entry at the end.
    pub row_start: Vec<u32>,
    /// Lattice edge of each transition: node `e` has the state before it, node `e + 1` the state
    /// after. Even transitions of a row go from outside to inside.
    pub tr_e: Vec<i32>,
    /// Where on the edge the surface crosses.
    pub tr_t: Vec<f32>,
    /// The source triangle crossed, or [`NO_TRI`].
    pub tr_tri: Vec<u32>,
    /// Rows whose winding count did not return to zero.
    pub leaks: u32,
}

impl SlabRuns {
    pub fn empty() -> Self {
        Self { row_start: vec![0], ..Default::default() }
    }
    #[inline(always)]
    pub fn row(&self, idx: usize) -> std::ops::Range<usize> {
        self.row_start[idx] as usize..self.row_start[idx + 1] as usize
    }
    /// The transitions of row `j`, empty when the row has none.
    #[inline]
    pub fn row_of(&self, j: i32) -> &[i32] {
        match self.rows_j.binary_search(&j) {
            Ok(idx) => &self.tr_e[self.row(idx)],
            Err(_) => &[],
        }
    }
    pub fn bytes(&self) -> usize {
        self.rows_j.len() * 4 + self.row_start.len() * 4 + self.tr_e.len() * 12
    }
}

/// Sweeps the X hits of one slab with a winding count. Nodes with a count above zero are inside,
/// so overlapping shells join and a shell inside another with opposite facing stays a cavity.
pub fn sweep_slab(hs: &[Hit]) -> SlabRuns {
    let mut r = SlabRuns::default();
    let mut p = 0usize;
    while p < hs.len() {
        let j = hs[p].a;
        let row_begin = r.tr_e.len();
        r.rows_j.push(j);
        r.row_start.push(row_begin as u32);
        let mut w = 0i32;
        while p < hs.len() && hs[p].a == j {
            let e = hs[p].e;
            let before = w > 0;
            let mut cur = before;
            let mut change = hs[p];
            while p < hs.len() && hs[p].a == j && hs[p].e == e {
                w += if hs[p].enters() { 1 } else { -1 };
                if (w > 0) != cur {
                    cur = w > 0;
                    change = hs[p];
                }
                p += 1;
            }
            if cur != before {
                r.tr_e.push(e);
                r.tr_t.push(change.t);
                r.tr_tri.push(change.triangle());
            }
        }
        if w != 0 {
            r.leaks += 1;
        }
        // A row that ends inside has lost a crossing. Close it where it last entered.
        if (r.tr_e.len() - row_begin) % 2 == 1 {
            r.tr_e.pop();
            r.tr_t.pop();
            r.tr_tri.pop();
        }
        if r.tr_e.len() == row_begin {
            r.rows_j.pop();
            r.row_start.pop();
        }
    }
    r.row_start.push(r.tr_e.len() as u32);
    r
}

pub fn sweep(hits: &Hits) -> Vec<SlabRuns> {
    par_fill(hits.n[2], |s| sweep_slab(hits.slab(0, s)))
}

/// Calls `f(i, a_inside)` for every node index where the two rows differ.
#[inline]
pub fn xor_runs(a: &[i32], b: &[i32], mut f: impl FnMut(i32, bool)) {
    let (mut ia, mut ib) = (0usize, 0usize);
    let (mut sa, mut sb) = (false, false);
    let mut prev = i32::MIN;
    loop {
        let na = if ia < a.len() { a[ia] } else { i32::MAX };
        let nb = if ib < b.len() { b[ib] } else { i32::MAX };
        let next = na.min(nb);
        if next == i32::MAX {
            break;
        }
        if sa != sb {
            // The nodes after the edge `prev`, up to the node before the edge `next`.
            for i in prev + 1..=next {
                f(i, sa);
            }
        }
        if na == next {
            sa = !sa;
            ia += 1;
        }
        if nb == next {
            sb = !sb;
            ib += 1;
        }
        prev = next;
    }
}

/// Finds all X-face saddle nodes across the four sorted transition rows `(a, b, c, d)` corresponding
/// to `(j, k)`, `(j + 1, k)`, `(j, k + 1)`, `(j + 1, k + 1)` in O(|a| + |b| + |c| + |d|) via a
/// 4-way merge instead of per-node binary searches.
#[inline]
fn saddle_across_x(a: &[i32], b: &[i32], c: &[i32], d: &[i32], s: u32, j: i32, out: &mut Vec<(u32, i32, i32)>) {
    if (a.is_empty() && b.is_empty()) || (c.is_empty() && d.is_empty()) {
        return;
    }
    let (mut ia, mut ib, mut ic, mut id) = (0usize, 0usize, 0usize, 0usize);
    let (mut sa, mut sb, mut sc, mut sd) = (false, false, false, false);
    let mut prev = i32::MIN;
    loop {
        let na = if ia < a.len() { a[ia] } else { i32::MAX };
        let nb = if ib < b.len() { b[ib] } else { i32::MAX };
        let nc = if ic < c.len() { c[ic] } else { i32::MAX };
        let nd = if id < d.len() { d[id] } else { i32::MAX };
        let next = na.min(nb).min(nc).min(nd);
        if next == i32::MAX {
            break;
        }
        if sa != sb && sa == sd && sa != sc {
            let row_j = if sa { j + 1 } else { j };
            for i in prev + 1..=next {
                out.push((s, row_j, i));
            }
        }
        if na == next {
            sa = !sa;
            ia += 1;
        }
        if nb == next {
            sb = !sb;
            ib += 1;
        }
        if nc == next {
            sc = !sc;
            ic += 1;
        }
        if nd == next {
            sd = !sd;
            id += 1;
        }
        prev = next;
    }
}

/// Calls `f(i, low_inside)` where both rows have a transition at edge `i` in opposite directions:
/// the four nodes of that lattice face alternate. `low_inside` is the state of node `i` in row `a`.
#[inline]
fn saddle_between(a: &[i32], b: &[i32], mut f: impl FnMut(i32, bool)) {
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < a.len() && ib < b.len() {
        if a[ia] < b[ib] {
            ia += 1;
        } else if b[ib] < a[ia] {
            ib += 1;
        } else {
            if ia % 2 != ib % 2 {
                f(a[ia], ia % 2 == 1);
            }
            ia += 1;
            ib += 1;
        }
    }
}

/// A lattice face whose four nodes alternate would give an edge shared by four quads. Fills one
/// outside node of each such face until none is left, and returns how many nodes were filled.
/// Filling only grows the solid, so the passes end.
pub fn fix_saddles(runs: &mut [SlabRuns]) -> usize {
    let nk = runs.len();
    let mut total = 0usize;
    for _pass in 0..64 {
        let ro: &[SlabRuns] = runs;
        // Nodes to fill, found on the frozen solid: (slab, j, i).
        let found: Vec<Vec<(u32, i32, i32)>> = par_fill(nk, |s| {
            let mut out = Vec::new();
            let r = &ro[s];
            if r.rows_j.is_empty() && (s + 1 >= nk || ro[s + 1].rows_j.is_empty()) {
                return out;
            }
            // Faces in the slab: rows j and j + 1.
            for idx in 0..r.rows_j.len().saturating_sub(1) {
                if r.rows_j[idx + 1] != r.rows_j[idx] + 1 {
                    continue;
                }
                saddle_between(&r.tr_e[r.row(idx)], &r.tr_e[r.row(idx + 1)], |i, low_in| {
                    out.push((s as u32, r.rows_j[idx], if low_in { i + 1 } else { i }));
                });
            }
            let Some(up) = ro.get(s + 1) else { return out };
            // Faces between this slab and the next, along X: row j here and row j above.
            let (mut ia, mut ib) = (0usize, 0usize);
            while ia < r.rows_j.len() && ib < up.rows_j.len() {
                let (ja, jb) = (r.rows_j[ia], up.rows_j[ib]);
                if ja < jb {
                    ia += 1;
                } else if jb < ja {
                    ib += 1;
                } else {
                    saddle_between(&r.tr_e[r.row(ia)], &up.tr_e[up.row(ib)], |i, low_in| {
                        out.push((s as u32, ja, if low_in { i + 1 } else { i }));
                    });
                    ia += 1;
                    ib += 1;
                }
            }
            // Faces across X: nodes (j, k), (j + 1, k), (j, k + 1), (j + 1, k + 1) at one i.
            let mut js: Vec<i32> = Vec::with_capacity((r.rows_j.len() + up.rows_j.len()) * 2);
            for &j in r.rows_j.iter().chain(up.rows_j.iter()) {
                js.push(j - 1);
                js.push(j);
            }
            js.sort_unstable();
            js.dedup();
            let (mut ir, mut iu) = (0usize, 0usize);
            for &j in &js {
                while ir < r.rows_j.len() && r.rows_j[ir] < j {
                    ir += 1;
                }
                while iu < up.rows_j.len() && up.rows_j[iu] < j {
                    iu += 1;
                }
                let a: &[i32] = if ir < r.rows_j.len() && r.rows_j[ir] == j { &r.tr_e[r.row(ir)] } else { &[] };
                let b_idx = if ir < r.rows_j.len() && r.rows_j[ir] == j { ir + 1 } else { ir };
                let b: &[i32] = if b_idx < r.rows_j.len() && r.rows_j[b_idx] == j + 1 { &r.tr_e[r.row(b_idx)] } else { &[] };
                let c: &[i32] = if iu < up.rows_j.len() && up.rows_j[iu] == j { &up.tr_e[up.row(iu)] } else { &[] };
                let d_idx = if iu < up.rows_j.len() && up.rows_j[iu] == j { iu + 1 } else { iu };
                let d: &[i32] = if d_idx < up.rows_j.len() && up.rows_j[d_idx] == j + 1 { &up.tr_e[up.row(d_idx)] } else { &[] };
                saddle_across_x(a, b, c, d, s as u32, j, &mut out);
            }
            out
        });
        let mut fills: Vec<(u32, i32, i32)> = found.into_iter().flatten().collect();
        if fills.is_empty() {
            break;
        }
        fills.sort_unstable();
        fills.dedup();
        total += fills.len();
        let mut p = 0usize;
        while p < fills.len() {
            let s = fills[p].0 as usize;
            let mut q = p;
            while q < fills.len() && fills[q].0 as usize == s {
                q += 1;
            }
            fill_nodes(&mut runs[s], &fills[p..q]);
            p = q;
        }
    }
    total
}

/// Makes the listed outside nodes of one slab inside. `fills` is sorted by `(j, i)`.
pub fn fill_nodes(r: &mut SlabRuns, fills: &[(u32, i32, i32)]) {
    let mut out = SlabRuns { leaks: r.leaks, ..Default::default() };
    let (mut fp, mut idx) = (0usize, 0usize);
    let mut row: Vec<(i32, f32, u32)> = Vec::new();
    while idx < r.rows_j.len() || fp < fills.len() {
        let jr = if idx < r.rows_j.len() { r.rows_j[idx] } else { i32::MAX };
        let jf = if fp < fills.len() { fills[fp].1 } else { i32::MAX };
        let j = jr.min(jf);
        row.clear();
        if jr == j {
            for q in r.row(idx) {
                row.push((r.tr_e[q], r.tr_t[q], r.tr_tri[q]));
            }
            idx += 1;
        }
        while fp < fills.len() && fills[fp].1 == j {
            let i = fills[fp].2;
            fp += 1;
            // Node i sits between the edges i - 1 and i. Its state flips when both get or lose a
            // transition. A new transition has no crossing of its own: the surface is put right
            // beside the filled node.
            for (e, t) in [(i - 1, 0.999_f32), (i, 0.001_f32)] {
                match row.binary_search_by(|x| x.0.cmp(&e)) {
                    Ok(pos) => {
                        row.remove(pos);
                    }
                    Err(pos) => row.insert(pos, (e, t, NO_TRI)),
                }
            }
        }
        if !row.is_empty() {
            out.rows_j.push(j);
            out.row_start.push(out.tr_e.len() as u32);
            for &(e, t, tri) in &row {
                out.tr_e.push(e);
                out.tr_t.push(t);
                out.tr_tri.push(tri);
            }
        }
    }
    out.row_start.push(out.tr_e.len() as u32);
    *r = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inside_at_ref(tr: &[i32], i: i32) -> bool {
        tr.partition_point(|&e| e < i) % 2 == 1
    }

    #[test]
    fn saddle_across_x_matches_reference_exhaustively() {
        let cases: [&[i32]; 6] = [
            &[],
            &[0, 5],
            &[0, 3, 6, 10],
            &[2, 5, 8, 12],
            &[-4, -1, 2, 7],
            &[1, 2, 3, 4, 5, 6],
        ];
        for a in cases {
            for b in cases {
                for c in cases {
                    for d in cases {
                        let mut expected = Vec::new();
                        xor_runs(a, b, |i, a_in| {
                            if a_in == inside_at_ref(d, i) && a_in != inside_at_ref(c, i) {
                                expected.push((3u32, if a_in { 8 } else { 7 }, i));
                            }
                        });
                        let mut got = Vec::new();
                        saddle_across_x(a, b, c, d, 3u32, 7, &mut got);
                        assert_eq!(got, expected, "mismatch for a={a:?} b={b:?} c={c:?} d={d:?}");
                    }
                }
            }
        }
    }
}
