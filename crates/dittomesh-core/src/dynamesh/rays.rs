//! Lattice rays: every source triangle is intersected with the lattice lines that pass through it,
//! along X, Y and Z. The hits are the only thing the remesh reads from the source geometry.

use crate::pool::parallel_for;
use std::sync::atomic::{AtomicBool, Ordering};

/// The source surface: positions and a flat triangle index list.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub px: &'a [f32],
    pub py: &'a [f32],
    pub pz: &'a [f32],
    pub tris: &'a [u32],
}


/// One crossing of a lattice line with a source triangle.
///
/// For X rays `slab` is the node index along Z, `a` the node index along Y and `e` the lattice edge
/// along X the hit falls on. For Y rays `slab` is Z, `a` is X and `e` the edge along Y. For Z rays
/// `slab` is the edge along Z, `a` is Y and `e` is X. In every case a slab's hits sort by `(a, e, t)`.
#[derive(Clone, Copy, Default, Debug)]
pub struct Hit {
    pub slab: i32,
    pub a: i32,
    pub e: i32,
    /// Where on its lattice edge the hit lies, from 0 at the lower node to just under 1.
    pub t: f32,
    /// Triangle index shifted left by one, with the low bit set when the ray enters the solid.
    pub tri: u32,
}

impl Hit {
    #[inline(always)]
    pub fn enters(&self) -> bool {
        self.tri & 1 == 1
    }
    #[inline(always)]
    pub fn triangle(&self) -> u32 {
        self.tri >> 1
    }
}

/// All hits, bucketed by slab and sorted inside each slab.
pub struct Hits {
    pub hits: [Vec<Hit>; 3],
    pub offs: [Vec<u32>; 3],
    /// Lowest lattice index of the padded bounds on each axis.
    pub lo: [i32; 3],
    /// Number of lattice indices of the padded bounds on each axis.
    pub n: [usize; 3],
    /// The source is inside out as a whole.
    pub inside_out: bool,
    /// The source vertices, packed for the stages that look triangles up again.
    pub verts: Vec<LatticeVert>,
}

/// A source vertex with its place on the lattice.
#[derive(Clone, Copy)]
pub struct LatticeVert {
    pub p: [f32; 3],
    /// Lattice index at or below each coordinate, `i32::MAX` for a vertex that is not finite.
    pub f: [i32; 3],
    /// Bit per axis: the coordinate sits exactly on the lattice.
    pub on: u32,
}

impl Hits {
    /// The corners of source triangle `t`.
    #[inline(always)]
    pub fn tri_points(&self, tris: &[u32], t: u32) -> Option<[[f64; 3]; 3]> {
        let b = t as usize * 3;
        let idx = tris.get(b..b + 3)?;
        let mut out = [[0.0f64; 3]; 3];
        for c in 0..3 {
            out[c] = self.verts.get(idx[c] as usize)?.p.map(|x| x as f64);
        }
        Some(out)
    }
    #[inline(always)]
    pub fn slab(&self, axis: usize, s: usize) -> &[Hit] {
        &self.hits[axis][self.offs[axis][s] as usize..self.offs[axis][s + 1] as usize]
    }
    pub fn total(&self) -> usize {
        self.hits.iter().map(Vec::len).sum()
    }
}

pub(super) struct SendPtr<T>(pub *mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// Fills a vector of `n` values in parallel, one call of `f` per index. The values land at their
/// index whatever thread makes them, so the result does not depend on the thread count.
pub(super) fn par_fill<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(n);
    let p = SendPtr(out.as_mut_ptr());
    parallel_for(n, 1, |a, b| {
        let p = p;
        for i in a..b {
            unsafe { p.0.add(i).write(f(i)) };
        }
    });
    unsafe { out.set_len(n) };
    out
}

#[inline(always)]
fn orient(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

/// Last lattice index whose coordinate is at or below `x`. A node coordinate is an index times
/// the voxel size in double precision, which is exact for the index range in use.
#[inline(always)]
pub fn lattice_floor(x: f64, h: f64, inv_h: f64) -> i32 {
    let mut i = (x * inv_h).floor() as i64;
    while (i as f64) * h > x {
        i -= 1;
    }
    while ((i + 1) as f64) * h <= x {
        i += 1;
    }
    i as i32
}

/// Precomputed edge orientation state for bit-exact, branch-free `left_of` inside `emit_axis`.
#[derive(Clone, Copy)]
struct CanonicalEdge {
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    fwd: bool,
    want_ge: bool,
}

impl CanonicalEdge {
    #[inline(always)]
    fn new(ax: f64, ay: f64, bx: f64, by: f64, ccw: bool) -> Self {
        let fwd = (ax, ay) < (bx, by);
        let (ox, oy, dx, dy) = if fwd { (ax, ay, bx - ax, by - ay) } else { (bx, by, ax - bx, ay - by) };
        Self { ox, oy, dx, dy, fwd, want_ge: fwd == ccw }
    }

    #[inline(always)]
    fn row_term(&self, pv: f64) -> f64 {
        self.dx * (pv - self.oy)
    }

    #[inline(always)]
    fn eval(&self, row: f64, pu: f64) -> Option<f64> {
        let c = row - self.dy * (pu - self.ox);
        let pass = if self.want_ge { c >= 0.0 } else { c < 0.0 };
        if pass { Some(if self.fwd { c } else { -c }) } else { None }
    }
}

/// Crossings of one triangle with the lattice lines along `axis`. `(u, v)` are the two other axes
/// in cyclic order, so the sign of the projected area is the sign of the normal along `axis`.
/// `lo` and `hi` are the first and last lattice index inside the triangle's bounds on each axis.
#[inline(always)]
fn emit_axis(axis: usize, p: &[[f64; 3]; 3], lo: [i32; 3], hi: [i32; 3], tri: u32, h: f64, inv_h: f64, out: &mut Vec<Hit>) {
    let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
    let (au, av) = (p[0][ua], p[0][va]);
    let (bu, bv) = (p[1][ua], p[1][va]);
    let (cu, cv) = (p[2][ua], p[2][va]);
    let area = orient(au, av, bu, bv, cu, cv);
    if area == 0.0 || !area.is_finite() {
        return;
    }
    let ccw = area > 0.0;
    let e0 = CanonicalEdge::new(au, av, bu, bv, ccw);
    let e1 = CanonicalEdge::new(bu, bv, cu, cv, ccw);
    let e2 = CanonicalEdge::new(cu, cv, au, av, ccw);
    let (xa, xb, xc) = (p[0][axis], p[1][axis], p[2][axis]);
    let (xmin, xmax) = (xa.min(xb).min(xc), xa.max(xb).max(xc));
    let tri_packed = (tri << 1) | u32::from(!ccw);
    let narrow_u = hi[ua] - lo[ua] >= 8;
    let clip_edges = if narrow_u {
        [(au, av, bu, bv), (bu, bv, cu, cv), (cu, cv, au, av)].map(|(p0u, p0v, p1u, p1v)| {
            let slope = if p0v == p1v { 0.0 } else { (p1u - p0u) / (p1v - p0v) };
            (p0u, p0v, p1u, p1v, slope)
        })
    } else {
        [(0.0, 0.0, 0.0, 0.0, 0.0); 3]
    };
    for iv in lo[va]..=hi[va] {
        let pv = iv as f64 * h;
        let (iu_lo, iu_hi) = if narrow_u {
            let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
            for (p0u, p0v, p1u, p1v, slope) in clip_edges {
                if (p0v <= pv && pv <= p1v) || (p1v <= pv && pv <= p0v) {
                    if p0v == p1v {
                        u_min = u_min.min(p0u.min(p1u));
                        u_max = u_max.max(p0u.max(p1u));
                    } else {
                        let u = p0u + (pv - p0v) * slope;
                        u_min = u_min.min(u);
                        u_max = u_max.max(u);
                    }
                }
            }
            if u_min <= u_max {
                (((u_min * inv_h).floor() as i32 - 1).max(lo[ua]), ((u_max * inv_h).ceil() as i32 + 1).min(hi[ua]))
            } else {
                (lo[ua], hi[ua])
            }
        } else {
            (lo[ua], hi[ua])
        };
        let row0 = e0.row_term(pv);
        let row1 = e1.row_term(pv);
        let row2 = e2.row_term(pv);
        for iu in iu_lo..=iu_hi {
            let pu = iu as f64 * h;
            let Some(w_c) = e0.eval(row0, pu) else { continue };
            let Some(w_a) = e1.eval(row1, pu) else { continue };
            let Some(w_b) = e2.eval(row2, pu) else { continue };
            let sum = w_a + w_b + w_c;
            let x = if sum != 0.0 { (w_a * xa + w_b * xb + w_c * xc) / sum } else { xa };
            let x = x.clamp(xmin, xmax);
            let e = lattice_floor(x, h, inv_h);
            let t = (((x - e as f64 * h) * inv_h) as f32).clamp(0.0, 0.999_999_9);
            // A triangle whose normal points along the ray is left behind: the ray leaves the solid.
            out.push(match axis {
                0 => Hit { slab: iv, a: iu, e, t, tri: tri_packed },
                1 => Hit { slab: iu, a: iv, e, t, tri: tri_packed },
                _ => Hit { slab: e, a: iv, e: iu, t, tri: tri_packed },
            });
        }
    }
}

/// A vertex with its place on the lattice, or `None` when it is not finite or so far out that its
/// index would not fit the lattice maths.
#[inline(always)]
fn lattice_vert(p: [f32; 3], h: f64, inv_h: f64) -> Option<LatticeVert> {
    let pd = p.map(|x| x as f64);
    if !pd.iter().all(|x| x.is_finite() && (x * inv_h).abs() < 5.0e8) {
        return None;
    }
    let (mut f, mut on) = ([0i32; 3], 0u32);
    for a in 0..3 {
        f[a] = lattice_floor(pd[a], h, inv_h);
        on |= u32::from(f[a] as f64 * h == pd[a]) << a;
    }
    Some(LatticeVert { p, f, on })
}

/// First and last lattice index inside the bounds of a triangle on each axis.
#[inline(always)]
fn index_bounds(v: [&LatticeVert; 3]) -> ([i32; 3], [i32; 3]) {
    let ceil = |v: &LatticeVert, x: usize| v.f[x] + i32::from(v.on >> x & 1 == 0);
    (
        [0, 1, 2].map(|x| ceil(v[0], x).min(ceil(v[1], x)).min(ceil(v[2], x))),
        [0, 1, 2].map(|x| v[0].f[x].max(v[1].f[x]).max(v[2].f[x])),
    )
}

/// Adds the hits of source triangle `t` with the lattice lines along the first `axes` axes, the
/// same ones [`cast`] finds for it in a source that is not inside out.
pub(super) fn cast_triangle(src: &Source, t: u32, h: f64, inv_h: f64, axes: usize, out: &mut [Vec<Hit>; 3]) {
    let corners = [0, 1, 2].map(|c| source_vert(src, src.tris[t as usize * 3 + c], h, inv_h));
    if let [Some(a), Some(b), Some(c)] = &corners {
        cast_corners([a, b, c], t, h, inv_h, axes, out);
    }
}

/// [`cast_triangle`] for the two triangles `(0, 1, 2)` and `(0, 2, 3)` of the quad in face slot `q`.
pub(super) fn cast_quad(src: &Source, q: u32, h: f64, inv_h: f64, axes: usize, out: &mut [Vec<Hit>; 3]) {
    let corners = [0, 1, 2, 5].map(|c| source_vert(src, src.tris[q as usize * 6 + c], h, inv_h));
    if let [Some(a), Some(b), Some(c), Some(d)] = &corners {
        cast_corners([a, b, c], q * 2, h, inv_h, axes, out);
        cast_corners([a, c, d], q * 2 + 1, h, inv_h, axes, out);
    }
}

#[inline(always)]
fn source_vert(src: &Source, v: u32, h: f64, inv_h: f64) -> Option<LatticeVert> {
    let v = v as usize;
    lattice_vert([*src.px.get(v)?, *src.py.get(v)?, *src.pz.get(v)?], h, inv_h)
}

#[inline(always)]
fn cast_corners(v: [&LatticeVert; 3], t: u32, h: f64, inv_h: f64, axes: usize, out: &mut [Vec<Hit>; 3]) {
    let (lo, hi) = index_bounds(v);
    let p = v.map(|v| v.p.map(|x| x as f64));
    let on = [lo[0] <= hi[0], lo[1] <= hi[1], lo[2] <= hi[2]];
    for axis in 0..axes {
        if on[(axis + 1) % 3] && on[(axis + 2) % 3] {
            emit_axis(axis, &p, lo, hi, t, h, inv_h, &mut out[axis]);
        }
    }
}

/// About how many hits [`cast`] finds on `count` triangles, `tri` naming each: a lattice line for
/// every `h` by `h` of what a triangle covers seen along each axis. Allocates next to nothing, so
/// it can tell beforehand whether the hits would fit in memory.
pub(super) fn expected_hits(src: &Source, h: f32, count: usize, tri: impl Fn(usize) -> u32 + Sync) -> u64 {
    const CHUNK: usize = 16384;
    let at = |v: u32| -> Option<[f64; 3]> {
        let v = v as usize;
        Some([*src.px.get(v)? as f64, *src.py.get(v)? as f64, *src.pz.get(v)? as f64])
    };
    let twice: Vec<f64> = par_fill(count.div_ceil(CHUNK), |c| {
        let mut sum = 0.0;
        for t in c * CHUNK..((c + 1) * CHUNK).min(count) {
            let t = tri(t) as usize * 3;
            let [Some(a), Some(b), Some(c)] = [0, 1, 2].map(|k| at(src.tris[t + k])) else { continue };
            let (u, v) = ([0, 1, 2].map(|x| b[x] - a[x]), [0, 1, 2].map(|x| c[x] - a[x]));
            let covered = (u[1] * v[2] - u[2] * v[1]).abs() + (u[2] * v[0] - u[0] * v[2]).abs() + (u[0] * v[1] - u[1] * v[0]).abs();
            if covered.is_finite() {
                sum += covered;
            }
        }
        sum
    });
    (twice.iter().sum::<f64>() * 0.5 / (h as f64 * h as f64)) as u64
}

/// The order of the hits of one slab.
#[inline(always)]
pub(super) fn hit_order(x: &Hit, y: &Hit) -> std::cmp::Ordering {
    (x.a, x.e).cmp(&(y.a, y.e)).then(x.t.total_cmp(&y.t)).then(x.tri.cmp(&y.tri))
}

/// Casts the lattice rays of voxel size `h` through the source. Returns `None` when cancelled or
/// when the source has no finite vertex.
pub fn cast(src: &Source, h: f32, cancel: Option<&AtomicBool>) -> Option<Hits> {
    let hd = h as f64;
    let inv_h = 1.0 / hd;
    let vc = src.px.len().min(src.py.len()).min(src.pz.len());
    let tc = src.tris.len() / 3;
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

    // One record per vertex, so a triangle reads three cache lines: the position, the lattice index
    // at or below each coordinate, and which coordinates sit exactly on the lattice.
    const VCHUNK: usize = 16384;
    let mut verts: Vec<LatticeVert> = Vec::with_capacity(vc);
    // SAFETY: `LatticeVert` is `Copy`; every slot `0..vc` is initialized in `par_fill` below.
    unsafe { verts.set_len(vc) };
    let v_bounds: Vec<([i32; 3], [i32; 3])> = {
        let pv = SendPtr(verts.as_mut_ptr());
        par_fill(vc.div_ceil(VCHUNK), |c| {
            let pv = pv;
            let b = c * VCHUNK;
            let e = (b + VCHUNK).min(vc);
            let mut llo = [i32::MAX; 3];
            let mut lhi = [i32::MIN; 3];
            for v in b..e {
                let vert = lattice_vert([src.px[v], src.py[v], src.pz[v]], hd, inv_h)
                    .unwrap_or(LatticeVert { p: [0.0; 3], f: [i32::MAX; 3], on: 0 });
                if vert.f[0] != i32::MAX {
                    for a in 0..3 {
                        llo[a] = llo[a].min(vert.f[a]);
                        lhi[a] = lhi[a].max(vert.f[a]);
                    }
                }
                unsafe { *pv.0.add(v) = vert };
            }
            (llo, lhi)
        })
    };
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for (llo, lhi) in v_bounds {
        if llo[0] != i32::MAX {
            for a in 0..3 {
                lo[a] = lo[a].min(llo[a]);
                hi[a] = hi[a].max(lhi[a]);
            }
        }
    }
    if lo[0] == i32::MAX || cancelled() {
        return None;
    }
    // Two spare indices on each side stay empty, so no stage needs an edge case at the bounds.
    let lo = lo.map(|x| x - 2);
    let n = [0, 1, 2].map(|a| (hi[a] + 3 - lo[a] + 1) as usize);
    let nk = n[2];
    // The volume under an open surface depends on where it is measured from. From its own middle,
    // the sign does not depend on where the mesh stands.
    let middle = [0, 1, 2].map(|a| (lo[a] as f64 + (n[a] - 1) as f64 * 0.5) * hd);

    // Fixed chunks of triangles, so the hits do not depend on the thread count.
    const CHUNK: usize = 8192;
    let verts_ref = &verts;
    let chunks: Vec<([Vec<Hit>; 3], f64)> = par_fill(tc.div_ceil(CHUNK), |c| {
        let mut out: [Vec<Hit>; 3] = Default::default();
        let mut vol6 = 0.0f64;
        if cancelled() {
            return (out, vol6);
        }
        for t in c * CHUNK..((c + 1) * CHUNK).min(tc) {
            let (a, b, cc) = (src.tris[t * 3] as usize, src.tris[t * 3 + 1] as usize, src.tris[t * 3 + 2] as usize);
            if a >= vc || b >= vc || cc >= vc {
                continue;
            }
            let (va, vb, vcc) = (&verts_ref[a], &verts_ref[b], &verts_ref[cc]);
            if va.f[0] == i32::MAX || vb.f[0] == i32::MAX || vcc.f[0] == i32::MAX {
                continue;
            }
            let (lo_t, hi_t) = index_bounds([va, vb, vcc]);
            let p = [va.p.map(|x| x as f64), vb.p.map(|x| x as f64), vcc.p.map(|x| x as f64)];
            let q = p.map(|p| [p[0] - middle[0], p[1] - middle[1], p[2] - middle[2]]);
            vol6 += q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0])
                + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
            // A triangle smaller than a voxel usually has no lattice line through it.
            let on = [lo_t[0] <= hi_t[0], lo_t[1] <= hi_t[1], lo_t[2] <= hi_t[2]];
            for axis in 0..3 {
                if on[(axis + 1) % 3] && on[(axis + 2) % 3] {
                    emit_axis(axis, &p, lo_t, hi_t, t as u32, hd, inv_h, &mut out[axis]);
                }
            }
        }
        (out, vol6)
    });
    if cancelled() {
        return None;
    }
    // A mesh that is inside out as a whole has negative volume: every ray then reads the other way.
    let inside_out = chunks.iter().map(|c| c.1).sum::<f64>() < 0.0;
    let flip = u32::from(inside_out);

    // Bucket by slab with a count, a prefix sum and a fill, then sort each slab.
    let mut hits: [Vec<Hit>; 3] = Default::default();
    let mut offs: [Vec<u32>; 3] = Default::default();
    let n_chunks = chunks.len();
    let slab_lo = lo[2];
    let parallel_bucket = n_chunks > 1 && nk > 0 && n_chunks.saturating_mul(nk) <= (1 << 20);
    for axis in 0..3 {
        if parallel_bucket {
            let mut chunk_counts = vec![0u32; n_chunks * nk];
            let cc_ptr = SendPtr(chunk_counts.as_mut_ptr());
            let chunks_ref = &chunks;
            parallel_for(n_chunks, 1, |b, e| {
                let cc_ptr = cc_ptr;
                for ci in b..e {
                    // SAFETY: disjoint `[ci * nk .. (ci + 1) * nk)` per chunk.
                    let row = unsafe { std::slice::from_raw_parts_mut(cc_ptr.0.add(ci * nk), nk) };
                    for hit in &chunks_ref[ci].0[axis] {
                        row[(hit.slab - slab_lo) as usize] += 1;
                    }
                }
            });
            let mut counts = vec![0u32; nk + 1];
            let mut running = 0u32;
            for s in 0..nk {
                counts[s] = running;
                for ci in 0..n_chunks {
                    let c = chunk_counts[ci * nk + s];
                    chunk_counts[ci * nk + s] = running;
                    running += c;
                }
            }
            counts[nk] = running;
            let total = running as usize;
            let mut flat: Vec<Hit> = Vec::with_capacity(total);
            // SAFETY: `Hit` is `Copy`; every slot in `0..total` is written once by its owning chunk below.
            unsafe { flat.set_len(total) };
            let flat_ptr = SendPtr(flat.as_mut_ptr());
            let offs_ptr = SendPtr(chunk_counts.as_mut_ptr());
            parallel_for(n_chunks, 1, |b, e| {
                let (flat_ptr, offs_ptr) = (flat_ptr, offs_ptr);
                for ci in b..e {
                    // SAFETY: disjoint `[ci * nk .. (ci + 1) * nk)` cursor slice and disjoint output spans in `flat`.
                    let cur = unsafe { std::slice::from_raw_parts_mut(offs_ptr.0.add(ci * nk), nk) };
                    for hit in &chunks_ref[ci].0[axis] {
                        let s = (hit.slab - slab_lo) as usize;
                        let dst = cur[s] as usize;
                        cur[s] += 1;
                        unsafe { flat_ptr.0.add(dst).write(Hit { tri: hit.tri ^ flip, ..*hit }) };
                    }
                }
            });
            hits[axis] = flat;
            offs[axis] = counts;
        } else {
            let mut counts = vec![0u32; nk + 1];
            for ch in &chunks {
                for hit in &ch.0[axis] {
                    counts[(hit.slab - slab_lo) as usize + 1] += 1;
                }
            }
            for s in 0..nk {
                counts[s + 1] += counts[s];
            }
            let total = counts[nk] as usize;
            let mut flat: Vec<Hit> = Vec::with_capacity(total);
            // SAFETY: `Hit` is `Copy`; every slot in `0..total` is written once below.
            unsafe { flat.set_len(total) };
            let mut cur = counts.clone();
            for ch in &chunks {
                for hit in &ch.0[axis] {
                    let s = (hit.slab - slab_lo) as usize;
                    flat[cur[s] as usize] = Hit { tri: hit.tri ^ flip, ..*hit };
                    cur[s] += 1;
                }
            }
            hits[axis] = flat;
            offs[axis] = counts;
        }
    }
    drop(chunks);
    {
        let ptrs = [0, 1, 2].map(|a| SendPtr(hits[a].as_mut_ptr()));
        let offs = &offs;
        parallel_for(3 * nk, 1, |b, e| {
            let ptrs = ptrs;
            for idx in b..e {
                let (axis, s) = (idx / nk, idx % nk);
                let (o0, o1) = (offs[axis][s] as usize, offs[axis][s + 1] as usize);
                let slice = unsafe { std::slice::from_raw_parts_mut(ptrs[axis].0.add(o0), o1 - o0) };
                slice.sort_unstable_by(hit_order);
            }
        });
    }
    if cancelled() {
        return None;
    }
    Some(Hits { hits, offs, lo, n, inside_out, verts })
}
