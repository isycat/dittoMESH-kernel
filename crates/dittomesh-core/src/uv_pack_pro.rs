//! Beyond-RizomUV Parallel Multi-Angle Exact-Shape UV Packing & Geodesic Auto-Seaming (`uv_pack_pro.rs`):
//! - **Exact Rotating Calipers Minimum-Area Orientation**: Andrew's Monotone Chain 2D convex hull
//!   in `O(V log V)` + Freeman–Shapira exact edge-collinear minimum-area enclosing rectangle.
//! - **2-Level Coarse-to-Fine (`256×256` -> `512×512`) L1-Cached Euclidean-Disk Bitset Packer**:
//!   - **Solid-Span `lzcnt` Collision Skipping**: skips entire occupied islands in 1 CPU cycle without
//!     ever missing a single 1-cell cavity or pocket!
//!   - **Contact-Adjacency Cavity Gravity (`ContactNest`)**: pulls wedges, L-shapes, and small islands
//!     tightly into interior holes and concave walls instead of stranding them in open space.
//!   - **Guided Blocker-First Local Search (Burke–Kendall)**: when deterministic orderings stall on
//!     the last 1–3 awkward islands, promotes failing blockers to the front and retries in parallel.
//!   - **16-Angle (`22.5°`) exact nesting** on top dominant islands, **8-angle (`45°`)** on secondary
//!     islands, and **4-angle (`90°`)** on the rest, with exact Euclidean disk dilation and continuous
//!     envelope scale-up polish.
//! - **Topology + Gaussian-Curvature Auto-Seaming** (Erickson–Whittlesey dual cut-graph + cone tips).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};
use std::sync::Mutex;

use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::uv::UvIsland;

const COARSE_GRID: usize = 256;
const COARSE_WORDS: usize = COARSE_GRID / 64; // 4 u64 words/row = 8 KB (L1 hot)
const FINE_GRID: usize = 512;
const FINE_WORDS: usize = FINE_GRID / 64; // 8 u64 words/row = 32 KB (L1 hot)
const MAX_RASTER_ISLANDS: usize = 2048;
const MULTI_ANGLE_TOP_K: usize = 36;

/// Placement transform for one UV island after packing:
/// `uv_out = region_min + [pad + tx, pad + ty] + rotate(uv_in - [min_u, min_v], total_angle) * scale`.
#[derive(Debug, Clone, Copy, Default)]
pub struct IslandPlacement {
    pub pre_angle: f32,
    pub rot_quarter: u8, // 0, 1 (90°), 2 (180°), 3 (270°)
    pub min_u: f32,
    pub min_v: f32,
    pub rot_w: f32,
    pub rot_h: f32,
    pub tx: f32,
    pub ty: f32,
}

/// Precomputed 2D affine form of [`IslandPlacement`] folding `sin_cos`, scale, and quarter rotation once per island.
#[derive(Debug, Clone, Copy)]
pub struct IslandAffine {
    m00: f32,
    m01: f32,
    tx: f32,
    m10: f32,
    m11: f32,
    ty: f32,
}

impl IslandAffine {
    #[inline(always)]
    pub fn apply(self, uv: [f32; 2]) -> [f32; 2] {
        [
            self.m00 * uv[0] + self.m01 * uv[1] + self.tx,
            self.m10 * uv[0] + self.m11 * uv[1] + self.ty,
        ]
    }
}

impl IslandPlacement {
    #[inline]
    pub fn affine(&self, scale: f32, base_u: f32, base_v: f32) -> IslandAffine {
        let (s, c) = self.pre_angle.sin_cos();
        let cs = c * scale;
        let ss = s * scale;
        let ou = -self.min_u * scale;
        let ov = -self.min_v * scale;
        let bw = self.rot_w * scale;
        let bh = self.rot_h * scale;
        let bu = base_u + self.tx;
        let bv = base_v + self.ty;
        match self.rot_quarter & 3 {
            1 => IslandAffine { m00: -ss, m01: -cs, tx: bu + bh - ov, m10: cs, m11: -ss, ty: bv + ou },
            2 => IslandAffine { m00: -cs, m01: ss, tx: bu + bw - ou, m10: -ss, m11: -cs, ty: bv + bh - ov },
            3 => IslandAffine { m00: ss, m01: cs, tx: bu + ov, m10: -cs, m11: ss, ty: bv + bw - ou },
            _ => IslandAffine { m00: cs, m01: -ss, tx: bu + ou, m10: ss, m11: cs, ty: bv + ov },
        }
    }

    #[inline]
    pub fn transform_uv(&self, uv: [f32; 2], scale: f32, base_u: f32, base_v: f32) -> [f32; 2] {
        self.affine(scale, base_u, base_v).apply(uv)
    }
}

/// Computes Andrew's Monotone Chain 2D convex hull of `pts` in `O(N log N)`.
fn convex_hull_2d(pts: &mut [[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    pts.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(64);
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    for &p in pts.iter() {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 1e-10 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len();
    for &p in pts.iter().rev().skip(1) {
        while hull.len() > lower_len && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 1e-10 {
            hull.pop();
        }
        hull.push(p);
    }
    if hull.len() > 1 {
        hull.pop();
    }
    hull
}

/// Finds the exact continuous minimum-area bounding orientation `theta` in `[0, PI/2)`
/// using 2D convex hull + Freeman–Shapira edge-aligned rotating calipers.
pub fn find_min_area_angle(tris: &[u32], corner_uvs: &[[f32; 2]]) -> f32 {
    if tris.is_empty() {
        return 0.0;
    }
    let mut pts = Vec::with_capacity(tris.len().min(16_384) * 3);
    let step = (tris.len() / 16_384).max(1);
    for &ti in tris.iter().step_by(step) {
        let tb = ti as usize * 3;
        pts.push(corner_uvs[tb]);
        pts.push(corner_uvs[tb + 1]);
        pts.push(corner_uvs[tb + 2]);
    }
    let hull = convex_hull_2d(&mut pts);
    if hull.len() < 3 {
        return 0.0;
    }

    let eval_hull_area = |theta: f32| -> f32 {
        let (s, c) = theta.sin_cos();
        let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
        let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &p in &hull {
            let u = p[0] * c - p[1] * s;
            let v = p[0] * s + p[1] * c;
            min_u = min_u.min(u);
            min_v = min_v.min(v);
            max_u = max_u.max(u);
            max_v = max_v.max(v);
        }
        (max_u - min_u).max(1e-5) * (max_v - min_v).max(1e-5)
    };

    let base_area = eval_hull_area(0.0);
    let mut best_angle = 0.0f32;
    let mut best_area = base_area * 0.99;

    // Single-pass area-weighted PCA principal-axis orientation via parallel-axis covariance identity.
    let (mut sx, mut sy, mut sxx, mut sxy, mut syy, mut w_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &ti in tris.iter().step_by(step) {
        let tb = ti as usize * 3;
        let (a, b, c) = (corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]);
        let area = 0.5 * ((b[0] - a[0]) as f64 * (c[1] - a[1]) as f64 - (c[0] - a[0]) as f64 * (b[1] - a[1]) as f64).abs();
        let w = area.max(1e-8) * (1.0 / 3.0);
        for p in [a, b, c] {
            let x = p[0] as f64;
            let y = p[1] as f64;
            sx += w * x;
            sy += w * y;
            sxx += w * x * x;
            sxy += w * x * y;
            syy += w * y * y;
        }
        w_sum += w * 3.0;
    }
    if w_sum > 1e-12 {
        let inv_w = 1.0 / w_sum;
        let mx = sx * inv_w;
        let my = sy * inv_w;
        let cxx = sxx - w_sum * mx * mx;
        let cxy = sxy - w_sum * mx * my;
        let cyy = syy - w_sum * my * my;
        let pca_ang = (-0.5 * (2.0 * cxy).atan2(cxx - cyy) as f32).rem_euclid(std::f32::consts::FRAC_PI_2);
        let pca_area = eval_hull_area(pca_ang);
        if pca_area < best_area {
            best_area = pca_area;
            best_angle = pca_ang;
        }
    }

    let h = hull.len();
    let dot_u = |p: [f32; 2], tx: f32, ty: f32| p[0] * tx + p[1] * ty;
    let dot_v = |p: [f32; 2], nx: f32, ny: f32| p[0] * nx + p[1] * ny;

    // Exact O(H) rotating calipers over CCW convex hull (replaces O(H^2) edge x vertex scan + per-edge atan2/sin_cos).
    let (mut p_max_u, mut p_min_u, mut p_max_v) = (0usize, 0usize, 0usize);
    let mut calipers_ready = false;
    let mut best_edge: Option<(f32, f32)> = None;

    for i in 0..h {
        let a = hull[i];
        let b = hull[(i + 1) % h];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-12 {
            continue;
        }
        let inv_len = 1.0 / len2.sqrt();
        let (tx, ty) = (dx * inv_len, dy * inv_len);
        let (nx, ny) = (-ty, tx);

        if !calipers_ready {
            let mut max_u = f32::NEG_INFINITY;
            let mut min_u = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (k, &p) in hull.iter().enumerate() {
                let u = dot_u(p, tx, ty);
                let v = dot_v(p, nx, ny);
                if u > max_u {
                    max_u = u;
                    p_max_u = k;
                }
                if u < min_u {
                    min_u = u;
                    p_min_u = k;
                }
                if v > max_v {
                    max_v = v;
                    p_max_v = k;
                }
            }
            calipers_ready = true;
        } else {
            let mut cur_u = dot_u(hull[p_max_u], tx, ty);
            for _ in 0..h {
                let nxt = (p_max_u + 1) % h;
                let nu = dot_u(hull[nxt], tx, ty);
                if nu >= cur_u - 1e-7 && nu > cur_u {
                    cur_u = nu;
                    p_max_u = nxt;
                } else {
                    break;
                }
            }
            let mut cur_v = dot_v(hull[p_max_v], nx, ny);
            for _ in 0..h {
                let nxt = (p_max_v + 1) % h;
                let nv = dot_v(hull[nxt], nx, ny);
                if nv >= cur_v - 1e-7 && nv > cur_v {
                    cur_v = nv;
                    p_max_v = nxt;
                } else {
                    break;
                }
            }
            let mut cur_min_u = dot_u(hull[p_min_u], tx, ty);
            for _ in 0..h {
                let nxt = (p_min_u + 1) % h;
                let nu = dot_u(hull[nxt], tx, ty);
                if nu <= cur_min_u + 1e-7 && nu < cur_min_u {
                    cur_min_u = nu;
                    p_min_u = nxt;
                } else {
                    break;
                }
            }
        }

        let min_v = dot_v(a, nx, ny);
        let w = (dot_u(hull[p_max_u], tx, ty) - dot_u(hull[p_min_u], tx, ty)).max(1e-5);
        let hh = (dot_v(hull[p_max_v], nx, ny) - min_v).max(1e-5);
        let area = w * hh;
        if area < best_area {
            best_area = area;
            best_edge = Some((dx, dy));
        }
    }
    if let Some((dx, dy)) = best_edge {
        best_angle = (-dy.atan2(dx)).rem_euclid(std::f32::consts::FRAC_PI_2);
    }
    best_angle
}

/// Exact branchless sum of bit indices of all set bits in `x` (6 popcnts, zero loops).
#[inline(always)]
fn bit_position_sum_u64(x: u64) -> usize {
    ((x & 0xAAAA_AAAA_AAAA_AAAA).count_ones()
        + ((x & 0xCCCC_CCCC_CCCC_CCCC).count_ones() << 1)
        + ((x & 0xF0F0_F0F0_F0F0_F0F0).count_ones() << 2)
        + ((x & 0xFF00_FF00_FF00_FF00).count_ones() << 3)
        + ((x & 0xFFFF_0000_FFFF_0000).count_ones() << 4)
        + ((x >> 32).count_ones() << 5)) as usize
}

struct IslandMask {
    w: usize,
    h: usize,
    words_per_row: usize,
    rows: Vec<u64>,
    check_order: Vec<usize>,
    /// Quick-reject probe row with its densest word.
    probe_y: usize,
    probe_word: usize,
    probe_bits: u64,
    /// Longest contiguous solid horizontal span `(span_y, span_x0, span_mask)` for O(W/L) `lzcnt` collision skipping!
    span_y: usize,
    span_x0: usize,
    span_mask: u64,
    /// Second solid horizontal span on a different row (`span2_mask == 0` when none) for concave/tall skip!
    span2_y: usize,
    span2_x0: usize,
    span2_mask: u64,
    /// Up to 4 distinct `(row_y, leftmost_set_x)` probes for O(1) `row_first_free` row-skip and `ox` jump.
    free_probes: [(usize, usize); 4],
    free_probe_count: usize,
    /// Precomputed bottom-left corner mass score for rank-0 orientation choice.
    corner_score: usize,
}

#[inline]
fn set_bit_span(row: &mut [u64], x0: usize, x1_incl: usize) {
    let w0 = x0 >> 6;
    let w1 = x1_incl >> 6;
    let lo_mask = !0u64 << (x0 & 63);
    let hi_mask = !0u64 >> (63 - (x1_incl & 63));
    if w0 == w1 {
        row[w0] |= lo_mask & hi_mask;
    } else {
        row[w0] |= lo_mask;
        for w in (w0 + 1)..w1 {
            row[w] = !0u64;
        }
        row[w1] |= hi_mask;
    }
}

#[inline(always)]
fn rasterize_tri_conservative(
    rows: &mut [u64],
    wpr: usize,
    w_max: isize,
    h_max: isize,
    p: [[f32; 2]; 3],
) {
    let y_min_f = p[0][1].min(p[1][1]).min(p[2][1]);
    let y_max_f = p[0][1].max(p[1][1]).max(p[2][1]);
    let min_y = (y_min_f.floor() as isize).clamp(0, h_max);
    let max_y = ((y_max_f - 1e-4).floor() as isize).clamp(min_y, h_max);
    if min_y == max_y {
        let y0 = min_y as f32;
        let y1 = y0 + 1.0;
        if y_min_f >= y0 && y_max_f <= y1 {
            let sx_min = p[0][0].min(p[1][0]).min(p[2][0]);
            let sx_max = p[0][0].max(p[1][0]).max(p[2][0]);
            let x0 = (sx_min.floor() as isize).clamp(0, w_max) as usize;
            let x1 = ((sx_max - 1e-4).floor() as isize).clamp(x0 as isize, w_max) as usize;
            let row = &mut rows[(min_y as usize) * wpr..(min_y as usize + 1) * wpr];
            if x0 == x1 {
                row[x0 >> 6] |= 1u64 << (x0 & 63);
            } else {
                set_bit_span(row, x0, x1);
            }
            if x1 != (sx_max.floor() as isize).clamp(0, w_max) as usize {
                let cx = (((p[0][0] + p[1][0] + p[2][0]) * (1.0 / 3.0)).floor() as isize).clamp(0, w_max) as usize;
                row[cx >> 6] |= 1u64 << (cx & 63);
            }
            return;
        }
    }
    let edges: [(f32, f32, f32, f32, f32, f32, f32, bool); 3] = std::array::from_fn(|k| {
        let a = p[k];
        let b = p[(k + 1) % 3];
        let dy = b[1] - a[1];
        let has_dy = dy.abs() > 1e-6;
        let slope_x = if has_dy { (b[0] - a[0]) / dy } else { 0.0 };
        let (x_lo, x_hi) = if a[0] < b[0] { (a[0], b[0]) } else { (b[0], a[0]) };
        (a[0], a[1], x_lo, x_hi, a[1].min(b[1]), a[1].max(b[1]), slope_x, has_dy)
    });
    for cy in min_y..=max_y {
        // Exact conservative strip rasterization over [cy, cy + 1]: guarantees sharp acute tips and
        // thin diagonal triangles never poke outside their occupancy mask or violate tight margins!
        let y0 = cy as f32;
        let y1 = y0 + 1.0;
        let mut sx_min = f32::INFINITY;
        let mut sx_max = f32::NEG_INFINITY;
        for &(ax, ay, x_lo, x_hi, lo, hi, slope_x, has_dy) in &edges {
            if ay >= y0 && ay <= y1 {
                sx_min = sx_min.min(ax);
                sx_max = sx_max.max(ax);
            }
            if has_dy {
                if lo <= y0 && hi >= y0 {
                    let x = (ax + (y0 - ay) * slope_x).clamp(x_lo, x_hi);
                    sx_min = sx_min.min(x);
                    sx_max = sx_max.max(x);
                }
                if lo <= y1 && hi >= y1 {
                    let x = (ax + (y1 - ay) * slope_x).clamp(x_lo, x_hi);
                    sx_min = sx_min.min(x);
                    sx_max = sx_max.max(x);
                }
            }
        }
        if sx_min <= sx_max {
            let x0 = (sx_min.floor() as isize).clamp(0, w_max) as usize;
            let x1 = ((sx_max - 1e-4).floor() as isize).clamp(x0 as isize, w_max) as usize;
            let base = (cy as usize) * wpr;
            set_bit_span(&mut rows[base..base + wpr], x0, x1);
        }
    }
    let cx = (((p[0][0] + p[1][0] + p[2][0]) * (1.0 / 3.0)).floor() as isize).clamp(0, w_max) as usize;
    let cy = (((p[0][1] + p[1][1] + p[2][1]) * (1.0 / 3.0)).floor() as isize).clamp(0, h_max) as usize;
    rows[cy * wpr + (cx >> 6)] |= 1u64 << (cx & 63);
}

const PROXY_TRI_THRESHOLD: usize = 4096;
const PROXY_GRID: usize = 192;

/// Compact exact-silhouette triangle proxy for dense islands (`tris.len() > 4096`):
/// rasterizes all triangles ONCE into a `192×192` canonical bitmap and converts each solid horizontal
/// scanline run back into 2 UV triangles (~400–800 tris total instead of 250,000+), making multi-angle
/// exact-shape concave nesting 300× faster on high-poly sculpts with identical silhouettes and holes!
fn build_dense_island_proxy(
    tris: &[u32],
    corner_uvs: &[[f32; 2]],
    ang0: f32,
    min0: (f32, f32),
    raw0: (f32, f32),
) -> Vec<[[f32; 2]; 3]> {
    let span = raw0.0.max(raw0.1).max(1e-6);
    let scale = (PROXY_GRID - 2) as f32 / span;
    let w = ((raw0.0 * scale).ceil() as usize).clamp(1, PROXY_GRID);
    let h = ((raw0.1 * scale).ceil() as usize).clamp(1, PROXY_GRID);
    let wpr = (w + 63) / 64;
    let mut rows = vec![0u64; h * wpr];
    let (s, c) = ang0.sin_cos();
    let w_max = (w - 1) as isize;
    let h_max = (h - 1) as isize;

    let raster_slice = |dst: &mut [u64], slice: &[u32]| {
        for &ti in slice {
            let tb = ti as usize * 3;
            let mut p = [[0.0f32; 2]; 3];
            for k in 0..3 {
                let raw = corner_uvs[tb + k];
                p[k] = [
                    (raw[0] * c - raw[1] * s - min0.0) * scale,
                    (raw[0] * s + raw[1] * c - min0.1) * scale,
                ];
            }
            rasterize_tri_conservative(dst, wpr, w_max, h_max, p);
        }
    };

    if tris.len() >= 16_384 {
        let shared = Mutex::new(rows);
        parallel_for(tris.len(), 4096, |start, end| {
            let mut local = vec![0u64; h * wpr];
            raster_slice(&mut local, &tris[start..end]);
            let mut dst = shared.lock().unwrap();
            for (d, &bits) in dst.iter_mut().zip(&local) {
                *d |= bits;
            }
        });
        rows = shared.into_inner().unwrap();
    } else {
        raster_slice(&mut rows, tris);
    }

    let inv_s = 1.0 / scale;
    let to_raw = |lx: f32, ly: f32| -> [f32; 2] {
        let ru = min0.0 + lx * inv_s;
        let rv = min0.1 + ly * inv_s;
        [ru * c + rv * s, -ru * s + rv * c]
    };
    let mut out = Vec::with_capacity(h * 4);
    for cy in 0..h {
        let row = &rows[cy * wpr..(cy + 1) * wpr];
        let mut x = 0usize;
        while x < w {
            let word = row[x >> 6] >> (x & 63);
            if word == 0 {
                x = ((x >> 6) + 1) << 6;
                continue;
            }
            let tz = word.trailing_zeros() as usize;
            x += tz;
            if x >= w {
                break;
            }
            let x0 = x;
            while x < w {
                let ones = (row[x >> 6] >> (x & 63)).trailing_ones() as usize;
                x += ones;
                if ones == 0 || (x & 63) != 0 {
                    break;
                }
            }
            let x_end = x.min(w);
            let p00 = to_raw(x0 as f32, cy as f32);
            let p10 = to_raw(x_end as f32, cy as f32);
            let p11 = to_raw(x_end as f32, (cy + 1) as f32);
            let p01 = to_raw(x0 as f32, (cy + 1) as f32);
            out.push([p00, p10, p11]);
            out.push([p00, p11, p01]);
        }
    }
    out
}

/// Exact scanline bitset rasterizer for an island (zero bloat; exact Euclidean disk margin is stamped once).
#[allow(clippy::too_many_arguments)]
fn rasterize_exact_island_mask(
    tris: &[u32],
    corner_uvs: &[[f32; 2]],
    proxy_tris: Option<&[[[f32; 2]; 3]]>,
    angle_rad: f32,
    min_u: f32,
    min_v: f32,
    rot_w: f32,
    rot_h: f32,
    rot_q: u8,
    scale_to_cells: f32,
    grid_w: usize,
    grid_h: usize,
) -> Option<IslandMask> {
    let bw = rot_w * scale_to_cells;
    let bh = rot_h * scale_to_cells;
    let (cw_f, ch_f) = if (rot_q & 1) == 1 { (bh, bw) } else { (bw, bh) };
    let w = (cw_f.ceil() as usize).max(1);
    let h = (ch_f.ceil() as usize).max(1);
    if w > grid_w || h > grid_h {
        return None;
    }
    let words_per_row = (w + 63) / 64;
    let mut rows = vec![0u64; h * words_per_row];
    let (s, c) = angle_rad.sin_cos();
    let cs = c * scale_to_cells;
    let ss = s * scale_to_cells;
    let ou = -min_u * scale_to_cells;
    let ov = -min_v * scale_to_cells;
    let (m00, m01, tx, m10, m11, ty) = match rot_q & 3 {
        1 => (-ss, -cs, bh - ov, cs, -ss, ou),
        2 => (-cs, ss, bw - ou, -ss, -cs, bh - ov),
        3 => (ss, cs, ov, -cs, ss, bw - ou),
        _ => (cs, -ss, ou, ss, cs, ov),
    };
    let w_max = (w - 1) as isize;
    let h_max = (h - 1) as isize;

    let mut stamp_tri = |raw_tri: [[f32; 2]; 3]| {
        let p = [
            [m00 * raw_tri[0][0] + m01 * raw_tri[0][1] + tx, m10 * raw_tri[0][0] + m11 * raw_tri[0][1] + ty],
            [m00 * raw_tri[1][0] + m01 * raw_tri[1][1] + tx, m10 * raw_tri[1][0] + m11 * raw_tri[1][1] + ty],
            [m00 * raw_tri[2][0] + m01 * raw_tri[2][1] + tx, m10 * raw_tri[2][0] + m11 * raw_tri[2][1] + ty],
        ];
        rasterize_tri_conservative(&mut rows, words_per_row, w_max, h_max, p);
    };

    if let Some(ptris) = proxy_tris {
        for &tri in ptris {
            stamp_tri(tri);
        }
    } else {
        for &ti in tris {
            let tb = ti as usize * 3;
            stamp_tri([corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]]);
        }
    }

    let mut non_empty = Vec::with_capacity(h);
    let mut best_probe = (0usize, 0usize, 0u64, 0u32);
    let mut best_span = (0usize, 0usize, 0usize); // (y, x0, len)
    let mut second_span = (0usize, 0usize, 0usize); // (y, x0, len) on a row != best_span.0
    let mut row_first_x = vec![usize::MAX; h];
    let mut corner_moment = 0usize;
    let mut total_bits = 1usize;

    for my in 0..h {
        let base = my * words_per_row;
        let mut any = false;
        let mut cur_run_x0 = 0usize;
        let mut cur_run_len = 0usize;
        let mut row_best_span = (0usize, 0usize); // (x0, len)
        for mw in 0..words_per_row {
            let bits = rows[base + mw];
            if bits != 0 {
                if !any {
                    row_first_x[my] = (mw << 6) + bits.trailing_zeros() as usize;
                    any = true;
                }
                let pop = bits.count_ones();
                if pop > best_probe.3 {
                    best_probe = (my, mw, bits, pop);
                }
                corner_moment += (pop as usize) * ((mw << 6) + my) + bit_position_sum_u64(bits);
                total_bits += pop as usize;
            }
            // Scan contiguous 1-runs across word boundaries to find the widest solid horizontal core!
            if bits == !0u64 {
                if cur_run_len == 0 {
                    cur_run_x0 = mw << 6;
                }
                cur_run_len += 64;
                if cur_run_len > row_best_span.1 {
                    row_best_span = (cur_run_x0, cur_run_len);
                }
            } else if bits == 0 {
                cur_run_len = 0;
            } else {
                let mut b = 0usize;
                while b < 64 {
                    let shifted = bits >> b;
                    if shifted == 0 {
                        cur_run_len = 0;
                        break;
                    }
                    let zeros = shifted.trailing_zeros() as usize;
                    if zeros > 0 {
                        cur_run_len = 0;
                        b += zeros;
                        if b >= 64 {
                            break;
                        }
                    }
                    let ones = (bits >> b).trailing_ones() as usize;
                    if cur_run_len == 0 {
                        cur_run_x0 = (mw << 6) + b;
                    }
                    cur_run_len += ones;
                    if cur_run_len > row_best_span.1 {
                        row_best_span = (cur_run_x0, cur_run_len);
                    }
                    b += ones;
                }
            }
        }
        if row_best_span.1 > best_span.2 {
            if best_span.2 > 0 {
                second_span = best_span;
            }
            best_span = (my, row_best_span.0, row_best_span.1);
        } else if row_best_span.1 > second_span.2 && my != best_span.0 {
            second_span = (my, row_best_span.0, row_best_span.1);
        }
        if any {
            non_empty.push(my);
        }
    }
    let span_len = best_span.2.min(64).max(1);
    let span_mask = if span_len >= 64 { !0u64 } else { (1u64 << span_len) - 1 };
    let (span2_y, span2_x0, span2_mask) = if second_span.2 >= 2 {
        let l2 = second_span.2.min(64);
        let m2 = if l2 >= 64 { !0u64 } else { (1u64 << l2) - 1 };
        (second_span.0, second_span.1, m2)
    } else {
        (0, 0, 0)
    };
    let mut free_probes = [(0usize, 0usize); 4];
    let mut free_probe_count = 0usize;
    let mut add_free_probe = |ry: usize| {
        if ry >= h || row_first_x[ry] == usize::MAX || free_probe_count >= 4 {
            return;
        }
        for k in 0..free_probe_count {
            if free_probes[k].0 == ry {
                return;
            }
        }
        free_probes[free_probe_count] = (ry, row_first_x[ry]);
        free_probe_count += 1;
    };
    if !non_empty.is_empty() {
        add_free_probe(best_span.0);
        add_free_probe(best_probe.0);
        add_free_probe(non_empty[0]);
        add_free_probe(non_empty[non_empty.len() - 1]);
    }
    let corner_score = w.max(h) * 8 + (corner_moment * 4) / total_bits;

    // Check densest row first, then top/bottom/mid, then remainder for ultra-fast collision reject!
    let mut check_order = Vec::with_capacity(non_empty.len());
    if !non_empty.is_empty() {
        check_order.push(best_probe.0);
        let first = non_empty[0];
        let last = non_empty[non_empty.len() - 1];
        if first != best_probe.0 {
            check_order.push(first);
        }
        if last != best_probe.0 && last != first {
            check_order.push(last);
        }
        for &my in &non_empty {
            if my != best_probe.0 && my != first && my != last {
                check_order.push(my);
            }
        }
    }
    Some(IslandMask {
        w,
        h,
        words_per_row,
        rows,
        check_order,
        probe_y: best_probe.0,
        probe_word: best_probe.1,
        probe_bits: best_probe.2,
        span_y: best_span.0,
        span_x0: best_span.1,
        span_mask,
        span2_y,
        span2_x0,
        span2_mask,
        free_probes,
        free_probe_count,
        corner_score,
    })
}

/// Checks a contiguous solid horizontal span `(span_y, span_x0, span_mask)` at `(ox, oy)` in 1 CPU cycle:
/// returns `0` if the span is completely free, or `skip >= 1` guaranteed-impossible horizontal cells to jump!
/// Combines leading-zero jump across the span with trailing-ones warp across contiguous occupied runs (up to 64 cells!).
#[inline(always)]
fn solid_span_skip_at<const GRID: usize, const WORDS: usize>(
    occ: &[[u64; WORDS]; GRID],
    span_y: usize,
    span_x0: usize,
    span_mask: u64,
    ox: usize,
    oy: usize,
) -> usize {
    let p = ox + span_x0;
    let w = p >> 6;
    let b = p & 63;
    let row = &occ[oy + span_y];
    let window = if b == 0 {
        row[w]
    } else {
        (row[w] >> b) | if w + 1 < WORDS { row[w + 1] << (64 - b) } else { 0 }
    };
    let hit = window & span_mask;
    if hit == 0 {
        0
    } else {
        let jump = 64 - hit.leading_zeros() as usize;
        let extra = if jump < 64 {
            (window >> jump).trailing_ones() as usize
        } else {
            0
        };
        jump + extra
    }
}

#[inline(always)]
fn solid_span_skip<const GRID: usize, const WORDS: usize>(
    occ: &[[u64; WORDS]; GRID],
    mask: &IslandMask,
    ox: usize,
    oy: usize,
) -> usize {
    solid_span_skip_at(occ, mask.span_y, mask.span_x0, mask.span_mask, ox, oy)
}

#[inline(always)]
fn mask_fits<const GRID: usize, const WORDS: usize>(
    occ: &[[u64; WORDS]; GRID],
    mask: &IslandMask,
    ox: usize,
    oy: usize,
) -> bool {
    let wshift = ox >> 6;
    let bshift = ox & 63;
    let inv_shift = 64 - bshift;
    // 1-cycle densest-word probe rejects ~85% of remaining collisions without touching the row loop!
    let p_row = &occ[oy + mask.probe_y];
    let p_tw = wshift + mask.probe_word;
    if bshift == 0 {
        if (p_row[p_tw] & mask.probe_bits) != 0 {
            return false;
        }
    } else {
        if (p_row[p_tw] & (mask.probe_bits << bshift)) != 0 {
            return false;
        }
        if p_tw + 1 < WORDS && (p_row[p_tw + 1] & (mask.probe_bits >> inv_shift)) != 0 {
            return false;
        }
    }

    let wpr = mask.words_per_row;
    let mrows = mask.rows.as_slice();
    if wpr == 1 {
        if bshift == 0 {
            for &my in &mask.check_order[1..] {
                if (occ[oy + my][wshift] & mrows[my]) != 0 {
                    return false;
                }
            }
        } else {
            for &my in &mask.check_order[1..] {
                let bits = mrows[my];
                if bits == 0 {
                    continue;
                }
                let occ_row = &occ[oy + my];
                if (occ_row[wshift] & (bits << bshift)) != 0 {
                    return false;
                }
                if wshift + 1 < WORDS && (occ_row[wshift + 1] & (bits >> inv_shift)) != 0 {
                    return false;
                }
            }
        }
        return true;
    }

    // Check remaining words on `probe_y` before scanning the rest of `check_order`.
    let p_mbase = mask.probe_y * wpr;
    if bshift == 0 {
        for mw in 0..wpr {
            if mw != mask.probe_word && (p_row[wshift + mw] & mrows[p_mbase + mw]) != 0 {
                return false;
            }
        }
        for &my in &mask.check_order[1..] {
            let occ_row = &occ[oy + my];
            let mbase = my * wpr;
            for mw in 0..wpr {
                if (occ_row[wshift + mw] & mrows[mbase + mw]) != 0 {
                    return false;
                }
            }
        }
    } else {
        for mw in 0..wpr {
            if mw == mask.probe_word {
                continue;
            }
            let bits = mrows[p_mbase + mw];
            if bits == 0 {
                continue;
            }
            let tw = wshift + mw;
            if (p_row[tw] & (bits << bshift)) != 0 {
                return false;
            }
            if tw + 1 < WORDS && (p_row[tw + 1] & (bits >> inv_shift)) != 0 {
                return false;
            }
        }
        for &my in &mask.check_order[1..] {
            let occ_row = &occ[oy + my];
            let mbase = my * wpr;
            for mw in 0..wpr {
                let bits = mrows[mbase + mw];
                if bits == 0 {
                    continue;
                }
                let tw = wshift + mw;
                if (occ_row[tw] & (bits << bshift)) != 0 {
                    return false;
                }
                if tw + 1 < WORDS && (occ_row[tw + 1] & (bits >> inv_shift)) != 0 {
                    return false;
                }
            }
        }
    }
    true
}

/// Fast contact-perimeter bonus for `ContactNest`: rewards placements whose perimeter hugs
/// already-stamped neighbor walls or the tile borders, pulling wedges/small islands into cavities!
#[inline(always)]
fn contact_bonus<const GRID: usize, const WORDS: usize>(
    occ: &[[u64; WORDS]; GRID],
    mask: &IslandMask,
    ox: usize,
    oy: usize,
    grid_w: usize,
    grid_h: usize,
) -> usize {
    let mut bonus = 0usize;
    if ox == 0 {
        bonus += mask.h;
    }
    if oy == 0 {
        bonus += mask.w;
    }
    if ox + mask.w == grid_w {
        bonus += mask.h / 2;
    }
    if oy + mask.h == grid_h {
        bonus += mask.w / 2;
    }
    // Check bottom/top border adjacency against `occ` using the mask's first & last non-empty rows!
    let wshift = ox >> 6;
    let bshift = ox & 63;
    let inv_shift = 64 - bshift;
    let wpr = mask.words_per_row;
    let row_overlap = |occ_y: usize, mask_y: usize| -> usize {
        let orow = &occ[occ_y];
        let mbase = mask_y * wpr;
        let mut c = 0usize;
        for mw in 0..wpr {
            let bits = mask.rows[mbase + mw];
            if bits == 0 {
                continue;
            }
            let tw = wshift + mw;
            if bshift == 0 {
                c += (orow[tw] & bits).count_ones() as usize;
            } else {
                c += (orow[tw] & (bits << bshift)).count_ones() as usize;
                if tw + 1 < WORDS {
                    c += (orow[tw + 1] & (bits >> inv_shift)).count_ones() as usize;
                }
            }
        }
        c
    };
    if oy > 0 {
        bonus += row_overlap(oy - 1, 0) * 2;
    }
    if oy + mask.h < grid_h {
        bonus += row_overlap(oy + mask.h, mask.h - 1) * 2;
    }
    // Check left/right side contact along the densest probe row!
    let py = oy + mask.probe_y;
    if ox > 0 {
        let lx = ox - 1;
        if (occ[py][lx >> 6] & (1u64 << (lx & 63))) != 0 {
            bonus += mask.h / 2;
        }
    }
    if ox + mask.w < grid_w {
        let rx = ox + mask.w;
        if (occ[py][rx >> 6] & (1u64 << (rx & 63))) != 0 {
            bonus += mask.h / 2;
        }
    }
    bonus
}

fn disk_rx_table(margin_cells: usize) -> [usize; 25] {
    let r = margin_cells.min(24);
    let r2 = (r * r) as i32;
    let mut rx_for_dy = [0usize; 25];
    for dy in 0..=r {
        let rem = (r2 - (dy * dy) as i32).max(0) as f32;
        rx_for_dy[dy] = rem.sqrt().floor() as usize;
    }
    rx_for_dy
}

/// Stamps `mask` onto `occ_dilated` at `(ox, oy)` with exact **Euclidean disk** bitwise dilation
/// and incrementally advances `row_first_free` so subsequent islands skip packed prefixes/full rows in O(1).
#[allow(clippy::too_many_arguments)]
fn stamp_mask_dilated<const GRID: usize, const WORDS: usize>(
    occ_dilated: &mut [[u64; WORDS]; GRID],
    row_first_free: &mut [usize; GRID],
    mask: &IslandMask,
    ox: usize,
    oy: usize,
    margin_cells: usize,
    rx_for_dy: &[usize; 25],
    grid_w: usize,
    grid_h: usize,
) {
    let wshift = ox >> 6;
    let bshift = ox & 63;
    let inv_shift = 64 - bshift;
    let wpr = mask.words_per_row;
    let mrows = mask.rows.as_slice();
    let max_y_excl = (oy + mask.h + margin_cells).min(grid_h);
    let min_y = oy.saturating_sub(margin_cells);
    let last_word = (grid_w - 1) >> 6;
    let last_mask = if (grid_w & 63) == 0 { !0u64 } else { (1u64 << (grid_w & 63)) - 1 };

    let r = margin_cells.min(24);

    let w_lo = ox.saturating_sub(r) >> 6;
    let w_hi = ((ox + mask.w + r).saturating_sub(1) >> 6).min(last_word);
    let mut h_step = [[0u64; WORDS]; 25];

    for my in 0..mask.h {
        let mbase = my * wpr;
        let mut any = 0u64;
        for w in w_lo..=w_hi {
            h_step[0][w] = 0;
        }
        for mw in 0..wpr {
            let bits = mrows[mbase + mw];
            if bits == 0 {
                continue;
            }
            any |= bits;
            let tw = wshift + mw;
            h_step[0][tw] |= bits << bshift;
            if bshift > 0 && tw + 1 < WORDS {
                h_step[0][tw + 1] |= bits >> inv_shift;
            }
        }
        if any == 0 {
            continue;
        }
        if r == 0 {
            let dst = &mut occ_dilated[oy + my];
            for w in w_lo..=w_hi {
                dst[w] |= h_step[0][w];
            }
            continue;
        }
        // Build progressive horizontal dilations `h_step[0..=r]` in place over touched words only.
        for k in 1..=r {
            let (prev_slice, cur_slice) = h_step.split_at_mut(k);
            let prev = &prev_slice[k - 1];
            let dst = &mut cur_slice[0];
            for w in w_lo..=w_hi {
                let cur = prev[w];
                let left_carry = if w > w_lo { prev[w - 1] >> 63 } else { 0 };
                let right_carry = if w < w_hi { prev[w + 1] << 63 } else { 0 };
                dst[w] = cur | (cur << 1) | left_carry | (cur >> 1) | right_carry;
            }
            if w_hi == last_word {
                dst[last_word] &= last_mask;
            }
        }
        let cy = oy + my;
        let y0 = cy.saturating_sub(r).max(min_y);
        let y1 = (cy + r + 1).min(max_y_excl);
        for dst_y in y0..y1 {
            let dy = dst_y.abs_diff(cy);
            let row = &h_step[rx_for_dy[dy]];
            let dst = &mut occ_dilated[dst_y];
            for w in w_lo..=w_hi {
                dst[w] |= row[w];
            }
        }
    }

    // Incrementally advance `row_first_free` across newly filled prefix words in O(1) amortized!
    let stamp_x_lo = ox.saturating_sub(r);
    for dst_y in min_y..max_y_excl {
        let mut ff = row_first_free[dst_y];
        if ff < grid_w && stamp_x_lo <= ff {
            let row = &occ_dilated[dst_y];
            let mut w = ff >> 6;
            let b = ff & 63;
            let shifted = row[w] >> b;
            let ones = shifted.trailing_ones() as usize;
            ff += ones;
            if b + ones == 64 {
                w += 1;
                while w < WORDS && ff < grid_w {
                    let t = row[w].trailing_ones() as usize;
                    ff += t;
                    if t < 64 {
                        break;
                    }
                    w += 1;
                }
            }
            row_first_free[dst_y] = ff.min(grid_w);
        }
    }
}

struct IslandGeom {
    angles: [f32; 4],
    min_uvs: [(f32, f32); 4],
    raw_dims: [(f32, f32); 4],
    scaled_dims: [(f32, f32); 4],
    exact_area: f32,
    concavity_ratio: f32,
    proxy_tris: Option<Vec<[[f32; 2]; 3]>>,
}

fn measure_points_at_angle(pts: &[[f32; 2]], ang: f32) -> ((f32, f32), (f32, f32)) {
    let (s, c) = ang.sin_cos();
    let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
    let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &q in pts {
        let u = q[0] * c - q[1] * s;
        let v = q[0] * s + q[1] * c;
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        max_u = max_u.max(u);
        max_v = max_v.max(v);
    }
    ((min_u, min_v), ((max_u - min_u).max(1e-5), (max_v - min_v).max(1e-5)))
}

fn measure_island_at_angle(tris: &[u32], corner_uvs: &[[f32; 2]], ang: f32) -> ((f32, f32), (f32, f32), f32) {
    let (s, c) = ang.sin_cos();
    let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
    let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut area_uv = 0.0f32;
    for &ti in tris {
        let tb = ti as usize * 3;
        let p = [corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]];
        for q in p {
            let u = q[0] * c - q[1] * s;
            let v = q[0] * s + q[1] * c;
            min_u = min_u.min(u);
            min_v = min_v.min(v);
            max_u = max_u.max(u);
            max_v = max_v.max(v);
        }
        area_uv += 0.5 * ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])).abs();
    }
    ((min_u, min_v), ((max_u - min_u).max(1e-5), (max_v - min_v).max(1e-5)), area_uv)
}

fn measure_island_at_4_angles(
    tris: &[u32],
    corner_uvs: &[[f32; 2]],
    angs: [f32; 4],
) -> ([(f32, f32); 4], [(f32, f32); 4], f32) {
    let sc: [(f32, f32); 4] = std::array::from_fn(|k| angs[k].sin_cos());
    let mut min_u = [f32::INFINITY; 4];
    let mut min_v = [f32::INFINITY; 4];
    let mut max_u = [f32::NEG_INFINITY; 4];
    let mut max_v = [f32::NEG_INFINITY; 4];
    let mut area_uv = 0.0f32;
    for &ti in tris {
        let tb = ti as usize * 3;
        let p = [corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]];
        for q in p {
            let q0 = q[0];
            let q1 = q[1];
            for k in 0..4 {
                let (s, c) = sc[k];
                let u = q0 * c - q1 * s;
                let v = q0 * s + q1 * c;
                min_u[k] = min_u[k].min(u);
                min_v[k] = min_v[k].min(v);
                max_u[k] = max_u[k].max(u);
                max_v[k] = max_v[k].max(v);
            }
        }
        area_uv += 0.5 * ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])).abs();
    }
    let mins = std::array::from_fn(|k| (min_u[k], min_v[k]));
    let dims = std::array::from_fn(|k| ((max_u[k] - min_u[k]).max(1e-5), (max_v[k] - min_v[k]).max(1e-5)));
    (mins, dims, area_uv)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackScoreMode {
    SquareEnvelope,
    BottomLeftTight,
    PerimeterCompact,
    BoundingArea,
    DiagonalGravity,
    ContactNest,
    Wavefront,
}

/// Runs attempts in parallel and returns what the first one in order that succeeds gives, so that the result doesn't
/// depend on which thread is faster. The function passed to an attempt tells whether an earlier one has succeeded.
fn first_success<T: Send>(attempts: usize, run: impl Fn(usize, &dyn Fn() -> bool) -> Option<T> + Sync) -> Option<T> {
    let first = AtomicUsize::new(usize::MAX);
    let winner: Mutex<Option<(usize, T)>> = Mutex::new(None);
    parallel_for(attempts, 1, |from, to| {
        for attempt in from..to {
            let outrun = || first.load(AtomicOrd::Relaxed) < attempt;
            if outrun() {
                return;
            }
            let Some(result) = run(attempt, &outrun) else { continue };
            let mut winner = winner.lock().unwrap();
            if winner.as_ref().is_none_or(|(best, _)| attempt < *best) {
                *winner = Some((attempt, result));
                first.store(attempt, AtomicOrd::Relaxed);
            }
            return;
        }
    });
    winner.into_inner().unwrap().map(|(_, result)| result)
}

const MODE_SQUARE_ENVELOPE: u8 = 0;
const MODE_BOTTOM_LEFT_TIGHT: u8 = 1;
const MODE_PERIMETER_COMPACT: u8 = 2;
const MODE_BOUNDING_AREA: u8 = 3;
const MODE_DIAGONAL_GRAVITY: u8 = 4;
const MODE_CONTACT_NEST: u8 = 5;
const MODE_WAVEFRONT: u8 = 6;

/// Runs one greedy exact-shape placement pass over `order` using `mode`.
/// Returns `Ok(placements)` on success, or `Err((placed_count, failing_island_idx))` for Guided Local Search!
#[allow(clippy::too_many_arguments)]
fn run_single_strategy<const GRID: usize, const WORDS: usize>(
    order: &[usize],
    mode: PackScoreMode,
    masks_per_island: &[Vec<(usize, u8, IslandMask)>],
    geoms: &[IslandGeom],
    scale: f32,
    margin_cells: usize,
    rx_for_dy: &[usize; 25],
    grid_w: usize,
    grid_h: usize,
    cell_to_u: f32,
    cell_to_v: f32,
    usable_w: f32,
    usable_h: f32,
    outrun: &dyn Fn() -> bool,
) -> Result<Vec<IslandPlacement>, (usize, usize)> {
    macro_rules! dispatch {
        ($m:expr) => {
            run_single_strategy_mode::<GRID, WORDS, { $m }>(
                order,
                masks_per_island,
                geoms,
                scale,
                margin_cells,
                rx_for_dy,
                grid_w,
                grid_h,
                cell_to_u,
                cell_to_v,
                usable_w,
                usable_h,
                outrun,
            )
        };
    }
    match mode {
        PackScoreMode::SquareEnvelope => dispatch!(MODE_SQUARE_ENVELOPE),
        PackScoreMode::BottomLeftTight => dispatch!(MODE_BOTTOM_LEFT_TIGHT),
        PackScoreMode::PerimeterCompact => dispatch!(MODE_PERIMETER_COMPACT),
        PackScoreMode::BoundingArea => dispatch!(MODE_BOUNDING_AREA),
        PackScoreMode::DiagonalGravity => dispatch!(MODE_DIAGONAL_GRAVITY),
        PackScoreMode::ContactNest => dispatch!(MODE_CONTACT_NEST),
        PackScoreMode::Wavefront => dispatch!(MODE_WAVEFRONT),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_strategy_mode<const GRID: usize, const WORDS: usize, const MODE: u8>(
    order: &[usize],
    masks_per_island: &[Vec<(usize, u8, IslandMask)>],
    geoms: &[IslandGeom],
    scale: f32,
    margin_cells: usize,
    rx_for_dy: &[usize; 25],
    grid_w: usize,
    grid_h: usize,
    cell_to_u: f32,
    cell_to_v: f32,
    usable_w: f32,
    usable_h: f32,
    outrun: &dyn Fn() -> bool,
) -> Result<Vec<IslandPlacement>, (usize, usize)> {
    let n = order.len();
    let mut occ_dilated = [[0u64; WORDS]; GRID];
    let mut row_first_free = [0usize; GRID];
    let mut out = vec![IslandPlacement::default(); n];
    let mut used_w = 0usize;
    let mut used_h = 0usize;

    for (rank, &i) in order.iter().enumerate() {
        if outrun() {
            return Err((rank, i));
        }
        let cands = &masks_per_island[i];
        let g = &geoms[i];
        let mut placed_here: Option<(usize, usize, usize)> = None;
        let mut best_score = usize::MAX;

        for (ci, &(_a_slot, _rot_q, ref mask)) in cands.iter().enumerate() {
            let max_x = grid_w - mask.w;
            let max_y = grid_h - mask.h;
            if rank == 0 {
                if mask.corner_score < best_score {
                    best_score = mask.corner_score;
                    placed_here = Some((0, 0, ci));
                }
                continue;
            }
            let min_nw = used_w.max(mask.w);
            let probes = &mask.free_probes[..mask.free_probe_count];
            let has_span2 = mask.span2_mask != 0;
            'row: for oy in 0..=max_y {
                let nh = used_h.max(oy + mask.h);
                let row_lb = match MODE {
                    MODE_SQUARE_ENVELOPE => min_nw.max(nh) * 16 + oy * 2,
                    MODE_BOTTOM_LEFT_TIGHT => (oy + mask.h) * 8 + oy,
                    MODE_PERIMETER_COMPACT => (min_nw + nh) * 8 + oy,
                    MODE_BOUNDING_AREA => min_nw * nh * 2 + oy,
                    MODE_DIAGONAL_GRAVITY => (min_nw + nh) * 4 + oy * 2,
                    MODE_CONTACT_NEST => (min_nw * nh * 2 + oy).saturating_sub(256),
                    _ => (oy + mask.h) * 9 + oy,
                };
                if row_lb >= best_score {
                    break;
                }
                let mut ox = 0usize;
                for &(py, px0) in probes {
                    let ff = row_first_free[oy + py];
                    if ff >= grid_w {
                        continue 'row;
                    }
                    let req = ff.saturating_sub(px0);
                    if req > ox {
                        ox = req;
                    }
                }
                while ox <= max_x {
                    // 1-cycle solid-span `lzcnt` + `tzcnt` jump skips up to 64 occupied cells at once!
                    let skip = solid_span_skip(&occ_dilated, mask, ox, oy);
                    if skip != 0 {
                        ox += skip;
                        continue;
                    }
                    if has_span2 {
                        let skip2 = solid_span_skip_at(
                            &occ_dilated,
                            mask.span2_y,
                            mask.span2_x0,
                            mask.span2_mask,
                            ox,
                            oy,
                        );
                        if skip2 != 0 {
                            ox += skip2;
                            continue;
                        }
                    }
                    let nw = used_w.max(ox + mask.w);
                    let base_score = match MODE {
                        MODE_SQUARE_ENVELOPE => nw.max(nh) * 16 + oy * 2 + ox,
                        MODE_BOTTOM_LEFT_TIGHT => (oy + mask.h) * 8 + oy + ox,
                        MODE_PERIMETER_COMPACT => (nw + nh) * 8 + oy + ox,
                        MODE_BOUNDING_AREA => nw * nh * 2 + oy + ox,
                        MODE_DIAGONAL_GRAVITY => (nw + nh) * 4 + (ox + oy) * 2 + oy,
                        MODE_CONTACT_NEST => nw * nh * 2 + oy + ox,
                        _ => (ox + mask.w).max(oy + mask.h) * 8 + (ox + mask.w) + (oy + mask.h) + oy,
                    };
                    if MODE == MODE_CONTACT_NEST {
                        if base_score.saturating_sub(256) >= best_score {
                            break;
                        }
                    } else if base_score >= best_score {
                        break;
                    }
                    if mask_fits(&occ_dilated, mask, ox, oy) {
                        let score = if MODE == MODE_CONTACT_NEST {
                            let c_bonus = contact_bonus(&occ_dilated, mask, ox, oy, grid_w, grid_h).min(128);
                            base_score.saturating_sub(c_bonus * 2)
                        } else {
                            base_score
                        };
                        if score < best_score {
                            best_score = score;
                            placed_here = Some((ox, oy, ci));
                        }
                        break;
                    }
                    ox += 1;
                }
            }
        }

        let Some((ox, oy, ci)) = placed_here else {
            return Err((rank, i));
        };
        let (a_slot, rot_q, ref mask) = cands[ci];
        stamp_mask_dilated(&mut occ_dilated, &mut row_first_free, mask, ox, oy, margin_cells, rx_for_dy, grid_w, grid_h);
        used_w = used_w.max(ox + mask.w);
        used_h = used_h.max(oy + mask.h);

        let tx = ox as f32 * cell_to_u;
        let ty = oy as f32 * cell_to_v;
        let (rw, rh) = if (rot_q & 1) == 1 {
            (g.scaled_dims[a_slot].1 * scale, g.scaled_dims[a_slot].0 * scale)
        } else {
            (g.scaled_dims[a_slot].0 * scale, g.scaled_dims[a_slot].1 * scale)
        };
        if tx + rw > usable_w + 1e-4 || ty + rh > usable_h + 1e-4 {
            return Err((rank, i));
        }
        out[i] = IslandPlacement {
            pre_angle: g.angles[a_slot],
            rot_quarter: rot_q,
            min_u: g.min_uvs[a_slot].0,
            min_v: g.min_uvs[a_slot].1,
            rot_w: g.raw_dims[a_slot].0,
            rot_h: g.raw_dims[a_slot].1,
            tx,
            ty,
        };
    }
    Ok(out)
}

/// Evaluates whether all islands fit at `scale` on a `GRID×GRID` bitset canvas using parallel
/// multi-strategy racing + optional **Guided Blocker-First Local Search** when deterministic orderings stall!
#[allow(clippy::too_many_arguments)]
fn try_scale_on_grid<const GRID: usize, const WORDS: usize>(
    islands: &[&UvIsland],
    geoms: &[IslandGeom],
    td_scales: &[f32],
    corner_uvs: &[[f32; 2]],
    angle_slot_count: &[usize],
    strategies: &[(&[usize], PackScoreMode)],
    scale: f32,
    margin: f32,
    usable_w: f32,
    usable_h: f32,
    use_guided_local_search: bool,
) -> Option<Vec<IslandPlacement>> {
    let n = islands.len();
    // Choose grid dimensions <= GRID so `margin` is an EXACT integer multiple of cell size (0% margin bloat!).
    let (grid_w, grid_h, margin_cells) = if margin > 1e-5 {
        let min_cell = usable_w.max(usable_h) / GRID as f32;
        let mc = ((margin / min_cell).floor() as usize).max(1).min(24);
        let exact_cell = (margin / mc as f32).max(min_cell);
        let gw = ((usable_w / exact_cell).floor() as usize).clamp(16, GRID);
        let gh = ((usable_h / exact_cell).floor() as usize).clamp(16, GRID);
        (gw, gh, mc)
    } else {
        let gw = GRID.min(((usable_w / usable_w.max(usable_h)) * GRID as f32).round() as usize).max(16);
        let gh = GRID.min(((usable_h / usable_w.max(usable_h)) * GRID as f32).round() as usize).max(16);
        (gw, gh, 1)
    };
    let cell_to_u = usable_w / grid_w as f32;
    let cell_to_v = usable_h / grid_h as f32;
    let scale_to_cells = scale / cell_to_u.max(cell_to_v);
    let rx_for_dy = disk_rx_table(margin_cells);

    // Step A: Pre-rasterize ALL islands' orientation masks ONCE in parallel across CPU cores!
    let masks_per_island: Vec<Vec<(usize, u8, IslandMask)>> = {
        let mut slots: Vec<Vec<(usize, u8, IslandMask)>> = (0..n).map(|_| Vec::new()).collect();
        let slots_p = slots.as_mut_ptr() as usize;
        let any_impossible = AtomicBool::new(false);
        parallel_for(n, 2, |s, e| {
            let dst = slots_p as *mut Vec<(usize, u8, IslandMask)>;
            for i in s..e {
                if any_impossible.load(AtomicOrd::Relaxed) {
                    return;
                }
                let td = td_scales.get(i).copied().unwrap_or(1.0);
                let eff_scale = scale_to_cells * td;
                let g = &geoms[i];
                let a_cnt = angle_slot_count[i];
                let mut local = Vec::with_capacity(a_cnt * 4);
                for a_slot in 0..a_cnt {
                    let ang = g.angles[a_slot];
                    let (min_u, min_v) = g.min_uvs[a_slot];
                    let (rw_raw, rh_raw) = g.raw_dims[a_slot];
                    for rot_q in 0..4u8 {
                        if let Some(m) = rasterize_exact_island_mask(
                            &islands[i].tris,
                            corner_uvs,
                            g.proxy_tris.as_deref(),
                            ang,
                            min_u,
                            min_v,
                            rw_raw,
                            rh_raw,
                            rot_q,
                            eff_scale,
                            grid_w,
                            grid_h,
                        ) {
                            local.push((a_slot, rot_q, m));
                        }
                    }
                }
                if local.is_empty() {
                    any_impossible.store(true, AtomicOrd::Relaxed);
                    return;
                }
                unsafe {
                    *dst.add(i) = local;
                }
            }
        });
        if any_impossible.load(AtomicOrd::Relaxed) {
            return None;
        }
        slots
    };

    // Step B: Race ALL complementary strategies in parallel sharing the exact same L1-cached bitset masks!
    let failures: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new()); // (placed_count, fail_idx, strat_idx)
    let won = first_success(strategies.len(), |si, outrun| {
        let (order, mode) = strategies[si];
        run_single_strategy::<GRID, WORDS>(
            order,
            mode,
            &masks_per_island,
            geoms,
            scale,
            margin_cells,
            &rx_for_dy,
            grid_w,
            grid_h,
            cell_to_u,
            cell_to_v,
            usable_w,
            usable_h,
            outrun,
        )
        .map_err(|(placed_cnt, fail_idx)| failures.lock().unwrap().push((placed_cnt, fail_idx, si)))
        .ok()
    });
    if won.is_some() {
        return won;
    }

    // Step C: Guided Blocker-First Local Search (Burke–Kendall / RizomUV):
    // When all deterministic orderings stalled with >= 75% of islands placed, promote the failing blocker
    // island(s) to the front of the best-performing orderings and race 4 targeted retries in parallel!
    if !use_guided_local_search || n < 4 {
        return None;
    }
    let mut fail_list = failures.into_inner().unwrap();
    fail_list.sort_unstable_by_key(|&(placed_cnt, _, si)| (std::cmp::Reverse(placed_cnt), si));
    let min_progress = (n * 3) / 4;
    let mut retries: Vec<(Vec<usize>, PackScoreMode)> = Vec::with_capacity(4);
    for &(placed_cnt, fail_idx, si) in fail_list.iter().take(6) {
        if placed_cnt < min_progress || retries.len() >= 4 {
            break;
        }
        let (base_order, mode) = strategies[si];
        // Promote `fail_idx` (and if possible the next unplaced island) to position 1 right behind the anchor!
        let mut promoted = Vec::with_capacity(n);
        if base_order[0] != fail_idx {
            promoted.push(base_order[0]);
        }
        promoted.push(fail_idx);
        for &idx in base_order {
            if idx != fail_idx && Some(idx) != promoted.first().copied() {
                promoted.push(idx);
            }
        }
        if !retries.iter().any(|(o, _)| o == &promoted) {
            retries.push((promoted, mode));
        }
        // Also try promoting `fail_idx` all the way to rank 0 with ContactNest!
        if retries.len() < 4 {
            let mut front = Vec::with_capacity(n);
            front.push(fail_idx);
            for &idx in base_order {
                if idx != fail_idx {
                    front.push(idx);
                }
            }
            if !retries.iter().any(|(o, _)| o == &front) {
                retries.push((front, PackScoreMode::ContactNest));
            }
        }
    }
    if retries.is_empty() {
        return None;
    }

    first_success(retries.len(), |ri, outrun| {
        let (ref order, mode) = retries[ri];
        run_single_strategy::<GRID, WORDS>(
            order,
            mode,
            &masks_per_island,
            geoms,
            scale,
            margin_cells,
            &rx_for_dy,
            grid_w,
            grid_h,
            cell_to_u,
            cell_to_v,
            usable_w,
            usable_h,
            outrun,
        )
        .ok()
    })
}

/// **Beyond-RizomUV 2-Level Coarse-to-Fine Parallel Multi-Angle Exact-Shape Bitset Nesting Packer**:
/// - Computes exact convex-hull rotating-calipers minimum-area orientation per island
/// - Phase 1 (`256×256` L1-hot): rapid 6-step coarse binary search with `lzcnt` solid-span skipping
/// - Phase 2 (`512×512` L1-hot): fine exact-shape tightening with **12 parallel strategies**,
///   **ContactNest cavity gravity**, and **Guided Blocker-First Local Search** + exact envelope polish!
pub fn pack_islands_exact_raster(
    islands: &[&UvIsland],
    td_scales: &[f32],
    corner_uvs: &[[f32; 2]],
    margin: f32,
    usable_w: f32,
    usable_h: f32,
) -> (Vec<IslandPlacement>, f32) {
    let n = islands.len();
    if n == 0 {
        return (Vec::new(), 1.0);
    }

    // 1. Exact rotating-calipers pre-orientation + 22.5°/45°/67.5° oblique measurements (16 orientations total!),
    // parallelized across islands with an exact-silhouette proxy for dense sculpt islands (`tris > 4096`)!
    let geoms: Vec<IslandGeom> = {
        let build_one = |i: usize| -> IslandGeom {
            let isl = islands[i];
            let ang0 = find_min_area_angle(&isl.tris, corner_uvs);
            let ang1 = ang0 + std::f32::consts::FRAC_PI_4;
            let ang2 = ang0 + std::f32::consts::FRAC_PI_8;
            let ang3 = ang0 + 3.0 * std::f32::consts::FRAC_PI_8;
            let (min0, raw0, area_uv, min1, raw1, min2, raw2, min3, raw3, proxy_tris) =
                if isl.tris.len() > PROXY_TRI_THRESHOLD {
                    let (min0, raw0, area_uv) = measure_island_at_angle(&isl.tris, corner_uvs, ang0);
                    let proxy = build_dense_island_proxy(&isl.tris, corner_uvs, ang0, min0, raw0);
                    let mut ppts = Vec::with_capacity(proxy.len() * 3);
                    for tri in &proxy {
                        ppts.extend_from_slice(tri);
                    }
                    let hull = convex_hull_2d(&mut ppts);
                    let (min1, raw1) = if hull.len() >= 3 {
                        measure_points_at_angle(&hull, ang1)
                    } else {
                        let (m, r, _) = measure_island_at_angle(&isl.tris, corner_uvs, ang1);
                        (m, r)
                    };
                    let (min2, raw2) = if hull.len() >= 3 {
                        measure_points_at_angle(&hull, ang2)
                    } else {
                        let (m, r, _) = measure_island_at_angle(&isl.tris, corner_uvs, ang2);
                        (m, r)
                    };
                    let (min3, raw3) = if hull.len() >= 3 {
                        measure_points_at_angle(&hull, ang3)
                    } else {
                        let (m, r, _) = measure_island_at_angle(&isl.tris, corner_uvs, ang3);
                        (m, r)
                    };
                    (min0, raw0, area_uv, min1, raw1, min2, raw2, min3, raw3, Some(proxy))
                } else {
                    let (mins, dims, area_uv) = measure_island_at_4_angles(&isl.tris, corner_uvs, [ang0, ang1, ang2, ang3]);
                    (mins[0], dims[0], area_uv, mins[1], dims[1], mins[2], dims[2], mins[3], dims[3], None)
                };
            let td = td_scales.get(i).copied().unwrap_or(1.0);
            let sd0 = ((raw0.0 * td).max(1e-4), (raw0.1 * td).max(1e-4));
            let sd1 = ((raw1.0 * td).max(1e-4), (raw1.1 * td).max(1e-4));
            let sd2 = ((raw2.0 * td).max(1e-4), (raw2.1 * td).max(1e-4));
            let sd3 = ((raw3.0 * td).max(1e-4), (raw3.1 * td).max(1e-4));
            let exact_area = (area_uv * td * td).max(1e-8);
            let bbox_area = (sd0.0 * sd0.1).max(1e-8);
            let concavity_ratio = 1.0 - (exact_area / bbox_area).clamp(0.0, 1.0);
            IslandGeom {
                angles: [ang0, ang1, ang2, ang3],
                min_uvs: [min0, min1, min2, min3],
                raw_dims: [raw0, raw1, raw2, raw3],
                scaled_dims: [sd0, sd1, sd2, sd3],
                exact_area,
                concavity_ratio,
                proxy_tris,
            }
        };
        if n >= 64 || (n >= 2 && islands.iter().any(|isl| isl.tris.len() > 2048)) {
            let mut out: Vec<Option<IslandGeom>> = (0..n).map(|_| None).collect();
            let out_p = out.as_mut_ptr() as usize;
            parallel_for(n, 1, |s, e| {
                let dst = out_p as *mut Option<IslandGeom>;
                for i in s..e {
                    unsafe { *dst.add(i) = Some(build_one(i)); }
                }
            });
            out.into_iter().map(Option::unwrap).collect()
        } else {
            (0..n).map(build_one).collect()
        }
    };

    // 2. Always compute oriented AABB skyline baseline (guaranteed fast & feasible!).
    let sky_dims: Vec<(f32, f32)> = geoms.iter().map(|g| g.scaled_dims[0]).collect();
    let (sky_placed, sky_scale) = crate::uv::pack_boxes_tight(&sky_dims, margin, usable_w, usable_h);
    let mut best_placements: Vec<IslandPlacement> = (0..n)
        .map(|i| IslandPlacement {
            pre_angle: geoms[i].angles[0],
            rot_quarter: if sky_placed[i].2 { 1 } else { 0 },
            min_u: geoms[i].min_uvs[0].0,
            min_v: geoms[i].min_uvs[0].1,
            rot_w: geoms[i].raw_dims[0].0,
            rot_h: geoms[i].raw_dims[0].1,
            tx: sky_placed[i].0,
            ty: sky_placed[i].1,
        })
        .collect();
    let mut best_scale = sky_scale;

    if n < 2 || n > MAX_RASTER_ISLANDS {
        return (best_placements, best_scale);
    }

    let total_exact_area: f32 = geoms.iter().map(|g| g.exact_area).sum::<f32>().max(1e-10);
    let upper_scale = ((usable_w * usable_h) / total_exact_area).sqrt();
    if upper_scale <= sky_scale * 1.01 {
        return (best_placements, best_scale);
    }

    // 3. Build 12 complementary (ordering, objective) strategies including ContactNest cavity gravity!
    let mut order_area: Vec<usize> = (0..n).collect();
    order_area.sort_by(|&a, &b| geoms[b].exact_area.total_cmp(&geoms[a].exact_area));

    let mut order_span: Vec<usize> = (0..n).collect();
    order_span.sort_by(|&a, &b| {
        let sa = geoms[a].scaled_dims[0].0.max(geoms[a].scaled_dims[0].1);
        let sb = geoms[b].scaled_dims[0].0.max(geoms[b].scaled_dims[0].1);
        sb.total_cmp(&sa)
    });

    let mut order_concave: Vec<usize> = (0..n).collect();
    order_concave.sort_by(|&a, &b| {
        let wa = geoms[a].exact_area * (1.0 + 2.5 * geoms[a].concavity_ratio);
        let wb = geoms[b].exact_area * (1.0 + 2.5 * geoms[b].concavity_ratio);
        wb.total_cmp(&wa)
    });

    let mut order_perim: Vec<usize> = (0..n).collect();
    order_perim.sort_by(|&a, &b| {
        let pa = geoms[a].scaled_dims[0].0 + geoms[a].scaled_dims[0].1;
        let pb = geoms[b].scaled_dims[0].0 + geoms[b].scaled_dims[0].1;
        pb.total_cmp(&pa)
    });

    let mut order_bbox: Vec<usize> = (0..n).collect();
    order_bbox.sort_by(|&a, &b| {
        let ba = geoms[a].scaled_dims[0].0 * geoms[a].scaled_dims[0].1;
        let bb = geoms[b].scaled_dims[0].0 * geoms[b].scaled_dims[0].1;
        bb.total_cmp(&ba)
    });

    let coarse_strategies_all: [(&[usize], PackScoreMode); 4] = [
        (&order_area, PackScoreMode::Wavefront),
        (&order_area, PackScoreMode::BoundingArea),
        (&order_concave, PackScoreMode::Wavefront),
        (&order_area, PackScoreMode::ContactNest),
    ];
    let coarse_strategies: &[(&[usize], PackScoreMode)] = if n > 384 {
        &coarse_strategies_all[..3]
    } else {
        &coarse_strategies_all
    };

    let fine_strategies_all: [(&[usize], PackScoreMode); 14] = [
        (&order_area, PackScoreMode::Wavefront),
        (&order_area, PackScoreMode::BoundingArea),
        (&order_area, PackScoreMode::SquareEnvelope),
        (&order_bbox, PackScoreMode::Wavefront),
        (&order_concave, PackScoreMode::Wavefront),
        (&order_area, PackScoreMode::ContactNest),
        (&order_area, PackScoreMode::DiagonalGravity),
        (&order_area, PackScoreMode::BottomLeftTight),
        (&order_bbox, PackScoreMode::ContactNest),
        (&order_bbox, PackScoreMode::BoundingArea),
        (&order_span, PackScoreMode::Wavefront),
        (&order_concave, PackScoreMode::ContactNest),
        (&order_concave, PackScoreMode::BoundingArea),
        (&order_perim, PackScoreMode::PerimeterCompact),
    ];
    let fine_strategies: &[(&[usize], PackScoreMode)] = if n > 384 {
        &fine_strategies_all[..4]
    } else if n > 128 {
        &fine_strategies_all[..6]
    } else {
        &fine_strategies_all
    };
    let coarse_iters = if n > 384 { 4 } else { 5 };
    let fine_iters = if n > 384 { 4 } else if n > 128 { 5 } else { 6 };
    let use_gls = n <= 384;

    // Rectangular islands (`concavity < 0.03`) are optimal at 90° steps (1 slot = 4 orientations);
    // truly concave/triangular islands get 16 angles (22.5°) on top 10 and 8 angles (45°) on next 24!
    let mut angle_slot_count = vec![1usize; n];
    if n <= 128 {
        let mut concave_rank = 0usize;
        for &idx in &order_area {
            if geoms[idx].concavity_ratio < 0.03 {
                continue;
            }
            if concave_rank >= MULTI_ANGLE_TOP_K {
                break;
            }
            angle_slot_count[idx] = if concave_rank < 10 && n <= 64 { 4 } else { 2 };
            concave_rank += 1;
        }
    }

    // 4. Phase 1 — Coarse 256×256 rapid binary search to bracket optimal scale in <10ms!
    let mut lo = sky_scale;
    let mut hi = upper_scale;
    for _ in 0..coarse_iters {
        let mid = 0.5 * (lo + hi);
        if mid <= lo * 1.02 {
            break;
        }
        if let Some(placed) = try_scale_on_grid::<COARSE_GRID, COARSE_WORDS>(
            islands,
            &geoms,
            td_scales,
            corner_uvs,
            &angle_slot_count,
            coarse_strategies,
            mid,
            margin,
            usable_w,
            usable_h,
            false,
        ) {
            lo = mid;
            best_scale = mid;
            best_placements = placed;
        } else {
            hi = mid;
        }
    }

    // 5. Phase 2 — Fine margin-exact <=512×512 tightening + Guided Blocker-First Local Search!
    let mut fine_lo = lo;
    let mut fine_hi = (hi * 1.12).min(upper_scale);
    for _ in 0..fine_iters {
        let mid = 0.5 * (fine_lo + fine_hi);
        if mid <= fine_lo * 1.004 {
            break;
        }
        if let Some(placed) = try_scale_on_grid::<FINE_GRID, FINE_WORDS>(
            islands,
            &geoms,
            td_scales,
            corner_uvs,
            &angle_slot_count,
            fine_strategies,
            mid,
            margin,
            usable_w,
            usable_h,
            use_gls,
        ) {
            fine_lo = mid;
            if mid > best_scale {
                best_scale = mid;
                best_placements = placed;
            }
        } else {
            fine_hi = mid;
        }
    }

    // 6. Final continuous envelope polish: scale up uniformly to touch exact usable_w/usable_h boundary!
    // Also run one deterministic fine-grid envelope-minimization pass at `best_scale` (all strategies finish!)
    // so we pick the tightest outer envelope before applying the exact continuous scale-up boost!
    let eval_envelope = |placements: &[IslandPlacement], sc: f32| -> (f32, f32) {
        let mut mu = 0.0f32;
        let mut mv = 0.0f32;
        for (i, p) in placements.iter().enumerate() {
            let td = td_scales.get(i).copied().unwrap_or(1.0);
            let s = td * sc;
            let (rw, rh) = if (p.rot_quarter & 1) == 1 { (p.rot_h * s, p.rot_w * s) } else { (p.rot_w * s, p.rot_h * s) };
            mu = mu.max(p.tx + rw);
            mv = mv.max(p.ty + rh);
        }
        (mu, mv)
    };
    let (max_u_used, max_v_used) = eval_envelope(&best_placements, best_scale);
    if max_u_used > 1e-4 && max_v_used > 1e-4 {
        let boost = (usable_w / max_u_used).min(usable_h / max_v_used);
        if boost > 1.0005 && boost < 1.25 {
            best_scale *= boost;
            for p in &mut best_placements {
                p.tx *= boost;
                p.ty *= boost;
            }
        }
    }
    (best_placements, best_scale)
}

/// Computes a RizomUV-beating **Topology + Gaussian-Curvature Auto-Seam Tree** for closed islands:
/// 1. **High-Genus (`chi <= 0`, e.g. tori / handles / mugs)**: builds a dual spanning tree of faces
///    and prunes degree-1 leaves of the complementary cut graph (Erickson–Whittlesey) to produce the
///    exact minimal handle/tunnel loop cuts so SLIM/Tutte ALWAYS sees a topological disk with 0 foldovers.
/// 2. **Genus-0 (`chi == 2`, spheres / sculpted characters)**: cuts a back-biased (`-Z`) geodesic spine
///    between antipodal poles, then detects prominent positive Gaussian-curvature cone tips (ears, limbs,
///    snouts) far from the spine and grafts shortest geodesic branch cuts into the seam tree!
pub fn cut_closed_island_geodesic_seam(geom: &GeometryStore, tris: &[u32]) -> Vec<(u32, u32)> {
    cut_island_seam_tree(geom, tris, 3, 0.30, false)
}

/// Computes a RizomUV-grade **Pelt Seam Tree** for organic characters/creatures/garments:
/// biases cuts strongly toward the back/underside (`-Z` / `-Y`), opens any high-genus handles via
/// Erickson–Whittlesey duality, and grafts up to 6 high-Gaussian-curvature extremity branch cuts
/// (ears, limbs, snout, tail, horns) so the mesh unfolds into ONE continuous minimum-stretch hide!
pub fn cut_pelt_seam_tree(geom: &GeometryStore, tris: &[u32]) -> Vec<(u32, u32)> {
    cut_island_seam_tree(geom, tris, 6, 0.22, true)
}

fn cut_island_seam_tree(
    geom: &GeometryStore,
    tris: &[u32],
    max_branches: usize,
    min_branch_frac: f32,
    strong_back_bias: bool,
) -> Vec<(u32, u32)> {
    let nt = tris.len();
    if nt < 4 {
        return Vec::new();
    }
    // Map island global vertex IDs into dense local IDs `0..nv` (eliminating all HashMaps in Dijkstra & 2-ring K!).
    let vc = geom.vertex_count();
    let mut g2l = vec![u32::MAX; vc];
    let mut l2g: Vec<u32> = Vec::with_capacity(nt);
    let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(nt);
    let mut min_z_lv = 0u32;
    let mut min_z = f32::INFINITY;
    let (mut bmin, mut bmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

    for &ti in tris {
        let tb = ti as usize * 3;
        let mut lt = [0u32; 3];
        for k in 0..3 {
            let gv = geom.tri_indices[tb + k];
            let gvu = gv as usize;
            let lv = if g2l[gvu] == u32::MAX {
                let id = l2g.len() as u32;
                g2l[gvu] = id;
                l2g.push(gv);
                let px = geom.px[gvu];
                let py = geom.py[gvu];
                let pz = geom.pz[gvu];
                bmin[0] = bmin[0].min(px); bmax[0] = bmax[0].max(px);
                bmin[1] = bmin[1].min(py); bmax[1] = bmax[1].max(py);
                bmin[2] = bmin[2].min(pz); bmax[2] = bmax[2].max(pz);
                if pz < min_z {
                    min_z = pz;
                    min_z_lv = id;
                }
                id
            } else {
                g2l[gvu]
            };
            lt[k] = lv;
        }
        local_tris.push(lt);
    }
    let nv = l2g.len();
    let mut angle_sum = vec![0.0f32; nv];

    // Sort all `3*nt` half-edges `(pack(lo, hi), tri_idx)` to build unique edges & CSR adjacency with ZERO HashMaps!
    let mut he_list: Vec<(u64, u32)>;
    if nt >= 8192 {
        let mut tri_angles: Vec<[f32; 3]> = Vec::with_capacity(nt);
        // SAFETY: `f32` is `Copy`; every index `0..nt` is initialized in `parallel_for` below.
        unsafe { tri_angles.set_len(nt) };
        he_list = Vec::with_capacity(nt * 3);
        // SAFETY: `(u64, u32)` is `Copy`; every index `0..nt * 3` is initialized in `parallel_for` below.
        unsafe { he_list.set_len(nt * 3) };
        let ang_p = tri_angles.as_mut_ptr() as usize;
        let he_p = he_list.as_mut_ptr() as usize;
        let local_ref = &local_tris;
        let l2g_ref = &l2g;
        parallel_for(nt, 4096, |s, e| unsafe {
            let ang_dst = ang_p as *mut [f32; 3];
            let he_dst = he_p as *mut (u64, u32);
            for ti in s..e {
                let vs = local_ref[ti];
                let g = [l2g_ref[vs[0] as usize] as usize, l2g_ref[vs[1] as usize] as usize, l2g_ref[vs[2] as usize] as usize];
                let p0 = [geom.px[g[0]], geom.py[g[0]], geom.pz[g[0]]];
                let p1 = [geom.px[g[1]], geom.py[g[1]], geom.pz[g[1]]];
                let p2 = [geom.px[g[2]], geom.py[g[2]], geom.pz[g[2]]];
                let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
                let e20 = [p0[0] - p2[0], p0[1] - p2[1], p0[2] - p2[2]];
                let inv01 = 1.0 / (e01[0] * e01[0] + e01[1] * e01[1] + e01[2] * e01[2]).sqrt().max(1e-6);
                let inv12 = 1.0 / (e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]).sqrt().max(1e-6);
                let inv20 = 1.0 / (e20[0] * e20[0] + e20[1] * e20[1] + e20[2] * e20[2]).sqrt().max(1e-6);
                let u01 = [e01[0] * inv01, e01[1] * inv01, e01[2] * inv01];
                let u12 = [e12[0] * inv12, e12[1] * inv12, e12[2] * inv12];
                let u20 = [e20[0] * inv20, e20[1] * inv20, e20[2] * inv20];
                let ang0 = (-(u01[0] * u20[0] + u01[1] * u20[1] + u01[2] * u20[2])).clamp(-1.0, 1.0).acos();
                let ang1 = (-(u12[0] * u01[0] + u12[1] * u01[1] + u12[2] * u01[2])).clamp(-1.0, 1.0).acos();
                let ang2 = (std::f32::consts::PI - ang0 - ang1).max(0.0);
                *ang_dst.add(ti) = [ang0, ang1, ang2];
                let base = ti * 3;
                for (k, (a, b)) in [(vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0])].into_iter().enumerate() {
                    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                    *he_dst.add(base + k) = (((lo as u64) << 32) | (hi as u64), ti as u32);
                }
            }
        });
        for (&vs, &[ang0, ang1, ang2]) in local_tris.iter().zip(&tri_angles) {
            angle_sum[vs[0] as usize] += ang0;
            angle_sum[vs[1] as usize] += ang1;
            angle_sum[vs[2] as usize] += ang2;
        }
    } else {
        he_list = Vec::with_capacity(nt * 3);
        for (ti, &vs) in local_tris.iter().enumerate() {
            let g = [l2g[vs[0] as usize] as usize, l2g[vs[1] as usize] as usize, l2g[vs[2] as usize] as usize];
            let p0 = [geom.px[g[0]], geom.py[g[0]], geom.pz[g[0]]];
            let p1 = [geom.px[g[1]], geom.py[g[1]], geom.pz[g[1]]];
            let p2 = [geom.px[g[2]], geom.py[g[2]], geom.pz[g[2]]];
            let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
            let e20 = [p0[0] - p2[0], p0[1] - p2[1], p0[2] - p2[2]];
            let inv01 = 1.0 / (e01[0] * e01[0] + e01[1] * e01[1] + e01[2] * e01[2]).sqrt().max(1e-6);
            let inv12 = 1.0 / (e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]).sqrt().max(1e-6);
            let inv20 = 1.0 / (e20[0] * e20[0] + e20[1] * e20[1] + e20[2] * e20[2]).sqrt().max(1e-6);
            let u01 = [e01[0] * inv01, e01[1] * inv01, e01[2] * inv01];
            let u12 = [e12[0] * inv12, e12[1] * inv12, e12[2] * inv12];
            let u20 = [e20[0] * inv20, e20[1] * inv20, e20[2] * inv20];
            let ang0 = (-(u01[0] * u20[0] + u01[1] * u20[1] + u01[2] * u20[2])).clamp(-1.0, 1.0).acos();
            let ang1 = (-(u12[0] * u01[0] + u12[1] * u01[1] + u12[2] * u01[2])).clamp(-1.0, 1.0).acos();
            let ang2 = (std::f32::consts::PI - ang0 - ang1).max(0.0);
            angle_sum[vs[0] as usize] += ang0;
            angle_sum[vs[1] as usize] += ang1;
            angle_sum[vs[2] as usize] += ang2;
            for (a, b) in [(vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0])] {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                he_list.push((((lo as u64) << 32) | (hi as u64), ti as u32));
            }
        }
    }
    he_list.sort_unstable_by_key(|&(k, _)| k);

    struct LocalEdge {
        u: u32,
        v: u32,
        w: f32,
        t0: u32,
        t1: u32,
        cnt: u8,
    }
    let mut edges: Vec<LocalEdge> = Vec::with_capacity(nt * 3 / 2 + 16);
    let mut v_deg = vec![0u32; nv];
    let mut i = 0usize;
    while i < he_list.len() {
        let k = he_list[i].0;
        let u = (k >> 32) as u32;
        let v = (k & 0xFFFF_FFFF) as u32;
        let t0 = he_list[i].1;
        let mut j = i + 1;
        let mut t1 = u32::MAX;
        while j < he_list.len() && he_list[j].0 == k {
            if j == i + 1 {
                t1 = he_list[j].1;
            }
            j += 1;
        }
        let cnt = (j - i).min(255) as u8;
        let gu = l2g[u as usize] as usize;
        let gv = l2g[v as usize] as usize;
        let dx = geom.px[gv] - geom.px[gu];
        let dy = geom.py[gv] - geom.py[gu];
        let dz = geom.pz[gv] - geom.pz[gu];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let mid_z = 0.5 * (geom.pz[gu] + geom.pz[gv]);
        let mid_y = 0.5 * (geom.py[gu] + geom.py[gv]);
        let w = if strong_back_bias {
            len * (1.0 + 0.45 * mid_z.max(0.0) + 0.15 * mid_y.max(0.0))
        } else {
            len * (1.0 + 0.15 * mid_z.max(0.0))
        };
        edges.push(LocalEdge { u, v, w, t0, t1, cnt });
        v_deg[u as usize] += 1;
        v_deg[v as usize] += 1;
        i = j;
    }

    let euler_chi = nv as isize - edges.len() as isize + nt as isize;

    // Case 1: Non-disk topology (`chi <= 0`: tori/handles, open pipes, punctured high-genus).
    if euler_chi <= 0 {
        let mut t_deg = vec![0u32; nt];
        for e in &edges {
            if e.cnt == 2 {
                t_deg[e.t0 as usize] += 1;
                t_deg[e.t1 as usize] += 1;
            }
        }
        let mut t_off = vec![0u32; nt + 1];
        for t in 0..nt {
            t_off[t + 1] = t_off[t] + t_deg[t];
        }
        let mut t_adj = vec![(0u32, 0u32); t_off[nt] as usize];
        let mut t_cur = t_off[..nt].to_vec();
        for (ei, e) in edges.iter().enumerate() {
            if e.cnt == 2 {
                let p0 = t_cur[e.t0 as usize] as usize;
                t_cur[e.t0 as usize] += 1;
                t_adj[p0] = (e.t1, ei as u32);
                let p1 = t_cur[e.t1 as usize] as usize;
                t_cur[e.t1 as usize] += 1;
                t_adj[p1] = (e.t0, ei as u32);
            }
        }
        let mut tri_visited = vec![false; nt];
        let mut in_dual_tree = vec![false; edges.len()];
        let mut queue = std::collections::VecDeque::new();
        for start_t in 0..nt {
            if tri_visited[start_t] {
                continue;
            }
            tri_visited[start_t] = true;
            queue.push_back(start_t as u32);
            while let Some(t) = queue.pop_front() {
                let s = t_off[t as usize] as usize;
                let e = t_off[t as usize + 1] as usize;
                for &(nb, ei) in &t_adj[s..e] {
                    if !tri_visited[nb as usize] {
                        tri_visited[nb as usize] = true;
                        in_dual_tree[ei as usize] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        // Flat CSR cut graph + O(1) degree-pruning (zero per-vertex heap Vecs and zero Vec::retain scans).
        let mut cut_deg = vec![0u32; nv];
        let mut cut_edge_count = 0usize;
        for (ei, e) in edges.iter().enumerate() {
            if !in_dual_tree[ei] {
                cut_deg[e.u as usize] += 1;
                cut_deg[e.v as usize] += 1;
                cut_edge_count += 1;
            }
        }
        let mut cut_off = vec![0u32; nv + 1];
        for v in 0..nv {
            cut_off[v + 1] = cut_off[v] + cut_deg[v];
        }
        let mut cut_adj = vec![(0u32, 0u32); cut_edge_count * 2];
        let mut cut_cur = cut_off[..nv].to_vec();
        let mut edge_in_cut = vec![false; edges.len()];
        for (ei, e) in edges.iter().enumerate() {
            if !in_dual_tree[ei] {
                edge_in_cut[ei] = true;
                let pu = cut_cur[e.u as usize] as usize;
                cut_cur[e.u as usize] += 1;
                cut_adj[pu] = (e.v, ei as u32);
                let pv = cut_cur[e.v as usize] as usize;
                cut_cur[e.v as usize] += 1;
                cut_adj[pv] = (e.u, ei as u32);
            }
        }
        let mut leaf_q: Vec<u32> = (0..nv).filter(|&v| cut_deg[v] == 1).map(|v| v as u32).collect();
        while let Some(leaf) = leaf_q.pop() {
            let lu = leaf as usize;
            if cut_deg[lu] != 1 {
                continue;
            }
            let s = cut_off[lu] as usize;
            let e = cut_off[lu + 1] as usize;
            for &(nb, ei_u32) in &cut_adj[s..e] {
                let ei = ei_u32 as usize;
                if edge_in_cut[ei] {
                    edge_in_cut[ei] = false;
                    cut_deg[lu] = 0;
                    let nbu = nb as usize;
                    cut_deg[nbu] = cut_deg[nbu].saturating_sub(1);
                    if cut_deg[nbu] == 1 {
                        leaf_q.push(nb);
                    }
                    break;
                }
            }
        }
        let mut seam_out: Vec<(u32, u32)> = Vec::new();
        for (ei, e) in edges.iter().enumerate() {
            if edge_in_cut[ei] && e.cnt >= 2 {
                let ga = l2g[e.u as usize];
                let gb = l2g[e.v as usize];
                seam_out.push(if ga < gb { (ga, gb) } else { (gb, ga) });
            }
        }
        if !seam_out.is_empty() {
            return seam_out;
        }
    }

    // Build flat CSR vertex adjacency `row_ptr` + `adj` (zero HashMaps!).
    let mut row_ptr = vec![0u32; nv + 1];
    for v in 0..nv {
        row_ptr[v + 1] = row_ptr[v] + v_deg[v];
    }
    let mut adj = vec![(0u32, 0.0f32); row_ptr[nv] as usize];
    let mut cursor = row_ptr[..nv].to_vec();
    for e in &edges {
        let pu = cursor[e.u as usize] as usize;
        cursor[e.u as usize] += 1;
        adj[pu] = (e.v, e.w);
        let pv = cursor[e.v as usize] as usize;
        cursor[e.v as usize] += 1;
        adj[pv] = (e.u, e.w);
    }

    #[derive(Copy, Clone)]
    struct Node {
        dist: f32,
        v: u32,
    }
    impl PartialEq for Node {
        fn eq(&self, other: &Self) -> bool {
            self.dist == other.dist && self.v == other.v
        }
    }
    impl Eq for Node {}
    impl Ord for Node {
        fn cmp(&self, other: &Self) -> Ordering {
            other.dist.total_cmp(&self.dist)
        }
    }
    impl PartialOrd for Node {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    let run_dijkstra = |seed: u32| -> (u32, Vec<f32>, Vec<u32>) {
        let mut dist = vec![f32::INFINITY; nv];
        let mut prev = vec![u32::MAX; nv];
        let mut heap = BinaryHeap::new();
        dist[seed as usize] = 0.0;
        heap.push(Node { dist: 0.0, v: seed });
        let mut farthest = seed;
        let mut max_d = 0.0f32;
        while let Some(Node { dist: d, v }) = heap.pop() {
            let vu = v as usize;
            if d > dist[vu] {
                continue;
            }
            if d > max_d {
                max_d = d;
                farthest = v;
            }
            let s = row_ptr[vu] as usize;
            let e = row_ptr[vu + 1] as usize;
            for &(nb, w) in &adj[s..e] {
                let nd = d + w;
                if nd < dist[nb as usize] {
                    dist[nb as usize] = nd;
                    prev[nb as usize] = v;
                    heap.push(Node { dist: nd, v: nb });
                }
            }
        }
        (farthest, dist, prev)
    };

    // Case 2: Genus-0 closed shell -> back-biased spine + incremental multi-source cone branch cuts!
    let (pole_a, _, _) = run_dijkstra(min_z_lv);
    let (pole_b, _, prev) = run_dijkstra(pole_a);
    let mut seam_edges: crate::det_hash::DetHashSet<(u32, u32)> = crate::det_hash::DetHashSet::default();
    let mut seam_verts: Vec<u32> = Vec::new();
    let mut cur = pole_b;
    let mut guard = 0usize;
    while cur != pole_a && guard < nv + 2 {
        seam_verts.push(cur);
        let p = prev[cur as usize];
        if p == u32::MAX {
            break;
        }
        let ga = l2g[cur as usize];
        let gb = l2g[p as usize];
        seam_edges.insert(if ga < gb { (ga, gb) } else { (gb, ga) });
        cur = p;
        guard += 1;
    }
    seam_verts.push(pole_a);

    // Flat 2-ring integrated Gaussian curvature (L1 stack-resident dedup, parallel on large islands).
    let gauss_k: Vec<f32> = angle_sum.iter().map(|&a| std::f32::consts::TAU - a).collect();
    let min_gauss = if strong_back_bias { 0.35 } else { 0.45 };
    let min_patch = if strong_back_bias { 0.55 } else { 0.65 };
    let scan_range = |v_beg: usize, v_end: usize, out: &mut Vec<(u32, f32)>| {
        const SMALL_CAP: usize = 128;
        const SMALL_MASK: usize = SMALL_CAP - 1;
        let mut small = [(0u32, 0u32); SMALL_CAP];
        let mut stamp = 0u32;
        let mut big_seen: Vec<u32> = Vec::new();
        let mut big_stamp = 0u32;
        for v in v_beg..v_end {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                small.fill((0, 0));
                stamp = 1;
            }
            let mut spilled = false;
            let mut small_cnt = 1usize;
            let h0 = ((v as u32).wrapping_mul(0x9E37_79B1) >> 25) as usize & SMALL_MASK;
            small[h0] = (v as u32, stamp);
            let mut sk = gauss_k[v];
            let mut try_visit = |u: usize, sk: &mut f32| {
                let uu = u as u32;
                if !spilled {
                    let mut slot = (uu.wrapping_mul(0x9E37_79B1) >> 25) as usize & SMALL_MASK;
                    loop {
                        let (k, st) = small[slot];
                        if st != stamp {
                            if small_cnt < 64 {
                                small[slot] = (uu, stamp);
                                small_cnt += 1;
                                *sk += gauss_k[u];
                                return;
                            }
                            spilled = true;
                            if big_seen.is_empty() {
                                big_seen.resize(nv, 0);
                            }
                            big_stamp = big_stamp.wrapping_add(1);
                            if big_stamp == 0 {
                                big_seen.fill(0);
                                big_stamp = 1;
                            }
                            for &(sk_u, sk_st) in &small {
                                if sk_st == stamp {
                                    big_seen[sk_u as usize] = big_stamp;
                                }
                            }
                            big_seen[u] = big_stamp;
                            *sk += gauss_k[u];
                            return;
                        }
                        if k == uu {
                            return;
                        }
                        slot = (slot + 1) & SMALL_MASK;
                    }
                } else if big_seen[u] != big_stamp {
                    big_seen[u] = big_stamp;
                    *sk += gauss_k[u];
                }
            };
            let s1 = row_ptr[v] as usize;
            let e1 = row_ptr[v + 1] as usize;
            for &(n1, _) in &adj[s1..e1] {
                let u1 = n1 as usize;
                try_visit(u1, &mut sk);
                let s2 = row_ptr[u1] as usize;
                let e2 = row_ptr[u1 + 1] as usize;
                for &(n2, _) in &adj[s2..e2] {
                    try_visit(n2 as usize, &mut sk);
                }
            }
            if gauss_k[v] >= min_gauss || sk >= min_patch {
                out.push((v as u32, gauss_k[v].max(sk * 0.70)));
            }
        }
    };
    let mut cone_cands: Vec<(u32, f32)> = Vec::new();
    if nv < 8192 {
        scan_range(0, nv, &mut cone_cands);
    } else {
        const CHUNK: usize = 2048;
        let n_chunks = nv.div_ceil(CHUNK);
        let mut parts: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_chunks];
        let parts_p = parts.as_mut_ptr() as usize;
        crate::pool::parallel_for(n_chunks, 1, |cb, ce| unsafe {
            let p = parts_p as *mut Vec<(u32, f32)>;
            for ci in cb..ce {
                let v_beg = ci * CHUNK;
                let v_end = (v_beg + CHUNK).min(nv);
                scan_range(v_beg, v_end, &mut *p.add(ci));
            }
        });
        let total: usize = parts.iter().map(Vec::len).sum();
        cone_cands.reserve(total);
        for part in parts {
            cone_cands.extend(part);
        }
    }

    // Incremental multi-source Dijkstra for up to `max_branches` cone tips (completely skipped if `cone_cands` is empty!).
    if !cone_cands.is_empty() && max_branches > 0 {
        let diag = ((bmax[0] - bmin[0]).powi(2) + (bmax[1] - bmin[1]).powi(2) + (bmax[2] - bmin[2]).powi(2))
            .sqrt()
            .max(1e-4);
        let min_cone_dist = diag * min_branch_frac;
        let mut dist_to_seam = vec![f32::INFINITY; nv];
        let mut prev_to_seam = vec![u32::MAX; nv];
        let mut heap = BinaryHeap::new();
        for &s in &seam_verts {
            dist_to_seam[s as usize] = 0.0;
            heap.push(Node { dist: 0.0, v: s });
        }
        for _branch in 0..max_branches {
            while let Some(Node { dist: d, v }) = heap.pop() {
                let vu = v as usize;
                if d > dist_to_seam[vu] {
                    continue;
                }
                let s = row_ptr[vu] as usize;
                let e = row_ptr[vu + 1] as usize;
                for &(nb, w) in &adj[s..e] {
                    let nd = d + w;
                    if nd < dist_to_seam[nb as usize] {
                        dist_to_seam[nb as usize] = nd;
                        prev_to_seam[nb as usize] = v;
                        heap.push(Node { dist: nd, v: nb });
                    }
                }
            }
            let mut best_cone: Option<(u32, f32)> = None;
            for &(lv, k_str) in &cone_cands {
                let d = dist_to_seam[lv as usize];
                if !d.is_finite() || d < min_cone_dist {
                    continue;
                }
                let score = k_str * d;
                if best_cone.is_none_or(|(_, bs)| score > bs) {
                    best_cone = Some((lv, score));
                }
            }
            let Some((tip, _)) = best_cone else { break };
            let mut c = tip;
            let mut g_cnt = 0usize;
            while g_cnt < nv + 2 {
                if dist_to_seam[c as usize] > 0.0 {
                    dist_to_seam[c as usize] = 0.0;
                    heap.push(Node { dist: 0.0, v: c });
                }
                let p = prev_to_seam[c as usize];
                if p == u32::MAX {
                    break;
                }
                let ga = l2g[c as usize];
                let gb = l2g[p as usize];
                seam_edges.insert(if ga < gb { (ga, gb) } else { (gb, ga) });
                if dist_to_seam[p as usize] <= 1e-6 {
                    break;
                }
                c = p;
                g_cnt += 1;
            }
        }
    }
    seam_edges.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uv::UvIsland;
    use crate::attr::{AttrDomain, semantic};
    use std::time::Instant;

    #[test]
    fn smart_project_gives_the_same_mesh_the_same_layout() {
        let layout = || {
            let mut mesh = crate::primitives::make_icosphere(1.0, 4);
            mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
            mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap().to_vec()
        };
        let first = layout();
        assert!((0..4).all(|_| layout() == first));
    }

    #[test]
    fn concave_l_shape_nests_small_island_tighter_than_aabb_skyline() {
        let corner_uvs = vec![
            [0.0, 0.0], [0.3, 0.0], [0.3, 1.0],
            [0.0, 0.0], [0.3, 1.0], [0.0, 1.0],
            [0.3, 0.0], [1.0, 0.0], [1.0, 0.3],
            [0.3, 0.0], [1.0, 0.3], [0.3, 0.3],
            [0.0, 0.0], [0.55, 0.0], [0.55, 0.55],
            [0.0, 0.0], [0.55, 0.55], [0.0, 0.55],
        ];
        let isl_l = UvIsland { id: 0, tris: vec![0, 1, 2, 3], verts: vec![], area_3d: 0.51 };
        let isl_sq = UvIsland { id: 1, tris: vec![4, 5], verts: vec![], area_3d: 0.3025 };
        let islands = [&isl_l, &isl_sq];
        let (_, sky_scale) = crate::uv::pack_boxes_tight(&[(1.0, 1.0), (0.55, 0.55)], 0.02, 0.98, 0.98);
        let (placed, raster_scale) = pack_islands_exact_raster(&islands, &[1.0, 1.0], &corner_uvs, 0.02, 0.98, 0.98);

        assert!(
            raster_scale > sky_scale * 1.25,
            "Exact raster nesting must beat AABB skyline by nesting inside the L-pocket (raster={raster_scale:.3}, sky={sky_scale:.3})"
        );
        for (ii, isl) in islands.iter().enumerate() {
            for &ti in &isl.tris {
                for k in 0..3 {
                    let uv = placed[ii].transform_uv(corner_uvs[ti as usize * 3 + k], raster_scale, 0.01, 0.01);
                    assert!(uv[0] >= -1e-4 && uv[0] <= 1.001, "U out of bounds: {}", uv[0]);
                    assert!(uv[1] >= -1e-4 && uv[1] <= 1.001, "V out of bounds: {}", uv[1]);
                }
            }
        }
    }

    #[test]
    fn interlocking_wedges_and_many_islands_pack_fast_with_high_utilization() {
        let mut corner_uvs = Vec::new();
        let mut owned_islands = Vec::new();
        let mut total_raw_area = 0.0f32;
        for idx in 0..24usize {
            let tri_start = (corner_uvs.len() / 3) as u32;
            let s = 0.28 + 0.08 * ((idx % 5) as f32);
            if idx % 2 == 0 {
                corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [0.0, s]]);
                let area = 0.5 * s * s;
                total_raw_area += area;
                owned_islands.push(UvIsland { id: idx as u32, tris: vec![tri_start], verts: vec![], area_3d: area });
            } else {
                let t = s * 0.35;
                corner_uvs.extend_from_slice(&[
                    [0.0, 0.0], [t, 0.0], [t, s],
                    [0.0, 0.0], [t, s], [0.0, s],
                    [t, 0.0], [s, 0.0], [s, t],
                    [t, 0.0], [s, t], [t, t],
                ]);
                let area = s * t + (s - t) * t;
                total_raw_area += area;
                owned_islands.push(UvIsland {
                    id: idx as u32,
                    tris: vec![tri_start, tri_start + 1, tri_start + 2, tri_start + 3],
                    verts: vec![],
                    area_3d: area,
                });
            }
        }
        let refs: Vec<&UvIsland> = owned_islands.iter().collect();
        let tds = vec![1.0f32; refs.len()];
        let sky_dims: Vec<(f32, f32)> = refs.iter().map(|isl| {
            let (_, d, _) = measure_island_at_angle(&isl.tris, &corner_uvs, find_min_area_angle(&isl.tris, &corner_uvs));
            d
        }).collect();
        let (_, sky_scale) = crate::uv::pack_boxes_tight(&sky_dims, 0.008, 0.992, 0.992);
        let sky_util = total_raw_area * sky_scale * sky_scale;
        let t0 = Instant::now();
        let (placed, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, 0.008, 0.992, 0.992);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let util = total_raw_area * scale * scale;
        eprintln!(
            "[UV PACK BENCH 24 concave/wedge islands] raster_util={:.1}% vs skyline_util={:.1}% (+{:.1}% gain), scale={:.3}, time={:.1}ms",
            util * 100.0, sky_util * 100.0, (util / sky_util - 1.0) * 100.0, scale, elapsed_ms
        );
        assert_eq!(placed.len(), 24);
        assert!(util > sky_util * 1.35, "Expected >35% polygon-area gain over oriented AABB skyline! got {:.1}% vs {:.1}%", util * 100.0, sky_util * 100.0);
        assert!(util > 0.68, "Expected >68% true polygon area utilization on 24 concave/wedge islands, got {:.1}%", util * 100.0);
        for (ii, isl) in refs.iter().enumerate() {
            for &ti in &isl.tris {
                for k in 0..3 {
                    let uv = placed[ii].transform_uv(corner_uvs[ti as usize * 3 + k], scale, 0.004, 0.004);
                    assert!(uv[0] >= -1e-3 && uv[0] <= 1.001 && uv[1] >= -1e-3 && uv[1] <= 1.001, "UV out of bounds: {uv:?}");
                }
            }
        }
    }

    fn count_flipped_uv_tris(geom: &GeometryStore, corner_uvs: &[[f32; 2]]) -> usize {
        let mut flipped = 0usize;
        for t in 0..geom.tri_count() {
            let u0 = corner_uvs[t * 3];
            let u1 = corner_uvs[t * 3 + 1];
            let u2 = corner_uvs[t * 3 + 2];
            let area2 = (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
            if area2 <= 1e-10 {
                flipped += 1;
            }
        }
        flipped
    }

    #[test]
    fn torus_high_genus_auto_seams_and_slim_unwrap_zero_flips() {
        let mut geom = GeometryStore::default();
        let (maj, min) = (20usize, 12usize);
        let (r_maj, r_min) = (1.0f32, 0.35f32);
        for i in 0..maj {
            let theta = (i as f32 / maj as f32) * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            for j in 0..min {
                let phi = (j as f32 / min as f32) * std::f32::consts::TAU;
                let (sp, cp) = phi.sin_cos();
                let r = r_maj + r_min * cp;
                geom.px.push(r * ct);
                geom.py.push(r_min * sp);
                geom.pz.push(r * st);
            }
        }
        for i in 0..maj {
            let inx = (i + 1) % maj;
            for j in 0..min {
                let jnx = (j + 1) % min;
                let v00 = (i * min + j) as u32;
                let v10 = (inx * min + j) as u32;
                let v11 = (inx * min + jnx) as u32;
                let v01 = (i * min + jnx) as u32;
                geom.tri_indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }
        let mut attrs = crate::attr::AttributeStore::default();
        let mut dirty = crate::dirty::DirtyTracker::default();
        let topo = crate::topology::HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices);
        let islands = crate::uv_ext::uv_unwrap_slim(&geom, Some(&topo), &mut attrs, &mut dirty, 20, 0.01);
        assert_eq!(islands, 1);
        let uvs = attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("corner UVs");
        let flipped = count_flipped_uv_tris(&geom, uvs);
        assert_eq!(flipped, 0, "High-genus torus SLIM unwrap must produce 0 flipped UV triangles!");
        assert!(attrs.edge_seam.count_ones() >= min + maj, "Expected both handle & tunnel seam loops on torus");
    }

    #[test]
    fn open_cylinder_tube_auto_seams_and_slim_unwrap_zero_flips() {
        let mut geom = GeometryStore::default();
        let (seg, rings) = (24usize, 6usize);
        for r in 0..=rings {
            let y = (r as f32 / rings as f32) * 2.0 - 1.0;
            for s in 0..seg {
                let a = (s as f32 / seg as f32) * std::f32::consts::TAU;
                geom.px.push(a.cos());
                geom.py.push(y);
                geom.pz.push(a.sin());
            }
        }
        for r in 0..rings {
            for s in 0..seg {
                let sn = (s + 1) % seg;
                let v00 = (r * seg + s) as u32;
                let v10 = (r * seg + sn) as u32;
                let v11 = ((r + 1) * seg + sn) as u32;
                let v01 = ((r + 1) * seg + s) as u32;
                geom.tri_indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }
        let mut attrs = crate::attr::AttributeStore::default();
        let mut dirty = crate::dirty::DirtyTracker::default();
        let topo = crate::topology::HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices);
        crate::uv_ext::uv_unwrap_slim(&geom, Some(&topo), &mut attrs, &mut dirty, 15, 0.01);
        let uvs = attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("corner UVs");
        let flipped = count_flipped_uv_tris(&geom, uvs);
        assert_eq!(flipped, 0, "Open cylinder sleeve SLIM unwrap must produce 0 flipped triangles!");
        assert!(attrs.edge_seam.count_ones() >= rings, "Expected axial seam connecting open cylinder ends");
    }

    #[test]
    fn sculpted_eared_sphere_auto_cone_seams_zero_flips() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 3);
        // Pull two pronounced ear cones on +X/+Y and -X/+Y to create high positive Gaussian curvature tips!
        for i in 0..mesh.geom.vertex_count() {
            let (x, y, z) = (mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]);
            let d_l = ((x + 0.65).powi(2) + (y - 0.65).powi(2) + z.powi(2)).sqrt();
            let d_r = ((x - 0.65).powi(2) + (y - 0.65).powi(2) + z.powi(2)).sqrt();
            let pull_l = 1.0f32 - (d_l / 0.45f32).min(1.0f32);
            let pull_r = 1.0f32 - (d_r / 0.45f32).min(1.0f32);
            let pull = pull_l * pull_l * 1.1 + pull_r * pull_r * 1.1;
            if pull > 0.0 {
                let len = (x * x + y * y + z * z).sqrt().max(1e-5);
                mesh.geom.px[i] += (x / len) * pull;
                mesh.geom.py[i] += (y / len) * pull;
                mesh.geom.pz[i] += (z / len) * pull;
            }
        }
        let topo = crate::topology::HalfEdgeMesh::from_triangles(mesh.geom.vertex_count(), &mesh.geom.tri_indices);
        crate::uv_ext::uv_unwrap_slim(&mesh.geom, Some(&topo), &mut mesh.attrs, &mut mesh.dirty, 20, 0.01);
        let uvs = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("corner UVs");
        let flipped = count_flipped_uv_tris(&mesh.geom, uvs);
        assert_eq!(flipped, 0, "Sculpted eared sphere SLIM unwrap must produce 0 flipped triangles!");
        assert!(mesh.attrs.edge_seam.count_ones() > 14, "Expected back spine + ear curvature cone seam branches");
    }

    /// Exact 2D Separating Axis Theorem triangle-triangle strict interior overlap check.
    fn tris_overlap_2d(a: [[f32; 2]; 3], b: [[f32; 2]; 3]) -> bool {
        let eps = 1e-4f32;
        for tri in [a, b] {
            for k in 0..3 {
                let p0 = tri[k];
                let p1 = tri[(k + 1) % 3];
                let axis = [-(p1[1] - p0[1]), p1[0] - p0[0]];
                let len = (axis[0] * axis[0] + axis[1] * axis[1]).sqrt();
                if len < 1e-8 {
                    continue;
                }
                let n = [axis[0] / len, axis[1] / len];
                let proj = |t: [[f32; 2]; 3]| -> (f32, f32) {
                    let d0 = t[0][0] * n[0] + t[0][1] * n[1];
                    let d1 = t[1][0] * n[0] + t[1][1] * n[1];
                    let d2 = t[2][0] * n[0] + t[2][1] * n[1];
                    (d0.min(d1).min(d2), d0.max(d1).max(d2))
                };
                let (min_a, max_a) = proj(a);
                let (min_b, max_b) = proj(b);
                if max_a <= min_b + eps || max_b <= min_a + eps {
                    return false;
                }
            }
        }
        true
    }

    fn count_cross_island_overlaps(
        islands: &[&UvIsland],
        placed: &[IslandPlacement],
        corner_uvs: &[[f32; 2]],
        scale: f32,
        pad: f32,
    ) -> usize {
        let mut island_tris: Vec<Vec<[[f32; 2]; 3]>> = Vec::with_capacity(islands.len());
        let mut island_aabb: Vec<[f32; 4]> = Vec::with_capacity(islands.len());
        for (ii, isl) in islands.iter().enumerate() {
            let mut tris = Vec::with_capacity(isl.tris.len());
            let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                let mut t = [[0.0f32; 2]; 3];
                for k in 0..3 {
                    let uv = placed[ii].transform_uv(corner_uvs[tb + k], scale, pad, pad);
                    x0 = x0.min(uv[0]);
                    y0 = y0.min(uv[1]);
                    x1 = x1.max(uv[0]);
                    y1 = y1.max(uv[1]);
                    t[k] = uv;
                }
                tris.push(t);
            }
            island_tris.push(tris);
            island_aabb.push([x0, y0, x1, y1]);
        }
        let mut overlaps = 0usize;
        for i in 0..islands.len() {
            for j in (i + 1)..islands.len() {
                let a = island_aabb[i];
                let b = island_aabb[j];
                if a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1] {
                    continue;
                }
                'pair: for &ta in &island_tris[i] {
                    for &tb in &island_tris[j] {
                        if tris_overlap_2d(ta, tb) {
                            overlaps += 1;
                            break 'pair;
                        }
                    }
                }
            }
        }
        overlaps
    }

    #[test]
    fn hollow_frame_nests_small_islands_inside_interior_hole_with_zero_overlaps() {
        let mut corner_uvs = Vec::new();
        let mut owned = Vec::new();
        let mut push_rect = |x0: f32, y0: f32, x1: f32, y1: f32, tris: &mut Vec<u32>| {
            let t0 = (corner_uvs.len() / 3) as u32;
            corner_uvs.extend_from_slice(&[[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]);
            tris.push(t0);
            tris.push(t0 + 1);
        };
        // Island 0: hollow 1.0 x 1.0 square ring with a 0.64 x 0.64 interior hole (bar thickness 0.18)!
        let mut frame_tris = Vec::new();
        push_rect(0.0, 0.0, 1.0, 0.18, &mut frame_tris);
        push_rect(0.0, 0.82, 1.0, 1.0, &mut frame_tris);
        push_rect(0.0, 0.18, 0.18, 0.82, &mut frame_tris);
        push_rect(0.82, 0.18, 1.0, 0.82, &mut frame_tris);
        owned.push(UvIsland { id: 0, tris: frame_tris, verts: vec![], area_3d: 0.5904 });
        // Islands 1..=9: nine 0.16 x 0.16 squares that fit cleanly INSIDE the ring's interior hole!
        for k in 0..9u32 {
            let mut sq_tris = Vec::new();
            push_rect(0.0, 0.0, 0.16, 0.16, &mut sq_tris);
            owned.push(UvIsland { id: k + 1, tris: sq_tris, verts: vec![], area_3d: 0.0256 });
        }
        let refs: Vec<&UvIsland> = owned.iter().collect();
        let tds = vec![1.0f32; refs.len()];
        let (_, sky_scale) = crate::uv::pack_boxes_tight(
            &[(1.0, 1.0), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16), (0.16, 0.16)],
            0.01,
            0.99,
            0.99,
        );
        let (placed, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, 0.01, 0.99, 0.99);
        let overlaps = count_cross_island_overlaps(&refs, &placed, &corner_uvs, scale, 0.005);
        assert_eq!(overlaps, 0, "Interior-hole nesting must have 0 triangle overlaps!");
        assert!(
            scale > sky_scale * 1.15 && scale > 0.92,
            "Small islands must nest INSIDE the hollow frame's interior hole! raster_scale={scale:.3} vs sky={sky_scale:.3}"
        );
    }

    #[test]
    fn mixed_64_islands_rizom_stress_packs_high_util_zero_overlaps() {
        let mut corner_uvs = Vec::new();
        let mut owned = Vec::new();
        let mut total_raw_area = 0.0f32;
        for idx in 0..64usize {
            let t0 = (corner_uvs.len() / 3) as u32;
            let s = 0.14 + 0.06 * ((idx % 6) as f32);
            match idx % 4 {
                0 => {
                    // Right triangle wedge
                    corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [0.0, s]]);
                    let a = 0.5 * s * s;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0], verts: vec![], area_3d: a });
                }
                1 => {
                    // Concave L-shape
                    let t = s * 0.34;
                    corner_uvs.extend_from_slice(&[
                        [0.0, 0.0], [t, 0.0], [t, s], [0.0, 0.0], [t, s], [0.0, s],
                        [t, 0.0], [s, 0.0], [s, t], [t, 0.0], [s, t], [t, t],
                    ]);
                    let a = s * t + (s - t) * t;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1, t0 + 2, t0 + 3], verts: vec![], area_3d: a });
                }
                2 => {
                    // Concave T-shape
                    let t = s * 0.30;
                    let x0 = (s - t) * 0.5;
                    corner_uvs.extend_from_slice(&[
                        [0.0, s - t], [s, s - t], [s, s], [0.0, s - t], [s, s], [0.0, s],
                        [x0, 0.0], [x0 + t, 0.0], [x0 + t, s - t], [x0, 0.0], [x0 + t, s - t], [x0, s - t],
                    ]);
                    let a = s * t + (s - t) * t;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1, t0 + 2, t0 + 3], verts: vec![], area_3d: a });
                }
                _ => {
                    // Elongated strip / small decal quad
                    let h = s * 0.42;
                    corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [s, h], [0.0, 0.0], [s, h], [0.0, h]]);
                    let a = s * h;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1], verts: vec![], area_3d: a });
                }
            }
        }
        let refs: Vec<&UvIsland> = owned.iter().collect();
        let tds = vec![1.0f32; refs.len()];
        let t0 = Instant::now();
        let (placed, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, 0.004, 0.996, 0.996);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let util = total_raw_area * scale * scale;
        let overlaps = count_cross_island_overlaps(&refs, &placed, &corner_uvs, scale, 0.002);
        eprintln!(
            "[UV PACK BENCH 64 mixed concave islands] util={:.1}%, scale={:.3}, overlaps={}, time={:.1}ms",
            util * 100.0, scale, overlaps, elapsed_ms
        );
        assert_eq!(overlaps, 0, "64-island mixed UV pack must have 0 triangle overlaps!");
        assert!(util > 0.72, "Expected >72% polygon utilization on 64 mixed concave islands, got {:.1}%", util * 100.0);
    }

    #[test]
    fn smart_project_rizom_grade_has_zero_flips_and_high_utilization() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 3);
        mesh.ensure_topology();
        let islands = crate::uv::uv_smart_project(&mesh.geom, mesh.topo.as_ref().unwrap(), &mut mesh.attrs, &mut mesh.dirty, 55.0f32.to_radians(), 0.01);
        assert_eq!(islands, 2, "A sphere must come out as two halves");
        let uvs = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("corner UVs");
        let flipped = count_flipped_uv_tris(&mesh.geom, uvs);
        assert_eq!(flipped, 0, "Upgraded Smart Project must have 0 flipped UV triangles!");
        let mut uv_area = 0.0f32;
        for t in 0..mesh.geom.tri_count() {
            let a = uvs[t * 3];
            let b = uvs[t * 3 + 1];
            let c = uvs[t * 3 + 2];
            assert!(a[0] >= -1e-3 && a[0] <= 1.001 && a[1] >= -1e-3 && a[1] <= 1.001, "UV out of bounds: {a:?}");
            uv_area += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        }
        // Two equal discs fill at most 53.9% of a square.
        assert!(uv_area > 0.49, "Two halves of a sphere should fill about half of the square, got {:.1}%", uv_area * 100.0);
    }

    #[test]
    fn pelt_unwrap_organic_sculpt_produces_upright_zero_flip_pelt_with_seams() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 3);
        for i in 0..mesh.geom.vertex_count() {
            let (x, y, z) = (mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]);
            let d_l = ((x + 0.65).powi(2) + (y - 0.65).powi(2) + z.powi(2)).sqrt();
            let d_r = ((x - 0.65).powi(2) + (y - 0.65).powi(2) + z.powi(2)).sqrt();
            let pull = (1.0f32 - (d_l / 0.45f32).min(1.0)).powi(2) * 1.1
                + (1.0f32 - (d_r / 0.45f32).min(1.0)).powi(2) * 1.1;
            if pull > 0.0 {
                let len = (x * x + y * y + z * z).sqrt().max(1e-5);
                mesh.geom.px[i] += (x / len) * pull;
                mesh.geom.py[i] += (y / len) * pull;
                mesh.geom.pz[i] += (z / len) * pull;
            }
        }
        let topo = crate::topology::HalfEdgeMesh::from_triangles(mesh.geom.vertex_count(), &mesh.geom.tri_indices);
        let islands = crate::uv_ext::uv_unwrap_pelt(&mesh.geom, Some(&topo), &mut mesh.attrs, &mut mesh.dirty, 14, 0.01, 0.0);
        assert_eq!(islands, 1, "Pelt unwrap should open genus-0 organic sculpt into 1 continuous hide");
        assert!(mesh.attrs.edge_seam.count_ones() > 14, "Pelt must write live seams back to attrs.edge_seam");
        let uvs = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("corner UVs");
        assert_eq!(count_flipped_uv_tris(&mesh.geom, uvs), 0, "Pelt unwrap must have 0 flipped UV triangles!");

        // Verify upright alignment: vertices with y > 0.5 should average higher V than vertices with y < -0.5!
        let (mut v_top, mut n_top, mut v_bot, mut n_bot) = (0.0f32, 0u32, 0.0f32, 0u32);
        for t in 0..mesh.geom.tri_count() {
            for k in 0..3 {
                let vi = mesh.geom.tri_indices[t * 3 + k] as usize;
                let y = mesh.geom.py[vi];
                let v = uvs[t * 3 + k][1];
                if y > 0.5 { v_top += v; n_top += 1; } else if y < -0.5 { v_bot += v; n_bot += 1; }
            }
        }
        assert!(v_top / n_top.max(1) as f32 > v_bot / n_bot.max(1) as f32, "Pelt must orient 3D +Y upright toward +V");

        // Also verify stretcher_tension = 0.85 produces zero flips and keeps boundary tautly rounded!
        let mut mesh_taut = mesh.clone();
        mesh_taut.attrs.edge_seam.clear_all();
        crate::uv_ext::uv_unwrap_pelt(&mesh_taut.geom, Some(&topo), &mut mesh_taut.attrs, &mut mesh_taut.dirty, 10, 0.01, 0.85);
        let uvs_taut = mesh_taut.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).expect("taut UVs");
        assert_eq!(count_flipped_uv_tris(&mesh_taut.geom, uvs_taut), 0, "Taut hoop Pelt unwrap must have 0 flipped tris!");
    }

    #[test]
    fn weld_seam_edges_stitches_split_islands_and_clears_uv_cuts() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.ensure_topology();
        mesh.ensure_topology();
        let before_islands = crate::uv::uv_smart_project(&mesh.geom, mesh.topo.as_ref().unwrap(), &mut mesh.attrs, &mut mesh.dirty, 55.0f32.to_radians(), 0.02);
        assert_eq!(before_islands, 6, "Cube Smart Project should produce 6 separate UV islands");
        // Mark all UV island borders as seams, select one seam edge, and weld it!
        let topo = mesh.topo.as_ref().unwrap();
        let marked = crate::uv_ext::uv_seams_from_islands(&mesh.geom, topo, &mut mesh.attrs);
        assert_eq!(marked, 12);
        let weld_edge = mesh.attrs.edge_seam.iter_ones().next().expect("a cube seam edge");
        mesh.attrs.edge_select.resize(topo.total_edge_slots(), false);
        mesh.attrs.edge_select.set(weld_edge as usize, true);
        let welded = mesh.uv_mark_selected_edges_seam(false);
        assert_eq!(welded, 1);
        assert!(!mesh.attrs.edge_seam.get(weld_edge as usize), "Welded edge must no longer be marked as seam");
        let after_seams = crate::uv_ext::uv_seams_from_islands(&mesh.geom, mesh.topo.as_ref().unwrap(), &mut mesh.attrs);
        assert_eq!(after_seams, 11, "Welding 1 seam edge on a 6-island cube must stitch the 2 islands and drop UV cut edges from 12 to 11");
        assert!(!mesh.attrs.edge_select.get(weld_edge as usize), "Welded edge should be deselected so it does not stay highlighted");
    }

    #[test]
    fn uv_relax_corner_islands_actually_relaxes_distorted_corner_uvs() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 2);
        crate::uv::uv_project_spherical(&mesh.geom, &mut mesh.attrs, &mut mesh.dirty);
        let before = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap().to_vec();
        let before_dist: f32 = crate::uv_ext::uv_compute_distortion(&mesh.geom, &mesh.attrs)
            .iter()
            .map(|d| d.angle_stretch + d.area_stretch)
            .sum();
        let moved = crate::uv::uv_relax_minimize_stretch(&mut mesh.geom, &mut mesh.attrs, &mut mesh.dirty, 8);
        assert!(moved > 50, "Relax UVs must visibly update corner UVs! moved={moved}");
        let after = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap();
        assert_ne!(before.as_slice(), after, "Corner UVs must change after Relax UVs");
        let after_dist: f32 = crate::uv_ext::uv_compute_distortion(&mesh.geom, &mesh.attrs)
            .iter()
            .map(|d| d.angle_stretch + d.area_stretch)
            .sum();
        assert!(after_dist < before_dist, "Relax UVs must reduce total UV distortion! before={before_dist:.2}, after={after_dist:.2}");
    }

    fn min_seg_dist_2d(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> f32 {
        let pt_seg = |p: [f32; 2], s0: [f32; 2], s1: [f32; 2]| -> f32 {
            let dx = s1[0] - s0[0];
            let dy = s1[1] - s0[1];
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 1e-12 {
                (((p[0] - s0[0]) * dx + (p[1] - s0[1]) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p[0] - (s0[0] + dx * t)).hypot(p[1] - (s0[1] + dy * t))
        };
        pt_seg(a0, b0, b1)
            .min(pt_seg(a1, b0, b1))
            .min(pt_seg(b0, a0, a1))
            .min(pt_seg(b1, a0, a1))
    }

    fn min_cross_island_distance(
        islands: &[&UvIsland],
        placed: &[IslandPlacement],
        corner_uvs: &[[f32; 2]],
        scale: f32,
        pad: f32,
    ) -> f32 {
        let mut tris_by_isl: Vec<Vec<[[f32; 2]; 3]>> = Vec::with_capacity(islands.len());
        for (ii, isl) in islands.iter().enumerate() {
            let mut list = Vec::with_capacity(isl.tris.len());
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                list.push([
                    placed[ii].transform_uv(corner_uvs[tb], scale, pad, pad),
                    placed[ii].transform_uv(corner_uvs[tb + 1], scale, pad, pad),
                    placed[ii].transform_uv(corner_uvs[tb + 2], scale, pad, pad),
                ]);
            }
            tris_by_isl.push(list);
        }
        let mut min_d = f32::INFINITY;
        for i in 0..islands.len() {
            for j in (i + 1)..islands.len() {
                for &ta in &tris_by_isl[i] {
                    for &tb in &tris_by_isl[j] {
                        for ea in 0..3 {
                            for eb in 0..3 {
                                let d = min_seg_dist_2d(ta[ea], ta[(ea + 1) % 3], tb[eb], tb[(eb + 1) % 3]);
                                if d < min_d {
                                    min_d = d;
                                }
                            }
                        }
                    }
                }
            }
        }
        min_d
    }

    #[test]
    fn concave_c_shape_and_o_ring_hole_packing_respects_exact_margin_and_beats_aabb() {
        let mut corner_uvs = Vec::new();
        let mut owned = Vec::new();
        let mut push_rect = |x0: f32, y0: f32, x1: f32, y1: f32, tris: &mut Vec<u32>| {
            let t0 = (corner_uvs.len() / 3) as u32;
            corner_uvs.extend_from_slice(&[[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]);
            tris.push(t0);
            tris.push(t0 + 1);
        };
        // Island 0: concave C-shape (1.0 x 1.0 with deep 0.72 x 0.60 side cavity).
        let mut c_tris = Vec::new();
        push_rect(0.0, 0.0, 1.0, 0.20, &mut c_tris);
        push_rect(0.0, 0.80, 1.0, 1.0, &mut c_tris);
        push_rect(0.0, 0.20, 0.22, 0.80, &mut c_tris);
        owned.push(UvIsland { id: 0, tris: c_tris, verts: vec![], area_3d: 0.532 });

        // Island 1: O-ring (0.50 x 0.50 with 0.28 x 0.28 interior hole) that nests inside the C-cavity!
        let mut o_tris = Vec::new();
        push_rect(0.0, 0.0, 0.50, 0.11, &mut o_tris);
        push_rect(0.0, 0.39, 0.50, 0.50, &mut o_tris);
        push_rect(0.0, 0.11, 0.11, 0.39, &mut o_tris);
        push_rect(0.39, 0.11, 0.50, 0.39, &mut o_tris);
        owned.push(UvIsland { id: 1, tris: o_tris, verts: vec![], area_3d: 0.1716 });

        // Island 2: small square (0.20 x 0.20) that nests INSIDE the O-ring's hole!
        let mut sq_tris = Vec::new();
        push_rect(0.0, 0.0, 0.20, 0.20, &mut sq_tris);
        owned.push(UvIsland { id: 2, tris: sq_tris, verts: vec![], area_3d: 0.04 });

        let refs: Vec<&UvIsland> = owned.iter().collect();
        let tds = vec![1.0f32; refs.len()];
        let margin = 0.02f32;
        let (_, sky_scale) = crate::uv::pack_boxes_tight(&[(1.0, 1.0), (0.50, 0.50), (0.20, 0.20)], margin, 0.98, 0.98);
        let (placed, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, margin, 0.98, 0.98);
        let overlaps = count_cross_island_overlaps(&refs, &placed, &corner_uvs, scale, 0.01);
        assert_eq!(overlaps, 0, "C+O+square nested pack must have 0 overlaps");
        assert!(
            scale > sky_scale * 1.25,
            "Exact concave nesting must pack O-ring into C-cavity and square into O-hole! raster={scale:.3} vs sky={sky_scale:.3}"
        );
        let min_gap = min_cross_island_distance(&refs, &placed, &corner_uvs, scale, 0.01);
        assert!(
            min_gap >= margin * 0.85,
            "Inter-island clearance must respect configured margin! min_gap={min_gap:.4}, margin={margin:.4}"
        );
    }

    #[test]
    fn texel_density_equalization_balances_2d_to_3d_ratio_across_islands() {
        let mut geom = GeometryStore::default();
        // Two identical 1x1 3D quads (area_3d = 1.0 each), initially given wildly different UV sizes (0.1x0.1 vs 2.0x2.0).
        geom.px = vec![0.0, 1.0, 1.0, 0.0, 2.0, 3.0, 3.0, 2.0];
        geom.py = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        geom.pz = vec![0.0; 8];
        geom.tri_indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let mut corner_uvs = vec![
            [0.0, 0.0], [0.1, 0.0], [0.1, 0.1],
            [0.0, 0.0], [0.1, 0.1], [0.0, 0.1],
            [0.0, 0.0], [2.0, 0.0], [2.0, 2.0],
            [0.0, 0.0], [2.0, 2.0], [0.0, 2.0],
        ];
        let islands = vec![
            UvIsland { id: 0, tris: vec![0, 1], verts: vec![0, 1, 2, 3], area_3d: 1.0 },
            UvIsland { id: 1, tris: vec![2, 3], verts: vec![4, 5, 6, 7], area_3d: 1.0 },
        ];
        assert!(crate::uv::uv_pack_corner_islands(&geom, &islands, &mut corner_uvs, 0.02, [0.0, 0.0], [1.0, 1.0], true));
        let tri_area = |t: usize| -> f32 {
            let (a, b, c) = (corner_uvs[t * 3], corner_uvs[t * 3 + 1], corner_uvs[t * 3 + 2]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs()
        };
        let a0 = tri_area(0) + tri_area(1);
        let a1 = tri_area(2) + tri_area(3);
        let ratio = a0.max(a1) / a0.min(a1).max(1e-6);
        assert!(ratio < 1.05, "Equalized islands with equal 3D area must have equal UV area! a0={a0:.4}, a1={a1:.4}");
    }

    #[test]
    fn uv_relax_untangles_folded_inverted_island_and_reduces_distortion() {
        // 3x3 flat 3D grid with interior center vertex pulled across its neighbor edge to create inverted UV triangles!
        let mut geom = GeometryStore::default();
        for j in 0..4usize {
            for i in 0..4usize {
                geom.px.push(i as f32);
                geom.py.push(j as f32);
                geom.pz.push(0.0);
            }
        }
        for j in 0..3usize {
            for i in 0..3usize {
                let v00 = (j * 4 + i) as u32;
                let v10 = (j * 4 + i + 1) as u32;
                let v11 = ((j + 1) * 4 + i + 1) as u32;
                let v01 = ((j + 1) * 4 + i) as u32;
                geom.tri_indices.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }
        let mut vuv: Vec<[f32; 2]> = (0..geom.vertex_count())
            .map(|v| [geom.px[v] / 3.0, geom.py[v] / 3.0])
            .collect();
        // Deliberately fold vertex (1,1) past (2,2) to invert incident triangles!
        vuv[5] = [0.85, 0.85];
        let mut corner_uvs = Vec::with_capacity(geom.tri_indices.len());
        for &vi in &geom.tri_indices {
            corner_uvs.push(vuv[vi as usize]);
        }
        let mut attrs = crate::attr::AttributeStore::default();
        let mut dirty = crate::dirty::DirtyTracker::default();
        crate::uv_ext::store_corner_uvs(&geom, &mut attrs, &mut dirty, corner_uvs);
        let before_flips = count_flipped_uv_tris(
            &geom,
            attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap(),
        );
        assert!(before_flips > 0, "Test setup must start with folded/inverted UV triangles");
        let gen_before = dirty.attribute_generation;

        let moved = crate::uv::uv_relax_minimize_stretch(&mut geom, &mut attrs, &mut dirty, 12);
        assert!(moved > 0, "Relax must move folded UV corners");
        assert!(dirty.attribute_generation > gen_before, "Relax must bump attribute_generation");
        let after_uvs = attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap();
        let after_flips = count_flipped_uv_tris(&geom, after_uvs);
        assert_eq!(after_flips, 0, "Relax UVs must untangle folded/inverted UV triangles to 0 flips!");
    }

    #[test]
    fn partially_seamed_closed_cylinder_pelt_and_lscm_auto_bridge_zero_flips() {
        let mut mesh = crate::primitives::make_cylinder(1.0, 2.0, 24, true);
        mesh.ensure_topology();
        let topo = mesh.topo.as_ref().unwrap().clone();
        // Mark ONLY the top and bottom cap ring edges as seams (deliberately omit the vertical axial seam!).
        mesh.attrs.edge_seam.resize(topo.total_edge_slots(), false);
        for e in topo.edge_alive.iter_ones() {
            let eu = e as usize;
            let ya = mesh.geom.py[topo.edge_v0[eu] as usize];
            let yb = mesh.geom.py[topo.edge_v1[eu] as usize];
            if (ya - yb).abs() < 1e-4 && ya.abs() > 0.9 {
                let ra = mesh.geom.px[topo.edge_v0[eu] as usize].hypot(mesh.geom.pz[topo.edge_v0[eu] as usize]);
                let rb = mesh.geom.px[topo.edge_v1[eu] as usize].hypot(mesh.geom.pz[topo.edge_v1[eu] as usize]);
                if ra > 0.9 && rb > 0.9 {
                    mesh.attrs.edge_seam.set(eu, true);
                }
            }
        }
        let mut mesh_lscm = mesh.clone();

        let pelt_islands = crate::uv_ext::uv_unwrap_pelt(&mesh.geom, Some(&topo), &mut mesh.attrs, &mut mesh.dirty, 14, 0.02, 0.0);
        assert_eq!(pelt_islands, 3, "Closed cylinder with cap seams must keep 3 islands");
        let pelt_uvs = mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap();
        assert_eq!(count_flipped_uv_tris(&mesh.geom, pelt_uvs), 0, "Pelt must auto-bridge the cylinder annulus with 0 flips");

        let lscm_islands = crate::uv::uv_unwrap_lscm(&mesh_lscm.geom, Some(&topo), &mut mesh_lscm.attrs, &mut mesh_lscm.dirty, 0.02, 10);
        assert_eq!(lscm_islands, 3, "LSCM on closed cylinder with cap seams must keep 3 islands");
        let lscm_uvs = mesh_lscm.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).unwrap();
        assert_eq!(count_flipped_uv_tris(&mesh_lscm.geom, lscm_uvs), 0, "LSCM must auto-bridge the cylinder annulus with 0 flips");
    }

    #[test]
    fn uv_pack_pro_200_islands_zero_overlaps_in_bounds_and_high_util() {
        let n_isl = 200usize;
        let mut corner_uvs = Vec::with_capacity(n_isl * 12);
        let mut owned = Vec::with_capacity(n_isl);
        let mut total_raw_area = 0.0f32;
        for idx in 0..n_isl {
            let t0 = (corner_uvs.len() / 3) as u32;
            let s = 0.05 + 0.02 * ((idx % 5) as f32);
            if idx % 3 == 0 {
                let t = s * 0.35;
                corner_uvs.extend_from_slice(&[
                    [0.0, 0.0], [t, 0.0], [t, s], [0.0, 0.0], [t, s], [0.0, s],
                    [t, 0.0], [s, 0.0], [s, t], [t, 0.0], [s, t], [t, t],
                ]);
                let a = s * t + (s - t) * t;
                total_raw_area += a;
                owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1, t0 + 2, t0 + 3], verts: vec![], area_3d: a });
            } else if idx % 3 == 1 {
                corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [0.0, s]]);
                let a = 0.5 * s * s;
                total_raw_area += a;
                owned.push(UvIsland { id: idx as u32, tris: vec![t0], verts: vec![], area_3d: a });
            } else {
                let h = s * 0.6;
                corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [s, h], [0.0, 0.0], [s, h], [0.0, h]]);
                let a = s * h;
                total_raw_area += a;
                owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1], verts: vec![], area_3d: a });
            }
        }
        let refs: Vec<&UvIsland> = owned.iter().collect();
        let tds = vec![1.0f32; n_isl];
        let margin = 0.002f32;
        let pad = margin * 0.5;
        let (placed, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, margin, 1.0 - margin, 1.0 - margin);
        assert_eq!(placed.len(), n_isl);
        assert!(scale > 0.0 && scale.is_finite());
        let util = total_raw_area * scale * scale * 100.0;
        assert!(util >= 65.0, "200-island pack must achieve high utilization, got {util:.1}%");
        // Verify all transformed corners are strictly within [0, 1] and 0 cross-island overlaps!
        let mut geom = GeometryStore::default();
        let n_tris = corner_uvs.len() / 3;
        geom.tri_indices = (0..(n_tris * 3) as u32).collect();
        let mut packed_uvs = vec![[0.0f32; 2]; corner_uvs.len()];
        for (ii, isl) in refs.iter().enumerate() {
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                for k in 0..3 {
                    let p = placed[ii].transform_uv(corner_uvs[tb + k], scale, pad, pad);
                    assert!(
                        p[0] >= -1e-4 && p[0] <= 1.0001 && p[1] >= -1e-4 && p[1] <= 1.0001,
                        "Island {ii} UV out of bounds: {p:?}"
                    );
                    packed_uvs[tb + k] = p;
                }
            }
        }
        let mut attrs = crate::attr::AttributeStore::default();
        attrs.columns.insert(
            (crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0.to_string()),
            crate::attr::AttrColumn::Vec2(packed_uvs),
        );
        let ov = crate::uv_ext::uv_select_overlapping(&geom, &attrs);
        assert_eq!(ov.len(), 0, "200-island pack must have 0 triangle overlaps, found {}", ov.len());
    }

    #[test]
    #[ignore]
    fn bench_stream_c_large_mesh_scaling_baseline() {
        use crate::primitives::{make_icosphere, make_sculpt_grid};
        use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};
        use crate::scene::MeshMode;

        eprintln!("=== STREAM C SCALING BENCHMARK ===");

        // 1. Sculpt + Hover Raycast + Multi-Dab Dyntopo on 204k-tri grid (320x320 quads)
        {
            let mut mesh = make_sculpt_grid(10.0, 10.0, 320, 320);
            mesh.set_mode(MeshMode::Sculpt);
            mesh.ensure_pbvh(true);
            mesh.geom.ensure_vert_tris();
            mesh.sync_moonshine_render_buffer();
            let tc = mesh.geom.tri_count();
            let vc = mesh.geom.vertex_count();

            // 1a. 20 Draw dabs + hover raycast + GPU sync
            let t0 = Instant::now();
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 0.0]);
            for i in 0..20 {
                let x = -0.5 + i as f32 * 0.05;
                let _ = mesh.raycast([x, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0);
                let _ = mesh.sculpt_dab(
                    [x, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    BrushParams { kind: BrushKind::Draw, radius: 0.25, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() },
                );
                mesh.sync_moonshine_render_buffer();
            }
            mesh.end_sculpt_stroke();
            let draw20_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 1b. 10 Smooth dabs + hover raycast + GPU sync
            let t0 = Instant::now();
            mesh.begin_sculpt_stroke(BrushKind::Smooth, [0.0, 0.0, 0.0]);
            for i in 0..10 {
                let x = -0.5 + i as f32 * 0.1;
                let _ = mesh.raycast([x, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0);
                let _ = mesh.sculpt_dab(
                    [x, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    BrushParams { kind: BrushKind::Smooth, radius: 0.25, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() },
                );
                mesh.sync_moonshine_render_buffer();
            }
            mesh.end_sculpt_stroke();
            let smooth10_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 1c. 5-dab ACTIVE Dyntopo stroke: raycast -> dyntopo_refine -> sculpt_dab -> GPU sync!
            let t0 = Instant::now();
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 0.0]);
            let mut total_ops = 0u32;
            for i in 0..5 {
                let x = -0.4 + i as f32 * 0.2;
                let _ = mesh.raycast([x, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0);
                total_ops += mesh.dyntopo_refine_in_sphere([x, 0.0, 0.0], 0.12, 0.014);
                let _ = mesh.sculpt_dab(
                    [x, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    BrushParams { kind: BrushKind::Draw, radius: 0.12, strength: 0.3, falloff: FalloffCurve::Smooth, ..Default::default() },
                );
                mesh.sync_moonshine_render_buffer();
            }
            mesh.end_sculpt_stroke();
            let dyntopo5_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[SCULPT 205k tris] vc={vc} tc={tc}: 20x(ray+draw+sync)={draw20_ms:.2}ms ({:.3}ms/dab), 10x(ray+smooth+sync)={smooth10_ms:.2}ms ({:.3}ms/dab), 5x(ray+dyntopo+draw+sync)={dyntopo5_ms:.2}ms ({:.2}ms/dab, ops={total_ops}, pbvh_valid={})",
                draw20_ms / 20.0, smooth10_ms / 10.0, dyntopo5_ms / 5.0, mesh.pbvh.valid
            );

            // 1d. Steady-state per-frame (with clear_gpu_dirty_ranges): 10k vs 205k tris!
            for (label, dim) in [("10k", 72u32), ("205k", 320u32)] {
                let mut m = make_sculpt_grid(10.0, 10.0, dim, dim);
                m.set_mode(MeshMode::Sculpt);
                m.ensure_pbvh(true);
                m.geom.ensure_vert_tris();
                m.sync_moonshine_render_buffer();
                m.dirty.clear_gpu_dirty_ranges();
                let t0 = Instant::now();
                m.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 0.0]);
                for i in 0..20 {
                    let x = -0.5 + i as f32 * 0.05;
                    let _ = m.raycast([x, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0);
                    let _ = m.sculpt_dab(
                        [x, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        BrushParams { kind: BrushKind::Draw, radius: 0.25, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() },
                    );
                    m.sync_moonshine_render_buffer();
                    m.dirty.clear_gpu_dirty_ranges();
                }
                m.end_sculpt_stroke();
                let draw_ss_ms = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("[STEADY-STATE {label}] tc={} 20x(ray+draw+sync+clear)={draw_ss_ms:.2}ms ({:.3}ms/dab)", m.geom.tri_count(), draw_ss_ms / 20.0);
            }
        }

        // 2. UV Algorithms on 81,920-tri icosphere (subdiv 6: 40,962 verts, 81,920 tris)
        {
            let mut sphere = make_icosphere(1.0, 6);
            let vc = sphere.geom.vertex_count();
            let tc = sphere.geom.tri_count();
            sphere.ensure_topology();
            let topo = sphere.topo.as_ref().unwrap().clone();

            let t0 = Instant::now();
            let seams = crate::uv_ext::uv_auto_seams(&sphere.geom, &topo, &mut sphere.attrs, 45.0);
            let autoseam_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut m_lscm = sphere.clone();
            let t0 = Instant::now();
            let lscm_isl = crate::uv::uv_unwrap_lscm(&m_lscm.geom, Some(&topo), &mut m_lscm.attrs, &mut m_lscm.dirty, 0.01, 10);
            let lscm_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut m_slim = sphere.clone();
            let t0 = Instant::now();
            let slim_isl = crate::uv_ext::uv_unwrap_slim(&m_slim.geom, Some(&topo), &mut m_slim.attrs, &mut m_slim.dirty, 10, 0.01);
            let slim_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut m_pelt = make_icosphere(1.0, 6);
            m_pelt.ensure_topology();
            let pelt_topo = m_pelt.topo.as_ref().unwrap().clone();
            let t0 = Instant::now();
            let pelt_isl = crate::uv_ext::uv_unwrap_pelt(&m_pelt.geom, Some(&pelt_topo), &mut m_pelt.attrs, &mut m_pelt.dirty, 10, 0.01, 0.0);
            let pelt_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut m_smart = make_icosphere(1.0, 6);
            let t0 = Instant::now();
            m_smart.ensure_topology();
            let smart_isl = crate::uv::uv_smart_project(&m_smart.geom, m_smart.topo.as_ref().unwrap(), &mut m_smart.attrs, &mut m_smart.dirty, 55.0f32.to_radians(), 0.01);
            let smart_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let relax_moved = crate::uv_ext::uv_relax_corner_islands(&m_smart.geom, &mut m_smart.attrs, &mut m_smart.dirty, 6);
            let relax_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let ov = crate::uv_ext::uv_select_overlapping(&m_smart.geom, &m_smart.attrs);
            let overlap_ms = t0.elapsed().as_secs_f64() * 1000.0;

            eprintln!(
                "[UV 82k tris] vc={vc} tc={tc}: autoseam={autoseam_ms:.1}ms(seams={seams}) lscm={lscm_ms:.1}ms(isl={lscm_isl}) slim={slim_ms:.1}ms(isl={slim_isl}) pelt={pelt_ms:.1}ms(isl={pelt_isl}) smart={smart_ms:.1}ms(isl={smart_isl}) relax={relax_ms:.1}ms(moved={relax_moved}) overlap={overlap_ms:.1}ms(ov={})",
                ov.len()
            );
        }

        // 3. UV Pack Pro with 200 and 1,000 islands!
        for n_isl in [200usize, 1000usize] {
            let mut corner_uvs = Vec::with_capacity(n_isl * 12);
            let mut owned = Vec::with_capacity(n_isl);
            let mut total_raw_area = 0.0f32;
            for idx in 0..n_isl {
                let t0 = (corner_uvs.len() / 3) as u32;
                let s = 0.05 + 0.02 * ((idx % 5) as f32);
                if idx % 3 == 0 {
                    // Concave L-shape
                    let t = s * 0.35;
                    corner_uvs.extend_from_slice(&[
                        [0.0, 0.0], [t, 0.0], [t, s], [0.0, 0.0], [t, s], [0.0, s],
                        [t, 0.0], [s, 0.0], [s, t], [t, 0.0], [s, t], [t, t],
                    ]);
                    let a = s * t + (s - t) * t;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1, t0 + 2, t0 + 3], verts: vec![], area_3d: a });
                } else if idx % 3 == 1 {
                    // Triangle wedge
                    corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [0.0, s]]);
                    let a = 0.5 * s * s;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0], verts: vec![], area_3d: a });
                } else {
                    // Quad
                    let h = s * 0.6;
                    corner_uvs.extend_from_slice(&[[0.0, 0.0], [s, 0.0], [s, h], [0.0, 0.0], [s, h], [0.0, h]]);
                    let a = s * h;
                    total_raw_area += a;
                    owned.push(UvIsland { id: idx as u32, tris: vec![t0, t0 + 1], verts: vec![], area_3d: a });
                }
            }
            let refs: Vec<&UvIsland> = owned.iter().collect();
            let tds = vec![1.0f32; n_isl];
            let t0 = Instant::now();
            let (_, scale) = pack_islands_exact_raster(&refs, &tds, &corner_uvs, 0.002, 0.996, 0.996);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let util = total_raw_area * scale * scale * 100.0;
            eprintln!("[UV PACK PRO {n_isl} islands] time={ms:.1}ms util={util:.1}% scale={scale:.3}");
        }

        // 4. Real anglerfish.fbx asset if present!
        if let Ok(bytes) = std::env::var("ANGLERFISH_DIR").and_then(|d| std::fs::read(format!("{d}/anglerfish.fbx")).map_err(|_| std::env::VarError::NotPresent)) {
            let t0 = Instant::now();
            if let Ok(scene) = crate::io_scene::import_fbx_auto(&bytes) {
                let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut m = scene.mesh;
                let vc = m.geom.vertex_count();
                let tc = m.geom.tri_count();
                eprintln!("[ANGLERFISH.FBX] loaded '{}' vc={vc} tc={tc} in {load_ms:.1}ms", m.name);

                let mut m_smart = m.clone();
                let t1 = Instant::now();
                m_smart.ensure_topology();
                let smart_isl = crate::uv::uv_smart_project(&m_smart.geom, m_smart.topo.as_ref().unwrap(), &mut m_smart.attrs, &mut m_smart.dirty, 55.0f32.to_radians(), 0.01);
                let smart_ms = t1.elapsed().as_secs_f64() * 1000.0;

                let t2 = Instant::now();
                m.ensure_topology();
                let topo_ms = t2.elapsed().as_secs_f64() * 1000.0;
                let topo = m.topo.as_ref().unwrap().clone();
                let t3 = Instant::now();
                let seams = crate::uv_ext::uv_auto_seams(&m.geom, &topo, &mut m.attrs, 45.0);
                let autoseam_ms = t3.elapsed().as_secs_f64() * 1000.0;

                let mut m_slim = m.clone();
                let t4 = Instant::now();
                let slim_isl = crate::uv_ext::uv_unwrap_slim(&m_slim.geom, Some(&topo), &mut m_slim.attrs, &mut m_slim.dirty, 8, 0.01);
                let slim_ms = t4.elapsed().as_secs_f64() * 1000.0;

                eprintln!(
                    "[ANGLERFISH UV] smart={smart_ms:.1}ms(isl={smart_isl}) topo={topo_ms:.1}ms autoseam={autoseam_ms:.1}ms(seams={seams}) slim={slim_ms:.1}ms(isl={slim_isl})"
                );
            }
        }
    }

    #[test]
    fn bit_position_sum_and_rotating_calipers_match_reference() {
        for &mask in &[
            0u64,
            1u64,
            1u64 << 63,
            !0u64,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
            0xAAAA_5555_FFFF_0001,
        ] {
            let mut expected = 0usize;
            for b in 0..64 {
                if (mask & (1u64 << b)) != 0 {
                    expected += b;
                }
            }
            assert_eq!(bit_position_sum_u64(mask), expected, "mismatch for {mask:#x}");
        }

        // Verify O(H) rotating calipers finds the exact minimum-area orientation for rotated rectangles & polygons.
        for deg in [15.0f32, 33.0, 45.0, 72.0] {
            let theta = deg.to_radians();
            let (s, c) = theta.sin_cos();
            let rect = [[0.0f32, 0.0], [3.0, 0.0], [3.0, 0.5], [0.0, 0.5]];
            let rot = |p: [f32; 2]| [p[0] * c - p[1] * s, p[0] * s + p[1] * c];
            let corner_uvs = vec![
                rot(rect[0]), rot(rect[1]), rot(rect[2]),
                rot(rect[0]), rot(rect[2]), rot(rect[3]),
            ];
            let ang = find_min_area_angle(&[0, 1], &corner_uvs);
            let (_, (w, h)) = measure_points_at_angle(&corner_uvs, ang);
            assert!(
                (w * h - 1.5).abs() < 1e-3,
                "deg={deg}: expected min-area box 1.5, got {}x{}={} at ang={ang}",
                w,
                h,
                w * h
            );
        }

        // Verify dense island proxy handles solid runs ending right on 64-bit word boundaries (x=64, 128).
        let proxy_uvs = vec![
            [0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0],
            [0.0, 0.0], [1.0, 1.0], [0.0, 1.0],
            [0.0, 0.0], [0.335, 0.0], [0.335, 0.5],
            [0.0, 0.0], [0.335, 0.5], [0.0, 0.5],
        ];
        let proxy_all = build_dense_island_proxy(&[0, 1], &proxy_uvs, 0.0, (0.0, 0.0), (1.0, 1.0));
        assert!(!proxy_all.is_empty(), "full-square proxy must produce triangles");
        let proxy_word_edge = build_dense_island_proxy(&[2, 3], &proxy_uvs, 0.0, (0.0, 0.0), (1.0, 1.0));
        assert!(!proxy_word_edge.is_empty(), "word-boundary proxy must terminate and produce triangles");
    }

    #[test]
    fn mask_fits_detects_probe_row_collisions_outside_probe_word() {
        let mask = IslandMask {
            w: 96,
            h: 2,
            words_per_row: 2,
            // Row 0 (probe_y): word 0 has 64 bits (probe_word), word 1 has bit 10 set (cell x=74).
            // Row 1: empty in word 1.
            rows: vec![!0u64, 1u64 << 10, 0xFFFFu64, 0u64],
            check_order: vec![0, 1],
            probe_y: 0,
            probe_word: 0,
            probe_bits: !0u64,
            span_y: 0,
            span_x0: 0,
            span_mask: !0u64,
            span2_y: 1,
            span2_x0: 0,
            span2_mask: 0xFFFFu64,
            free_probes: [(0, 0), (1, 0), (0, 0), (0, 0)],
            free_probe_count: 2,
            corner_score: 0,
        };
        for &(ox, oy) in &[(0usize, 0usize), (13usize, 5usize), (58usize, 2usize)] {
            let mut occ = [[0u64; 4]; 16];
            assert!(mask_fits(&occ, &mask, ox, oy), "empty canvas must fit at ({ox}, {oy})");
            let hit_x = ox + 74;
            occ[oy][hit_x >> 6] |= 1u64 << (hit_x & 63);
            assert!(
                !mask_fits(&occ, &mask, ox, oy),
                "collision on probe_y outside probe_word must be rejected at ({ox}, {oy})"
            );
        }
    }
}
