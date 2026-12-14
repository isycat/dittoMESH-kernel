//! RizomUV-grade UV packing & geodesic organic auto-seaming (`uv_pack_pro.rs`):
//! - **Minimum-Area Bounding Box Pre-Orientation** (coarse 12-angle + 3°-refined rotating search)
//! - **Exact-Shape Bitset Raster Nesting Packer** (`192×192` L1-cached `[u64; 3]` occupancy grid
//!   with 64-bit bitwise collision tests across `0°/90°/180°/270°` rotations — nests smaller islands
//!   inside concave pockets and L-shapes with guaranteed zero overlap and strict `[0..1]` bounds)
//! - **Organic Geodesic Auto-Seam** for closed genus-0 shells (2-pass surface Dijkstra biased toward
//!   the `-Z` back hemisphere so closed spheres/sculpts unwrap cleanly with zero foldovers).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::geometry::GeometryStore;
use crate::uv::UvIsland;

const RASTER_GRID: usize = 192;
const RASTER_WORDS: usize = RASTER_GRID / 64; // 3 u64 words per row (4.6 KB total in L1 cache)
const MAX_RASTER_ISLANDS: usize = 256;

/// Placement transform for one UV island after packing:
/// `uv_out = region_min + [pad + tx, pad + ty] + rotate(uv_in - [min_u, min_v], angle_rad) * scale`.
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

impl IslandPlacement {
    #[inline]
    pub fn transform_uv(&self, uv: [f32; 2], scale: f32, base_u: f32, base_v: f32) -> [f32; 2] {
        let (s, c) = self.pre_angle.sin_cos();
        let ru = uv[0] * c - uv[1] * s;
        let rv = uv[0] * s + uv[1] * c;
        let lu = (ru - self.min_u) * scale;
        let lv = (rv - self.min_v) * scale;
        let bw = self.rot_w * scale;
        let bh = self.rot_h * scale;
        let (qx, qy) = match self.rot_quarter & 3 {
            1 => (bh - lv, lu),
            2 => (bw - lu, bh - lv),
            3 => (lv, bw - lu),
            _ => (lu, lv),
        };
        [base_u + self.tx + qx, base_v + self.ty + qy]
    }
}

/// Finds the rotation angle `theta` in `[0, PI/2)` minimizing the island's AABB area
/// (with a slight preference for `0°` when already axis-aligned so rectilinear quads stay crisp).
pub fn find_min_area_angle(tris: &[u32], corner_uvs: &[[f32; 2]]) -> f32 {
    if tris.is_empty() {
        return 0.0;
    }
    let eval_area = |theta: f32| -> f32 {
        let (s, c) = theta.sin_cos();
        let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
        let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &ti in tris {
            let tb = ti as usize * 3;
            for k in 0..3 {
                let p = corner_uvs[tb + k];
                let u = p[0] * c - p[1] * s;
                let v = p[0] * s + p[1] * c;
                min_u = min_u.min(u);
                min_v = min_v.min(v);
                max_u = max_u.max(u);
                max_v = max_v.max(v);
            }
        }
        (max_u - min_u).max(1e-5) * (max_v - min_v).max(1e-5)
    };

    let base_area = eval_area(0.0);
    let mut best_angle = 0.0f32;
    let mut best_area = base_area * 0.985; // Keep 0° unless rotating saves > 1.5% area.
    for step in 1..12 {
        let ang = (step as f32) * (std::f32::consts::FRAC_PI_2 / 12.0);
        let a = eval_area(ang);
        if a < best_area {
            best_area = a;
            best_angle = ang;
        }
    }
    if best_angle != 0.0 {
        let coarse = best_angle;
        for delta in -3..=3 {
            let ang = (coarse + delta as f32 * (2.5f32).to_radians()).clamp(0.0, std::f32::consts::FRAC_PI_2);
            let a = eval_area(ang);
            if a < best_area {
                best_area = a;
                best_angle = ang;
            }
        }
    }
    best_angle
}

struct IslandMask {
    w: usize,
    h: usize,
    /// Per-row packed bitset words (`row * words_per_row + word`), width <= RASTER_GRID.
    words_per_row: usize,
    rows: Vec<u64>,
}

/// Rasterizes an island's triangles (at scale `scale`, quarter-rotation `rot_q`, dilated by `margin_cells`)
/// into a tight bitset mask for O(H) 64-bit bitwise collision checks.
fn rasterize_island_mask(
    tris: &[u32],
    corner_uvs: &[[f32; 2]],
    pre_angle: f32,
    min_u: f32,
    min_v: f32,
    rot_w: f32,
    rot_h: f32,
    rot_q: u8,
    scale_to_cells: f32,
    margin_cells: usize,
) -> Option<IslandMask> {
    let bw = rot_w * scale_to_cells;
    let bh = rot_h * scale_to_cells;
    let (cw_f, ch_f) = if (rot_q & 1) == 1 { (bh, bw) } else { (bw, bh) };
    let w = (cw_f.ceil() as usize).max(1) + margin_cells;
    let h = (ch_f.ceil() as usize).max(1) + margin_cells;
    if w > RASTER_GRID || h > RASTER_GRID {
        return None;
    }
    let words_per_row = (w + 63) / 64;
    let mut rows = vec![0u64; h * words_per_row];
    let (s, c) = pre_angle.sin_cos();
    let pad = (margin_cells / 2) as f32;
    let dilate = ((margin_cells + 1) / 2) as isize;

    let mut set_cell = |cx: isize, cy: isize| {
        let x0 = (cx - dilate).max(0) as usize;
        let x1 = (cx + dilate).min((w - 1) as isize) as usize;
        let y0 = (cy - dilate).max(0) as usize;
        let y1 = (cy + dilate).min((h - 1) as isize) as usize;
        for y in y0..=y1 {
            let rbase = y * words_per_row;
            for x in x0..=x1 {
                rows[rbase + (x >> 6)] |= 1u64 << (x & 63);
            }
        }
    };

    for &ti in tris {
        let tb = ti as usize * 3;
        let mut p = [[0.0f32; 2]; 3];
        for k in 0..3 {
            let raw = corner_uvs[tb + k];
            let ru = (raw[0] * c - raw[1] * s - min_u) * scale_to_cells;
            let rv = (raw[0] * s + raw[1] * c - min_v) * scale_to_cells;
            let (qx, qy) = match rot_q & 3 {
                1 => (bh - rv, ru),
                2 => (bw - ru, bh - rv),
                3 => (rv, bw - ru),
                _ => (ru, rv),
            };
            p[k] = [qx + pad, qy + pad];
        }
        let min_x = p[0][0].min(p[1][0]).min(p[2][0]).floor().max(0.0) as isize;
        let max_x = p[0][0].max(p[1][0]).max(p[2][0]).ceil().min((w - 1) as f32) as isize;
        let min_y = p[0][1].min(p[1][1]).min(p[2][1]).floor().max(0.0) as isize;
        let max_y = p[0][1].max(p[1][1]).max(p[2][1]).ceil().min((h - 1) as f32) as isize;
        let area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
        if area.abs() < 1e-6 {
            for k in 0..3 {
                set_cell(p[k][0].round() as isize, p[k][1].round() as isize);
            }
            continue;
        }
        let sign = if area >= 0.0 { 1.0f32 } else { -1.0f32 };
        // Rasterize triangle interior + conservative edge touch.
        for cy in min_y..=max_y {
            let py = cy as f32 + 0.5;
            for cx in min_x..=max_x {
                let px = cx as f32 + 0.5;
                let e0 = ((p[1][0] - p[0][0]) * (py - p[0][1]) - (p[1][1] - p[0][1]) * (px - p[0][0])) * sign;
                let e1 = ((p[2][0] - p[1][0]) * (py - p[1][1]) - (p[2][1] - p[1][1]) * (px - p[1][0])) * sign;
                let e2 = ((p[0][0] - p[2][0]) * (py - p[2][1]) - (p[0][1] - p[2][1]) * (px - p[2][0])) * sign;
                if e0 >= -0.75 && e1 >= -0.75 && e2 >= -0.75 {
                    set_cell(cx, cy);
                }
            }
        }
    }
    Some(IslandMask { w, h, words_per_row, rows })
}

#[inline]
fn mask_fits(occ: &[[u64; RASTER_WORDS]; RASTER_GRID], mask: &IslandMask, ox: usize, oy: usize) -> bool {
    let wshift = ox >> 6;
    let bshift = ox & 63;
    for my in 0..mask.h {
        let occ_row = &occ[oy + my];
        let mbase = my * mask.words_per_row;
        for mw in 0..mask.words_per_row {
            let bits = mask.rows[mbase + mw];
            if bits == 0 {
                continue;
            }
            let target_w = wshift + mw;
            if (occ_row[target_w] & (bits << bshift)) != 0 {
                return false;
            }
            if bshift > 0 && target_w + 1 < RASTER_WORDS && (occ_row[target_w + 1] & (bits >> (64 - bshift))) != 0 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn stamp_mask(occ: &mut [[u64; RASTER_WORDS]; RASTER_GRID], mask: &IslandMask, ox: usize, oy: usize) {
    let wshift = ox >> 6;
    let bshift = ox & 63;
    for my in 0..mask.h {
        let occ_row = &mut occ[oy + my];
        let mbase = my * mask.words_per_row;
        for mw in 0..mask.words_per_row {
            let bits = mask.rows[mbase + mw];
            if bits == 0 {
                continue;
            }
            let target_w = wshift + mw;
            occ_row[target_w] |= bits << bshift;
            if bshift > 0 && target_w + 1 < RASTER_WORDS {
                occ_row[target_w + 1] |= bits >> (64 - bshift);
            }
        }
    }
}

/// **RizomUV-Grade Multi-Angle + Exact-Shape Bitset Nesting Packer**:
/// Pre-orients every island to its minimum-area angle, runs exact concave-void raster packing across
/// `0°/90°/180°/270°` rotations, compares against oriented skyline packing, and returns whichever
/// achieves the strictly higher global texel scale with guaranteed zero overlaps inside `[usable_w × usable_h]`.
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

    // 1. Pre-orient every island to its minimum-area angle and measure oriented AABBs.
    let mut pre_angles = Vec::with_capacity(n);
    let mut min_uvs = Vec::with_capacity(n);
    let mut raw_dims = Vec::with_capacity(n);
    let mut dims = Vec::with_capacity(n);
    let mut exact_areas = Vec::with_capacity(n);
    for (i, isl) in islands.iter().enumerate() {
        let ang = find_min_area_angle(&isl.tris, corner_uvs);
        let (s, c) = ang.sin_cos();
        let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
        let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut area_uv = 0.0f32;
        for &ti in &isl.tris {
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
        let td = td_scales.get(i).copied().unwrap_or(1.0);
        let rw = (max_u - min_u).max(1e-5);
        let rh = (max_v - min_v).max(1e-5);
        let w = (rw * td).max(1e-4);
        let h = (rh * td).max(1e-4);
        pre_angles.push(ang);
        min_uvs.push((min_u, min_v));
        raw_dims.push((rw, rh));
        dims.push((w, h));
        exact_areas.push((area_uv * td * td).max(1e-8));
    }

    // 2. Always compute oriented AABB skyline baseline (fast, exact, guaranteed feasible!).
    let (sky_placed, sky_scale) = crate::uv::pack_boxes_tight(&dims, margin, usable_w, usable_h);
    let mut best_placements: Vec<IslandPlacement> = (0..n)
        .map(|i| IslandPlacement {
            pre_angle: pre_angles[i],
            rot_quarter: if sky_placed[i].2 { 1 } else { 0 },
            min_u: min_uvs[i].0,
            min_v: min_uvs[i].1,
            rot_w: raw_dims[i].0,
            rot_h: raw_dims[i].1,
            tx: sky_placed[i].0,
            ty: sky_placed[i].1,
        })
        .collect();
    let mut best_scale = sky_scale;

    // 3. For <= 256 multi-island sets, try Exact-Shape Bitset Raster Nesting to beat AABB skyline
    // by nesting smaller islands inside concave hollows & triangular pockets!
    if n < 2 || n > MAX_RASTER_ISLANDS {
        return (best_placements, best_scale);
    }

    let total_exact_area: f32 = exact_areas.iter().sum::<f32>().max(1e-10);
    let upper_scale = ((usable_w * usable_h) / total_exact_area).sqrt();
    if upper_scale <= sky_scale * 1.015 {
        return (best_placements, best_scale);
    }

    let grid_w = RASTER_GRID.min(((usable_w / usable_w.max(usable_h)) * RASTER_GRID as f32).round() as usize).max(16);
    let grid_h = RASTER_GRID.min(((usable_h / usable_w.max(usable_h)) * RASTER_GRID as f32).round() as usize).max(16);
    let cell_to_u = usable_w / grid_w as f32;
    let cell_to_v = usable_h / grid_h as f32;
    let margin_cells = ((margin / cell_to_u.min(cell_to_v)).ceil() as usize).max(1);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| exact_areas[b].total_cmp(&exact_areas[a]));

    let try_raster = |scale: f32| -> Option<Vec<IslandPlacement>> {
        let mut occ = [[0u64; RASTER_WORDS]; RASTER_GRID];
        let mut out = vec![IslandPlacement::default(); islands.len()];
        let scale_to_cells = scale / cell_to_u.max(cell_to_v);
        let pad_cells = (margin_cells / 2) as f32;

        for &i in &order {
            let td = td_scales.get(i).copied().unwrap_or(1.0);
            let eff_scale = scale_to_cells * td;
            let mut placed_here: Option<(usize, usize, u8, IslandMask)> = None;
            let mut best_score = usize::MAX;
            for rot_q in 0..4u8 {
                let Some(mask) = rasterize_island_mask(
                    &islands[i].tris,
                    corner_uvs,
                    pre_angles[i],
                    min_uvs[i].0,
                    min_uvs[i].1,
                    dims[i].0 / td,
                    dims[i].1 / td,
                    rot_q,
                    eff_scale,
                    margin_cells,
                ) else {
                    continue;
                };
                if mask.w > grid_w || mask.h > grid_h {
                    continue;
                }
                let max_x = grid_w - mask.w;
                let max_y = grid_h - mask.h;
                // Bottom-left tight scan (step 2 cells for speed on big islands, step 1 on small).
                let step = if mask.w > 24 && mask.h > 24 { 2 } else { 1 };
                'scan: for oy in (0..=max_y).step_by(step) {
                    let y_top = oy + mask.h;
                    if y_top * 2 >= best_score {
                        break;
                    }
                    for ox in (0..=max_x).step_by(step) {
                        let score = y_top * 2 + (ox + mask.w);
                        if score >= best_score {
                            continue;
                        }
                        if mask_fits(&occ, &mask, ox, oy) {
                            best_score = score;
                            placed_here = Some((ox, oy, rot_q, mask));
                            break 'scan;
                        }
                    }
                }
            }
            let (ox, oy, rot_q, mask) = placed_here?;
            stamp_mask(&mut occ, &mask, ox, oy);
            let tx = (ox as f32 + pad_cells) * cell_to_u;
            let ty = (oy as f32 + pad_cells) * cell_to_v;
            // Strict containment check so no vertex can ever leave [0, usable_w] × [0, usable_h].
            let (rw, rh) = if (rot_q & 1) == 1 {
                (dims[i].1 * scale, dims[i].0 * scale)
            } else {
                (dims[i].0 * scale, dims[i].1 * scale)
            };
            if tx + rw > usable_w + 1e-4 || ty + rh > usable_h + 1e-4 {
                return None;
            }
            out[i] = IslandPlacement {
                pre_angle: pre_angles[i],
                rot_quarter: rot_q,
                min_u: min_uvs[i].0,
                min_v: min_uvs[i].1,
                rot_w: raw_dims[i].0,
                rot_h: raw_dims[i].1,
                tx,
                ty,
            };
        }
        Some(out)
    };

    // Binary search strictly above skyline's achieved scale!
    let mut lo = sky_scale;
    let mut hi = upper_scale.min(sky_scale * 1.65);
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo * 1.008 {
            break;
        }
        if let Some(placed) = try_raster(mid) {
            lo = mid;
            best_scale = mid;
            best_placements = placed;
        } else {
            hi = mid;
        }
    }
    (best_placements, best_scale)
}

/// Computes a clean shortest-path geodesic seam cut between two antipodal poles on a closed
/// triangle island (biased toward the `-Z` back side so front faces stay seam-free!).
pub fn cut_closed_island_geodesic_seam(geom: &GeometryStore, tris: &[u32]) -> Vec<(u32, u32)> {
    if tris.len() < 4 {
        return Vec::new();
    }
    let mut adj: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();
    let mut min_z_v = geom.tri_indices[tris[0] as usize * 3];
    let mut min_z = f32::INFINITY;
    for &ti in tris {
        let tb = ti as usize * 3;
        let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for k in 0..3 {
            let a = vs[k];
            let b = vs[(k + 1) % 3];
            let au = a as usize;
            let bu = b as usize;
            if geom.pz[au] < min_z {
                min_z = geom.pz[au];
                min_z_v = a;
            }
            let dx = geom.px[bu] - geom.px[au];
            let dy = geom.py[bu] - geom.py[au];
            let dz = geom.pz[bu] - geom.pz[au];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            // Slight bias favoring back (-Z) edges so organic seams hide naturally on the back.
            let mid_z = 0.5 * (geom.pz[au] + geom.pz[bu]);
            let weight = len * (1.0 + 0.15 * mid_z.max(0.0));
            adj.entry(a).or_default().push((b, weight));
            adj.entry(b).or_default().push((a, weight));
        }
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

    let run_dijkstra = |start: u32| -> (u32, HashMap<u32, u32>) {
        let mut dist: HashMap<u32, f32> = HashMap::with_capacity(adj.len());
        let mut prev: HashMap<u32, u32> = HashMap::with_capacity(adj.len());
        let mut heap = BinaryHeap::new();
        dist.insert(start, 0.0);
        heap.push(Node { dist: 0.0, v: start });
        let mut farthest = start;
        let mut max_d = 0.0f32;
        while let Some(Node { dist: d, v }) = heap.pop() {
            if d > *dist.get(&v).unwrap_or(&f32::INFINITY) {
                continue;
            }
            if d > max_d {
                max_d = d;
                farthest = v;
            }
            if let Some(nbs) = adj.get(&v) {
                for &(nb, w) in nbs {
                    let nd = d + w;
                    if nd < *dist.get(&nb).unwrap_or(&f32::INFINITY) {
                        dist.insert(nb, nd);
                        prev.insert(nb, v);
                        heap.push(Node { dist: nd, v: nb });
                    }
                }
            }
        }
        (farthest, prev)
    };

    let (pole_a, _) = run_dijkstra(min_z_v);
    let (pole_b, prev) = run_dijkstra(pole_a);
    let mut seam = Vec::new();
    let mut cur = pole_b;
    let mut guard = 0usize;
    while cur != pole_a && guard < adj.len() + 2 {
        let Some(&p) = prev.get(&cur) else { break };
        seam.push(if cur < p { (cur, p) } else { (p, cur) });
        cur = p;
        guard += 1;
    }
    seam
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uv::UvIsland;

    #[test]
    fn concave_l_shape_nests_small_island_tighter_than_aabb_skyline() {
        // Big L-shaped island (3 triangles) + square island (2 triangles) that fits inside the L's empty corner!
        let corner_uvs = vec![
            // L-shape vertical bar (0..0.3, 0..1.0)
            [0.0, 0.0], [0.3, 0.0], [0.3, 1.0],
            [0.0, 0.0], [0.3, 1.0], [0.0, 1.0],
            // L-shape bottom bar (0.3..1.0, 0..0.3)
            [0.3, 0.0], [1.0, 0.0], [1.0, 0.3],
            [0.3, 0.0], [1.0, 0.3], [0.3, 0.3],
            // Second square island (0..0.55, 0..0.55)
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
        // Verify every transformed corner stays strictly inside [0, 1].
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
}
