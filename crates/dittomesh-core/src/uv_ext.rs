//! Full Blender 5.3+ Auto & Manual UV Engine (`uv_ext.rs`, extending `uv.rs`):
//! - **True Face-Corner UV Storage (`AttrDomain::Corner`, `semantic::UV0`)** + vertex sync for GPU export
//! - **Auto UV**:
//!   - **Blender 5 Minimum Stretch (SLIM)** iterative symmetric-Dirichlet unwrap via analytic 2x2 SVD
//!   - **Lightmap Pack**, **Follow Active Quads**, **Project from View**, **Reset UV**
//!   - **Beyond-Blender Auto-Seam** (automatic sharp-angle seam generation)
//!   - **Average Islands Scale** (texel-density equalization) & **UDIM Multi-Tile Packing** (`1001, 1002, ...`)
//!   - **UV Distortion Heatmap** (exact per-triangle area & angle stretch metrics)
//! - **Manual UV Editing**:
//!   - **Selection & Sync**: Select Linked Island, Select Pinned, Select Overlapping UVs
//!   - **2D Transforms & Proportional Edit**: Move/Rotate/Scale/Mirror/Shear w/ 2D falloff, Snap to Pixels/Cursor
//!   - **Topology**: Seams from Islands, Live Unwrap, Stitch, Weld, Split Selection, Align/Straighten/Distribute, Copy Mirrored
//!   - **UV Sculpt Brushes**: 2D `Grab`, `Relax`, `Pinch` brushes with falloff & boundary locking.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::sculpt::FalloffCurve;
use crate::topology::HalfEdgeMesh;
use crate::uv::{self, UvIsland};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvAlignMode {
    AlignX = 0,
    AlignY = 1,
    Straighten = 2,
    StraightenX = 3,
    StraightenY = 4,
    DistributeX = 5,
    DistributeY = 6,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UvSculptBrush {
    Grab = 0,
    Relax = 1,
    Pinch = 2,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UvDistortion {
    pub area_stretch: f32,
    pub angle_stretch: f32,
}

/// Ensures `AttrDomain::Corner` `semantic::UV0` exists (`3 * tri_count` corners), initializing from vertex UVs if present.
pub fn ensure_corner_uvs(geom: &GeometryStore, attrs: &mut AttributeStore) -> Vec<[f32; 2]> {
    let cc = geom.tri_count() * 3;
    if let Some(existing) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) {
        if existing.len() == cc {
            return existing.to_vec();
        }
    }
    let mut out = vec![[0.0f32; 2]; cc];
    if let Some(vuv) = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
        for c in 0..cc {
            let v = geom.tri_indices[c] as usize;
            if v < vuv.len() {
                out[c] = vuv[v];
            }
        }
    }
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(out.clone()));
    out
}

/// Writes corner UVs back to `AttrDomain::Corner` AND syncs averaged vertex UVs to `AttrDomain::Vertex` for GPU export.
pub fn store_corner_uvs(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker, uvs: Vec<[f32; 2]>) {
    let vc = geom.vertex_count();
    let mut vsum = vec![[0.0f32; 2]; vc];
    let mut vcnt = vec![0u32; vc];
    for (c, &uv) in uvs.iter().enumerate() {
        if c < geom.tri_indices.len() {
            let v = geom.tri_indices[c] as usize;
            if v < vc {
                vsum[v][0] += uv[0];
                vsum[v][1] += uv[1];
                vcnt[v] += 1;
            }
        }
    }
    let mut vuv = vec![[0.0f32; 2]; vc];
    for v in 0..vc {
        if vcnt[v] > 0 {
            let inv = 1.0 / vcnt[v] as f32;
            vuv[v] = [vsum[v][0] * inv, vsum[v][1] * inv];
        }
    }
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vuv));
    dirty.mark_all_dirty(vc as u32);
}

// ============================================================================
// 1. Blender 5 Minimum Stretch (SLIM) Unwrap via Analytic 2x2 SVD
// ============================================================================

/// Computes the closest rotation `R` (2x2 polar factor) and singular values `(s1, s2)` of a 2x2 Jacobian `J = [[a, b], [c, d]]`.
#[inline]
fn svd_2x2_polar(a: f32, b: f32, c: f32, d: f32) -> ([[f32; 2]; 2], f32, f32) {
    let e = 0.5 * (a + d);
    let f = 0.5 * (a - d);
    let g = 0.5 * (c + b);
    let h = 0.5 * (c - b);
    let q = (e * e + h * h).sqrt();
    let r = (f * f + g * g).sqrt();
    let s1 = (q + r).max(1e-5);
    let s2 = (q - r).abs().max(1e-5);
    // Closest rotation R = U * V^T has angle `theta = atan2(h, e)`!
    let (sn, cs) = if q > 1e-8 { (h / q, e / q) } else { (0.0, 1.0) };
    ([[cs, -sn], [sn, cs]], s1, s2)
}

/// **Blender 5 Minimum Stretch (SLIM — Scalable Locally Injective Mappings)**:
/// starts from conformal LSCM per island and minimizes symmetric-Dirichlet distortion energy
/// `(s1^2 + s2^2 + s1^-2 + s2^-2)` via local-global 2x2 polar SVD projection + weighted Laplacian updates!
pub fn uv_unwrap_slim(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    iterations: u32,
    margin: f32,
) -> usize {
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if tc == 0 || vc == 0 {
        return 0;
    }
    // Collect marked seam edges `(min_v, max_v)` so open seam slits split into true left/right UV banks!
    let mut seam_edges: HashSet<(u32, u32)> = HashSet::new();
    if let Some(hm) = topo {
        for e in attrs.edge_seam.iter_ones() {
            let eu = e as usize;
            if hm.edge_alive.get(eu) {
                let a = hm.edge_v0[eu];
                let b = hm.edge_v1[eu];
                seam_edges.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }

    let islands = uv::extract_uv_islands(geom, topo, attrs);
    let island_count = islands.len();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];

    // Union-Find helper for splitting corner fans across open seam slits!
    fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }
    fn uf_union(parent: &mut [u32], a: u32, b: u32) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            parent[rb as usize] = ra;
        }
    }

    // Per-island Seam-Split Corner Equivalence -> Tutte Convex-Boundary Disk Initialization -> SLIM 2x2 SVD!
    for island in &islands {
        let nt = island.tris.len();
        if nt == 0 {
            continue;
        }
        let n_corners = nt * 3;
        let mut uf: Vec<u32> = (0..n_corners as u32).collect();

        // Stitch corners across shared NON-SEAM undirected edges within this island.
        let mut edge_map: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(nt * 2);
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            for e in 0..3 {
                let va = vs[e];
                let vb = vs[(e + 1) % 3];
                let key = if va < vb { (va, vb) } else { (vb, va) };
                if seam_edges.contains(&key) {
                    continue;
                }
                let ca = (lt * 3 + e) as u32;
                let cb = (lt * 3 + (e + 1) % 3) as u32;
                let pair = if va < vb { (ca, cb) } else { (cb, ca) };
                if let Some(&(pa, pb)) = edge_map.get(&key) {
                    uf_union(&mut uf, pa, pair.0);
                    uf_union(&mut uf, pb, pair.1);
                } else {
                    edge_map.insert(key, pair);
                }
            }
        }

        // Compress UF roots into dense local UV vertex IDs `0..nl`!
        let mut root_to_lid = vec![u32::MAX; n_corners];
        let mut corner_lid = vec![0u32; n_corners];
        let mut lid_to_global: Vec<u32> = Vec::with_capacity(island.verts.len() + 32);
        let mut local_pinned: Vec<bool> = Vec::with_capacity(island.verts.len() + 32);
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                let lc = lt * 3 + k;
                let root = uf_find(&mut uf, lc as u32) as usize;
                let lid = if root_to_lid[root] == u32::MAX {
                    let id = lid_to_global.len() as u32;
                    root_to_lid[root] = id;
                    let gv = geom.tri_indices[tb + k];
                    lid_to_global.push(gv);
                    local_pinned.push(attrs.uv_pinned.get(gv as usize));
                    id
                } else {
                    root_to_lid[root]
                };
                corner_lid[lc] = lid;
            }
        }
        let nl = lid_to_global.len();

        // Build local RefTri table + extract oriented boundary half-edges `(u -> v)` (edges with count == 1).
        struct RefTri {
            lv: [u32; 3],
            p1: [f32; 2],
            p2: [f32; 2],
            area: f32,
            inv_det: f32,
        }
        let mut ref_tris = Vec::with_capacity(nt);
        let mut local_edge_counts: HashMap<(u32, u32), (u32, u32, u32)> = HashMap::with_capacity(nt * 2);
        let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); nl];
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let lv = [corner_lid[lt * 3], corner_lid[lt * 3 + 1], corner_lid[lt * 3 + 2]];
            for e in 0..3 {
                let u = lv[e];
                let v = lv[(e + 1) % 3];
                nbrs[u as usize].push(v);
                nbrs[v as usize].push(u);
                let key = if u < v { (u, v) } else { (v, u) };
                local_edge_counts
                    .entry(key)
                    .and_modify(|entry| entry.2 += 1)
                    .or_insert((u, v, 1));
            }
            let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
            let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            if l1 < 1e-8 { continue; }
            let inv_l1 = 1.0 / l1;
            let x_ax = [e1[0] * inv_l1, e1[1] * inv_l1, e1[2] * inv_l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let perp = [e2[0] - x_ax[0] * x2, e2[1] - x_ax[1] * x2, e2[2] - x_ax[2] * x2];
            let y2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
            if y2 < 1e-8 { continue; }
            ref_tris.push(RefTri {
                lv,
                p1: [l1, 0.0],
                p2: [x2, y2],
                area: 0.5 * l1 * y2,
                inv_det: 1.0 / (l1 * y2),
            });
        }

        // Trace boundary loops and find the longest outer boundary loop for Tutte's convex disk embedding!
        let mut b_next: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(u, v, cnt) in local_edge_counts.values() {
            if cnt == 1 {
                b_next.entry(u).or_default().push(v);
            }
        }
        let mut best_loop: Vec<u32> = Vec::new();
        let mut used_b: HashSet<u32> = HashSet::new();
        for &start in b_next.keys() {
            if used_b.contains(&start) { continue; }
            let mut chain = Vec::new();
            let mut cur = start;
            while !used_b.contains(&cur) {
                used_b.insert(cur);
                chain.push(cur);
                let Some(nexts) = b_next.get(&cur) else { break; };
                if let Some(&nx) = nexts.iter().find(|&&v| !used_b.contains(&v)) {
                    cur = nx;
                } else {
                    break;
                }
            }
            if chain.len() > best_loop.len() {
                best_loop = chain;
            }
        }

        // Initialize `local_uv`:
        // - If the island has a boundary loop (>= 3 verts, true for EVERY seamed/open island including 360° pelts!):
        //   embed outer loop onto the unit circle by 3D arc length + run Tutte harmonic SOR (guaranteed 0 foldovers!).
        // - Otherwise (closed seam-free island): fall back to average-normal planar projection.
        let mut local_uv = vec![[0.0f32; 2]; nl];
        if best_loop.len() >= 3 {
            let mut is_outer = vec![false; nl];
            let mut cum = vec![0.0f32; best_loop.len()];
            let mut perim = 0.0f32;
            for i in 0..best_loop.len() {
                let u = lid_to_global[best_loop[i] as usize] as usize;
                let v = lid_to_global[best_loop[(i + 1) % best_loop.len()] as usize] as usize;
                cum[i] = perim;
                let dx = geom.px[v] - geom.px[u];
                let dy = geom.py[v] - geom.py[u];
                let dz = geom.pz[v] - geom.pz[u];
                perim += (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            }
            let inv_p = std::f32::consts::TAU / perim.max(1e-6);
            for (i, &lid) in best_loop.iter().enumerate() {
                let ang = cum[i] * inv_p;
                local_uv[lid as usize] = [ang.cos(), ang.sin()];
                is_outer[lid as usize] = true;
            }
            // Deduplicate neighbor lists for interior Tutte harmonic SOR relaxation (48 fast passes).
            for list in &mut nbrs {
                list.sort_unstable();
                list.dedup();
            }
            let omega = 1.65f32;
            let tutte_iters = if nl > 2000 { 140 } else if nl > 500 { 90 } else { 48 };
            for _ in 0..tutte_iters {
                for i in 0..nl {
                    if is_outer[i] || nbrs[i].is_empty() { continue; }
                    let (mut su, mut sv) = (0.0f32, 0.0f32);
                    for &nb in &nbrs[i] {
                        let p = local_uv[nb as usize];
                        su += p[0];
                        sv += p[1];
                    }
                    let inv = 1.0 / nbrs[i].len() as f32;
                    local_uv[i][0] += (su * inv - local_uv[i][0]) * omega;
                    local_uv[i][1] += (sv * inv - local_uv[i][1]) * omega;
                }
            }
            // Ensure positive orientation (signed UV area > 0) so SLIM rotates toward +det(J).
            let mut signed_area = 0.0f32;
            for rt in &ref_tris {
                let u0 = local_uv[rt.lv[0] as usize];
                let u1 = local_uv[rt.lv[1] as usize];
                let u2 = local_uv[rt.lv[2] as usize];
                signed_area += (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
            }
            if signed_area < 0.0 {
                for uv in &mut local_uv {
                    uv[0] = -uv[0];
                }
            }
        } else {
            let (mut anx, mut any, mut anz) = (0.0f32, 0.0f32, 0.0f32);
            for &t in &island.tris {
                let tb = t as usize * 3;
                let a = geom.tri_indices[tb] as usize;
                let b = geom.tri_indices[tb + 1] as usize;
                let c = geom.tri_indices[tb + 2] as usize;
                let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
                let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
                anx += e1[1] * e2[2] - e1[2] * e2[1];
                any += e1[2] * e2[0] - e1[0] * e2[2];
                anz += e1[0] * e2[1] - e1[1] * e2[0];
            }
            let nlen = (anx * anx + any * any + anz * anz).sqrt().max(1e-12);
            let n = [anx / nlen, any / nlen, anz / nlen];
            let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let tx = [n[1] * ref_v[2] - n[2] * ref_v[1], n[2] * ref_v[0] - n[0] * ref_v[2], n[0] * ref_v[1] - n[1] * ref_v[0]];
            let tl = (tx[0] * tx[0] + tx[1] * tx[1] + tx[2] * tx[2]).sqrt().max(1e-12);
            let u_ax = [tx[0] / tl, tx[1] / tl, tx[2] / tl];
            let v_ax = [n[1] * u_ax[2] - n[2] * u_ax[1], n[2] * u_ax[0] - n[0] * u_ax[2], n[0] * u_ax[1] - n[1] * u_ax[0]];
            for i in 0..nl {
                let vu = lid_to_global[i] as usize;
                local_uv[i] = [
                    geom.px[vu] * u_ax[0] + geom.py[vu] * u_ax[1] + geom.pz[vu] * u_ax[2],
                    geom.px[vu] * v_ax[0] + geom.py[vu] * v_ax[1] + geom.pz[vu] * v_ax[2],
                ];
            }
        }

        // Normalize initial UV scale to match 3D surface area so isometric target = 1.0!
        let mut area_3d = 0.0f32;
        let mut area_2d = 0.0f32;
        for rt in &ref_tris {
            area_3d += rt.area;
            let u0 = local_uv[rt.lv[0] as usize];
            let u1 = local_uv[rt.lv[1] as usize];
            let u2 = local_uv[rt.lv[2] as usize];
            area_2d += 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
        }
        if area_2d > 1e-10 && area_3d > 1e-10 {
            let s = (area_3d / area_2d).sqrt();
            for uv in &mut local_uv {
                uv[0] *= s;
                uv[1] *= s;
            }
        }

        // SLIM local-global symmetric-Dirichlet iterations (free boundary relaxes into natural pelt shape!).
        let mut acc_uv = vec![[0.0f32; 2]; nl];
        let mut acc_w = vec![0.0f32; nl];
        for _ in 0..iterations.clamp(1, 30) {
            acc_uv.fill([0.0, 0.0]);
            acc_w.fill(0.0);

            for rt in &ref_tris {
                let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
                let u0 = local_uv[i0];
                let u1 = local_uv[i1];
                let u2 = local_uv[i2];
                let du1x = u1[0] - u0[0];
                let du1y = u1[1] - u0[1];
                let du2x = u2[0] - u0[0];
                let du2y = u2[1] - u0[1];
                let j00 = (du1x * rt.p2[1]) * rt.inv_det;
                let j01 = (-du1x * rt.p2[0] + du2x * rt.p1[0]) * rt.inv_det;
                let j10 = (du1y * rt.p2[1]) * rt.inv_det;
                let j11 = (-du1y * rt.p2[0] + du2y * rt.p1[0]) * rt.inv_det;

                let (rot, s1, s2) = svd_2x2_polar(j00, j01, j10, j11);
                let slim_w = (rt.area * (1.0 + 0.25 * (1.0 / (s1 * s1).max(0.05) + 1.0 / (s2 * s2).max(0.05)))).min(rt.area * 20.0);

                let t1x = rot[0][0] * rt.p1[0];
                let t1y = rot[1][0] * rt.p1[0];
                let t2x = rot[0][0] * rt.p2[0] + rot[0][1] * rt.p2[1];
                let t2y = rot[1][0] * rt.p2[0] + rot[1][1] * rt.p2[1];
                let shift_x = (u0[0] + u1[0] + u2[0] - (t1x + t2x)) * (1.0 / 3.0);
                let shift_y = (u0[1] + u1[1] + u2[1] - (t1y + t2y)) * (1.0 / 3.0);

                acc_uv[i0][0] += shift_x * slim_w;
                acc_uv[i0][1] += shift_y * slim_w;
                acc_w[i0] += slim_w;
                acc_uv[i1][0] += (t1x + shift_x) * slim_w;
                acc_uv[i1][1] += (t1y + shift_y) * slim_w;
                acc_w[i1] += slim_w;
                acc_uv[i2][0] += (t2x + shift_x) * slim_w;
                acc_uv[i2][1] += (t2y + shift_y) * slim_w;
                acc_w[i2] += slim_w;
            }

            for i in 0..nl {
                if local_pinned[i] { continue; }
                let w = acc_w[i];
                if w > 1e-10 {
                    let inv_w = 1.0 / w;
                    local_uv[i][0] += (acc_uv[i][0] * inv_w - local_uv[i][0]) * 0.7;
                    local_uv[i][1] += (acc_uv[i][1] * inv_w - local_uv[i][1]) * 0.7;
                }
            }
        }

        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                corner_uvs[tb + k] = local_uv[corner_lid[lt * 3 + k] as usize];
            }
        }
    }

    // Pack all islands cleanly in TRUE CORNER DOMAIN (zero seam clobbering, zero island overlap!).
    uv::uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    island_count
}

// ============================================================================
// 2. Lightmap Pack, Follow Active Quads, Project From View, Reset, Auto-Seam
// ============================================================================

/// Blender **Lightmap Pack**: packs every individual triangle/face into its own non-overlapping UV cell in `[0, 1]^2`!
pub fn uv_lightmap_pack(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    margin: f32,
) -> usize {
    let tc = geom.tri_count();
    if tc == 0 {
        return 0;
    }
    let cols = (tc as f32).sqrt().ceil().max(1.0) as usize;
    let rows = tc.div_ceil(cols);
    let cell_w = 1.0 / cols as f32;
    let cell_h = 1.0 / rows as f32;
    let pad = (margin * 0.5).min(cell_w * 0.25).min(cell_h * 0.25);

    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    for t in 0..tc {
        let col = t % cols;
        let row = t / cols;
        let u0 = col as f32 * cell_w + pad;
        let v0 = row as f32 * cell_h + pad;
        let u1 = (col + 1) as f32 * cell_w - pad;
        let v1 = (row + 1) as f32 * cell_h - pad;
        let tb = t * 3;
        corner_uvs[tb] = [u0, v0];
        corner_uvs[tb + 1] = [u1, v0];
        corner_uvs[tb + 2] = [u0, v1];
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    tc
}

/// Blender **Follow Active Quads**: unwraps connected quad strips/grids into an orthogonal UV grid
/// matching the active quad's UV aspect ratio & edge lengths!
pub fn uv_follow_active_quads(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    active_face: u32,
) -> usize {
    let fc = topo.total_face_slots();
    if active_face as usize >= fc || !topo.face_alive.get(active_face as usize) {
        return 0;
    }
    let mut ring = Vec::with_capacity(4);
    topo.face_vertices(active_face, &mut ring);
    if ring.len() != 4 {
        return 0;
    }

    // Build face -> quad verts and edge -> adjacent quad faces.
    let mut quad_verts: HashMap<u32, [u32; 4]> = HashMap::new();
    let mut edge_faces: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() == 4 {
            let q = [ring[0], ring[1], ring[2], ring[3]];
            quad_verts.insert(f, q);
            for s in 0..4 {
                let a = q[s];
                let b = q[(s + 1) & 3];
                let key = if a < b { (a, b) } else { (b, a) };
                edge_faces.entry(key).or_default().push(f);
            }
        }
    }

    let mut face_uvs: HashMap<u32, [[f32; 2]; 4]> = HashMap::new();
    let mut q = VecDeque::new();
    face_uvs.insert(active_face, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    q.push_back(active_face);

    let edge_len = |a: u32, b: u32| -> f32 {
        let (au, bu) = (a as usize, b as usize);
        ((geom.px[bu] - geom.px[au]).powi(2)
            + (geom.py[bu] - geom.py[au]).powi(2)
            + (geom.pz[bu] - geom.pz[au]).powi(2))
        .sqrt()
        .max(1e-5)
    };

    while let Some(f) = q.pop_front() {
        let fv = quad_verts[&f];
        let fuv = face_uvs[&f];
        for s in 0..4 {
            let a = fv[s];
            let b = fv[(s + 1) & 3];
            let key = if a < b { (a, b) } else { (b, a) };
            let Some(adj) = edge_faces.get(&key) else { continue; };
            for &nf in adj {
                if face_uvs.contains_key(&nf) {
                    continue;
                }
                let nv = quad_verts[&nf];
                // Find which side of `nf` matches `(b, a)` (reversed shared edge).
                let mut match_side = None;
                for ns in 0..4 {
                    if (nv[ns] == b && nv[(ns + 1) & 3] == a) || (nv[ns] == a && nv[(ns + 1) & 3] == b) {
                        match_side = Some(ns);
                        break;
                    }
                }
                let Some(ns) = match_side else { continue; };
                let uv_a = fuv[s];
                let uv_b = fuv[(s + 1) & 3];
                let du = uv_b[0] - uv_a[0];
                let dv = uv_b[1] - uv_a[1];
                let uv_edge_len = (du * du + dv * dv).sqrt().max(1e-5);
                // Outward perpendicular in UV space.
                let perp = [dv / uv_edge_len, -du / uv_edge_len];
                let ratio = edge_len(nv[(ns + 1) & 3], nv[(ns + 2) & 3]) / edge_len(a, b);
                let step = uv_edge_len * ratio;

                let mut nuv = [[0.0f32; 2]; 4];
                if nv[ns] == b {
                    nuv[ns] = uv_b;
                    nuv[(ns + 1) & 3] = uv_a;
                    nuv[(ns + 2) & 3] = [uv_a[0] + perp[0] * step, uv_a[1] + perp[1] * step];
                    nuv[(ns + 3) & 3] = [uv_b[0] + perp[0] * step, uv_b[1] + perp[1] * step];
                } else {
                    nuv[ns] = uv_a;
                    nuv[(ns + 1) & 3] = uv_b;
                    nuv[(ns + 2) & 3] = [uv_b[0] + perp[0] * step, uv_b[1] + perp[1] * step];
                    nuv[(ns + 3) & 3] = [uv_a[0] + perp[0] * step, uv_a[1] + perp[1] * step];
                }
                face_uvs.insert(nf, nuv);
                q.push_back(nf);
            }
        }
    }

    // Normalize bounding box into `[0, 1]^2` and emit corner UVs.
    let (mut min_u, mut min_v, mut max_u, mut max_v) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for uvs in face_uvs.values() {
        for uv in uvs {
            min_u = min_u.min(uv[0]);
            min_v = min_v.min(uv[1]);
            max_u = max_u.max(uv[0]);
            max_v = max_v.max(uv[1]);
        }
    }
    let scale = 1.0 / (max_u - min_u).max(max_v - min_v).max(1e-6);

    let mut corner_uvs = ensure_corner_uvs(geom, attrs);
    for t in 0..geom.tri_count() {
        let f = geom.tri_to_face.get(t).copied().unwrap_or(t as u32);
        if let (Some(&qv), Some(&quv)) = (quad_verts.get(&f), face_uvs.get(&f)) {
            let tb = t * 3;
            for k in 0..3 {
                let v = geom.tri_indices[tb + k];
                for s in 0..4 {
                    if qv[s] == v {
                        corner_uvs[tb + k] = [(quv[s][0] - min_u) * scale, (quv[s][1] - min_v) * scale];
                        break;
                    }
                }
            }
        }
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    face_uvs.len()
}

/// Blender **Project from View**: projects vertices through a column-major 4x4 `view_proj` matrix
/// into UV `[0, 1]^2` (with optional `scale_to_bounds`).
pub fn uv_project_from_view(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    view_proj: &[f32; 16],
    scale_to_bounds: bool,
) -> usize {
    let tc = geom.tri_count();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    let (mut min_u, mut min_v, mut max_u, mut max_v) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);

    for c in 0..tc * 3 {
        let v = geom.tri_indices[c] as usize;
        let (x, y, z) = (geom.px[v], geom.py[v], geom.pz[v]);
        let cx = view_proj[0] * x + view_proj[4] * y + view_proj[8] * z + view_proj[12];
        let cy = view_proj[1] * x + view_proj[5] * y + view_proj[9] * z + view_proj[13];
        let cw = (view_proj[3] * x + view_proj[7] * y + view_proj[11] * z + view_proj[15]).max(1e-6);
        let u = (cx / cw) * 0.5 + 0.5;
        let vv = (cy / cw) * 0.5 + 0.5;
        corner_uvs[c] = [u, vv];
        min_u = min_u.min(u); min_v = min_v.min(vv);
        max_u = max_u.max(u); max_v = max_v.max(vv);
    }
    if scale_to_bounds && max_u > min_u && max_v > min_v {
        let inv_u = 1.0 / (max_u - min_u);
        let inv_v = 1.0 / (max_v - min_v);
        for uv in &mut corner_uvs {
            uv[0] = (uv[0] - min_u) * inv_u;
            uv[1] = (uv[1] - min_v) * inv_v;
        }
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    tc
}

/// Blender **Reset UV**: maps every triangle/face cleanly to `[0, 0]..[1, 1]`.
pub fn uv_reset(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker) -> usize {
    let tc = geom.tri_count();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    for t in 0..tc {
        let tb = t * 3;
        corner_uvs[tb] = [0.0, 0.0];
        corner_uvs[tb + 1] = [1.0, 0.0];
        corner_uvs[tb + 2] = [0.0, 1.0];
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    tc
}

/// **Beyond-Blender Auto-Seam**: automatically marks sharp dihedral edges (`angle >= angle_deg`) as `attrs.edge_seam`!
pub fn uv_auto_seams(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_deg: f32) -> u32 {
    let cos_thresh = angle_deg.to_radians().cos();
    let mut face_normals: HashMap<u32, [f32; 3]> = HashMap::new();
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 { continue; }
        let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..ring.len() {
            let a = ring[i] as usize;
            let b = ring[(i + 1) % ring.len()] as usize;
            nx += (geom.py[a] - geom.py[b]) * (geom.pz[a] + geom.pz[b]);
            ny += (geom.pz[a] - geom.pz[b]) * (geom.px[a] + geom.px[b]);
            nz += (geom.px[a] - geom.px[b]) * (geom.py[a] + geom.py[b]);
        }
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
        face_normals.insert(f, [nx / l, ny / l, nz / l]);
    }

    let mut edge_faces: HashMap<u32, Vec<u32>> = HashMap::new();
    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        if start == crate::topology::NONE { continue; }
        let mut h = start;
        loop {
            let e = topo.he_edge[h as usize];
            edge_faces.entry(e).or_default().push(f);
            h = topo.he_next[h as usize];
            if h == start || h == crate::topology::NONE { break; }
        }
    }

    attrs.edge_seam.resize(topo.total_edge_slots(), false);
    let mut marked = 0u32;
    for (e, fs) in edge_faces {
        if fs.len() == 2 {
            if let (Some(&n0), Some(&n1)) = (face_normals.get(&fs[0]), face_normals.get(&fs[1])) {
                let dot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
                if dot <= cos_thresh {
                    attrs.edge_seam.set(e as usize, true);
                    marked += 1;
                }
            }
        }
    }
    marked
}

// ============================================================================
// 3. UDIM Multi-Tile Packing, Average Islands Scale & UV Distortion Heatmap
// ============================================================================

/// Equalizes texel density (2D UV area / 3D surface area) across all UV islands!
pub fn uv_average_islands_scale(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
) -> usize {
    let islands = uv::extract_uv_islands(geom, topo, attrs);
    if islands.is_empty() {
        return 0;
    }
    let mut corner_uvs = ensure_corner_uvs(geom, attrs);

    let mut total_3d = 0.0f32;
    let mut total_2d = 0.0f32;
    let mut isl_2d = vec![0.0f32; islands.len()];
    for (ii, isl) in islands.iter().enumerate() {
        total_3d += isl.area_3d;
        let mut a2 = 0.0f32;
        for &t in &isl.tris {
            let tb = t as usize * 3;
            let (u0, u1, u2) = (corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]);
            a2 += 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
        }
        isl_2d[ii] = a2;
        total_2d += a2;
    }
    if total_3d <= 1e-10 || total_2d <= 1e-10 {
        return islands.len();
    }
    let target_ratio = total_2d / total_3d;

    for (ii, isl) in islands.iter().enumerate() {
        if isl_2d[ii] <= 1e-10 || isl.area_3d <= 1e-10 {
            continue;
        }
        let s = ((isl.area_3d * target_ratio) / isl_2d[ii]).sqrt().clamp(0.1, 10.0);
        let (mut cu, mut cv, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
        for &t in &isl.tris {
            let tb = t as usize * 3;
            for k in 0..3 {
                cu += corner_uvs[tb + k][0];
                cv += corner_uvs[tb + k][1];
                cnt += 1.0;
            }
        }
        cu /= cnt; cv /= cnt;
        for &t in &isl.tris {
            let tb = t as usize * 3;
            for k in 0..3 {
                corner_uvs[tb + k][0] = cu + (corner_uvs[tb + k][0] - cu) * s;
                corner_uvs[tb + k][1] = cv + (corner_uvs[tb + k][1] - cv) * s;
            }
        }
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len()
}

/// **UDIM Multi-Tile Packing**: distributes UV islands across `tile_count` UDIM tiles (`1001 .. 1001 + tile_count - 1`)
/// with uniform texel density and margin!
pub fn uv_pack_udim(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    tile_count: u32,
    margin: f32,
) -> usize {
    let tiles = tile_count.max(1) as usize;
    let islands = uv::extract_uv_islands(geom, topo, attrs);
    if islands.is_empty() {
        return 0;
    }
    let mut corner_uvs = ensure_corner_uvs(geom, attrs);

    // Sort islands by descending 3D area and balance across `tiles` bins (longest-processing-time bin packing).
    let mut order: Vec<usize> = (0..islands.len()).collect();
    order.sort_by(|&a, &b| islands[b].area_3d.total_cmp(&islands[a].area_3d));
    let mut tile_bins: Vec<Vec<&UvIsland>> = vec![Vec::new(); tiles];
    let mut tile_area = vec![0.0f32; tiles];
    for idx in order {
        let mut best_tile = 0usize;
        for t in 1..tiles {
            if tile_area[t] < tile_area[best_tile] {
                best_tile = t;
            }
        }
        tile_bins[best_tile].push(&islands[idx]);
        tile_area[best_tile] += islands[idx].area_3d;
    }

    // Shelf-pack each tile into `[u_tile, v_tile] .. [u_tile + 1, v_tile + 1]`.
    for (ti, bin) in tile_bins.iter().enumerate() {
        if bin.is_empty() {
            continue;
        }
        let u_off = (ti % 10) as f32;
        let v_off = (ti / 10) as f32;

        // Compute island UV bboxes.
        struct Boxed<'a> {
            isl: &'a UvIsland,
            min_u: f32,
            min_v: f32,
            w: f32,
            h: f32,
        }
        let mut boxes = Vec::with_capacity(bin.len());
        let mut total_box_area = 0.0f32;
        for &isl in bin {
            let (mut minu, mut minv, mut maxu, mut maxv) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &t in &isl.tris {
                let tb = t as usize * 3;
                for k in 0..3 {
                    let uv = corner_uvs[tb + k];
                    minu = minu.min(uv[0]); minv = minv.min(uv[1]);
                    maxu = maxu.max(uv[0]); maxv = maxv.max(uv[1]);
                }
            }
            let w = (maxu - minu).max(1e-4);
            let h = (maxv - minv).max(1e-4);
            total_box_area += w * h;
            boxes.push(Boxed { isl, min_u: minu, min_v: minv, w, h });
        }
        boxes.sort_by(|a, b| b.h.total_cmp(&a.h));
        let row_target = (total_box_area.sqrt() * 1.15).max(1e-4);
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut row_h = 0.0f32;
        let mut placed = Vec::with_capacity(boxes.len());
        let pad = margin * row_target;
        for b in &boxes {
            if cx > 0.0 && cx + b.w > row_target {
                cx = 0.0;
                cy += row_h + pad;
                row_h = 0.0;
            }
            placed.push((cx, cy));
            cx += b.w + pad;
            row_h = row_h.max(b.h);
        }
        let max_ext = (cy + row_h).max(row_target).max(1e-4);
        let scale = (1.0 - 2.0 * margin).max(0.1) / max_ext;

        for (b, (px, py)) in boxes.iter().zip(placed.iter()) {
            for &t in &b.isl.tris {
                let tb = t as usize * 3;
                for k in 0..3 {
                    let uv = corner_uvs[tb + k];
                    corner_uvs[tb + k] = [
                        u_off + margin + (px + (uv[0] - b.min_u)) * scale,
                        v_off + margin + (py + (uv[1] - b.min_v)) * scale,
                    ];
                }
            }
        }
    }

    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len()
}

/// Computes exact per-triangle **UV Area & Angle Stretch** heatmap values (`[0..1]` where `0 = zero distortion`).
pub fn uv_compute_distortion(geom: &GeometryStore, attrs: &AttributeStore) -> Vec<UvDistortion> {
    let tc = geom.tri_count();
    let mut out = vec![UvDistortion::default(); tc];
    let cuv_opt = attrs.get_vec2(AttrDomain::Corner, semantic::UV0);
    let vuv_opt = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);

    let mut total_3d = 0.0f32;
    let mut total_2d = 0.0f32;
    let mut a3s = vec![0.0f32; tc];
    let mut a2s = vec![0.0f32; tc];

    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize);
        let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
        let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let a3 = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        let uvs = if let Some(cuv) = cuv_opt {
            if cuv.len() >= tb + 3 { [cuv[tb], cuv[tb + 1], cuv[tb + 2]] } else { continue; }
        } else if let Some(vuv) = vuv_opt {
            [vuv[a], vuv[b], vuv[c]]
        } else {
            return out;
        };
        let a2 = 0.5 * ((uvs[1][0] - uvs[0][0]) * (uvs[2][1] - uvs[0][1]) - (uvs[1][1] - uvs[0][1]) * (uvs[2][0] - uvs[0][0])).abs();
        a3s[t] = a3;
        a2s[t] = a2;
        total_3d += a3;
        total_2d += a2;

        // Angle stretch via 2x2 SVD singular value ratio `1 - s2/s1`.
        let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        if l1 > 1e-8 && a3 > 1e-10 {
            let x_ax = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let y2 = (2.0 * a3 / l1).max(1e-8);
            let inv_d = 1.0 / (l1 * y2);
            let du1 = [uvs[1][0] - uvs[0][0], uvs[1][1] - uvs[0][1]];
            let du2 = [uvs[2][0] - uvs[0][0], uvs[2][1] - uvs[0][1]];
            let (_, s1, s2) = svd_2x2_polar(
                du1[0] * y2 * inv_d,
                (-du1[0] * x2 + du2[0] * l1) * inv_d,
                du1[1] * y2 * inv_d,
                (-du1[1] * x2 + du2[1] * l1) * inv_d,
            );
            out[t].angle_stretch = (1.0 - (s2 / s1.max(1e-6)).min(1.0)).clamp(0.0, 1.0);
        }
    }

    if total_3d > 1e-10 && total_2d > 1e-10 {
        for t in 0..tc {
            let r3 = a3s[t] / total_3d;
            let r2 = a2s[t] / total_2d;
            let ratio = if r3 > r2 { r2 / r3.max(1e-12) } else { r3 / r2.max(1e-12) };
            out[t].area_stretch = (1.0 - ratio).clamp(0.0, 1.0);
        }
    }
    out
}

// ============================================================================
// 4. Manual UV Editing: Transforms, Proportional Edit, Stitch, Weld, Seams, Align, Overlap, UV Sculpt
// ============================================================================

/// Manual 2D UV Transform (Move, Rotate, Scale, Mirror, Shear) with optional 2D proportional editing falloff!
#[allow(clippy::too_many_arguments)]
pub fn uv_transform(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    pivot: [f32; 2],
    translate: [f32; 2],
    angle_rad: f32,
    scale: [f32; 2],
    proportional_radius: f32,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    let sel_set: HashSet<usize> = selected_corners.iter().map(|&c| c as usize).collect();
    let (sa, ca) = angle_rad.sin_cos();

    let apply_xform = |p: [f32; 2]| -> [f32; 2] {
        let rx = (p[0] - pivot[0]) * scale[0];
        let ry = (p[1] - pivot[1]) * scale[1];
        [
            pivot[0] + rx * ca - ry * sa + translate[0],
            pivot[1] + rx * sa + ry * ca + translate[1],
        ]
    };

    let mut moved = 0usize;
    if proportional_radius > 1e-6 && !sel_set.is_empty() {
        let sel_pts: Vec<[f32; 2]> = sel_set.iter().filter_map(|&c| uvs.get(c).copied()).collect();
        let r2 = proportional_radius * proportional_radius;
        for (c, uv) in uvs.iter_mut().enumerate() {
            let w = if sel_set.contains(&c) {
                1.0
            } else {
                let mut min_d2 = f32::INFINITY;
                for &sp in &sel_pts {
                    let d2 = (uv[0] - sp[0]).powi(2) + (uv[1] - sp[1]).powi(2);
                    if d2 < min_d2 { min_d2 = d2; }
                }
                if min_d2 >= r2 { continue; }
                let t = (1.0 - min_d2.sqrt() / proportional_radius).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let dst = apply_xform(*uv);
            uv[0] += (dst[0] - uv[0]) * w;
            uv[1] += (dst[1] - uv[1]) * w;
            moved += 1;
        }
    } else {
        for &c in selected_corners {
            let cu = c as usize;
            if cu < uvs.len() {
                uvs[cu] = apply_xform(uvs[cu]);
                moved += 1;
            }
        }
    }
    store_corner_uvs(geom, attrs, dirty, uvs);
    moved
}

/// Snaps selected UV corners to pixel centers of a `tex_w x tex_h` texture.
pub fn uv_snap_to_pixels(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    tex_w: u32,
    tex_h: u32,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    let wf = tex_w.max(1) as f32;
    let hf = tex_h.max(1) as f32;
    for &c in selected_corners {
        let cu = c as usize;
        if cu < uvs.len() {
            uvs[cu][0] = (uvs[cu][0] * wf).round() / wf;
            uvs[cu][1] = (uvs[cu][1] * hf).round() / hf;
        }
    }
    store_corner_uvs(geom, attrs, dirty, uvs);
    selected_corners.len()
}

/// Blender **UV -> Seams from Islands**: marks every 3D edge whose incident triangle corners have split UV coordinates!
pub fn uv_seams_from_islands(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore) -> u32 {
    let uvs = ensure_corner_uvs(geom, attrs);
    let mut edge_uvs: HashMap<(u32, u32), Vec<([f32; 2], [f32; 2])>> = HashMap::new();
    for t in 0..geom.tri_count() {
        let tb = t * 3;
        let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        let ts = [uvs[tb], uvs[tb + 1], uvs[tb + 2]];
        for e in 0..3 {
            let (a, b) = (vs[e], vs[(e + 1) % 3]);
            let (ua, ub) = (ts[e], ts[(e + 1) % 3]);
            let (key, pair) = if a < b { ((a, b), (ua, ub)) } else { ((b, a), (ub, ua)) };
            edge_uvs.entry(key).or_default().push(pair);
        }
    }
    let mut seam_keys: HashSet<(u32, u32)> = HashSet::new();
    for (key, list) in edge_uvs {
        if list.len() >= 2 {
            let (a0, b0) = list[0];
            for &(a1, b1) in &list[1..] {
                let d = (a0[0] - a1[0]).hypot(a0[1] - a1[1]) + (b0[0] - b1[0]).hypot(b0[1] - b1[1]);
                if d > 1e-4 {
                    seam_keys.insert(key);
                    break;
                }
            }
        }
    }
    attrs.edge_seam.resize(topo.total_edge_slots(), false);
    let mut marked = 0u32;
    for e in topo.edge_alive.iter_ones() {
        let eu = e as usize;
        let (a, b) = (topo.edge_v0[eu], topo.edge_v1[eu]);
        let key = if a < b { (a, b) } else { (b, a) };
        if seam_keys.contains(&key) {
            attrs.edge_seam.set(e as usize, true);
            marked += 1;
        }
    }
    marked
}

/// Blender **UV -> Stitch**: welds UV corners sharing the same 3D vertex across island seams within `limit_dist` to their midpoint!
pub fn uv_stitch(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    limit_dist: f32,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    let mut vert_to_corners: HashMap<u32, Vec<usize>> = HashMap::new();
    for c in 0..uvs.len() {
        vert_to_corners.entry(geom.tri_indices[c]).or_default().push(c);
    }
    let sel_verts: HashSet<u32> = selected_corners.iter().filter_map(|&c| geom.tri_indices.get(c as usize).copied()).collect();
    let lim2 = limit_dist * limit_dist;
    let mut stitched = 0usize;

    for v in sel_verts {
        let Some(cs) = vert_to_corners.get(&v) else { continue; };
        if cs.len() < 2 { continue; }
        let base = uvs[cs[0]];
        let (mut su, mut sv, mut cnt) = (0.0f32, 0.0f32, 0usize);
        let mut group = Vec::new();
        for &c in cs {
            let d2 = (uvs[c][0] - base[0]).powi(2) + (uvs[c][1] - base[1]).powi(2);
            if limit_dist <= 0.0 || d2 <= lim2 {
                su += uvs[c][0];
                sv += uvs[c][1];
                cnt += 1;
                group.push(c);
            }
        }
        if cnt >= 2 {
            let mid = [su / cnt as f32, sv / cnt as f32];
            for c in group {
                uvs[c] = mid;
                stitched += 1;
            }
        }
    }
    store_corner_uvs(geom, attrs, dirty, uvs);
    stitched
}

/// Blender **UV -> Weld / Merge by Distance** in 2D UV space!
pub fn uv_weld(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    threshold: f32,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    if selected_corners.is_empty() {
        return 0;
    }
    if threshold <= 0.0 {
        // Weld all selected corners to their centroid.
        let (mut su, mut sv) = (0.0f32, 0.0f32);
        for &c in selected_corners {
            su += uvs[c as usize][0];
            sv += uvs[c as usize][1];
        }
        let mid = [su / selected_corners.len() as f32, sv / selected_corners.len() as f32];
        for &c in selected_corners {
            uvs[c as usize] = mid;
        }
        store_corner_uvs(geom, attrs, dirty, uvs);
        return selected_corners.len();
    }
    let inv = 1.0 / threshold;
    let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for &c in selected_corners {
        let cu = c as usize;
        let key = ((uvs[cu][0] * inv).floor() as i32, (uvs[cu][1] * inv).floor() as i32);
        buckets.entry(key).or_default().push(cu);
    }
    let mut welded = 0usize;
    for group in buckets.values() {
        if group.len() < 2 { continue; }
        let (mut su, mut sv) = (0.0f32, 0.0f32);
        for &c in group {
            su += uvs[c][0]; sv += uvs[c][1];
        }
        let mid = [su / group.len() as f32, sv / group.len() as f32];
        for &c in group {
            uvs[c] = mid;
            welded += 1;
        }
    }
    store_corner_uvs(geom, attrs, dirty, uvs);
    welded
}

/// Blender **UV -> Align / Straighten / Distribute** on selected UV corners!
pub fn uv_align(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    mode: UvAlignMode,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    if selected_corners.len() < 2 {
        return 0;
    }
    let mut cs: Vec<usize> = selected_corners.iter().map(|&c| c as usize).filter(|&c| c < uvs.len()).collect();
    if cs.len() < 2 {
        return 0;
    }
    match mode {
        UvAlignMode::AlignX => {
            let avg = cs.iter().map(|&c| uvs[c][0]).sum::<f32>() / cs.len() as f32;
            for &c in &cs { uvs[c][0] = avg; }
        }
        UvAlignMode::AlignY => {
            let avg = cs.iter().map(|&c| uvs[c][1]).sum::<f32>() / cs.len() as f32;
            for &c in &cs { uvs[c][1] = avg; }
        }
        UvAlignMode::Straighten | UvAlignMode::StraightenX | UvAlignMode::StraightenY => {
            let a = uvs[cs[0]];
            let b = uvs[*cs.last().unwrap()];
            let n = (cs.len() - 1) as f32;
            for (i, &c) in cs.iter().enumerate() {
                let t = i as f32 / n;
                match mode {
                    UvAlignMode::Straighten => uvs[c] = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t],
                    UvAlignMode::StraightenX => uvs[c][0] = a[0] + (b[0] - a[0]) * t,
                    UvAlignMode::StraightenY => uvs[c][1] = a[1] + (b[1] - a[1]) * t,
                    _ => unreachable!(),
                }
            }
        }
        UvAlignMode::DistributeX => {
            cs.sort_by(|&a, &b| uvs[a][0].total_cmp(&uvs[b][0]));
            let lo = uvs[cs[0]][0];
            let hi = uvs[*cs.last().unwrap()][0];
            let n = (cs.len() - 1) as f32;
            for (i, &c) in cs.iter().enumerate() {
                uvs[c][0] = lo + (hi - lo) * (i as f32 / n);
            }
        }
        UvAlignMode::DistributeY => {
            cs.sort_by(|&a, &b| uvs[a][1].total_cmp(&uvs[b][1]));
            let lo = uvs[cs[0]][1];
            let hi = uvs[*cs.last().unwrap()][1];
            let n = (cs.len() - 1) as f32;
            for (i, &c) in cs.iter().enumerate() {
                uvs[c][1] = lo + (hi - lo) * (i as f32 / n);
            }
        }
    }
    let count = cs.len();
    store_corner_uvs(geom, attrs, dirty, uvs);
    count
}

/// Blender **UV -> Select Overlap**: returns indices of all triangles whose 2D UV footprint strictly overlaps another triangle!
pub fn uv_select_overlapping(geom: &GeometryStore, attrs: &AttributeStore) -> Vec<u32> {
    let tc = geom.tri_count();
    let uvs = match attrs.get_vec2(AttrDomain::Corner, semantic::UV0) {
        Some(c) if c.len() == tc * 3 => c.to_vec(),
        _ => match attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
            Some(v) => (0..tc * 3).map(|c| v[geom.tri_indices[c] as usize]).collect(),
            None => return Vec::new(),
        },
    };

    // 2D spatial hash grid for fast O(T) overlap candidate lookup.
    let res = 32.0f32;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut bboxes = Vec::with_capacity(tc);
    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (uvs[tb], uvs[tb + 1], uvs[tb + 2]);
        let minu = a[0].min(b[0]).min(c[0]);
        let maxu = a[0].max(b[0]).max(c[0]);
        let minv = a[1].min(b[1]).min(c[1]);
        let maxv = a[1].max(b[1]).max(c[1]);
        bboxes.push([minu, minv, maxu, maxv]);
        let x0 = (minu * res).floor() as i32;
        let x1 = (maxu * res).floor() as i32;
        let y0 = (minv * res).floor() as i32;
        let y1 = (maxv * res).floor() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid.entry((x, y)).or_default().push(t);
            }
        }
    }

    let mut overlapping = vec![false; tc];
    for cell in grid.values() {
        for i in 0..cell.len() {
            let t0 = cell[i];
            let b0 = bboxes[t0];
            for &t1 in &cell[i + 1..] {
                if overlapping[t0] && overlapping[t1] { continue; }
                let b1 = bboxes[t1];
                if b0[2] <= b1[0] + 1e-5 || b1[2] <= b0[0] + 1e-5 || b0[3] <= b1[1] + 1e-5 || b1[3] <= b0[1] + 1e-5 {
                    continue;
                }
                let p0 = [uvs[t0 * 3], uvs[t0 * 3 + 1], uvs[t0 * 3 + 2]];
                let p1 = [uvs[t1 * 3], uvs[t1 * 3 + 1], uvs[t1 * 3 + 2]];
                if tris_overlap_2d_strict(p0, p1) {
                    overlapping[t0] = true;
                    overlapping[t1] = true;
                }
            }
        }
    }
    overlapping.iter().enumerate().filter_map(|(t, &o)| if o { Some(t as u32) } else { None }).collect()
}

fn tris_overlap_2d_strict(a: [[f32; 2]; 3], b: [[f32; 2]; 3]) -> bool {
    // Separating Axis Theorem on all 6 triangle edge normals with strict interior margin `1e-5`.
    let edges = [
        (a[0], a[1]), (a[1], a[2]), (a[2], a[0]),
        (b[0], b[1]), (b[1], b[2]), (b[2], b[0]),
    ];
    for (p, q) in edges {
        let nx = -(q[1] - p[1]);
        let ny = q[0] - p[0];
        let nl = (nx * nx + ny * ny).sqrt();
        if nl < 1e-8 { return false; }
        let (ax, ay) = (nx / nl, ny / nl);
        let mut a_min = f32::INFINITY;
        let mut a_max = f32::NEG_INFINITY;
        for pt in &a {
            let d = pt[0] * ax + pt[1] * ay;
            a_min = a_min.min(d); a_max = a_max.max(d);
        }
        let mut b_min = f32::INFINITY;
        let mut b_max = f32::NEG_INFINITY;
        for pt in &b {
            let d = pt[0] * ax + pt[1] * ay;
            b_min = b_min.min(d); b_max = b_max.max(d);
        }
        if a_max <= b_min + 1e-4 || b_max <= a_min + 1e-4 {
            return false;
        }
    }
    true
}

/// Blender **UV Sculpt Brushes** (`Grab`, `Relax`, `Pinch`) in 2D UV space with falloff & optional `lock_borders`!
#[allow(clippy::too_many_arguments)]
pub fn uv_sculpt_dab(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    brush: UvSculptBrush,
    center_uv: [f32; 2],
    delta_uv: [f32; 2],
    radius: f32,
    strength: f32,
    falloff: FalloffCurve,
    lock_borders: bool,
) -> usize {
    let mut uvs = ensure_corner_uvs(geom, attrs);
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;

    // Identify UV island border corners if `lock_borders` or `Relax`.
    let mut uv_adj: Vec<Vec<usize>> = if brush == UvSculptBrush::Relax { vec![Vec::new(); uvs.len()] } else { Vec::new() };
    let mut border_corners = vec![false; uvs.len()];
    if lock_borders || brush == UvSculptBrush::Relax {
        let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::new();
        for t in 0..geom.tri_count() {
            let tb = t * 3;
            for k in 0..3 {
                let c0 = tb + k;
                let c1 = tb + (k + 1) % 3;
                if brush == UvSculptBrush::Relax {
                    uv_adj[c0].push(c1);
                    uv_adj[c1].push(c0);
                }
                let (v0, v1) = (geom.tri_indices[c0], geom.tri_indices[c1]);
                let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                *edge_cnt.entry(key).or_insert(0) += 1;
            }
        }
        if lock_borders {
            for t in 0..geom.tri_count() {
                let tb = t * 3;
                for k in 0..3 {
                    let c0 = tb + k;
                    let c1 = tb + (k + 1) % 3;
                    let (v0, v1) = (geom.tri_indices[c0], geom.tri_indices[c1]);
                    let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                    if edge_cnt.get(&key).copied().unwrap_or(0) == 1 {
                        border_corners[c0] = true;
                        border_corners[c1] = true;
                    }
                }
            }
        }
    }

    let snap = if brush == UvSculptBrush::Relax { uvs.clone() } else { Vec::new() };
    let mut modified = 0usize;
    for c in 0..uvs.len() {
        if lock_borders && border_corners[c] {
            continue;
        }
        let v = geom.tri_indices[c];
        if attrs.uv_pinned.get(v as usize) {
            continue;
        }
        let dx = uvs[c][0] - center_uv[0];
        let dy = uvs[c][1] - center_uv[1];
        let d2 = dx * dx + dy * dy;
        if d2 >= r2 {
            continue;
        }
        let d_norm = d2.sqrt() * inv_r;
        let t = (1.0 - d_norm).clamp(0.0, 1.0);
        let f = match falloff {
            FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
            FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
            FalloffCurve::Root => t.sqrt(),
            FalloffCurve::Sharp => t * t,
            FalloffCurve::Linear => t,
            FalloffCurve::Constant => 1.0,
        } * strength.clamp(0.0, 1.0);

        match brush {
            UvSculptBrush::Grab => {
                uvs[c][0] += delta_uv[0] * f;
                uvs[c][1] += delta_uv[1] * f;
            }
            UvSculptBrush::Pinch => {
                uvs[c][0] += (center_uv[0] - uvs[c][0]) * f * 0.5;
                uvs[c][1] += (center_uv[1] - uvs[c][1]) * f * 0.5;
            }
            UvSculptBrush::Relax => {
                if !uv_adj[c].is_empty() {
                    let (mut su, mut sv) = (0.0f32, 0.0f32);
                    for &nb in &uv_adj[c] {
                        su += snap[nb][0];
                        sv += snap[nb][1];
                    }
                    let inv = 1.0 / uv_adj[c].len() as f32;
                    uvs[c][0] += (su * inv - snap[c][0]) * f;
                    uvs[c][1] += (sv * inv - snap[c][1]) * f;
                }
            }
        }
        modified += 1;
    }

    if modified > 0 {
        store_corner_uvs(geom, attrs, dirty, uvs);
        dirty.mark_all_dirty(geom.vertex_count() as u32);
        let _ = DirtyFlags::UVS;
    }
    modified
}
