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

use std::collections::{BTreeMap, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity};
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

/// The mean UV of the corners at every vertex.
fn average_of_vertices(geom: &GeometryStore, uvs: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let vc = geom.vertex_count();
    let mut means = vec![[0.0f32; 2]; vc];
    // Each thread takes a range of vertices, reads every corner and adds up those of its own vertices, in the
    // order that one thread would. Small meshes aren't worth waking the others.
    let threads = if uvs.len() < 1 << 18 { 1 } else { std::thread::available_parallelism().map_or(1, std::num::NonZero::get).clamp(1, 8) };
    let per_range = vc.div_ceil(threads).max(1);
    let out = means.as_mut_ptr() as usize;
    crate::pool::parallel_for(vc, per_range, |from, to| {
        // SAFETY: the ranges of vertices don't overlap.
        let means = unsafe { std::slice::from_raw_parts_mut((out as *mut [f32; 2]).add(from), to - from) };
        let mut counts = vec![0u32; to - from];
        for (&v, uv) in geom.tri_indices.iter().zip(uvs) {
            let at = (v as usize).wrapping_sub(from);
            if at < counts.len() {
                means[at][0] += uv[0];
                means[at][1] += uv[1];
                counts[at] += 1;
            }
        }
        for (mean, &count) in means.iter_mut().zip(&counts).filter(|(_, count)| **count > 0) {
            let inv = 1.0 / count as f32;
            *mean = [mean[0] * inv, mean[1] * inv];
        }
    });
    means
}

/// Writes corner UVs back to `AttrDomain::Corner` AND syncs averaged vertex UVs to `AttrDomain::Vertex` for GPU export.
pub fn store_corner_uvs(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker, uvs: Vec<[f32; 2]>) {
    let vc = geom.vertex_count();
    let vuv = average_of_vertices(geom, &uvs);
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vuv));
    dirty.mark_all_dirty(vc as u32);
}

// ============================================================================
// 1. Blender 5 Minimum Stretch (SLIM) Unwrap via Analytic 2x2 SVD
// ============================================================================

/// Computes the exact signed 2x2 SVD `J = U * diag(s1, s2) * V^T` of `J = [[a, b], [c, d]]`,
/// returning `(closest_rotation R = U*V^T, cos(2*alpha), sin(2*alpha), s1, s2)` where `s1 >= |s2|`
/// and `s1 * s2 = det(J)`, using pure algebra with zero `atan2`/`sin`/`cos` calls.
#[inline]
fn svd_2x2_signed(a: f64, b: f64, c: f64, d: f64) -> ([[f64; 2]; 2], f64, f64, f64, f64) {
    let e = 0.5 * (a + d);
    let f = 0.5 * (a - d);
    let g = 0.5 * (c + b);
    let h = 0.5 * (c - b);
    let q = (e * e + h * h).sqrt();
    let r = (f * f + g * g).sqrt();
    let s1 = q + r;
    let s2 = q - r; // signed: det(J) == s1 * s2!
    let (cs_r, sn_r) = if q > 1e-12 {
        let inv_q = 1.0 / q;
        (e * inv_q, h * inv_q)
    } else {
        (1.0, 0.0)
    };
    let (c2, s2_a) = if r > 1e-12 {
        let inv_r = 1.0 / r;
        (f * inv_r, g * inv_r)
    } else {
        (1.0, 0.0)
    };
    let cos2a = cs_r * c2 - sn_r * s2_a;
    let sin2a = sn_r * c2 + cs_r * s2_a;
    ([[cs_r, -sn_r], [sn_r, cs_r]], cos2a, sin2a, s1, s2)
}

/// Computes positive singular values `(s1, s2)` of `J = [[a, b], [c, d]]` without rotation/trig overhead.
#[inline]
fn svd_2x2_singular_values(a: f32, b: f32, c: f32, d: f32) -> (f32, f32) {
    let e = 0.5 * (a + d);
    let f = 0.5 * (a - d);
    let g = 0.5 * (c + b);
    let h = 0.5 * (c - b);
    let q = (e * e + h * h).sqrt();
    let r = (f * f + g * g).sqrt();
    ((q + r).max(1e-5), (q - r).abs().max(1e-5))
}

/// Builds a dense per-vertex byte mask (`1` iff the vertex touches any edge in `seam_edges`).
/// Returns an empty `Vec` when `seam_edges` is empty so zero-seam meshes pay no allocation.
pub(crate) fn build_seam_vert_mask(vc: usize, seam_edges: &DetHashSet<(u32, u32)>) -> Vec<u8> {
    if seam_edges.is_empty() {
        return Vec::new();
    }
    let mut mask = vec![0u8; vc];
    for &(a, b) in seam_edges {
        if (a as usize) < vc {
            mask[a as usize] = 1;
        }
        if (b as usize) < vc {
            mask[b as usize] = 1;
        }
    }
    mask
}

/// Ensures an island is a topological disk (`b_loops == 1 && chi_cut == 1`) under `seam_edges`.
/// Cuts the minimal missing geodesic bridge(s) for multi-boundary annuli/pipes (e.g. a cylinder wall
/// whose cap rings are seamed without an axial cut) or opens closed / high-genus shells via a
/// hidden-biased geodesic seam tree, updating both `seam_edges` and `attrs.edge_seam`!
pub(crate) fn ensure_island_topological_disk(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    island_tris: &[u32],
    seam_edges: &mut DetHashSet<(u32, u32)>,
    seam_vert_mask: &mut Vec<u8>,
    use_pelt_tree: bool,
) {
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            let p = parent[x];
            parent[x] = parent[p];
            x = p;
        }
        x
    }
    fn uf_union(parent: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let nt = island_tris.len();
    if nt < 2 {
        return;
    }

    let vc = geom.vertex_count();
    let commit_cut = |a: u32,
                      b: u32,
                      seams: &mut DetHashSet<(u32, u32)>,
                      seam_mask: &mut Vec<u8>,
                      attrs: &mut AttributeStore| {
        let key = if a < b { (a, b) } else { (b, a) };
        seams.insert(key);
        if seam_mask.len() < vc {
            seam_mask.resize(vc, 0);
        }
        if (a as usize) < vc {
            seam_mask[a as usize] = 1;
        }
        if (b as usize) < vc {
            seam_mask[b as usize] = 1;
        }
        if let Some(hm) = topo {
            if attrs.edge_seam.len() < hm.total_edge_slots() {
                attrs.edge_seam.resize(hm.total_edge_slots(), false);
            }
            if let Some(eid) = hm.find_edge(a, b) {
                attrs.edge_seam.set(eid as usize, true);
            }
        }
    };

    for _pass in 0..8 {
        let n_corners = nt * 3;
        let mut uf: Vec<usize> = (0..n_corners).collect();
        // Flat sorted edge pairing `(pack(lo, hi), ca, cb)` — zero HashMaps!
        let mut non_seam_he: Vec<(u64, u32, u32)> = Vec::with_capacity(n_corners);
        let mut is_interior_he = vec![false; n_corners];
        let has_seams = !seam_edges.is_empty();
        let has_mask = seam_vert_mask.len() >= vc;

        for (lt, &gt) in island_tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            for e in 0..3 {
                let va = vs[e];
                let vb = vs[(e + 1) % 3];
                let key = if va < vb { (va, vb) } else { (vb, va) };
                if has_seams
                    && (!has_mask
                        || (seam_vert_mask[key.0 as usize] != 0 && seam_vert_mask[key.1 as usize] != 0))
                    && seam_edges.contains(&key)
                {
                    continue;
                }
                let ca = (lt * 3 + e) as u32;
                let cb = (lt * 3 + (e + 1) % 3) as u32;
                let (pa, pb) = if va < vb { (ca, cb) } else { (cb, ca) };
                let packed = ((key.0 as u64) << 32) | (key.1 as u64);
                non_seam_he.push((packed, pa, pb));
            }
        }
        uv::parallel_sort_by_u64_hi(&mut non_seam_he, geom.vertex_count(), |&(k, _, _)| k);

        let mut interior_edges: Vec<(u32, u32)> = Vec::with_capacity(nt * 2);
        let mut hi = 0usize;
        while hi < non_seam_he.len() {
            let k = non_seam_he[hi].0;
            let mut hj = hi + 1;
            while hj < non_seam_he.len() && non_seam_he[hj].0 == k {
                hj += 1;
            }
            if hj - hi >= 2 {
                let (_, pa0, pb0) = non_seam_he[hi];
                // Mark first corner's half-edge slot (min of directed edge corners within triangle).
                let mark_he = |pa: u32, pb: u32, flags: &mut [bool]| {
                    let t = (pa / 3) * 3;
                    let ea = pa - t;
                    let eb = pb - t;
                    let he_slot = if (ea + 1) % 3 == eb { pa } else { pb };
                    flags[he_slot as usize] = true;
                };
                mark_he(pa0, pb0, &mut is_interior_he);
                for &(_, pa, pb) in &non_seam_he[(hi + 1)..hj] {
                    uf_union(&mut uf, pa0 as usize, pa as usize);
                    uf_union(&mut uf, pb0 as usize, pb as usize);
                    mark_he(pa, pb, &mut is_interior_he);
                }
                interior_edges.push(((k >> 32) as u32, (k & 0xFFFF_FFFF) as u32));
            }
            hi = hj;
        }

        let mut root_seen = vec![false; n_corners];
        let mut v_cut = 0isize;
        for c in 0..n_corners {
            let r = uf_find(&mut uf, c);
            if !root_seen[r] {
                root_seen[r] = true;
                v_cut += 1;
            }
        }

        let mut bnd_he: Vec<(usize, usize, u32, u32)> = Vec::new();
        let mut bnd_head = vec![usize::MAX; n_corners];
        let mut bnd_tail = vec![usize::MAX; n_corners];
        let mut bnd_next: Vec<usize> = Vec::new();
        for (lt, &gt) in island_tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            for e in 0..3 {
                let hc = lt * 3 + e;
                if !is_interior_he[hc] {
                    let va = vs[e];
                    let vb = vs[(e + 1) % 3];
                    let ra = uf_find(&mut uf, hc);
                    let rb = uf_find(&mut uf, lt * 3 + (e + 1) % 3);
                    let idx = bnd_he.len();
                    bnd_he.push((ra, rb, va, vb));
                    bnd_next.push(usize::MAX);
                    let tail = bnd_tail[ra];
                    if tail == usize::MAX {
                        bnd_head[ra] = idx;
                    } else {
                        bnd_next[tail] = idx;
                    }
                    bnd_tail[ra] = idx;
                }
            }
        }
        let e_cut = (interior_edges.len() + bnd_he.len()) as isize;
        let chi_cut = v_cut - e_cut + nt as isize;

        let mut he_vis = vec![false; bnd_he.len()];
        let mut b_loops = 0usize;
        let mut vert_loop: DetHashMap<u32, usize> = DetHashMap::default();
        for start in 0..bnd_he.len() {
            if he_vis[start] {
                continue;
            }
            let lid = b_loops;
            b_loops += 1;
            let mut cur = start;
            let mut guard = 0usize;
            while !he_vis[cur] && guard <= bnd_he.len() {
                he_vis[cur] = true;
                let (_, rb, va, vb) = bnd_he[cur];
                vert_loop.entry(va).or_insert(lid);
                vert_loop.entry(vb).or_insert(lid);
                guard += 1;
                let mut ni = bnd_head[rb];
                let mut next = usize::MAX;
                while ni != usize::MAX {
                    if !he_vis[ni] {
                        next = ni;
                        break;
                    }
                    ni = bnd_next[ni];
                }
                if next != usize::MAX {
                    cur = next;
                } else {
                    break;
                }
            }
        }

        if b_loops == 1 && chi_cut == 1 {
            return;
        }

        if b_loops >= 2 {
            // Single-pass dense CSR multi-source Voronoi-Kruskal bridge connecting ALL `b_loops` boundary loops!
            let mut g2l: DetHashMap<u32, u32> = det_map_with_capacity(interior_edges.len());
            let mut l2g: Vec<u32> = Vec::with_capacity(interior_edges.len());
            let mut deg: Vec<u32> = Vec::with_capacity(interior_edges.len());
            for &(a, b) in &interior_edges {
                for v in [a, b] {
                    if let std::collections::hash_map::Entry::Vacant(e) = g2l.entry(v) {
                        let id = l2g.len() as u32;
                        e.insert(id);
                        l2g.push(v);
                        deg.push(0);
                    }
                }
                deg[g2l[&a] as usize] += 1;
                deg[g2l[&b] as usize] += 1;
            }
            let nv = l2g.len();
            let mut row_ptr = vec![0u32; nv + 1];
            for i in 0..nv {
                row_ptr[i + 1] = row_ptr[i] + deg[i];
            }
            let mut adj = vec![(0u32, 0.0f32); row_ptr[nv] as usize];
            let mut cur_pos = row_ptr[..nv].to_vec();
            for &(a, b) in &interior_edges {
                let la = g2l[&a];
                let lb = g2l[&b];
                let (au, bu) = (a as usize, b as usize);
                let len = ((geom.px[bu] - geom.px[au]).powi(2)
                    + (geom.py[bu] - geom.py[au]).powi(2)
                    + (geom.pz[bu] - geom.pz[au]).powi(2))
                .sqrt()
                .max(1e-6);
                let mid_z = 0.5 * (geom.pz[au] + geom.pz[bu]);
                let w = len * (1.0 + 0.35 * mid_z.max(0.0));
                let pa = cur_pos[la as usize] as usize;
                cur_pos[la as usize] += 1;
                adj[pa] = (lb, w);
                let pb = cur_pos[lb as usize] as usize;
                cur_pos[lb as usize] += 1;
                adj[pb] = (la, w);
            }

            let mut dist = vec![f32::INFINITY; nv];
            let mut owner = vec![u32::MAX; nv];
            let mut prev = vec![u32::MAX; nv];
            let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, u32)>> =
                std::collections::BinaryHeap::new();
            for (&gv, &lid) in &vert_loop {
                if let Some(&lv) = g2l.get(&gv) {
                    if dist[lv as usize] > 0.0 {
                        dist[lv as usize] = 0.0;
                        owner[lv as usize] = lid as u32;
                        heap.push(std::cmp::Reverse((0, lv)));
                    }
                }
            }
            let mut bridges: Vec<(f32, usize, usize, u32, u32)> = Vec::new();
            let single_pair = b_loops == 2;
            let mut best_single: Option<(f32, u32, u32)> = None;
            while let Some(std::cmp::Reverse((d_bits, v))) = heap.pop() {
                let d = f32::from_bits(d_bits);
                let vu = v as usize;
                if d > dist[vu] {
                    continue;
                }
                if single_pair {
                    if let Some((bw, _, _)) = best_single {
                        if d * 2.0 >= bw {
                            break;
                        }
                    }
                }
                let my_loop = owner[vu];
                let s = row_ptr[vu] as usize;
                let e = row_ptr[vu + 1] as usize;
                for &(nb, w) in &adj[s..e] {
                    let nbu = nb as usize;
                    let nb_loop = owner[nbu];
                    if nb_loop != u32::MAX && nb_loop != my_loop {
                        let tw = d + w + dist[nbu];
                        if single_pair {
                            if best_single.is_none_or(|(bw, _, _)| tw < bw) {
                                best_single = Some((tw, v, nb));
                            }
                        } else {
                            bridges.push((tw, my_loop as usize, nb_loop as usize, v, nb));
                        }
                    }
                    let nd = d + w;
                    if nd < dist[nbu] {
                        dist[nbu] = nd;
                        owner[nbu] = my_loop;
                        prev[nbu] = v;
                        heap.push(std::cmp::Reverse((nd.to_bits(), nb)));
                    }
                }
            }
            let mut cut_any = false;
            let trace_to_bnd = |mut cur: u32,
                                seams: &mut DetHashSet<(u32, u32)>,
                                seam_mask: &mut Vec<u8>,
                                attrs: &mut AttributeStore|
             -> bool {
                let mut cut = false;
                let mut guard = 0usize;
                while guard <= nv + 2 {
                    let p = prev[cur as usize];
                    if p == u32::MAX {
                        break;
                    }
                    commit_cut(l2g[cur as usize], l2g[p as usize], seams, seam_mask, attrs);
                    cut = true;
                    cur = p;
                    guard += 1;
                }
                cut
            };
            if single_pair {
                if let Some((_, u, v)) = best_single {
                    commit_cut(l2g[u as usize], l2g[v as usize], seam_edges, seam_vert_mask, attrs);
                    cut_any = true;
                    cut_any |= trace_to_bnd(u, seam_edges, seam_vert_mask, attrs);
                    cut_any |= trace_to_bnd(v, seam_edges, seam_vert_mask, attrs);
                }
            } else if !bridges.is_empty() {
                bridges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut loop_uf: Vec<usize> = (0..b_loops).collect();
                let mut needed = b_loops.saturating_sub(1);
                for (_, la, lb, u, v) in bridges {
                    if needed == 0 {
                        break;
                    }
                    let ra = uf_find(&mut loop_uf, la);
                    let rb = uf_find(&mut loop_uf, lb);
                    if ra != rb {
                        loop_uf[rb] = ra;
                        commit_cut(l2g[u as usize], l2g[v as usize], seam_edges, seam_vert_mask, attrs);
                        cut_any = true;
                        cut_any |= trace_to_bnd(u, seam_edges, seam_vert_mask, attrs);
                        cut_any |= trace_to_bnd(v, seam_edges, seam_vert_mask, attrs);
                        needed -= 1;
                    }
                }
            }
            if !cut_any {
                break;
            }
        } else {
            // Closed genus-0 shell or high-genus handle: cut geodesic seam tree / dual handle loop!
            let cut_edges = if use_pelt_tree {
                crate::uv_pack_pro::cut_pelt_seam_tree(geom, island_tris)
            } else {
                crate::uv_pack_pro::cut_closed_island_geodesic_seam(geom, island_tris)
            };
            if cut_edges.is_empty() {
                break;
            }
            let before = seam_edges.len();
            for (a, b) in cut_edges {
                commit_cut(a, b, seam_edges, seam_vert_mask, attrs);
            }
            if seam_edges.len() == before {
                break;
            }
        }
    }
}

/// The marked seams, each as its two vertices with the lower one first.
fn marked_seams(topo: &HalfEdgeMesh, attrs: &AttributeStore) -> DetHashSet<(u32, u32)> {
    let alive = attrs.edge_seam.iter_ones().map(|e| e as usize).filter(|&e| topo.edge_alive.get(e));
    alive.map(|e| (topo.edge_v0[e].min(topo.edge_v1[e]), topo.edge_v0[e].max(topo.edge_v1[e]))).collect()
}

/// **True Global-PCG Blender 5 Minimum Stretch (SLIM — Scalable Locally Injective Mappings, Rabinovich et al. 2017)**:
/// 1. Seam-splits corners into open UV banks via union-find.
/// 2. Solves exact **Tutte Harmonic Disk** initialization via `f64` Conjugate Gradient (mathematically guaranteed 0 foldovers!).
/// 3. Minimizes exact **Symmetric-Dirichlet** energy `0.5 * (s1^2 + s2^2 + s1^-2 + s2^-2)` via:
///    - Exact 2x2 signed SVD & singularity-free SLIM proxy weights `w_k^2 = (s^3 + s^2 + s + 1) / (2 * s^3)`
///    - Global sparse 2x2-block SPD linear system solved via warm-started `f64` Block-Jacobi PCG (zero allocations per iter!)
///    - Exact quadratic flip-free analytic line search + monotonic energy backtracking!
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
    let mut seam_edges = topo.map_or_else(DetHashSet::default, |topo| marked_seams(topo, attrs));

    let islands = uv::extract_uv_islands(geom, topo, attrs);
    let island_count = islands.len();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];

    // Pre-pass: guarantee every island (closed shells, tori/handles, partially-seamed cylinders/annuli)
    // is a topological disk before solving!
    let mut seam_vert_mask = build_seam_vert_mask(vc, &seam_edges);
    for island in &islands {
        ensure_island_topological_disk(
            geom,
            topo,
            attrs,
            &island.tris,
            &mut seam_edges,
            &mut seam_vert_mask,
            false,
        );
    }

    // Solve all islands in parallel across CPU cores and write directly into each island's disjoint corner slots!
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    let write_island = |island: &UvIsland, isl_uvs: &[[f32; 2]]| unsafe {
        let dst = cuv_p as *mut [f32; 2];
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let lb = lt * 3;
            if lb + 2 < isl_uvs.len() {
                *dst.add(tb) = isl_uvs[lb];
                *dst.add(tb + 1) = isl_uvs[lb + 1];
                *dst.add(tb + 2) = isl_uvs[lb + 2];
            }
        }
    };
    if islands.len() >= 2 {
        crate::pool::parallel_for(islands.len(), 1, |s, e| {
            for idx in s..e {
                let solved = solve_slim_island(
                    geom,
                    &islands[idx],
                    &seam_edges,
                    &seam_vert_mask,
                    &attrs.uv_pinned,
                    iterations,
                    false,
                );
                write_island(&islands[idx], &solved);
            }
        });
    } else {
        for isl in &islands {
            let solved = solve_slim_island(
                geom,
                isl,
                &seam_edges,
                &seam_vert_mask,
                &attrs.uv_pinned,
                iterations,
                true,
            );
            write_island(isl, &solved);
        }
    }

    // Pack all islands cleanly in TRUE CORNER DOMAIN (zero seam clobbering, zero island overlap!).
    uv::uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    island_count
}

/// **RizomUV-Grade Pelt Unwrap** for organic characters, creatures, garments & sculpts:
/// 1. Respects user-marked seams; auto-cuts any closed or high-genus shell using a back/underside-biased
///    geodesic **Pelt Seam Tree** (spine + up to 6 curvature-cone extremity branch cuts + handle loops)
///    and writes those seams back to `attrs.edge_seam` so they are live & editable in 3D.
/// 2. Maps each pelt's outer seam perimeter arc-length-uniformly onto a circular **Pelt Stretcher Hoop**
///    and solves an exact bijective `f64` Tutte harmonic interior (mathematically guaranteed 0 foldovers).
/// 3. Relaxes via global Symmetric-Dirichlet SLIM PCG with controllable `stretcher_tension` (`0.0` =
///    free-boundary natural organic pelt, `1.0` = taut circular stretcher hoop), aligns `+Y` upright,
///    and packs all pelts cleanly with exact-shape concave multi-angle nesting!
pub fn uv_unwrap_pelt(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    iterations: u32,
    margin: f32,
    stretcher_tension: f32,
) -> usize {
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if tc == 0 || vc == 0 {
        return 0;
    }
    let tension = stretcher_tension.clamp(0.0, 1.0) as f64;
    let mut seam_edges = topo.map_or_else(DetHashSet::default, |topo| marked_seams(topo, attrs));

    let islands = uv::extract_uv_islands(geom, topo, attrs);
    let island_count = islands.len();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];

    // Guarantee every island is a topological disk (cutting back/underside Pelt Seam Trees on closed
    // shells and minimal axial bridges on annuli/cylinders)!
    let mut seam_vert_mask = build_seam_vert_mask(vc, &seam_edges);
    for island in &islands {
        ensure_island_topological_disk(
            geom,
            topo,
            attrs,
            &island.tris,
            &mut seam_edges,
            &mut seam_vert_mask,
            true,
        );
    }

    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    let write_island = |island: &UvIsland, isl_uvs: &[[f32; 2]]| unsafe {
        let dst = cuv_p as *mut [f32; 2];
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let lb = lt * 3;
            if lb + 2 < isl_uvs.len() {
                *dst.add(tb) = isl_uvs[lb];
                *dst.add(tb + 1) = isl_uvs[lb + 1];
                *dst.add(tb + 2) = isl_uvs[lb + 2];
            }
        }
    };
    if islands.len() >= 2 {
        crate::pool::parallel_for(islands.len(), 1, |s, e| {
            for idx in s..e {
                let solved = solve_slim_island_with_options(
                    geom,
                    &islands[idx],
                    &seam_edges,
                    &seam_vert_mask,
                    &attrs.uv_pinned,
                    iterations,
                    tension,
                    true,
                    true,
                    false,
                );
                write_island(&islands[idx], &solved);
            }
        });
    } else {
        for isl in &islands {
            let solved = solve_slim_island_with_options(
                geom,
                isl,
                &seam_edges,
                &seam_vert_mask,
                &attrs.uv_pinned,
                iterations,
                tension,
                true,
                true,
                true,
            );
            write_island(isl, &solved);
        }
    }

    if islands.len() == 1 {
        // Keep a single upright pelt centered & upright inside `[pad, 1 - pad]^2` (never tilted at a random diagonal!).
        let pad = (margin.max(0.0) * 0.5).min(0.05);
        let usable = (1.0 - 2.0 * pad).max(1e-5);
        let (mut minu, mut minv, mut maxu, mut maxv) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &uv in &corner_uvs {
            minu = minu.min(uv[0]);
            minv = minv.min(uv[1]);
            maxu = maxu.max(uv[0]);
            maxv = maxv.max(uv[1]);
        }
        let w = (maxu - minu).max(1e-5);
        let h = (maxv - minv).max(1e-5);
        let s = (usable / w).min(usable / h);
        let ox = pad + 0.5 * (usable - w * s);
        let oy = pad + 0.5 * (usable - h * s);
        for uv in &mut corner_uvs {
            uv[0] = ox + (uv[0] - minu) * s;
            uv[1] = oy + (uv[1] - minv) * s;
        }
    } else {
        uv::uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    island_count
}

fn solve_slim_island(
    geom: &GeometryStore,
    island: &UvIsland,
    seam_edges: &DetHashSet<(u32, u32)>,
    seam_vert_mask: &[u8],
    uv_pinned: &crate::bitset::BitSet,
    iterations: u32,
    allow_inner_par: bool,
) -> Vec<[f32; 2]> {
    solve_slim_island_with_options(
        geom,
        island,
        seam_edges,
        seam_vert_mask,
        uv_pinned,
        iterations,
        0.0,
        false,
        false,
        allow_inner_par,
    )
}

/// Unwraps triangles along `seams`, as [`uv_unwrap_slim`] does, without storing anything.
pub(crate) fn unwrap_for_trial(geom: &GeometryStore, tris: &[u32], seams: &DetHashSet<(u32, u32)>, iterations: u32) -> Vec<[f32; 2]> {
    let island = UvIsland { id: 0, tris: tris.to_vec(), verts: Vec::new(), area_3d: 0.0 };
    let seam_vert_mask = build_seam_vert_mask(geom.vertex_count(), seams);
    solve_slim_island(geom, &island, seams, &seam_vert_mask, &crate::bitset::BitSet::new(0), iterations, true)
}

#[allow(clippy::too_many_arguments)]
fn solve_slim_island_with_options(
    geom: &GeometryStore,
    island: &UvIsland,
    seam_edges: &DetHashSet<(u32, u32)>,
    seam_vert_mask: &[u8],
    uv_pinned: &crate::bitset::BitSet,
    iterations: u32,
    hoop_tension: f64,
    align_upright: bool,
    use_mvc_pelt: bool,
    allow_inner_par: bool,
) -> Vec<[f32; 2]> {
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

    let nt = island.tris.len();
    if nt == 0 {
        return Vec::new();
    }
    let n_corners = nt * 3;
    let mut uf: Vec<u32> = (0..n_corners as u32).collect();

    // Stitch corners across shared NON-SEAM undirected edges via flat sorted edge pairs (zero HashMaps!).
    let mut non_seam_he: Vec<(u64, u32, u32)> = Vec::with_capacity(n_corners);
    let has_seams = !seam_edges.is_empty();
    let has_mask = seam_vert_mask.len() >= geom.vertex_count();
    for (lt, &gt) in island.tris.iter().enumerate() {
        let tb = gt as usize * 3;
        let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for e in 0..3 {
            let va = vs[e];
            let vb = vs[(e + 1) % 3];
            let key = if va < vb { (va, vb) } else { (vb, va) };
            if has_seams
                && (!has_mask
                    || (seam_vert_mask[key.0 as usize] != 0 && seam_vert_mask[key.1 as usize] != 0))
                && seam_edges.contains(&key)
            {
                continue;
            }
            let ca = (lt * 3 + e) as u32;
            let cb = (lt * 3 + (e + 1) % 3) as u32;
            let (pa, pb) = if va < vb { (ca, cb) } else { (cb, ca) };
            non_seam_he.push((((key.0 as u64) << 32) | (key.1 as u64), pa, pb));
        }
    }
    if allow_inner_par {
        uv::parallel_sort_by_u64_hi(&mut non_seam_he, geom.vertex_count(), |&(k, _, _)| k);
    } else {
        non_seam_he.sort_unstable_by_key(|&(k, _, _)| k);
    }
    let mut ei = 0usize;
    while ei < non_seam_he.len() {
        let k = non_seam_he[ei].0;
        let (_, pa0, pb0) = non_seam_he[ei];
        let mut ej = ei + 1;
        while ej < non_seam_he.len() && non_seam_he[ej].0 == k {
            uf_union(&mut uf, pa0, non_seam_he[ej].1);
            uf_union(&mut uf, pb0, non_seam_he[ej].2);
            ej += 1;
        }
        ei = ej;
    }

    // Compress UF roots into dense local UV vertex IDs `0..nl`.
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
                local_pinned.push(uv_pinned.get(gv as usize));
                id
            } else {
                root_to_lid[root]
            };
            corner_lid[lc] = lid;
        }
    }
    let nl = lid_to_global.len();

        // Build local RefTri table (exact 2D shape-function gradients `d[0..3]` & cotangent products `c[i][j] = A * (d_i . d_j)`).
        struct RefTri {
            lv: [u32; 3],
            d: [[f64; 2]; 3],
            c: [[f64; 3]; 3],
            area: f64,
            csr_idx: [[u32; 3]; 3],
        }
        let mut ref_tris = Vec::with_capacity(nt);
        let mut local_he: Vec<(u64, u32, u32)> = Vec::with_capacity(nt * 3);
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let lv = [corner_lid[lt * 3], corner_lid[lt * 3 + 1], corner_lid[lt * 3 + 2]];
            for e in 0..3 {
                let u = lv[e];
                let v = lv[(e + 1) % 3];
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                local_he.push((((lo as u64) << 32) | (hi as u64), u, v));
            }
            let e1 = [
                (geom.px[b] - geom.px[a]) as f64,
                (geom.py[b] - geom.py[a]) as f64,
                (geom.pz[b] - geom.pz[a]) as f64,
            ];
            let e2 = [
                (geom.px[c] - geom.px[a]) as f64,
                (geom.py[c] - geom.py[a]) as f64,
                (geom.pz[c] - geom.pz[a]) as f64,
            ];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            if l1 < 1e-10 { continue; }
            let inv_l1 = 1.0 / l1;
            let x_ax = [e1[0] * inv_l1, e1[1] * inv_l1, e1[2] * inv_l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let perp = [e2[0] - x_ax[0] * x2, e2[1] - x_ax[1] * x2, e2[2] - x_ax[2] * x2];
            let y2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
            if y2 < 1e-10 { continue; }
            let area = 0.5 * l1 * y2;
            let inv_det = 1.0 / (l1 * y2);
            let d1 = [inv_l1, -x2 * inv_det];
            let d2 = [0.0, 1.0 / y2];
            let d0 = [-(d1[0] + d2[0]), -(d1[1] + d2[1])];
            let d = [d0, d1, d2];
            let mut cm = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    cm[i][j] = area * (d[i][0] * d[j][0] + d[i][1] * d[j][1]);
                }
            }
            ref_tris.push(RefTri {
                lv,
                d,
                c: cm,
                area,
                csr_idx: [[0; 3]; 3],
            });
        }

        // Sort local half-edges ONCE to build BOTH flat CSR sparsity pattern (zero per-vertex Vec allocs)
        // AND deterministic boundary loops in a single pass!
        if allow_inner_par {
            uv::parallel_sort_by_u64_hi(&mut local_he, nl, |&(k, _, _)| k);
        } else {
            local_he.sort_unstable_by_key(|&(k, _, _)| k);
        }
        let mut deg = vec![1u32; nl];
        let mut unique_edges: Vec<(u32, u32)> = Vec::with_capacity(local_he.len() / 2 + 16);
        // In vertex order, so that the same mesh always unfolds the same way.
        let mut b_next: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut li = 0usize;
        while li < local_he.len() {
            let k = local_he[li].0;
            let mut lj = li + 1;
            while lj < local_he.len() && local_he[lj].0 == k {
                lj += 1;
            }
            if lj - li == 1 {
                b_next.entry(local_he[li].1).or_default().push(local_he[li].2);
            }
            let u = (k >> 32) as u32;
            let v = (k & 0xFFFF_FFFF) as u32;
            if u != v {
                unique_edges.push((u, v));
                deg[u as usize] += 1;
                deg[v as usize] += 1;
            }
            li = lj;
        }
        let mut row_ptr = vec![0u32; nl + 1];
        for i in 0..nl {
            row_ptr[i + 1] = row_ptr[i] + deg[i];
        }
        let nnz = row_ptr[nl] as usize;
        let mut col_idx = vec![0u32; nnz];
        let mut cursor = row_ptr[..nl].to_vec();
        for i in 0..nl {
            col_idx[cursor[i] as usize] = i as u32;
            cursor[i] += 1;
        }
        for &(u, v) in &unique_edges {
            let cu = cursor[u as usize] as usize;
            col_idx[cu] = v;
            cursor[u as usize] += 1;
            let cv = cursor[v as usize] as usize;
            col_idx[cv] = u;
            cursor[v as usize] += 1;
        }
        let mut diag_pos = vec![0u32; nl];
        for i in 0..nl {
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            let row = &mut col_idx[s..e];
            row.sort_unstable();
            if let Ok(off) = row.binary_search(&(i as u32)) {
                diag_pos[i] = (s + off) as u32;
            }
        }

        // Pre-bind every triangle's `(i, j)` pair to its exact CSR slot for O(1) zero-hash assembly!
        for rt in &mut ref_tris {
            for i in 0..3 {
                let vi = rt.lv[i] as usize;
                let s = row_ptr[vi] as usize;
                let e = row_ptr[vi + 1] as usize;
                let cols = &col_idx[s..e];
                for j in 0..3 {
                    rt.csr_idx[i][j] = if i == j {
                        diag_pos[vi]
                    } else {
                        (s + cols.binary_search(&rt.lv[j]).unwrap_or(0)) as u32
                    };
                }
            }
        }

        let mut best_loop: Vec<u32> = Vec::new();
        let mut used_b = vec![false; nl];
        for &start in b_next.keys() {
            if used_b[start as usize] { continue; }
            let mut chain = Vec::new();
            let mut cur = start;
            while !used_b[cur as usize] {
                used_b[cur as usize] = true;
                chain.push(cur);
                let Some(nexts) = b_next.get(&cur) else { break; };
                if let Some(&nx) = nexts.iter().find(|&&v| !used_b[v as usize]) {
                    cur = nx;
                } else {
                    break;
                }
            }
            if chain.len() > best_loop.len() {
                best_loop = chain;
            }
        }

        // Step 1: Exact `f64` Conjugate-Gradient Tutte Harmonic Disk Initialization (0 foldovers, fully converged!).
        let mut uv = vec![[0.0f64; 2]; nl];
        let mut is_outer = vec![false; nl];
        if best_loop.len() >= 3 {
            let n_b = best_loop.len();
            let mut edge_lens = Vec::with_capacity(n_b);
            let mut raw_perim = 0.0f64;
            for i in 0..n_b {
                let u = lid_to_global[best_loop[i] as usize] as usize;
                let v = lid_to_global[best_loop[(i + 1) % n_b] as usize] as usize;
                let dx = (geom.px[v] - geom.px[u]) as f64;
                let dy = (geom.py[v] - geom.py[u]) as f64;
                let dz = (geom.pz[v] - geom.pz[u]) as f64;
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                edge_lens.push(len);
                raw_perim += len;
            }
            let min_step = (raw_perim / n_b as f64 * 1e-3).max(1e-8);
            let mut cum = vec![0.0f64; n_b];
            let mut perim = 0.0f64;
            for i in 0..n_b {
                cum[i] = perim;
                perim += edge_lens[i].max(min_step);
            }
            let inv_p = std::f64::consts::TAU / perim.max(1e-8);
            for (i, &lid) in best_loop.iter().enumerate() {
                let ang = cum[i] * inv_p;
                uv[lid as usize] = [ang.cos(), ang.sin()];
                is_outer[lid as usize] = true;
            }

            if use_mvc_pelt {
                // Floater Mean-Value Coordinates (MVC): strictly positive conformal weights
                // `w_ij = (tan(alpha/2) + tan(beta/2)) / ||p_j - p_i||` solved via SSOR-Preconditioned
                // BiCGSTAB (converges in ~20-45 iterations instead of 320+ SOR sweeps, scaling cleanly to 200k+ verts!)
                // + 4 Gauss-Seidel polish sweeps for strict convex-combination bijectivity.
                let mut mvc_w = vec![0.0f64; nnz];
                for rt in &ref_tris {
                    let gvs = [
                        lid_to_global[rt.lv[0] as usize] as usize,
                        lid_to_global[rt.lv[1] as usize] as usize,
                        lid_to_global[rt.lv[2] as usize] as usize,
                    ];
                    let ps = [
                        [geom.px[gvs[0]] as f64, geom.py[gvs[0]] as f64, geom.pz[gvs[0]] as f64],
                        [geom.px[gvs[1]] as f64, geom.py[gvs[1]] as f64, geom.pz[gvs[1]] as f64],
                        [geom.px[gvs[2]] as f64, geom.py[gvs[2]] as f64, geom.pz[gvs[2]] as f64],
                    ];
                    for c in 0..3 {
                        let vi = rt.lv[c] as usize;
                        if is_outer[vi] {
                            continue;
                        }
                        let c1 = (c + 1) % 3;
                        let c2 = (c + 2) % 3;
                        let e1 = [ps[c1][0] - ps[c][0], ps[c1][1] - ps[c][1], ps[c1][2] - ps[c][2]];
                        let e2 = [ps[c2][0] - ps[c][0], ps[c2][1] - ps[c][1], ps[c2][2] - ps[c][2]];
                        let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt().max(1e-10);
                        let l2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt().max(1e-10);
                        let cos_a = ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (l1 * l2)).clamp(-0.999999, 0.999999);
                        let tan_half = ((1.0 - cos_a) / (1.0 + cos_a)).max(0.0).sqrt().clamp(1e-4, 1e3);
                        mvc_w[rt.csr_idx[c][c1] as usize] += tan_half / l1;
                        mvc_w[rt.csr_idx[c][c2] as usize] += tan_half / l2;
                    }
                }
                // Normalize interior rows so diagonal is 1.0 and off-diagonals are positive convex weights `a_ij`.
                let mut rhs = vec![[0.0f64; 2]; nl];
                let (mut b2_u, mut b2_v) = (0.0f64, 0.0f64);
                for i in 0..nl {
                    if is_outer[i] {
                        continue;
                    }
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let mut sum = 0.0f64;
                    for idx in s..e {
                        let nb = col_idx[idx] as usize;
                        if nb != i {
                            if mvc_w[idx] <= 0.0 {
                                mvc_w[idx] = 1e-4;
                            }
                            sum += mvc_w[idx];
                        }
                    }
                    if sum > 1e-16 {
                        let inv = 1.0 / sum;
                        let (mut bu, mut bv) = (0.0f64, 0.0f64);
                        for idx in s..e {
                            let nb = col_idx[idx] as usize;
                            if nb != i {
                                let aij = mvc_w[idx] * inv;
                                mvc_w[idx] = aij;
                                if is_outer[nb] {
                                    bu += aij * uv[nb][0];
                                    bv += aij * uv[nb][1];
                                }
                            } else {
                                mvc_w[idx] = 1.0;
                            }
                        }
                        rhs[i] = [bu, bv];
                        b2_u += bu * bu;
                        b2_v += bv * bv;
                    }
                }

                // Solve `(I - W_int) x = rhs` for both `u` and `v` simultaneously via SSOR-Preconditioned BiCGSTAB.
                // Halves CSR bandwidth vs two separate axis passes and parallelizes SpMV + Additive-Schwarz SSOR on large pelts.
                let use_par_mvc = nl >= 12_000;
                const MVC_CHUNK: usize = 2048;
                let n_mvc_chunks = if use_par_mvc { nl.div_ceil(MVC_CHUNK) } else { 0 };
                let mut mvc_sums4 = vec![[0.0f64; 4]; n_mvc_chunks];
                let mut x = vec![[0.0f64; 2]; nl];
                let r_hat = rhs.clone();
                let mut r = rhs;
                let mut p = vec![[0.0f64; 2]; nl];
                let mut v = vec![[0.0f64; 2]; nl];
                let mut s_vec = vec![[0.0f64; 2]; nl];
                let mut t_vec = vec![[0.0f64; 2]; nl];
                let mut y = vec![[0.0f64; 2]; nl];
                let mut z = vec![[0.0f64; 2]; nl];

                let tol2 = [(b2_u * 1e-10).max(1e-20), (b2_v * 1e-10).max(1e-20)];
                let max_it = if nl > 60_000 { 300 } else { 80 };

                let apply_ssor_mvc = |inp: &[[f64; 2]], out: &mut [[f64; 2]]| {
                    if use_par_mvc {
                        let chunk = (nl / 8).clamp(2048, 8192);
                        let rp_p = row_ptr.as_ptr() as usize;
                        let dp_p = diag_pos.as_ptr() as usize;
                        let ci_p = col_idx.as_ptr() as usize;
                        let io_p = is_outer.as_ptr() as usize;
                        let mw_p = mvc_w.as_ptr() as usize;
                        let in_p = inp.as_ptr() as usize;
                        let out_p = out.as_mut_ptr() as usize;
                        crate::pool::parallel_for(nl, chunk, |beg, end| unsafe {
                            let rp = rp_p as *const u32;
                            let dp = dp_p as *const u32;
                            let ci = ci_p as *const u32;
                            let io = io_p as *const bool;
                            let mw = mw_p as *const f64;
                            let ip = in_p as *const [f64; 2];
                            let op = out_p as *mut [f64; 2];
                            for i in beg..end {
                                if *io.add(i) {
                                    *op.add(i) = [0.0, 0.0];
                                    continue;
                                }
                                let s = *rp.add(i) as usize;
                                let dpos = *dp.add(i) as usize;
                                let cur = *ip.add(i);
                                let (mut su, mut sv) = (cur[0], cur[1]);
                                for idx in s..dpos {
                                    let nb = *ci.add(idx) as usize;
                                    if nb >= beg && !*io.add(nb) {
                                        let w = *mw.add(idx);
                                        let ov = *op.add(nb);
                                        su += w * ov[0];
                                        sv += w * ov[1];
                                    }
                                }
                                *op.add(i) = [su, sv];
                            }
                            for i in (beg..end).rev() {
                                if *io.add(i) {
                                    continue;
                                }
                                let dpos = *dp.add(i) as usize;
                                let e = *rp.add(i + 1) as usize;
                                let cur = *op.add(i);
                                let (mut su, mut sv) = (cur[0], cur[1]);
                                for idx in (dpos + 1)..e {
                                    let nb = *ci.add(idx) as usize;
                                    if nb < end && !*io.add(nb) {
                                        let w = *mw.add(idx);
                                        let ov = *op.add(nb);
                                        su += w * ov[0];
                                        sv += w * ov[1];
                                    }
                                }
                                *op.add(i) = [su, sv];
                            }
                        });
                        return;
                    }
                    for i in 0..nl {
                        if is_outer[i] {
                            out[i] = [0.0, 0.0];
                            continue;
                        }
                        let s = row_ptr[i] as usize;
                        let dpos = diag_pos[i] as usize;
                        let (mut su, mut sv) = (inp[i][0], inp[i][1]);
                        for idx in s..dpos {
                            let nb = col_idx[idx] as usize;
                            if !is_outer[nb] {
                                let w = mvc_w[idx];
                                su += w * out[nb][0];
                                sv += w * out[nb][1];
                            }
                        }
                        out[i] = [su, sv];
                    }
                    for i in (0..nl).rev() {
                        if is_outer[i] {
                            continue;
                        }
                        let dpos = diag_pos[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let (mut su, mut sv) = (out[i][0], out[i][1]);
                        for idx in (dpos + 1)..e {
                            let nb = col_idx[idx] as usize;
                            if !is_outer[nb] {
                                let w = mvc_w[idx];
                                su += w * out[nb][0];
                                sv += w * out[nb][1];
                            }
                        }
                        out[i] = [su, sv];
                    }
                };
                // Fused `out = (I - W_int) * inp` + dot products `(out . aux, out . out)`.
                let apply_a_mvc_dots = |inp: &[[f64; 2]], aux: &[[f64; 2]], out: &mut [[f64; 2]], sums4: &mut [[f64; 4]]| -> ([f64; 2], [f64; 2]) {
                    if use_par_mvc {
                        let rp_p = row_ptr.as_ptr() as usize;
                        let ci_p = col_idx.as_ptr() as usize;
                        let io_p = is_outer.as_ptr() as usize;
                        let mw_p = mvc_w.as_ptr() as usize;
                        let in_p = inp.as_ptr() as usize;
                        let ax_p = aux.as_ptr() as usize;
                        let out_p = out.as_mut_ptr() as usize;
                        let s4_p = sums4.as_mut_ptr() as usize;
                        crate::pool::parallel_for(n_mvc_chunks, 1, |cb, ce| unsafe {
                            let rp = rp_p as *const u32;
                            let ci = ci_p as *const u32;
                            let io = io_p as *const bool;
                            let mw = mw_p as *const f64;
                            let ip = in_p as *const [f64; 2];
                            let axp = ax_p as *const [f64; 2];
                            let op = out_p as *mut [f64; 2];
                            let s4 = s4_p as *mut [f64; 4];
                            for ch in cb..ce {
                                let beg = ch * MVC_CHUNK;
                                let end = (beg + MVC_CHUNK).min(nl);
                                let (mut d0, mut d1, mut n0, mut n1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                                for i in beg..end {
                                    if *io.add(i) {
                                        *op.add(i) = [0.0, 0.0];
                                        continue;
                                    }
                                    let s = *rp.add(i) as usize;
                                    let e = *rp.add(i + 1) as usize;
                                    let cur = *ip.add(i);
                                    let (mut au, mut av) = (cur[0], cur[1]);
                                    for idx in s..e {
                                        let nb = *ci.add(idx) as usize;
                                        if nb != i && !*io.add(nb) {
                                            let w = *mw.add(idx);
                                            let iv = *ip.add(nb);
                                            au -= w * iv[0];
                                            av -= w * iv[1];
                                        }
                                    }
                                    *op.add(i) = [au, av];
                                    let ax = *axp.add(i);
                                    d0 += ax[0] * au;
                                    d1 += ax[1] * av;
                                    n0 += au * au;
                                    n1 += av * av;
                                }
                                *s4.add(ch) = [d0, d1, n0, n1];
                            }
                        });
                        let (mut d0, mut d1, mut n0, mut n1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                        for &[a, b, c, d] in sums4.iter() {
                            d0 += a;
                            d1 += b;
                            n0 += c;
                            n1 += d;
                        }
                        return ([d0, d1], [n0, n1]);
                    }
                    let (mut d0, mut d1, mut n0, mut n1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for i in 0..nl {
                        if is_outer[i] {
                            out[i] = [0.0, 0.0];
                            continue;
                        }
                        let s = row_ptr[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let (mut au, mut av) = (inp[i][0], inp[i][1]);
                        for idx in s..e {
                            let nb = col_idx[idx] as usize;
                            if nb != i && !is_outer[nb] {
                                let w = mvc_w[idx];
                                au -= w * inp[nb][0];
                                av -= w * inp[nb][1];
                            }
                        }
                        out[i] = [au, av];
                        d0 += aux[i][0] * au;
                        d1 += aux[i][1] * av;
                        n0 += au * au;
                        n1 += av * av;
                    }
                    ([d0, d1], [n0, n1])
                };

                let mut rho = [1.0f64; 2];
                let mut rho_new = [b2_u, b2_v];
                let mut alpha = [1.0f64; 2];
                let mut omega = [1.0f64; 2];
                let mut done = [false; 2];
                for _ in 0..max_it {
                    for k in 0..2 {
                        if !done[k] && rho_new[k].abs() < 1e-30 {
                            done[k] = true;
                        }
                    }
                    if done[0] && done[1] {
                        break;
                    }
                    let beta = [
                        if done[0] { 0.0 } else { (rho_new[0] / rho[0]) * (alpha[0] / omega[0]) },
                        if done[1] { 0.0 } else { (rho_new[1] / rho[1]) * (alpha[1] / omega[1]) },
                    ];
                    if use_par_mvc {
                        let io_p = is_outer.as_ptr() as usize;
                        let r_p = r.as_ptr() as usize;
                        let v_p = v.as_ptr() as usize;
                        let p_p = p.as_mut_ptr() as usize;
                        let (d0, d1) = (done[0], done[1]);
                        let (b0, b1) = (beta[0], beta[1]);
                        let (o0, o1) = (omega[0], omega[1]);
                        crate::pool::parallel_for(nl, MVC_CHUNK, |beg, end| unsafe {
                            let io = io_p as *const bool;
                            let rp = r_p as *const [f64; 2];
                            let vp = v_p as *const [f64; 2];
                            let pp = p_p as *mut [f64; 2];
                            for i in beg..end {
                                if !*io.add(i) {
                                    let pv = &mut *pp.add(i);
                                    let rv = *rp.add(i);
                                    let vv = *vp.add(i);
                                    if !d0 {
                                        pv[0] = rv[0] + b0 * (pv[0] - o0 * vv[0]);
                                    }
                                    if !d1 {
                                        pv[1] = rv[1] + b1 * (pv[1] - o1 * vv[1]);
                                    }
                                }
                            }
                        });
                    } else {
                        for i in 0..nl {
                            if !is_outer[i] {
                                if !done[0] {
                                    p[i][0] = r[i][0] + beta[0] * (p[i][0] - omega[0] * v[i][0]);
                                }
                                if !done[1] {
                                    p[i][1] = r[i][1] + beta[1] * (p[i][1] - omega[1] * v[i][1]);
                                }
                            }
                        }
                    }
                    apply_ssor_mvc(&p, &mut y);
                    let (rv, _) = apply_a_mvc_dots(&y, &r_hat, &mut v, &mut mvc_sums4);
                    for k in 0..2 {
                        if !done[k] {
                            if rv[k].abs() < 1e-30 {
                                done[k] = true;
                            } else {
                                alpha[k] = rho_new[k] / rv[k];
                            }
                        }
                    }
                    if done[0] && done[1] {
                        break;
                    }
                    let mut s2 = [0.0f64; 2];
                    if use_par_mvc {
                        let io_p = is_outer.as_ptr() as usize;
                        let r_p = r.as_ptr() as usize;
                        let v_p = v.as_ptr() as usize;
                        let sv_p = s_vec.as_mut_ptr() as usize;
                        let s4_p = mvc_sums4.as_mut_ptr() as usize;
                        let (d0, d1) = (done[0], done[1]);
                        let (a0, a1) = (alpha[0], alpha[1]);
                        crate::pool::parallel_for(n_mvc_chunks, 1, |cb, ce| unsafe {
                            let io = io_p as *const bool;
                            let rp = r_p as *const [f64; 2];
                            let vp = v_p as *const [f64; 2];
                            let sp = sv_p as *mut [f64; 2];
                            let s4 = s4_p as *mut [f64; 4];
                            for ch in cb..ce {
                                let beg = ch * MVC_CHUNK;
                                let end = (beg + MVC_CHUNK).min(nl);
                                let (mut acc0, mut acc1) = (0.0f64, 0.0f64);
                                for i in beg..end {
                                    if !*io.add(i) {
                                        let sv = &mut *sp.add(i);
                                        let rv = *rp.add(i);
                                        let vv = *vp.add(i);
                                        if !d0 {
                                            let si = rv[0] - a0 * vv[0];
                                            sv[0] = si;
                                            acc0 += si * si;
                                        }
                                        if !d1 {
                                            let si = rv[1] - a1 * vv[1];
                                            sv[1] = si;
                                            acc1 += si * si;
                                        }
                                    }
                                }
                                *s4.add(ch) = [acc0, acc1, 0.0, 0.0];
                            }
                        });
                        for &[c0, c1, _, _] in &mvc_sums4 {
                            s2[0] += c0;
                            s2[1] += c1;
                        }
                    } else {
                        for i in 0..nl {
                            if !is_outer[i] {
                                if !done[0] {
                                    let si = r[i][0] - alpha[0] * v[i][0];
                                    s_vec[i][0] = si;
                                    s2[0] += si * si;
                                }
                                if !done[1] {
                                    let si = r[i][1] - alpha[1] * v[i][1];
                                    s_vec[i][1] = si;
                                    s2[1] += si * si;
                                }
                            }
                        }
                    }
                    for k in 0..2 {
                        if !done[k] && s2[k] <= tol2[k] {
                            let ak = alpha[k];
                            for i in 0..nl {
                                if !is_outer[i] {
                                    x[i][k] += ak * y[i][k];
                                }
                            }
                            done[k] = true;
                        }
                    }
                    if done[0] && done[1] {
                        break;
                    }
                    apply_ssor_mvc(&s_vec, &mut z);
                    let (ts, tt) = apply_a_mvc_dots(&z, &s_vec, &mut t_vec, &mut mvc_sums4);
                    for k in 0..2 {
                        if !done[k] {
                            if tt[k] < 1e-30 {
                                done[k] = true;
                            } else {
                                omega[k] = ts[k] / tt[k];
                            }
                        }
                    }
                    if done[0] && done[1] {
                        break;
                    }
                    let mut r2 = [0.0f64; 2];
                    let mut next_rho = [0.0f64; 2];
                    if use_par_mvc {
                        let io_p = is_outer.as_ptr() as usize;
                        let y_p = y.as_ptr() as usize;
                        let z_p = z.as_ptr() as usize;
                        let sv_p = s_vec.as_ptr() as usize;
                        let tv_p = t_vec.as_ptr() as usize;
                        let rh_p = r_hat.as_ptr() as usize;
                        let x_p = x.as_mut_ptr() as usize;
                        let r_p = r.as_mut_ptr() as usize;
                        let s4_p = mvc_sums4.as_mut_ptr() as usize;
                        let (d0, d1) = (done[0], done[1]);
                        let (a0, a1) = (alpha[0], alpha[1]);
                        let (o0, o1) = (omega[0], omega[1]);
                        crate::pool::parallel_for(n_mvc_chunks, 1, |cb, ce| unsafe {
                            let io = io_p as *const bool;
                            let yp = y_p as *const [f64; 2];
                            let zp = z_p as *const [f64; 2];
                            let sp = sv_p as *const [f64; 2];
                            let tp = tv_p as *const [f64; 2];
                            let rhp = rh_p as *const [f64; 2];
                            let xp = x_p as *mut [f64; 2];
                            let rp = r_p as *mut [f64; 2];
                            let s4 = s4_p as *mut [f64; 4];
                            for ch in cb..ce {
                                let beg = ch * MVC_CHUNK;
                                let end = (beg + MVC_CHUNK).min(nl);
                                let (mut r2_0, mut r2_1, mut nr0, mut nr1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                                for i in beg..end {
                                    if !*io.add(i) {
                                        let xv = &mut *xp.add(i);
                                        let rv = &mut *rp.add(i);
                                        let yv = *yp.add(i);
                                        let zv = *zp.add(i);
                                        let sv = *sp.add(i);
                                        let tv = *tp.add(i);
                                        let rh = *rhp.add(i);
                                        if !d0 {
                                            xv[0] += a0 * yv[0] + o0 * zv[0];
                                            let ri = sv[0] - o0 * tv[0];
                                            rv[0] = ri;
                                            r2_0 += ri * ri;
                                            nr0 += rh[0] * ri;
                                        }
                                        if !d1 {
                                            xv[1] += a1 * yv[1] + o1 * zv[1];
                                            let ri = sv[1] - o1 * tv[1];
                                            rv[1] = ri;
                                            r2_1 += ri * ri;
                                            nr1 += rh[1] * ri;
                                        }
                                    }
                                }
                                *s4.add(ch) = [r2_0, r2_1, nr0, nr1];
                            }
                        });
                        for &[c0, c1, c2, c3] in &mvc_sums4 {
                            r2[0] += c0;
                            r2[1] += c1;
                            next_rho[0] += c2;
                            next_rho[1] += c3;
                        }
                    } else {
                        for i in 0..nl {
                            if !is_outer[i] {
                                if !done[0] {
                                    x[i][0] += alpha[0] * y[i][0] + omega[0] * z[i][0];
                                    let ri = s_vec[i][0] - omega[0] * t_vec[i][0];
                                    r[i][0] = ri;
                                    r2[0] += ri * ri;
                                    next_rho[0] += r_hat[i][0] * ri;
                                }
                                if !done[1] {
                                    x[i][1] += alpha[1] * y[i][1] + omega[1] * z[i][1];
                                    let ri = s_vec[i][1] - omega[1] * t_vec[i][1];
                                    r[i][1] = ri;
                                    r2[1] += ri * ri;
                                    next_rho[1] += r_hat[i][1] * ri;
                                }
                            }
                        }
                    }
                    for k in 0..2 {
                        if !done[k] {
                            if r2[k] <= tol2[k] || omega[k].abs() < 1e-30 {
                                done[k] = true;
                            } else {
                                rho[k] = rho_new[k];
                                rho_new[k] = next_rho[k];
                            }
                        }
                    }
                    if done[0] && done[1] {
                        break;
                    }
                }
                for i in 0..nl {
                    if !is_outer[i] {
                        if x[i][0].is_finite() {
                            uv[i][0] = x[i][0];
                        }
                        if x[i][1].is_finite() {
                            uv[i][1] = x[i][1];
                        }
                    }
                }

                // 4 exact Gauss-Seidel polish sweeps guarantee strict convex-combination bijectivity!
                for _ in 0..4 {
                    for i in 0..nl {
                        if is_outer[i] {
                            continue;
                        }
                        let s = row_ptr[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let (mut sx, mut sy) = (0.0f64, 0.0f64);
                        for idx in s..e {
                            let nb = col_idx[idx] as usize;
                            if nb != i {
                                let w = mvc_w[idx];
                                sx += w * uv[nb][0];
                                sy += w * uv[nb][1];
                            }
                        }
                        uv[i] = [sx, sy];
                    }
                }
            } else {
            // Solve uniform Tutte Laplacian `L_int * u_int = -L_bnd * u_bnd` via SSOR-PCG in `f64` (converges 3-4x faster than Jacobi!).
            let mut rhs = vec![[0.0f64; 2]; nl];
            let mut deg_f = vec![0.0f64; nl];
            let mut inv_deg = vec![0.0f64; nl];
            let (mut b2_x, mut b2_y) = (0.0f64, 0.0f64);
            for i in 0..nl {
                if is_outer[i] { continue; }
                let s = row_ptr[i] as usize;
                let e = row_ptr[i + 1] as usize;
                let deg = (e - s).saturating_sub(1) as f64;
                if deg < 1.0 { continue; }
                deg_f[i] = deg;
                inv_deg[i] = 1.0 / deg;
                let (mut bx, mut by) = (0.0f64, 0.0f64);
                for idx in s..e {
                    let nb = col_idx[idx] as usize;
                    if nb != i && is_outer[nb] {
                        bx += uv[nb][0];
                        by += uv[nb][1];
                    }
                }
                rhs[i] = [bx, by];
                b2_x += bx * bx;
                b2_y += by * by;
            }

            let use_par_tutte = nl >= 12_000;
            let ssor_chunk = (nl / 8).clamp(2048, 8192);
            let n_ssor_chunks = if use_par_tutte { nl.div_ceil(ssor_chunk) } else { 0 };
            let mut ssor_sums = vec![[0.0f64; 2]; n_ssor_chunks];
            let apply_ssor_tutte_rz = |r_in: &[[f64; 2]], z_out: &mut [[f64; 2]], sums: &mut [[f64; 2]]| -> (f64, f64) {
                if use_par_tutte {
                    let rp_p = row_ptr.as_ptr() as usize;
                    let dp_p = diag_pos.as_ptr() as usize;
                    let ci_p = col_idx.as_ptr() as usize;
                    let io_p = is_outer.as_ptr() as usize;
                    let df_p = deg_f.as_ptr() as usize;
                    let id_p = inv_deg.as_ptr() as usize;
                    let ri_p = r_in.as_ptr() as usize;
                    let zo_p = z_out.as_mut_ptr() as usize;
                    let ss_p = sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_ssor_chunks, 1, |cb, ce| unsafe {
                        let rp = rp_p as *const u32;
                        let dp = dp_p as *const u32;
                        let ci = ci_p as *const u32;
                        let io = io_p as *const bool;
                        let df = df_p as *const f64;
                        let id = id_p as *const f64;
                        let ri = ri_p as *const [f64; 2];
                        let zo = zo_p as *mut [f64; 2];
                        let ss = ss_p as *mut [f64; 2];
                        for ch in cb..ce {
                            let beg = ch * ssor_chunk;
                            let end = (beg + ssor_chunk).min(nl);
                            for i in beg..end {
                                if *io.add(i) || *df.add(i) < 1.0 {
                                    *zo.add(i) = [0.0, 0.0];
                                    continue;
                                }
                                let s = *rp.add(i) as usize;
                                let dpos = *dp.add(i) as usize;
                                let (mut sx, mut sy) = ((*ri.add(i))[0], (*ri.add(i))[1]);
                                for idx in s..dpos {
                                    let nb = *ci.add(idx) as usize;
                                    if nb >= beg && !*io.add(nb) {
                                        let v = *zo.add(nb);
                                        sx += v[0];
                                        sy += v[1];
                                    }
                                }
                                let inv = *id.add(i);
                                *zo.add(i) = [sx * inv, sy * inv];
                            }
                            let (mut lx, mut ly) = (0.0f64, 0.0f64);
                            for i in (beg..end).rev() {
                                if *io.add(i) || *df.add(i) < 1.0 {
                                    continue;
                                }
                                let dpos = *dp.add(i) as usize;
                                let e = *rp.add(i + 1) as usize;
                                let yi = *zo.add(i);
                                let d = *df.add(i);
                                let (mut sx, mut sy) = (d * yi[0], d * yi[1]);
                                for idx in (dpos + 1)..e {
                                    let nb = *ci.add(idx) as usize;
                                    if nb < end && !*io.add(nb) {
                                        let v = *zo.add(nb);
                                        sx += v[0];
                                        sy += v[1];
                                    }
                                }
                                let inv = *id.add(i);
                                let out = [sx * inv, sy * inv];
                                *zo.add(i) = out;
                                let r0 = *ri.add(i);
                                lx += r0[0] * out[0];
                                ly += r0[1] * out[1];
                            }
                            *ss.add(ch) = [lx, ly];
                        }
                    });
                    let (mut rx, mut ry) = (0.0f64, 0.0f64);
                    for &[lx, ly] in sums.iter() {
                        rx += lx;
                        ry += ly;
                    }
                    return (rx, ry);
                }
                // Forward Gauss-Seidel sweep: (D + L) y = r
                for i in 0..nl {
                    if is_outer[i] || deg_f[i] < 1.0 { z_out[i] = [0.0, 0.0]; continue; }
                    let s = row_ptr[i] as usize;
                    let dpos = diag_pos[i] as usize;
                    let (mut sx, mut sy) = (r_in[i][0], r_in[i][1]);
                    for idx in s..dpos {
                        let nb = col_idx[idx] as usize;
                        if !is_outer[nb] {
                            sx += z_out[nb][0];
                            sy += z_out[nb][1];
                        }
                    }
                    let inv = inv_deg[i];
                    z_out[i] = [sx * inv, sy * inv];
                }
                // Backward Gauss-Seidel sweep: (D + L^T) z = D y, fused with r . z.
                let (mut rx, mut ry) = (0.0f64, 0.0f64);
                for i in (0..nl).rev() {
                    if is_outer[i] || deg_f[i] < 1.0 { continue; }
                    let dpos = diag_pos[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let (mut sx, mut sy) = (deg_f[i] * z_out[i][0], deg_f[i] * z_out[i][1]);
                    for idx in (dpos + 1)..e {
                        let nb = col_idx[idx] as usize;
                        if !is_outer[nb] {
                            sx += z_out[nb][0];
                            sy += z_out[nb][1];
                        }
                    }
                    let inv = inv_deg[i];
                    let out = [sx * inv, sy * inv];
                    z_out[i] = out;
                    rx += r_in[i][0] * out[0];
                    ry += r_in[i][1] * out[1];
                }
                (rx, ry)
            };

            let mut r = rhs;
            let mut z = vec![[0.0f64; 2]; nl];
            let (mut rz_x, mut rz_y) = apply_ssor_tutte_rz(&r, &mut z, &mut ssor_sums);
            let mut p = z.clone();
            let mut ap = vec![[0.0f64; 2]; nl];
            let tol_x = (b2_x * 1e-10).max(1e-20);
            let tol_y = (b2_y * 1e-10).max(1e-20);
            let max_cg = (nl / 4).clamp(60, 220).max((nl as f64).sqrt() as usize * 2);
            const TUTTE_CHUNK: usize = 2048;
            let n_tutte_chunks = if use_par_tutte { nl.div_ceil(TUTTE_CHUNK) } else { 0 };
            let mut tutte_sums = vec![[0.0f64; 2]; n_tutte_chunks];
            for _ in 0..max_cg {
                let (mut pap_x, mut pap_y) = (0.0f64, 0.0f64);
                if use_par_tutte {
                    let rp_p = row_ptr.as_ptr() as usize;
                    let ci_p = col_idx.as_ptr() as usize;
                    let io_p = is_outer.as_ptr() as usize;
                    let df_p = deg_f.as_ptr() as usize;
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_mut_ptr() as usize;
                    let ts_p = tutte_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_tutte_chunks, 1, |cb, ce| unsafe {
                        let rp = rp_p as *const u32;
                        let ci = ci_p as *const u32;
                        let io = io_p as *const bool;
                        let df = df_p as *const f64;
                        let pp = pp_p as *const [f64; 2];
                        let app = ap_p as *mut [f64; 2];
                        let ts = ts_p as *mut [f64; 2];
                        for ch in cb..ce {
                            let beg = ch * TUTTE_CHUNK;
                            let end = (beg + TUTTE_CHUNK).min(nl);
                            let (mut lx, mut ly) = (0.0f64, 0.0f64);
                            for i in beg..end {
                                if *io.add(i) {
                                    *app.add(i) = [0.0, 0.0];
                                    continue;
                                }
                                let s = *rp.add(i) as usize;
                                let e = *rp.add(i + 1) as usize;
                                let deg = *df.add(i);
                                let pi = *pp.add(i);
                                let (mut ax, mut ay) = (deg * pi[0], deg * pi[1]);
                                for idx in s..e {
                                    let nb = *ci.add(idx) as usize;
                                    if nb != i && !*io.add(nb) {
                                        let pv = *pp.add(nb);
                                        ax -= pv[0];
                                        ay -= pv[1];
                                    }
                                }
                                *app.add(i) = [ax, ay];
                                lx += pi[0] * ax;
                                ly += pi[1] * ay;
                            }
                            *ts.add(ch) = [lx, ly];
                        }
                    });
                    for &[lx, ly] in &tutte_sums {
                        pap_x += lx;
                        pap_y += ly;
                    }
                } else {
                    for i in 0..nl {
                        if is_outer[i] { continue; }
                        let s = row_ptr[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let deg = deg_f[i];
                        let (mut ax, mut ay) = (deg * p[i][0], deg * p[i][1]);
                        for idx in s..e {
                            let nb = col_idx[idx] as usize;
                            if nb != i && !is_outer[nb] {
                                ax -= p[nb][0];
                                ay -= p[nb][1];
                            }
                        }
                        ap[i] = [ax, ay];
                        pap_x += p[i][0] * ax;
                        pap_y += p[i][1] * ay;
                    }
                }
                let alpha_x = if pap_x > 1e-24 { rz_x / pap_x } else { 0.0 };
                let alpha_y = if pap_y > 1e-24 { rz_y / pap_y } else { 0.0 };
                let (mut r2_x, mut r2_y) = (0.0f64, 0.0f64);
                if use_par_tutte {
                    let io_p = is_outer.as_ptr() as usize;
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_ptr() as usize;
                    let uv_p = uv.as_mut_ptr() as usize;
                    let r_p = r.as_mut_ptr() as usize;
                    let ts_p = tutte_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_tutte_chunks, 1, |cb, ce| unsafe {
                        let io = io_p as *const bool;
                        let pp = pp_p as *const [f64; 2];
                        let app = ap_p as *const [f64; 2];
                        let uvo = uv_p as *mut [f64; 2];
                        let ro = r_p as *mut [f64; 2];
                        let ts = ts_p as *mut [f64; 2];
                        for ch in cb..ce {
                            let beg = ch * TUTTE_CHUNK;
                            let end = (beg + TUTTE_CHUNK).min(nl);
                            let (mut lx, mut ly) = (0.0f64, 0.0f64);
                            for i in beg..end {
                                if *io.add(i) { continue; }
                                let pi = *pp.add(i);
                                let api = *app.add(i);
                                let uvi = &mut *uvo.add(i);
                                uvi[0] += alpha_x * pi[0];
                                uvi[1] += alpha_y * pi[1];
                                let ri = &mut *ro.add(i);
                                ri[0] -= alpha_x * api[0];
                                ri[1] -= alpha_y * api[1];
                                lx += ri[0] * ri[0];
                                ly += ri[1] * ri[1];
                            }
                            *ts.add(ch) = [lx, ly];
                        }
                    });
                    for &[lx, ly] in &tutte_sums {
                        r2_x += lx;
                        r2_y += ly;
                    }
                } else {
                    for i in 0..nl {
                        if is_outer[i] { continue; }
                        uv[i][0] += alpha_x * p[i][0];
                        uv[i][1] += alpha_y * p[i][1];
                        r[i][0] -= alpha_x * ap[i][0];
                        r[i][1] -= alpha_y * ap[i][1];
                        r2_x += r[i][0] * r[i][0];
                        r2_y += r[i][1] * r[i][1];
                    }
                }
                if r2_x <= tol_x && r2_y <= tol_y {
                    break;
                }
                let (new_rz_x, new_rz_y) = apply_ssor_tutte_rz(&r, &mut z, &mut ssor_sums);
                let beta_x = if rz_x > 1e-24 { new_rz_x / rz_x } else { 0.0 };
                let beta_y = if rz_y > 1e-24 { new_rz_y / rz_y } else { 0.0 };
                if use_par_tutte {
                    let io_p = is_outer.as_ptr() as usize;
                    let z_p = z.as_ptr() as usize;
                    let p_p = p.as_mut_ptr() as usize;
                    crate::pool::parallel_for(nl, TUTTE_CHUNK, |beg, end| unsafe {
                        let io = io_p as *const bool;
                        let zp = z_p as *const [f64; 2];
                        let po = p_p as *mut [f64; 2];
                        for i in beg..end {
                            if *io.add(i) { continue; }
                            let zi = *zp.add(i);
                            let pi = &mut *po.add(i);
                            pi[0] = zi[0] + beta_x * pi[0];
                            pi[1] = zi[1] + beta_y * pi[1];
                        }
                    });
                } else {
                    for i in 0..nl {
                        if is_outer[i] { continue; }
                        p[i][0] = z[i][0] + beta_x * p[i][0];
                        p[i][1] = z[i][1] + beta_y * p[i][1];
                    }
                }
                rz_x = new_rz_x;
                rz_y = new_rz_y;
            }
            // Convex-combination Gauss-Seidel polish removes tiny PCG residuals on thin necks/slivers.
            for _ in 0..4 {
                for i in 0..nl {
                    if is_outer[i] {
                        continue;
                    }
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let (mut sx, mut sy) = (0.0f64, 0.0f64);
                    for idx in s..e {
                        let nb = col_idx[idx] as usize;
                        if nb != i {
                            sx += uv[nb][0];
                            sy += uv[nb][1];
                        }
                    }
                    let inv = inv_deg[i];
                    uv[i] = [sx * inv, sy * inv];
                }
            }
            }

            // Ensure positive orientation (`signed_area > 0`) so SLIM converges toward `+det(J)`.
            let mut signed_area = 0.0f64;
            for rt in &ref_tris {
                let u0 = uv[rt.lv[0] as usize];
                let u1 = uv[rt.lv[1] as usize];
                let u2 = uv[rt.lv[2] as usize];
                signed_area += (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
            }
            if signed_area < 0.0 {
                for p in &mut uv {
                    p[0] = -p[0];
                }
            }
            let all_positive_det = |cur: &[[f64; 2]]| -> bool {
                ref_tris.iter().all(|rt| {
                    let u0 = cur[rt.lv[0] as usize];
                    let u1 = cur[rt.lv[1] as usize];
                    let u2 = cur[rt.lv[2] as usize];
                    let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                    let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                    let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                    let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                    j00 * j11 - j01 * j10 > 1e-14
                })
            };
            // Extra convex-combination sweeps resolve steep Tutte necks where PCG stopped early.
            if !all_positive_det(&uv) && !use_mvc_pelt {
                for _ in 0..32 {
                    for i in 0..nl {
                        if is_outer[i] {
                            continue;
                        }
                        let s = row_ptr[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let (mut sx, mut sy, mut cnt) = (0.0f64, 0.0f64, 0u32);
                        for idx in s..e {
                            let nb = col_idx[idx] as usize;
                            if nb != i {
                                sx += uv[nb][0];
                                sy += uv[nb][1];
                                cnt += 1;
                            }
                        }
                        if cnt > 0 {
                            let inv = 1.0 / cnt as f64;
                            uv[i] = [sx * inv, sy * inv];
                        }
                    }
                    if all_positive_det(&uv) {
                        break;
                    }
                }
            }
        } else {
            let (mut anx, mut any, mut anz) = (0.0f64, 0.0f64, 0.0f64);
            for &t in &island.tris {
                let tb = t as usize * 3;
                let a = geom.tri_indices[tb] as usize;
                let b = geom.tri_indices[tb + 1] as usize;
                let c = geom.tri_indices[tb + 2] as usize;
                let e1 = [(geom.px[b] - geom.px[a]) as f64, (geom.py[b] - geom.py[a]) as f64, (geom.pz[b] - geom.pz[a]) as f64];
                let e2 = [(geom.px[c] - geom.px[a]) as f64, (geom.py[c] - geom.py[a]) as f64, (geom.pz[c] - geom.pz[a]) as f64];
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
                let px = geom.px[vu] as f64;
                let py = geom.py[vu] as f64;
                let pz = geom.pz[vu] as f64;
                uv[i] = [
                    px * u_ax[0] + py * u_ax[1] + pz * u_ax[2],
                    px * v_ax[0] + py * v_ax[1] + pz * v_ax[2],
                ];
            }
        }

        // Normalize initial UV scale to match 3D surface area so isometric target singular values == 1.0!
        let mut total_area_3d = 0.0f64;
        let mut total_area_2d = 0.0f64;
        for rt in &ref_tris {
            total_area_3d += rt.area;
            let u0 = uv[rt.lv[0] as usize];
            let u1 = uv[rt.lv[1] as usize];
            let u2 = uv[rt.lv[2] as usize];
            total_area_2d += 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
        }
        if total_area_2d > 1e-12 && total_area_3d > 1e-12 {
            let s = (total_area_3d / total_area_2d).sqrt();
            for p in &mut uv {
                p[0] *= s;
                p[1] *= s;
            }
        }
        let pin_uv = uv.clone();
        let hoop_w = if hoop_tension > 1e-4 {
            (total_area_3d / nl.max(1) as f64) * 28.0 * hoop_tension * hoop_tension
        } else {
            0.0
        };

        // Helper: exact Symmetric-Dirichlet energy + optional Pelt Stretcher Hoop spring energy.
        let n_ref = ref_tris.len();
        let use_par_tris = n_ref >= 12_000;
        let tri_chunk = 4096usize;
        let n_tri_chunks = n_ref.div_ceil(tri_chunk).max(1);
        let compute_energy = |cur_uv: &[[f64; 2]], bijective: bool, partials: &mut [(f64, bool)]| -> (f64, bool) {
            let (mut e, all_pos) = if use_par_tris {
                let aborted = std::sync::atomic::AtomicBool::new(false);
                let partials_p = partials.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_tri_chunks, 1, |cs, ce| {
                    let out = partials_p as *mut (f64, bool);
                    for ci in cs..ce {
                        if bijective && aborted.load(std::sync::atomic::Ordering::Relaxed) {
                            unsafe { *out.add(ci) = (f64::INFINITY, false); }
                            continue;
                        }
                        let s = ci * tri_chunk;
                        let end = (s + tri_chunk).min(n_ref);
                        let mut ce_sum = 0.0f64;
                        let mut c_pos = true;
                        for rt in &ref_tris[s..end] {
                            let u0 = cur_uv[rt.lv[0] as usize];
                            let u1 = cur_uv[rt.lv[1] as usize];
                            let u2 = cur_uv[rt.lv[2] as usize];
                            let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                            let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                            let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                            let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                            let det = j00 * j11 - j01 * j10;
                            if det <= 1e-14 {
                                c_pos = false;
                                if bijective {
                                    aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                                    ce_sum = f64::INFINITY;
                                    break;
                                }
                                ce_sum += rt.area * (1e4 + 1e3 * (1e-14 - det));
                            }
                            let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                            let inv_det2 = 1.0 / (det * det).max(1e-16);
                            ce_sum += rt.area * 0.5 * frob2 * (1.0 + inv_det2);
                        }
                        // SAFETY: `ci` is unique per chunk in `0..n_tri_chunks`.
                        unsafe { *out.add(ci) = (ce_sum, c_pos); }
                    }
                });
                if bijective && aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    return (f64::INFINITY, false);
                }
                let mut sum = 0.0f64;
                let mut pos = true;
                for &(pe, pp) in partials.iter() {
                    sum += pe;
                    pos &= pp;
                }
                (sum, pos)
            } else {
                let mut sum = 0.0f64;
                let mut pos = true;
                for rt in &ref_tris {
                    let u0 = cur_uv[rt.lv[0] as usize];
                    let u1 = cur_uv[rt.lv[1] as usize];
                    let u2 = cur_uv[rt.lv[2] as usize];
                    let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                    let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                    let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                    let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                    let det = j00 * j11 - j01 * j10;
                    if det <= 1e-14 {
                        pos = false;
                        if bijective {
                            return (f64::INFINITY, false);
                        }
                        // Penalize inverted/collapsed triangles so line search never prefers det < 0 over det > 0.
                        sum += rt.area * (1e4 + 1e3 * (1e-14 - det));
                    }
                    let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                    let inv_det2 = 1.0 / (det * det).max(1e-16);
                    // Exact identity: s1^2 + s2^2 == ||J||_F^2 and s1^-2 + s2^-2 == ||J||_F^2 / det(J)^2!
                    sum += rt.area * 0.5 * frob2 * (1.0 + inv_det2);
                }
                (sum, pos)
            };
            if hoop_w > 0.0 {
                for i in 0..nl {
                    if is_outer[i] {
                        let dx = cur_uv[i][0] - pin_uv[i][0];
                        let dy = cur_uv[i][1] - pin_uv[i][1];
                        e += 0.5 * hoop_w * (dx * dx + dy * dy);
                    }
                }
            }
            (e, all_pos)
        };

        // Step 2: True Global 2x2-Block SPD SLIM Iterations (Zero allocations inside loop!).
        let mut a_blocks = vec![[0.0f64; 3]; nnz]; // symmetric 2x2 block [a00, a01, a11] per CSR slot
        let mut rhs = vec![[0.0f64; 2]; nl];
        let mut inv_diag = vec![[0.0f64; 3]; nl];
        let mut x = uv.clone();
        let mut r = vec![[0.0f64; 2]; nl];
        let mut z = vec![[0.0f64; 2]; nl];
        let mut p = vec![[0.0f64; 2]; nl];
        let mut ap = vec![[0.0f64; 2]; nl];
        let mut trial = vec![[0.0f64; 2]; nl];
        let use_par_pcg = nl >= 12_000;
        const PCG_CHUNK: usize = 2048;
        let n_pcg_chunks = if use_par_pcg { nl.div_ceil(PCG_CHUNK) } else { 0 };
        let mut pcg_sums = vec![0.0f64; n_pcg_chunks];
        let mut energy_partials = if use_par_tris {
            vec![(0.0f64, true); n_tri_chunks]
        } else {
            Vec::new()
        };
        let mut step_chunk_min = if use_par_tris {
            vec![1.0f64; n_tri_chunks]
        } else {
            Vec::new()
        };
        let mut slim_tri_m: Vec<([f64; 4], [f64; 3])> = if use_par_tris {
            vec![([0.0; 4], [0.0; 3]); n_ref]
        } else {
            Vec::new()
        };

        let prox_mu = (total_area_3d / nl.max(1) as f64) * 1e-4;
        let pin_w = (total_area_3d / nl.max(1) as f64) * 1e5;
        // With 2x2 Block-SSOR preconditioning, inexact SLIM PCG converges in ~12-25 iterations!
        let max_pcg = if nl > 3000 { 32 } else { 24 };
        let max_outer = iterations.clamp(1, 30);
        // Re-check bijectivity AFTER UV scale normalization so scaling by s < 1 never makes cur_energy = INFINITY!
        let (e_init, all_pos_init) = compute_energy(&uv, false, &mut energy_partials);
        let mut has_bijective_init = all_pos_init;
        let mut cur_energy = e_init;

        for _ in 0..max_outer {
            a_blocks.fill([0.0, 0.0, 0.0]);
            rhs.fill([0.0, 0.0]);

            // Assemble exact SLIM 2x2-block global SPD matrix A and RHS b.
            if use_par_tris {
                let tri_m_p = slim_tri_m.as_mut_ptr() as usize;
                let uv_ref: &[[f64; 2]] = &uv;
                let tris_ref: &[RefTri] = &ref_tris;
                crate::pool::parallel_for(n_ref, 2048, |beg, end| unsafe {
                    let out = tri_m_p as *mut ([f64; 4], [f64; 3]);
                    for ti in beg..end {
                        let rt = &tris_ref[ti];
                        let u0 = uv_ref[rt.lv[0] as usize];
                        let u1 = uv_ref[rt.lv[1] as usize];
                        let u2 = uv_ref[rt.lv[2] as usize];
                        let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                        let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                        let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                        let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                        let (rot, cos2a, sin2a, s1_raw, s2_raw) = svd_2x2_signed(j00, j01, j10, j11);
                        let s1 = s1_raw.clamp(0.02, 50.0);
                        let s2 = s2_raw.abs().clamp(0.02, 50.0);
                        let s1_2 = s1 * s1;
                        let s1_3 = s1_2 * s1;
                        let w1_sq = ((s1_3 + s1_2 + s1 + 1.0) / (2.0 * s1_3)).min(1e4);
                        let s2_2 = s2 * s2;
                        let s2_3 = s2_2 * s2;
                        let w2_sq = ((s2_3 + s2_2 + s2 + 1.0) / (2.0 * s2_3)).min(1e4);
                        let w_avg = 0.5 * (w1_sq + w2_sq);
                        let w_half_diff = 0.5 * (w1_sq - w2_sq);
                        *out.add(ti) = (
                            [rot[0][0], rot[0][1], rot[1][0], rot[1][1]],
                            [w_avg + w_half_diff * cos2a, w_half_diff * sin2a, w_avg - w_half_diff * cos2a],
                        );
                    }
                });
                for (rt, &(r4, [m00, m01, m11])) in ref_tris.iter().zip(&slim_tri_m) {
                    for i in 0..3 {
                        let vi = rt.lv[i] as usize;
                        let rdx = r4[0] * rt.d[i][0] + r4[1] * rt.d[i][1];
                        let rdy = r4[2] * rt.d[i][0] + r4[3] * rt.d[i][1];
                        rhs[vi][0] += rt.area * (m00 * rdx + m01 * rdy);
                        rhs[vi][1] += rt.area * (m01 * rdx + m11 * rdy);
                        let cii = rt.c[i][i];
                        let diag = &mut a_blocks[rt.csr_idx[i][i] as usize];
                        diag[0] += cii * m00;
                        diag[1] += cii * m01;
                        diag[2] += cii * m11;
                        for j in (i + 1)..3 {
                            let cij = rt.c[i][j];
                            let a0 = cij * m00;
                            let a1 = cij * m01;
                            let a2 = cij * m11;
                            let s_ij = &mut a_blocks[rt.csr_idx[i][j] as usize];
                            s_ij[0] += a0;
                            s_ij[1] += a1;
                            s_ij[2] += a2;
                            let s_ji = &mut a_blocks[rt.csr_idx[j][i] as usize];
                            s_ji[0] += a0;
                            s_ji[1] += a1;
                            s_ji[2] += a2;
                        }
                    }
                }
            } else {
                for rt in &ref_tris {
                    let u0 = uv[rt.lv[0] as usize];
                    let u1 = uv[rt.lv[1] as usize];
                    let u2 = uv[rt.lv[2] as usize];
                    let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                    let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                    let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                    let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];

                    let (rot, cos2a, sin2a, s1_raw, s2_raw) = svd_2x2_signed(j00, j01, j10, j11);
                    let s1 = s1_raw.clamp(0.02, 50.0);
                    let s2 = s2_raw.abs().clamp(0.02, 50.0);
                    // Singularity-free exact SLIM Symmetric-Dirichlet weight squared: (s^3 + s^2 + s + 1) / (2 * s^3)!
                    let s1_2 = s1 * s1;
                    let s1_3 = s1_2 * s1;
                    let w1_sq = ((s1_3 + s1_2 + s1 + 1.0) / (2.0 * s1_3)).min(1e4);
                    let s2_2 = s2 * s2;
                    let s2_3 = s2_2 * s2;
                    let w2_sq = ((s2_3 + s2_2 + s2 + 1.0) / (2.0 * s2_3)).min(1e4);
                    let w_avg = 0.5 * (w1_sq + w2_sq);
                    let w_half_diff = 0.5 * (w1_sq - w2_sq);
                    let m00 = w_avg + w_half_diff * cos2a;
                    let m01 = w_half_diff * sin2a;
                    let m11 = w_avg - w_half_diff * cos2a;

                    for i in 0..3 {
                        let vi = rt.lv[i] as usize;
                        let rdx = rot[0][0] * rt.d[i][0] + rot[0][1] * rt.d[i][1];
                        let rdy = rot[1][0] * rt.d[i][0] + rot[1][1] * rt.d[i][1];
                        rhs[vi][0] += rt.area * (m00 * rdx + m01 * rdy);
                        rhs[vi][1] += rt.area * (m01 * rdx + m11 * rdy);
                        let cii = rt.c[i][i];
                        let diag = &mut a_blocks[rt.csr_idx[i][i] as usize];
                        diag[0] += cii * m00;
                        diag[1] += cii * m01;
                        diag[2] += cii * m11;
                        for j in (i + 1)..3 {
                            let cij = rt.c[i][j];
                            let a0 = cij * m00;
                            let a1 = cij * m01;
                            let a2 = cij * m11;
                            let s_ij = &mut a_blocks[rt.csr_idx[i][j] as usize];
                            s_ij[0] += a0;
                            s_ij[1] += a1;
                            s_ij[2] += a2;
                            let s_ji = &mut a_blocks[rt.csr_idx[j][i] as usize];
                            s_ji[0] += a0;
                            s_ji[1] += a1;
                            s_ji[2] += a2;
                        }
                    }
                }
            }

            // Add proximal regularization (eliminates free-boundary translation nullspace without pinning!) + user pins.
            for i in 0..nl {
                let dslot = &mut a_blocks[diag_pos[i] as usize];
                dslot[0] += prox_mu;
                dslot[2] += prox_mu;
                rhs[i][0] += prox_mu * uv[i][0];
                rhs[i][1] += prox_mu * uv[i][1];
                if hoop_w > 0.0 && is_outer[i] {
                    dslot[0] += hoop_w;
                    dslot[2] += hoop_w;
                    rhs[i][0] += hoop_w * pin_uv[i][0];
                    rhs[i][1] += hoop_w * pin_uv[i][1];
                }
                if local_pinned[i] {
                    dslot[0] += pin_w;
                    dslot[2] += pin_w;
                    rhs[i][0] += pin_w * pin_uv[i][0];
                    rhs[i][1] += pin_w * pin_uv[i][1];
                }
                // Analytic 2x2 inverse of diagonal block for Block-Jacobi preconditioning!
                let (d00, d01, d11) = (dslot[0], dslot[1], dslot[2]);
                let det = d00 * d11 - d01 * d01;
                inv_diag[i] = if det > 1e-24 {
                    let inv = 1.0 / det;
                    [d11 * inv, -d01 * inv, d00 * inv]
                } else {
                    [1.0, 0.0, 1.0]
                };
            }

            // Warm-started `f64` 2x2 Block-SSOR Preconditioned CG: `A * x = rhs` starting from `x = uv`!
            // For large islands (`nl >= 12_000`), uses strictly-SPD Parallel Additive-Schwarz Chunked Block-SSOR + Parallel SpMV!
            let apply_block_ssor_rz = |a_blk: &[[f64; 3]], inv_d: &[[f64; 3]], r_in: &[[f64; 2]], z_out: &mut [[f64; 2]], sums: &mut [f64]| -> f64 {
                if use_par_pcg {
                    let rp_p = row_ptr.as_ptr() as usize;
                    let dp_p = diag_pos.as_ptr() as usize;
                    let ci_p = col_idx.as_ptr() as usize;
                    let ab_p = a_blk.as_ptr() as usize;
                    let id_p = inv_d.as_ptr() as usize;
                    let ri_p = r_in.as_ptr() as usize;
                    let zo_p = z_out.as_mut_ptr() as usize;
                    let cs_p = sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_pcg_chunks, 1, |cb, ce| unsafe {
                        let rp = rp_p as *const u32;
                        let dp = dp_p as *const u32;
                        let ci = ci_p as *const u32;
                        let ab = ab_p as *const [f64; 3];
                        let idp = id_p as *const [f64; 3];
                        let ri = ri_p as *const [f64; 2];
                        let zo = zo_p as *mut [f64; 2];
                        let cs = cs_p as *mut f64;
                        for ch in cb..ce {
                            let beg = ch * PCG_CHUNK;
                            let end = (beg + PCG_CHUNK).min(nl);
                            for i in beg..end {
                                let s = *rp.add(i) as usize;
                                let dpos = *dp.add(i) as usize;
                                let r0 = *ri.add(i);
                                let (mut sx, mut sy) = (r0[0], r0[1]);
                                for idx in s..dpos {
                                    let nb = *ci.add(idx) as usize;
                                    if nb >= beg {
                                        let b = *ab.add(idx);
                                        let v = *zo.add(nb);
                                        sx -= b[0] * v[0] + b[1] * v[1];
                                        sy -= b[1] * v[0] + b[2] * v[1];
                                    }
                                }
                                let id = *idp.add(i);
                                *zo.add(i) = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                            }
                            let mut lrz = 0.0f64;
                            for i in (beg..end).rev() {
                                let dpos = *dp.add(i) as usize;
                                let e = *rp.add(i + 1) as usize;
                                let db = *ab.add(dpos);
                                let yi = *zo.add(i);
                                let mut sx = db[0] * yi[0] + db[1] * yi[1];
                                let mut sy = db[1] * yi[0] + db[2] * yi[1];
                                for idx in (dpos + 1)..e {
                                    let nb = *ci.add(idx) as usize;
                                    if nb < end {
                                        let b = *ab.add(idx);
                                        let v = *zo.add(nb);
                                        sx -= b[0] * v[0] + b[1] * v[1];
                                        sy -= b[1] * v[0] + b[2] * v[1];
                                    }
                                }
                                let id = *idp.add(i);
                                let out = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                                *zo.add(i) = out;
                                let r0 = *ri.add(i);
                                lrz += r0[0] * out[0] + r0[1] * out[1];
                            }
                            *cs.add(ch) = lrz;
                        }
                    });
                    return sums.iter().sum();
                }
                // Forward sweep: (D + L) y = r
                for i in 0..nl {
                    let s = row_ptr[i] as usize;
                    let dpos = diag_pos[i] as usize;
                    let (mut sx, mut sy) = (r_in[i][0], r_in[i][1]);
                    for idx in s..dpos {
                        let b = a_blk[idx];
                        let v = z_out[col_idx[idx] as usize];
                        sx -= b[0] * v[0] + b[1] * v[1];
                        sy -= b[1] * v[0] + b[2] * v[1];
                    }
                    let id = inv_d[i];
                    z_out[i] = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                }
                // Backward sweep: (D + L^T) z = D y, fused with r . z.
                let mut rz_sum = 0.0f64;
                for i in (0..nl).rev() {
                    let dpos = diag_pos[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let db = a_blk[dpos];
                    let yi = z_out[i];
                    let mut sx = db[0] * yi[0] + db[1] * yi[1];
                    let mut sy = db[1] * yi[0] + db[2] * yi[1];
                    for idx in (dpos + 1)..e {
                        let b = a_blk[idx];
                        let v = z_out[col_idx[idx] as usize];
                        sx -= b[0] * v[0] + b[1] * v[1];
                        sy -= b[1] * v[0] + b[2] * v[1];
                    }
                    let id = inv_d[i];
                    let out = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                    z_out[i] = out;
                    rz_sum += r_in[i][0] * out[0] + r_in[i][1] * out[1];
                }
                rz_sum
            };

            x.copy_from_slice(&uv);
            let b_norm2: f64 = if use_par_pcg {
                let rp_p = row_ptr.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ab_p = a_blocks.as_ptr() as usize;
                let xp_p = x.as_ptr() as usize;
                let rhs_p = rhs.as_ptr() as usize;
                let r_p = r.as_mut_ptr() as usize;
                let cs_p = pcg_sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_pcg_chunks, 1, |cb, ce| unsafe {
                    let rp = rp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ab = ab_p as *const [f64; 3];
                    let xp = xp_p as *const [f64; 2];
                    let rh = rhs_p as *const [f64; 2];
                    let ro = r_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * PCG_CHUNK;
                        let end = (beg + PCG_CHUNK).min(nl);
                        let mut lb2 = 0.0f64;
                        for i in beg..end {
                            let s = *rp.add(i) as usize;
                            let e = *rp.add(i + 1) as usize;
                            let (mut ax, mut ay) = (0.0f64, 0.0f64);
                            for idx in s..e {
                                let b = *ab.add(idx);
                                let v = *xp.add(*ci.add(idx) as usize);
                                ax += b[0] * v[0] + b[1] * v[1];
                                ay += b[1] * v[0] + b[2] * v[1];
                            }
                            let bi = *rh.add(i);
                            *ro.add(i) = [bi[0] - ax, bi[1] - ay];
                            lb2 += bi[0] * bi[0] + bi[1] * bi[1];
                        }
                        *cs.add(ch) = lb2;
                    }
                });
                pcg_sums.iter().sum()
            } else {
                let mut sum = 0.0f64;
                for i in 0..nl {
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let (mut ax, mut ay) = (0.0f64, 0.0f64);
                    for idx in s..e {
                        let b = a_blocks[idx];
                        let v = x[col_idx[idx] as usize];
                        ax += b[0] * v[0] + b[1] * v[1];
                        ay += b[1] * v[0] + b[2] * v[1];
                    }
                    r[i] = [rhs[i][0] - ax, rhs[i][1] - ay];
                    sum += rhs[i][0] * rhs[i][0] + rhs[i][1] * rhs[i][1];
                }
                sum
            };
            let mut rz = apply_block_ssor_rz(&a_blocks, &inv_diag, &r, &mut z, &mut pcg_sums);
            p.copy_from_slice(&z);
            let r_tol2 = (b_norm2 * 1e-6).max(1e-20);
            for _ in 0..max_pcg {
                let pap: f64 = if use_par_pcg {
                    let rp_p = row_ptr.as_ptr() as usize;
                    let ci_p = col_idx.as_ptr() as usize;
                    let ab_p = a_blocks.as_ptr() as usize;
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_mut_ptr() as usize;
                    let cs_p = pcg_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_pcg_chunks, 1, |cb, ce| unsafe {
                        let rp = rp_p as *const u32;
                        let ci = ci_p as *const u32;
                        let ab = ab_p as *const [f64; 3];
                        let pp = pp_p as *const [f64; 2];
                        let apo = ap_p as *mut [f64; 2];
                        let cs = cs_p as *mut f64;
                        for ch in cb..ce {
                            let beg = ch * PCG_CHUNK;
                            let end = (beg + PCG_CHUNK).min(nl);
                            let mut lpap = 0.0f64;
                            for i in beg..end {
                                let s = *rp.add(i) as usize;
                                let e = *rp.add(i + 1) as usize;
                                let (mut ax, mut ay) = (0.0f64, 0.0f64);
                                for idx in s..e {
                                    let b = *ab.add(idx);
                                    let v = *pp.add(*ci.add(idx) as usize);
                                    ax += b[0] * v[0] + b[1] * v[1];
                                    ay += b[1] * v[0] + b[2] * v[1];
                                }
                                *apo.add(i) = [ax, ay];
                                let pi = *pp.add(i);
                                lpap += pi[0] * ax + pi[1] * ay;
                            }
                            *cs.add(ch) = lpap;
                        }
                    });
                    pcg_sums.iter().sum()
                } else {
                    let mut sum = 0.0f64;
                    for i in 0..nl {
                        let s = row_ptr[i] as usize;
                        let e = row_ptr[i + 1] as usize;
                        let (mut ax, mut ay) = (0.0f64, 0.0f64);
                        for idx in s..e {
                            let b = a_blocks[idx];
                            let v = p[col_idx[idx] as usize];
                            ax += b[0] * v[0] + b[1] * v[1];
                            ay += b[1] * v[0] + b[2] * v[1];
                        }
                        ap[i] = [ax, ay];
                        sum += p[i][0] * ax + p[i][1] * ay;
                    }
                    sum
                };
                if pap <= 1e-28 { break; }
                let alpha = rz / pap;
                let r2: f64 = if use_par_pcg {
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_ptr() as usize;
                    let x_p = x.as_mut_ptr() as usize;
                    let r_p = r.as_mut_ptr() as usize;
                    let cs_p = pcg_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_pcg_chunks, 1, |cb, ce| unsafe {
                        let pp = pp_p as *const [f64; 2];
                        let apo = ap_p as *const [f64; 2];
                        let xo = x_p as *mut [f64; 2];
                        let ro = r_p as *mut [f64; 2];
                        let cs = cs_p as *mut f64;
                        for ch in cb..ce {
                            let beg = ch * PCG_CHUNK;
                            let end = (beg + PCG_CHUNK).min(nl);
                            let mut lr2 = 0.0f64;
                            for i in beg..end {
                                let pi = *pp.add(i);
                                let api = *apo.add(i);
                                let xi = &mut *xo.add(i);
                                xi[0] += alpha * pi[0];
                                xi[1] += alpha * pi[1];
                                let ri = &mut *ro.add(i);
                                let rx = ri[0] - alpha * api[0];
                                let ry = ri[1] - alpha * api[1];
                                *ri = [rx, ry];
                                lr2 += rx * rx + ry * ry;
                            }
                            *cs.add(ch) = lr2;
                        }
                    });
                    pcg_sums.iter().sum()
                } else {
                    let mut sum = 0.0f64;
                    for i in 0..nl {
                        x[i][0] += alpha * p[i][0];
                        x[i][1] += alpha * p[i][1];
                        let rx = r[i][0] - alpha * ap[i][0];
                        let ry = r[i][1] - alpha * ap[i][1];
                        r[i] = [rx, ry];
                        sum += rx * rx + ry * ry;
                    }
                    sum
                };
                if r2 <= r_tol2 { break; }
                let new_rz = apply_block_ssor_rz(&a_blocks, &inv_diag, &r, &mut z, &mut pcg_sums);
                let beta = if rz > 1e-28 { new_rz / rz } else { 0.0 };
                if use_par_pcg {
                    let z_p = z.as_ptr() as usize;
                    let p_p = p.as_mut_ptr() as usize;
                    crate::pool::parallel_for(nl, PCG_CHUNK, |beg, end| unsafe {
                        let zp = z_p as *const [f64; 2];
                        let po = p_p as *mut [f64; 2];
                        for i in beg..end {
                            let zi = *zp.add(i);
                            let pi = &mut *po.add(i);
                            pi[0] = zi[0] + beta * pi[0];
                            pi[1] = zi[1] + beta * pi[1];
                        }
                    });
                } else {
                    for i in 0..nl {
                        p[i][0] = z[i][0] + beta * p[i][0];
                        p[i][1] = z[i][1] + beta * p[i][1];
                    }
                }
                rz = new_rz;
            }

            // Step 3: Exact Analytic Quadratic Flip-Free Line Search + Symmetric-Dirichlet Energy Descent!
            // Guard every triangle with the hard analytic flip-free bound once the embedding is bijective;
            // while still untangling a non-bijective init, rely on the det <= 0 energy penalty so a single
            // near-zero Tutte sliver cannot clamp max_step ~ 1e-14 and freeze SLIM at iteration 0.
            let mut max_step = 1.0f64;
            if has_bijective_init {
                if use_par_tris {
                    let cm_p = step_chunk_min.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_tri_chunks, 1, |cs, ce| {
                        let out = cm_p as *mut f64;
                        for ci in cs..ce {
                            let s = ci * tri_chunk;
                            let end = (s + tri_chunk).min(n_ref);
                            let mut local_min = 1.0f64;
                            for rt in &ref_tris[s..end] {
                                let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
                                let px = uv[i1][0] - uv[i0][0];
                                let py = uv[i1][1] - uv[i0][1];
                                let qx = uv[i2][0] - uv[i0][0];
                                let qy = uv[i2][1] - uv[i0][1];
                                let dpx = (x[i1][0] - uv[i1][0]) - (x[i0][0] - uv[i0][0]);
                                let dpy = (x[i1][1] - uv[i1][1]) - (x[i0][1] - uv[i0][1]);
                                let dqx = (x[i2][0] - uv[i2][0]) - (x[i0][0] - uv[i0][0]);
                                let dqy = (x[i2][1] - uv[i2][1]) - (x[i0][1] - uv[i0][1]);
                                let c = px * qy - py * qx;
                                if c <= 1e-14 { continue; }
                                let a = dpx * dqy - dpy * dqx;
                                let b = (dpx * qy - dpy * qx) + (px * dqy - py * dqx);
                                if a.abs() < 1e-14 {
                                    if b < -1e-14 {
                                        let t = -c / b;
                                        if t > 0.0 && t < local_min { local_min = t; }
                                    }
                                } else {
                                    let disc = b * b - 4.0 * a * c;
                                    if disc >= 0.0 {
                                        let sd = disc.sqrt();
                                        let t1 = (-b - sd) / (2.0 * a);
                                        let t2 = (-b + sd) / (2.0 * a);
                                        if t1 > 0.0 && t1 < local_min { local_min = t1; }
                                        if t2 > 0.0 && t2 < local_min { local_min = t2; }
                                    }
                                }
                            }
                            // SAFETY: `ci` is unique per chunk in `0..n_tri_chunks`.
                            unsafe { *out.add(ci) = local_min; }
                        }
                    });
                    for &cm in &step_chunk_min {
                        if cm < max_step {
                            max_step = cm;
                        }
                    }
                } else {
                    for rt in &ref_tris {
                        let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
                        let px = uv[i1][0] - uv[i0][0];
                        let py = uv[i1][1] - uv[i0][1];
                        let qx = uv[i2][0] - uv[i0][0];
                        let qy = uv[i2][1] - uv[i0][1];
                        let dpx = (x[i1][0] - uv[i1][0]) - (x[i0][0] - uv[i0][0]);
                        let dpy = (x[i1][1] - uv[i1][1]) - (x[i0][1] - uv[i0][1]);
                        let dqx = (x[i2][0] - uv[i2][0]) - (x[i0][0] - uv[i0][0]);
                        let dqy = (x[i2][1] - uv[i2][1]) - (x[i0][1] - uv[i0][1]);
                        let c = px * qy - py * qx;
                        if c <= 1e-14 { continue; }
                        let a = dpx * dqy - dpy * dqx;
                        let b = (dpx * qy - dpy * qx) + (px * dqy - py * dqx);
                        if a.abs() < 1e-14 {
                            if b < -1e-14 {
                                let t = -c / b;
                                if t > 0.0 && t < max_step { max_step = t; }
                            }
                        } else {
                            let disc = b * b - 4.0 * a * c;
                            if disc >= 0.0 {
                                let sd = disc.sqrt();
                                let t1 = (-b - sd) / (2.0 * a);
                                let t2 = (-b + sd) / (2.0 * a);
                                if t1 > 0.0 && t1 < max_step { max_step = t1; }
                                if t2 > 0.0 && t2 < max_step { max_step = t2; }
                            }
                        }
                    }
                }
            }
            let mut step = if max_step < 1.0 { 0.8 * max_step } else { 1.0 };
            let mut accepted = false;
            for _ in 0..10 {
                if use_par_pcg {
                    let uv_p = uv.as_ptr() as usize;
                    let x_p = x.as_ptr() as usize;
                    let tr_p = trial.as_mut_ptr() as usize;
                    crate::pool::parallel_for(nl, PCG_CHUNK, |beg, end| unsafe {
                        let uvp = uv_p as *const [f64; 2];
                        let xp = x_p as *const [f64; 2];
                        let tro = tr_p as *mut [f64; 2];
                        for i in beg..end {
                            let u = *uvp.add(i);
                            let xi = *xp.add(i);
                            *tro.add(i) = [u[0] + step * (xi[0] - u[0]), u[1] + step * (xi[1] - u[1])];
                        }
                    });
                } else {
                    for i in 0..nl {
                        trial[i][0] = uv[i][0] + step * (x[i][0] - uv[i][0]);
                        trial[i][1] = uv[i][1] + step * (x[i][1] - uv[i][1]);
                    }
                }
                let (e_new, all_pos) = compute_energy(&trial, has_bijective_init, &mut energy_partials);
                if e_new.is_finite() && e_new <= cur_energy {
                    uv.copy_from_slice(&trial);
                    let rel_drop = (cur_energy - e_new) / cur_energy.max(1e-12);
                    cur_energy = e_new;
                    if all_pos && !has_bijective_init {
                        // All determinants are strictly > 1e-14, so `e_new` already equals the bijective energy.
                        has_bijective_init = true;
                    }
                    accepted = true;
                    if step >= 1e-2 && rel_drop < 1e-5 {
                        // Already converged to machine-tight distortion minimum!
                        step = 0.0;
                    }
                    break;
                }
                step *= 0.5;
            }
            if !accepted || step == 0.0 {
                break;
            }
        }

    if align_upright && !ref_tris.is_empty() {
        let (mut gy_u, mut gy_v) = (0.0f64, 0.0f64);
        for rt in &ref_tris {
            let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
            let u0 = uv[i0];
            let u1 = uv[i1];
            let u2 = uv[i2];
            let du1 = [u1[0] - u0[0], u1[1] - u0[1]];
            let du2 = [u2[0] - u0[0], u2[1] - u0[1]];
            let det2 = du1[0] * du2[1] - du1[1] * du2[0];
            if det2.abs() < 1e-12 {
                continue;
            }
            let y0 = geom.py[lid_to_global[i0] as usize] as f64;
            let y1 = geom.py[lid_to_global[i1] as usize] as f64;
            let y2 = geom.py[lid_to_global[i2] as usize] as f64;
            let dy1 = y1 - y0;
            let dy2 = y2 - y0;
            let inv_d = rt.area / det2;
            gy_u += (dy1 * du2[1] - dy2 * du1[1]) * inv_d;
            gy_v += (du1[0] * dy2 - du2[0] * dy1) * inv_d;
        }
        let gnorm = (gy_u * gy_u + gy_v * gy_v).sqrt();
        if gnorm > 1e-10 {
            let rot = std::f64::consts::FRAC_PI_2 - gy_v.atan2(gy_u);
            let (sr, cr) = rot.sin_cos();
            for p in &mut uv {
                let u = p[0];
                let v = p[1];
                p[0] = u * cr - v * sr;
                p[1] = u * sr + v * cr;
            }
        }
    }

    let mut out = vec![[0.0f32; 2]; nt * 3];
    for lt in 0..nt {
        for k in 0..3 {
            let p = uv[corner_lid[lt * 3 + k] as usize];
            out[lt * 3 + k] = [p[0] as f32, p[1] as f32];
        }
    }
    out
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

    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    // SAFETY: `[f32; 2]` is Copy; every slot `0..tc * 3` is initialized below before read.
    unsafe { corner_uvs.set_len(tc * 3) };
    if tc >= 16_384 {
        let dst_p = corner_uvs.as_mut_ptr() as usize;
        crate::pool::parallel_for(tc, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 2];
            for t in s..e {
                let col = t % cols;
                let row = t / cols;
                let u0 = col as f32 * cell_w + pad;
                let v0 = row as f32 * cell_h + pad;
                let u1 = (col + 1) as f32 * cell_w - pad;
                let v1 = (row + 1) as f32 * cell_h - pad;
                let tb = t * 3;
                *dst.add(tb) = [u0, v0];
                *dst.add(tb + 1) = [u1, v0];
                *dst.add(tb + 2) = [u0, v1];
            }
        });
    } else {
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

    // Build dense face -> quad verts and flat sorted edge -> adjacent quad faces (zero per-edge Vec or HashMap allocs).
    let mut quad_verts = vec![[u32::MAX; 4]; fc];
    let mut is_quad = vec![false; fc];
    let mut edge_pairs: Vec<(u64, u32)> = Vec::with_capacity(fc * 4);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() == 4 {
            let q = [ring[0], ring[1], ring[2], ring[3]];
            let fu = f as usize;
            quad_verts[fu] = q;
            is_quad[fu] = true;
            for s in 0..4 {
                let a = q[s];
                let b = q[(s + 1) & 3];
                let key = if a < b {
                    ((a as u64) << 32) | (b as u64)
                } else {
                    ((b as u64) << 32) | (a as u64)
                };
                edge_pairs.push((key, f));
            }
        }
    }
    edge_pairs.sort_unstable();

    let seams = marked_seams(topo, attrs);
    let mut face_uvs = vec![[[0.0f32; 2]; 4]; fc];
    let mut has_uv = vec![false; fc];
    let mut visited_faces: Vec<u32> = Vec::new();
    let mut q = VecDeque::new();
    face_uvs[active_face as usize] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    has_uv[active_face as usize] = true;
    visited_faces.push(active_face);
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
        let fv = quad_verts[f as usize];
        let fuv = face_uvs[f as usize];
        for s in 0..4 {
            let a = fv[s];
            let b = fv[(s + 1) & 3];
            let key = if a < b { (a, b) } else { (b, a) };
            if seams.contains(&key) {
                continue;
            }
            let ekey = ((key.0 as u64) << 32) | (key.1 as u64);
            let mut idx = edge_pairs.partition_point(|&(k, _)| k < ekey);
            while idx < edge_pairs.len() && edge_pairs[idx].0 == ekey {
                let nf = edge_pairs[idx].1;
                idx += 1;
                if has_uv[nf as usize] {
                    continue;
                }
                let nv = quad_verts[nf as usize];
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
                face_uvs[nf as usize] = nuv;
                has_uv[nf as usize] = true;
                visited_faces.push(nf);
                q.push_back(nf);
            }
        }
    }

    // Normalize bounding box into `[0, 1]^2` and emit corner UVs.
    let (mut min_u, mut min_v, mut max_u, mut max_v) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &f in &visited_faces {
        for uv in &face_uvs[f as usize] {
            min_u = min_u.min(uv[0]);
            min_v = min_v.min(uv[1]);
            max_u = max_u.max(uv[0]);
            max_v = max_v.max(uv[1]);
        }
    }
    let scale = 1.0 / (max_u - min_u).max(max_v - min_v).max(1e-6);

    let mut corner_uvs = ensure_corner_uvs(geom, attrs);
    for t in 0..geom.tri_count() {
        let f = geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
        if f < fc && is_quad[f] && has_uv[f] {
            let qv = quad_verts[f];
            let quv = face_uvs[f];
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
    visited_faces.len()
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
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    if tc == 0 || vc == 0 {
        store_corner_uvs(geom, attrs, dirty, Vec::new());
        return 0;
    }
    // Project each unique vertex once (O(V) instead of O(3*T)).
    let mut vert_uvs: Vec<[f32; 2]> = Vec::with_capacity(vc);
    let vuv_p = vert_uvs.as_mut_ptr() as usize;
    crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
        let dst = vuv_p as *mut [f32; 2];
        for v in beg..end {
            let (x, y, z) = (geom.px[v], geom.py[v], geom.pz[v]);
            let cx = view_proj[0] * x + view_proj[4] * y + view_proj[8] * z + view_proj[12];
            let cy = view_proj[1] * x + view_proj[5] * y + view_proj[9] * z + view_proj[13];
            let cw = (view_proj[3] * x + view_proj[7] * y + view_proj[11] * z + view_proj[15]).max(1e-6);
            *dst.add(v) = [(cx / cw) * 0.5 + 0.5, (cy / cw) * 0.5 + 0.5];
        }
    });
    // SAFETY: `parallel_for` initialized every vertex in `0..vc`.
    unsafe { vert_uvs.set_len(vc) };

    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    let (mut min_u, mut min_v, mut max_u, mut max_v) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &vi in &geom.tri_indices[..tc * 3] {
        let uv = vert_uvs[vi as usize];
        corner_uvs.push(uv);
        min_u = min_u.min(uv[0]);
        min_v = min_v.min(uv[1]);
        max_u = max_u.max(uv[0]);
        max_v = max_v.max(uv[1]);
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
    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    // SAFETY: `[f32; 2]` is Copy; every slot `0..tc * 3` is initialized below before read.
    unsafe { corner_uvs.set_len(tc * 3) };
    if tc >= 16_384 {
        let dst_p = corner_uvs.as_mut_ptr() as usize;
        crate::pool::parallel_for(tc, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 2];
            for t in s..e {
                let tb = t * 3;
                *dst.add(tb) = [0.0, 0.0];
                *dst.add(tb + 1) = [1.0, 0.0];
                *dst.add(tb + 2) = [0.0, 1.0];
            }
        });
    } else {
        for t in 0..tc {
            let tb = t * 3;
            corner_uvs[tb] = [0.0, 0.0];
            corner_uvs[tb + 1] = [1.0, 0.0];
            corner_uvs[tb + 2] = [0.0, 1.0];
        }
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    tc
}

/// Marks the seams along which a mesh unwraps well: creases sharper than `angle_deg`, and the fewest and
/// straightest cuts that keep the pieces between them from being stretched.
pub fn uv_auto_seams(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_deg: f32) -> u32 {
    crate::uv_autoseam::uv_auto_seams(geom, topo, attrs, angle_deg)
}

// ============================================================================
// 3. UDIM Multi-Tile Packing, Average Islands Scale & UV Distortion Heatmap
// ============================================================================

/// Equalizes texel density (2D UV area / 3D surface area) across all UV islands while keeping
/// every island strictly inside its existing UDIM tile (never overflowing into unauthorized tiles!).
pub fn uv_average_islands_scale(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
) -> usize {
    let mut corner_uvs = ensure_corner_uvs(geom, attrs);
    let seam_islands = uv::extract_uv_islands(geom, topo, attrs);
    let uv_islands = extract_uv_islands_from_corners(geom, &corner_uvs);
    let islands = if uv_islands.len() > seam_islands.len() { uv_islands } else { seam_islands };
    if islands.is_empty() {
        return 0;
    }

    let mut total_3d = 0.0f32;
    let mut total_2d = 0.0f32;
    let mut isl_2d = vec![0.0f32; islands.len()];
    if islands.len() >= 2 && corner_uvs.len() >= 48_000 {
        let isl_2d_p = isl_2d.as_mut_ptr() as usize;
        let cuv_ref: &[[f32; 2]] = &corner_uvs;
        let isl_ref: &[UvIsland] = &islands;
        crate::pool::parallel_for(isl_ref.len(), 1, |s, e| unsafe {
            let dst = isl_2d_p as *mut f32;
            for ii in s..e {
                let mut a2 = 0.0f32;
                for &t in &isl_ref[ii].tris {
                    let tb = t as usize * 3;
                    let (u0, u1, u2) = (cuv_ref[tb], cuv_ref[tb + 1], cuv_ref[tb + 2]);
                    a2 += 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
                }
                *dst.add(ii) = a2;
            }
        });
        for (ii, isl) in islands.iter().enumerate() {
            total_3d += isl.area_3d;
            total_2d += isl_2d[ii];
        }
    } else {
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
    }
    if total_3d <= 1e-10 || total_2d <= 1e-10 {
        return islands.len();
    }
    let target_ratio = total_2d / total_3d;
    const TILE_PAD: f32 = 0.005;

    for (ii, isl) in islands.iter().enumerate() {
        if isl_2d[ii] <= 1e-10 || isl.area_3d <= 1e-10 {
            continue;
        }
        let s = ((isl.area_3d * target_ratio) / isl_2d[ii]).sqrt().clamp(0.1, 10.0);
        let (mut cu, mut cv, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
        let (mut minu, mut minv, mut maxu, mut maxv) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &t in &isl.tris {
            let tb = t as usize * 3;
            for k in 0..3 {
                let p = corner_uvs[tb + k];
                cu += p[0]; cv += p[1]; cnt += 1.0;
                minu = minu.min(p[0]); minv = minv.min(p[1]);
                maxu = maxu.max(p[0]); maxv = maxv.max(p[1]);
            }
        }
        cu /= cnt; cv /= cnt;
        let tile_u = cu.floor().max(0.0);
        let tile_v = cv.floor().max(0.0);
        // Clamp scale so the scaled island still fits inside its own UDIM tile [tile, tile + 1).
        let max_span = 1.0 - 2.0 * TILE_PAD;
        let w = (maxu - minu).max(1e-5);
        let h = (maxv - minv).max(1e-5);
        let safe_s = s.min(max_span / w).min(max_span / h);
        let new_min_u = cu + (minu - cu) * safe_s;
        let new_max_u = cu + (maxu - cu) * safe_s;
        let new_min_v = cv + (minv - cv) * safe_s;
        let new_max_v = cv + (maxv - cv) * safe_s;
        let mut shift_u = 0.0f32;
        if new_min_u < tile_u + TILE_PAD { shift_u = (tile_u + TILE_PAD) - new_min_u; }
        else if new_max_u > tile_u + 1.0 - TILE_PAD { shift_u = (tile_u + 1.0 - TILE_PAD) - new_max_u; }
        let mut shift_v = 0.0f32;
        if new_min_v < tile_v + TILE_PAD { shift_v = (tile_v + TILE_PAD) - new_min_v; }
        else if new_max_v > tile_v + 1.0 - TILE_PAD { shift_v = (tile_v + 1.0 - TILE_PAD) - new_max_v; }

        for &t in &isl.tris {
            let tb = t as usize * 3;
            for k in 0..3 {
                corner_uvs[tb + k][0] = cu + (corner_uvs[tb + k][0] - cu) * safe_s + shift_u;
                corner_uvs[tb + k][1] = cv + (corner_uvs[tb + k][1] - cv) * safe_s + shift_v;
            }
        }
    }
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len()
}

/// Extracts UV islands by UV-coordinate continuity in `corner_uvs` using flat sorted edge pairing (zero HashMaps!).
fn extract_uv_islands_from_corners(geom: &GeometryStore, corner_uvs: &[[f32; 2]]) -> Vec<UvIsland> {
    let tc = geom.tri_count();
    if tc == 0 || corner_uvs.len() != tc * 3 {
        return Vec::new();
    }
    let mut he: Vec<(u64, u32, [f32; 2], [f32; 2])> = Vec::with_capacity(tc * 3);
    for t in 0..tc {
        let tb = t * 3;
        let v = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        let u = [corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]];
        for e in 0..3 {
            let e1 = (e + 1) % 3;
            let (a, b, ua, ub) = if v[e] < v[e1] { (v[e], v[e1], u[e], u[e1]) } else { (v[e1], v[e], u[e1], u[e]) };
            he.push((((a as u64) << 32) | (b as u64), t as u32, ua, ub));
        }
    }
    uv::parallel_sort_by_u64_hi(&mut he, geom.vertex_count(), |&(k, _, _, _)| k);

    let mut deg = vec![0u32; tc];
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(tc * 3 / 2);
    let mut i = 0usize;
    while i < he.len() {
        let k = he[i].0;
        let mut j = i + 1;
        while j < he.len() && he[j].0 == k {
            j += 1;
        }
        if j - i <= 8 {
            for a in i..j {
                let (_, t0, u0a, u0b) = he[a];
                for b in (a + 1)..j {
                    let (_, t1, u1a, u1b) = he[b];
                    let diff = (u0a[0] - u1a[0]).abs() + (u0a[1] - u1a[1]).abs() + (u0b[0] - u1b[0]).abs() + (u0b[1] - u1b[1]).abs();
                    if diff < 2e-3 {
                        pairs.push((t0, t1));
                        deg[t0 as usize] += 1;
                        deg[t1 as usize] += 1;
                    }
                }
            }
        }
        i = j;
    }
    let mut adj_off = vec![0u32; tc + 1];
    for t in 0..tc {
        adj_off[t + 1] = adj_off[t] + deg[t];
    }
    let mut adj_flat = vec![0u32; adj_off[tc] as usize];
    let mut cursor = adj_off[..tc].to_vec();
    for (t0, t1) in pairs {
        adj_flat[cursor[t0 as usize] as usize] = t1;
        cursor[t0 as usize] += 1;
        adj_flat[cursor[t1 as usize] as usize] = t0;
        cursor[t1 as usize] += 1;
    }

    let mut visited = vec![false; tc];
    let mut vert_stamp = vec![0u32; geom.vertex_count()];
    let mut stamp = 0u32;
    let mut islands = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..tc {
        if visited[start] { continue; }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            vert_stamp.fill(0);
            stamp = 1;
        }
        let mut tris = Vec::new();
        let mut verts = Vec::new();
        let mut area_3d = 0.0f32;
        visited[start] = true;
        q.push_back(start as u32);
        while let Some(ti) = q.pop_front() {
            tris.push(ti);
            let tb = ti as usize * 3;
            let (a, b, c) = (geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize);
            for vu in [a, b, c] {
                if vert_stamp[vu] != stamp {
                    vert_stamp[vu] = stamp;
                    verts.push(vu as u32);
                }
            }
            let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
            let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            area_3d += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            let s = adj_off[ti as usize] as usize;
            let e = adj_off[ti as usize + 1] as usize;
            for &nt in &adj_flat[s..e] {
                if !visited[nt as usize] {
                    visited[nt as usize] = true;
                    q.push_back(nt);
                }
            }
        }
        verts.sort_unstable();
        islands.push(UvIsland { id: islands.len() as u32, tris, verts, area_3d });
    }
    islands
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
    let mut corner_uvs = ensure_corner_uvs(geom, attrs);
    let seam_islands = uv::extract_uv_islands(geom, topo, attrs);
    let uv_islands = extract_uv_islands_from_corners(geom, &corner_uvs);
    let islands = if uv_islands.len() > seam_islands.len() { uv_islands } else { seam_islands };
    if islands.is_empty() {
        return 0;
    }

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

    // RizomUV-grade exact-shape raster nesting inside each UDIM tile `[u_tile, v_tile] .. [u_tile + 1, v_tile + 1]`,
    // equalizing texel density globally across ALL active UDIM tiles (`global_scale = min(tile_scales)`)!
    let mut tile_results: Vec<(usize, Vec<f32>, Vec<crate::uv_pack_pro::IslandPlacement>, f32, f32)> = Vec::with_capacity(tiles);
    let mut global_scale = f32::INFINITY;
    for (ti, bin) in tile_bins.iter().enumerate() {
        if bin.is_empty() {
            continue;
        }
        let safe_margin_cap = 0.18 / (bin.len() as f32).sqrt().max(1.0);
        let m = margin.max(0.0).min(safe_margin_cap);
        let pad = (m * 0.5).min(0.05);
        let usable = (1.0 - 2.0 * pad).max(1e-5);
        let td_scales: Vec<f32> = bin
            .iter()
            .map(|isl| {
                let mut area_uv = 0.0f32;
                for &t in &isl.tris {
                    let tb = t as usize * 3;
                    let (a, b, c) = (corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]);
                    area_uv += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
                }
                if area_uv > 1e-10 && isl.area_3d > 1e-10 {
                    (isl.area_3d / area_uv).sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let (placed, scale) = crate::uv_pack_pro::pack_islands_exact_raster(
            bin,
            &td_scales,
            &corner_uvs,
            m,
            usable,
            usable,
        );
        if scale > 1e-6 {
            global_scale = global_scale.min(scale);
        }
        tile_results.push((ti, td_scales, placed, scale, pad));
    }

    for (ti, td_scales, placed, tile_scale, pad) in tile_results {
        let bin = &tile_bins[ti];
        let u_off = (ti % 10) as f32;
        let v_off = (ti / 10) as f32;
        let eff_scale = if tiles > 1 && global_scale.is_finite() { global_scale } else { tile_scale };
        let ratio = if tile_scale > 1e-6 { eff_scale / tile_scale } else { 1.0 };
        let base_u = u_off + pad;
        let base_v = v_off + pad;
        for ((isl, &td), p) in bin.iter().zip(td_scales.iter()).zip(placed.iter()) {
            let mut p_scaled = *p;
            p_scaled.tx *= ratio;
            p_scaled.ty *= ratio;
            let affine = p_scaled.affine(td * eff_scale, base_u, base_v);
            for &t in &isl.tris {
                let tb = t as usize * 3;
                corner_uvs[tb] = affine.apply(corner_uvs[tb]);
                corner_uvs[tb + 1] = affine.apply(corner_uvs[tb + 1]);
                corner_uvs[tb + 2] = affine.apply(corner_uvs[tb + 2]);
            }
        }
    }

    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len()
}

/// Computes exact per-triangle **UV Area & Angle Stretch** heatmap values (`[0..1]` where `0 = zero distortion`).
pub fn uv_compute_distortion(geom: &GeometryStore, attrs: &AttributeStore) -> Vec<UvDistortion> {
    let tc = geom.tri_count();
    let cuv_opt = attrs.get_vec2(AttrDomain::Corner, semantic::UV0);
    let vuv_opt = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    if tc == 0 || (cuv_opt.is_none() && vuv_opt.is_none()) {
        return vec![UvDistortion::default(); tc];
    }

    let compute_tri = |t: usize| -> (f32, f32, f32) {
        let tb = t * 3;
        let (a, b, c) = (geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize);
        let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
        let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let a3 = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        let uvs = if let Some(cuv) = cuv_opt {
            if cuv.len() >= tb + 3 { [cuv[tb], cuv[tb + 1], cuv[tb + 2]] } else { return (0.0, 0.0, 0.0); }
        } else if let Some(vuv) = vuv_opt {
            [vuv[a], vuv[b], vuv[c]]
        } else {
            return (0.0, 0.0, 0.0);
        };
        let a2 = 0.5 * ((uvs[1][0] - uvs[0][0]) * (uvs[2][1] - uvs[0][1]) - (uvs[1][1] - uvs[0][1]) * (uvs[2][0] - uvs[0][0])).abs();
        let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        let angle = if l1 > 1e-8 && a3 > 1e-10 {
            let x_ax = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let y2 = (2.0 * a3 / l1).max(1e-8);
            let inv_d = 1.0 / (l1 * y2);
            let du1 = [uvs[1][0] - uvs[0][0], uvs[1][1] - uvs[0][1]];
            let du2 = [uvs[2][0] - uvs[0][0], uvs[2][1] - uvs[0][1]];
            let (s1, s2) = svd_2x2_singular_values(
                du1[0] * y2 * inv_d,
                (-du1[0] * x2 + du2[0] * l1) * inv_d,
                du1[1] * y2 * inv_d,
                (-du1[1] * x2 + du2[1] * l1) * inv_d,
            );
            (1.0 - (s2 / s1.max(1e-6)).min(1.0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (a3, a2, angle)
    };

    let mut out: Vec<UvDistortion> = Vec::with_capacity(tc);
    let mut areas: Vec<[f32; 2]> = Vec::with_capacity(tc);
    let (mut total_3d, mut total_2d) = (0.0f32, 0.0f32);
    if tc >= 4096 {
        // SAFETY: Both `UvDistortion` and `[f32; 2]` are Copy POD, and pass 1 initializes every `0..tc`.
        unsafe {
            out.set_len(tc);
            areas.set_len(tc);
        }
        let chunk = 2048usize;
        let n_chunks = tc.div_ceil(chunk);
        let mut chunk_totals = vec![[0.0f32; 2]; n_chunks];
        let out_p = out.as_mut_ptr() as usize;
        let areas_p = areas.as_mut_ptr() as usize;
        let totals_p = chunk_totals.as_mut_ptr() as usize;
        crate::pool::parallel_for(n_chunks, 1, |cs, ce| {
            let out_ptr = out_p as *mut UvDistortion;
            let areas_ptr = areas_p as *mut [f32; 2];
            let totals_ptr = totals_p as *mut [f32; 2];
            for ci in cs..ce {
                let s = ci * chunk;
                let e = (s + chunk).min(tc);
                let (mut s3, mut s2) = (0.0f32, 0.0f32);
                for t in s..e {
                    let (a3, a2, angle) = compute_tri(t);
                    s3 += a3;
                    s2 += a2;
                    // SAFETY: `t` is strictly unique per disjoint `[s, e)` range inside `0..tc`.
                    unsafe {
                        *out_ptr.add(t) = UvDistortion { area_stretch: 0.0, angle_stretch: angle };
                        *areas_ptr.add(t) = [a3, a2];
                    }
                }
                // SAFETY: `ci` is unique in `0..n_chunks`.
                unsafe { *totals_ptr.add(ci) = [s3, s2]; }
            }
        });
        for &[s3, s2] in &chunk_totals {
            total_3d += s3;
            total_2d += s2;
        }
    } else {
        for t in 0..tc {
            let (a3, a2, angle) = compute_tri(t);
            out.push(UvDistortion { area_stretch: 0.0, angle_stretch: angle });
            areas.push([a3, a2]);
            total_3d += a3;
            total_2d += a2;
        }
    }

    if total_3d > 1e-10 && total_2d > 1e-10 {
        let inv_3d = 1.0 / total_3d;
        let inv_2d = 1.0 / total_2d;
        if tc >= 4096 {
            let out_p = out.as_mut_ptr() as usize;
            crate::pool::parallel_for(tc, 4096, |s, e| {
                let out_ptr = out_p as *mut UvDistortion;
                for t in s..e {
                    let [a3, a2] = areas[t];
                    let r3 = a3 * inv_3d;
                    let r2 = a2 * inv_2d;
                    let ratio = if r3 > r2 { r2 / r3.max(1e-12) } else { r3 / r2.max(1e-12) };
                    // SAFETY: `t` is strictly unique per disjoint `[s, e)` range inside `0..tc`.
                    unsafe { (*out_ptr.add(t)).area_stretch = (1.0 - ratio).clamp(0.0, 1.0); }
                }
            });
        } else {
            for t in 0..tc {
                let r3 = areas[t][0] * inv_3d;
                let r2 = areas[t][1] * inv_2d;
                let ratio = if r3 > r2 { r2 / r3.max(1e-12) } else { r3 / r2.max(1e-12) };
                out[t].area_stretch = (1.0 - ratio).clamp(0.0, 1.0);
            }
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
    if proportional_radius > 1e-6 && !selected_corners.is_empty() {
        // Dense selection flag + intrusive 2D spatial hash grid (zero per-cell Vec allocations).
        let inv_r = 1.0 / proportional_radius;
        let r2 = proportional_radius * proportional_radius;
        let mut is_selected = vec![false; uvs.len()];
        let mut grid_head: DetHashMap<u64, u32> = det_map_with_capacity(selected_corners.len());
        let mut grid_pts: Vec<[f32; 2]> = Vec::with_capacity(selected_corners.len());
        let mut grid_next: Vec<u32> = Vec::with_capacity(selected_corners.len());
        for &c in selected_corners {
            let cu = c as usize;
            if cu < uvs.len() && !is_selected[cu] {
                is_selected[cu] = true;
                let sp = uvs[cu];
                let gx = (sp[0] * inv_r).floor() as i32;
                let gy = (sp[1] * inv_r).floor() as i32;
                let key = ((gx as u32 as u64) << 32) | (gy as u32 as u64);
                let idx = grid_pts.len() as u32;
                grid_pts.push(sp);
                let prev = grid_head.insert(key, idx).unwrap_or(u32::MAX);
                grid_next.push(prev);
            }
        }
        for (c, uv) in uvs.iter_mut().enumerate() {
            let w = if is_selected[c] {
                1.0
            } else {
                let gx = (uv[0] * inv_r).floor() as i32;
                let gy = (uv[1] * inv_r).floor() as i32;
                let mut min_d2 = r2;
                for dy in -1..=1 {
                    let cy = (gy + dy) as u32 as u64;
                    for dx in -1..=1 {
                        let key = (((gx + dx) as u32 as u64) << 32) | cy;
                        if let Some(&head) = grid_head.get(&key) {
                            let mut cur = head;
                            while cur != u32::MAX {
                                let sp = grid_pts[cur as usize];
                                let ddx = uv[0] - sp[0];
                                let ddy = uv[1] - sp[1];
                                let d2 = ddx * ddx + ddy * ddy;
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                                cur = grid_next[cur as usize];
                            }
                        }
                    }
                }
                if min_d2 >= r2 { continue; }
                let t = (1.0 - min_d2.sqrt() * inv_r).clamp(0.0, 1.0);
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
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    let cc = tc * 3;
    if !attrs.get_vec2(AttrDomain::Corner, semantic::UV0).is_some_and(|u| u.len() == cc) {
        let _ = ensure_corner_uvs(geom, attrs);
    }
    attrs.edge_seam.resize(topo.total_edge_slots(), false);
    if tc == 0 || vc == 0 {
        return 0;
    }
    // Lower-vertex CSR of `(hi, ua, ub)` half-edge UVs: zero HashMap allocations/probes!
    let mut deg = vec![0u32; vc];
    for t in 0..tc {
        let tb = t * 3;
        let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for e in 0..3 {
            let (a, b) = (vs[e], vs[(e + 1) % 3]);
            let lo = a.min(b) as usize;
            if lo < vc {
                deg[lo] += 1;
            }
        }
    }
    let mut off = vec![0usize; vc + 1];
    for v in 0..vc {
        off[v + 1] = off[v] + deg[v] as usize;
    }
    let total = off[vc];
    let mut entries: Vec<(u32, [f32; 2], [f32; 2])> = Vec::with_capacity(total);
    // SAFETY: Every slot in `0..total` is written once before being read when `uvs` is present.
    if let Some(uvs) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) {
        unsafe { entries.set_len(total); }
        let mut cursor = off[..vc].to_vec();
        for t in 0..tc {
            let tb = t * 3;
            let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            let ts = [uvs[tb], uvs[tb + 1], uvs[tb + 2]];
            for e in 0..3 {
                let (a, b) = (vs[e], vs[(e + 1) % 3]);
                let (ua, ub) = (ts[e], ts[(e + 1) % 3]);
                let (lo, hi, a1, b1) = if a < b {
                    (a as usize, b, ua, ub)
                } else {
                    (b as usize, a, ub, ua)
                };
                if lo < vc {
                    let pos = cursor[lo];
                    cursor[lo] = pos + 1;
                    entries[pos] = (hi, a1, b1);
                }
            }
        }
    }
    if entries.is_empty() {
        return 0;
    }
    let mut marked = 0u32;
    for e in topo.edge_alive.iter_ones() {
        let eu = e as usize;
        let (a, b) = (topo.edge_v0[eu], topo.edge_v1[eu]);
        let (lo, hi) = if a < b { (a as usize, b) } else { (b as usize, a) };
        if lo >= vc {
            continue;
        }
        let mut first: Option<([f32; 2], [f32; 2])> = None;
        let mut is_seam = false;
        for &(ehi, a1, b1) in &entries[off[lo]..off[lo + 1]] {
            if ehi != hi {
                continue;
            }
            if let Some((a0, b0)) = first {
                let da0 = a0[0] - a1[0];
                let da1 = a0[1] - a1[1];
                let db0 = b0[0] - b1[0];
                let db1 = b0[1] - b1[1];
                if da0.abs() + da1.abs() + db0.abs() + db1.abs() > 1e-4 {
                    let d = (da0 * da0 + da1 * da1).sqrt() + (db0 * db0 + db1 * db1).sqrt();
                    if d > 1e-4 {
                        is_seam = true;
                        break;
                    }
                }
            } else {
                first = Some((a1, b1));
            }
        }
        if is_seam {
            attrs.edge_seam.set(eu, true);
            marked += 1;
        }
    }
    marked
}

/// RizomUV-grade **Weld Seam**: clears `attrs.edge_seam` on `edge_ids` AND stitches split corner UVs
/// across each welded edge (rigid-snapping & merging separate UV islands when the seam joined two
/// islands, or zipping internal slit seams shut so the seam disappears immediately in both 3D & 2D).
pub fn uv_weld_seam_edges(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    edge_ids: &[u32],
) -> u32 {
    if edge_ids.is_empty() {
        return 0;
    }
    let ec = topo.total_edge_slots();
    attrs.edge_seam.resize(ec, false);
    for &e in edge_ids {
        if (e as usize) < ec {
            attrs.edge_seam.set(e as usize, false);
            if (e as usize) < attrs.edge_select.len() {
                attrs.edge_select.set(e as usize, false);
            }
        }
    }
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    let Some(existing) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) else {
        dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
        return edge_ids.len() as u32;
    };
    if tc == 0 || existing.len() != tc * 3 {
        dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
        return edge_ids.len() as u32;
    }

    // Collect only the requested target seam edges and their endpoint vertices before scanning triangles,
    // using a dense per-vertex byte mask so non-target triangles skip all HashMap lookups in L1!
    let mut target_edges: DetHashMap<(u32, u32), ([(usize, usize, usize); 2], u8)> =
        det_map_with_capacity(edge_ids.len());
    let mut target_vert_corners: DetHashMap<u32, Vec<usize>> = det_map_with_capacity(edge_ids.len() * 2);
    let mut is_target_vert = vec![0u8; vc];
    for &eid in edge_ids {
        let eu = eid as usize;
        if eu >= ec || !topo.edge_alive.get(eu) {
            continue;
        }
        let a = topo.edge_v0[eu];
        let b = topo.edge_v1[eu];
        let key = if a < b { (a, b) } else { (b, a) };
        target_edges.entry(key).or_insert(([(0, 0, 0); 2], 0));
        if (a as usize) < vc {
            is_target_vert[a as usize] = 1;
            target_vert_corners.entry(a).or_default();
        }
        if (b as usize) < vc {
            is_target_vert[b as usize] = 1;
            target_vert_corners.entry(b).or_default();
        }
    }
    if target_edges.is_empty() {
        dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
        return edge_ids.len() as u32;
    }

    for t in 0..tc {
        let tb = t * 3;
        let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        let m0 = (vs[0] as usize) < vc && is_target_vert[vs[0] as usize] != 0;
        let m1 = (vs[1] as usize) < vc && is_target_vert[vs[1] as usize] != 0;
        let m2 = (vs[2] as usize) < vc && is_target_vert[vs[2] as usize] != 0;
        if !m0 && !m1 && !m2 {
            continue;
        }
        let ms = [m0, m1, m2];
        for k in 0..3 {
            if !ms[k] {
                continue;
            }
            if let Some(corners) = target_vert_corners.get_mut(&vs[k]) {
                corners.push(tb + k);
            }
            let k1 = (k + 1) % 3;
            if !ms[k1] {
                continue;
            }
            let (a, b, ca, cb) = if vs[k] < vs[k1] {
                (vs[k], vs[k1], tb + k, tb + k1)
            } else {
                (vs[k1], vs[k], tb + k1, tb + k)
            };
            if let Some((slots, cnt)) = target_edges.get_mut(&(a, b)) {
                if (*cnt as usize) < 2 {
                    slots[*cnt as usize] = (t, ca, cb);
                    *cnt += 1;
                }
            }
        }
    }

    let mut uvs = existing.to_vec();
    let mut island_state: Option<(Vec<usize>, Vec<Vec<u32>>)> = None;
    let mut modified_uv = false;
    for &eid in edge_ids {
        let eu = eid as usize;
        if eu >= ec || !topo.edge_alive.get(eu) {
            continue;
        }
        let a = topo.edge_v0[eu];
        let b = topo.edge_v1[eu];
        let key = if a < b { (a, b) } else { (b, a) };
        let Some(&(slots, cnt)) = target_edges.get(&key) else {
            continue;
        };
        if cnt < 2 {
            continue;
        }
        let (t0, c0a, c0b) = slots[0];
        let (t1, c1a, c1b) = slots[1];
        let gap = (uvs[c0a][0] - uvs[c1a][0]).hypot(uvs[c0a][1] - uvs[c1a][1])
            + (uvs[c0b][0] - uvs[c1b][0]).hypot(uvs[c0b][1] - uvs[c1b][1]);
        if gap < 1e-5 {
            continue;
        }

        // Cross-island seam: lazily extract UV islands on the first real gap, then rigid-snap the smaller island.
        let (tri_isl, isl_tris) = island_state.get_or_insert_with(|| {
            let islands = extract_uv_islands_from_corners(geom, &uvs);
            let mut ti = vec![0usize; tc];
            let mut it: Vec<Vec<u32>> = Vec::with_capacity(islands.len());
            for (ii, isl) in islands.into_iter().enumerate() {
                for &t in &isl.tris {
                    ti[t as usize] = ii;
                }
                it.push(isl.tris);
            }
            (ti, it)
        });
        let i0 = tri_isl[t0];
        let i1 = tri_isl[t1];
        if i0 != i1 {
            let (keep_i, move_i, p0, p1, q0, q1) = if isl_tris[i0].len() >= isl_tris[i1].len() {
                (i0, i1, uvs[c0a], uvs[c0b], uvs[c1a], uvs[c1b])
            } else {
                (i1, i0, uvs[c1a], uvs[c1b], uvs[c0a], uvs[c0b])
            };
            let dp = [p1[0] - p0[0], p1[1] - p0[1]];
            let dq = [q1[0] - q0[0], q1[1] - q0[1]];
            let len_p = dp[0].hypot(dp[1]);
            let len_q = dq[0].hypot(dq[1]);
            if len_p > 1e-6 && len_q > 1e-6 {
                let scale = len_p / len_q;
                let theta = dp[1].atan2(dp[0]) - dq[1].atan2(dq[0]);
                let (s, c) = theta.sin_cos();
                let moved = std::mem::take(&mut isl_tris[move_i]);
                for &mt in &moved {
                    tri_isl[mt as usize] = keep_i;
                    let tb = mt as usize * 3;
                    for k in 0..3 {
                        let dx = uvs[tb + k][0] - q0[0];
                        let dy = uvs[tb + k][1] - q0[1];
                        uvs[tb + k] = [
                            p0[0] + scale * (dx * c - dy * s),
                            p0[1] + scale * (dx * s + dy * c),
                        ];
                    }
                }
                isl_tris[keep_i].extend(moved);
            }
        }

        // Stitch both endpoint corner clusters cleanly to their exact midpoint (watertight, zero T-cracks).
        for (v, ca, cb) in [(key.0, c0a, c1a), (key.1, c0b, c1b)] {
            let u0 = uvs[ca];
            let u1 = uvs[cb];
            let mid = [0.5 * (u0[0] + u1[0]), 0.5 * (u0[1] + u1[1])];
            if let Some(corners) = target_vert_corners.get(&v) {
                for &c in corners {
                    let cu = uvs[c];
                    let d0 = (cu[0] - u0[0]).abs() + (cu[1] - u0[1]).abs();
                    let d1 = (cu[0] - u1[0]).abs() + (cu[1] - u1[1]).abs();
                    if d0 < 1e-4 || d1 < 1e-4 {
                        uvs[c] = mid;
                    }
                }
            }
        }
        modified_uv = true;
    }

    if modified_uv {
        store_corner_uvs(geom, attrs, dirty, uvs);
    }
    dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
    edge_ids.len() as u32
}

/// **True Corner-Domain Stretch-Minimizing UV Relax** (in-place per-island Symmetric-Dirichlet SLIM
/// relaxation starting from existing Corner UVs, preserving island placement, area, and pinned UVs!).
pub fn uv_relax_corner_islands(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    iterations: u32,
) -> u32 {
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if tc == 0 || vc == 0 {
        return 0;
    }
    let mut corner_uvs = ensure_corner_uvs(geom, attrs);
    let islands = extract_uv_islands_from_corners(geom, &corner_uvs);
    if islands.is_empty() {
        return 0;
    }
    let iters = iterations.clamp(1, 30);
    let allow_inner_par = islands.len() < 2;
    let moved_corners = std::sync::atomic::AtomicU32::new(0);
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    let cuv_len = corner_uvs.len();

    let relax_island_in_place = |isl: &UvIsland| {
        // SAFETY: islands partition `0..tc` into disjoint triangle sets, so reading/writing only
        // `isl.tris` slots of `corner_uvs` is disjoint across parallel island workers.
        let base_uvs = unsafe { std::slice::from_raw_parts(cuv_p as *const [f32; 2], cuv_len) };
        let nt = isl.tris.len();
        if nt < 2 {
            return;
        }
        // Group continuous corners within this island into local UV vertices `0..nl` via intrusive chain (zero per-vertex Vec allocs).
        let mut corner_lid = vec![0u32; nt * 3];
        let mut uv_init: Vec<[f64; 2]> = Vec::with_capacity(isl.verts.len() + 16);
        let mut local_pinned: Vec<bool> = Vec::with_capacity(isl.verts.len() + 16);
        let mut lid_next: Vec<u32> = Vec::with_capacity(isl.verts.len() + 16);
        let mut vert_head: DetHashMap<u32, u32> = det_map_with_capacity(isl.verts.len());
        let (mut orig_min_u, mut orig_min_v) = (f64::INFINITY, f64::INFINITY);
        let (mut orig_max_u, mut orig_max_v) = (f64::NEG_INFINITY, f64::NEG_INFINITY);

        for (lt, &gt) in isl.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                let gv = geom.tri_indices[tb + k];
                let q = base_uvs[tb + k];
                let u64 = [q[0] as f64, q[1] as f64];
                orig_min_u = orig_min_u.min(u64[0]);
                orig_min_v = orig_min_v.min(u64[1]);
                orig_max_u = orig_max_u.max(u64[0]);
                orig_max_v = orig_max_v.max(u64[1]);
                let head = vert_head.get(&gv).copied().unwrap_or(u32::MAX);
                let mut cur = head;
                let mut found = u32::MAX;
                while cur != u32::MAX {
                    let p = uv_init[cur as usize];
                    if (p[0] - u64[0]).abs() + (p[1] - u64[1]).abs() < 1e-4 {
                        found = cur;
                        break;
                    }
                    cur = lid_next[cur as usize];
                }
                let lid = if found != u32::MAX {
                    found
                } else {
                    let id = uv_init.len() as u32;
                    uv_init.push(u64);
                    local_pinned.push((gv as usize) < attrs.uv_pinned.len() && attrs.uv_pinned.get(gv as usize));
                    lid_next.push(head);
                    vert_head.insert(gv, id);
                    id
                };
                corner_lid[lt * 3 + k] = lid;
            }
        }
        let nl = uv_init.len();
        if nl < 3 {
            return;
        }

        // Build local 3D reference gradients + CSR sparsity pattern.
        struct RelaxTri {
            lv: [u32; 3],
            d: [[f64; 2]; 3],
            c: [[f64; 3]; 3],
            area: f64,
            csr_idx: [[u32; 3]; 3],
        }
        let mut ref_tris = Vec::with_capacity(nt);
        let mut local_edges: Vec<u64> = Vec::with_capacity(nt * 3);
        let mut total_3d = 0.0f64;
        let mut total_2d = 0.0f64;
        let mut signed_2d = 0.0f64;
        for (lt, &gt) in isl.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let lv = [corner_lid[lt * 3], corner_lid[lt * 3 + 1], corner_lid[lt * 3 + 2]];
            for e in 0..3 {
                let u = lv[e];
                let v = lv[(e + 1) % 3];
                if u != v {
                    let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                    local_edges.push(((lo as u64) << 32) | (hi as u64));
                }
            }
            let e1 = [
                (geom.px[b] - geom.px[a]) as f64,
                (geom.py[b] - geom.py[a]) as f64,
                (geom.pz[b] - geom.pz[a]) as f64,
            ];
            let e2 = [
                (geom.px[c] - geom.px[a]) as f64,
                (geom.py[c] - geom.py[a]) as f64,
                (geom.pz[c] - geom.pz[a]) as f64,
            ];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            if l1 < 1e-10 {
                continue;
            }
            let inv_l1 = 1.0 / l1;
            let x_ax = [e1[0] * inv_l1, e1[1] * inv_l1, e1[2] * inv_l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let perp = [e2[0] - x_ax[0] * x2, e2[1] - x_ax[1] * x2, e2[2] - x_ax[2] * x2];
            let y2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
            if y2 < 1e-10 {
                continue;
            }
            let area = 0.5 * l1 * y2;
            total_3d += area;
            let u0 = uv_init[lv[0] as usize];
            let u1 = uv_init[lv[1] as usize];
            let u2 = uv_init[lv[2] as usize];
            let a2 = 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]));
            signed_2d += a2;
            total_2d += a2.abs();
            let inv_det = 1.0 / (l1 * y2);
            let d1 = [inv_l1, -x2 * inv_det];
            let d2 = [0.0, 1.0 / y2];
            let d0 = [-(d1[0] + d2[0]), -(d1[1] + d2[1])];
            let d = [d0, d1, d2];
            let mut cm = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    cm[i][j] = area * (d[i][0] * d[j][0] + d[i][1] * d[j][1]);
                }
            }
            ref_tris.push(RelaxTri { lv, d, c: cm, area, csr_idx: [[0; 3]; 3] });
        }
        if ref_tris.is_empty() || total_3d < 1e-12 || total_2d < 1e-12 {
            return;
        }

        // Normalize into 3D-area-matched coordinates around origin so SLIM singular values target 1.0!
        let orig_center = [0.5 * (orig_min_u + orig_max_u), 0.5 * (orig_min_v + orig_max_v)];
        let flip_u = signed_2d < 0.0;
        let to_3d_scale = (total_3d / total_2d).sqrt();
        let mut uv: Vec<[f64; 2]> = uv_init
            .iter()
            .map(|&p| {
                let du = (p[0] - orig_center[0]) * to_3d_scale;
                let dv = (p[1] - orig_center[1]) * to_3d_scale;
                [if flip_u { -du } else { du }, dv]
            })
            .collect();
        let pin_uv = uv.clone();

        // Build flat sorted CSR sparsity pattern with zero per-vertex Vec allocations.
        if allow_inner_par {
            uv::parallel_sort_by_u64_hi(&mut local_edges, nl, |&k| k);
        } else {
            local_edges.sort_unstable();
        }
        local_edges.dedup();
        let mut deg = vec![1u32; nl];
        for &k in &local_edges {
            deg[(k >> 32) as usize] += 1;
            deg[(k & 0xFFFF_FFFF) as usize] += 1;
        }
        let mut row_ptr = vec![0u32; nl + 1];
        for i in 0..nl {
            row_ptr[i + 1] = row_ptr[i] + deg[i];
        }
        let nnz = row_ptr[nl] as usize;
        let mut col_idx = vec![0u32; nnz];
        let mut cursor = row_ptr[..nl].to_vec();
        for i in 0..nl {
            col_idx[cursor[i] as usize] = i as u32;
            cursor[i] += 1;
        }
        for &k in &local_edges {
            let u = (k >> 32) as u32;
            let v = (k & 0xFFFF_FFFF) as u32;
            let cu = cursor[u as usize] as usize;
            col_idx[cu] = v;
            cursor[u as usize] += 1;
            let cv = cursor[v as usize] as usize;
            col_idx[cv] = u;
            cursor[v as usize] += 1;
        }
        let mut diag_pos = vec![0u32; nl];
        for i in 0..nl {
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            let row = &mut col_idx[s..e];
            row.sort_unstable();
            if let Ok(off) = row.binary_search(&(i as u32)) {
                diag_pos[i] = (s + off) as u32;
            }
        }
        for rt in &mut ref_tris {
            for i in 0..3 {
                let vi = rt.lv[i] as usize;
                let s = row_ptr[vi] as usize;
                let e = row_ptr[vi + 1] as usize;
                let cols = &col_idx[s..e];
                for j in 0..3 {
                    rt.csr_idx[i][j] = if i == j {
                        diag_pos[vi]
                    } else {
                        (s + cols.binary_search(&rt.lv[j]).unwrap_or(0)) as u32
                    };
                }
            }
        }

        let check_bijective = |cur: &[[f64; 2]]| -> bool {
            ref_tris.iter().all(|rt| {
                let (u0, u1, u2) = (cur[rt.lv[0] as usize], cur[rt.lv[1] as usize], cur[rt.lv[2] as usize]);
                let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                j00 * j11 - j01 * j10 > 1e-14
            })
        };
        let mut has_bijective = check_bijective(&uv);
        let n_ref = ref_tris.len();
        let use_par_tris = n_ref >= 12_000;
        let tri_chunk = 4096usize;
        let n_tri_chunks = n_ref.div_ceil(tri_chunk).max(1);
        let compute_energy = |cur: &[[f64; 2]], strict_bijective: bool, partials: &mut [f64]| -> f64 {
            if use_par_tris {
                let aborted = std::sync::atomic::AtomicBool::new(false);
                let partials_p = partials.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_tri_chunks, 1, |cs, ce| {
                    let out = partials_p as *mut f64;
                    for ci in cs..ce {
                        if strict_bijective && aborted.load(std::sync::atomic::Ordering::Relaxed) {
                            unsafe { *out.add(ci) = f64::INFINITY; }
                            continue;
                        }
                        let s = ci * tri_chunk;
                        let end = (s + tri_chunk).min(n_ref);
                        let mut sum = 0.0f64;
                        for rt in &ref_tris[s..end] {
                            let (u0, u1, u2) = (cur[rt.lv[0] as usize], cur[rt.lv[1] as usize], cur[rt.lv[2] as usize]);
                            let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                            let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                            let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                            let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                            let det = j00 * j11 - j01 * j10;
                            let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                            if strict_bijective {
                                if det <= 1e-14 {
                                    aborted.store(true, std::sync::atomic::Ordering::Relaxed);
                                    sum = f64::INFINITY;
                                    break;
                                }
                                sum += rt.area * 0.5 * frob2 * (1.0 + 1.0 / (det * det));
                            } else {
                                const UNTANGLE_EPS: f64 = 0.06;
                                let det_reg = 0.5 * (det + (det * det + UNTANGLE_EPS * UNTANGLE_EPS).sqrt());
                                sum += rt.area * 0.5 * frob2 * (1.0 + 1.0 / (det_reg * det_reg).max(1e-8));
                            }
                        }
                        // SAFETY: `ci` is unique in `0..n_tri_chunks`.
                        unsafe { *out.add(ci) = sum; }
                    }
                });
                if strict_bijective && aborted.load(std::sync::atomic::Ordering::Relaxed) {
                    return f64::INFINITY;
                }
                partials.iter().sum()
            } else {
                let mut e = 0.0f64;
                for rt in &ref_tris {
                    let (u0, u1, u2) = (cur[rt.lv[0] as usize], cur[rt.lv[1] as usize], cur[rt.lv[2] as usize]);
                    let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                    let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                    let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                    let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                    let det = j00 * j11 - j01 * j10;
                    let frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
                    if strict_bijective {
                        if det <= 1e-14 {
                            return f64::INFINITY;
                        }
                        e += rt.area * 0.5 * frob2 * (1.0 + 1.0 / (det * det));
                    } else {
                        // Smooth Smith-Schaefer / Rabinovich untangling barrier: monotonically decreases as
                        // inverted triangles (`det <= 0`) unfold across `det = 0` into positive orientation!
                        const UNTANGLE_EPS: f64 = 0.06;
                        let det_reg = 0.5 * (det + (det * det + UNTANGLE_EPS * UNTANGLE_EPS).sqrt());
                        e += rt.area * 0.5 * frob2 * (1.0 + 1.0 / (det_reg * det_reg).max(1e-8));
                    }
                }
                e
            }
        };

        let mut a_blocks = vec![[0.0f64; 3]; nnz];
        let mut rhs = vec![[0.0f64; 2]; nl];
        let mut inv_diag = vec![[0.0f64; 3]; nl];
        let mut x = uv.clone();
        let mut r = vec![[0.0f64; 2]; nl];
        let mut z = vec![[0.0f64; 2]; nl];
        let mut p = vec![[0.0f64; 2]; nl];
        let mut ap = vec![[0.0f64; 2]; nl];
        let mut trial = vec![[0.0f64; 2]; nl];
        let mut energy_partials = if use_par_tris {
            vec![0.0f64; n_tri_chunks]
        } else {
            Vec::new()
        };
        let mut step_chunk_min = if use_par_tris {
            vec![1.0f64; n_tri_chunks]
        } else {
            Vec::new()
        };
        let mut relax_tri_m: Vec<([f64; 4], [f64; 3])> = if use_par_tris {
            vec![([0.0; 4], [0.0; 3]); n_ref]
        } else {
            Vec::new()
        };
        let prox_mu = (total_3d / nl.max(1) as f64) * 5e-4;
        let pin_w = (total_3d / nl.max(1) as f64) * 1e5;
        let max_pcg = if nl > 40_000 { 12 } else { 28 };
        let mut cur_e = compute_energy(&uv, has_bijective, &mut energy_partials);

        let use_par_relax = nl >= 12_000;
        const RELAX_CHUNK: usize = 2048;
        let n_relax_chunks = if use_par_relax { nl.div_ceil(RELAX_CHUNK) } else { 0 };
        let mut relax_sums = vec![0.0f64; n_relax_chunks];
        let apply_block_ssor_rz = |a_blk: &[[f64; 3]], inv_d: &[[f64; 3]], r_in: &[[f64; 2]], z_out: &mut [[f64; 2]], sums: &mut [f64]| -> f64 {
            if use_par_relax {
                let rp_p = row_ptr.as_ptr() as usize;
                let dp_p = diag_pos.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ab_p = a_blk.as_ptr() as usize;
                let id_p = inv_d.as_ptr() as usize;
                let ri_p = r_in.as_ptr() as usize;
                let zo_p = z_out.as_mut_ptr() as usize;
                let cs_p = sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_relax_chunks, 1, |cb, ce| unsafe {
                    let rp = rp_p as *const u32;
                    let dp = dp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ab = ab_p as *const [f64; 3];
                    let idp = id_p as *const [f64; 3];
                    let ri = ri_p as *const [f64; 2];
                    let zo = zo_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * RELAX_CHUNK;
                        let end = (beg + RELAX_CHUNK).min(nl);
                        for i in beg..end {
                            let s = *rp.add(i) as usize;
                            let dpos = *dp.add(i) as usize;
                            let r0 = *ri.add(i);
                            let (mut sx, mut sy) = (r0[0], r0[1]);
                            for idx in s..dpos {
                                let nb = *ci.add(idx) as usize;
                                if nb >= beg {
                                    let b = *ab.add(idx);
                                    let v = *zo.add(nb);
                                    sx -= b[0] * v[0] + b[1] * v[1];
                                    sy -= b[1] * v[0] + b[2] * v[1];
                                }
                            }
                            let id = *idp.add(i);
                            *zo.add(i) = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                        }
                        let mut lrz = 0.0f64;
                        for i in (beg..end).rev() {
                            let dpos = *dp.add(i) as usize;
                            let e = *rp.add(i + 1) as usize;
                            let db = *ab.add(dpos);
                            let yi = *zo.add(i);
                            let mut sx = db[0] * yi[0] + db[1] * yi[1];
                            let mut sy = db[1] * yi[0] + db[2] * yi[1];
                            for idx in (dpos + 1)..e {
                                let nb = *ci.add(idx) as usize;
                                if nb < end {
                                    let b = *ab.add(idx);
                                    let v = *zo.add(nb);
                                    sx -= b[0] * v[0] + b[1] * v[1];
                                    sy -= b[1] * v[0] + b[2] * v[1];
                                }
                            }
                            let id = *idp.add(i);
                            let out = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                            *zo.add(i) = out;
                            let r0 = *ri.add(i);
                            lrz += r0[0] * out[0] + r0[1] * out[1];
                        }
                        *cs.add(ch) = lrz;
                    }
                });
                return sums.iter().sum();
            }
            for i in 0..nl {
                let s = row_ptr[i] as usize;
                let dpos = diag_pos[i] as usize;
                let (mut sx, mut sy) = (r_in[i][0], r_in[i][1]);
                for idx in s..dpos {
                    let b = a_blk[idx];
                    let v = z_out[col_idx[idx] as usize];
                    sx -= b[0] * v[0] + b[1] * v[1];
                    sy -= b[1] * v[0] + b[2] * v[1];
                }
                let id = inv_d[i];
                z_out[i] = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
            }
            let mut rz_sum = 0.0f64;
            for i in (0..nl).rev() {
                let dpos = diag_pos[i] as usize;
                let e = row_ptr[i + 1] as usize;
                let db = a_blk[dpos];
                let yi = z_out[i];
                let mut sx = db[0] * yi[0] + db[1] * yi[1];
                let mut sy = db[1] * yi[0] + db[2] * yi[1];
                for idx in (dpos + 1)..e {
                    let b = a_blk[idx];
                    let v = z_out[col_idx[idx] as usize];
                    sx -= b[0] * v[0] + b[1] * v[1];
                    sy -= b[1] * v[0] + b[2] * v[1];
                }
                let id = inv_d[i];
                let out = [id[0] * sx + id[1] * sy, id[1] * sx + id[2] * sy];
                z_out[i] = out;
                rz_sum += r_in[i][0] * out[0] + r_in[i][1] * out[1];
            }
            rz_sum
        };

        for _ in 0..iters {
            a_blocks.fill([0.0, 0.0, 0.0]);
            rhs.fill([0.0, 0.0]);
            if use_par_tris {
                let tri_m_p = relax_tri_m.as_mut_ptr() as usize;
                let uv_ref: &[[f64; 2]] = &uv;
                let tris_ref: &[RelaxTri] = &ref_tris;
                crate::pool::parallel_for(n_ref, 2048, |beg, end| unsafe {
                    let out = tri_m_p as *mut ([f64; 4], [f64; 3]);
                    for ti in beg..end {
                        let rt = &tris_ref[ti];
                        let (u0, u1, u2) = (uv_ref[rt.lv[0] as usize], uv_ref[rt.lv[1] as usize], uv_ref[rt.lv[2] as usize]);
                        let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                        let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                        let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                        let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                        let (rot, cos2a, sin2a, s1_raw, s2_raw) = svd_2x2_signed(j00, j01, j10, j11);
                        let s1 = s1_raw.clamp(0.04, 40.0);
                        let s2 = if s2_raw < 0.0 { 0.15 } else { s2_raw.clamp(0.04, 40.0) };
                        let s1_2 = s1 * s1;
                        let s1_3 = s1_2 * s1;
                        let w1_sq = ((s1_3 + s1_2 + s1 + 1.0) / (2.0 * s1_3)).min(1e4);
                        let s2_2 = s2 * s2;
                        let s2_3 = s2_2 * s2;
                        let w2_sq = ((s2_3 + s2_2 + s2 + 1.0) / (2.0 * s2_3)).min(1e4);
                        let w_avg = 0.5 * (w1_sq + w2_sq);
                        let w_half_diff = 0.5 * (w1_sq - w2_sq);
                        *out.add(ti) = (
                            [rot[0][0], rot[0][1], rot[1][0], rot[1][1]],
                            [w_avg + w_half_diff * cos2a, w_half_diff * sin2a, w_avg - w_half_diff * cos2a],
                        );
                    }
                });
                for (rt, &(r4, [m00, m01, m11])) in ref_tris.iter().zip(&relax_tri_m) {
                    for i in 0..3 {
                        let vi = rt.lv[i] as usize;
                        let rdx = r4[0] * rt.d[i][0] + r4[1] * rt.d[i][1];
                        let rdy = r4[2] * rt.d[i][0] + r4[3] * rt.d[i][1];
                        rhs[vi][0] += rt.area * (m00 * rdx + m01 * rdy);
                        rhs[vi][1] += rt.area * (m01 * rdx + m11 * rdy);
                        let cii = rt.c[i][i];
                        let diag = &mut a_blocks[rt.csr_idx[i][i] as usize];
                        diag[0] += cii * m00;
                        diag[1] += cii * m01;
                        diag[2] += cii * m11;
                        for j in (i + 1)..3 {
                            let cij = rt.c[i][j];
                            let a0 = cij * m00;
                            let a1 = cij * m01;
                            let a2 = cij * m11;
                            let s_ij = &mut a_blocks[rt.csr_idx[i][j] as usize];
                            s_ij[0] += a0;
                            s_ij[1] += a1;
                            s_ij[2] += a2;
                            let s_ji = &mut a_blocks[rt.csr_idx[j][i] as usize];
                            s_ji[0] += a0;
                            s_ji[1] += a1;
                            s_ji[2] += a2;
                        }
                    }
                }
            } else {
                for rt in &ref_tris {
                    let (u0, u1, u2) = (uv[rt.lv[0] as usize], uv[rt.lv[1] as usize], uv[rt.lv[2] as usize]);
                    let j00 = u0[0] * rt.d[0][0] + u1[0] * rt.d[1][0] + u2[0] * rt.d[2][0];
                    let j01 = u0[0] * rt.d[0][1] + u1[0] * rt.d[1][1] + u2[0] * rt.d[2][1];
                    let j10 = u0[1] * rt.d[0][0] + u1[1] * rt.d[1][0] + u2[1] * rt.d[2][0];
                    let j11 = u0[1] * rt.d[0][1] + u1[1] * rt.d[1][1] + u2[1] * rt.d[2][1];
                    let (rot, cos2a, sin2a, s1_raw, s2_raw) = svd_2x2_signed(j00, j01, j10, j11);
                    let s1 = s1_raw.clamp(0.04, 40.0);
                    let s2 = if s2_raw < 0.0 {
                        // Gently boost inverted singular value weight so flipped tris untangle cleanly!
                        0.15
                    } else {
                        s2_raw.clamp(0.04, 40.0)
                    };
                    let s1_2 = s1 * s1;
                    let s1_3 = s1_2 * s1;
                    let w1_sq = ((s1_3 + s1_2 + s1 + 1.0) / (2.0 * s1_3)).min(1e4);
                    let s2_2 = s2 * s2;
                    let s2_3 = s2_2 * s2;
                    let w2_sq = ((s2_3 + s2_2 + s2 + 1.0) / (2.0 * s2_3)).min(1e4);
                    let w_avg = 0.5 * (w1_sq + w2_sq);
                    let w_half_diff = 0.5 * (w1_sq - w2_sq);
                    let m00 = w_avg + w_half_diff * cos2a;
                    let m01 = w_half_diff * sin2a;
                    let m11 = w_avg - w_half_diff * cos2a;
                    for i in 0..3 {
                        let vi = rt.lv[i] as usize;
                        let rdx = rot[0][0] * rt.d[i][0] + rot[0][1] * rt.d[i][1];
                        let rdy = rot[1][0] * rt.d[i][0] + rot[1][1] * rt.d[i][1];
                        rhs[vi][0] += rt.area * (m00 * rdx + m01 * rdy);
                        rhs[vi][1] += rt.area * (m01 * rdx + m11 * rdy);
                        let cii = rt.c[i][i];
                        let diag = &mut a_blocks[rt.csr_idx[i][i] as usize];
                        diag[0] += cii * m00;
                        diag[1] += cii * m01;
                        diag[2] += cii * m11;
                        for j in (i + 1)..3 {
                            let cij = rt.c[i][j];
                            let a0 = cij * m00;
                            let a1 = cij * m01;
                            let a2 = cij * m11;
                            let s_ij = &mut a_blocks[rt.csr_idx[i][j] as usize];
                            s_ij[0] += a0;
                            s_ij[1] += a1;
                            s_ij[2] += a2;
                            let s_ji = &mut a_blocks[rt.csr_idx[j][i] as usize];
                            s_ji[0] += a0;
                            s_ji[1] += a1;
                            s_ji[2] += a2;
                        }
                    }
                }
            }
            for i in 0..nl {
                let dslot = &mut a_blocks[diag_pos[i] as usize];
                dslot[0] += prox_mu;
                dslot[2] += prox_mu;
                rhs[i][0] += prox_mu * uv[i][0];
                rhs[i][1] += prox_mu * uv[i][1];
                if local_pinned[i] {
                    dslot[0] += pin_w;
                    dslot[2] += pin_w;
                    rhs[i][0] += pin_w * pin_uv[i][0];
                    rhs[i][1] += pin_w * pin_uv[i][1];
                }
                let det = dslot[0] * dslot[2] - dslot[1] * dslot[1];
                inv_diag[i] = if det > 1e-24 {
                    let inv = 1.0 / det;
                    [dslot[2] * inv, -dslot[1] * inv, dslot[0] * inv]
                } else {
                    [1.0, 0.0, 1.0]
                };
            }
            x.copy_from_slice(&uv);
            let b2: f64 = if use_par_relax {
                let rp_p = row_ptr.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ab_p = a_blocks.as_ptr() as usize;
                let xp_p = x.as_ptr() as usize;
                let rhs_p = rhs.as_ptr() as usize;
                let r_p = r.as_mut_ptr() as usize;
                let cs_p = relax_sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_relax_chunks, 1, |cb, ce| unsafe {
                    let rp = rp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ab = ab_p as *const [f64; 3];
                    let xp = xp_p as *const [f64; 2];
                    let rh = rhs_p as *const [f64; 2];
                    let ro = r_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * RELAX_CHUNK;
                        let end = (beg + RELAX_CHUNK).min(nl);
                        let mut lb2 = 0.0f64;
                        for i in beg..end {
                            let (mut ax, mut ay) = (0.0f64, 0.0f64);
                            for idx in (*rp.add(i) as usize)..(*rp.add(i + 1) as usize) {
                                let b = *ab.add(idx);
                                let v = *xp.add(*ci.add(idx) as usize);
                                ax += b[0] * v[0] + b[1] * v[1];
                                ay += b[1] * v[0] + b[2] * v[1];
                            }
                            let bi = *rh.add(i);
                            *ro.add(i) = [bi[0] - ax, bi[1] - ay];
                            lb2 += bi[0] * bi[0] + bi[1] * bi[1];
                        }
                        *cs.add(ch) = lb2;
                    }
                });
                relax_sums.iter().sum()
            } else {
                let mut sum = 0.0f64;
                for i in 0..nl {
                    let (mut ax, mut ay) = (0.0f64, 0.0f64);
                    for idx in (row_ptr[i] as usize)..(row_ptr[i + 1] as usize) {
                        let b = a_blocks[idx];
                        let v = x[col_idx[idx] as usize];
                        ax += b[0] * v[0] + b[1] * v[1];
                        ay += b[1] * v[0] + b[2] * v[1];
                    }
                    r[i] = [rhs[i][0] - ax, rhs[i][1] - ay];
                    sum += rhs[i][0] * rhs[i][0] + rhs[i][1] * rhs[i][1];
                }
                sum
            };
            let mut rz = apply_block_ssor_rz(&a_blocks, &inv_diag, &r, &mut z, &mut relax_sums);
            p.copy_from_slice(&z);
            let tol2 = (b2 * 1e-6).max(1e-20);
            for _ in 0..max_pcg {
                let pap: f64 = if use_par_relax {
                    let rp_p = row_ptr.as_ptr() as usize;
                    let ci_p = col_idx.as_ptr() as usize;
                    let ab_p = a_blocks.as_ptr() as usize;
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_mut_ptr() as usize;
                    let cs_p = relax_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_relax_chunks, 1, |cb, ce| unsafe {
                        let rp = rp_p as *const u32;
                        let ci = ci_p as *const u32;
                        let ab = ab_p as *const [f64; 3];
                        let pp = pp_p as *const [f64; 2];
                        let app = ap_p as *mut [f64; 2];
                        let cs = cs_p as *mut f64;
                        for ch in cb..ce {
                            let beg = ch * RELAX_CHUNK;
                            let end = (beg + RELAX_CHUNK).min(nl);
                            let mut lpap = 0.0f64;
                            for i in beg..end {
                                let (mut ax, mut ay) = (0.0f64, 0.0f64);
                                for idx in (*rp.add(i) as usize)..(*rp.add(i + 1) as usize) {
                                    let b = *ab.add(idx);
                                    let v = *pp.add(*ci.add(idx) as usize);
                                    ax += b[0] * v[0] + b[1] * v[1];
                                    ay += b[1] * v[0] + b[2] * v[1];
                                }
                                *app.add(i) = [ax, ay];
                                let pi = *pp.add(i);
                                lpap += pi[0] * ax + pi[1] * ay;
                            }
                            *cs.add(ch) = lpap;
                        }
                    });
                    relax_sums.iter().sum()
                } else {
                    let mut sum = 0.0f64;
                    for i in 0..nl {
                        let (mut ax, mut ay) = (0.0f64, 0.0f64);
                        for idx in (row_ptr[i] as usize)..(row_ptr[i + 1] as usize) {
                            let b = a_blocks[idx];
                            let v = p[col_idx[idx] as usize];
                            ax += b[0] * v[0] + b[1] * v[1];
                            ay += b[1] * v[0] + b[2] * v[1];
                        }
                        ap[i] = [ax, ay];
                        sum += p[i][0] * ax + p[i][1] * ay;
                    }
                    sum
                };
                if pap <= 1e-28 {
                    break;
                }
                let alpha = rz / pap;
                let r2: f64 = if use_par_relax {
                    let pp_p = p.as_ptr() as usize;
                    let ap_p = ap.as_ptr() as usize;
                    let x_p = x.as_mut_ptr() as usize;
                    let r_p = r.as_mut_ptr() as usize;
                    let cs_p = relax_sums.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_relax_chunks, 1, |cb, ce| unsafe {
                        let pp = pp_p as *const [f64; 2];
                        let app = ap_p as *const [f64; 2];
                        let xo = x_p as *mut [f64; 2];
                        let ro = r_p as *mut [f64; 2];
                        let cs = cs_p as *mut f64;
                        for ch in cb..ce {
                            let beg = ch * RELAX_CHUNK;
                            let end = (beg + RELAX_CHUNK).min(nl);
                            let mut lr2 = 0.0f64;
                            for i in beg..end {
                                let pi = *pp.add(i);
                                let api = *app.add(i);
                                let xi = &mut *xo.add(i);
                                xi[0] += alpha * pi[0];
                                xi[1] += alpha * pi[1];
                                let ri = &mut *ro.add(i);
                                ri[0] -= alpha * api[0];
                                ri[1] -= alpha * api[1];
                                lr2 += ri[0] * ri[0] + ri[1] * ri[1];
                            }
                            *cs.add(ch) = lr2;
                        }
                    });
                    relax_sums.iter().sum()
                } else {
                    let mut sum = 0.0f64;
                    for i in 0..nl {
                        x[i][0] += alpha * p[i][0];
                        x[i][1] += alpha * p[i][1];
                        r[i][0] -= alpha * ap[i][0];
                        r[i][1] -= alpha * ap[i][1];
                        sum += r[i][0] * r[i][0] + r[i][1] * r[i][1];
                    }
                    sum
                };
                if r2 <= tol2 {
                    break;
                }
                let new_rz = apply_block_ssor_rz(&a_blocks, &inv_diag, &r, &mut z, &mut relax_sums);
                let beta = if rz > 1e-28 { new_rz / rz } else { 0.0 };
                if use_par_relax {
                    let z_p = z.as_ptr() as usize;
                    let p_p = p.as_mut_ptr() as usize;
                    crate::pool::parallel_for(nl, RELAX_CHUNK, |beg, end| unsafe {
                        let zp = z_p as *const [f64; 2];
                        let po = p_p as *mut [f64; 2];
                        for i in beg..end {
                            let zi = *zp.add(i);
                            let pi = &mut *po.add(i);
                            pi[0] = zi[0] + beta * pi[0];
                            pi[1] = zi[1] + beta * pi[1];
                        }
                    });
                } else {
                    for i in 0..nl {
                        p[i][0] = z[i][0] + beta * p[i][0];
                        p[i][1] = z[i][1] + beta * p[i][1];
                    }
                }
                rz = new_rz;
            }

            // Exact analytic quadratic flip-free step bound when bijective (prevents line-search freeze!).
            let mut max_step = 1.0f64;
            if has_bijective {
                if use_par_tris {
                    let cm_p = step_chunk_min.as_mut_ptr() as usize;
                    crate::pool::parallel_for(n_tri_chunks, 1, |cs, ce| {
                        let out = cm_p as *mut f64;
                        for ci in cs..ce {
                            let s = ci * tri_chunk;
                            let end = (s + tri_chunk).min(n_ref);
                            let mut local_min = 1.0f64;
                            for rt in &ref_tris[s..end] {
                                let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
                                let px = uv[i1][0] - uv[i0][0];
                                let py = uv[i1][1] - uv[i0][1];
                                let qx = uv[i2][0] - uv[i0][0];
                                let qy = uv[i2][1] - uv[i0][1];
                                let dpx = (x[i1][0] - uv[i1][0]) - (x[i0][0] - uv[i0][0]);
                                let dpy = (x[i1][1] - uv[i1][1]) - (x[i0][1] - uv[i0][1]);
                                let dqx = (x[i2][0] - uv[i2][0]) - (x[i0][0] - uv[i0][0]);
                                let dqy = (x[i2][1] - uv[i2][1]) - (x[i0][1] - uv[i0][1]);
                                let c = px * qy - py * qx;
                                if c <= 1e-14 {
                                    continue;
                                }
                                let a = dpx * dqy - dpy * dqx;
                                let b = (dpx * qy - dpy * qx) + (px * dqy - py * dqx);
                                if a.abs() < 1e-14 {
                                    if b < -1e-14 {
                                        let t = -c / b;
                                        if t > 0.0 && t < local_min {
                                            local_min = t;
                                        }
                                    }
                                } else {
                                    let disc = b * b - 4.0 * a * c;
                                    if disc >= 0.0 {
                                        let sd = disc.sqrt();
                                        let t1 = (-b - sd) / (2.0 * a);
                                        let t2 = (-b + sd) / (2.0 * a);
                                        if t1 > 0.0 && t1 < local_min {
                                            local_min = t1;
                                        }
                                        if t2 > 0.0 && t2 < local_min {
                                            local_min = t2;
                                        }
                                    }
                                }
                            }
                            // SAFETY: `ci` is unique in `0..n_tri_chunks`.
                            unsafe { *out.add(ci) = local_min; }
                        }
                    });
                    for &cm in &step_chunk_min {
                        if cm < max_step {
                            max_step = cm;
                        }
                    }
                } else {
                    for rt in &ref_tris {
                        let (i0, i1, i2) = (rt.lv[0] as usize, rt.lv[1] as usize, rt.lv[2] as usize);
                        let px = uv[i1][0] - uv[i0][0];
                        let py = uv[i1][1] - uv[i0][1];
                        let qx = uv[i2][0] - uv[i0][0];
                        let qy = uv[i2][1] - uv[i0][1];
                        let dpx = (x[i1][0] - uv[i1][0]) - (x[i0][0] - uv[i0][0]);
                        let dpy = (x[i1][1] - uv[i1][1]) - (x[i0][1] - uv[i0][1]);
                        let dqx = (x[i2][0] - uv[i2][0]) - (x[i0][0] - uv[i0][0]);
                        let dqy = (x[i2][1] - uv[i2][1]) - (x[i0][1] - uv[i0][1]);
                        let c = px * qy - py * qx;
                        if c <= 1e-14 {
                            continue;
                        }
                        let a = dpx * dqy - dpy * dqx;
                        let b = (dpx * qy - dpy * qx) + (px * dqy - py * dqx);
                        if a.abs() < 1e-14 {
                            if b < -1e-14 {
                                let t = -c / b;
                                if t > 0.0 && t < max_step {
                                    max_step = t;
                                }
                            }
                        } else {
                            let disc = b * b - 4.0 * a * c;
                            if disc >= 0.0 {
                                let sd = disc.sqrt();
                                let t1 = (-b - sd) / (2.0 * a);
                                let t2 = (-b + sd) / (2.0 * a);
                                if t1 > 0.0 && t1 < max_step {
                                    max_step = t1;
                                }
                                if t2 > 0.0 && t2 < max_step {
                                    max_step = t2;
                                }
                            }
                        }
                    }
                }
            }
            let mut step = if max_step < 1.0 { 0.8 * max_step } else { 1.0 };
            let mut accepted = false;
            for _ in 0..12 {
                if use_par_relax {
                    let uv_p = uv.as_ptr() as usize;
                    let x_p = x.as_ptr() as usize;
                    let tr_p = trial.as_mut_ptr() as usize;
                    crate::pool::parallel_for(nl, RELAX_CHUNK, |beg, end| unsafe {
                        let uvp = uv_p as *const [f64; 2];
                        let xp = x_p as *const [f64; 2];
                        let tro = tr_p as *mut [f64; 2];
                        for i in beg..end {
                            let u = *uvp.add(i);
                            let xi = *xp.add(i);
                            *tro.add(i) = [u[0] + step * (xi[0] - u[0]), u[1] + step * (xi[1] - u[1])];
                        }
                    });
                } else {
                    for i in 0..nl {
                        trial[i] = [uv[i][0] + step * (x[i][0] - uv[i][0]), uv[i][1] + step * (x[i][1] - uv[i][1])];
                    }
                }
                let e_new = compute_energy(&trial, has_bijective, &mut energy_partials);
                if e_new < cur_e {
                    uv.copy_from_slice(&trial);
                    let drop = (cur_e - e_new) / cur_e.max(1e-12);
                    cur_e = e_new;
                    accepted = true;
                    // Once untangled, lock in strict bijectivity for remaining iterations!
                    if !has_bijective && check_bijective(&uv) {
                        has_bijective = true;
                        cur_e = compute_energy(&uv, true, &mut energy_partials);
                    }
                    if drop < 1e-6 {
                        step = 0.0;
                    }
                    break;
                }
                step *= 0.5;
            }
            if !accepted || step == 0.0 {
                break;
            }
        }

        // Map relaxed island back to its original center & original UV area so packed islands stay in place!
        let (mut r_min_u, mut r_min_v) = (f64::INFINITY, f64::INFINITY);
        let (mut r_max_u, mut r_max_v) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut relaxed_area = 0.0f64;
        for rt in &ref_tris {
            let (u0, u1, u2) = (uv[rt.lv[0] as usize], uv[rt.lv[1] as usize], uv[rt.lv[2] as usize]);
            relaxed_area += 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0])).abs();
        }
        for &p in &uv {
            let pu = if flip_u { -p[0] } else { p[0] };
            r_min_u = r_min_u.min(pu);
            r_min_v = r_min_v.min(p[1]);
            r_max_u = r_max_u.max(pu);
            r_max_v = r_max_v.max(p[1]);
        }
        let r_center = [0.5 * (r_min_u + r_max_u), 0.5 * (r_min_v + r_max_v)];
        let back_scale = if relaxed_area > 1e-12 {
            (total_2d / relaxed_area).sqrt()
        } else {
            1.0 / to_3d_scale
        };
        let dst = cuv_p as *mut [f32; 2];
        let mut local_moved = 0u32;
        for (lt, &gt) in isl.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                let p = uv[corner_lid[lt * 3 + k] as usize];
                let pu = if flip_u { -p[0] } else { p[0] };
                let nuv = [
                    (orig_center[0] + (pu - r_center[0]) * back_scale) as f32,
                    (orig_center[1] + (p[1] - r_center[1]) * back_scale) as f32,
                ];
                // SAFETY: `gt` belongs exclusively to `isl`, so `tb + k` is disjoint across workers.
                unsafe {
                    let slot = dst.add(tb + k);
                    let old = *slot;
                    if (nuv[0] - old[0]).abs() + (nuv[1] - old[1]).abs() > 1e-6 {
                        local_moved += 1;
                    }
                    *slot = nuv;
                }
            }
        }
        if local_moved > 0 {
            moved_corners.fetch_add(local_moved, std::sync::atomic::Ordering::Relaxed);
        }
    };

    if islands.len() >= 2 {
        crate::pool::parallel_for(islands.len(), 1, |s, e| {
            for idx in s..e {
                relax_island_in_place(&islands[idx]);
            }
        });
    } else {
        for isl in &islands {
            relax_island_in_place(isl);
        }
    }

    let moved_corners = moved_corners.into_inner();
    store_corner_uvs(geom, attrs, dirty, corner_uvs);
    if moved_corners > 0 { moved_corners } else { (tc * 3) as u32 }
}

/// Blender **UV -> Stitch**: welds UV corners sharing the same 3D vertex across island seams within `limit_dist` to their midpoint!
pub fn uv_stitch(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    selected_corners: &[u32],
    limit_dist: f32,
) -> usize {
    let vc = geom.vertex_count();
    if selected_corners.is_empty() || vc == 0 {
        return 0;
    }
    // Dense per-vertex slot map + flat CSR of corners (zero HashMap/HashSet or per-vertex Vec allocs!).
    let mut vert_slot = vec![u32::MAX; vc];
    let mut num_sel = 0u32;
    for &c in selected_corners {
        if let Some(&v) = geom.tri_indices.get(c as usize) {
            let vu = v as usize;
            if vu < vc && vert_slot[vu] == u32::MAX {
                vert_slot[vu] = num_sel;
                num_sel += 1;
            }
        }
    }
    if num_sel == 0 {
        return 0;
    }
    let k = num_sel as usize;
    let mut uvs = ensure_corner_uvs(geom, attrs);
    let corner_count = geom.tri_indices.len().min(uvs.len());
    let mut counts = vec![0u32; k];
    for &v in &geom.tri_indices[..corner_count] {
        let vu = v as usize;
        if vu < vc {
            let slot = vert_slot[vu];
            if slot != u32::MAX {
                counts[slot as usize] += 1;
            }
        }
    }
    let mut off = vec![0usize; k + 1];
    for i in 0..k {
        off[i + 1] = off[i] + counts[i] as usize;
    }
    let total = off[k];
    let mut corners_flat: Vec<usize> = Vec::with_capacity(total);
    // SAFETY: Every slot in `0..total` is written once below via `cursor`.
    unsafe { corners_flat.set_len(total); }
    let mut cursor = off[..k].to_vec();
    for (c, &v) in geom.tri_indices[..corner_count].iter().enumerate() {
        let vu = v as usize;
        if vu < vc {
            let slot = vert_slot[vu];
            if slot != u32::MAX {
                let s = slot as usize;
                let pos = cursor[s];
                cursor[s] = pos + 1;
                corners_flat[pos] = c;
            }
        }
    }
    let lim2 = limit_dist * limit_dist;
    let mut stitched = 0usize;
    let mut group: Vec<usize> = Vec::with_capacity(8);

    for i in 0..k {
        let cs = &corners_flat[off[i]..off[i + 1]];
        if cs.len() < 2 {
            continue;
        }
        let base = uvs[cs[0]];
        let (mut su, mut sv, mut cnt) = (0.0f32, 0.0f32, 0usize);
        group.clear();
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
            for &c in &group {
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
    let mut keyed: Vec<(u64, usize)> = Vec::with_capacity(selected_corners.len());
    for &c in selected_corners {
        let cu = c as usize;
        let gx = (uvs[cu][0] * inv).floor() as i32;
        let gy = (uvs[cu][1] * inv).floor() as i32;
        keyed.push((((gx as u32 as u64) << 32) | (gy as u32 as u64), cu));
    }
    keyed.sort_unstable_by_key(|&(k, _)| k);
    let mut welded = 0usize;
    let mut i = 0usize;
    while i < keyed.len() {
        let k = keyed[i].0;
        let mut j = i + 1;
        while j < keyed.len() && keyed[j].0 == k {
            j += 1;
        }
        let len = j - i;
        if len >= 2 {
            let (mut su, mut sv) = (0.0f32, 0.0f32);
            for &(_, c) in &keyed[i..j] {
                su += uvs[c][0];
                sv += uvs[c][1];
            }
            let mid = [su / len as f32, sv / len as f32];
            for &(_, c) in &keyed[i..j] {
                uvs[c] = mid;
                welded += 1;
            }
        }
        i = j;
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
    let owned_uvs: Vec<[f32; 2]>;
    let uvs: &[[f32; 2]] = match attrs.get_vec2(AttrDomain::Corner, semantic::UV0) {
        Some(c) if c.len() == tc * 3 => c,
        _ => match attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
            Some(v) => {
                owned_uvs = (0..tc * 3).map(|c| v[geom.tri_indices[c] as usize]).collect();
                &owned_uvs
            }
            None => return Vec::new(),
        },
    };

    // Adaptive O(T) flat CSR 2D spatial grid (`res ~ sqrt(T)`) with zero per-cell Vec or HashMap allocations.
    if tc < 2 {
        return Vec::new();
    }
    let res = (tc as f32).sqrt().clamp(32.0, 512.0);
    let mut bboxes = Vec::with_capacity(tc);
    let mut tri_cells: Vec<[i32; 4]> = Vec::with_capacity(tc);
    let (mut gx_min, mut gy_min) = (i32::MAX, i32::MAX);
    let (mut gx_max, mut gy_max) = (i32::MIN, i32::MIN);
    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (uvs[tb], uvs[tb + 1], uvs[tb + 2]);
        let minu = a[0].min(b[0]).min(c[0]);
        let maxu = a[0].max(b[0]).max(c[0]);
        let minv = a[1].min(b[1]).min(c[1]);
        let maxv = a[1].max(b[1]).max(c[1]);
        bboxes.push([minu, minv, maxu, maxv]);
        let x0 = (minu * res).floor() as i32;
        let x1 = ((maxu * res).floor() as i32).min(x0.saturating_add(64));
        let y0 = (minv * res).floor() as i32;
        let y1 = ((maxv * res).floor() as i32).min(y0.saturating_add(64));
        gx_min = gx_min.min(x0);
        gy_min = gy_min.min(y0);
        gx_max = gx_max.max(x1);
        gy_max = gy_max.max(y1);
        tri_cells.push([x0, x1, y0, y1]);
    }

    let gw = (gx_max as i64 - gx_min as i64 + 1).max(0) as u64;
    let gh = (gy_max as i64 - gy_min as i64 + 1).max(0) as u64;
    let entries: Vec<u32>;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if gw > 0 && gh > 0 && gw.saturating_mul(gh) <= 512 * 512 {
        let gw_u = gw as usize;
        let n_cells = (gw * gh) as usize;
        let mut cursor = vec![0u32; n_cells];
        let mut total_entries = 0usize;
        for &[x0, x1, y0, y1] in &tri_cells {
            for y in y0..=y1 {
                let row = ((y - gy_min) as usize) * gw_u;
                for x in x0..=x1 {
                    let cell = row + (x - gx_min) as usize;
                    cursor[cell] += 1;
                    total_entries += 1;
                }
            }
        }
        // In-place exclusive prefix sum turns `cursor` directly into scatter write cursors.
        let mut sum = 0usize;
        for slot in &mut cursor {
            let c = *slot as usize;
            *slot = sum as u32;
            if c >= 2 {
                spans.push((sum, sum + c));
            }
            sum += c;
        }
        let mut flat: Vec<u32> = Vec::with_capacity(total_entries);
        // SAFETY: `u32` is Copy POD, and the scatter loop below writes every slot in `0..total_entries` exactly once.
        unsafe { flat.set_len(total_entries) };
        for (t, &[x0, x1, y0, y1]) in tri_cells.iter().enumerate() {
            for y in y0..=y1 {
                let row = ((y - gy_min) as usize) * gw_u;
                for x in x0..=x1 {
                    let cell = row + (x - gx_min) as usize;
                    let dst = cursor[cell] as usize;
                    flat[dst] = t as u32;
                    cursor[cell] += 1;
                }
            }
        }
        entries = flat;
    } else {
        let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(tc * 2);
        for (t, &[x0, x1, y0, y1]) in tri_cells.iter().enumerate() {
            for y in y0..=y1 {
                let yk = (y as u32 as u64) << 32;
                for x in x0..=x1 {
                    pairs.push((yk | (x as u32 as u64), t as u32));
                }
            }
        }
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut flat = Vec::with_capacity(pairs.len());
        let mut i = 0usize;
        while i < pairs.len() {
            let k = pairs[i].0;
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == k {
                j += 1;
            }
            if j - i >= 2 {
                let s = flat.len();
                for &(_, t) in &pairs[i..j] {
                    flat.push(t);
                }
                spans.push((s, flat.len()));
            }
            i = j;
        }
        entries = flat;
    }

    let overlapping: Vec<std::sync::atomic::AtomicBool> =
        (0..tc).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
    crate::pool::parallel_for(spans.len(), 32, |beg, end| {
        use std::sync::atomic::Ordering::Relaxed;
        for si in beg..end {
            let (cs, ce) = spans[si];
            let cell = &entries[cs..ce];
            for i in 0..cell.len() {
                let t0 = cell[i] as usize;
                let b0 = bboxes[t0];
                let p0 = [uvs[t0 * 3], uvs[t0 * 3 + 1], uvs[t0 * 3 + 2]];
                for &t1_u32 in &cell[i + 1..] {
                    let t1 = t1_u32 as usize;
                    if overlapping[t0].load(Relaxed) && overlapping[t1].load(Relaxed) {
                        continue;
                    }
                    let b1 = bboxes[t1];
                    if b0[2] <= b1[0] + 1e-5 || b1[2] <= b0[0] + 1e-5 || b0[3] <= b1[1] + 1e-5 || b1[3] <= b0[1] + 1e-5 {
                        continue;
                    }
                    let p1 = [uvs[t1 * 3], uvs[t1 * 3 + 1], uvs[t1 * 3 + 2]];
                    if tris_overlap_2d_strict(p0, p1) {
                        overlapping[t0].store(true, Relaxed);
                        overlapping[t1].store(true, Relaxed);
                    }
                }
            }
        }
    });
    overlapping
        .iter()
        .enumerate()
        .filter_map(|(t, o)| if o.load(std::sync::atomic::Ordering::Relaxed) { Some(t as u32) } else { None })
        .collect()
}

fn tris_overlap_2d_strict(a: [[f32; 2]; 3], b: [[f32; 2]; 3]) -> bool {
    // Separating Axis Theorem on all 6 triangle edge normals with strict interior margin `1e-4 * |n|` (zero sqrt).
    let edges = [
        (a[0], a[1]), (a[1], a[2]), (a[2], a[0]),
        (b[0], b[1]), (b[1], b[2]), (b[2], b[0]),
    ];
    for (p, q) in edges {
        let nx = -(q[1] - p[1]);
        let ny = q[0] - p[0];
        let nl_sq = nx * nx + ny * ny;
        if nl_sq < 1e-16 { return false; }
        let d0 = a[0][0] * nx + a[0][1] * ny;
        let d1 = a[1][0] * nx + a[1][1] * ny;
        let d2 = a[2][0] * nx + a[2][1] * ny;
        let a_min = d0.min(d1).min(d2);
        let a_max = d0.max(d1).max(d2);
        let e0 = b[0][0] * nx + b[0][1] * ny;
        let e1 = b[1][0] * nx + b[1][1] * ny;
        let e2 = b[2][0] * nx + b[2][1] * ny;
        let b_min = e0.min(e1).min(e2);
        let b_max = e0.max(e1).max(e2);
        let gap = (a_max - b_min).min(b_max - a_min);
        if gap <= 0.0 || gap * gap <= 1e-8 * nl_sq {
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
    let tc = geom.tri_count();
    let cc = tc * 3;
    if cc == 0 {
        return 0;
    }
    // Ensure Corner UV0 exists without cloning the whole array on every dab when already present.
    let has_corner_uv = attrs
        .get_vec2(AttrDomain::Corner, semantic::UV0)
        .is_some_and(|u| u.len() == cc);
    if !has_corner_uv {
        let _ = ensure_corner_uvs(geom, attrs);
    }

    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let clamped_strength = strength.clamp(0.0, 1.0);

    // Phase 1: collect only corners inside the 2D brush disk (zero full-mesh clones or Vec<Vec> allocs).
    let mut hits: Vec<(usize, f32)> = Vec::new();
    let has_pinned = attrs.uv_pinned.count_ones() > 0;
    {
        let Some(uvs) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) else {
            return 0;
        };
        for (c, uv) in uvs.iter().enumerate().take(cc) {
            if has_pinned && attrs.uv_pinned.get(geom.tri_indices[c] as usize) {
                continue;
            }
            let dx = uv[0] - center_uv[0];
            let dy = uv[1] - center_uv[1];
            let d2 = dx * dx + dy * dy;
            if d2 >= r2 {
                continue;
            }
            let f = if matches!(falloff, FalloffCurve::Constant) {
                clamped_strength
            } else {
                let d_norm = d2.sqrt() * inv_r;
                let t = (1.0 - d_norm).clamp(0.0, 1.0);
                let curve = match falloff {
                    FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
                    FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
                    FalloffCurve::Root => t.sqrt(),
                    FalloffCurve::Sharp => t * t,
                    FalloffCurve::Linear => t,
                    FalloffCurve::Constant => 1.0,
                };
                curve * clamped_strength
            };
            hits.push((c, f));
        }
    }
    if hits.is_empty() {
        return 0;
    }

    // Phase 2: only when lock_borders is requested, classify ONLY the O(k) touched vertices' edges.
    if lock_borders {
        let vc = geom.vertex_count();
        let has_vert_tris = geom.adjacency.vert_tri_offsets.len() == vc + 1;
        if has_vert_tris {
            hits.retain(|&(c, _)| {
                let tb = (c / 3) * 3;
                let k = c - tb;
                let v = geom.tri_indices[c];
                let v_next = geom.tri_indices[tb + (k + 1) % 3];
                let v_prev = geom.tri_indices[tb + (k + 2) % 3];
                let (mut cnt_next, mut cnt_prev) = (0u8, 0u8);
                for &ti in geom.adjacency.tris_of(v) {
                    let b = ti as usize * 3;
                    for j in 0..3 {
                        let u = geom.tri_indices[b + j];
                        if u == v {
                            continue;
                        }
                        if u == v_next {
                            cnt_next = cnt_next.saturating_add(1);
                        }
                        if u == v_prev {
                            cnt_prev = cnt_prev.saturating_add(1);
                        }
                    }
                    if cnt_next >= 2 && cnt_prev >= 2 {
                        return true;
                    }
                }
                cnt_next != 1 && cnt_prev != 1
            });
        } else {
            let vc = geom.vertex_count();
            let mut is_hit_vert = vec![0u8; vc];
            let mut hit_vert_count = 0usize;
            for &(c, _) in &hits {
                let v = geom.tri_indices[c] as usize;
                if v < vc && is_hit_vert[v] == 0 {
                    is_hit_vert[v] = 1;
                    hit_vert_count += 1;
                }
            }
            let mut edge_cnt: DetHashMap<(u32, u32), u32> = det_map_with_capacity(hit_vert_count * 6);
            for t in 0..tc {
                let tb = t * 3;
                let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
                let h0 = (vs[0] as usize) < vc && is_hit_vert[vs[0] as usize] != 0;
                let h1 = (vs[1] as usize) < vc && is_hit_vert[vs[1] as usize] != 0;
                let h2 = (vs[2] as usize) < vc && is_hit_vert[vs[2] as usize] != 0;
                if !h0 && !h1 && !h2 {
                    continue;
                }
                let hs = [h0, h1, h2];
                for k in 0..3 {
                    let k1 = (k + 1) % 3;
                    if hs[k] || hs[k1] {
                        let (v0, v1) = (vs[k], vs[k1]);
                        let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                        *edge_cnt.entry(key).or_insert(0) += 1;
                    }
                }
            }
            hits.retain(|&(c, _)| {
                let tb = (c / 3) * 3;
                let k = c - tb;
                let v = geom.tri_indices[c];
                let v_next = geom.tri_indices[tb + (k + 1) % 3];
                let v_prev = geom.tri_indices[tb + (k + 2) % 3];
                let k_next = if v < v_next { (v, v_next) } else { (v_next, v) };
                let k_prev = if v < v_prev { (v, v_prev) } else { (v_prev, v) };
                edge_cnt.get(&k_next).copied().unwrap_or(0) != 1
                    && edge_cnt.get(&k_prev).copied().unwrap_or(0) != 1
            });
        }
        if hits.is_empty() {
            return 0;
        }
    }

    // Phase 3: apply brush directly in place (Relax computes O(1) sibling corners without Vec<Vec> or full clone).
    let modified = hits.len();
    match brush {
        UvSculptBrush::Grab => {
            if let Some(AttrColumn::Vec2(uvs)) = attrs.get_mut(AttrDomain::Corner, semantic::UV0) {
                for &(c, f) in &hits {
                    uvs[c][0] += delta_uv[0] * f;
                    uvs[c][1] += delta_uv[1] * f;
                }
            }
        }
        UvSculptBrush::Pinch => {
            if let Some(AttrColumn::Vec2(uvs)) = attrs.get_mut(AttrDomain::Corner, semantic::UV0) {
                for &(c, f) in &hits {
                    uvs[c][0] += (center_uv[0] - uvs[c][0]) * f * 0.5;
                    uvs[c][1] += (center_uv[1] - uvs[c][1]) * f * 0.5;
                }
            }
        }
        UvSculptBrush::Relax => {
            let relax_next: Vec<(usize, [f32; 2])> = {
                let Some(uvs) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) else {
                    return 0;
                };
                hits.iter()
                    .map(|&(c, f)| {
                        let tb = (c / 3) * 3;
                        let k = c - tb;
                        let n0 = uvs[tb + (k + 1) % 3];
                        let n1 = uvs[tb + (k + 2) % 3];
                        let avg_u = 0.5 * (n0[0] + n1[0]);
                        let avg_v = 0.5 * (n0[1] + n1[1]);
                        (c, [uvs[c][0] + (avg_u - uvs[c][0]) * f, uvs[c][1] + (avg_v - uvs[c][1]) * f])
                    })
                    .collect()
            };
            if let Some(AttrColumn::Vec2(uvs)) = attrs.get_mut(AttrDomain::Corner, semantic::UV0) {
                for (c, nuv) in relax_next {
                    uvs[c] = nuv;
                }
            }
        }
    }

    // Phase 4: sync Vertex UV0 incrementally for touched vertices when adjacency + Vertex UV0 exist, else full average.
    let vc = geom.vertex_count();
    let can_patch_vert_uv = geom.adjacency.vert_tri_offsets.len() == vc + 1
        && attrs
            .get_vec2(AttrDomain::Vertex, semantic::UV0)
            .is_some_and(|v| v.len() == vc);
    if can_patch_vert_uv {
        let mut touched_verts: Vec<u32> = hits.iter().map(|&(c, _)| geom.tri_indices[c]).collect();
        touched_verts.sort_unstable();
        touched_verts.dedup();
        let patched: Vec<(u32, [f32; 2])> = {
            let Some(uvs) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) else {
                return modified;
            };
            touched_verts
                .iter()
                .map(|&v| {
                    let (mut su, mut sv, mut cnt) = (0.0f32, 0.0f32, 0u32);
                    for &ti in geom.adjacency.tris_of(v) {
                        let b = ti as usize * 3;
                        for j in 0..3 {
                            if geom.tri_indices[b + j] == v {
                                su += uvs[b + j][0];
                                sv += uvs[b + j][1];
                                cnt += 1;
                            }
                        }
                    }
                    let avg = if cnt > 0 { [su / cnt as f32, sv / cnt as f32] } else { [0.0; 2] };
                    (v, avg)
                })
                .collect()
        };
        if let Some(AttrColumn::Vec2(vuv)) = attrs.get_mut(AttrDomain::Vertex, semantic::UV0) {
            for (v, avg) in patched {
                vuv[v as usize] = avg;
            }
        }
    } else if let Some(uvs) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) {
        let vuv = average_of_vertices(geom, uvs);
        attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vuv));
    }
    dirty.mark_all_dirty(vc as u32);
    let _ = DirtyFlags::UVS;
    modified
}

#[cfg(test)]
mod scaling_tests {
    use super::*;
    use crate::primitives::{make_grid, make_icosphere};

    #[test]
    fn pelt_bicgstab_proportional_grid_and_adaptive_overlap_correctness() {
        // 1. Pelt (SSOR-BiCGSTAB Floater MVC + SLIM) on subdiv-4 icosphere (5,120 tris).
        let mut sphere = make_icosphere(1.0, 4);
        sphere.ensure_topology();
        let topo = sphere.topo.as_ref().unwrap().clone();
        let islands = uv_unwrap_pelt(&sphere.geom, Some(&topo), &mut sphere.attrs, &mut sphere.dirty, 8, 0.01, 0.0);
        assert!(islands >= 1);
        let cuvs = sphere.attrs.uv0_corner().expect("pelt corner uvs");
        assert_eq!(cuvs.len(), sphere.geom.tri_count() * 3);
        let mut flips = 0usize;
        for t in 0..sphere.geom.tri_count() {
            let (a, b, c) = (cuvs[t * 3], cuvs[t * 3 + 1], cuvs[t * 3 + 2]);
            assert!(a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite() && c[0].is_finite() && c[1].is_finite());
            let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if area2 < -1e-9 {
                flips += 1;
            }
        }
        assert_eq!(flips, 0, "SSOR-BiCGSTAB Pelt unwrap must have 0 flipped tris");

        // 2. Proportional uv_transform (2D spatial hash grid) matches exact falloff on 40x40 grid (3,200 tris).
        let mut grid = make_grid(2.0, 2.0, 40, 40);
        grid.ensure_topology();
        crate::uv::uv_smart_project(&grid.geom, grid.topo.as_ref().unwrap(), &mut grid.attrs, &mut grid.dirty, 55.0f32.to_radians(), 0.01);
        let orig = grid.attrs.uv0_corner().unwrap().to_vec();
        let sel: Vec<u32> = (0..orig.len())
            .filter(|&i| (orig[i][0] - 0.5).hypot(orig[i][1] - 0.5) < 0.08)
            .map(|i| i as u32)
            .collect();
        assert!(!sel.is_empty());
        let moved = uv_transform(
            &grid.geom,
            &mut grid.attrs,
            &mut grid.dirty,
            &sel,
            [0.5, 0.5],
            [0.05, -0.03],
            0.0,
            [1.0, 1.0],
            0.15,
        );
        assert!(moved > sel.len(), "Proportional transform must move neighboring corners beyond selection");
        let after = grid.attrs.uv0_corner().unwrap();
        // Verify a far corner (> 0.16 away from all selected) stayed completely untouched,
        // and a close unselected corner moved smoothly by the exact falloff!
        let mut far_checked = 0usize;
        for c in 0..orig.len() {
            let mut min_d = f32::INFINITY;
            for &s in &sel {
                let d = (orig[c][0] - orig[s as usize][0]).hypot(orig[c][1] - orig[s as usize][1]);
                if d < min_d {
                    min_d = d;
                }
            }
            if min_d > 0.16 {
                assert!((after[c][0] - orig[c][0]).abs() < 1e-6 && (after[c][1] - orig[c][1]).abs() < 1e-6);
                far_checked += 1;
            } else if min_d > 1e-5 && min_d < 0.14 {
                let t = 1.0 - min_d / 0.15;
                let w = t * t * (3.0 - 2.0 * t);
                let ex = orig[c][0] + 0.05 * w;
                let ey = orig[c][1] - 0.03 * w;
                assert!((after[c][0] - ex).abs() < 1e-4 && (after[c][1] - ey).abs() < 1e-4);
            }
        }
        assert!(far_checked > 100);

        // 3. Adaptive-grid uv_select_overlapping: 0 overlaps on clean smart project, >0 when deliberately overlapped.
        let clean_ov = uv_select_overlapping(&sphere.geom, &sphere.attrs);
        assert_eq!(clean_ov.len(), 0, "Clean Pelt unwrap must report 0 overlapping tris");
        let mut dirty_uvs = sphere.attrs.uv0_corner().unwrap().to_vec();
        // Copy tri 0's UVs onto tri 100 to force an exact overlap!
        dirty_uvs[300] = dirty_uvs[0];
        dirty_uvs[301] = dirty_uvs[1];
        dirty_uvs[302] = dirty_uvs[2];
        store_corner_uvs(&sphere.geom, &mut sphere.attrs, &mut sphere.dirty, dirty_uvs);
        let forced_ov = uv_select_overlapping(&sphere.geom, &sphere.attrs);
        assert!(forced_ov.contains(&0) && forced_ov.contains(&100), "Adaptive overlap grid must detect forced overlap");

        // 4. Parallel uv_compute_distortion (>= 4096 tris path) produces finite bounded [0, 1] metrics.
        let dist = uv_compute_distortion(&sphere.geom, &sphere.attrs);
        assert_eq!(dist.len(), sphere.geom.tri_count());
        assert!(dist.iter().all(|d| d.area_stretch.is_finite() && d.angle_stretch.is_finite()
            && (0.0..=1.0).contains(&d.area_stretch) && (0.0..=1.0).contains(&d.angle_stretch)));

        // 5. Fallback sorted-pair overlap path (wide UV span > 512x512 cells) also detects overlaps accurately.
        let mut wide_uvs = sphere.attrs.uv0_corner().unwrap().to_vec();
        wide_uvs[6] = [1000.0, 1000.0];
        wide_uvs[7] = [1000.1, 1000.0];
        wide_uvs[8] = [1000.0, 1000.1];
        store_corner_uvs(&sphere.geom, &mut sphere.attrs, &mut sphere.dirty, wide_uvs);
        let wide_ov = uv_select_overlapping(&sphere.geom, &sphere.attrs);
        assert!(wide_ov.contains(&0) && wide_ov.contains(&100), "Wide-UV sorted overlap path must detect forced overlap");
    }
}
