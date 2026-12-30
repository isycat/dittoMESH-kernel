//! First-Class Auto & Manual UV Unwrapping, Packing & Relaxation Engine (`uv.rs`).
//!
//! Designed to rival dedicated UV tools (RizomUV / Blender 5 UV Editor) directly inside the kernel:
//! - Seam-aware UV Island Extraction (`extract_uv_islands` respecting `attrs.edge_seam`)
//! - Conformal LSCM Unwrap with pinned-UV support (`attrs.uv_pinned`)
//! - Smart UV Project (marked seams, creases and the fewest cuts besides, unwrapped and packed)
//! - Box / Triplanar, Cylindrical & Spherical Projection
//! - Fast Skyline Island Packing with margin, rotation search, texel-density equalization, and
//!   Blender 5 **Pack to Custom Region** `[min_u, min_v, max_u, max_v]`
//! - Minimize Stretch / UV Relax (iterative distortion relaxation respecting `attrs.uv_pinned`)
//! - Blender 5 **Corner-Level UV Sync Selection** (selects UV island corners without pulling across seams).

use std::collections::VecDeque;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::det_hash::DetHashSet;
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::topology::HalfEdgeMesh;
use crate::uv_autoseam::{Pieces, place_seams};

#[derive(Debug, Clone)]
pub struct UvIsland {
    pub id: u32,
    /// Triangle indices belonging to this UV island.
    pub tris: Vec<u32>,
    /// Unique vertex indices referenced by this island's triangles.
    pub verts: Vec<u32>,
    /// 3D surface area of this island (used for texel-density equalization).
    pub area_3d: f32,
}

/// Parallel 256-bucket radix scatter by monotonic high-32-bit vertex key followed by parallel per-bucket sort.
pub(crate) fn parallel_sort_by_u64_hi<T: Copy + Send + Sync>(items: &mut [T], max_hi: usize, key: impl Fn(&T) -> u64 + Sync) {
    let n = items.len();
    if n < 32_768 || max_hi == 0 {
        items.sort_unstable_by_key(key);
        return;
    }
    const B: usize = 256;
    let blocks = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).clamp(1, 32);
    let bsize = n.div_ceil(blocks);
    let bucket_of = |item: &T| -> usize { ((((key(item) >> 32) as u64) * (B as u64)) / (max_hi as u64)).min((B - 1) as u64) as usize };

    let mut hists = vec![[0u32; B]; blocks];
    let items_ro = items.as_ptr() as usize;
    let hists_p = hists.as_mut_ptr() as usize;
    crate::pool::parallel_for(blocks, 1, |bb, be| unsafe {
        let src = items_ro as *const T;
        for bl in bb..be {
            let h = &mut *(hists_p as *mut [u32; B]).add(bl);
            let s = bl * bsize;
            let e = (s + bsize).min(n);
            for i in s..e {
                h[bucket_of(&*src.add(i))] += 1;
            }
        }
    });

    let mut starts = [0usize; B + 1];
    let mut run = 0usize;
    for b in 0..B {
        starts[b] = run;
        for h in &mut hists {
            let c = h[b] as usize;
            h[b] = run as u32;
            run += c;
        }
    }
    starts[B] = run;

    let mut scratch: Vec<T> = Vec::with_capacity(n);
    let dst_p = scratch.as_mut_ptr() as usize;
    crate::pool::parallel_for(blocks, 1, |bb, be| unsafe {
        let src = items_ro as *const T;
        let dst = dst_p as *mut T;
        for bl in bb..be {
            let h = &mut *(hists_p as *mut [u32; B]).add(bl);
            let s = bl * bsize;
            let e = (s + bsize).min(n);
            for i in s..e {
                let item = *src.add(i);
                let bk = bucket_of(&item);
                let pos = h[bk] as usize;
                dst.add(pos).write(item);
                h[bk] += 1;
            }
        }
    });
    // SAFETY: `parallel_for` scattered every element `0..n` into disjoint bucket offsets.
    unsafe { scratch.set_len(n); }

    let out_p = items.as_mut_ptr() as usize;
    let scratch_p = scratch.as_mut_ptr() as usize;
    crate::pool::parallel_for(B, 4, |bb, be| unsafe {
        for bk in bb..be {
            let s = starts[bk];
            let e = starts[bk + 1];
            let len = e - s;
            if len > 1 {
                let sl = std::slice::from_raw_parts_mut((scratch_p as *mut T).add(s), len);
                sl.sort_unstable_by_key(&key);
            }
            if len > 0 {
                std::ptr::copy_nonoverlapping((scratch_p as *const T).add(s), (out_p as *mut T).add(s), len);
            }
        }
    });
}

/// Extracts seam-bounded UV islands from `geom` respecting `attrs.edge_seam`!
pub fn extract_uv_islands(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore) -> Vec<UvIsland> {
    let tc = geom.tri_count();
    if tc == 0 {
        return Vec::new();
    }

    let vc = geom.vertex_count();
    let mut seam_edges: DetHashSet<(u32, u32)> = DetHashSet::default();
    if let Some(t) = topo {
        for e in attrs.edge_seam.iter_ones() {
            let eu = e as usize;
            if eu < t.edge_v0.len() {
                let (a, b) = (t.edge_v0[eu], t.edge_v1[eu]);
                seam_edges.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }
    let seam_vert_mask = crate::uv_ext::build_seam_vert_mask(vc, &seam_edges);

    // Flat sorted half-edge CSR adjacency (zero per-edge HashMap/Vec allocations!).
    let mut he: Vec<(u64, u32)> = Vec::with_capacity(tc * 3);
    if seam_edges.is_empty() {
        for t in 0..tc {
            let tb = t * 3;
            let (v0, v1, v2) = (geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]);
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                he.push((((key.0 as u64) << 32) | (key.1 as u64), t as u32));
            }
        }
    } else {
        for t in 0..tc {
            let tb = t * 3;
            let (v0, v1, v2) = (geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]);
            for (a, b) in [(v0, v1), (v1, v2), (v2, v0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                if seam_vert_mask[key.0 as usize] == 0
                    || seam_vert_mask[key.1 as usize] == 0
                    || !seam_edges.contains(&key)
                {
                    he.push((((key.0 as u64) << 32) | (key.1 as u64), t as u32));
                }
            }
        }
    }
    parallel_sort_by_u64_hi(&mut he, vc, |&(k, _)| k);

    let mut deg = vec![0u32; tc];
    let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(tc * 3 / 2);
    let mut hi = 0usize;
    while hi < he.len() {
        let k = he[hi].0;
        let mut hj = hi + 1;
        while hj < he.len() && he[hj].0 == k {
            hj += 1;
        }
        let run = hj - hi;
        if run == 2 {
            let t0 = he[hi].1;
            let t1 = he[hi + 1].1;
            pairs.push((t0, t1));
            deg[t0 as usize] += 1;
            deg[t1 as usize] += 1;
        } else if run > 2 && run <= 8 {
            for a in hi..hj {
                for b in (a + 1)..hj {
                    let t0 = he[a].1;
                    let t1 = he[b].1;
                    pairs.push((t0, t1));
                    deg[t0 as usize] += 1;
                    deg[t1 as usize] += 1;
                }
            }
        }
        hi = hj;
    }
    let mut adj_off = vec![0u32; tc + 1];
    for t in 0..tc {
        adj_off[t + 1] = adj_off[t] + deg[t];
    }
    let total_adj = adj_off[tc] as usize;
    let mut adj_flat: Vec<u32> = Vec::with_capacity(total_adj);
    // SAFETY: Every slot in `0..total_adj` is written once below via `cursor`.
    unsafe { adj_flat.set_len(total_adj); }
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
        if visited[start] {
            continue;
        }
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
            let a = geom.tri_indices[tb];
            let b = geom.tri_indices[tb + 1];
            let c = geom.tri_indices[tb + 2];
            for v in [a, b, c] {
                let vu = v as usize;
                if vert_stamp[vu] != stamp {
                    vert_stamp[vu] = stamp;
                    verts.push(v);
                }
            }
            area_3d += tri_area_3d(geom, a as usize, b as usize, c as usize);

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
        islands.push(UvIsland {
            id: islands.len() as u32,
            tris,
            verts,
            area_3d,
        });
    }
    islands
}

/// **True Corner-Split Global Conformal LSCM (Lévy et al. 2002)** respecting `attrs.edge_seam` & `attrs.uv_pinned`:
/// splits open seam slits into distinct corner UV banks, pins extremal boundary vertices (or user-pinned UVs),
/// assembles the exact Cauchy-Riemann conformal energy matrix `E = 0.5 * sum A_t ||grad(v) - R90 grad(u)||^2`
/// (`B_ij = [[c_ij, -k_ij], [k_ij, c_ij]]`), solves globally via `f64` SSOR-PCG, and packs true corner-domain UVs!
pub fn uv_unwrap_lscm(
    geom: &GeometryStore,
    topo: Option<&HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    margin: f32,
    relax_iters: u32,
) -> u32 {
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    if vc == 0 || tc == 0 {
        return 0;
    }
    let mut seam_edges: DetHashSet<(u32, u32)> = DetHashSet::default();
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

    let islands = extract_uv_islands(geom, topo, attrs);
    let mut seam_vert_mask = crate::uv_ext::build_seam_vert_mask(vc, &seam_edges);
    for island in &islands {
        crate::uv_ext::ensure_island_topological_disk(
            geom,
            topo,
            attrs,
            &island.tris,
            &mut seam_edges,
            &mut seam_vert_mask,
            false,
        );
    }
    let existing_vuv = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).map(|s| s.to_vec());
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    let mut island_ids = vec![0u32; vc];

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

    for island in &islands {
        for &v in &island.verts {
            island_ids[v as usize] = island.id;
        }
    }

    let allow_inner_par = islands.len() < 2;
    let existing_ref = existing_vuv.as_deref();
    let uv_pinned = &attrs.uv_pinned;
    let corner_uvs_p = corner_uvs.as_mut_ptr() as usize;

    let solve_island = |island: &UvIsland| {
        let nt = island.tris.len();
        if nt == 0 {
            return;
        }
        let n_corners = nt * 3;
        let mut uf: Vec<u32> = (0..n_corners as u32).collect();
        let mut non_seam_he: Vec<(u64, u32, u32)> = Vec::with_capacity(n_corners);
        let seam_mask = &seam_vert_mask;
        let has_seams = !seam_edges.is_empty();
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            let vs = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            let cb_base = (lt * 3) as u32;
            for (e0, e1) in [(0usize, 1usize), (1, 2), (2, 0)] {
                let va = vs[e0];
                let vb = vs[e1];
                let key = if va < vb { (va, vb) } else { (vb, va) };
                if has_seams
                    && seam_mask[key.0 as usize] != 0
                    && seam_mask[key.1 as usize] != 0
                    && seam_edges.contains(&key)
                {
                    continue;
                }
                let ca = cb_base + e0 as u32;
                let cb = cb_base + e1 as u32;
                let (pa, pb) = if va < vb { (ca, cb) } else { (cb, ca) };
                non_seam_he.push((((key.0 as u64) << 32) | (key.1 as u64), pa, pb));
            }
        }
        if allow_inner_par {
            parallel_sort_by_u64_hi(&mut non_seam_he, vc, |&(k, _, _)| k);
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

        // Compress seam-split corners into local UV vertices `0..nl`.
        let mut root_to_lid = vec![u32::MAX; n_corners];
        let mut corner_lid = vec![0u32; n_corners];
        let mut lid_to_global: Vec<u32> = Vec::with_capacity(island.verts.len() + 32);
        let mut is_pinned: Vec<bool> = Vec::with_capacity(island.verts.len() + 32);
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
                    is_pinned.push((gv as usize) < uv_pinned.len() && uv_pinned.get(gv as usize));
                    id
                } else {
                    root_to_lid[root]
                };
                corner_lid[lc] = lid;
            }
        }
        let nl = lid_to_global.len();
        if nl < 3 {
            return;
        }

        // Build adjacency + boundary flags + exact local triangle gradient operators.
        struct LscmTri {
            lv: [u32; 3],
            c: [[f64; 3]; 3],
            k: [[f64; 3]; 3],
        }
        let mut ltris = Vec::with_capacity(nt);
        let mut local_he_keys: Vec<u64> = Vec::with_capacity(nt * 3);
        let mut total_area = 0.0f64;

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
                local_he_keys.push(((lo as u64) << 32) | (hi as u64));
            }
            let e1 = [(geom.px[b] - geom.px[a]) as f64, (geom.py[b] - geom.py[a]) as f64, (geom.pz[b] - geom.pz[a]) as f64];
            let e2 = [(geom.px[c] - geom.px[a]) as f64, (geom.py[c] - geom.py[a]) as f64, (geom.pz[c] - geom.pz[a]) as f64];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            if l1 < 1e-10 { continue; }
            let inv_l1 = 1.0 / l1;
            let x_ax = [e1[0] * inv_l1, e1[1] * inv_l1, e1[2] * inv_l1];
            let x2 = e2[0] * x_ax[0] + e2[1] * x_ax[1] + e2[2] * x_ax[2];
            let perp = [e2[0] - x_ax[0] * x2, e2[1] - x_ax[1] * x2, e2[2] - x_ax[2] * x2];
            let y2 = (perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt();
            if y2 < 1e-10 { continue; }
            let area = 0.5 * l1 * y2;
            total_area += area;
            let inv_det = 1.0 / (l1 * y2);
            let d1 = [inv_l1, -x2 * inv_det];
            let d2 = [0.0, 1.0 / y2];
            let d0 = [-(d1[0] + d2[0]), -(d1[1] + d2[1])];
            let d = [d0, d1, d2];
            let mut cm = [[0.0f64; 3]; 3];
            let mut km = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    cm[i][j] = area * (d[i][0] * d[j][0] + d[i][1] * d[j][1]);
                    km[i][j] = area * (d[i][0] * d[j][1] - d[i][1] * d[j][0]);
                }
            }
            ltris.push(LscmTri { lv, c: cm, k: km });
        }

        // Determine pinned vertices (respect user pins; otherwise pick the two farthest boundary vertices!).
        let mut uv = vec![[0.0f64; 2]; nl];
        let mut pin_count = 0usize;
        for i in 0..nl {
            if is_pinned[i] {
                if let Some(ev) = existing_ref {
                    let gv = lid_to_global[i] as usize;
                    if gv < ev.len() {
                        uv[i] = [ev[gv][0] as f64, ev[gv][1] as f64];
                    }
                }
                pin_count += 1;
            }
        }
        if allow_inner_par {
            parallel_sort_by_u64_hi(&mut local_he_keys, nl, |&k| k);
        } else {
            local_he_keys.sort_unstable();
        }
        let mut deg = vec![1u32; nl];
        let mut unique_edges: Vec<(u32, u32)> = Vec::with_capacity(local_he_keys.len() / 2 + 16);
        let mut candidates: Vec<usize> = Vec::new();
        let mut ki = 0usize;
        while ki < local_he_keys.len() {
            let k = local_he_keys[ki];
            let mut kj = ki + 1;
            while kj < local_he_keys.len() && local_he_keys[kj] == k {
                kj += 1;
            }
            let u = (k >> 32) as u32;
            let v = (k & 0xFFFF_FFFF) as u32;
            if pin_count < 2 && kj - ki == 1 {
                candidates.push(u as usize);
                candidates.push(v as usize);
            }
            if u != v {
                unique_edges.push((u, v));
                deg[u as usize] += 1;
                deg[v as usize] += 1;
            }
            ki = kj;
        }
        if pin_count < 2 {
            candidates.sort_unstable();
            candidates.dedup();
            if candidates.len() < 2 {
                candidates = (0..nl).collect();
            }
            let c0 = candidates[0];
            let mut far1 = c0;
            let mut bd = -1.0f32;
            for &c in &candidates {
                let d = vert_dist_sq(geom, lid_to_global[c0] as usize, lid_to_global[c] as usize);
                if d > bd { bd = d; far1 = c; }
            }
            let mut far2 = far1;
            bd = -1.0;
            for &c in &candidates {
                let d = vert_dist_sq(geom, lid_to_global[far1] as usize, lid_to_global[c] as usize);
                if d > bd { bd = d; far2 = c; }
            }
            if far1 == far2 {
                far2 = (far1 + 1) % nl;
            }
            let sep = bd.max(1e-6).sqrt() as f64;
            if !is_pinned[far1] {
                is_pinned[far1] = true;
                uv[far1] = [0.0, 0.0];
            }
            if !is_pinned[far2] {
                is_pinned[far2] = true;
                uv[far2] = [sep, 0.0];
            }
        }

        // Build flat sorted CSR sparsity pattern (zero per-vertex Vec allocations) + assemble LSCM block matrix.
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
        let mut a_ck = vec![[0.0f64; 2]; nnz]; // [c_ij, k_ij] representing [[c, -k], [k, c]]
        for lt in &ltris {
            for i in 0..3 {
                let vi = lt.lv[i] as usize;
                let s = row_ptr[vi] as usize;
                let e = row_ptr[vi + 1] as usize;
                let cols = &col_idx[s..e];
                for j in 0..3 {
                    let slot_idx = if i == j {
                        diag_pos[vi] as usize
                    } else {
                        s + cols.binary_search(&lt.lv[j]).unwrap_or(0)
                    };
                    let slot = &mut a_ck[slot_idx];
                    slot[0] += lt.c[i][j];
                    slot[1] += lt.k[i][j];
                }
            }
        }

        // Build RHS from pinned Dirichlet boundary values: `A_ff * x_f = -A_fp * uv_p`.
        let mut rhs = vec![[0.0f64; 2]; nl];
        let mut inv_diag = vec![0.0f64; nl];
        let reg = (total_area / nl.max(1) as f64) * 1e-9;
        let mut b2 = 0.0f64;
        for i in 0..nl {
            if is_pinned[i] { continue; }
            let dpos = diag_pos[i] as usize;
            a_ck[dpos][0] += reg;
            a_ck[dpos][1] = 0.0;
            inv_diag[i] = if a_ck[dpos][0] > 1e-24 { 1.0 / a_ck[dpos][0] } else { 1.0 };
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            let (mut bx, mut by) = (0.0f64, 0.0f64);
            for idx in s..e {
                let nb = col_idx[idx] as usize;
                if is_pinned[nb] {
                    let [c, k] = a_ck[idx];
                    let pv = uv[nb];
                    bx -= c * pv[0] - k * pv[1];
                    by -= k * pv[0] + c * pv[1];
                }
            }
            rhs[i] = [bx, by];
            b2 += bx * bx + by * by;
        }

        // Solve exact global SPD LSCM system via `f64` SSOR-PCG (parallel Chunked-SSOR + SpMV for large single islands!).
        let use_par_lscm = allow_inner_par && nl >= 12_000;
        const CG_CHUNK: usize = 2048;
        let n_cg_chunks = if use_par_lscm { nl.div_ceil(CG_CHUNK) } else { 0 };
        let mut chunk_sums = vec![0.0f64; n_cg_chunks];
        let apply_ssor_rz = |r_in: &[[f64; 2]], z_out: &mut [[f64; 2]], sums: &mut [f64]| -> f64 {
            if use_par_lscm {
                let rp_p = row_ptr.as_ptr() as usize;
                let dp_p = diag_pos.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ac_p = a_ck.as_ptr() as usize;
                let id_p = inv_diag.as_ptr() as usize;
                let ip_p = is_pinned.as_ptr() as usize;
                let ri_p = r_in.as_ptr() as usize;
                let zo_p = z_out.as_mut_ptr() as usize;
                let cs_p = sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_cg_chunks, 1, |cb, ce| unsafe {
                    let rp = rp_p as *const u32;
                    let dp = dp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ac = ac_p as *const [f64; 2];
                    let id = id_p as *const f64;
                    let ip = ip_p as *const bool;
                    let ri = ri_p as *const [f64; 2];
                    let zo = zo_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * CG_CHUNK;
                        let end = (beg + CG_CHUNK).min(nl);
                        for i in beg..end {
                            if *ip.add(i) { *zo.add(i) = [0.0, 0.0]; continue; }
                            let s = *rp.add(i) as usize;
                            let dpos = *dp.add(i) as usize;
                            let r0 = *ri.add(i);
                            let (mut sx, mut sy) = (r0[0], r0[1]);
                            for idx in s..dpos {
                                let nb = *ci.add(idx) as usize;
                                if nb >= beg && !*ip.add(nb) {
                                    let [c, k] = *ac.add(idx);
                                    let v = *zo.add(nb);
                                    sx -= c * v[0] - k * v[1];
                                    sy -= k * v[0] + c * v[1];
                                }
                            }
                            let inv = *id.add(i);
                            *zo.add(i) = [sx * inv, sy * inv];
                        }
                        let mut local_rz = 0.0f64;
                        for i in (beg..end).rev() {
                            if *ip.add(i) { continue; }
                            let dpos = *dp.add(i) as usize;
                            let e = *rp.add(i + 1) as usize;
                            let dc = (*ac.add(dpos))[0];
                            let zi = *zo.add(i);
                            let (mut sx, mut sy) = (dc * zi[0], dc * zi[1]);
                            for idx in (dpos + 1)..e {
                                let nb = *ci.add(idx) as usize;
                                if nb < end && !*ip.add(nb) {
                                    let [c, k] = *ac.add(idx);
                                    let v = *zo.add(nb);
                                    sx -= c * v[0] - k * v[1];
                                    sy -= k * v[0] + c * v[1];
                                }
                            }
                            let inv = *id.add(i);
                            let out = [sx * inv, sy * inv];
                            *zo.add(i) = out;
                            let r0 = *ri.add(i);
                            local_rz += r0[0] * out[0] + r0[1] * out[1];
                        }
                        *cs.add(ch) = local_rz;
                    }
                });
                return sums.iter().sum();
            }
            for i in 0..nl {
                if is_pinned[i] { z_out[i] = [0.0, 0.0]; continue; }
                let s = row_ptr[i] as usize;
                let dpos = diag_pos[i] as usize;
                let (mut sx, mut sy) = (r_in[i][0], r_in[i][1]);
                for idx in s..dpos {
                    let nb = col_idx[idx] as usize;
                    if !is_pinned[nb] {
                        let [c, k] = a_ck[idx];
                        let v = z_out[nb];
                        sx -= c * v[0] - k * v[1];
                        sy -= k * v[0] + c * v[1];
                    }
                }
                let inv = inv_diag[i];
                z_out[i] = [sx * inv, sy * inv];
            }
            let mut rz_sum = 0.0f64;
            for i in (0..nl).rev() {
                if is_pinned[i] { continue; }
                let dpos = diag_pos[i] as usize;
                let e = row_ptr[i + 1] as usize;
                let dc = a_ck[dpos][0];
                let (mut sx, mut sy) = (dc * z_out[i][0], dc * z_out[i][1]);
                for idx in (dpos + 1)..e {
                    let nb = col_idx[idx] as usize;
                    if !is_pinned[nb] {
                        let [c, k] = a_ck[idx];
                        let v = z_out[nb];
                        sx -= c * v[0] - k * v[1];
                        sy -= k * v[0] + c * v[1];
                    }
                }
                let inv = inv_diag[i];
                let out = [sx * inv, sy * inv];
                z_out[i] = out;
                rz_sum += r_in[i][0] * out[0] + r_in[i][1] * out[1];
            }
            rz_sum
        };

        let mut r = rhs;
        let mut z = vec![[0.0f64; 2]; nl];
        let mut rz = apply_ssor_rz(&r, &mut z, &mut chunk_sums);
        let mut p = z.clone();
        let mut ap = vec![[0.0f64; 2]; nl];
        let r_tol2 = (b2 * 1e-8).max(1e-20);
        let max_cg = (relax_iters as usize * 12).clamp(100, 320);
        for _ in 0..max_cg {
            let mut pap = 0.0f64;
            if use_par_lscm {
                let rp_p = row_ptr.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ac_p = a_ck.as_ptr() as usize;
                let ip_p = is_pinned.as_ptr() as usize;
                let pp_p = p.as_ptr() as usize;
                let ap_p = ap.as_mut_ptr() as usize;
                let cs_p = chunk_sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_cg_chunks, 1, |cb, ce| unsafe {
                    let rp = rp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ac = ac_p as *const [f64; 2];
                    let ip = ip_p as *const bool;
                    let pp = pp_p as *const [f64; 2];
                    let apo = ap_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * CG_CHUNK;
                        let end = (beg + CG_CHUNK).min(nl);
                        let mut local_pap = 0.0f64;
                        for i in beg..end {
                            if *ip.add(i) {
                                *apo.add(i) = [0.0, 0.0];
                                continue;
                            }
                            let s = *rp.add(i) as usize;
                            let e = *rp.add(i + 1) as usize;
                            let (mut ax, mut ay) = (0.0f64, 0.0f64);
                            for idx in s..e {
                                let nb = *ci.add(idx) as usize;
                                if !*ip.add(nb) {
                                    let [c, k] = *ac.add(idx);
                                    let v = *pp.add(nb);
                                    ax += c * v[0] - k * v[1];
                                    ay += k * v[0] + c * v[1];
                                }
                            }
                            *apo.add(i) = [ax, ay];
                            let pi = *pp.add(i);
                            local_pap += pi[0] * ax + pi[1] * ay;
                        }
                        *cs.add(ch) = local_pap;
                    }
                });
                pap = chunk_sums.iter().sum();
            } else {
                for i in 0..nl {
                    if is_pinned[i] { continue; }
                    let s = row_ptr[i] as usize;
                    let e = row_ptr[i + 1] as usize;
                    let (mut ax, mut ay) = (0.0f64, 0.0f64);
                    for idx in s..e {
                        let nb = col_idx[idx] as usize;
                        if !is_pinned[nb] {
                            let [c, k] = a_ck[idx];
                            let v = p[nb];
                            ax += c * v[0] - k * v[1];
                            ay += k * v[0] + c * v[1];
                        }
                    }
                    ap[i] = [ax, ay];
                    pap += p[i][0] * ax + p[i][1] * ay;
                }
            }
            if pap <= 1e-28 { break; }
            let alpha = rz / pap;
            let r2: f64 = if use_par_lscm {
                let ip_p = is_pinned.as_ptr() as usize;
                let pp_p = p.as_ptr() as usize;
                let ap_p = ap.as_ptr() as usize;
                let uv_p = uv.as_mut_ptr() as usize;
                let rr_p = r.as_mut_ptr() as usize;
                let cs_p = chunk_sums.as_mut_ptr() as usize;
                crate::pool::parallel_for(n_cg_chunks, 1, |cb, ce| unsafe {
                    let ip = ip_p as *const bool;
                    let pp = pp_p as *const [f64; 2];
                    let app = ap_p as *const [f64; 2];
                    let uvo = uv_p as *mut [f64; 2];
                    let ro = rr_p as *mut [f64; 2];
                    let cs = cs_p as *mut f64;
                    for ch in cb..ce {
                        let beg = ch * CG_CHUNK;
                        let end = (beg + CG_CHUNK).min(nl);
                        let mut local_r2 = 0.0f64;
                        for i in beg..end {
                            if *ip.add(i) { continue; }
                            let pi = *pp.add(i);
                            let api = *app.add(i);
                            let uvi = &mut *uvo.add(i);
                            uvi[0] += alpha * pi[0];
                            uvi[1] += alpha * pi[1];
                            let ri = &mut *ro.add(i);
                            ri[0] -= alpha * api[0];
                            ri[1] -= alpha * api[1];
                            local_r2 += ri[0] * ri[0] + ri[1] * ri[1];
                        }
                        *cs.add(ch) = local_r2;
                    }
                });
                chunk_sums.iter().sum()
            } else {
                let mut sum = 0.0f64;
                for i in 0..nl {
                    if is_pinned[i] { continue; }
                    uv[i][0] += alpha * p[i][0];
                    uv[i][1] += alpha * p[i][1];
                    r[i][0] -= alpha * ap[i][0];
                    r[i][1] -= alpha * ap[i][1];
                    sum += r[i][0] * r[i][0] + r[i][1] * r[i][1];
                }
                sum
            };
            if r2 <= r_tol2 { break; }
            let new_rz = apply_ssor_rz(&r, &mut z, &mut chunk_sums);
            let beta = if rz > 1e-28 { new_rz / rz } else { 0.0 };
            if use_par_lscm {
                let ip_p = is_pinned.as_ptr() as usize;
                let zz_p = z.as_ptr() as usize;
                let pp_p = p.as_mut_ptr() as usize;
                crate::pool::parallel_for(nl, CG_CHUNK, |beg, end| unsafe {
                    let ip = ip_p as *const bool;
                    let zp = zz_p as *const [f64; 2];
                    let po = pp_p as *mut [f64; 2];
                    for i in beg..end {
                        if *ip.add(i) { continue; }
                        let zi = *zp.add(i);
                        let pi = &mut *po.add(i);
                        pi[0] = zi[0] + beta * pi[0];
                        pi[1] = zi[1] + beta * pi[1];
                    }
                });
            } else {
                for i in 0..nl {
                    if is_pinned[i] { continue; }
                    p[i][0] = z[i][0] + beta * p[i][0];
                    p[i][1] = z[i][1] + beta * p[i][1];
                }
            }
            rz = new_rz;
        }

        // Write seam-split corner UVs directly into this island's disjoint triangle slots!
        let dst = corner_uvs_p as *mut [f32; 2];
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                let q = uv[corner_lid[lt * 3 + k] as usize];
                // SAFETY: islands partition `0..tc`, so `tb + k` is exclusive to this island.
                unsafe { *dst.add(tb + k) = [q[0] as f32, q[1] as f32] };
            }
        }
    };

    if islands.len() >= 2 {
        crate::pool::parallel_for(islands.len(), 1, |s, e| {
            for idx in s..e {
                solve_island(&islands[idx]);
            }
        });
    } else {
        for island in &islands {
            solve_island(island);
        }
    }

    attrs.columns.insert((AttrDomain::Vertex, semantic::UV_ISLAND.to_string()), AttrColumn::U32(island_ids));
    uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
    crate::uv_ext::store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len() as u32
}

/// Meshes of more triangles are projected by `uv_smart_project`. Unwrapping them would take too long.
const PROJECT_FROM: usize = 250_000;
const SMART_UNWRAP_STEPS: u32 = 10;

/// **Smart UV Project**: lays the whole mesh flat in few pieces with little stretch. It cuts along the seams
/// that are marked, along creases sharper than `angle_limit_rad`, and wherever else a piece would be
/// stretched too much. The marked seams stay as they are.
pub fn uv_smart_project(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    angle_limit_rad: f32,
    margin: f32,
) -> u32 {
    if geom.tri_count() == 0 || geom.vertex_count() == 0 {
        return 0;
    }
    let is_dense = geom.tri_count() > PROJECT_FROM;
    let pieces = if is_dense { Pieces::Projected } else { Pieces::Unwrapped };
    let angle = angle_limit_rad.clamp(0.05, 1.55).to_degrees();
    let seams = place_seams(geom, topo, &attrs.edge_seam, angle, pieces);
    let marked = std::mem::replace(&mut attrs.edge_seam, seams);
    let pinned = std::mem::replace(&mut attrs.uv_pinned, BitSet::new(0));
    let islands = extract_uv_islands(geom, Some(topo), attrs);
    if is_dense {
        let corner_count = geom.tri_count() * 3;
        let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(corner_count);
        let cuv_p = corner_uvs.as_mut_ptr() as usize;
        crate::pool::parallel_for(islands.len(), 1, |beg, end| {
            let dst = cuv_p as *mut [f32; 2];
            for idx in beg..end {
                // SAFETY: islands partition `0..tc` into disjoint triangle indices.
                unsafe { project_island_raw(geom, &islands[idx].tris, dst) };
            }
        });
        // SAFETY: `islands` partitions `0..tc`, so every slot in `0..corner_count` was written above.
        unsafe { corner_uvs.set_len(corner_count); }
        uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
        crate::uv_ext::store_corner_uvs(geom, attrs, dirty, corner_uvs);
    } else {
        crate::uv_ext::uv_unwrap_slim(geom, Some(topo), attrs, dirty, SMART_UNWRAP_STEPS, margin);
    }
    attrs.edge_seam = marked;
    attrs.uv_pinned = pinned;

    let mut island_ids = vec![0u32; geom.vertex_count()];
    for island in &islands {
        for &t in &island.tris {
            for &v in &geom.tri_indices[t as usize * 3..t as usize * 3 + 3] {
                island_ids[v as usize] = island.id;
            }
        }
    }
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV_ISLAND.to_string()), AttrColumn::U32(island_ids));
    islands.len() as u32
}

/// Projects triangles along the way they face on average into disjoint corner slots at `dst`.
///
/// # Safety
/// Every `t` in `tris` must satisfy `t * 3 + 2 < len` and be exclusive to this caller.
unsafe fn project_island_raw(geom: &GeometryStore, tris: &[u32], dst: *mut [f32; 2]) {
    let at = |v: u32| [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]];
    let mut facing = [0.0f32; 3];
    for &t in tris {
        let [a, b, c] = [0, 1, 2].map(|k| at(geom.tri_indices[t as usize * 3 + k]));
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        for axis in 0..3 {
            let (next, last) = ((axis + 1) % 3, (axis + 2) % 3);
            facing[axis] += u[next] * v[last] - u[last] * v[next];
        }
    }
    let length = dot3(facing, facing).sqrt();
    let facing = if length > 0.0 { facing.map(|x| x / length) } else { [0.0, 0.0, 1.0] };
    let (right, up) = tangent_basis(facing);
    for &t in tris {
        for corner in t as usize * 3..t as usize * 3 + 3 {
            let p = at(geom.tri_indices[corner]);
            unsafe { *dst.add(corner) = [dot3(p, right), dot3(p, up)] };
        }
    }
}

/// Packs multi-island **Corner-Domain** UVs cleanly into `[region_min, region_max]` without
/// cross-island seam overwrites (with optional texel-density equalization & margin).
pub fn uv_pack_corner_islands(
    geom: &GeometryStore,
    islands: &[UvIsland],
    corner_uvs: &mut [[f32; 2]],
    margin: f32,
    region_min: [f32; 2],
    region_max: [f32; 2],
    equalize_texel_density: bool,
) -> bool {
    if islands.is_empty() || corner_uvs.len() != geom.tri_count() * 3 {
        return false;
    }
    struct BoxInfo {
        idx: usize,
        td_scale: f32,
    }
    let compute_td_scale = |isl: &UvIsland| -> f32 {
        if equalize_texel_density && isl.area_3d > 1e-10 {
            let mut area_uv = 0.0f32;
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                let a = corner_uvs[tb];
                let b = corner_uvs[tb + 1];
                let c = corner_uvs[tb + 2];
                area_uv += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
            }
            if area_uv > 1e-10 {
                (isl.area_3d / area_uv).sqrt()
            } else {
                1.0
            }
        } else {
            1.0
        }
    };
    let boxes: Vec<BoxInfo> = if equalize_texel_density && islands.len() >= 2 && geom.tri_count() >= 16_384 {
        let mut scales = vec![1.0f32; islands.len()];
        let scales_p = scales.as_mut_ptr() as usize;
        crate::pool::parallel_for(islands.len(), 1, |beg, end| unsafe {
            let dst = scales_p as *mut f32;
            for idx in beg..end {
                if !islands[idx].tris.is_empty() {
                    *dst.add(idx) = compute_td_scale(&islands[idx]);
                }
            }
        });
        islands
            .iter()
            .enumerate()
            .filter(|(_, isl)| !isl.tris.is_empty())
            .map(|(idx, _)| BoxInfo { idx, td_scale: scales[idx] })
            .collect()
    } else {
        islands
            .iter()
            .enumerate()
            .filter(|(_, isl)| !isl.tris.is_empty())
            .map(|(idx, isl)| BoxInfo { idx, td_scale: compute_td_scale(isl) })
            .collect()
    };
    if boxes.is_empty() {
        return false;
    }
    let reg_w = (region_max[0] - region_min[0]).max(1e-5);
    let reg_h = (region_max[1] - region_min[1]).max(1e-5);
    let safe_margin_cap = 0.18 * reg_w.min(reg_h) / (boxes.len() as f32).sqrt().max(1.0);
    let m = margin.max(0.0).min(safe_margin_cap);
    let pad = (m * 0.5).min(0.05);
    let usable_w = (reg_w - 2.0 * pad).max(1e-5);
    let usable_h = (reg_h - 2.0 * pad).max(1e-5);
    let isl_refs: Vec<&UvIsland> = boxes.iter().map(|b| &islands[b.idx]).collect();
    let td_scales: Vec<f32> = boxes.iter().map(|b| b.td_scale).collect();
    let (placed, norm_scale) = crate::uv_pack_pro::pack_islands_exact_raster(
        &isl_refs,
        &td_scales,
        corner_uvs,
        m,
        usable_w,
        usable_h,
    );

    let base_u = region_min[0] + pad;
    let base_v = region_min[1] + pad;
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    if boxes.len() >= 2 && geom.tri_count() >= 4096 {
        crate::pool::parallel_for(boxes.len(), 1, |beg, end| {
            let dst = cuv_p as *mut [f32; 2];
            for bi in beg..end {
                let b = &boxes[bi];
                let isl = &islands[b.idx];
                let affine = placed[bi].affine(b.td_scale * norm_scale, base_u, base_v);
                for &ti in &isl.tris {
                    let tb = ti as usize * 3;
                    // SAFETY: islands partition `0..tc` into disjoint triangle indices.
                    unsafe {
                        *dst.add(tb) = affine.apply(*dst.add(tb));
                        *dst.add(tb + 1) = affine.apply(*dst.add(tb + 1));
                        *dst.add(tb + 2) = affine.apply(*dst.add(tb + 2));
                    }
                }
            }
        });
    } else if boxes.len() == 1 && islands[boxes[0].idx].tris.len() >= 4096 {
        let b = &boxes[0];
        let tris = &islands[b.idx].tris;
        let affine = placed[0].affine(b.td_scale * norm_scale, base_u, base_v);
        crate::pool::parallel_for(tris.len(), 4096, |beg, end| {
            let dst = cuv_p as *mut [f32; 2];
            for &ti in &tris[beg..end] {
                let tb = ti as usize * 3;
                // SAFETY: each triangle index appears once in `tris`.
                unsafe {
                    *dst.add(tb) = affine.apply(*dst.add(tb));
                    *dst.add(tb + 1) = affine.apply(*dst.add(tb + 1));
                    *dst.add(tb + 2) = affine.apply(*dst.add(tb + 2));
                }
            }
        });
    } else {
        for (bi, p) in placed.iter().enumerate() {
            let b = &boxes[bi];
            let isl = &islands[b.idx];
            let affine = p.affine(b.td_scale * norm_scale, base_u, base_v);
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                corner_uvs[tb] = affine.apply(corner_uvs[tb]);
                corner_uvs[tb + 1] = affine.apply(corner_uvs[tb + 1]);
                corner_uvs[tb + 2] = affine.apply(corner_uvs[tb + 2]);
            }
        }
    }
    true
}

/// **Box / Triplanar UV Projection** (writes seam-clean per-corner UVs by dominant triangle normal + vertex sync).
pub fn uv_project_box(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker, scale: f32) {
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    let s = if scale.abs() > 1e-6 { scale } else { 1.0 };
    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    let mut vert_uvs = vec![[0.0f32; 2]; vc];
    let c = geom.aabb.center();
    let ext = geom.aabb.extent();
    let span = ext[0].max(ext[1]).max(ext[2]).max(1e-5);
    let inv_span = s / span;
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    crate::pool::parallel_for(tc, 4096, |beg, end| {
        let dst = cuv_p as *mut [f32; 2];
        for t in beg..end {
            let tb = t * 3;
            let (a, b, d) = (
                geom.tri_indices[tb] as usize,
                geom.tri_indices[tb + 1] as usize,
                geom.tri_indices[tb + 2] as usize,
            );
            let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
            let e2 = [geom.px[d] - geom.px[a], geom.py[d] - geom.py[a], geom.pz[d] - geom.pz[a]];
            let fnx = (e1[1] * e2[2] - e1[2] * e2[1]).abs();
            let fny = (e1[2] * e2[0] - e1[0] * e2[2]).abs();
            let fnz = (e1[0] * e2[1] - e1[1] * e2[0]).abs();
            if fnx >= fny && fnx >= fnz {
                for (k, &vi) in [a, b, d].iter().enumerate() {
                    let uv = [(geom.pz[vi] - c[2]) * inv_span + 0.5, (geom.py[vi] - c[1]) * inv_span + 0.5];
                    // SAFETY: disjoint `[beg..end)` triangle ranges within `0..tc * 3`.
                    unsafe { *dst.add(tb + k) = uv };
                }
            } else if fny >= fnx && fny >= fnz {
                for (k, &vi) in [a, b, d].iter().enumerate() {
                    let uv = [(geom.px[vi] - c[0]) * inv_span + 0.5, (geom.pz[vi] - c[2]) * inv_span + 0.5];
                    // SAFETY: disjoint `[beg..end)` triangle ranges within `0..tc * 3`.
                    unsafe { *dst.add(tb + k) = uv };
                }
            } else {
                for (k, &vi) in [a, b, d].iter().enumerate() {
                    let uv = [(geom.px[vi] - c[0]) * inv_span + 0.5, (geom.py[vi] - c[1]) * inv_span + 0.5];
                    // SAFETY: disjoint `[beg..end)` triangle ranges within `0..tc * 3`.
                    unsafe { *dst.add(tb + k) = uv };
                }
            }
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..tc * 3`.
    unsafe { corner_uvs.set_len(tc * 3) };
    for t in 0..tc {
        let tb = t * 3;
        vert_uvs[geom.tri_indices[tb] as usize] = corner_uvs[tb];
        vert_uvs[geom.tri_indices[tb + 1] as usize] = corner_uvs[tb + 1];
        vert_uvs[geom.tri_indices[tb + 2] as usize] = corner_uvs[tb + 2];
    }
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(corner_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vert_uvs));
    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
}

/// Fixes longitude dateline wrap-around (`|du| > 0.5`) on a triangle's 3 UV corners so cylindrical and
/// spherical projections never smear triangles backward across `[0..1]`.
fn unwrap_dateline_tri(uvs: &mut [[f32; 2]; 3]) {
    let u0 = uvs[0][0];
    let u1 = uvs[1][0];
    let u2 = uvs[2][0];
    let span = u0.max(u1).max(u2) - u0.min(u1).min(u2);
    if span > 0.5 {
        for p in uvs.iter_mut() {
            if p[0] < 0.25 {
                p[0] += 1.0;
            }
        }
    }
}

/// **Cylindrical UV Projection** around Y axis (seam-clean Corner UVs with dateline unwrap + vertex sync).
pub fn uv_project_cylindrical(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker) {
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    let bb = geom.aabb;
    const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
    let inv_h = 1.0 / (bb.max[1] - bb.min[1]).max(1e-6);
    let cx = 0.5 * (bb.min[0] + bb.max[0]);
    let cz = 0.5 * (bb.min[2] + bb.max[2]);
    let mut vert_uvs: Vec<[f32; 2]> = Vec::with_capacity(vc);
    let vuv_p = vert_uvs.as_mut_ptr() as usize;
    crate::pool::parallel_for(vc, 4096, |beg, end| {
        let dst = vuv_p as *mut [f32; 2];
        for v in beg..end {
            let u = (geom.pz[v] - cz).atan2(geom.px[v] - cx) * INV_TAU + 0.5;
            let vv = (geom.py[v] - bb.min[1]) * inv_h;
            // SAFETY: disjoint `[beg..end)` vertex ranges within `0..vc`.
            unsafe { *dst.add(v) = [u, vv] };
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..vc`.
    unsafe { vert_uvs.set_len(vc) };
    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    let vuv_ref = &vert_uvs;
    crate::pool::parallel_for(tc, 4096, |beg, end| {
        let dst = cuv_p as *mut [f32; 2];
        for t in beg..end {
            let tb = t * 3;
            let mut tri = [
                vuv_ref[geom.tri_indices[tb] as usize],
                vuv_ref[geom.tri_indices[tb + 1] as usize],
                vuv_ref[geom.tri_indices[tb + 2] as usize],
            ];
            unwrap_dateline_tri(&mut tri);
            // SAFETY: disjoint `[beg..end)` triangle ranges within `0..tc * 3`.
            unsafe {
                *dst.add(tb) = tri[0];
                *dst.add(tb + 1) = tri[1];
                *dst.add(tb + 2) = tri[2];
            }
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..tc * 3`.
    unsafe { corner_uvs.set_len(tc * 3) };
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(corner_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vert_uvs));
    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
}

/// **Spherical UV Projection** around bounding-box center (seam-clean Corner UVs with dateline unwrap + vertex sync).
pub fn uv_project_spherical(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker) {
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
    const INV_PI: f32 = 1.0 / std::f32::consts::PI;
    let c = geom.aabb.center();
    let mut vert_uvs: Vec<[f32; 2]> = Vec::with_capacity(vc);
    let vuv_p = vert_uvs.as_mut_ptr() as usize;
    crate::pool::parallel_for(vc, 4096, |beg, end| {
        let dst = vuv_p as *mut [f32; 2];
        for v in beg..end {
            let dx = geom.px[v] - c[0];
            let dy = geom.py[v] - c[1];
            let dz = geom.pz[v] - c[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let u = dz.atan2(dx) * INV_TAU + 0.5;
            let vv = (dy / len).clamp(-1.0, 1.0).asin() * INV_PI + 0.5;
            // SAFETY: disjoint `[beg..end)` vertex ranges within `0..vc`.
            unsafe { *dst.add(v) = [u, vv] };
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..vc`.
    unsafe { vert_uvs.set_len(vc) };
    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(tc * 3);
    let cuv_p = corner_uvs.as_mut_ptr() as usize;
    let vuv_ref = &vert_uvs;
    crate::pool::parallel_for(tc, 4096, |beg, end| {
        let dst = cuv_p as *mut [f32; 2];
        for t in beg..end {
            let tb = t * 3;
            let mut tri = [
                vuv_ref[geom.tri_indices[tb] as usize],
                vuv_ref[geom.tri_indices[tb + 1] as usize],
                vuv_ref[geom.tri_indices[tb + 2] as usize],
            ];
            unwrap_dateline_tri(&mut tri);
            // SAFETY: disjoint `[beg..end)` triangle ranges within `0..tc * 3`.
            unsafe {
                *dst.add(tb) = tri[0];
                *dst.add(tb + 1) = tri[1];
                *dst.add(tb + 2) = tri[2];
            }
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..tc * 3`.
    unsafe { corner_uvs.set_len(tc * 3) };
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(corner_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vert_uvs));
    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
}

/// **Fast Shelf/Skyline UV Island Packing + Texel-Density Equalization + Blender 5 Custom Region Packing**!
#[allow(clippy::too_many_arguments)]
pub fn uv_pack_islands_to_region(
    geom: &GeometryStore,
    islands: &[UvIsland],
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    margin: f32,
    region_min: [f32; 2],
    region_max: [f32; 2],
    equalize_texel_density: bool,
) -> bool {
    let vc = geom.vertex_count();
    let Some(AttrColumn::Vec2(uvs)) = attrs.get_mut(AttrDomain::Vertex, semantic::UV0) else {
        return false;
    };
    if uvs.len() != vc || islands.is_empty() {
        return false;
    }

    struct BoxInfo {
        idx: usize,
        min_u: f32,
        min_v: f32,
        w: f32,
        h: f32,
        td_scale: f32,
    }

    let mut boxes: Vec<BoxInfo> = Vec::with_capacity(islands.len());
    for (idx, isl) in islands.iter().enumerate() {
        if isl.verts.is_empty() {
            continue;
        }
        let (mut min_u, mut min_v) = (f32::INFINITY, f32::INFINITY);
        let (mut max_u, mut max_v) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in &isl.verts {
            let uv = uvs[v as usize];
            min_u = min_u.min(uv[0]);
            min_v = min_v.min(uv[1]);
            max_u = max_u.max(uv[0]);
            max_v = max_v.max(uv[1]);
        }
        let td_scale = if equalize_texel_density && isl.area_3d > 1e-10 {
            let mut area_uv = 0.0f32;
            for &ti in &isl.tris {
                let tb = ti as usize * 3;
                let a = uvs[geom.tri_indices[tb] as usize];
                let b = uvs[geom.tri_indices[tb + 1] as usize];
                let c = uvs[geom.tri_indices[tb + 2] as usize];
                area_uv += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
            }
            if area_uv > 1e-10 {
                (isl.area_3d / area_uv).sqrt()
            } else {
                1.0
            }
        } else {
            1.0
        };
        let w = ((max_u - min_u) * td_scale).max(1e-4);
        let h = ((max_v - min_v) * td_scale).max(1e-4);
        boxes.push(BoxInfo { idx, min_u, min_v, w, h, td_scale });
    }
    if boxes.is_empty() {
        return false;
    }

    let reg_w = (region_max[0] - region_min[0]).max(1e-5);
    let reg_h = (region_max[1] - region_min[1]).max(1e-5);
    let safe_margin_cap = 0.18 * reg_w.min(reg_h) / (boxes.len() as f32).sqrt().max(1.0);
    let m = margin.max(0.0).min(safe_margin_cap);
    let pad = (m * 0.5).min(0.05);
    let usable_w = (reg_w - 2.0 * pad).max(1e-5);
    let usable_h = (reg_h - 2.0 * pad).max(1e-5);
    let dims: Vec<(f32, f32)> = boxes.iter().map(|b| (b.w, b.h)).collect();
    let (placed, norm_scale) = pack_boxes_tight(&dims, m, usable_w, usable_h);

    for (bi, &(px, py, rot90)) in placed.iter().enumerate() {
        let b = &boxes[bi];
        let isl = &islands[b.idx];
        let s = b.td_scale * norm_scale;
        let bh = b.h * norm_scale;
        for &v in &isl.verts {
            let uv = uvs[v as usize];
            let lu = (uv[0] - b.min_u) * s;
            let lv = (uv[1] - b.min_v) * s;
            uvs[v as usize] = if rot90 {
                [region_min[0] + pad + px + (bh - lv), region_min[1] + pad + py + lu]
            } else {
                [region_min[0] + pad + px + lu, region_min[1] + pad + py + lv]
            };
        }
    }

    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
    true
}

/// **Minimize Stretch / UV Relax**: iteratively relaxes unpinned Corner UVs per island via
/// Symmetric-Dirichlet SLIM relaxation (preserving island bounds, area, and seams!).
pub fn uv_relax_minimize_stretch(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    iterations: u32,
) -> u32 {
    crate::uv_ext::uv_relax_corner_islands(geom, attrs, dirty, iterations)
}

/// Tight Skyline Bottom-Left UV Packer with 90-degree island rotation & binary-search scale maximization.
/// Guarantees exact inter-island UV `margin` and fills `[0..usable_w] × [0..usable_h]` tightly with zero giant top/right gaps!
pub(crate) fn pack_boxes_tight(
    dims: &[(f32, f32)],
    margin: f32,
    usable_w: f32,
    usable_h: f32,
) -> (Vec<(f32, f32, bool)>, f32) {
    let n = dims.len();
    if n == 0 {
        return (Vec::new(), 1.0);
    }
    let m = margin.max(0.0);
    let mut order: Vec<usize> = (0..n).collect();
    // Sort by longest side descending (tie-break by area descending) for tightest skyline fill.
    order.sort_by(|&a, &b| {
        let la = dims[a].0.max(dims[a].1);
        let lb = dims[b].0.max(dims[b].1);
        lb.partial_cmp(&la)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| (dims[b].0 * dims[b].1).partial_cmp(&(dims[a].0 * dims[a].1)).unwrap_or(std::cmp::Ordering::Equal))
    });

    #[inline(always)]
    fn push_sky_merged(dst: &mut Vec<(f32, f32, f32)>, seg: (f32, f32, f32)) {
        if let Some(last) = dst.last_mut()
            && (last.2 - seg.2).abs() < 1e-6
        {
            last.1 += seg.1;
            return;
        }
        dst.push(seg);
    }

    // Try packing all boxes scaled by `scale` inside `usable_w × usable_h` with exact UV margin `m`.
    // Reuses scratch buffers across all binary-search iterations (zero per-step allocations) and rebuilds
    // the skyline in one O(|sky|) pass with inline equal-height merging.
    // For high island counts (`n > 256`), use an O(N) row-shelf packer so UV packing never hangs in O(N²).
    let bin_w = usable_w + m;
    let bin_h = usable_h + m;
    let mut sky: Vec<(f32, f32, f32)> = Vec::with_capacity(if n <= 256 { n.min(64) + 4 } else { 0 });
    let mut next_sky: Vec<(f32, f32, f32)> = Vec::with_capacity(if n <= 256 { n.min(64) + 4 } else { 0 });
    let mut try_pack = |scale: f32, out: &mut [(f32, f32, bool)]| -> bool {
        if n > 256 {
            let mut cur_x = 0.0f32;
            let mut cur_y = 0.0f32;
            let mut row_h = 0.0f32;
            for &idx in &order {
                let (rw0, rh0) = dims[idx];
                let (bw, bh, rot) = if rw0 >= rh0 {
                    (rw0 * scale + m, rh0 * scale + m, false)
                } else {
                    (rh0 * scale + m, rw0 * scale + m, true)
                };
                if bw > bin_w + 1e-5 || bh > bin_h + 1e-5 {
                    return false;
                }
                if cur_x + bw > bin_w + 1e-5 {
                    cur_x = 0.0;
                    cur_y += row_h;
                    row_h = 0.0;
                }
                if cur_y + bh > bin_h + 1e-5 {
                    return false;
                }
                out[idx] = (cur_x, cur_y, rot);
                cur_x += bw;
                if bh > row_h {
                    row_h = bh;
                }
            }
            return true;
        }
        // Piecewise-constant skyline segments `(x, width, y)` covering `[0, bin_w]`.
        sky.clear();
        sky.push((0.0, bin_w, 0.0));

        for &idx in &order {
            let (rw0, rh0) = dims[idx];
            let cand_orients = [
                (rw0 * scale + m, rh0 * scale + m, false),
                (rh0 * scale + m, rw0 * scale + m, true),
            ];
            let mut best_y = f32::INFINITY;
            let mut best_x = 0.0f32;
            let mut best_si = usize::MAX;
            let mut best_w = 0.0f32;
            let mut best_h = 0.0f32;
            let mut best_rot = false;

            for &(bw, bh, rot) in &cand_orients {
                if bw > bin_w + 1e-5 || bh > bin_h + 1e-5 {
                    continue;
                }
                for si in 0..sky.len() {
                    let sx = sky[si].0;
                    if sx + bw > bin_w + 1e-5 {
                        break;
                    }
                    let mut max_y = sky[si].2;
                    let mut rem = bw;
                    let mut k = si;
                    let max_allowed_y = (best_y + 1e-6).min(bin_h + 1e-5) - bh;
                    while rem > 1e-6 && k < sky.len() {
                        max_y = max_y.max(sky[k].2);
                        if max_y > max_allowed_y {
                            break;
                        }
                        rem -= sky[k].1;
                        k += 1;
                    }
                    if rem > 1e-4 {
                        continue;
                    }
                    let top_y = max_y + bh;
                    if top_y <= bin_h + 1e-5 && (top_y < best_y - 1e-6 || ((top_y - best_y).abs() <= 1e-6 && sx < best_x)) {
                        best_y = top_y;
                        best_x = sx;
                        best_si = si;
                        best_w = bw;
                        best_h = bh;
                        best_rot = rot;
                    }
                }
            }
            if best_si == usize::MAX {
                return false;
            }
            let place_y = best_y - best_h;
            out[idx] = (best_x, place_y, best_rot);

            // Rebuild skyline in one O(|sky|) pass with inline adjacent equal-height merging.
            let end_x = best_x + best_w;
            next_sky.clear();
            for &seg in &sky[..best_si] {
                push_sky_merged(&mut next_sky, seg);
            }
            push_sky_merged(&mut next_sky, (best_x, best_w, best_y));
            let mut i = best_si;
            while i < sky.len() {
                let mut seg = sky[i];
                let seg_end = seg.0 + seg.1;
                if seg_end <= end_x + 1e-6 {
                    i += 1;
                    continue;
                }
                let overlap = end_x - seg.0;
                if overlap > 0.0 {
                    seg.0 += overlap;
                    seg.1 -= overlap;
                }
                push_sky_merged(&mut next_sky, seg);
                i += 1;
                break;
            }
            for &seg in &sky[i..] {
                push_sky_merged(&mut next_sky, seg);
            }
            std::mem::swap(&mut sky, &mut next_sky);
        }
        true
    };

    let area_sum: f32 = dims.iter().map(|&(w, h)| w * h).sum::<f32>().max(1e-10);
    let max_dim = dims.iter().map(|&(w, h)| w.min(h)).fold(1e-5f32, f32::max);
    let mut hi = ((usable_w * usable_h) / area_sum).sqrt().min(usable_w.max(usable_h) / max_dim);
    let mut lo = 0.0f32;
    let mut trial = vec![(0.0f32, 0.0f32, false); n];
    let mut best_placed = vec![(0.0f32, 0.0f32, false); n];
    let mut has_best = false;
    let mut best_scale = hi * 0.1;

    // Bracket upper bound safely if initial hi actually fits (e.g. single tiny box).
    if try_pack(hi, &mut trial) {
        std::mem::swap(&mut best_placed, &mut trial);
        has_best = true;
        best_scale = hi;
        lo = hi;
    } else {
        // Find a guaranteed feasible `lo` quickly.
        let mut s = hi * 0.5;
        for _ in 0..24 {
            if try_pack(s, &mut trial) {
                lo = s;
                std::mem::swap(&mut best_placed, &mut trial);
                has_best = true;
                best_scale = s;
                break;
            }
            hi = s;
            s *= 0.5;
        }
    }

    // 14 iterations of binary search -> < 0.01% of exact optimal packing scale!
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo + 1e-7 {
            break;
        }
        if try_pack(mid, &mut trial) {
            lo = mid;
            best_scale = mid;
            std::mem::swap(&mut best_placed, &mut trial);
            has_best = true;
        } else {
            hi = mid;
        }
    }

    if has_best {
        (best_placed, best_scale)
    } else {
        (vec![(0.0, 0.0, false); n], 1.0)
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vert_dist_sq(g: &GeometryStore, a: usize, b: usize) -> f32 {
    let dx = g.px[b] - g.px[a];
    let dy = g.py[b] - g.py[a];
    let dz = g.pz[b] - g.pz[a];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn tri_area_3d(g: &GeometryStore, a: usize, b: usize, c: usize) -> f32 {
    let e1 = [g.px[b] - g.px[a], g.py[b] - g.py[a], g.pz[b] - g.pz[a]];
    let e2 = [g.px[c] - g.px[a], g.py[c] - g.py[a], g.pz[c] - g.pz[a]];
    let cx = e1[1] * e2[2] - e1[2] * e2[1];
    let cy = e1[2] * e2[0] - e1[0] * e2[2];
    let cz = e1[0] * e2[1] - e1[1] * e2[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

#[inline]
fn tangent_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t = [n[1] * ref_v[2] - n[2] * ref_v[1], n[2] * ref_v[0] - n[0] * ref_v[2], n[0] * ref_v[1] - n[1] * ref_v[0]];
    let tl = dot3(t, t).sqrt().max(1e-12);
    let u = [t[0] / tl, t[1] / tl, t[2] / tl];
    let v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
    (u, v)
}
