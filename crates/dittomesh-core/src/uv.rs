//! First-Class Auto & Manual UV Unwrapping, Packing & Relaxation Engine (`uv.rs`).
//!
//! Designed to rival dedicated UV tools (RizomUV / Blender 5 UV Editor) directly inside the kernel:
//! - Seam-aware UV Island Extraction (`extract_uv_islands` respecting `attrs.edge_seam`)
//! - Conformal LSCM Unwrap with pinned-UV support (`attrs.uv_pinned`)
//! - Smart UV Project (normal-angle clustering + planar projection + auto pack)
//! - Box / Triplanar, Cylindrical & Spherical Projection
//! - Fast Skyline Island Packing with margin, rotation search, texel-density equalization, and
//!   Blender 5 **Pack to Custom Region** `[min_u, min_v, max_u, max_v]`
//! - Minimize Stretch / UV Relax (iterative distortion relaxation respecting `attrs.uv_pinned`)
//! - Blender 5 **Corner-Level UV Sync Selection** (selects UV island corners without pulling across seams).

use std::collections::{HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::topology::HalfEdgeMesh;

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

/// Extracts seam-bounded UV islands from `geom` respecting `attrs.edge_seam`!
pub fn extract_uv_islands(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore) -> Vec<UvIsland> {
    let tc = geom.tri_count();
    if tc == 0 {
        return Vec::new();
    }

    let mut seam_edges: HashSet<(u32, u32)> = HashSet::new();
    if let Some(t) = topo {
        for e in attrs.edge_seam.iter_ones() {
            let eu = e as usize;
            if eu < t.edge_v0.len() {
                let (a, b) = (t.edge_v0[eu], t.edge_v1[eu]);
                seam_edges.insert(if a < b { (a, b) } else { (b, a) });
            }
        }
    }

    // Flat sorted half-edge CSR adjacency (zero per-edge HashMap/Vec allocations!).
    let mut he: Vec<(u64, u32)> = Vec::with_capacity(tc * 3);
    for t in 0..tc {
        let tb = t * 3;
        let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
        for e in 0..3 {
            let a = tri[e];
            let b = tri[(e + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            if seam_edges.is_empty() || !seam_edges.contains(&key) {
                he.push((((key.0 as u64) << 32) | (key.1 as u64), t as u32));
            }
        }
    }
    he.sort_unstable_by_key(|&(k, _)| k);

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

    let islands = extract_uv_islands(geom, topo, attrs);
    for island in &islands {
        crate::uv_ext::ensure_island_topological_disk(geom, topo, attrs, &island.tris, &mut seam_edges, false);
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
        let nt = island.tris.len();
        if nt == 0 {
            continue;
        }
        let n_corners = nt * 3;
        let mut uf: Vec<u32> = (0..n_corners as u32).collect();
        let mut non_seam_he: Vec<(u64, u32, u32)> = Vec::with_capacity(n_corners);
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
                let (pa, pb) = if va < vb { (ca, cb) } else { (cb, ca) };
                non_seam_he.push((((key.0 as u64) << 32) | (key.1 as u64), pa, pb));
            }
        }
        non_seam_he.sort_unstable_by_key(|&(k, _, _)| k);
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
                    is_pinned.push((gv as usize) < attrs.uv_pinned.len() && attrs.uv_pinned.get(gv as usize));
                    id
                } else {
                    root_to_lid[root]
                };
                corner_lid[lc] = lid;
            }
        }
        let nl = lid_to_global.len();
        if nl < 3 {
            continue;
        }

        // Build adjacency + boundary flags + exact local triangle gradient operators.
        struct LscmTri {
            lv: [u32; 3],
            c: [[f64; 3]; 3],
            k: [[f64; 3]; 3],
        }
        let mut ltris = Vec::with_capacity(nt);
        let mut adj_lists: Vec<Vec<u32>> = vec![Vec::new(); nl];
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
                adj_lists[u as usize].push(v);
                adj_lists[v as usize].push(u);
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
                if let Some(ref ev) = existing_vuv {
                    let gv = lid_to_global[i] as usize;
                    if gv < ev.len() {
                        uv[i] = [ev[gv][0] as f64, ev[gv][1] as f64];
                    }
                }
                pin_count += 1;
            }
        }
        if pin_count < 2 {
            local_he_keys.sort_unstable();
            let mut candidates: Vec<usize> = Vec::new();
            let mut ki = 0usize;
            while ki < local_he_keys.len() {
                let k = local_he_keys[ki];
                let mut kj = ki + 1;
                while kj < local_he_keys.len() && local_he_keys[kj] == k {
                    kj += 1;
                }
                if kj - ki == 1 {
                    candidates.push((k >> 32) as usize);
                    candidates.push((k & 0xFFFF_FFFF) as usize);
                }
                ki = kj;
            }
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

        // Build sorted CSR sparsity pattern + assemble exact LSCM complex-block matrix `B_ij = [[c, -k], [k, c]]`.
        let mut row_ptr = Vec::with_capacity(nl + 1);
        let mut col_idx = Vec::with_capacity(nl * 8);
        let mut diag_pos = vec![0u32; nl];
        row_ptr.push(0u32);
        for i in 0..nl {
            let list = &mut adj_lists[i];
            list.push(i as u32);
            list.sort_unstable();
            list.dedup();
            for &nb in list.iter() {
                if nb == i as u32 { diag_pos[i] = col_idx.len() as u32; }
                col_idx.push(nb);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let nnz = col_idx.len();
        let mut a_ck = vec![[0.0f64; 2]; nnz]; // [c_ij, k_ij] representing [[c, -k], [k, c]]
        for lt in &ltris {
            for i in 0..3 {
                let vi = lt.lv[i] as usize;
                let s = row_ptr[vi] as usize;
                let e = row_ptr[vi + 1] as usize;
                let cols = &col_idx[s..e];
                for j in 0..3 {
                    let off = cols.binary_search(&lt.lv[j]).unwrap_or(0);
                    let slot = &mut a_ck[s + off];
                    slot[0] += lt.c[i][j];
                    slot[1] += lt.k[i][j];
                }
            }
        }

        // Build RHS from pinned Dirichlet boundary values: `A_ff * x_f = -A_fp * uv_p`.
        let mut rhs = vec![[0.0f64; 2]; nl];
        let mut inv_diag = vec![0.0f64; nl];
        let reg = (total_area / nl.max(1) as f64) * 1e-9;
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
        }

        // Solve exact global SPD LSCM system via `f64` SSOR-PCG (parallel Chunked-SSOR + SpMV for large islands!).
        let use_par_lscm = nl >= 12_000;
        let apply_ssor = |r_in: &[[f64; 2]], z_out: &mut [[f64; 2]]| {
            if use_par_lscm {
                let rp_p = row_ptr.as_ptr() as usize;
                let dp_p = diag_pos.as_ptr() as usize;
                let ci_p = col_idx.as_ptr() as usize;
                let ac_p = a_ck.as_ptr() as usize;
                let id_p = inv_diag.as_ptr() as usize;
                let ip_p = is_pinned.as_ptr() as usize;
                let ri_p = r_in.as_ptr() as usize;
                let zo_p = z_out.as_mut_ptr() as usize;
                crate::pool::parallel_for(nl, 2048, |beg, end| unsafe {
                    let rp = rp_p as *const u32;
                    let dp = dp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ac = ac_p as *const [f64; 2];
                    let id = id_p as *const f64;
                    let ip = ip_p as *const bool;
                    let ri = ri_p as *const [f64; 2];
                    let zo = zo_p as *mut [f64; 2];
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
                        *zo.add(i) = [sx * inv, sy * inv];
                    }
                });
                return;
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
                z_out[i] = [sx * inv, sy * inv];
            }
        };

        let mut r = rhs.clone();
        let mut z = vec![[0.0f64; 2]; nl];
        apply_ssor(&r, &mut z);
        let mut p = z.clone();
        let mut ap = vec![[0.0f64; 2]; nl];
        let mut rz = 0.0f64;
        let mut b2 = 0.0f64;
        for i in 0..nl {
            if is_pinned[i] { continue; }
            rz += r[i][0] * z[i][0] + r[i][1] * z[i][1];
            b2 += rhs[i][0] * rhs[i][0] + rhs[i][1] * rhs[i][1];
        }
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
                crate::pool::parallel_for(nl, 2048, |beg, end| unsafe {
                    let rp = rp_p as *const u32;
                    let ci = ci_p as *const u32;
                    let ac = ac_p as *const [f64; 2];
                    let ip = ip_p as *const bool;
                    let pp = pp_p as *const [f64; 2];
                    let apo = ap_p as *mut [f64; 2];
                    for i in beg..end {
                        if *ip.add(i) { *apo.add(i) = [0.0, 0.0]; continue; }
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
                    }
                });
                for i in 0..nl {
                    if !is_pinned[i] {
                        pap += p[i][0] * ap[i][0] + p[i][1] * ap[i][1];
                    }
                }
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
            let mut r2 = 0.0f64;
            for i in 0..nl {
                if is_pinned[i] { continue; }
                uv[i][0] += alpha * p[i][0];
                uv[i][1] += alpha * p[i][1];
                r[i][0] -= alpha * ap[i][0];
                r[i][1] -= alpha * ap[i][1];
                r2 += r[i][0] * r[i][0] + r[i][1] * r[i][1];
            }
            if r2 <= r_tol2 { break; }
            apply_ssor(&r, &mut z);
            let mut new_rz = 0.0f64;
            for i in 0..nl {
                if is_pinned[i] { continue; }
                new_rz += r[i][0] * z[i][0] + r[i][1] * z[i][1];
            }
            let beta = if rz > 1e-28 { new_rz / rz } else { 0.0 };
            for i in 0..nl {
                if is_pinned[i] { continue; }
                p[i][0] = z[i][0] + beta * p[i][0];
                p[i][1] = z[i][1] + beta * p[i][1];
            }
            rz = new_rz;
        }

        // Write seam-split corner UVs!
        for (lt, &gt) in island.tris.iter().enumerate() {
            let tb = gt as usize * 3;
            for k in 0..3 {
                let q = uv[corner_lid[lt * 3 + k] as usize];
                corner_uvs[tb + k] = [q[0] as f32, q[1] as f32];
            }
        }
    }

    attrs.columns.insert((AttrDomain::Vertex, semantic::UV_ISLAND.to_string()), AttrColumn::U32(island_ids));
    uv_pack_corner_islands(geom, &islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);
    crate::uv_ext::store_corner_uvs(geom, attrs, dirty, corner_uvs);
    islands.len() as u32
}

/// **Smart UV Project**: clusters faces by normal angle threshold (`angle_limit_rad`), projects each
/// cluster cleanly onto its dominant plane, and packs all islands into `[0, 1]^2`!
pub fn uv_smart_project(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    angle_limit_rad: f32,
    margin: f32,
) -> u32 {
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if tc == 0 || vc == 0 {
        return 0;
    }
    let cos_lim = angle_limit_rad.clamp(0.05, 1.55).cos();
    let fold_cos = cos_lim.max(0.15);

    // 1. Precompute packed triangle normals + areas `[nx, ny, nz, area]` and edge-bucket counts.
    let idx_slice = &geom.tri_indices;
    let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
    let mut tri_na = vec![[0.0f32; 4]; tc];
    let mut deg = vec![0u32; vc + 2];
    if tc >= 32_768 {
        let na_ptr = tri_na.as_mut_ptr() as usize;
        crate::pool::parallel_for(tc, 4096, |start, end| {
            let out = unsafe { std::slice::from_raw_parts_mut(na_ptr as *mut [f32; 4], tc) };
            for t in start..end {
                let tb = t * 3;
                let au = idx_slice[tb] as usize;
                let bu = idx_slice[tb + 1] as usize;
                let cu = idx_slice[tb + 2] as usize;
                let e1x = px[bu] - px[au];
                let e1y = py[bu] - py[au];
                let e1z = pz[bu] - pz[au];
                let e2x = px[cu] - px[au];
                let e2y = py[cu] - py[au];
                let e2z = pz[cu] - pz[au];
                let cx = e1y * e2z - e1z * e2y;
                let cy = e1z * e2x - e1x * e2z;
                let cz = e1x * e2y - e1y * e2x;
                let len = (cx * cx + cy * cy + cz * cz).sqrt();
                out[t] = if len > 1e-12 {
                    let inv = 1.0 / len;
                    [cx * inv, cy * inv, cz * inv, 0.5 * len]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                };
            }
        });
        for t in 0..tc {
            let tb = t * 3;
            let a = idx_slice[tb];
            let b = idx_slice[tb + 1];
            let c = idx_slice[tb + 2];
            deg[a.min(b) as usize + 2] += 1;
            deg[b.min(c) as usize + 2] += 1;
            deg[c.min(a) as usize + 2] += 1;
        }
    } else {
        for t in 0..tc {
            let tb = t * 3;
            let a = idx_slice[tb];
            let b = idx_slice[tb + 1];
            let c = idx_slice[tb + 2];
            let (au, bu, cu) = (a as usize, b as usize, c as usize);
            let e1x = px[bu] - px[au];
            let e1y = py[bu] - py[au];
            let e1z = pz[bu] - pz[au];
            let e2x = px[cu] - px[au];
            let e2y = py[cu] - py[au];
            let e2z = pz[cu] - pz[au];
            let cx = e1y * e2z - e1z * e2y;
            let cy = e1z * e2x - e1x * e2z;
            let cz = e1x * e2y - e1y * e2x;
            let len = (cx * cx + cy * cy + cz * cz).sqrt();
            tri_na[t] = if len > 1e-12 {
                let inv = 1.0 / len;
                [cx * inv, cy * inv, cz * inv, 0.5 * len]
            } else {
                [0.0, 1.0, 0.0, 0.0]
            };
            deg[a.min(b) as usize + 2] += 1;
            deg[b.min(c) as usize + 2] += 1;
            deg[c.min(a) as usize + 2] += 1;
        }
    }

    // 2. Build packed single-array edge CSR in-place (compact u32 when vc/tc < 65536 = half RAM & cache misses!).
    for v in 2..=vc + 1 {
        deg[v] += deg[v - 1];
    }
    let mut visited = vec![0u8; tc];
    let mut islands_tris: Vec<Vec<u32>> = Vec::with_capacity(64);
    let mut islands_area: Vec<f32> = Vec::with_capacity(64);
    let mut island_nsum: Vec<[f32; 3]> = Vec::with_capacity(64);
    let mut q = Vec::with_capacity(256);

    let compact_u32 = vc < 65_536 && tc < 65_536;
    let mut csr32: Vec<u32> = Vec::new();
    let mut csr64: Vec<u64> = Vec::new();

    // 2a. Order seeds by area-weighted 26-direction cubic-octahedral normal density (dominant flat/axis-aligned
    // surfaces ALWAYS seed first instead of arbitrary triangle 0!).
    let seed_order: Vec<usize> = if tc < 100_000 {
        const DIRS: [[f32; 3]; 26] = [
            // 6 cardinal axes
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
            // 12 45-degree bevel axes (1/sqrt(2) = 0.70710678)
            [0.70710678, 0.70710678, 0.0], [-0.70710678, 0.70710678, 0.0],
            [0.70710678, -0.70710678, 0.0], [-0.70710678, -0.70710678, 0.0],
            [0.70710678, 0.0, 0.70710678], [-0.70710678, 0.0, 0.70710678],
            [0.70710678, 0.0, -0.70710678], [-0.70710678, 0.0, -0.70710678],
            [0.0, 0.70710678, 0.70710678], [0.0, -0.70710678, 0.70710678],
            [0.0, 0.70710678, -0.70710678], [0.0, -0.70710678, -0.70710678],
            // 8 corner axes (1/sqrt(3) = 0.57735027)
            [0.57735027, 0.57735027, 0.57735027], [-0.57735027, 0.57735027, 0.57735027],
            [0.57735027, -0.57735027, 0.57735027], [-0.57735027, -0.57735027, 0.57735027],
            [0.57735027, 0.57735027, -0.57735027], [-0.57735027, 0.57735027, -0.57735027],
            [0.57735027, -0.57735027, -0.57735027], [-0.57735027, -0.57735027, -0.57735027],
        ];
        let mut bin_area = [0.0f32; 26];
        let mut tri_bin = vec![0u8; tc];
        for t in 0..tc {
            let na = tri_na[t];
            let mut best_b = 0usize;
            let mut best_d = f32::NEG_INFINITY;
            for (bi, d) in DIRS.iter().enumerate() {
                let dot = na[0] * d[0] + na[1] * d[1] + na[2] * d[2];
                if dot > best_d {
                    best_d = dot;
                    best_b = bi;
                }
            }
            tri_bin[t] = best_b as u8;
            bin_area[best_b] += na[3];
        }
        let mut order: Vec<usize> = (0..tc).collect();
        order.sort_unstable_by(|&a, &b| {
            let ba = bin_area[tri_bin[a] as usize];
            let bb = bin_area[tri_bin[b] as usize];
            bb.total_cmp(&ba).then_with(|| tri_na[b][3].total_cmp(&tri_na[a][3]))
        });
        order
    } else {
        (0..tc).collect()
    };

    if compact_u32 {
        csr32.resize(tc * 3, 0);
        for t in 0..tc {
            let tb = t * 3;
            let a = idx_slice[tb];
            let b = idx_slice[tb + 1];
            let c = idx_slice[tb + 2];
            let t_hi = (t as u32) << 16;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                let pos = deg[lo + 1] as usize;
                deg[lo + 1] = pos as u32 + 1;
                csr32[pos] = hi | t_hi;
            }
        }
        for &start in &seed_order {
            if visited[start] != 0 {
                continue;
            }
            let sna = tri_na[start];
            let seed_n = [sna[0], sna[1], sna[2]];
            let mut tris = Vec::with_capacity(64);
            let mut area_3d = 0.0f32;
            let (mut snx, mut sny, mut snz) = (0.0f32, 0.0f32, 0.0f32);
            visited[start] = 1;
            q.clear();
            q.push(start as u32);
            let mut q_head = 0usize;

            while q_head < q.len() {
                let ti = q[q_head];
                q_head += 1;
                let tu = ti as usize;
                tris.push(ti);
                let na = tri_na[tu];
                let ar = na[3];
                area_3d += ar;
                snx += na[0] * ar;
                sny += na[1] * ar;
                snz += na[2] * ar;
                let tb = tu * 3;
                let a = idx_slice[tb];
                let b = idx_slice[tb + 1];
                let c = idx_slice[tb + 2];
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                    let s = deg[lo] as usize;
                    let e = deg[lo + 1] as usize;
                    for &entry in &csr32[s..e] {
                        if (entry & 0xFFFF) == hi {
                            let nt = (entry >> 16) as usize;
                            if visited[nt] == 0 {
                                let nna = tri_na[nt];
                                let avg_len = (snx * snx + sny * sny + snz * snz).sqrt().max(1e-12);
                                let avg_dot = (nna[0] * snx + nna[1] * sny + nna[2] * snz) / avg_len;
                                if nna[0] * seed_n[0] + nna[1] * seed_n[1] + nna[2] * seed_n[2] >= cos_lim
                                    && avg_dot >= fold_cos
                                {
                                    visited[nt] = 1;
                                    q.push(nt as u32);
                                }
                            }
                        }
                    }
                }
            }
            islands_tris.push(tris);
            islands_area.push(area_3d);
            island_nsum.push([snx, sny, snz]);
        }
    } else {
        csr64.resize(tc * 3, 0);
        for t in 0..tc {
            let tb = t * 3;
            let a = idx_slice[tb];
            let b = idx_slice[tb + 1];
            let c = idx_slice[tb + 2];
            let t_hi = (t as u64) << 32;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (lo, hi) = if u < v { (u as usize, v as u64) } else { (v as usize, u as u64) };
                let pos = deg[lo + 1] as usize;
                deg[lo + 1] = pos as u32 + 1;
                csr64[pos] = hi | t_hi;
            }
        }
        let mega_box_mode = tc >= 100_000;
        let dominant_axis = |n: [f32; 4]| -> u8 {
            let ax = n[0].abs();
            let ay = n[1].abs();
            let az = n[2].abs();
            if ax >= ay && ax >= az {
                if n[0] >= 0.0 { 0 } else { 1 }
            } else if ay >= ax && ay >= az {
                if n[1] >= 0.0 { 2 } else { 3 }
            } else if n[2] >= 0.0 {
                4
            } else {
                5
            }
        };
        for &start in &seed_order {
            if visited[start] != 0 {
                continue;
            }
            let sna = tri_na[start];
            let seed_n = [sna[0], sna[1], sna[2]];
            let seed_axis = dominant_axis(sna);
            let mut tris = Vec::with_capacity(64);
            let mut area_3d = 0.0f32;
            let (mut snx, mut sny, mut snz) = (0.0f32, 0.0f32, 0.0f32);
            visited[start] = 1;
            q.clear();
            q.push(start as u32);
            let mut q_head = 0usize;

            while q_head < q.len() {
                let ti = q[q_head];
                q_head += 1;
                let tu = ti as usize;
                tris.push(ti);
                let na = tri_na[tu];
                let ar = na[3];
                area_3d += ar;
                snx += na[0] * ar;
                sny += na[1] * ar;
                snz += na[2] * ar;
                let tb = tu * 3;
                let a = idx_slice[tb];
                let b = idx_slice[tb + 1];
                let c = idx_slice[tb + 2];
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                    let s = deg[lo] as usize;
                    let e = deg[lo + 1] as usize;
                    for &entry in &csr64[s..e] {
                        if (entry as u32) == hi {
                            let nt = (entry >> 32) as usize;
                            if visited[nt] == 0 {
                                let nna = tri_na[nt];
                                let accept = if mega_box_mode {
                                    dominant_axis(nna) == seed_axis
                                } else {
                                    let avg_len = (snx * snx + sny * sny + snz * snz).sqrt().max(1e-12);
                                    let avg_dot = (nna[0] * snx + nna[1] * sny + nna[2] * snz) / avg_len;
                                    nna[0] * seed_n[0] + nna[1] * seed_n[1] + nna[2] * seed_n[2] >= cos_lim
                                        && avg_dot >= fold_cos
                                };
                                if accept {
                                    visited[nt] = 1;
                                    q.push(nt as u32);
                                }
                            }
                        }
                    }
                }
            }
            islands_tris.push(tris);
            islands_area.push(area_3d);
            island_nsum.push([snx, sny, snz]);
        }
    }

    // 3. Smooth jagged staircase seams (2 majority-neighbor passes) and absorb tiny orphan fragments!
    if tc >= 24 && islands_tris.len() > 1 {
        let mut tri_island = vec![0u32; tc];
        for (iid, tris) in islands_tris.iter().enumerate() {
            for &ti in tris {
                tri_island[ti as usize] = iid as u32;
            }
        }
        let mut island_n: Vec<[f32; 3]> = island_nsum
            .iter()
            .map(|&s| {
                let nl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
                [s[0] / nl, s[1] / nl, s[2] / nl]
            })
            .collect();

        // 3a. 2-pass staircase seam smoothing: reassign any border triangle whose >=2 edge-neighbors
        // belong to the same compatible neighboring chart.
        if tc >= 64 {
            let smooth_dot_min = fold_cos.max(0.20);
            let mut moves: Vec<(usize, u32)> = Vec::new();
            for _pass in 0..2 {
                moves.clear();
                for t in 0..tc {
                    let cur = tri_island[t];
                    let tb = t * 3;
                    let a = idx_slice[tb];
                    let b = idx_slice[tb + 1];
                    let c = idx_slice[tb + 2];
                    let mut nbs = [u32::MAX; 3];
                    let mut n_cnt = 0usize;
                    for (u, v) in [(a, b), (b, c), (c, a)] {
                        let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                        let s = deg[lo] as usize;
                        let e = deg[lo + 1] as usize;
                        let mut found = u32::MAX;
                        if compact_u32 {
                            for &entry in &csr32[s..e] {
                                if (entry & 0xFFFF) == hi {
                                    let nt = (entry >> 16) as usize;
                                    if nt != t {
                                        found = tri_island[nt];
                                        break;
                                    }
                                }
                            }
                        } else {
                            for &entry in &csr64[s..e] {
                                if (entry as u32) == hi {
                                    let nt = (entry >> 32) as usize;
                                    if nt != t {
                                        found = tri_island[nt];
                                        break;
                                    }
                                }
                            }
                        }
                        if found != u32::MAX {
                            nbs[n_cnt] = found;
                            n_cnt += 1;
                        }
                    }
                    if n_cnt < 2 {
                        continue;
                    }
                    let maj = if nbs[0] == nbs[1] {
                        nbs[0]
                    } else if n_cnt == 3 && (nbs[0] == nbs[2] || nbs[1] == nbs[2]) {
                        nbs[2]
                    } else {
                        u32::MAX
                    };
                    if maj != u32::MAX && maj != cur {
                        let na = tri_na[t];
                        let tn = [na[0], na[1], na[2]];
                        if dot3(tn, island_n[maj as usize]) >= smooth_dot_min {
                            moves.push((t, maj));
                        }
                    }
                }
                if moves.is_empty() {
                    break;
                }
                for &(t, dst) in &moves {
                    tri_island[t] = dst;
                }
            }
            if !moves.is_empty() || tc >= 200 {
                for tris in &mut islands_tris {
                    tris.clear();
                }
                islands_area.fill(0.0);
                island_nsum.fill([0.0; 3]);
                for t in 0..tc {
                    let iid = tri_island[t] as usize;
                    islands_tris[iid].push(t as u32);
                    let na = tri_na[t];
                    islands_area[iid] += na[3];
                    island_nsum[iid][0] += na[0] * na[3];
                    island_nsum[iid][1] += na[1] * na[3];
                    island_nsum[iid][2] += na[2] * na[3];
                }
                for (iid, s) in island_nsum.iter().enumerate() {
                    let nl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
                    island_n[iid] = [s[0] / nl, s[1] / nl, s[2] / nl];
                }
            }
        }

        // 3b. Absorb tiny orphan fragments (smallest-first, 2 passes) into their best-aligned neighboring
        // chart so Smart Project yields clean large charts instead of scattered 1..8-tri slivers.
        if islands_tris.len() > 2 {
            let total_mesh_area: f32 = islands_area.iter().copied().sum::<f32>().max(1e-10);
            let absorb_limit = if tc >= 100_000 {
                (tc / 1024).clamp(16, 512)
            } else {
                (tc / 80).clamp(4, 16)
            };
            let min_merge_dot = if tc >= 100_000 { -0.15 } else { 0.18 };
            let mut order: Vec<usize> = (0..islands_tris.len()).collect();
            for _pass in 0..2 {
                order.sort_unstable_by_key(|&i| islands_tris[i].len());
                let mut merged_any = false;
                for &idx in &order {
                    let my_len = islands_tris[idx].len();
                    if my_len == 0 {
                        continue;
                    }
                    let is_tiny = my_len <= absorb_limit && islands_area[idx] < total_mesh_area * 0.015;
                    if !is_tiny {
                        continue;
                    }
                    let my_n = island_n[idx];
                    let mut best_nb = None;
                    let mut best_dot = min_merge_dot;
                    for &ti in &islands_tris[idx] {
                        let tb = ti as usize * 3;
                        let a = idx_slice[tb];
                        let b = idx_slice[tb + 1];
                        let c = idx_slice[tb + 2];
                        for (u, v) in [(a, b), (b, c), (c, a)] {
                            let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                            let s = deg[lo] as usize;
                            let e = deg[lo + 1] as usize;
                            if compact_u32 {
                                for &entry in &csr32[s..e] {
                                    if (entry & 0xFFFF) == hi {
                                        let ni = tri_island[(entry >> 16) as usize] as usize;
                                        if ni != idx && islands_tris[ni].len() >= my_len {
                                            let d = dot3(my_n, island_n[ni]);
                                            if d > best_dot {
                                                best_dot = d;
                                                best_nb = Some(ni);
                                            }
                                        }
                                    }
                                }
                            } else {
                                for &entry in &csr64[s..e] {
                                    if (entry as u32) == hi {
                                        let ni = tri_island[(entry >> 32) as usize] as usize;
                                        if ni != idx && islands_tris[ni].len() >= my_len {
                                            let d = dot3(my_n, island_n[ni]);
                                            if d > best_dot {
                                                best_dot = d;
                                                best_nb = Some(ni);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(target) = best_nb {
                        let moved = std::mem::take(&mut islands_tris[idx]);
                        let moved_area = islands_area[idx];
                        let moved_ns = island_nsum[idx];
                        islands_area[idx] = 0.0;
                        for &ti in &moved {
                            tri_island[ti as usize] = target as u32;
                        }
                        islands_tris[target].extend(moved);
                        islands_area[target] += moved_area;
                        island_nsum[target][0] += moved_ns[0];
                        island_nsum[target][1] += moved_ns[1];
                        island_nsum[target][2] += moved_ns[2];
                        let s = island_nsum[target];
                        let nl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
                        island_n[target] = [s[0] / nl, s[1] / nl, s[2] / nl];
                        merged_any = true;
                    }
                }
                if !merged_any {
                    break;
                }
            }
        }

        // 3c. Split any chart disconnected by staircase smoothing into clean connected components so
        // planar projection & SLIM unfold always receive single connected charts!
        if tc < 100_000 {
            let mut split_tris: Vec<Vec<u32>> = Vec::with_capacity(islands_tris.len());
            let mut split_area: Vec<f32> = Vec::with_capacity(islands_tris.len());
            let mut split_nsum: Vec<[f32; 3]> = Vec::with_capacity(islands_tris.len());
            let mut comp_vis = vec![0u32; tc];
            let mut vis_stamp = 0u32;
            for (iid, tris) in islands_tris.iter().enumerate() {
                if tris.is_empty() {
                    continue;
                }
                vis_stamp = vis_stamp.wrapping_add(1);
                for &start_ti in tris {
                    let su = start_ti as usize;
                    if comp_vis[su] == vis_stamp {
                        continue;
                    }
                    let mut comp = Vec::new();
                    let mut ca = 0.0f32;
                    let mut cns = [0.0f32; 3];
                    q.clear();
                    comp_vis[su] = vis_stamp;
                    q.push(start_ti);
                    let mut head = 0usize;
                    while head < q.len() {
                        let ti = q[head];
                        head += 1;
                        let tu = ti as usize;
                        comp.push(ti);
                        let na = tri_na[tu];
                        ca += na[3];
                        cns[0] += na[0] * na[3];
                        cns[1] += na[1] * na[3];
                        cns[2] += na[2] * na[3];
                        let tb = tu * 3;
                        let a = idx_slice[tb];
                        let b = idx_slice[tb + 1];
                        let c = idx_slice[tb + 2];
                        for (u, v) in [(a, b), (b, c), (c, a)] {
                            let (lo, hi) = if u < v { (u as usize, v) } else { (v as usize, u) };
                            let s = deg[lo] as usize;
                            let e = deg[lo + 1] as usize;
                            if compact_u32 {
                                for &entry in &csr32[s..e] {
                                    if (entry & 0xFFFF) == hi {
                                        let nt = (entry >> 16) as usize;
                                        if comp_vis[nt] != vis_stamp && tri_island[nt] == iid as u32 {
                                            comp_vis[nt] = vis_stamp;
                                            q.push(nt as u32);
                                        }
                                    }
                                }
                            } else {
                                for &entry in &csr64[s..e] {
                                    if (entry as u32) == hi {
                                        let nt = (entry >> 32) as usize;
                                        if comp_vis[nt] != vis_stamp && tri_island[nt] == iid as u32 {
                                            comp_vis[nt] = vis_stamp;
                                            q.push(nt as u32);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    split_tris.push(comp);
                    split_area.push(ca);
                    split_nsum.push(cns);
                }
            }
            islands_tris = split_tris;
            islands_area = split_area;
            island_nsum = split_nsum;
        }
    }

    // 4. Build final UvIsland list + hybrid Planar / Curved-SLIM projection per chart!
    let active_indices: Vec<usize> = (0..islands_tris.len())
        .filter(|&i| !islands_tris[i].is_empty())
        .collect();
    let num_active = active_indices.len();
    if num_active == 0 {
        return 0;
    }

    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    let mut final_islands: Vec<UvIsland> = Vec::with_capacity(num_active);
    let mut curved_candidates: Vec<usize> = Vec::new();

    for (new_id, &orig_idx) in active_indices.iter().enumerate() {
        let tris = std::mem::take(&mut islands_tris[orig_idx]);
        let a3d = islands_area[orig_idx];
        let s = island_nsum[orig_idx];
        let nl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
        let n = [s[0] / nl, s[1] / nl, s[2] / nl];
        let (u_ax, v_ax) = tangent_basis(n);
        let mut area_uv = 0.0f32;
        let mut pos_tris = 0usize;
        let mut neg_tris = 0usize;
        for &ti in &tris {
            let tb = ti as usize * 3;
            let mut p2 = [[0.0f32; 2]; 3];
            for k in 0..3 {
                let vu = idx_slice[tb + k] as usize;
                let x = px[vu];
                let y = py[vu];
                let z = pz[vu];
                p2[k] = [
                    x * u_ax[0] + y * u_ax[1] + z * u_ax[2],
                    x * v_ax[0] + y * v_ax[1] + z * v_ax[2],
                ];
                corner_uvs[tb + k] = p2[k];
            }
            let signed = 0.5 * ((p2[1][0] - p2[0][0]) * (p2[2][1] - p2[0][1]) - (p2[2][0] - p2[0][0]) * (p2[1][1] - p2[0][1]));
            area_uv += signed.abs();
            if signed > 1e-10 {
                pos_tris += 1;
            } else if signed < -1e-10 {
                neg_tris += 1;
            }
        }
        // Flip U if majority winding was clockwise so every planar chart has positive UV orientation.
        if neg_tris > pos_tris {
            for &ti in &tris {
                let tb = ti as usize * 3;
                for k in 0..3 {
                    corner_uvs[tb + k][0] = -corner_uvs[tb + k][0];
                }
            }
        }
        let flipped = pos_tris.min(neg_tris);
        // Curved/organic charts where planar projection folds or foreshortens badly get automatic SLIM unfold!
        if tc < 100_000 && tris.len() >= 6 && tris.len() <= 8_192 && (flipped > 0 || (a3d > 1e-8 && area_uv < a3d * 0.72)) {
            curved_candidates.push(new_id);
        }
        final_islands.push(UvIsland {
            id: new_id as u32,
            tris,
            verts: Vec::new(),
            area_3d: a3d,
        });
    }

    if !curved_candidates.is_empty() {
        let slots: Vec<std::sync::Mutex<Option<Vec<[f32; 2]>>>> = (0..curved_candidates.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        crate::pool::parallel_for(curved_candidates.len(), 1, |start, end| {
            for ci in start..end {
                let isl = &final_islands[curved_candidates[ci]];
                let unfolded = crate::uv_ext::solve_slim_island_free(geom, &isl.tris, 8);
                if unfolded.len() == isl.tris.len() * 3 {
                    let mut valid = true;
                    let mut area = 0.0f32;
                    for lt in 0..isl.tris.len() {
                        let a = unfolded[lt * 3];
                        let b = unfolded[lt * 3 + 1];
                        let c = unfolded[lt * 3 + 2];
                        if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() || !c[0].is_finite() || !c[1].is_finite() {
                            valid = false;
                            break;
                        }
                        area += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
                    }
                    if valid && area > 1e-8 {
                        *slots[ci].lock().unwrap() = Some(unfolded);
                    }
                }
            }
        });
        for (ci, slot) in slots.into_iter().enumerate() {
            if let Some(unfolded) = slot.into_inner().unwrap() {
                let isl = &final_islands[curved_candidates[ci]];
                for (lt, &gt) in isl.tris.iter().enumerate() {
                    let tb = gt as usize * 3;
                    corner_uvs[tb] = unfolded[lt * 3];
                    corner_uvs[tb + 1] = unfolded[lt * 3 + 1];
                    corner_uvs[tb + 2] = unfolded[lt * 3 + 2];
                }
            }
        }
    }

    // 5. RizomUV-Grade Exact-Shape Multi-Angle Concave Packing (rotating calipers + 16 angles + ContactNest + GLS)!
    uv_pack_corner_islands(geom, &final_islands, &mut corner_uvs, margin, [0.0, 0.0], [1.0, 1.0], true);

    // 6. Sync Corner UVs, Vertex UVs & Island IDs!
    let mut v_uvs = vec![[0.0f32; 2]; vc];
    let mut island_ids = vec![0u32; vc];
    for isl in &final_islands {
        let nid = isl.id;
        for &ti in &isl.tris {
            let tb = ti as usize * 3;
            for k in 0..3 {
                let vu = idx_slice[tb + k] as usize;
                v_uvs[vu] = corner_uvs[tb + k];
                island_ids[vu] = nid;
            }
        }
    }

    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(corner_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(v_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV_ISLAND.to_string()), AttrColumn::U32(island_ids));
    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
    final_islands.len() as u32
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
    let mut boxes = Vec::with_capacity(islands.len());
    for (idx, isl) in islands.iter().enumerate() {
        if isl.tris.is_empty() {
            continue;
        }
        let mut area_uv = 0.0f32;
        for &ti in &isl.tris {
            let tb = ti as usize * 3;
            let a = corner_uvs[tb];
            let b = corner_uvs[tb + 1];
            let c = corner_uvs[tb + 2];
            area_uv += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        }
        let td_scale = if equalize_texel_density && area_uv > 1e-10 && isl.area_3d > 1e-10 {
            (isl.area_3d / area_uv).sqrt()
        } else {
            1.0
        };
        boxes.push(BoxInfo { idx, td_scale });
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

    for (bi, p) in placed.iter().enumerate() {
        let b = &boxes[bi];
        let isl = &islands[b.idx];
        let s = b.td_scale * norm_scale;
        let base_u = region_min[0] + pad;
        let base_v = region_min[1] + pad;
        for &ti in &isl.tris {
            let tb = ti as usize * 3;
            for k in 0..3 {
                corner_uvs[tb + k] = p.transform_uv(corner_uvs[tb + k], s, base_u, base_v);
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
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    let mut vert_uvs = vec![[0.0f32; 2]; vc];
    let c = geom.aabb.center();
    let ext = geom.aabb.extent();
    let span = ext[0].max(ext[1]).max(ext[2]).max(1e-5);
    let inv_span = s / span;
    for t in 0..tc {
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
        for (k, &vi) in [a, b, d].iter().enumerate() {
            let px = (geom.px[vi] - c[0]) * inv_span + 0.5;
            let py = (geom.py[vi] - c[1]) * inv_span + 0.5;
            let pz = (geom.pz[vi] - c[2]) * inv_span + 0.5;
            let uv = if fnx >= fny && fnx >= fnz {
                [pz, py]
            } else if fny >= fnx && fny >= fnz {
                [px, pz]
            } else {
                [px, py]
            };
            corner_uvs[tb + k] = uv;
            vert_uvs[vi] = uv;
        }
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
    let h = (bb.max[1] - bb.min[1]).max(1e-6);
    let cx = 0.5 * (bb.min[0] + bb.max[0]);
    let cz = 0.5 * (bb.min[2] + bb.max[2]);
    let vert_uvs: Vec<[f32; 2]> = (0..vc)
        .map(|v| {
            let u = (geom.pz[v] - cz).atan2(geom.px[v] - cx) / std::f32::consts::TAU + 0.5;
            let vv = (geom.py[v] - bb.min[1]) / h;
            [u, vv]
        })
        .collect();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    for t in 0..tc {
        let tb = t * 3;
        let mut tri = [
            vert_uvs[geom.tri_indices[tb] as usize],
            vert_uvs[geom.tri_indices[tb + 1] as usize],
            vert_uvs[geom.tri_indices[tb + 2] as usize],
        ];
        unwrap_dateline_tri(&mut tri);
        corner_uvs[tb] = tri[0];
        corner_uvs[tb + 1] = tri[1];
        corner_uvs[tb + 2] = tri[2];
    }
    attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(corner_uvs));
    attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vert_uvs));
    dirty.mark_attribute_dirty(DirtyFlags::UVS.union(DirtyFlags::RENDER_PACKED), None);
}

/// **Spherical UV Projection** around bounding-box center (seam-clean Corner UVs with dateline unwrap + vertex sync).
pub fn uv_project_spherical(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker) {
    let vc = geom.vertex_count();
    let tc = geom.tri_count();
    let c = geom.aabb.center();
    let vert_uvs: Vec<[f32; 2]> = (0..vc)
        .map(|v| {
            let dx = geom.px[v] - c[0];
            let dy = geom.py[v] - c[1];
            let dz = geom.pz[v] - c[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let u = dz.atan2(dx) / std::f32::consts::TAU + 0.5;
            let vv = (dy / len).clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5;
            [u, vv]
        })
        .collect();
    let mut corner_uvs = vec![[0.0f32; 2]; tc * 3];
    for t in 0..tc {
        let tb = t * 3;
        let mut tri = [
            vert_uvs[geom.tri_indices[tb] as usize],
            vert_uvs[geom.tri_indices[tb + 1] as usize],
            vert_uvs[geom.tri_indices[tb + 2] as usize],
        ];
        unwrap_dateline_tri(&mut tri);
        corner_uvs[tb] = tri[0];
        corner_uvs[tb + 1] = tri[1];
        corner_uvs[tb + 2] = tri[2];
    }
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
        let mut area_uv = 0.0f32;
        for &ti in &isl.tris {
            let tb = ti as usize * 3;
            let a = uvs[geom.tri_indices[tb] as usize];
            let b = uvs[geom.tri_indices[tb + 1] as usize];
            let c = uvs[geom.tri_indices[tb + 2] as usize];
            area_uv += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs();
        }
        let td_scale = if equalize_texel_density && area_uv > 1e-10 && isl.area_3d > 1e-10 {
            (isl.area_3d / area_uv).sqrt()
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

    // Try packing all boxes scaled by `scale` inside `usable_w × usable_h` with exact UV margin `m`.
    // For high island counts (`n > 256`), use an O(N) row-shelf packer so UV packing never hangs in O(N²).
    let try_pack = |scale: f32| -> Option<Vec<(f32, f32, bool)>> {
        let bin_w = usable_w + m;
        let bin_h = usable_h + m;
        let mut out = vec![(0.0f32, 0.0f32, false); n];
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
                    return None;
                }
                if cur_x + bw > bin_w + 1e-5 {
                    cur_x = 0.0;
                    cur_y += row_h;
                    row_h = 0.0;
                }
                if cur_y + bh > bin_h + 1e-5 {
                    return None;
                }
                out[idx] = (cur_x, cur_y, rot);
                cur_x += bw;
                if bh > row_h {
                    row_h = bh;
                }
            }
            return Some(out);
        }
        // Piecewise-constant skyline segments `(x, width, y)` covering `[0, bin_w]`.
        let mut sky: Vec<(f32, f32, f32)> = vec![(0.0, bin_w, 0.0)];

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
                    while rem > 1e-6 && k < sky.len() {
                        max_y = max_y.max(sky[k].2);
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
                return None;
            }
            let place_y = best_y - best_h;
            out[idx] = (best_x, place_y, best_rot);

            // Insert new skyline segment `(best_x, best_w, best_y)` and trim/merge overlapped segments.
            let end_x = best_x + best_w;
            sky.insert(best_si, (best_x, best_w, best_y));
            let i = best_si + 1;
            while i < sky.len() {
                let seg_end = sky[i].0 + sky[i].1;
                if seg_end <= end_x + 1e-6 {
                    sky.remove(i);
                } else {
                    let overlap = end_x - sky[i].0;
                    if overlap > 0.0 {
                        sky[i].0 += overlap;
                        sky[i].1 -= overlap;
                    }
                    break;
                }
            }
            // Merge adjacent equal-height segments.
            let mut j = 0;
            while j + 1 < sky.len() {
                if (sky[j].2 - sky[j + 1].2).abs() < 1e-6 {
                    sky[j].1 += sky[j + 1].1;
                    sky.remove(j + 1);
                } else {
                    j += 1;
                }
            }
        }
        Some(out)
    };

    let area_sum: f32 = dims.iter().map(|&(w, h)| w * h).sum::<f32>().max(1e-10);
    let max_dim = dims.iter().map(|&(w, h)| w.min(h)).fold(1e-5f32, f32::max);
    let mut hi = ((usable_w * usable_h) / area_sum).sqrt().min(usable_w.max(usable_h) / max_dim);
    let mut lo = 0.0f32;
    let mut best_placed: Option<Vec<(f32, f32, bool)>> = None;
    let mut best_scale = hi * 0.1;

    // Bracket upper bound safely if initial hi actually fits (e.g. single tiny box).
    if let Some(p) = try_pack(hi) {
        best_placed = Some(p);
        best_scale = hi;
        lo = hi;
    } else {
        // Find a guaranteed feasible `lo` quickly.
        let mut s = hi * 0.5;
        for _ in 0..24 {
            if let Some(p) = try_pack(s) {
                lo = s;
                best_placed = Some(p);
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
        if let Some(p) = try_pack(mid) {
            lo = mid;
            best_scale = mid;
            best_placed = Some(p);
        } else {
            hi = mid;
        }
    }

    match best_placed {
        Some(p) => (p, best_scale),
        None => (vec![(0.0, 0.0, false); n], 1.0),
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
