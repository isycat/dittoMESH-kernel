//! Rigging, Skin Weights, Weight Painting, and SIMD Linear-Blend / Dual-Quaternion Skinning.
//!
//! Designed so rigging & weight painting work natively on the exact same SoA vertex buffers
//! and PBVH spatial acceleration without a kernel rewrite.

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::zig_ffi::{BoneMat3x4, DualQuat, dm_zig_dqs_deform, dm_zig_lbs_deform};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinMode {
    LinearBlend = 0,
    DualQuaternion = 1,
}

/// Named bone / vertex group metadata + rest-pose SoA cache for real-time posed deformation.
#[derive(Debug, Clone, Default)]
pub struct SkinData {
    pub bone_names: Vec<String>,
    pub bone_parents: Vec<i32>,
    /// Rest-pose SoA copy (captured once when binding a rig so deformation never drifts).
    pub rest_px: Vec<f32>,
    pub rest_py: Vec<f32>,
    pub rest_pz: Vec<f32>,
    pub rest_nx: Vec<f32>,
    pub rest_ny: Vec<f32>,
    pub rest_nz: Vec<f32>,
}

impl SkinData {
    pub fn add_bone(&mut self, name: impl Into<String>, parent: i32) -> u16 {
        let id = self.bone_names.len() as u16;
        self.bone_names.push(name.into());
        self.bone_parents.push(parent);
        id
    }

    pub fn capture_rest_pose(&mut self, geom: &GeometryStore) {
        self.rest_px = geom.px.clone();
        self.rest_py = geom.py.clone();
        self.rest_pz = geom.pz.clone();
        self.rest_nx = geom.nx.clone();
        self.rest_ny = geom.ny.clone();
        self.rest_nz = geom.nz.clone();
    }

    /// Ensures the 4-influence skin attribute columns exist on `attrs` and returns mutable slices.
    pub fn ensure_weight_columns(attrs: &mut AttributeStore, vert_count: usize) {
        attrs.ensure_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrType::U16x4, vert_count);
        attrs.ensure_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrType::Vec4, vert_count);
    }

    /// Sets a vertex's weight for `bone_id`, inserting into top-4 influences and auto-normalizing.
    pub fn set_vertex_weight(
        attrs: &mut AttributeStore,
        vert_count: usize,
        vertex: u32,
        bone_id: u16,
        weight: f32,
    ) {
        Self::ensure_weight_columns(attrs, vert_count);
        let vi = vertex as usize;
        if vi >= vert_count {
            return;
        }
        let w_clamped = weight.clamp(0.0, 1.0);

        let mut indices = match attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            Some(AttrColumn::U16x4(v)) => v[vi],
            _ => [0; 4],
        };
        let mut weights = match attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            Some(AttrColumn::Vec4(v)) => v[vi],
            _ => [0.0; 4],
        };

        // Update existing slot or replace smallest weight slot.
        if let Some(pos) = indices.iter().position(|&b| b == bone_id && weights[0] + weights[1] + weights[2] + weights[3] > 0.0) {
            weights[pos] = w_clamped;
        } else {
            let mut min_slot = 0usize;
            for k in 1..4 {
                if weights[k] < weights[min_slot] {
                    min_slot = k;
                }
            }
            indices[min_slot] = bone_id;
            weights[min_slot] = w_clamped;
        }

        // Normalize sum to 1.0 when non-zero.
        let sum: f32 = weights.iter().sum();
        if sum > 1e-8 {
            let inv = 1.0 / sum;
            for w in &mut weights {
                *w *= inv;
            }
        }

        if let Some(AttrColumn::U16x4(v)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            v[vi] = indices;
        }
        if let Some(AttrColumn::Vec4(v)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            v[vi] = weights;
        }
    }

    /// Evaluates Linear Blend Skinning via Zig kernel over the mesh's rest pose -> live SoA buffers.
    pub fn evaluate_lbs(
        &self,
        geom: &mut GeometryStore,
        attrs: &AttributeStore,
        dirty: &mut DirtyTracker,
        bones: &[BoneMat3x4],
    ) -> bool {
        let n = geom.vertex_count();
        if n == 0 || self.rest_px.len() != n || bones.is_empty() {
            return false;
        }
        let (Some(AttrColumn::U16x4(idx)), Some(AttrColumn::Vec4(wts))) = (
            attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4),
            attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4),
        ) else {
            return false;
        };
        if idx.len() != n || wts.len() != n {
            return false;
        }
        // Guard against out-of-bounds bone indices (e.g. after deleting a bone from the skeleton).
        let max_bone = idx
            .iter()
            .zip(wts.iter())
            .flat_map(|(bi, bw)| (0..4).filter_map(|k| if bw[k] > 0.0 { Some(bi[k] as usize) } else { None }))
            .max()
            .unwrap_or(0);
        let padded_bones;
        let eff_bones: &[BoneMat3x4] = if max_bone >= bones.len() {
            let mut v = Vec::with_capacity(max_bone + 1);
            v.extend_from_slice(bones);
            v.resize(max_bone + 1, BoneMat3x4::IDENTITY);
            padded_bones = v;
            &padded_bones
        } else {
            bones
        };

        let rpx = self.rest_px.as_ptr() as usize;
        let rpy = self.rest_py.as_ptr() as usize;
        let rpz = self.rest_pz.as_ptr() as usize;
        let rnx = self.rest_nx.as_ptr() as usize;
        let rny = self.rest_ny.as_ptr() as usize;
        let rnz = self.rest_nz.as_ptr() as usize;
        let idx_p = idx.as_ptr() as usize;
        let wts_p = wts.as_ptr() as usize;
        let bones_p = eff_bones.as_ptr() as usize;
        let opx = geom.px.as_mut_ptr() as usize;
        let opy = geom.py.as_mut_ptr() as usize;
        let opz = geom.pz.as_mut_ptr() as usize;
        let onx = geom.nx.as_mut_ptr() as usize;
        let ony = geom.ny.as_mut_ptr() as usize;
        let onz = geom.nz.as_mut_ptr() as usize;

        let chunk = 4096usize;
        let num_chunks = n.div_ceil(chunk);
        parallel_for(num_chunks, 1, |beg, end| {
            for ci in beg..end {
                let s = ci * chunk;
                let c = (n - s).min(chunk);
                unsafe {
                    dm_zig_lbs_deform(
                        rpx as *const f32,
                        rpy as *const f32,
                        rpz as *const f32,
                        rnx as *const f32,
                        rny as *const f32,
                        rnz as *const f32,
                        idx_p as *const u16,
                        wts_p as *const f32,
                        bones_p as *const BoneMat3x4,
                        opx as *mut f32,
                        opy as *mut f32,
                        opz as *mut f32,
                        onx as *mut f32,
                        ony as *mut f32,
                        onz as *mut f32,
                        s,
                        c,
                    );
                }
            }
        });
        geom.recompute_aabb();
        dirty.mark_vertex_range(
            0,
            n as u32,
            DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED),
        );
        let _ = DirtyRange::new(0, n as u32);
        true
    }

    /// Evaluates Dual-Quaternion Skinning (volume-preserving) via Zig kernel over rest pose -> live SoA buffers.
    pub fn evaluate_dqs(
        &self,
        geom: &mut GeometryStore,
        attrs: &AttributeStore,
        dirty: &mut DirtyTracker,
        bones: &[DualQuat],
    ) -> bool {
        let n = geom.vertex_count();
        if n == 0 || self.rest_px.len() != n || bones.is_empty() {
            return false;
        }
        let (Some(AttrColumn::U16x4(idx)), Some(AttrColumn::Vec4(wts))) = (
            attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4),
            attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4),
        ) else {
            return false;
        };
        if idx.len() != n || wts.len() != n {
            return false;
        }
        let max_bone = idx
            .iter()
            .zip(wts.iter())
            .flat_map(|(bi, bw)| (0..4).filter_map(|k| if bw[k] > 0.0 { Some(bi[k] as usize) } else { None }))
            .max()
            .unwrap_or(0);
        let padded_bones;
        let eff_bones: &[DualQuat] = if max_bone >= bones.len() {
            let mut v = Vec::with_capacity(max_bone + 1);
            v.extend_from_slice(bones);
            v.resize(max_bone + 1, DualQuat::IDENTITY);
            padded_bones = v;
            &padded_bones
        } else {
            bones
        };

        let rpx = self.rest_px.as_ptr() as usize;
        let rpy = self.rest_py.as_ptr() as usize;
        let rpz = self.rest_pz.as_ptr() as usize;
        let rnx = self.rest_nx.as_ptr() as usize;
        let rny = self.rest_ny.as_ptr() as usize;
        let rnz = self.rest_nz.as_ptr() as usize;
        let idx_p = idx.as_ptr() as usize;
        let wts_p = wts.as_ptr() as usize;
        let bones_p = eff_bones.as_ptr() as usize;
        let opx = geom.px.as_mut_ptr() as usize;
        let opy = geom.py.as_mut_ptr() as usize;
        let opz = geom.pz.as_mut_ptr() as usize;
        let onx = geom.nx.as_mut_ptr() as usize;
        let ony = geom.ny.as_mut_ptr() as usize;
        let onz = geom.nz.as_mut_ptr() as usize;

        let chunk = 4096usize;
        let num_chunks = n.div_ceil(chunk);
        parallel_for(num_chunks, 1, |beg, end| {
            for ci in beg..end {
                let s = ci * chunk;
                let c = (n - s).min(chunk);
                unsafe {
                    dm_zig_dqs_deform(
                        rpx as *const f32,
                        rpy as *const f32,
                        rpz as *const f32,
                        rnx as *const f32,
                        rny as *const f32,
                        rnz as *const f32,
                        idx_p as *const u16,
                        wts_p as *const f32,
                        bones_p as *const DualQuat,
                        opx as *mut f32,
                        opy as *mut f32,
                        opz as *mut f32,
                        onx as *mut f32,
                        ony as *mut f32,
                        onz as *mut f32,
                        s,
                        c,
                    );
                }
            }
        });
        geom.recompute_aabb();
        dirty.mark_vertex_range(
            0,
            n as u32,
            DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED),
        );
        true
    }

    /// **True Baran & Popović (2007) Geodesic Bone Heat Automatic Weights**:
    /// 1. Builds an AVX2 `RayBvh` and raycasts line-of-sight visibility from every vertex to every bone segment
    ///    (so adjacent fingers/legs separated by air gaps NEVER bleed weights onto each other!).
    /// 2. Assembles the exact clamped cotangent Laplacian + heat diagonal `A = L_cot + diag(H)` (strict M-matrix!).
    /// 3. Solves `A * W_b = H * p_b` globally across all bones in parallel via `f64` SSOR-PCG!
    /// 4. Packs normalized top-4 bone influences into `SKIN_INDICES4` / `SKIN_WEIGHTS4`.
    pub fn compute_automatic_weights(
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        bone_segments: &[([f32; 3], [f32; 3])],
        smooth_iterations: u32,
    ) -> bool {
        let vc = geom.vertex_count();
        let tc = geom.tri_count();
        let nb = bone_segments.len();
        if vc == 0 || nb == 0 {
            return false;
        }
        geom.recompute_aabb();
        let diag = {
            let e = geom.aabb.extent();
            (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt().max(1e-4)
        };

        // 1. Build AVX2 BVH8 for exact line-of-sight bone visibility queries!
        let mut bvh = crate::ray_bvh::RayBvh::default();
        if tc > 0 {
            bvh.build(geom);
        }
        let use_vis = tc > 0 && bvh.valid;

        // 2. Determine nearest visible bone(s) and heat conductivity `h_v = 1 / d_min^2` per vertex in parallel!
        let mut h_diag = vec![0.0f64; vc];
        let mut target_bone = vec![u32::MAX; vc];
        let mut fallback_bone = vec![0u32; vc];
        let mut fallback_d2 = vec![f32::INFINITY; vc];

        let hd_p = h_diag.as_mut_ptr() as usize;
        let tb_p = target_bone.as_mut_ptr() as usize;
        let fb_p = fallback_bone.as_mut_ptr() as usize;
        let fd_p = fallback_d2.as_mut_ptr() as usize;
        let g_ref: &GeometryStore = geom;
        let bvh_ref = &bvh;
        let min_d2 = (diag * 1e-3) * (diag * 1e-3);

        parallel_for(vc, 512, |s, e| unsafe {
            let hd = hd_p as *mut f64;
            let tb = tb_p as *mut u32;
            let fb = fb_p as *mut u32;
            let fd = fd_p as *mut f32;
            for v in s..e {
                let p = [g_ref.px[v], g_ref.py[v], g_ref.pz[v]];
                let mut best_vis_d2 = f32::INFINITY;
                let mut best_vis_b = u32::MAX;
                let mut best_all_d2 = f32::INFINITY;
                let mut best_all_b = 0u32;
                for (b, &(bh, bt)) in bone_segments.iter().enumerate() {
                    let (d2, closest) = point_to_segment_closest(p, bh, bt);
                    if d2 < best_all_d2 {
                        best_all_d2 = d2;
                        best_all_b = b as u32;
                    }
                    if d2 >= best_vis_d2 {
                        continue;
                    }
                    let visible = if !use_vis || d2 < 1e-10 {
                        true
                    } else {
                        let dist = d2.sqrt();
                        let inv = 1.0 / dist;
                        let dir = [(closest[0] - p[0]) * inv, (closest[1] - p[1]) * inv, (closest[2] - p[2]) * inv];
                        let eps = (dist * 0.015).max(diag * 2e-4).min(dist * 0.25);
                        let orig = [p[0] + dir[0] * eps, p[1] + dir[1] * eps, p[2] + dir[2] * eps];
                        let t_max = (dist - eps * 1.5).max(1e-5);
                        !bvh_ref.any_hit(orig, dir, t_max)
                    };
                    if visible {
                        best_vis_d2 = d2;
                        best_vis_b = b as u32;
                    }
                }
                *fb.add(v) = best_all_b;
                *fd.add(v) = best_all_d2;
                if best_vis_b != u32::MAX {
                    *tb.add(v) = best_vis_b;
                    *hd.add(v) = 1.0 / (best_vis_d2.max(min_d2) as f64);
                }
            }
        });

        // 3. Build CSR clamped cotangent Laplacian `L_cot` + heat diagonal `H` (strict M-matrix: all weights in [0, 1]!).
        let mut adj_lists: Vec<Vec<u32>> = vec![Vec::new(); vc];
        for t in 0..tc {
            let b = t * 3;
            let tri = [geom.tri_indices[b], geom.tri_indices[b + 1], geom.tri_indices[b + 2]];
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                adj_lists[u as usize].push(v);
                adj_lists[v as usize].push(u);
            }
        }
        // Per-component visibility fallback: if ANY disconnected component (e.g. eyeball, floating armor,
        // or multi-part pebble monster piece) has ZERO line-of-sight visible vertices, bind that component
        // via nearest bone so it never receives all-zero weights while preserving visibility isolation elsewhere!
        let mut comp_visited = vec![false; vc];
        let mut comp_verts: Vec<usize> = Vec::new();
        let mut comp_queue: Vec<usize> = Vec::new();
        for start in 0..vc {
            if comp_visited[start] {
                continue;
            }
            comp_verts.clear();
            comp_queue.clear();
            comp_visited[start] = true;
            comp_queue.push(start);
            let mut comp_has_vis = false;
            while let Some(u) = comp_queue.pop() {
                comp_verts.push(u);
                if target_bone[u] != u32::MAX {
                    comp_has_vis = true;
                }
                for &nb in &adj_lists[u] {
                    let nbu = nb as usize;
                    if !comp_visited[nbu] {
                        comp_visited[nbu] = true;
                        comp_queue.push(nbu);
                    }
                }
            }
            if !comp_has_vis {
                for &u in &comp_verts {
                    target_bone[u] = fallback_bone[u];
                    h_diag[u] = 1.0 / (fallback_d2[u].max(min_d2) as f64);
                }
            }
        }
        let mut row_ptr = Vec::with_capacity(vc + 1);
        let mut col_idx = Vec::with_capacity(vc * 8);
        let mut diag_pos = vec![0u32; vc];
        row_ptr.push(0u32);
        for i in 0..vc {
            let list = &mut adj_lists[i];
            list.push(i as u32);
            list.sort_unstable();
            list.dedup();
            for &nb_v in list.iter() {
                if nb_v == i as u32 { diag_pos[i] = col_idx.len() as u32; }
                col_idx.push(nb_v);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let nnz = col_idx.len();
        let mut a_val = vec![0.0f64; nnz];
        let mut v_area = vec![0.0f64; vc];

        // Scale diffusion strength by `smooth_iterations` (default ~6 -> standard Baran & Popovic balance).
        let diff_scale = ((smooth_iterations.max(1) as f64) / 6.0).clamp(0.15, 6.0);
        for t in 0..tc {
            let b = t * 3;
            let tri = [geom.tri_indices[b] as usize, geom.tri_indices[b + 1] as usize, geom.tri_indices[b + 2] as usize];
            let p0 = [geom.px[tri[0]] as f64, geom.py[tri[0]] as f64, geom.pz[tri[0]] as f64];
            let p1 = [geom.px[tri[1]] as f64, geom.py[tri[1]] as f64, geom.pz[tri[1]] as f64];
            let p2 = [geom.px[tri[2]] as f64, geom.py[tri[2]] as f64, geom.pz[tri[2]] as f64];
            let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cx = e01[1] * e02[2] - e01[2] * e02[1];
            let cy = e01[2] * e02[0] - e01[0] * e02[2];
            let cz = e01[0] * e02[1] - e01[1] * e02[0];
            let area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            if area < 1e-14 { continue; }
            let a_third = area / 3.0;
            v_area[tri[0]] += a_third;
            v_area[tri[1]] += a_third;
            v_area[tri[2]] += a_third;

            let pts = [p0, p1, p2];
            for k in 0..3 {
                let i = tri[k];
                let j = tri[(k + 1) % 3];
                let opp = tri[(k + 2) % 3];
                let u = [pts[k][0] - pts[(k + 2) % 3][0], pts[k][1] - pts[(k + 2) % 3][1], pts[k][2] - pts[(k + 2) % 3][2]];
                let v = [pts[(k + 1) % 3][0] - pts[(k + 2) % 3][0], pts[(k + 1) % 3][1] - pts[(k + 2) % 3][1], pts[(k + 1) % 3][2] - pts[(k + 2) % 3][2]];
                let _ = opp;
                let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                let crx = u[1] * v[2] - u[2] * v[1];
                let cry = u[2] * v[0] - u[0] * v[2];
                let crz = u[0] * v[1] - u[1] * v[0];
                let cr = (crx * crx + cry * cry + crz * crz).sqrt().max(1e-12);
                // Clamped >= 0.02 guarantees strict M-matrix (no negative weights!) and good conditioning.
                let w = (0.5 * (dot / cr).clamp(0.02, 50.0)) * diff_scale;

                let si = row_ptr[i] as usize;
                let ei = row_ptr[i + 1] as usize;
                if let Ok(off) = col_idx[si..ei].binary_search(&(j as u32)) {
                    a_val[si + off] -= w;
                }
                a_val[diag_pos[i] as usize] += w;

                let sj = row_ptr[j] as usize;
                let ej = row_ptr[j + 1] as usize;
                if let Ok(off) = col_idx[sj..ej].binary_search(&(i as u32)) {
                    a_val[sj + off] -= w;
                }
                a_val[diag_pos[j] as usize] += w;
            }
        }

        // Normalize Voronoi area weights so `H_v = v_area[v] * h_diag[v]` matches exact Baran & Popovic scaling!
        let mut h_scaled = vec![0.0f64; vc];
        let mut inv_diag = vec![1.0f64; vc];
        let mean_area = (v_area.iter().sum::<f64>() / vc.max(1) as f64).max(1e-8);
        for i in 0..vc {
            let va = if v_area[i] > 1e-14 { v_area[i] } else { mean_area };
            let hs = va * h_diag[i];
            h_scaled[i] = hs;
            let dpos = diag_pos[i] as usize;
            a_val[dpos] += hs + 1e-10;
            inv_diag[i] = 1.0 / a_val[dpos].max(1e-18);
        }

        // 4. Solve `(L_cot + H) * W_b = H * p_b` for every bone in parallel via `f64` SSOR-PCG!
        let mut dense = vec![0.0f32; vc * nb];
        let dense_p = dense.as_mut_ptr() as usize;
        let rp = &row_ptr;
        let ci = &col_idx;
        let dp = &diag_pos;
        let av = &a_val;
        let id = &inv_diag;
        let hs_ref = &h_scaled;
        let tb_ref = &target_bone;

        parallel_for(nb, 1, |b0, b1| {
            let mut x = vec![0.0f64; vc];
            let mut r = vec![0.0f64; vc];
            let mut z = vec![0.0f64; vc];
            let mut p = vec![0.0f64; vc];
            let mut ap = vec![0.0f64; vc];

            let apply_ssor = |r_in: &[f64], z_out: &mut [f64]| {
                for i in 0..vc {
                    let s = rp[i] as usize;
                    let dpos = dp[i] as usize;
                    let mut sum = r_in[i];
                    for idx in s..dpos {
                        sum -= av[idx] * z_out[ci[idx] as usize];
                    }
                    z_out[i] = sum * id[i];
                }
                for i in (0..vc).rev() {
                    let dpos = dp[i] as usize;
                    let e = rp[i + 1] as usize;
                    let mut sum = av[dpos] * z_out[i];
                    for idx in (dpos + 1)..e {
                        sum -= av[idx] * z_out[ci[idx] as usize];
                    }
                    z_out[i] = sum * id[i];
                }
            };

            for b in b0..b1 {
                x.fill(0.0);
                let mut b2 = 0.0f64;
                for i in 0..vc {
                    let bi = if tb_ref[i] == b as u32 { hs_ref[i] } else { 0.0 };
                    r[i] = bi;
                    b2 += bi * bi;
                }
                if b2 > 1e-24 {
                    apply_ssor(&r, &mut z);
                    p.copy_from_slice(&z);
                    let mut rz = 0.0f64;
                    for i in 0..vc { rz += r[i] * z[i]; }
                    let tol2 = (b2 * 1e-10).max(1e-24);
                    for _ in 0..160 {
                        let mut pap = 0.0f64;
                        for i in 0..vc {
                            let s = rp[i] as usize;
                            let e = rp[i + 1] as usize;
                            let mut sum = 0.0f64;
                            for idx in s..e {
                                sum += av[idx] * p[ci[idx] as usize];
                            }
                            ap[i] = sum;
                            pap += p[i] * sum;
                        }
                        if pap <= 1e-28 { break; }
                        let alpha = rz / pap;
                        let mut r2 = 0.0f64;
                        for i in 0..vc {
                            x[i] += alpha * p[i];
                            r[i] -= alpha * ap[i];
                            r2 += r[i] * r[i];
                        }
                        if r2 <= tol2 { break; }
                        apply_ssor(&r, &mut z);
                        let mut new_rz = 0.0f64;
                        for i in 0..vc { new_rz += r[i] * z[i]; }
                        let beta = if rz > 1e-28 { new_rz / rz } else { 0.0 };
                        for i in 0..vc { p[i] = z[i] + beta * p[i]; }
                        rz = new_rz;
                    }
                }
                unsafe {
                    let dst = dense_p as *mut f32;
                    for i in 0..vc {
                        *dst.add(i * nb + b) = (x[i] as f32).clamp(0.0, 1.0);
                    }
                }
            }
        });

        // 5. Keep normalized top-4 influences per vertex (falling back to nearest bone on isolated unheated islands)!
        let mut idx4 = vec![[0u16; 4]; vc];
        let mut wts4 = vec![[0.0f32; 4]; vc];
        for v in 0..vc {
            let mut pairs: Vec<(u16, f32)> = (0..nb).map(|b| (b as u16, dense[v * nb + b])).collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut sum = 0.0f32;
            for k in 0..nb.min(4) {
                idx4[v][k] = pairs[k].0;
                wts4[v][k] = pairs[k].1;
                sum += pairs[k].1;
            }
            if sum > 1e-6 {
                for k in 0..4 {
                    wts4[v][k] /= sum;
                }
            } else {
                idx4[v][0] = fallback_bone[v] as u16;
                wts4[v][0] = 1.0;
            }
        }
        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(idx4));
        attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(wts4));
        true
    }

    /// Normalizes all 4-influence vertex weights so every skinned vertex sums strictly to `1.0`.
    pub fn normalize_all_weights(attrs: &mut AttributeStore) -> u32 {
        let Some(AttrColumn::Vec4(wts)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            return 0;
        };
        let mut cnt = 0u32;
        for w in wts.iter_mut() {
            let s = w[0] + w[1] + w[2] + w[3];
            if s > 1e-8 {
                let inv = 1.0 / s;
                for c in w.iter_mut() {
                    *c *= inv;
                }
                cnt += 1;
            }
        }
        cnt
    }

    /// Cleans weights below `threshold` to zero and re-normalizes remaining influences.
    pub fn clean_weights(attrs: &mut AttributeStore, threshold: f32) -> u32 {
        let Some(AttrColumn::Vec4(wts)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            return 0;
        };
        let mut cleaned = 0u32;
        for w in wts.iter_mut() {
            for c in w.iter_mut() {
                if *c > 0.0 && *c < threshold {
                    *c = 0.0;
                    cleaned += 1;
                }
            }
            let s = w[0] + w[1] + w[2] + w[3];
            if s > 1e-8 {
                for c in w.iter_mut() {
                    *c /= s;
                }
            }
        }
        cleaned
    }
}

#[inline]
fn point_to_segment_closest(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> (f32, [f32; 3]) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab2 > 1e-12 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let c = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    let dx = p[0] - c[0];
    let dy = p[1] - c[1];
    let dz = p[2] - c[2];
    (dx * dx + dy * dy + dz * dz, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_weights_binds_occluded_disconnected_component_and_updates_aabb_safely() {
        let sph_main = crate::primitives::make_icosphere(1.0, 2);
        let sph_sat = crate::primitives::make_icosphere(0.4, 1);
        let mut geom = GeometryStore::default();
        let main_vc = sph_main.geom.vertex_count();
        for i in 0..main_vc {
            geom.px.push(sph_main.geom.px[i]);
            geom.py.push(sph_main.geom.py[i]);
            geom.pz.push(sph_main.geom.pz[i]);
        }
        geom.tri_indices.extend_from_slice(&sph_main.geom.tri_indices);
        for i in 0..sph_sat.geom.vertex_count() {
            geom.px.push(sph_sat.geom.px[i] + 4.0);
            geom.py.push(sph_sat.geom.py[i]);
            geom.pz.push(sph_sat.geom.pz[i]);
        }
        for &idx in &sph_sat.geom.tri_indices {
            geom.tri_indices.push(idx + main_vc as u32);
        }
        geom.recompute_normals_full();
        let mut attrs = AttributeStore::default();
        let bones = [
            ([0.0, -0.5, 0.0], [0.0, 0.5, 0.0]),
            ([2.0, -0.2, 0.0], [2.0, 0.2, 0.0]),
        ];
        assert!(SkinData::compute_automatic_weights(&mut geom, &mut attrs, &bones, 6));
        let Some(AttrColumn::Vec4(wts)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            panic!("expected SKIN_WEIGHTS4");
        };
        for v in main_vc..geom.vertex_count() {
            let s: f32 = wts[v].iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "Disconnected satellite vert {v} must be bound cleanly (sum={s})");
        }

        let mut skin = SkinData::default();
        skin.capture_rest_pose(&geom);
        let mut dirty = DirtyTracker::default();
        let mut shifted = BoneMat3x4::IDENTITY;
        shifted.tx = 10.0;
        assert!(skin.evaluate_lbs(&mut geom, &attrs, &mut dirty, &[shifted]));
        assert!(geom.aabb.max[0] > 9.5, "LBS deformation must update geom.aabb (got max_x={})", geom.aabb.max[0]);
    }
}
