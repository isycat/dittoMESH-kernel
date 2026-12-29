//! Rigging, Skin Weights, Weight Painting, and SIMD Linear-Blend / Dual-Quaternion Skinning.
//!
//! Designed so rigging & weight painting work natively on the exact same SoA vertex buffers
//! and PBVH spatial acceleration without a kernel rewrite.

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::skin_rest::{Palette, PosedShape};
use crate::zig_ffi::{BoneMat3x4, DualQuat, dm_zig_dqs_deform, dm_zig_lbs_deform};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkinMode {
    LinearBlend = 0,
    DualQuaternion = 1,
}

/// Named bone / vertex group metadata + rest-pose SoA cache for real-time posed deformation.
#[derive(Debug, Clone, Default, PartialEq)]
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
    /// Where the last pose left the mesh. None if that is not known, as in files from before it was saved.
    pub(crate) posed: Option<std::sync::Arc<PosedShape>>,
}

impl SkinData {
    pub fn add_bone(&mut self, name: impl Into<String>, parent: i32) -> u16 {
        let id = self.bone_names.len() as u16;
        self.bone_names.push(name.into());
        self.bone_parents.push(parent);
        id
    }

    pub fn capture_rest_pose(&mut self, geom: &GeometryStore) {
        use crate::geometry::copy_on_all_cores;
        self.rest_px = copy_on_all_cores(&geom.px);
        self.rest_py = copy_on_all_cores(&geom.py);
        self.rest_pz = copy_on_all_cores(&geom.pz);
        self.rest_nx = copy_on_all_cores(&geom.nx);
        self.rest_ny = copy_on_all_cores(&geom.ny);
        self.rest_nz = copy_on_all_cores(&geom.nz);
        self.note_posed(geom, Palette::Rest);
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
        // Guard against out-of-bounds bone indices via fast auto-vectorized u16 max (zero per-frame allocs).
        let max_bone = max_bone_index(idx);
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
        let max_bone = max_bone_index(idx);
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

    /// **True Baran & Popović (2007) Geodesic Bone Heat Automatic Weights** (Large-Mesh Accelerated):
    /// 1. Builds an AVX2 `RayBvh` and tests line-of-sight bone visibility in nearest-first order (~1 ray/vert)
    ///    while recording each vertex's Top-K nearest candidate bones.
    /// 2. Assembles the exact clamped cotangent Laplacian `L_cot` + heat diagonal `H` into a flat CSR matrix
    ///    with zero per-vertex heap allocations.
    /// 3. Solves `(L_cot + H) * W_b = H * p_b` per bone on its L2-cache-resident geodesic active subgraph
    ///    (`O(V * K)` total work independent of bone count `B`, exact full-component solve when `B <= K`!).
    /// 4. Packs normalized top-4 bone influences into `SKIN_INDICES4` / `SKIN_WEIGHTS4` without dense `V * B` storage.
    pub fn compute_automatic_weights(
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        bone_segments: &[([f32; 3], [f32; 3])],
        smooth_iterations: u32,
    ) -> bool {
        const TOP_K: usize = 8;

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

        // Precompute flat bone segments once (O(B)) so inner distance loops never recompute `ab` or `1/ab2`.
        let segs: Vec<PrecompBoneSeg> = bone_segments
            .iter()
            .map(|&(h, t)| {
                let ab = [t[0] - h[0], t[1] - h[1], t[2] - h[2]];
                let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                let inv_ab2 = if ab2 > 1e-12 { 1.0 / ab2 } else { 0.0 };
                PrecompBoneSeg { head: h, ab, inv_ab2 }
            })
            .collect();

        // 1. Build AVX2 BVH8 for exact line-of-sight bone visibility queries.
        let mut bvh = crate::ray_bvh::RayBvh::default();
        if tc > 0 {
            bvh.build(geom);
        }
        let use_vis = tc > 0 && bvh.valid;

        // 2. Nearest-first visibility raycast + Top-K candidate bone recording in parallel.
        let k_eff = nb.min(TOP_K);
        let mut h_diag: Vec<f32> = Vec::with_capacity(vc);
        let mut target_bone: Vec<u32> = Vec::with_capacity(vc);
        let mut fallback_bone: Vec<u16> = Vec::with_capacity(vc);
        let mut fallback_d2: Vec<f32> = Vec::with_capacity(vc);
        let mut top_k_bones: Vec<[u16; TOP_K]> = Vec::with_capacity(vc);
        // SAFETY: Copy POD types; `parallel_for(vc, ...)` below writes every index `0..vc` unconditionally.
        unsafe {
            h_diag.set_len(vc);
            target_bone.set_len(vc);
            fallback_bone.set_len(vc);
            fallback_d2.set_len(vc);
            top_k_bones.set_len(vc);
        }

        let hd_p = h_diag.as_mut_ptr() as usize;
        let tb_p = target_bone.as_mut_ptr() as usize;
        let fb_p = fallback_bone.as_mut_ptr() as usize;
        let fd_p = fallback_d2.as_mut_ptr() as usize;
        let tk_p = top_k_bones.as_mut_ptr() as usize;
        let g_ref: &GeometryStore = geom;
        let bvh_ref = &bvh;
        let segs_ref = &segs;
        let min_d2 = (diag * 1e-3) * (diag * 1e-3);

        parallel_for(vc, 512, |s, e| unsafe {
            let hd = hd_p as *mut f32;
            let tb = tb_p as *mut u32;
            let fb = fb_p as *mut u16;
            let fd = fd_p as *mut f32;
            let tk = tk_p as *mut [u16; TOP_K];

            for v in s..e {
                let p = [g_ref.px[v], g_ref.py[v], g_ref.pz[v]];
                let mut cand_d2 = [f32::INFINITY; TOP_K];
                let mut cand_b = [u16::MAX; TOP_K];
                let mut cand_pt = [[0.0f32; 3]; TOP_K];
                let mut worst_slot = 0usize;
                let mut worst_d2 = f32::INFINITY;

                for (b, seg) in segs_ref.iter().enumerate() {
                    let (d2, dx, dy, dz) = seg.dist_sq_delta(p);
                    if d2 < worst_d2 {
                        cand_d2[worst_slot] = d2;
                        cand_b[worst_slot] = b as u16;
                        cand_pt[worst_slot] = [p[0] - dx, p[1] - dy, p[2] - dz];
                        let mut new_w = 0usize;
                        let mut new_wd2 = cand_d2[0];
                        for k in 1..k_eff {
                            if cand_d2[k] > new_wd2 {
                                new_wd2 = cand_d2[k];
                                new_w = k;
                            }
                        }
                        worst_slot = new_w;
                        worst_d2 = new_wd2;
                    }
                }

                // Insertion sort small Top-K candidates by ascending squared distance (<= 8 items).
                for i in 1..k_eff {
                    let kd = cand_d2[i];
                    let kb = cand_b[i];
                    let kp = cand_pt[i];
                    let mut j = i;
                    while j > 0 && cand_d2[j - 1] > kd {
                        cand_d2[j] = cand_d2[j - 1];
                        cand_b[j] = cand_b[j - 1];
                        cand_pt[j] = cand_pt[j - 1];
                        j -= 1;
                    }
                    cand_d2[j] = kd;
                    cand_b[j] = kb;
                    cand_pt[j] = kp;
                }

                *fb.add(v) = cand_b[0];
                *fd.add(v) = cand_d2[0];
                *tk.add(v) = cand_b;

                // Test line-of-sight in ascending distance order: first visible bone is guaranteed nearest visible!
                let mut best_vis_b = u32::MAX;
                let mut best_vis_d2 = f32::INFINITY;
                for k in 0..k_eff {
                    let d2 = cand_d2[k];
                    if !use_vis || d2 < 1e-10 {
                        best_vis_b = cand_b[k] as u32;
                        best_vis_d2 = d2;
                        break;
                    }
                    if is_bone_point_visible(bvh_ref, p, cand_pt[k], d2, diag) {
                        best_vis_b = cand_b[k] as u32;
                        best_vis_d2 = d2;
                        break;
                    }
                }
                // Rare fallback: if all Top-K nearest bones were occluded and more bones exist, scan remaining.
                if best_vis_b == u32::MAX && use_vis && nb > k_eff {
                    for (b, seg) in segs_ref.iter().enumerate() {
                        let (d2, dx, dy, dz) = seg.dist_sq_delta(p);
                        if d2 >= best_vis_d2 {
                            continue;
                        }
                        let closest = [p[0] - dx, p[1] - dy, p[2] - dz];
                        if d2 < 1e-10 || is_bone_point_visible(bvh_ref, p, closest, d2, diag) {
                            best_vis_d2 = d2;
                            best_vis_b = b as u32;
                        }
                    }
                }
                if best_vis_b != u32::MAX {
                    *tb.add(v) = best_vis_b;
                    *hd.add(v) = 1.0 / best_vis_d2.max(min_d2);
                } else {
                    *tb.add(v) = u32::MAX;
                    *hd.add(v) = 0.0;
                }
            }
        });

        // 3. Fused parallel flat CSR adjacency + clamped cotangent Laplacian `L_cot` + Voronoi areas
        //    (eliminates per-triangle CSR binary searches and single-threaded row sorts).
        let diff_scale = ((smooth_iterations.max(1) as f32) / 6.0).clamp(0.15, 6.0);
        let half_diff = 0.5 * diff_scale;
        let (row_ptr, col_idx, diag_pos, mut a_val, v_area) = build_cotangent_csr(geom, half_diff);

        // Per-component visibility fallback: bind disconnected occluded components via nearest bone.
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
                let s = row_ptr[u] as usize;
                let e = row_ptr[u + 1] as usize;
                for &nb_v in &col_idx[s..e] {
                    let nbu = nb_v as usize;
                    if !comp_visited[nbu] {
                        comp_visited[nbu] = true;
                        comp_queue.push(nbu);
                    }
                }
            }
            if !comp_has_vis {
                for &u in &comp_verts {
                    target_bone[u] = fallback_bone[u] as u32;
                    h_diag[u] = 1.0 / fallback_d2[u].max(min_d2);
                }
            }
        }

        let mut h_scaled: Vec<f32> = Vec::with_capacity(vc);
        // SAFETY: `f32` is Copy; `parallel_for` below writes every slot `0..vc`.
        unsafe { h_scaled.set_len(vc) };
        let mean_area = (v_area.iter().map(|&a| a as f64).sum::<f64>() / vc.max(1) as f64).max(1e-8) as f32;
        let hs_p = h_scaled.as_mut_ptr() as usize;
        let av_p = a_val.as_mut_ptr() as usize;
        let va_ref = &v_area;
        let hd_ref = &h_diag;
        let dp_ref = &diag_pos;
        parallel_for(vc, 4096, |s, e| unsafe {
            let hs_dst = hs_p as *mut f32;
            let av_dst = av_p as *mut f32;
            for i in s..e {
                let va = if va_ref[i] > 1e-12 { va_ref[i] } else { mean_area };
                let hs = va * hd_ref[i];
                *hs_dst.add(i) = hs;
                *av_dst.add(dp_ref[i] as usize) += hs + 1e-8;
            }
        });

        // 4. Bucket heated seed vertices `S_b` and Top-K candidate vertices per bone in O(V * K) flat CSR!
        let mut seed_counts = vec![0u32; nb];
        let mut cand_counts = vec![0u32; nb];
        for v in 0..vc {
            let tb = target_bone[v] as usize;
            if tb < nb {
                seed_counts[tb] += 1;
            }
            for &cb in &top_k_bones[v][..k_eff] {
                if (cb as usize) < nb {
                    cand_counts[cb as usize] += 1;
                }
            }
        }
        let (seed_ptr, mut seed_write) = exclusive_prefix_u32(&seed_counts);
        let seed_total = *seed_ptr.last().unwrap_or(&0) as usize;
        let mut seed_verts: Vec<u32> = Vec::with_capacity(seed_total);
        let (cand_ptr, mut cand_write) = exclusive_prefix_u32(&cand_counts);
        let cand_total = *cand_ptr.last().unwrap_or(&0) as usize;
        let mut cand_verts: Vec<u32> = Vec::with_capacity(cand_total);
        // SAFETY: `u32` is Copy POD and the scatter loop below fills every bucket slot `0..total` exactly once.
        unsafe {
            seed_verts.set_len(seed_total);
            cand_verts.set_len(cand_total);
        }
        for v in 0..vc {
            let vu = v as u32;
            let tb = target_bone[v] as usize;
            if tb < nb {
                seed_verts[seed_write[tb] as usize] = vu;
                seed_write[tb] += 1;
            }
            for &cb in &top_k_bones[v][..k_eff] {
                let cbu = cb as usize;
                if cbu < nb {
                    cand_verts[cand_write[cbu] as usize] = vu;
                    cand_write[cbu] += 1;
                }
            }
        }

        // 5. Solve `(L_cot + H) * W_b = H * p_b` per bone on its L2-cache-resident active subgraph in parallel!
        let mut bone_sparse: Vec<Vec<(u32, f32)>> = vec![Vec::new(); nb];
        let bs_p = bone_sparse.as_mut_ptr() as usize;
        let rp = &row_ptr;
        let ci = &col_idx;
        let dp = &diag_pos;
        let av = &a_val;
        let hs_ref = &h_scaled;
        let tb_ref = &target_bone;
        let sp_ref = &seed_ptr;
        let sv_ref = &seed_verts;
        let cp_ref = &cand_ptr;
        let cv_ref = &cand_verts;
        let full_comp = nb <= TOP_K;

        let n_workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 32)
            .min(nb);
        let next_bone = std::sync::atomic::AtomicUsize::new(0);
        parallel_for(n_workers, 1, |_, _| {
            // Claim a bone before allocating per-worker scratch so late-waking workers allocate nothing.
            let mut b = next_bone.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b >= nb {
                return;
            }
            let mut global_to_local = vec![u32::MAX; vc];
            let mut cand_stamp = vec![0u32; vc];
            let mut cur_stamp = 0u32;
            let mut active = Vec::<u32>::new();
            let mut l_rp = Vec::<u32>::new();
            let mut l_ci = Vec::<u32>::new();
            let mut l_dp = Vec::<u32>::new();
            let mut l_av = Vec::<f32>::new();
            let mut l_id = Vec::<f32>::new();
            let mut x = Vec::<f32>::new();
            let mut r = Vec::<f32>::new();
            let mut z = Vec::<f32>::new();
            let mut p = Vec::<f32>::new();
            let mut ap = Vec::<f32>::new();

            loop {
                let s0 = sp_ref[b] as usize;
                let s1 = sp_ref[b + 1] as usize;
                if s0 == s1 {
                    b = next_bone.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    continue;
                }
                active.clear();
                cur_stamp = cur_stamp.wrapping_add(1);
                if cur_stamp == 0 {
                    cand_stamp.fill(0);
                    cur_stamp = 1;
                }
                if !full_comp {
                    let c0 = cp_ref[b] as usize;
                    let c1 = cp_ref[b + 1] as usize;
                    for &v in &cv_ref[c0..c1] {
                        cand_stamp[v as usize] = cur_stamp;
                    }
                }
                // Geodesic BFS from heated seeds `S_b`, staying inside Top-K reach (plus occluded `h == 0` pockets).
                for &sv in &sv_ref[s0..s1] {
                    let su = sv as usize;
                    if global_to_local[su] == u32::MAX {
                        global_to_local[su] = active.len() as u32;
                        active.push(sv);
                    }
                }
                let mut q_head = 0usize;
                while q_head < active.len() {
                    let u = active[q_head] as usize;
                    q_head += 1;
                    let rs = rp[u] as usize;
                    let re = rp[u + 1] as usize;
                    for &nb_v in &ci[rs..re] {
                        let nbu = nb_v as usize;
                        if global_to_local[nbu] != u32::MAX {
                            continue;
                        }
                        if full_comp || cand_stamp[nbu] == cur_stamp || hs_ref[nbu] == 0.0 {
                            global_to_local[nbu] = active.len() as u32;
                            active.push(nb_v);
                        }
                    }
                }

                // Extract compact local CSR on `0..m` (strictly SPD M-matrix with zero Dirichlet outside `active`).
                let m = active.len();
                l_rp.clear();
                l_ci.clear();
                l_dp.clear();
                l_av.clear();
                l_id.clear();
                l_rp.reserve(m + 1);
                l_dp.reserve(m);
                l_id.reserve(m);
                l_rp.push(0);
                for li in 0..m {
                    let gv = active[li] as usize;
                    let rs = rp[gv] as usize;
                    let re = rp[gv + 1] as usize;
                    let row_start = l_ci.len();
                    let mut d_val = av[dp[gv] as usize];
                    for idx in rs..re {
                        let ng = ci[idx] as usize;
                        let nl = global_to_local[ng];
                        if nl != u32::MAX {
                            if nl == li as u32 {
                                d_val = av[idx];
                            }
                            l_ci.push(nl);
                            l_av.push(av[idx]);
                        }
                    }
                    // Sort tiny row (~7 entries) by ascending local col index so `s..dpos` is strictly lower-triangular for SSOR!
                    let row_end = l_ci.len();
                    for a in (row_start + 1)..row_end {
                        let kc = l_ci[a];
                        let kv = l_av[a];
                        let mut b_pos = a;
                        while b_pos > row_start && l_ci[b_pos - 1] > kc {
                            l_ci[b_pos] = l_ci[b_pos - 1];
                            l_av[b_pos] = l_av[b_pos - 1];
                            b_pos -= 1;
                        }
                        l_ci[b_pos] = kc;
                        l_av[b_pos] = kv;
                    }
                    let mut d_pos = row_start as u32;
                    for pos in row_start..row_end {
                        if l_ci[pos] == li as u32 {
                            d_pos = pos as u32;
                            break;
                        }
                    }
                    l_dp.push(d_pos);
                    l_id.push(1.0 / d_val.max(1e-18));
                    l_rp.push(row_end as u32);
                }

                // Solve local SPD system via SSOR-PCG (L2-cache-resident working vectors).
                x.clear();
                x.resize(m, 0.0);
                r.clear();
                r.resize(m, 0.0);
                z.clear();
                z.resize(m, 0.0);
                p.clear();
                p.resize(m, 0.0);
                ap.clear();
                ap.resize(m, 0.0);

                let mut b2 = 0.0f64;
                for li in 0..m {
                    let gv = active[li] as usize;
                    if tb_ref[gv] == b as u32 {
                        let rhs = hs_ref[gv];
                        r[li] = rhs;
                        b2 += (rhs as f64) * (rhs as f64);
                    }
                }
                if b2 > 1e-24 {
                    ssor_precond_f32(&l_rp, &l_ci, &l_dp, &l_av, &l_id, &r, &mut z);
                    p.copy_from_slice(&z);
                    let mut rz = 0.0f64;
                    for i in 0..m {
                        rz += (r[i] as f64) * (z[i] as f64);
                    }
                    let tol2 = (b2 * 1e-7).max(1e-24);
                    for _ in 0..96 {
                        let mut pap = 0.0f64;
                        for i in 0..m {
                            let s = l_rp[i] as usize;
                            let e = l_rp[i + 1] as usize;
                            let mut sum = 0.0f32;
                            for idx in s..e {
                                sum += l_av[idx] * p[l_ci[idx] as usize];
                            }
                            ap[i] = sum;
                            pap += (p[i] as f64) * (sum as f64);
                        }
                        if pap <= 1e-28 {
                            break;
                        }
                        let alpha = (rz / pap) as f32;
                        let mut r2 = 0.0f64;
                        for i in 0..m {
                            x[i] += alpha * p[i];
                            let ri = r[i] - alpha * ap[i];
                            r[i] = ri;
                            r2 += (ri as f64) * (ri as f64);
                        }
                        if r2 <= tol2 {
                            break;
                        }
                        ssor_precond_f32(&l_rp, &l_ci, &l_dp, &l_av, &l_id, &r, &mut z);
                        let mut new_rz = 0.0f64;
                        for i in 0..m {
                            new_rz += (r[i] as f64) * (z[i] as f64);
                        }
                        let beta = if rz > 1e-28 { (new_rz / rz) as f32 } else { 0.0 };
                        for i in 0..m {
                            p[i] = z[i] + beta * p[i];
                        }
                        rz = new_rz;
                    }
                }

                let mut out_b = Vec::with_capacity(m);
                for li in 0..m {
                    let gv = active[li];
                    global_to_local[gv as usize] = u32::MAX;
                    let val = x[li];
                    if val.is_finite() && val > 1e-5 {
                        out_b.push((gv, val.min(1.0)));
                    }
                }
                unsafe {
                    *(bs_p as *mut Vec<(u32, f32)>).add(b) = out_b;
                }
                b = next_bone.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if b >= nb {
                    break;
                }
            }
        });

        // 6. Stream sparse bone solutions directly into top-4 influences (zero `V * B` dense allocation!).
        let mut idx4 = vec![[0u16; 4]; vc];
        let mut wts4 = vec![[0.0f32; 4]; vc];
        for (b, entries) in bone_sparse.iter().enumerate() {
            let bid = b as u16;
            for &(v, w) in entries {
                let vu = v as usize;
                let row_w = &mut wts4[vu];
                let row_b = &mut idx4[vu];
                let mut min_k = 0usize;
                let mut min_w = row_w[0];
                for k in 1..4 {
                    if row_w[k] < min_w {
                        min_w = row_w[k];
                        min_k = k;
                    }
                }
                if w > min_w {
                    row_w[min_k] = w;
                    row_b[min_k] = bid;
                }
            }
        }

        // Normalize and sort top-4 descending in parallel (falling back to nearest bone on unheated islands).
        let idx_p = idx4.as_mut_ptr() as usize;
        let wts_p = wts4.as_mut_ptr() as usize;
        let fb_ref = &fallback_bone;
        parallel_for(vc, 4096, |s, e| unsafe {
            let di = idx_p as *mut [u16; 4];
            let dw = wts_p as *mut [f32; 4];
            for v in s..e {
                let row_b = &mut *di.add(v);
                let row_w = &mut *dw.add(v);
                let sum = row_w[0] + row_w[1] + row_w[2] + row_w[3];
                if sum > 1e-6 {
                    let inv = 1.0 / sum;
                    row_w[0] *= inv;
                    row_w[1] *= inv;
                    row_w[2] *= inv;
                    row_w[3] *= inv;
                    if row_w[1] > row_w[0] { row_w.swap(0, 1); row_b.swap(0, 1); }
                    if row_w[3] > row_w[2] { row_w.swap(2, 3); row_b.swap(2, 3); }
                    if row_w[2] > row_w[0] { row_w.swap(0, 2); row_b.swap(0, 2); }
                    if row_w[3] > row_w[1] { row_w.swap(1, 3); row_b.swap(1, 3); }
                    if row_w[2] > row_w[1] { row_w.swap(1, 2); row_b.swap(1, 2); }
                } else {
                    *row_b = [fb_ref[v], 0, 0, 0];
                    *row_w = [1.0, 0.0, 0.0, 0.0];
                }
            }
        });

        attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(idx4));
        attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(wts4));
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
                let inv = 1.0 / s;
                for c in w.iter_mut() {
                    *c *= inv;
                }
            }
        }
        cleaned
    }

    /// Remaps `SKIN_INDICES4` / `SKIN_WEIGHTS4` after `deleted_bone` is removed from a skeleton,
    /// optionally transferring its weight to `fallback_parent` and shifting higher bone IDs down by 1.
    pub fn remap_weights_after_bone_delete(
        attrs: &mut AttributeStore,
        deleted_bone: u16,
        fallback_parent: Option<u16>,
    ) -> u32 {
        let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
        let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
        let Some(mut b_col) = attrs.columns.remove(&b_key) else {
            return 0;
        };
        let Some(mut w_col) = attrs.columns.remove(&w_key) else {
            attrs.columns.insert(b_key, b_col);
            return 0;
        };
        let remapped_parent = fallback_parent.map(|p| if p > deleted_bone { p - 1 } else { p });
        let mut touched = 0u32;
        if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
            for v in 0..bones.len().min(weights.len()) {
                let mut modified = false;
                let mut removed_w = 0.0f32;
                for k in 0..4 {
                    if weights[v][k] > 0.0 && bones[v][k] == deleted_bone {
                        removed_w += weights[v][k];
                        weights[v][k] = 0.0;
                        bones[v][k] = 0;
                        modified = true;
                    } else if bones[v][k] > deleted_bone {
                        bones[v][k] -= 1;
                        modified = true;
                    }
                }
                if removed_w > 0.0 {
                    if let Some(parent_id) = remapped_parent {
                        if let Some(pos) = (0..4).find(|&k| weights[v][k] > 0.0 && bones[v][k] == parent_id) {
                            weights[v][pos] += removed_w;
                        } else if let Some(empty) = (0..4).find(|&k| weights[v][k] <= 1e-6) {
                            bones[v][empty] = parent_id;
                            weights[v][empty] = removed_w;
                        }
                    }
                    let sum: f32 = weights[v].iter().sum();
                    if sum > 1e-8 {
                        let inv = 1.0 / sum;
                        for w in &mut weights[v] {
                            *w *= inv;
                        }
                    }
                }
                if modified {
                    touched += 1;
                }
            }
        }
        attrs.columns.insert(b_key, b_col);
        attrs.columns.insert(w_key, w_col);
        touched
    }
}

#[derive(Clone, Copy)]
struct PrecompBoneSeg {
    head: [f32; 3],
    ab: [f32; 3],
    inv_ab2: f32,
}

impl PrecompBoneSeg {
    #[inline]
    fn dist_sq_delta(self, p: [f32; 3]) -> (f32, f32, f32, f32) {
        let apx = p[0] - self.head[0];
        let apy = p[1] - self.head[1];
        let apz = p[2] - self.head[2];
        let t = ((apx * self.ab[0] + apy * self.ab[1] + apz * self.ab[2]) * self.inv_ab2).clamp(0.0, 1.0);
        let dx = apx - self.ab[0] * t;
        let dy = apy - self.ab[1] * t;
        let dz = apz - self.ab[2] * t;
        (dx * dx + dy * dy + dz * dz, dx, dy, dz)
    }
}

#[inline]
fn is_bone_point_visible(bvh: &crate::ray_bvh::RayBvh, p: [f32; 3], closest: [f32; 3], d2: f32, diag: f32) -> bool {
    let dist = d2.sqrt();
    let inv = 1.0 / dist;
    let dir = [(closest[0] - p[0]) * inv, (closest[1] - p[1]) * inv, (closest[2] - p[2]) * inv];
    let eps = (dist * 0.015).max(diag * 2e-4).min(dist * 0.25);
    let orig = [p[0] + dir[0] * eps, p[1] + dir[1] * eps, p[2] + dir[2] * eps];
    let t_max = (dist - eps * 1.5).max(1e-5);
    !bvh.any_hit(orig, dir, t_max)
}

#[inline]
pub(crate) fn max_bone_index(idx: &[[u16; 4]]) -> usize {
    let mut m0 = 0u16;
    let mut m1 = 0u16;
    let mut m2 = 0u16;
    let mut m3 = 0u16;
    for row in idx {
        m0 = m0.max(row[0]);
        m1 = m1.max(row[1]);
        m2 = m2.max(row[2]);
        m3 = m3.max(row[3]);
    }
    m0.max(m1).max(m2.max(m3)) as usize
}

fn exclusive_prefix_u32(counts: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut ptr = Vec::with_capacity(counts.len() + 1);
    let mut write = Vec::with_capacity(counts.len());
    let mut sum = 0u32;
    ptr.push(0);
    for &c in counts {
        write.push(sum);
        sum += c;
        ptr.push(sum);
    }
    (ptr, write)
}

/// Builds a sorted, deduplicated flat CSR vertex-adjacency graph fused with clamped cotangent
/// Laplacian weights `L_cot` and Voronoi vertex areas in parallel (zero CSR binary searches).
fn build_cotangent_csr(geom: &GeometryStore, half_diff: f32) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let vc = geom.vertex_count();
    let tri_indices = &geom.tri_indices;
    let tc = tri_indices.len() / 3;

    // 1. Compute per-triangle area/3 and 3 clamped cotangent edge weights in parallel.
    let mut tri_data: Vec<[f32; 4]> = Vec::with_capacity(tc);
    // SAFETY: `[f32; 4]` is Copy; `parallel_for` writes every triangle `0..tc`.
    unsafe { tri_data.set_len(tc) };
    let td_p = tri_data.as_mut_ptr() as usize;
    parallel_for(tc, 2048, |s, e| unsafe {
        let dst = td_p as *mut [f32; 4];
        for t in s..e {
            let b = t * 3;
            let t0 = tri_indices[b] as usize;
            let t1 = tri_indices[b + 1] as usize;
            let t2 = tri_indices[b + 2] as usize;
            let p0 = [geom.px[t0], geom.py[t0], geom.pz[t0]];
            let p1 = [geom.px[t1], geom.py[t1], geom.pz[t1]];
            let p2 = [geom.px[t2], geom.py[t2], geom.pz[t2]];
            let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cx = e01[1] * e02[2] - e01[2] * e02[1];
            let cy = e01[2] * e02[0] - e01[0] * e02[2];
            let cz = e01[0] * e02[1] - e01[1] * e02[0];
            let double_area = (cx * cx + cy * cy + cz * cz).sqrt();
            if double_area < 2e-12 {
                *dst.add(t) = [0.0; 4];
                continue;
            }
            let e12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
            let inv_2area = 1.0 / double_area;
            let d0 = e02[0] * e12[0] + e02[1] * e12[1] + e02[2] * e12[2];
            let d1 = e01[0] * e02[0] + e01[1] * e02[1] + e01[2] * e02[2];
            let d2 = -(e01[0] * e12[0] + e01[1] * e12[1] + e01[2] * e12[2]);
            *dst.add(t) = [
                double_area * (1.0 / 6.0),
                (d0 * inv_2area).clamp(0.02, 50.0) * half_diff,
                (d1 * inv_2area).clamp(0.02, 50.0) * half_diff,
                (d2 * inv_2area).clamp(0.02, 50.0) * half_diff,
            ];
        }
    });

    // 2. Count raw degrees and scatter `(col, cot_weight)` half-edges + vertex areas.
    let mut deg = vec![1u32; vc];
    let mut v_area = vec![0.0f32; vc];
    for t in 0..tc {
        let b = t * 3;
        let t0 = tri_indices[b] as usize;
        let t1 = tri_indices[b + 1] as usize;
        let t2 = tri_indices[b + 2] as usize;
        deg[t0] += 2;
        deg[t1] += 2;
        deg[t2] += 2;
        let a_third = tri_data[t][0];
        if a_third > 0.0 {
            v_area[t0] += a_third;
            v_area[t1] += a_third;
            v_area[t2] += a_third;
        }
    }
    let (raw_ptr, mut write) = exclusive_prefix_u32(&deg);
    let raw_total = *raw_ptr.last().unwrap_or(&0) as usize;
    let mut raw: Vec<(u32, f32)> = Vec::with_capacity(raw_total);
    // SAFETY: `(u32, f32)` is Copy; the self + edge scatter loops write every slot `0..raw_total` once.
    unsafe { raw.set_len(raw_total) };
    for v in 0..vc {
        raw[write[v] as usize] = (v as u32, 0.0);
        write[v] += 1;
    }
    for t in 0..tc {
        let b = t * 3;
        let tri = [tri_indices[b], tri_indices[b + 1], tri_indices[b + 2]];
        let wts = [tri_data[t][1], tri_data[t][2], tri_data[t][3]];
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            let w = wts[k];
            raw[write[u as usize] as usize] = (v, w);
            write[u as usize] += 1;
            raw[write[v as usize] as usize] = (u, w);
            write[v as usize] += 1;
        }
    }

    // 3. Sort, deduplicate, and sum cotangent weights per vertex row in parallel.
    let mut uniq_deg: Vec<u32> = Vec::with_capacity(vc);
    // SAFETY: `u32` is Copy; `parallel_for` writes every slot `0..vc`.
    unsafe { uniq_deg.set_len(vc) };
    let raw_p = raw.as_mut_ptr() as usize;
    let ud_p = uniq_deg.as_mut_ptr() as usize;
    let rp_ref = &raw_ptr;
    parallel_for(vc, 2048, |s, e| unsafe {
        let rp = raw_p as *mut (u32, f32);
        let ud = ud_p as *mut u32;
        for i in s..e {
            let rs = rp_ref[i] as usize;
            let re = rp_ref[i + 1] as usize;
            let slice = std::slice::from_raw_parts_mut(rp.add(rs), re - rs);
            slice.sort_unstable_by_key(|&(c, _)| c);
            let mut out_len = 0usize;
            let mut diag_idx = 0usize;
            let mut diag_sum = 0.0f32;
            let self_id = i as u32;
            let mut k = 0usize;
            while k < slice.len() {
                let col = slice[k].0;
                let mut w_sum = slice[k].1;
                k += 1;
                while k < slice.len() && slice[k].0 == col {
                    w_sum += slice[k].1;
                    k += 1;
                }
                if col == self_id {
                    diag_idx = out_len;
                    slice[out_len] = (col, 0.0);
                } else {
                    diag_sum += w_sum;
                    slice[out_len] = (col, -w_sum);
                }
                out_len += 1;
            }
            slice[diag_idx].1 = diag_sum;
            *ud.add(i) = out_len as u32;
        }
    });

    // 4. Compact merged rows into final CSR arrays in parallel.
    let (row_ptr, _) = exclusive_prefix_u32(&uniq_deg);
    let nnz = *row_ptr.last().unwrap_or(&0) as usize;
    let mut col_idx: Vec<u32> = Vec::with_capacity(nnz);
    let mut a_val: Vec<f32> = Vec::with_capacity(nnz);
    let mut diag_pos: Vec<u32> = Vec::with_capacity(vc);
    // SAFETY: Copy POD types; `parallel_for` writes every slot `0..nnz` and `0..vc`.
    unsafe {
        col_idx.set_len(nnz);
        a_val.set_len(nnz);
        diag_pos.set_len(vc);
    }
    let ci_p = col_idx.as_mut_ptr() as usize;
    let av_p = a_val.as_mut_ptr() as usize;
    let dp_p = diag_pos.as_mut_ptr() as usize;
    let raw_ref = &raw;
    let row_ptr_ref = &row_ptr;
    let ud_ref = &uniq_deg;
    parallel_for(vc, 4096, |s, e| unsafe {
        let ci = ci_p as *mut u32;
        let av = av_p as *mut f32;
        let dp = dp_p as *mut u32;
        for i in s..e {
            let rs = rp_ref[i] as usize;
            let len = ud_ref[i] as usize;
            let dst = row_ptr_ref[i] as usize;
            let self_id = i as u32;
            for k in 0..len {
                let (col, val) = raw_ref[rs + k];
                *ci.add(dst + k) = col;
                *av.add(dst + k) = val;
                if col == self_id {
                    *dp.add(i) = (dst + k) as u32;
                }
            }
        }
    });

    (row_ptr, col_idx, diag_pos, a_val, v_area)
}

#[inline]
fn ssor_precond_f32(
    rp: &[u32],
    ci: &[u32],
    dp: &[u32],
    av: &[f32],
    id: &[f32],
    r_in: &[f32],
    z_out: &mut [f32],
) {
    let m = id.len();
    for i in 0..m {
        let s = rp[i] as usize;
        let dpos = dp[i] as usize;
        let mut sum = r_in[i];
        for (&col, &val) in ci[s..dpos].iter().zip(&av[s..dpos]) {
            sum -= val * z_out[col as usize];
        }
        z_out[i] = sum * id[i];
    }
    for i in (0..m).rev() {
        let dpos = dp[i] as usize;
        let e = rp[i + 1] as usize;
        let mut sum = av[dpos] * z_out[i];
        for (&col, &val) in ci[(dpos + 1)..e].iter().zip(&av[(dpos + 1)..e]) {
            sum -= val * z_out[col as usize];
        }
        z_out[i] = sum * id[i];
    }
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

    #[test]
    fn lbs_and_dqs_deform_mesh_accurately_with_skeleton_pose() {
        let mut mesh_lbs = crate::primitives::make_cylinder(0.3, 2.0, 12, true);
        let mut skel = crate::rigging::Skeleton::new("ArmRig");
        let b0 = skel.add_bone("Upper", None, [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        let b1 = skel.add_bone("Lower", Some(b0), [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        assert!(skel.compute_heat_weights(&mut mesh_lbs.geom, &mut mesh_lbs.attrs, 6));
        mesh_lbs.skin.capture_rest_pose(&mesh_lbs.geom);

        let mut mesh_dqs = mesh_lbs.clone();

        // Bend lower bone 90 degrees around Z so top vertices swing toward +X.
        skel.bones[b1 as usize].pose_rotation =
            crate::rigging::quat_from_axis_angle([0.0, 0.0, 1.0], -std::f32::consts::FRAC_PI_2);
        let pose = skel.evaluate();

        assert!(mesh_lbs.skin.evaluate_lbs(&mut mesh_lbs.geom, &mesh_lbs.attrs, &mut mesh_lbs.dirty, &pose.skin_lbs));
        assert!(mesh_dqs.skin.evaluate_dqs(&mut mesh_dqs.geom, &mesh_dqs.attrs, &mut mesh_dqs.dirty, &pose.skin_dqs));

        for i in 0..mesh_lbs.geom.vertex_count() {
            assert!(mesh_lbs.geom.px[i].is_finite() && mesh_lbs.geom.py[i].is_finite() && mesh_lbs.geom.pz[i].is_finite());
            assert!(mesh_dqs.geom.px[i].is_finite() && mesh_dqs.geom.py[i].is_finite() && mesh_dqs.geom.pz[i].is_finite());
        }
        assert!(mesh_lbs.geom.aabb.max[0] > 0.7, "LBS top vertices should swing to +X (max_x={})", mesh_lbs.geom.aabb.max[0]);
        assert!(mesh_dqs.geom.aabb.max[0] > 0.7, "DQS top vertices should swing to +X (max_x={})", mesh_dqs.geom.aabb.max[0]);
    }

    #[test]
    fn dual_quaternions_take_a_stiff_mesh_where_its_bone_goes() {
        let mut linear = crate::primitives::make_cylinder(0.3, 2.0, 12, true);
        let mut skel = crate::rigging::Skeleton::new("Rig");
        let bone = skel.add_bone("Bone", None, [3.0, -1.0, 2.0], [2.0, 1.0, 0.5], 0.3);
        assert!(skel.compute_heat_weights(&mut linear.geom, &mut linear.attrs, 6));
        linear.skin.capture_rest_pose(&linear.geom);
        let mut dual = linear.clone();
        // A turn about more than one axis, away from the middle of the scene.
        skel.bones[usize::from(bone)].pose_rotation = crate::rigging::quat_from_axis_angle([0.48, 0.6, 0.64], 1.2);
        let pose = skel.evaluate();
        assert!(linear.evaluate_skin_lbs(&pose.skin_lbs) && dual.evaluate_skin_dqs(&pose.skin_dqs));
        for v in 0..linear.geom.vertex_count() {
            for (l, d) in [(&linear.geom.px, &dual.geom.px), (&linear.geom.py, &dual.geom.py), (&linear.geom.pz, &dual.geom.pz)] {
                assert!((l[v] - d[v]).abs() < 1e-4, "vertex {v}: {} and {}", l[v], d[v]);
            }
        }
    }

    #[test]
    fn remap_weights_after_bone_delete_transfers_to_parent_and_normalizes() {
        let mut attrs = AttributeStore::default();
        SkinData::ensure_weight_columns(&mut attrs, 2);
        if let Some(AttrColumn::U16x4(b)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            b[0] = [0, 1, 2, 0];
            b[1] = [1, 2, 0, 0];
        }
        if let Some(AttrColumn::Vec4(w)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            w[0] = [0.2, 0.5, 0.3, 0.0];
            w[1] = [0.6, 0.4, 0.0, 0.0];
        }
        let touched = SkinData::remap_weights_after_bone_delete(&mut attrs, 1, Some(0));
        assert_eq!(touched, 2);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        // Vertex 0: bone 0 merges 0.2 + 0.5 = 0.7, bone 2 shifts to bone 1 with 0.3.
        assert!((w[0].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((crate::weight_paint::get_vertex_group_weight(b, w, 0, 0) - 0.7).abs() < 1e-5);
        assert!((crate::weight_paint::get_vertex_group_weight(b, w, 0, 1) - 0.3).abs() < 1e-5);
        // Vertex 1: bone 1 transferred to bone 0 (0.6), bone 2 shifts to bone 1 (0.4).
        assert!((crate::weight_paint::get_vertex_group_weight(b, w, 1, 0) - 0.6).abs() < 1e-5);
        assert!((crate::weight_paint::get_vertex_group_weight(b, w, 1, 1) - 0.4).abs() < 1e-5);
    }

    #[test]
    fn large_mesh_65k_heat_envelope_dqs_and_weight_paint_scaling() {
        // Build a manifold 65,536-vertex (131,072-tri) closed 3D surface (torus-like body) for realistic BVH + Laplacian tests.
        let (rings, segs) = (256usize, 256usize);
        let vc = rings * segs;
        let mut geom = GeometryStore::default();
        geom.px.reserve(vc);
        geom.py.reserve(vc);
        geom.pz.reserve(vc);
        geom.tri_indices.reserve(vc * 6);
        let major = 2.0f32;
        let minor = 0.65f32;
        for r in 0..rings {
            let theta = (r as f32 / rings as f32) * std::f32::consts::TAU;
            let (ct, st) = (theta.cos(), theta.sin());
            for s in 0..segs {
                let phi = (s as f32 / segs as f32) * std::f32::consts::TAU;
                let (cp, sp) = (phi.cos(), phi.sin());
                let rad = major + minor * cp;
                geom.px.push(rad * ct);
                geom.py.push(minor * sp);
                geom.pz.push(rad * st);
            }
        }
        for r in 0..rings {
            let r1 = (r + 1) % rings;
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                let a = (r * segs + s) as u32;
                let b = (r1 * segs + s) as u32;
                let c = (r1 * segs + s1) as u32;
                let d = (r * segs + s1) as u32;
                geom.tri_indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        geom.recompute_normals_full();
        geom.recompute_aabb();
        let mut attrs = AttributeStore::default();
        let mut skin = SkinData::default();
        let mut dirty = DirtyTracker::default();
        assert!(vc >= 50_000, "expected >= 50k verts, got {vc}");

        // Build a 48-bone skeleton ring inside the closed 3D volume.
        let mut skel = crate::rigging::Skeleton::new("ScaleRig48");
        let nb = 48usize;
        let mut parent = None;
        for i in 0..nb {
            let a0 = (i as f32 / nb as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / nb as f32) * std::f32::consts::TAU;
            let h = [major * a0.cos(), 0.0, major * a0.sin()];
            let t = [major * a1.cos(), 0.0, major * a1.sin()];
            let id = skel.add_bone(format!("Bone.{i:02}"), parent, h, t, 0.0);
            parent = Some(id);
        }
        assert_eq!(skel.bones.len(), nb);

        let t_env = std::time::Instant::now();
        assert!(skel.compute_envelope_weights(&geom, &mut attrs));
        let env_ms = t_env.elapsed().as_secs_f64() * 1000.0;

        let t_heat = std::time::Instant::now();
        assert!(skel.compute_heat_weights(&mut geom, &mut attrs, 6));
        let heat_ms = t_heat.elapsed().as_secs_f64() * 1000.0;

        // Verify all vertex weights are finite and sum to 1.0.
        let Some(AttrColumn::Vec4(wts)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else {
            panic!("missing SKIN_WEIGHTS4");
        };
        for (v, row) in wts.iter().enumerate() {
            let s: f32 = row.iter().sum();
            assert!(row.iter().all(|w| w.is_finite() && *w >= 0.0), "bad weight at {v}: {row:?}");
            assert!((s - 1.0).abs() < 1e-3, "unnormalized heat weight at {v}: sum={s}");
        }

        skin.capture_rest_pose(&geom);
        skel.bones[8].pose_rotation = crate::rigging::quat_from_axis_angle([0.0, 0.0, 1.0], 0.5);
        let pose = skel.evaluate();

        // Warmup + average 10 frames of DQS and LBS.
        assert!(skin.evaluate_dqs(&mut geom, &attrs, &mut dirty, &pose.skin_dqs));
        let t_dqs = std::time::Instant::now();
        for _ in 0..10 {
            assert!(skin.evaluate_dqs(&mut geom, &attrs, &mut dirty, &pose.skin_dqs));
        }
        let dqs_ms = t_dqs.elapsed().as_secs_f64() * 1000.0 / 10.0;

        let t_lbs = std::time::Instant::now();
        for _ in 0..10 {
            assert!(skin.evaluate_lbs(&mut geom, &attrs, &mut dirty, &pose.skin_lbs));
        }
        let lbs_ms = t_lbs.elapsed().as_secs_f64() * 1000.0 / 10.0;

        // PBVH build + weight paint dabs (Draw + Blur).
        let mut pbvh = crate::pbvh::Pbvh::default();
        pbvh.build(&mut geom, None, &mut attrs, true);
        geom.ensure_adjacency();
        let draw_p = crate::weight_paint::WeightBrushParams {
            kind: crate::weight_paint::WeightBrushKind::Draw,
            group: 8,
            radius: 0.35,
            strength: 0.7,
            auto_normalize: true,
            ..Default::default()
        };
        let t_dab = std::time::Instant::now();
        let mut draw_touched = 0u32;
        for _ in 0..20 {
            draw_touched += crate::weight_paint::weight_paint_dab(
                &mut geom,
                &pbvh,
                &mut attrs,
                [major + minor, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0; 3],
                &draw_p,
            );
        }
        let dab_ms = t_dab.elapsed().as_secs_f64() * 1000.0 / 20.0;
        assert!(draw_touched > 0);

        let blur_p = crate::weight_paint::WeightBrushParams {
            kind: crate::weight_paint::WeightBrushKind::Blur,
            group: 8,
            radius: 0.35,
            strength: 0.6,
            auto_normalize: true,
            ..Default::default()
        };
        let t_blur = std::time::Instant::now();
        for _ in 0..20 {
            crate::weight_paint::weight_paint_dab(
                &mut geom,
                &pbvh,
                &mut attrs,
                [major + minor, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0; 3],
                &blur_p,
            );
        }
        let blur_ms = t_blur.elapsed().as_secs_f64() * 1000.0 / 20.0;

        let t_sreg = std::time::Instant::now();
        let mut sreg_touched = 0u32;
        for _ in 0..20 {
            sreg_touched += crate::weight_paint::weight_smooth_region(
                &mut geom,
                &pbvh,
                &mut attrs,
                [major + minor, 0.0, 0.0],
                0.35,
                8,
                0.5,
                2,
                0.0,
                true,
            );
        }
        let sreg_ms = t_sreg.elapsed().as_secs_f64() * 1000.0 / 20.0;
        assert!(sreg_touched > 0);
        // PBVH miss must touch 0 vertices (O(log L), never scanning 0..vc).
        assert_eq!(
            crate::weight_paint::weight_smooth_region(&mut geom, &pbvh, &mut attrs, [99.0, 99.0, 99.0], 0.35, 8, 0.5, 2, 0.0, true),
            0
        );

        eprintln!(
            "[SCALE {vc} verts x {nb} bones] env={env_ms:.2}ms heat={heat_ms:.2}ms dqs={dqs_ms:.2}ms lbs={lbs_ms:.2}ms draw_dab={dab_ms:.3}ms blur_dab={blur_ms:.3}ms smooth_reg={sreg_ms:.3}ms"
        );
    }
}
