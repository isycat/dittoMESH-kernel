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

        let rpx = self.rest_px.as_ptr() as usize;
        let rpy = self.rest_py.as_ptr() as usize;
        let rpz = self.rest_pz.as_ptr() as usize;
        let rnx = self.rest_nx.as_ptr() as usize;
        let rny = self.rest_ny.as_ptr() as usize;
        let rnz = self.rest_nz.as_ptr() as usize;
        let idx_p = idx.as_ptr() as usize;
        let wts_p = wts.as_ptr() as usize;
        let bones_p = bones.as_ptr() as usize;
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

        let rpx = self.rest_px.as_ptr() as usize;
        let rpy = self.rest_py.as_ptr() as usize;
        let rpz = self.rest_pz.as_ptr() as usize;
        let rnx = self.rest_nx.as_ptr() as usize;
        let rny = self.rest_ny.as_ptr() as usize;
        let rnz = self.rest_nz.as_ptr() as usize;
        let idx_p = idx.as_ptr() as usize;
        let wts_p = wts.as_ptr() as usize;
        let bones_p = bones.as_ptr() as usize;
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
        dirty.mark_vertex_range(
            0,
            n as u32,
            DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED),
        );
        true
    }

    /// **Automatic Bone Weights (Capsule Envelope + Heat-Diffusion Smoothing)**:
    /// assigns smooth normalized top-4 bone weights for every vertex against `bones = [(head, tail)]`!
    pub fn compute_automatic_weights(
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        bone_segments: &[([f32; 3], [f32; 3])],
        smooth_iterations: u32,
    ) -> bool {
        let vc = geom.vertex_count();
        let nb = bone_segments.len();
        if vc == 0 || nb == 0 {
            return false;
        }
        // 1. Compute dense inverse-distance^4 capsule envelope weights per bone, then Laplacian diffuse!
        let mut dense = vec![0.0f32; vc * nb];
        for v in 0..vc {
            let p = [geom.px[v], geom.py[v], geom.pz[v]];
            let mut sum = 0.0f32;
            for (b, &(h, t)) in bone_segments.iter().enumerate() {
                let d2 = point_to_segment_dist_sq(p, h, t);
                let w = 1.0 / (d2 * d2 + 1e-5);
                dense[v * nb + b] = w;
                sum += w;
            }
            let inv = 1.0 / sum.max(1e-12);
            for b in 0..nb {
                dense[v * nb + b] *= inv;
            }
        }
        if smooth_iterations > 0 {
            geom.ensure_adjacency();
            let adj = geom.adjacency.clone();
            let mut next = vec![0.0f32; vc * nb];
            for _ in 0..smooth_iterations.clamp(1, 32) {
                for v in 0..vc {
                    let nbs = adj.neighbors_of(v as u32);
                    if nbs.is_empty() {
                        next[v * nb..(v + 1) * nb].copy_from_slice(&dense[v * nb..(v + 1) * nb]);
                        continue;
                    }
                    let inv = 1.0 / nbs.len() as f32;
                    for b in 0..nb {
                        let mut avg = 0.0f32;
                        for &u in nbs {
                            avg += dense[u as usize * nb + b];
                        }
                        next[v * nb + b] = 0.5 * dense[v * nb + b] + 0.5 * avg * inv;
                    }
                }
                std::mem::swap(&mut dense, &mut next);
            }
        }

        // 2. Keep top-4 influences per vertex & normalize!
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
            if sum > 1e-8 {
                for k in 0..4 {
                    wts4[v][k] /= sum;
                }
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
fn point_to_segment_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab2 > 1e-12 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + ab[0] * t);
    let dy = p[1] - (a[1] + ab[1] * t);
    let dz = p[2] - (a[2] + ab[2] * t);
    dx * dx + dy * dy + dz * dz
}
