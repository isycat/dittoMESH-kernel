//! Sculpt Auto-Masking, Global Mesh/Cloth/Color Filters, Mask Extract/Slice, and Box/Line Gestures.

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::carry::Carry;
use crate::det_hash::{DetHashMap as HashMap, DetHashSet as HashSet, det_map_with_capacity, det_set_with_capacity};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::sculpt::LeafMasks;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

/// Auto-masking modes matching (and extending) Blender 4.3 Sculpt Mode.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AutoMaskFlags(pub u32);

impl AutoMaskFlags {
    pub const NONE: Self = Self(0);
    pub const TOPOLOGY: Self = Self(1 << 0);
    pub const FRONT_FACES: Self = Self(1 << 1);
    pub const FACE_SETS: Self = Self(1 << 2);
    pub const BOUNDARY_EDGES: Self = Self(1 << 3);
    pub const CAVITY: Self = Self(1 << 4);

    /// Whether finding what to protect takes the triangles around the vertices.
    pub(crate) fn need_neighbors(self) -> bool {
        self.0 & !Self::FRONT_FACES.0 != 0
    }

    /// Whether what is protected depends on the vertex under the brush.
    pub(crate) fn need_seed(self) -> bool {
        self.0 & (Self::TOPOLOGY.0 | Self::FACE_SETS.0) != 0
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFilterKind {
    Inflate = 0,
    Smooth = 1,
    SurfaceSmooth = 2,
    Sharpen = 3,
    Sphere = 4,
    Random = 5,
    RelaxFaceSets = 6,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClothForceKind {
    Gravity = 0,
    Inflate = 1,
    Expand = 2,
    Pinch = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFilterKind {
    Fill = 0,
    Brightness = 1,
    Contrast = 2,
    Saturation = 3,
    Smooth = 4,
}

/// Computes an effective per-vertex protection mask `[0..1]` (`1.0` = fully protected) combining
/// the user's sculpt mask with active `AutoMaskFlags` (Topology island, Front Faces, Face Sets, Boundary, Cavity).
pub fn compute_auto_mask(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    flags: AutoMaskFlags,
    seed_vert: Option<u32>,
    view_dir: [f32; 3],
    active_face_set: u32,
) -> Option<Vec<f32>> {
    if flags.0 == 0 {
        return None;
    }
    let vc = geom.vertex_count();
    let mut out = attrs
        .active_sculpt_mask()
        .filter(|m| m.len() == vc)
        .map_or_else(|| vec![0.0f32; vc], |m| m.to_vec());

    // 1. Front-Faces-Only auto-mask: protect back-facing vertices (`dot(n, view_dir) <= 0`).
    if flags.0 & AutoMaskFlags::FRONT_FACES.0 != 0 {
        let out_p = out.as_mut_ptr() as usize;
        let nx = &geom.nx;
        let ny = &geom.ny;
        let nz = &geom.nz;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let dst = out_p as *mut f32;
            for v in beg..end {
                let dot = nx[v] * view_dir[0] + ny[v] * view_dir[1] + nz[v] * view_dir[2];
                if dot <= 0.0 {
                    *dst.add(v) = 1.0;
                }
            }
        });
    }

    // 2. Topology-Connected Island auto-mask: protect vertices not in `seed_vert`'s connected component.
    if flags.0 & AutoMaskFlags::TOPOLOGY.0 != 0
        && let Some(seed) = seed_vert
        && (seed as usize) < vc
    {
        geom.ensure_components();
        let seed_comp = geom.adjacency.component_ids[seed as usize];
        let comp_ids = &geom.adjacency.component_ids;
        let out_p = out.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let dst = out_p as *mut f32;
            for v in beg..end {
                if comp_ids[v] != seed_comp {
                    *dst.add(v) = 1.0;
                }
            }
        });
    }

    // 3. Face-Set auto-mask: protect vertices not belonging to `active_face_set`.
    if flags.0 & AutoMaskFlags::FACE_SETS.0 != 0 {
        let mut allowed = BitSet::new(vc);
        let mut has_face_sets = false;
        match attrs.get(AttrDomain::Face, semantic::FACE_SET) {
            Some(AttrColumn::I32(fsets)) => {
                has_face_sets = true;
                for (ti, tri) in geom.tri_indices.chunks_exact(3).enumerate() {
                    let fi = geom.tri_to_face.get(ti).copied().unwrap_or(ti as u32) as usize;
                    if fsets.get(fi).copied().unwrap_or(0) as u32 == active_face_set {
                        allowed.set(tri[0] as usize, true);
                        allowed.set(tri[1] as usize, true);
                        allowed.set(tri[2] as usize, true);
                    }
                }
            }
            Some(AttrColumn::U32(fsets)) => {
                has_face_sets = true;
                for (ti, tri) in geom.tri_indices.chunks_exact(3).enumerate() {
                    let fi = geom.tri_to_face.get(ti).copied().unwrap_or(ti as u32) as usize;
                    if fsets.get(fi).copied().unwrap_or(0) == active_face_set {
                        allowed.set(tri[0] as usize, true);
                        allowed.set(tri[1] as usize, true);
                        allowed.set(tri[2] as usize, true);
                    }
                }
            }
            _ => {}
        }
        if has_face_sets {
            if vc >= 8192 {
                let allowed_ref = &allowed;
                let out_p = out.as_mut_ptr() as usize;
                parallel_for(vc, 4096, |beg, end| unsafe {
                    let dst = out_p as *mut f32;
                    for v in beg..end {
                        if !allowed_ref.get(v) {
                            *dst.add(v) = 1.0;
                        }
                    }
                });
            } else {
                for v in 0..vc {
                    if !allowed.get(v) {
                        out[v] = 1.0;
                    }
                }
            }
        }
    }

    // 4. Boundary-Edges auto-mask: protect vertices on open mesh boundaries (O(V + T) zero-hash lower-vertex CSR).
    if flags.0 & AutoMaskFlags::BOUNDARY_EDGES.0 != 0 && geom.tri_count() > 0 {
        let mut deg = vec![0u32; vc];
        for tri in geom.tri_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (lo, hi) = if a < b { (a as usize, b as usize) } else { (b as usize, a as usize) };
                if lo < vc && hi < vc {
                    deg[lo] += 1;
                }
            }
        }
        let mut off = vec![0usize; vc + 1];
        for v in 0..vc {
            off[v + 1] = off[v] + deg[v] as usize;
        }
        let total = off[vc];
        let mut hi_flat: Vec<u32> = Vec::with_capacity(total);
        // SAFETY: Every slot in `0..total` is written once before being read.
        unsafe { hi_flat.set_len(total); }
        let mut cursor = off[..vc].to_vec();
        for tri in geom.tri_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (lo, hi) = if a < b { (a as usize, b) } else { (b as usize, a) };
                if lo < vc && (hi as usize) < vc {
                    let pos = cursor[lo];
                    cursor[lo] = pos + 1;
                    hi_flat[pos] = hi;
                }
            }
        }
        if vc >= 8192 {
            let bnd: Vec<std::sync::atomic::AtomicU8> =
                (0..vc).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
            let off_ref = &off;
            let hi_p = hi_flat.as_mut_ptr() as usize;
            let bnd_ref = &bnd;
            parallel_for(vc, 2048, |beg, end| unsafe {
                let hp = hi_p as *mut u32;
                for lo in beg..end {
                    let s = off_ref[lo];
                    let e = off_ref[lo + 1];
                    if s == e {
                        continue;
                    }
                    let slice = std::slice::from_raw_parts_mut(hp.add(s), e - s);
                    if slice.len() > 1 {
                        slice.sort_unstable();
                    }
                    let mut i = 0usize;
                    let mut lo_bnd = false;
                    while i < slice.len() {
                        let hi = slice[i];
                        let mut j = i + 1;
                        while j < slice.len() && slice[j] == hi {
                            j += 1;
                        }
                        if j - i == 1 {
                            lo_bnd = true;
                            bnd_ref[hi as usize].store(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        i = j;
                    }
                    if lo_bnd {
                        bnd_ref[lo].store(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            let out_p = out.as_mut_ptr() as usize;
            parallel_for(vc, 4096, |beg, end| unsafe {
                let dst = out_p as *mut f32;
                for v in beg..end {
                    if bnd_ref[v].load(std::sync::atomic::Ordering::Relaxed) != 0 {
                        *dst.add(v) = 1.0;
                    }
                }
            });
        } else {
            for lo in 0..vc {
                let s = off[lo];
                let e = off[lo + 1];
                if s == e {
                    continue;
                }
                let slice = &mut hi_flat[s..e];
                if slice.len() > 1 {
                    slice.sort_unstable();
                }
                let mut i = 0usize;
                let mut lo_bnd = false;
                while i < slice.len() {
                    let hi = slice[i];
                    let mut j = i + 1;
                    while j < slice.len() && slice[j] == hi {
                        j += 1;
                    }
                    if j - i == 1 {
                        lo_bnd = true;
                        out[hi as usize] = 1.0;
                    }
                    i = j;
                }
                if lo_bnd {
                    out[lo] = 1.0;
                }
            }
        }
    }

    // 5. Cavity auto-mask: protects concave crevices (positive mean curvature into normal, parallel).
    if flags.0 & AutoMaskFlags::CAVITY.0 != 0 {
        geom.ensure_adjacency();
        let geom_ref: &GeometryStore = geom;
        let out_p = out.as_mut_ptr() as usize;
        parallel_for(vc, 2048, |beg, end| unsafe {
            let dst = out_p as *mut f32;
            for v in beg..end {
                let cur = *dst.add(v);
                if cur >= 1.0 {
                    continue;
                }
                let nbs = geom_ref.adjacency.neighbors_of(v as u32);
                if nbs.is_empty() {
                    continue;
                }
                let mut ax = 0.0f32;
                let mut ay = 0.0f32;
                let mut az = 0.0f32;
                for &nb in nbs {
                    let nu = nb as usize;
                    ax += geom_ref.px[nu];
                    ay += geom_ref.py[nu];
                    az += geom_ref.pz[nu];
                }
                let inv = 1.0 / nbs.len() as f32;
                let lx = ax * inv - geom_ref.px[v];
                let ly = ay * inv - geom_ref.py[v];
                let lz = az * inv - geom_ref.pz[v];
                let dot = lx * geom_ref.nx[v] + ly * geom_ref.ny[v] + lz * geom_ref.nz[v];
                if dot > 0.0 {
                    let l_len = (lx * lx + ly * ly + lz * lz).sqrt();
                    if l_len > 1e-8 {
                        let cavity_mask = (dot / l_len).min(1.0);
                        *dst.add(v) = cur.max(cavity_mask);
                    }
                }
            }
        });
    }

    Some(out)
}

/// Strictly O(K) parallel per-leaf Auto-Mask evaluator for active sculpting brushes:
/// computes protection masks ONLY for the vertices inside `hit_leaves` in one fused parallel pass.
pub fn compute_auto_mask_for_leaves(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &Pbvh,
    hit_leaves: &[u32],
    flags: AutoMaskFlags,
    seed_vert: Option<u32>,
    view_dir: [f32; 3],
    active_face_set: u32,
) -> Option<Vec<Vec<f32>>> {
    if flags.0 == 0 || hit_leaves.is_empty() || !pbvh.is_consistent_with(geom) {
        return None;
    }
    let vc = geom.vertex_count();
    let want_front = flags.0 & AutoMaskFlags::FRONT_FACES.0 != 0;
    let seed_comp = if flags.0 & AutoMaskFlags::TOPOLOGY.0 != 0
        && let Some(seed) = seed_vert
        && (seed as usize) < vc
    {
        geom.ensure_components();
        Some(geom.adjacency.component_ids[seed as usize])
    } else {
        None
    };
    let (fset_i32, fset_u32) = if flags.0 & AutoMaskFlags::FACE_SETS.0 != 0 {
        let i32_col = match attrs.get(AttrDomain::Face, semantic::FACE_SET) {
            Some(AttrColumn::I32(fsets)) => Some(fsets.as_slice()),
            _ => None,
        };
        let u32_col = match attrs.get(AttrDomain::Face, semantic::FACE_SET) {
            Some(AttrColumn::U32(fsets)) => Some(fsets.as_slice()),
            _ => None,
        };
        if i32_col.is_some() || u32_col.is_some() {
            geom.ensure_vert_tris();
        }
        (i32_col, u32_col)
    } else {
        (None, None)
    };
    let want_fsets = fset_i32.is_some() || fset_u32.is_some();
    let want_boundary = flags.0 & AutoMaskFlags::BOUNDARY_EDGES.0 != 0;
    if want_boundary {
        geom.ensure_vert_tris();
    }
    let want_cavity = flags.0 & AutoMaskFlags::CAVITY.0 != 0;
    if want_cavity {
        geom.ensure_adjacency();
    }

    let base_mask = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
    let mut leaf_masks: Vec<Vec<f32>> = vec![Vec::new(); hit_leaves.len()];
    let out_ptr = leaf_masks.as_mut_ptr() as usize;
    let geom_ref: &GeometryStore = geom;

    parallel_for(hit_leaves.len(), 4, |lb, le| {
        let mut nb_counts: Vec<(u32, u8)> = if want_boundary { Vec::with_capacity(16) } else { Vec::new() };
        for idx in lb..le {
            let li = hit_leaves[idx];
            let Some(&leaf) = pbvh.leaves.get(li as usize) else {
                continue;
            };
            let s = leaf.vert_start as usize;
            let cnt = leaf.vert_count as usize;
            if s.saturating_add(cnt) > vc {
                unsafe { *(out_ptr as *mut Vec<f32>).add(idx) = vec![0.0f32; cnt] };
                continue;
            }
            let mut dst = if let Some(bm) = base_mask {
                bm[s..s + cnt].to_vec()
            } else {
                vec![0.0f32; cnt]
            };

            for (k, slot) in dst.iter_mut().enumerate() {
                let v = s + k;
                if want_front {
                    let dot = geom_ref.nx[v] * view_dir[0] + geom_ref.ny[v] * view_dir[1] + geom_ref.nz[v] * view_dir[2];
                    if dot <= 0.0 {
                        *slot = 1.0;
                        continue;
                    }
                }
                if let Some(sc) = seed_comp
                    && geom_ref.adjacency.component_ids[v] != sc
                {
                    *slot = 1.0;
                    continue;
                }
                if *slot >= 1.0 {
                    continue;
                }
                if want_fsets {
                    let mut ok = false;
                    for &ti in geom_ref.adjacency.tris_of(v as u32) {
                        let fi = geom_ref.tri_to_face.get(ti as usize).copied().unwrap_or(ti) as usize;
                        let fid_val = if let Some(fs) = fset_i32 {
                            fs.get(fi).copied().unwrap_or(0) as u32
                        } else if let Some(fs) = fset_u32 {
                            fs.get(fi).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        if fid_val == active_face_set {
                            ok = true;
                            break;
                        }
                    }
                    if !ok {
                        *slot = 1.0;
                        continue;
                    }
                }
                if want_boundary {
                    let vu = v as u32;
                    nb_counts.clear();
                    for &ti in geom_ref.adjacency.tris_of(vu) {
                        let tb = ti as usize * 3;
                        if tb + 2 >= geom_ref.tri_indices.len() {
                            continue;
                        }
                        for c in 0..3 {
                            let u = geom_ref.tri_indices[tb + c];
                            if u == vu {
                                continue;
                            }
                            if let Some(entry) = nb_counts.iter_mut().find(|e| e.0 == u) {
                                entry.1 = entry.1.saturating_add(1);
                            } else {
                                nb_counts.push((u, 1));
                            }
                        }
                    }
                    if nb_counts.iter().any(|&(_, c)| c == 1) {
                        *slot = 1.0;
                        continue;
                    }
                }
                if want_cavity {
                    let nbs = geom_ref.adjacency.neighbors_of(v as u32);
                    if !nbs.is_empty() {
                        let mut ax = 0.0f32;
                        let mut ay = 0.0f32;
                        let mut az = 0.0f32;
                        for &nb in nbs {
                            let nbu = nb as usize;
                            if nbu < vc {
                                ax += geom_ref.px[nbu];
                                ay += geom_ref.py[nbu];
                                az += geom_ref.pz[nbu];
                            }
                        }
                        let inv = 1.0 / nbs.len() as f32;
                        let lx = ax * inv - geom_ref.px[v];
                        let ly = ay * inv - geom_ref.py[v];
                        let lz = az * inv - geom_ref.pz[v];
                        let dot = lx * geom_ref.nx[v] + ly * geom_ref.ny[v] + lz * geom_ref.nz[v];
                        if dot > 0.0 {
                            let l_len = (lx * lx + ly * ly + lz * lz).sqrt();
                            if l_len > 1e-8 {
                                *slot = slot.max((dot / l_len).min(1.0));
                            }
                        }
                    }
                }
            }
            unsafe { *(out_ptr as *mut Vec<f32>).add(idx) = dst };
        }
    });

    Some(leaf_masks)
}

/// Applies a global Blender-style Sculpt Mesh Filter (parallelized across all unmasked vertices!).
pub fn apply_mesh_filter(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    kind: MeshFilterKind,
    strength: f32,
    iterations: u32,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 || iterations == 0 || !strength.is_finite() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Mesh Filter", geom, None, attrs));
    }

    let mask_slice = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
    let mask_p = mask_slice.map_or(0usize, |m| m.as_ptr() as usize);

    match kind {
        MeshFilterKind::Inflate => {
            let s = strength * iterations as f32;
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let nx_p = geom.nx.as_ptr() as usize;
            let ny_p = geom.ny.as_ptr() as usize;
            let nz_p = geom.nz.as_ptr() as usize;
            parallel_for(vc, 4096, |beg, end| unsafe {
                for v in beg..end {
                    let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                    if mf <= 0.0 {
                        continue;
                    }
                    let k = s * mf;
                    *(px_p as *mut f32).add(v) += *(nx_p as *const f32).add(v) * k;
                    *(py_p as *mut f32).add(v) += *(ny_p as *const f32).add(v) * k;
                    *(pz_p as *mut f32).add(v) += *(nz_p as *const f32).add(v) * k;
                }
            });
        }
        MeshFilterKind::Sphere => {
            let (cx, cy, cz) = if vc >= 16_384 {
                const CHUNK: usize = 4096;
                let n_chunks = vc.div_ceil(CHUNK);
                let mut partials = vec![[0.0f64; 3]; n_chunks];
                let p_ptr = partials.as_mut_ptr() as usize;
                let g = &*geom;
                parallel_for(n_chunks, 1, |c0, c1| {
                    for ci in c0..c1 {
                        let beg = ci * CHUNK;
                        let end = (beg + CHUNK).min(vc);
                        let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
                        for v in beg..end {
                            sx += g.px[v] as f64;
                            sy += g.py[v] as f64;
                            sz += g.pz[v] as f64;
                        }
                        unsafe {
                            *(p_ptr as *mut [f64; 3]).add(ci) = [sx, sy, sz];
                        }
                    }
                });
                partials.into_iter().fold((0.0f64, 0.0f64, 0.0f64), |acc, p| (acc.0 + p[0], acc.1 + p[1], acc.2 + p[2]))
            } else {
                let mut cx = 0.0f64;
                let mut cy = 0.0f64;
                let mut cz = 0.0f64;
                for v in 0..vc {
                    cx += geom.px[v] as f64;
                    cy += geom.py[v] as f64;
                    cz += geom.pz[v] as f64;
                }
                (cx, cy, cz)
            };
            let c = [(cx / vc as f64) as f32, (cy / vc as f64) as f32, (cz / vc as f64) as f32];
            let avg_r = if vc >= 16_384 {
                const CHUNK: usize = 4096;
                let n_chunks = vc.div_ceil(CHUNK);
                let mut partials = vec![0.0f64; n_chunks];
                let p_ptr = partials.as_mut_ptr() as usize;
                let g = &*geom;
                parallel_for(n_chunks, 1, |c0, c1| {
                    for ci in c0..c1 {
                        let beg = ci * CHUNK;
                        let end = (beg + CHUNK).min(vc);
                        let mut sum = 0.0f64;
                        for v in beg..end {
                            let dx = g.px[v] - c[0];
                            let dy = g.py[v] - c[1];
                            let dz = g.pz[v] - c[2];
                            sum += (dx * dx + dy * dy + dz * dz).sqrt() as f64;
                        }
                        unsafe {
                            *(p_ptr as *mut f64).add(ci) = sum;
                        }
                    }
                });
                partials.into_iter().sum::<f64>()
            } else {
                let mut avg_r = 0.0f64;
                for v in 0..vc {
                    avg_r += ((geom.px[v] - c[0]).powi(2) + (geom.py[v] - c[1]).powi(2) + (geom.pz[v] - c[2]).powi(2)).sqrt() as f64;
                }
                avg_r
            };
            let target_r = (avg_r / vc as f64) as f32;
            let alpha = strength.clamp(0.0, 1.0);
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            parallel_for(vc, 4096, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                for v in beg..end {
                    let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                    if mf <= 0.0 {
                        continue;
                    }
                    let dx = *px.add(v) - c[0];
                    let dy = *py.add(v) - c[1];
                    let dz = *pz.add(v) - c[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-8);
                    let new_r = r + (target_r - r) * alpha * mf;
                    let scale = new_r / r;
                    *px.add(v) = c[0] + dx * scale;
                    *py.add(v) = c[1] + dy * scale;
                    *pz.add(v) = c[2] + dz * scale;
                }
            });
        }
        MeshFilterKind::Random => {
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let nx_p = geom.nx.as_ptr() as usize;
            let ny_p = geom.ny.as_ptr() as usize;
            let nz_p = geom.nz.as_ptr() as usize;
            parallel_for(vc, 4096, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let nx = nx_p as *const f32;
                let ny = ny_p as *const f32;
                let nz = nz_p as *const f32;
                const INV_HALF_U16: f32 = 1.0 / 32767.5;
                for v in beg..end {
                    let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                    if mf <= 0.0 {
                        continue;
                    }
                    let h = ((v as u32).wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B).wrapping_mul(0xC2B2_AE35);
                    let rnd = ((h & 0xFFFF) as f32 * INV_HALF_U16) - 1.0;
                    let k = rnd * strength * mf;
                    *px.add(v) += *nx.add(v) * k;
                    *py.add(v) += *ny.add(v) * k;
                    *pz.add(v) += *nz.add(v) * k;
                }
            });
        }
        MeshFilterKind::Smooth
        | MeshFilterKind::SurfaceSmooth
        | MeshFilterKind::Sharpen
        | MeshFilterKind::RelaxFaceSets => {
            geom.ensure_adjacency();
            let alloc = |len: usize| -> Vec<f32> {
                let mut v = Vec::with_capacity(len);
                // SAFETY: `f32` is `Copy`; every index `0..len` is written by `parallel_for` before swap.
                unsafe { v.set_len(len) };
                v
            };
            let mut tx = alloc(vc);
            let mut ty = alloc(vc);
            let mut tz = alloc(vc);
            let factors: &[f32] = match kind {
                MeshFilterKind::SurfaceSmooth => &[strength.clamp(0.0, 0.7), -strength.clamp(0.0, 0.7) * 1.03],
                MeshFilterKind::Sharpen => &[-strength.clamp(0.0, 0.5)],
                _ => &[strength.clamp(0.0, 1.0)],
            };
            let is_tangential = kind == MeshFilterKind::RelaxFaceSets;

            for _ in 0..iterations {
                for &fac in factors {
                    let spx = geom.px.as_ptr() as usize;
                    let spy = geom.py.as_ptr() as usize;
                    let spz = geom.pz.as_ptr() as usize;
                    let snx = geom.nx.as_ptr() as usize;
                    let sny = geom.ny.as_ptr() as usize;
                    let snz = geom.nz.as_ptr() as usize;
                    let off_p = geom.adjacency.offsets.as_ptr() as usize;
                    let nb_p = geom.adjacency.neighbors.as_ptr() as usize;
                    let dpx = tx.as_mut_ptr() as usize;
                    let dpy = ty.as_mut_ptr() as usize;
                    let dpz = tz.as_mut_ptr() as usize;

                    parallel_for(vc, 4096, |beg, end| unsafe {
                        let px = spx as *const f32;
                        let py = spy as *const f32;
                        let pz = spz as *const f32;
                        let off = off_p as *const u32;
                        let nb = nb_p as *const u32;
                        for v in beg..end {
                            let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                            let b = *off.add(v) as usize;
                            let e = *off.add(v + 1) as usize;
                            let deg = e - b;
                            if deg == 0 || mf <= 0.0 {
                                *(dpx as *mut f32).add(v) = *px.add(v);
                                *(dpy as *mut f32).add(v) = *py.add(v);
                                *(dpz as *mut f32).add(v) = *pz.add(v);
                                continue;
                            }
                            let mut ax = 0.0f32;
                            let mut ay = 0.0f32;
                            let mut az = 0.0f32;
                            for k in b..e {
                                let ni = *nb.add(k) as usize;
                                ax += *px.add(ni);
                                ay += *py.add(ni);
                                az += *pz.add(ni);
                            }
                            let inv = 1.0 / deg as f32;
                            let mut lx = ax * inv - *px.add(v);
                            let mut ly = ay * inv - *py.add(v);
                            let mut lz = az * inv - *pz.add(v);
                            if is_tangential {
                                let nx = *(snx as *const f32).add(v);
                                let ny = *(sny as *const f32).add(v);
                                let nz = *(snz as *const f32).add(v);
                                let dot = lx * nx + ly * ny + lz * nz;
                                lx -= dot * nx;
                                ly -= dot * ny;
                                lz -= dot * nz;
                            }
                            let t = fac * mf;
                            *(dpx as *mut f32).add(v) = *px.add(v) + lx * t;
                            *(dpy as *mut f32).add(v) = *py.add(v) + ly * t;
                            *(dpz as *mut f32).add(v) = *pz.add(v) + lz * t;
                        }
                    });
                    std::mem::swap(&mut geom.px, &mut tx);
                    std::mem::swap(&mut geom.py, &mut ty);
                    std::mem::swap(&mut geom.pz, &mut tz);
                }
            }
        }
    }

    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    vc as u32
}

/// Real XPBD Cloth Simulation step (used for both Global Cloth Filter and localized Cloth Brush!).
/// Preserves edge rest lengths via iterative XPBD distance constraints while applying external forces.
#[allow(clippy::too_many_arguments)]
pub fn cloth_sim_step(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    force_kind: ClothForceKind,
    force_center: [f32; 3],
    force_dir: [f32; 3],
    radius: f32, // <= 0 => global cloth filter; > 0 => localized Cloth Brush!
    strength: f32,
    substeps: u32,
    protected: Option<LeafMasks<'_>>,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0
        || geom.tri_indices.is_empty()
        || !radius.is_finite()
        || !strength.is_finite()
        || !force_center.iter().all(|v| v.is_finite())
        || !force_dir.iter().all(|v| v.is_finite())
    {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Cloth Simulation", geom, None, attrs));
    }

    // Strictly O(K) localized Cloth Brush fast path when `radius > 0` and PBVH is valid!
    if radius > 0.0 && pbvh.is_consistent_with(geom) && !pbvh.leaves.is_empty() {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(force_center, radius, &mut hit_leaves);
        if hit_leaves.is_empty() {
            return 0;
        }
        let mask_slice = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
        let r2 = radius * radius;
        let inv_r = 1.0 / radius;
        let mut global_to_local: HashMap<usize, usize> = det_map_with_capacity(hit_leaves.len() * 128);
        let mut local_verts: Vec<usize> = Vec::with_capacity(hit_leaves.len() * 128);
        let mut local_inv_mass: Vec<f32> = Vec::with_capacity(hit_leaves.len() * 128);
        let mut active_local: Vec<usize> = Vec::new();
        let mut touched_leaves: Vec<u32> = Vec::new();

        for &li in &hit_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let e = s + leaf.vert_count as usize;
            let leaf_mask = protected.and_then(|masks| masks.of(li)).or_else(|| mask_slice.map(|mask| &mask[s..e]));
            let mut leaf_active = false;
            for v in s..e {
                let mf = leaf_mask.map_or(1.0, |m| (1.0 - m[v - s]).max(0.0));
                if mf <= 0.0 {
                    continue;
                }
                let dx = geom.px[v] - force_center[0];
                let dy = geom.py[v] - force_center[1];
                let dz = geom.pz[v] - force_center[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= r2 {
                    let t = d2.sqrt() * inv_r;
                    let omt = 1.0 - t;
                    let w = mf * omt * omt * (1.0 + 2.0 * t);
                    if w > 1e-4 {
                        let idx = local_verts.len();
                        global_to_local.insert(v, idx);
                        local_verts.push(v);
                        local_inv_mass.push(w);
                        active_local.push(idx);
                        leaf_active = true;
                    }
                }
            }
            if leaf_active {
                touched_leaves.push(li);
            }
        }
        if active_local.is_empty() {
            return 0;
        }

        // Extract unique edges touching at least one active vertex strictly from `hit_leaves` triangles!
        let mut seen_edges: HashSet<u64> = det_set_with_capacity(active_local.len() * 3);
        let mut constraints: Vec<(usize, usize, f32, f32, f32)> = Vec::with_capacity(active_local.len() * 3);
        for &li in &touched_leaves {
            for &tid in pbvh.leaf_tris_slice(li as usize) {
                let tb = tid as usize * 3;
                if tb + 2 >= geom.tri_indices.len() {
                    continue;
                }
                let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
                if (tri[0] as usize) >= vc || (tri[1] as usize) >= vc || (tri[2] as usize) >= vc {
                    continue;
                }
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let ai = a as usize;
                    let bi = b as usize;
                    let la_opt = global_to_local.get(&ai).copied();
                    let lb_opt = global_to_local.get(&bi).copied();
                    if la_opt.is_none() && lb_opt.is_none() {
                        continue;
                    }
                    let key = if a < b {
                        ((a as u64) << 32) | (b as u64)
                    } else {
                        ((b as u64) << 32) | (a as u64)
                    };
                    if seen_edges.insert(key) {
                        let la = la_opt.unwrap_or_else(|| {
                            let idx = local_verts.len();
                            global_to_local.insert(ai, idx);
                            local_verts.push(ai);
                            local_inv_mass.push(0.0);
                            idx
                        });
                        let lb = lb_opt.unwrap_or_else(|| {
                            let idx = local_verts.len();
                            global_to_local.insert(bi, idx);
                            local_verts.push(bi);
                            local_inv_mass.push(0.0);
                            idx
                        });
                        let wa = local_inv_mass[la];
                        let wb = local_inv_mass[lb];
                        let wsum = wa + wb;
                        if wsum <= 1e-8 {
                            continue;
                        }
                        let inv_w = 0.85 / wsum;
                        let rest = ((geom.px[bi] - geom.px[ai]).powi(2)
                            + (geom.py[bi] - geom.py[ai]).powi(2)
                            + (geom.pz[bi] - geom.pz[ai]).powi(2))
                        .sqrt();
                        constraints.push((ai, bi, rest, wa * inv_w, wb * inv_w));
                    }
                }
            }
        }

        let local_n = local_verts.len();
        let steps = substeps.clamp(1, 16);
        let dt = 1.0 / steps as f32;
        let inv_dt = steps as f32;
        let mut vx = vec![0.0f32; local_n];
        let mut vy = vec![0.0f32; local_n];
        let mut vz = vec![0.0f32; local_n];
        let mut prev_x = vec![0.0f32; local_n];
        let mut prev_y = vec![0.0f32; local_n];
        let mut prev_z = vec![0.0f32; local_n];

        for _ in 0..steps {
            for &lv in &active_local {
                let v = local_verts[lv];
                prev_x[lv] = geom.px[v];
                prev_y[lv] = geom.py[v];
                prev_z[lv] = geom.pz[v];
                let (fx, fy, fz) = match force_kind {
                    ClothForceKind::Gravity => (force_dir[0] * strength, force_dir[1] * strength, force_dir[2] * strength),
                    ClothForceKind::Inflate => (geom.nx[v] * strength, geom.ny[v] * strength, geom.nz[v] * strength),
                    ClothForceKind::Expand => {
                        let dx = geom.px[v] - force_center[0];
                        let dy = geom.py[v] - force_center[1];
                        let dz = geom.pz[v] - force_center[2];
                        let s = strength / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        (dx * s, dy * s, dz * s)
                    }
                    ClothForceKind::Pinch => {
                        let dx = force_center[0] - geom.px[v];
                        let dy = force_center[1] - geom.py[v];
                        let dz = force_center[2] - geom.pz[v];
                        (dx * strength, dy * strength, dz * strength)
                    }
                };
                let w = local_inv_mass[lv];
                vx[lv] = (vx[lv] + fx * dt) * 0.92;
                vy[lv] = (vy[lv] + fy * dt) * 0.92;
                vz[lv] = (vz[lv] + fz * dt) * 0.92;
                geom.px[v] += vx[lv] * dt * w;
                geom.py[v] += vy[lv] * dt * w;
                geom.pz[v] += vz[lv] * dt * w;
            }
            for _ in 0..3 {
                for &(a, b, rest, wa_s, wb_s) in &constraints {
                    let dx = geom.px[b] - geom.px[a];
                    let dy = geom.py[b] - geom.py[a];
                    let dz = geom.pz[b] - geom.pz[a];
                    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-8);
                    let corr = (len - rest) / len;
                    if wa_s > 0.0 {
                        let s = corr * wa_s;
                        geom.px[a] += dx * s;
                        geom.py[a] += dy * s;
                        geom.pz[a] += dz * s;
                    }
                    if wb_s > 0.0 {
                        let s = corr * wb_s;
                        geom.px[b] -= dx * s;
                        geom.py[b] -= dy * s;
                        geom.pz[b] -= dz * s;
                    }
                }
            }
            for &lv in &active_local {
                let v = local_verts[lv];
                vx[lv] = (geom.px[v] - prev_x[lv]) * inv_dt;
                vy[lv] = (geom.py[v] - prev_y[lv]) * inv_dt;
                vz[lv] = (geom.pz[v] - prev_z[lv]) * inv_dt;
            }
        }

        let mut dirty_ranges = Vec::with_capacity(touched_leaves.len());
        let mut dirty_boundary_verts = Vec::new();
        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);
        for &li in &touched_leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let r = unsafe {
                crate::zig_ffi::dm_zig_compute_aabb_range(
                    geom.px.as_ptr().add(s),
                    geom.py.as_ptr().add(s),
                    geom.pz.as_ptr().add(s),
                    leaf.vert_count as usize,
                )
            };
            let mut aabb = crate::geometry::Aabb::from_zig(r);
            let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
            for &bv in bnd {
                let bi = bv as usize;
                if bi < vc {
                    aabb.expand_point([geom.px[bi], geom.py[bi], geom.pz[bi]]);
                }
            }
            dirty_boundary_verts.extend_from_slice(bnd);
            pbvh.set_leaf_aabb(li as usize, aabb);
            dirty_ranges.push(crate::dirty::DirtyRange::new(leaf.vert_start, leaf.vert_count));
            dirty.mark_vertex_range(leaf.vert_start, leaf.vert_count, flags);
        }
        pbvh.refit_leaves(&touched_leaves);
        DirtyTracker::coalesce_ranges(&mut dirty_ranges);
        let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
            &dirty_ranges,
            Some(&dirty_boundary_verts),
        );
        let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
        for br in boundary_ranges {
            dirty.mark_vertex_range(br.start, br.count, nrm_flags);
        }
        return active_local.len() as u32;
    }

    // Collect active vertices and their incident edges + rest lengths.
    let mask_slice = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
    let r2 = if radius > 0.0 { radius * radius } else { f32::INFINITY };
    let inv_r = if radius > 0.0 { 1.0 / radius } else { 0.0 };
    let mut inv_mass = vec![0.0f32; vc];
    let mut active_verts = Vec::new();
    for v in 0..vc {
        let mf = mask_slice.map_or(1.0, |m| (1.0 - m[v]).max(0.0));
        if mf <= 0.0 {
            continue;
        }
        let dx = geom.px[v] - force_center[0];
        let dy = geom.py[v] - force_center[1];
        let dz = geom.pz[v] - force_center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= r2 {
            let w = if radius > 0.0 {
                let t = d2.sqrt() * inv_r;
                let omt = 1.0 - t;
                omt * omt * (1.0 + 2.0 * t)
            } else {
                1.0
            };
            inv_mass[v] = mf * w;
            if inv_mass[v] > 1e-4 {
                active_verts.push(v);
            }
        }
    }
    if active_verts.is_empty() {
        return 0;
    }

    // Extract unique edges touching at least one active vertex with their rest lengths.
    let mut constraints: Vec<(usize, usize, f32, f32, f32)> = Vec::with_capacity(active_verts.len() * 3);
    if geom.tri_count() >= 4096 && active_verts.len() >= 1024 {
        let mut deg = vec![0u32; vc];
        for tri in geom.tri_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let ai = a as usize;
                let bi = b as usize;
                if inv_mass[ai] + inv_mass[bi] > 1e-8 {
                    let lo = ai.min(bi);
                    deg[lo] += 1;
                }
            }
        }
        let mut off = vec![0usize; vc + 1];
        for v in 0..vc {
            off[v + 1] = off[v] + deg[v] as usize;
        }
        let total = off[vc];
        let mut hi_flat: Vec<u32> = Vec::with_capacity(total);
        // SAFETY: Every slot in `0..total` is written once before being read.
        unsafe { hi_flat.set_len(total); }
        let mut cursor = off[..vc].to_vec();
        for tri in geom.tri_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let ai = a as usize;
                let bi = b as usize;
                if inv_mass[ai] + inv_mass[bi] > 1e-8 {
                    let (lo, hi) = if ai < bi { (ai, b) } else { (bi, a) };
                    let pos = cursor[lo];
                    cursor[lo] = pos + 1;
                    hi_flat[pos] = hi;
                }
            }
        }
        for lo in 0..vc {
            let s = off[lo];
            let e = off[lo + 1];
            if s == e {
                continue;
            }
            let slice = &mut hi_flat[s..e];
            if slice.len() > 1 {
                slice.sort_unstable();
            }
            let wa = inv_mass[lo];
            let ax = geom.px[lo];
            let ay = geom.py[lo];
            let az = geom.pz[lo];
            let mut prev = u32::MAX;
            for &hi_u32 in slice.iter() {
                if hi_u32 == prev {
                    continue;
                }
                prev = hi_u32;
                let bi = hi_u32 as usize;
                let wb = inv_mass[bi];
                let inv_w = 0.85 / (wa + wb);
                let dx = geom.px[bi] - ax;
                let dy = geom.py[bi] - ay;
                let dz = geom.pz[bi] - az;
                let rest = (dx * dx + dy * dy + dz * dz).sqrt();
                constraints.push((lo, bi, rest, wa * inv_w, wb * inv_w));
            }
        }
    } else {
        let mut seen_edges: HashSet<u64> = det_set_with_capacity(active_verts.len() * 3);
        for tri in geom.tri_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let ai = a as usize;
                let bi = b as usize;
                let wa = inv_mass[ai];
                let wb = inv_mass[bi];
                let wsum = wa + wb;
                if wsum > 1e-8 {
                    let key = if a < b {
                        ((a as u64) << 32) | (b as u64)
                    } else {
                        ((b as u64) << 32) | (a as u64)
                    };
                    if seen_edges.insert(key) {
                        let inv_w = 0.85 / wsum;
                        let dx = geom.px[bi] - geom.px[ai];
                        let dy = geom.py[bi] - geom.py[ai];
                        let dz = geom.pz[bi] - geom.pz[ai];
                        let rest = (dx * dx + dy * dy + dz * dz).sqrt();
                        constraints.push((ai, bi, rest, wa * inv_w, wb * inv_w));
                    }
                }
            }
        }
    }

    let steps = substeps.clamp(1, 16);
    let dt = 1.0 / steps as f32;
    let inv_dt = steps as f32;
    let mut vx = vec![0.0f32; vc];
    let mut vy = vec![0.0f32; vc];
    let mut vz = vec![0.0f32; vc];
    let mut prev_x = vec![0.0f32; vc];
    let mut prev_y = vec![0.0f32; vc];
    let mut prev_z = vec![0.0f32; vc];

    let par_active = active_verts.len() >= 8192;
    let active_ref = &active_verts;
    let inv_mass_ref = &inv_mass;
    let nx_ref = &geom.nx;
    let ny_ref = &geom.ny;
    let nz_ref = &geom.nz;
    let px_p = geom.px.as_mut_ptr() as usize;
    let py_p = geom.py.as_mut_ptr() as usize;
    let pz_p = geom.pz.as_mut_ptr() as usize;
    let vx_p = vx.as_mut_ptr() as usize;
    let vy_p = vy.as_mut_ptr() as usize;
    let vz_p = vz.as_mut_ptr() as usize;
    let prx_p = prev_x.as_mut_ptr() as usize;
    let pry_p = prev_y.as_mut_ptr() as usize;
    let prz_p = prev_z.as_mut_ptr() as usize;

    for _ in 0..steps {
        if par_active {
            // `active_verts` holds strictly distinct vertex indices in `0..vc`.
            parallel_for(active_ref.len(), 4096, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let vx_m = vx_p as *mut f32;
                let vy_m = vy_p as *mut f32;
                let vz_m = vz_p as *mut f32;
                let prx = prx_p as *mut f32;
                let pry = pry_p as *mut f32;
                let prz = prz_p as *mut f32;
                for i in beg..end {
                    let v = active_ref[i];
                    let x = *px.add(v);
                    let y = *py.add(v);
                    let z = *pz.add(v);
                    *prx.add(v) = x;
                    *pry.add(v) = y;
                    *prz.add(v) = z;
                    let (fx, fy, fz) = match force_kind {
                        ClothForceKind::Gravity => (force_dir[0] * strength, force_dir[1] * strength, force_dir[2] * strength),
                        ClothForceKind::Inflate => (nx_ref[v] * strength, ny_ref[v] * strength, nz_ref[v] * strength),
                        ClothForceKind::Expand => {
                            let dx = x - force_center[0];
                            let dy = y - force_center[1];
                            let dz = z - force_center[2];
                            let s = strength / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                            (dx * s, dy * s, dz * s)
                        }
                        ClothForceKind::Pinch => (
                            (force_center[0] - x) * strength,
                            (force_center[1] - y) * strength,
                            (force_center[2] - z) * strength,
                        ),
                    };
                    let w = inv_mass_ref[v];
                    let nvx = (*vx_m.add(v) + fx * dt) * 0.92;
                    let nvy = (*vy_m.add(v) + fy * dt) * 0.92;
                    let nvz = (*vz_m.add(v) + fz * dt) * 0.92;
                    *vx_m.add(v) = nvx;
                    *vy_m.add(v) = nvy;
                    *vz_m.add(v) = nvz;
                    *px.add(v) = x + nvx * dt * w;
                    *py.add(v) = y + nvy * dt * w;
                    *pz.add(v) = z + nvz * dt * w;
                }
            });
        } else {
            for &v in active_ref {
                prev_x[v] = geom.px[v];
                prev_y[v] = geom.py[v];
                prev_z[v] = geom.pz[v];
                let (fx, fy, fz) = match force_kind {
                    ClothForceKind::Gravity => (force_dir[0] * strength, force_dir[1] * strength, force_dir[2] * strength),
                    ClothForceKind::Inflate => (geom.nx[v] * strength, geom.ny[v] * strength, geom.nz[v] * strength),
                    ClothForceKind::Expand => {
                        let dx = geom.px[v] - force_center[0];
                        let dy = geom.py[v] - force_center[1];
                        let dz = geom.pz[v] - force_center[2];
                        let s = strength / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                        (dx * s, dy * s, dz * s)
                    }
                    ClothForceKind::Pinch => {
                        let dx = force_center[0] - geom.px[v];
                        let dy = force_center[1] - geom.py[v];
                        let dz = force_center[2] - geom.pz[v];
                        (dx * strength, dy * strength, dz * strength)
                    }
                };
                let w = inv_mass[v];
                vx[v] = (vx[v] + fx * dt) * 0.92;
                vy[v] = (vy[v] + fy * dt) * 0.92;
                vz[v] = (vz[v] + fz * dt) * 0.92;
                geom.px[v] += vx[v] * dt * w;
                geom.py[v] += vy[v] * dt * w;
                geom.pz[v] += vz[v] * dt * w;
            }
        }

        // XPBD edge distance constraint projection (3 Gauss-Seidel iterations per substep).
        for _ in 0..3 {
            for &(a, b, rest, wa_s, wb_s) in &constraints {
                let dx = geom.px[b] - geom.px[a];
                let dy = geom.py[b] - geom.py[a];
                let dz = geom.pz[b] - geom.pz[a];
                let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-8);
                let corr = (len - rest) / len;
                if wa_s > 0.0 {
                    let s = corr * wa_s;
                    geom.px[a] += dx * s;
                    geom.py[a] += dy * s;
                    geom.pz[a] += dz * s;
                }
                if wb_s > 0.0 {
                    let s = corr * wb_s;
                    geom.px[b] -= dx * s;
                    geom.py[b] -= dy * s;
                    geom.pz[b] -= dz * s;
                }
            }
        }

        if par_active {
            parallel_for(active_ref.len(), 4096, |beg, end| unsafe {
                let px = px_p as *const f32;
                let py = py_p as *const f32;
                let pz = pz_p as *const f32;
                let vx_m = vx_p as *mut f32;
                let vy_m = vy_p as *mut f32;
                let vz_m = vz_p as *mut f32;
                let prx = prx_p as *const f32;
                let pry = pry_p as *const f32;
                let prz = prz_p as *const f32;
                for i in beg..end {
                    let v = active_ref[i];
                    *vx_m.add(v) = (*px.add(v) - *prx.add(v)) * inv_dt;
                    *vy_m.add(v) = (*py.add(v) - *pry.add(v)) * inv_dt;
                    *vz_m.add(v) = (*pz.add(v) - *prz.add(v)) * inv_dt;
                }
            });
        } else {
            for &v in active_ref {
                vx[v] = (geom.px[v] - prev_x[v]) * inv_dt;
                vy[v] = (geom.py[v] - prev_y[v]) * inv_dt;
                vz[v] = (geom.pz[v] - prev_z[v]) * inv_dt;
            }
        }
    }

    geom.recompute_normals_full();
    geom.recompute_aabb();
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    active_verts.len() as u32
}

/// Global Sculpt Color Filter on `COLOR0` RGBA vertex layer.
pub fn apply_color_filter(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    kind: ColorFilterKind,
    rgba_or_param: [f32; 4],
    strength: f32,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    let prev_len = attrs
        .get(AttrDomain::Vertex, semantic::COLOR0)
        .map_or(0, |c| c.len());
    if prev_len != vc {
        if let AttrColumn::Vec4(c) =
            attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc)
        {
            if prev_len < vc {
                c[prev_len..vc].fill([1.0, 1.0, 1.0, 1.0]);
            }
        }
    }
    if kind == ColorFilterKind::Smooth {
        geom.ensure_adjacency();
    }
    let color_key = (AttrDomain::Vertex, semantic::COLOR0.to_string());
    let Some(mut color_col) = attrs.columns.remove(&color_key) else {
        return 0;
    };
    let mask_slice = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
    let mask_p = mask_slice.map_or(0usize, |m| m.as_ptr() as usize);

    if let AttrColumn::Vec4(cols) = &mut color_col {
        let n = vc.min(cols.len());
        match kind {
            ColorFilterKind::Fill => {
                let s = strength.clamp(0.0, 1.0);
                let cp = cols.as_mut_ptr() as usize;
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = cp as *mut [f32; 4];
                    for v in beg..end {
                        let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 } * s;
                        let col = &mut *dst.add(v);
                        for c in 0..4 {
                            col[c] = (col[c] + (rgba_or_param[c] - col[c]) * mf).clamp(0.0, 1.0);
                        }
                    }
                });
            }
            ColorFilterKind::Brightness => {
                let delta = rgba_or_param[0] * strength;
                let cp = cols.as_mut_ptr() as usize;
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = cp as *mut [f32; 4];
                    for v in beg..end {
                        let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                        let col = &mut *dst.add(v);
                        for c in 0..3 {
                            col[c] = (col[c] + delta * mf).clamp(0.0, 1.0);
                        }
                    }
                });
            }
            ColorFilterKind::Contrast => {
                let factor = (1.0 + rgba_or_param[0] * strength).max(0.0);
                let cp = cols.as_mut_ptr() as usize;
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = cp as *mut [f32; 4];
                    for v in beg..end {
                        let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                        let col = &mut *dst.add(v);
                        for c in 0..3 {
                            let target = ((col[c] - 0.5) * factor + 0.5).clamp(0.0, 1.0);
                            col[c] += (target - col[c]) * mf;
                        }
                    }
                });
            }
            ColorFilterKind::Saturation => {
                let sat = (1.0 + rgba_or_param[0] * strength).max(0.0);
                let cp = cols.as_mut_ptr() as usize;
                parallel_for(n, 4096, |beg, end| unsafe {
                    let dst = cp as *mut [f32; 4];
                    for v in beg..end {
                        let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                        let col = &mut *dst.add(v);
                        let luma = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2];
                        for c in 0..3 {
                            let target = (luma + (col[c] - luma) * sat).clamp(0.0, 1.0);
                            col[c] += (target - col[c]) * mf;
                        }
                    }
                });
            }
            ColorFilterKind::Smooth => {
                let s = strength.clamp(0.0, 1.0);
                let snapshot = cols.clone();
                let snap_ref = &snapshot;
                let adj_ref = &geom.adjacency;
                let cp = cols.as_mut_ptr() as usize;
                parallel_for(n, 2048, |beg, end| unsafe {
                    let dst = cp as *mut [f32; 4];
                    for v in beg..end {
                        let nbs = adj_ref.neighbors_of(v as u32);
                        if nbs.is_empty() {
                            continue;
                        }
                        let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 } * s;
                        let mut avg = [0.0f32; 4];
                        for &nb in nbs {
                            let sc = snap_ref[nb as usize];
                            for c in 0..4 {
                                avg[c] += sc[c];
                            }
                        }
                        let inv = 1.0 / nbs.len() as f32;
                        let cur = snap_ref[v];
                        let col = &mut *dst.add(v);
                        for c in 0..4 {
                            col[c] = cur[c] + (avg[c] * inv - cur[c]) * mf;
                        }
                    }
                });
            }
        }
    }
    attrs.columns.insert(color_key, color_col);

    dirty.mark_attribute_dirty(DirtyFlags::COLORS_PAINT.union(DirtyFlags::RENDER_PACKED), None);
    vc as u32
}

/// Sculpt Mask Extract: extracts all triangles with average mask >= `threshold` into a brand-new solidified `Mesh`!
pub fn mask_extract(mesh: &Mesh, threshold: f32, thickness: f32) -> Option<Mesh> {
    let mask = mesh.attrs.sculpt_mask()?;
    let vc = mesh.geom.vertex_count();
    if mask.len() != vc {
        return None;
    }
    let mut remap = vec![u32::MAX; vc];
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut face_verts: Vec<u32> = Vec::new();

    for tri in mesh.geom.tri_indices.chunks_exact(3) {
        let avg = (mask[tri[0] as usize] + mask[tri[1] as usize] + mask[tri[2] as usize]) * (1.0 / 3.0);
        if avg >= threshold {
            for &v in tri {
                let vi = v as usize;
                let mut nv = remap[vi];
                if nv == u32::MAX {
                    nv = pos.len() as u32;
                    pos.push(mesh.geom.vertex_pos(v));
                    remap[vi] = nv;
                }
                face_verts.push(nv);
            }
            face_offsets.push(face_verts.len() as u32);
        }
    }
    if face_verts.is_empty() {
        return None;
    }
    let mut extracted = Mesh::from_polygons(format!("{}_Extracted", mesh.name), &pos, &face_offsets, &face_verts);
    if thickness.abs() > 1e-6 {
        extracted.solidify(thickness, 1.0);
    }
    Some(extracted)
}

/// Sculpt Mask Slice: deletes all faces whose vertices exceed `threshold` mask cleanly!
pub fn mask_slice(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    threshold: f32,
) -> EditResult {
    let vc = geom.vertex_count();
    let Some(mask) = attrs.sculpt_mask().filter(|m| m.len() == vc).map(|m| m.to_vec()) else {
        return EditResult {
            vert_count: vc as u32,
            edge_count: 0,
            face_count: geom.tri_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    };
    let mut kept_tris = Vec::with_capacity(geom.tri_indices.len());
    let mut from = Vec::with_capacity(geom.tri_count());
    for (t, tri) in geom.tri_indices.chunks_exact(3).enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= vc || b >= vc || c >= vc {
            continue;
        }
        let avg = (mask[a] + mask[b] + mask[c]) * (1.0 / 3.0);
        if avg < threshold {
            kept_tris.extend_from_slice(tri);
            from.push(geom.tri_to_face.get(t).copied().unwrap_or(t as u32));
        }
    }
    if from.len() == geom.tri_count() {
        return EditResult {
            vert_count: vc as u32,
            edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(geom.tri_count(), |t| t.live_face_count()) as u32,
            tri_count: geom.tri_count() as u32,
        };
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Mask Slice", geom, topo.as_ref(), attrs));
    }
    let mut carry = Carry::new(geom, topo.as_ref(), attrs);
    let mut kept = Vec::with_capacity(vc);

    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut new_geom = GeometryStore::with_capacity(geom.vertex_count(), kept_tris.len() / 3);
    for tri in kept_tris.chunks_exact(3) {
        let mut mapped = [0u32; 3];
        for k in 0..3 {
            let old = tri[k] as usize;
            if remap[old] == u32::MAX {
                remap[old] = new_geom.push_vertex([geom.px[old], geom.py[old], geom.pz[old]]);
                kept.push(old as u32);
            }
            mapped[k] = remap[old];
        }
        new_geom.tri_indices.extend_from_slice(&mapped);
    }
    new_geom.tri_to_face = (0..new_geom.tri_count() as u32).collect();
    new_geom.recompute_normals_full();
    new_geom.recompute_aabb();

    let vc = new_geom.vertex_count();
    let tc = new_geom.tri_count();
    carry.keep_verts(&kept);
    carry.faces_from(from);
    carry.finish_triangles(&new_geom, topo, attrs);
    *geom = new_geom;
    pbvh.invalidate();
    dirty.mark_all_dirty(vc as u32);
    EditResult {
        vert_count: vc as u32,
        edge_count: (tc * 3 / 2) as u32,
        face_count: tc as u32,
        tri_count: tc as u32,
    }
}

/// Box Mask gesture: sets mask to `value` for every vertex inside world-space AABB `[min, max]`.
pub fn box_mask(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    min: [f32; 3],
    max: [f32; 3],
    value: f32,
) -> u32 {
    let vc = geom.vertex_count();
    let mask = attrs.ensure_sculpt_mask(vc);
    let val = value.clamp(0.0, 1.0);
    let hit = if vc >= 8192 {
        let hit_cnt = std::sync::atomic::AtomicU32::new(0);
        let mask_p = mask.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let dst = mask_p as *mut f32;
            let mut local = 0u32;
            for v in beg..end {
                let x = geom.px[v];
                let y = geom.py[v];
                let z = geom.pz[v];
                if x >= min[0] && x <= max[0] && y >= min[1] && y <= max[1] && z >= min[2] && z <= max[2] {
                    *dst.add(v) = val;
                    local += 1;
                }
            }
            if local > 0 {
                hit_cnt.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
            }
        });
        hit_cnt.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        let mut h = 0u32;
        for v in 0..vc {
            if geom.px[v] >= min[0]
                && geom.px[v] <= max[0]
                && geom.py[v] >= min[1]
                && geom.py[v] <= max[1]
                && geom.pz[v] >= min[2]
                && geom.pz[v] <= max[2]
            {
                mask[v] = val;
                h += 1;
            }
        }
        h
    };
    if hit > 0 {
        dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
    }
    hit
}

/// Line Project gesture: flattens all unmasked vertices on the positive side of plane `(origin, normal)` onto the plane!
pub fn line_project(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    plane_origin: [f32; 3],
    plane_normal: [f32; 3],
) -> u32 {
    let nlen = (plane_normal[0].powi(2) + plane_normal[1].powi(2) + plane_normal[2].powi(2)).sqrt();
    if nlen < 1e-12 {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Line Project", geom, None, attrs));
    }
    let n = [plane_normal[0] / nlen, plane_normal[1] / nlen, plane_normal[2] / nlen];
    let vc = geom.vertex_count();
    let mask = attrs.sculpt_mask().filter(|m| m.len() == vc);
    let moved = if vc >= 8192 {
        let moved_cnt = std::sync::atomic::AtomicU32::new(0);
        let mask_p = mask.map_or(0usize, |m| m.as_ptr() as usize);
        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |beg, end| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let mut local = 0u32;
            for v in beg..end {
                let mf = if mask_p != 0 { (1.0 - *(mask_p as *const f32).add(v)).max(0.0) } else { 1.0 };
                if mf <= 0.0 {
                    continue;
                }
                let x = *px.add(v);
                let y = *py.add(v);
                let z = *pz.add(v);
                let d = (x - plane_origin[0]) * n[0] + (y - plane_origin[1]) * n[1] + (z - plane_origin[2]) * n[2];
                if d > 0.0 {
                    let shift = d * mf;
                    *px.add(v) = x - n[0] * shift;
                    *py.add(v) = y - n[1] * shift;
                    *pz.add(v) = z - n[2] * shift;
                    local += 1;
                }
            }
            if local > 0 {
                moved_cnt.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
            }
        });
        moved_cnt.into_inner()
    } else {
        let mut local = 0u32;
        for v in 0..vc {
            let mf = mask.map_or(1.0, |m| (1.0 - m[v]).max(0.0));
            if mf <= 0.0 {
                continue;
            }
            let d = (geom.px[v] - plane_origin[0]) * n[0]
                + (geom.py[v] - plane_origin[1]) * n[1]
                + (geom.pz[v] - plane_origin[2]) * n[2];
            if d > 0.0 {
                let shift = d * mf;
                geom.px[v] -= n[0] * shift;
                geom.py[v] -= n[1] * shift;
                geom.pz[v] -= n[2] * shift;
                local += 1;
            }
        }
        local
    };
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_cube;

    #[test]
    fn topology_auto_mask_protects_disconnected_shell_and_invalidates_on_join() {
        let mut mesh = make_cube(1.0);
        let shell_a_vc = mesh.geom.vertex_count();
        let shell_b = make_cube(1.0);
        let base = mesh.geom.vertex_count() as u32;
        for v in 0..shell_b.geom.vertex_count() {
            mesh.geom.push_vertex([shell_b.geom.px[v] + 1.5, shell_b.geom.py[v], shell_b.geom.pz[v]]);
        }
        for tri in shell_b.geom.tri_indices.chunks_exact(3) {
            mesh.geom.push_triangle(tri[0] + base, tri[1] + base, tri[2] + base, 0);
        }
        mesh.ensure_pbvh(false);

        let seed = 0u32;
        let full = compute_auto_mask(
            &mut mesh.geom,
            &mesh.attrs,
            AutoMaskFlags::TOPOLOGY,
            Some(seed),
            [0.0, 0.0, 1.0],
            0,
        )
        .expect("topology mask");
        let all_leaves: Vec<u32> = (0..mesh.pbvh.leaves.len() as u32).collect();
        let leaf_masks = compute_auto_mask_for_leaves(
            &mut mesh.geom,
            &mesh.attrs,
            &mesh.pbvh,
            &all_leaves,
            AutoMaskFlags::TOPOLOGY,
            Some(seed),
            [0.0, 0.0, 1.0],
            0,
        )
        .expect("leaf topology mask");

        let mut unmasked = 0usize;
        let mut masked = 0usize;
        for (li, masks) in leaf_masks.iter().enumerate() {
            let leaf = mesh.pbvh.leaves[li];
            for (k, &m) in masks.iter().enumerate() {
                let v = leaf.vert_start as usize + k;
                assert_eq!(m, full[v], "leaf mask must match full mask for vertex {v}");
                if m == 0.0 { unmasked += 1; } else { masked += 1; }
            }
        }
        assert_eq!(unmasked, shell_a_vc);
        assert_eq!(masked, shell_b.geom.vertex_count());

        // Connecting the two shells with a bridge triangle invalidates components and unmasks all vertices.
        let other = full.iter().position(|&m| m == 1.0).unwrap() as u32;
        mesh.geom.push_triangle(seed, other, (seed + 1) % (mesh.geom.vertex_count() as u32), 0);
        assert!(!mesh.geom.adjacency.components_valid);
        let merged = compute_auto_mask(
            &mut mesh.geom,
            &mesh.attrs,
            AutoMaskFlags::TOPOLOGY,
            Some(seed),
            [0.0, 0.0, 1.0],
            0,
        )
        .unwrap();
        assert!(merged.iter().all(|&m| m == 0.0), "bridged shells must belong to one component");
    }
}
