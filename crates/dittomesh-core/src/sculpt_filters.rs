//! Sculpt Auto-Masking, Global Mesh/Cloth/Color Filters, Mask Extract/Slice, and Box/Line Gestures.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::scene::Mesh;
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
        for v in 0..vc {
            let dot = geom.nx[v] * view_dir[0] + geom.ny[v] * view_dir[1] + geom.nz[v] * view_dir[2];
            if dot <= 0.0 {
                out[v] = 1.0;
            }
        }
    }

    // 2. Topology-Connected Island auto-mask: protect vertices not connected to `seed_vert`.
    if flags.0 & AutoMaskFlags::TOPOLOGY.0 != 0
        && let Some(seed) = seed_vert
        && (seed as usize) < vc
    {
        geom.ensure_adjacency();
        let mut reachable = BitSet::new(vc);
        let mut q = VecDeque::new();
        reachable.set(seed as usize, true);
        q.push_back(seed);
        while let Some(v) = q.pop_front() {
            for &nb in geom.adjacency.neighbors_of(v) {
                if !reachable.get(nb as usize) {
                    reachable.set(nb as usize, true);
                    q.push_back(nb);
                }
            }
        }
        for v in 0..vc {
            if !reachable.get(v) {
                out[v] = 1.0;
            }
        }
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
            for v in 0..vc {
                if !allowed.get(v) {
                    out[v] = 1.0;
                }
            }
        }
    }

    // 4. Boundary-Edges auto-mask: protect vertices on open mesh boundaries.
    if flags.0 & AutoMaskFlags::BOUNDARY_EDGES.0 != 0 {
        let mut edge_cnt: HashMap<(u32, u32), u32> = HashMap::with_capacity(geom.tri_count() * 2);
        for tri in geom.tri_indices.chunks_exact(3) {
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_cnt.entry(key).or_insert(0) += 1;
            }
        }
        for ((a, b), cnt) in edge_cnt {
            if cnt == 1 {
                out[a as usize] = 1.0;
                out[b as usize] = 1.0;
            }
        }
    }

    // 5. Cavity auto-mask: protects concave crevices (positive mean curvature into normal).
    if flags.0 & AutoMaskFlags::CAVITY.0 != 0 {
        geom.ensure_adjacency();
        for v in 0..vc {
            let nbs = geom.adjacency.neighbors_of(v as u32);
            if nbs.is_empty() {
                continue;
            }
            let mut ax = 0.0f32;
            let mut ay = 0.0f32;
            let mut az = 0.0f32;
            for &nb in nbs {
                ax += geom.px[nb as usize];
                ay += geom.py[nb as usize];
                az += geom.pz[nb as usize];
            }
            let inv = 1.0 / nbs.len() as f32;
            let lx = ax * inv - geom.px[v];
            let ly = ay * inv - geom.py[v];
            let lz = az * inv - geom.pz[v];
            let l_len = (lx * lx + ly * ly + lz * lz).sqrt();
            if l_len > 1e-8 {
                let curv = (lx * geom.nx[v] + ly * geom.ny[v] + lz * geom.nz[v]) / l_len;
                let cavity_mask = curv.clamp(0.0, 1.0);
                out[v] = out[v].max(cavity_mask);
            }
        }
    }

    Some(out)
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
        u.push(UndoEntry::FullSnapshot {
            label: "Mesh Filter",
            geom: geom.clone(),
            topo: None,
            attrs: attrs.clone(),
        });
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
                    let k = s * mf;
                    *(px_p as *mut f32).add(v) += *(nx_p as *const f32).add(v) * k;
                    *(py_p as *mut f32).add(v) += *(ny_p as *const f32).add(v) * k;
                    *(pz_p as *mut f32).add(v) += *(nz_p as *const f32).add(v) * k;
                }
            });
        }
        MeshFilterKind::Sphere => {
            let mut cx = 0.0f64;
            let mut cy = 0.0f64;
            let mut cz = 0.0f64;
            for v in 0..vc {
                cx += geom.px[v] as f64;
                cy += geom.py[v] as f64;
                cz += geom.pz[v] as f64;
            }
            let c = [(cx / vc as f64) as f32, (cy / vc as f64) as f32, (cz / vc as f64) as f32];
            let mut avg_r = 0.0f64;
            for v in 0..vc {
                avg_r += ((geom.px[v] - c[0]).powi(2) + (geom.py[v] - c[1]).powi(2) + (geom.pz[v] - c[2]).powi(2)).sqrt() as f64;
            }
            let target_r = (avg_r / vc as f64) as f32;
            let alpha = strength.clamp(0.0, 1.0);
            for v in 0..vc {
                let mf = mask_slice.map_or(1.0, |m| (1.0 - m[v]).max(0.0));
                let dx = geom.px[v] - c[0];
                let dy = geom.py[v] - c[1];
                let dz = geom.pz[v] - c[2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-8);
                let new_r = r + (target_r - r) * alpha * mf;
                let scale = new_r / r;
                geom.px[v] = c[0] + dx * scale;
                geom.py[v] = c[1] + dy * scale;
                geom.pz[v] = c[2] + dz * scale;
            }
        }
        MeshFilterKind::Random => {
            for v in 0..vc {
                let mf = mask_slice.map_or(1.0, |m| (1.0 - m[v]).max(0.0));
                let h = ((v as u32).wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B).wrapping_mul(0xC2B2_AE35);
                let rnd = ((h & 0xFFFF) as f32 / 32767.5) - 1.0;
                let k = rnd * strength * mf;
                geom.px[v] += geom.nx[v] * k;
                geom.py[v] += geom.ny[v] * k;
                geom.pz[v] += geom.nz[v] * k;
            }
        }
        MeshFilterKind::Smooth
        | MeshFilterKind::SurfaceSmooth
        | MeshFilterKind::Sharpen
        | MeshFilterKind::RelaxFaceSets => {
            geom.ensure_adjacency();
            let mut tx = vec![0.0f32; vc];
            let mut ty = vec![0.0f32; vc];
            let mut tz = vec![0.0f32; vc];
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
                    geom.px.copy_from_slice(&tx);
                    geom.py.copy_from_slice(&ty);
                    geom.pz.copy_from_slice(&tz);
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
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 || geom.tri_indices.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Cloth Simulation",
            geom: geom.clone(),
            topo: None,
            attrs: attrs.clone(),
        });
    }

    // Collect active vertices and their incident edges + rest lengths.
    let mask_slice = attrs.active_sculpt_mask().filter(|m| m.len() == vc);
    let r2 = if radius > 0.0 { radius * radius } else { f32::INFINITY };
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
                let t = (d2 / r2).sqrt();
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
    let mut seen_edges: HashSet<(u32, u32)> = HashSet::new();
    let mut constraints: Vec<(usize, usize, f32)> = Vec::new();
    for tri in geom.tri_indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            if inv_mass[a as usize] > 0.0 || inv_mass[b as usize] > 0.0 {
                let key = if a < b { (a, b) } else { (b, a) };
                if seen_edges.insert(key) {
                    let ai = a as usize;
                    let bi = b as usize;
                    let rest = ((geom.px[bi] - geom.px[ai]).powi(2)
                        + (geom.py[bi] - geom.py[ai]).powi(2)
                        + (geom.pz[bi] - geom.pz[ai]).powi(2))
                    .sqrt();
                    constraints.push((ai, bi, rest));
                }
            }
        }
    }

    let steps = substeps.clamp(1, 16);
    let dt = 1.0 / steps as f32;
    let mut vx = vec![0.0f32; vc];
    let mut vy = vec![0.0f32; vc];
    let mut vz = vec![0.0f32; vc];
    let mut prev_x = geom.px.clone();
    let mut prev_y = geom.py.clone();
    let mut prev_z = geom.pz.clone();

    for _ in 0..steps {
        for &v in &active_verts {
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
                    let l = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    (dx / l * strength, dy / l * strength, dz / l * strength)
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

        // XPBD edge distance constraint projection (3 Gauss-Seidel iterations per substep).
        for _ in 0..3 {
            for &(a, b, rest) in &constraints {
                let wa = inv_mass[a];
                let wb = inv_mass[b];
                let wsum = wa + wb;
                if wsum <= 1e-8 {
                    continue;
                }
                let dx = geom.px[b] - geom.px[a];
                let dy = geom.py[b] - geom.py[a];
                let dz = geom.pz[b] - geom.pz[a];
                let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-8);
                let corr = (len - rest) / (len * wsum) * 0.85;
                if wa > 0.0 {
                    geom.px[a] += dx * corr * wa;
                    geom.py[a] += dy * corr * wa;
                    geom.pz[a] += dz * corr * wa;
                }
                if wb > 0.0 {
                    geom.px[b] -= dx * corr * wb;
                    geom.py[b] -= dy * corr * wb;
                    geom.pz[b] -= dz * corr * wb;
                }
            }
        }

        for &v in &active_verts {
            vx[v] = (geom.px[v] - prev_x[v]) / dt;
            vy[v] = (geom.py[v] - prev_y[v]) / dt;
            vz[v] = (geom.pz[v] - prev_z[v]) / dt;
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
    if attrs.get(AttrDomain::Vertex, semantic::COLOR0).is_none() {
        if let AttrColumn::Vec4(c) =
            attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc)
        {
            c.fill([1.0, 1.0, 1.0, 1.0]);
        }
    }
    let mask_copy: Option<Vec<f32>> = attrs.active_sculpt_mask().filter(|m| m.len() == vc).map(|m| m.to_vec());

    if kind == ColorFilterKind::Smooth {
        geom.ensure_adjacency();
    }
    let Some(AttrColumn::Vec4(cols)) = attrs.get_mut(AttrDomain::Vertex, semantic::COLOR0) else {
        return 0;
    };

    match kind {
        ColorFilterKind::Fill => {
            let s = strength.clamp(0.0, 1.0);
            for v in 0..vc {
                let mf = mask_copy.as_ref().map_or(1.0, |m| (1.0 - m[v]).max(0.0)) * s;
                for c in 0..4 {
                    cols[v][c] = (cols[v][c] + (rgba_or_param[c] - cols[v][c]) * mf).clamp(0.0, 1.0);
                }
            }
        }
        ColorFilterKind::Brightness => {
            let delta = rgba_or_param[0] * strength;
            for v in 0..vc {
                let mf = mask_copy.as_ref().map_or(1.0, |m| (1.0 - m[v]).max(0.0));
                for c in 0..3 {
                    cols[v][c] = (cols[v][c] + delta * mf).clamp(0.0, 1.0);
                }
            }
        }
        ColorFilterKind::Contrast => {
            let factor = (1.0 + rgba_or_param[0] * strength).max(0.0);
            for v in 0..vc {
                let mf = mask_copy.as_ref().map_or(1.0, |m| (1.0 - m[v]).max(0.0));
                for c in 0..3 {
                    let target = ((cols[v][c] - 0.5) * factor + 0.5).clamp(0.0, 1.0);
                    cols[v][c] += (target - cols[v][c]) * mf;
                }
            }
        }
        ColorFilterKind::Saturation => {
            let sat = (1.0 + rgba_or_param[0] * strength).max(0.0);
            for v in 0..vc {
                let mf = mask_copy.as_ref().map_or(1.0, |m| (1.0 - m[v]).max(0.0));
                let luma = 0.2126 * cols[v][0] + 0.7152 * cols[v][1] + 0.0722 * cols[v][2];
                for c in 0..3 {
                    let target = (luma + (cols[v][c] - luma) * sat).clamp(0.0, 1.0);
                    cols[v][c] += (target - cols[v][c]) * mf;
                }
            }
        }
        ColorFilterKind::Smooth => {
            let s = strength.clamp(0.0, 1.0);
            let snapshot = cols.clone();
            for v in 0..vc {
                let nbs = geom.adjacency.neighbors_of(v as u32);
                if nbs.is_empty() {
                    continue;
                }
                let mf = mask_copy.as_ref().map_or(1.0, |m| (1.0 - m[v]).max(0.0)) * s;
                let mut avg = [0.0f32; 4];
                for &nb in nbs {
                    for c in 0..4 {
                        avg[c] += snapshot[nb as usize][c];
                    }
                }
                let inv = 1.0 / nbs.len() as f32;
                for c in 0..4 {
                    cols[v][c] = snapshot[v][c] + (avg[c] * inv - snapshot[v][c]) * mf;
                }
            }
        }
    }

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
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut face_verts: Vec<u32> = Vec::new();

    for tri in mesh.geom.tri_indices.chunks_exact(3) {
        let avg = (mask[tri[0] as usize] + mask[tri[1] as usize] + mask[tri[2] as usize]) * (1.0 / 3.0);
        if avg >= threshold {
            for &v in tri {
                let nv = *remap.entry(v).or_insert_with(|| {
                    let id = pos.len() as u32;
                    pos.push(mesh.geom.vertex_pos(v));
                    id
                });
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
    let Some(mask) = attrs.sculpt_mask().map(|m| m.to_vec()) else {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: 0,
            face_count: geom.tri_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    };
    if let Some(u) = undo {
        u.push(UndoEntry::FullSnapshot {
            label: "Mask Slice",
            geom: geom.clone(),
            topo: topo.clone(),
            attrs: attrs.clone(),
        });
    }

    let mut kept_tris = Vec::with_capacity(geom.tri_indices.len());
    for tri in geom.tri_indices.chunks_exact(3) {
        let avg = (mask[tri[0] as usize] + mask[tri[1] as usize] + mask[tri[2] as usize]) * (1.0 / 3.0);
        if avg < threshold {
            kept_tris.extend_from_slice(tri);
        }
    }

    let mut remap = vec![u32::MAX; geom.vertex_count()];
    let mut new_geom = GeometryStore::with_capacity(geom.vertex_count(), kept_tris.len() / 3);
    for tri in kept_tris.chunks_exact(3) {
        let mut mapped = [0u32; 3];
        for k in 0..3 {
            let old = tri[k] as usize;
            if remap[old] == u32::MAX {
                remap[old] = new_geom.push_vertex([geom.px[old], geom.py[old], geom.pz[old]]);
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
    *geom = new_geom;
    *topo = None;
    attrs.resize_domains(vc, tc * 3 / 2, tc, tc * 3);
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
    let mut hit = 0u32;
    for v in 0..vc {
        if geom.px[v] >= min[0]
            && geom.px[v] <= max[0]
            && geom.py[v] >= min[1]
            && geom.py[v] <= max[1]
            && geom.pz[v] >= min[2]
            && geom.pz[v] <= max[2]
        {
            mask[v] = val;
            hit += 1;
        }
    }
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
        u.push(UndoEntry::FullSnapshot {
            label: "Line Project",
            geom: geom.clone(),
            topo: None,
            attrs: attrs.clone(),
        });
    }
    let n = [plane_normal[0] / nlen, plane_normal[1] / nlen, plane_normal[2] / nlen];
    let vc = geom.vertex_count();
    let mask = attrs.sculpt_mask().filter(|m| m.len() == vc);
    let mut moved = 0u32;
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
            moved += 1;
        }
    }
    if moved > 0 {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
    }
    moved
}
