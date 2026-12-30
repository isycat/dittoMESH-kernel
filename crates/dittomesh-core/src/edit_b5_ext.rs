//! Full Blender 5.3+ Edit Mode Completion (`edit_b5_ext.rs`):
//! - Vertex Slide (`Shift+V`) along connected edges with clamp
//! - Offset Edge Loop Slide (`Ctrl+Shift+R`) creating symmetric parallel edge loops
//! - Shrink / Fatten (`Alt+S`) with even-thickness angle-miter compensation
//! - Edit Mode Smooth Vertices & Cotangent Laplacian Smooth Vertices (selection-aware)
//! - Edit Mode Solidify Faces (selected faces -> thickened shell + rim bridge)
//! - Edit Mode Wireframe Faces (turns faces into manifold beveled strut frames)
//! - Edit Mode Self-Intersect (Boolean/Knife splitting selected faces against unselected faces)
//! - Custom Split Normals Editing (`SetFromFaces`, `Average`, `Rotate`, `PointToTarget`, `Reset`).

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::boolean::{self, BooleanOp};
use crate::carry::Carry;
use crate::det_hash::{DetHashMap, DetHashSet};
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::edit_b5::{extract_polys_flat, rebuild_from_flat_polys};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};

#[inline]
fn poly_normal(pos: &[[f32; 3]], poly: &[u32]) -> [f32; 3] {
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    let n = poly.len();
    for i in 0..n {
        let a = pos[poly[i] as usize];
        let b = pos[poly[(i + 1) % n] as usize];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
    [nx / len, ny / len, nz / len]
}

// ============================================================================
// 1. Vertex Slide (Shift+V) & Shrink/Fatten (Alt+S)
// ============================================================================

/// Blender **`Shift+V` (Vertex Slide)**: slides each selected vertex toward its connected neighbor best
/// aligned with `guide_dir` (or first connected neighbor if `guide_dir == [0;3]`) by `factor` (`[-1, 1]` when clamped).
pub fn vertex_slide(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    factor: f32,
    guide_dir: [f32; 3],
    clamp: bool,
) -> u32 {
    if attrs.vert_select.iter_ones().next().is_none() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Vertex Slide", geom, Some(topo), attrs));
    }
    let moves = vertex_slide_moves(geom, topo, attrs, factor, guide_dir, clamp);
    let vc = geom.vertex_count();
    for &(v, to) in &moves {
        geom.set_vertex_pos(v, to);
    }

    pbvh.invalidate();
    if moves.len() * 4 < vc {
        let touched: Vec<u32> = moves.iter().map(|&(v, _)| v).collect();
        geom.update_touched_vertices_local(&touched, dirty);
    } else {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        dirty.mark_all_dirty(vc as u32);
    }
    moves.len() as u32
}

/// Where [`vertex_slide`] puts each vertex that it moves.
pub(crate) fn vertex_slide_moves(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    factor: f32,
    guide_dir: [f32; 3],
    clamp: bool,
) -> Vec<(u32, [f32; 3])> {
    let selected: Vec<u32> = attrs.vert_select.iter_ones().collect();
    if selected.is_empty() {
        return Vec::new();
    }
    let vc = geom.vertex_count();
    let mut slot_of = vec![u32::MAX; vc];
    for (idx, &v) in selected.iter().enumerate() {
        if (v as usize) < vc {
            slot_of[v as usize] = idx as u32;
        }
    }

    let glen = (guide_dir[0] * guide_dir[0] + guide_dir[1] * guide_dir[1] + guide_dir[2] * guide_dir[2]).sqrt();
    let use_guide = glen > 1e-6;
    let inv_glen = if use_guide { 1.0 / glen } else { 0.0 };
    let mut best_target = vec![u32::MAX; selected.len()];
    let mut best_dot = vec![f32::NEG_INFINITY; selected.len()];

    for e in topo.edge_alive.iter_ones() {
        let a = topo.edge_v0[e as usize];
        let b = topo.edge_v1[e as usize];
        for (v, other) in [(a, b), (b, a)] {
            let vu = v as usize;
            if vu >= vc || (other as usize) >= vc {
                continue;
            }
            let slot = slot_of[vu];
            if slot == u32::MAX {
                continue;
            }
            let si = slot as usize;
            if !use_guide {
                if best_target[si] == u32::MAX {
                    best_target[si] = other;
                }
            } else {
                let dx = geom.px[other as usize] - geom.px[vu];
                let dy = geom.py[other as usize] - geom.py[vu];
                let dz = geom.pz[other as usize] - geom.pz[vu];
                let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
                let dot = (dx * guide_dir[0] + dy * guide_dir[1] + dz * guide_dir[2]) * inv_glen / dl;
                if dot > best_dot[si] {
                    best_dot[si] = dot;
                    best_target[si] = other;
                }
            }
        }
    }

    let f = if clamp { factor.clamp(-1.0, 1.0) } else { factor };
    let mut moves = Vec::with_capacity(selected.len());
    for (si, &v) in selected.iter().enumerate() {
        let target = best_target[si];
        if target == u32::MAX {
            continue;
        }
        let p = geom.vertex_pos(v);
        let to = geom.vertex_pos(target);
        moves.push((
            v,
            [
                p[0] + (to[0] - p[0]) * f,
                p[1] + (to[1] - p[1]) * f,
                p[2] + (to[2] - p[2]) * f,
            ],
        ));
    }
    moves
}

/// Blender **`Alt+S` (Shrink/Fatten)**: displaces selected vertices along their normals with optional
/// `offset_even` miter compensation (`1 / avg(dot(n_vert, n_face))`) so sharp corners keep even thickness!
pub fn shrink_fatten(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    offset: f32,
    offset_even: bool,
) -> u32 {
    let sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let sel_was_empty = sel.is_empty();
    let vc = geom.vertex_count();
    let targets: Vec<u32> = if sel_was_empty { (0..vc as u32).collect() } else { sel };
    if targets.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Shrink/Fatten", geom, Some(topo), attrs));
    }

    if offset_even {
        let partial_sel = !sel_was_empty && targets.len() * 4 < vc;
        let mut dot_sum = vec![0.0f32; vc];
        let mut dot_cnt = vec![0u32; vc];
        let mut ring = Vec::with_capacity(8);
        for f in topo.face_alive.iter_ones() {
            topo.face_vertices(f, &mut ring);
            let n = ring.len();
            if n < 3 {
                continue;
            }
            if partial_sel && !ring.iter().any(|&v| attrs.vert_select.get(v as usize)) {
                continue;
            }
            let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..n {
                let a = ring[i] as usize;
                let b = ring[(i + 1) % n] as usize;
                nx += (geom.py[a] - geom.py[b]) * (geom.pz[a] + geom.pz[b]);
                ny += (geom.pz[a] - geom.pz[b]) * (geom.px[a] + geom.px[b]);
                nz += (geom.px[a] - geom.px[b]) * (geom.py[a] + geom.py[b]);
            }
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
            let fnm = [nx / len, ny / len, nz / len];
            for &v in &ring {
                let vu = v as usize;
                if partial_sel && !attrs.vert_select.get(vu) {
                    continue;
                }
                let d = (geom.nx[vu] * fnm[0] + geom.ny[vu] * fnm[1] + geom.nz[vu] * fnm[2]).abs();
                dot_sum[vu] += d;
                dot_cnt[vu] += 1;
            }
        }
        for &v in &targets {
            let vu = v as usize;
            let scale = if dot_cnt[vu] > 0 {
                1.0 / (dot_sum[vu] / dot_cnt[vu] as f32).clamp(0.25, 1.0)
            } else {
                1.0
            };
            let d = offset * scale;
            geom.px[vu] += geom.nx[vu] * d;
            geom.py[vu] += geom.ny[vu] * d;
            geom.pz[vu] += geom.nz[vu] * d;
        }
    } else {
        for &v in &targets {
            let vu = v as usize;
            geom.px[vu] += geom.nx[vu] * offset;
            geom.py[vu] += geom.ny[vu] * offset;
            geom.pz[vu] += geom.nz[vu] * offset;
        }
    }

    pbvh.invalidate();
    if targets.len() * 4 < vc {
        geom.update_touched_vertices_local(&targets, dirty);
    } else {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        dirty.mark_all_dirty(vc as u32);
    }
    targets.len() as u32
}

// ============================================================================
// 2. Edit Mode Smooth Vertices & Cotangent Laplacian Smooth
// ============================================================================

/// Blender Edit Mode **Smooth Vertices** (umbrella relaxation on selected vertices, optional axis lock).
pub fn edit_smooth_vertices(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    factor: f32,
    iterations: u32,
    axes: [bool; 3],
) -> u32 {
    let sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let targets: Vec<u32> = if sel.is_empty() { (0..geom.vertex_count() as u32).collect() } else { sel };
    if targets.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Smooth Vertices", geom, Some(topo), attrs));
    }

    let vc = geom.vertex_count();
    let mut deg = vec![0u32; vc];
    for e in topo.edge_alive.iter_ones() {
        let a = topo.edge_v0[e as usize] as usize;
        let b = topo.edge_v1[e as usize] as usize;
        if a < vc && b < vc {
            deg[a] += 1;
            deg[b] += 1;
        }
    }
    let mut offsets = vec![0u32; vc + 1];
    for v in 0..vc {
        offsets[v + 1] = offsets[v] + deg[v];
    }
    let mut nbrs = vec![0u32; offsets[vc] as usize];
    let mut cursor = offsets[..vc].to_vec();
    for e in topo.edge_alive.iter_ones() {
        let a = topo.edge_v0[e as usize] as usize;
        let b = topo.edge_v1[e as usize] as usize;
        if a < vc && b < vc {
            nbrs[cursor[a] as usize] = b as u32;
            cursor[a] += 1;
            nbrs[cursor[b] as usize] = a as u32;
            cursor[b] += 1;
        }
    }

    let f = factor.clamp(0.0, 1.0);
    let partial = targets.len() * 4 < vc;
    if partial {
        let mut next_pos = vec![[0.0f32; 3]; targets.len()];
        for _ in 0..iterations.max(1) {
            let next_p = next_pos.as_mut_ptr() as usize;
            let px_r = &geom.px;
            let py_r = &geom.py;
            let pz_r = &geom.pz;
            let off_r = &offsets;
            let nbr_r = &nbrs;
            let tgt_r = &targets;
            parallel_for(tgt_r.len(), 2048, |s, e| unsafe {
                let dst = next_p as *mut [f32; 3];
                for i in s..e {
                    let vu = tgt_r[i] as usize;
                    let a = off_r[vu] as usize;
                    let b = off_r[vu + 1] as usize;
                    let cnt = b - a;
                    let ox = px_r[vu];
                    let oy = py_r[vu];
                    let oz = pz_r[vu];
                    if cnt == 0 {
                        *dst.add(i) = [ox, oy, oz];
                        continue;
                    }
                    let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                    for &nb in &nbr_r[a..b] {
                        let nu = nb as usize;
                        sx += px_r[nu];
                        sy += py_r[nu];
                        sz += pz_r[nu];
                    }
                    let inv = 1.0 / cnt as f32;
                    *dst.add(i) = [
                        if axes[0] { ox + (sx * inv - ox) * f } else { ox },
                        if axes[1] { oy + (sy * inv - oy) * f } else { oy },
                        if axes[2] { oz + (sz * inv - oz) * f } else { oz },
                    ];
                }
            });
            for (&v, p) in targets.iter().zip(&next_pos) {
                let vu = v as usize;
                geom.px[vu] = p[0];
                geom.py[vu] = p[1];
                geom.pz[vu] = p[2];
            }
        }
    } else {
        let mut ox = vec![0.0f32; vc];
        let mut oy = vec![0.0f32; vc];
        let mut oz = vec![0.0f32; vc];
        for _ in 0..iterations.max(1) {
            ox.copy_from_slice(&geom.px);
            oy.copy_from_slice(&geom.py);
            oz.copy_from_slice(&geom.pz);
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let ox_r = &ox;
            let oy_r = &oy;
            let oz_r = &oz;
            let off_r = &offsets;
            let nbr_r = &nbrs;
            let tgt_r = &targets;
            parallel_for(tgt_r.len(), 2048, |s, e| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                for &v in &tgt_r[s..e] {
                    let vu = v as usize;
                    let a = off_r[vu] as usize;
                    let b = off_r[vu + 1] as usize;
                    let cnt = b - a;
                    if cnt == 0 {
                        continue;
                    }
                    let (mut sx, mut sy, mut sz) = (0.0f32, 0.0f32, 0.0f32);
                    for &nb in &nbr_r[a..b] {
                        let nu = nb as usize;
                        sx += ox_r[nu];
                        sy += oy_r[nu];
                        sz += oz_r[nu];
                    }
                    let inv = 1.0 / cnt as f32;
                    if axes[0] { *px.add(vu) = ox_r[vu] + (sx * inv - ox_r[vu]) * f; }
                    if axes[1] { *py.add(vu) = oy_r[vu] + (sy * inv - oy_r[vu]) * f; }
                    if axes[2] { *pz.add(vu) = oz_r[vu] + (sz * inv - oz_r[vu]) * f; }
                }
            });
        }
    }
    pbvh.invalidate();
    if partial {
        geom.update_touched_vertices_local(&targets, dirty);
    } else {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        dirty.mark_all_dirty(vc as u32);
    }
    targets.len() as u32
}

/// Blender Edit Mode **Laplacian Smooth** (cotangent-weighted volume-preserving curvature flow on selected vertices).
pub fn edit_laplacian_smooth(
    geom: &mut GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    lambda: f32,
    iterations: u32,
    preserve_volume: bool,
) -> u32 {
    let sel: Vec<u32> = attrs.vert_select.iter_ones().collect();
    let targets: Vec<u32> = if sel.is_empty() { (0..geom.vertex_count() as u32).collect() } else { sel };
    if targets.is_empty() {
        return 0;
    }
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Laplacian Smooth", geom, Some(topo), attrs));
    }

    let vc = geom.vertex_count();
    let partial = targets.len() * 4 < vc;
    let target_bits = if partial {
        let mut bs = BitSet::new(vc);
        for &v in &targets {
            bs.set(v as usize, true);
        }
        Some(bs)
    } else {
        None
    };
    let vol_before = if preserve_volume { signed_mesh_volume(geom) } else { 0.0 };

    let mut w_sum = vec![0.0f32; vc];
    let mut sx = vec![0.0f32; vc];
    let mut sy = vec![0.0f32; vc];
    let mut sz = vec![0.0f32; vc];
    let step = (lambda * 0.5).clamp(-1.0, 1.0);
    let tc = geom.tri_count();
    let active_tris: Option<Vec<usize>> = target_bits.as_ref().map(|bs| {
        let mut list = Vec::with_capacity(targets.len() * 6);
        for t in 0..tc {
            let tb = t * 3;
            if bs.get(geom.tri_indices[tb] as usize)
                || bs.get(geom.tri_indices[tb + 1] as usize)
                || bs.get(geom.tri_indices[tb + 2] as usize)
            {
                list.push(t);
            }
        }
        list
    });

    let mut tri_cots: Vec<[f32; 3]> = if active_tris.is_none() && tc >= 4096 {
        vec![[0.0; 3]; tc]
    } else {
        Vec::new()
    };

    for iter in 0..iterations.max(1) {
        if iter > 0 {
            if active_tris.is_some() {
                for &v in &targets {
                    let vu = v as usize;
                    w_sum[vu] = 0.0;
                    sx[vu] = 0.0;
                    sy[vu] = 0.0;
                    sz[vu] = 0.0;
                }
            } else {
                w_sum.fill(0.0);
                sx.fill(0.0);
                sy.fill(0.0);
                sz.fill(0.0);
            }
        }

        if let Some(ref tris) = active_tris {
            for &t in tris {
                let tb = t * 3;
                let idx = [geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize];
                let p = [
                    [geom.px[idx[0]], geom.py[idx[0]], geom.pz[idx[0]]],
                    [geom.px[idx[1]], geom.py[idx[1]], geom.pz[idx[1]]],
                    [geom.px[idx[2]], geom.py[idx[2]], geom.pz[idx[2]]],
                ];
                for k in 0..3 {
                    let i = idx[k];
                    let j = idx[(k + 1) % 3];
                    let o = (k + 2) % 3;
                    let u = [p[k][0] - p[o][0], p[k][1] - p[o][1], p[k][2] - p[o][2]];
                    let v = [p[(k + 1) % 3][0] - p[o][0], p[(k + 1) % 3][1] - p[o][1], p[(k + 1) % 3][2] - p[o][2]];
                    let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                    let cx = u[1] * v[2] - u[2] * v[1];
                    let cy = u[2] * v[0] - u[0] * v[2];
                    let cz = u[0] * v[1] - u[1] * v[0];
                    let sin_a = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
                    let cot = (dot / sin_a).clamp(0.05, 10.0);
                    sx[i] += p[(k + 1) % 3][0] * cot;
                    sy[i] += p[(k + 1) % 3][1] * cot;
                    sz[i] += p[(k + 1) % 3][2] * cot;
                    w_sum[i] += cot;
                    sx[j] += p[k][0] * cot;
                    sy[j] += p[k][1] * cot;
                    sz[j] += p[k][2] * cot;
                    w_sum[j] += cot;
                }
            }
        } else if !tri_cots.is_empty() {
            let cots_p = tri_cots.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let (px_r, py_r, pz_r) = (&geom.px, &geom.py, &geom.pz);
            parallel_for(tc, 4096, |s, e| unsafe {
                let dst = cots_p as *mut [f32; 3];
                for t in s..e {
                    let tb = t * 3;
                    let idx = [ti[tb] as usize, ti[tb + 1] as usize, ti[tb + 2] as usize];
                    let p = [
                        [px_r[idx[0]], py_r[idx[0]], pz_r[idx[0]]],
                        [px_r[idx[1]], py_r[idx[1]], pz_r[idx[1]]],
                        [px_r[idx[2]], py_r[idx[2]], pz_r[idx[2]]],
                    ];
                    let mut cots = [0.0f32; 3];
                    for k in 0..3 {
                        let o = (k + 2) % 3;
                        let u = [p[k][0] - p[o][0], p[k][1] - p[o][1], p[k][2] - p[o][2]];
                        let v = [p[(k + 1) % 3][0] - p[o][0], p[(k + 1) % 3][1] - p[o][1], p[(k + 1) % 3][2] - p[o][2]];
                        let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                        let cx = u[1] * v[2] - u[2] * v[1];
                        let cy = u[2] * v[0] - u[0] * v[2];
                        let cz = u[0] * v[1] - u[1] * v[0];
                        let sin_a = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
                        cots[k] = (dot / sin_a).clamp(0.05, 10.0);
                    }
                    *dst.add(t) = cots;
                }
            });
            for (t, cots) in tri_cots.iter().enumerate() {
                let tb = t * 3;
                let idx = [geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize];
                for k in 0..3 {
                    let i = idx[k];
                    let j = idx[(k + 1) % 3];
                    let cot = cots[k];
                    sx[i] += geom.px[j] * cot;
                    sy[i] += geom.py[j] * cot;
                    sz[i] += geom.pz[j] * cot;
                    w_sum[i] += cot;
                    sx[j] += geom.px[i] * cot;
                    sy[j] += geom.py[i] * cot;
                    sz[j] += geom.pz[i] * cot;
                    w_sum[j] += cot;
                }
            }
        } else {
            for t in 0..tc {
                let tb = t * 3;
                let idx = [geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize];
                let p = [
                    [geom.px[idx[0]], geom.py[idx[0]], geom.pz[idx[0]]],
                    [geom.px[idx[1]], geom.py[idx[1]], geom.pz[idx[1]]],
                    [geom.px[idx[2]], geom.py[idx[2]], geom.pz[idx[2]]],
                ];
                for k in 0..3 {
                    let i = idx[k];
                    let j = idx[(k + 1) % 3];
                    let o = (k + 2) % 3;
                    let u = [p[k][0] - p[o][0], p[k][1] - p[o][1], p[k][2] - p[o][2]];
                    let v = [p[(k + 1) % 3][0] - p[o][0], p[(k + 1) % 3][1] - p[o][1], p[(k + 1) % 3][2] - p[o][2]];
                    let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
                    let cx = u[1] * v[2] - u[2] * v[1];
                    let cy = u[2] * v[0] - u[0] * v[2];
                    let cz = u[0] * v[1] - u[1] * v[0];
                    let sin_a = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
                    let cot = (dot / sin_a).clamp(0.05, 10.0);
                    sx[i] += p[(k + 1) % 3][0] * cot;
                    sy[i] += p[(k + 1) % 3][1] * cot;
                    sz[i] += p[(k + 1) % 3][2] * cot;
                    w_sum[i] += cot;
                    sx[j] += p[k][0] * cot;
                    sy[j] += p[k][1] * cot;
                    sz[j] += p[k][2] * cot;
                    w_sum[j] += cot;
                }
            }
        }

        let px_p = geom.px.as_mut_ptr() as usize;
        let py_p = geom.py.as_mut_ptr() as usize;
        let pz_p = geom.pz.as_mut_ptr() as usize;
        let w_r = &w_sum;
        let sx_r = &sx;
        let sy_r = &sy;
        let sz_r = &sz;
        let tgt_r = &targets;
        parallel_for(tgt_r.len(), 2048, |s, e| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            for &v in &tgt_r[s..e] {
                let vu = v as usize;
                if w_r[vu] > 1e-6 {
                    let inv = 1.0 / w_r[vu];
                    *px.add(vu) += (sx_r[vu] * inv - *px.add(vu)) * step;
                    *py.add(vu) += (sy_r[vu] * inv - *py.add(vu)) * step;
                    *pz.add(vu) += (sz_r[vu] * inv - *pz.add(vu)) * step;
                }
            }
        });
    }

    if preserve_volume && vol_before.abs() > 1e-6 {
        let vol_after = signed_mesh_volume(geom);
        if vol_after.abs() > 1e-6 && (vol_before / vol_after) > 0.0 {
            let s = (vol_before / vol_after).cbrt().clamp(0.5, 2.0);
            let c = geom.recompute_aabb().center();
            for &v in &targets {
                let vu = v as usize;
                geom.px[vu] = c[0] + (geom.px[vu] - c[0]) * s;
                geom.py[vu] = c[1] + (geom.py[vu] - c[1]) * s;
                geom.pz[vu] = c[2] + (geom.pz[vu] - c[2]) * s;
            }
        }
    }

    pbvh.invalidate();
    if partial {
        geom.update_touched_vertices_local(&targets, dirty);
    } else {
        geom.recompute_normals_full();
        geom.recompute_aabb();
        dirty.mark_all_dirty(vc as u32);
    }
    targets.len() as u32
}

fn signed_mesh_volume(geom: &GeometryStore) -> f32 {
    let tc = geom.tri_count();
    if tc < 8192 {
        let mut v6 = 0.0f64;
        for t in 0..tc {
            let tb = t * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let ax = geom.px[a] as f64; let ay = geom.py[a] as f64; let az = geom.pz[a] as f64;
            let bx = geom.px[b] as f64; let by = geom.py[b] as f64; let bz = geom.pz[b] as f64;
            let cx = geom.px[c] as f64; let cy = geom.py[c] as f64; let cz = geom.pz[c] as f64;
            v6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
        }
        return (v6 / 6.0) as f32;
    }
    const BLOCK: usize = 4096;
    let blocks = tc.div_ceil(BLOCK);
    let mut partials = vec![0.0f64; blocks];
    let partials_p = partials.as_mut_ptr() as usize;
    let ti = &geom.tri_indices;
    let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
    parallel_for(blocks, 1, |b0, b1| unsafe {
        let dst = partials_p as *mut f64;
        for bi in b0..b1 {
            let t0 = bi * BLOCK;
            let t1 = (t0 + BLOCK).min(tc);
            let mut sum = 0.0f64;
            for t in t0..t1 {
                let tb = t * 3;
                let a = ti[tb] as usize;
                let b = ti[tb + 1] as usize;
                let c = ti[tb + 2] as usize;
                let ax = px[a] as f64; let ay = py[a] as f64; let az = pz[a] as f64;
                let bx = px[b] as f64; let by = py[b] as f64; let bz = pz[b] as f64;
                let cx = px[c] as f64; let cy = py[c] as f64; let cz = pz[c] as f64;
                sum += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
            }
            *dst.add(bi) = sum;
        }
    });
    (partials.into_iter().sum::<f64>() / 6.0) as f32
}

// ============================================================================
// 3. Offset Edge Loop Slide (Ctrl+Shift+R)
// ============================================================================

/// Blender **`Ctrl+Shift+R` (Offset Edge Loop Slide)**: splits all quad/poly faces bordering the selected
/// edges by inserting two parallel offset edges at relative distance `factor` (`0.05..0.95`) on each side!
pub fn offset_edge_loop_slide(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    factor: f32,
) -> EditResult {
    let sel_edges: DetHashSet<(u32, u32)> = attrs
        .edge_select
        .iter_ones()
        .filter_map(|e| {
            let eu = e as usize;
            if eu < topo.edge_v0.len() {
                let (a, b) = (topo.edge_v0[eu], topo.edge_v1[eu]);
                Some(if a < b { (a, b) } else { (b, a) })
            } else {
                None
            }
        })
        .collect();
    if sel_edges.is_empty() {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Offset Edge Loop Slide", geom, Some(topo), attrs));
    }

    let t = factor.clamp(0.05, 0.95);
    let mut positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let mut from = Vec::with_capacity(live_fc * 2);
    let mut split_cache: DetHashMap<(u32, u32), u32> = DetHashMap::default();
    let mut get_split = |positions: &mut Vec<[f32; 3]>, from: u32, to: u32| -> u32 {
        *split_cache.entry((from, to)).or_insert_with(|| {
            let a = positions[from as usize];
            let b = positions[to as usize];
            let id = positions.len() as u32;
            positions.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
            carry.vert_between(id, from, to, t);
            id
        })
    };

    let mut offsets = Vec::with_capacity(live_fc * 2 + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(live_fc * 8);
    let mut ring = Vec::with_capacity(8);
    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if ring.len() == 4 {
            let mut hit_side = None;
            for s in 0..4 {
                let a = ring[s];
                let b = ring[(s + 1) & 3];
                let key = if a < b { (a, b) } else { (b, a) };
                if sel_edges.contains(&key) {
                    hit_side = Some(s);
                    break;
                }
            }
            if let Some(s) = hit_side {
                let a = ring[s];
                let b = ring[(s + 1) & 3];
                let c = ring[(s + 2) & 3];
                let d = ring[(s + 3) & 3];
                let ma = get_split(&mut positions, a, d);
                let mb = get_split(&mut positions, b, c);
                corners.extend_from_slice(&[a, b, mb, ma]);
                offsets.push(corners.len() as u32);
                corners.extend_from_slice(&[ma, mb, c, d]);
                offsets.push(corners.len() as u32);
                from.extend([f, f]);
                continue;
            }
        }
        corners.extend_from_slice(&ring);
        offsets.push(corners.len() as u32);
        from.push(f);
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

// ============================================================================
// 4. Edit Mode Solidify Faces & Wireframe Faces
// ============================================================================

/// Blender Edit Mode **Solidify Faces**: thickens selected faces (or all faces if none selected) into a closed shell!
pub fn edit_solidify_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    thickness: f32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Solidify Faces", geom, Some(topo), attrs));
    }

    let (mut positions, offsets, corners, faces) = extract_polys_flat(geom, topo);
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let mut from = Vec::with_capacity(faces.len() * 2);
    let has_sel = attrs.face_select.count_ones() > 0;
    let mut target_faces: Vec<(usize, u32)> = Vec::with_capacity(faces.len());
    let mut out_offsets = Vec::with_capacity(faces.len() * 2 + 1);
    out_offsets.push(0u32);
    let mut out_corners = Vec::with_capacity(corners.len() * 2);
    for (idx, &f) in faces.iter().enumerate() {
        if !has_sel || attrs.face_select.get(f as usize) {
            target_faces.push((idx, f));
        } else {
            out_corners.extend_from_slice(&corners[offsets[idx] as usize..offsets[idx + 1] as usize]);
            out_offsets.push(out_corners.len() as u32);
            from.push(f);
        }
    }
    if target_faces.is_empty() {
        carry.faces_from(from);
        return rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, out_offsets, out_corners, carry);
    }

    // Collect boundary edges of target region & duplicate target vertices (dense O(1) remap + O(V+C) lower-vertex bucketing).
    let orig_vc = positions.len();
    let mut dup_map = vec![u32::MAX; orig_vc];
    let mut edge_offsets = vec![0u32; orig_vc + 1];
    let mut total_target_corners = 0usize;
    for &(idx, _) in &target_faces {
        let poly = &corners[offsets[idx] as usize..offsets[idx + 1] as usize];
        let n = poly.len();
        total_target_corners += n;
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            let au = a as usize;
            if dup_map[au] == u32::MAX {
                let id = positions.len() as u32;
                positions.push([
                    positions[au][0] + geom.nx[au] * thickness,
                    positions[au][1] + geom.ny[au] * thickness,
                    positions[au][2] + geom.nz[au] * thickness,
                ]);
                carry.vert(id, &[(a, 1.0)]);
                dup_map[au] = id;
            }
            edge_offsets[a.min(b) as usize + 1] += 1;
        }
    }
    for i in 1..=orig_vc {
        edge_offsets[i] += edge_offsets[i - 1];
    }
    let mut edge_cur = edge_offsets[..orig_vc].to_vec();
    let mut edge_entries: Vec<(u32, u32)> = Vec::with_capacity(total_target_corners);
    let edge_ptr = edge_entries.as_mut_ptr();
    let mut seq = 0u32;
    for &(idx, _) in &target_faces {
        let poly = &corners[offsets[idx] as usize..offsets[idx + 1] as usize];
        let n = poly.len();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            let (lo, hi) = if a < b { (a as usize, b) } else { (b as usize, a) };
            let p = edge_cur[lo] as usize;
            edge_cur[lo] = (p + 1) as u32;
            unsafe {
                edge_ptr.add(p).write((hi, seq));
            }
            seq += 1;
        }
    }
    unsafe {
        edge_entries.set_len(total_target_corners);
    }
    let mut is_bnd = vec![0u8; total_target_corners];
    for lo in 0..orig_vc {
        let s = edge_offsets[lo] as usize;
        let e = edge_offsets[lo + 1] as usize;
        if e - s == 1 {
            is_bnd[edge_entries[s].1 as usize] = 1;
        } else if e - s > 1 {
            let slice = &mut edge_entries[s..e];
            slice.sort_unstable_by_key(|&(hi, _)| hi);
            let mut i = 0usize;
            while i < slice.len() {
                let hi = slice[i].0;
                let mut j = i + 1;
                while j < slice.len() && slice[j].0 == hi {
                    j += 1;
                }
                if j - i == 1 {
                    is_bnd[slice[i].1 as usize] = 1;
                }
                i = j;
            }
        }
    }

    let mut corner_seq = 0usize;
    for (idx, f) in target_faces {
        let poly = &corners[offsets[idx] as usize..offsets[idx + 1] as usize];
        let n = poly.len();
        // Original face (reversed if thickness > 0 so normals point outward)
        if thickness > 0.0 {
            out_corners.extend(poly.iter().rev().copied());
        } else {
            out_corners.extend_from_slice(poly);
        }
        out_offsets.push(out_corners.len() as u32);
        // Shifted face (reversed if thickness <= 0)
        if thickness <= 0.0 {
            out_corners.extend(poly.iter().rev().map(|&v| dup_map[v as usize]));
        } else {
            out_corners.extend(poly.iter().map(|&v| dup_map[v as usize]));
        }
        out_offsets.push(out_corners.len() as u32);
        // Rim quads on boundary edges
        for i in 0..n {
            let bnd = is_bnd[corner_seq] != 0;
            corner_seq += 1;
            if bnd {
                let a = poly[i];
                let b = poly[(i + 1) % n];
                let a2 = dup_map[a as usize];
                let b2 = dup_map[b as usize];
                if thickness > 0.0 {
                    out_corners.extend_from_slice(&[a, b, b2, a2]);
                } else {
                    out_corners.extend_from_slice(&[a, a2, b2, b]);
                }
                out_offsets.push(out_corners.len() as u32);
            }
        }
        from.resize(out_offsets.len() - 1, f);
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, out_offsets, out_corners, carry)
}

/// Blender Edit Mode **Wireframe Faces**: replaces selected (or all) faces with hollow beveled frames
/// of strut width `thickness` and normal offset `depth`!
pub fn edit_wireframe_faces(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    thickness: f32,
    depth: f32,
) -> EditResult {
    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Wireframe Faces", geom, Some(topo), attrs));
    }

    let mut positions: Vec<[f32; 3]> = (0..geom.vertex_count())
        .map(|v| [geom.px[v], geom.py[v], geom.pz[v]])
        .collect();
    let mut carry = Carry::new(geom, Some(topo), attrs);
    let live_fc = topo.live_face_count();
    let has_sel = attrs.face_select.count_ones() > 0;
    let has_depth = depth.abs() > 1e-6;
    let est_faces = live_fc * if has_depth { 16 } else { 4 };
    let mut from = Vec::with_capacity(est_faces);
    let mut offsets = Vec::with_capacity(est_faces + 1);
    offsets.push(0u32);
    let mut corners = Vec::with_capacity(est_faces * 4);
    let inset_t = thickness.clamp(0.02, 0.45);
    let half_d = depth * 0.5;
    let mut ring = Vec::with_capacity(8);
    let mut outer_top = Vec::with_capacity(8);
    let mut inner_top = Vec::with_capacity(8);
    let mut outer_bot = Vec::with_capacity(8);
    let mut inner_bot = Vec::with_capacity(8);
    let mut inner_weights: Vec<(u32, f32)> = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        topo.face_vertices(f, &mut ring);
        if ring.len() < 3 {
            continue;
        }
        if has_sel && !attrs.face_select.get(f as usize) {
            corners.extend_from_slice(&ring);
            offsets.push(corners.len() as u32);
            from.push(f);
            continue;
        }
        let n = ring.len();
        let fnm = poly_normal(&positions, &ring);
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        for &v in &ring {
            cx += positions[v as usize][0];
            cy += positions[v as usize][1];
            cz += positions[v as usize][2];
        }
        let inv = 1.0 / n as f32;
        let c = [cx * inv, cy * inv, cz * inv];

        outer_top.clear();
        inner_top.clear();
        outer_bot.clear();
        inner_bot.clear();

        for &v in &ring {
            let p = positions[v as usize];
            let inp = [p[0] + (c[0] - p[0]) * inset_t, p[1] + (c[1] - p[1]) * inset_t, p[2] + (c[2] - p[2]) * inset_t];
            let ot = positions.len() as u32;
            positions.push([p[0] + fnm[0] * half_d, p[1] + fnm[1] * half_d, p[2] + fnm[2] * half_d]);
            let it = positions.len() as u32;
            positions.push([inp[0] + fnm[0] * half_d, inp[1] + fnm[1] * half_d, inp[2] + fnm[2] * half_d]);
            let ob = positions.len() as u32;
            positions.push([p[0] - fnm[0] * half_d, p[1] - fnm[1] * half_d, p[2] - fnm[2] * half_d]);
            let ib = positions.len() as u32;
            positions.push([inp[0] - fnm[0] * half_d, inp[1] - fnm[1] * half_d, inp[2] - fnm[2] * half_d]);
            inner_weights.clear();
            inner_weights.extend(ring.iter().map(|&o| (o, inset_t * inv + if o == v { 1.0 - inset_t } else { 0.0 })));
            for (id, parts) in [(ot, &[(v, 1.0)][..]), (it, &inner_weights), (ob, &[(v, 1.0)]), (ib, &inner_weights)] {
                carry.vert(id, parts);
            }
            outer_top.push(ot);
            inner_top.push(it);
            outer_bot.push(ob);
            inner_bot.push(ib);
        }

        for i in 0..n {
            let j = (i + 1) % n;
            // Top frame face
            corners.extend_from_slice(&[outer_top[i], outer_top[j], inner_top[j], inner_top[i]]);
            offsets.push(corners.len() as u32);
            if has_depth {
                // Bottom frame face
                corners.extend_from_slice(&[outer_bot[j], outer_bot[i], inner_bot[i], inner_bot[j]]);
                offsets.push(corners.len() as u32);
                // Inner cutout wall
                corners.extend_from_slice(&[inner_top[i], inner_top[j], inner_bot[j], inner_bot[i]]);
                offsets.push(corners.len() as u32);
                // Outer rim wall
                corners.extend_from_slice(&[outer_top[j], outer_top[i], outer_bot[i], outer_bot[j]]);
                offsets.push(corners.len() as u32);
            }
        }
        from.resize(offsets.len() - 1, f);
    }

    carry.faces_from(from);
    rebuild_from_flat_polys(geom, topo, attrs, pbvh, dirty, positions, offsets, corners, carry)
}

// ============================================================================
// 5. Edit Mode Self-Intersect (Boolean / Knife)
// ============================================================================

/// Blender Edit Mode **Intersect (Boolean)**: executes an exact Manifold Mesh Boolean (`Union`, `Difference`, `Intersect`)
/// between the selected faces and unselected faces within the SAME Edit Mode mesh!
pub fn edit_intersect_boolean(
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    op: BooleanOp,
) -> EditResult {
    let has_sel = attrs.face_select.count_ones() > 0;
    if !has_sel {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.live_edge_count() as u32,
            face_count: topo.live_face_count() as u32,
            tri_count: geom.tri_count() as u32,
        };
    }

    // The selected faces are cut by the rest.
    let mut rest = GeometryStore::with_capacity(geom.vertex_count(), geom.tri_count());
    let mut place = vec![u32::MAX; geom.vertex_count()];
    let mut chosen = Vec::new();
    for (t, tri) in geom.tri_indices.chunks_exact(3).enumerate() {
        let f = geom.tri_to_face.get(t).copied().unwrap_or(t as u32);
        if attrs.face_select.get(f as usize) {
            chosen.push(t as u32);
        } else {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| {
                let vu = v as usize;
                let slot = &mut place[vu];
                if *slot == u32::MAX {
                    *slot = rest.push_vertex(geom.vertex_pos(v));
                }
                *slot
            });
            rest.push_triangle(a, b, c, rest.tri_count() as u32);
        }
    }
    if rest.tri_count() == 0 {
        return EditResult::of(geom, topo);
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Edit Intersect Boolean", geom, Some(topo), attrs));
    }

    let (ng, nt, res) = boolean::combine(geom, Some(topo), attrs, Some(&chosen), &rest, op);
    *geom = ng;
    *topo = nt;
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

// ============================================================================
// 6. Custom Split Normals Editing (Set From Faces, Average, Rotate, Point to Target, Reset)
// ============================================================================

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomNormalOp {
    SetFromFaces = 0,
    AverageAreaWeighted = 1,
    PointToTarget = 2,
    Rotate = 3,
    Reset = 4,
}

/// Blender 5 **Custom Split Normals** editor: stores per-corner custom normals in `AttrDomain::Corner`
/// (`semantic::CUSTOM_NORMAL`) and updates smooth display normals on `geom`.
#[allow(clippy::too_many_arguments)]
pub fn edit_custom_normals(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    dirty: &mut DirtyTracker,
    op: CustomNormalOp,
    target_point: [f32; 3],
    rot_axis: [f32; 3],
    rot_angle: f32,
) -> u32 {
    let tc = geom.tri_count();
    let cc = tc * 3;
    let vc = geom.vertex_count();
    if cc == 0 || vc == 0 {
        return 0;
    }

    if op == CustomNormalOp::Reset {
        attrs.columns.remove(&(AttrDomain::Corner, semantic::CUSTOM_NORMAL.to_string()));
        geom.recompute_normals_full();
        dirty.mark_all_dirty(vc as u32);
        return cc as u32;
    }

    let has_sel = attrs.vert_select.count_ones() > 0;
    let mut corner_normals: Vec<[f32; 3]> = match attrs.get_vec3(AttrDomain::Corner, semantic::CUSTOM_NORMAL) {
        Some(existing) if existing.len() == cc => existing.to_vec(),
        _ => (0..cc)
            .map(|c| {
                let v = geom.tri_indices[c] as usize;
                [geom.nx[v], geom.ny[v], geom.nz[v]]
            })
            .collect(),
    };

    match op {
        CustomNormalOp::SetFromFaces => {
            let cn_p = corner_normals.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
            let vsel = &attrs.vert_select;
            parallel_for(tc, 4096, |s, e| unsafe {
                let dst = cn_p as *mut [f32; 3];
                for t in s..e {
                    let tb = t * 3;
                    let a = ti[tb] as usize;
                    let b = ti[tb + 1] as usize;
                    let c = ti[tb + 2] as usize;
                    let e1 = [px[b] - px[a], py[b] - py[a], pz[b] - pz[a]];
                    let e2 = [px[c] - px[a], py[c] - py[a], pz[c] - pz[a]];
                    let nx = e1[1] * e2[2] - e1[2] * e2[1];
                    let ny = e1[2] * e2[0] - e1[0] * e2[2];
                    let nz = e1[0] * e2[1] - e1[1] * e2[0];
                    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
                    let fnm = [nx / len, ny / len, nz / len];
                    for k in 0..3 {
                        let v = ti[tb + k];
                        if !has_sel || vsel.get(v as usize) {
                            *dst.add(tb + k) = fnm;
                        }
                    }
                }
            });
        }
        CustomNormalOp::AverageAreaWeighted => {
            let mut sum = vec![[0.0f32; 3]; vc];
            for t in 0..tc {
                let tb = t * 3;
                let a = geom.tri_indices[tb] as usize;
                let b = geom.tri_indices[tb + 1] as usize;
                let c = geom.tri_indices[tb + 2] as usize;
                let e1 = [geom.px[b] - geom.px[a], geom.py[b] - geom.py[a], geom.pz[b] - geom.pz[a]];
                let e2 = [geom.px[c] - geom.px[a], geom.py[c] - geom.py[a], geom.pz[c] - geom.pz[a]];
                let nx = e1[1] * e2[2] - e1[2] * e2[1];
                let ny = e1[2] * e2[0] - e1[0] * e2[2];
                let nz = e1[0] * e2[1] - e1[1] * e2[0];
                for &vu in &[a, b, c] {
                    sum[vu][0] += nx;
                    sum[vu][1] += ny;
                    sum[vu][2] += nz;
                }
            }
            let sum_p = sum.as_mut_ptr() as usize;
            parallel_for(vc, 4096, |s, e| unsafe {
                let dst = sum_p as *mut [f32; 3];
                for v in s..e {
                    let s_v = &mut *dst.add(v);
                    let len = (s_v[0] * s_v[0] + s_v[1] * s_v[1] + s_v[2] * s_v[2]).sqrt().max(1e-12);
                    s_v[0] /= len;
                    s_v[1] /= len;
                    s_v[2] /= len;
                }
            });
            let cn_p = corner_normals.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let vsel = &attrs.vert_select;
            let sum_r = &sum;
            parallel_for(cc, 8192, |s, e| unsafe {
                let dst = cn_p as *mut [f32; 3];
                for c in s..e {
                    let v = ti[c] as usize;
                    if !has_sel || vsel.get(v) {
                        *dst.add(c) = sum_r[v];
                    }
                }
            });
        }
        CustomNormalOp::PointToTarget => {
            let cn_p = corner_normals.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
            let vsel = &attrs.vert_select;
            parallel_for(cc, 8192, |s, e| unsafe {
                let dst = cn_p as *mut [f32; 3];
                for c in s..e {
                    let vu = ti[c] as usize;
                    if !has_sel || vsel.get(vu) {
                        let dx = target_point[0] - px[vu];
                        let dy = target_point[1] - py[vu];
                        let dz = target_point[2] - pz[vu];
                        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
                        *dst.add(c) = [dx / len, dy / len, dz / len];
                    }
                }
            });
        }
        CustomNormalOp::Rotate => {
            let alen = (rot_axis[0] * rot_axis[0] + rot_axis[1] * rot_axis[1] + rot_axis[2] * rot_axis[2]).sqrt().max(1e-12);
            let ax = [rot_axis[0] / alen, rot_axis[1] / alen, rot_axis[2] / alen];
            let (sa, ca) = rot_angle.sin_cos();
            let cn_p = corner_normals.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let vsel = &attrs.vert_select;
            parallel_for(cc, 8192, |s, e| unsafe {
                let dst = cn_p as *mut [f32; 3];
                for c in s..e {
                    let v = ti[c] as usize;
                    if !has_sel || vsel.get(v) {
                        let n = *dst.add(c);
                        let dot = ax[0] * n[0] + ax[1] * n[1] + ax[2] * n[2];
                        let cx = ax[1] * n[2] - ax[2] * n[1];
                        let cy = ax[2] * n[0] - ax[0] * n[2];
                        let cz = ax[0] * n[1] - ax[1] * n[0];
                        let rn = [
                            n[0] * ca + cx * sa + ax[0] * dot * (1.0 - ca),
                            n[1] * ca + cy * sa + ax[1] * dot * (1.0 - ca),
                            n[2] * ca + cz * sa + ax[2] * dot * (1.0 - ca),
                        ];
                        let rl = (rn[0] * rn[0] + rn[1] * rn[1] + rn[2] * rn[2]).sqrt().max(1e-12);
                        *dst.add(c) = [rn[0] / rl, rn[1] / rl, rn[2] / rl];
                    }
                }
            });
        }
        CustomNormalOp::Reset => unreachable!(),
    }

    // Sync averaged custom normals onto `geom.nx/ny/nz` for viewport preview.
    let mut vsum = vec![[0.0f32; 3]; vc];
    for c in 0..cc {
        let vu = geom.tri_indices[c] as usize;
        vsum[vu][0] += corner_normals[c][0];
        vsum[vu][1] += corner_normals[c][1];
        vsum[vu][2] += corner_normals[c][2];
    }
    let nx_p = geom.nx.as_mut_ptr() as usize;
    let ny_p = geom.ny.as_mut_ptr() as usize;
    let nz_p = geom.nz.as_mut_ptr() as usize;
    let vsum_r = &vsum;
    parallel_for(vc, 4096, |s, e| unsafe {
        let nx = nx_p as *mut f32;
        let ny = ny_p as *mut f32;
        let nz = nz_p as *mut f32;
        for v in s..e {
            let sv = vsum_r[v];
            let l = (sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]).sqrt();
            if l > 1e-12 {
                let inv = 1.0 / l;
                *nx.add(v) = sv[0] * inv;
                *ny.add(v) = sv[1] * inv;
                *nz.add(v) = sv[2] * inv;
            }
        }
    });

    attrs.columns.insert(
        (AttrDomain::Corner, semantic::CUSTOM_NORMAL.to_string()),
        AttrColumn::Vec3(corner_normals),
    );
    dirty.mark_all_dirty(vc as u32);
    cc as u32
}

#[cfg(test)]
mod smooth_tests {
    use super::*;
    use crate::primitives::make_icosphere;
    use crate::selection::SelectionDomain;

    #[test]
    fn edit_smooth_and_laplacian_relax_spiked_vertices_full_and_partial() {
        let mut mesh = make_icosphere(1.0, 2);
        mesh.ensure_topology();
        let spike_v = 0usize;
        mesh.geom.px[spike_v] *= 1.6;
        mesh.geom.py[spike_v] *= 1.6;
        mesh.geom.pz[spike_v] *= 1.6;
        let spiked_r = (mesh.geom.px[spike_v].powi(2) + mesh.geom.py[spike_v].powi(2) + mesh.geom.pz[spike_v].powi(2)).sqrt();

        // Partial selection: only spike_v moves under edit_smooth_vertices.
        let untouched_pos = mesh.geom.vertex_pos(10);
        mesh.select_all(SelectionDomain::Vertex, false);
        mesh.attrs.vert_select.set(spike_v, true);
        let moved = edit_smooth_vertices(
            &mut mesh.geom,
            mesh.topo.as_ref().unwrap(),
            &mesh.attrs,
            &mut mesh.pbvh,
            &mut mesh.dirty,
            None,
            0.5,
            2,
            [true, true, true],
        );
        assert_eq!(moved, 1);
        let relaxed_r = (mesh.geom.px[spike_v].powi(2) + mesh.geom.py[spike_v].powi(2) + mesh.geom.pz[spike_v].powi(2)).sqrt();
        assert!(relaxed_r < spiked_r - 0.1, "spike must relax inward: {spiked_r} -> {relaxed_r}");
        assert_eq!(mesh.geom.vertex_pos(10), untouched_pos, "unselected vertex must stay fixed");

        // Full mesh Laplacian smooth with volume preservation.
        let vol0 = signed_mesh_volume(&mesh.geom);
        mesh.select_all(SelectionDomain::Vertex, false);
        let all_moved = edit_laplacian_smooth(
            &mut mesh.geom,
            mesh.topo.as_ref().unwrap(),
            &mesh.attrs,
            &mut mesh.pbvh,
            &mut mesh.dirty,
            None,
            0.5,
            3,
            true,
        );
        assert_eq!(all_moved as usize, mesh.geom.vertex_count());
        let vol1 = signed_mesh_volume(&mesh.geom);
        assert!((vol1 - vol0).abs() < vol0.abs() * 0.02, "volume must be preserved: {vol0} -> {vol1}");
    }

    #[test]
    fn dense_parallel_laplacian_shrink_fatten_and_custom_normals_work() {
        // Icosphere subdiv 4 has 5120 tris (> 4096 parallel cotangent threshold).
        let mut mesh = make_icosphere(1.0, 4);
        mesh.ensure_topology();
        assert!(mesh.geom.tri_count() >= 4096);

        // Partial offset_even shrink_fatten moves only selected vertices.
        mesh.select_all(SelectionDomain::Vertex, false);
        mesh.attrs.vert_select.set(0, true);
        let p0_before = mesh.geom.vertex_pos(0);
        let p5_before = mesh.geom.vertex_pos(5);
        let moved = shrink_fatten(&mut mesh.geom, mesh.topo.as_ref().unwrap(), &mesh.attrs, &mut mesh.pbvh, &mut mesh.dirty, None, 0.2, true);
        assert_eq!(moved, 1);
        let p0_after = mesh.geom.vertex_pos(0);
        let d0 = ((p0_after[0] - p0_before[0]).powi(2) + (p0_after[1] - p0_before[1]).powi(2) + (p0_after[2] - p0_before[2]).powi(2)).sqrt();
        assert!(d0 > 0.19, "selected vertex must expand by >= 0.2 (got {d0})");
        assert_eq!(mesh.geom.vertex_pos(5), p5_before, "unselected vertex must not move");

        // Full-mesh parallel cotangent Laplacian smooth with volume preservation.
        let vol_before = signed_mesh_volume(&mesh.geom);
        mesh.select_all(SelectionDomain::Vertex, false);
        edit_laplacian_smooth(&mut mesh.geom, mesh.topo.as_ref().unwrap(), &mesh.attrs, &mut mesh.pbvh, &mut mesh.dirty, None, 0.5, 2, true);
        let vol_after = signed_mesh_volume(&mesh.geom);
        assert!((vol_after - vol_before).abs() < vol_before.abs() * 0.02);

        // Parallel custom normals ops (SetFromFaces, AverageAreaWeighted, PointToTarget, Rotate).
        for op in [
            CustomNormalOp::SetFromFaces,
            CustomNormalOp::AverageAreaWeighted,
            CustomNormalOp::PointToTarget,
            CustomNormalOp::Rotate,
        ] {
            let n = edit_custom_normals(&mut mesh.geom, &mut mesh.attrs, &mut mesh.dirty, op, [0.0, 10.0, 0.0], [0.0, 1.0, 0.0], 0.5);
            assert_eq!(n as usize, mesh.geom.tri_count() * 3);
        }
        let cn = mesh.attrs.get_vec3(AttrDomain::Corner, semantic::CUSTOM_NORMAL).expect("custom normals stored");
        assert!(cn.iter().all(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - 1.0).abs() < 1e-3));
    }
}
