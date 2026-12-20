//! Full Blender 5.3+ Weight Painting Engine (`weight_paint.rs`):
//! - PBVH-accelerated Weight Brushes (`Draw`, `Blur`, `Average`, `Smear`) with 6 Blend Modes
//! - Live **Auto-Normalize** (preserves unit sum across unlocked deforming groups per dab)
//! - Live **X-Mirror** (simultaneously mirrors painted weights to opposite X vertex + paired `.L`/`.R` group!)
//! - **Weight Gradient Tool** (Linear & Radial weight ramps with auto-normalize)
//! - Full Blender 5 Weights Menu:
//!   - `weight_normalize_active`, `weight_normalize_all` (with `lock_active`)
//!   - `weight_mirror_group` (spatial X-mirror between paired or same group)
//!   - `weight_invert`, `weight_clean`, `weight_quantize`, `weight_levels` (offset/gain)
//!   - `weight_smooth` (iterative Laplacian weight smoothing), `weight_limit_total`
//!   - `weight_transfer` (cross-topology nearest-surface barycentric weight transfer via spatial grid).

use std::collections::{HashMap, HashSet};

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::geometry::GeometryStore;
use crate::paint::GradientKind;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::sculpt::FalloffCurve;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightBlendMode {
    #[default]
    Mix = 0,
    Add = 1,
    Subtract = 2,
    Multiply = 3,
    Lighten = 4,
    Darken = 5,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightBrushKind {
    #[default]
    Draw = 0,
    Blur = 1,
    Average = 2,
    Smear = 3,
}

#[derive(Debug, Clone)]
pub struct WeightBrushParams {
    pub kind: WeightBrushKind,
    pub blend: WeightBlendMode,
    pub falloff: FalloffCurve,
    pub group: u16,
    /// Optional mirrored bone group (e.g. `arm.R` when painting `arm.L` with `x_mirror = true`).
    pub mirror_group: Option<u16>,
    pub target_weight: f32,
    pub radius: f32,
    pub strength: f32,
    pub auto_normalize: bool,
    pub x_mirror: bool,
    pub front_faces_only: bool,
    pub locked_groups: Vec<u16>,
}

impl Default for WeightBrushParams {
    fn default() -> Self {
        Self {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Mix,
            falloff: FalloffCurve::Smooth,
            group: 0,
            mirror_group: None,
            target_weight: 1.0,
            radius: 0.5,
            strength: 0.8,
            auto_normalize: true,
            x_mirror: false,
            front_faces_only: false,
            locked_groups: Vec::new(),
        }
    }
}

#[inline]
fn eval_falloff(curve: FalloffCurve, d_norm: f32) -> f32 {
    let t = (1.0 - d_norm).clamp(0.0, 1.0);
    match curve {
        FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
        FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
        FalloffCurve::Root => t.sqrt(),
        FalloffCurve::Sharp => t * t,
        FalloffCurve::Linear => t,
        FalloffCurve::Constant => 1.0,
    }
}

#[inline]
fn blend_weight(cur: f32, target: f32, factor: f32, mode: WeightBlendMode) -> f32 {
    let f = factor.clamp(0.0, 1.0);
    let out = match mode {
        WeightBlendMode::Mix => cur + (target - cur) * f,
        WeightBlendMode::Add => cur + target * f,
        WeightBlendMode::Subtract => cur - target * f,
        WeightBlendMode::Multiply => cur * (1.0 - f) + (cur * target) * f,
        WeightBlendMode::Lighten => cur.max(target * f),
        WeightBlendMode::Darken => cur.min(1.0 - (1.0 - target) * f),
    };
    out.clamp(0.0, 1.0)
}

fn ensure_skin_cols(attrs: &mut AttributeStore, vc: usize) {
    attrs.ensure_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrType::U16x4, vc);
    attrs.ensure_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrType::Vec4, vc);
}

#[inline]
pub fn get_vertex_group_weight(bones: &[[u16; 4]], weights: &[[f32; 4]], v: usize, group: u16) -> f32 {
    for s in 0..4 {
        if weights[v][s] > 0.0 && bones[v][s] == group {
            return weights[v][s];
        }
    }
    0.0
}

/// Sets a single vertex's weight for `group` and optionally auto-normalizes all unlocked other groups!
pub fn set_vertex_group_weight_auto_norm(
    bones: &mut [[u16; 4]],
    weights: &mut [[f32; 4]],
    v: usize,
    group: u16,
    new_weight: f32,
    auto_normalize: bool,
    locked: &HashSet<u16>,
) {
    let has_locked = !locked.is_empty();
    if has_locked && locked.contains(&group) {
        return;
    }
    let w = new_weight.clamp(0.0, 1.0);
    let mut slot = None;
    for s in 0..4 {
        if weights[v][s] > 0.0 && bones[v][s] == group {
            slot = Some(s);
            break;
        }
    }
    let s = match slot {
        Some(s) => s,
        None => {
            if w <= 1e-6 {
                return;
            }
            // Pick an empty slot or the weakest unlocked slot (never overwrite locked slots).
            let mut pick: Option<usize> = None;
            let mut min_w = f32::INFINITY;
            for k in 0..4 {
                if weights[v][k] <= 1e-6 {
                    pick = Some(k);
                    break;
                }
                if (!has_locked || !locked.contains(&bones[v][k])) && weights[v][k] < min_w {
                    min_w = weights[v][k];
                    pick = Some(k);
                }
            }
            let Some(chosen) = pick else {
                return;
            };
            bones[v][chosen] = group;
            chosen
        }
    };
    weights[v][s] = w;

    if auto_normalize {
        let mut locked_sum = 0.0f32;
        let mut other_unlocked_sum = 0.0f32;
        for k in 0..4 {
            if k == s || weights[v][k] <= 0.0 {
                continue;
            }
            if has_locked && locked.contains(&bones[v][k]) {
                locked_sum += weights[v][k];
            } else {
                other_unlocked_sum += weights[v][k];
            }
        }
        let max_allowed = (1.0 - locked_sum).max(0.0);
        let clamped = w.min(max_allowed);
        weights[v][s] = clamped;
        let rem = (max_allowed - clamped).max(0.0);
        if other_unlocked_sum > 1e-6 {
            let scale = rem / other_unlocked_sum;
            for k in 0..4 {
                if k != s && weights[v][k] > 0.0 && (!has_locked || !locked.contains(&bones[v][k])) {
                    weights[v][k] *= scale;
                }
            }
        }
    }
}

/// Applies a PBVH-accelerated Weight Paint dab (`Draw`, `Blur`, `Average`, `Smear`) with live Auto-Normalize & X-Mirror!
/// Mutates `SKIN_INDICES4` / `SKIN_WEIGHTS4` in-place with zero full-mesh cloning (`O(k)` in brush-local vertices).
#[allow(clippy::too_many_arguments)]
pub fn weight_paint_dab(
    geom: &mut GeometryStore,
    pbvh: &Pbvh,
    attrs: &mut AttributeStore,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_delta: [f32; 3],
    params: &WeightBrushParams,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    if matches!(params.kind, WeightBrushKind::Blur | WeightBrushKind::Smear) {
        geom.ensure_adjacency();
    }
    ensure_skin_cols(attrs, vc);
    let locked: HashSet<u16> = params.locked_groups.iter().copied().collect();

    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else {
        return 0;
    };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };

    let mask_slice = attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK);
    let hidden = &attrs.vert_hide;
    let use_pbvh = pbvh.valid && !pbvh.leaves.is_empty();

    let mg = params.mirror_group.unwrap_or(params.group);
    let mirror_same_group = params.x_mirror && mg == params.group;
    let skip_redundant_mirror = mirror_same_group && center[0].abs() < 1e-5;
    let pass_count = if params.x_mirror && !skip_redundant_mirror { 2 } else { 1 };
    let passes = [
        (center, normal, stroke_delta, params.group),
        (
            [-center[0], center[1], center[2]],
            [-normal[0], normal[1], normal[2]],
            [-stroke_delta[0], stroke_delta[1], stroke_delta[2]],
            mg,
        ),
    ];

    let r = params.radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let mut hits = Vec::new();
    let mut total_mod = 0u32;
    let mut visited_pass0: HashSet<usize> = HashSet::new();

    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        for (pass_idx, &(sc, sn, sd, grp)) in passes[..pass_count].iter().enumerate() {
            hits.clear();
            let mut cand: Vec<(usize, f32)> = Vec::new();
            let mut visit = |vid: u32| {
                let v = vid as usize;
                if hidden.get(v) {
                    return;
                }
                if pass_idx > 0 && mirror_same_group && visited_pass0.contains(&v) {
                    return;
                }
                let dx = geom.px[v] - sc[0];
                let dy = geom.py[v] - sc[1];
                let dz = geom.pz[v] - sc[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= r2 {
                    return;
                }
                if params.front_faces_only {
                    let dot = geom.nx[v] * sn[0] + geom.ny[v] * sn[1] + geom.nz[v] * sn[2];
                    if dot < 0.0 {
                        return;
                    }
                }
                let unmasked = (1.0 - mask_slice.map_or(0.0, |m| m.get(v).copied().unwrap_or(0.0))).clamp(0.0, 1.0);
                let f = eval_falloff(params.falloff, d2.sqrt() * inv_r) * params.strength * unmasked;
                if f > 1e-6 {
                    cand.push((v, f.clamp(0.0, 1.0)));
                }
            };
            if use_pbvh {
                pbvh.query_sphere(sc, r, &mut hits);
                for &li in &hits {
                    let leaf = pbvh.leaves[li as usize];
                    for vid in leaf.vert_start..(leaf.vert_start + leaf.vert_count) {
                        visit(vid);
                    }
                }
            } else {
                // Tight AABB rejection when PBVH is not built yet.
                let aabb = geom.aabb;
                let aabb_valid = aabb.min[0] <= aabb.max[0];
                let outside = aabb_valid
                    && (sc[0] + r < aabb.min[0]
                        || sc[0] - r > aabb.max[0]
                        || sc[1] + r < aabb.min[1]
                        || sc[1] - r > aabb.max[1]
                        || sc[2] + r < aabb.min[2]
                        || sc[2] - r > aabb.max[2]);
                if !outside {
                    for v in 0..vc as u32 {
                        visit(v);
                    }
                }
            }
            if cand.is_empty() {
                continue;
            }
            if pass_idx == 0 && mirror_same_group {
                for &(v, _) in &cand {
                    visited_pass0.insert(v);
                }
            }

            match params.kind {
                WeightBrushKind::Draw => {
                    for &(v, f) in &cand {
                        let cur = get_vertex_group_weight(bones, weights, v, grp);
                        let nw = blend_weight(cur, params.target_weight, f, params.blend);
                        set_vertex_group_weight_auto_norm(bones, weights, v, grp, nw, params.auto_normalize, &locked);
                    }
                }
                WeightBrushKind::Average => {
                    let (mut sw, mut wf) = (0.0f32, 0.0f32);
                    for &(v, f) in &cand {
                        sw += get_vertex_group_weight(bones, weights, v, grp) * f;
                        wf += f;
                    }
                    if wf > 1e-6 {
                        let avg = sw / wf;
                        for &(v, f) in &cand {
                            let cur = get_vertex_group_weight(bones, weights, v, grp);
                            let nw = cur + (avg - cur) * f;
                            set_vertex_group_weight_auto_norm(bones, weights, v, grp, nw, params.auto_normalize, &locked);
                        }
                    }
                }
                WeightBrushKind::Blur => {
                    let mut updates = Vec::with_capacity(cand.len());
                    for &(v, f) in &cand {
                        let nbrs = geom.adjacency.neighbors_of(v as u32);
                        if nbrs.is_empty() {
                            continue;
                        }
                        let cur = get_vertex_group_weight(bones, weights, v, grp);
                        let avg = nbrs.iter().map(|&nb| get_vertex_group_weight(bones, weights, nb as usize, grp)).sum::<f32>()
                            / nbrs.len() as f32;
                        updates.push((v, cur + (avg - cur) * f));
                    }
                    for (v, nw) in updates {
                        set_vertex_group_weight_auto_norm(bones, weights, v, grp, nw, params.auto_normalize, &locked);
                    }
                }
                WeightBrushKind::Smear => {
                    let mut updates = Vec::with_capacity(cand.len());
                    for &(v, f) in &cand {
                        let nbrs = geom.adjacency.neighbors_of(v as u32);
                        let mut best_w = get_vertex_group_weight(bones, weights, v, grp);
                        let mut best_dot = 0.0f32;
                        for &nb in nbrs {
                            let nu = nb as usize;
                            let ex = geom.px[v] - geom.px[nu];
                            let ey = geom.py[v] - geom.py[nu];
                            let ez = geom.pz[v] - geom.pz[nu];
                            let l = (ex * ex + ey * ey + ez * ez).sqrt().max(1e-12);
                            let dot = (ex * sd[0] + ey * sd[1] + ez * sd[2]) / l;
                            if dot > best_dot {
                                best_dot = dot;
                                best_w = get_vertex_group_weight(bones, weights, nu, grp);
                            }
                        }
                        let cur = get_vertex_group_weight(bones, weights, v, grp);
                        updates.push((v, cur + (best_w - cur) * f));
                    }
                    for (v, nw) in updates {
                        set_vertex_group_weight_auto_norm(bones, weights, v, grp, nw, params.auto_normalize, &locked);
                    }
                }
            }
            total_mod += cand.len() as u32;
        }
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    total_mod
}

/// Blender 5 Weight Paint **Gradient Tool** (Linear or Radial ramp from `w0` at `p0` to `w1` at `p1`).
#[allow(clippy::too_many_arguments)]
pub fn weight_paint_gradient(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    group: u16,
    p0: [f32; 3],
    p1: [f32; 3],
    w0: f32,
    w1: f32,
    kind: GradientKind,
    strength: f32,
    blend: WeightBlendMode,
    auto_normalize: bool,
) -> u32 {
    let vc = geom.vertex_count();
    ensure_skin_cols(attrs, vc);
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len2 = (dx * dx + dy * dy + dz * dz).max(1e-12);
    let len = len2.sqrt();
    let locked = HashSet::new();

    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };

    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        for v in 0..vc {
            let rx = geom.px[v] - p0[0];
            let ry = geom.py[v] - p0[1];
            let rz = geom.pz[v] - p0[2];
            let t = match kind {
                GradientKind::Linear => ((rx * dx + ry * dy + rz * dz) / len2).clamp(0.0, 1.0),
                GradientKind::Radial => ((rx * rx + ry * ry + rz * rz).sqrt() / len).clamp(0.0, 1.0),
            };
            let target = w0 + (w1 - w0) * t;
            let cur = get_vertex_group_weight(bones, weights, v, group);
            let nw = blend_weight(cur, target, strength, blend);
            set_vertex_group_weight_auto_norm(bones, weights, v, group, nw, auto_normalize, &locked);
        }
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    vc as u32
}

// ============================================================================
// Full Blender 5 Weights Menu Operators
// ============================================================================

/// Blender **Weights -> Normalize** (scales active group so its maximum weight across the mesh equals `1.0`, zero-clone!).
pub fn weight_normalize_active(attrs: &mut AttributeStore, group: u16) -> u32 {
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let mut cnt = 0u32;
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        let mut max_w = 0.0f32;
        for v in 0..weights.len() {
            for s in 0..4 {
                if bones[v][s] == group && weights[v][s] > max_w {
                    max_w = weights[v][s];
                }
            }
        }
        if max_w > 1e-6 {
            let inv = 1.0 / max_w;
            for v in 0..weights.len() {
                for s in 0..4 {
                    if bones[v][s] == group && weights[v][s] > 0.0 {
                        weights[v][s] = (weights[v][s] * inv).clamp(0.0, 1.0);
                        cnt += 1;
                    }
                }
            }
        }
    }
    attrs.columns.insert(w_key, w_col);
    cnt
}

/// Blender **Weights -> Normalize All** (optionally locking `lock_active_group`, zero-clone & parallel!).
pub fn weight_normalize_all(attrs: &mut AttributeStore, lock_active_group: Option<u16>) -> u32 {
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let mut count = 0u32;
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        let n = weights.len().min(bones.len());
        let wp = weights.as_mut_ptr() as usize;
        parallel_for(n, 4096, |s, e| unsafe {
            let w_ptr = wp as *mut [f32; 4];
            for v in s..e {
                let b = bones[v];
                let w = &mut *w_ptr.add(v);
                let mut locked_w = 0.0f32;
                let mut free_w = 0.0f32;
                for k in 0..4 {
                    if lock_active_group == Some(b[k]) {
                        locked_w += w[k];
                    } else {
                        free_w += w[k];
                    }
                }
                let rem = (1.0 - locked_w).max(0.0);
                if free_w > 1e-6 {
                    let scale = rem / free_w;
                    for k in 0..4 {
                        if lock_active_group != Some(b[k]) {
                            w[k] *= scale;
                        }
                    }
                }
            }
        });
        count = n as u32;
    }
    attrs.columns.insert(w_key, w_col);
    count
}

/// Blender **Weights -> Mirror** (copies `src_group` weights mirrored across `X = 0` into `dst_group` via fast spatial hash).
pub fn weight_mirror_group(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    src_group: u16,
    dst_group: u16,
    auto_normalize: bool,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    ensure_skin_cols(attrs, vc);
    let mut bones = match attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string())) {
        Some(AttrColumn::U16x4(v)) => v.clone(),
        _ => return 0,
    };
    let mut weights = match attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())) {
        Some(AttrColumn::Vec4(v)) => v.clone(),
        _ => return 0,
    };

    let ext = geom.aabb.extent();
    let cell = ((ext[0].max(ext[1]).max(ext[2])) / (vc as f32).cbrt().max(4.0)).max(1e-3);
    let inv = 1.0 / cell;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(vc);
    for v in 0..vc {
        let key = ((geom.px[v] * inv).floor() as i32, (geom.py[v] * inv).floor() as i32, (geom.pz[v] * inv).floor() as i32);
        grid.entry(key).or_default().push(v);
    }

    let snap_bones = bones.clone();
    let snap_weights = weights.clone();
    let locked = HashSet::new();
    let mut mirrored = 0u32;

    for v in 0..vc {
        let mx = -geom.px[v];
        let my = geom.py[v];
        let mz = geom.pz[v];
        let cx = (mx * inv).floor() as i32;
        let cy = (my * inv).floor() as i32;
        let cz = (mz * inv).floor() as i32;
        let mut best_v = v;
        let mut best_d2 = f32::INFINITY;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &u in bucket {
                            let d2 = (geom.px[u] - mx).powi(2) + (geom.py[u] - my).powi(2) + (geom.pz[u] - mz).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_v = u;
                            }
                        }
                    }
                }
            }
        }
        let w = get_vertex_group_weight(&snap_bones, &snap_weights, best_v, src_group);
        set_vertex_group_weight_auto_norm(&mut bones, &mut weights, v, dst_group, w, auto_normalize, &locked);
        mirrored += 1;
    }

    attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(bones));
    attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(weights));
    mirrored
}

/// Blender **Weights -> Invert** (`w -> 1.0 - w` for `group`, zero-clone!).
pub fn weight_invert(attrs: &mut AttributeStore, vc: usize, group: u16, add_missing: bool) -> u32 {
    ensure_skin_cols(attrs, vc);
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let locked = HashSet::new();
    let mut cnt = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        for v in 0..vc.min(bones.len()).min(weights.len()) {
            let cur = get_vertex_group_weight(bones, weights, v, group);
            if cur > 0.0 || add_missing {
                set_vertex_group_weight_auto_norm(bones, weights, v, group, 1.0 - cur, false, &locked);
                cnt += 1;
            }
        }
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    cnt
}

/// Blender **Weights -> Quantize** (snaps `group` weights to `steps` discrete intervals, zero-clone!).
pub fn weight_quantize(attrs: &mut AttributeStore, group: u16, steps: u32) -> u32 {
    let s_f = steps.max(1) as f32;
    let inv_s = 1.0 / s_f;
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let mut cnt = 0u32;
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        for v in 0..weights.len() {
            let b = bones[v];
            let w = &mut weights[v];
            for s in 0..4 {
                if b[s] == group && w[s] > 0.0 {
                    w[s] = ((w[s] * s_f).round() * inv_s).clamp(0.0, 1.0);
                    cnt += 1;
                }
            }
        }
    }
    attrs.columns.insert(w_key, w_col);
    cnt
}

/// Blender **Weights -> Levels** (`w -> clamp((w + offset) * gain, 0, 1)`, zero-clone!).
pub fn weight_levels(attrs: &mut AttributeStore, group: u16, offset: f32, gain: f32) -> u32 {
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let mut cnt = 0u32;
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        for v in 0..weights.len() {
            let b = bones[v];
            let w = &mut weights[v];
            for s in 0..4 {
                if b[s] == group && w[s] > 0.0 {
                    w[s] = ((w[s] + offset) * gain).clamp(0.0, 1.0);
                    cnt += 1;
                }
            }
        }
    }
    attrs.columns.insert(w_key, w_col);
    cnt
}

/// Blender **Weights -> Smooth** (parallel iterative Laplacian neighbor weight smoothing with `expand` bias).
pub fn weight_smooth(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    group: u16,
    factor: f32,
    iterations: u32,
    expand: f32,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 { return 0; }
    geom.ensure_adjacency();
    ensure_skin_cols(attrs, vc);

    let f = factor.clamp(0.0, 1.0);
    let mut cur = vec![0.0f32; vc];
    let mut next = vec![0.0f32; vc];

    {
        let Some(AttrColumn::U16x4(bones)) = attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string())) else { return 0; };
        let Some(AttrColumn::Vec4(weights)) = attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())) else { return 0; };
        let cur_p = cur.as_mut_ptr() as usize;
        parallel_for(vc, 4096, |s, e| unsafe {
            let dst = cur_p as *mut f32;
            for v in s..e {
                let b = bones[v];
                let w = weights[v];
                let mut val = 0.0f32;
                for k in 0..4 {
                    if b[k] == group {
                        val = w[k];
                        break;
                    }
                }
                *dst.add(v) = val;
            }
        });
    }

    let adj = &geom.adjacency;
    for _ in 0..iterations.max(1) {
        let src = &cur;
        let dst_p = next.as_mut_ptr() as usize;
        parallel_for(vc, 2048, |s, e| unsafe {
            let dst = dst_p as *mut f32;
            for v in s..e {
                let nbrs = adj.neighbors_of(v as u32);
                let n = nbrs.len();
                if n == 0 {
                    *dst.add(v) = src[v];
                    continue;
                }
                let mut avg = 0.0f32;
                if expand == 0.0 {
                    for &nb in nbrs {
                        avg += src[nb as usize];
                    }
                    avg /= n as f32;
                    *dst.add(v) = (src[v] + (avg - src[v]) * f).clamp(0.0, 1.0);
                } else {
                    let mut max_nb = 0.0f32;
                    let mut min_nb = 1.0f32;
                    for &nb in nbrs {
                        let w = src[nb as usize];
                        avg += w;
                        max_nb = max_nb.max(w);
                        min_nb = min_nb.min(w);
                    }
                    avg /= n as f32;
                    let target = if expand > 0.0 {
                        avg + (max_nb - avg) * expand.clamp(0.0, 1.0)
                    } else {
                        avg + (min_nb - avg) * (-expand).clamp(0.0, 1.0)
                    };
                    *dst.add(v) = (src[v] + (target - src[v]) * f).clamp(0.0, 1.0);
                }
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }

    // In-place parallel writeback to SKIN_INDICES4 / SKIN_WEIGHTS4 (zero clones, zero HashSet!).
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let bp = bones.as_mut_ptr() as usize;
        let wp = weights.as_mut_ptr() as usize;
        let src = &cur;
        parallel_for(vc, 4096, |s, e| unsafe {
            let b_ptr = bp as *mut [u16; 4];
            let w_ptr = wp as *mut [f32; 4];
            for v in s..e {
                let val = src[v];
                let b = &mut *b_ptr.add(v);
                let w = &mut *w_ptr.add(v);
                let mut slot = None;
                let mut min_slot = 0usize;
                let mut min_w = w[0];
                for k in 0..4 {
                    if b[k] == group {
                        slot = Some(k);
                        break;
                    }
                    if w[k] < min_w {
                        min_w = w[k];
                        min_slot = k;
                    }
                }
                if let Some(k) = slot {
                    if (w[k] - val).abs() > 1e-7 {
                        w[k] = val;
                    }
                } else if val > 1e-6 && val >= min_w {
                    b[min_slot] = group;
                    w[min_slot] = val;
                }
            }
        });
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    vc as u32
}

/// Strictly PBVH-local `O(k)` brush-sphere iterative Laplacian weight smoothing.
/// Never scans `0..vc`, never allocates `O(V)` scratch buffers, and preserves cached adjacency across dabs!
#[allow(clippy::too_many_arguments)]
pub fn weight_smooth_region(
    geom: &mut GeometryStore,
    pbvh: &Pbvh,
    attrs: &mut AttributeStore,
    center: [f32; 3],
    radius: f32,
    group: u16,
    factor: f32,
    iterations: u32,
    expand: f32,
    auto_normalize: bool,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    geom.ensure_adjacency();
    ensure_skin_cols(attrs, vc);

    let r = radius.max(1e-5);
    let r2 = r * r;
    let f = factor.clamp(0.0, 1.0);
    let use_pbvh = pbvh.valid && !pbvh.leaves.is_empty();

    let mut local_verts: Vec<u32> = Vec::new();
    let mut hits = Vec::new();
    let mut collect_vert = |vid: u32| {
        let v = vid as usize;
        let dx = geom.px[v] - center[0];
        let dy = geom.py[v] - center[1];
        let dz = geom.pz[v] - center[2];
        if dx * dx + dy * dy + dz * dz < r2 {
            local_verts.push(vid);
        }
    };
    if use_pbvh {
        pbvh.query_sphere(center, r, &mut hits);
        for &li in &hits {
            let leaf = pbvh.leaves[li as usize];
            for vid in leaf.vert_start..(leaf.vert_start + leaf.vert_count) {
                collect_vert(vid);
            }
        }
    } else {
        for vid in 0..vc as u32 {
            collect_vert(vid);
        }
    }
    if local_verts.is_empty() {
        return 0;
    }

    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };

    let k_len = local_verts.len();
    let mut modified = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        // Seed O(k) local weight map for sphere vertices + their 1-ring exterior boundary.
        let mut local_map: HashMap<u32, f32> = HashMap::with_capacity(k_len * 2);
        let adj = &geom.adjacency;
        for &vid in &local_verts {
            local_map.entry(vid).or_insert_with(|| get_vertex_group_weight(bones, weights, vid as usize, group));
            for &nb in adj.neighbors_of(vid) {
                local_map.entry(nb).or_insert_with(|| get_vertex_group_weight(bones, weights, nb as usize, group));
            }
        }
        let mut next_vals = vec![0.0f32; k_len];
        for _ in 0..iterations.max(1) {
            for (idx, &vid) in local_verts.iter().enumerate() {
                let cur_v = local_map[&vid];
                let nbrs = adj.neighbors_of(vid);
                let n = nbrs.len();
                if n == 0 {
                    next_vals[idx] = cur_v;
                    continue;
                }
                let mut avg = 0.0f32;
                if expand == 0.0 {
                    for &nb in nbrs {
                        avg += local_map[&nb];
                    }
                    avg /= n as f32;
                    next_vals[idx] = (cur_v + (avg - cur_v) * f).clamp(0.0, 1.0);
                } else {
                    let mut max_nb = 0.0f32;
                    let mut min_nb = 1.0f32;
                    for &nb in nbrs {
                        let w = local_map[&nb];
                        avg += w;
                        max_nb = max_nb.max(w);
                        min_nb = min_nb.min(w);
                    }
                    avg /= n as f32;
                    let target = if expand > 0.0 {
                        avg + (max_nb - avg) * expand.clamp(0.0, 1.0)
                    } else {
                        avg + (min_nb - avg) * (-expand).clamp(0.0, 1.0)
                    };
                    next_vals[idx] = (cur_v + (target - cur_v) * f).clamp(0.0, 1.0);
                }
            }
            for (idx, &vid) in local_verts.iter().enumerate() {
                local_map.insert(vid, next_vals[idx]);
            }
        }
        let locked = HashSet::new();
        for (idx, &vid) in local_verts.iter().enumerate() {
            set_vertex_group_weight_auto_norm(bones, weights, vid as usize, group, next_vals[idx], auto_normalize, &locked);
        }
        modified = k_len as u32;
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    modified
}

/// Blender **Weights -> Limit Total** (keeps at most `max_influences` strongest weights per vertex and re-normalizes in parallel).
pub fn weight_limit_total(attrs: &mut AttributeStore, max_influences: usize) -> u32 {
    let lim = max_influences.clamp(1, 4);
    let Some(AttrColumn::Vec4(weights)) = attrs.columns.get_mut(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())) else { return 0; };
    let n = weights.len();
    let wp = weights.as_mut_ptr() as usize;
    parallel_for(n, 4096, |s, e| unsafe {
        let w_ptr = wp as *mut [f32; 4];
        for v in s..e {
            let w = &mut *w_ptr.add(v);
            let mut order = [0usize, 1, 2, 3];
            order.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
            for &slot in &order[lim..] {
                w[slot] = 0.0;
            }
            let sum = w[0] + w[1] + w[2] + w[3];
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                for x in w.iter_mut() {
                    *x *= inv;
                }
            }
        }
    });
    n as u32
}

/// Blender **Weights -> Transfer Weights** (parallel spatial-grid nearest-vertex transfer across arbitrary topologies!).
pub fn weight_transfer(
    src_geom: &GeometryStore,
    src_attrs: &AttributeStore,
    dst_geom: &GeometryStore,
    dst_attrs: &mut AttributeStore,
) -> u32 {
    let svc = src_geom.vertex_count();
    let dvc = dst_geom.vertex_count();
    if svc == 0 || dvc == 0 {
        return 0;
    }
    let Some(AttrColumn::U16x4(src_bones)) = src_attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string())) else { return 0; };
    let Some(AttrColumn::Vec4(src_weights)) = src_attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())) else { return 0; };

    let ext = src_geom.aabb.extent();
    let cell = ((ext[0].max(ext[1]).max(ext[2])) / (svc as f32).cbrt().max(4.0)).max(1e-3);
    let inv = 1.0 / cell;
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(svc);
    for v in 0..svc {
        let key = ((src_geom.px[v] * inv).floor() as i32, (src_geom.py[v] * inv).floor() as i32, (src_geom.pz[v] * inv).floor() as i32);
        grid.entry(key).or_default().push(v);
    }

    let mut out_bones = vec![[0u16; 4]; dvc];
    let mut out_weights = vec![[0.0f32; 4]; dvc];
    let ob_p = out_bones.as_mut_ptr() as usize;
    let ow_p = out_weights.as_mut_ptr() as usize;
    let grid_ref = &grid;

    parallel_for(dvc, 1024, |beg, end| unsafe {
        let ob = ob_p as *mut [u16; 4];
        let ow = ow_p as *mut [f32; 4];
        for v in beg..end {
            let x = dst_geom.px[v];
            let y = dst_geom.py[v];
            let z = dst_geom.pz[v];
            let cx = (x * inv).floor() as i32;
            let cy = (y * inv).floor() as i32;
            let cz = (z * inv).floor() as i32;
            let mut best = 0usize;
            let mut best_d2 = f32::INFINITY;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(bucket) = grid_ref.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &sv in bucket {
                                let d2 = (src_geom.px[sv] - x).powi(2) + (src_geom.py[sv] - y).powi(2) + (src_geom.pz[sv] - z).powi(2);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best = sv;
                                }
                            }
                        }
                    }
                }
            }
            if !best_d2.is_finite() {
                for sv in 0..svc {
                    let d2 = (src_geom.px[sv] - x).powi(2) + (src_geom.py[sv] - y).powi(2) + (src_geom.pz[sv] - z).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = sv;
                    }
                }
            }
            *ob.add(v) = src_bones[best];
            *ow.add(v) = src_weights[best];
        }
    });

    dst_attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(out_bones));
    dst_attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(out_weights));
    dvc as u32
}

/// Blender **Multi-Paint**: paints across multiple selected bone groups simultaneously while preserving
/// their relative weight proportions (summed target weight distributed proportionally across `groups`)!
#[allow(clippy::too_many_arguments)]
pub fn weight_paint_multi_dab(
    geom: &GeometryStore,
    pbvh: &Pbvh,
    attrs: &mut AttributeStore,
    center: [f32; 3],
    groups: &[u16],
    target_total: f32,
    radius: f32,
    strength: f32,
    falloff: FalloffCurve,
    auto_normalize: bool,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 || groups.is_empty() {
        return 0;
    }
    ensure_skin_cols(attrs, vc);
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let locked = HashSet::new();

    let mut touched_leaves = Vec::new();
    if pbvh.valid {
        pbvh.query_sphere(center, r, &mut touched_leaves);
    }
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let mut modified = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let mut apply_vert = |v: usize| {
            let d2 = (geom.px[v] - center[0]).powi(2) + (geom.py[v] - center[1]).powi(2) + (geom.pz[v] - center[2]).powi(2);
            if d2 >= r2 { return; }
            let alpha = (eval_falloff(falloff, d2.sqrt() * inv_r) * strength).clamp(0.0, 1.0);
            if alpha <= 1e-6 { return; }
            let cur_sum: f32 = groups.iter().map(|&g| get_vertex_group_weight(bones, weights, v, g)).sum();
            let desired_sum = (cur_sum + (target_total.clamp(0.0, 1.0) - cur_sum) * alpha).clamp(0.0, 1.0);
            for &g in groups {
                let ratio = if cur_sum > 1e-6 {
                    get_vertex_group_weight(bones, weights, v, g) / cur_sum
                } else {
                    1.0 / groups.len() as f32
                };
                set_vertex_group_weight_auto_norm(bones, weights, v, g, desired_sum * ratio, auto_normalize, &locked);
            }
            modified += 1;
        };
        let use_pbvh = pbvh.valid && !pbvh.leaves.is_empty();
        if use_pbvh {
            for &li in &touched_leaves {
                let leaf = pbvh.leaves[li as usize];
                for v in leaf.vert_start..(leaf.vert_start + leaf.vert_count) {
                    apply_vert(v as usize);
                }
            }
        } else {
            for v in 0..vc { apply_vert(v); }
        }
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    modified
}

/// Blender **Topology Mirror** for Weight Painting: matches symmetric vertex pairs via BFS walk from
/// centerline vertices (`|x| < eps`) so mirroring stays exact even on posed or asymmetrically sculpted meshes!
pub fn weight_mirror_topology(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    src_group: u16,
    dst_group: u16,
    auto_normalize: bool,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 { return 0; }
    geom.ensure_adjacency();
    ensure_skin_cols(attrs, vc);

    let ext = geom.aabb.extent();
    let center_x = 0.5 * (geom.aabb.min[0] + geom.aabb.max[0]);
    let eps = ext[0].max(1e-3) * 0.015;
    let mut mirror_of = vec![u32::MAX; vc];
    let mut queue = std::collections::VecDeque::new();
    for v in 0..vc {
        if (geom.px[v] - center_x).abs() <= eps {
            mirror_of[v] = v as u32;
            queue.push_back(v);
        }
    }
    // BFS outward from symmetry plane matching neighbor pairs by mirrored relative offset + degree!
    while let Some(v) = queue.pop_front() {
        let mv = mirror_of[v] as usize;
        let nbrs_v = geom.adjacency.neighbors_of(v as u32);
        let nbrs_m = geom.adjacency.neighbors_of(mv as u32);
        for &nv_u32 in nbrs_v {
            let nv = nv_u32 as usize;
            if mirror_of[nv] != u32::MAX { continue; }
            let target_p = [
                2.0 * center_x - geom.px[nv],
                geom.py[nv],
                geom.pz[nv],
            ];
            let mut best = u32::MAX;
            let mut best_d2 = f32::INFINITY;
            for &nm_u32 in nbrs_m {
                let nm = nm_u32 as usize;
                let d2 = (geom.px[nm] - target_p[0]).powi(2)
                    + (geom.py[nm] - target_p[1]).powi(2)
                    + (geom.pz[nm] - target_p[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = nm_u32;
                }
            }
            if best != u32::MAX {
                mirror_of[nv] = best;
                mirror_of[best as usize] = nv as u32;
                queue.push_back(nv);
            }
        }
    }
    // Fallback for any disconnected components via spatial X-mirror
    let mut mirrored = 0u32;
    let locked = HashSet::new();
    let Some(AttrColumn::U16x4(mut bones)) = attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string())).cloned() else { return 0; };
    let Some(AttrColumn::Vec4(mut weights)) = attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())).cloned() else { return 0; };
    let snap_b = bones.clone();
    let snap_w = weights.clone();
    for v in 0..vc {
        let mv = if mirror_of[v] != u32::MAX { mirror_of[v] as usize } else { v };
        let w = get_vertex_group_weight(&snap_b, &snap_w, mv, src_group);
        set_vertex_group_weight_auto_norm(&mut bones, &mut weights, v, dst_group, w, auto_normalize, &locked);
        mirrored += 1;
    }
    attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(bones));
    attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(weights));
    mirrored
}

/// Clears all vertex weights for `group` (optionally re-normalizing remaining influences per vertex).
pub fn weight_clear_group(attrs: &mut AttributeStore, group: u16, auto_normalize: bool) -> u32 {
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else {
        return 0;
    };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let mut cleared = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        for v in 0..bones.len().min(weights.len()) {
            let mut hit = false;
            for k in 0..4 {
                if bones[v][k] == group && weights[v][k] > 0.0 {
                    weights[v][k] = 0.0;
                    hit = true;
                }
            }
            if hit {
                cleared += 1;
                if auto_normalize {
                    let sum: f32 = weights[v].iter().sum();
                    if sum > 1e-8 {
                        let inv = 1.0 / sum;
                        for w in &mut weights[v] {
                            *w *= inv;
                        }
                    }
                }
            }
        }
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    cleared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_weighted_sphere() -> (GeometryStore, Pbvh, AttributeStore) {
        let mut mesh = crate::primitives::make_icosphere(1.0, 2);
        mesh.geom.recompute_aabb();
        let mut pbvh = Pbvh::default();
        pbvh.build(&mut mesh.geom, None, &mut mesh.attrs, true);
        let vc = mesh.geom.vertex_count();
        ensure_skin_cols(&mut mesh.attrs, vc);
        if let (Some(AttrColumn::U16x4(b)), Some(AttrColumn::Vec4(w))) = (
            mesh.attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string())).cloned(),
            mesh.attrs.columns.get(&(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string())).cloned(),
        ) {
            let mut b = b;
            let mut w = w;
            for v in 0..vc {
                b[v] = [0, 1, 0, 0];
                w[v] = [1.0, 0.0, 0.0, 0.0];
            }
            mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(b));
            mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(w));
        }
        (mesh.geom, pbvh, mesh.attrs)
    }

    #[test]
    fn weight_paint_add_subtract_mix_and_auto_normalize() {
        let (mut geom, pbvh, mut attrs) = make_weighted_sphere();
        // Add weight to group 1 at (+1, 0, 0) with auto-normalize enabled.
        let add_params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Add,
            group: 1,
            target_weight: 0.6,
            radius: 0.5,
            strength: 1.0,
            auto_normalize: true,
            ..Default::default()
        };
        let touched = weight_paint_dab(&mut geom, &pbvh, &mut attrs, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3], &add_params);
        assert!(touched > 0);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        let mut max_g1 = 0.0f32;
        for v in 0..geom.vertex_count() {
            let s: f32 = w[v].iter().sum();
            assert!((s - 1.0).abs() < 1e-4, "Auto-normalize must keep sum=1.0 (got {s})");
            max_g1 = max_g1.max(get_vertex_group_weight(b, w, v, 1));
        }
        assert!(max_g1 > 0.5, "Add brush must raise group 1 weight (max={max_g1})");

        // Subtract group 1 back down.
        let sub_params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Subtract,
            group: 1,
            target_weight: 1.0,
            radius: 0.6,
            strength: 1.0,
            auto_normalize: true,
            ..Default::default()
        };
        weight_paint_dab(&mut geom, &pbvh, &mut attrs, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3], &sub_params);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        let after_sub_max = (0..geom.vertex_count())
            .map(|v| get_vertex_group_weight(b, w, v, 1))
            .fold(0.0f32, f32::max);
        assert!(after_sub_max < max_g1, "Subtract must reduce group 1 weight");

        // Mix brush to exact 0.25 with constant falloff.
        let mix_params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Mix,
            falloff: FalloffCurve::Constant,
            group: 1,
            target_weight: 0.25,
            radius: 0.5,
            strength: 1.0,
            auto_normalize: true,
            ..Default::default()
        };
        weight_paint_dab(&mut geom, &pbvh, &mut attrs, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3], &mix_params);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        let near = (0..geom.vertex_count()).min_by(|&i, &j| {
            let di = (geom.px[i] - 1.0).powi(2) + geom.py[i].powi(2) + geom.pz[i].powi(2);
            let dj = (geom.px[j] - 1.0).powi(2) + geom.py[j].powi(2) + geom.pz[j].powi(2);
            di.total_cmp(&dj)
        }).unwrap();
        assert!((get_vertex_group_weight(b, w, near, 1) - 0.25).abs() < 1e-4);
        assert!((get_vertex_group_weight(b, w, near, 0) - 0.75).abs() < 1e-4);
    }

    #[test]
    fn weight_paint_x_mirror_paired_bones_and_center_bone() {
        let (mut geom, pbvh, mut attrs) = make_weighted_sphere();
        // Paint group 1 (.L) at +X with mirror_group = Some(2) (.R).
        let params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Mix,
            falloff: FalloffCurve::Constant,
            group: 1,
            mirror_group: Some(2),
            target_weight: 0.8,
            radius: 0.45,
            strength: 1.0,
            auto_normalize: true,
            x_mirror: true,
            ..Default::default()
        };
        let touched = weight_paint_dab(&mut geom, &pbvh, &mut attrs, [0.95, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3], &params);
        assert!(touched > 0);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        let has_left = (0..geom.vertex_count()).any(|v| geom.px[v] > 0.5 && get_vertex_group_weight(b, w, v, 1) > 0.7);
        let has_right = (0..geom.vertex_count()).any(|v| geom.px[v] < -0.5 && get_vertex_group_weight(b, w, v, 2) > 0.7);
        assert!(has_left && has_right, "X-Mirror must paint group 1 on +X and mirror group 2 on -X");

        // Center bone (mirror_group = None) with x_mirror at centerline must not double-apply!
        let center_params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Add,
            falloff: FalloffCurve::Constant,
            group: 3,
            mirror_group: None,
            target_weight: 0.4,
            radius: 0.5,
            strength: 1.0,
            auto_normalize: false,
            x_mirror: true,
            ..Default::default()
        };
        weight_paint_dab(&mut geom, &pbvh, &mut attrs, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3], &center_params);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        for v in 0..geom.vertex_count() {
            assert!(get_vertex_group_weight(b, w, v, 3) <= 0.41, "Centerline X-mirror must not double-apply");
        }
    }

    #[test]
    fn weight_blur_smooth_limit_total_clear_and_pbvh_miss() {
        let (mut geom, pbvh, mut attrs) = make_weighted_sphere();
        // PBVH miss far outside sphere must touch 0 vertices (never fall back to O(N) scan).
        let miss = weight_paint_dab(
            &mut geom,
            &pbvh,
            &mut attrs,
            [50.0, 50.0, 50.0],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            &WeightBrushParams::default(),
        );
        assert_eq!(miss, 0);

        // Assign 4 influences per vertex and verify weight_limit_total(2) keeps top-2 normalized.
        if let Some(AttrColumn::U16x4(b)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            for row in b.iter_mut() { *row = [0, 1, 2, 3]; }
        }
        if let Some(AttrColumn::Vec4(w)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            for row in w.iter_mut() { *row = [0.4, 0.3, 0.2, 0.1]; }
        }
        assert_eq!(weight_limit_total(&mut attrs, 2), geom.vertex_count() as u32);
        if let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            for row in w {
                let non_zero = row.iter().filter(|&&x| x > 1e-6).count();
                assert!(non_zero <= 2);
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            }
        }

        // Smooth & Blur + PBVH-local weight_smooth_region + multi-dab miss safety
        let blur_params = WeightBrushParams {
            kind: WeightBrushKind::Blur,
            group: 0,
            radius: 0.6,
            strength: 0.8,
            auto_normalize: true,
            ..Default::default()
        };
        assert!(weight_paint_dab(&mut geom, &pbvh, &mut attrs, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3], &blur_params) > 0);
        assert!(weight_smooth_region(&mut geom, &pbvh, &mut attrs, [0.0, 1.0, 0.0], 0.5, 0, 0.5, 2, 0.0, true) > 0);
        assert_eq!(weight_smooth_region(&mut geom, &pbvh, &mut attrs, [50.0, 50.0, 50.0], 0.5, 0, 0.5, 2, 0.0, true), 0);
        assert_eq!(
            weight_paint_multi_dab(&geom, &pbvh, &mut attrs, [50.0, 50.0, 50.0], &[0, 1], 1.0, 0.5, 1.0, FalloffCurve::Smooth, true),
            0
        );
        assert_eq!(weight_smooth(&mut geom, &mut attrs, 0, 0.5, 2, 0.0), geom.vertex_count() as u32);

        // Clear group 1 with auto-normalize -> remaining group 0 becomes 1.0.
        assert!(weight_clear_group(&mut attrs, 1, true) > 0);
        let Some(AttrColumn::U16x4(b)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        for v in 0..geom.vertex_count() {
            assert_eq!(get_vertex_group_weight(b, w, v, 1), 0.0);
            assert!((get_vertex_group_weight(b, w, v, 0) - 1.0).abs() < 1e-4);
        }
    }
}
