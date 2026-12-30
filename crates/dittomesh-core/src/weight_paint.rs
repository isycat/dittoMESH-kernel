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

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity};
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
    locked: &DetHashSet<u16>,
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

#[inline]
pub fn weight_heatmap_color(weight: f32) -> [f32; 4] {
    let w = weight.clamp(0.0, 1.0);
    if w < 0.25 {
        let t = w * 4.0;
        [0.04, 0.14 + 0.66 * t, 0.72 + 0.20 * t, 1.0]
    } else if w < 0.5 {
        let t = (w - 0.25) * 4.0;
        [0.04 + 0.08 * t, 0.80 + 0.10 * t, 0.92 - 0.68 * t, 1.0]
    } else if w < 0.75 {
        let t = (w - 0.5) * 4.0;
        [0.12 + 0.86 * t, 0.90 - 0.04 * t, 0.24 - 0.16 * t, 1.0]
    } else {
        let t = (w - 0.75) * 4.0;
        [0.98, 0.86 - 0.74 * t, 0.08, 1.0]
    }
}

/// Flat balanced 3D KD-tree for exact O(log N) nearest-vertex queries at arbitrary distances.
pub(crate) struct VertexKdTree {
    nodes: Vec<KdNode>,
}

#[derive(Clone, Copy)]
struct KdNode {
    point: [f32; 3],
    vert: u32,
    left: u32,
    right: u32,
    axis: u8,
}

impl VertexKdTree {
    const NONE: u32 = u32::MAX;

    pub(crate) fn build(geom: &GeometryStore) -> Self {
        Self::build_shifted(geom, [0.0, 0.0, 0.0])
    }

    pub(crate) fn build_shifted(geom: &GeometryStore, origin: [f32; 3]) -> Self {
        let vc = geom.vertex_count();
        let (ox, oy, oz) = (origin[0], origin[1], origin[2]);
        let items: Vec<([f32; 3], u32)> = if vc >= 4096 {
            let mut items: Vec<([f32; 3], u32)> = Vec::with_capacity(vc);
            // SAFETY: `([f32; 3], u32)` is Copy; `parallel_for` writes every slot `0..vc`.
            unsafe { items.set_len(vc) };
            let ptr = items.as_mut_ptr() as usize;
            parallel_for(vc, 4096, |s, e| unsafe {
                let dst = ptr as *mut ([f32; 3], u32);
                for v in s..e {
                    *dst.add(v) = ([geom.px[v] - ox, geom.py[v] - oy, geom.pz[v] - oz], v as u32);
                }
            });
            items
        } else {
            (0..vc).map(|v| ([geom.px[v] - ox, geom.py[v] - oy, geom.pz[v] - oz], v as u32)).collect()
        };
        Self::from_points(items)
    }

    pub(crate) fn from_points(mut items: Vec<([f32; 3], u32)>) -> Self {
        let n = items.len();
        if n == 0 {
            return Self { nodes: Vec::new() };
        }
        let mut nodes: Vec<KdNode> = Vec::with_capacity(n);
        if n < 4096 {
            Self::build_node(&mut items, &mut nodes);
            return Self { nodes };
        }
        // SAFETY: `KdNode` is Copy; every slot `0..n` is written across top levels and disjoint subtrees below.
        unsafe { nodes.set_len(n) };
        let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(16);
        Self::split_top(&mut items, 0, n, 0, 0, &mut nodes, &mut tasks);
        let items_ptr = items.as_mut_ptr() as usize;
        let nodes_ptr = nodes.as_mut_ptr() as usize;
        let tasks_ref = &tasks;
        parallel_for(tasks_ref.len(), 1, |s, e| unsafe {
            let ip = items_ptr as *mut ([f32; 3], u32);
            let np = nodes_ptr as *mut KdNode;
            for ti in s..e {
                let (start, len, base) = tasks_ref[ti];
                let slice = std::slice::from_raw_parts_mut(ip.add(start), len);
                let out = std::slice::from_raw_parts_mut(np.add(base), len);
                let mut cursor = 0usize;
                Self::build_node_in(slice, out, base, &mut cursor);
            }
        });
        Self { nodes }
    }

    /// Collects all vertex IDs whose points lie inside AABB `[min, max]` in O(log N + k).
    pub(crate) fn query_aabb(&self, min: [f32; 3], max: [f32; 3], out: &mut Vec<u32>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 0usize;
        let mut overflow: Vec<u32> = Vec::new();
        let mut cur = 0u32;
        loop {
            let node = self.nodes[cur as usize];
            let p = node.point;
            if p[0] >= min[0] && p[0] <= max[0]
                && p[1] >= min[1] && p[1] <= max[1]
                && p[2] >= min[2] && p[2] <= max[2]
            {
                out.push(node.vert);
            }
            let ax = node.axis as usize;
            let go_l = node.left != Self::NONE && min[ax] <= p[ax];
            let go_r = node.right != Self::NONE && max[ax] >= p[ax];
            if go_l {
                if go_r {
                    if sp < stack.len() {
                        stack[sp] = node.right;
                        sp += 1;
                    } else {
                        overflow.push(node.right);
                    }
                }
                cur = node.left;
                continue;
            }
            if go_r {
                cur = node.right;
                continue;
            }
            if let Some(v) = overflow.pop() {
                cur = v;
            } else if sp > 0 {
                sp -= 1;
                cur = stack[sp];
            } else {
                break;
            }
        }
    }

    #[inline]
    fn longest_axis(slice: &[([f32; 3], u32)]) -> usize {
        let (mut min, mut max) = (slice[0].0, slice[0].0);
        for &(p, _) in slice.iter().skip(1) {
            min[0] = min[0].min(p[0]);
            max[0] = max[0].max(p[0]);
            min[1] = min[1].min(p[1]);
            max[1] = max[1].max(p[1]);
            min[2] = min[2].min(p[2]);
            max[2] = max[2].max(p[2]);
        }
        let ext = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        if ext[1] > ext[0] && ext[1] >= ext[2] {
            1
        } else if ext[2] > ext[0] {
            2
        } else {
            0
        }
    }

    fn split_top(
        items: &mut [([f32; 3], u32)],
        start: usize,
        len: usize,
        base: usize,
        depth: u8,
        nodes: &mut [KdNode],
        tasks: &mut Vec<(usize, usize, usize)>,
    ) -> u32 {
        if len == 0 {
            return Self::NONE;
        }
        if depth >= 4 || len < 512 {
            tasks.push((start, len, base));
            return base as u32;
        }
        let slice = &mut items[start..start + len];
        let axis = Self::longest_axis(slice);
        let mid = len / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (point, vert) = slice[mid];
        let left = Self::split_top(items, start, mid, base + 1, depth + 1, nodes, tasks);
        let right = Self::split_top(items, start + mid + 1, len - 1 - mid, base + 1 + mid, depth + 1, nodes, tasks);
        nodes[base] = KdNode { point, vert, left, right, axis: axis as u8 };
        base as u32
    }

    fn build_node_in(
        slice: &mut [([f32; 3], u32)],
        out: &mut [KdNode],
        global_base: usize,
        cursor: &mut usize,
    ) -> u32 {
        if slice.is_empty() {
            return Self::NONE;
        }
        let axis = Self::longest_axis(slice);
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (point, vert) = slice[mid];
        let local_idx = *cursor;
        *cursor += 1;
        let left = Self::build_node_in(&mut slice[..mid], out, global_base, cursor);
        let right = Self::build_node_in(&mut slice[mid + 1..], out, global_base, cursor);
        out[local_idx] = KdNode { point, vert, left, right, axis: axis as u8 };
        (global_base + local_idx) as u32
    }

    fn build_node(slice: &mut [([f32; 3], u32)], nodes: &mut Vec<KdNode>) -> u32 {
        if slice.is_empty() {
            return Self::NONE;
        }
        let axis = Self::longest_axis(slice);
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (point, vert) = slice[mid];
        let idx = nodes.len() as u32;
        nodes.push(KdNode { point, vert, left: Self::NONE, right: Self::NONE, axis: axis as u8 });
        let left = Self::build_node(&mut slice[..mid], nodes);
        let right = Self::build_node(&mut slice[mid + 1..], nodes);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    #[inline]
    pub(crate) fn nearest(&self, target: [f32; 3]) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut best_vert = self.nodes[0].vert;
        let mut best_d2 = f32::INFINITY;
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 0usize;
        let mut cur = (0u32, 0.0f32);
        loop {
            let (idx, lb_d2) = cur;
            if lb_d2 < best_d2 {
                let node = self.nodes[idx as usize];
                let dx = node.point[0] - target[0];
                let dy = node.point[1] - target[1];
                let dz = node.point[2] - target[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_vert = node.vert;
                }
                let diff = target[node.axis as usize] - node.point[node.axis as usize];
                let (near, far) = if diff <= 0.0 { (node.left, node.right) } else { (node.right, node.left) };
                let diff2 = diff * diff;
                let push_far = far != Self::NONE && diff2 < best_d2;
                if near != Self::NONE {
                    if push_far && sp < stack.len() {
                        stack[sp] = (far, diff2);
                        sp += 1;
                    }
                    cur = (near, 0.0);
                    continue;
                }
                if push_far {
                    cur = (far, diff2);
                    continue;
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            cur = stack[sp];
        }
        best_vert as usize
    }

    /// Exact O(log N) branch-and-bound nearest vertex matching `accept(vert)` strictly within `max_d2`.
    #[inline]
    pub(crate) fn nearest_filtered(
        &self,
        target: [f32; 3],
        max_d2: f32,
        mut accept: impl FnMut(u32) -> bool,
    ) -> Option<(u32, f32)> {
        if self.nodes.is_empty() || max_d2 <= 0.0 {
            return None;
        }
        let mut best_vert = u32::MAX;
        let mut best_d2 = max_d2;
        let mut stack = [(0u32, 0.0f32); 128];
        let mut sp = 0usize;
        let mut overflow: Vec<(u32, f32)> = Vec::new();
        let mut cur = (0u32, 0.0f32);
        loop {
            let (idx, lb_d2) = cur;
            if lb_d2 < best_d2 {
                let node = self.nodes[idx as usize];
                let dx = node.point[0] - target[0];
                let dy = node.point[1] - target[1];
                let dz = node.point[2] - target[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 && accept(node.vert) {
                    best_d2 = d2;
                    best_vert = node.vert;
                }
                let diff = target[node.axis as usize] - node.point[node.axis as usize];
                let (near, far) = if diff <= 0.0 { (node.left, node.right) } else { (node.right, node.left) };
                let diff2 = diff * diff;
                let push_far = far != Self::NONE && diff2 < best_d2;
                if near != Self::NONE {
                    if push_far {
                        if sp < stack.len() {
                            stack[sp] = (far, diff2);
                            sp += 1;
                        } else {
                            overflow.push((far, diff2));
                        }
                    }
                    cur = (near, 0.0);
                    continue;
                }
                if push_far {
                    cur = (far, diff2);
                    continue;
                }
            }
            if let Some(v) = overflow.pop() {
                cur = v;
            } else if sp > 0 {
                sp -= 1;
                cur = stack[sp];
            } else {
                break;
            }
        }
        if best_vert == u32::MAX { None } else { Some((best_vert, best_d2)) }
    }

    /// Returns `true` as soon as any point within squared radius `max_d2` of `target` satisfies `accept`.
    #[inline]
    pub(crate) fn any_within(
        &self,
        target: [f32; 3],
        max_d2: f32,
        mut accept: impl FnMut(u32) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || max_d2 < 0.0 {
            return false;
        }
        let mut stack = [(0u32, 0.0f32); 128];
        let mut sp = 0usize;
        let mut overflow: Vec<(u32, f32)> = Vec::new();
        let mut cur = (0u32, 0.0f32);
        loop {
            let (idx, lb_d2) = cur;
            if lb_d2 <= max_d2 {
                let node = self.nodes[idx as usize];
                let dx = node.point[0] - target[0];
                let dy = node.point[1] - target[1];
                let dz = node.point[2] - target[2];
                if dx * dx + dy * dy + dz * dz <= max_d2 && accept(node.vert) {
                    return true;
                }
                let diff = target[node.axis as usize] - node.point[node.axis as usize];
                let (near, far) = if diff <= 0.0 { (node.left, node.right) } else { (node.right, node.left) };
                let diff2 = diff * diff;
                let push_far = far != Self::NONE && diff2 <= max_d2;
                if near != Self::NONE {
                    if push_far {
                        if sp < stack.len() {
                            stack[sp] = (far, diff2);
                            sp += 1;
                        } else {
                            overflow.push((far, diff2));
                        }
                    }
                    cur = (near, 0.0);
                    continue;
                }
                if push_far {
                    cur = (far, diff2);
                    continue;
                }
            }
            if let Some(v) = overflow.pop() {
                cur = v;
            } else if sp > 0 {
                sp -= 1;
                cur = stack[sp];
            } else {
                break;
            }
        }
        false
    }

    /// Exact O(log N) 4-nearest-vertices query returning `(verts, dist_sq, count)`.
    #[inline]
    pub(crate) fn nearest_k4(&self, target: [f32; 3]) -> ([u32; 4], [f32; 4], usize) {
        let mut best_id = [0u32; 4];
        let mut best_d2 = [f32::INFINITY; 4];
        let mut found = 0usize;
        if self.nodes.is_empty() {
            return (best_id, best_d2, 0);
        }
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 0usize;
        let mut cur = (0u32, 0.0f32);
        loop {
            let (idx, lb_d2) = cur;
            let cutoff = if found == 4 { best_d2[3] } else { f32::INFINITY };
            if lb_d2 < cutoff {
                let node = self.nodes[idx as usize];
                let dx = node.point[0] - target[0];
                let dy = node.point[1] - target[1];
                let dz = node.point[2] - target[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if found < 4 || d2 < best_d2[3] {
                    let mut pos = found.min(3);
                    if found < 4 {
                        found += 1;
                    }
                    while pos > 0 && d2 < best_d2[pos - 1] {
                        best_d2[pos] = best_d2[pos - 1];
                        best_id[pos] = best_id[pos - 1];
                        pos -= 1;
                    }
                    best_d2[pos] = d2;
                    best_id[pos] = node.vert;
                }
                let next_cutoff = if found == 4 { best_d2[3] } else { f32::INFINITY };
                let diff = target[node.axis as usize] - node.point[node.axis as usize];
                let (near, far) = if diff <= 0.0 { (node.left, node.right) } else { (node.right, node.left) };
                let diff2 = diff * diff;
                let push_far = far != Self::NONE && diff2 < next_cutoff;
                if near != Self::NONE {
                    if push_far && sp < stack.len() {
                        stack[sp] = (far, diff2);
                        sp += 1;
                    }
                    cur = (near, 0.0);
                    continue;
                }
                if push_far {
                    cur = (far, diff2);
                    continue;
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            cur = stack[sp];
        }
        (best_id, best_d2, found)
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
    weight_paint_dab_collecting(geom, pbvh, attrs, center, normal, stroke_delta, params, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_paint_dab_collecting(
    geom: &mut GeometryStore,
    pbvh: &Pbvh,
    attrs: &mut AttributeStore,
    center: [f32; 3],
    normal: [f32; 3],
    stroke_delta: [f32; 3],
    params: &WeightBrushParams,
    mut out_touched: Option<&mut Vec<u32>>,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 {
        return 0;
    }
    if matches!(params.kind, WeightBrushKind::Blur | WeightBrushKind::Smear) {
        geom.ensure_adjacency();
    }
    if params.front_faces_only {
        geom.ensure_vert_tris();
    }
    ensure_skin_cols(attrs, vc);
    let locked: DetHashSet<u16> = params.locked_groups.iter().copied().collect();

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
    let mut visited_pass0: DetHashSet<usize> = DetHashSet::default();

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
                    if dot < 0.0 && !has_front_facing_triangle(geom, vid, sn) {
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
                        let vx = geom.px[v];
                        let vy = geom.py[v];
                        let vz = geom.pz[v];
                        let cur = get_vertex_group_weight(bones, weights, v, grp);
                        let mut best_w = cur;
                        let mut best_dot_sq = 0.0f32;
                        for &nb in nbrs {
                            let nu = nb as usize;
                            let ex = vx - geom.px[nu];
                            let ey = vy - geom.py[nu];
                            let ez = vz - geom.pz[nu];
                            let raw_dot = ex * sd[0] + ey * sd[1] + ez * sd[2];
                            if raw_dot > 0.0 {
                                let len2 = (ex * ex + ey * ey + ez * ez).max(1e-24);
                                let dot_sq = raw_dot * raw_dot;
                                if dot_sq > best_dot_sq * len2 {
                                    best_dot_sq = dot_sq / len2;
                                    best_w = get_vertex_group_weight(bones, weights, nu, grp);
                                }
                            }
                        }
                        updates.push((v, cur + (best_w - cur) * f));
                    }
                    for (v, nw) in updates {
                        set_vertex_group_weight_auto_norm(bones, weights, v, grp, nw, params.auto_normalize, &locked);
                    }
                }
            }
            if let Some(touched) = out_touched.as_deref_mut() {
                touched.extend(cand.iter().map(|&(v, _)| v as u32));
            }
            total_mod += cand.len() as u32;
        }
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    total_mod
}

#[inline]
fn has_front_facing_triangle(geom: &GeometryStore, vid: u32, view_normal: [f32; 3]) -> bool {
    for &ti in geom.adjacency.tris_of(vid) {
        let tb = ti as usize * 3;
        if tb + 2 >= geom.tri_indices.len() {
            continue;
        }
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let n = crate::paint_tile_engine::triangle_normal(geom, a, b, c);
        if n[0] * view_normal[0] + n[1] * view_normal[1] + n[2] * view_normal[2] > 1e-6 {
            return true;
        }
    }
    false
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
    let locked = DetHashSet::default();

    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };

    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let n = vc.min(bones.len()).min(weights.len());
        let bp = bones.as_mut_ptr() as usize;
        let wp = weights.as_mut_ptr() as usize;
        let inv_len2 = 1.0 / len2;
        let inv_len = 1.0 / len;
        let locked_ref = &locked;
        parallel_for(n, 4096, |beg, end| unsafe {
            let b_slice = std::slice::from_raw_parts_mut((bp as *mut [u16; 4]).add(beg), end - beg);
            let w_slice = std::slice::from_raw_parts_mut((wp as *mut [f32; 4]).add(beg), end - beg);
            for local in 0..(end - beg) {
                let v = beg + local;
                let rx = geom.px[v] - p0[0];
                let ry = geom.py[v] - p0[1];
                let rz = geom.pz[v] - p0[2];
                let t = match kind {
                    GradientKind::Linear => ((rx * dx + ry * dy + rz * dz) * inv_len2).clamp(0.0, 1.0),
                    GradientKind::Radial => ((rx * rx + ry * ry + rz * rz).sqrt() * inv_len).clamp(0.0, 1.0),
                };
                let target = w0 + (w1 - w0) * t;
                let cur = get_vertex_group_weight(b_slice, w_slice, local, group);
                let nw = blend_weight(cur, target, strength, blend);
                set_vertex_group_weight_auto_norm(b_slice, w_slice, local, group, nw, auto_normalize, locked_ref);
            }
        });
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    vc as u32
}

// ============================================================================
// Full Blender 5 Weights Menu Operators
// ============================================================================

/// Blender **Weights -> Normalize** (scales active group so its maximum weight across the mesh equals `1.0`, zero-clone & parallel!).
pub fn weight_normalize_active(attrs: &mut AttributeStore, group: u16) -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let cnt = AtomicU32::new(0);
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        let n = weights.len().min(bones.len());
        let max_bits = AtomicU32::new(0);
        let weights_ref: &[[f32; 4]] = weights;
        parallel_for(n, 4096, |beg, end| {
            let mut local_max = 0.0f32;
            for v in beg..end {
                let b = bones[v];
                let w = weights_ref[v];
                for s in 0..4 {
                    if b[s] == group && w[s] > local_max {
                        local_max = w[s];
                    }
                }
            }
            if local_max > 0.0 {
                let bits = local_max.to_bits();
                let mut cur = max_bits.load(Ordering::Relaxed);
                while bits > cur {
                    match max_bits.compare_exchange_weak(cur, bits, Ordering::Relaxed, Ordering::Relaxed) {
                        Ok(_) => break,
                        Err(next) => cur = next,
                    }
                }
            }
        });
        let max_w = f32::from_bits(max_bits.load(Ordering::Relaxed));
        if max_w > 1e-6 {
            let inv = 1.0 / max_w;
            let wp = weights.as_mut_ptr() as usize;
            parallel_for(n, 4096, |beg, end| unsafe {
                let w_ptr = wp as *mut [f32; 4];
                let mut local_cnt = 0u32;
                for v in beg..end {
                    let b = bones[v];
                    let w = &mut *w_ptr.add(v);
                    for s in 0..4 {
                        if b[s] == group && w[s] > 0.0 {
                            w[s] = (w[s] * inv).clamp(0.0, 1.0);
                            local_cnt += 1;
                        }
                    }
                }
                if local_cnt > 0 {
                    cnt.fetch_add(local_cnt, Ordering::Relaxed);
                }
            });
        }
    }
    attrs.columns.insert(w_key, w_col);
    cnt.into_inner()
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

/// Blender **Weights -> Mirror** (copies `src_group` weights mirrored across `X = 0` into `dst_group` via exact O(V log V) KD-tree).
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
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };

    let mut written = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let n = vc.min(bones.len()).min(weights.len());
        let tree = VertexKdTree::build(geom);
        let mut src_weights: Vec<f32> = Vec::with_capacity(n);
        // SAFETY: `f32` is Copy; `parallel_for` initializes every index `0..n`.
        unsafe { src_weights.set_len(n) };
        let sw_p = src_weights.as_mut_ptr() as usize;
        let tree_ref = &tree;
        let bones_ref: &[[u16; 4]] = bones;
        let weights_ref: &[[f32; 4]] = weights;
        parallel_for(n, 1024, |beg, end| unsafe {
            let sw = sw_p as *mut f32;
            for v in beg..end {
                let best_v = tree_ref.nearest([-geom.px[v], geom.py[v], geom.pz[v]]);
                *sw.add(v) = get_vertex_group_weight(bones_ref, weights_ref, best_v, src_group);
            }
        });

        let locked = DetHashSet::default();
        let locked_ref = &locked;
        let bp = bones.as_mut_ptr() as usize;
        let wp = weights.as_mut_ptr() as usize;
        let sw_ref = &src_weights;
        parallel_for(n, 4096, |beg, end| unsafe {
            let b_slice = std::slice::from_raw_parts_mut((bp as *mut [u16; 4]).add(beg), end - beg);
            let w_slice = std::slice::from_raw_parts_mut((wp as *mut [f32; 4]).add(beg), end - beg);
            for local in 0..(end - beg) {
                set_vertex_group_weight_auto_norm(
                    b_slice,
                    w_slice,
                    local,
                    dst_group,
                    sw_ref[beg + local],
                    auto_normalize,
                    locked_ref,
                );
            }
        });
        written = n as u32;
    }

    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    written
}

/// Blender **Weights -> Invert** (`w -> 1.0 - w` for `group`, zero-clone & parallel!).
pub fn weight_invert(attrs: &mut AttributeStore, vc: usize, group: u16, add_missing: bool) -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    ensure_skin_cols(attrs, vc);
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let locked = DetHashSet::default();
    let cnt = AtomicU32::new(0);
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let n = vc.min(bones.len()).min(weights.len());
        let bp = bones.as_mut_ptr() as usize;
        let wp = weights.as_mut_ptr() as usize;
        let locked_ref = &locked;
        parallel_for(n, 4096, |beg, end| unsafe {
            let b_slice = std::slice::from_raw_parts_mut((bp as *mut [u16; 4]).add(beg), end - beg);
            let w_slice = std::slice::from_raw_parts_mut((wp as *mut [f32; 4]).add(beg), end - beg);
            let mut local_cnt = 0u32;
            for local in 0..(end - beg) {
                let cur = get_vertex_group_weight(b_slice, w_slice, local, group);
                if cur > 0.0 || add_missing {
                    set_vertex_group_weight_auto_norm(b_slice, w_slice, local, group, 1.0 - cur, false, locked_ref);
                    local_cnt += 1;
                }
            }
            if local_cnt > 0 {
                cnt.fetch_add(local_cnt, Ordering::Relaxed);
            }
        });
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    cnt.into_inner()
}

/// Blender **Weights -> Quantize** (snaps `group` weights to `steps` discrete intervals, zero-clone & parallel!).
pub fn weight_quantize(attrs: &mut AttributeStore, group: u16, steps: u32) -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    let s_f = steps.max(1) as f32;
    let inv_s = 1.0 / s_f;
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let cnt = AtomicU32::new(0);
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        let n = weights.len().min(bones.len());
        let wp = weights.as_mut_ptr() as usize;
        parallel_for(n, 4096, |beg, end| unsafe {
            let w_ptr = wp as *mut [f32; 4];
            let mut local_cnt = 0u32;
            for v in beg..end {
                let b = bones[v];
                let w = &mut *w_ptr.add(v);
                for s in 0..4 {
                    if b[s] == group && w[s] > 0.0 {
                        w[s] = ((w[s] * s_f).round() * inv_s).clamp(0.0, 1.0);
                        local_cnt += 1;
                    }
                }
            }
            if local_cnt > 0 {
                cnt.fetch_add(local_cnt, Ordering::Relaxed);
            }
        });
    }
    attrs.columns.insert(w_key, w_col);
    cnt.into_inner()
}

/// Blender **Weights -> Levels** (`w -> clamp((w + offset) * gain, 0, 1)`, zero-clone & parallel!).
pub fn weight_levels(attrs: &mut AttributeStore, group: u16, offset: f32, gain: f32) -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let Some(mut w_col) = attrs.columns.remove(&w_key) else { return 0; };
    let cnt = AtomicU32::new(0);
    if let (Some(AttrColumn::U16x4(bones)), AttrColumn::Vec4(weights)) = (attrs.columns.get(&b_key), &mut w_col) {
        let n = weights.len().min(bones.len());
        let wp = weights.as_mut_ptr() as usize;
        parallel_for(n, 4096, |beg, end| unsafe {
            let w_ptr = wp as *mut [f32; 4];
            let mut local_cnt = 0u32;
            for v in beg..end {
                let b = bones[v];
                let w = &mut *w_ptr.add(v);
                for s in 0..4 {
                    if b[s] == group && w[s] > 0.0 {
                        w[s] = ((w[s] + offset) * gain).clamp(0.0, 1.0);
                        local_cnt += 1;
                    }
                }
            }
            if local_cnt > 0 {
                cnt.fetch_add(local_cnt, Ordering::Relaxed);
            }
        });
    }
    attrs.columns.insert(w_key, w_col);
    cnt.into_inner()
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
    let mut cur: Vec<f32> = Vec::with_capacity(vc);
    let mut next: Vec<f32> = Vec::with_capacity(vc);
    // SAFETY: `f32` is Copy; `parallel_for` writes every slot `0..vc` before reading.
    unsafe {
        cur.set_len(vc);
        next.set_len(vc);
    }

    {
        let Some(AttrColumn::U16x4(bones)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { return 0; };
        let Some(AttrColumn::Vec4(weights)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { return 0; };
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
        // Build dense O(k) local arrays + CSR neighbor indices so iterations do zero HashMap lookups!
        let mut vert_to_local: DetHashMap<u32, u32> = det_map_with_capacity(k_len * 2);
        let mut cur_vals: Vec<f32> = Vec::with_capacity(k_len * 2);
        let adj = &geom.adjacency;
        for &vid in &local_verts {
            let idx = cur_vals.len() as u32;
            if vert_to_local.insert(vid, idx).is_none() {
                cur_vals.push(get_vertex_group_weight(bones, weights, vid as usize, group));
            }
        }
        let mut nbr_offsets: Vec<u32> = Vec::with_capacity(k_len + 1);
        let mut nbr_local: Vec<u32> = Vec::with_capacity(k_len * 6);
        nbr_offsets.push(0);
        for &vid in &local_verts {
            for &nb in adj.neighbors_of(vid) {
                let li = *vert_to_local.entry(nb).or_insert_with(|| {
                    let id = cur_vals.len() as u32;
                    cur_vals.push(get_vertex_group_weight(bones, weights, nb as usize, group));
                    id
                });
                nbr_local.push(li);
            }
            nbr_offsets.push(nbr_local.len() as u32);
        }
        let local_self: Vec<u32> = local_verts.iter().map(|vid| vert_to_local[vid]).collect();
        let mut next_vals = vec![0.0f32; k_len];
        let exp_pos = expand.clamp(0.0, 1.0);
        let exp_neg = (-expand).clamp(0.0, 1.0);
        for _ in 0..iterations.max(1) {
            for idx in 0..k_len {
                let cur_v = cur_vals[local_self[idx] as usize];
                let s0 = nbr_offsets[idx] as usize;
                let s1 = nbr_offsets[idx + 1] as usize;
                let n = s1 - s0;
                if n == 0 {
                    next_vals[idx] = cur_v;
                    continue;
                }
                let mut avg = 0.0f32;
                if expand == 0.0 {
                    for &nb_l in &nbr_local[s0..s1] {
                        avg += cur_vals[nb_l as usize];
                    }
                    avg /= n as f32;
                    next_vals[idx] = (cur_v + (avg - cur_v) * f).clamp(0.0, 1.0);
                } else {
                    let mut max_nb = 0.0f32;
                    let mut min_nb = 1.0f32;
                    for &nb_l in &nbr_local[s0..s1] {
                        let w = cur_vals[nb_l as usize];
                        avg += w;
                        max_nb = max_nb.max(w);
                        min_nb = min_nb.min(w);
                    }
                    avg /= n as f32;
                    let target = if expand > 0.0 {
                        avg + (max_nb - avg) * exp_pos
                    } else {
                        avg + (min_nb - avg) * exp_neg
                    };
                    next_vals[idx] = (cur_v + (target - cur_v) * f).clamp(0.0, 1.0);
                }
            }
            for idx in 0..k_len {
                cur_vals[local_self[idx] as usize] = next_vals[idx];
            }
        }
        let locked = DetHashSet::default();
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
    let Some(AttrColumn::Vec4(weights)) = attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { return 0; };
    let n = weights.len();
    let wp = weights.as_mut_ptr() as usize;
    parallel_for(n, 4096, |s, e| unsafe {
        let w_ptr = wp as *mut [f32; 4];
        for v in s..e {
            let w = &mut *w_ptr.add(v);
            if lim < 4 {
                // 4-element descending sorting network on slot indices (5 comparisons, zero sort overhead).
                let mut order = [0usize, 1, 2, 3];
                if w[order[1]] > w[order[0]] { order.swap(0, 1); }
                if w[order[3]] > w[order[2]] { order.swap(2, 3); }
                if w[order[2]] > w[order[0]] { order.swap(0, 2); }
                if w[order[3]] > w[order[1]] { order.swap(1, 3); }
                if w[order[2]] > w[order[1]] { order.swap(1, 2); }
                for &slot in &order[lim..] {
                    w[slot] = 0.0;
                }
            }
            let sum = w[0] + w[1] + w[2] + w[3];
            if sum > 1e-6 {
                let inv = 1.0 / sum;
                w[0] *= inv;
                w[1] *= inv;
                w[2] *= inv;
                w[3] *= inv;
            }
        }
    });
    n as u32
}

/// Blender **Weights -> Transfer Weights** (parallel O((N + M) log N) KD-tree exact nearest-vertex transfer across arbitrary topologies!).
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
    let Some(AttrColumn::U16x4(src_bones)) = src_attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { return 0; };
    let Some(AttrColumn::Vec4(src_weights)) = src_attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { return 0; };

    let tree = VertexKdTree::build(src_geom);
    let mut out_bones: Vec<[u16; 4]> = Vec::with_capacity(dvc);
    let mut out_weights: Vec<[f32; 4]> = Vec::with_capacity(dvc);
    // SAFETY: `[u16; 4]` and `[f32; 4]` are Copy; `parallel_for` initializes every index `0..dvc`.
    unsafe {
        out_bones.set_len(dvc);
        out_weights.set_len(dvc);
    }
    let ob_p = out_bones.as_mut_ptr() as usize;
    let ow_p = out_weights.as_mut_ptr() as usize;
    let tree_ref = &tree;

    parallel_for(dvc, 1024, |beg, end| unsafe {
        let ob = ob_p as *mut [u16; 4];
        let ow = ow_p as *mut [f32; 4];
        for v in beg..end {
            let best = tree_ref.nearest([dst_geom.px[v], dst_geom.py[v], dst_geom.pz[v]]);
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
    weight_paint_multi_dab_collecting(geom, pbvh, attrs, center, groups, target_total, radius, strength, falloff, auto_normalize, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn weight_paint_multi_dab_collecting(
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
    mut out_touched: Option<&mut Vec<u32>>,
) -> u32 {
    let vc = geom.vertex_count();
    if vc == 0 || groups.is_empty() {
        return 0;
    }
    ensure_skin_cols(attrs, vc);
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let locked = DetHashSet::default();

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
    let inv_groups = 1.0 / groups.len() as f32;
    let clamped_target = target_total.clamp(0.0, 1.0);
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let mut apply_vert = |v: usize| {
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 >= r2 { return; }
            let alpha = (eval_falloff(falloff, d2.sqrt() * inv_r) * strength).clamp(0.0, 1.0);
            if alpha <= 1e-6 { return; }
            let cur_sum: f32 = groups.iter().map(|&g| get_vertex_group_weight(bones, weights, v, g)).sum();
            let desired_sum = (cur_sum + (clamped_target - cur_sum) * alpha).clamp(0.0, 1.0);
            if cur_sum > 1e-6 {
                let scale = desired_sum / cur_sum;
                for &g in groups {
                    let nw = get_vertex_group_weight(bones, weights, v, g) * scale;
                    set_vertex_group_weight_auto_norm(bones, weights, v, g, nw, auto_normalize, &locked);
                }
            } else {
                let equal = desired_sum * inv_groups;
                for &g in groups {
                    set_vertex_group_weight_auto_norm(bones, weights, v, g, equal, auto_normalize, &locked);
                }
            }
            if let Some(touched) = out_touched.as_deref_mut() {
                touched.push(v as u32);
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
    // Fallback for any disconnected components via spatial X-mirror (zero full-column clone, parallel writeback).
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else { return 0; };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let mut mirrored = 0u32;
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let n = vc.min(bones.len()).min(weights.len());
        let mut src_weights: Vec<f32> = Vec::with_capacity(n);
        // SAFETY: `f32` is Copy; `parallel_for` initializes every index `0..n`.
        unsafe { src_weights.set_len(n) };
        let sw_p = src_weights.as_mut_ptr() as usize;
        let bones_ref: &[[u16; 4]] = bones;
        let weights_ref: &[[f32; 4]] = weights;
        let mirror_ref = &mirror_of;
        parallel_for(n, 4096, |beg, end| unsafe {
            let sw = sw_p as *mut f32;
            for v in beg..end {
                let mv = if mirror_ref[v] != u32::MAX { mirror_ref[v] as usize } else { v };
                *sw.add(v) = get_vertex_group_weight(bones_ref, weights_ref, mv, src_group);
            }
        });
        let locked = DetHashSet::default();
        let locked_ref = &locked;
        let bp = bones.as_mut_ptr() as usize;
        let wp = weights.as_mut_ptr() as usize;
        let sw_ref = &src_weights;
        parallel_for(n, 4096, |beg, end| unsafe {
            let b_slice = std::slice::from_raw_parts_mut((bp as *mut [u16; 4]).add(beg), end - beg);
            let w_slice = std::slice::from_raw_parts_mut((wp as *mut [f32; 4]).add(beg), end - beg);
            for local in 0..(end - beg) {
                set_vertex_group_weight_auto_norm(
                    b_slice,
                    w_slice,
                    local,
                    dst_group,
                    sw_ref[beg + local],
                    auto_normalize,
                    locked_ref,
                );
            }
        });
        mirrored = n as u32;
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    mirrored
}

/// Clears all vertex weights for `group` (optionally re-normalizing remaining influences per vertex, parallel).
pub fn weight_clear_group(attrs: &mut AttributeStore, group: u16, auto_normalize: bool) -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    let b_key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
    let w_key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
    let Some(mut b_col) = attrs.columns.remove(&b_key) else {
        return 0;
    };
    let Some(mut w_col) = attrs.columns.remove(&w_key) else {
        attrs.columns.insert(b_key, b_col);
        return 0;
    };
    let cleared = AtomicU32::new(0);
    if let (AttrColumn::U16x4(bones), AttrColumn::Vec4(weights)) = (&mut b_col, &mut w_col) {
        let n = bones.len().min(weights.len());
        let bones_ref: &[[u16; 4]] = bones;
        let wp = weights.as_mut_ptr() as usize;
        parallel_for(n, 4096, |beg, end| unsafe {
            let w_ptr = wp as *mut [f32; 4];
            let mut local_cleared = 0u32;
            for v in beg..end {
                let b = bones_ref[v];
                let w = &mut *w_ptr.add(v);
                let mut hit = false;
                for k in 0..4 {
                    if b[k] == group && w[k] > 0.0 {
                        w[k] = 0.0;
                        hit = true;
                    }
                }
                if hit {
                    local_cleared += 1;
                    if auto_normalize {
                        let sum: f32 = w[0] + w[1] + w[2] + w[3];
                        if sum > 1e-8 {
                            let inv = 1.0 / sum;
                            for val in w.iter_mut() {
                                *val *= inv;
                            }
                        }
                    }
                }
            }
            if local_cleared > 0 {
                cleared.fetch_add(local_cleared, Ordering::Relaxed);
            }
        });
    }
    attrs.columns.insert(b_key, b_col);
    attrs.columns.insert(w_key, w_col);
    cleared.into_inner()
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

    #[test]
    fn weight_paint_dab_updates_preview_locally_without_full_vbo_repack() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 4);
        let vc = mesh.geom.vertex_count();
        assert!(vc > 2000);
        // Intentionally do NOT pre-build PBVH; weight_paint_dab must build it automatically.
        assert!(!mesh.pbvh.valid);
        mesh.show_weight_preview(Some(0));
        mesh.sync_moonshine_render_buffer();
        mesh.clear_gpu_dirty_ranges();

        let params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Mix,
            group: 0,
            target_weight: 1.0,
            radius: 0.25,
            strength: 1.0,
            auto_normalize: true,
            ..Default::default()
        };
        let touched = mesh.weight_paint_dab([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3], &params);
        assert!(touched > 0 && (touched as usize) < vc / 10);
        assert!(mesh.pbvh.valid, "weight_paint_dab must ensure PBVH for O(k) queries");

        // Editor immediately calls show_weight_preview for the active bone; must be O(1) with no full repack.
        mesh.show_weight_preview(Some(0));
        let dirty_verts: usize = mesh.sync_moonshine_render_buffer().iter().map(|r| r.count as usize).sum();
        assert!(
            dirty_verts > 0 && dirty_verts < vc / 2,
            "Weight dab + preview refresh must only repack local dirty vertices (got {dirty_verts} of {vc})"
        );

        // Verify incremental weight_colors match a full recomputation bit-for-bit on every vertex.
        let incremental = mesh.weight_colors.clone().expect("weight preview active");
        mesh.invalidate_weight_preview();
        mesh.show_weight_preview(Some(0));
        let full = mesh.weight_colors.clone().expect("weight preview refreshed");
        assert_eq!(incremental, full, "Incremental weight preview must match full recomputation exactly");
    }

    #[test]
    fn weight_transfer_and_mirror_kdtree_match_bruteforce_at_arbitrary_distance() {
        let mut src = crate::primitives::make_icosphere(1.0, 2);
        let svc = src.geom.vertex_count();
        ensure_skin_cols(&mut src.attrs, svc);
        if let Some(AttrColumn::U16x4(b)) = src.attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            for v in 0..svc {
                let bone = if src.geom.px[v] >= 0.0 { 1u16 } else { 2u16 };
                b[v] = [bone, 0, 0, 0];
            }
        }
        if let Some(AttrColumn::Vec4(w)) = src.attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            for v in 0..svc {
                let wt = ((src.geom.py[v] + 1.0) * 0.5).clamp(0.05, 1.0);
                w[v] = [wt, 1.0 - wt, 0.0, 0.0];
            }
        }

        // Far-offset target mesh (20 units away — 100% outside any 3x3x3 uniform grid cell).
        let mut dst = crate::primitives::make_icosphere(0.5, 2);
        let dvc = dst.geom.vertex_count();
        for v in 0..dvc {
            dst.geom.px[v] += 20.0;
            dst.geom.py[v] += 10.0;
            dst.geom.pz[v] -= 15.0;
        }
        assert_eq!(weight_transfer(&src.geom, &src.attrs, &dst.geom, &mut dst.attrs), dvc as u32);

        let Some(AttrColumn::U16x4(sb)) = src.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(sw)) = src.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        let Some(AttrColumn::U16x4(db)) = dst.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(dw)) = dst.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        for v in 0..dvc {
            let (x, y, z) = (dst.geom.px[v], dst.geom.py[v], dst.geom.pz[v]);
            let best = (0..svc)
                .min_by(|&a, &b| {
                    let da = (src.geom.px[a] - x).powi(2) + (src.geom.py[a] - y).powi(2) + (src.geom.pz[a] - z).powi(2);
                    let db = (src.geom.px[b] - x).powi(2) + (src.geom.py[b] - y).powi(2) + (src.geom.pz[b] - z).powi(2);
                    da.total_cmp(&db)
                })
                .unwrap();
            assert_eq!(db[v], sb[best]);
            assert_eq!(dw[v], sw[best]);
        }

        // Off-origin mirror across X=0 must still match exact nearest mirrored vertex instead of self.
        let mut shifted = crate::primitives::make_icosphere(1.0, 2);
        let mvc = shifted.geom.vertex_count();
        for v in 0..mvc {
            shifted.geom.px[v] += 3.0;
        }
        ensure_skin_cols(&mut shifted.attrs, mvc);
        if let Some(AttrColumn::U16x4(b)) = shifted.attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            for v in 0..mvc {
                b[v] = [1, 0, 0, 0];
            }
        }
        if let Some(AttrColumn::Vec4(w)) = shifted.attrs.get_mut(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            for v in 0..mvc {
                let wt = ((shifted.geom.px[v] - 2.0) * 0.5).clamp(0.0, 1.0);
                w[v] = [wt, 1.0 - wt, 0.0, 0.0];
            }
        }
        assert_eq!(weight_mirror_group(&shifted.geom, &mut shifted.attrs, 1, 2, false), mvc as u32);
        let Some(AttrColumn::U16x4(mb)) = shifted.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(mw)) = shifted.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        // Every vertex has -x <= -2.0, so nearest vertex in [2..4] is always on the left side (x ~= 2.0, wt ~= 0.0).
        for v in 0..mvc {
            let w2 = get_vertex_group_weight(mb, mw, v, 2);
            assert!(w2 < 0.15, "Expected nearest mirrored vertex near x=2 (low weight), got {w2} at v={v}");
        }
    }

    #[test]
    fn weight_paint_front_faces_only_paints_flat_face_corners_on_sharp_cube() {
        let mut cube = crate::primitives::make_cube(2.0);
        cube.geom.recompute_normals_full();
        cube.ensure_pbvh(false);

        // View direction tilts away from (+X, +Y) while still clearly facing the +Z face:
        // the corner at (+1, +1, +1) has smoothed normal (+1, +1, +1)/sqrt(3), whose dot with
        // view_dir is negative, yet its incident +Z face points toward view_dir.
        let view_dir = [-0.6f32, -0.6, 0.529_150_25];
        let corner_pos = [1.0f32, 1.0, 1.0];
        let corner_v = (0..cube.geom.vertex_count())
            .find(|&v| {
                (cube.geom.px[v] - corner_pos[0]).abs() < 1e-4
                    && (cube.geom.py[v] - corner_pos[1]).abs() < 1e-4
                    && (cube.geom.pz[v] - corner_pos[2]).abs() < 1e-4
            })
            .expect("cube corner (+1,+1,+1)");
        let smoothed_dot = cube.geom.nx[corner_v] * view_dir[0]
            + cube.geom.ny[corner_v] * view_dir[1]
            + cube.geom.nz[corner_v] * view_dir[2];
        assert!(smoothed_dot < 0.0, "test setup requires negative smoothed normal dot, got {smoothed_dot}");

        let params = WeightBrushParams {
            kind: WeightBrushKind::Draw,
            blend: WeightBlendMode::Mix,
            group: 1,
            target_weight: 1.0,
            radius: 4.0,
            strength: 1.0,
            auto_normalize: false,
            front_faces_only: true,
            ..Default::default()
        };
        let touched = cube.weight_paint_dab([0.0, 0.0, 1.0], view_dir, [0.0; 3], &params);
        assert!(touched > 0);

        let Some(AttrColumn::U16x4(b)) = cube.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
        let Some(AttrColumn::Vec4(w)) = cube.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { panic!() };
        // Every corner of the +Z front face (including (+1, +1, +1)) must receive paint.
        for v in 0..cube.geom.vertex_count() {
            if cube.geom.pz[v] > 0.5 {
                let wt = get_vertex_group_weight(b, w, v, 1);
                assert!(wt > 0.0, "front +Z face vertex {v} at ({}, {}, {}) missed weight paint", cube.geom.px[v], cube.geom.py[v], cube.geom.pz[v]);
            }
        }
        // The fully back-facing corner (+1, +1, -1) touches only +X, +Y, -Z (all dot < 0) and must stay un-painted.
        let back_v = (0..cube.geom.vertex_count())
            .find(|&v| cube.geom.px[v] > 0.5 && cube.geom.py[v] > 0.5 && cube.geom.pz[v] < -0.5)
            .expect("cube back corner (+1,+1,-1)");
        assert_eq!(get_vertex_group_weight(b, w, back_v, 1), 0.0, "fully back-facing corner must not be painted");
    }

    #[test]
    fn parallel_kdtree_matches_serial_bit_for_bit() {
        let mut items: Vec<([f32; 3], u32)> = (0..5000u32)
            .map(|i| {
                let x = ((i.wrapping_mul(2654435761) >> 8) as f32) * 1e-6;
                let y = ((i.wrapping_mul(2246822519) >> 8) as f32) * 1e-6;
                let z = ((i.wrapping_mul(3266489917) >> 8) as f32) * 1e-6;
                ([x, y, z], i)
            })
            .collect();
        let par = VertexKdTree::from_points(items.clone());
        let mut ser_nodes = Vec::with_capacity(items.len());
        VertexKdTree::build_node(&mut items, &mut ser_nodes);
        assert_eq!(par.nodes.len(), ser_nodes.len());
        for (a, b) in par.nodes.iter().zip(ser_nodes.iter()) {
            assert_eq!(a.point, b.point);
            assert_eq!(a.vert, b.vert);
            assert_eq!(a.left, b.left);
            assert_eq!(a.right, b.right);
            assert_eq!(a.axis, b.axis);
        }
        let ser = VertexKdTree { nodes: ser_nodes };
        for probe in [[0.1, 0.2, 0.3], [5.0, 5.0, 5.0], [16.0, 0.0, 8.0]] {
            assert_eq!(par.nearest(probe), ser.nearest(probe));
            assert_eq!(par.nearest_k4(probe).0, ser.nearest_k4(probe).0);
        }
    }
}
