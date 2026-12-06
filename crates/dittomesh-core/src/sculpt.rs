//! Multi-threaded Zig-SIMD Sculpting Engine with X/Y/Z Symmetry, Masking, Grab Snapshots, and O(touched) Undo.

use std::collections::HashMap;

use crate::attr::AttributeStore;
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::geometry::{Aabb, GeometryStore};
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::undo::{LeafPosDelta, LeafScalarDelta, UndoEntry, UndoStack};
use crate::zig_ffi::{
    ZigAabbResult, dm_zig_paint_scalar_range, dm_zig_sample_brush_area, dm_zig_sculpt_draw,
    dm_zig_sculpt_grab, dm_zig_sculpt_inflate, dm_zig_sculpt_pinch_crease, dm_zig_sculpt_plane,
    dm_zig_sculpt_smooth_vert_tris,
};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushKind {
    Draw = 0,
    Clay = 1,
    ClayStrips = 2,
    Inflate = 3,
    Smooth = 4,
    Grab = 5,
    Pinch = 6,
    Crease = 7,
    Flatten = 8,
    Scrape = 9,
    Fill = 10,
    Mask = 11,
    WeightPaint = 12,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FalloffCurve {
    Smooth = 0,
    Sphere = 1,
    Root = 2,
    Sharp = 3,
    Linear = 4,
    Constant = 5,
}

/// Bitmask for mirror symmetry across axes (`SYM_X | SYM_Y | SYM_Z`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SymmetryFlags(pub u32);

impl SymmetryFlags {
    pub const NONE: Self = Self(0);
    pub const X: Self = Self(1 << 0);
    pub const Y: Self = Self(1 << 1);
    pub const Z: Self = Self(1 << 2);
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BrushParams {
    pub kind: BrushKind,
    pub falloff: FalloffCurve,
    pub radius: f32,
    pub strength: f32,
    /// For Crease brush: pinch ratio; for Mask/WeightPaint: target value `[0, 1]`.
    pub secondary: f32,
    /// 0 = normal/add, 1 = subtract/invert.
    pub invert: u32,
    pub symmetry: SymmetryFlags,
}

impl Default for BrushParams {
    fn default() -> Self {
        Self {
            kind: BrushKind::Draw,
            falloff: FalloffCurve::Smooth,
            radius: 0.25,
            strength: 0.05,
            secondary: 0.5,
            invert: 0,
            symmetry: SymmetryFlags::NONE,
        }
    }
}

/// Active sculpt stroke session: captures per-leaf pre-stroke deltas ONCE for O(touched) undo and Grab stability.
#[derive(Debug, Default)]
pub struct SculptStroke {
    pub active: bool,
    pub kind: Option<BrushKind>,
    pub start_center: [f32; 3],
    pub last_center: [f32; 3],
    /// Original pre-stroke leaf positions (keyed by leaf_index -> used both for Grab and Undo!).
    saved_pos_leaves: HashMap<u32, LeafPosDelta>,
    /// Original pre-stroke mask leaf snapshots.
    saved_mask_leaves: HashMap<u32, LeafScalarDelta>,
    /// Pre-captured leaf IDs for Grab brush (per symmetry pass).
    grab_leaves: Vec<Vec<u32>>,
    /// Reusable scratch buffer for sphere AABB queries (zero per-dab heap alloc).
    query_scratch: Vec<u32>,
}

/// Summary returned from a sculpt dab.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DabResult {
    pub touched_leaves: u32,
    pub modified_vertices: u32,
}

impl SculptStroke {
    pub fn begin(&mut self, kind: BrushKind, start_center: [f32; 3]) {
        self.active = true;
        self.kind = Some(kind);
        self.start_center = start_center;
        self.last_center = start_center;
        self.saved_pos_leaves.clear();
        self.saved_mask_leaves.clear();
        self.grab_leaves.clear();
    }

    /// Commits the stroke's O(touched) delta to the undo stack and resets stroke buffers.
    pub fn end(&mut self, undo: &mut UndoStack) {
        if !self.active {
            return;
        }
        self.active = false;
        if !self.saved_pos_leaves.is_empty() {
            let leaves: Vec<LeafPosDelta> = self.saved_pos_leaves.drain().map(|(_, v)| v).collect();
            undo.push(UndoEntry::SculptPositions {
                label: "Sculpt Stroke",
                leaves,
            });
        } else if !self.saved_mask_leaves.is_empty() {
            let leaves: Vec<LeafScalarDelta> =
                self.saved_mask_leaves.drain().map(|(_, v)| v).collect();
            undo.push(UndoEntry::SculptMask {
                label: "Sculpt Mask",
                leaves,
            });
        }
        self.grab_leaves.clear();
        self.kind = None;
    }

    /// Applies one sculpt dab at `center` (with optional symmetry passes) using Zig 8-wide SIMD
    /// and lock-free multi-threading across touched PBVH leaves.
    pub fn apply_dab(
        &mut self,
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
        center: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
    ) -> DabResult {
        if !pbvh.valid || geom.vertex_count() == 0 || params.radius <= 1e-6 {
            return DabResult::default();
        }
        if !self.active {
            self.begin(params.kind, center);
        }

        let sym_signs = symmetry_combinations(params.symmetry);
        let mut total_leaves = 0u32;
        let mut total_modified = 0u32;
        let mut dirty_ranges: Vec<DirtyRange> = Vec::new();
        let mut dirty_tris: Vec<u32> = Vec::new();

        if !matches!(params.kind, BrushKind::Mask | BrushKind::WeightPaint) {
            geom.ensure_vert_tris();
        }

        for (pass_idx, sign) in sym_signs.iter().copied().enumerate() {
            let c = [center[0] * sign[0], center[1] * sign[1], center[2] * sign[2]];
            let n_hint = [
                normal_hint[0] * sign[0],
                normal_hint[1] * sign[1],
                normal_hint[2] * sign[2],
            ];
            let start_c = [
                self.start_center[0] * sign[0],
                self.start_center[1] * sign[1],
                self.start_center[2] * sign[2],
            ];

            // For Grab, reuse the initial leaf set captured at stroke start so grabbed verts never escape!
            let hit_leaves: Vec<u32> = if params.kind == BrushKind::Grab {
                if self.grab_leaves.len() <= pass_idx {
                    pbvh.query_sphere(start_c, params.radius, &mut self.query_scratch);
                    self.grab_leaves.push(self.query_scratch.clone());
                }
                self.grab_leaves[pass_idx].clone()
            } else {
                pbvh.query_sphere(c, params.radius, &mut self.query_scratch);
                self.query_scratch.clone()
            };

            if hit_leaves.is_empty() {
                continue;
            }
            total_leaves += hit_leaves.len() as u32;

            // Mask / WeightPaint path (scalar attribute painting, no geometry normal recompute needed).
            if matches!(params.kind, BrushKind::Mask | BrushKind::WeightPaint) {
                let n = geom.vertex_count();
                let target_val = if params.invert != 0 {
                    0.0
                } else {
                    params.secondary.clamp(0.0, 1.0).max(if params.kind == BrushKind::Mask { 1.0 } else { 0.0 })
                };
                let mask_slice = attrs.ensure_sculpt_mask(n);
                for &li in &hit_leaves {
                    let leaf = pbvh.leaves[li as usize];
                    let s = leaf.vert_start as usize;
                    let cnt = leaf.vert_count as usize;
                    self.saved_mask_leaves.entry(li).or_insert_with(|| LeafScalarDelta {
                        start: leaf.vert_start,
                        count: leaf.vert_count,
                        values: mask_slice[s..s + cnt].to_vec(),
                    });
                    let m = unsafe {
                        dm_zig_paint_scalar_range(
                            geom.px.as_ptr().add(s),
                            geom.py.as_ptr().add(s),
                            geom.pz.as_ptr().add(s),
                            mask_slice.as_mut_ptr().add(s),
                            cnt,
                            c[0],
                            c[1],
                            c[2],
                            params.radius * params.radius,
                            target_val,
                            params.strength,
                            params.falloff as u32,
                        )
                    };
                    if m > 0 {
                        total_modified += m;
                        dirty.mark_attribute_dirty(
                            DirtyFlags::MASK,
                            Some(DirtyRange::new(leaf.vert_start, leaf.vert_count)),
                        );
                    }
                }
                continue;
            }

            // Capture pre-stroke position snapshot ONCE per touched leaf (O(touched) undo + Grab origin!).
            for &li in &hit_leaves {
                self.saved_pos_leaves.entry(li).or_insert_with(|| {
                    let leaf = pbvh.leaves[li as usize];
                    let s = leaf.vert_start as usize;
                    let cnt = leaf.vert_count as usize;
                    LeafPosDelta {
                        leaf_index: li,
                        start: leaf.vert_start,
                        count: leaf.vert_count,
                        px: geom.px[s..s + cnt].to_vec(),
                        py: geom.py[s..s + cnt].to_vec(),
                        pz: geom.pz[s..s + cnt].to_vec(),
                    }
                });
            }

            // Sample area average position & normal when needed (Draw, Clay, Flatten, Scrape, Fill, Crease).
            let (area_pos, area_norm) = if matches!(
                params.kind,
                BrushKind::Draw
                    | BrushKind::Clay
                    | BrushKind::ClayStrips
                    | BrushKind::Flatten
                    | BrushKind::Scrape
                    | BrushKind::Fill
                    | BrushKind::Crease
            ) {
                sample_area(geom, pbvh, &hit_leaves, c, params.radius, n_hint)
            } else {
                (c, n_hint)
            };

            let signed_strength = if params.invert != 0 {
                -params.strength
            } else {
                params.strength
            };

            let results = dispatch_leaves_parallel(
                geom,
                attrs,
                pbvh,
                &hit_leaves,
                &self.saved_pos_leaves,
                c,
                start_c,
                area_pos,
                area_norm,
                params,
                signed_strength,
            );

            for (idx, res) in results.into_iter().enumerate() {
                let li = hit_leaves[idx];
                let leaf = pbvh.leaves[li as usize];
                if res.modified_count > 0 {
                    total_modified += res.modified_count;
                    // Update leaf AABB (merged with any boundary triangle expansion during next full rebuild).
                    pbvh.set_leaf_aabb(li as usize, Aabb::from_zig(res));
                    dirty_ranges.push(DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(
                        leaf.vert_start,
                        leaf.vert_count,
                        DirtyFlags::POSITIONS
                            .union(DirtyFlags::NORMALS)
                            .union(DirtyFlags::RENDER_PACKED),
                    );
                    dirty_tris.extend_from_slice(pbvh.leaf_tris_slice(li as usize));
                }
            }
        }

        if total_modified > 0 {
            pbvh.refit_hierarchy();
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            geom.recompute_normals_for_ranges(&dirty_ranges, &dirty_tris);
        }

        self.last_center = center;
        DabResult {
            touched_leaves: total_leaves,
            modified_vertices: total_modified,
        }
    }

    /// Interpolates evenly spaced dabs from `last_center` to `target_center` for smooth pointer strokes.
    pub fn stroke_to(
        &mut self,
        geom: &mut GeometryStore,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
        target_center: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
        spacing_ratio: f32,
    ) -> DabResult {
        if !self.active || params.kind == BrushKind::Grab {
            return self.apply_dab(geom, attrs, pbvh, dirty, target_center, normal_hint, params);
        }
        let from = self.last_center;
        let dx = target_center[0] - from[0];
        let dy = target_center[1] - from[1];
        let dz = target_center[2] - from[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let step = (params.radius * spacing_ratio.max(0.05)).max(1e-4);
        let steps = ((dist / step).ceil() as usize).clamp(1, 64);

        let mut agg = DabResult::default();
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let p = [from[0] + dx * t, from[1] + dy * t, from[2] + dz * t];
            let r = self.apply_dab(geom, attrs, pbvh, dirty, p, normal_hint, params);
            agg.touched_leaves += r.touched_leaves;
            agg.modified_vertices += r.modified_vertices;
        }
        agg
    }
}

fn symmetry_combinations(sym: SymmetryFlags) -> Vec<[f32; 3]> {
    let xs: &[f32] = if sym.0 & SymmetryFlags::X.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let ys: &[f32] = if sym.0 & SymmetryFlags::Y.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let zs: &[f32] = if sym.0 & SymmetryFlags::Z.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let mut out = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &x in xs {
        for &y in ys {
            for &z in zs {
                out.push([x, y, z]);
            }
        }
    }
    out
}

fn sample_area(
    geom: &GeometryStore,
    pbvh: &Pbvh,
    hit_leaves: &[u32],
    center: [f32; 3],
    radius: f32,
    fallback_normal: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let r2 = radius * radius;
    let mut spx = 0.0f32;
    let mut spy = 0.0f32;
    let mut spz = 0.0f32;
    let mut snx = 0.0f32;
    let mut sny = 0.0f32;
    let mut snz = 0.0f32;
    let mut sw = 0.0f32;

    for &li in hit_leaves {
        let leaf = pbvh.leaves[li as usize];
        let s = leaf.vert_start as usize;
        let cnt = leaf.vert_count as usize;
        let sample = unsafe {
            dm_zig_sample_brush_area(
                geom.px.as_ptr().add(s),
                geom.py.as_ptr().add(s),
                geom.pz.as_ptr().add(s),
                geom.nx.as_ptr().add(s),
                geom.ny.as_ptr().add(s),
                geom.nz.as_ptr().add(s),
                cnt,
                center[0],
                center[1],
                center[2],
                r2,
            )
        };
        spx += sample.avg_px;
        spy += sample.avg_py;
        spz += sample.avg_pz;
        snx += sample.avg_nx;
        sny += sample.avg_ny;
        snz += sample.avg_nz;
        sw += sample.weight_sum;
    }

    if sw > 1e-12 {
        let pos = [spx / sw, spy / sw, spz / sw];
        let nlen = (snx * snx + sny * sny + snz * snz).sqrt();
        let norm = if nlen > 1e-12 {
            [snx / nlen, sny / nlen, snz / nlen]
        } else {
            fallback_normal
        };
        (pos, norm)
    } else {
        (center, fallback_normal)
    }
}

/// Lock-free parallel leaf dispatcher over disjoint PBVH vertex ranges.
/// Because PBVH leaves partition `[0..vertex_count)` into strictly non-overlapping intervals,
/// parallel workers write to disjoint sub-slices with ZERO locks and ZERO atomics.
#[allow(clippy::too_many_arguments)]
fn dispatch_leaves_parallel(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    pbvh: &Pbvh,
    hit_leaves: &[u32],
    saved_pos: &HashMap<u32, LeafPosDelta>,
    center: [f32; 3],
    start_center: [f32; 3],
    area_pos: [f32; 3],
    area_norm: [f32; 3],
    params: BrushParams,
    signed_strength: f32,
) -> Vec<ZigAabbResult> {
    let r2 = params.radius * params.radius;
    let mask_ptr_addr = attrs
        .sculpt_mask()
        .filter(|m| m.len() == geom.vertex_count())
        .map_or(0usize, |m| m.as_ptr() as usize);

    // Smooth brush reads immutable full positions + vert_tris CSR -> zero separate 1-ring build, 100% lock-free!
    if params.kind == BrushKind::Smooth {
        let src_px = geom.px.as_ptr() as usize;
        let src_py = geom.py.as_ptr() as usize;
        let src_pz = geom.pz.as_ptr() as usize;
        let tri_ptr = geom.tri_indices.as_ptr() as usize;
        let vt_off = geom.adjacency.vert_tri_offsets.as_ptr() as usize;
        let vt_ids = geom.adjacency.vert_tris.as_ptr() as usize;

        let mut slabs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, ZigAabbResult)> = hit_leaves
            .iter()
            .map(|&li| {
                let cnt = pbvh.leaves[li as usize].vert_count as usize;
                (vec![0.0; cnt], vec![0.0; cnt], vec![0.0; cnt], ZigAabbResult::default())
            })
            .collect();

        let slabs_ptr = slabs.as_mut_ptr() as usize;
        parallel_for(hit_leaves.len(), 4, |beg, end| {
            for idx in beg..end {
                let li = hit_leaves[idx];
                let leaf = pbvh.leaves[li as usize];
                let (dx, dy, dz, res) = unsafe { &mut *(slabs_ptr as *mut (Vec<f32>, Vec<f32>, Vec<f32>, ZigAabbResult)).add(idx) };
                *res = unsafe {
                    dm_zig_sculpt_smooth_vert_tris(
                        src_px as *const f32,
                        src_py as *const f32,
                        src_pz as *const f32,
                        dx.as_mut_ptr(),
                        dy.as_mut_ptr(),
                        dz.as_mut_ptr(),
                        mask_ptr_addr as *const f32,
                        tri_ptr as *const u32,
                        vt_off as *const u32,
                        vt_ids as *const u32,
                        leaf.vert_start as usize,
                        leaf.vert_count as usize,
                        center[0],
                        center[1],
                        center[2],
                        r2,
                        params.strength,
                        params.falloff as u32,
                    )
                };
            }
        });

        let mut results = Vec::with_capacity(hit_leaves.len());
        for (idx, &li) in hit_leaves.iter().enumerate() {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let cnt = leaf.vert_count as usize;
            let (dx, dy, dz, res) = &slabs[idx];
            if res.modified_count > 0 {
                geom.px[s..s + cnt].copy_from_slice(dx);
                geom.py[s..s + cnt].copy_from_slice(dy);
                geom.pz[s..s + cnt].copy_from_slice(dz);
            }
            results.push(*res);
        }
        return results;
    }

    // All in-place SIMD brushes write to strictly disjoint leaf ranges -> zero intermediate buffers!
    let px_base = geom.px.as_mut_ptr() as usize;
    let py_base = geom.py.as_mut_ptr() as usize;
    let pz_base = geom.pz.as_mut_ptr() as usize;
    let nx_base = geom.nx.as_ptr() as usize;
    let ny_base = geom.ny.as_ptr() as usize;
    let nz_base = geom.nz.as_ptr() as usize;

    let run_leaf = |li: u32| -> ZigAabbResult {
        let leaf = pbvh.leaves[li as usize];
        let s = leaf.vert_start as usize;
        let cnt = leaf.vert_count as usize;
        unsafe {
            let px = (px_base as *mut f32).add(s);
            let py = (py_base as *mut f32).add(s);
            let pz = (pz_base as *mut f32).add(s);
            let mask = if mask_ptr_addr != 0 {
                (mask_ptr_addr as *const f32).add(s)
            } else {
                std::ptr::null()
            };
            match params.kind {
                BrushKind::Draw => dm_zig_sculpt_draw(
                    px,
                    py,
                    pz,
                    mask,
                    cnt,
                    center[0],
                    center[1],
                    center[2],
                    area_norm[0],
                    area_norm[1],
                    area_norm[2],
                    r2,
                    signed_strength,
                    params.falloff as u32,
                ),
                BrushKind::Inflate => dm_zig_sculpt_inflate(
                    px,
                    py,
                    pz,
                    (nx_base as *const f32).add(s),
                    (ny_base as *const f32).add(s),
                    (nz_base as *const f32).add(s),
                    mask,
                    cnt,
                    center[0],
                    center[1],
                    center[2],
                    r2,
                    signed_strength,
                    params.falloff as u32,
                ),
                BrushKind::Clay | BrushKind::ClayStrips => {
                    let offset = signed_strength * params.radius * 0.25;
                    let plane_p = [
                        area_pos[0] + area_norm[0] * offset,
                        area_pos[1] + area_norm[1] * offset,
                        area_pos[2] + area_norm[2] * offset,
                    ];
                    dm_zig_sculpt_plane(
                        px,
                        py,
                        pz,
                        mask,
                        cnt,
                        center[0],
                        center[1],
                        center[2],
                        plane_p[0],
                        plane_p[1],
                        plane_p[2],
                        area_norm[0],
                        area_norm[1],
                        area_norm[2],
                        r2,
                        params.strength.abs().min(1.0),
                        params.falloff as u32,
                        3,
                    )
                }
                BrushKind::Flatten | BrushKind::Scrape | BrushKind::Fill => {
                    let mode = match params.kind {
                        BrushKind::Scrape => 1,
                        BrushKind::Fill => 2,
                        _ => 0,
                    };
                    dm_zig_sculpt_plane(
                        px,
                        py,
                        pz,
                        mask,
                        cnt,
                        center[0],
                        center[1],
                        center[2],
                        area_pos[0],
                        area_pos[1],
                        area_pos[2],
                        area_norm[0],
                        area_norm[1],
                        area_norm[2],
                        r2,
                        params.strength.abs().min(1.0),
                        params.falloff as u32,
                        mode,
                    )
                }
                BrushKind::Grab => {
                    let orig = &saved_pos[&li];
                    dm_zig_sculpt_grab(
                        px,
                        py,
                        pz,
                        orig.px.as_ptr(),
                        orig.py.as_ptr(),
                        orig.pz.as_ptr(),
                        mask,
                        cnt,
                        start_center[0],
                        start_center[1],
                        start_center[2],
                        center[0] - start_center[0],
                        center[1] - start_center[1],
                        center[2] - start_center[2],
                        r2,
                        params.strength.abs().min(1.0),
                        params.falloff as u32,
                    )
                }
                BrushKind::Pinch => dm_zig_sculpt_pinch_crease(
                    px,
                    py,
                    pz,
                    mask,
                    cnt,
                    center[0],
                    center[1],
                    center[2],
                    0.0,
                    0.0,
                    0.0,
                    r2,
                    signed_strength,
                    0.0,
                    params.falloff as u32,
                ),
                BrushKind::Crease => dm_zig_sculpt_pinch_crease(
                    px,
                    py,
                    pz,
                    mask,
                    cnt,
                    center[0],
                    center[1],
                    center[2],
                    area_norm[0],
                    area_norm[1],
                    area_norm[2],
                    r2,
                    params.secondary * params.strength.abs(),
                    -signed_strength,
                    params.falloff as u32,
                ),
                BrushKind::Smooth | BrushKind::Mask | BrushKind::WeightPaint => unreachable!(),
            }
        }
    };

    let mut results = vec![ZigAabbResult::default(); hit_leaves.len()];
    let res_ptr = results.as_mut_ptr() as usize;
    parallel_for(hit_leaves.len(), 8, |beg, end| {
        for idx in beg..end {
            let r = run_leaf(hit_leaves[idx]);
            unsafe { *(res_ptr as *mut ZigAabbResult).add(idx) = r };
        }
    });
    results
}
