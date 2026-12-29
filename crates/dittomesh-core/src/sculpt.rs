//! Multi-threaded Zig-SIMD Sculpting Engine with X/Y/Z Symmetry, Masking, Grab Snapshots, and O(touched) Undo.

use std::f32::consts::TAU;

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::det_hash::DetHashMap;
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::geometry::{Aabb, GeometryStore};
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::undo::{LeafPosDelta, LeafScalarDelta, UndoEntry, UndoStack};
use crate::zig_ffi::{
    ZigAabbResult, dm_zig_paint_scalar_range, dm_zig_sample_brush_area, dm_zig_sculpt_draw,
    dm_zig_compute_aabb_range, dm_zig_sculpt_draw_textured, dm_zig_sculpt_elastic, dm_zig_sculpt_grab,
    dm_zig_sculpt_inflate, dm_zig_sculpt_layer, dm_zig_sculpt_pinch_crease, dm_zig_sculpt_plane, dm_zig_sculpt_slide_relax,
    dm_zig_sculpt_smooth_vert_tris, dm_zig_sculpt_twist,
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
    Elastic = 13,
    SnakeHook = 14,
    Twist = 15,
    SlideRelax = 16,
    FaceSet = 17,
    DrawSharp = 18,
    Layer = 19,
    Thumb = 20,
    Nudge = 21,
    Blob = 22,
    Pose = 23,
    Boundary = 24,
    Cloth = 25,
    VertexPaint = 26,
    PaintSmear = 27,
    MultiPlaneScrape = 28,
    SceneProject = 29,
    /// Only merges edges, until they are longer than `secondary`.
    Simplify = 30,
    /// Merges and splits edges until they are about as long as `secondary`.
    Remesh = 31,
}

impl BrushKind {
    /// Whether the brush drags what lies under the start of the stroke. Its center follows the pointer
    /// and is often off the surface.
    pub fn drags(self) -> bool {
        self.moves_from_start() || matches!(self, Self::SnakeHook | Self::Thumb | Self::Nudge)
    }

    /// Whether each dab makes the shape anew from how the stroke found it.
    fn moves_from_start(self) -> bool {
        matches!(self, Self::Grab | Self::Elastic | Self::Pose)
    }
}

/// Optional 2D grayscale alpha stencil texture (`width * height` floats in `[0, 1]`) for stamp sculpting.
#[derive(Debug, Clone)]
pub struct BrushAlpha {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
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
    /// For Crease: pinch ratio; Mask/WeightPaint: target `[0,1]`; Elastic: Poisson ratio `~0.4`; FaceSet: face set ID.
    pub secondary: f32,
    /// 0 = normal/add, 1 = subtract/invert.
    pub invert: u32,
    pub symmetry: SymmetryFlags,
    /// Optional N-fold radial symmetry counts around `[X, Y, Z]` (0 or 1 = off).
    pub radial_symmetry: [u32; 3],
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
            radial_symmetry: [1, 1, 1],
        }
    }
}

/// Active sculpt stroke session: captures per-leaf pre-stroke deltas ONCE for O(touched) undo and Grab/Elastic stability.
#[derive(Debug, Default)]
pub struct SculptStroke {
    pub active: bool,
    pub kind: Option<BrushKind>,
    pub start_center: [f32; 3],
    pub last_center: [f32; 3],
    /// Optional 2D brush alpha stencil applied during `Draw` strokes.
    pub alpha_stencil: Option<BrushAlpha>,
    /// World/local symmetry origin around which planar mirroring and radial rotations operate.
    pub sym_origin: [f32; 3],
    /// Brush falloff hardness `[0, 1]` packed into Zig SIMD `evalFalloff` (`0` = soft taper, `1` = hard plateau).
    pub falloff_hardness: f32,
    /// Active Sculpt Auto-Masking bitmask (`AutoMaskFlags`: Topology, Front Faces, Face Sets, Boundary, Cavity).
    pub auto_mask_flags: crate::sculpt_filters::AutoMaskFlags,
    /// Original pre-stroke leaf positions (keyed by leaf_index -> used both for Grab/Elastic and Undo!).
    saved_pos_leaves: DetHashMap<u32, LeafPosDelta>,
    /// Original pre-stroke mask leaf snapshots.
    saved_mask_leaves: DetHashMap<u32, LeafScalarDelta>,
    /// Where a dragging brush took hold, for each symmetry pass.
    holds: Vec<Hold>,
    /// Reusable scratch buffer for sphere AABB queries (zero per-dab heap alloc).
    query_scratch: Vec<u32>,
    /// Reusable scratch buffers for O(k) per-dab dirty tracking, PBVH refit, and Smooth/SlideRelax slabs.
    dirty_ranges_scratch: Vec<DirtyRange>,
    dirty_boundary_scratch: Vec<u32>,
    touched_leaves_scratch: Vec<u32>,
    results_scratch: Vec<ZigAabbResult>,
    smooth_scratch_x: Vec<f32>,
    smooth_scratch_y: Vec<f32>,
    smooth_scratch_z: Vec<f32>,
    smooth_offsets_scratch: Vec<usize>,
    /// True once Dyntopo modified topology during this stroke (pre-stroke FullSnapshot is already on UndoStack).
    pub dyntopo_snapshot_pushed: bool,
    /// How many entries the undo stack held right after that snapshot went onto it.
    pub dyntopo_snapshot_at: usize,
    /// Whether the mesh's copy for dynamic topology undo equalled the mesh when the stroke began.
    pub shadow_matches: bool,
}

/// Where a dragging brush took hold of the surface in one symmetry pass.
#[derive(Debug, Default)]
struct Hold {
    start: [f32; 3],
    normal: [f32; 3],
    /// The leaves that a brush which moves from the start has reached so far, and its largest reach.
    leaves: Vec<u32>,
    reach: f32,
    /// See [`least_radius`].
    least: f32,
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
        self.holds.clear();
        self.dyntopo_snapshot_pushed = false;
        self.dyntopo_snapshot_at = 0;
        self.shadow_matches = false;
    }

    /// Clears per-leaf stroke snapshots when topology changes mid-stroke (e.g. Dyntopo refine)
    /// so stale vertex indices can never be applied during undo or subsequent Grab/Elastic dabs.
    pub fn on_topology_changed(&mut self) {
        self.saved_pos_leaves.clear();
        self.saved_mask_leaves.clear();
        for hold in &mut self.holds {
            hold.leaves.clear();
            hold.reach = 0.0;
        }
    }

    /// Restores pre-stroke vertex positions into a cloned `GeometryStore` before pushing a lazy
    /// mid-stroke Dyntopo `FullSnapshot` so Ctrl+Z still reverts to exact stroke start. The normals
    /// are worked out again from them.
    pub fn restore_saved_pos_leaves_into(&self, geom: &mut GeometryStore) {
        let vc = geom.vertex_count();
        let mut ranges = Vec::with_capacity(self.saved_pos_leaves.len());
        for delta in self.saved_pos_leaves.values() {
            let s = delta.start as usize;
            let e = s + delta.count as usize;
            if e <= vc && delta.px.len() == delta.count as usize {
                geom.px[s..e].copy_from_slice(&delta.px);
                geom.py[s..e].copy_from_slice(&delta.py);
                geom.pz[s..e].copy_from_slice(&delta.pz);
                ranges.push(DirtyRange::new(delta.start, delta.count));
            }
        }
        DirtyTracker::coalesce_ranges(&mut ranges);
        geom.recompute_normals_for_ranges_with_boundary(&ranges, None);
    }

    /// Notes where the vertices of `leaves` are, unless the stroke has noted them already.
    fn save_positions(&mut self, geom: &GeometryStore, pbvh: &Pbvh, leaves: &[u32]) {
        for &li in leaves {
            let leaf = pbvh.leaves[li as usize];
            let s = leaf.vert_start as usize;
            let cnt = leaf.vert_count as usize;
            if s + cnt > geom.vertex_count() {
                continue;
            }
            let stale = self.saved_pos_leaves.get(&li).is_none_or(|d| {
                d.start != leaf.vert_start
                    || d.count != leaf.vert_count
                    || d.px.len() != cnt
                    || d.py.len() != cnt
                    || d.pz.len() != cnt
            });
            if stale {
                self.saved_pos_leaves.insert(
                    li,
                    LeafPosDelta {
                        leaf_index: li,
                        start: leaf.vert_start,
                        count: leaf.vert_count,
                        px: geom.px[s..s + cnt].to_vec(),
                        py: geom.py[s..s + cnt].to_vec(),
                        pz: geom.pz[s..s + cnt].to_vec(),
                    },
                );
            }
        }
    }

    /// Notes where the vertices are that something other than a dab is about to move in a sphere.
    pub(crate) fn save_sphere(&mut self, geom: &GeometryStore, pbvh: &Pbvh, center: [f32; 3], radius: f32) {
        if self.active && !self.dyntopo_snapshot_pushed && pbvh.is_consistent_with(geom) {
            let mut leaves = Vec::new();
            pbvh.query_sphere(center, radius, &mut leaves);
            self.save_positions(geom, pbvh, &leaves);
        }
    }

    /// Commits the stroke's O(touched) delta to the undo stack and resets stroke buffers.
    pub fn end(&mut self, undo: &mut UndoStack) {
        if !self.active {
            return;
        }
        self.active = false;
        if !self.dyntopo_snapshot_pushed {
            // A stroke whose brush changed on the way can have both.
            if !self.saved_mask_leaves.is_empty() {
                let leaves: Vec<LeafScalarDelta> =
                    self.saved_mask_leaves.drain().map(|(_, v)| v).collect();
                undo.push(UndoEntry::SculptMask {
                    label: "Sculpt Mask",
                    leaves,
                });
            }
            if !self.saved_pos_leaves.is_empty() {
                let leaves: Vec<LeafPosDelta> = self.saved_pos_leaves.drain().map(|(_, v)| v).collect();
                undo.push(UndoEntry::SculptPositions {
                    label: "Sculpt Stroke",
                    leaves,
                });
            }
        } else {
            self.saved_pos_leaves.clear();
            self.saved_mask_leaves.clear();
        }
        self.holds.clear();
        self.kind = None;
        self.dyntopo_snapshot_pushed = false;
        self.dyntopo_snapshot_at = 0;
        self.shadow_matches = false;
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
        let vc = geom.vertex_count();
        if !pbvh.is_consistent_with(geom)
            || vc == 0
            || !params.radius.is_finite()
            || params.radius <= 1e-6
            || !params.strength.is_finite()
            || !params.secondary.is_finite()
            || !center.iter().all(|v| v.is_finite())
            || !normal_hint.iter().all(|v| v.is_finite())
        {
            return DabResult::default();
        }
        if !self.active || !self.start_center.iter().all(|v| v.is_finite()) {
            self.begin(params.kind, center);
        }

        let sym_transforms = symmetry_transforms(params.symmetry, params.radial_symmetry);
        let mut total_leaves = 0u32;
        let mut total_modified = 0u32;
        let mut dirty_ranges = std::mem::take(&mut self.dirty_ranges_scratch);
        dirty_ranges.clear();
        let mut dirty_boundary_verts = std::mem::take(&mut self.dirty_boundary_scratch);
        dirty_boundary_verts.clear();
        let mut touched_leaves = std::mem::take(&mut self.touched_leaves_scratch);
        touched_leaves.clear();
        let mut results_buf = std::mem::take(&mut self.results_scratch);
        let mut smooth_x = std::mem::take(&mut self.smooth_scratch_x);
        let mut smooth_y = std::mem::take(&mut self.smooth_scratch_y);
        let mut smooth_z = std::mem::take(&mut self.smooth_scratch_z);
        let mut smooth_offsets = std::mem::take(&mut self.smooth_offsets_scratch);

        // The front faces are told by the normals alone. Dynamic topology puts the table out of date with
        // every step, so a stroke that can do without it must not build it.
        if matches!(params.kind, BrushKind::Smooth | BrushKind::SlideRelax) || self.auto_mask_flags.need_neighbors() {
            geom.ensure_vert_tris();
        }

        // True Simultaneous Symmetry: when multiple symmetry transforms are active, every pass reads the
        // EXACT SAME pre-dab vertex positions and accumulates symmetric deltas (averaged where overlapping),
        // rather than mutating one side in place before evaluating the other side!
        let simultaneous_sym = sym_transforms.len() > 1
            && !matches!(
                params.kind,
                BrushKind::VertexPaint
                    | BrushKind::PaintSmear
                    | BrushKind::Cloth
                    | BrushKind::MultiPlaneScrape
                    | BrushKind::SceneProject
                    | BrushKind::Simplify
                    | BrushKind::Remesh
                    | BrushKind::FaceSet
                    | BrushKind::Mask
                    | BrushKind::WeightPaint
            );
        let mut sym_leaves: DetHashMap<u32, SymLeaf> = DetHashMap::default();
        let mut sym_touched_leaves: Vec<u32> = Vec::new();
        let mut stamp_normal: Option<[f32; 3]> = None;

        let live_aabb = pbvh.root_aabb().unwrap_or(geom.aabb);
        let mesh_ext = live_aabb.extent();
        let mesh_diag = (mesh_ext[0] * mesh_ext[0] + mesh_ext[1] * mesh_ext[1] + mesh_ext[2] * mesh_ext[2])
            .sqrt()
            .max(1e-3);
        let hardness = if self.falloff_hardness.is_finite() {
            self.falloff_hardness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let falloff_code = (params.falloff as u32) | (((hardness * 255.0).round() as u32) << 8);
        let sym_o = if self.sym_origin.iter().all(|v| v.is_finite()) {
            self.sym_origin
        } else {
            [0.0; 3]
        };
        let leaf_total = pbvh.leaf_count();

        for (pass_idx, xform) in sym_transforms.iter().copied().enumerate() {
            let xform_pt = |p: [f32; 3]| -> [f32; 3] {
                let rel = [p[0] - sym_o[0], p[1] - sym_o[1], p[2] - sym_o[2]];
                let r = apply_sym(xform, rel);
                [r[0] + sym_o[0], r[1] + sym_o[1], r[2] + sym_o[2]]
            };
            let c_raw = xform_pt(center);
            let n_raw = apply_sym(xform, normal_hint);
            let mut hit_leaves_buf = std::mem::take(&mut self.query_scratch);
            let (c, start_c, last_c, n_hint, pose_normal) = if params.kind.drags() {
                if self.holds.len() <= pass_idx {
                    let start_raw = xform_pt(self.start_center);
                    let (start, normal) = if pass_idx > 0 {
                        project_symmetry_point_pbvh(geom, pbvh, start_raw, n_raw, mesh_diag, params.radius)
                    } else {
                        (start_raw, n_raw)
                    };
                    let normal = if params.kind == BrushKind::Pose {
                        pbvh.query_sphere(start, params.radius, &mut hit_leaves_buf);
                        safe_unit_normal(sample_area(geom, pbvh, &hit_leaves_buf, start, params.radius, normal).1, normal)
                    } else {
                        normal
                    };
                    let least = least_radius(geom, pbvh, start_raw, n_raw, mesh_diag, params.radius);
                    self.holds.push(Hold { start, normal, least, ..Hold::default() });
                }
                // Only the start lies on the surface. What the pointer moved since is carried over as it is.
                let hold = &self.holds[pass_idx];
                let from_start = |p: [f32; 3]| {
                    let moved = apply_sym(xform, [0, 1, 2].map(|k| p[k] - self.start_center[k]));
                    [0, 1, 2].map(|k| hold.start[k] + moved[k])
                };
                (from_start(center), hold.start, from_start(self.last_center), n_raw, hold.normal)
            } else {
                let project = |p: [f32; 3]| {
                    if pass_idx > 0 {
                        project_symmetry_point_pbvh(geom, pbvh, p, n_raw, mesh_diag, params.radius)
                    } else {
                        (p, n_raw)
                    }
                };
                let (c, n_hint) = project(c_raw);
                // Only a scrape asks where the dab before this one was.
                let last_c = if params.kind == BrushKind::MultiPlaneScrape { project(xform_pt(self.last_center)).0 } else { c };
                (c, c, last_c, n_hint, n_hint)
            };

            let asked_radius = params.radius;
            let least = if params.kind.drags() { self.holds[pass_idx].least } else { least_radius(geom, pbvh, c, n_hint, mesh_diag, asked_radius) };
            let params = BrushParams { radius: asked_radius.max(least), ..params };
            if params.kind.moves_from_start() {
                let (around, reach) = match params.kind {
                    BrushKind::Elastic => (start_c, params.radius * 2.5),
                    BrushKind::Pose => (pose_pivot(start_c, pose_normal, params.radius), params.radius * 1.5),
                    _ => (start_c, params.radius),
                };
                let hold = &mut self.holds[pass_idx];
                if hold.leaves.iter().any(|&li| li as usize >= leaf_total) {
                    (hold.leaves, hold.reach) = (Vec::new(), 0.0);
                }
                // With pen pressure the brush can grow while it drags. Leaves it has let go of stay in
                // the list, because what it moved in them goes back.
                if reach > hold.reach {
                    pbvh.query_sphere(around, reach, &mut hit_leaves_buf);
                    hit_leaves_buf.retain(|li| !hold.leaves.contains(li));
                    hold.leaves.append(&mut hit_leaves_buf);
                    hold.reach = reach;
                }
                hit_leaves_buf.clear();
                hit_leaves_buf.extend_from_slice(&hold.leaves);
            } else {
                pbvh.query_sphere(c, params.radius, &mut hit_leaves_buf);
            }
            hit_leaves_buf.retain(|&li| {
                let lu = li as usize;
                if lu >= leaf_total {
                    return false;
                }
                let leaf = pbvh.leaves[lu];
                (leaf.vert_start as usize).saturating_add(leaf.vert_count as usize) <= vc
            });
            let hit_leaves: &[u32] = &hit_leaves_buf;

            if hit_leaves.is_empty() {
                self.query_scratch = hit_leaves_buf;
                continue;
            }
            total_leaves += hit_leaves.len() as u32;

            let effective_auto_mask: Option<Vec<Vec<f32>>> = if self.auto_mask_flags.0 != 0
                && !matches!(params.kind, BrushKind::Mask | BrushKind::FaceSet)
            {
                let flags = self.auto_mask_flags;
                let seed_vert = flags.need_seed().then(|| closest_vertex_in_leaves(geom, pbvh, hit_leaves, start_c)).flatten();
                let active_face_set = seed_vert
                    .filter(|_| flags.0 & crate::sculpt_filters::AutoMaskFlags::FACE_SETS.0 != 0)
                    .map(|sv| seed_vertex_face_set(geom, attrs, sv))
                    .unwrap_or(0);
                crate::sculpt_filters::compute_auto_mask_for_leaves(
                    geom,
                    attrs,
                    pbvh,
                    hit_leaves,
                    self.auto_mask_flags,
                    seed_vert,
                    n_hint,
                    active_face_set,
                )
            } else {
                None
            };

            // VertexPaint & PaintSmear brushes: paint or smear RGBA `COLOR0` layer directly on PBVH leaves!
            if matches!(params.kind, BrushKind::VertexPaint | BrushKind::PaintSmear) {
                let prev_len = attrs
                    .get(AttrDomain::Vertex, semantic::COLOR0)
                    .map_or(0, |c| c.len());
                if prev_len != vc {
                    if let AttrColumn::Vec4(col) =
                        attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc)
                    {
                        if prev_len < vc {
                            col[prev_len..vc].fill([1.0, 1.0, 1.0, 1.0]);
                        }
                    }
                }
                let r2 = params.radius * params.radius;
                let inv_r2 = 1.0 / r2.max(1e-12);
                let paint_rgb = [
                    params.secondary.clamp(0.0, 1.0),
                    (1.0 - params.secondary).clamp(0.0, 1.0),
                    0.5,
                    1.0,
                ];
                let str_c = params.strength.clamp(0.0, 1.0);
                if params.kind == BrushKind::PaintSmear {
                    geom.ensure_adjacency();
                }
                let leaf_masks_vp: Option<Vec<Vec<f32>>> = effective_auto_mask.or_else(|| {
                    attrs.active_sculpt_mask().filter(|m| m.len() == vc).map(|m| {
                        hit_leaves
                            .iter()
                            .map(|&li| {
                                let leaf = pbvh.leaves[li as usize];
                                let s = leaf.vert_start as usize;
                                m[s..s + leaf.vert_count as usize].to_vec()
                            })
                            .collect()
                    })
                });
                if let Some(AttrColumn::Vec4(cols)) = attrs.get_mut(AttrDomain::Vertex, semantic::COLOR0)
                    && cols.len() >= vc
                {
                    for (l_idx, &li) in hit_leaves.iter().enumerate() {
                        let leaf = pbvh.leaves[li as usize];
                        let s = leaf.vert_start as usize;
                        let cnt = leaf.vert_count as usize;
                        let lmask = leaf_masks_vp.as_ref().and_then(|lm| lm.get(l_idx)).map(Vec::as_slice);
                        let mut leaf_mod = 0u32;
                        for k in 0..cnt {
                            let v = s + k;
                            let dx = geom.px[v] - c[0];
                            let dy = geom.py[v] - c[1];
                            let dz = geom.pz[v] - c[2];
                            let t_sq = (dx * dx + dy * dy + dz * dz) * inv_r2;
                            if t_sq >= 1.0 { continue; }
                            let t = t_sq.sqrt();
                            let f = (1.0 - t) * (1.0 - t) * (1.0 + 2.0 * t);
                            let mf = lmask.and_then(|m| m.get(k)).map_or(1.0, |&mv| (1.0 - mv).max(0.0));
                            let alpha = f * mf * str_c;
                            if alpha <= 0.0 { continue; }
                            if params.kind == BrushKind::VertexPaint {
                                for ch in 0..4 {
                                    cols[v][ch] += (paint_rgb[ch] - cols[v][ch]) * alpha;
                                }
                            } else {
                                let nbs = geom.adjacency.neighbors_of(v as u32);
                                if !nbs.is_empty() {
                                    let mut avg = [0.0f32; 4];
                                    let mut valid_nbs = 0u32;
                                    for &nb in nbs {
                                        let nbu = nb as usize;
                                        if nbu < cols.len() {
                                            for ch in 0..4 { avg[ch] += cols[nbu][ch]; }
                                            valid_nbs += 1;
                                        }
                                    }
                                    if valid_nbs > 0 {
                                        let inv = 1.0 / valid_nbs as f32;
                                        for ch in 0..4 { cols[v][ch] += (avg[ch] * inv - cols[v][ch]) * alpha; }
                                    }
                                }
                            }
                            leaf_mod += 1;
                        }
                        if leaf_mod > 0 {
                            total_modified += leaf_mod;
                            dirty.mark_attribute_dirty(
                                DirtyFlags::COLORS_PAINT.union(DirtyFlags::RENDER_PACKED),
                                Some(DirtyRange::new(leaf.vert_start, leaf.vert_count)),
                            );
                        }
                    }
                }
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            // Localized Cloth Brush: runs XPBD cloth solver strictly inside brush sphere!
            if params.kind == BrushKind::Cloth {
                let m = crate::sculpt_filters::cloth_sim_step(
                    geom,
                    attrs,
                    pbvh,
                    dirty,
                    None,
                    crate::sculpt_filters::ClothForceKind::Inflate,
                    c,
                    n_hint,
                    params.radius,
                    params.strength,
                    3,
                    effective_auto_mask.as_deref().map(|masks| LeafMasks { leaves: hit_leaves, masks }),
                );
                total_modified += m;
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            if params.kind == BrushKind::MultiPlaneScrape {
                let sdir = [c[0] - last_c[0], c[1] - last_c[1], c[2] - last_c[2]];
                let angle = (params.secondary.clamp(0.1, 2.8)).max(0.7);
                let r = crate::sculpt_b5::sculpt_multi_plane_scrape_dab(
                    geom, attrs, pbvh, dirty, c, n_hint, sdir, angle, params,
                    effective_auto_mask.as_deref().map(|masks| LeafMasks { leaves: hit_leaves, masks }),
                );
                total_modified += r.modified_vertices;
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            if matches!(params.kind, BrushKind::SceneProject | BrushKind::Simplify | BrushKind::Remesh) {
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            // The Face Set brush gives the faces under it the group `params.secondary`, or takes them out of
            // theirs when inverted.
            if params.kind == BrushKind::FaceSet {
                let group = if params.invert != 0 { 0 } else { params.secondary.max(1.0) as i32 };
                total_modified += crate::face_sets::paint(geom, attrs, pbvh, hit_leaves, c, params.radius, group);
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            // Mask / WeightPaint path (scalar attribute painting, no geometry normal recompute needed).
            if matches!(params.kind, BrushKind::Mask | BrushKind::WeightPaint) {
                let n = geom.vertex_count();
                let target_val = if params.invert != 0 {
                    0.0
                } else {
                    params.secondary.clamp(0.0, 1.0).max(if params.kind == BrushKind::Mask { 1.0 } else { 0.0 })
                };
                if params.kind == BrushKind::Mask && !attrs.is_mask_enabled() {
                    // What was masked before shows and counts again, on all of the mesh.
                    attrs.set_mask_enabled(true);
                    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
                }
                let mask_slice = attrs.ensure_sculpt_mask(n);
                for &li in hit_leaves {
                    let leaf = pbvh.leaves[li as usize];
                    let s = leaf.vert_start as usize;
                    let cnt = leaf.vert_count as usize;
                    if s + cnt > n || s + cnt > mask_slice.len() {
                        continue;
                    }
                    let stale = self
                        .saved_mask_leaves
                        .get(&li)
                        .is_none_or(|d| d.start != leaf.vert_start || d.count != leaf.vert_count);
                    if stale {
                        self.saved_mask_leaves.insert(
                            li,
                            LeafScalarDelta {
                                start: leaf.vert_start,
                                count: leaf.vert_count,
                                values: mask_slice[s..s + cnt].to_vec(),
                            },
                        );
                    }
                }
                let mut leaf_mods = vec![0u32; hit_leaves.len()];
                let px_addr = geom.px.as_ptr() as usize;
                let py_addr = geom.py.as_ptr() as usize;
                let pz_addr = geom.pz.as_ptr() as usize;
                let mask_addr = mask_slice.as_mut_ptr() as usize;
                let mask_len = mask_slice.len();
                let mods_addr = leaf_mods.as_mut_ptr() as usize;
                let r2 = params.radius * params.radius;
                parallel_for(hit_leaves.len(), 4, |beg, end| unsafe {
                    let px_p = px_addr as *const f32;
                    let py_p = py_addr as *const f32;
                    let pz_p = pz_addr as *const f32;
                    let mp = mask_addr as *mut f32;
                    let out = mods_addr as *mut u32;
                    for idx in beg..end {
                        let leaf = pbvh.leaves[hit_leaves[idx] as usize];
                        let s = leaf.vert_start as usize;
                        let cnt = leaf.vert_count as usize;
                        if s + cnt > n || s + cnt > mask_len {
                            continue;
                        }
                        *out.add(idx) = dm_zig_paint_scalar_range(
                            px_p.add(s),
                            py_p.add(s),
                            pz_p.add(s),
                            mp.add(s),
                            cnt,
                            c[0],
                            c[1],
                            c[2],
                            r2,
                            target_val,
                            params.strength,
                            falloff_code,
                        );
                    }
                });
                for (&li, &m) in hit_leaves.iter().zip(&leaf_mods) {
                    if m > 0 {
                        let leaf = pbvh.leaves[li as usize];
                        total_modified += m;
                        dirty.mark_attribute_dirty(
                            DirtyFlags::MASK,
                            Some(DirtyRange::new(leaf.vert_start, leaf.vert_count)),
                        );
                    }
                }
                self.query_scratch = hit_leaves_buf;
                continue;
            }

            // Capture pre-stroke position snapshot ONCE per touched leaf (O(touched) undo + Grab origin!).
            self.save_positions(geom, pbvh, hit_leaves);

            // Sample area average position & normal when needed.
            let (area_pos, area_norm_raw) = if matches!(
                params.kind,
                BrushKind::Draw
                    | BrushKind::DrawSharp
                    | BrushKind::Layer
                    | BrushKind::Blob
                    | BrushKind::Boundary
                    | BrushKind::Clay
                    | BrushKind::ClayStrips
                    | BrushKind::Flatten
                    | BrushKind::Scrape
                    | BrushKind::Fill
                    | BrushKind::Crease
                    | BrushKind::Twist
            ) {
                sample_area(geom, pbvh, hit_leaves, c, params.radius, n_hint)
            } else {
                (c, n_hint)
            };
            let area_norm = safe_unit_normal(area_norm_raw, n_hint);

            let signed_strength = if params.invert != 0 {
                -params.strength
            } else {
                params.strength
            };
            // Radius-proportional displacement for surface-sculpting brushes (matches Clay's scale).
            let disp_strength = signed_strength * asked_radius * 0.22;

            let from_start = params.kind.moves_from_start();
            if simultaneous_sym {
                for &li in hit_leaves {
                    sym_leaves.entry(li).or_insert_with(|| {
                        sym_touched_leaves.push(li);
                        SymLeaf::of(geom, pbvh, li, self.saved_pos_leaves.get(&li).filter(|_| from_start))
                    });
                }
            }
            let mirrored = determinant(xform) < 0.0;
            // The stamp of every pass is that of the first, mirrored or turned.
            let stamp = *stamp_normal.get_or_insert_with(|| apply_sym(transposed(xform), area_norm));

            dispatch_leaves_parallel(
                geom,
                attrs,
                effective_auto_mask.as_deref(),
                pbvh,
                hit_leaves,
                &self.saved_pos_leaves,
                self.alpha_stencil.as_ref(),
                &Pass {
                    center: c,
                    start_center: start_c,
                    last_center: last_c,
                    area_pos,
                    area_norm,
                    pose_normal,
                    tangent: apply_sym(xform, orthonormal_basis(stamp).0),
                    mirrored,
                },
                params,
                falloff_code,
                signed_strength,
                disp_strength,
                &mut results_buf,
                &mut smooth_x,
                &mut smooth_y,
                &mut smooth_z,
                &mut smooth_offsets,
            );

            if simultaneous_sym {
                for (&res, &li) in results_buf.iter().zip(hit_leaves) {
                    if res.modified_count > 0
                        && let Some(leaf) = sym_leaves.get_mut(&li)
                    {
                        // The next passes read the same surface.
                        leaf.take(geom);
                    }
                }
            } else {
                for (idx, &res) in results_buf.iter().enumerate() {
                    let li = hit_leaves[idx];
                    let leaf = pbvh.leaves[li as usize];
                    if res.modified_count > 0 {
                        total_modified += res.modified_count;
                        // Expand leaf AABB using precomputed O(perimeter) 1-ring boundary vertices!
                        let mut aabb = Aabb::from_zig(res);
                        let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                        for &vi in bnd {
                            let v = vi as usize;
                            if v < vc {
                                aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                            }
                        }
                        dirty_boundary_verts.extend_from_slice(bnd);
                        pbvh.set_leaf_aabb(li as usize, aabb);
                        touched_leaves.push(li);
                        dirty_ranges.push(DirtyRange::new(leaf.vert_start, leaf.vert_count));
                        dirty.mark_vertex_range(
                            leaf.vert_start,
                            leaf.vert_count,
                            DirtyFlags::POSITIONS
                                .union(DirtyFlags::NORMALS)
                                .union(DirtyFlags::RENDER_PACKED),
                        );
                    }
                }
            }
            self.query_scratch = hit_leaves_buf;
        }

        if simultaneous_sym {
            for li in sym_touched_leaves {
                let leaf = pbvh.leaves[li as usize];
                let Some((leaf_mod, mut aabb)) = sym_leaves.get(&li).map(|sums| sums.put(geom)) else { continue };
                if leaf_mod > 0 {
                    total_modified += leaf_mod;
                    let bnd = pbvh.leaf_boundary_verts_slice(li as usize);
                    for &vi in bnd {
                        let v = vi as usize;
                        if v < vc {
                            aabb.expand_point([geom.px[v], geom.py[v], geom.pz[v]]);
                        }
                    }
                    dirty_boundary_verts.extend_from_slice(bnd);
                    pbvh.set_leaf_aabb(li as usize, aabb);
                    touched_leaves.push(li);
                    dirty_ranges.push(DirtyRange::new(leaf.vert_start, leaf.vert_count));
                    dirty.mark_vertex_range(
                        leaf.vert_start,
                        leaf.vert_count,
                        DirtyFlags::POSITIONS
                            .union(DirtyFlags::NORMALS)
                            .union(DirtyFlags::RENDER_PACKED),
                    );
                }
            }
        }

        if total_modified > 0 {
            if !matches!(
                params.kind,
                BrushKind::Mask
                    | BrushKind::WeightPaint
                    | BrushKind::FaceSet
                    | BrushKind::VertexPaint
                    | BrushKind::PaintSmear
            ) && attrs.get_f32(AttrDomain::Mesh, "auto_smooth_cos").is_none()
            {
                if let AttrColumn::F32(col) = attrs.ensure_column(
                    AttrDomain::Mesh,
                    "auto_smooth_cos",
                    AttrType::F32,
                    1,
                ) {
                    if col.is_empty() {
                        col.push(-1.1);
                    } else {
                        col[0] = -1.1;
                    }
                }
                dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
            }
            pbvh.refit_leaves(&touched_leaves);
            DirtyTracker::coalesce_ranges(&mut dirty_ranges);
            let boundary_ranges = if geom.adjacency.vert_tris_valid
                && geom.adjacency.vert_tri_offsets.len() == geom.vertex_count() + 1
            {
                geom.recompute_normals_for_ranges_with_boundary(
                    &dirty_ranges,
                    Some(&dirty_boundary_verts),
                )
            } else {
                geom.recompute_normals_for_pbvh_leaves(
                    pbvh,
                    &touched_leaves,
                    &dirty_ranges,
                    &dirty_boundary_verts,
                )
            };
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
        }

        self.dirty_ranges_scratch = dirty_ranges;
        self.dirty_boundary_scratch = dirty_boundary_verts;
        self.touched_leaves_scratch = touched_leaves;
        self.results_scratch = results_buf;
        self.smooth_scratch_x = smooth_x;
        self.smooth_scratch_y = smooth_y;
        self.smooth_scratch_z = smooth_z;
        self.smooth_offsets_scratch = smooth_offsets;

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
        if !target_center.iter().all(|v| v.is_finite())
            || !normal_hint.iter().all(|v| v.is_finite())
            || !spacing_ratio.is_finite()
            || !params.radius.is_finite()
            || params.radius <= 1e-6
        {
            return DabResult::default();
        }
        if !self.active || params.kind.moves_from_start() {
            return self.apply_dab(geom, attrs, pbvh, dirty, target_center, normal_hint, params);
        }
        let from = self.last_center;
        let dx = target_center[0] - from[0];
        let dy = target_center[1] - from[1];
        let dz = target_center[2] - from[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let ext = pbvh.root_aabb().unwrap_or(geom.aabb).extent();
        let mesh_diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-3);
        let reach = params.radius.max(least_radius(geom, pbvh, target_center, normal_hint, mesh_diag, params.radius));
        let step = (reach * spacing_ratio.max(0.05)).max(1e-6);
        // A fast stroke of a small brush gets as many dabs as it takes to leave no gaps.
        let unbroken = ((dist / (reach * 0.5)).ceil() as usize).min(MOST_DABS);
        let steps = ((dist / step).ceil() as usize).clamp(1, unbroken.max(64));
        // Between two places far apart for the brush, the surface can bulge out of its reach.
        let bulges = dist > params.radius && !params.kind.drags();

        // Normalize displacement per dab by spacing so dragging smoothly builds clay without exploding.
        let mut step_params = params;
        let spacing_scale = (spacing_ratio.clamp(0.05, 1.0) / 0.25).clamp(0.25, 1.0);
        if matches!(
            params.kind,
            BrushKind::Draw
                | BrushKind::DrawSharp
                | BrushKind::Inflate
                | BrushKind::Blob
                | BrushKind::Crease
                | BrushKind::Clay
                | BrushKind::ClayStrips
        ) {
            step_params.strength *= spacing_scale;
        }

        let mut agg = DabResult::default();
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let mut p = [from[0] + dx * t, from[1] + dy * t, from[2] + dz * t];
            if bulges && s < steps {
                let on_surface = project_symmetry_point_pbvh(geom, pbvh, p, normal_hint, mesh_diag, params.radius).0;
                let off: f32 = (0..3).map(|k| (on_surface[k] - p[k]).powi(2)).sum();
                p = if off <= dist * dist * 0.25 { on_surface } else { p };
            }
            let r = self.apply_dab(geom, attrs, pbvh, dirty, p, normal_hint, step_params);
            agg.touched_leaves += r.touched_leaves;
            agg.modified_vertices += r.modified_vertices;
        }
        agg
    }
}

/// 3x3 orthogonal symmetry matrix (handles mirror X/Y/Z combined with N-fold radial symmetry).
#[derive(Debug, Clone, Copy)]
struct SymMat3([[f32; 3]; 3]);

#[inline]
fn apply_sym(m: SymMat3, v: [f32; 3]) -> [f32; 3] {
    [
        m.0[0][0] * v[0] + m.0[0][1] * v[1] + m.0[0][2] * v[2],
        m.0[1][0] * v[0] + m.0[1][1] * v[1] + m.0[1][2] * v[2],
        m.0[2][0] * v[0] + m.0[2][1] * v[1] + m.0[2][2] * v[2],
    ]
}

fn transposed(m: SymMat3) -> SymMat3 {
    SymMat3([0, 1, 2].map(|i| [0, 1, 2].map(|j| m.0[j][i])))
}

fn determinant(m: SymMat3) -> f32 {
    let [a, b, c] = m.0;
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
}

/// What one symmetry pass of a dab works with.
struct Pass {
    center: [f32; 3],
    start_center: [f32; 3],
    last_center: [f32; 3],
    area_pos: [f32; 3],
    area_norm: [f32; 3],
    /// The normal where Pose took hold.
    pose_normal: [f32; 3],
    /// The horizontal axis of a stencil, before it is laid on the surface.
    tangent: [f32; 3],
    mirrored: bool,
}

/// The point behind the surface around which Pose turns.
fn pose_pivot(start: [f32; 3], normal: [f32; 3], radius: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| start[k] - normal[k] * radius * 0.8)
}

/// What the passes of a symmetric dab do to one leaf.
struct SymLeaf {
    first: usize,
    /// The places before the dab, and those that the moves are measured from.
    live: [Vec<f32>; 3],
    from: Option<[Vec<f32>; 3]>,
    /// The moves of all passes, each weighted by its length, and the sum of the lengths.
    moves: [Vec<f32>; 3],
    lengths: Vec<f32>,
}

impl SymLeaf {
    fn of(geom: &GeometryStore, pbvh: &Pbvh, li: u32, start: Option<&LeafPosDelta>) -> Self {
        let leaf = pbvh.leaves[li as usize];
        let (first, count) = (leaf.vert_start as usize, leaf.vert_count as usize);
        let from = start.filter(|start| start.px.len() == count).map(|start| [start.px.clone(), start.py.clone(), start.pz.clone()]);
        Self {
            first,
            live: [&geom.px, &geom.py, &geom.pz].map(|p| p[first..first + count].to_vec()),
            from,
            moves: [const { Vec::new() }; 3],
            lengths: Vec::new(),
        }
    }

    /// Takes the move of one pass off the mesh and adds it to the sums.
    fn take(&mut self, geom: &mut GeometryStore) {
        let count = self.live[0].len();
        self.lengths.resize(count, 0.0);
        self.moves.iter_mut().for_each(|sum| sum.resize(count, 0.0));
        let range = self.first..self.first + count;
        let [fx, fy, fz] = self.from.as_ref().unwrap_or(&self.live);
        let (px, py, pz) = (&mut geom.px[range.clone()], &mut geom.py[range.clone()], &mut geom.pz[range]);
        let [mx, my, mz] = &mut self.moves;
        for k in 0..count {
            let (dx, dy, dz) = (px[k] - fx[k], py[k] - fy[k], pz[k] - fz[k]);
            let length = (dx * dx + dy * dy + dz * dz).sqrt();
            let length = if length.is_finite() { length } else { continue };
            mx[k] += dx * length;
            my[k] += dy * length;
            mz[k] += dz * length;
            self.lengths[k] += length;
        }
        px.copy_from_slice(&self.live[0]);
        py.copy_from_slice(&self.live[1]);
        pz.copy_from_slice(&self.live[2]);
    }

    /// Moves the vertices. Where passes overlap, the longer move counts for more: a plain average
    /// would leave a step where the faint rim of one pass begins. Gives the number of vertices moved
    /// and the box around the leaf.
    fn put(&self, geom: &mut GeometryStore) -> (u32, Aabb) {
        let from = self.from.as_ref().unwrap_or(&self.live);
        let mut moved = 0;
        let mut aabb = Aabb::EMPTY;
        for k in 0..self.live[0].len() {
            let length = self.lengths.get(k).copied().unwrap_or(0.0);
            let share = if length > 0.0 { 1.0 / length } else { 0.0 };
            let to = [0, 1, 2].map(|axis| from[axis][k] + self.moves[axis].get(k).map_or(0.0, |sum| sum * share));
            let was = [0, 1, 2].map(|axis| self.live[axis][k]);
            let to = if to.iter().all(|x| x.is_finite()) { to } else { was };
            if to != was {
                (geom.px[self.first + k], geom.py[self.first + k], geom.pz[self.first + k]) = (to[0], to[1], to[2]);
                moved += 1;
            }
            aabb.expand_point(to);
        }
        (moved, aabb)
    }
}

/// The protection of the vertices of some leaves, for brushes that find the leaves themselves.
#[derive(Clone, Copy)]
pub struct LeafMasks<'a> {
    pub leaves: &'a [u32],
    pub masks: &'a [Vec<f32>],
}

impl<'a> LeafMasks<'a> {
    pub fn of(&self, leaf: u32) -> Option<&'a [f32]> {
        let at = self.leaves.iter().position(|&li| li == leaf)?;
        self.masks.get(at).map(Vec::as_slice)
    }
}

/// `center` and its copies on every side of the symmetry of `params` around `origin`, `center` first.
pub(crate) fn symmetry_centers(params: &BrushParams, origin: [f32; 3], center: [f32; 3]) -> Vec<[f32; 3]> {
    let origin = if origin.iter().all(|v| v.is_finite()) { origin } else { [0.0; 3] };
    let from_origin = [0, 1, 2].map(|k| center[k] - origin[k]);
    symmetry_transforms(params.symmetry, params.radial_symmetry)
        .into_iter()
        .map(|side| {
            let at = apply_sym(side, from_origin);
            [0, 1, 2].map(|k| at[k] + origin[k])
        })
        .collect()
}

fn symmetry_transforms(sym: SymmetryFlags, radial: [u32; 3]) -> Vec<SymMat3> {
    let xs: &[f32] = if sym.0 & SymmetryFlags::X.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let ys: &[f32] = if sym.0 & SymmetryFlags::Y.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let zs: &[f32] = if sym.0 & SymmetryFlags::Z.0 != 0 { &[1.0, -1.0] } else { &[1.0] };
    let mut base = Vec::with_capacity(xs.len() * ys.len() * zs.len());
    for &x in xs {
        for &y in ys {
            for &z in zs {
                base.push(SymMat3([[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]));
            }
        }
    }

    let rx = radial[0].max(1).min(64);
    let ry = radial[1].max(1).min(64);
    let rz = radial[2].max(1).min(64);
    if rx == 1 && ry == 1 && rz == 1 {
        return base;
    }

    let mul = |a: SymMat3, b: SymMat3| -> SymMat3 {
        let mut r = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = a.0[i][0] * b.0[0][j] + a.0[i][1] * b.0[1][j] + a.0[i][2] * b.0[2][j];
            }
        }
        SymMat3(r)
    };

    let mut cur = base;
    for (axis, count) in [(0, rx), (1, ry), (2, rz)] {
        if count <= 1 {
            continue;
        }
        let mut next = Vec::with_capacity(cur.len() * count as usize);
        for k in 0..count {
            let ang = (k as f32 / count as f32) * TAU;
            let (s, c) = ang.sin_cos();
            let rot = match axis {
                0 => SymMat3([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
                1 => SymMat3([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
                _ => SymMat3([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
            };
            for &m in &cur {
                next.push(mul(rot, m));
            }
        }
        cur = next;
    }
    cur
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

    if hit_leaves.len() >= 16 {
        let mut samples = vec![[0.0f32; 7]; hit_leaves.len()];
        let out_p = samples.as_mut_ptr() as usize;
        let px_p = geom.px.as_ptr() as usize;
        let py_p = geom.py.as_ptr() as usize;
        let pz_p = geom.pz.as_ptr() as usize;
        let nx_p = geom.nx.as_ptr() as usize;
        let ny_p = geom.ny.as_ptr() as usize;
        let nz_p = geom.nz.as_ptr() as usize;
        parallel_for(hit_leaves.len(), 4, |beg, end| unsafe {
            let out = out_p as *mut [f32; 7];
            for idx in beg..end {
                let leaf = pbvh.leaves[hit_leaves[idx] as usize];
                let s = leaf.vert_start as usize;
                let cnt = leaf.vert_count as usize;
                let sample = dm_zig_sample_brush_area(
                    (px_p as *const f32).add(s),
                    (py_p as *const f32).add(s),
                    (pz_p as *const f32).add(s),
                    (nx_p as *const f32).add(s),
                    (ny_p as *const f32).add(s),
                    (nz_p as *const f32).add(s),
                    cnt,
                    center[0],
                    center[1],
                    center[2],
                    r2,
                );
                *out.add(idx) = [
                    sample.avg_px,
                    sample.avg_py,
                    sample.avg_pz,
                    sample.avg_nx,
                    sample.avg_ny,
                    sample.avg_nz,
                    sample.weight_sum,
                ];
            }
        });
        for s in &samples {
            spx += s[0];
            spy += s[1];
            spz += s[2];
            snx += s[3];
            sny += s[4];
            snz += s[5];
            sw += s[6];
        }
    } else {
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

fn closest_vertex_in_leaves(
    geom: &GeometryStore,
    pbvh: &Pbvh,
    hit_leaves: &[u32],
    center: [f32; 3],
) -> Option<u32> {
    let mut best_v: Option<u32> = None;
    let mut best_d2 = f32::INFINITY;
    for &li in hit_leaves {
        let leaf = pbvh.leaves[li as usize];
        let s = leaf.vert_start as usize;
        let cnt = leaf.vert_count as usize;
        for v in s..(s + cnt) {
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_v = Some(v as u32);
            }
        }
    }
    best_v
}

fn seed_vertex_face_set(geom: &mut GeometryStore, attrs: &AttributeStore, seed_vert: u32) -> u32 {
    geom.ensure_vert_tris();
    let tris = geom.adjacency.tris_of(seed_vert);
    let Some(&ti) = tris.first() else {
        return 0;
    };
    let fi = geom.tri_to_face.get(ti as usize).copied().unwrap_or(ti) as usize;
    match attrs.get(AttrDomain::Face, semantic::FACE_SET) {
        Some(AttrColumn::I32(fsets)) => fsets.get(fi).copied().unwrap_or(0) as u32,
        Some(AttrColumn::U32(fsets)) => fsets.get(fi).copied().unwrap_or(0),
        _ => 0,
    }
}

#[inline]
fn safe_unit_normal(n: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l.is_finite() && l > 1e-12 {
        return [n[0] / l, n[1] / l, n[2] / l];
    }
    let fl = (fallback[0] * fallback[0] + fallback[1] * fallback[1] + fallback[2] * fallback[2]).sqrt();
    if fl.is_finite() && fl > 1e-12 {
        [fallback[0] / fl, fallback[1] / fl, fallback[2] / fl]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Lock-free parallel leaf dispatcher over disjoint PBVH vertex ranges.
/// Because PBVH leaves partition `[0..vertex_count)` into strictly non-overlapping intervals,
/// parallel workers write to disjoint sub-slices with ZERO locks and ZERO atomics.
#[allow(clippy::too_many_arguments)]
fn dispatch_leaves_parallel(
    geom: &mut GeometryStore,
    attrs: &AttributeStore,
    override_leaf_masks: Option<&[Vec<f32>]>,
    pbvh: &Pbvh,
    hit_leaves: &[u32],
    saved_pos: &DetHashMap<u32, LeafPosDelta>,
    alpha_stencil: Option<&BrushAlpha>,
    pass: &Pass,
    params: BrushParams,
    falloff_code: u32,
    signed_strength: f32,
    disp_strength: f32,
    results_out: &mut Vec<ZigAabbResult>,
    smooth_x: &mut Vec<f32>,
    smooth_y: &mut Vec<f32>,
    smooth_z: &mut Vec<f32>,
    smooth_offsets: &mut Vec<usize>,
) {
    let &Pass { center, start_center, last_center, area_pos, area_norm, pose_normal, tangent, mirrored } = pass;
    results_out.clear();
    results_out.resize(hit_leaves.len(), ZigAabbResult::default());
    let r2 = params.radius * params.radius;
    let vc = geom.vertex_count();
    let base_mask_ptr_addr = attrs
        .active_sculpt_mask()
        .filter(|m| m.len() == vc)
        .map_or(0usize, |m| m.as_ptr() as usize);

    // Smooth & SlideRelax read immutable full positions + vert_tris CSR -> 100% deterministic and lock-free,
    // using a single reusable flat scratch buffer sized to O(k) touched verts (zero per-dab heap allocs!).
    if matches!(params.kind, BrushKind::Smooth | BrushKind::SlideRelax) {
        if geom.adjacency.vert_tri_offsets.len() != vc + 1 {
            geom.ensure_vert_tris();
        }
        if geom.adjacency.vert_tri_offsets.len() != vc + 1 {
            return;
        }
        let src_px = geom.px.as_ptr() as usize;
        let src_py = geom.py.as_ptr() as usize;
        let src_pz = geom.pz.as_ptr() as usize;
        let src_nx = geom.nx.as_ptr() as usize;
        let src_ny = geom.ny.as_ptr() as usize;
        let src_nz = geom.nz.as_ptr() as usize;
        let tri_ptr = geom.tri_indices.as_ptr() as usize;
        let vt_off = geom.adjacency.vert_tri_offsets.as_ptr() as usize;
        let vt_ids = geom.adjacency.vert_tris.as_ptr() as usize;
        let is_slide = params.kind == BrushKind::SlideRelax;
        // When per-leaf auto-mask override is active, Zig computes unmasked target and we blend by (1 - leaf_mask) below!
        let zig_mask_ptr = if override_leaf_masks.is_some() { 0usize } else { base_mask_ptr_addr };

        smooth_offsets.clear();
        smooth_offsets.reserve(hit_leaves.len() + 1);
        let mut total_slab = 0usize;
        smooth_offsets.push(0);
        for &li in hit_leaves {
            total_slab += pbvh.leaves[li as usize].vert_count as usize;
            smooth_offsets.push(total_slab);
        }
        smooth_x.resize(total_slab, 0.0);
        smooth_y.resize(total_slab, 0.0);
        smooth_z.resize(total_slab, 0.0);

        let sx_base = smooth_x.as_mut_ptr() as usize;
        let sy_base = smooth_y.as_mut_ptr() as usize;
        let sz_base = smooth_z.as_mut_ptr() as usize;
        let off_ro = smooth_offsets.as_ptr() as usize;
        let res_ptr = results_out.as_mut_ptr() as usize;

        parallel_for(hit_leaves.len(), 4, |beg, end| {
            for idx in beg..end {
                let li = hit_leaves[idx];
                let leaf = pbvh.leaves[li as usize];
                let slab_off = unsafe { *(off_ro as *const usize).add(idx) };
                let r = unsafe {
                    let dx = (sx_base as *mut f32).add(slab_off);
                    let dy = (sy_base as *mut f32).add(slab_off);
                    let dz = (sz_base as *mut f32).add(slab_off);
                    if is_slide {
                        dm_zig_sculpt_slide_relax(
                            src_px as *const f32,
                            src_py as *const f32,
                            src_pz as *const f32,
                            src_nx as *const f32,
                            src_ny as *const f32,
                            src_nz as *const f32,
                            dx,
                            dy,
                            dz,
                            zig_mask_ptr as *const f32,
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
                            falloff_code,
                        )
                    } else {
                        dm_zig_sculpt_smooth_vert_tris(
                            src_px as *const f32,
                            src_py as *const f32,
                            src_pz as *const f32,
                            dx,
                            dy,
                            dz,
                            zig_mask_ptr as *const f32,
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
                            falloff_code,
                        )
                    }
                };
                unsafe { *(res_ptr as *mut ZigAabbResult).add(idx) = r };
            }
        });

        let px_w = geom.px.as_mut_ptr() as usize;
        let py_w = geom.py.as_mut_ptr() as usize;
        let pz_w = geom.pz.as_mut_ptr() as usize;
        let sx_r = smooth_x.as_ptr() as usize;
        let sy_r = smooth_y.as_ptr() as usize;
        let sz_r = smooth_z.as_ptr() as usize;
        parallel_for(hit_leaves.len(), 4, |beg, end| unsafe {
            let px = px_w as *mut f32;
            let py = py_w as *mut f32;
            let pz = pz_w as *mut f32;
            let s_x = sx_r as *const f32;
            let s_y = sy_r as *const f32;
            let s_z = sz_r as *const f32;
            let off_p = off_ro as *const usize;
            let res_p = res_ptr as *mut ZigAabbResult;
            for idx in beg..end {
                let leaf = pbvh.leaves[hit_leaves[idx] as usize];
                let s = leaf.vert_start as usize;
                let cnt = leaf.vert_count as usize;
                let slab_s = *off_p.add(idx);
                let dx = std::slice::from_raw_parts(s_x.add(slab_s), cnt);
                let dy = std::slice::from_raw_parts(s_y.add(slab_s), cnt);
                let dz = std::slice::from_raw_parts(s_z.add(slab_s), cnt);
                let res = *res_p.add(idx);
                if res.modified_count > 0 && s + cnt <= vc {
                    if let Some(lmasks) = override_leaf_masks.filter(|m| idx < m.len() && m[idx].len() == cnt) {
                        let lm = &lmasks[idx];
                        let mut aabb = Aabb::EMPTY;
                        let mut mod_cnt = 0u32;
                        for k in 0..cnt {
                            let v = s + k;
                            let mf = (1.0 - lm[k]).clamp(0.0, 1.0);
                            if mf > 0.0 && dx[k].is_finite() && dy[k].is_finite() && dz[k].is_finite() {
                                let vx = *px.add(v);
                                let vy = *py.add(v);
                                let vz = *pz.add(v);
                                let nx = vx + (dx[k] - vx) * mf;
                                let ny = vy + (dy[k] - vy) * mf;
                                let nz = vz + (dz[k] - vz) * mf;
                                if nx != vx || ny != vy || nz != vz {
                                    *px.add(v) = nx;
                                    *py.add(v) = ny;
                                    *pz.add(v) = nz;
                                    mod_cnt += 1;
                                }
                            }
                            aabb.expand_point([*px.add(v), *py.add(v), *pz.add(v)]);
                        }
                        *res_p.add(idx) = ZigAabbResult {
                            min_x: aabb.min[0],
                            min_y: aabb.min[1],
                            min_z: aabb.min[2],
                            max_x: aabb.max[0],
                            max_y: aabb.max[1],
                            max_z: aabb.max[2],
                            modified_count: mod_cnt,
                            _pad: 0,
                        };
                    } else {
                        for k in 0..cnt {
                            if dx[k].is_finite() && dy[k].is_finite() && dz[k].is_finite() {
                                *px.add(s + k) = dx[k];
                                *py.add(s + k) = dy[k];
                                *pz.add(s + k) = dz[k];
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    // All in-place SIMD brushes write to strictly disjoint leaf ranges -> zero intermediate buffers!
    let px_base = geom.px.as_mut_ptr() as usize;
    let py_base = geom.py.as_mut_ptr() as usize;
    let pz_base = geom.pz.as_mut_ptr() as usize;
    let nx_base = geom.nx.as_ptr() as usize;
    let ny_base = geom.ny.as_ptr() as usize;
    let nz_base = geom.nz.as_ptr() as usize;

    let run_leaf = |idx: usize, li: u32| -> ZigAabbResult {
        let leaf = pbvh.leaves[li as usize];
        let s = leaf.vert_start as usize;
        let cnt = leaf.vert_count as usize;
        if s + cnt > vc {
            return ZigAabbResult::default();
        }
        unsafe {
            let px = (px_base as *mut f32).add(s);
            let py = (py_base as *mut f32).add(s);
            let pz = (pz_base as *mut f32).add(s);
            let mask = if let Some(lmasks) = override_leaf_masks.filter(|m| idx < m.len() && m[idx].len() >= cnt) {
                lmasks[idx].as_ptr()
            } else if base_mask_ptr_addr != 0 {
                (base_mask_ptr_addr as *const f32).add(s)
            } else {
                std::ptr::null()
            };
            let orig = saved_pos.get(&li).filter(|o| o.px.len() == cnt && o.py.len() == cnt && o.pz.len() == cnt);
            // A brush that moves from the start also takes back what it no longer reaches.
            let mut took_back = false;
            if let Some(orig) = orig.filter(|_| params.kind.moves_from_start()) {
                for (now, then) in [(px, &orig.px), (py, &orig.py), (pz, &orig.pz)] {
                    let now = std::slice::from_raw_parts_mut(now, cnt);
                    if now != then.as_slice() {
                        now.copy_from_slice(then);
                        took_back = true;
                    }
                }
            }
            let result = match params.kind {
                BrushKind::Draw => {
                    if let Some(alpha) = alpha_stencil
                        && alpha.width >= 2
                        && alpha.height >= 2
                        && alpha.data.len() >= (alpha.width as usize) * (alpha.height as usize)
                    {
                        let (tan, bit) = stamp_axes(area_norm, tangent, mirrored);
                        dm_zig_sculpt_draw_textured(
                            px, py, pz, mask, cnt,
                            center[0], center[1], center[2],
                            area_norm[0], area_norm[1], area_norm[2],
                            tan[0], tan[1], tan[2],
                            bit[0], bit[1], bit[2],
                            params.radius, disp_strength, falloff_code,
                            alpha.data.as_ptr(), alpha.width, alpha.height,
                        )
                    } else {
                        dm_zig_sculpt_draw(
                            px, py, pz, mask, cnt,
                            center[0], center[1], center[2],
                            area_norm[0], area_norm[1], area_norm[2],
                            r2, disp_strength, falloff_code,
                        )
                    }
                }
                BrushKind::Elastic => {
                    let Some(orig) = orig else {
                        return ZigAabbResult::default();
                    };
                    dm_zig_sculpt_elastic(
                        px, py, pz,
                        orig.px.as_ptr(), orig.py.as_ptr(), orig.pz.as_ptr(),
                        mask, cnt,
                        start_center[0], start_center[1], start_center[2],
                        (center[0] - start_center[0]) * params.strength.abs().min(2.0),
                        (center[1] - start_center[1]) * params.strength.abs().min(2.0),
                        (center[2] - start_center[2]) * params.strength.abs().min(2.0),
                        params.radius,
                        params.secondary.clamp(0.05, 0.49),
                    )
                }
                BrushKind::SnakeHook => {
                    let dx = center[0] - last_center[0];
                    let dy = center[1] - last_center[1];
                    let dz = center[2] - last_center[2];
                    let len = (dx * dx + dy * dy + dz * dz).sqrt();
                    if len > 1e-7 {
                        dm_zig_sculpt_draw(
                            px, py, pz, mask, cnt,
                            center[0], center[1], center[2],
                            dx / len, dy / len, dz / len,
                            r2, len * params.strength.abs(), falloff_code,
                        )
                    } else {
                        ZigAabbResult::default()
                    }
                }
                BrushKind::Twist => dm_zig_sculpt_twist(
                    px, py, pz, mask, cnt,
                    center[0], center[1], center[2],
                    area_norm[0], area_norm[1], area_norm[2],
                    r2, if mirrored { -signed_strength } else { signed_strength }, falloff_code,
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
                    disp_strength,
                    falloff_code,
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
                        falloff_code,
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
                        falloff_code,
                        mode,
                    )
                }
                BrushKind::Grab => {
                    let Some(orig) = orig else {
                        return ZigAabbResult::default();
                    };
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
                        falloff_code,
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
                    falloff_code,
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
                    params.secondary * params.strength.abs().min(1.0) * 0.35,
                    -disp_strength,
                    falloff_code,
                ),
                BrushKind::DrawSharp => dm_zig_sculpt_pinch_crease(
                    px, py, pz, mask, cnt,
                    center[0], center[1], center[2],
                    area_norm[0], area_norm[1], area_norm[2],
                    r2,
                    0.25 * params.strength.abs().min(1.0),
                    -disp_strength,
                    FalloffCurve::Sharp as u32,
                ),
                BrushKind::Blob => dm_zig_sculpt_draw(
                    px, py, pz, mask, cnt,
                    center[0], center[1], center[2],
                    area_norm[0], area_norm[1], area_norm[2],
                    r2, disp_strength, FalloffCurve::Sphere as u32,
                ),
                BrushKind::Layer => {
                    // Raised to one height above the shape the stroke found, wherever it has been.
                    let Some(orig) = orig else {
                        return ZigAabbResult::default();
                    };
                    dm_zig_sculpt_layer(
                        px, py, pz,
                        orig.px.as_ptr(), orig.py.as_ptr(), orig.pz.as_ptr(),
                        mask, cnt,
                        center[0], center[1], center[2],
                        area_norm[0], area_norm[1], area_norm[2],
                        r2, disp_strength, falloff_code,
                    )
                }
                BrushKind::Thumb | BrushKind::Nudge => {
                    // Tangential drag along stroke vector projected onto brush tangent plane!
                    let dx = center[0] - last_center[0];
                    let dy = center[1] - last_center[1];
                    let dz = center[2] - last_center[2];
                    let dot = dx * area_norm[0] + dy * area_norm[1] + dz * area_norm[2];
                    let tx = dx - area_norm[0] * dot;
                    let ty = dy - area_norm[1] * dot;
                    let tz = dz - area_norm[2] * dot;
                    let len = (tx * tx + ty * ty + tz * tz).sqrt();
                    if len > 1e-7 {
                        dm_zig_sculpt_draw(
                            px, py, pz, mask, cnt,
                            center[0], center[1], center[2],
                            tx / len, ty / len, tz / len,
                            r2, len * params.strength.abs(), falloff_code,
                        )
                    } else {
                        ZigAabbResult::default()
                    }
                }
                BrushKind::Pose => {
                    let pivot = pose_pivot(start_center, pose_normal, params.radius);
                    let v0 = [start_center[0] - pivot[0], start_center[1] - pivot[1], start_center[2] - pivot[2]];
                    let v1 = [center[0] - pivot[0], center[1] - pivot[1], center[2] - pivot[2]];
                    let ax = v0[1] * v1[2] - v0[2] * v1[1];
                    let ay = v0[2] * v1[0] - v0[0] * v1[2];
                    let az = v0[0] * v1[1] - v0[1] * v1[0];
                    let alen = (ax * ax + ay * ay + az * az).sqrt();
                    if alen > 1e-6 {
                        let angle = alen.atan2(v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2]) * params.strength.abs().min(1.0);
                        dm_zig_sculpt_twist(
                            px, py, pz, mask, cnt,
                            pivot[0], pivot[1], pivot[2],
                            ax / alen, ay / alen, az / alen,
                            r2 * 2.25, angle, falloff_code,
                        )
                    } else {
                        ZigAabbResult::default()
                    }
                }
                BrushKind::Boundary => dm_zig_sculpt_draw(
                    px, py, pz, mask, cnt,
                    center[0], center[1], center[2],
                    area_norm[0], area_norm[1], area_norm[2],
                    r2, signed_strength, FalloffCurve::Linear as u32,
                ),
                BrushKind::Smooth
                | BrushKind::SlideRelax
                | BrushKind::Mask
                | BrushKind::WeightPaint
                | BrushKind::FaceSet
                | BrushKind::Cloth
                | BrushKind::VertexPaint
                | BrushKind::PaintSmear
                | BrushKind::MultiPlaneScrape
                | BrushKind::SceneProject
                | BrushKind::Simplify
                | BrushKind::Remesh => ZigAabbResult::default(),
            };
            if took_back && result.modified_count == 0 {
                return ZigAabbResult { modified_count: 1, ..dm_zig_compute_aabb_range(px, py, pz, cnt) };
            }
            result
        }
    };

    let res_ptr = results_out.as_mut_ptr() as usize;
    parallel_for(hit_leaves.len(), 8, |beg, end| {
        for idx in beg..end {
            let r = run_leaf(idx, hit_leaves[idx]);
            unsafe { *(res_ptr as *mut ZigAabbResult).add(idx) = r };
        }
    });
}

#[inline]
fn orthonormal_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let tx = n[1] * ref_v[2] - n[2] * ref_v[1];
    let ty = n[2] * ref_v[0] - n[0] * ref_v[2];
    let tz = n[0] * ref_v[1] - n[1] * ref_v[0];
    let len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    let t = [tx / len, ty / len, tz / len];
    let b = [
        n[1] * t[2] - n[2] * t[1],
        n[2] * t[0] - n[0] * t[2],
        n[0] * t[1] - n[1] * t[0],
    ];
    (t, b)
}

/// The axes of a stencil on a surface with the normal `n`, given its horizontal axis before it was
/// laid there.
fn stamp_axes(n: [f32; 3], tangent: [f32; 3], mirrored: bool) -> ([f32; 3], [f32; 3]) {
    let along = n[0] * tangent[0] + n[1] * tangent[1] + n[2] * tangent[2];
    let flat = [0, 1, 2].map(|k| tangent[k] - n[k] * along);
    let length = (flat[0] * flat[0] + flat[1] * flat[1] + flat[2] * flat[2]).sqrt();
    let t = if length > 1e-4 { flat.map(|x| x / length) } else { orthonormal_basis(n).0 };
    let side = if mirrored { -1.0 } else { 1.0 };
    let b = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]].map(|x| x * side);
    (t, b)
}

/// Mask utility operations (Clear, Fill, Invert, Smooth, Grow, Shrink, Sharpen) for sculpt workflows.
pub fn mask_clear(attrs: &mut AttributeStore, vert_count: usize, dirty: &mut DirtyTracker) {
    attrs.ensure_sculpt_mask(vert_count).fill(0.0);
    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
}

pub fn mask_fill(attrs: &mut AttributeStore, vert_count: usize, value: f32, dirty: &mut DirtyTracker) {
    attrs.set_mask_enabled(true);
    attrs.ensure_sculpt_mask(vert_count).fill(value.clamp(0.0, 1.0));
    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
}

pub fn mask_invert(attrs: &mut AttributeStore, vert_count: usize, dirty: &mut DirtyTracker) {
    attrs.set_mask_enabled(true);
    for v in attrs.ensure_sculpt_mask(vert_count) {
        *v = (1.0 - *v).clamp(0.0, 1.0);
    }
    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
}

pub fn mask_smooth(geom: &mut GeometryStore, attrs: &mut AttributeStore, iterations: u32, dirty: &mut DirtyTracker) {
    attrs.set_mask_enabled(true);
    let vc = geom.vertex_count();
    geom.ensure_adjacency();
    let mask = attrs.ensure_sculpt_mask(vc);
    let mut tmp = vec![0.0f32; vc];
    for _ in 0..iterations {
        for v in 0..vc {
            let nbs = geom.adjacency.neighbors_of(v as u32);
            if nbs.is_empty() {
                tmp[v] = mask[v];
            } else {
                let mut sum = 0.0f32;
                let mut valid = 0u32;
                for &nb in nbs {
                    let nbu = nb as usize;
                    if nbu < vc {
                        sum += mask[nbu];
                        valid += 1;
                    }
                }
                tmp[v] = if valid > 0 {
                    0.5 * mask[v] + 0.5 * (sum / valid as f32)
                } else {
                    mask[v]
                };
            }
        }
        mask.copy_from_slice(&tmp);
    }
    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
}

pub fn mask_grow_or_shrink(
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    grow: bool,
    iterations: u32,
    dirty: &mut DirtyTracker,
) {
    attrs.set_mask_enabled(true);
    let vc = geom.vertex_count();
    geom.ensure_adjacency();
    let mask = attrs.ensure_sculpt_mask(vc);
    let mut tmp = vec![0.0f32; vc];
    for _ in 0..iterations {
        for v in 0..vc {
            let mut val = mask[v];
            for &nb in geom.adjacency.neighbors_of(v as u32) {
                let nbu = nb as usize;
                if nbu < vc {
                    let nv = mask[nbu];
                    val = if grow { val.max(nv) } else { val.min(nv) };
                }
            }
            tmp[v] = val;
        }
        mask.copy_from_slice(&tmp);
    }
    dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
}

/// The most dabs that one step of a stroke lays.
const MOST_DABS: usize = 1024;

/// How large a brush of `radius` has to be at `at` to reach a vertex wherever it is: the longest edge of the triangle there.
/// Zero on meshes that are coarse there, where the next vertex has nothing to do with so small a brush.
fn least_radius(geom: &GeometryStore, pbvh: &Pbvh, at: [f32; 3], normal: [f32; 3], mesh_diag: f32, radius: f32) -> f32 {
    let coarse = mesh_diag / 64.0;
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    // A brush much larger than the usual edge needs no look at the one here.
    let usual = mesh_diag / (geom.tri_count().max(1) as f32).sqrt();
    if radius >= coarse.min(usual * 8.0) || length < 1e-5 {
        return 0.0;
    }
    let lift = mesh_diag * 1e-3;
    let up = normal.map(|n| n / length);
    let Some(hit) = pbvh.raycast(geom, [0, 1, 2].map(|k| at[k] + up[k] * lift), up.map(|n| -n), lift * 2.0) else { return 0.0 };
    let base = hit.tri_index as usize * 3;
    let corners = [0, 1, 2].map(|k| geom.tri_indices[base + k] as usize).map(|v| [geom.px[v], geom.py[v], geom.pz[v]]);
    let edge = |a: usize, b: usize| (0..3).map(|k| (corners[a][k] - corners[b][k]).powi(2)).sum::<f32>();
    let longest = edge(0, 1).max(edge(1, 2)).max(edge(2, 0)).sqrt();
    if longest <= coarse { longest } else { 0.0 }
}

/// Projects a mirrored or radially rotated sculpt point `raw_pt` onto the nearest matching outer
/// surface skin along `±dir` using the live PBVH, so asymmetric puffy/indented geometry still
/// receives clean symmetric sculpting (matching Substance/Blender surface-projected symmetry).
fn project_symmetry_point_pbvh(
    geom: &GeometryStore,
    pbvh: &Pbvh,
    raw_pt: [f32; 3],
    dir: [f32; 3],
    mesh_diag: f32,
    brush_radius: f32,
) -> ([f32; 3], [f32; 3]) {
    let dlen = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dlen < 1e-5 {
        return (raw_pt, dir);
    }
    let dn = [dir[0] / dlen, dir[1] / dlen, dir[2] / dlen];
    let neg_dn = [-dn[0], -dn[1], -dn[2]];
    let span = (mesh_diag * 0.6).max(brush_radius * 4.0);
    let max_snap = span * 0.85;
    let eps = (mesh_diag * 1e-4).max(1e-5);

    let mut best_pos = raw_pt;
    let mut best_nrm = dn;
    let mut best_dist = max_snap;

    let mut consider = |hit: crate::pbvh::RayHit| {
        let dot = hit.normal[0] * dn[0] + hit.normal[1] * dn[1] + hit.normal[2] * dn[2];
        if dot < -0.05 {
            return;
        }
        let dx = hit.position[0] - raw_pt[0];
        let dy = hit.position[1] - raw_pt[1];
        let dz = hit.position[2] - raw_pt[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist < best_dist {
            best_dist = dist;
            best_pos = hit.position;
            let nl = (hit.normal[0] * hit.normal[0] + hit.normal[1] * hit.normal[1] + hit.normal[2] * hit.normal[2]).sqrt();
            best_nrm = if nl > 1e-5 { [hit.normal[0] / nl, hit.normal[1] / nl, hit.normal[2] / nl] } else { dn };
        }
    };

    let o_out = [raw_pt[0] - dn[0] * eps, raw_pt[1] - dn[1] * eps, raw_pt[2] - dn[2] * eps];
    if let Some(h) = pbvh.raycast(geom, o_out, dn, span) {
        consider(h);
    }
    let o_in = [raw_pt[0] + dn[0] * eps, raw_pt[1] + dn[1] * eps, raw_pt[2] + dn[2] * eps];
    if let Some(h) = pbvh.raycast(geom, o_in, neg_dn, span) {
        consider(h);
    }
    let o_far = [raw_pt[0] + dn[0] * span, raw_pt[1] + dn[1] * span, raw_pt[2] + dn[2] * span];
    if let Some(h) = pbvh.raycast(geom, o_far, neg_dn, span * 2.0) {
        consider(h);
    }
    if best_dist < max_snap && best_dist > brush_radius * 0.2 {
        (best_pos, best_nrm)
    } else {
        (raw_pt, best_nrm)
    }
}

#[cfg(test)]
mod sculpt_symmetry_tests {
    use super::*;
    use crate::primitives::make_uv_sphere;

    #[test]
    fn puffy_asymmetric_y_mirror_sculpt_hits_outer_skin() {
        let mut mesh = make_uv_sphere(1.0, 48, 32);
        for v in 0..mesh.geom.vertex_count() {
            if mesh.geom.py[v] > 0.1 {
                mesh.geom.px[v] *= 1.28;
                mesh.geom.py[v] *= 1.28;
                mesh.geom.pz[v] *= 1.28;
            }
        }
        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
        mesh.ensure_pbvh(true);
        let before_y = mesh.geom.py.clone();

        let params = BrushParams {
            kind: BrushKind::Draw,
            radius: 0.12, // much smaller than 0.28 puff!
            strength: 0.8,
            symmetry: SymmetryFlags::Y,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, -0.5, 0.866], [0.0, -0.5, 0.866], params);

        let top_moved = (0..mesh.geom.vertex_count())
            .filter(|&v| before_y[v] > 0.3 && (mesh.geom.py[v] - before_y[v]).abs() > 1e-4)
            .count();
        let max_top_disp = (0..mesh.geom.vertex_count())
            .filter(|&v| before_y[v] > 0.3)
            .map(|v| (mesh.geom.py[v] - before_y[v]).abs())
            .fold(0.0f32, f32::max);
        assert!(top_moved >= 2 && max_top_disp > 0.005, "Y-mirror sculpt must project onto puffy top skin, moved {top_moved}, max_disp={max_top_disp}");
    }

    #[test]
    fn radial_sculpt_6_fold_hits_all_6_sectors() {
        let mut mesh = make_uv_sphere(1.0, 36, 20);
        mesh.ensure_pbvh(true);
        let before_x = mesh.geom.px.clone();
        let before_z = mesh.geom.pz.clone();

        let params = BrushParams {
            kind: BrushKind::Draw,
            radius: 0.18,
            strength: 0.8,
            radial_symmetry: [1, 6, 1],
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], params);

        let mut hit_sectors = [false; 6];
        for v in 0..mesh.geom.vertex_count() {
            let moved = (mesh.geom.px[v] - before_x[v]).hypot(mesh.geom.pz[v] - before_z[v]);
            if moved > 1e-4 {
                let ang = mesh.geom.px[v].atan2(mesh.geom.pz[v]).rem_euclid(TAU);
                let sec = (((ang + TAU / 12.0).rem_euclid(TAU)) / (TAU / 6.0)) as usize % 6;
                hit_sectors[sec] = true;
            }
        }
        assert!(hit_sectors.iter().all(|&h| h), "6-fold radial sculpt must hit all 6 sectors: {hit_sectors:?}");
    }

    #[test]
    fn sculpt_dab_normals_match_full_recompute_across_pbvh_boundaries() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 4); // 5,120 tris -> multiple PBVH leaves
        mesh.geom.recompute_normals_full();
        mesh.ensure_pbvh(true);
        assert!(mesh.pbvh.leaves.len() >= 4, "Expected multiple PBVH leaves to test cross-leaf normal boundaries");
        let params = BrushParams {
            kind: BrushKind::Draw,
            radius: 0.35,
            strength: 0.9,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], params);
        let inc_nx = mesh.geom.nx.clone();
        let inc_ny = mesh.geom.ny.clone();
        let inc_nz = mesh.geom.nz.clone();

        mesh.geom.recompute_normals_full();
        let mut max_err = 0.0f32;
        for v in 0..mesh.geom.vertex_count() {
            let err = (inc_nx[v] - mesh.geom.nx[v])
                .abs()
                .max((inc_ny[v] - mesh.geom.ny[v]).abs())
                .max((inc_nz[v] - mesh.geom.nz[v]).abs());
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 1e-5,
            "Localized sculpt normals must match full recompute bit-identically across PBVH leaf boundaries! max_err={max_err}"
        );
    }

    #[test]
    fn sculpt_mask_blocks_all_brushes_and_survives_dyntopo_refinement() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 3);
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let vc0 = mesh.geom.vertex_count();
        {
            let mask = mesh.attrs.ensure_sculpt_mask(vc0);
            for v in 0..vc0 {
                mask[v] = if mesh.geom.px[v] >= 0.0 { 1.0 } else { 0.0 };
            }
        }

        // 1. Dyntopo refinement inside the fully masked hemisphere must not split/move masked clay or zero mask!
        let ops_masked = mesh.dyntopo_refine_in_sphere([1.0, 0.0, 0.0], 0.45, 0.05);
        assert_eq!(ops_masked, 0, "Dyntopo must not split/collapse fully masked geometry");

        // 2. Dyntopo across the mask boundary must interpolate mask > 0 on split boundary edges (never 0!).
        let _ops_boundary = mesh.dyntopo_refine_in_sphere([0.0, 0.0, 1.0], 0.55, 0.06);
        mesh.ensure_pbvh(true);
        let vc = mesh.geom.vertex_count();
        let mask_after = mesh.attrs.sculpt_mask().expect("sculpt_mask must survive dyntopo").to_vec();
        assert_eq!(mask_after.len(), vc, "sculpt_mask length must stay in sync with vertex count");
        let deeply_masked: Vec<usize> = (0..vc).filter(|&v| mask_after[v] >= 0.99).collect();
        assert!(deeply_masked.len() > 20, "expected masked vertices to survive dyntopo");
        let any_boundary_interp = (0..vc).any(|v| mask_after[v] > 0.1 && mask_after[v] < 0.9);
        assert!(any_boundary_interp, "boundary dyntopo splits must interpolate mask instead of zeroing");

        let saved_px = mesh.geom.px.clone();
        let saved_py = mesh.geom.py.clone();
        let saved_pz = mesh.geom.pz.clone();

        // 3. Sculpt across the boundary with Draw, Clay, Inflate, Smooth, Grab, Elastic, Crease, Flatten, Twist, TopologyRake.
        let brushes = [
            BrushKind::Draw,
            BrushKind::Clay,
            BrushKind::Inflate,
            BrushKind::Smooth,
            BrushKind::Grab,
            BrushKind::Elastic,
            BrushKind::Crease,
            BrushKind::Flatten,
            BrushKind::Twist,
            BrushKind::SlideRelax,
        ];
        for kind in brushes {
            let params = BrushParams {
                kind,
                radius: 0.8,
                strength: 0.9,
                secondary: 0.4,
                ..Default::default()
            };
            mesh.begin_sculpt_stroke(kind, [0.0, 0.0, 1.0]);
            mesh.sculpt_dab([0.15, 0.1, 1.05], [0.0, 0.0, 1.0], params);
            mesh.end_sculpt_stroke();
        }
        mesh.sculpt_topology_rake([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.8, 0.8);

        let max_masked_disp = deeply_masked
            .iter()
            .map(|&v| {
                let dx = mesh.geom.px[v] - saved_px[v];
                let dy = mesh.geom.py[v] - saved_py[v];
                let dz = mesh.geom.pz[v] - saved_pz[v];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_masked_disp < 1e-6,
            "Fully masked vertices must have ZERO displacement across all brushes & rake! max_disp={max_masked_disp}"
        );

        let max_unmasked_disp = (0..vc)
            .filter(|&v| mask_after[v] < 0.01)
            .map(|v| {
                let dx = mesh.geom.px[v] - saved_px[v];
                let dy = mesh.geom.py[v] - saved_py[v];
                let dz = mesh.geom.pz[v] - saved_pz[v];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(0.0f32, f32::max);
        assert!(max_unmasked_disp > 0.05, "Unmasked side must still sculpt freely, got {max_unmasked_disp}");
    }

    #[test]
    fn sculpt_mask_vertex_colors_are_monotonic_without_white_halo() {
        let mut mesh = crate::primitives::make_grid(2.0, 2.0, 4, 1);
        let vc = mesh.geom.vertex_count();
        {
            let mask = mesh.attrs.ensure_sculpt_mask(vc);
            let samples = [0.0f32, 0.01, 0.25, 0.5, 0.75, 1.0];
            for (i, v) in mask.iter_mut().enumerate() {
                *v = samples[i % samples.len()];
            }
        }
        mesh.dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
        mesh.sync_moonshine_render_buffer();
        let verts = mesh.moonshine_vertices();

        // Simulate vs_main's default white -> clay remap BEFORE rasterizer interpolation.
        let vs_rgb = |c: u32| -> [f32; 3] {
            let r = (c & 0xFF) as f32 / 255.0;
            let g = ((c >> 8) & 0xFF) as f32 / 255.0;
            let b = ((c >> 16) & 0xFF) as f32 / 255.0;
            if r > 0.98 && g > 0.98 && b > 0.98 {
                [0.71, 0.72, 0.74]
            } else {
                [r, g, b]
            }
        };
        let lum = |rgb: [f32; 3]| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];

        let lums: Vec<f32> = (0..6).map(|i| lum(vs_rgb(verts[i].unorm8_color))).collect();
        for w in lums.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-4,
                "Sculpt mask luminance must decrease monotonically with zero white overshoot: {lums:?}"
            );
        }
        assert!(lums[0] <= 0.74 && lums[1] <= 0.74, "Near-zero mask must never jump bright white: {lums:?}");
        assert!(lums[5] < 0.35 && lums[5] > 0.18, "Full mask should be legible dark charcoal-slate: {lums:?}");
    }

    #[test]
    fn sculpt_mask_toggle_bypasses_without_losing_data_and_grow_shrink_works() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 2);
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let vc = mesh.geom.vertex_count();
        {
            let mask = mesh.attrs.ensure_sculpt_mask(vc);
            mask[0] = 1.0;
        }
        // Grow expands the single masked vertex into its 1-ring, Shrink contracts it back.
        mesh.mask_grow(1);
        let grown = mesh.attrs.sculpt_mask().unwrap().iter().filter(|&&v| v > 0.5).count();
        assert!(grown > 1, "mask_grow must expand masked region, got {grown}");
        mesh.mask_shrink(1);
        let shrunk = mesh.attrs.sculpt_mask().unwrap().iter().filter(|&&v| v > 0.5).count();
        assert!(shrunk < grown, "mask_shrink must contract masked region: shrunk={shrunk}, grown={grown}");

        // Fill mask to 1.0, then disable it -> rendering clears darkening AND sculpting moves vertices freely!
        mesh.mask_fill(1.0);
        mesh.sync_moonshine_render_buffer();
        assert!((mesh.moonshine_vertices()[0].unorm8_color & 0xFF) < 120, "enabled full mask must darken vertices");

        mesh.set_mask_enabled(false);
        assert!(!mesh.is_mask_enabled());
        mesh.sync_moonshine_render_buffer();
        assert_eq!(mesh.moonshine_vertices()[0].unorm8_color, 0xFFFF_FFFF, "disabled mask must render unmasked");

        let before = mesh.geom.pz.clone();
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
        mesh.sculpt_dab(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.8, ..Default::default() },
        );
        mesh.end_sculpt_stroke();
        let moved_disabled = (0..vc).filter(|&v| (mesh.geom.pz[v] - before[v]).abs() > 1e-4).count();
        assert!(moved_disabled > 5, "disabled mask must allow sculpting without clearing mask data");

        // Re-enable mask -> exact mask data is still 1.0 and blocks further sculpting + restores darkening!
        mesh.set_mask_enabled(true);
        mesh.sync_moonshine_render_buffer();
        assert!((mesh.moonshine_vertices()[0].unorm8_color & 0xFF) < 120, "re-enabled mask must restore darkening");
        let after_reenable = mesh.geom.pz.clone();
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
        mesh.sculpt_dab(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.8, ..Default::default() },
        );
        mesh.end_sculpt_stroke();
        let moved_reenabled = (0..vc).filter(|&v| (mesh.geom.pz[v] - after_reenable[v]).abs() > 1e-6).count();
        assert_eq!(moved_reenabled, 0, "re-enabled mask must immediately block sculpting again");
    }

    #[test]
    fn high_poly_100k_sculpt_dabs_are_o_k_and_panic_free_across_all_brushes() {
        use crate::attr::{AttrDomain, AttrType, semantic};
        use crate::primitives::make_sculpt_grid;

        // 320x320 grid = 103,041 vertices, 204,800 triangles (~202 PBVH leaves).
        let mut mesh = make_sculpt_grid(10.0, 10.0, 320, 320);
        let vc = mesh.geom.vertex_count();
        assert!(vc >= 100_000, "expected >= 100k vertices, got {vc}");
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        mesh.geom.ensure_vert_tris();
        let total_leaves = mesh.pbvh.leaf_count();
        assert!(total_leaves >= 180, "expected >= 180 PBVH leaves, got {total_leaves}");

        let brushes = [
            BrushKind::Draw,
            BrushKind::Smooth,
            BrushKind::Grab,
            BrushKind::Crease,
            BrushKind::Clay,
            BrushKind::Inflate,
            BrushKind::Flatten,
            BrushKind::Scrape,
            BrushKind::Pinch,
            BrushKind::SlideRelax,
        ];

        for (i, kind) in brushes.into_iter().enumerate() {
            let cx = -1.5 + (i as f32) * 0.3;
            let center = [cx, 0.0, 0.0];
            let target = [cx + 0.04, 0.06, 0.02];
            let params = BrushParams {
                kind,
                radius: 0.25,
                strength: 0.5,
                secondary: 0.4,
                falloff: FalloffCurve::Smooth,
                ..Default::default()
            };
            mesh.clear_gpu_dirty_ranges();
            mesh.begin_sculpt_stroke(kind, center);
            let res = mesh.sculpt_dab(target, [0.0, 1.0, 0.0], params);
            mesh.end_sculpt_stroke();

            assert!(
                res.touched_leaves > 0 && (res.touched_leaves as usize) * 8 < total_leaves,
                "Brush {kind:?} must touch strictly O(k) leaves (touched={}, total={total_leaves})",
                res.touched_leaves
            );
            if res.modified_vertices > 0 {
                assert!(
                    mesh.pbvh.last_refit_nodes > 0 && mesh.pbvh.last_refit_nodes < total_leaves / 2,
                    "Brush {kind:?} must refit O(k log L) PBVH ancestor nodes, not all O(L) (refit={}, leaves={total_leaves})",
                    mesh.pbvh.last_refit_nodes
                );
                let dirty_verts: usize = mesh.dirty.gpu_dirty_ranges().iter().map(|r| r.count as usize).sum();
                assert!(
                    dirty_verts < vc / 5,
                    "Brush {kind:?} must emit O(k) GPU dirty ranges (dirty={dirty_verts}, vc={vc})"
                );
            }
        }

        // Verify incremental PBVH refit matches full refit_hierarchy root AABB identically.
        let root_inc = mesh.pbvh.root_aabb().expect("pbvh root aabb");
        let mut pbvh_full = mesh.pbvh.clone();
        pbvh_full.refit_hierarchy();
        let root_full = pbvh_full.root_aabb().expect("full pbvh root aabb");
        assert_eq!(root_inc, root_full, "Incremental refit_leaves must match refit_hierarchy identically");

        // Verify NaN / degenerate / mismatched-attribute inputs never panic.
        let nan_params = BrushParams {
            kind: BrushKind::Draw,
            radius: f32::NAN,
            strength: f32::INFINITY,
            ..Default::default()
        };
        assert_eq!(mesh.sculpt_dab([f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0], nan_params).modified_vertices, 0);

        // Create a deliberately short COLOR0 + sculpt layer, then run Dyntopo + Grab/VertexPaint mid-stroke.
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, 16);
        mesh.sculpt_layers.add_layer("Layer1", &mesh.geom);
        mesh.begin_sculpt_stroke(BrushKind::Grab, [0.0, 0.0, 0.0]);
        let _ = mesh.dyntopo_refine_in_sphere([0.0, 0.0, 0.0], 0.15, 0.02);
        let _ = mesh.sculpt_dab([0.02, 0.05, 0.0], [0.0, 1.0, 0.0], BrushParams { kind: BrushKind::Grab, radius: 0.2, strength: 0.5, ..Default::default() });
        let _ = mesh.sculpt_dab([0.02, 0.05, 0.0], [0.0, 1.0, 0.0], BrushParams { kind: BrushKind::VertexPaint, radius: 0.2, strength: 0.5, ..Default::default() });
        let _ = mesh.sculpt_layers.record_current_to_active(&mesh.geom);
        mesh.sculpt_layers.sync_to_vertex_count(&mesh.geom);
        assert!(mesh.sculpt_layers.record_current_to_active(&mesh.geom));
        mesh.end_sculpt_stroke();

        // Confirm zero NaN vertices or normals exist across the entire 100k+ mesh.
        for v in 0..mesh.geom.vertex_count() {
            assert!(
                mesh.geom.px[v].is_finite()
                    && mesh.geom.py[v].is_finite()
                    && mesh.geom.pz[v].is_finite()
                    && mesh.geom.nx[v].is_finite()
                    && mesh.geom.ny[v].is_finite()
                    && mesh.geom.nz[v].is_finite(),
                "Non-finite vertex/normal at {v}"
            );
        }
    }

    #[test]
    fn sculpted_steep_bump_keeps_smooth_normals_across_all_modes_and_cube_stays_sharp() {
        use std::collections::HashMap;
        use crate::MeshMode;
        use crate::primitives::{make_cube, make_quad_sphere};
        use crate::viewport::SurfaceRenderCache;

        let decode_oct = |packed: u32| -> [f32; 3] {
            let ix = (packed & 0xFFFF) as u16 as i16;
            let iz = ((packed >> 16) & 0xFFFF) as u16 as i16;
            let mut ex = (ix as f32 / 32767.0).clamp(-1.0, 1.0);
            let mut ez = (iz as f32 / 32767.0).clamp(-1.0, 1.0);
            let ny = 1.0 - ex.abs() - ez.abs();
            if ny < 0.0 {
                let sx = if ex >= 0.0 { 1.0 } else { -1.0 };
                let sz = if ez >= 0.0 { 1.0 } else { -1.0 };
                let tx = (1.0 - ez.abs()) * sx;
                let tz = (1.0 - ex.abs()) * sz;
                ex = tx;
                ez = tz;
            }
            let len = (ex * ex + ny * ny + ez * ez).sqrt();
            if len > 1e-6 {
                [ex / len, ny / len, ez / len]
            } else {
                [0.0, 1.0, 0.0]
            }
        };

        let max_adjacent_face_angle_deg = |g: &GeometryStore| -> f32 {
            let tc = g.tri_count();
            let mut tri_n = vec![[0.0f32; 3]; tc];
            let mut edge_map: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(tc * 2);
            for t in 0..tc {
                let b = t * 3;
                let (a, bb, c) = (g.tri_indices[b], g.tri_indices[b + 1], g.tri_indices[b + 2]);
                let p0 = [g.px[a as usize], g.py[a as usize], g.pz[a as usize]];
                let p1 = [g.px[bb as usize], g.py[bb as usize], g.pz[bb as usize]];
                let p2 = [g.px[c as usize], g.py[c as usize], g.pz[c as usize]];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let n = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                tri_n[t] = [n[0] / l, n[1] / l, n[2] / l];
                for (u, v) in [(a, bb), (bb, c), (c, a)] {
                    let k = if u < v { (u, v) } else { (v, u) };
                    edge_map.entry(k).or_default().push(t);
                }
            }
            let mut max_deg = 0.0f32;
            for tris in edge_map.values() {
                if tris.len() == 2 {
                    let n0 = tri_n[tris[0]];
                    let n1 = tri_n[tris[1]];
                    let d = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0);
                    max_deg = max_deg.max(d.acos().to_degrees());
                }
            }
            max_deg
        };

        for use_dyntopo in [false, true] {
            let mut mesh = make_quad_sphere(1.0, 16);
            // Align initial untouched normals to exact area-weighted reference so every vertex can be verified to < 1e-4.
            mesh.geom.recompute_normals_full();
            mesh.set_mode(MeshMode::Sculpt);
            mesh.ensure_pbvh(true);
            let mut sc = SurfaceRenderCache::default();
            sc.sync(&mut mesh);
            mesh.clear_gpu_dirty_ranges();

            // Sculpt a steep protruding bump (> 60° adjacent face angle!) at +Z pole.
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
            for _step in 0..14 {
                let tip_z = mesh.geom.pz.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let c = [0.0, 0.0, tip_z];
                if use_dyntopo {
                    let _ = mesh.dyntopo_refine_in_sphere(c, 0.32, 0.06);
                }
                let res = mesh.sculpt_dab(
                    c,
                    [0.0, 0.0, 1.0],
                    BrushParams {
                        kind: BrushKind::Draw,
                        radius: 0.30,
                        strength: 0.95,
                        falloff: FalloffCurve::Sharp,
                        ..Default::default()
                    },
                );
                assert!(res.modified_vertices > 0);
                sc.sync(&mut mesh);
                mesh.clear_gpu_dirty_ranges();
            }
            mesh.end_sculpt_stroke();

            let max_ang = max_adjacent_face_angle_deg(&mesh.geom);
            assert!(
                max_ang > 60.0,
                "use_dyntopo={use_dyntopo}: sculpted bump must exceed 60° dihedral angle to test crease splitting, got {max_ang:.1}°"
            );

            // Reference full area-weighted normals.
            let mut ref_geom = mesh.geom.clone();
            ref_geom.recompute_normals_full();

            for mode in [MeshMode::Sculpt, MeshMode::Object, MeshMode::Edit, MeshMode::Paint] {
                mesh.set_mode(mode);
                sc.sync(&mut mesh);
                assert_eq!(sc.vertices.len(), sc.source_verts.len());

                // 1. ZERO sharp/split normals: every render vertex sharing the same mesh vertex MUST have identical oct_normal!
                let mut seen_oct: HashMap<u32, u32> = HashMap::with_capacity(mesh.geom.vertex_count());
                for (rv, &sv) in sc.source_verts.iter().enumerate() {
                    let oct = sc.vertices[rv].oct_normal;
                    if let Some(&prev_oct) = seen_oct.get(&sv) {
                        assert_eq!(
                            oct, prev_oct,
                            "use_dyntopo={use_dyntopo}, mode={mode:?}: sharp/split normal detected at source vert {sv}!"
                        );
                    } else {
                        seen_oct.insert(sv, oct);
                    }
                    let n = decode_oct(oct);
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    assert!(
                        len > 0.99,
                        "use_dyntopo={use_dyntopo}, mode={mode:?}: non-unit normal at rv {rv} (len={len})"
                    );
                    let vi = sv as usize;
                    let rx = ref_geom.nx[vi];
                    let ry = ref_geom.ny[vi];
                    let rz = ref_geom.nz[vi];
                    let err = (n[0] - rx).abs().max((n[1] - ry).abs()).max((n[2] - rz).abs());
                    assert!(
                        err < 1e-4,
                        "use_dyntopo={use_dyntopo}, mode={mode:?}: render normal mismatch at vert {vi}: got {n:?} vs ref [{rx}, {ry}, {rz}] (err={err})"
                    );
                }
            }
        }

        // Regression check: hard-surface cube MUST keep crisp 90° split normals in Object & Edit modes!
        let mut cube = make_cube(1.0);
        let mut cube_sc = SurfaceRenderCache::default();
        for mode in [MeshMode::Object, MeshMode::Edit] {
            cube.set_mode(mode);
            cube_sc.sync(&mut cube);
            assert_eq!(
                cube_sc.vertices.len(),
                24,
                "Hard-surface cube in {mode:?} mode must keep 24 split render vertices (3 crisp normals per corner), got {}",
                cube_sc.vertices.len()
            );
            let mut per_vert: HashMap<u32, Vec<u32>> = HashMap::new();
            for (rv, &sv) in cube_sc.source_verts.iter().enumerate() {
                per_vert.entry(sv).or_default().push(cube_sc.vertices[rv].oct_normal);
            }
            for (sv, octs) in &per_vert {
                assert_eq!(
                    octs.len(),
                    3,
                    "Cube corner {sv} in {mode:?} mode must have 3 split normals, got {}",
                    octs.len()
                );
                assert!(
                    octs[0] != octs[1] && octs[1] != octs[2] && octs[0] != octs[2],
                    "Cube corner {sv} in {mode:?} mode must have 3 distinct face normals"
                );
            }
        }
    }
}
