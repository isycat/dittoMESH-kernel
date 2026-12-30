//! Non-Destructive Blender 5 Modifier Stack (`ModifierStack`) — 22 Production Modifiers:
//! Subsurf, Mirror, Solidify, Bevel (5.2 clamp/angle/weights/miter), Array (5.0 linear/circular/randomize),
//! Displace, Smooth, Decimate, VoxelRemesh, Boolean (Manifold), SmoothByAngle (5.0), WeightedNormal,
//! Shrinkwrap (AVX2 RayBvh), SimpleDeform (Twist/Bend/Taper/Stretch), Lattice FFD (5.0),
//! Skeleton (Zig SIMD LBS/DQS), Weld, Triangulate, EdgeSplit, Screw, CurveToTube (5.0), ScatterOnSurface (5.0).

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::bitset::BitSet;
use crate::boolean::BooleanOp;
use crate::dynamesh::{DynaMeshError, DynaMeshParams, DynaMeshReport, DynaSize};
use crate::edit_b5::{MiterMode, TriangulateMethod};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::scene::{Mesh, Scene};
use crate::sculpt_filters::MeshFilterKind;
use crate::zig_ffi::{BoneMat3x4, DualQuat};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimpleDeformMode {
    Twist = 0,
    Bend = 1,
    Taper = 2,
    Stretch = 3,
}

/// Where a modifier's copy of another mesh came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetSource {
    pub mesh_id: u64,
    /// The change counters of that mesh when it was copied.
    generations: [u64; 2],
}

impl TargetSource {
    pub fn of(mesh_id: u64, mesh: &Mesh) -> Self {
        Self { mesh_id, generations: [mesh.dirty.geometry_generation, mesh.dirty.topology_generation] }
    }
}

#[derive(Debug, Clone)]
pub enum Modifier {
    Subsurf {
        levels: u32,
    },
    Mirror {
        axis: u32,
        bisect: bool,
        weld_threshold: f32,
    },
    Solidify {
        thickness: f32,
        offset: f32,
    },
    Bevel {
        width: f32,
        segments: u32,
        profile: f32,
        clamp_overlap: bool,
        angle_limit_rad: f32,
        use_weights: bool,
        miter: MiterMode,
    },
    /// Blender 5.0 overhauled Array: supports linear offset, circular/radial array around `axis`, and transform jitter!
    Array {
        count: u32,
        offset: [f32; 3],
        circular: bool,
        circular_axis: u32,
        circular_angle_rad: f32,
        randomize_pos: f32,
        seed: u64,
    },
    Displace {
        strength: f32,
    },
    Smooth {
        strength: f32,
        iterations: u32,
    },
    Decimate {
        ratio: f32,
        preserve_boundaries: bool,
    },
    VoxelRemesh {
        voxel_size: f32,
        smooth_iterations: u32,
    },
    /// Blender 5 Manifold Boolean modifier.
    Boolean {
        op: BooleanOp,
        operand: GeometryStore,
    },
    /// Blender 5.0 standard Smooth by Angle shading modifier.
    SmoothByAngle {
        angle_degrees: f32,
    },
    /// Face-area weighted normals modifier.
    WeightedNormal {
        keep_sharp: bool,
    },
    /// Shrinkwrap projection onto target mesh via 16-core nearest-surface or bidirectional RayBvh.
    Shrinkwrap {
        target: GeometryStore,
        /// The mesh of the scene that `target` was copied from, whose edits it follows.
        source: Option<TargetSource>,
        offset: f32,
        mode: u32,
    },
    /// Twist / Bend / Taper / Stretch procedural deformer.
    SimpleDeform {
        mode: SimpleDeformMode,
        factor: f32,
        axis: u32,
    },
    /// Blender 5.0 3D Free-Form Deformation (FFD) Lattice modifier (`dims = [nx, ny, nz]`).
    Lattice {
        dims: [u32; 3],
        min: [f32; 3],
        max: [f32; 3],
        /// Control-point displacement offsets (`nx * ny * nz` entries).
        offsets: Vec<[f32; 3]>,
    },
    /// Zig SIMD Linear Blend Skinning Skeleton modifier.
    SkeletonLbs {
        bones: Vec<BoneMat3x4>,
    },
    /// Zig SIMD Dual Quaternion Skinning Skeleton modifier.
    SkeletonDqs {
        bones: Vec<DualQuat>,
    },
    /// O(N) Spatial-Hash Weld / Merge-by-Distance modifier.
    Weld {
        threshold: f32,
    },
    /// Triangulate modifier (`Fixed`, `Clip`, `Beauty`).
    Triangulate {
        method: TriangulateMethod,
    },
    /// Edge Split modifier by dihedral angle.
    EdgeSplit {
        angle_degrees: f32,
    },
    /// Screw / Lathe modifier (revolves & offsets profile along axis).
    Screw {
        angle_rad: f32,
        screw_offset: f32,
        steps: u32,
        axis: u32,
    },
    /// Blender 5.0 Geometry Nodes `Curve to Tube` modifier (sweeps cylindrical tube + caps along polyline).
    CurveToTube {
        points: Vec<[f32; 3]>,
        radius: f32,
        segments: u32,
        cap_ends: bool,
    },
    /// Blender 5.0 Geometry Nodes `Scatter on Surface` modifier (instances `instance_mesh` over mesh triangles).
    ScatterOnSurface {
        instance_mesh: GeometryStore,
        count: u32,
        seed: u64,
        scale_min: f32,
        scale_max: f32,
        align_normal: bool,
    },
}

#[derive(Debug, Clone)]
pub struct ModifierEntry {
    pub name: String,
    pub enabled: bool,
    pub modifier: Modifier,
}

#[derive(Debug, Clone, Default)]
pub struct ModifierStack {
    pub entries: Vec<ModifierEntry>,
    /// Monotonic revision bumped on every stack mutation so render caches detect modifier edits in O(1).
    pub revision: u64,
    /// Beyond-Blender per-slot incremental cache: editing modifier `k` only re-evaluates `k..N`!
    cache_base_gens: [u64; 3],
    cached_slots: Vec<Option<(GeometryStore, crate::attr::AttributeStore)>>,
}

impl ModifierStack {
    /// A copy without the meshes kept from the last evaluation.
    pub fn clone_without_cache(&self) -> Self {
        Self { entries: self.entries.clone(), revision: self.revision, cache_base_gens: [0; 3], cached_slots: vec![None; self.cached_slots.len()] }
    }

    #[inline]
    pub fn has_enabled(&self) -> bool {
        self.entries.iter().any(|e| e.enabled)
    }

    #[inline]
    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
    }

    pub fn push(&mut self, name: impl Into<String>, modifier: Modifier) -> usize {
        let idx = self.entries.len();
        self.entries.push(ModifierEntry {
            name: name.into(),
            enabled: true,
            modifier,
        });
        self.cached_slots.push(None);
        self.bump_revision();
        idx
    }

    pub fn remove(&mut self, idx: usize) -> Option<ModifierEntry> {
        if idx < self.entries.len() {
            self.invalidate_from(idx);
            if idx < self.cached_slots.len() {
                self.cached_slots.remove(idx);
            }
            Some(self.entries.remove(idx))
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            self.cached_slots.clear();
            self.bump_revision();
        }
    }

    pub fn set_enabled(&mut self, idx: usize, enabled: bool) {
        if let Some(e) = self.entries.get_mut(idx) {
            if e.enabled != enabled {
                e.enabled = enabled;
                self.invalidate_from(idx);
            }
        }
    }

    pub fn replace_slot(&mut self, idx: usize, name: impl Into<String>, enabled: bool, modifier: Modifier) -> bool {
        let Some(e) = self.entries.get_mut(idx) else {
            return false;
        };
        e.name = name.into();
        e.enabled = enabled;
        e.modifier = modifier;
        self.invalidate_from(idx);
        true
    }

    pub fn move_entry(&mut self, from_idx: usize, to_idx: usize) -> bool {
        let len = self.entries.len();
        if from_idx >= len || to_idx >= len {
            return false;
        }
        if from_idx != to_idx {
            let entry = self.entries.remove(from_idx);
            self.entries.insert(to_idx, entry);
            self.invalidate_from(from_idx.min(to_idx));
        }
        true
    }

    pub fn invalidate_from(&mut self, idx: usize) {
        for slot in self.cached_slots.iter_mut().skip(idx) {
            *slot = None;
        }
        self.bump_revision();
    }

    /// Incremental evaluation: reuses cached slot `k - 1` whenever base generation matches and
    /// only evaluates dirty trailing modifiers `k..N` (zero redundant Subsurf/Boolean/Remesh work!).
    pub fn evaluate_cached(&mut self, base: &Mesh) -> (Mesh, usize) {
        let base_gens = [base.dirty.geometry_generation, base.dirty.topology_generation, base.dirty.attribute_generation];
        if self.cache_base_gens != base_gens {
            self.cache_base_gens = base_gens;
            self.cached_slots.clear();
            self.cached_slots.resize(self.entries.len(), None);
        }
        if self.cached_slots.len() != self.entries.len() {
            self.cached_slots.resize(self.entries.len(), None);
        }

        // Find highest valid cached slot before cloning base mesh to avoid wasted clones on cache hits.
        let cached = (0..self.entries.len())
            .rev()
            .find_map(|i| self.cached_slots[i].as_ref().map(|slot| (i, slot)));
        let (start_idx, mut out) = match cached {
            Some((i, (g, attrs))) => {
                let mut m = Mesh::from_parts(format!("{}_Eval", base.name), g.clone_for_undo(), None);
                m.attrs = attrs.clone_for_undo();
                m.skin = base.skin.clone();
                (i + 1, m)
            }
            None => {
                let mut m = Mesh::from_parts(format!("{}_Eval", base.name), base.geom.clone_for_undo(), base.topo.clone());
                m.attrs = base.attrs.clone_for_undo();
                m.skin = base.skin.clone();
                (0, m)
            }
        };

        let mut executed = 0usize;
        for i in start_idx..self.entries.len() {
            let entry = &self.entries[i];
            if entry.enabled {
                apply_single_modifier(&entry.modifier, &mut out);
                executed += 1;
                self.cached_slots[i] = Some((out.geom.clone_for_undo(), out.attrs.clone_for_undo()));
            }
        }
        (out, executed)
    }

    /// Evaluates the entire enabled modifier stack non-destructively, returning a new evaluated `Mesh`.
    pub fn evaluate(&self, base: &Mesh) -> Mesh {
        let mut out = Mesh::from_parts(
            format!("{}_Eval", base.name),
            base.geom.clone_for_undo(),
            base.topo.clone(),
        );
        out.attrs = base.attrs.clone_for_undo();
        out.skin = base.skin.clone();
        self.apply_in_place(&mut out);
        out
    }

    /// Applies every enabled modifier in order directly onto `mesh`.
    pub fn apply_in_place(&self, mesh: &mut Mesh) {
        for entry in &self.entries {
            if entry.enabled {
                apply_single_modifier(&entry.modifier, mesh);
            }
        }
    }
}

impl Scene {
    /// Gives the modifiers of a mesh new copies of the meshes they refer to, where those have changed. A mesh in the
    /// middle of an edit or a stroke is left for the end of it, unless `now`: following every step would cost too much.
    pub fn refresh_modifier_targets(&mut self, mesh_id: u64, now: bool) {
        let Some(mesh) = self.get(mesh_id) else { return };
        if !now && mesh.is_being_edited() {
            return;
        }
        let mut changed = Vec::new();
        for (slot, entry) in mesh.modifiers.entries.iter().enumerate() {
            let Modifier::Shrinkwrap { source: Some(source), .. } = &entry.modifier else { continue };
            let Some(target) = self.get(source.mesh_id) else { continue };
            let current = TargetSource::of(source.mesh_id, target);
            if current != *source && (now || !(target.is_being_edited() || target.stroke.active)) {
                changed.push((slot, target.geom.clone_for_undo(), current));
            }
        }
        let Some(first) = changed.first().map(|(slot, ..)| *slot) else { return };
        let Some(mesh) = self.get_mut(mesh_id) else { return };
        for (slot, geom, current) in changed {
            if let Modifier::Shrinkwrap { target, source, .. } = &mut mesh.modifiers.entries[slot].modifier {
                (*target, *source) = (geom, Some(current));
            }
        }
        mesh.modifiers.invalidate_from(first);
    }
}

impl Mesh {
    /// Applies the modifier at `only`, or every enabled one, to the mesh itself and takes them off it. One undo step.
    /// A Voxel Remesh moves the layers of `paint` to a new UV layout, each time as one step of that stack's own history;
    /// the report is that of the last one. On an error everything is as before.
    pub fn apply_modifiers(
        &mut self,
        only: Option<usize>,
        paint: &mut [crate::slot_part::SlotPaint],
    ) -> Result<Option<DynaMeshReport>, DynaMeshError> {
        let chosen = |i: usize, entry: &ModifierEntry| only.map_or(entry.enabled, |o| o == i);
        let mut out = Mesh::from_parts(self.name.clone(), self.geom.clone_for_undo(), self.topo.clone());
        out.attrs = self.attrs.clone_for_undo();
        out.skin = self.skin.clone();
        let mut last = None;
        // A later remesh can fail when an earlier one has already moved the layers.
        let remeshes = |(i, entry): &(usize, &ModifierEntry)| chosen(*i, entry) && matches!(entry.modifier, Modifier::VoxelRemesh { .. });
        let several = self.modifiers.entries.iter().enumerate().filter(remeshes).count() > 1;
        let before: Vec<_> = paint.iter().filter(|_| several).map(|layers| layers.stack.clone()).collect();
        for (i, entry) in self.modifiers.entries.iter().enumerate() {
            if !chosen(i, entry) {
                continue;
            }
            match (&entry.modifier, paint.is_empty()) {
                (Modifier::VoxelRemesh { voxel_size, smooth_iterations }, false) => {
                    let params = DynaMeshParams {
                        size: DynaSize::EdgeLength(*voxel_size),
                        smooth_iterations: *smooth_iterations,
                        ..Default::default()
                    };
                    match out.dynamesh_with_stacks(&params, None, paint) {
                        Ok(report) => last = Some(report),
                        Err(error) => {
                            for (layers, before) in paint.iter_mut().zip(before) {
                                *layers.stack = before;
                            }
                            return Err(error);
                        }
                    }
                }
                (Modifier::VoxelRemesh { voxel_size, smooth_iterations }, true) => {
                    out.voxel_remesh(*voxel_size, *smooth_iterations);
                }
                (modifier, _) => apply_single_modifier(modifier, &mut out),
            }
        }
        self.push_undo_snapshot("Apply Modifiers");
        match only {
            Some(i) => {
                self.modifiers.remove(i);
            }
            None => self.modifiers.clear(),
        }
        self.modifiers.invalidate_from(0);
        self.geom = out.geom;
        self.topo = out.topo;
        self.attrs = out.attrs;
        self.dyna_state = None;
        self.pbvh.invalidate();
        self.ray_bvh.invalidate();
        self.dirty.mark_all_dirty(self.geom.vertex_count() as u32);
        Ok(last)
    }
}

/// What a modifier does while it stays on the mesh.
fn apply_single_modifier(modifier: &Modifier, mesh: &mut Mesh) {
    match modifier {
                Modifier::Subsurf { levels } => {
                    mesh.subdivide_catmull_clark(*levels);
                }
                Modifier::Mirror { axis, bisect, weld_threshold } => {
                    mesh.mirror_mesh(*axis, *bisect, *weld_threshold);
                }
                Modifier::Solidify { thickness, offset } => {
                    if thickness.is_finite() && offset.is_finite() {
                        mesh.solidify(*thickness, *offset);
                    }
                }
                Modifier::Bevel {
                    width,
                    segments,
                    profile,
                    clamp_overlap,
                    angle_limit_rad,
                    use_weights,
                    miter,
                } => {
                    if width.is_finite() && *width > 1e-6 && profile.is_finite() && angle_limit_rad.is_finite() {
                        mesh.ensure_topology();
                        mesh.attrs.edge_select.clear_all();
                        mesh.bevel_edges_b5(
                            *width,
                            *segments,
                            *profile,
                            *clamp_overlap,
                            *angle_limit_rad,
                            *use_weights,
                            *miter,
                        );
                    }
                }
                Modifier::Array {
                    count,
                    offset,
                    circular,
                    circular_axis,
                    circular_angle_rad,
                    randomize_pos,
                    seed,
                } => {
                    apply_array_modifier(
                        mesh,
                        *count,
                        *offset,
                        *circular,
                        *circular_axis,
                        *circular_angle_rad,
                        *randomize_pos,
                        *seed,
                    );
                }
                Modifier::Displace { strength } => {
                    mesh.apply_mesh_filter(MeshFilterKind::Inflate, *strength, 1);
                }
                Modifier::Smooth { strength, iterations } => {
                    mesh.apply_mesh_filter(MeshFilterKind::Smooth, *strength, *iterations);
                }
                Modifier::Decimate { ratio, preserve_boundaries } => {
                    mesh.decimate_qem(*ratio, *preserve_boundaries);
                }
                Modifier::VoxelRemesh { voxel_size, smooth_iterations } => {
                    mesh.voxel_remesh_following_uvs(*voxel_size, *smooth_iterations);
                }
                Modifier::Boolean { op, operand } => {
                    mesh.mesh_boolean(operand, *op);
                }
                Modifier::SmoothByAngle { angle_degrees } => {
                    mesh.mark_sharp_by_angle(angle_degrees.to_radians());
                    mesh.geom.recompute_normals_full();
                }
                Modifier::WeightedNormal { keep_sharp: _ } => {
                    mesh.compute_weighted_normals(crate::menu_ops::WeightedNormalMode::AreaAndAngle, 1.0);
                }
                Modifier::Shrinkwrap { target, offset, mode, .. } => {
                    if offset.is_finite() && target.tri_count() > 0 {
                        crate::retopo::shrinkwrap_vertices(
                            mesh,
                            target,
                            *offset,
                            crate::retopo::ShrinkwrapMode::from_u32(*mode),
                        );
                    }
                }
                Modifier::SimpleDeform { mode, factor, axis } => {
                    if factor.is_finite() {
                        apply_simple_deform(mesh, *mode, *factor, *axis);
                    }
                }
                Modifier::Lattice { dims, min, max, offsets } => {
                    apply_lattice_ffd(mesh, *dims, *min, *max, offsets);
                }
                Modifier::SkeletonLbs { bones } => {
                    mesh.skin.evaluate_lbs(&mut mesh.geom, &mesh.attrs, &mut mesh.dirty, bones);
                }
                Modifier::SkeletonDqs { bones } => {
                    mesh.skin.evaluate_dqs(&mut mesh.geom, &mesh.attrs, &mut mesh.dirty, bones);
                }
                Modifier::Weld { threshold } => {
                    mesh.merge_vertices_by_distance(*threshold);
                }
                Modifier::Triangulate { method } => {
                    mesh.triangulate_faces(*method);
                }
                Modifier::EdgeSplit { angle_degrees } => {
                    mesh.ensure_topology();
                    mesh.attrs.edge_select.clear_all();
                    mesh.select_sharp_edges(angle_degrees.to_radians());
                    mesh.edge_split_selected();
                }
                Modifier::Screw { angle_rad, screw_offset, steps, axis } => {
                    apply_screw_modifier(mesh, *angle_rad, *screw_offset, *steps, *axis);
                }
                Modifier::CurveToTube { points, radius, segments, cap_ends } => {
                    apply_curve_to_tube(mesh, points, *radius, *segments, *cap_ends);
                }
                Modifier::ScatterOnSurface {
                    instance_mesh,
                    count,
                    seed,
                    scale_min,
                    scale_max,
                    align_normal,
                } => {
                    apply_scatter_on_surface(
                        mesh,
                        instance_mesh,
                        *count,
                        *seed,
                        *scale_min,
                        *scale_max,
                        *align_normal,
                    );
                }
            }
}

#[allow(clippy::too_many_arguments)]
fn apply_array_modifier(
    mesh: &mut Mesh,
    count: u32,
    offset: [f32; 3],
    circular: bool,
    circular_axis: u32,
    circular_angle_rad: f32,
    randomize_pos: f32,
    seed: u64,
) {
    if count <= 1 {
        return;
    }
    let edges = marked_edges(mesh);
    repeat_attributes(mesh, count as usize);
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    let face_span = mesh.geom.tri_to_face.iter().copied().max().map_or(tc as u32, |m| m + 1);
    let extra_verts = (count as usize - 1) * vc;
    let extra_tris = (count as usize - 1) * tc;
    mesh.geom.px.reserve(extra_verts);
    mesh.geom.py.reserve(extra_verts);
    mesh.geom.pz.reserve(extra_verts);
    mesh.geom.nx.reserve(extra_verts);
    mesh.geom.ny.reserve(extra_verts);
    mesh.geom.nz.reserve(extra_verts);
    mesh.geom.tri_indices.reserve(extra_tris * 3);
    mesh.geom.tri_to_face.reserve(extra_tris);
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_r = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s & 0xFFFF) as f32 / 32767.5) - 1.0
    };

    let axis_clamped = circular_axis.min(2);
    let ang_step = circular_angle_rad / count as f32;
    let has_ttf = mesh.geom.tri_to_face.len() >= tc;
    let copies = count as usize - 1;

    struct CopyTransform {
        sa: f32,
        ca: f32,
        ox: f32,
        oy: f32,
        oz: f32,
        jx: f32,
        jy: f32,
        jz: f32,
    }
    let mut transforms = Vec::with_capacity(copies);
    for i in 1..count {
        let jx = next_r() * randomize_pos;
        let jy = next_r() * randomize_pos;
        let jz = next_r() * randomize_pos;
        let fi = i as f32;
        let (sa, ca) = if circular { (ang_step * fi).sin_cos() } else { (0.0, 1.0) };
        transforms.push(CopyTransform {
            sa,
            ca,
            ox: offset[0] * fi + jx,
            oy: offset[1] * fi + jy,
            oz: offset[2] * fi + jz,
            jx,
            jy,
            jz,
        });
    }

    let total_vc = count as usize * vc;
    let total_tc = count as usize * tc;
    let base_ttf_len = mesh.geom.tri_to_face.len();
    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    let nx_p = mesh.geom.nx.as_mut_ptr() as usize;
    let ny_p = mesh.geom.ny.as_mut_ptr() as usize;
    let nz_p = mesh.geom.nz.as_mut_ptr() as usize;
    if extra_verts > 0 {
        parallel_for(extra_verts, 4096, |beg, end| unsafe {
            let px = px_p as *mut f32;
            let py = py_p as *mut f32;
            let pz = pz_p as *mut f32;
            let nx = nx_p as *mut f32;
            let ny = ny_p as *mut f32;
            let nz = nz_p as *mut f32;
            let mut cur = beg;
            while cur < end {
                let c = cur / vc;
                let v_start = cur - c * vc;
                let v_end = vc.min(v_start + (end - cur));
                let dst_base = (c + 1) * vc;
                let tr = &transforms[c];
                if circular {
                    let (sa, ca) = (tr.sa, tr.ca);
                    match axis_clamped {
                        0 => {
                            let (ox, jy, jz) = (tr.ox, tr.jy, tr.jz);
                            for v in v_start..v_end {
                                let (x, y, z) = (*px.add(v), *py.add(v), *pz.add(v));
                                let d = dst_base + v;
                                *px.add(d) = x + ox;
                                *py.add(d) = y * ca - z * sa + jy;
                                *pz.add(d) = y * sa + z * ca + jz;
                                *nx.add(d) = 0.0;
                                *ny.add(d) = 1.0;
                                *nz.add(d) = 0.0;
                            }
                        }
                        1 => {
                            let (jx, oy, jz) = (tr.jx, tr.oy, tr.jz);
                            for v in v_start..v_end {
                                let (x, y, z) = (*px.add(v), *py.add(v), *pz.add(v));
                                let d = dst_base + v;
                                *px.add(d) = x * ca + z * sa + jx;
                                *py.add(d) = y + oy;
                                *pz.add(d) = -x * sa + z * ca + jz;
                                *nx.add(d) = 0.0;
                                *ny.add(d) = 1.0;
                                *nz.add(d) = 0.0;
                            }
                        }
                        _ => {
                            let (jx, jy, oz) = (tr.jx, tr.jy, tr.oz);
                            for v in v_start..v_end {
                                let (x, y, z) = (*px.add(v), *py.add(v), *pz.add(v));
                                let d = dst_base + v;
                                *px.add(d) = x * ca - y * sa + jx;
                                *py.add(d) = x * sa + y * ca + jy;
                                *pz.add(d) = z + oz;
                                *nx.add(d) = 0.0;
                                *ny.add(d) = 1.0;
                                *nz.add(d) = 0.0;
                            }
                        }
                    }
                } else {
                    let (dx, dy, dz) = (tr.ox, tr.oy, tr.oz);
                    for v in v_start..v_end {
                        let d = dst_base + v;
                        *px.add(d) = *px.add(v) + dx;
                        *py.add(d) = *py.add(v) + dy;
                        *pz.add(d) = *pz.add(v) + dz;
                        *nx.add(d) = 0.0;
                        *ny.add(d) = 1.0;
                        *nz.add(d) = 0.0;
                    }
                }
                cur += v_end - v_start;
            }
        });
        unsafe {
            mesh.geom.px.set_len(total_vc);
            mesh.geom.py.set_len(total_vc);
            mesh.geom.pz.set_len(total_vc);
            mesh.geom.nx.set_len(total_vc);
            mesh.geom.ny.set_len(total_vc);
            mesh.geom.nz.set_len(total_vc);
        }
    }

    if extra_tris > 0 {
        let tri_p = mesh.geom.tri_indices.as_mut_ptr() as usize;
        let ttf_p = mesh.geom.tri_to_face.as_mut_ptr() as usize;
        parallel_for(extra_tris, 4096, |beg, end| unsafe {
            let tri = tri_p as *mut u32;
            let ttf = ttf_p as *mut u32;
            let mut cur = beg;
            while cur < end {
                let c = cur / tc;
                let t_start = cur - c * tc;
                let t_end = tc.min(t_start + (end - cur));
                let i = c as u32 + 1;
                let base_v = (i as usize * vc) as u32;
                let base_f = i * face_span;
                let dst_t_base = (c + 1) * tc;
                let dst_ttf_base = base_ttf_len + c * tc;
                if has_ttf {
                    for t in t_start..t_end {
                        let sb = t * 3;
                        let db = (dst_t_base + t) * 3;
                        *tri.add(db) = *tri.add(sb) + base_v;
                        *tri.add(db + 1) = *tri.add(sb + 1) + base_v;
                        *tri.add(db + 2) = *tri.add(sb + 2) + base_v;
                        *ttf.add(dst_ttf_base + t) = base_f + *ttf.add(t);
                    }
                } else {
                    for t in t_start..t_end {
                        let sb = t * 3;
                        let db = (dst_t_base + t) * 3;
                        *tri.add(db) = *tri.add(sb) + base_v;
                        *tri.add(db + 1) = *tri.add(sb + 1) + base_v;
                        *tri.add(db + 2) = *tri.add(sb + 2) + base_v;
                        *ttf.add(dst_ttf_base + t) = base_f + t as u32;
                    }
                }
                cur += t_end - t_start;
            }
        });
        unsafe {
            mesh.geom.tri_indices.set_len(total_tc * 3);
            mesh.geom.tri_to_face.set_len(base_ttf_len + extra_tris);
        }
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.topo = None;
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mark_edges(mesh, &edges, count, vc as u32);
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
}

/// What an edge has beside its vertices: seam, sharp, and its values in the columns of edges.
struct MarkedEdges {
    /// The two vertices of each, and its number before.
    edges: Vec<([u32; 2], u32)>,
    seam: BitSet,
    sharp: BitSet,
    columns: Vec<(String, AttrColumn)>,
}

/// Takes the marks of the edges off a mesh whose edges are about to get other numbers.
fn marked_edges(mesh: &mut Mesh) -> MarkedEdges {
    let attrs = &mut mesh.attrs;
    let names: Vec<_> = attrs.columns.keys().filter(|(domain, _)| *domain == AttrDomain::Edge).cloned().collect();
    let columns: Vec<_> = names.into_iter().filter_map(|key| attrs.columns.remove(&key).map(|column| (key.1, column))).collect();
    let (seam, sharp) = (std::mem::take(&mut attrs.edge_seam), std::mem::take(&mut attrs.edge_sharp));
    attrs.edge_select = BitSet::default();
    let has_cols = !columns.is_empty();
    let any = has_cols || seam.count_ones() + sharp.count_ones() > 0;
    let edges = match &mesh.topo {
        Some(topo) if any => topo
            .edge_alive
            .iter_ones()
            .filter(|&e| has_cols || seam.get(e as usize) || sharp.get(e as usize))
            .map(|e| ([topo.edge_v0[e as usize], topo.edge_v1[e as usize]], e))
            .collect(),
        _ => Vec::new(),
    };
    MarkedEdges { edges, seam, sharp, columns }
}

/// Puts the marks on the edges of `count` copies, each with `vc` vertices.
fn mark_edges(mesh: &mut Mesh, marked: &MarkedEdges, count: u32, vc: u32) {
    if marked.edges.is_empty() {
        return;
    }
    let topo = mesh.ensure_topology();
    let total_edges = topo.total_edge_slots();
    if marked.columns.is_empty() {
        let mut seam = BitSet::new(total_edges);
        let mut sharp = BitSet::new(total_edges);
        for copy in 0..count {
            let base = copy * vc;
            for &([a, b], old) in &marked.edges {
                if let Some(e) = topo.find_edge(a + base, b + base) {
                    if marked.seam.get(old as usize) {
                        seam.set(e as usize, true);
                    }
                    if marked.sharp.get(old as usize) {
                        sharp.set(e as usize, true);
                    }
                }
            }
        }
        mesh.attrs.edge_seam = seam;
        mesh.attrs.edge_sharp = sharp;
        return;
    }
    let mut from = vec![crate::topology::NONE; total_edges];
    for copy in 0..count {
        let base = copy * vc;
        for &([a, b], old) in &marked.edges {
            if let Some(e) = topo.find_edge(a + base, b + base) {
                from[e as usize] = old;
            }
        }
    }
    for (e, &old) in from.iter().enumerate() {
        mesh.attrs.edge_seam.set(e, marked.seam.get(old as usize));
        mesh.attrs.edge_sharp.set(e, marked.sharp.get(old as usize));
    }
    for (name, column) in &marked.columns {
        let mut column = column.clone();
        column.permute(&from);
        mesh.attrs.set_column(AttrDomain::Edge, name, column);
    }
}

/// Gives `count` copies of a mesh, one after the other, the values that its vertices, faces and corners have. Those of
/// corners come out per corner of a triangle, because the copies have no topology.
fn repeat_attributes(mesh: &mut Mesh, count: usize) {
    let corners = mesh.geom.tri_indices.len();
    if mesh.attrs.uv0_corner().is_some_and(|u| u.len() != corners) {
        let uvs = mesh.extract_triangle_uvs();
        mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
    }
    // Other values per corner of a polygon have no place on a triangle.
    mesh.attrs.columns.retain(|(domain, _), column| *domain != AttrDomain::Corner || column.len() == corners);
    for ((domain, _), column) in &mut mesh.attrs.columns {
        if *domain == AttrDomain::Corner {
            column.repeat_n(corners, count);
        }
    }
    let faces = mesh.geom.tri_to_face.iter().max().map_or(0, |&last| last as usize + 1);
    mesh.attrs.repeat_faces(faces, count);
    mesh.attrs.repeat_vertices(mesh.geom.vertex_count(), count);
    mesh.attrs.uv_pinned = BitSet::new(corners * count);
}

fn apply_simple_deform(mesh: &mut Mesh, mode: SimpleDeformMode, factor: f32, axis: u32) {
    if !factor.is_finite() || mesh.geom.vertex_count() == 0 {
        return;
    }
    if matches!(mode, SimpleDeformMode::Bend) && factor.abs() <= 1e-5 {
        return;
    }
    let bb = mesh.geom.recompute_aabb();
    let ax = axis.min(2) as usize;
    let span = (bb.max[ax] - bb.min[ax]).max(1e-6);
    let inv_span = 1.0 / span;
    let mid = 0.5 * (bb.min[ax] + bb.max[ax]);
    let vc = mesh.geom.vertex_count();

    let (o1, o2) = match ax {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    match mode {
        SimpleDeformMode::Twist => {
            let factor_inv_span = factor * inv_span;
            parallel_for(vc, 4096, |start, end| unsafe {
                let ptrs = [px_p as *mut f32, py_p as *mut f32, pz_p as *mut f32];
                let pax = ptrs[ax];
                let po1 = ptrs[o1];
                let po2 = ptrs[o2];
                for v in start..end {
                    let ang = (*pax.add(v) - mid) * factor_inv_span;
                    let (s, c) = ang.sin_cos();
                    let a = *po1.add(v);
                    let b = *po2.add(v);
                    *po1.add(v) = a * c - b * s;
                    *po2.add(v) = a * s + b * c;
                }
            });
        }
        SimpleDeformMode::Bend => {
            let r = span / factor;
            let inv_r = 1.0 / r;
            parallel_for(vc, 4096, |start, end| unsafe {
                let ptrs = [px_p as *mut f32, py_p as *mut f32, pz_p as *mut f32];
                let pax = ptrs[ax];
                let po1 = ptrs[o1];
                for v in start..end {
                    let theta = (*pax.add(v) - mid) * inv_r;
                    let (s, c) = theta.sin_cos();
                    let rad = r - *po1.add(v);
                    *pax.add(v) = mid + rad * s;
                    *po1.add(v) = r - rad * c;
                }
            });
        }
        SimpleDeformMode::Taper => {
            let factor_inv_span = factor * inv_span;
            parallel_for(vc, 4096, |start, end| unsafe {
                let ptrs = [px_p as *mut f32, py_p as *mut f32, pz_p as *mut f32];
                let pax = ptrs[ax];
                let po1 = ptrs[o1];
                let po2 = ptrs[o2];
                for v in start..end {
                    let scale = (1.0 + (*pax.add(v) - mid) * factor_inv_span).max(0.0);
                    *po1.add(v) *= scale;
                    *po2.add(v) *= scale;
                }
            });
        }
        SimpleDeformMode::Stretch => {
            let s_ax = (1.0 + factor * 0.5).max(0.05);
            let s_lat = 1.0 / s_ax.sqrt();
            parallel_for(vc, 4096, |start, end| unsafe {
                let ptrs = [px_p as *mut f32, py_p as *mut f32, pz_p as *mut f32];
                let pax = ptrs[ax];
                let po1 = ptrs[o1];
                let po2 = ptrs[o2];
                for v in start..end {
                    *pax.add(v) = mid + (*pax.add(v) - mid) * s_ax;
                    *po1.add(v) *= s_lat;
                    *po2.add(v) *= s_lat;
                }
            });
        }
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
}

fn apply_lattice_ffd(mesh: &mut Mesh, dims: [u32; 3], min: [f32; 3], max: [f32; 3], offsets: &[[f32; 3]]) {
    let nx = dims[0].max(2) as usize;
    let ny = dims[1].max(2) as usize;
    let nz = dims[2].max(2) as usize;
    if offsets.len() != nx * ny * nz {
        return;
    }
    let inv_ext = [
        1.0 / (max[0] - min[0]).max(1e-6),
        1.0 / (max[1] - min[1]).max(1e-6),
        1.0 / (max[2] - min[2]).max(1e-6),
    ];
    let nx_m1 = (nx - 1) as f32;
    let ny_m1 = (ny - 1) as f32;
    let nz_m1 = (nz - 1) as f32;
    let nx_m2 = nx - 2;
    let ny_m2 = ny - 2;
    let nz_m2 = nz - 2;
    let plane_stride = nx * ny;
    let vc = mesh.geom.vertex_count();

    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    parallel_for(vc, 4096, |start, end| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        for v in start..end {
            let u = ((*px.add(v) - min[0]) * inv_ext[0]).clamp(0.0, 1.0) * nx_m1;
            let w = ((*py.add(v) - min[1]) * inv_ext[1]).clamp(0.0, 1.0) * ny_m1;
            let t = ((*pz.add(v) - min[2]) * inv_ext[2]).clamp(0.0, 1.0) * nz_m1;

            let x0 = (u.floor() as usize).min(nx_m2);
            let y0 = (w.floor() as usize).min(ny_m2);
            let z0 = (t.floor() as usize).min(nz_m2);
            let fx = u - x0 as f32;
            let fy = w - y0 as f32;
            let fz = t - z0 as f32;

            let b00 = (z0 * ny + y0) * nx + x0;
            let b01 = b00 + nx;
            let b10 = b00 + plane_stride;
            let b11 = b01 + plane_stride;
            let c000 = offsets[b00];
            let c100 = offsets[b00 + 1];
            let c010 = offsets[b01];
            let c110 = offsets[b01 + 1];
            let c001 = offsets[b10];
            let c101 = offsets[b10 + 1];
            let c011 = offsets[b11];
            let c111 = offsets[b11 + 1];

            let lx0 = [c000[0] + (c100[0] - c000[0]) * fx, c000[1] + (c100[1] - c000[1]) * fx, c000[2] + (c100[2] - c000[2]) * fx];
            let lx1 = [c010[0] + (c110[0] - c010[0]) * fx, c010[1] + (c110[1] - c010[1]) * fx, c010[2] + (c110[2] - c010[2]) * fx];
            let lx2 = [c001[0] + (c101[0] - c001[0]) * fx, c001[1] + (c101[1] - c001[1]) * fx, c001[2] + (c101[2] - c001[2]) * fx];
            let lx3 = [c011[0] + (c111[0] - c011[0]) * fx, c011[1] + (c111[1] - c011[1]) * fx, c011[2] + (c111[2] - c011[2]) * fx];

            let ly0 = [lx0[0] + (lx1[0] - lx0[0]) * fy, lx0[1] + (lx1[1] - lx0[1]) * fy, lx0[2] + (lx1[2] - lx0[2]) * fy];
            let ly1 = [lx2[0] + (lx3[0] - lx2[0]) * fy, lx2[1] + (lx3[1] - lx2[1]) * fy, lx2[2] + (lx3[2] - lx2[2]) * fy];

            *px.add(v) += ly0[0] + (ly1[0] - ly0[0]) * fz;
            *py.add(v) += ly0[1] + (ly1[1] - ly0[1]) * fz;
            *pz.add(v) += ly0[2] + (ly1[2] - ly0[2]) * fz;
        }
    });
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(vc as u32);
}

fn apply_screw_modifier(mesh: &mut Mesh, angle_rad: f32, screw_offset: f32, steps: u32, axis: u32) {
    let vc = mesh.geom.vertex_count();
    let st = steps.clamp(3, 128) as usize;
    if vc < 2 {
        return;
    }
    let profile: Vec<[f32; 3]> = (0..vc).map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]).collect();
    let mut ng = GeometryStore::with_capacity(vc * (st + 1), (vc - 1) * st * 2);
    let inv_st = 1.0 / st as f32;
    let axis_clamped = axis.min(2);
    for s in 0..=st {
        let frac = s as f32 * inv_st;
        let (sa, ca) = (angle_rad * frac).sin_cos();
        let shift = screw_offset * frac;
        match axis_clamped {
            0 => {
                for &p in &profile {
                    ng.push_vertex([p[0] + shift, p[1] * ca - p[2] * sa, p[1] * sa + p[2] * ca]);
                }
            }
            1 => {
                for &p in &profile {
                    ng.push_vertex([p[0] * ca + p[2] * sa, p[1] + shift, -p[0] * sa + p[2] * ca]);
                }
            }
            _ => {
                for &p in &profile {
                    ng.push_vertex([p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca, p[2] + shift]);
                }
            }
        }
    }
    let mut fid = 0u32;
    for s in 0..st {
        let r0 = (s * vc) as u32;
        let r1 = ((s + 1) * vc) as u32;
        for i in 0..(vc - 1) as u32 {
            ng.push_triangle(r0 + i, r1 + i, r1 + i + 1, fid);
            ng.push_triangle(r0 + i, r1 + i + 1, r0 + i + 1, fid);
            fid += 1;
        }
    }
    ng.recompute_normals_full();
    ng.recompute_aabb();
    mesh.geom = ng;
    mesh.topo = None;
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
}

fn apply_curve_to_tube(mesh: &mut Mesh, points: &[[f32; 3]], radius: f32, segments: u32, cap_ends: bool) {
    if points.len() < 2 {
        return;
    }
    let segs = segments.clamp(3, 64) as usize;
    let npts = points.len();
    let mut ng = GeometryStore::with_capacity(npts * segs + 2, npts * segs * 2);

    let ring: Vec<(f32, f32)> = (0..segs)
        .map(|s| {
            let (sa, ca) = (std::f32::consts::TAU * (s as f32 / segs as f32)).sin_cos();
            (ca * radius, sa * radius)
        })
        .collect();

    // Build ring vertices using parallel-transport Frenet frames along the polyline.
    let mut prev_u = [1.0f32, 0.0, 0.0];
    for (i, &pt) in points.iter().enumerate() {
        let t_raw = if i == 0 {
            [points[1][0] - pt[0], points[1][1] - pt[1], points[1][2] - pt[2]]
        } else if i + 1 == npts {
            [pt[0] - points[i - 1][0], pt[1] - points[i - 1][1], pt[2] - points[i - 1][2]]
        } else {
            [points[i + 1][0] - points[i - 1][0], points[i + 1][1] - points[i - 1][1], points[i + 1][2] - points[i - 1][2]]
        };
        let inv_tl = 1.0 / (t_raw[0] * t_raw[0] + t_raw[1] * t_raw[1] + t_raw[2] * t_raw[2]).sqrt().max(1e-12);
        let t = [t_raw[0] * inv_tl, t_raw[1] * inv_tl, t_raw[2] * inv_tl];

        let u = if i == 0 {
            let ref_v = if t[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let c = [
                t[1] * ref_v[2] - t[2] * ref_v[1],
                t[2] * ref_v[0] - t[0] * ref_v[2],
                t[0] * ref_v[1] - t[1] * ref_v[0],
            ];
            let inv_cl = 1.0 / (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-12);
            [c[0] * inv_cl, c[1] * inv_cl, c[2] * inv_cl]
        } else {
            let dot_tu = prev_u[0] * t[0] + prev_u[1] * t[1] + prev_u[2] * t[2];
            let proj = [prev_u[0] - t[0] * dot_tu, prev_u[1] - t[1] * dot_tu, prev_u[2] - t[2] * dot_tu];
            let inv_pl = 1.0 / (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt().max(1e-12);
            [proj[0] * inv_pl, proj[1] * inv_pl, proj[2] * inv_pl]
        };
        let v_ax = [
            t[1] * u[2] - t[2] * u[1],
            t[2] * u[0] - t[0] * u[2],
            t[0] * u[1] - t[1] * u[0],
        ];
        prev_u = u;

        for &(cr, sr) in &ring {
            ng.push_vertex([
                pt[0] + u[0] * cr + v_ax[0] * sr,
                pt[1] + u[1] * cr + v_ax[1] * sr,
                pt[2] + u[2] * cr + v_ax[2] * sr,
            ]);
        }
    }

    let mut fid = 0u32;
    for i in 0..(npts - 1) {
        let r0 = (i * segs) as u32;
        let r1 = ((i + 1) * segs) as u32;
        for s in 0..segs {
            let ns = (s + 1) % segs;
            ng.push_triangle(r0 + s as u32, r0 + ns as u32, r1 + ns as u32, fid);
            ng.push_triangle(r0 + s as u32, r1 + ns as u32, r1 + s as u32, fid);
            fid += 1;
        }
    }
    if cap_ends {
        let c0 = ng.push_vertex(points[0]);
        for s in 0..segs {
            let ns = (s + 1) % segs;
            ng.push_triangle(c0, ns as u32, s as u32, fid);
        }
        fid += 1;
        let c1 = ng.push_vertex(*points.last().unwrap());
        let last_r = ((npts - 1) * segs) as u32;
        for s in 0..segs {
            let ns = (s + 1) % segs;
            ng.push_triangle(c1, last_r + s as u32, last_r + ns as u32, fid);
        }
    }

    ng.recompute_normals_full();
    ng.recompute_aabb();
    mesh.geom = ng;
    mesh.topo = None;
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
}

fn apply_scatter_on_surface(
    mesh: &mut Mesh,
    inst: &GeometryStore,
    count: u32,
    seed: u64,
    scale_min: f32,
    scale_max: f32,
    align_normal: bool,
) {
    let host_tc = mesh.geom.tri_count();
    let inst_vc = inst.vertex_count();
    let inst_tc = inst.tri_count();
    if host_tc == 0 || inst_vc == 0 || inst_tc == 0 || count == 0 {
        return;
    }

    // Area-weighted CDF over host triangles for uniform surface scattering!
    let mut total_area = 0.0f32;
    let cdf = if host_tc >= 16_384 {
        let mut cdf: Vec<f32> = Vec::with_capacity(host_tc);
        // SAFETY: `f32` is `Copy`; every slot `0..host_tc` is written in `parallel_for` below.
        unsafe { cdf.set_len(host_tc) };
        let cdf_p = cdf.as_mut_ptr() as usize;
        let g = &mesh.geom;
        crate::pool::parallel_for(host_tc, 4096, |start, end| unsafe {
            let out = cdf_p as *mut f32;
            for t in start..end {
                let tb = t * 3;
                let a = g.tri_indices[tb] as usize;
                let b = g.tri_indices[tb + 1] as usize;
                let c = g.tri_indices[tb + 2] as usize;
                let e1 = [g.px[b] - g.px[a], g.py[b] - g.py[a], g.pz[b] - g.pz[a]];
                let e2 = [g.px[c] - g.px[a], g.py[c] - g.py[a], g.pz[c] - g.pz[a]];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                *out.add(t) = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            }
        });
        for v in &mut cdf {
            total_area += *v;
            *v = total_area;
        }
        cdf
    } else {
        let mut cdf = Vec::with_capacity(host_tc);
        for t in 0..host_tc {
            let tb = t * 3;
            let a = mesh.geom.tri_indices[tb] as usize;
            let b = mesh.geom.tri_indices[tb + 1] as usize;
            let c = mesh.geom.tri_indices[tb + 2] as usize;
            let e1 = [mesh.geom.px[b] - mesh.geom.px[a], mesh.geom.py[b] - mesh.geom.py[a], mesh.geom.pz[b] - mesh.geom.pz[a]];
            let e2 = [mesh.geom.px[c] - mesh.geom.px[a], mesh.geom.py[c] - mesh.geom.py[a], mesh.geom.pz[c] - mesh.geom.pz[a]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            total_area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            cdf.push(total_area);
        }
        cdf
    };
    if total_area <= 1e-12 {
        return;
    }

    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut next_u01 = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
    };

    let host_vc = mesh.geom.vertex_count();
    let base_face = mesh.geom.tri_to_face.iter().copied().max().map_or(0, |m| m + 1);
    let inst_face_span = inst.tri_to_face.iter().copied().max().map_or(inst_tc as u32, |m| m + 1);
    let inst_has_ttf = inst.tri_to_face.len() >= inst_tc;
    let extra_verts = count as usize * inst_vc;
    let extra_tris = count as usize * inst_tc;

    struct ScatterSample {
        pos: [f32; 3],
        scale: f32,
        basis: [f32; 9],
    }
    let mut samples = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let r = next_u01() * total_area;
        let ti = cdf.partition_point(|&x| x < r).min(host_tc - 1);
        let tb = ti * 3;
        let a = mesh.geom.tri_indices[tb] as usize;
        let b = mesh.geom.tri_indices[tb + 1] as usize;
        let c = mesh.geom.tri_indices[tb + 2] as usize;

        // Uniform barycentric sample on triangle `(a, b, c)`.
        let r1 = next_u01().sqrt();
        let r2 = next_u01();
        let wa = 1.0 - r1;
        let wb = r1 * (1.0 - r2);
        let wc = r1 * r2;
        let pos = [
            mesh.geom.px[a] * wa + mesh.geom.px[b] * wb + mesh.geom.px[c] * wc,
            mesh.geom.py[a] * wa + mesh.geom.py[b] * wb + mesh.geom.py[c] * wc,
            mesh.geom.pz[a] * wa + mesh.geom.pz[b] * wb + mesh.geom.pz[c] * wc,
        ];
        let scale = scale_min + (scale_max - scale_min) * next_u01();

        let basis = if align_normal {
            let n_raw = [
                mesh.geom.nx[a] * wa + mesh.geom.nx[b] * wb + mesh.geom.nx[c] * wc,
                mesh.geom.ny[a] * wa + mesh.geom.ny[b] * wb + mesh.geom.ny[c] * wc,
                mesh.geom.nz[a] * wa + mesh.geom.nz[b] * wb + mesh.geom.nz[c] * wc,
            ];
            let inv_nl = 1.0 / (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]).sqrt().max(1e-12);
            let n = [n_raw[0] * inv_nl, n_raw[1] * inv_nl, n_raw[2] * inv_nl];
            let ref_v = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let t = [n[1] * ref_v[2] - n[2] * ref_v[1], n[2] * ref_v[0] - n[0] * ref_v[2], n[0] * ref_v[1] - n[1] * ref_v[0]];
            let inv_tl = 1.0 / (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-12);
            let u = [t[0] * inv_tl, t[1] * inv_tl, t[2] * inv_tl];
            let v = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
            [
                u[0] * scale, u[1] * scale, u[2] * scale,
                n[0] * scale, n[1] * scale, n[2] * scale,
                v[0] * scale, v[1] * scale, v[2] * scale,
            ]
        } else {
            [scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale]
        };
        samples.push(ScatterSample { pos, scale, basis });
    }

    let base_ttf_len = mesh.geom.tri_to_face.len();
    mesh.geom.px.reserve(extra_verts);
    mesh.geom.py.reserve(extra_verts);
    mesh.geom.pz.reserve(extra_verts);
    mesh.geom.nx.reserve(extra_verts);
    mesh.geom.ny.reserve(extra_verts);
    mesh.geom.nz.reserve(extra_verts);
    mesh.geom.tri_indices.reserve(extra_tris * 3);
    mesh.geom.tri_to_face.reserve(extra_tris);

    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    let nx_p = mesh.geom.nx.as_mut_ptr() as usize;
    let ny_p = mesh.geom.ny.as_mut_ptr() as usize;
    let nz_p = mesh.geom.nz.as_mut_ptr() as usize;
    parallel_for(extra_verts, 4096, |beg, end| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        let nx = nx_p as *mut f32;
        let ny = ny_p as *mut f32;
        let nz = nz_p as *mut f32;
        let mut cur = beg;
        while cur < end {
            let c = cur / inst_vc;
            let iv_start = cur - c * inst_vc;
            let iv_end = inst_vc.min(iv_start + (end - cur));
            let dst_base = host_vc + c * inst_vc;
            let s = &samples[c];
            let pos = s.pos;
            if align_normal {
                let [ux, uy, uz, vx, vy, vz, bx, by, bz] = s.basis;
                for iv in iv_start..iv_end {
                    let x = inst.px[iv];
                    let y = inst.py[iv];
                    let z = inst.pz[iv];
                    let d = dst_base + iv;
                    *px.add(d) = pos[0] + ux * x + vx * y + bx * z;
                    *py.add(d) = pos[1] + uy * x + vy * y + by * z;
                    *pz.add(d) = pos[2] + uz * x + vz * y + bz * z;
                    *nx.add(d) = 0.0;
                    *ny.add(d) = 1.0;
                    *nz.add(d) = 0.0;
                }
            } else {
                let sc = s.scale;
                for iv in iv_start..iv_end {
                    let d = dst_base + iv;
                    *px.add(d) = pos[0] + inst.px[iv] * sc;
                    *py.add(d) = pos[1] + inst.py[iv] * sc;
                    *pz.add(d) = pos[2] + inst.pz[iv] * sc;
                    *nx.add(d) = 0.0;
                    *ny.add(d) = 1.0;
                    *nz.add(d) = 0.0;
                }
            }
            cur += iv_end - iv_start;
        }
    });
    unsafe {
        let total_vc = host_vc + extra_verts;
        mesh.geom.px.set_len(total_vc);
        mesh.geom.py.set_len(total_vc);
        mesh.geom.pz.set_len(total_vc);
        mesh.geom.nx.set_len(total_vc);
        mesh.geom.ny.set_len(total_vc);
        mesh.geom.nz.set_len(total_vc);
    }

    let tri_p = mesh.geom.tri_indices.as_mut_ptr() as usize;
    let ttf_p = mesh.geom.tri_to_face.as_mut_ptr() as usize;
    parallel_for(extra_tris, 4096, |beg, end| unsafe {
        let tri = tri_p as *mut u32;
        let ttf = ttf_p as *mut u32;
        let mut cur = beg;
        while cur < end {
            let c = cur / inst_tc;
            let it_start = cur - c * inst_tc;
            let it_end = inst_tc.min(it_start + (end - cur));
            let base_v = (host_vc + c * inst_vc) as u32;
            let base_f = base_face + c as u32 * inst_face_span;
            let dst_t_base = host_tc + c * inst_tc;
            let dst_ttf_base = base_ttf_len + c * inst_tc;
            if inst_has_ttf {
                for it in it_start..it_end {
                    let sb = it * 3;
                    let db = (dst_t_base + it) * 3;
                    *tri.add(db) = inst.tri_indices[sb] + base_v;
                    *tri.add(db + 1) = inst.tri_indices[sb + 1] + base_v;
                    *tri.add(db + 2) = inst.tri_indices[sb + 2] + base_v;
                    *ttf.add(dst_ttf_base + it) = base_f + inst.tri_to_face[it];
                }
            } else {
                for it in it_start..it_end {
                    let sb = it * 3;
                    let db = (dst_t_base + it) * 3;
                    *tri.add(db) = inst.tri_indices[sb] + base_v;
                    *tri.add(db + 1) = inst.tri_indices[sb + 1] + base_v;
                    *tri.add(db + 2) = inst.tri_indices[sb + 2] + base_v;
                    *ttf.add(dst_ttf_base + it) = base_f + it as u32;
                }
            }
            cur += it_end - it_start;
        }
    });
    unsafe {
        mesh.geom.tri_indices.set_len((host_tc + extra_tris) * 3);
        mesh.geom.tri_to_face.set_len(base_ttf_len + extra_tris);
    }
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.topo = None;
    mesh.pbvh.invalidate();
    mesh.ray_bvh.invalidate();
    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_moved_below_a_modifier_shows_where_it_is_once_the_modifier_is_hidden() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 2);
        let mut shown = crate::viewport::SurfaceRenderCache::default();
        mesh.modifiers.push("Subdivision", Modifier::Subsurf { levels: 1 });
        shown.sync_with_modifiers(&mut mesh);
        mesh.dirty.clear_gpu_dirty_ranges();
        mesh.attrs.vert_select.set_all();
        let mut to_the_right = [0.0; 16];
        for diagonal in 0..4 {
            to_the_right[diagonal * 5] = 1.0;
        }
        to_the_right[12] = 5.0;
        assert!(mesh.transform_selected_mat4(&to_the_right) > 0);
        shown.sync_with_modifiers(&mut mesh);
        mesh.dirty.clear_gpu_dirty_ranges();
        mesh.modifiers.set_enabled(0, false);
        shown.sync_with_modifiers(&mut mesh);
        assert!(shown.vertices.iter().all(|vertex| vertex.px > 3.0));
    }

    #[test]
    fn new_uvs_and_seams_below_a_modifier_show() {
        let mut mesh = crate::primitives::make_cube(1.0);
        mesh.ensure_topology();
        let mut shown = crate::viewport::SurfaceRenderCache::default();
        mesh.modifiers.push("Twist", Modifier::SimpleDeform { mode: SimpleDeformMode::Twist, factor: 0.5, axis: 1 });
        shown.sync_with_modifiers(&mut mesh);
        mesh.uv_smart_project(0.95, 0.02);
        shown.sync_with_modifiers(&mut mesh);
        let uvs: Vec<[f32; 2]> = shown.tri_indices.iter().map(|&v| [shown.vertices[v as usize].uv0_u, shown.vertices[v as usize].uv0_v]).collect();
        assert_eq!(uvs, mesh.extract_triangle_uvs());
    }

    #[test]
    fn the_copies_of_an_array_have_everything_the_mesh_has() {
        let mut mesh = crate::primitives::make_cube(1.0);
        mesh.ensure_topology();
        mesh.uv_smart_project(0.95, 0.02);
        let (vertices, faces) = (mesh.geom.vertex_count(), mesh.topo.as_ref().unwrap().total_face_slots());
        let uvs = mesh.extract_triangle_uvs();
        let slots: Vec<u32> = (0..faces as u32).collect();
        let colors: Vec<[f32; 4]> = (0..vertices).map(|v| [v as f32, 0.0, 0.0, 1.0]).collect();
        mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(slots.clone()));
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(colors.clone()));
        mesh.attrs.edge_seam = BitSet::new(mesh.topo.as_ref().unwrap().total_edge_slots());
        mesh.attrs.edge_seam.set(3, true);
        let topo = mesh.topo.as_ref().unwrap();
        let seam = [topo.edge_v0[3], topo.edge_v1[3]];
        mesh.modifiers.push("Array", Modifier::Array {
            count: 3,
            offset: [2.0, 0.0, 0.0],
            circular: false,
            circular_axis: 0,
            circular_angle_rad: 0.0,
            randomize_pos: 0.0,
            seed: 1,
        });
        for applied in [false, true] {
            let mut out = if applied {
                mesh.apply_modifiers(None, &mut []).unwrap();
                mesh.clone()
            } else {
                mesh.evaluate_modifiers()
            };
            out.ensure_topology();
            assert_eq!(out.extract_triangle_uvs(), uvs.repeat(3));
            assert_eq!(out.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT).unwrap(), slots.repeat(3));
            let Some(AttrColumn::Vec4(have)) = out.attrs.get(AttrDomain::Vertex, semantic::COLOR0) else { panic!("no colors") };
            assert_eq!(*have, colors.repeat(3));
            let topo = out.topo.as_ref().unwrap();
            let mut seams: Vec<[u32; 2]> = out.attrs.edge_seam.iter_ones().map(|e| [topo.edge_v0[e as usize], topo.edge_v1[e as usize]]).collect();
            seams.iter_mut().for_each(|edge| edge.sort_unstable());
            seams.sort_unstable();
            let mut want: Vec<[u32; 2]> = (0..3).map(|copy| seam.map(|v| v + copy * vertices as u32)).collect();
            want.iter_mut().for_each(|edge| edge.sort_unstable());
            assert_eq!(seams, want);
        }
    }

    #[test]
    fn a_shrinkwrap_follows_its_target_after_each_edit_of_it() {
        let mut scene = Scene::new();
        let target = scene.add_mesh(crate::primitives::make_icosphere(1.0, 4));
        let mut wrapped = crate::primitives::make_icosphere(3.0, 2);
        let source = Some(TargetSource::of(target, scene.get(target).unwrap()));
        let geom = scene.get(target).unwrap().geom.clone();
        wrapped.modifiers.push("Shrinkwrap", Modifier::Shrinkwrap { target: geom, source, offset: 0.0, mode: 0 });
        let id = scene.add_mesh(wrapped);
        let mut shown = crate::viewport::SurfaceRenderCache::default();
        let mut size = |scene: &mut Scene| {
            scene.refresh_modifier_targets(id, false);
            shown.sync_with_modifiers(scene.get_mut(id).unwrap());
            shown.vertices.iter().map(|v| v.px).fold(0.0, f32::max)
        };
        assert!((size(&mut scene) - 1.0).abs() < 0.02);
        let revision = scene.get(id).unwrap().modifiers.revision;
        size(&mut scene);
        assert_eq!(scene.get(id).unwrap().modifiers.revision, revision, "nothing changed");

        let mut twice = Mesh::IDENTITY_MAT4;
        for k in [0, 5, 10] {
            twice[k] = 2.0;
        }
        let mesh = scene.get_mut(target).unwrap();
        mesh.begin_edit();
        mesh.transform_selected_mat4(&twice);
        assert!((size(&mut scene) - 1.0).abs() < 0.02, "not in the middle of the edit");
        scene.get_mut(target).unwrap().end_edit();
        assert!((size(&mut scene) - 2.0).abs() < 0.04);
        scene.get_mut(target).unwrap().undo();
        assert!((size(&mut scene) - 1.0).abs() < 0.02);
    }

    #[test]
    fn every_edit_below_a_modifier_shows_at_once_and_only_an_edit_evaluates_again() {
        let mut mesh = crate::primitives::make_cube(1.0);
        let mut shown = crate::viewport::SurfaceRenderCache::default();
        // As in the app, the mesh was shown before it got its modifier.
        mesh.sync_moonshine_render_buffer();
        mesh.modifiers.push("Subdivision", Modifier::Subsurf { levels: 1 });
        shown.sync_with_modifiers(&mut mesh);
        for _ in 0..3 {
            mesh.ensure_topology();
            mesh.attrs.face_select.set_all();
            mesh.extrude_individual_faces(0.1);
            shown.sync_with_modifiers(&mut mesh);
            assert_eq!(mesh.evaluate_modifiers().geom.tri_count() * 3, shown.tri_indices.len());

            shown.vertices[0].px = 100.0;
            shown.sync_with_modifiers(&mut mesh);
            assert_eq!(100.0, shown.vertices[0].px, "nothing changed, so nothing is built again");
        }
    }
}
