//! Unified `Mesh` and multi-object `Scene` orchestration layer.

use std::collections::BTreeMap;

use crate::attr::AttributeStore;
use crate::cad_bridge::{self, CadFaceRef};
use crate::decimate;
use crate::dirty::{DirtyRange, DirtyTracker};
use crate::edit::{self, EditResult};
use crate::edit_advanced;
use crate::edit_ops;
use crate::geometry::GeometryStore;
use crate::modifiers::ModifierStack;
use crate::multires::MultiresStack;
use crate::pbvh::{Pbvh, RayHit};
use crate::ray_bvh::RayBvh;
use crate::remesh;
use crate::sculpt::{BrushAlpha, BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke};
use crate::sculpt_filters::{self, AutoMaskFlags, ClothForceKind, ColorFilterKind, MeshFilterKind};
use crate::skin::SkinData;
use crate::subdiv;
use crate::topology::HalfEdgeMesh;
use crate::undo::UndoStack;
use crate::zig_ffi::{BoneMat3x4, DualQuat, MoonshineVertex48};

/// Active interaction mode for a mesh (mirrors Blender's Object / Edit / Sculpt / Paint / Weight workflows
/// without Blender's expensive full-mesh BMesh <-> Mesh conversion overhead).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshMode {
    #[default]
    Object = 0,
    Edit = 1,
    Sculpt = 2,
    UvEdit = 3,
    Paint = 4,
    WeightPaint = 5,
}

/// Complete, zero-GC mesh document object combining SoA geometry, lazy half-edge topology,
/// 5-domain attributes, Morton-sorted PBVH, sculpt stroke state, skinning data, dirty tracking, and delta undo.
#[derive(Debug)]
pub struct Mesh {
    pub name: String,
    pub mode: MeshMode,
    pub transform: [f32; 16], // Column-major 4x4 local-to-world matrix
    pub visible: bool,
    pub geom: GeometryStore,
    pub topo: Option<HalfEdgeMesh>,
    pub attrs: AttributeStore,
    pub pbvh: Pbvh,
    pub ray_bvh: RayBvh,
    pub stroke: SculptStroke,
    pub multires: MultiresStack,
    pub modifiers: ModifierStack,
    pub skin: SkinData,
    pub dirty: DirtyTracker,
    pub undo: UndoStack,
}

impl Mesh {
    pub const IDENTITY_MAT4: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];

    pub fn from_parts(name: impl Into<String>, mut geom: GeometryStore, topo: Option<HalfEdgeMesh>) -> Self {
        if let Some(ref t) = topo {
            if geom.tri_indices.is_empty() && t.live_face_count() > 0 {
                t.extract_triangles(&mut geom);
            }
        }
        let has_zero_normals = !geom.nx.is_empty()
            && geom.nx.iter().zip(geom.ny.iter()).zip(geom.nz.iter()).all(|((&x, &y), &z)| x == 0.0 && y == 1.0 && z == 0.0);
        if has_zero_normals && !geom.tri_indices.is_empty() {
            geom.recompute_normals_full();
        }
        geom.recompute_aabb();

        let (ec, fc, cc) = topo
            .as_ref()
            .map_or((0, geom.tri_count(), geom.tri_indices.len()), |t| {
                (t.total_edge_slots(), t.total_face_slots(), t.total_corner_slots())
            });
        let attrs = AttributeStore::new(geom.vertex_count(), ec, fc, cc);
        let mut dirty = DirtyTracker::new();
        dirty.mark_all_dirty(geom.vertex_count() as u32);

        Self {
            name: name.into(),
            mode: MeshMode::Object,
            transform: Self::IDENTITY_MAT4,
            visible: true,
            geom,
            topo,
            attrs,
            pbvh: Pbvh::new(),
            ray_bvh: RayBvh::new(),
            stroke: SculptStroke::default(),
            multires: MultiresStack::default(),
            modifiers: ModifierStack::default(),
            skin: SkinData::default(),
            dirty,
            undo: UndoStack::default(),
        }
    }

    /// Constructs a mesh from indexed polygons (triangles, quads, arbitrary n-gons).
    pub fn from_polygons(
        name: impl Into<String>,
        positions: &[[f32; 3]],
        face_offsets: &[u32],
        face_verts: &[u32],
    ) -> Self {
        let mut geom = GeometryStore::with_capacity(positions.len(), face_verts.len());
        for &p in positions {
            geom.push_vertex(p);
        }
        let topo = HalfEdgeMesh::from_polygons(positions.len(), face_offsets, face_verts);
        topo.extract_triangles(&mut geom);
        geom.recompute_normals_full();
        Self::from_parts(name, geom, Some(topo))
    }

    /// Constructs a mesh directly from flat triangle positions (`[x,y,z,...]`) and triangle indices.
    pub fn from_triangles(name: impl Into<String>, positions_xyz: &[f32], tri_indices: &[u32]) -> Self {
        let vc = positions_xyz.len() / 3;
        let tc = tri_indices.len() / 3;
        let mut geom = GeometryStore::with_capacity(vc, tc);
        for v in 0..vc {
            geom.push_vertex([
                positions_xyz[v * 3],
                positions_xyz[v * 3 + 1],
                positions_xyz[v * 3 + 2],
            ]);
        }
        geom.tri_indices.extend_from_slice(&tri_indices[..tc * 3]);
        geom.tri_to_face = (0..tc as u32).collect();
        geom.recompute_normals_full();
        Self::from_parts(name, geom, None)
    }

    /// Ensures the compact Half-Edge + Radial topology is materialized (lazy promotion for Edit Mode).
    pub fn ensure_topology(&mut self) -> &mut HalfEdgeMesh {
        if self.topo.is_none() {
            let t = HalfEdgeMesh::from_triangles(self.geom.vertex_count(), &self.geom.tri_indices);
            self.attrs.resize_domains(
                self.geom.vertex_count(),
                t.total_edge_slots(),
                t.total_face_slots(),
                t.total_corner_slots(),
            );
            self.topo = Some(t);
        }
        self.topo.as_mut().unwrap()
    }

    /// Ensures the Morton-sorted spatial PBVH is built and ready for sculpting or raycasting.
    /// When multiresolution is active, preserves hierarchical vertex indexing (`morton_reorder = false`).
    pub fn ensure_pbvh(&mut self, morton_reorder: bool) {
        if !self.pbvh.valid {
            let do_morton = morton_reorder && !self.multires.is_active();
            self.pbvh.build(
                &mut self.geom,
                self.topo.as_mut(),
                &mut self.attrs,
                do_morton,
            );
            if do_morton {
                self.dirty.mark_all_dirty(self.geom.vertex_count() as u32);
            }
        }
    }

    /// Switches editing mode, lazily preparing the required acceleration structure.
    pub fn set_mode(&mut self, mode: MeshMode) {
        if self.stroke.active {
            self.stroke.end(&mut self.undo);
        }
        self.mode = mode;
        match mode {
            MeshMode::Edit => {
                self.ensure_topology();
            }
            MeshMode::Sculpt | MeshMode::Paint | MeshMode::WeightPaint => {
                self.ensure_pbvh(true);
                self.geom.ensure_vert_tris();
            }
            MeshMode::Object | MeshMode::UvEdit => {}
        }
    }

    // --- Raycasting (AVX2 BVH4 + 8-wide TriPacket8) ---

    pub fn ensure_ray_bvh(&mut self) {
        if !self.ray_bvh.valid {
            self.ray_bvh.build(&self.geom);
        }
    }

    pub fn raycast(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<RayHit> {
        self.ensure_ray_bvh();
        self.ray_bvh.raycast(&self.geom, origin, dir, t_max)
    }

    // --- Sculpting ---

    pub fn begin_sculpt_stroke(&mut self, kind: BrushKind, start_center: [f32; 3]) {
        self.ensure_pbvh(true);
        self.stroke.begin(kind, start_center);
    }

    pub fn sculpt_dab(
        &mut self,
        center: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
    ) -> DabResult {
        self.ensure_pbvh(true);
        let r = self.stroke.apply_dab(
            &mut self.geom,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            center,
            normal_hint,
            params,
        );
        if r.modified_vertices > 0 {
            self.ray_bvh.invalidate();
        }
        r
    }

    pub fn sculpt_stroke_to(
        &mut self,
        target_center: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
        spacing_ratio: f32,
    ) -> DabResult {
        self.ensure_pbvh(true);
        self.stroke.stroke_to(
            &mut self.geom,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            target_center,
            normal_hint,
            params,
            spacing_ratio,
        )
    }

    pub fn end_sculpt_stroke(&mut self) {
        self.stroke.end(&mut self.undo);
        if self.multires.is_active() {
            self.multires.sync_from_active_geom(&self.geom);
        }
    }

    pub fn set_brush_alpha(&mut self, alpha: Option<BrushAlpha>) {
        self.stroke.alpha_stencil = alpha;
    }

    // --- Mask Utility Ops ---

    pub fn mask_clear(&mut self) {
        crate::sculpt::mask_clear(&mut self.attrs, self.geom.vertex_count(), &mut self.dirty);
    }

    pub fn mask_fill(&mut self, value: f32) {
        crate::sculpt::mask_fill(&mut self.attrs, self.geom.vertex_count(), value, &mut self.dirty);
    }

    pub fn mask_invert(&mut self) {
        crate::sculpt::mask_invert(&mut self.attrs, self.geom.vertex_count(), &mut self.dirty);
    }

    pub fn mask_smooth(&mut self, iterations: u32) {
        crate::sculpt::mask_smooth(&mut self.geom, &mut self.attrs, iterations, &mut self.dirty);
    }

    pub fn mask_grow(&mut self, iterations: u32) {
        crate::sculpt::mask_grow_or_shrink(&mut self.geom, &mut self.attrs, true, iterations, &mut self.dirty);
    }

    pub fn mask_shrink(&mut self, iterations: u32) {
        crate::sculpt::mask_grow_or_shrink(&mut self.geom, &mut self.attrs, false, iterations, &mut self.dirty);
    }

    // --- Remeshing, Dyntopo, Decimation & Multiresolution ---

    pub fn voxel_remesh(&mut self, voxel_size: f32, smooth_iterations: u32) -> EditResult {
        remesh::voxel_remesh(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            voxel_size,
            smooth_iterations,
        )
    }

    pub fn dyntopo_refine_in_sphere(&mut self, center: [f32; 3], radius: f32, detail_size: f32) -> u32 {
        remesh::dyntopo_refine_in_sphere(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            center,
            radius,
            detail_size,
        )
    }

    pub fn decimate_qem(&mut self, target_ratio: f32, preserve_boundaries: bool) -> EditResult {
        decimate::decimate_qem(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            target_ratio,
            preserve_boundaries,
        )
    }

    pub fn multires_add_level(&mut self) -> u32 {
        self.ensure_topology();
        self.multires.add_subdivision_level(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    pub fn multires_switch_level(&mut self, target_level: u32) -> bool {
        self.multires.switch_level(
            target_level,
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    // --- Mesh Editing ---

    pub fn subdivide_catmull_clark(&mut self, levels: u32) -> EditResult {
        self.ray_bvh.invalidate();
        subdiv::subdivide_catmull_clark_fast(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            levels,
        )
    }

    pub fn extrude_selected_faces(&mut self, offset: [f32; 3], distance_along_normal: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::extrude_selected_faces(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            offset,
            distance_along_normal,
        )
    }

    pub fn inset_selected_faces(&mut self, thickness: f32, depth: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::inset_selected_faces(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            thickness,
            depth,
        )
    }

    pub fn bevel_selected_edges(&mut self, width: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::bevel_selected_edges(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            width,
        )
    }

    pub fn loop_cut(&mut self, start_edge: u32, factor: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::loop_cut(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            start_edge,
            factor,
        )
    }

    pub fn delete_selected_faces(&mut self) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::delete_selected_faces(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
        )
    }

    pub fn merge_vertices_by_distance(&mut self, threshold: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit::merge_vertices_by_distance(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            threshold,
        )
    }

    pub fn translate_selected(&mut self, delta: [f32; 3]) -> u32 {
        edit::translate_selected(
            &mut self.geom,
            self.topo.as_ref(),
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            delta,
        )
    }

    pub fn bisect_plane(
        &mut self,
        origin: [f32; 3],
        normal: [f32; 3],
        clear_inner: bool,
        clear_outer: bool,
        fill_cap: bool,
    ) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::bisect_plane(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            origin,
            normal,
            clear_inner,
            clear_outer,
            fill_cap,
        )
    }

    pub fn solidify(&mut self, thickness: f32, offset: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::solidify(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            thickness,
            offset,
        )
    }

    pub fn mirror_mesh(&mut self, axis: u32, bisect_first: bool, weld_threshold: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::mirror_mesh(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            axis,
            bisect_first,
            weld_threshold,
        )
    }

    pub fn bridge_edge_loops(&mut self, loop_a: &[u32], loop_b: &[u32], segments: u32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::bridge_edge_loops(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            loop_a,
            loop_b,
            segments,
        )
    }

    pub fn tris_to_quads(&mut self, max_angle_rad: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::tris_to_quads(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            max_angle_rad,
        )
    }

    pub fn poke_selected_faces(&mut self, offset: f32) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::poke_selected_faces(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            offset,
        )
    }

    pub fn flip_normals(&mut self) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::flip_normals(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
        )
    }

    pub fn recalculate_normals_outside(&mut self) -> EditResult {
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::recalculate_normals_outside(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
        )
    }

    pub fn transform_selected_mat4(&mut self, mat4: &[f32; 16]) -> u32 {
        edit_ops::transform_selected_mat4(
            &mut self.geom,
            self.topo.as_ref(),
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            mat4,
        )
    }

    pub fn proportional_translate(
        &mut self,
        delta: [f32; 3],
        radius: f32,
        falloff: FalloffCurve,
        connected_only: bool,
    ) -> u32 {
        edit_ops::proportional_translate(
            &mut self.geom,
            self.topo.as_ref(),
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            delta,
            radius,
            falloff,
            connected_only,
        )
    }

    pub fn select_more_vertices(&mut self) -> u32 {
        edit_ops::select_more_vertices(&mut self.geom, &mut self.attrs)
    }

    pub fn select_less_vertices(&mut self) -> u32 {
        edit_ops::select_less_vertices(&mut self.geom, &mut self.attrs)
    }

    pub fn select_shortest_path(&mut self, start_vert: u32, end_vert: u32) -> Vec<u32> {
        edit_ops::select_shortest_path(&mut self.geom, &mut self.attrs, start_vert, end_vert)
    }

    pub fn select_boundary_edges(&mut self) -> u32 {
        self.ensure_topology();
        edit_ops::select_boundary_edges(self.topo.as_ref().unwrap(), &mut self.attrs)
    }

    pub fn select_non_manifold_edges(&mut self) -> u32 {
        self.ensure_topology();
        edit_ops::select_non_manifold_edges(self.topo.as_ref().unwrap(), &mut self.attrs)
    }

    pub fn mark_sharp_by_angle(&mut self, angle_rad: f32) -> u32 {
        self.ensure_topology();
        edit_ops::mark_sharp_by_angle(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, angle_rad)
    }

    pub fn select_coplanar_faces(&mut self, seed_face: u32, max_angle_rad: f32) -> u32 {
        self.ensure_topology();
        edit_ops::select_coplanar_faces(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, seed_face, max_angle_rad)
    }

    // --- Sculpt Filters, Auto-Masking, Cloth, Mask Extract/Slice & Gestures ---

    pub fn compute_auto_mask(
        &mut self,
        flags: AutoMaskFlags,
        seed_vert: Option<u32>,
        view_dir: [f32; 3],
        active_face_set: u32,
    ) -> Option<Vec<f32>> {
        sculpt_filters::compute_auto_mask(&mut self.geom, &self.attrs, flags, seed_vert, view_dir, active_face_set)
    }

    pub fn apply_mesh_filter(&mut self, kind: MeshFilterKind, strength: f32, iterations: u32) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_filters::apply_mesh_filter(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            kind,
            strength,
            iterations,
        )
    }

    pub fn cloth_sim_step(
        &mut self,
        force_kind: ClothForceKind,
        force_center: [f32; 3],
        force_dir: [f32; 3],
        radius: f32,
        strength: f32,
        substeps: u32,
    ) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_filters::cloth_sim_step(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            force_kind,
            force_center,
            force_dir,
            radius,
            strength,
            substeps,
        )
    }

    pub fn apply_color_filter(&mut self, kind: ColorFilterKind, param: [f32; 4], strength: f32) -> u32 {
        sculpt_filters::apply_color_filter(&mut self.geom, &mut self.attrs, &mut self.dirty, kind, param, strength)
    }

    pub fn mask_extract(&self, threshold: f32, thickness: f32) -> Option<Mesh> {
        sculpt_filters::mask_extract(self, threshold, thickness)
    }

    pub fn mask_slice(&mut self, threshold: f32) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_filters::mask_slice(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            threshold,
        )
    }

    pub fn box_mask(&mut self, min: [f32; 3], max: [f32; 3], value: f32) -> u32 {
        sculpt_filters::box_mask(&self.geom, &mut self.attrs, &mut self.dirty, min, max, value)
    }

    pub fn line_project(&mut self, plane_origin: [f32; 3], plane_normal: [f32; 3]) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_filters::line_project(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            plane_origin,
            plane_normal,
        )
    }

    // --- Advanced Edit Ops & Non-Destructive Modifiers ---

    pub fn bevel_edges_profile(&mut self, width: f32, segments: u32, profile: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::bevel_edges_profile(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            width, segments, profile,
        )
    }

    pub fn bevel_selected_vertices(&mut self, width: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::bevel_selected_vertices(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            width,
        )
    }

    pub fn dissolve_selected_edges(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::dissolve_selected_edges(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
        )
    }

    pub fn limited_dissolve(&mut self, max_angle_rad: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::limited_dissolve(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            max_angle_rad,
        )
    }

    pub fn fill_holes(&mut self, max_sides: u32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::fill_holes(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            max_sides,
        )
    }

    pub fn knife_cut_polyline(&mut self, points: &[[f32; 3]], view_dir: [f32; 3]) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::knife_cut_polyline(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            points, view_dir,
        )
    }

    pub fn shrink_fatten(&mut self, distance: f32) -> u32 {
        self.ray_bvh.invalidate();
        edit_advanced::shrink_fatten(
            &mut self.geom, self.topo.as_ref(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            distance,
        )
    }

    pub fn vertex_slide(&mut self, dir_hint: [f32; 3], factor: f32) -> u32 {
        self.ray_bvh.invalidate();
        edit_advanced::vertex_slide(
            &mut self.geom, self.topo.as_ref(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            dir_hint, factor,
        )
    }

    pub fn spin_extrude(&mut self, center: [f32; 3], axis: [f32; 3], angle_rad: f32, steps: u32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::spin_extrude(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
            center, axis, angle_rad, steps,
        )
    }

    pub fn duplicate_selected_faces(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_advanced::duplicate_selected_faces(
            &mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo),
        )
    }

    pub fn separate_selected_faces(&mut self) -> Option<Mesh> {
        self.ray_bvh.invalidate();
        edit_advanced::separate_selected_faces(self)
    }

    pub fn join_mesh(&mut self, other: &Mesh) -> EditResult {
        self.ray_bvh.invalidate();
        edit_advanced::join_mesh(self, other)
    }

    pub fn select_edge_ring(&mut self, start_edge: u32) -> u32 {
        self.ensure_topology();
        edit_advanced::select_edge_ring(self.topo.as_ref().unwrap(), &mut self.attrs, start_edge)
    }

    pub fn select_faces_by_sides(&mut self, min_sides: u32, max_sides: u32) -> u32 {
        self.ensure_topology();
        edit_advanced::select_faces_by_sides(self.topo.as_ref().unwrap(), &mut self.attrs, min_sides, max_sides)
    }

    pub fn checker_deselect_vertices(&mut self, nth: u32) -> u32 {
        edit_advanced::checker_deselect_vertices(&mut self.attrs, nth)
    }

    pub fn evaluate_modifiers(&self) -> Mesh {
        self.modifiers.evaluate(self)
    }

    // --- Undo / Redo ---

    pub fn undo(&mut self) -> bool {
        if self.stroke.active {
            self.stroke.end(&mut self.undo);
        }
        self.undo.undo(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    pub fn redo(&mut self) -> bool {
        if self.stroke.active {
            self.stroke.end(&mut self.undo);
        }
        self.undo.redo(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    // --- Skinning & Rigging ---

    pub fn capture_skin_rest_pose(&mut self) {
        self.skin.capture_rest_pose(&self.geom);
    }

    pub fn evaluate_skin_lbs(&mut self, bones: &[BoneMat3x4]) -> bool {
        self.skin.evaluate_lbs(&mut self.geom, &self.attrs, &mut self.dirty, bones)
    }

    pub fn evaluate_skin_dqs(&mut self, bones: &[DualQuat]) -> bool {
        self.skin.evaluate_dqs(&mut self.geom, &self.attrs, &mut self.dirty, bones)
    }

    // --- CAD Hybrid Provenance Bridge (dittoCAD) ---

    pub fn ingest_cad_tessellation(
        &mut self,
        body_id: u64,
        positions_xyz: &[f32],
        normals_xyz: Option<&[f32]>,
        tri_indices: &[u32],
        tri_cad_face_ids: &[u32],
    ) {
        cad_bridge::ingest_cad_tessellation(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            body_id,
            positions_xyz,
            normals_xyz,
            tri_indices,
            tri_cad_face_ids,
        );
    }

    pub fn cad_provenance_of_face(&self, mesh_face: u32) -> Option<CadFaceRef> {
        cad_bridge::cad_provenance_of_face(&self.attrs, mesh_face)
    }

    pub fn select_by_cad_face(&mut self, body_id: u64, cad_face_id: u32) -> u32 {
        cad_bridge::select_by_cad_face(&mut self.attrs, body_id, cad_face_id)
    }

    // --- Zero-Copy Render Sync (moonshine 48B layout + raw SoA) ---

    pub fn sync_moonshine_render_buffer(&mut self) -> &[DirtyRange] {
        self.geom.sync_moonshine_render_buffer(&self.attrs, &mut self.dirty)
    }

    #[inline]
    pub fn moonshine_vertices(&self) -> &[MoonshineVertex48] {
        &self.geom.moonshine_vertices
    }

    #[inline]
    pub fn clear_gpu_dirty_ranges(&mut self) {
        self.dirty.clear_gpu_dirty_ranges();
    }
}

/// Multi-mesh Scene container with stable `u64` mesh handles (safe across C ABI / Kotlin FFM / Rust).
#[derive(Debug, Default)]
pub struct Scene {
    next_id: u64,
    meshes: BTreeMap<u64, Mesh>,
    pub active_mesh: Option<u64>,
}

impl Scene {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            meshes: BTreeMap::new(),
            active_mesh: None,
        }
    }

    pub fn add_mesh(&mut self, mesh: Mesh) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.meshes.insert(id, mesh);
        if self.active_mesh.is_none() {
            self.active_mesh = Some(id);
        }
        id
    }

    pub fn remove_mesh(&mut self, id: u64) -> Option<Mesh> {
        let removed = self.meshes.remove(&id);
        if self.active_mesh == Some(id) {
            self.active_mesh = self.meshes.keys().next().copied();
        }
        removed
    }

    #[inline]
    pub fn get(&self, id: u64) -> Option<&Mesh> {
        self.meshes.get(&id)
    }

    #[inline]
    pub fn get_mut(&mut self, id: u64) -> Option<&mut Mesh> {
        self.meshes.get_mut(&id)
    }

    #[inline]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    pub fn mesh_ids(&self) -> Vec<u64> {
        self.meshes.keys().copied().collect()
    }
}
