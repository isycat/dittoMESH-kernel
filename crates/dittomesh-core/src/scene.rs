//! Unified `Mesh` and multi-object `Scene` orchestration layer.

use std::collections::BTreeMap;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::boolean::{self, BooleanOp};
use crate::cad_bridge::{self, CadFaceRef};
use crate::decimate;
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::edit::{self, EditResult};
use crate::edit_advanced;
use crate::edit_history::MeshExtras;
use crate::edit_b5::{self, MiterMode, TriangulateMethod};
use crate::edit_b5_ext::{self, CustomNormalOp};
use crate::edit_preview;
use crate::paint::{self, GradientKind, PaintBlendMode, PaintBrushParams, UdimTextureSet};
use crate::sculpt_b5_ext::{self, BrushTextureStamp, SculptPivotMode, VdmStamp};
use crate::uv_ext::{self, UvAlignMode, UvDistortion, UvSculptBrush};
use crate::weight_paint::{self, WeightBlendMode, WeightBrushParams};
use crate::edit_ops;
use crate::face_sets;
use crate::geometry::GeometryStore;
use crate::mesh_delta::{DyntopoShadow, MeshDelta};
use crate::modifiers::ModifierStack;
use crate::multires::MultiresStack;
use crate::pbvh::{Pbvh, RayHit};
use crate::ray_bvh::RayBvh;
use crate::remesh;
use crate::sculpt::{BrushAlpha, BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke};
use crate::sculpt_b5::{
    self, BoundaryDeformMode, DyntopoMode, SculptPrimitiveKind, StrokeConfig, StrokeRunner,
    TabletInput,
};
use crate::sculpt_filters::{self, AutoMaskFlags, ClothForceKind, ColorFilterKind, MeshFilterKind};
use crate::sculpt_layers::{self, MeshAudit, SculptLayerStack};
use crate::shapekeys::ShapeKeyStack;
use crate::skin::SkinData;
use crate::skin_rest::Palette;
use crate::subdiv;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};
use crate::uv;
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
    /// For a mesh made from settings, such as a curve or a node graph, how it was moved as a whole since. Moves are in the
    /// vertices, so a mesh made again from changed settings needs this to come back to its place.
    pub placement: Option<[f32; 16]>,
    pub visible: bool,
    pub geom: GeometryStore,
    pub topo: Option<HalfEdgeMesh>,
    pub attrs: AttributeStore,
    pub pbvh: Pbvh,
    pub ray_bvh: RayBvh,
    pub stroke: SculptStroke,
    pub pending_dyntopo_undo: bool,
    /// The mesh as the last stroke left it, which the next dynamic topology stroke takes as its
    /// starting state for undo. Only the focused refine keeps one.
    pub dyntopo_shadow: Option<Box<DyntopoShadow>>,
    /// Set when undoing or redoing a topology-changing stroke dropped the spatial index: the
    /// counts of vertices and triangle corners right after it. While the mesh stays in sculpt mode
    /// with those counts, it has the vertex numbers the index was built on before, and building
    /// the index again keeps them. The change counters cannot tell this: sending the mesh to the
    /// graphics card after such a step raises them.
    pub(crate) numbers_indexed: Option<(usize, usize)>,
    /// What the last remesh leaves for the next one to redo only what changed.
    pub dyna_state: Option<Box<crate::dynamesh::DynaState>>,
    pub stroke_runner: StrokeRunner,
    pub multires: MultiresStack,
    pub sculpt_layers: SculptLayerStack,
    pub shape_keys: ShapeKeyStack,
    pub modifiers: ModifierStack,
    pub skin: SkinData,
    /// The shape of the mesh while a clip is shown on it.
    pub(crate) before_clip: Option<Box<crate::clips::ShapeBeforeClip>>,
    /// The weights of a bone as colours, which are drawn in place of the mesh's own and belong to no file or step.
    pub(crate) weight_colors: Option<Vec<[f32; 4]>>,
    /// Bone group currently represented in `weight_colors`, when synced via `show_weight_preview`.
    weight_preview_group: Option<u16>,
    /// Set when a whole-mesh weight or history edit invalidates `weight_colors`.
    weight_preview_dirty: bool,
    /// Whether the mesh is drawn without its own colours. Belongs to no file or step.
    colors_hidden: bool,
    pub dirty: DirtyTracker,
    pub undo: UndoStack,
    /// The mesh as the edit in progress found it, between `begin_edit` and `end_edit`.
    pub(crate) open_edit: Option<Box<crate::edit_history::OpenEdit>>,
    /// Whether the mesh had creases when the stroke began.
    stroke_found_creases: bool,
    pub material_names: Vec<String>,
    /// The material slots that show only the fronts of their faces.
    pub hidden_backs: crate::hidden_backs::HiddenBacks,
    /// The objects of the file that this mesh was read from, if it had several.
    pub imported_parts: Vec<crate::io_scene::ImportedPart>,
    /// What that file says about the materials.
    pub imported_materials: crate::io_scene::ImportedMaterials,
    pub transform_session: crate::viewport::EditTransformSession,
    pub edit_overlay: crate::viewport::EditOverlayCache,
    pub surface_cache: crate::viewport::SurfaceRenderCache,
    /// What [`Mesh::take_surface_upload`] last handed out.
    pub(crate) surface_upload: crate::surface_upload::SurfaceUpload,
    pub uv_overlay: crate::viewport::UvOverlayCache,
    /// What of the selection was made in the UV view.
    pub(crate) uv_pick: crate::viewport::uv_elements::UvPick,
}

/// Saves the mesh for undo right before a dynamic topology step changes it for the first time in a
/// stroke, or outside a stroke.
#[allow(clippy::too_many_arguments)]
fn save_for_dyntopo_undo(
    label: &'static str,
    stroke: &mut SculptStroke,
    undo: &mut UndoStack,
    pending: &mut bool,
    shadow: &mut Option<Box<DyntopoShadow>>,
    geom: &GeometryStore,
    topo: &Option<HalfEdgeMesh>,
    attrs: &AttributeStore,
) {
    if stroke.active {
        if stroke.dyntopo_snapshot_pushed {
            return;
        }
        // The copy kept from the last stroke is the mesh as this stroke found it. Without one, the
        // mesh is copied and the vertices this stroke already moved are put back.
        let kept = if stroke.shadow_matches { shadow.take() } else { None };
        let (snap_geom, snap_attrs) = match kept {
            Some(kept) => {
                let kept = *kept;
                (kept.geom, kept.attrs)
            }
            None => {
                let mut snap_geom = geom.clone_for_undo();
                stroke.restore_saved_pos_leaves_into(&mut snap_geom);
                (snap_geom, attrs.clone_for_undo())
            }
        };
        undo.push(UndoEntry::FullSnapshot {
            label,
            geom: snap_geom,
            topo: topo.as_ref().map(HalfEdgeMesh::clone_for_undo),
            attrs: snap_attrs,
        });
        stroke.dyntopo_snapshot_pushed = true;
        stroke.dyntopo_snapshot_at = undo.undo_len();
    } else if !*pending {
        undo.push(UndoEntry::snapshot(label, geom, topo.as_ref(), attrs));
        *pending = true;
    }
}

impl Clone for Mesh {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            mode: self.mode,
            transform: self.transform,
            placement: self.placement,
            visible: self.visible,
            geom: self.geom.clone(),
            topo: self.topo.clone(),
            attrs: self.attrs.clone(),
            pbvh: Pbvh::default(),
            ray_bvh: RayBvh::default(),
            stroke: SculptStroke::default(),
            pending_dyntopo_undo: false,
            dyntopo_shadow: None,
            numbers_indexed: None,
            dyna_state: None,
            stroke_runner: StrokeRunner::new(StrokeConfig::default()),
            multires: self.multires.clone(),
            sculpt_layers: self.sculpt_layers.clone(),
            shape_keys: self.shape_keys.clone(),
            modifiers: self.modifiers.clone(),
            skin: self.skin.clone(),
            before_clip: self.before_clip.clone(),
            weight_colors: None,
            weight_preview_group: None,
            weight_preview_dirty: false,
            colors_hidden: self.colors_hidden,
            dirty: DirtyTracker::default(),
            undo: UndoStack::default(),
            open_edit: None,
            stroke_found_creases: false,
            material_names: self.material_names.clone(),
            hidden_backs: self.hidden_backs.clone(),
            imported_parts: self.imported_parts.clone(),
            imported_materials: self.imported_materials.clone(),
            transform_session: crate::viewport::EditTransformSession::default(),
            edit_overlay: crate::viewport::EditOverlayCache::default(),
            surface_cache: crate::viewport::SurfaceRenderCache::default(),
            surface_upload: Default::default(),
            uv_overlay: crate::viewport::UvOverlayCache::default(),
            uv_pick: Default::default(),
        }
    }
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
            placement: None,
            visible: true,
            geom,
            topo,
            attrs,
            pbvh: Pbvh::new(),
            ray_bvh: RayBvh::new(),
            stroke: SculptStroke::default(),
            pending_dyntopo_undo: false,
            dyntopo_shadow: None,
            numbers_indexed: None,
            dyna_state: None,
            stroke_runner: StrokeRunner::new(StrokeConfig::default()),
            multires: MultiresStack::default(),
            sculpt_layers: SculptLayerStack::default(),
            shape_keys: ShapeKeyStack::default(),
            modifiers: ModifierStack::default(),
            skin: SkinData::default(),
            before_clip: None,
            weight_colors: None,
            weight_preview_group: None,
            weight_preview_dirty: false,
            colors_hidden: false,
            dirty,
            undo: UndoStack::default(),
            open_edit: None,
            stroke_found_creases: false,
            material_names: Vec::new(),
            hidden_backs: Default::default(),
            imported_parts: Vec::new(),
            imported_materials: Default::default(),
            transform_session: crate::viewport::EditTransformSession::default(),
            edit_overlay: crate::viewport::EditOverlayCache::default(),
            surface_cache: crate::viewport::SurfaceRenderCache::default(),
            surface_upload: Default::default(),
            uv_overlay: crate::viewport::UvOverlayCache::default(),
            uv_pick: Default::default(),
        }
    }

    /// Pushes a named full-state snapshot onto this mesh's undo stack.
    pub fn push_undo_snapshot(&mut self, label: &'static str) {
        self.undo.push(crate::undo::UndoEntry::snapshot(
            label,
            &self.geom,
            self.topo.as_ref(),
            &self.attrs,
        ));
    }

    /// Computes exact local-space AABB `(min, max)` via Zig SIMD.
    pub fn local_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let vc = self.geom.vertex_count();
        if vc == 0 {
            return ([0.0; 3], [0.0; 3]);
        }
        let r = unsafe {
            crate::zig_ffi::dm_zig_compute_aabb_range(
                self.geom.px.as_ptr(),
                self.geom.py.as_ptr(),
                self.geom.pz.as_ptr(),
                vc,
            )
        };
        ([r.min_x, r.min_y, r.min_z], [r.max_x, r.max_y, r.max_z])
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

    /// Sizes the attributes to the elements of the mesh. Values held per triangle corner stay as they are:
    /// the topology counts its corners otherwise.
    pub fn fit_attributes(&mut self) {
        let Some(topo) = &self.topo else { return };
        let corners = self.geom.tri_indices.len();
        let kept: Vec<_> = self
            .attrs
            .columns
            .extract_if(.., |(domain, _), column| *domain == AttrDomain::Corner && column.len() == corners)
            .collect();
        self.attrs.resize_domains(self.geom.vertex_count(), topo.total_edge_slots(), topo.total_face_slots(), corners.max(topo.total_corner_slots()));
        self.attrs.columns.extend(kept);
    }

    /// Ensures the compact Half-Edge + Radial topology is materialized (lazy promotion for Edit Mode).
    /// Preserves quad & n-gon faces recorded in `geom.tri_to_face` instead of shattering them into triangles!
    pub fn ensure_topology(&mut self) -> &mut HalfEdgeMesh {
        if self.topo.is_none() {
            let untouched_edit = self.open_edit_is_untouched();
            let t = if let Some(faces) = PolygonFaces::of(&self.geom) {
                let t = HalfEdgeMesh::from_polygons(self.geom.vertex_count(), &faces.offsets, &faces.verts);
                self.renumber_faces(faces.tri_to_face, &faces.old_ids);
                t
            } else {
                if self.geom.tri_to_face.len() == self.geom.tri_count() {
                    let old_ids = self.geom.tri_to_face.clone();
                    self.renumber_faces((0..old_ids.len() as u32).collect(), &old_ids);
                }
                HalfEdgeMesh::from_triangles(self.geom.vertex_count(), &self.geom.tri_indices)
            };
            self.topo = Some(t);
            self.fit_attributes();
            if untouched_edit {
                self.renew_open_edit();
            }
        }
        self.topo.as_mut().unwrap()
    }

    /// A copy of the shape and attributes with a topology, if this mesh has faces that only their numbers tell from triangles.
    pub(crate) fn with_polygons(&self) -> Option<Self> {
        if self.topo.is_some() {
            return None;
        }
        PolygonFaces::of(&self.geom)?;
        let mut copy = Self::from_parts(self.name.clone(), self.geom.clone(), None);
        copy.attrs = self.attrs.clone();
        copy.transform = self.transform;
        copy.visible = self.visible;
        copy.mode = self.mode;
        copy.material_names = self.material_names.clone();
        copy.hidden_backs = self.hidden_backs.clone();
        copy.ensure_topology();
        Some(copy)
    }

    /// Gives the triangles the face numbers of a topology that is being built, and moves what the
    /// faces carry along: dynamic topology leaves gaps in the numbers and breaks up faces, while a
    /// topology numbers its faces without gaps.
    fn renumber_faces(&mut self, tri_to_face: Vec<u32>, old_ids: &[u32]) {
        if self.geom.tri_to_face == tri_to_face {
            return;
        }
        self.keep_history_across_renumbering(UndoStack::next_names_faces);
        self.geom.tri_to_face = tri_to_face;
        self.attrs.permute_faces(old_ids);
        self.dyntopo_shadow = None;
    }

    /// Ensures the Morton-sorted spatial PBVH is built and ready for sculpting or raycasting.
    /// When multiresolution is active, preserves hierarchical vertex indexing (`morton_reorder = false`).
    /// Sculpt layers, shape keys and the rest pose of a skin hold a value per vertex too, so the numbers stay with them as well.
    pub fn ensure_pbvh(&mut self, morton_reorder: bool) {
        if !self.pbvh.valid {
            // A mesh that the history just gave back was sorted when the index was last built on
            // it, and its leaves are the ranges of vertices they were then. Sorting it again would
            // gain nothing and would cost the sort and the whole copies that keep the history right.
            let keeps_numbers = self.has_indexed_numbers();
            self.numbers_indexed = None;
            let do_morton = morton_reorder
                && !self.multires.is_active()
                && !self.sculpt_layers.is_active()
                && !self.shape_keys.is_active()
                && self.skin.rest_px.is_empty()
                && !keeps_numbers;
            let untouched_edit = do_morton && self.open_edit_is_untouched();
            if do_morton && !self.stroke.active {
                self.keep_history_across_renumbering(UndoStack::next_names_vertices);
            }
            self.pbvh.build(
                &mut self.geom,
                self.topo.as_mut(),
                &mut self.attrs,
                do_morton,
            );
            if do_morton {
                self.ray_bvh.invalidate();
                self.weight_preview_dirty = true;
                self.dirty.mark_all_dirty(self.geom.vertex_count() as u32);
            }
            if untouched_edit {
                self.renew_open_edit();
            }
        }
    }

    /// Building the spatial index renumbers the vertices, and no step of the history records
    /// that. A step that puts back positions or parts of arrays names vertices by the numbers they
    /// had, and would put them on other vertices afterwards. So the step next to undo and the step
    /// next to redo each become a whole copy of the mesh on their far side: the mesh takes that step
    /// for real, is copied, and comes back. The steps beyond them follow from those copies.
    fn keep_history_across_renumbering(&mut self, names_numbers: fn(&UndoStack, bool) -> bool) {
        self.undo.forget_cleared();
        // Every step taken below is taken back, so an index of the mesh stays right.
        let pbvh = std::mem::take(&mut self.pbvh);
        for redo in [false, true] {
            if !names_numbers(&self.undo, redo) {
                continue;
            }
            let step = |mesh: &mut Self, redo: bool| {
                let (geom, topo, attrs, pbvh, dirty) = (&mut mesh.geom, &mut mesh.topo, &mut mesh.attrs, &mut mesh.pbvh, &mut mesh.dirty);
                if redo { mesh.undo.redo(geom, topo, attrs, pbvh, dirty) } else { mesh.undo.undo(geom, topo, attrs, pbvh, dirty) }
            };
            if !step(self, redo) {
                continue;
            }
            let far_side = (self.geom.clone_for_undo(), self.topo.clone(), self.attrs.clone_for_undo());
            step(self, !redo);
            self.undo.replace_next_with_snapshot(redo, far_side.0, far_side.1, far_side.2);
        }
        self.pbvh = pbvh;
        self.ray_bvh.invalidate();
    }

    /// Switches editing mode, lazily preparing the required acceleration structure.
    pub fn set_mode(&mut self, mode: MeshMode) {
        if self.stroke.active {
            self.stroke.end(&mut self.undo);
        }
        let came_from = self.mode;
        self.mode = mode;
        if mode != MeshMode::Sculpt {
            self.dyntopo_shadow = None;
            self.numbers_indexed = None;
        }
        match mode {
            MeshMode::Edit => {
                self.ensure_topology();
                self.ensure_ray_bvh();
            }
            MeshMode::Sculpt | MeshMode::Paint | MeshMode::WeightPaint => {
                self.ensure_pbvh(true);
                // The table of triangles around vertices makes plain brush steps faster, and a
                // dynamic topology step puts it out of date. The app sets sculpt mode before every
                // stroke: a mesh that is in sculpt mode already must not pay for the whole table
                // there, since a dynamic topology stroke never reads it. Brushes that need it build
                // it, the others work without it, and the end of a plain stroke builds it.
                if !(mode == MeshMode::Sculpt && came_from == MeshMode::Sculpt) {
                    self.geom.ensure_vert_tris();
                }
            }
            MeshMode::Object | MeshMode::UvEdit => {}
        }
    }

    // --- Raycasting (AVX2 BVH4 + 8-wide TriPacket8) ---

    pub fn ensure_ray_bvh(&mut self) {
        if !self.ray_bvh.valid
            || self.ray_bvh.built_geom_gen != self.dirty.geometry_generation
            || self.ray_bvh.built_topo_gen != self.dirty.topology_generation
        {
            self.ray_bvh.build(&self.geom);
            self.ray_bvh.built_geom_gen = self.dirty.geometry_generation;
            self.ray_bvh.built_topo_gen = self.dirty.topology_generation;
        }
    }

    /// The first face that a ray meets and that shows from there: see [`Self::hidden_backs`].
    pub fn raycast(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<RayHit> {
        if (self.mode == MeshMode::Sculpt || self.stroke.active)
            && self.pbvh.valid
            && !self.pbvh.leaves.is_empty()
        {
            return self.hidden_backs.first_shown(&self.geom, &self.attrs, origin, dir, t_max, |from, t_max| {
                self.pbvh.raycast(&self.geom, from, dir, t_max)
            });
        }
        self.ensure_ray_bvh();
        self.raycast_shown(origin, dir, t_max)
    }

    /// As [`Self::raycast`], with the tree as it is.
    pub(crate) fn raycast_shown(&self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<RayHit> {
        self.hidden_backs.first_shown(&self.geom, &self.attrs, origin, dir, t_max, |from, t_max| {
            self.ray_bvh.raycast(&self.geom, from, dir, t_max)
        })
    }

    // --- Sculpting ---

    pub fn begin_sculpt_stroke(&mut self, kind: BrushKind, start_center: [f32; 3]) {
        self.ensure_pbvh(true);
        self.stroke.begin(kind, start_center);
        self.stroke_found_creases = !self.shades_smooth();
        if self.pending_dyntopo_undo {
            self.stroke.dyntopo_snapshot_pushed = true;
            self.stroke.dyntopo_snapshot_at = self.undo.undo_len();
            self.pending_dyntopo_undo = false;
        }
        self.stroke.shadow_matches =
            self.dyntopo_shadow.as_ref().is_some_and(|shadow| shadow.matches(&self.geom, &self.dirty));
        // In this crate's tests, a copy that the counters call up to date is compared in full.
        #[cfg(test)]
        if let Some(shadow) = self.dyntopo_shadow.as_ref().filter(|_| self.stroke.shadow_matches) {
            assert!(
                crate::mesh_delta::same_mesh_state(&self.geom, &self.attrs, &shadow.geom, &shadow.attrs),
                "the copy kept for dynamic topology undo differs from the mesh though nothing was marked changed"
            );
        }
    }

    pub fn sculpt_dab(
        &mut self,
        center: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
    ) -> DabResult {
        if matches!(params.kind, BrushKind::Simplify | BrushKind::Remesh) {
            return self.apply_detail_dab(center, params);
        }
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
        if matches!(params.kind, BrushKind::Simplify | BrushKind::Remesh) {
            return self.apply_detail_dab(target_center, params);
        }
        self.ensure_pbvh(true);
        let r = self.stroke.stroke_to(
            &mut self.geom,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            target_center,
            normal_hint,
            params,
            spacing_ratio,
        );
        if r.modified_vertices > 0 {
            self.ray_bvh.invalidate();
        }
        r
    }

    /// Replaces the whole-mesh snapshot that a dynamic topology stroke left on top of the undo stack
    /// by the parts of it that differ from the mesh, and keeps the snapshot, made equal to the mesh,
    /// as the starting state of the next such stroke.
    fn keep_what_the_stroke_changed(&mut self) {
        let Some((label, mut then_geom, then_topo, mut then_attrs)) = self.undo.take_last_snapshot() else {
            return;
        };
        #[cfg(test)]
        let then = (then_geom.clone(), then_topo.clone(), then_attrs.clone());
        let delta = MeshDelta::between(&self.geom, &self.attrs, &then_geom, &then_attrs, then_topo);
        delta.sync(&self.geom, &self.attrs, &mut then_geom, &mut then_attrs);
        // In this crate's tests every stroke is undone and redone on a copy, and compared with the
        // snapshot that the delta stands for.
        #[cfg(test)]
        {
            use crate::mesh_delta::same_mesh_state;
            assert!(same_mesh_state(&self.geom, &self.attrs, &then_geom, &then_attrs), "the kept copy must equal the mesh");
            let (mut geom, mut topo, mut attrs) = (self.geom.clone(), self.topo.clone(), self.attrs.clone());
            let mut delta = delta.clone();
            delta.swap(&mut geom, &mut topo, &mut attrs);
            assert!(same_mesh_state(&geom, &attrs, &then.0, &then.2), "undoing the delta must give the snapshot");
            assert_eq!(topo.is_some(), then.1.is_some(), "with its half-edge topology");
            delta.swap(&mut geom, &mut topo, &mut attrs);
            assert!(same_mesh_state(&geom, &attrs, &self.geom, &self.attrs), "redoing it must give the mesh back");
        }
        self.undo.put_back(UndoEntry::MeshDelta { label, delta: Box::new(delta) });
        // Packing the vertices the stroke added counts as a change. It is done here, before the
        // counters are read, so that the next frame's packing leaves them alone.
        self.sync_moonshine_render_buffer();
        self.dyntopo_shadow = Some(Box::new(DyntopoShadow::new(then_geom, then_attrs, &self.dirty)));
    }

    pub fn end_sculpt_stroke(&mut self) {
        self.pending_dyntopo_undo = false;
        let was_active = self.stroke.active;
        let steps_before = self.undo.position();
        let changed_topology = was_active && self.stroke.dyntopo_snapshot_pushed;
        let snapshot_at = if changed_topology { self.stroke.dyntopo_snapshot_at } else { 0 };
        if self.stroke.kind == Some(BrushKind::FaceSet) {
            self.note_attributes_changed();
        }
        self.stroke.end(&mut self.undo);
        let recorded_layer = self.sculpt_layers.active_layer.filter(|_| was_active && self.sculpt_layers.is_active());
        if remesh::dyntopo_refine() == remesh::DyntopoRefine::Focused {
            if snapshot_at != 0 && self.undo.undo_len() == snapshot_at {
                self.keep_what_the_stroke_changed();
            } else if was_active && self.dyntopo_shadow.is_some() {
                self.sync_moonshine_render_buffer();
                let keep = self.dyntopo_shadow.as_mut().is_some_and(|shadow| shadow.refresh(&self.geom, &self.attrs, &self.dirty));
                if !keep {
                    self.dyntopo_shadow = None;
                }
            }
        } else {
            self.dyntopo_shadow = None;
        }
        if self.undo.position() != steps_before {
            self.undo.note_layer(recorded_layer);
        }
        if self.stroke_found_creases && self.shades_smooth() && (changed_topology || self.undo.position() != steps_before) {
            self.undo.note_smoothed();
        }
        self.stroke_found_creases = false;
        if self.multires.is_active() {
            self.multires.sync_from_active_geom(&self.geom);
        }
        // A plain stroke that had to work without the table of triangles around vertices builds it
        // now that the pen is lifted, for the strokes after it. A stroke that changed the topology
        // leaves it alone: the next such stroke would only put it out of date again.
        if was_active && !changed_topology && self.mode == MeshMode::Sculpt {
            self.geom.ensure_vert_tris();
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

    pub fn set_mask_enabled(&mut self, enabled: bool) {
        if self.attrs.is_mask_enabled() != enabled {
            self.attrs.set_mask_enabled(enabled);
            self.dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::MASK, None);
        }
    }

    pub fn is_mask_enabled(&self) -> bool {
        self.attrs.is_mask_enabled()
    }

    // --- Remeshing, Dyntopo, Decimation & Multiresolution ---

    /// Rebuilds the mesh as even quads of about `voxel_size`. Runs the engine that
    /// [`crate::dynamesh::remesh_engine`] names.
    pub fn voxel_remesh(&mut self, voxel_size: f32, smooth_iterations: u32) -> EditResult {
        if crate::dynamesh::remesh_engine() == crate::dynamesh::RemeshEngine::Rays {
            let params = crate::dynamesh::DynaMeshParams {
                size: crate::dynamesh::DynaSize::EdgeLength(voxel_size),
                smooth_iterations,
                ..Default::default()
            };
            return match self.dynamesh(&params, None) {
                Ok(report) => report.result,
                Err(_) => crate::dynamesh::unchanged(&self.geom, &self.topo),
            };
        }
        self.with_layers_following(|mesh| {
            let generation = mesh.dirty.topology_generation;
            let (geom, topo, attrs, pbvh, dirty) = (&mut mesh.geom, &mut mesh.topo, &mut mesh.attrs, &mut mesh.pbvh, &mut mesh.dirty);
            let result = remesh::voxel_remesh(geom, topo, attrs, pbvh, dirty, Some(&mut mesh.undo), voxel_size, smooth_iterations);
            mesh.ray_bvh.invalidate();
            let same = mesh.dirty.topology_generation == generation;
            (result, if same { crate::dynamesh::Outcome::Same } else { crate::dynamesh::Outcome::New })
        })
    }

    /// Rebuilds the mesh as even quads on a lattice fixed in space. One undo step. On an error the
    /// mesh is untouched.
    pub fn dynamesh(
        &mut self,
        params: &crate::dynamesh::DynaMeshParams,
        job: Option<&crate::dynamesh::JobControl>,
    ) -> Result<crate::dynamesh::DynaMeshReport, crate::dynamesh::DynaMeshError> {
        self.dynamesh_with_layers(params, job, &mut [])
    }

    /// [`Self::dynamesh`] that also gives the mesh a new UV layout and moves the painted layers of
    /// `paint` to it. That is one step of the stack's own history, to be undone together with the
    /// remesh.
    pub fn dynamesh_painted(
        &mut self,
        params: &crate::dynamesh::DynaMeshParams,
        job: Option<&crate::dynamesh::JobControl>,
        paint: &mut crate::material_layers::MaterialLayerStack,
    ) -> Result<crate::dynamesh::DynaMeshReport, crate::dynamesh::DynaMeshError> {
        self.dynamesh_with_stacks(params, job, &mut [crate::slot_part::SlotPaint { slot: None, stack: paint }])
    }

    /// [`Self::dynamesh_painted`] for a mesh with several sets of layers. All move to the same new UV layout.
    pub fn dynamesh_with_stacks(
        &mut self,
        params: &crate::dynamesh::DynaMeshParams,
        job: Option<&crate::dynamesh::JobControl>,
        paint: &mut [crate::slot_part::SlotPaint],
    ) -> Result<crate::dynamesh::DynaMeshReport, crate::dynamesh::DynaMeshError> {
        let report = self.dynamesh_with_layers(params, job, paint)?;
        if report.paint.transferred {
            for layers in paint {
                layers.on_surface(self, |stack, mesh| {
                    stack.sync_uv_gutter(mesh);
                    stack.bake_mesh_maps_again(mesh);
                });
            }
        }
        Ok(report)
    }

    fn dynamesh_with_layers(
        &mut self,
        params: &crate::dynamesh::DynaMeshParams,
        job: Option<&crate::dynamesh::JobControl>,
        paint: &mut [crate::slot_part::SlotPaint],
    ) -> Result<crate::dynamesh::DynaMeshReport, crate::dynamesh::DynaMeshError> {
        self.with_layers_following(|mesh| {
            let done = crate::dynamesh::dynamesh_painted(
                &mut mesh.geom,
                &mut mesh.topo,
                &mut mesh.attrs,
                &mut mesh.pbvh,
                &mut mesh.dirty,
                Some(&mut mesh.undo),
                Some(&mut mesh.dyna_state),
                params,
                job,
                paint,
            );
            let same = done.as_ref().map_or(true, |report| report.incremental && report.redone == [0; 3]);
            if done.is_ok() {
                mesh.ray_bvh.invalidate();
            }
            (done, if same { crate::dynamesh::Outcome::Same } else { crate::dynamesh::Outcome::New })
        })
    }

    /// Whether something beside the attributes holds a value for each vertex: multires levels, sculpt
    /// layers or shape keys. Dynamic topology would leave those behind, so it does not run on the mesh.
    pub fn keeps_topology(&self) -> bool {
        self.multires.fits(&self.geom)
            || self.sculpt_layers.fits(&self.geom)
            || (!self.shape_keys.keys.is_empty() && self.shape_keys.basis_px.len() == self.geom.vertex_count())
    }

    /// A dab of a brush that changes only the detail: Simplify or Remesh, on every side of the symmetry.
    fn apply_detail_dab(&mut self, center: [f32; 3], params: BrushParams) -> DabResult {
        if self.keeps_topology() {
            return DabResult::default();
        }
        let target_edge = if params.secondary > 0.0 {
            params.secondary
        } else {
            (params.radius * (0.25 + 0.35 * params.strength.clamp(0.05, 1.0))).max(0.02)
        };
        let mut ops = 0;
        for center in crate::sculpt::symmetry_centers(&params, self.stroke.sym_origin, center) {
            if !self.pbvh.valid && self.geom.tri_count() >= 512 {
                self.ensure_pbvh(true);
            }
            let undo = &mut self.undo;
            let stroke = &mut self.stroke;
            let pending_dyntopo = &mut self.pending_dyntopo_undo;
            let shadow = &mut self.dyntopo_shadow;
            let (geom, topo, attrs, pbvh, dirty) = (&mut self.geom, &mut self.topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty);
            ops += if params.kind == BrushKind::Remesh {
                remesh::dyntopo_remesh_in_sphere_with_hook(geom, topo, attrs, pbvh, dirty, center, params.radius, target_edge, |g, t, a| {
                    save_for_dyntopo_undo("Remesh Stroke", stroke, undo, pending_dyntopo, shadow, g, t, a);
                })
            } else {
                remesh::dyntopo_simplify_in_sphere_with_hook(geom, topo, attrs, pbvh, dirty, center, params.radius, target_edge, |g, t, a| {
                    save_for_dyntopo_undo("Simplify Stroke", stroke, undo, pending_dyntopo, shadow, g, t, a);
                })
            };
        }
        if ops > 0 {
            self.ray_bvh.invalidate();
            self.stroke.on_topology_changed();
        }
        DabResult {
            modified_vertices: ops,
            ..DabResult::default()
        }
    }

    pub fn dyntopo_refine_in_sphere(&mut self, center: [f32; 3], radius: f32, detail_size: f32) -> u32 {
        self.dyntopo_in_sphere(center, radius, detail_size, true)
    }

    /// Cuts the triangles inside the sphere down to `detail_size` as a stroke goes, and leaves a mesh that
    /// is finer than that as fine as it is.
    pub fn dyntopo_raise_in_sphere(&mut self, center: [f32; 3], radius: f32, detail_size: f32) -> u32 {
        self.dyntopo_in_sphere(center, radius, detail_size, false)
    }

    fn dyntopo_in_sphere(&mut self, center: [f32; 3], radius: f32, detail_size: f32, coarsens: bool) -> u32 {
        if self.keeps_topology() {
            return 0;
        }
        if !self.pbvh.valid && self.geom.tri_count() >= 512 {
            self.ensure_pbvh(true);
        }
        // Lazily capture ONE pre-dyntopo FullSnapshot per stroke ONLY when a topology mutation occurs!
        let undo = &mut self.undo;
        let stroke = &mut self.stroke;
        let pending_dyntopo = &mut self.pending_dyntopo_undo;
        let shadow = &mut self.dyntopo_shadow;
        let ops = remesh::dyntopo_refine_in_sphere_with_hook(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            center,
            radius,
            detail_size,
            coarsens,
            |g, t, a| save_for_dyntopo_undo("Sculpt Stroke", stroke, undo, pending_dyntopo, shadow, g, t, a),
        );
        if ops > 0 {
            self.ray_bvh.invalidate();
            self.stroke.on_topology_changed();
        }
        ops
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

    /// The multires levels that can be switched to: none once another operation has changed the
    /// topology.
    pub fn multires_level_count(&self) -> u32 {
        if self.multires.fits(&self.geom) { self.multires.level_count() } else { 0 }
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
        self.ensure_topology();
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

    /// Exact shape-preserving linear / simple subdivision (splits every face at exact edge/face midpoints
    /// without rounding or shrinking the mesh — a Cube stays a sharp Cube!).
    pub fn subdivide_simple(&mut self, levels: u32) -> EditResult {
        self.ensure_topology();
        self.ray_bvh.invalidate();
        subdiv::subdivide_simple(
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
        self.ray_bvh.invalidate();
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

    pub fn bridge_selected_edge_loops(&mut self, segments: u32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_ops::bridge_selected_edge_loops(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            segments,
        )
    }

    pub fn tris_to_quads(&mut self, max_angle_rad: f32) -> EditResult {
        self.ray_bvh.invalidate();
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
        let before = (self.follows_whole_moves() && self.moves_as_a_whole()).then(|| Box::new(MeshExtras::of(self)));
        let count = edit_ops::transform_selected_mat4(
            &mut self.geom,
            self.topo.as_ref(),
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            mat4,
        );
        if count > 0 {
            self.ray_bvh.invalidate();
            if let Some(before) = before {
                self.follow_whole_move(mat4);
                self.undo.put_extras_of_last_step(true, before);
            }
        }
        count
    }

    /// Whether the mesh holds something beside its vertices that moves when it moves as a whole.
    pub(crate) fn follows_whole_moves(&self) -> bool {
        self.shape_keys.is_active() || self.placement.is_some()
    }

    pub(crate) fn follow_whole_move(&mut self, matrix: &[f32; 16]) {
        if self.shape_keys.is_active() {
            self.shape_keys.transform(matrix);
        }
        if let Some(placement) = &mut self.placement {
            let before = *placement;
            for (i, value) in placement.iter_mut().enumerate() {
                let (column, row) = (i / 4 * 4, i % 4);
                *value = (0..4).map(|k| matrix[k * 4 + row] * before[column + k]).sum();
            }
        }
    }

    /// Takes the shape that its settings now give, and puts it where the mesh was moved to.
    pub fn replace_generated(&mut self, generated: Self) {
        self.geom = generated.geom;
        self.topo = generated.topo;
        self.attrs = generated.attrs;
        let placement = *self.placement.get_or_insert(Self::IDENTITY_MAT4);
        if placement != Self::IDENTITY_MAT4 {
            let geom = &mut self.geom;
            for v in 0..geom.vertex_count() {
                let p = [geom.px[v], geom.py[v], geom.pz[v]];
                let at = |row: usize| placement[row] * p[0] + placement[4 + row] * p[1] + placement[8 + row] * p[2] + placement[12 + row];
                (geom.px[v], geom.py[v], geom.pz[v]) = (at(0), at(1), at(2));
            }
            geom.recompute_normals_full();
            geom.recompute_aabb();
        }
        self.dyna_state = None;
        self.pbvh.invalidate();
        self.ray_bvh.invalidate();
        self.surface_cache.invalidate();
        self.dirty.mark_all_dirty(self.geom.vertex_count() as u32);
    }

    /// A copy of the shape and attributes alone, for a mesh to be made from.
    pub fn bare_copy(&self) -> Self {
        let mut copy = Self::from_parts(
            self.name.clone(),
            self.geom.clone_for_undo(),
            self.topo.as_ref().map(HalfEdgeMesh::clone_for_undo),
        );
        copy.attrs = self.attrs.clone_for_undo();
        copy.material_names = self.material_names.clone();
        copy.hidden_backs = self.hidden_backs.clone();
        copy
    }

    /// Whether nothing is selected, so that a transform moves every vertex.
    fn moves_as_a_whole(&self) -> bool {
        crate::edit::collect_selected_vertices(self.geom.vertex_count(), self.topo.as_ref(), &self.attrs).is_empty()
    }

    pub fn proportional_translate(
        &mut self,
        delta: [f32; 3],
        radius: f32,
        falloff: FalloffCurve,
        connected_only: bool,
    ) -> u32 {
        // A drag is one step, which its session records when it ends.
        let mut step = UndoStack::default();
        let dragged = self.transform_session.active;
        let moved = edit_ops::proportional_translate(
            &mut self.geom,
            self.topo.as_ref(),
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(if dragged { &mut step } else { &mut self.undo }),
            delta,
            radius,
            falloff,
            connected_only,
        );
        if let Some(UndoEntry::VertexPositionsDelta { verts, positions, .. }) = step.take_last() {
            self.transform_session.note_soft(self.geom.vertex_count(), &verts, &positions);
        }
        moved
    }

    pub fn select_more_vertices(&mut self) -> u32 {
        let n = edit_ops::select_more_vertices(&mut self.geom, &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_less_vertices(&mut self) -> u32 {
        let n = edit_ops::select_less_vertices(&mut self.geom, &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_shortest_path(&mut self, start_vert: u32, end_vert: u32) -> Vec<u32> {
        let r = edit_ops::select_shortest_path(&mut self.geom, &mut self.attrs, start_vert, end_vert);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_boundary_edges(&mut self) -> u32 {
        self.ensure_topology();
        let n = edit_ops::select_boundary_edges(self.topo.as_ref().unwrap(), &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_non_manifold_edges(&mut self) -> u32 {
        self.ensure_topology();
        let n = edit_ops::select_non_manifold_edges(self.topo.as_ref().unwrap(), &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn mark_sharp_by_angle(&mut self, angle_rad: f32) -> u32 {
        self.ensure_topology();
        let n = edit_ops::mark_sharp_by_angle(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, angle_rad);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_coplanar_faces(&mut self, seed_face: u32, max_angle_rad: f32) -> u32 {
        self.ensure_topology();
        let n = edit_ops::select_coplanar_faces(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, seed_face, max_angle_rad);
        self.dirty.attribute_generation += 1;
        n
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
            None,
        )
    }

    pub fn set_auto_mask_flags(&mut self, flags: AutoMaskFlags) {
        self.stroke.auto_mask_flags = flags;
    }

    pub fn auto_mask_flags(&self) -> AutoMaskFlags {
        self.stroke.auto_mask_flags
    }

    pub fn apply_color_filter(&mut self, kind: ColorFilterKind, param: [f32; 4], strength: f32) -> u32 {
        self.undo.push(crate::undo::UndoEntry::snapshot("Color Filter", &self.geom, None, &self.attrs));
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
        let n = edit_advanced::select_edge_ring(self.topo.as_ref().unwrap(), &mut self.attrs, start_edge);
        self.dirty.attribute_generation += 1;
        n
    }

    pub fn select_faces_by_sides(&mut self, min_sides: u32, max_sides: u32) -> u32 {
        self.ensure_topology();
        let n = edit_advanced::select_faces_by_sides(self.topo.as_ref().unwrap(), &mut self.attrs, min_sides, max_sides);
        self.dirty.attribute_generation += 1;
        n
    }

    pub fn checker_deselect_vertices(&mut self, nth: u32) -> u32 {
        let n = edit_advanced::checker_deselect_vertices(&mut self.attrs, nth);
        self.dirty.attribute_generation += 1;
        n
    }

    pub fn evaluate_modifiers(&self) -> Mesh {
        self.modifiers.evaluate(self)
    }

    // --- Undo / Redo ---

    /// Whether the mesh has the vertex numbers of a spatial index: one that is built, or one that a
    /// step of the history dropped with nothing changing the topology since.
    fn index_and_numbering(&self) -> bool {
        self.pbvh.valid || self.has_indexed_numbers()
    }

    /// Whether a step of the history left the mesh with the vertex numbers of the index it dropped.
    fn has_indexed_numbers(&self) -> bool {
        self.numbers_indexed == Some((self.geom.vertex_count(), self.geom.tri_indices.len()))
    }

    /// After a step of the history: a topology-changing stroke kept as what it changed gives the
    /// mesh exactly as it was on its other side, numbers included, and the index was in use there.
    fn note_numbering_after_history_step(&mut self, indexed_before: bool, stroke_delta: bool) {
        self.numbers_indexed = (indexed_before && stroke_delta && !self.pbvh.valid && self.mode == MeshMode::Sculpt)
            .then_some((self.geom.vertex_count(), self.geom.tri_indices.len()));
    }

    pub fn undo(&mut self) -> bool {
        self.undo.forget_cleared();
        self.step_history(false)
    }

    pub fn redo(&mut self) -> bool {
        self.undo.forget_cleared();
        self.step_history(true)
    }

    pub(crate) fn step_history(&mut self, redo: bool) -> bool {
        self.weight_preview_dirty = true;
        self.pending_dyntopo_undo = false;
        if self.stroke.active {
            self.stroke.end(&mut self.undo);
        }
        let before = self.index_and_numbering();
        let stroke_delta = self.undo.next_is_delta(redo);
        let (geom, topo, attrs, pbvh, dirty) = (&mut self.geom, &mut self.topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty);
        let ok = if redo { self.undo.redo(geom, topo, attrs, pbvh, dirty) } else { self.undo.undo(geom, topo, attrs, pbvh, dirty) };
        if ok {
            self.ray_bvh.invalidate();
            self.note_numbering_after_history_step(before, stroke_delta);
            self.finish_history_step(redo);
        }
        ok
    }

    // --- Skinning & Rigging ---

    pub fn capture_skin_rest_pose(&mut self) {
        self.skin.capture_rest_pose(&self.geom);
    }

    /// Poses the mesh from its shape at rest. What was sculpted or moved since the last pose is kept.
    pub fn evaluate_skin_lbs(&mut self, bones: &[BoneMat3x4]) -> bool {
        self.end_clip();
        self.skin.take_in_edits(&self.geom, &self.attrs);
        let posed = self.skin.evaluate_lbs(&mut self.geom, &self.attrs, &mut self.dirty, bones);
        self.finish_pose(posed.then(|| Palette::Linear(bones.to_vec())))
    }

    /// As [`Self::evaluate_skin_lbs`], with dual quaternions, which keep the volume at a joint.
    pub fn evaluate_skin_dqs(&mut self, bones: &[DualQuat]) -> bool {
        self.end_clip();
        self.skin.take_in_edits(&self.geom, &self.attrs);
        let posed = self.skin.evaluate_dqs(&mut self.geom, &self.attrs, &mut self.dirty, bones);
        self.finish_pose(posed.then(|| Palette::Dual(bones.to_vec())))
    }

    fn finish_pose(&mut self, palette: Option<Palette>) -> bool {
        let Some(palette) = palette else { return false };
        self.skin.note_posed(&self.geom, palette);
        self.pbvh.invalidate();
        self.ray_bvh.invalidate();
        true
    }

    /// Poses the mesh with bendy bones. They bend each vertex on its own, so later edits can't be brought back to rest.
    pub fn deform_with_bendy_bones(&mut self, skeleton: &crate::rigging::Skeleton) -> bool {
        self.skin.take_in_edits(&self.geom, &self.attrs);
        let pose = skeleton.evaluate();
        if !skeleton.deform_mesh_with_bbones(&pose, &self.skin, &mut self.geom, &self.attrs, &mut self.dirty) {
            return false;
        }
        self.skin.posed = None;
        self.pbvh.invalidate();
        self.ray_bvh.invalidate();
        true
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

    // --- Blender 5 Sculpt Mode, Multires, Fairing, Face Sets & Gestures ---

    pub fn sculpt_scene_project_dab(
        &mut self,
        target: &Mesh,
        center: [f32; 3],
        project_dir: [f32; 3],
        params: BrushParams,
        max_dist: f32,
    ) -> DabResult {
        let mut tmp_bvh;
        let bvh_ref = if target.ray_bvh.valid {
            &target.ray_bvh
        } else {
            tmp_bvh = RayBvh::new();
            tmp_bvh.build(&target.geom);
            &tmp_bvh
        };
        self.ensure_pbvh(false);
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_scene_project_dab(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            &target.geom,
            bvh_ref,
            center,
            project_dir,
            params,
            max_dist,
        )
    }

    pub fn sculpt_multi_plane_scrape_dab(
        &mut self,
        center: [f32; 3],
        normal: [f32; 3],
        stroke_dir: [f32; 3],
        plane_angle_rad: f32,
        params: BrushParams,
    ) -> DabResult {
        self.ensure_pbvh(false);
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_multi_plane_scrape_dab(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            center,
            normal,
            stroke_dir,
            plane_angle_rad,
            params,
            None,
        )
    }

    pub fn sculpt_simplify_dab(&mut self, center: [f32; 3], radius: f32, detail_size: f32) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_simplify_dab(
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

    pub fn sculpt_add_primitive(
        &mut self,
        kind: SculptPrimitiveKind,
        center: [f32; 3],
        size: f32,
        subdivisions: u32,
    ) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_add_primitive(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            kind,
            center,
            size,
            subdivisions,
        )
    }

    /// Evaluates a Blender 5 tablet stroke step (stabilizer, pressure curves, jitter, rake, live per-dab Dyntopo).
    pub fn sculpt_stroke_tablet_to(
        &mut self,
        target: [f32; 3],
        normal_hint: [f32; 3],
        params: BrushParams,
        tablet: TabletInput,
    ) -> DabResult {
        let dabs = self.stroke_runner.advance(target, params, tablet);
        let dyntopo_mode = self.stroke_runner.config.dyntopo_mode;
        let dyntopo_detail = self.stroke_runner.config.dyntopo_detail_size;
        let mut total = DabResult {
            touched_leaves: 0,
            modified_vertices: 0,
        };
        for (pos, eff_params, _angle) in dabs {
            if dyntopo_mode != DyntopoMode::Disabled && dyntopo_detail > 1e-5 {
                self.dyntopo_refine_in_sphere(pos, eff_params.radius, dyntopo_detail);
                self.set_mode(MeshMode::Sculpt);
            }
            let r = self.sculpt_dab(pos, normal_hint, eff_params);
            total.touched_leaves += r.touched_leaves;
            total.modified_vertices += r.modified_vertices;
        }
        total
    }

    pub fn sculpt_pose_ik_chain(
        &mut self,
        origin: [f32; 3],
        target: [f32; 3],
        radius: f32,
        segments: u32,
        strength: f32,
    ) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_pose_ik_chain(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            origin,
            target,
            radius,
            segments,
            strength,
        )
    }

    pub fn sculpt_boundary_deform(
        &mut self,
        center: [f32; 3],
        normal: [f32; 3],
        drag_delta: [f32; 3],
        radius: f32,
        strength: f32,
        mode: BoundaryDeformMode,
    ) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5::sculpt_boundary_deform(
            &mut self.geom,
            &self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            center,
            normal,
            drag_delta,
            radius,
            strength,
            mode,
        )
    }

    /// Copies of the mesh, such as the one kept for undoing dynamic topology, go by this count.
    fn note_attributes_changed(&mut self) {
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
    }

    pub fn face_set_init_from_loose_parts(&mut self) -> u32 {
        self.note_attributes_changed();
        face_sets::from_loose_parts(&self.geom, &mut self.attrs)
    }

    pub fn face_set_init_from_sharp_edges(&mut self) -> u32 {
        self.note_attributes_changed();
        self.ensure_topology();
        face_sets::from_edge_boundaries(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, false)
    }

    pub fn face_set_init_from_uv_seams(&mut self) -> u32 {
        self.note_attributes_changed();
        self.ensure_topology();
        face_sets::from_edge_boundaries(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, true)
    }

    pub fn face_set_grow_shrink(&mut self, target_face_set: i32, grow: bool) -> u32 {
        self.note_attributes_changed();
        face_sets::grow_or_shrink(&self.geom, &mut self.attrs, target_face_set, grow)
    }

    pub fn face_set_hide_toggle(&mut self, keep_face_set: i32) -> u32 {
        self.note_attributes_changed();
        face_sets::isolate(&self.geom, &mut self.attrs, keep_face_set)
    }

    pub fn visibility_reveal_all(&mut self) {
        self.note_attributes_changed();
        sculpt_b5::visibility_reveal_all(&mut self.attrs);
    }

    pub fn visibility_invert(&mut self) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::visibility_invert(&self.geom, &mut self.attrs)
    }

    pub fn box_hide(&mut self, min: [f32; 3], max: [f32; 3], hide: bool) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::box_hide(&self.geom, &mut self.attrs, min, max, hide)
    }

    pub fn box_face_set(&mut self, min: [f32; 3], max: [f32; 3], face_set_id: i32) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::box_face_set(&self.geom, &mut self.attrs, min, max, face_set_id)
    }

    pub fn lasso_mask(&mut self, poly_2d: &[[f32; 2]], axis_u: [f32; 3], axis_v: [f32; 3], value: f32) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::lasso_mask(&self.geom, &mut self.attrs, poly_2d, axis_u, axis_v, value)
    }

    pub fn lasso_hide(&mut self, poly_2d: &[[f32; 2]], axis_u: [f32; 3], axis_v: [f32; 3], hide: bool) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::lasso_hide(&self.geom, &mut self.attrs, poly_2d, axis_u, axis_v, hide)
    }

    pub fn lasso_face_set(&mut self, poly_2d: &[[f32; 2]], axis_u: [f32; 3], axis_v: [f32; 3], face_set_id: i32) -> u32 {
        self.note_attributes_changed();
        sculpt_b5::lasso_face_set(&self.geom, &mut self.attrs, poly_2d, axis_u, axis_v, face_set_id)
    }

    pub fn line_trim(&mut self, plane_origin: [f32; 3], plane_normal: [f32; 3], fill_cap: bool) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5::line_trim(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            plane_origin,
            plane_normal,
            fill_cap,
        )
    }

    pub fn box_trim(&mut self, min: [f32; 3], max: [f32; 3]) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5::box_trim(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            min,
            max,
        )
    }

    pub fn mesh_fairing(&mut self, tangency_c1: bool, iterations: u32) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5::mesh_fairing(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, tangency_c1, iterations)
    }

    // --- Blender 5 Multiresolution Extensions ---

    pub fn multires_conform_base(&mut self) -> bool {
        self.ray_bvh.invalidate();
        self.multires.conform_base(
            &mut self.geom,
            &mut self.topo,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    pub fn multires_apply_base(&mut self) -> bool {
        self.ray_bvh.invalidate();
        self.multires.apply_base(
            &mut self.geom,
            &mut self.topo,
            &mut self.pbvh,
            &mut self.dirty,
        )
    }

    pub fn multires_reshape_from(&mut self, source: &Mesh) -> bool {
        self.ray_bvh.invalidate();
        self.multires.reshape_from(&source.geom, &mut self.geom, &mut self.pbvh, &mut self.dirty)
    }

    pub fn multires_rebuild_subdivisions(&mut self, max_levels: u32) -> u32 {
        self.ensure_topology();
        let Some(topo) = self.topo.as_mut() else { return 0 };
        let Some(numbers) = self.multires.rebuild_subdivisions(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, max_levels) else {
            return 0;
        };
        self.ray_bvh.invalidate();
        self.renumber_values_of_vertices(&numbers);
        self.multires.level_count() - 1
    }

    // --- Blender 5 Edit Mode, Booleans & Shape Keys ---

    pub fn make_edge_or_face(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::make_edge_or_face(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn connect_vertex_path(&mut self, v_start: u32, v_end: u32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::connect_vertex_path(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), v_start, v_end)
    }

    pub fn grid_fill(&mut self, span: u32, offset: i32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::grid_fill(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), span, offset)
    }

    pub fn edge_slide(&mut self, factor: f32, clamp: bool, even: bool) -> u32 {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        edit_b5::edge_slide(&mut self.geom, self.topo.as_ref().unwrap(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), factor, clamp, even)
    }

    pub fn loop_cut_multi(&mut self, start_edge: u32, cuts: u32, offset: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::loop_cut_multi(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), start_edge, cuts, offset)
    }

    /// The edges that [`Mesh::loop_cut_multi`] would add across faces. There are none without `start_edge` or a selected edge.
    pub fn loop_cut_lines(&mut self, start_edge: u32, cuts: u32, offset: f32) -> Vec<edit_preview::Line> {
        self.ensure_topology();
        edit_preview::loop_cut_lines(&self.geom, self.topo.as_ref().unwrap(), &self.attrs, start_edge, cuts, offset)
    }

    /// The selected edges, and where [`Mesh::edge_slide`] would put them.
    pub fn edge_slide_lines(&mut self, factor: f32, clamp: bool, even: bool) -> Vec<edit_preview::SlidLine> {
        self.ensure_topology();
        let topo = self.topo.as_ref().unwrap();
        let moves = edit_b5::edge_slide_moves(&self.geom, topo, &self.attrs, factor, clamp, even);
        edit_preview::edge_slide_lines(&self.geom, topo, &self.attrs, &moves)
    }

    /// The edges at the vertices that [`Mesh::vertex_slide_ex`] would move, and where they would lie.
    pub fn vertex_slide_lines(&mut self, factor: f32, guide_dir: [f32; 3], clamp: bool) -> Vec<edit_preview::SlidLine> {
        self.ensure_topology();
        let topo = self.topo.as_ref().unwrap();
        let moves = edit_b5_ext::vertex_slide_moves(&self.geom, topo, &self.attrs, factor, guide_dir, clamp);
        edit_preview::vertex_slide_lines(&self.geom, topo, &moves)
    }

    pub fn extrude_individual_faces(&mut self, distance: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::extrude_individual_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), distance)
    }

    pub fn extrude_manifold(&mut self, distance: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::extrude_manifold(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), distance)
    }

    pub fn extrude_edges(&mut self, offset: [f32; 3]) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::extrude_edges(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), offset)
    }

    pub fn inset_faces_ex(&mut self, thickness: f32, depth: f32, individual: bool, outset: bool) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::inset_faces_ex(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), thickness, depth, individual, outset)
    }

    pub fn dissolve_selected_vertices(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::dissolve_selected_vertices(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn dissolve_selected_faces(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::dissolve_selected_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn collapse_selected_edges(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::collapse_selected_edges(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn edge_split_selected(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::edge_split_selected(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn rip_selected_vertices(&mut self, offset: [f32; 3], fill: bool) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::rip_selected_vertices(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), offset, fill)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bevel_edges_b5(
        &mut self,
        width: f32,
        segments: u32,
        profile: f32,
        clamp_overlap: bool,
        angle_limit_rad: f32,
        use_weights: bool,
        miter: MiterMode,
    ) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::bevel_edges_b5(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            width,
            segments,
            profile,
            clamp_overlap,
            angle_limit_rad,
            use_weights,
            miter,
        )
    }

    pub fn shear_vertices(&mut self, factor: f32, shear_axis: usize, ortho_axis: usize, pivot: [f32; 3]) -> u32 {
        self.ray_bvh.invalidate();
        edit_b5::shear_vertices(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, factor, shear_axis, ortho_axis, pivot)
    }

    pub fn to_sphere(&mut self, factor: f32) -> u32 {
        self.ray_bvh.invalidate();
        edit_b5::to_sphere(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, factor)
    }

    pub fn push_pull(&mut self, distance: f32) -> u32 {
        self.ray_bvh.invalidate();
        edit_b5::push_pull(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, distance)
    }

    pub fn randomize_vertices(&mut self, amount: f32, uniform: f32, normal_bias: f32, seed: u64) -> u32 {
        self.ray_bvh.invalidate();
        edit_b5::randomize_vertices(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, amount, uniform, normal_bias, seed)
    }

    pub fn symmetrize_mesh(&mut self, axis: u32, weld_threshold: f32) -> EditResult {
        self.symmetrize_mesh_with_symmetry(1u32 << axis.min(2), 1, 1, [0.0, 0.0, 0.0], weld_threshold)
    }

    pub fn symmetrize_mesh_with_symmetry(
        &mut self,
        axis_mask: u32,
        radial_axis: u32,
        radial_count: u32,
        origin: [f32; 3],
        weld_threshold: f32,
    ) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::symmetrize_mesh_with_symmetry(
            &mut self.geom,
            topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            axis_mask,
            radial_axis,
            radial_count,
            origin,
            weld_threshold,
        )
    }

    pub fn degenerate_dissolve(&mut self, threshold: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::degenerate_dissolve(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), threshold)
    }

    pub fn triangulate_faces(&mut self, method: TriangulateMethod) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::triangulate_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), method)
    }

    pub fn split_non_planar_faces(&mut self, angle_limit_rad: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::split_non_planar_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), angle_limit_rad)
    }

    pub fn convex_hull(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::convex_hull(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn select_sharp_edges(&mut self, angle_rad: f32) -> u32 {
        self.ensure_topology();
        let n = edit_b5::select_sharp_edges(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, angle_rad);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_edge_loop_smart(&mut self, start_edge: u32, stop_at_seams: bool, stop_at_sharp: bool) -> Vec<u32> {
        self.ensure_topology();
        let r = edit_b5::select_edge_loop_smart(self.topo.as_ref().unwrap(), &mut self.attrs, start_edge, stop_at_seams, stop_at_sharp);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn mesh_boolean(&mut self, operand: &GeometryStore, op: BooleanOp) -> EditResult {
        self.ray_bvh.invalidate();
        boolean::mesh_boolean(
            &mut self.geom,
            &mut self.topo,
            &mut self.attrs,
            &mut self.pbvh,
            &mut self.dirty,
            Some(&mut self.undo),
            operand,
            op,
        )
    }

    pub fn add_shape_key_from_current(&mut self, name: impl Into<String>) -> usize {
        self.shape_keys.add_key_from_current(name, &self.geom)
    }

    pub fn evaluate_shape_keys(&mut self) -> bool {
        self.ray_bvh.invalidate();
        self.shape_keys.evaluate(&mut self.geom, &mut self.pbvh, &mut self.dirty)
    }

    // --- Beyond-Blender 5: Sculpt Layers, Procedural Masks, UV Engine, Auto-Skinning, Audit & Transfer ---

    pub fn sculpt_layer_add(&mut self, name: impl Into<String>) -> usize {
        self.sculpt_layers.add_layer(name, &self.geom)
    }

    pub fn sculpt_layer_record_active(&mut self) -> bool {
        self.sculpt_layers.record_current_to_active(&self.geom)
    }

    /// The sculpt layers of the mesh: none once an operation has changed the topology they were made for.
    pub fn sculpt_layer_count(&self) -> u32 {
        if self.sculpt_layers.fits(&self.geom) { self.sculpt_layers.layers.len() as u32 } else { 0 }
    }

    /// Changes the stack of sculpt layers, once it holds what was sculpted since the last change.
    pub fn change_sculpt_layers(&mut self, change: impl FnOnce(&mut SculptLayerStack) -> bool) -> bool {
        self.sculpt_layer_record_active();
        change(&mut self.sculpt_layers)
    }

    pub fn sculpt_layer_evaluate(&mut self) -> bool {
        self.ray_bvh.invalidate();
        self.sculpt_layers.evaluate(&mut self.geom, &mut self.pbvh, &mut self.dirty)
    }

    pub fn mask_by_cavity(&mut self, factor: f32, invert: bool) -> u32 {
        sculpt_layers::mask_by_cavity(&mut self.geom, &mut self.attrs, &mut self.dirty, factor, invert)
    }

    pub fn mask_by_normal(&mut self, dir: [f32; 3], falloff_power: f32) -> u32 {
        sculpt_layers::mask_by_normal(&self.geom, &mut self.attrs, &mut self.dirty, dir, falloff_power)
    }

    pub fn mask_by_face_set(&mut self, face_set_id: i32, value: f32) -> u32 {
        face_sets::mask(&self.geom, &mut self.attrs, &mut self.dirty, face_set_id, value)
    }

    pub fn sculpt_topology_rake(&mut self, center: [f32; 3], stroke_dir: [f32; 3], radius: f32, strength: f32) -> u32 {
        self.ray_bvh.invalidate();
        self.stroke.save_sphere(&self.geom, &self.pbvh, center, radius);
        sculpt_layers::sculpt_topology_rake(&mut self.geom, &self.attrs, &mut self.pbvh, &mut self.dirty, center, stroke_dir, radius, strength)
    }

    pub fn lasso_trim(&mut self, poly_2d: &[[f32; 2]], axis_u: [f32; 3], axis_v: [f32; 3], invert: bool) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5::lasso_trim(&mut self.geom, &mut self.topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), poly_2d, axis_u, axis_v, invert)
    }

    pub fn split_concave_faces(&mut self) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5::split_concave_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo))
    }

    pub fn select_similar_faces_by_normal(&mut self, seed_face: u32, angle_rad: f32) -> u32 {
        self.ensure_topology();
        edit_b5::select_similar_faces_by_normal(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, seed_face, angle_rad)
    }

    pub fn uv_unwrap_lscm(&mut self, margin: f32, relax_iters: u32) -> u32 {
        self.push_undo_snapshot("Unwrap (LSCM)");
        uv::uv_unwrap_lscm(&self.geom, self.topo.as_ref(), &mut self.attrs, &mut self.dirty, margin, relax_iters)
    }

    pub fn uv_smart_project(&mut self, angle_limit_rad: f32, margin: f32) -> u32 {
        self.push_undo_snapshot("Smart UV Project");
        // A mesh that is sculpted has no topology, and would keep a second copy of it in its undo steps.
        let had_topology = self.topo.is_some();
        self.ensure_topology();
        let Some(topo) = self.topo.as_ref() else { return 0 };
        let islands = uv::uv_smart_project(&self.geom, topo, &mut self.attrs, &mut self.dirty, angle_limit_rad, margin);
        if !had_topology {
            self.topo = None;
        }
        islands
    }

    pub fn uv_project_box(&mut self, scale: f32) {
        self.push_undo_snapshot("Cube Projection");
        uv::uv_project_box(&self.geom, &mut self.attrs, &mut self.dirty, scale);
    }

    pub fn uv_project_cylindrical(&mut self) {
        self.push_undo_snapshot("Cylinder Projection");
        uv::uv_project_cylindrical(&self.geom, &mut self.attrs, &mut self.dirty);
    }

    pub fn uv_project_spherical(&mut self) {
        self.push_undo_snapshot("Sphere Projection");
        uv::uv_project_spherical(&self.geom, &mut self.attrs, &mut self.dirty);
    }

    pub fn uv_relax_minimize_stretch(&mut self, iterations: u32) -> u32 {
        self.push_undo_snapshot("Relax UVs");
        uv::uv_relax_minimize_stretch(&mut self.geom, &mut self.attrs, &mut self.dirty, iterations)
    }

    pub fn skin_compute_automatic_weights(&mut self, bone_segments: &[([f32; 3], [f32; 3])], smooth_iterations: u32) -> bool {
        self.weight_preview_dirty = true;
        SkinData::compute_automatic_weights(&mut self.geom, &mut self.attrs, bone_segments, smooth_iterations)
    }

    pub fn audit_mesh(&self) -> MeshAudit {
        sculpt_layers::audit_mesh(&self.geom)
    }

    pub fn transfer_vertex_attribute_from(&mut self, source: &Mesh, attr_name: &str) -> bool {
        sculpt_layers::transfer_vertex_attribute(&source.geom, &source.attrs, &self.geom, &mut self.attrs, attr_name)
    }

    /// Evaluates modifiers using per-slot incremental caching; returns `(evaluated_mesh, slots_executed)`.
    pub fn evaluate_modifiers_cached(&mut self) -> (Mesh, usize) {
        let mut stack = std::mem::take(&mut self.modifiers);
        let res = stack.evaluate_cached(self);
        self.modifiers = stack;
        res
    }

    // --- Full Blender 5.3+ Sculpt Mode Extensions (Alpha/VDM, Pivot, Transform, Mask Extract/Slice, Line Project, Dyntopo Flood Fill) ---

    pub fn sculpt_dab_textured(&mut self, center: [f32; 3], normal: [f32; 3], stroke_dir: [f32; 3], params: BrushParams, stamp: &BrushTextureStamp) -> DabResult {
        self.ensure_pbvh(false);
        self.ray_bvh.invalidate();
        sculpt_b5_ext::sculpt_dab_textured(&mut self.geom, &mut self.pbvh, &self.attrs, &mut self.dirty, center, normal, stroke_dir, params, stamp)
    }

    pub fn sculpt_dab_vdm(&mut self, center: [f32; 3], normal: [f32; 3], stroke_dir: [f32; 3], params: BrushParams, vdm: &VdmStamp) -> DabResult {
        self.ensure_pbvh(false);
        self.ray_bvh.invalidate();
        sculpt_b5_ext::sculpt_dab_vdm(&mut self.geom, &mut self.pbvh, &self.attrs, &mut self.dirty, center, normal, stroke_dir, params, vdm)
    }

    pub fn compute_sculpt_pivot(&self, mode: SculptPivotMode, active_vertex: Option<u32>, surface_point: [f32; 3]) -> [f32; 3] {
        sculpt_b5_ext::compute_sculpt_pivot(&self.geom, &self.attrs, mode, active_vertex, surface_point)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sculpt_transform(&mut self, pivot: [f32; 3], translate: [f32; 3], rot_axis: [f32; 3], rot_angle: f32, scale: [f32; 3]) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5_ext::sculpt_transform(&mut self.geom, &mut self.pbvh, &self.attrs, &mut self.dirty, Some(&mut self.undo), pivot, translate, rot_axis, rot_angle, scale)
    }

    pub fn mask_extract_smooth(&self, threshold: f32, thickness: f32, smooth_boundary_iters: u32) -> Mesh {
        sculpt_b5_ext::mask_extract(&self.geom, &self.attrs, threshold, thickness, smooth_boundary_iters)
    }

    pub fn mask_slice_ex(&mut self, threshold: f32, fill_holes: bool) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5_ext::mask_slice(&mut self.geom, &mut self.topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), threshold, fill_holes)
    }

    pub fn sculpt_line_project(&mut self, plane_origin: [f32; 3], plane_normal: [f32; 3]) -> u32 {
        self.ray_bvh.invalidate();
        sculpt_b5_ext::sculpt_line_project(&mut self.geom, &mut self.pbvh, &self.attrs, &mut self.dirty, Some(&mut self.undo), plane_origin, plane_normal)
    }

    pub fn dyntopo_detail_flood_fill(&mut self, target_edge_length: f32, max_passes: u32) -> EditResult {
        self.ray_bvh.invalidate();
        sculpt_b5_ext::dyntopo_detail_flood_fill(&mut self.geom, &mut self.topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), target_edge_length, max_passes)
    }

    // --- Full Blender 5.3+ Edit Mode Extensions ---

    pub fn vertex_slide_ex(&mut self, factor: f32, guide_dir: [f32; 3], clamp: bool) -> u32 {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        edit_b5_ext::vertex_slide(&mut self.geom, self.topo.as_ref().unwrap(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), factor, guide_dir, clamp)
    }

    pub fn shrink_fatten_ex(&mut self, offset: f32, offset_even: bool) -> u32 {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        edit_b5_ext::shrink_fatten(&mut self.geom, self.topo.as_ref().unwrap(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), offset, offset_even)
    }

    pub fn edit_smooth_vertices(&mut self, factor: f32, iterations: u32, axes: [bool; 3]) -> u32 {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        edit_b5_ext::edit_smooth_vertices(&mut self.geom, self.topo.as_ref().unwrap(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), factor, iterations, axes)
    }

    pub fn edit_laplacian_smooth(&mut self, lambda: f32, iterations: u32, preserve_volume: bool) -> u32 {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        edit_b5_ext::edit_laplacian_smooth(&mut self.geom, self.topo.as_ref().unwrap(), &self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), lambda, iterations, preserve_volume)
    }

    pub fn offset_edge_loop_slide(&mut self, factor: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5_ext::offset_edge_loop_slide(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), factor)
    }

    pub fn edit_solidify_faces(&mut self, thickness: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5_ext::edit_solidify_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), thickness)
    }

    pub fn edit_wireframe_faces(&mut self, thickness: f32, depth: f32) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5_ext::edit_wireframe_faces(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), thickness, depth)
    }

    pub fn edit_intersect_boolean(&mut self, op: BooleanOp) -> EditResult {
        self.ray_bvh.invalidate();
        self.ensure_topology();
        let topo = self.topo.as_mut().unwrap();
        edit_b5_ext::edit_intersect_boolean(&mut self.geom, topo, &mut self.attrs, &mut self.pbvh, &mut self.dirty, Some(&mut self.undo), op)
    }

    pub fn edit_custom_normals(&mut self, op: CustomNormalOp, target_point: [f32; 3], rot_axis: [f32; 3], rot_angle: f32) -> u32 {
        edit_b5_ext::edit_custom_normals(&mut self.geom, &mut self.attrs, &mut self.dirty, op, target_point, rot_axis, rot_angle)
    }

    // --- Full Blender 5.3+ Vertex Paint & 3D-to-2D UDIM Texture Projection Paint ---

    pub fn vertex_paint_dab(&mut self, center: [f32; 3], normal: [f32; 3], stroke_delta: [f32; 3], params: PaintBrushParams, stamp: Option<&BrushTextureStamp>) -> u32 {
        paint::vertex_paint_dab(&mut self.geom, &self.pbvh, &mut self.attrs, &mut self.dirty, center, normal, stroke_delta, params, stamp)
    }

    pub fn vertex_paint_fill(&mut self, color: [f32; 4], strength: f32, blend: PaintBlendMode, face_set_filter: Option<i32>) -> u32 {
        paint::vertex_paint_fill(&self.geom, &mut self.attrs, &mut self.dirty, color, strength, blend, face_set_filter)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vertex_paint_gradient(&mut self, p0: [f32; 3], p1: [f32; 3], start_color: [f32; 4], end_color: [f32; 4], kind: GradientKind, strength: f32, blend: PaintBlendMode) -> u32 {
        paint::vertex_paint_gradient(&self.geom, &mut self.attrs, &mut self.dirty, p0, p1, start_color, end_color, kind, strength, blend)
    }

    pub fn vertex_paint_dirty_colors(&mut self, blur_strength: f32, blur_iterations: u32, highlight_angle_rad: f32, dirt_angle_rad: f32, dirt_only: bool) -> u32 {
        paint::vertex_paint_dirty_colors(&mut self.geom, &mut self.attrs, &mut self.dirty, blur_strength, blur_iterations, highlight_angle_rad, dirt_angle_rad, dirt_only)
    }

    pub fn sample_vertex_color_ray(&mut self, origin: [f32; 3], dir: [f32; 3]) -> Option<[f32; 4]> {
        self.ensure_ray_bvh();
        paint::sample_vertex_color_ray(&self.geom, &self.ray_bvh, &self.attrs, origin, dir)
    }

    pub fn texture_paint_3d_dab(&self, canvas: &mut UdimTextureSet, center: [f32; 3], normal: [f32; 3], params: PaintBrushParams, stamp: Option<&BrushTextureStamp>) -> u32 {
        paint::texture_paint_3d_dab(&self.geom, &self.attrs, canvas, center, normal, params, stamp)
    }

    pub fn dilate_uv_seams(&self, canvas: &mut UdimTextureSet, margin_px: u32) {
        paint::dilate_uv_seams(&self.geom, &self.attrs, canvas, margin_px);
    }

    pub fn bake_vertex_colors_to_texture(&self, canvas: &mut UdimTextureSet, seam_bleed_px: u32) -> u32 {
        paint::bake_vertex_colors_to_texture(&self.geom, &self.attrs, canvas, seam_bleed_px)
    }

    pub fn bake_texture_to_vertex_colors(&mut self, canvas: &UdimTextureSet) -> u32 {
        paint::bake_texture_to_vertex_colors(&self.geom, &mut self.attrs, &mut self.dirty, canvas)
    }

    // --- Full Blender 5.3+ Weight Painting Engine ---

    pub fn weight_paint_dab(&mut self, center: [f32; 3], normal: [f32; 3], stroke_delta: [f32; 3], params: &WeightBrushParams) -> u32 {
        self.ensure_pbvh(false);
        let track = self.weight_preview_group.is_some()
            && !self.weight_preview_dirty
            && self.weight_colors.as_ref().is_some_and(|c| c.len() == self.geom.vertex_count());
        let mut touched = Vec::new();
        let out = weight_paint::weight_paint_dab_collecting(
            &mut self.geom,
            &self.pbvh,
            &mut self.attrs,
            center,
            normal,
            stroke_delta,
            params,
            track.then_some(&mut touched),
        );
        if track && !touched.is_empty() {
            self.patch_weight_preview(&mut touched);
        } else if out > 0 {
            self.weight_preview_dirty = true;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn weight_paint_gradient(&mut self, group: u16, p0: [f32; 3], p1: [f32; 3], w0: f32, w1: f32, kind: GradientKind, strength: f32, blend: WeightBlendMode, auto_normalize: bool) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_paint_gradient(&self.geom, &mut self.attrs, group, p0, p1, w0, w1, kind, strength, blend, auto_normalize)
    }

    pub fn weight_normalize_active(&mut self, group: u16) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_normalize_active(&mut self.attrs, group)
    }

    pub fn weight_normalize_all(&mut self, lock_active_group: Option<u16>) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_normalize_all(&mut self.attrs, lock_active_group)
    }

    pub fn weight_mirror_group(&mut self, src_group: u16, dst_group: u16, auto_normalize: bool) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_mirror_group(&self.geom, &mut self.attrs, src_group, dst_group, auto_normalize)
    }

    pub fn weight_clear_group(&mut self, group: u16, auto_normalize: bool) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_clear_group(&mut self.attrs, group, auto_normalize)
    }

    pub fn weight_invert(&mut self, group: u16, add_missing: bool) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_invert(&mut self.attrs, self.geom.vertex_count(), group, add_missing)
    }

    pub fn weight_quantize(&mut self, group: u16, steps: u32) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_quantize(&mut self.attrs, group, steps)
    }

    pub fn weight_levels(&mut self, group: u16, offset: f32, gain: f32) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_levels(&mut self.attrs, group, offset, gain)
    }

    pub fn weight_smooth(&mut self, group: u16, factor: f32, iterations: u32, expand: f32) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_smooth(&mut self.geom, &mut self.attrs, group, factor, iterations, expand)
    }

    pub fn weight_limit_total(&mut self, max_influences: usize) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_limit_total(&mut self.attrs, max_influences)
    }

    pub fn weight_paint_multi_dab(&mut self, groups: &[u16], center: [f32; 3], params: &WeightBrushParams) -> u32 {
        self.ensure_pbvh(false);
        let track = self.weight_preview_group.is_some()
            && !self.weight_preview_dirty
            && self.weight_colors.as_ref().is_some_and(|c| c.len() == self.geom.vertex_count());
        let mut touched = Vec::new();
        let out = weight_paint::weight_paint_multi_dab_collecting(
            &mut self.geom,
            &self.pbvh,
            &mut self.attrs,
            center,
            groups,
            params.target_weight,
            params.radius,
            params.strength,
            params.falloff,
            params.auto_normalize,
            track.then_some(&mut touched),
        );
        if track && !touched.is_empty() {
            self.patch_weight_preview(&mut touched);
        } else if out > 0 {
            self.weight_preview_dirty = true;
        }
        out
    }

    pub fn weight_mirror_topology(&mut self, src_group: u16, dst_group: u16, auto_normalize: bool) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_mirror_topology(&mut self.geom, &mut self.attrs, src_group, dst_group, auto_normalize)
    }

    pub fn weight_transfer_from(&mut self, source: &Mesh) -> u32 {
        self.weight_preview_dirty = true;
        weight_paint::weight_transfer(&source.geom, &source.attrs, &self.geom, &mut self.attrs)
    }

    // --- Full Blender 5.3+ Auto & Manual UV Engine ---

    pub fn uv_unwrap_slim(&mut self, iterations: u32, margin: f32) -> usize {
        self.push_undo_snapshot("Unwrap (SLIM)");
        uv_ext::uv_unwrap_slim(&self.geom, self.topo.as_ref(), &mut self.attrs, &mut self.dirty, iterations, margin)
    }

    pub fn uv_unwrap_pelt(&mut self, iterations: u32, margin: f32, stretcher_tension: f32) -> usize {
        self.push_undo_snapshot("Unwrap (Pelt)");
        uv_ext::uv_unwrap_pelt(
            &self.geom,
            self.topo.as_ref(),
            &mut self.attrs,
            &mut self.dirty,
            iterations,
            margin,
            stretcher_tension,
        )
    }

    pub fn uv_lightmap_pack(&mut self, margin: f32) -> usize {
        self.push_undo_snapshot("Lightmap Pack");
        uv_ext::uv_lightmap_pack(&self.geom, &mut self.attrs, &mut self.dirty, margin)
    }

    pub fn uv_follow_active_quads(&mut self, active_face: u32) -> usize {
        self.push_undo_snapshot("Follow Active Quads");
        self.ensure_topology();
        uv_ext::uv_follow_active_quads(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, &mut self.dirty, active_face)
    }

    pub fn uv_project_from_view(&mut self, view_proj: &[f32; 16], scale_to_bounds: bool) -> usize {
        self.push_undo_snapshot("Project from View");
        uv_ext::uv_project_from_view(&self.geom, &mut self.attrs, &mut self.dirty, view_proj, scale_to_bounds)
    }

    pub fn uv_reset(&mut self) -> usize {
        self.push_undo_snapshot("Reset UVs");
        uv_ext::uv_reset(&self.geom, &mut self.attrs, &mut self.dirty)
    }

    pub fn uv_auto_seams(&mut self, angle_deg: f32) -> u32 {
        self.push_undo_snapshot("Auto Seams");
        self.ensure_topology();
        let n = uv_ext::uv_auto_seams(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, angle_deg);
        self.dirty.attribute_generation += 1;
        n
    }

    pub fn uv_mark_selected_edges_seam(&mut self, seam: bool) -> u32 {
        self.ensure_topology();
        let ec = self.topo.as_ref().map_or(0, |t| t.total_edge_slots());
        let selected: Vec<u32> = self.attrs.edge_select.iter_ones().filter(|&e| (e as usize) < ec).collect();
        if selected.is_empty() {
            return 0;
        }
        self.push_undo_snapshot(if seam { "Cut Seam" } else { "Weld Seam" });
        if seam {
            self.attrs.edge_seam.resize(ec, false);
            for e in &selected {
                self.attrs.edge_seam.set(*e as usize, true);
            }
            self.dirty.attribute_generation += 1;
            selected.len() as u32
        } else {
            uv_ext::uv_weld_seam_edges(
                &self.geom,
                self.topo.as_ref().unwrap(),
                &mut self.attrs,
                &mut self.dirty,
                &selected,
            )
        }
    }

    pub fn uv_select_island_at(&mut self, u: f32, v: f32, additive: bool) -> u32 {
        let tc = self.geom.tri_count();
        if tc == 0 {
            return 0;
        }
        let (islands, hit) = {
            let uvs = self.borrow_triangle_uvs();
            (crate::viewport::uv_elements::uv_islands(self, &uvs), uv_triangle_near([u, v], &uvs))
        };
        let mut sel = self.uv_selected_tris_mut(tc);
        if !additive {
            sel.fill(0);
            self.attrs.vert_select.clear_all();
            self.attrs.edge_select.clear_all();
            self.attrs.face_select.clear_all();
        }
        if let Some(hit_t) = hit {
            let target_island = islands[hit_t];
            let toggle_off = additive && sel[hit_t] != 0;
            for (t, &isl) in islands.iter().enumerate() {
                if isl == target_island {
                    sel[t] = if toggle_off { 0 } else { 1 };
                }
            }
        }
        self.apply_uv_tri_selection_to_faces(&sel);
        let count = sel.iter().filter(|&&x| x != 0).count() as u32;
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        count
    }

    pub fn uv_select_box(&mut self, min_u: f32, min_v: f32, max_u: f32, max_v: f32, op: u32) -> u32 {
        let tc = self.geom.tri_count();
        if tc == 0 {
            return 0;
        }
        let (islands, hit_islands) = {
            let uvs = self.borrow_triangle_uvs();
            let islands = crate::viewport::uv_elements::uv_islands(self, &uvs);
            let mut hit_islands: crate::det_hash::DetHashSet<u32> = crate::det_hash::DetHashSet::default();
            for t in 0..tc {
                for k in 0..3 {
                    let p = uvs[t * 3 + k];
                    if p[0] >= min_u && p[0] <= max_u && p[1] >= min_v && p[1] <= max_v {
                        hit_islands.insert(islands[t]);
                        break;
                    }
                }
            }
            (islands, hit_islands)
        };
        let mut sel = self.uv_selected_tris_mut(tc);
        if op == 0 {
            sel.fill(0);
            self.attrs.vert_select.clear_all();
            self.attrs.edge_select.clear_all();
            self.attrs.face_select.clear_all();
        }
        for (t, &isl) in islands.iter().enumerate() {
            if hit_islands.contains(&isl) {
                sel[t] = if op == 2 { 0 } else { 1 };
            }
        }
        self.apply_uv_tri_selection_to_faces(&sel);
        let count = sel.iter().filter(|&&x| x != 0).count() as u32;
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        count
    }

    pub fn uv_transform_selected(&mut self, du: f32, dv: f32, rot_rad: f32, scale_u: f32, scale_v: f32, record_undo: bool) -> u32 {
        let tc = self.geom.tri_count();
        if tc == 0 {
            return 0;
        }
        let (selected_corners, pivot) = self.uv_selected_corners_and_pivot();
        if selected_corners.is_empty() {
            return 0;
        }
        if record_undo {
            self.push_undo_snapshot("Transform UVs");
        }
        uv_ext::uv_transform(&self.geom, &mut self.attrs, &mut self.dirty, &selected_corners, pivot, [du, dv], rot_rad, [scale_u, scale_v], 0.0) as u32
    }

    pub fn uv_orient_selected(&mut self) -> u32 {
        let tc = self.geom.tri_count();
        if tc == 0 {
            return 0;
        }
        self.push_undo_snapshot("Orient UV Islands");
        let mut uvs = self.extract_triangle_uvs();
        let islands = crate::viewport::uv_elements::uv_islands(self, &uvs);
        let sel = self.uv_selected_tris_mut(tc);
        let any_sel = sel.iter().any(|&x| x != 0);
        let mut by_island: crate::det_hash::DetHashMap<u32, Vec<usize>> = crate::det_hash::DetHashMap::default();
        for t in 0..tc {
            if !any_sel || sel[t] != 0 {
                by_island.entry(islands[t]).or_default().push(t);
            }
        }
        for tris in by_island.values() {
            let mut mean = [0.0f32; 2];
            let mut n = 0.0f32;
            for &t in tris {
                for k in 0..3 {
                    let p = uvs[t * 3 + k];
                    mean[0] += p[0];
                    mean[1] += p[1];
                    n += 1.0;
                }
            }
            if n < 3.0 {
                continue;
            }
            mean[0] /= n;
            mean[1] /= n;
            let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
            for &t in tris {
                for k in 0..3 {
                    let dx = uvs[t * 3 + k][0] - mean[0];
                    let dy = uvs[t * 3 + k][1] - mean[1];
                    xx += dx * dx;
                    xy += dx * dy;
                    yy += dy * dy;
                }
            }
            let tile_u = mean[0].floor();
            let tile_v = mean[1].floor();
            let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
            let (s, c) = (-angle).sin_cos();
            let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
            for &t in tris {
                for k in 0..3 {
                    let p = uvs[t * 3 + k];
                    let dx = p[0] - mean[0];
                    let dy = p[1] - mean[1];
                    let nu = mean[0] + dx * c - dy * s;
                    let nv = mean[1] + dx * s + dy * c;
                    uvs[t * 3 + k] = [nu, nv];
                    min_u = min_u.min(nu);
                    max_u = max_u.max(nu);
                    min_v = min_v.min(nv);
                    max_v = max_v.max(nv);
                }
            }
            // Keep oriented islands inside their original UDIM tile so orienting never spills into a new tile.
            let shift_u = if max_u > tile_u + 1.0 && (max_u - min_u) <= 1.0 {
                (tile_u + 1.0) - max_u
            } else if min_u < tile_u && (max_u - min_u) <= 1.0 {
                tile_u - min_u
            } else {
                0.0
            };
            let shift_v = if max_v > tile_v + 1.0 && (max_v - min_v) <= 1.0 {
                (tile_v + 1.0) - max_v
            } else if min_v < tile_v && (max_v - min_v) <= 1.0 {
                tile_v - min_v
            } else {
                0.0
            };
            if shift_u != 0.0 || shift_v != 0.0 {
                for &t in tris {
                    for k in 0..3 {
                        uvs[t * 3 + k][0] += shift_u;
                        uvs[t * 3 + k][1] += shift_v;
                    }
                }
            }
        }
        let vc = self.geom.vertex_count();
        let mut v_uvs = vec![[0.0f32; 2]; vc];
        for t in 0..tc {
            for k in 0..3 {
                let vi = self.geom.tri_indices[t * 3 + k] as usize;
                if vi < vc {
                    v_uvs[vi] = uvs[t * 3 + k];
                }
            }
        }
        self.attrs.columns.insert((crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0.to_string()), crate::attr::AttrColumn::Vec2(uvs));
        self.attrs.columns.insert((crate::attr::AttrDomain::Vertex, crate::attr::semantic::UV0.to_string()), crate::attr::AttrColumn::Vec2(v_uvs));
        self.dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::UVS.union(crate::dirty::DirtyFlags::RENDER_PACKED), None);
        by_island.len() as u32
    }

    fn apply_uv_tri_selection_to_faces(&mut self, sel: &[u32]) {
        let max_face = sel
            .iter()
            .enumerate()
            .map(|(t, _)| self.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize)
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        if self.attrs.face_select.len() < max_face {
            self.attrs.face_select.resize(max_face, false);
        }
        self.attrs.face_select.clear_all();
        for (t, &flag) in sel.iter().enumerate() {
            if flag != 0 {
                let f = self.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                self.attrs.face_select.set(f, true);
            }
        }
    }

    fn uv_selected_tris_mut(&self, tc: usize) -> Vec<u32> {
        let mut out = vec![0u32; tc];
        let has_face_sel = self.attrs.face_select.count_ones() > 0;
        let has_vert_sel = self.attrs.vert_select.count_ones() > 0;
        if !has_face_sel && !has_vert_sel && self.attrs.edge_select.count_ones() > 0 {
            let Some(topo) = &self.topo else { return out };
            let mut ring = Vec::new();
            let enclosed: Vec<bool> = (0..topo.total_face_slots() as u32)
                .map(|f| {
                    ring.clear();
                    topo.face_vertices(f, &mut ring);
                    let selected = |i: usize| topo.find_edge(ring[i], ring[(i + 1) % ring.len()]).is_some_and(|e| self.attrs.edge_select.get(e as usize));
                    !ring.is_empty() && (0..ring.len()).all(selected)
                })
                .collect();
            for (t, slot) in out.iter_mut().enumerate().take(tc) {
                let f = self.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                *slot = u32::from(enclosed.get(f).copied().unwrap_or(false));
            }
            return out;
        }
        for (t, slot) in out.iter_mut().enumerate().take(tc) {
            let f = self.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            if has_face_sel && self.attrs.face_select.get(f) {
                *slot = 1;
            } else if !has_face_sel && has_vert_sel {
                let tb = t * 3;
                let a = self.geom.tri_indices[tb] as usize;
                let b = self.geom.tri_indices[tb + 1] as usize;
                let c = self.geom.tri_indices[tb + 2] as usize;
                if self.attrs.vert_select.get(a) && self.attrs.vert_select.get(b) && self.attrs.vert_select.get(c) {
                    *slot = 1;
                }
            }
        }
        out
    }

    pub fn uv_average_islands_scale(&mut self) -> usize {
        self.push_undo_snapshot("Equalize Texel Density");
        uv_ext::uv_average_islands_scale(&self.geom, self.topo.as_ref(), &mut self.attrs, &mut self.dirty)
    }

    pub fn uv_pack_udim(&mut self, tile_count: u32, margin: f32) -> usize {
        self.push_undo_snapshot("Pack UV Islands");
        uv_ext::uv_pack_udim(&self.geom, self.topo.as_ref(), &mut self.attrs, &mut self.dirty, tile_count, margin)
    }

    pub fn uv_compute_distortion(&self) -> Vec<UvDistortion> {
        uv_ext::uv_compute_distortion(&self.geom, &self.attrs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn uv_transform(&mut self, selected_corners: &[u32], pivot: [f32; 2], translate: [f32; 2], angle_rad: f32, scale: [f32; 2], proportional_radius: f32) -> usize {
        uv_ext::uv_transform(&self.geom, &mut self.attrs, &mut self.dirty, selected_corners, pivot, translate, angle_rad, scale, proportional_radius)
    }

    pub fn uv_snap_to_pixels(&mut self, selected_corners: &[u32], tex_w: u32, tex_h: u32) -> usize {
        uv_ext::uv_snap_to_pixels(&self.geom, &mut self.attrs, &mut self.dirty, selected_corners, tex_w, tex_h)
    }

    pub fn uv_seams_from_islands(&mut self) -> u32 {
        self.ensure_topology();
        let marked = uv_ext::uv_seams_from_islands(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        marked
    }

    pub fn uv_stitch(&mut self, selected_corners: &[u32], limit_dist: f32) -> usize {
        uv_ext::uv_stitch(&self.geom, &mut self.attrs, &mut self.dirty, selected_corners, limit_dist)
    }

    pub fn uv_weld(&mut self, selected_corners: &[u32], threshold: f32) -> usize {
        uv_ext::uv_weld(&self.geom, &mut self.attrs, &mut self.dirty, selected_corners, threshold)
    }

    pub fn uv_align(&mut self, selected_corners: &[u32], mode: UvAlignMode) -> usize {
        uv_ext::uv_align(&self.geom, &mut self.attrs, &mut self.dirty, selected_corners, mode)
    }

    pub fn uv_select_overlapping(&self) -> Vec<u32> {
        uv_ext::uv_select_overlapping(&self.geom, &self.attrs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn uv_sculpt_dab(&mut self, brush: UvSculptBrush, center_uv: [f32; 2], delta_uv: [f32; 2], radius: f32, strength: f32, falloff: FalloffCurve, lock_borders: bool) -> usize {
        uv_ext::uv_sculpt_dab(&self.geom, &mut self.attrs, &mut self.dirty, brush, center_uv, delta_uv, radius, strength, falloff, lock_borders)
    }

    // --- First-Class Booleans, Planar Cuts / Splits / Contours & Infinite-Line / Ray Operations ---

    pub fn boolean_split_by(&self, cutter: &Mesh) -> (Mesh, Mesh) {
        crate::boolean::mesh_boolean_split(self, cutter)
    }

    pub fn planar_cut(&mut self, plane_origin: [f32; 3], plane_normal: [f32; 3], keep_positive: bool, cap_holes: bool) -> EditResult {
        crate::boolean::planar_cut(self, plane_origin, plane_normal, keep_positive, cap_holes)
    }

    pub fn planar_split(&self, plane_origin: [f32; 3], plane_normal: [f32; 3], cap_holes: bool) -> (Mesh, Mesh) {
        crate::boolean::planar_split(self, plane_origin, plane_normal, cap_holes)
    }

    pub fn planar_slice_contour(&self, plane_origin: [f32; 3], plane_normal: [f32; 3]) -> Vec<Vec<[f32; 3]>> {
        crate::boolean::planar_slice_contour(&self.geom, plane_origin, plane_normal)
    }

    pub fn raycast_all_hits(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Vec<crate::boolean::LineHit> {
        self.ensure_ray_bvh();
        crate::boolean::raycast_all_hits(&self.geom, &self.ray_bvh, origin, dir, t_max)
    }

    pub fn infinite_line_intersect(&mut self, line: crate::boolean::InfiniteLine) -> Vec<crate::boolean::LineHit> {
        self.ensure_ray_bvh();
        crate::boolean::infinite_line_intersect(&self.geom, &self.ray_bvh, line)
    }

    pub fn closest_point_to_line(&self, line: crate::boolean::InfiniteLine) -> Option<crate::boolean::LineClosestResult> {
        crate::boolean::closest_point_on_mesh_to_line(&self.geom, line)
    }

    pub fn line_planar_split(&self, line: crate::boolean::InfiniteLine, view_dir: [f32; 3], cap_holes: bool) -> (Mesh, Mesh) {
        crate::boolean::line_planar_split(self, line, view_dir, cap_holes)
    }

    pub fn line_drill_hole(&mut self, line: crate::boolean::InfiniteLine, radius: f32, segments: u32) -> EditResult {
        crate::boolean::line_drill_hole(self, line, radius, segments)
    }

    // --- Complete Selection & Topological Traversal Engine ---

    pub fn convert_selection(
        &mut self,
        from: crate::selection::SelectionDomain,
        to: crate::selection::SelectionDomain,
        mode: crate::selection::SelectConvertMode,
    ) -> u32 {
        self.ensure_topology();
        let n = crate::selection::convert_selection(self.topo.as_ref().unwrap(), &mut self.attrs, from, to, mode);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_region_boundary_loop(&mut self) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_region_boundary_loop(self.topo.as_ref().unwrap(), &mut self.attrs);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_loop_inner_region(&mut self, pick_smaller: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_loop_inner_region(self.topo.as_ref().unwrap(), &mut self.attrs, pick_smaller);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_edge_chain(
        &mut self,
        start_edge: u32,
        max_turn_angle_rad: f32,
        stop_at_junctions: bool,
        stop_at_seams: bool,
        stop_at_sharp: bool,
    ) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_edge_chain(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            start_edge,
            max_turn_angle_rad,
            stop_at_junctions,
            stop_at_seams,
            stop_at_sharp,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_edge_loop(&mut self, start_edge: u32, stop_at_seams: bool, stop_at_sharp: bool) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_edge_loop(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            start_edge,
            stop_at_seams,
            stop_at_sharp,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_edge_ring_nth(&mut self, start_edge: u32, step_nth: u32, offset: u32) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_edge_ring(self.topo.as_ref().unwrap(), &mut self.attrs, start_edge, step_nth, offset);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_face_loop(&mut self, start_face: u32, guide_edge: u32) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_face_loop(self.topo.as_ref().unwrap(), &mut self.attrs, start_face, guide_edge);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_linked_flat_faces(&mut self, seed_face: u32, max_angle_rad: f32, coplanar_only: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_linked_flat_faces(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            seed_face,
            max_angle_rad,
            coplanar_only,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_linked_delimited(
        &mut self,
        domain: crate::selection::SelectionDomain,
        seed: u32,
        delimit: crate::selection::LinkedDelimitFlags,
        normal_angle_rad: f32,
    ) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_linked_delimited(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            domain,
            seed,
            delimit,
            normal_angle_rad,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_shortest_path_edge(&mut self, start_edge: u32, end_edge: u32, topology_distance: bool) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_shortest_path_edge(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            start_edge,
            end_edge,
            topology_distance,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_shortest_path_face(&mut self, start_face: u32, end_face: u32, fill_region: bool) -> Vec<u32> {
        self.ensure_topology();
        let r = crate::selection::select_shortest_path_face(
            &self.geom,
            self.topo.as_ref().unwrap(),
            &mut self.attrs,
            start_face,
            end_face,
            fill_region,
        );
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        r
    }

    pub fn select_more(&mut self, domain: crate::selection::SelectionDomain, face_step: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_more(self.topo.as_ref().unwrap(), &mut self.attrs, domain, face_step);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_less(&mut self, domain: crate::selection::SelectionDomain, face_step: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_less(self.topo.as_ref().unwrap(), &mut self.attrs, domain, face_step);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_checker_deselect(
        &mut self,
        domain: crate::selection::SelectionDomain,
        keep_nth: u32,
        skip: u32,
        offset: u32,
    ) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_checker_deselect(self.topo.as_ref().unwrap(), &mut self.attrs, domain, keep_nth, skip, offset);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_all(&mut self, domain: crate::selection::SelectionDomain, select: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_all(self.topo.as_ref().unwrap(), &mut self.attrs, domain, select);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_invert(&mut self, domain: crate::selection::SelectionDomain) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_invert(self.topo.as_ref().unwrap(), &mut self.attrs, domain);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_random(&mut self, domain: crate::selection::SelectionDomain, ratio: f32, seed: u32) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_random(self.topo.as_ref().unwrap(), &mut self.attrs, domain, ratio, seed);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_mirror(&mut self, domain: crate::selection::SelectionDomain, axis: u32, extend: bool) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_mirror(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, domain, axis, extend);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_similar(
        &mut self,
        domain: crate::selection::SelectionDomain,
        kind: crate::selection::SelectSimilarKind,
        compare: crate::selection::CompareOp,
        threshold: f32,
    ) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_similar(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, domain, kind, compare, threshold);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn select_by_trait(&mut self, kind: crate::selection::SelectTraitKind, param: f32) -> u32 {
        self.ensure_topology();
        let n = crate::selection::select_by_trait(&self.geom, self.topo.as_ref().unwrap(), &mut self.attrs, kind, param);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn selected_indices(&self, domain: crate::selection::SelectionDomain) -> Vec<u32> {
        match domain {
            crate::selection::SelectionDomain::Vertex => self.attrs.vert_select.iter_ones().collect(),
            crate::selection::SelectionDomain::Edge => self.attrs.edge_select.iter_ones().collect(),
            crate::selection::SelectionDomain::Face => self.attrs.face_select.iter_ones().collect(),
        }
    }

    // --- Complete Blender 5.3 Menu Algorithm Suite (`menu_ops.rs`) ---

    pub fn recalculate_normals_inside(&mut self) -> EditResult {
        crate::menu_ops::recalculate_normals_inside(self)
    }

    pub fn compute_weighted_normals(&mut self, mode: crate::menu_ops::WeightedNormalMode, weight_power: f32) -> u32 {
        crate::menu_ops::compute_weighted_normals(self, mode, weight_power)
    }

    pub fn smooth_normals(&mut self, factor: f32, iterations: u32) -> u32 {
        crate::menu_ops::smooth_normals(self, factor, iterations)
    }

    pub fn spherize_normals(&mut self, center: [f32; 3], factor: f32) -> u32 {
        crate::menu_ops::spherize_normals(self, center, factor)
    }

    pub fn shade_faces(&mut self, smooth: bool) -> u32 {
        crate::menu_ops::shade_faces(self, smooth)
    }

    pub fn shade_auto_smooth(&mut self, angle_rad: f32) -> u32 {
        crate::menu_ops::shade_auto_smooth(self, angle_rad)
    }

    pub fn delete_loose(&mut self) -> EditResult {
        crate::menu_ops::delete_loose(self)
    }

    pub fn make_planar_faces(&mut self, factor: f32, iterations: u32) -> u32 {
        crate::menu_ops::make_planar_faces(self, factor, iterations)
    }

    pub fn snap_to_symmetry(&mut self, axis: u32, threshold: f32, factor: f32, positive_to_negative: bool) -> u32 {
        crate::menu_ops::snap_to_symmetry(self, axis, threshold, factor, positive_to_negative)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn snap_to_symmetry_with_symmetry(
        &mut self,
        axis_mask: u32,
        radial_axis: u32,
        radial_count: u32,
        origin: [f32; 3],
        threshold: f32,
        factor: f32,
        positive_to_negative: bool,
    ) -> u32 {
        crate::menu_ops::snap_to_symmetry_with_symmetry(
            self,
            axis_mask,
            radial_axis,
            radial_count,
            origin,
            threshold,
            factor,
            positive_to_negative,
        )
    }

    pub fn split_selection(&mut self) -> EditResult {
        crate::menu_ops::split_selection(self)
    }

    pub fn separate_by_loose_parts(&self) -> Vec<Mesh> {
        crate::menu_ops::separate_by_loose_parts(self)
    }

    pub fn separate_by_material(&self) -> Vec<Mesh> {
        crate::menu_ops::separate_by_material(self)
    }

    pub fn merge_selected_at_center(&mut self) -> EditResult {
        crate::menu_ops::merge_selected_at_center(self)
    }

    pub fn merge_selected_at_point(&mut self, target: [f32; 3]) -> EditResult {
        crate::menu_ops::merge_selected_at_point(self, target)
    }

    pub fn bend_selected(&mut self, pivot: [f32; 3], tangent_axis: [f32; 3], normal_axis: [f32; 3], angle_rad: f32) -> u32 {
        crate::menu_ops::bend_selected(self, pivot, tangent_axis, normal_axis, angle_rad)
    }

    pub fn flatten_selected_to_plane(&mut self, plane_origin: [f32; 3], plane_normal: [f32; 3], factor: f32) -> u32 {
        crate::menu_ops::flatten_selected_to_plane(self, plane_origin, plane_normal, factor)
    }

    pub fn sort_elements(&mut self, domain: crate::selection::SelectionDomain, mode: crate::menu_ops::SortElementsMode, axis_or_cursor: [f32; 3], seed: u32) -> u32 {
        crate::menu_ops::sort_elements(self, domain, mode, axis_or_cursor, seed)
    }

    pub fn set_origin(&mut self, mode: crate::menu_ops::OriginMode) -> [f32; 3] {
        crate::menu_ops::set_origin(self, mode)
    }

    pub fn extrude_selected_vertices(&mut self, offset: [f32; 3]) -> EditResult {
        crate::menu_ops::extrude_selected_vertices(self, offset)
    }

    pub fn connect_vertex_pairs(&mut self) -> EditResult {
        crate::menu_ops::connect_vertex_pairs(self)
    }

    pub fn blend_from_shape(&mut self, key_index: usize, factor: f32, add_mode: bool) -> u32 {
        crate::menu_ops::blend_from_shape(self, key_index, factor, add_mode)
    }

    pub fn propagate_to_shapes(&mut self) -> u32 {
        crate::menu_ops::propagate_to_shapes(self)
    }

    pub fn rotate_edge(&mut self, edge_id: u32, cw: bool) -> bool {
        crate::menu_ops::rotate_edge(self, edge_id, cw)
    }

    pub fn beautify_fill(&mut self, max_angle_rad: f32, max_passes: u32) -> u32 {
        crate::menu_ops::beautify_fill(self, max_angle_rad, max_passes)
    }

    pub fn unsubdivide(&mut self, iterations: u32) -> EditResult {
        crate::menu_ops::unsubdivide(self, iterations)
    }

    pub fn select_side_of_active(&mut self, domain: crate::selection::SelectionDomain, active_idx: u32, axis: u32, positive_side: bool, threshold: f32) -> u32 {
        let n = crate::menu_ops::select_side_of_active(self, domain, active_idx, axis, positive_side, threshold);
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        n
    }

    pub fn mask_sharpen(&mut self, contrast: f32) -> u32 {
        crate::menu_ops::mask_sharpen(self, contrast)
    }

    pub fn face_set_from_masked(&mut self, threshold: f32, new_face_set_id: i32) -> u32 {
        crate::menu_ops::face_set_from_masked(self, threshold, new_face_set_id)
    }

    pub fn face_set_extract(&self, face_set_id: i32) -> Option<Mesh> {
        crate::menu_ops::face_set_extract(self, face_set_id)
    }

    /// Assigns selected Edit Mode faces (or faces whose vertices are selected) to `group_id`.
    /// When `group_id <= 0`, allocates `max_existing_group_id + 1`. Returns `(assigned_group_id, face_count)`.
    pub fn assign_face_group_from_selection(&mut self, group_id: i32) -> (i32, u32) {
        self.ensure_topology();
        let fc = self.topo.as_ref().map_or(0, |t| t.face_alive.len()).max(self.geom.tri_count());
        if fc == 0 {
            return (0, 0);
        }
        let existing_max = self
            .attrs
            .get_i32(AttrDomain::Face, semantic::FACE_SET)
            .map(|s| s.iter().copied().max().unwrap_or(0))
            .unwrap_or(0);
        let target_id = if group_id > 0 { group_id } else { existing_max.max(0) + 1 };
        let mut fsets = self
            .attrs
            .get_i32(AttrDomain::Face, semantic::FACE_SET)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0i32; fc]);
        if fsets.len() < fc {
            fsets.resize(fc, 0);
        }
        let mut assigned = 0u32;
        if self.attrs.face_select.count_ones() > 0 {
            for f in self.attrs.face_select.iter_ones() {
                let fu = f as usize;
                if fu < fsets.len() {
                    fsets[fu] = target_id;
                    assigned += 1;
                }
            }
        } else if self.attrs.vert_select.count_ones() > 0 {
            if let Some(hm) = self.topo.as_ref() {
                let mut ring = Vec::with_capacity(8);
                for f in hm.face_alive.iter_ones() {
                    hm.face_vertices(f, &mut ring);
                    if !ring.is_empty() && ring.iter().all(|&v| self.attrs.vert_select.get(v as usize)) {
                        let fu = f as usize;
                        if fu < fsets.len() {
                            fsets[fu] = target_id;
                            assigned += 1;
                        }
                    }
                }
            }
        }
        if assigned > 0 {
            self.attrs.columns.insert(
                (AttrDomain::Face, semantic::FACE_SET.to_string()),
                AttrColumn::I32(fsets),
            );
            self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        }
        (target_id, assigned)
    }

    /// Returns sorted `(group_id, face_count)` across all live faces on this mesh.
    pub fn list_face_groups(&self) -> Vec<(i32, u32)> {
        let mut counts: std::collections::BTreeMap<i32, u32> = std::collections::BTreeMap::new();
        let fsets = self.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET);
        if let Some(hm) = self.topo.as_ref() {
            for f in hm.face_alive.iter_ones() {
                let gid = fsets.and_then(|s| s.get(f as usize).copied()).unwrap_or(0);
                *counts.entry(gid).or_insert(0) += 1;
            }
        } else {
            let faces = PolygonFaces::of(&self.geom).map_or_else(|| self.geom.polygon_faces(), |faces| faces.old_ids);
            for f in faces {
                let gid = fsets.and_then(|s| s.get(f as usize).copied()).unwrap_or(0);
                *counts.entry(gid).or_insert(0) += 1;
            }
        }
        counts.into_iter().collect()
    }

    /// Selects all live faces belonging to `group_id` in Edit Mode.
    pub fn select_face_group(&mut self, group_id: i32, additive: bool) -> u32 {
        self.ensure_topology();
        let Some(hm) = self.topo.as_ref() else { return 0; };
        let fc = hm.face_alive.len();
        self.attrs.face_select.resize(fc, false);
        if !additive {
            self.attrs.face_select.clear_all();
        }
        let fsets = match self.attrs.columns.get(&(AttrDomain::Face, semantic::FACE_SET.to_string())) {
            Some(AttrColumn::I32(s)) => Some(s.as_slice()),
            _ => None,
        };
        let mut selected = 0u32;
        for f in hm.face_alive.iter_ones() {
            let gid = fsets.and_then(|s| s.get(f as usize).copied()).unwrap_or(0);
            if gid == group_id {
                self.attrs.face_select.set(f as usize, true);
                selected += 1;
            }
        }
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        selected
    }

    /// Returns the Face Group ID (`FACE_SET`) of `tri_index`.
    pub fn face_group_at_tri(&self, tri_index: usize) -> i32 {
        let fid = self.geom.tri_to_face.get(tri_index).copied().unwrap_or(tri_index as u32) as usize;
        self.attrs
            .get_i32(AttrDomain::Face, semantic::FACE_SET)
            .and_then(|s| s.get(fid).copied())
            .unwrap_or(0)
    }

    /// Counts the triangles of a face group. With `out`, it also writes their corners there as `[x, y, z, r, g, b, a]`, as many
    /// triangles as fit.
    pub fn face_group_fill(&self, group: i32, rgba: [f32; 4], out: Option<&mut [f32]>) -> usize {
        crate::face_sets::fill(&self.geom, &self.attrs, group, rgba, out)
    }

    /// Detects the active `(udim_cols, udim_rows)` UDIM tile grid from this mesh's UV0 coordinates.
    pub fn detect_udim_grid(&self) -> (u32, u32) {
        crate::material_layers::detect_mesh_udim_grid(self)
    }

    pub fn uv_rip_corners(&mut self, selected_corners: &[u32], delta_uv: [f32; 2]) -> usize {
        crate::menu_ops::uv_rip_corners(self, selected_corners, delta_uv)
    }

    pub fn uv_randomize_islands(&mut self, max_offset: [f32; 2], max_rot_rad: f32, scale_range: [f32; 2], seed: u32) -> usize {
        crate::menu_ops::uv_randomize_islands(self, max_offset, max_rot_rad, scale_range, seed)
    }

    /// Marks any cached weight heatmap as stale after external skin-weight edits.
    pub fn invalidate_weight_preview(&mut self) {
        self.weight_preview_dirty = true;
    }

    /// Shows the heatmap of `group`, or restores the mesh's own colours when `None`.
    /// O(1) when `group` is already active and kept up-to-date incrementally by `weight_paint_dab`.
    pub fn show_weight_preview(&mut self, group: Option<u16>) {
        let Some(gid) = group else {
            self.weight_preview_group = None;
            self.weight_preview_dirty = false;
            self.show_weight_colors(None);
            return;
        };
        let vc = self.geom.vertex_count();
        if vc == 0 {
            return;
        }
        if self.weight_preview_group == Some(gid)
            && !self.weight_preview_dirty
            && self.weight_colors.as_ref().is_some_and(|c| c.len() == vc)
        {
            return;
        }
        let mut colors = self.weight_colors.take().unwrap_or_default();
        colors.resize(vc, [1.0; 4]);
        let bones = match self.attrs.get(crate::attr::AttrDomain::Vertex, crate::attr::semantic::SKIN_INDICES4) {
            Some(crate::attr::AttrColumn::U16x4(b)) => Some(b.as_slice()),
            _ => None,
        };
        let weights = self.attrs.get_vec4(crate::attr::AttrDomain::Vertex, crate::attr::semantic::SKIN_WEIGHTS4);
        let dst_p = colors.as_mut_ptr() as usize;
        crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for v in beg..end {
                let w = match (bones, weights) {
                    (Some(b), Some(ws)) if v < b.len() && v < ws.len() => {
                        weight_paint::get_vertex_group_weight(b, ws, v, gid)
                    }
                    _ => 0.0,
                };
                *dst.add(v) = weight_paint::weight_heatmap_color(w);
            }
        });
        self.weight_colors = Some(colors);
        self.weight_preview_group = Some(gid);
        self.weight_preview_dirty = false;
        self.note_new_colors();
    }

    /// Updates `weight_colors` and dirty VBO ranges strictly for `touched` vertices (`O(k)`).
    fn patch_weight_preview(&mut self, touched: &mut [u32]) {
        let Some(gid) = self.weight_preview_group else {
            return;
        };
        let vc = self.geom.vertex_count();
        let Some(colors) = self.weight_colors.as_mut().filter(|c| c.len() == vc) else {
            self.weight_preview_dirty = true;
            return;
        };
        let bones = match self.attrs.get(crate::attr::AttrDomain::Vertex, crate::attr::semantic::SKIN_INDICES4) {
            Some(crate::attr::AttrColumn::U16x4(b)) => Some(b.as_slice()),
            _ => None,
        };
        let weights = self.attrs.get_vec4(crate::attr::AttrDomain::Vertex, crate::attr::semantic::SKIN_WEIGHTS4);
        touched.sort_unstable();
        let mut range_start: Option<u32> = None;
        let mut range_end: u32 = 0;
        let flags = DirtyFlags::COLORS_PAINT.union(DirtyFlags::RENDER_PACKED);
        for &vid in touched.iter() {
            let v = vid as usize;
            if v >= vc {
                continue;
            }
            let w = match (bones, weights) {
                (Some(b), Some(ws)) if v < b.len() && v < ws.len() => {
                    weight_paint::get_vertex_group_weight(b, ws, v, gid)
                }
                _ => 0.0,
            };
            colors[v] = weight_paint::weight_heatmap_color(w);
            match range_start {
                None => {
                    range_start = Some(vid);
                    range_end = vid;
                }
                Some(_) if vid <= range_end.saturating_add(1) => {
                    range_end = vid;
                }
                Some(s) => {
                    self.dirty.mark_vertex_range(s, range_end - s + 1, flags);
                    range_start = Some(vid);
                    range_end = vid;
                }
            }
        }
        if let Some(s) = range_start {
            self.dirty.mark_vertex_range(s, range_end - s + 1, flags);
        }
    }

    /// Draws the mesh in `colors`, one for each vertex, instead of its own, or in its own again.
    pub fn show_weight_colors(&mut self, colors: Option<Vec<[f32; 4]>>) {
        self.weight_preview_group = None;
        self.weight_preview_dirty = false;
        if colors.is_none() && self.weight_colors.is_none() {
            return;
        }
        self.weight_colors = colors;
        self.note_new_colors();
    }

    /// Says that the vertex colours were replaced, so that every vertex is sent for drawing again.
    pub fn note_new_colors(&mut self) {
        self.dirty.mark_attribute_dirty(DirtyFlags::COLORS_PAINT, None);
    }

    pub(crate) fn colors_hidden(&self) -> bool {
        self.colors_hidden
    }

    /// Draws the mesh with or without its own colours. The mask and the colours of weights show either way.
    pub fn show_colors(&mut self, shown: bool) {
        if self.colors_hidden != shown {
            return;
        }
        self.colors_hidden = !shown;
        if self.attrs.color0_vertex().is_some() {
            self.note_new_colors();
        }
    }

    // --- Zero-Copy Render Sync (moonshine 48B layout + raw SoA) ---

    pub fn sync_moonshine_render_buffer(&mut self) -> &[DirtyRange] {
        let count = self.geom.vertex_count();
        let own = if self.colors_hidden { None } else { self.attrs.color0_vertex() };
        let colors = self.weight_colors.as_deref().filter(|c| c.len() == count).or(own);
        self.geom.sync_moonshine_render_buffer(&self.attrs, colors, &mut self.dirty)
    }

    #[inline]
    pub fn moonshine_vertices(&self) -> &[MoonshineVertex48] {
        &self.geom.moonshine_vertices
    }

    #[inline]
    pub fn clear_gpu_dirty_ranges(&mut self) {
        self.dirty.clear_gpu_dirty_ranges();
    }

    /// Returns `true` if this mesh has non-empty corner or vertex `UV0` coordinates.
    #[inline]
    pub fn has_uvs(&self) -> bool {
        self.attrs.uv0_corner().is_some_and(|u| !u.is_empty())
            || self.attrs.uv0_vertex().is_some_and(|u| !u.is_empty())
    }

    /// Whether the mesh has any `UV0`, per corner or per vertex.
    pub fn has_uv0(&self) -> bool {
        self.attrs.uv0_corner().is_some_and(|u| !u.is_empty()) || self.attrs.uv0_vertex().is_some_and(|u| !u.is_empty())
    }

    /// Expands corner-domain or vertex-domain `UV0` into an exact per-triangle-corner `Vec<[f32; 2]>`
    /// (length `tri_count * 3`), preserving UV seams cleanly across triangulated quads and n-gons.
    pub fn extract_triangle_uvs(&self) -> Vec<[f32; 2]> {
        triangle_uvs(&self.geom, self.topo.as_ref(), &self.attrs)
    }

    /// Borrows `UV0` zero-copy when already stored per triangle corner (`len == tri_count * 3`),
    /// falling back to [`Self::extract_triangle_uvs`] otherwise.
    pub fn borrow_triangle_uvs(&self) -> std::borrow::Cow<'_, [[f32; 2]]> {
        let tc = self.geom.tri_count();
        if tc == 0 {
            return std::borrow::Cow::Borrowed(&[]);
        }
        if let Some(cuv) = self.attrs.uv0_corner() {
            if cuv.len() == tc * 3 {
                return std::borrow::Cow::Borrowed(cuv);
            }
        }
        std::borrow::Cow::Owned(triangle_uvs(&self.geom, self.topo.as_ref(), &self.attrs))
    }
}

/// [`Mesh::extract_triangle_uvs`] of the parts of a mesh.
pub(crate) fn triangle_uvs(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore) -> Vec<[f32; 2]> {
    let tc = geom.tri_count();
    if tc == 0 {
        return Vec::new();
    }
    let corner_uvs = attrs.uv0_corner();
    // Triangle-corner UV layout (`len == tc * 3`, written by `uv_smart_project`, `uv_unwrap_slim`, `uv_unwrap_lscm`, etc.)
    // maps 1:1 with `geom.tri_indices` — never index it by HalfEdge ID!
    if let Some(cuv) = corner_uvs {
        if cuv.len() == tc * 3 {
            return cuv.to_vec();
        }
    }
    let vert_uvs = attrs.uv0_vertex();
    let mut out = vec![[0.0f32; 2]; tc * 3];
    if let (Some(cuv), Some(topo)) = (corner_uvs, topo) {
        let mut face_verts = Vec::with_capacity(8);
        let mut face_hes = Vec::with_capacity(8);
        let mut last_face = u32::MAX;
        for t in 0..tc {
            let f = geom.tri_to_face.get(t).copied().unwrap_or(u32::MAX);
            if f != last_face {
                face_verts.clear();
                face_hes.clear();
                if (f as usize) < topo.face_first_he.len() && topo.face_alive.get(f as usize) {
                    let start = topo.face_first_he[f as usize];
                    if start != crate::topology::NONE {
                        let mut cur = start;
                        for _ in 0..256 {
                            face_hes.push(cur);
                            face_verts.push(topo.he_origin[cur as usize]);
                            cur = topo.he_next[cur as usize];
                            if cur == start || cur == crate::topology::NONE {
                                break;
                            }
                        }
                    }
                }
                last_face = f;
            }
            let tb = t * 3;
            for c in 0..3 {
                let v = geom.tri_indices[tb + c];
                let mut uv = vert_uvs
                    .and_then(|vu| vu.get(v as usize).copied())
                    .unwrap_or([0.0, 0.0]);
                for (k, &fv) in face_verts.iter().enumerate() {
                    if fv == v {
                        let he = face_hes[k] as usize;
                        if he < cuv.len() {
                            uv = cuv[he];
                        }
                        break;
                    }
                }
                out[tb + c] = uv;
            }
        }
        return out;
    }
    if let Some(vuv) = vert_uvs {
        for t in 0..tc {
            let tb = t * 3;
            for c in 0..3 {
                let v = geom.tri_indices[tb + c] as usize;
                if v < vuv.len() {
                    out[tb + c] = vuv[v];
                }
            }
        }
    }
    out
}

/// Multi-mesh Scene container with stable `u64` mesh handles (safe across C ABI / Kotlin FFM / Rust).
#[derive(Debug, Default)]
pub struct Scene {
    next_id: u64,
    pub meshes: BTreeMap<u64, Mesh>,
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

    /// Puts a mesh made from settings into the scene, in place of the one made from them before if there is one.
    pub fn put_generated(&mut self, target: u64, mut generated: Mesh) -> u64 {
        if let Some(existing) = self.meshes.get_mut(&target) {
            existing.replace_generated(generated);
            return target;
        }
        generated.placement = Some(Mesh::IDENTITY_MAT4);
        self.add_mesh(generated)
    }

    /// Forgets old steps of the meshes with the longest histories, until all of them together hold no more than `max_bytes`.
    pub fn limit_history(&mut self, max_bytes: usize) {
        let mut held: Vec<(usize, u64)> = self.meshes.iter().map(|(&id, mesh)| (mesh.undo.held_bytes(), id)).collect();
        let mut total: usize = held.iter().map(|(bytes, _)| bytes).sum();
        held.sort_unstable();
        while total > max_bytes
            && let Some((bytes, id)) = held.pop()
            && let Some(mesh) = self.meshes.get_mut(&id)
        {
            let next = held.last().map_or(0, |(bytes, _)| *bytes);
            mesh.undo.keep_within(bytes.saturating_sub(total - max_bytes).max(next / 2));
            total = total - bytes + mesh.undo.held_bytes();
        }
    }

    pub fn duplicate_mesh(&mut self, id: u64) -> Option<u64> {
        let copy = self.meshes.get(&id)?.clone();
        Some(self.add_mesh(copy))
    }

    pub fn raycast_scene(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<crate::viewport::SceneRayHit> {
        crate::viewport::raycast_scene(self, origin, dir, t_max)
    }

    /// Enforces the scene-wide feature selection invariant:
    /// - A mesh may hold sub-element selection iff `allowed_domain.is_some()` and its ID is in `allowed_mesh_ids`.
    /// - Disallowed meshes have all three selection bitsets cleared and `MeshMode::Edit` reset to `MeshMode::Object`.
    /// - Allowed meshes keep only `allowed_domain` and have the other two selection bitsets cleared.
    ///
    /// Mutates and bumps `mesh.dirty.attribute_generation` only when a forbidden bitset actually has at least one
    /// set bit, making already-valid calls a zero-allocation, zero-dirty-bump O(M) fast no-op.
    /// Returns the number of meshes that had any forbidden selection or edit mode cleaned up.
    pub fn enforce_selection_invariant(
        &mut self,
        allowed_mesh_ids: &[u64],
        allowed_domain: Option<crate::selection::SelectionDomain>,
    ) -> u32 {
        use crate::selection::SelectionDomain;
        #[inline]
        fn has_any(bs: &crate::bitset::BitSet) -> bool {
            bs.as_words().iter().any(|&w| w != 0)
        }

        let mut cleaned_meshes = 0u32;
        for (&id, mesh) in &mut self.meshes {
            let mesh_allowed = allowed_domain.is_some() && allowed_mesh_ids.contains(&id);
            let mut attr_dirty = false;
            let mut mode_cleaned = false;
            if !mesh_allowed {
                if has_any(&mesh.attrs.vert_select) {
                    mesh.attrs.vert_select.clear_all();
                    attr_dirty = true;
                }
                if has_any(&mesh.attrs.edge_select) {
                    mesh.attrs.edge_select.clear_all();
                    attr_dirty = true;
                }
                if has_any(&mesh.attrs.face_select) {
                    mesh.attrs.face_select.clear_all();
                    attr_dirty = true;
                }
                if mesh.mode == MeshMode::Edit {
                    mesh.mode = MeshMode::Object;
                    mode_cleaned = true;
                }
            } else if let Some(dom) = allowed_domain {
                if dom != SelectionDomain::Vertex && has_any(&mesh.attrs.vert_select) {
                    mesh.attrs.vert_select.clear_all();
                    attr_dirty = true;
                }
                if dom != SelectionDomain::Edge && has_any(&mesh.attrs.edge_select) {
                    mesh.attrs.edge_select.clear_all();
                    attr_dirty = true;
                }
                if dom != SelectionDomain::Face && has_any(&mesh.attrs.face_select) {
                    mesh.attrs.face_select.clear_all();
                    attr_dirty = true;
                }
            }
            if attr_dirty {
                mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            }
            if attr_dirty || mode_cleaned {
                cleaned_meshes += 1;
            }
        }
        cleaned_meshes
    }
}

/// Whether a triangle holds a point. Exact, as the triangles of dense meshes are tiny in the UVs.
pub(crate) fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let side = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let sides = [side(a, b), side(b, c), side(c, a)];
    let in_reach = [0, 1].iter().all(|&k| p[k] >= a[k].min(b[k]).min(c[k]) && p[k] <= a[k].max(b[k]).max(c[k]));
    in_reach && (sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0))
}

/// The triangle that holds a point of the UVs, or else the one whose middle is nearest, unless that is far away.
pub(crate) fn uv_triangle_near(p: [f32; 2], uvs: &[[f32; 2]]) -> Option<usize> {
    const REACH: f32 = 0.015;
    let mut best = (f32::INFINITY, None);
    for (t, tri) in uvs.chunks_exact(3).enumerate() {
        if point_in_tri_2d(p, tri[0], tri[1], tri[2]) {
            return Some(t);
        }
        let middle = [0, 1].map(|k| (tri[0][k] + tri[1][k] + tri[2][k]) / 3.0);
        let away = (p[0] - middle[0]).powi(2) + (p[1] - middle[1]).powi(2);
        if away < best.0 {
            best = (away, Some(t));
        }
    }
    best.1.filter(|_| best.0 <= REACH)
}

/// The faces that triangles were cut from, put back together and numbered without gaps. Triangles
/// that share a number but do not make one simple face become faces of their own.
struct PolygonFaces {
    offsets: Vec<u32>,
    verts: Vec<u32>,
    tri_to_face: Vec<u32>,
    /// The number each face had before.
    old_ids: Vec<u32>,
}

impl PolygonFaces {
    fn of(geom: &GeometryStore) -> Option<Self> {
        let tc = geom.tri_count();
        if tc == 0 || geom.tri_to_face.len() != tc {
            return None;
        }
        let max_fid = geom.tri_to_face.iter().copied().max().unwrap_or(0) as usize;
        if max_fid > tc.saturating_mul(4).saturating_add(1024) {
            return None;
        }
        let mut starts = vec![0u32; max_fid + 2];
        let mut has_poly = false;
        for t in 0..tc {
            let slot = geom.tri_to_face[t] as usize + 1;
            starts[slot] += 1;
            if starts[slot] > 1 {
                has_poly = true;
            }
        }
        if !has_poly {
            // Every triangle already has its own distinct face ID -> no quads/n-gons to reconstruct.
            return None;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut cursor = starts[..max_fid + 1].to_vec();
        let mut face_tris_flat = vec![0usize; tc];
        for t in 0..tc {
            let fid = geom.tri_to_face[t] as usize;
            let dst = cursor[fid] as usize;
            face_tris_flat[dst] = t;
            cursor[fid] += 1;
        }
        let mut offsets: Vec<u32> = Vec::with_capacity(max_fid + 2);
        let mut verts: Vec<u32> = Vec::with_capacity(tc * 3);
        offsets.push(0);
        let mut tri_to_face = vec![0u32; tc];
        let mut old_ids: Vec<u32> = Vec::with_capacity(max_fid + 1);
        let mut next_map: crate::det_hash::DetHashMap<u32, u32> =
            crate::det_hash::DetHashMap::with_capacity_and_hasher(8, Default::default());
        let mut edge_set: crate::det_hash::DetHashSet<(u32, u32)> =
            crate::det_hash::DetHashSet::with_capacity_and_hasher(12, Default::default());

        for old_id in 0..=max_fid {
            let tris = &face_tris_flat[starts[old_id] as usize..starts[old_id + 1] as usize];
            if tris.is_empty() {
                continue;
            }
            if tris.len() == 1 {
                tri_to_face[tris[0]] = old_ids.len() as u32;
                old_ids.push(old_id as u32);
                let tb = tris[0] * 3;
                verts.extend_from_slice(&geom.tri_indices[tb..tb + 3]);
                offsets.push(verts.len() as u32);
                continue;
            }
            if tris.len() == 2 {
                let b0 = tris[0] * 3;
                let b1 = tris[1] * 3;
                let t0 = [geom.tri_indices[b0], geom.tri_indices[b0 + 1], geom.tri_indices[b0 + 2]];
                let t1 = [geom.tri_indices[b1], geom.tri_indices[b1 + 1], geom.tri_indices[b1 + 2]];
                let mut quad: Option<[u32; 4]> = None;
                'find_diag: for k in 0..3 {
                    let u = t0[k];
                    let v = t0[(k + 1) % 3];
                    for m in 0..3 {
                        if t1[m] == v && t1[(m + 1) % 3] == u {
                            let opp = t1[(m + 2) % 3];
                            if t0[0] != t0[1]
                                && t0[1] != t0[2]
                                && t0[2] != t0[0]
                                && opp != t0[0]
                                && opp != t0[1]
                                && opp != t0[2]
                            {
                                quad = Some(match k {
                                    0 => [t0[1], t0[2], t0[0], opp],
                                    1 => [t0[0], t0[1], opp, t0[2]],
                                    _ => [t0[0], t0[1], t0[2], opp],
                                });
                            }
                            break 'find_diag;
                        }
                    }
                }
                if let Some(q) = quad {
                    let new_fid = old_ids.len() as u32;
                    tri_to_face[tris[0]] = new_fid;
                    tri_to_face[tris[1]] = new_fid;
                    old_ids.push(old_id as u32);
                    verts.extend_from_slice(&q);
                    offsets.push(verts.len() as u32);
                    continue;
                }
            }
            // Cancel internal diagonals `(a, b)` paired with `(b, a)` within the same polygon face.
            edge_set.clear();
            for &t in tris {
                let tb = t * 3;
                let tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
                for k in 0..3 {
                    let a = tri[k];
                    let b = tri[(k + 1) % 3];
                    if !edge_set.remove(&(b, a)) {
                        edge_set.insert((a, b));
                    }
                }
            }
            let boundary_len = edge_set.len();
            if boundary_len < 3 {
                for &t in tris {
                    tri_to_face[t] = old_ids.len() as u32;
                    old_ids.push(old_id as u32);
                    let tb = t * 3;
                    verts.extend_from_slice(&geom.tri_indices[tb..tb + 3]);
                    offsets.push(verts.len() as u32);
                }
                continue;
            }
            next_map.clear();
            // A face cut into triangles has two fewer of them than corners. One that surrounds a vertex
            // or lies in several pieces has not.
            let mut simple = tris.len() + 2 == boundary_len;
            // The first corner of the face that is on its rim, so that the same face always starts there.
            let start = tris
                .iter()
                .flat_map(|&t| (0..3).map(move |k| (t * 3 + k, t * 3 + (k + 1) % 3)))
                .map(|(a, b)| (geom.tri_indices[a], geom.tri_indices[b]))
                .find(|edge| edge_set.contains(edge))
                .map_or(0, |edge| edge.0);
            for &(a, b) in &edge_set {
                if next_map.insert(a, b).is_some() {
                    simple = false;
                    break;
                }
            }
            if simple {
                let base_len = verts.len();
                let mut cur = start;
                let mut ok = true;
                for walked in 0..boundary_len {
                    verts.push(cur);
                    if let Some(&nx) = next_map.get(&cur) {
                        cur = nx;
                        if cur == start && walked + 1 < boundary_len {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && cur == start {
                    tris.iter().for_each(|&t| tri_to_face[t] = old_ids.len() as u32);
                    old_ids.push(old_id as u32);
                    offsets.push(verts.len() as u32);
                    continue;
                }
                verts.truncate(base_len);
            }
            for &t in tris {
                tri_to_face[t] = old_ids.len() as u32;
                old_ids.push(old_id as u32);
                let tb = t * 3;
                verts.extend_from_slice(&geom.tri_indices[tb..tb + 3]);
                offsets.push(verts.len() as u32);
            }
        }
        Some(Self { offsets, verts, tri_to_face, old_ids })
    }
}

#[cfg(test)]
mod selection_invariant_tests {
    use super::*;
    use crate::primitives::make_cube;
    use crate::selection::SelectionDomain;

    fn seed_mixed_selection(mesh: &mut Mesh) {
        mesh.set_mode(MeshMode::Edit);
        mesh.attrs.vert_select.set(0, true);
        mesh.attrs.vert_select.set(1, true);
        mesh.attrs.edge_select.set(0, true);
        mesh.attrs.edge_select.set(2, true);
        mesh.attrs.face_select.set(0, true);
    }

    #[test]
    fn unselected_mesh_with_mixed_selection_and_edit_mode_is_wiped() {
        let mut scene = Scene::new();
        let kept = scene.add_mesh(make_cube(2.0));
        let other = scene.add_mesh(make_cube(2.0));
        seed_mixed_selection(scene.get_mut(kept).unwrap());
        seed_mixed_selection(scene.get_mut(other).unwrap());

        let other_gen_before = scene.get(other).unwrap().dirty.attribute_generation;
        let cleaned = scene.enforce_selection_invariant(&[kept], Some(SelectionDomain::Edge));
        assert_eq!(cleaned, 2);

        let m_other = scene.get(other).unwrap();
        assert_eq!(m_other.attrs.vert_select.count_ones(), 0);
        assert_eq!(m_other.attrs.edge_select.count_ones(), 0);
        assert_eq!(m_other.attrs.face_select.count_ones(), 0);
        assert_eq!(m_other.mode, MeshMode::Object);
        assert_eq!(m_other.dirty.attribute_generation, other_gen_before + 1);
    }

    #[test]
    fn selected_mesh_keeps_only_allowed_domain_and_wipes_other_two() {
        let mut scene = Scene::new();
        let id = scene.add_mesh(make_cube(2.0));
        seed_mixed_selection(scene.get_mut(id).unwrap());

        let gen_before = scene.get(id).unwrap().dirty.attribute_generation;
        let cleaned = scene.enforce_selection_invariant(&[id], Some(SelectionDomain::Edge));
        assert_eq!(cleaned, 1);

        let m = scene.get(id).unwrap();
        assert_eq!(m.mode, MeshMode::Edit);
        assert_eq!(m.attrs.vert_select.count_ones(), 0);
        assert_eq!(m.attrs.edge_select.count_ones(), 2);
        assert_eq!(m.attrs.face_select.count_ones(), 0);
        assert_eq!(m.dirty.attribute_generation, gen_before + 1);
    }

    #[test]
    fn none_domain_wipes_all_domains_and_resets_edit_mode_to_object() {
        let mut scene = Scene::new();
        let a = scene.add_mesh(make_cube(2.0));
        let b = scene.add_mesh(make_cube(2.0));
        seed_mixed_selection(scene.get_mut(a).unwrap());
        scene.get_mut(b).unwrap().set_mode(MeshMode::Sculpt);
        scene.get_mut(b).unwrap().attrs.vert_select.set(0, true);

        let cleaned = scene.enforce_selection_invariant(&[a, b], None);
        assert_eq!(cleaned, 2);

        let ma = scene.get(a).unwrap();
        assert_eq!(ma.mode, MeshMode::Object);
        assert_eq!(ma.attrs.vert_select.count_ones(), 0);
        assert_eq!(ma.attrs.edge_select.count_ones(), 0);
        assert_eq!(ma.attrs.face_select.count_ones(), 0);

        let mb = scene.get(b).unwrap();
        assert_eq!(mb.mode, MeshMode::Sculpt, "Non-Edit modes such as Sculpt must be preserved");
        assert_eq!(mb.attrs.vert_select.count_ones(), 0);
        assert_eq!(mb.attrs.edge_select.count_ones(), 0);
        assert_eq!(mb.attrs.face_select.count_ones(), 0);
    }

    #[test]
    fn clean_second_call_is_zero_dirty_bump_noop() {
        let mut scene = Scene::new();
        let a = scene.add_mesh(make_cube(2.0));
        let b = scene.add_mesh(make_cube(2.0));
        seed_mixed_selection(scene.get_mut(a).unwrap());
        seed_mixed_selection(scene.get_mut(b).unwrap());

        assert_eq!(scene.enforce_selection_invariant(&[a], Some(SelectionDomain::Face)), 2);
        let gen_a = scene.get(a).unwrap().dirty.attribute_generation;
        let gen_b = scene.get(b).unwrap().dirty.attribute_generation;

        assert_eq!(scene.enforce_selection_invariant(&[a], Some(SelectionDomain::Face)), 0);
        assert_eq!(scene.get(a).unwrap().dirty.attribute_generation, gen_a);
        assert_eq!(scene.get(b).unwrap().dirty.attribute_generation, gen_b);
    }
}
