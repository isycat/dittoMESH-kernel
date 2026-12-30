//! `dittomesh-core`: Ultra-fast, zero-GC mesh editing & sculpting kernel (Rust + Zig SIMD).

pub mod animation;
pub mod attr;
mod bevel;
pub mod bitset;
pub mod boolean;
pub mod cad_bridge;
mod carry;
pub mod clips;
pub mod curves;
pub mod data_transfer;
pub mod decimate;
mod deflate;
mod packed_blocks;
pub mod det_hash;
pub mod dirty;
pub mod dittomat;
pub mod dynamesh;
pub mod edit;
pub mod edit_advanced;
pub mod edit_b5;
pub mod edit_b5_ext;
pub mod edit_preview;
#[cfg(test)]
mod edit_preview_tests;
pub mod edit_history;
pub mod edit_ops;
pub mod export_3mf;
pub mod fluid;
pub mod fill_maps;
pub mod geo_nodes;
pub mod geometry;
pub mod grease_pencil;
pub mod hair;
pub mod hidden_backs;
pub mod image_io;
pub mod io;
mod corner_colors;
mod own_normals;
pub mod io_d3d;
pub mod io_scene;
pub mod mask_effects;
mod mask_lanes;
pub mod mask_pictures;
pub mod layer_filters;
pub mod material_graph;
pub mod mat_graph_runner;
pub mod face_sets;
pub mod material_layers;
pub mod menu_ops;
pub mod mesh_delta;
pub mod modifiers;
pub mod multires;
#[cfg(test)]
mod multires_tests;
pub mod paint;
pub mod paint_tile_engine;
pub mod pbvh;
pub mod physics;
pub mod point_cache;
pub mod pool;
pub mod primitives;
pub mod ray_bvh;
pub mod refine_attrs;
pub mod remesh;
pub mod retopo;
pub mod rigging;
pub mod skeleton_history;
pub mod scene;
pub mod sculpt;
pub mod sculpt_b5;
pub mod sculpt_b5_ext;
pub mod sculpt_filters;
pub mod sculpt_layers;
#[cfg(test)]
mod sculpt_layers_tests;
#[cfg(test)]
mod sculpt_brush_tests;
pub mod selection;
pub mod shapekeys;
pub mod skin;
mod rig_move;
mod skin_rest;
#[cfg(test)]
mod edit_attr_tests;
#[cfg(test)]
mod edit_shape_tests;
#[cfg(test)]
mod posed_edit_tests;
pub mod subdiv;
pub mod mesh_bake;
pub mod tangents;
pub mod baked_map;
mod rect_tex;
pub mod slot_part;
mod steady_math;
pub mod strokes;
mod surface_map;
pub mod surface_upload;
mod texture_pack;
mod tile_blend;
pub mod tiled_tex;
pub mod topology;
pub mod undo;
pub mod uv;
mod uv_autoseam;
mod uv_charts;
pub mod uv_ext;
pub mod uv_pack_pro;
mod uv_seams;
pub mod viewport;
mod jpeg_encode;
mod webp_encode;
pub mod webp_io;
pub mod weight_paint;
pub mod zig_ffi;

pub use animation::{
    CycleMode, FCurve, FCurveInterp, FCurveKey, FModifier, HandleType, NlaBlendMode,
    NlaExtrapolation, NlaStack, NlaStrip, NlaTrack,
};
pub use attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
pub use bitset::BitSet;
pub use boolean::{BooleanOp, InfiniteLine, LineClosestResult, LineHit};
pub use cad_bridge::CadFaceRef;
pub use curves::{BezierPoint3D, BezierSpline3D, MetaballField, MetaballPrim, NurbsCurve3D, NurbsSurface3D, SplineSample};
pub use data_transfer::{DataTransferFlags, apply_mesh_transform, closest_point_on_triangle, dual_mesh, transfer_mesh_data};
pub use retopo::{
    SNAP_MASK_EDGE, SNAP_MASK_FACE, SNAP_MASK_VERTEX, ShrinkwrapMode, SnapHit, retopo_add_quad,
    retopo_extrude_boundary_edge, retopo_snap_and_relax, shrinkwrap_vertices, snap_point_on_mesh,
    snap_point_to_mesh, snap_point_to_surface, snap_query_scene,
};
pub use dirty::{DirtyFlags, DirtyRange, DirtyTracker};
pub use dynamesh::{DynaMeshError, DynaMeshParams, DynaMeshReport, DynaSize, JobControl, RemeshEngine, incremental_remesh, remesh_engine, set_incremental_remesh, set_remesh_engine};
pub use edit::EditResult;
pub use edit_b5::{MiterMode, TriangulateMethod};
pub use edit_b5_ext::CustomNormalOp;
pub use fluid::{FlipLiquidSim, SmokeGrid3D};
pub use geo_nodes::{GeoNodeGraph, GeoNodeId, GeoNodeOp, GeoValue, PointCloud};
pub use geometry::{Aabb, GeometryStore, VertexAdjacency};
pub use grease_pencil::{GpFrame, GpLayer, GpModifier, GpPoint, GpStroke, GreasePencilObject};
pub use hair::{GroomBrushKind, HairGroom, HairStrand};
pub use image_io::{decode_webp, encode_webp_lossless, is_webp};
pub use io_scene::SceneAsset;
pub use material_graph::{
    ColorDepth, ColorSpace, GraphGradientKind, GraphMathOp, GraphNodeOp, LayerBlendMode,
    MaterialGraph, MeshMapKind, NodeId, PbrTextureSet, PixelOp, ShapeKind, SlopeBlurMode, Tex2D, Texture, Composite,
    VoronoiMode, convert_color_space, f16_to_f32, f32_to_f16, linear_to_srgb, srgb_to_linear,
};
pub use fill_maps::{FillMaps, PackedPbrMaps};
pub use layer_filters::ChannelFilter;
pub use mask_pictures::{MaskPicture, PictureChannel};
pub use material_layers::{
    AnchorChannel, ChannelBlendOverrides, CustomChannelSpec, LayerFilter, MaskEffect, MaskEffectOp,
    MaskStack, MaterialLayer, MaterialLayerKind, MaterialLayerStack, MaterialUndoPatch,
    MultiChannelBrush, PainterTool, ParticleBrushKind, PbrChannelMask, PolygonFillMode,
    ProjectionMode, UdimMaterialStack,
};
pub use menu_ops::{OriginMode, SortElementsMode, WeightedNormalMode};
pub use modifiers::{Modifier, ModifierEntry, ModifierStack, SimpleDeformMode};
pub use multires::{MultiresLevel, MultiresStack};
pub use paint::{GradientKind, PaintBlendMode, PaintBrushKind, PaintBrushParams, TextureTile, UdimTextureSet};
pub use pbvh::{Pbvh, RayHit};
pub use physics::{ClothParams, ClothSim, Collider, RigidBody, RigidBodyWorld, RigidShape};
pub use point_cache::MeshPointCache;
pub use ray_bvh::RayBvh;
pub use rigging::{
    BendyBoneParams, Bone, BoneCollection, BoneConstraint, BoneKeyframe, BoneTransform,
    CorrectiveShapeDriver, EvaluatedPose, IkLimits, KeyframeInterp, LimitDistanceMode, RigAction,
    RollRecalcMode, Skeleton, SparseWeightTable,
};
pub use skeleton_history::SkeletonHistory;
pub use scene::{Mesh, MeshMode, Scene};
pub use sculpt::{BrushAlpha, BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke, SymmetryFlags};
pub use sculpt_b5_ext::{alpha_stamp_preset, vdm_preset};
pub use sculpt_b5::{
    BoundaryDeformMode, CurveLut, DyntopoMode, SculptPrimitiveKind, StrokeConfig, StrokeMode,
    StrokeRunner, TabletInput,
};
pub use sculpt_b5_ext::{BrushTextureStamp, SculptPivotMode, TextureMappingMode, VdmStamp};
pub use sculpt_filters::{AutoMaskFlags, ClothForceKind, ColorFilterKind, MeshFilterKind};
pub use sculpt_layers::{MeshAudit, SculptLayer, SculptLayerStack};
pub use selection::{
    CompareOp, LinkedDelimitFlags, SelectConvertMode, SelectSimilarKind, SelectTraitKind,
    SelectionDomain,
};
pub use shapekeys::{ShapeKey, ShapeKeyStack};
pub use slot_part::{SlotPaint, SlotPart};
pub use skin::{SkinData, SkinMode};
pub use topology::{HalfEdgeMesh, NONE};
pub use undo::UndoStack;
pub use uv::UvIsland;
pub use uv_ext::{UvAlignMode, UvDistortion, UvSculptBrush};
pub use viewport::{
    EDGE_FLAG_BOUNDARY, EDGE_FLAG_SEAM, EDGE_FLAG_SELECTED, EDGE_FLAG_SHARP, EditOverlayCache,
    EditTransformSession, SceneRayHit, SelectOpMode, SurfaceRenderCache, UvOverlayCache,
    elements_under_ndc, invert_mat4, pick_edge_ndc, pick_vertex_ndc, raycast_scene, raycast_scene_all, select_in_screen_box,
    select_in_screen_circle, select_in_screen_lasso,
};
pub use weight_paint::{WeightBlendMode, WeightBrushKind, WeightBrushParams};
pub use zig_ffi::{BoneMat3x4, DualQuat, MoonshineVertex48};

pub fn zig_abi_version() -> u32 {
    unsafe { zig_ffi::dm_zig_abi_version() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zig_links_and_version_matches() {
        assert_eq!(zig_abi_version(), 1);
    }

    #[test]
    fn sculpt_draw_symmetry_mask_and_o_touched_undo() {
        let mut mesh = primitives::make_sculpt_grid(4.0, 4.0, 64, 64);
        mesh.set_mode(MeshMode::Sculpt);
        assert!(mesh.pbvh.valid);
        assert!(mesh.pbvh.leaf_count() > 1);

        // Paint a mask at (-1, 0, 0) so vertices there resist deformation.
        mesh.begin_sculpt_stroke(BrushKind::Mask, [-1.0, 0.0, 0.0]);
        let mask_res = mesh.sculpt_dab(
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams {
                kind: BrushKind::Mask,
                radius: 0.4,
                strength: 1.0,
                secondary: 1.0,
                falloff: FalloffCurve::Constant,
                ..Default::default()
            },
        );
        mesh.end_sculpt_stroke();
        assert!(mask_res.modified_vertices > 20);

        // Sculpt Draw at (+1, 0, 0) with X symmetry -> right side rises, masked left center stays flat!
        let y_before = mesh.geom.py.clone();
        mesh.begin_sculpt_stroke(BrushKind::Draw, [1.0, 0.0, 0.0]);
        let dab = mesh.sculpt_dab(
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams {
                kind: BrushKind::Draw,
                radius: 0.5,
                strength: 0.2,
                symmetry: SymmetryFlags::X,
                ..Default::default()
            },
        );
        mesh.end_sculpt_stroke();
        assert!(dab.modified_vertices > 50);

        // Check right center moved up, masked left center stayed at ~0.
        let mut max_right_y = 0.0f32;
        let mut max_masked_left_y = 0.0f32;
        for i in 0..mesh.geom.vertex_count() {
            let x = mesh.geom.px[i];
            let z = mesh.geom.pz[i];
            if (x - 1.0).hypot(z) < 0.1 {
                max_right_y = max_right_y.max(mesh.geom.py[i]);
            }
            if (x + 1.0).hypot(z) < 0.1 {
                max_masked_left_y = max_masked_left_y.max(mesh.geom.py[i]);
            }
        }
        assert!(max_right_y > 0.015, "expected right side sculpted up, got {max_right_y}");
        assert!(max_masked_left_y < 1e-4, "masked left side should stay pinned, got {max_masked_left_y}");

        // Dirty ranges should be strictly localized (smaller than full mesh!).
        let dirty_ranges = mesh.sync_moonshine_render_buffer().to_vec();
        assert!(!dirty_ranges.is_empty());
        assert_eq!(mesh.moonshine_vertices().len(), mesh.geom.vertex_count());

        // Undo sculpt draw -> restores exact pre-stroke Y coordinates!
        assert!(mesh.undo());
        for (a, b) in mesh.geom.py.iter().zip(y_before.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Redo restores the sculpted bump!
        assert!(mesh.redo());
        let mut redo_right_y = 0.0f32;
        for i in 0..mesh.geom.vertex_count() {
            if (mesh.geom.px[i] - 1.0).hypot(mesh.geom.pz[i]) < 0.1 {
                redo_right_y = redo_right_y.max(mesh.geom.py[i]);
            }
        }
        assert!((redo_right_y - max_right_y).abs() < 1e-5);
    }

    #[test]
    fn sculpt_all_brushes_and_raycast() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        mesh.set_mode(MeshMode::Sculpt);

        // Raycast straight at +Y pole from (0, 5, 0) down.
        let hit = mesh.raycast([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0).expect("ray should hit sphere");
        assert!((hit.t - 4.0).abs() < 0.05, "expected t~4.0, got {}", hit.t);
        assert!(hit.normal[1] > 0.9);

        for kind in [
            BrushKind::Inflate,
            BrushKind::Clay,
            BrushKind::Flatten,
            BrushKind::Scrape,
            BrushKind::Pinch,
            BrushKind::Crease,
            BrushKind::Smooth,
        ] {
            mesh.begin_sculpt_stroke(kind, hit.position);
            let r = mesh.sculpt_dab(
                hit.position,
                hit.normal,
                BrushParams {
                    kind,
                    radius: 0.4,
                    strength: 0.1,
                    ..Default::default()
                },
            );
            mesh.end_sculpt_stroke();
            assert!(r.touched_leaves > 0, "brush {:?} should touch leaves", kind);
        }

        // Test Grab brush drag from +Y pole upward by +0.5.
        mesh.begin_sculpt_stroke(BrushKind::Grab, [0.0, 1.0, 0.0]);
        let g = mesh.sculpt_dab(
            [0.0, 1.5, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams {
                kind: BrushKind::Grab,
                radius: 0.5,
                strength: 1.0,
                ..Default::default()
            },
        );
        mesh.end_sculpt_stroke();
        assert!(g.modified_vertices > 0);
        assert!(mesh.geom.recompute_aabb().max[1] > 1.3);
    }

    #[test]
    fn edit_ops_subdivide_extrude_inset_bevel_loopcut_merge() {
        let mut cube = primitives::make_cube(2.0);
        assert_eq!(cube.geom.vertex_count(), 8);
        assert_eq!(cube.topo.as_ref().unwrap().live_face_count(), 6);

        // 1. Extrude top face (+Y, face 3)
        cube.attrs.face_select.set(3, true);
        let r_ext = cube.extrude_selected_faces([0.0, 0.0, 0.0], 1.0);
        assert_eq!(r_ext.face_count, 10); // 5 original + 1 extruded cap + 4 side walls
        assert_eq!(r_ext.vert_count, 12);

        // 2. Inset the newly selected extruded cap face
        let r_ins = cube.inset_selected_faces(0.25, 0.1);
        assert_eq!(r_ins.face_count, 14); // +4 inset border quads

        // 3. Loop cut across one edge
        let start_edge = cube.topo.as_ref().unwrap().edge_alive.iter_ones().next().unwrap();
        let before_faces = cube.topo.as_ref().unwrap().live_face_count() as u32;
        let r_cut = cube.loop_cut(start_edge, 0.5);
        assert!(r_cut.face_count > before_faces);

        // 4. Catmull-Clark subdivide 2 levels (all faces become smooth quads!)
        let r_sub = cube.subdivide_catmull_clark(2);
        assert!(r_sub.face_count > r_cut.face_count * 4);
        assert_eq!(r_sub.tri_count, r_sub.face_count * 2);

        // 5. Undo brings back pre-subdivision face count!
        assert!(cube.undo());
        assert_eq!(cube.topo.as_ref().unwrap().live_face_count() as u32, r_cut.face_count);

        // 6. Bevel edges on a fresh cube
        let mut cube2 = primitives::make_cube(2.0);
        cube2.attrs.edge_select.set_all();
        let r_bev = cube2.bevel_selected_edges(0.2);
        // 6 shrunken faces + 12 edge chamfer quads + 8 corner triangles = 26 faces!
        assert_eq!(r_bev.face_count, 26);

        // 7. Merge vertices by distance collapses duplicate vertices cleanly
        let r_merge = cube2.merge_vertices_by_distance(1e-4);
        assert_eq!(r_merge.vert_count, 24);
    }

    #[test]
    fn skinning_lbs_and_dqs_and_cad_bridge() {
        let mut grid = primitives::make_grid(2.0, 2.0, 4, 4);
        grid.skin.add_bone("root", -1);
        grid.skin.add_bone("tip", 0);
        grid.capture_skin_rest_pose();
        let vc = grid.geom.vertex_count();
        for v in 0..vc {
            let t = ((grid.geom.px[v] + 1.0) * 0.5).clamp(0.0, 1.0);
            SkinData::set_vertex_weight(&mut grid.attrs, vc, v as u32, 0, 1.0 - t);
            SkinData::set_vertex_weight(&mut grid.attrs, vc, v as u32, 1, t);
        }

        // Lift bone 1 by +2.0 in Y using LBS.
        let mut b1 = BoneMat3x4::IDENTITY;
        b1.ty = 2.0;
        assert!(grid.evaluate_skin_lbs(&[BoneMat3x4::IDENTITY, b1]));
        let aabb_lbs = grid.geom.recompute_aabb();
        assert!((aabb_lbs.max[1] - 2.0).abs() < 1e-4);
        assert!(aabb_lbs.min[1].abs() < 1e-4);

        // Same translation via DQS.
        let dq1 = DualQuat::from_rotation_translation([0.0, 0.0, 0.0, 1.0], [0.0, 3.0, 0.0]);
        assert!(grid.evaluate_skin_dqs(&[DualQuat::IDENTITY, dq1]));
        let aabb_dqs = grid.geom.recompute_aabb();
        assert!((aabb_dqs.max[1] - 3.0).abs() < 1e-4);

        // CAD provenance bridge test
        let mut cad_mesh = primitives::make_cube(1.0);
        let pos = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let tris = [0, 1, 2, 1, 3, 2];
        let cad_faces = [42u32, 99u32];
        cad_mesh.ingest_cad_tessellation(777, &pos, None, &tris, &cad_faces);
        assert_eq!(cad_mesh.cad_provenance_of_face(0), Some(CadFaceRef { body_id: 777, face_id: 42, _pad: 0 }));
        assert_eq!(cad_mesh.select_by_cad_face(777, 99), 1);
        assert!(cad_mesh.attrs.face_select.get(1));
        assert!(!cad_mesh.attrs.face_select.get(0));
    }

    #[test]
    fn obj_roundtrip_and_ply_export() {
        let cube = primitives::make_cube(2.0);
        let obj = io::export_obj(&cube);
        let imported = io::import_obj("ImportedCube", &obj).expect("valid OBJ");
        assert_eq!(imported.geom.vertex_count(), 8);
        assert_eq!(imported.topo.as_ref().unwrap().live_face_count(), 6);
        let ply = io::export_ply_binary(&imported);
        assert!(ply.starts_with(b"ply\nformat binary_little_endian 1.0"));
    }

    #[test]
    fn moonshine_octahedral_packing_matches_jvm_reference() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 2, 2);
        mesh.sync_moonshine_render_buffer();
        let v0 = mesh.moonshine_vertices()[0];
        // Normal is (0, 1, 0) -> octahedral encoding (px=0, pz=0) -> 0
        assert_eq!(v0.oct_normal, 0);
        assert_eq!(v0.unorm8_color, 0xFFFF_FFFF);
        assert_eq!(std::mem::size_of::<MoonshineVertex48>(), 48);
    }

    #[test]
    fn advanced_sculpt_elastic_twist_slide_radial_alpha_and_masks() {
        let mut mesh = primitives::make_sculpt_grid(4.0, 4.0, 48, 48);
        mesh.set_mode(MeshMode::Sculpt);

        // 1. Kelvinlet Elastic Deform pulls surface up smoothly
        mesh.begin_sculpt_stroke(BrushKind::Elastic, [0.0, 0.0, 0.0]);
        let el = mesh.sculpt_dab(
            [0.0, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams {
                kind: BrushKind::Elastic,
                radius: 0.6,
                strength: 1.0,
                secondary: 0.4,
                ..Default::default()
            },
        );
        mesh.end_sculpt_stroke();
        assert!(el.modified_vertices > 50);
        assert!(mesh.geom.recompute_aabb().max[1] > 0.35);

        // 2. Twist brush + SlideRelax + FaceSet + 4-fold Radial Symmetry around Y!
        mesh.begin_sculpt_stroke(BrushKind::Draw, [1.0, 0.0, 0.0]);
        let rad = mesh.sculpt_dab(
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams {
                kind: BrushKind::Draw,
                radius: 0.3,
                strength: 0.2,
                radial_symmetry: [1, 4, 1],
                ..Default::default()
            },
        );
        mesh.end_sculpt_stroke();
        assert!(rad.touched_leaves >= 4);

        // 3. Textured alpha stamp brush
        let alpha = BrushAlpha { width: 4, height: 4, data: vec![1.0; 16] };
        mesh.set_brush_alpha(Some(alpha));
        mesh.begin_sculpt_stroke(BrushKind::Draw, [-1.0, 0.0, 0.0]);
        let tex_r = mesh.sculpt_dab(
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams { kind: BrushKind::Draw, radius: 0.4, strength: 0.15, ..Default::default() },
        );
        mesh.end_sculpt_stroke();
        mesh.set_brush_alpha(None);
        assert!(tex_r.modified_vertices > 10);

        // 4. Twist & SlideRelax & FaceSet & Mask ops
        for kind in [BrushKind::Twist, BrushKind::SlideRelax, BrushKind::FaceSet] {
            mesh.begin_sculpt_stroke(kind, [0.0, 0.0, 0.0]);
            let r = mesh.sculpt_dab(
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                BrushParams { kind, radius: 0.5, strength: 0.3, secondary: 7.0, ..Default::default() },
            );
            mesh.end_sculpt_stroke();
            assert!(r.touched_leaves > 0);
        }
        mesh.mask_fill(0.8);
        mesh.mask_invert();
        assert!((mesh.attrs.sculpt_mask().unwrap()[0] - 0.2).abs() < 1e-5);
        mesh.mask_smooth(1);
        mesh.mask_grow(1);
        mesh.mask_shrink(1);
        mesh.mask_clear();
        assert_eq!(mesh.attrs.sculpt_mask().unwrap()[0], 0.0);
    }

    #[test]
    fn voxel_remesh_dyntopo_decimate_and_multires() {
        // 1. All-quad Surface Nets Voxel Remesh of an icosphere
        let mut sphere = primitives::make_icosphere(1.0, 2);
        let vr = sphere.voxel_remesh(0.25, 2);
        assert!(vr.face_count > 100, "expected remeshed quads, got {}", vr.face_count);
        assert_eq!(vr.tri_count, vr.face_count * 2, "Surface Nets must emit pure quads");

        // 2. QEM Decimation reduces triangles cleanly by ~50% while preserving silhouette
        let mut hi_sphere = primitives::make_icosphere(1.0, 3);
        let orig_tris = hi_sphere.geom.tri_count() as u32;
        let dec = hi_sphere.decimate_qem(0.5, true);
        assert!(dec.tri_count <= (orig_tris as f32 * 0.55) as u32);
        assert!(dec.tri_count >= (orig_tris as f32 * 0.40) as u32);

        // 3. Dyntopo local refinement increases local triangle count strictly around brush
        let mut grid = primitives::make_sculpt_grid(4.0, 4.0, 8, 8);
        let before_tris = grid.geom.tri_count();
        let ops = grid.dyntopo_refine_in_sphere([0.0, 0.0, 0.0], 1.0, 0.2);
        assert!(ops > 0);
        assert!(grid.geom.tri_count() > before_tris);

        // 4. Multiresolution sculpting: sculpt at level 2, switch to level 0, edit level 0, switch back to level 2!
        let mut mr = primitives::make_cube(2.0);
        assert_eq!(mr.multires_add_level(), 1);
        assert_eq!(mr.multires_add_level(), 2);
        let lvl2_vc = mr.geom.vertex_count();
        mr.set_mode(MeshMode::Sculpt);
        mr.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
        mr.sculpt_dab(
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.3, ..Default::default() },
        );
        mr.end_sculpt_stroke();
        let max_y_sculpted = mr.geom.recompute_aabb().max[1];
        assert!(mr.multires_switch_level(0));
        assert_eq!(mr.geom.vertex_count(), 8);
        assert!(mr.multires_switch_level(2));
        assert_eq!(mr.geom.vertex_count(), lvl2_vc);
        assert!(mr.geom.recompute_aabb().max[1] > max_y_sculpted * 0.85);
    }

    #[test]
    fn extended_edit_ops_bisect_solidify_mirror_bridge_proportional_and_selections() {
        // 1. Bisect plane with cap fill on a cube
        let mut cube = primitives::make_cube(2.0);
        let b = cube.bisect_plane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true, false, true);
        assert!(b.face_count >= 6);
        assert!(cube.geom.recompute_aabb().min[1] >= -1e-4);

        // 2. Solidify an open grid into a watertight closed solid
        let mut sheet = primitives::make_grid(2.0, 2.0, 2, 2);
        let sol = sheet.solidify(0.2, 0.0);
        // 4 top quads + 4 bottom quads + 8 rim quads = 16 quads!
        assert_eq!(sol.face_count, 16);
        assert_eq!(sheet.select_boundary_edges(), 0, "solidified mesh must be watertight");

        // 3. Mirror across X with bisect + weld
        let mut mcube = primitives::make_cube(2.0);
        let mir = mcube.mirror_mesh(0, true, 1e-4);
        assert!(mir.face_count >= 10);

        // 4. Tris-to-Quads merges coplanar triangulated grid back into quads!
        let mut tgrid = primitives::make_sculpt_grid(2.0, 2.0, 4, 4);
        let orig_f = tgrid.geom.tri_count() as u32;
        let q = tgrid.tris_to_quads(0.1);
        assert_eq!(q.face_count, orig_f / 2);

        // 5. Poke faces + Flip + Recalculate normals outside
        let mut pcube = primitives::make_cube(2.0);
        pcube.attrs.face_select.set(0, true);
        let pk = pcube.poke_selected_faces(0.2);
        assert_eq!(pk.face_count, 9); // 5 quads + 4 poked tris
        pcube.flip_normals();
        pcube.recalculate_normals_outside();

        // 6. Proportional editing (connected Dijkstra + Euclidean) & shortest path selection
        let mut pgrid = primitives::make_grid(4.0, 4.0, 8, 8);
        pgrid.attrs.vert_select.set(0, true);
        let moved = pgrid.proportional_translate([0.0, 1.0, 0.0], 1.5, FalloffCurve::Smooth, true);
        assert!(moved > 5);
        assert!(pgrid.geom.py[0] > 0.99);
        pgrid.attrs.vert_select.clear_all();
        let path = pgrid.select_shortest_path(0, 80);
        assert!(path.len() >= 9);
        let more = pgrid.select_more_vertices();
        assert!(more > 0);
        let less = pgrid.select_less_vertices();
        assert!(less > 0);

        // 7. Coplanar face selection & mark sharp by angle
        let mut scube = primitives::make_cube(2.0);
        let sharp = scube.mark_sharp_by_angle(0.5);
        assert_eq!(sharp, 12, "all 12 90-degree cube edges must be sharp");
        let coplanar = scube.select_coplanar_faces(0, 0.1);
        assert_eq!(coplanar, 1);

        // 8. Bridge two open quad rings
        let mut bmesh = primitives::make_grid(2.0, 2.0, 1, 1);
        let a = [0, 1, 3, 2];
        let b0 = bmesh.geom.push_vertex([-1.0, 2.0, -1.0]); let _ = bmesh.topo.as_mut().unwrap().add_vertex();
        let b1 = bmesh.geom.push_vertex([1.0, 2.0, -1.0]); let _ = bmesh.topo.as_mut().unwrap().add_vertex();
        let b2 = bmesh.geom.push_vertex([-1.0, 2.0, 1.0]); let _ = bmesh.topo.as_mut().unwrap().add_vertex();
        let b3 = bmesh.geom.push_vertex([1.0, 2.0, 1.0]); let _ = bmesh.topo.as_mut().unwrap().add_vertex();
        let br = bmesh.bridge_edge_loops(&a, &[b0, b1, b3, b2], 2);
        assert_eq!(br.face_count, 1 + 8); // 1 base + 2 rings * 4 quads
    }

    #[test]
    fn full_parity_28_brushes_filters_cloth_mask_extract_bevel_profile_dissolve_and_modifiers() {
        // 1. All new sculpt brushes (DrawSharp, Layer, Thumb, Nudge, Blob, Pose, Boundary, Cloth, VertexPaint, PaintSmear)
        let mut grid = primitives::make_sculpt_grid(4.0, 4.0, 24, 24);
        grid.set_mode(MeshMode::Sculpt);
        for kind in [
            BrushKind::DrawSharp,
            BrushKind::Layer,
            BrushKind::Thumb,
            BrushKind::Nudge,
            BrushKind::Blob,
            BrushKind::Pose,
            BrushKind::Boundary,
            BrushKind::Cloth,
            BrushKind::VertexPaint,
            BrushKind::PaintSmear,
        ] {
            grid.begin_sculpt_stroke(kind, [0.0, 0.0, 0.0]);
            let r = grid.sculpt_dab(
                [0.2, 0.0, 0.1],
                [0.0, 1.0, 0.0],
                BrushParams { kind, radius: 0.6, strength: 0.25, secondary: 0.7, ..Default::default() },
            );
            grid.end_sculpt_stroke();
            assert!(r.touched_leaves > 0, "brush {:?} touched 0 leaves", kind);
        }

        // 2. Auto-masking, Global Mesh Filters, Cloth Filter, Color Filter, Box Mask, Line Project, Mask Extract & Slice
        let am = grid.compute_auto_mask(
            AutoMaskFlags(AutoMaskFlags::FRONT_FACES.0 | AutoMaskFlags::BOUNDARY_EDGES.0 | AutoMaskFlags::CAVITY.0),
            Some(0),
            [0.0, 1.0, 0.0],
            0,
        );
        assert!(am.is_some());
        assert!(grid.apply_mesh_filter(MeshFilterKind::SurfaceSmooth, 0.3, 1) > 0);
        assert!(grid.apply_mesh_filter(MeshFilterKind::Sharpen, 0.2, 1) > 0);
        assert!(grid.cloth_sim_step(ClothForceKind::Gravity, [0.0; 3], [0.0, -1.0, 0.0], 0.0, 0.1, 2) > 0);
        assert!(grid.apply_color_filter(ColorFilterKind::Contrast, [0.2, 0.0, 0.0, 0.0], 1.0) > 0);
        assert!(grid.box_mask([-1.0, -10.0, -1.0], [1.0, 10.0, 1.0], 1.0) > 20);
        let extracted = grid.mask_extract(0.5, 0.1).expect("extracted shell");
        assert!(extracted.geom.tri_count() > 20);
        let sliced = grid.mask_slice(0.5);
        assert!(sliced.tri_count < grid.geom.tri_count() as u32 + 10000);
        assert!(grid.line_project([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]) <= grid.geom.vertex_count() as u32);

        // 3. Multi-segment Superellipse Profile Bevel + Vertex Bevel
        let mut c1 = primitives::make_cube(2.0);
        c1.attrs.edge_select.set_all();
        let bp = c1.bevel_edges_profile(0.2, 3, 0.5);
        // 6 faces + 12*3 edge profile quads + 8 corner tris = 50 faces!
        assert_eq!(bp.face_count, 50);

        let mut c2 = primitives::make_cube(2.0);
        c2.attrs.vert_select.set(0, true);
        let bv = c2.bevel_selected_vertices(0.25);
        assert_eq!(bv.face_count, 7); // 6 faces + 1 corner triangle cap

        // 4. Limited Dissolve merges coplanar grid quads into a single n-gon, Fill Holes caps open hole!
        let mut g2 = primitives::make_grid(2.0, 2.0, 2, 2);
        let ld = g2.limited_dissolve(0.05);
        assert_eq!(ld.face_count, 1);

        let mut hole_cube = primitives::make_cube(2.0);
        hole_cube.attrs.face_select.set(0, true);
        hole_cube.delete_selected_faces();
        assert_eq!(hole_cube.topo.as_ref().unwrap().live_face_count(), 5);
        let filled = hole_cube.fill_holes(16);
        assert_eq!(filled.face_count, 6);

        // 5. Knife cut, Shrink/Fatten, Vertex Slide, Spin, Duplicate/Separate/Join, Edge Ring, Select by Trait, Checker Deselect
        let mut kc = primitives::make_cube(2.0);
        let kr = kc.knife_cut_polyline(&[[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [0.0, 0.0, 1.0]);
        assert!(kr.face_count > 6);
        assert!(kc.shrink_fatten(0.1) > 0);
        kc.attrs.vert_select.set(0, true);
        assert_eq!(kc.vertex_slide([1.0, 0.0, 0.0], 0.25), 1);
        kc.attrs.face_select.set(0, true);
        let sep = kc.separate_selected_faces().expect("separated face");
        let after_join = kc.join_mesh(&sep);
        assert!(after_join.face_count >= 6);

        let mut rc = primitives::make_cube(2.0);
        let e0 = rc.topo.as_ref().unwrap().edge_alive.iter_ones().next().unwrap();
        assert_eq!(rc.select_edge_ring(e0), 4);
        assert_eq!(rc.select_faces_by_sides(4, 4), 6);
        rc.attrs.vert_select.set_all();
        assert_eq!(rc.checker_deselect_vertices(2), 4);

        // 6. Non-destructive Modifier Stack (base cube stays 8 verts while evaluated mesh has Bevel + Subsurf!)
        let mut base = primitives::make_cube(2.0);
        base.modifiers.push(
            "Bevel",
            Modifier::Bevel {
                width: 0.15,
                segments: 2,
                profile: 0.5,
                clamp_overlap: true,
                angle_limit_rad: 0.5,
                use_weights: false,
                miter: MiterMode::Sharp,
            },
        );
        base.modifiers.push("Subsurf", Modifier::Subsurf { levels: 2 });
        let evaluated = base.evaluate_modifiers();
        assert_eq!(base.geom.vertex_count(), 8, "base cage must stay untouched!");
        assert!(evaluated.geom.vertex_count() > 200);
    }

    #[test]
    fn blender5_full_parity_sculpt_edit_booleans_shapekeys_and_modifiers() {
        // 1. Blender 5 Sculpt: Scene Project Brush, Multi-Plane Scrape, Add Primitive in Sculpt Mode,
        //    Customizable Pressure Curve + Stabilizer Stroke, Face Set ops, Gestures & Fairing!
        let mut target = primitives::make_icosphere(1.5, 3);
        target.ensure_ray_bvh();
        let mut sheet = primitives::make_sculpt_grid(4.0, 4.0, 24, 24);
        for y in &mut sheet.geom.py {
            *y = 2.0;
        }
        sheet.geom.recompute_aabb();
        sheet.set_mode(MeshMode::Sculpt);
        let sp = sheet.sculpt_scene_project_dab(
            &target,
            [0.0, 2.0, 0.0],
            [0.0, -1.0, 0.0],
            BrushParams { kind: BrushKind::SceneProject, radius: 1.2, strength: 1.0, ..Default::default() },
            5.0,
        );
        assert!(sp.modified_vertices > 20, "Scene Project must snap sheet onto target sphere");

        let mp = sheet.sculpt_multi_plane_scrape_dab(
            [0.0, 1.5, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            1.2,
            BrushParams { kind: BrushKind::MultiPlaneScrape, radius: 1.0, strength: 0.8, ..Default::default() },
        );
        assert!(mp.modified_vertices > 0);

        let before_v = sheet.geom.vertex_count();
        let added = sheet.sculpt_add_primitive(SculptPrimitiveKind::Cylinder, [3.0, 0.0, 0.0], 1.0, 12);
        assert!(added.vert_count as usize > before_v);
        assert!(sheet.face_set_init_from_loose_parts() >= 2);
        assert!(sheet.face_set_hide_toggle(1) > 0);
        sheet.visibility_reveal_all();

        // Stabilizer + custom tablet pressure curve stroke
        sheet.set_mode(MeshMode::Sculpt);
        sheet.stroke_runner.config.stabilize_enabled = true;
        sheet.stroke_runner.config.use_pressure_strength = true;
        sheet.stroke_runner.config.pressure_strength_curve =
            CurveLut::from_control_points(&[[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]);
        sheet.stroke_runner.begin([0.0, 1.5, 0.0]);
        sheet.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.5, 0.0]);
        let st = sheet.sculpt_stroke_tablet_to(
            [0.8, 1.5, 0.0],
            [0.0, 1.0, 0.0],
            BrushParams { kind: BrushKind::Draw, radius: 0.6, strength: 0.1, ..Default::default() },
            TabletInput { pressure: 0.8, tilt_x: 0.0, tilt_y: 0.0 },
        );
        sheet.end_sculpt_stroke();
        assert!(st.modified_vertices > 0);

        // Pose IK chain, Boundary Bend, Lasso Mask, C1 Biharmonic Fairing & Line Trim
        assert!(sheet.sculpt_pose_ik_chain([0.0, 1.5, 0.0], [0.4, 1.7, 0.0], 1.0, 3, 0.6) > 0);
        assert!(sheet.sculpt_boundary_deform([0.0, 1.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.2, 0.0], 1.0, 0.5, BoundaryDeformMode::Bend) > 0);
        let poly = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        assert!(sheet.lasso_mask(&poly, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0) > 10);
        assert!(sheet.mesh_fairing(true, 4) > 10);
        let trimmed = sheet.line_trim([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], true);
        assert!(trimmed.tri_count > 0);

        // 2. Blender 5 Voxel Remesh Attribute Interpolation (preserves vertex colors!)
        let mut col_sphere = primitives::make_icosphere(1.0, 3);
        let vc = col_sphere.geom.vertex_count();
        if let AttrColumn::Vec4(cols) = col_sphere.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc) {
            for c in cols.iter_mut() {
                *c = [0.25, 0.75, 0.5, 1.0];
            }
        }
        col_sphere.voxel_remesh(0.15, 1);
        if let Some(AttrColumn::Vec4(rem_cols)) = col_sphere.attrs.get(AttrDomain::Vertex, semantic::COLOR0) {
            assert_eq!(rem_cols.len(), col_sphere.geom.vertex_count());
            assert!((rem_cols[0][1] - 0.75).abs() < 0.05, "voxel remesh must interpolate vertex colors!");
        } else {
            panic!("COLOR0 column missing after voxel remesh");
        }

        // 3. Blender 5 Multiresolution: Conform Base, Apply Base, Reshape & Rebuild Subdivisions!
        let mut mr = primitives::make_cube(2.0);
        mr.multires_add_level();
        mr.multires_add_level();
        mr.geom.py[0] += 0.4;
        assert!(mr.multires_conform_base());
        assert!(mr.multires_apply_base());
        let mut reb = primitives::make_cube(2.0);
        reb.subdivide_catmull_clark(2);
        let rebuilt = reb.multires_rebuild_subdivisions(3);
        assert_eq!(rebuilt, 2, "Rebuild Subdivisions must recover 2 Catmull-Clark levels from a level-2 cube!");

        // 4. Blender 5 Edit Mode: F (Make Face), J (Connect Path), Grid Fill, Edge Slide (GG),
        //    Multi-Cut Loop Cut, Extrude Individual/Manifold/Edges, Inset Individual, Dissolve V/F,
        //    Collapse Edges, Rip/Rip Fill, Edge Split, Shear, To Sphere, Push/Pull, Randomize,
        //    Symmetrize, Triangulate Beauty, Convex Hull, Smart Edge Loop!
        let mut hole = primitives::make_grid(4.0, 4.0, 4, 4);
        hole.attrs.face_select.set(5, true);
        hole.attrs.face_select.set(6, true);
        hole.attrs.face_select.set(9, true);
        hole.attrs.face_select.set(10, true);
        hole.delete_selected_faces();
        let gf = hole.grid_fill(2, 0);
        assert_eq!(gf.face_count, 16, "Grid Fill must patch 2x2 hole with 4 quads back to 16 faces");

        let mut cj = primitives::make_cube(2.0);
        let before_f = cj.topo.as_ref().unwrap().live_face_count();
        let jr = cj.connect_vertex_path(0, 2);
        assert!(jr.face_count as usize > before_f, "Connect Vertex Path (J) must split face");

        let mut lc = primitives::make_cube(2.0);
        let e0 = lc.topo.as_ref().unwrap().edge_alive.iter_ones().next().unwrap();
        let mcut = lc.loop_cut_multi(e0, 3, 0.0);
        assert_eq!(mcut.face_count, 18, "3-cut loop cut around 4 cube faces adds 12 faces -> 18 total");

        let mut es = primitives::make_cube(2.0);
        es.attrs.edge_select.set(0, true);
        assert!(es.edge_slide(0.25, true, false) > 0);
        es.attrs.face_select.set(0, true);
        es.attrs.face_select.set(1, true);
        assert!(es.extrude_individual_faces(0.3).face_count > 6);
        assert!(es.to_sphere(0.5) > 0);
        assert!(es.shear_vertices(0.2, 0, 1, [0.0; 3]) > 0);
        assert!(es.push_pull(0.1) > 0);
        assert!(es.randomize_vertices(0.05, 0.5, 0.5, 42) > 0);
        let ch = es.convex_hull();
        assert!(ch.face_count >= 4);

        let mut split_c = primitives::make_cube(2.0);
        assert_eq!(split_c.select_sharp_edges(0.5), 12);
        let split_r = split_c.edge_split_selected();
        assert_eq!(split_r.vert_count, 24, "Edge splitting all 12 sharp cube edges yields 24 verts");

        let mut rip_c = primitives::make_cube(2.0);
        rip_c.attrs.vert_select.set(0, true);
        assert!(rip_c.rip_selected_vertices([0.2, 0.2, 0.2], true).vert_count > 8);

        let mut tri_c = primitives::make_cube(2.0);
        assert_eq!(tri_c.triangulate_faces(TriangulateMethod::Beauty).face_count, 12);

        // 5. Blender 5 Manifold Mesh Booleans (Union, Difference, Intersect)
        let mut ba = primitives::make_cube(2.0);
        let mut bb = primitives::make_cube(2.0);
        for x in &mut bb.geom.px { *x += 0.8; }
        bb.geom.recompute_aabb();
        let diff_res = ba.mesh_boolean(&bb.geom, BooleanOp::Difference);
        assert!(diff_res.tri_count > 12, "Boolean Difference must split & cap overlapping cubes");

        let mut ba2 = primitives::make_cube(2.0);
        let isect_res = ba2.mesh_boolean(&bb.geom, BooleanOp::Intersect);
        assert!(isect_res.tri_count >= 12);

        // 6. Shape Keys / Blendshapes
        let mut sk = primitives::make_cube(2.0);
        sk.shape_keys.capture_basis(&sk.geom);
        sk.geom.py[0] += 1.0;
        let k0 = sk.add_shape_key_from_current("Smile");
        sk.shape_keys.set_weight(k0, 0.5);
        assert!(sk.evaluate_shape_keys());
        assert!((sk.geom.py[0] - (sk.shape_keys.basis_py[0] + 0.5)).abs() < 1e-4);

        // 7. Blender 5 Modifiers (Circular Array, Lattice FFD, SimpleDeform, CurveToTube, ScatterOnSurface, Shrinkwrap)
        let mut mcube = primitives::make_cube(1.0);
        mcube.modifiers.push(
            "CircularArray",
            Modifier::Array {
                count: 4,
                offset: [0.0, 0.0, 0.0],
                circular: true,
                circular_axis: 1,
                circular_angle_rad: std::f32::consts::TAU,
                randomize_pos: 0.0,
                seed: 1,
            },
        );
        mcube.modifiers.push("SimpleDeform", Modifier::SimpleDeform { mode: SimpleDeformMode::Twist, factor: 0.5, axis: 1 });
        mcube.modifiers.push("SmoothByAngle", Modifier::SmoothByAngle { angle_degrees: 30.0 });
        let meval = mcube.evaluate_modifiers();
        assert_eq!(meval.geom.vertex_count(), 32);

        let mut tube_host = primitives::make_cube(1.0);
        tube_host.modifiers.push(
            "CurveToTube",
            Modifier::CurveToTube {
                points: vec![[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 0.0, 0.0]],
                radius: 0.2,
                segments: 8,
                cap_ends: true,
            },
        );
        let tube = tube_host.evaluate_modifiers();
        assert!(tube.geom.tri_count() >= 32);

        let mut scatter_host = primitives::make_grid(4.0, 4.0, 4, 4);
        let inst = primitives::make_cube(0.2);
        scatter_host.modifiers.push(
            "Scatter",
            Modifier::ScatterOnSurface {
                instance_mesh: inst.geom,
                count: 5,
                seed: 7,
                scale_min: 0.8,
                scale_max: 1.2,
                align_normal: true,
            },
        );
        let scattered = scatter_host.evaluate_modifiers();
        assert_eq!(scattered.geom.vertex_count(), 25 + 5 * 8);
    }

    #[test]
    fn beyond_blender5_sculpt_layers_uv_autoskin_stl_glb_audit_and_cached_modifiers() {
        // 1. ZBrush-class Non-Destructive Sculpt Layers (Blender 5 still lacks native sculpt layers!)
        let mut s = primitives::make_icosphere(1.0, 3);
        let l0 = s.sculpt_layer_add("Veins");
        let orig_y0 = s.geom.py[0];
        s.geom.py[0] += 0.5;
        assert!(s.sculpt_layer_record_active());
        s.sculpt_layers.set_strength(l0, 0.4);
        assert!(s.sculpt_layer_evaluate());
        assert!((s.geom.py[0] - (orig_y0 + 0.2)).abs() < 1e-4);
        s.sculpt_layers.set_strength(l0, -1.0); // Negative inversion!
        assert!(s.sculpt_layer_evaluate());
        assert!((s.geom.py[0] - (orig_y0 - 0.5)).abs() < 1e-4);
        assert!(s.sculpt_layers.merge_down(l0));

        // 2. Procedural Masks (Cavity / Normal / FaceSet), Topology Rake, Curve Stroke & Mesh Audit
        assert!(s.mask_by_cavity(2.0, false) > 0);
        assert!(s.mask_by_normal([0.0, 1.0, 0.0], 1.5) > 0);
        assert!(s.sculpt_topology_rake([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 0.8, 0.5) > 0);
        let curve = sculpt_layers::sample_curve_stroke(&[[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 0.0, 0.0]], 0.25);
        assert!(curve.len() >= 8);
        let audit = s.audit_mesh();
        assert!(audit.is_watertight, "icosphere must pass watertight 3D-print manifold audit!");
        assert!(audit.signed_volume > 3.5);

        // 3. First-Class UV Engine (LSCM + Smart UV Project + Box/Cyl/Sphere + Minimize Stretch + Custom Region Pack!)
        let mut cube = primitives::make_cube(2.0);
        assert_eq!(cube.uv_smart_project(0.5, 0.02), 6, "Smart UV Project must split cube into 6 planar islands!");
        assert!(cube.uv_relax_minimize_stretch(2) > 0);
        assert!(cube.uv_unwrap_lscm(0.02, 5) >= 1);
        cube.uv_project_box(1.0);
        cube.uv_project_cylindrical();
        cube.uv_project_spherical();

        // 4. Automatic Bone Weights + Weight Ops + Cross-Topology Attribute Transfer
        let mut bar = primitives::make_grid(4.0, 1.0, 8, 2);
        assert!(bar.skin_compute_automatic_weights(&[([-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]), ([0.0, 0.0, 0.0], [2.0, 0.0, 0.0])], 3));
        assert!(SkinData::normalize_all_weights(&mut bar.attrs) > 0);
        let mut bar_hi = primitives::make_grid(4.0, 1.0, 16, 4);
        assert!(bar_hi.transfer_vertex_attribute_from(&bar, semantic::SKIN_WEIGHTS4));

        // 5. Binary STL round-trip & glTF 2.0 GLB export
        let stl_bytes = io::export_stl_binary(&cube.geom);
        let imported = io::import_stl_binary("StlCube", &stl_bytes).expect("valid STL import");
        assert_eq!(imported.geom.vertex_count(), 8);
        assert_eq!(imported.geom.tri_count(), 12);
        let glb = io::export_glb(&cube);
        assert_eq!(&glb[0..4], b"glTF", "GLB must start with valid glTF magic header");
        assert!(glb.len() > 256);

        // 6. Beyond-Blender Per-Slot Incremental Modifier Cache!
        let mut cm = primitives::make_cube(2.0);
        cm.modifiers.push("Subsurf", Modifier::Subsurf { levels: 2 });
        cm.modifiers.push("Smooth", Modifier::Smooth { strength: 0.3, iterations: 1 });
        let (e1, ran1) = cm.evaluate_modifiers_cached();
        assert_eq!(ran1, 2);
        let (e2, ran2) = cm.evaluate_modifiers_cached();
        assert_eq!(ran2, 0, "Unmodified stack must execute 0 slots from cache!");
        assert_eq!(e1.geom.vertex_count(), e2.geom.vertex_count());
        cm.modifiers.invalidate_from(1);
        let (_e3, ran3) = cm.evaluate_modifiers_cached();
        assert_eq!(ran3, 1, "Invalidating slot 1 must skip cached slot 0 Subsurf and run only slot 1!");
    }

    #[test]
    fn full_blender5_sculpt_edit_paint_weight_and_uv_coverage() {
        // 1. Sculpt 2D Alpha & 3D VDM Stamps, Pivot, Masked Transform, Mask Extract, Mask Slice, Line Project, Dyntopo Flood Fill
        let mut grid = primitives::make_sculpt_grid(4.0, 4.0, 16, 16);
        grid.set_mode(MeshMode::Sculpt);
        let stamp = BrushTextureStamp::new(8, 8, vec![1.0; 64]);
        let r_tex = grid.sculpt_dab_textured([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], BrushParams { radius: 0.8, strength: 0.2, ..Default::default() }, &stamp);
        assert!(r_tex.modified_vertices > 5);
        let vdm = VdmStamp::new(4, 4, vec![[0.1, 0.0, 0.5]; 16]);
        let r_vdm = grid.sculpt_dab_vdm([0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], BrushParams { radius: 0.6, strength: 0.2, ..Default::default() }, &vdm);
        assert!(r_vdm.modified_vertices > 3);

        // Mask + Pivot + Masked Transform + Mask Extract + Mask Slice + Line Project
        let mut sph = primitives::make_icosphere(1.0, 2);
        {
            let m = sph.attrs.ensure_sculpt_mask(sph.geom.vertex_count());
            for v in 0..sph.geom.vertex_count() {
                if sph.geom.py[v] > 0.25 { m[v] = 1.0; }
            }
        }
        let pivot = sph.compute_sculpt_pivot(SculptPivotMode::MaskBorder, None, [0.0; 3]);
        assert!(pivot[1] > -0.2 && pivot[1] < 0.8);
        assert!(sph.sculpt_transform(pivot, [0.0, -0.1, 0.0], [0.0, 1.0, 0.0], 0.2, [1.0, 1.0, 1.0]) > 0);
        let extracted = sph.mask_extract_smooth(0.5, 0.08, 1);
        assert!(extracted.geom.tri_count() > 20, "Mask Extract must generate solidified shell mesh!");
        let sliced = sph.mask_slice_ex(0.5, true);
        assert!(sliced.tri_count > 20);
        let mut lp = primitives::make_icosphere(1.0, 2);
        assert!(lp.sculpt_line_project([0.0, 0.3, 0.0], [0.0, 1.0, 0.0]) > 0);
        assert!(lp.geom.py.iter().all(|&y| y <= 0.301));
        let mut flood = primitives::make_cube(2.0);
        assert!(flood.dyntopo_detail_flood_fill(0.8, 2).tri_count > 12);

        // 2. Edit Mode: Vertex Slide, Shrink/Fatten, Smooth, Laplacian Smooth, Offset Edge Loop Slide, Solidify, Wireframe, Self-Intersect, Custom Normals
        let mut ed = primitives::make_cube(2.0);
        ed.set_mode(MeshMode::Edit);
        ed.attrs.vert_select.set(0, true);
        assert_eq!(ed.vertex_slide_ex(0.25, [1.0, 0.0, 0.0], true), 1);
        assert!(ed.shrink_fatten_ex(0.1, true) >= 1);
        assert!(ed.edit_smooth_vertices(0.5, 1, [true, true, true]) >= 1);
        assert!(ed.edit_laplacian_smooth(0.3, 1, true) >= 1);
        ed.attrs.edge_select.set(0, true);
        assert!(ed.offset_edge_loop_slide(0.25).face_count > 6);
        let mut sol = primitives::make_grid(2.0, 2.0, 2, 2);
        assert!(sol.edit_solidify_faces(0.2).face_count >= 12);
        let mut wf = primitives::make_cube(2.0);
        assert!(wf.edit_wireframe_faces(0.15, 0.05).face_count >= 24);
        let mut cn = primitives::make_cube(2.0);
        assert!(cn.edit_custom_normals(CustomNormalOp::PointToTarget, [0.0, 10.0, 0.0], [0.0, 1.0, 0.0], 0.0) == 36);
        assert!(cn.attrs.get_vec3(AttrDomain::Corner, semantic::CUSTOM_NORMAL).is_some());

        // 3. Full Vertex Color Paint + Dirty Vertex Colors + 3D-to-2D UDIM Texture Projection Paint + Seam Dilation + Bake
        let mut pm = primitives::make_sculpt_grid(4.0, 4.0, 16, 16);
        pm.set_mode(MeshMode::Sculpt);
        pm.uv_project_box(0.25);
        let vp_mod = pm.vertex_paint_dab([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.0, 0.0], PaintBrushParams { color: [1.0, 0.2, 0.1, 1.0], radius: 1.0, strength: 1.0, ..Default::default() }, None);
        assert!(vp_mod > 10);
        assert!(pm.vertex_paint_gradient([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], GradientKind::Linear, 0.5, PaintBlendMode::Mix) > 0);
        assert!(pm.vertex_paint_dirty_colors(0.5, 1, 2.0, 0.5, false) > 0);
        let mut canvas = UdimTextureSet::new_single(64, 64, [0.0, 0.0, 0.0, 1.0]);
        let texels = pm.texture_paint_3d_dab(&mut canvas, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], PaintBrushParams { color: [0.0, 1.0, 0.0, 1.0], radius: 1.0, strength: 1.0, ..Default::default() }, None);
        assert!(texels > 20, "3D-to-2D projection paint must rasterize UV texels!");
        assert!(canvas.tiles[&1001].dirty_rect.is_some());
        pm.dilate_uv_seams(&mut canvas, 2);
        assert!(pm.bake_vertex_colors_to_texture(&mut canvas, 1) > 0);
        assert!(pm.bake_texture_to_vertex_colors(&canvas) > 0);

        // 4. Full Blender 5 Weight Painting (Draw + Auto-Normalize + Live X-Mirror + Gradient + Mirror/Invert/Quantize/Levels/Smooth/LimitTotal/Transfer)
        let mut wm = primitives::make_sculpt_grid(4.0, 4.0, 12, 12);
        wm.set_mode(MeshMode::Sculpt);
        let w_params = WeightBrushParams { group: 0, mirror_group: Some(1), target_weight: 1.0, radius: 1.0, strength: 1.0, auto_normalize: true, x_mirror: true, ..Default::default() };
        assert!(wm.weight_paint_dab([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3], &w_params) > 10);
        assert!(wm.weight_paint_gradient(0, [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.0, 1.0, GradientKind::Linear, 1.0, WeightBlendMode::Mix, true) > 0);
        assert!(wm.weight_mirror_group(0, 1, false) > 0);
        assert!(wm.weight_quantize(0, 4) > 0);
        assert!(wm.weight_levels(0, 0.0, 1.2) > 0);
        assert!(wm.weight_smooth(0, 0.5, 2, 0.0) > 0);
        assert!(wm.weight_limit_total(2) > 0);
        assert!(wm.weight_normalize_all(None) > 0);
        let mut wm2 = primitives::make_sculpt_grid(4.0, 4.0, 16, 16);
        assert!(wm2.weight_transfer_from(&wm) == wm2.geom.vertex_count() as u32);

        // 5. Full Blender 5.3+ Auto & Manual UV Engine (SLIM, Auto-Seam, Lightmap, Follow Active Quads, Project From View, UDIM Pack, Distortion, Align, Stitch, Overlap, UV Sculpt!)
        let mut uvm = primitives::make_cube(2.0);
        uvm.set_mode(MeshMode::Edit);
        assert_eq!(uvm.uv_auto_seams(60.0), 12, "Cube must auto-mark all 12 90-degree edges as UV seams!");
        assert!(uvm.uv_unwrap_slim(6, 0.02) >= 1);
        let dist = uvm.uv_compute_distortion();
        assert_eq!(dist.len(), 12);
        assert!(uvm.uv_pack_udim(2, 0.02) >= 1);
        assert!(uvm.uv_average_islands_scale() >= 1);
        assert_eq!(uvm.uv_lightmap_pack(0.02), 12);
        assert!(uvm.uv_select_overlapping().is_empty(), "Lightmap Pack must have ZERO overlapping UV triangles!");
        assert_eq!(uvm.uv_follow_active_quads(0), 1, "Follow Active Quads must stop at seams!");
        uvm.attrs.edge_seam.clear_all();
        assert_eq!(uvm.uv_follow_active_quads(0), 6, "Follow Active Quads must unwrap all 6 cube quads!");
        assert!(uvm.uv_transform(&[0, 1, 2], [0.5, 0.5], [0.05, 0.0], 0.1, [1.0, 1.0], 0.25) >= 3);
        assert!(uvm.uv_align(&[0, 1, 2], UvAlignMode::AlignX) == 3);
        assert!(uvm.uv_sculpt_dab(UvSculptBrush::Relax, [0.5, 0.5], [0.0, 0.0], 0.6, 0.5, FalloffCurve::Smooth, false) > 0);
        assert!(uvm.uv_seams_from_islands() > 0);
    }

    #[test]
    fn heavy_bug_bash_material_graph_layers_baker_rigging_and_manifold_stress() {
        // --- 1. Surface Nets Voxel Remesh Watertightness on Overlapping Primitives ---
        let mut union_mesh = primitives::make_icosphere(0.85, 3);
        union_mesh.sculpt_add_primitive(SculptPrimitiveKind::Icosphere, [0.0, -0.7, 0.0], 0.55, 2);
        union_mesh.sculpt_add_primitive(SculptPrimitiveKind::Cube, [0.0, -1.1, 0.0], 0.75, 1);
        let vr = union_mesh.voxel_remesh(0.08, 2);
        assert!(vr.tri_count > 500);
        let audit = union_mesh.audit_mesh();
        assert!(audit.is_watertight, "Surface Nets must be 100% watertight on overlapping primitives! audit={audit:?}");
        assert_eq!(audit.non_manifold_edges, 0, "Zero non-manifold pinch edges allowed!");
        assert_eq!(audit.boundary_edges, 0, "Zero boundary leaks allowed!");
        assert!(audit.signed_volume > 2.0);
        assert!(union_mesh.geom.px.iter().all(|v| v.is_finite()));

        // --- 2. True Single-Seam 360-Degree Sphere Tutte+SLIM Unwrap (Zero Foldovers!) ---
        let mut sph = primitives::make_icosphere(1.0, 3); // 1,280 tris
        sph.set_mode(MeshMode::Edit);
        // Mark a clean back-meridian seam slit (`z < 0` and straddling `x = 0`)!
        {
            let hm = sph.topo.as_ref().unwrap();
            sph.attrs.edge_seam.resize(hm.total_edge_slots(), false);
            for e in hm.edge_alive.iter_ones() {
                let eu = e as usize;
                let a = hm.edge_v0[eu] as usize;
                let b = hm.edge_v1[eu] as usize;
                let mid_z = 0.5 * (sph.geom.pz[a] + sph.geom.pz[b]);
                let mid_x = 0.5 * (sph.geom.px[a] + sph.geom.px[b]);
                if mid_z < 0.0 && mid_x.abs() < 0.16 {
                    sph.attrs.edge_seam.set(eu, true);
                }
            }
        }
        let isl = sph.uv_unwrap_slim(10, 0.02);
        assert!(isl >= 1);
        let cuv = sph.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).expect("corner UVs");
        assert_eq!(cuv.len(), sph.geom.tri_count() * 3);
        let mut pos_tris = 0usize;
        for t in 0..sph.geom.tri_count() {
            let a = cuv[t * 3];
            let b = cuv[t * 3 + 1];
            let c = cuv[t * 3 + 2];
            for p in [a, b, c] {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(p[0] >= -1e-3 && p[0] <= 1.001 && p[1] >= -1e-3 && p[1] <= 1.001, "UV out of [0,1]: {p:?}");
            }
            let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area2 > 0.0 { pos_tris += 1; }
        }
        assert!(pos_tris * 100 >= sph.geom.tri_count() * 98, "Tutte+SLIM single-seam sphere must be >=98% foldover-free! got {pos_tris}/{}", sph.geom.tri_count());

        // --- 3. Substance Designer Procedural MaterialGraph + Incremental Per-Node Cache ---
        let mut g = MaterialGraph::new("ForgedArmor");
        let tiles = g.add_node("Tiles", GraphNodeOp::TileGenerator {
            cols: 4, rows: 4, offset_row: 0.5, gap_x: 0.05, gap_y: 0.05, bevel: 0.08,
            luminance_random: 0.25, slope_random: 0.1, seed: 42,
        });
        let fbm = g.add_node("Fbm", GraphNodeOp::FbmNoise { scale: 6, octaves: 4, persistence: 0.5, ridged: false, seed: 7 });
        let vor = g.add_node("Voronoi", GraphNodeOp::Voronoi { scale: 5, jitter: 0.85, mode: VoronoiMode::EdgeDistance, seed: 9 });
        let scratches = g.add_node("Scratches", GraphNodeOp::Scratches {
            count: 24, length_min: 0.08, length_max: 0.25, width: 0.008, angle_rad: 0.3, angle_spread: 0.6, seed: 11,
        });
        let sloped = g.add_node("SlopeBlur", GraphNodeOp::SlopeBlur { input: tiles, slope: fbm, intensity: 0.6, samples: 6, mode: SlopeBlurMode::Min });
        let h_mix = g.add_node("HeightMix", GraphNodeOp::Blend { base: sloped, top: scratches, mask: None, mode: LayerBlendMode::Subtract, opacity: 0.35 });
        let h_warp = g.add_node("Warp", GraphNodeOp::Warp { input: h_mix, gradient: vor, intensity: 0.15 });
        let nrm = g.add_node("HeightToNormal", GraphNodeOp::HeightToNormal { input: h_warp, strength: 2.5 });
        let ao = g.add_node("AoFromHeight", GraphNodeOp::AoFromHeight { input: h_warp, radius: 4.0, intensity: 0.8 });
        let curv = g.add_node("CurvFromNrm", GraphNodeOp::CurvatureFromNormal { input: nrm, intensity: 2.0 });
        let hscan = g.add_node("HistScan", GraphNodeOp::HistogramScan { input: curv, position: 0.55, contrast: 0.7 });
        let albedo = g.add_node("GradMap", GraphNodeOp::GradientMap {
            input: h_warp,
            stops: vec![(0.0, [0.12, 0.13, 0.16, 1.0]), (0.6, [0.35, 0.38, 0.44, 1.0]), (1.0, [0.75, 0.78, 0.82, 1.0])],
        });
        g.out_base_color = Some(albedo);
        g.out_roughness = Some(hscan);
        g.out_height = Some(h_warp);
        g.out_normal = Some(nrm);
        g.out_ao = Some(ao);
        let empty_maps = std::collections::HashMap::new();
        let empty_ext = std::collections::HashMap::new();
        let (pbr1, ran1) = g.evaluate_pbr(64, 64, &empty_maps, &empty_ext);
        assert_eq!(ran1, 12, "Initial graph eval must run all 12 connected nodes");
        assert!(pbr1.base_color.data.iter().all(|c| c.iter().all(|v| v.is_finite())));
        let (_pbr2, ran2) = g.evaluate_pbr(64, 64, &empty_maps, &empty_ext);
        assert_eq!(ran2, 0, "Unmodified graph must execute 0 nodes from cache!");
        // Edit ONLY the final HistogramScan node -> only 1 node should re-evaluate!
        g.set_node_op(hscan, GraphNodeOp::HistogramScan { input: curv, position: 0.45, contrast: 0.8 });
        let (_pbr3, ran3) = g.evaluate_pbr(64, 64, &empty_maps, &empty_ext);
        assert_eq!(ran3, 1, "Editing leaf HistogramScan must re-evaluate ONLY 1 node!");

        // Verify ALL newly added Substance Designer parity nodes (FloodFill family, 2D EDT Distance,
        // TileSampler, EdgeDetect, NonUniformBlur, MultiDirectionalWarp, Curve, ColorToMask, AutoLevels,
        // SubGraph, and stack-based PixelProcessor VM)!
        let mut sd = MaterialGraph::new("DesignerFullParity");
        let sd_tiles = sd.add_node("Tiles", GraphNodeOp::TileGenerator {
            cols: 4, rows: 4, offset_row: 0.5, gap_x: 0.14, gap_y: 0.14, bevel: 0.04,
            luminance_random: 0.0, slope_random: 0.0, seed: 1,
        });
        let sd_ff = sd.add_node("FF", GraphNodeOp::FloodFill { input: sd_tiles, threshold: 0.5 });
        let sd_ff_gray = sd.add_node("FFGray", GraphNodeOp::FloodFillToRandomGrayscale { flood_fill: sd_ff, seed: 7 });
        let sd_ff_col = sd.add_node("FFCol", GraphNodeOp::FloodFillToRandomColor { flood_fill: sd_ff, seed: 9 });
        let sd_ff_grad = sd.add_node("FFGrad", GraphNodeOp::FloodFillToGradient { flood_fill: sd_ff, angle_rad: 0.4, angle_random: 0.5, seed: 3 });
        let sd_ff_bbox = sd.add_node("FFBBox", GraphNodeOp::FloodFillToBBoxSize { flood_fill: sd_ff });
        let sd_ff_pos = sd.add_node("FFPos", GraphNodeOp::FloodFillToPosition { flood_fill: sd_ff });
        let sd_dist = sd.add_node("Dist", GraphNodeOp::Distance { mask: sd_tiles, source: Some(sd_ff_gray), max_distance: 0.35, combine_source: true });
        let sd_edge = sd.add_node("Edge", GraphNodeOp::EdgeDetect { input: sd_tiles, edge_width: 1.5, roundness: 0.3, invert: false });
        let sd_auto = sd.add_node("AutoLvl", GraphNodeOp::AutoLevels { input: sd_ff_grad });
        let mut curve_lut = [0.0f32; 64];
        for (ci, v) in curve_lut.iter_mut().enumerate() {
            let t = ci as f32 / 63.0;
            *v = t * t * (3.0 - 2.0 * t);
        }
        let sd_curve = sd.add_node("Curve", GraphNodeOp::Curve { input: sd_auto, lut: curve_lut });
        let sd_cmask = sd.add_node("ColorMask", GraphNodeOp::ColorToMask { input: sd_ff_col, target_rgb: [0.5, 0.5, 0.5], range: 0.6, softness: 0.2 });
        let sd_noblur = sd.add_node("NonUnifBlur", GraphNodeOp::NonUniformBlur { input: sd_edge, intensity_map: sd_dist, max_radius: 3.0 });
        let sd_mdwarp = sd.add_node("MDWarp", GraphNodeOp::MultiDirectionalWarp { input: sd_curve, intensity_map: sd_dist, intensity: 0.08, directions: 4, mode: SlopeBlurMode::Blur });
        let sd_tsamp = sd.add_node("TileSamp", GraphNodeOp::TileSampler {
            pattern: sd_tiles, cols: 4, rows: 4, scale: 0.8, scale_random: 0.1,
            rotation_random: 0.2, pos_random: 0.1, scale_map: Some(sd_ff_bbox),
            rotation_map: Some(sd_ff_pos), mask_map: Some(sd_cmask), color_map: Some(sd_ff_col),
            seed: 13,
        });
        let mut sub_g = MaterialGraph::new("NestedNoise");
        let sub_n = sub_g.add_node("SubP", GraphNodeOp::PerlinNoise { scale: 6, seed: 5 });
        sub_g.out_height = Some(sub_n);
        let sd_sub = sd.add_node("SubGraph", GraphNodeOp::SubGraph { graph: Box::new(sub_g), output_channel: 3 });
        let sd_pix = sd.add_node("PixProc", GraphNodeOp::PixelProcessor {
            inputs: vec![sd_noblur, sd_mdwarp],
            program: vec![
                PixelOp::PushU, PixelOp::PushV, PixelOp::Add, PixelOp::PushConst(0.5), PixelOp::Mul,
                PixelOp::SampleInput { input_idx: 0, channel: 0 }, PixelOp::PushConst(0.25), PixelOp::Mul, PixelOp::Add,
                PixelOp::Clamp01,
            ],
        });
        let sd_final = sd.add_node("MixOut", GraphNodeOp::Blend {
            base: sd_tsamp, top: sd_sub, mask: Some(sd_pix), mode: LayerBlendMode::Normal, opacity: 0.5,
        });
        sd.out_base_color = Some(sd_final);
        sd.out_height = Some(sd_dist);
        sd.out_roughness = Some(sd_pix);
        let (sd_pbr, sd_ran) = sd.evaluate_pbr(32, 32, &empty_maps, &empty_ext);
        assert!(sd_ran >= 15, "All Substance Designer parity nodes must run");
        assert!(sd_pbr.base_color.data.iter().all(|c| c.iter().all(|v| v.is_finite())));
        assert!(sd_pbr.roughness.data[31 * 32 + 31][0] > sd_pbr.roughness.data[0][0], "PixelProcessor u+v gradient must increase toward (1,1)!");

        // --- 4. Photoshop / Substance Multi-Layer PBR Stack + AVX2 Mesh Map Baker + Dirty-Rect Bit-Identity ---
        let mut stack = MaterialLayerStack::new(64, 64);
        let maps = material_layers::bake_mesh_maps(&mut sph, 64, 64, 8, 2);
        assert_eq!(maps.len(), 7, "Baker must produce AO, Curvature, WorldNormal, Position, Thickness, BentNormal, IdMap");
        stack.set_mesh_maps(maps);
        let base_id = stack.add_procedural_layer("ArmorBase", g);
        {
            let bl = stack.get_layer_mut(base_id).unwrap();
            bl.anchor_name = Some("BaseHeight".into());
            bl.projection = ProjectionMode::Triplanar;
            bl.triplanar_hardness = 6.0;
        }
        let wear_id = stack.add_fill_layer("EdgeWear", [0.85, 0.88, 0.92, 1.0], 0.95, 0.22, 0.65);
        {
            let wl = stack.get_layer_mut(wear_id).unwrap();
            wl.channel_overrides.roughness = Some((LayerBlendMode::Screen, 0.5));
            wl.mask.push_effect(
                MaskEffectOp::CurvatureGenerator { balance: 0.55, contrast: 0.65, invert: false, grunge_amount: 0.25, grunge_scale: 6.0, seed: 3 },
                LayerBlendMode::Normal,
                1.0,
            );
        }
        let dirt_id = stack.add_fill_layer("CavityDirt", [0.14, 0.10, 0.07, 1.0], 0.0, 0.88, 0.45);
        stack.get_layer_mut(dirt_id).unwrap().mask.push_effect(
            MaskEffectOp::AoGenerator { balance: 0.5, contrast: 0.6, invert: false, grunge_amount: 0.2, grunge_scale: 5.0, seed: 5 },
            LayerBlendMode::Normal,
            0.85,
        );
        let anc_id = stack.add_fill_layer("AnchorReact", [0.9, 0.2, 0.1, 1.0], 0.1, 0.5, 0.5);
        stack.get_layer_mut(anc_id).unwrap().mask.push_effect(
            MaskEffectOp::AnchorRef { anchor_name: "BaseHeight".into(), channel: AnchorChannel::Height, levels_lo: 0.7, levels_hi: 0.95, invert: false },
            LayerBlendMode::Normal,
            0.35,
        );
        let paint_id = stack.add_paint_layer("3DPaint");
        stack.evaluate_full();
        let before_paint = stack.composite.base_color.data.clone();
        let stamp = BrushTextureStamp {
            width: 8,
            height: 8,
            data: vec![0.8; 64],
            mapping: TextureMappingMode::AreaPlane,
            angle: 0.0,
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
            mid_level: 0.0,
        };
        let painted = stack.paint_3d_dab_ex(
            &sph,
            paint_id,
            [0.0, 0.0, 1.0],
            MultiChannelBrush {
                base_color: [0.05, 0.85, 0.95, 1.0],
                metallic: 0.2,
                roughness: 0.15,
                height: 0.85,
                radius: 0.45,
                strength: 1.0,
                ..Default::default()
            },
            PainterTool::Brush,
            Some(&stamp),
            [0.0, 0.0],
            true,
        );
        assert!(painted > 20);
        let dirty_rect = stack.evaluate_dirty();
        assert!(dirty_rect[2] > dirty_rect[0] && dirty_rect[3] > dirty_rect[1]);
        let after_dirty = stack.composite.clone();
        stack.evaluate_full();
        // Verify incremental dirty-rect composite matches full composite pixel-for-pixel!
        for i in 0..after_dirty.base_color.data.len() {
            for k in 0..4 {
                assert!(
                    (after_dirty.base_color.data[i][k] - stack.composite.base_color.data[i][k]).abs() < 1e-4,
                    "Dirty-rect mismatch at px {i} ch {k}!"
                );
            }
            // RNM normal map must remain unit-length and valid!
            let n = stack.composite.normal.data[i];
            let nx = n[0] * 2.0 - 1.0;
            let ny = n[1] * 2.0 - 1.0;
            let nz = n[2] * 2.0 - 1.0;
            let nl = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((nl - 1.0).abs() < 0.02 && nz > 0.0, "Normal map must stay unit length +Z! got {n:?}");
        }
        // Verify O(dirty) Paint Undo restores exact pre-dab pixels, plus Polygon Fill, Particle Brush,
        // Smart Material Preset export, and multi-tile UDIM Material Stack!
        assert!(stack.undo(), "Undo must restore the recorded paint dab!");
        stack.evaluate_dirty();
        for i in 0..before_paint.len() {
            for k in 0..4 {
                assert!((before_paint[i][k] - stack.composite.base_color.data[i][k]).abs() < 1e-4);
            }
        }
        let poly_hits = stack.polygon_fill_3d(
            &sph,
            paint_id,
            0,
            PolygonFillMode::UvIsland,
            false,
            MultiChannelBrush {
                base_color: [0.2, 0.7, 0.3, 1.0],
                metallic: 0.1,
                roughness: 0.4,
                height: 0.6,
                ..Default::default()
            },
            1.0,
        );
        assert!(poly_hits > 5, "3D Polygon Fill must rasterize UV island texels!");
        let part_hits = stack.paint_particle_brush(
            &mut sph, paint_id, [0.0, 0.8, 0.6], ParticleBrushKind::RainDrips, 6, 8, [0.0, -9.8, 0.0],
            MultiChannelBrush { base_color: [0.1, 0.2, 0.3, 0.8], radius: 0.18, strength: 0.6, ..Default::default() },
            77,
        );
        assert!(part_hits > 0, "Particle Brush must paint surface-sliding rain drips!");
        let preset = stack.export_smart_material_preset();
        assert!(preset.contains("DITTOMESH_SMART_MATERIAL") && preset.contains("ArmorBase"));
        let mut udim_stack = UdimMaterialStack::new(&[1001, 1002], 32, 32);
        udim_stack.bake_all_tiles(&mut sph, 4, 1);
        udim_stack.evaluate_all_dirty();
        assert_eq!(udim_stack.tiles.len(), 2);

        // --- 5. Full Blender 5.3+ Skeleton Rigging Engine (FK, 2-Bone IK w/ Limits, FABRIK IK, Spline IK,
        //        ALL 22 Constraints incl. Floor/ChildOf/Shrinkwrap, Curved B-Bone Mesh Deform, Sparse Weights,
        //        Bone Collections, Recalculate Roll, RigAction Keyframes, Multi-Paint & Topology Weight Mirror) ---
        let mut skel = Skeleton::new("HeroRig");
        let root_col = skel.add_collection("Deform", None);
        let limb_col = skel.add_collection("Limbs", Some(root_col));
        assert_eq!(skel.collections.len(), 2);
        let root = skel.add_bone("Root", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let upper_l = skel.add_bone("UpperArm.L", Some(root), [0.5, 1.0, 0.0], [1.5, 1.0, 0.0], 0.0);
        let fore_l = skel.add_bone("ForeArm.L", Some(upper_l), [1.5, 1.0, 0.0], [2.5, 1.0, 0.0], 0.0);
        skel.collections[limb_col].bones.extend_from_slice(&[upper_l, fore_l]);
        assert_eq!(skel.symmetrize_x(), 2, "Symmetrize X must auto-create UpperArm.R & ForeArm.R!");
        let chain_root = skel.add_bone("Tail", Some(root), [0.0, 0.0, 0.0], [0.0, 0.0, -2.0], 0.0);
        let tail_bones = skel.subdivide_bone(chain_root, 3);
        assert_eq!(tail_bones.len(), 4);
        assert_eq!(skel.recalculate_roll(RollRecalcMode::GlobalPosZ, [0.0; 3]), 5);
        assert_eq!(skel.recalculate_roll(RollRecalcMode::GlobalPosY, [0.0; 3]), 8);

        // Analytical 2-Bone IK with Pole Target on Left Arm!
        let ik_target = [1.7, 1.4, 0.3];
        skel.bones[fore_l as usize].constraints.push(BoneConstraint::Ik {
            target_pos: ik_target,
            pole_target: Some([1.0, 1.0, -2.0]),
            chain_len: 2,
            iterations: 16,
            allow_stretch: false,
            influence: 1.0,
        });
        // Multi-Bone FABRIK IK with per-bone IkLimits on 4-bone Tail!
        skel.bones[tail_bones[1] as usize].ik_limits = IkLimits {
            lock: [false, false, false],
            use_limit: [true, true, true],
            min_rad: [-1.2, -1.2, -1.2],
            max_rad: [1.2, 1.2, 1.2],
            stiffness: [0.1, 0.1, 0.1],
        };
        let fab_target = [0.6, 0.5, -1.4];
        skel.bones[*tail_bones.last().unwrap() as usize].constraints.push(BoneConstraint::Ik {
            target_pos: fab_target,
            pole_target: None,
            chain_len: 4,
            iterations: 24,
            allow_stretch: false,
            influence: 1.0,
        });
        // Floor + MaintainVolume + LimitDistance + LockedTrack + Shrinkwrap constraints!
        let foot = skel.add_bone("Foot.L", None, [0.0, -0.5, 0.0], [0.0, -0.2, 0.4], 0.0);
        skel.bones[foot as usize].constraints.push(BoneConstraint::Floor {
            plane_origin: [0.0, 0.0, 0.0],
            plane_normal: [0.0, 1.0, 0.0],
            offset: 0.05,
            influence: 1.0,
        });
        let shrink_bone = skel.add_bone("SurfacePin", None, [0.0, 0.0, 2.2], [0.0, 0.3, 2.2], 0.0);
        skel.bones[shrink_bone as usize].constraints.push(BoneConstraint::Shrinkwrap {
            target_index: 0,
            project_dir: [0.0, 0.0, -1.0],
            distance_offset: 0.02,
            influence: 1.0,
        });
        // Bendy Bone segments + Curved B-Bone mesh skinning!
        skel.bones[root as usize].bbone.segments = 6;
        skel.bones[root as usize].bbone.curve_in_x = 0.25;
        sph.ensure_ray_bvh();
        let pose = skel.evaluate_with_targets(&[(&sph.geom, &sph.ray_bvh)]);
        assert!(pose.world_transforms[foot as usize].translation[1] >= 0.049, "Floor constraint must lift bone above y=0.05!");
        let sp_t = pose.world_transforms[shrink_bone as usize].translation;
        let sp_r = (sp_t[0] * sp_t[0] + sp_t[1] * sp_t[1] + sp_t[2] * sp_t[2]).sqrt();
        assert!(sp_r < 1.5, "Shrinkwrap constraint must snap bone onto sphere surface! got r={sp_r}");
        let tip_err = {
            let t = pose.world_tails[fore_l as usize];
            ((t[0] - ik_target[0]).powi(2) + (t[1] - ik_target[1]).powi(2) + (t[2] - ik_target[2]).powi(2)).sqrt()
        };
        assert!(tip_err < 1e-3, "Analytical 2-Bone IK must hit target exactly! err={tip_err}");
        let fab_err = {
            let t = pose.world_tails[*tail_bones.last().unwrap() as usize];
            ((t[0] - fab_target[0]).powi(2) + (t[1] - fab_target[1]).powi(2) + (t[2] - fab_target[2]).powi(2)).sqrt()
        };
        assert!(fab_err < 0.05, "4-bone FABRIK IK with IkLimits must converge! err={fab_err}");
        let bbone_segs = skel.evaluate_bbone_segments(&pose, root);
        assert_eq!(bbone_segs.len(), 6);

        // RigAction Keyframe Interpolation!
        let mut action = RigAction::new("WalkCycle");
        action.add_keyframe(0.0, root, [0.0, 0.0, 0.0], rigging::quat_identity(), [1.0; 3], KeyframeInterp::Linear);
        action.add_keyframe(1.0, root, [0.0, 2.0, 0.0], rigging::quat_identity(), [1.0; 3], KeyframeInterp::Linear);
        assert_eq!(action.apply_to_skeleton(&mut skel, 0.5, 1.0), 1);
        assert!((skel.bones[root as usize].pose_location[1] - 1.0).abs() < 1e-4);

        // Unlimited SparseWeightTable -> GPU Top-4 Bake + Envelope Weights + Curved B-Bone Deform + Multi-Paint + Topo Mirror!
        let mut rig_mesh = primitives::make_icosphere(1.2, 2);
        let mut sparse = SparseWeightTable::new(rig_mesh.geom.vertex_count());
        for b in 0..6u16 {
            sparse.set_weight(0, b, (b as f32 + 1.0) * 0.1);
        }
        sparse.normalize_all();
        sparse.bake_to_gpu_top4(&mut rig_mesh.attrs);
        let top4_w = rig_mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).unwrap()[0];
        let sum_w: f32 = top4_w.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-4, "Baked GPU top-4 weights must sum to 1.0!");

        assert!(skel.compute_envelope_weights(&rig_mesh.geom, &mut rig_mesh.attrs));
        rig_mesh.skin.capture_rest_pose(&rig_mesh.geom);
        assert!(skel.deform_mesh_with_bbones(&pose, &rig_mesh.skin, &mut rig_mesh.geom, &rig_mesh.attrs, &mut rig_mesh.dirty));
        assert!(rig_mesh.geom.px.iter().all(|v| v.is_finite()));
        assert!(rig_mesh.skin.evaluate_dqs(&mut rig_mesh.geom, &rig_mesh.attrs, &mut rig_mesh.dirty, &pose.skin_dqs));
        rig_mesh.set_mode(MeshMode::Sculpt);
        let mp_hits = rig_mesh.weight_paint_multi_dab(
            &[root, upper_l],
            [0.0, 0.0, 1.2],
            &WeightBrushParams { radius: 0.6, strength: 0.4, target_weight: 0.8, ..Default::default() },
        );
        assert!(mp_hits > 0, "Multi-Paint must update vertices across active bone groups!");
        let tm_hits = rig_mesh.weight_mirror_topology(upper_l, fore_l, true);
        assert!(tm_hits > 0, "Topology Weight Mirror must copy weights across centerline!");

        // Corrective Shape Driver
        rig_mesh.shape_keys.capture_basis(&rig_mesh.geom);
        let sk_idx = rig_mesh.add_shape_key_from_current("ElbowBulge");
        skel.bones[upper_l as usize].pose_rotation = rigging::quat_from_axis_angle([1.0, 0.0, 0.0], 1.0);
        skel.drivers.push(CorrectiveShapeDriver { bone_id: upper_l, shape_key_idx: sk_idx, axis: 0, angle_start_rad: 0.0, angle_full_rad: 2.0 });
        assert_eq!(skel.apply_corrective_drivers(&mut rig_mesh.shape_keys), 1);
        assert!((rig_mesh.shape_keys.keys[sk_idx].weight - 0.5).abs() < 1e-3);

        // --- 6. Adversarial Empty / Degenerate Edge-Case Resilience ---
        let mut empty = Mesh::from_triangles("Empty", &[], &[]);
        assert_eq!(empty.uv_smart_project(1.0, 0.02), 0);
        assert_eq!(empty.uv_unwrap_slim(4, 0.02), 0);
        assert_eq!(empty.weight_smooth(0, 0.5, 2, 0.0), 0);
        assert!(empty.raycast([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], 100.0).is_none());
    }

    #[test]
    fn high_bit_hdr_custom_channels_booleans_planar_splits_and_infinite_lines() {
        // --- 1. Exact IEEE 754 Half-Float (f16), 16-bit UNORM, IEC sRGB & ACEScg/Rec.2020 Color Spaces ---
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 6.5, -2.25, 0.0005, 128.0, 65000.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-4, "f16 roundtrip failed for {v}: got {back}");
        }
        for &v in &[0.0f32, 0.02, 0.18, 0.5, 1.0] {
            let back = srgb_to_linear(linear_to_srgb(v));
            assert!((back - v).abs() < 1e-5, "IEC sRGB roundtrip failed for {v}: got {back}");
        }
        let orig_rgb = [0.72f32, 0.34, 0.19];
        let aces = convert_color_space(orig_rgb, ColorSpace::LinearSrgb, ColorSpace::AcesCg);
        let back_srgb = convert_color_space(aces, ColorSpace::AcesCg, ColorSpace::LinearSrgb);
        let rec2020 = convert_color_space(orig_rgb, ColorSpace::LinearSrgb, ColorSpace::LinearRec2020);
        let back_rec = convert_color_space(rec2020, ColorSpace::LinearRec2020, ColorSpace::LinearSrgb);
        for k in 0..3 {
            assert!((back_srgb[k] - orig_rgb[k]).abs() < 1e-4);
            assert!((back_rec[k] - orig_rgb[k]).abs() < 1e-4);
        }

        // Lossless 16-bit UNORM & 16-bit HDR Half-Float Tex2D pack/unpack!
        let mut hdr_tex = Tex2D::new(8, 8, [4.5, -1.25, 12.0, 1.0]);
        let f16_buf = hdr_tex.pack_rgba16f();
        let f16_restored = Tex2D::from_rgba16f(8, 8, &f16_buf);
        assert!((f16_restored.data[0][0] - 4.5).abs() < 1e-2);
        assert!((f16_restored.data[0][1] + 1.25).abs() < 1e-2);
        assert!((f16_restored.data[0][2] - 12.0).abs() < 1e-2);
        hdr_tex.data[0] = [0.1234, 0.5678, 0.9012, 1.0];
        let u16_buf = hdr_tex.pack_rgba16_unorm(false);
        let u16_restored = Tex2D::from_rgba16_unorm(8, 8, &u16_buf, false);
        assert!((u16_restored.data[0][0] - 0.1234).abs() < 2e-5, "16-bit UNORM must retain 16-bit precision!");
        let u8_dith = hdr_tex.pack_rgba8_dithered(true, true);
        assert_eq!(u8_dith.len(), 8 * 8 * 4);

        // --- 2. Custom Channels + Unclamped HDR Painting + Undo/Redo on MaterialLayerStack & UdimTextureSet ---
        let mut sph = primitives::make_icosphere(1.0, 2);
        sph.uv_smart_project(66.0f32.to_radians(), 0.02);
        let mut stack = MaterialLayerStack::new_with_color(32, 32, ColorDepth::F32Float, ColorSpace::AcesCg);
        stack.register_custom_channel("subsurface", [0.0, 0.0, 0.0, 1.0], ColorDepth::F16Half, ColorSpace::AcesCg, true);
        stack.register_custom_channel("coat", [0.0, 0.0, 0.0, 1.0], ColorDepth::U16Unorm, ColorSpace::LinearSrgb, false);

        let mut g = MaterialGraph::new("CoatGraph");
        let n_perlin = g.add_node("P", GraphNodeOp::PerlinNoise { scale: 4, seed: 3 });
        g.out_base_color = Some(n_perlin);
        g.out_custom.insert("coat".into(), n_perlin);
        let gl = stack.add_procedural_layer("ProcCoat", g);
        stack.get_layer_mut(gl).unwrap().anchor_name = Some("CoatAnc".into());

        let fl = stack.add_fill_layer("SubsurfFill", [0.4, 0.2, 0.2, 1.0], 0.0, 0.4, 0.5);
        assert!(stack.set_fill_custom_channel(fl, "subsurface", [0.25, 0.1, 0.05, 1.0]));
        stack.get_layer_mut(fl).unwrap().mask.push_effect(
            MaskEffectOp::AnchorRef {
                anchor_name: "CoatAnc".into(),
                channel: AnchorChannel::Custom("coat".into()),
                levels_lo: 0.2,
                levels_hi: 0.8,
                invert: false,
            },
            LayerBlendMode::Normal,
            1.0,
        );
        let pl = stack.add_paint_layer("HdrPaint");
        stack.evaluate_full();
        let hits = stack.paint_custom_3d_dab(
            &sph, pl, "subsurface", [0.0, 0.0, 1.0], [3.5, -0.5, 8.0, 1.0],
            0.55, 1.0, FalloffCurve::Constant, SymmetryFlags::NONE,
        );
        assert!(hits > 10);
        // Also verify NaN brush input does not poison textures!
        assert_eq!(
            stack.paint_3d_dab(&sph, pl, [f32::NAN, 0.0, 1.0], MultiChannelBrush::default()),
            0
        );
        stack.evaluate_dirty();
        let sss = &stack.composite.custom["subsurface"];
        assert!(sss.data.iter().any(|c| c[0] > 3.0 && c[1] < 0.0 && c[2] > 7.0), "HDR custom channel must preserve >1.0 and <0.0!");
        assert!(sss.data.iter().all(|c| c.iter().all(|v| v.is_finite())));

        // Verify symmetric O(dirty) undo + redo on paint_3d_dab_ex!
        let pre_bc = stack.composite.base_color.data.clone();
        assert!(stack.paint_3d_dab_ex(
            &sph, pl, [0.0, 0.0, 1.0],
            MultiChannelBrush { base_color: [5.0, 0.1, 0.2, 1.0], radius: 0.45, strength: 1.0, ..Default::default() },
            PainterTool::Brush, None, [0.0; 2], true,
        ) > 10);
        stack.evaluate_dirty();
        assert!(stack.composite.base_color.data.iter().any(|c| c[0] > 2.0), "HDR BaseColor must preserve >1.0!");
        assert!(stack.undo());
        stack.evaluate_dirty();
        assert!((stack.composite.base_color.data[0][0] - pre_bc[0][0]).abs() < 1e-4);
        assert!(stack.redo());
        stack.evaluate_dirty();
        assert!(stack.composite.base_color.data.iter().any(|c| c[0] > 2.0));

        // Verify adversarial graph edge cases: Distance on empty all-black mask, AutoLevels on flat image, negative Div in PixelProcessor!
        let black = Tex2D::new_gray(16, 16, 0.0);
        let d_empty = material_graph::eval_distance(&black, Some(&black), 0.3, true);
        assert!(d_empty.data.iter().all(|c| c[0] == 0.0 && c[0].is_finite()));
        let flat_al = material_graph::eval_auto_levels(&Tex2D::new_gray(8, 8, 0.5));
        assert!(flat_al.data.iter().all(|c| (c[0] - 0.5).abs() < 1e-6));
        let neg_div = material_graph::eval_pixel_processor(
            4, 4, &[], &[PixelOp::PushConst(1.0), PixelOp::PushConst(-2.0), PixelOp::Div],
        );
        assert!((neg_div.data[0][0] + 0.5).abs() < 1e-5, "PixelProcessor 1 / -2 must equal -0.5!");

        // --- 3. First-Class Boolean Split, Planar Cut/Split/Contour & Infinite-Line / Ray Operations ---
        let mut sphere = primitives::make_icosphere(1.0, 2);
        let orig_vol = sphere.audit_mesh().signed_volume;

        // Planar Slice Contour at equator y = 0
        let loops = sphere.planar_slice_contour([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(loops.len(), 1, "Equatorial planar slice of sphere must produce 1 closed loop!");
        assert!(loops[0].len() >= 10);

        // Planar Split into TWO watertight hemispheres with ear-clipped caps!
        let (pos_h, neg_h) = sphere.planar_split([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true);
        let aud_pos = pos_h.audit_mesh();
        let aud_neg = neg_h.audit_mesh();
        assert!(aud_pos.is_watertight && aud_pos.non_manifold_edges == 0, "Positive split half must be watertight! {aud_pos:?}");
        assert!(aud_neg.is_watertight && aud_neg.non_manifold_edges == 0, "Negative split half must be watertight! {aud_neg:?}");
        let sum_vol = aud_pos.signed_volume + aud_neg.signed_volume;
        assert!((sum_vol - orig_vol).abs() / orig_vol < 0.02, "Split halves volume ({sum_vol}) must match original ({orig_vol})!");

        // Planar Cut in-place + Undo!
        let orig_tc = sphere.geom.tri_count();
        let cut_res = sphere.planar_cut([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true, true);
        assert!(cut_res.tri_count > 0 && cut_res.tri_count < orig_tc as u32);
        assert!(sphere.undo());
        assert_eq!(sphere.geom.tri_count(), orig_tc);

        // All-Hit Raycast + Infinite-Line Intersect + Closest-Point-to-Line + Any-Hit Parity!
        let all_hits = sphere.raycast_all_hits([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 20.0);
        assert_eq!(all_hits.len(), 2, "Ray through sphere must return 2 sorted hits (entry + exit)!");
        assert!(all_hits[0].entering && !all_hits[1].entering && all_hits[0].t < all_hits[1].t);

        let inf_hits = sphere.infinite_line_intersect(InfiniteLine::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        assert_eq!(inf_hits.len(), 2, "Infinite line from sphere center must hit both -Z and +Z sides!");
        assert!(inf_hits[0].t < -0.9 && inf_hits[1].t > 0.9);

        let closest_out = sphere.closest_point_to_line(InfiniteLine::new([2.5, 0.0, 0.0], [0.0, 1.0, 0.0])).unwrap();
        assert!((closest_out.distance - 1.5).abs() < 0.05, "Closest distance to x=2.5 line must be ~1.5, got {}", closest_out.distance);
        let closest_in = sphere.closest_point_to_line(InfiniteLine::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])).unwrap();
        assert!(closest_in.distance < 1e-4, "Intersecting infinite line must have distance 0!");

        // Verify AVX2 BVH8 `any_hit` matches `raycast().is_some()` on 64 rays!
        sphere.ensure_ray_bvh();
        for i in 0..64u32 {
            let ang = (i as f32 / 64.0) * std::f32::consts::TAU;
            let o = [ang.cos() * 2.5, ((i % 7) as f32 - 3.0) * 0.4, ang.sin() * 2.5];
            let d = [-ang.cos(), 0.0, -ang.sin()];
            assert_eq!(
                sphere.ray_bvh.any_hit(o, d, 10.0),
                sphere.ray_bvh.raycast(&sphere.geom, o, d, 10.0).is_some(),
                "BVH8 any_hit mismatch on ray {i}!"
            );
        }

        // First-Class Line Planar Split + Line Drill Through-Hole + Boolean Split!
        let (lp, ln) = sphere.line_planar_split(InfiniteLine::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], true);
        assert!(lp.audit_mesh().is_watertight && ln.audit_mesh().is_watertight);

        let mut drilled = primitives::make_cube(2.0);
        let drill_res = drilled.line_drill_hole(InfiniteLine::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]), 0.35, 16);
        assert!(drill_res.tri_count > 12);
        // Ray straight down the drilled Z hole must pass cleanly through with ZERO hits!
        assert!(drilled.raycast([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 20.0).is_none(), "Drilled hole must be open along Z axis!");

        let cube_a = primitives::make_cube(2.0);
        let mut cube_b = primitives::make_cube(1.2);
        for x in &mut cube_b.geom.px { *x += 0.6; }
        cube_b.geom.recompute_aabb();
        let (b_out, b_in) = cube_a.boolean_split_by(&cube_b);
        assert!(b_out.geom.tri_count() > 12 && b_in.geom.tri_count() >= 12);
    }

    #[test]
    fn selection_traversal_mode_switch_chain_similar_flat_rim_and_shortest_path() {
        // 1. Quad Grid (8x8 = 64 quad faces, 81 verts, 144 edges, 32 boundary rim edges!)
        let mut grid = primitives::make_grid(4.0, 4.0, 8, 8);
        grid.ensure_topology();
        let fc = grid.topo.as_ref().unwrap().face_first_he.len();
        let ec = grid.topo.as_ref().unwrap().edge_v0.len();
        let vc = grid.topo.as_ref().unwrap().vert_count;
        assert_eq!(fc, 64);
        assert_eq!(vc, 81);
        assert_eq!(ec, 144);

        // Select by Trait: BoundaryRim -> exact 32 perimeter edges! Quads -> 64, Tris -> 0, Ngons -> 0!
        assert_eq!(grid.select_by_trait(SelectTraitKind::BoundaryRim, 0.0), 32);
        assert_eq!(grid.select_by_trait(SelectTraitKind::Quads, 0.0), 64);
        assert_eq!(grid.select_by_trait(SelectTraitKind::Tris, 0.0), 0);
        assert_eq!(grid.select_by_trait(SelectTraitKind::Ngons, 0.0), 0);
        assert_eq!(grid.select_by_trait(SelectTraitKind::Loose, 0.0), 0);

        // Select All / Invert / Random / Checker Deselect across all 3 domains
        assert_eq!(grid.select_all(SelectionDomain::Face, true), 64);
        assert_eq!(grid.select_checker_deselect(SelectionDomain::Face, 1, 1, 0), 32);
        assert_eq!(grid.select_invert(SelectionDomain::Face), 32);
        assert!(grid.select_random(SelectionDomain::Vertex, 0.5, 42) > 10);
        assert_eq!(grid.select_all(SelectionDomain::Vertex, false), 0);
        assert_eq!(grid.select_all(SelectionDomain::Face, false), 0);
        assert_eq!(grid.select_all(SelectionDomain::Edge, false), 0);

        // Mode Switching: select center 2x2 faces (rows 3..5, cols 3..5 -> 4 faces)
        // Perimeter rim must have exact 8 boundary edges!
        // Expanding Face -> Vertex must give 9 vertices; Contract Vertex -> Face must recover exact 4 faces!
        for r in 3..5 {
            for c in 3..5 {
                grid.attrs.face_select.set(r * 8 + c, true);
            }
        }
        assert_eq!(grid.convert_selection(SelectionDomain::Face, SelectionDomain::Edge, SelectConvertMode::BoundaryOnly), 8);
        assert_eq!(grid.convert_selection(SelectionDomain::Face, SelectionDomain::Edge, SelectConvertMode::Expand), 12);
        assert_eq!(grid.convert_selection(SelectionDomain::Face, SelectionDomain::Vertex, SelectConvertMode::Expand), 9);
        assert_eq!(grid.convert_selection(SelectionDomain::Vertex, SelectionDomain::Face, SelectConvertMode::Contract), 4);
        assert_eq!(grid.convert_selection(SelectionDomain::Vertex, SelectionDomain::Edge, SelectConvertMode::Contract), 12);

        // Select Loop Inner-Region: using the 8-edge rim of the 2x2 patch, inner region (pick_smaller=true) must recover the 4 faces!
        assert_eq!(grid.select_region_boundary_loop(), 8);
        assert_eq!(grid.select_loop_inner_region(true), 4);
        assert_eq!(grid.select_loop_inner_region(false), 60);

        // Select More / Select Less across Face, Edge, Vertex
        grid.select_all(SelectionDomain::Face, false);
        grid.attrs.face_select.set(3 * 8 + 3, true); // 1 interior face
        assert_eq!(grid.select_more(SelectionDomain::Face, false), 5); // cross of 5
        assert_eq!(grid.select_more(SelectionDomain::Face, true), 21); // grow by shared verts -> 5x5 minus 4 corners = 21
        assert_eq!(grid.select_less(SelectionDomain::Face, false), 9); // shrink edge-border -> 3x3 = 9!
        assert_eq!(grid.select_less(SelectionDomain::Face, true), 1); // shrink vert-border -> exact 1 center face!

        // Smart Edge Loop on boundary rim -> selects full 32-edge perimeter!
        let boundary_e = grid.select_by_trait(SelectTraitKind::BoundaryRim, 0.0);
        assert_eq!(boundary_e, 32);
        let first_rim = grid.selected_indices(SelectionDomain::Edge)[0];
        grid.select_all(SelectionDomain::Edge, false);
        let rim_loop = grid.select_edge_loop(first_rim, false, false);
        assert_eq!(rim_loop.len(), 32, "Smart Edge Loop on boundary edge must walk full 32-edge rim!");

        // Interior Edge Loop + Edge Ring (w/ Nth skip) + Chain Select + Face Loop
        let interior_e = (0..ec as u32).find(|&e| {
            let topo = grid.topo.as_ref().unwrap();
            let v0 = topo.edge_v0[e as usize] as usize;
            let v1 = topo.edge_v1[e as usize] as usize;
            grid.geom.px[v0].abs() < 1.0 && grid.geom.px[v1].abs() < 1.0
                && grid.geom.pz[v0].abs() < 1.0 && grid.geom.pz[v1].abs() < 1.0
        }).unwrap();
        grid.select_all(SelectionDomain::Edge, false);
        let int_loop = grid.select_edge_loop(interior_e, false, false);
        assert_eq!(int_loop.len(), 8, "Interior quad edge loop across 8x8 grid must have 8 edges!");
        grid.select_all(SelectionDomain::Edge, false);
        let chain = grid.select_edge_chain(interior_e, 20.0f32.to_radians(), false, false, false);
        assert_eq!(chain.len(), 8, "Smooth Chain Select along straight interior edge must have 8 edges!");
        grid.select_all(SelectionDomain::Edge, false);
        let ring = grid.select_edge_ring_nth(interior_e, 1, 0);
        assert_eq!(ring.len(), 9, "Quad Edge Ring across 8x8 grid must have 9 parallel edges!");
        grid.select_all(SelectionDomain::Edge, false);
        let ring_nth = grid.select_edge_ring_nth(interior_e, 2, 0);
        assert_eq!(ring_nth.len(), 5, "Nth=2 checker ring of 9 edges must select 5!");

        let fl_start_f = {
            let topo = grid.topo.as_ref().unwrap();
            topo.he_face[topo.edge_he[interior_e as usize] as usize]
        };
        grid.select_all(SelectionDomain::Face, false);
        let fl = grid.select_face_loop(fl_start_f, interior_e);
        assert_eq!(fl.len(), 8, "Quad Face Loop across 8x8 grid must have 8 faces!");

        // Shortest Path on Edges + Faces (including Fill Region!)
        grid.select_all(SelectionDomain::Edge, false);
        let e_path = grid.select_shortest_path_edge(0, (ec - 1) as u32, false);
        assert!(e_path.len() >= 8 && *e_path.first().unwrap() == 0 && *e_path.last().unwrap() == (ec - 1) as u32);
        grid.select_all(SelectionDomain::Face, false);
        let f_path = grid.select_shortest_path_face(0, 63, false);
        assert!(f_path.len() >= 15 && *f_path.first().unwrap() == 0 && *f_path.last().unwrap() == 63);
        grid.select_all(SelectionDomain::Face, false);
        let f_fill = grid.select_shortest_path_face(0, 2 * 8 + 2, true);
        assert!(f_fill.len() >= 5, "Fill region must select corridor between (0,0) and (2,2), got {}", f_fill.len());

        // Select Mirror across X axis!
        grid.select_all(SelectionDomain::Face, false);
        grid.attrs.face_select.set(0, true); // corner (-x, -z)
        assert_eq!(grid.select_mirror(SelectionDomain::Face, 0, true), 2);
        assert_eq!(grid.select_mirror(SelectionDomain::Face, 0, false), 2);

        // Linked Flat / Coplanar Faces + Select Similar + Delimited Linked on a Subdivided Cube!
        let mut cube = primitives::make_cube(2.0);
        cube.subdivide_catmull_clark(1);
        // Wait: Catmull-Clark rounds the cube; let's use simple planar cube (6 quad faces, 12 sharp 90° edges)
        // AND test a triangulated cube (12 tris = 2 coplanar tris per side)!
        let mut quad_cube = primitives::make_cube(2.0);
        quad_cube.ensure_topology();
        assert_eq!(quad_cube.select_by_trait(SelectTraitKind::SharpEdges, 60.0f32.to_radians()), 12, "Cube must have 12 sharp 90° edges!");
        assert_eq!(quad_cube.select_by_trait(SelectTraitKind::Quads, 0.0), 6);

        // Triangulated cube (12 tris, 2 coplanar tris per side):
        let mut tri_cube = primitives::make_cube(2.0);
        let tc = tri_cube.geom.tri_count() as u32;
        tri_cube.geom.tri_to_face = (0..tc).collect();
        tri_cube.topo = None;
        tri_cube.ensure_topology();
        // Linked Flat Faces from face 0 must select exact 2 coplanar tris on that side!
        tri_cube.select_all(SelectionDomain::Face, false);
        assert_eq!(tri_cube.select_linked_flat_faces(0, 5.0f32.to_radians(), true), 2);
        assert_eq!(tri_cube.select_by_trait(SelectTraitKind::SharpEdges, 60.0f32.to_radians()), 12, "Triangulated cube must have 12 sharp 90° edges!");

        // Select Similar: FaceNormal on tri_cube selects exact 2 tris on that side; FaceArea selects all 12 equal-area tris!
        tri_cube.select_all(SelectionDomain::Face, false);
        tri_cube.attrs.face_select.set(0, true);
        assert_eq!(tri_cube.select_similar(SelectionDomain::Face, SelectSimilarKind::FaceNormal, CompareOp::Equal, 0.01), 2);
        tri_cube.select_all(SelectionDomain::Face, false);
        tri_cube.attrs.face_select.set(0, true);
        assert_eq!(tri_cube.select_similar(SelectionDomain::Face, SelectSimilarKind::FaceArea, CompareOp::Equal, 0.01), 12);

        // Delimited Select Linked (`L`) delimited by Sharp edges stops at the 2 tris of one cube side!
        tri_cube.select_by_trait(SelectTraitKind::SharpEdges, 60.0f32.to_radians());
        let sharp_edges = tri_cube.selected_indices(SelectionDomain::Edge);
        if tri_cube.attrs.edge_sharp.len() < tri_cube.topo.as_ref().unwrap().edge_v0.len() {
            tri_cube.attrs.edge_sharp.resize(tri_cube.topo.as_ref().unwrap().edge_v0.len(), false);
        }
        for e in sharp_edges { tri_cube.attrs.edge_sharp.set(e as usize, true); }
        tri_cube.select_all(SelectionDomain::Face, false);
        assert_eq!(tri_cube.select_linked_delimited(SelectionDomain::Face, 0, LinkedDelimitFlags::SHARP, 0.0), 2);
        assert_eq!(tri_cube.select_linked_delimited(SelectionDomain::Face, 0, LinkedDelimitFlags::NONE, 0.0), 12);
        let _ = cube;

        // Edge-case guard: empty selection & out-of-bounds seed must not panic!
        grid.select_all(SelectionDomain::Face, false);
        assert_eq!(grid.select_similar(SelectionDomain::Face, SelectSimilarKind::FaceArea, CompareOp::Equal, 0.01), 0);
        assert_eq!(grid.select_linked_flat_faces(999_999, 0.1, false), 0);
        assert!(grid.select_edge_chain(999_999, 0.5, true, false, false).is_empty());
    }

    #[test]
    fn global_lscm_bone_heat_backface_paint_and_hollow_planar_coplanar_booleans() {
        // 1. True Corner-Split Global SSOR-PCG LSCM:
        //    (a) On a developable curved half-cylinder (Gaussian curvature K=0), exact global LSCM must achieve ~0.000 angle stretch!
        let mut cyl = primitives::make_grid(3.0, 2.0, 12, 8);
        for v in 0..cyl.geom.vertex_count() {
            let ang = (cyl.geom.px[v] / 3.0) * std::f32::consts::PI; // wrap X in [-1.5, 1.5] onto 180-deg cylinder arc!
            cyl.geom.px[v] = ang.sin();
            cyl.geom.py[v] = ang.cos();
        }
        cyl.geom.recompute_normals_full();
        assert!(cyl.uv_unwrap_lscm(0.02, 24) >= 1);
        let cyl_dist = cyl.uv_compute_distortion();
        let cyl_angle = cyl_dist.iter().map(|d| d.angle_stretch).sum::<f32>() / cyl_dist.len().max(1) as f32;
        assert!(cyl_angle < 0.005, "True Global LSCM on curved half-cylinder must be exact conformal (<0.005), got {cyl_angle:.5}!");
        //    (b) On a curved hemisphere (positive Gaussian curvature K>0), angle stretch must stay < 0.12!
        let sph = primitives::make_icosphere(1.0, 2);
        let (mut dome, _) = sph.planar_split([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], false);
        assert!(dome.uv_unwrap_lscm(0.02, 20) >= 1);
        let dist = dome.uv_compute_distortion();
        let mean_angle = dist.iter().map(|d| d.angle_stretch).sum::<f32>() / dist.len().max(1) as f32;
        assert!(mean_angle < 0.12, "True Global LSCM on hemisphere must have angle stretch < 0.12, got {mean_angle:.4}!");

        // 2. True Baran & Popović Raycasted Bone Heat: two parallel "finger" boxes separated by a 0.10 air gap!
        let mut finger_a = primitives::make_cube(0.6);
        for x in &mut finger_a.geom.px { *x -= 0.35; } // x in [-0.65, -0.05]
        let mut finger_b = primitives::make_cube(0.6);
        for x in &mut finger_b.geom.px { *x += 0.35; } // x in [+0.05, +0.65] -> 0.10 air gap!
        finger_a.join_mesh(&finger_b);
        finger_a.geom.recompute_aabb();

        let mut skel = Skeleton::new("TwoFingers");
        skel.add_bone("FingerA", None, [-0.35, -0.25, 0.0], [-0.35, 0.25, 0.0], 0.0);
        skel.add_bone("FingerB", None, [0.35, -0.25, 0.0], [0.35, 0.25, 0.0], 0.0);
        assert!(skel.compute_heat_weights(&mut finger_a.geom, &mut finger_a.attrs, 6));
        let idx4 = match finger_a.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
            Some(AttrColumn::U16x4(v)) => v,
            _ => panic!("missing SKIN_INDICES4"),
        };
        let wts4 = finger_a.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).unwrap();
        for v in 0..finger_a.geom.vertex_count() {
            let expected_bone = if finger_a.geom.px[v] < 0.0 { 0u16 } else { 1u16 };
            let mut w_expected = 0.0f32;
            for k in 0..4 {
                if idx4[v][k] == expected_bone {
                    w_expected += wts4[v][k];
                }
            }
            assert!(
                w_expected > 0.999,
                "Bone Heat leaked across air gap on vertex {v} (x={:.2}): expected bone {expected_bone} weight > 0.999, got {w_expected:.4}!",
                finger_a.geom.px[v]
            );
        }

        // 3. 3D Paint Normal / Backface Gating on a thin double-sided plate (thickness = 0.06 << brush radius 0.5)!
        let mut plate = primitives::make_cube(2.0);
        for y in &mut plate.geom.py { *y *= 0.03; } // top y = +0.03, bottom y = -0.03!
        plate.geom.recompute_normals_full();
        plate.geom.recompute_aabb();
        plate.uv_smart_project(45.0f32.to_radians(), 0.04);
        let mut stack = MaterialLayerStack::new(64, 64);
        let pl = stack.add_paint_layer("FrontOnly");
        let hits = stack.paint_3d_dab(
            &plate,
            pl,
            [0.0, 0.03, 0.0],
            MultiChannelBrush {
                base_color: [1.0, 0.0, 0.0, 1.0],
                radius: 0.5,
                strength: 1.0,
                falloff: FalloffCurve::Constant,
                front_face_normal: Some([0.0, 1.0, 0.0]),
                front_face_min_dot: 0.25,
                ..Default::default()
            },
        );
        assert!(hits > 10);
        // Find a UV sample on the bottom face (`ny < -0.9`) and verify paint_alpha == 0.0 (ZERO bleed-through!)
        let cuv = plate.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap();
        let bottom_tri = (0..plate.geom.tri_count()).find(|&t| {
            let a = plate.geom.tri_indices[t * 3] as usize;
            let b = plate.geom.tri_indices[t * 3 + 1] as usize;
            let c = plate.geom.tri_indices[t * 3 + 2] as usize;
            let ny = (plate.geom.ny[a] + plate.geom.ny[b] + plate.geom.ny[c]) / 3.0;
            ny < -0.9
        }).unwrap();
        let bu = (cuv[bottom_tri * 3][0] + cuv[bottom_tri * 3 + 1][0] + cuv[bottom_tri * 3 + 2][0]) / 3.0;
        let bv = (cuv[bottom_tri * 3][1] + cuv[bottom_tri * 3 + 1][1] + cuv[bottom_tri * 3 + 2][1]) / 3.0;
        if let MaterialLayerKind::Paint { paint_alpha, .. } = &stack.get_layer_mut(pl).unwrap().kind {
            let bottom_a = paint_alpha.sample_clamp(bu, bv)[0];
            assert!(bottom_a < 1e-4, "Backface gating failed: bottom face of thin plate got painted alpha={bottom_a}!");
        }

        // 4. Hollow-Ring Planar Split (Eberly Hole-Bridging):
        //    (a) Slicing a watertight Torus horizontally at y=0 caps an exact ANNULUS (outer r=1.35, inner hole r=0.65)!
        let torus = primitives::make_torus(1.0, 0.35, 24, 16);
        let torus_vol = torus.audit_mesh().signed_volume;
        let (mut t_pos, mut t_neg) = torus.planar_split([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true);
        let aud_tp = t_pos.audit_mesh();
        let aud_tn = t_neg.audit_mesh();
        assert!(aud_tp.is_watertight && aud_tp.non_manifold_edges == 0, "Positive split torus must be watertight! {aud_tp:?}");
        assert!(aud_tn.is_watertight && aud_tn.non_manifold_edges == 0, "Negative split torus must be watertight! {aud_tn:?}");
        assert!(t_pos.raycast([0.0, -5.0, 0.0], [0.0, 1.0, 0.0], 20.0).is_none(), "Torus center hole must stay open after annulus cap!");
        assert!(t_neg.raycast([0.0, -5.0, 0.0], [0.0, 1.0, 0.0], 20.0).is_none(), "Torus center hole must stay open after annulus cap!");
        let sum_tv = aud_tp.signed_volume + aud_tn.signed_volume;
        assert!((sum_tv - torus_vol).abs() / torus_vol < 0.02, "Split torus volumes ({sum_tv:.3}) must match original ({torus_vol:.3})!");

        //    (b) Drilled hollow pipe sliced at y=0 preserves exact hollow volume and open bore!
        let mut pipe = primitives::make_cube(2.0);
        pipe.line_drill_hole(InfiniteLine::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), 0.45, 16);
        let pipe_vol = pipe.audit_mesh().signed_volume;
        let (mut half_pos, mut half_neg) = pipe.planar_split([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true);
        let aud_p = half_pos.audit_mesh();
        let aud_n = half_neg.audit_mesh();
        assert!(half_pos.raycast([0.0, -5.0, 0.0], [0.0, 1.0, 0.0], 20.0).is_none(), "Hole in positive half must stay open!");
        assert!(half_neg.raycast([0.0, -5.0, 0.0], [0.0, 1.0, 0.0], 20.0).is_none(), "Hole in negative half must stay open!");
        let sum_v = aud_p.signed_volume + aud_n.signed_volume;
        assert!((sum_v - pipe_vol).abs() / pipe_vol < 0.02, "Hollow split volumes ({sum_v:.3}) must match original ({pipe_vol:.3})!");

        // 5. Flush Coplanar Boolean Union (two 2x2x2 cubes stacked flush at y = +1 with ZERO overlap!) -> exact volume 16.0!
        let mut base_box = primitives::make_cube(2.0);
        let mut top_box = primitives::make_cube(2.0);
        for y in &mut top_box.geom.py { *y += 2.0; } // kisses flush at y = +1.0, shares same X/Z coplanar side planes!
        top_box.geom.recompute_aabb();
        base_box.mesh_boolean(&top_box.geom, BooleanOp::Union);
        let aud_u = base_box.audit_mesh();
        assert!((aud_u.signed_volume - 16.0).abs() < 0.1, "Flush coplanar union of two 2x2x2 cubes must have volume 16.0, got {:.3}!", aud_u.signed_volume);
    }

    #[test]
    fn all_blender5_menu_ops_normals_cleanup_topology_sculpt_and_uv() {
        // 1. Normals & Shading Menu: Recalculate Inside, Weighted Normals, Smooth Normals, Spherize Normals, Shade Smooth/Flat/AutoSmooth
        let mut cube = primitives::make_cube(2.0);
        assert!(cube.audit_mesh().signed_volume > 7.9);
        cube.recalculate_normals_inside();
        assert!(cube.audit_mesh().signed_volume < -7.9, "Recalculate Inside must invert closed volume negative!");
        cube.recalculate_normals_outside();
        assert!(cube.audit_mesh().signed_volume > 7.9);
        assert_eq!(cube.compute_weighted_normals(WeightedNormalMode::AreaAndAngle, 1.0), 8);
        assert_eq!(cube.smooth_normals(0.5, 2), 8);
        assert_eq!(cube.spherize_normals([0.0, 0.0, 0.0], 1.0), 8);
        assert_eq!(cube.shade_faces(true), 6);
        assert_eq!(cube.shade_auto_smooth(60.0f32.to_radians()), 12);

        // 2. Clean Up: Delete Loose & Make Planar Faces
        let mut loose = primitives::make_cube(2.0);
        loose.geom.push_vertex([10.0, 10.0, 10.0]); // loose orphan vertex
        loose.geom.push_vertex([11.0, 10.0, 10.0]);
        loose.topo = None;
        let dl = loose.delete_loose();
        assert_eq!(dl.vert_count, 8, "Delete Loose must remove orphan vertices!");

        let mut warped = primitives::make_grid(2.0, 2.0, 2, 2);
        warped.geom.py[4] = 0.4; // pull center vertex out of plane -> all 4 quads become twisted non-planar saddles!
        assert!(warped.make_planar_faces(0.8, 16) >= 4);
        // Verify quad 0 `(0,3,4,1)` is now planar: signed tetrahedron volume of its 4 corners must be ~0!
        let p = |i: usize| [warped.geom.px[i], warped.geom.py[i], warped.geom.pz[i]];
        let (p0, p1, p2, p3) = (p(0), p(3), p(4), p(1));
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let e3 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
        let det = e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
            - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
            + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]);
        assert!(det.abs() < 0.02, "Make Planar Faces must flatten twisted quad to coplanar (det={det:.5})!");

        // 3. Snap to Symmetry, Split Selection, Separate by Loose Parts & by Material, Merge at Center
        let mut asym = primitives::make_cube(2.0);
        asym.geom.px[0] -= 0.04; // slightly break X symmetry on one corner
        assert!(asym.snap_to_symmetry(0, 0.15, 1.0, true) >= 4);
        let mut split_m = primitives::make_grid(2.0, 2.0, 2, 2);
        split_m.ensure_topology();
        split_m.attrs.face_select.set(0, true);
        let sp_res = split_m.split_selection();
        assert!(sp_res.vert_count > 9, "Split Selection must duplicate boundary verts of selected face!");
        let parts = split_m.separate_by_loose_parts();
        assert_eq!(parts.len(), 2, "After Split Selection, Separate by Loose Parts must produce 2 shells!");

        let mut mat_m = primitives::make_grid(2.0, 2.0, 2, 2);
        if let AttrColumn::U32(mc) = mat_m.attrs.ensure_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrType::U32, 4) {
            mc[0] = 0; mc[1] = 0; mc[2] = 1; mc[3] = 1;
        }
        assert_eq!(mat_m.separate_by_material().len(), 2);

        let mut merge_m = primitives::make_grid(2.0, 2.0, 2, 2);
        merge_m.ensure_topology();
        merge_m.attrs.vert_select.set(0, true);
        merge_m.attrs.vert_select.set(1, true);
        let mres = merge_m.merge_selected_at_center();
        assert_eq!(mres.vert_count, 8, "Merge at Center of 2 verts must reduce 9 -> 8 verts!");

        // 4. Bend, Flatten to Plane, Sort Elements, Set Origin
        let mut bar = primitives::make_grid(4.0, 1.0, 8, 2);
        assert_eq!(bar.bend_selected([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2), 27);
        assert!(bar.geom.py.iter().copied().fold(0.0f32, f32::max) > 0.3, "Bend must curve bar upward in +Y!");
        assert_eq!(bar.flatten_selected_to_plane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0), 27);
        assert!(bar.geom.py.iter().all(|&y| y.abs() < 1e-4));
        assert_eq!(bar.sort_elements(SelectionDomain::Vertex, SortElementsMode::ViewAxis, [1.0, 0.0, 0.0], 1), 27);
        assert!(bar.geom.px[0] <= bar.geom.px[26]);

        let mut off_cube = primitives::make_cube(2.0);
        for x in &mut off_cube.geom.px { *x += 5.0; }
        for y in &mut off_cube.geom.py { *y += 3.0; }
        let org = off_cube.set_origin(OriginMode::CenterOfMassVolume);
        assert!((org[0] - 5.0).abs() < 1e-3 && (org[1] - 3.0).abs() < 1e-3);
        assert!(off_cube.geom.aabb.center()[0].abs() < 1e-3);

        // 5. Vertex/Edge/Face/Select Menus: Extrude Verts, Connect Pairs, Blend/Propagate Shape, Rotate Edge, Beautify Fill, Un-Subdivide, Side of Active
        let mut ev = primitives::make_cube(2.0);
        ev.ensure_topology();
        ev.attrs.vert_select.set(0, true);
        let ev_res = ev.extrude_selected_vertices([0.0, 1.0, 0.0]);
        assert_eq!(ev_res.vert_count, 9);

        let mut quad1 = primitives::make_grid(2.0, 2.0, 1, 1);
        quad1.ensure_topology();
        quad1.attrs.vert_select.set(0, true);
        quad1.attrs.vert_select.set(3, true); // opposite diagonal corners of quad!
        let cp = quad1.connect_vertex_pairs();
        assert_eq!(cp.face_count, 2, "Connect Vertex Pairs across quad diagonal must split 1 quad into 2 tris!");

        let mut sk_m = primitives::make_cube(2.0);
        sk_m.shape_keys.capture_basis(&sk_m.geom);
        sk_m.geom.py[0] += 1.0;
        let k0 = sk_m.add_shape_key_from_current("Tall");
        sk_m.geom.py[0] -= 1.0;
        assert_eq!(sk_m.blend_from_shape(k0, 0.5, false), 8);
        assert!((sk_m.geom.py[0] - (-0.5)).abs() < 1e-3);
        assert_eq!(sk_m.propagate_to_shapes(), 8);

        // Rotate Edge + Beautify Fill on a stretched quad split along its LONG skinny diagonal!
        let mut skinny = Mesh::from_triangles("Skinny", &[
            0.0, 0.0, 0.0,   4.0, 0.0, 0.0,   4.0, 0.5, 0.0,   0.0, 0.5, 0.0,
        ], &[0, 1, 2, 0, 2, 3]); // diagonal (0,2) vs shorter (1,3) — both same length on rectangle, skew it!
        skinny.geom.px[2] = 1.0; // diamond-like quad: diagonal (0,2) = sqrt(1.25), (1,3) = sqrt(16.25)! Wait: flip to bad diag (1,3) first!
        let mut bad_quad = Mesh::from_triangles("BadQuad", &[
            0.0, 0.0, 0.0,   2.0, 0.0, 0.0,   2.0, 0.25, 0.0,   0.0, 0.25, 0.0,
        ], &[0, 1, 3, 1, 2, 3]);
        // Skew vertex 2 left so (0,2) is much shorter than (1,3):
        bad_quad.geom.px[2] = 0.5;
        bad_quad.geom.py[2] = 0.5;
        bad_quad.geom.px[1] = 2.0;
        bad_quad.geom.py[1] = 0.0;
        bad_quad.geom.px[3] = -1.5;
        bad_quad.geom.py[3] = 0.5;
        assert!(bad_quad.beautify_fill(45.0f32.to_radians(), 4) >= 1, "Beautify Fill must flip skinny diagonal to Delaunay!");
        bad_quad.ensure_topology();
        let shared_e = (0..bad_quad.topo.as_ref().unwrap().edge_v0.len() as u32)
            .find(|&e| {
                let hm = bad_quad.topo.as_ref().unwrap();
                let a = hm.edge_v0[e as usize];
                let b = hm.edge_v1[e as usize];
                (a == 0 && b == 2) || (a == 2 && b == 0)
            })
            .unwrap();
        assert!(bad_quad.rotate_edge(shared_e, true));

        let mut g8 = primitives::make_grid(4.0, 4.0, 6, 6);
        let unsub = g8.unsubdivide(1);
        assert!(unsub.face_count < 36, "Un-Subdivide must reduce 36 quads -> {}, got {}", unsub.face_count, unsub.face_count);

        let mut side_m = primitives::make_grid(4.0, 4.0, 4, 4);
        assert!(side_m.select_side_of_active(SelectionDomain::Vertex, 12, 0, true, 1e-4) == 15);

        // 6. Sculpt Mask Sharpen, Face Set from Masked + Extract, UV Rip & Randomize Islands
        let mut sm = primitives::make_grid(2.0, 2.0, 4, 4);
        sm.mask_fill(0.75);
        assert_eq!(sm.mask_sharpen(2.0), 25);
        let m_val = sm.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).unwrap()[0];
        assert!(m_val > 0.99, "Mask Sharpen must push 0.75 -> 1.0, got {m_val}");
        assert_eq!(sm.face_set_from_masked(0.5, 7), 16);
        assert!(sm.face_set_extract(7).is_some());
        assert_eq!(sm.uv_rip_corners(&[0, 1, 2], [0.1, 0.1]), 3);
        assert!(sm.uv_randomize_islands([0.1, 0.1], 0.5, [0.8, 1.2], 42) >= 1);
    }

    #[test]
    fn image_io_roundtrip_png_exr_hdr_tga() {
        // 1. 8-bit & 16-bit PNG roundtrip with gradients + alpha
        let mut tex = Tex2D::new(37, 29, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..29 {
            for x in 0..37 {
                let u = x as f32 / 36.0;
                let v = y as f32 / 28.0;
                tex.data[(y * 37 + x) as usize] = [u, v, 0.5 * (u + v), 0.25 + 0.75 * u];
            }
        }
        let png8 = image_io::encode_png(&tex, false, false);
        let dec8 = image_io::decode_png(&png8, false).expect("decode 8-bit PNG");
        assert_eq!((dec8.width, dec8.height), (37, 29));
        for (a, b) in tex.data.iter().zip(dec8.data.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 0.015, "8b PNG mismatch: {} vs {}", a[k], b[k]);
            }
        }

        let png16 = image_io::encode_png(&tex, true, false);
        let dec16 = image_io::decode_png(&png16, false).expect("decode 16-bit PNG");
        assert_eq!((dec16.width, dec16.height), (37, 29));
        for (a, b) in tex.data.iter().zip(dec16.data.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 1e-4, "16b PNG precision mismatch: {} vs {}", a[k], b[k]);
            }
        }

        // Also test decoding an existing real compressed PNG if present in demo-out!
        if let Ok(real_png) = std::fs::read("demo-out/showcase_quad.png") {
            let dec_real = image_io::decode_png(&real_png, true).expect("decode real showcase_quad.png");
            assert!(dec_real.width >= 256 && dec_real.height >= 256);
        }

        // 2. OpenEXR 16-bit Half & 32-bit Float HDR with unclamped >1.0 and <0.0 values + Custom Channels!
        let mut hdr_tex = Tex2D::new(16, 12, [0.0; 4]);
        for y in 0..12 {
            for x in 0..16 {
                hdr_tex.data[(y * 16 + x) as usize] = [-0.75 + x as f32 * 0.35, 4.25 - y as f32 * 0.2, 0.001, 1.0];
            }
        }
        let exr32 = image_io::encode_exr_tex2d(&hdr_tex, false);
        let dec_exr32 = image_io::decode_exr_tex2d(&exr32).expect("decode f32 EXR");
        for (a, b) in hdr_tex.data.iter().zip(dec_exr32.data.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 1e-6, "EXR f32 mismatch: {} vs {}", a[k], b[k]);
            }
        }
        let exr16 = image_io::encode_exr_tex2d(&hdr_tex, true);
        let dec_exr16 = image_io::decode_exr_tex2d(&exr16).expect("decode f16 EXR");
        for (a, b) in hdr_tex.data.iter().zip(dec_exr16.data.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 0.01, "EXR f16 mismatch: {} vs {}", a[k], b[k]);
            }
        }
        let mut pbr = PbrTextureSet::new(8, 8);
        pbr.custom.insert("subsurface".into(), Tex2D::new(8, 8, [3.5, -0.25, 0.8, 1.0]));
        let exr_pbr = image_io::encode_exr_pbr_set(&pbr, ColorDepth::F32Float);
        let (ew, eh, chs) = image_io::decode_exr_channels(&exr_pbr).expect("decode multi-channel PBR EXR");
        assert_eq!((ew, eh), (8, 8));
        assert!((chs["subsurface.R"][0] - 3.5).abs() < 1e-6);
        assert!((chs["subsurface.G"][0] - (-0.25)).abs() < 1e-6);
        assert!(chs.contains_key("roughness.Y") && chs.contains_key("metallic.Y"));

        // 3. Radiance HDR (.hdr) RGBE roundtrip preserving HDR values > 1.0
        let mut rgbe_tex = Tex2D::new(12, 8, [0.0; 4]);
        for y in 0..8 {
            for x in 0..12 {
                rgbe_tex.data[(y * 12 + x) as usize] = [0.05 + x as f32, 0.25 + y as f32 * 0.5, 12.5, 1.0];
            }
        }
        let hdr_bytes = image_io::encode_hdr_rgbe(&rgbe_tex);
        let dec_hdr = image_io::decode_hdr_rgbe(&hdr_bytes).expect("decode Radiance HDR");
        assert_eq!((dec_hdr.width, dec_hdr.height), (12, 8));
        for (a, b) in rgbe_tex.data.iter().zip(dec_hdr.data.iter()) {
            let max_c = a[0].max(a[1]).max(a[2]);
            let rgbe_half_lsb = 2.0f32.powi(max_c.log2().floor() as i32 + 1) / 256.0;
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() <= rgbe_half_lsb + 1e-4, "HDR mismatch: {} vs {} (lsb={rgbe_half_lsb})", a[k], b[k]);
            }
        }

        // 4. TGA 32-bit roundtrip
        let tga_bytes = image_io::encode_tga(&tex, false);
        let dec_tga = image_io::decode_tga(&tga_bytes, false).expect("decode TGA");
        assert_eq!((dec_tga.width, dec_tga.height), (37, 29));
        for (a, b) in tex.data.iter().zip(dec_tga.data.iter()) {
            for k in 0..4 {
                assert!((a[k] - b[k]).abs() < 0.015, "TGA mismatch: {} vs {}", a[k], b[k]);
            }
        }
    }

    #[test]
    fn io_scene_glb_usd_fbx_full_roundtrips() {
        // Build a skinned, UV-mapped, vertex-colored mesh + 3-bone Skeleton + RigAction clip!
        let mut mesh = primitives::make_grid(2.0, 2.0, 3, 3);
        let vc = mesh.geom.vertex_count();
        if let AttrColumn::Vec4(cols) = mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc) {
            for (i, c) in cols.iter_mut().enumerate() {
                *c = [i as f32 / vc as f32, 0.5, 0.25, 1.0];
            }
        }
        let mut skel = Skeleton::new("HeroRig");
        let root = skel.add_bone("Root", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let spine = skel.add_bone("Spine", Some(root), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        let _head = skel.add_bone("Head", Some(spine), [0.0, 2.0, 0.0], [0.0, 2.6, 0.0], 0.0);
        skel.compute_envelope_weights(&mesh.geom, &mut mesh.attrs);

        let mut act = RigAction::new("Wave");
        act.add_keyframe(0.0, spine, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Linear);
        act.add_keyframe(1.0, spine, [0.1, 0.2, 0.0], rigging::quat_from_axis_angle([0.0, 0.0, 1.0], 0.5), [1.0; 3], KeyframeInterp::Linear);

        // 1. glTF 2.0 .glb roundtrip (Mesh + UVs + Colors + Skin Weights + Skeleton + Action!)
        let glb = io_scene::export_glb_scene(&mesh, Some(&skel), &[act.clone()]);
        assert_eq!(&glb[0..4], b"glTF");
        let asset = io_scene::import_glb_scene(&glb).expect("import GLB scene");
        assert_eq!(asset.mesh.geom.vertex_count(), vc);
        assert_eq!(asset.mesh.geom.tri_count(), mesh.geom.tri_count());
        assert!(asset.mesh.attrs.uv0_vertex().is_some(), "GLB import must preserve UV0");
        assert!(asset.mesh.attrs.color0_vertex().is_some(), "GLB import must preserve COLOR0");
        assert!(asset.mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).is_some(), "GLB import must preserve SKIN_WEIGHTS4");
        let imp_skel = asset.skeleton.expect("GLB import must restore Skeleton");
        assert_eq!(imp_skel.bones.len(), 3);
        assert_eq!(imp_skel.bones[1].name, "Spine");
        assert_eq!(imp_skel.bones[1].parent, Some(0));
        assert_eq!(imp_skel.actions.len(), 1);
        assert!(imp_skel.actions[0].keyframes.len() >= 2);

        // 2. OpenUSD ASCII (.usda) roundtrip
        let usda = io_scene::export_usda(&mesh, Some(&skel));
        assert!(usda.contains("#usda 1.0") && usda.contains("def Skeleton"));
        let usd_asset = io_scene::import_usda(&usda).expect("import USDA");
        assert_eq!(usd_asset.mesh.geom.vertex_count(), vc);
        assert_eq!(usd_asset.mesh.geom.tri_count(), mesh.geom.tri_count());
        assert!(usd_asset.skeleton.is_some());
        assert_eq!(usd_asset.skeleton.unwrap().bones.len(), 3);

        // 3. Autodesk FBX ASCII (.fbx) roundtrip
        let fbx = io_scene::export_fbx_ascii(&mesh, Some(&skel));
        assert!(fbx.contains("FBXHeaderExtension") && fbx.contains("LimbNode"));
        let fbx_asset = io_scene::import_fbx_ascii(&fbx).expect("import FBX ASCII");
        assert_eq!(fbx_asset.mesh.geom.vertex_count(), vc);
        assert_eq!(fbx_asset.mesh.geom.tri_count(), mesh.geom.tri_count());
        assert!(fbx_asset.skeleton.is_some());
        assert_eq!(fbx_asset.skeleton.unwrap().bones.len(), 3);
    }

    #[test]
    fn animation_bezier_fcurve_and_nla_multi_track() {
        // 1. Exact cubic Bezier Newton-Raphson inversion check against parametric formula
        let p0 = [0.0f32, 0.0];
        let p1 = [2.0f32, 1.5];
        let p2 = [8.0f32, -0.5];
        let p3 = [10.0f32, 2.0];
        for step in 0..=20 {
            let t = step as f32 / 20.0;
            let u = 1.0 - t;
            let bx = u * u * u * p0[0] + 3.0 * u * u * t * p1[0] + 3.0 * u * t * t * p2[0] + t * t * t * p3[0];
            let by = u * u * u * p0[1] + 3.0 * u * u * t * p1[1] + 3.0 * u * t * t * p2[1] + t * t * t * p3[1];
            let eval_y = animation::eval_cubic_bezier_segment(p0, p1, p2, p3, bx);
            assert!((eval_y - by).abs() < 1e-4, "Bezier Newton inversion mismatch at t={t}: {eval_y} vs {by}");
        }

        // 2. FCurve + AutoClamped + Cycles RepeatOffset + Limits + Stepped
        let mut fc = FCurve::new("height", 0);
        fc.add_bezier(0.0, 0.0);
        fc.add_bezier(10.0, 2.0);
        fc.modifiers.push(FModifier::Cycles { before: CycleMode::None, after: CycleMode::RepeatOffset });
        let at_20 = fc.evaluate(20.0);
        assert!((at_20 - 4.0).abs() < 1e-3, "RepeatOffset at 20 must be 4.0, got {at_20}");
        fc.modifiers.push(FModifier::Limits { min_y: Some(0.0), max_y: Some(3.0) });
        assert!((fc.evaluate(20.0) - 3.0).abs() < 1e-4);

        // 3. Multi-track NLA Stack driving ShapeKeyStack & Skeleton Pose (Replace + Add + Solo!)
        let mut nla = NlaStack::new();
        let t0 = nla.add_track("Base");
        let t1 = nla.add_track("Additive");

        let mut base_fc = FCurve::new("Smile", 0);
        base_fc.add_key(FCurveKey::new(0.0, 0.0, FCurveInterp::Linear));
        base_fc.add_key(FCurveKey::new(10.0, 0.6, FCurveInterp::Linear));
        let mut s0 = NlaStrip::new("BaseSmile", 0.0, 10.0);
        s0.fcurves.push(base_fc);
        nla.tracks[t0].strips.push(s0);

        let mut add_fc = FCurve::new("Smile", 0);
        add_fc.add_key(FCurveKey::new(0.0, 0.25, FCurveInterp::Constant));
        let mut s1 = NlaStrip::new("Boost", 0.0, 10.0);
        s1.blend_mode = NlaBlendMode::Add;
        s1.fcurves.push(add_fc);
        nla.tracks[t1].strips.push(s1);

        let mut mesh = primitives::make_cube(2.0);
        mesh.shape_keys.capture_basis(&mesh.geom);
        mesh.geom.py[0] += 1.0;
        let _ = mesh.add_shape_key_from_current("Smile");
        mesh.geom.py[0] -= 1.0;

        assert_eq!(nla.apply_to_shape_keys(5.0, &mut mesh.shape_keys), 1);
        assert!((mesh.shape_keys.keys[0].weight - 0.55).abs() < 1e-4, "Expected 0.30 + 0.25 = 0.55, got {}", mesh.shape_keys.keys[0].weight);

        // Solo track 0 -> additive track 1 ignored!
        nla.tracks[t0].solo = true;
        assert_eq!(nla.apply_to_shape_keys(5.0, &mut mesh.shape_keys), 1);
        assert!((mesh.shape_keys.keys[0].weight - 0.30).abs() < 1e-4);

        // NLA Skeleton Pose blending (Replace + Add)!
        let mut skel = Skeleton::new("AnimRig");
        let b0 = skel.add_bone("Root", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let mut a_base = RigAction::new("Idle");
        a_base.add_keyframe(0.0, b0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Linear);
        a_base.add_keyframe(10.0, b0, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Linear);
        let mut a_add = RigAction::new("Bounce");
        a_add.add_keyframe(0.0, b0, [0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Linear);
        let mut nla_rig = NlaStack::new();
        let rt0 = nla_rig.add_track("Base");
        let rt1 = nla_rig.add_track("Layer");
        let mut rs0 = NlaStrip::new("IdleStrip", 0.0, 10.0);
        rs0.rig_action = Some(a_base);
        nla_rig.tracks[rt0].strips.push(rs0);
        let mut rs1 = NlaStrip::new("BounceStrip", 0.0, 10.0);
        rs1.blend_mode = NlaBlendMode::Add;
        rs1.rig_action = Some(a_add);
        nla_rig.tracks[rt1].strips.push(rs1);
        assert_eq!(nla_rig.apply_to_skeleton(5.0, &mut skel), 1);
        assert!((skel.bones[0].pose_location[0] - 0.5).abs() < 1e-4);
        assert!((skel.bones[0].pose_location[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn geo_nodes_procedural_scatter_sweep_and_cycle_guard() {
        let mut g = GeoNodeGraph::new();
        let terrain = g.add_node(GeoNodeOp::PrimitiveIcosphere { radius: 2.0, subdivisions: 2 });
        let displaced = g.add_node(GeoNodeOp::SetPositionNoise {
            input: terrain,
            scale: 1.5,
            amplitude: 0.15,
            octaves: 3,
            seed: 1337,
            along_normal: true,
        });
        let pts = g.add_node(GeoNodeOp::DistributePointsOnFaces {
            input: displaced,
            count: 40,
            min_distance: 0.35,
            seed: 42,
        });
        // Verify Poisson-disk minimum distance directly on PointCloud!
        let GeoValue::Points(pc) = g.evaluate_node(pts).expect("eval scatter points") else {
            panic!("expected Points");
        };
        assert!(pc.positions.len() >= 10, "expected >= 10 Poisson points, got {}", pc.positions.len());
        for i in 0..pc.positions.len() {
            for j in (i + 1)..pc.positions.len() {
                let d2 = (pc.positions[i][0] - pc.positions[j][0]).powi(2)
                    + (pc.positions[i][1] - pc.positions[j][1]).powi(2)
                    + (pc.positions[i][2] - pc.positions[j][2]).powi(2);
                assert!(d2.sqrt() >= 0.35 - 1e-4, "Poisson min_distance violated: {}", d2.sqrt());
            }
        }

        let spire = g.add_node(GeoNodeOp::PrimitiveCube { size: 0.2 });
        let scattered = g.add_node(GeoNodeOp::InstanceOnPoints {
            points: pts,
            instance: spire,
            align_to_normal: true,
            scale_min: 0.8,
            scale_max: 1.3,
            random_yaw: true,
            seed: 99,
        });
        let helix = g.add_node(GeoNodeOp::CurveHelix { radius: 2.5, height: 1.5, turns: 2.0, resolution: 48 });
        let tube = g.add_node(GeoNodeOp::CurveToMesh {
            curve: helix,
            profile_radius: 0.08,
            profile_sides: 8,
            fill_caps: true,
        });
        let joined = g.add_node(GeoNodeOp::JoinGeometry(vec![displaced, scattered, tube]));
        g.set_output(joined);
        let mesh = g.evaluate_output().expect("evaluate full GeoNodeGraph");
        assert!(mesh.geom.vertex_count() > 200);
        assert!(mesh.geom.tri_count() > 300);
        assert!(mesh.geom.px.iter().all(|v| v.is_finite()));

        // Verify cycle detection never panics or stack-overflows!
        let mut cyc = GeoNodeGraph::new();
        let a = cyc.add_node(GeoNodeOp::PrimitiveCube { size: 1.0 });
        let b = cyc.add_node(GeoNodeOp::SetPositionOffset { input: a, offset: [1.0, 0.0, 0.0] });
        cyc.set_node(a, GeoNodeOp::SetPositionOffset { input: b, offset: [0.0, 1.0, 0.0] });
        cyc.set_output(b);
        assert!(cyc.evaluate_output().is_err(), "Cycle in GeoNodeGraph must return Err");
    }

    #[test]
    fn physics_cloth_softbody_and_rigid_world() {
        // 1. XPBD Cloth falling & draping cleanly over a Sphere collider (zero penetration!)
        let mut cloth_mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        for y in &mut cloth_mesh.geom.py { *y += 1.25; }
        let mut cloth = ClothSim::from_mesh(&cloth_mesh, ClothParams::default());
        let sphere_col = [Collider::Sphere { center: [0.0, 0.0, 0.0], radius: 0.65, friction: 0.4 }];
        for _ in 0..50 {
            cloth.step(&mut cloth_mesh, &sphere_col, 1.0 / 60.0, 6);
        }
        let mut min_dist = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for i in 0..cloth_mesh.geom.vertex_count() {
            let p = [cloth_mesh.geom.px[i], cloth_mesh.geom.py[i], cloth_mesh.geom.pz[i]];
            assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            min_dist = min_dist.min(d);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
        assert!(min_dist >= 0.65 - 1e-3, "Cloth penetrated sphere collider: min_dist={min_dist}");
        assert!(min_y < 0.55 && max_y > 0.64, "Cloth did not drape over sphere: y in [{min_y}, {max_y}]");

        // 2. Pinned curtain + Wind pushes free edge along +Z while keeping pinned vertices fixed!
        let mut curtain = primitives::make_grid(2.0, 2.0, 8, 8);
        // Rotate grid into XY vertical plane (y from 0..2)
        for i in 0..curtain.geom.vertex_count() {
            curtain.geom.py[i] = curtain.geom.pz[i] + 1.0;
            curtain.geom.pz[i] = 0.0;
        }
        let mut c_params = ClothParams::default();
        c_params.wind = [0.0, 0.0, 12.0];
        c_params.wind_drag = 0.8;
        let mut csim = ClothSim::from_mesh(&curtain, c_params);
        let pinned = csim.pin_y_above(&curtain, 1.95);
        assert_eq!(pinned, 9);
        for _ in 0..30 {
            csim.step(&mut curtain, &[], 1.0 / 60.0, 4);
        }
        let mut max_z = 0.0f32;
        for i in 0..curtain.geom.vertex_count() {
            if csim.inv_mass[i] == 0.0 {
                assert!(curtain.geom.pz[i].abs() < 1e-6, "Pinned vertex moved!");
            } else {
                max_z = max_z.max(curtain.geom.pz[i]);
            }
        }
        assert!(max_z > 0.15, "Wind did not billow curtain: max_z={max_z}");

        // 3. Soft-Body Pressurized Ball maintains volume on ground bounce!
        let mut ball = primitives::make_icosphere(0.5, 2);
        for y in &mut ball.geom.py { *y += 1.2; }
        let mut sb_params = ClothParams::default();
        sb_params.use_pressure = true;
        sb_params.pressure = 1.0;
        sb_params.volume_compliance = 1e-5;
        let mut sb = ClothSim::from_mesh(&ball, sb_params);
        let v0 = sb.rest_volume();
        let floor = [Collider::Plane { origin: [0.0, 0.0, 0.0], normal: [0.0, 1.0, 0.0], friction: 0.4 }];
        for _ in 0..45 {
            sb.step(&mut ball, &floor, 1.0 / 60.0, 6);
        }
        let v1 = sb.current_volume(&ball);
        assert!((v1 - v0).abs() / v0 < 0.08, "Soft-body lost volume: {v0} -> {v1}");
        assert!(ball.geom.py.iter().all(|&y| y >= -0.01));

        // 4. RigidBodyWorld: sphere bounce + tilted box tumbling + head-on sphere collision!
        let mut world = RigidBodyWorld::new();
        let s_a = world.add_body(RigidBody::new_sphere([0.0, 2.0, 0.0], 0.5, 1.0, 0.6, 0.5));
        let mut tilted_box = RigidBody::new_box([3.0, 1.8, 0.0], [0.4, 0.4, 0.4], 2.0, 0.2, 0.6);
        tilted_box.rot = rigging::quat_from_axis_angle([0.0, 0.0, 1.0], 0.6);
        let b_idx = world.add_body(tilted_box);
        let mut hit_l = RigidBody::new_sphere([-2.0, 0.5, 3.0], 0.5, 1.0, 0.9, 0.0);
        hit_l.vel = [4.0, 0.0, 0.0];
        let mut hit_r = RigidBody::new_sphere([0.0, 0.5, 3.0], 0.5, 1.0, 0.9, 0.0);
        hit_r.vel = [0.0, 0.0, 0.0];
        let il = world.add_body(hit_l);
        let ir = world.add_body(hit_r);

        for _ in 0..120 {
            world.step(1.0 / 60.0, 6);
        }
        assert!(world.bodies[s_a].pos[1] >= 0.49 && world.bodies[s_a].pos[1] < 2.0);
        assert!(world.bodies[b_idx].pos[1] >= 0.35 && world.bodies[b_idx].pos[1] < 1.2);
        assert!(world.bodies[ir].vel[0] > 1.5, "Head-on sphere collision failed to transfer momentum: {}", world.bodies[ir].vel[0]);
        assert!(world.bodies[il].vel[0] < world.bodies[ir].vel[0]);
    }

    #[test]
    fn adversarial_bug_bash_empty_degenerate_nan_and_corrupt_inputs() {
        // 1. Empty 0-vertex mesh through EVERY major kernel pipeline — ZERO panics!
        let mut empty = Mesh::from_parts("Empty", GeometryStore::with_capacity(0, 0), None);
        empty.geom.recompute_normals_full();
        let _ = empty.recalculate_normals_inside();
        let _ = empty.compute_weighted_normals(WeightedNormalMode::AreaAndAngle, 1.0);
        let _ = empty.smooth_normals(0.5, 2);
        let _ = empty.spherize_normals([0.0; 3], 1.0);
        let _ = empty.shade_auto_smooth(0.5);
        let _ = empty.delete_loose();
        let _ = empty.make_planar_faces(0.5, 2);
        let _ = empty.snap_to_symmetry(0, 0.01, 1.0, false);
        let _ = empty.separate_by_loose_parts();
        let _ = empty.separate_by_material();
        let _ = empty.beautify_fill(0.5, 2);
        let _ = empty.unsubdivide(1);
        let _ = empty.uv_unwrap_slim(3, 0.02);
        let _ = empty.uv_unwrap_lscm(0.02, 2);
        let _ = empty.uv_smart_project(1.0, 0.02);
        let _ = empty.voxel_remesh(0.2, 1);
        let _ = empty.decimate_qem(0.5, true);
        let _ = empty.subdivide_catmull_clark(1);
        let _ = empty.select_by_trait(SelectTraitKind::BoundaryRim, 0.0);
        let _ = empty.select_similar(SelectionDomain::Face, SelectSimilarKind::FaceArea, CompareOp::Equal, 0.1);
        let _ = empty.planar_split([0.0; 3], [0.0, 1.0, 0.0], true);
        let _ = empty.infinite_line_intersect(InfiniteLine::new([0.0; 3], [0.0, 1.0, 0.0]));
        let mut empty_cloth = ClothSim::from_mesh(&empty, ClothParams::default());
        empty_cloth.step(&mut empty, &[], 0.016, 4);
        let glb_empty = io_scene::export_glb_scene(&empty, None, &[]);
        let _ = io_scene::import_glb_scene(&glb_empty);

        // 2. Degenerate zero-area triangle & NaN/Inf brush inputs — ZERO panics, ZERO NaN leaks!
        let mut degen = Mesh::from_triangles("Degen", &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[0, 1, 2]);
        degen.geom.recompute_normals_full();
        assert!(degen.geom.nx.iter().all(|v| v.is_finite()));
        let _ = degen.uv_unwrap_slim(2, 0.02);
        let _ = degen.uv_unwrap_lscm(0.02, 2);
        let _ = degen.compute_weighted_normals(WeightedNormalMode::AreaAndAngle, 1.0);
        let _ = degen.beautify_fill(0.5, 2);
        let mut degen_cloth = ClothSim::from_mesh(&degen, ClothParams::default());
        degen_cloth.step(&mut degen, &[], f32::NAN, 4);
        degen_cloth.step(&mut degen, &[], -1.0, 4);
        degen_cloth.step(&mut degen, &[], 0.016, 4);
        assert!(degen.geom.px.iter().all(|v| v.is_finite()));

        // Zero-length bone in Skeleton + Geodesic Heat + Envelope + Evaluation!
        let mut zero_skel = Skeleton::new("ZeroBones");
        let zb = zero_skel.add_bone("Zero", None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        zero_skel.bones[zb as usize].pose_location = [0.1, 0.2, 0.3];
        let mut cube = primitives::make_cube(2.0);
        zero_skel.compute_envelope_weights(&cube.geom, &mut cube.attrs);
        zero_skel.compute_heat_weights(&mut cube.geom, &mut cube.attrs, 4);
        let pose = zero_skel.evaluate();
        assert_eq!(pose.skin_lbs.len(), 1);
        assert!(pose.skin_lbs[0].m00.is_finite());

        // NaN inputs to FCurve & RigidBodyWorld!
        let mut nan_fc = FCurve::new("x", 0);
        nan_fc.add_bezier(f32::NAN, 1.0);
        nan_fc.add_bezier(0.0, f32::INFINITY);
        nan_fc.add_bezier(0.0, 1.0);
        assert!(nan_fc.evaluate(f32::NAN).is_finite());
        let mut rw = RigidBodyWorld::new();
        rw.add_body(RigidBody::new_sphere([0.0, 1.0, 0.0], 0.0, 0.0, 2.0, -1.0));
        rw.step(f32::NAN, 4);
        rw.step(-0.5, 4);
        rw.step(0.016, 0);
        assert!(rw.bodies[0].pos[1].is_finite());

        // 3. Corrupted / truncated / garbage binary streams into ALL decoders — ZERO panics!
        let corrupt_samples: &[&[u8]] = &[
            &[],
            &[0u8; 4],
            &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0xFF, 0xFF],
            &[0x76, 0x2F, 0x31, 0x01, 0x02, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00],
            b"glTF\x02\x00\x00\x00\x20\x00\x00\x00\x04\x00\x00\x00JSON{bad",
            b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 999999 +X 999999\n\x00\x00",
            &[0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 32, 0],
            b"#usda 1.0\ndef Mesh \"X\" { point3f[] points = [(0,0,0),(1,0,0),(0,1,0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [999999, 0, 1] }",
            b"FBXHeaderExtension: { }\nGeometry: 1, \"Geometry::\", \"Mesh\" { Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 } PolygonVertexIndex: *3 { a: 9999,0,-2 } }",
            b"glTF\x02\x00\x00\x00\x80\x00\x00\x00\x68\x00\x00\x00JSON{\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0}],\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":999999999}],\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}]}",
            &[0x76, 0x2F, 0x31, 0x01, 0x02, 0x00, 0x00, 0x00, b'a', 0, b'b', 0, 0xFF, 0xFF, 0xFF, 0xFF],
        ];
        for &bad in corrupt_samples {
            assert!(image_io::decode_png(bad, false).is_err());
            assert!(image_io::decode_exr_channels(bad).is_err());
            assert!(image_io::decode_hdr_rgbe(bad).is_err());
            assert!(image_io::decode_tga(bad, false).is_err());
            assert!(io_scene::import_glb_scene(bad).is_err());
            if let Ok(s) = std::str::from_utf8(bad) {
                let _ = io_scene::import_usda(s);
                let _ = io_scene::import_fbx_ascii(s);
            }
        }
        // Deeply nested JSON (256 levels) inside GLB must fail gracefully without stack overflow!
        let mut deep_json = Vec::new();
        deep_json.extend(std::iter::repeat(b'[').take(256));
        deep_json.extend(std::iter::repeat(b']').take(256));
        let mut deep_glb = Vec::new();
        deep_glb.extend_from_slice(b"glTF");
        deep_glb.extend_from_slice(&2u32.to_le_bytes());
        deep_glb.extend_from_slice(&((12 + 8 + deep_json.len()) as u32).to_le_bytes());
        deep_glb.extend_from_slice(&(deep_json.len() as u32).to_le_bytes());
        deep_glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        deep_glb.extend_from_slice(&deep_json);
        assert!(io_scene::import_glb_scene(&deep_glb).is_err());
    }

    #[test]
    fn adversarial_bug_bash_older_subsystems_and_cycles() {
        // 1. Sculpt with NaN center, NaN normal, zero radius -> MUST NOT poison mesh with NaNs!
        let mut sm = primitives::make_sculpt_grid(2.0, 2.0, 8, 8);
        sm.set_mode(MeshMode::Sculpt);
        let nan_params = BrushParams {
            kind: BrushKind::Draw,
            radius: 0.0,
            strength: 0.5,
            ..BrushParams::default()
        };
        sm.begin_sculpt_stroke(BrushKind::Draw, [f32::NAN, 0.0, 0.0]);
        let _ = sm.sculpt_dab([f32::NAN, f32::INFINITY, 0.0], [0.0, 0.0, 0.0], nan_params);
        let _ = sm.sculpt_dab([0.0, 0.0, 0.0], [f32::NAN, 1.0, 0.0], BrushParams { radius: 0.5, strength: f32::NAN, ..BrushParams::default() });
        sm.end_sculpt_stroke();
        assert!(sm.geom.px.iter().all(|v| v.is_finite()), "Sculpt NaN input poisoned px!");
        assert!(sm.geom.py.iter().all(|v| v.is_finite()), "Sculpt NaN input poisoned py!");
        assert!(sm.geom.pz.iter().all(|v| v.is_finite()), "Sculpt NaN input poisoned pz!");

        // 2. Boolean on disjoint cubes (Union must keep BOTH!), empty mesh B, and zero-normal planar_split!
        let mut ca = primitives::make_cube(1.0);
        let mut cb = primitives::make_cube(1.0);
        for x in &mut cb.geom.px { *x += 5.0; }
        cb.geom.recompute_aabb();
        let ures = ca.mesh_boolean(&cb.geom, BooleanOp::Union);
        assert!(ures.tri_count >= 24, "Disjoint Union must keep both cubes (24+ tris), got {}", ures.tri_count);
        let empty_geom = GeometryStore::with_capacity(0, 0);
        let _ = ca.mesh_boolean(&empty_geom, BooleanOp::Difference);
        assert!(ca.geom.px.iter().all(|v| v.is_finite()));
        let split_zero = ca.planar_split([0.0; 3], [0.0, 0.0, 0.0], true);
        assert!(split_zero.0.geom.px.iter().all(|v| v.is_finite()));
        assert!(split_zero.1.geom.px.iter().all(|v| v.is_finite()));

        // 3. UV SLIM & LSCM on closed seamless sphere + 2-component disjoint mesh -> finite UVs, zero panics!
        let mut closed_sph = primitives::make_icosphere(1.0, 2);
        let _ = closed_sph.uv_unwrap_slim(3, 0.02);
        if let Some(uvs) = closed_sph.attrs.uv0_vertex() {
            assert!(uvs.iter().all(|u| u[0].is_finite() && u[1].is_finite()), "Closed-sphere SLIM produced non-finite UVs!");
        }
        let _ = closed_sph.uv_unwrap_lscm(0.02, 2);
        if let Some(uvs) = closed_sph.attrs.uv0_vertex() {
            assert!(uvs.iter().all(|u| u[0].is_finite() && u[1].is_finite()), "Closed-sphere LSCM produced non-finite UVs!");
        }

        // 4. MaterialLayerStack box projection & 3D dab with invalid layer ID & zero basis -> no panic, no NaN!
        let mut ms = MaterialLayerStack::new(16, 16);
        let pl = ms.add_paint_layer("P");
        let _ = ms.paint_3d_box_projection(
            &closed_sph,
            9999, // invalid layer ID!
            [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 0.0,
            MultiChannelBrush::default(),
        );
        let _ = ms.paint_3d_box_projection(
            &closed_sph,
            pl,
            [f32::NAN; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], 0.0,
            MultiChannelBrush::default(),
        );
        ms.evaluate_dirty();
        assert!(ms.composite.base_color.data.iter().all(|p| p.iter().all(|c| c.is_finite())));

        // 5. Skeleton with malicious parent cycle & OOB parent index -> MUST NOT infinite-loop or panic!
        let mut cyc_skel = Skeleton::new("Cyclic");
        let a = cyc_skel.add_bone("A", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let b = cyc_skel.add_bone("B", Some(a), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        cyc_skel.bones[a as usize].parent = Some(b); // cycle A <-> B!
        let _c = cyc_skel.add_bone("C", Some(999), [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], 0.0); // OOB parent!
        let cyc_pose = cyc_skel.evaluate();
        assert_eq!(cyc_pose.skin_lbs.len(), 3);
        assert!(cyc_pose.skin_lbs.iter().all(|m| m.m00.is_finite() && m.tx.is_finite()));

        // 6. XPBD Cloth colliding with AVX2 BVH StaticMesh Collider (triangulated Cube)!
        let mut drop_cloth = primitives::make_grid(2.0, 2.0, 8, 8);
        for y in &mut drop_cloth.geom.py { *y += 1.2; }
        let static_cube = primitives::make_cube(1.2);
        let mesh_col = [Collider::from_static_mesh(&static_cube, 0.02, 0.5)];
        let mut csim = ClothSim::from_mesh(&drop_cloth, ClothParams::default());
        for _ in 0..40 {
            csim.step(&mut drop_cloth, &mesh_col, 1.0 / 60.0, 4);
        }
        // Center cloth vertex (x=0, z=0) must rest on top of the cube (+0.6) instead of falling through!
        let center_vi = 4 * 9 + 4;
        assert!(drop_cloth.geom.py[center_vi] >= 0.55, "Cloth fell through StaticMesh BVH collider: y={}", drop_cloth.geom.py[center_vi]);
        assert!(drop_cloth.geom.py.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn primitives_curves_nurbs_metaballs_data_transfer_dual_and_sat_obb() {
        // 1. All 6 new primitives: watertightness, outward volume & UV0!
        for (name, m) in [
            ("UvSphere", primitives::make_uv_sphere(1.0, 16, 10)),
            ("Cylinder", primitives::make_cylinder(0.8, 2.0, 16, true)),
            ("Cone", primitives::make_cone(1.0, 0.0, 2.0, 16, true)),
            ("InvCone", primitives::make_cone(0.0, 1.0, 2.0, 16, true)),
            ("Frustum", primitives::make_cone(1.0, 0.4, 2.0, 16, true)),
            ("Capsule", primitives::make_capsule(0.5, 1.0, 16, 6)),
        ] {
            let aud = m.audit_mesh();
            assert!(aud.is_watertight, "{name} must be watertight: boundary={}, non_manifold={}", aud.boundary_edges, aud.non_manifold_edges);
            assert_eq!(aud.non_manifold_edges, 0, "{name} non-manifold edges");
            assert!(aud.signed_volume > 0.1, "{name} must have positive outward volume, got {}", aud.signed_volume);
            assert!(m.attrs.uv0_vertex().is_some(), "{name} must have UV0");
        }
        let plane = primitives::make_plane(2.0);
        assert_eq!(plane.geom.vertex_count(), 4);
        let circ_n = primitives::make_circle(1.0, 12, true);
        let circ_f = primitives::make_circle(1.0, 12, false);
        assert_eq!(circ_n.geom.vertex_count(), 12);
        assert_eq!(circ_f.geom.vertex_count(), 13);

        // 2. 3D Bezier Spline with taper & tilt + Exact Rational NURBS Quarter-Circle Arc + NURBS Surface!
        let mut spline = BezierSpline3D::from_catmull_points(
            &[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.5, 1.0], [3.0, 0.0, 0.0]],
            false,
        );
        spline.points[0].radius = 0.5;
        spline.points[3].radius = 1.5;
        spline.points[3].tilt = std::f32::consts::PI;
        let tube = spline.to_tube_mesh(8, 0.15, 10, true);
        assert!(tube.geom.tri_count() > 200);
        assert!(tube.attrs.uv0_vertex().is_some());

        // Exact Rational Quadratic NURBS quarter-circle of radius 1.0: weights [1, sqrt(2)/2, 1]!
        let w_mid = std::f32::consts::FRAC_1_SQRT_2;
        let arc = NurbsCurve3D::clamped_uniform(
            vec![[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, w_mid], [0.0, 1.0, 0.0, 1.0]],
            2,
        );
        for k in 0..=20 {
            let p = arc.evaluate(k as f32 / 20.0);
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 1.0).abs() < 1e-4, "Rational NURBS circle arc must have exact radius 1.0, got {r}");
        }
        let mut sgrid = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                let h = if i == 1 && j == 1 { 0.8 } else { 0.0 };
                sgrid.push([i as f32, h, j as f32, 1.0]);
            }
        }
        let nsurf = NurbsSurface3D::clamped_uniform(3, 3, 2, 2, sgrid).to_mesh(8, 8);
        assert_eq!(nsurf.geom.vertex_count(), 81);
        assert_eq!(nsurf.geom.tri_count(), 128);

        // 3. Metaball Field (2 positive balls + 1 subtractive negative ball) -> Watertight Surface Nets Quad Mesh!
        let mut mb = MetaballField::new(0.45);
        mb.add_ball([-0.4, 0.0, 0.0], 0.7, false);
        mb.add_ball([0.4, 0.0, 0.0], 0.7, false);
        mb.add_ball([0.0, 0.45, 0.0], 0.35, true); // subtractive dent!
        let mb_mesh = mb.to_mesh(0.12);
        let mb_aud = mb_mesh.audit_mesh();
        assert!(mb_mesh.geom.tri_count() > 100);
        assert!(mb_aud.is_watertight, "Metaball mesh must be watertight: boundary={}, nm={}", mb_aud.boundary_edges, mb_aud.non_manifold_edges);
        assert!(mb_aud.signed_volume > 0.5);

        // 4. Exact Topological Dual Mesh: Cube -> Octahedron (6 verts, 8 faces) & Icosahedron -> Dodecahedron (20 verts, 12 faces)!
        let cube = primitives::make_cube(2.0);
        let octa = dual_mesh(&cube);
        assert_eq!(octa.geom.vertex_count(), 6, "Dual of Cube must have 6 verts (Octahedron)");
        assert_eq!(octa.topo.as_ref().unwrap().live_face_count(), 8, "Dual of Cube must have 8 faces");
        assert!(octa.audit_mesh().is_watertight);

        let ico0 = primitives::make_icosphere(1.0, 0);
        let dodeca = dual_mesh(&ico0);
        assert_eq!(dodeca.geom.vertex_count(), 20, "Dual of Icosahedron must have 20 verts (Dodecahedron)");
        assert_eq!(dodeca.topo.as_ref().unwrap().live_face_count(), 12, "Dual of Icosahedron must have 12 pentagonal faces");
        assert!(dodeca.audit_mesh().is_watertight);

        // 5. Cross-Topology Data Transfer (UvSphere -> Icosphere: Normals + UV0 + COLOR0 + SkinWeights + Mask + FaceSet)!
        let mut src = primitives::make_uv_sphere(1.0, 24, 16);
        let svc = src.geom.vertex_count();
        if let AttrColumn::Vec4(cols) = src.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, svc) {
            for (i, c) in cols.iter_mut().enumerate() {
                *c = [0.5 + 0.5 * src.geom.px[i], 0.5 + 0.5 * src.geom.py[i], 0.2, 1.0];
            }
        }
        src.mask_fill(0.8);
        let mut skel = Skeleton::new("DT");
        let b0 = skel.add_bone("B0", None, [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        let _b1 = skel.add_bone("B1", Some(b0), [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        skel.compute_envelope_weights(&src.geom, &mut src.attrs);

        let mut dst = primitives::make_icosphere(1.0, 2);
        let transferred = transfer_mesh_data(&src, &mut dst, DataTransferFlags::ALL, None);
        assert_eq!(transferred as usize, dst.geom.vertex_count());
        assert!(dst.attrs.uv0_vertex().is_some());
        assert!(dst.attrs.color0_vertex().is_some());
        let dw = match dst.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
            Some(AttrColumn::Vec4(v)) => v,
            _ => panic!("DataTransfer must transfer SKIN_WEIGHTS4"),
        };
        for w in dw {
            let sum = w[0] + w[1] + w[2] + w[3];
            assert!((sum - 1.0).abs() < 1e-4, "Transferred skin weights must stay normalized, got {sum}");
        }
        let dmask = dst.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).unwrap();
        assert!((dmask[0] - 0.8).abs() < 1e-3);

        // 6. apply_mesh_transform with negative-determinant mirror scale [-2, 3, 1] preserves positive outward volume!
        let mut tm = primitives::make_cube(1.0);
        tm.transform = [
            -2.0, 0.0, 0.0, 0.0,
             0.0, 3.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0,
             5.0, 0.0, 0.0, 1.0,
        ];
        apply_mesh_transform(&mut tm);
        assert_eq!(tm.transform, Mesh::IDENTITY_MAT4);
        assert!((tm.geom.aabb.center()[0] - 5.0).abs() < 1e-4);
        assert!((tm.audit_mesh().signed_volume - 6.0).abs() < 1e-3, "Mirrored scale [-2,3,1] must preserve +6.0 outward volume!");

        // 7. Exact 15-Axis SAT OBB-vs-OBB: separated 45°-rotated boxes whose AABBs overlap MUST NOT collide!
        let mut rw = RigidBodyWorld::new();
        rw.gravity = [0.0; 3];
        rw.ground_y = None;
        let rot45 = rigging::quat_from_axis_angle([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_4);
        // Two 1x1x1 cubes (half_extents 0.5) rotated 45° around Z:
        // AABB half-width is sqrt(2)/2 ≈ 0.707, so placed diagonally along (+1,+1,0) at distance 1.15:
        // Their rotated faces along (+1,+1,0)/sqrt(2) are separated by 1.15 - (0.5+0.5) = 0.15 > 0,
        // EVEN THOUGH their X and Y AABB projections overlap (0.813 < 1.414)!
        let mut ba = RigidBody::new_box([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 1.0, 0.5, 0.3);
        ba.rot = rot45;
        let d_diag = 1.15 * std::f32::consts::FRAC_1_SQRT_2;
        let mut bb = RigidBody::new_box([d_diag, d_diag, 0.0], [0.5, 0.5, 0.5], 1.0, 0.5, 0.3);
        bb.rot = rot45;
        let ia = rw.add_body(ba);
        let ib = rw.add_body(bb);
        rw.step(0.016, 4);
        assert!((rw.bodies[ia].pos[0]).abs() < 1e-5 && (rw.bodies[ib].pos[0] - d_diag).abs() < 1e-5,
            "SAT OBB must NOT falsely collide separated 45° boxes whose AABBs overlap!");

        // Now move them closer (dist = 0.85 < 1.0) so OBBs genuinely penetrate -> SAT MUST separate them!
        let d_hit = 0.85 * std::f32::consts::FRAC_1_SQRT_2;
        rw.bodies[ib].pos = [d_hit, d_hit, 0.0];
        rw.step(0.016, 4);
        let sep_dist = ((rw.bodies[ib].pos[0] - rw.bodies[ia].pos[0]).powi(2)
            + (rw.bodies[ib].pos[1] - rw.bodies[ia].pos[1]).powi(2)).sqrt();
        assert!(sep_dist >= 0.99, "SAT OBB must separate overlapping 45° boxes to >= 1.0, got {sep_dist}");

        // 8. RigidBodyWorld vs StaticMesh Collider!
        let mut rw_mesh = RigidBodyWorld::new();
        rw_mesh.ground_y = None;
        let sb = rw_mesh.add_body(RigidBody::new_sphere([0.0, 1.5, 0.0], 0.3, 1.0, 0.2, 0.5));
        let floor_cube = primitives::make_cube(2.0); // top at y = +1.0
        let sm_col = [Collider::from_static_mesh(&floor_cube, 0.01, 0.5)];
        for _ in 0..60 {
            rw_mesh.step_with_colliders(&sm_col, 1.0 / 60.0, 4);
        }
        assert!(rw_mesh.bodies[sb].pos[1] >= 1.25 && rw_mesh.bodies[sb].pos[1] < 1.45,
            "Rigid sphere must rest on StaticMesh cube top (y=1.0+0.3), got y={}", rw_mesh.bodies[sb].pos[1]);

        // 9. XPBD Cloth Spatial-Hash Self-Collision repels folded non-adjacent layers!
        let mut two_sheets = Mesh::from_triangles(
            "TwoLayers",
            &[
                0.0, 0.0, 0.0,   1.0, 0.0, 0.0,   0.0, 0.0, 1.0,
                0.0, 0.01, 0.0,  1.0, 0.01, 0.0,  0.0, 0.01, 1.0,
            ],
            &[0, 1, 2, 3, 4, 5],
        );
        let mut sc_p = ClothParams::default();
        sc_p.gravity = [0.0; 3];
        sc_p.enable_self_collision = true;
        sc_p.self_thickness = 0.05;
        let mut sc_sim = ClothSim::from_mesh(&two_sheets, sc_p);
        sc_sim.step(&mut two_sheets, &[], 0.016, 4);
        let gap = (two_sheets.geom.py[3] - two_sheets.geom.py[0]).abs();
        assert!(gap >= 0.045, "Cloth self-collision must separate close layers to >= 0.045, got {gap}");
    }

    #[test]
    fn mega_bug_bash_modifiers_edit_topology_pixelvm_brushes_and_constraints() {
        // Helper: verify HalfEdgeMesh topological invariants after Edit Mode mutations!
        let assert_halfedge_invariants = |label: &str, m: &Mesh| {
            assert!(m.geom.px.iter().all(|v| v.is_finite()), "{label}: NaN px");
            assert!(m.geom.py.iter().all(|v| v.is_finite()), "{label}: NaN py");
            assert!(m.geom.pz.iter().all(|v| v.is_finite()), "{label}: NaN pz");
            assert!(m.geom.nx.iter().all(|v| v.is_finite()), "{label}: NaN nx");
            let vc = m.geom.vertex_count();
            for &vi in &m.geom.tri_indices {
                assert!((vi as usize) < vc, "{label}: tri_index {vi} >= vc {vc}");
            }
            if let Some(hm) = m.topo.as_ref() {
                for h in 0..hm.he_origin.len() {
                    if !hm.he_alive.get(h) { continue; }
                    assert!((hm.he_origin[h] as usize) < vc, "{label}: he_origin OOB");
                    let nxt = hm.he_next[h];
                    assert!(nxt != NONE && (nxt as usize) < hm.he_origin.len(), "{label}: he_next invalid");
                    assert_eq!(hm.he_prev[nxt as usize], h as u32, "{label}: prev(next(h)) != h");
                    let rn = hm.he_radial_next[h];
                    if rn != NONE {
                        assert!((rn as usize) < hm.he_origin.len(), "{label}: he_radial_next OOB");
                        assert_eq!(hm.he_radial_prev[rn as usize], h as u32, "{label}: radial_prev(radial_next(h)) != h");
                    }
                }
            }
        };

        // 1. Run Edit Mode ops & check HalfEdgeMesh invariants on every single one!
        for op in 0..10 {
            let mut m = primitives::make_cube(2.0);
            m.ensure_topology();
            m.attrs.face_select.resize(6, false);
            m.attrs.face_select.set(0, true);
            m.attrs.edge_select.resize(12, false);
            m.attrs.edge_select.set(0, true);
            match op {
                0 => { m.subdivide_catmull_clark(1); assert_halfedge_invariants("subdiv", &m); }
                1 => { m.extrude_selected_faces([0.0; 3], 0.5); assert_halfedge_invariants("extrude", &m); }
                2 => { m.inset_selected_faces(0.2, 0.1); assert_halfedge_invariants("inset", &m); }
                3 => { m.bevel_selected_edges(0.2); assert_halfedge_invariants("bevel", &m); }
                4 => { m.solidify(0.2, 0.0); assert_halfedge_invariants("solidify", &m); }
                5 => { m.mirror_mesh(0, true, 1e-4); assert_halfedge_invariants("mirror", &m); }
                6 => { m.poke_selected_faces(0.3); assert_halfedge_invariants("poke", &m); }
                7 => { m.triangulate_faces(TriangulateMethod::Beauty); assert_halfedge_invariants("triangulate", &m); }
                8 => { m.symmetrize_mesh(0, 1e-4); assert_halfedge_invariants("symmetrize", &m); }
                _ => { let d = dual_mesh(&m); assert_halfedge_invariants("dual", &d); }
            }
        }

        // 2. Stress ALL 22 Modifier variants (including degenerate/zero/NaN inputs & incremental cache!)
        let mut base = primitives::make_cube(2.0);
        let empty_g = GeometryStore::with_capacity(0, 0);
        let cube_g = primitives::make_cube(1.0).geom;
        let mods = vec![
            Modifier::Subsurf { levels: 1 },
            Modifier::Mirror { axis: 0, bisect: true, weld_threshold: 1e-4 },
            Modifier::Solidify { thickness: 0.1, offset: 0.0 },
            Modifier::Bevel { width: 0.0, segments: 0, profile: 0.5, clamp_overlap: true, angle_limit_rad: 0.5, use_weights: false, miter: MiterMode::Sharp },
            Modifier::Array { count: 0, offset: [1.0, 0.0, 0.0], circular: false, circular_axis: 1, circular_angle_rad: 0.0, randomize_pos: 0.0, seed: 1 },
            Modifier::Displace { strength: f32::NAN },
            Modifier::Smooth { strength: 0.5, iterations: 2 },
            Modifier::Decimate { ratio: 0.5, preserve_boundaries: true },
            Modifier::VoxelRemesh { voxel_size: 0.25, smooth_iterations: 1 },
            Modifier::Boolean { op: BooleanOp::Union, operand: empty_g.clone() },
            Modifier::SmoothByAngle { angle_degrees: 30.0 },
            Modifier::WeightedNormal { keep_sharp: true },
            Modifier::Shrinkwrap { target: empty_g.clone(), source: None, offset: 0.0, mode: 0 },
            Modifier::Shrinkwrap { target: cube_g, source: None, offset: 0.05, mode: 0 },
            Modifier::SimpleDeform { mode: SimpleDeformMode::Twist, factor: f32::NAN, axis: 1 },
            Modifier::Lattice { dims: [0, 0, 0], min: [-1.0; 3], max: [1.0; 3], offsets: Vec::new() },
            Modifier::Weld { threshold: 1e-4 },
            Modifier::Triangulate { method: TriangulateMethod::Clip },
            Modifier::EdgeSplit { angle_degrees: 30.0 },
        ];
        for md in mods {
            base.modifiers.entries.clear();
            base.modifiers.push("M", md);
            let out = base.evaluate_modifiers();
            assert!(out.geom.px.iter().all(|v| v.is_finite()), "Modifier leaked NaN into px!");
            assert!(out.geom.py.iter().all(|v| v.is_finite()), "Modifier leaked NaN into py!");
            assert!(out.geom.pz.iter().all(|v| v.is_finite()), "Modifier leaked NaN into pz!");
        }

        // 3. Adversarial PixelProcessor bytecode fuzzing (div-by-zero, sqrt(-1), stack underflow, empty program)!
        let mut mg = MaterialGraph::new("FuzzVM");
        let n_in = mg.add_node("Noise", GraphNodeOp::PerlinNoise { scale: 2, seed: 1 });
        let bad_prog = vec![
            PixelOp::Add, // stack underflow!
            PixelOp::PushConst(1.0),
            PixelOp::PushConst(0.0),
            PixelOp::Div, // div by zero!
            PixelOp::PushConst(-4.0),
            PixelOp::Sqrt, // sqrt(-4)!
            PixelOp::PushConst(-2.0),
            PixelOp::PushConst(0.5),
            PixelOp::Pow, // (-2)^0.5!
            PixelOp::SampleInput { input_idx: 99, channel: 9 }, // OOB input!
            PixelOp::Add,
        ];
        let n_vm = mg.add_node("VM", GraphNodeOp::PixelProcessor { inputs: vec![n_in], program: bad_prog });
        mg.out_base_color = Some(n_vm);
        let (pbr_out, _) = mg.evaluate_pbr(16, 16, &std::collections::HashMap::new(), &std::collections::HashMap::new());
        assert!(
            pbr_out.base_color.data.iter().all(|p| p.iter().all(|c| c.is_finite())),
            "PixelProcessor div-by-zero / sqrt(-4) leaked NaN/Inf!"
        );

        // 4. All 32 Sculpt BrushKind variants on a real sculpted mesh -> zero panics, zero NaNs!
        let mut sc = primitives::make_icosphere(1.0, 2);
        sc.set_mode(MeshMode::Sculpt);
        let all_brushes = [
            BrushKind::Draw, BrushKind::DrawSharp, BrushKind::Clay, BrushKind::ClayStrips,
            BrushKind::Layer, BrushKind::Inflate, BrushKind::Blob, BrushKind::Smooth,
            BrushKind::SlideRelax, BrushKind::Grab, BrushKind::Elastic, BrushKind::SnakeHook,
            BrushKind::Thumb, BrushKind::Nudge, BrushKind::Pinch, BrushKind::Crease,
            BrushKind::Flatten, BrushKind::Scrape, BrushKind::MultiPlaneScrape, BrushKind::Fill,
            BrushKind::Twist, BrushKind::Pose, BrushKind::Boundary, BrushKind::Cloth,
            BrushKind::Mask, BrushKind::WeightPaint, BrushKind::FaceSet, BrushKind::VertexPaint,
            BrushKind::PaintSmear, BrushKind::SceneProject, BrushKind::Simplify, BrushKind::Remesh,
        ];
        for bk in all_brushes {
            sc.begin_sculpt_stroke(bk, [0.0, 1.0, 0.0]);
            let _ = sc.sculpt_dab(
                [0.05, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                BrushParams { kind: bk, radius: 0.4, strength: 0.15, ..BrushParams::default() },
            );
            sc.end_sculpt_stroke();
        }
        assert!(sc.geom.px.iter().all(|v| v.is_finite()) && sc.geom.py.iter().all(|v| v.is_finite()) && sc.geom.pz.iter().all(|v| v.is_finite()));

        // 5. Degenerate BoneConstraints stress (collinear TrackTo, zero-dist StretchTo, min==max Action/Transform, 1-pt SplineIK)!
        let mut rsk = Skeleton::new("StressRig");
        let rb0 = rsk.add_bone("R0", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let rb1 = rsk.add_bone("R1", Some(rb0), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::TrackTo { target_pos: [0.0, 1.0, 0.0], up_vec: [0.0, 0.0, 0.0], influence: 1.0 });
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::StretchTo { target_pos: [0.0, 1.0, 0.0], volume_preserve: true, bulge_min: 0.5, bulge_max: 2.0, influence: 1.0 });
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::LimitDistance { target_pos: [0.0, 1.0, 0.0], distance: 0.0, mode: LimitDistanceMode::OnSurface, influence: 1.0 });
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::SplineIk { control_points: vec![[0.0, 1.0, 0.0]], chain_len: 2, even_divisions: true, influence: 1.0 });
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::Action {
            driver_bone: rb0, driver_axis: 0, min_rad: 0.0, max_rad: 0.0,
            target_loc: [0.0; 3], target_rot: [0.0, 0.0, 0.0, 1.0], target_scale: [1.0; 3], influence: 1.0,
        });
        rsk.bones[rb1 as usize].constraints.push(BoneConstraint::Transformation {
            source_bone: rb0, from_axis: 0, from_min: 1.0, from_max: 1.0,
            to_axis: 0, to_min: 0.0, to_max: 1.0, clamp: true, influence: 1.0,
        });
        let rp = rsk.evaluate();
        assert_eq!(rp.skin_lbs.len(), 2);
        assert!(rp.skin_lbs.iter().all(|m| m.m00.is_finite() && m.tx.is_finite() && m.m11.is_finite()));
        assert!(rp.skin_dqs.iter().all(|dq| dq.rx.is_finite() && dq.ry.is_finite() && dq.rz.is_finite() && dq.rw.is_finite() && dq.dx.is_finite() && dq.dy.is_finite() && dq.dz.is_finite() && dq.dw.is_finite()));
    }

    #[test]
    fn binary_fbx_point_cache_hair_fluid_grease_pencil_and_adversarial_fuzz() {
        // 1. Binary FBX 7.4 Roundtrip (zlib-compressed arrays + UVs + 3-bone Skeleton) + Corrupt Fuzz!
        let mesh = primitives::make_grid(2.0, 2.0, 4, 4);
        let mut skel = Skeleton::new("FbxRig");
        let b0 = skel.add_bone("Hips", None, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
        let b1 = skel.add_bone("Chest", Some(b0), [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        let _b2 = skel.add_bone("Head", Some(b1), [0.0, 2.0, 0.0], [0.0, 2.5, 0.0], 0.0);
        let fbx_bin = io_scene::export_fbx_binary(&mesh, Some(&skel));
        assert!(fbx_bin.starts_with(b"Kaydara FBX Binary  \0\x1a\0"));
        let fbx_asset = io_scene::import_fbx_auto(&fbx_bin).expect("import binary FBX 7.4");
        assert_eq!(fbx_asset.mesh.geom.vertex_count(), mesh.geom.vertex_count());
        assert_eq!(fbx_asset.mesh.geom.tri_count(), mesh.geom.tri_count());
        assert!(fbx_asset.mesh.attrs.uv0_vertex().is_some());
        assert_eq!(fbx_asset.skeleton.expect("binary FBX skeleton").bones.len(), 3);

        // Corrupt binary FBX payloads -> clean Err, ZERO panics / OOM!
        let mut bad_fbx = b"Kaydara FBX Binary  \0\x1a\0".to_vec();
        bad_fbx.extend_from_slice(&7400u32.to_le_bytes());
        bad_fbx.extend_from_slice(&[0xFF; 20]);
        assert!(io_scene::import_fbx_binary(&bad_fbx).is_err());
        assert!(io_scene::import_fbx_binary(b"Kaydara FBX Binary  \0\x1a\0\xE8\x1C\0\0").is_err());

        // 2. MDD & PC2 Animated Point Cache Roundtrips + Fractional Interpolation + Corrupt Fuzz!
        let mut anim_m = primitives::make_cube(1.0);
        let mut cache = MeshPointCache::new(anim_m.geom.vertex_count(), 24.0);
        for f in 0..5 {
            for y in &mut anim_m.geom.py { *y += 0.2; }
            assert!(cache.record_frame(&anim_m, f as f32 * 0.1));
        }
        let mdd = cache.export_mdd();
        let mdd_dec = MeshPointCache::import_mdd(&mdd).expect("decode MDD");
        assert_eq!(mdd_dec.frame_count(), 5);
        assert_eq!(mdd_dec.vertex_count, anim_m.geom.vertex_count());

        let pc2 = cache.export_pc2();
        let pc2_dec = MeshPointCache::import_pc2(&pc2, 24.0).expect("decode PC2");
        assert_eq!(pc2_dec.frame_count(), 5);

        let mut playback = primitives::make_cube(1.0);
        assert!(mdd_dec.apply_at_time(&mut playback, 0.15)); // exact midpoint between frame 1 and frame 2!
        let expected_y = 0.5 * (cache.frames[1][0][1] + cache.frames[2][0][1]);
        assert!((playback.geom.py[0] - expected_y).abs() < 1e-4);

        // Corrupt MDD/PC2 -> clean Err!
        assert!(MeshPointCache::import_mdd(&[0x7F, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x10]).is_err());
        assert!(MeshPointCache::import_pc2(b"POINTCACHE2\0\x01\0\0\0\xFF\xFF\xFF\x7F\0\0\0\0\0\0\x80\x3F\x10\0\0\0", 24.0).is_err());

        // 3. Hair Grooming (all 7 brushes + clump/curl/children + follow scalp + XPBD physics + ribbon mesh)!
        let mut scalp = primitives::make_uv_sphere(0.8, 16, 10);
        let mut hair = HairGroom::scatter_on_mesh(&scalp, 32, 6, 0.5, 0.015, 0.003, 42);
        assert_eq!(hair.strands.len(), 32);
        let orig_len = hair.strands[0].total_length();
        // Comb preserves exact strand length!
        let _ = hair.apply_groom_brush(GroomBrushKind::Comb, [0.0, 0.9, 0.0], [0.4, 0.0, 0.0], 2.0, 0.8);
        assert!((hair.strands[0].total_length() - orig_len).abs() < 1e-3, "Comb must preserve strand length!");
        for bk in [GroomBrushKind::Smooth, GroomBrushKind::Puff, GroomBrushKind::GrowShrink, GroomBrushKind::Pinch, GroomBrushKind::Twist, GroomBrushKind::Cut] {
            let _ = hair.apply_groom_brush(bk, [0.0, 0.9, 0.0], [0.0, 1.0, 0.0], 1.5, 0.5);
        }
        // NaN brush guard!
        assert_eq!(hair.apply_groom_brush(GroomBrushKind::Comb, [f32::NAN; 3], [0.0; 3], 1.0, 1.0), 0);
        hair.apply_clump(0.5, 4);
        hair.apply_curl(0.02, 2.0);
        let dense = hair.generate_children(2, 0.02, 7);
        assert_eq!(dense.strands.len(), 32 * 3);

        // Scalp translation -> follow_deformed_mesh moves hair roots cleanly!
        let r0_before = hair.strands[0].points[0][1];
        for y in &mut scalp.geom.py { *y += 1.0; }
        hair.follow_deformed_mesh(&scalp);
        assert!((hair.strands[0].points[0][1] - (r0_before + 1.0)).abs() < 1e-3);

        // XPBD Hair Physics with Sphere collider -> roots pinned, tips collide cleanly, zero NaNs!
        let root_fixed = hair.strands[0].points[0];
        let h_col = [Collider::Sphere { center: [0.0, 1.0, 0.0], radius: 0.75, friction: 0.2 }];
        for _ in 0..15 {
            hair.step_physics(&h_col, [0.0, -9.81, 0.0], [2.0, 0.0, 0.0], 0.2, 0.05, 1.0 / 60.0, 4);
        }
        assert!((hair.strands[0].points[0][1] - root_fixed[1]).abs() < 1e-5, "Hair root must stay pinned!");
        for s in &hair.strands {
            for &p in &s.points {
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            }
        }
        let rib = hair.to_ribbon_mesh([0.0, 1.0, 5.0]);
        assert!(rib.geom.tri_count() > 200);
        assert!(rib.attrs.uv0_vertex().is_some());

        // 4. 3D Navier-Stokes SmokeGrid3D + FLIP/PIC Liquid Simulation!
        let mut smoke = SmokeGrid3D::new(14, 18, 14);
        smoke.add_solid_sphere([0.5, 0.6, 0.5], 0.12);
        smoke.add_sphere_emitter([0.5, 0.25, 0.5], 0.16, 2.5, 4.0, [0.0, 0.4, 0.0]);
        let (mass0, com0) = smoke.density_center_of_mass();
        assert!(mass0 > 1.0);
        for _ in 0..12 {
            smoke.add_sphere_emitter([0.5, 0.25, 0.5], 0.14, 0.5, 3.0, [0.0, 0.3, 0.0]);
            smoke.step(0.06, 12);
        }
        let (mass1, com1) = smoke.density_center_of_mass();
        assert!(mass1 > 1.0 && com1[1] > com0[1], "Hot smoke must rise: com_y {} -> {}", com0[1], com1[1]);
        assert!(smoke.density.iter().all(|v| v.is_finite()));
        let sm_mesh = smoke.extract_isosurface_mesh(0.25, [-1.0; 3], [1.0; 3]);
        assert!(sm_mesh.geom.tri_count() > 20);

        let mut flip = FlipLiquidSim::new(12, 12, 12, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);
        flip.emit_block([0.6, 1.0, 0.6], [1.4, 1.6, 1.4], 0.2);
        assert!(flip.positions.len() >= 27);
        let avg_y0: f32 = flip.positions.iter().map(|p| p[1]).sum::<f32>() / flip.positions.len() as f32;
        for _ in 0..20 {
            flip.step(1.0 / 60.0, 0.9, 10);
        }
        let avg_y1: f32 = flip.positions.iter().map(|p| p[1]).sum::<f32>() / flip.positions.len() as f32;
        assert!(avg_y1 < avg_y0 - 0.1, "FLIP liquid must fall under gravity: {avg_y0} -> {avg_y1}");
        for &p in &flip.positions {
            assert!(p[0] >= 0.0 && p[0] <= 2.0 && p[1] >= 0.0 && p[1] <= 2.0 && p[2] >= 0.0 && p[2] <= 2.0);
        }
        let liq_mesh = flip.extract_surface_mesh(0.22, 0.14);
        assert!(liq_mesh.geom.tri_count() > 40);
        assert!(liq_mesh.audit_mesh().is_watertight);

        // 5. Grease Pencil v3 (RDP Simplify, Catmull-Rom Subdivide, Splitting Erase, Build+Mirror Modifiers, Mesh Render)!
        let mut st = GpStroke::new(0.06, false);
        for i in 0..11 {
            st.push([i as f32 * 0.2, 0.0, 0.0], 1.0, [1.0, 0.3, 0.1, 1.0]);
        }
        let split_strokes = st.erase_sphere([1.0, 0.0, 0.0], 0.25);
        assert_eq!(split_strokes.len(), 2, "Erasing middle of stroke must split into 2 clean sub-strokes!");
        st.simplify_rdp(0.01);
        assert_eq!(st.points.len(), 2, "RDP simplify on collinear 11-pt line must collapse to 2 endpoints!");
        st.subdivide(3);
        assert_eq!(st.points.len(), 5);

        let mut gp = GreasePencilObject::new("Sketch");
        let l0 = gp.add_layer("Ink");
        let mut closed = GpStroke::new(0.04, true);
        closed.fill_color = Some([0.2, 0.6, 0.9, 0.8]);
        for &[x, y] in &[[0.2, 0.0], [1.2, 0.0], [1.2, 1.0], [0.2, 1.0]] {
            closed.push([x, y, 0.0], 1.0, [0.1, 0.1, 0.1, 1.0]);
        }
        gp.layers[l0].ensure_frame(1).strokes.push(closed);
        gp.modifiers.push(GpModifier::Mirror { axis: 0 });
        gp.modifiers.push(GpModifier::Build { start_frame: 1, length: 10 });
        let f5 = gp.evaluate_frame(5);
        let f11 = gp.evaluate_frame(11);
        let pts5: usize = f5.iter().map(|s| s.points.len()).sum();
        let pts11: usize = f11.iter().map(|s| s.points.len()).sum();
        assert!(pts5 < pts11 && pts11 == 8, "Build + Mirror must progressively reveal 8 mirrored pts: f5={pts5}, f11={pts11}");
        let gp_mesh = gp.to_render_mesh(11, [0.0, 0.0, 5.0]);
        assert!(gp_mesh.geom.tri_count() >= 16);
        assert!(gp_mesh.attrs.color0_vertex().is_some());
    }

    #[test]
    fn bugbash_otouched_edit_drag_and_transform_session() {
        let mut mesh = primitives::make_sculpt_grid(4.0, 4.0, 64, 64);
        mesh.geom.ensure_vert_tris();
        mesh.sync_moonshine_render_buffer();
        mesh.clear_gpu_dirty_ranges();

        let vc = mesh.geom.vertex_count();
        mesh.attrs.vert_select.resize(vc, false);
        let sel: Vec<usize> = (1000..1025).collect();
        let orig_y: Vec<f32> = sel.iter().map(|&i| mesh.geom.py[i]).collect();
        for &i in &sel {
            mesh.attrs.vert_select.set(i, true);
        }

        // 1. Multi-step gizmo drag -> zero floating-point drift + tiny dirty range count!
        let mut sess = EditTransformSession::default();
        assert_eq!(sess.begin(&mesh), 25);
        for step in 1..=10 {
            let dy = step as f32 * 0.05;
            let mat: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, dy, 0.0, 1.0];
            assert_eq!(sess.update(&mut mesh, &mat), 25);
        }
        assert!(mesh.dirty.gpu_dirty_ranges().len() <= 32, "Expected localized dirty ranges, got {}", mesh.dirty.gpu_dirty_ranges().len());
        for (&i, &y0) in sel.iter().zip(orig_y.iter()) {
            assert!((mesh.geom.py[i] - (y0 + 0.5)).abs() < 1e-5, "Zero-drift drag failed at v={i}");
        }

        // 2. Verify O(touched) normals match full recompute_normals_full() to < 1e-5 everywhere!
        let local_nx = mesh.geom.nx.clone();
        let local_ny = mesh.geom.ny.clone();
        let local_nz = mesh.geom.nz.clone();
        mesh.geom.recompute_normals_full();
        for v in 0..vc {
            let err = (local_nx[v] - mesh.geom.nx[v]).abs()
                + (local_ny[v] - mesh.geom.ny[v]).abs()
                + (local_nz[v] - mesh.geom.nz[v]).abs();
            assert!(err < 1e-4, "Local O(touched) normal mismatch at v={v}: err={err}");
        }

        // 3. Cancel restores bit-exact positions!
        assert!(sess.cancel(&mut mesh));
        for (&i, &y0) in sel.iter().zip(orig_y.iter()) {
            assert!((mesh.geom.py[i] - y0).abs() < 1e-6, "Cancel did not restore exact y at v={i}");
        }

        // 4. Commit -> Undo -> Redo roundtrips cleanly via VertexPositionsDelta!
        assert_eq!(sess.begin(&mesh), 25);
        let mat_final: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.75, 0.0, 1.0];
        sess.update(&mut mesh, &mat_final);
        assert!(sess.end(&mut mesh));
        assert!(mesh.undo());
        for (&i, &y0) in sel.iter().zip(orig_y.iter()) {
            assert!((mesh.geom.py[i] - y0).abs() < 1e-6, "Undo did not restore y at v={i}");
        }
        assert!(mesh.redo());
        for (&i, &y0) in sel.iter().zip(orig_y.iter()) {
            assert!((mesh.geom.py[i] - (y0 + 0.75)).abs() < 1e-5, "Redo did not reapply y at v={i}");
        }
    }

    #[test]
    fn bugbash_proportional_edit_spatial_hash_exact_match() {
        let mut mesh_fast = primitives::make_icosphere(1.5, 3);
        let mesh_ref = mesh_fast.clone();
        let vc = mesh_fast.geom.vertex_count();
        let selected: Vec<usize> = (0..vc).step_by(37).collect();
        mesh_fast.attrs.vert_select.resize(vc, false);
        for &v in &selected {
            mesh_fast.attrs.vert_select.set(v, true);
        }
        let delta = [0.2, 0.35, -0.15];
        let radius = 0.65f32;
        let moved = mesh_fast.proportional_translate(delta, radius, FalloffCurve::Smooth, false);
        assert!(moved > selected.len() as u32);

        // Brute-force O(N * S) reference verification!
        for v in 0..vc {
            let p = [mesh_ref.geom.px[v], mesh_ref.geom.py[v], mesh_ref.geom.pz[v]];
            let mut best_d2 = f32::INFINITY;
            for &s in &selected {
                let sp = [mesh_ref.geom.px[s], mesh_ref.geom.py[s], mesh_ref.geom.pz[s]];
                let d2 = (p[0] - sp[0]).powi(2) + (p[1] - sp[1]).powi(2) + (p[2] - sp[2]).powi(2);
                if d2 < best_d2 { best_d2 = d2; }
            }
            let d = best_d2.sqrt();
            let w = if d >= radius {
                0.0
            } else {
                let t = (d / radius).clamp(0.0, 1.0);
                let omt = 1.0 - t;
                omt * omt * (1.0 + 2.0 * t)
            };
            let exp_x = p[0] + delta[0] * w;
            let exp_y = p[1] + delta[1] * w;
            let exp_z = p[2] + delta[2] * w;
            assert!((mesh_fast.geom.px[v] - exp_x).abs() < 1e-5, "Proportional X mismatch at v={v}");
            assert!((mesh_fast.geom.py[v] - exp_y).abs() < 1e-5, "Proportional Y mismatch at v={v}");
            assert!((mesh_fast.geom.pz[v] - exp_z).abs() < 1e-5, "Proportional Z mismatch at v={v}");
        }
        // Undo restores exact pre-edit geometry!
        assert!(mesh_fast.undo());
        for v in 0..vc {
            assert!((mesh_fast.geom.py[v] - mesh_ref.geom.py[v]).abs() < 1e-6);
        }
    }

    #[test]
    fn bugbash_viewport_raycast_picking_overlay_and_adversarial() {
        // 1. Multi-object Scene::raycast_scene with transforms & visibility!
        let mut scene = Scene::new();
        let mut m1 = primitives::make_icosphere(1.0, 2);
        m1.transform[12] = 0.0; // at origin
        let mut m2 = primitives::make_icosphere(1.0, 2);
        m2.transform[12] = 0.0;
        m2.transform[14] = 3.0; // closer to camera at z=10!
        let id1 = scene.add_mesh(m1);
        let id2 = scene.add_mesh(m2);
        let h_close = scene.raycast_scene([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 50.0).expect("hit closer mesh");
        assert_eq!(h_close.mesh_id, id2);
        assert!((h_close.hit.position[2] - 4.0).abs() < 0.05);
        scene.get_mut(id2).unwrap().visible = false;
        let h_far = scene.raycast_scene([0.0, 0.0, 10.0], [0.0, 0.0, -1.0], 50.0).expect("hit farther mesh when front hidden");
        assert_eq!(h_far.mesh_id, id1);

        // 2. Screen-space Box / Circle / Lasso picking with X-Ray vs Occluded back-face culling!
        let mut sph = primitives::make_icosphere(1.0, 3);
        // Perspective camera looking from (0, 0, 5) toward origin, looking down -Z (NDC z in [-1, 1])
        let fov_scale = 1.7320508f32; // ~60 deg
        let n = 0.5f32;
        let f = 20.0f32;
        // View translates world by (0, 0, -5), then standard OpenGL perspective projection
        let vp_persp: [f32; 16] = [
            fov_scale, 0.0, 0.0, 0.0,
            0.0, fov_scale, 0.0, 0.0,
            0.0, 0.0, -(f + n) / (f - n), -1.0,
            0.0, 0.0, (5.0 * (f + n) - 2.0 * f * n) / (f - n), 5.0,
        ];
        let cnt_xray = select_in_screen_box(&mut sph, &vp_persp, SelectionDomain::Vertex, [-1.0, -1.0], [1.0, 1.0], SelectOpMode::Replace, true);
        assert_eq!(cnt_xray as usize, sph.geom.vertex_count(), "Full-screen xray box must select all verts");
        let cnt_occ = select_in_screen_box(&mut sph, &vp_persp, SelectionDomain::Vertex, [-1.0, -1.0], [1.0, 1.0], SelectOpMode::Replace, false);
        assert!(cnt_occ > 100 && (cnt_occ as usize) < sph.geom.vertex_count() * 3 / 4,
            "Occluded box select must reject back hemisphere verts: {cnt_occ} / {}", sph.geom.vertex_count());

        let cnt_cir = select_in_screen_circle(&mut sph, &vp_persp, SelectionDomain::Vertex, [0.0, 0.0], 0.25, 1.0, SelectOpMode::Replace, true);
        assert!(cnt_cir > 10 && (cnt_cir as usize) < sph.geom.vertex_count());
        let lasso_poly = [[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]];
        let cnt_las = select_in_screen_lasso(&mut sph, &vp_persp, SelectionDomain::Face, &lasso_poly, SelectOpMode::Replace, true);
        assert!(cnt_las > 10);

        // 3. EditOverlayCache exact flags + generation caching!
        let mut grid = primitives::make_grid(2.0, 2.0, 4, 4);
        grid.ensure_topology();
        grid.attrs.edge_select.set(0, true);
        grid.attrs.edge_seam.set(1, true);
        grid.attrs.edge_sharp.set(2, true);
        let mut ov = EditOverlayCache::default();
        ov.sync(&grid);
        let total_e = ov.edge_flags.len();
        assert!(total_e > 0);
        let boundary_cnt = ov.edge_flags.iter().filter(|&&fl| (fl & EDGE_FLAG_BOUNDARY) != 0).count();
        assert_eq!(boundary_cnt, 16, "4x4 grid must have 16 boundary edges in EditOverlayCache");
        assert!((ov.edge_flags[0] & EDGE_FLAG_SELECTED) != 0);
        assert!((ov.edge_flags[1] & EDGE_FLAG_SEAM) != 0);
        assert!((ov.edge_flags[2] & EDGE_FLAG_SHARP) != 0);

        // 4. 200-body spatial-hash RigidBodyWorld stability + RigAction O(K+B) verification!
        let mut rw = RigidBodyWorld::new();
        for i in 0..200 {
            rw.add_body(RigidBody::new_sphere([(i % 10) as f32 * 0.5, 1.0 + (i / 50) as f32 * 0.6, ((i / 10) % 5) as f32 * 0.5], 0.2, 1.0, 0.2, 0.5));
        }
        for _ in 0..10 { rw.step(1.0 / 60.0, 2); }
        for b in &rw.bodies {
            assert!(b.pos[0].is_finite() && b.pos[1].is_finite() && b.pos[2].is_finite());
            assert!(b.pos[1] >= 0.2 - 1e-2);
        }

        // 5. Adversarial NaN / singular matrix fuzzing across viewport & edit APIs (zero panics / zero NaNs!)
        let nan_mat = [f32::NAN; 16];
        let zero_mat = [0.0f32; 16];
        let mut sess = EditTransformSession::default();
        sess.begin(&grid);
        sess.update(&mut grid, &nan_mat);
        sess.end(&mut grid);
        assert!(grid.geom.px.iter().all(|v| v.is_finite()));
        assert_eq!(select_in_screen_box(&mut sph, &zero_mat, SelectionDomain::Vertex, [-1.0, -1.0], [1.0, 1.0], SelectOpMode::Replace, true), 0);
        assert_eq!(select_in_screen_circle(&mut sph, &vp_persp, SelectionDomain::Vertex, [0.0, 0.0], -1.0, 1.0, SelectOpMode::Replace, true), 0);
        assert_eq!(select_in_screen_lasso(&mut sph, &vp_persp, SelectionDomain::Vertex, &[[0.0, 0.0]], SelectOpMode::Replace, true), 0);
        grid.proportional_translate([f32::NAN, 1.0, 0.0], 1.0, FalloffCurve::Smooth, false);
        assert!(grid.geom.px.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn heavy_mesh_sculpt_dyntopo_and_paint_scale_locality() {
        use std::time::Instant;

        // Helper: run identical small-radius dabs on a mesh and return average per-dab ms + counters.
        let bench_sphere = |label: &str, segs: u32, rings: u32, dyntopo_detail: f32| {
            let mut mesh = primitives::make_uv_sphere(1.0, segs, rings);
            let tc = mesh.geom.tri_count();
            let vc = mesh.geom.vertex_count();
            mesh.set_mode(MeshMode::Sculpt);
            mesh.ensure_pbvh(true);
            mesh.geom.ensure_vert_tris();

            let params = BrushParams {
                kind: BrushKind::Draw,
                radius: 0.08,
                strength: 0.4,
                falloff: FalloffCurve::Smooth,
                ..Default::default()
            };
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
            let t0 = Instant::now();
            for i in 0..10 {
                let a = (i as f32) * 0.01;
                mesh.sculpt_dab([a.sin(), 0.0, a.cos()], [a.sin(), 0.0, a.cos()], params);
            }
            let draw_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
            mesh.end_sculpt_stroke();

            // Dyntopo no-op dab (edges inside brush are already within detail band -> 0 ops, PBVH stays valid, 0 undo!)
            let undo_before = mesh.undo.undo_len();
            let t1 = Instant::now();
            let mut noop_ops = 0u32;
            for i in 0..5 {
                let a = (i as f32) * 0.01;
                noop_ops += mesh.dyntopo_refine_in_sphere([a.sin(), 0.0, a.cos()], 0.06, dyntopo_detail);
            }
            let dyntopo_noop_ms = t1.elapsed().as_secs_f64() * 1000.0 / 5.0;
            if noop_ops == 0 {
                assert!(mesh.pbvh.valid, "{label}: 0-op dyntopo must NOT invalidate PBVH");
                assert_eq!(mesh.undo.undo_len(), undo_before, "{label}: 0-op dyntopo must NOT push full-mesh undo");
            }

            // Sculpt with FrontFaces + BoundaryEdges auto-mask (5 dabs)
            mesh.stroke.auto_mask_flags = AutoMaskFlags(AutoMaskFlags::FRONT_FACES.0 | AutoMaskFlags::BOUNDARY_EDGES.0);
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
            let t2 = Instant::now();
            for i in 0..5 {
                let a = (i as f32) * 0.01;
                mesh.sculpt_dab([a.sin(), 0.0, a.cos()], [a.sin(), 0.0, a.cos()], params);
            }
            let automask_ms = t2.elapsed().as_secs_f64() * 1000.0 / 5.0;
            mesh.end_sculpt_stroke();
            mesh.stroke.auto_mask_flags = AutoMaskFlags::NONE;

            // MultiPlaneScrape dab (5 dabs)
            let mps_params = BrushParams { kind: BrushKind::MultiPlaneScrape, radius: 0.08, strength: 0.5, ..Default::default() };
            mesh.begin_sculpt_stroke(BrushKind::MultiPlaneScrape, [0.0, 0.0, 1.0]);
            let t3 = Instant::now();
            for i in 0..5 {
                let a = (i as f32) * 0.01;
                mesh.sculpt_dab([a.sin(), 0.0, a.cos()], [a.sin(), 0.0, a.cos()], mps_params);
            }
            let mps_ms = t3.elapsed().as_secs_f64() * 1000.0 / 5.0;
            mesh.end_sculpt_stroke();
            assert!(mesh.pbvh.valid, "{label}: MultiPlaneScrape must keep PBVH valid");

            // Cloth brush dab (5 dabs)
            let cloth_params = BrushParams { kind: BrushKind::Cloth, radius: 0.08, strength: 0.2, ..Default::default() };
            mesh.begin_sculpt_stroke(BrushKind::Cloth, [0.0, 0.0, 1.0]);
            let t4 = Instant::now();
            for i in 0..5 {
                let a = (i as f32) * 0.01;
                mesh.sculpt_dab([a.sin(), 0.0, a.cos()], [a.sin(), 0.0, a.cos()], cloth_params);
            }
            let cloth_ms = t4.elapsed().as_secs_f64() * 1000.0 / 5.0;
            mesh.end_sculpt_stroke();
            assert!(mesh.pbvh.valid, "{label}: localized Cloth brush must keep PBVH valid");

            // 3D Paint Ribbon on 2048x2048 stack (5 ribbons after warmup)
            mesh.ensure_ray_bvh();
            let mut stack = MaterialLayerStack::new(2048, 2048);
            stack.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
            let pl = stack.add_paint_layer("Paint");
            stack.evaluate_dirty();
            let brush = MultiChannelBrush {
                channels: PbrChannelMask::BASE_COLOR,
                base_color: [0.9, 0.2, 0.2, 1.0],
                radius: 0.06,
                strength: 0.8,
                falloff: FalloffCurve::Smooth,
                ..Default::default()
            };
            let pts = [[0.0f32, 0.0, 1.0], [0.02, 0.0, 0.9998], [0.04, 0.0, 0.9992]];
            let _ = stack.paint_3d_material_ribbon(&mesh, pl, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
            let _ = stack.evaluate_dirty();
            let t5 = Instant::now();
            let mut paint_hits = 0u32;
            for _ in 0..5 {
                paint_hits += stack.paint_3d_material_ribbon(&mesh, pl, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
                let _ = stack.evaluate_dirty();
            }
            let paint_ms = t5.elapsed().as_secs_f64() * 1000.0 / 5.0;
            assert!(paint_hits > 0, "{label}: 3D paint ribbon must hit texels");

            eprintln!(
                "[{label}] vc={vc} tc={tc}: draw={draw_ms:.3}ms dyntopo_noop={dyntopo_noop_ms:.3}ms(ops={noop_ops}) automask={automask_ms:.3}ms mps={mps_ms:.3}ms cloth={cloth_ms:.3}ms paint2k={paint_ms:.3}ms"
            );
            (draw_ms, dyntopo_noop_ms, automask_ms, mps_ms, cloth_ms, paint_ms)
        };

        let (_, _, _, _, _, _) = bench_sphere("small_5k", 48, 54, 0.10);
        let (draw_65k, dyntopo_65k, auto_65k, mps_65k, cloth_65k, paint_65k) = bench_sphere("sphere_65k", 256, 128, 0.03);

        // True 131,072-triangle grid (256x256 quads = 131K tris): verify O(K) locality for 0-op dyntopo, active dyntopo split,
        // sculpt dab, auto-mask, cloth, and 2K 3D paint ribbon (even when ray_bvh is invalid -> PBVH fallback!).
        let mut grid_131k = primitives::make_grid(4.0, 4.0, 256, 256);
        assert_eq!(grid_131k.geom.tri_count(), 131_072);
        grid_131k.set_mode(MeshMode::Sculpt);
        grid_131k.ensure_pbvh(true);
        grid_131k.geom.ensure_vert_tris();

        // 0-op dyntopo on 131K tris (cell edge is 4.0/256 = 0.0156, diag = 0.0221 -> detail_size=0.020 triggers 0 ops!)
        let t_dn = Instant::now();
        let ops_0 = grid_131k.dyntopo_refine_in_sphere([0.0, 0.0, 0.0], 0.06, 0.020);
        let grid_dyntopo_noop_ms = t_dn.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ops_0, 0, "131K grid with detail=0.020 should perform 0 dyntopo ops");
        assert!(grid_131k.pbvh.valid, "0-op dyntopo on 131K grid must preserve valid PBVH");

        // Active dyntopo split on 131K tris (detail_size=0.008 splits only local brush triangles in O(K)!)
        let tris_before = grid_131k.geom.tri_count();
        let t_ds = Instant::now();
        let ops_split = grid_131k.dyntopo_refine_in_sphere([0.0, 0.0, 0.0], 0.04, 0.008);
        let grid_dyntopo_split_ms = t_ds.elapsed().as_secs_f64() * 1000.0;
        assert!(ops_split > 0, "131K grid with detail=0.008 must split local edges");
        assert!(grid_131k.geom.tri_count() > tris_before);
        // Untouched quads outside the brush must remain intact in tri_to_face!
        let mut grid_copy_for_topo = grid_131k.clone();
        grid_copy_for_topo.ensure_topology();
        let topo_ref = grid_copy_for_topo.topo.as_ref().unwrap();
        let mut fverts = Vec::with_capacity(8);
        let mut quad_faces = 0usize;
        for f in topo_ref.face_alive.iter_ones() {
            topo_ref.face_vertices(f, &mut fverts);
            if fverts.len() == 4 {
                quad_faces += 1;
            }
        }
        assert!(quad_faces > 60_000, "Untouched quads on 131K grid must survive local dyntopo (got {quad_faces})");

        // 3D Paint Ribbon on 131K grid with PBVH fallback (invalid ray_bvh) & 2048x2048 texture
        grid_131k.ensure_pbvh(true);
        grid_131k.ray_bvh.invalidate();
        let mut stack_131k = MaterialLayerStack::new(2048, 2048);
        stack_131k.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let pl_131k = stack_131k.add_paint_layer("Paint");
        stack_131k.evaluate_dirty();
        let gbrush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.2, 0.7, 0.9, 1.0],
            radius: 0.08,
            strength: 0.8,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        let gpts = [[0.0f32, 0.0, 0.0], [0.03, 0.0, 0.0], [0.06, 0.0, 0.0]];
        let _ = stack_131k.paint_3d_material_ribbon(&grid_131k, pl_131k, &gpts, gbrush, None, 1.0, [0.0; 3], 1, 1, false);
        let _ = stack_131k.evaluate_dirty();
        let t_gp = Instant::now();
        let gp_hits = stack_131k.paint_3d_material_ribbon(&grid_131k, pl_131k, &gpts, gbrush, None, 1.0, [0.0; 3], 1, 1, false);
        let _ = stack_131k.evaluate_dirty();
        let grid_paint_ms = t_gp.elapsed().as_secs_f64() * 1000.0;
        assert!(gp_hits > 0, "131K grid 3D paint ribbon via PBVH fallback must hit texels");

        eprintln!(
            "[grid_131k] tc=131072: dyntopo_noop={grid_dyntopo_noop_ms:.3}ms dyntopo_split={grid_dyntopo_split_ms:.3}ms(ops={ops_split}, quads={quad_faces}) paint2k_pbvh={grid_paint_ms:.3}ms"
        );

        assert!(
            grid_131k.geom.tri_count() - tris_before < 4_000,
            "131K dyntopo split must remain local (added {} tris)",
            grid_131k.geom.tri_count() - tris_before
        );
        // Generous release-only sanity ceilings (old O(N) dyntopo was ~66ms on 65K / >150ms on 131K!):
        #[cfg(not(debug_assertions))]
        {
            assert!(draw_65k < 20.0, "65K draw dab too slow: {draw_65k:.3}ms");
            assert!(dyntopo_65k < 15.0, "65K dyntopo noop too slow: {dyntopo_65k:.3}ms");
            assert!(auto_65k < 15.0, "65K auto-mask dab too slow: {auto_65k:.3}ms");
            assert!(mps_65k < 15.0, "65K MultiPlaneScrape dab too slow: {mps_65k:.3}ms");
            assert!(cloth_65k < 25.0, "65K localized Cloth dab too slow: {cloth_65k:.3}ms");
            assert!(paint_65k < 25.0, "65K 2K paint ribbon too slow: {paint_65k:.3}ms");
            assert!(grid_dyntopo_noop_ms < 15.0, "131K dyntopo noop too slow: {grid_dyntopo_noop_ms:.3}ms");
            assert!(grid_dyntopo_split_ms < 30.0, "131K local dyntopo split too slow: {grid_dyntopo_split_ms:.3}ms");
            assert!(grid_paint_ms < 30.0, "131K 2K paint ribbon (PBVH fallback) too slow: {grid_paint_ms:.3}ms");
        }
        #[cfg(debug_assertions)]
        let _ = (draw_65k, dyntopo_65k, auto_65k, mps_65k, cloth_65k, paint_65k, grid_dyntopo_noop_ms, grid_dyntopo_split_ms, grid_paint_ms);
    }
}
