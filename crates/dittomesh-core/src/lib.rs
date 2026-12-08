//! `dittomesh-core`: Ultra-fast, zero-GC mesh editing & sculpting kernel (Rust + Zig SIMD).

pub mod attr;
pub mod bitset;
pub mod boolean;
pub mod cad_bridge;
pub mod decimate;
pub mod dirty;
pub mod edit;
pub mod edit_advanced;
pub mod edit_b5;
pub mod edit_b5_ext;
pub mod edit_ops;
pub mod geometry;
pub mod io;
pub mod material_graph;
pub mod material_layers;
pub mod modifiers;
pub mod multires;
pub mod paint;
pub mod pbvh;
pub mod pool;
pub mod primitives;
pub mod ray_bvh;
pub mod remesh;
pub mod rigging;
pub mod scene;
pub mod sculpt;
pub mod sculpt_b5;
pub mod sculpt_b5_ext;
pub mod sculpt_filters;
pub mod sculpt_layers;
pub mod shapekeys;
pub mod skin;
pub mod subdiv;
pub mod topology;
pub mod undo;
pub mod uv;
pub mod uv_ext;
pub mod weight_paint;
pub mod zig_ffi;

pub use attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
pub use bitset::BitSet;
pub use boolean::BooleanOp;
pub use cad_bridge::CadFaceRef;
pub use dirty::{DirtyFlags, DirtyRange, DirtyTracker};
pub use edit::EditResult;
pub use edit_b5::{MiterMode, TriangulateMethod};
pub use edit_b5_ext::CustomNormalOp;
pub use geometry::{Aabb, GeometryStore, VertexAdjacency};
pub use material_graph::{
    GraphGradientKind, GraphMathOp, GraphNodeOp, LayerBlendMode, MaterialGraph, MeshMapKind,
    NodeId, PbrTextureSet, PixelOp, ShapeKind, SlopeBlurMode, Tex2D, VoronoiMode,
};
pub use material_layers::{
    AnchorChannel, ChannelBlendOverrides, LayerFilter, MaskEffect, MaskEffectOp, MaskStack,
    MaterialLayer, MaterialLayerKind, MaterialLayerStack, MaterialUndoPatch, MultiChannelBrush,
    PainterTool, ParticleBrushKind, PbrChannelMask, PolygonFillMode, ProjectionMode,
    UdimMaterialStack,
};
pub use modifiers::{Modifier, ModifierEntry, ModifierStack, SimpleDeformMode};
pub use multires::{MultiresLevel, MultiresStack};
pub use paint::{GradientKind, PaintBlendMode, PaintBrushKind, PaintBrushParams, TextureTile, UdimTextureSet};
pub use pbvh::{Pbvh, RayHit};
pub use ray_bvh::RayBvh;
pub use rigging::{
    BendyBoneParams, Bone, BoneCollection, BoneConstraint, BoneKeyframe, BoneTransform,
    CorrectiveShapeDriver, EvaluatedPose, IkLimits, KeyframeInterp, LimitDistanceMode, RigAction,
    RollRecalcMode, Skeleton, SparseWeightTable,
};
pub use scene::{Mesh, MeshMode, Scene};
pub use sculpt::{BrushAlpha, BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke, SymmetryFlags};
pub use sculpt_b5::{
    BoundaryDeformMode, CurveLut, DyntopoMode, SculptPrimitiveKind, StrokeConfig, StrokeMode,
    StrokeRunner, TabletInput,
};
pub use sculpt_b5_ext::{BrushTextureStamp, SculptPivotMode, TextureMappingMode, VdmStamp};
pub use sculpt_filters::{AutoMaskFlags, ClothForceKind, ColorFilterKind, MeshFilterKind};
pub use sculpt_layers::{MeshAudit, SculptLayer, SculptLayerStack};
pub use shapekeys::{ShapeKey, ShapeKeyStack};
pub use skin::{SkinData, SkinMode};
pub use topology::{HalfEdgeMesh, NONE};
pub use undo::UndoStack;
pub use uv::UvIsland;
pub use uv_ext::{UvAlignMode, UvDistortion, UvSculptBrush};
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
        assert!(max_right_y > 0.15, "expected right side sculpted up, got {max_right_y}");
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
}
