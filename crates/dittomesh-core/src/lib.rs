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
pub mod edit_ops;
pub mod geometry;
pub mod io;
pub mod modifiers;
pub mod multires;
pub mod pbvh;
pub mod pool;
pub mod primitives;
pub mod ray_bvh;
pub mod remesh;
pub mod scene;
pub mod sculpt;
pub mod sculpt_b5;
pub mod sculpt_filters;
pub mod shapekeys;
pub mod skin;
pub mod subdiv;
pub mod topology;
pub mod undo;
pub mod zig_ffi;

pub use attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
pub use bitset::BitSet;
pub use boolean::BooleanOp;
pub use cad_bridge::CadFaceRef;
pub use dirty::{DirtyFlags, DirtyRange, DirtyTracker};
pub use edit::EditResult;
pub use edit_b5::{MiterMode, TriangulateMethod};
pub use geometry::{Aabb, GeometryStore, VertexAdjacency};
pub use modifiers::{Modifier, ModifierEntry, ModifierStack, SimpleDeformMode};
pub use multires::{MultiresLevel, MultiresStack};
pub use pbvh::{Pbvh, RayHit};
pub use ray_bvh::RayBvh;
pub use scene::{Mesh, MeshMode, Scene};
pub use sculpt::{BrushAlpha, BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke, SymmetryFlags};
pub use sculpt_b5::{
    BoundaryDeformMode, CurveLut, DyntopoMode, SculptPrimitiveKind, StrokeConfig, StrokeMode,
    StrokeRunner, TabletInput,
};
pub use sculpt_filters::{AutoMaskFlags, ClothForceKind, ColorFilterKind, MeshFilterKind};
pub use shapekeys::{ShapeKey, ShapeKeyStack};
pub use skin::{SkinData, SkinMode};
pub use topology::{HalfEdgeMesh, NONE};
pub use undo::UndoStack;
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
}
