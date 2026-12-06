//! `dittomesh-core`: Ultra-fast, zero-GC mesh editing & sculpting kernel (Rust + Zig SIMD).

pub mod attr;
pub mod bitset;
pub mod cad_bridge;
pub mod dirty;
pub mod edit;
pub mod geometry;
pub mod io;
pub mod pbvh;
pub mod pool;
pub mod primitives;
pub mod scene;
pub mod sculpt;
pub mod skin;
pub mod topology;
pub mod undo;
pub mod zig_ffi;

pub use attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
pub use bitset::BitSet;
pub use cad_bridge::CadFaceRef;
pub use dirty::{DirtyFlags, DirtyRange, DirtyTracker};
pub use edit::EditResult;
pub use geometry::{Aabb, GeometryStore, VertexAdjacency};
pub use pbvh::{Pbvh, RayHit};
pub use scene::{Mesh, MeshMode, Scene};
pub use sculpt::{BrushKind, BrushParams, DabResult, FalloffCurve, SculptStroke, SymmetryFlags};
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
}
