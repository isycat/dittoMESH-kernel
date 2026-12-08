//! Comprehensive performance benchmark suite for `dittomesh` (Rust + Zig AVX2/SIMD).

use std::hint::black_box;
use std::time::Instant;

use dittomesh_core::{
    BoneMat3x4, BrushKind, BrushParams, DualQuat, FalloffCurve, MeshMode, PaintBlendMode,
    PaintBrushKind, PaintBrushParams, SkinData, SymmetryFlags, UdimTextureSet, WeightBlendMode,
    WeightBrushKind, WeightBrushParams, primitives,
};

fn bench_sculpt_scale(label: &str, cols: u32, rows: u32) {
    println!("\n=== {label} ({cols}x{rows} grid) ===");
    let t0 = Instant::now();
    let mut mesh = primitives::make_sculpt_grid(10.0, 10.0, cols, rows);
    let gen_ms = t0.elapsed().as_secs_f64() * 1e3;
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    println!("  Generated: {vc} verts, {tc} tris in {gen_ms:.2} ms");

    let t_pbvh = Instant::now();
    mesh.set_mode(MeshMode::Sculpt);
    let pbvh_ms = t_pbvh.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Morton PBVH build ({} leaves): {pbvh_ms:.2} ms",
        mesh.pbvh.leaf_count()
    );

    // Initial full render sync (baseline GPU upload buffer)
    let t_full = Instant::now();
    mesh.sync_moonshine_render_buffer();
    let full_sync_ms = t_full.elapsed().as_secs_f64() * 1e3;
    mesh.clear_gpu_dirty_ranges();
    println!("  Initial full 48B Moonshine vertex pack: {full_sync_ms:.2} ms");

    // 0. Full Smooth Normal Calculation (16-core Zig AVX2 CSR)
    let t_nrm = Instant::now();
    mesh.geom.recompute_normals_full();
    let nrm_ms = t_nrm.elapsed().as_secs_f64() * 1e3;
    black_box(mesh.geom.ny[0]);
    println!("  Calculate Smooth Normals (16-core Zig CSR, {vc} verts / {tc} tris): {nrm_ms:.3} ms ({:.1} M-tris/sec)", (tc as f64 / 1e6) / (nrm_ms / 1e3));

    // 1. Exact AVX2 BVH8 + TriPacket8 build & Raycast benchmark (1000 rays)
    let t_rbvh = Instant::now();
    mesh.ensure_ray_bvh();
    let rbvh_ms = t_rbvh.elapsed().as_secs_f64() * 1e3;
    let ray_iters = 1000usize;
    let t_ray = Instant::now();
    let mut ray_hits = 0usize;
    for i in 0..ray_iters {
        let x = -4.0 + 8.0 * (i as f32 / ray_iters as f32);
        let z = -3.0 + 6.0 * ((i * 7 % ray_iters) as f32 / ray_iters as f32);
        if black_box(mesh.raycast([x, 5.0, z], [0.0, -1.0, 0.0], 20.0)).is_some() {
            ray_hits += 1;
        }
    }
    let ray_us = t_ray.elapsed().as_secs_f64() * 1e6 / ray_iters as f64;
    println!("  RayBvh8 build: {rbvh_ms:.2} ms | Raycast (AVX2 BVH8 + TriPacket8): {ray_us:.3} us/ray ({ray_hits}/{ray_iters} hits)");

    // 2. Sculpt Draw dab benchmark (localized brush radius = 0.6 -> ~1.1% of surface area)
    let draw_params = BrushParams {
        kind: BrushKind::Draw,
        falloff: FalloffCurve::Smooth,
        radius: 0.6,
        strength: 0.05,
        secondary: 0.5,
        invert: 0,
        symmetry: SymmetryFlags::NONE,
        radial_symmetry: [1, 1, 1],
    };
    let dabs = 50usize;
    mesh.begin_sculpt_stroke(BrushKind::Draw, [-2.0, 0.0, 0.0]);
    let t_draw = Instant::now();
    let mut total_mod = 0u64;
    let mut total_leaves = 0u64;
    for i in 0..dabs {
        let x = -2.0 + 4.0 * (i as f32 / dabs as f32);
        let r = mesh.sculpt_dab([x, 0.0, 0.0], [0.0, 1.0, 0.0], draw_params);
        total_mod += r.modified_vertices as u64;
        total_leaves += r.touched_leaves as u64;
    }
    let draw_elapsed_us = t_draw.elapsed().as_secs_f64() * 1e6;
    mesh.end_sculpt_stroke();
    let per_dab_us = draw_elapsed_us / dabs as f64;
    let avg_mod = total_mod as f64 / dabs as f64;
    let avg_leaves = total_leaves as f64 / dabs as f64;
    println!(
        "  Sculpt Draw (50 dabs, avg {avg_mod:.0} verts / {avg_leaves:.1} leaves): {per_dab_us:.1} us/dab ({:.0} dabs/sec)",
        1e6 / per_dab_us
    );

    // 3. Localized dirty-range GPU sync benchmark
    let t_dirty = Instant::now();
    let dirty_ranges = mesh.sync_moonshine_render_buffer().to_vec();
    let dirty_sync_us = t_dirty.elapsed().as_secs_f64() * 1e6;
    let dirty_verts: u32 = dirty_ranges.iter().map(|r| r.count).sum();
    mesh.clear_gpu_dirty_ranges();
    println!(
        "  Dirty-range 48B Moonshine pack ({dirty_verts}/{vc} verts in {} ranges): {dirty_sync_us:.1} us",
        dirty_ranges.len()
    );

    // 4. O(touched) Sculpt Undo & Redo latency!
    let t_undo = Instant::now();
    assert!(mesh.undo());
    let undo_us = t_undo.elapsed().as_secs_f64() * 1e6;
    let t_redo = Instant::now();
    assert!(mesh.redo());
    let redo_us = t_redo.elapsed().as_secs_f64() * 1e6;
    println!("  Sculpt Undo: {undo_us:.1} us | Redo: {redo_us:.1} us (zero full-mesh copy!)");

    // 5. Large-radius Sculpt Inflate + X Symmetry benchmark (stress tests multi-threaded SIMD!)
    let inflate_params = BrushParams {
        kind: BrushKind::Inflate,
        falloff: FalloffCurve::Smooth,
        radius: 1.5,
        strength: 0.03,
        secondary: 0.5,
        invert: 0,
        symmetry: SymmetryFlags::X,
        radial_symmetry: [1, 1, 1],
    };
    mesh.begin_sculpt_stroke(BrushKind::Inflate, [2.0, 0.0, 0.0]);
    let t_inf = Instant::now();
    let inf_res = mesh.sculpt_dab([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], inflate_params);
    let inf_us = t_inf.elapsed().as_secs_f64() * 1e6;
    mesh.end_sculpt_stroke();
    println!(
        "  Sculpt Inflate + X-Symmetry ({} verts / {} leaves): {inf_us:.1} us",
        inf_res.modified_vertices, inf_res.touched_leaves
    );

    // 6. Sculpt Smooth (Laplacian CSR + parallel Zig) benchmark
    let smooth_params = BrushParams {
        kind: BrushKind::Smooth,
        falloff: FalloffCurve::Smooth,
        radius: 0.8,
        strength: 0.5,
        ..Default::default()
    };
    mesh.begin_sculpt_stroke(BrushKind::Smooth, [0.0, 0.0, 0.0]);
    let t_sm = Instant::now();
    let sm_res = mesh.sculpt_dab([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], smooth_params);
    let sm_us = t_sm.elapsed().as_secs_f64() * 1e6;
    mesh.end_sculpt_stroke();
    println!(
        "  Sculpt Smooth ({} verts / {} leaves): {sm_us:.1} us",
        sm_res.modified_vertices, sm_res.touched_leaves
    );
}

fn bench_subdivision_and_skinning() {
    println!("\n=== Mesh Editing: Catmull-Clark Subdivision ===");
    let mut cube = primitives::make_cube(2.0);
    let t0 = Instant::now();
    let r = cube.subdivide_catmull_clark(6);
    let ms6 = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Cube -> 6 levels Catmull-Clark: {} verts, {} quads ({} tris) in {ms6:.2} ms",
        r.vert_count, r.face_count, r.tri_count
    );

    let mut cube7 = primitives::make_cube(2.0);
    let t1 = Instant::now();
    let r7 = cube7.subdivide_catmull_clark(7);
    let ms7 = t1.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Cube -> 7 levels Catmull-Clark: {} verts, {} quads ({} tris) in {ms7:.2} ms",
        r7.vert_count, r7.face_count, r7.tri_count
    );

    println!("\n=== Rigging & Skinning: LBS vs DQS (Zig SIMD) ===");
    let mut mesh = primitives::make_sculpt_grid(4.0, 4.0, 316, 316); // ~100k vertices
    let vc = mesh.geom.vertex_count();
    mesh.skin.add_bone("root", -1);
    mesh.skin.add_bone("spine", 0);
    mesh.capture_skin_rest_pose();
    for v in 0..vc {
        let t = ((mesh.geom.px[v] + 2.0) * 0.25).clamp(0.0, 1.0);
        SkinData::set_vertex_weight(&mut mesh.attrs, vc, v as u32, 0, 1.0 - t);
        SkinData::set_vertex_weight(&mut mesh.attrs, vc, v as u32, 1, t);
    }

    let mut b1 = BoneMat3x4::IDENTITY;
    b1.ty = 1.0;
    let bones_lbs = [BoneMat3x4::IDENTITY, b1];
    let iters = 100usize;
    let t_lbs = Instant::now();
    for _ in 0..iters {
        black_box(mesh.evaluate_skin_lbs(&bones_lbs));
    }
    let lbs_us = t_lbs.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "  LBS ({vc} verts): {lbs_us:.1} us/frame ({:.1} M-verts/sec)",
        vc as f64 / lbs_us
    );

    let dq1 = DualQuat::from_rotation_translation([0.0, 0.3826834, 0.0, 0.9238795], [0.0, 1.0, 0.0]);
    let bones_dqs = [DualQuat::IDENTITY, dq1];
    let t_dqs = Instant::now();
    for _ in 0..iters {
        black_box(mesh.evaluate_skin_dqs(&bones_dqs));
    }
    let dqs_us = t_dqs.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "  DQS ({vc} verts): {dqs_us:.1} us/frame ({:.1} M-verts/sec)",
        vc as f64 / dqs_us
    );

    println!("\n=== Remeshing (Surface Nets) & Decimation (QEM) ===");
    let mut sphere_vr = primitives::make_icosphere(1.0, 4);
    let t_vr = Instant::now();
    let r_vr = sphere_vr.voxel_remesh(0.05, 2);
    let vr_ms = t_vr.elapsed().as_secs_f64() * 1e3;
    println!(
        "  Surface Nets Voxel Remesh (v=0.05 on 5k-tri sphere): {} verts, {} quads ({} tris) in {vr_ms:.2} ms",
        r_vr.vert_count, r_vr.face_count, r_vr.tri_count
    );

    let mut sphere_dec = primitives::make_icosphere(1.0, 5); // 20,480 tris
    let orig_t = sphere_dec.geom.tri_count();
    let t_dec = Instant::now();
    let r_dec = sphere_dec.decimate_qem(0.25, true);
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    println!(
        "  QEM Decimate ({orig_t} -> {} tris, 75% reduction): {dec_ms:.2} ms",
        r_dec.tri_count
    );

    println!("\n=== Edit Mode Topology Build (Flat-Table HalfEdgeMesh) ===");
    let mut ed1m = primitives::make_sculpt_grid(10.0, 10.0, 1000, 1000);
    let t_ed = Instant::now();
    ed1m.set_mode(MeshMode::Edit);
    let ed1m_ms = t_ed.elapsed().as_secs_f64() * 1e3;
    println!(
        "  1M-vert (2M-tri) Object -> Edit Mode HalfEdgeMesh build: {ed1m_ms:.2} ms ({} edges)",
        ed1m.topo.as_ref().unwrap().live_edge_count()
    );
}

fn bench_uv_paint_and_weights() {
    println!("\n=== UV Engine (Smart Project & Blender 5 SLIM Minimum Stretch) ===");
    let mut uv_sph4 = primitives::make_icosphere(1.0, 4); // 2,562 verts, 5,120 tris
    let t_sm4 = Instant::now();
    let isl_sm4 = uv_sph4.uv_smart_project(66.0f32.to_radians(), 0.02);
    let sm4_ms = t_sm4.elapsed().as_secs_f64() * 1e3;
    println!("  Smart UV Project (5,120-tri sphere, {isl_sm4} islands): {sm4_ms:.2} ms");

    let mut uv_sph5 = primitives::make_icosphere(1.0, 5); // 10,242 verts, 20,480 tris
    let t_sm5 = Instant::now();
    let isl_sm5 = uv_sph5.uv_smart_project(66.0f32.to_radians(), 0.02);
    let sm5_ms = t_sm5.elapsed().as_secs_f64() * 1e3;
    println!("  Smart UV Project (20,480-tri sphere, {isl_sm5} islands): {sm5_ms:.2} ms");

    let mut slim_sph4 = primitives::make_icosphere(1.0, 4); // 5,120 tris
    slim_sph4.set_mode(MeshMode::Edit);
    slim_sph4.uv_auto_seams(35.0);
    let t_slim4 = Instant::now();
    let isl_slim4 = slim_sph4.uv_unwrap_slim(10, 0.02);
    let slim4_ms = t_slim4.elapsed().as_secs_f64() * 1e3;
    println!("  SLIM Minimum-Stretch Unwrap (5,120-tri sphere, 10 iters, {isl_slim4} islands): {slim4_ms:.2} ms");

    let mut slim_sph5 = primitives::make_icosphere(1.0, 5); // 20,480 tris
    slim_sph5.set_mode(MeshMode::Edit);
    slim_sph5.uv_auto_seams(35.0);
    let t_slim5 = Instant::now();
    let isl_slim5 = slim_sph5.uv_unwrap_slim(10, 0.02);
    let slim5_ms = t_slim5.elapsed().as_secs_f64() * 1e3;
    println!("  SLIM Minimum-Stretch Unwrap (20,480-tri sphere, 10 iters, {isl_slim5} islands): {slim5_ms:.2} ms");

    println!("\n=== Vertex Paint & 3D-to-2D UDIM Texture Paint ===");
    let mut vp_mesh = primitives::make_sculpt_grid(10.0, 10.0, 316, 316); // 100K verts
    vp_mesh.set_mode(MeshMode::Sculpt);
    let vp_params = PaintBrushParams {
        kind: PaintBrushKind::Draw,
        blend: PaintBlendMode::Mix,
        falloff: FalloffCurve::Smooth,
        color: [0.9, 0.25, 0.1, 1.0],
        radius: 0.75,
        strength: 0.8,
        symmetry: SymmetryFlags::X,
        ..Default::default()
    };
    let t_vp = Instant::now();
    let mut vp_touched = 0u64;
    for i in 0..50 {
        let x = -3.0 + (i as f32) * 0.12;
        vp_touched += vp_mesh.vertex_paint_dab([x, 0.0, 0.0], [0.0, 1.0, 0.0], [0.12, 0.0, 0.0], vp_params, None) as u64;
    }
    let vp_ms = t_vp.elapsed().as_secs_f64() * 1e3;
    println!("  Vertex Paint (50 PBVH dabs w/ X-sym on 100K mesh): {vp_ms:.2} ms ({:.3} ms/dab, {} touched)", vp_ms / 50.0, vp_touched);

    let t_dirty = Instant::now();
    let dirty_v = vp_mesh.vertex_paint_dirty_colors(0.5, 2, 2.0, 0.5, false);
    let dirty_ms = t_dirty.elapsed().as_secs_f64() * 1e3;
    println!("  Dirty Vertex Colors cavity/AO (100K mesh, 2 blur iters, {dirty_v} verts): {dirty_ms:.2} ms");

    let mut tp_mesh = primitives::make_icosphere(1.0, 4); // 5,120 tris
    tp_mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
    let mut canvas = UdimTextureSet::new_single(1024, 1024, [0.5, 0.5, 0.5, 1.0]);
    let tp_params = PaintBrushParams {
        kind: PaintBrushKind::Draw,
        blend: PaintBlendMode::Mix,
        falloff: FalloffCurve::Smooth,
        color: [0.15, 0.65, 0.95, 1.0],
        radius: 0.35,
        strength: 0.9,
        symmetry: SymmetryFlags::NONE,
        ..Default::default()
    };
    let t_tp = Instant::now();
    let mut texels = 0u64;
    for i in 0..20 {
        let ang = (i as f32) * 0.314159;
        let cx = ang.cos();
        let cz = ang.sin();
        texels += tp_mesh.texture_paint_3d_dab(&mut canvas, [cx, 0.0, cz], [cx, 0.0, cz], tp_params, None) as u64;
    }
    let tp_ms = t_tp.elapsed().as_secs_f64() * 1e3;
    println!("  3D-to-2D Texture Paint (20 dabs on 1024x1024 UDIM, {texels} texels): {tp_ms:.2} ms ({:.3} ms/dab)", tp_ms / 20.0);

    let t_dil = Instant::now();
    tp_mesh.dilate_uv_seams(&mut canvas, 4);
    let dil_ms = t_dil.elapsed().as_secs_f64() * 1e3;
    println!("  UV Seam Bleed Dilation (1024x1024, 4px margin): {dil_ms:.2} ms");

    println!("\n=== Weight Painting (PBVH Auto-Normalize + X-Mirror + Weights Menu) ===");
    let mut wp_mesh = primitives::make_sculpt_grid(10.0, 10.0, 316, 316); // 100K verts
    wp_mesh.set_mode(MeshMode::Sculpt);
    let wp_params = WeightBrushParams {
        kind: WeightBrushKind::Draw,
        blend: WeightBlendMode::Mix,
        falloff: FalloffCurve::Smooth,
        group: 0,
        mirror_group: Some(1),
        target_weight: 0.85,
        radius: 0.75,
        strength: 0.8,
        auto_normalize: true,
        x_mirror: true,
        ..Default::default()
    };
    let t_wp = Instant::now();
    let mut wp_touched = 0u64;
    for i in 0..50 {
        let x = 0.5 + (i as f32) * 0.06;
        wp_touched += wp_mesh.weight_paint_dab([x, 0.0, 0.0], [0.0, 1.0, 0.0], [0.06, 0.0, 0.0], &wp_params) as u64;
    }
    let wp_ms = t_wp.elapsed().as_secs_f64() * 1e3;
    println!("  Weight Paint (50 PBVH dabs w/ Auto-Norm + X-Mirror on 100K mesh): {wp_ms:.2} ms ({:.3} ms/dab, {} touched)", wp_ms / 50.0, wp_touched);

    wp_mesh.geom.ensure_adjacency();
    let t_ws = Instant::now();
    let ws_v = wp_mesh.weight_smooth(0, 0.5, 3, 0.0);
    let ws_ms = t_ws.elapsed().as_secs_f64() * 1e3;
    println!("  Weight Smooth (100K mesh, 3 iterations, {ws_v} verts): {ws_ms:.2} ms");

    let t_wq = Instant::now();
    let wq_v = wp_mesh.weight_quantize(0, 4);
    let wq_ms = t_wq.elapsed().as_secs_f64() * 1e3;
    println!("  Weight Quantize (100K mesh, 4 steps, {wq_v} slots): {wq_ms:.2} ms");

    let t_wl = Instant::now();
    let wl_v = wp_mesh.weight_levels(0, 0.1, 1.2);
    let wl_ms = t_wl.elapsed().as_secs_f64() * 1e3;
    println!("  Weight Levels (100K mesh, {wl_v} slots): {wl_ms:.2} ms");

    let t_wn = Instant::now();
    let wn_v = wp_mesh.weight_normalize_all(None);
    let wn_ms = t_wn.elapsed().as_secs_f64() * 1e3;
    println!("  Weight Normalize All (100K mesh, {wn_v} verts): {wn_ms:.2} ms");

    println!("\n=== Substance Designer Graph, AVX2 Mesh Map Baker & Multi-Layer PBR Stack (512x512) ===");
    let t_bk = Instant::now();
    let maps = dittomesh_core::material_layers::bake_mesh_maps(&mut tp_mesh, 512, 512, 8, 4);
    let bk_ms = t_bk.elapsed().as_secs_f64() * 1e3;
    println!("  AVX2 Mesh Map Baker (512x512, all 7 maps w/ 8-ray AO + 4px dilation): {bk_ms:.2} ms");

    let mut stack = dittomesh_core::MaterialLayerStack::new(512, 512);
    stack.set_mesh_maps(maps);
    let mut graph = dittomesh_core::MaterialGraph::new("Steel");
    let n_tile = graph.add_node("Tiles", dittomesh_core::GraphNodeOp::TileGenerator {
        cols: 6, rows: 6, offset_row: 0.5, gap_x: 0.04, gap_y: 0.04, bevel: 0.08,
        luminance_random: 0.2, slope_random: 0.08, seed: 1,
    });
    let n_fbm = graph.add_node("Fbm", dittomesh_core::GraphNodeOp::FbmNoise { scale: 6, octaves: 4, persistence: 0.5, ridged: false, seed: 2 });
    let n_sb = graph.add_node("SlopeBlur", dittomesh_core::GraphNodeOp::SlopeBlur {
        input: n_tile, slope: n_fbm, intensity: 0.5, samples: 6, mode: dittomesh_core::SlopeBlurMode::Min,
    });
    let n_nrm = graph.add_node("H2N", dittomesh_core::GraphNodeOp::HeightToNormal { input: n_sb, strength: 2.0 });
    graph.out_base_color = Some(n_sb);
    graph.out_height = Some(n_sb);
    graph.out_normal = Some(n_nrm);
    stack.add_procedural_layer("BaseSteel", graph);
    let wear = stack.add_fill_layer("EdgeWear", [0.88, 0.90, 0.94, 1.0], 0.95, 0.2, 0.65);
    stack.get_layer_mut(wear).unwrap().mask.push_effect(
        dittomesh_core::MaskEffectOp::CurvatureGenerator { balance: 0.55, contrast: 0.7, invert: false, grunge_amount: 0.25, grunge_scale: 6.0, seed: 3 },
        dittomesh_core::LayerBlendMode::Normal,
        1.0,
    );
    let paint_l = stack.add_paint_layer("Decals");
    let t_full_m = Instant::now();
    stack.evaluate_full();
    let full_m_ms = t_full_m.elapsed().as_secs_f64() * 1e3;
    println!("  Multi-Layer PBR + Substance Graph Full Eval (512x512, 3 layers + Smart Mask + RNM): {full_m_ms:.2} ms");

    let t_dab_m = Instant::now();
    stack.paint_3d_dab(&tp_mesh, paint_l, [1.0, 0.0, 0.0], dittomesh_core::MultiChannelBrush {
        base_color: [0.05, 0.85, 0.95, 1.0],
        metallic: 0.1,
        roughness: 0.2,
        height: 0.8,
        radius: 0.25,
        strength: 1.0,
        ..Default::default()
    });
    stack.evaluate_dirty();
    let dab_m_ms = t_dab_m.elapsed().as_secs_f64() * 1e3;
    println!("  Interactive 3D Multi-Channel Paint Dab + Dirty-Rect Composite (512x512): {dab_m_ms:.2} ms");

    println!("\n=== Selection & Topological Traversal (100K-Quad Grid = 100,489 verts / 100K faces / 200K edges) ===");
    let mut sel_mesh = primitives::make_grid(10.0, 10.0, 316, 316);
    sel_mesh.ensure_topology();
    let t_s1 = Instant::now();
    let rim_cnt = sel_mesh.select_by_trait(dittomesh_core::SelectTraitKind::BoundaryRim, 0.0);
    let s1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
    println!("  Select By Trait (BoundaryRim, 200K edges -> {rim_cnt} rim): {s1_ms:.3} ms");

    sel_mesh.select_all(dittomesh_core::SelectionDomain::Face, false);
    for r in 100..200 { for c in 100..200 { sel_mesh.attrs.face_select.set(r * 316 + c, true); } }
    let t_s2 = Instant::now();
    let bnd_e = sel_mesh.convert_selection(dittomesh_core::SelectionDomain::Face, dittomesh_core::SelectionDomain::Edge, dittomesh_core::SelectConvertMode::BoundaryOnly);
    let s2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
    println!("  Mode Switch Face->Edge Boundary Rim (10K selected faces -> {bnd_e} rim edges): {s2_ms:.3} ms");

    let t_s3 = Instant::now();
    let grow_f = sel_mesh.select_more(dittomesh_core::SelectionDomain::Face, false);
    let s3_ms = t_s3.elapsed().as_secs_f64() * 1e3;
    println!("  Select More (Face domain, 100K faces -> {grow_f} selected): {s3_ms:.3} ms");

    let t_s4 = Instant::now();
    let flat_f = sel_mesh.select_linked_flat_faces(0, 5.0f32.to_radians(), true);
    let s4_ms = t_s4.elapsed().as_secs_f64() * 1e3;
    println!("  Select Linked Flat / Coplanar Faces (100K quads -> {flat_f} coplanar): {s4_ms:.3} ms");

    sel_mesh.select_all(dittomesh_core::SelectionDomain::Face, false);
    sel_mesh.attrs.face_select.set(0, true);
    let t_s5 = Instant::now();
    let sim_f = sel_mesh.select_similar(dittomesh_core::SelectionDomain::Face, dittomesh_core::SelectSimilarKind::FaceArea, dittomesh_core::CompareOp::Equal, 0.01);
    let s5_ms = t_s5.elapsed().as_secs_f64() * 1e3;
    println!("  Select Similar FaceArea (100K quads -> {sim_f} matched): {s5_ms:.3} ms");

    let mid_edge = (sel_mesh.topo.as_ref().unwrap().edge_v0.len() / 2) as u32;
    sel_mesh.select_all(dittomesh_core::SelectionDomain::Edge, false);
    let t_s6 = Instant::now();
    let chain_len = sel_mesh.select_edge_chain(mid_edge, 20.0f32.to_radians(), false, false, false).len();
    let s6_ms = t_s6.elapsed().as_secs_f64() * 1e3;
    println!("  Smooth Chain Select (200K edges -> {chain_len}-edge chain): {s6_ms:.3} ms");

    println!("\n=== First-Class Planar Split & Infinite-Line / Ray Operations ===");
    let mut hi_sph = primitives::make_icosphere(1.0, 5); // 20,480 tris
    hi_sph.ensure_ray_bvh();
    let t_ps = Instant::now();
    let (h_pos, h_neg) = hi_sph.planar_split([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], true);
    let ps_ms = t_ps.elapsed().as_secs_f64() * 1e3;
    println!("  Watertight Ear-Clipped Planar Split (20.5K tris -> {} + {} tris): {ps_ms:.3} ms", h_pos.geom.tri_count(), h_neg.geom.tri_count());

    let t_il = Instant::now();
    let mut il_hits = 0usize;
    for i in 0..1000u32 {
        let a = (i as f32 / 1000.0) * std::f32::consts::TAU;
        il_hits += hi_sph.infinite_line_intersect(dittomesh_core::InfiniteLine::new([0.0, 0.0, 0.0], [a.cos(), 0.25, a.sin()])).len();
    }
    let il_ms = t_il.elapsed().as_secs_f64() * 1e3;
    println!("  Infinite-Line All-Hits Intersect (1,000 lines vs 20.5K tris, {il_hits} hits): {il_ms:.3} ms ({:.2} us/line)", il_ms * 1000.0 / 1000.0);

    let t_cl = Instant::now();
    let cl = hi_sph.closest_point_to_line(dittomesh_core::InfiniteLine::new([2.5, 0.0, 0.0], [0.0, 1.0, 0.0])).unwrap();
    let cl_ms = t_cl.elapsed().as_secs_f64() * 1e3;
    println!("  Closest-Point-to-Line (16-core exact vs 20.5K tris, d={:.4}): {cl_ms:.3} ms", cl.distance);

    println!("\n=== Calculate Normals & Blender 5.3 Menu Algorithms (100K Mesh) ===");
    let mut nrm_mesh = primitives::make_sculpt_grid(10.0, 10.0, 316, 316); // 100K verts, 200K tris
    let t_ncold = Instant::now();
    nrm_mesh.geom.recompute_normals_full();
    let ncold_ms = t_ncold.elapsed().as_secs_f64() * 1e3;
    println!("  Calculate Smooth Normals (cold scatter Zig SIMD, 100K verts / 200K tris): {ncold_ms:.3} ms");

    let t_wnrm = Instant::now();
    nrm_mesh.compute_weighted_normals(dittomesh_core::WeightedNormalMode::AreaAndAngle, 1.0);
    let wnrm_ms = t_wnrm.elapsed().as_secs_f64() * 1e3;
    println!("  Calculate Weighted Normals (Area*Angle, 100K verts / 200K tris): {wnrm_ms:.3} ms");

    let mut recalc_sph = primitives::make_icosphere(1.0, 5); // 20.5K tris watertight
    let t_recalc = Instant::now();
    recalc_sph.recalculate_normals_outside();
    let recalc_ms = t_recalc.elapsed().as_secs_f64() * 1e3;
    println!("  Recalculate Normals Outside (Shift+N, 20.5K tris): {recalc_ms:.3} ms");

    let t_plan = Instant::now();
    sel_mesh.make_planar_faces(0.5, 2);
    let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;
    println!("  Clean Up: Make Planar Faces (100K quads, 2 iters): {plan_ms:.3} ms");

    let t_sym = Instant::now();
    let sym_cnt = nrm_mesh.snap_to_symmetry(0, 0.02, 1.0, false);
    let sym_ms = t_sym.elapsed().as_secs_f64() * 1e3;
    println!("  Snap to Symmetry (100K verts -> {sym_cnt} snapped): {sym_ms:.3} ms");

    let t_beau = Instant::now();
    let bflips = hi_sph.beautify_fill(45.0f32.to_radians(), 2);
    let beau_ms = t_beau.elapsed().as_secs_f64() * 1e3;
    println!("  Face -> Beautify Fill (Delaunay edge flip, 20.5K tris, {bflips} flips): {beau_ms:.3} ms");
}

fn bench_codecs_animation_geonodes_and_physics() {
    use dittomesh_core::{
        ClothParams, ClothSim, Collider, ColorDepth, FCurve, GeoNodeGraph, GeoNodeOp,
        NlaBlendMode, NlaStack, NlaStrip, PbrTextureSet, RigidBody, RigidBodyWorld, Skeleton,
        Tex2D, image_io, io_scene,
    };
    println!("\n=== Image/EXR Codecs, glTF/USD/FBX, F-Curve/NLA, GeoNodes & Physics ===");

    // 1. 1K (1024x1024) PNG 16-bit & OpenEXR f16/f32 Multi-Channel PBR Codecs
    let tex1k = Tex2D::new(1024, 1024, [0.4, 0.7, 1.5, 1.0]);
    let t0 = Instant::now();
    let png16 = image_io::encode_png(&tex1k, true, false);
    let png_enc_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let dec_png = image_io::decode_png(&png16, false).unwrap();
    let png_dec_ms = t1.elapsed().as_secs_f64() * 1e3;
    println!("  1K 16-bit PNG encode / decode ({}x{}, {:.2} MB): {png_enc_ms:.2} ms / {png_dec_ms:.2} ms", dec_png.width, dec_png.height, png16.len() as f64 / 1e6);

    let mut pbr512 = PbrTextureSet::new(512, 512);
    pbr512.custom.insert("subsurface".into(), Tex2D::new(512, 512, [2.0, 0.3, 0.1, 1.0]));
    let t2 = Instant::now();
    let exr = image_io::encode_exr_pbr_set(&pbr512, ColorDepth::F16Half);
    let exr_enc_ms = t2.elapsed().as_secs_f64() * 1e3;
    let t3 = Instant::now();
    let (_, _, chs) = image_io::decode_exr_channels(&exr).unwrap();
    let exr_dec_ms = t3.elapsed().as_secs_f64() * 1e3;
    println!("  512x512 Multi-Channel OpenEXR f16 ({} channels, {:.2} MB): {exr_enc_ms:.2} ms / {exr_dec_ms:.2} ms", chs.len(), exr.len() as f64 / 1e6);

    // 2. glTF 2.0 GLB full Mesh + Skeleton export + import (20.5K tris)
    let mut sph = primitives::make_icosphere(1.0, 5);
    let mut skel = Skeleton::new("BenchRig");
    let r = skel.add_bone("Root", None, [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], 0.0);
    let _t = skel.add_bone("Top", Some(r), [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0);
    skel.compute_envelope_weights(&sph.geom, &mut sph.attrs);
    let t4 = Instant::now();
    let glb = io_scene::export_glb_scene(&sph, Some(&skel), &[]);
    let glb_exp_ms = t4.elapsed().as_secs_f64() * 1e3;
    let t5 = Instant::now();
    let asset = io_scene::import_glb_scene(&glb).unwrap();
    let glb_imp_ms = t5.elapsed().as_secs_f64() * 1e3;
    println!("  glTF 2.0 .glb Export / Import (20.5K tris + Skeleton, {:.2} MB): {glb_exp_ms:.2} ms / {glb_imp_ms:.2} ms (verts={})", glb.len() as f64 / 1e6, asset.mesh.geom.vertex_count());

    // 3. Bezier F-Curve + Multi-Track NLA Evaluation (10,000 samples)
    let mut nla = NlaStack::new();
    let tr = nla.add_track("Main");
    let mut fc = FCurve::new("ch", 0);
    fc.add_bezier(0.0, 0.0);
    fc.add_bezier(30.0, 1.0);
    fc.add_bezier(60.0, 0.2);
    let mut strip = NlaStrip::new("S", 0.0, 60.0);
    strip.blend_mode = NlaBlendMode::Replace;
    strip.fcurves.push(fc);
    nla.tracks[tr].strips.push(strip);
    let t6 = Instant::now();
    let mut acc = 0.0f32;
    for i in 0..10_000 {
        let m = nla.evaluate_fcurves((i % 600) as f32 * 0.1);
        acc += m.get("ch").copied().unwrap_or(0.0);
    }
    let nla_ms = t6.elapsed().as_secs_f64() * 1e3;
    println!("  Bezier F-Curve + NLA (10,000 evals, sum={acc:.1}): {nla_ms:.2} ms ({:.2} us/eval)", nla_ms * 1000.0 / 10_000.0);

    // 4. Geometry Nodes DAG: 20.5K-tri Displaced Sphere -> 1,000 Poisson Points -> 1,000 Realized Cubes!
    let mut gg = GeoNodeGraph::new();
    let base = gg.add_node(GeoNodeOp::PrimitiveIcosphere { radius: 4.0, subdivisions: 4 });
    let noisy = gg.add_node(GeoNodeOp::SetPositionNoise { input: base, scale: 0.8, amplitude: 0.2, octaves: 3, seed: 7, along_normal: true });
    let pts = gg.add_node(GeoNodeOp::DistributePointsOnFaces { input: noisy, count: 1000, min_distance: 0.25, seed: 42 });
    let cube = gg.add_node(GeoNodeOp::PrimitiveCube { size: 0.12 });
    let inst = gg.add_node(GeoNodeOp::InstanceOnPoints { points: pts, instance: cube, align_to_normal: true, scale_min: 0.7, scale_max: 1.3, random_yaw: true, seed: 9 });
    gg.set_output(inst);
    let t7 = Instant::now();
    let out_geo = gg.evaluate_output().unwrap();
    let geo_ms = t7.elapsed().as_secs_f64() * 1e3;
    println!("  Geometry Nodes (Poisson scatter + realize {} tris): {geo_ms:.2} ms", out_geo.geom.tri_count());

    // 5. XPBD Cloth (40x40 = 1,681 verts, 4 substeps) & RigidBodyWorld (64 bodies, 4 substeps)
    let mut cloth_m = primitives::make_grid(2.0, 2.0, 40, 40);
    for y in &mut cloth_m.geom.py { *y += 1.2; }
    let mut cloth = ClothSim::from_mesh(&cloth_m, ClothParams::default());
    let col = [Collider::Sphere { center: [0.0, 0.0, 0.0], radius: 0.65, friction: 0.4 }];
    let t8 = Instant::now();
    for _ in 0..10 {
        cloth.step(&mut cloth_m, &col, 1.0 / 60.0, 4);
    }
    let cloth_frame_ms = t8.elapsed().as_secs_f64() * 1e3 / 10.0;
    println!("  XPBD Cloth (40x40 = 1,681 verts, 4 substeps + sphere collider): {cloth_frame_ms:.3} ms / frame");

    let mut rw = RigidBodyWorld::new();
    for i in 0..64 {
        let x = (i % 8) as f32 * 1.1 - 3.85;
        let z = (i / 8) as f32 * 1.1 - 3.85;
        rw.add_body(RigidBody::new_sphere([x, 1.5 + (i % 4) as f32 * 0.6, z], 0.4, 1.0, 0.5, 0.4));
    }
    let t9 = Instant::now();
    for _ in 0..60 {
        rw.step(1.0 / 60.0, 4);
    }
    let rigid_frame_ms = t9.elapsed().as_secs_f64() * 1e3 / 60.0;
    println!("  RigidBodyWorld (64 dynamic spheres, 4 substeps): {rigid_frame_ms:.3} ms / frame");

    // 6. Binary FBX 7.4, Hair Groom/XPBD, 3D Smoke Grid, FLIP Liquid & Grease Pencil v3
    let t10 = Instant::now();
    let fbx_b = io_scene::export_fbx_binary(&sph, Some(&skel));
    let fbx_exp_ms = t10.elapsed().as_secs_f64() * 1e3;
    let t11 = Instant::now();
    let fbx_imp = io_scene::import_fbx_binary(&fbx_b).unwrap();
    let fbx_imp_ms = t11.elapsed().as_secs_f64() * 1e3;
    println!("  Binary FBX 7.4 Export / Import (20.5K tris + Skeleton, {:.2} MB): {fbx_exp_ms:.2} ms / {fbx_imp_ms:.2} ms (verts={})", fbx_b.len() as f64 / 1e6, fbx_imp.mesh.geom.vertex_count());

    let mut hair = dittomesh_core::HairGroom::scatter_on_mesh(&sph, 500, 8, 0.5, 0.01, 0.002, 7);
    let t12 = Instant::now();
    for _ in 0..10 {
        hair.step_physics(&[], [0.0, -9.81, 0.0], [1.5, 0.0, 0.0], 0.25, 0.04, 1.0 / 60.0, 4);
    }
    let hair_ms = t12.elapsed().as_secs_f64() * 1e3 / 10.0;
    println!("  XPBD Hair Dynamics (500 strands x 8 pts = 4,000 nodes, 4 substeps): {hair_ms:.3} ms / frame");

    let mut smoke = dittomesh_core::SmokeGrid3D::new(24, 32, 24);
    smoke.add_sphere_emitter([0.5, 0.25, 0.5], 0.15, 2.0, 3.0, [0.0, 0.4, 0.0]);
    let t13 = Instant::now();
    for _ in 0..5 {
        smoke.step(0.05, 10);
    }
    let smoke_ms = t13.elapsed().as_secs_f64() * 1e3 / 5.0;
    println!("  3D Navier-Stokes Smoke Grid (24x32x24 = 18.4K voxels, 10 proj iters): {smoke_ms:.3} ms / frame");

    let mut flip = dittomesh_core::FlipLiquidSim::new(16, 16, 16, [0.0; 3], [2.0; 3]);
    flip.emit_block([0.4, 0.8, 0.4], [1.6, 1.6, 1.6], 0.12);
    let n_part = flip.positions.len();
    let t14 = Instant::now();
    for _ in 0..5 {
        flip.step(1.0 / 60.0, 0.9, 10);
    }
    let flip_ms = t14.elapsed().as_secs_f64() * 1e3 / 5.0;
    println!("  3D FLIP/PIC Liquid ({n_part} particles on 16^3 grid): {flip_ms:.3} ms / frame");
}

fn bench_frontend_edit_rigging_and_booleans() {
    use dittomesh_core::{
        BooleanOp, DataTransferFlags, EditOverlayCache, EditTransformSession, FalloffCurve,
        KeyframeInterp, MiterMode, NlaStack, NlaStrip, RigAction, RigidBody, RigidBodyWorld,
        Scene, SelectOpMode, SelectionDomain, Skeleton, boolean, dual_mesh,
        select_in_screen_box, transfer_mesh_data,
    };

    println!("\n=== Frontend Interactive Editing, Booleans, Full Rig Frame & Viewport Benchmarks ===");

    // 1. 1M-Vertex Edit Mode Gizmo Drag (O(touched) normals + partial GPU upload!)
    let mut big = primitives::make_sculpt_grid(10.0, 10.0, 1000, 1000);
    big.geom.ensure_vert_tris();
    big.sync_moonshine_render_buffer();
    big.clear_gpu_dirty_ranges();
    big.attrs.vert_select.resize(big.geom.vertex_count(), false);
    for i in 500_000..500_100 {
        big.attrs.vert_select.set(i, true);
    }
    let mut sess = EditTransformSession::default();
    sess.begin(&big);
    let mut drag_ms_total = 0.0f64;
    let mut dirty_cnt_sum = 0usize;
    for step in 1..=20 {
        let dy = step as f32 * 0.01;
        let m: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, dy, 0.0, 1.0,
        ];
        let t = Instant::now();
        sess.update(&mut big, &m);
        big.sync_moonshine_render_buffer();
        drag_ms_total += t.elapsed().as_secs_f64() * 1e3;
        dirty_cnt_sum += big.dirty.gpu_dirty_ranges().len();
        big.clear_gpu_dirty_ranges();
    }
    sess.end(&mut big);
    println!(
        "  1M-Vert Edit Gizmo Drag (100 verts, O(touched) normals + GPU pack): {:.3} ms / frame (avg {} dirty ranges)",
        drag_ms_total / 20.0,
        dirty_cnt_sum / 20
    );

    // 2. 100K-Vertex Proportional Edit (Spatial-Hash O(S + N_local))
    let mut prop_m = primitives::make_sculpt_grid(10.0, 10.0, 316, 316);
    prop_m.geom.ensure_vert_tris();
    prop_m.attrs.vert_select.resize(prop_m.geom.vertex_count(), false);
    for i in 48_000..49_000 {
        prop_m.attrs.vert_select.set(i, true);
    }
    let t_prop = Instant::now();
    let prop_moved = prop_m.proportional_translate([0.0, 0.25, 0.0], 0.8, FalloffCurve::Smooth, false);
    let prop_ms = t_prop.elapsed().as_secs_f64() * 1e3;
    println!("  100K-Vert Proportional Edit (1,000 selected, r=0.8 spatial-hash): {prop_ms:.3} ms ({prop_moved} verts moved)");

    // 3. Edit Mode Modeling Ops (Extrude, Inset, Bevel 5.2, Loop Cut, Merge-by-Distance)
    let mut ed_grid = primitives::make_grid(4.0, 4.0, 64, 64);
    ed_grid.ensure_topology();
    let fc = ed_grid.topo.as_ref().unwrap().face_alive.len();
    ed_grid.attrs.face_select.resize(fc, false);
    for f in 100..356 {
        if f < fc { ed_grid.attrs.face_select.set(f, true); }
    }
    let t_ext = Instant::now();
    let ext_r = ed_grid.extrude_selected_faces([0.0, 0.2, 0.0], 0.0);
    let ext_ms = t_ext.elapsed().as_secs_f64() * 1e3;
    let t_ins = Instant::now();
    let ins_r = ed_grid.inset_selected_faces(0.02, 0.01);
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1e3;

    let mut bev_m = primitives::make_grid(4.0, 4.0, 32, 32);
    bev_m.ensure_topology();
    let ec = bev_m.topo.as_ref().unwrap().edge_alive.len();
    bev_m.attrs.edge_select.resize(ec, false);
    for e in 100..356 {
        if e < ec { bev_m.attrs.edge_select.set(e, true); }
    }
    let t_bev = Instant::now();
    let bev_r = bev_m.bevel_edges_b5(0.02, 2, 0.5, true, 0.0, false, MiterMode::Sharp);
    let bev_ms = t_bev.elapsed().as_secs_f64() * 1e3;

    let mut lc_m = primitives::make_grid(4.0, 4.0, 64, 64);
    lc_m.ensure_topology();
    let t_lc = Instant::now();
    let lc_r = lc_m.loop_cut(100, 0.0);
    let lc_ms = t_lc.elapsed().as_secs_f64() * 1e3;

    let mut mbd_m = primitives::make_grid(10.0, 10.0, 316, 316);
    mbd_m.ensure_topology();
    let t_mbd = Instant::now();
    let mbd_r = mbd_m.merge_vertices_by_distance(0.035);
    let mbd_ms = t_mbd.elapsed().as_secs_f64() * 1e3;
    println!("  Edit Mode Ops: Extrude(256f)={ext_ms:.2}ms ({}f), Inset(256f)={ins_ms:.2}ms ({}f), Bevel5.2(256e,2seg)={bev_ms:.2}ms ({}f), LoopCut(64x64)={lc_ms:.2}ms ({}f), MergeByDist(100Kv->{})={mbd_ms:.2}ms",
        ext_r.face_count, ins_r.face_count, bev_r.face_count, lc_r.face_count, mbd_r.vert_count);

    // 4. Manifold Booleans (Union & Difference on 2x 5,120-tri spheres)
    let mut sph_a = primitives::make_icosphere(1.0, 4);
    let mut sph_a2 = sph_a.clone();
    let mut sph_b = primitives::make_icosphere(1.0, 4);
    for x in &mut sph_b.geom.px { *x += 0.7; }
    let t_bu = Instant::now();
    boolean::mesh_boolean(&mut sph_a.geom, &mut sph_a.topo, &mut sph_a.attrs, &mut sph_a.pbvh, &mut sph_a.dirty, None, &sph_b.geom, BooleanOp::Union);
    let bu_ms = t_bu.elapsed().as_secs_f64() * 1e3;
    let t_bd = Instant::now();
    boolean::mesh_boolean(&mut sph_a2.geom, &mut sph_a2.topo, &mut sph_a2.attrs, &mut sph_a2.pbvh, &mut sph_a2.dirty, None, &sph_b.geom, BooleanOp::Difference);
    let bd_ms = t_bd.elapsed().as_secs_f64() * 1e3;
    println!("  Manifold Boolean (2x 5,120-tri spheres): Union={bu_ms:.2} ms ({} tris), Difference={bd_ms:.2} ms ({} tris)",
        sph_a.geom.tri_count(), sph_a2.geom.tri_count());

    // 5. 20-Bone Geodesic Bone Heat + Full 60-Bone Animated Character Frame Budget!
    let mut char_m = primitives::make_icosphere(1.5, 5); // 10,242 verts / 20,480 tris
    let mut heat_skel = Skeleton::new("HeatRig20");
    let mut parent = None;
    for i in 0..20 {
        let y0 = -1.5 + i as f32 * 0.15;
        let b = heat_skel.add_bone(format!("Bone_{i}"), parent, [0.0, y0, 0.0], [0.0, y0 + 0.15, 0.0], 0.0);
        parent = Some(b);
    }
    let t_heat = Instant::now();
    heat_skel.compute_heat_weights(&mut char_m.geom, &mut char_m.attrs, 6);
    let heat_ms = t_heat.elapsed().as_secs_f64() * 1e3;
    println!("  Geodesic Bone Heat (20 bones on 20.5K-tri mesh): {heat_ms:.2} ms");

    let mut skel60 = Skeleton::new("HeroRig60");
    let mut p60 = None;
    for i in 0..60 {
        let y0 = -1.5 + (i % 15) as f32 * 0.2;
        let x0 = ((i / 15) as f32 - 1.5) * 0.3;
        let b = skel60.add_bone(format!("B_{i}"), p60, [x0, y0, 0.0], [x0, y0 + 0.2, 0.0], 0.0);
        p60 = if i % 15 == 14 { None } else { Some(b) };
    }
    skel60.compute_envelope_weights(&char_m.geom, &mut char_m.attrs);
    char_m.capture_skin_rest_pose();
    let mut act = RigAction::new("RunCycle");
    for b in 0..60u16 {
        for k in 0..10 {
            let t = k as f32 * 5.0;
            let ang = (t * 0.1 + b as f32 * 0.05).sin() * 0.25;
            act.add_keyframe(t, b, [0.0, 0.0, 0.0], [0.0, 0.0, (ang * 0.5).sin(), (ang * 0.5).cos()], [1.0; 3], KeyframeInterp::Linear);
        }
    }
    let mut nla = NlaStack::new();
    let tr = nla.add_track("Base");
    let mut st = NlaStrip::new("Run", 0.0, 50.0);
    st.rig_action = Some(act);
    nla.tracks[tr].strips.push(st);
    let (mut t_nla, mut t_eval, mut t_skin, mut t_nrm, mut t_gpu) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for f in 0..20 {
        let frame = f as f32 * 2.0 + 1.0;
        let a = Instant::now();
        nla.apply_to_skeleton(frame, &mut skel60);
        let b = Instant::now();
        let pose = skel60.evaluate();
        let c = Instant::now();
        char_m.evaluate_skin_dqs(&pose.skin_dqs);
        let d = Instant::now();
        char_m.geom.recompute_normals_full();
        let e = Instant::now();
        char_m.dirty.mark_all_dirty(char_m.geom.vertex_count() as u32);
        char_m.sync_moonshine_render_buffer();
        char_m.clear_gpu_dirty_ranges();
        let end = Instant::now();
        t_nla += (b - a).as_secs_f64() * 1e3;
        t_eval += (c - b).as_secs_f64() * 1e3;
        t_skin += (d - c).as_secs_f64() * 1e3;
        t_nrm += (e - d).as_secs_f64() * 1e3;
        t_gpu += (end - e).as_secs_f64() * 1e3;
    }
    let total_rig = (t_nla + t_eval + t_skin + t_nrm + t_gpu) / 20.0;
    println!("  Full 60-Bone Character Frame (20.5K tris): {total_rig:.3} ms total (NLA={:.3} + Eval={:.3} + DQS={:.3} + Normals={:.3} + GPU48B={:.3} ms)",
        t_nla / 20.0, t_eval / 20.0, t_skin / 20.0, t_nrm / 20.0, t_gpu / 20.0);

    // 6. Cross-Topology Data Transfer & Dual Mesh (20.5K tris)
    let mut src_dt = primitives::make_icosphere(1.0, 5);
    src_dt.uv_smart_project(1.15, 0.02);
    let mut dst_dt = primitives::make_icosphere(1.0, 5);
    let t_dt = Instant::now();
    let xferred = transfer_mesh_data(&src_dt, &mut dst_dt, DataTransferFlags::ALL, None);
    let dt_ms = t_dt.elapsed().as_secs_f64() * 1e3;
    let t_dual = Instant::now();
    let dual_m = dual_mesh(&src_dt);
    let dual_ms = t_dual.elapsed().as_secs_f64() * 1e3;
    println!("  Data Transfer (20.5K -> 20.5K tris): {dt_ms:.2} ms ({xferred} verts) | Dual Mesh (20.5K tris): {dual_ms:.2} ms ({} verts)", dual_m.geom.vertex_count());

    // 7. 500-Body Spatial-Hash RigidBodyWorld
    let mut rw500 = RigidBodyWorld::new();
    for i in 0..500 {
        let gx = (i % 10) as f32 * 0.7 - 3.5;
        let gy = 0.6 + ((i / 100) as f32) * 0.75;
        let gz = ((i / 10) % 10) as f32 * 0.7 - 3.5;
        rw500.add_body(RigidBody::new_sphere([gx, gy, gz], 0.3, 1.0, 0.3, 0.5));
    }
    let t_rb500 = Instant::now();
    for _ in 0..10 {
        rw500.step(1.0 / 60.0, 4);
    }
    let rb500_ms = t_rb500.elapsed().as_secs_f64() * 1e3 / 10.0;
    println!("  500-Body RigidBodyWorld (Spatial-Hash Broadphase, 4 substeps): {rb500_ms:.3} ms / frame");

    // 8. Viewport Screen-Space Box Select (100K verts, xray=true & xray=false), Multi-Object Scene Raycast, Edit Overlay Cache Sync
    let mut pick_m = primitives::make_sculpt_grid(4.0, 4.0, 316, 316);
    pick_m.ensure_ray_bvh();
    // Simple orthographic view_proj viewing from +Y down onto XZ
    let vp_ortho: [f32; 16] = [
        0.5, 0.0, 0.0, 0.0,
        0.0, 0.0, -0.1, 0.0,
        0.0, 0.5, 0.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let t_bx_x = Instant::now();
    let cnt_x = select_in_screen_box(&mut pick_m, &vp_ortho, SelectionDomain::Vertex, [-0.5, -0.5], [0.5, 0.5], SelectOpMode::Replace, true);
    let bx_x_ms = t_bx_x.elapsed().as_secs_f64() * 1e3;
    let t_bx_occ = Instant::now();
    let cnt_occ = select_in_screen_box(&mut pick_m, &vp_ortho, SelectionDomain::Vertex, [-0.5, -0.5], [0.5, 0.5], SelectOpMode::Replace, false);
    let bx_occ_ms = t_bx_occ.elapsed().as_secs_f64() * 1e3;

    let mut scene = Scene::new();
    for i in 0..10 {
        let mut sm = primitives::make_icosphere(1.0, 5); // 20.5K tris each -> 205K tris total!
        sm.transform[12] = i as f32 * 3.0;
        sm.ensure_ray_bvh();
        scene.add_mesh(sm);
    }
    let t_sray = Instant::now();
    let mut s_hits = 0u32;
    for r in 0..1000 {
        let x = (r % 10) as f32 * 3.0 + ((r / 10) as f32 * 0.01 - 0.5);
        if scene.raycast_scene([x, 0.0, 5.0], [0.0, 0.0, -1.0], 50.0).is_some() {
            s_hits += 1;
        }
    }
    let sray_us = t_sray.elapsed().as_secs_f64() * 1e6 / 1000.0;

    let mut ov_m = primitives::make_grid(4.0, 4.0, 316, 316);
    ov_m.ensure_topology();
    let mut ov_cache = EditOverlayCache::default();
    let t_ov_cold = Instant::now();
    ov_cache.sync(&ov_m);
    let ov_cold_ms = t_ov_cold.elapsed().as_secs_f64() * 1e3;
    let t_ov_hot = Instant::now();
    for _ in 0..1000 {
        ov_cache.sync(&ov_m);
    }
    let ov_hot_us = t_ov_hot.elapsed().as_secs_f64() * 1e6 / 1000.0;
    black_box(ov_cache.edge_flags.len());
    println!("  Viewport Box Select (100Kv): xray={bx_x_ms:.3} ms ({cnt_x}v), occluded={bx_occ_ms:.3} ms ({cnt_occ}v)");
    println!("  Multi-Object Scene Raycast (10x 20.5K-tri meshes = 205K tris): {sray_us:.2} us / ray ({s_hits}/1000 hits)");
    println!("  EditOverlayCache Sync (100Kv / {} edges): cold={ov_cold_ms:.2} ms, cached={ov_hot_us:.3} us / frame", ov_cache.edge_flags.len());
}

fn main() {
    println!(
        "dittomesh Benchmark Suite (Rust + Zig AVX2/SIMD, ABI v{}, threads={})",
        dittomesh_core::zig_abi_version(),
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
    );
    bench_sculpt_scale("100K-Vertex Sculpt Mesh", 316, 316);
    bench_sculpt_scale("1M-Vertex Sculpt Mesh", 1000, 1000);
    bench_sculpt_scale("4M-Vertex Sculpt Mesh", 2000, 2000);
    bench_subdivision_and_skinning();
    bench_uv_paint_and_weights();
    bench_codecs_animation_geonodes_and_physics();
    bench_frontend_edit_rigging_and_booleans();
}
