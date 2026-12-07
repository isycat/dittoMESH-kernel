//! Comprehensive performance benchmark suite for `dittomesh` (Rust + Zig AVX2/SIMD).

use std::hint::black_box;
use std::time::Instant;

use dittomesh_core::{
    BoneMat3x4, BrushKind, BrushParams, DualQuat, FalloffCurve, MeshMode, SkinData, SymmetryFlags,
    primitives,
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
}
