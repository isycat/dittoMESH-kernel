//! Times what a dynamic topology stroke costs after the kernel has changed the mesh: bringing the
//! render copy up to date and sending it to the GPU, step by step, next to the ray pick that finds the
//! brush position, the refine and the dab.
//!
//! `cargo run --release -p dittomesh-gpu --example dyntopo_sync -- <0 quad sphere | 1 icosphere | 2 icosphere with UV seams> <subdivisions> [steps] [radius in hundredths] [detail in ten-thousandths]`

use std::time::Instant;

use dittomesh_core::sculpt::{BrushKind, BrushParams, FalloffCurve};
use dittomesh_core::{MeshMode, Scene, primitives};
use dittomesh_gpu::GpuViewport;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn quantiles(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[(v.len() * 95 / 100).min(v.len() - 1)])
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (kind, subdivisions, steps) = (arg(0, 1), arg(1, 7), arg(2, 120) as usize);
    let (radius, detail) = (arg(3, 15) as f32 / 100.0, arg(4, 60) as f32 / 10_000.0);

    let mut gpu = GpuViewport::new().expect("a Vulkan, Metal or DirectX adapter");
    let mut scene = Scene::new();
    let mut sphere = if kind == 0 { primitives::make_quad_sphere(1.0, subdivisions) } else { primitives::make_icosphere(1.0, subdivisions) };
    if kind == 2 {
        // UV seams, as on any mesh that was unwrapped for painting.
        sphere.uv_project_box(1.0);
    }
    sphere.geom.recompute_normals_full();
    sphere.set_mode(MeshMode::Sculpt);
    sphere.ensure_pbvh(true);
    let mesh_id = scene.add_mesh(sphere);
    gpu.sync_mesh(&mut scene, mesh_id);
    let before = gpu.stats();

    let brush = BrushParams { kind: BrushKind::Draw, radius, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
    let (mut pick, mut refine, mut dab, mut sync) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for step in 0..steps {
        let angle = step as f32 / steps as f32 * std::f32::consts::FRAC_PI_2;
        let normal = [angle.cos(), 0.0, angle.sin()];
        let mesh = scene.get_mut(mesh_id).expect("the sphere");
        let t = Instant::now();
        let hit = mesh.raycast([normal[0] * 4.0, 0.0, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0);
        pick.push(ms(t));
        let center = hit.map_or(normal, |h| h.position);

        let t = Instant::now();
        mesh.dyntopo_refine_in_sphere(center, radius, detail);
        refine.push(ms(t));

        let t = Instant::now();
        if step == 0 {
            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
        }
        mesh.sculpt_dab(center, normal, brush);
        dab.push(ms(t));

        let t = Instant::now();
        gpu.sync_mesh(&mut scene, mesh_id);
        sync.push(ms(t));
    }
    let mesh = scene.get_mut(mesh_id).expect("the sphere");
    mesh.end_sculpt_stroke();
    let after = gpu.stats();
    println!(
        "{} · {} vertices and {} triangles after {steps} steps",
        gpu.backend_name(),
        mesh.geom.vertex_count(),
        mesh.geom.tri_count()
    );
    for (label, times) in [("ray pick", pick), ("refine", refine), ("dab", dab), ("sync to GPU", sync)] {
        let (p50, p95) = quantiles(times);
        println!("  {label:<12} p50 {p50:7.2}  p95 {p95:7.2} ms");
    }
    println!(
        "  sent per step: {:.2} MiB of vertices ({} whole-mesh vertex uploads, {} partial, {} index uploads)",
        (after.vbo_bytes_uploaded - before.vbo_bytes_uploaded) as f64 / steps as f64 / 1048576.0,
        after.vbo_full_uploads - before.vbo_full_uploads,
        after.vbo_partial_uploads - before.vbo_partial_uploads,
        after.ibo_uploads - before.ibo_uploads,
    );

    // Undoing the stroke, as the app does it: the step itself, the mesh sent to the graphics card,
    // and the start of the next stroke. Then the same for redoing it.
    gpu.sync_mesh(&mut scene, mesh_id);
    for redo in [false, true] {
        let before = gpu.stats();
        let mesh = scene.get_mut(mesh_id).expect("the sphere");
        let t = Instant::now();
        let done = if redo { mesh.redo() } else { mesh.undo() };
        let step = ms(t);
        let t = Instant::now();
        gpu.sync_mesh(&mut scene, mesh_id);
        let sync = ms(t);
        let mesh = scene.get_mut(mesh_id).expect("the sphere");
        let t = Instant::now();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
        mesh.end_sculpt_stroke();
        let stroke = ms(t);
        let t = Instant::now();
        gpu.sync_mesh(&mut scene, mesh_id);
        let again = ms(t);
        let after = gpu.stats();
        println!(
            "  {} ({done}): step {step:.2} ms, sync to GPU {sync:.2} ms, start of the next stroke {stroke:.2} ms, sync after it {again:.2} ms, {:.1} MiB of vertices sent",
            if redo { "redo" } else { "undo" },
            (after.vbo_bytes_uploaded - before.vbo_bytes_uploaded) as f64 / 1048576.0,
        );
    }
}
