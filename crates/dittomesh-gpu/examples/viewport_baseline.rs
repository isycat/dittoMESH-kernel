//! Times what the viewport costs the app, for comparing it with another renderer: whole and partial mesh uploads,
//! frames drawn while waiting and pipelined, and painted areas of 4K textures. Prints the lowest and the middle value.
//!
//! A frame of 64x64 pixels leaves almost only the work on the processor. Software Vulkan draws on the same cores, so its
//! larger frames say little about a graphics card.
//!
//! `cargo run --release -p dittomesh-gpu --example viewport_baseline -- <icosphere subdivisions> <frame width> <frame height> [repeats]`

use std::time::Instant;

use dittomesh_core::sculpt::{BrushKind, BrushParams, FalloffCurve};
use dittomesh_core::{MeshMode, Scene, primitives};
use dittomesh_gpu::{GpuFrameDesc, GpuMaterialSlot, GpuMeshDraw, GpuOverlayDesc, GpuViewport};

const TEXTURE: u32 = 4096;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn report(label: &str, mut times: Vec<f64>) {
    times.sort_by(f64::total_cmp);
    println!("{label:<44} min {:9.3}  median {:9.3} ms", times[0], times[times.len() / 2]);
}

fn normalized(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The camera turned by `angle` around Y, 3.2 away from the origin it looks at, with a 45 degree view.
fn frame(w: u32, h: u32, angle: f32) -> GpuFrameDesc {
    let eye = [3.2 * angle.sin(), 0.0, 3.2 * angle.cos()];
    let dir = normalized(eye);
    let right = normalized(cross([0.0, 1.0, 0.0], dir));
    let up = cross(dir, right);
    let (t, near, far) = (1.0 / (45.0f32.to_radians() * 0.5).tan(), 0.05f32, 100.0f32);
    let (zz, zw) = ((far + near) / (near - far), 2.0 * far * near / (near - far));
    let row = |axis: [f32; 3], s: f32| [axis[0] * s, axis[1] * s, axis[2] * s, -dot(axis, eye) * s];
    let (x, y, z) = (row(right, t / (w as f32 / h as f32)), row(up, t), row(dir, 1.0));
    let mut view_proj = [0.0f32; 16];
    for c in 0..4 {
        let translation = if c == 3 { 1.0 } else { 0.0 };
        view_proj[c * 4] = x[c];
        view_proj[c * 4 + 1] = y[c];
        view_proj[c * 4 + 2] = zz * z[c] + zw * translation;
        view_proj[c * 4 + 3] = -z[c];
    }
    GpuFrameDesc {
        width: w,
        height: h,
        view_proj,
        camera_pos: eye,
        camera_ortho: 0,
        camera_view_dir: dir,
        camera_distance: 3.2,
        camera_right: right,
        grid_minor_step: 1.0,
        camera_up: up,
        grid_fade_radius: 10.0,
        grid_half_size: [10.0, 10.0],
        grid_center_xz: [0.0, 0.0],
        shading_mode: 0,
        channel_solo: 0,
        show_grid: 1,
        bloom: 0,
        top_color: [0.05, 0.05, 0.07, 1.0],
        bottom_color: [0.05, 0.05, 0.07, 1.0],
        outline_color: [0.55, 0.45, 0.95, 1.0],
        grid_line_color: [0.3, 0.3, 0.35, 1.0],
        grid_axis_x_color: [0.9, 0.25, 0.25, 1.0],
        grid_axis_z_color: [0.25, 0.45, 0.9, 1.0],
    }
}

/// The most memory the process has held, in MiB.
fn peak_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find(|l| l.starts_with("VmHWM"));
    line.and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).unwrap_or(0) / 1024
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (subdivisions, w, h, repeats) = (arg(0, 7), arg(1, 64), arg(2, 64), arg(3, 60));

    let mut gpu = GpuViewport::new().expect("a Vulkan or Metal adapter");
    let mut scene = Scene::new();
    let mut sphere = primitives::make_icosphere(1.0, subdivisions);
    sphere.geom.recompute_normals_full();
    sphere.set_mode(MeshMode::Sculpt);
    sphere.ensure_pbvh(true);
    let (vertices, triangles) = (sphere.geom.vertex_count(), sphere.geom.tri_count());
    let id = scene.add_mesh(sphere);
    println!("{} · {vertices} vertices, {triangles} triangles · {w}x{h}", gpu.backend_name());
    println!("peak memory with the mesh alone: {} MiB", peak_memory());

    let mut out = vec![0u8; (w * h * 4) as usize];
    let overlays = GpuOverlayDesc::default();
    let plain = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 }];

    // Brings the render copy up to date, so that the uploads below time only the upload.
    gpu.render_frame(&mut scene, &frame(w, h, 0.0), &plain, &overlays, &mut out).unwrap();
    println!("peak memory with the mesh drawn: {} MiB", peak_memory());
    let times = (0..8)
        .map(|_| {
            gpu.remove_mesh(id);
            let t = Instant::now();
            gpu.sync_mesh(&mut scene, id);
            let time = ms(t);
            gpu.render_frame(&mut scene, &frame(w, h, 0.0), &plain, &overlays, &mut out).unwrap();
            time
        })
        .collect();
    report("whole mesh, upload", times);

    let brush = BrushParams { kind: BrushKind::Draw, radius: 0.1, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
    let (mut sync, mut drawn) = (vec![], vec![]);
    let before = gpu.stats().vbo_bytes_uploaded;
    for i in 0..repeats {
        let angle = i as f32 * 0.05;
        let at = [angle.sin(), 0.0, angle.cos()];
        let mesh = scene.get_mut(id).unwrap();
        mesh.begin_sculpt_stroke(BrushKind::Draw, at);
        mesh.sculpt_dab(at, at, brush);
        mesh.end_sculpt_stroke();
        let t = Instant::now();
        gpu.sync_mesh(&mut scene, id);
        sync.push(ms(t));
        gpu.render_frame(&mut scene, &frame(w, h, 0.0), &plain, &overlays, &mut out).unwrap();
        drawn.push(ms(t));
    }
    println!("sent per dab: {} KiB", (gpu.stats().vbo_bytes_uploaded - before) / u64::from(repeats) / 1024);
    report("brush dab, upload", sync);
    report("brush dab, upload and frame", drawn);

    // A turn of the camera, waiting for each frame, then with the frame before handed out while this one is drawn.
    let orbit = |gpu: &mut GpuViewport, scene: &mut Scene, draws: &[GpuMeshDraw], pipelined: bool| -> Vec<f64> {
        let mut out = vec![0u8; (w * h * 4) as usize];
        let times = (0..repeats)
            .map(|i| {
                let desc = frame(w, h, i as f32 * 0.05);
                let t = Instant::now();
                if pipelined {
                    gpu.render_frame_pipelined(scene, &desc, draws, &overlays, &mut out).unwrap();
                } else {
                    gpu.render_frame(scene, &desc, draws, &overlays, &mut out).unwrap();
                }
                ms(t)
            })
            .collect();
        gpu.flush_readback(&mut out).unwrap();
        times
    };
    report("orbit, one mesh, waiting", orbit(&mut gpu, &mut scene, &plain, false));
    report("orbit, one mesh, pipelined", orbit(&mut gpu, &mut scene, &plain, true));
    // The same while the GPU has nothing left to do: only what a frame costs the calling thread.
    let mut out_idle = vec![0u8; (w * h * 4) as usize];
    let mut calling = |gpu: &mut GpuViewport, scene: &mut Scene, draws: &[GpuMeshDraw]| -> Vec<f64> {
        (0..repeats)
            .map(|i| {
                let desc = frame(w, h, i as f32 * 0.05);
                let t = Instant::now();
                gpu.render_frame_pipelined(scene, &desc, draws, &overlays, &mut out_idle).unwrap();
                let time = ms(t);
                gpu.flush_readback(&mut out_idle).unwrap();
                time
            })
            .collect()
    };
    report("calling thread, one mesh", calling(&mut gpu, &mut scene, &plain));
    let selected = [GpuMeshDraw { selected: 1, ..plain[0] }];
    report("orbit, one selected mesh, waiting", orbit(&mut gpu, &mut scene, &selected, false));

    // Many small meshes: what each draw costs the processor.
    let many: Vec<GpuMeshDraw> = (0..500)
        .map(|i| {
            let mut cube = primitives::make_icosphere(0.02, 0);
            let angle = i as f32 * 0.61;
            let r = (i as f32 / 500.0).sqrt();
            cube.geom.recompute_normals_full();
            for v in cube.geom.moonshine_vertices.iter_mut() {
                v.px += r * angle.cos();
                v.py += r * angle.sin();
            }
            GpuMeshDraw { mesh_id: scene.add_mesh(cube), ..plain[0] }
        })
        .collect();
    gpu.render_frame(&mut scene, &frame(w, h, 0.0), &many, &overlays, &mut out).unwrap();
    report("orbit, 500 small meshes, waiting", orbit(&mut gpu, &mut scene, &many, false));
    report("calling thread, 500 small meshes", calling(&mut gpu, &mut scene, &many));

    // Four textures of one material, as while painting. On a small mesh, so that drawing it hides nothing.
    let pixels: Vec<u32> = (0..TEXTURE * TEXTURE).map(|i| 0xFF00_0000 | i.wrapping_mul(2_654_435_761) >> 8).collect();
    let keys = [11u64, 12, 13, 14];
    gpu.mark_colour_texture(keys[0]);
    let slot = GpuMaterialSlot { base_tex_key: keys[0], aorm_tex_key: keys[1], emissive_tex_key: keys[2], normal_tex_key: keys[3], openpbr_tex_key: 0, udim_cols: 1, udim_rows: 1 };
    let painted = [GpuMeshDraw { slots_ptr: &slot, slot_count: 1, ..many[0] }];
    let mut revision = 1;
    let times = (0..3)
        .map(|_| {
            let t = Instant::now();
            for &key in &keys {
                gpu.upload_texture_bgra(key, TEXTURE, TEXTURE, &pixels, revision);
            }
            gpu.render_frame(&mut scene, &frame(w, h, 0.0), &painted, &overlays, &mut out).unwrap();
            revision += 1;
            ms(t)
        })
        .collect();
    report("four whole 4K textures and frame", times);
    for side in [64u32, 384, 704] {
        let (mut upload, mut drawn) = (vec![], vec![]);
        for i in 0..repeats {
            let at = i * 97 % (TEXTURE - side);
            let t = Instant::now();
            for &key in &keys {
                gpu.upload_texture_rects_bgra(key, TEXTURE, TEXTURE, &[[at, at, side, side]], &pixels, revision);
            }
            upload.push(ms(t));
            gpu.render_frame(&mut scene, &frame(w, h, 0.0), &painted, &overlays, &mut out).unwrap();
            drawn.push(ms(t));
            revision += 1;
        }
        report(&format!("{side} px painted in four textures, upload"), upload);
        report(&format!("{side} px painted in four textures, and frame"), drawn);
    }
    println!("peak memory at the end: {} MiB", peak_memory());
}
