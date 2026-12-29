//! Times what a viewport frame costs around the drawing itself: sending a painted area of a large
//! texture to the GPU, drawing a dense mesh with and without the selection outline, and copying
//! the finished frame back.
//!
//! `cargo run --release -p dittomesh-gpu --example frame_scale -- <icosphere subdivisions> <texture px> <frame width> <frame height>`

use std::time::Instant;

use dittomesh_core::{MeshMode, Scene, primitives};
use dittomesh_gpu::{GpuFrameDesc, GpuMaterialSlot, GpuMeshDraw, GpuOverlayDesc, GpuViewport};

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn frame(w: u32, h: u32, eye: [f32; 3]) -> GpuFrameDesc {
    let up = [0.0f32, 1.0, 0.0];
    let f = norm([-eye[0], -eye[1], -eye[2]]);
    let s = norm(cross(f, up));
    let u = cross(s, f);
    let (t, near, far, aspect) = (1.0 / (45.0f32.to_radians() * 0.5).tan(), 0.05f32, 100.0f32, w as f32 / h as f32);
    #[rustfmt::skip]
    let view = [s[0], u[0], -f[0], 0.0, s[1], u[1], -f[1], 0.0, s[2], u[2], -f[2], 0.0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0];
    #[rustfmt::skip]
    let proj = [t / aspect, 0.0, 0.0, 0.0, 0.0, t, 0.0, 0.0, 0.0, 0.0, (far + near) / (near - far), -1.0, 0.0, 0.0, (2.0 * far * near) / (near - far), 0.0];
    let mut view_proj = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            view_proj[c * 4 + r] = (0..4).map(|k| proj[k * 4 + r] * view[c * 4 + k]).sum();
        }
    }
    let dir = norm(eye);
    let right = norm(cross(up, dir));
    GpuFrameDesc {
        width: w,
        height: h,
        view_proj,
        camera_pos: eye,
        camera_ortho: 0,
        camera_view_dir: dir,
        camera_distance: dot(eye, eye).sqrt(),
        camera_right: right,
        grid_minor_step: 1.0,
        camera_up: cross(dir, right),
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

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (subdivisions, tex, w, h) = (arg(0, 7), arg(1, 4096), arg(2, 1920), arg(3, 1080));

    let mut gpu = GpuViewport::new().expect("a Vulkan, Metal or DirectX adapter");
    let mut scene = Scene::new();
    let mut sphere = primitives::make_icosphere(1.0, subdivisions);
    sphere.set_mode(MeshMode::Sculpt);
    let triangles = sphere.geom.tri_count();
    let mesh_id = scene.add_mesh(sphere);
    println!("{} · {triangles} triangles · {tex} px textures · {w}x{h} frame", gpu.backend_name());

    // Four material textures, as the paint controller keeps them.
    let count = (tex * tex) as usize;
    let pixels: Vec<u32> = (0..count as u32).map(|i| 0xFF00_0000 | i.wrapping_mul(2_654_435_761) >> 8).collect();
    let keys = [11u64, 12, 13, 14];
    gpu.mark_colour_texture(keys[0]);
    let t = Instant::now();
    for &k in &keys {
        gpu.upload_texture_bgra(k, tex, tex, &pixels, 1);
    }
    println!("  whole-texture upload with mips, four textures: {:.1} ms", ms(t));
    for (label, side) in [("one 64 px tile", 64u32), ("a 320 px brush", 384), ("a 640 px brush", 704)] {
        let mut times = vec![];
        for rep in 0..12u32 {
            let x = (rep * 97) % (tex - side);
            let rect = [[x, x, side, side]];
            let t = Instant::now();
            for &k in &keys {
                gpu.upload_texture_rects_bgra(k, tex, tex, &rect, &pixels, 2 + rep as u64);
            }
            times.push(ms(t));
        }
        println!("  upload of {label} in four textures, with mips: {:.2} ms", median(times));
    }

    let slot = GpuMaterialSlot { base_tex_key: keys[0], aorm_tex_key: keys[1], emissive_tex_key: keys[2], normal_tex_key: keys[3], openpbr_tex_key: 0, udim_cols: 1, udim_rows: 1 };
    let desc = frame(w, h, [0.0, 0.6, 3.2]);
    let ov = GpuOverlayDesc::default();
    let mut out = vec![0u8; (w * h * 4) as usize];
    for (label, selected) in [("not selected", 0u32), ("selected (outline)", 1)] {
        let draws = [GpuMeshDraw { mesh_id, selected, opacity: 1.0, slots_ptr: &slot, slot_count: 1, _pad: 0 }];
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        let times: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
                ms(t)
            })
            .collect();
        println!("  frame, mesh {label}: {:.1} ms", median(times));
    }
    let mut copy = vec![0u8; out.len()];
    let times: Vec<f64> = (0..9)
        .map(|_| {
            let t = Instant::now();
            copy.copy_from_slice(&out);
            ms(t)
        })
        .collect();
    println!("  one copy of the finished frame ({:.0} MB): {:.2} ms", out.len() as f64 / 1e6, median(times));
}
