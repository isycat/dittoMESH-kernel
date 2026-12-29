//! Times one brush stroke phase by phase, with resident memory, at a chosen texture size, mesh density and layer count.
//!
//! `cargo run --release -p dittomesh-bench --bin paint_scale -- <size> <grid> <paint layers> [fill map size]`

use std::time::Instant;

use dittomesh_core::{
    MaterialLayerStack, Mesh, MultiChannelBrush, PbrChannelMask, PackedPbrMaps, primitives,
};

const RIBBONS: usize = 60;
const POINTS_PER_RIBBON: usize = 4;

/// Resident set in MiB, or 0 where `/proc` does not exist.
fn resident_mib() -> f64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else { return 0.0 };
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .map_or(0.0, |kib| kib / 1024.0)
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

struct Phase(&'static str, Vec<f64>);

impl Phase {
    fn report(&mut self) {
        self.1.sort_by(f64::total_cmp);
        let at = |q: f64| self.1[((self.1.len() - 1) as f64 * q) as usize];
        println!("  {:<10} p50 {:>8.3}  p95 {:>8.3}  max {:>8.3} ms", self.0, at(0.5), at(0.95), at(1.0));
    }
}

fn wavy_grid(cells: u32) -> Mesh {
    let mut mesh = primitives::make_grid(2.0, 2.0, cells, cells);
    for i in 0..mesh.geom.px.len() {
        mesh.geom.py[i] = 0.05 * (mesh.geom.px[i] * 7.0).sin() * (mesh.geom.pz[i] * 5.0).cos();
    }
    mesh.geom.recompute_normals_full();
    mesh
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (size, cells, layers, fill_size) = (arg(0, 2048), arg(1, 316), arg(2, 3), arg(3, 0));

    let mut mesh = wavy_grid(cells);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    println!("{size} px, {} triangles, {layers} paint layers, fill maps {fill_size} px", mesh.geom.tri_count());

    let before = resident_mib();
    let mut stack = MaterialLayerStack::new(size, size);
    let fill = stack.add_fill_layer("Base", [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
    if fill_size > 0 {
        let texels: Vec<i32> = (0..(fill_size * fill_size) as i32).map(|i| i.wrapping_mul(40_503)).collect();
        let maps = PackedPbrMaps::new(fill_size, fill_size, &texels, Some(&texels), None).expect("maps that fit");
        stack.set_fill_packed_maps(fill, maps);
    }
    let ids: Vec<u32> = (0..layers.max(1)).map(|i| stack.add_paint_layer(format!("Paint {i}"))).collect();
    let texels = (size * size) as usize;
    let (mut base, mut aorm, mut normal) = (vec![0u32; texels], vec![0u32; texels], vec![0u32; texels]);
    let mut rects = vec![[0u32; 4]; 256];
    let t = Instant::now();
    stack.sync_uv_gutter(&mesh);
    println!("  uv sync    {:.1} ms", ms(t));
    let t = Instant::now();
    stack.evaluate_full();
    println!("  full eval  {:.1} ms", ms(t));
    stack.pack_dirty_pbr_tiles_argb_flipped(&mut base, &mut aorm, Some(&mut normal), None, &mut rects, true);
    println!("  resident after setup {:.0} MiB", resident_mib() - before);

    let brush = MultiChannelBrush {
        channels: PbrChannelMask(
            PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::METALLIC.0 | PbrChannelMask::ROUGHNESS.0 | PbrChannelMask::HEIGHT.0,
        ),
        base_color: [0.9, 0.1, 0.1, 1.0],
        height: 0.8,
        radius: 0.08,
        strength: 0.8,
        front_face_normal: Some([0.0, 1.0, 0.0]),
        ..Default::default()
    };
    let mut phases = [
        Phase("begin", vec![]), Phase("ribbon", vec![]), Phase("composite", vec![]),
        Phase("pack", vec![]), Phase("end", vec![]), Phase("undo", vec![]), Phase("redo", vec![]),
    ];
    for (n, &layer) in ids.iter().enumerate() {
        let t = Instant::now();
        stack.begin_paint_stroke(layer);
        phases[0].1.push(ms(t));
        for r in 0..RIBBONS {
            let points: Vec<[f32; 3]> = (0..POINTS_PER_RIBBON)
                .map(|p| {
                    let s = (r * (POINTS_PER_RIBBON - 1) + p) as f32 / (RIBBONS * (POINTS_PER_RIBBON - 1)) as f32;
                    let (x, z) = (-0.8 + 1.6 * s, 0.5 * (s * 9.0 + n as f32).sin());
                    [x, 0.05 * (x * 7.0).sin() * (z * 5.0).cos(), z]
                })
                .collect();
            let t = Instant::now();
            stack.paint_3d_material_ribbon(&mesh, layer, &points, brush, None, 1.0, [0.0; 3], 1, 1, false);
            phases[1].1.push(ms(t));
            let t = Instant::now();
            stack.evaluate_dirty();
            phases[2].1.push(ms(t));
            let t = Instant::now();
            stack.pack_dirty_pbr_tiles_argb_flipped(&mut base, &mut aorm, Some(&mut normal), None, &mut rects, false);
            phases[3].1.push(ms(t));
        }
        let t = Instant::now();
        stack.end_paint_stroke();
        phases[4].1.push(ms(t));
    }
    println!("  resident after strokes {:.0} MiB", resident_mib() - before);
    for _ in &ids {
        let t = Instant::now();
        stack.undo();
        stack.evaluate_dirty();
        phases[5].1.push(ms(t));
        let t = Instant::now();
        stack.redo();
        stack.evaluate_dirty();
        phases[6].1.push(ms(t));
    }
    phases.iter_mut().for_each(Phase::report);
    let t = Instant::now();
    stack.push_structural_undo_snapshot();
    stack.duplicate_layer(ids[0]);
    stack.begin_paint_stroke(ids[0]);
    stack.paint_3d_material_ribbon(&mesh, ids[0], &[[0.0; 3]], brush, None, 1.0, [0.0; 3], 1, 1, false);
    println!("  first dab after duplicating the layer {:.1} ms", ms(t));
    println!("  resident at the end {:.0} MiB", resident_mib() - before);
}
