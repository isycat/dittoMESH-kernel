//! Times brush strokes on a layer stack an artist would build: a material fill, fills behind smart masks,
//! an adjustment layer and paint layers, painting mid-stack, on top and into a mask.
//!
//! `cargo run --release -p dittomesh-bench --bin paint_complex -- <size> [grid] [mesh map size] [brush radius in thousandths] [extras]`
//!
//! Extras: 0 for smart masks only, 1 to add an adjustment layer (the default), 2 to add a group as well.

use std::time::Instant;

use dittomesh_core::material_layers::bake_mesh_maps;
use dittomesh_core::{
    FalloffCurve, LayerBlendMode, LayerFilter, MaskEffectOp, MaterialLayerStack, Mesh, MultiChannelBrush,
    PackedPbrMaps, PbrChannelMask, SymmetryFlags, primitives,
};

const RIBBONS: usize = 40;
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

fn quantiles(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
    (at(0.5), at(0.95), at(1.0))
}

fn wavy_grid(cells: u32) -> Mesh {
    let mut mesh = primitives::make_grid(2.0, 2.0, cells, cells);
    for i in 0..mesh.geom.px.len() {
        mesh.geom.py[i] = 0.05 * (mesh.geom.px[i] * 7.0).sin() * (mesh.geom.pz[i] * 5.0).cos();
    }
    mesh.geom.recompute_normals_full();
    mesh
}

fn ribbon(r: usize, n: usize) -> Vec<[f32; 3]> {
    (0..POINTS_PER_RIBBON)
        .map(|p| {
            let s = (r * (POINTS_PER_RIBBON - 1) + p) as f32 / (RIBBONS * (POINTS_PER_RIBBON - 1)) as f32;
            let (x, z) = (-0.8 + 1.6 * s, 0.5 * (s * 9.0 + n as f32).sin());
            [x, 0.05 * (x * 7.0).sin() * (z * 5.0).cos(), z]
        })
        .collect()
}

fn held(stack: &MaterialLayerStack) -> String {
    let m = stack.memory();
    let [layers, composite, caches, history] = [m.layers, m.composite, m.caches, m.history].map(|bytes| bytes >> 20);
    format!("MiB in layers {layers}, composite {composite}, caches {caches}, undo history {history}")
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (size, cells, map_size, radius) = (arg(0, 2048), arg(1, 316), arg(2, 1024), arg(3, 80) as f32 / 1000.0);

    let mut mesh = wavy_grid(cells);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    println!("{size} px, {} triangles, mesh maps {map_size} px, brush radius {radius}", mesh.geom.tri_count());

    let before = resident_mib();
    let t = Instant::now();
    let maps = bake_mesh_maps(&mut mesh, map_size, map_size, 8, 4);
    println!("  bake       {:.0} ms", ms(t));
    let mut stack = MaterialLayerStack::new(size, size);
    stack.set_mesh_maps(maps);
    let base = stack.add_fill_layer("Base", [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
    let fill_size = size.min(4096);
    let texels: Vec<i32> = (0..(fill_size * fill_size) as i32).map(|i| i.wrapping_mul(40_503)).collect();
    let packed = PackedPbrMaps::new(fill_size, fill_size, &texels, Some(&texels), None).expect("maps that fit");
    stack.set_fill_packed_maps(base, packed);
    let wear = stack.add_fill_layer("Edge wear", [0.84, 0.87, 0.92, 1.0], 0.98, 0.16, 0.62);
    stack.get_layer_mut(wear).unwrap().mask.push_effect(
        MaskEffectOp::CurvatureGenerator { balance: 0.4, contrast: 0.72, invert: false, grunge_amount: 0.28, grunge_scale: 8.0, seed: 23 },
        LayerBlendMode::Normal,
        0.92,
    );
    let grime = stack.add_fill_layer("Grime", [0.06, 0.05, 0.04, 1.0], 0.05, 0.88, 0.44);
    stack.get_layer_mut(grime).unwrap().mask.push_effect(
        MaskEffectOp::AoGenerator { balance: 0.46, contrast: 0.68, invert: false, grunge_amount: 0.24, grunge_scale: 7.0, seed: 31 },
        LayerBlendMode::Normal,
        0.85,
    );
    let middle = stack.add_paint_layer("Paint, mid-stack");
    let dust = stack.add_fill_layer("Dust", [0.7, 0.66, 0.6, 1.0], 0.0, 0.95, 0.5);
    {
        let layer = stack.get_layer_mut(dust).unwrap();
        layer.mask.push_effect(
            MaskEffectOp::WorldNormalGenerator { direction: [0.0, 1.0, 0.0], balance: 0.5, contrast: 0.6 },
            LayerBlendMode::Normal,
            1.0,
        );
        layer.mask.push_effect(
            MaskEffectOp::Filter(LayerFilter::Levels { in_low: 0.1, in_mid: 0.5, in_high: 0.9, out_low: 0.0, out_high: 1.0 }),
            LayerBlendMode::Normal,
            1.0,
        );
    }
    let extras = arg(4, 1);
    if extras >= 1 {
        stack.add_adjustment_layer("Tint", LayerFilter::Hsl { hue_shift: 0.02, saturation: 1.1, lightness: 1.0 });
    }
    if extras >= 2 {
        stack.add_group_layer("Decals", Vec::new(), false);
    }
    let top = stack.add_paint_layer("Paint, top");

    let count = (size * size) as usize;
    let (mut base_px, mut aorm, mut normal) = (vec![0u32; count], vec![0u32; count], vec![0u32; count]);
    let mut rects = vec![[0u32; 4]; 256];
    let t = Instant::now();
    stack.sync_uv_gutter(&mesh);
    println!("  uv sync    {:.0} ms", ms(t));
    let t = Instant::now();
    stack.evaluate_full();
    println!("  full eval  {:.0} ms", ms(t));
    stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, true);
    println!("  resident after setup {:.0} MiB", resident_mib() - before);

    let colour = MultiChannelBrush {
        channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0),
        base_color: [0.9, 0.1, 0.1, 1.0],
        radius,
        strength: 0.8,
        front_face_normal: Some([0.0, 1.0, 0.0]),
        ..Default::default()
    };
    let with_height = MultiChannelBrush {
        channels: PbrChannelMask(colour.channels.0 | PbrChannelMask::METALLIC.0 | PbrChannelMask::HEIGHT.0),
        height: 0.8,
        ..colour
    };
    let cases: [(&str, u32, Option<MultiChannelBrush>); 5] = [
        ("top, colour", top, Some(colour)),
        ("top, height", top, Some(with_height)),
        ("mid, colour", middle, Some(colour)),
        ("mid, height", middle, Some(with_height)),
        ("dust mask", dust, None),
    ];
    println!("  {}", held(&stack));
    println!("  stroke on        ribbon p50   p95 | composite p50    p95    max |  pack p50   p95 | step p50    p95  (ms)");
    for (n, (name, layer, brush)) in cases.into_iter().enumerate() {
        let (mut paint, mut comp, mut pack, mut step) = (vec![], vec![], vec![], vec![]);
        stack.begin_paint_stroke(layer);
        for r in 0..RIBBONS {
            let points = ribbon(r, n);
            let t0 = Instant::now();
            match brush {
                Some(b) => {
                    stack.paint_3d_material_ribbon(&mesh, layer, &points, b, None, 1.0, [0.0; 3], 1, 1, false);
                }
                None => {
                    stack.paint_mask_3d_ribbon(&mesh, layer, &points, 1.0, radius, 0.8, FalloffCurve::Smooth, SymmetryFlags::NONE);
                }
            }
            paint.push(ms(t0));
            let t = Instant::now();
            stack.evaluate_dirty();
            comp.push(ms(t));
            let t = Instant::now();
            stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, false);
            pack.push(ms(t));
            step.push(ms(t0));
        }
        stack.end_paint_stroke();
        let ((r50, r95, _), (c50, c95, cmax), (p50, p95, _), (s50, s95, _)) =
            (quantiles(&mut paint), quantiles(&mut comp), quantiles(&mut pack), quantiles(&mut step));
        println!(
            "  {name:<14} {r50:>10.2} {r95:>6.2} | {c50:>12.2} {c95:>7.2} {cmax:>7.2} | {p50:>8.2} {p95:>6.2} | {s50:>7.2} {s95:>7.2}"
        );
    }
    println!("  resident after strokes {:.0} MiB", resident_mib() - before);
    println!("  {}", held(&stack));
    for (name, back) in [("undo", true), ("redo", false)] {
        let steps: Vec<String> = (0..cases.len())
            .map(|_| {
                let t = Instant::now();
                assert!(if back { stack.undo() } else { stack.redo() });
                let swap = ms(t);
                stack.evaluate_dirty();
                let blend = ms(t) - swap;
                stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, false);
                format!("{:.0} ({swap:.0} + {blend:.0} + {:.0})", ms(t), ms(t) - swap - blend)
            })
            .collect();
        println!("  {name} a stroke, ms (swap + blend + pack): {}", steps.join(", "));
    }
}
