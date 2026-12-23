//! Times what an artist waits for after changing a layer's opacity, visibility or blend mode on a
//! realistic stack (the one `paint_complex` builds): re-blending the texture and packing it for display.
//!
//! `cargo run --release -p dittomesh-bench --bin layer_edit -- <size> [grid] [extras]`
//!
//! Each edit is timed twice: with every layer evaluated anew, and through `set_layer_props`, which keeps
//! what the layers have evaluated and blends only the tiles that the edited layer reaches.

use std::time::Instant;

use dittomesh_core::material_layers::{LivePreview, bake_mesh_maps};
use dittomesh_core::{LayerBlendMode, LayerFilter, MaskEffectOp, MaterialLayerStack, Mesh, MultiChannelBrush, PackedPbrMaps, primitives};

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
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
    let (size, cells) = (arg(0, 2048), arg(1, 316));
    let map_size = size;

    let mut mesh = wavy_grid(cells);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    println!("{size} px, {} triangles", mesh.geom.tri_count());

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
    let extras = arg(2, 1);
    if extras >= 1 {
        stack.add_adjustment_layer("Tint", LayerFilter::Hsl { hue_shift: 0.02, saturation: 1.1, lightness: 1.0 });
    }
    if extras >= 2 {
        stack.add_group_layer("Decals", Vec::new(), false);
    }
    let top = stack.add_paint_layer("Paint, top");

    let brush = MultiChannelBrush { base_color: [0.7, 0.1, 0.1, 1.0], radius: 0.08, strength: 1.0, ..Default::default() };
    stack.paint_3d_material_ribbon(&mesh, top, &[[-0.5, 0.0, -0.3], [0.4, 0.0, 0.2]], brush, None, 1.0, [0.0; 3], 1, 1, false);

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

    let _ = (base, middle);
    let edits: [(&str, u32); 4] = [("top paint layer", top), ("dust (smart mask)", dust), ("grime (smart mask)", grime), ("edge wear (bottom fill)", wear)];
    println!("  opacity change on            anew: blend   pack |  set props: blend   pack | to upload     | same result");
    for (name, layer) in edits {
        let mut run = |opacity: f32, drop_caches: bool| -> (f64, f64, Vec<u32>, u32, u32) {
            let t = Instant::now();
            if drop_caches {
                stack.get_layer_mut(layer).unwrap().opacity = opacity;
                stack.invalidate_layer_caches();
            } else {
                let edited = stack.get_layer_mut(layer).unwrap();
                let (visible, mode, channels) = (edited.visible, edited.blend_mode, edited.channels);
                stack.set_layer_props(layer, visible, opacity, mode, channels);
            }
            stack.evaluate_dirty();
            let blend = ms(t);
            let t = Instant::now();
            let (count, channels) = stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, drop_caches);
            let pack = ms(t);
            let pixels: u32 = rects[..count as usize].iter().map(|r| r[2] * r[3]).sum();
            (blend, pack, base_px.clone(), (pixels * 4) >> 20, channels.count_ones())
        };
        let (blend_today, pack_today, px_today, ..) = run(0.5, true);
        run(1.0, true);
        let (blend_kept, pack_kept, px_kept, mib, images) = run(0.5, false);
        run(1.0, false);
        println!(
            "  {name:26} {blend_today:14.0} {pack_today:6.0} | {blend_kept:18.0} {pack_kept:6.0} | {mib:3} MiB x {images} | {}",
            if px_today == px_kept { "yes" } else { "NO" }
        );
    }
    let (mut preview, mut small) = (LivePreview::default(), MaterialLayerStack::new(1, 1));
    for (name, layer) in edits {
        let mut times = [0.0f64; 3];
        for (n, time) in times.iter_mut().enumerate() {
            let edited = stack.get_layer_mut(layer).unwrap();
            let (visible, mode, channels) = (edited.visible, edited.blend_mode, edited.channels);
            stack.set_layer_props(layer, visible, 0.9 - 0.1 * n as f32, mode, channels);
            let t = Instant::now();
            if preview.sync(&mut small, &stack, 1024) {
                small.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, false);
            }
            *time = ms(t);
        }
        println!("  live preview of {name}: {:.0} ms, then {:.0} and {:.0} ms", times[0], times[1], times[2]);
    }
    stack.evaluate_full();
    stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, true);
    for (name, layer) in edits {
        stack.push_structural_undo_snapshot();
        let edited = stack.get_layer_mut(layer).unwrap();
        let (visible, mode, channels) = (edited.visible, edited.blend_mode, edited.channels);
        stack.set_layer_props(layer, visible, 0.5, mode, channels);
        stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, false);
        let t = Instant::now();
        assert!(stack.undo());
        stack.pack_dirty_pbr_tiles_argb_flipped(&mut base_px, &mut aorm, Some(&mut normal), None, &mut rects, false);
        println!("  undo the change on {name}: {:.0} ms", ms(t));
    }
    let mib = |stack: &MaterialLayerStack| stack.memory().total() >> 20;
    let in_use = mib(&stack);
    let t = Instant::now();
    stack.rest();
    let resting = (mib(&stack), ms(t));
    let t = Instant::now();
    stack.evaluate_dirty();
    println!("  memory {in_use} MiB, resting {} MiB after {:.0} ms, awake again after {:.0} ms", resting.0, resting.1, ms(t));
}
