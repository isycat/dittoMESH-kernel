//! Times brush steps on the kinds of layer stacks that artists build, and checks each result against a full refresh.
//!
//! `cargo run --release -p dittomesh-bench --bin paint_stacks -- <size> [steps] [stack name]`

use std::time::Instant;

use dittomesh_core::material_layers::{LayerFilter, MaskEffectOp};
use dittomesh_core::{LayerBlendMode, MaterialLayerStack, Mesh, MultiChannelBrush, PackedPbrMaps, PbrChannelMask, primitives};

const GRID: u32 = 200;

fn fills(stack: &mut MaterialLayerStack, count: u32) -> Vec<u32> {
    (0..count)
        .map(|n| {
            let id = stack.add_fill_layer(format!("Fill {n}"), [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
            let texels: Vec<i32> = (0..256 * 256).map(|i: i32| i.wrapping_mul(40_503 + n as i32)).collect();
            let maps = PackedPbrMaps::new(256, 256, &texels, Some(&texels), None).expect("maps that fit");
            stack.set_fill_packed_maps(id, maps);
            id
        })
        .collect()
}

fn smart_mask(stack: &mut MaterialLayerStack, layer: u32) {
    let op = MaskEffectOp::CurvatureGenerator { balance: 0.5, contrast: 0.6, invert: false, grunge_amount: 0.4, grunge_scale: 6.0, seed: 7 };
    stack.get_layer_mut(layer).expect("a layer").mask.push_effect(op, LayerBlendMode::Normal, 1.0);
}

/// Builds the named stack and returns the layer to paint on.
fn build(stack: &mut MaterialLayerStack, name: &str) -> u32 {
    let base = fills(stack, 4);
    match name {
        "plain" => stack.add_paint_layer("Paint"),
        "masked fills" => {
            base[1..].iter().for_each(|&id| smart_mask(stack, id));
            stack.add_paint_layer("Paint")
        }
        "paint with a smart mask" => {
            let paint = stack.add_paint_layer("Paint");
            smart_mask(stack, paint);
            paint
        }
        "paint below fills" => {
            let paint = stack.add_paint_layer("Paint");
            fills(stack, 3).iter().for_each(|&id| smart_mask(stack, id));
            paint
        }
        "group below" | "isolated group below" => {
            let group = stack.add_group_layer("Group", Vec::new(), name == "group below");
            base[1..].iter().for_each(|&id| assert!(stack.move_layer_into_group(id, group)));
            stack.add_paint_layer("Paint")
        }
        "paint in a group" | "paint in an isolated group" => {
            let group = stack.add_group_layer("Group", Vec::new(), name == "paint in a group");
            let paint = stack.add_paint_layer("Paint");
            for &id in base[2..].iter().chain([&paint]) {
                assert!(stack.move_layer_into_group(id, group));
            }
            paint
        }
        "adjustment above" => {
            let paint = stack.add_paint_layer("Paint");
            stack.add_adjustment_layer("Darker", LayerFilter::Hsl { hue_shift: 0.0, saturation: 1.0, lightness: -0.1 });
            paint
        }
        _ => panic!("No stack is called {name}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let size: u32 = args.first().and_then(|a| a.parse().ok()).unwrap_or(2048);
    let steps: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(20);
    let mut mesh: Mesh = primitives::make_grid(2.0, 2.0, GRID, GRID);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    let brush = MultiChannelBrush {
        channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0),
        base_color: [0.9, 0.1, 0.1, 1.0],
        radius: 0.08,
        strength: 0.8,
        front_face_normal: Some([0.0, 1.0, 0.0]),
        ..Default::default()
    };
    let names = [
        "plain", "masked fills", "paint with a smart mask", "paint below fills", "group below", "isolated group below",
        "paint in a group", "paint in an isolated group", "adjustment above",
    ];
    println!("{size} px, {steps} steps");
    for name in names.into_iter().filter(|n| args.get(2).is_none_or(|only| only == n)) {
        let mut stack = MaterialLayerStack::new(size, size);
        let layer = build(&mut stack, name);
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();
        stack.begin_paint_stroke(layer);
        let mut times: Vec<f64> = (0..steps)
            .map(|s| {
                let at = |s: usize| [-0.8 + 1.6 * s as f32 / steps as f32, 0.0, 0.3 * (s as f32 * 0.7).sin()];
                stack.paint_3d_material_ribbon(&mesh, layer, &[at(s), at(s + 1)], brush, None, 1.0, [0.0; 3], 1, 1, false);
                let t = Instant::now();
                stack.evaluate_dirty();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        stack.end_paint_stroke();
        times[1..].sort_by(f64::total_cmp);
        let shown = stack.composite.base_color.data.clone();
        stack.evaluate_full();
        let wrong = shown.iter().zip(&stack.composite.base_color.data).filter(|(a, b)| (0..3).any(|k| (a[k] - b[k]).abs() > 1e-3)).count();
        println!("  {name:<28} first {:>8.2}  p50 {:>8.2} ms  texels unlike a full refresh {wrong}", times[0], times[1 + (steps - 1) / 2]);
    }
}
