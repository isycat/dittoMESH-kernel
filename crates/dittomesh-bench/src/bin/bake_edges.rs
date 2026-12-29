//! Measures how close baked maps come to what each texel covers: the mean of a bake with 8 x 8 times the texels.
//!
//! `cargo run --release -p dittomesh-bench --bin bake_edges -- <size> [folder for pictures]`

use std::collections::HashMap;
use std::time::Instant;

use dittomesh_core::material_graph::{MeshMapKind, Tex2D};
use dittomesh_core::material_layers::*;
use dittomesh_core::{Mesh, primitives};

const FINER: u32 = 8;

fn prepare(mut mesh: Mesh) -> Mesh {
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.geom.ensure_adjacency();
    mesh.ensure_ray_bvh();
    mesh
}

/// A plate with rivets, grooves at an angle and raised letters' worth of blocks, all with steep sides.
fn plate() -> Mesh {
    let mut mesh = primitives::make_grid(2.0, 2.0, 900, 900);
    let g = &mut mesh.geom;
    let step = |x: f32| (x / 0.004).clamp(0.0, 1.0);
    for i in 0..g.px.len() {
        let (x, z) = (g.px[i], g.pz[i]);
        let (cx, cz) = ((x * 6.0).rem_euclid(1.0) - 0.5, (z * 6.0).rem_euclid(1.0) - 0.5);
        let rivet = step((0.28 - (cx * cx + cz * cz).sqrt()) / 6.0) * 0.03;
        let across = ((x * 0.9 + z * 0.43) * 4.0).rem_euclid(1.0);
        let groove = -step((0.06 - (across - 0.5).abs()) / 4.0) * 0.025;
        g.py[i] += rivet + groove;
    }
    prepare(mesh)
}

fn mean(fine: &Tex2D, x: u32, y: u32, is_normal: bool) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for sy in 0..FINER {
        for sx in 0..FINER {
            let texel = fine.data[((y * FINER + sy) * fine.width + x * FINER + sx) as usize];
            (0..3).for_each(|k| sum[k] += texel[k]);
        }
    }
    let mut mean = sum.map(|s| s / (FINER * FINER) as f32);
    if is_normal {
        let n = mean.map(|v| v * 2.0 - 1.0);
        let length = n.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        mean = n.map(|v| v / length * 0.5 + 0.5);
    }
    mean
}

fn write_picture(path: &str, map: &Tex2D) {
    let mut bytes = format!("P6 {} {} 255\n", map.width, map.height).into_bytes();
    bytes.extend(map.data.iter().flat_map(|texel| [0, 1, 2].map(|k| (texel[k].clamp(0.0, 1.0) * 255.0).round() as u8)));
    std::fs::write(path, bytes).expect("the folder can be written to");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let size: u32 = args.first().and_then(|a| a.parse().ok()).unwrap_or(256);
    let low = prepare(primitives::make_grid(2.0, 2.0, 1, 1));
    let high = plate();
    let kinds = [
        (BAKE_MAP_TANGENT_NORMAL, MeshMapKind::TangentNormal),
        (BAKE_MAP_AO, MeshMapKind::AmbientOcclusion),
        (BAKE_MAP_CURVATURE, MeshMapKind::Curvature),
        (BAKE_MAP_HEIGHT, MeshMapKind::Height),
    ];
    let mask = kinds.iter().fold(0, |mask, (bit, _)| mask | bit);
    let bake = |size: u32| -> HashMap<MeshMapKind, Tex2D> {
        let start = Instant::now();
        let maps = bake_from_highpoly_udim(&low, Some(&high), size, size, 1, 1, 0.1, 16, 0, mask, false);
        println!("{size} px in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        maps
    };
    let (maps, fine) = (bake(size), bake(size * FINER));
    for (_, kind) in kinds {
        let (map, fine) = (&maps[&kind], &fine[&kind]);
        let (mut sum, mut largest) = (0.0f64, 0.0f32);
        for y in 0..size {
            for x in 0..size {
                let is = map.data[(y * size + x) as usize];
                let wanted = mean(fine, x, y, kind == MeshMapKind::TangentNormal);
                for k in 0..3 {
                    let error = (is[k] - wanted[k]).abs();
                    sum += f64::from(error * error);
                    largest = largest.max(error);
                }
            }
        }
        println!("{kind:?}: error {:.4}, largest {largest:.3}", (sum / f64::from(size * size * 3)).sqrt());
        if let Some(folder) = args.get(1) {
            write_picture(&format!("{folder}/{kind:?}.ppm"), map);
        }
    }
}
