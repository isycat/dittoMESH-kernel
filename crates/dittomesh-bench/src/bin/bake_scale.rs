//! Times a high-poly to low-poly bake, and measures its occlusion and thickness against a bake with many more rays.
//!
//! `cargo run --release -p dittomesh-bench --bin bake_scale -- <size> <high-poly subdivisions> <rays> [reference rays]`

use std::collections::HashMap;
use std::time::Instant;

use dittomesh_core::material_graph::{MeshMapKind, Tex2D};
use dittomesh_core::material_layers::{BAKE_MAP_ALL, BAKE_MAP_AO, BAKE_MAP_THICKNESS, bake_from_highpoly_udim};
use dittomesh_core::{Mesh, primitives};

/// A ball with folds, pits and fine wrinkles.
fn sculpted_ball(subdivisions: u32) -> Mesh {
    let mut mesh = primitives::make_icosphere(1.0, subdivisions);
    let g = &mut mesh.geom;
    for i in 0..g.px.len() {
        let [x, y, z] = [g.px[i], g.py[i], g.pz[i]];
        let folds = 0.10 * ((x * 5.0).sin() * (y * 6.0).cos() + (z * 7.0).sin());
        let pits = -0.12 * ((x * 9.0).sin() * (y * 9.0).sin() * (z * 9.0).sin()).max(0.0);
        let wrinkles = 0.006 * ((x * 60.0).sin() + (y * 70.0).sin() * (z * 50.0).cos());
        let r = 1.0 + folds + pits + wrinkles;
        [g.px[i], g.py[i], g.pz[i]] = [x * r, y * r, z * r];
    }
    prepare(mesh)
}

fn prepare(mut mesh: Mesh) -> Mesh {
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    mesh.geom.ensure_adjacency();
    mesh.ensure_ray_bvh();
    mesh
}

fn error(a: &Tex2D, b: &Tex2D) -> f64 {
    let sum: f64 = a.data.iter().zip(&b.data).map(|(p, q)| f64::from(p[0] - q[0]).powi(2)).sum();
    (sum / a.data.len() as f64).sqrt()
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let arg = |i: usize, default: u32| args.get(i).copied().unwrap_or(default);
    let (size, subdivisions, rays, reference) = (arg(0, 2048), arg(1, 8), arg(2, 16), arg(3, 0));

    let low = prepare(primitives::make_uv_sphere(1.0, 48, 24));
    let start = Instant::now();
    let high = sculpted_ball(subdivisions);
    println!("{size} px, {} triangles prepared in {:.0} ms", high.geom.tri_count(), start.elapsed().as_secs_f64() * 1e3);

    let bake = |rays: u32, mask: u32| -> HashMap<MeshMapKind, Tex2D> {
        let start = Instant::now();
        let maps = bake_from_highpoly_udim(&low, Some(&high), size, size, 1, 1, 0.0, rays, 4, mask, false);
        println!("  {rays:>4} rays, maps {mask:#04x}: {:>8.0} ms", start.elapsed().as_secs_f64() * 1e3);
        maps
    };
    bake(rays, BAKE_MAP_ALL & !(BAKE_MAP_AO | BAKE_MAP_THICKNESS | dittomesh_core::material_layers::BAKE_MAP_BENT_NORMAL));
    bake(rays, BAKE_MAP_THICKNESS);
    bake(rays, BAKE_MAP_AO);
    let maps = bake(rays, BAKE_MAP_ALL);
    if reference > 0 {
        let best = bake(reference, BAKE_MAP_AO | BAKE_MAP_THICKNESS);
        for kind in [MeshMapKind::AmbientOcclusion, MeshMapKind::Thickness] {
            println!("  {kind:?} error {:.4}", error(&maps[&kind], &best[&kind]));
        }
    }
}
