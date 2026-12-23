//! Times one sculpt drag step phase by phase on a dense sphere, for several brushes and brush sizes.
//!
//! `cargo run --release -p dittomesh-bench --bin sculpt_scale -- <icosphere subdivisions> [steps] [brush number] [radius in hundredths]`

use std::time::Instant;

use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode, SymmetryFlags, primitives};

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn quantiles(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
    (at(0.5), at(0.95), at(1.0))
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let subdivisions = args.first().copied().unwrap_or(8);
    let steps = args.get(1).copied().unwrap_or(40) as usize;

    let t = Instant::now();
    let mut mesh = primitives::make_icosphere(1.0, subdivisions);
    let made = ms(t);
    let t = Instant::now();
    mesh.set_mode(MeshMode::Sculpt);
    let pbvh = ms(t);
    let t = Instant::now();
    mesh.sync_moonshine_render_buffer();
    mesh.clear_gpu_dirty_ranges();
    let pack = ms(t);
    let verts = mesh.geom.vertex_count();
    println!(
        "{verts} vertices, {} triangles, {} leaves: made {made:.0} ms, sculpt mode {pbvh:.0} ms, full pack {pack:.0} ms",
        mesh.geom.tri_count(),
        mesh.pbvh.leaf_count()
    );
    println!("  brush        radius    verts/step   dab p50   p95    max |  pack p50   p95 |  ray p50 |  end   undo  (ms)");

    let kinds = [
        ("Draw", BrushKind::Draw),
        ("Clay", BrushKind::Clay),
        ("Smooth", BrushKind::Smooth),
        ("Grab", BrushKind::Grab),
        ("Inflate", BrushKind::Inflate),
        ("Crease", BrushKind::Crease),
        ("Flatten", BrushKind::Flatten),
        ("SnakeHook", BrushKind::SnakeHook),
    ];
    let only_kind = args.get(2).map(|&k| k as usize);
    let only_radius = args.get(3).map(|&r| r as f32 / 100.0);
    for (n, (name, kind)) in kinds.into_iter().enumerate() {
        if only_kind.is_some_and(|k| k != n) {
            continue;
        }
        for radius in only_radius.map_or(vec![0.05f32, 0.2, 0.5], |r| vec![r]) {
            let params = BrushParams {
                kind,
                falloff: FalloffCurve::Smooth,
                radius,
                strength: 0.02,
                secondary: 0.5,
                invert: 0,
                symmetry: SymmetryFlags::NONE,
                radial_symmetry: [1, 1, 1],
            };
            let point = |i: usize| {
                let a = 0.6 * i as f32 / steps as f32;
                let (s, c) = a.sin_cos();
                ([s, 0.3, c * (1.0f32 - 0.09).sqrt()], [s, 0.3, c])
            };
            let unit = |p: [f32; 3]| {
                let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                [p[0] / l, p[1] / l, p[2] / l]
            };
            let start = unit(point(0).1);
            mesh.begin_sculpt_stroke(kind, start);
            let (mut dab, mut packs, mut rays) = (vec![], vec![], vec![]);
            let mut moved = 0u64;
            for i in 0..steps {
                let p = unit(point(i).1);
                let t = Instant::now();
                let origin = [p[0] * 3.0, p[1] * 3.0, p[2] * 3.0];
                let hit = mesh.raycast(origin, [-p[0], -p[1], -p[2]], 10.0);
                rays.push(ms(t));
                let centre = hit.map_or(p, |h| h.position);
                let t = Instant::now();
                let r = if i == 0 {
                    mesh.sculpt_dab(centre, p, params)
                } else {
                    mesh.sculpt_stroke_to(centre, p, params, 0.25)
                };
                dab.push(ms(t));
                moved += r.modified_vertices as u64;
                let t = Instant::now();
                mesh.sync_moonshine_render_buffer();
                mesh.clear_gpu_dirty_ranges();
                packs.push(ms(t));
            }
            let t = Instant::now();
            mesh.end_sculpt_stroke();
            let end = ms(t);
            let t = Instant::now();
            mesh.undo();
            let undo = ms(t);
            mesh.sync_moonshine_render_buffer();
            mesh.clear_gpu_dirty_ranges();
            let (d50, d95, dmax) = quantiles(dab);
            let (p50, p95, _) = quantiles(packs);
            let (r50, _, _) = quantiles(rays);
            println!(
                "  {name:<10} {radius:>6.2} {:>12} {d50:>9.2} {d95:>6.2} {dmax:>6.2} | {p50:>8.2} {p95:>6.2} | {r50:>7.3} | {end:>5.1} {undo:>6.1}",
                moved / steps as u64
            );
        }
    }
}
