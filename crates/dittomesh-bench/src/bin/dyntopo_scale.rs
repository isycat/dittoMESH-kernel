//! Times dynamic topology during a sculpt stroke: each step refines the mesh under the brush, then
//! applies a Draw dab. Prints the cost of both and a fingerprint of the result, which must be the
//! same on every run.
//!
//! `cargo run --release -p dittomesh-bench --bin dyntopo_scale -- <0 quad sphere | 1 icosphere> <subdivisions> [steps] [radius in hundredths] [detail in ten-thousandths]`

use std::time::Instant;

use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode, primitives};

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
    let icosphere = args.first().copied().unwrap_or(0) == 1;
    let subdivisions = args.get(1).copied().unwrap_or(if icosphere { 7 } else { 64 });
    let steps = args.get(2).copied().unwrap_or(120) as usize;
    let radius = args.get(3).copied().unwrap_or(15) as f32 / 100.0;
    let detail = args.get(4).copied().unwrap_or(if icosphere { 60 } else { 120 }) as f32 / 10_000.0;

    let mut mesh =
        if icosphere { primitives::make_icosphere(1.0, subdivisions) } else { primitives::make_quad_sphere(1.0, subdivisions) };
    mesh.geom.recompute_normals_full();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    let (verts_before, tris_before) = (mesh.geom.vertex_count(), mesh.geom.tri_count());
    println!("{verts_before} vertices and {tris_before} triangles, stroke of {steps} steps starts");

    let brush =
        BrushParams { kind: BrushKind::Draw, radius, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
    let (mut refine, mut dab) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    let mut ops = 0u64;
    // One stroke along a quarter of the equator, overlapping steps as a real drag does.
    for step in 0..steps {
        let angle = step as f32 / steps as f32 * std::f32::consts::FRAC_PI_2;
        let normal = [angle.cos(), 0.0, angle.sin()];
        let hit = mesh.raycast([normal[0] * 4.0, 0.0, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0);
        let center = hit.map_or(normal, |h| h.position);

        let t = Instant::now();
        ops += u64::from(mesh.dyntopo_refine_in_sphere(center, radius, detail));
        refine.push(ms(t));

        let t = Instant::now();
        if step == 0 {
            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
        }
        mesh.sculpt_dab(center, normal, brush);
        dab.push(ms(t));
    }
    mesh.end_sculpt_stroke();

    let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = |word: u32| fingerprint = (fingerprint ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
    for v in 0..mesh.geom.vertex_count() {
        fold(mesh.geom.px[v].to_bits());
        fold(mesh.geom.py[v].to_bits());
        fold(mesh.geom.pz[v].to_bits());
    }
    mesh.geom.tri_indices.iter().for_each(|&i| fold(i));

    let (r50, r95, rmax) = quantiles(refine);
    let (d50, d95, dmax) = quantiles(dab);
    println!(
        "{} {subdivisions}: {} vertices and {} triangles after the stroke ({ops} topology changes)",
        if icosphere { "icosphere" } else { "quad sphere" },
        mesh.geom.vertex_count(),
        mesh.geom.tri_count()
    );
    println!("  radius {radius}, detail {detail}");
    println!("  refine  p50 {r50:.2}  p95 {r95:.2}  max {rmax:.2} ms");
    println!("  dab     p50 {d50:.2}  p95 {d95:.2}  max {dmax:.2} ms");
    println!("  result fingerprint {fingerprint:016x}");
}
