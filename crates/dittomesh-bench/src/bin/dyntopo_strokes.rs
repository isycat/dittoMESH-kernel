//! Times the start of each dyntopo stroke, where the undo state is saved, against the steps that
//! follow, the end of the stroke, and its undo, and reports what the strokes hold to be undone.
//!
//! `cargo run --release -p dittomesh-bench --bin dyntopo_strokes -- <icosphere subdivisions> [strokes] [steps per stroke] [radius in hundredths] [detail in ten-thousandths]`

use std::time::Instant;

use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode, primitives};

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn resident_mib() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1).and_then(|pages| pages.parse::<f64>().ok()))
        .map_or(0.0, |pages| pages * 4096.0 / (1024.0 * 1024.0))
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let subdivisions = args.first().copied().unwrap_or(7);
    let strokes = args.get(1).copied().unwrap_or(8) as usize;
    let steps = args.get(2).copied().unwrap_or(20) as usize;
    let radius = args.get(3).copied().unwrap_or(10) as f32 / 100.0;
    let detail = args.get(4).copied().unwrap_or(30) as f32 / 10_000.0;

    let mut mesh = primitives::make_icosphere(1.0, subdivisions);
    mesh.geom.recompute_normals_full();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    println!("{} vertices and {} triangles, {strokes} strokes of {steps} steps start", mesh.geom.vertex_count(), mesh.geom.tri_count());

    let brush =
        BrushParams { kind: BrushKind::Draw, radius, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
    let (mut first, mut later, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    let (mut modes, mut begins) = (Vec::new(), Vec::new());
    let before = resident_mib();
    for stroke in 0..strokes {
        for step in 0..steps {
            let angle = (stroke * steps + step) as f32 / (strokes * steps) as f32 * std::f32::consts::FRAC_PI_2;
            let normal = [angle.cos(), 0.0, angle.sin()];
            let hit = mesh.raycast([normal[0] * 4.0, 0.0, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0);
            let center = hit.map_or(normal, |h| h.position);
            if step == 0 {
                // The app sets the mode before every stroke.
                let t = Instant::now();
                mesh.set_mode(MeshMode::Sculpt);
                modes.push(ms(t));
                let t = Instant::now();
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
                begins.push(ms(t));
            }
            let t = Instant::now();
            mesh.dyntopo_refine_in_sphere(center, radius, detail);
            if step == 0 { first.push(ms(t)) } else { later.push(ms(t)) }
            mesh.sculpt_dab(center, normal, brush);
        }
        let t = Instant::now();
        mesh.end_sculpt_stroke();
        ends.push(ms(t));
    }
    let held = resident_mib() - before;
    println!("  set mode before a stroke  median {:.2} ms", median(modes));
    println!("  begin of a stroke         median {:.2} ms", median(begins));
    println!("  first refine of a stroke  median {:.2} ms", median(first));
    println!("  later refines             median {:.2} ms", median(later));
    println!("  end of a stroke           median {:.2} ms", median(ends));
    println!("  memory grown over the strokes  {held:.0} MiB, {:.1} MiB a stroke", held / strokes as f64);
    println!(
        "  held to undo  {:.1} MiB in {} entries",
        mesh.undo.held_bytes() as f64 / (1024.0 * 1024.0),
        mesh.undo.undo_len()
    );

    let t = Instant::now();
    let undone = mesh.undo();
    println!("  undo of the last stroke   {:.2} ms ({undone})", ms(t));
    let t = Instant::now();
    let redone = mesh.redo();
    println!("  redo                      {:.2} ms ({redone})", ms(t));
    // An undo that changed the topology leaves the spatial index to be built again when the next
    // stroke starts, and what is left to undo and redo is made to fit the new vertex numbers.
    let undone = mesh.undo();
    let t = Instant::now();
    mesh.set_mode(MeshMode::Sculpt);
    println!("  set mode after an undo    {:.2} ms ({undone})", ms(t));
    println!(
        "  held to undo and redo after it  {:.1} MiB",
        mesh.undo.held_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!("  {} vertices and {} triangles at the end", mesh.geom.vertex_count(), mesh.geom.tri_count());
}
