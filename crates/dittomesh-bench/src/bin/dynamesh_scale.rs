//! Times a whole-mesh remesh (DynaMesh) of an icosphere, with vertex colour, a mask and face sets
//! to carry over, then its undo and redo. Prints the time of each stage, the peak memory of the
//! process and a fingerprint of the result, which must be the same on every run and machine.
//!
//! `cargo run --release -p dittomesh-bench --bin dynamesh_scale -- [subdivisions] [edge length in hundred-thousandths] [rounds] [0 new | 1 old remesh] [texture size, to also time a painted remesh]`

use std::time::Instant;

use dittomesh_core::attr::{AttrColumn, AttrDomain, semantic};
use dittomesh_core::material_layers::{MaterialLayerKind, MaterialLayerStack};
use dittomesh_core::{DynaMeshParams, DynaSize, Mesh, RemeshEngine, primitives, set_remesh_engine};

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// Peak resident memory of this process in MiB, where the system tells.
fn peak_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("VmHWM:")?.trim().strip_suffix("kB")?.trim().parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

fn fingerprint(mesh: &Mesh) -> u64 {
    let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = |word: u32| fingerprint = (fingerprint ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
    for v in 0..mesh.geom.vertex_count() {
        fold(mesh.geom.px[v].to_bits());
        fold(mesh.geom.py[v].to_bits());
        fold(mesh.geom.pz[v].to_bits());
    }
    mesh.geom.tri_indices.iter().for_each(|&i| fold(i));
    if let Some(AttrColumn::Vec4(colour)) = mesh.attrs.columns.get(&(AttrDomain::Vertex, semantic::COLOR0.to_string())) {
        colour.iter().flatten().for_each(|c| fold(c.to_bits()));
    }
    fingerprint
}

fn source(subdivisions: u32) -> Mesh {
    let mut mesh = primitives::make_icosphere(1.0, subdivisions);
    mesh.geom.recompute_normals_full();
    let vc = mesh.geom.vertex_count();
    let faces = mesh.geom.tri_to_face.iter().copied().max().map_or(0, |f| f as usize + 1);
    let colour = (0..vc).map(|v| [mesh.geom.px[v] * 0.5 + 0.5, mesh.geom.py[v] * 0.5 + 0.5, mesh.geom.pz[v] * 0.5 + 0.5, 1.0]).collect();
    let mask = (0..vc).map(|v| if mesh.geom.px[v] > 0.0 { 1.0 } else { 0.0 }).collect();
    let mut sets = vec![0i32; faces];
    for t in 0..mesh.geom.tri_count() {
        sets[mesh.geom.tri_to_face[t] as usize] = 1 + i32::from(mesh.geom.py[mesh.geom.tri_indices[t * 3] as usize] > 0.0);
    }
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(colour));
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SCULPT_MASK.to_string()), AttrColumn::F32(mask));
    mesh.attrs.columns.insert((AttrDomain::Face, semantic::FACE_SET.to_string()), AttrColumn::I32(sets));
    mesh
}

/// Remeshes a UV sphere three times with a painted layer of `size` texels a side: the first
/// remesh resamples every texel, the later ones copy them.
fn paint(template: &Mesh, edge: f32, size: u32) {
    let mut mesh = primitives::make_uv_sphere(1.0, 1024, 512);
    mesh.geom.recompute_normals_full();
    let _ = template;
    let mut stack = MaterialLayerStack::new(size, size);
    stack.add_paint_layer("paint");
    if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut stack.layers[0].kind {
        let (channels, alpha) = (std::sync::Arc::make_mut(channels), std::sync::Arc::make_mut(paint_alpha));
        for y in 0..size as usize {
            for x in 0..size as usize {
                let (u, v) = (x as f32 / size as f32, y as f32 / size as f32);
                let at = y * size as usize + x;
                channels.base_color.data[at] = [0.5 + 0.5 * (u * 300.0).sin(), 0.5 + 0.5 * (v * 300.0).sin(), u, 1.0];
                channels.roughness.data[at] = [v];
                channels.metallic.data[at] = [u, 1.0];
                alpha.data[at] = [1.0; 4];
            }
        }
    }
    for round in 0..3 {
        let t = Instant::now();
        let report = mesh
            .dynamesh_painted(&DynaMeshParams { size: DynaSize::EdgeLength(edge), max_quads: u32::MAX, ..Default::default() }, None, &mut stack)
            .expect("remesh");
        let p = report.paint;
        println!(
            "painted {size} round {round}: {:.1} ms, of which paint {:.1} ms (layout {:.0}, old cover {:.0}, texel map {:.0}, doubtful quads {:.0}, textures {:.0}, history {:.0}) | {} charts, {} texels copied, {} resampled, {} new, {:.1} texels per unit",
            ms(t),
            p.ms,
            p.stage_ms[0],
            p.stage_ms[1],
            p.stage_ms[2],
            p.stage_ms[3],
            p.stage_ms[4],
            p.stage_ms[5],
            p.charts,
            p.texels_copied,
            p.texels_resampled,
            p.texels_new,
            p.texel_scale
        );
    }
    println!("peak memory with paint {:.0} MiB", peak_mib());
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let subdivisions = args.first().copied().unwrap_or(8);
    let edge = args.get(1).copied().unwrap_or(400) as f32 / 100_000.0;
    let rounds = args.get(2).copied().unwrap_or(5).max(1);
    let old = args.get(3).copied().unwrap_or(0) == 1;

    let template = source(subdivisions);
    println!(
        "{} vertices and {} triangles to quads of {edge}, {} remesh, {rounds} rounds",
        template.geom.vertex_count(),
        template.geom.tri_count(),
        if old { "old" } else { "new" }
    );
    let start_mib = peak_mib();

    let mut best = f64::MAX;
    let mut last = None;
    for round in 0..rounds {
        let mut mesh = template.clone();
        let t = Instant::now();
        if old {
            set_remesh_engine(RemeshEngine::Legacy);
            let result = mesh.voxel_remesh(edge, 0);
            let took = ms(t);
            best = best.min(took);
            println!("round {round}: {took:.1} ms, {} quads", result.face_count);
        } else {
            let report = mesh
                .dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(edge), max_quads: u32::MAX, ..Default::default() }, None)
                .expect("remesh");
            let took = ms(t);
            best = best.min(took);
            let s = report.stage_ms;
            println!(
                "round {round}: {took:.1} ms, {} quads | rays {:.1} runs {:.1} repair {:.1} edges {:.1} surface {:.1} normals {:.1} attributes {:.1} hand-over {:.1}",
                report.result.face_count, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]
            );
        }
        last = Some(mesh);
    }
    if let Some(size) = args.get(4).copied().filter(|s| *s >= 64) {
        paint(&template, edge, size);
    }
    let mut mesh = last.expect("one round");
    let after = fingerprint(&mesh);
    let t = Instant::now();
    assert!(mesh.undo());
    let undo = ms(t);
    let t = Instant::now();
    assert!(mesh.redo());
    let redo = ms(t);
    assert_eq!(fingerprint(&mesh), after, "redo did not restore the remesh");
    println!(
        "best {best:.1} ms, undo {undo:.2} ms, redo {redo:.2} ms, peak memory {:.0} MiB ({:.0} MiB before the first remesh), fingerprint {after:016x}",
        peak_mib(),
        start_mib
    );
}
