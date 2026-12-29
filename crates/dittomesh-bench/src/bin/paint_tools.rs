//! Times the brush tools that lay single dabs on dense meshes, and baking the maps of the mesh.
//!
//! `cargo run --release -p dittomesh-bench --bin paint_tools -- <size> [grid] [brush radius in thousandths] [file]`
//!
//! With a file, writes the finished textures there, to compare the paint of two builds number by number.

use std::io::Write;
use std::time::Instant;

use dittomesh_core::material_layers::{BAKE_MAP_POSITION, BAKE_MAP_WORLD_NORMAL, bake_from_highpoly_udim};
use dittomesh_core::{ColorDepth, ColorSpace, FalloffCurve, MaterialLayerStack, Mesh, MultiChannelBrush, PbrChannelMask, SymmetryFlags, primitives};

const DABS: usize = 60;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn wavy_grid(cells: u32) -> Mesh {
    let mut mesh = primitives::make_grid(2.0, 2.0, cells, cells);
    for i in 0..mesh.geom.px.len() {
        mesh.geom.py[i] = height(mesh.geom.px[i], mesh.geom.pz[i]);
    }
    mesh.geom.recompute_normals_full();
    mesh
}

fn height(x: f32, z: f32) -> f32 {
    0.05 * (x * 7.0).sin() * (z * 5.0).cos()
}

fn place(dab: usize, tool: usize) -> [f32; 3] {
    let s = dab as f32 / DABS as f32;
    let (x, z) = (-0.8 + 1.6 * s, 0.5 * (s * 9.0 + tool as f32).sin());
    [x, height(x, z), z]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: u32| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(default);
    let (size, cells, radius) = (number(0, 4096), number(1, 316), number(2, 80) as f32 / 1000.0);

    let mut mesh = wavy_grid(cells);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    mesh.geom.ensure_adjacency();
    mesh.geom.recompute_aabb();
    println!("{size} px, {} triangles, brush radius {radius}", mesh.geom.tri_count());

    let mut stack = MaterialLayerStack::new(size, size);
    stack.add_fill_layer("Base", [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
    let layer = stack.add_paint_layer("Paint");
    stack.register_custom_channel("Wear", [0.0, 0.0, 0.0, 1.0], ColorDepth::F16Half, ColorSpace::LinearSrgb, false);
    stack.sync_uv_gutter(&mesh);
    stack.evaluate_full();

    let brush = MultiChannelBrush {
        channels: PbrChannelMask::ALL_SURFACE,
        base_color: [0.9, 0.1, 0.1, 0.9],
        metallic: 0.7,
        roughness: 0.2,
        height: 0.7,
        radius,
        strength: 0.8,
        front_face_normal: Some([0.1, 0.9, 0.2]),
        front_face_min_dot: 0.05,
        ..Default::default()
    };
    let (soft, both) = (FalloffCurve::Smooth, SymmetryFlags(SymmetryFlags::X.0 | SymmetryFlags::Z.0));
    let picture: Vec<u8> = (0..64 * 64 * 4).map(|i| if i % 4 == 3 { 200 } else { (i * 37 % 251) as u8 }).collect();
    type Tool<'a> = Box<dyn FnMut(&mut MaterialLayerStack, [f32; 3], [f32; 3]) -> u32 + 'a>;
    let mesh_ref = &mesh;
    let tools: Vec<(&str, Tool)> = vec![
        ("material", Box::new(|s, _, at| s.paint_3d_material_dab(mesh_ref, layer, at, brush, None, 1.0, [0.0; 3], 1, 1, false))),
        ("mirrored", Box::new(|s, _, at| {
            s.paint_3d_material_dab(mesh_ref, layer, at, MultiChannelBrush { symmetry: both, ..brush }, None, 1.0, [0.0; 3], 1, 1, false)
        })),
        ("erase", Box::new(|s, _, at| s.paint_3d_material_dab(mesh_ref, layer, at, MultiChannelBrush { strength: 0.3, ..brush }, None, 1.0, [0.0; 3], 1, 1, true))),
        ("plain", Box::new(|s, _, at| s.paint_3d_dab(mesh_ref, layer, at, MultiChannelBrush { symmetry: both, base_color: [0.1, 0.6, 0.2, 1.0], ..brush }))),
        ("smudge", Box::new(|s, from, at| s.paint_3d_smudge_dab(mesh_ref, layer, from, at, radius, 0.8, soft))),
        ("clone", Box::new(|s, _, at| {
            let from = [at[0], height(at[0], at[2] + 0.3), at[2] + 0.3];
            s.paint_3d_clone_dab(mesh_ref, layer, from, at, radius, 0.8, soft, SymmetryFlags::X, [0.0; 3], 1, 1)
        })),
        ("stencil", Box::new(|s, _, at| {
            let brush = MultiChannelBrush { symmetry: SymmetryFlags::X, ..brush };
            s.paint_3d_stencil_dab(mesh_ref, layer, at, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], radius * 1.7, 0.4, 0, 64, 64, Some(&picture), brush)
        })),
        ("custom", Box::new(|s, _, at| s.paint_custom_3d_dab(mesh_ref, layer, "Wear", at, [0.8, 0.8, 0.8, 1.0], radius, 0.8, soft, both))),
        ("mask", Box::new(|s, _, at| s.paint_mask_3d_dab(mesh_ref, layer, at, 0.0, radius, 0.3, soft, SymmetryFlags::X))),
    ];
    println!("  tool        dab p50    p95 | composite p50    p95  (ms)");
    for (n, (name, mut dab)) in tools.into_iter().enumerate() {
        let (mut paint, mut blend) = (Vec::new(), Vec::new());
        stack.begin_paint_stroke(layer);
        for i in 0..DABS {
            let t = Instant::now();
            assert!(dab(&mut stack, place(i.max(1) - 1, n), place(i, n)) > 0, "{name} painted nothing");
            paint.push(ms(t));
            let t = Instant::now();
            stack.evaluate_dirty();
            blend.push(ms(t));
        }
        stack.end_paint_stroke();
        let at = |times: &mut Vec<f64>, q: f64| {
            times.sort_by(f64::total_cmp);
            times[((times.len() - 1) as f64 * q) as usize]
        };
        println!(
            "  {name:<10} {:>8.2} {:>6.2} | {:>13.2} {:>6.2}",
            at(&mut paint, 0.5), at(&mut paint, 0.95), at(&mut blend, 0.5), at(&mut blend, 0.95)
        );
    }
    let t = Instant::now();
    let maps = bake_from_highpoly_udim(&mesh, None, size, size, 1, 1, 0.0, 1, 0, BAKE_MAP_WORLD_NORMAL | BAKE_MAP_POSITION, false);
    println!("  baking normals and positions {:.0} ms", ms(t));
    let t = Instant::now();
    stack.bake_face_groups(&mut mesh);
    println!("  baking face groups for the painted layers {:.0} ms", ms(t));

    if let Some(path) = args.get(3) {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path).expect("a file to write"));
        let mut put = |value: f32| out.write_all(&value.to_le_bytes()).expect("room for the file");
        let set = &stack.composite;
        set.base_color.data.iter().flatten().copied().for_each(&mut put);
        for i in 0..set.metallic.data.len() {
            [set.metallic.data[i][0], set.roughness.data[i][0], set.height.data[i][0]].into_iter().for_each(&mut put);
        }
        set.custom.values().flat_map(|map| map.data.iter()).flatten().copied().for_each(&mut put);
        let mut kinds: Vec<_> = maps.into_iter().collect();
        kinds.sort_by_key(|(kind, _)| *kind as u32);
        kinds.iter().flat_map(|(_, map)| map.data.iter()).flatten().copied().for_each(&mut put);
    }
}
