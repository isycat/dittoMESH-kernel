//! Times brush strokes while a material is evaluated at full detail in the background, as the app does after a material
//! edit: first with nothing else running, then with the evaluation going on over and over. Then times what happens between
//! strokes, when the finished maps are given to their fill, painting while a copy of the paint is packed, and saving and opening
//! the paint.
//!
//! `cargo run --release -p dittomesh-bench --bin paint_during_detail -- <size> [detail size]`

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use dittomesh_core::dittomat::{DittoMatEvalLayer, DittoMatEvaluatorEngine};
use dittomesh_core::{MaterialLayerStack, Mesh, MultiChannelBrush, PackedPbrMaps, PbrChannelMask, primitives};

const STROKES: usize = 4;
const RIBBONS: usize = 80;
/// As the app keeps for maps in full detail: nothing.
const NO_CACHE: usize = 1 << 20;
const ALL_CHANNELS: u32 = 0x1f;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// Metal, worn at its edges, with cells over it.
fn material() -> [DittoMatEvalLayer; 3] {
    let metal = DittoMatEvalLayer {
        enable_flags: ALL_CHANNELS,
        opacity: 1.0,
        base_r: 0.85,
        base_g: 0.5,
        base_b: 0.36,
        roughness: 0.28,
        metallic: 0.95,
        scale: 6.0,
        mask_balance: 0.5,
        mask_contrast: 0.6,
        ..Default::default()
    };
    let wear = DittoMatEvalLayer { kind: 4, generator: 4, mask_kind: 1, opacity: 0.42, base_r: 0.34, height: 0.24, ..metal };
    let cells = DittoMatEvalLayer { kind: 4, blend_mode: 1, generator: 3, mask_kind: 3, opacity: 0.35, scale: 14.0, ..metal };
    [metal, wear, cells]
}

/// Colour and occlusion, roughness, metal and height, for the kernel's packed fill maps.
fn detailed_maps(size: u32) -> [Vec<u32>; 2] {
    let count = (size * size) as usize;
    let [mut base, mut aorm, mut emissive, mut normal, mut lobes] = std::array::from_fn(|_| vec![0u32; count]);
    DittoMatEvaluatorEngine::with_budget_bytes(NO_CACHE)
        .evaluate(size, &material(), &[], &[], [-1; 5], -1, &mut base, &mut aorm, &mut emissive, &mut normal, &mut lobes)
        .expect("a material that can be evaluated");
    [base, aorm]
}

fn ribbon(r: usize, n: usize) -> Vec<[f32; 3]> {
    (0..4)
        .map(|p| {
            let s = (r * 3 + p) as f32 / (RIBBONS * 3) as f32;
            [-0.8 + 1.6 * s, 0.0, 0.5 * (s * 9.0 + n as f32).sin()]
        })
        .collect()
}

struct Shown {
    pixels: [Vec<u32>; 4],
    rects: Vec<[u32; 4]>,
}

impl Shown {
    fn update(&mut self, stack: &mut MaterialLayerStack, whole: bool) {
        stack.evaluate_dirty();
        let [base, aorm, normal, emissive] = &mut self.pixels;
        stack.pack_dirty_pbr_tiles_argb_flipped(base, aorm, Some(normal), Some(emissive), &mut self.rects, whole);
    }
}

/// Milliseconds of every brush step, from the stroke to the packed texture.
fn paint(stack: &mut MaterialLayerStack, mesh: &Mesh, layer: u32, shown: &mut Shown) -> Vec<f64> {
    let brush = MultiChannelBrush {
        channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0),
        base_color: [0.9, 0.1, 0.1, 1.0],
        radius: 0.08,
        strength: 0.8,
        front_face_normal: Some([0.0, 1.0, 0.0]),
        ..Default::default()
    };
    let mut steps = Vec::new();
    for n in 0..STROKES {
        stack.begin_paint_stroke(layer);
        for r in 0..RIBBONS {
            let t = Instant::now();
            stack.paint_3d_material_ribbon(mesh, layer, &ribbon(r, n), brush, None, 1.0, [0.0; 3], 1, 1, false);
            shown.update(stack, false);
            steps.push(ms(t));
        }
        stack.end_paint_stroke();
    }
    steps
}

fn report(name: &str, mut steps: Vec<f64>) {
    steps.sort_by(f64::total_cmp);
    let at = |q: f64| steps[((steps.len() - 1) as f64 * q) as usize];
    println!("  {name:<26} {:>4} steps: p50 {:>6.2}, p95 {:>6.2}, max {:>6.2} ms", steps.len(), at(0.5), at(0.95), at(1.0));
}

fn main() {
    let args: Vec<u32> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let size = args.first().copied().unwrap_or(4096);
    let detail = args.get(1).copied().unwrap_or(size);
    let mut mesh = primitives::make_grid(2.0, 2.0, 316, 316);
    mesh.ensure_topology();
    mesh.ensure_pbvh(false);
    mesh.ensure_ray_bvh();
    println!("{size} px, material in {detail} px, {} triangles", mesh.geom.tri_count());

    let mut stack = MaterialLayerStack::new(size, size);
    let fill = stack.add_fill_layer("Material", [0.4, 0.3, 0.2, 1.0], 0.1, 0.6, 0.5);
    let paper = stack.add_paint_layer("Paint");
    stack.sync_uv_gutter(&mesh);
    let mut shown = Shown { pixels: std::array::from_fn(|_| vec![0; (size * size) as usize]), rects: vec![[0; 4]; 64] };
    shown.update(&mut stack, true);

    report("alone", paint(&mut stack, &mesh, paper, &mut shown));
    let t = Instant::now();
    let maps = detailed_maps(detail);
    println!("  one evaluation, nothing else running: {:.0} ms", ms(t));

    let (over, started) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let evaluations = scope.spawn(|| {
            let mut times = Vec::new();
            while !over.load(Ordering::Relaxed) {
                let t = Instant::now();
                started.store(true, Ordering::Relaxed);
                std::hint::black_box(detailed_maps(detail));
                times.push(ms(t));
            }
            times
        });
        while !started.load(Ordering::Relaxed) {
            std::thread::yield_now();
        }
        report("during an evaluation", paint(&mut stack, &mesh, paper, &mut shown));
        over.store(true, Ordering::Relaxed);
        let times = evaluations.join().expect("the evaluation");
        println!("  evaluations meanwhile: {}, {:.0} ms each", times.len(), times.iter().sum::<f64>() / times.len() as f64);
    });

    let [base, aorm] = maps.map(|map| map.into_iter().map(|texel| texel as i32).collect::<Vec<i32>>());
    let t = Instant::now();
    let packed = PackedPbrMaps::new(detail, detail, &base, Some(&aorm), None).expect("maps that fit");
    stack.set_fill_packed_maps(fill, packed);
    let given = ms(t);
    shown.update(&mut stack, false);
    println!("  giving the maps to the fill: {given:.0} ms, showing them: {:.0} ms", ms(t) - given);
    report("over the detailed fill", paint(&mut stack, &mesh, paper, &mut shown));

    // As the app keeps a copy of unsaved work: packed over and over here, once a minute there.
    let t = Instant::now();
    let mut snapshot = stack.snapshot();
    println!("  taking the paint for a copy: {:.2} ms", ms(t));
    let over = &AtomicBool::new(false);
    let (sent, taken) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let copies = scope.spawn(move || {
            let _background = dittomesh_core::pool::background();
            let mut times = Vec::new();
            while !over.load(Ordering::Relaxed) {
                let t = Instant::now();
                std::hint::black_box(snapshot.to_archive());
                times.push(ms(t));
                snapshot = taken.try_iter().last().unwrap_or(snapshot);
            }
            times
        });
        sent.send(stack.snapshot()).expect("the copies go on");
        report("during a copy", paint(&mut stack, &mesh, paper, &mut shown));
        over.store(true, Ordering::Relaxed);
        let times = copies.join().expect("the copies");
        println!("  copies meanwhile: {}, {:.0} ms each", times.len(), times.iter().sum::<f64>() / times.len() as f64);
    });

    let t = Instant::now();
    let archive = stack.to_archive();
    println!("  saving: {:.0} ms, {} MiB", ms(t), archive.len() >> 20);
    let texel = |stack: &MaterialLayerStack| stack.composite.base_color.data[(size * size / 2 + size / 3) as usize];
    let before = texel(&stack);
    drop(stack);
    let t = Instant::now();
    let mut opened = MaterialLayerStack::from_archive(&archive).expect("the paint that was saved");
    shown.update(&mut opened, true);
    println!("  opening and showing: {:.0} ms", ms(t));
    assert_eq!(before, texel(&opened), "the opened paint looks the same");
}
