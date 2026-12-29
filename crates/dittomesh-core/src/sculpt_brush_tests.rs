//! What single brushes do to a mesh, on both sides of a mirror and with masks.

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::primitives;
use crate::scene::{Mesh, MeshMode};
use crate::sculpt::{BrushAlpha, BrushKind, BrushParams, FalloffCurve, SymmetryFlags};
use crate::sculpt_filters::AutoMaskFlags;

type Point = [f32; 3];

fn positions(mesh: &Mesh) -> Vec<Point> {
    (0..mesh.geom.vertex_count()).map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]).collect()
}

fn away(a: Point, b: Point) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
}

fn sculpt(mesh: &mut Mesh, start: Point, normal: Point, params: BrushParams, path: &[Point]) {
    mesh.set_mode(MeshMode::Sculpt);
    mesh.begin_sculpt_stroke(params.kind, start);
    for &to in path {
        mesh.sculpt_stroke_to(to, normal, params, 0.1);
    }
    mesh.end_sculpt_stroke();
}

fn brush(kind: BrushKind) -> BrushParams {
    BrushParams { kind, radius: 0.35, strength: 0.5, ..Default::default() }
}

fn mirrored(params: BrushParams) -> BrushParams {
    BrushParams { symmetry: SymmetryFlags::X, ..params }
}

/// A sphere with every vertex in the exact mirror image of another.
fn sphere() -> Mesh {
    primitives::make_uv_sphere(1.0, 64, 48)
}

/// How far the mesh is from its own mirror image, at worst.
fn asymmetry(mesh: &Mesh, before: &[Point]) -> f32 {
    let now = positions(mesh);
    let key = |p: Point| [(p[0] * 1e3).round() as i32, (p[1] * 1e3).round() as i32, (p[2] * 1e3).round() as i32];
    let places: std::collections::HashMap<[i32; 3], usize> = before.iter().enumerate().map(|(v, &p)| (key(p), v)).collect();
    let mut worst = 0.0f32;
    let mut pairs = 0;
    for (v, &p) in before.iter().enumerate() {
        let Some(&twin) = places.get(&key([-p[0], p[1], p[2]])) else { continue };
        pairs += 1;
        let image = [-now[twin][0], now[twin][1], now[twin][2]];
        worst = worst.max(away(now[v], image));
    }
    assert!(pairs > before.len() / 2, "only {pairs} pairs");
    worst
}

fn largest_move(mesh: &Mesh, before: &[Point]) -> f32 {
    positions(mesh).iter().zip(before).map(|(a, b)| away(*a, *b)).fold(0.0, f32::max)
}

#[test]
fn both_sides_of_a_mirrored_stroke_match() {
    let kinds = [
        BrushKind::Grab,
        BrushKind::Elastic,
        BrushKind::SnakeHook,
        BrushKind::Pose,
        BrushKind::Thumb,
        BrushKind::Nudge,
        BrushKind::Twist,
        BrushKind::Layer,
        BrushKind::Draw,
    ];
    for kind in kinds {
        for start_x in [0.6f32, 0.2] {
            let mut mesh = sphere();
            mesh.set_mode(MeshMode::Sculpt);
            let before = positions(&mesh);
            let start = [start_x, 0.0, (1.0 - start_x * start_x).sqrt()];
            // A brush that drags follows the pointer off the surface, the others stay on it. They are
            // faint here, so that they do not lift the surface away from the path.
            let strength = if kind.drags() { 0.5 } else { 0.05 };
            let on_surface = |p: Point| if kind.drags() { p } else { p.map(|x| x / away(p, [0.0; 3])) };
            let path: Vec<Point> = (1..=10).map(|i| on_surface([start[0] + 0.05 * i as f32, 0.01 * i as f32, start[2]])).collect();
            sculpt(&mut mesh, start, start, mirrored(BrushParams { strength, ..brush(kind) }), &path);
            let moved = largest_move(&mesh, &before);
            assert!(moved > 0.002, "{kind:?} moved {moved}");
            let off = asymmetry(&mesh, &before);
            assert!(off < moved * 0.02, "{kind:?} from {start_x}: {off} of {moved}");
        }
    }
}

#[test]
fn a_mirrored_stroke_leaves_no_step_where_the_passes_meet() {
    let mut mesh = primitives::make_grid(2.0, 2.0, 200, 200);
    mesh.set_mode(MeshMode::Sculpt);
    let params = BrushParams { strength: 1.0, ..mirrored(brush(BrushKind::Draw)) };
    mesh.begin_sculpt_stroke(BrushKind::Draw, [0.2, 0.0, 0.0]);
    mesh.sculpt_dab([0.2, 0.0, 0.0], [0.0, 1.0, 0.0], params);
    mesh.end_sculpt_stroke();
    let top = mesh.geom.py.iter().copied().fold(0.0, f32::max);
    let step = mesh
        .geom
        .tri_indices
        .chunks_exact(3)
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2])])
        .map(|(a, b)| (mesh.geom.py[a as usize] - mesh.geom.py[b as usize]).abs())
        .fold(0.0, f32::max);
    assert!(top > 0.05 && step < top * 0.15, "a step of {step} on {top}");
}

#[test]
fn layer_leaves_an_even_band() {
    for invert in [0, 1] {
        let mut mesh = primitives::make_grid(4.0, 4.0, 80, 80);
        let params = BrushParams { invert, falloff: FalloffCurve::Constant, ..brush(BrushKind::Layer) };
        let path: Vec<Point> = (0..=20).map(|i| [-1.0 + 0.1 * i as f32, 0.0, 0.0]).collect();
        sculpt(&mut mesh, path[0], [0.0, 1.0, 0.0], params, &path);
        let along: Vec<f32> = (0..mesh.geom.vertex_count())
            .filter(|&v| mesh.geom.pz[v].abs() < 0.01 && mesh.geom.px[v].abs() < 0.9)
            .map(|v| mesh.geom.py[v] * if invert == 1 { -1.0 } else { 1.0 })
            .collect();
        let height = 0.5 * 0.35 * 0.22;
        assert!(along.len() > 30 && along.iter().all(|y| (y - height).abs() < height * 0.05), "{along:?}");
    }
}

#[test]
fn pose_turns_by_the_drag_and_not_by_its_steps() {
    let shape = |steps: usize, back: bool| {
        let mut mesh = sphere();
        mesh.set_mode(MeshMode::Sculpt);
        let start = [0.0, 0.0, 1.0];
        let mut path: Vec<Point> = (1..=steps).map(|i| [0.3 * i as f32 / steps as f32, 0.0, 1.0]).collect();
        if back {
            path.push(start);
        }
        let before = positions(&mesh);
        sculpt(&mut mesh, start, start, BrushParams { strength: 1.0, ..brush(BrushKind::Pose) }, &path);
        (positions(&mesh), before)
    };
    let (once, before) = shape(1, false);
    let (often, _) = shape(20, false);
    let apart = once.iter().zip(&often).map(|(a, b)| away(*a, *b)).fold(0.0, f32::max);
    let moved = once.iter().zip(&before).map(|(a, b)| away(*a, *b)).fold(0.0, f32::max);
    assert!(moved > 0.1 && apart < 1e-4, "{apart} apart, moved {moved}");
    let (returned, before) = shape(20, true);
    assert!(returned.iter().zip(&before).all(|(a, b)| away(*a, *b) < 1e-5));
}

#[test]
fn grab_that_grows_and_shrinks_ends_like_one_of_its_last_size() {
    for symmetry in [SymmetryFlags::NONE, SymmetryFlags::X] {
        let end = |radii: &[f32]| {
            let mut mesh = primitives::make_uv_sphere(1.0, 128, 96);
            mesh.set_mode(MeshMode::Sculpt);
            let start = [0.6, 0.0, 0.8];
            mesh.begin_sculpt_stroke(BrushKind::Grab, start);
            for (i, &radius) in radii.iter().enumerate() {
                let to = [0.6 + 0.3 * (i + 1) as f32 / radii.len() as f32, 0.0, 0.8];
                mesh.sculpt_stroke_to(to, start, BrushParams { radius, symmetry, ..brush(BrushKind::Grab) }, 0.1);
            }
            mesh.end_sculpt_stroke();
            assert!(mesh.pbvh.leaves.len() > 8);
            positions(&mesh)
        };
        let steady = end(&[0.4]);
        for radii in [[0.05, 0.2, 0.4], [0.05, 0.8, 0.4]] {
            let worst = end(&radii).iter().zip(&steady).map(|(a, b)| away(*a, *b)).fold(0.0, f32::max);
            assert!(worst < 1e-5, "{radii:?} {symmetry:?}: {worst}");
        }
    }
}

#[test]
fn a_stencil_is_as_deep_as_the_plain_brush_and_mirrored() {
    let mut mesh = sphere();
    mesh.set_mode(MeshMode::Sculpt);
    let before = positions(&mesh);
    let start = [0.6, 0.0, 0.8];
    let params = mirrored(brush(BrushKind::Draw));
    let stamp = |mesh: &mut Mesh, alpha: Option<BrushAlpha>| {
        mesh.set_brush_alpha(alpha);
        mesh.begin_sculpt_stroke(BrushKind::Draw, start);
        mesh.sculpt_dab(start, start, params);
        mesh.end_sculpt_stroke();
    };
    let mut plain = mesh.clone();
    stamp(&mut plain, None);
    // Brighter to one corner, so that it differs from itself turned or flipped.
    let data = (0..64).map(|i| ((i % 8) * 2 + i / 8) as f32 / 21.0).collect();
    stamp(&mut mesh, Some(BrushAlpha { width: 8, height: 8, data }));
    let (deep, flat) = (largest_move(&mesh, &before), largest_move(&plain, &before));
    assert!(deep > flat * 0.2 && deep <= flat, "{deep} against {flat}");
    assert!(asymmetry(&mesh, &before) < deep * 0.03, "{} of {deep}", asymmetry(&mesh, &before));
}

#[test]
fn painting_a_mask_shows_the_one_that_was_off() {
    let mut mesh = primitives::make_uv_sphere(1.0, 128, 96);
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    let vc = mesh.geom.vertex_count();
    let masked: Vec<f32> = mesh.geom.pz.iter().map(|&z| if z < -0.5 { 1.0 } else { 0.0 }).collect();
    mesh.attrs.ensure_sculpt_mask(vc).copy_from_slice(&masked);
    mesh.set_mask_enabled(false);
    mesh.sync_moonshine_render_buffer();
    mesh.clear_gpu_dirty_ranges();
    let mut fresh = mesh.clone();
    for mesh in [&mut mesh, &mut fresh] {
        mesh.begin_sculpt_stroke(BrushKind::Mask, [0.0, 0.0, 1.0]);
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], BrushParams { secondary: 1.0, ..brush(BrushKind::Mask) });
        mesh.end_sculpt_stroke();
    }
    fresh.dirty.mark_all_dirty(vc as u32);
    mesh.sync_moonshine_render_buffer();
    fresh.sync_moonshine_render_buffer();
    let bytes = |mesh: &Mesh| format!("{:?}", mesh.geom.moonshine_vertices);
    assert!(bytes(&mesh) == bytes(&fresh), "part of the mask is not drawn");
}

#[test]
fn cloth_and_scrape_spare_what_auto_masking_protects() {
    for kind in [BrushKind::Cloth, BrushKind::MultiPlaneScrape] {
        let mut mesh = primitives::make_grid(1.0, 1.0, 40, 40);
        mesh.geom.py.iter_mut().zip(&mesh.geom.px).for_each(|(y, x)| *y = 0.1 * (x * 20.0).sin());
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        let before = positions(&mesh);
        let edge = |p: &Point| p[0].abs() > 0.499 || p[2].abs() > 0.499;
        mesh.set_auto_mask_flags(AutoMaskFlags::BOUNDARY_EDGES);
        let params = BrushParams { radius: 0.6, strength: 0.5, ..brush(kind) };
        mesh.begin_sculpt_stroke(kind, [0.4, 0.0, 0.0]);
        mesh.sculpt_dab([0.4, 0.0, 0.0], [0.0, 1.0, 0.0], params);
        mesh.end_sculpt_stroke();
        assert!(largest_move(&mesh, &before) > 1e-3);
        for (then, now) in before.iter().zip(positions(&mesh)).filter(|(then, _)| edge(then)) {
            assert_eq!(*then, now, "{kind:?}");
        }
    }
}

#[test]
fn scrape_ignores_a_mask_that_is_off() {
    let mut mesh = sphere();
    mesh.set_mode(MeshMode::Sculpt);
    let vc = mesh.geom.vertex_count();
    mesh.attrs.ensure_sculpt_mask(vc).fill(1.0);
    mesh.set_mask_enabled(false);
    let before = positions(&mesh);
    let to = [0.0, 0.0, 0.95];
    sculpt(&mut mesh, to, [0.0, 0.0, 1.0], BrushParams { strength: 1.0, ..brush(BrushKind::MultiPlaneScrape) }, &[to]);
    assert!(largest_move(&mesh, &before) > 1e-3);
}

#[test]
fn front_faces_spare_the_back_of_a_thin_wall_without_the_table_of_triangles() {
    let mut mesh = primitives::make_uv_sphere(1.0, 64, 48);
    mesh.geom.pz.iter_mut().for_each(|z| *z *= 0.05);
    mesh.geom.recompute_normals_full();
    mesh.pbvh.invalidate();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.geom.adjacency.vert_tris_valid = false;
    mesh.set_auto_mask_flags(AutoMaskFlags::FRONT_FACES);
    let (before, normals) = (positions(&mesh), mesh.geom.nz.clone());
    mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 0.05]);
    mesh.sculpt_dab([0.0, 0.0, 0.05], [0.0, 0.0, 1.0], brush(BrushKind::Draw));
    assert!(!mesh.geom.adjacency.vert_tris_valid, "dynamic topology would build it again for every dab");
    mesh.end_sculpt_stroke();
    assert!(largest_move(&mesh, &before) > 0.01);
    for ((then, now), nz) in before.iter().zip(positions(&mesh)).zip(normals) {
        assert!(nz > 0.0 || *then == now);
    }
}

#[test]
fn sculpting_works_where_a_height_map_moved_the_surface() {
    use crate::material_layers::MaterialLayerStack;
    let mut mesh = primitives::make_grid(1.0, 1.0, 100, 100);
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    let stack = MaterialLayerStack::new(64, 64);
    assert!(stack.displace_mesh_from_height(&mut mesh, 4.0, 0.0) > 0);
    let top = mesh.geom.py[0];
    assert!(top.abs() > 1.0, "{top}");
    let before = positions(&mesh);
    mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, top, 0.0]);
    mesh.sculpt_dab([0.0, top, 0.0], [0.0, 1.0, 0.0], brush(BrushKind::Draw));
    mesh.end_sculpt_stroke();
    assert!(largest_move(&mesh, &before) > 0.01);
}

#[test]
fn a_picture_nobody_took_survives_a_mesh_that_shrinks() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    mesh.set_mode(MeshMode::Sculpt);
    mesh.ensure_pbvh(true);
    let picture = |mesh: &mut Mesh| {
        let mut cache = std::mem::take(&mut mesh.surface_cache);
        cache.sync_with_modifiers(mesh);
        mesh.clear_gpu_dirty_ranges();
        cache.dirty_render_full = false;
        cache.dirty_render_ranges.clear();
        assert_eq!(cache.vertices.len(), mesh.geom.vertex_count());
        let ends = cache.patch.vertex_ranges.iter().map(|range| range.end() as usize);
        assert!(ends.max().unwrap_or(0) <= cache.vertices.len());
        mesh.surface_cache = cache;
    };
    picture(&mut mesh);
    let before = mesh.geom.vertex_count();
    let simplify = BrushParams { radius: 0.25, secondary: 0.12, ..brush(BrushKind::Simplify) };
    let draw = BrushParams { radius: 0.02, strength: 0.1, ..brush(BrushKind::Draw) };
    mesh.begin_sculpt_stroke(BrushKind::Simplify, [0.0, 0.0, 1.0]);
    for step in 0..200 {
        let (height, turn) = (1.0 - step as f32 / 100.0, step as f32 * 2.4);
        let width = (1.0 - height * height).max(0.0).sqrt();
        mesh.sculpt_dab([width * turn.cos(), width * turn.sin(), height], [0.0, 0.0, 1.0], simplify);
        picture(&mut mesh);
        // The next step takes away the vertices that this one changes.
        let last = positions(&mesh)[mesh.geom.vertex_count() - 1];
        mesh.sculpt_dab(last, last, draw);
        picture(&mut mesh);
    }
    mesh.end_sculpt_stroke();
    assert!(mesh.geom.vertex_count() * 2 < before, "{} of {before}", mesh.geom.vertex_count());
}

#[test]
fn dynamic_topology_keeps_groups_materials_and_bones() {
    let mut mesh = primitives::make_grid(2.0, 2.0, 4, 4);
    mesh.ensure_topology();
    let left = |x: f32| x < 0.0;
    let topo = mesh.topo.as_ref().unwrap();
    let mut ring = Vec::new();
    let side: Vec<i32> = (0..topo.total_face_slots() as u32)
        .map(|f| {
            topo.face_vertices(f, &mut ring);
            if left(ring.iter().map(|&v| mesh.geom.px[v as usize]).sum::<f32>()) { 3 } else { 5 }
        })
        .collect();
    let faces = side.len();
    mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32(side.clone()));
    mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(side.iter().map(|&s| s as u32).collect()));
    mesh.attrs.face_hide.resize(faces, false);
    (0..faces).filter(|&f| side[f] == 5).for_each(|f| mesh.attrs.face_hide.set(f, true));
    let vc = mesh.geom.vertex_count();
    mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(vec![[2, 7, 0, 0]; vc]));
    mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(vec![[0.75, 0.25, 0.0, 0.0]; vc]));
    let depth: Vec<f32> = mesh.geom.px.iter().map(|x| x * 2.0 + 1.0).collect();
    mesh.attrs.set_column(AttrDomain::Vertex, "depth", AttrColumn::F32(depth));
    mesh.set_mode(MeshMode::Sculpt);

    mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0; 3]);
    assert!(mesh.dyntopo_refine_in_sphere([0.1, 0.0, 0.0], 0.8, 0.05) > 0);
    mesh.dyntopo_refine_in_sphere([-0.3, 0.0, 0.2], 0.8, 0.05);
    mesh.end_sculpt_stroke();
    assert!(mesh.geom.tri_count() > 200);

    let Some(AttrColumn::I32(groups)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { panic!() };
    let Some(AttrColumn::U32(slots)) = mesh.attrs.get(AttrDomain::Face, semantic::MATERIAL_SLOT) else { panic!() };
    for (t, tri) in mesh.geom.tri_indices.chunks_exact(3).enumerate() {
        let x = tri.iter().map(|&v| mesh.geom.px[v as usize]).sum::<f32>();
        let face = mesh.geom.tri_to_face[t] as usize;
        let expected = if left(x) { 3 } else { 5 };
        assert_eq!((groups[face], slots[face], mesh.attrs.face_hide.get(face)), (expected, expected as u32, expected == 5), "at {x}");
    }
    let Some(AttrColumn::U16x4(bones)) = mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
    let weights = mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).unwrap();
    let depth = mesh.attrs.get_f32(AttrDomain::Vertex, "depth").unwrap();
    for v in 0..mesh.geom.vertex_count() {
        assert_eq!(bones[v][..2], [2, 7], "vertex {v}");
        assert!((weights[v][0] - 0.75).abs() < 1e-5 && (weights[v][1] - 0.25).abs() < 1e-5);
        assert!((depth[v] - (mesh.geom.px[v] * 2.0 + 1.0)).abs() < 1e-3, "{} at {}", depth[v], mesh.geom.px[v]);
    }
}

/// One long step of a brush smaller than the edges around it still moves the surface all the way along the arc.
#[test]
fn tiny_brushes_sculpt_unbroken_lines() {
    for kind in [BrushKind::Draw, BrushKind::Mask] {
        let mut mesh = primitives::make_uv_sphere(1.0, 512, 256);
        mesh.set_mode(MeshMode::Sculpt);
        let before = positions(&mesh);
        let at = |turn: f32| [turn.sin() * 0.3f32.cos(), 0.3f32.sin(), turn.cos() * 0.3f32.cos()];
        let params = BrushParams { kind, radius: 0.002, strength: 1.0, secondary: 1.0, ..Default::default() };
        sculpt(&mut mesh, at(-0.4), at(0.0), params, &[at(-0.4), at(0.4)]);
        let mask = mesh.attrs.sculpt_mask().map(<[f32]>::to_vec);
        let now = positions(&mesh);
        let touched: Vec<Point> = (0..now.len())
            .filter(|&v| if kind == BrushKind::Mask { mask.as_ref().unwrap()[v] > 0.05 } else { away(now[v], before[v]) > 1e-6 })
            .map(|v| before[v])
            .collect();
        // The longest edges there are about 0.017.
        for i in 0..=200 {
            let place = at(-0.4 + 0.8 * i as f32 / 200.0);
            let nearest = touched.iter().map(|&p| away(p, place)).fold(f32::INFINITY, f32::min);
            assert!(nearest < 0.018, "{kind:?}: nothing within {nearest} at {i}");
        }
        let astray = touched.iter().filter(|p| (p[1] - 0.3f32.sin()).abs() > 0.06).count();
        assert_eq!(astray, 0, "{kind:?} touches the surface far from the stroke");
    }
}

/// Dynamic topology gives a tiny brush on large faces something to shape.
#[test]
fn tiny_brushes_refine_large_faces() {
    let mut mesh = primitives::make_grid(2.0, 2.0, 4, 4);
    mesh.set_mode(MeshMode::Sculpt);
    let (center, radius) = ([0.11, 0.0, 0.07], 1e-4);
    for _ in 0..12 {
        mesh.dyntopo_refine_in_sphere(center, radius, 3e-5);
    }
    let before = positions(&mesh);
    mesh.begin_sculpt_stroke(BrushKind::Draw, center);
    let params = BrushParams { kind: BrushKind::Draw, radius, strength: 1.0, ..Default::default() };
    assert!(mesh.sculpt_dab(center, [0.0, 1.0, 0.0], params).modified_vertices > 5);
    mesh.end_sculpt_stroke();
    assert!(largest_move(&mesh, &before) > radius * 0.1);
}

/// The middle length of the edges within `reach` of `at`, and how many triangles lie there.
fn edges_near(mesh: &Mesh, at: Point, reach: f32) -> (f32, usize) {
    let points = positions(mesh);
    let mut lengths = Vec::new();
    for tri in mesh.geom.tri_indices.chunks(3) {
        let corners = [0, 1, 2].map(|k| points[tri[k] as usize]);
        if corners.iter().all(|&corner| away(corner, at) < reach) {
            lengths.extend((0..3).map(|k| away(corners[k], corners[(k + 1) % 3])));
        }
    }
    lengths.sort_by(f32::total_cmp);
    (lengths[lengths.len() / 2], lengths.len() / 3)
}

fn assert_closed(mesh: &Mesh) {
    let mut edges = std::collections::HashMap::new();
    for tri in mesh.geom.tri_indices.chunks(3) {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    assert!(edges.values().all(|&count| count == 2), "every edge has two triangles");
}

#[test]
fn remesh_sets_the_detail_whether_the_mesh_is_finer_or_coarser() {
    let top = [0.0, 0.0, 1.0];
    let cases: [(&str, Mesh, f32); 4] = [
        ("finer", primitives::make_icosphere(1.0, 6), 0.05),
        ("finer quads", primitives::make_quad_sphere(1.0, 48), 0.08),
        ("coarser", primitives::make_icosphere(1.0, 3), 0.013),
        ("coarser quads", primitives::make_quad_sphere(1.0, 8), 0.05),
    ];
    for (name, mut mesh, detail) in cases {
        let params = BrushParams { radius: 0.4, secondary: detail, ..brush(BrushKind::Remesh) };
        let shape = positions(&mesh);
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::Remesh, top);
        let changes: Vec<u32> = (0..32).map(|_| mesh.sculpt_dab(top, top, params).modified_vertices).collect();
        mesh.end_sculpt_stroke();
    assert!(changes[0] > 0 && changes[28..] == [0; 4], "{name} settles: {changes:?}");
        let (length, _) = edges_near(&mesh, top, 0.35);
        assert!((0.75..1.25).contains(&(length / detail)), "{name}: {length}");
        assert_eq!(mesh.geom.vertex_count() > shape.len(), name.starts_with("coarser"), "{name}");
        assert_closed(&mesh);
        assert!(mesh.undo());
        assert_eq!(positions(&mesh).len(), shape.len(), "{name}: undone");

        let mut lowered = mesh;
        let params = BrushParams { kind: BrushKind::Simplify, ..params };
        sculpt(&mut lowered, top, top, params, &[top; 4]);
        assert!(lowered.geom.vertex_count() <= shape.len(), "{name}: Simplify adds nothing");
    }
}

#[test]
fn remesh_and_simplify_work_on_both_sides_of_a_mirror() {
    let (right, left) = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
    for (kind, detail) in [(BrushKind::Remesh, 0.02), (BrushKind::Remesh, 0.1), (BrushKind::Simplify, 0.1)] {
        let mut mesh = primitives::make_icosphere(1.0, 5);
        let (_, before) = edges_near(&mesh, right, 0.35);
        sculpt(&mut mesh, right, right, mirrored(BrushParams { radius: 0.4, secondary: detail, ..brush(kind) }), &[right; 12]);
        for side in [right, left] {
            let (_, after) = edges_near(&mesh, side, 0.35);
            assert!(if detail < 0.05 { after > before * 2 } else { after * 2 < before }, "{kind:?} {detail}: {before} to {after}");
        }
        assert_closed(&mesh);
    }
}

#[test]
fn remesh_keeps_the_uvs_and_spares_what_is_masked() {
    let middle = [0.0; 3];
    let up = [0.0, 1.0, 0.0];
    let params = BrushParams { radius: 0.4, secondary: 0.03, ..brush(BrushKind::Remesh) };
    // A flat sheet, whose UVs are its places.
    let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
    let flat = |points: &[Point], v: u32| [points[v as usize][0], points[v as usize][0] + 2.0 * (points[v as usize][1] + points[v as usize][2])];
    let points = positions(&mesh);
    let uvs = mesh.geom.tri_indices.iter().map(|&v| flat(&points, v)).collect();
    mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
    let before = mesh.geom.tri_count();
    sculpt(&mut mesh, middle, up, params, &[middle; 8]);
    assert!(mesh.geom.tri_count() > before * 2, "{before} to {}", mesh.geom.tri_count());
    let points = positions(&mesh);
    let uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).expect("UVs");
    assert_eq!(uvs.len(), mesh.geom.tri_indices.len());
    for (&v, uv) in mesh.geom.tri_indices.iter().zip(uvs) {
        let expected = flat(&points, v);
        assert!((0..2).all(|k| (uv[k] - expected[k]).abs() < 1e-4), "{uv:?}, expected {expected:?}");
    }

    let top = [0.0, 0.0, 1.0];
    let mut mesh = primitives::make_icosphere(1.0, 4);
    mesh.set_mode(MeshMode::Sculpt);
    mesh.mask_fill(1.0);
    let before = mesh.geom.vertex_count();
    sculpt(&mut mesh, top, top, params, &[top; 4]);
    assert_eq!(mesh.geom.vertex_count(), before, "nothing changes under a mask");
}

#[test]
fn dynamic_detail_does_not_make_a_finer_mesh_coarser() {
    let top = [0.0, 0.0, 1.0];
    let mut mesh = primitives::make_icosphere(1.0, 6);
    let before = mesh.geom.vertex_count();
    mesh.set_mode(MeshMode::Sculpt);
    mesh.begin_sculpt_stroke(BrushKind::Draw, top);
    for _ in 0..6 {
        mesh.dyntopo_raise_in_sphere(top, 0.4, 0.15);
    }
    mesh.end_sculpt_stroke();
    assert_eq!(mesh.geom.vertex_count(), before);
}

#[test]
fn a_flood_fill_with_a_tiny_detail_stays_within_what_memory_holds() {
    let mut mesh = primitives::make_icosphere(1.0, 6);
    mesh.dyntopo_detail_flood_fill(0.000_01, 6);
    let count = mesh.geom.tri_count();
    assert!((300_000..3_000_000).contains(&count), "{count}");
}
