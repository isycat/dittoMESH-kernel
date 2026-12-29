//! Whatever part of a surface can be seen, a brush over it leaves no speck unpainted.

use super::*;
use crate::primitives;

const BASE: [f32; 4] = [0.9, 0.3, 0.0, 1.0];
const PAINT: [f32; 4] = [0.1, 0.2, 0.9, 1.0];

/// A ball with sharp grooves, holes with steep walls, and triangles of all shapes, unwrapped by itself.
fn pumpkin(segments: u32) -> Mesh {
    let mut mesh = primitives::make_uv_sphere(1.0, segments, segments / 2);
    let step = std::f32::consts::PI * 2.0 / segments as f32;
    let mut random = 7u32;
    let mut next = || {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 8) as f32 / (1 << 24) as f32 - 0.5
    };
    let geom = &mut mesh.geom;
    for v in 0..geom.vertex_count() {
        let p: [f32; 3] = [geom.px[v], geom.py[v], geom.pz[v]].map(|x| x + next() * step * 0.3);
        // Narrow strips of triangles run along the grooves and the edges of the holes.
        let narrow = |value: f32, every: f32, first: f32| {
            let from = (value - first) - ((value - first) / every).round() * every;
            if from.abs() < step * 2.0 { value - from * 0.95 } else { value }
        };
        let around = narrow(narrow(p[2].atan2(p[0]), std::f32::consts::PI / 4.0, 0.0), std::f32::consts::PI / 9.0, std::f32::consts::PI / 18.0);
        let high = narrow(p[1].clamp(-1.0, 1.0).asin(), 0.6, 0.3).sin();
        let flat = (1.0 - high * high).max(0.0).sqrt();
        let p = [flat * around.cos(), high, flat * around.sin()];
        let groove = 0.12 * (1.0 - (around * 4.0).sin().abs()).powi(3);
        let hole = if (around * 3.0).sin() > 0.5 && p[1].abs() < 0.3f32.sin() { 0.2 } else { 0.0 };
        let r = (1.0 - groove - hole) / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        (geom.px[v], geom.py[v], geom.pz[v]) = (p[0] * r, p[1] * r, p[2] * r);
    }
    geom.recompute_normals_full();
    mesh.uv_smart_project(0.95, 0.02);
    mesh
}

/// How much of the paint shows at places on all triangles that `seen` lets through, as the view reads the texture.
fn shown(stack: &MaterialLayerStack, mesh: &Mesh, seen: impl Fn([usize; 3]) -> bool) -> Vec<f32> {
    let (size, uvs) = (stack.width as i32, mesh.extract_triangle_uvs());
    let blue = |x: i32, y: i32| stack.composite.base_color.data[(y.clamp(0, size - 1) * size + x.clamp(0, size - 1)) as usize][2];
    let mut out = Vec::new();
    for (tri, vertices) in mesh.geom.tri_indices.chunks_exact(3).enumerate() {
        if !seen([vertices[0] as usize, vertices[1] as usize, vertices[2] as usize]) {
            continue;
        }
        for shares in [[1.0 / 3.0; 3], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] {
            let [x, y] = std::array::from_fn(|k| (0..3).map(|c| uvs[tri * 3 + c][k] * shares[c]).sum::<f32>() * size as f32 - 0.5);
            let (left, top) = (x.floor() as i32, y.floor() as i32);
            let (fx, fy) = (x - x.floor(), y - y.floor());
            let row = |y: i32| blue(left, y) * (1.0 - fx) + blue(left + 1, y) * fx;
            out.push((row(top) * (1.0 - fy) + row(top + 1) * fy) / PAINT[2]);
        }
    }
    out
}

fn ready(mesh: &Mesh, size: u32) -> (MaterialLayerStack, u32) {
    let mut stack = MaterialLayerStack::new(size, size);
    stack.add_fill_layer("Base", BASE, 0.0, 0.5, 0.5);
    let layer = stack.add_paint_layer("Paint");
    stack.sync_uv_gutter(mesh);
    stack.evaluate_full();
    (stack, layer)
}

fn brush(radius: f32, front_face_normal: Option<[f32; 3]>) -> MultiChannelBrush {
    MultiChannelBrush {
        channels: PbrChannelMask::BASE_COLOR,
        base_color: PAINT,
        radius,
        strength: 1.0,
        falloff: FalloffCurve::Constant,
        front_face_normal,
        front_face_min_dot: 0.05,
        ..Default::default()
    }
}

fn gaps(shown: &[f32]) -> usize {
    shown.iter().filter(|&&share| share < 0.9).count()
}

/// Triangles without any area in the texture show whatever lies there, so a few places may be a little off.
fn assert_covered(shown: &[f32]) {
    assert!(shown.iter().all(|&share| share > 0.5), "A place is bare");
    assert!(gaps(shown) * 5_000 < shown.len(), "{} of {} places have a gap", gaps(shown), shown.len());
}

#[test]
fn a_brush_over_everything_leaves_no_gap() {
    for (segments, size) in [(120, 512), (200, 1024)] {
        let mesh = pumpkin(segments);
        let (mut stack, layer) = ready(&mesh, size);
        stack.paint_3d_dab(&mesh, layer, [0.0; 3], brush(5.0, None));
        stack.evaluate_dirty();
        assert_covered(&shown(&stack, &mesh, |_| true));
    }
}

#[test]
fn a_brush_for_front_faces_leaves_no_gap_on_them() {
    let mesh = pumpkin(200);
    let geom = &mesh.geom;
    for front in [[1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 0.6, -0.8]] {
        let (mut stack, layer) = ready(&mesh, 1024);
        stack.paint_3d_dab(&mesh, layer, [0.0; 3], brush(5.0, Some(front)));
        stack.evaluate_dirty();
        let toward = |n: [f32; 3]| (0..3).map(|k| n[k] * front[k]).sum::<f32>();
        let own = |[a, b, c]: [usize; 3]| toward(crate::paint_tile_engine::triangle_normal(geom, a, b, c));
        let faces = shown(&stack, &mesh, |vertices| own(vertices) > 0.25);
        let backs = shown(&stack, &mesh, |vertices| vertices.iter().all(|&v| toward([geom.nx[v], geom.ny[v], geom.nz[v]]) < -0.2) && own(vertices) < -0.2);
        let painted_backs = backs.iter().filter(|&&share| share > 0.5).count();
        // Seams blend the two sides of an edge, so a few places next to a face that looks away show some of it.
        assert!(gaps(&faces) * 100 < faces.len(), "{} of {} places have a gap", gaps(&faces), faces.len());
        assert!(faces.iter().filter(|&&share| share < 0.5).count() * 500 < faces.len(), "Too many places are bare");
        // Paint gets a texel or two round an edge, which strips this narrow make visible in the count, and no further.
        assert!(painted_backs * 20 < backs.len(), "{painted_backs} of {} places behind are painted", backs.len());
    }
}

#[test]
fn a_projected_box_leaves_no_gap() {
    let mesh = pumpkin(200);
    let (mut stack, layer) = ready(&mesh, 1024);
    stack.paint_3d_box_projection(&mesh, layer, [0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [5.0; 3], -1.0, brush(1.0, None));
    stack.evaluate_dirty();
    assert_covered(&shown(&stack, &mesh, |_| true));
}

#[test]
fn degenerate_zero_area_uv_triangle_is_painted_by_brush_and_box_projection() {
    // A standalone triangle whose UV corners collapsed into a 1D line segment (uv_area == 0)
    // aligned on an exact texel center (y = 64.5 / 128) must still be painted and gutter-dilated.
    let mut mesh = Mesh::from_triangles(
        "needle",
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1e-4, 0.0],
        &[0, 1, 2],
    );
    mesh.attrs.columns.insert(
        (crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0.to_string()),
        crate::attr::AttrColumn::Vec2(vec![[0.25, 64.5 / 128.0], [0.55, 64.5 / 128.0], [0.55, 64.5 / 128.0]]),
    );
    mesh.geom.recompute_normals_full();

    let (mut stack, layer) = ready(&mesh, 128);
    stack.paint_3d_dab(&mesh, layer, [0.5, 0.0, 0.0], brush(2.0, None));
    stack.evaluate_dirty();
    assert_covered(&shown(&stack, &mesh, |_| true));

    let (mut box_stack, box_layer) = ready(&mesh, 128);
    box_stack.paint_3d_box_projection(
        &mesh,
        box_layer,
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0; 3],
        -1.0,
        brush(1.0, None),
    );
    box_stack.evaluate_dirty();
    assert_covered(&shown(&box_stack, &mesh, |_| true));
}

#[test]
fn box_projection_paints_sliver_uv_and_back_facing_triangles_without_gaps() {
    // Two edge cases that previously left bare texels under `paint_3d_box_projection`:
    // 1. A near-degenerate sliver UV triangle (`denom` just above `1e-8`) whose unclamped UV Jacobian
    //    `aa_x`/`aa_y` exploded and collapsed box coverage `cov_x * cov_y` to ~0.25 deep inside the box.
    // 2. A `-Z`-facing triangle whose slightly extrapolated `holds()` barycentrics could push `ndf`
    //    to `-1.00001 < -1.0` when normal gating is disabled (`min_ndotf = -1.0`).
    let mut mesh = Mesh::from_triangles(
        "sliver_and_back",
        &[
            // Triangle 0: sliver in UV space (`denom` ~ 5e-8 px^2), facing +Z, well inside [-5, 5]^3.
            -0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0,
            // Triangle 1: normal UV triangle facing strictly -Z (`nz = -1.0`).
            0.0, 0.0, -1.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0,
        ],
        &[0, 1, 2, 3, 4, 5],
    );
    mesh.attrs.columns.insert(
        (crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0.to_string()),
        crate::attr::AttrColumn::Vec2(vec![
            [0.10, 0.25],
            [0.40, 0.25],
            [0.40, 0.25 + 1.0e-11],
            [0.55, 0.15],
            [0.55, 0.85],
            [0.90, 0.15],
        ]),
    );
    mesh.geom.recompute_normals_full();
    // Perturb one `-Z` vertex normal by 1 ULP below -1.0 as can occur under cross-platform libm rounding.
    mesh.geom.nz[3] = -1.000_000_2;

    let (mut stack, layer) = ready(&mesh, 128);
    stack.paint_3d_box_projection(
        &mesh,
        layer,
        [0.0; 3],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [5.0; 3],
        -1.0,
        brush(1.0, None),
    );
    stack.evaluate_dirty();
    assert_covered(&shown(&stack, &mesh, |_| true));
}
