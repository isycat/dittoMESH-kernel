//! Layers in groups, masks from generators and filters: what undo, moves and the archive do with them.

use super::*;
use crate::primitives;

const RED: [f32; 4] = [0.9, 0.1, 0.1, 1.0];
const BLUE: [f32; 4] = [0.1, 0.1, 0.9, 1.0];

fn plane(size: u32) -> (Mesh, MaterialLayerStack) {
    let mut mesh = primitives::make_grid(2.0, 2.0, 4, 4);
    if !mesh.has_uvs() {
        mesh.uv_unwrap_slim(4, 0.02);
    }
    let mut stack = MaterialLayerStack::new(size, size);
    stack.sync_uv_gutter(&mesh);
    (mesh, stack)
}

fn brush(color: [f32; 4], radius: f32) -> MultiChannelBrush {
    MultiChannelBrush { channels: PbrChannelMask::BASE_COLOR, base_color: color, radius, strength: 1.0, falloff: FalloffCurve::Constant, ..Default::default() }
}

fn dab_2d(stack: &mut MaterialLayerStack, layer: u32, at: [f32; 2], radius: f32, mask: bool, value: f32) {
    stack.begin_paint_stroke(layer);
    assert!(stack.paint_2d_udim_dab(layer, at[0], at[1], brush(RED, radius), radius, false, mask, value) > 0);
    stack.end_paint_stroke();
}

fn color(stack: &mut MaterialLayerStack, x: u32, y: u32) -> [f32; 3] {
    stack.evaluate_dirty();
    let [r, g, b, _] = stack.composite.base_color.data[(y * stack.width + x) as usize];
    [r, g, b]
}

fn is(color: [f32; 3], other: [f32; 4]) -> bool {
    (0..3).all(|k| (color[k] - other[k]).abs() < 0.02)
}

/// What an incremental update shows is what a full one shows.
fn assert_shown(stack: &mut MaterialLayerStack) {
    stack.evaluate_dirty();
    let shown = stack.composite.base_color.data.clone();
    stack.evaluate_full();
    assert!(shown == stack.composite.base_color.data, "the composite was stale");
}

#[test]
fn a_duplicated_group_has_layers_of_its_own() {
    let (_, mut stack) = plane(64);
    let red = stack.add_fill_layer("Red", RED, 0.0, 0.5, 0.5);
    let group = stack.add_group_layer("Group", Vec::new(), true);
    assert!(stack.move_layer_into_group(red, group));
    stack.begin_edit();
    let copy = stack.duplicate_layer(group).expect("a copy");
    stack.end_edit(true);
    let ids: Vec<u32> = (0..stack.flat_layer_count()).map(|i| stack.flat_layer_at(i).expect("a layer").0.id).collect();
    let mut different = ids.clone();
    different.sort_unstable();
    different.dedup();
    assert_eq!(different.len(), 4, "{ids:?}");
    // Moving the original's child into the copy leaves a stack that can be opened again.
    assert!(stack.move_layer_into_group(red, copy));
    let archive = stack.to_archive();
    assert!(MaterialLayerStack::from_archive(&archive).is_ok());
}

#[test]
fn a_layer_in_a_group_can_be_duplicated() {
    let (_, mut stack) = plane(64);
    let red = stack.add_fill_layer("Red", RED, 0.0, 0.5, 0.5);
    let group = stack.add_group_layer("Group", Vec::new(), true);
    stack.move_layer_into_group(red, group);
    let copy = stack.duplicate_layer(red).expect("a copy");
    let (_, depth, parent) = stack.flat_layer_at(2).expect("the copy is beside it");
    assert_eq!((stack.flat_layer_at(2).expect("a layer").0.id, depth, parent), (copy, 1, group));
}

#[test]
fn layers_move_within_the_list_that_holds_them() {
    let names = |stack: &MaterialLayerStack| (0..stack.flat_layer_count()).map(|i| stack.flat_layer_at(i).expect("a layer").0.name.clone()).collect::<Vec<_>>().join(" ");
    let (_, mut stack) = plane(64);
    let group = stack.add_group_layer("G", Vec::new(), true);
    for name in ["c1", "c2", "A", "B", "C"] {
        let id = stack.add_fill_layer(name, RED, 0.0, 0.5, 0.5);
        if name.starts_with('c') {
            stack.move_layer_into_group(id, group);
        }
    }
    assert_eq!(names(&stack), "G c1 c2 A B C");
    assert!(stack.move_flat_layer(3, 4));
    assert_eq!(names(&stack), "G c1 c2 B A C");
    assert!(stack.move_flat_layer(1, 2));
    assert_eq!(names(&stack), "G c2 c1 B A C");
    assert!(!stack.move_flat_layer(2, 3), "the top of a group goes no further up");
    assert!(stack.move_flat_layer(3, 2));
    assert_eq!(names(&stack), "B G c2 c1 A C");
    assert!(stack.move_flat_layer(1, 2), "a group steps over the layer above it");
    assert_eq!(names(&stack), "B A G c2 c1 C");
}

#[test]
fn a_layer_goes_beside_another_one() {
    let (_, mut stack) = plane(64);
    let [a, b, c] = ["a", "b", "c"].map(|name| stack.add_fill_layer(name, RED, 0.0, 0.5, 0.5));
    let group = stack.add_group_layer("G", Vec::new(), true);
    assert!(stack.place_layer(group, a, true));
    assert!(stack.move_layer_into_group(a, group));
    assert!(!stack.place_layer(group, a, true), "not into itself");
    let order = |stack: &MaterialLayerStack| stack.layers.iter().map(|l| l.id).collect::<Vec<_>>();
    assert_eq!(order(&stack), [group, b, c]);
    assert!(stack.place_layer(a, group, false));
    assert_eq!(order(&stack), [a, group, b, c]);
}

/// Mask strokes on a layer in a group and on the canvas, as [`MaterialLayerStack::undo`] sees them.
#[test]
fn undoing_the_first_mask_stroke_leaves_no_mask() {
    for (flat, grouped) in [(false, true), (true, true), (true, false)] {
        let (mesh, mut stack) = plane(64);
        stack.add_fill_layer("Blue", BLUE, 0.0, 0.5, 0.5);
        let red = stack.add_fill_layer("Red", RED, 0.0, 0.5, 0.5);
        if grouped {
            let group = stack.add_group_layer("Group", Vec::new(), true);
            stack.move_layer_into_group(red, group);
        }
        assert!(is(color(&mut stack, 2, 2), RED));
        if flat {
            dab_2d(&mut stack, red, [0.5, 0.5], 0.1, true, 1.0);
        } else {
            stack.begin_paint_stroke(red);
            stack.paint_mask_3d_ribbon(&mesh, red, &[[0.0; 3]], 1.0, 0.2, 1.0, FalloffCurve::Constant, SymmetryFlags::NONE);
            assert!(stack.end_paint_stroke());
        }
        // A white brush starts a black mask, and that shows at once.
        assert!(is(color(&mut stack, 2, 2), BLUE));
        assert_shown(&mut stack);
        assert!(stack.undo());
        assert!(!stack.get_layer(red).expect("the layer").mask.enabled);
        assert!(is(color(&mut stack, 2, 2), RED));
    }
}

#[test]
fn canvas_paint_shows_on_a_mask_from_generators() {
    let (mut mesh, mut stack) = plane(64);
    stack.add_fill_layer("Blue", BLUE, 0.0, 0.5, 0.5);
    let red = stack.add_fill_layer("Red", RED, 0.0, 0.5, 0.5);
    stack.bake_missing_mesh_maps(&mut mesh, 1, 4);
    stack.edit_layer_mask(red, |mask| mask.push_effect(MaskEffectOp::FaceGroupSelect { group_id: 0, feather_px: 0.0 }, LayerBlendMode::Normal, 1.0));
    assert!(is(color(&mut stack, 32, 32), RED));
    dab_2d(&mut stack, red, [0.5, 0.5], 0.1, true, 0.0);
    assert!(is(color(&mut stack, 32, 32), BLUE));
    assert_shown(&mut stack);
    assert!(stack.undo());
    assert!(!stack.get_layer(red).expect("the layer").mask.effects.is_empty());
}

#[test]
fn painting_on_a_mask_from_an_anchor_keeps_what_it_shows() {
    let (mesh, mut stack) = plane(64);
    stack.add_fill_layer("Blue", BLUE, 0.0, 0.5, 0.5);
    let paint = stack.add_paint_layer("Paint");
    dab_2d(&mut stack, paint, [0.25, 0.5], 0.2, false, 0.0);
    stack.get_layer_mut(paint).expect("the layer").anchor_name = Some("edge".into());
    let green = [0.1, 0.8, 0.1, 1.0];
    let top = stack.add_fill_layer("Green", green, 0.0, 0.5, 0.5);
    stack.edit_layer_mask(top, |mask| {
        mask.push_effect(MaskEffectOp::AnchorRef { anchor_name: "edge".into(), channel: AnchorChannel::Mask, invert: false, levels_lo: 0.0, levels_hi: 1.0 }, LayerBlendMode::Normal, 1.0)
    });
    assert!(is(color(&mut stack, 16, 32), green), "the mask shows the anchor's paint");
    stack.begin_paint_stroke(top);
    stack.paint_mask_3d_ribbon(&mesh, top, &[[0.8, 0.0, 0.8]], 1.0, 0.1, 1.0, FalloffCurve::Constant, SymmetryFlags::NONE);
    stack.end_paint_stroke();
    assert!(is(color(&mut stack, 16, 32), green), "and still does once it is painted on");
}

#[test]
fn a_stroke_that_paints_nothing_leaves_no_record() {
    let (mesh, mut stack) = plane(64);
    let layer = stack.add_paint_layer("Paint");
    let stroke = |stack: &mut MaterialLayerStack| {
        stack.begin_paint_stroke(layer);
        stack.paint_3d_material_ribbon(&mesh, layer, &[[0.0; 3]], brush(RED, 0.2), None, 1.0, [0.0; 3], 1, 0, false);
        stack.end_paint_stroke()
    };
    assert!(stroke(&mut stack));
    stack.active_face_group = Some(77);
    assert!(!stroke(&mut stack));
    assert!(stack.undo());
    assert!(stack.recorded_strokes.is_empty(), "the stroke that was undone stays away");
}

#[test]
fn groups_fade_mask_and_blend() {
    let (_, mut stack) = plane(64);
    let grey = [0.5, 0.5, 0.5, 1.0];
    stack.add_fill_layer("Grey", grey, 0.0, 0.5, 0.5);
    let paint = stack.add_paint_layer("Paint");
    dab_2d(&mut stack, paint, [0.25, 0.5], 0.2, false, 0.0);
    let group = stack.add_group_layer("Group", Vec::new(), true);
    stack.move_layer_into_group(paint, group);
    assert!(is(color(&mut stack, 16, 32), RED));
    let set = |stack: &mut MaterialLayerStack, opacity: f32, mode: LayerBlendMode| assert!(stack.set_layer_props(group, true, opacity, mode, PbrChannelMask::ALL));
    set(&mut stack, 0.5, LayerBlendMode::PassThrough);
    assert!(is(color(&mut stack, 16, 32), [0.7, 0.3, 0.3, 1.0]));
    assert!(is(color(&mut stack, 60, 4), grey));
    set(&mut stack, 0.5, LayerBlendMode::Normal);
    assert!(is(color(&mut stack, 16, 32), [0.7, 0.3, 0.3, 1.0]));
    // Only where the group has paint, and with its own colors.
    set(&mut stack, 1.0, LayerBlendMode::Multiply);
    assert!(is(color(&mut stack, 60, 4), grey));
    let mut plain = stack.clone();
    set(&mut plain, 1.0, LayerBlendMode::PassThrough);
    assert!(plain.set_layer_props(paint, true, 1.0, LayerBlendMode::Multiply, PbrChannelMask::ALL));
    let (grouped, single) = (color(&mut stack, 16, 32), color(&mut plain, 16, 32));
    assert!(!is(grouped, grey) && is(grouped, [single[0], single[1], single[2], 1.0]), "{grouped:?} {single:?}");
    set(&mut stack, 1.0, LayerBlendMode::PassThrough);
    stack.edit_layer_mask(group, |mask| *mask = MaskStack::black(64, 64));
    assert!(is(color(&mut stack, 16, 32), grey));
    assert_shown(&mut stack);
}

#[test]
fn a_change_within_a_masked_group_is_blended_only_where_the_mask_shows_it() {
    for pass_through in [true, false] {
        let (_, mut stack) = plane(512);
        stack.add_fill_layer("Blue", BLUE, 0.0, 0.5, 0.5);
        let red = stack.add_fill_layer("Red", RED, 0.0, 0.5, 0.5);
        let group = stack.add_group_layer("Group", Vec::new(), pass_through);
        assert!(stack.move_layer_into_group(red, group));
        stack.edit_layer_mask(group, |mask| *mask = MaskStack::black(512, 512));
        dab_2d(&mut stack, group, [0.1, 0.1], 0.04, true, 1.0);
        stack.evaluate_dirty();
        let all = stack.dirty_tiles.tile_count() as u32;
        for visible in [false, true] {
            stack.begin_edit();
            assert!(stack.set_layer_props(red, visible, 1.0, LayerBlendMode::Normal, PbrChannelMask::ALL));
            let marked = stack.dirty_tile_count();
            assert!(marked > 0 && marked * 8 < all, "{marked} of {all}");
            stack.end_edit(false);
            assert_shown(&mut stack);
        }
        let shown = stack.composite.base_color.data.clone();
        assert!(stack.undo());
        assert!(stack.dirty_tile_count() * 8 < all);
        assert_shown(&mut stack);
        assert!(stack.composite.base_color.data != shown);
    }
}

/// A group on Normal used to turn off all glow and occlusion below it, even without any layers in it.
#[test]
fn glow_and_occlusion_stay_where_a_group_on_normal_covers_nothing() {
    let over = Some((LayerBlendMode::Normal, 1.0));
    for mode in [LayerBlendMode::Normal, LayerBlendMode::Multiply] {
        let mut stack = MaterialLayerStack::new(64, 64);
        let ground = stack.add_fill_layer("Ground", BLUE, 0.0, 0.5, 0.5);
        assert!(stack.set_fill_values(ground, BLUE, 0.0, 0.5, 0.5, [2.0, 1.0, 0.0]));
        let below = stack.add_paint_layer("Below");
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut stack.get_layer_mut(below).unwrap().kind else { panic!() };
        std::sync::Arc::make_mut(channels).ao = TiledTex::new(64, 64, [0.25]);
        *paint_alpha = std::sync::Arc::new(TiledTex::new(64, 64, [1.0; 4]));
        let group = stack.add_group_layer("Group", Vec::new(), false);
        let layer = stack.get_layer_mut(group).unwrap();
        layer.blend_mode = mode;
        (layer.channel_overrides.emissive, layer.channel_overrides.ao) = (over, over);
        stack.evaluate_full();
        let shown = |stack: &MaterialLayerStack| (stack.composite.emissive.data[70], stack.composite.ao.data[70][0]);
        assert_eq!(shown(&stack), ([2.0, 1.0, 0.0], 0.25), "{mode:?}");
        // A layer in it takes the place of the glow as far as it covers it.
        let upper = stack.add_fill_layer("Upper", RED, 0.0, 0.5, 0.5);
        assert!(stack.set_fill_values(upper, RED, 0.0, 0.5, 0.5, [0.0, 0.0, 1.0]));
        stack.get_layer_mut(upper).unwrap().channel_overrides.emissive = Some((LayerBlendMode::Normal, 0.5));
        assert!(stack.move_layer_into_group(upper, group));
        stack.evaluate_full();
        assert_eq!(shown(&stack).0, [1.0, 0.5, 0.5], "{mode:?}");
    }
}

#[test]
fn filters_change_painted_color() {
    let (_, mut stack) = plane(128);
    stack.add_fill_layer("Grey", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
    let paint = stack.add_paint_layer("Paint");
    dab_2d(&mut stack, paint, [0.25, 0.5], 0.2, false, 0.0);
    stack.edit_layer_filters(paint, |filters| filters.push(LayerFilter::Invert.into()));
    assert!(is(color(&mut stack, 32, 64), [0.1, 0.9, 0.9, 1.0]));
    dab_2d(&mut stack, paint, [0.75, 0.5], 0.1, false, 0.0);
    assert!(is(color(&mut stack, 96, 64), [0.1, 0.9, 0.9, 1.0]));
    assert_shown(&mut stack);
    // The rim of the paint keeps the paint's color.
    stack.edit_layer_filters(paint, |filters| *filters = vec![LayerFilter::Blur { radius: 4.0 }.into()]);
    assert!(is(color(&mut stack, 32, 64), RED));
    assert!(is(color(&mut stack, 32, 64 - 24), RED));
    assert!(is(color(&mut stack, 120, 4), [0.5, 0.5, 0.5, 1.0]));
}

#[test]
fn smudge_after_the_composite_was_freed() {
    let (mesh, mut stack) = plane(64);
    stack.add_fill_layer("Blue", BLUE, 0.0, 0.5, 0.5);
    let paint = stack.add_paint_layer("Paint");
    stack.evaluate_dirty();
    stack.rest();
    stack.begin_paint_stroke(paint);
    stack.paint_3d_smudge_dab_ex(&mesh, paint, [0.0; 3], [0.2, 0.0, 0.0], 0.2, 1.0, FalloffCurve::Constant, SymmetryFlags::NONE, [0.0; 3], 1, 0);
    stack.end_paint_stroke();
}

#[test]
fn the_eraser_works_on_a_reopened_layer_that_is_painted_all_over() {
    let (mesh, mut stack) = plane(64);
    let paint = stack.add_paint_layer("Paint");
    let MaterialLayerKind::Paint { paint_alpha, .. } = &mut stack.get_layer_mut(paint).expect("the layer").kind else { panic!() };
    // As a version 1 archive came back: the paint is what counts as unpainted.
    *paint_alpha = std::sync::Arc::new(TiledTex::new(64, 64, [1.0; 4]));
    let archive = stack.to_archive();
    let mut stack = MaterialLayerStack::from_archive(&archive).expect("a stack");
    stack.begin_paint_stroke(paint);
    stack.paint_3d_material_ribbon(&mesh, paint, &[[0.0; 3]], brush(RED, 0.3), None, 1.0, [0.0; 3], 1, 0, true);
    stack.end_paint_stroke();
    let MaterialLayerKind::Paint { paint_alpha, .. } = &stack.get_layer(paint).expect("the layer").kind else { panic!() };
    assert!(paint_alpha.to_texture().data.iter().any(|px| px[0] == 0.0), "the eraser took paint away");
}

/// A cube has no vertex near the middle of a face, which is where a tip once took every face to look along Z.
#[test]
fn a_tip_keeps_its_shape_on_every_side_of_a_cube() {
    let mut mesh = primitives::make_cube(2.0);
    if !mesh.has_uvs() {
        mesh.uv_unwrap_slim(4, 0.02);
    }
    let spot = |i: u32| (i as f32 / 63.0 - 0.5).powi(2);
    let tip = (0..64 * 64).map(|i| if spot(i % 64) + spot(i / 64) < 0.01 { 1.0 } else { 0.0 }).collect();
    let tip = std::sync::Arc::new(crate::sculpt_b5_ext::BrushTextureStamp::new(64, 64, tip));
    let texels = |at: [f32; 3]| {
        let mut stack = MaterialLayerStack::new(512, 512);
        let layer = stack.add_paint_layer("Paint");
        stack.sync_uv_gutter(&mesh);
        stack.brush_alpha = Some(tip.clone());
        stack.begin_paint_stroke(layer);
        let painted = stack.paint_3d_material_ribbon(&mesh, layer, &[at], brush(RED, 0.5), None, 1.0, [0.0; 3], 1, 1, false);
        stack.end_paint_stroke();
        painted
    };
    let front = texels([0.0, 0.0, 1.0]);
    assert!(front > 0);
    for side in [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] {
        let painted = texels(side);
        assert!(painted.abs_diff(front) * 4 < front, "{side:?}: {painted} texels, {front} in front");
    }
}

/// Paints along each diagonal of a plate with a tip that is a thin upright line, and mirrors it.
#[test]
fn a_tip_can_follow_the_path_and_its_copies_mirror_it() {
    let (mesh, _) = plane(64);
    let line = (0..64 * 64).map(|i| if (i % 64u32).abs_diff(32) < 4 { 1.0 } else { 0.0 }).collect();
    let line = std::sync::Arc::new(crate::sculpt_b5_ext::BrushTextureStamp::new(64, 64, line));
    let normal = [mesh.geom.nx[0], mesh.geom.ny[0], mesh.geom.nz[0]];
    let flat: Vec<usize> = (0..3).filter(|&k| normal[k].abs() < 0.5).collect();
    let across = [SymmetryFlags::X, SymmetryFlags::Y, SymmetryFlags::Z][flat[0]];
    let place = |a: f32, b: f32| {
        let mut at = [0.0; 3];
        (at[flat[0]], at[flat[1]]) = (a, b);
        at
    };
    for ahead in [place(1.0, 1.0), place(1.0, -1.0), place(-1.0, 0.0)] {
        let mut stack = MaterialLayerStack::new(256, 256);
        let layer = stack.add_paint_layer("Paint");
        stack.sync_uv_gutter(&mesh);
        stack.begin_paint_stroke(layer);
        let at = place(0.5, 0.1);
        let mut brush = brush(RED, 0.3);
        brush.symmetry = across;
        stack.brush_angle_rad = stack.path_angle(&mesh, at, ahead, 0.3);
        stack.brush_alpha = Some(line.clone());
        assert!(stack.paint_3d_material_ribbon(&mesh, layer, &[at], brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack.end_paint_stroke();
        stack.evaluate_dirty();
        let sideways = normalize3(cross3(ahead, normal));
        let ahead = normalize3(ahead);
        for mirror in [1.0, -1.0] {
            let mut painted = |direction: [f32; 3]| {
                let point = [0, 1, 2].map(|k| at[k] + direction[k] * 0.2);
                let uv = uv_at(&mesh, place(point[flat[0]] * mirror, point[flat[1]]));
                is(color(&mut stack, (uv[0] * 256.0) as u32, (uv[1] * 256.0) as u32), RED)
            };
            assert!(painted(ahead), "{ahead:?} is painted, mirrored {mirror}");
            assert!(!painted(sideways), "beside {ahead:?} is free, mirrored {mirror}");
        }
    }
}

/// Where the texture shows a place on a flat mesh.
fn uv_at(mesh: &Mesh, at: [f32; 3]) -> [f32; 2] {
    let corners = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0);
    let vertices = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    for t in 0..mesh.geom.tri_count() {
        let v: [usize; 3] = std::array::from_fn(|k| mesh.geom.tri_indices[t * 3 + k] as usize);
        let [a, b, c] = v.map(|v| [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]]);
        let (away, share) = crate::data_transfer::closest_point_on_triangle(at, a, b, c);
        if away < 1e-9 {
            let uv = |k: usize| corners.map_or_else(|| vertices.expect("UVs")[v[k]], |uvs| uvs[t * 3 + k]);
            return std::array::from_fn(|axis| (0..3).map(|k| uv(k)[axis] * share[k]).sum());
        }
    }
    panic!("{at:?} is not on the mesh");
}
