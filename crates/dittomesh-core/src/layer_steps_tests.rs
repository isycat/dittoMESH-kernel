use super::*;
use crate::material_layers::steps_blob::{Known, read_steps, write_steps};
use crate::strokes::{BrushTip, SizeSpace, StoredValues, StrokeBrush, StrokePaint, StrokeView, TipLaying};

const SIZE: u32 = 256;

/// A square with corners at 1, facing +z, whose texture lies flat on it.
fn square() -> Mesh {
    let mut mesh = Mesh::from_polygons("Square", &[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], &[0, 4], &[0, 1, 2, 3]);
    let uvs = mesh.geom.tri_indices.iter().map(|&v| mesh.geom.vertex_pos(v)).map(|p| [p[0] / 2.0 + 0.5, p[1] / 2.0 + 0.5]).collect();
    mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
    mesh
}

pub(super) fn brush(size: f32) -> StrokeBrush {
    StrokeBrush {
        tip: BrushTip::round(0.8),
        size,
        size_space: SizeSpace::Texture,
        laying: TipLaying::Texture,
        flow: 1.0,
        spacing: 0.1,
        rotation: 0.0,
        follows_path: false,
        culling: None,
        least_size: 1.0,
        least_flow: 1.0,
        depth_slack: 0.0,
        size_jitter: 0.0,
        flow_jitter: 0.0,
        rotation_jitter: 0.0,
        position_jitter: 0.0,
        jitters_nearby: false,
        jitters_along_path: false,
    }
}

/// A line on the flat texture at the height `v`.
pub(super) fn line(v: f32) -> Stroke {
    Stroke { points: vec![[0.1, v, 0.0], [0.9, v, 1.0]], pressure: Vec::new(), view: None, seed: 3 }
}

fn run(plane: LayerPlane, value: f32, v: f32) -> StrokeRun {
    let paints = vec![StrokePaint { plane, opacity: 1.0, source: PaintSource::Color([value; 3]) }];
    StrokeRun { brush: brush(0.1), erases: false, opacity: 1.0, paints, strokes: vec![line(v)] }
}

fn group(runs: Vec<StrokeRun>) -> Arc<LayerStep> {
    LayerStep::new("Group", StepKind::Strokes(Arc::new(runs)))
}

fn with(step: &Arc<LayerStep>, change: impl FnOnce(&mut LayerStep)) -> Arc<LayerStep> {
    let mut step = LayerStep::clone(step);
    change(&mut step);
    Arc::new(step)
}

fn on(mesh: &Mesh) -> StepGround<'_> {
    StepGround { mesh, whole: None }
}

fn stack() -> (MaterialLayerStack, u32) {
    let mut stack = MaterialLayerStack::new(SIZE, SIZE);
    let layer = stack.add_paint_layer("Paint");
    (stack, layer)
}

fn mask_at(stack: &MaterialLayerStack, layer: u32, u: f32, v: f32) -> f32 {
    let bitmap = stack.get_layer(layer).unwrap().mask.bitmap.as_ref().unwrap();
    bitmap.data[((v * SIZE as f32) as u32 * SIZE + (u * SIZE as f32) as u32) as usize][0]
}

fn roughness_at(stack: &MaterialLayerStack, layer: u32, u: f32, v: f32) -> (f32, f32) {
    let MaterialLayerKind::Paint { channels, paint_alpha } = &stack.get_layer(layer).unwrap().kind else { panic!() };
    let at = ((v * SIZE as f32) as u32 * SIZE + (u * SIZE as f32) as u32) as usize;
    (channels.roughness.data[at][0], paint_alpha.data[at][2])
}

fn texels(stack: &MaterialLayerStack, layer: u32) -> Vec<[u32; 4]> {
    let MaterialLayerKind::Paint { channels, paint_alpha } = &stack.get_layer(layer).unwrap().kind else { panic!() };
    (0..(SIZE * SIZE) as usize)
        .map(|i| {
            let (color, alpha) = (channels.base_color.data[i], paint_alpha.data[i]);
            [color[0], alpha[0], channels.roughness.data[i][0], alpha[2]].map(f32::to_bits)
        })
        .collect()
}

fn dab(stack: &mut MaterialLayerStack, mesh: &Mesh, layer: u32, at: [f32; 3], color: f32, radius: f32) {
    assert!(stack.begin_paint_stroke(layer));
    let brush = MultiChannelBrush { base_color: [color, 0.2, 0.1, 1.0], radius, strength: 0.6, channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0), ..Default::default() };
    stack.paint_3d_material_ribbon(mesh, layer, &[at, [at[0] + 0.3, at[1], at[2]]], brush, None, 1.0, [0.0; 3], 1, 1, false);
    assert!(stack.end_paint_stroke());
}

#[test]
fn a_mask_is_painted_from_its_steps_and_changes_with_them() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let steps = vec![group(vec![run(LayerPlane::Mask, 0.0, 0.3)]), group(vec![run(LayerPlane::Mask, 0.5, 0.7)])];
    assert!(stack.set_layer_steps(layer, true, 1.0, steps.clone(), &[], on(&mesh)));
    let read = |stack: &MaterialLayerStack| [0.1, 0.3, 0.7].map(|v| mask_at(stack, layer, 0.5, v));
    assert_eq!(read(&stack), [1.0, 0.0, 0.5]);
    let hidden = vec![with(&steps[0], |step| step.visible = false), with(&steps[1], |step| step.opacity = 0.5)];
    assert!(stack.set_layer_steps(layer, true, 1.0, hidden, &[], on(&mesh)));
    assert_eq!(read(&stack), [1.0, 1.0, 0.75]);
    assert!(stack.undo());
    assert_eq!(read(&stack), [1.0, 0.0, 0.5]);
    assert!(stack.redo());
    assert_eq!(read(&stack), [1.0, 1.0, 0.75]);
    assert!(!stack.layer_steps(layer, true).unwrap().steps[0].visible);
}

#[test]
fn an_eraser_takes_away_only_from_its_own_group() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let eraser = StrokeRun { erases: true, paints: Vec::new(), ..run(LayerPlane::Roughness, 0.0, 0.5) };
    let below = group(vec![run(LayerPlane::Roughness, 0.2, 0.5)]);
    let above = group(vec![run(LayerPlane::Roughness, 0.9, 0.5), eraser, run(LayerPlane::Roughness, 0.9, 0.8)]);
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![below, above], &[], on(&mesh)));
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.5), (0.2, 1.0));
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.8), (0.9, 1.0));
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.1).1, 0.0);
}

#[test]
fn steps_mix_as_their_blend_mode_says() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let steps = vec![group(vec![run(LayerPlane::Roughness, 0.5, 0.5)]), with(&group(vec![run(LayerPlane::Roughness, 0.4, 0.5), run(LayerPlane::Roughness, 0.4, 0.2)]), |step| step.blend = StepBlend::Multiply)];
    assert!(stack.set_layer_steps(layer, false, 0.0, steps, &[], on(&mesh)));
    assert!((roughness_at(&stack, layer, 0.5, 0.5).0 - 0.2).abs() < 1e-6);
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.2).0, 0.4, "nothing is below, so it is as it was painted");
}

#[test]
fn strokes_and_pictures_lie_over_each_other_in_order() {
    let (mut stack, layer) = stack();
    let mesh = square();
    // The upper half of the picture is painted.
    let values = StoredValues::Bits8([vec![51, 255, 51, 255], vec![51, 0, 51, 0]].concat());
    let pixels = Arc::new(StrokePicture { width: 2, height: 2, components: 2, srgb: false, values });
    let picture = LayerStep::new("Picture", StepKind::Pixels(Arc::new(StepPixels::Pictures(vec![StepPicture { plane: LayerPlane::Roughness, pixels, coverage: None }]))));
    let strokes = group(vec![run(LayerPlane::Roughness, 0.8, 0.9), run(LayerPlane::Roughness, 0.8, 0.1)]);
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![strokes.clone(), picture.clone()], &[], on(&mesh)));
    assert!((roughness_at(&stack, layer, 0.5, 0.9).0 - 0.2).abs() < 1e-6);
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.1), (0.8, 1.0));
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![picture, strokes], &[], on(&mesh)));
    assert_eq!(roughness_at(&stack, layer, 0.5, 0.9), (0.8, 1.0));
    assert!((roughness_at(&stack, layer, 0.02, 0.9).0 - 0.2).abs() < 1e-6);
}

#[test]
fn brush_strokes_become_steps_and_come_out_the_same_again() {
    let (mut stack, layer) = stack();
    let mesh = square();
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    dab(&mut stack, &mesh, layer, [-0.3, 0.0, 0.0], 0.1, 0.25);
    let painted = texels(&stack, layer);
    let steps = stack.layer_steps(layer, false).unwrap();
    assert_eq!(steps.steps.len(), 2);
    // Hiding and showing the first stroke paints both again.
    let hidden = vec![with(&steps.steps[0], |step| step.visible = false), steps.steps[1].clone()];
    assert!(stack.set_layer_steps(layer, false, 0.0, hidden, &[], on(&mesh)));
    assert_ne!(texels(&stack, layer), painted);
    assert!(stack.set_layer_steps(layer, false, 0.0, steps.steps.clone(), &[], on(&mesh)));
    assert_eq!(texels(&stack, layer), painted);
    assert!(stack.undo() && stack.undo() && stack.undo());
    assert_eq!(stack.layer_steps(layer, false).unwrap().steps.len(), 1);
    assert!(stack.undo());
    assert!(stack.layer_steps(layer, false).is_none());
}

#[test]
fn what_other_tools_paint_stays_between_the_strokes() {
    let (mut stack, layer) = stack();
    let mesh = square();
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    stack.begin_paint_stroke(layer);
    stack.paint_2d_dab(layer, 0.5, 0.5, MultiChannelBrush { base_color: [0.3, 0.3, 0.3, 1.0], ..Default::default() }, 0.05, false);
    stack.end_paint_stroke();
    dab(&mut stack, &mesh, layer, [-0.3, 0.0, 0.0], 0.1, 0.25);
    let painted = texels(&stack, layer);
    let steps = stack.layer_steps(layer, false).unwrap();
    let kinds: Vec<bool> = steps.steps.iter().map(|step| matches!(step.kind, StepKind::Patch(_))).collect();
    assert_eq!(kinds, [false, true, false]);
    let renamed: Vec<_> = steps.steps.iter().map(|step| with(step, |step| step.opacity = 0.999)).collect();
    assert!(stack.set_layer_steps(layer, false, 0.0, renamed, &[], on(&mesh)));
    assert!(stack.set_layer_steps(layer, false, 0.0, steps.steps.clone(), &[], on(&mesh)));
    assert_eq!(texels(&stack, layer), painted);
}

#[test]
fn paint_from_before_the_first_stroke_stays_below_it() {
    let (mut stack, layer) = stack();
    let mesh = square();
    stack.paint_2d_dab(layer, 0.3, 0.6, MultiChannelBrush { base_color: [0.3, 0.3, 0.3, 1.0], ..Default::default() }, 0.2, false);
    let before = texels(&stack, layer);
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    let steps = stack.layer_steps(layer, false).unwrap();
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![steps.steps[0].clone()], &[], on(&mesh)));
    assert_eq!(texels(&stack, layer), before);
}

#[test]
fn strokes_on_a_mask_are_kept_too() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let paint = |stack: &mut MaterialLayerStack, value| {
        assert!(stack.begin_paint_stroke(layer));
        stack.paint_mask_3d_ribbon(&mesh, layer, &[[-0.2, 0.0, 0.0], [0.2, 0.0, 0.0]], value, 0.3, 0.7, FalloffCurve::Smooth, SymmetryFlags::NONE);
        assert!(stack.end_paint_stroke());
    };
    paint(&mut stack, 0.0);
    paint(&mut stack, 1.0);
    let bitmap = |stack: &MaterialLayerStack| stack.get_layer(layer).unwrap().mask.bitmap.as_ref().unwrap().to_texture().data;
    let painted = bitmap(&stack);
    let steps = stack.layer_steps(layer, true).unwrap();
    assert_eq!((steps.start, steps.steps.len()), (1.0, 2));
    assert!(stack.set_layer_steps(layer, true, 1.0, steps.steps[..1].to_vec(), &[], on(&mesh)));
    assert_ne!(bitmap(&stack), painted);
    assert!(stack.set_layer_steps(layer, true, 1.0, steps.steps.clone(), &[], on(&mesh)));
    assert_eq!(bitmap(&stack), painted);
}

#[test]
fn looking_at_the_steps_during_a_stroke_adds_none() {
    let (mut stack, layer) = stack();
    let mesh = square();
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    assert!(stack.begin_paint_stroke(layer));
    for x in [0.0, 0.2] {
        stack.paint_3d_material_ribbon_stamped(&mesh, layer, &[[x, 0.0, 0.0]], MultiChannelBrush { radius: 0.2, ..Default::default() }, None, 1.0, [0.0; 3], 0, 0, false);
        assert_eq!(stack.layer_steps(layer, false).unwrap().steps.len(), 1);
    }
    assert!(stack.end_paint_stroke());
    let steps = stack.layer_steps(layer, false).unwrap();
    assert!(matches!(steps.steps[..], [_, _]) && steps.steps.iter().all(|step| matches!(step.kind, StepKind::Painted(_))));
}

/// A group with all that a brush can have, and pictures as its tip and paint.
fn rich_group() -> Arc<LayerStep> {
    let picture = |components: u32, srgb| {
        let values = StoredValues::Bits8((0..16 * components).map(|i| (i * 37 % 256) as u8).collect());
        Arc::new(StrokePicture { width: 4, height: 4, components, srgb, values })
    };
    let view = StrokeView { view: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -3.0, 1.0], projection: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.002, -1.0, 0.0, 0.0, -0.2002, 0.0], mirror: None };
    let mut run = run(LayerPlane::Roughness, 0.4, 0.5);
    run.brush = StrokeBrush { tip: BrushTip::Picture { picture: picture(1, false), hardness: 0.2, roundness: 0.7 }, laying: TipLaying::Wrapped, size_space: SizeSpace::Model, size: 0.4, culling: Some(1.5), follows_path: true, position_jitter: 0.3, ..brush(0.2) };
    run.paints.push(StrokePaint { plane: LayerPlane::BaseColor, opacity: 0.8, source: PaintSource::Picture { picture: picture(4, true), gain: 0.9, bias: 0.05 } });
    run.strokes[0].view = Some(view);
    run.strokes[0].points = vec![[0.4, 0.5, 0.0], [0.6, 0.55, 1.0]];
    run.strokes[0].pressure = vec![[0.0, 0.4], [1.0, 1.0]];
    with(&group(vec![run]), |step| (step.name, step.opacity, step.blend) = ("Étoile".into(), 0.7, StepBlend::Screen))
}

#[test]
fn bytes_bring_the_same_steps_back() {
    let steps = vec![rich_group()];
    let bytes = write_steps(0.25, &steps);
    let read = read_steps(&bytes, Known { steps: &steps, staged: &[] }, false).unwrap();
    assert_eq!((read.start, read.flat.len(), read.steps.len()), (0.25, 0, 1));
    assert_eq!(write_steps(0.25, &read.steps), bytes);
    let (StepKind::Strokes(a), StepKind::Strokes(b)) = (&steps[0].kind, &read.steps[0].kind) else { panic!() };
    assert_eq!(**a, **b);
    assert!((0..bytes.len()).all(|end| read_steps(&bytes[..end], Known { steps: &steps, staged: &[] }, false).is_none()));
    assert!(read_steps(&bytes, Known { steps: &steps, staged: &[] }, true).is_none(), "a mask has no colors");
}

#[test]
fn a_saved_stack_keeps_its_steps() {
    let (mut stack, layer) = stack();
    let mesh = square();
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![rich_group()], &[], on(&mesh)));
    assert!(texels(&stack, layer).iter().filter(|texel| f32::from_bits(texel[1]) > 0.0).count() > 1000);
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    stack.begin_paint_stroke(layer);
    stack.paint_2d_dab(layer, 0.5, 0.5, MultiChannelBrush { base_color: [0.3, 0.3, 0.3, 1.0], ..Default::default() }, 0.05, false);
    stack.end_paint_stroke();
    let bytes = stack.to_archive();
    let mut loaded = MaterialLayerStack::from_archive(&bytes).unwrap();
    assert_eq!(loaded.to_archive(), bytes);
    let painted = texels(&stack, layer);
    assert_eq!(texels(&loaded, layer), painted);
    let steps = loaded.layer_steps(layer, false).unwrap();
    assert_eq!(steps.steps.len(), 3);
    assert_eq!(steps.steps[0].name, "Étoile");
    assert!(loaded.set_layer_steps(layer, false, 0.0, steps.steps.clone(), &[], on(&mesh)));
    assert_eq!(texels(&loaded, layer), painted);
    for end in (0..bytes.len()).step_by(997) {
        assert!(MaterialLayerStack::from_archive(&bytes[..end]).is_err());
    }
}

#[test]
fn strokes_are_sharp_on_a_larger_texture() {
    let (mut stack, layer) = stack();
    let mut mesh = square();
    let steps = vec![group(vec![run(LayerPlane::Roughness, 0.9, 0.5)])];
    assert!(stack.set_layer_steps(layer, false, 0.0, steps.clone(), &[], on(&mesh)));
    stack.reproject_strokes(&mut mesh, SIZE * 2, SIZE * 2, 1, 1);
    let mut fresh = MaterialLayerStack::new(SIZE * 2, SIZE * 2);
    let other = fresh.add_paint_layer("Paint");
    assert!(fresh.set_layer_steps(other, false, 0.0, steps, &[], on(&mesh)));
    let alpha = |stack: &MaterialLayerStack, layer| {
        let MaterialLayerKind::Paint { paint_alpha, .. } = &stack.get_layer(layer).unwrap().kind else { panic!() };
        paint_alpha.to_texture().data
    };
    assert!(alpha(&stack, layer) == alpha(&fresh, other));
}

#[test]
fn flat_groups_become_pixels_that_look_the_same() {
    let (mut kept, layer) = stack();
    let mut flat = kept.clone();
    let mesh = square();
    assert!(kept.set_layer_steps(layer, false, 0.0, vec![rich_group()], &[], on(&mesh)));
    assert!(flat.set_layer_steps(layer, false, 0.0, vec![rich_group()], &[0], on(&mesh)));
    assert_eq!(texels(&kept, layer), texels(&flat, layer));
    assert!(matches!(flat.layer_steps(layer, false).unwrap().steps[0].kind, StepKind::Pixels(_)));
}

#[test]
fn a_painted_stroke_takes_other_numbers() {
    let (mut stack, layer) = stack();
    let mesh = square();
    dab(&mut stack, &mesh, layer, [-0.4, 0.2, 0.0], 0.9, 0.3);
    let steps = stack.layer_steps(layer, false).unwrap();
    let mut bytes = write_steps(0.0, &steps.steps);
    let numbers = bytes.len() - 14 * 4;
    assert_eq!(bytes[numbers..numbers + 4], 0.3f32.to_le_bytes());
    bytes[numbers..numbers + 4].copy_from_slice(&0.15f32.to_le_bytes());
    bytes[numbers + 12..numbers + 16].copy_from_slice(&0.5f32.to_le_bytes());
    let read = read_steps(&bytes, Known { steps: &steps.steps, staged: &[] }, false).unwrap();
    let StepKind::Painted(records) = &read.steps[0].kind else { panic!() };
    assert_eq!((records[0].brush.radius, records[0].brush.base_color[0]), (0.15, 0.5));
    let covered = |stack: &MaterialLayerStack| texels(stack, layer).iter().filter(|texel| f32::from_bits(texel[1]) > 0.0).count();
    let was = covered(&stack);
    assert!(stack.set_layer_steps(layer, false, 0.0, read.steps, &[], on(&mesh)));
    assert!(covered(&stack) < was * 2 / 3);
}

#[test]
fn the_model_is_prepared_again_only_when_it_has_changed() {
    let mut mesh = square();
    let (size, udims) = ((SIZE, SIZE), (1, 1));
    let first = StepSurface::of(on(&mesh), size, udims, None);
    let is_kept = |mesh: &Mesh, size, udims| Arc::ptr_eq(&first, &StepSurface::of(on(mesh), size, udims, Some(&first)));
    assert!(is_kept(&mesh, size, udims));
    assert!(!is_kept(&mesh, (SIZE * 2, SIZE), udims));
    assert!(!is_kept(&mesh, size, (2, 1)));
    let whole = StepGround { mesh: &mesh, whole: Some((&mesh, 0)) };
    assert!(!Arc::ptr_eq(&first, &StepSurface::of(whole, size, udims, Some(&first))));
    let Some(AttrColumn::Vec2(uvs)) = mesh.attrs.columns.get_mut(&(AttrDomain::Corner, semantic::UV0.to_string())) else { panic!() };
    uvs[0][0] += 0.01;
    assert!(!is_kept(&mesh, size, udims));
    let mut mesh = square();
    mesh.hidden_backs.set(0, true);
    assert!(!is_kept(&mesh, size, udims));
}

#[test]
fn strokes_that_paint_much_are_laid_a_few_at_a_time() {
    let mesh = square();
    let surface = StepSurface::of(on(&mesh), (SIZE, SIZE), (1, 1), None);
    let runs = [run(LayerPlane::Roughness, 0.9, 0.5)];
    let runs = PlannedRun::all(&runs);
    let strokes = vec![(&runs[0], &runs[0].run.strokes[0]); 3];
    let work = StrokeWork::new(&surface, &strokes);
    work.lock().tiles = TILES_SIDE_BY_SIDE;
    work.do_all();
    let (count, painted) = work.finish();
    assert_eq!((count, painted.len()), (1, 1));
}

#[test]
fn only_tiles_that_changed_are_blended_again() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let top = |value| run(LayerPlane::Roughness, value, 0.9);
    let steps = |value, low: bool| {
        let low = with(&group(vec![run(LayerPlane::Roughness, 0.8, 0.1)]), |step| step.visible = low);
        vec![low, group(vec![top(value)])]
    };
    stack.set_layer_steps(layer, false, 0.0, steps(0.9, true), &[], on(&mesh));
    stack.evaluate_dirty();
    for (value, low, tiles) in [(0.3, true, 5), (0.3, false, 5), (0.3, true, 5), (0.3, true, 0)] {
        stack.set_layer_steps(layer, false, 0.0, steps(value, low), &[], on(&mesh));
        assert!(stack.dirty_tile_count() <= tiles, "{} tiles", stack.dirty_tile_count());
        stack.evaluate_dirty();
        let shown = stack.composite.roughness.data.clone();
        stack.mark_full_dirty();
        stack.evaluate_dirty();
        assert!(shown == stack.composite.roughness.data);
    }
}

#[test]
fn a_hidden_group_shows_again_without_being_painted_again() {
    let (mut stack, layer) = stack();
    let mesh = square();
    let shown = rich_group();
    let hidden = with(&shown, |step| step.visible = false);
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![shown], &[], on(&mesh)));
    let StepKind::Strokes(runs) = &hidden.kind else { panic!() };
    assert!(stack.set_layer_steps(layer, false, 0.0, vec![hidden.clone()], &[], on(&mesh)));
    assert!(stack.steps_cache.groups.iter().any(|(known, _)| Arc::ptr_eq(known, runs)));
}
