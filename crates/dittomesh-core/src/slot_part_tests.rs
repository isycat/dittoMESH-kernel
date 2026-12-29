use super::*;
use crate::dynamesh::{DynaMeshError, DynaMeshParams, DynaSize};
use crate::fill_maps::PackedPbrMaps;
use crate::material_layers::{MultiChannelBrush, PbrChannelMask, displace_mesh_from_heights};
use crate::primitives::make_uv_sphere;

const RED: [f32; 4] = [0.9, 0.1, 0.1, 1.0];
const BLUE: [f32; 4] = [0.1, 0.1, 0.9, 1.0];

/// Two spheres on the same UVs, each with its material. The second is this much larger, and moved.
fn two_spheres(larger: f32, moved: [f32; 3]) -> Mesh {
    let one = make_uv_sphere(1.0, 48, 24);
    let g = &one.geom;
    let count = g.vertex_count();
    let points = (0..count).map(|v| [g.px[v], g.py[v], g.pz[v]]);
    let second = points.clone().map(|p| std::array::from_fn(|k| p[k] * larger + moved[k]));
    let positions: Vec<f32> = points.chain(second).flatten().collect();
    let triangles: Vec<u32> = g.tri_indices.iter().copied().chain(g.tri_indices.iter().map(|v| v + count as u32)).collect();
    let mut mesh = Mesh::from_triangles("Two", &positions, &triangles);
    let uvs = one.extract_triangle_uvs();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2([uvs.clone(), uvs].concat()));
    let half = mesh.geom.tri_count() / 2;
    mesh.geom.tri_to_face = (0..half as u32 * 2).collect();
    mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32((0..half * 2).map(|t| u32::from(t >= half)).collect()));
    mesh
}

fn brush(color: [f32; 4], radius: f32) -> MultiChannelBrush {
    MultiChannelBrush { channels: PbrChannelMask::BASE_COLOR, base_color: color, radius, strength: 1.0, ..Default::default() }
}

/// White layers with a dab at the top of each sphere, and its painter.
fn painted(mesh: &Mesh, slot: u32, size: u32, color: [f32; 4], at: [f32; 3]) -> MaterialLayerStack {
    let mut stack = MaterialLayerStack::new(size, size);
    stack.add_fill_layer("Base", [1.0; 4], 0.0, 0.5, 0.5);
    let layer = stack.add_paint_layer("Paint");
    let part = SlotPart::of(mesh, slot);
    stack.sync_uv_gutter(&part.mesh);
    stack.begin_paint_stroke(layer);
    assert!(stack.paint_3d_dab(&part.mesh, layer, at, brush(color, 0.5)) > 0);
    stack.end_paint_stroke();
    stack.evaluate_dirty();
    stack
}

fn color_at(stack: &mut MaterialLayerStack, mesh: &Mesh, slot: u32, at: [f32; 3]) -> [f32; 3] {
    stack.evaluate_dirty();
    let seen = stack.sample_pbr_at_world(&SlotPart::of(mesh, slot).mesh, at).expect("a colour");
    [seen[0], seen[1], seen[2]]
}

fn is(seen: [f32; 3], color: [f32; 4]) -> bool {
    seen.iter().zip(color).all(|(a, b)| (a - b).abs() < 0.06)
}

#[test]
fn a_part_keeps_the_numbers_of_the_mesh() {
    let mesh = two_spheres(1.02, [0.0; 3]);
    let half = mesh.geom.tri_count() as u32 / 2;
    let mut part = SlotPart::of(&mesh, 1);
    assert_eq!(part.mesh.geom.tri_count() as u32, half);
    assert_eq!(part.triangle(half + 5), Some(5));
    assert_eq!(part.triangle(5), None);
    let hit = part.raycast([0.03, 5.0, 0.02], [0.0, -1.0, 0.0], 100.0).expect("the top");
    assert!(hit.tri_index >= half && hit.face_index >= half);
    assert!((hit.position[1] - 1.02).abs() < 0.01);
    assert!(SlotPart::of(&mesh, 7).mesh.geom.tri_indices.is_empty());
}

#[test]
fn a_part_is_made_again_when_faces_get_another_material() {
    let mut mesh = two_spheres(1.02, [0.0; 3]);
    let part = SlotPart::of(&mesh, 1);
    assert!(part.is_current(&mesh, 1) && !part.is_current(&mesh, 0));
    let faces = mesh.geom.tri_count();
    mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(vec![1; faces]));
    assert!(!part.is_current(&mesh, 1));
    assert_eq!(SlotPart::of(&mesh, 1).mesh.geom.tri_count(), faces);
}

#[test]
fn a_part_keeps_sharp_colours() {
    let mut mesh = two_spheres(1.02, [0.0; 3]);
    let colors: Vec<[f32; 4]> = (0..mesh.geom.tri_count()).flat_map(|t| [[(t % 7) as f32 / 7.0, 0.2, 0.3, 1.0]; 3]).collect();
    assert!(mesh.set_corner_colors(colors.clone()));
    let part = SlotPart::of(&mesh, 1);
    assert_eq!(part.mesh.corner_colors().unwrap(), colors[colors.len() / 2..]);
}

#[test]
fn a_stroke_is_for_the_chosen_material_where_it_lies_close() {
    let down = |mesh: &mut Mesh, x: f32, chosen: Option<u32>| mesh.pick_material_slot([x, 9.0, 0.013], [0.0, -1.0, 0.0], 100.0, chosen);
    for larger in [1.0, 1.02] {
        let mut shell = two_spheres(larger, [0.0; 3]);
        assert_eq!(down(&mut shell, 0.01, Some(0)), Some(0), "the body under a shell of {larger}");
        assert_eq!(down(&mut shell, 0.01, Some(1)), Some(1));
        assert_eq!(down(&mut shell, 5.0, Some(1)), None);
    }
    let mut apart = two_spheres(1.0, [3.0, 0.0, 0.0]);
    assert_eq!(down(&mut apart, 0.01, Some(1)), Some(0));
    assert_eq!(down(&mut apart, 3.01, Some(0)), Some(1));
    // One sphere above the other: the far one isn't meant.
    let mut above = two_spheres(1.0, [0.0, 3.0, 0.0]);
    assert_eq!(down(&mut above, 0.01, Some(0)), Some(1));
    // A shell that is seen from inside only hides nothing.
    let mut turned = two_spheres(1.1, [0.0; 3]);
    let half = turned.geom.tri_indices.len() / 2;
    turned.geom.tri_indices[half..].chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    assert_eq!(down(&mut turned, 0.01, None), Some(0));
}

#[test]
fn materials_on_the_same_uvs_are_painted_apart() {
    let mesh = two_spheres(1.0, [0.0; 3]);
    let top = [0.0, 1.0, 0.0];
    let mut body = painted(&mesh, 0, 256, RED, top);
    let mut shell = painted(&mesh, 1, 256, BLUE, top);
    assert!(is(color_at(&mut body, &mesh, 0, top), RED));
    assert!(is(color_at(&mut shell, &mesh, 1, top), BLUE));
    assert!(is(color_at(&mut body, &mesh, 0, [0.0, -1.0, 0.0]), [1.0; 4]));
}

#[test]
fn paint_of_each_material_follows_its_own_uvs() {
    let mut mesh = two_spheres(1.0, [0.0; 3]);
    let top = [0.0, 1.0, 0.0];
    let mut body = painted(&mesh, 0, 256, RED, top);
    let mut shell = painted(&mesh, 1, 256, BLUE, top);
    mesh.begin_edit();
    // The body goes to the left half of the square, the shell to the right.
    let half = mesh.geom.tri_indices.len() / 2;
    let uvs = mesh.extract_triangle_uvs().into_iter().enumerate();
    let moved = uvs.map(|(c, [u, v])| [u * 0.45 + if c < half { 0.02 } else { 0.52 }, v]).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(moved));
    for (slot, stack) in [(0, &mut body), (1, &mut shell)] {
        SlotPaint { slot: Some(slot), stack }.reproject_strokes(&mut mesh, (256, 256), (1, 1));
    }
    mesh.end_edit();
    assert!(is(color_at(&mut body, &mesh, 0, top), RED));
    assert!(is(color_at(&mut shell, &mesh, 1, top), BLUE));
    assert!(is(color_at(&mut shell, &mesh, 1, [0.0, -1.0, 0.0]), [1.0; 4]));
}

#[test]
fn a_remesh_takes_the_paint_of_every_material_along() {
    let mut mesh = two_spheres(1.0, [3.0, 0.0, 0.0]);
    let (left, right) = ([0.0, 1.0, 0.0], [3.0, 1.0, 0.0]);
    let mut body = painted(&mesh, 0, 256, RED, left);
    let mut other = painted(&mesh, 1, 512, BLUE, right);
    let params = DynaMeshParams { size: DynaSize::EdgeLength(0.08), ..Default::default() };
    // The second one starts from the layout of the first, whose texels can be copied.
    for _ in 0..2 {
        let mut both = [SlotPaint { slot: Some(0), stack: &mut body }, SlotPaint { slot: Some(1), stack: &mut other }];
        assert!(mesh.dynamesh_with_stacks(&params, None, &mut both).expect("remesh").paint.transferred);
        assert!(is(color_at(&mut body, &mesh, 0, left), RED));
        assert!(is(color_at(&mut other, &mesh, 1, right), BLUE));
        assert!(is(color_at(&mut body, &mesh, 0, [0.0, -1.0, 0.0]), [1.0; 4]));
        assert!(is(color_at(&mut other, &mesh, 1, [3.0, -1.0, 0.0]), [1.0; 4]));
    }
    assert_eq!((body.width, other.width), (256, 512));

    let mut odd = MaterialLayerStack::new(384, 384);
    let position = body.history_position();
    let mut both = [SlotPaint { slot: Some(0), stack: &mut body }, SlotPaint { slot: Some(1), stack: &mut odd }];
    assert_eq!(mesh.dynamesh_with_stacks(&params, None, &mut both).unwrap_err(), DynaMeshError::PaintCannotFollow);
    assert_eq!(body.history_position(), position);
}

#[test]
fn every_look_of_a_mesh_follows_a_remesh() {
    let mut mesh = make_uv_sphere(1.0, 48, 24);
    let top = [0.0, 1.0, 0.0];
    let (mut first, mut second) = (painted(&mesh, 0, 256, RED, top), painted(&mesh, 0, 256, BLUE, top));
    let params = DynaMeshParams { size: DynaSize::EdgeLength(0.08), ..Default::default() };
    let mut looks = [SlotPaint { slot: None, stack: &mut first }, SlotPaint { slot: None, stack: &mut second }];
    mesh.dynamesh_with_stacks(&params, None, &mut looks).expect("remesh");
    assert!(is(color_at(&mut first, &mesh, 0, top), RED));
    assert!(is(color_at(&mut second, &mesh, 0, top), BLUE));
}

#[test]
fn height_moves_only_the_material_that_has_it() {
    let mut mesh = two_spheres(1.0, [3.0, 0.0, 0.0]);
    let mut raised = MaterialLayerStack::new(64, 64);
    raised.add_fill_layer("Raised", [1.0; 4], 0.0, 0.5, 1.0);
    raised.evaluate_full();
    assert!(displace_mesh_from_heights(&[(Some(1), &raised)], &mut mesh, 0.2, 0.5) > 0);
    let half = mesh.geom.vertex_count() / 2;
    let radius = |v: usize, x: f32| ((mesh.geom.px[v] - x).powi(2) + mesh.geom.py[v].powi(2) + mesh.geom.pz[v].powi(2)).sqrt();
    assert!((0..half).all(|v| (radius(v, 0.0) - 1.0).abs() < 1e-3));
    assert!((half..half * 2).all(|v| (radius(v, 3.0) - 1.1).abs() < 0.01));
}

#[test]
fn files_have_the_layers_of_every_material() {
    let mut mesh = two_spheres(1.0, [3.0, 0.0, 0.0]);
    mesh.material_names = vec!["Body".into(), "Other".into(), "Unused".into()];
    let flat = |color: [f32; 4]| {
        let mut stack = MaterialLayerStack::new(32, 32);
        stack.add_fill_layer("Base", color, 0.0, 0.5, 0.5);
        stack.evaluate_full();
        stack
    };
    let (red, blue) = (flat(RED), flat(BLUE));
    let stacks = [(Some(0), &red), (Some(1), &blue)];
    let glb = crate::io_scene::export_glb_scene_with_stacks(&mesh, None, &[], &stacks, crate::io_scene::TextureFormat::Png);
    let json = String::from_utf8_lossy(&glb[20..]).into_owned();
    assert_eq!(json.matches("\"baseColorTexture\"").count(), 2);
    assert_eq!(json.matches("\"primitives\"").count(), 1);
    assert!(json.contains("\"name\":\"Unused\",\"pbrMetallicRoughness\":{\"metallicFactor\":0"));

    let options = crate::export_3mf::ThreeMfExportOptions { max_subdiv: 0, ..Default::default() };
    let print = crate::export_3mf::export_3mf_with_stacks(&mesh, &stacks, &options);
    assert_eq!(print.filament_colors.len(), 2, "{:?}", print.filament_colors);
    let alone = crate::export_3mf::export_3mf_with_stacks(&mesh, &stacks[..1], &options);
    assert_eq!(alone.filament_colors.len(), 2, "{:?}", alone.filament_colors);
}

#[test]
fn layers_split_by_material_show_the_maps_of_theirs() {
    let mesh = two_spheres(1.0, [3.0, 0.0, 0.0]);
    let mut shared = MaterialLayerStack::new(16, 16);
    let layer = shared.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
    let maps = |argb: i32| PackedPbrMaps::new(2, 2, &[argb; 4], None, None).expect("maps");
    shared.set_fill_packed_maps(layer, maps(0x00FF_0000));
    for (slot, argb) in [(0, 0x00FF_0000), (1, 0x0000_00FF)] {
        shared.set_slot_maps(layer, slot, maps(argb));
    }
    let mut second = shared.clone_without_history();
    second.keep_maps_of_slot(1);
    assert!(!second.has_slot_maps());
    let seen = color_at(&mut second, &mesh, 1, [3.0, 1.0, 0.0]);
    assert!(is(seen, [0.0, 0.0, 1.0, 1.0]), "{seen:?}");
}
