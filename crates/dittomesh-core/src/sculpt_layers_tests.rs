//! What becomes of a stroke when the sculpt layers change after it.

use crate::primitives;
use crate::scene::{Mesh, MeshMode};
use crate::sculpt::{BrushKind, BrushParams};
use crate::sculpt_layers::SculptLayerStack;
use crate::viewport::EditTransformSession;

fn ball() -> Mesh {
    primitives::make_icosphere(1.0, 3)
}

fn raise(mesh: &mut Mesh, v: usize, by: f32) {
    mesh.geom.py[v] += by;
}

fn change(mesh: &mut Mesh, change: impl FnOnce(&mut SculptLayerStack) -> bool) {
    assert!(mesh.change_sculpt_layers(change));
    assert!(mesh.sculpt_layer_evaluate());
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn a_stroke_on_a_hidden_layer_stays_on_the_mesh() {
    for zero in [false, true] {
        let mut mesh = ball();
        let start = mesh.geom.py[5];
        mesh.sculpt_layer_add("Pores");
        raise(&mut mesh, 5, 0.25);
        change(&mut mesh, |layers| if zero { layers.set_strength(0, 0.0) } else { layers.set_muted(0, true) });
        assert!(near(mesh.geom.py[5], start));
        raise(&mut mesh, 5, 0.5);
        change(&mut mesh, |layers| if zero { layers.set_strength(0, 1.0) } else { layers.set_muted(0, false) });
        assert!(near(mesh.geom.py[5], start + 0.75), "{} from {start}", mesh.geom.py[5]);
    }
}

#[test]
fn every_change_of_the_layers_keeps_the_strokes_before_it() {
    let changes: [fn(&mut SculptLayerStack) -> bool; 5] =
        [|l| l.set_strength(0, 1.0), |l| l.set_muted(0, false), |l| l.merge_down(1), |l| l.move_layer(0, 1), |l| l.set_active_layer(0)];
    for (at, one) in changes.into_iter().enumerate() {
        let mut mesh = ball();
        mesh.sculpt_layer_add("First");
        raise(&mut mesh, 5, 0.25);
        mesh.sculpt_layer_add("Second");
        raise(&mut mesh, 9, 0.5);
        let shape = mesh.geom.py.clone();
        change(&mut mesh, one);
        assert!(mesh.geom.py.iter().zip(&shape).all(|(a, b)| near(*a, *b)), "change {at}");
    }
}

#[test]
fn a_new_layer_leaves_strokes_on_the_one_before() {
    let mut mesh = ball();
    mesh.sculpt_layer_add("First");
    raise(&mut mesh, 5, 0.25);
    mesh.sculpt_layer_add("Second");
    assert!(near(mesh.sculpt_layers.layers[0].dy[5], 0.25));
    mesh.sculpt_layer_record_active();
    assert!(near(mesh.sculpt_layers.layers[1].dy[5], 0.0));
}

#[test]
fn baking_keeps_the_last_strokes_and_later_layers_start_from_there() {
    let mut mesh = ball();
    let start = mesh.geom.py[5];
    mesh.sculpt_layer_add("Pores");
    raise(&mut mesh, 5, 0.25);
    let Mesh { sculpt_layers, geom, pbvh, dirty, .. } = &mut mesh;
    assert!(sculpt_layers.bake_all(geom, pbvh, dirty));
    assert!(near(mesh.geom.py[5], start + 0.25));
    raise(&mut mesh, 5, 0.25);
    mesh.sculpt_layer_add("Later");
    change(&mut mesh, |layers| layers.set_muted(0, true));
    assert!(near(mesh.geom.py[5], start + 0.5), "strokes between the bake and the layer are not part of it");
}

#[test]
fn merging_onto_a_hidden_layer_keeps_the_look() {
    let mut mesh = ball();
    let start = mesh.geom.py[5];
    mesh.sculpt_layer_add("Hidden");
    raise(&mut mesh, 5, 1.0);
    mesh.sculpt_layer_add("Shown");
    raise(&mut mesh, 5, 0.25);
    change(&mut mesh, |layers| layers.set_strength(1, 0.5));
    change(&mut mesh, |layers| layers.set_muted(0, true));
    assert!(near(mesh.geom.py[5], start + 0.125));
    change(&mut mesh, |layers| layers.merge_down(1));
    assert_eq!(mesh.sculpt_layers.layers.len(), 1);
    assert!(near(mesh.geom.py[5], start + 0.125));
}

#[test]
fn moving_the_strength_through_zero_keeps_the_detail() {
    let mut mesh = ball();
    mesh.sculpt_layer_add("Pores");
    for v in 0..mesh.geom.vertex_count() {
        raise(&mut mesh, v, 0.001 * v as f32);
    }
    mesh.sculpt_layer_record_active();
    let detail = mesh.sculpt_layers.layers[0].dy.clone();
    for strength in [0.5, 0.01, 0.0005, 0.0, -0.0005, 0.3, 1.0] {
        change(&mut mesh, |layers| layers.set_strength(0, strength));
    }
    assert_eq!(mesh.sculpt_layers.layers[0].dy, detail);
}

#[test]
fn undoing_a_drag_of_vertices_takes_it_out_of_its_own_layer() {
    let mut mesh = ball();
    mesh.sculpt_layer_add("First");
    mesh.sculpt_layer_add("Second");
    mesh.sculpt_layers.active_layer = Some(0);
    let mut session = EditTransformSession::default();
    let vc = mesh.geom.vertex_count();
    mesh.attrs.vert_select.resize(vc, false);
    mesh.attrs.vert_select.set(3, true);
    assert_eq!(session.begin(&mesh), 1);
    let mut matrix = [0.0; 16];
    [0, 5, 10, 15].into_iter().for_each(|i| matrix[i] = 1.0);
    matrix[13] = 0.5;
    session.update(&mut mesh, &matrix);
    assert!(session.end(&mut mesh));
    mesh.sculpt_layer_record_active();
    mesh.sculpt_layers.active_layer = Some(1);
    assert!(near(mesh.sculpt_layers.layers[0].dy[3], 0.5));
    assert!(mesh.undo());
    assert!(near(mesh.sculpt_layers.layers[0].dy[3], 0.0), "{}", mesh.sculpt_layers.layers[0].dy[3]);
    assert!(near(mesh.sculpt_layers.layers[1].dy[3], 0.0));
}

#[test]
fn dynamic_topology_leaves_a_mesh_with_values_per_vertex_alone() {
    let setups: [fn(&mut Mesh); 4] = [
        |mesh| {
            mesh.multires_add_level();
        },
        |mesh| {
            mesh.sculpt_layer_add("Pores");
        },
        |mesh| {
            mesh.shape_keys.capture_basis(&mesh.geom);
            mesh.add_shape_key_from_current("Smile");
        },
        |_| {},
    ];
    for (at, setup) in setups.into_iter().enumerate() {
        let mut mesh = ball();
        setup(&mut mesh);
        mesh.set_mode(MeshMode::Sculpt);
        let before = mesh.geom.tri_indices.clone();
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 1.0, 0.0]);
        mesh.dyntopo_refine_in_sphere([0.0, 1.0, 0.0], 0.5, 0.01);
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.5, strength: 0.5, ..Default::default() };
        assert!(mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], params).modified_vertices > 0);
        let simplify = BrushParams { kind: BrushKind::Simplify, radius: 0.5, strength: 1.0, secondary: 0.5, ..Default::default() };
        mesh.sculpt_dab([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], simplify);
        mesh.end_sculpt_stroke();
        assert_eq!(mesh.geom.tri_indices == before, at < 3, "setup {at}");
        if at == 0 {
            assert!(mesh.multires_switch_level(0) && mesh.multires_switch_level(1));
        }
    }
}

#[test]
fn layers_of_a_mesh_that_is_gone_do_not_count() {
    let mut mesh = ball();
    mesh.sculpt_layer_add("Pores");
    assert_eq!(mesh.sculpt_layer_count(), 1);
    mesh.subdivide_catmull_clark(1);
    assert_eq!(mesh.sculpt_layer_count(), 0);
}
