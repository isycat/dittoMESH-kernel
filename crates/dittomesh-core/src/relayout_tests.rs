use super::*;
use crate::mesh_bake::{BAKE_MAP_HEIGHT, bake_from_highpoly_udim};
use crate::{PictureChannel, primitives};

const RED: [f32; 4] = [0.9, 0.1, 0.1, 1.0];

/// A cube whose faces have their own place in the UV square, and a stack that is laid over it.
fn cube(size: u32) -> (Mesh, MaterialLayerStack, u32) {
    let mut mesh = primitives::make_cube(2.0);
    mesh.uv_auto_seams(60.0);
    mesh.uv_unwrap_slim(6, 0.03);
    let mut stack = MaterialLayerStack::new(size, size);
    let layer = stack.add_paint_layer("Paint");
    stack.sync_uv_gutter(&mesh);
    (mesh, stack, layer)
}

fn red_brush(radius: f32) -> MultiChannelBrush {
    MultiChannelBrush { channels: PbrChannelMask::BASE_COLOR, base_color: RED, radius, strength: 1.0, ..Default::default() }
}

/// The colour the layers show at each point, as `(share of red, alpha)`.
fn shown(stack: &MaterialLayerStack, mesh: &Mesh, layer: u32, at: [f32; 3]) -> f32 {
    let uv = mesh.extract_triangle_uvs();
    let g = &mesh.geom;
    let (mut best, mut value) = (f32::MAX, 0.0);
    for t in 0..g.tri_count() {
        let c = [0, 1, 2].map(|k| {
            let v = g.tri_indices[t * 3 + k] as usize;
            [g.px[v], g.py[v], g.pz[v]].map(f64::from)
        });
        let (q, w) = crate::dynamesh::extract::closest_on_triangle(at.map(f64::from), &c);
        let away = (0..3).map(|k| (q[k] - f64::from(at[k])).powi(2)).sum::<f64>() as f32;
        if away < best {
            best = away;
            let px = tri_uvs_to_atlas_px([uv[t * 3], uv[t * 3 + 1], uv[t * 3 + 2]], stack.width, stack.height, stack.udim_cols, stack.udim_rows);
            let at = [0, 1].map(|a| (0..3).map(|k| px[k][a] * w[k] as f32).sum::<f32>());
            let (x, y) = ((at[0] as u32).min(stack.width - 1), (at[1] as u32).min(stack.height - 1));
            let layer = find_layer_ref(&stack.layers, layer).expect("the layer");
            value = match (&layer.kind, &layer.mask.bitmap) {
                (_, Some(mask)) => mask.data.span(y as usize, x as usize, x as usize + 1)[0][0],
                (MaterialLayerKind::Paint { paint_alpha, .. }, _) => paint_alpha.data.span(y as usize, x as usize, x as usize + 1)[0][0],
                _ => 0.0,
            };
        }
    }
    value
}

/// Points on the faces of the cube, none of them near an edge.
fn points() -> Vec<[f32; 3]> {
    let steps = [-0.7f32, -0.35, 0.0, 0.35, 0.7];
    let mut out = Vec::new();
    for a in steps {
        for b in steps {
            for s in [-1.0, 1.0] {
                out.extend([[s, a, b], [a, s, b], [a, b, s]]);
            }
        }
    }
    out
}

/// Paints half of the texture as the 2D view does, which leaves no recorded stroke.
fn paint_flat(stack: &mut MaterialLayerStack, layer: u32, mask: bool) {
    stack.begin_paint_stroke(layer);
    stack.paint_2d_udim_dab(layer, 0.3, 0.4, red_brush(0.28), 0.28, false, mask, 1.0);
    stack.end_paint_stroke();
}

fn move_uvs(mesh: &mut Mesh, stack: &mut MaterialLayerStack, change: impl FnOnce(&mut Mesh), size: u32, cols: u32) -> u32 {
    mesh.begin_edit();
    stack.begin_edit();
    change(mesh);
    let dabs = stack.reproject_strokes(mesh, size, size, cols, 1);
    stack.end_edit(true);
    mesh.end_edit();
    dabs
}

fn assert_same(what: &str, before: &[f32], after: &[f32]) {
    let changed = before.iter().zip(after).filter(|(a, b)| (**a - **b).abs() > 0.35).count();
    assert!(before.iter().any(|&a| a > 0.9) && before.iter().any(|&a| a < 0.1), "{what}: the test paints a part");
    assert!(changed <= 2, "{what}: {changed} of {} points changed", before.len());
}

#[test]
fn flat_paint_survives_a_new_size_and_new_uvs() {
    for mask in [false, true] {
        let (mut mesh, mut stack, layer) = cube(256);
        paint_flat(&mut stack, layer, mask);
        let look = |stack: &MaterialLayerStack, mesh: &Mesh| points().into_iter().map(|at| shown(stack, mesh, layer, at)).collect::<Vec<_>>();
        let before = look(&stack, &mesh);
        for size in [512, 128, 256] {
            stack.reproject_strokes(&mut mesh, size, size, 1, 1);
            assert_eq!(stack.width, size);
            assert_same("size", &before, &look(&stack, &mesh));
        }
        move_uvs(&mut mesh, &mut stack, |mesh| {
            let mut uv = mesh.extract_triangle_uvs();
            uv.iter_mut().for_each(|uv| *uv = [1.0 - uv[1], uv[0]]);
            mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
        }, 256, 1);
        assert_same("turned", &before, &look(&stack, &mesh));
        move_uvs(&mut mesh, &mut stack, |mesh| { mesh.uv_pack_udim(2, 0.02); }, 256, 2);
        assert_eq!((stack.width, stack.udim_cols), (512, 2));
        assert_same("tiles", &before, &look(&stack, &mesh));
        assert!(stack.undo());
        assert!(mesh.undo());
        assert_same("undone", &before, &look(&stack, &mesh));
    }
}

#[test]
fn nothing_changes_when_neither_size_nor_uvs_do() {
    let (mut mesh, mut stack, layer) = cube(128);
    paint_flat(&mut stack, layer, false);
    stack.evaluate_dirty();
    let before = stack.composite.base_color.data.clone();
    move_uvs(&mut mesh, &mut stack, |_| {}, 128, 1);
    assert!(before == stack.composite.base_color.data);
}

#[test]
fn recorded_strokes_come_back_sharp_beside_other_paint() {
    let (mut mesh, mut stack, layer) = cube(128);
    let stroke = |stack: &mut MaterialLayerStack, mesh: &Mesh| {
        stack.brush_falloff_hardness = 1.0;
        stack.begin_paint_stroke(layer);
        stack.paint_3d_material_ribbon(mesh, layer, &[[0.0, 0.0, 1.0], [0.4, 0.1, 1.0]], red_brush(0.3), None, 1.0, [0.0; 3], 1, 0, false);
        assert!(stack.end_paint_stroke());
    };
    stroke(&mut stack, &mesh);
    let mut fresh = MaterialLayerStack::new(1024, 1024);
    assert_eq!(fresh.add_paint_layer("Paint"), layer);
    fresh.sync_uv_gutter(&mesh);
    stroke(&mut fresh, &mesh);
    let alpha = |stack: &MaterialLayerStack| match &stack.layers[0].kind {
        MaterialLayerKind::Paint { paint_alpha, .. } => paint_alpha.to_texture().data,
        _ => panic!("a paint layer"),
    };
    assert_eq!(stack.reproject_strokes(&mut mesh, 1024, 1024, 1, 1), 2);
    let (a, b) = (alpha(&stack), alpha(&fresh));
    let painted = b.iter().filter(|px| px[0] > 0.0).count();
    let same = a.iter().zip(&b).filter(|(a, b)| b[0] > 0.0 && a == b).count();
    assert!(same * 10 > painted * 9, "{same} of {painted} texels are as sharp as painted at this size");
}

#[test]
fn a_bake_from_another_mesh_survives_a_new_size_and_new_uvs() {
    let (mut mesh, mut stack, _) = cube(128);
    let mut high = primitives::make_cube(2.0);
    high.geom.pz.iter_mut().filter(|z| **z > 0.0).for_each(|z| *z += 0.1);
    for m in [&mut mesh, &mut high] {
        m.geom.ensure_adjacency();
        m.geom.recompute_normals_full();
        m.geom.recompute_aabb();
        m.ensure_ray_bvh();
    }
    stack.set_mesh_maps(bake_from_highpoly_udim(&mesh, Some(&high), 128, 128, 1, 1, 0.3, 1, 4, BAKE_MAP_ALL | BAKE_MAP_HEIGHT, false));
    let height = |stack: &MaterialLayerStack| {
        let map = stack.mesh_maps[&MeshMapKind::Height].to_tex2d();
        map.data.iter().filter(|px| px[0] > 0.75).count() as f32 / map.data.len() as f32
    };
    let raised = height(&stack);
    assert!(raised > 0.02, "one face of the high-poly mesh is raised: {raised}");
    stack.reproject_strokes(&mut mesh, 256, 256, 1, 1);
    assert!((height(&stack) - raised).abs() < 0.02);
    move_uvs(&mut mesh, &mut stack, |mesh| {
        let mut uv = mesh.extract_triangle_uvs();
        uv.iter_mut().for_each(|uv| *uv = [1.0 - uv[1], uv[0]]);
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
    }, 128, 1);
    assert!((height(&stack) - raised).abs() < 0.02);
    assert!(stack.mesh_maps.contains_key(&MeshMapKind::TangentNormal));
    // Masks that need more maps, or the face groups, add theirs and leave these alone.
    let maps = |stack: &MaterialLayerStack| stack.mesh_maps.iter().map(|(&kind, map)| (kind, map.to_tex2d().data)).collect::<HashMap<_, _>>();
    let before = maps(&stack);
    assert_eq!(stack.bake_missing_mesh_maps(&mut mesh, 1, 4), 0);
    stack.bake_face_groups(&mut mesh);
    let after = maps(&stack);
    assert!(after.contains_key(&MeshMapKind::FaceGroups));
    assert!(before.iter().all(|(kind, map)| after[kind] == *map));
}

/// The direction in space that the normal map gives at each point stays when the UVs turn or are mirrored.
#[test]
fn painted_normals_turn_with_the_uvs() {
    for mirror in [false, true] {
        let (mut mesh, mut stack, layer) = cube(256);
        let slope = |stack: &MaterialLayerStack, mesh: &Mesh| {
            let uv = mesh.extract_triangle_uvs();
            let g = &mesh.geom;
            let MaterialLayerKind::Paint { channels, .. } = &find_layer_ref(&stack.layers, layer).expect("the layer").kind else { panic!() };
            (0..g.tri_count()).map(|t| {
                let p = [0, 1, 2].map(|k| { let v = g.tri_indices[t * 3 + k] as usize; [g.px[v], g.py[v], g.pz[v]] });
                let c = [uv[t * 3], uv[t * 3 + 1], uv[t * 3 + 2]];
                let mid = [0, 1].map(|a| (c[0][a] + c[1][a] + c[2][a]) / 3.0);
                let (x, y) = ((mid[0] * 256.0) as usize, (mid[1] * 256.0) as usize);
                let n = channels.normal.data.span(y, x, x + 1)[0];
                let (nx, ny) = (n[0] * 2.0 - 1.0, n[1] * 2.0 - 1.0);
                // The tangent and the bitangent are where u and v grow.
                let (e1, e2): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| p[1][k] - p[0][k]), std::array::from_fn(|k| p[2][k] - p[0][k]));
                let (u1, v1, u2, v2) = (c[1][0] - c[0][0], c[1][1] - c[0][1], c[2][0] - c[0][0], c[2][1] - c[0][1]);
                let area = u1 * v2 - u2 * v1;
                let along = |a: f32, b: f32| -> [f32; 3] {
                    let d: [f32; 3] = std::array::from_fn(|k| (a * e1[k] + b * e2[k]) / area);
                    let len = dot3(d, d).sqrt();
                    d.map(|d| d / len)
                };
                let (tan, bit) = (along(v2, -v1), along(-u2, u1));
                std::array::from_fn::<f32, 3, _>(|k| tan[k] * nx + bit[k] * ny)
            }).collect::<Vec<_>>()
        };
        let layer_mut = find_layer_mut(&mut stack.layers, layer).expect("the layer");
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer_mut.kind else { panic!() };
        let tilted = Tex2D::new(256, 256, [0.8, 0.6, 0.9, 1.0]);
        std::sync::Arc::make_mut(channels).normal = TiledTex::from_tex2d(&tilted, PbrTextureSet::DEFAULT_NORMAL);
        std::sync::Arc::make_mut(paint_alpha).fill([1.0; 4]);
        let before = slope(&stack, &mesh);
        move_uvs(&mut mesh, &mut stack, |mesh| {
            let mut uv = mesh.extract_triangle_uvs();
            uv.iter_mut().for_each(|uv| *uv = if mirror { [uv[1], uv[0]] } else { [1.0 - uv[1], uv[0]] });
            mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
        }, 256, 1);
        for (a, b) in before.iter().zip(slope(&stack, &mesh)) {
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 0.02), "mirror {mirror}: {a:?} became {b:?}");
        }
    }
}

/// The maps and the placement of the fill of `layers[0]` and of the picture in the mask of `layers[1]`.
fn maps_of_both(stack: &MaterialLayerStack) -> [(PackedPbrMaps, f32, [f32; 2], f32); 2] {
    let (fill, masked) = (&stack.layers[0], &stack.layers[1]);
    let MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } = &fill.kind else { panic!("a fill with maps") };
    let MaskEffectOp::Picture(picture) = &masked.mask.effects[0].op else { panic!("a picture") };
    [
        ((**maps).clone(), fill.projection_tiling, fill.uv_offset, fill.uv_rotation_rad),
        (picture.maps.as_deref().expect("texels").clone(), picture.tiling, picture.offset, picture.rotation_rad),
    ]
}

#[test]
fn a_picture_in_a_mask_goes_with_new_uvs_like_that_of_a_fill() {
    const SIZE: u32 = 256;
    let base: Vec<i32> = (0..64 * 64).map(|i| (i % 64 * 4) << 16 | (i / 64 * 4) << 8).collect();
    let made = |tiling: f32, offset: f32, rotation: f32| {
        let mut mesh = primitives::make_cube(2.0);
        mesh.uv_auto_seams(60.0);
        mesh.uv_unwrap_slim(6, 0.03);
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let fill = stack.add_fill_layer("Picture", [1.0; 4], 0.0, 0.5, 0.5);
        let masked = stack.add_fill_layer("Masked", [1.0; 4], 0.0, 0.5, 0.5);
        let maps = PackedPbrMaps::new(64, 64, &base, None, None).expect("maps");
        assert!(stack.set_fill_packed_maps(fill, maps.clone()));
        assert!(stack.set_layer_uv_transform(fill, ProjectionMode::Uv, tiling, offset, 0.0, rotation, 4.0, 0.0));
        let picture = MaskPicture {
            maps: Some(std::sync::Arc::new(maps)),
            name: "Picture".into(),
            material: false,
            channel: PictureChannel::Red,
            projection: ProjectionMode::Uv,
            tiling,
            offset: [offset, 0.0],
            rotation_rad: rotation,
            triplanar_hardness: 4.0,
            tile_edge_blend: 0.0,
            invert: false,
        };
        stack.edit_layer_mask(masked, |mask| {
            mask.enabled = true;
            mask.push_effect(MaskEffectOp::Picture(picture), LayerBlendMode::Normal, 1.0);
        });
        stack.sync_uv_gutter(&mesh);
        (mesh, stack)
    };

    let (mut mesh, mut stack) = made(1.0, 0.0, 0.0);
    let before = maps_of_both(&stack);
    move_uvs(&mut mesh, &mut stack, |mesh| {
        let mut uv = mesh.extract_triangle_uvs();
        uv.iter_mut().for_each(|uv| *uv = [1.0 - uv[1], uv[0]]);
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
    }, SIZE, 1);
    let [fill, mask] = maps_of_both(&stack);
    assert!(fill == mask && fill != before[0]);
    assert!(stack.undo());
    assert!(maps_of_both(&stack) == before);

    // A pattern that repeats goes with the UVs, but a remesh has other charts and draws it out.
    let (mut mesh, mut stack) = made(3.0, 0.2, 0.4);
    let before = maps_of_both(&stack);
    let params = crate::dynamesh::DynaMeshParams { size: crate::dynamesh::DynaSize::EdgeLength(0.08), ..Default::default() };
    assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
    let [fill, mask] = maps_of_both(&stack);
    assert!(fill == mask && mask.1 == 1.0 && fill.0 != before[0].0);
    assert!(stack.undo());
    assert!(maps_of_both(&stack) == before);
}
