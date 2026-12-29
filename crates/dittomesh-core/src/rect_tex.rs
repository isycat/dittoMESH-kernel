//! Pieces of a texture set, for compositing one dirty rectangle without touching the rest of the texture.

use crate::material_graph::Texture;
use crate::tiled_tex::{TexelPlane, TiledTex, tile_columns};

/// `[x0, y0, x1, y1]`, without the last column and row.
pub(crate) type Rect = [u32; 4];

/// The texels of a plane within a rectangle, as a texture of the rectangle's size.
pub(crate) fn crop<const N: usize>(src: &impl TexelPlane<N>, [x0, y0, x1, y1]: Rect) -> Texture<N> {
    let mut data = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for y in y0 as usize..y1 as usize {
        for (from, to) in tile_columns(x0 as usize, x1 as usize) {
            data.extend_from_slice(src.row(y, from, to));
        }
    }
    Texture { width: x1 - x0, height: y1 - y0, data }
}

/// A piece of a mask, addressed by the place of its texels in the whole one.
pub(crate) struct RectTex {
    rect: Rect,
    size: (u32, u32),
    data: Vec<[f32; 1]>,
}

impl RectTex {
    /// `piece` holds the texels of `rect`, which lies in a texture of `size`.
    pub fn new(piece: Texture<1>, rect: Rect, size: (u32, u32)) -> Self {
        Self { rect, size, data: piece.data }
    }
}

impl TexelPlane<1> for RectTex {
    fn has_texels(&self) -> bool {
        !self.data.is_empty()
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; 1]] {
        let [left, top, right, _] = self.rect.map(|v| v as usize);
        let row = (y - top) * (right - left);
        &self.data[row + x0 - left..row + x1 - left]
    }
    fn size(&self) -> (u32, u32) {
        self.size
    }
}

/// A layer's mask: the whole of it, or only what the rectangle being composited needs.
pub(crate) enum MaskPlane<'a> {
    Whole(&'a TiledTex<1>),
    Piece(RectTex),
}

impl TexelPlane<1> for MaskPlane<'_> {
    fn has_texels(&self) -> bool {
        match self {
            Self::Whole(tex) => tex.has_texels(),
            Self::Piece(tex) => tex.has_texels(),
        }
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; 1]] {
        match self {
            Self::Whole(tex) => tex.row(y, x0, x1),
            Self::Piece(tex) => tex.row(y, x0, x1),
        }
    }
    fn size(&self) -> (u32, u32) {
        match self {
            Self::Whole(tex) => tex.size(),
            Self::Piece(tex) => tex.size(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::material_graph::{LayerBlendMode, MeshMapKind, Tex2D};
    use crate::material_layers::{LivePreview, 
        AnchorChannel, LayerFilter, MaskEffectOp, MaterialLayer, MaterialLayerKind, MaterialLayerStack, MultiChannelBrush, PbrChannelMask, ProjectionMode,
    };
    use crate::scene::Mesh;
    use crate::{ChannelFilter, MaskPicture, PackedPbrMaps, PictureChannel, primitives};

    const SIZE: u32 = 200;

    struct Dice(u64);

    impl Dice {
        fn roll(&mut self, sides: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 32) % u64::from(sides)) as u32
        }
        fn unit(&mut self) -> f32 {
            self.roll(1000) as f32 / 999.0
        }
        fn color(&mut self) -> [f32; 4] {
            [self.unit(), self.unit(), self.unit(), 1.0]
        }
    }

    fn noise(dice: &mut Dice, size: u32) -> Tex2D {
        let mut tex = Tex2D::new_gray(size, size, 0.0);
        tex.data.iter_mut().for_each(|t| *t = dice.color());
        tex
    }

    fn filter(dice: &mut Dice) -> LayerFilter {
        match dice.roll(8) {
            0 => LayerFilter::Invert,
            1 => LayerFilter::Levels { in_low: 0.1, in_mid: 0.8, in_high: 0.9, out_low: 0.0, out_high: 1.0 },
            2 => LayerFilter::HistogramScan { position: 0.5, contrast: 0.3 },
            3 => LayerFilter::GradientMap { stops: vec![(0.0, [0.1, 0.0, 0.4, 1.0]), (1.0, [1.0, 0.8, 0.2, 1.0])] },
            4 => LayerFilter::Blur { radius: 3.0 },
            5 => LayerFilter::PerceptiveHsl { hue_shift: 0.3, saturation: 1.4, lightness: 0.1 },
            _ => LayerFilter::Hsl { hue_shift: 0.2, saturation: 0.7, lightness: -0.1 },
        }
    }

    fn mask_effect(dice: &mut Dice) -> MaskEffectOp {
        match dice.roll(7) {
            6 => {
                let texels: Vec<i32> = (0..64 * 64).map(|_| dice.roll(u32::MAX) as i32).collect();
                MaskEffectOp::Picture(MaskPicture {
                    maps: PackedPbrMaps::new(64, 64, &texels, None, None).map(std::sync::Arc::new),
                    name: "noise".into(),
                    material: false,
                    channel: PictureChannel::Green,
                    projection: [ProjectionMode::Uv, ProjectionMode::Triplanar][dice.roll(2) as usize],
                    tiling: 2.0,
                    offset: [0.2, 0.0],
                    rotation_rad: 0.3,
                    triplanar_hardness: 4.0,
                    tile_edge_blend: 0.1,
                    invert: false,
                })
            }
            0 => MaskEffectOp::CurvatureGenerator { balance: 0.5, contrast: 0.4, invert: false, grunge_amount: 0.3, grunge_scale: 5.0, seed: 3 },
            1 => MaskEffectOp::WorldNormalGenerator { direction: [0.2, 1.0, 0.0], balance: 0.6, contrast: 0.2 },
            2 => MaskEffectOp::Filter(filter(dice)),
            3 => MaskEffectOp::TriplanarNoise { scale: 4.0, octaves: 2, balance: 0.5, contrast: 0.4, seed: 9 },
            _ => MaskEffectOp::AnchorRef { anchor_name: "anchor".into(), channel: AnchorChannel::Height, levels_lo: 0.2, levels_hi: 0.9, invert: false },
        }
    }

    /// Adds layers, some of them in groups, and returns the ones that can be painted.
    fn random_stack(dice: &mut Dice, size: u32) -> (MaterialLayerStack, Vec<u32>) {
        let mut stack = MaterialLayerStack::new(size, size);
        let kinds = [MeshMapKind::Position, MeshMapKind::Curvature, MeshMapKind::WorldNormal, MeshMapKind::AmbientOcclusion];
        stack.set_mesh_maps(kinds.map(|kind| {
            let mut map = noise(dice, size);
            if matches!(kind, MeshMapKind::AmbientOcclusion | MeshMapKind::Curvature) {
                map.data.iter_mut().for_each(|t| *t = [t[0], t[0], t[0], 1.0]);
            }
            (kind, map)
        }).into_iter().collect());
        let modes = [LayerBlendMode::Normal, LayerBlendMode::Multiply, LayerBlendMode::Overlay, LayerBlendMode::Screen];
        let (mut ids, mut paints, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for n in 0..3 + dice.roll(5) {
            let id = match dice.roll(8) {
                0 => {
                    let id = stack.add_group_layer("Group", Vec::new(), dice.roll(2) == 0);
                    groups.push(id);
                    id
                }
                1 if n > 0 => {
                    let filter = filter(dice);
                    stack.add_adjustment_layer("Adjustment", filter)
                }
                2 | 3 => {
                    let (color, metallic, roughness, height) = (dice.color(), dice.unit(), dice.unit(), dice.unit());
                    stack.add_fill_layer("Flat", color, metallic, roughness, height)
                }
                4 => {
                    let id = stack.add_fill_layer("Maps", dice.color(), 0.0, 0.5, 0.5);
                    let texels: Vec<i32> = (0..64 * 64).map(|_| dice.roll(u32::MAX) as i32).collect();
                    stack.set_fill_packed_maps(id, PackedPbrMaps::new(64, 64, &texels, Some(&texels), None).expect("maps that fit"));
                    id
                }
                _ => {
                    let id = stack.add_paint_layer("Paint");
                    paints.push(id);
                    id
                }
            };
            ids.push(id);
        }
        let last = stack.add_paint_layer("Last");
        paints.push(last);
        ids.push(last);
        for &id in &ids {
            let layer = stack.get_layer_mut(id).expect("a layer");
            layer.blend_mode = modes[dice.roll(6).min(3) as usize % 4];
            layer.opacity = 0.4 + 0.6 * dice.unit();
            layer.visible = dice.roll(12) != 0;
            if dice.roll(3) == 0 {
                for _ in 0..=dice.roll(2) {
                    let op = mask_effect(dice);
                    layer.mask.push_effect(op, LayerBlendMode::Normal, 0.8);
                }
                layer.mask.invert_final = dice.roll(3) == 0;
            }
            if dice.roll(6) == 0 {
                layer.anchor_name = Some("anchor".into());
            }
        }
        for &id in &ids {
            if !groups.is_empty() && !groups.contains(&id) && dice.roll(3) == 0 {
                let group = groups[dice.roll(groups.len() as u32) as usize];
                assert!(stack.move_layer_into_group(id, group));
            }
        }
        (stack, paints)
    }

    fn step(dice: &mut Dice, stack: &mut MaterialLayerStack, mesh: &Mesh, paints: &[u32]) {
        let layer = paints[dice.roll(paints.len() as u32) as usize];
        let all = [PbrChannelMask::BASE_COLOR, PbrChannelMask::ROUGHNESS, PbrChannelMask::METALLIC, PbrChannelMask::HEIGHT, PbrChannelMask::EMISSIVE];
        let channels = all.into_iter().filter(|_| dice.roll(2) == 0).fold(PbrChannelMask::BASE_COLOR.0, |sum, ch| sum | ch.0);
        let brush = MultiChannelBrush {
            channels: PbrChannelMask(channels),
            base_color: dice.color(),
            height: dice.unit(),
            roughness: dice.unit(),
            emissive: [dice.unit(), 0.2, 0.0],
            radius: 0.05 + 0.2 * dice.unit(),
            strength: 0.3 + 0.7 * dice.unit(),
            ..Default::default()
        };
        let mut at = || [2.0 * dice.unit() - 1.0, 0.0, 2.0 * dice.unit() - 1.0];
        let points = [at(), at()];
        match dice.roll(9) {
            8 => {
                let before = stack.to_archive();
                let history = (stack.undo_stack.len(), stack.redo_stack.len());
                stack.begin_paint_stroke(layer);
                if dice.roll(2) == 0 {
                    stack.paint_mask_3d_ribbon(mesh, layer, &points, 0.3, brush.radius, 0.9, brush.falloff, brush.symmetry);
                } else {
                    stack.paint_3d_material_ribbon(mesh, layer, &points, brush, None, 1.0, [0.0; 3], 1, 1, false);
                }
                stack.evaluate_dirty();
                stack.cancel_paint_stroke();
                assert!(stack.to_archive() == before, "A cancelled stroke left a trace");
                assert_eq!((stack.undo_stack.len(), stack.redo_stack.len()), history);
            }
            0 => drop(stack.undo()),
            1 => drop(stack.redo()),
            2 | 3 => {
                stack.begin_paint_stroke(layer);
                let value = dice.unit();
                if dice.roll(2) == 0 {
                    stack.paint_mask_3d_dab(mesh, layer, points[0], value, brush.radius, 0.9, brush.falloff, brush.symmetry);
                } else {
                    stack.paint_mask_3d_ribbon(mesh, layer, &points, value, brush.radius, 0.9, brush.falloff, brush.symmetry);
                }
                stack.end_paint_stroke();
            }
            5 => {
                stack.begin_paint_stroke(layer);
                stack.paint_3d_material_dab(mesh, layer, points[0], brush, None, 1.0, [0.0; 3], 1, 1, false);
                stack.paint_3d_clone_dab(mesh, layer, points[0], points[1], brush.radius, 0.7, brush.falloff, brush.symmetry, [0.0; 3], 1, 1);
                stack.end_paint_stroke();
            }
            kind => {
                stack.begin_paint_stroke(layer);
                stack.paint_3d_material_ribbon(mesh, layer, &points, brush, None, 1.0, [0.0; 3], 1, 1, kind == 4);
                stack.end_paint_stroke();
            }
        }
    }

    fn edit(dice: &mut Dice, stack: &mut MaterialLayerStack) {
        fn collect(layers: &[MaterialLayer], ids: &mut Vec<u32>) {
            for layer in layers {
                ids.push(layer.id);
                if let MaterialLayerKind::Group { children, .. } = &layer.kind {
                    collect(children, ids);
                }
            }
        }
        let mut ids = Vec::new();
        collect(&stack.layers, &mut ids);
        let id = ids[dice.roll(ids.len() as u32) as usize];
        let layer = stack.get_layer_mut(id).expect("a layer");
        let (visible, opacity, mode, channels) = (layer.visible, layer.opacity, layer.blend_mode, layer.channels);
        match dice.roll(10) {
            0 | 1 => drop(stack.set_layer_props(id, !visible, opacity, mode, channels)),
            2 | 3 => drop(stack.set_layer_props(id, visible, dice.unit(), mode, channels)),
            4 => drop(stack.set_layer_props(id, visible, opacity, LayerBlendMode::Multiply, PbrChannelMask(channels.0 ^ PbrChannelMask::ROUGHNESS.0))),
            5 => drop(stack.set_fill_values(id, dice.color(), dice.unit(), dice.unit(), dice.unit(), [dice.unit(), 0.0, 0.0])),
            6 => {
                let op = mask_effect(dice);
                stack.edit_layer_mask(id, |mask| mask.push_effect(op, LayerBlendMode::Normal, 0.7));
            }
            7 => {
                let channels = PbrChannelMask(1 << dice.roll(7) | 1 << dice.roll(7));
                let filter = ChannelFilter { filter: filter(dice), channels, enabled: dice.roll(5) != 0 };
                stack.edit_layer_filters(id, |filters| filters.push(filter));
            }
            8 => drop(stack.set_layer_uv_transform(id, ProjectionMode::Uv, 1.0 + 3.0 * dice.unit(), dice.unit(), 0.0, 0.3, 4.0, 0.0)),
            _ => {
                let last = stack.layers.len() as u32;
                stack.move_layer(dice.roll(last) as usize, dice.roll(last) as usize);
            }
        }
    }

    /// Paints and edits random stacks in small steps, and checks that every texel looks as after a full refresh.
    fn check_steps(mesh: &Mesh, seeds: std::ops::RangeInclusive<u64>, seam_blend: impl Fn(&mut Dice) -> u32, tolerance: f32) {
        let mut bad = Vec::new();
        for seed in seeds {
            let mut dice = Dice(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(seed));
            let (mut stack, paints) = random_stack(&mut dice, SIZE);
            stack.seam_blend_px = seam_blend(&mut dice);
            stack.sync_uv_gutter(mesh);
            stack.evaluate_full();
            for _ in 0..8 {
                step(&mut dice, &mut stack, mesh, &paints);
                if dice.roll(2) == 0 {
                    if dice.roll(3) != 0 {
                        stack.push_structural_undo_snapshot();
                    }
                    edit(&mut dice, &mut stack);
                }
                if dice.roll(4) != 0 {
                    stack.evaluate_dirty();
                }
                for _ in 0..dice.roll(4) {
                    if dice.roll(3) == 0 { stack.redo() } else { stack.undo() };
                    if dice.roll(4) != 0 {
                        stack.evaluate_dirty();
                    }
                }
            }
            stack.evaluate_dirty();
            let shown = stack.composite.to_pbr();
            stack.evaluate_full();
            let names = ["base color", "metallic", "roughness", "height", "normal", "ao", "emissive"];
            let planes = |set: &crate::PbrTextureSet| [
                set.base_color.data.clone(), set.metallic.data.clone(), set.roughness.data.clone(), set.height.data.clone(),
                set.normal.data.clone(), set.ao.data.clone(), set.emissive.data.clone(),
            ];
            for (name, (a, b)) in names.iter().zip(planes(&shown).iter().zip(&planes(&stack.composite.to_pbr()))) {
                let wrong = a.iter().zip(b).filter(|(a, b)| (0..4).any(|k| (a[k] - b[k]).abs() > tolerance)).count();
                if wrong > 0 { bad.push((seed, name.to_string(), wrong)); }
            }
        }
        assert!(bad.is_empty(), "{} {bad:?}", bad.len());
    }

    #[test]
    fn painting_any_stack_step_by_step_equals_a_full_refresh() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        check_steps(&mesh, 1..=150, |_| 0, 2e-3);
    }

    #[test]
    fn painting_across_uv_seams_step_by_step_equals_a_full_refresh() {
        let mut mesh = primitives::make_icosphere(0.7, 3);
        mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
        mesh.ensure_topology();
        check_steps(&mesh, 1..=150, |dice| [0, 0, 1, 4, 8][dice.roll(5) as usize], 2e-3);
    }

    #[test]
    fn a_live_preview_follows_every_edit() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        for seed in 1..=60 {
            let mut dice = Dice(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(seed));
            let (mut stack, paints) = random_stack(&mut dice, 256);
            let mut live = (LivePreview::default(), MaterialLayerStack::new(1, 1));
            for round in 0..8 {
                match dice.roll(3) {
                    0 => step(&mut dice, &mut stack, &mesh, &paints),
                    _ => edit(&mut dice, &mut stack),
                }
                if round == 4 {
                    stack.sync_uv_gutter(&mesh);
                }
                let mut fresh = (LivePreview::default(), MaterialLayerStack::new(1, 1));
                let [live, fresh] = [&mut live, &mut fresh].map(|(preview, small)| {
                    assert!(preview.sync(small, &stack, 64));
                    small.evaluate_dirty();
                    small.composite.to_pbr()
                });
                for (name, a, b) in [("color", &live.base_color, &fresh.base_color), ("height", &live.height, &fresh.height), ("normal", &live.normal, &fresh.normal), ("glow", &live.emissive, &fresh.emissive)] {
                    let same = a.data.iter().zip(&b.data).all(|(a, b)| (0..4).all(|k| (a[k] - b[k]).abs() < 2e-3));
                    assert!(same, "{name} of stack {seed} in round {round}");
                }
            }
        }
    }

    #[test]
    fn a_live_preview_looks_like_the_texture_it_stands_for() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        let mut stack = MaterialLayerStack::new(512, 512);
        let mut position = Tex2D::empty(512, 512);
        position.data.extend((0..512 * 512).map(|i| [(i % 512) as f32 / 511.0, 0.5, (i / 512) as f32 / 511.0, 1.0]));
        stack.set_mesh_maps([(MeshMapKind::Position, position)].into_iter().collect());
        let maps = stack.add_fill_layer("Maps", [0.5; 4], 0.0, 0.5, 0.5);
        let texels: Vec<i32> = (0..512 * 512).map(|i| (i % 512 / 2) << 16 | (i / 512 / 2) << 8 | 0x40).collect();
        stack.set_fill_packed_maps(maps, PackedPbrMaps::new(512, 512, &texels, Some(&texels), None).expect("maps that fit"));
        let mud = stack.add_fill_layer("Mud", [0.2, 0.1, 0.05, 1.0], 0.0, 0.9, 0.6);
        let ground = MaskEffectOp::PositionGenerator { axis: 0, min_val: 0.2, max_val: 0.8, invert: false };
        stack.edit_layer_mask(mud, |mask| mask.push_effect(ground, LayerBlendMode::Normal, 1.0));
        let paint = stack.add_paint_layer("Paint");
        let brush = MultiChannelBrush { base_color: [0.9, 0.1, 0.1, 1.0], radius: 0.3, strength: 1.0, ..Default::default() };
        stack.paint_3d_material_ribbon(&mesh, paint, &[[-0.5, 0.0, -0.3], [0.4, 0.0, 0.2]], brush, None, 1.0, [0.0; 3], 1, 1, false);
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();

        let (mut preview, mut small) = (LivePreview::default(), MaterialLayerStack::new(1, 1));
        assert!(preview.sync(&mut small, &stack, 128));
        small.evaluate_dirty();
        assert_eq!((small.width, small.height), (128, 128));
        let (mut most, mut sum) = (0.0f32, 0.0);
        for y in 0..128 {
            for x in 0..128 {
                let block = (0..16).map(|i| stack.composite.base_color.data[(y * 4 + i / 4) * 512 + x * 4 + i % 4]);
                let full = block.fold([0.0; 3], |sum, px| std::array::from_fn(|k| sum[k] + px[k] / 16.0));
                let shown = small.composite.base_color.data[y * 128 + x];
                let error = (0..3).map(|k| (full[k] - shown[k]).abs()).fold(0.0, f32::max);
                most = most.max(error);
                sum += error;
            }
        }
        let average = sum / (128.0 * 128.0);
        assert!(average < 0.004 && most < 0.06, "off by {average} on average and {most} at most");

        assert!(!preview.sync(&mut small, &stack, 512), "A texture that is small enough needs no preview");
    }

    #[test]
    fn stroke_records_keep_each_pen_and_follow_undo() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = stack.add_paint_layer("Paint");
        let brush = MultiChannelBrush { base_color: [1.0, 0.0, 0.0, 1.0], strength: 1.0, ..Default::default() };
        stack.begin_paint_stroke(layer);
        for (x, radius) in [(-0.6, 0.05), (-0.5, 0.05), (0.0, 0.2), (0.6, 0.05)] {
            let pen = MultiChannelBrush { radius, ..brush };
            stack.paint_3d_material_ribbon(&mesh, layer, &[[x, 0.0, 0.0]], pen, None, 1.0, [0.0; 3], 1, 1, false);
        }
        stack.end_paint_stroke();
        assert_eq!((stack.stroke_count(), stack.stroke_records().len()), (1, 3));

        let painted = |stack: &MaterialLayerStack| {
            stack.composite.base_color.data.iter().filter(|c| c[0] > 0.8 && c[1] < 0.2).count()
        };
        stack.evaluate_dirty();
        let live = painted(&stack);
        let mut loaded = MaterialLayerStack::from_archive(&stack.to_archive()).expect("an archive");
        assert_eq!((loaded.stroke_count(), loaded.stroke_records().len()), (1, 3));
        loaded.reproject_strokes(&mut mesh.clone(), SIZE, SIZE, 1, 1);
        assert_eq!(painted(&loaded), live, "Each part of the stroke is repeated with its own pen");

        stack.undo();
        assert_eq!(stack.stroke_count(), 0);
        stack.reproject_strokes(&mut mesh.clone(), 2 * SIZE, 2 * SIZE, 1, 1);
        assert_eq!(painted(&stack), 0, "A stroke that was undone stays away at another texture size");
    }

    #[test]
    fn redo_brings_the_records_of_a_stroke_back() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = stack.add_paint_layer("Paint");
        for x in [-0.5, 0.5] {
            stack.begin_paint_stroke(layer);
            stack.paint_3d_material_ribbon(&mesh, layer, &[[x, 0.0, 0.0]], MultiChannelBrush::default(), None, 1.0, [0.0; 3], 1, 1, false);
            stack.end_paint_stroke();
        }
        let records = |stack: &MaterialLayerStack| stack.stroke_records().iter().map(|s| s.dabs[0][0]).collect::<Vec<_>>();
        stack.undo();
        assert_eq!(records(&stack), [-0.5]);
        stack.undo();
        stack.redo();
        stack.redo();
        assert_eq!(records(&stack), [-0.5, 0.5]);
    }
}
