//! Pieces of a texture set, for compositing one dirty rectangle without touching the rest of the texture.

use crate::material_graph::{PbrTextureSet, Tex2D};
use crate::material_layers::PbrPlanes;
use crate::paint_tile_engine::{PACK_CH_AORM, PACK_CH_BASE, PACK_CH_EMISSIVE, PACK_CH_NORMAL};
use crate::tiled_tex::{TexelPlane, TiledTex, tile_columns};
use std::collections::BTreeMap;

/// `[x0, y0, x1, y1]`, without the last column and row.
pub(crate) type Rect = [u32; 4];

/// The texels of a plane within a rectangle, as a texture of the rectangle's size.
pub(crate) fn crop<P: TexelPlane>(src: &P, [x0, y0, x1, y1]: Rect) -> Tex2D {
    let mut data = Vec::with_capacity(((x1 - x0) * (y1 - y0)) as usize);
    for y in y0 as usize..y1 as usize {
        for (from, to) in tile_columns(x0 as usize, x1 as usize) {
            data.extend_from_slice(src.row(y, from, to));
        }
    }
    Tex2D { width: x1 - x0, height: y1 - y0, data }
}

/// Writes a texture of the rectangle's size over the texels within it.
pub(crate) fn paste(dst: &mut Tex2D, src: &Tex2D, [x0, y0, x1, y1]: Rect) {
    let (width, stride) = ((x1 - x0) as usize, dst.width as usize);
    for (row, texels) in src.data.chunks_exact(width).take((y1 - y0) as usize).enumerate() {
        let at = (y0 as usize + row) * stride + x0 as usize;
        dst.data[at..at + width].copy_from_slice(texels);
    }
}

/// A piece of a texture, addressed by the place of its texels in the whole one.
pub(crate) struct RectTex {
    rect: Rect,
    size: (u32, u32),
    data: Vec<[f32; 4]>,
}

impl RectTex {
    /// `piece` holds the texels of `rect`, which lies in a texture of `size`.
    pub fn new(piece: Tex2D, rect: Rect, size: (u32, u32)) -> Self {
        Self { rect, size, data: piece.data }
    }

    fn empty(rect: Rect, size: (u32, u32)) -> Self {
        Self { rect, size, data: Vec::new() }
    }

    fn swap_with(&mut self, dst: &mut Tex2D) {
        let [x0, y0, x1, _] = self.rect;
        let (width, stride) = ((x1 - x0) as usize, dst.width as usize);
        for (row, texels) in self.data.chunks_exact_mut(width).enumerate() {
            let at = (y0 as usize + row) * stride + x0 as usize;
            dst.data[at..at + width].swap_with_slice(texels);
        }
    }
}

impl TexelPlane for RectTex {
    fn has_texels(&self) -> bool {
        !self.data.is_empty()
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; 4]] {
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
    Whole(&'a TiledTex),
    Piece(RectTex),
}

impl TexelPlane for MaskPlane<'_> {
    fn has_texels(&self) -> bool {
        match self {
            Self::Whole(tex) => tex.has_texels(),
            Self::Piece(tex) => tex.has_texels(),
        }
    }
    #[inline]
    fn row(&self, y: usize, x0: usize, x1: usize) -> &[[f32; 4]] {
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

/// One rectangle of a composite, for layers that blend among themselves before they reach the rest.
pub(crate) struct RectSet {
    planes: [RectTex; 7],
    custom: BTreeMap<String, RectTex>,
}

impl RectSet {
    /// Copies the planes of the channels in `gate`.
    pub fn copy(src: &PbrTextureSet, rect: Rect, gate: u32) -> Self {
        let size = src.base_color.size();
        let gates = [PACK_CH_BASE, PACK_CH_AORM, PACK_CH_AORM, PACK_CH_NORMAL, PACK_CH_NORMAL, PACK_CH_AORM, PACK_CH_EMISSIVE];
        let source = src.planes();
        Self {
            planes: std::array::from_fn(|i| {
                if gate & gates[i] == 0 { RectTex::empty(rect, size) } else { RectTex::new(crop(source[i], rect), rect, size) }
            }),
            custom: src.custom.iter().map(|(name, tex)| (name.clone(), RectTex::new(crop(tex, rect), rect, size))).collect(),
        }
    }

    /// Exchanges these texels with those of `dst`.
    pub fn swap_with(&mut self, dst: &mut PbrTextureSet) {
        let targets = [
            &mut dst.base_color, &mut dst.metallic, &mut dst.roughness, &mut dst.height, &mut dst.normal, &mut dst.ao, &mut dst.emissive,
        ];
        for (piece, target) in self.planes.iter_mut().zip(targets) {
            piece.swap_with(target);
        }
        for (name, piece) in &mut self.custom {
            if let Some(target) = dst.custom.get_mut(name) {
                piece.swap_with(target);
            }
        }
    }
}

impl PbrPlanes for RectSet {
    type Plane = RectTex;
    fn planes(&self) -> [&RectTex; 7] {
        self.planes.each_ref()
    }
    fn custom(&self) -> &BTreeMap<String, RectTex> {
        &self.custom
    }
}

#[cfg(test)]
mod tests {
    use crate::material_graph::{LayerBlendMode, MeshMapKind, Tex2D};
    use crate::material_layers::{AnchorChannel, LayerFilter, MaskEffectOp, MaterialLayerStack, MultiChannelBrush, PbrChannelMask};
    use crate::scene::Mesh;
    use crate::{PackedPbrMaps, primitives};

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
        match dice.roll(7) {
            0 => LayerFilter::Invert,
            1 => LayerFilter::Levels { in_low: 0.1, in_mid: 0.8, in_high: 0.9, out_low: 0.0, out_high: 1.0 },
            2 => LayerFilter::HistogramScan { position: 0.5, contrast: 0.3 },
            3 => LayerFilter::GradientMap { stops: vec![(0.0, [0.1, 0.0, 0.4, 1.0]), (1.0, [1.0, 0.8, 0.2, 1.0])] },
            4 => LayerFilter::Blur { radius: 3.0 },
            _ => LayerFilter::Hsl { hue_shift: 0.2, saturation: 0.7, lightness: -0.1 },
        }
    }

    fn mask_effect(dice: &mut Dice) -> MaskEffectOp {
        match dice.roll(6) {
            0 => MaskEffectOp::CurvatureGenerator { balance: 0.5, contrast: 0.4, invert: false, grunge_amount: 0.3, grunge_scale: 5.0, seed: 3 },
            1 => MaskEffectOp::WorldNormalGenerator { direction: [0.2, 1.0, 0.0], balance: 0.6, contrast: 0.2 },
            2 => MaskEffectOp::Filter(filter(dice)),
            3 => MaskEffectOp::TriplanarNoise { scale: 4.0, octaves: 2, balance: 0.5, contrast: 0.4, seed: 9 },
            _ => MaskEffectOp::AnchorRef { anchor_name: "anchor".into(), channel: AnchorChannel::Height, levels_lo: 0.2, levels_hi: 0.9, invert: false },
        }
    }

    /// Adds layers, some of them in groups, and returns the ones that can be painted.
    fn random_stack(dice: &mut Dice) -> (MaterialLayerStack, Vec<u32>) {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let kinds = [MeshMapKind::Position, MeshMapKind::Curvature, MeshMapKind::WorldNormal, MeshMapKind::AmbientOcclusion];
        stack.set_mesh_maps(kinds.map(|kind| {
            let mut map = noise(dice, SIZE);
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
            kind => {
                stack.begin_paint_stroke(layer);
                stack.paint_3d_material_ribbon(mesh, layer, &points, brush, None, 1.0, [0.0; 3], 1, 1, kind == 4);
                stack.end_paint_stroke();
            }
        }
    }

    #[test]
    fn painting_any_stack_step_by_step_equals_a_full_refresh() {
        let mut mesh = primitives::make_grid(2.0, 2.0, 12, 12);
        mesh.ensure_topology();
        let mut bad = Vec::new();
        for seed in 1..=150 {
            let mut dice = Dice(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(seed));
            let (mut stack, paints) = random_stack(&mut dice);
            stack.sync_uv_gutter(&mesh);
            stack.evaluate_full();
            for _ in 0..8 {
                step(&mut dice, &mut stack, &mesh, &paints);
                if dice.roll(4) != 0 {
                    stack.evaluate_dirty();
                }
            }
            stack.evaluate_dirty();
            let shown = stack.composite.clone();
            stack.evaluate_full();
            let names = ["base color", "metallic", "roughness", "height", "normal", "ao", "emissive"];
            let planes = |set: &crate::PbrTextureSet| [
                set.base_color.data.clone(), set.metallic.data.clone(), set.roughness.data.clone(), set.height.data.clone(),
                set.normal.data.clone(), set.ao.data.clone(), set.emissive.data.clone(),
            ];
            for (name, (a, b)) in names.iter().zip(planes(&shown).iter().zip(&planes(&stack.composite))) {
                let wrong = a.iter().zip(b).filter(|(a, b)| (0..4).any(|k| (a[k] - b[k]).abs() > 2e-3)).count();
                if wrong > 0 { bad.push((seed, name.to_string(), wrong)); }
            }
        }
        assert!(bad.is_empty(), "{} {bad:?}", bad.len());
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
        assert_eq!((stack.stroke_count(), stack.recorded_strokes.len()), (1, 3));

        let painted = |stack: &MaterialLayerStack| {
            stack.composite.base_color.data.iter().filter(|c| c[0] > 0.8 && c[1] < 0.2).count()
        };
        stack.evaluate_dirty();
        let live = painted(&stack);
        let mut loaded = MaterialLayerStack::from_archive(&stack.to_archive()).expect("an archive");
        assert_eq!((loaded.stroke_count(), loaded.recorded_strokes.len()), (1, 3));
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
        let records = |stack: &MaterialLayerStack| stack.recorded_strokes.iter().map(|s| s.dabs[0][0]).collect::<Vec<_>>();
        stack.undo();
        assert_eq!(records(&stack), [-0.5]);
        stack.undo();
        stack.redo();
        stack.redo();
        assert_eq!(records(&stack), [-0.5, 0.5]);
    }
}
