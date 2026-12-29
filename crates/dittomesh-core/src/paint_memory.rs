//! What a layer stack holds in memory, and the limit on its undo history.

use super::*;
use crate::material_graph::{Composite, PbrTextureSet, Texture};
use super::layer_steps::StepPixels;
use crate::strokes::{BrushTip, PaintSource, StrokePicture};
use crate::det_hash::DetHashSet;
use std::mem::size_of;
use std::sync::Arc;

/// The oldest edits are forgotten when the history alone holds more than this.
#[cfg(target_pointer_width = "32")]
pub(super) const HISTORY_BUDGET: usize = 256 << 20;
#[cfg(not(target_pointer_width = "32"))]
pub(super) const HISTORY_BUDGET: usize = 1 << 30;

/// Bytes of texels held by a [`MaterialLayerStack`]. What several owners share counts once, for the first of them here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PaintMemory {
    /// Painted tiles, mask bitmaps, fill textures and baked maps.
    pub layers: usize,
    /// The blended texture.
    pub composite: usize,
    /// Everything that can be computed again: evaluated masks, blended layers below the edited one, the surface under the brush.
    pub caches: usize,
    /// What only the undo and redo history still holds.
    pub history: usize,
}

/// Adds up blocks, each of them once.
#[derive(Default)]
struct Tally {
    seen: DetHashSet<usize>,
    bytes: usize,
}

impl Tally {
    fn block<T: ?Sized>(&mut self, block: &Arc<T>, bytes: usize) {
        if self.seen.insert(Arc::as_ptr(block).cast::<()>() as usize) {
            self.bytes += bytes;
        }
    }

    /// Whether it comes to this owner for the first time. What the owner holds is in the sum after that.
    fn is_new<T>(&mut self, owner: &Arc<T>) -> bool {
        self.seen.insert(Arc::as_ptr(owner) as usize)
    }

    fn tiles<const N: usize>(&mut self, tex: &TiledTex<N>) {
        let blank = tex.blank_tile();
        self.block(blank, size_of::<Tile<N>>());
        for tile in tex.tiles().iter().filter(|tile| !Arc::ptr_eq(tile, blank)) {
            self.block(tile, size_of::<Tile<N>>());
        }
    }

    fn paint(&mut self, channels: &Arc<PaintChannels>, alpha: &Arc<TiledTex>) {
        if self.is_new(channels) {
            self.channels(channels);
        }
        if self.is_new(alpha) {
            self.tiles(alpha);
        }
    }

    fn channels(&mut self, channels: &PaintChannels) {
        let PaintChannels { base_color, metallic, roughness, height, normal, ao, emissive, custom } = channels;
        [base_color, normal, emissive].into_iter().chain(custom.values()).for_each(|tex| self.tiles(tex));
        [roughness, height, ao].into_iter().for_each(|tex| self.tiles(tex));
        self.tiles(metallic);
    }

    fn content(&mut self, content: &StepContent) {
        self.paint(&content.channels, &content.alpha);
    }

    fn picture(&mut self, picture: &Arc<StrokePicture>) {
        self.block(picture, picture.bytes());
    }

    fn steps(&mut self, steps: &Arc<LayerSteps>) {
        if !self.is_new(steps) {
            return;
        }
        for step in &steps.steps {
            match &step.kind {
                StepKind::Strokes(runs) => {
                    for run in runs.iter() {
                        if let BrushTip::Picture { picture, .. } = &run.brush.tip {
                            self.picture(picture);
                        }
                        for paint in &run.paints {
                            if let PaintSource::Picture { picture, .. } = &paint.source {
                                self.picture(picture);
                            }
                        }
                    }
                }
                StepKind::Pixels(pixels) => match &**pixels {
                    StepPixels::Texels(content) => self.content(content),
                    StepPixels::Pictures(pictures) => pictures.iter().flat_map(|p| [Some(&p.pixels), p.coverage.as_ref()]).flatten().for_each(|p| self.picture(p)),
                },
                StepKind::Patch(patch) => self.content(&patch.after),
                StepKind::Painted(_) | StepKind::PaintedMask(_) => {}
            }
        }
        self.content(&steps.result);
    }

    fn packed(&mut self, maps: &Arc<PackedPbrMaps>) {
        self.block(maps, (maps.base.len() + maps.aorm.len() + maps.emissive.len() + maps.normal.len()) * size_of::<u32>());
    }

    fn layers(&mut self, layers: &[MaterialLayer]) {
        for layer in layers {
            if let Some(mask) = layer.mask.bitmap.as_ref().filter(|mask| self.is_new(mask)) {
                self.tiles(mask);
            }
            layer.steps(false).into_iter().chain(layer.steps(true)).for_each(|steps| self.steps(steps));
            for effect in &layer.mask.effects {
                if let MaskEffectOp::Picture(MaskPicture { maps: Some(maps), .. }) = &effect.op {
                    self.packed(maps);
                }
            }
            match &layer.kind {
                MaterialLayerKind::Paint { channels, paint_alpha } => {
                    self.paint(channels, paint_alpha);
                }
                MaterialLayerKind::Fill { maps: Some(FillMaps::Float(maps)), .. } => self.block(maps, set_bytes(maps)),
                MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } => self.packed(maps),
                MaterialLayerKind::Group { children, .. } => self.layers(children),
                _ => {}
            }
        }
    }

    fn maps<'a>(&mut self, maps: impl Iterator<Item = (&'a MeshMapKind, &'a BakedMap)>) {
        for (_, map) in maps {
            if self.seen.insert(map.shared()) {
                self.bytes += map.bytes();
            }
        }
    }

    fn evaluated_masks(&mut self, layers: &[MaterialLayer]) {
        for layer in layers {
            layer.cached_mask.iter().for_each(|mask| self.tiles(mask));
            if let MaterialLayerKind::Group { children, .. } = &layer.kind {
                self.evaluated_masks(children);
            }
        }
    }

    fn patch(&mut self, patch: &MaterialUndoPatch) {
        patch.steps.iter().flatten().flatten().for_each(|steps| self.steps(steps));
        match &patch.change {
            UndoChange::Structure { layers, mesh_maps, .. } => {
                self.maps(mesh_maps.iter().flatten());
                self.layers(layers);
                self.evaluated_masks(layers);
            }
            UndoChange::Tiles(swaps) => {
                for swap in swaps {
                    match &swap.texels {
                        TileTexels::Gray(tile) => self.block(tile, size_of::<Tile<1>>()),
                        TileTexels::Covered(tile) => self.block(tile, size_of::<Tile<2>>()),
                        TileTexels::Color(tile) => self.block(tile, size_of::<Tile>()),
                    }
                }
            }
        }
    }

    /// The bytes added since the last call.
    fn take(&mut self) -> usize {
        std::mem::take(&mut self.bytes)
    }
}

fn texel_bytes<const N: usize>(tex: &Texture<N>) -> usize {
    std::mem::size_of_val(tex.data.as_slice())
}

fn set_bytes(set: &PbrTextureSet) -> usize {
    let PbrTextureSet { base_color, metallic, roughness, height, normal, ao, emissive, custom } = set;
    [base_color, metallic, roughness, height, normal, ao, emissive].into_iter().chain(custom.values()).map(texel_bytes).sum()
}

fn composite_bytes(composite: &Composite) -> usize {
    let Composite { base_color, metallic, roughness, height, normal, ao, emissive, custom } = composite;
    let gray: usize = [metallic, roughness, height, ao].map(texel_bytes).iter().sum();
    gray + texel_bytes(base_color) + texel_bytes(normal) + texel_bytes(emissive) + custom.values().map(texel_bytes).sum::<usize>()
}

fn cache_bytes(layers: &[MaterialLayer]) -> usize {
    fn maps(layers: &[MaterialLayer]) -> usize {
        let children = |layer: &MaterialLayer| if let MaterialLayerKind::Group { children, .. } = &layer.kind { maps(children) } else { 0 };
        layers.iter().map(|layer| layer.cached_pbr.as_ref().map_or(0, set_bytes) + children(layer)).sum()
    }
    let mut masks = Tally::default();
    masks.evaluated_masks(layers);
    masks.bytes + maps(layers)
}

impl PaintMemory {
    pub fn total(&self) -> usize {
        self.layers + self.composite + self.caches + self.history
    }
}

impl MaterialLayerStack {
    /// Frees all that can be computed again, for an object that nobody is painting. The next blend makes it anew.
    pub fn rest(&mut self) {
        if self.stroke_undo.is_some() {
            return;
        }
        self.invalidate_layer_caches();
        strip_layers_derived_caches(&mut self.layers);
        self.below_cache = None;
        self.steps_cache = Default::default();
        self.surface = SurfaceMap::default();
        self.eval_gutter_scratch = Vec::new();
        self.composite = Composite::new(1, 1);
    }

    /// Whether the blended texture is missing since [`Self::rest`].
    pub fn is_resting(&self) -> bool {
        (self.composite.base_color.width, self.composite.base_color.height) != (self.width, self.height)
    }

    /// Makes room for the blended texture again. Every tile is still marked for blending then.
    pub(super) fn regain_composite(&mut self) {
        if !self.is_resting() {
            return;
        }
        self.composite = Composite::new(self.width, self.height);
        for (name, spec) in &self.custom_channels {
            self.composite.custom.insert(name.clone(), Tex2D::new(self.width, self.height, spec.default_value));
        }
        self.mark_full_dirty();
    }

    /// Sets how many bytes the undo history may hold on its own, and forgets the oldest edits beyond that.
    pub fn set_history_budget(&mut self, bytes: usize) {
        self.history_budget = bytes;
        self.trim_history();
    }

    pub fn memory(&self) -> PaintMemory {
        let mut tally = Tally::default();
        tally.layers(&self.layers);
        tally.maps(self.mesh_maps.iter());
        let layers = tally.take();
        self.undo_stack.iter().chain(&self.redo_stack).for_each(|patch| tally.patch(patch));
        let below = self.below_cache.iter().flat_map(|cache| &cache.tiles).flatten().map(|tile| std::mem::size_of_val(&**tile));
        PaintMemory {
            layers,
            composite: composite_bytes(&self.composite),
            caches: cache_bytes(&self.layers) + below.sum::<usize>() + self.steps_cache.bytes() + self.surface.bytes() + self.seams.bytes(),
            history: tally.take(),
        }
    }

    /// Forgets the oldest edits while the history holds more than its budget. The last edit always stays.
    pub(super) fn trim_history(&mut self) {
        let mut tally = Tally::default();
        tally.layers(&self.layers);
        tally.maps(self.mesh_maps.iter());
        tally.take();
        let mut kept = 0;
        for patch in self.undo_stack.iter().rev() {
            tally.patch(patch);
            if tally.bytes > self.history_budget && kept > 0 {
                break;
            }
            kept += 1;
        }
        let forgotten = self.undo_stack.len() - kept;
        self.forget_oldest_edits(forgotten);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resting_stack_gives_its_memory_back_and_blends_the_same_again() {
        let mut stack = MaterialLayerStack::new(256, 256);
        let id = stack.add_paint_layer("Paint");
        let noise = MaskEffectOp::TriplanarNoise { scale: 4.0, octaves: 2, balance: 0.5, contrast: 0.4, seed: 9 };
        stack.edit_layer_mask(id, |mask| mask.push_effect(noise, LayerBlendMode::Normal, 0.5));
        stack.begin_paint_stroke(id);
        stack.paint_2d_dab(id, 0.5, 0.5, MultiChannelBrush { base_color: [1.0, 0.0, 0.0, 1.0], ..Default::default() }, 0.3, false);
        stack.rest();
        assert!(!stack.is_resting(), "Not in the middle of a stroke");
        stack.end_paint_stroke();
        stack.evaluate_dirty();
        let (before, shown) = (stack.memory(), stack.composite.to_pbr());

        stack.rest();
        assert!(stack.is_resting());
        let resting = stack.memory();
        assert_eq!((resting.layers, resting.caches), (before.layers, 0));
        assert!(resting.composite < 100);
        let (mut base, mut aorm) = (vec![0; 256 * 256], vec![0; 256 * 256]);
        let (rects, _) = stack.pack_dirty_pbr_tiles_argb_flipped(&mut base, &mut aorm, None, None, &mut [[0; 4]; 8], false);
        assert!(rects > 0 && !stack.is_resting());
        assert_eq!(stack.composite.base_color.data, shown.base_color.data);
        assert!(stack.undo());
    }

    #[test]
    fn a_full_history_forgets_its_oldest_strokes() {
        let mut stack = MaterialLayerStack::new(256, 256);
        let id = stack.add_paint_layer("Paint");
        stack.undo_stack.clear();
        let blank = stack.memory();
        assert_eq!((blank.history, blank.composite), (0, 256 * 256 * 4 * 14));
        stack.history_budget = 8 * size_of::<Tile>();
        for stroke in 0..12u8 {
            stack.begin_paint_stroke(id);
            let brush = MultiChannelBrush { base_color: [f32::from(stroke) / 12.0; 4], ..Default::default() };
            stack.paint_2d_dab(id, 0.1, 0.1, brush, 0.05, false);
            stack.end_paint_stroke();
            assert!(stack.memory().history <= stack.history_budget);
        }
        let kept = stack.undo_stack.len();
        assert!((1..12).contains(&kept), "{kept}");
        stack.history_budget = 0;
        stack.push_structural_undo_snapshot();
        assert_eq!(stack.undo_stack.len(), 1);
    }
}
