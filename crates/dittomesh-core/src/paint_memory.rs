//! What a layer stack holds in memory, and the limit on its undo history.

use super::*;
use crate::material_graph::{Composite, PbrTextureSet, Texture};
use std::collections::HashSet;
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
    seen: HashSet<usize>,
    bytes: usize,
}

impl Tally {
    fn block<T: ?Sized>(&mut self, block: &Arc<T>, bytes: usize) {
        if self.seen.insert(Arc::as_ptr(block).cast::<()>() as usize) {
            self.bytes += bytes;
        }
    }

    fn tiles<const N: usize>(&mut self, tex: &TiledTex<N>) {
        let blank = tex.blank_tile();
        self.block(blank, size_of::<Tile<N>>());
        for tile in tex.tiles().iter().filter(|tile| !Arc::ptr_eq(tile, blank)) {
            self.block(tile, size_of::<Tile<N>>());
        }
    }

    fn channels(&mut self, channels: &PaintChannels) {
        let PaintChannels { base_color, metallic, roughness, height, normal, ao, emissive, custom } = channels;
        [base_color, normal, emissive].into_iter().chain(custom.values()).for_each(|tex| self.tiles(tex));
        [roughness, height, ao].into_iter().for_each(|tex| self.tiles(tex));
        self.tiles(metallic);
    }

    fn layers(&mut self, layers: &[MaterialLayer]) {
        for layer in layers {
            if let Some(mask) = &layer.mask.bitmap {
                self.tiles(mask);
            }
            match &layer.kind {
                MaterialLayerKind::Paint { channels, paint_alpha } => {
                    self.channels(channels);
                    self.tiles(paint_alpha);
                }
                MaterialLayerKind::Fill { maps: Some(FillMaps::Float(maps)), .. } => self.block(maps, set_bytes(maps)),
                MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } => {
                    self.block(maps, (maps.base.len() + maps.aorm.len() + maps.emissive.len()) * size_of::<u32>());
                }
                MaterialLayerKind::Group { children, .. } => self.layers(children),
                _ => {}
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

    fn change(&mut self, change: &UndoChange) {
        match change {
            UndoChange::Structure { layers, .. } => {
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

impl MaterialLayerStack {
    pub fn memory(&self) -> PaintMemory {
        let mut tally = Tally::default();
        tally.layers(&self.layers);
        let layers = tally.take() + self.mesh_maps.values().map(BakedMap::bytes).sum::<usize>();
        self.undo_stack.iter().chain(&self.redo_stack).for_each(|patch| tally.change(&patch.change));
        let below = self.below_cache.iter().flat_map(|cache| &cache.tiles).flatten().map(|tile| std::mem::size_of_val(&**tile));
        PaintMemory {
            layers,
            composite: composite_bytes(&self.composite),
            caches: cache_bytes(&self.layers) + below.sum::<usize>() + self.surface.bytes(),
            history: tally.take(),
        }
    }

    /// Forgets the oldest edits while the history holds more than its budget. The last edit always stays.
    pub(super) fn trim_history(&mut self) {
        let mut tally = Tally::default();
        tally.layers(&self.layers);
        tally.take();
        let mut kept = 0;
        for patch in self.undo_stack.iter().rev() {
            tally.change(&patch.change);
            if tally.bytes > self.history_budget && kept > 0 {
                break;
            }
            kept += 1;
        }
        let forgotten = self.undo_stack.len() - kept;
        self.undo_stack.drain(..forgotten);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
