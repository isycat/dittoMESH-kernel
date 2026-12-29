//! What differs between two states of a layer list, so that undoing an edit blends only that again.

use super::*;
use std::sync::Arc;

/// Copies what `was` has evaluated to the layers of `now` that still have the same settings.
pub(super) fn keep_evaluated(now: &mut [MaterialLayer], was: &[MaterialLayer]) {
    fn collect<'a>(layers: &'a [MaterialLayer], known: &mut HashMap<u32, &'a MaterialLayer>) {
        for layer in layers {
            known.insert(layer.id, layer);
            if let MaterialLayerKind::Group { children, .. } = &layer.kind {
                collect(children, known);
            }
        }
    }
    fn hand_over(layers: &mut [MaterialLayer], known: &HashMap<u32, &MaterialLayer>) {
        for layer in layers {
            layer.cache_dirty = false;
            layer.mask_touched = false;
            if let Some(was) = known.get(&layer.id).filter(|was| !was.cache_dirty) {
                if layer.cached_mask.is_none() && !was.mask_touched && same_mask(&layer.mask, &was.mask) {
                    layer.cached_mask = was.cached_mask.clone();
                }
                if was.cached_pbr.is_some() && same_maps(layer, was) {
                    layer.cached_pbr = was.cached_pbr.clone();
                }
            }
            if let MaterialLayerKind::Group { children, .. } = &mut layer.kind {
                hand_over(children, known);
            }
        }
    }
    let mut known = HashMap::new();
    collect(was, &mut known);
    hand_over(now, &known);
}

/// Drops what was evaluated for layers that go into the history. A mask stays when `now` paints on the same tiles, since it takes no more memory then.
pub(super) fn strip_for_history(was: &mut [MaterialLayer], now: &[MaterialLayer]) {
    for layer in was {
        let mask = layer.cached_mask.take().filter(|mask| {
            let painted = find_layer_ref(now, layer.id).and_then(|now| now.mask.bitmap.as_deref());
            !layer.cache_dirty && !layer.mask_touched && painted.is_some_and(|painted| shares_tiles(mask, painted))
        });
        layer.strip_derived_caches();
        layer.cached_mask = mask;
    }
}

/// The tiles, out of `slots`, that a change from `was` to `now` can alter, or nothing when it takes all of them.
pub(super) fn changed_tiles(now: &[MaterialLayer], was: &[MaterialLayer], slots: usize) -> Option<Vec<usize>> {
    let reads_anchor = |layer: &MaterialLayer| layer.any(&|layer: &MaterialLayer| layer.mask.reads_anchor());
    if now.iter().chain(was).any(reads_anchor) {
        return None;
    }
    let shared = |layers: &[MaterialLayer], others: &[MaterialLayer]| -> Vec<u32> {
        layers.iter().map(|layer| layer.id).filter(|id| others.iter().any(|other| other.id == *id)).collect()
    };
    if shared(now, was) != shared(was, now) {
        return None;
    }
    let mut changed = vec![false; slots];
    let mark = |changed: &mut [bool], test: &dyn Fn(usize) -> bool| {
        changed.iter_mut().enumerate().for_each(|(slot, flag)| if !*flag && test(slot) { *flag = true; });
    };
    let reaches = |layer: &MaterialLayer, slot: usize| layer.shows() && layer.reaches(slot);
    for layer in now {
        match was.iter().find(|other| other.id == layer.id) {
            None => mark(&mut changed, &|slot| reaches(layer, slot)),
            Some(other) if !layer.shows() && !other.shows() => {}
            Some(other) => {
                let mask = same_mask(&layer.mask, &other.mask);
                let maps = same_maps(layer, other);
                if same_blending(layer, other) && (mask || maps) {
                    if mask && maps {
                        continue;
                    }
                    if !mask {
                        if let (Some(a), Some(b)) = (layer.whole_mask(), other.whole_mask()) {
                            mark(&mut changed, &|slot| differs(a, b, slot));
                            continue;
                        }
                    }
                }
                // A group that only has other layers in it changes where they do.
                if let (MaterialLayerKind::Group { children: a, pass_through }, MaterialLayerKind::Group { children: b, pass_through: other_pass_through }) = (&layer.kind, &other.kind)
                    && same_mask(&layer.mask, &other.mask)
                    && same_blending(layer, other)
                    && pass_through == other_pass_through
                    && layer.filters == other.filters
                    && !layer.is_filtered()
                    && let Some(inside) = changed_tiles(a, b, slots)
                {
                    for &slot in &inside {
                        if !changed[slot] && !layer.masks_out(slot) {
                            changed[slot] = true;
                        }
                    }
                    continue;
                }
                mark(&mut changed, &|slot| reaches(layer, slot) || reaches(other, slot));
            }
        }
    }
    for layer in was.iter().filter(|layer| !now.iter().any(|other| other.id == layer.id)) {
        mark(&mut changed, &|slot| reaches(layer, slot));
    }
    Some(changed.iter().enumerate().filter(|(_, changed)| **changed).map(|(slot, _)| slot).collect())
}

fn differs<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>, slot: usize) -> bool {
    match (a.tiles().get(slot), b.tiles().get(slot)) {
        (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
        _ => true,
    }
}

fn shares_tiles<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>) -> bool {
    a.tiles().len() == b.tiles().len() && (0..a.tiles().len()).any(|slot| !a.is_unpainted(slot) && !differs(a, b, slot))
}

fn same_tiles<const N: usize>(a: &TiledTex<N>, b: &TiledTex<N>) -> bool {
    (a.width, a.height, a.tiles().len()) == (b.width, b.height, b.tiles().len()) && (0..a.tiles().len()).all(|slot| !differs(a, b, slot))
}

fn same_mask(a: &MaskStack, b: &MaskStack) -> bool {
    let bitmaps = match (&a.bitmap, &b.bitmap) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || same_tiles(a, b),
        _ => false,
    };
    bitmaps && (a.enabled, a.invert_final) == (b.enabled, b.invert_final) && a.effects == b.effects
}

fn same_blending(a: &MaterialLayer, b: &MaterialLayer) -> bool {
    (a.visible, a.opacity, a.blend_mode, a.channels) == (b.visible, b.opacity, b.blend_mode, b.channels) && a.channel_overrides == b.channel_overrides
}

/// Whether two layers show the same material, apart from their masks and how they blend.
fn same_maps(a: &MaterialLayer, b: &MaterialLayer) -> bool {
    let placed = |l: &MaterialLayer| (l.projection, l.triplanar_hardness, l.projection_tiling, l.uv_offset, l.uv_rotation_rad, l.tile_edge_blend);
    placed(a) == placed(b) && a.filters == b.filters && same_kind(&a.kind, &b.kind)
}

fn same_kind(a: &MaterialLayerKind, b: &MaterialLayerKind) -> bool {
    use MaterialLayerKind as Kind;
    match (a, b) {
        (
            Kind::Fill { base_color, metallic, roughness, height, emissive, projection, tiling, custom, maps },
            Kind::Fill {
                base_color: base_color_b,
                metallic: metallic_b,
                roughness: roughness_b,
                height: height_b,
                emissive: emissive_b,
                projection: projection_b,
                tiling: tiling_b,
                custom: custom_b,
                maps: maps_b,
            },
        ) => {
            let maps = match (maps, maps_b) {
                (None, None) => true,
                (Some(FillMaps::Float(a)), Some(FillMaps::Float(b))) => Arc::ptr_eq(a, b),
                (Some(FillMaps::Packed(a)), Some(FillMaps::Packed(b))) => Arc::ptr_eq(a, b),
                _ => false,
            };
            maps && (base_color, metallic, roughness, height, emissive) == (base_color_b, metallic_b, roughness_b, height_b, emissive_b)
                && (projection, tiling, custom) == (projection_b, tiling_b, custom_b)
        }
        (Kind::Paint { channels: a, paint_alpha: alpha_a }, Kind::Paint { channels: b, paint_alpha: alpha_b }) => {
            let custom = || a.custom.len() == b.custom.len() && a.custom.iter().all(|(name, tex)| b.custom.get(name).is_some_and(|other| same_tiles(tex, other)));
            let planes = || {
                [(&a.base_color, &b.base_color), (&a.normal, &b.normal), (&a.emissive, &b.emissive)].into_iter().all(|(a, b)| same_tiles(a, b))
                    && [(&a.roughness, &b.roughness), (&a.height, &b.height), (&a.ao, &b.ao)].into_iter().all(|(a, b)| same_tiles(a, b))
                    && same_tiles(&a.metallic, &b.metallic)
            };
            (Arc::ptr_eq(alpha_a, alpha_b) || same_tiles(alpha_a, alpha_b)) && (Arc::ptr_eq(a, b) || planes() && custom())
        }
        (Kind::ProceduralGraph { graph: a }, Kind::ProceduralGraph { graph: b }) => a == b,
        (Kind::Adjustment { filter: a }, Kind::Adjustment { filter: b }) => a == b,
        (Kind::Group { children: a, pass_through: through_a }, Kind::Group { children: b, pass_through: through_b }) => {
            through_a == through_b
                && a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| a.id == b.id && same_blending(a, b) && same_mask(&a.mask, &b.mask) && same_maps(a, b))
        }
        _ => false,
    }
}
