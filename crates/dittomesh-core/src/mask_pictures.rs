//! Pictures and materials that a mask reads as shades of gray.

use std::sync::Arc;

use crate::fill_maps::{Lane, PackedPbrMaps, Placement, SPAN, sample_seamless};
use crate::mask_lanes::MaskView;
use crate::material_layers::{MaskEffectOp, MaterialLayer, MaterialLayerKind, MaterialLayerStack, ProjectionMode, find_layer_mut};

/// What a mask reads of a picture. The first five are all that a plain picture has.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PictureChannel {
    #[default]
    Brightness = 0,
    Red = 1,
    Green = 2,
    Blue = 3,
    Alpha = 4,
    Height = 5,
    Roughness = 6,
    Metallic = 7,
    Ao = 8,
    Glow = 9,
}

impl PictureChannel {
    pub fn from_u32(code: u32) -> Self {
        [Self::Brightness, Self::Red, Self::Green, Self::Blue, Self::Alpha, Self::Height, Self::Roughness, Self::Metallic, Self::Ao, Self::Glow]
            .get(code as usize)
            .copied()
            .unwrap_or_default()
    }
}

/// A picture laid over the surface like the maps of a Fill layer.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskPicture {
    /// Without them the mask stays black.
    pub maps: Option<Arc<PackedPbrMaps>>,
    /// The name of a picture, or whatever an editor calls the material by.
    pub name: String,
    /// The maps come from a material, which can change.
    pub material: bool,
    pub channel: PictureChannel,
    pub projection: ProjectionMode,
    pub tiling: f32,
    pub offset: [f32; 2],
    pub rotation_rad: f32,
    pub triplanar_hardness: f32,
    pub tile_edge_blend: f32,
    pub invert: bool,
}

#[inline]
fn share(v: u32) -> f32 {
    (v & 0xFF) as f32 * (1.0 / 255.0)
}

/// How bright a texel is to the eye, from its bytes as they are.
#[inline]
fn brightness(px: u32) -> f32 {
    0.2126 * share(px >> 16) + 0.7152 * share(px >> 8) + 0.0722 * share(px)
}

impl MaskPicture {
    /// The plane that the channel lies in, how to read it, and what a material without that plane has.
    fn plane<'a>(&self, maps: &'a PackedPbrMaps) -> (&'a [u32], fn(u32) -> f32, f32) {
        let (plane, read, none): (_, fn(u32) -> f32, _) = match self.channel {
            PictureChannel::Brightness => (&maps.base, brightness, 0.0),
            PictureChannel::Red => (&maps.base, |px| share(px >> 16), 0.0),
            PictureChannel::Green => (&maps.base, |px| share(px >> 8), 0.0),
            PictureChannel::Blue => (&maps.base, share, 0.0),
            PictureChannel::Alpha => (&maps.base, |px| share(px >> 24), 0.0),
            PictureChannel::Height => (&maps.aorm, |px| share(px >> 24), 0.5),
            PictureChannel::Roughness => (&maps.aorm, |px| share(px >> 8), 0.5),
            PictureChannel::Metallic => (&maps.aorm, share, 0.0),
            PictureChannel::Ao => (&maps.aorm, |px| share(px >> 16), 1.0),
            PictureChannel::Glow => (&maps.emissive, brightness, 0.0),
        };
        (plane, read, none)
    }

    /// The picture at `len` texels from column `x` of row `y` on, or nothing without a picture.
    pub(crate) fn lane(&self, view: &MaskView, x: usize, y: usize, len: usize) -> Option<Lane> {
        let maps = self.maps.as_deref()?;
        let (plane, read, none) = self.plane(maps);
        let mut out = [none; SPAN];
        if !plane.is_empty() {
            let n = len.min(SPAN);
            let tiling = self.tiling.max(0.05);
            let (sin, cos) = if self.rotation_rad == 0.0 { (0.0, 1.0) } else { self.rotation_rad.sin_cos() };
            if self.projection == ProjectionMode::Uv && self.tile_edge_blend <= 1e-4 {
                let tw = (view.size.0 / view.udims.0.max(1)).max(1) as usize;
                let th = (view.size.1 / view.udims.1.max(1)).max(1) as usize;
                let ty = if th.is_power_of_two() { y & (th - 1) } else { y % th };
                let v_base = (ty as f32 + 0.5) * (1.0 / th as f32) - 0.5;
                let inv_tw = 1.0 / tw as f32;
                let (ox, oy) = (0.5 + self.offset[0], 0.5 + self.offset[1]);
                let mut u_lane = [0.0f32; SPAN];
                let mut v_lane = [0.0f32; SPAN];
                if tw.is_power_of_two() {
                    let mask = tw - 1;
                    for s in 0..n {
                        let tx = (x + s) & mask;
                        let cu = (tx as f32 + 0.5) * inv_tw - 0.5;
                        u_lane[s] = (cu * cos - v_base * sin) * tiling + ox;
                        v_lane[s] = (cu * sin + v_base * cos) * tiling + oy;
                    }
                } else {
                    for s in 0..n {
                        let tx = (x + s) % tw;
                        let cu = (tx as f32 + 0.5) * inv_tw - 0.5;
                        u_lane[s] = (cu * cos - v_base * sin) * tiling + ox;
                        v_lane[s] = (cu * sin + v_base * cos) * tiling + oy;
                    }
                }
                maps.sample_gray_lanes(plane, read, &u_lane, &v_lane, n, &mut out);
            } else {
                let place = Placement {
                    projection: self.projection,
                    tiling,
                    rotation: (sin, cos),
                    offset: self.offset,
                    hardness: self.triplanar_hardness.clamp(0.5, 16.0),
                    edge_blend: self.tile_edge_blend,
                    ..Placement::over(view.mesh_maps, view.size, view.udims)
                };
                let at = |u: f32, v: f32| {
                    let [[value, ..]] = sample_seamless(u, v, self.tile_edge_blend, |u, v| [[maps.sample_gray(plane, read, u, v), 0.0, 0.0, 0.0]]);
                    value
                };
                for (s, value) in out[..n].iter_mut().enumerate() {
                    *value = place.sample(x + s, y, |u, v| [at(u, v)])[0];
                }
            }
        }
        if self.invert {
            out.iter_mut().for_each(|value| *value = 1.0 - *value);
        }
        Some(out)
    }
}

/// The maps in `layers`, in fills or in masks, that are the same as `wanted`.
pub(crate) fn find_maps(layers: &[MaterialLayer], wanted: &PackedPbrMaps) -> Option<Arc<PackedPbrMaps>> {
    layers.iter().find_map(|layer| {
        let masks = || {
            layer.mask.effects.iter().find_map(|effect| match &effect.op {
                MaskEffectOp::Picture(MaskPicture { maps: Some(maps), .. }) if **maps == *wanted => Some(maps.clone()),
                _ => None,
            })
        };
        let own = match &layer.kind {
            MaterialLayerKind::Fill { maps: Some(maps), .. } => maps.same_packed(wanted).cloned(),
            MaterialLayerKind::Group { children, .. } => find_maps(children, wanted),
            _ => None,
        };
        own.or_else(masks)
    })
}

impl MaterialLayerStack {
    /// Gives a picture among the mask effects of a layer its texels, shared with every fill and mask that has the same ones.
    pub fn set_mask_maps(&mut self, layer_id: u32, effect: usize, maps: PackedPbrMaps) -> bool {
        let maps = find_maps(&self.layers, &maps).unwrap_or_else(|| Arc::new(maps));
        let effects = find_layer_mut(&mut self.layers, layer_id).map(|layer| &mut layer.mask.effects);
        let Some(MaskEffectOp::Picture(picture)) = effects.and_then(|effects| effects.get_mut(effect)).map(|effect| &mut effect.op) else {
            return false;
        };
        picture.maps = Some(maps);
        // Marks the layer and the texture as changed.
        self.edit_layer_mask(layer_id, |_| {})
    }

    /// Gives a picture in a mask the maps that show the same on new UVs without tiling, offset or rotation.
    pub(crate) fn lay_out_mask_maps(&mut self, layer_id: u32, effect: usize, maps: PackedPbrMaps) {
        let layer = find_layer_mut(&mut self.layers, layer_id);
        if let Some(MaskEffectOp::Picture(picture)) = layer.and_then(|layer| layer.mask.effects.get_mut(effect)).map(|effect| &mut effect.op) {
            (picture.tiling, picture.offset, picture.rotation_rad, picture.tile_edge_blend) = (1.0, [0.0; 2], 0.0, 0.0);
            self.set_mask_maps(layer_id, effect, maps);
        }
    }

    /// The longer edge of a mask effect's picture, and the edge that gives every texel of the texture set its own detail at
    /// the picture's tiling. Nothing for any other effect.
    pub fn mask_map_detail(&mut self, layer_id: u32, effect: usize) -> Option<(u32, u32)> {
        let tile = (self.width / self.udim_cols.max(1)).max(self.height / self.udim_rows.max(1));
        let layer = find_layer_mut(&mut self.layers, layer_id)?;
        let MaskEffectOp::Picture(picture) = &layer.mask.effects.get(effect)?.op else { return None };
        let edge = picture.maps.as_ref().map_or(0, |maps| maps.width.max(maps.height));
        let wanted = (tile as f32 / picture.tiling.max(0.05)).ceil() as u32;
        Some((edge, wanted.max(1).next_power_of_two()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_graph::{LayerBlendMode, MeshMapKind, Tex2D};
    use crate::material_layers::MaskStack;
    use std::collections::HashMap;

    const SIZE: u32 = 128;

    /// A picture of 8×8 texels whose channels all differ, brightest at the right.
    fn material() -> PackedPbrMaps {
        let base: Vec<i32> = (0..64).map(|i| ((i % 8 * 32) << 16 | 0x4000 | 0x20 | 0xC0 << 24) as u32 as i32).collect();
        let aorm: Vec<i32> = (0..64).map(|i| (0x30u32 << 24 | 0x60 << 16 | 0x90 << 8 | (i / 8 * 32)) as i32).collect();
        PackedPbrMaps::new(8, 8, &base, Some(&aorm), None).unwrap()
    }

    fn picture(channel: PictureChannel) -> MaskPicture {
        MaskPicture {
            maps: Some(Arc::new(material())),
            name: "Leaves".into(),
            material: false,
            channel,
            projection: ProjectionMode::Uv,
            tiling: 1.0,
            offset: [0.0; 2],
            rotation_rad: 0.0,
            triplanar_hardness: 4.0,
            tile_edge_blend: 0.0,
            invert: false,
        }
    }

    fn mask(picture: MaskPicture, maps: &HashMap<MeshMapKind, crate::baked_map::BakedMap>) -> Vec<f32> {
        let mut mask = MaskStack { enabled: true, ..Default::default() };
        mask.push_effect(MaskEffectOp::Picture(picture), LayerBlendMode::Normal, 1.0);
        mask.evaluate(SIZE, SIZE, maps, &HashMap::new()).data.iter().map(|px| px[0]).collect()
    }

    fn at(mask: &[f32], x: u32, y: u32) -> f32 {
        mask[(y * SIZE + x) as usize]
    }

    #[test]
    fn a_mask_reads_the_chosen_channel_of_a_picture() {
        let none = HashMap::new();
        // The middle of the sixth texel of the third row.
        let (x, y) = (5 * 16 + 8, 2 * 16 + 8);
        for (channel, expected) in [
            (PictureChannel::Red, 160.0),
            (PictureChannel::Green, 64.0),
            (PictureChannel::Blue, 32.0),
            (PictureChannel::Alpha, 192.0),
            (PictureChannel::Height, 48.0),
            (PictureChannel::Ao, 96.0),
            (PictureChannel::Roughness, 144.0),
            (PictureChannel::Metallic, 64.0),
            (PictureChannel::Glow, 0.0),
            (PictureChannel::Brightness, 160.0 * 0.2126 + 64.0 * 0.7152 + 32.0 * 0.0722),
        ] {
            let read = at(&mask(picture(channel), &none), x, y) * 255.0;
            assert!((read - expected).abs() < 6.0, "{channel:?} {read}");
            let inverted = at(&mask(MaskPicture { invert: true, ..picture(channel) }, &none), x, y) * 255.0;
            assert!((read + inverted - 255.0).abs() < 0.01);
        }
        let missing = mask(MaskPicture { maps: None, ..picture(PictureChannel::Red) }, &none);
        assert!(missing.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn a_picture_is_placed_like_the_maps_of_a_fill() {
        let mut stack = MaterialLayerStack::new_udim(SIZE, SIZE, 2, 1);
        let mut position = Tex2D::new(2 * SIZE, SIZE, [0.0; 4]);
        for (i, px) in position.data.iter_mut().enumerate() {
            *px = [(i % 256) as f32 / 255.0, (i / 256) as f32 / 127.0, (i % 97) as f32 / 96.0, f32::from(u8::from(i % 13 != 0))];
        }
        stack.set_mesh_maps([(MeshMapKind::Position, position.clone()), (MeshMapKind::WorldNormal, position)].into_iter().collect());
        let fill = stack.add_fill_layer("Fill", [0.0; 4], 0.0, 0.0, 0.0);
        assert!(stack.set_fill_packed_maps(fill, material()));
        let masked = stack.add_fill_layer("Masked", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0, 0.0);
        for projection in [ProjectionMode::Uv, ProjectionMode::Triplanar, ProjectionMode::Planar, ProjectionMode::Cylindrical, ProjectionMode::Spherical] {
            for edge_blend in [0.0, 0.3] {
                assert!(stack.set_layer_uv_transform(fill, projection, 2.5, 0.1, 0.3, 0.4, 5.0, edge_blend));
                let picture = MaskPicture {
                    projection,
                    tiling: 2.5,
                    offset: [0.1, 0.3],
                    rotation_rad: 0.4,
                    triplanar_hardness: 5.0,
                    tile_edge_blend: edge_blend,
                    ..picture(PictureChannel::Metallic)
                };
                stack.edit_layer_mask(masked, |mask| {
                    *mask = MaskStack::default();
                    mask.push_effect(MaskEffectOp::Picture(picture), LayerBlendMode::Normal, 1.0);
                });
                stack.evaluate_full();
                // The fill's metal is the picture's lowest byte. The masked layer above hides it where the mask reads the same byte.
                stack.set_layer_props(masked, false, 1.0, LayerBlendMode::Normal, crate::PbrChannelMask::ALL);
                stack.evaluate_dirty();
                let metal: Vec<f32> = stack.composite.metallic.data.iter().map(|px| px[0]).collect();
                stack.set_layer_props(masked, true, 1.0, LayerBlendMode::Normal, crate::PbrChannelMask::ALL);
                stack.evaluate_dirty();
                for (i, (below, left)) in metal.iter().zip(&stack.composite.metallic.data).enumerate() {
                    assert!((below * (1.0 - below) - left[0]).abs() < 1e-3, "{projection:?} {edge_blend} at {i}: {below} {}", left[0]);
                }
            }
        }
    }

    #[test]
    fn a_picture_is_shared_saved_and_undone_with_its_layer() {
        let mut stack = MaterialLayerStack::new(64, 64);
        let fill = stack.add_fill_layer("Fill", [0.5; 4], 0.0, 0.5, 0.5);
        assert!(stack.set_fill_packed_maps(fill, material()));
        stack.evaluate_full();
        let before = stack.memory().layers;
        let position = stack.history_position();
        stack.begin_edit();
        let empty = MaskPicture { maps: None, material: true, ..picture(PictureChannel::Red) };
        stack.edit_layer_mask(fill, |mask| mask.push_effect(MaskEffectOp::Picture(empty), LayerBlendMode::Normal, 1.0));
        assert_eq!(stack.mask_map_detail(fill, 0), Some((0, 64)));
        assert!(stack.set_mask_maps(fill, 0, material()) && !stack.set_mask_maps(fill, 1, material()));
        assert!(stack.end_edit(false));
        assert_eq!(stack.memory().layers, before, "The same picture takes no more memory");
        assert_eq!(stack.mask_map_detail(fill, 0), Some((8, 64)));

        stack.evaluate_dirty();
        let shown = stack.composite.to_pbr().base_color.data;
        let mut reopened = MaterialLayerStack::from_archive(&stack.to_archive()).unwrap();
        reopened.evaluate_full();
        assert!(reopened.composite.to_pbr().base_color.data == shown);
        assert!(stack.seek_history(position) && stack.get_layer_mut(fill).unwrap().mask.effects.is_empty());
        assert!(stack.seek_history(position + 1));
        stack.evaluate_dirty();
        assert!(stack.composite.to_pbr().base_color.data == shown);

        // Another picture takes memory of its own.
        let other = PackedPbrMaps::new(16, 16, &[7; 256], None, None).unwrap();
        assert!(stack.set_mask_maps(fill, 0, other));
        assert_eq!(stack.memory().layers, before + 1024);
    }
}
