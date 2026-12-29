//! Finished pixels for a channel of a `Paint` layer or the mask of any layer, as an imported painting has them.

use super::*;

/// How a picture stores a component. Its numbers have the byte order of the machine.
#[derive(Debug, Clone, Copy)]
pub enum PixelValues<'a> {
    /// 0 to 255 for 0 to 1.
    Bits8(&'a [u8]),
    /// 0 to 65535 for 0 to 1.
    Bits16(&'a [u16]),
    Float(&'a [f32]),
}

const U8_TO_F32: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

fn srgb_u8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| crate::material_graph::srgb_to_linear(U8_TO_F32[i])))
}

impl PixelValues<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Bits8(values) => values.len(),
            Self::Bits16(values) => values.len(),
            Self::Float(values) => values.len(),
        }
    }

    #[inline(always)]
    fn at(&self, i: usize) -> f32 {
        match self {
            Self::Bits8(values) => U8_TO_F32[usize::from(values[i])],
            Self::Bits16(values) => f32::from(values[i]) / 65535.0,
            Self::Float(values) => values[i],
        }
    }

    #[inline(always)]
    fn at_linear(&self, i: usize, lut: &[f32; 256]) -> f32 {
        match self {
            Self::Bits8(values) => lut[usize::from(values[i])],
            Self::Bits16(values) => crate::material_graph::srgb_to_linear(f32::from(values[i]) / 65535.0),
            Self::Float(values) => crate::material_graph::srgb_to_linear(values[i]),
        }
    }
}

/// A picture with the row at v = 0 first.
#[derive(Debug, Clone, Copy)]
pub struct LayerPixels<'a> {
    pub width: u32,
    pub height: u32,
    /// 1 for gray, 3 for a color, 4 for a color with an alpha that is left out.
    pub components: u32,
    pub values: PixelValues<'a>,
    /// Colors are in sRGB instead of linear light.
    pub srgb: bool,
}

impl LayerPixels<'_> {
    fn is_whole(&self) -> bool {
        let wanted = self.width as u64 * self.height as u64 * self.components as u64;
        self.width > 0 && self.height > 0 && matches!(self.components, 1 | 3 | 4) && self.values.len() as u64 == wanted
    }

    #[inline(always)]
    fn texel(&self, x: u32, y: u32) -> [f32; 3] {
        let at = (y as usize * self.width as usize + x as usize) * self.components as usize;
        if self.srgb {
            let lut = srgb_u8_to_linear_lut();
            if self.components == 1 {
                [self.values.at_linear(at, lut); 3]
            } else {
                [
                    self.values.at_linear(at, lut),
                    self.values.at_linear(at + 1, lut),
                    self.values.at_linear(at + 2, lut),
                ]
            }
        } else if self.components == 1 {
            [self.values.at(at); 3]
        } else {
            [self.values.at(at), self.values.at(at + 1), self.values.at(at + 2)]
        }
    }

    /// The color at a texel of a texture of `w` by `h`: the very same one if the picture has that size, else blended from the nearest four.
    #[inline]
    fn sample(&self, x: u32, y: u32, (w, h): (u32, u32)) -> [f32; 3] {
        if (self.width, self.height) == (w, h) {
            return self.texel(x, y);
        }
        let place = |at: u32, size: u32, own: u32| {
            let at = ((at as f32 + 0.5) * (own as f32 / size as f32) - 0.5).clamp(0.0, (own - 1) as f32);
            (at as u32, (at as u32 + 1).min(own - 1), at.fract())
        };
        let (x0, x1, fx) = place(x, w, self.width);
        let (y0, y1, fy) = place(y, h, self.height);
        let c00 = self.texel(x0, y0);
        let c10 = self.texel(x1, y0);
        let c01 = self.texel(x0, y1);
        let c11 = self.texel(x1, y1);
        let m0 = [c00[0] + (c10[0] - c00[0]) * fx, c00[1] + (c10[1] - c00[1]) * fx, c00[2] + (c10[2] - c00[2]) * fx];
        let m1 = [c01[0] + (c11[0] - c01[0]) * fx, c01[1] + (c11[1] - c01[1]) * fx, c01[2] + (c11[2] - c01[2]) * fx];
        [m0[0] + (m1[0] - m0[0]) * fy, m0[1] + (m1[1] - m0[1]) * fy, m0[2] + (m1[2] - m0[2]) * fy]
    }
}

fn plane<const N: usize>((w, h): (u32, u32), blank: [f32; N], texel: impl Fn(u32, u32) -> [f32; N] + Sync) -> TiledTex<N> {
    TiledTex::from_pieces(w, h, blank, |[x0, y0, x1, y1]| Texture {
        width: x1 - x0,
        height: y1 - y0,
        data: (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| texel(x, y)).collect(),
    })
}

impl MaterialLayerStack {
    /// Replaces a channel of a `Paint` layer. `coverage` says how much of each texel is painted, or that all of
    /// it is. Normals share theirs with the height and AO with the base color, so whichever is set last counts for
    /// both. Pictures of another size are resampled to that of the texture set.
    ///
    /// Every kind of layer takes a mask, which starts anew from the picture, without effects. What `coverage` leaves out is hidden.
    pub fn set_layer_pixels(&mut self, layer_id: u32, target: &LayerPlane, pixels: LayerPixels, coverage: Option<LayerPixels>) -> bool {
        if !pixels.is_whole() || coverage.is_some_and(|c| !c.is_whole()) {
            return false;
        }
        let size = (self.width, self.height);
        if matches!(target, LayerPlane::Mask) {
            let covered = |x, y| coverage.map_or(1.0, |c| c.sample(x, y, size)[0]);
            let shown = plane(size, [0.0], |x, y| [(pixels.sample(x, y, size)[0] * covered(x, y)).clamp(0.0, 1.0)]);
            let mask = MaskStack { enabled: true, invert_final: false, bitmap: Some(std::sync::Arc::new(shown)), effects: Vec::new(), steps: None };
            return self.edit_layer_mask(layer_id, |old| *old = mask);
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return false };
        let channels = std::sync::Arc::make_mut(channels);
        let covered = |x, y| coverage.map_or(1.0, |c| c.sample(x, y, size)[0].clamp(0.0, 1.0));
        let gray = |blank| plane(size, blank, |x, y| [pixels.sample(x, y, size)[0]]);
        let color = |blank| {
            plane(size, blank, |x, y| {
                let [r, g, b] = pixels.sample(x, y, size);
                [r, g, b, covered(x, y)]
            })
        };
        match target {
            LayerPlane::BaseColor => {
                let opacity = &channels.base_color;
                channels.base_color = plane(size, PaintChannels::BLANK_BASE_COLOR, |x, y| {
                    let [r, g, b] = pixels.sample(x, y, size);
                    [r, g, b, opacity.data[(y * size.0 + x) as usize][3]]
                });
            }
            LayerPlane::Metallic => {
                let opacity = &channels.metallic;
                channels.metallic = plane(size, PaintChannels::BLANK_METALLIC, |x, y| {
                    [pixels.sample(x, y, size)[0], opacity.data[(y * size.0 + x) as usize][1]]
                });
            }
            LayerPlane::Alpha => {
                // The opacity stands beside the base color, and how much of it is painted beside the metallic value.
                let (base, metallic) = (&channels.base_color, &channels.metallic);
                let opaque = plane(size, PaintChannels::BLANK_BASE_COLOR, |x, y| {
                    let [r, g, b, _] = base.data[(y * size.0 + x) as usize];
                    [r, g, b, pixels.sample(x, y, size)[0]]
                });
                let painted = plane(size, PaintChannels::BLANK_METALLIC, |x, y| [metallic.data[(y * size.0 + x) as usize][0], covered(x, y)]);
                (channels.base_color, channels.metallic) = (opaque, painted);
            }
            LayerPlane::Roughness => channels.roughness = gray(PaintChannels::BLANK_GRAY),
            LayerPlane::Height => channels.height = gray(PaintChannels::BLANK_GRAY),
            LayerPlane::Ao => channels.ao = gray([1.0]),
            LayerPlane::Normal => {
                channels.normal = plane(size, PbrTextureSet::DEFAULT_NORMAL, |x, y| {
                    let [r, g, b] = pixels.sample(x, y, size);
                    [r, g, b, 1.0]
                });
            }
            LayerPlane::Emissive => channels.emissive = color(PbrTextureSet::DEFAULT_PAINT_EMISSIVE),
            LayerPlane::Custom(name) => {
                let Some(custom) = channels.custom.get_mut(&**name) else { return false };
                *custom = color(custom.blank_value());
            }
            LayerPlane::Mask => return false,
        }
        let slot = match target {
            LayerPlane::BaseColor | LayerPlane::Ao => Some(0),
            LayerPlane::Metallic => Some(1),
            LayerPlane::Roughness => Some(2),
            LayerPlane::Height | LayerPlane::Normal => Some(3),
            _ => None,
        };
        if let Some(slot) = slot {
            let before = &**paint_alpha;
            let after = plane(size, [0.0; 4], |x, y| {
                let mut alpha = before.data[(y * size.0 + x) as usize];
                alpha[slot] = covered(x, y);
                alpha
            });
            *paint_alpha = std::sync::Arc::new(after);
        }
        layer.cache_dirty = true;
        self.mark_full_dirty();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u32 = 96;

    fn gray(values: &[u16]) -> LayerPixels<'_> {
        LayerPixels { width: SIZE, height: SIZE, components: 1, values: PixelValues::Bits16(values), srgb: false }
    }

    fn steps(factor: u32) -> Vec<u16> {
        (0..SIZE * SIZE).map(|i| (i * factor % 65536) as u16).collect()
    }

    fn painted() -> (MaterialLayerStack, u32) {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = stack.add_paint_layer("Imported");
        stack.set_layer_props(layer, true, 1.0, LayerBlendMode::Normal, PbrChannelMask::ALL);
        (stack, layer)
    }

    #[test]
    fn every_value_arrives_as_it_was() {
        let (mut stack, layer) = painted();
        let (rough, high) = (steps(7), steps(5));
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Roughness, gray(&rough), None));
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Height, gray(&high), None));
        let base: Vec<u8> = (0..SIZE * SIZE * 3).map(|i| (i * 11 % 256) as u8).collect();
        let picture = LayerPixels { width: SIZE, height: SIZE, components: 3, values: PixelValues::Bits8(&base), srgb: true };
        assert!(stack.set_layer_pixels(layer, &LayerPlane::BaseColor, picture, None));
        stack.evaluate_full();
        for i in 0..(SIZE * SIZE) as usize {
            assert!((stack.composite.roughness.data[i][0] - f32::from(rough[i]) / 65535.0).abs() < 1e-6);
            assert!((stack.composite.height.data[i][0] - f32::from(high[i]) / 65535.0).abs() < 1e-6);
            let wanted = crate::material_graph::srgb_to_linear(f32::from(base[i * 3 + 1]) / 255.0);
            assert!((stack.composite.base_color.data[i][1] - wanted).abs() < 1e-6);
        }
    }

    #[test]
    fn unpainted_texels_show_what_is_below() {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        stack.add_fill_layer("Below", [0.2, 0.3, 0.4, 1.0], 0.0, 0.9, 0.5);
        let layer = stack.add_paint_layer("Imported");
        let half: Vec<u16> = (0..SIZE * SIZE).map(|i| if i % SIZE < SIZE / 2 { u16::MAX } else { 0 }).collect();
        let rough = vec![0u16; (SIZE * SIZE) as usize];
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Roughness, gray(&rough), Some(gray(&half))));
        stack.set_layer_props(layer, true, 1.0, LayerBlendMode::Normal, PbrChannelMask::ROUGHNESS);
        stack.evaluate_full();
        assert_eq!(stack.composite.roughness.data[0][0], 0.0);
        assert!((stack.composite.roughness.data[SIZE as usize - 1][0] - 0.9).abs() < 1e-6);
        assert!((stack.composite.base_color.data[0][0] - 0.2).abs() < 1e-6, "a channel that the layer does not have stays");
    }

    #[test]
    fn channels_are_covered_in_different_places() {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        stack.add_fill_layer("Below", [0.2, 0.3, 0.4, 1.0], 0.0, 0.9, 0.5);
        let layer = stack.add_paint_layer("Imported");
        stack.set_layer_props(layer, true, 1.0, LayerBlendMode::Normal, PbrChannelMask::ALL_SURFACE);
        let (none, all) = (vec![0u16; (SIZE * SIZE) as usize], vec![u16::MAX; (SIZE * SIZE) as usize]);
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Roughness, gray(&none), Some(gray(&all))));
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Metallic, gray(&all), Some(gray(&none))));
        stack.evaluate_full();
        assert_eq!((stack.composite.roughness.data[77][0], stack.composite.metallic.data[77][0]), (0.0, 0.0));
    }

    #[test]
    fn a_picture_of_another_size_is_resampled() {
        let (mut stack, layer) = painted();
        let small = [0.0, 1.0, 0.0, 1.0];
        let picture = LayerPixels { width: 2, height: 2, components: 1, values: PixelValues::Float(&small), srgb: false };
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Roughness, picture, None));
        stack.evaluate_full();
        let row = &stack.composite.roughness.data[..SIZE as usize];
        assert_eq!((row[0][0], row[SIZE as usize - 1][0]), (0.0, 1.0));
        assert!(row.windows(2).all(|pair| pair[0][0] <= pair[1][0]));
    }

    #[test]
    fn an_edit_with_pixels_is_undone_and_redone() {
        let (mut stack, layer) = painted();
        stack.evaluate_full();
        let before = stack.composite.roughness.data[0][0];
        stack.begin_edit();
        assert!(stack.set_layer_pixels(layer, &LayerPlane::Roughness, gray(&vec![0; (SIZE * SIZE) as usize]), None));
        assert!(stack.end_edit(false));
        stack.evaluate_dirty();
        assert_eq!(stack.composite.roughness.data[0][0], 0.0);
        stack.undo();
        stack.evaluate_dirty();
        assert_eq!(stack.composite.roughness.data[0][0], before);
        stack.redo();
        stack.evaluate_dirty();
        assert_eq!(stack.composite.roughness.data[0][0], 0.0);
    }

    #[test]
    fn a_mask_hides_what_its_picture_says() {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        stack.add_fill_layer("Below", [0.2, 0.3, 0.4, 1.0], 0.0, 1.0, 0.5);
        let fill = stack.add_fill_layer("Above", [0.2, 0.3, 0.4, 1.0], 0.0, 0.0, 0.5);
        let shown = steps(5);
        assert!(stack.set_layer_pixels(fill, &LayerPlane::Mask, gray(&shown), None));
        stack.evaluate_full();
        for (i, texel) in stack.composite.roughness.data.iter().enumerate() {
            assert!((texel[0] - (1.0 - f32::from(shown[i]) / 65535.0)).abs() < 1e-5);
        }
        assert!(!stack.set_layer_pixels(fill + 9, &LayerPlane::Mask, gray(&shown), None));
    }

    #[test]
    fn wrong_pictures_and_layers_change_nothing() {
        let (mut stack, layer) = painted();
        let short = [0u16; 5];
        assert!(!stack.set_layer_pixels(layer, &LayerPlane::Roughness, gray(&short), None));
        let whole = steps(1);
        assert!(!stack.set_layer_pixels(layer, &LayerPlane::Custom("Wetness".into()), gray(&whole), None));
        let fill = stack.add_fill_layer("Fill", [0.0; 4], 0.0, 0.0, 0.5);
        assert!(!stack.set_layer_pixels(fill, &LayerPlane::Roughness, gray(&whole), None));
    }

    #[test]
    fn custom_channels_glow_and_opacity_keep_the_coverage() {
        let (mut stack, layer) = painted();
        stack.register_custom_channel("Wetness", [0.0, 0.0, 0.0, 1.0], ColorDepth::default(), ColorSpace::default(), false);
        let (value, coverage) = (vec![u16::MAX; (SIZE * SIZE) as usize], steps(3));
        for target in [LayerPlane::Custom("Wetness".into()), LayerPlane::Emissive, LayerPlane::Alpha] {
            assert!(stack.set_layer_pixels(layer, &target, gray(&value), Some(gray(&coverage))));
        }
        let MaterialLayerKind::Paint { channels, .. } = &stack.get_layer(layer).unwrap().kind else { panic!() };
        let wanted = f32::from(coverage[1234]) / 65535.0;
        for alpha in [channels.custom["Wetness"].data[1234][3], channels.emissive.data[1234][3], channels.metallic.data[1234][1]] {
            assert!((alpha - wanted).abs() < 1e-6);
        }
    }
}
