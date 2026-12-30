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
    fn texel_with(&self, x: usize, y: usize, lut: &[f32; 256]) -> [f32; 3] {
        let at = (y * self.width as usize + x) * self.components as usize;
        if self.srgb {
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

    #[inline(always)]
    fn gray_with(&self, x: usize, y: usize, lut: &[f32; 256]) -> f32 {
        let at = (y * self.width as usize + x) * self.components as usize;
        if self.srgb {
            self.values.at_linear(at, lut)
        } else {
            self.values.at(at)
        }
    }

    /// Reads one contiguous row span `x0..x1` at row `y` into `out` (length `x1 - x0`), hoisting format/sRGB/size dispatch.
    fn read_row_rgb(&self, y: u32, x0: u32, x1: u32, (w, h): (u32, u32), lut: &[f32; 256], out: &mut [[f32; 3]]) {
        let tw = (x1 - x0) as usize;
        if (self.width, self.height) == (w, h) {
            let comps = self.components as usize;
            let row_base = (y as usize * self.width as usize + x0 as usize) * comps;
            match (self.values, self.srgb, comps) {
                (PixelValues::Bits8(vals), false, 1) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = [U8_TO_F32[usize::from(vals[row_base + dx])]; 3];
                    }
                }
                (PixelValues::Bits8(vals), true, 1) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = [lut[usize::from(vals[row_base + dx])]; 3];
                    }
                }
                (PixelValues::Bits8(vals), false, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        let i = row_base + dx * c;
                        *dst = [U8_TO_F32[usize::from(vals[i])], U8_TO_F32[usize::from(vals[i + 1])], U8_TO_F32[usize::from(vals[i + 2])]];
                    }
                }
                (PixelValues::Bits8(vals), true, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        let i = row_base + dx * c;
                        *dst = [lut[usize::from(vals[i])], lut[usize::from(vals[i + 1])], lut[usize::from(vals[i + 2])]];
                    }
                }
                (PixelValues::Bits16(vals), false, 1) => {
                    const INV16: f32 = 1.0 / 65535.0;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = [f32::from(vals[row_base + dx]) * INV16; 3];
                    }
                }
                (PixelValues::Bits16(vals), false, c) => {
                    const INV16: f32 = 1.0 / 65535.0;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        let i = row_base + dx * c;
                        *dst = [f32::from(vals[i]) * INV16, f32::from(vals[i + 1]) * INV16, f32::from(vals[i + 2]) * INV16];
                    }
                }
                (PixelValues::Float(vals), false, 1) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = [vals[row_base + dx]; 3];
                    }
                }
                (PixelValues::Float(vals), false, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        let i = row_base + dx * c;
                        *dst = [vals[i], vals[i + 1], vals[i + 2]];
                    }
                }
                _ => {
                    let y = y as usize;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = self.texel_with(x0 as usize + dx, y, lut);
                    }
                }
            }
            return;
        }
        let y_at = ((y as f32 + 0.5) * (self.height as f32 / h as f32) - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (y0, y1, fy) = (y_at as usize, (y_at as usize + 1).min(self.height as usize - 1), y_at.fract());
        let x_scale = self.width as f32 / w as f32;
        let x_max = (self.width - 1) as f32;
        let x_last = self.width as usize - 1;
        for (dx, dst) in out[..tw].iter_mut().enumerate() {
            let x_at = (((x0 + dx as u32) as f32 + 0.5) * x_scale - 0.5).clamp(0.0, x_max);
            let ix0 = x_at as usize;
            let ix1 = (ix0 + 1).min(x_last);
            let fx = x_at.fract();
            let c00 = self.texel_with(ix0, y0, lut);
            let c10 = self.texel_with(ix1, y0, lut);
            let c01 = self.texel_with(ix0, y1, lut);
            let c11 = self.texel_with(ix1, y1, lut);
            let m0 = [c00[0] + (c10[0] - c00[0]) * fx, c00[1] + (c10[1] - c00[1]) * fx, c00[2] + (c10[2] - c00[2]) * fx];
            let m1 = [c01[0] + (c11[0] - c01[0]) * fx, c01[1] + (c11[1] - c01[1]) * fx, c01[2] + (c11[2] - c01[2]) * fx];
            *dst = [m0[0] + (m1[0] - m0[0]) * fy, m0[1] + (m1[1] - m0[1]) * fy, m0[2] + (m1[2] - m0[2]) * fy];
        }
    }

    /// Reads channel 0 of one contiguous row span `x0..x1` at row `y` into `out` (length `x1 - x0`).
    fn read_row_gray(&self, y: u32, x0: u32, x1: u32, (w, h): (u32, u32), lut: &[f32; 256], out: &mut [f32]) {
        let tw = (x1 - x0) as usize;
        if (self.width, self.height) == (w, h) {
            let comps = self.components as usize;
            let row_base = (y as usize * self.width as usize + x0 as usize) * comps;
            match (self.values, self.srgb, comps) {
                (PixelValues::Bits8(vals), false, 1) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = U8_TO_F32[usize::from(vals[row_base + dx])];
                    }
                }
                (PixelValues::Bits8(vals), true, 1) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = lut[usize::from(vals[row_base + dx])];
                    }
                }
                (PixelValues::Bits8(vals), false, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = U8_TO_F32[usize::from(vals[row_base + dx * c])];
                    }
                }
                (PixelValues::Bits8(vals), true, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = lut[usize::from(vals[row_base + dx * c])];
                    }
                }
                (PixelValues::Bits16(vals), false, 1) => {
                    const INV16: f32 = 1.0 / 65535.0;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = f32::from(vals[row_base + dx]) * INV16;
                    }
                }
                (PixelValues::Bits16(vals), false, c) => {
                    const INV16: f32 = 1.0 / 65535.0;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = f32::from(vals[row_base + dx * c]) * INV16;
                    }
                }
                (PixelValues::Float(vals), false, 1) => {
                    out[..tw].copy_from_slice(&vals[row_base..row_base + tw]);
                }
                (PixelValues::Float(vals), false, c) => {
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = vals[row_base + dx * c];
                    }
                }
                _ => {
                    let y = y as usize;
                    for (dx, dst) in out[..tw].iter_mut().enumerate() {
                        *dst = self.gray_with(x0 as usize + dx, y, lut);
                    }
                }
            }
            return;
        }
        let y_at = ((y as f32 + 0.5) * (self.height as f32 / h as f32) - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (y0, y1, fy) = (y_at as usize, (y_at as usize + 1).min(self.height as usize - 1), y_at.fract());
        let x_scale = self.width as f32 / w as f32;
        let x_max = (self.width - 1) as f32;
        let x_last = self.width as usize - 1;
        for (dx, dst) in out[..tw].iter_mut().enumerate() {
            let x_at = (((x0 + dx as u32) as f32 + 0.5) * x_scale - 0.5).clamp(0.0, x_max);
            let ix0 = x_at as usize;
            let ix1 = (ix0 + 1).min(x_last);
            let fx = x_at.fract();
            let c00 = self.gray_with(ix0, y0, lut);
            let c10 = self.gray_with(ix1, y0, lut);
            let c01 = self.gray_with(ix0, y1, lut);
            let c11 = self.gray_with(ix1, y1, lut);
            let m0 = c00 + (c10 - c00) * fx;
            let m1 = c01 + (c11 - c01) * fx;
            *dst = m0 + (m1 - m0) * fy;
        }
    }
}

fn plane_rows<const N: usize>((w, h): (u32, u32), blank: [f32; N], row_fill: impl Fn(u32, u32, u32, &mut [[f32; N]]) + Sync) -> TiledTex<N> {
    TiledTex::from_tile_buf(w, h, blank, |[x0, y0, x1, _y1], buf| {
        let tw = (x1 - x0) as usize;
        for (dy, row) in buf.chunks_exact_mut(tw).enumerate() {
            row_fill(y0 + dy as u32, x0, x1, row);
        }
    })
}

fn plane_rows_pair<const A: usize, const B: usize>(
    (w, h): (u32, u32),
    blank_a: [f32; A],
    blank_b: [f32; B],
    row_fill: impl Fn(u32, u32, u32, &mut [[f32; A]], &mut [[f32; B]]) + Sync,
) -> (TiledTex<A>, TiledTex<B>) {
    TiledTex::from_tile_pair(w, h, blank_a, blank_b, |[x0, y0, x1, _y1], buf_a, buf_b| {
        let tw = (x1 - x0) as usize;
        for (dy, (row_a, row_b)) in buf_a.chunks_exact_mut(tw).zip(buf_b.chunks_exact_mut(tw)).enumerate() {
            row_fill(y0 + dy as u32, x0, x1, row_a, row_b);
        }
    })
}

#[inline]
fn write_alpha_slot_row(
    y: u32,
    x0: u32,
    x1: u32,
    size: (u32, u32),
    lut: &[f32; 256],
    before: &TiledTex<4>,
    coverage: Option<LayerPixels<'_>>,
    slot: usize,
    dst: &mut [[f32; 4]],
) {
    let tw = (x1 - x0) as usize;
    let prev = before.data.span(y as usize, x0 as usize, x1 as usize);
    if let Some(cov) = coverage {
        let mut cbuf = [0.0f32; 64];
        cov.read_row_gray(y, x0, x1, size, lut, &mut cbuf[..tw]);
        for dx in 0..tw {
            let mut alpha = prev[dx];
            alpha[slot] = cbuf[dx].clamp(0.0, 1.0);
            dst[dx] = alpha;
        }
    } else {
        for dx in 0..tw {
            let mut alpha = prev[dx];
            alpha[slot] = 1.0;
            dst[dx] = alpha;
        }
    }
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
        let lut = srgb_u8_to_linear_lut();
        if matches!(target, LayerPlane::Mask) {
            let shown = plane_rows(size, [0.0], |y, x0, x1, dst| {
                let tw = (x1 - x0) as usize;
                let mut val = [0.0f32; 64];
                pixels.read_row_gray(y, x0, x1, size, lut, &mut val[..tw]);
                if let Some(cov) = coverage {
                    let mut cbuf = [0.0f32; 64];
                    cov.read_row_gray(y, x0, x1, size, lut, &mut cbuf[..tw]);
                    for dx in 0..tw {
                        dst[dx] = [(val[dx] * cbuf[dx]).clamp(0.0, 1.0)];
                    }
                } else {
                    for dx in 0..tw {
                        dst[dx] = [val[dx].clamp(0.0, 1.0)];
                    }
                }
            });
            let mask = MaskStack { enabled: true, invert_final: false, bitmap: Some(std::sync::Arc::new(shown)), effects: Vec::new(), steps: None };
            return self.edit_layer_mask(layer_id, |old| *old = mask);
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return false };
        let channels = std::sync::Arc::make_mut(channels);
        let before_alpha = &**paint_alpha;
        let gray_with_alpha = |blank, slot: usize| {
            plane_rows_pair(size, blank, [0.0; 4], |y, x0, x1, dst, dst_alpha| {
                let tw = (x1 - x0) as usize;
                let mut val = [0.0f32; 64];
                pixels.read_row_gray(y, x0, x1, size, lut, &mut val[..tw]);
                for dx in 0..tw {
                    dst[dx] = [val[dx]];
                }
                write_alpha_slot_row(y, x0, x1, size, lut, before_alpha, coverage, slot, dst_alpha);
            })
        };
        let color = |blank| {
            plane_rows(size, blank, |y, x0, x1, dst| {
                let tw = (x1 - x0) as usize;
                let mut rgb = [[0.0f32; 3]; 64];
                pixels.read_row_rgb(y, x0, x1, size, lut, &mut rgb[..tw]);
                if let Some(cov) = coverage {
                    let mut cbuf = [0.0f32; 64];
                    cov.read_row_gray(y, x0, x1, size, lut, &mut cbuf[..tw]);
                    for dx in 0..tw {
                        let [r, g, b] = rgb[dx];
                        dst[dx] = [r, g, b, cbuf[dx].clamp(0.0, 1.0)];
                    }
                } else {
                    for dx in 0..tw {
                        let [r, g, b] = rgb[dx];
                        dst[dx] = [r, g, b, 1.0];
                    }
                }
            })
        };
        let mut updated_alpha: Option<TiledTex<4>> = None;
        match target {
            LayerPlane::BaseColor => {
                let opacity = &channels.base_color;
                let (base_color, alpha) = plane_rows_pair(size, PaintChannels::BLANK_BASE_COLOR, [0.0; 4], |y, x0, x1, dst, dst_alpha| {
                    let tw = (x1 - x0) as usize;
                    let mut rgb = [[0.0f32; 3]; 64];
                    pixels.read_row_rgb(y, x0, x1, size, lut, &mut rgb[..tw]);
                    let prev = opacity.data.span(y as usize, x0 as usize, x1 as usize);
                    for dx in 0..tw {
                        let [r, g, b] = rgb[dx];
                        dst[dx] = [r, g, b, prev[dx][3]];
                    }
                    write_alpha_slot_row(y, x0, x1, size, lut, before_alpha, coverage, 0, dst_alpha);
                });
                channels.base_color = base_color;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Metallic => {
                let opacity = &channels.metallic;
                let (metallic, alpha) = plane_rows_pair(size, PaintChannels::BLANK_METALLIC, [0.0; 4], |y, x0, x1, dst, dst_alpha| {
                    let tw = (x1 - x0) as usize;
                    let mut val = [0.0f32; 64];
                    pixels.read_row_gray(y, x0, x1, size, lut, &mut val[..tw]);
                    let prev = opacity.data.span(y as usize, x0 as usize, x1 as usize);
                    for dx in 0..tw {
                        dst[dx] = [val[dx], prev[dx][1]];
                    }
                    write_alpha_slot_row(y, x0, x1, size, lut, before_alpha, coverage, 1, dst_alpha);
                });
                channels.metallic = metallic;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Alpha => {
                // The opacity stands beside the base color, and how much of it is painted beside the metallic value.
                let (base, metallic) = (&channels.base_color, &channels.metallic);
                let (opaque, painted) = plane_rows_pair(size, PaintChannels::BLANK_BASE_COLOR, PaintChannels::BLANK_METALLIC, |y, x0, x1, dst_bc, dst_mt| {
                    let tw = (x1 - x0) as usize;
                    let mut val = [0.0f32; 64];
                    pixels.read_row_gray(y, x0, x1, size, lut, &mut val[..tw]);
                    let prev_bc = base.data.span(y as usize, x0 as usize, x1 as usize);
                    for dx in 0..tw {
                        let [r, g, b, _] = prev_bc[dx];
                        dst_bc[dx] = [r, g, b, val[dx]];
                    }
                    let prev_mt = metallic.data.span(y as usize, x0 as usize, x1 as usize);
                    if let Some(cov) = coverage {
                        let mut cbuf = [0.0f32; 64];
                        cov.read_row_gray(y, x0, x1, size, lut, &mut cbuf[..tw]);
                        for dx in 0..tw {
                            dst_mt[dx] = [prev_mt[dx][0], cbuf[dx].clamp(0.0, 1.0)];
                        }
                    } else {
                        for dx in 0..tw {
                            dst_mt[dx] = [prev_mt[dx][0], 1.0];
                        }
                    }
                });
                (channels.base_color, channels.metallic) = (opaque, painted);
            }
            LayerPlane::Roughness => {
                let (roughness, alpha) = gray_with_alpha(PaintChannels::BLANK_GRAY, 2);
                channels.roughness = roughness;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Height => {
                let (height, alpha) = gray_with_alpha(PaintChannels::BLANK_GRAY, 3);
                channels.height = height;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Ao => {
                let (ao, alpha) = gray_with_alpha([1.0], 0);
                channels.ao = ao;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Normal => {
                let (normal, alpha) = plane_rows_pair(size, PbrTextureSet::DEFAULT_NORMAL, [0.0; 4], |y, x0, x1, dst, dst_alpha| {
                    let tw = (x1 - x0) as usize;
                    let mut rgb = [[0.0f32; 3]; 64];
                    pixels.read_row_rgb(y, x0, x1, size, lut, &mut rgb[..tw]);
                    for dx in 0..tw {
                        let [r, g, b] = rgb[dx];
                        dst[dx] = [r, g, b, 1.0];
                    }
                    write_alpha_slot_row(y, x0, x1, size, lut, before_alpha, coverage, 3, dst_alpha);
                });
                channels.normal = normal;
                updated_alpha = Some(alpha);
            }
            LayerPlane::Emissive => channels.emissive = color(PbrTextureSet::DEFAULT_PAINT_EMISSIVE),
            LayerPlane::Custom(name) => {
                let Some(custom) = channels.custom.get_mut(&**name) else { return false };
                *custom = color(custom.blank_value());
            }
            LayerPlane::Mask => return false,
        }
        if let Some(after) = updated_alpha {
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
