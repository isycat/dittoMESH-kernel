//! Filters of a layer, each with the channels that it changes, and their editable descriptions.

use crate::material_graph::{PbrTextureSet, SlopeBlurMode, Tex2D};
use crate::material_layers::{LayerFilter, MaterialLayerStack, PbrChannelMask};
use crate::pool::parallel_for;

/// A filter that runs over some channels of a layer's own maps.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelFilter {
    pub filter: LayerFilter,
    pub channels: PbrChannelMask,
    pub enabled: bool,
}

/// The channels that a filter can change. A filter would bend normals into something that isn't one.
pub(crate) const FILTERED: [PbrChannelMask; 6] = [
    PbrChannelMask::BASE_COLOR,
    PbrChannelMask::METALLIC,
    PbrChannelMask::ROUGHNESS,
    PbrChannelMask::HEIGHT,
    PbrChannelMask::AO,
    PbrChannelMask::EMISSIVE,
];

impl From<LayerFilter> for ChannelFilter {
    fn from(filter: LayerFilter) -> Self {
        Self { filter, channels: PbrChannelMask::BASE_COLOR, enabled: true }
    }
}

impl ChannelFilter {
    pub(crate) fn changes(&self, channel: PbrChannelMask) -> bool {
        self.enabled && self.channels.contains(channel)
    }

    pub(crate) fn is_active(&self) -> bool {
        FILTERED.into_iter().any(|channel| self.changes(channel))
    }

    /// Filters the texels of `channel`.
    pub(crate) fn apply(&self, channel: PbrChannelMask, tex: &Tex2D) -> Tex2D {
        let brightest = |px: &[f32; 4]| px[0].max(px[1]).max(px[2]).max(1.0);
        if channel != PbrChannelMask::EMISSIVE || !self.filter.is_local() || tex.data.iter().all(|px| brightest(px) == 1.0) {
            return self.filter.apply(tex);
        }
        // Filters work on colors up to white, so a brighter glow keeps its strength apart.
        let n = tex.data.len();
        let mut color_data: Vec<[f32; 4]> = Vec::with_capacity(n);
        // SAFETY: `[f32; 4]` is Copy POD and `parallel_for(n, ...)` below writes every index `0..n`.
        unsafe { color_data.set_len(n); }
        let mut colors = Tex2D { width: tex.width, height: tex.height, data: color_data };
        let dst_p = colors.data.as_mut_ptr() as usize;
        parallel_for(n, 4096, |from, to| {
            // SAFETY: disjoint `[from, to)` slices inside `colors.data`.
            let dst = unsafe { std::slice::from_raw_parts_mut((dst_p as *mut [f32; 4]).add(from), to - from) };
            for (d, src) in dst.iter_mut().zip(&tex.data[from..to]) {
                let strength = brightest(src);
                if strength == 1.0 {
                    *d = *src;
                } else {
                    let inv = 1.0 / strength;
                    *d = [src[0] * inv, src[1] * inv, src[2] * inv, src[3]];
                }
            }
        });
        let mut out = self.filter.apply(&colors);
        let out_p = out.data.as_mut_ptr() as usize;
        parallel_for(n, 4096, |from, to| {
            // SAFETY: disjoint `[from, to)` slices inside `out.data`.
            let dst = unsafe { std::slice::from_raw_parts_mut((out_p as *mut [f32; 4]).add(from), to - from) };
            for (px, was) in dst.iter_mut().zip(&tex.data[from..to]) {
                let strength = brightest(was);
                if strength != 1.0 {
                    px[0] *= strength;
                    px[1] *= strength;
                    px[2] *= strength;
                }
            }
        });
        out
    }
}

/// Runs `filters` over the channels of `set` that each of them changes.
pub(crate) fn filter_maps(filters: &[ChannelFilter], set: &mut PbrTextureSet) {
    for filter in filters {
        let PbrTextureSet { base_color, metallic, roughness, height, ao, emissive, .. } = set;
        for (channel, tex) in FILTERED.into_iter().zip([base_color, metallic, roughness, height, ao, emissive]) {
            if filter.changes(channel) && !tex.is_empty() {
                *tex = filter.apply(channel, tex);
            }
        }
    }
}

/// The cube root of a number from 0 on, several at once.
#[inline(always)]
fn cube_root(v: f32) -> f32 {
    let guess = f32::from_bits(v.to_bits() / 3 + 709_921_077);
    (0..3).fold(guess, |y, _| (2.0 * y + v / (y * y)) * (1.0 / 3.0))
}

/// Turns the hue of linear colors by `hue_shift` turns, multiplies how colorful they are and adds to their lightness, all as
/// the eye sees it: in OKLab, where yellow and blue of one lightness look equally bright. A color that no screen can show is
/// brought back towards the gray of its lightness.
pub(crate) fn shift_oklab([r, g, b]: [&mut [f32]; 3], hue_shift: f32, saturation: f32, lightness: f32) {
    let (sin, cos) = (hue_shift * std::f32::consts::TAU).sin_cos();
    let (sin, cos) = (sin * saturation, cos * saturation);
    for ((r, g), b) in r.iter_mut().zip(g).zip(b) {
        let (red, green, blue) = (r.max(0.0), g.max(0.0), b.max(0.0));
        let l = cube_root(0.412_221_46 * red + 0.536_332_55 * green + 0.051_445_995 * blue);
        let m = cube_root(0.211_903_5 * red + 0.680_699_5 * green + 0.107_396_96 * blue);
        let s = cube_root(0.088_302_46 * red + 0.281_718_85 * green + 0.629_978_7 * blue);
        let light = (0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s + lightness).clamp(0.0, 1.0);
        let (from_green, from_blue) = (1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s, 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s);
        let (from_green, from_blue) = (from_green * cos - from_blue * sin, from_green * sin + from_blue * cos);
        let cube = |v: f32| v * v * v;
        let l = cube(light + 0.396_337_78 * from_green + 0.215_803_76 * from_blue);
        let m = cube(light - 0.105_561_346 * from_green - 0.063_854_17 * from_blue);
        let s = cube(light - 0.089_484_18 * from_green - 1.291_485_5 * from_blue);
        let color = [
            4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
            -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
            -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s,
        ];
        let gray = cube(light);
        let most = color[0].max(color[1]).max(color[2]) - gray;
        let least = gray - color[0].min(color[1]).min(color[2]);
        let fits = ((1.0 - gray) / most.max(1e-6)).min(gray / least.max(1e-6)).clamp(0.0, 1.0);
        let [red, green, blue] = color.map(|v| (gray + (v - gray) * fits).clamp(0.0, 1.0));
        (*r, *g, *b) = (red, green, blue);
    }
}

/// [`shift_oklab`] for a whole texture.
pub(crate) fn eval_oklab(src: &Tex2D, hue_shift: f32, saturation: f32, lightness: f32) -> Tex2D {
    const RUN: usize = 64;
    let n = src.data.len();
    let mut out_data: Vec<[f32; 4]> = Vec::with_capacity(n);
    // SAFETY: `[f32; 4]` is Copy POD and `parallel_for(n, ...)` below writes every index `0..n`.
    unsafe { out_data.set_len(n); }
    let mut out = Tex2D { width: src.width, height: src.height, data: out_data };
    let texels = out.data.as_mut_ptr() as usize;
    parallel_for(n, 4096, |from, to| {
        // SAFETY: each range is given to one thread, and `out` outlives the loop.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut((texels as *mut [f32; 4]).add(from), to - from) };
        let src_slice = &src.data[from..to];
        for (src_run, dst_run) in src_slice.chunks(RUN).zip(dst_slice.chunks_mut(RUN)) {
            let mut lanes = [[0.0; RUN]; 3];
            for (s, px) in src_run.iter().enumerate() {
                lanes[0][s] = px[0];
                lanes[1][s] = px[1];
                lanes[2][s] = px[2];
            }
            let len = src_run.len();
            shift_oklab(lanes.each_mut().map(|lane| &mut lane[..len]), hue_shift, saturation, lightness);
            for (s, (dpx, spx)) in dst_run.iter_mut().zip(src_run).enumerate() {
                *dpx = [lanes[0][s], lanes[1][s], lanes[2][s], spx[3]];
            }
        }
    });
    out
}

pub const LAYER_FILTER_PARAMS: usize = 5;

/// The kind of a filter that a description cannot hold. Writing it back keeps the filter that `source` names.
pub const LAYER_FILTER_KEPT: u32 = 255;

/// One filter of a layer as plain numbers. `params` holds the settings in the order of [`describe`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayerFilterDesc {
    pub kind: u32,
    pub channels: PbrChannelMask,
    pub enabled: bool,
    pub seed: u32,
    /// The filter's place in the list it was read from.
    pub source: u32,
    pub params: [f32; LAYER_FILTER_PARAMS],
}

/// Kind, seed and settings, or `None` when they do not fit a description.
fn describe(filter: &LayerFilter) -> Option<(u32, u32, [f32; LAYER_FILTER_PARAMS])> {
    Some(match *filter {
        LayerFilter::Levels { in_low, in_mid, in_high, out_low, out_high } => (0, 0, [in_low, in_mid, in_high, out_low, out_high]),
        LayerFilter::Hsl { hue_shift, saturation, lightness } => (1, 0, [hue_shift, saturation, lightness, 0.0, 0.0]),
        LayerFilter::Blur { radius } => (2, 0, [radius, 0.0, 0.0, 0.0, 0.0]),
        LayerFilter::Sharpen { intensity } => (3, 0, [intensity, 0.0, 0.0, 0.0, 0.0]),
        LayerFilter::Invert => (4, 0, [0.0; LAYER_FILTER_PARAMS]),
        LayerFilter::PerceptiveHsl { hue_shift, saturation, lightness } => (5, 0, [hue_shift, saturation, lightness, 0.0, 0.0]),
        LayerFilter::HistogramScan { position, contrast } => (6, 0, [position, contrast, 0.0, 0.0, 0.0]),
        LayerFilter::SlopeBlur { intensity, samples, mode, noise_scale, seed } => {
            (7, seed, [intensity, samples as f32, mode as u32 as f32, noise_scale as f32, 0.0])
        }
        LayerFilter::GradientMap { .. } => return None,
    })
}

impl LayerFilterDesc {
    fn of(filter: &ChannelFilter, source: usize) -> Self {
        let (kind, seed, params) = describe(&filter.filter).unwrap_or((LAYER_FILTER_KEPT, 0, [0.0; LAYER_FILTER_PARAMS]));
        Self { kind, channels: filter.channels, enabled: filter.enabled, seed, source: source as u32, params }
    }

    /// `None` for an unknown kind, a value that is not finite, or a kept filter that is not in `before`.
    fn filter(&self, before: &[ChannelFilter]) -> Option<ChannelFilter> {
        if !self.params.iter().all(|value| value.is_finite()) {
            return None;
        }
        let [a, b, c, d, e] = self.params;
        let share = |value: f32| value.clamp(0.0, 1.0);
        let (hue_shift, saturation, lightness) = (a.clamp(-1.0, 1.0), b.clamp(0.0, 4.0), c.clamp(-1.0, 1.0));
        let filter = match self.kind {
            0 => LayerFilter::Levels { in_low: share(a), in_mid: b.clamp(0.1, 10.0), in_high: share(c), out_low: share(d), out_high: share(e) },
            1 => LayerFilter::Hsl { hue_shift, saturation, lightness },
            2 => LayerFilter::Blur { radius: a.clamp(0.0, 64.0) },
            3 => LayerFilter::Sharpen { intensity: a.clamp(0.0, 8.0) },
            4 => LayerFilter::Invert,
            5 => LayerFilter::PerceptiveHsl { hue_shift, saturation, lightness },
            6 => LayerFilter::HistogramScan { position: share(a), contrast: share(b) },
            7 => LayerFilter::SlopeBlur {
                intensity: a.clamp(0.0, 64.0),
                samples: b.clamp(1.0, 32.0) as u32,
                mode: match c as u32 {
                    1 => SlopeBlurMode::Min,
                    2 => SlopeBlurMode::Max,
                    _ => SlopeBlurMode::Blur,
                },
                noise_scale: d.clamp(2.0, 256.0) as u32,
                seed: self.seed,
            },
            LAYER_FILTER_KEPT => before.get(self.source as usize)?.filter.clone(),
            _ => return None,
        };
        Some(ChannelFilter { filter, channels: self.channels, enabled: self.enabled })
    }
}

impl MaterialLayerStack {
    pub fn layer_filters(&mut self, layer: u32) -> Option<Vec<LayerFilterDesc>> {
        let filters = &self.get_layer_mut(layer)?.filters;
        Some(filters.iter().enumerate().map(|(i, filter)| LayerFilterDesc::of(filter, i)).collect())
    }

    /// Replaces the filters of a layer. Changes nothing when a description is invalid.
    pub fn set_layer_filters(&mut self, layer: u32, filters: &[LayerFilterDesc]) -> bool {
        let Some(target) = self.get_layer_mut(layer) else { return false };
        let replaced: Option<Vec<ChannelFilter>> = filters.iter().map(|desc| desc.filter(&target.filters)).collect();
        replaced.is_some_and(|replaced| self.edit_layer_filters(layer, |filters| *filters = replaced))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fill_maps::PackedPbrMaps;
    use crate::material_layers::{MaterialLayer, MultiChannelBrush};

    const SIZE: u32 = 64;

    fn desc(kind: u32, params: [f32; LAYER_FILTER_PARAMS]) -> LayerFilterDesc {
        LayerFilterDesc { kind, channels: PbrChannelMask::BASE_COLOR, enabled: true, seed: 0, source: 0, params }
    }

    fn shifted(color: [f32; 3], hue: f32, saturation: f32, lightness: f32) -> [f32; 3] {
        let [mut r, mut g, mut b] = color.map(|v| [v]);
        shift_oklab([&mut r, &mut g, &mut b], hue, saturation, lightness);
        [r[0], g[0], b[0]]
    }

    fn near(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
    }

    #[test]
    fn a_perceptive_shift_keeps_how_bright_a_color_looks() {
        for color in [[0.0; 3], [1.0; 3], [0.8, 0.1, 0.02], [0.0, 0.0, 1.0], [0.3, 0.31, 0.3]] {
            assert!(near(shifted(color, 0.0, 1.0, 0.0), color, 2e-4), "{color:?} {:?}", shifted(color, 0.0, 1.0, 0.0));
            assert!(near(shifted(color, 1.0, 1.0, 0.0), color, 1e-3), "A whole turn is no change");
        }
        // Yellow looks far brighter than blue, which plain HSL ignores.
        let [yellow, blue] = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|color| shifted(color, 0.0, 0.0, 0.0));
        assert!(near(yellow, [yellow[0]; 3], 1e-3) && near(blue, [blue[0]; 3], 1e-3));
        assert!(yellow[0] > 0.85 && blue[0] < 0.12, "{yellow:?} {blue:?}");
        let lighter = shifted([0.2, 0.05, 0.05], 0.0, 1.0, 0.1);
        assert!(lighter[0] > 0.2 && lighter[1] > 0.05);
        for hue in 0..16 {
            let wild = shifted([0.9, 0.05, 0.4], hue as f32 / 16.0, 4.0, 0.2);
            assert!(wild.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }

    fn filtered(paint: bool, filters: &[ChannelFilter]) -> MaterialLayerStack {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = if paint {
            let layer = stack.add_paint_layer("Paint");
            let brush = MultiChannelBrush {
                channels: PbrChannelMask::ALL,
                base_color: [0.6, 0.2, 0.1, 1.0],
                metallic: 0.3,
                roughness: 0.2,
                height: 0.7,
                emissive: [2.0, 0.5, 0.0],
                strength: 1.0,
                ..Default::default()
            };
            stack.paint_2d_dab(layer, 0.5, 0.5, brush, 0.4, false);
            layer
        } else {
            let layer = stack.add_fill_layer("Fill", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
            let maps = PackedPbrMaps::new(1, 1, &[0x00C8_6432], Some(&[0xB280_334Du32 as i32]), Some(&[0x00FF_4000])).unwrap();
            assert!(stack.set_fill_packed_maps(layer, maps));
            layer
        };
        assert!(stack.edit_layer_filters(layer, |own| *own = filters.to_vec()));
        stack.evaluate_full();
        stack
    }

    /// Base color, metallic, roughness, height, AO and glow in the middle of the texture.
    fn middle(stack: &MaterialLayerStack) -> [[f32; 3]; 6] {
        let set = stack.composite.to_pbr();
        let at = (SIZE / 2 * SIZE + SIZE / 2) as usize;
        [&set.base_color, &set.metallic, &set.roughness, &set.height, &set.ao, &set.emissive].map(|tex| {
            let [r, g, b, _] = tex.data[at];
            [r, g, b]
        })
    }

    #[test]
    fn a_filter_changes_its_channels_and_no_other() {
        for paint in [false, true] {
            let plain = middle(&filtered(paint, &[]));
            for (k, channel) in FILTERED.into_iter().enumerate() {
                // Painted occlusion isn't there until something paints it.
                if paint && channel == PbrChannelMask::AO {
                    continue;
                }
                for filter in [LayerFilter::Invert, LayerFilter::Blur { radius: 2.0 }] {
                    let blurs = !filter.is_local();
                    let changed = middle(&filtered(paint, &[ChannelFilter { filter, channels: channel, enabled: true }]));
                    for other in 0..FILTERED.len() {
                        let same = near(plain[other], changed[other], 1e-3);
                        assert_eq!(same, other != k || blurs, "paint {paint}, channel {k}, seen in {other}: {:?} {:?}", plain[other], changed[other]);
                    }
                }
            }
            let off = ChannelFilter { filter: LayerFilter::Invert, channels: PbrChannelMask::ALL, enabled: false };
            assert_eq!(middle(&filtered(paint, &[off])), plain);
        }
    }

    #[test]
    fn a_glow_brighter_than_white_keeps_its_strength() {
        let gray = LayerFilter::PerceptiveHsl { hue_shift: 0.0, saturation: 0.0, lightness: 0.0 };
        let glow = middle(&filtered(true, &[ChannelFilter { filter: gray, channels: PbrChannelMask::EMISSIVE, enabled: true }]))[5];
        assert!(near(glow, [glow[0]; 3], 1e-2) && glow[0] > 0.6, "{glow:?}");
    }

    #[test]
    fn filters_read_back_as_they_were_written_and_survive_saving() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        let mut filters = vec![
            desc(0, [0.1, 1.2, 0.9, 0.0, 1.0]),
            desc(1, [0.25, 0.5, -0.1, 0.0, 0.0]),
            desc(2, [3.0, 0.0, 0.0, 0.0, 0.0]),
            desc(3, [1.0, 0.0, 0.0, 0.0, 0.0]),
            desc(4, [0.0; 5]),
            desc(5, [0.25, 2.0, 0.1, 0.0, 0.0]),
            desc(6, [0.5, 0.5, 0.0, 0.0, 0.0]),
            LayerFilterDesc { seed: 9, ..desc(7, [3.0, 8.0, 1.0, 16.0, 0.0]) },
        ];
        for (i, filter) in filters.iter_mut().enumerate() {
            filter.source = i as u32;
            filter.enabled = i % 3 != 0;
            filter.channels = PbrChannelMask(1 << (i % 4) | 1 << 6);
        }
        assert!(stack.set_layer_filters(layer, &filters));
        assert_eq!(stack.layer_filters(layer).unwrap(), filters);
        let mut reopened = MaterialLayerStack::from_archive(&stack.to_archive()).unwrap();
        assert_eq!(reopened.layer_filters(layer).unwrap(), filters);

        let map = LayerFilter::GradientMap { stops: vec![(0.0, [0.0; 4]), (1.0, [1.0; 4])] };
        assert!(stack.edit_layer_filters(layer, |own| *own = vec![map.clone().into()]));
        let mut kept = stack.layer_filters(layer).unwrap();
        assert_eq!(kept[0].kind, LAYER_FILTER_KEPT);
        kept.insert(0, desc(4, [0.0; 5]));
        assert!(stack.set_layer_filters(layer, &kept));
        assert!(stack.get_layer_mut(layer).unwrap().filters[1].filter == map);
        for bad in [desc(99, [0.0; 5]), desc(1, [f32::NAN; 5]), LayerFilterDesc { source: 7, ..desc(LAYER_FILTER_KEPT, [0.0; 5]) }] {
            assert!(!stack.set_layer_filters(layer, &[bad]));
        }
        assert_eq!(stack.layer_filters(layer).unwrap().len(), 2);
    }

    #[test]
    fn a_filter_of_the_base_color_is_saved_as_before_filters_had_channels() {
        let saved = |edit: fn(&mut MaterialLayer)| {
            let mut stack = MaterialLayerStack::new(16, 16);
            let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
            edit(stack.get_layer_mut(layer).unwrap());
            stack.to_archive()
        };
        let none = saved(|_| {}).len();
        let base = saved(|layer| layer.filters.push(LayerFilter::Invert.into())).len();
        let glow = saved(|layer| {
            layer.filters.push(ChannelFilter { filter: LayerFilter::Invert, channels: PbrChannelMask::EMISSIVE, enabled: true });
        });
        assert_eq!(base, none + 1);
        assert!(glow.len() > base);
    }
}
