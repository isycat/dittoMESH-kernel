//! Editable descriptions of a layer's mask effects, and the generators that read more than one baked map.

use crate::material_graph::{LayerBlendMode, MeshMapKind, SlopeBlurMode, Tex2D};
use crate::mask_pictures::{MaskPicture, PictureChannel};
use crate::material_layers::{AnchorChannel, LayerFilter, MaskEffect, MaskEffectOp, MaterialLayerStack, ProjectionMode};

/// How far from the edge of a UV island the position map measures, as a share of the texture's width.
pub const UV_EDGE_REACH: f32 = 1.0 / 16.0;

pub const MASK_EFFECT_PARAMS: usize = 8;

/// The kind of a picture, and of a material that an editor finds again by the name in `anchor`. Their texels stay out of the
/// description: they come from the effect that `source` names if it shows the same, or from [`MaterialLayerStack::set_mask_maps`].
pub const MASK_PICTURE: u32 = 19;
pub const MASK_MATERIAL: u32 = 20;

/// The kind of an effect that a description cannot hold. Writing it back keeps the effect that `source` names.
pub const MASK_EFFECT_KEPT: u32 = 255;

/// One mask effect as plain numbers. `params` holds the settings in the order of [`describe`].
#[derive(Debug, Clone, PartialEq)]
pub struct MaskEffectDesc {
    pub kind: u32,
    pub blend: u32,
    pub enabled: bool,
    pub invert: bool,
    pub seed: u32,
    /// The effect's place in the list it was read from.
    pub source: u32,
    pub opacity: f32,
    pub params: [f32; MASK_EFFECT_PARAMS],
    pub anchor: String,
}

fn params<const N: usize>(values: [f32; N]) -> [f32; MASK_EFFECT_PARAMS] {
    let mut out = [0.0; MASK_EFFECT_PARAMS];
    out[..N].copy_from_slice(&values);
    out
}

fn anchor_channel_code(channel: &AnchorChannel) -> Option<f32> {
    Some(match channel {
        AnchorChannel::Mask => 0.0,
        AnchorChannel::BaseColor => 1.0,
        AnchorChannel::Height => 2.0,
        AnchorChannel::Roughness => 3.0,
        AnchorChannel::Metallic => 4.0,
        AnchorChannel::Custom(_) => return None,
    })
}

/// Kind, inversion, seed, settings and anchor name of `op`, or `None` when they do not fit a description.
#[allow(clippy::type_complexity)]
fn describe(op: &MaskEffectOp) -> Option<(u32, bool, u32, [f32; MASK_EFFECT_PARAMS], &str)> {
    use MaskEffectOp as Op;
    let plain = |kind, values| Some((kind, false, 0, values, ""));
    match op {
        Op::CurvatureGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            Some((0, *invert, *seed, params([*balance, *contrast, *grunge_amount, *grunge_scale]), ""))
        }
        Op::AoGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            Some((1, *invert, *seed, params([*balance, *contrast, *grunge_amount, *grunge_scale]), ""))
        }
        Op::WorldNormalGenerator { direction: [x, y, z], balance, contrast } => {
            plain(2, params([*balance, *contrast, *x, *y, *z]))
        }
        Op::PositionGenerator { axis, min_val, max_val, invert } => {
            Some((3, *invert, 0, params([f32::from(*axis), *min_val, *max_val]), ""))
        }
        Op::TriplanarNoise { scale, octaves, balance, contrast, seed } => {
            Some((4, false, *seed, params([*balance, *contrast, *scale, *octaves as f32]), ""))
        }
        Op::AnchorRef { anchor_name, channel, levels_lo, levels_hi, invert } => {
            let code = anchor_channel_code(channel)?;
            Some((5, *invert, 0, params([*levels_lo, *levels_hi, code]), anchor_name))
        }
        Op::IdColorSelect { target_color: [r, g, b], tolerance } => plain(6, params([*r, *g, *b, *tolerance])),
        // Larger face group numbers would lose digits as floats.
        Op::FaceGroupSelect { group_id, feather_px } if group_id.unsigned_abs() < 1 << 24 => {
            plain(7, params([*group_id as f32, *feather_px]))
        }
        Op::FaceGroupSelect { .. } => None,
        Op::Filter(LayerFilter::Levels { in_low, in_mid, in_high, out_low, out_high }) => {
            plain(8, params([*in_low, *in_mid, *in_high, *out_low, *out_high]))
        }
        Op::Filter(LayerFilter::HistogramScan { position, contrast }) => plain(9, params([*position, *contrast])),
        Op::Filter(LayerFilter::Blur { radius }) => plain(10, params([*radius])),
        Op::Filter(LayerFilter::SlopeBlur { intensity, samples, mode, noise_scale, seed }) => Some((
            11,
            false,
            *seed,
            params([*intensity, *samples as f32, *mode as u32 as f32, *noise_scale as f32]),
            "",
        )),
        Op::Filter(LayerFilter::Invert) => plain(12, params([])),
        Op::Filter(LayerFilter::Sharpen { intensity }) => plain(13, params([*intensity])),
        Op::Filter(LayerFilter::Hsl { .. } | LayerFilter::PerceptiveHsl { .. } | LayerFilter::GradientMap { .. }) => None,
        Op::ThicknessGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            Some((14, *invert, *seed, params([*balance, *contrast, *grunge_amount, *grunge_scale]), ""))
        }
        Op::RunoffGenerator { balance, contrast, scale, length, crevices, seed } => {
            Some((15, false, *seed, params([*balance, *contrast, *scale, *length, *crevices]), ""))
        }
        Op::GradientGenerator { direction: [x, y, z], start, end, invert } => {
            Some((16, *invert, 0, params([*start, *end, *x, *y, *z]), ""))
        }
        Op::DistanceGenerator { center: [x, y, z], radius, softness, invert } => {
            Some((17, *invert, 0, params([*radius, *softness, *x, *y, *z]), ""))
        }
        Op::UvEdgeGenerator { width, softness, invert, grunge_amount, grunge_scale, seed } => {
            Some((18, *invert, *seed, params([*width, *softness, *grunge_amount, *grunge_scale]), ""))
        }
        Op::Picture(picture) => {
            let MaskPicture { channel, projection, tiling, offset: [u, v], rotation_rad, triplanar_hardness, tile_edge_blend, .. } = *picture;
            let placed = [channel as u32 as f32, projection as u32 as f32, tiling, u, v, rotation_rad, triplanar_hardness, tile_edge_blend];
            Some((if picture.material { MASK_MATERIAL } else { MASK_PICTURE }, picture.invert, 0, placed, &picture.name))
        }
    }
}

impl MaskEffectDesc {
    pub fn of(effect: &MaskEffect, source: usize) -> Self {
        let (kind, invert, seed, params, anchor) =
            describe(&effect.op).unwrap_or((MASK_EFFECT_KEPT, false, 0, [0.0; MASK_EFFECT_PARAMS], ""));
        Self {
            kind,
            blend: effect.blend as u32,
            enabled: effect.enabled,
            invert,
            seed,
            source: source as u32,
            opacity: effect.opacity,
            params,
            anchor: anchor.to_owned(),
        }
    }

    /// `None` for an unknown kind, a value that is not finite, or a kept effect that is not in `before`.
    fn op(&self, before: &[MaskEffect]) -> Option<MaskEffectOp> {
        use MaskEffectOp as Op;
        if !self.params.iter().all(|value| value.is_finite()) {
            return None;
        }
        let [a, b, c, d, e, ..] = self.params;
        let (invert, seed) = (self.invert, self.seed);
        let share = |value: f32| value.clamp(0.0, 1.0);
        let contrast = |value: f32| value.clamp(0.01, 0.99);
        let scale = |value: f32| value.clamp(0.1, 256.0);
        let direction = || if [c, d, e] == [0.0; 3] { [0.0, 1.0, 0.0] } else { [c, d, e] };
        Some(match self.kind {
            0 => Op::CurvatureGenerator {
                balance: share(a),
                contrast: contrast(b),
                invert,
                grunge_amount: share(c),
                grunge_scale: scale(d),
                seed,
            },
            1 => Op::AoGenerator {
                balance: share(a),
                contrast: contrast(b),
                invert,
                grunge_amount: share(c),
                grunge_scale: scale(d),
                seed,
            },
            2 => Op::WorldNormalGenerator { direction: direction(), balance: share(a), contrast: contrast(b) },
            3 => Op::PositionGenerator { axis: a.clamp(0.0, 2.0) as u8, min_val: share(b), max_val: share(c), invert },
            4 => Op::TriplanarNoise {
                scale: scale(c),
                octaves: d.clamp(1.0, 8.0) as u32,
                balance: share(a),
                contrast: contrast(b),
                seed,
            },
            5 => Op::AnchorRef {
                anchor_name: self.anchor.clone(),
                channel: match c as u32 {
                    1 => AnchorChannel::BaseColor,
                    2 => AnchorChannel::Height,
                    3 => AnchorChannel::Roughness,
                    4 => AnchorChannel::Metallic,
                    _ => AnchorChannel::Mask,
                },
                levels_lo: share(a),
                levels_hi: share(b),
                invert,
            },
            6 => Op::IdColorSelect { target_color: [share(a), share(b), share(c)], tolerance: share(d) },
            7 => Op::FaceGroupSelect { group_id: a as i32, feather_px: b.clamp(0.0, 24.0) },
            8 => Op::Filter(LayerFilter::Levels {
                in_low: share(a),
                in_mid: b.clamp(0.1, 10.0),
                in_high: share(c),
                out_low: share(d),
                out_high: share(e),
            }),
            9 => Op::Filter(LayerFilter::HistogramScan { position: share(a), contrast: share(b) }),
            10 => Op::Filter(LayerFilter::Blur { radius: a.clamp(0.0, 64.0) }),
            11 => Op::Filter(LayerFilter::SlopeBlur {
                intensity: a.clamp(0.0, 64.0),
                samples: b.clamp(1.0, 32.0) as u32,
                mode: match c as u32 {
                    1 => SlopeBlurMode::Min,
                    2 => SlopeBlurMode::Max,
                    _ => SlopeBlurMode::Blur,
                },
                noise_scale: d.clamp(2.0, 256.0) as u32,
                seed,
            }),
            12 => Op::Filter(LayerFilter::Invert),
            13 => Op::Filter(LayerFilter::Sharpen { intensity: a.clamp(0.0, 8.0) }),
            14 => Op::ThicknessGenerator {
                balance: share(a),
                contrast: contrast(b),
                invert,
                grunge_amount: share(c),
                grunge_scale: scale(d),
                seed,
            },
            15 => Op::RunoffGenerator {
                balance: share(a),
                contrast: contrast(b),
                scale: scale(c),
                length: share(d),
                crevices: share(e),
                seed,
            },
            16 => Op::GradientGenerator { direction: direction(), start: share(a), end: share(b), invert },
            17 => Op::DistanceGenerator { center: [c, d, e], radius: a.clamp(0.0, 2.0), softness: share(b), invert },
            18 => Op::UvEdgeGenerator {
                width: a.clamp(0.0, UV_EDGE_REACH),
                softness: share(b),
                invert,
                grunge_amount: share(c),
                grunge_scale: scale(d),
                seed,
            },
            MASK_PICTURE | MASK_MATERIAL => {
                let [channel, projection, tiling, u, v, rotation_rad, triplanar_hardness, tile_edge_blend] = self.params;
                let material = self.kind == MASK_MATERIAL;
                let was = before.get(self.source as usize).and_then(|effect| match &effect.op {
                    Op::Picture(was) if was.material == material && was.name == self.anchor => was.maps.clone(),
                    _ => None,
                });
                Op::Picture(MaskPicture {
                    maps: was,
                    name: self.anchor.clone(),
                    material,
                    channel: PictureChannel::from_u32(channel as u32),
                    projection: ProjectionMode::from_u32(projection as u32),
                    tiling: tiling.clamp(0.05, 256.0),
                    offset: [u, v],
                    rotation_rad,
                    triplanar_hardness: triplanar_hardness.clamp(0.5, 16.0),
                    tile_edge_blend: tile_edge_blend.clamp(0.0, 0.45),
                    invert,
                })
            }
            MASK_EFFECT_KEPT => before.get(self.source as usize)?.op.clone(),
            _ => return None,
        })
    }
}

impl MaterialLayerStack {
    pub fn mask_effects(&mut self, layer: u32) -> Option<Vec<MaskEffectDesc>> {
        let mask = &self.get_layer_mut(layer)?.mask;
        Some(mask.effects.iter().enumerate().map(|(i, effect)| MaskEffectDesc::of(effect, i)).collect())
    }

    /// Replaces a layer's mask effects, and leaves its painted mask alone. Changes nothing when a description is invalid.
    /// A layer without a mask gets one, and a mask that is left with nothing in it is removed.
    pub fn set_mask_effects(&mut self, layer: u32, effects: &[MaskEffectDesc]) -> bool {
        let Some(target) = self.get_layer_mut(layer) else { return false };
        let replaced: Option<Vec<MaskEffect>> = effects
            .iter()
            .map(|desc| {
                Some(MaskEffect {
                    op: desc.op(&target.mask.effects)?,
                    blend: LayerBlendMode::from_u32(desc.blend),
                    opacity: if desc.opacity.is_finite() { desc.opacity.clamp(0.0, 1.0) } else { return None },
                    enabled: desc.enabled,
                })
            })
            .collect();
        let Some(replaced) = replaced else { return false };
        if replaced.is_empty() && target.mask.bitmap.is_none() {
            target.mask = Default::default();
        } else {
            target.mask.enabled = true;
            target.mask.effects = replaced;
        }
        target.forget_mask();
        self.mark_full_dirty();
        true
    }

    /// A baked map resized to `width` by `height`, opaque, or `None` when it has not been baked.
    pub fn baked_map(&self, kind: MeshMapKind, width: u32, height: u32) -> Option<Tex2D> {
        let map = self.mesh_maps.get(&kind)?.to_tex2d();
        if (map.width, map.height) != (width, height) {
            return Some(resized_opaque(&map, width, height));
        }
        let mut out = map;
        let n = out.data.len();
        if n >= 16_384 {
            let dst = out.data.as_mut_ptr() as usize;
            crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                let dp = dst as *mut [f32; 4];
                for i in beg..end {
                    (*dp.add(i))[3] = 1.0;
                }
            });
        } else {
            out.data.iter_mut().for_each(|texel| texel[3] = 1.0);
        }
        Some(out)
    }
}

/// Averages the RGB texels under each new one (or repeats the nearest when growing), writing alpha = 1.0 directly.
fn resized_opaque(map: &Tex2D, width: u32, height: u32) -> Tex2D {
    let w = width as usize;
    let h = height as usize;
    let sw = map.width as usize;
    let total = w * h;
    let mut data = Vec::with_capacity(total);
    // SAFETY: `[f32; 4]` is `Copy`; `parallel_for` below writes every texel `0..total`.
    unsafe { data.set_len(total) };
    let mut out = Tex2D { width, height, data };
    let span = |i: u32, to: u32, from: u32| {
        let start = (u64::from(i) * u64::from(from) / u64::from(to)) as usize;
        let end = (u64::from(i + 1) * u64::from(from) / u64::from(to)) as usize;
        (start, end.max(start + 1))
    };
    let x_spans: Vec<(usize, usize)> = (0..width).map(|x| span(x, width, map.width)).collect();
    let dst_p = out.data.as_mut_ptr() as usize;
    let src = &map.data;
    crate::pool::parallel_for(h, 16, |y0, y1| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for y in y0..y1 {
            let (rs, re) = span(y as u32, height, map.height);
            let row_cnt = re - rs;
            let dst_row = y * w;
            if row_cnt == 1 {
                let src_row = &src[rs * sw..rs * sw + sw];
                for (x, &(cs, ce)) in x_spans.iter().enumerate() {
                    if ce - cs == 1 {
                        let s = src_row[cs];
                        *dst.add(dst_row + x) = [s[0], s[1], s[2], 1.0];
                    } else {
                        let inv = 1.0 / (ce - cs) as f32;
                        let mut sum = [0.0f32; 3];
                        for source in &src_row[cs..ce] {
                            sum[0] += source[0];
                            sum[1] += source[1];
                            sum[2] += source[2];
                        }
                        *dst.add(dst_row + x) = [sum[0] * inv, sum[1] * inv, sum[2] * inv, 1.0];
                    }
                }
            } else {
                for (x, &(cs, ce)) in x_spans.iter().enumerate() {
                    let inv = 1.0 / ((ce - cs) * row_cnt) as f32;
                    let mut sum = [0.0f32; 3];
                    for row in rs..re {
                        for source in &src[row * sw + cs..row * sw + ce] {
                            sum[0] += source[0];
                            sum[1] += source[1];
                            sum[2] += source[2];
                        }
                    }
                    *dst.add(dst_row + x) = [sum[0] * inv, sum[1] * inv, sum[2] * inv, 1.0];
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use crate::material_layers::bake_mesh_maps;
    use crate::scene::Mesh;
    use crate::primitives::{make_cube, make_uv_sphere};

    const SIZE: u32 = 64;

    fn desc(kind: u32, values: &[f32]) -> MaskEffectDesc {
        let mut params = [0.0; MASK_EFFECT_PARAMS];
        params[..values.len()].copy_from_slice(values);
        MaskEffectDesc {
            kind,
            blend: LayerBlendMode::Normal as u32,
            enabled: true,
            invert: false,
            seed: 7,
            source: 0,
            opacity: 1.0,
            params,
            anchor: String::new(),
        }
    }

    fn baked(mesh: &mut Mesh) -> (MaterialLayerStack, u32) {
        let mut stack = MaterialLayerStack::new(SIZE, SIZE);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        stack.set_mesh_maps(bake_mesh_maps(mesh, SIZE, SIZE, 8, 2));
        (stack, layer)
    }

    fn mask(stack: &mut MaterialLayerStack, layer: u32, effect: MaskEffectDesc) -> Vec<f32> {
        assert!(stack.set_mask_effects(layer, &[effect]));
        let maps = stack.mesh_maps.clone();
        let mask = &stack.get_layer_mut(layer).unwrap().mask;
        mask.evaluate(SIZE, SIZE, &maps, &HashMap::new()).data.iter().map(|texel| texel[0]).collect()
    }

    fn every_kind() -> Vec<MaskEffectDesc> {
        let mut all = vec![
            desc(0, &[0.5, 0.6, 0.2, 5.0]),
            desc(1, &[0.5, 0.6, 0.2, 5.0]),
            desc(2, &[0.5, 0.6, 0.0, 1.0, 0.0]),
            desc(3, &[1.0, 0.1, 0.9]),
            desc(4, &[0.5, 0.6, 5.0, 4.0]),
            desc(5, &[0.1, 0.9, 2.0]),
            desc(6, &[0.1, 0.2, 0.3, 0.05]),
            desc(7, &[3.0, 2.0]),
            desc(8, &[0.1, 1.2, 0.9, 0.0, 1.0]),
            desc(9, &[0.5, 0.5]),
            desc(10, &[3.0]),
            desc(11, &[3.0, 8.0, 1.0, 16.0]),
            desc(12, &[]),
            desc(13, &[1.0]),
            desc(14, &[0.5, 0.6, 0.2, 5.0]),
            desc(15, &[0.5, 0.6, 12.0, 0.7, 0.3]),
            desc(16, &[0.2, 0.8, 1.0, 1.0, 0.0]),
            desc(17, &[0.4, 0.5, 0.5, 1.0, 0.5]),
            desc(18, &[0.03, 0.5, 0.3, 9.0]),
            desc(19, &[2.0, 0.0, 3.0, 0.1, 0.2, 0.5, 4.0, 0.2]),
            desc(20, &[5.0, 1.0, 0.5, 0.0, 0.0, 0.0, 8.0, 0.0]),
        ];
        all[5].anchor = "Trim".to_owned();
        all[19].anchor = "leaves.png".to_owned();
        all[20].anchor = "bark".to_owned();
        for (i, effect) in all.iter_mut().enumerate() {
            effect.source = i as u32;
            effect.blend = LayerBlendMode::Multiply as u32;
            effect.opacity = 0.25;
            effect.enabled = i % 2 == 0;
            effect.invert = matches!(effect.kind, 0 | 1 | 3 | 5 | 14 | 16..=20);
            if matches!(effect.kind, 2 | 3 | 5..=10 | 12 | 13 | 16 | 17 | 19 | 20) {
                effect.seed = 0;
            }
        }
        all
    }

    #[test]
    fn every_effect_reads_back_as_it_was_written_and_survives_saving() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        let effects = every_kind();
        assert!(stack.set_mask_effects(layer, &effects));
        assert_eq!(stack.mask_effects(layer).unwrap(), effects);
        let mut reopened = MaterialLayerStack::from_archive(&stack.to_archive()).unwrap();
        assert_eq!(reopened.mask_effects(layer).unwrap(), effects);
    }

    #[test]
    fn effects_that_cannot_be_described_are_kept_when_the_list_changes() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        let custom = MaskEffectOp::AnchorRef {
            anchor_name: "Trim".into(),
            channel: AnchorChannel::Custom("wetness".into()),
            levels_lo: 0.0,
            levels_hi: 1.0,
            invert: false,
        };
        let target = &mut stack.get_layer_mut(layer).unwrap().mask;
        target.push_effect(custom, LayerBlendMode::Normal, 1.0);
        let mut effects = stack.mask_effects(layer).unwrap();
        assert_eq!(effects[0].kind, MASK_EFFECT_KEPT);
        effects.insert(0, desc(4, &[0.5, 0.5, 4.0, 4.0]));
        assert!(stack.set_mask_effects(layer, &effects));
        let kept = &stack.get_layer_mut(layer).unwrap().mask.effects[1].op;
        assert!(matches!(kept, MaskEffectOp::AnchorRef { channel: AnchorChannel::Custom(name), .. } if name == "wetness"));
    }

    #[test]
    fn a_picture_keeps_its_texels_while_its_settings_change() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        let picture = MaskEffectDesc { anchor: "leaves.png".into(), ..desc(MASK_PICTURE, &[0.0, 0.0, 1.0]) };
        assert!(stack.set_mask_effects(layer, &[picture]));
        assert!(stack.set_mask_maps(layer, 0, crate::PackedPbrMaps::new(1, 1, &[-1], None, None).unwrap()));
        let mut has_texels = |effects: &[MaskEffectDesc]| {
            assert!(stack.set_mask_effects(layer, effects));
            let edges = (0..effects.len()).map(|i| stack.mask_map_detail(layer, i).map(|(edge, _)| edge > 0));
            edges.collect::<Vec<_>>()
        };
        let moved = MaskEffectDesc { anchor: "leaves.png".into(), ..desc(MASK_PICTURE, &[1.0, 0.0, 4.0]) };
        assert_eq!(has_texels(&[desc(12, &[]), moved.clone()]), [None, Some(true)]);
        let moved = MaskEffectDesc { source: 1, ..moved };
        let other = MaskEffectDesc { anchor: "bark.png".into(), ..moved.clone() };
        let new = MaskEffectDesc { source: u32::MAX, ..moved.clone() };
        assert_eq!(has_texels(&[moved, other, new]), [Some(true), Some(false), Some(false)]);
    }

    #[test]
    fn invalid_effects_change_nothing() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let layer = stack.add_fill_layer("Fill", [1.0; 4], 0.0, 0.5, 0.5);
        let good = [desc(12, &[])];
        assert!(stack.set_mask_effects(layer, &good));
        assert!(!stack.set_mask_effects(layer, &[desc(12, &[]), desc(99, &[])]));
        assert!(!stack.set_mask_effects(layer, &[desc(10, &[f32::NAN])]));
        assert!(!stack.set_mask_effects(layer, &[MaskEffectDesc { source: 4, ..desc(MASK_EFFECT_KEPT, &[]) }]));
        assert!(!stack.set_mask_effects(layer + 100, &good));
        assert_eq!(stack.mask_effects(layer).unwrap().len(), 1);
        assert!(stack.set_mask_effects(layer, &[]));
        assert!(!stack.get_layer_mut(layer).unwrap().mask.enabled, "an empty mask must not hide the layer");
    }

    #[test]
    fn a_gradient_follows_its_direction_and_an_empty_map_hides_it() {
        let mut sphere = make_uv_sphere(1.0, 32, 16);
        let (mut stack, layer) = baked(&mut sphere);
        let gradient = mask(&mut stack, layer, desc(16, &[0.0, 1.0, 0.0, 1.0, 0.0]));
        let position = &stack.mesh_maps[&MeshMapKind::Position].to_tex2d().data;
        for (value, p) in gradient.iter().zip(position) {
            assert!((value - p[1]).abs() < 1e-4);
        }
        stack.mesh_maps.clear();
        for kind in [14, 15, 16, 17, 18] {
            assert!(mask(&mut stack, layer, desc(kind, &[0.5, 0.5, 4.0, 0.5, 0.5])).iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn distance_is_full_at_its_centre_and_empty_outside() {
        let (mut stack, layer) = baked(&mut make_uv_sphere(1.0, 32, 16));
        let around_top = mask(&mut stack, layer, desc(17, &[0.3, 0.5, 0.5, 1.0, 0.5]));
        let position = &stack.mesh_maps[&MeshMapKind::Position].to_tex2d().data;
        let top: Vec<f32> = around_top.iter().zip(position).filter(|(_, p)| p[1] > 0.99).map(|(v, _)| *v).collect();
        assert!(!top.is_empty() && top.iter().all(|v| *v > 0.9));
        assert!(around_top.iter().zip(position).filter(|(_, p)| p[1] < 0.6).all(|(v, _)| *v == 0.0));
    }

    #[test]
    fn uv_edges_follow_the_islands_after_the_uvs_change() {
        let mut cube = make_cube(2.0);
        cube.uv_smart_project(0.95, 0.1);
        let (mut stack, layer) = baked(&mut cube);
        let edges = |stack: &mut MaterialLayerStack| mask(stack, layer, desc(18, &[0.03, 0.2, 0.0, 1.0]));
        let first = edges(&mut stack);
        let share = first.iter().sum::<f32>() / first.len() as f32;
        assert!((0.05..0.9).contains(&share), "{share}");
        let position = stack.mesh_maps[&MeshMapKind::Position].to_tex2d();
        let inside = position.data.iter().zip(&first).filter(|(p, _)| p[3] >= 1.0);
        assert!(inside.clone().count() > 0 && inside.clone().all(|(_, v)| *v == 0.0));

        crate::menu_ops::uv_randomize_islands(&mut cube, [0.05; 2], 0.4, [0.5, 0.8], 5);
        stack.set_mesh_maps(bake_mesh_maps(&mut cube, SIZE, SIZE, 8, 2));
        assert!(edges(&mut stack) != first);
    }

    #[test]
    fn runoff_stays_off_level_surfaces() {
        let mut cube = make_cube(2.0);
        cube.uv_smart_project(0.95, 0.05);
        let (mut stack, layer) = baked(&mut cube);
        let runoff = mask(&mut stack, layer, desc(15, &[0.6, 0.6, 12.0, 0.8, 0.0]));
        let normal = &stack.mesh_maps[&MeshMapKind::WorldNormal].to_tex2d().data;
        let level = |n: &[f32; 4]| (n[1] * 2.0 - 1.0).abs() > 0.99;
        assert!(runoff.iter().zip(normal).filter(|(_, n)| level(n)).all(|(v, _)| *v < 0.01));
        assert!(runoff.iter().zip(normal).any(|(v, n)| !level(n) && *v > 0.5));
    }

    #[test]
    fn a_baked_map_is_opaque_at_any_size() {
        let (stack, _) = baked(&mut make_uv_sphere(1.0, 32, 16));
        for size in [16, SIZE, 100] {
            let map = stack.baked_map(MeshMapKind::Position, size, size).unwrap();
            assert_eq!((map.width, map.data.len()), (size, (size * size) as usize));
            assert!(map.data.iter().all(|texel| texel[3] == 1.0));
        }
        assert!(MaterialLayerStack::new(8, 8).baked_map(MeshMapKind::Position, 8, 8).is_none());
    }
}
