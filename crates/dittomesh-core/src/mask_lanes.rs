//! Smart masks, evaluated a run of texels at a time so that the compiler can use wide registers.

use std::collections::HashMap;

use crate::baked_map::BakedMap;
use crate::mask_effects::UV_EDGE_REACH;
use crate::material_graph::{LayerBlendMode, MeshMapKind, Texture, blend_layer_rgba, fbm_3d};
use crate::material_layers::{LayerFilter, MaskEffectOp, MaskStack, normalize3};
use crate::mesh_bake::id_to_color;
use crate::pool::parallel_for;
use crate::rect_tex::Rect;
use crate::tiled_tex::{TexelPlane, tile_columns};

/// The longest run: a row of a tile.
const SPAN: usize = 64;
type Lane = [f32; SPAN];

/// What masks read of the stack they are in.
#[derive(Clone, Copy)]
pub(crate) struct MaskView<'a> {
    pub mesh_maps: &'a HashMap<MeshMapKind, BakedMap>,
    pub size: (u32, u32),
    pub udims: (u32, u32),
}

/// The baked maps at a run of texels.
struct Maps<'a> {
    view: MaskView<'a>,
    x: usize,
    y: usize,
    len: usize,
}

impl Maps<'_> {
    fn lane(&self, kind: MeshMapKind, channel: usize) -> Option<Lane> {
        let mut lane = [0.0; SPAN];
        let map = self.view.mesh_maps.get(&kind)?;
        map.lane(channel, self.y * map.width as usize + self.x, &mut lane[..self.len]);
        Some(lane)
    }

    fn color(&self, kind: MeshMapKind) -> Option<[Lane; 3]> {
        Some([self.lane(kind, 0)?, self.lane(kind, 1)?, self.lane(kind, 2)?])
    }

    fn position(&self) -> [Lane; 3] {
        self.color(MeshMapKind::Position).unwrap_or([[0.0; SPAN]; 3])
    }

    /// Breaks `value` up with noise that follows the surface.
    fn roughen(&self, value: &mut Lane, amount: f32, scale: f32, seed: u32) {
        if amount > 1e-4 {
            let noise = fbm_3d(&self.position(), scale, 4, seed);
            for (value, noise) in value.iter_mut().zip(noise) {
                *value = (*value + (noise - 0.5) * amount).clamp(0.0, 1.0);
            }
        }
    }
}

#[inline]
fn each(lane: &mut Lane, change: impl Fn(f32) -> f32) {
    lane.iter_mut().for_each(|value| *value = change(*value));
}

#[inline]
fn flip(value: f32, invert: bool) -> f32 {
    if invert { 1.0 - value } else { value }
}

#[inline]
fn smooth(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Scales the values so that `balance` of their range is covered, with a slope that narrows as `contrast` grows.
fn scan(lane: &mut Lane, balance: f32, contrast: f32) {
    let half = (1.0 - contrast.clamp(0.01, 0.999)) * 0.5;
    let middle = 1.0 - balance.clamp(0.0, 1.0);
    let low = middle - half;
    let scale = 1.0 / ((middle + half).max(low + 1e-4) - low);
    each(lane, |value| ((value - low) * scale).clamp(0.0, 1.0));
}

/// [`scan`] for the generators that divide by the width of the slope.
fn threshold(lane: &mut Lane, balance: f32, contrast: f32) {
    let half = (1.0 - contrast.clamp(0.01, 0.999)) * 0.5;
    let low = 1.0 - balance.clamp(0.0, 1.0) - half;
    each(lane, |value| ((value - low) / (2.0 * half)).clamp(0.0, 1.0));
}

/// What a generator gives, or nothing where a map that it can't do without is not baked.
fn generate(op: &MaskEffectOp, maps: &Maps) -> Option<Lane> {
    let mut out = [0.0; SPAN];
    match *op {
        MaskEffectOp::CurvatureGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            out = maps.lane(MeshMapKind::Curvature, 0).unwrap_or([0.5; SPAN]);
            each(&mut out, |value| flip(value, invert));
            maps.roughen(&mut out, grunge_amount, grunge_scale, seed);
            scan(&mut out, balance, contrast);
        }
        MaskEffectOp::AoGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            // Dirt gathers in the crevices, where the map is dark.
            out = maps.lane(MeshMapKind::AmbientOcclusion, 0).unwrap_or([1.0; SPAN]);
            each(&mut out, |value| flip(value, !invert));
            maps.roughen(&mut out, grunge_amount, grunge_scale, seed);
            scan(&mut out, balance, contrast);
        }
        MaskEffectOp::WorldNormalGenerator { direction, balance, contrast } => {
            let [dx, dy, dz] = normalize3(direction);
            let [x, y, z] = maps.color(MeshMapKind::WorldNormal).unwrap_or([[0.5; SPAN], [1.0; SPAN], [0.5; SPAN]]);
            for s in 0..SPAN {
                out[s] = ((x[s] * 2.0 - 1.0) * dx + (y[s] * 2.0 - 1.0) * dy + (z[s] * 2.0 - 1.0) * dz) * 0.5 + 0.5;
            }
            scan(&mut out, balance, contrast);
        }
        MaskEffectOp::PositionGenerator { axis, min_val, max_val, invert } => {
            let scale = 1.0 / (max_val - min_val).max(1e-5);
            out = maps.lane(MeshMapKind::Position, (axis as usize).min(2)).unwrap_or([0.5; SPAN]);
            each(&mut out, |value| flip(((value - min_val) * scale).clamp(0.0, 1.0), invert));
        }
        MaskEffectOp::TriplanarNoise { scale, octaves, balance, contrast, seed } => {
            out = fbm_3d(&maps.position(), scale, octaves, seed);
            scan(&mut out, balance, contrast);
        }
        MaskEffectOp::IdColorSelect { target_color, tolerance } => {
            let tolerance = tolerance.max(1e-3);
            let [r, g, b] = maps.color(MeshMapKind::IdMap).unwrap_or([[0.0; SPAN]; 3]);
            for s in 0..SPAN {
                let away = [r[s] - target_color[0], g[s] - target_color[1], b[s] - target_color[2]];
                let distance = (away[0] * away[0] + away[1] * away[1] + away[2] * away[2]).sqrt();
                out[s] = if distance <= tolerance { 1.0 } else { 0.0 };
            }
        }
        MaskEffectOp::FaceGroupSelect { group_id, .. } => {
            let target = id_to_color(group_id as u32);
            let groups = maps.color(MeshMapKind::FaceGroups).or_else(|| maps.color(MeshMapKind::IdMap));
            let [r, g, b] = groups.unwrap_or([[0.0; SPAN]; 3]);
            for s in 0..SPAN {
                let distance = (r[s] - target[0]).abs() + (g[s] - target[1]).abs() + (b[s] - target[2]).abs();
                out[s] = if distance <= 0.03 { 1.0 } else { 0.0 };
            }
        }
        MaskEffectOp::ThicknessGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            out = maps.lane(MeshMapKind::Thickness, 0)?;
            // Half the size of the object is already as thick as a solid part gets.
            each(&mut out, |thickness| flip(1.0 - (thickness * 2.0).min(1.0), invert));
            maps.roughen(&mut out, grunge_amount, grunge_scale, seed);
            threshold(&mut out, balance, contrast);
        }
        MaskEffectOp::RunoffGenerator { balance, contrast, scale, length, crevices, seed } => {
            let [mut x, mut y, mut z] = maps.color(MeshMapKind::Position)?;
            let up = maps.lane(MeshMapKind::WorldNormal, 1)?;
            // Noise that changes this much slower going down than going around runs down the surface.
            let stretch = 0.5 - 0.48 * length;
            let wander = fbm_3d(&[x, y, z], scale * 0.5, 2, seed ^ 0x5bd1);
            for s in 0..SPAN {
                let wander = (wander[s] - 0.5) * 0.6 / scale;
                x[s] += wander;
                y[s] *= stretch;
                z[s] -= wander;
            }
            out = fbm_3d(&[x, y, z], scale, 3, seed);
            let open = maps.lane(MeshMapKind::AmbientOcclusion, 0).unwrap_or([1.0; SPAN]);
            for s in 0..SPAN {
                out[s] *= 1.0 - crevices + crevices * smooth((1.0 - open[s]) * 2.0);
            }
            threshold(&mut out, balance, contrast);
            for s in 0..SPAN {
                let up = up[s] * 2.0 - 1.0;
                out[s] *= smooth((1.0 - up * up) * 1.6);
            }
        }
        MaskEffectOp::GradientGenerator { direction, start, end, invert } => {
            let position = maps.color(MeshMapKind::Position)?;
            let length = direction.map(|d| d * d).iter().sum::<f32>().sqrt().max(1e-6);
            let direction = direction.map(|d| d / length);
            // The gradient runs between the two corners of the object's bounds that lie farthest along it.
            let reach = direction.map(f32::abs).iter().sum::<f32>();
            let span = end - start;
            for s in 0..SPAN {
                let along = (0..3).map(|k| (position[k][s] - 0.5) * direction[k]).sum::<f32>() / reach + 0.5;
                let value = if span.abs() < 1e-5 { f32::from(u8::from(along >= start)) } else { (along - start) / span };
                out[s] = flip(value.clamp(0.0, 1.0), invert);
            }
        }
        MaskEffectOp::DistanceGenerator { center, radius, softness, invert } => {
            let position = maps.color(MeshMapKind::Position)?;
            let fade = (radius * softness).max(1e-4);
            for s in 0..SPAN {
                let distance = (0..3).map(|k| (position[k][s] - center[k]).powi(2)).sum::<f32>().sqrt();
                out[s] = flip(smooth((radius - distance) / fade), invert);
            }
        }
        MaskEffectOp::UvEdgeGenerator { width, softness, invert, grunge_amount, grunge_scale, seed } => {
            let away = maps.lane(MeshMapKind::Position, 3)?;
            let width = width / UV_EDGE_REACH;
            let mut reach = [1.0; SPAN];
            maps.roughen(&mut reach, grunge_amount * 2.0, grunge_scale, seed);
            for s in 0..SPAN {
                let reach = width * reach[s];
                let fade = (reach * softness).max(1e-3);
                out[s] = flip(((reach - away[s]) / fade).clamp(0.0, 1.0), invert);
            }
        }
        MaskEffectOp::Picture(ref picture) => return picture.lane(&maps.view, maps.x, maps.y, maps.len),
        MaskEffectOp::AnchorRef { .. } | MaskEffectOp::Filter(_) => return None,
    }
    Some(out)
}

/// The texture that `value` writes, given the column and row at which each run of texels starts.
fn gray(rect: Rect, value: impl Fn(usize, usize, &mut [f32]) + Sync) -> Texture<1> {
    let [x0, y0, x1, y1] = rect.map(|v| v as usize);
    let width = x1 - x0;
    let mut out = Texture::new(rect[2] - rect[0], rect[3] - rect[1], [0.0]);
    let texels = out.data.as_mut_ptr() as usize;
    let rows = |from: usize, to: usize| {
        for y in y0 + from..y0 + to {
            for (left, right) in tile_columns(x0, x1) {
                // SAFETY: the run lies within `out`, which outlives the loop, and each row is given to one thread.
                let run = unsafe { std::slice::from_raw_parts_mut((texels as *mut f32).add((y - y0) * width + left - x0), right - left) };
                value(left, y, run);
            }
        }
    };
    if width * (y1 - y0) > SPAN * SPAN { parallel_for(y1 - y0, 8, rows) } else { rows(0, y1 - y0) }
    out
}

/// The texels of a generator within `rect`, for maps of the size of the texture.
pub(crate) fn generated(op: &MaskEffectOp, rect: Rect, view: MaskView) -> Texture<1> {
    gray(rect, |x, y, run| {
        let maps = Maps { view, x, y, len: run.len() };
        if let Some(lane) = generate(op, &maps) {
            run.copy_from_slice(&lane[..run.len()]);
        }
    })
}

fn blend(mask: &mut Lane, top: &Lane, mode: LayerBlendMode, opacity: f32) {
    let opacity = opacity.clamp(0.0, 1.0);
    for (value, &top) in mask.iter_mut().zip(top) {
        *value = match mode {
            LayerBlendMode::Normal => *value + (top - *value) * opacity,
            LayerBlendMode::Multiply => *value + (*value * top - *value) * opacity,
            _ => blend_layer_rgba([*value, *value, *value, 1.0], [top, top, top, 1.0], opacity, mode)[0],
        };
    }
}

impl MaskStack {
    /// Whether each texel of the mask is one number that depends on nothing around it, all the way through the effects.
    pub(crate) fn runs_on_lanes(&self) -> bool {
        self.active_effects().all(|fx| {
            let gray = match &fx.op {
                MaskEffectOp::Filter(LayerFilter::Hsl { .. }) | MaskEffectOp::AnchorRef { .. } => false,
                MaskEffectOp::Filter(filter) => filter.runs_on_lanes(),
                _ => fx.op.is_local(),
            };
            gray && !matches!(
                fx.blend,
                LayerBlendMode::NormalCombine
                    | LayerBlendMode::Hue
                    | LayerBlendMode::Saturation
                    | LayerBlendMode::Color
                    | LayerBlendMode::Luminosity
            )
        })
    }

    /// The texels of an enabled mask that [runs on lanes](Self::runs_on_lanes).
    pub(crate) fn evaluate_lanes(&self, rect: Rect, view: MaskView) -> Texture<1> {
        let empty = if self.effects.is_empty() { 1.0 } else { 0.0 };
        gray(rect, |x, y, run| {
            let maps = Maps { view, x, y, len: run.len() };
            let mut mask = [empty; SPAN];
            if let Some(bitmap) = &self.bitmap {
                mask.iter_mut().zip(bitmap.row(y, x, x + run.len())).for_each(|(value, [painted])| *value = *painted);
            }
            for fx in self.active_effects() {
                let top = if let MaskEffectOp::Filter(filter) = &fx.op {
                    let mut filtered = mask;
                    filter.apply_gray_lane(&mut filtered[..run.len()]);
                    filtered
                } else {
                    generate(&fx.op, &maps).unwrap_or([0.0; SPAN])
                };
                blend(&mut mask, &top, fx.blend, fx.opacity);
            }
            if self.invert_final {
                each(&mut mask, |value| 1.0 - value);
            }
            run.copy_from_slice(&mask[..run.len()]);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_graph::Tex2D;

    #[test]
    fn masks_on_lanes_equal_masks_on_textures() {
        let (w, h) = (100, 70);
        let mut ramp = Tex2D::new(w, h, [0.0; 4]);
        for (i, px) in ramp.data.iter_mut().enumerate() {
            let (x, y) = ((i % 100) as f32 / 100.0, (i / 100) as f32 / 70.0);
            *px = [x, y, (x * 5.0 + y).fract(), 1.0];
        }
        let kinds = [MeshMapKind::Position, MeshMapKind::WorldNormal, MeshMapKind::Curvature, MeshMapKind::AmbientOcclusion];
        let baked: HashMap<_, _> = kinds.into_iter().map(|kind| (kind, BakedMap::from(ramp.clone()))).collect();
        let (balance, contrast, invert, grunge_amount, grunge_scale, seed) = (0.45, 0.4, false, 0.5, 9.0, 3);
        for maps in [&baked, &HashMap::new()] {
            for mode in [LayerBlendMode::Normal, LayerBlendMode::Multiply, LayerBlendMode::Screen, LayerBlendMode::Overlay] {
                let mut mask = MaskStack::white(w, h);
                mask.invert_final = mode == LayerBlendMode::Screen;
                for op in [
                    MaskEffectOp::CurvatureGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed },
                    MaskEffectOp::Filter(LayerFilter::Levels { in_low: 0.1, in_mid: 0.6, in_high: 0.9, out_low: 0.0, out_high: 1.0 }),
                    MaskEffectOp::RunoffGenerator { balance, contrast, scale: 6.0, length: 0.7, crevices: 0.5, seed },
                    MaskEffectOp::Filter(LayerFilter::Invert),
                ] {
                    mask.push_effect(op, mode, 0.8);
                    assert!(mask.runs_on_lanes());
                    let rect = [5, 3, 97, 70];
                    let view = MaskView { mesh_maps: maps, size: (w, h), udims: (1, 1) };
                    let textures = mask.apply_effects(rect, view, &HashMap::new()).first_channel();
                    assert!(mask.evaluate_lanes(rect, view).data == textures.data, "{mode:?} {:?}", mask.effects.last());
                }
            }
        }
    }
}
