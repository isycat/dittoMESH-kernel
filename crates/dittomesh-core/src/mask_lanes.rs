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
        let map = self.view.mesh_maps.get(&kind)?;
        let at = self.y * map.width as usize + self.x;
        let mut r = [0.0; SPAN];
        let mut g = [0.0; SPAN];
        let mut b = [0.0; SPAN];
        map.lanes3(at, &mut r[..self.len], &mut g[..self.len], &mut b[..self.len]);
        Some([r, g, b])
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
    let inv = 0.5 / half;
    each(lane, |value| ((value - low) * inv).clamp(0.0, 1.0));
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
            let tol = tolerance.max(1e-3);
            let tol_sq = tol * tol;
            let [r, g, b] = maps.color(MeshMapKind::IdMap).unwrap_or([[0.0; SPAN]; 3]);
            for s in 0..SPAN {
                let dr = r[s] - target_color[0];
                let dg = g[s] - target_color[1];
                let db = b[s] - target_color[2];
                out[s] = if dr * dr + dg * dg + db * db <= tol_sq { 1.0 } else { 0.0 };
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
            let wander_scale = 0.6 / scale;
            for s in 0..SPAN {
                let w = (wander[s] - 0.5) * wander_scale;
                x[s] += w;
                y[s] *= stretch;
                z[s] -= w;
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
            let [px, py, pz] = maps.color(MeshMapKind::Position)?;
            let length = (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]).sqrt().max(1e-6);
            let inv_len = 1.0 / length;
            let dir = [direction[0] * inv_len, direction[1] * inv_len, direction[2] * inv_len];
            // The gradient runs between the two corners of the object's bounds that lie farthest along it.
            let inv_reach = 1.0 / (dir[0].abs() + dir[1].abs() + dir[2].abs());
            let dx = dir[0] * inv_reach;
            let dy = dir[1] * inv_reach;
            let dz = dir[2] * inv_reach;
            let span = end - start;
            if span.abs() < 1e-5 {
                for s in 0..SPAN {
                    let along = (px[s] - 0.5) * dx + (py[s] - 0.5) * dy + (pz[s] - 0.5) * dz + 0.5;
                    out[s] = flip(f32::from(u8::from(along >= start)), invert);
                }
            } else {
                let inv_span = 1.0 / span;
                for s in 0..SPAN {
                    let along = (px[s] - 0.5) * dx + (py[s] - 0.5) * dy + (pz[s] - 0.5) * dz + 0.5;
                    out[s] = flip(((along - start) * inv_span).clamp(0.0, 1.0), invert);
                }
            }
        }
        MaskEffectOp::DistanceGenerator { center, radius, softness, invert } => {
            let [px, py, pz] = maps.color(MeshMapKind::Position)?;
            let inv_fade = 1.0 / (radius * softness).max(1e-4);
            for s in 0..SPAN {
                let dx = px[s] - center[0];
                let dy = py[s] - center[1];
                let dz = pz[s] - center[2];
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();
                out[s] = flip(smooth((radius - distance) * inv_fade), invert);
            }
        }
        MaskEffectOp::UvEdgeGenerator { width, softness, invert, grunge_amount, grunge_scale, seed } => {
            let away = maps.lane(MeshMapKind::Position, 3)?;
            let width = width / UV_EDGE_REACH;
            if grunge_amount <= 1e-4 {
                let inv_fade = 1.0 / (width * softness).max(1e-3);
                for s in 0..SPAN {
                    out[s] = flip(((width - away[s]) * inv_fade).clamp(0.0, 1.0), invert);
                }
            } else {
                let mut reach = [1.0; SPAN];
                maps.roughen(&mut reach, grunge_amount * 2.0, grunge_scale, seed);
                for s in 0..SPAN {
                    let r = width * reach[s];
                    let fade = (r * softness).max(1e-3);
                    out[s] = flip(((r - away[s]) / fade).clamp(0.0, 1.0), invert);
                }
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
    // SAFETY: `rows` below writes every texel in `rect` via `value` before `out` is read.
    let mut out = unsafe { Texture::<1>::new_uninit(rect[2] - rect[0], rect[3] - rect[1]) };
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
        } else {
            run.fill(0.0);
        }
    })
}

fn blend(mask: &mut Lane, top: &Lane, mode: LayerBlendMode, opacity: f32) {
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity <= 1e-6 {
        return;
    }
    match mode {
        LayerBlendMode::Normal | LayerBlendMode::PassThrough => {
            for (value, &t) in mask.iter_mut().zip(top) {
                *value += (t - *value) * opacity;
            }
        }
        LayerBlendMode::Multiply => {
            for (value, &t) in mask.iter_mut().zip(top) {
                *value += (*value * t - *value) * opacity;
            }
        }
        LayerBlendMode::Screen => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + (1.0 - (1.0 - b) * (1.0 - s) - b) * opacity;
            }
        }
        LayerBlendMode::Overlay => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                let blended = if b < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) };
                *value = b + (blended - b) * opacity;
            }
        }
        LayerBlendMode::SoftLight => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                let blended = (1.0 - 2.0 * s) * b * b + 2.0 * s * b;
                *value = b + (blended - b) * opacity;
            }
        }
        LayerBlendMode::HardLight => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                let blended = if s < 0.5 { 2.0 * b * s } else { 1.0 - 2.0 * (1.0 - b) * (1.0 - s) };
                *value = b + (blended - b) * opacity;
            }
        }
        LayerBlendMode::Add => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + ((b + s).min(1.0) - b) * opacity;
            }
        }
        LayerBlendMode::Subtract => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + ((b - s).max(0.0) - b) * opacity;
            }
        }
        LayerBlendMode::Darken => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + (b.min(s) - b) * opacity;
            }
        }
        LayerBlendMode::Lighten => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + (b.max(s) - b) * opacity;
            }
        }
        LayerBlendMode::Difference => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + ((b - s).abs() - b) * opacity;
            }
        }
        LayerBlendMode::Exclusion => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + (b + s - 2.0 * b * s - b) * opacity;
            }
        }
        LayerBlendMode::LinearLight => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                *value = b + ((b + 2.0 * s - 1.0).clamp(0.0, 1.0) - b) * opacity;
            }
        }
        LayerBlendMode::Divide => {
            for (value, &s) in mask.iter_mut().zip(top) {
                let b = *value;
                let blended = (b / if s.abs() > 1e-4 { s } else { 1e-4 }).min(1.0);
                *value = b + (blended - b) * opacity;
            }
        }
        _ => {
            for (value, &t) in mask.iter_mut().zip(top) {
                *value = blend_layer_rgba([*value, *value, *value, 1.0], [t, t, t, 1.0], opacity, mode)[0];
            }
        }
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
                if fx.opacity <= 1e-6 {
                    continue;
                }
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
