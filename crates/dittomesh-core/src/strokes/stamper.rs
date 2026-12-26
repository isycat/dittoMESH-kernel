//! Puts stamps into the texture of a mesh, through the UVs of the triangles that they lie on.

use super::path::Stamp;
use super::surface::PaintSurface;
use super::{CULLING_EDGE, StoredValues, StrokeBrush, StrokePicture, TipLaying, TipShape, V3, add, dot, scaled, sub, unit};
use crate::material_layers::tri_uvs_to_atlas_px;
use crate::steady_math::srgb_to_linear;
use crate::tiled_tex::TILE_TEXELS;

const SIDE: usize = 64;
/// Texels right on the edge between two triangles belong to both.
const EDGE: f32 = 1e-3;
const CLEARLY: f32 = 0.1;
/// Everything painted lies this little bit off the middles of the texels, on textures of all sizes.
const READ: [f32; 2] = [0.5 - 0.027, 0.5 + 0.02];
/// How much a wrapped stamp closes in around the surface where that drops away.
const CLOSING_IN: f32 = 0.9;
const MAX_SAMPLES: usize = 8;
const ROUNDING: f32 = 0.01;

/// What a stroke has painted on the texels of one tile.
pub struct TileAmounts {
    pub amounts: Box<[f32; TILE_TEXELS]>,
    /// The colors, if it stamps a picture.
    pub colors: Option<Box<[V3; TILE_TEXELS]>>,
    /// The first and the last row with paint.
    pub rows: (usize, usize),
    last_stamp: Box<[u32; TILE_TEXELS]>,
}

/// Reads a picture between its pixels.
pub struct Sampler<'a> {
    picture: &'a StrokePicture,
    is_gray: bool,
    gain: f32,
    bias: f32,
    /// Linear light for the stored whole numbers of an sRGB picture.
    light: Vec<f32>,
}

impl<'a> Sampler<'a> {
    /// `is_gray` is for planes with a single number.
    pub fn of(picture: &'a StrokePicture, is_gray: bool, gain: f32, bias: f32) -> Self {
        let steps = match (&picture.values, picture.srgb && !is_gray) {
            (StoredValues::Bits8(_), true) => 256,
            (StoredValues::Bits16(_), true) => 65536,
            _ => 0,
        };
        let light = (0..steps).map(|i| srgb_to_linear(i as f32 / (steps - 1) as f32)).collect();
        Self { picture, is_gray, gain, bias, light }
    }

    #[inline]
    fn read(&self, pixel: usize) -> V3 {
        if self.is_gray {
            return [self.picture.gray(pixel); 3];
        }
        let last = self.picture.colors() - 1;
        std::array::from_fn(|k| {
            let at = pixel * self.picture.components as usize + k.min(last);
            match &self.picture.values {
                StoredValues::Bits8(values) if !self.light.is_empty() => self.light[usize::from(values[at])],
                StoredValues::Bits16(values) if !self.light.is_empty() => self.light[usize::from(values[at])],
                StoredValues::Float(values) if self.picture.srgb => srgb_to_linear(values[at]),
                _ => self.picture.value(pixel, k.min(last)),
            }
        })
    }

    /// The color and the opacity at a texel of a texture of `w` by `h`, whose first row is at v = 0: the very same ones if the
    /// picture has that size, else blended from the nearest four.
    pub fn texel(&self, x: u32, y: u32, (w, h): (u32, u32)) -> (V3, f32) {
        let (own_w, own_h) = (self.picture.width, self.picture.height);
        let color = |x: u32, y: u32| {
            let pixel = ((own_h - 1 - y) as usize) * own_w as usize + x as usize;
            (self.read(pixel).map(|c| c * self.gain + self.bias), self.picture.opacity(pixel))
        };
        if (own_w, own_h) == (w, h) {
            return color(x, y);
        }
        let place = |at: u32, size: u32, own: u32| {
            let at = ((at as f32 + 0.5) * own as f32 / size as f32 - 0.5).clamp(0.0, (own - 1) as f32);
            (at as u32, (at as u32 + 1).min(own - 1), at.fract())
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (place(x, w, own_w), place(y, h, own_h));
        let mix = |a: (V3, f32), b: (V3, f32), t: f32| (std::array::from_fn(|k| a.0[k] + (b.0[k] - a.0[k]) * t), a.1 + (b.1 - a.1) * t);
        mix(mix(color(x0, y0), color(x1, y0), fx), mix(color(x0, y1), color(x1, y1), fx), fy)
    }

    /// The color and the opacity. Pixels that can't be seen don't count for the color.
    fn sample(&self, u: f32, v: f32) -> (V3, f32) {
        let (w, h) = (self.picture.width as i64, self.picture.height as i64);
        let (x, y) = (u * w as f32 - 0.5, (1.0 - v) * h as f32 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        let (mut color, mut alpha) = ([0.0f32; 3], 0.0f32);
        for (dx, dy, share) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            if share <= 0.0 {
                continue;
            }
            let pixel = ((top as i64 + dy).rem_euclid(h) * w + (left as i64 + dx).rem_euclid(w)) as usize;
            let weight = share * self.picture.opacity(pixel);
            color = add(color, scaled(self.read(pixel), weight));
            alpha += weight;
        }
        if alpha > 0.0 { (color.map(|c| c / alpha), alpha) } else { (color, alpha) }
    }

    /// What a stamp of the picture shows at a place that counts like those of [`TipShape::at_detail`].
    fn stamp(&self, x: f32, y: f32, detail: f32) -> (V3, f32) {
        let (u, v, wide) = ((x + 1.0) / 2.0, (y + 1.0) / 2.0, detail / 2.0);
        let count = |size: u32| ((wide * size as f32 - ROUNDING).ceil() as usize).clamp(1, MAX_SAMPLES);
        let (columns, rows) = (count(self.picture.width), count(self.picture.height));
        let (color, alpha) = if columns == 1 && rows == 1 {
            self.sample(u, v)
        } else {
            let (mut sum, mut weight) = ([0.0f32; 3], 0.0f32);
            for row in 0..rows {
                for column in 0..columns {
                    let along = |at: usize, of: usize| ((at as f32 + 0.5) / of as f32 - 0.5) * wide;
                    let (color, alpha) = self.sample(u + along(column, columns), v + along(row, rows));
                    sum = add(sum, scaled(color, alpha));
                    weight += alpha;
                }
            }
            (if weight > 0.0 { sum.map(|c| c / weight) } else { [0.0; 3] }, weight / (columns * rows) as f32)
        };
        (color.map(|c| c * self.gain + self.bias), alpha)
    }
}

/// A triangle on the texture, with the way back to the model: one texel to the right or up is one step along `across` or `up`.
struct Unwrapped {
    across: V3,
    up: V3,
    /// Where the texel 0, 0 would be on the plane of the triangle.
    start: V3,
    origin: [f32; 2],
    /// How much the second and the third corner count changes by these amounts with every texel.
    b: [f32; 2],
    c: [f32; 2],
    /// By how much a triangle may miss the middle of a texel that it still touches.
    loose: [f32; 3],
    normal: V3,
    normal_across: V3,
    normal_up: V3,
    corners: [V3; 3],
    /// Texels to look at, with the last ones included.
    low: [i32; 2],
    high: [i32; 2],
}

impl Unwrapped {
    fn of(surface: &PaintSurface, triangle: usize, size: (u32, u32), udims: (u32, u32)) -> Option<Self> {
        let first = triangle * 3;
        let uvs = [surface.uvs[first], surface.uvs[first + 1], surface.uvs[first + 2]];
        let [a, b, c] = tri_uvs_to_atlas_px(uvs, size.0, size.1, udims.0, udims.1);
        let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
        let area = bx * cy - by * cx;
        let flat = surface.flat_normal(triangle);
        if area == 0.0 || !area.is_finite() || flat == [0.0; 3] {
            return None;
        }
        let p = &surface.positions[first..][..3];
        let (along_b, along_c) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let by_area = 1.0 / area;
        let across = scaled(sub(scaled(along_b, cy), scaled(along_c, by)), by_area);
        let up = scaled(sub(scaled(along_c, bx), scaled(along_b, cx)), by_area);
        // The vertices of a damaged file may have no normal.
        let corners = [0, 1, 2].map(|k| surface.normals[first + k]).map(|n| if dot(n, flat) > 0.0 { n } else { flat });
        let (weight_b, weight_c) = ([cy / area, -cx / area], [-by / area, bx / area]);
        let change = |k: usize| add(scaled(sub(corners[1], corners[0]), weight_b[k]), scaled(sub(corners[2], corners[0]), weight_c[k]));
        let half = |w: [f32; 2]| (w[0].abs() + w[1].abs()) * 0.5;
        let (low, high) = (|k: usize| a[k].min(b[k]).min(c[k]), |k: usize| a[k].max(b[k]).max(c[k]));
        Some(Self {
            across,
            up,
            start: sub(sub(p[0], scaled(across, a[0])), scaled(up, a[1])),
            origin: a,
            b: weight_b,
            c: weight_c,
            loose: [half([weight_b[0] + weight_c[0], weight_b[1] + weight_c[1]]), half(weight_b), half(weight_c)],
            normal: corners[0],
            normal_across: change(0),
            normal_up: change(1),
            corners,
            low: [low(0).floor() as i32 - 1, low(1).floor() as i32 - 1],
            high: [high(0).ceil() as i32 + 1, high(1).ceil() as i32 + 1],
        })
    }

    fn weights(&self, x: i32, y: i32) -> [f32; 2] {
        let (dx, dy) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        [dx * self.b[0] + dy * self.b[1], dx * self.c[0] + dy * self.c[1]]
    }

    fn normal_at(&self, x: i32, y: i32) -> V3 {
        let (dx, dy) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        unit(add(add(self.normal, scaled(self.normal_across, dx)), scaled(self.normal_up, dy)))
    }

    /// Whether a brush that stops at the cosine `culling` paints nothing on any of its corners.
    fn is_turned_away(&self, axis: V3, culling: f32) -> bool {
        self.corners.iter().all(|&corner| dot(corner, axis) < culling - CULLING_EDGE - CLEARLY)
    }

    /// Visits the texels of the triangle in a part of the texture, with those that it only touches. `visit` also gets
    /// whether the middle of the texel lies on the triangle.
    fn each_texel(&self, from: [i32; 2], to: [i32; 2], mut visit: impl FnMut(i32, i32, bool)) {
        for y in self.low[1].max(from[1])..=self.high[1].min(to[1]) {
            for x in self.low[0].max(from[0])..=self.high[0].min(to[0]) {
                let [b, c] = self.weights(x, y);
                if b >= -self.loose[1] && c >= -self.loose[2] && b + c <= 1.0 + self.loose[0] {
                    visit(x, y, b >= -EDGE && c >= -EDGE && b + c <= 1.0 + EDGE);
                }
            }
        }
    }
}

/// Where the texels of a triangle are on the tip of a stamp, in half widths from its middle.
struct OnTip {
    start: V3,
    across: V3,
    up: V3,
    detail: f32,
    is_wrapped: bool,
    slack: f32,
}

impl OnTip {
    fn of(at: &Stamp, triangle: &Unwrapped) -> Self {
        let to_tip = |way: V3| scaled([dot(way, at.pose.right), dot(way, at.pose.up), dot(way, at.pose.normal)], 1.0 / at.radius);
        let (across, up) = (to_tip(triangle.across), to_tip(triangle.up));
        let detail = ((across[0] * across[0] + across[1] * across[1] + up[0] * up[0] + up[1] * up[1]) / 2.0).sqrt();
        Self { start: to_tip(sub(triangle.start, at.center)), across, up, detail, is_wrapped: at.laying == TipLaying::Wrapped, slack: at.slack }
    }

    /// The place on the tip, and how much of the tip's strength is left there.
    fn place(&self, x: i32, y: i32) -> (f32, f32, f32) {
        let (cx, cy) = (x as f32 + READ[0], y as f32 + READ[1]);
        let [x, y, z]: V3 = std::array::from_fn(|k| self.start[k] + cx * self.across[k] + cy * self.up[k]);
        let deep = z.abs();
        if !self.is_wrapped {
            return (x, y, (1.0 + self.slack - deep).min(1.0));
        }
        if deep >= 1.0 {
            return (x, y, 0.0);
        }
        let left = 1.0 - CLOSING_IN * deep * deep;
        (x / left, y / left, 1.0)
    }
}

/// How far around its middle a stamp may paint anything on the model.
fn reach_of(at: &Stamp, tip: &TipShape) -> f32 {
    let reach = tip.reach();
    if at.laying == TipLaying::Wrapped {
        return at.radius * reach;
    }
    // It goes as deep as it is wide to one side, and at a slant if it lies along the view.
    let slant = (1.0 - 1.0 / dot(at.pose.normal, at.pose.normal)).max(0.0).sqrt();
    at.radius * (reach * reach + 1.0 + 2.0 * reach * slant).sqrt()
}

/// The texels with their middle on a triangle, one bit each. Another triangle that only touches them has no say there.
pub struct Owned(Vec<u64>);

impl Owned {
    pub fn of(surface: &PaintSurface, slot: Option<u32>, size: (u32, u32), udims: (u32, u32)) -> Self {
        let mut bits = vec![0; (size.0 as usize * size.1 as usize).div_ceil(64)];
        for triangle in surface.triangles_of(slot).filter_map(|t| Unwrapped::of(surface, t, size, udims)) {
            triangle.each_texel([0; 2], [size.0 as i32 - 1, size.1 as i32 - 1], |x, y, holds| {
                if holds {
                    let at = y as usize * size.0 as usize + x as usize;
                    bits[at / 64] |= 1 << (at % 64);
                }
            });
        }
        Self(bits)
    }
}

/// Paints strokes for a texture, each on its own.
pub struct Stamper<'a> {
    pub surface: &'a PaintSurface,
    slot: Option<u32>,
    size: (u32, u32),
    udims: (u32, u32),
    columns: usize,
    owned: &'a Owned,
    tiles: Vec<Option<TileAmounts>>,
    touched: Vec<u32>,
    stamp: u32,
}

impl<'a> Stamper<'a> {
    /// Only triangles with the material `slot` are painted, or all of them without one.
    pub fn new(surface: &'a PaintSurface, owned: &'a Owned, slot: Option<u32>, size: (u32, u32), udims: (u32, u32)) -> Self {
        let columns = (size.0 as usize).div_ceil(SIDE);
        let tiles = (0..columns * (size.1 as usize).div_ceil(SIDE)).map(|_| None).collect();
        Self { surface, slot, size, udims, columns, owned, tiles, touched: Vec::new(), stamp: 0 }
    }

    /// The texel, or none outside of the square. A single texture repeats there.
    fn texel(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let (w, h) = (self.size.0 as i32, self.size.1 as i32);
        if self.udims == (1, 1) {
            return Some((x.rem_euclid(w) as usize, y.rem_euclid(h) as usize));
        }
        ((0..w).contains(&x) && (0..h).contains(&y)).then_some((x as usize, y as usize))
    }

    /// With a `picture`, the stamp shows it as far as it can be seen, and otherwise it has no color of its own. `culling` is the
    /// cosine at which the brush stops.
    pub fn add(&mut self, at: &Stamp, tip: &TipShape, culling: Option<f32>, picture: Option<&Sampler>) {
        if at.radius <= 0.0 {
            return;
        }
        self.stamp += 1;
        if at.laying == TipLaying::Texture {
            return self.add_flat(at, tip, picture);
        }
        let (surface, reach) = (self.surface, reach_of(at, tip));
        surface.each_near(at.center, reach, |t| {
            if self.slot.is_some_and(|slot| surface.slots[t] != slot) {
                return;
            }
            if let Some(triangle) = Unwrapped::of(surface, t, self.size, self.udims) {
                self.add_on(at, reach, tip, culling, picture, &triangle);
            }
        });
    }

    fn add_flat(&mut self, at: &Stamp, tip: &TipShape, picture: Option<&Sampler>) {
        let reach = at.radius * tip.reach();
        // With several UDIM tiles, the stroke is on the first one.
        let (w, h) = ((self.size.0 / self.udims.0) as f32, (self.size.1 / self.udims.1) as f32);
        let detail = 1.0 / (at.radius * w.min(h));
        let tip = tip.at_detail(detail);
        let from_to = |k: usize, size: f32| ((at.center[k] - reach) * size).floor() as i32..=((at.center[k] + reach) * size).ceil() as i32;
        for y in from_to(1, h) {
            for x in from_to(0, w) {
                let away = sub([(x as f32 + READ[0]) / w, (y as f32 + READ[1]) / h, 0.0], at.center);
                let (tip_x, tip_y) = (dot(away, at.pose.right) / at.radius, dot(away, at.pose.up) / at.radius);
                let strength = tip.strength(tip_x, tip_y) * at.strength;
                self.paint(x, y, strength, picture.map(|picture| (picture, tip_x, tip_y, detail)));
            }
        }
    }

    fn add_on(&mut self, at: &Stamp, reach: f32, tip: &TipShape, culling: Option<f32>, picture: Option<&Sampler>, triangle: &Unwrapped) {
        if culling.is_some_and(|culling| triangle.is_turned_away(at.axis, culling)) {
            return;
        }
        // The part of the texture that the ball around the stamp cuts out of the plane of the triangle.
        let (across, up) = (triangle.across, triangle.up);
        let offset = sub(at.center, triangle.start);
        let (aa, ab, bb) = (dot(across, across), dot(across, up), dot(up, up));
        let determinant = aa * bb - ab * ab;
        if determinant.is_nan() || determinant <= 0.0 {
            return;
        }
        let x = (dot(offset, across) * bb - dot(offset, up) * ab) / determinant;
        let y = (dot(offset, up) * aa - dot(offset, across) * ab) / determinant;
        let (half_width, half_height) = (reach * (bb / determinant).sqrt() + 1.0, reach * (aa / determinant).sqrt() + 1.0);
        let on_tip = OnTip::of(at, triangle);
        let tip = tip.at_detail(on_tip.detail);
        let from = [(x - half_width).floor() as i32, (y - half_height).floor() as i32];
        let to = [(x + half_width).ceil() as i32, (y + half_height).ceil() as i32];
        triangle.each_texel(from, to, |px, py, holds| {
            if !holds && self.is_owned(px, py) {
                return;
            }
            let share = if culling.is_some() { StrokeBrush::share_at(culling, dot(triangle.normal_at(px, py), at.axis)) } else { 1.0 };
            let (tip_x, tip_y, left) = on_tip.place(px, py);
            let left = left * share;
            if left > 0.0 {
                let strength = tip.strength(tip_x, tip_y) * at.strength * left;
                self.paint(px, py, strength, picture.map(|picture| (picture, tip_x, tip_y, on_tip.detail)));
            }
        });
    }

    fn is_owned(&self, x: i32, y: i32) -> bool {
        self.texel(x, y).is_none_or(|(x, y)| {
            let at = y * self.size.0 as usize + x;
            self.owned.0[at / 64] >> (at % 64) & 1 != 0
        })
    }

    /// Neighbouring triangles share the texels between them, so each counts once for a stamp.
    #[inline]
    fn paint(&mut self, x: i32, y: i32, strength: f32, picture: Option<(&Sampler, f32, f32, f32)>) {
        if strength.is_nan() || strength <= 0.0 {
            return;
        }
        let Some((x, y)) = self.texel(x, y) else { return };
        let tile = y / SIDE * self.columns + x / SIDE;
        let at = y % SIDE * SIDE + x % SIDE;
        let texels = &mut self.tiles[tile];
        if texels.as_ref().is_some_and(|texels| texels.last_stamp[at] == self.stamp) {
            return;
        }
        let (color, alpha) = picture.map_or(([0.0; 3], 1.0), |(picture, x, y, detail)| picture.stamp(x, y, detail));
        let amount = strength * alpha;
        if amount.is_nan() || amount <= 0.0 {
            return;
        }
        let texels = texels.get_or_insert_with(|| {
            self.touched.push(tile as u32);
            TileAmounts { amounts: zeros(), last_stamp: zeros(), colors: None, rows: (SIDE - 1, 0) }
        });
        texels.last_stamp[at] = self.stamp;
        texels.rows = (texels.rows.0.min(at / SIDE), texels.rows.1.max(at / SIDE));
        let before = texels.amounts[at];
        let after = before + (1.0 - before) * amount;
        texels.amounts[at] = after;
        if picture.is_some() {
            let known = &mut texels.colors.get_or_insert_with(zeros)[at];
            *known = std::array::from_fn(|k| (color[k] * amount + known[k] * (after - amount)) / after);
        }
    }

    /// What the stamps since the last time add up to, tile by tile.
    pub fn finish(&mut self) -> Vec<(u32, TileAmounts)> {
        std::mem::take(&mut self.touched).into_iter().filter_map(|tile| self.tiles[tile as usize].take().map(|texels| (tile, texels))).collect()
    }
}

fn zeros<T: Copy + Default, const N: usize>() -> Box<[T; N]> {
    let Ok(zeros) = vec![T::default(); N].into_boxed_slice().try_into() else { unreachable!("the length is N") };
    zeros
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
