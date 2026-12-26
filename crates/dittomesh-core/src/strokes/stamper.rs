//! Puts stamps into the texture of a mesh, through the UVs of the triangles that they lie on.

use super::path::{Stamp, StampPose};
use super::surface::PaintSurface;
use super::texel::Texel;
use super::{CULLING_EDGE, StoredValues, StrokeBrush, StrokePicture, TipLaying, TipShape, V3, add, dot, scaled, sub, unit};
use crate::material_layers::tri_uvs_to_atlas_px;
use crate::steady_math::srgb_to_linear;
use crate::tiled_tex::TILE_TEXELS;
use std::sync::OnceLock;

const SIDE: usize = 64;
/// Texels right on the edge between two triangles belong to both.
const EDGE: f32 = 1e-3;
const CLEARLY: f32 = 0.1;
/// Every place counts as this much of the brush's slack less deep where the surface stands upright to the stamp, and as all of it
/// more where it faces it. But never more than the last number, in half widths.
const SLACK_ON_EDGE: f32 = 0.375;
const MOST_SLACK: f32 = 0.0093;
/// How much a wrapped stamp closes in around the surface where that drops away.
const CLOSING_IN: f32 = 0.9;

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
    /// Smaller versions of the picture, each half as large as the one before.
    smaller: OnceLock<Vec<Smaller>>,
}

/// A picture that got smaller. The colors are multiplied by the opacity, which comes last.
struct Smaller {
    width: usize,
    height: usize,
    pixels: Vec<[f32; 4]>,
}

impl Smaller {
    fn half(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [f32; 4]) -> Self {
        let (half_width, half_height) = (width / 2, height / 2);
        let pixels = (0..half_width * half_height)
            .map(|at| {
                let (x, y) = (at % half_width * 2, at / half_width * 2);
                let four = [pixel(x, y), pixel(x + 1, y), pixel(x, y + 1), pixel(x + 1, y + 1)];
                std::array::from_fn(|k| (four[0][k] + four[1][k] + four[2][k] + four[3][k]) / 4.0)
            })
            .collect();
        Self { width: half_width, height: half_height, pixels }
    }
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
        Self { picture, is_gray, gain, bias, light, smaller: OnceLock::new() }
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

    /// A pixel with its color multiplied by its opacity, which comes last.
    fn seen(&self, pixel: usize) -> [f32; 4] {
        let opacity = self.picture.opacity(pixel);
        let [r, g, b] = self.read(pixel);
        [r * opacity, g * opacity, b * opacity, opacity]
    }

    fn smaller(&self) -> &[Smaller] {
        self.smaller.get_or_init(|| {
            let (width, height) = (self.picture.width as usize, self.picture.height as usize);
            let mut versions: Vec<Smaller> = Vec::new();
            for _ in 0..width.min(height).max(1).ilog2() {
                versions.push(match versions.last() {
                    None => Smaller::half(width, height, |x, y| self.seen(y * width + x)),
                    Some(last) => Smaller::half(last.width, last.height, |x, y| last.pixels[y * last.width + x]),
                });
            }
            versions
        })
    }

    /// Adds what is between the pixels of a version to `sum`. The picture repeats.
    fn add(&self, version: usize, u: f32, v: f32, share: f32, sum: &mut [f32; 4]) {
        let smaller = version.checked_sub(1).map(|at| &self.smaller()[at]);
        let (w, h) = smaller.map_or((self.picture.width as i64, self.picture.height as i64), |smaller| (smaller.width as i64, smaller.height as i64));
        let (x, y) = (u * w as f32 - 0.5, (1.0 - v) * h as f32 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        for (dx, dy, part) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            let weight = share * part;
            if weight <= 0.0 {
                continue;
            }
            let pixel = ((top as i64 + dy).rem_euclid(h) * w + (left as i64 + dx).rem_euclid(w)) as usize;
            let seen = smaller.map_or_else(|| self.seen(pixel), |smaller| smaller.pixels[pixel]);
            *sum = std::array::from_fn(|k| sum[k] + seen[k] * weight);
        }
    }

    /// What a stamp of the picture shows on a texel, whose middle is at a place that counts like those of [`SizedTip::strength`].
    /// Pixels that can't be seen don't count for the color.
    fn stamp(&self, x: f32, y: f32, texel: &Texel) -> (V3, f32) {
        let (u, v) = ((x + 1.0) / 2.0, (y + 1.0) / 2.0);
        let widest = self.picture.width.max(self.picture.height) as usize;
        let mut sum = [0.0; 4];
        if texel.shrinks(widest) {
            let version = texel.version_of(widest).min(self.smaller().len() as f32);
            let (larger, part) = (version as usize, version.fract());
            let [right, up] = texel.places();
            for (k, share) in Texel::SHARES.into_iter().enumerate() {
                let (u, v) = (u + right[k] / 2.0, v + up[k] / 2.0);
                self.add(larger, u, v, share * (1.0 - part), &mut sum);
                if part > 0.0 {
                    self.add(larger + 1, u, v, share * part, &mut sum);
                }
            }
        } else {
            self.add(0, u, v, 1.0, &mut sum);
        }
        let [r, g, b, alpha] = sum;
        let color = if alpha > 0.0 { [r / alpha, g / alpha, b / alpha] } else { [0.0; 3] };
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
    flat: V3,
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
            flat,
            normal: corners[0],
            normal_across: change(0),
            normal_up: change(1),
            corners,
            low: [low(0).floor() as i32 - 1, low(1).floor() as i32 - 1],
            high: [high(0).ceil() as i32 + 1, high(1).ceil() as i32 + 1],
        })
    }

    #[inline]
    fn weights(&self, x: i32, y: i32) -> [f32; 2] {
        let (dx, dy) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        [dx * self.b[0] + dy * self.b[1], dx * self.c[0] + dy * self.c[1]]
    }

    fn normal_at(&self, x: i32, y: i32) -> V3 {
        let (dx, dy) = (x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]);
        unit(add(add(self.normal, scaled(self.normal_across, dx)), scaled(self.normal_up, dy)))
    }

    /// Whether a brush that stops at the cosine `culling` paints nothing on any of its corners.
    fn is_turned_away(&self, pose: &StampPose, culling: f32) -> bool {
        self.corners.iter().all(|&corner| pose.facing(corner) < culling - CULLING_EDGE - CLEARLY)
    }

    /// The texels that the triangle touches.
    fn strips(&self) -> [Strip; 3] {
        let start = |w: [f32; 2]| (0.5 - self.origin[0]) * w[0] + (0.5 - self.origin[1]) * w[1];
        let both = [self.b[0] + self.c[0], self.b[1] + self.c[1]];
        [
            Strip::of(start(self.b), self.b, [-self.loose[1], f32::INFINITY], self),
            Strip::of(start(self.c), self.c, [-self.loose[2], f32::INFINITY], self),
            Strip::of(start(both), both, [f32::NEG_INFINITY, 1.0 + self.loose[0]], self),
        ]
    }

    /// Visits the texels of the triangle in a part of the texture, with those that it only touches. `visit` also gets
    /// whether the middle of the texel lies on the triangle. Texels outside of the `strips` may be left out.
    fn each_texel(&self, from: [i32; 2], to: [i32; 2], strips: &[Strip], mut visit: impl FnMut(i32, i32, bool)) {
        for y in self.low[1].max(from[1])..=self.high[1].min(to[1]) {
            let columns = [self.low[0].max(from[0]), self.high[0].min(to[0])];
            let [mut first, mut last] = columns;
            for strip in strips {
                [first, last] = strip.narrow([first, last], y);
            }
            for x in first..=last {
                let [b, c] = self.weights(x, y);
                if b >= -self.loose[1] && c >= -self.loose[2] && b + c <= 1.0 + self.loose[0] {
                    visit(x, y, b >= -EDGE && c >= -EDGE && b + c <= 1.0 + EDGE);
                }
            }
        }
    }
}

/// The texels at which a number stays within limits that grows evenly over the texture. It is a little wider than that, so that
/// rounding never leaves one out.
struct Strip {
    /// Where the lower and the upper end of the strip cross the row 0, and how much further they do with every row.
    ends: [f32; 2],
    slope: f32,
}

impl Strip {
    const ROUNDING: f32 = 2e-6;

    /// For the number that is `start` at the texel 0, 0 and grows by `growth` with every column and row.
    fn of(start: f32, growth: [f32; 2], limits: [f32; 2], triangle: &Unwrapped) -> Self {
        let far = |k: usize| triangle.low[k].abs().max(triangle.high[k].abs()) as f32 + 1.0;
        let error = Self::ROUNDING * (start.abs() + growth[0].abs() * far(0) + growth[1].abs() * far(1) + 1.0);
        let by_column = 1.0 / growth[0];
        let ends = [(limits[0] - error - start) * by_column, (limits[1] + error - start) * by_column];
        let ends = if by_column < 0.0 { [ends[1], ends[0]] } else { ends };
        let slope = growth[1] * by_column;
        // Where it hardly changes along a row, it can't tell where to begin.
        let is_steep = slope.abs() < 1e3 && ends.iter().all(|end| !end.is_nan());
        if is_steep { Self { ends: [ends[0] - 1.0, ends[1] + 1.0], slope } } else { Self { ends: [f32::NEG_INFINITY, f32::INFINITY], slope: 0.0 } }
    }

    #[inline]
    fn narrow(&self, [first, last]: [i32; 2], row: i32) -> [i32; 2] {
        let moved = row as f32 * self.slope;
        // Numbers that are too large for a column become the largest there is.
        [first.max((self.ends[0] - moved) as i32), last.min((self.ends[1] - moved) as i32)]
    }
}

/// Where the texels of a triangle are on the tip of a stamp, in half widths from its middle.
struct OnTip {
    start: V3,
    across: V3,
    up: V3,
    texel: Texel,
    is_wrapped: bool,
    slack: f32,
}

impl OnTip {
    fn of(at: &Stamp, triangle: &Unwrapped) -> Self {
        let to_tip = |way: V3| scaled([dot(way, at.pose.right), dot(way, at.pose.up), dot(way, at.pose.normal)], 1.0 / at.radius);
        let (across, up) = (to_tip(triangle.across), to_tip(triangle.up));
        let faces = at.pose.facing(triangle.flat).max(0.0);
        let slack = MOST_SLACK.min(at.slack * (SLACK_ON_EDGE + faces));
        Self { start: to_tip(sub(triangle.start, at.center)), across, up, texel: Texel::of(across, up), is_wrapped: at.laying == TipLaying::Wrapped, slack }
    }

    /// How far from its plane the tip paints anything.
    fn deepest(&self) -> f32 {
        1.0 + self.slack
    }

    /// Whether any texel around the triangle may come as near as `limit` on one of the axes of the tip.
    #[inline]
    fn may_reach(&self, axis: usize, limit: f32, triangle: &Unwrapped) -> bool {
        let middle = |k: usize| (triangle.low[k] + triangle.high[k] + 1) as f32 / 2.0;
        // One texel more, so that rounding never leaves one out.
        let half = |k: usize| (triangle.high[k] - triangle.low[k]) as f32 / 2.0 + 1.0;
        let (across, up) = (self.across[axis], self.up[axis]);
        let place = self.start[axis] + middle(0) * across + middle(1) * up;
        let rounding = Strip::ROUNDING * (self.start[axis].abs() + 1.0);
        place.abs() - (half(0) * across.abs() + half(1) * up.abs()) - rounding <= limit
    }

    /// The texels that a tip can paint which reaches this far to its sides.
    fn strips(&self, reach: [f32; 2], triangle: &Unwrapped) -> [Strip; 3] {
        let limits = [reach[0], reach[1], self.deepest()];
        std::array::from_fn(|k| {
            let start = self.start[k] + 0.5 * self.across[k] + 0.5 * self.up[k];
            Strip::of(start, [self.across[k], self.up[k]], [-limits[k], limits[k]], triangle)
        })
    }

    /// The place on the tip, and how much of the tip's strength is left there.
    #[inline]
    fn place(&self, x: i32, y: i32) -> (f32, f32, f32) {
        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
        let [x, y, z]: V3 = std::array::from_fn(|k| self.start[k] + cx * self.across[k] + cy * self.up[k]);
        let deep = (z.abs() - self.slack).max(0.0);
        if !self.is_wrapped {
            return (x, y, 1.0 - deep);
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

/// The triangles of a surface on a texture of one size, ready to be painted.
pub struct Owned {
    /// The texels with their middle on a triangle, one bit each. Another triangle that only touches them has no say there.
    texels: Vec<u64>,
    triangles: Vec<Unwrapped>,
    /// The place of each triangle of the surface among `triangles`, or [`NOT_PAINTED`].
    places: Vec<u32>,
}

const NOT_PAINTED: u32 = u32::MAX;

impl Owned {
    /// Only triangles with the material `slot` are painted, or all of them without one.
    pub fn of(surface: &PaintSurface, slot: Option<u32>, size: (u32, u32), udims: (u32, u32)) -> Self {
        let mut bits = vec![0; (size.0 as usize * size.1 as usize).div_ceil(64)];
        let (mut triangles, mut places) = (Vec::new(), vec![NOT_PAINTED; surface.slots.len()]);
        for t in surface.triangles_of(slot) {
            let Some(triangle) = Unwrapped::of(surface, t, size, udims) else { continue };
            triangle.each_texel([0; 2], [size.0 as i32 - 1, size.1 as i32 - 1], &triangle.strips(), |x, y, holds| {
                if holds {
                    let at = y as usize * size.0 as usize + x as usize;
                    bits[at / 64] |= 1 << (at % 64);
                }
            });
            places[t] = triangles.len() as u32;
            triangles.push(triangle);
        }
        Self { texels: bits, triangles, places }
    }

    #[inline]
    fn triangle(&self, of_surface: usize) -> Option<&Unwrapped> {
        self.triangles.get(self.places[of_surface] as usize)
    }

    pub fn bytes(&self) -> usize {
        size_of_val(&self.texels[..]) + size_of_val(&self.triangles[..]) + size_of_val(&self.places[..])
    }
}

/// Paints strokes for a texture, each on its own.
pub struct Stamper<'a> {
    pub surface: &'a PaintSurface,
    size: (u32, u32),
    udims: (u32, u32),
    columns: usize,
    owned: &'a Owned,
    tiles: Vec<Option<TileAmounts>>,
    touched: Vec<u32>,
    stamp: u32,
}

impl<'a> Stamper<'a> {
    /// `owned` was made for the same surface and size.
    pub fn new(surface: &'a PaintSurface, owned: &'a Owned, size: (u32, u32), udims: (u32, u32)) -> Self {
        let columns = (size.0 as usize).div_ceil(SIDE);
        let tiles = (0..columns * (size.1 as usize).div_ceil(SIDE)).map(|_| None).collect();
        Self { surface, size, udims, columns, owned, tiles, touched: Vec::new(), stamp: 0 }
    }

    /// The texel, or none outside of the square. A single texture repeats there.
    #[inline]
    fn texel(&self, x: i32, y: i32) -> Option<(usize, usize)> {
        let (w, h) = (self.size.0 as i32, self.size.1 as i32);
        if (0..w).contains(&x) && (0..h).contains(&y) {
            return Some((x as usize, y as usize));
        }
        (self.udims == (1, 1)).then(|| (x.rem_euclid(w) as usize, y.rem_euclid(h) as usize))
    }

    /// Whether a stamp without colors of its own can't change this texel any more.
    #[inline]
    fn is_full(&self, x: usize, y: usize) -> bool {
        self.tiles[y / SIDE * self.columns + x / SIDE].as_ref().is_some_and(|texels| texels.amounts[y % SIDE * SIDE + x % SIDE] == 1.0)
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
        let (surface, owned, reach) = (self.surface, self.owned, reach_of(at, tip));
        surface.each_near(at.center, reach, |t| {
            if let Some(triangle) = owned.triangle(t) {
                self.add_on(at, reach, tip, culling, picture, triangle);
            }
        });
    }

    fn add_flat(&mut self, at: &Stamp, tip: &TipShape, picture: Option<&Sampler>) {
        let reach = at.radius * tip.reach();
        // With several UDIM tiles, the stroke is on the first one.
        let (w, h) = ((self.size.0 / self.udims.0) as f32, (self.size.1 / self.udims.1) as f32);
        let on_tip = |way: V3| [dot(way, at.pose.right) / at.radius, dot(way, at.pose.up) / at.radius, 0.0];
        let texel = Texel::of(on_tip([1.0 / w, 0.0, 0.0]), on_tip([0.0, 1.0 / h, 0.0]));
        let tip = tip.shown_on(&texel);
        let from_to = |k: usize, size: f32| ((at.center[k] - reach) * size).floor() as i32..=((at.center[k] + reach) * size).ceil() as i32;
        for y in from_to(1, h) {
            for x in from_to(0, w) {
                let Some(place) = self.texel(x, y).filter(|&(x, y)| picture.is_some() || !self.is_full(x, y)) else { continue };
                let away = sub([(x as f32 + 0.5) / w, (y as f32 + 0.5) / h, 0.0], at.center);
                let [tip_x, tip_y, _] = on_tip(away);
                let strength = tip.strength(tip_x, tip_y) * at.strength;
                self.paint(place, strength, picture.map(|picture| (picture, tip_x, tip_y, &texel)));
            }
        }
    }

    fn add_on(&mut self, at: &Stamp, reach: f32, tip: &TipShape, culling: Option<f32>, picture: Option<&Sampler>, triangle: &Unwrapped) {
        if culling.is_some_and(|culling| triangle.is_turned_away(&at.pose, culling)) {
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
        if !on_tip.may_reach(2, on_tip.deepest(), triangle) {
            return;
        }
        let tip = tip.shown_on(&on_tip.texel);
        let sides = tip.reach();
        if !(on_tip.may_reach(0, sides[0], triangle) && on_tip.may_reach(1, sides[1], triangle)) {
            return;
        }
        let from = [(x - half_width).floor() as i32, (y - half_height).floor() as i32];
        let to = [(x + half_width).ceil() as i32, (y + half_height).ceil() as i32];
        let ([a, b, c], [d, e, f]) = (triangle.strips(), on_tip.strips(sides, triangle));
        triangle.each_texel(from, to, &[a, b, c, d, e, f], |px, py, holds| {
            let Some(texel) = self.texel(px, py) else { return };
            if !holds && self.is_owned(texel) || picture.is_none() && self.is_full(texel.0, texel.1) {
                return;
            }
            let share = if culling.is_some() { StrokeBrush::share_at(culling, at.pose.facing(triangle.normal_at(px, py))) } else { 1.0 };
            let (tip_x, tip_y, left) = on_tip.place(px, py);
            let left = left * share;
            if left > 0.0 {
                let strength = tip.strength(tip_x, tip_y) * at.strength * left;
                self.paint(texel, strength, picture.map(|picture| (picture, tip_x, tip_y, &on_tip.texel)));
            }
        });
    }

    #[inline]
    fn is_owned(&self, (x, y): (usize, usize)) -> bool {
        let at = y * self.size.0 as usize + x;
        self.owned.texels[at / 64] >> (at % 64) & 1 != 0
    }

    /// Neighbouring triangles share the texels between them, so each counts once for a stamp.
    #[inline]
    fn paint(&mut self, (x, y): (usize, usize), strength: f32, picture: Option<(&Sampler, f32, f32, &Texel)>) {
        if strength.is_nan() || strength <= 0.0 {
            return;
        }
        let tile = y / SIDE * self.columns + x / SIDE;
        let at = y % SIDE * SIDE + x % SIDE;
        let texels = &mut self.tiles[tile];
        if texels.as_ref().is_some_and(|texels| texels.last_stamp[at] == self.stamp) {
            return;
        }
        let (color, alpha) = picture.map_or(([0.0; 3], 1.0), |(picture, x, y, texel)| picture.stamp(x, y, texel));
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
