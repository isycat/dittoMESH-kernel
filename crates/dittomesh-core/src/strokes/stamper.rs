//! Puts stamps into the texture of a mesh, through the UVs of the triangles that they lie on.

use super::path::{Stamp, StampPose};
use super::surface::{PaintSurface, Tree};
use super::texel::Texel;
use super::{CULLING_EDGE, StoredValues, StrokeBrush, StrokePicture, TipLaying, TipShape, V3, add, dot, scaled, sub, unit};
use crate::material_layers::tri_uvs_to_atlas_px;
use crate::pool::{map_parts, parallel_for};
use crate::steady_math::srgb_to_linear;
use crate::tiled_tex::TILE_TEXELS;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const SIDE: usize = 64;
const SIDE_SHIFT: usize = 6;
const SIDE_MASK: usize = SIDE - 1;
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
    /// Linear light for the stored whole numbers of an sRGB picture (statically cached).
    light: &'static [f32],
    /// Smaller versions of the picture, each half as large as the one before.
    smaller: OnceLock<Vec<Smaller>>,
}

fn srgb_lut_u16() -> &'static [f32] {
    static LUT: OnceLock<Box<[f32]>> = OnceLock::new();
    LUT.get_or_init(|| (0..65536).map(|i| srgb_to_linear(i as f32 / 65535.0)).collect::<Vec<f32>>().into_boxed_slice())
}

/// A picture that got smaller. The colors are multiplied by the opacity, which comes last.
struct Smaller {
    width: usize,
    height: usize,
    pixels: Vec<[f32; 4]>,
}

impl Smaller {
    fn half(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [f32; 4] + Sync) -> Self {
        let (half_width, half_height) = (width / 2, height / 2);
        let len = half_width * half_height;
        let mut pixels: Vec<[f32; 4]> = Vec::with_capacity(len);
        // SAFETY: `[f32; 4]` is `Copy`; every slot `0..len` is written in `parallel_for` below.
        unsafe { pixels.set_len(len) };
        let ptr = pixels.as_mut_ptr() as usize;
        let min_rows = (4096 / half_width.max(1)).max(1);
        parallel_for(half_height, min_rows, |y0, y1| {
            let out = ptr as *mut [f32; 4];
            for hy in y0..y1 {
                let y = hy * 2;
                let row = hy * half_width;
                for hx in 0..half_width {
                    let x = hx * 2;
                    let p00 = pixel(x, y);
                    let p10 = pixel(x + 1, y);
                    let p01 = pixel(x, y + 1);
                    let p11 = pixel(x + 1, y + 1);
                    // SAFETY: disjoint rows `[y0..y1)` within `0..half_height`.
                    unsafe {
                        *out.add(row + hx) = [
                            (p00[0] + p10[0] + p01[0] + p11[0]) * 0.25,
                            (p00[1] + p10[1] + p01[1] + p11[1]) * 0.25,
                            (p00[2] + p10[2] + p01[2] + p11[2]) * 0.25,
                            (p00[3] + p10[3] + p01[3] + p11[3]) * 0.25,
                        ];
                    }
                }
            }
        });
        Self { width: half_width, height: half_height, pixels }
    }
}

/// Precomputed mip-level and 8-tap sampling weights for one triangle's constant [`Texel`] footprint.
enum SamplePlan<'a> {
    Full,
    Shrunk {
        hi: Option<&'a Smaller>,
        lo: Option<&'a Smaller>,
        offsets: [(f32, f32); super::texel::READINGS],
        hi_weights: [f32; super::texel::READINGS],
        lo_weights: [f32; super::texel::READINGS],
    },
}

impl<'a> Sampler<'a> {
    /// `is_gray` is for planes with a single number.
    pub fn of(picture: &'a StrokePicture, is_gray: bool, gain: f32, bias: f32) -> Self {
        let light: &'static [f32] = match (&picture.values, picture.srgb && !is_gray) {
            (StoredValues::Bits8(_), true) => crate::material_graph::srgb8_to_linear_lut(),
            (StoredValues::Bits16(_), true) => srgb_lut_u16(),
            _ => &[],
        };
        Self { picture, is_gray, gain, bias, light, smaller: OnceLock::new() }
    }

    #[inline]
    fn read(&self, pixel: usize) -> V3 {
        if self.is_gray {
            return [self.picture.gray(pixel); 3];
        }
        let comps = self.picture.components as usize;
        let colors = self.picture.colors();
        let base = pixel * comps;
        let (i0, i1, i2) = if colors >= 3 { (base, base + 1, base + 2) } else { (base, base, base) };
        match &self.picture.values {
            StoredValues::Bits8(values) if !self.light.is_empty() => [
                self.light[usize::from(values[i0])],
                self.light[usize::from(values[i1])],
                self.light[usize::from(values[i2])],
            ],
            StoredValues::Bits8(values) => {
                const INV_255: f32 = 1.0 / 255.0;
                [f32::from(values[i0]) * INV_255, f32::from(values[i1]) * INV_255, f32::from(values[i2]) * INV_255]
            }
            StoredValues::Bits16(values) if !self.light.is_empty() => [
                self.light[usize::from(values[i0])],
                self.light[usize::from(values[i1])],
                self.light[usize::from(values[i2])],
            ],
            StoredValues::Bits16(values) => {
                const INV_65535: f32 = 1.0 / 65535.0;
                [f32::from(values[i0]) * INV_65535, f32::from(values[i1]) * INV_65535, f32::from(values[i2]) * INV_65535]
            }
            StoredValues::Float(values) if self.picture.srgb => [
                srgb_to_linear(values[i0]),
                srgb_to_linear(values[i1]),
                srgb_to_linear(values[i2]),
            ],
            StoredValues::Float(values) => [values[i0], values[i1], values[i2]],
        }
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
    #[inline]
    fn add_from(&self, smaller: Option<&Smaller>, u: f32, v: f32, share: f32, sum: &mut [f32; 4]) {
        let (w, h) = smaller.map_or((self.picture.width as usize, self.picture.height as usize), |smaller| (smaller.width, smaller.height));
        let (x, y) = (u * w as f32 - 0.5, (1.0 - v) * h as f32 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (fx, fy) = (x - left, y - top);
        let wrap = |idx: i64, lim: usize| -> usize {
            if idx >= 0 && (idx as usize) < lim {
                idx as usize
            } else if lim.is_power_of_two() {
                (idx as usize) & (lim - 1)
            } else {
                idx.rem_euclid(lim as i64) as usize
            }
        };
        let x0 = wrap(left as i64, w);
        let x1 = if x0 + 1 < w { x0 + 1 } else { 0 };
        let y0 = wrap(top as i64, h) * w;
        let y1 = if y0 + w < h * w { y0 + w } else { 0 };
        let w00 = share * (1.0 - fx) * (1.0 - fy);
        let w10 = share * fx * (1.0 - fy);
        let w01 = share * (1.0 - fx) * fy;
        let w11 = share * fx * fy;
        if let Some(smaller) = smaller {
            let pixels = &smaller.pixels;
            for (pixel, weight) in [(y0 + x0, w00), (y0 + x1, w10), (y1 + x0, w01), (y1 + x1, w11)] {
                if weight <= 0.0 {
                    continue;
                }
                let seen = pixels[pixel];
                sum[0] += seen[0] * weight;
                sum[1] += seen[1] * weight;
                sum[2] += seen[2] * weight;
                sum[3] += seen[3] * weight;
            }
        } else {
            for (pixel, weight) in [(y0 + x0, w00), (y0 + x1, w10), (y1 + x0, w01), (y1 + x1, w11)] {
                if weight <= 0.0 {
                    continue;
                }
                let seen = self.seen(pixel);
                sum[0] += seen[0] * weight;
                sum[1] += seen[1] * weight;
                sum[2] += seen[2] * weight;
                sum[3] += seen[3] * weight;
            }
        }
    }

    /// Precomputes the mip selection, sample offsets, and per-tap weights for one constant [`Texel`].
    fn prepare(&self, texel: &Texel) -> SamplePlan<'_> {
        let widest = self.picture.width.max(self.picture.height) as usize;
        if !texel.shrinks(widest) {
            return SamplePlan::Full;
        }
        let smaller = self.smaller();
        let version = texel.version_of(widest).min(smaller.len() as f32);
        let (larger, part) = (version as usize, version.fract());
        let hi = larger.checked_sub(1).map(|at| &smaller[at]);
        let lo = (part > 0.0).then(|| &smaller[larger]);
        let [right, up] = texel.places();
        let offsets = std::array::from_fn(|k| (right[k] * 0.5, up[k] * 0.5));
        let hi_weights = std::array::from_fn(|k| Texel::SHARES[k] * (1.0 - part));
        let lo_weights = std::array::from_fn(|k| Texel::SHARES[k] * part);
        SamplePlan::Shrunk { hi, lo, offsets, hi_weights, lo_weights }
    }

    /// What a stamp of the picture shows on a texel using a precomputed [`SamplePlan`].
    #[inline]
    fn stamp_with(&self, x: f32, y: f32, plan: &SamplePlan<'_>) -> (V3, f32) {
        let (u, v) = ((x + 1.0) * 0.5, (y + 1.0) * 0.5);
        let mut sum = [0.0; 4];
        match plan {
            SamplePlan::Shrunk { hi, lo, offsets, hi_weights, lo_weights } => {
                for k in 0..super::texel::READINGS {
                    let (du, dv) = offsets[k];
                    let (su, sv) = (u + du, v + dv);
                    self.add_from(*hi, su, sv, hi_weights[k], &mut sum);
                    if let Some(lo_mip) = *lo {
                        self.add_from(Some(lo_mip), su, sv, lo_weights[k], &mut sum);
                    }
                }
            }
            SamplePlan::Full => {
                self.add_from(None, u, v, 1.0, &mut sum);
            }
        }
        let [r, g, b, alpha] = sum;
        let color = if alpha > 0.0 {
            let inv_a = 1.0 / alpha;
            [r * inv_a, g * inv_a, b * inv_a]
        } else {
            [0.0; 3]
        };
        (color.map(|c| c * self.gain + self.bias), alpha)
    }

    /// What a stamp of the picture shows on a texel, whose middle is at a place that counts like those of [`SizedTip::strength`].
    /// Pixels that can't be seen don't count for the color.
    #[cfg(test)]
    fn stamp(&self, x: f32, y: f32, texel: &Texel) -> (V3, f32) {
        let plan = self.prepare(texel);
        self.stamp_with(x, y, &plan)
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
    /// The texels that it touches.
    strips: [Strip; 3],
    /// How `across` and `up` lie to each other: their squares, and what one is along the other.
    squares: [f32; 3],
    inv_determinant: f32,
    /// How many texels a ball with a radius of 1 is wide and high on the plane of the triangle.
    ball: [f32; 2],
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
        let (weight_b, weight_c) = ([cy * by_area, -cx * by_area], [-by * by_area, bx * by_area]);
        let change = |k: usize| add(scaled(sub(corners[1], corners[0]), weight_b[k]), scaled(sub(corners[2], corners[0]), weight_c[k]));
        let half = |w: [f32; 2]| (w[0].abs() + w[1].abs()) * 0.5;
        let (low, high) = (|k: usize| a[k].min(b[k]).min(c[k]), |k: usize| a[k].max(b[k]).max(c[k]));
        let (low, high) = ([low(0).floor() as i32 - 1, low(1).floor() as i32 - 1], [high(0).ceil() as i32 + 1, high(1).ceil() as i32 + 1]);
        let loose = [half([weight_b[0] + weight_c[0], weight_b[1] + weight_c[1]]), half(weight_b), half(weight_c)];
        let (aa, ab, bb) = (dot(across, across), dot(across, up), dot(up, up));
        let determinant = aa * bb - ab * ab;
        if determinant.is_nan() || determinant <= 0.0 {
            return None;
        }
        let inv_determinant = 1.0 / determinant;
        Some(Self {
            across,
            up,
            start: sub(sub(p[0], scaled(across, a[0])), scaled(up, a[1])),
            origin: a,
            b: weight_b,
            c: weight_c,
            loose,
            flat,
            normal: corners[0],
            normal_across: change(0),
            normal_up: change(1),
            corners,
            low,
            high,
            strips: Self::strips(a, weight_b, weight_c, loose, (low, high)),
            squares: [aa, ab, bb],
            inv_determinant,
            ball: [(bb * inv_determinant).sqrt(), (aa * inv_determinant).sqrt()],
        })
    }

    #[inline]
    fn normal_row(&self, y: i32) -> V3 {
        let dy = y as f32 + 0.5 - self.origin[1];
        add(self.normal, scaled(self.normal_up, dy))
    }

    #[inline]
    fn normal_at_row(&self, x: i32, row_n: V3) -> V3 {
        let dx = x as f32 + 0.5 - self.origin[0];
        unit(add(row_n, scaled(self.normal_across, dx)))
    }

    /// The texels around the triangle that a stamp may paint, for all that can be told without the shape of its tip.
    #[inline]
    fn met_by(&self, at: &Stamp, reach: f32, culling: Option<f32>) -> Option<([i32; 2], [i32; 2])> {
        let texels = self.cut_by(at.center, reach)?;
        (!culling.is_some_and(|culling| self.is_turned_away(&at.pose, culling))).then_some(texels)
    }

    /// Whether a brush that stops at the cosine `culling` paints nothing on any of its corners.
    fn is_turned_away(&self, pose: &StampPose, culling: f32) -> bool {
        let limit = culling - CULLING_EDGE - CLEARLY;
        self.corners.iter().all(|&corner| pose.faces_less_than(limit, corner))
    }

    /// The texels that a triangle touches.
    fn strips(origin: [f32; 2], b: [f32; 2], c: [f32; 2], loose: [f32; 3], texels: ([i32; 2], [i32; 2])) -> [Strip; 3] {
        let start = |w: [f32; 2]| (0.5 - origin[0]) * w[0] + (0.5 - origin[1]) * w[1];
        let both = [b[0] + c[0], b[1] + c[1]];
        [
            Strip::of(start(b), b, [-loose[1], f32::INFINITY], texels),
            Strip::of(start(c), c, [-loose[2], f32::INFINITY], texels),
            Strip::of(start(both), both, [f32::NEG_INFINITY, 1.0 + loose[0]], texels),
        ]
    }

    /// The texels around the triangle that a ball cuts out of its plane, the last ones included. None if it doesn't reach any.
    #[inline]
    fn cut_by(&self, center: V3, reach: f32) -> Option<([i32; 2], [i32; 2])> {
        let offset = sub(center, self.start);
        let ([aa, ab, bb], inv_det) = (self.squares, self.inv_determinant);
        let (along_across, along_up) = (dot(offset, self.across), dot(offset, self.up));
        let x = (along_across * bb - along_up * ab) * inv_det;
        let y = (along_up * aa - along_across * ab) * inv_det;
        let half = self.ball.map(|half| reach * half + 1.0);
        let from = [((x - half[0]).floor() as i32).max(self.low[0]), ((y - half[1]).floor() as i32).max(self.low[1])];
        let to = [((x + half[0]).ceil() as i32).min(self.high[0]), ((y + half[1]).ceil() as i32).min(self.high[1])];
        (from[0] <= to[0] && from[1] <= to[1]).then_some((from, to))
    }

    /// Visits the texels of the triangle in a part of the texels around it, with those that it only touches. `visit` also gets
    /// whether the middle of the texel lies on the triangle. Texels outside of the `strips` may be left out.
    fn each_texel(&self, from: [i32; 2], to: [i32; 2], strips: &[Strip], has_row: impl Fn(i32) -> bool, mut visit: impl FnMut(i32, i32, bool)) {
        let (ox, oy) = (self.origin[0], self.origin[1]);
        let (b0, b1) = (self.b[0], self.b[1]);
        let (c0, c1) = (self.c[0], self.c[1]);
        let (l0_lim, l1_lim, l2_lim) = (1.0 + self.loose[0], -self.loose[1], -self.loose[2]);
        for y in (from[1]..=to[1]).filter(|&y| has_row(y)) {
            let [mut first, mut last] = [from[0], to[0]];
            for strip in strips {
                [first, last] = strip.narrow([first, last], y);
            }
            if first > last {
                continue;
            }
            let dy = y as f32 + 0.5 - oy;
            let row_b = dy * b1;
            let row_c = dy * c1;
            for x in first..=last {
                let dx = x as f32 + 0.5 - ox;
                let b = dx * b0 + row_b;
                let c = dx * c0 + row_c;
                if b >= l1_lim && c >= l2_lim && b + c <= l0_lim {
                    visit(x, y, b >= -EDGE && c >= -EDGE && b + c <= 1.0 + EDGE);
                }
            }
        }
    }
}

/// The texels at which a number stays within limits that grows evenly over the texture. It is a little wider than that, so that
/// rounding never leaves one out.
#[derive(Clone, Copy)]
struct Strip {
    /// Where the lower and the upper end of the strip cross the row 0, and how much further they do with every row.
    ends: [f32; 2],
    slope: f32,
}

impl Strip {
    const ROUNDING: f32 = 2e-6;

    /// For the number that is `start` at the texel 0, 0 and grows by `growth` with every column and row.
    fn of(start: f32, growth: [f32; 2], limits: [f32; 2], (low, high): ([i32; 2], [i32; 2])) -> Self {
        let far = |k: usize| low[k].abs().max(high[k].abs()) as f32 + 1.0;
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
            Strip::of(start, [self.across[k], self.up[k]], [-limits[k], limits[k]], (triangle.low, triangle.high))
        })
    }

    /// The row-invariant tip base for texel row `y`.
    #[inline]
    fn row_base(&self, y: i32) -> V3 {
        let cy = y as f32 + 0.5;
        [
            self.start[0] + cy * self.up[0],
            self.start[1] + cy * self.up[1],
            self.start[2] + cy * self.up[2],
        ]
    }

    /// The place on the tip, and how much of the tip's strength is left there, given `row_base(y)`.
    #[inline]
    fn place_at_row(&self, x: i32, row: V3) -> (f32, f32, f32) {
        let cx = x as f32 + 0.5;
        let x = row[0] + cx * self.across[0];
        let y = row[1] + cx * self.across[1];
        let z = row[2] + cx * self.across[2];
        let deep = (z.abs() - self.slack).max(0.0);
        if !self.is_wrapped {
            return (x, y, 1.0 - deep);
        }
        if deep >= 1.0 {
            return (x, y, 0.0);
        }
        let inv_left = 1.0 / (1.0 - CLOSING_IN * deep * deep);
        (x * inv_left, y * inv_left, 1.0)
    }

    #[cfg(test)]
    #[inline]
    fn place(&self, x: i32, y: i32) -> (f32, f32, f32) {
        self.place_at_row(x, self.row_base(y))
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

/// A stamp and a triangle that it may paint, with the texels to look at.
pub struct Meeting {
    /// The place in a list of stamps.
    stamp: u32,
    /// The place in [`Owned`].
    triangle: u32,
    texels: ([i32; 2], [i32; 2]),
}

/// The triangles that stamps on the model may paint, in the order of the stamps. `first` is the place of the first one in the whole list.
pub fn meetings_of(owned: &Owned, stamps: &[Stamp], first: usize, tip: &TipShape, culling: Option<f32>) -> Vec<Meeting> {
    if stamps.len() < 16 {
        let mut meetings = Vec::new();
        for (stamp, at) in stamps.iter().enumerate().filter(|(_, at)| at.radius > 0.0) {
            owned.each_met(at, tip, culling, |triangle, texels| meetings.push(Meeting { stamp: (first + stamp) as u32, triangle, texels }));
        }
        return meetings;
    }
    map_parts(stamps.len(), 4, |range| {
        let mut out = Vec::new();
        for stamp in range {
            let at = &stamps[stamp];
            if at.radius > 0.0 {
                owned.each_met(at, tip, culling, |triangle, texels| out.push(Meeting { stamp: (first + stamp) as u32, triangle, texels }));
            }
        }
        out
    })
}

/// The triangles of a surface on a texture of one size, ready to be painted.
pub struct Owned {
    /// The texels with their middle on a triangle, one bit each. Another triangle that only touches them has no say there.
    texels: Vec<u64>,
    triangles: Vec<Unwrapped>,
    /// The place of each triangle of the surface among `triangles`, or [`NOT_PAINTED`].
    places: Vec<u32>,
    /// Those that have a say in any texel. Where triangles are smaller than texels, that is a small part of them.
    shown: Tree,
}

const NOT_PAINTED: u32 = u32::MAX;

impl Owned {
    /// Only triangles with the material `slot` are painted, or all of them without one.
    pub fn of(surface: &PaintSurface, slot: Option<u32>, size: (u32, u32), udims: (u32, u32)) -> Self {
        let width = size.0 as usize;
        let word_count = (width * size.1 as usize).div_ceil(64);
        let atomic_bits: Vec<AtomicU64> = (0..word_count).map(|_| AtomicU64::new(0)).collect();
        let inside = [size.0 as i32 - 1, size.1 as i32 - 1];
        let unwrapped: Vec<(usize, Unwrapped)> = map_parts(surface.slots.len(), 1024, |part| {
            let mut out = Vec::new();
            for t in part {
                if slot.is_some_and(|s| surface.slots[t] != s) {
                    continue;
                }
                let Some(triangle) = Unwrapped::of(surface, t, size, udims) else { continue };
                let (from, to) = (triangle.low.map(|k| k.max(0)), [0, 1].map(|k| triangle.high[k].min(inside[k])));
                let mut cur_word = usize::MAX;
                let mut cur_mask = 0u64;
                triangle.each_texel(from, to, &triangle.strips, |_| true, |x, y, holds| {
                    if holds {
                        let at = y as usize * width + x as usize;
                        let word = at >> 6;
                        let bit = 1u64 << (at & 63);
                        if word == cur_word {
                            cur_mask |= bit;
                        } else {
                            if cur_mask != 0 {
                                atomic_bits[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
                            }
                            cur_word = word;
                            cur_mask = bit;
                        }
                    }
                });
                if cur_mask != 0 {
                    atomic_bits[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
                }
                out.push((t, triangle));
            }
            out
        });
        let mut places = vec![NOT_PAINTED; surface.slots.len()];
        let mut triangles = Vec::with_capacity(unwrapped.len());
        for (t, triangle) in unwrapped {
            places[t] = triangles.len() as u32;
            triangles.push(triangle);
        }
        let bits: Vec<u64> = atomic_bits.into_iter().map(AtomicU64::into_inner).collect();
        let has_say = map_parts(triangles.len(), 1024, |part| {
            let has_say = |triangle: &Unwrapped| {
                let has_say = Cell::new(false);
                triangle.each_texel(triangle.low, triangle.high, &triangle.strips, |_| !has_say.get(), |x, y, holds| {
                    let is_inside = (0..size.0 as i32).contains(&x) && (0..size.1 as i32).contains(&y);
                    let at = || y as usize * width + x as usize;
                    has_say.set(has_say.get() || holds || !is_inside || bits[at() / 64] >> (at() % 64) & 1 == 0);
                });
                has_say.get()
            };
            triangles[part].iter().map(has_say).collect()
        });
        let shown = surface.tree().only(|t| has_say.get(places[t] as usize).is_some_and(|&has_say| has_say));
        Self { texels: bits, triangles, places, shown }
    }

    /// Whether the middle of a texel lies on a triangle, for a texture that is `width` wide.
    #[inline]
    fn has(&self, (x, y): (usize, usize), width: u32) -> bool {
        let at = y * width as usize + x;
        self.texels[at / 64] >> (at % 64) & 1 != 0
    }

    /// Gives `visit` the triangles that a stamp on the model may paint, with the texels to look at.
    fn each_met(&self, at: &Stamp, tip: &TipShape, culling: Option<f32>, mut visit: impl FnMut(u32, ([i32; 2], [i32; 2]))) {
        let reach = reach_of(at, tip);
        self.shown.each_near(at.center, reach, |t| {
            if let Some(triangle) = self.triangle(t)
                && let Some(texels) = triangle.met_by(at, reach, culling)
            {
                visit(self.places[t], texels);
            }
        });
    }

    #[inline]
    fn triangle(&self, of_surface: usize) -> Option<&Unwrapped> {
        self.triangles.get(self.places[of_surface] as usize)
    }

    pub fn bytes(&self) -> usize {
        size_of_val(&self.texels[..]) + size_of_val(&self.triangles[..]) + size_of_val(&self.places[..]) + self.shown.bytes()
    }
}

/// Every so many rows of tiles of a texture. Several threads can paint a long stroke together if each has a share of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowShare {
    pub at: u32,
    pub of: u32,
}

impl RowShare {
    pub const ALL: Self = Self { at: 0, of: 1 };

    /// Whether it has a row of a texture of this height, or the one that the row repeats.
    #[inline]
    fn has(self, y: i32, height: u32) -> bool {
        if self.of == 1 {
            return true;
        }
        let uy = if y >= 0 && y < height as i32 {
            y as usize
        } else {
            y.rem_euclid(height as i32) as usize
        };
        ((uy >> SIDE_SHIFT) as u32) % self.of == self.at
    }
}

/// What a stamp does with the texels that it lies on.
trait Stamped {
    /// The place in the texture of a texel that a stamp looks at, or none if it has no say there. `is_on` tells whether the middle of
    /// the texel lies on the triangle that the stamp is on.
    fn open(&self, x: i32, y: i32, is_on: bool) -> Option<(usize, usize)>;

    /// The stamp is as strong as `strength` on a texel that is open. `tip` is the place on the tip.
    fn paint(&mut self, x: i32, y: i32, texel: (usize, usize), strength: f32, tip: (f32, f32, &Texel));
}

/// Lays a stamp on a texture of this size, for the rows that `has_row` tells.
fn stamp_flat(to: &mut impl Stamped, at: &Stamp, tip: &TipShape, size: (u32, u32), has_row: impl Fn(i32) -> bool) {
    let reach = at.radius * tip.reach();
    let (w, h) = (size.0 as f32, size.1 as f32);
    let (inv_w, inv_h, inv_r) = (1.0 / w, 1.0 / h, 1.0 / at.radius);
    let on_tip = |way: V3| [dot(way, at.pose.right) * inv_r, dot(way, at.pose.up) * inv_r, 0.0];
    let step_x = on_tip([inv_w, 0.0, 0.0]);
    let step_y = on_tip([0.0, inv_h, 0.0]);
    let texel = Texel::of(step_x, step_y);
    let tip = tip.shown_on(&texel);
    let from_to = |k: usize, size: f32| ((at.center[k] - reach) * size).floor() as i32..=((at.center[k] + reach) * size).ceil() as i32;
    let x_range = from_to(0, w);
    let base = on_tip([0.5 * inv_w - at.center[0], 0.5 * inv_h - at.center[1], -at.center[2]]);
    for y in from_to(1, h).filter(|&y| has_row(y)) {
        let yf = y as f32;
        let row_x = base[0] + step_y[0] * yf;
        let row_y = base[1] + step_y[1] * yf;
        for x in x_range.clone() {
            let Some(place) = to.open(x, y, true) else { continue };
            let xf = x as f32;
            let tip_x = row_x + step_x[0] * xf;
            let tip_y = row_y + step_x[1] * xf;
            let strength = tip.strength(tip_x, tip_y) * at.strength;
            to.paint(x, y, place, strength, (tip_x, tip_y, &texel));
        }
    }
}

/// Lays a stamp on a triangle that it meets.
#[inline]
fn stamp_on(to: &mut impl Stamped, at: &Stamp, tip: &TipShape, culling: Option<f32>, triangle: &Unwrapped, texels: ([i32; 2], [i32; 2]), has_row: impl Fn(i32) -> bool) {
    let on_tip = OnTip::of(at, triangle);
    if !on_tip.may_reach(2, on_tip.deepest(), triangle) {
        return;
    }
    let tip = tip.shown_on(&on_tip.texel);
    let sides = tip.reach();
    if !(on_tip.may_reach(0, sides[0], triangle) && on_tip.may_reach(1, sides[1], triangle)) {
        return;
    }
    let ([a, b, c], [d, e, f]) = (triangle.strips, on_tip.strips(sides, triangle));
    let mut cached_y = i32::MIN;
    let mut row_tip = [0.0f32; 3];
    let mut row_n = [0.0f32; 3];
    triangle.each_texel(texels.0, texels.1, &[a, b, c, d, e, f], has_row, |px, py, holds| {
        let Some(texel) = to.open(px, py, holds) else { return };
        if py != cached_y {
            cached_y = py;
            row_tip = on_tip.row_base(py);
            if culling.is_some() {
                row_n = triangle.normal_row(py);
            }
        }
        let (tip_x, tip_y, left) = on_tip.place_at_row(px, row_tip);
        if left <= 0.0 || tip.is_empty(tip_x, tip_y) {
            return;
        }
        let turned = if culling.is_some() { StrokeBrush::share_at(culling, at.pose.facing(triangle.normal_at_row(px, row_n))) } else { 1.0 };
        let left = left * turned;
        if left > 0.0 {
            let strength = tip.strength(tip_x, tip_y) * at.strength * left;
            to.paint(px, py, texel, strength, (tip_x, tip_y, &on_tip.texel));
        }
    });
}

/// Paints strokes for a texture, each on its own.
pub struct Stamper<'a> {
    pub surface: &'a PaintSurface,
    size: (u32, u32),
    udims: (u32, u32),
    columns: usize,
    owned: &'a Owned,
    share: RowShare,
    tiles: Vec<Option<TileAmounts>>,
    touched: Vec<u32>,
    stamp: u32,
}

impl<'a> Stamper<'a> {
    /// `owned` was made for the same surface and size. Only the texels in `share` are painted.
    pub fn new(surface: &'a PaintSurface, owned: &'a Owned, size: (u32, u32), udims: (u32, u32), share: RowShare) -> Self {
        let columns = (size.0 as usize).div_ceil(SIDE);
        let tiles = (0..columns * (size.1 as usize).div_ceil(SIDE)).map(|_| None).collect();
        Self { surface, size, udims, columns, owned, share, tiles, touched: Vec::new(), stamp: 0 }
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

    /// Whether this texel was already stamped by the current stamp, or (without a picture) is already full.
    #[inline]
    fn is_done(&self, x: usize, y: usize, has_picture: bool) -> bool {
        let tile = (y >> SIDE_SHIFT) * self.columns + (x >> SIDE_SHIFT);
        let at = ((y & SIDE_MASK) << SIDE_SHIFT) | (x & SIDE_MASK);
        self.tiles[tile].as_ref().is_some_and(|texels| {
            texels.last_stamp[at] == self.stamp || (!has_picture && texels.amounts[at] == 1.0)
        })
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
        self.owned.each_met(at, tip, culling, |triangle, texels| self.add_on(at, tip, culling, picture, &self.owned.triangles[triangle as usize], texels));
    }

    /// The same as [`Self::add`] for each of the stamps on a model, when `meetings` are theirs.
    pub fn add_met<'m>(&mut self, stamps: &[Stamp], meetings: impl IntoIterator<Item = &'m Meeting>, tip: &TipShape, culling: Option<f32>, picture: Option<&Sampler>) {
        let first = self.stamp + 1;
        let (owned, share, height) = (self.owned, self.share, self.size.1);
        let h_i32 = height as i32;
        for &Meeting { stamp, triangle, texels } in meetings {
            let hits_share = if share.of == 1 {
                true
            } else if texels.0[1] >= 0 && texels.1[1] < h_i32 {
                let r0 = (texels.0[1] as usize) >> SIDE_SHIFT;
                let r1 = (texels.1[1] as usize) >> SIDE_SHIFT;
                r1 - r0 + 1 >= share.of as usize || (r0..=r1).any(|r| (r as u32) % share.of == share.at)
            } else {
                (texels.0[1]..=texels.1[1]).any(|y| share.has(y, height))
            };
            if hits_share {
                self.stamp = first + stamp;
                self.add_on(&stamps[stamp as usize], tip, culling, picture, &owned.triangles[triangle as usize], texels);
            }
        }
        self.stamp = first + stamps.len() as u32;
    }

    fn add_flat(&mut self, at: &Stamp, tip: &TipShape, picture: Option<&Sampler>) {
        // With several UDIM tiles, the stroke is on the first one.
        let size = (self.size.0 / self.udims.0, self.size.1 / self.udims.1);
        let (share, height) = (self.share, self.size.1);
        stamp_flat(&mut Painting { stamper: self, picture, plan: None }, at, tip, size, |y| share.has(y, height));
    }

    fn add_on(&mut self, at: &Stamp, tip: &TipShape, culling: Option<f32>, picture: Option<&Sampler>, triangle: &Unwrapped, (from, to): ([i32; 2], [i32; 2])) {
        let (share, height) = (self.share, self.size.1);
        stamp_on(&mut Painting { stamper: self, picture, plan: None }, at, tip, culling, triangle, (from, to), |y| share.has(y, height));
    }

    /// Neighbouring triangles share the texels between them, so each counts once for a stamp.
    #[inline]
    fn paint(&mut self, (x, y): (usize, usize), strength: f32, picture: Option<(&Sampler, f32, f32, &SamplePlan<'_>)>) {
        if strength.is_nan() || strength <= 0.0 {
            return;
        }
        let tile = (y >> SIDE_SHIFT) * self.columns + (x >> SIDE_SHIFT);
        let row = y & SIDE_MASK;
        let at = (row << SIDE_SHIFT) | (x & SIDE_MASK);
        let (color, alpha) = picture.map_or(([0.0; 3], 1.0), |(picture, x, y, plan)| picture.stamp_with(x, y, plan));
        let amount = strength * alpha;
        if amount.is_nan() || amount <= 0.0 {
            return;
        }
        let texels = self.tiles[tile].get_or_insert_with(|| {
            self.touched.push(tile as u32);
            TileAmounts { amounts: zeros(), last_stamp: zeros(), colors: None, rows: (SIDE - 1, 0) }
        });
        texels.last_stamp[at] = self.stamp;
        texels.rows = (texels.rows.0.min(row), texels.rows.1.max(row));
        let before = texels.amounts[at];
        let after = before + (1.0 - before) * amount;
        texels.amounts[at] = after;
        if picture.is_some() {
            let known = &mut texels.colors.get_or_insert_with(zeros)[at];
            let inv_after = 1.0 / after;
            let w_new = amount * inv_after;
            let w_old = (after - amount) * inv_after;
            known[0] = color[0] * w_new + known[0] * w_old;
            known[1] = color[1] * w_new + known[1] * w_old;
            known[2] = color[2] * w_new + known[2] * w_old;
        }
    }

    /// What the stamps since the last time add up to, tile by tile.
    pub fn finish(&mut self) -> Vec<(u32, TileAmounts)> {
        std::mem::take(&mut self.touched).into_iter().filter_map(|tile| self.tiles[tile as usize].take().map(|texels| (tile, texels))).collect()
    }
}

/// A stamp that is painted. With a `picture` it shows that, and otherwise it has no color of its own.
struct Painting<'s, 'a, 'p> {
    stamper: &'s mut Stamper<'a>,
    picture: Option<&'p Sampler<'p>>,
    plan: Option<SamplePlan<'p>>,
}

impl Stamped for Painting<'_, '_, '_> {
    #[inline]
    fn open(&self, x: i32, y: i32, is_on: bool) -> Option<(usize, usize)> {
        let texel = self.stamper.texel(x, y)?;
        let has_say = is_on || !self.stamper.owned.has(texel, self.stamper.size.0);
        (has_say && !self.stamper.is_done(texel.0, texel.1, self.picture.is_some())).then_some(texel)
    }

    #[inline]
    fn paint(&mut self, _: i32, _: i32, texel: (usize, usize), strength: f32, (tip_x, tip_y, shown): (f32, f32, &Texel)) {
        if let Some(picture) = self.picture {
            let plan = self.plan.get_or_insert_with(|| picture.prepare(shown));
            self.stamper.paint(texel, strength, Some((picture, tip_x, tip_y, plan)));
        } else {
            self.stamper.paint(texel, strength, None);
        }
    }
}

/// Where a stamp lies on a texel: the place on the model with the normal of its triangle. Something that goes along the triangle on the
/// model goes as many texels to the right as its product with `per_across`, or up with `per_up`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Landing {
    pub place: V3,
    pub normal: V3,
    pub per_across: V3,
    pub per_up: V3,
}

/// Tells what single stamps paint on a texture that isn't split into tiles.
pub struct Footprint<'a> {
    owned: &'a Owned,
    size: (u32, u32),
    last_stamp: Vec<u32>,
    stamp: u32,
}

impl<'a> Footprint<'a> {
    pub fn new(owned: &'a Owned, size: (u32, u32)) -> Self {
        Self { owned, size, last_stamp: vec![0; size.0 as usize * size.1 as usize], stamp: 0 }
    }

    /// Gives `visit` every texel that a stamp paints, and how strongly. A stamp that lies flat on the texture has no place on the model.
    pub fn each(&mut self, at: &Stamp, tip: &TipShape, culling: Option<f32>, visit: impl FnMut((usize, usize), f32, &Landing)) {
        if at.radius <= 0.0 {
            return;
        }
        self.stamp += 1;
        let (owned, size) = (self.owned, self.size);
        let mut found = Found { footprint: self, triangle: None, landing: Landing::default(), visit };
        if at.laying == TipLaying::Texture {
            return stamp_flat(&mut found, at, tip, size, |_| true);
        }
        owned.each_met(at, tip, culling, |triangle, texels| {
            let triangle = &owned.triangles[triangle as usize];
            let ([aa, ab, bb], by) = (triangle.squares, triangle.inv_determinant);
            let per_across = scaled(sub(scaled(triangle.across, bb), scaled(triangle.up, ab)), by);
            let per_up = scaled(sub(scaled(triangle.up, aa), scaled(triangle.across, ab)), by);
            (found.triangle, found.landing) = (Some((triangle.start, triangle.across, triangle.up)), Landing { place: [0.0; 3], normal: triangle.flat, per_across, per_up });
            stamp_on(&mut found, at, tip, culling, triangle, texels, |_| true);
        });
    }
}

struct Found<'f, 'a, F> {
    footprint: &'f mut Footprint<'a>,
    /// Where the texel 0, 0 of the triangle is, and the ways to the next ones.
    triangle: Option<(V3, V3, V3)>,
    landing: Landing,
    visit: F,
}

impl<F: FnMut((usize, usize), f32, &Landing)> Stamped for Found<'_, '_, F> {
    #[inline]
    fn open(&self, x: i32, y: i32, is_on: bool) -> Option<(usize, usize)> {
        let Footprint { owned, size, last_stamp, stamp } = &*self.footprint;
        let (w, h) = (size.0 as i32, size.1 as i32);
        let tx = if (0..w).contains(&x) { x as usize } else { x.rem_euclid(w) as usize };
        let ty = if (0..h).contains(&y) { y as usize } else { y.rem_euclid(h) as usize };
        let texel = (tx, ty);
        let has_say = is_on || !owned.has(texel, size.0);
        (has_say && last_stamp[texel.1 * size.0 as usize + texel.0] != *stamp).then_some(texel)
    }

    #[inline]
    fn paint(&mut self, x: i32, y: i32, texel: (usize, usize), strength: f32, _: (f32, f32, &Texel)) {
        if strength.is_nan() || strength <= 0.0 {
            return;
        }
        self.footprint.last_stamp[texel.1 * self.footprint.size.0 as usize + texel.0] = self.footprint.stamp;
        if let Some((start, across, up)) = self.triangle {
            self.landing.place = std::array::from_fn(|k| start[k] + across[k] * (x as f32 + 0.5) + up[k] * (y as f32 + 0.5));
        }
        (self.visit)(texel, strength, &self.landing);
    }
}

fn zeros<T: Copy + Default, const N: usize>() -> Box<[T; N]> {
    let Ok(zeros) = vec![T::default(); N].into_boxed_slice().try_into() else { unreachable!("the length is N") };
    zeros
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
