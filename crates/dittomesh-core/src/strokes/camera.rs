//! The view through which a stroke was painted.

use super::surface::{PaintSurface, SurfaceHit};
use super::{StrokeView, V3, cross, dot, unit};

/// Four by four numbers for row vectors.
type Matrix = [f64; 16];

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|at| (0..4).map(|k| a[at / 4 * 4 + k] * b[k * 4 + at % 4]).sum())
}

/// Nothing where the point is infinitely far away.
#[inline]
fn transform(m: &Matrix, p: [f64; 3]) -> Option<[f64; 3]> {
    let w = p[0] * m[3] + p[1] * m[7] + p[2] * m[11] + m[15];
    if w == 0.0 || !w.is_finite() {
        return None;
    }
    let inv_w = 1.0 / w;
    let x = p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12];
    let y = p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13];
    let z = p[0] * m[2] + p[1] * m[6] + p[2] * m[10] + m[14];
    Some([x * inv_w, y * inv_w, z * inv_w])
}

/// By Gauss and Jordan, always with the largest pivot.
fn inverse(m: &Matrix) -> Option<Matrix> {
    let mut a = *m;
    let mut b: Matrix = std::array::from_fn(|at| if at / 4 == at % 4 { 1.0 } else { 0.0 });
    for column in 0..4 {
        let mut pivot = column;
        for row in column + 1..4 {
            if a[row * 4 + column].abs() > a[pivot * 4 + column].abs() {
                pivot = row;
            }
        }
        let value = a[pivot * 4 + column];
        if value == 0.0 || !value.is_finite() {
            return None;
        }
        for k in 0..4 {
            a.swap(pivot * 4 + k, column * 4 + k);
            b.swap(pivot * 4 + k, column * 4 + k);
        }
        for k in 0..4 {
            a[column * 4 + k] /= value;
            b[column * 4 + k] /= value;
        }
        for row in (0..4).filter(|&row| row != column) {
            let factor = a[row * 4 + column];
            for k in 0..4 {
                a[row * 4 + k] -= factor * a[column * 4 + k];
                b[row * 4 + k] -= factor * b[column * 4 + k];
            }
        }
    }
    Some(b)
}

#[derive(Debug, Clone)]
pub struct StrokeCamera {
    to_view: Matrix,
    to_model: Matrix,
    two_over_zoom: f64,
    /// The directions on the model that point right and up in the view, and towards the artist.
    pub right: V3,
    pub up: V3,
    pub back: V3,
    /// Whether the view shows the model as a mirror does.
    pub is_mirrored: bool,
}

impl StrokeCamera {
    /// The camera of a stroke, or of its mirrored half. Nothing if the numbers make no view.
    pub fn of(view: &StrokeView, mirrored: bool) -> Option<Self> {
        let (look, projection) = (view.view.map(f64::from), view.projection.map(f64::from));
        let seen = times(&look, &projection);
        let to_view = match (&view.mirror, mirrored) {
            (Some(copy), true) => times(&copy.map(f64::from), &seen),
            (None, true) => return None,
            _ => seen,
        };
        let to_model = inverse(&to_view)?;
        let direction = |way: [f64; 3], otherwise: V3| -> V3 {
            let ends = transform(&to_model, [0.0; 3]).zip(transform(&to_model, way));
            ends.map_or(otherwise, |(from, to)| unit(std::array::from_fn(|k| (to[k] - from[k]) as f32)))
        };
        let right = direction([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let up = direction([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        let back = direction([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
        Some(Self { to_view, to_model, two_over_zoom: 2.0 / projection[0], right, up, back, is_mirrored: dot(cross(right, up), back) < 0.0 })
    }

    /// What lies on the model behind a place of the view.
    pub fn hit(&self, surface: &PaintSurface, x: f32, y: f32) -> Option<SurfaceHit> {
        self.ray(x, y).and_then(|(origin, direction)| surface.cast(origin, direction))
    }

    /// The way into the view at a place: where it begins, and its direction.
    pub(crate) fn ray(&self, x: f32, y: f32) -> Option<(V3, V3)> {
        let (x, y) = (2.0 * f64::from(x) - 1.0, 2.0 * f64::from(y) - 1.0);
        let near = transform(&self.to_model, [x, y, -1.0])?;
        let far = transform(&self.to_model, [x, y, 1.0])?;
        let way: [f64; 3] = std::array::from_fn(|k| far[k] - near[k]);
        let length = way.iter().map(|c| c * c).sum::<f64>().sqrt();
        if length == 0.0 || !length.is_finite() {
            return None;
        }
        let inv_len = 1.0 / length;
        Some((near.map(|c| c as f32), [
            (way[0] * inv_len) as f32,
            (way[1] * inv_len) as f32,
            (way[2] * inv_len) as f32,
        ]))
    }

    /// The direction on the model from `place` to the eye.
    pub fn towards_eye(&self, place: V3) -> V3 {
        let place = place.map(f64::from);
        let near = transform(&self.to_view, place).and_then(|seen| transform(&self.to_model, [seen[0], seen[1], -1.0]));
        let way = near.map_or(self.back, |near| unit(std::array::from_fn(|k| (near[k] - place[k]) as f32)));
        if dot(way, self.back) > 0.0 { way } else { self.back }
    }

    /// Where `place` is in the view, both from 0 to 1.
    pub fn seen_at(&self, place: V3) -> Option<[f32; 2]> {
        transform(&self.to_view, place.map(f64::from)).map(|[x, y, _]| [((x + 1.0) / 2.0) as f32, ((y + 1.0) / 2.0) as f32])
    }

    /// How much of the model the view shows from top to bottom at the depth of `place`.
    pub fn height_at(&self, place: V3) -> f32 {
        let m = &self.to_view;
        let [x, y, z] = place.map(f64::from);
        let depth = x * m[3] + y * m[7] + z * m[11] + m[15];
        let height = (depth.abs() * self.two_over_zoom) as f32;
        if height.is_finite() { height } else { 0.0 }
    }
}
