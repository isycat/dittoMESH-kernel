//! Skinning rebuilds a mesh from its shape at rest, so what strokes and moves changed since the last pose has to
//! reach that shape first. The skin keeps where the last pose left every vertex, and the difference to where the
//! vertex is now is brought back to rest through the inverse of what the bones did to it.

use std::borrow::Cow;
use std::sync::Arc;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::skin::SkinData;
use crate::zig_ffi::{BoneMat3x4, DualQuat, dm_zig_dqs_deform, dm_zig_lbs_deform};

const CHUNK: usize = 1024;
/// Below this determinant the bones flatten the space around a vertex, and there is no way back.
const FLAT: f32 = 1e-6;

/// What the bones did in the last pose.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Palette {
    Rest,
    Linear(Vec<BoneMat3x4>),
    Dual(Vec<DualQuat>),
}

/// Where the last pose left the vertices.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PosedShape {
    pub(crate) at: [Vec<f32>; 3],
    pub(crate) palette: Palette,
}

/// The influences of every vertex, if there are `count` of them.
pub(crate) fn influences(attrs: &AttributeStore, count: usize) -> Option<(&[[u16; 4]], &[[f32; 4]])> {
    let Some(AttrColumn::U16x4(bones)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { return None };
    let Some(AttrColumn::Vec4(weights)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) else { return None };
    (bones.len() == count && weights.len() == count).then_some((bones, weights))
}

/// The bones, with ones that do nothing for the numbers that weights name beyond them.
pub(crate) fn padded<'a, T: Copy>(bones: &'a [T], indices: &[[u16; 4]], still: T) -> Cow<'a, [T]> {
    let needed = crate::skin::max_bone_index(indices) + 1;
    if needed <= bones.len() {
        return Cow::Borrowed(bones);
    }
    let mut all = bones.to_vec();
    all.resize(needed, still);
    Cow::Owned(all)
}

enum Bones<'a> {
    Linear(Cow<'a, [BoneMat3x4]>),
    Dual(Cow<'a, [DualQuat]>),
}

impl Bones<'_> {
    /// Moves one point with the bones of each of the vertices.
    fn carry(&self, indices: &[[u16; 4]], weights: &[[f32; 4]], point: [f32; 3], out: &mut [[f32; CHUNK]; 3]) {
        let count = indices.len();
        assert!(count <= CHUNK && weights.len() == count);
        let rest = point.map(|p| [p; CHUNK]);
        let (up, mut normals) = ([0.0f32; CHUNK], [[0.0f32; CHUNK]; 3]);
        let (i, w) = (indices.as_ptr().cast::<u16>(), weights.as_ptr().cast::<f32>());
        let ([rx, ry, rz], n) = (rest.each_ref().map(|r| r.as_ptr()), up.as_ptr());
        let [ox, oy, oz] = out.each_mut().map(|o| o.as_mut_ptr());
        let [nx, ny, nz] = normals.each_mut().map(|o| o.as_mut_ptr());
        unsafe {
            match self {
                Self::Linear(b) => dm_zig_lbs_deform(rx, ry, rz, n, n, n, i, w, b.as_ptr(), ox, oy, oz, nx, ny, nz, 0, count),
                Self::Dual(b) => dm_zig_dqs_deform(rx, ry, rz, n, n, n, i, w, b.as_ptr(), ox, oy, oz, nx, ny, nz, 0, count),
            }
        }
    }
}

/// Solves `[x y z] * out = d` for the columns that the bones turned the axes into.
fn solve(x: [f32; 3], y: [f32; 3], z: [f32; 3], d: [f32; 3]) -> Option<[f32; 3]> {
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let yz = cross(y, z);
    let det = dot(x, yz);
    (det.abs() > FLAT).then(|| [dot(d, yz) / det, dot(d, cross(z, x)) / det, dot(d, cross(x, y)) / det])
}

impl SkinData {
    pub(crate) fn note_posed(&mut self, geom: &GeometryStore, palette: Palette) {
        let here = [&geom.px, &geom.py, &geom.pz];
        if let Some(posed) = self.posed.as_mut().and_then(Arc::get_mut) {
            posed.at.iter_mut().zip(here).for_each(|(kept, now)| kept.clone_from(now));
            posed.palette = palette;
        } else {
            self.posed = Some(Arc::new(PosedShape { at: here.map(Vec::clone), palette }));
        }
    }

    /// Brings what changed in the mesh since the last pose into its shape at rest. A mesh with other vertices than
    /// then gets a new one from where they are.
    pub(crate) fn take_in_edits(&mut self, geom: &GeometryStore, attrs: &AttributeStore) {
        let count = geom.vertex_count();
        let Some(posed) = self.posed.clone().filter(|_| count > 0) else { return };
        let here = [&geom.px, &geom.py, &geom.pz];
        let same_vertices = posed.at[0].len() == count && self.rest_px.len() == count;
        if same_vertices && posed.at.iter().zip(here).all(|(then, now)| then == now) {
            return;
        }
        let Some((indices, weights)) = influences(attrs, count) else { return };
        let bones = match &posed.palette {
            Palette::Rest => None,
            Palette::Linear(b) => Some(Bones::Linear(padded(b, indices, BoneMat3x4::IDENTITY))),
            Palette::Dual(b) => Some(Bones::Dual(padded(b, indices, DualQuat::IDENTITY))),
        };
        let mut rest = if same_vertices {
            [&mut self.rest_px, &mut self.rest_py, &mut self.rest_pz].map(std::mem::take)
        } else {
            here.map(Vec::clone)
        };
        let out = rest.each_mut().map(|r| r.as_mut_ptr() as usize);
        parallel_for(count.div_ceil(CHUNK), 1, |first, last| {
            let mut carried = [[[0.0f32; CHUNK]; 3]; 4];
            for chunk in first..last {
                let start = chunk * CHUNK;
                let end = (start + CHUNK).min(count);
                if same_vertices
                    && (start..end).all(|v| {
                        here[0][v] == posed.at[0][v]
                            && here[1][v] == posed.at[1][v]
                            && here[2][v] == posed.at[2][v]
                    })
                {
                    continue;
                }
                if let Some(bones) = &bones {
                    let points = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                    for (point, to) in points.into_iter().zip(&mut carried) {
                        bones.carry(&indices[start..end], &weights[start..end], point, to);
                    }
                }
                for v in start..end {
                    let now = here.map(|axis| axis[v]);
                    let origin = [0, 1, 2].map(|k| carried[0][k][v - start]);
                    let from = if same_vertices { [0, 1, 2].map(|k| posed.at[k][v]) } else { origin };
                    let moved = [0, 1, 2].map(|k| now[k] - from[k]);
                    if same_vertices && moved == [0.0; 3] {
                        continue;
                    }
                    let back = if bones.is_some() {
                        let axis = |a: usize| [0, 1, 2].map(|k| carried[a][k][v - start] - origin[k]);
                        solve(axis(1), axis(2), axis(3), moved).unwrap_or(if same_vertices { moved } else { now })
                    } else {
                        moved
                    };
                    for k in 0..3 {
                        // SAFETY: each vertex belongs to one chunk, and `rest` outlives the loop.
                        let to = unsafe { &mut *(out[k] as *mut f32).add(v) };
                        *to = if same_vertices { *to + back[k] } else { back[k] };
                    }
                }
            }
        });
        let [rx, ry, rz] = rest;
        geom.recompute_normals_for_positions(&rx, &ry, &rz, &mut self.rest_nx, &mut self.rest_ny, &mut self.rest_nz);
        (self.rest_px, self.rest_py, self.rest_pz) = (rx, ry, rz);
    }
}
