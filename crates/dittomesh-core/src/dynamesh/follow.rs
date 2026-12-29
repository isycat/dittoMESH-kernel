//! Lets the remeshed surface go on showing the old texture. Every corner gets the UV of the point
//! of the old surface it lies on, so the texture itself is not touched. A triangle that would reach
//! across a UV seam is cut along it, or it would show everything that lies between the two sides.
//!
//! This is for a remesh that runs again and again over a mesh that stays: a modifier or a geometry
//! node. The mesh keeps its layers and can still be painted. [`super::paint`] is for a remesh that
//! replaces the mesh: it makes a new layout and moves the layers to it, and leaves only quads.

use super::extract::{Surface, closest_on_triangle};
use super::paint::{CHART_ATTR, CellSet, Grid, OldSurface, Positions, TEXEL_SCALE_ATTR, cell_key, cells_around};
use super::rays::par_fill;
use super::runs::NO_TRI;
use super::transfer::{pick_column, vertex_triangles};
use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::det_hash::det_map_with_capacity;
use crate::geometry::GeometryStore;

/// How far the UV at the far end of an edge may be from where the old triangle at the near end puts
/// it, in lengths of the edge, before the edge is searched for a seam.
const BEND: f64 = 0.25;
/// A gap in the UVs smaller than this many lengths of the edge is no seam.
const GAP: f64 = 0.05;
/// Halvings of an edge to find its seam.
const STEPS: u32 = 14;
/// A cut stays this share of the edge away from its ends, so that no piece is without area.
const MARGIN: f64 = 0.05;

/// Where a seam crosses the edge from the vertex `ends[0]` to the vertex `ends[1]`.
struct Cut {
    ends: [u32; 2],
    at: f32,
    /// The UV there on the side of either end.
    uv: [[f32; 2]; 2],
}

/// The UVs of the old mesh, three corners per triangle.
fn corner_uvs(old: &GeometryStore, attrs: &AttributeStore) -> Option<Vec<[f32; 2]>> {
    if let Some(uv) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|uv| uv.len() == old.tri_count() * 3) {
        return Some(uv.to_vec());
    }
    let uv = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).filter(|uv| !uv.is_empty() && uv.len() == old.vertex_count())?;
    Some(par_fill(old.tri_indices.len(), |c| uv.get(old.tri_indices[c] as usize).copied().unwrap_or_default()))
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f64 {
    f64::from(a[0] - b[0]).hypot(f64::from(a[1] - b[1]))
}

struct Follower<'a> {
    old: OldSurface<'a>,
    old_at: Positions<'a>,
    /// The old triangle each new vertex lies on, and its UV there.
    tri: Vec<u32>,
    uv: Vec<[f32; 2]>,
}

impl Follower<'_> {
    fn triangle(&self, t: u32) -> [[f64; 3]; 3] {
        std::array::from_fn(|k| self.old_at.at(self.old.tris[t as usize * 3 + k]))
    }

    fn uv_on(&self, t: u32, weights: [f64; 3]) -> [f32; 2] {
        let uv = &self.old.uv[t as usize * 3..t as usize * 3 + 3];
        std::array::from_fn(|n| (0..3).map(|k| weights[k] * f64::from(uv[k][n])).sum::<f64>() as f32)
    }

    /// How the UV changes along a step in space on an old triangle, and at most per unit of length.
    fn step(&self, t: u32, by: [f64; 3]) -> Option<([f64; 2], f64)> {
        let [a, b, c] = self.triangle(t);
        let uv = &self.old.uv[t as usize * 3..t as usize * 3 + 3];
        let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        let (e, f): ([f64; 3], [f64; 3]) = (std::array::from_fn(|n| b[n] - a[n]), std::array::from_fn(|n| c[n] - a[n]));
        let (ee, ef, ff) = (dot(e, e), dot(e, f), dot(f, f));
        let area = ee * ff - ef * ef;
        if area <= 1e-12 * ee * ff {
            return None;
        }
        // The gradients of the weights of the second and third corner.
        let gb: [f64; 3] = std::array::from_fn(|n| (ff * e[n] - ef * f[n]) / area);
        let gc: [f64; 3] = std::array::from_fn(|n| (ee * f[n] - ef * e[n]) / area);
        let mut out = [0.0; 2];
        let mut most = 0.0;
        for n in 0..2 {
            let (du, dv) = (f64::from(uv[1][n] - uv[0][n]), f64::from(uv[2][n] - uv[0][n]));
            let gradient: [f64; 3] = std::array::from_fn(|k| gb[k] * du + gc[k] * dv);
            out[n] = dot(gradient, by);
            most += dot(gradient, gradient);
        }
        Some((out, most.sqrt()))
    }

    /// How long the edge is in the UVs, if a seam may cross it.
    fn suspect(&self, a: u32, b: u32, at: &Positions) -> Option<f64> {
        let (ta, tb) = (self.tri[a as usize], self.tri[b as usize]);
        if ta == NO_TRI || tb == NO_TRI || ta == tb {
            return None;
        }
        let (pa, pb) = (at.at(a), at.at(b));
        let by: [f64; 3] = std::array::from_fn(|n| pb[n] - pa[n]);
        let length = by.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (uva, uvb) = (self.uv[a as usize], self.uv[b as usize]);
        let Some((step, most)) = self.step(ta, by) else { return Some(distance(uva, uvb)) };
        let off = (f64::from(uva[0]) + step[0] - f64::from(uvb[0])).hypot(f64::from(uva[1]) + step[1] - f64::from(uvb[1]));
        (off > BEND * most * length + 1e-5).then_some(most * length)
    }

    /// Halves the edge towards the larger change of UV. Where the UVs are whole the change shrinks
    /// away, at a seam it stays.
    fn cut(
        &self,
        a: u32,
        b: u32,
        in_uvs: f64,
        at: &Positions,
        grid: &Grid,
        near_ids: &mut Vec<u32>,
        near: &mut Vec<(u32, [[f64; 3]; 3])>,
    ) -> Option<Cut> {
        let (pa, pb) = (at.at(a), at.at(b));
        let [lo, hi] = cells_around(&[pa, pb, pa, pb], grid.cell);
        near_ids.clear();
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    near_ids.extend_from_slice(grid.at(cell_key([x, y, z])));
                }
            }
        }
        near_ids.sort_unstable();
        near_ids.dedup();
        near.clear();
        near.extend(near_ids.iter().map(|&t| (t, self.triangle(t))));
        let uv_at = |s: f64| {
            let p: [f64; 3] = std::array::from_fn(|n| pa[n] + (pb[n] - pa[n]) * s);
            let mut best = (f64::MAX, 0, [0.0; 3]);
            for (t, corners) in near.iter() {
                let (q, weights) = closest_on_triangle(p, corners);
                let d: f64 = (0..3).map(|n| (q[n] - p[n]) * (q[n] - p[n])).sum();
                if d < best.0 {
                    best = (d, *t, weights);
                }
            }
            (best.0 < f64::MAX).then(|| self.uv_on(best.1, best.2))
        };
        let (mut from, mut to) = ((0.0, self.uv[a as usize]), (1.0, self.uv[b as usize]));
        for _ in 0..STEPS {
            let s = 0.5 * (from.0 + to.0);
            let uv = uv_at(s)?;
            if distance(from.1, uv) > distance(uv, to.1) { to = (s, uv) } else { from = (s, uv) }
        }
        if distance(from.1, to.1) <= GAP * in_uvs + 1e-5 {
            return None;
        }
        let s = 0.5 * (from.0 + to.0);
        Some(Cut { ends: [a, b], at: s.clamp(MARGIN, 1.0 - MARGIN) as f32, uv: [from.1, to.1] })
    }

    fn cuts(&self, geom: &GeometryStore, voxel: f32) -> Vec<Cut> {
        let at = Positions { px: &geom.px, py: &geom.py, pz: &geom.pz };
        const CHUNK: usize = 4096;
        let tris = &geom.tri_indices;
        let mut edges: Vec<(u32, u32, f64)> = par_fill(geom.tri_count().div_ceil(CHUNK), |chunk| {
            let mut out = Vec::new();
            for t in tris[chunk * CHUNK * 3..((chunk + 1) * CHUNK * 3).min(tris.len())].chunks_exact(3) {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    // The triangle on the other side has the edge the other way round.
                    if a < b && let Some(in_uvs) = self.suspect(a, b, &at) {
                        out.push((a, b, in_uvs));
                    }
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect();
        if edges.is_empty() {
            return Vec::new();
        }
        edges.sort_unstable_by_key(|e| (e.0, e.1));
        edges.dedup_by_key(|e| (e.0, e.1));

        let cell = f64::from(voxel);
        let mut wanted = CellSet::with_room(edges.len() * 27);
        for &(a, b, _) in &edges {
            let (pa, pb) = (at.at(a), at.at(b));
            let [lo, hi] = cells_around(&[pa, pb, pa, pb], cell);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        wanted.insert(cell_key([x, y, z]));
                    }
                }
            }
        }
        let grid = Grid::build(&self.old, cell, Some(&wanted), None);
        const CUT_CHUNK: usize = 64;
        par_fill(edges.len().div_ceil(CUT_CHUNK), |chunk| {
            let start = chunk * CUT_CHUNK;
            let end = (start + CUT_CHUNK).min(edges.len());
            let mut near_ids = Vec::new();
            let mut near = Vec::new();
            let mut out = Vec::new();
            for &(a, b, in_uvs) in &edges[start..end] {
                if let Some(c) = self.cut(a, b, in_uvs, &at, &grid, &mut near_ids, &mut near) {
                    out.push(c);
                }
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// The UV that the side of the vertex `v` has at `p`.
    fn beyond(&self, v: u32, p: [f64; 3], at: &Positions) -> [f32; 2] {
        let (from, uv) = (at.at(v), self.uv[v as usize]);
        match self.step(self.tri[v as usize], std::array::from_fn(|n| p[n] - from[n])) {
            Some((step, _)) => [uv[0] + step[0] as f32, uv[1] + step[1] as f32],
            None => uv,
        }
    }
}

/// Vertices, triangles and UVs while triangles are being cut.
struct Pieces {
    tris: Vec<u32>,
    uv: Vec<[f32; 2]>,
    face: Vec<u32>,
    /// The quad each face came from.
    quad: Vec<u32>,
}

impl Pieces {
    fn push(&mut self, corners: [(u32, [f32; 2]); 3], face: u32) {
        self.tris.extend(corners.map(|c| c.0));
        self.uv.extend(corners.map(|c| c.1));
        self.face.push(face);
    }

    fn new_face(&mut self, quad: u32) -> u32 {
        self.quad.push(quad);
        self.quad.len() as u32 - 1
    }
}

fn push_lerp(column: &mut Vec<f32>, cut: &Cut) {
    let (a, b) = (column[cut.ends[0] as usize], column[cut.ends[1] as usize]);
    column.push(a + (b - a) * cut.at);
}

/// The new vertex on a cut takes a blend of the values of the ends, or the nearer one's where they
/// cannot be blended.
fn extend_vertices(name: &str, column: &mut AttrColumn, sources: &[([u32; 2], f32)]) {
    fn blend<const N: usize>(d: &mut Vec<[f32; N]>, sources: &[([u32; 2], f32)]) {
        for ([a, b], s) in sources {
            let (a, b) = (d[*a as usize], d[*b as usize]);
            d.push(std::array::from_fn(|n| a[n] + (b[n] - a[n]) * s));
        }
    }
    fn nearer<T: Copy>(d: &mut Vec<T>, sources: &[([u32; 2], f32)]) {
        for ([a, b], s) in sources {
            d.push(d[if *s < 0.5 { *a } else { *b } as usize]);
        }
    }
    match column {
        AttrColumn::F32(d) => {
            for ([a, b], s) in sources {
                let (a, b) = (d[*a as usize], d[*b as usize]);
                d.push(a + (b - a) * s);
            }
        }
        AttrColumn::Vec2(d) => blend(d, sources),
        AttrColumn::Vec3(d) => blend(d, sources),
        AttrColumn::Vec4(d) if name != semantic::SKIN_WEIGHTS4 => blend(d, sources),
        AttrColumn::Vec4(d) => nearer(d, sources),
        AttrColumn::U32(d) => nearer(d, sources),
        AttrColumn::I32(d) => nearer(d, sources),
        AttrColumn::U8(d) => nearer(d, sources),
        AttrColumn::U16x4(d) => nearer(d, sources),
        AttrColumn::U64(d) => nearer(d, sources),
    }
}

/// Gives `geom`, the quads of `surf` as pairs of triangles, the UVs of the old mesh. False, with
/// nothing changed, if that has none.
pub(super) fn follow_uvs(
    old: &GeometryStore,
    old_attrs: &AttributeStore,
    surf: &Surface,
    geom: &mut GeometryStore,
    attrs: &mut AttributeStore,
    voxel: f32,
) -> bool {
    let Some(old_uv) = corner_uvs(old, old_attrs) else { return false };
    let (tri, bary) = vertex_triangles(surf);
    let mut follower = Follower {
        old: OldSurface { px: &old.px, py: &old.py, pz: &old.pz, tris: &old.tri_indices, uv: &old_uv, chart: None },
        old_at: Positions { px: &old.px, py: &old.py, pz: &old.pz },
        tri,
        uv: Vec::new(),
    };
    follower.uv = par_fill(follower.tri.len(), |v| match follower.tri[v] {
        NO_TRI => [0.0; 2],
        t => {
            let [b, c] = bary[v].map(f64::from);
            follower.uv_on(t, [1.0 - b - c, b, c])
        }
    });

    // The layout a painted remesh left on the old mesh does not describe this one.
    attrs.remove(AttrDomain::Face, CHART_ATTR);
    attrs.remove(AttrDomain::Mesh, TEXEL_SCALE_ATTR);
    attrs.remove(AttrDomain::Vertex, semantic::UV0);

    let cuts = follower.cuts(geom, voxel);
    let uv = if cuts.is_empty() {
        par_fill(geom.tri_indices.len(), |c| follower.uv[geom.tri_indices[c] as usize])
    } else {
        split(geom, attrs, &follower, &cuts)
    };
    attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uv));
    true
}

/// Cuts the triangles along the seams, and returns the UVs of all corners.
fn split(geom: &mut GeometryStore, attrs: &mut AttributeStore, follower: &Follower, cuts: &[Cut]) -> Vec<[f32; 2]> {
    let first = geom.vertex_count() as u32;
    let mut by_edge = det_map_with_capacity::<(u32, u32), u32>(cuts.len());
    let mut sources: Vec<([u32; 2], f32)> = Vec::with_capacity(cuts.len());
    for (i, cut) in cuts.iter().enumerate() {
        by_edge.insert((cut.ends[0], cut.ends[1]), i as u32);
        sources.push((cut.ends, cut.at));
        for column in [&mut geom.px, &mut geom.py, &mut geom.pz, &mut geom.nx, &mut geom.ny, &mut geom.nz] {
            push_lerp(column, cut);
        }
    }
    let mut touched = BitSet::new(first as usize);
    cuts.iter().for_each(|c| touched.set(c.ends[0] as usize, true));

    let quads = geom.tri_count() / 2;
    let old_tris = std::mem::take(&mut geom.tri_indices);
    let mut out = Pieces {
        tris: Vec::with_capacity(old_tris.len() + cuts.len() * 12),
        uv: Vec::with_capacity(old_tris.len() + cuts.len() * 12),
        face: Vec::with_capacity(quads * 2 + cuts.len() * 4),
        quad: Vec::with_capacity(quads + cuts.len() * 4),
    };
    // The cut on the edge from `a` to `b`: its new vertex, and the UV on the side of `a` and of `b`.
    let cut_on = |a: u32, b: u32| {
        let i = *by_edge.get(&(a.min(b), a.max(b)))?;
        let [low, high] = cuts[i as usize].uv;
        Some(if a < b { (first + i, low, high) } else { (first + i, high, low) })
    };
    for (quad, corners) in old_tris.chunks_exact(6).enumerate() {
        let quad = quad as u32;
        let plain = |v: u32| (v, follower.uv[v as usize]);
        let halves = [[corners[0], corners[1], corners[2]], [corners[3], corners[4], corners[5]]];
        let near_seam = corners.iter().any(|&v| touched.get(v as usize));
        let edges = halves.map(|t| if near_seam { std::array::from_fn(|k| cut_on(t[k], t[(k + 1) % 3])) } else { [None; 3] });
        if edges.iter().flatten().all(Option::is_none) {
            let face = out.new_face(quad);
            halves.iter().for_each(|t| out.push(t.map(plain), face));
            continue;
        }
        for (t, edges) in halves.iter().zip(&edges) {
            let count = edges.iter().flatten().count();
            // Turned so that a lone cut is on the first edge, and a lone whole edge is the second.
            let turn = match count {
                1 => (0..3).find(|&k| edges[k].is_some()).unwrap_or(0),
                2 => ((0..3).find(|&k| edges[k].is_none()).unwrap_or(0) + 2) % 3,
                _ => 0,
            };
            let [a, b, c]: [u32; 3] = std::array::from_fn(|k| t[(turn + k) % 3]);
            let [ab, bc, ca]: [Option<(u32, [f32; 2], [f32; 2])>; 3] = std::array::from_fn(|k| edges[(turn + k) % 3]);
            let mut piece = |corners: [(u32, [f32; 2]); 3]| {
                let face = out.new_face(quad);
                out.push(corners, face);
            };
            match (ab, bc, ca) {
                (Some(ab), None, None) => {
                    piece([plain(a), (ab.0, ab.1), plain(c)]);
                    piece([(ab.0, ab.2), plain(b), plain(c)]);
                }
                (Some(ab), None, Some(ca)) => {
                    piece([plain(a), (ab.0, ab.1), (ca.0, ca.2)]);
                    piece([(ab.0, ab.2), plain(b), plain(c)]);
                    piece([(ab.0, ab.2), plain(c), (ca.0, ca.1)]);
                }
                (Some(ab), Some(bc), Some(ca)) => {
                    let ids = [a, b, c].map(|v| v as usize);
                    let middle = geom.px.len() as u32;
                    for column in [&mut geom.px, &mut geom.py, &mut geom.pz, &mut geom.nx, &mut geom.ny, &mut geom.nz] {
                        column.push(ids.iter().map(|&v| column[v]).sum::<f32>() / 3.0);
                    }
                    sources.push(([a, a], 0.0));
                    let at = Positions { px: &geom.px, py: &geom.py, pz: &geom.pz };
                    let p = at.at(middle);
                    for (v, next, before) in [(a, (ab.0, ab.1), (ca.0, ca.2)), (b, (bc.0, bc.1), (ab.0, ab.2)), (c, (ca.0, ca.1), (bc.0, bc.2))] {
                        let centre = (middle, follower.beyond(v, p, &at));
                        piece([plain(v), next, centre]);
                        piece([plain(v), centre, before]);
                    }
                }
                _ => piece([plain(a), plain(b), plain(c)]),
            }
        }
    }
    geom.tri_indices = out.tris;
    geom.tri_to_face = out.face;
    geom.recompute_normals_full();
    geom.recompute_aabb();

    let (verts, faces, tris) = (geom.vertex_count(), out.quad.len(), geom.tri_count());
    // A quad has two triangles and four sides, a piece has one and three.
    let sides = faces * 2 + tris;
    for ((domain, name), column) in &mut attrs.columns {
        match domain {
            AttrDomain::Vertex if column.len() == first as usize => extend_vertices(name, column, &sources),
            AttrDomain::Face if column.len() == quads => *column = pick_column(column, &out.quad),
            _ => {}
        }
    }
    let hidden_faces = std::mem::take(&mut attrs.face_hide);
    attrs.resize_domains(verts, sides / 2, faces, sides);
    if hidden_faces.count_ones() > 0 {
        for (face, &quad) in out.quad.iter().enumerate() {
            attrs.face_hide.set(face, hidden_faces.get(quad as usize));
        }
    }
    if attrs.vert_hide.count_ones() > 0 {
        for (i, ([a, b], _)) in sources.iter().enumerate() {
            let hidden = attrs.vert_hide.get(*a as usize) && attrs.vert_hide.get(*b as usize);
            attrs.vert_hide.set(first as usize + i, hidden);
        }
    }
    out.uv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_layers::MaterialLayerStack;
    use crate::{Mesh, Modifier, primitives};

    fn with_corner_uvs(mesh: &Mesh) -> Vec<[f32; 2]> {
        corner_uvs(&mesh.geom, &mesh.attrs).expect("UVs")
    }

    /// Edges not shared by two triangles that run opposite ways.
    fn open_edges(mesh: &Mesh) -> usize {
        let mut edges = det_map_with_capacity::<(u32, u32), i32>(mesh.geom.tri_count() * 2);
        let mut both = det_map_with_capacity::<(u32, u32), u32>(mesh.geom.tri_count() * 2);
        for t in mesh.geom.tri_indices.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                *both.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        edges.values().filter(|n| **n != 0).count() + both.values().filter(|n| **n != 2).count()
    }

    /// How far, at most and in the worst hundredth, the texture shown at points of `new` belongs from
    /// there on `old`, and the share of points that show no part of the old surface.
    fn shift(old: &Mesh, new: &Mesh) -> (f64, f64, f64) {
        let (old_uv, new_uv) = (with_corner_uvs(old), with_corner_uvs(new));
        let old_at = Positions { px: &old.geom.px, py: &old.geom.py, pz: &old.geom.pz };
        let new_at = Positions { px: &new.geom.px, py: &new.geom.py, pz: &new.geom.pz };
        let mut off = Vec::new();
        let (mut beside, mut points) = (0usize, 0usize);
        for t in 0..new.geom.tri_count() {
            let p: [[f64; 3]; 3] = std::array::from_fn(|k| new_at.at(new.geom.tri_indices[t * 3 + k]));
            for w in [[0.34, 0.33, 0.33], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] {
                let at: [f64; 3] = std::array::from_fn(|n| (0..3).map(|k| w[k] * p[k][n]).sum());
                let uv: [f64; 2] = std::array::from_fn(|n| (0..3).map(|k| w[k] * f64::from(new_uv[t * 3 + k][n])).sum());
                points += 1;
                let mut best = f64::MAX;
                for (o, c) in old_uv.chunks_exact(3).enumerate() {
                    let c = c.iter().map(|c| c.map(f64::from)).collect::<Vec<_>>();
                    let area = (c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1]);
                    let v = ((uv[0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (uv[1] - c[0][1])) / area;
                    let u = ((c[1][0] - c[0][0]) * (uv[1] - c[0][1]) - (uv[0] - c[0][0]) * (c[1][1] - c[0][1])) / area;
                    if area != 0.0 && v >= -0.02 && u >= -0.02 && u + v <= 1.02 {
                        let q: [[f64; 3]; 3] = std::array::from_fn(|k| old_at.at(old.geom.tri_indices[o * 3 + k]));
                        let d: f64 = (0..3).map(|n| ((1.0 - u - v) * q[0][n] + v * q[1][n] + u * q[2][n] - at[n]).powi(2)).sum();
                        best = best.min(d.sqrt());
                    }
                }
                // The poles of a sphere are a row of teeth in its UVs, with nothing between them.
                if best == f64::MAX && at[1].abs() < 0.97 { beside += 1 } else if best < f64::MAX { off.push(best) }
            }
        }
        off.sort_by(f64::total_cmp);
        (off[off.len() - 1], off[off.len() * 99 / 100], beside as f64 / points as f64)
    }

    fn remeshed(mesh: &Mesh, voxel: f32) -> Mesh {
        let mut out = mesh.clone();
        out.voxel_remesh_following_uvs(voxel, 0);
        out
    }

    #[test]
    fn the_texture_stays_in_place_across_seams() {
        let mut boxed = primitives::make_cube(2.0);
        boxed.uv_smart_project(1.0, 0.02);
        let mut unwrapped = primitives::make_cylinder(0.7, 1.6, 24, true);
        unwrapped.uv_smart_project(1.0, 0.02);
        let shapes = [
            ("sphere", primitives::make_uv_sphere(1.0, 32, 16)),
            ("cylinder", unwrapped),
            ("cube", boxed),
        ];
        for (name, old) in shapes {
            let new = remeshed(&old, 0.11);
            let (most, usual, beside) = shift(&old, &new);
            println!("{name}: {} triangles, most {most:.4}, 99% {usual:.4}, beside {beside:.4}", new.geom.tri_count());
            assert!(new.geom.tri_count() > 1000, "{name} was not remeshed");
            assert_eq!(open_edges(&new), 0, "{name} is not closed");
            assert!(usual < 0.05, "{name}: the texture moved by {usual}");
            assert!(beside < 0.01, "{name}: {beside} of the surface shows nothing");
            assert_eq!(new.attrs.face_select.len(), new.geom.tri_to_face.iter().max().map_or(0, |f| *f as usize + 1));
        }
    }

    #[test]
    fn modifiers_after_the_remesh_keep_the_uvs() {
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 16);
        mesh.modifiers.push("Voxel Remesh", Modifier::VoxelRemesh { voxel_size: 0.11, smooth_iterations: 1 });
        mesh.modifiers.push("Smooth", Modifier::Smooth { strength: 0.2, iterations: 1 });
        let (shown, _) = mesh.evaluate_modifiers_cached();
        let (_, usual, beside) = shift(&mesh, &shown);
        assert!(usual < 0.08 && beside < 0.02, "moved by {usual}, {beside} shows nothing");
    }

    #[test]
    fn applying_moves_the_layers_and_leaves_quads() {
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 16);
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_paint_layer("paint");
        let history = stack.history_position();
        mesh.modifiers.push("Smooth", Modifier::Smooth { strength: 0.2, iterations: 1 });
        mesh.modifiers.push("Voxel Remesh", Modifier::VoxelRemesh { voxel_size: 0.11, smooth_iterations: 0 });
        let report = mesh.apply_modifiers(None, &mut [crate::SlotPaint { slot: None, stack: &mut stack }]).expect("applied").expect("remeshed");
        assert!(report.paint.transferred);
        assert!(mesh.modifiers.entries.is_empty());
        assert_ne!(stack.history_position(), history);
        assert_eq!(mesh.geom.tri_count(), mesh.attrs.face_select.len() * 2);
    }

    #[test]
    fn an_apply_that_cannot_move_the_paint_changes_nothing() {
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 16);
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_paint_layer("paint");
        let history = stack.history_position();
        mesh.modifiers.push("Voxel Remesh", Modifier::VoxelRemesh { voxel_size: 0.11, smooth_iterations: 0 });
        mesh.modifiers.push("Voxel Remesh", Modifier::VoxelRemesh { voxel_size: 5e-4, smooth_iterations: 0 });
        let before = mesh.geom.tri_indices.clone();
        assert!(mesh.apply_modifiers(None, &mut [crate::SlotPaint { slot: None, stack: &mut stack }]).is_err());
        assert_eq!(mesh.geom.tri_indices, before);
        assert_eq!(mesh.modifiers.entries.len(), 2);
        assert_eq!(stack.history_position(), history);
    }

    #[test]
    fn copied_layers_look_the_same_on_a_mesh_that_follows() {
        let mesh = primitives::make_uv_sphere(1.0, 32, 16);
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("fill", [0.8, 0.1, 0.2, 1.0], 0.0, 0.5, 0.5);
        stack.sync_uv_gutter(&mesh);
        let mut copy = stack.clone_without_history();
        copy.sync_uv_gutter(&remeshed(&mesh, 0.11));
        assert_eq!(copy.history_position(), 0);
        let pack = |stack: &mut MaterialLayerStack| {
            let mut base = vec![0u32; 256 * 256];
            let mut aorm = base.clone();
            stack.pack_dirty_pbr_argb_flipped(&mut base, &mut aorm, None, None, true);
            base
        };
        assert_eq!(pack(&mut copy), pack(&mut stack));
    }
}
