//! Texture paint through a remesh.
//!
//! A remesh throws the UV layout away, so the painted textures get a new layout and their texels
//! move to it. The paint stays in the textures: nothing is baked into the mesh.
//!
//! The new layout is made of flat charts. Each quad is seen from one of 14 fixed directions, the one
//! its smoothed normal is nearest to, and neighbours with the same direction form a chart. A chart is
//! the flat view of its quads from that direction, so texels are the same size all over the model,
//! and the texel grid of a direction is fixed in space: a texel covers the same piece of space after
//! every remesh. Where the surface keeps its direction from one remesh to the next, a texel of the
//! new layout is a texel of the old one, moved by whole texels and copied as it is. Paint blurs only
//! where it has to be resampled: at the first remesh of a model with other UVs, and where a part
//! turned to another direction.

mod sheets;

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::extract::closest_on_triangle;
use super::rays::{SendPtr, par_fill};
use super::repaint::PaintState;
use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::baked_map::BakedMap;
use crate::geometry::GeometryStore;
use crate::material_graph::{MeshMapKind, Texture};
use crate::fill_maps::{AORM_PLANE, BASE_PLANE, EMISSIVE_PLANE, FillMaps, NORMAL_PLANE, PackedPbrMaps, PackedPlane, dimmed, sample_seamless};
use crate::mask_pictures::MaskPicture;
use crate::material_layers::{MaskEffectOp, MaterialLayer, MaterialLayerKind, MaterialLayerStack, PaintChannels, ProjectionMode, SlotMaps, tri_uvs_to_atlas_px};
use crate::pool::parallel_for;
use crate::slot_part::SlotPaint;
use crate::tiled_tex::TiledTex;

pub(crate) use sheets::{Move, Sheet, move_fills, take_sharper};

/// Face attribute: the direction (1 to 14) the face's chart is seen from, 0 for none.
pub const CHART_ATTR: &str = "dyna_chart";
/// Mesh attribute: texels per unit of length in the charts.
pub const TEXEL_SCALE_ATTR: &str = "dyna_texel_scale";
/// Mesh attribute: a number that names the layout, so that a layout which differs in a few faces only
/// is known for another one.
pub(crate) const LAYOUT_ATTR: &str = "dyna_layout";

pub(super) const DIRECTIONS: usize = 14;
/// Texels kept free around each chart.
pub(super) const PAD: i32 = 4;
/// Charts smaller than this join a neighbour.
const SMALL_CHART: u32 = 16;
/// A face keeps the direction it had while its normal is within 60 degrees of it.
const KEEP_COS: f32 = 0.5;

/// What became of the texture paint in a remesh.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PaintReport {
    /// The layers were moved to the new layout.
    pub transferred: bool,
    pub charts: u32,
    /// Texels copied as they were.
    pub texels_copied: u64,
    /// Texels worked out from their neighbours in the old layout.
    pub texels_resampled: u64,
    /// Texels of the new layout over surface the old mesh did not have: they are unpainted.
    pub texels_new: u64,
    /// Texels per unit of length now, and before if the old layout was made here.
    pub texel_scale: f32,
    pub texel_scale_before: f32,
    pub ms: f32,
    /// Layout; the quads settled by the triangles they were made from; the old triangles by cell
    /// and the quads that needed them; the old texels on the surface; the textures; the stack's
    /// history. Milliseconds; zero in the browser.
    pub stage_ms: [f32; 6],
}

/// Direction `d` and the two axes of its flat view, with `u × v = d`.
fn frame(d: usize) -> [[f64; 3]; 3] {
    const S: f64 = 0.577_350_269_189_625_8;
    let dir = match d {
        0 => [1.0, 0.0, 0.0],
        1 => [-1.0, 0.0, 0.0],
        2 => [0.0, 1.0, 0.0],
        3 => [0.0, -1.0, 0.0],
        4 => [0.0, 0.0, 1.0],
        5 => [0.0, 0.0, -1.0],
        _ => {
            let b = d - 6;
            [if b & 1 == 0 { S } else { -S }, if b & 2 == 0 { S } else { -S }, if b & 4 == 0 { S } else { -S }]
        }
    };
    let up = if dir[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let mut u = cross(up, dir);
    let len = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    u = [u[0] / len, u[1] / len, u[2] / len];
    [dir, u, cross(dir, u)]
}

pub(super) fn frames() -> [[[f64; 3]; 3]; DIRECTIONS] {
    std::array::from_fn(frame)
}

#[inline]
pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The new UV layout.
pub struct Layout {
    /// Six corners per quad, in the order of its two triangles.
    pub uv: Vec<[f32; 2]>,
    /// Direction of each quad, 1 to 14.
    pub dir: Vec<u8>,
    pub quad_chart: Vec<u32>,
    /// Per chart: its direction (0 to 13) and what to add to a texel of its direction's grid to get
    /// the texel in the texture.
    pub charts: Vec<(u8, [i32; 2])>,
    /// Texels per unit of length.
    pub scale: f32,
    pub size: (u32, u32),
}

pub(super) struct Positions<'a> {
    pub(super) px: &'a [f32],
    pub(super) py: &'a [f32],
    pub(super) pz: &'a [f32],
}

impl Positions<'_> {
    #[inline]
    pub(super) fn at(&self, v: u32) -> [f64; 3] {
        let v = v as usize;
        [self.px[v] as f64, self.py[v] as f64, self.pz[v] as f64]
    }
}

pub(super) fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// Packs rectangles into a `w × h` texture, lowest free place first. `None` when they do not fit.
fn pack(sizes: &[[i32; 2]], w: i32, h: i32) -> Option<Vec<[i32; 2]>> {
    let mut order: Vec<u32> = (0..sizes.len() as u32).collect();
    order.sort_unstable_by_key(|&c| (std::cmp::Reverse(sizes[c as usize][1]), std::cmp::Reverse(sizes[c as usize][0]), c));
    // The skyline: (x, width, height) from left to right.
    let mut sky: Vec<[i32; 3]> = vec![[0, w, 0]];
    let mut next: Vec<[i32; 3]> = Vec::new();
    let mut out = vec![[0; 2]; sizes.len()];
    for &c in &order {
        let [rw, rh] = sizes[c as usize];
        if rw > w || rh > h {
            return None;
        }
        let mut best: Option<(i32, i32, usize)> = None;
        let mut best_y = i32::MAX;
        for start in 0..sky.len() {
            let x = sky[start][0];
            if x + rw > w {
                break;
            }
            let (mut y, mut covered, mut at) = (0, 0, start);
            while covered < rw && at < sky.len() {
                y = y.max(sky[at][2]);
                if y >= best_y || y + rh > h {
                    break;
                }
                covered += sky[at][1];
                at += 1;
            }
            if covered >= rw && y < best_y && y + rh <= h {
                best = Some((y, x, start));
                best_y = y;
            }
        }
        let (y, x, start) = best?;
        out[c as usize] = [x, y];
        // Replace the covered part of the skyline by the top of the rectangle.
        let end = x + rw;
        next.clear();
        next.extend_from_slice(&sky[..start]);
        next.push([x, rw, y + rh]);
        for seg in &sky[start..] {
            let seg_end = seg[0] + seg[1];
            if seg_end > end {
                let from = seg[0].max(end);
                next.push([from, seg_end - from, seg[2]]);
            }
        }
        std::mem::swap(&mut sky, &mut next);
    }
    Some(out)
}

/// Which direction each quad is seen from, its normal, and per edge the quad on the other side.
pub(super) struct Facing {
    /// 0 to 13.
    pub dir: Vec<u8>,
    pub normal: Vec<[f32; 3]>,
    pub across: Vec<[u32; 4]>,
}

fn directions32() -> [[f32; 3]; DIRECTIONS] {
    frames().map(|f| f[0].map(|x| x as f32))
}

/// Chooses the directions. `prior` is the direction each quad's surface had before (1 to 14, 0 for
/// none), and quads that are `fixed` keep it whatever they look like.
pub(super) fn facing(pos: &Positions, nv: usize, quads: &[[u32; 4]], prior: Option<&[u8]>, fixed: &[bool]) -> Facing {
    let nq = quads.len();
    let dirs32 = directions32();
    // Normals of the quads, then smoothed so that bumps do not shred the charts.
    let normalize = |n: [f32; 3]| {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 0.0 { [n[0] / len, n[1] / len, n[2] / len] } else { [0.0; 3] }
    };
    let face_normal: Vec<[f32; 3]> = par_fill(nq, |q| {
        let [a, b, c, d] = quads[q].map(|v| pos.at(v));
        let (e, f) = ([c[0] - a[0], c[1] - a[1], c[2] - a[2]], [d[0] - b[0], d[1] - b[1], d[2] - b[2]]);
        normalize([(e[1] * f[2] - e[2] * f[1]) as f32, (e[2] * f[0] - e[0] * f[2]) as f32, (e[0] * f[1] - e[1] * f[0]) as f32])
    });
    // The quads around each vertex.
    let mut first = vec![0u32; nv + 1];
    for quad in quads {
        for &v in quad {
            first[v as usize + 1] += 1;
        }
    }
    for v in 0..nv {
        first[v + 1] += first[v];
    }
    let mut around = vec![0u32; nq * 4];
    let mut fill = first.clone();
    for (q, quad) in quads.iter().enumerate() {
        for &v in quad {
            around[fill[v as usize] as usize] = q as u32;
            fill[v as usize] += 1;
        }
    }
    drop(fill);
    let mut smooth = face_normal.clone();
    let mut smooth_next: Vec<[f32; 3]> = Vec::with_capacity(nq);
    let mut at_vertex: Vec<[f32; 3]> = Vec::with_capacity(nv);
    for _ in 0..8 {
        let av_p = at_vertex.as_mut_ptr() as usize;
        let smooth_ref = &smooth;
        let first_ref = &first;
        let around_ref = &around;
        parallel_for(nv, 4096, |beg, end| unsafe {
            let dst = av_p as *mut [f32; 3];
            for v in beg..end {
                let mut n = [0.0f32; 3];
                for &q in &around_ref[first_ref[v] as usize..first_ref[v + 1] as usize] {
                    let a = smooth_ref[q as usize];
                    n = [n[0] + a[0], n[1] + a[1], n[2] + a[2]];
                }
                *dst.add(v) = n;
            }
        });
        unsafe { at_vertex.set_len(nv); }
        let sn_p = smooth_next.as_mut_ptr() as usize;
        let av_ref = &at_vertex;
        parallel_for(nq, 4096, |beg, end| unsafe {
            let dst = sn_p as *mut [f32; 3];
            for q in beg..end {
                let mut n = [0.0f32; 3];
                for &v in &quads[q] {
                    let a = av_ref[v as usize];
                    n = [n[0] + a[0], n[1] + a[1], n[2] + a[2]];
                }
                *dst.add(q) = normalize(n);
            }
        });
        unsafe { smooth_next.set_len(nq); }
        std::mem::swap(&mut smooth, &mut smooth_next);
    }
    let toward = |n: [f32; 3], d: usize| n[0] * dirs32[d][0] + n[1] * dirs32[d][1] + n[2] * dirs32[d][2];
    let dir: Vec<u8> = par_fill(nq, |q| {
        if fixed.get(q) == Some(&true) {
            return prior.map_or(0, |p| p[q] - 1);
        }
        let n = smooth[q];
        if let Some(p) = prior.and_then(|p| p.get(q)).copied().filter(|&p| p >= 1 && p as usize <= DIRECTIONS) {
            if toward(n, p as usize - 1) >= KEEP_COS && toward(face_normal[q], p as usize - 1) > 0.2 {
                return p - 1;
            }
        }
        let mut best = 0;
        let mut best_dot = toward(n, 0);
        for d in 1..DIRECTIONS {
            let dt = toward(n, d);
            if dt > best_dot {
                best_dot = dt;
                best = d;
            }
        }
        best as u8
    });

    // Per quad edge, the quad on its other side.
    let across: Vec<[u32; 4]> = par_fill(nq, |q| {
        std::array::from_fn(|k| {
            let (a, b) = (quads[q][k], quads[q][(k + 1) & 3]);
            around[first[a as usize] as usize..first[a as usize + 1] as usize]
                .iter()
                .copied()
                .find(|&r| r as usize != q && quads[r as usize].contains(&b))
                .unwrap_or(u32::MAX)
        })
    });
    drop(around);
    Facing { dir, normal: face_normal, across }
}

/// Joins neighbours that face the same way into charts, after giving small charts the direction of a
/// neighbour. Returns a forest: quads with the same [`find`] are one chart.
pub(super) fn join_charts(facing: &mut Facing, fixed: &[bool]) -> Vec<u32> {
    let Facing { dir, normal, across } = facing;
    let nq = dir.len();
    let dirs32 = directions32();
    let toward = |n: [f32; 3], d: usize| n[0] * dirs32[d][0] + n[1] * dirs32[d][1] + n[2] * dirs32[d][2];
    let mut parent: Vec<u32> = (0..nq as u32).collect();
    let join = |parent: &mut [u32], dir: &[u8]| {
        for q in 0..nq {
            for r in across[q] {
                if r != u32::MAX && (r as usize) > q && dir[r as usize] == dir[q] {
                    let (a, b) = (find(parent, q as u32), find(parent, r));
                    if a != b {
                        parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
    };
    join(&mut parent, dir);
    // Small charts join the neighbour they share the longest border with, if every quad of theirs
    // can be seen from that neighbour's direction.
    for _ in 0..3 {
        let mut count = vec![0u32; nq];
        for q in 0..nq as u32 {
            // What lies beyond the fixed quads is not known here, so their charts never count as small.
            count[find(&mut parent, q) as usize] += if fixed.get(q as usize) == Some(&true) { SMALL_CHART } else { 1 };
        }
        let mut borders: Vec<(u32, u32)> = Vec::new();
        let mut members: Vec<(u32, u32)> = Vec::new();
        for q in 0..nq {
            let a = find(&mut parent, q as u32);
            if count[a as usize] >= SMALL_CHART {
                continue;
            }
            members.push((a, q as u32));
            for r in across[q] {
                if r != u32::MAX {
                    let b = find(&mut parent, r);
                    if b != a {
                        borders.push((a, b));
                    }
                }
            }
        }
        if borders.is_empty() {
            break;
        }
        borders.sort_unstable();
        members.sort_unstable();
        let mut changed = false;
        let (mut at, mut m) = (0, 0);
        while at < borders.len() {
            let small = borders[at].0;
            // The neighbour with the most shared edges.
            let (mut best, mut best_n) = (u32::MAX, 0);
            while at < borders.len() && borders[at].0 == small {
                let other = borders[at].1;
                let mut n = 0;
                while at < borders.len() && borders[at] == (small, other) {
                    n += 1;
                    at += 1;
                }
                if n > best_n {
                    (best, best_n) = (other, n);
                }
            }
            while m < members.len() && members[m].0 < small {
                m += 1;
            }
            let mine = &members[m..m + members[m..].iter().take_while(|x| x.0 == small).count()];
            let to = dir[best as usize];
            if to != dir[small as usize] && mine.iter().all(|&(_, q)| toward(normal[q as usize], to as usize) > 0.2) {
                for &(_, q) in mine {
                    dir[q as usize] = to;
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
        join(&mut parent, dir);
    }
    parent
}

/// Lays the quads out as flat charts in a `size` texture. `prior` is the direction each quad's
/// surface had before (0 for none) and `prior_scale` the texels per unit it had; both are kept
/// where they still fit, which is what lets texels be copied.
pub fn layout(
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    quads: &[[u32; 4]],
    prior: Option<&[u8]>,
    prior_scale: Option<f32>,
    size: (u32, u32),
) -> Option<Layout> {
    let (nv, nq) = (px.len(), quads.len());
    if nq == 0 || size.0 < 16 || size.1 < 16 {
        return None;
    }
    let pos = Positions { px, py, pz };
    let frames = frames();
    let mut facing = facing(&pos, nv, quads, prior, &[]);
    let mut parent = join_charts(&mut facing, &[]);
    let mut dir = facing.dir;

    // Number the charts in the order of their first quad.
    let mut chart_of_root = vec![u32::MAX; nq];
    let mut quad_chart = vec![0u32; nq];
    let mut chart_dir: Vec<u8> = Vec::new();
    for q in 0..nq {
        let root = find(&mut parent, q as u32) as usize;
        if chart_of_root[root] == u32::MAX {
            chart_of_root[root] = chart_dir.len() as u32;
            chart_dir.push(dir[q]);
        }
        quad_chart[q] = chart_of_root[root];
    }
    drop(chart_of_root);
    let nc = chart_dir.len();

    // What each chart spans in the flat view of its direction, in units of length.
    let mut span = vec![[f64::MAX, f64::MAX, f64::MIN, f64::MIN]; nc];
    let mut area = 0.0f64;
    for (q, quad) in quads.iter().enumerate() {
        let c = quad_chart[q] as usize;
        let f = &frames[chart_dir[c] as usize];
        for &v in quad {
            let p = pos.at(v);
            let (u, v) = (dot(p, f[1]), dot(p, f[2]));
            let s = &mut span[c];
            *s = [s[0].min(u), s[1].min(v), s[2].max(u), s[3].max(v)];
        }
    }
    for s in &span {
        area += (s[2] - s[0]).max(1e-12) * (s[3] - s[1]).max(1e-12);
    }

    let (w, h) = (size.0 as i32, size.1 as i32);
    let sizes_at = |scale: f64| -> Vec<[i32; 2]> {
        span.iter()
            .map(|s| {
                [
                    ((s[2] * scale).floor() - (s[0] * scale).floor()) as i32 + 1 + 2 * PAD,
                    ((s[3] * scale).floor() - (s[1] * scale).floor()) as i32 + 1 + 2 * PAD,
                ]
            })
            .collect()
    };
    // The scale the model had is kept while it fits. Otherwise the largest that fits.
    let mut chosen: Option<(f32, Vec<[i32; 2]>)> = None;
    if let Some(s) = prior_scale.filter(|s| s.is_finite() && *s > 0.0) {
        chosen = pack(&sizes_at(s as f64), w, h).map(|p| (s, p));
    }
    if chosen.is_none() {
        let mut scale = ((w as f64 * h as f64) / area).sqrt();
        if let Some(s) = prior_scale.filter(|s| s.is_finite() && *s > 0.0) {
            scale = scale.min(s as f64);
        }
        for _ in 0..400 {
            let s = scale as f32;
            if let Some(p) = pack(&sizes_at(s as f64), w, h) {
                chosen = Some((s, p));
                break;
            }
            scale *= 0.96;
        }
    }
    let (scale, places) = chosen?;
    let s = scale as f64;
    let charts: Vec<(u8, [i32; 2])> = (0..nc)
        .map(|c| {
            (chart_dir[c], [places[c][0] + PAD - (span[c][0] * s).floor() as i32, places[c][1] + PAD - (span[c][1] * s).floor() as i32])
        })
        .collect();

    let charts_ref = &charts;
    let quad_chart_ref = &quad_chart;
    let (inv_w, inv_h) = (1.0 / w as f64, 1.0 / h as f64);
    let uv_of = |q: usize, v: u32| -> [f32; 2] {
        let (d, origin) = charts_ref[quad_chart_ref[q] as usize];
        let f = &frames[d as usize];
        let p = pos.at(v);
        [((dot(p, f[1]) * s + origin[0] as f64) * inv_w) as f32, ((dot(p, f[2]) * s + origin[1] as f64) * inv_h) as f32]
    };
    let mut uv: Vec<[f32; 2]> = Vec::with_capacity(nq * 6);
    let uv_p = uv.as_mut_ptr() as usize;
    parallel_for(nq, 4096, |beg, end| unsafe {
        let dst = uv_p as *mut [f32; 2];
        for q in beg..end {
            let c = quads[q].map(|v| uv_of(q, v));
            let base = q * 6;
            *dst.add(base) = c[0];
            *dst.add(base + 1) = c[1];
            *dst.add(base + 2) = c[2];
            *dst.add(base + 3) = c[0];
            *dst.add(base + 4) = c[2];
            *dst.add(base + 5) = c[3];
        }
    });
    // SAFETY: `parallel_for` wrote all `nq * 6` corner UVs.
    unsafe { uv.set_len(nq * 6); }
    for d in dir.iter_mut() {
        *d += 1;
    }
    Some(Layout { uv, dir, quad_chart, charts, scale, size })
}

/// The old surface and its UVs.
pub struct OldSurface<'a> {
    pub px: &'a [f32],
    pub py: &'a [f32],
    pub pz: &'a [f32],
    pub tris: &'a [u32],
    /// Three corners per triangle.
    pub uv: &'a [[f32; 2]],
    /// Direction of each triangle's chart (1 to 14) if the layout was made here, with its scale.
    pub chart: Option<(&'a [u8], &'a [u32], f32)>,
}

/// Old triangles by the cell of a grid they pass through.
pub(super) struct Grid {
    pub(super) cell: f64,
    start: Vec<u32>,
    tris: Vec<u32>,
    keys: Vec<u64>,
    table: Vec<u32>,
    shift: u32,
}

#[inline]
pub(super) fn cell_key(c: [i64; 3]) -> u64 {
    const OFF: i64 = 1 << 20;
    (((c[0] + OFF) as u64) << 42) | (((c[1] + OFF) as u64) << 21) | ((c[2] + OFF) as u64)
}

/// The cells within half a cell of a quad.
pub(super) fn cells_around(world: &[[f64; 3]; 4], cell: f64) -> [[i64; 3]; 2] {
    [
        std::array::from_fn(|a| ((world.iter().map(|p| p[a]).fold(f64::MAX, f64::min)) / cell - 0.5).floor() as i64),
        std::array::from_fn(|a| ((world.iter().map(|p| p[a]).fold(f64::MIN, f64::max)) / cell + 0.5).floor() as i64),
    ]
}

/// A set of cells.
pub(super) struct CellSet {
    table: Vec<u64>,
    shift: u32,
}

impl CellSet {
    pub(super) fn with_room(n: usize) -> Self {
        let bits = (n.max(8) * 2).next_power_of_two().trailing_zeros();
        Self { table: vec![u64::MAX; 1 << bits], shift: 64 - bits }
    }

    pub(super) fn insert(&mut self, key: u64) {
        let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize;
        while self.table[at] != u64::MAX && self.table[at] != key {
            at = (at + 1) & (self.table.len() - 1);
        }
        self.table[at] = key;
    }

    #[inline]
    fn has(&self, key: u64) -> bool {
        let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize;
        loop {
            if self.table[at] == key {
                return true;
            }
            if self.table[at] == u64::MAX {
                return false;
            }
            at = (at + 1) & (self.table.len() - 1);
        }
    }
}

impl Grid {
    /// The old triangles, all or `only` some, by cell, for all cells or only the `wanted` ones.
    pub(super) fn build(old: &OldSurface, cell: f64, wanted: Option<&CellSet>, only: Option<&[u32]>) -> Self {
        let nt = only.map_or(old.tris.len() / 3, <[u32]>::len);
        let pos = Positions { px: old.px, py: old.py, pz: old.pz };
        const CHUNK: usize = 8192;
        let inv_cell = 1.0 / cell;
        let chunks: Vec<Vec<(u64, u32)>> = par_fill(nt.div_ceil(CHUNK), |chunk| {
            let mut out = Vec::new();
            for t in (chunk * CHUNK..((chunk + 1) * CHUNK).min(nt)).map(|n| only.map_or(n, |only| only[n] as usize)) {
                let p: [[f64; 3]; 3] = std::array::from_fn(|k| pos.at(old.tris[t * 3 + k]).map(|x| x * inv_cell));
                if !p.iter().flatten().all(|x| x.is_finite() && x.abs() < 1e6) {
                    continue;
                }
                triangle_cells(&p, |c| {
                    let key = cell_key(c);
                    if wanted.is_none_or(|w| w.has(key)) {
                        out.push((key, t as u32));
                    }
                });
            }
            out
        });
        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(chunks.iter().map(Vec::len).sum());
        chunks.into_iter().for_each(|c| entries.extend(c));
        entries.sort_unstable();
        entries.dedup();
        let mut keys = Vec::new();
        let mut start = Vec::new();
        for (i, e) in entries.iter().enumerate() {
            if i == 0 || entries[i - 1].0 != e.0 {
                keys.push(e.0);
                start.push(i as u32);
            }
        }
        start.push(entries.len() as u32);
        let bits = (keys.len().max(1) * 2).next_power_of_two().trailing_zeros().max(4);
        let mut table = vec![u32::MAX; 1 << bits];
        let shift = 64 - bits;
        for (i, &k) in keys.iter().enumerate() {
            let mut at = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize;
            while table[at] != u32::MAX {
                at = (at + 1) & (table.len() - 1);
            }
            table[at] = i as u32;
        }
        Self { cell, start, tris: entries.into_iter().map(|e| e.1).collect(), keys, table, shift }
    }

    #[inline]
    pub(super) fn at(&self, key: u64) -> &[u32] {
        let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize;
        loop {
            let i = self.table[at];
            if i == u32::MAX {
                return &[];
            }
            if self.keys[i as usize] == key {
                return &self.tris[self.start[i as usize] as usize..self.start[i as usize + 1] as usize];
            }
            at = (at + 1) & (self.table.len() - 1);
        }
    }
}

/// The grid cells a triangle passes through, and a few beside them. `p` is in cells.
fn triangle_cells(p: &[[f64; 3]; 3], mut emit: impl FnMut([i64; 3])) {
    let lo: [f64; 3] = std::array::from_fn(|a| p[0][a].min(p[1][a]).min(p[2][a]));
    let hi: [f64; 3] = std::array::from_fn(|a| p[0][a].max(p[1][a]).max(p[2][a]));
    let (e1, e2) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let a = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() { 0 } else if n[1].abs() >= n[2].abs() { 1 } else { 2 };
    if n[a] == 0.0 {
        return;
    }
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let o = n[a].signum();
    // Per edge, a function that is positive inside the triangle in the (u, v) view.
    // Pre-fold the positive cell corner offset into c_max so each cell test is two FMAs.
    let edges: [[f64; 3]; 3] = std::array::from_fn(|k| {
        let (s, e) = (p[k], p[(k + 1) % 3]);
        let (ca, cb) = (-o * (e[v] - s[v]), o * (e[u] - s[u]));
        let c0 = -(ca * s[u] + cb * s[v]) + ca.max(0.0) + cb.max(0.0);
        [ca, cb, c0]
    });
    let inv_na = 1.0 / n[a];
    let half = 0.5 * (n[u].abs() + n[v].abs()) * inv_na.abs();
    let ku = n[u] * inv_na;
    let kv = n[v] * inv_na;
    let base_mid = p[0][a] + ku * p[0][u] + kv * p[0][v];
    let cv_lo = lo[v].floor() as i64;
    let cv_hi = hi[v].floor() as i64;
    for cu in lo[u].floor() as i64..=hi[u].floor() as i64 {
        let cuf = cu as f64;
        let e0_u = edges[0][2] + edges[0][0] * cuf;
        let e1_u = edges[1][2] + edges[1][0] * cuf;
        let e2_u = edges[2][2] + edges[2][0] * cuf;
        let mid_u = base_mid - ku * (cuf + 0.5);
        for cv in cv_lo..=cv_hi {
            let cvf = cv as f64;
            if e0_u + edges[0][1] * cvf < 0.0 || e1_u + edges[1][1] * cvf < 0.0 || e2_u + edges[2][1] * cvf < 0.0 {
                continue;
            }
            let mid = mid_u - kv * (cvf + 0.5);
            let (from, to) = ((mid - half).max(lo[a]).floor() as i64, (mid + half).min(hi[a]).floor() as i64);
            for ca in from..=to {
                let mut c = [0i64; 3];
                (c[a], c[u], c[v]) = (ca, cu, cv);
                emit(c);
            }
        }
    }
}

/// An old triangle near the quad being filled.
struct Candidate {
    tri: u32,
    a: [f64; 3],
    /// Unit normal.
    n: [f64; 3],
    /// Gradients of the weights of the second and third corner.
    g: [[f64; 3]; 2],
    p: [[f64; 3]; 3],
    /// In the texel grid of the new chart's direction, when the triangle's own chart has the same
    /// direction and scale: its corners, pre-scaled edge vectors `(edge / area)`, their depth,
    /// and what to add to a texel of the grid to get the texel of the old texture.
    flat: Option<([[f64; 2]; 3], [[f64; 2]; 3], [f64; 3], [i32; 2])>,
}

/// Precomputed edge function matching exact shared-edge tie-breaking.
#[derive(Clone, Copy)]
struct EdgeEq {
    lo: [f64; 2],
    dx: f64,
    dy: f64,
    inv_dy: f64,
    forward: bool,
    tie_left: bool,
}

impl EdgeEq {
    #[inline]
    fn new(p: [f64; 2], q: [f64; 2]) -> Self {
        let forward = (p[0], p[1]) <= (q[0], q[1]);
        let (lo, hi) = if forward { (p, q) } else { (q, p) };
        let (dx, dy) = (hi[0] - lo[0], hi[1] - lo[1]);
        let inv_dy = if dy != 0.0 { 1.0 / dy } else { 0.0 };
        let tie_left = if dy != 0.0 { dy < 0.0 } else { dx > 0.0 };
        Self { lo, dx, dy, inv_dy, forward, tie_left }
    }

    #[inline(always)]
    fn row_base(self, cy: f64) -> f64 {
        self.dx * (cy - self.lo[1])
    }

    #[inline(always)]
    fn clip_cx(self, row_base: f64, cx_lo: &mut f64, cx_hi: &mut f64) -> bool {
        if self.dy == 0.0 {
            let left = if row_base != 0.0 { row_base > 0.0 } else { self.tie_left };
            return if self.forward { left } else { !left };
        }
        let cross = self.lo[0] + row_base * self.inv_dy;
        // `forward` wants `dy * (cx - lo[0]) <= row_base`; `!forward` wants `>=`.
        if (self.dy > 0.0) == self.forward {
            *cx_hi = cx_hi.min(cross);
        } else {
            *cx_lo = cx_lo.max(cross);
        }
        true
    }

    #[inline(always)]
    fn eval(self, row_base: f64, cx: f64) -> (f64, bool) {
        let v = row_base - self.dy * (cx - self.lo[0]);
        let left = if v != 0.0 { v > 0.0 } else { self.tie_left };
        if self.forward { (v, left) } else { (-v, !left) }
    }
}

/// Visits the texel centres inside the triangle with their weights on its corners.
pub(super) fn raster(t: [[f64; 2]; 3], bounds: (i32, i32), mut visit: impl FnMut(i32, i32, [f64; 3])) {
    let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]);
    if area == 0.0 || !area.is_finite() {
        return;
    }
    // Counter-clockwise, remembering which corner is which.
    let (t, order) = if area > 0.0 { (t, [0, 1, 2]) } else { ([t[0], t[2], t[1]], [0, 2, 1]) };
    let lo = |a: usize| t[0][a].min(t[1][a]).min(t[2][a]);
    let hi = |a: usize| t[0][a].max(t[1][a]).max(t[2][a]);
    let (x0, x1) = (((lo(0) - 0.5).ceil() as i32).max(0), ((hi(0) - 0.5).floor() as i32).min(bounds.0 - 1));
    let (y0, y1) = (((lo(1) - 0.5).ceil() as i32).max(0), ((hi(1) - 0.5).floor() as i32).min(bounds.1 - 1));
    if x0 > x1 || y0 > y1 {
        return;
    }
    let eq0 = EdgeEq::new(t[1], t[2]);
    let eq1 = EdgeEq::new(t[2], t[0]);
    let eq2 = EdgeEq::new(t[0], t[1]);
    let clip_rows = x1 - x0 >= 8;
    for y in y0..=y1 {
        let cy = y as f64 + 0.5;
        let rb0 = eq0.row_base(cy);
        let rb1 = eq1.row_base(cy);
        let rb2 = eq2.row_base(cy);
        let (rx0, rx1) = if clip_rows {
            let mut cx_lo = x0 as f64 + 0.5;
            let mut cx_hi = x1 as f64 + 0.5;
            if !eq0.clip_cx(rb0, &mut cx_lo, &mut cx_hi)
                || !eq1.clip_cx(rb1, &mut cx_lo, &mut cx_hi)
                || !eq2.clip_cx(rb2, &mut cx_lo, &mut cx_hi)
                || cx_lo > cx_hi + 1e-9
            {
                continue;
            }
            (
                ((cx_lo - 0.5).floor() as i32 - 1).max(x0),
                ((cx_hi - 0.5).ceil() as i32 + 1).min(x1),
            )
        } else {
            (x0, x1)
        };
        for x in rx0..=rx1 {
            let cx = x as f64 + 0.5;
            let (e0, in0) = eq0.eval(rb0, cx);
            if !in0 {
                continue;
            }
            let (e1, in1) = eq1.eval(rb1, cx);
            if !in1 {
                continue;
            }
            let (e2, in2) = eq2.eval(rb2, cx);
            if in2 {
                let inv_sum = 1.0 / (e0 + e1 + e2);
                let mut w = [0.0; 3];
                (w[order[0]], w[order[1]], w[order[2]]) = (e0 * inv_sum, e1 * inv_sum, e2 * inv_sum);
                visit(x, y, w);
            }
        }
    }
}

/// A pair of numbers for each texel, in 64 × 64 tiles, of the whole texture or of some tiles.
pub(super) struct TexelMap {
    cols: usize,
    /// Where the texels of each tile start in `texels`, in tiles.
    slot: Vec<u32>,
    pub tiles: Vec<u32>,
    texels: Vec<[f32; 2]>,
}

/// In a [`TexelMap`] of sources: a texel that nothing covers any more.
pub(super) const VACATED: [f32; 2] = [f32::INFINITY; 2];

impl TexelMap {
    const SIDE: usize = 1 << TILE_SHIFT;

    /// The given tiles, with NaN all over.
    pub fn of_tiles(size: (u32, u32), tiles: Vec<u32>) -> Self {
        let cols = (size.0 as usize).div_ceil(Self::SIDE);
        let mut slot = vec![u32::MAX; cols * (size.1 as usize).div_ceil(Self::SIDE)];
        tiles.iter().enumerate().for_each(|(n, &tile)| slot[tile as usize] = n as u32);
        let texels = vec![[f32::NAN; 2]; tiles.len() << (2 * TILE_SHIFT)];
        Self { cols, slot, tiles, texels }
    }

    fn whole(size: (u32, u32)) -> Self {
        let tiles = size.0.div_ceil(1 << TILE_SHIFT) * size.1.div_ceil(1 << TILE_SHIFT);
        Self::of_tiles(size, (0..tiles).collect())
    }

    /// Where the tile containing `(x, y)` starts in `texels`, if it is kept.
    #[inline(always)]
    fn tile_base(&self, x: usize, y: usize) -> Option<usize> {
        let slot = self.slot[(y >> TILE_SHIFT) * self.cols + (x >> TILE_SHIFT)];
        (slot != u32::MAX).then(|| (slot as usize) << (2 * TILE_SHIFT))
    }

    /// The kept tile containing `(x, y)`, row by row (`SIDE * SIDE` texels).
    #[inline(always)]
    fn tile_slice(&self, x: usize, y: usize) -> Option<&[[f32; 2]]> {
        let base = self.tile_base(x, y)?;
        Some(&self.texels[base..base + (1 << (2 * TILE_SHIFT))])
    }

    /// Where the texel is kept, if its tile is.
    #[inline(always)]
    fn index(&self, x: usize, y: usize) -> Option<usize> {
        let slot = self.slot[(y >> TILE_SHIFT) * self.cols + (x >> TILE_SHIFT)];
        (slot != u32::MAX).then(|| (slot as usize) << (2 * TILE_SHIFT) | (y & (Self::SIDE - 1)) << TILE_SHIFT | (x & (Self::SIDE - 1)))
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> [f32; 2] {
        self.index(x, y).map_or([f32::NAN; 2], |i| self.texels[i])
    }

    /// `len` texels of a row, all in one kept tile.
    #[inline]
    fn row(&self, x: usize, y: usize, len: usize) -> &[[f32; 2]] {
        self.index(x, y).map_or(&[], |i| &self.texels[i..i + len])
    }

    /// The texels of all kept tiles, tile after tile.
    pub fn tile_mut_all(&mut self) -> &mut [[f32; 2]] {
        &mut self.texels
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, value: [f32; 2]) {
        if let Some(i) = self.index(x, y) {
            self.texels[i] = value;
        }
    }

    /// The texels of the `n`th kept tile, row by row.
    pub fn tile_mut(&mut self, n: usize) -> &mut [[f32; 2]] {
        &mut self.texels[n << (2 * TILE_SHIFT)..(n + 1) << (2 * TILE_SHIFT)]
    }
}

/// Where each texel of the new layout comes from in the old one.
pub struct Remap {
    pub size: (u32, u32),
    /// Of the old texture. A remesh does not change it.
    old_size: (u32, u32),
    /// Position in the old texture, in texels, of each texel of the new one. A position at the very
    /// centre of a texel is a copy. NaN where the new layout has no surface or the old mesh had none.
    src: TexelMap,
    /// Only the tiles of `src` change, and in them only the texels that have a source or were
    /// [`VACATED`]. Holds the tiles of the old texture that are read.
    part: Option<Vec<bool>>,
    /// How the directions in a normal map turn on the way, for each texel of `src`: see [`Turn`].
    /// Empty when nothing needs it.
    turns: Vec<u32>,
    /// The material slot that each texel of `src` comes from. Empty when nothing needs it.
    slots: Vec<u32>,
    /// The texels of the old texture that lay on the old surface.
    old_inside: Vec<u64>,
    /// The 64 × 64 tiles of the old texture that lay on the old surface whole.
    whole_tiles: Vec<bool>,
    /// See [`Self::reads`].
    read: OnceLock<Vec<Vec<u32>>>,
    pub copied: u64,
    pub resampled: u64,
    pub unmatched: u64,
    /// The old texels on the surface, the quads settled by the triangles they were made from, the
    /// old triangles by cell and the quads that needed them. Milliseconds.
    pub stage_ms: [f32; 3],
}

const TILE_SHIFT: u32 = crate::paint_tile_engine::DIRTY_TILE_SHIFT;

/// How the tangent frame turns between two layouts, packed: cosine and sine in 16 bits each, the last
/// bit of the sine for UVs that were mirrored.
#[derive(Clone, Copy)]
struct Turn {
    cos: f32,
    sin: f32,
    mirrored: bool,
}

impl Turn {
    /// The packed turn that changes nothing.
    const NONE: u32 = 0x7FFF_0000;

    fn pack(self) -> u32 {
        let short = |c: f32| (c.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
        short(self.cos) << 16 | (short(self.sin) & !1) | u32::from(self.mirrored)
    }

    #[inline]
    fn unpack(bits: u32) -> Self {
        let long = |c: u32| c as u16 as i16 as f32 / 32767.0;
        Self { cos: long(bits >> 16), sin: long(bits & 0xFFFE), mirrored: bits & 1 == 1 }
    }

    /// A normal with numbers from 0 to 1, in the new frame.
    #[inline]
    fn apply(self, [x, y, z, a]: [f32; 4]) -> [f32; 4] {
        let (x, y) = (x * 2.0 - 1.0, if self.mirrored { 1.0 - y * 2.0 } else { y * 2.0 - 1.0 });
        [(x * self.cos - y * self.sin) * 0.5 + 0.5, (x * self.sin + y * self.cos) * 0.5 + 0.5, z, a]
    }

    /// From the frame of an old triangle to that of a chart seen along `frame`. Tangents follow
    /// the rules of [`crate::tangents`], on the plane of the triangle.
    fn between(old: &OldSurface, t: usize, frame: &[[f64; 3]; 3]) -> Option<Self> {
        let at = |k: usize| {
            let v = old.tris[t * 3 + k] as usize;
            [old.px[v] as f64, old.py[v] as f64, old.pz[v] as f64]
        };
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let unit = |a: [f64; 3]| {
            let len = dot(a, a).sqrt();
            (len > 0.0 && len.is_finite()).then(|| a.map(|x| x / len))
        };
        let (d1, d2) = (sub(at(1), at(0)), sub(at(2), at(0)));
        let [a, b, c] = [0, 1, 2].map(|k| old.uv[t * 3 + k].map(f64::from));
        let (u1, v1, u2, v2) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
        let area = u1 * v2 - u2 * v1;
        if area == 0.0 {
            return None;
        }
        let n = unit(cross(d1, d2))?;
        let was = unit(std::array::from_fn(|k| (v2 * d1[k] - v1 * d2[k]) * area.signum()))?;
        let now = unit(cross(frame[2], n))?;
        Some(Self { cos: dot(was, now) as f32, sin: dot(was, cross(n, now)) as f32, mirrored: area < 0.0 })
    }
}

/// Everything a quad needs to find where its texels come from.
struct Filler<'a> {
    old: &'a OldSurface<'a>,
    new_pos: Positions<'a>,
    quads: &'a [[u32; 4]],
    layout: &'a Layout,
    frames: [[[f64; 3]; 3]; DIRECTIONS],
    voxel: f64,
    /// [`flat_of`] of each old triangle, or nothing to have it worked out when asked for.
    old_flat: &'a [(u8, [i32; 2])],
    /// Whether the old layout was made here, with the same scale.
    old_scale: bool,
    src: &'a TexelMap,
    out: SendPtr<[f32; 2]>,
    /// Where to note the old triangle of each resampled texel, times 16, and the direction of its
    /// new chart.
    from: Option<SendPtr<u32>>,
    /// The texels of the old texture on the old surface.
    old_inside: &'a [u64],
}

/// The direction (1 to 14) of old triangle `t`, and the whole texels between the grid of that
/// direction and the old texture. Direction 0 if it was not laid out here.
pub(super) fn flat_of(old: &OldSurface, frames: &[[[f64; 3]; 3]; DIRECTIONS], size: (u32, u32), t: usize) -> (u8, [i32; 2]) {
    let Some((dirs, tri_to_face, scale)) = old.chart else { return (0, [0; 2]) };
    let (w, h, s) = (size.0 as f64, size.1 as f64, scale as f64);
    let old_pos = Positions { px: old.px, py: old.py, pz: old.pz };
    let d = tri_to_face.get(t).and_then(|&f| dirs.get(f as usize)).copied().unwrap_or(0);
    if d == 0 || d as usize > DIRECTIONS {
        return (0, [0; 2]);
    }
    let f = &frames[d as usize - 1];
    let mut whole = [0i32; 2];
    for k in 0..3 {
        let p = old_pos.at(old.tris[t * 3 + k]);
        let uv = old.uv[t * 3 + k];
        let off = [uv[0] as f64 * w - dot(p, f[1]) * s, uv[1] as f64 * h - dot(p, f[2]) * s];
        let near = [off[0].round(), off[1].round()];
        if (off[0] - near[0]).abs() > 4e-3 || (off[1] - near[1]).abs() > 4e-3 {
            return (0, [0; 2]);
        }
        let near = [near[0] as i32, near[1] as i32];
        if k > 0 && near != whole {
            return (0, [0; 2]);
        }
        whole = near;
    }
    (d, whole)
}

impl Filler<'_> {
    #[inline]
    fn flat(&self, t: u32) -> (u8, [i32; 2]) {
        if !self.old_scale {
            return (0, [0; 2]);
        }
        self.old_flat.get(t as usize).copied().unwrap_or_else(|| flat_of(self.old, &self.frames, self.layout.size, t as usize))
    }

    fn candidate(&self, t: u32, d: u8) -> Option<Candidate> {
        let old = self.old;
        let at = |k: usize| {
            let v = old.tris[t as usize * 3 + k] as usize;
            [old.px[v] as f64, old.py[v] as f64, old.pz[v] as f64]
        };
        let p = [at(0), at(1), at(2)];
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let nn = dot(n, n);
        if !(nn > 0.0) {
            return None;
        }
        // The weight of the second corner grows towards it from the edge opposite, and so the third.
        let inv_nn = 1.0 / nn;
        let gb = cross(n, sub(p[0], p[2])).map(|x| x * inv_nn);
        let gc = cross(n, sub(p[1], p[0])).map(|x| x * inv_nn);
        let inv_len = 1.0 / nn.sqrt();
        let (f, s) = (&self.frames[d as usize], self.layout.scale as f64);
        let flat = Some(self.flat(t))
            .filter(|o| o.0 as usize == d as usize + 1)
            .and_then(|o| {
                let t2 = p.map(|x| [dot(x, f[1]) * s, dot(x, f[2]) * s]);
                let area = (t2[1][0] - t2[0][0]) * (t2[2][1] - t2[0][1]) - (t2[1][1] - t2[0][1]) * (t2[2][0] - t2[0][0]);
                (area != 0.0).then(|| {
                    let inv_area = 1.0 / area;
                    let edges = [
                        [(t2[2][0] - t2[1][0]) * inv_area, (t2[2][1] - t2[1][1]) * inv_area],
                        [(t2[0][0] - t2[2][0]) * inv_area, (t2[0][1] - t2[2][1]) * inv_area],
                        [(t2[1][0] - t2[0][0]) * inv_area, (t2[1][1] - t2[0][1]) * inv_area],
                    ];
                    (t2, edges, p.map(|x| dot(x, f[0])), o.1)
                })
            });
        Some(Candidate { tri: t, a: p[0], n: n.map(|x| x * inv_len), g: [gb, gc], p, flat })
    }

    /// Finds where the texels of quad `q` come from: how many were copied, resampled and left
    /// without a source. Without `grid` only the triangles in `near` are looked at, and the answer
    /// is `None` if they do not settle every texel beyond doubt.
    fn fill(&self, q: usize, near: [u32; NEAR], grid: Option<&Grid>, ids: &mut Vec<u32>, cands: &mut Vec<Candidate>) -> Option<[u64; 3]> {
        let (w, h) = (self.layout.size.0 as usize, self.layout.size.1 as usize);
        let (d, origin) = self.layout.charts[self.layout.quad_chart[q] as usize];
        let (f, s, voxel) = (&self.frames[d as usize], self.layout.scale as f64, self.voxel);
        let world = self.quads[q].map(|v| self.new_pos.at(v));
        let texel = world.map(|p| [dot(p, f[1]) * s + origin[0] as f64, dot(p, f[2]) * s + origin[1] as f64]);
        let normal = {
            let (e, g) = (
                [world[2][0] - world[0][0], world[2][1] - world[0][1], world[2][2] - world[0][2]],
                [world[3][0] - world[1][0], world[3][1] - world[1][1], world[3][2] - world[1][2]],
            );
            [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]]
        };
        let nt = (self.old.tris.len() / 3) as u32;
        ids.clear();
        ids.extend(near.iter().copied().filter(|&t| t < nt));
        if let Some(grid) = grid {
            let [lo, hi] = cells_around(&world, grid.cell);
            for i in lo[0]..=hi[0] {
                for j in lo[1]..=hi[1] {
                    for k in lo[2]..=hi[2] {
                        ids.extend_from_slice(grid.at(cell_key([i, j, k])));
                    }
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        let mut counts = [0u64; 3];
        let mut unsure = false;
        // Every triangle the quad was made from lies in one old chart of this direction and scale:
        // the quad's texels are that chart's texels, moved by whole texels, wherever it had any.
        if grid.is_none() && self.old_scale && !ids.is_empty() {
            let whole = self.flat(ids[0]);
            if whole.0 as usize == d as usize + 1 && ids.iter().all(|&t| self.flat(t) == whole) {
                let shift = [whole.1[0] - origin[0], whole.1[1] - origin[1]];
                for corners in [[0usize, 1, 2], [0, 2, 3]] {
                    raster(corners.map(|k| texel[k]), (w as i32, h as i32), |x, y, _| {
                        let (ox, oy) = (x + shift[0], y + shift[1]);
                        if ox < 0 || oy < 0 || ox as usize >= w || oy as usize >= h {
                            unsure = true;
                            return;
                        }
                        let i = oy as usize * w + ox as usize;
                        if self.old_inside[i >> 6] >> (i & 63) & 1 == 0 {
                            unsure = true;
                            return;
                        }
                        if let Some(at) = self.src.index(x as usize, y as usize) {
                            // SAFETY: a texel centre lies in one triangle of the layout, so one quad writes it.
                            unsafe { *self.out.0.add(at) = [ox as f32 + 0.5, oy as f32 + 0.5] };
                        }
                        counts[0] += 1;
                    });
                }
                return (!unsure).then_some(counts);
            }
        }
        cands.clear();
        cands.extend(ids.iter().filter_map(|&t| self.candidate(t, d)));
        let any_flat = cands.iter().any(|c| c.flat.is_some());
        let sure = grid.is_none();
        let uvs = self.old.uv;
        for corners in [[0usize, 1, 2], [0, 2, 3]] {
            raster(corners.map(|k| texel[k]), (w as i32, h as i32), |x, y, wt| {
                if unsure {
                    return;
                }
                let p: [f64; 3] =
                    std::array::from_fn(|a| wt[0] * world[corners[0]][a] + wt[1] * world[corners[1]][a] + wt[2] * world[corners[2]][a]);
                let Some(index) = self.src.index(x as usize, y as usize) else { return };
                // SAFETY: a texel centre lies in one triangle of the layout, so one quad writes it.
                let slot = unsafe { &mut *self.out.0.add(index) };
                // A texel of the same grid in the old texture: copy it.
                if any_flat {
                    let cell = [(x - origin[0]) as f64 + 0.5, (y - origin[1]) as f64 + 0.5];
                    let depth = dot(p, f[0]);
                    let max_off = if sure { 0.5 * voxel } else { 1.5 * voxel };
                    let mut best: Option<(f64, [i32; 2])> = None;
                    for c in cands.iter() {
                        let Some((t2, edges, depths, whole)) = &c.flat else { continue };
                        let bw0 = edges[0][0] * (cell[1] - t2[1][1]) - edges[0][1] * (cell[0] - t2[1][0]);
                        if bw0 < -1e-9 {
                            continue;
                        }
                        let bw1 = edges[1][0] * (cell[1] - t2[2][1]) - edges[1][1] * (cell[0] - t2[2][0]);
                        if bw1 < -1e-9 {
                            continue;
                        }
                        let bw2 = edges[2][0] * (cell[1] - t2[0][1]) - edges[2][1] * (cell[0] - t2[0][0]);
                        if bw2 < -1e-9 {
                            continue;
                        }
                        let off = (bw0 * depths[0] + bw1 * depths[1] + bw2 * depths[2] - depth).abs();
                        if off <= max_off && best.is_none_or(|b| off < b.0) {
                            best = Some((off, *whole));
                        }
                    }
                    if let Some((_, whole)) = best {
                        let (ox, oy) = (x - origin[0] + whole[0], y - origin[1] + whole[1]);
                        if ox >= 0 && oy >= 0 && (ox as usize) < w && (oy as usize) < h {
                            *slot = [ox as f32 + 0.5, oy as f32 + 0.5];
                            counts[0] += 1;
                            return;
                        }
                    }
                }
                // The old triangle straight under the point, the nearest one if several.
                let mut best: Option<(f64, usize, [f64; 3])> = None;
                for (ci, c) in cands.iter().enumerate() {
                    let r = [p[0] - c.a[0], p[1] - c.a[1], p[2] - c.a[2]];
                    let (b, cc) = (dot(c.g[0], r), dot(c.g[1], r));
                    if b < -1e-7 || cc < -1e-7 || b + cc > 1.0 + 1e-7 {
                        continue;
                    }
                    // A triangle that faces the other way is the far side of a thin part.
                    let away = if dot(c.n, normal) > 0.0 { 0.0 } else { voxel };
                    let dist = dot(c.n, r).abs() + away;
                    if best.is_none_or(|x| dist < x.0) {
                        best = Some((dist, ci, [1.0 - b - cc, b, cc]));
                    }
                }
                if sure {
                    if !best.is_some_and(|b| b.0 <= 0.25 * voxel) {
                        unsure = true;
                        return;
                    }
                } else if best.is_none() {
                    for (ci, c) in cands.iter().enumerate() {
                        let (q, wts) = closest_on_triangle(p, &c.p);
                        let dx = q[0] - p[0];
                        let dy = q[1] - p[1];
                        let dz = q[2] - p[2];
                        let dist_sq = dx * dx + dy * dy + dz * dz;
                        if best.is_none_or(|x| dist_sq < x.0) {
                            best = Some((dist_sq, ci, wts));
                        }
                    }
                }
                let Some((_, ci, wts)) = best else {
                    counts[2] += 1;
                    return;
                };
                let t = cands[ci].tri as usize;
                let uv = |k: usize| uvs[t * 3 + k];
                let mut at = [
                    ((wts[0] * uv(0)[0] as f64 + wts[1] * uv(1)[0] as f64 + wts[2] * uv(2)[0] as f64) * w as f64) as f32,
                    ((wts[0] * uv(0)[1] as f64 + wts[1] * uv(1)[1] as f64 + wts[2] * uv(2)[1] as f64) * h as f64) as f32,
                ];
                if !(at[0].is_finite() && at[1].is_finite()) {
                    counts[2] += 1;
                    return;
                }
                // An exact centre means a copy: nudge a resampled texel off it.
                for a in at.iter_mut() {
                    if *a - a.floor() == 0.5 {
                        *a = f32::from_bits(a.to_bits() + 1);
                    }
                }
                *slot = at;
                if let Some(from) = self.from {
                    // SAFETY: as long as the sources, and written by the same quad.
                    unsafe { *from.0.add(index) = (t as u32) << 4 | u32::from(d) };
                }
                counts[1] += 1;
            });
        }
        (!unsure).then_some(counts)
    }
}

/// How many old triangles a quad can name as those it was made from.
pub(super) const NEAR: usize = 6;

/// The texels of a `size` texture that the triangles with these corners cover, three a triangle.
pub(super) fn cover(uv: &[[f32; 2]], size: (u32, u32)) -> Vec<u64> {
    let (w, h) = (f64::from(size.0), f64::from(size.1));
    cover_corners(uv.len() / 3, size, |t| std::array::from_fn(|k| [f64::from(uv[t * 3 + k][0]) * w, f64::from(uv[t * 3 + k][1]) * h]))
}

/// [`cover`] for corners in texels.
fn cover_corners(count: usize, size: (u32, u32), corners: impl Fn(usize) -> [[f64; 2]; 3] + Sync) -> Vec<u64> {
    const {
        assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>());
        assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>());
    }
    let (w, h) = (size.0 as usize, size.1 as usize);
    let mut words = vec![0u64; (w * h).div_ceil(64)];
    {
        // SAFETY: `AtomicU64` has the same size and alignment as `u64`, and `words` is uniquely borrowed here.
        let atomic = unsafe { std::slice::from_raw_parts(words.as_mut_ptr().cast::<AtomicU64>(), words.len()) };
        parallel_for(count, 4096, |from, to| {
            let mut cur_word = usize::MAX;
            let mut cur_mask = 0u64;
            for c in (from..to).map(&corners) {
                if c.iter().flatten().all(|x| x.is_finite()) {
                    raster(c, (w as i32, h as i32), |x, y, _| {
                        let i = y as usize * w + x as usize;
                        let word = i >> 6;
                        let bit = 1u64 << (i & 63);
                        if word == cur_word {
                            cur_mask |= bit;
                        } else {
                            if cur_mask != 0 {
                                atomic[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
                            }
                            cur_word = word;
                            cur_mask = bit;
                        }
                    });
                }
            }
            if cur_mask != 0 {
                atomic[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
            }
        });
    }
    words
}

/// The 64 × 64 tiles in which every texel is among `inside`.
fn whole_tiles(inside: &[u64], size: (u32, u32)) -> Vec<bool> {
    let (w, h) = (size.0 as usize, size.1 as usize);
    let tile_cols = w.div_ceil(1 << TILE_SHIFT);
    par_fill(tile_cols * h.div_ceil(1 << TILE_SHIFT), |tile| {
        let (x0, y0) = ((tile % tile_cols) << TILE_SHIFT, (tile / tile_cols) << TILE_SHIFT);
        let (x1, y1) = ((x0 + (1 << TILE_SHIFT)).min(w), (y0 + (1 << TILE_SHIFT)).min(h));
        (y0..y1).all(|y| {
            let (from, to) = (y * w + x0, y * w + x1);
            if from & 63 == 0 && to - from == 64 {
                inside[from >> 6] == u64::MAX
            } else {
                (from..to).all(|i| inside[i >> 6] >> (i & 63) & 1 == 1)
            }
        })
    })
}

/// What a [`Remap`] is to know of each texel besides its source.
#[derive(Clone, Copy, Default)]
pub struct Wanted<'a> {
    pub turns: bool,
    /// The material slot of every old face, if slots matter.
    pub slots: Option<(&'a [u32], &'a [u32])>,
}

/// Works out where every texel of `layout` lies in the old layout. `voxel` is the size of the new
/// quads, and `near` names old triangles that quad `q` was made from (others `u32::MAX`): most quads
/// are settled by those alone.
#[allow(clippy::too_many_arguments)]
pub fn build_remap(
    old: &OldSurface,
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    quads: &[[u32; 4]],
    near: &(dyn Fn(usize) -> [u32; NEAR] + Sync),
    layout: &Layout,
    voxel: f64,
    wanted: Wanted,
) -> Remap {
    let frames = frames();
    let clock = super::now();
    let same_scale = old.chart.is_some_and(|c| c.2.to_bits() == layout.scale.to_bits());
    let old_flat = if same_scale { par_fill(old.tris.len() / 3, |t| flat_of(old, &frames, layout.size, t)) } else { Vec::new() };
    let old_inside = cover(old.uv, layout.size);
    let cover_ms = super::ms(clock);
    let mut remap = fill_remap(old, Positions { px, py, pz }, quads, near, layout, voxel, &old_flat, old_inside, TexelMap::whole(layout.size), None, wanted);
    remap.stage_ms[0] = cover_ms;
    remap
}

/// Finds the source of each texel of `layout` and puts it in `src`. The triangles around quads in
/// doubt are looked for in the whole old surface or among `only` some of its triangles.
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_remap(
    old: &OldSurface,
    new_pos: Positions,
    quads: &[[u32; 4]],
    near: &(dyn Fn(usize) -> [u32; NEAR] + Sync),
    layout: &Layout,
    voxel: f64,
    old_flat: &[(u8, [i32; 2])],
    old_inside: Vec<u64>,
    mut src: TexelMap,
    only: Option<&[u32]>,
    wanted: Wanted,
) -> Remap {
    let clock = super::now();
    let out = SendPtr(src.texels.as_mut_ptr());
    // Triangle numbers have 28 bits here.
    let noted = (wanted.turns || wanted.slots.is_some()) && old.tris.len() / 3 < 1 << 28;
    let mut from = vec![u32::MAX; if noted { src.texels.len() } else { 0 }];
    let from_out = noted.then(|| SendPtr(from.as_mut_ptr()));
    let filler = Filler {
        old,
        new_pos,
        quads,
        layout,
        frames: frames(),
        voxel,
        old_flat,
        old_scale: old.chart.is_some_and(|c| c.2.to_bits() == layout.scale.to_bits()),
        src: &src,
        out,
        from: from_out,
        old_inside: &old_inside,
    };
    let filler = &filler;
    let counts = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let add = |c: [u64; 3]| {
        for k in 0..3 {
            counts[k].fetch_add(c[k], Ordering::Relaxed);
        }
    };
    // First with the triangles each quad was made from. The quads those leave in doubt go again
    // with every old triangle around them.
    let doubtful = std::sync::Mutex::new(Vec::<u32>::new());
    parallel_for(quads.len(), 512, |from, to| {
        let (mut ids, mut cands, mut again, mut sum) = (Vec::new(), Vec::new(), Vec::new(), [0u64; 3]);
        for q in from..to {
            match filler.fill(q, near(q), None, &mut ids, &mut cands) {
                Some(c) => (0..3).for_each(|k| sum[k] += c[k]),
                None => again.push(q as u32),
            }
        }
        add(sum);
        if !again.is_empty() {
            doubtful.lock().unwrap_or_else(|e| e.into_inner()).extend(again);
        }
    });
    let mut doubtful = doubtful.into_inner().unwrap_or_else(|e| e.into_inner());
    doubtful.sort_unstable();
    let near_ms = super::ms(clock);
    let clock = super::now();
    if !doubtful.is_empty() {
        // Few quads in doubt: only the cells around them are worth filling with triangles.
        let wanted = (doubtful.len() < quads.len() / 8).then(|| {
            let mut set = CellSet::with_room(doubtful.len() * 16);
            for &q in &doubtful {
                let world = quads[q as usize].map(|v| filler.new_pos.at(v));
                let [lo, hi] = cells_around(&world, voxel);
                for i in lo[0]..=hi[0] {
                    for j in lo[1]..=hi[1] {
                        for k in lo[2]..=hi[2] {
                            set.insert(cell_key([i, j, k]));
                        }
                    }
                }
            }
            set
        });
        let grid = Grid::build(old, voxel, wanted.as_ref(), only);
        let (grid, doubtful) = (&grid, &doubtful);
        parallel_for(doubtful.len(), 64, |from, to| {
            let (mut ids, mut cands, mut sum) = (Vec::new(), Vec::new(), [0u64; 3]);
            for &q in &doubtful[from..to] {
                if let Some(c) = filler.fill(q as usize, near(q as usize), Some(grid), &mut ids, &mut cands) {
                    (0..3).for_each(|k| sum[k] += c[k]);
                }
            }
            add(sum);
        });
    }
    let slots = wanted.slots.filter(|_| noted).map_or_else(Vec::new, |(slots, faces)| {
        let slot = |t: usize| faces.get(t).and_then(|&f| slots.get(f as usize)).copied().unwrap_or(0);
        par_fill(from.len(), |i| if from[i] == u32::MAX { 0 } else { slot((from[i] >> 4) as usize) })
    });
    let turns = if wanted.turns && noted {
        let frames = &filler.frames;
        let len = from.len();
        let mut out: Vec<u32> = Vec::with_capacity(len);
        // SAFETY: `u32` is `Copy`, and every element in `0..len` is initialized in `parallel_for`.
        unsafe { out.set_len(len) };
        let dst = SendPtr(out.as_mut_ptr());
        let from_ref = &from;
        parallel_for(len, 4096, |beg, end| {
            let dst = dst;
            let mut last_key = u32::MAX;
            let mut last_val = Turn::NONE;
            for i in beg..end {
                let f = from_ref[i];
                let val = if f == u32::MAX {
                    Turn::NONE
                } else if f == last_key {
                    last_val
                } else {
                    last_key = f;
                    last_val = Turn::between(old, (f >> 4) as usize, &frames[(f & 15) as usize]).map_or(Turn::NONE, Turn::pack);
                    last_val
                };
                // SAFETY: each worker writes its own disjoint range `beg..end`.
                unsafe { *dst.0.add(i) = val };
            }
        });
        out
    } else {
        Vec::new()
    };
    drop(from);
    let grid_ms = super::ms(clock);
    let [copied, resampled, unmatched] = counts.map(AtomicU64::into_inner);
    let whole_tiles = whole_tiles(&old_inside, layout.size);
    Remap { size: layout.size, old_size: layout.size, src, turns, slots, old_inside, whole_tiles, read: OnceLock::new(), copied, resampled, unmatched, stage_ms: [0.0, near_ms, grid_ms], part: None }
}

#[inline]
fn catmull_rom(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}

/// How much each number of the old texel at `(x, y)` counts when texels are blended.
pub type TexelWeight<'a, const N: usize> = &'a (dyn Fn(usize, usize) -> [f32; N] + Sync);

/// A tile where a weight is 1 on every texel, 0 on every texel, or neither.
pub const ALL: u8 = 1;
pub const NONE: u8 = 0;
pub const SOME: u8 = 2;

/// The weights of the old texels, and per 64 × 64 tile whether each is [`ALL`], [`NONE`] or [`SOME`].
#[derive(Clone, Copy)]
pub struct Weights<'a, const N: usize> {
    pub at: TexelWeight<'a, N>,
    pub tiles: &'a [[u8; N]],
}

/// Per tile of `tex`, whether number `c` is 1 everywhere, 0 everywhere or neither.
/// Tiles that are not among the `wanted` ones are not looked at and count as [`SOME`].
pub fn tile_classes<const N: usize>(tex: &TiledTex<N>, wanted: Option<&[bool]>) -> Vec<[u8; N]> {
    let (w, h) = (tex.width as usize, tex.height as usize);
    let cols = w.div_ceil(1 << TILE_SHIFT);
    let class = |v: [f32; N], c: usize| if v[c] == 1.0 { ALL } else if v[c] == 0.0 { NONE } else { SOME };
    if tex.is_empty() {
        return Vec::new();
    }
    let blank = tex.blank_value();
    par_fill(cols * h.div_ceil(1 << TILE_SHIFT), |tile| {
        if tex.is_unpainted(tile) {
            return std::array::from_fn(|c| class(blank, c));
        }
        if wanted.is_some_and(|wanted| !wanted[tile]) {
            return [SOME; N];
        }
        let (x0, y0) = ((tile % cols) << TILE_SHIFT, (tile / cols) << TILE_SHIFT);
        let (x1, y1) = ((x0 + (1 << TILE_SHIFT)).min(w), (y0 + (1 << TILE_SHIFT)).min(h));
        let mut out: [u8; N] = std::array::from_fn(|c| class(texel_at(tex, x0, y0), c));
        'tile: for y in y0..y1 {
            for v in tex.data.span(y, x0, x1) {
                let mut all_some = true;
                for c in 0..N {
                    if out[c] != SOME {
                        if class(*v, c) != out[c] {
                            out[c] = SOME;
                        } else {
                            all_some = false;
                        }
                    }
                }
                if all_some {
                    break 'tile;
                }
            }
        }
        out
    })
}

#[inline]
fn texel_at<const N: usize>(tex: &TiledTex<N>, x: usize, y: usize) -> [f32; N] {
    tex.data.span(y, x, x + 1)[0]
}

impl Remap {
    /// From here on only the texels with a source change, and those that were left.
    pub(super) fn keep_part(&mut self) {
        self.part = Some(super::repaint::settle(&mut self.src, self.size));
    }

    /// The tiles in which texels change.
    pub(super) fn tiles(&self) -> &[u32] {
        &self.src.tiles
    }

    #[inline]
    fn inside(&self, i: usize) -> bool {
        self.old_inside[i >> 6] >> (i & 63) & 1 == 1
    }

    /// The texels that the new layout covers.
    fn covered(&self, px: &[f32], py: &[f32], pz: &[f32], quads: &[[u32; 4]], layout: &Layout) -> Vec<u64> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        if self.unmatched == 0 && w % 64 == 0 {
            // Every texel found a source.
            return par_fill(w / 64 * h, |word| {
                let (x0, y) = (word % (w / 64) * 64, word / (w / 64));
                self.src.row(x0, y, 64).iter().enumerate().fold(0, |bits, (x, from)| bits | u64::from(!from[0].is_nan()) << x)
            });
        }
        let (pos, frames, s) = (Positions { px, py, pz }, frames(), layout.scale as f64);
        const {
            assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>());
            assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>());
        }
        let mut words = vec![0u64; (w * h).div_ceil(64)];
        {
            // SAFETY: `AtomicU64` has the same size and alignment as `u64`, and `words` is uniquely borrowed here.
            let atomic = unsafe { std::slice::from_raw_parts(words.as_mut_ptr().cast::<AtomicU64>(), words.len()) };
            parallel_for(quads.len(), 2048, |from, to| {
                let mut cur_word = usize::MAX;
                let mut cur_mask = 0u64;
                for q in from..to {
                    let (d, origin) = layout.charts[layout.quad_chart[q] as usize];
                    let f = &frames[d as usize];
                    let c = quads[q].map(|v| pos.at(v)).map(|p| [dot(p, f[1]) * s + origin[0] as f64, dot(p, f[2]) * s + origin[1] as f64]);
                    for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
                        raster(t, (w as i32, h as i32), |x, y, _| {
                            let i = y as usize * w + x as usize;
                            let word = i >> 6;
                            let bit = 1u64 << (i & 63);
                            if word == cur_word {
                                cur_mask |= bit;
                            } else {
                                if cur_mask != 0 {
                                    atomic[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
                                }
                                cur_word = word;
                                cur_mask = bit;
                            }
                        });
                    }
                }
                if cur_mask != 0 {
                    atomic[cur_word].fetch_or(cur_mask, Ordering::Relaxed);
                }
            });
        }
        words
    }

    /// Where the texel comes from, if anywhere.
    #[inline]
    pub fn source(&self, x: u32, y: u32) -> Option<[f32; 2]> {
        let s = self.src.at(x as usize, y as usize);
        (!s[0].is_nan()).then_some(s)
    }

    /// For each tile of the new layout, the tiles of the old one that its texels are blended from.
    fn reads(&self) -> &[Vec<u32>] {
        self.read.get_or_init(|| {
            let tiles = |length: u32| length.div_ceil(1 << TILE_SHIFT) as usize;
            let (cols, old_cols) = (tiles(self.size.0), tiles(self.old_size.0));
            // Two texels to each side, and one for positions that are rounded.
            let near = |at: f32, size: u32| [at - 3.0, at + 3.0].map(|at| at.clamp(0.0, size as f32 - 1.0) as usize >> TILE_SHIFT);
            par_fill(cols * tiles(self.size.1), |tile| {
                let (x0, y0) = ((tile % cols) << TILE_SHIFT, (tile / cols) << TILE_SHIFT);
                let Some(src_tile) = self.src.tile_slice(x0, y0) else { return Vec::new() };
                let mut read = Vec::new();
                let mut last = None;
                let y_len = (1 << TILE_SHIFT).min(self.size.1 as usize - y0);
                let x_len = (1 << TILE_SHIFT).min(self.size.0 as usize - x0);
                for ly in 0..y_len {
                    let row = &src_tile[ly << TILE_SHIFT..(ly << TILE_SHIFT) + x_len];
                    for &from in row {
                        if from[0].is_nan() || from == VACATED {
                            continue;
                        }
                        let around = (near(from[0], self.old_size.0), near(from[1], self.old_size.1));
                        if last == Some(around) {
                            continue;
                        }
                        last = Some(around);
                        for row in around.1 {
                            read.extend(around.0.map(|col| (row * old_cols + col) as u32));
                        }
                    }
                }
                read.sort_unstable();
                read.dedup();
                read
            })
        })
    }

    /// `tex` in the new layout. `weight` is the opacity the old texels were painted with, so that
    /// unpainted texels beside a stroke do not tint its edge. `nearest` takes the nearest texel
    /// instead of blending, for planes that hold ids.
    pub fn apply<const N: usize>(&self, tex: &TiledTex<N>, weights: Option<Weights<N>>, nearest: bool) -> TiledTex<N> {
        // A texture of another size keeps it as long as the layers keep theirs.
        let (tw, th) = if self.size == self.old_size { (tex.width, tex.height) } else { self.size };
        if tex.is_empty() {
            return TiledTex::empty(tw, th);
        }
        let blank = tex.blank_value();
        if tex.painted_tile_count() == 0 {
            return TiledTex::new(tw, th, blank);
        }
        if self.part.is_some() {
            return tex.with_tiles(&self.src.tiles, |rect, out| self.fill_piece(tex, weights, nearest, rect, out));
        }
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let same = (tw, th) == self.size;
        let reads = (same && (tex.width, tex.height) == self.old_size).then(|| self.reads());
        let cols = tw.div_ceil(1 << TILE_SHIFT);
        TiledTex::from_tile_buf_opt(tw, th, blank, |[x0, y0, x1, y1], out| {
            // Paint often covers a small part of a texture. Between blank texels, all is blank.
            if reads.is_some_and(|reads| reads[((y0 >> TILE_SHIFT) * cols + (x0 >> TILE_SHIFT)) as usize].iter().all(|&tile| tex.is_unpainted(tile as usize))) {
                return false;
            }
            if same {
                let Some(src_tile) = self.src.tile_slice(x0 as usize, y0 as usize) else {
                    return false;
                };
                let y_len = (y1 - y0) as usize;
                let x_len = (x1 - x0) as usize;
                let has_any = (0..y_len).any(|ly| {
                    let row = &src_tile[ly << TILE_SHIFT..(ly << TILE_SHIFT) + x_len];
                    row.iter().any(|from| !from[0].is_nan())
                });
                if !has_any {
                    return false;
                }
            } else {
                let from_at = |x: usize, y: usize| {
                    self.src.at((x * w / tw as usize).min(w - 1), (y * h / th as usize).min(h - 1))
                };
                if !(y0 as usize..y1 as usize).any(|y| (x0 as usize..x1 as usize).any(|x| !from_at(x, y)[0].is_nan())) {
                    return false;
                }
            }
            out.fill(blank);
            self.fill_piece(tex, weights, nearest, [x0, y0, x1, y1], out);
            true
        })
    }

    /// Writes the texels of one tile of `tex` in the new layout to `out`, row by row, and leaves out
    /// those without a source.
    fn fill_piece<const N: usize>(&self, tex: &TiledTex<N>, weights: Option<Weights<N>>, nearest: bool, [x0, y0, x1, y1]: [u32; 4], out: &mut [[f32; N]]) {
        let blank = tex.blank_value();
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let (tw, th) = (tex.width as usize, tex.height as usize);
        let old = self.old_size;
        let same = (tex.width, tex.height) == old;
        let (sx, sy) = (tw as f32 / old.0 as f32, th as f32 / old.1 as f32);
        let weight = weights.map(|w| w.at);
        let tile_cols = tw.div_ceil(1 << TILE_SHIFT);
        let laid_out = same || self.size != old;
        let tile_mask = (1usize << TILE_SHIFT) - 1;
        let single_src_tile = if laid_out
            && x0 < x1
            && y0 < y1
            && (x0 as usize >> TILE_SHIFT) == ((x1 as usize - 1) >> TILE_SHIFT)
            && (y0 as usize >> TILE_SHIFT) == ((y1 as usize - 1) >> TILE_SHIFT)
        {
            match self.src.tile_slice(x0 as usize, y0 as usize) {
                Some(slice) => Some(slice),
                None => return,
            }
        } else {
            None
        };
        let from_at = |x: usize, y: usize| {
            if let Some(tile) = single_src_tile {
                tile[((y & tile_mask) << TILE_SHIFT) | (x & tile_mask)]
            } else if laid_out {
                self.src.at(x, y)
            } else {
                self.src.at((x * w / tw).min(w - 1), (y * h / th).min(h - 1))
            }
        };
        let mut next = 0;
        for y in y0 as usize..y1 as usize {
            let mut x = x0 as usize;
            while x < x1 as usize {
                let slot = next;
                next += 1;
                let from = from_at(x, y);
                x += 1;
                if from[0].is_nan() {
                    continue;
                }
                if from == VACATED {
                    out[slot] = blank;
                    continue;
                }
                // A run of copies from one row of one old tile: one slice.
                if same && !nearest && from[0] - from[0].floor() == 0.5 && from[1] - from[1].floor() == 0.5 {
                    let (sx0, sy0) = (from[0] as usize, from[1] as usize);
                    let room = ((1usize << TILE_SHIFT) - (sx0 & tile_mask)).min(x1 as usize - (x - 1)).min(tw - sx0);
                    let row = if let Some(tile) = single_src_tile {
                        let base = ((y & tile_mask) << TILE_SHIFT) | ((x - 1) & tile_mask);
                        &tile[base..base + room]
                    } else {
                        self.src.row(x - 1, y, room)
                    };
                    let mut len = 1;
                    while len < room && row[len][0] == from[0] + len as f32 && row[len][1] == from[1] {
                        len += 1;
                    }
                    out[slot..slot + len].copy_from_slice(tex.data.span(sy0.min(th - 1), sx0, sx0 + len));
                    next += len - 1;
                    x += len - 1;
                    continue;
                }
                let (fx, fy) = (from[0] * sx, from[1] * sy);
                let (ix, iy) = ((fx.floor().max(0.0) as usize).min(tw - 1), (fy.floor().max(0.0) as usize).min(th - 1));
                if nearest || (same && fx - fx.floor() == 0.5 && fy - fy.floor() == 0.5) {
                    out[slot] = texel_at(tex, ix, iy);
                    continue;
                }
                // Four by four texels around the point, those on the old surface only.
                let (bx, by) = ((fx - 0.5).floor(), (fy - 0.5).floor());
                let (wx, wy) = (catmull_rom(fx - 0.5 - bx), catmull_rom(fy - 0.5 - by));
                let (bx, by) = (bx as i64 - 1, by as i64 - 1);
                // The four texels of a row are one slice when they lie in one tile.
                let whole_row = bx >= 0 && bx + 3 < tw as i64 && (bx >> TILE_SHIFT) == ((bx + 3) >> TILE_SHIFT);
                // All sixteen in one tile that lies on the old surface whole, with weights that
                // are all one or all nothing: no texel has to be asked.
                if same && whole_row && by >= 0 && by + 3 < th as i64 && (by >> TILE_SHIFT) == ((by + 3) >> TILE_SHIFT) {
                    let tile = (by as usize >> TILE_SHIFT) * tile_cols + (bx as usize >> TILE_SHIFT);
                    let classes = weights.map_or(Some([ALL; N]), |w| w.tiles.get(tile).copied());
                    if self.whole_tiles[tile] && classes.is_some_and(|c| !c.contains(&SOME)) {
                        let classes = classes.unwrap_or([ALL; N]);
                        let mut sum = [0.0f32; N];
                        let (mut lo, mut hi) = ([f32::MAX; N], [f32::MIN; N]);
                        for j in 0..4 {
                            let row = tex.data.span((by + j as i64) as usize, bx as usize, bx as usize + 4);
                            let wy_j = wy[j];
                            for c in 0..N {
                                let v0 = row[0][c];
                                let v1 = row[1][c];
                                let v2 = row[2][c];
                                let v3 = row[3][c];
                                sum[c] += wy_j * (wx[0] * v0 + wx[1] * v1 + wx[2] * v2 + wx[3] * v3);
                                lo[c] = lo[c].min(v0.min(v1).min(v2.min(v3)));
                                hi[c] = hi[c].max(v0.max(v1).max(v2.max(v3)));
                            }
                        }
                        out[slot] = std::array::from_fn(|c| if classes[c] == ALL { sum[c].clamp(lo[c], hi[c]) } else { blank[c] });
                        continue;
                    }
                }
                let mut sum = [0.0f32; N];
                let mut total = [0.0f32; N];
                let (mut lo, mut hi) = ([f32::MAX; N], [f32::MIN; N]);
                let mut nearest_value: Option<(f32, [f32; N])> = None;
                for j in 0..4 {
                    let ty = (by + j as i64).clamp(0, th as i64 - 1) as usize;
                    let row = whole_row.then(|| tex.data.span(ty, bx as usize, bx as usize + 4));
                    for i in 0..4 {
                        let tx = (bx + i as i64).clamp(0, tw as i64 - 1) as usize;
                        if same && !self.inside(ty * tw + tx) {
                            continue;
                        }
                        let k = wx[i] * wy[j];
                        let value = row.map_or_else(|| texel_at(tex, tx, ty), |r| r[i]);
                        let counts = weight.map_or([1.0; N], |f| f(tx, ty));
                        if nearest_value.is_none_or(|n| k > n.0) {
                            nearest_value = Some((k, value));
                        }
                        for c in 0..N {
                            let kc = k * counts[c];
                            sum[c] += kc * value[c];
                            total[c] += kc;
                            if counts[c] > 0.0 {
                                lo[c] = lo[c].min(value[c]);
                                hi[c] = hi[c].max(value[c]);
                            }
                        }
                    }
                }
                let Some((_, near)) = nearest_value else {
                    // No texel of the old surface around: the point is on a border, take what is there.
                    out[slot] = texel_at(tex, ix, iy);
                    continue;
                };
                let mut px = [0.0f32; N];
                for c in 0..N {
                    px[c] = if lo[c] > hi[c] {
                        // Nothing painted around: the value does not show, keep it tidy.
                        if weight.is_some() { blank[c] } else { near[c] }
                    } else if total[c] > 0.05 {
                        // Stay within the values blended, so sharp edges do not ring.
                        (sum[c] / total[c]).clamp(lo[c], hi[c])
                    } else {
                        near[c].clamp(lo[c], hi[c])
                    };
                }
                out[slot] = px;
            }
        }
    }
}

/// Whether every painted plane has `size`, and no fill or mask has maps that are laid over the UVs: what it
/// takes to change the paint in some tiles only.
pub(super) fn planes_fit(layers: &[MaterialLayer], size: (u32, u32)) -> bool {
    fn fits<const N: usize>(tex: &TiledTex<N>, size: (u32, u32)) -> bool {
        tex.is_empty() || (tex.width, tex.height) == size
    }
    layers.iter().all(|layer| {
        layer.mask.bitmap.as_ref().is_none_or(|mask| fits(mask, size))
            && uv_picture(layer).next().is_none()
            && match &layer.kind {
                MaterialLayerKind::Paint { channels: c, paint_alpha } => {
                    // Painted normals have to turn with the UVs, which only a remesh in full does.
                    c.normal.painted_tile_count() == 0
                        && !layer.steps_have_normals()
                        && [&c.base_color, &c.normal, &c.emissive, &**paint_alpha].into_iter().chain(c.custom.values()).all(|tex| fits(tex, size))
                        && fits(&c.metallic, size)
                        && fits(&c.roughness, size)
                        && fits(&c.height, size)
                        && fits(&c.ao, size)
                }
                MaterialLayerKind::Fill { maps: Some(_), .. } => layer.projection != ProjectionMode::Uv,
                MaterialLayerKind::Group { children, .. } => planes_fit(children, size),
                _ => true,
            }
    })
}

pub(super) fn remap_layers(layers: &mut [MaterialLayer], remap: &Remap) {
    for layer in layers {
        if let Some(bitmap) = &layer.mask.bitmap {
            let bitmap = remap.apply(bitmap, None, false);
            layer.note_mask_paint();
            layer.mask.bitmap = Some(std::sync::Arc::new(bitmap));
        }
        match &mut layer.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                let old = channels.clone();
                let alpha = paint_alpha.clone();
                let has_alpha = !alpha.is_empty() && (alpha.width, alpha.height) == remap.old_size;
                let alpha = &*alpha;
                let painted = |c: usize| move |x: usize, y: usize| texel_at(alpha, x, y)[c];
                let (colour, metal, rough, height) = (painted(0), painted(1), painted(2), painted(3));
                // Opacity is painted with its own coverage, kept beside the metallic value.
                let has_cover = !old.metallic.is_empty() && (old.metallic.width, old.metallic.height) == remap.old_size;
                let base_weight = |x: usize, y: usize| {
                    let c = colour(x, y);
                    [c, c, c, if has_cover { texel_at(&old.metallic, x, y)[1] } else { 1.0 }]
                };
                let metal_weight = |x: usize, y: usize| [metal(x, y), 1.0];
                let rough_weight = |x: usize, y: usize| [rough(x, y)];
                let height_weight = |x: usize, y: usize| [height(x, y)];
                // Per tile, whether the opacity is full, nothing or between.
                let alpha_tiles = if has_alpha { tile_classes(alpha, remap.part.as_deref()) } else { Vec::new() };
                let cover_tiles: Vec<[u8; 2]> = if has_cover { tile_classes(&old.metallic, remap.part.as_deref()) } else { Vec::new() };
                let pick = |c: usize| -> Vec<[u8; 1]> { alpha_tiles.iter().map(|t| [t[c]]).collect() };
                let base_tiles: Vec<[u8; 4]> =
                    alpha_tiles.iter().enumerate().map(|(i, t)| [t[0], t[0], t[0], cover_tiles.get(i).map_or(ALL, |c| c[1])]).collect();
                let metal_tiles: Vec<[u8; 2]> = alpha_tiles.iter().map(|t| [t[1], ALL]).collect();
                let (rough_tiles, height_tiles) = (pick(2), pick(3));
                let new = PaintChannels {
                    base_color: remap.apply(&old.base_color, has_alpha.then_some(Weights { at: &base_weight, tiles: &base_tiles }), false),
                    metallic: remap.apply(&old.metallic, has_alpha.then_some(Weights { at: &metal_weight, tiles: &metal_tiles }), false),
                    roughness: remap.apply(&old.roughness, has_alpha.then_some(Weights { at: &rough_weight, tiles: &rough_tiles }), false),
                    height: remap.apply(&old.height, has_alpha.then_some(Weights { at: &height_weight, tiles: &height_tiles }), false),
                    normal: remap.turn_plane(remap.apply(&old.normal, None, false)),
                    ao: remap.apply(&old.ao, None, false),
                    emissive: remap.apply(&old.emissive, None, false),
                    custom: old.custom.iter().map(|(name, tex)| (name.clone(), remap.apply(tex, None, false))).collect(),
                };
                *paint_alpha = std::sync::Arc::new(remap.apply(paint_alpha, None, false));
                *channels = std::sync::Arc::new(new);
            }
            MaterialLayerKind::Group { children, .. } => remap_layers(children, remap),
            _ => {}
        }
        layer.move_steps(|layers| remap_layers(layers, remap));
    }
}

/// Whether [`transfer`] can take the paint of a mesh along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Readable {
    Yes,
    /// The mesh has no UVs, so the layers are not on its surface.
    NothingShows,
    No,
}

pub(super) fn readable(old: &GeometryStore, old_attrs: &AttributeStore, stack: &MaterialLayerStack) -> Readable {
    let corner = old_attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| !u.is_empty());
    let per_vertex = old_attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).filter(|u| !u.is_empty());
    if corner.is_none() && per_vertex.is_none() {
        return Readable::NothingShows;
    }
    let fits = corner.is_some_and(|u| u.len() == old.tri_count() * 3) || per_vertex.is_some_and(|u| u.len() == old.vertex_count());
    if fits && stack.udim_cols * stack.udim_rows == 1 { Readable::Yes } else { Readable::No }
}

/// A fill layer, or a picture in a mask, whose maps are laid over the UVs.
struct UvFill {
    id: u32,
    /// Which effect of the layer's mask shows the maps, if it is not the layer itself.
    mask_effect: Option<usize>,
    maps: FillMaps,
    tiling: f32,
    offset: [f32; 2],
    rotation: f32,
    hardness: f32,
    edge_blend: f32,
}

impl UvFill {
    fn is_plain(&self) -> bool {
        self.tiling == 1.0 && self.rotation == 0.0 && self.offset == [0.0; 2]
    }
}

/// The pictures in the mask of `layer` that are laid over the UVs, with their place among the effects.
fn uv_picture(layer: &MaterialLayer) -> impl Iterator<Item = (usize, &MaskPicture, &std::sync::Arc<PackedPbrMaps>)> {
    layer.mask.effects.iter().enumerate().filter_map(|(at, effect)| match &effect.op {
        MaskEffectOp::Picture(picture) if picture.projection == ProjectionMode::Uv => Some((at, picture, picture.maps.as_ref()?)),
        _ => None,
    })
}

fn uv_fills(layers: &[MaterialLayer], out: &mut Vec<UvFill>) {
    for layer in layers {
        out.extend(uv_picture(layer).map(|(at, picture, maps)| UvFill {
            id: layer.id,
            mask_effect: Some(at),
            maps: FillMaps::Packed(maps.clone()),
            tiling: picture.tiling,
            offset: picture.offset,
            rotation: picture.rotation_rad,
            hardness: picture.triplanar_hardness,
            edge_blend: picture.tile_edge_blend,
        }));
        match &layer.kind {
            MaterialLayerKind::Fill { maps: Some(maps), .. } if layer.projection == ProjectionMode::Uv => out.push(UvFill {
                id: layer.id,
                mask_effect: None,
                maps: maps.clone(),
                tiling: layer.projection_tiling,
                offset: layer.uv_offset,
                rotation: layer.uv_rotation_rad,
                hardness: layer.triplanar_hardness,
                edge_blend: layer.tile_edge_blend,
            }),
            MaterialLayerKind::Group { children, .. } => uv_fills(children, out),
            _ => {}
        }
    }
}

/// Whether a layer that follows the UVs has a normal map.
pub(crate) fn has_normals(layers: &[MaterialLayer]) -> bool {
    layers.iter().any(|layer| match &layer.kind {
        MaterialLayerKind::Paint { channels, .. } => channels.normal.painted_tile_count() > 0 || layer.steps_have_normals(),
        MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } => layer.projection == ProjectionMode::Uv && !maps.normal.is_empty(),
        MaterialLayerKind::Fill { maps: Some(FillMaps::Float(maps)), .. } => layer.projection == ProjectionMode::Uv && !maps.normal.data.is_empty(),
        MaterialLayerKind::Group { children, .. } => has_normals(children),
        _ => false,
    })
}

impl Remap {
    /// Gives every texel within two of the surface but off it the source of the nearest texel on it.
    /// A quad about as small as a texel may hold no texel centre and shows the texel beside it, and
    /// maps are read between texels, so the rim of a chart must not show the blank beyond it.
    /// `covered` has the texels of the surface when only a part of them has a source here: the
    /// others stay as they are.
    pub(super) fn widen(&mut self, covered: Option<&[u64]>) {
        self.read = OnceLock::new();
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let src = &self.src;
        let on = |x: usize, y: usize| match covered {
            Some(bits) => bits[(y * w + x) >> 6] >> ((y * w + x) & 63) & 1 == 1,
            None => !src.at(x, y)[0].is_nan(),
        };
        let words = w.div_ceil(64);
        let rows: std::borrow::Cow<'_, [u64]> = match covered {
            Some(bits) if w % 64 == 0 => std::borrow::Cow::Borrowed(bits),
            _ => std::borrow::Cow::Owned(par_fill(words * h, |i| {
                let (x0, y) = (i % words * 64, i / words);
                (x0..(x0 + 64).min(w)).fold(0, |bits, x| bits | u64::from(on(x, y)) << (x - x0))
            })),
        };
        // Nearest first.
        let mut around: Vec<(i32, i32)> = (-2..=2).flat_map(|dy| (-2..=2).map(move |dx| (dx, dy))).filter(|&d| d != (0, 0)).collect();
        around.sort_by_key(|&(dx, dy)| (dx * dx + dy * dy, dy, dx));
        let source = |x: usize, y: usize| -> Option<([f32; 2], usize)> {
            let (nx, ny) = around.iter().find_map(|&(dx, dy)| {
                let (nx, ny) = (x.checked_add_signed(dx as isize)?, y.checked_add_signed(dy as isize)?);
                (nx < w && ny < h && on(nx, ny)).then_some((nx, ny))
            })?;
            match src.index(nx, ny) {
                Some(idx) => {
                    let at = src.texels[idx];
                    if at[0].is_nan() {
                        (src.at(x, y) == VACATED).then_some(([nx as f32 + 0.5, ny as f32 + 0.5], usize::MAX))
                    } else {
                        (at != VACATED).then_some((at, idx))
                    }
                }
                None => (src.at(x, y) == VACATED).then_some(([nx as f32 + 0.5, ny as f32 + 0.5], usize::MAX)),
            }
        };
        let found = std::sync::Mutex::new(Vec::new());
        parallel_for(h, 16, |from, until| {
            let mut mine = Vec::new();
            for y in from..until {
                for k in 0..words {
                    if src.index(k * 64, y).is_none() {
                        continue;
                    }
                    let near = (y.saturating_sub(2)..(y + 3).min(h)).fold(0, |near, row| {
                        let row = &rows[row * words..(row + 1) * words];
                        let here = row[k];
                        let before = if k > 0 { row[k - 1] } else { 0 };
                        let after = row.get(k + 1).copied().unwrap_or(0);
                        near | here | here << 1 | here << 2 | here >> 1 | here >> 2 | before >> 63 | before >> 62 | after << 63 | after << 62
                    });
                    let mut rim = near & !rows[y * words + k];
                    while rim != 0 {
                        let x = k * 64 + rim.trailing_zeros() as usize;
                        rim &= rim - 1;
                        if x < w && let Some((at, like)) = source(x, y) {
                            mine.push((x as u32, y as u32, at, like));
                        }
                    }
                }
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        });
        for (x, y, at, like) in found.into_inner().unwrap_or_else(|e| e.into_inner()) {
            if let Some(i) = self.src.index(x as usize, y as usize) {
                self.src.texels[i] = at;
                for map in [&mut self.turns, &mut self.slots] {
                    if let Some(&value) = map.get(like) {
                        map[i] = value;
                    }
                }
            }
        }
    }

    /// Turns the directions of a normal map that is laid out anew.
    fn turn<T: Copy + Send + Sync>(&self, map: &mut [T], turn: impl Fn(Turn, T) -> T + Sync) {
        let w = self.size.0 as usize;
        if self.turns.is_empty() || map.len() != w * self.size.1 as usize {
            return;
        }
        let out = SendPtr(map.as_mut_ptr());
        let tile_side = 1usize << TILE_SHIFT;
        let tile_mask = tile_side - 1;
        let tile_cols = w.div_ceil(tile_side);
        parallel_for(self.size.1 as usize, 16, |from, until| {
            let out = out;
            for y in from..until {
                let ly_off = (y & tile_mask) << TILE_SHIFT;
                let row_base = y * w;
                for col in 0..tile_cols {
                    let x0 = col << TILE_SHIFT;
                    let Some(base) = self.src.tile_base(x0, y) else { continue };
                    let len = tile_side.min(w - x0);
                    let turns_row = &self.turns[base + ly_off..base + ly_off + len];
                    for (lx, &bits) in turns_row.iter().enumerate() {
                        if bits != Turn::NONE {
                            // SAFETY: each row is written by one thread.
                            unsafe {
                                let dst = out.0.add(row_base + x0 + lx);
                                *dst = turn(Turn::unpack(bits), *dst);
                            }
                        }
                    }
                }
            }
        });
    }

    /// A baked map in the new layout.
    fn map(&self, kind: MeshMapKind, map: &BakedMap) -> TiledTex {
        let blank = kind.nothing_baked();
        self.turn_map(kind, self.apply(&TiledTex::from_tex2d(&map.to_tex2d(), blank), None, kind.holds_ids()))
    }

    fn turn_map(&self, kind: MeshMapKind, map: TiledTex) -> TiledTex {
        if kind == MeshMapKind::TangentNormal { self.turn_plane(map) } else { map }
    }

    /// Moves the baked maps that cannot be made again from the mesh itself.
    pub(super) fn move_maps(&self, stack: &mut MaterialLayerStack) {
        stack.move_foreign_maps(|kind, map| self.map(kind, map).to_texture().into());
    }

    fn turn_packed(&self, map: &mut [u32]) {
        self.turn(map, |turn, px| {
            let byte = |c: u32| (c & 0xFF) as f32 / 255.0;
            let [x, y, z, _] = turn.apply([byte(px >> 16), byte(px >> 8), byte(px), 1.0]);
            [x, y, z].iter().fold(0, |px, c| px << 8 | (c * 255.0 + 0.5).clamp(0.0, 255.0) as u32)
        });
    }

    fn turn_plane(&self, tex: TiledTex) -> TiledTex {
        if self.turns.is_empty() || (tex.width, tex.height) != self.size || tex.painted_tile_count() == 0 {
            return tex;
        }
        let blank = tex.blank_value();
        let blank_fixed = blank[0] == 0.5 && blank[1] == 0.5;
        let tiles: Vec<u32> = (0..tex.tile_count() as u32)
            .filter(|&t| !blank_fixed || !tex.is_unpainted(t as usize))
            .collect();
        tex.with_tiles(&tiles, |[x0, y0, x1, y1], out| {
            let Some(base) = self.src.tile_base(x0 as usize, y0 as usize) else { return };
            let turns_tile = &self.turns[base..base + (1 << (2 * TILE_SHIFT))];
            let y_len = (y1 - y0) as usize;
            let x_len = (x1 - x0) as usize;
            let mut dst = 0;
            for ly in 0..y_len {
                let row = &turns_tile[ly << TILE_SHIFT..(ly << TILE_SHIFT) + x_len];
                for &bits in row {
                    if bits != Turn::NONE {
                        out[dst] = Turn::unpack(bits).apply(out[dst]);
                    }
                    dst += 1;
                }
            }
        })
    }

    /// One plane of a fill's maps in the new layout: `copy` reads a texel of the old plane as it
    /// is, which is right when `copies` and the texel comes from a texel centre, and `sample` reads
    /// the old plane at coordinates from 0 to 1.
    fn fill_plane<T: Copy + Send + Sync>(
        &self,
        blank: T,
        copies: bool,
        place: &(dyn Fn([f32; 2]) -> (f32, f32) + Sync),
        copy: &(dyn Fn(usize) -> T + Sync),
        sample: &(dyn Fn(f32, f32) -> T + Sync),
    ) -> Vec<T> {
        let (w, h) = (self.size.0 as usize, self.size.1 as usize);
        let (old_w, old_h) = (self.old_size.0 as usize, self.old_size.1 as usize);
        let mut out = vec![blank; w * h];
        let to = SendPtr(out.as_mut_ptr());
        let tile_side = 1usize << TILE_SHIFT;
        let tile_mask = tile_side - 1;
        let tile_cols = w.div_ceil(tile_side);
        parallel_for(h, 16, |from, until| {
            let to = to;
            for y in from..until {
                let ly_off = (y & tile_mask) << TILE_SHIFT;
                let row_base = y * w;
                for col in 0..tile_cols {
                    let x0 = col << TILE_SHIFT;
                    let Some(tile) = self.src.tile_slice(x0, y) else { continue };
                    let len = tile_side.min(w - x0);
                    let src_row = &tile[ly_off..ly_off + len];
                    for (lx, &at) in src_row.iter().enumerate() {
                        if at[0].is_nan() {
                            continue;
                        }
                        let value = if copies && at[0] - at[0].floor() == 0.5 && at[1] - at[1].floor() == 0.5 {
                            copy((at[1] as usize).min(old_h - 1) * old_w + (at[0] as usize).min(old_w - 1))
                        } else {
                            let (u, v) = place(at);
                            sample(u, v)
                        };
                        // SAFETY: each row is written by one thread.
                        unsafe { *to.0.add(row_base + x0 + lx) = value };
                    }
                }
            }
        });
        out
    }
}

/// Four bytes of a packed texel between its neighbours, as numbers from 0 to 255. Wraps around.
#[inline]
fn packed_bilinear(map: &[u32], w: usize, h: usize, u: f32, v: f32) -> [f32; 4] {
    #[inline]
    fn split(c: f32, size: usize) -> (usize, usize, f32) {
        let frac = c - c.floor();
        let at = frac * size as f32 - 0.5;
        let below = at.floor();
        let t = at - below;
        let bi = below as isize;
        let i0 = if bi < 0 { size - 1 } else if bi as usize >= size { bi as usize % size } else { bi as usize };
        let i1 = if i0 + 1 == size { 0 } else { i0 + 1 };
        (i0, i1, t)
    }
    let ((x0, x1, tx), (y0, y1, ty)) = (split(u, w), split(v, h));
    let p00 = map[y0 * w + x0];
    let p10 = map[y0 * w + x1];
    let p01 = map[y1 * w + x0];
    let p11 = map[y1 * w + x1];
    let lerp_ch = |shift: u32| -> f32 {
        let a = ((p00 >> shift) & 0xFF) as f32;
        let b = ((p10 >> shift) & 0xFF) as f32;
        let c = ((p01 >> shift) & 0xFF) as f32;
        let d = ((p11 >> shift) & 0xFF) as f32;
        let top = a + (b - a) * tx;
        let bottom = c + (d - c) * tx;
        top + (bottom - top) * ty
    };
    [lerp_ch(24), lerp_ch(16), lerp_ch(8), lerp_ch(0)]
}

/// One set of maps from those of the material slots. `source` tells for each texel where it lies in
/// a texture of the same size, and its slot.
fn join(slots: &SlotMaps, (w, h): (u32, u32), source: &(dyn Fn(usize, usize) -> Option<([f32; 2], u32)> + Sync)) -> PackedPbrMaps {
    let (w_us, h_us) = (w as usize, h as usize);
    let (inv_w, inv_h) = (1.0 / w as f32, 1.0 / h as f32);
    let plane = |(of, blank): PackedPlane| -> Vec<u32> {
        if slots.maps.values().all(|maps| of(maps).is_empty()) {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::with_capacity(w_us * h_us);
        // SAFETY: `u32` is `Copy`, and every element in `0..w_us * h_us` is initialized below.
        unsafe { out.set_len(w_us * h_us) };
        let dst_p = SendPtr(out.as_mut_ptr());
        parallel_for(h_us, 16, |y0, y1| {
            let dst = dst_p;
            let mut cached_slot = u32::MAX;
            let mut cached_maps: Option<&PackedPbrMaps> = None;
            for y in y0..y1 {
                let row = y * w_us;
                for x in 0..w_us {
                    let px = match source(x, y) {
                        Some((at, slot)) => {
                            if slot != cached_slot {
                                cached_slot = slot;
                                cached_maps = slots.of(slot).filter(|maps| !of(maps).is_empty());
                            }
                            match cached_maps {
                                Some(maps) => {
                                    let texel = packed_bilinear(of(maps), maps.width as usize, maps.height as usize, at[0] * inv_w, at[1] * inv_h);
                                    texel.iter().fold(0u32, |p, c| p << 8 | (c + 0.5).clamp(0.0, 255.0) as u32)
                                }
                                None => blank,
                            }
                        }
                        None => blank,
                    };
                    // SAFETY: each row is written by one worker.
                    unsafe { *dst.0.add(row + x) = px };
                }
            }
        });
        out
    };
    // One strength for the glow of all slots.
    let glow = slots.maps.values().filter(|maps| !maps.emissive.is_empty()).map(|maps| maps.glow).fold(1.0, f32::max);
    let mut emissive = plane(EMISSIVE_PLANE);
    if glow > 1.0 && !emissive.is_empty() {
        let inv_glow = 1.0 / glow;
        let dst_p = SendPtr(emissive.as_mut_ptr());
        parallel_for(h_us, 16, |y0, y1| {
            let dst = dst_p;
            let mut cached_slot = u32::MAX;
            let mut cached_scale = 1.0f32;
            for y in y0..y1 {
                let row = y * w_us;
                for x in 0..w_us {
                    let scale = match source(x, y) {
                        Some((_, slot)) => {
                            if slot != cached_slot {
                                cached_slot = slot;
                                cached_scale = slots.of(slot).map_or(1.0, |maps| maps.glow * inv_glow);
                            }
                            cached_scale
                        }
                        None => 1.0,
                    };
                    // SAFETY: each row is written by one worker.
                    unsafe {
                        let px = dst.0.add(row + x);
                        *px = dimmed(*px, scale);
                    }
                }
            }
        });
    }
    PackedPbrMaps { width: w, height: h, base: plane(BASE_PLANE), aorm: plane(AORM_PLANE), emissive, glow, normal: plane(NORMAL_PLANE) }
}

/// The material slot of every face.
pub(crate) fn face_slots(attrs: &AttributeStore) -> Vec<u32> {
    match attrs.get(AttrDomain::Face, semantic::MATERIAL_SLOT) {
        Some(AttrColumn::U32(slots)) => slots.clone(),
        Some(AttrColumn::I32(slots)) => slots.iter().map(|&s| s.max(0) as u32).collect(),
        _ => Vec::new(),
    }
}

impl MaterialLayerStack {
    /// Makes one set of maps of those that [`Self::set_slot_maps`] noted, if every material of `mesh` has
    /// its own place in the UV square. Returns whether the layer now shows the right material everywhere.
    pub fn join_slot_maps(&mut self, mesh: &crate::Mesh) -> bool {
        let step = self.history_position();
        let Some(slots) = self.slot_maps.clone().filter(|slots| slots.step == step) else { return true };
        // Slots that show the same maps are one material here.
        let alike = |slot: u32| -> u32 {
            let maps = slots.of(slot);
            slots.maps.iter().find(|(_, other)| maps == Some(*other)).map_or(0, |(&first, _)| first)
        };
        let of_face = face_slots(&mesh.attrs);
        let used: HashSet<u32> = of_face.iter().copied().collect();
        let one_for: HashMap<u32, u32> = used.into_iter().map(|slot| (slot, alike(slot))).collect();
        let mut shown = one_for.values();
        let first = shown.next().copied().unwrap_or(0);
        if of_face.is_empty() || shown.all(|&slot| slot == first) {
            if let Some(maps) = slots.of(first) {
                self.set_fill_packed_maps(slots.layer, maps.clone());
            }
            self.slot_maps = None;
            return true;
        }
        let of_face: Vec<u32> = of_face.iter().map(|slot| one_for[slot]).collect();
        let (w, h) = (self.width as usize, self.height as usize);
        let uv = mesh.extract_triangle_uvs();
        const FREE: u32 = u32::MAX;
        let owner: Vec<std::sync::atomic::AtomicU32> = (0..w * h).map(|_| std::sync::atomic::AtomicU32::new(FREE)).collect();
        let shared = AtomicU64::new(0);
        parallel_for(uv.len() / 3, 2048, |from, to| {
            for t in from..to {
                let slot = mesh.geom.tri_to_face.get(t).and_then(|&f| of_face.get(f as usize)).copied().unwrap_or(0);
                let c = tri_uvs_to_atlas_px([uv[t * 3], uv[t * 3 + 1], uv[t * 3 + 2]], self.width, self.height, self.udim_cols, self.udim_rows);
                raster(c.map(|c| c.map(f64::from)), (w as i32, h as i32), |x, y, _| {
                    let was = owner[y as usize * w + x as usize].swap(slot, Ordering::Relaxed);
                    if was != FREE && was != slot {
                        shared.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        // A few texels on the border between two materials do not matter.
        let used = if owner.len() >= 65_536 {
            let total = AtomicU64::new(0);
            parallel_for(owner.len(), 16_384, |beg, end| {
                let mut local = 0u64;
                for slot in &owner[beg..end] {
                    if slot.load(Ordering::Relaxed) != FREE {
                        local += 1;
                    }
                }
                total.fetch_add(local, Ordering::Relaxed);
            });
            total.into_inner()
        } else {
            owner.iter().filter(|slot| slot.load(Ordering::Relaxed) != FREE).count() as u64
        };
        if shared.into_inner() * 1000 > used {
            return false;
        }
        // The texture set may have tiles, and the maps repeat in each.
        let (tw, th) = (w / self.udim_cols.max(1) as usize, h / self.udim_rows.max(1) as usize);
        let maps = join(&slots, (self.width, self.height), &|x, y| {
            let slot = owner[y * w + x].load(Ordering::Relaxed);
            let along = |c: usize, tile: usize, size: usize| ((c % tile) as f32 + 0.5) / tile as f32 * size as f32;
            (slot != FREE).then(|| ([along(x, tw, w), along(y, th, h)], slot))
        });
        self.set_fill_packed_maps(slots.layer, maps);
        self.slot_maps = None;
        true
    }

    /// Ends the wait for [`Self::join_slot_maps`] by showing only what belongs to this material.
    pub fn keep_maps_of_slot(&mut self, slot: u32) {
        let step = self.history_position();
        let Some(slots) = self.slot_maps.take().filter(|slots| slots.step == step) else { return };
        if let Some(maps) = slots.of(slot) {
            self.set_fill_packed_maps(slots.layer, maps.clone());
        }
    }

    /// Whether the layers show the first material on the faces of every other one, until a remesh.
    pub fn has_slot_maps(&self) -> bool {
        self.current_slot_maps().is_some()
    }

    /// The maps of each material slot, while no one set can stand for them.
    pub(crate) fn current_slot_maps(&self) -> Option<&SlotMaps> {
        self.slot_maps.as_deref().filter(|slots| slots.step == self.history_position())
    }
}

/// Lays the maps of the fill layers and masks that follow the UVs out again in the new layout, with their
/// tiling, offset and rotation applied, and resets those. Packed maps stay packed.
fn remap_fills(stack: &mut MaterialLayerStack, remap: &Remap, slots: Option<&SlotMaps>) {
    let mut fills = Vec::new();
    uv_fills(&stack.layers, &mut fills);
    if let Some(slots) = slots {
        fills.retain(|fill| fill.id != slots.layer || fill.mask_effect.is_some());
        let mut joined = join(slots, remap.size, &|x, y| {
            let i = remap.src.index(x, y)?;
            let at = remap.src.at(x, y);
            (!at[0].is_nan()).then(|| (at, remap.slots.get(i).copied().unwrap_or(0)))
        });
        remap.turn_packed(&mut joined.normal);
        stack.set_fill_packed_maps(slots.layer, joined);
    }
    for fill in &fills {
        remap_fill(stack, fill, remap);
    }
}

fn remap_fill(stack: &mut MaterialLayerStack, fill: &UvFill, remap: &Remap) {
    let (w, h) = remap.size;
    let old_size = remap.old_size;
    let (sin, cos) = fill.rotation.sin_cos();
    let cos_t = cos * fill.tiling;
    let sin_t = sin * fill.tiling;
    let (inv_old_w, inv_old_h) = (1.0 / old_size.0 as f32, 1.0 / old_size.1 as f32);
    let (off_x, off_y) = (0.5 + fill.offset[0], 0.5 + fill.offset[1]);
    let copies = fill.is_plain() && fill.maps.size() == old_size;
    let place = |at: [f32; 2]| {
        let (cu, cv) = (at[0] * inv_old_w - 0.5, at[1] * inv_old_h - 0.5);
        (cu * cos_t - cv * sin_t + off_x, cu * sin_t + cv * cos_t + off_y)
    };
    let blend = fill.edge_blend;
    match &fill.maps {
        FillMaps::Packed(old) => {
            let (ow, oh) = (old.width as usize, old.height as usize);
            let plane = |map: &Vec<u32>, blank: u32| -> Vec<u32> {
                if map.is_empty() {
                    return Vec::new();
                }
                remap.fill_plane(blank, copies, &place, &|i| map[i], &|u, v| {
                    let [b] = sample_seamless(u, v, blend, |u, v| [packed_bilinear(map, ow, oh, u, v)]);
                    b.iter().fold(0u32, |px, c| px << 8 | (c + 0.5).clamp(0.0, 255.0) as u32)
                })
            };
            let plane = |(of, blank): PackedPlane| plane(of(old), blank);
            let mut new = PackedPbrMaps {
                width: w,
                height: h,
                base: plane(BASE_PLANE),
                aorm: plane(AORM_PLANE),
                emissive: plane(EMISSIVE_PLANE),
                glow: old.glow,
                normal: plane(NORMAL_PLANE),
            };
            remap.turn_packed(&mut new.normal);
            if let Some(effect) = fill.mask_effect {
                stack.lay_out_mask_maps(fill.id, effect, new);
                return;
            }
            stack.set_fill_packed_maps(fill.id, new);
        }
        FillMaps::Float(old) => {
            let plane = |tex: &crate::material_graph::Tex2D, blank: [f32; 4]| -> crate::material_graph::Tex2D {
                if tex.data.is_empty() {
                    return Texture { width: tex.width, height: tex.height, data: Vec::new() };
                }
                let same = copies && (tex.width, tex.height) == old_size;
                let data = remap.fill_plane(blank, same, &place, &|i| tex.data[i], &|u, v| sample_seamless(u, v, blend, |u, v| [tex.sample_wrap(u, v)])[0]);
                Texture { width: w, height: h, data }
            };
            let mut new = crate::material_graph::PbrTextureSet {
                base_color: plane(&old.base_color, [0.5, 0.5, 0.5, 1.0]),
                metallic: plane(&old.metallic, [0.0, 0.0, 0.0, 1.0]),
                roughness: plane(&old.roughness, [0.5, 0.5, 0.5, 1.0]),
                height: plane(&old.height, [0.5, 0.5, 0.5, 1.0]),
                normal: plane(&old.normal, crate::material_graph::PbrTextureSet::DEFAULT_NORMAL),
                ao: plane(&old.ao, crate::material_graph::PbrTextureSet::DEFAULT_AO),
                emissive: plane(&old.emissive, crate::material_graph::PbrTextureSet::DEFAULT_EMISSIVE),
                custom: old.custom.iter().map(|(name, tex)| (name.clone(), plane(tex, [0.0; 4]))).collect(),
            };
            remap.turn(&mut new.normal.data, Turn::apply);
            stack.set_fill_pbr_maps(fill.id, Some(new));
        }
    }
    stack.set_layer_uv_transform(fill.id, ProjectionMode::Uv, 1.0, 0.0, 0.0, 0.0, fill.hardness, 0.0);
}

/// The texture size that the sizes of all these layers are whole multiples of.
fn common_size(paint: &[SlotPaint]) -> Option<(u32, u32)> {
    let size = (paint.iter().map(|p| p.stack.width).min()?, paint.iter().map(|p| p.stack.height).min()?);
    let fits = |p: &SlotPaint| times_of(p.stack, size).is_some_and(|k| (size.0 * k, size.1 * k) == (p.stack.width, p.stack.height));
    paint.iter().all(fits).then_some(size)
}

fn times_of(stack: &MaterialLayerStack, size: (u32, u32)) -> Option<u32> {
    stack.width.checked_div(size.0)
}

/// Lays out new UVs for the remeshed surface and moves the painted layers in `paint` to them, as
/// one step of the history of each. Writes the UVs and the chart of each face into `new_attrs`.
/// Returns `None`, with the layers untouched, when that is not possible.
#[allow(clippy::too_many_arguments)]
pub(super) fn transfer(
    old: &GeometryStore,
    old_attrs: &AttributeStore,
    new: &GeometryStore,
    surf: &super::extract::Surface,
    new_attrs: &mut AttributeStore,
    paint: &mut [SlotPaint],
    voxel: f32,
) -> Option<(PaintReport, Option<PaintState>)> {
    let mut report = PaintReport::default();
    let quads = surf.quads.as_slice();
    let (tc, vc) = (old.tri_count(), old.vertex_count());
    if paint.iter().any(|p| p.stack.udim_cols * p.stack.udim_rows != 1) {
        return None;
    }
    let corner = old_attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let per_vertex = old_attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).filter(|u| u.len() == vc);
    let expanded: Vec<[f32; 2]>;
    let raw: &[[f32; 2]] = match (corner, per_vertex) {
        (Some(uv), _) => uv,
        (None, Some(uv)) => {
            expanded = old.tri_indices.iter().map(|&v| uv[v as usize]).collect();
            &expanded
        }
        _ => return None,
    };
    let size = common_size(paint)?;
    // Triangles outside the square are painted where they wrap to.
    let wrapped: Vec<[f32; 2]>;
    let uv = if raw.iter().flatten().all(|c| (0.0..=1.0).contains(c)) {
        raw
    } else {
        wrapped = raw.chunks_exact(3).flat_map(|t| tri_uvs_to_atlas_px([t[0], t[1], t[2]], 1, 1, 1, 1)).collect();
        &wrapped
    };
    let old_dirs = match old_attrs.get(AttrDomain::Face, CHART_ATTR) {
        Some(AttrColumn::U8(d)) => Some(d.as_slice()),
        _ => None,
    };
    let old_scale = match old_attrs.get(AttrDomain::Mesh, TEXEL_SCALE_ATTR) {
        Some(AttrColumn::F32(s)) => s.first().copied().filter(|s| s.is_finite() && *s > 0.0),
        _ => None,
    };
    // The faces took the direction of the surface they came from along with the other face values.
    let prior = match new_attrs.get(AttrDomain::Face, CHART_ATTR) {
        Some(AttrColumn::U8(d)) if d.len() == quads.len() && old_scale.is_some() => Some(d.clone()),
        _ => None,
    };
    let clock = super::now();
    let Some(layout) = layout(&new.px, &new.py, &new.pz, quads, prior.as_deref(), old_scale, size) else {
        return None;
    };
    report.stage_ms[0] = super::ms(clock);
    let old_side = OldSide { geom: old, attrs: old_attrs, uv, charts: old_dirs.zip(old_scale) };
    let mut state = None;
    match paint {
        [SlotPaint { slot: None, stack }] => {
            let covered = move_layers(&old_side, new, surf, quads, &layout, None, stack, voxel, &mut report);
            let kept = PaintState::after(size, layout.scale, covered, &layout.uv);
            new_attrs.set_column(AttrDomain::Mesh, LAYOUT_ATTR, AttrColumn::U64(vec![kept.name()]));
            state = Some(kept);
        }
        _ => {
            new_attrs.remove(AttrDomain::Mesh, LAYOUT_ATTR);
            let slots = face_slots(new_attrs);
            for SlotPaint { slot, stack } in paint {
                let mine: Vec<u32> = (0..quads.len() as u32).filter(|&q| slot.is_none_or(|slot| slots.get(q as usize).copied().unwrap_or(0) == slot)).collect();
                let quads: Vec<[u32; 4]> = mine.iter().map(|&q| quads[q as usize]).collect();
                // Whole multiples keep every chart on whole texels.
                let times = times_of(stack, size)?;
                let part = Layout {
                    uv: Vec::new(),
                    dir: Vec::new(),
                    quad_chart: mine.iter().map(|&q| layout.quad_chart[q as usize]).collect(),
                    charts: layout.charts.iter().map(|&(d, at)| (d, at.map(|c| c * times as i32))).collect(),
                    scale: layout.scale * times as f32,
                    size: (stack.width, stack.height),
                };
                let side = OldSide { charts: old_side.charts.map(|(d, s)| (d, s * times as f32)), ..old_side };
                move_layers(&side, new, surf, &quads, &part, Some((*slot, &mine)), stack, voxel, &mut report);
            }
        }
    }
    report.transferred = true;
    report.charts = layout.charts.len() as u32;
    report.texel_scale = layout.scale;
    report.texel_scale_before = old_scale.unwrap_or(0.0);
    new_attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(layout.uv));
    new_attrs.set_column(AttrDomain::Face, CHART_ATTR, AttrColumn::U8(layout.dir));
    new_attrs.set_column(AttrDomain::Mesh, TEXEL_SCALE_ATTR, AttrColumn::F32(vec![layout.scale]));
    Some((report, state))
}

/// The surface before a remesh.
#[derive(Clone, Copy)]
struct OldSide<'a> {
    geom: &'a GeometryStore,
    attrs: &'a AttributeStore,
    /// Three corners per triangle, within the square.
    uv: &'a [[f32; 2]],
    /// The chart of each face with the texels per unit of length, if the layout was made here.
    charts: Option<(&'a [u8], f32)>,
}

/// Moves the layers of `stack` to `layout`. With `only`, `quads` and the layout are for these quads of the new mesh, and the
/// paint comes from the old faces of that material. Returns the texels that the quads cover, if they are all quads.
#[allow(clippy::too_many_arguments)]
fn move_layers(
    side: &OldSide,
    new: &GeometryStore,
    surf: &super::extract::Surface,
    quads: &[[u32; 4]],
    layout: &Layout,
    only: Option<(Option<u32>, &[u32])>,
    stack: &mut MaterialLayerStack,
    voxel: f32,
    report: &mut PaintReport,
) -> Vec<u64> {
    let old = side.geom;
    let slot_maps = stack.slot_maps.clone().filter(|slots| slots.step == stack.history_position());
    // What a material shows comes from its own triangles.
    let mine = only.and_then(|(slot, _)| slot).map(|slot| crate::slot_part::triangles_of(old, side.attrs, slot));
    let pick = |all: &[u32], each: usize| -> Option<Vec<u32>> {
        mine.as_ref().map(|mine| mine.iter().flat_map(|&t| all[t as usize * each..][..each].iter().copied()).collect())
    };
    let (tris, faces) = (pick(&old.tri_indices, 3), pick(&old.tri_to_face, 1));
    let uv: Option<Vec<[f32; 2]>> = mine.as_ref().map(|mine| mine.iter().flat_map(|&t| side.uv[t as usize * 3..][..3].iter().copied()).collect());
    let faces = faces.as_deref().unwrap_or(&old.tri_to_face);
    let old_slots = if slot_maps.is_some() { face_slots(side.attrs) } else { Vec::new() };
    let wanted = Wanted {
        turns: slot_maps.as_ref().is_some_and(|slots| slots.maps.values().any(|maps| !maps.normal.is_empty())) || has_normals(&stack.layers) || stack.has_foreign_normals(),
        slots: slot_maps.is_some().then_some((&old_slots, faces)),
    };
    let old_surface = OldSurface {
        px: &old.px,
        py: &old.py,
        pz: &old.pz,
        tris: tris.as_deref().unwrap_or(&old.tri_indices),
        uv: uv.as_deref().unwrap_or(side.uv),
        // Texels of the old layout do not tell the materials apart, so none is taken over as it is.
        chart: side.charts.filter(|_| slot_maps.is_none()).map(|(d, s)| (d, faces, s)),
    };
    let near = |q: usize| {
        let q = only.map_or(q, |(_, whole)| whole[q] as usize);
        let v = surf.quads[q].map(|v| surf.vert_tri[v as usize]);
        let near = [surf.quad_tri[q], v[0], v[1], v[2], v[3], u32::MAX];
        match &mine {
            Some(mine) => near.map(|t| mine.binary_search(&t).map_or(u32::MAX, |t| t as u32)),
            None => near,
        }
    };
    let mut remap = build_remap(&old_surface, &new.px, &new.py, &new.pz, quads, &near, layout, voxel as f64, wanted);
    let covered = if only.is_none() { remap.covered(&new.px, &new.py, &new.pz, quads, layout) } else { Vec::new() };
    remap.widen(None);
    for (sum, ms) in report.stage_ms[1..4].iter_mut().zip(remap.stage_ms) {
        *sum += ms;
    }
    let clock = super::now();
    stack.begin_edit();
    stack.keep_mesh_maps_for_undo();
    remap_layers(&mut stack.layers, &remap);
    remap.move_maps(stack);
    remap_fills(stack, &remap, slot_maps.as_deref());
    report.stage_ms[4] += super::ms(clock);
    let clock = super::now();
    stack.invalidate_layer_caches();
    stack.end_edit(true);
    report.stage_ms[5] += super::ms(clock);
    report.texels_copied += remap.copied;
    report.texels_resampled += remap.resampled;
    report.texels_new += remap.unmatched;
    covered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dynamesh::{DynaMeshError, DynaMeshParams, DynaSize};
    use crate::{Mesh, primitives};

    fn corner_uvs(mesh: &Mesh) -> Vec<[f32; 2]> {
        let tc = mesh.geom.tri_count();
        match mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3) {
            Some(uv) => uv.to_vec(),
            None => {
                let uv = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).expect("UVs");
                mesh.geom.tri_indices.iter().map(|&v| uv[v as usize]).collect()
            }
        }
    }

    /// A colour for every point of space: slow waves and fine ones a dozen texels long.
    fn colour(p: [f64; 3]) -> [f32; 3] {
        [
            (0.5 + 0.3 * (5.0 * p[0] + 1.0).sin() + 0.15 * (90.0 * p[1]).sin()) as f32,
            (0.5 + 0.3 * (4.0 * p[1]).sin() + 0.15 * (90.0 * p[2]).sin()) as f32,
            (0.5 + 0.3 * (6.0 * p[2] + 2.0).sin() + 0.15 * (90.0 * p[0]).sin()) as f32,
        ]
    }

    /// Hard-edged bands.
    fn bands(p: [f64; 3]) -> f32 {
        if ((p[1] * 6.0).floor() as i64) & 1 == 0 { 1.0 } else { 0.0 }
    }

    /// Only this part of the model is painted.
    fn painted(p: [f64; 3]) -> bool {
        p[0] + 0.3 * p[1] > -0.35
    }

    /// Visits every texel on the mesh with its point in space.
    fn texels(mesh: &Mesh, size: (u32, u32), mut visit: impl FnMut(usize, [f64; 3])) {
        let uv = corner_uvs(mesh);
        let pos = Positions { px: &mesh.geom.px, py: &mesh.geom.py, pz: &mesh.geom.pz };
        for t in 0..mesh.geom.tri_count() {
            let c: [[f64; 2]; 3] = std::array::from_fn(|k| [uv[t * 3 + k][0] as f64 * size.0 as f64, uv[t * 3 + k][1] as f64 * size.1 as f64]);
            let p: [[f64; 3]; 3] = std::array::from_fn(|k| pos.at(mesh.geom.tri_indices[t * 3 + k]));
            raster(c, (size.0 as i32, size.1 as i32), |x, y, w| {
                visit(y as usize * size.0 as usize + x as usize, std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a]));
            });
        }
    }

    fn paint_layer(stack: &mut MaterialLayerStack) -> (&mut PaintChannels, &mut TiledTex) {
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut stack.layers[0].kind else { panic!("paint layer") };
        (std::sync::Arc::make_mut(channels), std::sync::Arc::make_mut(paint_alpha))
    }

    fn paint(mesh: &Mesh, stack: &mut MaterialLayerStack) {
        let size = (stack.width, stack.height);
        let (channels, alpha) = paint_layer(stack);
        texels(mesh, size, |at, p| {
            if painted(p) {
                let c = colour(p);
                channels.base_color.data[at] = [c[0], c[1], c[2], 1.0];
                channels.roughness.data[at] = [bands(p)];
                alpha.data[at] = [1.0; 4];
            }
        });
    }

    struct Accuracy {
        /// Colour where fully painted, in decibels.
        colour_db: f64,
        /// Colour where the paint fades out: a tint of the unpainted grey shows here.
        edge_db: f64,
        bands_db: f64,
        /// Painted texels that should not be, and unpainted ones that should, away from the border.
        wrong_cover: usize,
        texels: usize,
    }

    fn accuracy(mesh: &Mesh, stack: &mut MaterialLayerStack) -> Accuracy {
        let size = (stack.width, stack.height);
        let (channels, alpha) = paint_layer(stack);
        let (mut se, mut n, mut edge_se, mut edge_n, mut band_se, mut band_n, mut wrong, mut total) = (0.0f64, 0usize, 0.0f64, 0usize, 0.0f64, 0usize, 0usize, 0usize);
        texels(mesh, size, |at, p| {
            total += 1;
            let a = alpha.data[at][0];
            let margin = p[0] + 0.3 * p[1] + 0.35;
            if margin.abs() > 0.03 && (a > 0.5) != painted(p) {
                wrong += 1;
            }
            let want = colour(p);
            let got = channels.base_color.data[at];
            let err: f64 = (0..3).map(|k| ((got[k] - want[k]) as f64).powi(2)).sum();
            if a > 0.999 {
                se += err;
                n += 3;
                // Away from the edges of the bands, where a texel is one or the other.
                if ((p[1] * 6.0) - (p[1] * 6.0).round()).abs() > 0.08 {
                    band_se += ((channels.roughness.data[at][0] - bands(p)) as f64).powi(2);
                    band_n += 1;
                }
            } else if a > 0.02 {
                edge_se += err;
                edge_n += 3;
            }
            assert!(got.iter().all(|c| (-1e-4..=1.0001).contains(c)), "colour out of range: {got:?}");
            let r = channels.roughness.data[at][0];
            assert!((-1e-4..=1.0001).contains(&r), "roughness out of range: {r}");
        });
        let db = |se: f64, n: usize| if n == 0 { f64::INFINITY } else { -10.0 * (se / n as f64).max(1e-12).log10() };
        Accuracy { colour_db: db(se, n), edge_db: db(edge_se, edge_n), bands_db: db(band_se, band_n), wrong_cover: wrong, texels: total }
    }

    #[test]
    fn paint_survives_remeshes_and_later_ones_copy_it() {
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        let mut stack = MaterialLayerStack::new(1024, 1024);
        stack.add_paint_layer("paint");
        paint(&mesh, &mut stack);
        let before = accuracy(&mesh, &mut stack);
        assert!(before.colour_db > 80.0 && before.wrong_cover == 0);
        let original = paint_layer(&mut stack).0.base_color.to_texture();
        let history = stack.history_position();

        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.04), ..Default::default() };
        let mut reports = Vec::new();
        let mut results = Vec::new();
        for round in 0..4 {
            // In full each time: with no edit there would be nothing to do.
            let report = crate::dynamesh::with_test_incremental(false, || mesh.dynamesh_painted(&params, None, &mut stack)).expect("remesh").paint;
            let a = accuracy(&mesh, &mut stack);
            println!(
                "round {round}: {} charts, {} copied, {} resampled, {} new, scale {} | colour {:.1} dB, edge {:.1} dB, bands {:.1} dB, wrong cover {} of {}",
                report.charts, report.texels_copied, report.texels_resampled, report.texels_new, report.texel_scale, a.colour_db, a.edge_db, a.bands_db, a.wrong_cover, a.texels
            );
            reports.push(report);
            results.push(a);
        }
        assert!(reports.iter().all(|r| r.transferred));
        // The first remesh resamples everything, once.
        assert_eq!(reports[0].texels_copied, 0);
        assert!(results[0].colour_db > 36.0, "{}", results[0].colour_db);
        assert!(results[0].edge_db > 30.0, "{}", results[0].edge_db);
        assert!(results[0].wrong_cover == 0);
        // Later remeshes keep the scale and copy nearly every texel.
        for r in &reports[1..] {
            assert_eq!(r.texel_scale.to_bits(), reports[0].texel_scale.to_bits());
            assert!(r.texels_copied as f64 > 0.97 * (r.texels_copied + r.texels_resampled + r.texels_new) as f64, "{r:?}");
        }
        // So the paint does not fade with the number of remeshes. What is left is the surface
        // itself settling by a small part of a voxel under paint that stays where it was.
        assert!(results[3].colour_db > results[1].colour_db - 0.5, "{} then {}", results[1].colour_db, results[3].colour_db);
        assert!(results[3].colour_db > results[0].colour_db - 1.5, "{} then {}", results[0].colour_db, results[3].colour_db);
        assert!(results[3].wrong_cover <= 2);

        // Each remesh is one step of the stack's history.
        assert_eq!(stack.history_position(), history + 4);
        for _ in 0..4 {
            assert!(stack.undo());
            assert!(mesh.undo());
        }
        assert_eq!(paint_layer(&mut stack).0.base_color.to_texture().data, original.data);
        let again = accuracy(&mesh, &mut stack);
        assert!(again.colour_db > 80.0);
    }

    /// Moves the vertices within `radius` of vertex `v` along its normal, less towards the rim.
    fn push(mesh: &mut Mesh, v: usize, radius: f32, by: f32) {
        let g = &mut mesh.geom;
        let (at, n) = ([g.px[v], g.py[v], g.pz[v]], [g.nx[v], g.ny[v], g.nz[v]]);
        for v in 0..g.vertex_count() {
            let d = ((g.px[v] - at[0]).powi(2) + (g.py[v] - at[1]).powi(2) + (g.pz[v] - at[2]).powi(2)).sqrt() / radius;
            if d < 1.0 {
                let k = by * (1.0 - d * d).powi(2);
                g.px[v] += n[0] * k;
                g.py[v] += n[1] * k;
                g.pz[v] += n[2] * k;
            }
        }
        mesh.pbvh.invalidate();
        mesh.geom.recompute_normals_full();
    }

    /// Per quad, by where its corners are: its slot.
    fn by_place(mesh: &Mesh) -> std::collections::HashMap<[[u32; 3]; 4], usize> {
        let g = &mesh.geom;
        let at = |v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]].map(f32::to_bits);
        (0..g.tri_count() / 2).map(|q| ([0, 1, 2, 5].map(|k| at(g.tri_indices[q * 6 + k])), q)).collect()
    }

    /// The texels of quad `q`.
    fn texels_with(uv: &[[f32; 2]], q: usize, size: u32) -> Vec<usize> {
        let mut out = Vec::new();
        for t in [q * 2, q * 2 + 1] {
            let c: [[f64; 2]; 3] = std::array::from_fn(|k| uv[t * 3 + k].map(|x| x as f64 * size as f64));
            raster(c, (size as i32, size as i32), |x, y, _| out.push(y as usize * size as usize + x as usize));
        }
        out
    }

    /// Strokes on a painted sphere, each with a remesh that is held against one in full.
    fn strokes_on_paint(voxel: f32, size: u32, rounds: usize, seed: u64, borders: bool) {
        use crate::dynamesh::with_test_incremental;
        with_test_incremental(true, || {
            let params = DynaMeshParams { size: DynaSize::EdgeLength(voxel), ..Default::default() };
            let mut mesh = primitives::make_uv_sphere(1.0, 192, 96);
            let mut stack = MaterialLayerStack::new(size, size);
            stack.add_fill_layer("below", [0.2, 0.3, 0.4, 1.0], 0.0, 0.5, 0.5);
            let id = stack.add_paint_layer("paint");
            stack.layers.rotate_left(1);
            paint(&mesh, &mut stack);
            // Paint above the fill, with a mask of its own.
            stack.layers.rotate_left(1);
            stack.edit_layer_mask(id, |mask| mask.bitmap = Some(std::sync::Arc::new(TiledTex::new(size, size, [1.0]))));
            mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh");
            stack.evaluate_dirty();
            let mut dice = seed;
            let mut roll = || {
                dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (dice >> 40) as f32 / (1u64 << 24) as f32
            };
            let (mut in_part, mut worst) = (0, f64::INFINITY);
            for round in 0..rounds {
                let v = (roll() * mesh.geom.vertex_count() as f32) as usize;
                push(&mut mesh, v, 0.1 + 0.2 * roll(), 0.25 * roll() - 0.1);
                let (mut full_mesh, mut full_stack) = (mesh.clone(), stack.clone());
                let full = full_mesh.dynamesh_painted(&params, None, &mut full_stack).expect("remesh");
                assert!(!full.incremental);
                let before = (mesh.geom.clone(), mesh.attrs.clone(), by_place(&mesh), corner_uvs(&mesh));
                let layers = |stack: &MaterialLayerStack| {
                    let MaterialLayerKind::Paint { channels, paint_alpha } = &stack.layers[1].kind else { panic!("paint layer") };
                    (channels.base_color.to_texture().data, channels.roughness.to_texture().data, paint_alpha.to_texture().data)
                };
                let was = layers(&stack);
                let shown = stack.composite.base_color.data.clone();
                let report = mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh");
                let p = report.paint;
                assert!(p.transferred);
                let now = layers(&stack);
                let to_blend = stack.dirty_tile_count();
                stack.evaluate_dirty();
                if !report.incremental {
                    continue;
                }
                in_part += 1;
                assert!(!borders || to_blend * 3 < (size / 64) * (size / 64), "round {round}: only a part is blended again, not {to_blend} tiles");
                let (uv, places) = (corner_uvs(&mesh), by_place(&mesh));
                // No two quads share a texel, and the kept picture of the layout is right.
                let laid = |uv: &[[f32; 2]]| {
                    let (mut owner, mut shared) = (vec![u32::MAX; (size * size) as usize], 0usize);
                    for q in 0..uv.len() / 6 {
                        for at in texels_with(uv, q, size) {
                            shared += usize::from(owner[at] != u32::MAX && owner[at] != q as u32);
                            owner[at] = q as u32;
                        }
                    }
                    (owner, shared)
                };
                let ((owner, shared), had) = (laid(&uv), laid(&before.3).1);
                let kept = mesh.dyna_state.as_ref().unwrap().paint().unwrap();
                assert!(kept.is_exact(&uv), "round {round}: the sum over the UVs");
                let differ = owner.iter().enumerate().filter(|(i, o)| (**o != u32::MAX) != (kept.covered()[i >> 6] >> (i & 63) & 1 == 1)).count();
                // UVs are rounded, so a texel centre right on an edge can go either way.
                assert!(shared <= had + 8 && differ <= 8, "round {round}: {shared} texels shared by two quads after {had}, {differ} not as noted");
                // Quads that did not move keep their UVs and every texel.
                let (mut stayed, mut unmoved) = (0, 0);
                for (place, &q) in &places {
                    let Some(&o) = before.2.get(place) else { continue };
                    unmoved += 1;
                    let same = uv[q * 6..q * 6 + 6] == before.3[o * 6..o * 6 + 6];
                    if same {
                        stayed += 1;
                        for at in texels_with(&uv, q, size) {
                            assert!(now.0[at] == was.0[at] && now.1[at] == was.1[at] && now.2[at] == was.2[at], "round {round}: texel {at} of a kept quad");
                        }
                    }
                }
                assert!(stayed == unmoved && unmoved * 10 > places.len() * 8, "round {round}: {stayed} of {unmoved} quads that did not move keep their UVs, of {}", places.len());
                // The paint on the redone quads is what a remesh in full puts there.
                let theirs = (corner_uvs(&full_mesh), by_place(&full_mesh), layers(&full_stack));
                let (mut error, mut n, mut cover) = (0.0f64, 0usize, 0usize);
                let mean = |uv: &[[f32; 2]], q: usize, tex: &(Vec<[f32; 4]>, Vec<[f32; 1]>, Vec<[f32; 4]>)| {
                    let list = texels_with(uv, q, size);
                    let sum = list.iter().fold([0.0f64; 5], |s, &at| [s[0] + tex.0[at][0] as f64, s[1] + tex.0[at][1] as f64, s[2] + tex.0[at][2] as f64, s[3] + tex.1[at][0] as f64, s[4] + tex.2[at][0] as f64]);
                    (list.len() >= 6).then(|| sum.map(|s| s / list.len() as f64))
                };
                for (place, &q) in &places {
                    if before.2.contains_key(place) {
                        continue;
                    }
                    let Some(&f) = theirs.1.get(place) else { continue };
                    let (Some(a), Some(b)) = (mean(&uv, q, &now), mean(&theirs.0, f, &theirs.2)) else { continue };
                    if a[4] > 0.999 && b[4] > 0.999 {
                        error += (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
                        n += 3;
                    }
                    cover += usize::from((a[4] - b[4]).abs() > 0.35);
                }
                let db = if n == 0 { f64::INFINITY } else { -10.0 * (error / n as f64).max(1e-12).log10() };
                worst = worst.min(db);
                println!(
                    "round {round}: {} of {} quads redone, {} charts met, {} copied, {} resampled, {} new, {db:.1} dB from a remesh in full over {n}, {cover} covered otherwise",
                    report.redone[2], places.len(), p.charts, p.texels_copied, p.texels_resampled, p.texels_new
                );
                assert!(db > 30.0 && cover <= 2, "round {round}: {db} dB, {cover}");
                // What is shown is what blending everything again shows.
                let mut whole = stack.clone();
                whole.invalidate_layer_caches();
                whole.evaluate_dirty();
                assert!(whole.composite.base_color.data == stack.composite.base_color.data, "round {round}: colour shown");
                assert!(whole.composite.roughness.data == stack.composite.roughness.data, "round {round}: roughness shown");
                assert!(whole.composite.normal.data == stack.composite.normal.data, "round {round}: normals shown");
                assert!(stack.gutter_is_exact(&mesh), "round {round}: texture borders");
                // Undo and redo, both histories.
                use crate::mesh_delta::same_mesh_state;
                let after = (mesh.geom.clone(), mesh.attrs.clone(), stack.composite.base_color.data.clone());
                assert!(mesh.undo() && stack.undo());
                assert!(same_mesh_state(&mesh.geom, &mesh.attrs, &before.0, &before.1), "round {round}: undo");
                assert!(layers(&stack) == was, "round {round}: undo of the paint");
                stack.sync_uv_gutter(&mesh);
                stack.evaluate_dirty();
                assert!(stack.composite.base_color.data == shown, "round {round}: undo shows what was shown");
                assert!(mesh.redo() && stack.redo());
                assert!(same_mesh_state(&mesh.geom, &mesh.attrs, &after.0, &after.1), "round {round}: redo");
                assert!(layers(&stack) == now, "round {round}: redo of the paint");
                stack.sync_uv_gutter(&mesh);
                stack.evaluate_dirty();
                assert!(stack.composite.base_color.data == after.2, "round {round}: redo shows the same");
            }
            println!("{in_part} of {rounds} in part, worst {worst:.1} dB");
            assert!(in_part * 10 >= rounds * 8, "{in_part} of {rounds}");
        });
    }

    #[test]
    fn strokes_keep_the_paint_beside_them_and_move_the_paint_under_them() {
        strokes_on_paint(0.04, 1024, 24, 7, false);
    }

    #[test]
    fn strokes_on_a_fine_painted_mesh_redo_only_a_part_of_the_texture_and_its_borders() {
        strokes_on_paint(0.018, 2048, 5, 3, true);
    }

    #[test]
    fn a_remesh_that_would_lose_the_paint_changes_nothing() {
        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.1), ..Default::default() };
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 16);
        let mut tiles = MaterialLayerStack::new_udim(64, 64, 2, 1);
        tiles.add_paint_layer("paint");
        let (before, steps) = (mesh.geom.px.clone(), tiles.history_position());
        assert_eq!(mesh.dynamesh_painted(&params, None, &mut tiles).unwrap_err(), DynaMeshError::PaintCannotFollow);
        assert_eq!(mesh.geom.px, before);
        assert_eq!(tiles.history_position(), steps);
        assert!(!mesh.undo(), "a refused remesh leaves no step");
    }

    #[test]
    fn a_mask_made_from_the_shape_follows_a_remesh_and_its_undo() {
        use crate::material_graph::LayerBlendMode;
        use crate::material_layers::{MaskEffectOp, bake_mesh_maps};
        let mut mesh = primitives::make_uv_sphere(1.0, 48, 24);
        let mut stack = MaterialLayerStack::new(256, 256);
        let id = stack.add_fill_layer("paint", [1.0, 0.0, 0.0, 1.0], 0.0, 0.5, 0.0);
        stack.set_mesh_maps(bake_mesh_maps(&mut mesh, 256, 256, 8, 4));
        let gradient = MaskEffectOp::PositionGenerator { axis: 1, min_val: 0.3, max_val: 0.7, invert: false };
        stack.edit_layer_mask(id, |mask| mask.push_effect(gradient, LayerBlendMode::Normal, 1.0));
        let shown = |mesh: &mut Mesh, stack: &mut MaterialLayerStack| {
            // A stack that was blended before it heard of the other UVs still ends up the same.
            stack.evaluate_dirty();
            stack.sync_uv_gutter(mesh);
            stack.evaluate_dirty();
            stack.composite.base_color.data.clone()
        };
        let contrast_of_the_halves = |mesh: &Mesh, image: &[[f32; 4]]| {
            let (mut low, mut high) = ((0.0, 0), (0.0, 0));
            texels(mesh, (256, 256), |at, p| {
                let side = if p[1] < -0.6 { &mut low } else if p[1] > 0.6 { &mut high } else { return };
                *side = (side.0 + image[at][0] as f64, side.1 + 1);
            });
            (low.0 / low.1 as f64 - high.0 / high.1 as f64).abs()
        };
        let before = shown(&mut mesh, &mut stack);
        let contrast = contrast_of_the_halves(&mesh, &before);
        assert!(contrast > 0.3, "{contrast}");
        mesh.dynamesh_painted(&DynaMeshParams { size: DynaSize::EdgeLength(0.05), ..Default::default() }, None, &mut stack).expect("remesh");
        let after = shown(&mut mesh, &mut stack);
        let kept = contrast_of_the_halves(&mesh, &after);
        assert!((kept - contrast).abs() < 0.05, "{contrast} then {kept}");
        assert!(mesh.undo() && stack.undo());
        assert!(shown(&mut mesh, &mut stack) == before);
        assert!(mesh.redo() && stack.redo());
        assert!(shown(&mut mesh, &mut stack) == after);
    }

    #[test]
    fn paint_on_uvs_outside_the_square_follows_the_remesh() {
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        let mut stack = MaterialLayerStack::new(512, 512);
        stack.add_paint_layer("paint");
        paint(&mesh, &mut stack);
        // Painting wraps each triangle into the square, so the same paint shows on these.
        let mut uv = corner_uvs(&mesh);
        for (t, corners) in uv.chunks_exact_mut(3).enumerate() {
            let by = [[0.0, 0.0], [1.0, 0.0], [-3.0, 2.0]][t / 7 % 3];
            corners.iter_mut().for_each(|c| *c = [c[0] + by[0], c[1] + by[1]]);
        }
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.04), ..Default::default() };
        assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
        let after = accuracy(&mesh, &mut stack);
        assert!(after.colour_db > 30.0, "{}", after.colour_db);
        assert_eq!(after.wrong_cover, 0, "of {}", after.texels);
    }

    /// Visits every texel on the mesh with its point in space and the tangent, bitangent and normal of
    /// its triangle.
    fn framed_texels(mesh: &Mesh, size: u32, mut each: impl FnMut(usize, [f64; 3], [[f64; 3]; 3])) {
        let uv = corner_uvs(mesh);
        let pos = Positions { px: &mesh.geom.px, py: &mesh.geom.py, pz: &mesh.geom.pz };
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let unit = |a: [f64; 3]| a.map(|x| x / dot(a, a).sqrt());
        for t in 0..mesh.geom.tri_count() {
            let c: [[f64; 2]; 3] = std::array::from_fn(|k| uv[t * 3 + k].map(|c| f64::from(c) * f64::from(size)));
            let p: [[f64; 3]; 3] = std::array::from_fn(|k| pos.at(mesh.geom.tri_indices[t * 3 + k]));
            let (d1, d2): ([f64; 3], [f64; 3]) = (std::array::from_fn(|a| p[1][a] - p[0][a]), std::array::from_fn(|a| p[2][a] - p[0][a]));
            let (u1, v1, u2, v2) = (c[1][0] - c[0][0], c[1][1] - c[0][1], c[2][0] - c[0][0], c[2][1] - c[0][1]);
            let sign = (u1 * v2 - u2 * v1).signum();
            let n = unit(cross(d1, d2));
            let tangent = unit(std::array::from_fn(|k| (v2 * d1[k] - v1 * d2[k]) * sign));
            let frame = [tangent, cross(n, tangent).map(|x| x * sign), n];
            raster(c, (size as i32, size as i32), |x, y, w| {
                each((y as u32 * size + x as u32) as usize, std::array::from_fn(|a| w[0] * p[0][a] + w[1] * p[1][a] + w[2] * p[2][a]), frame);
            });
        }
    }

    #[test]
    fn an_imported_normal_map_turns_with_the_uvs() {
        const SIZE: u32 = 512;
        for mirrored in [false, true] {
            let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
            if mirrored {
                let uv = corner_uvs(&mesh).into_iter().map(|[u, v]| [1.0 - u, v]).collect();
                mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
            }
            // Bumps that lean one way in space, whatever the UVs.
            let lean = |n: [f64; 3]| {
                let d = [n[0] + 0.4, n[1] + 0.3, n[2] - 0.35];
                d.map(|x| x / dot(d, d).sqrt())
            };
            let mut normal = vec![0x0080_80FFi32; (SIZE * SIZE) as usize];
            framed_texels(&mesh, SIZE, |at, _, frame| {
                let d = lean(frame[2]);
                normal[at] = frame.iter().fold(0, |px, axis| px << 8 | ((dot(d, *axis) * 0.5 + 0.5) * 255.0).round() as i32);
            });
            let mut stack = MaterialLayerStack::new(SIZE, SIZE);
            let id = stack.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
            let maps = PackedPbrMaps::new(SIZE, SIZE, &vec![0x0040_4040; (SIZE * SIZE) as usize], None, None).and_then(|maps| maps.with_normals(&normal));
            assert!(stack.set_fill_packed_maps(id, maps.expect("maps")));
            let error = |mesh: &Mesh, stack: &mut MaterialLayerStack| -> f64 {
                stack.mark_full_dirty();
                stack.evaluate_dirty();
                let (mut sum, mut n) = (0.0, 0usize);
                framed_texels(mesh, SIZE, |at, p, frame| {
                    if p[1].abs() < 0.9 {
                        let shown = stack.composite.normal.data[at];
                        let d: [f64; 3] = std::array::from_fn(|k| (0..3).map(|a| (f64::from(shown[a]) * 2.0 - 1.0) * frame[a][k]).sum());
                        sum += (dot(d, lean(frame[2])) / dot(d, d).sqrt()).clamp(-1.0, 1.0).acos().to_degrees();
                        n += 1;
                    }
                });
                sum / n as f64
            };
            let before = error(&mesh, &mut stack);
            let params = DynaMeshParams { size: DynaSize::EdgeLength(0.04), ..Default::default() };
            assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
            let first = error(&mesh, &mut stack);
            crate::dynamesh::with_test_incremental(false, || mesh.dynamesh_painted(&params, None, &mut stack)).expect("remesh");
            let second = error(&mesh, &mut stack);
            println!("normals off by {before:.2}, {first:.2} and {second:.2} degrees");
            assert!(before < 1.0 && first < 3.0 && second < first + 0.5, "{before}, {first}, {second}");
        }
    }

    #[test]
    fn materials_that_share_their_uvs_each_keep_their_maps() {
        const SIZE: u32 = 256;
        let flat = |colour: i32| PackedPbrMaps::new(64, 64, &[colour; 64 * 64], None, None).expect("maps");
        // The slot of a face, by the side its middle lies on.
        let two_materials = |mesh: &mut Mesh| {
            let g = &mesh.geom;
            let mut slots = vec![0u32; g.tri_to_face.iter().max().map_or(0, |&f| f as usize + 1)];
            for t in 0..g.tri_count() {
                let y: f32 = (0..3).map(|k| g.py[g.tri_indices[t * 3 + k] as usize]).sum();
                slots[g.tri_to_face[t] as usize] = u32::from(y > 0.0);
            }
            mesh.attrs.columns.insert((AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()), AttrColumn::U32(slots));
        };
        let wrong = |mesh: &Mesh, stack: &mut MaterialLayerStack| -> usize {
            stack.mark_full_dirty();
            stack.evaluate_dirty();
            let mut wrong = 0;
            texels(mesh, (SIZE, SIZE), |at, p| {
                let [r, g, ..] = stack.composite.base_color.data[at];
                wrong += usize::from(p[1].abs() > 0.05 && (g > r) != (p[1] > 0.0));
            });
            wrong
        };
        let made = |mesh: &Mesh| {
            let mut stack = MaterialLayerStack::new(SIZE, SIZE);
            let id = stack.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
            stack.set_fill_packed_maps(id, flat(0x00FF_0000));
            stack.set_slot_maps(id, 0, flat(0x00FF_0000));
            stack.set_slot_maps(id, 1, flat(0x0000_FF00));
            stack.sync_uv_gutter(mesh);
            stack
        };
        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.04), ..Default::default() };

        // Each material in its own part of the square.
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        two_materials(&mut mesh);
        let mut stack = made(&mesh);
        assert!(stack.join_slot_maps(&mesh) && !stack.has_slot_maps());
        assert_eq!(wrong(&mesh, &mut stack), 0);
        // A single set of maps stays as it is, whatever the slots.
        let mut single = MaterialLayerStack::new(SIZE, SIZE);
        let id = single.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
        single.set_slot_maps(id, 0, flat(0x00FF_0000));
        assert!(single.join_slot_maps(&mesh));
        let MaterialLayerKind::Fill { maps: Some(maps), .. } = &single.layers[0].kind else { panic!("maps") };
        assert_eq!(maps.size(), (64, 64));
        mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh");
        assert_eq!(wrong(&mesh, &mut stack), 0);

        // Both on the same texels: only a new layout has room for them.
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        two_materials(&mut mesh);
        let whole = corner_uvs(&mesh);
        let uv = whole.chunks_exact(3).flat_map(|c| {
            let low = c.iter().map(|c| c[1]).sum::<f32>() < 1.5;
            [0, 1, 2].map(|k| [c[k][0], c[k][1] * 2.0 - if low { 0.0 } else { 1.0 }])
        }).collect();
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uv));
        let mut stack = made(&mesh);
        assert!(!stack.join_slot_maps(&mesh) && stack.has_slot_maps());
        assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
        assert!(!stack.has_slot_maps());
        assert_eq!(wrong(&mesh, &mut stack), 0);
        // Undone and done again, it is the same.
        assert!(stack.undo() && mesh.undo());
        assert!(stack.has_slot_maps());
        mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh");
        assert_eq!(wrong(&mesh, &mut stack), 0);
    }

    #[test]
    fn quads_smaller_than_texels_show_their_paint() {
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_paint_layer("paint");
        let (_, alpha) = paint_layer(&mut stack);
        (0..256 * 256).for_each(|at| alpha.data[at] = [1.0; 4]);
        let blank = |mesh: &Mesh, stack: &mut MaterialLayerStack| -> usize {
            stack.sync_uv_gutter(mesh);
            let uv = corner_uvs(mesh);
            let (_, alpha) = paint_layer(stack);
            let at = |c: f32| ((c / 3.0 * 256.0) as usize).min(255);
            uv.chunks_exact(3).filter(|t| alpha.data[at(t[0][1] + t[1][1] + t[2][1]) * 256 + at(t[0][0] + t[1][0] + t[2][0])][0] < 0.99).count()
        };
        for size in [0.02, 0.015] {
            let params = DynaMeshParams { size: DynaSize::EdgeLength(size), ..Default::default() };
            assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
            assert_eq!(blank(&mesh, &mut stack), 0, "at {size}");
        }
    }

    #[test]
    fn a_mesh_without_uvs_is_remeshed_beside_its_layers() {
        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.1), ..Default::default() };
        let mut mesh = primitives::make_uv_sphere(1.0, 32, 16);
        mesh.attrs.columns.retain(|(_, name), _| name != semantic::UV0);
        let mut stack = MaterialLayerStack::new(64, 64);
        stack.add_paint_layer("paint");
        let steps = stack.history_position();
        let report = mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh");
        assert!(!report.paint.transferred);
        assert_eq!(stack.history_position(), steps);
    }

    #[test]
    fn an_imported_texture_in_a_fill_layer_follows_the_remesh() {
        let mut mesh = primitives::make_uv_sphere(1.0, 96, 48);
        let mut stack = MaterialLayerStack::new(512, 512);
        let id = stack.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
        // A texture that repeats smoothly, laid over the UVs twice, turned and shifted.
        let side = 128usize;
        let wave = |c: f32| (128.0 + 100.0 * (std::f32::consts::TAU * c).sin()).round() as i32;
        let base: Vec<i32> = (0..side * side)
            .map(|i| wave((i % side) as f32 / side as f32 + 0.5 / side as f32) << 16 | wave((i / side) as f32 / side as f32 + 0.5 / side as f32) << 8 | 0x40)
            .collect();
        assert!(stack.set_fill_packed_maps(id, PackedPbrMaps::new(side as u32, side as u32, &base, None, None).expect("maps")));
        let (tiling, offset, rotation) = (2.0f32, [0.1f32, 0.3f32], 0.4f32);
        assert!(stack.set_layer_uv_transform(id, ProjectionMode::Uv, tiling, offset[0], offset[1], rotation, 4.0, 0.0));
        // Red and green the fill shows at a point of the sphere, from the UVs the sphere was made with.
        let expected = |p: [f64; 3]| -> Option<[f32; 2]> {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let v = 1.0 - (p[1] / r).clamp(-1.0, 1.0).acos() / std::f64::consts::PI;
            let u = p[2].atan2(p[0]).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU;
            // Away from the poles and from the column where the sphere's own UVs run backwards.
            if !(0.15..0.85).contains(&v) || !(0.05..0.9).contains(&u) {
                return None;
            }
            let (sin, cos) = rotation.sin_cos();
            let (cu, cv) = (u as f32 - 0.5, v as f32 - 0.5);
            let (tu, tv) = ((cu * cos - cv * sin) * tiling + 0.5 + offset[0], (cu * sin + cv * cos) * tiling + 0.5 + offset[1]);
            Some([128.0 + 100.0 * (std::f32::consts::TAU * tu).sin(), 128.0 + 100.0 * (std::f32::consts::TAU * tv).sin()])
        };
        let error = |mesh: &Mesh, stack: &MaterialLayerStack| -> f64 {
            let MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } = &stack.layers[0].kind else { panic!("packed fill") };
            assert_eq!((maps.width, maps.height), (512, 512));
            assert_eq!((stack.layers[0].projection_tiling, stack.layers[0].uv_offset, stack.layers[0].uv_rotation_rad), (1.0, [0.0; 2], 0.0));
            let (mut sum, mut n) = (0.0f64, 0usize);
            texels(mesh, (512, 512), |at, p| {
                if let Some(want) = expected(p) {
                    let px = maps.base[at];
                    sum += ((px >> 16 & 0xFF) as f64 - want[0] as f64).abs() + ((px >> 8 & 0xFF) as f64 - want[1] as f64).abs();
                    n += 2;
                    assert_eq!(px & 0xFF, 0x40, "blank bled in at {} {}", at % 512, at / 512);
                }
            });
            assert!(n > 100_000);
            sum / n as f64
        };
        let params = DynaMeshParams { size: DynaSize::EdgeLength(0.04), ..Default::default() };
        assert!(mesh.dynamesh_painted(&params, None, &mut stack).expect("remesh").paint.transferred);
        let first = error(&mesh, &stack);
        let second_report = crate::dynamesh::with_test_incremental(false, || mesh.dynamesh_painted(&params, None, &mut stack)).expect("remesh").paint;
        let second = error(&mesh, &stack);
        println!("fill: mean error {first:.2} of 255 after the first remesh, {second:.2} after the second");
        // The sphere is made of flat faces, so its own UVs are a little off the round formula.
        assert!(first < 4.0, "{first}");
        assert!(second_report.texels_copied > 50 * second_report.texels_resampled);
        assert!(second < first + 0.5, "{first} then {second}");
        // Undo gives the texture and its placement back as they were imported.
        assert!(stack.undo() && stack.undo());
        let MaterialLayerKind::Fill { maps: Some(FillMaps::Packed(maps)), .. } = &stack.layers[0].kind else { panic!("packed fill") };
        assert_eq!(maps.base, base.iter().map(|&px| px as u32).collect::<Vec<_>>());
        assert_eq!((stack.layers[0].projection_tiling, stack.layers[0].uv_offset, stack.layers[0].uv_rotation_rad), (tiling, offset, rotation));
    }

    #[test]
    fn charts_are_few_flat_and_even() {
        let mut mesh = primitives::make_icosphere(1.0, 5);
        mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(0.03), ..Default::default() }, None).expect("remesh");
        let quads: Vec<[u32; 4]> = mesh.geom.tri_indices.chunks_exact(6).map(|q| [q[0], q[1], q[2], q[5]]).collect();
        let layout = layout(&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz, &quads, None, None, (2048, 2048)).expect("fits");
        assert!(layout.charts.len() <= 40, "{} charts", layout.charts.len());
        let pos = Positions { px: &mesh.geom.px, py: &mesh.geom.py, pz: &mesh.geom.pz };
        // Texels per unit of area on each quad, against what the scale promises.
        let mut density: Vec<f64> = (0..quads.len())
            .map(|q| {
                let uv = |k: usize| [layout.uv[q * 6 + k][0] as f64 * 2048.0, layout.uv[q * 6 + k][1] as f64 * 2048.0];
                let texel_area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                let p = quads[q].map(|v| pos.at(v));
                let world_area = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
                    let (e, f) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
                    0.5 * ((e[1] * f[2] - e[2] * f[1]).powi(2) + (e[2] * f[0] - e[0] * f[2]).powi(2) + (e[0] * f[1] - e[1] * f[0]).powi(2)).sqrt()
                };
                let t = texel_area(uv(0), uv(1), uv(2)) + texel_area(uv(3), uv(4), uv(5));
                assert!(t > 0.0, "quad {q} is folded over in its chart");
                t / ((world_area(p[0], p[1], p[2]) + world_area(p[0], p[2], p[3])) * (layout.scale as f64).powi(2))
            })
            .collect();
        density.sort_by(f64::total_cmp);
        let (worst, low, mean) = (density[0], density[density.len() / 20], density.iter().sum::<f64>() / density.len() as f64);
        println!("{} charts, density mean {mean:.3}, lowest twentieth {low:.3}, worst {worst:.3}", layout.charts.len());
        assert!(mean > 0.88 && low > 0.75 && worst > 0.4, "mean {mean}, low {low}, worst {worst}");
        assert!(layout.uv.iter().flatten().all(|c| (0.0..=1.0).contains(c)));
    }

    #[test]
    fn blank_parts_of_a_texture_move_like_the_rest() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.uv_smart_project(0.95, 0.02);
        let uv = mesh.extract_triangle_uvs();
        let turned: Vec<[f32; 2]> = uv.iter().map(|&[u, v]| [1.0 - v, u]).collect();
        let mut tex = TiledTex::<2>::new(320, 320, [0.1, 0.7]);
        for i in 0..40 {
            tex.data[(130 + i) * 320 + 100 + i] = [0.9, i as f32 / 40.0];
        }
        // The same, but no tile counts as blank.
        let mut full = tex.clone();
        for tile in 0..full.tile_count() {
            let own = std::sync::Arc::new((*full.tiles()[tile]).clone());
            full.swap_tile(tile, own);
        }
        assert_eq!(tex.painted_tile_count(), 2);
        assert_eq!(full.painted_tile_count(), full.tile_count());
        let weight = |x: usize, y: usize| [((x * 7 + y * 3) % 5) as f32 / 4.0, 1.0];
        for (new, size) in [(&uv, (640, 640)), (&turned, (320, 320)), (&turned, (448, 448)), (&uv, (192, 192))] {
            let old = Sheet { uv: &uv, size: (320, 320), grid: (1, 1) };
            let moved = Move::between(&mesh.geom, old, Sheet { uv: new, size, grid: (1, 1) }, &|t| t as u32, false);
            for (weighted, nearest) in [(false, false), (true, false), (false, true)] {
                let apply = |tex: &TiledTex<2>| {
                    let tiles = vec![[SOME; 2]; tex.tile_count()];
                    let weights = weighted.then_some(Weights { at: &weight, tiles: &tiles });
                    let moved = moved.remap.apply(tex, weights, nearest);
                    (0..(moved.width * moved.height) as usize).map(|i| moved.data[i]).collect::<Vec<_>>()
                };
                let (some, all) = (apply(&tex), apply(&full));
                assert!(some.iter().any(|px| px[0] > 0.5), "the line is there at {size:?}");
                assert!(some.iter().zip(&all).all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)), "{size:?}, weights {weighted}, nearest {nearest}");
            }
        }
    }
}
