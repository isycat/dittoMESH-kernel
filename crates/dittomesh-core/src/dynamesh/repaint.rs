//! Texture paint through an incremental remesh.
//!
//! Quads that stay as they are keep their UVs, and so every texel on them. A quad that was made anew
//! goes into the chart it borders on, at the place its position gives it there, when the texture is
//! free at that place. The others form charts of their own in free parts of the texture. Only the
//! texels of the redone quads are written.
//!
//! When something does not fit, nothing is changed and the caller remeshes in full, which lays
//! everything out again.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};

use super::paint::{
    CHART_ATTR, Layout, NEAR, OldSurface, PAD, PaintReport, Positions, Remap, TEXEL_SCALE_ATTR, TexelMap, VACATED, dot, facing, fill_remap,
    find, flat_of, frames, join_charts, planes_fit, raster, remap_layers, Wanted,
};
use super::rays::{SendPtr, par_fill};
use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::det_hash::DetHashMap;
use crate::geometry::GeometryStore;
use crate::material_layers::MaterialLayerStack;
use crate::paint_tile_engine::DIRTY_TILE_SHIFT;
use crate::pool::parallel_for;

const TILE: i32 = 1 << DIRTY_TILE_SHIFT;
/// Room for a new chart is looked for in steps of this many texels.
const CELL: usize = 8;
/// More loose charts than this mean that the layout no longer suits the shape.
const MOST_LOOSE: usize = 2000;

/// What a painted remesh leaves behind for the next one.
#[derive(Clone, Debug)]
pub(super) struct PaintState {
    size: (u32, u32),
    scale: f32,
    /// The texels that the layout covers, row by row.
    covered: Vec<u64>,
    /// [`uv_sum`] of the layout.
    uv_sum: u64,
}

fn slot_hash(slot: usize, uv: &[[f32; 2]]) -> u64 {
    let mut h = (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for c in uv {
        h = (h ^ (u64::from(c[0].to_bits()) | u64::from(c[1].to_bits()) << 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^= h >> 32;
    }
    h
}

/// A sum over the UVs of all quads, six corners each, that tells whether anyone changed them.
fn uv_sum(uv: &[[f32; 2]]) -> u64 {
    const PART: usize = 16_384;
    let nq = uv.len() / 6;
    par_fill(nq.div_ceil(PART), |c| (c * PART..((c + 1) * PART).min(nq)).fold(0u64, |sum, q| sum.wrapping_add(slot_hash(q, &uv[q * 6..q * 6 + 6]))))
        .into_iter()
        .fold(0, u64::wrapping_add)
}

impl PaintState {
    pub fn after(size: (u32, u32), scale: f32, covered: Vec<u64>, uv: &[[f32; 2]]) -> Self {
        Self { size, scale, covered, uv_sum: uv_sum(uv) }
    }

    pub fn bytes(&self) -> usize {
        self.covered.len() * 8
    }

    /// The report of a remesh that had nothing to do.
    pub fn unchanged(&self) -> PaintReport {
        PaintReport { transferred: true, texel_scale: self.scale, texel_scale_before: self.scale, ..Default::default() }
    }

    /// The name of the layout, for [`super::paint::LAYOUT_ATTR`].
    pub fn name(&self) -> u64 {
        self.uv_sum
    }

    /// Whether the mesh still has the layout this describes, and `stack` can be repainted in part.
    pub fn fits(&self, geom: &GeometryStore, attrs: &AttributeStore, stack: &MaterialLayerStack) -> bool {
        let Some(uv) = attrs.get_vec2(AttrDomain::Corner, semantic::UV0) else { return false };
        let nq = geom.tri_count() / 2;
        let scale = match attrs.get(AttrDomain::Mesh, TEXEL_SCALE_ATTR) {
            Some(AttrColumn::F32(s)) => s.first().copied(),
            _ => None,
        };
        uv.len() == geom.tri_indices.len()
            && uv.len() == nq * 6
            && chart_column(attrs).is_some_and(|d| d.len() == nq)
            && scale.is_some_and(|s| s.to_bits() == self.scale.to_bits())
            && (stack.width, stack.height) == self.size
            && self.size.0 % TILE as u32 == 0
            && self.size.1 % CELL as u32 == 0
            && stack.udim_cols * stack.udim_rows == 1
            && !stack.has_foreign_normals()
            && planes_fit(&stack.layers, self.size)
            && uv_sum(uv) == self.uv_sum
    }
}

pub(super) fn chart_column(attrs: &AttributeStore) -> Option<&[u8]> {
    match attrs.get(AttrDomain::Face, CHART_ATTR) {
        Some(AttrColumn::U8(d)) => Some(d),
        _ => None,
    }
}

/// A quad that gets new UVs.
pub(super) struct NewQuad {
    /// Its slot once the mesh is patched.
    pub slot: u32,
    /// Its vertices, numbered as in the patched mesh, and where they are.
    pub corners: [u32; 4],
    pub at: [[f32; 3]; 4],
    /// Old triangles it was made from, others `u32::MAX`.
    pub near: [u32; NEAR],
    /// The direction (1 to 14) its surface had, or 0.
    pub prior: u8,
}

/// What an incremental remesh is about to do.
pub(super) struct Work {
    pub quads: Vec<NewQuad>,
    /// Quads around those that stay: the slot they have now, and their vertices as in the patched mesh.
    pub fixed: Vec<(u32, [u32; 4])>,
    /// The slots of all quads that do not stay as they are.
    pub gone: Vec<u32>,
    /// Old triangles around the redone quads.
    pub around: Vec<u32>,
    pub new_vc: usize,
}

/// New UVs for the redone quads, and where their texels come from.
pub(super) struct Repaint {
    pub slots: Vec<u32>,
    pub uv: Vec<[[f32; 2]; 6]>,
    /// 1 to 14.
    pub dir: Vec<u8>,
    remap: Remap,
    covered: Vec<u64>,
    /// Tiles that lost or may have lost texels, those and the ones that only gained some, and the
    /// UVs of every triangle that reaches the first.
    pub emptied: Vec<u32>,
    pub touched: Vec<u32>,
    pub triangles: Vec<[[f32; 2]; 3]>,
    pub report: PaintReport,
}

/// The smallest box of whole texels around some corners.
fn bounds(c: &[[f64; 2]; 4]) -> [i32; 4] {
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in c {
        for a in 0..2 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    [lo[0].floor() as i32, lo[1].floor() as i32, hi[0].floor() as i32, hi[1].floor() as i32]
}

fn quad_raster(c: &[[f64; 2]; 4], size: (i32, i32), mut visit: impl FnMut(i32, i32)) {
    for t in [[c[0], c[1], c[2]], [c[0], c[2], c[3]]] {
        raster(t, size, |x, y, _| visit(x, y));
    }
}

/// The tiles of a texture, marked or not.
struct Tiles {
    cols: i32,
    rows: i32,
    marked: Vec<bool>,
}

impl Tiles {
    fn new((w, h): (i32, i32)) -> Self {
        let (cols, rows) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        Self { cols, rows, marked: vec![false; (cols * rows) as usize] }
    }

    /// The marked or unmarked tiles that a box widened by `room` meets.
    fn under(&self, b: [i32; 4], room: i32) -> impl Iterator<Item = usize> + use<> {
        let cols = self.cols;
        let span = |lo: i32, hi: i32, n: i32| ((lo - room).max(0) >> DIRTY_TILE_SHIFT)..=((hi + room) >> DIRTY_TILE_SHIFT).min(n - 1);
        let (xs, ys) = (span(b[0], b[2], self.cols), span(b[1], b[3], self.rows));
        ys.flat_map(move |y| xs.clone().map(move |x| (y * cols + x) as usize))
    }

    fn mark(&mut self, b: [i32; 4], room: i32) {
        for tile in self.under(b, room) {
            self.marked[tile] = true;
        }
    }

    fn list(&self) -> Vec<u32> {
        (0..self.marked.len() as u32).filter(|&t| self.marked[t as usize]).collect()
    }
}

/// Which chart each texel of some tiles belongs to: its number and one, or 0.
struct Owners {
    cols: usize,
    slot: Vec<u32>,
    of: Vec<AtomicU16>,
}

impl Owners {
    fn new(tiles: &Tiles) -> Self {
        let mut slot = vec![u32::MAX; tiles.marked.len()];
        let list = tiles.list();
        list.iter().enumerate().for_each(|(n, &t)| slot[t as usize] = n as u32);
        Self { cols: tiles.cols as usize, slot, of: (0..list.len() << (2 * DIRTY_TILE_SHIFT)).map(|_| AtomicU16::new(0)).collect() }
    }

    #[inline]
    fn at(&self, x: i32, y: i32) -> Option<&AtomicU16> {
        let (x, y, side) = (x as usize, y as usize, TILE as usize);
        let slot = self.slot[(y >> DIRTY_TILE_SHIFT) * self.cols + (x >> DIRTY_TILE_SHIFT)];
        (slot != u32::MAX).then(|| &self.of[(slot as usize) << (2 * DIRTY_TILE_SHIFT) | (y & (side - 1)) << DIRTY_TILE_SHIFT | (x & (side - 1))])
    }
}

/// Free places for new charts.
struct Room {
    w: usize,
    h: usize,
    taken: Vec<bool>,
}

impl Room {
    fn of(covered: &[u64], (w, h): (i32, i32)) -> Self {
        let words = w as usize / 64;
        let (cw, ch) = (w as usize / CELL, h as usize / CELL);
        let total = cw * ch;
        let mut taken: Vec<bool> = Vec::with_capacity(total);
        // SAFETY: every row `0..ch` (all `cw * ch` elements) is initialized below before read.
        unsafe { taken.set_len(total) };
        let dst_ptr = SendPtr(taken.as_mut_ptr());
        parallel_for(ch, 16, |y_start, y_end| {
            let dst_ptr = dst_ptr;
            for cy in y_start..y_end {
                // SAFETY: each chunk owns disjoint rows `cy * cw .. (cy + 1) * cw`.
                let row = unsafe { std::slice::from_raw_parts_mut(dst_ptr.0.add(cy * cw), cw) };
                for word in 0..words {
                    let bits = (cy * CELL..(cy + 1) * CELL).fold(0, |all, y| all | covered[y * words + word]);
                    let bytes = bits.to_le_bytes();
                    let base = word * 8;
                    for k in 0..8 {
                        row[base + k] = bytes[k] != 0;
                    }
                }
            }
        });
        Self { w: cw, h: ch, taken }
    }

    /// The first free place for a box of texels, which it then takes.
    fn take(&mut self, size: [i32; 2]) -> Option<[i32; 2]> {
        let (cw, ch) = ((size[0] as usize).div_ceil(CELL), (size[1] as usize).div_ceil(CELL));
        if cw > self.w || ch > self.h {
            return None;
        }
        for cy in 0..=self.h - ch {
            let mut cx = 0;
            while cx + cw <= self.w {
                // The last column in the way, if any: the box cannot start before it.
                let blocked = (cy..cy + ch).filter_map(|y| self.taken[y * self.w + cx..y * self.w + cx + cw].iter().rposition(|&t| t)).max();
                let Some(last) = blocked else {
                    (cy..cy + ch).for_each(|y| self.taken[y * self.w + cx..y * self.w + cx + cw].fill(true));
                    return Some([(cx * CELL) as i32, (cy * CELL) as i32]);
                };
                cx += last + 1;
            }
        }
        None
    }
}

/// Lays the redone quads out and finds the sources of their texels, all without a change to the mesh
/// or the paint. `None` when the layout has no room for them.
pub(super) fn prepare(geom: &GeometryStore, attrs: &AttributeStore, state: &PaintState, work: &Work, voxel: f32) -> Option<Repaint> {
    let clock = super::now();
    let mut report = state.unchanged();
    let old = OldSurface {
        px: &geom.px,
        py: &geom.py,
        pz: &geom.pz,
        tris: &geom.tri_indices,
        uv: attrs.get_vec2(AttrDomain::Corner, semantic::UV0)?,
        chart: Some((chart_column(attrs)?, geom.tri_to_face.as_slice(), state.scale)),
    };
    let (frames, s) = (frames(), f64::from(state.scale));
    let size = (state.size.0 as i32, state.size.1 as i32);
    let old_at = |slot: u32| -> [[f64; 3]; 4] {
        [0, 1, 2, 5].map(|k| {
            let v = geom.tri_indices[slot as usize * 6 + k] as usize;
            [geom.px[v], geom.py[v], geom.pz[v]].map(f64::from)
        })
    };
    let texels = |at: &[[f64; 3]; 4], dir: u8, origin: [i32; 2]| -> [[f64; 2]; 4] {
        let f = &frames[dir as usize];
        at.map(|p| [dot(p, f[1]) * s + f64::from(origin[0]), dot(p, f[2]) * s + f64::from(origin[1])])
    };

    // The redone quads and those around them as a mesh of their own.
    let nr = work.quads.len();
    let fixed_flat: Vec<(u8, [i32; 2])> = par_fill(work.fixed.len(), |n| flat_of(&old, &frames, state.size, work.fixed[n].0 as usize * 2));
    if fixed_flat.iter().any(|f| f.0 == 0) {
        return None;
    }
    let mut local = vec![u32::MAX; work.new_vc];
    let (mut px, mut py, mut pz) = (Vec::new(), Vec::new(), Vec::new());
    let mut take = |corners: [u32; 4], at: [[f32; 3]; 4]| -> [u32; 4] {
        std::array::from_fn(|k| {
            let v = &mut local[corners[k] as usize];
            if *v == u32::MAX {
                *v = px.len() as u32;
                px.push(at[k][0]);
                py.push(at[k][1]);
                pz.push(at[k][2]);
            }
            *v
        })
    };
    let mut quads: Vec<[u32; 4]> = work.quads.iter().map(|q| take(q.corners, q.at)).collect();
    quads.extend(work.fixed.iter().map(|&(slot, corners)| {
        let at = [0, 1, 2, 5].map(|k| {
            let v = geom.tri_indices[slot as usize * 6 + k] as usize;
            [geom.px[v], geom.py[v], geom.pz[v]]
        });
        take(corners, at)
    }));
    let prior: Vec<u8> = work.quads.iter().map(|q| q.prior).chain(fixed_flat.iter().map(|f| f.0)).collect();
    let is_fixed: Vec<bool> = (0..quads.len()).map(|q| q >= nr).collect();
    let pos = Positions { px: &px, py: &py, pz: &pz };
    let mut facing = facing(&pos, px.len(), &quads, Some(&prior), &is_fixed);
    join_charts(&mut facing, &is_fixed);
    let (dir, across) = (&facing.dir, &facing.across);
    let new_at: Vec<[[f64; 3]; 4]> = quads[..nr].iter().map(|q| q.map(|v| pos.at(v))).collect();

    // Quads join the chart of the nearest fixed quad that faces the same way.
    let mut origin: Vec<Option<[i32; 2]>> = vec![None; nr];
    let mut line: Vec<u32> = (nr as u32..quads.len() as u32).collect();
    let mut next = 0;
    while next < line.len() {
        let q = line[next] as usize;
        next += 1;
        let here = if q < nr { origin[q] } else { Some(fixed_flat[q - nr].1) };
        for &r in &across[q] {
            if (r as usize) < nr && dir[r as usize] == dir[q] && origin[r as usize].is_none() {
                origin[r as usize] = here;
                line.push(r);
            }
        }
    }

    // The tiles where texels are let go or may be taken.
    let mut tiles = Tiles::new(size);
    let old_box = |slot: usize| {
        let uv = &old.uv[slot * 6..slot * 6 + 6];
        bounds(&[0, 1, 2, 5].map(|k| [f64::from(uv[k][0]) * f64::from(size.0), f64::from(uv[k][1]) * f64::from(size.1)]))
    };
    let mut stays = vec![true; geom.tri_count() / 2];
    for &slot in &work.gone {
        tiles.mark(old_box(slot as usize), 2);
        stays[slot as usize] = false;
    }
    for q in 0..nr {
        if let Some(origin) = origin[q] {
            tiles.mark(bounds(&texels(&new_at[q], dir[q], origin)), PAD + 1);
        }
    }
    // Every quad that stays and reaches them, wherever it is on the mesh.
    const PART: usize = 16_384;
    let staying: Vec<u32> = par_fill(stays.len().div_ceil(PART), |c| {
        let slots = c * PART..((c + 1) * PART).min(stays.len());
        slots.filter(|&q| stays[q] && tiles.under(old_box(q), 2).any(|t| tiles.marked[t])).map(|q| q as u32).collect::<Vec<u32>>()
    })
    .concat();
    let flats: Vec<(u8, [i32; 2])> = par_fill(staying.len(), |n| flat_of(&old, &frames, state.size, staying[n] as usize * 2));

    // Number the charts met, and write down whose the texels in these tiles are.
    let mut charts: Vec<(u8, [i32; 2])> = Vec::new();
    let mut number: DetHashMap<(u8, [i32; 2]), u16> = DetHashMap::default();
    let mut chart_of = |chart: (u8, [i32; 2])| -> Option<u16> {
        if let Some(&n) = number.get(&chart) {
            return Some(n);
        }
        let n = u16::try_from(charts.len()).ok().filter(|&n| n < u16::MAX / 2)?;
        charts.push(chart);
        number.insert(chart, n);
        Some(n)
    };
    let mut staying_chart = Vec::with_capacity(staying.len());
    for &(d, o) in &flats {
        staying_chart.push(chart_of((d.checked_sub(1)?, o))?);
    }
    let mut chart: Vec<Option<u16>> = Vec::with_capacity(nr);
    for q in 0..nr {
        chart.push(match origin[q] {
            Some(o) => Some(chart_of((dir[q], o))?),
            None => None,
        });
    }
    let words = size.0 as usize / 64;
    let mut covered = state.covered.clone();
    let emptied = tiles.list();
    for &tile in &emptied {
        let (tx, ty) = (tile as i32 % tiles.cols, tile as i32 / tiles.cols);
        for y in ty * TILE..((ty + 1) * TILE).min(size.1) {
            covered[y as usize * words + tx as usize] = 0;
        }
    }
    let owners = Owners::new(&tiles);
    let bits = SendPtr(covered.as_mut_ptr());
    parallel_for(staying.len(), 1024, |from, to| {
        let bits = bits;
        let mut cur_word = usize::MAX;
        let mut cur_mask = 0u64;
        for n in from..to {
            let c = staying_chart[n];
            quad_raster(&texels(&old_at(staying[n]), flats[n].0 - 1, flats[n].1), size, |x, y| {
                let word = y as usize * words + (x >> 6) as usize;
                let bit = 1u64 << (x & 63);
                if word == cur_word {
                    cur_mask |= bit;
                } else {
                    if cur_mask != 0 {
                        // SAFETY: the texel lies in the texture, and `covered` is only written like this here.
                        unsafe { AtomicU64::from_ptr(bits.0.add(cur_word)) }.fetch_or(cur_mask, Ordering::Relaxed);
                    }
                    cur_word = word;
                    cur_mask = bit;
                }
                if let Some(owner) = owners.at(x, y) {
                    owner.fetch_max(c + 1, Ordering::Relaxed);
                }
            });
        }
        if cur_mask != 0 {
            // SAFETY: the texel lies in the texture, and `covered` is only written like this here.
            unsafe { AtomicU64::from_ptr(bits.0.add(cur_word)) }.fetch_or(cur_mask, Ordering::Relaxed);
        }
    });
    let is_covered = |covered: &[u64], x: i32, y: i32| covered[y as usize * words + (x >> 6) as usize] >> (x & 63) & 1 == 1;

    // A redone quad goes to its place in its chart if no one is there and no other chart is near.
    let mut mine: Vec<(i32, i32)> = Vec::new();
    for q in 0..nr {
        let Some(c) = chart[q] else { continue };
        let place = texels(&new_at[q], dir[q], charts[c as usize].1);
        let b = bounds(&place);
        mine.clear();
        let inside = b[0] >= PAD && b[1] >= PAD && b[2] < size.0 - PAD && b[3] < size.1 - PAD;
        let fits = inside && {
            quad_raster(&place, size, |x, y| mine.push((x, y)));
            !mine.iter().any(|&(x, y)| is_covered(&covered, x, y))
                && (b[1] - PAD..=b[3] + PAD).all(|y| {
                    (b[0] - PAD..=b[2] + PAD).all(|x| !is_covered(&covered, x, y) || owners.at(x, y).is_some_and(|o| o.load(Ordering::Relaxed) == c + 1))
                })
        };
        if !fits {
            chart[q] = None;
            continue;
        }
        for &(x, y) in &mine {
            covered[y as usize * words + (x >> 6) as usize] |= 1 << (x & 63);
            if let Some(owner) = owners.at(x, y) {
                owner.store(c + 1, Ordering::Relaxed);
            }
        }
    }

    // The others make charts of their own.
    let mut loose: Vec<u32> = (0..nr as u32).filter(|&q| chart[q as usize].is_none()).collect();
    if !loose.is_empty() {
        let mut room = Room::of(&covered, size);
        let mut made = 0;
        for _ in 0..8 {
            let mut parent: Vec<u32> = (0..nr as u32).collect();
            let mut free = vec![false; nr];
            loose.iter().for_each(|&q| free[q as usize] = true);
            for &q in &loose {
                for &r in &across[q as usize] {
                    if (r as usize) < nr && free[r as usize] && dir[r as usize] == dir[q as usize] {
                        let (a, b) = (find(&mut parent, q), find(&mut parent, r));
                        parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
            let mut members: Vec<(u32, u32)> = loose.iter().map(|&q| (find(&mut parent, q), q)).collect();
            members.sort_unstable();
            let mut boxes: Vec<([i32; 4], &[(u32, u32)])> = members
                .chunk_by(|a, b| a.0 == b.0)
                .map(|group| {
                    let around = group.iter().map(|&(_, q)| bounds(&texels(&new_at[q as usize], dir[q as usize], [0; 2])));
                    (around.fold([i32::MAX, i32::MAX, i32::MIN, i32::MIN], |a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]), group)
                })
                .collect();
            boxes.sort_by_key(|(b, group)| (std::cmp::Reverse(b[3] - b[1]), std::cmp::Reverse(b[2] - b[0]), group[0].0));
            made += boxes.len();
            if made > MOST_LOOSE {
                return None;
            }
            let mut again = Vec::new();
            for (b, group) in boxes {
                let place = room.take([b[2] - b[0] + 1 + 2 * PAD, b[3] - b[1] + 1 + 2 * PAD])?;
                let first = group[0].1 as usize;
                let at = (dir[first], [place[0] + PAD - b[0], place[1] + PAD - b[1]]);
                let c = u16::try_from(charts.len()).ok()?;
                charts.push(at);
                tiles.mark([place[0] + PAD, place[1] + PAD, place[0] + PAD + b[2] - b[0], place[1] + PAD + b[3] - b[1]], 2);
                for &(_, q) in group {
                    let corners = texels(&new_at[q as usize], at.0, at.1);
                    mine.clear();
                    quad_raster(&corners, size, |x, y| mine.push((x, y)));
                    // A part that lies over another one in the flat view goes into the next chart.
                    if mine.iter().any(|&(x, y)| is_covered(&covered, x, y)) {
                        again.push(q);
                        continue;
                    }
                    mine.iter().for_each(|&(x, y)| covered[y as usize * words + (x >> 6) as usize] |= 1 << (x & 63));
                    chart[q as usize] = Some(c);
                }
            }
            loose = again;
            if loose.is_empty() {
                break;
            }
        }
        if !loose.is_empty() {
            return None;
        }
    }
    let quad_chart: Vec<u32> = chart.iter().map(|c| c.map(u32::from)).collect::<Option<_>>()?;
    let uv: Vec<[[f32; 2]; 6]> = par_fill(nr, |q| {
        let (d, origin) = charts[quad_chart[q] as usize];
        let c = texels(&new_at[q], d, origin).map(|t| [(t[0] / f64::from(size.0)) as f32, (t[1] / f64::from(size.1)) as f32]);
        [c[0], c[1], c[2], c[0], c[2], c[3]]
    });
    report.charts = charts.len() as u32;
    report.stage_ms[0] = super::ms(clock);

    // Where the texels come from. What a quad left and none took is blank again.
    let clock = super::now();
    let touched = tiles.list();
    let mut src = TexelMap::of_tiles(state.size, touched.clone());
    for (n, &tile) in touched.iter().enumerate() {
        let (tx, ty) = (tile as i32 % tiles.cols, tile as i32 / tiles.cols);
        let texels = src.tile_mut(n);
        for (row, y) in (ty * TILE..((ty + 1) * TILE).min(size.1)).enumerate() {
            let word = y as usize * words + tx as usize;
            let mut left = state.covered[word] & !covered[word];
            while left != 0 {
                texels[row * TILE as usize + left.trailing_zeros() as usize] = VACATED;
                left &= left - 1;
            }
        }
    }
    for q in 0..nr {
        let (d, origin) = charts[quad_chart[q] as usize];
        quad_raster(&texels(&new_at[q], d, origin), size, |x, y| src.set(x as usize, y as usize, VACATED));
    }
    let layout = Layout { uv: Vec::new(), dir: Vec::new(), quad_chart, charts, scale: state.scale, size: state.size };
    let near = |q: usize| work.quads[q].near;
    let mut remap = fill_remap(&old, Positions { px: &px, py: &py, pz: &pz }, &quads[..nr], &near, &layout, f64::from(voxel), &[], state.covered.clone(), src, Some(&work.around), Wanted::default());
    remap.widen(Some(&covered));
    remap.keep_part();
    report.stage_ms[1..4].copy_from_slice(&remap.stage_ms);
    report.stage_ms[1] = super::ms(clock) - remap.stage_ms[1] - remap.stage_ms[2];
    report.texels_copied = remap.copied;
    report.texels_resampled = remap.resampled;
    report.texels_new = remap.unmatched;

    let corners = |uv: &[[f32; 2]]| [[uv[0], uv[1], uv[2]], [uv[3], uv[4], uv[5]]];
    let triangles = staying.iter().flat_map(|&q| corners(&old.uv[q as usize * 6..q as usize * 6 + 6])).chain(uv.iter().flat_map(|uv| corners(uv))).collect();
    let dir = layout.quad_chart.iter().map(|&c| layout.charts[c as usize].0 + 1).collect();
    Some(Repaint { slots: work.quads.iter().map(|q| q.slot).collect(), uv, dir, remap, covered, emptied, touched, triangles, report })
}

impl Repaint {
    /// Moves the texels, as one step of the history of `stack`.
    pub fn paint(&mut self, stack: &mut MaterialLayerStack) {
        let clock = super::now();
        stack.begin_edit();
        if stack.has_mesh_maps() {
            stack.keep_mesh_maps_for_undo();
        }
        remap_layers(&mut stack.layers, &self.remap);
        self.remap.move_maps(stack);
        self.report.stage_ms[4] = super::ms(clock);
        let clock = super::now();
        stack.show_tiles(self.remap.tiles().to_vec());
        stack.end_edit(true);
        self.report.stage_ms[5] = super::ms(clock);
    }
}

impl PaintState {
    /// Takes over the layout of the patched mesh. `was` is the sum of [`Self::part_sum`] over the
    /// slots that change, from before.
    pub fn renew(&mut self, repaint: &mut Repaint, was: u64, now: u64) {
        self.covered = std::mem::take(&mut repaint.covered);
        self.uv_sum = self.uv_sum.wrapping_sub(was).wrapping_add(now);
    }

    /// The part some slots have in the sum over all UVs.
    pub fn part_sum(uv: &[[f32; 2]], slots: impl Iterator<Item = usize>) -> u64 {
        slots.filter_map(|q| Some(slot_hash(q, uv.get(q * 6..q * 6 + 6)?))).fold(0, u64::wrapping_add)
    }

    #[cfg(test)]
    pub fn is_exact(&self, uv: &[[f32; 2]]) -> bool {
        self.uv_sum == uv_sum(uv)
    }

    #[cfg(test)]
    pub fn covered(&self) -> &[u64] {
        &self.covered
    }
}

/// Finds which tiles of the old texture are read, and lets go of texels that stay as they are.
pub(super) fn settle(src: &mut TexelMap, size: (u32, u32)) -> Vec<bool> {
    let cols = size.0.div_ceil(TILE as u32) as usize;
    let read: Vec<AtomicBool> = (0..cols * size.1.div_ceil(TILE as u32) as usize).map(|_| AtomicBool::new(false)).collect();
    let side = TILE as usize;
    let count = src.tiles.len();
    let tiles = src.tiles.clone();
    let all = SendPtr(src.tile_mut_all().as_mut_ptr());
    let changes: Vec<bool> = par_fill(count, |n| {
        let all = all;
        // SAFETY: each tile is given to one thread.
        let texels = unsafe { std::slice::from_raw_parts_mut(all.0.add(n * side * side), side * side) };
        let (tx, ty) = (tiles[n] as usize % cols * side, tiles[n] as usize / cols * side);
        let mut any = false;
        for (i, at) in texels.iter_mut().enumerate() {
            if at[0].is_nan() {
                continue;
            }
            if *at == [(tx + i % side) as f32 + 0.5, (ty + i / side) as f32 + 0.5] {
                *at = [f32::NAN; 2];
                continue;
            }
            any = true;
            if *at != VACATED {
                let last = |c: f32, n: u32| ((c + 2.0) as u32).min(n - 1) as usize >> DIRTY_TILE_SHIFT;
                let first = |c: f32| (c - 3.0).max(0.0) as usize >> DIRTY_TILE_SHIFT;
                for y in first(at[1])..=last(at[1], size.1) {
                    for x in first(at[0])..=last(at[0], size.0) {
                        read[y * cols + x].store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        any
    });
    let mut changes = changes.iter();
    src.tiles.retain(|_| changes.next() == Some(&true));
    read.into_iter().map(AtomicBool::into_inner).collect()
}

