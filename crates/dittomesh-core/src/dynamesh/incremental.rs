//! The remesh after a stroke: only what the stroke changed is done again.
//!
//! The mesh keeps a [`DynaState`] from its last remesh: the solid as runs, and for every quad the
//! lattice edge it stands on with a hash of where its corners were. Nothing in it is numbered by
//! vertex, so it stays right when the spatial index renumbers the vertices. A quad whose hash still
//! fits is untouched; all other triangles are the edit, whatever tool made it.
//!
//! Rows of nodes the edit crosses are swept again. Every node that changed sides, and both ends of
//! every lattice edge the edit crosses or a lost quad stood on, is a redone node, and every cell
//! that touches one gets a new vertex. Those vertices come out bit for bit as a full remesh of the
//! same mesh would place them, because they go through the same code with the same hits. All other
//! vertices and quads stay as they are. Kept and rebuilt parts read one solid, so they cannot
//! disagree where they meet.
//!
//! Whenever something does not add up (an open mesh, a row that leaks, an edit over much of the
//! model), nothing is changed and the caller remeshes in full.

use super::bits::{Bits, Frame, Ranks, above, below, for_bits};
use super::extract::{
    Cells, Corners, Edge, NO_VERT, SlabEdges, Surface, VertInput, adopt_orphans, advance_hits_a, advance_hits_e, all_slab_verts, edge_bases, hit_near, hit_on, join_slabs, place_y, place_z_at,
};
use super::paint::{CHART_ATTR, LAYOUT_ATTR, NEAR, PaintReport};
use super::pipeline::HITS_PER_QUAD;
use super::rays::{self, Hit, SendPtr, Source, cast_quad, cast_triangle, hit_order, par_fill};
use super::repaint::{self, NewQuad, PaintState, Work};
use super::runs::{NO_TRI, SlabRuns, sweep_slab};
use super::transfer;
use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::material_layers::MaterialLayerStack;
use crate::mesh_delta::MeshDelta;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;
use crate::undo::{UndoEntry, UndoStack};
use std::sync::atomic::{AtomicBool, Ordering};

/// Quads handled as one piece of work.
const CHUNK: usize = 16_384;
/// The redone part is worked out in a box of the lattice of at most this many words of 64 nodes.
const MAX_WORDS: usize = 1 << 22;
/// Cells looked at beyond the rebuilt ones when a vertex has no crossing of its own and takes the
/// triangle of a neighbour, up to four quads away.
const HALO: usize = 6;
/// Room around the edit in the box: the rebuilt cells, the halo and the triangles that reach it.
const MARGIN: i32 = HALO as i32 + 6;

/// The transitions of one slab of the solid, row by row.
#[derive(Clone, Default, Debug)]
struct SignRows {
    rows_j: Vec<i32>,
    row_start: Vec<u32>,
    tr: Vec<i32>,
}

impl SignRows {
    fn row(&self, idx: usize) -> &[i32] {
        &self.tr[self.row_start[idx] as usize..self.row_start[idx + 1] as usize]
    }
    fn push(&mut self, j: i32, tr: &[i32]) {
        if !tr.is_empty() {
            self.rows_j.push(j);
            self.row_start.push(self.tr.len() as u32);
            self.tr.extend_from_slice(tr);
        }
    }
    fn close(mut self) -> Self {
        self.row_start.push(self.tr.len() as u32);
        self
    }
}

/// What a remesh leaves behind for the next one.
#[derive(Clone, Debug)]
pub struct DynaState {
    pub(super) voxel: f32,
    pub(super) project: f32,
    /// The resolution the voxel size came from, if it came from one.
    pub(super) resolution: Option<u32>,
    /// The lattice edge of each quad, see [`pack_edge`].
    edges: Vec<u64>,
    /// [`quad_hash`] of each quad.
    hashes: Vec<u64>,
    /// The solid, slab by slab from lattice index `lo[2]`.
    solid: Vec<SignRows>,
    /// The UV layout, if the last remesh made one for paint.
    paint: Option<PaintState>,
    /// Bounds of the nodes of the solid.
    lo: [i32; 3],
    hi: [i32; 3],
}

const BIAS: i32 = 1 << 19;

/// A lattice edge in one word: its lower node in 20 bits an axis, the axis in bits 60 and 61, and
/// bit 62 when the lower node is inside. `None` for a node too far out.
#[inline(always)]
fn pack_edge(i: i32, j: i32, k: i32, flags: u8) -> Option<u64> {
    let c = [i, j, k].map(|x| x.wrapping_add(BIAS) as u32 as u64);
    (c[0] | c[1] | c[2] < 1 << 20).then(|| c[0] | c[1] << 20 | c[2] << 40 | u64::from(flags & 7) << 60)
}

/// The lower node of a packed edge, its axis, and whether that node is inside.
#[inline(always)]
fn unpack_edge(e: u64) -> ([i32; 3], usize, bool) {
    let c = |s: u32| (e >> s & 0xF_FFFF) as i32 - BIAS;
    ([c(0), c(20), c(40)], (e >> 60 & 3) as usize, e >> 62 & 1 == 1)
}

/// The cells of the four corners of the quad on a lattice edge, in the order of its corners.
#[inline(always)]
fn corner_cells([i, j, k]: [i32; 3], axis: usize, low_in: bool) -> [[i32; 3]; 4] {
    let mut c = match axis {
        0 => [[i, j - 1, k - 1], [i, j, k - 1], [i, j, k], [i, j - 1, k]],
        1 => [[i - 1, j, k - 1], [i - 1, j, k], [i, j, k], [i, j, k - 1]],
        _ => [[i - 1, j - 1, k], [i, j - 1, k], [i, j, k], [i - 1, j, k]],
    };
    if !low_in {
        c.swap(1, 3);
    }
    c
}

/// The cells around a packed edge.
#[cfg(test)]
pub(super) fn cells_of_edge(e: u64) -> [[i32; 3]; 4] {
    let (p, axis, low_in) = unpack_edge(e);
    corner_cells(p, axis, low_in)
}

/// The upper node of a lattice edge.
#[inline(always)]
fn upper_node(mut p: [i32; 3], axis: usize) -> [i32; 3] {
    p[axis] += 1;
    p
}

/// A hash of where the corners of a quad are and in which order.
#[inline(always)]
fn quad_hash(geom: &GeometryStore, q: [u32; 4]) -> u64 {
    let at = |v: u32| {
        let v = v as usize;
        [geom.px[v].to_bits() as u64, geom.py[v].to_bits() as u64, geom.pz[v].to_bits() as u64]
    };
    let ([a, b, c], [d, e, f], [g, h, i], [j, k, l]) = (at(q[0]), at(q[1]), at(q[2]), at(q[3]));
    let mix = |x: u64, y: u64| {
        let p = x as u128 * y as u128;
        p as u64 ^ (p >> 64) as u64
    };
    let one = mix((a | b << 32) ^ 0xa076_1d64_78bd_642f, (c | d << 32) ^ 0xe703_7ed1_a0b4_28db);
    let two = mix((e | f << 32) ^ 0x8ebc_6af0_9c88_c6e3, (g | h << 32) ^ 0x5899_65cc_7537_4cc3);
    let three = mix((i | j << 32) ^ 0x1d8e_4e27_c47d_124f, (k | l << 32) ^ 0xeb44_acca_b455_d165);
    mix(one ^ 0x9e37_79b9_7f4a_7c15, two ^ three.rotate_left(23))
}

/// Adds up to zero over the directed edges of a closed surface, whose every edge is run through as
/// often one way as the other, and to anything else over an open one.
#[inline(always)]
fn directed_edge(a: u32, b: u32) -> u64 {
    let (lo, hi) = (a.min(b), a.max(b));
    let mut x = (u64::from(lo) << 32 | u64::from(hi)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
    x ^= x >> 32;
    // Without a branch: which way an edge runs cannot be guessed.
    let flip = u64::from(a > b).wrapping_neg();
    (x ^ flip).wrapping_sub(flip)
}

/// The four corners of the quad in face slot `q`, or `None` when its two triangles are no quad.
#[inline(always)]
fn quad_in_slot(geom: &GeometryStore, q: usize) -> Option<[u32; 4]> {
    let t = geom.tri_indices.get(q * 6..q * 6 + 6)?;
    let whole = t[0] == t[3] && t[2] == t[4] && geom.tri_to_face.get(q * 2..q * 2 + 2)? == [q as u32, q as u32];
    whole.then(|| [t[0], t[1], t[2], t[5]])
}

/// Whether all corners of a quad are numbers.
fn finite(geom: &GeometryStore, q: [u32; 4]) -> bool {
    q.iter().all(|&v| [&geom.px, &geom.py, &geom.pz].iter().all(|x| x.get(v as usize).is_some_and(|x| x.is_finite())))
}

impl DynaState {
    /// The state after a remesh in full. `None` when the lattice is too large to pack.
    pub(super) fn after(geom: &GeometryStore, edges: &[SlabEdges], runs: &[SlabRuns], lo: [i32; 3], voxel: f32, project: f32, resolution: Option<u32>) -> Option<Self> {
        let base = edge_bases(edges);
        let nq = base[edges.len()];
        if nq * 2 != geom.tri_count() {
            return None;
        }
        let mut packed = vec![0u64; nq];
        let mut hashes = vec![0u64; nq];
        let (pe, ph) = (SendPtr(packed.as_mut_ptr()), SendPtr(hashes.as_mut_ptr()));
        let bounds: Vec<Option<([i32; 3], [i32; 3])>> = par_fill(edges.len(), |s| {
            let (pe, ph) = (pe, ph);
            let k = lo[2] + s as i32;
            let (mut low, mut high) = ([i32::MAX; 3], [i32::MIN; 3]);
            for (n, e) in edges[s].edges.iter().enumerate() {
                let slot = base[s] + n;
                let key = pack_edge(e.i, e.j, k, e.flags)?;
                // SAFETY: a slot belongs to one slab.
                unsafe {
                    *pe.0.add(slot) = key;
                    *ph.0.add(slot) = quad_hash(geom, quad_in_slot(geom, slot)?);
                }
                for (a, x) in [e.i, e.j, k].into_iter().enumerate() {
                    low[a] = low[a].min(x);
                    high[a] = high[a].max(x + 1);
                }
            }
            Some((low, high))
        });
        let (mut low, mut high) = ([i32::MAX; 3], [i32::MIN; 3]);
        for b in bounds {
            let (l, h) = b?;
            for a in 0..3 {
                low[a] = low[a].min(l[a]);
                high[a] = high[a].max(h[a]);
            }
        }
        let solid = par_fill(runs.len(), |s| {
            let r = &runs[s];
            SignRows { rows_j: r.rows_j.clone(), row_start: r.row_start.clone(), tr: r.tr_e.clone() }
        });
        let mut out = Self { voxel, project, resolution, edges: packed, hashes, solid, paint: None, lo: [low[0], low[1], lo[2]], hi: high };
        if out.solid.is_empty() {
            return None;
        }
        out.solid.iter_mut().for_each(|s| s.tr.shrink_to_fit());
        Some(out)
    }

    pub(super) fn with_paint(mut self, paint: Option<PaintState>) -> Self {
        self.paint = paint;
        self
    }

    #[cfg(test)]
    pub(super) fn paint(&self) -> Option<&PaintState> {
        self.paint.as_ref()
    }

    /// The lattice edges of the quads in order, and the cell and vertex of every quad corner.
    #[cfg(test)]
    pub(super) fn layout(&self, geom: &GeometryStore) -> (Vec<u64>, std::collections::BTreeMap<[i32; 3], u32>) {
        let mut edges = self.edges.clone();
        edges.sort_unstable();
        let mut cells = std::collections::BTreeMap::new();
        for (q, &e) in self.edges.iter().enumerate() {
            let (p, axis, low_in) = unpack_edge(e);
            let corners = quad_in_slot(geom, q).expect("every slot holds a quad");
            assert_eq!(self.hashes[q], quad_hash(geom, corners), "slot {q} has the hash of its quad");
            for (c, v) in corner_cells(p, axis, low_in).into_iter().zip(corners) {
                assert_eq!(*cells.entry(c).or_insert(v), v, "one vertex a cell");
            }
        }
        (edges, cells)
    }

    #[cfg(test)]
    pub(super) fn edges(&self) -> &[u64] {
        &self.edges
    }

    /// The bytes this holds.
    pub fn bytes(&self) -> usize {
        self.edges.len() * 16 + self.solid.iter().map(|s| (s.rows_j.len() + s.row_start.len() + s.tr.len()) * 4).sum::<usize>() + self.paint.as_ref().map_or(0, PaintState::bytes)
    }
}

/// What an incremental remesh did.
#[derive(Default, Clone, Debug)]
pub(super) struct Redone {
    pub nodes: usize,
    pub vertices: usize,
    pub quads: usize,
    pub nodes_filled: usize,
    /// Finding the edit, sweeping rows, crossings, vertices, attributes and undo, patching the
    /// mesh, the spatial index, in milliseconds.
    pub stage_ms: [f32; 7],
    pub paint: PaintReport,
    #[cfg(test)]
    pub cells: Vec<[i32; 3]>,
}

/// Hits in order, slab by slab from lattice index `lo`.
struct SlabHits {
    lo: i32,
    offs: Vec<u32>,
    hits: Vec<Hit>,
}

impl SlabHits {
    fn sorted<'a>(parts: impl Iterator<Item = &'a Vec<Hit>> + Clone, lo: i32, slabs: usize) -> Self {
        let slab_of = |h: &Hit| Some(h.slab.wrapping_sub(lo) as u32 as usize).filter(|&s| s < slabs);
        let mut offs = vec![0u32; slabs + 1];
        for s in parts.clone().flatten().filter_map(slab_of) {
            offs[s + 1] += 1;
        }
        for s in 0..slabs {
            offs[s + 1] += offs[s];
        }
        let mut hits = vec![Hit::default(); offs[slabs] as usize];
        let mut next = offs.clone();
        for h in parts.flatten() {
            if let Some(s) = slab_of(h) {
                hits[next[s] as usize] = *h;
                next[s] += 1;
            }
        }
        let p = SendPtr(hits.as_mut_ptr());
        let offs_ref = &offs;
        parallel_for(slabs, 1, |a, b| {
            let p = p;
            for s in a..b {
                // SAFETY: the slabs do not overlap.
                let slab = unsafe { std::slice::from_raw_parts_mut(p.0.add(offs_ref[s] as usize), (offs_ref[s + 1] - offs_ref[s]) as usize) };
                slab.sort_unstable_by(hit_order);
            }
        });
        Self { lo, offs, hits }
    }
    #[inline(always)]
    fn slab(&self, k: i32) -> &[Hit] {
        let s = k.wrapping_sub(self.lo) as u32 as usize;
        if s + 1 < self.offs.len() { &self.hits[self.offs[s] as usize..self.offs[s + 1] as usize] } else { &[] }
    }
}

/// The triangle corners read from the mesh itself.
struct MeshCorners<'a>(Source<'a>);

impl Corners for MeshCorners<'_> {
    #[inline(always)]
    fn tri_points(&self, t: u32) -> Option<[[f64; 3]; 3]> {
        let s = &self.0;
        let idx = s.tris.get(t as usize * 3..t as usize * 3 + 3)?;
        let mut out = [[0.0f64; 3]; 3];
        for c in 0..3 {
            let v = idx[c] as usize;
            out[c] = [*s.px.get(v)? as f64, *s.py.get(v)? as f64, *s.pz.get(v)? as f64];
        }
        Some(out)
    }
}

struct InBits<'a>(&'a Bits);

impl Cells for InBits<'_> {
    const NAMED: bool = true;
    #[inline(always)]
    fn wants(&self, i: i32, j: i32, k: i32) -> bool {
        self.0.get(i, j, k)
    }
}

/// Where the surface crosses the X edge `e` of row `j`, as the sweep of that row would say, given
/// that the count along the row is 1 inside and 0 outside before it.
fn place_x(xh: &[Hit], j: i32, e: i32, low_in: bool) -> Option<(f32, u32)> {
    let from = xh.partition_point(|h| (h.a, h.e) < (j, e));
    let (mut w, mut inside) = (i32::from(low_in), low_in);
    let mut change = None;
    for h in xh[from..].iter().take_while(|h| h.a == j && h.e == e) {
        w += if h.enters() { 1 } else { -1 };
        if (w > 0) != inside {
            inside = w > 0;
            change = Some((h.t, h.triangle()));
        }
    }
    if inside != low_in {
        return change;
    }
    // The kept solid and the rays disagree by rounding about a node the surface passes on.
    hit_on(xh, j, e, !low_in)
        .or_else(|| hit_near(xh, j, e + 1, false).map(|tri| (0.999_999_9, tri)))
        .or_else(|| hit_near(xh, j, e - 1, true).map(|tri| (0.0, tri)))
}

/// The edit: what the mesh has that the state does not know, and what the mesh lost.
struct Edit {
    /// Slots whose quad is no longer there as it was.
    lost: Vec<u32>,
    /// Per slot, whether its quad is still there.
    kept: Vec<bool>,
    /// Triangles that belong to no kept quad.
    tris: Vec<u32>,
}

fn find_edit(geom: &GeometryStore, state: &DynaState) -> Option<Edit> {
    let (nq, tc) = (state.edges.len(), geom.tri_count());
    if geom.tri_to_face.len() != tc || geom.tri_indices.len() != tc * 3 {
        return None;
    }
    let vc = geom.vertex_count() as u32;
    let slots = nq.max(tc.div_ceil(2));
    let mut kept = vec![false; nq];
    let pk = SendPtr(kept.as_mut_ptr());
    // An edit over much of the model is remeshed in full; there is no use in listing all of it.
    // Past a tenth of it the parts that run on one core eat up what is saved.
    let most = (nq / 10).max(256);
    let found: Vec<(Vec<u32>, u64)> = par_fill(slots.div_ceil(CHUNK), |c| {
        let pk = pk;
        let (mut lost, mut sum) = (Vec::new(), 0u64);
        for q in c * CHUNK..((c + 1) * CHUNK).min(slots) {
            let quad = quad_in_slot(geom, q);
            match quad {
                Some(v) => {
                    for s in 0..4 {
                        sum = sum.wrapping_add(directed_edge(v[s], v[(s + 1) & 3]));
                    }
                }
                None => {
                    for t in q * 2..(q * 2 + 2).min(tc) {
                        let t = &geom.tri_indices[t * 3..t * 3 + 3];
                        for s in 0..3 {
                            sum = sum.wrapping_add(directed_edge(t[s], t[(s + 1) % 3]));
                        }
                    }
                }
            }
            if q >= nq {
                continue;
            }
            let same = quad.is_some_and(|v| v.iter().all(|&v| v < vc) && quad_hash(geom, v) == state.hashes[q]);
            if same {
                // SAFETY: a slot belongs to one chunk.
                unsafe { *pk.0.add(q) = true };
            } else if lost.len() <= most {
                lost.push(q as u32);
            }
        }
        (lost, sum)
    });
    if found.iter().map(|f| f.0.len()).sum::<usize>() > most || found.iter().fold(0u64, |a, f| a.wrapping_add(f.1)) != 0 {
        return None;
    }
    let lost: Vec<u32> = found.into_iter().flat_map(|f| f.0).collect();
    let mut tris: Vec<u32> = lost.iter().flat_map(|&q| [q * 2, q * 2 + 1]).filter(|&t| (t as usize) < tc).collect();
    if tc.saturating_sub(nq * 2) > nq / 2 {
        return None;
    }
    tris.extend((nq * 2).min(tc) as u32..tc as u32);
    tris.dedup();
    Some(Edit { lost, kept, tris })
}

/// The part of the lattice an edit touches, worked out from the kept solid and the edited mesh.
struct Region {
    f: Frame,
    /// The new solid.
    solid: Bits,
    /// Rows of the solid that were swept or filled, by row of the box.
    changed_row: Vec<bool>,
    /// Swept rows as the sweep left them, by slab of the box.
    swept: Vec<SlabRuns>,
    was_swept: Vec<bool>,
    /// X crossings that only a filled node makes, by `(j, k, e)`.
    filled: DetHashMap<(i32, i32, i32), f32>,
    nodes_filled: usize,
    /// Redone nodes.
    nodes: Bits,
    /// Rebuilt cells: every cell with a redone node.
    cells: Bits,
}

fn find_region(src: &Source, state: &DynaState, edit: &Edit, tri_hits: &[[Vec<Hit>; 3]], h: f64) -> Option<Region> {
    let inv_h = 1.0 / h;
    // Every lattice edge the edit crosses now, and every one a lost quad stood on.
    let lower = |axis: usize, h: &Hit| match axis {
        0 => [h.e, h.a, h.slab],
        1 => [h.a, h.e, h.slab],
        _ => [h.e, h.a, h.slab],
    };
    let crossed = || {
        let now = tri_hits.iter().flat_map(|part| (0..3).flat_map(move |axis| part[axis].iter().map(move |h| (lower(axis, h), axis))));
        now.chain(edit.lost.iter().map(|&q| {
            let (p, axis, _) = unpack_edge(state.edges[q as usize]);
            (p, axis)
        }))
    };
    let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
    for (p, _) in crossed() {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a] + 1);
        }
    }
    // Whole rows are swept, so the box spans the model along X.
    let lo = [state.lo[0].min(lo[0]), lo[1], lo[2]].map(|x| x - MARGIN);
    let hi = [state.hi[0].max(hi[0]), hi[1], hi[2]].map(|x| x + MARGIN);
    let f = Frame::around(lo, hi, MAX_WORDS)?;

    let mut nodes = Bits::new(f);
    let mut was_swept = vec![false; f.rows()];
    for (p, axis) in crossed() {
        let up = upper_node(p, axis);
        nodes.set(p[0], p[1], p[2]);
        nodes.set(up[0], up[1], up[2]);
        was_swept[f.row(p[1], p[2])?] = true;
        was_swept[f.row(up[1], up[2])?] = true;
    }

    // Sweep those rows against every triangle over them. A kept quad lies in the four cells around
    // its lattice edge, so its edge tells which rows it may reach.
    let mut near_row = vec![false; f.rows()];
    for r in (0..f.rows()).filter(|&r| was_swept[r]) {
        let (j, k) = (f.lo[1] + (r % f.ny) as i32, f.lo[2] + (r / f.ny) as i32);
        for (dj, dk) in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)] {
            near_row[f.row(j + dj, k + dk)?] = true;
        }
    }
    let over_rows: Vec<[Vec<Hit>; 3]> = par_fill(state.edges.len().div_ceil(CHUNK), |c| {
        let mut out: [Vec<Hit>; 3] = Default::default();
        for q in c * CHUNK..((c + 1) * CHUNK).min(state.edges.len()) {
            let (p, _, _) = unpack_edge(state.edges[q]);
            if f.row(p[1], p[2]).is_some_and(|r| near_row[r]) && edit.kept[q] {
                cast_quad(src, q as u32, h, inv_h, 1, &mut out);
            }
        }
        out[0].retain(|h| f.row(h.a, h.slab).is_some_and(|r| was_swept[r]));
        out
    });
    let x_hits = SlabHits::sorted(over_rows.iter().chain(tri_hits).map(|p| &p[0]), f.lo[2], f.nz);
    let swept = par_fill(f.nz, |s| sweep_slab(x_hits.slab(f.lo[2] + s as i32)));
    if swept.iter().any(|s| s.leaks > 0) {
        return None;
    }

    // The solid in the box: the kept rows, and the swept ones in their place.
    let outside = AtomicBool::new(false);
    let fill = |transitions: &[i32], out: &mut [u64]| {
        if !f.fill(transitions, out) {
            outside.store(true, Ordering::Relaxed);
        }
        !transitions.is_empty()
    };
    let old = Bits::from_rows(f, |r, out| {
        let (j, k) = (f.lo[1] + (r % f.ny) as i32, f.lo[2] + (r / f.ny) as i32);
        let Some(slab) = state.solid.get(k.wrapping_sub(state.lo[2]) as u32 as usize) else { return false };
        slab.rows_j.binary_search(&j).is_ok_and(|idx| fill(slab.row(idx), out))
    });
    let mut solid = Bits::from_rows(f, |r, out| {
        if !was_swept[r] {
            out.copy_from_slice(old.row(r));
            return old.live[r];
        }
        fill(swept[r / f.ny].row_of(f.lo[1] + (r % f.ny) as i32), out)
    });
    if outside.into_inner() {
        return None;
    }

    // The sign repair of `runs::fix_saddles`, on the faces beside changed rows.
    let mut changed_row = was_swept.clone();
    let mut fresh: Vec<usize> = (0..f.rows()).filter(|&r| was_swept[r]).collect();
    let mut filled: DetHashMap<(i32, i32, i32), f32> = det_map_with_capacity(64);
    let mut nodes_filled = 0;
    for _pass in 0..64 {
        let mut bases: Vec<usize> = Vec::with_capacity(fresh.len() * 4);
        for &r in &fresh {
            // A fill that reaches the rim of the box could go on outside it.
            let (jr, s) = (r % f.ny, r / f.ny);
            if jr < 2 || s < 2 || jr + 2 >= f.ny || s + 2 >= f.nz {
                return None;
            }
            bases.extend([r, r - 1, r - f.ny, r - f.ny - 1]);
        }
        bases.sort_unstable();
        bases.dedup();
        let found: Vec<Vec<(u32, i32, i32)>> = par_fill(bases.len().div_ceil(512), |c| {
            let mut fills: Vec<(u32, i32, i32)> = Vec::new();
        for &r in &bases[c * 512..((c + 1) * 512).min(bases.len())] {
            if !(solid.live[r] || solid.live[r + 1] || solid.live[r + f.ny] || solid.live[r + f.ny + 1]) {
                continue;
            }
            let (a, b, c, d) = (solid.row(r), solid.row(r + 1), solid.row(r + f.ny), solid.row(r + f.ny + 1));
            let (j, s) = (f.lo[1] + (r % f.ny) as i32, (r / f.ny) as u32);
            for w in 0..f.words {
                let i0 = f.lo[0] + (w * 64) as i32;
                // Rows j and j + 1 of the slab, and row j of the slab and the next: the state
                // changes along both rows at one edge, in opposite directions.
                for other in [b, c] {
                    let differ = a[w] ^ other[w];
                    let next = above(a, w) ^ above(other, w);
                    for_bits(differ & next & (a[w] ^ above(a, w)), |bit| {
                        let low_in = a[w] >> bit & 1 == 1;
                        fills.push((s, j, i0 + bit as i32 + i32::from(low_in)));
                    });
                }
                // Across X: the four nodes at one i.
                for_bits((a[w] ^ b[w]) & !(a[w] ^ d[w]) & (a[w] ^ c[w]), |bit| {
                    let a_in = a[w] >> bit & 1 == 1;
                    fills.push((s, if a_in { j + 1 } else { j }, i0 + bit as i32));
                });
            }
        }
            fills
        });
        let mut fills = found.concat();
        if fills.is_empty() {
            break;
        }
        fills.sort_unstable();
        fills.dedup();
        nodes_filled += fills.len();
        fresh.clear();
        for &(s, j, i) in &fills {
            let k = f.lo[2] + s as i32;
            // As `runs::fill_nodes` does: both edges of the node get or lose a crossing.
            for (e, t) in [(i - 1, 0.999_f32), (i, 0.001_f32)] {
                if solid.get(e, j, k) != solid.get(e + 1, j, k) {
                    filled.remove(&(j, k, e));
                } else {
                    filled.insert((j, k, e), t);
                }
            }
            if !solid.set(i, j, k) {
                return None;
            }
            let r = f.row(j, k)?;
            changed_row[r] = true;
            fresh.push(r);
        }
        fresh.sort_unstable();
        fresh.dedup();
    }

    for r in (0..f.rows()).filter(|&r| changed_row[r]) {
        for w in r * f.words..(r + 1) * f.words {
            nodes.w[w] |= old.w[w] ^ solid.w[w];
            nodes.live[r] |= nodes.w[w] != 0;
        }
    }
    let cells = Bits::from_rows(f, |r, out| {
        let (jr, s) = (r % f.ny, r / f.ny);
        let mut any = 0u64;
        for n in [Some(r), (jr + 1 < f.ny).then_some(r + 1), (s + 1 < f.nz).then_some(r + f.ny), (jr + 1 < f.ny && s + 1 < f.nz).then_some(r + f.ny + 1)] {
            let Some(n) = n.filter(|&n| nodes.live[n]) else { continue };
            let row = nodes.row(n);
            for (w, o) in out.iter_mut().enumerate() {
                *o |= row[w] | above(row, w);
                any |= *o;
            }
        }
        any != 0
    });
    Some(Region { f, solid, changed_row, swept, was_swept, filled, nodes_filled, nodes, cells })
}

/// The rebuilt surface: a vertex for every wanted cell the surface passes, the crossing edges
/// around those cells, and quads whose corners outside the wanted cells are [`NO_VERT`].
struct Patch {
    surf: Surface,
    cells: Vec<[i32; 3]>,
    /// Packed edge of each quad.
    edges: Vec<u64>,
}

/// Which triangles lie near the wanted cells, and all their hits.
fn hits_near(src: &Source, state: &DynaState, edit: &Edit, tri_hits: &[[Vec<Hit>; 3]], wanted: &Bits, h: f64) -> (Vec<u32>, [SlabHits; 3]) {
    let f = wanted.f;
    // A triangle of a kept quad stays in the four cells around its edge. Three cells of reach cover
    // the lattice edges of the wanted cells and the ones beside them, touching included.
    let reach = wanted.grown(3);
    let found: Vec<(Vec<u32>, [Vec<Hit>; 3])> = par_fill(state.edges.len().div_ceil(CHUNK), |c| {
        let mut out: (Vec<u32>, [Vec<Hit>; 3]) = Default::default();
        for q in c * CHUNK..((c + 1) * CHUNK).min(state.edges.len()) {
            let (p, _, _) = unpack_edge(state.edges[q]);
            if reach.get(p[0], p[1], p[2]) && edit.kept[q] {
                out.0.push(q as u32);
                cast_quad(src, q as u32, h, 1.0 / h, 3, &mut out.1);
            }
        }
        out
    });
    let hits = [0, 1, 2].map(|axis| SlabHits::sorted(found.iter().map(|p| &p.1[axis]).chain(tri_hits.iter().map(|p| &p[axis])), f.lo[2] - 1, f.nz + 2));
    (found.into_iter().flat_map(|p| p.0).collect(), hits)
}

fn build_patch(src: &Source, region: &Region, wanted: &Bits, hits: &[SlabHits; 3], h: f64, project: f32) -> Option<Patch> {
    let f = region.f;
    let solid = &region.solid;
    let [xh, yh, zh] = hits;
    // The crossing edges in the order of `extract::slab_edges`: X, Y and Z edges, each by row and node.
    let edges: Vec<SlabEdges> = par_fill(f.nz, |s| {
        let k = f.lo[2] + s as i32;
        let mut out = SlabEdges::default();
        let empty = vec![0u64; f.words];
        // A row of a box, or an empty one outside it.
        let at = |bits: &'_ Bits, jr: usize, s: Option<usize>| -> Option<usize> { s.filter(|&s| s < f.nz && jr < f.ny).map(|s| s * f.ny + jr).filter(|&r| bits.live[r]) };
        let get = |bits: &'_ Bits, r: Option<usize>, w: usize| r.map_or(0, |r| bits.w[r * f.words + w]);
        let under = |bits: &'_ Bits, r: Option<usize>, w: usize| r.map_or(0, |r| below(bits.row(r), w));
        let down = s.checked_sub(1);
        let xh_slab = xh.slab(k);
        let mut x_cur = 0usize;
        for jr in 0..f.ny {
            let j = f.lo[1] + jr as i32;
            let around = [at(wanted, jr, Some(s)), jr.checked_sub(1).and_then(|p| at(wanted, p, Some(s))), at(wanted, jr, down), jr.checked_sub(1).and_then(|p| at(wanted, p, down))];
            if around.iter().all(Option::is_none) {
                continue;
            }
            let r = s * f.ny + jr;
            if !solid.live[r] {
                continue;
            }
            let a = solid.row(r);
            let x_row = if !region.was_swept[r] { advance_hits_a(xh_slab, &mut x_cur, j) } else { &[] };
            for w in 0..f.words {
                let mask = around.iter().fold(0, |m, &c| m | get(wanted, c, w));
                for_bits((a[w] ^ above(a, w)) & mask, |bit| {
                    let (i, low_in) = (f.lo[0] + (w * 64 + bit) as i32, a[w] >> bit & 1 == 1);
                    let place = if let Some(&t) = region.filled.get(&(j, k, i)) {
                        Some((t, NO_TRI))
                    } else if region.was_swept[r] {
                        let runs = &region.swept[s];
                        runs.rows_j.binary_search(&j).ok().and_then(|idx| {
                            let row = runs.row(idx);
                            runs.tr_e[row.clone()].binary_search(&i).ok().map(|n| (runs.tr_t[row.start + n], runs.tr_tri[row.start + n]))
                        })
                    } else {
                        place_x(x_row, j, i, low_in)
                    };
                    let (t, tri) = place.unwrap_or_else(|| {
                        out.unplaced += 1;
                        (0.5, NO_TRI)
                    });
                    out.edges.push(Edge { i, j, flags: u8::from(low_in) << 2, t, tri });
                });
            }
        }
        let yh_slab = yh.slab(k);
        let zh_slab = zh.slab(k);
        let zh_below = zh.slab(k - 1);
        let zh_above = zh.slab(k + 1);
        for axis in 1..3usize {
            let mut z_cur = 0usize;
            for jr in 0..f.ny {
                let j = f.lo[1] + jr as i32;
                let r = s * f.ny + jr;
                // The other end of the edge, and the row of cells beside row `j` of cells.
                let (other, beside) = if axis == 1 {
                    ((jr + 1 < f.ny).then_some(r + 1), at(wanted, jr, down))
                } else {
                    ((s + 1 < f.nz).then_some(r + f.ny), jr.checked_sub(1).and_then(|p| at(wanted, p, Some(s))))
                };
                let own = at(wanted, jr, Some(s));
                let Some(other) = other else { continue };
                if (own.is_none() && beside.is_none()) || !(solid.live[r] || solid.live[other]) {
                    continue;
                }
                let (a, b) = (if solid.live[r] { solid.row(r) } else { &empty[..] }, if solid.live[other] { solid.row(other) } else { &empty[..] });
                let mut y_cur = 0usize;
                let z_row = if axis == 2 { advance_hits_a(zh_slab, &mut z_cur, j) } else { &[] };
                let mut ze_cur = 0usize;
                for w in 0..f.words {
                    let mask = get(wanted, own, w) | get(wanted, beside, w) | under(wanted, own, w) | under(wanted, beside, w);
                    for_bits((a[w] ^ b[w]) & mask, |bit| {
                        let (i, low_in) = (f.lo[0] + (w * 64 + bit) as i32, a[w] >> bit & 1 == 1);
                        let place = if axis == 1 {
                            let col = advance_hits_a(yh_slab, &mut y_cur, i);
                            if col.is_empty() { None } else { place_y(col, i, j, low_in) }
                        } else {
                            let z_at = advance_hits_e(z_row, &mut ze_cur, i);
                            place_z_at(z_at, zh_below, zh_above, i, j, low_in)
                        };
                        let (t, tri) = place.unwrap_or_else(|| {
                            out.unplaced += 1;
                            (0.5, NO_TRI)
                        });
                        out.edges.push(Edge { i, j, flags: axis as u8 | u8::from(low_in) << 2, t, tri });
                    });
                }
            }
        }
        out
    });
    let base = edge_bases(&edges);
    let inp = VertInput { corners: MeshCorners(*src), cells: InBits(wanted), edges: &edges, edge_base: &base, lo: f.lo, h, project };
    let slabs = all_slab_verts(&inp, f.words * 64, f.ny);
    let surf = join_slabs(&slabs, &edges, &base);
    let mut cells = Vec::with_capacity(surf.px.len());
    for (s, slab) in slabs.iter().enumerate() {
        cells.extend(slab.cells.iter().map(|c| [c[0], c[1], f.lo[2] + s as i32]));
    }
    let mut packed = Vec::with_capacity(surf.quads.len());
    for (s, slab) in edges.iter().enumerate() {
        for e in &slab.edges {
            packed.push(pack_edge(e.i, e.j, f.lo[2] + s as i32, e.flags)?);
        }
    }
    Some(Patch { surf, cells, edges: packed })
}

/// Settles the vertices that no crossing of their own put on the surface, as a remesh in full
/// does, from a wider patch around the rebuilt cells. `None` when that takes more of the mesh
/// than the patch holds.
fn settle_orphans(src: &Source, region: &Region, state: &DynaState, edit: &Edit, tri_hits: &[[Vec<Hit>; 3]], patch: &mut Patch, h: f64, project: f32) -> Option<()> {
    let wide = region.cells.grown(HALO);
    let (_, hits) = hits_near(src, state, edit, tri_hits, &wide, h);
    let mut around = build_patch(src, region, &wide, &hits, h, project)?;
    let whole: Vec<bool> = around.surf.quads.iter().map(|q| !q.contains(&NO_VERT)).collect();
    // Vertices with no crossing of their own at the rim of the wide patch, some of whose quads lie
    // outside it. They are too far from the rebuilt cells to matter, unless through a cap: the
    // vertices of a cap, none of whose quads crosses a triangle, are evened out together.
    let mut at_rim = vec![false; around.surf.px.len()];
    let mut on_cap: Vec<bool> = around.surf.vert_tri.iter().map(|&t| t == NO_TRI).collect();
    for ((q, &tri), whole) in around.surf.quads.iter().zip(&around.surf.quad_tri).zip(&whole) {
        for &v in q.iter().filter(|&&v| v != NO_VERT) {
            at_rim[v as usize] |= !whole && around.surf.vert_tri[v as usize] == NO_TRI;
            on_cap[v as usize] &= tri == NO_TRI;
        }
    }
    if around.surf.quads.iter().any(|q| {
        let has = |set: &[bool]| q.iter().any(|&v| v != NO_VERT && set[v as usize]);
        has(&at_rim) && q.iter().any(|&v| v != NO_VERT && on_cap[v as usize] && !at_rim[v as usize])
    }) {
        return None;
    }
    let mut keep = whole.iter();
    around.surf.quads.retain(|_| *keep.next().unwrap());
    let mut keep = whole.iter();
    around.surf.quad_tri.retain(|_| *keep.next().unwrap());
    // A triangle that does not exist keeps the vertices at the rim out of what follows.
    const NOWHERE: u32 = NO_TRI - 1;
    for (t, _) in around.surf.vert_tri.iter_mut().zip(&at_rim).filter(|(_, rim)| **rim) {
        *t = NOWHERE;
    }
    adopt_orphans(&MeshCorners(*src), &mut around.surf, h, project);
    let ranks = Ranks::of(&region.cells);
    let mut at = vec![u32::MAX; ranks.total];
    for (v, c) in around.cells.iter().enumerate() {
        if let Some(n) = ranks.get(&region.cells, c[0], c[1], c[2]) {
            at[n] = v as u32;
        }
    }
    let mut waiting: Vec<(usize, usize)> = Vec::new();
    for (v, c) in patch.cells.iter().enumerate().filter(|&(v, _)| patch.surf.vert_tri[v] == NO_TRI) {
        let from = at[ranks.get(&region.cells, c[0], c[1], c[2])?] as usize;
        if from >= around.surf.px.len() || around.surf.vert_tri[from] == NOWHERE {
            return None;
        }
        (patch.surf.px[v], patch.surf.py[v], patch.surf.pz[v]) = (around.surf.px[from], around.surf.py[from], around.surf.pz[from]);
        waiting.push((v, from));
    }
    for &(v, from) in &waiting {
        patch.surf.vert_tri[v] = around.surf.vert_tri[from];
        patch.surf.vert_bary[v] = around.surf.vert_bary[from];
    }
    // Attributes are read as `transfer` does it: a quad without a triangle takes that of its first
    // corner that has one, and only then a vertex on a cap that of a neighbour.
    for (q, tri) in patch.surf.quads.iter().zip(&mut patch.surf.quad_tri).filter(|(_, tri)| **tri == NO_TRI) {
        *tri = q.iter().filter(|&&v| v != NO_VERT).map(|&v| patch.surf.vert_tri[v as usize]).find(|&t| t != NO_TRI).unwrap_or(NO_TRI);
    }
    if waiting.iter().any(|&(v, _)| patch.surf.vert_tri[v] == NO_TRI) {
        transfer::spread_sources(&around.surf.quads, &mut around.surf.vert_tri, &mut around.surf.vert_bary);
        for &(v, from) in &waiting {
            if around.surf.vert_tri[from] >= NOWHERE {
                return None;
            }
            patch.surf.vert_tri[v] = around.surf.vert_tri[from];
            patch.surf.vert_bary[v] = around.surf.vert_bary[from];
        }
    }
    Some(())
}

/// Marks the slot of a quad that stays.
const KEPT: u32 = 1 << 31;

/// The face slots of quads by the lattice edge they stand on. A lattice edge has one quad at most.
struct SlotMap {
    bits: [Bits; 3],
    ranks: [Ranks; 3],
    slots: [Vec<u32>; 3],
}

impl SlotMap {
    fn of(f: Frame, edges: &[u64], quads: impl Iterator<Item = u32> + Clone) -> Self {
        let mut bits = [Bits::new(f), Bits::new(f), Bits::new(f)];
        for q in quads.clone() {
            let (p, axis, _) = unpack_edge(edges[(q & !KEPT) as usize]);
            bits[axis].set(p[0], p[1], p[2]);
        }
        let ranks = [Ranks::of(&bits[0]), Ranks::of(&bits[1]), Ranks::of(&bits[2])];
        let mut slots = [0, 1, 2].map(|axis: usize| vec![u32::MAX; ranks[axis].total]);
        for q in quads {
            let (p, axis, _) = unpack_edge(edges[(q & !KEPT) as usize]);
            if let Some(n) = ranks[axis].get(&bits[axis], p[0], p[1], p[2]) {
                slots[axis][n] = q;
            }
        }
        Self { bits, ranks, slots }
    }
    #[inline(always)]
    fn at(&mut self, e: u64) -> Option<&mut u32> {
        let (p, axis, _) = unpack_edge(e);
        let n = self.ranks[axis].get(&self.bits[axis], p[0], p[1], p[2])?;
        self.slots[axis].get_mut(n).filter(|q| **q != u32::MAX)
    }
}

/// Which vertices and quads of the mesh go where.
struct Plan {
    /// The mesh vertex of each patch vertex.
    vert_of: Vec<u32>,
    /// Vertices that move to a hole left by a removed one: `(from, to)`.
    vert_moves: Vec<(u32, u32)>,
    new_vc: usize,
    /// Slot and patch quad of each quad to write.
    new_quads: Vec<(u32, u32)>,
    /// Kept quads whose lattice edge another triangle now crosses first: slot and patch quad. They
    /// take the face values of that triangle.
    reread: Vec<(u32, u32)>,
    /// Quads whose lattice edge the solid no longer crosses.
    removed: Vec<u32>,
    /// Quads that move to a hole: `(from, to)`.
    quad_moves: Vec<(u32, u32)>,
    new_nq: usize,
    /// The mesh vertices of each quad to write.
    corners: Vec<[u32; 4]>,
}

fn plan_patch(geom: &GeometryStore, state: &DynaState, edit: &Edit, region: &Region, patch: &Patch, near: &[u32]) -> Option<Plan> {
    let f = region.f;
    let (nq, tc, vc) = (state.edges.len(), geom.tri_count(), geom.vertex_count());
    let in_place = tc == nq * 2;
    let ranks = Ranks::of(&region.cells);
    let mut vert_in = vec![NO_VERT; ranks.total];

    // Kept quads whose lattice edge the new solid still crosses the same way stay. They say which
    // vertex each rebuilt cell already has.
    let mut staying: Vec<u32> = Vec::with_capacity(near.len());
    let mut removed: Vec<u32> = Vec::new();
    // Vertices of kept quads outside the rebuilt cells are nobody else's.
    let mut outside = vec![false; vc];
    for &q in near {
        let (p, axis, low_in) = unpack_edge(state.edges[q as usize]);
        let up = upper_node(p, axis);
        let stays = region.solid.get(p[0], p[1], p[2]) == low_in && region.solid.get(up[0], up[1], up[2]) != low_in;
        if !stays {
            removed.push(q);
            continue;
        }
        staying.push(q);
        let corners = quad_in_slot(geom, q as usize)?;
        for (c, v) in corner_cells(p, axis, low_in).into_iter().zip(corners) {
            if let Some(n) = ranks.get(&region.cells, c[0], c[1], c[2]) {
                if vert_in[n] != NO_VERT && vert_in[n] != v {
                    return None;
                }
                vert_in[n] = v;
            } else {
                outside[v as usize] = true;
            }
        }
    }

    // Vertices of removed triangles go to the cell they were in, if it still needs one. When the
    // topology is the one the last remesh made, the cells name every vertex of the region.
    let mut same_topology = in_place;
    let mut claims: Vec<(usize, u32)> = Vec::new();
    for &q in edit.lost.iter().chain(&removed) {
        let Some(corners) = quad_in_slot(geom, q as usize) else {
            same_topology = false;
            continue;
        };
        let (p, axis, low_in) = unpack_edge(state.edges[q as usize]);
        for (c, v) in corner_cells(p, axis, low_in).into_iter().zip(corners) {
            claims.push((ranks.get(&region.cells, c[0], c[1], c[2])?, v));
        }
    }
    if same_topology {
        for &(n, v) in &claims {
            if vert_in[n] != NO_VERT && vert_in[n] != v {
                same_topology = false;
                break;
            }
            vert_in[n] = v;
        }
    }
    // Vertices to give out, lowest first.
    let mut free: Vec<u32> = Vec::new();
    let mut needs = vec![false; ranks.total];
    let mut rank_of_vert = Vec::with_capacity(patch.cells.len());
    for c in &patch.cells {
        let n = ranks.get(&region.cells, c[0], c[1], c[2])?;
        needs[n] = true;
        rank_of_vert.push(n);
    }
    if same_topology {
        free.extend((0..ranks.total).filter(|&n| !needs[n] && vert_in[n] != NO_VERT).map(|n| vert_in[n]));
    } else {
        // Someone else changed the topology: read off the whole mesh which vertices are in use.
        vert_in.fill(NO_VERT);
        let mut used = vec![false; vc];
        let mut gone = vec![false; nq];
        removed.iter().for_each(|&q| gone[q as usize] = true);
        for q in (0..nq).filter(|&q| edit.kept[q] && !gone[q]) {
            quad_in_slot(geom, q)?.iter().for_each(|&v| used[v as usize] = true);
        }
        for &q in near.iter().filter(|&&q| !gone[q as usize]) {
            let (p, axis, low_in) = unpack_edge(state.edges[q as usize]);
            for (c, v) in corner_cells(p, axis, low_in).into_iter().zip(quad_in_slot(geom, q as usize)?) {
                if let Some(n) = ranks.get(&region.cells, c[0], c[1], c[2]) {
                    vert_in[n] = v;
                }
            }
        }
        for &(n, v) in &claims {
            if needs[n] && vert_in[n] == NO_VERT && !used[v as usize] {
                vert_in[n] = v;
                used[v as usize] = true;
            }
        }
        free.extend((0..vc as u32).filter(|&v| !used[v as usize]));
    }
    free.sort_unstable();
    // A vertex that two cells share, as after a weld, cannot go to one of them.
    let mut once = vec![false; vc];
    for &v in vert_in.iter().filter(|&&v| v != NO_VERT) {
        if outside[v as usize] || std::mem::replace(&mut once[v as usize], true) {
            return None;
        }
    }
    let mut next_free = 0usize;
    let mut new_vc = vc;
    let mut vert_of: Vec<u32> = Vec::with_capacity(patch.cells.len());
    for &n in &rank_of_vert {
        if vert_in[n] == NO_VERT {
            vert_in[n] = if next_free < free.len() {
                next_free += 1;
                free[next_free - 1]
            } else {
                new_vc += 1;
                new_vc as u32 - 1
            };
        }
        vert_of.push(vert_in[n]);
    }
    // Holes that are left are filled from the end of the arrays.
    let holes = &free[next_free..];
    let mut vert_moves: Vec<(u32, u32)> = Vec::new();
    if !holes.is_empty() {
        new_vc = vc - holes.len();
        let mut from = new_vc as u32;
        for &to in holes.iter().take_while(|&&to| (to as usize) < new_vc) {
            while holes.binary_search(&from).is_ok() {
                from += 1;
            }
            vert_moves.push((from, to));
            from += 1;
        }
        let moved: DetHashMap<u32, u32> = vert_moves.iter().copied().collect();
        for v in vert_of.iter_mut().filter(|v| **v as usize >= new_vc) {
            *v = *moved.get(v)?;
        }
    }

    // Quads to make: the crossings beside a redone node that no kept quad stands on. A quad on the
    // edge of a lost one takes its slot, so that the arrays change as little as they can.
    let mut slots = SlotMap::of(f, &state.edges, edit.lost.iter().copied().chain(staying.iter().map(|&q| q | KEPT)));
    let mut new_quads: Vec<(u32, u32)> = Vec::new();
    let mut reread: Vec<(u32, u32)> = Vec::new();
    let mut waiting: Vec<u32> = Vec::new();
    let mut corners = Vec::new();
    for (n, &e) in patch.edges.iter().enumerate() {
        let (p, axis, _) = unpack_edge(e);
        let up = upper_node(p, axis);
        let here = slots.at(e);
        if let Some(slot) = here.as_ref().filter(|q| ***q & KEPT != 0).map(|q| **q & !KEPT) {
            let tri = patch.surf.quad_tri[n];
            if tri != NO_TRI && tri / 2 != slot {
                reread.push((slot, n as u32));
            }
            continue;
        }
        // Every crossing away from the redone nodes has kept its quad.
        if !(region.nodes.get(p[0], p[1], p[2]) || region.nodes.get(up[0], up[1], up[2])) {
            return None;
        }
        match here {
            Some(slot) => new_quads.push((std::mem::replace(slot, u32::MAX), n as u32)),
            None => waiting.push(n as u32),
        }
    }
    let mut free: Vec<u32> = slots.slots.iter().flatten().copied().filter(|&q| q & KEPT == 0).chain(removed.iter().copied()).collect();
    free.sort_unstable();
    let given = free.len().min(waiting.len());
    let mut new_nq = nq;
    for (at, &n) in waiting.iter().enumerate() {
        let slot = if at < given {
            free[at]
        } else {
            new_nq += 1;
            new_nq as u32 - 1
        };
        new_quads.push((slot, n));
    }
    let holes = &free[given..];
    let mut quad_moves: Vec<(u32, u32)> = Vec::new();
    if !holes.is_empty() {
        new_nq = nq - holes.len();
        let mut from = new_nq as u32;
        for &to in holes.iter().take_while(|&&to| (to as usize) < new_nq) {
            while holes.binary_search(&from).is_ok() {
                from += 1;
            }
            quad_moves.push((from, to));
            from += 1;
        }
        let moved: DetHashMap<u32, u32> = quad_moves.iter().copied().collect();
        let mut taken: Vec<u32> = Vec::new();
        for (slot, _) in new_quads.iter_mut().filter(|(slot, _)| *slot as usize >= new_nq) {
            taken.push(*slot);
            *slot = *moved.get(slot)?;
        }
        // A new quad that was to go past the end is written at the hole itself, not moved there.
        taken.sort_unstable();
        quad_moves.retain(|(from, _)| taken.binary_search(from).is_err());
        for (slot, _) in reread.iter_mut().filter(|(slot, _)| *slot as usize >= new_nq) {
            *slot = *moved.get(slot)?;
        }
    }
    new_quads.sort_unstable();
    for &(_, n) in &new_quads {
        let q = patch.surf.quads[n as usize];
        if q.contains(&NO_VERT) {
            return None;
        }
        corners.push(q.map(|v| vert_of[v as usize]));
    }
    Some(Plan { vert_of, vert_moves, new_vc, new_quads, reread, removed, quad_moves, new_nq, corners })
}

/// Makes room for `len` values with a sixteenth to spare. Growing on demand would double the memory
/// of a large mesh for a few new quads.
fn roomy<T>(values: &mut Vec<T>, len: usize) {
    if len > values.capacity() {
        values.reserve_exact(len + len / 16 - values.len());
    }
}

fn blank(column: &AttrColumn) -> bool {
    let (p, n) = column.as_raw_bytes();
    // SAFETY: the column says where its values are and how many bytes they take.
    p.is_null() || n == 0 || unsafe { std::slice::from_raw_parts(p, n) }.iter().all(|&b| b == 0)
}

/// Marks a sorted list of vertices as changed, in runs.
fn mark(dirty: &mut DirtyTracker, verts: &[u32], flags: DirtyFlags) {
    let mut at = 0;
    while at < verts.len() {
        let (start, mut end) = (verts[at], verts[at] + 1);
        while at < verts.len() && verts[at] <= end + 16 {
            end = verts[at] + 1;
            at += 1;
        }
        dirty.mark_vertex_range(start, end - start, flags);
    }
}

#[cfg(not(target_arch = "wasm32"))]
type Clock = std::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
fn lap(clock: &mut Option<Clock>) -> f32 {
    let now = Clock::now();
    clock.replace(now).map_or(0.0, |t| (now - t).as_secs_f32() * 1e3)
}
#[cfg(target_arch = "wasm32")]
type Clock = ();
#[cfg(target_arch = "wasm32")]
fn lap(_: &mut Option<Clock>) -> f32 {
    0.0
}

/// What a patch means for the paint: the quads that need new UVs, and what lies around them.
fn paint_work(geom: &GeometryStore, attrs: &AttributeStore, edit: &Edit, plan: &Plan, patch: &Patch, near: &[u32]) -> Option<Work> {
    let dirs = repaint::chart_column(attrs)?;
    let face_dir = |t: u32| geom.tri_to_face.get(t as usize).and_then(|&f| dirs.get(f as usize)).copied().unwrap_or(0);
    let mut rebuilt = vec![u32::MAX; plan.new_vc];
    plan.vert_of.iter().enumerate().for_each(|(n, &v)| rebuilt[v as usize] = n as u32);
    let vert_to: DetHashMap<u32, u32> = plan.vert_moves.iter().copied().collect();
    let quad_to: DetHashMap<u32, u32> = plan.quad_moves.iter().copied().collect();
    let place = |n: u32| [patch.surf.px[n as usize], patch.surf.py[n as usize], patch.surf.pz[n as usize]];
    let mut quads = Vec::with_capacity(plan.new_quads.len());
    for (&(slot, n), &corners) in plan.new_quads.iter().zip(&plan.corners) {
        let v = patch.surf.quads[n as usize];
        let tris = v.map(|v| patch.surf.vert_tri[v as usize]);
        let own = patch.surf.quad_tri[n as usize];
        let first = [own, tris[0], tris[1], tris[2], tris[3]].into_iter().find(|&t| t != NO_TRI);
        quads.push(NewQuad { slot, corners, at: v.map(place), near: [own, tris[0], tris[1], tris[2], tris[3], u32::MAX], prior: first.map_or(0, face_dir) });
    }
    let mut gone: Vec<u32> = edit.lost.iter().chain(&plan.removed).copied().collect();
    let mut fixed = Vec::with_capacity(near.len());
    let mut around = edit.tris.clone();
    for &q in near {
        around.extend([q * 2, q * 2 + 1]);
        if plan.removed.binary_search(&q).is_ok() {
            continue;
        }
        let old = quad_in_slot(geom, q as usize)?;
        let mut corners = [0; 4];
        for (c, &v) in corners.iter_mut().zip(&old) {
            *c = if (v as usize) < plan.new_vc { v } else { *vert_to.get(&v)? };
        }
        let was = old.map(|v| [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]]);
        let at: [[f32; 3]; 4] = std::array::from_fn(|k| if rebuilt[corners[k] as usize] == u32::MAX { was[k] } else { place(rebuilt[corners[k] as usize]) });
        if at.map(|p| p.map(f32::to_bits)) == was.map(|p| p.map(f32::to_bits)) {
            fixed.push((q, corners));
            continue;
        }
        // A corner moved, so the quad covers other texels of its chart.
        let mut near = [u32::MAX; NEAR];
        near[..2].copy_from_slice(&[q * 2, q * 2 + 1]);
        for (k, &v) in corners.iter().enumerate().filter(|(_, v)| rebuilt[**v as usize] != u32::MAX) {
            near[2 + k] = patch.surf.vert_tri[rebuilt[v as usize] as usize];
        }
        quads.push(NewQuad { slot: quad_to.get(&q).copied().unwrap_or(q), corners, at, near, prior: face_dir(q * 2) });
        gone.push(q);
    }
    Some(Work { quads, fixed, gone, around, new_vc: plan.new_vc })
}

/// Redoes what changed since the remesh that left `state`, as one undo step, and brings `state` up
/// to date. With `paint`, the paint on what is redone goes along. `None` when only a remesh in full will do; everything is then as it was.
#[allow(clippy::too_many_arguments)]
pub(super) fn redo_changed(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    state: &mut DynaState,
    max_quads: usize,
    paint: Option<&mut MaterialLayerStack>,
) -> Option<Redone> {
    let mut done = Redone::default();
    let mut clock: Option<Clock> = None;
    lap(&mut clock);
    let painted = paint.is_some();
    // A remesh in full blanks what belongs to edges and corners. If there is any, it is not for a
    // part of the mesh to lose it.
    if attrs.columns.iter().any(|((domain, name), c)| {
        matches!(domain, AttrDomain::Edge | AttrDomain::Corner) && !(painted && *domain == AttrDomain::Corner && name == semantic::UV0) && !blank(c)
    }) {
        return None;
    }
    if let Some(stack) = &paint {
        if !state.paint.as_ref()?.fits(geom, attrs, stack) {
            return None;
        }
    }
    let edit = find_edit(geom, state)?;
    done.stage_ms[0] = lap(&mut clock);
    let h = state.voxel as f64;
    let src = Source { px: &geom.px, py: &geom.py, pz: &geom.pz, tris: &geom.tri_indices };
    if edit.lost.is_empty() && edit.tris.is_empty() {
        // Nothing changed since: an empty step, so that every remesh is one.
        if let Some(u) = undo {
            let delta = MeshDelta::before_patch(geom, attrs, None, &[], geom.vertex_count(), &[], state.edges.len());
            u.push(UndoEntry::MeshDelta { label: "Voxel Remesh", delta: Box::new(delta) });
        }
        if let Some(stack) = paint {
            stack.begin_edit();
            stack.end_edit(true);
            done.paint = state.paint.as_ref().map(PaintState::unchanged).unwrap_or_default();
        }
        return Some(done);
    }
    // An edit that stretches triangles far out can need more than there is memory for. The remesh in
    // full says so.
    if rays::expected_hits(&src, state.voxel, edit.tris.len(), |t| edit.tris[t]) > (max_quads as u64).saturating_mul(HITS_PER_QUAD) {
        return None;
    }
    const PART: usize = 1024;
    let pairs: Vec<&[u32]> = edit.tris.chunks(PART).collect();
    let tri_hits: Vec<[Vec<Hit>; 3]> = par_fill(pairs.len(), |c| {
        let mut out: [Vec<Hit>; 3] = Default::default();
        let mut tris = pairs[c];
        while let [t, rest @ ..] = tris {
            // The two triangles of a quad share the work on their corners.
            if t % 2 == 0 && rest.first() == Some(&(t + 1)) && quad_in_slot(geom, *t as usize / 2).is_some_and(|q| finite(geom, q)) {
                cast_quad(&src, t / 2, h, 1.0 / h, 3, &mut out);
                tris = &rest[1..];
            } else {
                cast_triangle(&src, *t, h, 1.0 / h, 3, &mut out);
                tris = rest;
            }
        }
        out
    });
    let region = find_region(&src, state, &edit, &tri_hits, h)?;
    done.stage_ms[1] = lap(&mut clock);
    let (near, hits) = hits_near(&src, state, &edit, &tri_hits, &region.cells, h);
    done.stage_ms[2] = lap(&mut clock);
    let mut patch = build_patch(&src, &region, &region.cells, &hits, h, state.project)?;
    if patch.surf.vert_tri.contains(&NO_TRI) {
        settle_orphans(&src, &region, state, &edit, &tri_hits, &mut patch, h, state.project)?;
    }
    done.stage_ms[3] = lap(&mut clock);
    let plan = plan_patch(geom, state, &edit, &region, &patch, &near)?;
    if plan.new_nq > max_quads || plan.new_nq == 0 {
        return None;
    }
    done.nodes = region.nodes.count();
    done.vertices = plan.vert_of.len();
    done.quads = plan.new_quads.len();
    done.nodes_filled = region.nodes_filled;
    #[cfg(test)]
    region.cells.for_each(|i, j, k| done.cells.push([i, j, k]));

    // All that can still fail comes before the first change.
    let clock_paint = super::now();
    let mut repainted = match (&paint, &state.paint) {
        (Some(_), Some(kept)) => Some(repaint::prepare(geom, attrs, kept, &paint_work(geom, attrs, &edit, &plan, &patch, &near)?, state.voxel)?),
        _ => None,
    };
    let mut paint_ms = super::ms(clock_paint);

    // The values of the new vertices and quads, read from the mesh as it is.
    let fresh = {
        let written = || plan.new_quads.iter().chain(&plan.reread).map(|q| q.1 as usize);
        let quads = written().map(|n| patch.surf.quads[n]).collect();
        let quad_tri = written().map(|n| patch.surf.quad_tri[n]).collect();
        let part = Surface { quads, quad_tri, vert_tri: std::mem::take(&mut patch.surf.vert_tri), vert_bary: std::mem::take(&mut patch.surf.vert_bary), ..Default::default() };
        transfer::transfer_attributes(geom, attrs, &part)
    };

    let (old_vc, old_nq, old_tc) = (geom.vertex_count(), state.edges.len(), geom.tri_count());
    // Kept quads that name a vertex which moves.
    let mut renamed: Vec<u32> = Vec::new();
    if !plan.vert_moves.is_empty() {
        let first = plan.new_vc as u32;
        let found: Vec<Vec<u32>> = par_fill(old_nq.div_ceil(CHUNK), |c| {
            (c * CHUNK..((c + 1) * CHUNK).min(old_nq))
                .filter(|&q| edit.kept[q] && geom.tri_indices[q * 6..q * 6 + 6].iter().any(|&v| v >= first))
                .map(|q| q as u32)
                .collect()
        });
        renamed = found.concat();
    }
    // The rebuilt vertices, and those that share a kept quad with one: their normals change.
    let vert_to: DetHashMap<u32, u32> = plan.vert_moves.iter().copied().collect();
    let place_of = |v: u32| if (v as usize) < plan.new_vc { Some(v) } else { vert_to.get(&v).copied() };
    let mut changed = vec![0u8; plan.new_vc];
    plan.vert_of.iter().for_each(|&v| changed[v as usize] = 1);
    let mut touched: Vec<u32> = plan.vert_of.clone();
    for &q in &near {
        let corners = quad_in_slot(geom, q as usize)?.map(place_of);
        if corners.iter().flatten().any(|&v| changed[v as usize] == 1) {
            for v in corners.into_iter().flatten() {
                if changed[v as usize] == 0 {
                    changed[v as usize] = 2;
                    touched.push(v);
                }
            }
        }
    }
    let quad_to: DetHashMap<u32, u32> = plan.quad_moves.iter().copied().collect();

    // Everything that will be written, for the undo step.
    touched.extend(plan.vert_moves.iter().map(|m| m.1));
    touched.sort_unstable();
    touched.dedup();
    let mut slots: Vec<u32> = plan.new_quads.iter().map(|q| q.0).chain(plan.reread.iter().map(|q| q.0)).chain(plan.quad_moves.iter().map(|m| m.1)).chain(renamed.iter().copied()).collect();
    slots.extend(repainted.iter().flat_map(|r| &r.slots));
    slots.sort_unstable();
    slots.dedup();
    slots.retain(|&q| (q as usize) < plan.new_nq);
    let ls = pbvh.leaf_size.max(64);
    // Leaves of the spatial index that list a triangle which changes, or hold or border a vertex
    // that moves.
    let mut leaves_before: Vec<u32> = Vec::new();
    if pbvh.valid {
        let mut hit = vec![false; old_vc / ls as usize + 1];
        let mut note = |t: usize| {
            if let Some(t) = geom.tri_indices.get(t * 3..t * 3 + 3) {
                t.iter().for_each(|&v| hit[(v / ls) as usize] = true);
            }
        };
        edit.tris.iter().for_each(|&t| note(t as usize));
        for &q in slots.iter().chain(&renamed) {
            note(q as usize * 2);
            note(q as usize * 2 + 1);
        }
        (plan.new_nq * 2..old_tc).for_each(&mut note);
        // A kept quad with a rebuilt vertex shares every leaf of its own with vertices listed here.
        for &q in &near {
            let t = &geom.tri_indices[q as usize * 6..q as usize * 6 + 6];
            if t.iter().any(|&v| place_of(v).is_some_and(|v| changed[v as usize] == 1)) {
                note(q as usize * 2);
                note(q as usize * 2 + 1);
            }
        }
        leaves_before.extend((0..hit.len()).filter(|&l| hit[l]).map(|l| l as u32));
    }
    let mut delta = undo.is_some().then(|| MeshDelta::before_patch(geom, attrs, topo.take(), &touched, plan.new_vc, &slots, plan.new_nq));
    *topo = None;
    done.stage_ms[4] = lap(&mut clock);

    // The UVs, and the paint itself.
    let mut gutter = None;
    if let (Some(redo), Some(stack), Some(kept)) = (&mut repainted, paint, &mut state.paint) {
        let clock = super::now();
        let key = MaterialLayerStack::layout_key(geom, attrs);
        let changing = || slots.iter().map(|&q| q as usize).filter(|&q| q < old_nq.min(plan.new_nq));
        if let Some(AttrColumn::Vec2(uv)) = attrs.get_mut(AttrDomain::Corner, semantic::UV0) {
            let was = PaintState::part_sum(uv, changing().chain(plan.new_nq..old_nq));
            roomy(uv, old_nq.max(plan.new_nq) * 6);
            uv.resize(old_nq.max(plan.new_nq) * 6, [0.0; 2]);
            for &(from, to) in &plan.quad_moves {
                uv.copy_within(from as usize * 6..from as usize * 6 + 6, to as usize * 6);
            }
            for (&slot, new) in redo.slots.iter().zip(&redo.uv) {
                uv[slot as usize * 6..slot as usize * 6 + 6].copy_from_slice(new);
            }
            uv.truncate(plan.new_nq * 6);
            let now = PaintState::part_sum(uv, changing().chain(old_nq..plan.new_nq));
            kept.renew(redo, was, now);
        }
        attrs.columns.insert((AttrDomain::Mesh, LAYOUT_ATTR.to_string()), AttrColumn::U64(vec![kept.name()]));
        redo.paint(stack);
        gutter = Some((stack, key));
        paint_ms += super::ms(clock);
    }

    // Quads: move, rename, write. Vertex numbers of the new quads are final already.
    let quads = old_nq.max(plan.new_nq);
    roomy(&mut geom.tri_indices, quads * 6);
    roomy(&mut geom.tri_to_face, quads * 2);
    roomy(&mut state.edges, quads);
    roomy(&mut state.hashes, quads);
    geom.tri_indices.resize(quads * 6, 0);
    geom.tri_to_face.resize(quads * 2, 0);
    state.edges.resize(quads, 0);
    state.hashes.resize(quads, 0);
    for &q in &renamed {
        geom.tri_indices[q as usize * 6..q as usize * 6 + 6].iter_mut().for_each(|v| *v = place_of(*v).unwrap_or(*v));
    }
    let (moved_from, moved_to): (Vec<u32>, Vec<u32>) = plan.quad_moves.iter().copied().unzip();
    for &(from, to) in &plan.quad_moves {
        let (from, to) = (from as usize, to as usize);
        geom.tri_indices.copy_within(from * 6..from * 6 + 6, to * 6);
        state.edges[to] = state.edges[from];
        state.hashes[to] = state.hashes[from];
        geom.tri_to_face[to * 2..to * 2 + 2].fill(to as u32);
    }
    // Triangles that join other vertices than before, for the spatial index.
    let mut joined: Vec<usize> = Vec::new();
    let mut note = |q: u32| joined.extend([q as usize * 2, q as usize * 2 + 1].into_iter().filter(|_| (q as usize) < plan.new_nq));
    renamed.iter().copied().chain(moved_to.iter().copied()).for_each(&mut note);
    for (&(slot, n), q) in plan.new_quads.iter().zip(&plan.corners) {
        let s = slot as usize;
        let corners = [q[0], q[1], q[2], q[0], q[2], q[3]];
        if geom.tri_indices[s * 6..s * 6 + 6] != corners || s >= old_nq {
            note(slot);
        }
        geom.tri_indices[s * 6..s * 6 + 6].copy_from_slice(&corners);
        geom.tri_to_face[s * 2..s * 2 + 2].fill(slot);
        state.edges[s] = patch.edges[n as usize];
    }
    geom.tri_indices.truncate(plan.new_nq * 6);
    geom.tri_to_face.truncate(plan.new_nq * 2);
    state.edges.truncate(plan.new_nq);
    state.hashes.truncate(plan.new_nq);

    // Vertices and attributes.
    let (from, to): (Vec<u32>, Vec<u32>) = plan.vert_moves.iter().copied().unzip();
    for (axis, new) in [(&mut geom.px, &patch.surf.px), (&mut geom.py, &patch.surf.py), (&mut geom.pz, &patch.surf.pz)] {
        roomy(axis, old_vc.max(plan.new_vc));
        axis.resize(old_vc.max(plan.new_vc), 0.0);
        for (&from, &to) in from.iter().zip(&to) {
            axis[to as usize] = axis[from as usize];
        }
        for (&v, &x) in plan.vert_of.iter().zip(new) {
            axis[v as usize] = x;
        }
        axis.truncate(plan.new_vc);
    }
    for axis in [&mut geom.nx, &mut geom.ny, &mut geom.nz] {
        roomy(axis, old_vc.max(plan.new_vc));
        axis.resize(old_vc.max(plan.new_vc), 0.0);
        for (&from, &to) in from.iter().zip(&to) {
            axis[to as usize] = axis[from as usize];
        }
        axis.truncate(plan.new_vc);
    }
    let new_slots: Vec<u32> = plan.new_quads.iter().chain(&plan.reread).map(|q| q.0).collect();
    for ((domain, name), column) in &mut attrs.columns {
        let (len, room, from, to, at) = match domain {
            AttrDomain::Vertex => (plan.new_vc, old_vc.max(plan.new_vc), &from, &to, &plan.vert_of),
            AttrDomain::Face => (plan.new_nq, old_nq.max(plan.new_nq), &moved_from, &moved_to, &new_slots),
            AttrDomain::Mesh => continue,
            AttrDomain::Edge => {
                column.resize(plan.new_nq * 2);
                continue;
            }
            AttrDomain::Corner if painted && name == semantic::UV0 => continue,
            AttrDomain::Corner => {
                column.resize(plan.new_nq * if name == semantic::UV0 { 6 } else { 4 });
                continue;
            }
        };
        column.resize(room);
        column.permute_places(to, from);
        // A kept quad stays in its chart, whatever triangle its other values come from.
        if let (Some(redo), true) = (&mut repainted, name == CHART_ATTR) {
            column.set_places(&redo.slots, &AttrColumn::U8(std::mem::take(&mut redo.dir)));
        } else if let Some(new) = fresh.get(*domain, name) {
            column.set_places(at, new);
        }
        column.resize(len);
    }
    if attrs.get_f32(AttrDomain::Mesh, "auto_smooth_cos").is_none_or(|c| c.first() != Some(&-1.1)) {
        attrs.columns.insert((AttrDomain::Mesh, "auto_smooth_cos".to_string()), AttrColumn::F32(vec![-1.1]));
    }
    for (set, from, to, at, new, room, len) in [
        (&mut attrs.vert_hide, &from, &to, &plan.vert_of, &fresh.vert_hide, old_vc.max(plan.new_vc), plan.new_vc),
        (&mut attrs.face_hide, &moved_from, &moved_to, &new_slots, &fresh.face_hide, old_nq.max(plan.new_nq), plan.new_nq),
    ] {
        set.resize(room, false);
        if set.count_ones() > 0 {
            for (&from, &to) in from.iter().zip(to) {
                let hidden = set.get(from as usize);
                set.set(to as usize, hidden);
            }
            for (n, &at) in at.iter().enumerate() {
                set.set(at as usize, new.get(n));
            }
        }
        set.resize(len, false);
    }
    attrs.vert_select = BitSet::new(plan.new_vc);
    attrs.face_select = BitSet::new(plan.new_nq);
    for set in [&mut attrs.edge_select, &mut attrs.edge_seam, &mut attrs.edge_sharp] {
        *set = BitSet::new(plan.new_nq * 2);
    }
    attrs.uv_pinned = BitSet::new(plan.new_nq * 4);

    // Hashes and normals of all quads around the rebuilt vertices.
    let mut around: Vec<u32> = near
        .iter()
        .map(|q| quad_to.get(q).copied().unwrap_or(*q))
        .chain(new_slots.iter().copied())
        .filter(|&q| (q as usize) < plan.new_nq)
        .collect();
    around.sort_unstable();
    around.dedup();
    let hashes: Vec<u64> = par_fill(around.len(), |n| {
        let t = &geom.tri_indices[around[n] as usize * 6..];
        quad_hash(geom, [t[0], t[1], t[2], t[5]])
    });
    for (&q, h) in around.iter().zip(hashes) {
        state.hashes[q as usize] = h;
    }
    let ringed: Vec<u32> = touched.iter().copied().filter(|&v| changed[v as usize] != 0).collect();
    renew_normals(geom, &around, &ringed);
    geom.invalidate_adjacency();
    geom.recompute_aabb();

    if let (Some((stack, was)), Some(redo)) = (gutter, &mut repainted) {
        let clock = super::now();
        stack.patch_uv_gutter(was, geom, attrs, &redo.emptied, &redo.touched, &redo.triangles);
        done.paint = redo.report;
        done.paint.ms = paint_ms + super::ms(clock);
    }

    // The solid of the state.
    keep_solid(state, &region);
    if let (Some(u), Some(mut delta)) = (undo, delta.take()) {
        delta.drop_equal_flags(attrs);
        u.push(UndoEntry::MeshDelta { label: "Voxel Remesh", delta: Box::new(delta) });
    }
    done.stage_ms[5] = lap(&mut clock);

    // The spatial index and the copies on the graphics card take only what changed.
    let patched = pbvh.valid && {
        let slot_to: DetHashMap<usize, usize> =
            plan.quad_moves.iter().flat_map(|&(from, to)| [(from as usize * 2, to as usize * 2), (from as usize * 2 + 1, to as usize * 2 + 1)]).collect();
        joined.sort_unstable();
        joined.dedup();
        let remapped: Vec<usize> = slot_to.values().copied().collect();
        pbvh.patch_after_dyntopo(geom, &joined, &leaves_before, &slot_to, &remapped, &plan.vert_moves, true)
    };
    if patched {
        if plan.new_vc < old_vc {
            dirty.note_tracked_shrink(plan.new_vc as u32);
        }
        mark(dirty, &touched, DirtyFlags::POSITIONS.union(DirtyFlags::NORMALS).union(DirtyFlags::TOPOLOGY).union(DirtyFlags::RENDER_PACKED));
        dirty.flags = dirty.flags.union(DirtyFlags::TOPOLOGY);
        dirty.topology_generation = dirty.topology_generation.wrapping_add(1);
        dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
    } else {
        pbvh.invalidate();
        dirty.mark_all_dirty(plan.new_vc as u32);
    }
    done.stage_ms[6] = lap(&mut clock);
    Some(done)
}

/// Works the normals of the listed vertices out again, weighted by area as in a remesh in full.
/// `quads` holds every quad around them.
fn renew_normals(geom: &mut GeometryStore, quads: &[u32], verts: &[u32]) {
    let crosses: Vec<[[f32; 3]; 2]> = par_fill(quads.len(), |n| {
        let q = quads[n] as usize * 6;
        [&geom.tri_indices[q..q + 3], &geom.tri_indices[q + 3..q + 6]].map(|t| {
            let p = |v: u32| [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]];
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        })
    });
    let mut sum = vec![[0.0f32; 3]; verts.len()];
    if verts.len().saturating_mul(16) < geom.vertex_count() {
        let mut at: DetHashMap<u32, u32> = DetHashMap::with_capacity_and_hasher(verts.len(), Default::default());
        for (n, &v) in verts.iter().enumerate() {
            at.insert(v, n as u32);
        }
        for (&q, crosses) in quads.iter().zip(&crosses) {
            for (t, n) in geom.tri_indices[q as usize * 6..q as usize * 6 + 6].chunks_exact(3).zip(crosses) {
                for &v in t {
                    if let Some(&s) = at.get(&v) {
                        for x in 0..3 {
                            sum[s as usize][x] += n[x];
                        }
                    }
                }
            }
        }
    } else {
        let mut at = vec![u32::MAX; geom.vertex_count()];
        for (n, &v) in verts.iter().enumerate() {
            at[v as usize] = n as u32;
        }
        for (&q, crosses) in quads.iter().zip(&crosses) {
            for (t, n) in geom.tri_indices[q as usize * 6..q as usize * 6 + 6].chunks_exact(3).zip(crosses) {
                for s in t.iter().map(|&v| at[v as usize]).filter(|&s| s != u32::MAX) {
                    for x in 0..3 {
                        sum[s as usize][x] += n[x];
                    }
                }
            }
        }
    }
    for (&v, n) in verts.iter().zip(&sum) {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-12 {
            (geom.nx[v as usize], geom.ny[v as usize], geom.nz[v as usize]) = (n[0] / len, n[1] / len, n[2] / len);
        }
    }
}

/// Puts the changed rows of the region into the solid of the state.
fn keep_solid(state: &mut DynaState, region: &Region) {
    let f = region.f;
    let slabs: Vec<usize> = (0..f.nz).filter(|&s| region.changed_row[s * f.ny..(s + 1) * f.ny].contains(&true)).collect();
    let (Some(&first), Some(&last)) = (slabs.first(), slabs.last()) else { return };
    let empty = || SignRows::default().close();
    let below = state.lo[2] - (f.lo[2] + first as i32);
    if below > 0 {
        state.solid.splice(0..0, (0..below).map(|_| empty()));
        state.lo[2] -= below;
    }
    let top = (f.lo[2] + last as i32 - state.lo[2]) as usize;
    if top >= state.solid.len() {
        state.solid.resize_with(top + 1, empty);
    }
    let made: Vec<SignRows> = par_fill(slabs.len(), |n| {
        let s = slabs[n];
        let old = &state.solid[(f.lo[2] + s as i32 - state.lo[2]) as usize];
        let mut out = SignRows::default();
        let (mut idx, mut jr) = (0usize, 0usize);
        let mut row = Vec::new();
        loop {
            while jr < f.ny && !region.changed_row[s * f.ny + jr] {
                jr += 1;
            }
            let next = if jr < f.ny { f.lo[1] + jr as i32 } else { i32::MAX };
            while idx < old.rows_j.len() && old.rows_j[idx] < next {
                out.push(old.rows_j[idx], old.row(idx));
                idx += 1;
            }
            if next == i32::MAX {
                break;
            }
            if idx < old.rows_j.len() && old.rows_j[idx] == next {
                idx += 1;
            }
            row.clear();
            region.solid.transitions(s * f.ny + jr, &mut row);
            out.push(next, &row);
            jr += 1;
        }
        out.close()
    });
    for (&s, rows) in slabs.iter().zip(made) {
        let k = f.lo[2] + s as i32;
        if let (Some(&low), Some(&high)) = (rows.rows_j.first(), rows.rows_j.last()) {
            state.lo[1] = state.lo[1].min(low);
            state.hi[1] = state.hi[1].max(high + 1);
            state.hi[2] = state.hi[2].max(k + 1);
            for &e in &rows.tr {
                state.lo[0] = state.lo[0].min(e);
                state.hi[0] = state.hi[0].max(e + 1);
            }
        }
        let slab = (k - state.lo[2]) as usize;
        state.solid[slab] = rows;
    }
}
