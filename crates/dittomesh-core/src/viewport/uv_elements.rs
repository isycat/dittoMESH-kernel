//! The vertices, edges and faces of a mesh as the UV view shows them. A vertex or an edge on a seam lies in
//! several places there, so what is chosen in the UV view is kept for each triangle corner beside the
//! selection of the mesh.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use super::refresh::{fingerprint, triangles_key};
use super::uv_cuts::{JOINED, edge_corners, first_uses};
use super::{EDGE_FLAG_SELECTED, SelectOpMode, segment_intersects_aabb_2d};
use crate::bitset::BitSet;
use crate::det_hash::det_map_with_capacity;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::selection::SelectionDomain;
use crate::topology::NONE;

const CORNERS_PER_CHUNK: usize = 3 << 12;

/// For an edge of the UV view of which one end is selected but not the edge: which end it is.
pub const EDGE_FLAG_START_SELECTED: u8 = 1 << 5;
pub const EDGE_FLAG_END_SELECTED: u8 = 1 << 6;

/// The corner that follows `c` in its triangle.
#[inline]
pub(super) fn next_corner(c: usize) -> usize {
    if c % 3 == 2 { c - 2 } else { c + 1 }
}

/// Fills a list in parallel, one value for each index.
fn filled<T: Copy + Default + Send + Sync>(len: usize, value: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(len);
    // SAFETY: `T: Copy` and every index `0..len` is initialized in `parallel_for` below before read.
    unsafe { out.set_len(len) };
    let to = super::SharedMut(out.as_mut_ptr());
    parallel_for(len, CORNERS_PER_CHUNK, |first, last| {
        let to = &to;
        for i in first..last {
            // SAFETY: every index belongs to one chunk.
            unsafe { *to.0.add(i) = value(i) };
        }
    });
    out
}

/// How the edges that start at the triangle corners belong together. Worked out once for the same triangles.
#[derive(Debug, Clone, Default)]
pub(crate) struct CornerEdges {
    key: Option<(u64, u64, usize)>,
    /// The first corner with the same edge.
    pub(super) first_use: Vec<u32>,
    /// The edge of the topology, or any other number than [`NONE`] where there is none. [`NONE`] marks a line inside
    /// a face, which is no edge of the mesh.
    pub(super) edge: Vec<u32>,
    /// Whether only one triangle has the edge.
    pub(super) rim: Vec<bool>,
}

impl CornerEdges {
    pub(crate) fn sync(&mut self, mesh: &Mesh) {
        let slots = mesh.topo.as_ref().map_or(usize::MAX, |topo| topo.total_edge_slots());
        let key = Some((triangles_key(&mesh.geom), mesh.dirty.topology_generation, slots));
        if self.key == key {
            return;
        }
        self.key = key;
        let triangles = &mesh.geom.tri_indices;
        let corners = triangles.len() / 3 * 3;
        self.first_use = first_uses(&triangles[..corners], mesh.geom.vertex_count());
        let first_use = &self.first_use;
        let mut uses = vec![0u8; corners];
        for &first in first_use {
            uses[first as usize] = uses[first as usize].saturating_add(1);
        }
        self.rim = filled(corners, |c| uses[first_use[c] as usize] == 1);
        self.edge = if let Some(topo) = &mesh.topo {
            filled(corners, |c| topo.find_edge(triangles[c], triangles[next_corner(c)]).unwrap_or(NONE))
        } else {
            let face = |c: usize| mesh.geom.tri_to_face.get(c / 3).copied().unwrap_or((c / 3) as u32);
            let mut edge = vec![0u32; corners];
            for c in 0..corners {
                let first = first_use[c] as usize;
                if first != c && face(first) == face(c) {
                    (edge[first], edge[c]) = (NONE, NONE);
                }
            }
            edge
        };
    }

    pub(super) fn is_edge(&self, c: usize) -> bool {
        self.edge[c] != NONE
    }

    /// Whether the edge at corner `c` and the first one with the same vertices lie on each other in the UVs.
    pub(super) fn joined(&self, triangles: &[u32], uvs: &[[f32; 2]], c: usize) -> bool {
        let first = self.first_use[c] as usize;
        let ((a, b), (first_a, first_b)) = (edge_corners(triangles, c), edge_corners(triangles, first));
        let apart = |p: usize, q: usize| (uvs[p][0] - uvs[q][0]).abs() + (uvs[p][1] - uvs[q][1]).abs();
        apart(a, first_a) + apart(b, first_b) <= JOINED
    }
}

/// The part of the selection that was made in the UV view, for each triangle corner: the vertex there, or the edge
/// that starts there. It holds as long as the selection of the mesh is the one it was made with.
#[derive(Debug, Clone, Default)]
pub(crate) struct UvPick {
    key: Option<(SelectionDomain, u64, u64)>,
    corners: Vec<bool>,
}

/// What of the UV view is selected: the vertex at each marked corner, the edge that starts there, or the
/// face around it.
pub(crate) struct UvMarks {
    pub(crate) domain: SelectionDomain,
    pub(crate) corners: Vec<bool>,
}

fn is_any(bits: &BitSet) -> bool {
    bits.as_words().iter().any(|&word| word != 0)
}

fn words_key(bits: &BitSet) -> u64 {
    // Unused places at the end don't count, so that growing the list keeps the key.
    let words = bits.as_words();
    let used = words.iter().rposition(|&word| word != 0).map_or(0, |last| last + 1);
    #[inline(always)]
    fn mix(state: u64, value: u64) -> u64 {
        (state ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
    }
    let mut lanes = [1u64, 2, 3, 4];
    let mut chunks = words[..used].chunks_exact(4);
    for chunk in &mut chunks {
        for (k, lane) in lanes.iter_mut().enumerate() {
            *lane = mix(*lane, chunk[k]);
        }
    }
    let rest = chunks.remainder().iter().fold((used * 2) as u64, |state, &word| {
        mix(mix(state, u64::from(word as u32)), u64::from((word >> 32) as u32))
    });
    lanes.into_iter().fold(rest, mix)
}

/// A box in the UVs.
#[derive(Clone, Copy)]
struct UvBox {
    lo: [f32; 2],
    hi: [f32; 2],
}

impl UvBox {
    fn holds(&self, p: [f32; 2]) -> bool {
        p[0] >= self.lo[0] && p[0] <= self.hi[0] && p[1] >= self.lo[1] && p[1] <= self.hi[1]
    }

    fn misses(&self, points: &[[f32; 2]]) -> bool {
        [0, 1].into_iter().any(|k| points.iter().all(|p| p[k] < self.lo[k]) || points.iter().all(|p| p[k] > self.hi[k]))
    }

    fn crosses_line(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        segment_intersects_aabb_2d(a, b, self.lo, self.hi)
    }

    fn touches_triangle(&self, t: [[f32; 2]; 3]) -> bool {
        !self.misses(&t)
            && ((0..3).any(|k| self.crosses_line(t[k], t[(k + 1) % 3]))
                || crate::scene::point_in_tri_2d([0, 1].map(|k| 0.5 * (self.lo[k] + self.hi[k])), t[0], t[1], t[2]))
    }
}

impl Mesh {
    fn selected_in(&self, domain: SelectionDomain) -> &BitSet {
        match domain {
            SelectionDomain::Vertex => &self.attrs.vert_select,
            SelectionDomain::Edge => &self.attrs.edge_select,
            SelectionDomain::Face => &self.attrs.face_select,
        }
    }

    /// The edges at the corners of the mesh as it is. They go back to the overlay after use, which keeps them.
    fn take_corner_edges(&mut self) -> CornerEdges {
        let mut links = std::mem::take(&mut self.uv_overlay.links);
        links.sync(self);
        links
    }

    fn uv_pick_key(&self, domain: SelectionDomain) -> (SelectionDomain, u64, u64) {
        (domain, words_key(self.selected_in(domain)), fingerprint(&self.geom.tri_indices))
    }

    /// What of the UV view is selected, or `None` when nothing is.
    ///
    /// A selection from elsewhere names vertices and edges, but not on which side of a seam. One that closes
    /// a whole triangle is shown with that triangle, any other one in all its places.
    pub(crate) fn uv_marks(&self, links: &CornerEdges, uvs: &[[f32; 2]]) -> Option<UvMarks> {
        let domain = [SelectionDomain::Face, SelectionDomain::Vertex, SelectionDomain::Edge]
            .into_iter()
            .find(|&domain| is_any(self.selected_in(domain)))?;
        let selected = self.selected_in(domain);
        let triangles = &self.geom.tri_indices;
        let corners = links.first_use.len();
        let face = |c: usize| self.geom.tri_to_face.get(c / 3).copied().unwrap_or((c / 3) as u32) as usize;
        if domain == SelectionDomain::Face {
            return Some(UvMarks { domain, corners: filled(corners, |c| selected.get(face(c))) });
        }
        if self.uv_pick.corners.len() == corners && self.uv_pick.key == Some(self.uv_pick_key(domain)) {
            return Some(UvMarks { domain, corners: self.uv_pick.corners.clone() });
        }
        let has = |c: usize| match domain {
            SelectionDomain::Vertex => selected.get(triangles[c] as usize),
            _ => links.is_edge(c) && selected.get(links.edge[c] as usize),
        };
        // A line inside a face is no edge of it, so it leaves the face closed.
        let mut open = vec![false; corners / 3];
        for c in 0..corners {
            open[c / 3] |= !has(c) && (domain == SelectionDomain::Vertex || links.is_edge(c));
        }
        if domain == SelectionDomain::Edge {
            let mut open_faces = BitSet::new((0..corners / 3).map(|t| face(t * 3) + 1).max().unwrap_or(0));
            (0..corners / 3).filter(|&t| open[t]).for_each(|t| open_faces.set(face(t * 3), true));
            for (t, slot) in open.iter_mut().enumerate() {
                *slot = open_faces.get(face(t * 3));
            }
        }
        let id = |c: usize| match domain {
            SelectionDomain::Vertex => triangles[c] as usize,
            _ => links.first_use[c] as usize,
        };
        let ids = if domain == SelectionDomain::Vertex { self.geom.vertex_count() } else { corners };
        let mut closed_somewhere = vec![false; ids];
        for c in (0..corners).filter(|&c| !open[c / 3] && has(c)) {
            closed_somewhere[id(c)] = true;
        }
        let mut marks = filled(corners, |c| has(c) && (!open[c / 3] || !closed_somewhere[id(c)]));
        if domain == SelectionDomain::Vertex {
            self.mark_joined_corners(&mut marks, uvs);
        } else {
            mark_joined_edges(&mut marks, links, triangles, uvs);
        }
        Some(UvMarks { domain, corners: marks })
    }

    /// Marks the corners that share their vertex and their place in the UVs with a marked one.
    fn mark_joined_corners(&self, marks: &mut [bool], uvs: &[[f32; 2]]) {
        let triangles = &self.geom.tri_indices;
        let same = |p: [f32; 2], q: [f32; 2]| (p[0] - q[0]).abs() + (p[1] - q[1]).abs() <= 1e-6;
        // The places of the marked corners, as a chain for each vertex.
        let mut last = vec![NONE; self.geom.vertex_count()];
        let mut places: Vec<([f32; 2], u32)> = Vec::new();
        let at = |last: &[u32], places: &[([f32; 2], u32)], c: usize| {
            let mut place = last[triangles[c] as usize];
            while place != NONE && !same(places[place as usize].0, uvs[c]) {
                place = places[place as usize].1;
            }
            place != NONE
        };
        for c in 0..marks.len() {
            if marks[c] && !at(&last, &places, c) {
                let v = triangles[c] as usize;
                places.push((uvs[c], last[v]));
                last[v] = places.len() as u32 - 1;
            }
        }
        let to = super::SharedMut(marks.as_mut_ptr());
        parallel_for(marks.len(), CORNERS_PER_CHUNK, |first, end| {
            let to = &to;
            for c in first..end {
                if at(&last, &places, c) {
                    // SAFETY: every corner belongs to one chunk.
                    unsafe { *to.0.add(c) = true };
                }
            }
        });
    }

    /// Returns the selected UV corners (with joined seam neighbors) and their average UV pivot without cloning UV0.
    pub(crate) fn uv_selected_corners_and_pivot(&mut self) -> (Vec<u32>, [f32; 2]) {
        let links = self.take_corner_edges();
        let out = {
            let uvs = self.borrow_triangle_uvs();
            let Some(marks) = self.uv_marks(&links, &uvs) else {
                self.uv_overlay.links = links;
                return (Vec::new(), [0.0; 2]);
            };
            let mut moving = marks.corners;
            if marks.domain == SelectionDomain::Edge {
                for c in 0..moving.len() / 3 {
                    let t = [moving[c * 3], moving[c * 3 + 1], moving[c * 3 + 2]];
                    for k in 0..3 {
                        moving[c * 3 + k] = t[k] || t[(k + 2) % 3];
                    }
                }
            }
            self.mark_joined_corners(&mut moving, &uvs);
            let corners: Vec<u32> = (0..moving.len() as u32).filter(|&c| moving[c as usize]).collect();
            let mut sum = [0.0f32; 2];
            for &c in &corners {
                let p = uvs[c as usize];
                sum[0] += p[0];
                sum[1] += p[1];
            }
            let inv = if corners.is_empty() { 0.0 } else { 1.0 / corners.len() as f32 };
            (corners, [sum[0] * inv, sum[1] * inv])
        };
        self.uv_overlay.links = links;
        out
    }

    /// Selects the vertices, edges or faces that a box in the UV view covers: vertices inside it, edges that it
    /// touches and faces that it touches. Returns how many triangle corners, edges or faces it covers.
    pub fn uv_select_elements_in_box(&mut self, domain: SelectionDomain, min: [f32; 2], max: [f32; 2], op: SelectOpMode) -> u32 {
        self.ensure_topology();
        let area = UvBox { lo: [min[0].min(max[0]), min[1].min(max[1])], hi: [min[0].max(max[0]), min[1].max(max[1])] };
        let links = self.take_corner_edges();
        let (hits, before) = {
            let uvs = self.borrow_triangle_uvs();
            let hits = match domain {
                SelectionDomain::Vertex => filled(uvs.len(), |c| area.holds(uvs[c])),
                SelectionDomain::Edge => filled(uvs.len(), |c| links.is_edge(c) && area.crosses_line(uvs[c], uvs[next_corner(c)])),
                SelectionDomain::Face => {
                    let touched = filled(uvs.len() / 3, |t| area.touches_triangle([uvs[t * 3], uvs[t * 3 + 1], uvs[t * 3 + 2]]));
                    filled(uvs.len(), |c| touched[c / 3])
                }
            };
            let before = if op == SelectOpMode::Replace {
                None
            } else {
                self.uv_marks(&links, &uvs).filter(|marks| marks.domain == domain).map(|marks| marks.corners)
            };
            (hits, before)
        };
        let covered = self.apply_uv_hits(&links, domain, &hits, before, op);
        self.uv_overlay.links = links;
        covered
    }

    /// Selects the UV island at a point, as vertices, edges or faces. Without an island there, `Replace` clears the
    /// selection. With `toggle` the island joins the selection, or leaves it when it was in it.
    pub fn uv_select_island_elements(&mut self, domain: SelectionDomain, u: f32, v: f32, toggle: bool) -> u32 {
        self.ensure_topology();
        let links = self.take_corner_edges();
        let (hits, before, op) = {
            let uvs = self.borrow_triangle_uvs();
            let hit = crate::scene::uv_triangle_near([u, v], &uvs);
            let islands = if hit.is_some() { uv_islands(self, &uvs) } else { Vec::new() };
            let hits = filled(uvs.len(), |c| {
                hit.is_some_and(|t| islands[c / 3] == islands[t]) && (domain != SelectionDomain::Edge || links.is_edge(c))
            });
            let existing = if toggle {
                self.uv_marks(&links, &uvs).filter(|marks| marks.domain == domain).map(|marks| marks.corners)
            } else {
                None
            };
            let was_in = toggle
                && hit.is_some_and(|t| {
                    existing.as_ref().is_some_and(|corners| (t * 3..t * 3 + 3).all(|c| corners[c] || !hits[c]))
                });
            let op = match (toggle, was_in) {
                (false, _) => SelectOpMode::Replace,
                (true, false) => SelectOpMode::Add,
                (true, true) => SelectOpMode::Subtract,
            };
            let before = if op == SelectOpMode::Replace { None } else { existing };
            (hits, before, op)
        };
        let covered = self.apply_uv_hits(&links, domain, &hits, before, op);
        self.uv_overlay.links = links;
        covered
    }

    fn apply_uv_hits(&mut self, links: &CornerEdges, domain: SelectionDomain, hits: &[bool], before: Option<Vec<bool>>, op: SelectOpMode) -> u32 {
        let marks = filled(hits.len(), |c| {
            let was = before.as_ref().is_some_and(|before| before[c]);
            if op == SelectOpMode::Subtract { was && !hits[c] } else { was || hits[c] }
        });
        let topo = self.topo.as_ref().unwrap();
        let slots = match domain {
            SelectionDomain::Vertex => self.geom.vertex_count(),
            SelectionDomain::Edge => topo.total_edge_slots(),
            SelectionDomain::Face => topo.total_face_slots(),
        };
        let mut selected = BitSet::new(slots);
        let mut covered = BitSet::new(slots);
        for c in 0..hits.len() {
            let element = match domain {
                SelectionDomain::Vertex => self.geom.tri_indices[c],
                SelectionDomain::Edge => links.edge[c],
                SelectionDomain::Face => self.geom.tri_to_face.get(c / 3).copied().unwrap_or((c / 3) as u32),
            } as usize;
            if element < slots {
                if marks[c] {
                    selected.set(element, true);
                }
                if hits[c] {
                    covered.set(element, true);
                }
            }
        }
        // A face has several triangles, of which a box may touch one.
        if domain == SelectionDomain::Face && op == SelectOpMode::Subtract {
            covered.iter_ones().for_each(|f| selected.set(f as usize, false));
        }
        self.attrs.vert_select.clear_all();
        self.attrs.edge_select.clear_all();
        self.attrs.face_select.clear_all();
        match domain {
            SelectionDomain::Vertex => self.attrs.vert_select = selected,
            SelectionDomain::Edge => self.attrs.edge_select = selected,
            SelectionDomain::Face => self.attrs.face_select = selected,
        }
        self.uv_pick = UvPick { key: (domain != SelectionDomain::Face).then(|| self.uv_pick_key(domain)), corners: marks };
        self.dirty.attribute_generation = self.dirty.attribute_generation.wrapping_add(1);
        covered.count_ones() as u32
    }
}

fn mark_joined_edges(marks: &mut [bool], links: &CornerEdges, triangles: &[u32], uvs: &[[f32; 2]]) {
    for c in 0..marks.len() {
        let first = links.first_use[c] as usize;
        if first != c && marks[c] && !marks[first] && links.joined(triangles, uvs, c) {
            marks[first] = true;
        }
    }
    for c in 0..marks.len() {
        let first = links.first_use[c] as usize;
        if first != c && !marks[c] && marks[first] && links.joined(triangles, uvs, c) {
            marks[c] = true;
        }
    }
}

/// The island of each triangle in the UV view, named by one of its triangles. Triangles belong together when they share
/// an edge of the surface that is not cut in the UVs. Islands that only touch or overlap stay apart.
pub(crate) fn uv_islands(mesh: &Mesh, uvs: &[[f32; 2]]) -> Vec<u32> {
    let geom = &mesh.geom;
    // Files can hold a vertex twice along a sharp edge.
    let mut at_place = det_map_with_capacity::<[u32; 3], u32>(geom.vertex_count());
    let place: Vec<u32> = (0..geom.vertex_count())
        .map(|v| *at_place.entry([geom.px[v] + 0.0, geom.py[v] + 0.0, geom.pz[v] + 0.0].map(f32::to_bits)).or_insert(v as u32))
        .collect();
    let triangles: Vec<u32> = geom.tri_indices.iter().map(|&v| place[v as usize]).collect();
    let links = CornerEdges { first_use: first_uses(&triangles, geom.vertex_count()), ..Default::default() };
    let mut parent: Vec<u32> = (0..uvs.len() as u32 / 3).collect();
    fn root(parent: &mut [u32], mut t: u32) -> u32 {
        while parent[t as usize] != t {
            parent[t as usize] = parent[parent[t as usize] as usize];
            t = parent[t as usize];
        }
        t
    }
    for c in 0..uvs.len() {
        let first = links.first_use[c] as usize;
        if first != c && links.joined(&triangles, uvs, c) {
            let (a, b) = (root(&mut parent, first as u32 / 3), root(&mut parent, c as u32 / 3));
            parent[b as usize] = a;
        }
    }
    (0..parent.len() as u32).map(|t| root(&mut parent, t)).collect()
}

/// The edges of a mesh in the UV view and their flags: those between two triangles that lie on each other there once,
/// all others for each of their triangles. `flags_of` gives the flags of the edge at a corner that don't come from the
/// selection.
pub(super) fn uv_lines(
    mesh: &Mesh,
    links: &CornerEdges,
    uvs: &[[f32; 2]],
    flags_of: impl Fn(usize) -> u8 + Sync,
    repeats: impl Fn(u8) -> bool + Sync,
) -> (Vec<f32>, Vec<u8>) {
    const HIDDEN: u8 = 1 << 7;
    let triangles = &mesh.geom.tri_indices;
    let corners = links.first_use.len();
    let marks = mesh.uv_marks(links, uvs);
    let selection_of = |c: usize| {
        let Some(marks) = &marks else { return 0 };
        let next = next_corner(c);
        match marks.domain {
            SelectionDomain::Vertex => match (marks.corners[c], marks.corners[next]) {
                (true, true) => EDGE_FLAG_SELECTED,
                (true, false) => EDGE_FLAG_START_SELECTED,
                (false, true) => EDGE_FLAG_END_SELECTED,
                (false, false) => 0,
            },
            _ => if marks.corners[c] { EDGE_FLAG_SELECTED } else { 0 },
        }
    };
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    let flags_buf = vec![0u8; corners];
    // SAFETY: `flags_buf` is uniquely owned here and `AtomicU8` has identical size and alignment to `u8`.
    let flags: &[AtomicU8] = unsafe { std::slice::from_raw_parts(flags_buf.as_ptr().cast::<AtomicU8>(), corners) };
    parallel_for(corners, CORNERS_PER_CHUNK, |begin, end| {
        for c in begin..end {
            if !links.is_edge(c) {
                flags[c].fetch_or(HIDDEN, Relaxed);
                continue;
            }
            let (own, selection) = (flags_of(c), selection_of(c));
            let first = links.first_use[c] as usize;
            if first == c || repeats(own) || !links.is_edge(first) || !links.joined(triangles, uvs, c) {
                flags[c].fetch_or(own | selection, Relaxed);
                continue;
            }
            flags[c].fetch_or(HIDDEN, Relaxed);
            let turned = triangles[first] != triangles[c];
            let selection = match selection {
                EDGE_FLAG_START_SELECTED if turned => EDGE_FLAG_END_SELECTED,
                EDGE_FLAG_END_SELECTED if turned => EDGE_FLAG_START_SELECTED,
                other => other,
            };
            flags[first].fetch_or(selection, Relaxed);
        }
    });
    let shown = |c: &usize| flags[*c].load(Relaxed) & HIDDEN == 0;
    let chunks = corners.div_ceil(CORNERS_PER_CHUNK);
    let span = |chunk: usize| chunk * CORNERS_PER_CHUNK..((chunk + 1) * CORNERS_PER_CHUNK).min(corners);
    let mut starts = vec![0usize; chunks + 1];
    {
        let cnt_p = super::SharedMut(starts.as_mut_ptr());
        parallel_for(chunks, 1, |begin, end| {
            let cnt_p = &cnt_p;
            for chunk in begin..end {
                // SAFETY: each chunk owns `starts[chunk + 1]`.
                unsafe { *cnt_p.0.add(chunk + 1) = span(chunk).filter(shown).count() };
            }
        });
    }
    for chunk in 0..chunks {
        starts[chunk + 1] += starts[chunk];
    }
    let count = starts[chunks];
    let mut pairs: Vec<f32> = Vec::with_capacity(count * 4);
    let mut out: Vec<u8> = Vec::with_capacity(count);
    // SAFETY: every index `0..count` is written in the `parallel_for` loop below before read.
    unsafe {
        pairs.set_len(count * 4);
        out.set_len(count);
    }
    let (to_pairs, to_flags) = (super::SharedMut(pairs.as_mut_ptr()), super::SharedMut(out.as_mut_ptr()));
    parallel_for(chunks, 1, |begin, end| {
        let (to_pairs, to_flags) = (&to_pairs, &to_flags);
        for chunk in begin..end {
            for (at, c) in (starts[chunk]..).zip(span(chunk).filter(shown)) {
                let (a, b) = (uvs[c], uvs[next_corner(c)]);
                let mut flag = flags[c].load(Relaxed);
                if flag & EDGE_FLAG_SELECTED != 0 {
                    flag &= !(EDGE_FLAG_START_SELECTED | EDGE_FLAG_END_SELECTED);
                }
                for (k, value) in [a[0], a[1], b[0], b[1]].into_iter().enumerate() {
                    // SAFETY: every edge has its own place.
                    unsafe { *to_pairs.0.add(at * 4 + k) = value };
                }
                // SAFETY: as above.
                unsafe { *to_flags.0.add(at) = flag };
            }
        }
    });
    (pairs, out)
}

#[cfg(test)]
#[path = "uv_elements_tests.rs"]
mod tests;
