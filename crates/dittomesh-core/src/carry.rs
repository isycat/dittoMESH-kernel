//! Carries attributes across an edit that renumbers or adds vertices, edges and faces.
//!
//! An edit makes a [`Carry`] before it changes anything, tells it where each new vertex and face comes
//! from, and calls [`Carry::finish`] once the new mesh stands. Vertex, edge, face and corner values,
//! flags and the UV layout then follow the elements they belong to instead of their old numbers.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::data_transfer::closest_point_on_triangle;
use crate::det_hash::DetHashMap;
use crate::geometry::GeometryStore;
use crate::own_normals;
use crate::pool::parallel_for;
use crate::scene::triangle_uvs;
use crate::topology::{HalfEdgeMesh, NONE};

/// Marks an entry of `verts` as a place in the list of blends rather than an old vertex.
const BLEND: u32 = 1 << 31;

/// Old values with their weights, as places in a column.
pub(crate) type Weights = Vec<(u32, f32)>;

pub(crate) struct Carry {
    /// Whether the mesh has anything to carry. Without it every call returns at once.
    active: bool,
    /// The old vertex of every new one, a blend of several (see [`BLEND`]), or [`NONE`].
    verts: Vec<u32>,
    blend_starts: Vec<u32>,
    blend_parts: Weights,
    scratch: Weights,
    /// The old face of every new one, or [`NONE`].
    faces: Vec<u32>,
    /// The other old faces of a new face that joins several.
    joined: DetHashMap<u32, Vec<u32>>,
    /// The new vertex each old one became, for an edit that welds vertices.
    welded: Option<Vec<u32>>,
    /// The old edges that have a flag or a value: both ends and the number.
    edges: Vec<(u32, u32, u32)>,
    corners: Option<OldCorners>,
    own_normals: Option<own_normals::Before>,
}

/// The old triangles and what their corners hold.
struct OldCorners {
    columns: Vec<(String, AttrColumn)>,
    positions: Vec<[f32; 3]>,
    tris: Vec<u32>,
    /// The triangles of face `f` are `face_tris[face_starts[f]..face_starts[f + 1]]`.
    face_starts: Vec<u32>,
    face_tris: Vec<u32>,
}

/// The place on an old triangle that a welded vertex takes its corner values from.
struct WeldedCorners {
    chart_of_tri: Vec<u32>,
    places: DetHashMap<(u32, u32), (u32, [f32; 3])>,
}

fn pair(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

impl Carry {
    /// Remembers what `finish` needs of the mesh as it is. Vertices and faces come from themselves until told otherwise.
    pub(crate) fn new(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore) -> Self {
        Self::build(geom, topo, attrs, false)
    }

    /// As [`Self::new`], for an edit that welds vertices. UVs held per vertex move to the corners,
    /// because a welded vertex on a UV seam needs one for each side.
    pub(crate) fn welding(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore) -> Self {
        Self::build(geom, topo, attrs, true)
    }

    fn build(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore, welds: bool) -> Self {
        let flags = [
            &attrs.vert_select,
            &attrs.vert_hide,
            &attrs.edge_select,
            &attrs.edge_seam,
            &attrs.edge_sharp,
            &attrs.face_select,
            &attrs.face_hide,
        ];
        let active = attrs.columns.keys().any(|(domain, _)| *domain != AttrDomain::Mesh) || flags.iter().any(|set| set.count_ones() > 0);
        let mut carry = Self {
            active,
            verts: Vec::new(),
            blend_starts: vec![0],
            blend_parts: Vec::new(),
            scratch: Vec::new(),
            faces: Vec::new(),
            joined: DetHashMap::default(),
            welded: None,
            edges: Vec::new(),
            corners: None,
            own_normals: None,
        };
        if !active {
            return carry;
        }
        carry.verts = (0..geom.vertex_count() as u32).collect();
        let face_slots = topo.map_or_else(|| geom.tri_to_face.iter().map(|&f| f as usize + 1).max().unwrap_or(0), HalfEdgeMesh::total_face_slots);
        carry.faces = (0..face_slots as u32).collect();
        if let Some(topo) = topo {
            let columns: Vec<&AttrColumn> = attrs.columns.iter().filter(|((domain, _), _)| *domain == AttrDomain::Edge).map(|(_, column)| column).collect();
            let has_edge_flags = [&attrs.edge_select, &attrs.edge_seam, &attrs.edge_sharp].iter().any(|set| set.count_ones() > 0);
            if has_edge_flags || !columns.is_empty() {
                carry.edges = topo
                    .edge_alive
                    .iter_ones()
                    .filter(|&e| {
                        let e = e as usize;
                        [&attrs.edge_select, &attrs.edge_seam, &attrs.edge_sharp].iter().any(|set| set.get(e))
                            || columns.iter().any(|column| column.is_set(e))
                    })
                    .map(|e| (topo.edge_v0[e as usize], topo.edge_v1[e as usize], e))
                    .collect();
            }
        }
        carry.own_normals = own_normals::Before::of(geom, attrs);
        carry.corners = OldCorners::of(geom, topo, attrs, welds, face_slots);
        carry
    }

    /// Whether edges have values, so that the new mesh needs a topology to hold them.
    pub(crate) fn has_edges(&self) -> bool {
        !self.edges.is_empty()
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    /// Vertex `v` is a mix of vertices, given by their numbers in the mesh as it is being built.
    pub(crate) fn vert(&mut self, v: u32, parts: &[(u32, f32)]) {
        if !self.active {
            return;
        }
        self.blend_weighted(v, parts.iter().copied());
    }

    fn blend_weighted(&mut self, v: u32, parts: impl Iterator<Item = (u32, f32)>) {
        let Self { verts, blend_starts, blend_parts, scratch, .. } = self;
        scratch.clear();
        for (from, weight) in parts {
            let mut add_part = |old: u32, part: f32| {
                let add = part * weight;
                if add.abs() <= 1e-7 {
                    return;
                }
                match scratch.iter_mut().find(|(have, _)| *have == old) {
                    Some((_, sum)) => *sum += add,
                    None => scratch.push((old, add)),
                }
            };
            match verts.get(from as usize) {
                None | Some(&NONE) => {}
                Some(&code) if code & BLEND != 0 => {
                    let i = (code & !BLEND) as usize;
                    for &(old, part) in &blend_parts[blend_starts[i] as usize..blend_starts[i + 1] as usize] {
                        add_part(old, part);
                    }
                }
                Some(&old) => add_part(old, 1.0),
            }
        }
        let source = match scratch.as_slice() {
            [] => NONE,
            [(old, _)] => *old,
            slice => {
                blend_parts.extend_from_slice(slice);
                blend_starts.push(blend_parts.len() as u32);
                (blend_starts.len() as u32 - 2) | BLEND
            }
        };
        let v = v as usize;
        if verts.len() <= v {
            verts.resize(v + 1, NONE);
        }
        verts[v] = source;
    }

    /// Vertex `v` is a mix of old vertices.
    fn set_vert(&mut self, v: u32, parts: Weights) {
        self.set_vert_slice(v, &parts);
    }

    /// Resets the vertex map to `len` entries of [`NONE`] without allocating per-vertex `Vec`s.
    pub(crate) fn reset_verts(&mut self, len: usize) {
        if self.active {
            self.verts.clear();
            self.verts.resize(len, NONE);
        }
    }

    /// Sets vertex `v` from a borrowed slice of `(old_vertex, weight)` pairs (zero per-vertex `Vec` allocation).
    pub(crate) fn set_vert_slice(&mut self, v: u32, parts: &[(u32, f32)]) {
        let source = match parts {
            [] => NONE,
            [(old, _)] => *old,
            _ => {
                self.blend_parts.extend_from_slice(parts);
                self.blend_starts.push(self.blend_parts.len() as u32);
                (self.blend_starts.len() as u32 - 2) | BLEND
            }
        };
        let v = v as usize;
        if self.verts.len() <= v {
            self.verts.resize(v + 1, NONE);
        }
        self.verts[v] = source;
    }

    /// Vertex `v` lies at `t` between `a` and `b`.
    pub(crate) fn vert_between(&mut self, v: u32, a: u32, b: u32, t: f32) {
        self.vert(v, &[(a, 1.0 - t), (b, t)]);
    }

    /// Vertex `v` lies in the middle of `ring`.
    pub(crate) fn vert_amid(&mut self, v: u32, ring: &[u32]) {
        if self.active {
            let weight = 1.0 / ring.len().max(1) as f32;
            self.blend_weighted(v, ring.iter().map(|&r| (r, weight)));
        }
    }

    /// Face `f` is made from the old face `from`, or from none if that is [`NONE`].
    pub(crate) fn face(&mut self, f: u32, from: u32) {
        if !self.active {
            return;
        }
        let f = f as usize;
        if self.faces.len() <= f {
            self.faces.resize(f + 1, NONE);
        }
        self.faces[f] = from;
    }

    /// Face `f` joins the old faces `from`. It takes the values of the first.
    pub(crate) fn face_joining(&mut self, f: u32, from: &[u32]) {
        self.face(f, from.first().copied().unwrap_or(NONE));
        if self.active && from.len() > 1 {
            self.joined.insert(f, from[1..].to_vec());
        }
    }

    /// The new faces come from these old ones, in order.
    pub(crate) fn faces_from(&mut self, from: Vec<u32>) {
        if self.active {
            self.faces = from;
        }
    }

    /// The vertices are renumbered: vertex `i` is the one that was `order[i]`.
    pub(crate) fn keep_verts(&mut self, order: &[u32]) {
        if !self.active {
            return;
        }
        if let Some(new_of) = &mut self.welded {
            let mut place = vec![NONE; self.verts.len()];
            for (i, &v) in order.iter().enumerate() {
                place[v as usize] = i as u32;
            }
            for v in new_of.iter_mut().filter(|v| **v != NONE) {
                *v = place[*v as usize];
            }
        }
        self.verts = order.iter().map(|&v| self.verts.get(v as usize).copied().unwrap_or(NONE)).collect();
    }

    /// The vertices are made anew, each a mix of old ones.
    pub(crate) fn verts_from(&mut self, parts: Vec<Weights>) {
        if self.active {
            self.verts = vec![NONE; parts.len()];
            for (v, parts) in parts.into_iter().enumerate() {
                self.set_vert(v as u32, parts);
            }
        }
    }

    /// Several old vertices became one: `new_of[old]` is the new vertex, or [`NONE`].
    pub(crate) fn weld(&mut self, new_of: Vec<u32>) {
        if self.active {
            self.welded = Some(new_of);
        }
    }

    fn blend(&self, code: u32) -> &[(u32, f32)] {
        let i = (code & !BLEND) as usize;
        &self.blend_parts[self.blend_starts[i] as usize..self.blend_starts[i + 1] as usize]
    }

    /// Gives `attrs`, which still has the old values, those of the new mesh, and sizes it to that mesh.
    pub(crate) fn finish(mut self, geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &mut AttributeStore) {
        let (verts, tris) = (geom.vertex_count(), geom.tri_count());
        let (edges, faces, corners) = topo.map_or_else(
            || (0, geom.tri_to_face.iter().map(|&f| f as usize + 1).max().unwrap_or(0), tris * 3),
            |t| (t.total_edge_slots(), t.total_face_slots(), t.total_corner_slots()),
        );
        if !self.active {
            attrs.resize_domains(verts, edges, faces, corners);
            return;
        }
        self.verts.resize(verts, NONE);
        self.faces.resize(faces, NONE);
        self.part_joined();
        let welded = self.place_welded(geom);
        self.carry_verts(attrs);
        if let Some(topo) = topo {
            for (f, from) in self.faces.iter_mut().enumerate() {
                if !topo.face_alive.get(f) {
                    *from = NONE;
                }
            }
        }
        attrs.permute_faces(&self.faces);
        let old_edges = OldEdges::take(attrs);
        attrs.resize_domains(verts, edges, faces, corners);
        if let Some(topo) = topo {
            self.carry_edges(topo, old_edges, attrs);
        }
        self.carry_corners(geom, welded.as_ref(), attrs);
        self.carry_own_normals(geom, attrs);
    }

    /// Triangles that are still there keep the normals that they came with. So do those of a face that is only cut
    /// into triangles another way.
    fn carry_own_normals(&self, geom: &GeometryStore, attrs: &mut AttributeStore) {
        let Some(before) = &self.own_normals else { return };
        let whole = |v: u32| self.verts[v as usize];
        let was = |v: u32| if whole(v) & BLEND == 0 { whole(v) } else { NONE };
        let recut = |t: usize| {
            let old = self.corners.as_ref()?;
            let from = *self.faces.get(*geom.tri_to_face.get(t)? as usize)?;
            let corner_at = |v: u32| old.tris_of(from).iter().flat_map(|&t| t * 3..t * 3 + 3).find(|&corner| old.tris[corner as usize] == v);
            let places = [0, 1, 2].map(|k| corner_at(was(geom.tri_indices[t * 3 + k])).unwrap_or(NONE));
            // The sides of an extrusion have the same old vertex twice.
            let [a, b, c] = places;
            (!places.contains(&NONE) && a != b && b != c && c != a).then_some(places)
        };
        match &self.welded {
            Some(new_of) => before.hand_on(geom, attrs, |v| new_of[v as usize], |v| v, |_| None),
            None => before.hand_on(geom, attrs, |v| v, was, recut),
        }
    }

    /// Corner values must not mix pieces of the UV layout, so a face only draws on those of the
    /// faces it joins that are in the piece of the first.
    fn part_joined(&mut self) {
        let Some(old) = self.corners.as_ref().filter(|_| !self.joined.is_empty()) else { return };
        let charts = old.charts();
        let chart_of = |face: u32| old.tris_of(face).first().map(|&t| charts[t as usize]);
        for (face, others) in &mut self.joined {
            let chart = chart_of(self.faces[*face as usize]);
            others.retain(|&other| chart_of(other) == chart);
        }
    }

    /// As [`Self::finish`], for a mesh whose faces are its triangles. The topology is left to be built
    /// when it is needed, unless edges have values to keep.
    pub(crate) fn finish_triangles(self, geom: &GeometryStore, topo: &mut Option<HalfEdgeMesh>, attrs: &mut AttributeStore) {
        *topo = self.has_edges().then(|| HalfEdgeMesh::from_triangles(geom.vertex_count(), &geom.tri_indices));
        self.finish(geom, topo.as_ref(), attrs);
    }

    /// The edges where the UV layout, the material or the face set changes, with the triangles on both sides.
    pub(crate) fn borders(&self, geom: &GeometryStore, attrs: &AttributeStore) -> Vec<[u32; 4]> {
        let Some(old) = &self.corners else { return Vec::new() };
        let uvs = old.uvs();
        let kinds = [semantic::MATERIAL_SLOT, semantic::FACE_SET].map(|name| attrs.get(AttrDomain::Face, name));
        let face = |t: u32| geom.tri_to_face.get(t as usize).copied().unwrap_or(t) as usize;
        let differ = |f: usize, g: usize| {
            kinds.iter().flatten().any(|column| match column {
                AttrColumn::U32(ids) => ids.get(f) != ids.get(g),
                AttrColumn::I32(ids) => ids.get(f) != ids.get(g),
                _ => false,
            })
        };
        let mut out = Vec::new();
        old.each_shared_edge(|a, b, c, d| {
            if differ(face(c / 3), face(d / 3)) || uvs.is_some_and(|uvs| !old.uvs_agree(uvs, [a, b], c, d)) {
                out.push([a, b, c / 3, d / 3]);
            }
        });
        out
    }

    fn carry_verts(&self, attrs: &mut AttributeStore) {
        if self.verts.iter().enumerate().all(|(v, &from)| v as u32 == from) && attrs.vert_select.len() == self.verts.len() {
            return;
        }
        let skin = blended_skin(self, attrs);
        let has_skin = skin.is_some();
        for ((domain, name), column) in &mut attrs.columns {
            if *domain != AttrDomain::Vertex {
                break;
            }
            if has_skin && (name == semantic::SKIN_INDICES4 || name == semantic::SKIN_WEIGHTS4) {
                continue;
            }
            *column = gather(column, self.verts.len(), |v, parts| match self.verts[v] {
                NONE => {}
                code if code & BLEND != 0 => parts.extend_from_slice(self.blend(code)),
                old => parts.push((old, 1.0)),
            });
        }
        if let Some((bones, weights)) = skin {
            attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(bones));
            attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(weights));
        }
        for bits in [&mut attrs.vert_select, &mut attrs.vert_hide] {
            let mut moved = BitSet::new(self.verts.len());
            if bits.count_ones() > 0 {
                for (v, &code) in self.verts.iter().enumerate() {
                    let set = match code {
                        NONE => false,
                        code if code & BLEND != 0 => self.blend(code).iter().all(|&(old, _)| bits.get(old as usize)),
                        old => bits.get(old as usize),
                    };
                    if set {
                        moved.set(v, true);
                    }
                }
            }
            *bits = moved;
        }
    }

    /// An edge takes the values of the old edge it lies on, which both its ends name.
    fn carry_edges(&self, topo: &HalfEdgeMesh, mut old: OldEdges, attrs: &mut AttributeStore) {
        if self.edges.is_empty() {
            return;
        }
        let by_old: DetHashMap<(u32, u32), u32> = self.edges.iter().map(|&(a, b, e)| (pair(a, b), e)).collect();
        let mut by_new: DetHashMap<(u32, u32), u32> = DetHashMap::default();
        if let Some(new_of) = &self.welded {
            for &(a, b, e) in &self.edges {
                let (a, b) = (new_of[a as usize], new_of[b as usize]);
                if a == NONE || b == NONE || a == b {
                    continue;
                }
                let first = *by_new.entry(pair(a, b)).or_insert(e);
                if first != e {
                    for bits in &mut old.flags {
                        if bits.get(e as usize) {
                            bits.set(first as usize, true);
                        }
                    }
                }
            }
        }
        let mut from = vec![NONE; topo.total_edge_slots()];
        let check_new = !by_new.is_empty();
        for e in topo.edge_alive.iter_ones() {
            let (a, b) = (topo.edge_v0[e as usize], topo.edge_v1[e as usize]);
            let found = if check_new { by_new.get(&pair(a, b)) } else { None }
                .or_else(|| self.old_line(a, b).and_then(|line| by_old.get(&line)));
            if let Some(&slot) = found {
                from[e as usize] = slot;
            }
        }
        old.put(&from, attrs);
    }

    /// The two old vertices that the vertices `a` and `b` lie between, if there are exactly two.
    fn old_line(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let mut ends = [NONE; 2];
        let mut add = |old: u32| {
            if ends.contains(&old) {
                return true;
            }
            let free = ends.iter().position(|&end| end == NONE);
            if let Some(free) = free {
                ends[free] = old;
            }
            free.is_some()
        };
        for v in [a, b] {
            let fits = match self.verts[v as usize] {
                NONE => false,
                code if code & BLEND != 0 => self.blend(code).iter().all(|&(old, _)| add(old)),
                old => add(old),
            };
            if !fits {
                return None;
            }
        }
        (ends[1] != NONE).then(|| pair(ends[0], ends[1]))
    }

    /// Finds the place of every welded vertex on the old surface: the nearest point of the
    /// triangles that ended in it, one for each piece of the UV layout. Vertex values follow it too.
    fn place_welded(&mut self, geom: &GeometryStore) -> Option<WeldedCorners> {
        let Self { verts, blend_starts, blend_parts, welded, corners, .. } = self;
        let (new_of, old) = (welded.as_ref()?, corners.as_ref()?);
        let vc = geom.vertex_count();
        let mut moved: Vec<(f32, u32, [f32; 3])> = vec![(f32::INFINITY, NONE, [0.0; 3]); vc];
        let chart_of_tri = old.charts();
        let mut nearest: DetHashMap<(u32, u32), (f32, u32, [f32; 3])> = DetHashMap::with_capacity_and_hasher(vc * 2, Default::default());
        for (t, tri) in old.tris.chunks_exact(3).enumerate() {
            for k in 0..3 {
                let v = new_of[tri[k] as usize];
                if v == NONE || tri[..k].iter().any(|&earlier| new_of[earlier as usize] == v) {
                    continue;
                }
                let pos = geom.vertex_pos(v);
                let (distance, weights) = old.closest(t, pos);
                let best = nearest.entry((v, chart_of_tri[t])).or_insert((f32::INFINITY, NONE, [0.0; 3]));
                if distance < best.0 {
                    *best = (distance, t as u32, weights);
                }
                let stands = old.positions.get(verts[v as usize] as usize) == Some(&pos);
                if !stands {
                    if let Some(best) = moved.get_mut(v as usize) {
                        if distance < best.0 {
                            *best = (distance, t as u32, weights);
                        }
                    }
                }
            }
        }
        for (v, &(_, t, weights)) in moved.iter().enumerate() {
            if t == NONE {
                continue;
            }
            let mut buf = [(0u32, 0.0f32); 3];
            let mut len = 0;
            for k in 0..3 {
                if weights[k] > 0.0 {
                    buf[len] = (old.tris[t as usize * 3 + k], weights[k]);
                    len += 1;
                }
            }
            let parts = &buf[..len];
            let source = match parts {
                [] => NONE,
                [(old_v, _)] => *old_v,
                _ => {
                    blend_parts.extend_from_slice(parts);
                    blend_starts.push(blend_parts.len() as u32);
                    (blend_starts.len() as u32 - 2) | BLEND
                }
            };
            if verts.len() <= v {
                verts.resize(v + 1, NONE);
            }
            verts[v] = source;
        }
        Some(WeldedCorners { chart_of_tri, places: nearest.into_iter().map(|(key, (_, t, weights))| (key, (t, weights))).collect() })
    }

    fn carry_corners(&self, geom: &GeometryStore, welded: Option<&WeldedCorners>, attrs: &mut AttributeStore) {
        let Some(old) = &self.corners else { return };
        for (name, column) in &old.columns {
            let moved = gather(column, geom.tri_count() * 3, |corner, parts| {
                let face = geom.tri_to_face.get(corner / 3).copied().unwrap_or(corner as u32 / 3);
                self.corner_parts(old, welded, geom, geom.tri_indices[corner], face, parts);
            });
            attrs.set_column(AttrDomain::Corner, name, moved);
        }
    }

    /// The old corners that the corner of `face` at vertex `v` takes its values from.
    fn corner_parts(&self, old: &OldCorners, welded: Option<&WeldedCorners>, geom: &GeometryStore, v: u32, face: u32, parts: &mut Weights) {
        let first = self.faces.get(face as usize).copied().unwrap_or(NONE);
        if first == NONE {
            return;
        }
        let others = self.joined.get(&face).map_or(&[][..], Vec::as_slice);
        let sources = || std::iter::once(first).chain(others.iter().copied());
        if let Some(welded) = welded {
            for f in sources() {
                let Some(&t) = old.tris_of(f).first() else { continue };
                if let Some((t, weights)) = welded.places.get(&(v, welded.chart_of_tri[t as usize])) {
                    parts.extend((0..3).filter(|&k| weights[k] > 0.0).map(|k| (t * 3 + k as u32, weights[k])));
                    return;
                }
            }
        }
        let corner_at = |vertex: u32| {
            sources().flat_map(|f| old.tris_of(f)).flat_map(|&t| t * 3..t * 3 + 3).find(|&corner| old.tris[corner as usize] == vertex)
        };
        match self.verts[v as usize] {
            NONE => {}
            code if code & BLEND != 0 => {
                for &(vertex, weight) in self.blend(code) {
                    match corner_at(vertex) {
                        Some(corner) => parts.push((corner, weight)),
                        None => {
                            parts.clear();
                            break;
                        }
                    }
                }
            }
            vertex => parts.extend(corner_at(vertex).map(|corner| (corner, 1.0))),
        }
        if parts.is_empty() {
            // The vertex comes from beyond the source face: take the nearest point on it.
            let p = geom.vertex_pos(v);
            let nearest = sources()
                .flat_map(|f| old.tris_of(f))
                .map(|&t| (t, old.closest(t as usize, p)))
                .min_by(|a, b| a.1.0.total_cmp(&b.1.0));
            if let Some((t, (_, weights))) = nearest {
                parts.extend((0..3).filter(|&k| weights[k] > 0.0).map(|k| (t * 3 + k as u32, weights[k])));
            }
        }
    }
}

impl OldCorners {
    fn of(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore, welds: bool, face_slots: usize) -> Option<Self> {
        let corner_count = geom.tri_count() * 3;
        let mut columns: Vec<(String, AttrColumn)> = attrs
            .columns
            .iter()
            .filter(|((domain, name), column)| {
                *domain == AttrDomain::Corner && ![semantic::UV0, semantic::OWN_NORMAL].contains(&name.as_str()) && column.len() == corner_count
            })
            .map(|((_, name), column)| (name.clone(), column.clone()))
            .collect();
        if attrs.uv0_corner().is_some() || (welds && attrs.uv0_vertex().is_some()) {
            columns.push((semantic::UV0.to_string(), AttrColumn::Vec2(triangle_uvs(geom, topo, attrs))));
        }
        if columns.is_empty() && !welds && own_normals::codes(geom, attrs).is_none() {
            return None;
        }
        let face_of = |t: usize| geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
        let slots = (0..geom.tri_count()).map(|t| face_of(t) + 1).max().unwrap_or(0).max(face_slots);
        let mut face_starts = vec![0u32; slots + 1];
        for t in 0..geom.tri_count() {
            face_starts[face_of(t) + 1] += 1;
        }
        for f in 0..slots {
            face_starts[f + 1] += face_starts[f];
        }
        let tc = geom.tri_count();
        let mut next = face_starts.clone();
        let mut face_tris = Vec::with_capacity(tc);
        // SAFETY: `u32` is `Copy`; every slot `0..tc` is written once in the loop below.
        unsafe { face_tris.set_len(tc) };
        for t in 0..tc {
            let place = &mut next[face_of(t)];
            face_tris[*place as usize] = t as u32;
            *place += 1;
        }
        let vc = geom.vertex_count();
        let positions = if vc >= 16_384 {
            let mut out: Vec<[f32; 3]> = Vec::with_capacity(vc);
            // SAFETY: `[f32; 3]` is `Copy`; every slot `0..vc` is written in disjoint ranges below.
            unsafe { out.set_len(vc) };
            let dst_p = out.as_mut_ptr() as usize;
            let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
            parallel_for(vc, 8192, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 3];
                for v in s..e {
                    *dst.add(v) = [px[v], py[v], pz[v]];
                }
            });
            out
        } else {
            (0..vc).map(|v| geom.vertex_pos(v as u32)).collect()
        };
        Some(Self {
            columns,
            positions,
            tris: crate::geometry::copy_on_all_cores(&geom.tri_indices),
            face_starts,
            face_tris,
        })
    }

    fn tris_of(&self, face: u32) -> &[u32] {
        let f = face as usize;
        if f + 1 >= self.face_starts.len() {
            return &[];
        }
        &self.face_tris[self.face_starts[f] as usize..self.face_starts[f + 1] as usize]
    }

    fn closest(&self, t: usize, p: [f32; 3]) -> (f32, [f32; 3]) {
        let [a, b, c] = [0, 1, 2].map(|k| self.positions[self.tris[t * 3 + k] as usize]);
        closest_point_on_triangle(p, a, b, c)
    }

    /// The piece of the UV layout each triangle is in: pieces end where the UVs of two neighbours differ.
    fn charts(&self) -> Vec<u32> {
        let count = self.tris.len() / 3;
        let Some(uvs) = self.uvs() else { return vec![0; count] };
        let mut parent: Vec<u32> = (0..count as u32).collect();
        fn root(parent: &mut [u32], mut t: u32) -> u32 {
            while parent[t as usize] != t {
                parent[t as usize] = parent[parent[t as usize] as usize];
                t = parent[t as usize];
            }
            t
        }
        self.each_shared_edge(|a, b, c, d| {
            if self.uvs_agree(uvs, [a, b], c, d) {
                let (p, q) = (root(&mut parent, c / 3), root(&mut parent, d / 3));
                parent[q as usize] = p;
            }
        });
        (0..count as u32).map(|t| root(&mut parent, t)).collect()
    }

    fn uvs(&self) -> Option<&[[f32; 2]]> {
        self.columns.iter().find(|(name, _)| name == semantic::UV0).and_then(|(_, column)| match column {
            AttrColumn::Vec2(uvs) => Some(uvs.as_slice()),
            _ => None,
        })
    }

    /// Calls `visit` with both vertices of every edge that triangles share, and the corners where
    /// that edge starts in two of them.
    fn each_shared_edge(&self, mut visit: impl FnMut(u32, u32, u32, u32)) {
        let vc = self.positions.len();
        let corners = (self.tris.len() / 3) * 3;
        if corners >= 1024 && vc > 0 {
            let mut ends = vec![0u32; vc + 1];
            let mut in_bounds = true;
            for tri in self.tris[..corners].chunks_exact(3) {
                let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
                let (a0, a1, a2) = (v0.min(v1) as usize, v1.min(v2) as usize, v2.min(v0) as usize);
                if a0 >= vc || a1 >= vc || a2 >= vc {
                    in_bounds = false;
                    break;
                }
                ends[a0 + 1] += 1;
                ends[a1 + 1] += 1;
                ends[a2 + 1] += 1;
            }
            if in_bounds {
                for v in 1..=vc {
                    ends[v] += ends[v - 1];
                }
                let mut uses: Vec<(u32, u32)> = Vec::with_capacity(corners);
                // SAFETY: `(u32, u32)` is `Copy`; every slot `0..corners` is written once below.
                unsafe { uses.set_len(corners) };
                for (t, tri) in self.tris[..corners].chunks_exact(3).enumerate() {
                    let base = (t * 3) as u32;
                    let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
                    for (edge_idx, (u, v)) in [(v0, v1), (v1, v2), (v2, v0)].into_iter().enumerate() {
                        let (a, b) = pair(u, v);
                        let at = &mut ends[a as usize];
                        uses[*at as usize] = (b, base + edge_idx as u32);
                        *at += 1;
                    }
                }
                let mut start = 0usize;
                for (a, &end) in ends[..vc].iter().enumerate() {
                    let end = end as usize;
                    let around = &mut uses[start..end];
                    around.sort_unstable();
                    for two in around.windows(2) {
                        if two[0].0 == two[1].0 {
                            visit(a as u32, two[0].0, two[0].1, two[1].1);
                        }
                    }
                    start = end;
                }
                return;
            }
        }
        let mut sides: Vec<(u32, u32, u32)> = Vec::with_capacity(self.tris.len());
        for (t, tri) in self.tris.chunks_exact(3).enumerate() {
            let base = (t * 3) as u32;
            let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
            let (a0, b0) = pair(v0, v1);
            let (a1, b1) = pair(v1, v2);
            let (a2, b2) = pair(v2, v0);
            sides.push((a0, b0, base));
            sides.push((a1, b1, base + 1));
            sides.push((a2, b2, base + 2));
        }
        sides.sort_unstable();
        for two in sides.windows(2) {
            let ((a, b, c), (d, e, f)) = (two[0], two[1]);
            if (a, b) == (d, e) {
                visit(a, b, c, f);
            }
        }
    }

    /// Whether the edges that start at the corners `c` and `d`, with the same `ends`, have the same UVs.
    fn uvs_agree(&self, uvs: &[[f32; 2]], ends: [u32; 2], c: u32, d: u32) -> bool {
        ends.iter().all(|&v| {
            let [p, q] = [c, d].map(|c| uvs[if self.tris[c as usize] == v { c } else { next_corner(c) } as usize]);
            (p[0] - q[0]).abs() < 1e-5 && (p[1] - q[1]).abs() < 1e-5
        })
    }
}

fn next_corner(c: u32) -> u32 {
    if c % 3 == 2 { c - 2 } else { c + 1 }
}

/// The flags and columns of the old edges, taken out of the store.
struct OldEdges {
    flags: [BitSet; 3],
    columns: Vec<(String, AttrColumn)>,
}

impl OldEdges {
    fn take(attrs: &mut AttributeStore) -> Self {
        let flags = [&mut attrs.edge_select, &mut attrs.edge_seam, &mut attrs.edge_sharp].map(|bits| std::mem::replace(bits, BitSet::new(0)));
        let mut columns = Vec::new();
        for ((domain, name), column) in &mut attrs.columns {
            if *domain == AttrDomain::Edge {
                let empty = AttrColumn::new(column.attr_type(), 0);
                columns.push((name.clone(), std::mem::replace(column, empty)));
            }
        }
        Self { flags, columns }
    }

    fn put(self, from: &[u32], attrs: &mut AttributeStore) {
        for (name, mut column) in self.columns {
            column.permute(from);
            attrs.set_column(AttrDomain::Edge, &name, column);
        }
        let [select, seam, sharp] = self.flags;
        for (into, old) in [(&mut attrs.edge_select, select), (&mut attrs.edge_seam, seam), (&mut attrs.edge_sharp, sharp)] {
            if old.count_ones() == 0 {
                continue;
            }
            for (e, &slot) in from.iter().enumerate() {
                if slot != NONE && old.get(slot as usize) {
                    into.set(e, true);
                }
            }
        }
    }
}

/// Bones and weights of vertices that lie between others: the four strongest of all their bones.
#[allow(clippy::type_complexity)]
fn blended_skin(carry: &Carry, attrs: &AttributeStore) -> Option<(Vec<[u16; 4]>, Vec<[f32; 4]>)> {
    let AttrColumn::U16x4(bones) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4)? else { return None };
    let AttrColumn::Vec4(weights) = attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4)? else { return None };
    let n = carry.verts.len();
    let mut out_bones: Vec<[u16; 4]> = Vec::with_capacity(n);
    let mut out_weights: Vec<[f32; 4]> = Vec::with_capacity(n);
    let bones_ptr = out_bones.as_mut_ptr() as usize;
    let weights_ptr = out_weights.as_mut_ptr() as usize;
    parallel_for(n, 4096, |start, end| {
        let mut all: Vec<(u16, f32)> = Vec::with_capacity(16);
        for v in start..end {
            let code = carry.verts[v];
            if code == NONE {
                // SAFETY: disjoint ranges in `0..n`.
                unsafe {
                    *(bones_ptr as *mut [u16; 4]).add(v) = [0u16; 4];
                    *(weights_ptr as *mut [f32; 4]).add(v) = [0.0f32; 4];
                }
                continue;
            }
            if code & BLEND == 0 {
                let old = code as usize;
                // SAFETY: disjoint ranges in `0..n`.
                unsafe {
                    *(bones_ptr as *mut [u16; 4]).add(v) = bones.get(old).copied().unwrap_or_default();
                    *(weights_ptr as *mut [f32; 4]).add(v) = weights.get(old).copied().unwrap_or_default();
                }
                continue;
            }
            all.clear();
            for &(old, part) in carry.blend(code) {
                let (Some(b), Some(w)) = (bones.get(old as usize), weights.get(old as usize)) else { continue };
                for k in 0..4 {
                    if w[k] <= 0.0 {
                        continue;
                    }
                    match all.iter_mut().find(|(bone, _)| *bone == b[k]) {
                        Some((_, sum)) => *sum += w[k] * part,
                        None => all.push((b[k], w[k] * part)),
                    }
                }
            }
            let total: f32 = all.iter().map(|(_, w)| w).sum();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            all.truncate(4);
            let kept: f32 = all.iter().map(|(_, w)| w).sum();
            let mut ob = [0u16; 4];
            let mut ow = [0.0f32; 4];
            for (k, &(bone, w)) in all.iter().enumerate() {
                ob[k] = bone;
                ow[k] = w * total / kept.max(1e-12);
            }
            // SAFETY: disjoint ranges in `0..n`.
            unsafe {
                *(bones_ptr as *mut [u16; 4]).add(v) = ob;
                *(weights_ptr as *mut [f32; 4]).add(v) = ow;
            }
        }
    });
    // SAFETY: `parallel_for` wrote every slot in `0..n`.
    unsafe {
        out_bones.set_len(n);
        out_weights.set_len(n);
    }
    Some((out_bones, out_weights))
}

/// A column of `len` values, each mixed from the old places and weights that `parts` lists for it.
/// Numbers that name something, such as a material slot, come from the place with the most weight.
fn gather(column: &AttrColumn, len: usize, parts: impl Fn(usize, &mut Weights) + Sync) -> AttrColumn {
    fn fill<T: Copy + Default + Send + Sync>(old: &[T], len: usize, parts: &(impl Fn(usize, &mut Weights) + Sync), mix: impl Fn(&[T], &[(u32, f32)]) -> T + Sync) -> Vec<T> {
        let mut out: Vec<T> = Vec::with_capacity(len);
        let place = out.as_mut_ptr() as usize;
        parallel_for(len, 8192, |begin, end| {
            let mut list = Weights::with_capacity(16);
            for i in begin..end {
                list.clear();
                parts(i, &mut list);
                list.retain(|&(from, _)| (from as usize) < old.len());
                let value = match list.as_slice() {
                    [] => T::default(),
                    [(from, _)] => old[*from as usize],
                    many => mix(old, many),
                };
                // SAFETY: the ranges of `parallel_for` do not overlap and lie within `out`.
                unsafe { *(place as *mut T).add(i) = value }
            }
        });
        // SAFETY: `parallel_for` wrote every slot in `0..len`.
        unsafe { out.set_len(len); }
        out
    }
    fn number(value: impl Fn(u32) -> f32, list: &[(u32, f32)]) -> f32 {
        let (mut sum, mut total, mut low, mut high) = (0.0f32, 0.0f32, f32::INFINITY, f32::NEG_INFINITY);
        for &(from, weight) in list {
            let x = value(from);
            sum += x * weight;
            total += weight;
            low = low.min(x);
            high = high.max(x);
        }
        // Rounding must not carry a value past those it is mixed from: a mask of 1 stays exactly 1.
        (sum / total).max(low).min(high)
    }
    fn numbers<const N: usize>(old: &[[f32; N]], list: &[(u32, f32)]) -> [f32; N] {
        let mut sum = [0.0f32; N];
        let mut low = [f32::INFINITY; N];
        let mut high = [f32::NEG_INFINITY; N];
        let mut total = 0.0f32;
        for &(from, weight) in list {
            let v = old[from as usize];
            total += weight;
            for k in 0..N {
                let x = v[k];
                sum[k] += x * weight;
                low[k] = low[k].min(x);
                high[k] = high[k].max(x);
            }
        }
        std::array::from_fn(|k| (sum[k] / total).max(low[k]).min(high[k]))
    }
    fn strongest<T: Copy>(old: &[T], list: &[(u32, f32)]) -> T {
        let mut best = list[0];
        for &part in list {
            if part.1 > best.1 {
                best = part;
            }
        }
        old[best.0 as usize]
    }
    let parts = &parts;
    match column {
        AttrColumn::F32(old) => AttrColumn::F32(fill(old, len, parts, |old, list| number(|from| old[from as usize], list))),
        AttrColumn::Vec2(old) => AttrColumn::Vec2(fill(old, len, parts, numbers)),
        AttrColumn::Vec3(old) => AttrColumn::Vec3(fill(old, len, parts, numbers)),
        AttrColumn::Vec4(old) => AttrColumn::Vec4(fill(old, len, parts, numbers)),
        AttrColumn::U32(old) => AttrColumn::U32(fill(old, len, parts, strongest)),
        AttrColumn::I32(old) => AttrColumn::I32(fill(old, len, parts, strongest)),
        AttrColumn::U8(old) => AttrColumn::U8(fill(old, len, parts, strongest)),
        AttrColumn::U16x4(old) => AttrColumn::U16x4(fill(old, len, parts, strongest)),
        AttrColumn::U64(old) => AttrColumn::U64(fill(old, len, parts, strongest)),
    }
}

/// The mix of the vertices of `ring` that stands for a point on its outline.
pub(crate) fn on_outline(positions: &[[f32; 3]], ring: &[u32], p: [f32; 3]) -> Weights {
    let mut best: Option<(f32, u32, u32, f32)> = None;
    for (i, &a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        let (pa, pb) = (positions[a as usize], positions[b as usize]);
        let (along, to): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| pb[k] - pa[k]), std::array::from_fn(|k| p[k] - pa[k]));
        let length2: f32 = along.iter().map(|x| x * x).sum();
        let t = (along.iter().zip(&to).map(|(x, y)| x * y).sum::<f32>() / length2.max(1e-20)).clamp(0.0, 1.0);
        let distance: f32 = (0..3).map(|k| (to[k] - along[k] * t).powi(2)).sum();
        if best.is_none_or(|(d, ..)| distance < d) {
            best = Some((distance, a, b, t));
        }
    }
    let Some((_, a, b, t)) = best else { return Weights::new() };
    [(a, 1.0 - t), (b, t)].into_iter().filter(|&(_, weight)| weight > 1e-6).collect()
}
