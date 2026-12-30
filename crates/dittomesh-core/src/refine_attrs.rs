//! What the elements of a mesh carry (UVs, masks, groups, colors, seams, flags), taken along when the
//! elements get other numbers or when a subdivision puts new ones between them.
//!
//! Each element of the new mesh is a mix of a few elements of the old one ([`Mix`]). The numbering of
//! a subdivided mesh is that of [`crate::edit::subdivide_catmull_clark`]: the old vertices, then a
//! vertex for each live face, then one for each live edge. Its faces follow the old faces, one for
//! each corner.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::det_hash::DetHashMap;
use crate::own_normals;
use crate::pool::parallel_for;
use crate::topology::{HalfEdgeMesh, NONE};

/// Which old elements make up each new one, and by how much.
#[derive(Debug, Default)]
pub struct Mix {
    /// Where the parts of each new element begin, with the end of the last one.
    starts: Vec<u32>,
    parts: Vec<(u32, f32)>,
}

impl Mix {
    pub fn with_capacity(elements: usize) -> Self {
        let mut starts = Vec::with_capacity(elements + 1);
        starts.push(0);
        Self { starts, parts: Vec::with_capacity(elements) }
    }

    /// Adds an element that is the average of `from`. Without any it gets zeros.
    pub fn push(&mut self, from: impl IntoIterator<Item = u32>) {
        let begin = self.parts.len();
        self.parts.extend(from.into_iter().filter(|&place| place != NONE).map(|place| (place, 1.0)));
        let share = 1.0 / (self.parts.len() - begin).max(1) as f32;
        self.parts[begin..].iter_mut().for_each(|part| part.1 = share);
        self.starts.push(self.parts.len() as u32);
    }

    pub fn len(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn of(&self, element: usize) -> &[(u32, f32)] {
        &self.parts[self.starts[element] as usize..self.starts[element + 1] as usize]
    }

    /// Whether each new element is one old one.
    fn only_moves(&self) -> bool {
        self.starts.windows(2).all(|w| w[1] - w[0] <= 1)
    }

    /// The column of the new elements. Whole numbers name something, so they come from the first part.
    pub fn column(&self, old: &AttrColumn) -> AttrColumn {
        let len = self.len();
        macro_rules! mixed {
            ($kind:ident, $values:expr, $n:literal) => {{
                let values = $values;
                let mut out: Vec<[f32; $n]> = Vec::with_capacity(len);
                let out_ptr = out.as_mut_ptr() as usize;
                parallel_for(len, 8192, |start, end| {
                    for element in start..end {
                        let val = match self.of(element) {
                            [(place, _)] => values.get(*place as usize).copied().unwrap_or_default(),
                            parts => {
                                let mut sum = [0.0f32; $n];
                                for &(place, share) in parts {
                                    let value = values.get(place as usize).copied().unwrap_or_default();
                                    for (sum, value) in sum.iter_mut().zip(value) {
                                        *sum += value * share;
                                    }
                                }
                                sum
                            }
                        };
                        // SAFETY: disjoint ranges within `0..len`.
                        unsafe { *(out_ptr as *mut [f32; $n]).add(element) = val; }
                    }
                });
                // SAFETY: `parallel_for` wrote every slot in `0..len`.
                unsafe { out.set_len(len); }
                AttrColumn::$kind(out)
            }};
        }
        macro_rules! first {
            ($kind:ident, $ty:ty, $values:expr) => {{
                let values = $values;
                let mut out: Vec<$ty> = Vec::with_capacity(len);
                let out_ptr = out.as_mut_ptr() as usize;
                parallel_for(len, 8192, |start, end| {
                    for element in start..end {
                        let val = self.of(element).first().and_then(|part| values.get(part.0 as usize).copied()).unwrap_or_default();
                        // SAFETY: disjoint ranges within `0..len`.
                        unsafe { *(out_ptr as *mut $ty).add(element) = val; }
                    }
                });
                // SAFETY: `parallel_for` wrote every slot in `0..len`.
                unsafe { out.set_len(len); }
                AttrColumn::$kind(out)
            }};
        }
        match old {
            AttrColumn::F32(v) => {
                let mut out: Vec<f32> = Vec::with_capacity(len);
                let out_ptr = out.as_mut_ptr() as usize;
                parallel_for(len, 8192, |start, end| {
                    for element in start..end {
                        let val: f32 = self.of(element).iter().map(|&(place, share)| v.get(place as usize).copied().unwrap_or(0.0) * share).sum();
                        // SAFETY: disjoint ranges within `0..len`.
                        unsafe { *(out_ptr as *mut f32).add(element) = val; }
                    }
                });
                // SAFETY: `parallel_for` wrote every slot in `0..len`.
                unsafe { out.set_len(len); }
                AttrColumn::F32(out)
            }
            AttrColumn::Vec2(v) => mixed!(Vec2, v, 2),
            AttrColumn::Vec3(v) => mixed!(Vec3, v, 3),
            AttrColumn::Vec4(v) => mixed!(Vec4, v, 4),
            AttrColumn::U32(v) => first!(U32, u32, v),
            AttrColumn::I32(v) => first!(I32, i32, v),
            AttrColumn::U8(v) => first!(U8, u8, v),
            AttrColumn::U16x4(v) => first!(U16x4, [u16; 4], v),
            AttrColumn::U64(v) => first!(U64, u64, v),
        }
    }

    /// The flags of the new elements: set where every part has it.
    pub fn bits(&self, old: &BitSet) -> BitSet {
        let mut new = BitSet::new(self.len());
        if old.count_ones() > 0 {
            for element in 0..self.len() {
                let parts = self.of(element);
                if !parts.is_empty() && parts.iter().all(|part| old.get(part.0 as usize)) {
                    new.set(element, true);
                }
            }
        }
        new
    }
}

/// The four strongest bones of a mix of vertices, with weights that add up to one.
pub fn mix_bones(parts: impl IntoIterator<Item = ([u16; 4], [f32; 4], f32)>) -> ([u16; 4], [f32; 4]) {
    let mut bones: Vec<(u16, f32)> = Vec::with_capacity(8);
    mix_bones_into(parts, &mut bones)
}

fn mix_bones_into(parts: impl IntoIterator<Item = ([u16; 4], [f32; 4], f32)>, bones: &mut Vec<(u16, f32)>) -> ([u16; 4], [f32; 4]) {
    bones.clear();
    for (ids, weights, share) in parts {
        for (id, weight) in ids.into_iter().zip(weights).filter(|&(_, weight)| weight > 0.0) {
            match bones.iter_mut().find(|bone| bone.0 == id) {
                Some(bone) => bone.1 += weight * share,
                None => bones.push((id, weight * share)),
            }
        }
    }
    bones.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    bones.truncate(4);
    let total: f32 = bones.iter().map(|bone| bone.1).sum();
    let (mut ids, mut weights) = ([0; 4], [0.0; 4]);
    let inv_total = 1.0 / total.max(1e-12);
    for (slot, &(id, weight)) in bones.iter().enumerate() {
        ids[slot] = id;
        weights[slot] = weight * inv_total;
    }
    (ids, weights)
}

/// The faces of a mesh and how they are cut into triangles.
#[derive(Clone, Copy)]
pub struct Faces<'a> {
    pub topo: &'a HalfEdgeMesh,
    pub tri_indices: &'a [u32],
    pub tri_to_face: &'a [u32],
}

impl Faces<'_> {
    /// For each half-edge, a corner of a triangle at the same corner of the same face.
    fn triangle_corners(&self) -> Vec<u32> {
        let mut corners = vec![NONE; self.topo.total_corner_slots()];
        self.each_triangle_corner(|corner, half_edge| corners[half_edge as usize] = corner);
        corners
    }

    fn each_triangle_corner(&self, mut visit: impl FnMut(u32, u32)) {
        let mut rim = Vec::with_capacity(8);
        let mut face = NONE;
        for (corner, &v) in self.tri_indices.iter().enumerate() {
            let of = self.tri_to_face.get(corner / 3).copied().unwrap_or(NONE);
            if of != face {
                face = of;
                self.half_edges(face, &mut rim);
            }
            if let Some(&half_edge) = rim.iter().find(|&&h| self.topo.he_origin[h as usize] == v) {
                visit(corner as u32, half_edge);
            }
        }
    }

    /// The half-edges around a face, in the order of [`HalfEdgeMesh::face_vertices`].
    fn half_edges(&self, face: u32, out: &mut Vec<u32>) {
        out.clear();
        if face as usize >= self.topo.face_alive.len() || !self.topo.face_alive.get(face as usize) {
            return;
        }
        let first = self.topo.face_first_he[face as usize];
        let mut at = first;
        while at != NONE && out.len() <= u16::MAX as usize {
            out.push(at);
            at = self.topo.he_next[at as usize];
            if at == first {
                break;
            }
        }
    }
}

/// Where everything a mesh carries comes from when it takes the place of another.
pub struct Origins {
    vertices: Mix,
    edges: Mix,
    faces: Mix,
    /// By half-edge, from half-edges.
    corners: Mix,
}

/// The vertices of a subdivided mesh that stand for the edges of the mesh before, by edge slot.
fn middles_of_edges(coarse: &HalfEdgeMesh) -> Vec<u32> {
    let mut middles = vec![NONE; coarse.total_edge_slots()];
    let first = (coarse.vert_count + coarse.live_face_count()) as u32;
    for (middle, edge) in (first..).zip(coarse.edge_alive.iter_ones()) {
        middles[edge as usize] = middle;
    }
    middles
}

impl Origins {
    /// From a mesh to its subdivision.
    pub fn finer(coarse: &Faces<'_>, fine: &Faces<'_>) -> Self {
        let (from, to) = (coarse.topo, fine.topo);
        let middles = middles_of_edges(from);
        let mut vertices = Mix::with_capacity(to.vert_count);
        (0..from.vert_count as u32).for_each(|v| vertices.push([v]));
        let mut faces = Mix::with_capacity(to.total_face_slots());
        // The half-edges at both ends of each corner's part of the face, and all of the face (flat CSR).
        let mut quads: Vec<(usize, u32)> = Vec::with_capacity(to.total_face_slots());
        let mut rim_starts: Vec<u32> = Vec::with_capacity(from.live_face_count() + 1);
        rim_starts.push(0);
        let mut rim_hes: Vec<u32> = Vec::with_capacity(from.total_corner_slots());
        let mut scratch_rim: Vec<u32> = Vec::with_capacity(8);
        for face in from.face_alive.iter_ones() {
            coarse.half_edges(face, &mut scratch_rim);
            vertices.push(scratch_rim.iter().map(|&h| from.he_origin[h as usize]));
            if scratch_rim.len() >= 3 {
                let rim_idx = rim_starts.len() - 1;
                for corner in 0..scratch_rim.len() as u32 {
                    faces.push([face]);
                    quads.push((rim_idx, corner));
                }
                rim_hes.extend_from_slice(&scratch_rim);
                rim_starts.push(rim_hes.len() as u32);
            }
        }
        let mut edge_from = vec![NONE; to.total_edge_slots()];
        for edge in from.edge_alive.iter_ones() {
            let ends = [from.edge_v0[edge as usize], from.edge_v1[edge as usize]];
            vertices.push(ends);
            for end in ends {
                if let Some(half) = to.find_edge(end, middles[edge as usize]) {
                    edge_from[half as usize] = edge;
                }
            }
        }
        let mut edges = Mix::with_capacity(edge_from.len());
        edge_from.into_iter().for_each(|edge| edges.push([edge]));

        // A quad goes from its corner to the middle of the next edge, the middle of the face and the
        // middle of the edge before.
        let mut slots = vec![(NONE, 0usize); to.total_corner_slots()];
        for face in to.face_alive.iter_ones() {
            fine.half_edges(face, &mut scratch_rim);
            for (at, &half_edge) in scratch_rim.iter().enumerate() {
                slots[half_edge as usize] = (face, at);
            }
        }
        let mut corners = Mix::with_capacity(slots.len());
        for (face, at) in slots {
            let Some(&(rim_idx, corner)) = quads.get(face as usize) else {
                corners.push([]);
                continue;
            };
            let rim = &rim_hes[rim_starts[rim_idx] as usize..rim_starts[rim_idx + 1] as usize];
            let (corner, sides) = (corner as usize, rim.len());
            match at {
                0 => corners.push([rim[corner]]),
                1 => corners.push([rim[corner], rim[(corner + 1) % sides]]),
                2 => corners.push(rim.iter().copied()),
                _ => corners.push([rim[corner], rim[(corner + sides - 1) % sides]]),
            }
        }
        Self { vertices, edges, faces, corners }
    }

    /// From a subdivision back to the mesh it was made of. Going there and back changes nothing.
    pub fn coarser(fine: &Faces<'_>, coarse: &Faces<'_>) -> Self {
        let (from, to) = (fine.topo, coarse.topo);
        let middles = middles_of_edges(to);
        let mut vertices = Mix::with_capacity(to.vert_count);
        (0..to.vert_count as u32).for_each(|v| vertices.push([v]));
        let mut edges = Mix::with_capacity(to.total_edge_slots());
        for edge in 0..to.total_edge_slots() {
            let alive = to.edge_alive.get(edge);
            edges.push(alive.then(|| from.find_edge(to.edge_v0[edge], middles[edge])).flatten());
        }
        let mut faces = Mix::with_capacity(to.total_face_slots());
        let mut corner_from = vec![NONE; to.total_corner_slots()];
        let mut next = 0u32;
        let mut rim: Vec<u32> = Vec::with_capacity(8);
        for face in 0..to.total_face_slots() as u32 {
            coarse.half_edges(face, &mut rim);
            if rim.len() < 3 {
                faces.push([]);
                continue;
            }
            faces.push([next]);
            for &half_edge in &rim {
                corner_from[half_edge as usize] = from.face_first_he.get(next as usize).copied().unwrap_or(NONE);
                next += 1;
            }
        }
        let mut corners = Mix::with_capacity(corner_from.len());
        corner_from.into_iter().for_each(|corner| corners.push([corner]));
        Self { vertices, edges, faces, corners }
    }

    /// Between two meshes that differ only in how they number the same elements. `vertex_from` gives
    /// the old number of each new vertex.
    pub fn renumbered(old: &Faces<'_>, new: &Faces<'_>, vertex_from: &[u32]) -> Self {
        let (from, to) = (old.topo, new.topo);
        let mut vertices = Mix::with_capacity(vertex_from.len());
        vertex_from.iter().for_each(|&v| vertices.push([v]));
        let old_vertex = |v: u32| vertex_from.get(v as usize).copied().unwrap_or(NONE);
        let mut edges = Mix::with_capacity(to.total_edge_slots());
        for edge in 0..to.total_edge_slots() {
            let alive = to.edge_alive.get(edge);
            edges.push(alive.then(|| from.find_edge(old_vertex(to.edge_v0[edge]), old_vertex(to.edge_v1[edge]))).flatten());
        }
        let mut rim: Vec<u32> = Vec::with_capacity(8);
        let mut old_rim: Vec<u32> = Vec::with_capacity(8);
        let mut key: Vec<u32> = Vec::with_capacity(8);
        let mut found: DetHashMap<Vec<u32>, u32> = DetHashMap::with_capacity_and_hasher(from.live_face_count(), Default::default());
        for face in from.face_alive.iter_ones() {
            old.half_edges(face, &mut rim);
            let mut k: Vec<u32> = rim.iter().map(|&h| from.he_origin[h as usize]).collect();
            k.sort_unstable();
            found.insert(k, face);
        }
        let mut faces = Mix::with_capacity(to.total_face_slots());
        let mut corner_from = vec![NONE; to.total_corner_slots()];
        for face in 0..to.total_face_slots() as u32 {
            new.half_edges(face, &mut rim);
            key.clear();
            key.extend(rim.iter().map(|&h| old_vertex(to.he_origin[h as usize])));
            key.sort_unstable();
            let face_from = found.get(key.as_slice()).copied();
            faces.push(face_from);
            old_rim.clear();
            if let Some(f) = face_from {
                old.half_edges(f, &mut old_rim);
            }
            for &half_edge in &rim {
                let at = old_vertex(to.he_origin[half_edge as usize]);
                corner_from[half_edge as usize] = old_rim.iter().copied().find(|&h| from.he_origin[h as usize] == at).unwrap_or(NONE);
            }
        }
        let mut corners = Mix::with_capacity(corner_from.len());
        corner_from.into_iter().for_each(|corner| corners.push([corner]));
        Self { vertices, edges, faces, corners }
    }

    /// The triangles of the old mesh, each under the new number of its face and with the new numbers
    /// of its vertices. `None` if a face has none.
    pub fn triangles(&self, old: &Faces<'_>, vertex_from: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
        let mut vertex_to = vec![NONE; vertex_from.len()];
        (0u32..).zip(vertex_from).for_each(|(new, &v)| vertex_to[v as usize] = new);
        let face_slots = old.topo.total_face_slots();
        let mut face_starts = vec![0u32; face_slots + 1];
        for &face in old.tri_to_face {
            let slot = face as usize;
            if slot >= face_slots {
                return None;
            }
            face_starts[slot + 1] += 1;
        }
        for f in 0..face_slots {
            face_starts[f + 1] += face_starts[f];
        }
        let mut cursor = face_starts.clone();
        let mut face_tris = vec![0u32; old.tri_to_face.len()];
        for (triangle, &face) in (0u32..).zip(old.tri_to_face) {
            let dst = &mut cursor[face as usize];
            face_tris[*dst as usize] = triangle;
            *dst += 1;
        }
        let (mut tri_indices, mut tri_to_face) = (Vec::with_capacity(old.tri_indices.len()), Vec::with_capacity(old.tri_to_face.len()));
        for face in 0..self.faces.len() {
            let &(face_from, _) = self.faces.of(face).first()?;
            let s = face_starts[face_from as usize] as usize;
            let e = face_starts[face_from as usize + 1] as usize;
            for &triangle in &face_tris[s..e] {
                let at = triangle as usize * 3;
                tri_indices.extend(old.tri_indices[at..at + 3].iter().map(|&v| vertex_to[v as usize]));
                tri_to_face.push(face as u32);
            }
        }
        (tri_indices.len() == old.tri_indices.len()).then_some((tri_indices, tri_to_face))
    }

    /// Everything `attrs` holds of the old mesh, for the new one. Corner columns are kept by triangle
    /// corner if they were, and by half-edge otherwise.
    pub fn carry(&self, attrs: &AttributeStore, old: &Faces<'_>, new: &Faces<'_>) -> AttributeStore {
        // Custom normals are always by half-edge, of which a mesh of triangles has as many.
        let by_triangle = |name: &str, len: usize| len == old.tri_indices.len() && name != semantic::CUSTOM_NORMAL;
        let of_triangles = std::cell::OnceCell::new();
        let triangle_corners = || of_triangles.get_or_init(|| self.triangle_corners(old, new));
        let bones = self.bones(attrs);
        let mut columns: std::collections::BTreeMap<_, _> = attrs
            .columns
            .iter()
            .map(|((domain, name), column)| {
                let column = match domain {
                    AttrDomain::Vertex => self.vertices.column(column),
                    AttrDomain::Edge => self.edges.column(column),
                    AttrDomain::Face => self.faces.column(column),
                    AttrDomain::Corner if name == semantic::OWN_NORMAL => self.own_normals(column, old, new),
                    AttrDomain::Corner if by_triangle(name, column.len()) => triangle_corners().column(column),
                    AttrDomain::Corner => self.corners.column(column),
                    AttrDomain::Mesh => column.clone(),
                };
                ((*domain, name.clone()), column)
            })
            .collect();
        if let Some((ids, weights)) = bones {
            columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(ids));
            columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(weights));
        }
        AttributeStore {
            columns,
            vert_select: self.vertices.bits(&attrs.vert_select),
            edge_select: self.edges.bits(&attrs.edge_select),
            face_select: self.faces.bits(&attrs.face_select),
            vert_hide: self.vertices.bits(&attrs.vert_hide),
            face_hide: self.faces.bits(&attrs.face_hide),
            edge_seam: self.edges.bits(&attrs.edge_seam),
            edge_sharp: self.edges.bits(&attrs.edge_sharp),
            uv_pinned: self.corners.bits(&attrs.uv_pinned),
            mask_disabled: attrs.mask_disabled,
        }
    }

    /// Triangles that are the same in both meshes keep the normals that they came with. The others get none.
    fn own_normals(&self, column: &AttrColumn, old: &Faces<'_>, new: &Faces<'_>) -> AttrColumn {
        let AttrColumn::U32(codes) = column else { return column.clone() };
        let was = |v: u32| match self.vertices.of(v as usize) {
            [(vertex, _)] => *vertex,
            _ => NONE,
        };
        let from = own_normals::same_triangles(old.tri_indices, |v| v, new.tri_indices, was);
        AttrColumn::U32(from.into_iter().map(|corner| codes.get(corner as usize).copied().unwrap_or(0)).collect())
    }

    /// The mix of [`Self::corners`], by corner of a triangle on both sides.
    fn triangle_corners(&self, old: &Faces<'_>, new: &Faces<'_>) -> Mix {
        let of_half_edge = old.triangle_corners();
        let mut half_edges = vec![NONE; new.tri_indices.len()];
        new.each_triangle_corner(|corner, half_edge| half_edges[corner as usize] = half_edge);
        let mut mix = Mix::with_capacity(half_edges.len());
        for half_edge in half_edges {
            let parts = if half_edge == NONE { &[][..] } else { self.corners.of(half_edge as usize) };
            mix.push(parts.iter().map(|part| of_half_edge[part.0 as usize]));
        }
        mix
    }

    fn bones(&self, attrs: &AttributeStore) -> Option<(Vec<[u16; 4]>, Vec<[f32; 4]>)> {
        let Some(AttrColumn::U16x4(ids)) = attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { return None };
        let weights = attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4)?;
        if self.vertices.only_moves() {
            return None;
        }
        let n = self.vertices.len();
        let mut out_ids: Vec<[u16; 4]> = Vec::with_capacity(n);
        let mut out_weights: Vec<[f32; 4]> = Vec::with_capacity(n);
        let ids_p = out_ids.as_mut_ptr() as usize;
        let weights_p = out_weights.as_mut_ptr() as usize;
        parallel_for(n, 4096, |start, end| {
            let mut scratch: Vec<(u16, f32)> = Vec::with_capacity(16);
            for element in start..end {
                let (oi, ow) = match self.vertices.of(element) {
                    [(place, _)] => (
                        ids.get(*place as usize).copied().unwrap_or_default(),
                        weights.get(*place as usize).copied().unwrap_or_default(),
                    ),
                    parts => mix_bones_into(
                        parts.iter().map(|&(place, share)| {
                            (
                                ids.get(place as usize).copied().unwrap_or_default(),
                                weights.get(place as usize).copied().unwrap_or_default(),
                                share,
                            )
                        }),
                        &mut scratch,
                    ),
                };
                // SAFETY: disjoint ranges within `0..n`.
                unsafe {
                    *(ids_p as *mut [u16; 4]).add(element) = oi;
                    *(weights_p as *mut [f32; 4]).add(element) = ow;
                }
            }
        });
        // SAFETY: `parallel_for` wrote every slot in `0..n`.
        unsafe {
            out_ids.set_len(n);
            out_weights.set_len(n);
        }
        Some((out_ids, out_weights))
    }
}

/// `own`, with what changed from `then` to `now` taken over from `now`. All three belong to the same
/// mesh. A column or a flag set that `own` lacks is that of `now`, and one that `now` lacks is gone.
pub fn with_changes(own: AttributeStore, then: &AttributeStore, now: AttributeStore) -> AttributeStore {
    fn pick(own: &mut AttrColumn, then: &AttrColumn, now: &AttrColumn) -> bool {
        macro_rules! pick {
            ($own:expr, $then:expr, $now:expr) => {{
                if $own.len() != $now.len() || $then.len() != $now.len() {
                    return false;
                }
                for ((own, then), now) in $own.iter_mut().zip($then).zip($now) {
                    if then != now {
                        *own = *now;
                    }
                }
                true
            }};
        }
        match (own, then, now) {
            (AttrColumn::F32(a), AttrColumn::F32(b), AttrColumn::F32(c)) => pick!(a, b, c),
            (AttrColumn::Vec2(a), AttrColumn::Vec2(b), AttrColumn::Vec2(c)) => pick!(a, b, c),
            (AttrColumn::Vec3(a), AttrColumn::Vec3(b), AttrColumn::Vec3(c)) => pick!(a, b, c),
            (AttrColumn::Vec4(a), AttrColumn::Vec4(b), AttrColumn::Vec4(c)) => pick!(a, b, c),
            (AttrColumn::U32(a), AttrColumn::U32(b), AttrColumn::U32(c)) => pick!(a, b, c),
            (AttrColumn::I32(a), AttrColumn::I32(b), AttrColumn::I32(c)) => pick!(a, b, c),
            (AttrColumn::U8(a), AttrColumn::U8(b), AttrColumn::U8(c)) => pick!(a, b, c),
            (AttrColumn::U16x4(a), AttrColumn::U16x4(b), AttrColumn::U16x4(c)) => pick!(a, b, c),
            (AttrColumn::U64(a), AttrColumn::U64(b), AttrColumn::U64(c)) => pick!(a, b, c),
            _ => false,
        }
    }
    fn pick_bits(mut own: BitSet, then: &BitSet, now: BitSet) -> BitSet {
        if own.len() != now.len() || then.len() != now.len() {
            return now;
        }
        for ((o, &t), &n) in own.as_words_mut().iter_mut().zip(then.as_words()).zip(now.as_words()) {
            let diff = t ^ n;
            *o = (*o & !diff) | (n & diff);
        }
        own
    }
    let AttributeStore { columns: mut own_columns, .. } = own;
    let columns = now
        .columns
        .into_iter()
        .map(|(key, now)| {
            let kept = own_columns.remove(&key).and_then(|mut own| pick(&mut own, then.columns.get(&key)?, &now).then_some(own));
            (key, kept.unwrap_or(now))
        })
        .collect();
    AttributeStore {
        columns,
        vert_select: pick_bits(own.vert_select, &then.vert_select, now.vert_select),
        edge_select: pick_bits(own.edge_select, &then.edge_select, now.edge_select),
        face_select: pick_bits(own.face_select, &then.face_select, now.face_select),
        vert_hide: pick_bits(own.vert_hide, &then.vert_hide, now.vert_hide),
        face_hide: pick_bits(own.face_hide, &then.face_hide, now.face_hide),
        edge_seam: pick_bits(own.edge_seam, &then.edge_seam, now.edge_seam),
        edge_sharp: pick_bits(own.edge_sharp, &then.edge_sharp, now.edge_sharp),
        uv_pinned: pick_bits(own.uv_pinned, &then.uv_pinned, now.uv_pinned),
        mask_disabled: now.mask_disabled,
    }
}

/// Gives the last vertices of a mesh what lies between the vertices they were made from, in every
/// column that covers the ones before them. `from` lists up to four vertices for each new one.
#[inline(never)]
pub fn append_vertices(attrs: &mut AttributeStore, count_before: usize, from: &[[u32; 4]]) {
    if from.is_empty() {
        return;
    }
    // Taken out while they grow, so that the mesh is not copied for every step of a brush.
    let bones = if attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4).is_some()
        && attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).is_some()
    {
        let keys = [semantic::SKIN_INDICES4, semantic::SKIN_WEIGHTS4].map(|name| (AttrDomain::Vertex, name.to_string()));
        let mut cols = [attrs.columns.remove(&keys[0]), attrs.columns.remove(&keys[1])];
        if let [Some(AttrColumn::U16x4(ids)), Some(AttrColumn::Vec4(weights))] = &mut cols
            && ids.len() == count_before
            && weights.len() == count_before
        {
            let mut scratch: Vec<(u16, f32)> = Vec::with_capacity(16);
            for parts in from {
                let known = || parts.iter().filter(|&&v| v != NONE);
                let share = 1.0 / known().count().max(1) as f32;
                let mixed = mix_bones_into(known().map(|&v| (ids[v as usize], weights[v as usize], share)), &mut scratch);
                ids.push(mixed.0);
                weights.push(mixed.1);
            }
        }
        Some((keys, cols))
    } else {
        None
    };
    for ((domain, _), column) in &mut attrs.columns {
        if *domain != AttrDomain::Vertex || column.len() != count_before {
            continue;
        }
        macro_rules! between {
            ($values:expr) => {
                for parts in from {
                    let mut sum = [0.0; _];
                    let mut count = 0.0;
                    for &v in parts.iter().filter(|&&v| v != NONE) {
                        sum.iter_mut().zip($values[v as usize]).for_each(|(sum, value)| *sum += value);
                        count += 1.0;
                    }
                    $values.push(sum.map(|sum| sum / f32::max(count, 1.0)));
                }
            };
        }
        macro_rules! first {
            ($values:expr) => {
                for parts in from {
                    let value = $values[parts[0] as usize];
                    $values.push(value);
                }
            };
        }
        match column {
            AttrColumn::F32(values) => {
                for parts in from {
                    let known = || parts.iter().filter(|&&v| v != NONE);
                    let sum: f32 = known().map(|&v| values[v as usize]).sum();
                    values.push(sum / known().count().max(1) as f32);
                }
            }
            AttrColumn::Vec2(values) => between!(values),
            AttrColumn::Vec3(values) => between!(values),
            AttrColumn::Vec4(values) => between!(values),
            AttrColumn::U32(values) => first!(values),
            AttrColumn::I32(values) => first!(values),
            AttrColumn::U8(values) => first!(values),
            AttrColumn::U16x4(values) => first!(values),
            AttrColumn::U64(values) => first!(values),
        }
    }
    for flags in [&mut attrs.vert_select, &mut attrs.vert_hide] {
        flags.resize(count_before, false);
        flags.resize(count_before + from.len(), false);
        if flags.count_ones() > 0 {
            for (new, parts) in (count_before..).zip(from) {
                let set = parts.iter().filter(|&&v| v != NONE).all(|&v| flags.get(v as usize));
                flags.set(new, set);
            }
        }
    }
    if let Some((keys, cols)) = bones {
        for (key, column) in keys.into_iter().zip(cols) {
            if let Some(column) = column {
                attrs.columns.insert(key, column);
            }
        }
    }
}

/// From which face of a mesh each of the faces that replace it was cut.
#[derive(Debug)]
pub struct FaceParents {
    first: u32,
    parents: Vec<u32>,
}

impl FaceParents {
    /// For faces that get numbers from `first` on.
    pub fn from(first: u32) -> Self {
        Self { first, parents: Vec::new() }
    }

    /// Notes that every face up to `next` without a parent so far was cut from `parent`.
    pub fn cut(&mut self, next: u32, parent: u32) {
        let parent = self.origin(parent);
        self.parents.resize((next - self.first) as usize, parent);
    }

    pub fn origin(&self, face: u32) -> u32 {
        face.checked_sub(self.first).and_then(|at| self.parents.get(at as usize).copied()).unwrap_or(face)
    }

    /// Whether two faces belong to the same group, material and so on, so that they may become one.
    #[inline(never)]
    pub fn alike(&self, attrs: &AttributeStore, a: u32, b: u32) -> bool {
        let (a, b) = (self.origin(a) as usize, self.origin(b) as usize);
        a == b
            || attrs.face_hide.get(a) == attrs.face_hide.get(b)
                && attrs.columns.iter().filter(|((domain, _), _)| *domain == AttrDomain::Face).all(|(_, column)| match column {
                    AttrColumn::U32(v) => v.get(a) == v.get(b),
                    AttrColumn::I32(v) => v.get(a) == v.get(b),
                    AttrColumn::U8(v) => v.get(a) == v.get(b),
                    _ => true,
                })
    }

    /// Gives the new faces what their parents have. The face columns must already have room for them.
    #[inline(never)]
    pub fn hand_down(&self, attrs: &mut AttributeStore) {
        let pairs = || (self.first as usize..).zip(self.parents.iter().map(|&parent| parent as usize));
        for ((domain, _), column) in &mut attrs.columns {
            if *domain != AttrDomain::Face {
                continue;
            }
            macro_rules! copy {
                ($values:expr) => {
                    for (new, parent) in pairs() {
                        if new < $values.len() && parent < $values.len() {
                            $values[new] = $values[parent];
                        }
                    }
                };
            }
            match column {
                AttrColumn::F32(v) => copy!(v),
                AttrColumn::Vec2(v) => copy!(v),
                AttrColumn::Vec3(v) => copy!(v),
                AttrColumn::Vec4(v) => copy!(v),
                AttrColumn::U32(v) => copy!(v),
                AttrColumn::I32(v) => copy!(v),
                AttrColumn::U8(v) => copy!(v),
                AttrColumn::U16x4(v) => copy!(v),
                AttrColumn::U64(v) => copy!(v),
            }
        }
        for flags in [&mut attrs.face_select, &mut attrs.face_hide] {
            for (new, parent) in pairs() {
                let set = flags.get(parent);
                flags.set(new, set);
            }
        }
    }
}
