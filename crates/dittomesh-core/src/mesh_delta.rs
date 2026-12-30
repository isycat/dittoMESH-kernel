//! What a stroke changed in a mesh, kept for undo in place of a copy of the whole mesh.
//!
//! A dynamic topology stroke changes a small part of a large mesh. When it ends, the copy taken at
//! its start is compared with the mesh, array by array in small blocks, and only the blocks that
//! differ are kept: a [`MeshDelta`]. The copy is then brought up to date with the mesh and kept as
//! a [`DyntopoShadow`], the starting state of the next stroke, which so copies nothing.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore};
use crate::bitset::BitSet;
use crate::dirty::DirtyTracker;
use crate::geometry::{Aabb, GeometryStore};
use crate::pool::parallel_for;
use crate::topology::HalfEdgeMesh;

/// Bytes compared as one. Small, because the triangles a stroke changes lie scattered in their array.
const BLOCK: usize = 256;

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: the elements are plain numbers without padding, and a byte has no alignment.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn bytes_of_mut<T: Copy>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: as in `bytes_of`, and every bit pattern is a valid number.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), std::mem::size_of_val(values)) }
}

/// The runs of whole blocks, as `(offset, length)`, in which two arrays of one length differ.
fn differing_runs(a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    debug_assert_eq!(a.len(), b.len());
    let blocks = a.len().div_ceil(BLOCK);
    if blocks < 4096 {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for block in 0..blocks {
            let (start, end) = (block * BLOCK, ((block + 1) * BLOCK).min(a.len()));
            if a[start..end] != b[start..end] {
                match runs.last_mut() {
                    Some((at, len)) if *at + *len == start => *len += end - start,
                    _ => runs.push((start, end - start)),
                }
            }
        }
        return runs;
    }
    let mut differs = vec![0u8; blocks];
    let out = differs.as_mut_ptr() as usize;
    parallel_for(blocks, 4096, |from, to| {
        for block in from..to {
            let (start, end) = (block * BLOCK, ((block + 1) * BLOCK).min(a.len()));
            // SAFETY: each block's mark is written by the one thread that was given the block.
            unsafe { *(out as *mut u8).add(block) = u8::from(a[start..end] != b[start..end]) };
        }
    });
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (block, _) in differs.iter().enumerate().filter(|&(_, &differs)| differs != 0) {
        let (start, end) = (block * BLOCK, ((block + 1) * BLOCK).min(a.len()));
        match runs.last_mut() {
            Some((at, len)) if *at + *len == start => *len += end - start,
            _ => runs.push((start, end - start)),
        }
    }
    runs
}

/// One array in another state: its length there, and its contents there wherever they differ from
/// the array at hand.
#[derive(Debug, Clone, Default)]
struct ArrayDelta {
    /// Elements the array has in the other state.
    len: usize,
    /// Byte ranges as `(offset, length)`, rising and apart, with their contents in `data` in order.
    runs: Vec<(usize, usize)>,
    data: Vec<u8>,
}

impl ArrayDelta {
    /// What turns `now` into `then`.
    fn between<T: Copy>(now: &[T], then: &[T]) -> Self {
        let (now_bytes, then_bytes) = (bytes_of(now), bytes_of(then));
        let shared = now_bytes.len().min(then_bytes.len());
        let mut runs = differing_runs(&now_bytes[..shared], &then_bytes[..shared]);
        if then_bytes.len() > shared {
            match runs.last_mut() {
                Some((at, len)) if *at + *len == shared => *len += then_bytes.len() - shared,
                _ => runs.push((shared, then_bytes.len() - shared)),
            }
        }
        let mut data = Vec::with_capacity(runs.iter().map(|&(_, len)| len).sum());
        for &(at, len) in &runs {
            data.extend_from_slice(&then_bytes[at..at + len]);
        }
        Self { len: then.len(), runs, data }
    }

    /// What will turn an array back into `now` once the elements at `places` (rising) have been
    /// written and its length has become `len`. A place stands for `each` elements in a row.
    fn before_writes<T: Copy>(now: &[T], places: &[u32], each: usize, len: usize) -> Self {
        // A gap this small costs less to keep than a run of its own.
        const GAP: usize = 32;
        let size = std::mem::size_of::<T>();
        let bytes = bytes_of(now);
        let kept = now.len().min(len) * size;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let tail = (kept < bytes.len()).then_some((kept, bytes.len()));
        for (from, to) in places.iter().map(|&p| (p as usize * each * size, (p as usize + 1) * each * size)).filter(|r| r.0 < kept).chain(tail) {
            let to = if from < kept { to.min(kept) } else { to };
            match runs.last_mut() {
                Some((at, len)) if from <= *at + *len + GAP => *len = (*len).max(to - *at),
                _ => runs.push((from, to - from)),
            }
        }
        let mut data = Vec::with_capacity(runs.iter().map(|&(_, len)| len).sum());
        for &(at, len) in &runs {
            data.extend_from_slice(&bytes[at..at + len]);
        }
        Self { len: now.len(), runs, data }
    }

    /// Makes `then` equal to `now`, given that this is what turned `now` into `then`.
    fn sync<T: Copy + Default>(&self, now: &[T], then: &mut Vec<T>) {
        debug_assert_eq!(then.len(), self.len);
        let was = std::mem::size_of_val(then.as_slice());
        then.resize(now.len(), T::default());
        let (now_bytes, then_bytes) = (bytes_of(now), bytes_of_mut(then));
        for &(at, len) in &self.runs {
            let end = (at + len).min(now_bytes.len());
            if at < end {
                then_bytes[at..end].copy_from_slice(&now_bytes[at..end]);
            }
        }
        if now_bytes.len() > was {
            then_bytes[was..].copy_from_slice(&now_bytes[was..]);
        }
    }

    /// Turns `now` into the other state, and this into what turns it back.
    fn swap<T: Copy + Default>(&mut self, now: &mut Vec<T>) {
        let size = std::mem::size_of::<T>();
        let (now_len, then_len) = (now.len() * size, self.len * size);
        let mut back = Self {
            len: now.len(),
            runs: Vec::with_capacity(self.runs.len() + 1),
            data: Vec::with_capacity(self.data.len() + now_len.saturating_sub(then_len)),
        };
        {
            let now_bytes = bytes_of(now);
            for &(at, len) in &self.runs {
                let end = (at + len).min(now_len);
                if at < end {
                    back.runs.push((at, end - at));
                    back.data.extend_from_slice(&now_bytes[at..end]);
                }
            }
            if now_len > then_len {
                // The runs above end at the other state's length or before it.
                back.runs.push((then_len, now_len - then_len));
                back.data.extend_from_slice(&now_bytes[then_len..]);
            }
        }
        now.resize(self.len, T::default());
        let now_bytes = bytes_of_mut(now);
        let mut read = 0;
        for &(at, len) in &self.runs {
            now_bytes[at..at + len].copy_from_slice(&self.data[read..read + len]);
            read += len;
        }
        *self = back;
    }

    fn held_bytes(&self) -> usize {
        self.data.len() + self.runs.len() * std::mem::size_of::<(usize, usize)>()
    }
}

/// Runs `$body` with the vectors inside two columns of one kind, or gives `None` for two kinds.
macro_rules! columns_of_one_kind {
    ($a:expr, $b:expr, |$x:ident, $y:ident| $body:expr) => {
        match ($a, $b) {
            (AttrColumn::F32($x), AttrColumn::F32($y)) => Some($body),
            (AttrColumn::Vec2($x), AttrColumn::Vec2($y)) => Some($body),
            (AttrColumn::Vec3($x), AttrColumn::Vec3($y)) => Some($body),
            (AttrColumn::Vec4($x), AttrColumn::Vec4($y)) => Some($body),
            (AttrColumn::U32($x), AttrColumn::U32($y)) => Some($body),
            (AttrColumn::I32($x), AttrColumn::I32($y)) => Some($body),
            (AttrColumn::U8($x), AttrColumn::U8($y)) => Some($body),
            (AttrColumn::U16x4($x), AttrColumn::U16x4($y)) => Some($body),
            (AttrColumn::U64($x), AttrColumn::U64($y)) => Some($body),
            _ => None,
        }
    };
}

/// Runs `$body` with the vector inside a column.
macro_rules! column_vector {
    ($column:expr, |$x:ident| $body:expr) => {
        match $column {
            AttrColumn::F32($x) => $body,
            AttrColumn::Vec2($x) => $body,
            AttrColumn::Vec3($x) => $body,
            AttrColumn::Vec4($x) => $body,
            AttrColumn::U32($x) => $body,
            AttrColumn::I32($x) => $body,
            AttrColumn::U8($x) => $body,
            AttrColumn::U16x4($x) => $body,
            AttrColumn::U64($x) => $body,
        }
    };
}

/// An attribute column in another state.
#[derive(Debug, Clone)]
enum ColumnDelta {
    /// The column is of the same kind there: where it differs.
    Parts(ArrayDelta),
    /// The column is of another kind there, or one of the two states lacks it: the column there.
    Whole(Option<AttrColumn>),
}

fn same_column(a: &AttrColumn, b: &AttrColumn) -> bool {
    columns_of_one_kind!(a, b, |x, y| bytes_of(x) == bytes_of(y)).unwrap_or(false)
}

/// The flag sets of an attribute store, in a fixed order.
fn flag_sets(attrs: &AttributeStore) -> [&BitSet; 8] {
    [
        &attrs.vert_select,
        &attrs.edge_select,
        &attrs.face_select,
        &attrs.vert_hide,
        &attrs.face_hide,
        &attrs.edge_seam,
        &attrs.edge_sharp,
        &attrs.uv_pinned,
    ]
}

fn flag_sets_mut(attrs: &mut AttributeStore) -> [&mut BitSet; 8] {
    [
        &mut attrs.vert_select,
        &mut attrs.edge_select,
        &mut attrs.face_select,
        &mut attrs.vert_hide,
        &mut attrs.face_hide,
        &mut attrs.edge_seam,
        &mut attrs.edge_sharp,
        &mut attrs.uv_pinned,
    ]
}

/// What turns a mesh into another state of it: the lengths of its arrays there and the parts of
/// them that differ. Applying it gives what turns the mesh back.
#[derive(Debug, Clone)]
pub struct MeshDelta {
    /// Positions and normals by axis, triangle corners, and the face of each triangle.
    arrays: [ArrayDelta; 8],
    aabb: Aabb,
    columns: Vec<((AttrDomain, String), ColumnDelta)>,
    /// The flag sets that differ, whole: a bit per element.
    flags: [Option<BitSet>; 8],
    mask_disabled: bool,
    /// The half-edge topology of the other state, if it has one built.
    topo: Option<HalfEdgeMesh>,
}

impl MeshDelta {
    /// Forgets the columns whose names begin with `prefix`.
    pub(crate) fn drop_columns(&mut self, prefix: &str) {
        self.columns.retain(|((_, name), _)| !name.starts_with(prefix));
    }

    /// What turns the mesh at hand into the state `then`, whose half-edge topology is `then_topo`.
    pub fn between(
        geom: &GeometryStore,
        attrs: &AttributeStore,
        then_geom: &GeometryStore,
        then_attrs: &AttributeStore,
        mut then_topo: Option<HalfEdgeMesh>,
    ) -> Self {
        then_topo.iter_mut().for_each(HalfEdgeMesh::drop_edge_map);
        let arrays = [
            ArrayDelta::between(&geom.px, &then_geom.px),
            ArrayDelta::between(&geom.py, &then_geom.py),
            ArrayDelta::between(&geom.pz, &then_geom.pz),
            ArrayDelta::between(&geom.nx, &then_geom.nx),
            ArrayDelta::between(&geom.ny, &then_geom.ny),
            ArrayDelta::between(&geom.nz, &then_geom.nz),
            ArrayDelta::between(&geom.tri_indices, &then_geom.tri_indices),
            ArrayDelta::between(&geom.tri_to_face, &then_geom.tri_to_face),
        ];
        let mut columns = Vec::new();
        for (key, then) in &then_attrs.columns {
            let delta = match attrs.columns.get(key) {
                Some(now) => columns_of_one_kind!(now, then, |x, y| ColumnDelta::Parts(ArrayDelta::between(x, y)))
                    .unwrap_or_else(|| ColumnDelta::Whole(Some(then.clone()))),
                None => ColumnDelta::Whole(Some(then.clone())),
            };
            columns.push((key.clone(), delta));
        }
        for key in attrs.columns.keys().filter(|key| !then_attrs.columns.contains_key(*key)) {
            columns.push((key.clone(), ColumnDelta::Whole(None)));
        }
        let (now_flags, then_flags) = (flag_sets(attrs), flag_sets(then_attrs));
        let flags = std::array::from_fn(|set| (now_flags[set] != then_flags[set]).then(|| then_flags[set].clone()));
        Self { arrays, aabb: then_geom.aabb, columns, flags, mask_disabled: then_attrs.mask_disabled, topo: then_topo }
    }

    /// What will turn a mesh back into the one at hand once a patch has been written: the vertices
    /// `verts` and the quads in the face slots `slots`, both rising, on a mesh of quads that comes to
    /// have `new_vc` vertices and `new_nq` quads. Flag sets are kept whole until
    /// [`Self::drop_equal_flags`]. Edge and corner columns other than UVs
    /// hold only zeros on such a mesh.
    pub(crate) fn before_patch(
        geom: &GeometryStore,
        attrs: &AttributeStore,
        topo: Option<HalfEdgeMesh>,
        verts: &[u32],
        new_vc: usize,
        slots: &[u32],
        new_nq: usize,
    ) -> Self {
        let vert = |values: &[f32]| ArrayDelta::before_writes(values, verts, 1, new_vc);
        let arrays = [
            vert(&geom.px),
            vert(&geom.py),
            vert(&geom.pz),
            vert(&geom.nx),
            vert(&geom.ny),
            vert(&geom.nz),
            ArrayDelta::before_writes(&geom.tri_indices, slots, 6, new_nq * 6),
            ArrayDelta::before_writes(&geom.tri_to_face, slots, 2, new_nq * 2),
        ];
        let mut columns = Vec::new();
        for (key, column) in &attrs.columns {
            let (places, len): (&[u32], usize) = match key.0 {
                AttrDomain::Vertex => (verts, new_vc),
                AttrDomain::Face => (slots, new_nq),
                AttrDomain::Edge => (&[], new_nq * 2),
                AttrDomain::Corner if key.1 == crate::attr::semantic::UV0 => {
                    columns.push((key.clone(), ColumnDelta::Parts(column_vector!(column, |values| ArrayDelta::before_writes(values, slots, 6, new_nq * 6)))));
                    continue;
                }
                AttrDomain::Corner => (&[], new_nq * 4),
                AttrDomain::Mesh => {
                    columns.push((key.clone(), ColumnDelta::Whole(Some(column.clone()))));
                    continue;
                }
            };
            columns.push((key.clone(), ColumnDelta::Parts(column_vector!(column, |values| ArrayDelta::before_writes(values, places, 1, len)))));
        }
        let auto_smooth = (AttrDomain::Mesh, "auto_smooth_cos".to_string());
        if !attrs.columns.contains_key(&auto_smooth) {
            columns.push((auto_smooth, ColumnDelta::Whole(None)));
        }
        let flags = flag_sets(attrs).map(|set| Some(set.clone()));
        Self { arrays, aabb: geom.aabb, columns, flags, mask_disabled: attrs.mask_disabled, topo }
    }

    /// Lets go of the flag sets that are the same in the mesh at hand.
    pub(crate) fn drop_equal_flags(&mut self, attrs: &AttributeStore) {
        for (kept, now) in self.flags.iter_mut().zip(flag_sets(attrs)) {
            if kept.as_ref() == Some(now) {
                *kept = None;
            }
        }
    }

    /// Makes the state `then` equal to the mesh at hand, given that this is what [`Self::between`]
    /// found between the two. The caches of `then` are left as they are.
    pub fn sync(&self, geom: &GeometryStore, attrs: &AttributeStore, then_geom: &mut GeometryStore, then_attrs: &mut AttributeStore) {
        let [px, py, pz, nx, ny, nz, corners, faces] = &self.arrays;
        px.sync(&geom.px, &mut then_geom.px);
        py.sync(&geom.py, &mut then_geom.py);
        pz.sync(&geom.pz, &mut then_geom.pz);
        nx.sync(&geom.nx, &mut then_geom.nx);
        ny.sync(&geom.ny, &mut then_geom.ny);
        nz.sync(&geom.nz, &mut then_geom.nz);
        corners.sync(&geom.tri_indices, &mut then_geom.tri_indices);
        faces.sync(&geom.tri_to_face, &mut then_geom.tri_to_face);
        then_geom.aabb = geom.aabb;
        for (key, delta) in &self.columns {
            let synced = match (delta, attrs.columns.get(key), then_attrs.columns.get_mut(key)) {
                (ColumnDelta::Parts(parts), Some(now), Some(then)) => {
                    columns_of_one_kind!(now, then, |x, y| parts.sync(x, y)).is_some()
                }
                _ => false,
            };
            if !synced {
                match attrs.columns.get(key) {
                    Some(now) => then_attrs.columns.insert(key.clone(), now.clone()),
                    None => then_attrs.columns.remove(key),
                };
            }
        }
        let now_flags = flag_sets(attrs);
        for (set, then) in flag_sets_mut(then_attrs).into_iter().enumerate() {
            if self.flags[set].is_some() {
                then.clone_from(now_flags[set]);
            }
        }
        then_attrs.mask_disabled = attrs.mask_disabled;
    }

    /// Turns the mesh at hand into the other state, and this into what turns it back. The caches of
    /// the mesh that follow from its arrays are for the caller to renew.
    pub fn swap(&mut self, geom: &mut GeometryStore, topo: &mut Option<HalfEdgeMesh>, attrs: &mut AttributeStore) {
        let [px, py, pz, nx, ny, nz, corners, faces] = &mut self.arrays;
        px.swap(&mut geom.px);
        py.swap(&mut geom.py);
        pz.swap(&mut geom.pz);
        nx.swap(&mut geom.nx);
        ny.swap(&mut geom.ny);
        nz.swap(&mut geom.nz);
        corners.swap(&mut geom.tri_indices);
        faces.swap(&mut geom.tri_to_face);
        std::mem::swap(&mut geom.aabb, &mut self.aabb);
        geom.invalidate_adjacency();
        for (key, delta) in &mut self.columns {
            match delta {
                ColumnDelta::Parts(parts) => match attrs.columns.get_mut(key) {
                    Some(now) => column_vector!(now, |values| parts.swap(values)),
                    None => debug_assert!(false, "a delta is applied to the state it was taken from"),
                },
                ColumnDelta::Whole(then) => {
                    let now = match then.take() {
                        Some(then) => attrs.columns.insert(key.clone(), then),
                        None => attrs.columns.remove(key),
                    };
                    *then = now;
                }
            }
        }
        for (set, now) in flag_sets_mut(attrs).into_iter().enumerate() {
            if let Some(then) = &mut self.flags[set] {
                std::mem::swap(now, then);
            }
        }
        std::mem::swap(&mut attrs.mask_disabled, &mut self.mask_disabled);
        std::mem::swap(topo, &mut self.topo);
        self.topo.iter_mut().for_each(HalfEdgeMesh::drop_edge_map);
        topo.iter_mut().for_each(HalfEdgeMesh::ensure_edge_map);
    }

    /// The bytes this holds.
    pub fn held_bytes(&self) -> usize {
        let columns: usize = self
            .columns
            .iter()
            .map(|(_, delta)| match delta {
                ColumnDelta::Parts(parts) => parts.held_bytes(),
                ColumnDelta::Whole(column) => column.as_ref().map_or(0, AttrColumn::held_bytes),
            })
            .sum();
        let flags: usize = self.flags.iter().flatten().map(|set| set.len() / 8).sum();
        self.arrays.iter().map(ArrayDelta::held_bytes).sum::<usize>()
            + columns
            + flags
            + self.topo.as_ref().map_or(0, HalfEdgeMesh::held_bytes)
    }
}

/// Whether two states of a mesh are the same bit for bit: positions, normals, triangles, attribute
/// columns and flag sets. Caches are not compared.
pub fn same_mesh_state(a_geom: &GeometryStore, a_attrs: &AttributeStore, b_geom: &GeometryStore, b_attrs: &AttributeStore) -> bool {
    let floats = |a: &[f32], b: &[f32]| bytes_of(a) == bytes_of(b);
    floats(&a_geom.px, &b_geom.px)
        && floats(&a_geom.py, &b_geom.py)
        && floats(&a_geom.pz, &b_geom.pz)
        && floats(&a_geom.nx, &b_geom.nx)
        && floats(&a_geom.ny, &b_geom.ny)
        && floats(&a_geom.nz, &b_geom.nz)
        && a_geom.tri_indices == b_geom.tri_indices
        && a_geom.tri_to_face == b_geom.tri_to_face
        && a_attrs.columns.len() == b_attrs.columns.len()
        && a_attrs.columns.iter().all(|(key, a)| b_attrs.columns.get(key).is_some_and(|b| same_column(a, b)))
        && flag_sets(a_attrs) == flag_sets(b_attrs)
        && a_attrs.mask_disabled == b_attrs.mask_disabled
}

/// Whether a column holds nothing but zeros, as one that an operation made and did not use.
fn is_blank(column: &AttrColumn) -> bool {
    columns_of_one_kind!(column, column, |x, _y| bytes_of(x).iter().all(|&byte| byte == 0)).unwrap_or(false)
}

/// Whether two states of a mesh differ in nothing but the selection. Normals worked out again may
/// differ by rounding, and tables that hold only zeros count as absent.
pub fn looks_the_same(
    a_geom: &GeometryStore,
    a_topo: &Option<HalfEdgeMesh>,
    a_attrs: &AttributeStore,
    b_geom: &GeometryStore,
    b_topo: &Option<HalfEdgeMesh>,
    b_attrs: &AttributeStore,
) -> bool {
    const ROUNDING: f32 = 1e-3;
    let floats = |a: &[f32], b: &[f32]| bytes_of(a) == bytes_of(b);
    let close = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < ROUNDING);
    let edges = |topo: &Option<HalfEdgeMesh>| topo.as_ref().map(|topo| topo.edge_alive.count_ones());
    let same_edges = match (edges(a_topo), edges(b_topo)) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    };
    floats(&a_geom.px, &b_geom.px)
        && floats(&a_geom.py, &b_geom.py)
        && floats(&a_geom.pz, &b_geom.pz)
        && a_geom.tri_indices == b_geom.tri_indices
        && a_geom.tri_to_face == b_geom.tri_to_face
        && close(&a_geom.nx, &b_geom.nx)
        && close(&a_geom.ny, &b_geom.ny)
        && close(&a_geom.nz, &b_geom.nz)
        && same_edges
        && same_attributes(a_attrs, b_attrs)
}

fn same_bitset_ones(a: &BitSet, b: &BitSet) -> bool {
    fn trim(w: &[u64]) -> &[u64] {
        let mut end = w.len();
        while end > 0 && w[end - 1] == 0 {
            end -= 1;
        }
        &w[..end]
    }
    trim(a.as_words()) == trim(b.as_words())
}

/// Whether two states of a mesh have the same attributes, such as colors and masks, whatever is
/// selected. Tables that hold only zeros count as absent.
pub fn same_attributes(a: &AttributeStore, b: &AttributeStore) -> bool {
    const SELECTIONS: usize = 3;
    let columns_of = |here: &AttributeStore, there: &AttributeStore| {
        here.columns.iter().all(|(key, column)| match there.columns.get(key) {
            Some(other) => same_column(column, other) || (is_blank(column) && is_blank(other)),
            None => is_blank(column),
        })
    };
    columns_of(a, b)
        && columns_of(b, a)
        && flag_sets(a).iter().zip(flag_sets(b)).skip(SELECTIONS).all(|(a, b)| same_bitset_ones(a, b))
        && a.mask_disabled == b.mask_disabled
}

/// Strokes that leave the topology alone before the copy is given up: it costs the memory of a
/// second mesh and a comparison at the end of every stroke. Many, because with dynamic topology
/// switched on most strokes over a part that is already fine enough change no triangle.
const IDLE_STROKES_KEPT: u32 = 64;

/// A copy of the mesh as it was when the last stroke ended, which the next dynamic topology stroke
/// takes as its starting state for undo without copying anything.
#[derive(Debug)]
pub struct DyntopoShadow {
    pub geom: GeometryStore,
    pub attrs: AttributeStore,
    /// The mesh's change counters when the copy was last made equal to it.
    generations: [u64; 3],
    /// Strokes since a dynamic topology stroke last used the copy.
    idle_strokes: u32,
}

fn generations_of(dirty: &DirtyTracker) -> [u64; 3] {
    [dirty.geometry_generation, dirty.topology_generation, dirty.attribute_generation]
}

impl DyntopoShadow {
    /// Takes a copy that was just made equal to the mesh.
    pub fn new(geom: GeometryStore, attrs: AttributeStore, dirty: &DirtyTracker) -> Self {
        Self { geom, attrs, generations: generations_of(dirty), idle_strokes: 0 }
    }

    /// Whether nothing has changed the mesh since the copy was made equal to it.
    pub fn matches(&self, geom: &GeometryStore, dirty: &DirtyTracker) -> bool {
        self.generations == generations_of(dirty)
            && self.geom.vertex_count() == geom.vertex_count()
            && self.geom.tri_indices.len() == geom.tri_indices.len()
    }

    /// Makes the copy equal to the mesh again after a stroke that left the topology alone. Says
    /// whether the copy is worth keeping.
    pub fn refresh(&mut self, geom: &GeometryStore, attrs: &AttributeStore, dirty: &DirtyTracker) -> bool {
        self.idle_strokes += 1;
        if self.idle_strokes > IDLE_STROKES_KEPT {
            return false;
        }
        if !self.matches(geom, dirty) {
            MeshDelta::between(geom, attrs, &self.geom, &self.attrs, None).sync(geom, attrs, &mut self.geom, &mut self.attrs);
            self.generations = generations_of(dirty);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator of repeatable numbers.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    #[test]
    fn an_array_delta_turns_one_array_into_the_other_and_back() {
        let mut numbers = Numbers(7);
        for case in 0..200 {
            let now_len = (numbers.next() % 3000) as usize;
            let then_len = match case % 4 {
                0 => now_len,
                1 => 0,
                _ => (numbers.next() % 3000) as usize,
            };
            let now: Vec<[f32; 3]> = (0..now_len).map(|i| [i as f32, 1.0, 2.0]).collect();
            // The other state shares most of the array and differs in a few places.
            let mut then: Vec<[f32; 3]> = (0..then_len).map(|i| [i as f32, 1.0, 2.0]).collect();
            for _ in 0..numbers.next() % 6 {
                if !then.is_empty() {
                    let at = numbers.next() as usize % then.len();
                    then[at][1] = numbers.next() as f32;
                }
            }

            let mut delta = ArrayDelta::between(&now, &then);
            let mut copy = then.clone();
            delta.sync(&now, &mut copy);
            assert_eq!(copy, now, "case {case}: the other state is made equal to the array at hand");

            let mut work = now.clone();
            delta.swap(&mut work);
            assert_eq!(work, then, "case {case}: the delta gives the other state");
            delta.swap(&mut work);
            assert_eq!(work, now, "case {case}: and what it turned into gives the first one back");
            delta.swap(&mut work);
            assert_eq!(work, then, "case {case}: any number of times");
        }
    }

    use crate::remesh::{DyntopoRefine, with_test_refine};
    use crate::{BrushKind, BrushParams, FalloffCurve, Mesh, MeshMode};

    /// A sphere in sculpt mode with UV seams, vertex colours and a mask, so that every kind of
    /// array a dynamic topology step handles is there.
    fn sphere_with_attributes() -> Mesh {
        use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
        let mut mesh = crate::primitives::make_icosphere(1.0, 5);
        mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
        let vertices = mesh.geom.vertex_count();
        if let AttrColumn::Vec4(colors) = mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vertices) {
            for (v, color) in colors.iter_mut().enumerate() {
                *color = [0.25 + 0.5 * mesh.geom.px[v].abs(), 0.5, 0.75, 1.0];
            }
        }
        for (v, mask) in mesh.attrs.ensure_sculpt_mask(vertices).iter_mut().enumerate() {
            *mask = if mesh.geom.py[v] < -0.8 { 1.0 } else { 0.0 };
        }
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        mesh
    }

    fn state(mesh: &Mesh) -> (GeometryStore, AttributeStore) {
        (mesh.geom.clone(), mesh.attrs.clone())
    }

    /// The packed render vertices must follow an undo or redo: packing what the mesh marks as
    /// changed must give what packing everything gives.
    fn assert_packed_vertices_follow(mesh: &mut Mesh, what: &str) {
        mesh.sync_moonshine_render_buffer();
        let mut all = mesh.clone();
        all.geom.moonshine_vertices.clear();
        all.sync_moonshine_render_buffer();
        assert!(mesh.geom.moonshine_vertices == all.geom.moonshine_vertices, "{what}: the packed vertices are stale");
    }

    fn assert_state(mesh: &Mesh, (geom, attrs): &(GeometryStore, AttributeStore), what: &str) {
        assert!(same_mesh_state(&mesh.geom, &mesh.attrs, geom, attrs), "{what}: {}", first_difference(mesh, geom, attrs));
    }

    /// The first part in which a mesh differs from a state, for a failed comparison.
    fn first_difference(mesh: &Mesh, geom: &GeometryStore, attrs: &AttributeStore) -> String {
        let floats = |a: &[f32], b: &[f32]| bytes_of(a) != bytes_of(b);
        let arrays = [
            ("x", floats(&mesh.geom.px, &geom.px)),
            ("y", floats(&mesh.geom.py, &geom.py)),
            ("z", floats(&mesh.geom.pz, &geom.pz)),
            ("normal x", floats(&mesh.geom.nx, &geom.nx)),
            ("normal y", floats(&mesh.geom.ny, &geom.ny)),
            ("normal z", floats(&mesh.geom.nz, &geom.nz)),
            ("triangle corners", mesh.geom.tri_indices != geom.tri_indices),
            ("faces of triangles", mesh.geom.tri_to_face != geom.tri_to_face),
        ];
        if let Some((name, _)) = arrays.iter().find(|(_, differs)| *differs) {
            return format!("{name} differ ({} and {} vertices)", mesh.geom.vertex_count(), geom.vertex_count());
        }
        for (key, column) in &mesh.attrs.columns {
            match attrs.columns.get(key) {
                Some(other) if same_column(column, other) => {}
                Some(other) => return format!("column {key:?} differs ({} and {} entries)", column.len(), other.len()),
                None => return format!("column {key:?} is missing in the state"),
            }
        }
        if let Some(key) = attrs.columns.keys().find(|key| !mesh.attrs.columns.contains_key(*key)) {
            return format!("column {key:?} is missing in the mesh");
        }
        let names = ["vert_select", "edge_select", "face_select", "vert_hide", "face_hide", "edge_seam", "edge_sharp", "uv_pinned"];
        let (a, b) = (flag_sets(&mesh.attrs), flag_sets(attrs));
        match (0..8).find(|&set| a[set] != b[set]) {
            Some(set) => format!("flag set {} differs ({} and {} bits)", names[set], a[set].len(), b[set].len()),
            None => "mask_disabled differs".to_string(),
        }
    }

    /// One stroke of `steps` steps starting at `turn` radians around the sphere. Each step refines
    /// to `detail` under the brush and then draws, as the app does. With `late`, the first two
    /// steps only draw, so that the topology first changes after vertices have moved.
    fn stroke(mesh: &mut Mesh, turn: f32, steps: usize, detail: Option<f32>, late: bool) {
        let brush = BrushParams { kind: BrushKind::Draw, radius: 0.2, strength: 0.3, falloff: FalloffCurve::Smooth, ..Default::default() };
        for step in 0..steps {
            let angle = turn + step as f32 * 0.05;
            let normal = [angle.sin(), 0.0, angle.cos()];
            let center = mesh.raycast([normal[0] * 4.0, 0.013, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0).map_or(normal, |h| h.position);
            if step == 0 {
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            }
            if let Some(detail) = detail.filter(|_| !late || step >= 2) {
                mesh.dyntopo_refine_in_sphere(center, 0.2, detail);
            }
            mesh.sculpt_dab(center, normal, brush);
        }
        mesh.end_sculpt_stroke();
    }

    #[test]
    fn dyntopo_strokes_are_undone_and_redone_exactly_from_what_they_changed() {
        with_test_refine(DyntopoRefine::Focused, || {
            let mut mesh = sphere_with_attributes();
            let mut states = vec![state(&mesh)];
            let entries_at_start = mesh.undo.undo_len();
            // Refining, a stroke that only moves vertices, refining after vertices moved, and
            // coarsening what the first stroke refined.
            let strokes: [(f32, Option<f32>, bool); 5] =
                [(0.0, Some(0.02), false), (0.1, None, false), (0.4, Some(0.02), true), (0.0, Some(0.2), false), (2.0, Some(0.02), false)];
            for (n, &(turn, detail, late)) in strokes.iter().enumerate() {
                let entries = mesh.undo.undo_len();
                let (vertices, triangles) = (mesh.geom.vertex_count(), mesh.geom.tri_count());
                stroke(&mut mesh, turn, 6, detail, late);
                assert_eq!(mesh.undo.undo_len(), entries + 1, "stroke {n}: one entry to undo");
                if detail.is_some() {
                    assert!(
                        (mesh.geom.vertex_count(), mesh.geom.tri_count()) != (vertices, triangles),
                        "stroke {n}: the test needs the topology changed"
                    );
                    assert!(mesh.undo.last_is_delta(), "stroke {n}: kept as what it changed");
                    assert!(mesh.dyntopo_shadow.is_some(), "stroke {n}: the copy is kept for the next stroke");
                }
                states.push(state(&mesh));
            }
            let whole = mesh.geom.clone_for_undo().held_bytes() + mesh.attrs.held_bytes();
            assert!(
                mesh.undo.held_bytes() < whole,
                "five strokes hold {} bytes to undo, one copy of the mesh is {whole}",
                mesh.undo.held_bytes()
            );

            // A stroke that only moves vertices is undone by putting them back and working out the
            // normals around them again, which rounds differently: from there on, positions and
            // triangles are compared.
            let mut exact = true;
            let check = |exact: bool, mesh: &Mesh, expected: &(GeometryStore, AttributeStore), what: String| {
                if exact {
                    assert_state(mesh, expected, &what);
                } else {
                    let (geom, _) = expected;
                    let same = mesh.geom.px == geom.px && mesh.geom.py == geom.py && mesh.geom.pz == geom.pz && mesh.geom.tri_indices == geom.tri_indices;
                    assert!(same, "{what}, in positions and triangles");
                }
            };
            for n in (0..strokes.len()).rev() {
                assert!(mesh.undo());
                exact &= strokes[n].1.is_some();
                check(exact, &mesh, &states[n], format!("undoing stroke {n} gives the mesh as it was before it"));
                assert_packed_vertices_follow(&mut mesh, &format!("undoing stroke {n}"));
            }
            assert_eq!(mesh.undo.undo_len(), entries_at_start);
            for n in 0..strokes.len() {
                assert!(mesh.redo());
                check(exact, &mesh, &states[n + 1], format!("redoing stroke {n} gives the mesh as it was after it"));
                assert_packed_vertices_follow(&mut mesh, &format!("redoing stroke {n}"));
            }
            // Sculpting goes on from a redone state, and from an undone one.
            assert!(mesh.undo());
            mesh.set_mode(MeshMode::Sculpt);
            let before = state(&mesh);
            stroke(&mut mesh, 1.0, 4, Some(0.02), false);
            assert!(mesh.undo.last_is_delta());
            assert!(mesh.undo());
            assert_state(&mesh, &before, "a stroke after an undo is undone exactly");
        });
    }

    /// What the mesh is, whatever numbers its vertices carry: every triangle as the positions and
    /// mask values of its corners, in a fixed order.
    fn shape(mesh: &mut Mesh) -> Vec<[[u32; 4]; 3]> {
        let mask = mesh.attrs.ensure_sculpt_mask(mesh.geom.vertex_count()).to_vec();
        let corner = |v: u32| {
            let v = v as usize;
            [mesh.geom.px[v].to_bits(), mesh.geom.py[v].to_bits(), mesh.geom.pz[v].to_bits(), mask[v].to_bits()]
        };
        let mut triangles: Vec<[[u32; 4]; 3]> = mesh
            .geom
            .tri_indices
            .chunks_exact(3)
            .map(|t| {
                let mut corners = [corner(t[0]), corner(t[1]), corner(t[2])];
                let first = (0..3).min_by_key(|&k| corners[k]).unwrap_or(0);
                corners.rotate_left(first);
                corners
            })
            .collect();
        triangles.sort_unstable();
        triangles
    }

    /// Building the spatial index again renumbers the vertices, and the app's first call of a
    /// stroke builds it after an undo or redo that changed the topology. What is left to undo and
    /// to redo must still give the meshes it gave: it names vertices by the numbers they had.
    #[test]
    fn undo_and_redo_survive_the_renumbering_of_a_rebuilt_index() {
        // With `sorted_anyway`, the index is also dropped and sorted again where the history gave
        // back a mesh that needs no sorting, as anything else that changes the mesh would have it.
        for (refine, sorted_anyway) in [(DyntopoRefine::Focused, false), (DyntopoRefine::Focused, true), (DyntopoRefine::Thorough, false)] {
            with_test_refine(refine, || {
                let mut mesh = sphere_with_attributes();
                let strokes: [(f32, Option<f32>); 5] = [(0.0, Some(0.02)), (0.1, None), (0.4, Some(0.02)), (0.5, None), (0.9, Some(0.02))];
                let mut shapes = vec![shape(&mut mesh)];
                for &(turn, detail) in &strokes {
                    stroke(&mut mesh, turn, 6, detail, false);
                    shapes.push(shape(&mut mesh));
                }
                // What the app does when a stroke starts, here one that touches nothing.
                let renumbered = std::cell::Cell::new(0usize);
                let start_a_stroke = |mesh: &mut Mesh, what: &str| {
                    let (history, x) = ((mesh.undo.undo_len(), mesh.undo.redo_len()), mesh.geom.px.clone());
                    let before = shape(mesh);
                    if sorted_anyway {
                        mesh.pbvh.invalidate();
                        mesh.numbers_indexed = None;
                    }
                    mesh.set_mode(MeshMode::Sculpt);
                    mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
                    mesh.end_sculpt_stroke();
                    assert_eq!((mesh.undo.undo_len(), mesh.undo.redo_len()), history, "{what}: the history keeps its steps");
                    assert!(shape(mesh) == before, "{what}: starting a stroke leaves the mesh as it is");
                    renumbered.set(renumbered.get() + usize::from(mesh.geom.px != x));
                    assert_packed_vertices_follow(mesh, what);
                };
                for round in 0..2 {
                    for n in (0..strokes.len()).rev() {
                        let what = format!("{refine:?}, sorted anyway: {sorted_anyway}, round {round}, undoing stroke {n}");
                        assert!(mesh.undo(), "{what}");
                        assert!(shape(&mut mesh) == shapes[n], "{what} gives the mesh as it was before it");
                        start_a_stroke(&mut mesh, &what);
                    }
                    for n in 0..strokes.len() {
                        let what = format!("{refine:?}, sorted anyway: {sorted_anyway}, round {round}, redoing stroke {n}");
                        assert!(mesh.redo(), "{what}");
                        assert!(shape(&mut mesh) == shapes[n + 1], "{what} gives the mesh as it was after it");
                        start_a_stroke(&mut mesh, &what);
                    }
                }
                if sorted_anyway || refine == DyntopoRefine::Thorough {
                    assert!(renumbered.get() > 0, "the test needs the vertices renumbered between steps of the history");
                }
                // Sculpting goes on from there, and is undone.
                assert!(mesh.undo());
                start_a_stroke(&mut mesh, "before a new stroke");
                stroke(&mut mesh, 1.3, 4, Some(0.02), false);
                assert_eq!(mesh.undo.redo_len(), 0);
                assert!(mesh.undo());
                assert!(shape(&mut mesh) == shapes[strokes.len() - 1], "a stroke after that is undone to the mesh it found");
                assert!(mesh.undo());
                assert!(shape(&mut mesh) == shapes[strokes.len() - 2], "and so is the one before it");
            });
        }
    }

    #[test]
    fn the_second_dyntopo_stroke_starts_from_the_kept_copy() {
        with_test_refine(DyntopoRefine::Focused, || {
            let mut mesh = sphere_with_attributes();
            stroke(&mut mesh, 0.0, 4, Some(0.02), false);
            assert!(mesh.dyntopo_shadow.is_some());
            assert!(mesh.pbvh.valid, "the test needs the spatial index patched in place");
            // What the app does between two strokes changes nothing in the mesh.
            mesh.sync_moonshine_render_buffer();
            mesh.clear_gpu_dirty_ranges();
            let _ = mesh.raycast([0.0, 0.0, 4.0], [0.0, 0.0, -1.0], 10.0);
            mesh.set_mode(MeshMode::Sculpt);
            let before = state(&mesh);

            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.3, 0.0, 0.95]);
            assert!(mesh.stroke.shadow_matches, "nothing changed the mesh since the last stroke");
            mesh.dyntopo_refine_in_sphere([0.3, 0.0, 0.95], 0.2, 0.02);
            assert!(mesh.dyntopo_shadow.is_none(), "the copy went onto the undo stack as it was");
            mesh.end_sculpt_stroke();
            assert!(mesh.undo.last_is_delta());
            assert!(mesh.undo());
            assert_state(&mesh, &before, "undo gives the mesh as the stroke found it");

            // A stroke that only moves vertices keeps the copy equal to the mesh.
            assert!(mesh.redo());
            mesh.set_mode(MeshMode::Sculpt);
            stroke(&mut mesh, 0.6, 3, Some(0.02), false);
            stroke(&mut mesh, 0.7, 3, None, false);
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
            assert!(mesh.stroke.shadow_matches, "the copy follows strokes that leave the topology alone");
            mesh.end_sculpt_stroke();
        });
    }

    #[test]
    fn the_thorough_refine_keeps_whole_snapshots() {
        with_test_refine(DyntopoRefine::Thorough, || {
            let mut mesh = sphere_with_attributes();
            let before = state(&mesh);
            let vertices = mesh.geom.vertex_count();
            mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
            mesh.dyntopo_refine_in_sphere([0.0, 0.0, 1.0], 0.2, 0.02);
            mesh.end_sculpt_stroke();
            assert!(mesh.geom.vertex_count() > vertices, "the test needs the topology changed");
            assert!(!mesh.undo.last_is_delta());
            assert!(mesh.dyntopo_shadow.is_none());
            assert!(mesh.undo());
            assert_state(&mesh, &before, "undo gives the mesh as it was");
        });
    }

    #[test]
    fn a_delta_of_few_changes_holds_few_bytes() {
        let now = vec![1.0f32; 1 << 20];
        let mut then = now.clone();
        then[12_345] = 2.0;
        then[900_000] = 3.0;
        let delta = ArrayDelta::between(&now, &then);
        assert_eq!(delta.runs.len(), 2);
        assert!(delta.held_bytes() <= 2 * BLOCK + 64, "{} bytes for two changed numbers", delta.held_bytes());
    }
}
