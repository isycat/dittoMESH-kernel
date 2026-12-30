//! Cache-optimal Structure-of-Arrays (SoA) vertex geometry, CSR 1-ring adjacency, and zero-copy GPU render cache.

use crate::attr::{AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::pool::parallel_for;
use crate::zig_ffi::{
    MoonshineVertex48, ZigAabbResult, dm_zig_accum_tri_normals,
    dm_zig_compute_aabb_range, dm_zig_normalize_normals_range, dm_zig_pack_moonshine_vertices,
    dm_zig_recompute_normals_range_csr,
};

/// Axis-aligned bounding box in 3D space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn from_zig(r: ZigAabbResult) -> Self {
        Self {
            min: [r.min_x, r.min_y, r.min_z],
            max: [r.max_x, r.max_y, r.max_z],
        }
    }

    #[inline]
    pub fn expand_point(&mut self, p: [f32; 3]) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.min[2] = self.min[2].min(p[2]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
        self.max[2] = self.max[2].max(p[2]);
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    #[inline]
    pub fn center(self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    #[inline]
    pub fn extent(self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    #[inline]
    pub fn intersects_sphere(self, center: [f32; 3], radius_sq: f32) -> bool {
        let qx = center[0].clamp(self.min[0], self.max[0]) - center[0];
        let qy = center[1].clamp(self.min[1], self.max[1]) - center[1];
        let qz = center[2].clamp(self.min[2], self.max[2]) - center[2];
        qx * qx + qy * qy + qz * qz <= radius_sq
    }
}

/// Compressed Sparse Row (CSR) 1-ring vertex adjacency + vertex-to-triangle incidence.
/// Built lazily and invalidated only when topology changes.
#[derive(Debug, Clone, Default)]
pub struct VertexAdjacency {
    /// Length = `vert_count + 1`. Neighbors of vertex `v` are `neighbors[offsets[v]..offsets[v+1]]`.
    pub offsets: Vec<u32>,
    pub neighbors: Vec<u32>,
    /// Length = `vert_count + 1`. Incident triangles of vertex `v` are `vert_tris[vert_tri_offsets[v]..vert_tri_offsets[v+1]]`.
    pub vert_tri_offsets: Vec<u32>,
    pub vert_tris: Vec<u32>,
    pub vert_tris_valid: bool,
    /// Connected component ID per vertex (`0..component_count`), built lazily for O(1) topology auto-mask checks.
    pub component_ids: Vec<u32>,
    pub components_valid: bool,
    pub valid: bool,
}

impl VertexAdjacency {
    /// Fast O(T) counting-sort build of vertex -> incident triangles CSR (needed for exact localized normals).
    pub fn rebuild_vert_tris(&mut self, vert_count: usize, tri_indices: &[u32]) {
        let tri_count = tri_indices.len() / 3;
        if tri_count >= Self::ON_ALL_CORES_FROM {
            self.rebuild_vert_tris_on_all_cores(vert_count, tri_indices);
            return;
        }
        self.vert_tri_offsets.clear();
        self.vert_tri_offsets.resize(vert_count + 1, 0);
        for &v in tri_indices {
            let vi = v as usize;
            if vi < vert_count {
                self.vert_tri_offsets[vi + 1] += 1;
            }
        }
        for i in 1..=vert_count {
            self.vert_tri_offsets[i] += self.vert_tri_offsets[i - 1];
        }
        let total = self.vert_tri_offsets[vert_count] as usize;
        self.vert_tris.clear();
        self.vert_tris.reserve(total);
        // SAFETY: `u32` is `Copy`; every slot `0..total` is written once in the loop below.
        unsafe { self.vert_tris.set_len(total) };
        let mut cursor = self.vert_tri_offsets[..vert_count].to_vec();
        for t in 0..tri_count {
            let base = t * 3;
            for k in 0..3 {
                let vi = tri_indices[base + k] as usize;
                if vi < vert_count {
                    let pos = cursor[vi] as usize;
                    self.vert_tris[pos] = t as u32;
                    cursor[vi] += 1;
                }
            }
        }
        self.vert_tris_valid = true;
    }

    /// Triangles from which the table of triangles around vertices is built on all cores.
    const ON_ALL_CORES_FROM: usize = 1 << 17;

    /// The same table as [`Self::rebuild_vert_tris`] builds, built on all cores. Each thread takes a
    /// range of vertices, reads every corner and keeps those of its own vertices: reading in order is
    /// cheap, and the scattered writes of a thread stay within its part of the table.
    fn rebuild_vert_tris_on_all_cores(&mut self, vert_count: usize, tri_indices: &[u32]) {
        let tri_count = tri_indices.len() / 3;
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).clamp(1, 8);
        let per_range = vert_count.div_ceil(threads).max(1);
        self.vert_tri_offsets.clear();
        self.vert_tri_offsets.resize(vert_count + 1, 0);
        let counts = self.vert_tri_offsets.as_mut_ptr() as usize;
        parallel_for(vert_count, per_range, |from, to| {
            // SAFETY: the ranges of vertices don't overlap, and a range writes only the counts of its
            // own vertices, which are kept one place up: `from + 1 ..= to`.
            let counts = unsafe { std::slice::from_raw_parts_mut((counts as *mut u32).add(from + 1), to - from) };
            let len = (to - from) as u32;
            for &v in tri_indices {
                let at = v.wrapping_sub(from as u32);
                if at < len {
                    counts[at as usize] += 1;
                }
            }
        });
        for i in 1..=vert_count {
            self.vert_tri_offsets[i] += self.vert_tri_offsets[i - 1];
        }
        let total = self.vert_tri_offsets[vert_count] as usize;
        self.vert_tris.clear();
        self.vert_tris.reserve(total);
        // SAFETY: `u32` is `Copy`; every slot `0..total` is written once in `parallel_for` below.
        unsafe { self.vert_tris.set_len(total) };
        let offsets: &[u32] = &self.vert_tri_offsets;
        let out = self.vert_tris.as_mut_ptr() as usize;
        parallel_for(vert_count, per_range, |from, to| {
            let (start, end) = (offsets[from] as usize, offsets[to] as usize);
            // SAFETY: the lists of a range of vertices lie together in `start..end`, and no other
            // range writes there.
            let out = unsafe { std::slice::from_raw_parts_mut((out as *mut u32).add(start), end - start) };
            let mut cursor: Vec<u32> = offsets[from..to].iter().map(|&o| o - start as u32).collect();
            let len = (to - from) as u32;
            for (t, corners) in tri_indices[..tri_count * 3].chunks_exact(3).enumerate() {
                for &v in corners {
                    let at = v.wrapping_sub(from as u32);
                    if at < len {
                        let place = &mut cursor[at as usize];
                        out[*place as usize] = t as u32;
                        *place += 1;
                    }
                }
            }
        });
        self.vert_tris_valid = true;
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.vert_tris_valid = false;
        self.components_valid = false;
    }

    pub fn rebuild(&mut self, vert_count: usize, tri_indices: &[u32]) {
        if !self.vert_tris_valid || self.vert_tri_offsets.len() != vert_count + 1 {
            self.rebuild_vert_tris(vert_count, tri_indices);
        }

        if vert_count >= 16_384 {
            self.rebuild_neighbors_parallel(vert_count, tri_indices);
        } else {
            self.rebuild_neighbors_serial(vert_count, tri_indices);
        }
        self.valid = true;
    }

    fn rebuild_neighbors_serial(&mut self, vert_count: usize, tri_indices: &[u32]) {
        // 2. Vertex -> unique 1-ring neighbor vertices CSR (collected via incident triangles, deduped in-place).
        self.offsets.clear();
        self.offsets.reserve(vert_count + 1);
        self.neighbors.clear();
        self.neighbors.reserve(tri_indices.len() * 2);
        let mut scratch: Vec<u32> = Vec::with_capacity(32);

        self.offsets.push(0);
        for v in 0..vert_count {
            scratch.clear();
            let beg = self.vert_tri_offsets[v] as usize;
            let end = self.vert_tri_offsets[v + 1] as usize;
            let vu = v as u32;
            for &tid in &self.vert_tris[beg..end] {
                let base = tid as usize * 3;
                let a = tri_indices[base];
                let b = tri_indices[base + 1];
                let c = tri_indices[base + 2];
                if a != vu { scratch.push(a); }
                if b != vu { scratch.push(b); }
                if c != vu { scratch.push(c); }
            }
            scratch.sort_unstable();
            scratch.dedup();
            self.neighbors.extend_from_slice(&scratch);
            self.offsets.push(self.neighbors.len() as u32);
        }
    }

    fn rebuild_neighbors_parallel(&mut self, vert_count: usize, tri_indices: &[u32]) {
        const CHUNK: usize = 8192;
        let num_chunks = vert_count.div_ceil(CHUNK);
        self.offsets.clear();
        self.offsets.resize(vert_count + 1, 0);
        let mut chunk_bufs: Vec<Vec<u32>> = vec![Vec::new(); num_chunks];

        let vt_offsets: &[u32] = &self.vert_tri_offsets;
        let vt_tris: &[u32] = &self.vert_tris;
        let off_ptr = self.offsets.as_mut_ptr() as usize;
        let bufs_ptr = chunk_bufs.as_mut_ptr() as usize;

        parallel_for(num_chunks, 1, |ci_start, ci_end| {
            let mut scratch: Vec<u32> = Vec::with_capacity(32);
            for ci in ci_start..ci_end {
                let v_start = ci * CHUNK;
                let v_end = (v_start + CHUNK).min(vert_count);
                // SAFETY: each chunk index `ci` is owned exclusively by one iteration.
                let buf = unsafe { &mut *(bufs_ptr as *mut Vec<u32>).add(ci) };
                buf.reserve((v_end - v_start) * 7);
                for v in v_start..v_end {
                    scratch.clear();
                    let beg = vt_offsets[v] as usize;
                    let end = vt_offsets[v + 1] as usize;
                    let vu = v as u32;
                    for &tid in &vt_tris[beg..end] {
                        let base = tid as usize * 3;
                        let a = tri_indices[base];
                        let b = tri_indices[base + 1];
                        let c = tri_indices[base + 2];
                        if a != vu { scratch.push(a); }
                        if b != vu { scratch.push(b); }
                        if c != vu { scratch.push(c); }
                    }
                    scratch.sort_unstable();
                    scratch.dedup();
                    buf.extend_from_slice(&scratch);
                    // SAFETY: `v + 1` lies in `v_start + 1..=v_end`, disjoint across chunks.
                    unsafe { *(off_ptr as *mut u32).add(v + 1) = scratch.len() as u32; }
                }
            }
        });

        for i in 1..=vert_count {
            self.offsets[i] += self.offsets[i - 1];
        }
        let total = self.offsets[vert_count] as usize;
        self.neighbors.clear();
        self.neighbors.reserve(total);
        // SAFETY: `u32` is `Copy`; every chunk span `offsets[v_start]..offsets[v_end]` is written in `parallel_for` below.
        unsafe { self.neighbors.set_len(total) };
        let dst_ptr = self.neighbors.as_mut_ptr() as usize;
        let offsets: &[u32] = &self.offsets;
        let bufs_ref: &[Vec<u32>] = &chunk_bufs;

        parallel_for(num_chunks, 1, |ci_start, ci_end| {
            for ci in ci_start..ci_end {
                let v_start = ci * CHUNK;
                let dst_start = offsets[v_start] as usize;
                let src = &bufs_ref[ci];
                if !src.is_empty() {
                    // SAFETY: chunk destination spans `offsets[v_start]..offsets[v_end]` are disjoint and match `src.len()`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (dst_ptr as *mut u32).add(dst_start), src.len());
                    }
                }
            }
        });
    }

    #[inline]
    pub fn neighbors_of(&self, v: u32) -> &[u32] {
        let vi = v as usize;
        &self.neighbors[self.offsets[vi] as usize..self.offsets[vi + 1] as usize]
    }

    #[inline]
    pub fn tris_of(&self, v: u32) -> &[u32] {
        let vi = v as usize;
        &self.vert_tris[self.vert_tri_offsets[vi] as usize..self.vert_tri_offsets[vi + 1] as usize]
    }
}

/// A copy of `src` made on all cores. Most of the cost of a fresh copy of a large array is page
/// faults, which the threads share.
pub(crate) fn copy_on_all_cores<T: Copy + Send + Sync>(src: &[T]) -> Vec<T> {
    const CHUNK: usize = 1 << 16;
    if src.len() < 4 * CHUNK {
        return src.to_vec();
    }
    let mut out: Vec<T> = Vec::with_capacity(src.len());
    let dst = out.as_mut_ptr() as usize;
    parallel_for(src.len(), CHUNK, |from, to| {
        // SAFETY: the chunks don't overlap, and each lies within `src` and the capacity of `out`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(from), (dst as *mut T).add(from), to - from) };
    });
    // SAFETY: the chunks above cover every element.
    unsafe { out.set_len(src.len()) };
    out
}

/// Dense SoA vertex geometry + triangle indices + cached zero-copy `moonshine` 48-byte render buffer.
#[derive(Debug, Clone, Default)]
pub struct GeometryStore {
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub nx: Vec<f32>,
    pub ny: Vec<f32>,
    pub nz: Vec<f32>,
    /// Flat triangle index buffer (`tri_count * 3`), ready for zero-copy GPU upload.
    pub tri_indices: Vec<u32>,
    /// Maps each triangle back to its source polygon face index (for n-gon picking & CAD provenance).
    pub tri_to_face: Vec<u32>,
    /// Cached 48-byte `moonshine` GPU vertex buffer, synced strictly on dirty ranges.
    pub moonshine_vertices: Vec<MoonshineVertex48>,
    /// Cached CSR 1-ring adjacency & vertex->triangle incidence.
    pub adjacency: VertexAdjacency,
    /// Cached global AABB.
    pub aabb: Aabb,
}

impl GeometryStore {
    pub fn with_capacity(verts: usize, tris: usize) -> Self {
        Self {
            px: Vec::with_capacity(verts),
            py: Vec::with_capacity(verts),
            pz: Vec::with_capacity(verts),
            nx: Vec::with_capacity(verts),
            ny: Vec::with_capacity(verts),
            nz: Vec::with_capacity(verts),
            tri_indices: Vec::with_capacity(tris * 3),
            tri_to_face: Vec::with_capacity(tris),
            moonshine_vertices: Vec::new(),
            adjacency: VertexAdjacency::default(),
            aabb: Aabb::EMPTY,
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.px.len()
    }

    #[inline]
    pub fn tri_count(&self) -> usize {
        self.tri_indices.len() / 3
    }

    #[inline]
    pub fn push_vertex(&mut self, p: [f32; 3]) -> u32 {
        let id = self.px.len() as u32;
        self.px.push(p[0]);
        self.py.push(p[1]);
        self.pz.push(p[2]);
        self.nx.push(0.0);
        self.ny.push(1.0);
        self.nz.push(0.0);
        self.aabb.expand_point(p);
        self.adjacency.invalidate();
        id
    }

    #[inline]
    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32, face_id: u32) {
        self.tri_indices.push(a);
        self.tri_indices.push(b);
        self.tri_indices.push(c);
        self.tri_to_face.push(face_id);
        self.adjacency.invalidate();
    }

    #[inline]
    pub fn vertex_pos(&self, v: u32) -> [f32; 3] {
        let i = v as usize;
        [self.px[i], self.py[i], self.pz[i]]
    }

    #[inline]
    pub fn set_vertex_pos(&mut self, v: u32, p: [f32; 3]) {
        let i = v as usize;
        self.px[i] = p[0];
        self.py[i] = p[1];
        self.pz[i] = p[2];
    }

    #[inline]
    pub fn vertex_normal(&self, v: u32) -> [f32; 3] {
        let i = v as usize;
        [self.nx[i], self.ny[i], self.nz[i]]
    }

    pub fn ensure_vert_tris(&mut self) {
        if !self.adjacency.vert_tris_valid {
            self.adjacency.rebuild_vert_tris(self.vertex_count(), &self.tri_indices);
        }
    }

    pub fn ensure_adjacency(&mut self) {
        if !self.adjacency.valid {
            self.adjacency.rebuild(self.vertex_count(), &self.tri_indices);
        }
    }

    /// Lazily assigns a connected component ID to every vertex in O(V + E) once per topology.
    pub fn ensure_components(&mut self) {
        let vc = self.vertex_count();
        if self.adjacency.components_valid && self.adjacency.component_ids.len() == vc {
            return;
        }
        self.ensure_adjacency();
        self.adjacency.component_ids.clear();
        self.adjacency.component_ids.resize(vc, u32::MAX);
        let mut stack: Vec<u32> = Vec::with_capacity(vc.min(4096));
        let mut next_comp = 0u32;
        for start in 0..vc {
            if self.adjacency.component_ids[start] != u32::MAX {
                continue;
            }
            self.adjacency.component_ids[start] = next_comp;
            stack.push(start as u32);
            while let Some(v) = stack.pop() {
                let beg = self.adjacency.offsets[v as usize] as usize;
                let end = self.adjacency.offsets[v as usize + 1] as usize;
                for i in beg..end {
                    let nb = self.adjacency.neighbors[i] as usize;
                    if nb < vc && self.adjacency.component_ids[nb] == u32::MAX {
                        self.adjacency.component_ids[nb] = next_comp;
                        stack.push(nb as u32);
                    }
                }
            }
            next_comp += 1;
        }
        self.adjacency.components_valid = true;
    }

    pub fn invalidate_adjacency(&mut self) {
        self.adjacency.invalidate();
    }

    /// Releases derived render and adjacency caches so stored snapshots hold only geometry data.
    pub fn drop_derived_caches(&mut self) {
        self.moonshine_vertices = Vec::new();
        self.adjacency = VertexAdjacency::default();
    }

    /// A copy to restore the mesh from: positions, normals and triangles, made on all cores. The
    /// packed render vertices and the adjacency tables are left out. They are caches of twice the
    /// size of the rest, and are filled again from it after a restore.
    pub fn clone_for_undo(&self) -> Self {
        Self {
            px: copy_on_all_cores(&self.px),
            py: copy_on_all_cores(&self.py),
            pz: copy_on_all_cores(&self.pz),
            nx: copy_on_all_cores(&self.nx),
            ny: copy_on_all_cores(&self.ny),
            nz: copy_on_all_cores(&self.nz),
            tri_indices: copy_on_all_cores(&self.tri_indices),
            tri_to_face: copy_on_all_cores(&self.tri_to_face),
            moonshine_vertices: Vec::new(),
            adjacency: VertexAdjacency::default(),
            aabb: self.aabb,
        }
    }

    /// The bytes this store holds, caches included.
    pub fn held_bytes(&self) -> usize {
        let adjacency = &self.adjacency;
        self.vertex_count() * 24
            + (self.tri_indices.len() + self.tri_to_face.len()) * 4
            + self.moonshine_vertices.len() * std::mem::size_of::<MoonshineVertex48>()
            + (adjacency.offsets.len() + adjacency.neighbors.len() + adjacency.vert_tri_offsets.len() + adjacency.vert_tris.len()) * 4
    }

    /// Recomputes global AABB via Zig 8-wide SIMD kernel.
    pub fn recompute_aabb(&mut self) -> Aabb {
        let n = self.vertex_count();
        if n == 0 {
            self.aabb = Aabb::EMPTY;
            return self.aabb;
        }
        let r = unsafe { dm_zig_compute_aabb_range(self.px.as_ptr(), self.py.as_ptr(), self.pz.as_ptr(), n) };
        self.aabb = Aabb::from_zig(r);
        self.aabb
    }

    /// The edges of the faces that the triangles were cut from, each once with its lower vertex first,
    /// and whether only one face uses it. The cuts inside a face are left out.
    pub fn polygon_edges(&self) -> Vec<(u32, u32, bool)> {
        let corners = self.tri_count() * 3;
        let tris = &self.tri_indices[..corners];
        // Sorted by lower vertex in one counting pass, then by the other vertex within each vertex.
        let mut ends = vec![0u32; self.vertex_count() + 1];
        for tri in tris.chunks_exact(3) {
            let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
            ends[v0.min(v1) as usize + 1] += 1;
            ends[v1.min(v2) as usize + 1] += 1;
            ends[v2.min(v0) as usize + 1] += 1;
        }
        for v in 1..ends.len() {
            ends[v] += ends[v - 1];
        }
        let mut uses: Vec<(u32, u32)> = Vec::with_capacity(corners);
        // SAFETY: `(u32, u32)` is `Copy`; every slot `0..corners` is written once below.
        unsafe { uses.set_len(corners) };
        for (t, tri) in tris.chunks_exact(3).enumerate() {
            let face = self.face_of_tri(t);
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                let at = &mut ends[a as usize];
                uses[*at as usize] = (b, face);
                *at += 1;
            }
        }
        let vc = self.vertex_count();
        if vc >= 16_384 {
            const CHUNK: usize = 4096;
            let num_chunks = vc.div_ceil(CHUNK);
            let mut buckets: Vec<Vec<(u32, u32, bool)>> = vec![Vec::new(); num_chunks];
            let uses_ptr = uses.as_mut_ptr() as usize;
            let buckets_ptr = buckets.as_mut_ptr() as usize;
            let ends_ref = &ends[..vc];
            parallel_for(num_chunks, 1, |ci_start, ci_end| {
                for ci in ci_start..ci_end {
                    let v_start = ci * CHUNK;
                    let v_end = (v_start + CHUNK).min(vc);
                    // SAFETY: each chunk `ci` owns its bucket and its disjoint vertex spans in `uses`.
                    let out = unsafe { &mut *(buckets_ptr as *mut Vec<(u32, u32, bool)>).add(ci) };
                    let mut start = if v_start == 0 { 0 } else { ends_ref[v_start - 1] as usize };
                    let chunk_end = ends_ref[v_end - 1] as usize;
                    out.reserve((chunk_end - start) / 2 + 1);
                    for (offset, &end) in ends_ref[v_start..v_end].iter().enumerate() {
                        let a = (v_start + offset) as u32;
                        let end = end as usize;
                        // SAFETY: disjoint ranges in `uses` because `ends_ref` is monotonically non-decreasing.
                        let around = unsafe { std::slice::from_raw_parts_mut((uses_ptr as *mut (u32, u32)).add(start), end - start) };
                        around.sort_unstable();
                        for edge in around.chunk_by(|x, y| x.0 == y.0) {
                            let faces = edge.chunk_by(|x, y| x.1 == y.1).filter(|same_face| same_face.len() == 1).count();
                            if faces > 0 {
                                out.push((a, edge[0].0, faces == 1));
                            }
                        }
                        start = end;
                    }
                }
            });
            let total: usize = buckets.iter().map(Vec::len).sum();
            let mut edges = Vec::with_capacity(total);
            for bucket in buckets {
                edges.extend_from_slice(&bucket);
            }
            return edges;
        }
        let mut edges = Vec::with_capacity(corners / 2 + 1);
        let mut start = 0usize;
        for (a, &end) in ends[..vc].iter().enumerate() {
            let around = &mut uses[start..end as usize];
            around.sort_unstable();
            for edge in around.chunk_by(|x, y| x.0 == y.0) {
                // A face that comes twice was cut along this line.
                let faces = edge.chunk_by(|x, y| x.1 == y.1).filter(|same_face| same_face.len() == 1).count();
                if faces > 0 {
                    edges.push((a as u32, edge[0].0, faces == 1));
                }
            }
            start = end as usize;
        }
        edges
    }

    /// The face a triangle was cut from.
    pub fn face_of_tri(&self, tri: usize) -> u32 {
        self.tri_to_face.get(tri).copied().unwrap_or(tri as u32)
    }

    /// The faces that the triangles were cut from, each once, in the order of their first triangle.
    pub fn polygon_faces(&self) -> Vec<u32> {
        let slots = self.tri_to_face.iter().max().map_or(0, |&f| f as usize + 1).max(self.tri_count());
        let mut seen = vec![false; slots];
        (0..self.tri_count())
            .map(|t| self.face_of_tri(t))
            .filter(|&f| !std::mem::replace(&mut seen[f as usize], true))
            .collect()
    }

    /// Computes area-weighted vertex normals into `nx/ny/nz` for arbitrary positions sharing this mesh's triangles.
    pub(crate) fn recompute_normals_for_positions(
        &self,
        px: &[f32],
        py: &[f32],
        pz: &[f32],
        nx: &mut Vec<f32>,
        ny: &mut Vec<f32>,
        nz: &mut Vec<f32>,
    ) {
        recompute_normals_buffers(px, py, pz, &self.tri_indices, &self.adjacency, nx, ny, nz);
    }

    /// Full mesh area-weighted normal recomputation via 16-core Zig SIMD kernel.
    pub fn recompute_normals_full(&mut self) {
        recompute_normals_buffers(
            &self.px,
            &self.py,
            &self.pz,
            &self.tri_indices,
            &self.adjacency,
            &mut self.nx,
            &mut self.ny,
            &mut self.nz,
        );
    }

    /// O(dirty + perimeter) normal recomputation using precomputed PBVH leaf boundary vertices when available.
    pub fn recompute_normals_for_ranges_with_boundary(
        &mut self,
        ranges: &[DirtyRange],
        precomputed_boundary: Option<&[u32]>,
    ) -> Vec<DirtyRange> {
        let vc = self.vertex_count();
        if ranges.is_empty() || vc == 0 {
            return Vec::new();
        }
        // Always ensure vertex->triangle CSR adjacency so the lock-free exact CSR path is used.
        self.ensure_vert_tris();

        let is_in_ranges = |v: u32| -> bool {
            ranges
                .binary_search_by(|r| {
                    if v < r.start {
                        std::cmp::Ordering::Greater
                    } else if v >= r.end() {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .is_ok()
        };

        let mut boundary_verts: Vec<u32> = Vec::new();
        if let Some(ext) = precomputed_boundary {
            boundary_verts.reserve(ext.len());
            for &u in ext {
                if (u as usize) < vc && !is_in_ranges(u) {
                    boundary_verts.push(u);
                }
            }
        } else {
            for r in ranges {
                let rs = r.start;
                let re = r.end();
                let s = (rs as usize).min(vc);
                let e = (re as usize).min(vc);
                for vi in s..e {
                    let ts = self.adjacency.vert_tri_offsets[vi] as usize;
                    let te = self.adjacency.vert_tri_offsets[vi + 1] as usize;
                    for &t in &self.adjacency.vert_tris[ts..te] {
                        let tb = t as usize * 3;
                        if tb + 2 >= self.tri_indices.len() {
                            continue;
                        }
                        let u0 = self.tri_indices[tb];
                        let u1 = self.tri_indices[tb + 1];
                        let u2 = self.tri_indices[tb + 2];
                        for u in [u0, u1, u2] {
                            if u >= rs && u < re {
                                continue;
                            }
                            if (u as usize) < vc && !is_in_ranges(u) {
                                boundary_verts.push(u);
                            }
                        }
                    }
                }
            }
        }
        let mut boundary_ranges: Vec<DirtyRange> = Vec::new();
        if !boundary_verts.is_empty() {
            boundary_verts.sort_unstable();
            boundary_verts.dedup();
            let mut rs = boundary_verts[0];
            let mut re = rs + 1;
            for &v in &boundary_verts[1..] {
                if v <= re + 16 {
                    re = v + 1;
                } else {
                    boundary_ranges.push(DirtyRange::new(rs, re - rs));
                    rs = v;
                    re = v + 1;
                }
            }
            boundary_ranges.push(DirtyRange::new(rs, re - rs));
        }

        let px_p = self.px.as_ptr() as usize;
        let py_p = self.py.as_ptr() as usize;
        let pz_p = self.pz.as_ptr() as usize;
        let tri_p = self.tri_indices.as_ptr() as usize;
        let off_p = self.adjacency.vert_tri_offsets.as_ptr() as usize;
        let vt_p = self.adjacency.vert_tris.as_ptr() as usize;
        let nx_p = self.nx.as_mut_ptr() as usize;
        let ny_p = self.ny.as_mut_ptr() as usize;
        let nz_p = self.nz.as_mut_ptr() as usize;

        let total_verts: usize = ranges
            .iter()
            .chain(boundary_ranges.iter())
            .map(|r| (r.end() as usize).min(vc).saturating_sub(r.start as usize))
            .sum();

        if total_verts < 2048 {
            for r in ranges.iter().chain(boundary_ranges.iter()) {
                let s = (r.start as usize).min(vc);
                let c = (r.end() as usize).min(vc).saturating_sub(s);
                if c > 0 {
                    unsafe {
                        dm_zig_recompute_normals_range_csr(
                            px_p as *const f32,
                            py_p as *const f32,
                            pz_p as *const f32,
                            tri_p as *const u32,
                            off_p as *const u32,
                            vt_p as *const u32,
                            nx_p as *mut f32,
                            ny_p as *mut f32,
                            nz_p as *mut f32,
                            s,
                            c,
                        );
                    }
                }
            }
        } else {
            // Split large coalesced dirty ranges into 1024-vertex chunks for multi-core Zig recompute!
            let mut chunks: Vec<(usize, usize)> = Vec::with_capacity((ranges.len() + boundary_ranges.len()) * 2);
            for r in ranges.iter().chain(boundary_ranges.iter()) {
                let mut s = r.start as usize;
                let end = (r.end() as usize).min(vc);
                while s < end {
                    let c = (end - s).min(1024);
                    chunks.push((s, c));
                    s += c;
                }
            }

            parallel_for(chunks.len(), 4, |beg, end| {
                for &(s, c) in &chunks[beg..end] {
                    unsafe {
                        dm_zig_recompute_normals_range_csr(
                            px_p as *const f32,
                            py_p as *const f32,
                            pz_p as *const f32,
                            tri_p as *const u32,
                            off_p as *const u32,
                            vt_p as *const u32,
                            nx_p as *mut f32,
                            ny_p as *mut f32,
                            nz_p as *mut f32,
                            s,
                            c,
                        );
                    }
                }
            });
        }
        boundary_ranges
    }

    /// Strictly O(k) smooth area-weighted normal recomputation for touched PBVH leaves and their
    /// 1-ring exterior boundary vertices using `pbvh.leaf_tris_slice` directly — requires ZERO
    /// `VertexAdjacency::rebuild_vert_tris()` after Dyntopo topology mutations!
    pub fn recompute_normals_for_pbvh_leaves(
        &mut self,
        pbvh: &crate::pbvh::Pbvh,
        touched_leaves: &[u32],
        dirty_ranges: &[DirtyRange],
        precomputed_boundary: &[u32],
    ) -> Vec<DirtyRange> {
        let vc = self.vertex_count();
        let tc = self.tri_count();
        if dirty_ranges.is_empty() || vc == 0 || tc == 0 || !pbvh.valid {
            return Vec::new();
        }
        let ls = pbvh.leaf_size.max(64) as usize;
        let dirty_count: usize = dirty_ranges.iter().map(|r| r.count as usize).sum();
        let ranges_sorted = dirty_ranges.windows(2).all(|w| w[0].end() <= w[1].start);
        let use_sparse = ranges_sorted
            && vc >= 65_536
            && dirty_count.saturating_add(precomputed_boundary.len()).saturating_mul(16) < vc / 64;

        #[inline]
        fn set_bit_range(words: &mut [u64], lo: usize, hi: usize) {
            if lo >= hi {
                return;
            }
            let w0 = lo >> 6;
            let w1 = (hi - 1) >> 6;
            let lo_mask = !0u64 << (lo & 63);
            let hi_mask = !0u64 >> ((64 - (hi & 63)) & 63);
            if w0 == w1 {
                words[w0] |= lo_mask & hi_mask;
            } else {
                words[w0] |= lo_mask;
                words[w0 + 1..w1].fill(!0u64);
                words[w1] |= hi_mask;
            }
        }

        let mut target_global: Vec<u64> = Vec::new();
        let boundary_verts: Vec<u32> = if use_sparse {
            let in_dirty = |v: u32| {
                dirty_ranges
                    .binary_search_by(|r| {
                        if v < r.start {
                            std::cmp::Ordering::Greater
                        } else if v >= r.end() {
                            std::cmp::Ordering::Less
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .is_ok()
            };
            let mut bv: Vec<u32> = precomputed_boundary
                .iter()
                .copied()
                .filter(|&u| (u as usize) < vc && !in_dirty(u))
                .collect();
            bv.sort_unstable();
            bv.dedup();
            bv
        } else {
            // One bit per vertex whose normal is recomputed: every vertex of a dirty range, then the outside
            // vertices of the touched leaves. A bit test per triangle corner replaces two binary searches.
            target_global.resize(vc.div_ceil(64), 0);
            for r in dirty_ranges {
                set_bit_range(&mut target_global, (r.start as usize).min(vc), (r.end() as usize).min(vc));
            }
            // The outside vertices are wanted in index order. They are many after dynamic topology, so a
            // second set of bits gives them back in order where a sort of the list used to.
            let mut outside = vec![0u64; vc.div_ceil(64)];
            let (mut first_outside, mut last_outside, mut outside_count) = (usize::MAX, 0usize, 0usize);
            for &u in precomputed_boundary {
                let ui = u as usize;
                if ui < vc && target_global[ui >> 6] >> (ui & 63) & 1 == 0 {
                    target_global[ui >> 6] |= 1 << (ui & 63);
                    outside[ui >> 6] |= 1 << (ui & 63);
                    first_outside = first_outside.min(ui >> 6);
                    last_outside = last_outside.max(ui >> 6);
                    outside_count += 1;
                }
            }
            let mut bv: Vec<u32> = Vec::with_capacity(outside_count);
            if outside_count > 0 {
                for (i, &word) in outside[first_outside..=last_outside].iter().enumerate() {
                    let mut rest = word;
                    while rest != 0 {
                        bv.push((((first_outside + i) << 6) + rest.trailing_zeros() as usize) as u32);
                        rest &= rest - 1;
                    }
                }
            }
            bv
        };
        // Every leaf that holds a target vertex. A leaf lists all triangles around its own vertices.
        let mut query_leaves: Vec<u32> = Vec::with_capacity(touched_leaves.len() + 16);
        query_leaves.extend_from_slice(touched_leaves);
        for r in dirty_ranges.iter().filter(|r| r.count > 0) {
            query_leaves.extend((r.start as usize / ls) as u32..=((r.end() as usize - 1) / ls) as u32);
        }
        query_leaves.extend(boundary_verts.iter().map(|&u| (u as usize / ls) as u32));
        query_leaves.sort_unstable();
        query_leaves.dedup();
        query_leaves.retain(|&li| (li as usize) < pbvh.leaf_count());

        // Each leaf sums up the area-weighted normals around its own target vertices, so the leaves can be
        // shared out over all cores. The sums run in the order of the triangles, whoever adds them.
        let (nx, ny, nz) = (self.nx.as_mut_ptr() as usize, self.ny.as_mut_ptr() as usize, self.nz.as_mut_ptr() as usize);
        let (px, py, pz) = (&self.px, &self.py, &self.pz);
        let corners = &self.tri_indices;
        let target_global_ref = &target_global;
        let boundary_ref = &boundary_verts;
        parallel_for(query_leaves.len(), 4, |first, last| {
            let mut sums: Vec<[f32; 3]> = Vec::new();
            let mut ordered: Vec<u32> = Vec::new();
            let mut leaf_target: Vec<u64> = if use_sparse { vec![0u64; ls.div_ceil(64)] } else { Vec::new() };
            for &li in &query_leaves[first..last] {
                let start = li as usize * ls;
                let end = (start + ls).min(vc);
                let len = end.saturating_sub(start);
                sums.clear();
                sums.resize(len, [0.0; 3]);
                let mut around = pbvh.leaf_tris_slice(li as usize);
                if !around.is_sorted_by(|a, b| a < b) {
                    ordered.clear();
                    ordered.extend_from_slice(around);
                    ordered.sort_unstable();
                    ordered.dedup();
                    around = &ordered;
                }
                for &t in around {
                    let t = t as usize;
                    if t >= tc {
                        continue;
                    }
                    let [a, b, c] = [0, 1, 2].map(|k| corners[t * 3 + k] as usize);
                    if a >= vc || b >= vc || c >= vc {
                        continue;
                    }
                    let (abx, aby, abz) = (px[b] - px[a], py[b] - py[a], pz[b] - pz[a]);
                    let (acx, acy, acz) = (px[c] - px[a], py[c] - py[a], pz[c] - pz[a]);
                    let normal = [aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx];
                    for v in [a, b, c] {
                        if let Some(sum) = sums.get_mut(v.wrapping_sub(start)) {
                            sum.iter_mut().zip(normal).for_each(|(sum, n)| *sum += n);
                        }
                    }
                }
                if use_sparse {
                    let words = len.div_ceil(64);
                    leaf_target[..words].fill(0);
                    let r_idx = dirty_ranges.partition_point(|r| r.end() <= start as u32);
                    for r in &dirty_ranges[r_idx..] {
                        if (r.start as usize) >= end {
                            break;
                        }
                        let lo = (r.start as usize).max(start) - start;
                        let hi = (r.end() as usize).min(end) - start;
                        set_bit_range(&mut leaf_target, lo, hi);
                    }
                    let b_idx = boundary_ref.partition_point(|&u| (u as usize) < start);
                    for &u in &boundary_ref[b_idx..] {
                        let ui = u as usize;
                        if ui >= end {
                            break;
                        }
                        let local = ui - start;
                        leaf_target[local >> 6] |= 1 << (local & 63);
                    }
                }
                for (v, &[sx, sy, sz]) in (start..end).zip(&sums) {
                    let is_target = if use_sparse {
                        let local = v - start;
                        leaf_target[local >> 6] >> (local & 63) & 1 != 0
                    } else {
                        target_global_ref[v >> 6] >> (v & 63) & 1 != 0
                    };
                    if !is_target {
                        continue;
                    }
                    let len = (sx * sx + sy * sy + sz * sz).sqrt();
                    let scale = if len > 1e-12 { 1.0 / len } else { 1.0 };
                    // SAFETY: every vertex belongs to one leaf, and every leaf to one chunk.
                    unsafe {
                        *(nx as *mut f32).add(v) = sx * scale;
                        *(ny as *mut f32).add(v) = sy * scale;
                        *(nz as *mut f32).add(v) = sz * scale;
                    }
                }
            }
        });

        let mut boundary_ranges: Vec<DirtyRange> = Vec::new();
        if !boundary_verts.is_empty() {
            let mut rs = boundary_verts[0];
            let mut re = rs + 1;
            for &v in &boundary_verts[1..] {
                if v <= re + 16 {
                    re = v + 1;
                } else {
                    boundary_ranges.push(DirtyRange::new(rs, re - rs));
                    rs = v;
                    re = v + 1;
                }
            }
            boundary_ranges.push(DirtyRange::new(rs, re - rs));
        }
        boundary_ranges
    }

    /// Exact `O(touched)` localized normal + AABB + GPU dirty-range update for interactive Edit Mode drags!
    /// Produces normals bit-identical to `recompute_normals_full()` while touching ONLY `touched` and
    /// their 1-ring triangle neighbors (skipping 99%+ of a 1M-vert mesh!).
    pub fn update_touched_vertices_local(&mut self, touched: &[u32], dirty: &mut DirtyTracker) {
        let vc = self.vertex_count();
        if touched.is_empty() || vc == 0 {
            return;
        }
        if touched.len() * 4 >= vc {
            self.recompute_normals_full();
            self.recompute_aabb();
            dirty.mark_positions_all_dirty(vc as u32);
            return;
        }
        self.ensure_vert_tris();
        for &v in touched {
            let vi = v as usize;
            if vi < vc {
                self.aabb.expand_point([self.px[vi], self.py[vi], self.pz[vi]]);
            }
        }
        let mut affected: Vec<u32> = Vec::with_capacity(touched.len() * 7);
        for &v in touched {
            let vi = v as usize;
            if vi >= vc { continue; }
            affected.push(v);
            let s = self.adjacency.vert_tri_offsets[vi] as usize;
            let e = self.adjacency.vert_tri_offsets[vi + 1] as usize;
            for &t in &self.adjacency.vert_tris[s..e] {
                let tb = t as usize * 3;
                affected.push(self.tri_indices[tb]);
                affected.push(self.tri_indices[tb + 1]);
                affected.push(self.tri_indices[tb + 2]);
            }
        }
        affected.sort_unstable();
        affected.dedup();

        let (nx, ny, nz) = (self.nx.as_mut_ptr() as usize, self.ny.as_mut_ptr() as usize, self.nz.as_mut_ptr() as usize);
        let this = &*self;
        parallel_for(affected.len(), 1024, |first, last| for &u in &affected[first..last] {
            let ui = u as usize;
            let s = this.adjacency.vert_tri_offsets[ui] as usize;
            let e = this.adjacency.vert_tri_offsets[ui + 1] as usize;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for &t in &this.adjacency.vert_tris[s..e] {
                let tb = t as usize * 3;
                let a = this.tri_indices[tb] as usize;
                let b = this.tri_indices[tb + 1] as usize;
                let c = this.tri_indices[tb + 2] as usize;
                let abx = this.px[b] - this.px[a];
                let aby = this.py[b] - this.py[a];
                let abz = this.pz[b] - this.pz[a];
                let acx = this.px[c] - this.px[a];
                let acy = this.py[c] - this.py[a];
                let acz = this.pz[c] - this.pz[a];
                sx += aby * acz - abz * acy;
                sy += abz * acx - abx * acz;
                sz += abx * acy - aby * acx;
            }
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                // SAFETY: `affected` names every vertex once.
                unsafe {
                    *(nx as *mut f32).add(ui) = sx * inv;
                    *(ny as *mut f32).add(ui) = sy * inv;
                    *(nz as *mut f32).add(ui) = sz * inv;
                }
            }
        });

        let flags = DirtyFlags::POSITIONS
            .union(DirtyFlags::NORMALS)
            .union(DirtyFlags::RENDER_PACKED);
        let mut r_start = affected[0];
        let mut r_end = r_start + 1;
        for &u in &affected[1..] {
            if u <= r_end + 16 {
                r_end = u + 1;
            } else {
                dirty.mark_vertex_range(r_start, r_end - r_start, flags);
                r_start = u;
                r_end = u + 1;
            }
        }
        dirty.mark_vertex_range(r_start, r_end - r_start, flags);
    }

    /// Incrementally updates `moonshine_vertices` (48-byte GPU layout) strictly for dirty ranges.
    /// Without `colors` the vertices are white.
    pub fn sync_moonshine_render_buffer<'a>(
        &mut self,
        attrs: &AttributeStore,
        colors: Option<&[[f32; 4]]>,
        dirty: &'a mut DirtyTracker,
    ) -> &'a [DirtyRange] {
        let n = self.vertex_count();
        let prev_len = self.moonshine_vertices.len();
        // Removing vertices moves others into their places. Unless the operation marked each of
        // those (dynamic topology does), every vertex is packed again.
        let shrink_is_marked = dirty.take_tracked_shrink(n as u32);
        if prev_len != n {
            if n < prev_len {
                self.moonshine_vertices.truncate(n);
            } else {
                self.moonshine_vertices.reserve(n - prev_len);
                // SAFETY: `MoonshineVertex48` is `Copy` (48 bytes, no padding); the dirty range marked below
                // guarantees `dm_zig_pack_moonshine_vertices` initializes every slot in `prev_len..n` (or `0..n`).
                unsafe { self.moonshine_vertices.set_len(n) };
            }
            if prev_len == 0 || (n < prev_len && !shrink_is_marked) {
                dirty.mark_all_dirty(n as u32);
            } else if n < prev_len {
                // The marked ranges say what to pack.
            } else {
                dirty.mark_vertex_range(
                    prev_len as u32,
                    (n - prev_len) as u32,
                    DirtyFlags::RENDER_PACKED,
                );
            }
        }

        let needs_pack = dirty.flags.contains(DirtyFlags::RENDER_PACKED);
        let ranges = dirty.sync_gpu_dirty_ranges(n as u32);
        if ranges.is_empty() && !needs_pack {
            return ranges;
        }

        let tan_ptr = attrs
            .tangent0_vertex()
            .filter(|s| s.len() == n)
            .map_or(std::ptr::null(), |s| s.as_ptr().cast::<f32>());
        let col_ptr = colors
            .filter(|s| s.len() == n)
            .map_or(std::ptr::null(), |s| s.as_ptr().cast::<f32>());
        let uv0_ptr = attrs
            .uv0_vertex()
            .filter(|s| s.len() == n)
            .map_or(std::ptr::null(), |s| s.as_ptr().cast::<f32>());
        let uv1_ptr = attrs
            .get(AttrDomain::Vertex, semantic::UV1)
            .and_then(|c| match c {
                crate::attr::AttrColumn::Vec2(v) if v.len() == n => Some(v.as_ptr().cast::<f32>()),
                _ => None,
            })
            .unwrap_or(std::ptr::null());
        let uv2_ptr = attrs
            .get(AttrDomain::Vertex, semantic::UV2)
            .and_then(|c| match c {
                crate::attr::AttrColumn::Vec2(v) if v.len() == n => Some(v.as_ptr().cast::<f32>()),
                _ => None,
            })
            .unwrap_or(std::ptr::null());

        for r in ranges {
            let start = r.start as usize;
            let count = (r.count as usize).min(n.saturating_sub(start));
            if count == 0 {
                continue;
            }
            if count >= 8192 {
                let px_p = self.px.as_ptr() as usize;
                let py_p = self.py.as_ptr() as usize;
                let pz_p = self.pz.as_ptr() as usize;
                let nx_p = self.nx.as_ptr() as usize;
                let ny_p = self.ny.as_ptr() as usize;
                let nz_p = self.nz.as_ptr() as usize;
                let tan_a = tan_ptr as usize;
                let col_a = col_ptr as usize;
                let uv0_a = uv0_ptr as usize;
                let uv1_a = uv1_ptr as usize;
                let uv2_a = uv2_ptr as usize;
                let out_p = self.moonshine_vertices.as_mut_ptr() as usize;
                let chunk = 4096usize;
                let num_chunks = count.div_ceil(chunk);
                parallel_for(num_chunks, 1, |beg, end| {
                    for ci in beg..end {
                        let s = start + ci * chunk;
                        let c = (start + count - s).min(chunk);
                        unsafe {
                            dm_zig_pack_moonshine_vertices(
                                px_p as *const f32,
                                py_p as *const f32,
                                pz_p as *const f32,
                                nx_p as *const f32,
                                ny_p as *const f32,
                                nz_p as *const f32,
                                tan_a as *const f32,
                                col_a as *const f32,
                                uv0_a as *const f32,
                                uv1_a as *const f32,
                                uv2_a as *const f32,
                                out_p as *mut MoonshineVertex48,
                                s,
                                c,
                            );
                        }
                    }
                });
            } else {
                unsafe {
                    dm_zig_pack_moonshine_vertices(
                        self.px.as_ptr(),
                        self.py.as_ptr(),
                        self.pz.as_ptr(),
                        self.nx.as_ptr(),
                        self.ny.as_ptr(),
                        self.nz.as_ptr(),
                        tan_ptr,
                        col_ptr,
                        uv0_ptr,
                        uv1_ptr,
                        uv2_ptr,
                        self.moonshine_vertices.as_mut_ptr(),
                        start,
                        count,
                    );
                }
            }
            if let Some(mask) = attrs.active_sculpt_mask().filter(|m| m.len() == n) {
                let tint = |mv: &mut MoonshineVertex48, m_raw: f32| {
                    let m = m_raw.clamp(0.0, 1.0);
                    if m > 0.001 {
                        let c = mv.unorm8_color;
                        let mut r = (c & 0xFF) as f32 * (1.0 / 255.0);
                        let mut g = ((c >> 8) & 0xFF) as f32 * (1.0 / 255.0);
                        let mut b = ((c >> 16) & 0xFF) as f32 * (1.0 / 255.0);
                        if r > 0.98 && g > 0.98 && b > 0.98 {
                            r = 0.71;
                            g = 0.72;
                            b = 0.74;
                        }
                        // Perceptually linear charcoal-slate darkening so partial masks read truthfully and m=1 stays legible.
                        let shade = (1.0 - 0.88 * m).max(0.12);
                        let nr = (r * r * shade * (1.0 - 0.05 * m)).sqrt().clamp(0.0, 1.0);
                        let ng = (g * g * shade * (1.0 - 0.02 * m)).sqrt().clamp(0.0, 1.0);
                        let nb = (b * b * shade * (1.0 + 0.06 * m)).sqrt().clamp(0.0, 1.0);
                        let a = (c >> 24) & 0xFF;
                        mv.unorm8_color = ((nr * 255.0).round() as u32)
                            | (((ng * 255.0).round() as u32) << 8)
                            | (((nb * 255.0).round() as u32) << 16)
                            | (a << 24);
                    }
                };
                if count >= 8192 {
                    let out_p = self.moonshine_vertices.as_mut_ptr() as usize;
                    parallel_for(count, 4096, |s, e| {
                        // SAFETY: disjoint ranges within `start..start+count <= n`.
                        let dst = unsafe { std::slice::from_raw_parts_mut((out_p as *mut MoonshineVertex48).add(start + s), e - s) };
                        for (mv, &m_raw) in dst.iter_mut().zip(&mask[start + s..start + e]) {
                            tint(mv, m_raw);
                        }
                    });
                } else {
                    for (mv, &m_raw) in self.moonshine_vertices[start..start + count].iter_mut().zip(&mask[start..start + count]) {
                        tint(mv, m_raw);
                    }
                }
            }
        }
        ranges
    }

    /// Reorders vertices in-place by `new_to_old` (and `old_to_new`), remapping `tri_indices`.
    /// Called once on PBVH spatial Morton-sorting so every PBVH leaf is 100% contiguous in memory!
    /// Moves a few vertices between their places: afterwards vertex `to[k]` has the position and
    /// normal that vertex `from[k]` had. `from` is the vertices of `to` in another order. Triangles
    /// are not renumbered here: the caller knows which ones use these vertices.
    pub fn permute_vertex_places(&mut self, to: &[u32], from: &[u32]) {
        for values in [&mut self.px, &mut self.py, &mut self.pz, &mut self.nx, &mut self.ny, &mut self.nz] {
            let held: Vec<f32> = from.iter().map(|&v| values[v as usize]).collect();
            for (&v, value) in to.iter().zip(held) {
                values[v as usize] = value;
            }
        }
        self.adjacency.invalidate();
    }

    pub fn permute_vertices(&mut self, new_to_old: &[u32], old_to_new: &[u32]) {
        let n = new_to_old.len();
        debug_assert_eq!(n, self.vertex_count());

        let alloc = |len: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            // SAFETY: `f32` is `Copy` and every index `0..len` is initialized in `parallel_for` below.
            unsafe { v.set_len(len) };
            v
        };
        let mut npx = alloc(n);
        let mut npy = alloc(n);
        let mut npz = alloc(n);
        let mut nnx = alloc(n);
        let mut nny = alloc(n);
        let mut nnz = alloc(n);

        let src_px = self.px.as_ptr() as usize;
        let src_py = self.py.as_ptr() as usize;
        let src_pz = self.pz.as_ptr() as usize;
        let src_nx = self.nx.as_ptr() as usize;
        let src_ny = self.ny.as_ptr() as usize;
        let src_nz = self.nz.as_ptr() as usize;
        let dst_px = npx.as_mut_ptr() as usize;
        let dst_py = npy.as_mut_ptr() as usize;
        let dst_pz = npz.as_mut_ptr() as usize;
        let dst_nx = nnx.as_mut_ptr() as usize;
        let dst_ny = nny.as_mut_ptr() as usize;
        let dst_nz = nnz.as_mut_ptr() as usize;

        parallel_for(n, 16384, |beg, end| {
            unsafe {
                let spx = src_px as *const f32;
                let spy = src_py as *const f32;
                let spz = src_pz as *const f32;
                let snx = src_nx as *const f32;
                let sny = src_ny as *const f32;
                let snz = src_nz as *const f32;
                let dpx = dst_px as *mut f32;
                let dpy = dst_py as *mut f32;
                let dpz = dst_pz as *mut f32;
                let dnx = dst_nx as *mut f32;
                let dny = dst_ny as *mut f32;
                let dnz = dst_nz as *mut f32;
                for i in beg..end {
                    let old_i = new_to_old[i] as usize;
                    *dpx.add(i) = *spx.add(old_i);
                    *dpy.add(i) = *spy.add(old_i);
                    *dpz.add(i) = *spz.add(old_i);
                    *dnx.add(i) = *snx.add(old_i);
                    *dny.add(i) = *sny.add(old_i);
                    *dnz.add(i) = *snz.add(old_i);
                }
            }
        });

        self.px = npx;
        self.py = npy;
        self.pz = npz;
        self.nx = nnx;
        self.ny = nny;
        self.nz = nnz;

        let tri_len = self.tri_indices.len();
        let tri_ptr = self.tri_indices.as_mut_ptr() as usize;
        parallel_for(tri_len, 32768, |beg, end| {
            unsafe {
                let tp = tri_ptr as *mut u32;
                for i in beg..end {
                    let v = *tp.add(i);
                    *tp.add(i) = old_to_new[v as usize];
                }
            }
        });

        self.moonshine_vertices.clear();
        self.adjacency.invalidate();
    }
}

#[allow(clippy::too_many_arguments)]
fn recompute_normals_buffers(
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    tri_indices: &[u32],
    adjacency: &VertexAdjacency,
    nx: &mut Vec<f32>,
    ny: &mut Vec<f32>,
    nz: &mut Vec<f32>,
) {
    let n = px.len();
    if n == 0 || tri_indices.is_empty() {
        nx.clear();
        nx.resize(n, 0.0);
        ny.clear();
        ny.resize(n, 0.0);
        nz.clear();
        nz.resize(n, 0.0);
        return;
    }
    if adjacency.vert_tris_valid && n >= 4096 {
        for buf in [&mut *nx, &mut *ny, &mut *nz] {
            if buf.len() != n {
                buf.clear();
                buf.reserve(n);
                // SAFETY: `f32` is `Copy`; `dm_zig_recompute_normals_range_csr` initializes every index `0..n`.
                unsafe { buf.set_len(n) };
            }
        }
        let px_p = px.as_ptr() as usize;
        let py_p = py.as_ptr() as usize;
        let pz_p = pz.as_ptr() as usize;
        let tri_p = tri_indices.as_ptr() as usize;
        let off_p = adjacency.vert_tri_offsets.as_ptr() as usize;
        let vt_p = adjacency.vert_tris.as_ptr() as usize;
        let nx_p = nx.as_mut_ptr() as usize;
        let ny_p = ny.as_mut_ptr() as usize;
        let nz_p = nz.as_mut_ptr() as usize;
        parallel_for(n, 4096, |s, e| unsafe {
            dm_zig_recompute_normals_range_csr(
                px_p as *const f32,
                py_p as *const f32,
                pz_p as *const f32,
                tri_p as *const u32,
                off_p as *const u32,
                vt_p as *const u32,
                nx_p as *mut f32,
                ny_p as *mut f32,
                nz_p as *mut f32,
                s,
                e - s,
            );
        });
        return;
    }
    for buf in [&mut *nx, &mut *ny, &mut *nz] {
        if buf.len() == n {
            buf.fill(0.0);
        } else {
            buf.clear();
            buf.resize(n, 0.0);
        }
    }
    unsafe {
        dm_zig_accum_tri_normals(
            px.as_ptr(),
            py.as_ptr(),
            pz.as_ptr(),
            tri_indices.as_ptr(),
            tri_indices.len() / 3,
            nx.as_mut_ptr(),
            ny.as_mut_ptr(),
            nz.as_mut_ptr(),
        );
    }
    if n >= 16_384 {
        let nx_p = nx.as_mut_ptr() as usize;
        let ny_p = ny.as_mut_ptr() as usize;
        let nz_p = nz.as_mut_ptr() as usize;
        parallel_for(n, 8192, |s, e| unsafe {
            dm_zig_normalize_normals_range(
                (nx_p as *mut f32).add(s),
                (ny_p as *mut f32).add(s),
                (nz_p as *mut f32).add(s),
                e - s,
            );
        });
    } else {
        unsafe {
            dm_zig_normalize_normals_range(nx.as_mut_ptr(), ny.as_mut_ptr(), nz.as_mut_ptr(), n);
        }
    }
}

#[cfg(test)]
mod adjacency_tests {
    use super::*;

    /// The table of triangles around each vertex lists them in rising order whether it is built one
    /// triangle after another or on all cores: later steps sum and walk these lists in order.
    #[test]
    fn the_table_of_triangles_around_vertices_is_the_same_built_on_all_cores() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 6);
        // A triangle that names a vertex twice, and one that names a vertex past the end.
        let triangles = mesh.geom.tri_count() as u32;
        mesh.geom.tri_indices.extend_from_slice(&[7, 7, 9, 3, u32::MAX, 5]);
        let (vertices, corners) = (mesh.geom.vertex_count(), mesh.geom.tri_indices.clone());

        let mut expected: Vec<Vec<u32>> = vec![Vec::new(); vertices];
        for (corner, &v) in corners.iter().enumerate() {
            if (v as usize) < vertices {
                expected[v as usize].push((corner / 3) as u32);
            }
        }
        assert_eq!(expected[7].iter().filter(|&&t| t == triangles).count(), 2);

        for on_all_cores in [false, true] {
            let mut adjacency = VertexAdjacency::default();
            // A table left from a larger mesh must not show through.
            adjacency.vert_tris = vec![u32::MAX; corners.len() + 100];
            if on_all_cores {
                adjacency.rebuild_vert_tris_on_all_cores(vertices, &corners);
            } else {
                assert!(corners.len() / 3 < VertexAdjacency::ON_ALL_CORES_FROM);
                adjacency.rebuild_vert_tris(vertices, &corners);
            }
            assert!(adjacency.vert_tris_valid);
            assert_eq!(adjacency.vert_tri_offsets.len(), vertices + 1);
            assert_eq!(adjacency.vert_tris.len(), expected.iter().map(Vec::len).sum::<usize>());
            for (v, around) in expected.iter().enumerate() {
                assert_eq!(adjacency.tris_of(v as u32), around.as_slice(), "vertex {v}, on all cores: {on_all_cores}");
            }
        }
    }

    #[test]
    fn parallel_neighbor_adjacency_matches_serial_exactly() {
        let mesh = crate::primitives::make_icosphere(1.0, 4);
        let (vc, tris) = (mesh.geom.vertex_count(), &mesh.geom.tri_indices);
        let mut serial = VertexAdjacency::default();
        serial.rebuild_vert_tris(vc, tris);
        serial.rebuild_neighbors_serial(vc, tris);

        let mut parallel = VertexAdjacency::default();
        parallel.rebuild_vert_tris(vc, tris);
        parallel.rebuild_neighbors_parallel(vc, tris);

        assert_eq!(serial.offsets, parallel.offsets);
        assert_eq!(serial.neighbors, parallel.neighbors);
    }

    use crate::{BrushKind, BrushParams, FalloffCurve, Mesh, MeshMode};

    fn stroke(mesh: &mut Mesh, kind: BrushKind, turn: f32, detail: Option<f32>) {
        let brush = BrushParams { kind, radius: 0.2, strength: 0.3, falloff: FalloffCurve::Smooth, ..Default::default() };
        // The app sets the mode before every stroke.
        mesh.set_mode(MeshMode::Sculpt);
        for step in 0..4 {
            let angle = turn + step as f32 * 0.05;
            let normal = [angle.sin(), 0.0, angle.cos()];
            if step == 0 {
                mesh.begin_sculpt_stroke(kind, normal);
            }
            if let Some(detail) = detail {
                mesh.dyntopo_refine_in_sphere(normal, 0.2, detail);
            }
            mesh.sculpt_dab(normal, normal, brush);
        }
        mesh.end_sculpt_stroke();
    }

    /// Dynamic topology strokes never read the table of triangles around vertices, so nothing
    /// builds it for them: not the mode the app sets before every stroke, and not their end. Plain
    /// strokes after them work without it and give what they give with it.
    #[test]
    fn dyntopo_strokes_do_not_pay_for_the_table_of_triangles_around_vertices() {
        for refine in [crate::remesh::DyntopoRefine::Focused, crate::remesh::DyntopoRefine::Thorough] {
            crate::remesh::with_test_refine(refine, || {
                // Two meshes made the same way: dynamic topology gives the same mesh each time.
                let refined = || {
                    let mut mesh = crate::primitives::make_icosphere(1.0, 5);
                    mesh.set_mode(MeshMode::Sculpt);
                    assert!(mesh.geom.adjacency.vert_tris_valid, "entering sculpt mode builds the table");
                    let vertices = mesh.geom.vertex_count();
                    stroke(&mut mesh, BrushKind::Draw, 0.0, Some(0.02));
                    assert!(mesh.geom.vertex_count() > vertices, "the test needs a stroke that refines");
                    assert!(!mesh.geom.adjacency.vert_tris_valid, "its end leaves the table alone");
                    mesh.set_mode(MeshMode::Sculpt);
                    assert!(!mesh.geom.adjacency.vert_tris_valid, "and so does the mode set before the next stroke");
                    stroke(&mut mesh, BrushKind::Draw, 0.3, Some(0.02));
                    assert!(!mesh.geom.adjacency.vert_tris_valid);
                    mesh
                };
                let (mut mesh, mut with_table) = (refined(), refined());
                assert_eq!(mesh.geom.tri_indices, with_table.geom.tri_indices);
                with_table.geom.ensure_vert_tris();

                // A plain stroke without the table moves the vertices as one with the table does.
                stroke(&mut mesh, BrushKind::Draw, 0.1, None);
                stroke(&mut with_table, BrushKind::Draw, 0.1, None);
                assert_eq!(mesh.geom.tri_indices, with_table.geom.tri_indices);
                let (mut moved, mut furthest_apart) = (0, 0.0f32);
                for v in 0..mesh.geom.vertex_count() {
                    let at = |m: &Mesh| [m.geom.px[v], m.geom.py[v], m.geom.pz[v]];
                    let (a, b) = (at(&mesh), at(&with_table));
                    furthest_apart = furthest_apart.max((a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()));
                    let (n, m) = (mesh.geom.vertex_normal(v as u32), with_table.geom.vertex_normal(v as u32));
                    assert!(n[0] * m[0] + n[1] * m[1] + n[2] * m[2] > 0.9999, "vertex {v}: normals {n:?} and {m:?}");
                    moved += usize::from((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() > 1.001);
                }
                assert!(moved > 20, "the plain stroke moved vertices: {moved}");
                assert!(furthest_apart < 1e-5, "positions differ by {furthest_apart}");
                assert!(mesh.geom.adjacency.vert_tris_valid, "the end of a plain stroke builds the table for the strokes after it");

                // A brush that reads the table builds it.
                stroke(&mut mesh, BrushKind::Draw, 0.5, Some(0.02));
                assert!(!mesh.geom.adjacency.vert_tris_valid);
                stroke(&mut mesh, BrushKind::Smooth, 0.5, None);
                assert!(mesh.geom.adjacency.vert_tris_valid);
                let mut expected = VertexAdjacency::default();
                expected.rebuild_vert_tris(mesh.geom.vertex_count(), &mesh.geom.tri_indices);
                assert_eq!(mesh.geom.adjacency.vert_tris, expected.vert_tris);
                assert_eq!(mesh.geom.adjacency.vert_tri_offsets, expected.vert_tri_offsets);
            });
        }
    }
}
