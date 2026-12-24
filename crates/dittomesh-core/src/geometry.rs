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
        self.vert_tris.resize(self.vert_tri_offsets[vert_count] as usize, 0);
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
        self.vert_tris.clear();
        self.vert_tris.resize(self.vert_tri_offsets[vert_count] as usize, 0);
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
    }

    pub fn rebuild(&mut self, vert_count: usize, tri_indices: &[u32]) {
        if !self.vert_tris_valid || self.vert_tri_offsets.len() != vert_count + 1 {
            self.rebuild_vert_tris(vert_count, tri_indices);
        }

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

        self.valid = true;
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

    pub fn invalidate_adjacency(&mut self) {
        self.adjacency.vert_tris_valid = false;
        self.adjacency.valid = false;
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
        let corner_edge = |c: usize| {
            let (a, b) = (self.tri_indices[c], self.tri_indices[if c % 3 == 2 { c - 2 } else { c + 1 }]);
            (a.min(b), a.max(b))
        };
        let corners = self.tri_count() * 3;
        // Sorted by lower vertex in one counting pass, then by the other vertex within each vertex.
        let mut ends = vec![0u32; self.vertex_count() + 1];
        for c in 0..corners {
            ends[corner_edge(c).0 as usize + 1] += 1;
        }
        for v in 1..ends.len() {
            ends[v] += ends[v - 1];
        }
        let mut uses = vec![(0u32, 0u32); corners];
        for c in 0..corners {
            let (a, b) = corner_edge(c);
            let at = &mut ends[a as usize];
            uses[*at as usize] = (b, self.face_of_tri(c / 3));
            *at += 1;
        }
        let mut edges = Vec::with_capacity(corners / 2 + 1);
        let mut start = 0usize;
        for (a, &end) in ends[..self.vertex_count()].iter().enumerate() {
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

    /// Full mesh area-weighted normal recomputation via 16-core Zig SIMD kernel.
    pub fn recompute_normals_full(&mut self) {
        let n = self.vertex_count();
        self.nx.resize(n, 0.0);
        self.ny.resize(n, 0.0);
        self.nz.resize(n, 0.0);
        if n == 0 || self.tri_indices.is_empty() {
            self.nx.fill(0.0);
            self.ny.fill(0.0);
            self.nz.fill(0.0);
            return;
        }
        if self.adjacency.vert_tris_valid && n >= 4096 {
            let px_p = self.px.as_ptr() as usize;
            let py_p = self.py.as_ptr() as usize;
            let pz_p = self.pz.as_ptr() as usize;
            let tri_p = self.tri_indices.as_ptr() as usize;
            let off_p = self.adjacency.vert_tri_offsets.as_ptr() as usize;
            let vt_p = self.adjacency.vert_tris.as_ptr() as usize;
            let nx_p = self.nx.as_mut_ptr() as usize;
            let ny_p = self.ny.as_mut_ptr() as usize;
            let nz_p = self.nz.as_mut_ptr() as usize;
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
        self.nx.fill(0.0);
        self.ny.fill(0.0);
        self.nz.fill(0.0);
        unsafe {
            dm_zig_accum_tri_normals(
                self.px.as_ptr(),
                self.py.as_ptr(),
                self.pz.as_ptr(),
                self.tri_indices.as_ptr(),
                self.tri_count(),
                self.nx.as_mut_ptr(),
                self.ny.as_mut_ptr(),
                self.nz.as_mut_ptr(),
            );
        }
        if n >= 16_384 {
            let nx_p = self.nx.as_mut_ptr() as usize;
            let ny_p = self.ny.as_mut_ptr() as usize;
            let nz_p = self.nz.as_mut_ptr() as usize;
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
                dm_zig_normalize_normals_range(
                    self.nx.as_mut_ptr(),
                    self.ny.as_mut_ptr(),
                    self.nz.as_mut_ptr(),
                    n,
                );
            }
        }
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

        // One bit per vertex whose normal is recomputed: every vertex of a dirty range, then the outside
        // vertices of the touched leaves. A bit test per triangle corner replaces two binary searches.
        let mut target = vec![0u64; vc.div_ceil(64)];
        for r in dirty_ranges {
            for v in (r.start as usize).min(vc)..(r.end() as usize).min(vc) {
                target[v >> 6] |= 1 << (v & 63);
            }
        }
        // The outside vertices are wanted in index order. They are many after dynamic topology, so a
        // second set of bits gives them back in order where a sort of the list used to.
        let mut outside = vec![0u64; vc.div_ceil(64)];
        let (mut first_outside, mut last_outside, mut outside_count) = (usize::MAX, 0usize, 0usize);
        for &u in precomputed_boundary {
            let ui = u as usize;
            if ui < vc && target[ui >> 6] >> (ui & 63) & 1 == 0 {
                target[ui >> 6] |= 1 << (ui & 63);
                outside[ui >> 6] |= 1 << (ui & 63);
                first_outside = first_outside.min(ui >> 6);
                last_outside = last_outside.max(ui >> 6);
                outside_count += 1;
            }
        }
        let mut boundary_verts: Vec<u32> = Vec::with_capacity(outside_count);
        if outside_count > 0 {
            for (i, &word) in outside[first_outside..=last_outside].iter().enumerate() {
                let mut rest = word;
                while rest != 0 {
                    boundary_verts.push((((first_outside + i) << 6) + rest.trailing_zeros() as usize) as u32);
                    rest &= rest - 1;
                }
            }
        }
        let is_target = |v: u32| -> bool { (v as usize) < vc && target[v as usize >> 6] >> (v & 63) & 1 == 1 };

        // Collect all leaves whose `leaf_tris_slice` contains triangles incident to `dirty_ranges` or `boundary_verts`.
        let mut query_leaves: Vec<u32> = Vec::with_capacity(touched_leaves.len() + 16);
        query_leaves.extend_from_slice(touched_leaves);
        for &u in &boundary_verts {
            let li = (u as usize / ls) as u32;
            if (li as usize) < pbvh.leaf_count() {
                query_leaves.push(li);
            }
        }
        query_leaves.sort_unstable();
        query_leaves.dedup();

        // Mark each triangle that touches a target vertex, one bit per triangle. A triangle is listed by up
        // to three leaves, and the bits both drop the repeats and give the triangles back in index order,
        // which a sort of the list used to do. The leaves next to the brush are scanned only for the few
        // triangles that reach an outside vertex.
        let mut tri_marked = vec![0u64; tc.div_ceil(64)];
        let (mut first_word, mut last_word) = (usize::MAX, 0usize);
        for &li in &query_leaves {
            for &t in pbvh.leaf_tris_slice(li as usize) {
                let tu = t as usize;
                if tu < tc
                    && (is_target(self.tri_indices[tu * 3]) || is_target(self.tri_indices[tu * 3 + 1]) || is_target(self.tri_indices[tu * 3 + 2]))
                {
                    tri_marked[tu >> 6] |= 1 << (tu & 63);
                    first_word = first_word.min(tu >> 6);
                    last_word = last_word.max(tu >> 6);
                }
            }
        }

        // Zero normals strictly for affected vertices.
        for r in dirty_ranges {
            let s = (r.start as usize).min(vc);
            let e = (r.end() as usize).min(vc);
            self.nx[s..e].fill(0.0);
            self.ny[s..e].fill(0.0);
            self.nz[s..e].fill(0.0);
        }
        for &u in &boundary_verts {
            let ui = u as usize;
            self.nx[ui] = 0.0;
            self.ny[ui] = 0.0;
            self.nz[ui] = 0.0;
        }

        // Accumulate area-weighted face normals strictly into affected vertices.
        let marked_words = if first_word <= last_word { &tri_marked[first_word..=last_word] } else { &[][..] };
        let marked_tris = marked_words.iter().enumerate().flat_map(|(i, &word)| {
            let base = (first_word + i) << 6;
            std::iter::successors((word != 0).then_some(word), |w| Some(w & (w - 1)).filter(|&rest| rest != 0))
                .map(move |w| base + w.trailing_zeros() as usize)
        });
        for t in marked_tris {
            let tb = t * 3;
            let va = self.tri_indices[tb];
            let vb = self.tri_indices[tb + 1];
            let vc_i = self.tri_indices[tb + 2];
            let ta = is_target(va);
            let tb_f = is_target(vb);
            let tc_f = is_target(vc_i);
            let (a, b, c) = (va as usize, vb as usize, vc_i as usize);
            if a >= vc || b >= vc || c >= vc {
                continue;
            }
            let abx = self.px[b] - self.px[a];
            let aby = self.py[b] - self.py[a];
            let abz = self.pz[b] - self.pz[a];
            let acx = self.px[c] - self.px[a];
            let acy = self.py[c] - self.py[a];
            let acz = self.pz[c] - self.pz[a];
            let fnx = aby * acz - abz * acy;
            let fny = abz * acx - abx * acz;
            let fnz = abx * acy - aby * acx;
            if ta {
                self.nx[a] += fnx;
                self.ny[a] += fny;
                self.nz[a] += fnz;
            }
            if tb_f {
                self.nx[b] += fnx;
                self.ny[b] += fny;
                self.nz[b] += fnz;
            }
            if tc_f {
                self.nx[c] += fnx;
                self.ny[c] += fny;
                self.nz[c] += fnz;
            }
        }

        // Normalize strictly affected vertices.
        let mut norm_v = |vi: usize| {
            let sx = self.nx[vi];
            let sy = self.ny[vi];
            let sz = self.nz[vi];
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                self.nx[vi] = sx * inv;
                self.ny[vi] = sy * inv;
                self.nz[vi] = sz * inv;
            }
        };
        for r in dirty_ranges {
            let s = (r.start as usize).min(vc);
            let e = (r.end() as usize).min(vc);
            for vi in s..e {
                norm_v(vi);
            }
        }
        for &u in &boundary_verts {
            norm_v(u as usize);
        }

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

        for &u in &affected {
            let ui = u as usize;
            let s = self.adjacency.vert_tri_offsets[ui] as usize;
            let e = self.adjacency.vert_tri_offsets[ui + 1] as usize;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for &t in &self.adjacency.vert_tris[s..e] {
                let tb = t as usize * 3;
                let a = self.tri_indices[tb] as usize;
                let b = self.tri_indices[tb + 1] as usize;
                let c = self.tri_indices[tb + 2] as usize;
                let abx = self.px[b] - self.px[a];
                let aby = self.py[b] - self.py[a];
                let abz = self.pz[b] - self.pz[a];
                let acx = self.px[c] - self.px[a];
                let acy = self.py[c] - self.py[a];
                let acz = self.pz[c] - self.pz[a];
                sx += aby * acz - abz * acy;
                sy += abz * acx - abx * acz;
                sz += abx * acy - aby * acx;
            }
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                self.nx[ui] = sx * inv;
                self.ny[ui] = sy * inv;
                self.nz[ui] = sz * inv;
            }
        }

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
            self.moonshine_vertices.resize(n, MoonshineVertex48::default());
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
            .or_else(|| attrs.color0_vertex().filter(|s| s.len() == n))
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
                for i in start..(start + count) {
                    let m = mask[i].clamp(0.0, 1.0);
                    if m > 0.001 {
                        let mv = &mut self.moonshine_vertices[i];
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
        self.adjacency.vert_tris_valid = false;
        self.adjacency.valid = false;
    }

    pub fn permute_vertices(&mut self, new_to_old: &[u32], old_to_new: &[u32]) {
        let n = new_to_old.len();
        debug_assert_eq!(n, self.vertex_count());

        let mut npx = vec![0.0f32; n];
        let mut npy = vec![0.0f32; n];
        let mut npz = vec![0.0f32; n];
        let mut nnx = vec![0.0f32; n];
        let mut nny = vec![0.0f32; n];
        let mut nnz = vec![0.0f32; n];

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
        self.adjacency.vert_tris_valid = false;
        self.adjacency.valid = false;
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
