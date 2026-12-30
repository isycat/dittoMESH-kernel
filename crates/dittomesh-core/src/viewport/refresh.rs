//! Brings the render copy of a mesh outside sculpt mode up to date in place when its triangles are still
//! the same: after a selection, a change of its UVs or shading, or a drag. Only the vertices that differ
//! are written and marked. The result is the copy that [`SurfaceRenderCache::sync`] would build from scratch.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{PATCH_VERTEX_BLOCK, SharedMut, SurfaceRenderCache, edit_corner_normals, flagged_ranges, own_normals, uses_vertex_normals};
use crate::attr::{AttrDomain, semantic};
use crate::dirty::DirtyTracker;
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;
use crate::scene::Mesh;
use crate::zig_ffi::MoonshineVertex48;

const CORNERS_PER_CHUNK: usize = 1 << 14;

fn mix(state: u64, value: u64) -> u64 {
    (state ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

/// A number that differs when the words do.
pub(super) fn fingerprint(words: &[u32]) -> u64 {
    let mut lanes = [1u64, 2, 3, 4];
    let mut chunks = words.chunks_exact(8);
    for chunk in &mut chunks {
        for (k, lane) in lanes.iter_mut().enumerate() {
            *lane = mix(*lane, u64::from(chunk[k * 2]) | u64::from(chunk[k * 2 + 1]) << 32);
        }
    }
    let rest = chunks.remainder().iter().fold(words.len() as u64, |state, &word| mix(state, u64::from(word)));
    lanes.into_iter().fold(rest, mix)
}

/// The numbers as the words that hold them.
pub(super) fn bits(numbers: &[f32]) -> &[u32] {
    // SAFETY: both are four bytes, aligned alike, and every bit pattern is a u32.
    unsafe { std::slice::from_raw_parts(numbers.as_ptr().cast::<u32>(), numbers.len()) }
}

/// Names the triangles and the faces they were cut from.
pub(super) fn triangles_key(geom: &GeometryStore) -> u64 {
    mix(fingerprint(&geom.tri_indices), fingerprint(&geom.tri_to_face))
}

/// Names everything that the corner normals of a mesh outside sculpt mode follow from, apart from its triangles.
/// `None` when they have to be looked at each time.
pub(super) fn shading_key(mesh: &Mesh) -> Option<u64> {
    if uses_vertex_normals(mesh) {
        return None;
    }
    let crease = mesh.attrs.get_f32(AttrDomain::Mesh, "auto_smooth_cos").and_then(|c| c.first().copied());
    let words = |words: Option<&[u32]>| words.map_or(0, fingerprint);
    let place = |along: &[f32]| fingerprint(bits(along));
    let parts = [
        crease.map_or(u64::MAX, |cos| u64::from(cos.to_bits())),
        fingerprint(&mesh.geom.tri_to_face),
        words(mesh.attrs.get_u32(AttrDomain::Face, "face_smooth")),
        words(own_normals::codes(&mesh.geom, &mesh.attrs)),
        place(&mesh.geom.px),
        place(&mesh.geom.py),
        place(&mesh.geom.pz),
    ];
    Some(parts.into_iter().fold(0, mix))
}

/// The material slot of every triangle.
pub(super) fn material_slots(mesh: &Mesh) -> Vec<u32> {
    fn of_faces<T: Copy + Sync>(mesh: &Mesh, slots: &mut [u32], of_face: &[T], slot: impl Fn(T) -> u32 + Sync) {
        let out = SharedMut(slots.as_mut_ptr());
        parallel_for(slots.len(), CORNERS_PER_CHUNK, |first, last| {
            let out = &out;
            for t in first..last {
                if let Some(&value) = of_face.get(mesh.geom.face_of_tri(t) as usize) {
                    // SAFETY: every triangle belongs to one chunk.
                    unsafe { *out.0.add(t) = slot(value) };
                }
            }
        });
    }
    let mut slots = vec![0u32; mesh.geom.tri_count()];
    if let Some(of_face) = mesh.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT) {
        of_faces(mesh, &mut slots, of_face, |slot| slot);
    } else if let Some(of_face) = mesh.attrs.get_i32(AttrDomain::Face, semantic::MATERIAL_SLOT) {
        of_faces(mesh, &mut slots, of_face, |slot| slot.max(0) as u32);
    }
    slots
}

pub(super) fn uv_bits(uv: [f32; 2]) -> u64 {
    u64::from(uv[0].to_bits()) | u64::from(uv[1].to_bits()) << 32
}

fn same_bytes(a: &MoonshineVertex48, b: &MoonshineVertex48) -> bool {
    // SAFETY: the vertex is twelve words without padding.
    let words = |v: &MoonshineVertex48| unsafe { *std::ptr::from_ref(v).cast::<[u32; 12]>() };
    words(a) == words(b)
}

/// The value that the corners around each render vertex have in common. `None` when two of them differ.
fn shared_by_corners(corner_vertex: &[u32], vertices: usize, of_corner: impl Fn(usize) -> u64 + Sync) -> Option<Vec<u64>> {
    const { assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>() && std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>()) };
    let out = vec![0u64; vertices];
    // SAFETY: `out` is uniquely owned here, `AtomicU64` has the same size and alignment as `u64`,
    // and the atomic slice borrow ends before `out` is returned or dropped.
    let shared: &[AtomicU64] = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<AtomicU64>(), vertices) };
    parallel_for(corner_vertex.len(), CORNERS_PER_CHUNK, |first, last| {
        for (c, &rv) in corner_vertex.iter().enumerate().take(last).skip(first) {
            shared[rv as usize].store(of_corner(c), Relaxed);
        }
    });
    let agree = AtomicBool::new(true);
    parallel_for(corner_vertex.len(), CORNERS_PER_CHUNK, |first, last| {
        let same = |c: usize| shared[corner_vertex[c] as usize].load(Relaxed) == of_corner(c);
        if agree.load(Relaxed) && !(first..last).all(same) {
            agree.store(false, Relaxed);
        }
    });
    agree.into_inner().then_some(out)
}

impl SurfaceRenderCache {
    /// Whether every triangle corner still belongs to the same mesh vertex as when the copy was built.
    fn has_corners_of(&self, mesh: &Mesh) -> bool {
        let (corners, vertices) = (&mesh.geom.tri_indices, self.vertices.len());
        let fits = vertices > 0
            && self.tri_indices.len() == corners.len()
            && self.source_verts.len() == vertices
            && self.normal_groups.len() == vertices
            && self.vert_to_render_next.len() == vertices
            && self.vert_to_render_head.len() == mesh.geom.vertex_count()
            && mesh.geom.moonshine_vertices.len() >= mesh.geom.vertex_count();
        let same = AtomicBool::new(fits);
        if fits {
            parallel_for(corners.len(), CORNERS_PER_CHUNK, |first, last| {
                if !same.load(Relaxed) {
                    return;
                }
                let held = |c: usize| self.source_verts[self.tri_indices[c] as usize] == corners[c];
                if !(first..last).all(held) {
                    same.store(false, Relaxed);
                }
            });
        }
        same.into_inner()
    }

    /// Whether the render vertices of each mesh vertex share a normal exactly where they share a group, as in a
    /// copy that is built with these normals.
    fn groups_match(&self, normals: &[u64]) -> bool {
        let same = AtomicBool::new(true);
        parallel_for(self.vert_to_render_head.len(), CORNERS_PER_CHUNK, |first, last| {
            if !same.load(Relaxed) {
                return;
            }
            let next = |rv: u32| Some(self.vert_to_render_next[rv as usize]).filter(|&rv| rv != u32::MAX);
            for &head in self.vert_to_render_head[first..last].iter().filter(|&&head| head != u32::MAX) {
                for a in std::iter::successors(Some(head), |&rv| next(rv)) {
                    for b in std::iter::successors(next(a), |&rv| next(rv)) {
                        let (a, b) = (a as usize, b as usize);
                        if (self.normal_groups[a] == self.normal_groups[b]) != (normals[a] == normals[b]) {
                            same.store(false, Relaxed);
                            return;
                        }
                    }
                }
            }
        });
        same.into_inner()
    }

    /// Writes what differs from the mesh. False, and nothing is written, when the copy has to be rebuilt because
    /// corners that share a render vertex no longer agree, or triangles changed.
    ///
    /// With `creases_may_close`, vertices that were split along a crease may stay apart when they end up with the
    /// same normal. They draw the same, but the next drag still keeps them apart.
    pub(super) fn refresh_in_place(&mut self, mesh: &Mesh, creases_may_close: bool) -> bool {
        if !self.has_corners_of(mesh) {
            return false;
        }
        let key = shading_key(mesh);
        let mut settled = true;
        let normals = if key.is_some() && key == self.shading_key && !self.creases_kept {
            None
        } else {
            let corners = edit_corner_normals(mesh);
            let Some(shared) = shared_by_corners(&self.tri_indices, self.vertices.len(), |c| u64::from(corners[c])) else {
                return false;
            };
            settled = self.groups_match(&shared);
            if !settled && !creases_may_close {
                return false;
            }
            Some(shared)
        };
        // Without UVs per corner they are those of the mesh vertex.
        let uvs = if let Some(corners) = mesh.attrs.uv0_corner() {
            let expanded;
            let corners = if corners.len() == self.tri_indices.len() {
                corners
            } else {
                expanded = mesh.extract_triangle_uvs();
                &expanded
            };
            let Some(shared) = shared_by_corners(&self.tri_indices, self.vertices.len(), |c| uv_bits(corners[c])) else {
                return false;
            };
            Some(shared)
        } else {
            None
        };

        if normals.is_some() {
            self.own_normals.clear();
            if !uses_vertex_normals(mesh) {
                self.own_normals.extend_from_slice(own_normals::codes(&mesh.geom, &mesh.attrs).unwrap_or_default());
            }
        }
        self.shading_key = key.filter(|_| settled);
        self.write_changed(&mesh.geom.moonshine_vertices, normals.as_deref(), uvs.as_deref());

        if self.sync_material_slots_in_place(mesh) {
            self.renew_layout();
        }
        true
    }

    /// Updates `self.tri_material_slots` in place without allocating a temporary Vec when unchanged.
    fn sync_material_slots_in_place(&mut self, mesh: &Mesh) -> bool {
        let tc = mesh.geom.tri_count();
        let update_from = |slots: &mut Vec<u32>, read: &(dyn Fn(usize) -> u32 + Sync)| -> bool {
            if slots.len() == tc {
                let same = AtomicBool::new(true);
                parallel_for(tc, CORNERS_PER_CHUNK, |first, last| {
                    if same.load(Relaxed) && !(first..last).all(|t| slots[t] == read(t)) {
                        same.store(false, Relaxed);
                    }
                });
                if same.into_inner() {
                    return false;
                }
            } else {
                slots.resize(tc, 0);
            }
            let out = SharedMut(slots.as_mut_ptr());
            parallel_for(tc, CORNERS_PER_CHUNK, |first, last| {
                let out = &out;
                for t in first..last {
                    // SAFETY: every triangle belongs to one chunk.
                    unsafe { *out.0.add(t) = read(t) };
                }
            });
            true
        };
        if let Some(of_face) = mesh.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT) {
            update_from(&mut self.tri_material_slots, &|t| of_face.get(mesh.geom.face_of_tri(t) as usize).copied().unwrap_or(0))
        } else if let Some(of_face) = mesh.attrs.get_i32(AttrDomain::Face, semantic::MATERIAL_SLOT) {
            update_from(&mut self.tri_material_slots, &|t| of_face.get(mesh.geom.face_of_tri(t) as usize).map_or(0, |&s| s.max(0) as u32))
        } else if self.tri_material_slots.len() == tc && self.tri_material_slots.iter().all(|&s| s == 0) {
            false
        } else {
            self.tri_material_slots.clear();
            self.tri_material_slots.resize(tc, 0);
            true
        }
    }

    /// Writes the vertices that differ from their mesh vertex with these normals and UVs, and marks them.
    fn write_changed(&mut self, source: &[MoonshineVertex48], normals: Option<&[u64]>, uvs: Option<&[u64]>) {
        let count = self.vertices.len();
        let blocks = count.div_ceil(PATCH_VERTEX_BLOCK);
        let changed = AtomicU32::new(0);
        let mut flags = vec![false; blocks];
        {
            let (vertices, flags) = (SharedMut(self.vertices.as_mut_ptr()), SharedMut(flags.as_mut_ptr()));
            let source_verts = &self.source_verts;
            parallel_for(blocks, 256, |first, last| {
                let (vertices, flags) = (&vertices, &flags);
                for block in first..last {
                    let mut differs = false;
                    for rv in block * PATCH_VERTEX_BLOCK..((block + 1) * PATCH_VERTEX_BLOCK).min(count) {
                        // SAFETY: every block, with its vertices and its flag, belongs to one chunk.
                        let held = unsafe { &mut *vertices.0.add(rv) };
                        let mut vertex = source[source_verts[rv] as usize];
                        vertex.oct_normal = normals.map_or(held.oct_normal, |normals| normals[rv] as u32);
                        if let Some(uvs) = uvs {
                            (vertex.uv0_u, vertex.uv0_v) = (f32::from_bits(uvs[rv] as u32), f32::from_bits((uvs[rv] >> 32) as u32));
                        }
                        if !same_bytes(held, &vertex) {
                            *held = vertex;
                            differs = true;
                        }
                    }
                    if differs {
                        // SAFETY: as above.
                        unsafe { *flags.0.add(block) = true };
                        changed.fetch_add(1, Relaxed);
                    }
                }
            });
        }
        if changed.into_inner() == 0 || self.dirty_render_full {
            return;
        }
        flagged_ranges(&flags, PATCH_VERTEX_BLOCK, count, &mut self.dirty_render_ranges);
        DirtyTracker::coalesce_ranges(&mut self.dirty_render_ranges);
        self.send_all_if_most_changed();
    }

    /// Sending everything at once is quicker than sending most of it in parts.
    fn send_all_if_most_changed(&mut self) {
        let marked: usize = self.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
        if marked >= self.vertices.len() / 2 {
            self.dirty_render_full = true;
            self.dirty_render_ranges.clear();
        }
    }
}
