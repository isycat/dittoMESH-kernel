//! Frontend Viewport Support Engine (`viewport.rs`) for `ditto3D` + `moonshine`.
//!
//! Provides every zero-copy, 120–240 FPS interactive editor primitive needed by a 3D frontend:
//! - **`EditTransformSession`**: zero-drift `begin` / `update` / `end` / `cancel` interactive
//!   gizmo drag (`G`/`R`/`S`) with `O(touched)` 1-ring normals, `O(touched)` GPU dirty ranges,
//!   and single-commit `O(touched)` undo delta!
//! - **`EditOverlayCache`**: cached contiguous GPU-ready wireframe `edge_pairs: Vec<u32>` +
//!   `edge_flags: Vec<u8>` (`SELECTED | SEAM | SHARP | BOUNDARY`) rebuilt only on generation change.
//! - **Viewport Screen-Space Picking (`select_in_screen_box`, `select_in_screen_circle`,
//!   `select_in_screen_lasso`)**: 16-core parallel NDC projection through `view_proj * mesh.transform`,
//!   supporting `Replace`/`Add`/`Subtract` modes and optional AVX2 `RayBvh` occlusion culling (`xray == false`).
//! - **Multi-Object `raycast_scene`**: world-space raycast across all visible meshes in `Scene` with
//!   exact 4×4 matrix inversion (`invert_mat4`) and world-space hit position/normal!

use crate::edit::collect_selected_vertices;
use crate::edit_history::MeshExtras;
use crate::geometry::VertexAdjacency;
use crate::own_normals;
use crate::pbvh::RayHit;
use crate::pool::parallel_for;
use crate::scene::{Mesh, Scene};
use crate::selection::SelectionDomain;
use crate::undo::UndoEntry;

mod refresh;
mod uv_cuts;
pub(crate) mod uv_elements;

use uv_cuts::UvCutEdges;

pub const EDGE_FLAG_SELECTED: u8 = 1 << 0;
pub const EDGE_FLAG_SEAM: u8 = 1 << 1;
pub const EDGE_FLAG_SHARP: u8 = 1 << 2;
pub const EDGE_FLAG_BOUNDARY: u8 = 1 << 3;
pub const EDGE_FLAG_UV_CUT: u8 = 1 << 4;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectOpMode {
    Replace = 0,
    Add = 1,
    Subtract = 2,
}

impl SelectOpMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Add,
            2 => Self::Subtract,
            _ => Self::Replace,
        }
    }
}

/// Interactive zero-drift Edit Mode gizmo drag session (`G` / `R` / `S`).
#[derive(Debug, Clone, Default)]
pub struct EditTransformSession {
    pub active: bool,
    pub verts: Vec<u32>,
    pub rest_positions: Vec<[f32; 3]>,
    /// The other vertices that a drag with a soft selection moved, and where each was before.
    soft_verts: Vec<u32>,
    soft_positions: Vec<[f32; 3]>,
    is_noted: Vec<bool>,
    /// The last matrix of a drag, if it moves every vertex.
    whole: Option<[f32; 16]>,
}

impl EditTransformSession {
    /// Notes where a step of a drag with a soft selection found the vertices it moved.
    pub(crate) fn note_soft(&mut self, vertex_count: usize, verts: &[u32], positions: &[[f32; 3]]) {
        if self.is_noted.is_empty() {
            self.is_noted.resize(vertex_count, false);
            for &v in &self.verts {
                self.is_noted[v as usize] = true;
            }
        }
        for (&v, &position) in verts.iter().zip(positions) {
            if !std::mem::replace(&mut self.is_noted[v as usize], true) {
                self.soft_verts.push(v);
                self.soft_positions.push(position);
            }
        }
    }

    /// The vertices that the drag moved, with their places before it.
    fn take_moved(&mut self) -> (Vec<u32>, Vec<[f32; 3]>) {
        self.is_noted.clear();
        let (mut verts, mut positions) = (std::mem::take(&mut self.verts), std::mem::take(&mut self.rest_positions));
        verts.append(&mut self.soft_verts);
        positions.append(&mut self.soft_positions);
        (verts, positions)
    }

    pub fn begin(&mut self, mesh: &Mesh) -> u32 {
        let mut verts = collect_selected_vertices(mesh.geom.vertex_count(), mesh.topo.as_ref(), &mesh.attrs);
        if verts.is_empty() {
            let vc = mesh.geom.vertex_count();
            if vc == 0 {
                self.active = false;
                self.verts.clear();
                self.rest_positions.clear();
                return 0;
            }
            verts = (0..vc as u32).collect();
        }
        self.take_moved();
        self.rest_positions.reserve(verts.len());
        for &v in &verts {
            let i = v as usize;
            self.rest_positions.push([mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]]);
        }
        self.verts = verts;
        self.whole = None;
        self.active = true;
        self.verts.len() as u32
    }

    pub fn update(&mut self, mesh: &mut Mesh, delta_mat4: &[f32; 16]) -> u32 {
        if !self.active || !delta_mat4.iter().all(|v| v.is_finite()) {
            return 0;
        }
        let vc = mesh.geom.vertex_count();
        let m = *delta_mat4;
        if self.verts.len() >= 16_384 {
            let px_p = SharedMut(mesh.geom.px.as_mut_ptr());
            let py_p = SharedMut(mesh.geom.py.as_mut_ptr());
            let pz_p = SharedMut(mesh.geom.pz.as_mut_ptr());
            let verts = &self.verts;
            let rest = &self.rest_positions;
            parallel_for(verts.len(), 4096, |s, e| {
                let (px_p, py_p, pz_p) = (&px_p, &py_p, &pz_p);
                for k in s..e {
                    let i = verts[k] as usize;
                    if i >= vc {
                        continue;
                    }
                    let rp = rest[k];
                    // SAFETY: `self.verts` contains unique vertex indices.
                    unsafe {
                        *px_p.0.add(i) = m[0] * rp[0] + m[4] * rp[1] + m[8] * rp[2] + m[12];
                        *py_p.0.add(i) = m[1] * rp[0] + m[5] * rp[1] + m[9] * rp[2] + m[13];
                        *pz_p.0.add(i) = m[2] * rp[0] + m[6] * rp[1] + m[10] * rp[2] + m[14];
                    }
                }
            });
        } else {
            for (&v, &rp) in self.verts.iter().zip(self.rest_positions.iter()) {
                let i = v as usize;
                if i >= vc { continue; }
                mesh.geom.px[i] = m[0] * rp[0] + m[4] * rp[1] + m[8] * rp[2] + m[12];
                mesh.geom.py[i] = m[1] * rp[0] + m[5] * rp[1] + m[9] * rp[2] + m[13];
                mesh.geom.pz[i] = m[2] * rp[0] + m[6] * rp[1] + m[10] * rp[2] + m[14];
            }
        }
        self.whole = (self.verts.len() == vc).then_some(*delta_mat4);
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.geom.update_touched_vertices_local(&self.verts, &mut mesh.dirty);
        self.verts.len() as u32
    }

    pub fn end(&mut self, mesh: &mut Mesh) -> bool {
        if !self.active {
            return false;
        }
        let (verts, positions) = self.take_moved();
        self.active = false;
        mesh.undo.push(UndoEntry::VertexPositionsDelta {
            label: "Transform Drag",
            verts,
            positions,
        });
        let layer = mesh.sculpt_layers.active_layer.filter(|_| mesh.sculpt_layers.is_active());
        mesh.undo.note_layer(layer);
        if let Some(matrix) = self.whole.take().filter(|_| mesh.follows_whole_moves()) {
            mesh.undo.put_extras_of_last_step(true, Box::new(MeshExtras::of(mesh)));
            mesh.follow_whole_move(&matrix);
        }
        true
    }

    pub fn cancel(&mut self, mesh: &mut Mesh) -> bool {
        if !self.active {
            return false;
        }
        let vc = mesh.geom.vertex_count();
        let (verts, positions) = self.take_moved();
        for (&v, &rp) in verts.iter().zip(&positions) {
            let i = v as usize;
            if i >= vc { continue; }
            mesh.geom.px[i] = rp[0];
            mesh.geom.py[i] = rp[1];
            mesh.geom.pz[i] = rp[2];
        }
        self.active = false;
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.geom.update_touched_vertices_local(&verts, &mut mesh.dirty);
        true
    }
}

/// Cached GPU-ready wireframe edge & flag overlay buffers for zero-copy `ditto3D` viewport rendering.
#[derive(Debug, Clone, Default)]
pub struct EditOverlayCache {
    pub edge_pairs: Vec<u32>,
    pub edge_flags: Vec<u8>,
    cached_topo_gen: u64,
    cached_attr_gen: u64,
    cached_edge_count: usize,
    uv_cuts: UvCutEdges,
    /// Names the triangles that `edge_pairs` were read from, for a mesh without a topology.
    read_from_triangles: Option<u64>,
}

impl EditOverlayCache {
    pub fn invalidate(&mut self) {
        self.cached_topo_gen = u64::MAX;
        self.cached_attr_gen = u64::MAX;
    }

    /// Rebuilds flat GPU wireframe edge pairs & flags ONLY when topology or attributes changed.
    pub fn sync(&mut self, mesh: &Mesh) {
        let tgen = mesh.dirty.topology_generation;
        let agen = mesh.dirty.attribute_generation;
        let ec = mesh.topo.as_ref().map(|t| t.live_edge_count()).unwrap_or(0);
        if self.cached_topo_gen == tgen && self.cached_attr_gen == agen && self.cached_edge_count == ec && !self.edge_pairs.is_empty() {
            return;
        }
        self.uv_cuts.sync(mesh);
        let uv_cuts = &self.uv_cuts;
        if let Some(hm) = mesh.topo.as_ref() {
            self.read_from_triangles = None;
            // Every chunk of edge slots counts its live edges first, to know where in the lists it writes.
            const SLOTS: usize = 1 << 14;
            let slots = hm.total_edge_slots();
            let live = |chunk: usize| (chunk * SLOTS..((chunk + 1) * SLOTS).min(slots)).filter(|&e| hm.edge_alive.get(e));
            let mut starts = vec![0usize; slots.div_ceil(SLOTS) + 1];
            {
                let counts = SharedMut(starts.as_mut_ptr());
                parallel_for(slots.div_ceil(SLOTS), 1, |first, last| {
                    let counts = &counts;
                    for chunk in first..last {
                        // SAFETY: every chunk writes its own count.
                        unsafe { *counts.0.add(chunk + 1) = live(chunk).count() };
                    }
                });
            }
            for chunk in 1..starts.len() {
                starts[chunk] += starts[chunk - 1];
            }
            let edges = starts.last().copied().unwrap_or(0);
            self.edge_pairs.resize(edges * 2, 0);
            self.edge_flags.resize(edges, 0);
            let (pairs, flags) = (SharedMut(self.edge_pairs.as_mut_ptr()), SharedMut(self.edge_flags.as_mut_ptr()));
            parallel_for(starts.len() - 1, 1, |first, last| {
                let (pairs, flags) = (&pairs, &flags);
                for chunk in first..last {
                    for (at, ei) in (starts[chunk]..).zip(live(chunk)) {
                        let (a, b) = (hm.edge_v0[ei], hm.edge_v1[ei]);
                        let mut f = 0u8;
                        if mesh.attrs.edge_select.get(ei) { f |= EDGE_FLAG_SELECTED; }
                        if mesh.attrs.edge_seam.get(ei) { f |= EDGE_FLAG_SEAM; }
                        if mesh.attrs.edge_sharp.get(ei) { f |= EDGE_FLAG_SHARP; }
                        if hm.edge_radial_count(ei as u32) == 1 { f |= EDGE_FLAG_BOUNDARY; }
                        if uv_cuts.contains(a, b) { f |= EDGE_FLAG_UV_CUT; }
                        // SAFETY: every chunk writes from its start up to that of the next.
                        unsafe {
                            *pairs.0.add(at * 2) = a;
                            *pairs.0.add(at * 2 + 1) = b;
                            *flags.0.add(at) = f;
                        }
                    }
                }
            });
        } else {
            // Without a topology the edges are those of the faces that the triangles were cut from.
            let triangles = Some(refresh::triangles_key(&mesh.geom));
            if self.read_from_triangles != triangles {
                let edges = mesh.geom.polygon_edges();
                self.edge_pairs.clear();
                self.edge_flags.clear();
                self.edge_pairs.reserve(edges.len() * 2);
                self.edge_flags.reserve(edges.len());
                for (a, b, boundary) in edges {
                    self.edge_pairs.extend_from_slice(&[a, b]);
                    self.edge_flags.push(if boundary { EDGE_FLAG_BOUNDARY } else { 0 });
                }
                self.read_from_triangles = triangles;
            }
            if uv_cuts.is_empty() {
                for flags in &mut self.edge_flags {
                    *flags &= EDGE_FLAG_BOUNDARY;
                }
            } else if self.edge_flags.len() >= 16_384 {
                let flags_p = SharedMut(self.edge_flags.as_mut_ptr());
                let pairs = &self.edge_pairs;
                parallel_for(self.edge_flags.len(), 8192, |s, e| {
                    let flags_p = &flags_p;
                    for i in s..e {
                        // SAFETY: disjoint range per chunk.
                        let f = unsafe { &mut *flags_p.0.add(i) };
                        let a = pairs[i * 2];
                        let b = pairs[i * 2 + 1];
                        *f = (*f & EDGE_FLAG_BOUNDARY) | if uv_cuts.contains(a, b) { EDGE_FLAG_UV_CUT } else { 0 };
                    }
                });
            } else {
                for (flags, edge) in self.edge_flags.iter_mut().zip(self.edge_pairs.chunks_exact(2)) {
                    *flags = (*flags & EDGE_FLAG_BOUNDARY) | if uv_cuts.contains(edge[0], edge[1]) { EDGE_FLAG_UV_CUT } else { 0 };
                }
            }
        }
        self.cached_topo_gen = tgen;
        self.cached_attr_gen = agen;
        self.cached_edge_count = ec;
    }
}

/// Cached seam-split 48-byte GPU surface render buffers + per-triangle material slots + cached AABB.
///
/// Unlike vertex-indexed `DmRenderView`, this preserves exact `AttrDomain::Corner` UV seams
/// (splitting vertices only where adjacent faces have different UVs) and exposes per-triangle
/// material slots for multi-material FBX/GLB assets. When only vertex positions/normals change
/// (sculpting, gizmo drag, skinning), the seam mapping is reused in O(V) without re-hashing.
#[derive(Debug, Clone, Default)]
pub struct SurfaceRenderCache {
    pub vertices: Vec<crate::zig_ffi::MoonshineVertex48>,
    pub source_verts: Vec<u32>,
    pub tri_indices: Vec<u32>,
    pub tri_material_slots: Vec<u32>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Per-render-vertex smoothing group id: vertices split ONLY by UV seams share the same group
    /// so fast geometry updates never introduce hard shading creases across smooth UV seams.
    normal_groups: Vec<u32>,
    normal_group_count: usize,
    /// Intrusive per-mesh-vertex linked list into `self.vertices` for O(touched) UV-seamed & Edit-mode updates.
    vert_to_render_head: Vec<u32>,
    vert_to_render_next: Vec<u32>,
    /// The normals of its own of every triangle corner, see [`crate::own_normals`]. Empty without any.
    own_normals: Vec<u32>,
    /// Lazy CSR adjacency for O(touched) Edit-mode split-normal recomputation (`normal_group -> tris/verts`).
    group_tri_offsets: Vec<u32>,
    group_tris: Vec<u32>,
    group_vert_offsets: Vec<u32>,
    group_verts: Vec<u32>,
    /// Coalesced render-vertex ranges modified since the last GPU VBO upload (`dirty_render_full` overrides).
    pub dirty_render_ranges: Vec<crate::dirty::DirtyRange>,
    pub dirty_render_full: bool,
    cached_geom_gen: u64,
    cached_topo_gen: u64,
    cached_attr_gen: u64,
    cached_mod_rev: u64,
    cached_tri_count: usize,
    cached_smooth_sculpt: bool,
    is_identity: bool,
    /// What a topology change altered since the buffers were last sent, when that is known exactly.
    /// `dirty_render_full` is still set for readers that send the whole buffers after such a change.
    pub patch: SurfacePatch,
    /// What a sculpt mesh with UV seams needs to follow topology changes triangle by triangle. Kept
    /// only while such changes keep coming (dynamic topology), see [`UvSeamState`].
    uv_seams: Option<UvSeamState>,
    /// Vertices moved while the creases stayed as they were, see [`Self::sync`].
    creases_kept: bool,
    /// What the corner normals in `vertices` follow from, when they are exactly those of a new copy.
    shading_key: Option<u64>,
    /// Names the triangles, their material slots and the vertices they point to. A new number stands
    /// for a new index buffer, whatever else changed.
    layout: u64,
}

/// The mesh as the seam-split copy last saw it, to find the triangles a topology change touched and
/// to give back the render vertices that nothing uses any more.
#[derive(Debug, Clone, Default)]
struct UvSeamState {
    /// The mesh's triangle indices and corner UVs at the last sync.
    src_tris: Vec<u32>,
    src_uvs: Vec<[f32; 2]>,
    /// How many triangle corners use each render vertex.
    uses: Vec<u32>,
    /// Render vertices that no corner uses. They keep their place so that no other index moves.
    free: Vec<u32>,
    /// The ones that lost their last use during the update at hand.
    released: Vec<u32>,
}

/// Triangles compared together when looking for the ones a topology change touched.
const SEAM_TRI_BLOCK: usize = 64;

/// A pointer that several threads write through, each to its own part of the slice.
struct SharedMut<T>(*mut T);
unsafe impl<T: Send> Sync for SharedMut<T> {}

/// Marks the blocks of `flags` that hold any of the given items.
fn flag_blocks(flags: &mut [bool], block: usize, item: usize) {
    if let Some(flag) = flags.get_mut(item / block) {
        *flag = true;
    }
}

/// Turns block flags into ranges of items, clipped to `len`.
fn flagged_ranges(flags: &[bool], block: usize, len: usize, out: &mut Vec<crate::dirty::DirtyRange>) -> usize {
    let mut items = 0usize;
    for (b, _) in flags.iter().enumerate().filter(|(_, flag)| **flag) {
        let start = b * block;
        let end = (start + block).min(len);
        if end > start {
            out.push(crate::dirty::DirtyRange::new(start as u32, (end - start) as u32));
            items += end - start;
        }
    }
    items
}

/// The parts of the vertex and index buffers that differ from an earlier state of the cache.
///
/// A sculpt step with dynamic topology changes a few hundred triangles of a mesh that may hold
/// millions. A reader whose buffers are in the state `from` only has to send these ranges.
#[derive(Debug, Clone, Default)]
pub struct SurfacePatch {
    /// False when the change is not known exactly: send the whole buffers.
    pub valid: bool,
    /// [`SurfaceRenderCache::signature`] of the state the ranges start from.
    pub from: [u64; 6],
    /// Signature of the state the ranges lead to. When the cache has moved on, the patch is stale.
    pub to: [u64; 6],
    /// Ranges of `vertices` that differ, in vertices.
    pub vertex_ranges: Vec<crate::dirty::DirtyRange>,
    /// Ranges of `tri_indices` that differ, in indices.
    pub index_ranges: Vec<crate::dirty::DirtyRange>,
}

impl SurfacePatch {
    /// Forgets the patch, after its reader has sent it or when it no longer describes the change.
    pub fn clear(&mut self) {
        self.valid = false;
        self.vertex_ranges.clear();
        self.index_ranges.clear();
    }
}

/// Vertices compared and copied together: 3 KiB.
const PATCH_VERTEX_BLOCK: usize = 64;
/// Indices compared and copied together: 2 KiB.
const PATCH_INDEX_BLOCK: usize = 512;

/// Joins the ranges of a patch and cuts them off at `len`: a patch nobody has sent yet may still name
/// places past the end of a buffer that shrank since.
fn settle_ranges(ranges: &mut Vec<crate::dirty::DirtyRange>, len: usize) {
    ranges.retain_mut(|r| {
        r.count = (r.end() as usize).min(len).saturating_sub(r.start as usize) as u32;
        r.count > 0
    });
    crate::dirty::DirtyTracker::coalesce_ranges(ranges);
}

/// Makes `dst` equal to `src` by writing only the blocks whose bytes differ, and adds each written
/// block to `ranges`. Returns how many elements were written. The blocks are compared on all cores.
fn copy_changed_blocks<T: Copy + Sync>(dst: &mut Vec<T>, src: &[T], block: usize, ranges: &mut Vec<crate::dirty::DirtyRange>) -> usize {
    use std::sync::atomic::{AtomicBool, Ordering};
    fn bytes<T>(part: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), std::mem::size_of_val(part)) }
    }
    let common = dst.len().min(src.len());
    let blocks = common.div_ceil(block);
    let differs: Vec<AtomicBool> = (0..blocks).map(|_| AtomicBool::new(false)).collect();
    {
        let old = &dst[..common];
        crate::pool::parallel_for(blocks, 256, |first, last| {
            for (b, flag) in differs.iter().enumerate().take(last).skip(first) {
                let start = b * block;
                let end = (start + block).min(common);
                if bytes(&old[start..end]) != bytes(&src[start..end]) {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        });
    }
    let mut written = 0usize;
    for (b, flag) in differs.iter().enumerate() {
        if flag.load(Ordering::Relaxed) {
            let start = b * block;
            let end = (start + block).min(common);
            dst[start..end].copy_from_slice(&src[start..end]);
            ranges.push(crate::dirty::DirtyRange::new(start as u32, (end - start) as u32));
            written += end - start;
        }
    }
    if src.len() > common {
        dst.extend_from_slice(&src[common..]);
        ranges.push(crate::dirty::DirtyRange::new(common as u32, (src.len() - common) as u32));
        written += src.len() - common;
    } else {
        dst.truncate(common);
    }
    written
}

/// Makes `dst` equal to `src` where the mesh marked its vertices as changed, and adds what it wrote to
/// `ranges`. Marks may cover vertices that did not change, so inside them only the blocks that differ
/// are written. Vertices past the old end of `dst` are new and written too. Returns how many it wrote.
fn copy_marked_ranges<T: Copy>(dst: &mut Vec<T>, src: &[T], marked: &[crate::dirty::DirtyRange], block: usize, ranges: &mut Vec<crate::dirty::DirtyRange>) -> usize {
    fn bytes<T>(part: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), std::mem::size_of_val(part)) }
    }
    let known = dst.len().min(src.len());
    let mut written = 0usize;
    for r in marked {
        let end = (r.end() as usize).min(known);
        let mut start = (r.start as usize).min(known);
        while start < end {
            // Blocks sit at the same places as in a whole compare, so neighbouring ranges join up.
            let stop = ((start / block + 1) * block).min(end);
            if bytes(&dst[start..stop]) != bytes(&src[start..stop]) {
                dst[start..stop].copy_from_slice(&src[start..stop]);
                ranges.push(crate::dirty::DirtyRange::new(start as u32, (stop - start) as u32));
                written += stop - start;
            }
            start = stop;
        }
    }
    dst.truncate(known);
    if src.len() > known {
        dst.extend_from_slice(&src[known..]);
        ranges.push(crate::dirty::DirtyRange::new(known as u32, (src.len() - known) as u32));
        written += src.len() - known;
    }
    written
}

/// The vertices a mesh marked as changed since its ranges were last cleared, when they are few
/// enough to be worth following one by one. Callers clear the ranges after every sync of this cache,
/// which is what brush dabs already rely on.
fn few_marked_vertices(mesh: &Mesh) -> Option<&[crate::dirty::DirtyRange]> {
    let marked = mesh.dirty.gpu_dirty_ranges();
    let total: usize = marked.iter().map(|r| r.count as usize).sum();
    (!mesh.dirty.needs_full_gpu_upload() && total * 2 < mesh.geom.vertex_count()).then_some(marked)
}

impl SurfaceRenderCache {
    pub fn invalidate(&mut self) {
        self.cached_geom_gen = u64::MAX;
        self.cached_topo_gen = u64::MAX;
        self.cached_attr_gen = u64::MAX;
        self.cached_mod_rev = u64::MAX;
        self.dirty_render_full = true;
        self.dirty_render_ranges.clear();
        self.patch.clear();
        self.uv_seams = None;
    }

    /// Names the state of the buffers. The generations only grow, so a reader that sent the buffers
    /// in a state with this signature holds exactly what the cache held then. It keeps the signature
    /// to tell whether [`Self::patch`] starts from what it last sent.
    pub fn signature(&self) -> [u64; 6] {
        [
            self.cached_geom_gen,
            self.cached_topo_gen,
            self.cached_attr_gen,
            self.cached_mod_rev,
            self.vertices.len() as u64,
            self.tri_indices.len() as u64,
        ]
    }

    /// The patch that leads from the state with signature `from` to the buffers as they are now.
    pub fn patch_from(&self, from: [u64; 6]) -> Option<&SurfacePatch> {
        (self.patch.valid && self.patch.from == from && self.patch.to == self.signature()).then_some(&self.patch)
    }

    /// Brings a one-to-one sculpt copy up to date after a topology change by writing only what differs
    /// from the mesh, and records the change in [`Self::patch`]. Returns false when the copy is not
    /// one-to-one with the mesh, so the caller rebuilds it. The caller stores the new generations and
    /// then calls [`Self::seal_patch`].
    fn patch_identity_copy(&mut self, mesh: &Mesh) -> bool {
        let one_to_one = self.is_identity
            && self.cached_smooth_sculpt
            && self.cached_topo_gen != u64::MAX
            && !self.vertices.is_empty()
            && self.normal_groups.is_empty()
            && self.vert_to_render_head.is_empty();
        if !one_to_one {
            return false;
        }
        // A patch nobody has sent yet is extended, as long as nothing else changed the buffers since.
        self.begin_patch();
        let mut vertex_ranges = std::mem::take(&mut self.patch.vertex_ranges);
        let mut index_ranges = std::mem::take(&mut self.patch.index_ranges);
        let src = &mesh.geom.moonshine_vertices[..mesh.geom.vertex_count()];
        // A dynamic topology step marks the vertices it changed. Without such marks the whole copy is
        // compared with the mesh.
        let written_verts = match few_marked_vertices(mesh) {
            Some(marked) => copy_marked_ranges(&mut self.vertices, src, marked, PATCH_VERTEX_BLOCK, &mut vertex_ranges),
            None => copy_changed_blocks(&mut self.vertices, src, PATCH_VERTEX_BLOCK, &mut vertex_ranges),
        };
        debug_assert!(self.vertices == src, "a vertex changed without being marked");
        let written_indices = copy_changed_blocks(&mut self.tri_indices, &mesh.geom.tri_indices, PATCH_INDEX_BLOCK, &mut index_ranges);
        // Derived from the topology and filled on demand.
        self.group_tri_offsets.clear();
        self.group_tris.clear();
        self.group_vert_offsets.clear();
        self.group_verts.clear();
        let vc = self.vertices.len();
        self.source_verts.truncate(vc);
        let known = self.source_verts.len();
        self.source_verts.extend(known as u32..vc as u32);
        // Past half of either buffer the ranges save nothing over sending it whole.
        if self.patch.valid && written_verts * 2 < vc.max(1) && written_indices * 2 < self.tri_indices.len().max(1) {
            settle_ranges(&mut vertex_ranges, self.vertices.len());
            settle_ranges(&mut index_ranges, self.tri_indices.len());
            self.patch.vertex_ranges = vertex_ranges;
            self.patch.index_ranges = index_ranges;
        } else {
            self.patch.clear();
        }
        true
    }

    /// Starts a patch from the buffers as they are, or goes on with one nobody has sent yet.
    fn begin_patch(&mut self) {
        let chained = self.patch.valid && self.patch.to == self.signature();
        if !chained {
            self.patch.clear();
            self.patch.valid = true;
            self.patch.from = self.signature();
        }
    }

    /// The render vertex of mesh vertex `v` with the given UV, made if there is none yet.
    fn seam_vertex(&mut self, seams: &mut UvSeamState, src: &[crate::zig_ffi::MoonshineVertex48], v: u32, uv: [f32; 2], dirty: &mut Vec<bool>) -> u32 {
        let (u_bits, v_bits) = (uv[0].to_bits(), uv[1].to_bits());
        let mut cur = self.vert_to_render_head[v as usize];
        while cur != u32::MAX {
            let rv = &self.vertices[cur as usize];
            if rv.uv0_u.to_bits() == u_bits && rv.uv0_v.to_bits() == v_bits {
                return cur;
            }
            cur = self.vert_to_render_next[cur as usize];
        }
        let mut made = src[v as usize];
        made.uv0_u = uv[0];
        made.uv0_v = uv[1];
        let id = match seams.free.pop() {
            Some(id) => {
                self.vertices[id as usize] = made;
                self.source_verts[id as usize] = v;
                self.vert_to_render_next[id as usize] = self.vert_to_render_head[v as usize];
                id
            }
            None => {
                self.vertices.push(made);
                self.source_verts.push(v);
                self.vert_to_render_next.push(self.vert_to_render_head[v as usize]);
                seams.uses.push(0);
                (self.vertices.len() - 1) as u32
            }
        };
        self.vert_to_render_head[v as usize] = id;
        if dirty.len() <= id as usize / PATCH_VERTEX_BLOCK {
            dirty.resize(id as usize / PATCH_VERTEX_BLOCK + 1, false);
        }
        flag_blocks(dirty, PATCH_VERTEX_BLOCK, id as usize);
        id
    }

    /// One corner stops using render vertex `id`. A vertex nothing uses leaves its mesh vertex's list
    /// and waits to be used again.
    fn release_seam_vertex(&mut self, seams: &mut UvSeamState, id: u32) {
        let uses = &mut seams.uses[id as usize];
        *uses -= 1;
        if *uses > 0 {
            return;
        }
        let v = self.source_verts[id as usize] as usize;
        let next = self.vert_to_render_next[id as usize];
        if self.vert_to_render_head[v] == id {
            self.vert_to_render_head[v] = next;
        } else {
            let mut cur = self.vert_to_render_head[v];
            while cur != u32::MAX {
                let after = self.vert_to_render_next[cur as usize];
                if after == id {
                    self.vert_to_render_next[cur as usize] = next;
                    break;
                }
                cur = after;
            }
        }
        self.vert_to_render_next[id as usize] = u32::MAX;
        // An unused render vertex stands as one more copy of mesh vertex 0, kept up to date like the
        // others, so that whoever reads every render vertex finds a true vertex of the mesh in each.
        self.source_verts[id as usize] = 0;
        seams.free.push(id);
        seams.released.push(id);
    }

    /// Brings the seam-split copy of a sculpt mesh up to date after a topology change by redoing only
    /// the triangles whose corners changed, and records what it wrote in [`Self::patch`]. Render
    /// vertices keep their numbers, so the rest of both buffers stays as it is. Returns false when the
    /// copy has to be rebuilt.
    fn patch_seam_copy(&mut self, mesh: &Mesh) -> bool {
        let vc = mesh.geom.vertex_count();
        let new_tris = &mesh.geom.tri_indices;
        let Some(new_uvs) = mesh.attrs.uv0_corner().filter(|uvs| uvs.len() == new_tris.len()) else {
            return false;
        };
        let src = &mesh.geom.moonshine_vertices;
        let fits = self.uv_seams.as_ref().is_some_and(|seams| {
            seams.src_tris.len() == self.tri_indices.len()
                && seams.src_uvs.len() == self.tri_indices.len()
                && seams.uses.len() == self.vertices.len()
                && self.source_verts.len() == self.vertices.len()
                && self.vert_to_render_next.len() == self.vertices.len()
        });
        if !fits || self.vertices.is_empty() || !self.normal_groups.is_empty() || src.len() < vc {
            return false;
        }
        let Some(mut seams) = self.uv_seams.take() else {
            return false;
        };
        self.begin_patch();

        let (old_len, new_len) = (seams.src_tris.len(), new_tris.len());
        let common = old_len.min(new_len);

        // Blocks of triangles whose mesh indices or corner UVs differ from the last sync, found on all cores.
        let corners = SEAM_TRI_BLOCK * 3;
        let blocks = common.div_ceil(corners);
        let differs: Vec<std::sync::atomic::AtomicBool> = (0..blocks).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        {
            let (old_tris, old_uvs) = (&seams.src_tris[..common], &seams.src_uvs[..common]);
            let same_uvs = |a: &[[f32; 2]], b: &[[f32; 2]]| a.iter().zip(b).all(|(x, y)| x[0].to_bits() == y[0].to_bits() && x[1].to_bits() == y[1].to_bits());
            crate::pool::parallel_for(blocks, 256, |first, last| {
                for (b, flag) in differs.iter().enumerate().take(last).skip(first) {
                    let (start, end) = (b * corners, ((b + 1) * corners).min(common));
                    if old_tris[start..end] != new_tris[start..end] || !same_uvs(&old_uvs[start..end], &new_uvs[start..end]) {
                        flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }

        // A mesh that was renumbered, or a copy that has gathered many unused vertices, is built anew:
        // that costs no more than redoing most triangles here, and puts neighbours side by side again,
        // which keeps later patches small.
        let changed_blocks = differs.iter().filter(|flag| flag.load(std::sync::atomic::Ordering::Relaxed)).count();
        if changed_blocks * 3 > blocks || seams.free.len() * 4 > self.vertices.len() {
            return false;
        }
        if vc > self.vert_to_render_head.len() {
            self.vert_to_render_head.resize(vc, u32::MAX);
        }

        let mut vertex_dirty = vec![false; self.vertices.len().div_ceil(PATCH_VERTEX_BLOCK)];
        let mut index_dirty = vec![false; new_len.div_ceil(PATCH_INDEX_BLOCK)];
        self.tri_indices.resize(old_len.max(new_len), 0);
        // A corner takes its new render vertex before it lets go of the old one, so a vertex both use stays.
        let mut redo_corner = |cache: &mut Self, seams: &mut UvSeamState, c: usize, had: bool| {
            let id = cache.seam_vertex(seams, src, new_tris[c], new_uvs[c], &mut vertex_dirty);
            seams.uses[id as usize] += 1;
            if had {
                let before = cache.tri_indices[c];
                cache.release_seam_vertex(seams, before);
            }
            cache.tri_indices[c] = id;
            flag_blocks(&mut index_dirty, PATCH_INDEX_BLOCK, c);
        };
        for (b, flag) in differs.iter().enumerate() {
            if !flag.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            for t in (b * SEAM_TRI_BLOCK)..((b + 1) * SEAM_TRI_BLOCK).min(common / 3) {
                let c0 = t * 3;
                let changed = (c0..c0 + 3).any(|c| {
                    seams.src_tris[c] != new_tris[c]
                        || seams.src_uvs[c][0].to_bits() != new_uvs[c][0].to_bits()
                        || seams.src_uvs[c][1].to_bits() != new_uvs[c][1].to_bits()
                });
                if changed {
                    for c in c0..c0 + 3 {
                        redo_corner(self, &mut seams, c, true);
                    }
                }
            }
            // The record of what the copy last saw follows block by block: copying all of it would
            // cost more than everything else here.
            let (start, end) = (b * corners, ((b + 1) * corners).min(common));
            seams.src_tris[start..end].copy_from_slice(&new_tris[start..end]);
            seams.src_uvs[start..end].copy_from_slice(&new_uvs[start..end]);
        }
        for c in common..new_len {
            redo_corner(self, &mut seams, c, false);
        }
        for c in new_len..old_len {
            let before = self.tri_indices[c];
            self.release_seam_vertex(&mut seams, before);
        }
        self.tri_indices.truncate(new_len);
        // Every render vertex of a mesh vertex that is gone has been let go of by now.
        self.vert_to_render_head.truncate(vc);
        seams.src_tris.truncate(common);
        seams.src_tris.extend_from_slice(&new_tris[common..]);
        seams.src_uvs.truncate(common);
        seams.src_uvs.extend_from_slice(&new_uvs[common..]);

        // Positions, normals and colours follow the mesh. The unused render vertices follow mesh
        // vertex 0.
        let n = self.vertices.len();
        vertex_dirty.resize(n.div_ceil(PATCH_VERTEX_BLOCK), false);
        let bytes = |v: &crate::zig_ffi::MoonshineVertex48| unsafe { *(v as *const crate::zig_ffi::MoonshineVertex48).cast::<[u8; 48]>() };
        if let Some(marked) = few_marked_vertices(mesh) {
            // A dynamic topology step marked the mesh vertices it changed: only their render vertices
            // are looked at.
            let mut follow = |vertices: &mut [crate::zig_ffi::MoonshineVertex48], rv: u32, from: &crate::zig_ffi::MoonshineVertex48| {
                let dst = &mut vertices[rv as usize];
                let mut want = *from;
                (want.uv0_u, want.uv0_v) = (dst.uv0_u, dst.uv0_v);
                if bytes(&want) != bytes(dst) {
                    *dst = want;
                    flag_blocks(&mut vertex_dirty, PATCH_VERTEX_BLOCK, rv as usize);
                }
            };
            let mut first_marked = false;
            for r in marked {
                first_marked |= r.start == 0 && r.count > 0;
                for vi in (r.start as usize).min(vc)..(r.end() as usize).min(vc) {
                    let mut rv = self.vert_to_render_head[vi];
                    while rv != u32::MAX {
                        follow(&mut self.vertices, rv, &src[vi]);
                        rv = self.vert_to_render_next[rv as usize];
                    }
                }
            }
            let unused = if first_marked { &seams.free } else { &seams.released };
            for &rv in unused {
                if seams.uses[rv as usize] == 0 {
                    follow(&mut self.vertices, rv, &src[0]);
                }
            }
        } else {
            // Without such marks every render vertex is compared with its mesh vertex, on all cores.
            let moved: Vec<std::sync::atomic::AtomicBool> = (0..vertex_dirty.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
            {
                let out = SharedMut(self.vertices.as_mut_ptr());
                let source_verts = &self.source_verts;
                crate::pool::parallel_for(moved.len(), 64, |first, last| {
                    let out = &out;
                    for (b, flag) in moved.iter().enumerate().take(last).skip(first) {
                        let mut any = false;
                        for r in (b * PATCH_VERTEX_BLOCK)..((b + 1) * PATCH_VERTEX_BLOCK).min(n) {
                            // Each block is written by one thread only.
                            let dst = unsafe { &mut *out.0.add(r) };
                            let mut want = src[source_verts[r] as usize];
                            want.uv0_u = dst.uv0_u;
                            want.uv0_v = dst.uv0_v;
                            if bytes(&want) != bytes(dst) {
                                *dst = want;
                                any = true;
                            }
                        }
                        if any {
                            flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
            for (dirty, moved) in vertex_dirty.iter_mut().zip(&moved) {
                *dirty |= moved.load(std::sync::atomic::Ordering::Relaxed);
            }
        }
        seams.released.clear();
        debug_assert!(
            self.vertices.iter().zip(&self.source_verts).all(|(have, &from)| {
                let mut want = src[from as usize];
                (want.uv0_u, want.uv0_v) = (have.uv0_u, have.uv0_v);
                bytes(&want) == bytes(have)
            }),
            "a vertex changed without being marked"
        );

        let mut vertex_ranges = std::mem::take(&mut self.patch.vertex_ranges);
        let mut index_ranges = std::mem::take(&mut self.patch.index_ranges);
        let written_verts = flagged_ranges(&vertex_dirty, PATCH_VERTEX_BLOCK, n, &mut vertex_ranges);
        let written_indices = flagged_ranges(&index_dirty, PATCH_INDEX_BLOCK, new_len, &mut index_ranges);
        // Past half of either buffer the ranges save nothing over sending it whole.
        if written_verts * 2 < n.max(1) && written_indices * 2 < new_len.max(1) {
            settle_ranges(&mut vertex_ranges, self.vertices.len());
            settle_ranges(&mut index_ranges, self.tri_indices.len());
            self.patch.vertex_ranges = vertex_ranges;
            self.patch.index_ranges = index_ranges;
        } else {
            self.patch.clear();
        }
        self.group_tri_offsets.clear();
        self.group_tris.clear();
        self.group_vert_offsets.clear();
        self.group_verts.clear();
        self.is_identity = false;
        self.uv_seams = Some(seams);
        true
    }

    /// Records the state a patch leads to, once the new generations are stored.
    fn seal_patch(&mut self) {
        if self.patch.valid {
            self.patch.to = self.signature();
        }
    }

    /// Syncs the GPU surface buffer, evaluating enabled `ModifierStack` entries non-destructively
    /// via per-slot incremental caching when present and snapping back cleanly when disabled/removed.
    pub fn sync_with_modifiers(&mut self, mesh: &mut Mesh) {
        if !mesh.modifiers.has_enabled() {
            if self.cached_mod_rev != 0 {
                self.invalidate();
                self.cached_mod_rev = 0;
            }
            self.sync(mesh);
            return;
        }
        // Bringing the mesh below up to date can count as a change of its own, so it comes before its
        // generations are read. Callers clear the marks of what moved after this, and this mesh is what
        // shows once the modifiers are hidden or removed.
        mesh.sync_moonshine_render_buffer();
        let mod_rev = mesh.modifiers.revision.max(1);
        let eval_ggen = mesh.dirty.geometry_generation ^ mod_rev.rotate_left(29);
        let eval_tgen = mesh.dirty.topology_generation ^ mod_rev.rotate_left(13);
        let base_agen = mesh.dirty.attribute_generation;
        let smooth_sculpt = mesh.mode == crate::MeshMode::Sculpt;
        if self.cached_mod_rev == mod_rev
            && self.cached_geom_gen == eval_ggen
            && self.cached_topo_gen == eval_tgen
            && self.cached_attr_gen == base_agen
            && self.cached_smooth_sculpt == smooth_sculpt
            && !self.vertices.is_empty()
        {
            return;
        }
        let mut stack = std::mem::take(&mut mesh.modifiers);
        let (mut eval, _) = stack.evaluate_cached(mesh);
        mesh.modifiers = stack;
        eval.mode = mesh.mode;
        eval.material_names = mesh.material_names.clone();
        eval.hidden_backs = mesh.hidden_backs.clone();
        eval.show_colors(!mesh.colors_hidden());
        // The same goes for the result. A generation raised after this would be the one of the next edit,
        // which would then look as if it was shown already.
        eval.sync_moonshine_render_buffer();
        eval.dirty.geometry_generation = eval_ggen;
        eval.dirty.topology_generation = eval_tgen;
        eval.dirty.attribute_generation = base_agen;
        self.invalidate();
        self.sync(&mut eval);
        self.cached_mod_rev = mod_rev;
    }

    /// Brings the render vertices up to date. During an edit or a drag, moved vertices keep the creases
    /// they had, which is quick. Once it is over the shading is that of a mesh built from scratch, so
    /// the same mesh always looks the same, whether it was just edited or came back from the history.
    pub fn sync(&mut self, mesh: &mut Mesh) {
        self.sync_changes(mesh);
        if self.creases_kept && !mesh.is_being_edited() {
            let settled = self.refresh_in_place(mesh, true);
            self.creases_kept = false;
            if !settled {
                // A crease opened: vertices have to be split, which readers see as a new topology.
                mesh.dirty.topology_generation = mesh.dirty.topology_generation.wrapping_add(1);
                self.sync_changes(mesh);
            }
        }
    }

    /// Makes the box as tight as the mesh.
    fn fit_bounds(&mut self, mesh: &Mesh) {
        let vc = mesh.geom.vertex_count();
        if vc == 0 {
            (self.bounds_min, self.bounds_max) = ([0.0; 3], [0.0; 3]);
            return;
        }
        let geom = &mesh.geom;
        let aabb = unsafe { crate::zig_ffi::dm_zig_compute_aabb_range(geom.px.as_ptr(), geom.py.as_ptr(), geom.pz.as_ptr(), vc) };
        self.bounds_min = [aabb.min_x, aabb.min_y, aabb.min_z];
        self.bounds_max = [aabb.max_x, aabb.max_y, aabb.max_z];
    }

    /// Names the triangles, their material slots and the vertices they point to. As long as it stays the
    /// same, a reader that sent the indices still has the right ones.
    pub fn layout(&self) -> u64 {
        self.layout
    }

    /// No two layouts of any copy share a number.
    fn renew_layout(&mut self) {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        self.layout = LAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    }

    pub(crate) fn sync_changes(&mut self, mesh: &mut Mesh) {
        mesh.sync_moonshine_render_buffer();
        let ggen = mesh.dirty.geometry_generation;
        let tgen = mesh.dirty.topology_generation;
        let agen = mesh.dirty.attribute_generation;
        let tc = mesh.geom.tri_count();
        let vc = mesh.geom.vertex_count();
        let smooth_sculpt = mesh.mode == crate::MeshMode::Sculpt;

        if self.cached_geom_gen == ggen
            && self.cached_topo_gen == tgen
            && self.cached_attr_gen == agen
            && self.cached_tri_count == tc
            && self.cached_smooth_sculpt == smooth_sculpt
            && (tc == 0 || !self.vertices.is_empty())
        {
            return;
        }

        // O(touched) fast path for smooth sculpt / mask / drag when topology & UVs are unchanged.
        let attr_only_mask_or_color = self.cached_attr_gen == agen
            || (smooth_sculpt && !mesh.dirty.flags.contains(crate::dirty::DirtyFlags::UVS));
        if self.cached_topo_gen == tgen
            && attr_only_mask_or_color
            && self.cached_tri_count == tc
            && self.cached_smooth_sculpt == smooth_sculpt
            && !self.source_verts.is_empty()
            && self.source_verts.len() == self.vertices.len()
        {
            let src_mv = &mesh.geom.moonshine_vertices;
            let dirty_ranges = mesh.dirty.gpu_dirty_ranges();
            let touched: usize = dirty_ranges.iter().map(|r| r.count as usize).sum();
            if touched > 0 && touched < vc / 2 {
                if smooth_sculpt && self.is_identity {
                    // A patch nobody has sent yet stays exact when the moved vertices are added to it:
                    // a brush dab between a dynamic topology step and the next frame.
                    let extend_patch = self.patch.valid && self.patch.to == self.signature();
                    let mut may_shrink = false;
                    for r in dirty_ranges {
                        let s = (r.start as usize).min(vc);
                        let e = (s + r.count as usize).min(vc);
                        if e <= s {
                            continue;
                        }
                        for (old, new) in self.vertices[s..e].iter().zip(&src_mv[s..e]) {
                            may_shrink |= update_bounds_for_move(
                                &mut self.bounds_min,
                                &mut self.bounds_max,
                                [old.px, old.py, old.pz],
                                [new.px, new.py, new.pz],
                            );
                        }
                        self.vertices[s..e].copy_from_slice(&src_mv[s..e]);
                        if !self.dirty_render_full {
                            self.dirty_render_ranges
                                .push(crate::dirty::DirtyRange::new(s as u32, (e - s) as u32));
                        }
                        if extend_patch {
                            self.patch.vertex_ranges.push(crate::dirty::DirtyRange::new(s as u32, (e - s) as u32));
                        }
                    }
                    if may_shrink {
                        self.fit_bounds(mesh);
                    }
                    if !self.dirty_render_full {
                        crate::dirty::DirtyTracker::coalesce_ranges(&mut self.dirty_render_ranges);
                        let dirty_total: usize = self.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
                        if dirty_total >= self.vertices.len() / 2 {
                            self.dirty_render_full = true;
                            self.dirty_render_ranges.clear();
                        }
                    }
                    self.cached_geom_gen = ggen;
                    self.cached_attr_gen = agen;
                    if extend_patch {
                        crate::dirty::DirtyTracker::coalesce_ranges(&mut self.patch.vertex_ranges);
                        self.seal_patch();
                    }
                    return;
                } else if smooth_sculpt && self.vert_to_render_head.len() == vc {
                    // As above: a brush dab is added to a patch nobody has sent yet.
                    let extend_patch = self.patch.valid && self.patch.to == self.signature();
                    // Render vertices that no triangle uses stand as copies of mesh vertex 0.
                    let unused: &[u32] = self.uv_seams.as_ref().map_or(&[], |seams| &seams.free);
                    let mut may_shrink = false;
                    for r in dirty_ranges {
                        let s = (r.start as usize).min(vc);
                        let e = (s + r.count as usize).min(vc);
                        for vi in s..e {
                            let src = src_mv[vi];
                            if vi == 0 {
                                for &rv in unused {
                                    let dst = &mut self.vertices[rv as usize];
                                    let uv = (dst.uv0_u, dst.uv0_v);
                                    *dst = src;
                                    (dst.uv0_u, dst.uv0_v) = uv;
                                    if !self.dirty_render_full {
                                        self.dirty_render_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                                    }
                                    if extend_patch {
                                        self.patch.vertex_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                                    }
                                }
                            }
                            let mut rv = self.vert_to_render_head[vi];
                            if rv != u32::MAX {
                                let old = self.vertices[rv as usize];
                                may_shrink |= update_bounds_for_move(
                                    &mut self.bounds_min,
                                    &mut self.bounds_max,
                                    [old.px, old.py, old.pz],
                                    [src.px, src.py, src.pz],
                                );
                            } else {
                                may_shrink = true;
                            }
                            while rv != u32::MAX {
                                let dst = &mut self.vertices[rv as usize];
                                dst.px = src.px;
                                dst.py = src.py;
                                dst.pz = src.pz;
                                dst.oct_normal = src.oct_normal;
                                dst.snorm8_tangent = src.snorm8_tangent;
                                dst.unorm8_color = src.unorm8_color;
                                if !self.dirty_render_full {
                                    self.dirty_render_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                                }
                                if extend_patch {
                                    self.patch.vertex_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                                }
                                rv = self.vert_to_render_next[rv as usize];
                            }
                        }
                    }
                    if may_shrink {
                        self.fit_bounds(mesh);
                    }
                    if !self.dirty_render_full {
                        crate::dirty::DirtyTracker::coalesce_ranges(&mut self.dirty_render_ranges);
                        let dirty_total: usize = self.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
                        if dirty_total >= self.vertices.len() / 2 {
                            self.dirty_render_full = true;
                            self.dirty_render_ranges.clear();
                        }
                    }
                    self.cached_geom_gen = ggen;
                    self.cached_attr_gen = agen;
                    if extend_patch {
                        crate::dirty::DirtyTracker::coalesce_ranges(&mut self.patch.vertex_ranges);
                        self.seal_patch();
                    }
                    return;
                } else if !smooth_sculpt && self.vert_to_render_head.len() == vc {
                    if self.sync_local_edit_dirty_ranges(src_mv, dirty_ranges, vc) {
                        self.fit_bounds(mesh);
                    }
                    self.creases_kept = true;
                    self.cached_geom_gen = ggen;
                    self.cached_attr_gen = agen;
                    return;
                }
            }

            self.fit_bounds(mesh);
            if smooth_sculpt {
                let n = self.vertices.len();
                if n >= 8192 {
                    let verts_p = SharedMut(self.vertices.as_mut_ptr());
                    let svs = &self.source_verts;
                    parallel_for(n, 4096, |first, last| {
                        let verts_p = &verts_p;
                        for i in first..last {
                            let s = src_mv[svs[i] as usize];
                            // SAFETY: disjoint slice per chunk.
                            let dst = unsafe { &mut *verts_p.0.add(i) };
                            dst.px = s.px;
                            dst.py = s.py;
                            dst.pz = s.pz;
                            dst.oct_normal = s.oct_normal;
                            dst.snorm8_tangent = s.snorm8_tangent;
                            dst.unorm8_color = s.unorm8_color;
                        }
                    });
                } else {
                    for (dst, &sv) in self.vertices.iter_mut().zip(self.source_verts.iter()) {
                        let s = src_mv[sv as usize];
                        dst.px = s.px;
                        dst.py = s.py;
                        dst.pz = s.pz;
                        dst.oct_normal = s.oct_normal;
                        dst.snorm8_tangent = s.snorm8_tangent;
                        dst.unorm8_color = s.unorm8_color;
                    }
                }
            } else {
                let n = self.vertices.len();
                if n >= 8192 {
                    let verts_p = SharedMut(self.vertices.as_mut_ptr());
                    let svs = &self.source_verts;
                    parallel_for(n, 4096, |first, last| {
                        let verts_p = &verts_p;
                        for i in first..last {
                            let s = src_mv[svs[i] as usize];
                            // SAFETY: disjoint slice per chunk.
                            let dst = unsafe { &mut *verts_p.0.add(i) };
                            dst.px = s.px;
                            dst.py = s.py;
                            dst.pz = s.pz;
                            dst.snorm8_tangent = s.snorm8_tangent;
                            dst.unorm8_color = s.unorm8_color;
                        }
                    });
                } else {
                    for (dst, &sv) in self.vertices.iter_mut().zip(self.source_verts.iter()) {
                        let s = src_mv[sv as usize];
                        dst.px = s.px;
                        dst.py = s.py;
                        dst.pz = s.pz;
                        dst.snorm8_tangent = s.snorm8_tangent;
                        dst.unorm8_color = s.unorm8_color;
                    }
                }
                recompute_split_normals(&mut self.vertices, &self.tri_indices, &self.own_normals, &self.normal_groups, self.normal_group_count);
                self.creases_kept = true;
            }
            self.dirty_render_full = true;
            self.dirty_render_ranges.clear();
            self.cached_geom_gen = ggen;
            self.cached_attr_gen = agen;
            return;
        }

        // A selection, new UVs, another shading or moved vertices leave the triangles alone. Many tools say that
        // the topology changed all the same, so the triangles themselves are compared.
        if tc > 0
            && !smooth_sculpt
            && !self.cached_smooth_sculpt
            && self.refresh_in_place(mesh, false)
        {
            self.fit_bounds(mesh);
            self.creases_kept = false;
            mesh.dirty.flags = crate::dirty::DirtyFlags(mesh.dirty.flags.0 & !crate::dirty::DirtyFlags::UVS.0);
            self.cached_geom_gen = ggen;
            self.cached_topo_gen = tgen;
            self.cached_attr_gen = agen;
            self.cached_tri_count = tc;
            return;
        }

        // A smooth sculpt mesh without UV seams is copied one-to-one. After a topology change, such as a
        // dynamic topology step, most of that copy is still right: write only what differs.
        let patched = tc > 0
            && smooth_sculpt
            && mesh.geom.moonshine_vertices.len() >= vc
            && if mesh.attrs.uv0_corner().is_none() { self.patch_identity_copy(mesh) } else { self.patch_seam_copy(mesh) };
        // A sculpt mesh with UV seams whose topology changes once is likely to change again (dynamic
        // topology): the rebuild below then keeps what the next change needs to be followed in place.
        let follow_seams = !patched
            && smooth_sculpt
            && self.cached_smooth_sculpt
            && self.cached_topo_gen != u64::MAX
            && !self.vert_to_render_head.is_empty()
            && self.normal_groups.is_empty();
        if !patched {
            self.uv_seams = None;
        }
        self.fit_bounds(mesh);

        self.creases_kept = false;
        // Full topology/attribute rebuild with UV-seam + 45-degree auto-smooth crease normal splitting.
        if !patched {
            self.patch.clear();
            self.vertices.clear();
            self.source_verts.clear();
            self.normal_groups.clear();
            self.normal_group_count = 0;
            self.tri_indices.clear();
            self.vert_to_render_head.clear();
            self.vert_to_render_next.clear();
            self.own_normals.clear();
            self.group_tri_offsets.clear();
            self.group_tris.clear();
            self.group_vert_offsets.clear();
            self.group_verts.clear();
            self.is_identity = false;
            self.shading_key = None;
        }
        self.tri_material_slots.clear();

        if tc > 0 {
            let src_mv = &mesh.geom.moonshine_vertices;
            let has_corner_uv = mesh.attrs.uv0_corner().is_some();
            if patched {
                // Brought up to date above.
            } else if smooth_sculpt && !has_corner_uv {
                // Direct 1:1 identity path for smooth sculpting (0 hashing, O(V) memcpy!).
                self.vertices.extend_from_slice(src_mv);
                self.source_verts.extend(0..(vc as u32));
                self.tri_indices.extend_from_slice(&mesh.geom.tri_indices);
                self.is_identity = true;
            } else if smooth_sculpt && has_corner_uv {
                // Zero-HashMap linear-array UV-seam dedup for smooth sculpt / Dyntopo:
                // skips auto-smooth normal recomputation completely (reuses src_mv smooth oct_normal)
                // and populates vert_to_render_head/next for O(touched) follow-up sculpt dabs.
                let owned_tri_uvs;
                let tri_uvs: &[[f32; 2]] = if let Some(cu) = mesh.attrs.uv0_corner().filter(|c| c.len() == tc * 3) {
                    cu
                } else {
                    owned_tri_uvs = mesh.extract_triangle_uvs();
                    &owned_tri_uvs
                };
                self.vert_to_render_head.resize(vc, u32::MAX);
                self.vertices.reserve(vc + vc / 4);
                self.source_verts.reserve(vc + vc / 4);
                self.vert_to_render_next.reserve(vc + vc / 4);
                self.tri_indices.reserve(tc * 3);
                for c in 0..(tc * 3) {
                    let vi = mesh.geom.tri_indices[c];
                    let vu = vi as usize;
                    let uv = tri_uvs[c];
                    let u_bits = uv[0].to_bits();
                    let v_bits = uv[1].to_bits();
                    let mut found = u32::MAX;
                    let mut cur = self.vert_to_render_head[vu];
                    while cur != u32::MAX {
                        let rv = &self.vertices[cur as usize];
                        if rv.uv0_u.to_bits() == u_bits && rv.uv0_v.to_bits() == v_bits {
                            found = cur;
                            break;
                        }
                        cur = self.vert_to_render_next[cur as usize];
                    }
                    let out_idx = if found != u32::MAX {
                        found
                    } else {
                        let idx = self.vertices.len() as u32;
                        let mut v = src_mv[vu];
                        v.uv0_u = uv[0];
                        v.uv0_v = uv[1];
                        self.vertices.push(v);
                        self.source_verts.push(vi);
                        self.vert_to_render_next.push(self.vert_to_render_head[vu]);
                        self.vert_to_render_head[vu] = idx;
                        idx
                    };
                    self.tri_indices.push(out_idx);
                }
                self.is_identity = self.vertices.len() == vc
                    && self.source_verts.iter().enumerate().all(|(i, &sv)| sv == i as u32);
                if follow_seams && tri_uvs.len() == mesh.geom.tri_indices.len() {
                    let mut uses = vec![0u32; self.vertices.len()];
                    for &id in &self.tri_indices {
                        uses[id as usize] += 1;
                    }
                    self.uv_seams = Some(UvSeamState {
                        src_tris: mesh.geom.tri_indices.clone(),
                        src_uvs: tri_uvs.to_vec(),
                        uses,
                        free: Vec::new(),
                        released: Vec::new(),
                    });
                    // Updates go through each mesh vertex's list of render vertices from here on.
                    self.is_identity = false;
                }
            } else {
                let owned_tri_uvs;
                let tri_uvs: &[[f32; 2]] = if !has_corner_uv {
                    &[]
                } else if let Some(cu) = mesh.attrs.uv0_corner().filter(|c| c.len() == tc * 3) {
                    cu
                } else {
                    owned_tri_uvs = mesh.extract_triangle_uvs();
                    &owned_tri_uvs
                };
                let corner_normals = edit_corner_normals(mesh);
                if !uses_vertex_normals(mesh) {
                    self.own_normals.extend_from_slice(own_normals::codes(&mesh.geom, &mesh.attrs).unwrap_or_default());
                }
                let mut groups = 0u32;
                self.vert_to_render_head.resize(vc, u32::MAX);
                self.vert_to_render_next.reserve(vc + vc / 2);
                self.vertices.reserve(vc + vc / 2);
                self.source_verts.reserve(vc + vc / 2);
                self.normal_groups.reserve(vc + vc / 2);
                self.tri_indices.reserve(tc * 3);
                for c in 0..(tc * 3) {
                    let vi = mesh.geom.tri_indices[c];
                    let uv = if has_corner_uv {
                        tri_uvs[c]
                    } else {
                        let s = src_mv[vi as usize];
                        [s.uv0_u, s.uv0_v]
                    };
                    let oct = corner_normals[c];
                    let vu = vi as usize;
                    let (u_bits, v_bits) = (uv[0].to_bits(), uv[1].to_bits());
                    // A mesh vertex has few render vertices, so looking through them is quicker than hashing.
                    let (mut found, mut group) = (u32::MAX, u32::MAX);
                    let mut cur = self.vert_to_render_head[vu];
                    while cur != u32::MAX {
                        let rv = &self.vertices[cur as usize];
                        if rv.oct_normal == oct {
                            group = self.normal_groups[cur as usize];
                            if rv.uv0_u.to_bits() == u_bits && rv.uv0_v.to_bits() == v_bits {
                                found = cur;
                                break;
                            }
                        }
                        cur = self.vert_to_render_next[cur as usize];
                    }
                    if found == u32::MAX {
                        found = self.vertices.len() as u32;
                        if group == u32::MAX {
                            group = groups;
                            groups += 1;
                        }
                        let mut v = src_mv[vu];
                        v.uv0_u = uv[0];
                        v.uv0_v = uv[1];
                        v.oct_normal = oct;
                        self.vertices.push(v);
                        self.source_verts.push(vi);
                        self.normal_groups.push(group);
                        self.vert_to_render_next.push(self.vert_to_render_head[vu]);
                        self.vert_to_render_head[vu] = found;
                    }
                    self.tri_indices.push(found);
                }
                self.normal_group_count = groups as usize;
                self.shading_key = refresh::shading_key(mesh);
                self.is_identity = self.vertices.len() == vc
                    && self.source_verts.iter().enumerate().all(|(i, &sv)| sv == i as u32);
            }

            self.tri_material_slots = refresh::material_slots(mesh);
        }
        self.renew_layout();

        self.dirty_render_full = true;
        self.dirty_render_ranges.clear();
        mesh.dirty.flags = crate::dirty::DirtyFlags(
            mesh.dirty.flags.0 & !crate::dirty::DirtyFlags::UVS.0,
        );
        self.cached_geom_gen = ggen;
        self.cached_topo_gen = tgen;
        self.cached_attr_gen = agen;
        self.cached_tri_count = tc;
        self.cached_smooth_sculpt = smooth_sculpt;
        self.seal_patch();
    }

    fn ensure_split_normal_csr(&mut self) {
        let n = self.vertices.len();
        let use_groups = self.normal_groups.len() == n && self.normal_group_count > 0;
        let gcount = if use_groups { self.normal_group_count } else { n };
        if self.group_tri_offsets.len() == gcount + 1 && self.group_vert_offsets.len() == gcount + 1 {
            return;
        }
        let mut v_counts = vec![0u32; gcount];
        for i in 0..n {
            let g = if use_groups { self.normal_groups[i] as usize } else { i };
            if g < gcount {
                v_counts[g] += 1;
            }
        }
        self.group_vert_offsets.clear();
        self.group_vert_offsets.reserve(gcount + 1);
        let mut sum = 0u32;
        for &c in &v_counts {
            self.group_vert_offsets.push(sum);
            sum += c;
        }
        self.group_vert_offsets.push(sum);
        self.group_verts.resize(sum as usize, 0);
        let mut v_cur = self.group_vert_offsets[..gcount].to_vec();
        for i in 0..n {
            let g = if use_groups { self.normal_groups[i] as usize } else { i };
            if g < gcount {
                self.group_verts[v_cur[g] as usize] = i as u32;
                v_cur[g] += 1;
            }
        }

        let mut t_counts = vec![0u32; gcount];
        for tri in self.tri_indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            for idx in [i0, i1, i2] {
                let g = if use_groups { self.normal_groups[idx] as usize } else { idx };
                if g < gcount {
                    t_counts[g] += 1;
                }
            }
        }
        self.group_tri_offsets.clear();
        self.group_tri_offsets.reserve(gcount + 1);
        let mut t_sum = 0u32;
        for &c in &t_counts {
            self.group_tri_offsets.push(t_sum);
            t_sum += c;
        }
        self.group_tri_offsets.push(t_sum);
        self.group_tris.resize(t_sum as usize, 0);
        let mut t_cur = self.group_tri_offsets[..gcount].to_vec();
        for (ti, tri) in self.tri_indices.chunks_exact(3).enumerate() {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            for idx in [i0, i1, i2] {
                let g = if use_groups { self.normal_groups[idx] as usize } else { idx };
                if g < gcount {
                    self.group_tris[t_cur[g] as usize] = ti as u32;
                    t_cur[g] += 1;
                }
            }
        }
    }

    fn sync_local_edit_dirty_ranges(
        &mut self,
        src_mv: &[crate::zig_ffi::MoonshineVertex48],
        dirty_ranges: &[crate::dirty::DirtyRange],
        vc: usize,
    ) -> bool {
        let n = self.vertices.len();
        let use_groups = self.normal_groups.len() == n && self.normal_group_count > 0;
        let gcount = if use_groups { self.normal_group_count } else { n };
        let mut touched_groups: Vec<u32> = Vec::new();
        let mut may_shrink = false;
        for r in dirty_ranges {
            let s = (r.start as usize).min(vc);
            let e = (s + r.count as usize).min(vc);
            for vi in s..e {
                let src = src_mv[vi];
                let mut rv = self.vert_to_render_head[vi];
                if rv != u32::MAX {
                    let old = self.vertices[rv as usize];
                    may_shrink |= update_bounds_for_move(
                        &mut self.bounds_min,
                        &mut self.bounds_max,
                        [old.px, old.py, old.pz],
                        [src.px, src.py, src.pz],
                    );
                } else {
                    may_shrink = true;
                }
                while rv != u32::MAX {
                    let rvu = rv as usize;
                    let dst = &mut self.vertices[rvu];
                    let pos_changed = dst.px.to_bits() != src.px.to_bits()
                        || dst.py.to_bits() != src.py.to_bits()
                        || dst.pz.to_bits() != src.pz.to_bits();
                    let attr_changed = dst.snorm8_tangent != src.snorm8_tangent
                        || dst.unorm8_color != src.unorm8_color;
                    if pos_changed || attr_changed {
                        dst.px = src.px;
                        dst.py = src.py;
                        dst.pz = src.pz;
                        dst.snorm8_tangent = src.snorm8_tangent;
                        dst.unorm8_color = src.unorm8_color;
                        if !self.dirty_render_full {
                            self.dirty_render_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                        }
                        if pos_changed {
                            let g = if use_groups { self.normal_groups[rvu] } else { rv };
                            if (g as usize) < gcount {
                                touched_groups.push(g);
                            }
                        }
                    }
                    rv = self.vert_to_render_next[rvu];
                }
            }
        }
        touched_groups.sort_unstable();
        touched_groups.dedup();
        self.ensure_split_normal_csr();

        let mut affected_groups: Vec<u32> = Vec::with_capacity(touched_groups.len() * 4);
        for &g in &touched_groups {
            let gu = g as usize;
            let ts = self.group_tri_offsets[gu] as usize;
            let te = self.group_tri_offsets[gu + 1] as usize;
            for &ti in &self.group_tris[ts..te] {
                let b = (ti as usize) * 3;
                for k in 0..3 {
                    let rvu = self.tri_indices[b + k] as usize;
                    if rvu < n {
                        let g2 = if use_groups { self.normal_groups[rvu] } else { rvu as u32 };
                        if (g2 as usize) < gcount {
                            affected_groups.push(g2);
                        }
                    }
                }
            }
        }
        affected_groups.sort_unstable();
        affected_groups.dedup();

        for &g in &affected_groups {
            let gu = g as usize;
            let ts = self.group_tri_offsets[gu] as usize;
            let te = self.group_tri_offsets[gu + 1] as usize;
            let mut ax = 0.0f32;
            let mut ay = 0.0f32;
            let mut az = 0.0f32;
            for &ti in &self.group_tris[ts..te] {
                let b = (ti as usize) * 3;
                let v0 = self.vertices[self.tri_indices[b] as usize];
                let v1 = self.vertices[self.tri_indices[b + 1] as usize];
                let v2 = self.vertices[self.tri_indices[b + 2] as usize];
                if !self.own_normals.is_empty() {
                    let corner = (0..3).find(|&k| {
                        let rv = self.tri_indices[b + k];
                        g == if use_groups { self.normal_groups[rv as usize] } else { rv }
                    });
                    let own = corner.and_then(|k| own_corner_normal(&self.own_normals, b, k, [v0, v1, v2]));
                    if let Some([x, y, z]) = own {
                        (ax, ay, az) = (ax + x, ay + y, az + z);
                        continue;
                    }
                }
                let e1x = v1.px - v0.px;
                let e1y = v1.py - v0.py;
                let e1z = v1.pz - v0.pz;
                let e2x = v2.px - v0.px;
                let e2y = v2.py - v0.py;
                let e2z = v2.pz - v0.pz;
                ax += e1y * e2z - e1z * e2y;
                ay += e1z * e2x - e1x * e2z;
                az += e1x * e2y - e1y * e2x;
            }
            let len = (ax * ax + ay * ay + az * az).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                let oct = pack_oct_normal(ax * inv, ay * inv, az * inv);
                let vs = self.group_vert_offsets[gu] as usize;
                let ve = self.group_vert_offsets[gu + 1] as usize;
                for &rv in &self.group_verts[vs..ve] {
                    self.vertices[rv as usize].oct_normal = oct;
                    if !self.dirty_render_full {
                        self.dirty_render_ranges.push(crate::dirty::DirtyRange::new(rv, 1));
                    }
                }
            }
        }

        if !self.dirty_render_full {
            crate::dirty::DirtyTracker::coalesce_ranges(&mut self.dirty_render_ranges);
            let dirty_total: usize = self.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
            if dirty_total >= n / 2 {
                self.dirty_render_full = true;
                self.dirty_render_ranges.clear();
            }
        }
        may_shrink
    }
}

#[inline]
fn update_bounds_for_move(
    bounds_min: &mut [f32; 3],
    bounds_max: &mut [f32; 3],
    old_p: [f32; 3],
    new_p: [f32; 3],
) -> bool {
    let mut may_shrink = false;
    for k in 0..3 {
        if (old_p[k] <= bounds_min[k] && new_p[k] > bounds_min[k])
            || (old_p[k] >= bounds_max[k] && new_p[k] < bounds_max[k])
        {
            may_shrink = true;
        }
        bounds_min[k] = bounds_min[k].min(new_p[k]);
        bounds_max[k] = bounds_max[k].max(new_p[k]);
    }
    may_shrink
}

#[inline]
fn pack_oct_normal(nx: f32, ny: f32, nz: f32) -> u32 {
    // Y-fold octahedral encoding bit-compatible with `zig/math.zig::packOctahedral` and `moonshine.render.MeshData`.
    let sum = nx.abs() + ny.abs() + nz.abs();
    if sum <= 1e-8 {
        return 0;
    }
    let inv_s = 1.0 / sum;
    let mut ox = nx * inv_s;
    let mut oz = nz * inv_s;
    if ny * inv_s < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sz = if oz >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oz.abs()) * sx;
        let tz = (1.0 - ox.abs()) * sz;
        ox = tx;
        oz = tz;
    }
    let ix = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let iz = (oz.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    (ix as u16 as u32) | ((iz as u16 as u32) << 16)
}

/// Computes per-corner octahedral normals with configurable crease cosine threshold using flat CSR adjacency.
#[allow(clippy::too_many_arguments)]
fn compute_auto_smooth_corner_normals(
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    tri_indices: &[u32],
    tri_to_face: &[u32],
    face_smooth: Option<&[u32]>,
    existing_adj: Option<&VertexAdjacency>,
    vc: usize,
    crease_cos: f32,
) -> Vec<u32> {
    let tc = tri_indices.len() / 3;
    let mut tri_unit = vec![[0.0f32; 3]; tc];
    let mut tri_area_n = vec![[0.0f32; 3]; tc];
    {
        let (units, areas) = (SharedMut(tri_unit.as_mut_ptr()), SharedMut(tri_area_n.as_mut_ptr()));
        parallel_for(tc, 4096, |first, last| {
            let (units, areas) = (&units, &areas);
            for t in first..last {
                let [i0, i1, i2] = [0, 1, 2].map(|k| tri_indices[t * 3 + k] as usize);
                if i0 >= vc || i1 >= vc || i2 >= vc {
                    continue;
                }
                let e1x = px[i1] - px[i0];
                let e1y = py[i1] - py[i0];
                let e1z = pz[i1] - pz[i0];
                let e2x = px[i2] - px[i0];
                let e2y = py[i2] - py[i0];
                let e2z = pz[i2] - pz[i0];
                let cx = e1y * e2z - e1z * e2y;
                let cy = e1z * e2x - e1x * e2z;
                let cz = e1x * e2y - e1y * e2x;
                let len = (cx * cx + cy * cy + cz * cz).sqrt();
                // SAFETY: every triangle belongs to one chunk.
                unsafe {
                    *areas.0.add(t) = [cx, cy, cz];
                    if len > 1e-12 {
                        let inv = 1.0 / len;
                        *units.0.add(t) = [cx * inv, cy * inv, cz * inv];
                    }
                }
            }
        });
    }
    let faces = tri_to_face.iter().take(tc).max().map_or(0, |&f| f as usize + 1);
    let mut face_tri_counts = vec![0u32; faces];
    let mut face_accum_n: Vec<[f32; 3]> = Vec::new();
    let is_whole = |t: usize| (0..3).all(|k| (tri_indices[t * 3 + k] as usize) < vc);
    for (t, &f) in tri_to_face.iter().take(tc).enumerate() {
        face_tri_counts[f as usize] += u32::from(is_whole(t));
    }
    if face_tri_counts.iter().any(|&count| count > 1) {
        face_accum_n.resize(faces, [0.0; 3]);
        for (t, &f) in tri_to_face.iter().take(tc).enumerate().filter(|&(t, _)| is_whole(t)) {
            face_accum_n[f as usize].iter_mut().zip(tri_area_n[t]).for_each(|(sum, n)| *sum += n);
        }
    }
    // Triangles sharing a single quad or n-gon face (`face_tri_counts[f] > 1`) use the face's unified Newell normal
    // so quads and dissolved n-gons shade cleanly as one planar face instead of creased internal diagonals.
    if !face_accum_n.is_empty() {
        for f in 0..faces {
            if face_tri_counts[f] > 1 {
                let fn_acc = face_accum_n[f];
                let flen = (fn_acc[0] * fn_acc[0] + fn_acc[1] * fn_acc[1] + fn_acc[2] * fn_acc[2]).sqrt();
                if flen > 1e-12 {
                    let inv = 1.0 / flen;
                    face_accum_n[f] = [fn_acc[0] * inv, fn_acc[1] * inv, fn_acc[2] * inv];
                } else {
                    face_tri_counts[f] = 0;
                }
            }
        }
        let unit_p = SharedMut(tri_unit.as_mut_ptr());
        let ftc = &face_tri_counts;
        let fnorm = &face_accum_n;
        parallel_for(tc, 8192, |first, last| {
            let unit_p = &unit_p;
            for t in first..last {
                if let Some(&fid) = tri_to_face.get(t) {
                    let f = fid as usize;
                    if ftc[f] > 1 {
                        // SAFETY: disjoint range per chunk.
                        unsafe { *unit_p.0.add(t) = fnorm[f] };
                    }
                }
            }
        });
    }

    let mut owned_around;
    let around: &VertexAdjacency = if let Some(adj) = existing_adj.filter(|a| a.vert_tris_valid && a.vert_tri_offsets.len() == vc + 1) {
        adj
    } else {
        owned_around = VertexAdjacency::default();
        owned_around.rebuild_vert_tris(vc, tri_indices);
        &owned_around
    };
    let (offsets, csr_tris) = (&around.vert_tri_offsets, &around.vert_tris);

    let mut out = vec![0u32; tc * 3];
    let out_at = out.as_mut_ptr() as usize;
    crate::pool::parallel_for(tc, 4096, |first, last| for t in first..last {
        // Every triangle writes its own three corners only.
        let out = unsafe { std::slice::from_raw_parts_mut((out_at as *mut u32).add(t * 3), 3) };
        let fn_t = tri_unit[t];
        let is_flat = face_smooth
            .map(|fs| {
                let f = tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                f < fs.len() && fs[f] == 0
            })
            .unwrap_or(false);
        if is_flat || crease_cos > 1.0 {
            let flat_oct = pack_oct_normal(fn_t[0], fn_t[1], fn_t[2]);
            out[0] = flat_oct;
            out[1] = flat_oct;
            out[2] = flat_oct;
            continue;
        }
        for k in 0..3 {
            let c = t * 3 + k;
            let vi = tri_indices[c] as usize;
            if vi >= vc {
                continue;
            }
            let start = offsets[vi] as usize;
            let end = offsets[vi + 1] as usize;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut sz = 0.0f32;
            for &ot in &csr_tris[start..end] {
                let ot_idx = ot as usize;
                let on = tri_unit[ot_idx];
                let dot = fn_t[0] * on[0] + fn_t[1] * on[1] + fn_t[2] * on[2];
                if dot >= crease_cos {
                    let an = tri_area_n[ot_idx];
                    sx += an[0];
                    sy += an[1];
                    sz += an[2];
                }
            }
            let len = (sx * sx + sy * sy + sz * sz).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                out[k] = pack_oct_normal(sx * inv, sy * inv, sz * inv);
            } else {
                out[k] = pack_oct_normal(fn_t[0], fn_t[1], fn_t[2]);
            }
        }
    });
    out
}

/// The normal of its own of corner `k` of the triangle whose corners start at `first`, as long as twice its area.
#[inline]
fn own_corner_normal(own_normals: &[u32], first: usize, k: usize, tri: [crate::zig_ffi::MoonshineVertex48; 3]) -> Option<[f32; 3]> {
    let code = *own_normals.get(first + k)?;
    own_normals::weighted_normal(code, [0, 1, 2].map(|step| tri[(k + step) % 3]).map(|v| [v.px, v.py, v.pz]))
}

pub(crate) fn unpack_oct_normal(packed: u32) -> [f32; 3] {
    let part = |bits: u32| f32::from(bits as u16 as i16) / 32767.0;
    let (mut x, mut z) = (part(packed), part(packed >> 16));
    let y = 1.0 - x.abs() - z.abs();
    if y < 0.0 {
        (x, z) = ((1.0 - z.abs()).copysign(x), (1.0 - x.abs()).copysign(z));
    }
    let length = (x * x + y * y + z * z).sqrt();
    [x, y, z].map(|c| c / length)
}

impl Mesh {
    /// The unit normal of every triangle corner as the mesh is shaded outside sculpt mode.
    pub fn shown_corner_normals(&self) -> Vec<[f32; 3]> {
        edit_corner_normals(self).into_iter().map(unpack_oct_normal).collect()
    }
}

/// Whether the shading takes the normals of the vertices as they are.
fn uses_vertex_normals(mesh: &Mesh) -> bool {
    let set = mesh.attrs.get_u32(crate::attr::AttrDomain::Mesh, "use_custom_normals").and_then(|c| c.first().copied()).unwrap_or(0) != 0;
    set && mesh.geom.nx.len() >= mesh.geom.vertex_count()
}

/// The packed normal of every triangle corner of a mesh outside sculpt mode.
fn edit_corner_normals(mesh: &Mesh) -> Vec<u32> {
    use crate::attr::AttrDomain;
    let geom = &mesh.geom;
    let vc = geom.vertex_count();
    if uses_vertex_normals(mesh) {
        let mut vert_oct: Vec<u32> = Vec::with_capacity(vc);
        // SAFETY: every index `0..vc` is initialized below before read.
        unsafe { vert_oct.set_len(vc) };
        if vc >= 4096 {
            let vo = SharedMut(vert_oct.as_mut_ptr());
            let (nx, ny, nz) = (&geom.nx, &geom.ny, &geom.nz);
            parallel_for(vc, 4096, |first, last| {
                let vo = &vo;
                for vi in first..last {
                    // SAFETY: disjoint range per chunk.
                    unsafe { *vo.0.add(vi) = pack_oct_normal(nx[vi], ny[vi], nz[vi]) };
                }
            });
        } else {
            for vi in 0..vc {
                vert_oct[vi] = pack_oct_normal(geom.nx[vi], geom.ny[vi], geom.nz[vi]);
            }
        }
        let fallback = pack_oct_normal(0.0, 1.0, 0.0);
        let cn = geom.tri_indices.len();
        let mut out: Vec<u32> = Vec::with_capacity(cn);
        // SAFETY: every index `0..cn` is initialized below before read.
        unsafe { out.set_len(cn) };
        if cn >= 16_384 {
            let out_p = SharedMut(out.as_mut_ptr());
            let tris = &geom.tri_indices;
            let vo = &vert_oct;
            parallel_for(cn, 8192, |first, last| {
                let out_p = &out_p;
                for c in first..last {
                    let vi = tris[c] as usize;
                    let packed = if vi < vc { vo[vi] } else { fallback };
                    // SAFETY: disjoint range per chunk.
                    unsafe { *out_p.0.add(c) = packed };
                }
            });
        } else {
            for (c, &v) in geom.tri_indices.iter().enumerate() {
                let vi = v as usize;
                out[c] = if vi < vc { vert_oct[vi] } else { fallback };
            }
        }
        return out;
    }
    let crease_cos = mesh
        .attrs
        .get_f32(AttrDomain::Mesh, "auto_smooth_cos")
        .and_then(|c| c.first().copied())
        .unwrap_or(0.70710678);
    let face_smooth = mesh.attrs.get_u32(AttrDomain::Face, "face_smooth");
    let own = own_normals::read(geom, &mesh.attrs);
    let packed = |n: &[f32; 3]| (*n != [0.0; 3]).then(|| pack_oct_normal(n[0], n[1], n[2]));
    if let Some(all) = own.as_ref().and_then(|own| own.iter().map(packed).collect()) {
        return all;
    }
    let mut shaded = compute_auto_smooth_corner_normals(
        &geom.px,
        &geom.py,
        &geom.pz,
        &geom.tri_indices,
        &geom.tri_to_face,
        face_smooth,
        Some(&geom.adjacency),
        vc,
        crease_cos,
    );
    for (shaded, own) in shaded.iter_mut().zip(own.iter().flatten()) {
        *shaded = packed(own).unwrap_or(*shaded);
    }
    shaded
}

/// Fast O(V + T) normal recomputation preserving hard auto-smooth creases while keeping smooth UV seams welded.
fn recompute_split_normals(
    verts: &mut [crate::zig_ffi::MoonshineVertex48],
    tri_indices: &[u32],
    own_normals: &[u32],
    normal_groups: &[u32],
    group_count: usize,
) {
    let n = verts.len();
    let use_groups = normal_groups.len() == n && group_count > 0;
    let accum_len = if use_groups { group_count } else { n };
    let mut accum = vec![[0.0f32; 3]; accum_len];
    for (t, tri) in tri_indices.chunks_exact(3).enumerate() {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let v0 = verts[i0];
        let v1 = verts[i1];
        let v2 = verts[i2];
        let e1x = v1.px - v0.px;
        let e1y = v1.py - v0.py;
        let e1z = v1.pz - v0.pz;
        let e2x = v2.px - v0.px;
        let e2y = v2.py - v0.py;
        let e2z = v2.pz - v0.pz;
        let cx = e1y * e2z - e1z * e2y;
        let cy = e1z * e2x - e1x * e2z;
        let cz = e1x * e2y - e1y * e2x;
        for (k, idx) in [i0, i1, i2].into_iter().enumerate() {
            let g = if use_groups { normal_groups[idx] as usize } else { idx };
            if g < accum_len {
                let [x, y, z] = own_corner_normal(own_normals, t * 3, k, [v0, v1, v2]).unwrap_or([cx, cy, cz]);
                accum[g][0] += x;
                accum[g][1] += y;
                accum[g][2] += z;
            }
        }
    }
    if n >= 8192 {
        let verts_p = SharedMut(verts.as_mut_ptr());
        let max_g = accum_len - 1;
        parallel_for(n, 4096, |first, last| {
            let verts_p = &verts_p;
            for i in first..last {
                let g = if use_groups { normal_groups[i] as usize } else { i };
                let a = accum[g.min(max_g)];
                let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                if len > 1e-12 {
                    let inv = 1.0 / len;
                    // SAFETY: disjoint range per chunk.
                    unsafe { (*verts_p.0.add(i)).oct_normal = pack_oct_normal(a[0] * inv, a[1] * inv, a[2] * inv) };
                }
            }
        });
    } else {
        for (i, v) in verts.iter_mut().enumerate() {
            let g = if use_groups { normal_groups[i] as usize } else { i };
            let a = accum[g.min(accum_len - 1)];
            let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if len > 1e-12 {
                let inv = 1.0 / len;
                v.oct_normal = pack_oct_normal(a[0] * inv, a[1] * inv, a[2] * inv);
            }
        }
    }
}

/// Cached seam-clean 2D UV wireframe edge pairs `(u0, v0, u1, v1)` for the 2D UV editor.
///
/// Uses `AttrDomain::Corner` UVs directly around each polygon face so seam boundaries never
/// stretch across the UV tile.
#[derive(Debug, Clone, Default)]
pub struct UvOverlayCache {
    /// Flat `[u0, v0, u1, v1, ...]` (`edge_count * 4` floats).
    pub uv_edge_pairs: Vec<f32>,
    /// Per-segment flag byte (`EDGE_FLAG_*`).
    pub uv_edge_flags: Vec<u8>,
    cached_topo_gen: u64,
    cached_attr_gen: u64,
    uv_cuts: UvCutEdges,
    links: uv_elements::CornerEdges,
}

impl UvOverlayCache {
    pub fn invalidate(&mut self) {
        self.cached_topo_gen = u64::MAX;
        self.cached_attr_gen = u64::MAX;
    }

    pub fn sync(&mut self, mesh: &Mesh) {
        let tgen = mesh.dirty.topology_generation;
        let agen = mesh.dirty.attribute_generation;
        if self.cached_topo_gen == tgen && self.cached_attr_gen == agen && !self.uv_edge_pairs.is_empty() {
            return;
        }
        self.uv_edge_pairs.clear();
        self.uv_edge_flags.clear();

        let corner_uvs = mesh.attrs.uv0_corner();
        let vert_uvs = mesh.attrs.uv0_vertex();
        if corner_uvs.is_none() && vert_uvs.is_none() {
            self.cached_topo_gen = tgen;
            self.cached_attr_gen = agen;
            return;
        }

        let tc = mesh.geom.tri_count();
        self.uv_cuts.sync(mesh);
        let uv_cuts = &self.uv_cuts;
        let use_tri_corner = corner_uvs.is_some_and(|c| c.len() == tc * 3) || mesh.topo.is_none();
        if use_tri_corner {
            let owned_tri_uvs;
            let tri_uvs: &[[f32; 2]] = if let Some(cu) = corner_uvs.filter(|c| c.len() == tc * 3) {
                cu
            } else {
                owned_tri_uvs = mesh.extract_triangle_uvs();
                &owned_tri_uvs
            };
            self.links.sync(mesh);
            let links = &self.links;
            let triangles = &mesh.geom.tri_indices;
            let flags_of = |c: usize| {
                let mut fl = 0u8;
                if uv_cuts.contains(triangles[c], triangles[uv_elements::next_corner(c)]) { fl |= EDGE_FLAG_UV_CUT; }
                if links.rim[c] { fl |= EDGE_FLAG_BOUNDARY; }
                if mesh.topo.is_some() {
                    let ei = links.edge[c] as usize;
                    if mesh.attrs.edge_seam.get(ei) { fl |= EDGE_FLAG_SEAM; }
                    if mesh.attrs.edge_sharp.get(ei) { fl |= EDGE_FLAG_SHARP; }
                }
                fl
            };
            // Both sides of a seam are given, so that they can be told from an edge that is cut.
            let repeats = |flags: u8| flags & (EDGE_FLAG_SEAM | EDGE_FLAG_UV_CUT) != 0;
            (self.uv_edge_pairs, self.uv_edge_flags) = uv_elements::uv_lines(mesh, links, tri_uvs, flags_of, repeats);
        } else if let Some(hm) = mesh.topo.as_ref() {
            let fc = hm.live_face_count();
            self.uv_edge_pairs.reserve(fc * 16);
            self.uv_edge_flags.reserve(fc * 4);
            for f in hm.face_alive.iter_ones() {
                let start = hm.face_first_he[f as usize];
                if start == crate::topology::NONE {
                    continue;
                }
                let mut he = start;
                let mut guard = 0usize;
                loop {
                    let next = hm.he_next[he as usize];
                    let uv0 = corner_uvs
                        .and_then(|c| c.get(he as usize).copied())
                        .or_else(|| vert_uvs.and_then(|v| v.get(hm.he_origin[he as usize] as usize).copied()))
                        .unwrap_or([0.0, 0.0]);
                    let uv1 = corner_uvs
                        .and_then(|c| c.get(next as usize).copied())
                        .or_else(|| vert_uvs.and_then(|v| v.get(hm.he_origin[next as usize] as usize).copied()))
                        .unwrap_or([0.0, 0.0]);
                    self.uv_edge_pairs.extend_from_slice(&[uv0[0], uv0[1], uv1[0], uv1[1]]);
                    let va = hm.he_origin[he as usize] as usize;
                    let vb = hm.he_origin[next as usize] as usize;
                    let e = hm.he_edge[he as usize];
                    let mut fl = if mesh.attrs.face_select.get(f as usize)
                        || (mesh.attrs.vert_select.get(va) && mesh.attrs.vert_select.get(vb))
                    {
                        EDGE_FLAG_SELECTED
                    } else {
                        0u8
                    };
                    if e != crate::topology::NONE {
                        let ei = e as usize;
                        if mesh.attrs.edge_select.get(ei) { fl |= EDGE_FLAG_SELECTED; }
                        if mesh.attrs.edge_seam.get(ei) { fl |= EDGE_FLAG_SEAM; }
                        if mesh.attrs.edge_sharp.get(ei) { fl |= EDGE_FLAG_SHARP; }
                        if hm.edge_radial_count(e) == 1 { fl |= EDGE_FLAG_BOUNDARY; }
                    }
                    if uv_cuts.contains(va as u32, vb as u32) { fl |= EDGE_FLAG_UV_CUT; }
                    self.uv_edge_flags.push(fl);
                    he = next;
                    guard += 1;
                    if he == start || he == crate::topology::NONE || guard > 1024 {
                        break;
                    }
                }
            }
        }
        self.cached_topo_gen = tgen;
        self.cached_attr_gen = agen;
    }
}

/// Pre-projects all mesh vertices through `mvp`, storing `[0.0; 4]` for vertices behind/outside clip Z.
/// Valid projected points always have `w > 1e-6`, so `p[3] > 0.0` is an exact validity check.
fn project_vertices_clip_w(geom: &crate::geometry::GeometryStore, mvp: &[f32; 16]) -> Vec<[f32; 4]> {
    let vc = geom.vertex_count();
    let mut out = vec![[0.0f32; 4]; vc];
    if vc >= 4096 {
        let out_p = SharedMut(out.as_mut_ptr());
        let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
        parallel_for(vc, 4096, |s, e| {
            let out_p = &out_p;
            for v in s..e {
                if let Some(p) = project_clip_w(mvp, [px[v], py[v], pz[v]]) {
                    // SAFETY: disjoint range per chunk.
                    unsafe { *out_p.0.add(v) = p };
                }
            }
        });
    } else {
        for v in 0..vc {
            if let Some(p) = project_clip_w(mvp, [geom.px[v], geom.py[v], geom.pz[v]]) {
                out[v] = p;
            }
        }
    }
    out
}

/// Where a view asks what lies under it: its matrix through a mesh's own, a place and how far from it still counts, in NDC.
/// The view is `aspect` times as wide as high, or 1 to measure across as up and down.
struct PickView {
    mvp: [f32; 16],
    inverse: Option<[f32; 16]>,
    at: [f32; 2],
    reach: f32,
    aspect: f32,
}

impl PickView {
    fn of(mesh: &Mesh, view_proj: &[f32; 16], at: [f32; 2], reach: f32, aspect: f32) -> Option<Self> {
        let finite = view_proj.iter().chain(&at).chain([&reach, &aspect]).all(|v| v.is_finite());
        if !finite || reach <= 0.0 || aspect <= 0.0 {
            return None;
        }
        let mvp = mul_mat4(view_proj, &mesh.transform);
        Some(Self { mvp, inverse: invert_mat4(&mvp), at, reach, aspect })
    }

    /// The squared distance of a projected point, or None out of reach.
    #[inline]
    fn miss2(&self, x: f32, y: f32) -> Option<f32> {
        let dx = (x - self.at[0]) * self.aspect;
        let dy = y - self.at[1];
        let d2 = dx * dx + dy * dy;
        (d2 <= self.reach * self.reach).then_some(d2)
    }

    /// Whether the mesh covers `pos`, which shows at `ndc`, with a triangle that `spares` doesn't let pass.
    fn covers(&self, mesh: &Mesh, ndc: [f32; 2], pos: [f32; 3], slack: impl Fn(f32) -> f32, spares: impl Fn([usize; 3]) -> bool) -> bool {
        let Some(inv) = self.inverse.as_ref().filter(|_| mesh.ray_bvh.is_valid()) else { return false; };
        let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
        let d = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let eps = slack(dist);
        if dist <= eps {
            return false;
        }
        let dir = [d[0] / dist, d[1] / dist, d[2] / dist];
        mesh.raycast_shown(eye, dir, dist - eps).is_some_and(|hit| {
            let ti = hit.tri_index as usize * 3;
            !spares(std::array::from_fn(|k| mesh.geom.tri_indices[ti + k] as usize))
        })
    }
}

/// A vertex or edge within reach. The lowest score is the best pick: the nearest, and of two as near the one in front.
#[derive(Clone, Copy)]
struct PickCand {
    id: u32,
    score: f32,
    miss: f32,
    depth: f32,
    /// Where its nearest point shows, and how far along an edge that is, with what perspective makes of both ends.
    ndc: [f32; 2],
    t: f32,
    wa: f32,
    wb: f32,
}

/// Runs `test` over `0..count`, on all cores where that pays, and gives what it found, the best first.
fn collect_cands(count: usize, test: impl Fn(usize, &mut Vec<PickCand>) + Sync) -> Vec<PickCand> {
    let mut found = Vec::new();
    if count >= 8192 {
        let shared = std::sync::Mutex::new(Vec::new());
        parallel_for(count, 4096, |s, e| {
            let mut local = Vec::new();
            for i in s..e {
                test(i, &mut local);
            }
            if !local.is_empty() {
                shared.lock().unwrap().extend_from_slice(&local);
            }
        });
        found = shared.into_inner().unwrap();
    } else {
        for i in 0..count {
            test(i, &mut found);
        }
    }
    found.sort_unstable_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.id.cmp(&b.id)));
    found
}

fn vertex_cands(mesh: &Mesh, view: &PickView) -> Vec<PickCand> {
    let (px, py, pz) = (&mesh.geom.px, &mesh.geom.py, &mesh.geom.pz);
    collect_cands(mesh.geom.vertex_count(), |v, out| {
        let Some(p) = project_clip(&view.mvp, [px[v], py[v], pz[v]]) else { return; };
        let Some(d2) = view.miss2(p[0], p[1]) else { return; };
        let miss = d2.sqrt();
        out.push(PickCand { id: v as u32, score: miss + p[2] * 0.005, miss, depth: p[2], ndc: [p[0], p[1]], t: 0.0, wa: 1.0, wb: 1.0 });
    })
}

fn vertex_is_covered(mesh: &Mesh, view: &PickView, c: &PickCand) -> bool {
    let v = c.id as usize;
    let pos = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
    view.covers(mesh, c.ndc, pos, |_| 1e-3, |tri| tri.contains(&v))
}

fn edge_cands(mesh: &Mesh, view: &PickView) -> Vec<PickCand> {
    let Some(hm) = mesh.topo.as_ref() else { return Vec::new(); };
    let ec = hm.edge_alive.len();
    let (min_x, max_x) = (view.at[0] - view.reach / view.aspect, view.at[0] + view.reach / view.aspect);
    let (min_y, max_y) = (view.at[1] - view.reach, view.at[1] + view.reach);
    let geom = &mesh.geom;
    let proj = (ec >= 4096).then(|| project_vertices_clip_w(geom, &view.mvp));
    let end = |v: usize| match &proj {
        Some(all) => Some(all[v]).filter(|p| p[3] != 0.0),
        None => project_clip_w(&view.mvp, [geom.px[v], geom.py[v], geom.pz[v]]),
    };
    collect_cands(ec, |ei, out| {
        if !hm.edge_alive.get(ei) {
            return;
        }
        let Some(a) = end(hm.edge_v0[ei] as usize) else { return; };
        let Some(b) = end(hm.edge_v1[ei] as usize) else { return; };
        if a[0].max(b[0]) < min_x || a[0].min(b[0]) > max_x || a[1].max(b[1]) < min_y || a[1].min(b[1]) > max_y {
            return;
        }
        // Across the view, lengths are `aspect` times what NDC says.
        let abx = (b[0] - a[0]) * view.aspect;
        let aby = b[1] - a[1];
        let ab2 = abx * abx + aby * aby;
        let t = if ab2 > 1e-12 {
            (((view.at[0] - a[0]) * view.aspect * abx + (view.at[1] - a[1]) * aby) / ab2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ndc = [a[0] + (b[0] - a[0]) * t, a[1] + aby * t];
        let Some(d2) = view.miss2(ndc[0], ndc[1]) else { return; };
        let depth = a[2] + (b[2] - a[2]) * t;
        let miss = d2.sqrt();
        out.push(PickCand { id: ei as u32, score: miss + depth * 0.005, miss, depth, ndc, t, wa: a[3], wb: b[3] });
    })
}

fn edge_is_covered(mesh: &Mesh, view: &PickView, c: &PickCand) -> bool {
    let Some(hm) = mesh.topo.as_ref() else { return false; };
    let geom = &mesh.geom;
    let (v0, v1) = (hm.edge_v0[c.id as usize] as usize, hm.edge_v1[c.id as usize] as usize);
    let pa = [geom.px[v0], geom.py[v0], geom.pz[v0]];
    let pb = [geom.px[v1], geom.py[v1], geom.pz[v1]];
    let (inv_wa, inv_wb) = (1.0 / c.wa, 1.0 / c.wb);
    let denom = (1.0 - c.t) * inv_wa + c.t * inv_wb;
    let t = if denom > 1e-12 { ((c.t * inv_wb) / denom).clamp(0.0, 1.0) } else { c.t };
    let pos = std::array::from_fn(|k| pa[k] + (pb[k] - pa[k]) * t);
    view.covers(mesh, c.ndc, pos, |dist| (dist * 2e-3).max(1e-3), |tri| tri.contains(&v0) && tri.contains(&v1))
}

/// Picks the closest projected mesh vertex to `(ndc_x, ndc_y)` within `max_ndc_dist`.
/// Returns `(vertex_index, ndc_distance)`.
pub fn pick_vertex_ndc(
    mesh: &Mesh,
    view_proj: &[f32; 16],
    ndc_x: f32,
    ndc_y: f32,
    max_ndc_dist: f32,
) -> Option<(u32, f32)> {
    let view = PickView::of(mesh, view_proj, [ndc_x, ndc_y], max_ndc_dist, 1.0)?;
    vertex_cands(mesh, &view).iter().find(|c| !vertex_is_covered(mesh, &view, c)).map(|c| (c.id, c.miss))
}

/// Picks the closest visible (non-occluded) projected mesh edge to `(ndc_x, ndc_y)` within `max_ndc_dist`.
/// Returns `(edge_index_or_overlay_idx, ndc_distance)`.
pub fn pick_edge_ndc(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    ndc_x: f32,
    ndc_y: f32,
    max_ndc_dist: f32,
) -> Option<(u32, f32)> {
    let view = PickView::of(mesh, view_proj, [ndc_x, ndc_y], max_ndc_dist, 1.0)?;
    mesh.ensure_topology();
    mesh.ensure_ray_bvh();
    edge_cands(mesh, &view).iter().find(|c| !edge_is_covered(mesh, &view, c)).map(|c| (c.id, c.miss))
}

/// All vertices, edges or faces of a mesh under the place `at` of a view, at most `max`: what shows there first, the nearest
/// before the others, then what the mesh covers, front to back. Vertices and edges count within `reach` (NDC, measured up and
/// down, with a view `aspect` times as wide as high). Faces are those that a line from the eye goes through, front to back.
///
/// Where more lies there than `max`, what shows and what is covered get half each, and what one leaves goes to the other.
pub fn elements_under_ndc(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    at: [f32; 2],
    reach: f32,
    aspect: f32,
    max: usize,
) -> Vec<u32> {
    let Some(view) = PickView::of(mesh, view_proj, at, reach, aspect).filter(|_| max > 0) else { return Vec::new(); };
    if mesh.geom.tri_count() == 0 && domain != SelectionDomain::Vertex {
        return Vec::new();
    }
    mesh.ensure_topology();
    mesh.ensure_ray_bvh();
    type Covered = fn(&Mesh, &PickView, &PickCand) -> bool;
    let (cands, is_covered): (Vec<PickCand>, Covered) = match domain {
        SelectionDomain::Vertex => (vertex_cands(mesh, &view), vertex_is_covered),
        SelectionDomain::Edge => (edge_cands(mesh, &view), edge_is_covered),
        SelectionDomain::Face => return faces_under(mesh, &view, max),
    };
    let (mut shown, mut covered) = (Vec::new(), Vec::new());
    for c in cands {
        let kind = if is_covered(mesh, &view, &c) { &mut covered } else { &mut shown };
        if kind.len() < max {
            kind.push(c);
        }
        if shown.len() >= max && covered.len() >= max {
            break;
        }
    }
    let kept_shown = shown.len().min((max - max / 2).max(max.saturating_sub(covered.len())));
    covered.truncate(max - kept_shown);
    covered.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    shown[..kept_shown].iter().chain(&covered).map(|c| c.id).collect()
}

fn faces_under(mesh: &Mesh, view: &PickView, max: usize) -> Vec<u32> {
    let Some(inv) = view.inverse.as_ref() else { return Vec::new(); };
    let eye = project_point(inv, [view.at[0], view.at[1], -1.0]);
    let far = project_point(inv, [view.at[0], view.at[1], 1.0]);
    let d = [far[0] - eye[0], far[1] - eye[1], far[2] - eye[2]];
    let length = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if !length.is_finite() || length <= 0.0 {
        return Vec::new();
    }
    let dir = [d[0] / length, d[1] / length, d[2] / length];
    let size = mesh.geom.aabb.extent().into_iter().fold(0.0f32, f32::max);
    let mut faces: Vec<u32> = Vec::new();
    let mut from = 0.0f32;
    // A face made of many triangles is met more than once, so the rounds are bounded by themselves.
    for _ in 0..max * 4 {
        let start = [eye[0] + dir[0] * from, eye[1] + dir[1] * from, eye[2] + dir[2] * from];
        let Some(hit) = mesh.raycast_shown(start, dir, length - from) else { break; };
        if !faces.contains(&hit.face_index) {
            faces.push(hit.face_index);
            if faces.len() == max {
                break;
            }
        }
        // Just past it, by more than the numbers can lose at this distance.
        from += hit.t + (size * 1e-6).max((from + hit.t) * 1e-6);
    }
    faces
}

/// Multi-object scene raycast result in world space.
#[derive(Debug, Clone, Copy)]
pub struct SceneRayHit {
    pub mesh_id: u64,
    pub hit: RayHit,
}

/// Raycasts all visible meshes in `scene` (transforming rays through each mesh's `transform` 4×4 matrix)
/// and returns the closest world-space hit.
pub fn raycast_scene(scene: &mut Scene, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<SceneRayHit> {
    if !origin.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) || !t_max.is_finite() || t_max <= 0.0 {
        return None;
    }
    let dir_n = unit_dir(dir)?;
    let mut best: Option<SceneRayHit> = None;
    let mut best_t = t_max;
    for (&id, mesh) in &mut scene.meshes {
        if let Some(hit) = raycast_in_scene(mesh, origin, dir_n, best_t) {
            best_t = hit.t;
            best = Some(SceneRayHit { mesh_id: id, hit });
        }
    }
    best
}

/// Where a ray first meets each visible mesh of `scene`, front to back.
pub fn raycast_scene_all(scene: &mut Scene, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Vec<SceneRayHit> {
    if !origin.iter().all(|v| v.is_finite()) || !dir.iter().all(|v| v.is_finite()) || !t_max.is_finite() || t_max <= 0.0 {
        return Vec::new();
    }
    let Some(dir_n) = unit_dir(dir) else { return Vec::new(); };
    let mut hits: Vec<SceneRayHit> = scene
        .meshes
        .iter_mut()
        .filter_map(|(&id, mesh)| raycast_in_scene(mesh, origin, dir_n, t_max).map(|hit| SceneRayHit { mesh_id: id, hit }))
        .collect();
    hits.sort_by(|a, b| a.hit.t.total_cmp(&b.hit.t).then_with(|| a.mesh_id.cmp(&b.mesh_id)));
    hits
}

fn unit_dir(dir: [f32; 3]) -> Option<[f32; 3]> {
    let length = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    (length >= 1e-12).then(|| dir.map(|v| v / length))
}

/// Where a ray of the world first meets a visible mesh nearer than `best_t`, in the world.
fn raycast_in_scene(mesh: &mut Mesh, origin: [f32; 3], dir_n: [f32; 3], best_t: f32) -> Option<RayHit> {
    if !mesh.visible || mesh.geom.tri_count() == 0 {
        return None;
    }
    if mesh.transform == Mesh::IDENTITY_MAT4 {
        return mesh.raycast(origin, dir_n, best_t).filter(|hit| hit.t < best_t);
    }
    let inv_m = invert_mat4(&mesh.transform)?;
    let local_o = mul_mat4_point(&inv_m, origin);
    let local_d_raw = mul_mat4_vec(&inv_m, dir_n);
    let ld = (local_d_raw[0] * local_d_raw[0] + local_d_raw[1] * local_d_raw[1] + local_d_raw[2] * local_d_raw[2]).sqrt();
    if ld < 1e-12 {
        return None;
    }
    let local_d = local_d_raw.map(|v| v / ld);
    let mut hit = mesh.raycast(local_o, local_d, best_t * ld)?;
    let world_p = mul_mat4_point(&mesh.transform, hit.position);
    let world_t = (world_p[0] - origin[0]) * dir_n[0]
        + (world_p[1] - origin[1]) * dir_n[1]
        + (world_p[2] - origin[2]) * dir_n[2];
    if world_t <= 0.0 || world_t >= best_t {
        return None;
    }
    hit.t = world_t;
    hit.position = world_p;
    hit.normal = mul_mat4_normal(&inv_m, hit.normal);
    Some(hit)
}

/// Exact 2D NDC selection geometry supporting analytic point, segment, and polygon intersection
/// so zero tiny or large elements are ever skipped when selecting.
#[derive(Clone)]
enum ScreenShape<'a> {
    Box { lo: [f32; 2], hi: [f32; 2] },
    Circle { center: [f32; 2], r2: f32, aspect: f32, bmin: [f32; 2], bmax: [f32; 2] },
    Lasso { poly: &'a [[f32; 2]], bmin: [f32; 2], bmax: [f32; 2] },
}

impl<'a> ScreenShape<'a> {
    #[inline]
    fn bounds(&self) -> ([f32; 2], [f32; 2]) {
        match *self {
            Self::Box { lo, hi } => (lo, hi),
            Self::Circle { bmin, bmax, .. } | Self::Lasso { bmin, bmax, .. } => (bmin, bmax),
        }
    }

    #[inline]
    fn sample_interior_point(&self) -> [f32; 2] {
        match *self {
            Self::Box { lo, hi } => [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])],
            Self::Circle { center, .. } => center,
            Self::Lasso { poly, .. } => poly[0],
        }
    }

    #[inline]
    fn contains_point(&self, p: [f32; 2]) -> bool {
        match *self {
            Self::Box { lo, hi } => p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1],
            Self::Circle { center, r2, aspect, .. } => {
                let dx = (p[0] - center[0]) * aspect;
                let dy = p[1] - center[1];
                dx * dx + dy * dy <= r2
            }
            Self::Lasso { poly, bmin, bmax } => {
                p[0] >= bmin[0] && p[0] <= bmax[0] && p[1] >= bmin[1] && p[1] <= bmax[1] && point_in_poly_2d(p, poly)
            }
        }
    }

    #[inline]
    fn intersects_segment_edges_only(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        match *self {
            Self::Box { lo, hi } => segment_intersects_aabb_2d(a, b, lo, hi),
            Self::Circle { center, r2, aspect, .. } => {
                let ax = (a[0] - center[0]) * aspect;
                let ay = a[1] - center[1];
                let bx = (b[0] - center[0]) * aspect;
                let by = b[1] - center[1];
                let abx = bx - ax;
                let aby = by - ay;
                let ab2 = abx * abx + aby * aby;
                let t = if ab2 > 1e-12 { (-(ax * abx + ay * aby) / ab2).clamp(0.0, 1.0) } else { 0.0 };
                let cx = ax + abx * t;
                let cy = ay + aby * t;
                cx * cx + cy * cy <= r2
            }
            Self::Lasso { poly, bmin, bmax } => {
                let smin_x = a[0].min(b[0]);
                let smax_x = a[0].max(b[0]);
                let smin_y = a[1].min(b[1]);
                let smax_y = a[1].max(b[1]);
                if smax_x < bmin[0] || smin_x > bmax[0] || smax_y < bmin[1] || smin_y > bmax[1] {
                    return false;
                }
                let n = poly.len();
                for i in 0..n {
                    let p0 = poly[i];
                    let p1 = poly[(i + 1) % n];
                    if segments_intersect_2d(a, b, p0, p1) {
                        return true;
                    }
                }
                false
            }
        }
    }

    #[inline]
    fn intersects_segment(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        let (smin, smax) = self.bounds();
        if a[0].max(b[0]) < smin[0]
            || a[0].min(b[0]) > smax[0]
            || a[1].max(b[1]) < smin[1]
            || a[1].min(b[1]) > smax[1]
        {
            return false;
        }
        if self.contains_point(a) || self.contains_point(b) {
            return true;
        }
        self.intersects_segment_edges_only(a, b)
    }

    fn intersects_polygon(&self, pts: &[[f32; 2]]) -> bool {
        if pts.is_empty() {
            return false;
        }
        for &p in pts {
            if self.contains_point(p) {
                return true;
            }
        }
        let n = pts.len();
        for i in 0..n {
            if self.intersects_segment_edges_only(pts[i], pts[(i + 1) % n]) {
                return true;
            }
        }
        // Also catch the case where the entire selection shape lies strictly inside a large face!
        n >= 3 && point_in_poly_2d(self.sample_interior_point(), pts)
    }
}

/// Exact Liang-Barsky 2D segment vs AABB intersection test.
#[inline]
fn segment_intersects_aabb_2d(a: [f32; 2], b: [f32; 2], lo: [f32; 2], hi: [f32; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    let checks = [(-dx, a[0] - lo[0]), (dx, hi[0] - a[0]), (-dy, a[1] - lo[1]), (dy, hi[1] - a[1])];
    for (p, q) in checks {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { return false; }
                if r > t0 { t0 = r; }
            } else {
                if r < t0 { return false; }
                if r < t1 { t1 = r; }
            }
        }
    }
    t0 <= t1
}

#[inline]
fn orient2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn segments_intersect_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    if (o1 > 0.0 && o2 < 0.0 || o1 < 0.0 && o2 > 0.0) && (o3 > 0.0 && o4 < 0.0 || o3 < 0.0 && o4 > 0.0) {
        return true;
    }
    let on_seg = |p: [f32; 2], q: [f32; 2], r: [f32; 2]| -> bool {
        r[0] >= p[0].min(q[0]) - 1e-6 && r[0] <= p[0].max(q[0]) + 1e-6
            && r[1] >= p[1].min(q[1]) - 1e-6 && r[1] <= p[1].max(q[1]) + 1e-6
    };
    (o1.abs() < 1e-6 && on_seg(a, b, c))
        || (o2.abs() < 1e-6 && on_seg(a, b, d))
        || (o3.abs() < 1e-6 && on_seg(c, d, a))
        || (o4.abs() < 1e-6 && on_seg(c, d, b))
}

/// Projects mesh elements through `view_proj * mesh.transform` and selects ALL elements intersecting NDC box `[min_ndc, max_ndc]`.
#[allow(clippy::too_many_arguments)]
pub fn select_in_screen_box(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    min_ndc: [f32; 2],
    max_ndc: [f32; 2],
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    let lo = [min_ndc[0].min(max_ndc[0]), min_ndc[1].min(max_ndc[1])];
    let hi = [min_ndc[0].max(max_ndc[0]), min_ndc[1].max(max_ndc[1])];
    select_screen_shape(mesh, view_proj, domain, op, xray, &ScreenShape::Box { lo, hi })
}

/// Selects ALL elements intersecting the screen circle `(center_ndc, radius_ndc)` (accounting for viewport `aspect`).
#[allow(clippy::too_many_arguments)]
pub fn select_in_screen_circle(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    center_ndc: [f32; 2],
    radius_ndc: f32,
    aspect: f32,
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    if !radius_ndc.is_finite() || radius_ndc <= 0.0 || !aspect.is_finite()
        || !center_ndc[0].is_finite() || !center_ndc[1].is_finite()
    {
        return 0;
    }
    let asp = aspect.max(1e-4);
    let rx = radius_ndc / asp;
    let bmin = [center_ndc[0] - rx, center_ndc[1] - radius_ndc];
    let bmax = [center_ndc[0] + rx, center_ndc[1] + radius_ndc];
    let shape = ScreenShape::Circle { center: center_ndc, r2: radius_ndc * radius_ndc, aspect: asp, bmin, bmax };
    select_screen_shape(mesh, view_proj, domain, op, xray, &shape)
}

/// Selects ALL elements intersecting the arbitrary 2D lasso polygon `poly_ndc`.
pub fn select_in_screen_lasso(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    poly_ndc: &[[f32; 2]],
    op: SelectOpMode,
    xray: bool,
) -> u32 {
    if poly_ndc.len() < 3 {
        return 0;
    }
    let mut bmin = [f32::INFINITY; 2];
    let mut bmax = [f32::NEG_INFINITY; 2];
    for p in poly_ndc {
        bmin[0] = bmin[0].min(p[0]); bmin[1] = bmin[1].min(p[1]);
        bmax[0] = bmax[0].max(p[0]); bmax[1] = bmax[1].max(p[1]);
    }
    let shape = ScreenShape::Lasso { poly: poly_ndc, bmin, bmax };
    select_screen_shape(mesh, view_proj, domain, op, xray, &shape)
}

fn clear_non_target_selection_domains(mesh: &mut Mesh, target: SelectionDomain) {
    if target != SelectionDomain::Vertex && mesh.attrs.vert_select.as_words().iter().any(|&w| w != 0) {
        mesh.attrs.vert_select.clear_all();
    }
    if target != SelectionDomain::Edge && mesh.attrs.edge_select.as_words().iter().any(|&w| w != 0) {
        mesh.attrs.edge_select.clear_all();
    }
    if target != SelectionDomain::Face && mesh.attrs.face_select.as_words().iter().any(|&w| w != 0) {
        mesh.attrs.face_select.clear_all();
    }
}

fn select_screen_shape(
    mesh: &mut Mesh,
    view_proj: &[f32; 16],
    domain: SelectionDomain,
    op: SelectOpMode,
    xray: bool,
    shape: &ScreenShape<'_>,
) -> u32 {
    if !view_proj.iter().all(|v| v.is_finite()) {
        return 0;
    }
    clear_non_target_selection_domains(mesh, domain);
    let mvp = mul_mat4(view_proj, &mesh.transform);
    let inv_mvp = if !xray { invert_mat4(&mvp) } else { None };
    if inv_mvp.is_some() {
        mesh.ensure_ray_bvh();
    }

    match domain {
        SelectionDomain::Vertex => {
            let vc = mesh.geom.vertex_count();
            let mut hits = vec![0u8; vc];
            let hits_p = hits.as_mut_ptr() as usize;
            let px = &mesh.geom.px;
            let py = &mesh.geom.py;
            let pz = &mesh.geom.pz;
            parallel_for(vc, 1024, |s, e| {
                for i in s..e {
                    let p = [px[i], py[i], pz[i]];
                    let Some(ndc) = project_clip(&mvp, p) else { continue; };
                    if !shape.contains_point([ndc[0], ndc[1]]) { continue; }
                    if let Some(ref inv) = inv_mvp {
                        let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
                        let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if dist > 1e-4 {
                            let dir = [d[0] / dist, d[1] / dist, d[2] / dist];
                            if let Some(hit) = mesh.raycast_shown(eye, dir, dist - 1e-3) {
                                let ti = hit.tri_index as usize;
                                let h0 = mesh.geom.tri_indices[ti * 3] as usize;
                                let h1 = mesh.geom.tri_indices[ti * 3 + 1] as usize;
                                let h2 = mesh.geom.tri_indices[ti * 3 + 2] as usize;
                                if h0 != i && h1 != i && h2 != i {
                                    continue;
                                }
                            }
                        }
                    }
                    unsafe { *(hits_p as *mut u8).add(i) = 1; }
                }
            });
            mesh.attrs.vert_select.resize(vc, false);
            if op == SelectOpMode::Replace { mesh.attrs.vert_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.vert_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
        SelectionDomain::Edge => {
            mesh.ensure_topology();
            let ec = mesh.topo.as_ref().unwrap().edge_alive.len();
            let mut hits = vec![0u8; ec];
            let hm = mesh.topo.as_ref().unwrap();
            let geom = &mesh.geom;
            let proj = (ec >= 4096).then(|| project_vertices_clip_w(geom, &mvp));
            let hits_p = SharedMut(hits.as_mut_ptr());
            parallel_for(ec, 1024, |s, e| {
            let hits_p = &hits_p;
            for ei in (s..e).filter(|&ei| hm.edge_alive.get(ei)) {
                let a = hm.edge_v0[ei] as usize;
                let b = hm.edge_v1[ei] as usize;
                let (na, nb) = if let Some(ref pv) = proj {
                    let na = pv[a];
                    let nb = pv[b];
                    if na[3] == 0.0 || nb[3] == 0.0 { continue; }
                    ([na[0], na[1]], [nb[0], nb[1]])
                } else {
                    let Some(na) = project_clip(&mvp, [geom.px[a], geom.py[a], geom.pz[a]]) else { continue; };
                    let Some(nb) = project_clip(&mvp, [geom.px[b], geom.py[b], geom.pz[b]]) else { continue; };
                    ([na[0], na[1]], [nb[0], nb[1]])
                };
                if !shape.intersects_segment(na, nb) {
                    continue;
                }
                if let Some(ref inv) = inv_mvp {
                    let p = [0.5 * (geom.px[a] + geom.px[b]), 0.5 * (geom.py[a] + geom.py[b]), 0.5 * (geom.pz[a] + geom.pz[b])];
                    let Some(ndc) = project_clip(&mvp, p) else { continue; };
                    let eye = project_point(inv, [ndc[0], ndc[1], -1.0]);
                    let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
                    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if dist > 1e-4 {
                        if let Some(hit) = mesh.raycast_shown(eye, [d[0] / dist, d[1] / dist, d[2] / dist], dist - 1e-3) {
                            let ti = hit.tri_index as usize;
                            let h0 = geom.tri_indices[ti * 3] as usize;
                            let h1 = geom.tri_indices[ti * 3 + 1] as usize;
                            let h2 = geom.tri_indices[ti * 3 + 2] as usize;
                            let has_a = h0 == a || h1 == a || h2 == a;
                            let has_b = h0 == b || h1 == b || h2 == b;
                            if !(has_a && has_b) {
                                continue;
                            }
                        }
                    }
                }
                // SAFETY: every edge belongs to one chunk.
                unsafe { *hits_p.0.add(ei) = 1 };
            }
            });
            mesh.attrs.edge_select.resize(ec, false);
            if op == SelectOpMode::Replace { mesh.attrs.edge_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.edge_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
        SelectionDomain::Face => {
            mesh.ensure_topology();
            let fc = mesh.topo.as_ref().unwrap().face_alive.len();
            let mut hits = vec![0u8; fc];
            let hm = mesh.topo.as_ref().unwrap();
            let geom = &mesh.geom;
            let proj = (fc >= 4096).then(|| project_vertices_clip_w(geom, &mvp));
            let (smin, smax) = shape.bounds();
            let hits_p = SharedMut(hits.as_mut_ptr());
            parallel_for(fc, 1024, |s, e| {
            let hits_p = &hits_p;
            let mut ring = Vec::with_capacity(8);
            let mut proj_ring: Vec<[f32; 2]> = Vec::with_capacity(8);
            for f in (s as u32..e as u32).filter(|&f| hm.face_alive.get(f as usize)) {
                hm.face_vertices(f, &mut ring);
                if ring.is_empty() { continue; }
                proj_ring.clear();
                let mut fmin_x = f32::INFINITY;
                let mut fmax_x = f32::NEG_INFINITY;
                let mut fmin_y = f32::INFINITY;
                let mut fmax_y = f32::NEG_INFINITY;
                let mut all_valid = true;
                let mut p = [0.0f32; 3];
                if let Some(ref pv) = proj {
                    for &v in &ring {
                        let q = pv[v as usize];
                        if q[3] > 0.0 {
                            let xy = [q[0], q[1]];
                            fmin_x = fmin_x.min(xy[0]);
                            fmax_x = fmax_x.max(xy[0]);
                            fmin_y = fmin_y.min(xy[1]);
                            fmax_y = fmax_y.max(xy[1]);
                            proj_ring.push(xy);
                        } else {
                            all_valid = false;
                        }
                    }
                    // When all vertices have clip w > 0, the projected 3D centroid is a convex
                    // combination of `proj_ring`, so a 2D AABB miss rejects the whole face early.
                    if all_valid
                        && (fmax_x < smin[0] || fmin_x > smax[0] || fmax_y < smin[1] || fmin_y > smax[1])
                    {
                        continue;
                    }
                    for &v in &ring {
                        let vi = v as usize;
                        p[0] += geom.px[vi];
                        p[1] += geom.py[vi];
                        p[2] += geom.pz[vi];
                    }
                } else {
                    for &v in &ring {
                        let vi = v as usize;
                        let vp = [geom.px[vi], geom.py[vi], geom.pz[vi]];
                        p[0] += vp[0]; p[1] += vp[1]; p[2] += vp[2];
                        if let Some(ndc) = project_clip(&mvp, vp) {
                            let xy = [ndc[0], ndc[1]];
                            fmin_x = fmin_x.min(xy[0]);
                            fmax_x = fmax_x.max(xy[0]);
                            fmin_y = fmin_y.min(xy[1]);
                            fmax_y = fmax_y.max(xy[1]);
                            proj_ring.push(xy);
                        } else {
                            all_valid = false;
                        }
                    }
                    if all_valid
                        && (fmax_x < smin[0] || fmin_x > smax[0] || fmax_y < smin[1] || fmin_y > smax[1])
                    {
                        continue;
                    }
                }
                let inv_n = 1.0 / ring.len() as f32;
                p = [p[0] * inv_n, p[1] * inv_n, p[2] * inv_n];
                let Some(c_ndc) = project_clip(&mvp, p) else { continue; };
                let inside_shape = if all_valid && !proj_ring.is_empty() {
                    shape.contains_point([c_ndc[0], c_ndc[1]]) || shape.intersects_polygon(&proj_ring)
                } else {
                    shape.contains_point([c_ndc[0], c_ndc[1]])
                };
                if !inside_shape { continue; }
                if let Some(ref inv) = inv_mvp {
                    let is_visible_pt = |pt: [f32; 3], ndc_xy: [f32; 2], vert_id: Option<u32>| -> bool {
                        let eye = project_point(inv, [ndc_xy[0], ndc_xy[1], -1.0]);
                        let d = [pt[0] - eye[0], pt[1] - eye[1], pt[2] - eye[2]];
                        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if dist <= 1e-4 {
                            return true;
                        }
                        let Some(hit) = mesh.raycast_shown(eye, [d[0] / dist, d[1] / dist, d[2] / dist], dist - 1e-3) else {
                            return true;
                        };
                        if hit.face_index == f {
                            return true;
                        }
                        let ti = hit.tri_index as usize;
                        let tb = ti * 3;
                        if tb + 2 < geom.tri_indices.len() {
                            let h0 = geom.tri_indices[tb];
                            let h1 = geom.tri_indices[tb + 1];
                            let h2 = geom.tri_indices[tb + 2];
                            if let Some(vid) = vert_id {
                                if h0 == vid || h1 == vid || h2 == vid {
                                    return true;
                                }
                            } else if ring.contains(&h0) || ring.contains(&h1) || ring.contains(&h2) {
                                return true;
                            }
                        }
                        false
                    };
                    let mut visible = is_visible_pt(p, [c_ndc[0], c_ndc[1]], None);
                    if !visible && all_valid {
                        for (ci, &v) in ring.iter().enumerate() {
                            let vi = v as usize;
                            let vp = [geom.px[vi], geom.py[vi], geom.pz[vi]];
                            if is_visible_pt(vp, proj_ring[ci], Some(v)) {
                                visible = true;
                                break;
                            }
                        }
                    }
                    if !visible {
                        continue;
                    }
                }
                // SAFETY: every face belongs to one chunk.
                unsafe { *hits_p.0.add(f as usize) = 1 };
            }
            });
            mesh.attrs.face_select.resize(fc, false);
            if op == SelectOpMode::Replace { mesh.attrs.face_select.clear_all(); }
            let mut count = 0u32;
            for (i, &h) in hits.iter().enumerate() {
                if h != 0 {
                    mesh.attrs.face_select.set(i, op != SelectOpMode::Subtract);
                    count += 1;
                }
            }
            mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
            count
        }
    }
}

// ============================================================================
// Column-Major 4×4 Matrix & 2D Point-in-Polygon Math Helpers
// ============================================================================

#[inline]
pub(crate) fn mul_mat4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

#[inline]
fn mul_mat4_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
fn mul_mat4_vec(m: &[f32; 16], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
    ]
}

/// Transforms a normal using `inv_m^T` (inverse-transpose of world matrix).
#[inline]
fn mul_mat4_normal(inv_m: &[f32; 16], n: [f32; 3]) -> [f32; 3] {
    let x = inv_m[0] * n[0] + inv_m[1] * n[1] + inv_m[2] * n[2];
    let y = inv_m[4] * n[0] + inv_m[5] * n[1] + inv_m[6] * n[2];
    let z = inv_m[8] * n[0] + inv_m[9] * n[1] + inv_m[10] * n[2];
    let l = (x * x + y * y + z * z).sqrt().max(1e-12);
    [x / l, y / l, z / l]
}

#[inline]
fn project_clip_w(mvp: &[f32; 16], p: [f32; 3]) -> Option<[f32; 4]> {
    let x = mvp[0] * p[0] + mvp[4] * p[1] + mvp[8] * p[2] + mvp[12];
    let y = mvp[1] * p[0] + mvp[5] * p[1] + mvp[9] * p[2] + mvp[13];
    let z = mvp[2] * p[0] + mvp[6] * p[1] + mvp[10] * p[2] + mvp[14];
    let w = mvp[3] * p[0] + mvp[7] * p[1] + mvp[11] * p[2] + mvp[15];
    if w <= 1e-6 {
        return None;
    }
    let inv_w = 1.0 / w;
    let zn = z * inv_w;
    if !(-1.0..=1.0).contains(&zn) {
        return None;
    }
    Some([x * inv_w, y * inv_w, zn, w])
}

#[inline]
fn project_clip(mvp: &[f32; 16], p: [f32; 3]) -> Option<[f32; 3]> {
    let q = project_clip_w(mvp, p)?;
    Some([q[0], q[1], q[2]])
}

#[inline]
fn project_point(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    let x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    let w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    let inv = if w.abs() > 1e-9 { 1.0 / w } else { 1.0 };
    [x * inv, y * inv, z * inv]
}

fn point_in_poly_2d(p: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Exact cofactor 4×4 matrix inversion (`None` if singular).
pub fn invert_mat4(m: &[f32; 16]) -> Option<[f32; 16]> {
    let mut inv = [0.0f64; 16];
    let a: [f64; 16] = std::array::from_fn(|i| m[i] as f64);

    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = (inv[i] * inv_det) as f32;
    }
    Some(out)
}

#[cfg(test)]
mod surface_cache_tests {
    use super::*;
    use crate::primitives::make_icosphere;
    use crate::MeshMode;

    /// Buffers of a reader that sends the cache to a graphics card: whole after a rebuild, only the
    /// patch when the cache offers one that starts from what the reader last sent.
    #[derive(Default)]
    struct PatchReader {
        vertices: Vec<crate::zig_ffi::MoonshineVertex48>,
        indices: Vec<u32>,
        signature: [u64; 6],
        patched: usize,
        whole: usize,
        elements_sent: usize,
    }

    impl PatchReader {
        fn read(&mut self, cache: &mut SurfaceRenderCache) {
            if let Some(patch) = cache.patch_from(self.signature) {
                self.vertices.resize(cache.vertices.len(), Default::default());
                self.indices.resize(cache.tri_indices.len(), 0);
                for r in &patch.vertex_ranges {
                    let (a, b) = (r.start as usize, (r.start + r.count) as usize);
                    self.vertices[a..b].copy_from_slice(&cache.vertices[a..b]);
                    self.elements_sent += b - a;
                }
                for r in &patch.index_ranges {
                    let (a, b) = (r.start as usize, (r.start + r.count) as usize);
                    self.indices[a..b].copy_from_slice(&cache.tri_indices[a..b]);
                    self.elements_sent += b - a;
                }
                self.patched += 1;
            } else if cache.dirty_render_full {
                self.vertices.clone_from(&cache.vertices);
                self.indices.clone_from(&cache.tri_indices);
                self.whole += 1;
            } else {
                for r in &cache.dirty_render_ranges {
                    let (a, b) = (r.start as usize, (r.start + r.count) as usize);
                    self.vertices[a..b].copy_from_slice(&cache.vertices[a..b]);
                }
            }
            self.signature = cache.signature();
            cache.dirty_render_full = false;
            cache.dirty_render_ranges.clear();
            cache.patch.clear();
        }
    }

    #[test]
    fn after_dyntopo_steps_a_reader_that_sends_only_the_patch_holds_the_whole_mesh() {
        use crate::primitives::make_icosphere;
        use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};

        let mut mesh = make_icosphere(1.0, 5);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let mut cache = SurfaceRenderCache::default();
        let mut reader = PatchReader::default();
        // What every caller does: bring the cache up to date, then forget the mesh's moved vertices.
        let sync = |cache: &mut SurfaceRenderCache, mesh: &mut crate::Mesh| {
            cache.sync(mesh);
            mesh.clear_gpu_dirty_ranges();
        };
        sync(&mut cache, &mut mesh);
        reader.read(&mut cache);
        assert_eq!(reader.whole, 1, "the first read sends the whole mesh");

        let brush = BrushParams { kind: BrushKind::Draw, radius: 0.22, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
        let (mut grew, mut shrank, mut stale, mut extended) = (0, 0, 0, 0);
        for step in 0..48usize {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            // Fine detail splits edges, coarse detail on the way back collapses what was split.
            let detail = if step % 3 == 2 { 0.11 } else { 0.022 };
            let (tris_before, verts_before) = (mesh.geom.tri_count(), mesh.geom.vertex_count());
            let topology_before = mesh.dirty.topology_generation;
            mesh.dyntopo_refine_in_sphere(center, 0.22, detail);
            grew += usize::from(mesh.geom.tri_count() > tris_before);
            shrank += usize::from(mesh.geom.vertex_count() < verts_before);
            let changed = mesh.dirty.topology_generation != topology_before;

            // Every fifth step the cache is brought up to date between the refine and the dab, as an app
            // does that syncs after each call: the dab's vertices are added to the unread patch.
            let synced_between = step % 5 == 4;
            if synced_between {
                sync(&mut cache, &mut mesh);
            }
            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            mesh.sculpt_dab(center, center, brush);
            mesh.end_sculpt_stroke();
            sync(&mut cache, &mut mesh);
            if changed {
                assert!(cache.dirty_render_full, "step {step}: readers that send whole buffers after a topology change must still be told to");
                extended += usize::from(synced_between && cache.patch_from(reader.signature).is_some());
            }
            // Every eleventh step a dab as large as the mesh follows before the reader comes. The cache
            // then rewrites all vertices, and the patch from before must not be offered.
            if step % 11 == 10 {
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
                mesh.sculpt_dab(center, center, BrushParams { radius: 3.0, strength: 0.02, ..brush });
                mesh.end_sculpt_stroke();
                sync(&mut cache, &mut mesh);
                assert!(cache.patch_from(reader.signature).is_none(), "step {step}: a patch from before the whole-mesh dab must not be offered");
                stale += 1;
            }
            // Every seventh step two refines pass before the reader comes: their patches are joined.
            if step % 7 == 6 {
                mesh.dyntopo_refine_in_sphere([-center[0], center[1], center[2]], 0.22, 0.022);
                sync(&mut cache, &mut mesh);
            }
            reader.read(&mut cache);

            let vc = mesh.geom.vertex_count();
            assert!(cache.vertices == mesh.geom.moonshine_vertices[..vc], "step {step}: the render copy differs from the mesh");
            assert!(cache.tri_indices == mesh.geom.tri_indices, "step {step}: the render indices differ from the mesh");
            assert!(reader.vertices == cache.vertices, "step {step}: the reader's vertices differ after {} patches", reader.patched);
            assert!(reader.indices == cache.tri_indices, "step {step}: the reader's indices differ after {} patches", reader.patched);
            assert_eq!(cache.source_verts.len(), vc);
            assert!(cache.source_verts.iter().enumerate().all(|(i, &v)| v == i as u32), "step {step}: the copy is one-to-one");
        }
        assert!(grew >= 10 && shrank >= 5, "the stroke must both split ({grew}) and collapse ({shrank})");
        assert!(stale >= 4, "stale patches must have been refused, got {stale}");
        assert!(extended >= 5, "a dab after an unread patch must extend it, got {extended}");
        assert!(reader.patched >= 30, "most steps must be sent as a patch, got {} of 48 ({} whole)", reader.patched, reader.whole);
        let whole_mesh = cache.vertices.len() + cache.tri_indices.len();
        assert!(
            reader.elements_sent / reader.patched < whole_mesh / 4,
            "a patch must be a small part of the mesh: {} of {whole_mesh} elements per patch",
            reader.elements_sent / reader.patched
        );
    }

    /// The seam-split copy must draw what a copy built from scratch draws, and its own records must
    /// add up: use counts, each mesh vertex's list of render vertices, and the free ones.
    fn assert_seam_copy_is_sound(cache: &SurfaceRenderCache, mesh: &crate::Mesh, when: &str) {
        let mut fresh_mesh = mesh.clone();
        let mut fresh = SurfaceRenderCache::default();
        fresh.sync(&mut fresh_mesh);
        assert_eq!(cache.tri_indices.len(), fresh.tri_indices.len(), "{when}: triangle count");
        let bytes = |v: &crate::zig_ffi::MoonshineVertex48| unsafe { *(v as *const crate::zig_ffi::MoonshineVertex48).cast::<[u8; 48]>() };
        let differing = cache
            .tri_indices
            .iter()
            .zip(&fresh.tri_indices)
            .filter(|&(&a, &b)| bytes(&cache.vertices[a as usize]) != bytes(&fresh.vertices[b as usize]))
            .count();
        assert_eq!(differing, 0, "{when}: {differing} triangle corners draw another vertex than a fresh copy");

        let Some(seams) = cache.uv_seams.as_ref() else {
            return;
        };
        let vc = mesh.geom.vertex_count();
        let mut uses = vec![0u32; cache.vertices.len()];
        for &id in &cache.tri_indices {
            uses[id as usize] += 1;
        }
        assert!(uses == seams.uses, "{when}: the use counts are off");
        assert_eq!(cache.vert_to_render_head.len(), vc, "{when}: one list per mesh vertex");
        let mut listed = vec![0u32; cache.vertices.len()];
        for v in 0..vc {
            let mut cur = cache.vert_to_render_head[v];
            while cur != u32::MAX {
                assert_eq!(cache.source_verts[cur as usize] as usize, v, "{when}: render vertex {cur} is in the list of another mesh vertex");
                listed[cur as usize] += 1;
                cur = cache.vert_to_render_next[cur as usize];
            }
        }
        for id in 0..cache.vertices.len() {
            let expected = u32::from(uses[id] > 0);
            assert_eq!(listed[id], expected, "{when}: render vertex {id} with {} uses is listed {} times", uses[id], listed[id]);
            assert!((cache.source_verts[id] as usize) < vc, "{when}: render vertex {id} points past the mesh");
        }
        let mut free = seams.free.clone();
        free.sort_unstable();
        let unused: Vec<u32> = (0..cache.vertices.len() as u32).filter(|&id| uses[id as usize] == 0).collect();
        assert!(free == unused, "{when}: the free list is not the unused vertices");
        // Every render vertex is a true copy of its mesh vertex, the unused ones of mesh vertex 0.
        for (id, vertex) in cache.vertices.iter().enumerate() {
            let mut expected = mesh.geom.moonshine_vertices[cache.source_verts[id] as usize];
            (expected.uv0_u, expected.uv0_v) = (vertex.uv0_u, vertex.uv0_v);
            assert!(bytes(&expected) == bytes(vertex), "{when}: render vertex {id} with {} uses is not a copy of its mesh vertex", uses[id]);
        }
    }

    #[test]
    fn dyntopo_on_a_mesh_with_uv_seams_updates_the_render_copy_in_place() {
        use crate::primitives::make_icosphere;
        use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};

        let mut mesh = make_icosphere(1.0, 5);
        mesh.geom.recompute_normals_full();
        mesh.uv_project_box(1.0);
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let mut cache = SurfaceRenderCache::default();
        let mut reader = PatchReader::default();
        let sync = |cache: &mut SurfaceRenderCache, mesh: &mut crate::Mesh| {
            cache.sync(mesh);
            mesh.clear_gpu_dirty_ranges();
        };
        sync(&mut cache, &mut mesh);
        reader.read(&mut cache);
        assert!(cache.vertices.len() > mesh.geom.vertex_count(), "the box projection must leave UV seams");

        let brush = BrushParams { kind: BrushKind::Draw, radius: 0.22, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
        let (mut grew, mut shrank, mut extended) = (0, 0, 0);
        for step in 0..48usize {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            let detail = if step % 3 == 2 { 0.11 } else { 0.022 };
            let (tris_before, verts_before) = (mesh.geom.tri_count(), mesh.geom.vertex_count());
            mesh.dyntopo_refine_in_sphere(center, 0.22, detail);
            grew += usize::from(mesh.geom.tri_count() > tris_before);
            shrank += usize::from(mesh.geom.vertex_count() < verts_before);
            assert_eq!(mesh.attrs.uv0_corner().map(<[_]>::len), Some(mesh.geom.tri_indices.len()), "step {step}: dyntopo keeps a UV per corner");

            // Every fifth step the cache is synced between the refine and the dab, as an app does that
            // syncs after each call: the dab's vertices are added to the unread patch.
            let synced_between = step % 5 == 4;
            if synced_between {
                sync(&mut cache, &mut mesh);
                assert_seam_copy_is_sound(&cache, &mesh, &format!("step {step} after the refine"));
            }
            let offered_before_dab = cache.patch_from(reader.signature).is_some();
            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            mesh.sculpt_dab(center, center, brush);
            mesh.end_sculpt_stroke();
            sync(&mut cache, &mut mesh);
            extended += usize::from(synced_between && offered_before_dab && cache.patch_from(reader.signature).is_some());
            reader.read(&mut cache);

            assert_seam_copy_is_sound(&cache, &mesh, &format!("step {step}"));
            assert!(reader.vertices == cache.vertices, "step {step}: the reader's vertices differ after {} patches", reader.patched);
            assert!(reader.indices == cache.tri_indices, "step {step}: the reader's indices differ after {} patches", reader.patched);
        }
        assert!(grew >= 10 && shrank >= 5, "the stroke must both split ({grew}) and collapse ({shrank})");
        assert!(cache.uv_seams.is_some(), "the copy must still be followed in place at the end");

        // Render vertices that nothing uses stand as copies of mesh vertex 0: a dab that moves it,
        // with no topology change, must move them too and tell the reader.
        let coarse_at = [0.6 * 1.0f32.sin(), 0.25 * 0.7f32.cos(), 0.8];
        for _ in 0..6 {
            if cache.uv_seams.as_ref().is_some_and(|seams| !seams.free.is_empty()) {
                break;
            }
            mesh.dyntopo_refine_in_sphere(coarse_at, 0.22, 0.2);
            sync(&mut cache, &mut mesh);
        }
        reader.read(&mut cache);
        assert!(cache.uv_seams.as_ref().is_some_and(|seams| !seams.free.is_empty()), "collapsing must leave unused render vertices");
        let first = [mesh.geom.px[0], mesh.geom.py[0], mesh.geom.pz[0]];
        mesh.begin_sculpt_stroke(BrushKind::Draw, first);
        mesh.sculpt_dab(first, first, BrushParams { radius: 0.1, ..brush });
        mesh.end_sculpt_stroke();
        assert!(first != [mesh.geom.px[0], mesh.geom.py[0], mesh.geom.pz[0]], "the dab must move mesh vertex 0");
        sync(&mut cache, &mut mesh);
        assert!(cache.patch_from(reader.signature).is_none(), "nothing is pending after a read, so the dab reports its vertices the usual way");
        reader.read(&mut cache);
        assert_seam_copy_is_sound(&cache, &mesh, "after a dab on mesh vertex 0");
        assert!(reader.vertices == cache.vertices, "the reader's vertices differ after a dab on mesh vertex 0");
        assert!(extended >= 3, "a dab after an unread patch must extend it, got {extended}");
        assert!(reader.patched >= 30, "most steps must be sent as a patch, got {} of 48 ({} whole)", reader.patched, reader.whole);
        let whole_mesh = cache.vertices.len() + cache.tri_indices.len();
        assert!(
            reader.elements_sent / reader.patched < whole_mesh / 4,
            "a patch must be a small part of the mesh: {} of {whole_mesh} elements per patch",
            reader.elements_sent / reader.patched
        );
        let unused = cache.uv_seams.as_ref().map_or(0, |seams| seams.free.len());
        assert!(unused * 4 < cache.vertices.len(), "unused render vertices must not pile up: {unused} of {}", cache.vertices.len());
    }

    #[test]
    fn edit_mode_local_drag_emits_partial_dirty_ranges_with_exact_split_normals() {
        let mut mesh = make_icosphere(1.0, 3);
        mesh.set_mode(MeshMode::Edit);
        let mut sc = std::mem::take(&mut mesh.surface_cache);
        sc.sync(&mut mesh);
        mesh.clear_gpu_dirty_ranges();
        sc.dirty_render_full = false;
        sc.dirty_render_ranges.clear();
        mesh.surface_cache = sc;

        let total_verts = mesh.surface_cache.vertices.len();
        assert!(total_verts >= 600);

        // Select 3 vertices and drag them via EditTransformSession.
        mesh.attrs.vert_select.resize(mesh.geom.vertex_count(), false);
        for v in [0usize, 1, 2] {
            mesh.attrs.vert_select.set(v, true);
        }
        let mut sess = EditTransformSession::default();
        mesh.begin_edit();
        assert_eq!(sess.begin(&mesh), 3);
        let delta: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.15, 0.25, -0.1, 1.0,
        ];
        assert_eq!(sess.update(&mut mesh, &delta), 3);

        let mut sc = std::mem::take(&mut mesh.surface_cache);
        sc.sync(&mut mesh);
        assert!(!sc.dirty_render_full, "Local edit drag must not trigger full VBO upload");
        let dirty_count: usize = sc.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
        assert!(dirty_count > 0 && dirty_count < total_verts / 5, "Expected localized dirty verts, got {dirty_count}/{total_verts}");

        // Compare incremental split normals against a fresh full recompute_split_normals!
        let mut reference = sc.vertices.clone();
        recompute_split_normals(&mut reference, &sc.tri_indices, &[], &sc.normal_groups, sc.normal_group_count);
        for (i, (got, want)) in sc.vertices.iter().zip(reference.iter()).enumerate() {
            assert_eq!(got.px.to_bits(), want.px.to_bits(), "px mismatch at render vert {i}");
            assert_eq!(got.py.to_bits(), want.py.to_bits(), "py mismatch at render vert {i}");
            assert_eq!(got.pz.to_bits(), want.pz.to_bits(), "pz mismatch at render vert {i}");
            assert_eq!(got.oct_normal, want.oct_normal, "oct_normal mismatch at render vert {i}");
        }
    }

    #[test]
    fn pick_edge_and_vertex_ndc_reject_occluded_back_elements() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.ensure_topology();
        mesh.ensure_ray_bvh();
        // Perspective camera at (0.35, 0.25, 5.0) looking at (0, 0, 0) (OpenGL right-handed, NDC z in [-1, 1]).
        // Slightly off-axis so back-side edges project directly behind the front face (+Z = +1)!
        let eye = [0.35f32, 0.25, 5.0];
        let f = [-eye[0], -eye[1], -eye[2]];
        let fl = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        let f = [f[0] / fl, f[1] / fl, f[2] / fl];
        let up = [0.0f32, 1.0, 0.0];
        let s = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]];
        let sl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        let s = [s[0] / sl, s[1] / sl, s[2] / sl];
        let u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
        let view: [f32; 16] = [
            s[0], u[0], -f[0], 0.0,
            s[1], u[1], -f[1], 0.0,
            s[2], u[2], -f[2], 0.0,
            -(s[0] * eye[0] + s[1] * eye[1] + s[2] * eye[2]),
            -(u[0] * eye[0] + u[1] * eye[1] + u[2] * eye[2]),
            f[0] * eye[0] + f[1] * eye[1] + f[2] * eye[2],
            1.0,
        ];
        let fov = 45.0f32.to_radians();
        let t = 1.0 / (fov * 0.5).tan();
        let (n, far) = (0.1f32, 100.0f32);
        let proj: [f32; 16] = [
            t, 0.0, 0.0, 0.0,
            0.0, t, 0.0, 0.0,
            0.0, 0.0, (far + n) / (n - far), -1.0,
            0.0, 0.0, (2.0 * far * n) / (n - far), 0.0,
        ];
        let vp = mul_mat4(&proj, &view);

        // Find a completely obscured back-face edge (both endpoints z == -1.0, x == -1.0 or y == -1.0)
        // whose midpoint projects strictly behind the front face (+Z = +1.0)!
        let hm = mesh.topo.as_ref().unwrap();
        let mut back_edge = None;
        let mut front_edge = None;
        for e in hm.edge_alive.iter_ones() {
            let v0 = hm.edge_v0[e as usize] as usize;
            let v1 = hm.edge_v1[e as usize] as usize;
            let z0 = mesh.geom.pz[v0];
            let z1 = mesh.geom.pz[v1];
            let mid = [
                0.5 * (mesh.geom.px[v0] + mesh.geom.px[v1]),
                0.5 * (mesh.geom.py[v0] + mesh.geom.py[v1]),
                0.5 * (z0 + z1),
            ];
            if z0 < -0.5 && z1 < -0.5 && (mid[0] < -0.5 || mid[1] < -0.5) {
                back_edge = Some((e, mid));
            }
            if z0 > 0.5 && z1 > 0.5 && mid[0] > 0.5 {
                front_edge = Some((e, mid));
            }
        }
        let (_, back_mid) = back_edge.expect("back edge");
        let (want_front, front_mid) = front_edge.expect("front edge");

        // Clicking directly on the projected midpoint of the obscured back edge must NEVER select it!
        let back_ndc = project_clip(&vp, back_mid).expect("back mid projects");
        let picked_back = pick_edge_ndc(&mut mesh, &vp, back_ndc[0], back_ndc[1], 0.045);
        assert!(
            picked_back.is_none(),
            "Obscured back edge must never be picked through the solid front face! got {picked_back:?}"
        );

        // Clicking on the projected midpoint of the visible front edge must pick that exact front edge!
        let front_ndc = project_clip(&vp, front_mid).expect("front mid projects");
        let picked_front = pick_edge_ndc(&mut mesh, &vp, front_ndc[0], front_ndc[1], 0.045);
        assert_eq!(picked_front.map(|(e, _)| e), Some(want_front), "Visible front edge must be picked");

        // Obscured back corner vertex (-1, -1, -1) must also be rejected!
        let back_v_ndc = project_clip(&vp, [-1.0, -1.0, -1.0]).expect("back vert projects");
        let picked_back_v = pick_vertex_ndc(&mesh, &vp, back_v_ndc[0], back_v_ndc[1], 0.045);
        assert!(
            picked_back_v.is_none(),
            "Obscured back vertex must never be picked through the solid front face! got {picked_back_v:?}"
        );
    }

    /// Straight down on a cube of 2, a little beside its middle: x and y of the view are those of the cube.
    const FROM_ABOVE: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn all_elements_under_a_place_come_with_the_covered_ones_last() {
        let mut mesh = crate::primitives::make_cube(2.0);
        let z = |mesh: &Mesh, v: u32| mesh.geom.pz[v as usize];
        let corners = elements_under_ndc(&mut mesh, &FROM_ABOVE, SelectionDomain::Vertex, [1.0, 1.0], 0.05, 1.0, 24);
        let clicked = pick_vertex_ndc(&mesh, &FROM_ABOVE, 1.0, 1.0, 0.05).expect("a corner").0;
        assert_eq!(corners.first(), Some(&clicked));
        assert_eq!(corners.iter().map(|&v| z(&mesh, v)).collect::<Vec<_>>(), [1.0, -1.0]);
        assert!(elements_under_ndc(&mut mesh, &FROM_ABOVE, SelectionDomain::Vertex, [0.5, 0.5], 0.05, 1.0, 24).is_empty());

        let edges = elements_under_ndc(&mut mesh, &FROM_ABOVE, SelectionDomain::Edge, [0.98, 0.0], 0.05, 1.0, 24);
        let clicked = pick_edge_ndc(&mut mesh, &FROM_ABOVE, 0.98, 0.0, 0.05).expect("an edge").0;
        assert_eq!(edges.first(), Some(&clicked));
        let hm = mesh.topo.as_ref().unwrap();
        assert_eq!(edges.iter().map(|&e| z(&mesh, hm.edge_v0[e as usize])).collect::<Vec<_>>(), [1.0, -1.0]);

        let faces = elements_under_ndc(&mut mesh, &FROM_ABOVE, SelectionDomain::Face, [0.1, 0.2], 0.05, 1.0, 24);
        assert_eq!(faces.len(), 2, "the near side and the far one");
        let near = mesh.raycast([0.1, 0.2, 5.0], [0.0, 0.0, -1.0], 100.0).unwrap().face_index;
        assert_eq!(faces[0], near);
    }

    #[test]
    fn reach_is_as_far_across_as_up_and_down() {
        let mut mesh = crate::primitives::make_cube(2.0);
        let mut corners = |at| elements_under_ndc(&mut mesh, &FROM_ABOVE, SelectionDomain::Vertex, at, 0.1, 2.0, 24).len();
        assert_eq!(corners([1.0, 1.08]), 2);
        assert_eq!(corners([1.04, 1.0]), 2);
        assert_eq!(corners([1.08, 1.0]), 0);
    }

    #[test]
    fn a_dense_mesh_still_lists_what_it_covers() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 256, 256);
        for domain in [SelectionDomain::Vertex, SelectionDomain::Edge] {
            let found = elements_under_ndc(&mut mesh, &FROM_ABOVE, domain, [0.3, 0.2], 0.1, 1.0, 12);
            assert_eq!(found.len(), 12);
            let hm = mesh.topo.as_ref().unwrap();
            let above = |&id: &u32| {
                let v = if domain == SelectionDomain::Vertex { id } else { hm.edge_v0[id as usize] };
                mesh.geom.pz[v as usize] > 0.0
            };
            assert!(found[..6].iter().all(above) && !found[6..].iter().any(above), "{domain:?}");
        }
    }

    #[test]
    fn a_ray_finds_every_mesh_front_to_back_but_the_hidden_ones() {
        let mut scene = Scene::new();
        let mut at = |z: f32, visible: bool| {
            let mut mesh = crate::primitives::make_cube(1.0);
            mesh.transform[14] = z;
            mesh.visible = visible;
            scene.add_mesh(mesh)
        };
        let (far, near, _, middle) = (at(-4.0, true), at(4.0, true), at(2.0, false), at(0.0, true));
        let hits = raycast_scene_all(&mut scene, [0.0, 0.0, 9.0], [0.0, 0.0, -1.0], 100.0);
        assert_eq!(hits.iter().map(|h| h.mesh_id).collect::<Vec<_>>(), [near, middle, far]);
        assert_eq!(raycast_scene(&mut scene, [0.0, 0.0, 9.0], [0.0, 0.0, -1.0], 100.0).unwrap().mesh_id, near);
        assert!(raycast_scene_all(&mut scene, [5.0, 0.0, 9.0], [0.0, 0.0, -1.0], 100.0).is_empty());
    }

    #[test]
    fn marquee_select_in_edge_domain_clears_stale_vertex_and_face_selections() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.set_mode(MeshMode::Edit);
        mesh.attrs.vert_select.set(0, true);
        mesh.attrs.vert_select.set(3, true);
        mesh.attrs.face_select.set(0, true);
        mesh.attrs.face_select.set(1, true);

        let id16 = Mesh::IDENTITY_MAT4;
        let selected_edges = select_in_screen_box(
            &mut mesh,
            &id16,
            SelectionDomain::Edge,
            [-1.5, -1.5],
            [1.5, 1.5],
            SelectOpMode::Replace,
            true,
        );
        assert!(selected_edges > 0);
        assert_eq!(mesh.attrs.vert_select.count_ones(), 0, "vert_select must be cleared when selecting edges");
        assert_eq!(mesh.attrs.face_select.count_ones(), 0, "face_select must be cleared when selecting edges");
        assert_eq!(mesh.attrs.edge_select.count_ones() as u32, selected_edges);

        // Circle and lasso in Face domain must similarly clear stale Edge selections.
        let selected_faces = select_in_screen_circle(
            &mut mesh,
            &id16,
            SelectionDomain::Face,
            [0.0, 0.0],
            2.0,
            1.0,
            SelectOpMode::Replace,
            true,
        );
        assert!(selected_faces > 0);
        assert_eq!(mesh.attrs.vert_select.count_ones(), 0);
        assert_eq!(mesh.attrs.edge_select.count_ones(), 0);

        let lasso = [[-1.5f32, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]];
        let selected_verts = select_in_screen_lasso(
            &mut mesh,
            &id16,
            SelectionDomain::Vertex,
            &lasso,
            SelectOpMode::Replace,
            true,
        );
        assert!(selected_verts > 0);
        assert_eq!(mesh.attrs.edge_select.count_ones(), 0);
        assert_eq!(mesh.attrs.face_select.count_ones(), 0);
    }

    #[test]
    fn partial_sculpt_and_undo_keep_surface_bounds_tight() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 24, 16);
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(false);
        let mut cache = SurfaceRenderCache::default();
        cache.sync(&mut mesh);
        let (orig_min, orig_max) = mesh.local_bounds();
        assert!((cache.bounds_max[2] - orig_max[2]).abs() < 1e-5);

        // Push the +Z pole outward with Draw, then undo: bounds must expand then shrink back exactly.
        mesh.begin_sculpt_stroke(crate::BrushKind::Draw, [0.0, 0.0, 1.0]);
        let draw = crate::BrushParams {
            kind: crate::BrushKind::Draw,
            radius: 0.35,
            strength: 0.5,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], draw);
        mesh.end_sculpt_stroke();
        cache.sync(&mut mesh);
        let (drawn_min, drawn_max) = mesh.local_bounds();
        assert!(drawn_max[2] > orig_max[2] + 0.02);
        assert!(
            (cache.bounds_max[2] - drawn_max[2]).abs() < 1e-5 && (cache.bounds_min[2] - drawn_min[2]).abs() < 1e-5,
            "cache bounds {:?}..{:?} must match mesh bounds {:?}..{:?} after Draw",
            cache.bounds_min, cache.bounds_max, drawn_min, drawn_max
        );

        assert!(mesh.undo());
        cache.sync(&mut mesh);
        assert!(
            (cache.bounds_max[2] - orig_max[2]).abs() < 1e-5 && (cache.bounds_min[2] - orig_min[2]).abs() < 1e-5,
            "cache bounds {:?}..{:?} must shrink back to {:?}..{:?} after Draw undo",
            cache.bounds_min, cache.bounds_max, orig_min, orig_max
        );

        // Pull the +Z pole inward with negative Draw: bounds must tighten immediately on partial sync.
        mesh.begin_sculpt_stroke(crate::BrushKind::Draw, [0.0, 0.0, 1.0]);
        let indent = crate::BrushParams {
            kind: crate::BrushKind::Draw,
            radius: 0.35,
            strength: -0.5,
            ..Default::default()
        };
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], indent);
        mesh.end_sculpt_stroke();
        cache.sync(&mut mesh);
        let (indent_min, indent_max) = mesh.local_bounds();
        assert!(indent_max[2] < orig_max[2] - 0.02);
        assert!(
            (cache.bounds_max[2] - indent_max[2]).abs() < 1e-5 && (cache.bounds_min[2] - indent_min[2]).abs() < 1e-5,
            "cache bounds {:?}..{:?} must tighten to {:?}..{:?} on inward sculpt",
            cache.bounds_min, cache.bounds_max, indent_min, indent_max
        );
    }

    #[test]
    fn screen_shape_aabb_cull_matches_dense_box_circle_lasso_and_large_face_interior() {
        // Dense grid (>4096 faces) exercises the pre-projected vertex + 2D AABB cull fast path.
        let mut grid = crate::primitives::make_sculpt_grid(2.0, 2.0, 72, 72);
        grid.ensure_topology();
        assert!(grid.topo.as_ref().unwrap().live_face_count() > 4096);
        let id = Mesh::IDENTITY_MAT4;

        // Small box/circle/lasso in the center of the grid (rotated to XY via view_proj).
        let rot_xz_to_xy: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let f_box = select_in_screen_box(&mut grid, &rot_xz_to_xy, SelectionDomain::Face, [-0.15, -0.15], [0.15, 0.15], SelectOpMode::Replace, true);
        let e_box = select_in_screen_box(&mut grid, &rot_xz_to_xy, SelectionDomain::Edge, [-0.15, -0.15], [0.15, 0.15], SelectOpMode::Replace, true);
        let f_circ = select_in_screen_circle(&mut grid, &rot_xz_to_xy, SelectionDomain::Face, [0.0, 0.0], 0.15, 1.5, SelectOpMode::Replace, true);
        let e_circ = select_in_screen_circle(&mut grid, &rot_xz_to_xy, SelectionDomain::Edge, [0.0, 0.0], 0.15, 1.5, SelectOpMode::Replace, true);
        let lasso = [[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15], [-0.15, 0.15]];
        let f_lasso = select_in_screen_lasso(&mut grid, &rot_xz_to_xy, SelectionDomain::Face, &lasso, SelectOpMode::Replace, true);
        assert!(f_box > 10 && f_box < 500, "box face count={f_box}");
        assert!(e_box > f_box, "box edge count={e_box} vs face={f_box}");
        assert!(f_circ > 5 && f_circ < f_box, "aspect-scaled circle must select subset of box: {f_circ} vs {f_box}");
        assert!(e_circ > 5 && e_circ < e_box, "circle edge count={e_circ}");
        assert_eq!(f_lasso, f_box, "square lasso must match identical NDC box exactly");

        // Tiny selection strictly inside a single huge face must still select that face!
        let mut cube = crate::primitives::make_cube(2.0);
        cube.ensure_topology();
        let tiny_box = select_in_screen_box(&mut cube, &id, SelectionDomain::Face, [-0.01, -0.01], [0.01, 0.01], SelectOpMode::Replace, true);
        let tiny_circ = select_in_screen_circle(&mut cube, &id, SelectionDomain::Face, [0.0, 0.0], 0.01, 1.0, SelectOpMode::Replace, true);
        let tiny_lasso = [[-0.01, -0.01], [0.01, -0.01], [0.0, 0.01]];
        let tiny_l = select_in_screen_lasso(&mut cube, &id, SelectionDomain::Face, &tiny_lasso, SelectOpMode::Replace, true);
        assert_eq!(tiny_box, 2, "front & back cube faces enclose tiny box");
        assert_eq!(tiny_circ, 2, "front & back cube faces enclose tiny circle");
        assert_eq!(tiny_l, 2, "front & back cube faces enclose tiny lasso");
    }
}
