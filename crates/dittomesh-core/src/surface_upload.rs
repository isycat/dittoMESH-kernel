//! What a renderer has to send to bring its own copy of a mesh up to date.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::dirty::DirtyRange;
use crate::scene::{Mesh, MeshMode};
use crate::viewport::SurfaceRenderCache;

/// One part of a mesh's indices, drawn with the material of one slot.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialRun {
    pub slot: u32,
    pub first_index: u32,
    pub index_count: u32,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UploadMode {
    /// The reader already has everything.
    #[default]
    None = 0,
    /// The reader sends the ranges. Everything else it has is right.
    Ranges = 1,
    /// The reader sends all vertices and all indices.
    Whole = 2,
}

/// The answer to [`Mesh::take_surface_upload`]. The vertices are those of the mesh's surface cache.
#[derive(Debug, Default)]
pub struct SurfaceUpload {
    pub mode: UploadMode,
    /// Names what the reader holds once it has sent this. Never 0, and no two uploads share one.
    pub state: u64,
    /// Ranges of vertices that differ.
    pub vertex_ranges: Vec<DirtyRange>,
    /// Ranges of indices that differ.
    pub index_ranges: Vec<DirtyRange>,
    pub runs: Vec<MaterialRun>,
    /// The indices with the triangles of each run together, where the cache has them in another order.
    sorted: Vec<u32>,
    /// [`SurfaceRenderCache::signature`] in `state`.
    signature: [u64; 6],
    /// [`SurfaceRenderCache::layout`] in `state`.
    layout: u64,
    sculpted: bool,
}

impl SurfaceUpload {
    /// The indices in the order of the runs. `None` when they are in another order than the cache's and have not
    /// changed, because a sorted copy is made only to be sent.
    pub fn indices<'a>(&'a self, surface: &'a SurfaceRenderCache) -> Option<&'a [u32]> {
        if self.runs.len() <= 1 {
            Some(&surface.tri_indices)
        } else {
            (self.mode == UploadMode::Whole).then_some(&self.sorted)
        }
    }

    fn answer(&mut self, mode: UploadMode, surface: &SurfaceRenderCache) {
        static LAST_STATE: AtomicU64 = AtomicU64::new(0);
        self.mode = mode;
        if mode != UploadMode::None {
            self.state = LAST_STATE.fetch_add(1, Ordering::Relaxed) + 1;
        }
        self.signature = surface.signature();
        self.layout = surface.layout();
    }

    fn update(&mut self, surface: &mut SurfaceRenderCache, sculpted: bool, held: u64) {
        self.vertex_ranges.clear();
        self.index_ranges.clear();
        self.sorted = Vec::new();
        // Without this the ranges could lead on from something the reader never had.
        let known = held != 0 && held == self.state;
        let now = surface.signature();

        // After a topology change the cache may know exactly which parts differ, for a mesh drawn in one run. The slots
        // are looked at last, because that takes longer the more triangles there are.
        let patchable = known
            && self.runs.len() == 1
            && surface.patch_from(self.signature).is_some()
            && surface.tri_material_slots.iter().all(|&slot| slot == self.runs[0].slot);
        if patchable {
            std::mem::swap(&mut self.vertex_ranges, &mut surface.patch.vertex_ranges);
            std::mem::swap(&mut self.index_ranges, &mut surface.patch.index_ranges);
            self.runs[0].index_count = surface.tri_indices.len() as u32;
            self.answer(UploadMode::Ranges, surface);
            return;
        }

        let same_indices = known && self.sculpted == sculpted && self.layout == surface.layout();
        // The first number of a signature counts moves of vertices.
        let moved = self.signature[0] != now[0];
        if !same_indices {
            self.sculpted = sculpted;
            self.sort_runs(&surface.tri_indices, &surface.tri_material_slots);
            self.answer(UploadMode::Whole, surface);
        } else if surface.dirty_render_full || !surface.dirty_render_ranges.is_empty() || moved {
            if surface.dirty_render_full || surface.dirty_render_ranges.is_empty() {
                self.vertex_ranges.push(DirtyRange::new(0, surface.vertices.len() as u32));
            } else {
                std::mem::swap(&mut self.vertex_ranges, &mut surface.dirty_render_ranges);
            }
            self.answer(UploadMode::Ranges, surface);
        } else {
            self.answer(UploadMode::None, surface);
        }
    }

    fn sort_runs(&mut self, indices: &[u32], slots: &[u32]) {
        self.runs.clear();
        let triangles = indices.len() / 3;
        if triangles == 0 {
            return;
        }
        let first = slots.first().copied().unwrap_or(0);
        if slots.len() != triangles || slots.iter().all(|&slot| slot == first) {
            self.runs.push(MaterialRun { slot: first, first_index: 0, index_count: indices.len() as u32 });
            return;
        }
        let max_slot = slots.iter().copied().max().unwrap_or(0) as usize;
        if max_slot < 4096 {
            let mut stack_counts = [0u32; 256];
            let mut heap_counts;
            let counts: &mut [u32] = if max_slot < 256 {
                &mut stack_counts[..=max_slot]
            } else {
                heap_counts = vec![0u32; max_slot + 1];
                &mut heap_counts
            };
            for &s in slots {
                counts[s as usize] += 1;
            }
            let mut stack_offsets = [0u32; 256];
            let mut heap_offsets;
            let offsets: &mut [u32] = if max_slot < 256 {
                &mut stack_offsets[..=max_slot]
            } else {
                heap_offsets = vec![0u32; max_slot + 1];
                &mut heap_offsets
            };
            let mut cursor = 0u32;
            for (slot, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    offsets[slot] = cursor;
                    let idx_cnt = cnt * 3;
                    self.runs.push(MaterialRun { slot: slot as u32, first_index: cursor, index_count: idx_cnt });
                    cursor += idx_cnt;
                }
            }
            self.sorted.clear();
            self.sorted.reserve(indices.len());
            // SAFETY: `u32` is Copy and every index `0..indices.len()` is written once below.
            unsafe { self.sorted.set_len(indices.len()) };
            for (t, &s) in slots.iter().enumerate() {
                let dst = offsets[s as usize] as usize;
                offsets[s as usize] += 3;
                let src = t * 3;
                self.sorted[dst] = indices[src];
                self.sorted[dst + 1] = indices[src + 1];
                self.sorted[dst + 2] = indices[src + 2];
            }
            return;
        }
        let mut order: Vec<u32> = (0..triangles as u32).collect();
        order.sort_by_key(|&t| slots[t as usize]);
        self.sorted.reserve_exact(indices.len());
        for t in order {
            let (t, at) = (t as usize, self.sorted.len() as u32);
            match self.runs.last_mut() {
                Some(run) if run.slot == slots[t] => run.index_count += 3,
                _ => self.runs.push(MaterialRun { slot: slots[t], first_index: at, index_count: 3 }),
            }
            self.sorted.extend_from_slice(&indices[t * 3..t * 3 + 3]);
        }
    }
}

impl Mesh {
    /// Brings the surface cache up to date and works out what a reader has to send whose buffers are in the state
    /// `held`, `0` for none.
    ///
    /// The cache has one record of what changed, which this uses up. So only one reader may take a mesh's changes: one
    /// that sends them some other way, such as the `dittomesh-gpu` viewport, must not draw the same mesh.
    pub fn take_surface_upload(&mut self, held: u64) {
        let mut surface = std::mem::take(&mut self.surface_cache);
        surface.sync_with_modifiers(self);
        // The cache writes only what these mark, so they may go only now that it has read them.
        self.clear_gpu_dirty_ranges();
        self.surface_upload.update(&mut surface, self.mode == MeshMode::Sculpt, held);
        surface.dirty_render_full = false;
        surface.dirty_render_ranges.clear();
        surface.patch.clear();
        self.surface_cache = surface;
    }

    /// The answer of the last [`Self::take_surface_upload`].
    pub fn surface_upload(&self) -> &SurfaceUpload {
        &self.surface_upload
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::{AttrColumn, AttrDomain, semantic};
    use crate::primitives;
    use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};
    use crate::zig_ffi::MoonshineVertex48;

    /// A renderer's buffers, filled only with what it was told to send.
    #[derive(Default)]
    struct Reader {
        vertices: Vec<u8>,
        indices: Vec<u32>,
        runs: Vec<MaterialRun>,
        state: u64,
        sent: usize,
        modes: [usize; 3],
    }

    fn bytes(vertices: &[MoonshineVertex48]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(vertices.as_ptr().cast(), std::mem::size_of_val(vertices)) }
    }

    impl Reader {
        fn read(&mut self, mesh: &mut Mesh) -> UploadMode {
            mesh.take_surface_upload(self.state);
            let (upload, surface) = (mesh.surface_upload(), &mesh.surface_cache);
            let vertices = bytes(&surface.vertices);
            match upload.mode {
                UploadMode::None => assert_eq!(upload.state, self.state),
                UploadMode::Whole => {
                    self.vertices = vertices.to_vec();
                    self.indices = upload.indices(surface).expect("a whole upload has indices").to_vec();
                    self.sent += vertices.len();
                }
                UploadMode::Ranges => {
                    self.vertices.resize(vertices.len(), 0xAA);
                    for r in &upload.vertex_ranges {
                        let part = r.start as usize * 48..r.end() as usize * 48;
                        self.vertices[part.clone()].copy_from_slice(&vertices[part.clone()]);
                        self.sent += part.len();
                    }
                    self.indices.resize(surface.tri_indices.len(), u32::MAX);
                    for r in &upload.index_ranges {
                        let part = r.start as usize..r.end() as usize;
                        self.indices[part.clone()].copy_from_slice(&upload.indices(surface).expect("one run")[part]);
                    }
                }
            }
            self.runs.clone_from(&upload.runs);
            self.state = upload.state;
            self.modes[upload.mode as usize] += 1;
            upload.mode
        }

        /// Reads the changes and compares the buffers with the whole mesh.
        fn follow(&mut self, mesh: &mut Mesh, what: &str) -> UploadMode {
            let mode = self.read(mesh);
            let surface = &mesh.surface_cache;
            let mut whole = SurfaceUpload::default();
            whole.sort_runs(&surface.tri_indices, &surface.tri_material_slots);
            whole.mode = UploadMode::Whole;
            assert!(self.vertices == bytes(&surface.vertices), "{what}: vertices differ from the mesh's");
            assert!(self.indices == whole.indices(surface).unwrap(), "{what}: indices differ from the mesh's");
            assert_eq!(self.runs, whole.runs, "{what}");
            mode
        }
    }

    fn sculpt_sphere(uv_seams: bool) -> Mesh {
        let mut mesh = primitives::make_icosphere(1.0, 5);
        mesh.geom.recompute_normals_full();
        if uv_seams {
            mesh.uv_project_box(1.0);
        }
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        mesh
    }

    fn brush() -> BrushParams {
        BrushParams { kind: BrushKind::Draw, falloff: FalloffCurve::Smooth, radius: 0.15, strength: 0.4, ..Default::default() }
    }

    fn point(step: usize) -> [f32; 3] {
        let angle = step as f32 * 0.21;
        [angle.sin(), 0.0, angle.cos()]
    }

    fn dab(mesh: &mut Mesh, at: [f32; 3]) {
        mesh.begin_sculpt_stroke(BrushKind::Draw, at);
        mesh.sculpt_dab(at, at, brush());
        mesh.end_sculpt_stroke();
    }

    /// Gives every other triangle's face the second of two materials.
    fn two_materials(mesh: &mut Mesh) {
        mesh.ensure_topology();
        let faces = mesh.topo.as_ref().unwrap().total_face_slots();
        let slots = (0..faces as u32).map(|f| f % 2).collect();
        mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(slots));
        mesh.material_names = vec!["Body".into(), "Trim".into()];
        mesh.dirty.attribute_generation += 1;
    }

    #[test]
    fn dabs_and_their_undo_send_a_small_part_of_the_vertices() {
        for uv_seams in [false, true] {
            let mut mesh = sculpt_sphere(uv_seams);
            let mut reader = Reader::default();
            assert_eq!(reader.follow(&mut mesh, "first"), UploadMode::Whole);
            assert_eq!(reader.follow(&mut mesh, "unchanged"), UploadMode::None);
            let whole = std::mem::take(&mut reader.sent);
            for step in 0..12 {
                dab(&mut mesh, point(step));
                assert_eq!(reader.follow(&mut mesh, "dab"), UploadMode::Ranges);
            }
            assert!(reader.sent > 0 && reader.sent < whole * 4, "{} bytes for 12 dabs on a mesh of {whole}", reader.sent);
            for _ in 0..6 {
                assert!(mesh.undo());
                reader.follow(&mut mesh, "undo");
            }
            for _ in 0..3 {
                assert!(mesh.redo());
                reader.follow(&mut mesh, "redo");
            }
        }
    }

    #[test]
    fn dynamic_topology_is_followed_through_splits_collapses_and_undo() {
        for uv_seams in [false, true] {
            let mut mesh = sculpt_sphere(uv_seams);
            let mut reader = Reader::default();
            reader.follow(&mut mesh, "first");
            for step in 0..36 {
                let at = point(step);
                mesh.dyntopo_refine_in_sphere(at, 0.2, if step % 3 == 2 { 0.11 } else { 0.022 });
                if step % 5 == 4 {
                    reader.follow(&mut mesh, "refine alone");
                }
                dab(&mut mesh, at);
                reader.follow(&mut mesh, "refine and dab");
            }
            assert!(reader.modes[UploadMode::Ranges as usize] >= 26, "most steps send only what changed: {:?}", reader.modes);
            while mesh.undo() {
                reader.follow(&mut mesh, "undo");
            }
            while mesh.redo() {
                reader.follow(&mut mesh, "redo");
            }
        }
    }

    #[test]
    fn materials_are_drawn_in_runs() {
        let mut mesh = sculpt_sphere(false);
        two_materials(&mut mesh);
        let mut reader = Reader::default();
        assert_eq!(reader.follow(&mut mesh, "first"), UploadMode::Whole);
        assert_eq!(reader.runs.iter().map(|r| r.slot).collect::<Vec<_>>(), [0, 1]);
        dab(&mut mesh, point(0));
        assert_eq!(reader.follow(&mut mesh, "dab"), UploadMode::Ranges);
        mesh.dyntopo_refine_in_sphere(point(1), 0.2, 0.022);
        reader.follow(&mut mesh, "refine");
        mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(vec![0; mesh.topo.as_ref().map_or(0, |t| t.total_face_slots())]));
        mesh.dirty.attribute_generation += 1;
        reader.follow(&mut mesh, "back to one material");
    }

    #[test]
    fn modes_and_modifiers_are_followed() {
        let mut mesh = sculpt_sphere(true);
        let mut reader = Reader::default();
        reader.follow(&mut mesh, "sculpt");
        for mode in [MeshMode::Object, MeshMode::Edit, MeshMode::Sculpt] {
            mesh.set_mode(mode);
            reader.follow(&mut mesh, "mode");
        }
        mesh.set_mode(MeshMode::Object);
        mesh.modifiers.push("smooth", crate::modifiers::Modifier::Smooth { strength: 0.3, iterations: 1 });
        reader.follow(&mut mesh, "modifier");
        mesh.modifiers.clear();
        reader.follow(&mut mesh, "without modifier");
    }

    #[test]
    fn a_reader_that_missed_an_upload_gets_the_whole_mesh() {
        let mut mesh = sculpt_sphere(false);
        let (mut reader, mut other) = (Reader::default(), Reader::default());
        reader.follow(&mut mesh, "first");
        dab(&mut mesh, point(0));
        assert_eq!(other.follow(&mut mesh, "another reader"), UploadMode::Whole);
        dab(&mut mesh, point(1));
        assert_eq!(reader.follow(&mut mesh, "after the other"), UploadMode::Whole);
    }

    #[test]
    fn an_empty_mesh_has_nothing_to_draw() {
        let mut mesh = Mesh::from_triangles("empty", &[], &[]);
        let mut reader = Reader::default();
        reader.follow(&mut mesh, "empty");
        assert!(reader.runs.is_empty() && reader.vertices.is_empty());
    }

    /// Every triangle corner must draw what a copy built from scratch draws, with the same material.
    fn assert_as_if_new(mesh: &Mesh, what: &str) {
        let mut twin = mesh.clone();
        twin.surface_cache = SurfaceRenderCache::default();
        twin.take_surface_upload(0);
        let corners = |surface: &SurfaceRenderCache| surface.tri_indices.iter().map(|&i| surface.vertices[i as usize]).collect::<Vec<_>>();
        let (held, new) = (&mesh.surface_cache, &twin.surface_cache);
        assert!(bytes(&corners(held)) == bytes(&corners(new)), "{what}: differs from a new copy");
        assert_eq!(held.tri_material_slots, new.tri_material_slots, "{what}");
        assert_eq!((held.bounds_min, held.bounds_max), (new.bounds_min, new.bounds_max), "{what}");
    }

    #[test]
    fn edits_that_keep_the_triangles_send_what_changed() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        mesh.uv_project_box(1.0);
        mesh.set_mode(MeshMode::Edit);
        let mut reader = Reader::default();
        assert_eq!(reader.follow(&mut mesh, "first"), UploadMode::Whole);

        mesh.attrs.face_select.set(5, true);
        mesh.dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::SELECTION, None);
        assert_eq!(reader.follow(&mut mesh, "selection"), UploadMode::None);

        assert!(mesh.uv_select_island_at(0.3, 0.3, false) > 0);
        for step in 0..4 {
            mesh.uv_transform_selected(0.013, 0.007, 0.1, 1.05, 0.97, step == 0);
            assert_eq!(reader.follow(&mut mesh, "island"), UploadMode::Ranges);
            assert_as_if_new(&mesh, "island");
        }
        assert!(mesh.undo());
        reader.follow(&mut mesh, "undo");
        assert_as_if_new(&mesh, "undo");

        // Vertices that come to share a place in the UVs, and leave it again.
        let uvs = mesh.attrs.uv0_corner().unwrap().to_vec();
        for (what, uvs) in [("one place", vec![[0.5; 2]; uvs.len()]), ("apart", uvs)] {
            mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
            mesh.dirty.attribute_generation += 1;
            reader.follow(&mut mesh, what);
            assert_as_if_new(&mesh, what);
        }

        let faces = mesh.topo.as_ref().map_or(mesh.geom.tri_count(), |t| t.total_face_slots());
        for (what, crease, smooth) in [("creased", 0.999, 1), ("smooth", -1.0, 1), ("flat", -1.0, 0), ("smooth again", -1.0, 1)] {
            mesh.attrs.set_column(AttrDomain::Mesh, "auto_smooth_cos", AttrColumn::F32(vec![crease]));
            mesh.attrs.set_column(AttrDomain::Face, "face_smooth", AttrColumn::U32(vec![smooth; faces]));
            mesh.dirty.attribute_generation += 1;
            reader.follow(&mut mesh, what);
            assert_as_if_new(&mesh, what);
        }

        two_materials(&mut mesh);
        assert_eq!(reader.follow(&mut mesh, "materials"), UploadMode::Whole);
        assert_as_if_new(&mesh, "materials");
    }

    #[test]
    fn a_drag_with_a_selection_in_between_ends_as_if_new() {
        let mut mesh = primitives::make_cylinder(0.5, 1.0, 24, true);
        mesh.set_mode(MeshMode::Edit);
        let mut reader = Reader::default();
        reader.follow(&mut mesh, "first");
        for (round, height) in [0.4f32, -0.4, 0.05, 3.0].into_iter().enumerate() {
            mesh.attrs.vert_select.clear_all();
            for v in 0..5 {
                mesh.attrs.vert_select.set((round * 7 + v) % mesh.geom.vertex_count(), true);
            }
            mesh.dirty.attribute_generation += 1;
            let mut drag = crate::viewport::EditTransformSession::default();
            assert!(drag.begin(&mesh) > 0);
            for part in [0.3, 1.0] {
                let mut matrix = [0.0; 16];
                for k in 0..4 {
                    matrix[k * 5] = 1.0;
                }
                matrix[13] = height * part;
                drag.update(&mut mesh, &matrix);
                reader.follow(&mut mesh, "drag");
            }
            mesh.dirty.attribute_generation += 1;
            reader.follow(&mut mesh, "selection within a drag");
            assert!(drag.end(&mut mesh));
            reader.follow(&mut mesh, "end");
            assert_as_if_new(&mesh, "end");
        }
    }

    #[test]
    fn mask_and_colour_dabs_send_a_small_part_of_the_vertices() {
        for uv_seams in [false, true] {
            let mut mesh = sculpt_sphere(uv_seams);
            let mut reader = Reader::default();
            reader.follow(&mut mesh, "first");
            let whole = std::mem::take(&mut reader.sent);
            for (step, kind) in [BrushKind::Mask, BrushKind::VertexPaint, BrushKind::PaintSmear].into_iter().cycle().take(12).enumerate() {
                let at = point(step);
                mesh.begin_sculpt_stroke(kind, at);
                mesh.sculpt_dab(at, at, BrushParams { kind, ..brush() });
                mesh.end_sculpt_stroke();
                assert_ne!(reader.follow(&mut mesh, "dab"), UploadMode::Whole, "{kind:?}");
            }
            assert!(reader.sent > 0 && reader.sent < whole * 4, "{} bytes for 12 dabs on a mesh of {whole}", reader.sent);
        }
    }
}
