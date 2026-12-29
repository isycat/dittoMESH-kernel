//! Delta-compressed, zero-GC Undo/Redo stack (`O(touched)` for sculpt strokes, compact snapshots for topology edits).

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
use crate::edit_history::MeshExtras;
use crate::geometry::GeometryStore;
use crate::mesh_delta::MeshDelta;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;

/// Pre-stroke snapshot of a single contiguous PBVH leaf's positions.
#[derive(Debug, Clone)]
pub struct LeafPosDelta {
    pub leaf_index: u32,
    pub start: u32,
    pub count: u32,
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
}

/// Pre-stroke snapshot of a single contiguous PBVH leaf's scalar channel (mask or weight).
#[derive(Debug, Clone)]
pub struct LeafScalarDelta {
    pub start: u32,
    pub count: u32,
    pub values: Vec<f32>,
}

/// Reversible mesh edit entry stored on the undo/redo stack.
#[derive(Debug, Clone)]
pub enum UndoEntry {
    /// Localized O(modified) sculpt position delta (only leaves touched by the stroke!).
    SculptPositions {
        label: &'static str,
        leaves: Vec<LeafPosDelta>,
    },
    /// Localized O(modified) sculpt mask delta.
    SculptMask {
        label: &'static str,
        leaves: Vec<LeafScalarDelta>,
    },
    /// Localized O(modified) Edit Mode vertex position delta (avoids cloning 100+ MB topology on gizmo drag!).
    VertexPositionsDelta {
        label: &'static str,
        verts: Vec<u32>,
        positions: Vec<[f32; 3]>,
    },
    /// Full state snapshot used for topology-changing edit operations (extrude, subdivide, bevel, delete).
    FullSnapshot {
        label: &'static str,
        geom: GeometryStore,
        topo: Option<HalfEdgeMesh>,
        attrs: AttributeStore,
    },
    /// The parts of the mesh that a topology-changing stroke changed, as they were on the other
    /// side of it.
    MeshDelta {
        label: &'static str,
        delta: Box<MeshDelta>,
    },
}

impl UndoEntry {
    /// Builds a parallel full-state snapshot omitting derived caches (packed vertices, adjacency, `edge_map`).
    pub fn snapshot(
        label: &'static str,
        geom: &GeometryStore,
        topo: Option<&HalfEdgeMesh>,
        attrs: &AttributeStore,
    ) -> Self {
        Self::FullSnapshot {
            label,
            geom: geom.clone_for_undo(),
            topo: topo.map(HalfEdgeMesh::clone_for_undo),
            attrs: attrs.clone_for_undo(),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::SculptPositions { label, .. }
            | Self::SculptMask { label, .. }
            | Self::VertexPositionsDelta { label, .. }
            | Self::FullSnapshot { label, .. }
            | Self::MeshDelta { label, .. } => label,
        }
    }

    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::SculptPositions { leaves, .. } => {
                leaves.iter().map(|l| l.count as usize * 12 + 48).sum()
            }
            Self::SculptMask { leaves, .. } => {
                leaves.iter().map(|l| l.count as usize * 4 + 32).sum()
            }
            Self::VertexPositionsDelta { verts, positions, .. } => {
                verts.len() * 4 + positions.len() * 12 + 48
            }
            Self::FullSnapshot { geom, topo, attrs, .. } => {
                geom.held_bytes() + topo.as_ref().map_or(0, HalfEdgeMesh::held_bytes) + attrs.held_bytes()
            }
            Self::MeshDelta { delta, .. } => delta.held_bytes(),
        }
    }
}

/// The most that the steps of one mesh may hold. The oldest are forgotten beyond it.
#[cfg(target_pointer_width = "32")]
const HISTORY_BUDGET: usize = 512 << 20;
#[cfg(not(target_pointer_width = "32"))]
const HISTORY_BUDGET: usize = 1 << 30;

/// One step of the history: what brings the mesh to its other side.
#[derive(Debug, Clone)]
struct Step {
    entry: UndoEntry,
    /// What the mesh holds beside its geometry, for an edit that may have changed it.
    extras: Option<Box<MeshExtras>>,
    /// The sculpt layer that a stroke was recorded into.
    layer: Option<usize>,
    /// Whether the mesh had creases before this stroke smoothed its shading.
    smoothed: bool,
}

impl Step {
    fn approx_bytes(&self) -> usize {
        self.entry.approx_bytes() + self.extras.as_ref().map_or(0, |extras| extras.approx_bytes())
    }
}

impl From<UndoEntry> for Step {
    fn from(entry: UndoEntry) -> Self {
        Self { entry, extras: None, layer: None, smoothed: false }
    }
}

/// Bounded undo/redo history with instant O(modified) sculpt stroke undo.
#[derive(Debug, Clone)]
pub struct UndoStack {
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// Steps given up at the old end, to keep within the limits.
    given_up: u64,
    /// What could be redone when a newer step took its place, and the position it did so at. If that
    /// step turns out to have changed nothing or is cancelled, it can be redone again.
    cleared: Option<(u64, Vec<Step>)>,
    pub max_steps: usize,
    pub max_bytes: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(1000, HISTORY_BUDGET)
    }
}

impl UndoStack {
    pub fn new(max_steps: usize, max_bytes: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
            given_up: 0,
            cleared: None,
            max_steps,
            max_bytes,
        }
    }

    #[inline]
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub fn redo_len(&self) -> usize {
        self.redo.len()
    }

    /// How many steps lie behind the mesh, counting those that were given up.
    #[inline]
    pub fn position(&self) -> u64 {
        self.given_up + self.undo.len() as u64
    }

    /// Whether undoing or redoing can get to a position.
    pub fn reaches(&self, position: u64) -> bool {
        (self.given_up..=self.position() + self.redo.len() as u64).contains(&position)
    }

    /// Label of undo entry `idx` (`0` = oldest, `undo_len() - 1` = next to undo).
    #[inline]
    pub fn undo_label(&self, idx: usize) -> Option<&'static str> {
        self.undo.get(idx).map(|step| step.entry.label())
    }

    /// Label of redo entry `idx` (`0` = oldest, `redo_len() - 1` = next to redo).
    #[inline]
    pub fn redo_label(&self, idx: usize) -> Option<&'static str> {
        self.redo.get(idx).map(|step| step.entry.label())
    }

    pub fn clear(&mut self) {
        self.given_up = self.position();
        self.undo.clear();
        self.redo.clear();
        self.cleared = None;
    }

    pub fn push(&mut self, entry: UndoEntry) {
        self.push_step(entry.into());
    }

    /// Takes the newest step out of the history without undoing it.
    pub(crate) fn take_last(&mut self) -> Option<UndoEntry> {
        self.undo.pop().map(|step| step.entry)
    }

    /// Pushes a whole-mesh snapshot with what the mesh held beside its geometry.
    pub(crate) fn push_with_extras(&mut self, entry: UndoEntry, extras: Box<MeshExtras>) {
        self.push_step(Step { entry, extras: Some(extras), layer: None, smoothed: false });
    }

    fn push_step(&mut self, mut step: Step) {
        if let UndoEntry::FullSnapshot { geom, topo, .. } = &mut step.entry {
            geom.drop_derived_caches();
            if let Some(topo) = topo {
                topo.drop_edge_map();
            }
        }
        if !self.redo.is_empty() {
            self.cleared = Some((self.position(), std::mem::take(&mut self.redo)));
        }
        self.undo.push(step);
        self.enforce_budget();
    }

    /// Notes that the newest step was recorded into a sculpt layer.
    pub(crate) fn note_layer(&mut self, layer: Option<usize>) {
        if let Some(step) = self.undo.last_mut() {
            step.layer = layer;
        }
    }

    /// Notes that the newest step, a stroke, made the shading of a mesh with creases smooth.
    pub(crate) fn note_smoothed(&mut self) {
        if let Some(step) = self.undo.last_mut() {
            step.smoothed = true;
        }
    }

    pub(crate) fn last_step_smoothed(&mut self, redone: bool) -> bool {
        self.last_step(redone).is_some_and(|step| step.smoothed)
    }

    /// The label of the newest step after a position.
    pub(crate) fn label_since(&self, position: u64) -> Option<&'static str> {
        (self.position() > position).then(|| self.undo.last().map(|step| step.entry.label())).flatten()
    }

    /// Drops the steps after a position without undoing them.
    pub(crate) fn truncate(&mut self, position: u64) {
        self.undo.truncate(position.saturating_sub(self.given_up) as usize);
    }

    /// Drops the steps after a position because they changed nothing.
    pub(crate) fn give_up_since(&mut self, position: u64) {
        self.truncate(position);
        self.bring_back_cleared();
    }

    /// Drops what was just undone, so that it can't be redone.
    pub(crate) fn give_up_undone(&mut self) {
        if self.cleared.as_ref().is_some_and(|(at, _)| *at == self.position()) {
            self.bring_back_cleared();
        } else {
            self.redo.clear();
        }
    }

    fn bring_back_cleared(&mut self) {
        if let Some((at, steps)) = self.cleared.take() {
            if at == self.position() {
                self.redo = steps;
            }
        }
    }

    /// Lets go of what a newer step took the place of.
    pub(crate) fn forget_cleared(&mut self) {
        self.cleared = None;
    }

    /// The step just taken: after a redo it is next to undo, and after an undo next to redo.
    fn last_step(&mut self, redone: bool) -> Option<&mut Step> {
        if redone { self.undo.last_mut() } else { self.redo.last_mut() }
    }

    pub(crate) fn take_extras_of_last_step(&mut self, redone: bool) -> Option<Box<MeshExtras>> {
        self.last_step(redone).and_then(|step| step.extras.take())
    }

    /// Leaves out of the newest step the vertex columns whose names begin with `prefix`, which were
    /// on the mesh only while the edit ran.
    pub(crate) fn drop_columns_of_last_step(&mut self, prefix: &str) {
        match self.undo.last_mut().map(|step| &mut step.entry) {
            Some(UndoEntry::FullSnapshot { attrs, .. }) => attrs.columns.retain(|(_, name), _| !name.starts_with(prefix)),
            Some(UndoEntry::MeshDelta { delta, .. }) => delta.drop_columns(prefix),
            _ => {}
        }
    }

    pub(crate) fn put_extras_of_last_step(&mut self, redone: bool, extras: Box<MeshExtras>) {
        if let Some(step) = self.last_step(redone) {
            step.extras = Some(extras);
        }
    }

    pub(crate) fn layer_of_last_step(&mut self, redone: bool) -> Option<usize> {
        self.last_step(redone).and_then(|step| step.layer)
    }

    /// Takes the newest entry off the stack if it is a whole-mesh snapshot, and gives its parts.
    pub fn take_last_snapshot(&mut self) -> Option<(&'static str, GeometryStore, Option<HalfEdgeMesh>, AttributeStore)> {
        if !matches!(self.undo.last(), Some(Step { entry: UndoEntry::FullSnapshot { .. }, .. })) {
            return None;
        }
        match self.undo.pop().map(|step| step.entry) {
            Some(UndoEntry::FullSnapshot { label, geom, topo, attrs }) => Some((label, geom, topo, attrs)),
            _ => None,
        }
    }

    /// Puts an entry on the stack in place of one just taken off it: what can be redone stays.
    pub fn put_back(&mut self, entry: UndoEntry) {
        self.undo.push(entry.into());
        self.enforce_budget();
    }

    fn next(&self, redo: bool) -> Option<&UndoEntry> {
        let next = if redo { self.redo.last() } else { self.undo.last() };
        next.map(|step| &step.entry)
    }

    /// Whether the entry next to undo, or with `redo` the one next to redo, fits only the vertex
    /// numbering the mesh has now: every kind but a whole copy of the mesh names vertices by number.
    pub fn next_names_vertices(&self, redo: bool) -> bool {
        self.next(redo).is_some_and(|entry| !matches!(entry, UndoEntry::FullSnapshot { .. }))
    }

    /// Whether going back, or with `redo` forward, reaches an entry that names faces by number before
    /// one that brings a whole mesh with its own numbers.
    pub fn next_names_faces(&self, redo: bool) -> bool {
        let steps = if redo { &self.redo } else { &self.undo };
        steps
            .iter()
            .rev()
            .take_while(|step| !matches!(step.entry, UndoEntry::FullSnapshot { .. }))
            .any(|step| matches!(step.entry, UndoEntry::MeshDelta { .. }))
    }

    /// Puts a whole copy of the mesh in place of the entry next to undo, or with `redo` of the one
    /// next to redo. The copy is the mesh as that entry leaves it.
    pub fn replace_next_with_snapshot(&mut self, redo: bool, geom: GeometryStore, mut topo: Option<HalfEdgeMesh>, attrs: AttributeStore) {
        topo.iter_mut().for_each(HalfEdgeMesh::drop_edge_map);
        let stack = if redo { &mut self.redo } else { &mut self.undo };
        if let Some(step) = stack.last_mut() {
            step.entry = UndoEntry::FullSnapshot { label: step.entry.label(), geom, topo, attrs };
        }
        if !redo {
            self.enforce_budget();
        }
    }

    /// Whether the entry next to undo, or with `redo` the one next to redo, holds only the parts of
    /// the mesh that a topology-changing stroke changed.
    pub fn next_is_delta(&self, redo: bool) -> bool {
        matches!(self.next(redo), Some(UndoEntry::MeshDelta { .. }))
    }

    /// Whether the newest entry holds only the parts of the mesh that a stroke changed.
    pub fn last_is_delta(&self) -> bool {
        self.next_is_delta(false)
    }

    /// The bytes the entries to undo hold.
    pub fn held_bytes(&self) -> usize {
        self.undo.iter().map(Step::approx_bytes).sum()
    }

    fn enforce_budget(&mut self) {
        self.keep_within(self.max_bytes);
    }

    /// Forgets the oldest steps until the entries to undo hold no more than `max_bytes`, but keeps the newest.
    pub(crate) fn keep_within(&mut self, max_bytes: usize) {
        let mut total = self.held_bytes();
        let mut surplus = 0;
        while self.undo.len() - surplus > self.max_steps || (total > max_bytes && self.undo.len() - surplus > 1) {
            total -= self.undo[surplus].approx_bytes();
            surplus += 1;
        }
        self.undo.drain(..surplus);
        self.given_up += surplus as u64;
    }

    /// Reverts the most recent edit, pushing its inverse onto the redo stack.
    pub fn undo(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        let Some(step) = self.undo.pop() else {
            return false;
        };
        let entry = apply_and_invert(step.entry, geom, topo, attrs, pbvh, dirty);
        self.redo.push(Step { entry, ..step });
        true
    }

    /// Re-applies the most recently undone edit.
    pub fn redo(
        &mut self,
        geom: &mut GeometryStore,
        topo: &mut Option<HalfEdgeMesh>,
        attrs: &mut AttributeStore,
        pbvh: &mut Pbvh,
        dirty: &mut DirtyTracker,
    ) -> bool {
        let Some(step) = self.redo.pop() else {
            return false;
        };
        let entry = apply_and_invert(step.entry, geom, topo, attrs, pbvh, dirty);
        self.undo.push(Step { entry, ..step });
        true
    }
}

fn apply_and_invert(
    entry: UndoEntry,
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
) -> UndoEntry {
    match entry {
        UndoEntry::SculptPositions { label, mut leaves } => {
            let mut ranges = Vec::with_capacity(leaves.len());
            let mut outside_verts = Vec::new();
            let vc = geom.vertex_count();
            for leaf in &mut leaves {
                let s = leaf.start as usize;
                let e = s + leaf.count as usize;
                if e > vc || leaf.px.len() < (e - s) || leaf.py.len() < (e - s) || leaf.pz.len() < (e - s) {
                    continue;
                }
                // Swap current positions with saved delta in-place -> zero extra allocation!
                for k in 0..(e - s) {
                    std::mem::swap(&mut geom.px[s + k], &mut leaf.px[k]);
                    std::mem::swap(&mut geom.py[s + k], &mut leaf.py[k]);
                    std::mem::swap(&mut geom.pz[s + k], &mut leaf.pz[k]);
                }
                ranges.push(DirtyRange::new(leaf.start, leaf.count));
                dirty.mark_vertex_range(
                    leaf.start,
                    leaf.count,
                    DirtyFlags::POSITIONS
                        .union(DirtyFlags::NORMALS)
                        .union(DirtyFlags::RENDER_PACKED),
                );
            }
            if pbvh.valid {
                // The triangles of a leaf reach to vertices of its neighbours, which must be back in place first.
                for leaf in &leaves {
                    let (index, s, count) = (leaf.leaf_index as usize, leaf.start as usize, leaf.count as usize);
                    if index >= pbvh.leaf_count() || s + count > vc {
                        continue;
                    }
                    let own = unsafe {
                        crate::zig_ffi::dm_zig_compute_aabb_range(
                            geom.px.as_ptr().add(s),
                            geom.py.as_ptr().add(s),
                            geom.pz.as_ptr().add(s),
                            count,
                        )
                    };
                    let mut aabb = crate::geometry::Aabb::from_zig(own);
                    let outside = pbvh.leaf_boundary_verts_slice(index);
                    for &v in outside.iter().filter(|&&v| (v as usize) < vc) {
                        aabb.expand_point(geom.vertex_pos(v));
                    }
                    outside_verts.extend_from_slice(outside);
                    pbvh.set_leaf_aabb(index, aabb);
                }
                pbvh.refit_hierarchy();
                if let Some(root) = pbvh.root_aabb() {
                    geom.aabb = root;
                } else {
                    geom.recompute_aabb();
                }
            } else {
                geom.recompute_aabb();
            }
            DirtyTracker::coalesce_ranges(&mut ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &ranges,
                if pbvh.valid { Some(&outside_verts) } else { None },
            );
            let nrm_flags = DirtyFlags::NORMALS.union(DirtyFlags::RENDER_PACKED);
            for br in boundary_ranges {
                dirty.mark_vertex_range(br.start, br.count, nrm_flags);
            }
            UndoEntry::SculptPositions { label, leaves }
        }
        UndoEntry::SculptMask { label, mut leaves } => {
            let n = geom.vertex_count();
            let mask = attrs.ensure_sculpt_mask(n);
            for leaf in &mut leaves {
                let s = leaf.start as usize;
                let cnt = leaf.count as usize;
                if s + cnt > mask.len() || leaf.values.len() < cnt {
                    continue;
                }
                for k in 0..cnt {
                    std::mem::swap(&mut mask[s + k], &mut leaf.values[k]);
                }
                dirty.mark_attribute_dirty(DirtyFlags::MASK, Some(DirtyRange::new(leaf.start, leaf.count)));
            }
            UndoEntry::SculptMask { label, leaves }
        }
        UndoEntry::VertexPositionsDelta { label, verts, mut positions } => {
            let vc = geom.vertex_count();
            let aabb_min = geom.aabb.min;
            let aabb_max = geom.aabb.max;
            let mut may_shrink = false;
            for (k, &v) in verts.iter().enumerate() {
                let vi = v as usize;
                if vi < vc && k < positions.len() {
                    let (ox, oy, oz) = (geom.px[vi], geom.py[vi], geom.pz[vi]);
                    let [nx, ny, nz] = positions[k];
                    if (ox <= aabb_min[0] && nx > ox)
                        || (ox >= aabb_max[0] && nx < ox)
                        || (oy <= aabb_min[1] && ny > oy)
                        || (oy >= aabb_max[1] && ny < oy)
                        || (oz <= aabb_min[2] && nz > oz)
                        || (oz >= aabb_max[2] && nz < oz)
                    {
                        may_shrink = true;
                    }
                    std::mem::swap(&mut geom.px[vi], &mut positions[k][0]);
                    std::mem::swap(&mut geom.py[vi], &mut positions[k][1]);
                    std::mem::swap(&mut geom.pz[vi], &mut positions[k][2]);
                }
            }
            pbvh.invalidate();
            geom.update_touched_vertices_local(&verts, dirty);
            if may_shrink {
                geom.recompute_aabb();
            }
            UndoEntry::VertexPositionsDelta { label, verts, positions }
        }
        UndoEntry::MeshDelta { label, mut delta } => {
            delta.swap(geom, topo, attrs);
            pbvh.invalidate();
            dirty.mark_all_dirty(geom.vertex_count() as u32);
            UndoEntry::MeshDelta { label, delta }
        }
        UndoEntry::FullSnapshot {
            label,
            geom: saved_geom,
            topo: saved_topo,
            attrs: saved_attrs,
        } => {
            let mut prev_geom = std::mem::replace(geom, saved_geom);
            prev_geom.drop_derived_caches();
            let mut prev_topo = std::mem::replace(topo, saved_topo);
            if let Some(kept) = &mut prev_topo {
                kept.drop_edge_map();
            }
            if let Some(shown) = topo {
                shown.ensure_edge_map();
            }
            let prev_attrs = std::mem::replace(attrs, saved_attrs);
            pbvh.invalidate();
            dirty.mark_all_dirty(geom.vertex_count() as u32);
            let _ = (AttrDomain::Vertex, semantic::SCULPT_MASK, AttrColumn::F32(Vec::new()));
            UndoEntry::FullSnapshot {
                label,
                geom: prev_geom,
                topo: prev_topo,
                attrs: prev_attrs,
            }
        }
    }
}
