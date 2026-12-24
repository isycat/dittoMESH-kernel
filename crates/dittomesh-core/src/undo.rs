//! Delta-compressed, zero-GC Undo/Redo stack (`O(touched)` for sculpt strokes, compact snapshots for topology edits).

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyRange, DirtyTracker};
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
            Self::FullSnapshot { geom, attrs, .. } => geom.held_bytes() + attrs.held_bytes(),
            Self::MeshDelta { delta, .. } => delta.held_bytes(),
        }
    }
}

/// Bounded undo/redo history with instant O(modified) sculpt stroke undo.
#[derive(Debug, Clone)]
pub struct UndoStack {
    undo: Vec<UndoEntry>,
    redo: Vec<UndoEntry>,
    pub max_steps: usize,
    pub max_bytes: usize,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new(64, 512 * 1024 * 1024)
    }
}

impl UndoStack {
    pub fn new(max_steps: usize, max_bytes: usize) -> Self {
        Self {
            undo: Vec::new(),
            redo: Vec::new(),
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

    /// Label of undo entry `idx` (`0` = oldest, `undo_len() - 1` = next to undo).
    #[inline]
    pub fn undo_label(&self, idx: usize) -> Option<&'static str> {
        self.undo.get(idx).map(UndoEntry::label)
    }

    /// Label of redo entry `idx` (`0` = oldest, `redo_len() - 1` = next to redo).
    #[inline]
    pub fn redo_label(&self, idx: usize) -> Option<&'static str> {
        self.redo.get(idx).map(UndoEntry::label)
    }

    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }

    pub fn push(&mut self, entry: UndoEntry) {
        self.redo.clear();
        self.undo.push(entry);
        self.enforce_budget();
    }

    /// Takes the newest entry off the stack if it is a whole-mesh snapshot, and gives its parts.
    pub fn take_last_snapshot(&mut self) -> Option<(&'static str, GeometryStore, Option<HalfEdgeMesh>, AttributeStore)> {
        if !matches!(self.undo.last(), Some(UndoEntry::FullSnapshot { .. })) {
            return None;
        }
        match self.undo.pop() {
            Some(UndoEntry::FullSnapshot { label, geom, topo, attrs }) => Some((label, geom, topo, attrs)),
            _ => None,
        }
    }

    /// Puts an entry on the stack in place of one just taken off it: what can be redone stays.
    pub fn put_back(&mut self, entry: UndoEntry) {
        self.undo.push(entry);
        self.enforce_budget();
    }

    /// Whether the entry next to undo, or with `redo` the one next to redo, fits only the vertex
    /// numbering the mesh has now: every kind but a whole copy of the mesh names vertices by number.
    pub fn next_names_vertices(&self, redo: bool) -> bool {
        let next = if redo { self.redo.last() } else { self.undo.last() };
        next.is_some_and(|entry| !matches!(entry, UndoEntry::FullSnapshot { .. }))
    }

    /// Puts a whole copy of the mesh in place of the entry next to undo, or with `redo` of the one
    /// next to redo. The copy is the mesh as that entry leaves it.
    pub fn replace_next_with_snapshot(&mut self, redo: bool, geom: GeometryStore, topo: Option<HalfEdgeMesh>, attrs: AttributeStore) {
        let stack = if redo { &mut self.redo } else { &mut self.undo };
        if let Some(entry) = stack.last_mut() {
            *entry = UndoEntry::FullSnapshot { label: entry.label(), geom, topo, attrs };
        }
        if !redo {
            self.enforce_budget();
        }
    }

    /// Whether the entry next to undo, or with `redo` the one next to redo, holds only the parts of
    /// the mesh that a topology-changing stroke changed.
    pub fn next_is_delta(&self, redo: bool) -> bool {
        let next = if redo { self.redo.last() } else { self.undo.last() };
        matches!(next, Some(UndoEntry::MeshDelta { .. }))
    }

    /// Whether the newest entry holds only the parts of the mesh that a stroke changed.
    pub fn last_is_delta(&self) -> bool {
        matches!(self.undo.last(), Some(UndoEntry::MeshDelta { .. }))
    }

    /// The bytes the entries to undo hold.
    pub fn held_bytes(&self) -> usize {
        self.undo.iter().map(UndoEntry::approx_bytes).sum()
    }

    fn enforce_budget(&mut self) {
        while self.undo.len() > self.max_steps {
            self.undo.remove(0);
        }
        let mut total: usize = self.undo.iter().map(UndoEntry::approx_bytes).sum();
        while total > self.max_bytes && self.undo.len() > 1 {
            total -= self.undo.remove(0).approx_bytes();
        }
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
        let Some(entry) = self.undo.pop() else {
            return false;
        };
        let inverse = apply_and_invert(entry, geom, topo, attrs, pbvh, dirty);
        self.redo.push(inverse);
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
        let Some(entry) = self.redo.pop() else {
            return false;
        };
        let inverse = apply_and_invert(entry, geom, topo, attrs, pbvh, dirty);
        self.undo.push(inverse);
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
            let mut dirty_tris = Vec::new();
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
                if pbvh.valid && (leaf.leaf_index as usize) < pbvh.leaf_count() {
                    let r = unsafe {
                        crate::zig_ffi::dm_zig_compute_aabb_range(
                            geom.px.as_ptr().add(s),
                            geom.py.as_ptr().add(s),
                            geom.pz.as_ptr().add(s),
                            leaf.count as usize,
                        )
                    };
                    pbvh.set_leaf_aabb(leaf.leaf_index as usize, crate::geometry::Aabb::from_zig(r));
                    dirty_tris.extend_from_slice(pbvh.leaf_boundary_verts_slice(leaf.leaf_index as usize));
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
                pbvh.refit_hierarchy();
            }
            DirtyTracker::coalesce_ranges(&mut ranges);
            let boundary_ranges = geom.recompute_normals_for_ranges_with_boundary(
                &ranges,
                &[],
                if pbvh.valid { Some(&dirty_tris) } else { None },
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
            for (k, &v) in verts.iter().enumerate() {
                let vi = v as usize;
                if vi < vc && k < positions.len() {
                    std::mem::swap(&mut geom.px[vi], &mut positions[k][0]);
                    std::mem::swap(&mut geom.py[vi], &mut positions[k][1]);
                    std::mem::swap(&mut geom.pz[vi], &mut positions[k][2]);
                }
            }
            pbvh.invalidate();
            geom.update_touched_vertices_local(&verts, dirty);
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
            let prev_geom = std::mem::replace(geom, saved_geom);
            let prev_topo = std::mem::replace(topo, saved_topo);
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
