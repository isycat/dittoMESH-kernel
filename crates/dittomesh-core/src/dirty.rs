//! Dirty-region tracking for localized GPU streaming, incremental normal updates, UV/paint dirtying, and undo.

/// Contiguous element range `[start, start + count)` that needs GPU re-upload or recomputation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirtyRange {
    pub start: u32,
    pub count: u32,
}

impl DirtyRange {
    #[inline]
    pub const fn new(start: u32, count: u32) -> Self {
        Self { start, count }
    }

    #[inline]
    pub const fn end(&self) -> u32 {
        self.start.saturating_add(self.count)
    }
}

/// Bitflags describing which subsystems / GPU buffers have dirty data since the last sync.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DirtyFlags(pub u32);

impl DirtyFlags {
    pub const NONE: Self = Self(0);
    pub const POSITIONS: Self = Self(1 << 0);
    pub const NORMALS: Self = Self(1 << 1);
    pub const TOPOLOGY: Self = Self(1 << 2);
    pub const RENDER_PACKED: Self = Self(1 << 3);
    pub const UVS: Self = Self(1 << 4);
    pub const COLORS_PAINT: Self = Self(1 << 5);
    pub const SKIN_WEIGHTS: Self = Self(1 << 6);
    pub const SELECTION: Self = Self(1 << 7);
    pub const MASK: Self = Self(1 << 8);
    pub const CAD_PROVENANCE: Self = Self(1 << 9);
    pub const ALL: Self = Self(0x3FF);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Tracks coalesced dirty vertex ranges and monotonic generation counters for zero-copy renderer sync.
#[derive(Debug, Clone, Default)]
pub struct DirtyTracker {
    pub flags: DirtyFlags,
    pub vertex_ranges: Vec<DirtyRange>,
    /// Monotonically incremented on every mutation (for cheap O(1) change detection across FFI).
    pub geometry_generation: u64,
    /// Monotonically incremented only when topology / index buffer changes (triggers index buffer re-upload).
    pub topology_generation: u64,
    /// Monotonically incremented when attributes (UV, vertex color, skin weights, mask) change.
    pub attribute_generation: u64,
    /// Pending GPU upload ranges since the last `consume_gpu_dirty_ranges()` call.
    gpu_ranges: Vec<DirtyRange>,
    gpu_full_upload: bool,
    /// The vertex count left by an operation that removed vertices and marked every vertex whose
    /// place or contents changed. The packed render buffer may then shrink to that count without
    /// packing every vertex again.
    tracked_shrink_to: Option<u32>,
}

impl DirtyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn mark_vertex_range(&mut self, start: u32, count: u32, flags: DirtyFlags) {
        if count == 0 {
            return;
        }
        self.flags = self.flags.union(flags);
        self.vertex_ranges.push(DirtyRange::new(start, count));
        if self.vertex_ranges.len() > 256 {
            Self::coalesce_ranges(&mut self.vertex_ranges);
        }
        if !self.gpu_full_upload {
            self.gpu_ranges.push(DirtyRange::new(start, count));
            if self.gpu_ranges.len() > 256 {
                Self::coalesce_ranges(&mut self.gpu_ranges);
            }
        }
        self.geometry_generation = self.geometry_generation.wrapping_add(1);
    }

    pub fn mark_positions_all_dirty(&mut self, vertex_count: u32) {
        self.flags = self.flags.union(
            DirtyFlags::POSITIONS
                .union(DirtyFlags::NORMALS)
                .union(DirtyFlags::RENDER_PACKED),
        );
        self.vertex_ranges.clear();
        if vertex_count > 0 {
            self.vertex_ranges.push(DirtyRange::new(0, vertex_count));
        }
        self.gpu_ranges.clear();
        self.gpu_full_upload = true;
        self.geometry_generation = self.geometry_generation.wrapping_add(1);
    }

    pub fn mark_all_dirty(&mut self, vertex_count: u32) {
        self.tracked_shrink_to = None;
        self.flags = DirtyFlags::ALL;
        self.vertex_ranges.clear();
        if vertex_count > 0 {
            self.vertex_ranges.push(DirtyRange::new(0, vertex_count));
        }
        self.gpu_ranges.clear();
        self.gpu_full_upload = true;
        self.geometry_generation = self.geometry_generation.wrapping_add(1);
        self.topology_generation = self.topology_generation.wrapping_add(1);
        self.attribute_generation = self.attribute_generation.wrapping_add(1);
    }

    pub fn mark_attribute_dirty(&mut self, flags: DirtyFlags, range: Option<DirtyRange>) {
        let eff = if flags.contains(DirtyFlags::MASK) || flags.contains(DirtyFlags::COLORS_PAINT) {
            flags.union(DirtyFlags::RENDER_PACKED)
        } else {
            flags
        };
        self.flags = self.flags.union(eff);
        self.attribute_generation = self.attribute_generation.wrapping_add(1);
        if let Some(r) = range {
            if r.count > 0 && !self.gpu_full_upload {
                self.gpu_ranges.push(r);
                if self.gpu_ranges.len() > 256 {
                    Self::coalesce_ranges(&mut self.gpu_ranges);
                }
            }
        } else {
            self.gpu_ranges.clear();
            self.gpu_full_upload = true;
        }
    }

    /// Coalesces overlapping or adjacent ranges in O(k log k) where k = number of touched leaves.
    pub fn coalesce_ranges(ranges: &mut Vec<DirtyRange>) {
        if ranges.len() <= 1 {
            return;
        }
        ranges.sort_unstable_by_key(|r| r.start);
        let mut write = 0usize;
        for read in 1..ranges.len() {
            let cur = ranges[read];
            let prev = &mut ranges[write];
            if cur.start <= prev.end() {
                let new_end = prev.end().max(cur.end());
                prev.count = new_end - prev.start;
            } else {
                write += 1;
                ranges[write] = cur;
            }
        }
        ranges.truncate(write + 1);
    }

    pub fn take_pending_vertex_ranges(&mut self) -> Vec<DirtyRange> {
        Self::coalesce_ranges(&mut self.vertex_ranges);
        std::mem::take(&mut self.vertex_ranges)
    }

    /// Returns coalesced GPU vertex dirty ranges (or a single `[0, vertex_count)` range if full re-upload is needed).
    pub fn sync_gpu_dirty_ranges(&mut self, vertex_count: u32) -> &[DirtyRange] {
        if self.gpu_full_upload {
            self.gpu_ranges.clear();
            if vertex_count > 0 {
                self.gpu_ranges.push(DirtyRange::new(0, vertex_count));
            }
            self.gpu_full_upload = false;
        } else {
            Self::coalesce_ranges(&mut self.gpu_ranges);
        }
        &self.gpu_ranges
    }

    pub fn clear_gpu_dirty_ranges(&mut self) {
        self.gpu_ranges.clear();
        self.gpu_full_upload = false;
        self.flags = DirtyFlags(self.flags.0 & !DirtyFlags::RENDER_PACKED.0);
    }

    /// Says that the operation which just removed vertices, leaving `vertex_count`, marked every
    /// vertex that moved to another index or changed.
    pub fn note_tracked_shrink(&mut self, vertex_count: u32) {
        self.tracked_shrink_to = Some(vertex_count);
    }

    /// Whether the marked ranges account for a shrink to `vertex_count`. Asked once per packing.
    pub fn take_tracked_shrink(&mut self, vertex_count: u32) -> bool {
        self.tracked_shrink_to.take() == Some(vertex_count)
    }

    #[inline]
    pub fn gpu_dirty_ranges(&self) -> &[DirtyRange] {
        &self.gpu_ranges
    }

    #[inline]
    pub fn needs_full_gpu_upload(&self) -> bool {
        self.gpu_full_upload
    }
}
