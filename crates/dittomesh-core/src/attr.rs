//! 5-domain columnar typed attribute storage designed from day one for:
//! - Sculpting (masks, face sets, hide flags)
//! - UV tools (multiple named UV layers on Corner/Vertex domains, edge seams, UV island IDs, pinned UVs)
//! - 3D Painting (multi-layer PBR channels: RGBA albedo, roughness, metallic, height, paint masks)
//! - Rigging & Weight Painting (4-influence fast SIMD skin weights + arbitrary N-influence sparse bone groups)
//! - Hybrid CAD Integration (per-face & per-edge provenance IDs linking back to `dittoCAD`'s B-Rep kernel)

use std::collections::BTreeMap;

use crate::bitset::BitSet;

/// Topological domain to which an attribute column is attached.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttrDomain {
    Vertex = 0,
    Edge = 1,
    Face = 2,
    Corner = 3,
    Mesh = 4,
}

/// Element scalar/vector type stored contiguously in an attribute column.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttrType {
    F32 = 0,
    Vec2 = 1,
    Vec3 = 2,
    Vec4 = 3,
    U32 = 4,
    I32 = 5,
    U8 = 6,
    U16x4 = 7,
    U64 = 8,
}

impl AttrType {
    #[inline]
    pub const fn byte_stride(self) -> usize {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::Vec2 | Self::U16x4 | Self::U64 => 8,
            Self::Vec3 => 12,
            Self::Vec4 => 16,
            Self::U8 => 1,
        }
    }
}

/// Contiguous typed attribute column (zero-GC, directly exposeable as a raw C ABI / Java FFM `MemorySegment`).
#[derive(Debug, Clone)]
pub enum AttrColumn {
    F32(Vec<f32>),
    Vec2(Vec<[f32; 2]>),
    Vec3(Vec<[f32; 3]>),
    Vec4(Vec<[f32; 4]>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U8(Vec<u8>),
    U16x4(Vec<[u16; 4]>),
    U64(Vec<u64>),
}

impl AttrColumn {
    pub fn new(ty: AttrType, len: usize) -> Self {
        match ty {
            AttrType::F32 => Self::F32(vec![0.0; len]),
            AttrType::Vec2 => Self::Vec2(vec![[0.0; 2]; len]),
            AttrType::Vec3 => Self::Vec3(vec![[0.0; 3]; len]),
            AttrType::Vec4 => Self::Vec4(vec![[0.0; 4]; len]),
            AttrType::U32 => Self::U32(vec![0; len]),
            AttrType::I32 => Self::I32(vec![0; len]),
            AttrType::U8 => Self::U8(vec![0; len]),
            AttrType::U16x4 => Self::U16x4(vec![[0; 4]; len]),
            AttrType::U64 => Self::U64(vec![0; len]),
        }
    }

    pub fn attr_type(&self) -> AttrType {
        match self {
            Self::F32(_) => AttrType::F32,
            Self::Vec2(_) => AttrType::Vec2,
            Self::Vec3(_) => AttrType::Vec3,
            Self::Vec4(_) => AttrType::Vec4,
            Self::U32(_) => AttrType::U32,
            Self::I32(_) => AttrType::I32,
            Self::U8(_) => AttrType::U8,
            Self::U16x4(_) => AttrType::U16x4,
            Self::U64(_) => AttrType::U64,
        }
    }

    /// The bytes this column holds.
    pub fn held_bytes(&self) -> usize {
        match self {
            Self::F32(v) => std::mem::size_of_val(v.as_slice()),
            Self::Vec2(v) => std::mem::size_of_val(v.as_slice()),
            Self::Vec3(v) => std::mem::size_of_val(v.as_slice()),
            Self::Vec4(v) => std::mem::size_of_val(v.as_slice()),
            Self::U32(v) => std::mem::size_of_val(v.as_slice()),
            Self::I32(v) => std::mem::size_of_val(v.as_slice()),
            Self::U8(v) => std::mem::size_of_val(v.as_slice()),
            Self::U16x4(v) => std::mem::size_of_val(v.as_slice()),
            Self::U64(v) => std::mem::size_of_val(v.as_slice()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Vec2(v) => v.len(),
            Self::Vec3(v) => v.len(),
            Self::Vec4(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::U16x4(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the value at `idx` is anything but zero.
    pub fn is_set(&self, idx: usize) -> bool {
        match self {
            Self::F32(v) => v.get(idx).is_some_and(|x| *x != 0.0),
            Self::Vec2(v) => v.get(idx).is_some_and(|x| *x != [0.0; 2]),
            Self::Vec3(v) => v.get(idx).is_some_and(|x| *x != [0.0; 3]),
            Self::Vec4(v) => v.get(idx).is_some_and(|x| *x != [0.0; 4]),
            Self::U32(v) => v.get(idx).is_some_and(|x| *x != 0),
            Self::I32(v) => v.get(idx).is_some_and(|x| *x != 0),
            Self::U8(v) => v.get(idx).is_some_and(|x| *x != 0),
            Self::U16x4(v) => v.get(idx).is_some_and(|x| *x != [0; 4]),
            Self::U64(v) => v.get(idx).is_some_and(|x| *x != 0),
        }
    }

    pub fn resize(&mut self, new_len: usize) {
        match self {
            Self::F32(v) => v.resize(new_len, 0.0),
            Self::Vec2(v) => v.resize(new_len, [0.0; 2]),
            Self::Vec3(v) => v.resize(new_len, [0.0; 3]),
            Self::Vec4(v) => v.resize(new_len, [0.0; 4]),
            Self::U32(v) => v.resize(new_len, 0),
            Self::I32(v) => v.resize(new_len, 0),
            Self::U8(v) => v.resize(new_len, 0),
            Self::U16x4(v) => v.resize(new_len, [0; 4]),
            Self::U64(v) => v.resize(new_len, 0),
        }
    }

    #[inline]
    pub fn swap_remove(&mut self, idx: usize) {
        match self {
            Self::F32(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::Vec2(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::Vec3(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::Vec4(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::U32(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::I32(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::U8(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::U16x4(v) if idx < v.len() => { v.swap_remove(idx); }
            Self::U64(v) if idx < v.len() => { v.swap_remove(idx); }
            _ => {}
        }
    }

    /// Repeats the first `len` elements (zero-padded if shorter) `count` times in place with contiguous copies.
    pub fn repeat_n(&mut self, len: usize, count: usize) {
        fn rep<T: Copy + Default>(vec: &mut Vec<T>, len: usize, count: usize) {
            vec.resize(len, T::default());
            if count == 0 {
                vec.clear();
                return;
            }
            if count == 1 || len == 0 {
                return;
            }
            vec.reserve(len * (count - 1));
            for _ in 1..count {
                vec.extend_from_within(0..len);
            }
        }
        match self {
            Self::F32(v) => rep(v, len, count),
            Self::Vec2(v) => rep(v, len, count),
            Self::Vec3(v) => rep(v, len, count),
            Self::Vec4(v) => rep(v, len, count),
            Self::U32(v) => rep(v, len, count),
            Self::I32(v) => rep(v, len, count),
            Self::U8(v) => rep(v, len, count),
            Self::U16x4(v) => rep(v, len, count),
            Self::U64(v) => rep(v, len, count),
        }
    }

    /// Reorders or compacts elements according to `new_to_old` (used by PBVH Morton sorting and Dyntopo compaction).
    /// Uses bounds-safe lookup so grown/compacted vertex buffers never panic across FFI.
    pub fn permute(&mut self, new_to_old: &[u32]) {
        fn perm_slice<T: Copy + Default + Send + Sync>(vec: &mut Vec<T>, new_to_old: &[u32]) {
            let n = new_to_old.len();
            if n < 16_384 {
                let mut out = Vec::with_capacity(n);
                for &old_i in new_to_old {
                    out.push(vec.get(old_i as usize).copied().unwrap_or_default());
                }
                *vec = out;
                return;
            }
            let src_len = vec.len();
            let mut out: Vec<T> = Vec::with_capacity(n);
            // SAFETY: `T: Copy` and every index `0..n` is written in disjoint slices below.
            unsafe { out.set_len(n) };
            let src_p = vec.as_ptr() as usize;
            let dst_p = out.as_mut_ptr() as usize;
            crate::pool::parallel_for(n, 16_384, |s, e| unsafe {
                let src = src_p as *const T;
                let dst = dst_p as *mut T;
                for i in s..e {
                    let old_i = new_to_old[i] as usize;
                    *dst.add(i) = if old_i < src_len { *src.add(old_i) } else { T::default() };
                }
            });
            *vec = out;
        }
        match self {
            Self::F32(v) => perm_slice(v, new_to_old),
            Self::Vec2(v) => perm_slice(v, new_to_old),
            Self::Vec3(v) => perm_slice(v, new_to_old),
            Self::Vec4(v) => perm_slice(v, new_to_old),
            Self::U32(v) => perm_slice(v, new_to_old),
            Self::I32(v) => perm_slice(v, new_to_old),
            Self::U8(v) => perm_slice(v, new_to_old),
            Self::U16x4(v) => perm_slice(v, new_to_old),
            Self::U64(v) => perm_slice(v, new_to_old),
        }
    }

    /// Moves values between a few places: afterwards place `to[k]` holds what place `from[k]` held.
    /// `from` is the places of `to` in another order. Every other place keeps its value.
    pub fn permute_places(&mut self, to: &[u32], from: &[u32]) {
        macro_rules! perm {
            ($vec:expr) => {{
                let held: Vec<_> = from.iter().map(|&place| $vec.get(place as usize).copied().unwrap_or_default()).collect();
                for (&place, value) in to.iter().zip(held) {
                    if let Some(slot) = $vec.get_mut(place as usize) {
                        *slot = value;
                    }
                }
            }};
        }
        match self {
            Self::F32(v) => perm!(v),
            Self::Vec2(v) => perm!(v),
            Self::Vec3(v) => perm!(v),
            Self::Vec4(v) => perm!(v),
            Self::U32(v) => perm!(v),
            Self::I32(v) => perm!(v),
            Self::U8(v) => perm!(v),
            Self::U16x4(v) => perm!(v),
            Self::U64(v) => perm!(v),
        }
    }

    /// Writes the values of `values` to the given places, in order. A column of another kind is ignored.
    pub fn set_places(&mut self, places: &[u32], values: &Self) {
        macro_rules! put {
            ($into:expr, $from:expr) => {
                for (&place, value) in places.iter().zip($from) {
                    if let Some(slot) = $into.get_mut(place as usize) {
                        *slot = *value;
                    }
                }
            };
        }
        match (self, values) {
            (Self::F32(a), Self::F32(b)) => put!(a, b),
            (Self::Vec2(a), Self::Vec2(b)) => put!(a, b),
            (Self::Vec3(a), Self::Vec3(b)) => put!(a, b),
            (Self::Vec4(a), Self::Vec4(b)) => put!(a, b),
            (Self::U32(a), Self::U32(b)) => put!(a, b),
            (Self::I32(a), Self::I32(b)) => put!(a, b),
            (Self::U8(a), Self::U8(b)) => put!(a, b),
            (Self::U16x4(a), Self::U16x4(b)) => put!(a, b),
            (Self::U64(a), Self::U64(b)) => put!(a, b),
            _ => debug_assert!(false, "columns of two kinds"),
        }
    }

    /// Zero-copy raw byte pointer and byte length for C ABI / Java FFM `MemorySegment`.
    pub fn as_raw_bytes(&self) -> (*const u8, usize) {
        match self {
            Self::F32(v) => (v.as_ptr().cast(), v.len() * 4),
            Self::Vec2(v) => (v.as_ptr().cast(), v.len() * 8),
            Self::Vec3(v) => (v.as_ptr().cast(), v.len() * 12),
            Self::Vec4(v) => (v.as_ptr().cast(), v.len() * 16),
            Self::U32(v) => (v.as_ptr().cast(), v.len() * 4),
            Self::I32(v) => (v.as_ptr().cast(), v.len() * 4),
            Self::U8(v) => (v.as_ptr(), v.len()),
            Self::U16x4(v) => (v.as_ptr().cast(), v.len() * 8),
            Self::U64(v) => (v.as_ptr().cast(), v.len() * 8),
        }
    }

    pub fn as_raw_bytes_mut(&mut self) -> (*mut u8, usize) {
        match self {
            Self::F32(v) => (v.as_mut_ptr().cast(), v.len() * 4),
            Self::Vec2(v) => (v.as_mut_ptr().cast(), v.len() * 8),
            Self::Vec3(v) => (v.as_mut_ptr().cast(), v.len() * 12),
            Self::Vec4(v) => (v.as_mut_ptr().cast(), v.len() * 16),
            Self::U32(v) => (v.as_mut_ptr().cast(), v.len() * 4),
            Self::I32(v) => (v.as_mut_ptr().cast(), v.len() * 4),
            Self::U8(v) => (v.as_mut_ptr(), v.len()),
            Self::U16x4(v) => (v.as_mut_ptr().cast(), v.len() * 8),
            Self::U64(v) => (v.as_mut_ptr().cast(), v.len() * 8),
        }
    }
}

/// Well-known semantic attribute names shared across Rust, C ABI, UV, Paint, Rigging, and CAD bridges.
pub mod semantic {
    pub const SCULPT_MASK: &str = "sculpt_mask";
    pub const FACE_SET: &str = "face_set";
    pub const MATERIAL_SLOT: &str = "material_slot";
    pub const UV0: &str = "uv0";
    pub const UV1: &str = "uv1";
    pub const UV2: &str = "uv2";
    pub const UV_ISLAND: &str = "uv_island";
    pub const COLOR0: &str = "color0";
    pub const TANGENT0: &str = "tangent0";
    pub const EDGE_CREASE: &str = "edge_crease";
    pub const BEVEL_WEIGHT: &str = "bevel_weight";
    pub const PAINT_ROUGHNESS: &str = "paint_roughness";
    pub const PAINT_METALLIC: &str = "paint_metallic";
    pub const PAINT_HEIGHT: &str = "paint_height";
    pub const SKIN_INDICES4: &str = "skin_indices4";
    pub const SKIN_WEIGHTS4: &str = "skin_weights4";
    pub const CAD_BODY_ID: &str = "cad_body_id";
    pub const CAD_FACE_ID: &str = "cad_face_id";
    pub const CAD_EDGE_ID: &str = "cad_edge_id";
    pub const CUSTOM_NORMAL: &str = "custom_normal";
    /// The normals a model came with, one number per triangle corner, see [`crate::own_normals`].
    pub const OWN_NORMAL: &str = "own_normal";
}

/// Complete attribute & bitset container attached to a mesh.
#[derive(Debug, Clone, Default)]
pub struct AttributeStore {
    /// Named columnar attributes keyed by `(domain, name)`.
    pub columns: BTreeMap<(AttrDomain, String), AttrColumn>,

    /// Hardware-accelerated selection & topological flag bitsets (1 bit per element).
    pub vert_select: BitSet,
    pub edge_select: BitSet,
    pub face_select: BitSet,
    pub vert_hide: BitSet,
    pub face_hide: BitSet,
    /// UV seam flags on edges (ready for auto/manual UV unwrapping).
    pub edge_seam: BitSet,
    /// Hard/sharp edge flags (for split-normal & bevel workflows).
    pub edge_sharp: BitSet,
    /// Pinned UV corners (ready for live interactive UV relaxation/unwrap).
    pub uv_pinned: BitSet,
    /// When `true`, `sculpt_mask` is temporarily bypassed (neither rendered nor blocking brushes) without clearing its data.
    pub mask_disabled: bool,
}

impl AttributeStore {
    pub fn new(vert_count: usize, edge_count: usize, face_count: usize, corner_count: usize) -> Self {
        Self {
            columns: BTreeMap::new(),
            vert_select: BitSet::new(vert_count),
            edge_select: BitSet::new(edge_count),
            face_select: BitSet::new(face_count),
            vert_hide: BitSet::new(vert_count),
            face_hide: BitSet::new(face_count),
            edge_seam: BitSet::new(edge_count),
            edge_sharp: BitSet::new(edge_count),
            uv_pinned: BitSet::new(corner_count),
            mask_disabled: false,
        }
    }

    /// A copy to restore the attributes from, with its large columns copied on all cores.
    pub fn clone_for_undo(&self) -> Self {
        use crate::geometry::copy_on_all_cores as copy;
        let columns = self
            .columns
            .iter()
            .map(|(key, column)| {
                let column = match column {
                    AttrColumn::F32(v) => AttrColumn::F32(copy(v)),
                    AttrColumn::Vec2(v) => AttrColumn::Vec2(copy(v)),
                    AttrColumn::Vec3(v) => AttrColumn::Vec3(copy(v)),
                    AttrColumn::Vec4(v) => AttrColumn::Vec4(copy(v)),
                    AttrColumn::U32(v) => AttrColumn::U32(copy(v)),
                    AttrColumn::I32(v) => AttrColumn::I32(copy(v)),
                    AttrColumn::U8(v) => AttrColumn::U8(copy(v)),
                    AttrColumn::U16x4(v) => AttrColumn::U16x4(copy(v)),
                    AttrColumn::U64(v) => AttrColumn::U64(copy(v)),
                };
                (key.clone(), column)
            })
            .collect();
        Self {
            columns,
            vert_select: self.vert_select.clone(),
            edge_select: self.edge_select.clone(),
            face_select: self.face_select.clone(),
            vert_hide: self.vert_hide.clone(),
            face_hide: self.face_hide.clone(),
            edge_seam: self.edge_seam.clone(),
            edge_sharp: self.edge_sharp.clone(),
            uv_pinned: self.uv_pinned.clone(),
            mask_disabled: self.mask_disabled,
        }
    }

    /// The bytes the columns and flag sets hold.
    pub fn held_bytes(&self) -> usize {
        let flags = [
            &self.vert_select,
            &self.edge_select,
            &self.face_select,
            &self.vert_hide,
            &self.face_hide,
            &self.edge_seam,
            &self.edge_sharp,
            &self.uv_pinned,
        ];
        self.columns.values().map(AttrColumn::held_bytes).sum::<usize>() + flags.iter().map(|set| set.len() / 8).sum::<usize>()
    }

    pub fn resize_domains(
        &mut self,
        vert_count: usize,
        edge_count: usize,
        face_count: usize,
        corner_count: usize,
    ) {
        self.vert_select.resize(vert_count, false);
        self.vert_hide.resize(vert_count, false);
        self.edge_select.resize(edge_count, false);
        self.edge_seam.resize(edge_count, false);
        self.edge_sharp.resize(edge_count, false);
        self.face_select.resize(face_count, false);
        self.face_hide.resize(face_count, false);
        self.uv_pinned.resize(corner_count, false);

        for ((domain, name), col) in &mut self.columns {
            match domain {
                AttrDomain::Vertex => col.resize(vert_count),
                AttrDomain::Edge => col.resize(edge_count),
                AttrDomain::Face => col.resize(face_count),
                // One per triangle corner whatever the number of half-edges. A list that no longer fits counts as none.
                AttrDomain::Corner if name == semantic::OWN_NORMAL => {}
                AttrDomain::Corner => {
                    // Triangle-corner UV0 (`len == tri_count * 3`) must never be truncated to half-edge count on quad meshes.
                    if !(name == semantic::UV0 && col.len() > corner_count) {
                        col.resize(corner_count);
                    }
                }
                AttrDomain::Mesh => {}
            }
        }
    }

    pub fn ensure_column(
        &mut self,
        domain: AttrDomain,
        name: &str,
        ty: AttrType,
        len: usize,
    ) -> &mut AttrColumn {
        if self.get(domain, name).is_some() {
            let col = self.get_mut(domain, name).expect("column just found");
            if col.attr_type() != ty {
                *col = AttrColumn::new(ty, len);
            } else if col.len() != len {
                col.resize(len);
            }
            return col;
        }
        self.columns.entry((domain, name.to_string())).or_insert_with(|| AttrColumn::new(ty, len))
    }

    #[inline]
    pub fn get(&self, domain: AttrDomain, name: &str) -> Option<&AttrColumn> {
        if self.columns.len() <= 32 {
            for ((d, n), c) in &self.columns {
                if *d == domain {
                    if n == name {
                        return Some(c);
                    }
                } else if *d > domain {
                    return None;
                }
            }
            return None;
        }
        self.columns.get(&(domain, name.to_string()))
    }

    #[inline]
    pub fn get_mut(&mut self, domain: AttrDomain, name: &str) -> Option<&mut AttrColumn> {
        if self.columns.len() <= 32 {
            for ((d, n), c) in &mut self.columns {
                if *d == domain {
                    if n == name {
                        return Some(c);
                    }
                } else if *d > domain {
                    return None;
                }
            }
            return None;
        }
        self.columns.get_mut(&(domain, name.to_string()))
    }

    pub fn remove(&mut self, domain: AttrDomain, name: &str) -> Option<AttrColumn> {
        if self.get(domain, name).is_none() {
            return None;
        }
        self.columns.remove(&(domain, name.to_string()))
    }

    pub fn set_column(&mut self, domain: AttrDomain, name: &str, col: AttrColumn) {
        if let Some(existing) = self.get_mut(domain, name) {
            *existing = col;
        } else {
            self.columns.insert((domain, name.to_string()), col);
        }
    }

    /// O(1) swap-remove of a collapsed vertex across vertex bitsets and every `AttrDomain::Vertex` column.
    pub fn resize_vertex_domain(&mut self, vert_count: usize) {
        self.vert_select.resize(vert_count, false);
        self.vert_hide.resize(vert_count, false);
        for ((domain, _), col) in &mut self.columns {
            if *domain == AttrDomain::Vertex {
                col.resize(vert_count);
            } else {
                break;
            }
        }
    }

    pub fn swap_remove_vertex(&mut self, idx: usize) {
        self.vert_select.swap_remove(idx);
        self.vert_hide.swap_remove(idx);
        for ((domain, _), col) in &mut self.columns {
            if *domain == AttrDomain::Vertex {
                col.swap_remove(idx);
            } else {
                break;
            }
        }
    }

    #[inline]
    pub fn get_u32(&self, domain: AttrDomain, name: &str) -> Option<&[u32]> {
        match self.get(domain, name)? {
            AttrColumn::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (AttrDomain, &str, &AttrColumn)> {
        self.columns.iter().map(|((d, n), c)| (*d, n.as_str(), c))
    }

    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Permutes all `Vertex`-domain columns & vertex bitsets according to `new_to_old`.
    pub fn permute_vertices(&mut self, new_to_old: &[u32]) {
        for (&(domain, _), col) in &mut self.columns {
            if domain == AttrDomain::Vertex {
                col.permute(new_to_old);
            } else {
                break;
            }
        }
        let mut new_sel = BitSet::new(new_to_old.len());
        let mut new_hide = BitSet::new(new_to_old.len());
        let has_sel = self.vert_select.count_ones() > 0;
        let has_hide = self.vert_hide.count_ones() > 0;
        if has_sel && has_hide {
            for (new_i, &old_i) in new_to_old.iter().enumerate() {
                if self.vert_select.get(old_i as usize) {
                    new_sel.set(new_i, true);
                }
                if self.vert_hide.get(old_i as usize) {
                    new_hide.set(new_i, true);
                }
            }
        } else if has_sel {
            for (new_i, &old_i) in new_to_old.iter().enumerate() {
                if self.vert_select.get(old_i as usize) {
                    new_sel.set(new_i, true);
                }
            }
        } else if has_hide {
            for (new_i, &old_i) in new_to_old.iter().enumerate() {
                if self.vert_hide.get(old_i as usize) {
                    new_hide.set(new_i, true);
                }
            }
        }
        self.vert_select = new_sel;
        self.vert_hide = new_hide;
    }

    /// Permutes all `Face`-domain columns & face bitsets according to `new_to_old`.
    pub fn permute_faces(&mut self, new_to_old: &[u32]) {
        for (&(domain, _), col) in &mut self.columns {
            if domain == AttrDomain::Face {
                col.permute(new_to_old);
            } else if domain > AttrDomain::Face {
                break;
            }
        }
        for bits in [&mut self.face_select, &mut self.face_hide] {
            let mut moved = BitSet::new(new_to_old.len());
            if bits.count_ones() > 0 {
                for (new_i, &old_i) in new_to_old.iter().enumerate() {
                    if bits.get(old_i as usize) {
                        moved.set(new_i, true);
                    }
                }
            }
            *bits = moved;
        }
    }

    /// Repeats all `Vertex`-domain columns & vertex bitsets `count` times without building a permutation index table.
    pub fn repeat_vertices(&mut self, len: usize, count: usize) {
        for (&(domain, _), col) in &mut self.columns {
            if domain == AttrDomain::Vertex {
                col.repeat_n(len, count);
            } else {
                break;
            }
        }
        repeat_bits(&mut self.vert_select, len, count);
        repeat_bits(&mut self.vert_hide, len, count);
    }

    /// Repeats all `Face`-domain columns & face bitsets `count` times without building a permutation index table.
    pub fn repeat_faces(&mut self, len: usize, count: usize) {
        for (&(domain, _), col) in &mut self.columns {
            if domain == AttrDomain::Face {
                col.repeat_n(len, count);
            } else if domain > AttrDomain::Face {
                break;
            }
        }
        repeat_bits(&mut self.face_select, len, count);
        repeat_bits(&mut self.face_hide, len, count);
    }

    /// Moves what belongs to a few vertices between their places: afterwards vertex `to[k]` has the
    /// values, selection and hiding that vertex `from[k]` had. `from` is the vertices of `to` in
    /// another order, as when part of a mesh is sorted by position. Every other vertex is left alone.
    pub fn permute_vertex_places(&mut self, to: &[u32], from: &[u32]) {
        for (&(domain, _), col) in &mut self.columns {
            if domain == AttrDomain::Vertex {
                col.permute_places(to, from);
            } else {
                break;
            }
        }
        for bits in [&mut self.vert_select, &mut self.vert_hide] {
            if bits.count_ones() == 0 {
                continue;
            }
            let held: Vec<bool> = from.iter().map(|&v| bits.get(v as usize)).collect();
            for (&v, value) in to.iter().zip(held) {
                if (v as usize) < bits.len() {
                    bits.set(v as usize, value);
                }
            }
        }
    }

    /// Fast typed helper: ensures vertex sculpt mask exists and returns mutable slice.
    pub fn ensure_sculpt_mask(&mut self, vert_count: usize) -> &mut [f32] {
        match self.ensure_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrType::F32, vert_count) {
            AttrColumn::F32(v) => v.as_mut_slice(),
            _ => unreachable!(),
        }
    }

    #[inline]
    pub fn sculpt_mask(&self) -> Option<&[f32]> {
        match self.get(AttrDomain::Vertex, semantic::SCULPT_MASK)? {
            AttrColumn::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn is_mask_enabled(&self) -> bool {
        !self.mask_disabled
    }

    #[inline]
    pub fn set_mask_enabled(&mut self, enabled: bool) {
        self.mask_disabled = !enabled;
    }

    /// Returns `sculpt_mask` only while masking is enabled; `None` when temporarily bypassed.
    #[inline]
    pub fn active_sculpt_mask(&self) -> Option<&[f32]> {
        if self.mask_disabled { None } else { self.sculpt_mask() }
    }

    #[inline]
    pub fn uv0_vertex(&self) -> Option<&[[f32; 2]]> {
        match self.get(AttrDomain::Vertex, semantic::UV0)? {
            AttrColumn::Vec2(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn uv0_corner(&self) -> Option<&[[f32; 2]]> {
        match self.get(AttrDomain::Corner, semantic::UV0)? {
            AttrColumn::Vec2(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn color0_vertex(&self) -> Option<&[[f32; 4]]> {
        match self.get(AttrDomain::Vertex, semantic::COLOR0)? {
            AttrColumn::Vec4(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn tangent0_vertex(&self) -> Option<&[[f32; 4]]> {
        match self.get(AttrDomain::Vertex, semantic::TANGENT0)? {
            AttrColumn::Vec4(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_f32(&self, domain: AttrDomain, name: &str) -> Option<&[f32]> {
        match self.get(domain, name)? {
            AttrColumn::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_i32(&self, domain: AttrDomain, name: &str) -> Option<&[i32]> {
        match self.get(domain, name)? {
            AttrColumn::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_vec2(&self, domain: AttrDomain, name: &str) -> Option<&[[f32; 2]]> {
        match self.get(domain, name)? {
            AttrColumn::Vec2(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_vec3(&self, domain: AttrDomain, name: &str) -> Option<&[[f32; 3]]> {
        match self.get(domain, name)? {
            AttrColumn::Vec3(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_vec4(&self, domain: AttrDomain, name: &str) -> Option<&[[f32; 4]]> {
        match self.get(domain, name)? {
            AttrColumn::Vec4(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

fn repeat_bits(bits: &mut BitSet, len: usize, count: usize) {
    let total = len * count;
    if bits.count_ones() == 0 {
        *bits = BitSet::new(total);
        return;
    }
    let mut out = BitSet::new(total);
    for old_i in bits.iter_ones() {
        let idx = old_i as usize;
        if idx < len {
            for copy in 0..count {
                out.set(copy * len + idx, true);
            }
        }
    }
    *bits = out;
}
