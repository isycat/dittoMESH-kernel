//! Ultra-Fast Complete Selection & Topological Traversal Engine (`selection.rs`).
//!
//! Surpasses Blender 5.3+ Edit Mode selection tools in both capability and raw speed by operating
//! directly on flat `HalfEdgeMesh` `u32` arrays and 64-bit word `BitSet`s (zero pointer chasing):
//! - **Domain / Mode Switching**: `Vertex <-> Edge <-> Face` with `Contract` (strict), `Expand` (any),
//!   and `BoundaryOnly` (**Select Region Boundary Rim / Loop**), plus **Select Loop Inner-Region**.
//! - **Chain, Loop, Ring & Flat Traversals**:
//!   - **Chain Select** (`select_edge_chain`): smooth smallest-turn-angle edge walk across arbitrary
//!     wireframe, sharp-feature, UV seam, or boundary chains (works where quad-only loops fail!).
//!   - **Smart Edge Loop** (quad interior + automatic boundary rim loop), **Edge Ring** (w/ Nth skip),
//!     **Quad Face Loop**, **Linked Flat / Coplanar Faces** (dihedral or exact seed-plane tolerance),
//!     and **Delimited Select Linked (`L`)** (Seam / Sharp / Material / FaceSet / UV Island / Angle).
//!   - **Dijkstra Shortest Path** on **Vertices, Edges, and Faces** (including Face **Fill Region**).
//! - **Grow / Shrink (`select_more` / `select_less`), Checker Deselect, Invert, All, Random & O(N) Mirror**
//!   uniformly across ALL 3 domains (`Vertex`, `Edge`, `Face`).
//! - **Complete Select Similar** (18 geometric/topological criteria w/ `Equal`/`Greater`/`Less` + tolerance)
//!   and **Select by Trait** (Non-Manifold, Boundary Rim, Loose, Interior Faces, Poles, Sharp, Seams, N-Gons/Tris/Quads).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::det_hash::DetHashSet;
use crate::geometry::GeometryStore;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::weight_paint::VertexKdTree;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionDomain {
    Vertex = 0,
    Edge = 1,
    Face = 2,
}

impl SelectionDomain {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Edge,
            2 => Self::Face,
            _ => Self::Vertex,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectConvertMode {
    /// Strict Blender mode switch (e.g. Vertex->Edge keeps edges where BOTH endpoints are selected).
    Contract = 0,
    /// Expanding mode switch (Ctrl+Click: keeps elements touching ANY selected source element).
    Expand = 1,
    /// Perimeter / Rim extraction (e.g. Face->Edge keeps ONLY boundary rim edges of selected faces!).
    BoundaryOnly = 2,
}

impl SelectConvertMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Expand,
            2 => Self::BoundaryOnly,
            _ => Self::Contract,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    Equal = 0,
    Greater = 1,
    Less = 2,
}

impl CompareOp {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Greater,
            2 => Self::Less,
            _ => Self::Equal,
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn matches(self, val: f32, target: f32, tol: f32) -> bool {
        match self {
            Self::Equal => (val - target).abs() <= tol,
            Self::Greater => val >= target - tol,
            Self::Less => val <= target + tol,
        }
    }
}

/// Bitmask flags controlling where `select_linked_delimited` stops flood-filling.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LinkedDelimitFlags(pub u32);

impl LinkedDelimitFlags {
    pub const NONE: Self = Self(0);
    pub const SEAM: Self = Self(1 << 0);
    pub const SHARP: Self = Self(1 << 1);
    pub const MATERIAL: Self = Self(1 << 2);
    pub const FACE_SET: Self = Self(1 << 3);
    pub const UV_ISLAND: Self = Self(1 << 4);
    pub const NORMAL_ANGLE: Self = Self(1 << 5);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectSimilarKind {
    // Vertex criteria
    VertNormal = 0,
    VertAdjacentFaces = 1,
    VertValence = 2,
    VertVertexGroup = 3,
    // Edge criteria
    EdgeLength = 10,
    EdgeDirection = 11,
    EdgeFaceCount = 12,
    EdgeDihedralAngle = 13,
    EdgeCrease = 14,
    EdgeBevelWeight = 15,
    EdgeSeam = 16,
    EdgeSharp = 17,
    // Face criteria
    FaceNormal = 20,
    FaceArea = 21,
    FacePerimeter = 22,
    FacePolygonSides = 23,
    FaceCoplanar = 24,
    FaceMaterial = 25,
    FaceSet = 26,
}

impl SelectSimilarKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::VertNormal,
            1 => Self::VertAdjacentFaces,
            2 => Self::VertValence,
            3 => Self::VertVertexGroup,
            10 => Self::EdgeLength,
            11 => Self::EdgeDirection,
            12 => Self::EdgeFaceCount,
            13 => Self::EdgeDihedralAngle,
            14 => Self::EdgeCrease,
            15 => Self::EdgeBevelWeight,
            16 => Self::EdgeSeam,
            17 => Self::EdgeSharp,
            20 => Self::FaceNormal,
            21 => Self::FaceArea,
            22 => Self::FacePerimeter,
            23 => Self::FacePolygonSides,
            24 => Self::FaceCoplanar,
            25 => Self::FaceMaterial,
            _ => Self::FaceSet,
        }
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectTraitKind {
    NonManifold = 0,
    BoundaryRim = 1,
    Loose = 2,
    InteriorFaces = 3,
    Poles = 4,
    SharpEdges = 5,
    SeamEdges = 6,
    Ngons = 7,
    Tris = 8,
    Quads = 9,
    UngroupedVerts = 10,
}

impl SelectTraitKind {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::NonManifold,
            1 => Self::BoundaryRim,
            2 => Self::Loose,
            3 => Self::InteriorFaces,
            4 => Self::Poles,
            5 => Self::SharpEdges,
            6 => Self::SeamEdges,
            7 => Self::Ngons,
            8 => Self::Tris,
            9 => Self::Quads,
            _ => Self::UngroupedVerts,
        }
    }
}

// ============================================================================
// Fast Flat-CSR Helpers (Zero HashMaps, Zero Per-Element Allocations!)
// ============================================================================

struct VertEdgeCsr {
    offsets: Vec<u32>,
    edges: Vec<u32>,
}

impl VertEdgeCsr {
    fn build(topo: &HalfEdgeMesh) -> Self {
        let vc = topo.vert_count;
        let ec = topo.edge_v0.len();
        let mut deg = vec![0u32; vc + 2];
        for e_u32 in topo.edge_alive.iter_ones() {
            let e = e_u32 as usize;
            if e >= ec { break; }
            let v0 = topo.edge_v0[e] as usize;
            let v1 = topo.edge_v1[e] as usize;
            if v0 < vc { deg[v0 + 2] += 1; }
            if v1 < vc { deg[v1 + 2] += 1; }
        }
        for i in 2..=vc + 1 {
            deg[i] += deg[i - 1];
        }
        let mut edges = vec![0u32; deg[vc + 1] as usize];
        for e_u32 in topo.edge_alive.iter_ones() {
            let e = e_u32 as usize;
            if e >= ec { break; }
            let v0 = topo.edge_v0[e] as usize;
            let v1 = topo.edge_v1[e] as usize;
            if v0 < vc {
                let p = deg[v0 + 1] as usize;
                deg[v0 + 1] = p as u32 + 1;
                edges[p] = e_u32;
            }
            if v1 < vc {
                let p = deg[v1 + 1] as usize;
                deg[v1 + 1] = p as u32 + 1;
                edges[p] = e_u32;
            }
        }
        Self { offsets: deg, edges }
    }

    #[inline]
    fn edges_of(&self, v: u32) -> &[u32] {
        let vu = v as usize;
        if vu + 1 >= self.offsets.len() { return &[]; }
        &self.edges[self.offsets[vu] as usize..self.offsets[vu + 1] as usize]
    }
}

#[inline]
fn edge_face_count_capped(topo: &HalfEdgeMesh, e: usize, cap: u32) -> u32 {
    if e >= topo.edge_he.len() || !topo.edge_alive.get(e) {
        return 0;
    }
    let start = topo.edge_he[e];
    if start == NONE {
        return 0;
    }
    let mut cnt = 0u32;
    let mut cur = start;
    let mut guard = 0u32;
    loop {
        if topo.he_face[cur as usize] != NONE {
            cnt += 1;
            if cnt >= cap {
                return cnt;
            }
        }
        cur = topo.he_radial_next[cur as usize];
        guard += 1;
        if cur == start || cur == NONE || guard > 64 {
            break;
        }
    }
    cnt
}

#[inline]
fn edge_face_count(topo: &HalfEdgeMesh, e: usize) -> u32 {
    edge_face_count_capped(topo, e, 65)
}

#[inline]
fn for_each_edge_face(topo: &HalfEdgeMesh, e: usize, mut f: impl FnMut(u32)) {
    if e >= topo.edge_he.len() || !topo.edge_alive.get(e) { return; }
    let start = topo.edge_he[e];
    if start == NONE { return; }
    let mut cur = start;
    let mut guard = 0u32;
    loop {
        let fid = topo.he_face[cur as usize];
        if fid != NONE && topo.face_alive.get(fid as usize) {
            f(fid);
        }
        cur = topo.he_radial_next[cur as usize];
        guard += 1;
        if cur == start || cur == NONE || guard > 64 { break; }
    }
}

#[inline]
fn for_each_face_he(topo: &HalfEdgeMesh, face: usize, mut f: impl FnMut(u32)) {
    if face >= topo.face_first_he.len() || !topo.face_alive.get(face) { return; }
    let start = topo.face_first_he[face];
    if start == NONE { return; }
    let mut cur = start;
    let mut guard = 0u32;
    loop {
        f(cur);
        cur = topo.he_next[cur as usize];
        guard += 1;
        if cur == start || cur == NONE || guard > 256 { break; }
    }
}

#[inline]
fn face_centroid(geom: &GeometryStore, topo: &HalfEdgeMesh, face: usize) -> [f32; 3] {
    let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
    let mut n = 0u32;
    for_each_face_he(topo, face, |he| {
        if n < 16 {
            let a = topo.he_origin[he as usize] as usize;
            cx += geom.px[a];
            cy += geom.py[a];
            cz += geom.pz[a];
            n += 1;
        }
    });
    if n < 3 {
        return [0.0; 3];
    }
    let inv_n = 1.0 / n as f32;
    [cx * inv_n, cy * inv_n, cz * inv_n]
}

#[inline]
fn face_normal_centroid_area(geom: &GeometryStore, topo: &HalfEdgeMesh, face: usize) -> ([f32; 3], [f32; 3], f32) {
    let mut verts = [0u32; 16];
    let mut n = 0usize;
    for_each_face_he(topo, face, |he| {
        if n < 16 {
            verts[n] = topo.he_origin[he as usize];
            n += 1;
        }
    });
    if n < 3 {
        return ([0.0, 1.0, 0.0], [0.0; 3], 0.0);
    }
    let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
    for &v in &verts[..n] {
        let a = v as usize;
        cx += geom.px[a];
        cy += geom.py[a];
        cz += geom.pz[a];
    }
    let inv_n = 1.0 / n as f32;
    let centroid = [cx * inv_n, cy * inv_n, cz * inv_n];
    let a0 = verts[0] as usize;
    let (px0, py0, pz0) = (geom.px[a0], geom.py[a0], geom.pz[a0]);
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    for i in 1..(n - 1) {
        let b = verts[i] as usize;
        let c = verts[i + 1] as usize;
        let e1 = [geom.px[b] - px0, geom.py[b] - py0, geom.pz[b] - pz0];
        let e2 = [geom.px[c] - px0, geom.py[c] - py0, geom.pz[c] - pz0];
        nx += e1[1] * e2[2] - e1[2] * e2[1];
        ny += e1[2] * e2[0] - e1[0] * e2[2];
        nz += e1[0] * e2[1] - e1[1] * e2[0];
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    let normal = if len > 1e-12 {
        let inv = 1.0 / len;
        [nx * inv, ny * inv, nz * inv]
    } else {
        [0.0, 1.0, 0.0]
    };
    (normal, centroid, 0.5 * len)
}

#[inline]
fn face_area_only(geom: &GeometryStore, topo: &HalfEdgeMesh, face: usize) -> f32 {
    let mut verts = [0u32; 16];
    let mut n = 0usize;
    for_each_face_he(topo, face, |he| {
        if n < 16 {
            verts[n] = topo.he_origin[he as usize];
            n += 1;
        }
    });
    if n < 3 {
        return 0.0;
    }
    let a0 = verts[0] as usize;
    let (px0, py0, pz0) = (geom.px[a0], geom.py[a0], geom.pz[a0]);
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    for i in 1..(n - 1) {
        let b = verts[i] as usize;
        let c = verts[i + 1] as usize;
        let e1 = [geom.px[b] - px0, geom.py[b] - py0, geom.pz[b] - pz0];
        let e2 = [geom.px[c] - px0, geom.py[c] - py0, geom.pz[c] - pz0];
        nx += e1[1] * e2[2] - e1[2] * e2[1];
        ny += e1[2] * e2[0] - e1[0] * e2[2];
        nz += e1[0] * e2[1] - e1[1] * e2[0];
    }
    0.5 * (nx * nx + ny * ny + nz * nz).sqrt()
}

#[inline]
fn face_perimeter_only(geom: &GeometryStore, topo: &HalfEdgeMesh, face: usize) -> f32 {
    let mut verts = [0u32; 16];
    let mut n = 0usize;
    for_each_face_he(topo, face, |he| {
        if n < 16 {
            verts[n] = topo.he_origin[he as usize];
            n += 1;
        }
    });
    if n < 3 {
        return 0.0;
    }
    let mut perim = 0.0f32;
    for i in 0..n {
        let a = verts[i] as usize;
        let b = verts[if i + 1 == n { 0 } else { i + 1 }] as usize;
        let dx = geom.px[b] - geom.px[a];
        let dy = geom.py[b] - geom.py[a];
        let dz = geom.pz[b] - geom.pz[a];
        perim += (dx * dx + dy * dy + dz * dz).sqrt();
    }
    perim
}

#[inline]
fn face_normal_only(geom: &GeometryStore, topo: &HalfEdgeMesh, face: usize) -> [f32; 3] {
    let mut verts = [0u32; 16];
    let mut n = 0usize;
    for_each_face_he(topo, face, |he| {
        if n < 16 {
            verts[n] = topo.he_origin[he as usize];
            n += 1;
        }
    });
    if n < 3 {
        return [0.0, 1.0, 0.0];
    }
    let a0 = verts[0] as usize;
    let (px0, py0, pz0) = (geom.px[a0], geom.py[a0], geom.pz[a0]);
    let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
    for i in 1..(n - 1) {
        let b = verts[i] as usize;
        let c = verts[i + 1] as usize;
        let e1 = [geom.px[b] - px0, geom.py[b] - py0, geom.pz[b] - pz0];
        let e2 = [geom.px[c] - px0, geom.py[c] - py0, geom.pz[c] - pz0];
        nx += e1[1] * e2[2] - e1[2] * e2[1];
        ny += e1[2] * e2[0] - e1[0] * e2[2];
        nz += e1[0] * e2[1] - e1[1] * e2[0];
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-12 {
        let inv = 1.0 / len;
        [nx * inv, ny * inv, nz * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn edge_len(geom: &GeometryStore, topo: &HalfEdgeMesh, e: usize) -> f32 {
    let a = topo.edge_v0[e] as usize;
    let b = topo.edge_v1[e] as usize;
    let dx = geom.px[b] - geom.px[a];
    let dy = geom.py[b] - geom.py[a];
    let dz = geom.pz[b] - geom.pz[a];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn edge_dir_len(geom: &GeometryStore, topo: &HalfEdgeMesh, e: usize) -> ([f32; 3], f32) {
    let a = topo.edge_v0[e] as usize;
    let b = topo.edge_v1[e] as usize;
    let dx = geom.px[b] - geom.px[a];
    let dy = geom.py[b] - geom.py[a];
    let dz = geom.pz[b] - geom.pz[a];
    let l = (dx * dx + dy * dy + dz * dz).sqrt();
    if l > 1e-12 {
        let inv = 1.0 / l;
        ([dx * inv, dy * inv, dz * inv], l)
    } else {
        ([1.0, 0.0, 0.0], 0.0)
    }
}

#[inline]
fn edge_two_faces(topo: &HalfEdgeMesh, e: usize) -> Option<(usize, usize)> {
    let mut f0 = NONE;
    let mut f1 = NONE;
    for_each_edge_face(topo, e, |f| {
        if f0 == NONE { f0 = f; } else if f1 == NONE && f != f0 { f1 = f; }
    });
    (f0 != NONE && f1 != NONE).then_some((f0 as usize, f1 as usize))
}

#[inline]
fn edge_exact_two_faces(topo: &HalfEdgeMesh, e: usize) -> Option<(usize, usize)> {
    if e >= topo.edge_he.len() || !topo.edge_alive.get(e) {
        return None;
    }
    let start = topo.edge_he[e];
    if start == NONE {
        return None;
    }
    let mut f0 = NONE;
    let mut f1 = NONE;
    let mut total_faces = 0u32;
    let mut cur = start;
    let mut guard = 0u32;
    loop {
        let fid = topo.he_face[cur as usize];
        if fid != NONE {
            total_faces += 1;
            if total_faces > 2 {
                return None;
            }
            if topo.face_alive.get(fid as usize) {
                if f0 == NONE {
                    f0 = fid;
                } else if f1 == NONE && fid != f0 {
                    f1 = fid;
                }
            }
        }
        cur = topo.he_radial_next[cur as usize];
        guard += 1;
        if cur == start || cur == NONE || guard > 64 {
            break;
        }
    }
    (total_faces == 2 && f0 != NONE && f1 != NONE).then_some((f0 as usize, f1 as usize))
}

fn precompute_face_normals(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Vec<[f32; 3]> {
    let fc = topo.face_first_he.len();
    let mut normals = vec![[0.0f32, 1.0, 0.0]; fc];
    if fc >= 4096 {
        let dst_p = normals.as_mut_ptr() as usize;
        crate::pool::parallel_for(fc, 2048, |beg, end| unsafe {
            let dst = dst_p as *mut [f32; 3];
            for f in beg..end {
                if topo.face_alive.get(f) {
                    *dst.add(f) = face_normal_only(geom, topo, f);
                }
            }
        });
    } else {
        for (f, dst) in normals.iter_mut().enumerate() {
            if topo.face_alive.get(f) {
                *dst = face_normal_only(geom, topo, f);
            }
        }
    }
    normals
}

#[inline]
fn edge_dihedral_from_normals(topo: &HalfEdgeMesh, face_normals: &[[f32; 3]], e: usize) -> f32 {
    let Some((f0, f1)) = edge_two_faces(topo, e) else {
        return std::f32::consts::PI;
    };
    let n0 = face_normals[f0];
    let n1 = face_normals[f1];
    (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0).acos()
}

fn ensure_select_bitsets(topo: &HalfEdgeMesh, attrs: &mut AttributeStore) {
    if attrs.vert_select.len() < topo.vert_count {
        attrs.vert_select.resize(topo.vert_count, false);
    }
    if attrs.edge_select.len() < topo.edge_v0.len() {
        attrs.edge_select.resize(topo.edge_v0.len(), false);
    }
    if attrs.face_select.len() < topo.face_first_he.len() {
        attrs.face_select.resize(topo.face_first_he.len(), false);
    }
}

// ============================================================================
// 1. Domain / Mode Switching (`Vertex <-> Edge <-> Face`) + Rim & Inner Region
// ============================================================================

/// Fast O(N) selection mode conversion between `Vertex`, `Edge`, and `Face` domains!
/// Supports `Contract` (strict Blender switch), `Expand` (any incident element), and `BoundaryOnly` (rim/perimeter)!
pub fn convert_selection(
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    from: SelectionDomain,
    to: SelectionDomain,
    mode: SelectConvertMode,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    if from == to {
        return match to {
            SelectionDomain::Vertex => attrs.vert_select.count_ones() as u32,
            SelectionDomain::Edge => attrs.edge_select.count_ones() as u32,
            SelectionDomain::Face => attrs.face_select.count_ones() as u32,
        };
    }

    let ec = topo.edge_v0.len();
    let fc = topo.face_first_he.len();

    match (from, to) {
        (SelectionDomain::Vertex, SelectionDomain::Edge) => {
            attrs.edge_select.clear_all();
            if attrs.vert_select.count_ones() == 0 {
                return 0;
            }
            let mut cnt = 0u32;
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                let s0 = attrs.vert_select.get(topo.edge_v0[e] as usize);
                let s1 = attrs.vert_select.get(topo.edge_v1[e] as usize);
                let hit = match mode {
                    SelectConvertMode::Contract => s0 && s1,
                    SelectConvertMode::Expand => s0 || s1,
                    SelectConvertMode::BoundaryOnly => s0 ^ s1,
                };
                if hit {
                    attrs.edge_select.set(e, true);
                    cnt += 1;
                }
            }
            cnt
        }
        (SelectionDomain::Vertex, SelectionDomain::Face) => {
            attrs.face_select.clear_all();
            if attrs.vert_select.count_ones() == 0 {
                return 0;
            }
            let mut cnt = 0u32;
            for f_u32 in topo.face_alive.iter_ones() {
                let f = f_u32 as usize;
                if f >= fc { break; }
                let mut all_sel = true;
                let mut any_sel = false;
                for_each_face_he(topo, f, |he| {
                    let s = attrs.vert_select.get(topo.he_origin[he as usize] as usize);
                    all_sel &= s;
                    any_sel |= s;
                });
                let hit = match mode {
                    SelectConvertMode::Contract => all_sel,
                    SelectConvertMode::Expand => any_sel,
                    SelectConvertMode::BoundaryOnly => any_sel && !all_sel,
                };
                if hit {
                    attrs.face_select.set(f, true);
                    cnt += 1;
                }
            }
            cnt
        }
        (SelectionDomain::Edge, SelectionDomain::Vertex) => {
            attrs.vert_select.clear_all();
            for e in attrs.edge_select.iter_ones() {
                let eu = e as usize;
                if eu < ec && topo.edge_alive.get(eu) {
                    attrs.vert_select.set(topo.edge_v0[eu] as usize, true);
                    attrs.vert_select.set(topo.edge_v1[eu] as usize, true);
                }
            }
            attrs.vert_select.count_ones() as u32
        }
        (SelectionDomain::Edge, SelectionDomain::Face) => {
            attrs.face_select.clear_all();
            if attrs.edge_select.count_ones() == 0 {
                return 0;
            }
            let mut cnt = 0u32;
            for f_u32 in topo.face_alive.iter_ones() {
                let f = f_u32 as usize;
                if f >= fc { break; }
                let mut all_sel = true;
                let mut any_sel = false;
                for_each_face_he(topo, f, |he| {
                    let s = attrs.edge_select.get(topo.he_edge[he as usize] as usize);
                    all_sel &= s;
                    any_sel |= s;
                });
                let hit = match mode {
                    SelectConvertMode::Contract => all_sel,
                    SelectConvertMode::Expand => any_sel,
                    SelectConvertMode::BoundaryOnly => any_sel && !all_sel,
                };
                if hit {
                    attrs.face_select.set(f, true);
                    cnt += 1;
                }
            }
            cnt
        }
        (SelectionDomain::Face, SelectionDomain::Edge) => {
            attrs.edge_select.clear_all();
            if mode == SelectConvertMode::BoundaryOnly {
                return select_region_boundary_loop(topo, attrs);
            }
            for f in attrs.face_select.iter_ones() {
                let fu = f as usize;
                if fu < fc && topo.face_alive.get(fu) {
                    for_each_face_he(topo, fu, |he| {
                        attrs.edge_select.set(topo.he_edge[he as usize] as usize, true);
                    });
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        (SelectionDomain::Face, SelectionDomain::Vertex) => {
            attrs.vert_select.clear_all();
            if mode == SelectConvertMode::BoundaryOnly {
                select_region_boundary_loop(topo, attrs);
                for e in attrs.edge_select.iter_ones() {
                    let eu = e as usize;
                    if eu < ec && topo.edge_alive.get(eu) {
                        attrs.vert_select.set(topo.edge_v0[eu] as usize, true);
                        attrs.vert_select.set(topo.edge_v1[eu] as usize, true);
                    }
                }
            } else {
                for f in attrs.face_select.iter_ones() {
                    let fu = f as usize;
                    if fu < fc && topo.face_alive.get(fu) {
                        for_each_face_he(topo, fu, |he| {
                            attrs.vert_select.set(topo.he_origin[he as usize] as usize, true);
                        });
                    }
                }
            }
            attrs.vert_select.count_ones() as u32
        }
        _ => 0,
    }
}

/// **Select Boundary Loop / Rim**: selects every edge on the outer perimeter of the currently selected face region!
pub fn select_region_boundary_loop(topo: &HalfEdgeMesh, attrs: &mut AttributeStore) -> u32 {
    ensure_select_bitsets(topo, attrs);
    attrs.edge_select.clear_all();
    let sel_faces = attrs.face_select.count_ones();
    if sel_faces == 0 {
        return 0;
    }
    let ec = topo.edge_v0.len();
    let mut sel_adj = vec![0u8; ec];
    let mut touched_edges = Vec::with_capacity((sel_faces * 4).min(ec));
    for f in attrs.face_select.iter_ones() {
        let fu = f as usize;
        if fu < topo.face_first_he.len() && topo.face_alive.get(fu) {
            for_each_face_he(topo, fu, |he| {
                let e = topo.he_edge[he as usize] as usize;
                if e < ec {
                    let prev = sel_adj[e];
                    if prev == 0 {
                        touched_edges.push(e);
                    }
                    sel_adj[e] = prev.saturating_add(1);
                }
            });
        }
    }
    let mut cnt = 0u32;
    for e in touched_edges {
        if sel_adj[e] == 1 {
            attrs.edge_select.set(e, true);
            cnt += 1;
        }
    }
    cnt
}

/// **Select Loop Inner-Region**: flood-fills connected face regions bounded by currently selected edges
/// and selects the enclosed region (defaults to the smaller side when `pick_smaller = true`, matching Blender)!
pub fn select_loop_inner_region(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, pick_smaller: bool) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let fc = topo.face_first_he.len();
    if fc == 0 || attrs.edge_select.count_ones() == 0 {
        return 0;
    }
    let mut comp = vec![u32::MAX; fc];
    let mut region_sizes: Vec<u32> = Vec::new();
    let mut q = Vec::with_capacity(256);

    for start in 0..fc {
        if !topo.face_alive.get(start) || comp[start] != u32::MAX {
            continue;
        }
        let cid = region_sizes.len() as u32;
        comp[start] = cid;
        q.clear();
        q.push(start as u32);
        let mut head = 0usize;
        while head < q.len() {
            let f = q[head] as usize;
            head += 1;
            for_each_face_he(topo, f, |he| {
                let e = topo.he_edge[he as usize] as usize;
                if attrs.edge_select.get(e) {
                    return; // Stop at selected edge barrier!
                }
                for_each_edge_face(topo, e, |nf| {
                    let nfu = nf as usize;
                    if comp[nfu] == u32::MAX {
                        comp[nfu] = cid;
                        q.push(nf);
                    }
                });
            });
        }
        region_sizes.push(q.len() as u32);
    }
    if region_sizes.len() < 2 {
        return 0;
    }
    let chosen_cid = if pick_smaller {
        region_sizes.iter().enumerate().min_by_key(|&(_, &sz)| sz).map(|(i, _)| i as u32).unwrap_or(0)
    } else {
        region_sizes.iter().enumerate().max_by_key(|&(_, &sz)| sz).map(|(i, _)| i as u32).unwrap_or(0)
    };
    attrs.face_select.clear_all();
    for (f, &cid) in comp.iter().enumerate() {
        if cid == chosen_cid {
            attrs.face_select.set(f, true);
        }
    }
    region_sizes[chosen_cid as usize]
}

// ============================================================================
// 2. Chain, Loop, Ring, Flat, Delimited Linked & Dijkstra Shortest-Path Traversals
// ============================================================================

/// **First-Class Chain Select (`select_edge_chain`)**:
/// walks smoothly in BOTH directions from `start_edge`, always picking the continuation edge with
/// the smallest turning angle (`<= max_turn_angle_rad`). Optionally stops at T-junctions/poles,
/// UV seams, or sharp edges — works on triangles, n-gons, CAD creases, and boundary rims alike!
#[allow(clippy::too_many_arguments)]
pub fn select_edge_chain(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_edge: u32,
    max_turn_angle_rad: f32,
    stop_at_junctions: bool,
    stop_at_seams: bool,
    stop_at_sharp: bool,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    if (start_edge as usize) >= ec || !topo.edge_alive.get(start_edge as usize) {
        return Vec::new();
    }
    let csr = VertEdgeCsr::build(topo);
    select_edge_chain_with_csr(geom, topo, attrs, &csr, start_edge, max_turn_angle_rad, stop_at_junctions, stop_at_seams, stop_at_sharp)
}

#[allow(clippy::too_many_arguments)]
fn select_edge_chain_with_csr(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    csr: &VertEdgeCsr,
    start_edge: u32,
    max_turn_angle_rad: f32,
    stop_at_junctions: bool,
    stop_at_seams: bool,
    stop_at_sharp: bool,
) -> Vec<u32> {
    let ec = topo.edge_v0.len();
    let cos_lim = max_turn_angle_rad.cos();
    let mut visited = vec![false; ec];
    visited[start_edge as usize] = true;
    attrs.edge_select.set(start_edge as usize, true);
    let mut chain = vec![start_edge];

    let walk = |init_e: u32, init_v: u32, visited: &mut [bool], out: &mut Vec<u32>, attrs: &mut AttributeStore| {
        let mut cur_e = init_e;
        let mut cur_v = init_v;
        loop {
            let prev_v = if topo.edge_v0[cur_e as usize] == cur_v {
                topo.edge_v1[cur_e as usize]
            } else {
                topo.edge_v0[cur_e as usize]
            };
            let dx = geom.px[cur_v as usize] - geom.px[prev_v as usize];
            let dy = geom.py[cur_v as usize] - geom.py[prev_v as usize];
            let dz = geom.pz[cur_v as usize] - geom.pz[prev_v as usize];
            let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
            let dir = [dx / dl, dy / dl, dz / dl];

            let incident = csr.edges_of(cur_v);
            if stop_at_junctions && incident.len() > 2 && incident.len() != 4 {
                break;
            }
            let mut best_e = NONE;
            let mut best_dot = cos_lim;
            for &ne in incident {
                if ne == cur_e || visited[ne as usize] { continue; }
                if stop_at_seams && (ne as usize) < attrs.edge_seam.len() && attrs.edge_seam.get(ne as usize) { continue; }
                if stop_at_sharp && (ne as usize) < attrs.edge_sharp.len() && attrs.edge_sharp.get(ne as usize) { continue; }
                let nv = if topo.edge_v0[ne as usize] == cur_v { topo.edge_v1[ne as usize] } else { topo.edge_v0[ne as usize] };
                let ndx = geom.px[nv as usize] - geom.px[cur_v as usize];
                let ndy = geom.py[nv as usize] - geom.py[cur_v as usize];
                let ndz = geom.pz[nv as usize] - geom.pz[cur_v as usize];
                let ndl = (ndx * ndx + ndy * ndy + ndz * ndz).sqrt().max(1e-12);
                let d = (ndx * dir[0] + ndy * dir[1] + ndz * dir[2]) / ndl;
                if d > best_dot {
                    best_dot = d;
                    best_e = ne;
                }
            }
            if best_e == NONE {
                break;
            }
            visited[best_e as usize] = true;
            attrs.edge_select.set(best_e as usize, true);
            out.push(best_e);
            cur_v = if topo.edge_v0[best_e as usize] == cur_v { topo.edge_v1[best_e as usize] } else { topo.edge_v0[best_e as usize] };
            cur_e = best_e;
        }
    };

    let v0 = topo.edge_v0[start_edge as usize];
    let v1 = topo.edge_v1[start_edge as usize];
    let mut fwd = Vec::new();
    walk(start_edge, v1, &mut visited, &mut fwd, attrs);
    let mut bwd = Vec::new();
    walk(start_edge, v0, &mut visited, &mut bwd, attrs);
    bwd.reverse();
    bwd.extend(chain);
    bwd.extend(fwd);
    chain = bwd;
    chain
}

/// **Smart Edge Loop** (handles BOTH 4-valent quad interior loops AND open boundary rim loops automatically!).
pub fn select_edge_loop(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_edge: u32,
    stop_at_seams: bool,
    stop_at_sharp: bool,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    if (start_edge as usize) >= ec || !topo.edge_alive.get(start_edge as usize) {
        return Vec::new();
    }
    // If start_edge is a mesh boundary rim edge, walk the entire boundary rim!
    if edge_face_count(topo, start_edge as usize) == 1 {
        let csr = VertEdgeCsr::build(topo);
        let mut visited = vec![false; ec];
        visited[start_edge as usize] = true;
        attrs.edge_select.set(start_edge as usize, true);
        let mut loop_e = vec![start_edge];
        for init_v in [topo.edge_v1[start_edge as usize], topo.edge_v0[start_edge as usize]] {
            let mut cur_e = start_edge;
            let mut cur_v = init_v;
            loop {
                let mut next = NONE;
                for &ne in csr.edges_of(cur_v) {
                    if ne != cur_e && !visited[ne as usize] && edge_face_count(topo, ne as usize) == 1 {
                        next = ne;
                        break;
                    }
                }
                if next == NONE { break; }
                visited[next as usize] = true;
                attrs.edge_select.set(next as usize, true);
                loop_e.push(next);
                cur_v = if topo.edge_v0[next as usize] == cur_v { topo.edge_v1[next as usize] } else { topo.edge_v0[next as usize] };
                cur_e = next;
            }
        }
        return loop_e;
    }
    // Otherwise walk interior quad loop via half-edge opposite-at-4-valent-vertex, falling back to smooth chain!
    let mut visited = vec![false; ec];
    visited[start_edge as usize] = true;
    attrs.edge_select.set(start_edge as usize, true);
    let mut res = vec![start_edge];
    let csr = VertEdgeCsr::build(topo);

    let step_quad = |e: u32, v: u32| -> u32 {
        let inc = csr.edges_of(v);
        if inc.len() != 4 { return NONE; }
        // Find edge at `v` sharing NO face with `e` (the topologically opposite edge at a 4-valent vertex!).
        let mut e_faces = [NONE; 4];
        let mut ef_cnt = 0usize;
        for_each_edge_face(topo, e as usize, |f| { if ef_cnt < 4 { e_faces[ef_cnt] = f; ef_cnt += 1; } });
        for &cand in inc {
            if cand == e { continue; }
            let mut shares = false;
            for_each_edge_face(topo, cand as usize, |f| {
                for &ef in &e_faces[..ef_cnt] {
                    if ef == f { shares = true; }
                }
            });
            if !shares {
                return cand;
            }
        }
        NONE
    };

    for init_v in [topo.edge_v1[start_edge as usize], topo.edge_v0[start_edge as usize]] {
        let mut cur_e = start_edge;
        let mut cur_v = init_v;
        loop {
            let next = step_quad(cur_e, cur_v);
            if next == NONE || visited[next as usize] { break; }
            if stop_at_seams && (next as usize) < attrs.edge_seam.len() && attrs.edge_seam.get(next as usize) { break; }
            if stop_at_sharp && (next as usize) < attrs.edge_sharp.len() && attrs.edge_sharp.get(next as usize) { break; }
            visited[next as usize] = true;
            attrs.edge_select.set(next as usize, true);
            res.push(next);
            cur_v = if topo.edge_v0[next as usize] == cur_v { topo.edge_v1[next as usize] } else { topo.edge_v0[next as usize] };
            cur_e = next;
        }
    }
    if res.len() == 1 {
        return select_edge_chain_with_csr(geom, topo, attrs, &csr, start_edge, 45.0f32.to_radians(), true, stop_at_seams, stop_at_sharp);
    }
    res
}

/// **Edge Ring** across parallel opposite edges of quads, with built-in **Nth Checker Skip** (`step_nth >= 1`)!
pub fn select_edge_ring(
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_edge: u32,
    step_nth: u32,
    offset: u32,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    if (start_edge as usize) >= ec || !topo.edge_alive.get(start_edge as usize) {
        return Vec::new();
    }
    let mut visited = vec![false; ec];
    visited[start_edge as usize] = true;

    let start_he = topo.edge_he[start_edge as usize];
    let mut dirs = [NONE; 2];
    let mut ndirs = 0usize;
    if start_he != NONE {
        dirs[0] = start_he;
        ndirs = 1;
        let rn = topo.he_radial_next[start_he as usize];
        if rn != NONE && rn != start_he {
            dirs[1] = rn;
            ndirs = 2;
        }
    }

    let walk_dir = |dir_he: u32, visited: &mut [bool]| -> Vec<u32> {
        let mut out = Vec::new();
        let mut he = dir_he;
        loop {
            let f = topo.he_face[he as usize];
            if f == NONE || topo.face_vert_count[f as usize] != 4 { break; }
            let opp_he = topo.he_next[topo.he_next[he as usize] as usize];
            let opp_e = topo.he_edge[opp_he as usize];
            if opp_e == NONE || visited[opp_e as usize] { break; }
            visited[opp_e as usize] = true;
            out.push(opp_e);
            let next_he = topo.he_radial_next[opp_he as usize];
            if next_he == NONE || next_he == opp_he { break; }
            he = next_he;
        }
        out
    };

    let fwd = if ndirs >= 1 { walk_dir(dirs[0], &mut visited) } else { Vec::new() };
    let mut bwd = if ndirs >= 2 { walk_dir(dirs[1], &mut visited) } else { Vec::new() };
    bwd.reverse();
    let mut ordered = Vec::with_capacity(bwd.len() + 1 + fwd.len());
    ordered.extend_from_slice(&bwd);
    ordered.push(start_edge);
    ordered.extend_from_slice(&fwd);

    let step = step_nth.max(1) as usize;
    let off = (offset as usize) % step;
    let mut selected = Vec::with_capacity(ordered.len());
    for (idx, &e) in ordered.iter().enumerate() {
        if idx % step == off {
            attrs.edge_select.set(e as usize, true);
            selected.push(e);
        }
    }
    selected
}

/// **Quad Face Loop**: walks across opposite edges of quads starting from `(start_face, guide_edge)`!
pub fn select_face_loop(
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_face: u32,
    guide_edge: u32,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let fc = topo.face_first_he.len();
    if (start_face as usize) >= fc || !topo.face_alive.get(start_face as usize) {
        return Vec::new();
    }
    let mut visited = vec![false; fc];
    visited[start_face as usize] = true;
    attrs.face_select.set(start_face as usize, true);
    let mut out = vec![start_face];

    // Find the half-edge of `start_face` lying on `guide_edge`.
    let mut seed_he = NONE;
    for_each_face_he(topo, start_face as usize, |he| {
        if topo.he_edge[he as usize] == guide_edge {
            seed_he = he;
        }
    });
    if seed_he == NONE || topo.face_vert_count[start_face as usize] != 4 {
        return out;
    }
    let opp_seed = topo.he_next[topo.he_next[seed_he as usize] as usize];

    for init_he in [seed_he, opp_seed] {
        let mut he = init_he;
        loop {
            let across = topo.he_radial_next[he as usize];
            if across == NONE || across == he { break; }
            let nf = topo.he_face[across as usize];
            if nf == NONE || !topo.face_alive.get(nf as usize) || visited[nf as usize] { break; }
            visited[nf as usize] = true;
            attrs.face_select.set(nf as usize, true);
            out.push(nf);
            if topo.face_vert_count[nf as usize] != 4 { break; }
            he = topo.he_next[topo.he_next[across as usize] as usize];
        }
    }
    out
}

/// **Linked Flat / Coplanar Faces**: flood-fills across shared edges from `seed_face`, stopping whenever
/// adjacent face normals differ by `> max_angle_rad` (or distance to seed plane exceeds `1e-3` when `coplanar_only = true`).
pub fn select_linked_flat_faces(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    seed_face: u32,
    max_angle_rad: f32,
    coplanar_only: bool,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let fc = topo.face_first_he.len();
    if (seed_face as usize) >= fc || !topo.face_alive.get(seed_face as usize) {
        return 0;
    }
    let cos_lim = max_angle_rad.cos();
    let (seed_n, seed_c, _) = face_normal_centroid_area(geom, topo, seed_face as usize);
    let mut visited = vec![false; fc];
    let mut q = vec![(seed_face, seed_n)];
    visited[seed_face as usize] = true;
    attrs.face_select.set(seed_face as usize, true);
    let mut cnt = 1u32;
    let mut head = 0usize;

    while head < q.len() {
        let (f_u32, fnrm) = q[head];
        let f = f_u32 as usize;
        head += 1;
        let ref_n = if coplanar_only { seed_n } else { fnrm };
        for_each_face_he(topo, f, |he| {
            let e = topo.he_edge[he as usize] as usize;
            for_each_edge_face(topo, e, |nf| {
                let nfu = nf as usize;
                if visited[nfu] { return; }
                let nn = if coplanar_only {
                    let (nn, nc, _) = face_normal_centroid_area(geom, topo, nfu);
                    let dot = nn[0] * ref_n[0] + nn[1] * ref_n[1] + nn[2] * ref_n[2];
                    if dot < cos_lim { return; }
                    let plane_d = ((nc[0] - seed_c[0]) * seed_n[0]
                        + (nc[1] - seed_c[1]) * seed_n[1]
                        + (nc[2] - seed_c[2]) * seed_n[2])
                        .abs();
                    if plane_d > 1e-3 { return; }
                    nn
                } else {
                    let nn = face_normal_only(geom, topo, nfu);
                    let dot = nn[0] * ref_n[0] + nn[1] * ref_n[1] + nn[2] * ref_n[2];
                    if dot < cos_lim { return; }
                    nn
                };
                visited[nfu] = true;
                attrs.face_select.set(nfu, true);
                q.push((nf, nn));
                cnt += 1;
            });
        });
    }
    cnt
}

/// **Blender 5 Delimited Select Linked (`L`)**: flood-fills linked faces (and syncs to `domain`)
/// stopping cleanly at any combination of `SEAM`, `SHARP`, `MATERIAL`, `FACE_SET`, `UV_ISLAND`, or `NORMAL_ANGLE`!
pub fn select_linked_delimited(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    domain: SelectionDomain,
    seed: u32,
    delimit: LinkedDelimitFlags,
    normal_angle_rad: f32,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let fc = topo.face_first_he.len();
    if fc == 0 { return 0; }

    let seed_face = match domain {
        SelectionDomain::Face => seed,
        SelectionDomain::Edge => {
            let mut f0 = NONE;
            for_each_edge_face(topo, seed as usize, |f| { if f0 == NONE { f0 = f; } });
            f0
        }
        SelectionDomain::Vertex => {
            let he = topo.vert_he.get(seed as usize).copied().unwrap_or(NONE);
            if he != NONE { topo.he_face[he as usize] } else { NONE }
        }
    };
    if seed_face == NONE || (seed_face as usize) >= fc || !topo.face_alive.get(seed_face as usize) {
        return 0;
    }

    let mat_col = if delimit.contains(LinkedDelimitFlags::MATERIAL) {
        match attrs.get(AttrDomain::Face, semantic::MATERIAL_SLOT) { Some(AttrColumn::U32(v)) => Some(v.as_slice()), _ => None }
    } else {
        None
    };
    let fs_col = if delimit.contains(LinkedDelimitFlags::FACE_SET) {
        match attrs.get(AttrDomain::Face, semantic::FACE_SET) { Some(AttrColumn::I32(v)) => Some(v.as_slice()), _ => None }
    } else {
        None
    };
    let isl_col = if delimit.contains(LinkedDelimitFlags::UV_ISLAND) {
        match attrs.get(AttrDomain::Vertex, semantic::UV_ISLAND) { Some(AttrColumn::U32(v)) => Some(v.as_slice()), _ => None }
    } else {
        None
    };
    let cos_lim = normal_angle_rad.cos();
    let check_normal = delimit.contains(LinkedDelimitFlags::NORMAL_ANGLE);
    let mut normal_cache: Vec<[f32; 3]> = if check_normal {
        vec![[f32::NAN; 3]; fc]
    } else {
        Vec::new()
    };
    let mut get_normal = |face: usize| -> [f32; 3] {
        let cached = normal_cache[face];
        if !cached[0].is_nan() {
            cached
        } else {
            let n = face_normal_only(geom, topo, face);
            normal_cache[face] = n;
            n
        }
    };

    let mut visited = vec![false; fc];
    let mut q = vec![seed_face];
    visited[seed_face as usize] = true;
    let mut head = 0usize;

    while head < q.len() {
        let f = q[head] as usize;
        head += 1;
        let f_mat = mat_col.and_then(|c| c.get(f).copied()).unwrap_or(0);
        let f_fs = fs_col.and_then(|c| c.get(f).copied()).unwrap_or(0);
        let f_isl = isl_col.and_then(|c| {
            let he = topo.face_first_he[f];
            c.get(topo.he_origin[he as usize] as usize).copied()
        }).unwrap_or(0);
        let f_nrm = if check_normal {
            get_normal(f)
        } else {
            [0.0, 1.0, 0.0]
        };

        for_each_face_he(topo, f, |he| {
            let e = topo.he_edge[he as usize] as usize;
            if delimit.contains(LinkedDelimitFlags::SEAM) && e < attrs.edge_seam.len() && attrs.edge_seam.get(e) { return; }
            if delimit.contains(LinkedDelimitFlags::SHARP) && e < attrs.edge_sharp.len() && attrs.edge_sharp.get(e) { return; }
            for_each_edge_face(topo, e, |nf| {
                let nfu = nf as usize;
                if visited[nfu] { return; }
                if delimit.contains(LinkedDelimitFlags::MATERIAL) {
                    if mat_col.and_then(|c| c.get(nfu).copied()).unwrap_or(0) != f_mat { return; }
                }
                if delimit.contains(LinkedDelimitFlags::FACE_SET) {
                    if fs_col.and_then(|c| c.get(nfu).copied()).unwrap_or(0) != f_fs { return; }
                }
                if delimit.contains(LinkedDelimitFlags::UV_ISLAND) {
                    let n_isl = isl_col.and_then(|c| {
                        let nhe = topo.face_first_he[nfu];
                        c.get(topo.he_origin[nhe as usize] as usize).copied()
                    }).unwrap_or(0);
                    if n_isl != f_isl { return; }
                }
                if check_normal {
                    let nn = get_normal(nfu);
                    if nn[0] * f_nrm[0] + nn[1] * f_nrm[1] + nn[2] * f_nrm[2] < cos_lim { return; }
                }
                visited[nfu] = true;
                q.push(nf);
            });
        });
    }

    match domain {
        SelectionDomain::Face => {
            for &f in &q { attrs.face_select.set(f as usize, true); }
            q.len() as u32
        }
        SelectionDomain::Edge => {
            let mut cnt = 0u32;
            for &f in &q {
                for_each_face_he(topo, f as usize, |he| {
                    let e = topo.he_edge[he as usize] as usize;
                    if !attrs.edge_select.get(e) {
                        attrs.edge_select.set(e, true);
                        cnt += 1;
                    }
                });
            }
            cnt
        }
        SelectionDomain::Vertex => {
            let mut cnt = 0u32;
            for &f in &q {
                for_each_face_he(topo, f as usize, |he| {
                    let v = topo.he_origin[he as usize] as usize;
                    if !attrs.vert_select.get(v) {
                        attrs.vert_select.set(v, true);
                        cnt += 1;
                    }
                });
            }
            cnt
        }
    }
}

#[derive(Copy, Clone)]
struct HeapItem {
    cost: f32,
    node: u32,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool { self.cost.to_bits() == other.cost.to_bits() }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

/// **Dijkstra Shortest Path on Edges** (geodesic 3D distance OR pure topological hop distance!).
pub fn select_shortest_path_edge(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_edge: u32,
    end_edge: u32,
    topology_distance: bool,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    if (start_edge as usize) >= ec || (end_edge as usize) >= ec { return Vec::new(); }
    if start_edge == end_edge {
        attrs.edge_select.set(start_edge as usize, true);
        return vec![start_edge];
    }
    let csr = VertEdgeCsr::build(topo);
    let mut dist = vec![f32::INFINITY; ec];
    let mut prev = vec![NONE; ec];
    let mut heap = BinaryHeap::new();
    dist[start_edge as usize] = 0.0;
    heap.push(HeapItem { cost: 0.0, node: start_edge });

    while let Some(HeapItem { cost, node }) = heap.pop() {
        if node == end_edge { break; }
        if cost > dist[node as usize] { continue; }
        let v0 = topo.edge_v0[node as usize];
        let v1 = topo.edge_v1[node as usize];
        for v in [v0, v1] {
            for &ne in csr.edges_of(v) {
                if ne == node { continue; }
                let step = if topology_distance { 1.0 } else { edge_len(geom, topo, ne as usize).max(1e-5) };
                let nd = cost + step;
                if nd < dist[ne as usize] {
                    dist[ne as usize] = nd;
                    prev[ne as usize] = node;
                    heap.push(HeapItem { cost: nd, node: ne });
                }
            }
        }
    }
    if prev[end_edge as usize] == NONE { return Vec::new(); }
    let mut path = Vec::new();
    let mut cur = end_edge;
    while cur != NONE {
        attrs.edge_select.set(cur as usize, true);
        path.push(cur);
        if cur == start_edge { break; }
        cur = prev[cur as usize];
    }
    path.reverse();
    path
}

/// **Dijkstra Shortest Path on Faces** (with optional Blender **Fill Region** mode selecting all faces
/// whose combined geodesic distance from `start_face` and `end_face` lies within the shortest corridor!).
pub fn select_shortest_path_face(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    start_face: u32,
    end_face: u32,
    fill_region: bool,
) -> Vec<u32> {
    ensure_select_bitsets(topo, attrs);
    let fc = topo.face_first_he.len();
    if (start_face as usize) >= fc || (end_face as usize) >= fc { return Vec::new(); }
    if start_face == end_face {
        attrs.face_select.set(start_face as usize, true);
        return vec![start_face];
    }
    let mut centroids: Vec<[f32; 3]> = vec![[f32::NAN; 3]; fc];
    let centroid_of = |f: usize, centroids: &mut [[f32; 3]]| -> [f32; 3] {
        let c = centroids[f];
        if !c[0].is_nan() {
            c
        } else {
            let computed = if topo.face_alive.get(f) { face_centroid(geom, topo, f) } else { [0.0; 3] };
            centroids[f] = computed;
            computed
        }
    };

    if fill_region {
        // Bounded bidirectional corridor search: all step weights are strictly positive, so any face
        // satisfying `d0[f] + d1[f] <= lim` must satisfy both `d0[f] <= lim` and `d1[f] <= lim`.
        let mut d0 = vec![f32::INFINITY; fc];
        let mut heap = BinaryHeap::new();
        d0[start_face as usize] = 0.0;
        heap.push(HeapItem { cost: 0.0, node: start_face });
        let mut limit = f32::INFINITY;
        while let Some(HeapItem { cost, node }) = heap.pop() {
            if cost > limit { break; }
            if cost > d0[node as usize] { continue; }
            if node == end_face {
                limit = cost * 1.05 + 1e-4;
            }
            let c0 = centroid_of(node as usize, &mut centroids);
            for_each_face_he(topo, node as usize, |he| {
                let e = topo.he_edge[he as usize] as usize;
                for_each_edge_face(topo, e, |nf| {
                    if nf == node { return; }
                    let c1 = centroid_of(nf as usize, &mut centroids);
                    let step = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt().max(1e-5);
                    let nd = cost + step;
                    if nd <= limit && nd < d0[nf as usize] {
                        d0[nf as usize] = nd;
                        heap.push(HeapItem { cost: nd, node: nf });
                    }
                });
            });
        }
        let target_d = d0[end_face as usize];
        if !target_d.is_finite() { return Vec::new(); }
        let lim = target_d * 1.05 + 1e-4;

        let mut d1 = vec![f32::INFINITY; fc];
        heap.clear();
        d1[end_face as usize] = 0.0;
        heap.push(HeapItem { cost: 0.0, node: end_face });
        let mut filled = Vec::new();
        while let Some(HeapItem { cost, node }) = heap.pop() {
            if cost > lim { break; }
            if cost > d1[node as usize] { continue; }
            if d0[node as usize] + cost <= lim && topo.face_alive.get(node as usize) {
                attrs.face_select.set(node as usize, true);
                filled.push(node);
            }
            let c0 = centroid_of(node as usize, &mut centroids);
            for_each_face_he(topo, node as usize, |he| {
                let e = topo.he_edge[he as usize] as usize;
                for_each_edge_face(topo, e, |nf| {
                    if nf == node { return; }
                    let c1 = centroid_of(nf as usize, &mut centroids);
                    let step = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt().max(1e-5);
                    let nd = cost + step;
                    if nd <= lim && nd < d1[nf as usize] {
                        d1[nf as usize] = nd;
                        heap.push(HeapItem { cost: nd, node: nf });
                    }
                });
            });
        }
        filled.sort_unstable();
        return filled;
    }

    let mut dist = vec![f32::INFINITY; fc];
    let mut prev = vec![NONE; fc];
    let mut heap = BinaryHeap::new();
    dist[start_face as usize] = 0.0;
    heap.push(HeapItem { cost: 0.0, node: start_face });
    while let Some(HeapItem { cost, node }) = heap.pop() {
        if node == end_face { break; }
        if cost > dist[node as usize] { continue; }
        let c0 = centroid_of(node as usize, &mut centroids);
        for_each_face_he(topo, node as usize, |he| {
            let e = topo.he_edge[he as usize] as usize;
            for_each_edge_face(topo, e, |nf| {
                if nf == node { return; }
                let c1 = centroid_of(nf as usize, &mut centroids);
                let step = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt().max(1e-5);
                let nd = cost + step;
                if nd < dist[nf as usize] {
                    dist[nf as usize] = nd;
                    prev[nf as usize] = node;
                    heap.push(HeapItem { cost: nd, node: nf });
                }
            });
        });
    }
    if prev[end_face as usize] == NONE { return Vec::new(); }
    let mut path = Vec::new();
    let mut cur = end_face;
    while cur != NONE {
        attrs.face_select.set(cur as usize, true);
        path.push(cur);
        if cur == start_face { break; }
        cur = prev[cur as usize];
    }
    path.reverse();
    path
}

// ============================================================================
// 3. Grow / Shrink, Checker Deselect, Invert, All, Random & Mirror (All Domains!)
// ============================================================================

/// **Select More (`Ctrl++`)** across Vertex, Edge, OR Face domains!
pub fn select_more(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, domain: SelectionDomain, face_step: bool) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    let fc = topo.face_first_he.len();
    match domain {
        SelectionDomain::Vertex => {
            if attrs.vert_select.count_ones() == 0 {
                return 0;
            }
            let mut next = attrs.vert_select.clone();
            if face_step {
                for f_u32 in topo.face_alive.iter_ones() {
                    let f = f_u32 as usize;
                    if f >= fc { break; }
                    let mut any = false;
                    for_each_face_he(topo, f, |he| { any |= attrs.vert_select.get(topo.he_origin[he as usize] as usize); });
                    if any {
                        for_each_face_he(topo, f, |he| { next.set(topo.he_origin[he as usize] as usize, true); });
                    }
                }
            } else {
                for e_u32 in topo.edge_alive.iter_ones() {
                    let e = e_u32 as usize;
                    if e >= ec { break; }
                    let (a, b) = (topo.edge_v0[e] as usize, topo.edge_v1[e] as usize);
                    if attrs.vert_select.get(a) || attrs.vert_select.get(b) {
                        next.set(a, true);
                        next.set(b, true);
                    }
                }
            }
            attrs.vert_select = next;
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            if attrs.edge_select.count_ones() == 0 {
                return 0;
            }
            let mut touched_v = BitSet::new(topo.vert_count);
            for e in attrs.edge_select.iter_ones() {
                let eu = e as usize;
                if eu < ec && topo.edge_alive.get(eu) {
                    touched_v.set(topo.edge_v0[eu] as usize, true);
                    touched_v.set(topo.edge_v1[eu] as usize, true);
                }
            }
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if touched_v.get(topo.edge_v0[e] as usize) || touched_v.get(topo.edge_v1[e] as usize) {
                    attrs.edge_select.set(e, true);
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            if attrs.face_select.count_ones() == 0 {
                return 0;
            }
            let mut next = attrs.face_select.clone();
            if face_step {
                let mut touched_v = BitSet::new(topo.vert_count);
                for f in attrs.face_select.iter_ones() {
                    for_each_face_he(topo, f as usize, |he| { touched_v.set(topo.he_origin[he as usize] as usize, true); });
                }
                for f_u32 in topo.face_alive.iter_ones() {
                    let f = f_u32 as usize;
                    if f >= fc { break; }
                    if next.get(f) { continue; }
                    let mut hit = false;
                    for_each_face_he(topo, f, |he| { hit |= touched_v.get(topo.he_origin[he as usize] as usize); });
                    if hit { next.set(f, true); }
                }
            } else {
                for f in attrs.face_select.iter_ones() {
                    for_each_face_he(topo, f as usize, |he| {
                        let e = topo.he_edge[he as usize] as usize;
                        for_each_edge_face(topo, e, |nf| { next.set(nf as usize, true); });
                    });
                }
            }
            attrs.face_select = next;
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **Select Less (`Ctrl+-`)** across Vertex, Edge, OR Face domains!
pub fn select_less(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, domain: SelectionDomain, face_step: bool) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let ec = topo.edge_v0.len();
    let fc = topo.face_first_he.len();
    match domain {
        SelectionDomain::Vertex => {
            if attrs.vert_select.count_ones() == 0 {
                return 0;
            }
            let mut next = attrs.vert_select.clone();
            if face_step {
                for f_u32 in topo.face_alive.iter_ones() {
                    let f = f_u32 as usize;
                    if f >= fc { break; }
                    let mut all_sel = true;
                    for_each_face_he(topo, f, |he| {
                        if !attrs.vert_select.get(topo.he_origin[he as usize] as usize) {
                            all_sel = false;
                        }
                    });
                    if !all_sel {
                        for_each_face_he(topo, f, |he| { next.set(topo.he_origin[he as usize] as usize, false); });
                    }
                }
            } else {
                for e_u32 in topo.edge_alive.iter_ones() {
                    let e = e_u32 as usize;
                    if e >= ec { break; }
                    let (a, b) = (topo.edge_v0[e] as usize, topo.edge_v1[e] as usize);
                    if attrs.vert_select.get(a) ^ attrs.vert_select.get(b) {
                        next.set(a, false);
                        next.set(b, false);
                    }
                }
            }
            attrs.vert_select = next;
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            if attrs.edge_select.count_ones() == 0 {
                return 0;
            }
            let mut border_v = BitSet::new(topo.vert_count);
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if !attrs.edge_select.get(e) {
                    border_v.set(topo.edge_v0[e] as usize, true);
                    border_v.set(topo.edge_v1[e] as usize, true);
                }
            }
            let mut next = attrs.edge_select.clone();
            for e in attrs.edge_select.iter_ones() {
                let eu = e as usize;
                if border_v.get(topo.edge_v0[eu] as usize) || border_v.get(topo.edge_v1[eu] as usize) {
                    next.set(eu, false);
                }
            }
            attrs.edge_select = next;
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            if attrs.face_select.count_ones() == 0 {
                return 0;
            }
            let mut next = attrs.face_select.clone();
            if face_step {
                let mut unsel_v = BitSet::new(topo.vert_count);
                for f_u32 in topo.face_alive.iter_ones() {
                    let f = f_u32 as usize;
                    if f >= fc { break; }
                    if !attrs.face_select.get(f) {
                        for_each_face_he(topo, f, |he| { unsel_v.set(topo.he_origin[he as usize] as usize, true); });
                    }
                }
                for f in attrs.face_select.iter_ones() {
                    let fu = f as usize;
                    let mut border = false;
                    for_each_face_he(topo, fu, |he| { border |= unsel_v.get(topo.he_origin[he as usize] as usize); });
                    if border { next.set(fu, false); }
                }
            } else {
                for f in attrs.face_select.iter_ones() {
                    let fu = f as usize;
                    let mut border = false;
                    for_each_face_he(topo, fu, |he| {
                        let e = topo.he_edge[he as usize] as usize;
                        for_each_edge_face(topo, e, |nf| {
                            if !attrs.face_select.get(nf as usize) { border = true; }
                        });
                    });
                    if border { next.set(fu, false); }
                }
            }
            attrs.face_select = next;
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **Checker Deselect**: keeps `keep_nth`, skips `skip`, starting at `offset` across any selected domain!
pub fn select_checker_deselect(
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    domain: SelectionDomain,
    keep_nth: u32,
    skip: u32,
    offset: u32,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let k = keep_nth.max(1) as usize;
    let s = skip.max(1) as usize;
    let period = k + s;
    let off = offset as usize;
    let bs = match domain {
        SelectionDomain::Vertex => &mut attrs.vert_select,
        SelectionDomain::Edge => &mut attrs.edge_select,
        SelectionDomain::Face => &mut attrs.face_select,
    };
    let sel: Vec<u32> = bs.iter_ones().collect();
    bs.clear_all();
    let mut kept = 0u32;
    for (i, &id) in sel.iter().enumerate() {
        if ((i + off) % period) < k {
            bs.set(id as usize, true);
            kept += 1;
        }
    }
    kept
}

/// **Select All / None** across Vertex, Edge, or Face!
pub fn select_all(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, domain: SelectionDomain, select: bool) -> u32 {
    ensure_select_bitsets(topo, attrs);
    match domain {
        SelectionDomain::Vertex => {
            if select {
                attrs.vert_select.copy_masked(&topo.vert_alive, topo.vert_count);
            } else {
                attrs.vert_select.clear_all();
            }
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            if select {
                attrs.edge_select.copy_masked(&topo.edge_alive, topo.edge_v0.len());
            } else {
                attrs.edge_select.clear_all();
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            if select {
                attrs.face_select.copy_masked(&topo.face_alive, topo.face_first_he.len());
            } else {
                attrs.face_select.clear_all();
            }
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **Select Invert (`Ctrl+I`)** across Vertex, Edge, or Face!
pub fn select_invert(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, domain: SelectionDomain) -> u32 {
    ensure_select_bitsets(topo, attrs);
    match domain {
        SelectionDomain::Vertex => {
            attrs.vert_select.xor_masked(&topo.vert_alive, topo.vert_count);
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            attrs.edge_select.xor_masked(&topo.edge_alive, topo.edge_v0.len());
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            attrs.face_select.xor_masked(&topo.face_alive, topo.face_first_he.len());
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **Select Random** (`ratio` in `[0, 1]`, deterministic seed) across Vertex, Edge, or Face!
pub fn select_random(topo: &HalfEdgeMesh, attrs: &mut AttributeStore, domain: SelectionDomain, ratio: f32, seed: u32) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let thresh = (ratio.clamp(0.0, 1.0) * (u32::MAX as f32)) as u32;
    let hash = |i: u32| -> u32 {
        let mut x = i.wrapping_mul(747_796_405) ^ seed.wrapping_mul(2_891_336_453);
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x
    };
    match domain {
        SelectionDomain::Vertex => {
            attrs.vert_select.clear_all();
            let vc = topo.vert_count;
            for v_u32 in topo.vert_alive.iter_ones() {
                let v = v_u32 as usize;
                if v >= vc { break; }
                if hash(v_u32) <= thresh { attrs.vert_select.set(v, true); }
            }
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            attrs.edge_select.clear_all();
            let ec = topo.edge_v0.len();
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if hash(e_u32) <= thresh { attrs.edge_select.set(e, true); }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            attrs.face_select.clear_all();
            let fc = topo.face_first_he.len();
            for f_u32 in topo.face_alive.iter_ones() {
                let f = f_u32 as usize;
                if f >= fc { break; }
                if hash(f_u32) <= thresh { attrs.face_select.set(f, true); }
            }
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **O((N + S) log N) KD-Tree Select Mirror** across X (`0`), Y (`1`), or Z (`2`) on Vertex, Edge, or Face.
pub fn select_mirror(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    domain: SelectionDomain,
    axis: u32,
    extend: bool,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let ax = (axis as usize).min(2);
    let max_d2 = 1.0001e-6f32; // exact 1e-3 Euclidean radius without grid-boundary misses
    let mirror_pt = |mut p: [f32; 3]| -> [f32; 3] { p[ax] = -p[ax]; p };

    match domain {
        SelectionDomain::Vertex => {
            let src: Vec<u32> = attrs.vert_select.iter_ones().collect();
            if src.is_empty() {
                return 0;
            }
            let mut items = Vec::with_capacity(topo.vert_count);
            for v in 0..topo.vert_count {
                if topo.vert_alive.get(v) {
                    items.push(([geom.px[v], geom.py[v], geom.pz[v]], v as u32));
                }
            }
            let tree = VertexKdTree::from_points(items);
            if !extend { attrs.vert_select.clear_all(); }
            if src.len() >= 1024 {
                let mut found = vec![u32::MAX; src.len()];
                let found_p = found.as_mut_ptr() as usize;
                let src_ref = &src;
                crate::pool::parallel_for(src.len(), 256, |s, e| unsafe {
                    let dst = found_p as *mut u32;
                    for i in s..e {
                        let v = src_ref[i] as usize;
                        let mp = mirror_pt([geom.px[v], geom.py[v], geom.pz[v]]);
                        if let Some((mv, _)) = tree.nearest_filtered(mp, max_d2, |_| true) {
                            *dst.add(i) = mv;
                        }
                    }
                });
                for mv in found {
                    if mv != u32::MAX {
                        attrs.vert_select.set(mv as usize, true);
                    }
                }
            } else {
                for v in src {
                    let mp = mirror_pt([geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]]);
                    if let Some((mv, _)) = tree.nearest_filtered(mp, max_d2, |_| true) {
                        attrs.vert_select.set(mv as usize, true);
                    }
                }
            }
            attrs.vert_select.count_ones() as u32
        }
        SelectionDomain::Edge => {
            let src: Vec<u32> = attrs.edge_select.iter_ones().collect();
            if src.is_empty() {
                return 0;
            }
            let ec = topo.edge_v0.len();
            let mut items = Vec::with_capacity(ec);
            for e in 0..ec {
                if topo.edge_alive.get(e) {
                    let (a, b) = (topo.edge_v0[e] as usize, topo.edge_v1[e] as usize);
                    items.push((
                        [
                            0.5 * (geom.px[a] + geom.px[b]),
                            0.5 * (geom.py[a] + geom.py[b]),
                            0.5 * (geom.pz[a] + geom.pz[b]),
                        ],
                        e as u32,
                    ));
                }
            }
            let tree = VertexKdTree::from_points(items);
            if !extend { attrs.edge_select.clear_all(); }
            if src.len() >= 1024 {
                let mut found = vec![u32::MAX; src.len()];
                let found_p = found.as_mut_ptr() as usize;
                let src_ref = &src;
                crate::pool::parallel_for(src.len(), 256, |s, e| unsafe {
                    let dst = found_p as *mut u32;
                    for i in s..e {
                        let ei = src_ref[i] as usize;
                        let (a, b) = (topo.edge_v0[ei] as usize, topo.edge_v1[ei] as usize);
                        let mid = mirror_pt([
                            0.5 * (geom.px[a] + geom.px[b]),
                            0.5 * (geom.py[a] + geom.py[b]),
                            0.5 * (geom.pz[a] + geom.pz[b]),
                        ]);
                        if let Some((me, _)) = tree.nearest_filtered(mid, max_d2, |_| true) {
                            *dst.add(i) = me;
                        }
                    }
                });
                for me in found {
                    if me != u32::MAX {
                        attrs.edge_select.set(me as usize, true);
                    }
                }
            } else {
                for e in src {
                    let (a, b) = (topo.edge_v0[e as usize] as usize, topo.edge_v1[e as usize] as usize);
                    let mid = mirror_pt([
                        0.5 * (geom.px[a] + geom.px[b]),
                        0.5 * (geom.py[a] + geom.py[b]),
                        0.5 * (geom.pz[a] + geom.pz[b]),
                    ]);
                    if let Some((me, _)) = tree.nearest_filtered(mid, max_d2, |_| true) {
                        attrs.edge_select.set(me as usize, true);
                    }
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            let src: Vec<u32> = attrs.face_select.iter_ones().collect();
            if src.is_empty() {
                return 0;
            }
            let fc = topo.face_first_he.len();
            let mut items = Vec::with_capacity(fc);
            let mut centroids = vec![[0.0f32; 3]; fc];
            for f in 0..fc {
                if topo.face_alive.get(f) {
                    let c = face_centroid(geom, topo, f);
                    centroids[f] = c;
                    items.push((c, f as u32));
                }
            }
            let tree = VertexKdTree::from_points(items);
            if !extend { attrs.face_select.clear_all(); }
            if src.len() >= 1024 {
                let mut found = vec![u32::MAX; src.len()];
                let found_p = found.as_mut_ptr() as usize;
                let src_ref = &src;
                let centroids_ref = &centroids;
                crate::pool::parallel_for(src.len(), 256, |s, e| unsafe {
                    let dst = found_p as *mut u32;
                    for i in s..e {
                        let mc = mirror_pt(centroids_ref[src_ref[i] as usize]);
                        if let Some((mf, _)) = tree.nearest_filtered(mc, max_d2, |_| true) {
                            *dst.add(i) = mf;
                        }
                    }
                });
                for mf in found {
                    if mf != u32::MAX {
                        attrs.face_select.set(mf as usize, true);
                    }
                }
            } else {
                for f in src {
                    let mc = mirror_pt(centroids[f as usize]);
                    if let Some((mf, _)) = tree.nearest_filtered(mc, max_d2, |_| true) {
                        attrs.face_select.set(mf as usize, true);
                    }
                }
            }
            attrs.face_select.count_ones() as u32
        }
    }
}

// ============================================================================
// 4. Complete Select Similar (18 Criteria) & Select by Trait
// ============================================================================

/// Exact O(1) / O(log K) matcher replacing O(N * S) seed scans for scalar `CompareOp` queries.
enum ScalarMatcher {
    Empty,
    Greater { min_target: f32, tol: f32 },
    Less { max_target: f32, tol: f32 },
    Equal { sorted: Vec<f32>, tol: f32 },
}

impl ScalarMatcher {
    fn build(compare: CompareOp, tol: f32, values: impl IntoIterator<Item = f32>) -> Self {
        match compare {
            CompareOp::Greater => {
                let mut min_t = f32::INFINITY;
                let mut any = false;
                for v in values {
                    if !v.is_nan() {
                        if !any || v < min_t { min_t = v; }
                        any = true;
                    }
                }
                if any { Self::Greater { min_target: min_t, tol } } else { Self::Empty }
            }
            CompareOp::Less => {
                let mut max_t = f32::NEG_INFINITY;
                let mut any = false;
                for v in values {
                    if !v.is_nan() {
                        if !any || v > max_t { max_t = v; }
                        any = true;
                    }
                }
                if any { Self::Less { max_target: max_t, tol } } else { Self::Empty }
            }
            CompareOp::Equal => {
                let mut sorted: Vec<f32> = values.into_iter().filter(|v| !v.is_nan()).collect();
                if sorted.is_empty() {
                    return Self::Empty;
                }
                sorted.sort_unstable_by(f32::total_cmp);
                sorted.dedup();
                Self::Equal { sorted, tol }
            }
        }
    }

    #[inline]
    fn matches(&self, val: f32) -> bool {
        match self {
            Self::Empty => false,
            Self::Greater { min_target, tol } => val >= *min_target - *tol,
            Self::Less { max_target, tol } => val <= *max_target + *tol,
            Self::Equal { sorted, tol } => {
                let idx = sorted.partition_point(|&t| t < val);
                (idx < sorted.len() && (val - sorted[idx]).abs() <= *tol)
                    || (idx > 0 && (val - sorted[idx - 1]).abs() <= *tol)
            }
        }
    }
}

/// Exact O(log K) matcher for unit normal / direction dot-product similarity across large seed sets.
struct DirMatcher {
    unit: Vec<[f32; 3]>,
    fallback: Vec<[f32; 3]>,
    tree: Option<VertexKdTree>,
    abs_dot: bool,
}

impl DirMatcher {
    fn build(values: impl IntoIterator<Item = [f32; 3]>, abs_dot: bool) -> Self {
        let mut seen: DetHashSet<[u32; 3]> = DetHashSet::default();
        let mut unique: Vec<[f32; 3]> = Vec::new();
        for v in values {
            if seen.insert([v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]) {
                unique.push(v);
            }
        }
        if unique.len() <= 32 {
            return Self { unit: Vec::new(), fallback: unique, tree: None, abs_dot };
        }
        let mut unit = Vec::with_capacity(unique.len());
        let mut fallback = Vec::new();
        for v in unique {
            let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if (l2 - 1.0).abs() <= 1e-4 {
                unit.push(v);
            } else {
                fallback.push(v);
            }
        }
        if unit.len() <= 32 {
            fallback.extend(unit);
            return Self { unit: Vec::new(), fallback, tree: None, abs_dot };
        }
        let mut pts = Vec::with_capacity(unit.len() * if abs_dot { 2 } else { 1 });
        for (i, &v) in unit.iter().enumerate() {
            pts.push((v, i as u32));
            if abs_dot {
                pts.push(([-v[0], -v[1], -v[2]], i as u32));
            }
        }
        let tree = VertexKdTree::from_points(pts);
        Self { unit, fallback, tree: Some(tree), abs_dot }
    }

    #[inline]
    fn matches(&self, v: [f32; 3], dot_lim: f32) -> bool {
        let abs_dot = self.abs_dot;
        let check = |s: [f32; 3]| -> bool {
            let d = v[0] * s[0] + v[1] * s[1] + v[2] * s[2];
            if abs_dot { d.abs() >= dot_lim } else { d >= dot_lim }
        };
        if self.fallback.iter().any(|&s| check(s)) {
            return true;
        }
        let Some(tree) = &self.tree else {
            return false;
        };
        let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (l2 - 1.0).abs() <= 1e-4 {
            let max_d2 = (2.0 * (1.0 - dot_lim) + 1e-3).max(1e-3);
            tree.any_within(v, max_d2, |idx| check(self.unit[idx as usize]))
        } else {
            self.unit.iter().any(|&s| check(s))
        }
    }
}

/// Exact O(log K) matcher for coplanar face selection across large seed sets.
struct PlaneMatcher {
    unit: Vec<([f32; 3], [f32; 3])>,
    fallback: Vec<([f32; 3], [f32; 3])>,
    tree: Option<VertexKdTree>,
}

impl PlaneMatcher {
    fn build(values: impl IntoIterator<Item = ([f32; 3], [f32; 3])>) -> Self {
        let mut seen: DetHashSet<[u32; 4]> = DetHashSet::default();
        let mut unique: Vec<([f32; 3], [f32; 3])> = Vec::new();
        for (sn, sc) in values {
            let d = sc[0] * sn[0] + sc[1] * sn[1] + sc[2] * sn[2];
            if seen.insert([sn[0].to_bits(), sn[1].to_bits(), sn[2].to_bits(), d.to_bits()]) {
                unique.push((sn, sc));
            }
        }
        if unique.len() <= 32 {
            return Self { unit: Vec::new(), fallback: unique, tree: None };
        }
        let mut unit = Vec::with_capacity(unique.len());
        let mut fallback = Vec::new();
        for p in unique {
            let sn = p.0;
            let l2 = sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2];
            if (l2 - 1.0).abs() <= 1e-4 {
                unit.push(p);
            } else {
                fallback.push(p);
            }
        }
        if unit.len() <= 32 {
            fallback.extend(unit);
            return Self { unit: Vec::new(), fallback, tree: None };
        }
        let pts: Vec<([f32; 3], u32)> = unit.iter().enumerate().map(|(i, &(sn, _))| (sn, i as u32)).collect();
        let tree = VertexKdTree::from_points(pts);
        Self { unit, fallback, tree: Some(tree) }
    }

    #[inline]
    fn matches(&self, n: [f32; 3], c: [f32; 3], dot_lim: f32, tol: f32) -> bool {
        let check = |(sn, sc): ([f32; 3], [f32; 3])| -> bool {
            let nd = n[0] * sn[0] + n[1] * sn[1] + n[2] * sn[2];
            let pd = ((c[0] - sc[0]) * sn[0] + (c[1] - sc[1]) * sn[1] + (c[2] - sc[2]) * sn[2]).abs();
            nd >= dot_lim && pd <= tol
        };
        if self.fallback.iter().any(|&p| check(p)) {
            return true;
        }
        let Some(tree) = &self.tree else {
            return false;
        };
        let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if (l2 - 1.0).abs() <= 1e-4 {
            let max_d2 = (2.0 * (1.0 - dot_lim) + 1e-3).max(1e-3);
            tree.any_within(n, max_d2, |idx| check(self.unit[idx as usize]))
        } else {
            self.unit.iter().any(|&p| check(p))
        }
    }
}

/// **Complete Blender 5.3+ Select Similar (`Shift+G`)** across Vertex, Edge, and Face domains!
#[allow(clippy::too_many_arguments)]
pub fn select_similar(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    domain: SelectionDomain,
    kind: SelectSimilarKind,
    compare: CompareOp,
    threshold: f32,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let tol = threshold.max(1e-5);

    match domain {
        SelectionDomain::Vertex => {
            let seeds: Vec<u32> = attrs.vert_select.iter_ones().collect();
            if seeds.is_empty() { return 0; }
            let dot_lim = (1.0 - tol).clamp(-1.0, 1.0);
            let mut added = 0u32;
            match kind {
                SelectSimilarKind::VertNormal => {
                    let matcher = DirMatcher::build(
                        seeds.iter().map(|&sv| {
                            let su = sv as usize;
                            [geom.nx[su], geom.ny[su], geom.nz[su]]
                        }),
                        false,
                    );
                    for v in 0..topo.vert_count {
                        if !topo.vert_alive.get(v) || attrs.vert_select.get(v) { continue; }
                        if matcher.matches([geom.nx[v], geom.ny[v], geom.nz[v]], dot_lim) {
                            attrs.vert_select.set(v, true);
                            added += 1;
                        }
                    }
                }
                SelectSimilarKind::VertValence => {
                    let csr = VertEdgeCsr::build(topo);
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&sv| csr.edges_of(sv).len() as f32));
                    for v in 0..topo.vert_count {
                        if !topo.vert_alive.get(v) || attrs.vert_select.get(v) { continue; }
                        if matcher.matches(csr.edges_of(v as u32).len() as f32) {
                            attrs.vert_select.set(v, true);
                            added += 1;
                        }
                    }
                }
                SelectSimilarKind::VertAdjacentFaces => {
                    let mut cnt = vec![0u32; topo.vert_count];
                    for f in 0..topo.face_first_he.len() {
                        if !topo.face_alive.get(f) { continue; }
                        for_each_face_he(topo, f, |he| {
                            let v = topo.he_origin[he as usize] as usize;
                            if v < cnt.len() { cnt[v] += 1; }
                        });
                    }
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&sv| cnt[sv as usize] as f32));
                    for v in 0..topo.vert_count {
                        if !topo.vert_alive.get(v) || attrs.vert_select.get(v) { continue; }
                        if matcher.matches(cnt[v] as f32) {
                            attrs.vert_select.set(v, true);
                            added += 1;
                        }
                    }
                }
                SelectSimilarKind::VertVertexGroup => {
                    let key = (AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string());
                    if let Some(AttrColumn::U16x4(si)) = attrs.columns.get(&key) {
                        let groups: DetHashSet<u16> = seeds.iter().map(|&sv| si[sv as usize][0]).collect();
                        for v in 0..topo.vert_count {
                            if !topo.vert_alive.get(v) || attrs.vert_select.get(v) { continue; }
                            if groups.contains(&si[v][0]) {
                                attrs.vert_select.set(v, true);
                                added += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
            added + seeds.len() as u32
        }
        SelectionDomain::Edge => {
            let seeds: Vec<u32> = attrs.edge_select.iter_ones().collect();
            if seeds.is_empty() { return 0; }
            let ec = topo.edge_v0.len();
            let dir_lim = (1.0 - tol).clamp(0.0, 1.0);
            match kind {
                SelectSimilarKind::EdgeLength => {
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&se| edge_len(geom, topo, se as usize)));
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        if matcher.matches(edge_len(geom, topo, e)) { attrs.edge_select.set(e, true); }
                    }
                }
                SelectSimilarKind::EdgeDirection => {
                    let matcher = DirMatcher::build(seeds.iter().map(|&se| edge_dir_len(geom, topo, se as usize).0), true);
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        if matcher.matches(edge_dir_len(geom, topo, e).0, dir_lim) {
                            attrs.edge_select.set(e, true);
                        }
                    }
                }
                SelectSimilarKind::EdgeFaceCount => {
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&se| edge_face_count(topo, se as usize) as f32));
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        if matcher.matches(edge_face_count(topo, e) as f32) { attrs.edge_select.set(e, true); }
                    }
                }
                SelectSimilarKind::EdgeDihedralAngle => {
                    let face_normals = precompute_face_normals(geom, topo);
                    let matcher = ScalarMatcher::build(
                        compare,
                        tol,
                        seeds.iter().map(|&se| edge_dihedral_from_normals(topo, &face_normals, se as usize)),
                    );
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        if matcher.matches(edge_dihedral_from_normals(topo, &face_normals, e)) {
                            attrs.edge_select.set(e, true);
                        }
                    }
                }
                SelectSimilarKind::EdgeCrease => {
                    let key = (AttrDomain::Edge, semantic::EDGE_CREASE.to_string());
                    let crease = match attrs.columns.get(&key) {
                        Some(AttrColumn::F32(v)) => Some(v.as_slice()),
                        _ => None,
                    };
                    let matcher = ScalarMatcher::build(
                        compare,
                        tol,
                        seeds.iter().map(|&se| crease.and_then(|c| c.get(se as usize).copied()).unwrap_or(0.0)),
                    );
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        let v = crease.and_then(|c| c.get(e).copied()).unwrap_or(0.0);
                        if matcher.matches(v) { attrs.edge_select.set(e, true); }
                    }
                }
                SelectSimilarKind::EdgeBevelWeight => {
                    let key = (AttrDomain::Edge, semantic::BEVEL_WEIGHT.to_string());
                    let bevel = match attrs.columns.get(&key) {
                        Some(AttrColumn::F32(v)) => Some(v.as_slice()),
                        _ => None,
                    };
                    let matcher = ScalarMatcher::build(
                        compare,
                        tol,
                        seeds.iter().map(|&se| bevel.and_then(|c| c.get(se as usize).copied()).unwrap_or(0.0)),
                    );
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        let v = bevel.and_then(|c| c.get(e).copied()).unwrap_or(0.0);
                        if matcher.matches(v) { attrs.edge_select.set(e, true); }
                    }
                }
                SelectSimilarKind::EdgeSeam => {
                    let mut want_t = false;
                    let mut want_f = false;
                    for &se in &seeds {
                        let s = (se as usize) < attrs.edge_seam.len() && attrs.edge_seam.get(se as usize);
                        want_t |= s;
                        want_f |= !s;
                    }
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        let s = e < attrs.edge_seam.len() && attrs.edge_seam.get(e);
                        if (s && want_t) || (!s && want_f) { attrs.edge_select.set(e, true); }
                    }
                }
                SelectSimilarKind::EdgeSharp => {
                    let mut want_t = false;
                    let mut want_f = false;
                    for &se in &seeds {
                        let s = (se as usize) < attrs.edge_sharp.len() && attrs.edge_sharp.get(se as usize);
                        want_t |= s;
                        want_f |= !s;
                    }
                    for e in 0..ec {
                        if !topo.edge_alive.get(e) || attrs.edge_select.get(e) { continue; }
                        let s = e < attrs.edge_sharp.len() && attrs.edge_sharp.get(e);
                        if (s && want_t) || (!s && want_f) { attrs.edge_select.set(e, true); }
                    }
                }
                _ => {}
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectionDomain::Face => {
            let seeds: Vec<u32> = attrs.face_select.iter_ones().collect();
            if seeds.is_empty() { return 0; }
            let fc = topo.face_first_he.len();
            let dot_lim = (1.0 - tol).clamp(-1.0, 1.0);
            match kind {
                SelectSimilarKind::FacePolygonSides => {
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&sf| topo.face_vert_count[sf as usize] as f32));
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        if matcher.matches(topo.face_vert_count[f] as f32) { attrs.face_select.set(f, true); }
                    }
                }
                SelectSimilarKind::FaceMaterial => {
                    let key = (AttrDomain::Face, semantic::MATERIAL_SLOT.to_string());
                    let mat_col = match attrs.columns.get(&key) { Some(AttrColumn::U32(v)) => Some(v.as_slice()), _ => None };
                    let targets: DetHashSet<u32> = seeds.iter().map(|&sf| mat_col.and_then(|v| v.get(sf as usize).copied()).unwrap_or(0)).collect();
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        let m = mat_col.and_then(|v| v.get(f).copied()).unwrap_or(0);
                        if targets.contains(&m) { attrs.face_select.set(f, true); }
                    }
                }
                SelectSimilarKind::FaceSet => {
                    let key = (AttrDomain::Face, semantic::FACE_SET.to_string());
                    let fs_col = match attrs.columns.get(&key) {
                        Some(AttrColumn::I32(v)) => Some(v.as_slice()),
                        _ => None,
                    };
                    let targets: DetHashSet<i32> = seeds.iter().map(|&sf| fs_col.and_then(|v| v.get(sf as usize).copied()).unwrap_or(0)).collect();
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        let fs = fs_col.and_then(|v| v.get(f).copied()).unwrap_or(0);
                        if targets.contains(&fs) { attrs.face_select.set(f, true); }
                    }
                }
                SelectSimilarKind::FaceNormal => {
                    let matcher = DirMatcher::build(seeds.iter().map(|&sf| face_normal_only(geom, topo, sf as usize)), false);
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        if matcher.matches(face_normal_only(geom, topo, f), dot_lim) {
                            attrs.face_select.set(f, true);
                        }
                    }
                }
                SelectSimilarKind::FaceArea => {
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&sf| face_area_only(geom, topo, sf as usize)));
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        if matcher.matches(face_area_only(geom, topo, f)) { attrs.face_select.set(f, true); }
                    }
                }
                SelectSimilarKind::FacePerimeter => {
                    let matcher = ScalarMatcher::build(compare, tol, seeds.iter().map(|&sf| face_perimeter_only(geom, topo, sf as usize)));
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        if matcher.matches(face_perimeter_only(geom, topo, f)) { attrs.face_select.set(f, true); }
                    }
                }
                SelectSimilarKind::FaceCoplanar => {
                    let matcher = PlaneMatcher::build(seeds.iter().map(|&sf| {
                        let (n, c, _) = face_normal_centroid_area(geom, topo, sf as usize);
                        (n, c)
                    }));
                    for f in 0..fc {
                        if !topo.face_alive.get(f) || attrs.face_select.get(f) { continue; }
                        let (n, c, _) = face_normal_centroid_area(geom, topo, f);
                        if matcher.matches(n, c, dot_lim, tol) {
                            attrs.face_select.set(f, true);
                        }
                    }
                }
                _ => {}
            }
            attrs.face_select.count_ones() as u32
        }
    }
}

/// **Select All by Trait**: Non-Manifold, Boundary Rim, Loose Geometry, Interior Faces, Poles (valence >= param),
/// Sharp Edges (dihedral >= param), Seam Edges, N-Gons/Tris/Quads, or Ungrouped Vertices!
pub fn select_by_trait(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &mut AttributeStore,
    kind: SelectTraitKind,
    param: f32,
) -> u32 {
    ensure_select_bitsets(topo, attrs);
    let vc = topo.vert_count;
    let ec = topo.edge_v0.len();
    let fc = topo.face_first_he.len();
    match kind {
        SelectTraitKind::NonManifold => {
            attrs.edge_select.clear_all();
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if edge_face_count_capped(topo, e, 3) != 2 {
                    attrs.edge_select.set(e, true);
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectTraitKind::BoundaryRim => {
            attrs.edge_select.clear_all();
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if edge_face_count_capped(topo, e, 2) == 1 {
                    attrs.edge_select.set(e, true);
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectTraitKind::Loose => {
            attrs.vert_select.clear_all();
            for v_u32 in topo.vert_alive.iter_ones() {
                let v = v_u32 as usize;
                if v >= vc { break; }
                if topo.vert_he[v] == NONE {
                    attrs.vert_select.set(v, true);
                }
            }
            attrs.vert_select.count_ones() as u32
        }
        SelectTraitKind::InteriorFaces => {
            attrs.face_select.clear_all();
            for f_u32 in topo.face_alive.iter_ones() {
                let f = f_u32 as usize;
                if f >= fc { break; }
                let start = topo.face_first_he[f];
                if start == NONE { continue; }
                let mut all_ge3 = true;
                let mut cur = start;
                let mut guard = 0u32;
                loop {
                    if edge_face_count_capped(topo, topo.he_edge[cur as usize] as usize, 3) < 3 {
                        all_ge3 = false;
                        break;
                    }
                    cur = topo.he_next[cur as usize];
                    guard += 1;
                    if cur == start || cur == NONE || guard > 256 { break; }
                }
                if all_ge3 {
                    attrs.face_select.set(f, true);
                }
            }
            attrs.face_select.count_ones() as u32
        }
        SelectTraitKind::Poles => {
            let min_val = (param.round() as usize).max(3);
            let csr = VertEdgeCsr::build(topo);
            attrs.vert_select.clear_all();
            for v_u32 in topo.vert_alive.iter_ones() {
                let v = v_u32 as usize;
                if v >= vc { break; }
                let deg = csr.edges_of(v_u32).len();
                if deg != 4 && deg >= min_val {
                    attrs.vert_select.set(v, true);
                }
            }
            attrs.vert_select.count_ones() as u32
        }
        SelectTraitKind::SharpEdges => {
            let ang = if param > 0.0 { param } else { 30.0f32.to_radians() };
            let cos_lim = ang.cos();
            let face_normals = precompute_face_normals(geom, topo);
            attrs.edge_select.clear_all();
            for e_u32 in topo.edge_alive.iter_ones() {
                let e = e_u32 as usize;
                if e >= ec { break; }
                if let Some((f0, f1)) = edge_exact_two_faces(topo, e) {
                    let n0 = face_normals[f0];
                    let n1 = face_normals[f1];
                    let dot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0);
                    if dot <= cos_lim {
                        attrs.edge_select.set(e, true);
                    }
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectTraitKind::SeamEdges => {
            attrs.edge_select.clear_all();
            for e in attrs.edge_seam.iter_ones() {
                if (e as usize) < ec && topo.edge_alive.get(e as usize) {
                    attrs.edge_select.set(e as usize, true);
                }
            }
            attrs.edge_select.count_ones() as u32
        }
        SelectTraitKind::Ngons | SelectTraitKind::Tris | SelectTraitKind::Quads => {
            attrs.face_select.clear_all();
            for f_u32 in topo.face_alive.iter_ones() {
                let f = f_u32 as usize;
                if f >= fc { break; }
                let n = topo.face_vert_count[f];
                let hit = match kind {
                    SelectTraitKind::Tris => n == 3,
                    SelectTraitKind::Quads => n == 4,
                    SelectTraitKind::Ngons => n >= 5,
                    _ => false,
                };
                if hit { attrs.face_select.set(f, true); }
            }
            attrs.face_select.count_ones() as u32
        }
        SelectTraitKind::UngroupedVerts => {
            attrs.vert_select.clear_all();
            let key = (AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string());
            let weights = match attrs.columns.get(&key) {
                Some(AttrColumn::Vec4(w)) => Some(w.as_slice()),
                _ => None,
            };
            for v_u32 in topo.vert_alive.iter_ones() {
                let v = v_u32 as usize;
                if v >= vc { break; }
                let sum: f32 = weights.and_then(|w| w.get(v)).map(|w| w.iter().sum()).unwrap_or(0.0);
                if sum <= 1e-6 {
                    attrs.vert_select.set(v, true);
                }
            }
            attrs.vert_select.count_ones() as u32
        }
    }
}

#[cfg(test)]
mod mirror_tests {
    use super::*;
    use crate::primitives;

    #[test]
    fn select_mirror_matches_across_rounding_cell_boundary() {
        let mut cube = primitives::make_cube(2.0);
        cube.ensure_topology();
        // Shift a symmetric pair by 1e-4 so the mirror straddles a 0.0005 rounding boundary.
        let left = (0..cube.geom.vertex_count())
            .find(|&v| cube.geom.px[v] < -0.5 && cube.geom.py[v] > 0.5 && cube.geom.pz[v] > 0.5)
            .unwrap();
        let right = (0..cube.geom.vertex_count())
            .find(|&v| cube.geom.px[v] > 0.5 && cube.geom.py[v] > 0.5 && cube.geom.pz[v] > 0.5)
            .unwrap();
        cube.geom.px[left] = -1.00049;
        cube.geom.px[right] = 1.00051;

        cube.select_all(SelectionDomain::Vertex, false);
        cube.attrs.vert_select.set(left, true);
        let n = cube.select_mirror(SelectionDomain::Vertex, 0, false);
        assert_eq!(n, 1);
        assert!(cube.attrs.vert_select.get(right), "KD-tree select_mirror must not miss across cell boundary");
        assert!(!cube.attrs.vert_select.get(left));
    }

    #[test]
    fn select_similar_kdtree_and_scalar_matchers_match_exact_bruteforce() {
        let mut sphere = primitives::make_uv_sphere(1.0, 24, 12);
        sphere.ensure_topology();
        let topo = sphere.topo.as_ref().unwrap();
        let fc = topo.face_first_he.len();

        // Pick > 40 seed faces so DirMatcher / PlaneMatcher exercise the KD-tree path.
        let seed_faces: Vec<usize> = (0..fc).step_by(5).take(50).collect();
        let tol = 0.08f32;
        let dot_lim = (1.0 - tol).clamp(-1.0, 1.0);

        // 1. FaceNormal KD-tree vs brute force
        sphere.select_all(SelectionDomain::Face, false);
        for &f in &seed_faces {
            sphere.attrs.face_select.set(f, true);
        }
        let seed_norms: Vec<[f32; 3]> = seed_faces.iter().map(|&f| face_normal_centroid_area(&sphere.geom, sphere.topo.as_ref().unwrap(), f).0).collect();
        let expected_normal: Vec<bool> = (0..fc)
            .map(|f| {
                let topo = sphere.topo.as_ref().unwrap();
                if !topo.face_alive.get(f) { return false; }
                if sphere.attrs.face_select.get(f) { return true; }
                let n = face_normal_centroid_area(&sphere.geom, topo, f).0;
                seed_norms.iter().any(|&sn| n[0] * sn[0] + n[1] * sn[1] + n[2] * sn[2] >= dot_lim)
            })
            .collect();
        select_similar(&sphere.geom, sphere.topo.as_ref().unwrap(), &mut sphere.attrs, SelectionDomain::Face, SelectSimilarKind::FaceNormal, CompareOp::Equal, tol);
        for (f, &exp) in expected_normal.iter().enumerate() {
            assert_eq!(sphere.attrs.face_select.get(f), exp, "FaceNormal mismatch at face {f}");
        }

        // 2. FaceCoplanar KD-tree vs brute force
        sphere.select_all(SelectionDomain::Face, false);
        for &f in &seed_faces {
            sphere.attrs.face_select.set(f, true);
        }
        let seed_planes: Vec<([f32; 3], [f32; 3])> = seed_faces
            .iter()
            .map(|&f| {
                let (n, c, _) = face_normal_centroid_area(&sphere.geom, sphere.topo.as_ref().unwrap(), f);
                (n, c)
            })
            .collect();
        let expected_coplanar: Vec<bool> = (0..fc)
            .map(|f| {
                let topo = sphere.topo.as_ref().unwrap();
                if !topo.face_alive.get(f) { return false; }
                if sphere.attrs.face_select.get(f) { return true; }
                let (n, c, _) = face_normal_centroid_area(&sphere.geom, topo, f);
                seed_planes.iter().any(|&(sn, sc)| {
                    let nd = n[0] * sn[0] + n[1] * sn[1] + n[2] * sn[2];
                    let pd = ((c[0] - sc[0]) * sn[0] + (c[1] - sc[1]) * sn[1] + (c[2] - sc[2]) * sn[2]).abs();
                    nd >= dot_lim && pd <= tol
                })
            })
            .collect();
        select_similar(&sphere.geom, sphere.topo.as_ref().unwrap(), &mut sphere.attrs, SelectionDomain::Face, SelectSimilarKind::FaceCoplanar, CompareOp::Equal, tol);
        for (f, &exp) in expected_coplanar.iter().enumerate() {
            assert_eq!(sphere.attrs.face_select.get(f), exp, "FaceCoplanar mismatch at face {f}");
        }

        // 3. EdgeDirection abs-dot KD-tree vs brute force
        let ec = sphere.topo.as_ref().unwrap().edge_v0.len();
        let seed_edges: Vec<usize> = (0..ec).step_by(7).take(60).collect();
        sphere.select_all(SelectionDomain::Edge, false);
        for &e in &seed_edges {
            sphere.attrs.edge_select.set(e, true);
        }
        let seed_dirs: Vec<[f32; 3]> = seed_edges.iter().map(|&e| edge_dir_len(&sphere.geom, sphere.topo.as_ref().unwrap(), e).0).collect();
        let expected_dir: Vec<bool> = (0..ec)
            .map(|e| {
                let topo = sphere.topo.as_ref().unwrap();
                if !topo.edge_alive.get(e) { return false; }
                if sphere.attrs.edge_select.get(e) { return true; }
                let d = edge_dir_len(&sphere.geom, topo, e).0;
                seed_dirs.iter().any(|&sd| (d[0] * sd[0] + d[1] * sd[1] + d[2] * sd[2]).abs() >= dot_lim)
            })
            .collect();
        select_similar(&sphere.geom, sphere.topo.as_ref().unwrap(), &mut sphere.attrs, SelectionDomain::Edge, SelectSimilarKind::EdgeDirection, CompareOp::Equal, tol);
        for (e, &exp) in expected_dir.iter().enumerate() {
            assert_eq!(sphere.attrs.edge_select.get(e), exp, "EdgeDirection mismatch at edge {e}");
        }

        // 4. ScalarMatcher (Equal, Greater, Less) vs CompareOp::matches
        for cmp in [CompareOp::Equal, CompareOp::Greater, CompareOp::Less] {
            let targets = [0.1f32, 0.25, 0.25, 0.72, 1.3];
            let matcher = ScalarMatcher::build(cmp, 0.05, targets);
            for i in -20..160 {
                let v = i as f32 * 0.01;
                let exp = targets.iter().any(|&t| cmp.matches(v, t, 0.05));
                assert_eq!(matcher.matches(v), exp, "ScalarMatcher({cmp:?}) mismatch at {v}");
            }
        }
    }

    #[test]
    fn bounded_face_fill_region_and_precomputed_dihedral_match_exact_reference() {
        let mut grid = primitives::make_grid(4.0, 4.0, 12, 12);
        grid.ensure_topology();
        let topo = grid.topo.as_ref().unwrap();
        let fc = topo.face_first_he.len();
        let start = 15u32;
        let end = 68u32;

        // Reference full double-Dijkstra over all faces.
        let full_dijkstra = |src: u32| -> Vec<f32> {
            let centroids: Vec<[f32; 3]> = (0..fc)
                .map(|f| if topo.face_alive.get(f) { face_centroid(&grid.geom, topo, f) } else { [0.0; 3] })
                .collect();
            let mut dist = vec![f32::INFINITY; fc];
            let mut heap = BinaryHeap::new();
            dist[src as usize] = 0.0;
            heap.push(HeapItem { cost: 0.0, node: src });
            while let Some(HeapItem { cost, node }) = heap.pop() {
                if cost > dist[node as usize] { continue; }
                let c0 = centroids[node as usize];
                for_each_face_he(topo, node as usize, |he| {
                    let e = topo.he_edge[he as usize] as usize;
                    for_each_edge_face(topo, e, |nf| {
                        if nf == node { return; }
                        let c1 = centroids[nf as usize];
                        let step = ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt().max(1e-5);
                        let nd = cost + step;
                        if nd < dist[nf as usize] {
                            dist[nf as usize] = nd;
                            heap.push(HeapItem { cost: nd, node: nf });
                        }
                    });
                });
            }
            dist
        };
        let d0 = full_dijkstra(start);
        let d1 = full_dijkstra(end);
        let lim = d0[end as usize] * 1.05 + 1e-4;
        let expected_fill: Vec<u32> = (0..fc)
            .filter(|&f| topo.face_alive.get(f) && d0[f] + d1[f] <= lim)
            .map(|f| f as u32)
            .collect();

        grid.select_all(SelectionDomain::Face, false);
        let got_fill = select_shortest_path_face(&grid.geom, grid.topo.as_ref().unwrap(), &mut grid.attrs, start, end, true);
        assert_eq!(got_fill, expected_fill, "bounded corridor fill_region must match full double-Dijkstra bit-for-bit");

        // Precomputed face-normal SharpEdges on a cube must select all 12 90-degree edges.
        let mut cube = primitives::make_cube(2.0);
        cube.ensure_topology();
        let sharp_count = select_by_trait(&cube.geom, cube.topo.as_ref().unwrap(), &mut cube.attrs, SelectTraitKind::SharpEdges, 45.0f32.to_radians());
        assert_eq!(sharp_count, 12);
    }
}
