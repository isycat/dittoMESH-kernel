//! Places UV seams, along the edges of the mesh's own faces and never across a quad.
//!
//! 1. Creases sharper than a given angle become seams, without specks and loose ends. Seams that are
//!    already marked are kept.
//! 2. Each piece is unwrapped for trial. Where that stretches it too much, it is cut in two (`uv_charts.rs`).
//! 3. A piece that is no disk is opened: a tube along its side, a torus along its two loops, a closed shell
//!    from its tips through where it is hidden.
//! 4. Neighbours that unwrap well as one piece are joined, and the seams that are left are drawn straight.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::f32::consts::{PI, TAU};

use crate::attr::AttributeStore;
use crate::bitset::BitSet;
use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::geometry::GeometryStore;
use crate::pool::{map_parts, parallel_for};
use crate::topology::{HalfEdgeMesh, NONE};
use crate::uv_charts::{Charts, straighten};

const SHARP_KEEP_HARD_RAD: f32 = 75.0 * PI / 180.0;
const CONE_TIP_GAUSS_K: f32 = 0.45;
const CONE_TIP_PATCH_K: f32 = 0.95;
const PRUNE_CONE_KEEP_K: f32 = 0.35;
const SADDLE_NECK_PATCH_K: f32 = -0.25;
const MAX_TOPO_PASSES: usize = 16;
const MAX_CONE_BRANCHES: usize = 6;
const MAX_NOISY_SHARD_FACES: usize = 6;
const MAX_NOISY_SHARD_AREA_FRAC: f32 = 0.015;
const MIN_MESH_FACES_FOR_SHARD_FILTER: usize = 32;
const HARD_EDGE_PRESERVE_RAD: f32 = 80.0 * PI / 180.0;

pub(crate) struct MeshSeamData {
    pub(crate) face_ids: Vec<u32>,
    face_offsets: Vec<u32>,
    face_verts: Vec<u32>,
    face_edges: Vec<u32>,
    pub(crate) face_normal: Vec<[f32; 3]>,
    pub(crate) face_area: Vec<f32>,
    pub(crate) face_centroid: Vec<[f32; 3]>,
    pub(crate) edge_v0: Vec<u32>,
    pub(crate) edge_v1: Vec<u32>,
    pub(crate) edge_alive: Vec<bool>,
    pub(crate) edge_faces: Vec<[u32; 2]>,
    pub(crate) edge_face_cnt: Vec<u8>,
    pub(crate) edge_dihedral: Vec<f32>,
    edge_concave: Vec<bool>,
    edge_seam_cost: Vec<f32>,
    /// What the border between two pieces costs along an edge: its length, less along creases and valleys.
    pub(crate) edge_border_cost: Vec<f32>,
    pub(crate) edge_length: Vec<f32>,
    pub(crate) is_bnd_vert: Vec<bool>,
    vert_gauss_k: Vec<f32>,
    vert_patch_k: Vec<f32>,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

impl MeshSeamData {
    #[inline]
    pub(crate) fn face_count(&self) -> usize {
        self.face_normal.len()
    }
    #[inline]
    fn face_verts_slice(&self, lf: usize) -> &[u32] {
        let s = self.face_offsets[lf] as usize;
        let e = self.face_offsets[lf + 1] as usize;
        &self.face_verts[s..e]
    }
    #[inline]
    pub(crate) fn face_edges_slice(&self, lf: usize) -> &[u32] {
        let s = self.face_offsets[lf] as usize;
        let e = self.face_offsets[lf + 1] as usize;
        &self.face_edges[s..e]
    }
}

pub(crate) struct SeamScratch {
    pub(crate) face_to_local: Vec<u32>,
    pub(crate) face_stamp: Vec<u32>,
    edge_stamp: Vec<u32>,
    vert_to_local: Vec<u32>,
    stamp: u32,
}

impl SeamScratch {
    pub(crate) fn new(nf: usize, ne: usize, nv: usize) -> Self {
        Self {
            face_to_local: vec![0; nf],
            face_stamp: vec![0; nf],
            edge_stamp: vec![0; ne],
            vert_to_local: vec![u32::MAX; nv],
            stamp: 0,
        }
    }
    #[inline]
    pub(crate) fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.face_stamp.fill(0);
            self.edge_stamp.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Dense local-vertex-indexed CSR adjacency graph for zero-HashMap Dijkstra on a chart.
struct LocalGraph {
    local_to_global: Vec<u32>,
    row_ptr: Vec<u32>,
    /// `(local_neighbor, global_edge_id, edge_seam_cost)`
    adj: Vec<(u32, u32, f32)>,
}

impl LocalGraph {
    fn build(data: &MeshSeamData, edges: &[u32], vert_to_local: &mut [u32]) -> Self {
        let mut local_to_global: Vec<u32> = Vec::with_capacity(edges.len());
        let mut deg: Vec<u32> = Vec::with_capacity(edges.len());
        for &e in edges {
            let eu = e as usize;
            let a = data.edge_v0[eu];
            let b = data.edge_v1[eu];
            let la = if vert_to_local[a as usize] == u32::MAX {
                let id = local_to_global.len() as u32;
                vert_to_local[a as usize] = id;
                local_to_global.push(a);
                deg.push(0);
                id
            } else {
                vert_to_local[a as usize]
            };
            let lb = if vert_to_local[b as usize] == u32::MAX {
                let id = local_to_global.len() as u32;
                vert_to_local[b as usize] = id;
                local_to_global.push(b);
                deg.push(0);
                id
            } else {
                vert_to_local[b as usize]
            };
            deg[la as usize] += 1;
            deg[lb as usize] += 1;
        }
        let nv = local_to_global.len();
        let mut row_ptr = vec![0u32; nv + 1];
        for i in 0..nv {
            row_ptr[i + 1] = row_ptr[i] + deg[i];
        }
        let mut adj = vec![(0u32, 0u32, 0.0f32); row_ptr[nv] as usize];
        let mut cursor = row_ptr[..nv].to_vec();
        for &e in edges {
            let eu = e as usize;
            let la = vert_to_local[data.edge_v0[eu] as usize];
            let lb = vert_to_local[data.edge_v1[eu] as usize];
            let w = data.edge_seam_cost[eu];
            let pa = cursor[la as usize] as usize;
            cursor[la as usize] += 1;
            adj[pa] = (lb, e, w);
            let pb = cursor[lb as usize] as usize;
            cursor[lb as usize] += 1;
            adj[pb] = (la, e, w);
        }
        Self {
            local_to_global,
            row_ptr,
            adj,
        }
    }

    #[inline]
    fn clear_map(&self, vert_to_local: &mut [u32]) {
        for &gv in &self.local_to_global {
            vert_to_local[gv as usize] = u32::MAX;
        }
    }

    #[inline]
    fn neighbors(&self, lv: usize) -> &[(u32, u32, f32)] {
        &self.adj[self.row_ptr[lv] as usize..self.row_ptr[lv + 1] as usize]
    }
}

struct ChartTopo {
    faces: Vec<usize>,
    interior_edges: Vec<u32>,
    cut_edges: Vec<u32>,
    bnd_vert_loop: DetHashMap<u32, usize>,
    chi_cut: isize,
    b_loops: usize,
}

impl ChartTopo {
    #[inline]
    fn is_disk(&self) -> bool {
        self.chi_cut == 1 && self.b_loops == 1
    }
}

#[derive(Copy, Clone)]
struct DijkNode {
    dist: f32,
    v: u32,
}
impl PartialEq for DijkNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.v == other.v
    }
}
impl Eq for DijkNode {}
impl Ord for DijkNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.total_cmp(&self.dist)
    }
}
impl PartialOrd for DijkNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct UnionFind {
    parent: Vec<usize>,
}
impl UnionFind {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect() }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        self.parent[ra] = rb;
        true
    }
}

/// Marks the seams along which a mesh unwraps well, in place of the ones it has. Gives back how many edges
/// that are.
pub fn uv_auto_seams(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_deg: f32) -> u32 {
    attrs.edge_seam = place_seams(geom, topo, &BitSet::new(0), angle_deg, Pieces::Unwrapped);
    attrs.edge_seam.count_ones() as u32
}

/// What the pieces between the seams are for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pieces {
    /// Few pieces, each of which can be laid flat with little stretch.
    Unwrapped,
    /// Pieces that each face one of the six main ways, so that they can be projected.
    Projected,
}

/// Finds the seams along which a mesh unwraps well. The `marked` ones are kept as they are.
pub(crate) fn place_seams(geom: &GeometryStore, topo: &HalfEdgeMesh, marked: &BitSet, angle_deg: f32, pieces: Pieces) -> BitSet {
    let slots = topo.total_edge_slots();
    let mut seams = BitSet::new(slots);
    let data = build_mesh_seam_data(geom, topo);
    let faces = data.face_count();
    if faces == 0 {
        return seams;
    }

    let mut scratch = SeamScratch::new(faces, slots, data.is_bnd_vert.len());
    let mut is_seam = vec![false; slots];
    mark_sharp_feature_seams(&data, angle_deg, &mut is_seam);
    if is_seam.iter().any(|&s| s) {
        let all_faces: Vec<usize> = (0..faces).collect();
        dissolve_noisy_micro_shards(&data, &all_faces, &mut is_seam, &mut scratch);
        prune_dead_end_seams(&data, &mut is_seam);
        drop_creases_inside_charts(&data, &all_faces, &mut is_seam, &mut scratch);
    }
    let mut kept = vec![false; slots];
    for e in marked.iter_ones().map(|e| e as usize).filter(|&e| e < slots && data.edge_alive[e]) {
        kept[e] = true;
        is_seam[e] = true;
    }

    let creases = is_seam.clone();
    let charts = Charts::new(geom, &data);
    match pieces {
        Pieces::Unwrapped => {
            charts.cut(&mut is_seam, &kept, &mut scratch);
            charts.join(&mut is_seam, &creases, &kept, &mut scratch);
        }
        Pieces::Projected => charts.cut_by_facing(&mut is_seam, &mut scratch),
    }
    straighten(&charts, &mut is_seam, &creases);

    for e in (0..slots).filter(|&e| is_seam[e] && data.edge_alive[e]) {
        seams.set(e, true);
    }
    seams
}

/// Cuts the piece with these faces until each part of it is a disk. Gives back whether the piece was
/// closed, like a sphere, so that a slit alone can't lay it flat.
pub(crate) fn open_into_disks(data: &MeshSeamData, faces: &[usize], is_seam: &mut [bool], scratch: &mut SeamScratch) -> bool {
    let mut closed = false;
    for pass in 0..MAX_TOPO_PASSES {
        let mut made_cut = false;
        for part in extract_charts_of(data, is_seam, faces, scratch) {
            let ct = analyze_chart_topo_with_scratch(data, is_seam, &part, scratch);
            if ct.is_disk() {
                continue;
            }
            made_cut |= if ct.b_loops >= 2 {
                cut_bridge_between_boundary_loops(data, &ct, is_seam, scratch)
            } else if ct.b_loops == 0 && ct.chi_cut == 2 {
                closed |= pass == 0;
                cut_closed_genus0_shell(data, &ct, is_seam, scratch)
            } else if ct.b_loops == 0 && ct.chi_cut <= 0 {
                cut_closed_high_genus_ew(data, &ct, is_seam, scratch)
            } else {
                cut_punctured_high_genus_dual_mst(data, &ct, is_seam, scratch)
            };
        }
        if !made_cut {
            break;
        }
    }
    closed
}

/// The angle of its face at the start of each half-edge, 0 where an edge has no length.
fn corner_angles(geom: &GeometryStore, topo: &HalfEdgeMesh) -> Vec<f32> {
    let at = |v: u32| [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]];
    // Faces are walked by `he_next`, so the corner before comes from there too.
    let mut before = vec![NONE; topo.he_next.len()];
    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        let mut h = start;
        for _ in 0..1025 {
            if h == NONE {
                break;
            }
            let next = topo.he_next[h as usize];
            if next != NONE {
                before[next as usize] = h;
            }
            h = next;
            if h == start {
                break;
            }
        }
    }
    map_parts(before.len(), 16_384, |half_edges| {
        half_edges
            .map(|h| {
                let (next, prev) = (topo.he_next[h], before[h]);
                if next == NONE || prev == NONE {
                    return 0.0;
                }
                let pa = at(topo.he_origin[h]);
                let pb = at(topo.he_origin[next as usize]);
                let pp = at(topo.he_origin[prev as usize]);
                let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let e2 = [pp[0] - pa[0], pp[1] - pa[1], pp[2] - pa[2]];
                let l1_sq = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2];
                let l2_sq = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
                if l1_sq <= 1e-16 || l2_sq <= 1e-16 {
                    return 0.0;
                }
                let denom = (l1_sq * l2_sq).sqrt();
                if denom <= 1e-16 {
                    return 0.0;
                }
                ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / denom).clamp(-1.0, 1.0).acos()
            })
            .collect()
    })
}

pub(crate) fn build_mesh_seam_data(geom: &GeometryStore, topo: &HalfEdgeMesh) -> MeshSeamData {
    let vc = geom.vertex_count();
    let edge_slots = topo.total_edge_slots();
    let nf = topo.live_face_count();

    let mut face_ids = Vec::with_capacity(nf);
    let mut face_offsets = Vec::with_capacity(nf + 1);
    face_offsets.push(0u32);
    let mut face_verts = Vec::with_capacity(nf * 4);
    let mut face_edges = Vec::with_capacity(nf * 4);
    let mut face_normal = Vec::with_capacity(nf);
    let mut face_area = Vec::with_capacity(nf);
    let mut face_centroid = Vec::with_capacity(nf);

    let mut edge_faces = vec![[NONE, NONE]; edge_slots];
    let mut edge_face_cnt = vec![0u8; edge_slots];
    let mut vert_angle_sum = vec![0.0f32; vc];
    let (mut bmin, mut bmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let half_edge_angles = corner_angles(geom, topo);
    let mut hs = Vec::with_capacity(8);
    let mut vs = Vec::with_capacity(8);
    let mut es = Vec::with_capacity(8);

    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        hs.clear();
        vs.clear();
        es.clear();
        let mut h = start;
        let mut guard = 0usize;
        loop {
            hs.push(h);
            vs.push(topo.he_origin[h as usize]);
            es.push(topo.he_edge[h as usize]);
            h = topo.he_next[h as usize];
            guard += 1;
            if h == start || h == NONE || guard > 1024 {
                break;
            }
        }
        if vs.len() < 3 {
            continue;
        }
        let lf = face_normal.len() as u32;
        let deg = vs.len();

        // Newell normal, centroid, area, and per-corner interior angles.
        let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..deg {
            let a = vs[i] as usize;
            let b = vs[(i + 1) % deg] as usize;
            let pa = [geom.px[a], geom.py[a], geom.pz[a]];
            let pb = [geom.px[b], geom.py[b], geom.pz[b]];
            for ax in 0..3 {
                bmin[ax] = bmin[ax].min(pa[ax]);
                bmax[ax] = bmax[ax].max(pa[ax]);
            }
            cx += pa[0];
            cy += pa[1];
            cz += pa[2];
            nx += (pa[1] - pb[1]) * (pa[2] + pb[2]);
            ny += (pa[2] - pb[2]) * (pa[0] + pb[0]);
            nz += (pa[0] - pb[0]) * (pa[1] + pb[1]);
            vert_angle_sum[a] += half_edge_angles[hs[i] as usize];
        }
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
        let inv_n = if nlen > 1e-12 { 1.0 / nlen } else { 0.0 };
        let inv_d = 1.0 / deg as f32;
        face_normal.push([nx * inv_n, ny * inv_n, nz * inv_n]);
        face_ids.push(f);
        face_area.push(0.5 * nlen);
        face_centroid.push([cx * inv_d, cy * inv_d, cz * inv_d]);

        for &e in &es {
            let eu = e as usize;
            if eu < edge_slots {
                let c = edge_face_cnt[eu];
                if c < 2 {
                    edge_faces[eu][c as usize] = lf;
                }
                edge_face_cnt[eu] = c.saturating_add(1);
            }
        }
        face_verts.extend_from_slice(&vs);
        face_edges.extend_from_slice(&es);
        face_offsets.push(face_verts.len() as u32);
    }

    let mut edge_v0 = vec![0u32; edge_slots];
    let mut edge_v1 = vec![0u32; edge_slots];
    let mut edge_alive = vec![false; edge_slots];
    let mut is_bnd_vert = vec![false; vc];
    let mut vert_deg = vec![0u32; vc];

    for e in topo.edge_alive.iter_ones() {
        let eu = e as usize;
        if eu >= edge_slots {
            continue;
        }
        let va = topo.edge_v0[eu];
        let vb = topo.edge_v1[eu];
        edge_v0[eu] = va;
        edge_v1[eu] = vb;
        edge_alive[eu] = true;
        if (va as usize) < vc && (vb as usize) < vc {
            vert_deg[va as usize] += 1;
            vert_deg[vb as usize] += 1;
        }
        if edge_face_cnt[eu] == 1 {
            if (va as usize) < vc {
                is_bnd_vert[va as usize] = true;
            }
            if (vb as usize) < vc {
                is_bnd_vert[vb as usize] = true;
            }
        }
    }

    let mut vert_gauss_k = vec![0.0f32; vc];
    for v in 0..vc {
        if !is_bnd_vert[v] && vert_angle_sum[v] > 1e-5 {
            vert_gauss_k[v] = TAU - vert_angle_sum[v];
        }
    }

    // Flat CSR 1-ring adjacency (zero per-vertex Vec allocations!) for 2-ring integrated Gaussian curvature.
    let mut vert_adj_off = vec![0u32; vc + 1];
    for v in 0..vc {
        vert_adj_off[v + 1] = vert_adj_off[v] + vert_deg[v];
    }
    let adj_len = vert_adj_off[vc] as usize;
    let mut vert_adj: Vec<u32> = Vec::with_capacity(adj_len);
    // SAFETY: `vert_deg` counts exactly the `(a, b)` pairs written below, so every index `0..adj_len` is initialized.
    unsafe { vert_adj.set_len(adj_len) };
    let mut cursor = vert_adj_off[..vc].to_vec();
    for e in 0..edge_slots {
        if edge_alive[e] {
            let a = edge_v0[e] as usize;
            let b = edge_v1[e] as usize;
            if a < vc && b < vc {
                vert_adj[cursor[a] as usize] = b as u32;
                cursor[a] += 1;
                vert_adj[cursor[b] as usize] = a as u32;
                cursor[b] += 1;
            }
        }
    }
    let vert_patch_k = map_parts(vc, 16_384.max(vc.div_ceil(16)), |verts| {
        let mut seen_from: Vec<u32> = Vec::new();
        verts
            .map(|v| {
                const SMALL_CAP: usize = 64;
                let mark = v as u32 + 1;
                let mut sum_k = vert_gauss_k[v];
                let mut small = [0u32; SMALL_CAP];
                small[0] = v as u32;
                let mut small_len = 1usize;
                let mut overflow = false;
                let around = |idx: usize| &vert_adj[vert_adj_off[idx] as usize..vert_adj_off[idx + 1] as usize];
                let mut add = |u: u32| {
                    if !overflow {
                        if small[..small_len].contains(&u) {
                            return;
                        }
                        if small_len < SMALL_CAP {
                            small[small_len] = u;
                            small_len += 1;
                            sum_k += vert_gauss_k[u as usize];
                            return;
                        }
                        if seen_from.is_empty() {
                            seen_from.resize(vc, 0);
                        }
                        for &prev in &small {
                            seen_from[prev as usize] = mark;
                        }
                        seen_from[u as usize] = mark;
                        sum_k += vert_gauss_k[u as usize];
                        overflow = true;
                    } else if std::mem::replace(&mut seen_from[u as usize], mark) != mark {
                        sum_k += vert_gauss_k[u as usize];
                    }
                };
                for &n1 in around(v) {
                    add(n1);
                    for &n2 in around(n1 as usize) {
                        add(n2);
                    }
                }
                sum_k
            })
            .collect()
    });

    let span_y = (bmax[1] - bmin[1]).max(1e-4);
    let span_z = (bmax[2] - bmin[2]).max(1e-4);
    let inv_span_y = 1.0 / span_y;
    let inv_span_z = 1.0 / span_z;
    let inv_half_pi = 1.0 / (PI * 0.5);

    let mut edge_dihedral: Vec<f32> = Vec::with_capacity(edge_slots);
    let mut edge_concave: Vec<bool> = Vec::with_capacity(edge_slots);
    let mut edge_seam_cost: Vec<f32> = Vec::with_capacity(edge_slots);
    let mut edge_border_cost: Vec<f32> = Vec::with_capacity(edge_slots);
    let mut edge_length: Vec<f32> = Vec::with_capacity(edge_slots);
    // SAFETY: primitive `Copy` types; every slot in `0..edge_slots` is initialized by `parallel_for` below.
    unsafe {
        edge_dihedral.set_len(edge_slots);
        edge_concave.set_len(edge_slots);
        edge_seam_cost.set_len(edge_slots);
        edge_border_cost.set_len(edge_slots);
        edge_length.set_len(edge_slots);
    }

    let dih_ptr = edge_dihedral.as_mut_ptr() as usize;
    let conc_ptr = edge_concave.as_mut_ptr() as usize;
    let seam_ptr = edge_seam_cost.as_mut_ptr() as usize;
    let border_ptr = edge_border_cost.as_mut_ptr() as usize;
    let len_ptr = edge_length.as_mut_ptr() as usize;
    let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
    let (edge_v0_ref, edge_v1_ref, edge_alive_ref) = (&edge_v0, &edge_v1, &edge_alive);
    let (edge_faces_ref, edge_face_cnt_ref) = (&edge_faces, &edge_face_cnt);
    let (face_normal_ref, face_centroid_ref, vert_patch_k_ref) = (&face_normal, &face_centroid, &vert_patch_k);

    parallel_for(edge_slots, 16_384, |start, end| {
        let dih_out = dih_ptr as *mut f32;
        let conc_out = conc_ptr as *mut bool;
        let seam_out = seam_ptr as *mut f32;
        let border_out = border_ptr as *mut f32;
        let len_out = len_ptr as *mut f32;
        for eu in start..end {
            if !edge_alive_ref[eu] {
                // SAFETY: disjoint `[start..end)` per worker within `0..edge_slots`.
                unsafe {
                    *dih_out.add(eu) = 0.0;
                    *conc_out.add(eu) = false;
                    *seam_out.add(eu) = 1.0;
                    *border_out.add(eu) = 1.0;
                    *len_out.add(eu) = 0.0;
                }
                continue;
            }
            let va = edge_v0_ref[eu] as usize;
            let vb = edge_v1_ref[eu] as usize;
            let dx = px[vb] - px[va];
            let dy = py[vb] - py[va];
            let dz = pz[vb] - pz[va];
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);

            let (dih, concave) = if edge_face_cnt_ref[eu] == 2 {
                let f0 = edge_faces_ref[eu][0] as usize;
                let f1 = edge_faces_ref[eu][1] as usize;
                let n0 = face_normal_ref[f0];
                let n1 = face_normal_ref[f1];
                let d = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0).acos();
                let c0 = face_centroid_ref[f0];
                let c1 = face_centroid_ref[f1];
                let side = (c1[0] - c0[0]) * n0[0] + (c1[1] - c0[1]) * n0[1] + (c1[2] - c0[2]) * n0[2];
                (d, side > 1e-4 * len && d > 0.05)
            } else {
                (0.0, false)
            };

            // Lower cost = more desirable seam location (sharp creases, concave valleys, back/underside, shorter).
            let sharp_factor = 1.0 / (1.0 + 3.5 * (dih * inv_half_pi).min(2.0));
            let concave_factor = if concave { 0.60 } else { 1.0 };
            let mid_y = 0.5 * (py[va] + py[vb]);
            let mid_z = 0.5 * (pz[va] + pz[vb]);
            let z_norm = ((mid_z - bmin[2]) * inv_span_z).clamp(0.0, 1.0);
            let y_norm = ((mid_y - bmin[1]) * inv_span_y).clamp(0.0, 1.0);
            let hidden_factor = 0.55 + 0.85 * z_norm + 0.20 * y_norm;
            let border_cost = len * sharp_factor * concave_factor;
            let mut seam_cost = (border_cost * hidden_factor).max(1e-6);
            if va < vc && vb < vc && vert_patch_k_ref[va].min(vert_patch_k_ref[vb]) <= SADDLE_NECK_PATCH_K {
                seam_cost *= 0.72;
            }
            // SAFETY: disjoint `[start..end)` per worker within `0..edge_slots`.
            unsafe {
                *dih_out.add(eu) = dih;
                *conc_out.add(eu) = concave;
                *seam_out.add(eu) = seam_cost;
                *border_out.add(eu) = border_cost;
                *len_out.add(eu) = len;
            }
        }
    });

    MeshSeamData {
        face_ids,
        face_offsets,
        face_verts,
        face_edges,
        face_normal,
        face_area,
        face_centroid,
        edge_v0,
        edge_v1,
        edge_alive,
        edge_faces,
        edge_face_cnt,
        edge_dihedral,
        edge_concave,
        edge_seam_cost,
        edge_border_cost,
        edge_length,
        is_bnd_vert,
        vert_gauss_k,
        vert_patch_k,
        bmin,
        bmax,
    }
}

/// Marks crisp dihedral crease edges above `angle_deg`, filtering isolated single-edge noise.
fn mark_sharp_feature_seams(data: &MeshSeamData, angle_deg: f32, is_seam: &mut [bool]) {
    let thresh = angle_deg.clamp(1.0, 179.0).to_radians();
    let vc = data.is_bnd_vert.len();
    let mut cand = Vec::new();
    let mut sharp_deg = vec![0u32; vc];

    for e in 0..data.edge_alive.len() {
        if data.edge_alive[e] && data.edge_face_cnt[e] == 2 && data.edge_dihedral[e] >= thresh {
            cand.push(e);
            sharp_deg[data.edge_v0[e] as usize] += 1;
            sharp_deg[data.edge_v1[e] as usize] += 1;
        }
    }

    for e in cand {
        let u = data.edge_v0[e] as usize;
        let v = data.edge_v1[e] as usize;
        let connected = sharp_deg[u] >= 2 || sharp_deg[v] >= 2;
        let touches_bnd = data.is_bnd_vert[u] || data.is_bnd_vert[v];
        let very_crisp = data.edge_dihedral[e] >= SHARP_KEEP_HARD_RAD;
        if connected || touches_bnd || very_crisp {
            is_seam[e] = true;
        }
    }
}

/// Dissolves tiny noisy micro-shards (e.g. a localized dent/spike creating 1..6 tiny sharp triangles)
/// back into their neighboring chart unless bounded by crisp >= 80° hard edges.
fn dissolve_noisy_micro_shards(
    data: &MeshSeamData,
    all_faces: &[usize],
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) {
    let nf = data.face_count();
    if nf < MIN_MESH_FACES_FOR_SHARD_FILTER {
        return;
    }
    let total_area: f32 = data.face_area.iter().copied().sum();
    if total_area <= 1e-10 {
        return;
    }
    for _ in 0..3 {
        let charts = extract_charts_of(data, is_seam, all_faces, scratch);
        if charts.len() <= 1 {
            break;
        }
        let mut dissolved = false;
        for chart in &charts {
            if chart.len() > MAX_NOISY_SHARD_FACES {
                continue;
            }
            let area: f32 = chart.iter().map(|&lf| data.face_area[lf]).sum();
            if area >= total_area * MAX_NOISY_SHARD_AREA_FRAC {
                continue;
            }
            let mut border_seams = Vec::new();
            let mut max_dih = 0.0f32;
            for &lf in chart {
                for &e in data.face_edges_slice(lf) {
                    let eu = e as usize;
                    if is_seam[eu] && data.edge_face_cnt[eu] == 2 {
                        let f0 = data.edge_faces[eu][0] as usize;
                        let f1 = data.edge_faces[eu][1] as usize;
                        if !chart.contains(&f0) || !chart.contains(&f1) {
                            border_seams.push(eu);
                            max_dih = max_dih.max(data.edge_dihedral[eu]);
                        }
                    }
                }
            }
            if !border_seams.is_empty() && max_dih < HARD_EDGE_PRESERVE_RAD {
                for eu in border_seams {
                    is_seam[eu] = false;
                }
                dissolved = true;
            }
        }
        if !dissolved {
            break;
        }
    }
}

/// Takes back creases that end inside a piece. They don't part anything, and cutting a piece open where it
/// needs it comes later.
fn drop_creases_inside_charts(
    data: &MeshSeamData,
    all_faces: &[usize],
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) {
    let mut chart_of = vec![0u32; data.face_count()];
    for (id, chart) in extract_charts_of(data, is_seam, all_faces, scratch).iter().enumerate() {
        for &f in chart {
            chart_of[f] = id as u32;
        }
    }
    for e in 0..is_seam.len() {
        let [f0, f1] = data.edge_faces[e];
        if is_seam[e] && data.edge_face_cnt[e] == 2 && chart_of[f0 as usize] == chart_of[f1 as usize] {
            is_seam[e] = false;
        }
    }
}

/// Partition live polygon faces into connected charts across interior non-seam manifold edges.
#[cfg(test)]
fn extract_charts(data: &MeshSeamData, is_seam: &[bool]) -> Vec<Vec<usize>> {
    let faces: Vec<usize> = (0..data.face_count()).collect();
    let mut scratch = SeamScratch::new(faces.len(), 0, 0);
    extract_charts_of(data, is_seam, &faces, &mut scratch)
}

/// The same, among these faces only.
pub(crate) fn extract_charts_of(data: &MeshSeamData, is_seam: &[bool], faces: &[usize], scratch: &mut SeamScratch) -> Vec<Vec<usize>> {
    let open = scratch.next_stamp();
    let taken = scratch.next_stamp();
    for &f in faces {
        scratch.face_stamp[f] = open;
    }
    let mut charts = Vec::new();
    for &start in faces {
        if std::mem::replace(&mut scratch.face_stamp[start], taken) != open {
            continue;
        }
        let mut chart = vec![start];
        let mut at = 0;
        while at < chart.len() {
            let f = chart[at];
            at += 1;
            for &e in data.face_edges_slice(f) {
                let e = e as usize;
                if is_seam[e] || data.edge_face_cnt[e] != 2 {
                    continue;
                }
                let [f0, f1] = data.edge_faces[e];
                let other = if f0 as usize == f { f1 } else { f0 } as usize;
                if scratch.face_stamp[other] == open {
                    scratch.face_stamp[other] = taken;
                    chart.push(other);
                }
            }
        }
        charts.push(chart);
    }
    charts
}

#[cfg(test)]
fn analyze_chart_topo(data: &MeshSeamData, is_seam: &[bool], chart_faces: &[usize]) -> ChartTopo {
    let mut scratch = SeamScratch::new(data.face_count(), data.edge_alive.len(), data.is_bnd_vert.len());
    analyze_chart_topo_with_scratch(data, is_seam, chart_faces, &mut scratch)
}

/// Computes exact seam-split topology (`V_cut`, `E_cut`, `F_cut`, `chi_cut`, `b_loops`, and per-vertex boundary loop IDs)
/// using dense stamp arrays instead of per-chart HashMaps.
fn analyze_chart_topo_with_scratch(
    data: &MeshSeamData,
    is_seam: &[bool],
    chart_faces: &[usize],
    scratch: &mut SeamScratch,
) -> ChartTopo {
    let f_cnt = chart_faces.len();
    let cur_stamp = scratch.next_stamp();
    let mut corner_offsets = Vec::with_capacity(f_cnt + 1);
    corner_offsets.push(0usize);
    for (ci, &lf) in chart_faces.iter().enumerate() {
        scratch.face_stamp[lf] = cur_stamp;
        scratch.face_to_local[lf] = ci as u32;
        corner_offsets.push(corner_offsets[ci] + data.face_verts_slice(lf).len());
    }
    let total_corners = corner_offsets[f_cnt];

    let int_stamp = scratch.next_stamp();
    let cut_stamp = scratch.next_stamp();
    let mut interior_edges: Vec<u32> = Vec::with_capacity(f_cnt * 2);
    let mut cut_edges: Vec<u32> = Vec::new();

    for &lf in chart_faces {
        for &e in data.face_edges_slice(lf) {
            let eu = e as usize;
            let es = scratch.edge_stamp[eu];
            if es == int_stamp || es == cut_stamp {
                continue;
            }
            if !is_seam[eu] && data.edge_face_cnt[eu] == 2 {
                let f0 = data.edge_faces[eu][0] as usize;
                let f1 = data.edge_faces[eu][1] as usize;
                if scratch.face_stamp[f0] == cur_stamp && scratch.face_stamp[f1] == cur_stamp {
                    scratch.edge_stamp[eu] = int_stamp;
                    interior_edges.push(e);
                    continue;
                }
            }
            scratch.edge_stamp[eu] = cut_stamp;
            cut_edges.push(e);
        }
    }

    // Glue corners across every interior non-seam edge of the chart.
    let mut uf = UnionFind::new(total_corners);
    for &e in &interior_edges {
        let eu = e as usize;
        let lf0 = data.edge_faces[eu][0] as usize;
        let lf1 = data.edge_faces[eu][1] as usize;
        let ci0 = scratch.face_to_local[lf0] as usize;
        let ci1 = scratch.face_to_local[lf1] as usize;
        let (va, vb) = (data.edge_v0[eu], data.edge_v1[eu]);
        let vs0 = data.face_verts_slice(lf0);
        let vs1 = data.face_verts_slice(lf1);
        let base0 = corner_offsets[ci0];
        let base1 = corner_offsets[ci1];
        let mut c0a = usize::MAX;
        let mut c0b = usize::MAX;
        for (k, &v) in vs0.iter().enumerate() {
            if v == va { c0a = base0 + k; } else if v == vb { c0b = base0 + k; }
        }
        let mut c1a = usize::MAX;
        let mut c1b = usize::MAX;
        for (k, &v) in vs1.iter().enumerate() {
            if v == va { c1a = base1 + k; } else if v == vb { c1b = base1 + k; }
        }
        if c0a != usize::MAX && c1a != usize::MAX {
            uf.union(c0a, c1a);
        }
        if c0b != usize::MAX && c1b != usize::MAX {
            uf.union(c0b, c1b);
        }
    }

    // Count unique roots & collect boundary half-edges using dense corner-indexed arrays!
    let mut root_seen = vec![false; total_corners];
    let mut v_cut = 0usize;
    for c in 0..total_corners {
        let r = uf.find(c);
        if !root_seen[r] {
            root_seen[r] = true;
            v_cut += 1;
        }
    }

    let mut bnd_he: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut bnd_next: Vec<usize> = Vec::new();
    let mut bnd_head: DetHashMap<usize, (usize, usize)> = DetHashMap::default();

    for (ci, &lf) in chart_faces.iter().enumerate() {
        let vs = data.face_verts_slice(lf);
        let es = data.face_edges_slice(lf);
        let deg = vs.len();
        let base = corner_offsets[ci];
        for k in 0..deg {
            let e = es[k];
            if scratch.edge_stamp[e as usize] != int_stamp {
                let nk = (k + 1) % deg;
                let ra = uf.find(base + k);
                let rb = uf.find(base + nk);
                let idx = bnd_he.len();
                bnd_he.push((ra, rb, vs[k], vs[nk]));
                bnd_next.push(usize::MAX);
                match bnd_head.entry(ra) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert((idx, idx));
                    }
                    std::collections::hash_map::Entry::Occupied(mut slot) => {
                        let (_, tail) = slot.get_mut();
                        bnd_next[*tail] = idx;
                        *tail = idx;
                    }
                }
            }
        }
    }

    let e_cut = interior_edges.len() + bnd_he.len();
    let chi_cut = v_cut as isize - e_cut as isize + f_cnt as isize;

    // Count distinct boundary cycles and assign loop IDs to boundary 3D vertices.
    let mut he_visited = vec![false; bnd_he.len()];
    let mut b_loops = 0usize;
    let mut bnd_vert_loop: DetHashMap<u32, usize> = det_map_with_capacity(bnd_he.len());
    for start in 0..bnd_he.len() {
        if he_visited[start] {
            continue;
        }
        let loop_id = b_loops;
        b_loops += 1;
        let mut cur = start;
        let mut guard = 0usize;
        while !he_visited[cur] && guard <= bnd_he.len() {
            he_visited[cur] = true;
            let (_, rb, va, vb) = bnd_he[cur];
            bnd_vert_loop.entry(va).or_insert(loop_id);
            bnd_vert_loop.entry(vb).or_insert(loop_id);
            guard += 1;
            let mut next_opt = None;
            if let Some(&(mut ni, _)) = bnd_head.get(&rb) {
                while ni != usize::MAX {
                    if !he_visited[ni] {
                        next_opt = Some(ni);
                        break;
                    }
                    ni = bnd_next[ni];
                }
            }
            match next_opt {
                Some(ni) => cur = ni,
                None => break,
            }
        }
    }

    // Large charts hold nearly every edge, so reading the marks in order beats sorting.
    if interior_edges.len() >= scratch.edge_stamp.len() / 8 {
        interior_edges.clear();
        interior_edges.extend((0u32..).zip(&scratch.edge_stamp).filter(|&(_, &s)| s == int_stamp).map(|(e, _)| e));
    } else {
        interior_edges.sort_unstable();
    }
    cut_edges.sort_unstable();

    ChartTopo {
        faces: chart_faces.to_vec(),
        interior_edges,
        cut_edges,
        bnd_vert_loop,
        chi_cut,
        b_loops,
    }
}

fn run_dijkstra_csr(
    g: &LocalGraph,
    seeds: &[u32],
    forbidden: Option<&[bool]>,
    allowed_endpoints: Option<(u32, u32)>,
) -> (u32, Vec<f32>, Vec<(u32, u32)>) {
    let nv = g.local_to_global.len();
    let mut dist = vec![f32::INFINITY; nv];
    let mut prev = vec![(u32::MAX, u32::MAX); nv];
    let mut heap = BinaryHeap::new();
    for &s in seeds {
        if (s as usize) < nv {
            dist[s as usize] = 0.0;
            heap.push(DijkNode { dist: 0.0, v: s });
        }
    }
    let mut farthest = seeds.first().copied().unwrap_or(0);
    let mut max_d = -1.0f32;
    while let Some(DijkNode { dist: d, v }) = heap.pop() {
        let vu = v as usize;
        if d > dist[vu] {
            continue;
        }
        if d > max_d {
            max_d = d;
            farthest = v;
        }
        for &(nb, e, w) in g.neighbors(vu) {
            if let Some(forb) = forbidden {
                let is_allowed_end = allowed_endpoints.is_some_and(|(a, b)| nb == a || nb == b);
                if !is_allowed_end && forb[nb as usize] {
                    continue;
                }
            }
            let nd = d + w;
            if nd < dist[nb as usize] {
                dist[nb as usize] = nd;
                prev[nb as usize] = (v, e);
                heap.push(DijkNode { dist: nd, v: nb });
            }
        }
    }
    (farthest, dist, prev)
}

/// Connects ALL `b_loops` boundary loops in ONE multi-source Voronoi-Kruskal Dijkstra pass!
fn cut_bridge_between_boundary_loops(
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) -> bool {
    let g = LocalGraph::build(data, &ct.interior_edges, &mut scratch.vert_to_local);
    let nv = g.local_to_global.len();
    if nv == 0 {
        return false;
    }

    let mut dist = vec![f32::INFINITY; nv];
    let mut owner_loop = vec![u32::MAX; nv];
    let mut prev = vec![(u32::MAX, u32::MAX); nv];
    let mut heap = BinaryHeap::new();

    for (&gv, &lid) in &ct.bnd_vert_loop {
        let lv = scratch.vert_to_local[gv as usize];
        if lv != u32::MAX {
            let lvu = lv as usize;
            if dist[lvu] > 0.0 {
                dist[lvu] = 0.0;
                owner_loop[lvu] = lid as u32;
                heap.push(DijkNode { dist: 0.0, v: lv });
            }
        }
    }

    // Collect minimum-cost Voronoi contact edges between distinct boundary loops.
    let mut bridges: Vec<(f32, usize, usize, u32, u32, u32)> = Vec::new();
    let single_pair = ct.b_loops == 2;
    let mut best_single: Option<(f32, u32, u32, u32)> = None;

    while let Some(DijkNode { dist: d, v }) = heap.pop() {
        let vu = v as usize;
        if d > dist[vu] {
            continue;
        }
        if single_pair {
            if let Some((best_w, _, _, _)) = best_single {
                if d * 2.0 >= best_w {
                    break;
                }
            }
        }
        let my_loop = owner_loop[vu];
        for &(nb, e, w) in g.neighbors(vu) {
            let nbu = nb as usize;
            let nb_loop = owner_loop[nbu];
            if nb_loop != u32::MAX && nb_loop != my_loop {
                let total_w = d + w + dist[nbu];
                if single_pair {
                    if best_single.is_none_or(|(bw, _, _, _)| total_w < bw) {
                        best_single = Some((total_w, v, nb, e));
                    }
                } else {
                    bridges.push((total_w, my_loop as usize, nb_loop as usize, v, nb, e));
                }
            }
            let nd = d + w;
            if nd < dist[nbu] {
                dist[nbu] = nd;
                owner_loop[nbu] = my_loop;
                prev[nbu] = (v, e);
                heap.push(DijkNode { dist: nd, v: nb });
            }
        }
    }

    let mut cut_any = false;
    let trace_to_bnd = |mut cur: u32, is_seam: &mut [bool]| -> bool {
        let mut cut = false;
        let mut guard = 0usize;
        while guard <= nv + 2 {
            let (p, e) = prev[cur as usize];
            if p == u32::MAX {
                break;
            }
            if !is_seam[e as usize] {
                is_seam[e as usize] = true;
                cut = true;
            }
            cur = p;
            guard += 1;
        }
        cut
    };

    if single_pair {
        if let Some((_, u, v, e)) = best_single {
            if !is_seam[e as usize] {
                is_seam[e as usize] = true;
                cut_any = true;
            }
            cut_any |= trace_to_bnd(u, is_seam);
            cut_any |= trace_to_bnd(v, is_seam);
        }
    } else if !bridges.is_empty() {
        bridges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut uf = UnionFind::new(ct.b_loops);
        let mut needed = ct.b_loops.saturating_sub(1);
        for (_, la, lb, u, v, e) in bridges {
            if needed == 0 {
                break;
            }
            if uf.union(la, lb) {
                if !is_seam[e as usize] {
                    is_seam[e as usize] = true;
                    cut_any = true;
                }
                cut_any |= trace_to_bnd(u, is_seam);
                cut_any |= trace_to_bnd(v, is_seam);
                needed -= 1;
            }
        }
    }

    g.clear_map(&mut scratch.vert_to_local);
    cut_any
}

/// Opens a closed genus-0 shell with a hidden/concave-biased geodesic spine + high-curvature cone branches
/// using dense CSR + incremental multi-source Dijkstra!
fn cut_closed_genus0_shell(
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) -> bool {
    let g = LocalGraph::build(data, &ct.interior_edges, &mut scratch.vert_to_local);
    let nv = g.local_to_global.len();
    if nv == 0 {
        return false;
    }

    // Pick seed vertex on the back/underside (-Z / -Y) with preference for concave/creased vertices.
    let mut best_seed = 0u32;
    let mut best_score = f32::INFINITY;
    for lv in 0..nv {
        let nbs = g.neighbors(lv);
        if nbs.is_empty() {
            continue;
        }
        let mut avg_cost = 0.0f32;
        for &(_, _, w) in nbs {
            avg_cost += w;
        }
        let s = avg_cost / nbs.len() as f32;
        if s < best_score {
            best_score = s;
            best_seed = lv as u32;
        }
    }

    let (_, dist0, _) = run_dijkstra_csr(&g, &[best_seed], None, None);
    let pick_extremal_pole = |dists: &[f32], fallback: u32| -> u32 {
        let mut best_v = fallback;
        let mut best_sc = -1.0f32;
        for (lv, &d) in dists.iter().enumerate() {
            if !d.is_finite() {
                continue;
            }
            let gv = g.local_to_global[lv] as usize;
            let pk = data.vert_patch_k[gv].max(0.0).min(3.0);
            let sc = d * (1.0 + 0.15 * pk);
            if sc > best_sc {
                best_sc = sc;
                best_v = lv as u32;
            }
        }
        best_v
    };
    let pole_a = pick_extremal_pole(&dist0, best_seed);
    let (_, dist_a, prev) = run_dijkstra_csr(&g, &[pole_a], None, None);
    let pole_b = pick_extremal_pole(&dist_a, pole_a);

    let mut seam_verts = Vec::new();
    let mut cut_any = false;
    let mut cur = pole_b;
    let mut guard = 0usize;
    while cur != pole_a && guard <= nv + 2 {
        seam_verts.push(cur);
        let (p, e) = prev[cur as usize];
        if p == u32::MAX {
            break;
        }
        if !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
        cur = p;
        guard += 1;
    }
    seam_verts.push(pole_a);

    // Pre-filter high-curvature cone candidates ONCE (skips ALL 6 cone Dijkstras on smooth meshes!).
    let cone_cands: Vec<(u32, f32)> = (0..nv)
        .filter_map(|lv| {
            let gv = g.local_to_global[lv] as usize;
            let gk = data.vert_gauss_k[gv];
            let pk = data.vert_patch_k[gv];
            if gk >= CONE_TIP_GAUSS_K || pk >= CONE_TIP_PATCH_K {
                Some((lv as u32, gk.max(pk * 0.70)))
            } else {
                None
            }
        })
        .collect();

    if !cone_cands.is_empty() {
        let diag = ((data.bmax[0] - data.bmin[0]).powi(2)
            + (data.bmax[1] - data.bmin[1]).powi(2)
            + (data.bmax[2] - data.bmin[2]).powi(2))
            .sqrt()
            .max(1e-4);
        let min_cone_dist = diag * 0.24;

        // Incremental multi-source Dijkstra: only newly added branch vertices re-enter the heap!
        let mut dist_to_seam = vec![f32::INFINITY; nv];
        let mut prev_to_seam = vec![(u32::MAX, u32::MAX); nv];
        let mut heap = BinaryHeap::new();
        for &s in &seam_verts {
            dist_to_seam[s as usize] = 0.0;
            heap.push(DijkNode { dist: 0.0, v: s });
        }

        for _ in 0..MAX_CONE_BRANCHES {
            while let Some(DijkNode { dist: d, v }) = heap.pop() {
                let vu = v as usize;
                if d > dist_to_seam[vu] {
                    continue;
                }
                for &(nb, e, w) in g.neighbors(vu) {
                    let nd = d + w;
                    if nd < dist_to_seam[nb as usize] {
                        dist_to_seam[nb as usize] = nd;
                        prev_to_seam[nb as usize] = (v, e);
                        heap.push(DijkNode { dist: nd, v: nb });
                    }
                }
            }
            let mut best_tip: Option<(u32, f32)> = None;
            for &(lv, k_strength) in &cone_cands {
                let d = dist_to_seam[lv as usize];
                if !d.is_finite() || d < min_cone_dist {
                    continue;
                }
                let score = k_strength * d;
                if best_tip.is_none_or(|(_, bs)| score > bs) {
                    best_tip = Some((lv, score));
                }
            }
            let Some((tip, _)) = best_tip else { break };
            let mut c = tip;
            let mut g_cnt = 0usize;
            while g_cnt <= nv + 2 {
                if dist_to_seam[c as usize] > 0.0 {
                    dist_to_seam[c as usize] = 0.0;
                    heap.push(DijkNode { dist: 0.0, v: c });
                }
                let (p, e) = prev_to_seam[c as usize];
                if p == u32::MAX {
                    break;
                }
                if !is_seam[e as usize] {
                    is_seam[e as usize] = true;
                    cut_any = true;
                }
                if dist_to_seam[p as usize] <= 1e-6 {
                    break;
                }
                c = p;
                g_cnt += 1;
            }
        }
    }

    g.clear_map(&mut scratch.vert_to_local);
    cut_any
}

/// Weighted Erickson–Whittlesey optimal homotopy basis for closed high-genus surfaces (e.g. torus, handles).
fn cut_closed_high_genus_ew(
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) -> bool {
    let g = LocalGraph::build(data, &ct.interior_edges, &mut scratch.vert_to_local);
    let nv = g.local_to_global.len();
    if nv == 0 {
        return false;
    }

    let mut root = 0u32;
    let mut best_root_score = f32::INFINITY;
    for lv in 0..nv {
        let nbs = g.neighbors(lv);
        if nbs.is_empty() {
            continue;
        }
        let mut sum = 0.0f32;
        let mut concave_bonus = 1.0f32;
        for &(_, e, w) in nbs {
            sum += w;
            if data.edge_concave[e as usize] {
                concave_bonus = 0.5;
            }
        }
        let sc = (sum / nbs.len() as f32) * concave_bonus;
        if sc < best_root_score {
            best_root_score = sc;
            root = lv as u32;
        }
    }

    let (_, dist_primal, prev_primal) = run_dijkstra_csr(&g, &[root], None, None);
    let primal_stamp = scratch.next_stamp();
    for &(p, e) in &prev_primal {
        if p != u32::MAX {
            scratch.edge_stamp[e as usize] = primal_stamp;
        }
    }

    let face_st = scratch.next_stamp();
    for (ci, &lf) in ct.faces.iter().enumerate() {
        scratch.face_stamp[lf] = face_st;
        scratch.face_to_local[lf] = ci as u32;
    }

    let mut dual_cands: Vec<(f32, u32)> = Vec::with_capacity(ct.interior_edges.len());
    for &e in &ct.interior_edges {
        let eu = e as usize;
        if scratch.edge_stamp[eu] == primal_stamp {
            continue;
        }
        let lu = scratch.vert_to_local[data.edge_v0[eu] as usize];
        let lv = scratch.vert_to_local[data.edge_v1[eu] as usize];
        let du = if lu != u32::MAX { dist_primal[lu as usize] } else { 0.0 };
        let dv = if lv != u32::MAX { dist_primal[lv as usize] } else { 0.0 };
        let loop_weight = du + data.edge_seam_cost[eu] + dv;
        dual_cands.push((loop_weight, e));
    }
    dual_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let dual_stamp = scratch.next_stamp();
    let mut dual_uf = UnionFind::new(ct.faces.len());
    for &(_, e) in &dual_cands {
        let eu = e as usize;
        let f0 = data.edge_faces[eu][0] as usize;
        let f1 = data.edge_faces[eu][1] as usize;
        if scratch.face_stamp[f0] == face_st && scratch.face_stamp[f1] == face_st {
            let c0 = scratch.face_to_local[f0] as usize;
            let c1 = scratch.face_to_local[f1] as usize;
            if dual_uf.union(c0, c1) {
                scratch.edge_stamp[eu] = dual_stamp;
            }
        }
    }

    let mut cut_edges_local: Vec<(u32, u32, u32)> = Vec::new();
    for &e in &ct.interior_edges {
        let eu = e as usize;
        if scratch.edge_stamp[eu] != dual_stamp {
            let lu = scratch.vert_to_local[data.edge_v0[eu] as usize];
            let lv = scratch.vert_to_local[data.edge_v1[eu] as usize];
            if lu != u32::MAX && lv != u32::MAX {
                cut_edges_local.push((lu, lv, e));
            }
        }
    }
    let alive = prune_cut_graph_leaves_csr(nv, &cut_edges_local, None);

    let mut cut_any = false;
    for (&(_, _, e), &keep) in cut_edges_local.iter().zip(&alive) {
        if keep && !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
    }
    g.clear_map(&mut scratch.vert_to_local);
    cut_any
}

/// Weighted dual Maximum Spanning Tree cut-graph pruning for punctured high-genus charts (`b_loops == 1, chi <= 0`).
fn cut_punctured_high_genus_dual_mst(
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &mut [bool],
    scratch: &mut SeamScratch,
) -> bool {
    let face_st = scratch.next_stamp();
    for (ci, &lf) in ct.faces.iter().enumerate() {
        scratch.face_stamp[lf] = face_st;
        scratch.face_to_local[lf] = ci as u32;
    }

    let mut dual_cands: Vec<(f32, u32)> = ct
        .interior_edges
        .iter()
        .map(|&e| (data.edge_seam_cost[e as usize], e))
        .collect();
    dual_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let dual_stamp = scratch.next_stamp();
    let mut dual_uf = UnionFind::new(ct.faces.len());
    for &(_, e) in &dual_cands {
        let eu = e as usize;
        let f0 = data.edge_faces[eu][0] as usize;
        let f1 = data.edge_faces[eu][1] as usize;
        if scratch.face_stamp[f0] == face_st && scratch.face_stamp[f1] == face_st {
            let c0 = scratch.face_to_local[f0] as usize;
            let c1 = scratch.face_to_local[f1] as usize;
            if dual_uf.union(c0, c1) {
                scratch.edge_stamp[eu] = dual_stamp;
            }
        }
    }

    let cut_stamp = scratch.next_stamp();
    let mut local_verts: Vec<u32> = Vec::new();
    let mut map_v = |gv: u32, v2l: &mut [u32]| -> u32 {
        let cur = v2l[gv as usize];
        if cur != u32::MAX {
            cur
        } else {
            let id = local_verts.len() as u32;
            v2l[gv as usize] = id;
            local_verts.push(gv);
            id
        }
    };
    let mut cut_edges_local: Vec<(u32, u32, u32)> = Vec::new();
    for &e in &ct.cut_edges {
        scratch.edge_stamp[e as usize] = cut_stamp;
        let lu = map_v(data.edge_v0[e as usize], &mut scratch.vert_to_local);
        let lv = map_v(data.edge_v1[e as usize], &mut scratch.vert_to_local);
        cut_edges_local.push((lu, lv, e));
    }
    for &e in &ct.interior_edges {
        if scratch.edge_stamp[e as usize] != dual_stamp {
            let lu = map_v(data.edge_v0[e as usize], &mut scratch.vert_to_local);
            let lv = map_v(data.edge_v1[e as usize], &mut scratch.vert_to_local);
            cut_edges_local.push((lu, lv, e));
        }
    }
    let alive = prune_cut_graph_leaves_csr(local_verts.len(), &cut_edges_local, Some((&scratch.edge_stamp, cut_stamp)));

    let mut cut_any = false;
    for (&(_, _, e), &keep) in cut_edges_local.iter().zip(&alive) {
        if keep && scratch.edge_stamp[e as usize] != cut_stamp && !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
    }
    for gv in local_verts {
        scratch.vert_to_local[gv as usize] = u32::MAX;
    }
    cut_any
}

/// Flat CSR degree-1 leaf pruner (zero per-vertex heap Vecs and zero `Vec::retain` scans).
fn prune_cut_graph_leaves_csr(
    nv: usize,
    edges: &[(u32, u32, u32)],
    protected: Option<(&[u32], u32)>,
) -> Vec<bool> {
    let ne = edges.len();
    let mut alive = vec![true; ne];
    if nv == 0 || ne == 0 {
        return alive;
    }
    let mut deg = vec![0u32; nv];
    for &(u, v, _) in edges {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
    }
    let mut off = vec![0u32; nv + 1];
    for v in 0..nv {
        off[v + 1] = off[v] + deg[v];
    }
    let mut adj = vec![(0u32, 0u32); ne * 2];
    let mut cur = off[..nv].to_vec();
    for (ei, &(u, v, _)) in edges.iter().enumerate() {
        let pu = cur[u as usize] as usize;
        cur[u as usize] += 1;
        adj[pu] = (v, ei as u32);
        let pv = cur[v as usize] as usize;
        cur[v as usize] += 1;
        adj[pv] = (u, ei as u32);
    }
    let mut leaf_q: Vec<u32> = (0..nv).filter(|&v| deg[v] == 1).map(|v| v as u32).collect();
    while let Some(leaf) = leaf_q.pop() {
        let lu = leaf as usize;
        if deg[lu] != 1 {
            continue;
        }
        let s = off[lu] as usize;
        let e_end = off[lu + 1] as usize;
        for &(nb, ei_u32) in &adj[s..e_end] {
            let ei = ei_u32 as usize;
            if !alive[ei] {
                continue;
            }
            if let Some((stamps, st)) = protected {
                if stamps[edges[ei].2 as usize] == st {
                    break;
                }
            }
            alive[ei] = false;
            deg[lu] = 0;
            let nbu = nb as usize;
            deg[nbu] = deg[nbu].saturating_sub(1);
            if deg[nbu] == 1 {
                leaf_q.push(nb);
            }
            break;
        }
    }
    alive
}

/// Takes back creases that end nowhere, unless they end at the border of the mesh or at a sharp tip.
fn prune_dead_end_seams(data: &MeshSeamData, is_seam: &mut [bool]) {
    let vc = data.is_bnd_vert.len();
    let mut seam_edges: Vec<(u32, u32, usize)> = Vec::new();
    let mut deg = vec![0u32; vc];
    for e in 0..is_seam.len() {
        if is_seam[e] && data.edge_alive[e] {
            let u = data.edge_v0[e];
            let v = data.edge_v1[e];
            seam_edges.push((u, v, e));
            deg[u as usize] += 1;
            deg[v as usize] += 1;
        }
    }
    if seam_edges.is_empty() {
        return;
    }
    let mut off = vec![0u32; vc + 1];
    for v in 0..vc {
        off[v + 1] = off[v] + deg[v];
    }
    let mut adj = vec![(0u32, 0usize); seam_edges.len() * 2];
    let mut cur = off[..vc].to_vec();
    for &(u, v, e) in &seam_edges {
        let pu = cur[u as usize] as usize;
        cur[u as usize] += 1;
        adj[pu] = (v, e);
        let pv = cur[v as usize] as usize;
        cur[v as usize] += 1;
        adj[pv] = (u, e);
    }

    let mut q: VecDeque<usize> = VecDeque::new();
    for v in 0..vc {
        if deg[v] == 1 {
            q.push_back(v);
        }
    }

    while let Some(v) = q.pop_front() {
        if deg[v] != 1 {
            continue;
        }
        if data.is_bnd_vert[v] {
            continue;
        }
        if data.vert_gauss_k[v] >= PRUNE_CONE_KEEP_K {
            continue;
        }
        let s = off[v] as usize;
        let e_end = off[v + 1] as usize;
        for &(nb_u32, e) in &adj[s..e_end] {
            if !is_seam[e] {
                continue;
            }
            is_seam[e] = false;
            deg[v] = 0;
            let nb = nb_u32 as usize;
            deg[nb] = deg[nb].saturating_sub(1);
            if deg[nb] == 1 {
                q.push_back(nb);
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::AttrDomain;
    use crate::attr::semantic;
    use crate::primitives;
    use crate::scene::{Mesh, MeshMode};
    use crate::uv;
    use crate::uv_ext;

    fn assert_all_charts_are_disks(mesh: &Mesh, label: &str) -> usize {
        let topo = mesh.topo.as_ref().expect("topo required");
        let data = build_mesh_seam_data(&mesh.geom, topo);
        let mut is_seam = vec![false; topo.total_edge_slots()];
        for e in mesh.attrs.edge_seam.iter_ones() {
            is_seam[e as usize] = true;
        }
        let charts = extract_charts(&data, &is_seam);
        assert!(!charts.is_empty(), "{label}: must have at least 1 chart");
        for (ci, cf) in charts.iter().enumerate() {
            let ct = analyze_chart_topo(&data, &is_seam, cf);
            assert!(
                ct.is_disk(),
                "{label}: chart {ci} ({} faces) is NOT a topological disk! chi_cut={}, b_loops={}",
                cf.len(),
                ct.chi_cut,
                ct.b_loops
            );
        }
        charts.len()
    }

    fn count_flipped_uvs(mesh: &Mesh) -> usize {
        let uvs = mesh
            .attrs
            .get_vec2(AttrDomain::Corner, semantic::UV0)
            .expect("corner UVs must exist after unwrap");
        let mut flipped = 0usize;
        for t in 0..mesh.geom.tri_count() {
            let u0 = uvs[t * 3];
            let u1 = uvs[t * 3 + 1];
            let u2 = uvs[t * 3 + 2];
            let area2 = (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
            if area2 <= 1e-10 {
                flipped += 1;
            }
        }
        flipped
    }

    fn mean_angle_stretch(mesh: &Mesh) -> f32 {
        let dist = uv_ext::uv_compute_distortion(&mesh.geom, &mesh.attrs);
        if dist.is_empty() {
            return 0.0;
        }
        dist.iter().map(|d| d.angle_stretch).sum::<f32>() / dist.len() as f32
    }

    fn count_non_cone_dead_ends(mesh: &Mesh) -> usize {
        let topo = mesh.topo.as_ref().expect("topo");
        let data = build_mesh_seam_data(&mesh.geom, topo);
        let mut deg = vec![0u32; mesh.geom.vertex_count()];
        for e in mesh.attrs.edge_seam.iter_ones() {
            let eu = e as usize;
            if data.edge_alive[eu] {
                deg[data.edge_v0[eu] as usize] += 1;
                deg[data.edge_v1[eu] as usize] += 1;
            }
        }
        (0..deg.len())
            .filter(|&v| {
                deg[v] == 1
                    && !data.is_bnd_vert[v]
                    && data.vert_gauss_k[v] < PRUNE_CONE_KEEP_K
                    && data.vert_patch_k[v] < 0.85
            })
            .count()
    }

    fn make_open_cylinder(seg: usize, rings: usize) -> Mesh {
        let mut verts = Vec::new();
        for r in 0..=rings {
            let y = (r as f32 / rings as f32) * 2.0 - 1.0;
            for s in 0..seg {
                let a = (s as f32 / seg as f32) * TAU;
                verts.push([a.cos(), y, a.sin()]);
            }
        }
        let mut offsets = vec![0u32];
        let mut flat = Vec::new();
        for r in 0..rings {
            for s in 0..seg {
                let sn = (s + 1) % seg;
                let v00 = (r * seg + s) as u32;
                let v10 = (r * seg + sn) as u32;
                let v11 = ((r + 1) * seg + sn) as u32;
                let v01 = ((r + 1) * seg + s) as u32;
                flat.extend_from_slice(&[v00, v10, v11, v01]);
                offsets.push(flat.len() as u32);
            }
        }
        Mesh::from_polygons("OpenCylinder", &verts, &offsets, &flat)
    }

    #[test]
    fn autoseam_cube_exact_12_seams_6_disk_islands_zero_stretch() {
        let mut mesh = primitives::make_cube(2.0);
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(60.0);
        assert_eq!(marked, 12, "Cube must mark all 12 sharp 90-degree edges");
        let charts = assert_all_charts_are_disks(&mesh, "Cube");
        assert_eq!(charts, 6, "Cube must decompose into 6 flat disk charts");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0);
        mesh.uv_unwrap_slim(12, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0);
        assert!(mean_angle_stretch(&mesh) < 0.05, "Cube must unwrap with near-zero distortion");
    }

    #[test]
    fn autoseam_closed_sphere_splits_cleanly_into_low_stretch_disks() {
        let mut mesh = primitives::make_icosphere(1.0, 3);
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(45.0);
        assert!(marked > 8, "Closed sphere must receive clean seams");
        let charts = assert_all_charts_are_disks(&mesh, "Icosphere");
        assert!(charts <= 2, "Closed sphere must stay 1-2 clean hemispheres, got {charts}");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0, "Sphere seams must have zero dead-end hair stubs");
        mesh.uv_unwrap_slim(20, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0, "Sphere unwrap must have 0 flipped triangles");
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.25, "Sphere hemisphere unwrap must have low angle stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_open_cylinder_single_axial_seam_disk_zero_stretch() {
        let mut mesh = make_open_cylinder(24, 6);
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(45.0);
        assert!(marked >= 6 && marked <= 12, "Open cylinder should cut 1 clean axial seam (~6 edges), got {marked}");
        let charts = assert_all_charts_are_disks(&mesh, "OpenCylinder");
        assert_eq!(charts, 1, "Open cylinder must remain 1 single unrolled disk island");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0);
        mesh.uv_unwrap_slim(15, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0);
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.05, "Open cylinder is developable and must unwrap with near-zero stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_closed_cylinder_caps_plus_axial_seam_3_disks_low_stretch() {
        let mut mesh = primitives::make_cylinder(1.0, 2.0, 24, true);
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(45.0);
        assert!(marked >= 49, "Closed cylinder must mark both cap rings (48) + axial wall seam, got {marked}");
        let charts = assert_all_charts_are_disks(&mesh, "ClosedCylinder");
        assert_eq!(charts, 3, "Closed cylinder must yield 3 clean disk islands (2 caps + 1 unrolled wall), got {charts}");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0);
        mesh.uv_unwrap_slim(15, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0);
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.10, "Closed cylinder must unwrap with very low stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_torus_genus1_weighted_cut_graph_1_disk_zero_flips() {
        let mut mesh = primitives::make_torus(1.0, 0.35, 24, 14);
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(45.0);
        assert!(marked >= 38 && marked <= 60, "Torus (24x14) should cut 2 clean loops (~38 edges), got {marked}");
        let charts = assert_all_charts_are_disks(&mesh, "Torus");
        assert_eq!(charts, 1, "Torus must cut into 1 clean topological disk, got {charts}");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0);
        mesh.uv_unwrap_slim(20, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0, "Torus SLIM unwrap must have 0 flipped triangles");
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.25, "Torus unwrap must have low angle stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_multi_limb_organic_mesh_low_islands_clean_disks_and_low_stretch() {
        let mut mesh = primitives::make_icosphere(1.0, 3);
        // Sculpt 4 smooth organic limbs (Gaussian protrusions) creating prominent extremity cones.
        let limb_dirs: [[f32; 3]; 4] = [
            [0.85, 0.52, 0.0],
            [-0.85, 0.52, 0.0],
            [0.55, -0.83, 0.1],
            [-0.55, -0.83, 0.1],
        ];
        for i in 0..mesh.geom.vertex_count() {
            let p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-5);
            let dir = [p[0] / len, p[1] / len, p[2] / len];
            let mut pull = 0.0f32;
            for ld in &limb_dirs {
                let l = (ld[0] * ld[0] + ld[1] * ld[1] + ld[2] * ld[2]).sqrt();
                let u = [ld[0] / l, ld[1] / l, ld[2] / l];
                let d = (dir[0] * u[0] + dir[1] * u[1] + dir[2] * u[2]).clamp(-1.0, 1.0);
                let ang = d.acos();
                pull += 1.05 * (-(ang * ang) / (2.0 * 0.28 * 0.28)).exp();
            }
            mesh.geom.px[i] += dir[0] * pull;
            mesh.geom.py[i] += dir[1] * pull;
            mesh.geom.pz[i] += dir[2] * pull;
        }
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(55.0);
        assert!(marked > 12, "Multi-limb organic mesh must produce clean seam tree");
        let charts = assert_all_charts_are_disks(&mesh, "MultiLimbOrganic");
        assert!(charts <= 4, "Multi-limb organic mesh must NOT shatter into fragments, got {charts} islands");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0, "Organic mesh must have 0 non-cone hair stubs");
        let islands = uv::extract_uv_islands(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs);
        assert_eq!(islands.len(), charts);
        mesh.uv_unwrap_slim(25, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0, "Multi-limb organic unwrap must have 0 flipped triangles");
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.35, "Multi-limb organic unwrap must have low angle stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_prunes_isolated_noisy_creases_on_smooth_mesh() {
        let mut mesh = primitives::make_icosphere(1.0, 3);
        // Poke a single vertex slightly inward to create a localized noisy dihedral spike.
        mesh.geom.px[0] *= 0.86;
        mesh.geom.py[0] *= 0.86;
        mesh.geom.pz[0] *= 0.86;
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(35.0);
        assert!(marked > 8);
        let charts = assert_all_charts_are_disks(&mesh, "NoisySphere");
        assert!(charts <= 3, "Localized noisy crease must not shatter smooth sphere, got {charts} islands");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0, "Noisy dead-end stubs must be pruned");
        mesh.uv_unwrap_slim(15, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0);
    }

    #[test]
    fn autoseam_highres_subdiv4_multi_limb_organic_detects_limbs_and_keeps_clean_disks() {
        let mut mesh = primitives::make_icosphere(1.0, 4);
        let limb_dirs: [[f32; 3]; 4] = [
            [0.85, 0.52, 0.0],
            [-0.85, 0.52, 0.0],
            [0.55, -0.83, 0.1],
            [-0.55, -0.83, 0.1],
        ];
        for i in 0..mesh.geom.vertex_count() {
            let p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-5);
            let dir = [p[0] / len, p[1] / len, p[2] / len];
            let mut pull = 0.0f32;
            for ld in &limb_dirs {
                let l = (ld[0] * ld[0] + ld[1] * ld[1] + ld[2] * ld[2]).sqrt();
                let u = [ld[0] / l, ld[1] / l, ld[2] / l];
                let d = (dir[0] * u[0] + dir[1] * u[1] + dir[2] * u[2]).clamp(-1.0, 1.0);
                let ang = d.acos();
                pull += 1.15 * (-(ang * ang) / (2.0 * 0.26 * 0.26)).exp();
            }
            mesh.geom.px[i] += dir[0] * pull;
            mesh.geom.py[i] += dir[1] * pull;
            mesh.geom.pz[i] += dir[2] * pull;
        }
        mesh.set_mode(MeshMode::Edit);
        let marked = mesh.uv_auto_seams(55.0);
        assert!(marked > 24, "High-res subdiv-4 multi-limb mesh must receive full seam tree, got {marked}");
        let charts = assert_all_charts_are_disks(&mesh, "Subdiv4Organic");
        assert!(charts <= 4, "High-res organic mesh must stay 1..4 large islands, got {charts}");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0, "No stray dead-end hair stubs");
        mesh.uv_unwrap_slim(18, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0, "High-res organic unwrap must have 0 flipped tris");
        let stretch = mean_angle_stretch(&mesh);
        assert!(stretch < 0.35, "High-res organic unwrap must have low angle stretch, got {stretch:.3}");
    }

    #[test]
    fn autoseam_multi_hole_cylinder_bridges_all_boundary_loops_in_clean_disks() {
        // Subdivided planar grid with 3 interior holes punched out -> 4 boundary loops total!
        // Exercises single-pass multi-source Voronoi-Kruskal boundary bridging in uv_autoseam.
        let mut mesh = primitives::make_grid(4.0, 4.0, 16, 16);
        let hole_quads = [(3usize, 4usize), (8usize, 11usize), (12usize, 5usize)];
        let mut keep_tris = Vec::with_capacity(mesh.geom.tri_indices.len());
        for qy in 0..16usize {
            for qx in 0..16usize {
                if hole_quads.contains(&(qx, qy)) {
                    continue;
                }
                let q = qy * 16 + qx;
                for sub in 0..2usize {
                    let t = q * 2 + sub;
                    keep_tris.push(mesh.geom.tri_indices[t * 3]);
                    keep_tris.push(mesh.geom.tri_indices[t * 3 + 1]);
                    keep_tris.push(mesh.geom.tri_indices[t * 3 + 2]);
                }
            }
        }
        mesh.geom.tri_indices = keep_tris;
        mesh.geom.tri_to_face = (0..mesh.geom.tri_count() as u32).collect();
        mesh.geom.recompute_normals_full();
        mesh.topo = None;
        mesh.set_mode(MeshMode::Edit);

        let marked = mesh.uv_auto_seams(45.0);
        assert!(marked > 0, "Multi-hole cylinder must receive bridging seams");
        let charts = assert_all_charts_are_disks(&mesh, "MultiHoleCyl");
        assert!(charts >= 1 && charts <= 4, "Multi-hole cylinder should stay 1..4 clean disks, got {charts}");
        assert_eq!(count_non_cone_dead_ends(&mesh), 0, "Bridged multi-hole cylinder must have 0 dead-end stubs");
        mesh.uv_unwrap_slim(12, 0.02);
        assert_eq!(count_flipped_uvs(&mesh), 0, "Bridged multi-hole cylinder SLIM unwrap must have 0 flipped tris");
    }
}
