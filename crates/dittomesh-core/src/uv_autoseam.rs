//! Topology- & Distortion-Aware Auto-Seam Generator (`uv_autoseam.rs`).
//!
//! Four-stage pipeline operating natively on `HalfEdgeMesh` polygon faces & edges (never cutting
//! quad diagonals):
//! 1. **Sharp feature seams**: marks crisp creases above `angle_deg`, filtering isolated single-edge
//!    noise specks on smooth surfaces and pre-pruning non-cone stubs.
//! 2. **Topological disk-making**: computes exact seam-split Euler characteristic `chi = V - E + F`
//!    and boundary loop count per chart, then:
//!    - Connects multi-boundary charts (open cylinders, closed-cylinder side walls, washers) via
//!      shortest weighted geodesic bridges between distinct boundary loops.
//!    - Opens closed high-genus charts (tori, handles, mugs) via weighted Erickson–Whittlesey
//!      optimal homotopy generators (primal shortest-path tree + dual max-spanning tree).
//!    - Opens punctured high-genus charts via weighted dual max-spanning tree cut-graph pruning.
//!    - Opens closed genus-0 shells (spheres, sculpts) via hidden/concave-biased geodesic spine +
//!      high-Gaussian-curvature cone branch cuts.
//! 3. **Distortion / normal-cone refinement**: relieves un-cut interior high-curvature cones and
//!    cleanly bisects non-developable disk charts whose normals still wrap > 135° (`net_K > 2.25π`)
//!    along a shortest weighted interior path between antipodal boundary vertices.
//! 4. **Dead-end pruning**: strips degree-1 interior hair seams that do not end at a mesh boundary
//!    or genuine high-curvature cone tip, leaving clean, continuous artist-friendly cuts.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::f32::consts::{PI, TAU};

use crate::attr::AttributeStore;
use crate::geometry::GeometryStore;
use crate::topology::{HalfEdgeMesh, NONE};

const SHARP_KEEP_HARD_RAD: f32 = 75.0 * PI / 180.0;
const CONE_TIP_GAUSS_K: f32 = 0.45;
const PRUNE_CONE_KEEP_K: f32 = 0.35;
const CONE_RELIEF_GAUSS_K: f32 = 0.50;
const CONE_RELIEF_NORMAL_RAD: f32 = 115.0 * PI / 180.0;
const SPLIT_NORMAL_WRAP_RAD: f32 = 135.0 * PI / 180.0;
const SPLIT_NET_GAUSS_K: f32 = 2.25 * PI;
const MIN_SPLIT_FACES: usize = 12;
const MAX_TOPO_PASSES: usize = 16;
const MAX_DISTORTION_PASSES: usize = 4;
const MAX_CONE_BRANCHES: usize = 6;
const MAX_NOISY_SHARD_FACES: usize = 6;
const MAX_NOISY_SHARD_AREA_FRAC: f32 = 0.015;
const MIN_MESH_FACES_FOR_SHARD_FILTER: usize = 32;
const HARD_EDGE_PRESERVE_RAD: f32 = 80.0 * PI / 180.0;

struct MeshSeamData {
    face_verts: Vec<Vec<u32>>,
    face_edges: Vec<Vec<u32>>,
    face_normal: Vec<[f32; 3]>,
    face_area: Vec<f32>,
    edge_v0: Vec<u32>,
    edge_v1: Vec<u32>,
    edge_alive: Vec<bool>,
    edge_faces: Vec<[u32; 2]>,
    edge_face_cnt: Vec<u8>,
    edge_dihedral: Vec<f32>,
    edge_concave: Vec<bool>,
    edge_seam_cost: Vec<f32>,
    is_bnd_vert: Vec<bool>,
    vert_gauss_k: Vec<f32>,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

struct ChartTopo {
    faces: Vec<usize>,
    interior_edges: Vec<u32>,
    cut_edges: Vec<u32>,
    bnd_verts: HashSet<u32>,
    bnd_vert_loop: HashMap<u32, usize>,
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

/// Topology- and distortion-aware automatic UV seam generator.
pub fn uv_auto_seams(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, angle_deg: f32) -> u32 {
    let edge_slots = topo.total_edge_slots();
    if topo.live_face_count() == 0 || edge_slots == 0 {
        attrs.edge_seam.resize(edge_slots, false);
        attrs.edge_seam.clear_all();
        return 0;
    }

    let data = build_mesh_seam_data(geom, topo);
    if data.face_verts.is_empty() {
        attrs.edge_seam.resize(edge_slots, false);
        attrs.edge_seam.clear_all();
        return 0;
    }

    let mut is_seam = vec![false; edge_slots];

    // Stage 1: Crisp sharp feature seams (de-noised against isolated specks & micro-shards).
    mark_sharp_feature_seams(&data, angle_deg, &mut is_seam);
    dissolve_noisy_micro_shards(&data, &mut is_seam);
    prune_dead_end_seams(&data, &mut is_seam, true);

    // Stage 2: Topological disk-making (every chart -> chi == 1, b_loops == 1).
    for _pass in 0..MAX_TOPO_PASSES {
        let charts = extract_charts(&data, &is_seam);
        let mut made_cut = false;
        for chart_faces in &charts {
            let ct = analyze_chart_topo(&data, &is_seam, chart_faces);
            if ct.is_disk() {
                continue;
            }
            let cut = if ct.b_loops >= 2 {
                cut_bridge_between_boundary_loops(&data, &ct, &mut is_seam)
            } else if ct.b_loops == 0 && ct.chi_cut == 2 {
                cut_closed_genus0_shell(&data, &ct, &mut is_seam)
            } else if ct.b_loops == 0 && ct.chi_cut <= 0 {
                cut_closed_high_genus_ew(&data, &ct, &mut is_seam)
            } else {
                cut_punctured_high_genus_dual_mst(&data, &ct, &mut is_seam)
            };
            if cut {
                made_cut = true;
            }
        }
        if !made_cut {
            break;
        }
    }

    // Stage 3: Distortion / normal-cone chart refinement & clean bisection.
    for _pass in 0..MAX_DISTORTION_PASSES {
        let charts = extract_charts(&data, &is_seam);
        let mut made_cut = false;
        for chart_faces in &charts {
            if chart_faces.len() < MIN_SPLIT_FACES {
                continue;
            }
            let ct = analyze_chart_topo(&data, &is_seam, chart_faces);
            if !ct.is_disk() {
                continue;
            }
            if refine_high_distortion_disk(geom, &data, &ct, &mut is_seam) {
                made_cut = true;
            }
        }
        if !made_cut {
            break;
        }
    }

    // Stage 4: Final dead-end pruning (preserve boundary-anchored seams, loops, and cone tips).
    prune_dead_end_seams(&data, &mut is_seam, false);

    attrs.edge_seam.resize(edge_slots, false);
    attrs.edge_seam.clear_all();
    let mut marked = 0u32;
    for (e, &s) in is_seam.iter().enumerate() {
        if s && data.edge_alive[e] {
            attrs.edge_seam.set(e, true);
            marked += 1;
        }
    }
    marked
}

fn build_mesh_seam_data(geom: &GeometryStore, topo: &HalfEdgeMesh) -> MeshSeamData {
    let vc = geom.vertex_count();
    let edge_slots = topo.total_edge_slots();
    let nf = topo.live_face_count();

    let mut face_verts = Vec::with_capacity(nf);
    let mut face_edges = Vec::with_capacity(nf);
    let mut face_normal = Vec::with_capacity(nf);
    let mut face_area = Vec::with_capacity(nf);
    let mut face_centroid = Vec::with_capacity(nf);

    let mut edge_faces = vec![[NONE, NONE]; edge_slots];
    let mut edge_face_cnt = vec![0u8; edge_slots];
    let mut vert_angle_sum = vec![0.0f32; vc];
    let (mut bmin, mut bmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

    for f in topo.face_alive.iter_ones() {
        let start = topo.face_first_he[f as usize];
        if start == NONE {
            continue;
        }
        let mut vs = Vec::with_capacity(4);
        let mut es = Vec::with_capacity(4);
        let mut h = start;
        let mut guard = 0usize;
        loop {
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
        let lf = face_verts.len() as u32;
        let deg = vs.len();

        // Newell normal, centroid, area, and per-corner interior angles.
        let (mut nx, mut ny, mut nz) = (0.0f32, 0.0f32, 0.0f32);
        let (mut cx, mut cy, mut cz) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..deg {
            let a = vs[i] as usize;
            let b = vs[(i + 1) % deg] as usize;
            let prev = vs[(i + deg - 1) % deg] as usize;
            let pa = [geom.px[a], geom.py[a], geom.pz[a]];
            let pb = [geom.px[b], geom.py[b], geom.pz[b]];
            let pp = [geom.px[prev], geom.py[prev], geom.pz[prev]];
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

            let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let e2 = [pp[0] - pa[0], pp[1] - pa[1], pp[2] - pa[2]];
            let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
            let l2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
            if l1 > 1e-8 && l2 > 1e-8 {
                let cos_a = ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (l1 * l2)).clamp(-1.0, 1.0);
                vert_angle_sum[a] += cos_a.acos();
            }
        }
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
        let inv_n = if nlen > 1e-12 { 1.0 / nlen } else { 0.0 };
        let inv_d = 1.0 / deg as f32;
        face_normal.push([nx * inv_n, ny * inv_n, nz * inv_n]);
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
        face_verts.push(vs);
        face_edges.push(es);
    }

    let mut edge_v0 = vec![0u32; edge_slots];
    let mut edge_v1 = vec![0u32; edge_slots];
    let mut edge_alive = vec![false; edge_slots];
    let mut edge_dihedral = vec![0.0f32; edge_slots];
    let mut edge_concave = vec![false; edge_slots];
    let mut edge_seam_cost = vec![1.0f32; edge_slots];
    let mut is_bnd_vert = vec![false; vc];

    let span_y = (bmax[1] - bmin[1]).max(1e-4);
    let span_z = (bmax[2] - bmin[2]).max(1e-4);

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
        if edge_face_cnt[eu] == 1 {
            if (va as usize) < vc {
                is_bnd_vert[va as usize] = true;
            }
            if (vb as usize) < vc {
                is_bnd_vert[vb as usize] = true;
            }
        }
        let pa = [geom.px[va as usize], geom.py[va as usize], geom.pz[va as usize]];
        let pb = [geom.px[vb as usize], geom.py[vb as usize], geom.pz[vb as usize]];
        let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2))
            .sqrt()
            .max(1e-6);

        let mut dih = 0.0f32;
        let mut concave = false;
        if edge_face_cnt[eu] == 2 {
            let f0 = edge_faces[eu][0] as usize;
            let f1 = edge_faces[eu][1] as usize;
            let n0 = face_normal[f0];
            let n1 = face_normal[f1];
            let dot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(-1.0, 1.0);
            dih = dot.acos();
            let c0 = face_centroid[f0];
            let c1 = face_centroid[f1];
            let dc = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
            let side = dc[0] * n0[0] + dc[1] * n0[1] + dc[2] * n0[2];
            concave = side > 1e-4 * len && dih > 0.05;
        }
        edge_dihedral[eu] = dih;
        edge_concave[eu] = concave;

        // Lower cost = more desirable seam location (sharp creases, concave valleys, back/underside, shorter).
        let sharp_factor = 1.0 / (1.0 + 3.5 * (dih / (PI * 0.5)).min(2.0));
        let concave_factor = if concave { 0.60 } else { 1.0 };
        let mid_y = 0.5 * (pa[1] + pb[1]);
        let mid_z = 0.5 * (pa[2] + pb[2]);
        let z_norm = ((mid_z - bmin[2]) / span_z).clamp(0.0, 1.0);
        let y_norm = ((mid_y - bmin[1]) / span_y).clamp(0.0, 1.0);
        let hidden_factor = 0.72 + 0.52 * z_norm + 0.16 * y_norm;
        edge_seam_cost[eu] = (len * sharp_factor * concave_factor * hidden_factor).max(1e-6);
    }

    let mut vert_gauss_k = vec![0.0f32; vc];
    for v in 0..vc {
        if !is_bnd_vert[v] && vert_angle_sum[v] > 1e-5 {
            vert_gauss_k[v] = TAU - vert_angle_sum[v];
        }
    }

    MeshSeamData {
        face_verts,
        face_edges,
        face_normal,
        face_area,
        edge_v0,
        edge_v1,
        edge_alive,
        edge_faces,
        edge_face_cnt,
        edge_dihedral,
        edge_concave,
        edge_seam_cost,
        is_bnd_vert,
        vert_gauss_k,
        bmin,
        bmax,
    }
}

/// Stage 1: mark crisp dihedral crease edges above `angle_deg`, filtering isolated single-edge noise.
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
fn dissolve_noisy_micro_shards(data: &MeshSeamData, is_seam: &mut [bool]) {
    let nf = data.face_verts.len();
    if nf < MIN_MESH_FACES_FOR_SHARD_FILTER {
        return;
    }
    let total_area: f32 = data.face_area.iter().copied().sum();
    if total_area <= 1e-10 {
        return;
    }
    for _ in 0..3 {
        let charts = extract_charts(data, is_seam);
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
            let chart_set: HashSet<usize> = chart.iter().copied().collect();
            let mut border_seams = Vec::new();
            let mut max_dih = 0.0f32;
            for &lf in chart {
                for &e in &data.face_edges[lf] {
                    let eu = e as usize;
                    if is_seam[eu] && data.edge_face_cnt[eu] == 2 {
                        let f0 = data.edge_faces[eu][0] as usize;
                        let f1 = data.edge_faces[eu][1] as usize;
                        if !chart_set.contains(&f0) || !chart_set.contains(&f1) {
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

/// Partition live polygon faces into connected charts across interior non-seam manifold edges.
fn extract_charts(data: &MeshSeamData, is_seam: &[bool]) -> Vec<Vec<usize>> {
    let nf = data.face_verts.len();
    let mut visited = vec![false; nf];
    let mut charts = Vec::new();
    let mut q = VecDeque::new();

    for start in 0..nf {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        q.push_back(start);
        let mut chart = Vec::new();
        while let Some(lf) = q.pop_front() {
            chart.push(lf);
            for &e in &data.face_edges[lf] {
                let eu = e as usize;
                if is_seam[eu] || data.edge_face_cnt[eu] != 2 {
                    continue;
                }
                let f0 = data.edge_faces[eu][0] as usize;
                let f1 = data.edge_faces[eu][1] as usize;
                let nb = if f0 == lf { f1 } else { f0 };
                if nb < nf && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        charts.push(chart);
    }
    charts
}

/// Computes exact seam-split topology (`V_cut`, `E_cut`, `F_cut`, `chi_cut`, `b_loops`, and per-vertex boundary loop IDs).
fn analyze_chart_topo(data: &MeshSeamData, is_seam: &[bool], chart_faces: &[usize]) -> ChartTopo {
    let f_cnt = chart_faces.len();
    let mut local_face_of: HashMap<usize, usize> = HashMap::with_capacity(f_cnt * 2);
    let mut corner_offsets = Vec::with_capacity(f_cnt + 1);
    corner_offsets.push(0usize);
    for (ci, &lf) in chart_faces.iter().enumerate() {
        local_face_of.insert(lf, ci);
        corner_offsets.push(corner_offsets[ci] + data.face_verts[lf].len());
    }
    let total_corners = corner_offsets[f_cnt];

    let mut interior_set: HashSet<u32> = HashSet::with_capacity(f_cnt * 2);
    let mut cut_set: HashSet<u32> = HashSet::new();

    for &lf in chart_faces {
        for &e in &data.face_edges[lf] {
            let eu = e as usize;
            if !is_seam[eu] && data.edge_face_cnt[eu] == 2 {
                let f0 = data.edge_faces[eu][0] as usize;
                let f1 = data.edge_faces[eu][1] as usize;
                if local_face_of.contains_key(&f0) && local_face_of.contains_key(&f1) {
                    interior_set.insert(e);
                    continue;
                }
            }
            cut_set.insert(e);
        }
    }

    // Glue corners across every interior non-seam edge of the chart.
    let mut uf = UnionFind::new(total_corners);
    for &e in &interior_set {
        let eu = e as usize;
        let lf0 = data.edge_faces[eu][0] as usize;
        let lf1 = data.edge_faces[eu][1] as usize;
        let ci0 = local_face_of[&lf0];
        let ci1 = local_face_of[&lf1];
        let (va, vb) = (data.edge_v0[eu], data.edge_v1[eu]);
        let find_corner = |lf: usize, ci: usize, target: u32| -> Option<usize> {
            data.face_verts[lf]
                .iter()
                .position(|&v| v == target)
                .map(|k| corner_offsets[ci] + k)
        };
        if let (Some(c0a), Some(c1a)) = (find_corner(lf0, ci0, va), find_corner(lf1, ci1, va)) {
            uf.union(c0a, c1a);
        }
        if let (Some(c0b), Some(c1b)) = (find_corner(lf0, ci0, vb), find_corner(lf1, ci1, vb)) {
            uf.union(c0b, c1b);
        }
    }

    let mut root_set: HashSet<usize> = HashSet::with_capacity(total_corners);
    for c in 0..total_corners {
        root_set.insert(uf.find(c));
    }
    let v_cut = root_set.len();

    // Collect directed boundary half-edges `(root_a -> root_b, v3d_a, v3d_b)` around the cut chart.
    let mut bnd_he: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut bnd_out: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut bnd_verts: HashSet<u32> = HashSet::new();

    for (ci, &lf) in chart_faces.iter().enumerate() {
        let vs = &data.face_verts[lf];
        let es = &data.face_edges[lf];
        let deg = vs.len();
        let base = corner_offsets[ci];
        for k in 0..deg {
            let e = es[k];
            if !interior_set.contains(&e) {
                let nk = (k + 1) % deg;
                let ra = uf.find(base + k);
                let rb = uf.find(base + nk);
                let idx = bnd_he.len();
                bnd_he.push((ra, rb, vs[k], vs[nk]));
                bnd_out.entry(ra).or_default().push(idx);
                bnd_verts.insert(vs[k]);
                bnd_verts.insert(vs[nk]);
            }
        }
    }

    let e_cut = interior_set.len() + bnd_he.len();
    let chi_cut = v_cut as isize - e_cut as isize + f_cnt as isize;

    // Count distinct boundary cycles and assign loop IDs to boundary 3D vertices.
    let mut he_visited = vec![false; bnd_he.len()];
    let mut b_loops = 0usize;
    let mut bnd_vert_loop: HashMap<u32, usize> = HashMap::with_capacity(bnd_verts.len());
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
            let next_opt = bnd_out
                .get(&rb)
                .and_then(|outs| outs.iter().copied().find(|&ni| !he_visited[ni]));
            match next_opt {
                Some(ni) => cur = ni,
                None => break,
            }
        }
    }

    let mut interior_edges: Vec<u32> = interior_set.into_iter().collect();
    interior_edges.sort_unstable();
    let mut cut_edges: Vec<u32> = cut_set.into_iter().collect();
    cut_edges.sort_unstable();

    ChartTopo {
        faces: chart_faces.to_vec(),
        interior_edges,
        cut_edges,
        bnd_verts,
        bnd_vert_loop,
        chi_cut,
        b_loops,
    }
}

fn build_vertex_adj_from_edges(data: &MeshSeamData, edges: &[u32]) -> HashMap<u32, Vec<(u32, u32, f32)>> {
    let mut adj: HashMap<u32, Vec<(u32, u32, f32)>> = HashMap::with_capacity(edges.len());
    for &e in edges {
        let eu = e as usize;
        let a = data.edge_v0[eu];
        let b = data.edge_v1[eu];
        let w = data.edge_seam_cost[eu];
        adj.entry(a).or_default().push((b, e, w));
        adj.entry(b).or_default().push((a, e, w));
    }
    adj
}

fn run_dijkstra(
    adj: &HashMap<u32, Vec<(u32, u32, f32)>>,
    seeds: &[u32],
    forbidden: Option<&HashSet<u32>>,
    allowed_endpoints: Option<(u32, u32)>,
) -> (u32, HashMap<u32, f32>, HashMap<u32, (u32, u32)>) {
    let mut dist: HashMap<u32, f32> = HashMap::with_capacity(adj.len());
    let mut prev: HashMap<u32, (u32, u32)> = HashMap::with_capacity(adj.len());
    let mut heap = BinaryHeap::new();
    for &s in seeds {
        dist.insert(s, 0.0);
        heap.push(DijkNode { dist: 0.0, v: s });
    }
    let mut farthest = seeds.first().copied().unwrap_or(0);
    let mut max_d = -1.0f32;
    while let Some(DijkNode { dist: d, v }) = heap.pop() {
        if d > *dist.get(&v).unwrap_or(&f32::INFINITY) {
            continue;
        }
        if d > max_d {
            max_d = d;
            farthest = v;
        }
        if let Some(nbs) = adj.get(&v) {
            for &(nb, e, w) in nbs {
                if let Some(forb) = forbidden {
                    let is_allowed_end = allowed_endpoints.is_some_and(|(a, b)| nb == a || nb == b);
                    if !is_allowed_end && forb.contains(&nb) {
                        continue;
                    }
                }
                let nd = d + w;
                if nd < *dist.get(&nb).unwrap_or(&f32::INFINITY) {
                    dist.insert(nb, nd);
                    prev.insert(nb, (v, e));
                    heap.push(DijkNode { dist: nd, v: nb });
                }
            }
        }
    }
    (farthest, dist, prev)
}

/// Stage 2B: connect boundary loop 0 to the nearest distinct boundary loop via shortest weighted interior path.
fn cut_bridge_between_boundary_loops(data: &MeshSeamData, ct: &ChartTopo, is_seam: &mut [bool]) -> bool {
    let adj = build_vertex_adj_from_edges(data, &ct.interior_edges);
    let seeds: Vec<u32> = ct
        .bnd_vert_loop
        .iter()
        .filter(|&(_, &lid)| lid == 0)
        .map(|(&v, _)| v)
        .collect();
    if seeds.is_empty() {
        return false;
    }

    let mut dist: HashMap<u32, f32> = HashMap::with_capacity(adj.len());
    let mut prev: HashMap<u32, (u32, u32)> = HashMap::with_capacity(adj.len());
    let mut heap = BinaryHeap::new();
    for &s in &seeds {
        dist.insert(s, 0.0);
        heap.push(DijkNode { dist: 0.0, v: s });
    }

    let mut target: Option<u32> = None;
    while let Some(DijkNode { dist: d, v }) = heap.pop() {
        if d > *dist.get(&v).unwrap_or(&f32::INFINITY) {
            continue;
        }
        if let Some(&lid) = ct.bnd_vert_loop.get(&v) {
            if lid != 0 {
                target = Some(v);
                break;
            }
        }
        if let Some(nbs) = adj.get(&v) {
            for &(nb, e, w) in nbs {
                let nd = d + w;
                if nd < *dist.get(&nb).unwrap_or(&f32::INFINITY) {
                    dist.insert(nb, nd);
                    prev.insert(nb, (v, e));
                    heap.push(DijkNode { dist: nd, v: nb });
                }
            }
        }
    }

    let Some(mut cur) = target else { return false };
    let mut cut_any = false;
    let mut guard = 0usize;
    while let Some(&(p, e)) = prev.get(&cur) {
        if !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
        cur = p;
        guard += 1;
        if guard > ct.interior_edges.len() + 2 {
            break;
        }
    }
    cut_any
}

/// Stage 2A: open a closed genus-0 shell with a hidden/concave-biased geodesic spine + high-curvature cone branches.
fn cut_closed_genus0_shell(data: &MeshSeamData, ct: &ChartTopo, is_seam: &mut [bool]) -> bool {
    let adj = build_vertex_adj_from_edges(data, &ct.interior_edges);
    if adj.is_empty() {
        return false;
    }

    // Pick seed vertex on the back/underside (-Z / -Y) with preference for concave/creased vertices.
    let Some(&first_seed) = adj.keys().next() else {
        return false;
    };
    let mut best_seed = first_seed;
    let mut best_score = f32::INFINITY;
    for &v in adj.keys() {
        let mut avg_cost = 0.0f32;
        let mut cnt = 0u32;
        if let Some(nbs) = adj.get(&v) {
            for &(_, e, _) in nbs {
                avg_cost += data.edge_seam_cost[e as usize];
                cnt += 1;
            }
        }
        let s = if cnt > 0 { avg_cost / cnt as f32 } else { f32::INFINITY };
        if s < best_score {
            best_score = s;
            best_seed = v;
        }
    }

    let (pole_a, _, _) = run_dijkstra(&adj, &[best_seed], None, None);
    let (pole_b, _, prev) = run_dijkstra(&adj, &[pole_a], None, None);

    let mut seam_verts = Vec::new();
    let mut cut_any = false;
    let mut cur = pole_b;
    let mut guard = 0usize;
    while cur != pole_a && guard <= adj.len() + 2 {
        seam_verts.push(cur);
        let Some(&(p, e)) = prev.get(&cur) else { break };
        if !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
        cur = p;
        guard += 1;
    }
    seam_verts.push(pole_a);

    // Graft prominent positive Gaussian-curvature cone tips (limbs, ears, snout, fins) into the seam tree.
    let diag = ((data.bmax[0] - data.bmin[0]).powi(2)
        + (data.bmax[1] - data.bmin[1]).powi(2)
        + (data.bmax[2] - data.bmin[2]).powi(2))
        .sqrt()
        .max(1e-4);
    let min_cone_dist = diag * 0.26;
    for _ in 0..MAX_CONE_BRANCHES {
        let (_, dist_to_seam, prev_to_seam) = run_dijkstra(&adj, &seam_verts, None, None);
        let mut best_tip: Option<(u32, f32)> = None;
        for &v in adj.keys() {
            let gk = data.vert_gauss_k[v as usize];
            if gk < CONE_TIP_GAUSS_K {
                continue;
            }
            let d = dist_to_seam.get(&v).copied().unwrap_or(0.0);
            if d < min_cone_dist {
                continue;
            }
            let score = gk * d;
            if best_tip.is_none_or(|(_, bs)| score > bs) {
                best_tip = Some((v, score));
            }
        }
        let Some((tip, _)) = best_tip else { break };
        let mut c = tip;
        let mut g = 0usize;
        while g <= adj.len() + 2 {
            seam_verts.push(c);
            let Some(&(p, e)) = prev_to_seam.get(&c) else { break };
            if !is_seam[e as usize] {
                is_seam[e as usize] = true;
                cut_any = true;
            }
            if dist_to_seam.get(&p).copied().unwrap_or(1.0) <= 1e-6 {
                break;
            }
            c = p;
            g += 1;
        }
    }
    cut_any
}

/// Stage 2C: Weighted Erickson–Whittlesey optimal homotopy basis for closed high-genus surfaces (e.g. torus, handles).
/// Produces exact minimal geodesically straight handle + tunnel seam loops biased toward concave/hidden edges.
fn cut_closed_high_genus_ew(data: &MeshSeamData, ct: &ChartTopo, is_seam: &mut [bool]) -> bool {
    let adj = build_vertex_adj_from_edges(data, &ct.interior_edges);
    if adj.is_empty() {
        return false;
    }

    // Root `r` on the most concave / hidden vertex (e.g. inner equator at -Z on a torus).
    let Some(&first_root) = adj.keys().next() else {
        return false;
    };
    let mut root = first_root;
    let mut best_root_score = f32::INFINITY;
    for &v in adj.keys() {
        if let Some(nbs) = adj.get(&v) {
            let mut sum = 0.0f32;
            let mut concave_bonus = 1.0f32;
            for &(_, e, w) in nbs {
                sum += w;
                if data.edge_concave[e as usize] {
                    concave_bonus = 0.5;
                }
            }
            let sc = (sum / nbs.len().max(1) as f32) * concave_bonus;
            if sc < best_root_score {
                best_root_score = sc;
                root = v;
            }
        }
    }

    let (_, dist_primal, prev_primal) = run_dijkstra(&adj, &[root], None, None);
    let mut primal_tree_edges: HashSet<u32> = HashSet::with_capacity(prev_primal.len());
    for &(_, e) in prev_primal.values() {
        primal_tree_edges.insert(e);
    }

    // Map global face index -> local chart face index for dual union-find.
    let mut local_face: HashMap<usize, usize> = HashMap::with_capacity(ct.faces.len() * 2);
    for (ci, &lf) in ct.faces.iter().enumerate() {
        local_face.insert(lf, ci);
    }

    // Candidate edges for dual spanning tree T* are all chart edges NOT in T_primal.
    // Sort by DESCENDING fundamental-loop weight so T* keeps the longest/front-most loops uncut,
    // leaving the shortest/most-hidden `2g` generator loops in the cut graph!
    let mut dual_cands: Vec<(f32, u32)> = Vec::with_capacity(ct.interior_edges.len());
    for &e in &ct.interior_edges {
        if primal_tree_edges.contains(&e) {
            continue;
        }
        let eu = e as usize;
        let du = dist_primal.get(&data.edge_v0[eu]).copied().unwrap_or(0.0);
        let dv = dist_primal.get(&data.edge_v1[eu]).copied().unwrap_or(0.0);
        let loop_weight = du + data.edge_seam_cost[eu] + dv;
        dual_cands.push((loop_weight, e));
    }
    dual_cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut dual_uf = UnionFind::new(ct.faces.len());
    let mut dual_tree_edges: HashSet<u32> = HashSet::with_capacity(ct.faces.len());
    for &(_, e) in &dual_cands {
        let eu = e as usize;
        let f0 = data.edge_faces[eu][0] as usize;
        let f1 = data.edge_faces[eu][1] as usize;
        if let (Some(&c0), Some(&c1)) = (local_face.get(&f0), local_face.get(&f1)) {
            if dual_uf.union(c0, c1) {
                dual_tree_edges.insert(e);
            }
        }
    }

    // Build complementary cut graph `G_cut = E \ T*` and iteratively prune degree-1 leaves.
    let mut cut_adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for &e in &ct.interior_edges {
        if !dual_tree_edges.contains(&e) {
            let u = data.edge_v0[e as usize];
            let v = data.edge_v1[e as usize];
            cut_adj.entry(u).or_default().push((v, e));
            cut_adj.entry(v).or_default().push((u, e));
        }
    }
    prune_cut_graph_leaves(&mut cut_adj, None);

    let mut cut_any = false;
    for nbs in cut_adj.values() {
        for &(_, e) in nbs {
            if !is_seam[e as usize] {
                is_seam[e as usize] = true;
                cut_any = true;
            }
        }
    }
    cut_any
}

/// Stage 2D: Weighted dual Maximum Spanning Tree cut-graph pruning for punctured high-genus charts (`b_loops == 1, chi <= 0`).
fn cut_punctured_high_genus_dual_mst(data: &MeshSeamData, ct: &ChartTopo, is_seam: &mut [bool]) -> bool {
    let mut local_face: HashMap<usize, usize> = HashMap::with_capacity(ct.faces.len() * 2);
    for (ci, &lf) in ct.faces.iter().enumerate() {
        local_face.insert(lf, ci);
    }

    // Sort interior edges by DESCENDING seam_cost so T* keeps front/smooth edges uncut.
    let mut dual_cands: Vec<(f32, u32)> = ct
        .interior_edges
        .iter()
        .map(|&e| (data.edge_seam_cost[e as usize], e))
        .collect();
    dual_cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut dual_uf = UnionFind::new(ct.faces.len());
    let mut dual_tree_edges: HashSet<u32> = HashSet::with_capacity(ct.faces.len());
    for &(_, e) in &dual_cands {
        let eu = e as usize;
        let f0 = data.edge_faces[eu][0] as usize;
        let f1 = data.edge_faces[eu][1] as usize;
        if let (Some(&c0), Some(&c1)) = (local_face.get(&f0), local_face.get(&f1)) {
            if dual_uf.union(c0, c1) {
                dual_tree_edges.insert(e);
            }
        }
    }

    let mut cut_adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for &e in &ct.cut_edges {
        let u = data.edge_v0[e as usize];
        let v = data.edge_v1[e as usize];
        cut_adj.entry(u).or_default().push((v, e));
        cut_adj.entry(v).or_default().push((u, e));
    }
    for &e in &ct.interior_edges {
        if !dual_tree_edges.contains(&e) {
            let u = data.edge_v0[e as usize];
            let v = data.edge_v1[e as usize];
            cut_adj.entry(u).or_default().push((v, e));
            cut_adj.entry(v).or_default().push((u, e));
        }
    }

    let cut_set: HashSet<u32> = ct.cut_edges.iter().copied().collect();
    prune_cut_graph_leaves(&mut cut_adj, Some(&cut_set));

    let mut cut_any = false;
    for nbs in cut_adj.values() {
        for &(_, e) in nbs {
            if !cut_set.contains(&e) && !is_seam[e as usize] {
                is_seam[e as usize] = true;
                cut_any = true;
            }
        }
    }
    cut_any
}

fn prune_cut_graph_leaves(cut_adj: &mut HashMap<u32, Vec<(u32, u32)>>, protected_edges: Option<&HashSet<u32>>) {
    let mut leaf_q: Vec<u32> = cut_adj
        .iter()
        .filter(|(_, nbs)| nbs.len() == 1)
        .map(|(&v, _)| v)
        .collect();
    while let Some(leaf) = leaf_q.pop() {
        let nb_info = cut_adj.get(&leaf).and_then(|nbs| {
            if nbs.len() == 1 {
                Some(nbs[0])
            } else {
                None
            }
        });
        let Some((nb, e)) = nb_info else { continue };
        if protected_edges.is_some_and(|p| p.contains(&e)) {
            continue;
        }
        cut_adj.remove(&leaf);
        if let Some(nnbs) = cut_adj.get_mut(&nb) {
            nnbs.retain(|&(v, edge)| !(v == leaf && edge == e));
            if nnbs.len() == 1 {
                leaf_q.push(nb);
            }
        }
    }
}

/// Stage 3: Check a topological disk for excessive normal wrap + non-developable Gaussian curvature;
/// relieve prominent interior curvature cones first, or cleanly bisect along a shortest weighted
/// interior path between antipodal boundary vertices.
fn refine_high_distortion_disk(
    geom: &GeometryStore,
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &mut [bool],
) -> bool {
    let mut total_area = 0.0f32;
    let mut avg_n = [0.0f32; 3];
    for &lf in &ct.faces {
        let a = data.face_area[lf].max(1e-8);
        let n = data.face_normal[lf];
        total_area += a;
        avg_n[0] += n[0] * a;
        avg_n[1] += n[1] * a;
        avg_n[2] += n[2] * a;
    }
    if total_area <= 1e-10 {
        return false;
    }
    let avg_len = (avg_n[0] * avg_n[0] + avg_n[1] * avg_n[1] + avg_n[2] * avg_n[2]).sqrt();
    let r_bar = avg_len / total_area;
    let theta_95 = if r_bar > 0.05 {
        let mean_n = [avg_n[0] / avg_len, avg_n[1] / avg_len, avg_n[2] / avg_len];
        let mut angles: Vec<(f32, f32)> = ct
            .faces
            .iter()
            .map(|&lf| {
                let n = data.face_normal[lf];
                let d = (n[0] * mean_n[0] + n[1] * mean_n[1] + n[2] * mean_n[2]).clamp(-1.0, 1.0);
                (d.acos(), data.face_area[lf].max(1e-8))
            })
            .collect();
        angles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let target = total_area * 0.95;
        let mut acc = 0.0f32;
        let mut t95 = angles.last().map(|x| x.0).unwrap_or(0.0);
        for (ang, a) in angles {
            acc += a;
            if acc >= target {
                t95 = ang;
                break;
            }
        }
        t95
    } else {
        PI
    };

    if theta_95 <= CONE_RELIEF_NORMAL_RAD {
        return false;
    }

    // Collect interior vertices and compute total interior net Gaussian curvature (zero for cylinders/developables!).
    let mut interior_verts: HashSet<u32> = HashSet::with_capacity(ct.faces.len());
    let (mut cmin, mut cmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for &lf in &ct.faces {
        for &v in &data.face_verts[lf] {
            let vi = v as usize;
            let p = [geom.px[vi], geom.py[vi], geom.pz[vi]];
            for ax in 0..3 {
                cmin[ax] = cmin[ax].min(p[ax]);
                cmax[ax] = cmax[ax].max(p[ax]);
            }
            if !ct.bnd_verts.contains(&v) {
                interior_verts.insert(v);
            }
        }
    }
    if interior_verts.is_empty() {
        return false;
    }

    let mut net_k = 0.0f32;
    for &v in &interior_verts {
        net_k += data.vert_gauss_k[v as usize];
    }

    let adj = build_vertex_adj_from_edges(data, &ct.interior_edges);
    let chart_diag = ((cmax[0] - cmin[0]).powi(2) + (cmax[1] - cmin[1]).powi(2) + (cmax[2] - cmin[2]).powi(2))
        .sqrt()
        .max(1e-4);

    // 3A: Relieve any pronounced interior Gaussian-curvature cone tip far from the boundary first (keeps 1 island!).
    let bnd_vec: Vec<u32> = ct.bnd_verts.iter().copied().collect();
    if !bnd_vec.is_empty() {
        let (_, dist_bnd, prev_bnd) = run_dijkstra(&adj, &bnd_vec, None, None);
        let mut best_cone: Option<(u32, f32)> = None;
        for &v in &interior_verts {
            let gk = data.vert_gauss_k[v as usize];
            if gk < CONE_RELIEF_GAUSS_K {
                continue;
            }
            let d = dist_bnd.get(&v).copied().unwrap_or(0.0);
            if d < chart_diag * 0.25 {
                continue;
            }
            let sc = gk * d;
            if best_cone.is_none_or(|(_, bs)| sc > bs) {
                best_cone = Some((v, sc));
            }
        }
        if let Some((tip, _)) = best_cone {
            let mut cur = tip;
            let mut cut_any = false;
            let mut g = 0usize;
            while let Some(&(p, e)) = prev_bnd.get(&cur) {
                if !is_seam[e as usize] {
                    is_seam[e as usize] = true;
                    cut_any = true;
                }
                if ct.bnd_verts.contains(&p) || g > adj.len() + 2 {
                    break;
                }
                cur = p;
                g += 1;
            }
            if cut_any {
                return true;
            }
        }
    }

    // 3B: If the disk STILL wraps > 135° with high non-developable positive Gaussian curvature
    // (e.g. closed sphere with a slit, deep bowl/cap > 220°), cleanly bisect it across antipodal boundary vertices.
    if theta_95 <= SPLIT_NORMAL_WRAP_RAD || net_k <= SPLIT_NET_GAUSS_K {
        return false;
    }

    let Some((b0, b1)) = pick_antipodal_boundary_pair(geom, data, ct, is_seam) else {
        return false;
    };
    if b0 == b1 {
        return false;
    }

    // Shortest weighted path through strictly interior vertices from `b0` to `b1`.
    let (_, _, prev) = run_dijkstra(&adj, &[b0], Some(&ct.bnd_verts), Some((b0, b1)));
    if !prev.contains_key(&b1) {
        return false;
    }
    let mut cur = b1;
    let mut cut_any = false;
    let mut g = 0usize;
    while cur != b0 && g <= adj.len() + 2 {
        let Some(&(p, e)) = prev.get(&cur) else { break };
        if !is_seam[e as usize] {
            is_seam[e as usize] = true;
            cut_any = true;
        }
        cur = p;
        g += 1;
    }
    cut_any
}

fn pick_antipodal_boundary_pair(
    geom: &GeometryStore,
    data: &MeshSeamData,
    ct: &ChartTopo,
    is_seam: &[bool],
) -> Option<(u32, u32)> {
    if ct.bnd_verts.len() < 2 {
        return None;
    }

    // If the chart boundary has exactly 2 degree-1 seam slit endpoints (e.g. a sphere's pole-to-pole spine),
    // connecting them completes a clean symmetric great-circle split into 2 hemispheres!
    let mut slit_deg: HashMap<u32, u32> = HashMap::new();
    for &e in &ct.cut_edges {
        if is_seam[e as usize] {
            *slit_deg.entry(data.edge_v0[e as usize]).or_insert(0) += 1;
            *slit_deg.entry(data.edge_v1[e as usize]).or_insert(0) += 1;
        }
    }
    let slit_tips: Vec<u32> = slit_deg
        .iter()
        .filter(|&(&v, &d)| d == 1 && !data.is_bnd_vert[v as usize])
        .map(|(&v, _)| v)
        .collect();
    if slit_tips.len() == 2 {
        return Some((slit_tips[0], slit_tips[1]));
    }

    // Otherwise 2-pass Euclidean farthest-point pair on the chart boundary.
    let dist2 = |a: u32, b: u32| -> f32 {
        let (ai, bi) = (a as usize, b as usize);
        let dx = geom.px[ai] - geom.px[bi];
        let dy = geom.py[ai] - geom.py[bi];
        let dz = geom.pz[ai] - geom.pz[bi];
        dx * dx + dy * dy + dz * dz
    };
    let seed = *ct.bnd_verts.iter().min()?;
    let b0 = *ct.bnd_verts.iter().max_by(|&&a, &&b| dist2(seed, a).total_cmp(&dist2(seed, b)))?;
    let b1 = *ct.bnd_verts.iter().max_by(|&&a, &&b| dist2(b0, a).total_cmp(&dist2(b0, b)))?;
    Some((b0, b1))
}

/// Stage 4 (and Stage 1 cleanup): prune degree-1 interior hair seams that do not terminate at a
/// mesh boundary or a genuine positive-Gaussian-curvature cone tip.
/// When `allow_empty_shell` is false (final pass), never prunes the last seam on an otherwise closed shell.
fn prune_dead_end_seams(data: &MeshSeamData, is_seam: &mut [bool], allow_empty_shell: bool) {
    let vc = data.is_bnd_vert.len();
    let mut adj: Vec<Vec<(u32, usize)>> = vec![Vec::new(); vc];
    for e in 0..is_seam.len() {
        if is_seam[e] && data.edge_alive[e] {
            let u = data.edge_v0[e] as usize;
            let v = data.edge_v1[e] as usize;
            adj[u].push((v as u32, e));
            adj[v].push((u as u32, e));
        }
    }

    let mut q: VecDeque<usize> = VecDeque::new();
    for v in 0..vc {
        if adj[v].len() == 1 {
            q.push_back(v);
        }
    }

    while let Some(v) = q.pop_front() {
        if adj[v].len() != 1 {
            continue;
        }
        if data.is_bnd_vert[v] {
            continue;
        }
        if data.vert_gauss_k[v] >= PRUNE_CONE_KEEP_K {
            continue;
        }
        let (nb_u32, e) = adj[v][0];
        let nb = nb_u32 as usize;
        // On final pass, do not remove the last isolated seam edge if the other endpoint is also degree-1
        // (prevents re-closing a closed genus-0 shell whose entire seam was a single slit without cone tips).
        if !allow_empty_shell && adj[nb].len() <= 1 && !data.is_bnd_vert[nb] {
            continue;
        }
        is_seam[e] = false;
        adj[v].clear();
        adj[nb].retain(|&(_, eid)| eid != e);
        if adj[nb].len() == 1 {
            q.push_back(nb);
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
            .filter(|&v| deg[v] == 1 && !data.is_bnd_vert[v] && data.vert_gauss_k[v] < PRUNE_CONE_KEEP_K)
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
}
