//! Splits a surface into the few pieces that unwrap well, with short and straight borders.
//!
//! A piece is unwrapped for trial. Where that stretches it too much, it is cut into the part that faces
//! one way and the part that faces the other. A minimum cut finds the border, so it is as short as it can
//! be, and prefers creases and valleys. Borders are then pulled straight along the edges of the mesh.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity, det_set_with_capacity};
use crate::geometry::GeometryStore;
use crate::pool::map_parts;
use crate::scene::Mesh;
use crate::uv_autoseam::{MeshSeamData, SeamScratch, extract_charts_of, open_into_disks};

/// What an edge of the border costs, against the area that ends up on the wrong side.
const BORDER_COST: f32 = 0.03;
/// The stretch a piece may have: the mean ratio of its two scales, and how far its scale is off.
const MAX_MEAN_ANISOTROPY: f32 = 1.35;
const MAX_MEAN_AREA_ERROR: f32 = 0.42;
/// The part of a piece that may be stretched to more than twice its size, or to less than half.
const MAX_BAD_SHARE: f32 = 0.06;
/// How much more a piece between marked seams may be stretched, so that it is left as it was marked.
const MARKED_SLACK: f32 = 1.5;
/// Below this part of what it was cut from, a piece is not cut any further.
const MIN_SPLIT_SHARE: f32 = 0.01;
/// The part of a piece that can stand on its own when the piece is cut.
const MIN_PART_SHARE: f32 = 0.05;
/// How many ways to cut a piece are tried out, and what each part and the length of the border count then.
const TRIED_WAYS: usize = 4;
const PART_COST: f32 = 0.05;
const SEAM_COST: f32 = 0.05;
/// A piece this small may be joined to its neighbour across a crease, unless the crease is sharper than this.
const SPECK_SHARE: f32 = 0.006;
const SPECK_CREASE: f32 = 1.4;
/// Pieces of more faces are planned on a copy of about `PLAN_SIZE` triangles.
const PLAN_FROM: usize = 6_000;
const PLAN_SIZE: usize = 3_000;
const MAX_DEPTH: usize = 6;
const TRIAL_STEPS: u32 = 6;

/// What a turn costs in the length of an edge, for a turn of 90 degrees.
const TURN_COST: f32 = 1.5;

/// The triangles of each face, and what they need to be unwrapped.
pub(crate) struct Charts<'a> {
    pub geom: &'a GeometryStore,
    pub data: &'a MeshSeamData,
    /// The triangles of face `f` are `tris[starts[f]..starts[f + 1]]`.
    starts: Vec<u32>,
    tris: Vec<u32>,
    total_area: f32,
}

#[derive(Debug, Clone, Copy)]
struct Stretch {
    anisotropy: f32,
    area_error: f32,
    bad: f32,
    folded: u32,
    folded_share: f32,
}

/// Maximum folded area share allowed in `is_within` so a single degenerate sliver does not shatter a chart.
const MAX_FOLDED_SHARE: f32 = 0.005;

impl Stretch {
    fn cost(self) -> f32 {
        let fold_penalty = 4.0 * self.folded_share + if self.folded > 0 { 1.0 } else { 0.0 };
        self.anisotropy - 1.0 + 0.5 * self.area_error + 2.0 * self.bad + fold_penalty
    }

    fn is_fine(self) -> bool {
        self.is_within(1.0)
    }

    /// Whether it stays below the limits, which may be `slack` times as far away.
    fn is_within(self, slack: f32) -> bool {
        self.folded_share <= MAX_FOLDED_SHARE * slack
            && self.anisotropy - 1.0 <= (MAX_MEAN_ANISOTROPY - 1.0) * slack
            && self.area_error <= MAX_MEAN_AREA_ERROR * slack
            && self.bad <= MAX_BAD_SHARE * slack
    }
}

impl<'a> Charts<'a> {
    pub fn new(geom: &'a GeometryStore, data: &'a MeshSeamData) -> Self {
        let faces = data.face_count();
        if geom.tri_to_face.is_empty() {
            let tc = geom.tri_count().min(faces);
            let mut starts = Vec::with_capacity(faces + 1);
            for f in 0..=tc {
                starts.push(f as u32);
            }
            starts.resize(faces + 1, tc as u32);
            let tris: Vec<u32> = (0..tc as u32).collect();
            return Self { geom, data, starts, tris, total_area: data.face_area.iter().sum() };
        }
        let max_fid = data.face_ids.iter().copied().max().unwrap_or(0) as usize;
        let use_dense = max_fid <= faces.saturating_mul(4).max(1024);
        let (dense_local, sparse_local) = if use_dense {
            let mut table = vec![u32::MAX; max_fid + 1];
            for (at, &id) in data.face_ids.iter().enumerate() {
                table[id as usize] = at as u32;
            }
            (table, DetHashMap::default())
        } else {
            let mut m = det_map_with_capacity(data.face_ids.len());
            m.extend(data.face_ids.iter().enumerate().map(|(at, &id)| (id, at as u32)));
            (Vec::new(), m)
        };
        let owners: Vec<u32> = (0..geom.tri_count())
            .map(|t| match geom.tri_to_face.get(t) {
                Some(&id) if use_dense => dense_local.get(id as usize).copied().unwrap_or(u32::MAX),
                Some(id) => sparse_local.get(id).copied().unwrap_or(u32::MAX),
                None if t < faces => t as u32,
                None => u32::MAX,
            })
            .collect();
        let mut starts = vec![0u32; faces + 1];
        for &face in &owners {
            if face != u32::MAX {
                starts[face as usize + 1] += 1;
            }
        }
        for f in 0..faces {
            starts[f + 1] += starts[f];
        }
        let mut next = starts.clone();
        let mut tris = vec![0u32; starts[faces] as usize];
        for (t, &face) in owners.iter().enumerate() {
            if face != u32::MAX {
                tris[next[face as usize] as usize] = t as u32;
                next[face as usize] += 1;
            }
        }
        Self { geom, data, starts, tris, total_area: data.face_area.iter().sum() }
    }

    fn area(&self, faces: &[usize]) -> f32 {
        faces.iter().map(|&f| self.data.face_area[f]).sum()
    }

    /// Cuts every piece that would unwrap badly, and opens the others into disks. The seams that are `kept` are
    /// there already, and mark out pieces that are only cut if they need it badly.
    pub fn cut(&self, is_seam: &mut [bool], kept: &[bool], scratch: &mut SeamScratch) {
        let all: Vec<usize> = (0..self.data.face_count()).collect();
        let is_marked = |faces: &[usize]| faces.iter().any(|&f| self.data.face_edges_slice(f).iter().any(|&e| kept[e as usize]));
        let mut open: Vec<(Vec<usize>, usize, f32)> = extract_charts_of(self.data, is_seam, &all, scratch)
            .into_iter()
            .map(|faces| {
                let whole = self.area(&faces);
                (faces, 0, whole)
            })
            .collect();
        while let Some((faces, depth, whole)) = open.pop() {
            if faces.len() > PLAN_FROM {
                let parts = self.split_by_plan(&faces, is_seam, scratch);
                if parts.len() < 2 || depth >= MAX_DEPTH {
                    for part in parts {
                        open_into_disks(self.data, &part, is_seam, scratch);
                    }
                } else {
                    // The border may have come out otherwise than planned, so each part is looked at again.
                    open.extend(parts.into_iter().map(|part| (part, depth + 1, whole)));
                }
                continue;
            }
            let before = self.inner_seams(&faces, is_seam, scratch);
            let closed = open_into_disks(self.data, &faces, is_seam, scratch);
            let slack = if depth == 0 && is_marked(&faces) { MARKED_SLACK } else { 1.0 };
            let small = faces.len() < 8 || self.area(&faces) < whole * MIN_SPLIT_SHARE;
            if small || depth >= MAX_DEPTH || (!closed && self.stretch(&faces, is_seam).is_none_or(|stretch| stretch.is_within(slack))) {
                continue;
            }
            let opened = self.inner_seams(&faces, is_seam, scratch);
            set(is_seam, &opened, false);
            set(is_seam, &before, true);
            let Some(border) = self.split(&faces, is_seam, scratch) else {
                set(is_seam, &opened, true);
                continue;
            };
            set(is_seam, &border, true);
            open.extend(extract_charts_of(self.data, is_seam, &faces, scratch).into_iter().map(|part| (part, depth + 1, whole)));
        }
    }

    /// Cuts a dense piece the way a coarse copy of it is best cut, and gives back its parts.
    fn split_by_plan(&self, faces: &[usize], is_seam: &mut [bool], scratch: &mut SeamScratch) -> Vec<Vec<usize>> {
        let whole = vec![faces.to_vec()];
        let mut coarse = self.copy_of(faces);
        let ratio = PLAN_SIZE as f32 / coarse.geom.tri_count().max(1) as f32;
        coarse.decimate_qem(ratio, true);
        coarse.topo = None;
        coarse.ensure_topology();
        let Some(topo) = coarse.topo.as_ref() else { return whole };
        let data = crate::uv_autoseam::build_mesh_seam_data(&coarse.geom, topo);
        // A copy that would not get coarse is no use, and planning on it would never end.
        if data.face_count() < 8 || data.face_count() > PLAN_FROM {
            return whole;
        }
        let plan = Charts::new(&coarse.geom, &data);
        let edges = data.edge_alive.len();
        let mut planned = vec![false; edges];
        let mut coarse_scratch = SeamScratch::new(data.face_count(), edges, data.is_bnd_vert.len());
        let none = vec![false; edges];
        plan.cut(&mut planned, &none, &mut coarse_scratch);
        plan.join(&mut planned, &none, &none, &mut coarse_scratch);
        let all: Vec<usize> = (0..data.face_count()).collect();
        let pieces = extract_charts_of(&data, &planned, &all, &mut coarse_scratch);
        if pieces.len() < 2 {
            return whole;
        }
        let mut piece_of = vec![0u32; data.face_count()];
        for (id, piece) in pieces.iter().enumerate() {
            piece.iter().for_each(|&f| piece_of[f] = id as u32);
        }

        let graph = FaceGraph::new(self.data, faces, scratch);
        let found = NearestFace::new(&data);
        let mut label = map_parts(faces.len(), 2_048, |range| {
            range.map(|at| piece_of[found.of(self.data.face_centroid[faces[at]], self.data.face_normal[faces[at]])]).collect()
        });
        let areas: Vec<f32> = faces.iter().map(|&f| self.data.face_area[f]).collect();
        graph.absorb_strays(&areas, &mut label);
        // How many faces of the dense piece lie along one of the coarse copy.
        let finer = (faces.len() as f32 / data.face_count() as f32).sqrt().max(1.0);
        graph.tighten(&mut label, finer);
        graph.absorb_strays(&areas, &mut label);
        graph.mark_borders(&label, is_seam);
        extract_charts_of(self.data, is_seam, faces, scratch)
    }

    /// Cuts every piece into parts that each face one of the six main ways.
    pub fn cut_by_facing(&self, is_seam: &mut [bool], scratch: &mut SeamScratch) {
        let all: Vec<usize> = (0..self.data.face_count()).collect();
        for faces in extract_charts_of(self.data, is_seam, &all, scratch) {
            let graph = FaceGraph::new(self.data, &faces, scratch);
            let mut label: Vec<u32> = faces.iter().map(|&f| main_way(self.data.face_normal[f])).collect();
            let areas: Vec<f32> = faces.iter().map(|&f| self.data.face_area[f]).collect();
            graph.absorb_strays(&areas, &mut label);
            graph.tighten(&mut label, (faces.len() as f32 / PLAN_SIZE as f32).sqrt().max(1.0));
            graph.absorb_strays(&areas, &mut label);
            graph.mark_borders(&label, is_seam);
        }
    }

    /// These faces as a mesh of their own.
    fn copy_of(&self, faces: &[usize]) -> Mesh {
        let geom = self.geom;
        let mut remap = vec![u32::MAX; geom.vertex_count()];
        let mut points = Vec::with_capacity(faces.len() * 3);
        let mut corners = Vec::with_capacity(faces.len() * 6);
        for &f in faces {
            for &t in &self.tris[self.starts[f] as usize..self.starts[f + 1] as usize] {
                for &v in &geom.tri_indices[t as usize * 3..t as usize * 3 + 3] {
                    let vu = v as usize;
                    let mapped = remap[vu];
                    let dst = if mapped != u32::MAX {
                        mapped
                    } else {
                        let id = (points.len() / 3) as u32;
                        points.extend([geom.px[vu], geom.py[vu], geom.pz[vu]]);
                        remap[vu] = id;
                        id
                    };
                    corners.push(dst);
                }
            }
        }
        Mesh::from_triangles("plan", &points, &corners)
    }

    /// The seams that have this piece on both of their sides, or on the only one they have.
    fn inner_seams(&self, faces: &[usize], is_seam: &[bool], scratch: &mut SeamScratch) -> Vec<u32> {
        let stamp = scratch.next_stamp();
        for &f in faces {
            scratch.face_stamp[f] = stamp;
        }
        let mut out = Vec::new();
        for &f in faces {
            for &e in self.data.face_edges_slice(f) {
                let [f0, f1] = self.data.edge_faces[e as usize];
                if is_seam[e as usize] && f0 as usize == f && scratch.face_stamp[f1 as usize] == stamp {
                    out.push(e);
                }
            }
        }
        out
    }

    /// Joins neighbours that unwrap well as one piece, the smallest ones first. Creases stay, except around
    /// specks. The seams that are `kept` stay in any case.
    pub fn join(&self, is_seam: &mut [bool], creases: &[bool], kept: &[bool], scratch: &mut SeamScratch) {
        let data = self.data;
        let all: Vec<usize> = (0..data.face_count()).collect();
        let mut pieces = extract_charts_of(data, is_seam, &all, scratch);
        let mut piece_of = vec![0u32; data.face_count()];
        for (id, piece) in pieces.iter().enumerate() {
            for &f in piece {
                piece_of[f] = id as u32;
            }
        }
        let mut piece_areas: Vec<f32> = pieces.iter().map(|p| self.area(p)).collect();
        let inv_total_area = 1.0 / self.total_area.max(f32::MIN_POSITIVE);
        let mut order: Vec<usize> = (0..pieces.len()).collect();
        order.sort_by(|&a, &b| piece_areas[a].total_cmp(&piece_areas[b]));
        let mut waiting: VecDeque<usize> = order.into();
        let mut refused: DetHashSet<(usize, usize)> = DetHashSet::default();
        while let Some(id) = waiting.pop_front() {
            if pieces[id].is_empty() {
                continue;
            }
            let speck = piece_areas[id] * inv_total_area < SPECK_SHARE;
            // How long the border to each neighbour is, and how much of it is a crease that has to stay.
            let mut borders: DetHashMap<usize, (f32, f32, Vec<u32>)> = DetHashMap::default();
            for &f in &pieces[id] {
                for &e in data.face_edges_slice(f) {
                    let eu = e as usize;
                    let [f0, f1] = data.edge_faces[eu];
                    if !is_seam[eu] || data.edge_face_cnt[eu] != 2 {
                        continue;
                    }
                    let other = piece_of[if f0 as usize == f { f1 } else { f0 } as usize] as usize;
                    if other == id {
                        continue;
                    }
                    let border = borders.entry(other).or_default();
                    border.0 += data.edge_length[eu];
                    if kept[eu] || (creases[eu] && !(speck && data.edge_dihedral[eu] < SPECK_CREASE)) {
                        border.1 += data.edge_length[eu];
                    }
                    border.2.push(e);
                }
            }
            let mut neighbours: Vec<_> = borders.into_iter().filter(|(_, border)| border.1 <= border.0 * 0.1).collect();
            neighbours.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
            for (other, (_, _, border)) in neighbours {
                let pair = (id.min(other), id.max(other));
                if refused.contains(&pair) || pieces[id].len() + pieces[other].len() > PLAN_FROM {
                    continue;
                }
                let joined: Vec<usize> = pieces[id].iter().chain(&pieces[other]).copied().collect();
                let mut before = self.inner_seams(&joined, is_seam, scratch);
                before.extend(border);
                before.retain(|&e| !kept[e as usize]);
                set(is_seam, &before, false);
                let closed = open_into_disks(data, &joined, is_seam, scratch);
                if !closed && self.stretch(&joined, is_seam).is_some_and(Stretch::is_fine) {
                    for &f in &pieces[id] {
                        piece_of[f] = other as u32;
                    }
                    pieces[id].clear();
                    piece_areas[other] += piece_areas[id];
                    piece_areas[id] = 0.0;
                    pieces[other] = joined;
                    refused.retain(|&(a, b)| a != other && b != other);
                    waiting.push_back(other);
                    break;
                }
                let mut opened = self.inner_seams(&joined, is_seam, scratch);
                opened.retain(|&e| !kept[e as usize]);
                set(is_seam, &opened, false);
                set(is_seam, &before, true);
                refused.insert(pair);
            }
        }
    }

    /// How much a piece is stretched once it is unwrapped along its seams.
    fn stretch(&self, faces: &[usize], is_seam: &[bool]) -> Option<Stretch> {
        let data = self.data;
        let mut seams: DetHashSet<(u32, u32)> = det_set_with_capacity(faces.len());
        let mut tris = Vec::with_capacity(faces.len() * 2);
        for &f in faces {
            tris.extend_from_slice(&self.tris[self.starts[f] as usize..self.starts[f + 1] as usize]);
            for &e in data.face_edges_slice(f) {
                if is_seam[e as usize] {
                    let (a, b) = (data.edge_v0[e as usize], data.edge_v1[e as usize]);
                    seams.insert((a.min(b), a.max(b)));
                }
            }
        }
        let uvs = crate::uv_ext::unwrap_for_trial(self.geom, &tris, &seams, TRIAL_STEPS);
        measure(self.geom, &tris, &uvs)
    }

    /// The border that cuts a piece into the part that faces one way and the part that faces the other. Of the
    /// cheapest ones, that is the one after which the parts unwrap best.
    fn split(&self, faces: &[usize], is_seam: &mut [bool], scratch: &mut SeamScratch) -> Option<Vec<u32>> {
        let graph = FaceGraph::new(self.data, faces, scratch);
        let area = self.area(faces);
        let border_w = BORDER_COST * area.sqrt();
        let min_part_area = area * MIN_PART_SHARE;
        let cand_axes = axes(self.data, faces);
        let raw_ways: Vec<Option<(f32, Vec<u32>)>> = map_parts(cand_axes.len(), 1, |range| {
            range
                .map(|i| {
                    let (cost, side) = graph.cut(self.data, faces, cand_axes[i], border_w);
                    let side = graph.drop_small_parts(self.data, faces, side, min_part_area);
                    let border: Vec<u32> = graph
                        .edges
                        .iter()
                        .filter(|&&(a, b, _, _)| side[a as usize] != side[b as usize])
                        .map(|&(_, _, _, e)| e)
                        .collect();
                    if border.is_empty() { None } else { Some((cost, border)) }
                })
                .collect()
        });
        let mut ways: Vec<(f32, Vec<u32>)> = Vec::with_capacity(cand_axes.len());
        for (cost, border) in raw_ways.into_iter().flatten() {
            if ways.iter().all(|way| way.1 != border) {
                ways.push((cost, border));
            }
        }
        ways.sort_by(|a, b| a.0.total_cmp(&b.0));
        ways.truncate(TRIED_WAYS);
        if ways.len() < 2 {
            return ways.pop().map(|way| way.1);
        }
        let mut best: Option<(f32, Vec<u32>)> = None;
        for (_, border) in ways {
            let before = self.inner_seams(faces, is_seam, scratch);
            set(is_seam, &border, true);
            let parts = extract_charts_of(self.data, is_seam, faces, scratch);
            let mut cost = PART_COST * parts.len() as f32;
            cost += border.iter().map(|&e| self.data.edge_border_cost[e as usize]).sum::<f32>() / area.sqrt() * SEAM_COST;
            let closed_flags: Vec<bool> = parts.iter().map(|part| open_into_disks(self.data, part, is_seam, scratch)).collect();
            let part_costs: Vec<f32> = map_parts(parts.len(), 1, |range| {
                range
                    .map(|idx| {
                        let part = &parts[idx];
                        let stretch = if closed_flags[idx] { None } else { self.stretch(part, is_seam) };
                        self.area(part) / area * stretch.map_or(4.0, Stretch::cost)
                    })
                    .collect()
            });
            cost += part_costs.into_iter().sum::<f32>();
            let opened = self.inner_seams(faces, is_seam, scratch);
            set(is_seam, &opened, false);
            set(is_seam, &before, true);
            if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                best = Some((cost, border));
            }
        }
        best.map(|way| way.1)
    }
}

fn set(is_seam: &mut [bool], edges: &[u32], value: bool) {
    for &e in edges {
        is_seam[e as usize] = value;
    }
}

fn measure(geom: &GeometryStore, tris: &[u32], uvs: &[[f32; 2]]) -> Option<Stretch> {
    if uvs.len() != tris.len() * 3 {
        return None;
    }
    let mut scales = Vec::with_capacity(tris.len());
    let (mut total, mut flat) = (0.0f32, 0.0f32);
    for (at, &t) in tris.iter().enumerate() {
        let p = [0, 1, 2].map(|k| {
            let v = geom.tri_indices[t as usize * 3 + k] as usize;
            [geom.px[v], geom.py[v], geom.pz[v]]
        });
        let e1 = sub(p[1], p[0]);
        let e2 = sub(p[2], p[0]);
        let l1 = dot(e1, e1).sqrt();
        if l1 < 1e-9 {
            continue;
        }
        let inv_l1 = 1.0 / l1;
        let x2 = dot(e1, e2) * inv_l1;
        let y2 = (dot(e2, e2) - x2 * x2).max(0.0).sqrt();
        let area = 0.5 * l1 * y2;
        if y2 < 1e-6 * l1 {
            continue;
        }
        let inv_y2 = 1.0 / y2;
        let uv = &uvs[at * 3..at * 3 + 3];
        let du = [(uv[1][0] - uv[0][0]) * inv_l1, (uv[1][1] - uv[0][1]) * inv_l1];
        let dv = [(uv[2][0] - uv[0][0] - du[0] * x2) * inv_y2, (uv[2][1] - uv[0][1] - du[1] * x2) * inv_y2];
        let det = du[0] * dv[1] - du[1] * dv[0];
        let well_shaped = y2 >= 1e-3 * l1;
        let (a, b, c) = (du[0] * du[0] + du[1] * du[1], du[0] * dv[0] + du[1] * dv[1], dv[0] * dv[0] + dv[1] * dv[1]);
        let spread = ((a - c) * (a - c) * 0.25 + b * b).sqrt();
        let large = ((a + c) * 0.5 + spread).sqrt();
        let less = ((a + c) * 0.5 - spread).max(0.0).sqrt();
        scales.push((area, large, less, det, well_shaped));
        total += area;
        flat += area * large * less;
    }
    if total <= 0.0 || flat <= 0.0 {
        return None;
    }
    let inv_total = 1.0 / total;
    let mean = flat * inv_total;
    let inv_mean = 1.0 / mean;
    let fold_lim = -1e-4 * mean;
    let mut folded = 0u32;
    let mut folded_area = 0.0f32;
    let mut anisotropy = 0.0f32;
    let mut area_error = 0.0f32;
    let mut bad = 0.0f32;
    for (area, large, less, det, well_shaped) in scales {
        if well_shaped && det < fold_lim {
            folded += 1;
            folded_area += area;
        }
        let ratio = (large / less.max(1e-9)).min(20.0);
        let off = (large * less * inv_mean).max(1e-6).log2().abs().min(5.0);
        let share = area * inv_total;
        anisotropy += ratio * share;
        area_error += off * share;
        if ratio > 2.5 || off > 1.3 {
            bad += share;
        }
    }
    Some(Stretch { anisotropy, area_error, bad, folded, folded_share: folded_area * inv_total })
}

/// Which of the six main ways a face looks.
fn main_way(normal: [f32; 3]) -> u32 {
    let axis = (0..3).fold(0, |best, axis| if normal[axis].abs() > normal[best].abs() { axis } else { best });
    axis as u32 * 2 + u32::from(normal[axis] < 0.0)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The directions a piece may be cut across: the axes, the diagonals between them, and the ones in which
/// its normals differ the most and the least.
fn axes(data: &MeshSeamData, faces: &[usize]) -> Vec<[f32; 3]> {
    let (d, c) = (std::f32::consts::FRAC_1_SQRT_2, 0.577_350_3);
    let mut out = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    out.extend([[d, d, 0.0], [d, -d, 0.0], [d, 0.0, d], [d, 0.0, -d], [0.0, d, d], [0.0, d, -d]]);
    out.extend([[c, c, c], [-c, c, c], [c, -c, c], [c, c, -c]]);
    let mut m = [[0.0f32; 3]; 3];
    for &f in faces {
        let n = data.face_normal[f];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += n[i] * n[j] * data.face_area[f];
            }
        }
    }
    out.extend(principal_directions(m));
    out
}

/// The eigenvectors of a symmetric matrix, by Jacobi rotations.
fn principal_directions(mut m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0f32]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-12 {
                continue;
            }
            let theta = 0.5 * (2.0 * m[p][q]).atan2(m[p][p] - m[q][q]);
            let (s, c) = theta.sin_cos();
            for row in &mut m {
                (row[p], row[q]) = (c * row[p] + s * row[q], c * row[q] - s * row[p]);
            }
            for k in 0..3 {
                (m[p][k], m[q][k]) = (c * m[p][k] + s * m[q][k], c * m[q][k] - s * m[p][k]);
                (v[p][k], v[q][k]) = (c * v[p][k] + s * v[q][k], c * v[q][k] - s * v[p][k]);
            }
        }
    }
    v
}

/// The faces of one piece, joined where they share an edge.
struct FaceGraph {
    /// Two faces, by their place in the piece, what it costs to part them, and their edge.
    edges: Vec<(u32, u32, f32, u32)>,
    /// The edges of face `f` are `links[starts[f]..starts[f + 1]]`, as places in `edges`.
    starts: Vec<u32>,
    links: Vec<u32>,
}

impl FaceGraph {
    fn new(data: &MeshSeamData, faces: &[usize], scratch: &mut SeamScratch) -> Self {
        let stamp = scratch.next_stamp();
        for (at, &f) in faces.iter().enumerate() {
            scratch.face_stamp[f] = stamp;
            scratch.face_to_local[f] = at as u32;
        }
        let mut edges = Vec::with_capacity(faces.len() * 2);
        for (at, &f) in faces.iter().enumerate() {
            for &e in data.face_edges_slice(f) {
                let eu = e as usize;
                let [f0, f1] = data.edge_faces[eu];
                if data.edge_face_cnt[eu] != 2 || f0 as usize != f || f0 == f1 {
                    continue;
                }
                if scratch.face_stamp[f1 as usize] == stamp {
                    edges.push((at as u32, scratch.face_to_local[f1 as usize], data.edge_border_cost[eu], e));
                }
            }
        }
        Self::from_edges(edges, faces.len())
    }

    fn from_edges(edges: Vec<(u32, u32, f32, u32)>, faces: usize) -> Self {
        let mut starts = vec![0u32; faces + 1];
        for &(a, b, _, _) in &edges {
            starts[a as usize + 1] += 1;
            starts[b as usize + 1] += 1;
        }
        for f in 0..faces {
            starts[f + 1] += starts[f];
        }
        let mut next = starts.clone();
        let mut links = vec![0u32; edges.len() * 2];
        for (at, &(a, b, _, _)) in edges.iter().enumerate() {
            for f in [a, b] {
                links[next[f as usize] as usize] = at as u32;
                next[f as usize] += 1;
            }
        }
        Self { edges, starts, links }
    }

    /// The face that edge `link` joins to `f`.
    fn across(&self, link: u32, f: u32) -> u32 {
        let (a, b, _, _) = self.edges[link as usize];
        if a == f { b } else { a }
    }

    fn links(&self, f: u32) -> &[u32] {
        &self.links[self.starts[f as usize] as usize..self.starts[f as usize + 1] as usize]
    }

    fn mark_borders(&self, label: &[u32], is_seam: &mut [bool]) {
        for &(a, b, _, e) in &self.edges {
            if label[a as usize] != label[b as usize] {
                is_seam[e as usize] = true;
            }
        }
    }

    /// Gives each part of a label that is cut off from the rest of it, and small, to the label around it.
    fn absorb_strays(&self, areas: &[f32], label: &mut [u32]) {
        let mut seen = vec![false; label.len()];
        let mut around: Vec<(u32, f32)> = Vec::with_capacity(8);
        let mut comp_faces: Vec<u32> = Vec::with_capacity(label.len());
        let mut comp_spans: Vec<(usize, usize, f32)> = Vec::new();
        let mut largest: DetHashMap<u32, f32> = DetHashMap::default();
        for _ in 0..3 {
            seen.fill(false);
            largest.clear();
            comp_faces.clear();
            comp_spans.clear();
            for start in 0..label.len() {
                if std::mem::replace(&mut seen[start], true) {
                    continue;
                }
                let begin = comp_faces.len();
                comp_faces.push(start as u32);
                let mut at = begin;
                let mut area = 0.0f32;
                let lbl = label[start];
                while at < comp_faces.len() {
                    let f = comp_faces[at];
                    at += 1;
                    area += areas[f as usize];
                    for &link in self.links(f) {
                        let other = self.across(link, f);
                        if label[other as usize] == lbl && !std::mem::replace(&mut seen[other as usize], true) {
                            comp_faces.push(other);
                        }
                    }
                }
                let most = largest.entry(lbl).or_default();
                *most = most.max(area);
                comp_spans.push((begin, comp_faces.len(), area));
            }
            let mut moved = false;
            for &(begin, end, area) in &comp_spans {
                let part = &comp_faces[begin..end];
                let own = label[part[0] as usize];
                if area >= largest[&own] * 0.1 {
                    continue;
                }
                around.clear();
                for &f in part {
                    for &link in self.links(f) {
                        let other = label[self.across(link, f) as usize];
                        if other != own {
                            match around.iter_mut().find(|(label, _)| *label == other) {
                                Some((_, length)) => *length += self.edges[link as usize].2,
                                None => around.push((other, self.edges[link as usize].2)),
                            }
                        }
                    }
                }
                if let Some(&(to, _)) = around.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                    part.iter().for_each(|&f| label[f as usize] = to);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }

    /// Moves each border between two labels to the shortest place near where it is. `finer` tells how many of
    /// these faces lie along one of the mesh that the labels come from.
    fn tighten(&self, label: &mut [u32], finer: f32) {
        let rings = (1.5 * finer).ceil() as usize + 1;
        let mut by_pair: DetHashMap<(u32, u32), Vec<u32>> = DetHashMap::default();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for (ei, &(a, b, _, _)) in self.edges.iter().enumerate() {
            let (la, lb) = (label[a as usize], label[b as usize]);
            if la != lb {
                let key = (la.min(lb), la.max(lb));
                let entry = by_pair.entry(key).or_insert_with(|| {
                    pairs.push(key);
                    Vec::new()
                });
                entry.push(ei as u32);
            }
        }
        pairs.sort_unstable();
        let mut place = vec![u32::MAX; label.len()];
        for (low, high) in pairs {
            let mut band: Vec<u32> = Vec::new();
            if let Some(pair_edges) = by_pair.get(&(low, high)) {
                for &ei in pair_edges {
                    let (a, b, _, _) = self.edges[ei as usize];
                    let (la, lb) = (label[a as usize], label[b as usize]);
                    if (la.min(lb), la.max(lb)) == (low, high) {
                        for f in [a, b] {
                            if place[f as usize] == u32::MAX {
                                place[f as usize] = band.len() as u32;
                                band.push(f);
                            }
                        }
                    }
                }
            }
            if band.is_empty() {
                continue;
            }
            // Faces hold their label the more, the farther they are from the border: enough to keep a finger
            // from being given up for a shorter way.
            let mut pull: Vec<f32> = vec![0.0; band.len()];
            let mut from = 0;
            for ring in 1..=rings {
                let to = band.len();
                for at in from..to {
                    for &link in self.links(band[at]) {
                        let other = self.across(link, band[at]) as usize;
                        if place[other] == u32::MAX && (label[other] == low || label[other] == high) {
                            place[other] = band.len() as u32;
                            band.push(other as u32);
                        }
                    }
                }
                from = to;
                let hold = if ring == rings { 1e3 } else { HOLD * ring as f32 / (finer * finer) };
                pull.extend(band[to..].iter().map(|&f| if label[f as usize] == high { hold } else { -hold }));
            }
            let mut edges = Vec::new();
            for (at, &f) in band.iter().enumerate() {
                for &link in self.links(f) {
                    let (a, _, cost, e) = self.edges[link as usize];
                    let other = place[self.across(link, f) as usize];
                    if a == f && other != u32::MAX {
                        edges.push((at as u32, other, cost, e));
                    }
                }
            }
            let mean = edges.iter().map(|edge| edge.2).sum::<f32>() / edges.len().max(1) as f32;
            let side = min_cut(&Self::from_edges(edges, band.len()), &pull, 1.0 / mean.max(1e-12));
            for (at, &f) in band.iter().enumerate() {
                place[f as usize] = u32::MAX;
                label[f as usize] = if side[at] { high } else { low };
            }
            for &f in &band {
                for &link in self.links(f) {
                    let (a, b, _, _) = self.edges[link as usize];
                    let (la, lb) = (label[a as usize], label[b as usize]);
                    if la != lb {
                        let key = (la.min(lb), la.max(lb));
                        if key > (low, high) {
                            if let Some(entry) = by_pair.get_mut(&key) {
                                entry.push(link);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The cheapest cut into a side that faces along `axis` and one that faces against it.
    fn cut(&self, data: &MeshSeamData, faces: &[usize], axis: [f32; 3], border: f32) -> (f32, Vec<bool>) {
        let pull: Vec<f32> = faces.iter().map(|&f| dot(data.face_normal[f], axis) * data.face_area[f]).collect();
        let side = min_cut(self, &pull, border);
        let mut cost = 0.0;
        for (at, &p) in pull.iter().enumerate() {
            if (p > 0.0) != side[at] {
                cost += p.abs();
            }
        }
        for &(a, b, c, _) in &self.edges {
            if side[a as usize] != side[b as usize] {
                cost += c * border;
            }
        }
        (cost, side)
    }

    /// Gives parts that are too small to stand on their own to the side around them.
    fn drop_small_parts(&self, data: &MeshSeamData, faces: &[usize], mut side: Vec<bool>, least: f32) -> Vec<bool> {
        let mut seen = vec![false; faces.len()];
        let mut comp_faces: Vec<u32> = Vec::with_capacity(faces.len());
        let mut comp_spans: Vec<(usize, usize, f32)> = Vec::new();
        for _ in 0..4 {
            seen.fill(false);
            comp_faces.clear();
            comp_spans.clear();
            for start in 0..faces.len() {
                if std::mem::replace(&mut seen[start], true) {
                    continue;
                }
                let begin = comp_faces.len();
                comp_faces.push(start as u32);
                let mut at = begin;
                let mut area = 0.0f32;
                let side_s = side[start];
                while at < comp_faces.len() {
                    let f = comp_faces[at];
                    at += 1;
                    area += data.face_area[faces[f as usize]];
                    for &link in self.links(f) {
                        let (a, b, _, _) = self.edges[link as usize];
                        let other = if a == f { b } else { a };
                        if side[other as usize] == side_s && !std::mem::replace(&mut seen[other as usize], true) {
                            comp_faces.push(other);
                        }
                    }
                }
                comp_spans.push((begin, comp_faces.len(), area));
            }
            if comp_spans.len() < 2 {
                break;
            }
            let smallest = comp_spans.iter().map(|&(_, _, a)| a).fold(f32::INFINITY, f32::min);
            if smallest >= least {
                break;
            }
            for &(begin, end, area) in &comp_spans {
                if area < least {
                    for &f in &comp_faces[begin..end] {
                        side[f as usize] = !side[f as usize];
                    }
                }
            }
        }
        side
    }
}

#[derive(Clone, Copy)]
struct NearestFaceNode {
    centroid: [f32; 3],
    normal: [f32; 3],
    face: u32,
    axis: u8,
    left: u32,
    right: u32,
}

/// Finds the face of a coarse mesh that lies nearest and faces the same way, in O(log F) at any distance.
struct NearestFace {
    cell2: f32,
    nodes: Vec<NearestFaceNode>,
}

impl NearestFace {
    const NONE: u32 = u32::MAX;

    fn new(data: &MeshSeamData) -> Self {
        let area: f32 = data.face_area.iter().sum();
        let cell = (area / data.face_count().max(1) as f32).sqrt().max(1e-9) * 2.0;
        let mut items: Vec<([f32; 3], [f32; 3], u32)> = data
            .face_centroid
            .iter()
            .zip(&data.face_normal)
            .enumerate()
            .map(|(f, (&c, &n))| (c, n, f as u32))
            .collect();
        let mut nodes = Vec::with_capacity(items.len());
        if !items.is_empty() {
            Self::build_node(&mut items, &mut nodes);
        }
        Self { cell2: cell * cell, nodes }
    }

    fn build_node(slice: &mut [([f32; 3], [f32; 3], u32)], nodes: &mut Vec<NearestFaceNode>) -> u32 {
        if slice.is_empty() {
            return Self::NONE;
        }
        let (mut min, mut max) = (slice[0].0, slice[0].0);
        for &(p, _, _) in slice.iter().skip(1) {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        let ext = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let axis = if ext[1] > ext[0] && ext[1] >= ext[2] {
            1usize
        } else if ext[2] > ext[0] {
            2usize
        } else {
            0usize
        };
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        let (centroid, normal, face) = slice[mid];
        let idx = nodes.len() as u32;
        nodes.push(NearestFaceNode { centroid, normal, face, axis: axis as u8, left: Self::NONE, right: Self::NONE });
        let left = Self::build_node(&mut slice[..mid], nodes);
        let right = Self::build_node(&mut slice[mid + 1..], nodes);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right = right;
        idx
    }

    fn of(&self, at: [f32; 3], normal: [f32; 3]) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut best = (f32::INFINITY, 0usize);
        let mut stack = [(0u32, 0.0f32); 128];
        let mut sp = 0usize;
        let mut overflow: Vec<(u32, f32)> = Vec::new();
        let mut cur = Some((0u32, 0.0f32));
        while let Some((mut idx, mut lb_d2)) = cur {
            loop {
                if lb_d2 >= best.0 {
                    break;
                }
                let node = self.nodes[idx as usize];
                let way = sub(node.centroid, at);
                let turned = 1.0 - dot(node.normal, normal);
                let far = dot(way, way) + turned * turned * self.cell2;
                if far < best.0 {
                    best = (far, node.face as usize);
                }
                let diff = at[node.axis as usize] - node.centroid[node.axis as usize];
                let (near, far_child) = if diff <= 0.0 { (node.left, node.right) } else { (node.right, node.left) };
                let diff2 = diff * diff;
                if far_child != Self::NONE && diff2 < best.0 {
                    if sp < stack.len() && overflow.is_empty() {
                        stack[sp] = (far_child, diff2);
                        sp += 1;
                    } else {
                        overflow.push((far_child, diff2));
                    }
                }
                if near != Self::NONE {
                    idx = near;
                    lb_d2 = 0.0;
                } else {
                    break;
                }
            }
            cur = if let Some(v) = overflow.pop() {
                Some(v)
            } else if sp > 0 {
                sp -= 1;
                Some(stack[sp])
            } else {
                None
            };
        }
        best.1
    }
}

/// How much a face holds its label, in edges of the border, for each face it is away from the border. Both are
/// meant on the coarse copy.
const HOLD: f32 = 1.0;

/// Dinic's maximum flow. `pull` is what a face costs on the wrong side: positive ones want to be `true`.
fn min_cut(graph: &FaceGraph, pull: &[f32], border: f32) -> Vec<bool> {
    let n = pull.len();
    let mut rest: Vec<[f32; 2]> = graph.edges.iter().map(|&(_, _, c, _)| [c * border; 2]).collect();
    let mut from: Vec<f32> = pull.iter().map(|&p| p.max(0.0)).collect();
    let mut to: Vec<f32> = pull.iter().map(|&p| (-p).max(0.0)).collect();
    let tiny = pull.iter().map(|p| p.abs()).fold(0.0f32, f32::max) * 1e-5 + 1e-12;
    let mut level = vec![u32::MAX; n];
    let mut next = vec![0u32; n];
    let mut queue: Vec<u32> = Vec::with_capacity(n);
    let mut path: Vec<(u32, usize)> = Vec::with_capacity(64);
    loop {
        level.fill(u32::MAX);
        queue.clear();
        let mut sink_level = u32::MAX;
        for f in 0..n {
            if from[f] > tiny {
                level[f] = 0;
                queue.push(f as u32);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let f = queue[head];
            head += 1;
            let lvl = level[f as usize];
            if lvl > sink_level {
                break;
            }
            if to[f as usize] > tiny {
                sink_level = lvl;
                continue;
            }
            if lvl == sink_level {
                continue;
            }
            let next_lvl = lvl + 1;
            for &link in graph.links(f) {
                let (a, b, _, _) = graph.edges[link as usize];
                let (other, way) = if a == f { (b, 0) } else { (a, 1) };
                if rest[link as usize][way] > tiny && level[other as usize] == u32::MAX {
                    level[other as usize] = next_lvl;
                    queue.push(other);
                }
            }
        }
        if sink_level == u32::MAX {
            return level.iter().map(|&l| l != u32::MAX).collect();
        }
        next.copy_from_slice(&graph.starts[..n]);
        for start in 0..n {
            while from[start] > tiny && level[start] == 0 {
                path.clear();
                let mut f = start;
                let found = loop {
                    if to[f] > tiny {
                        break true;
                    }
                    let lvl_f = level[f];
                    if lvl_f < sink_level {
                        let target_lvl = lvl_f + 1;
                        let end_idx = graph.starts[f + 1];
                        let mut step = None;
                        while next[f] < end_idx {
                            let link = graph.links[next[f] as usize];
                            let (a, b, _, _) = graph.edges[link as usize];
                            let (other, way) = if a as usize == f { (b, 0) } else { (a, 1) };
                            if rest[link as usize][way] > tiny && level[other as usize] == target_lvl {
                                step = Some((link, way, other));
                                break;
                            }
                            next[f] += 1;
                        }
                        if let Some((link, way, other)) = step {
                            path.push((link, way));
                            f = other as usize;
                            continue;
                        }
                    }
                    level[f] = u32::MAX;
                    let Some((link, way)) = path.pop() else { break false };
                    let (a, b, _, _) = graph.edges[link as usize];
                    f = if way == 0 { a } else { b } as usize;
                    next[f] += 1;
                };
                if !found {
                    break;
                }
                let flow = path.iter().map(|&(link, way)| rest[link as usize][way]).fold(from[start].min(to[f]), f32::min);
                from[start] -= flow;
                to[f] -= flow;
                for &(link, way) in &path {
                    rest[link as usize][way] -= flow;
                    rest[link as usize][1 - way] += flow;
                }
            }
        }
    }
}

#[derive(PartialEq)]
struct Reached {
    cost: f32,
    state: u32,
}

impl Eq for Reached {}

impl Ord for Reached {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then(other.state.cmp(&self.state))
    }
}

impl PartialOrd for Reached {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Pulls the seams straight that aren't creases, so they run along edge loops and not in steps. Seams keep
/// the points where they meet, so the pieces stay the same ones.
pub(crate) fn straighten(charts: &Charts, is_seam: &mut [bool], is_fixed: &[bool]) {
    let data = charts.data;
    let vertices = data.is_bnd_vert.len();
    let mut seam_starts = vec![0u32; vertices + 1];
    let mut edges_starts = vec![0u32; vertices + 1];
    for e in (0..is_seam.len()).filter(|&e| data.edge_alive[e]) {
        let seam = is_seam[e];
        for v in [data.edge_v0[e] as usize, data.edge_v1[e] as usize] {
            edges_starts[v + 1] += 1;
            if seam {
                seam_starts[v + 1] += 1;
            }
        }
    }
    let mut on_seam = vec![0u16; vertices];
    for v in 0..vertices {
        on_seam[v] = seam_starts[v + 1] as u16;
        edges_starts[v + 1] += edges_starts[v];
        seam_starts[v + 1] += seam_starts[v];
    }
    let mut edges_cursor = edges_starts.clone();
    let mut edges_flat = vec![0u32; edges_starts[vertices] as usize];
    let mut seam_cursor = seam_starts.clone();
    let mut seam_flat = vec![0u32; seam_starts[vertices] as usize];
    for e in (0..is_seam.len()).filter(|&e| data.edge_alive[e]) {
        let seam = is_seam[e];
        for v in [data.edge_v0[e] as usize, data.edge_v1[e] as usize] {
            edges_flat[edges_cursor[v] as usize] = e as u32;
            edges_cursor[v] += 1;
            if seam {
                seam_flat[seam_cursor[v] as usize] = e as u32;
                seam_cursor[v] += 1;
            }
        }
    }
    let seams_of = |v: u32| -> &[u32] {
        let vu = v as usize;
        &seam_flat[seam_starts[vu] as usize..seam_starts[vu + 1] as usize]
    };
    let is_end = |v: u32| {
        let at = seams_of(v);
        at.len() != 2 || data.is_bnd_vert[v as usize] || at.iter().any(|&e| is_fixed[e as usize])
    };
    let other_end = |e: u32, v: u32| if data.edge_v0[e as usize] == v { data.edge_v1[e as usize] } else { data.edge_v0[e as usize] };

    let mut done = vec![false; is_seam.len()];
    let mut chains: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut follow = |start: u32, first: u32, done: &mut Vec<bool>| {
        let (mut verts, mut edges, mut v, mut e) = (vec![start], Vec::new(), start, first);
        loop {
            done[e as usize] = true;
            edges.push(e);
            v = other_end(e, v);
            verts.push(v);
            if is_end(v) || v == start {
                break;
            }
            let at = seams_of(v);
            e = if at[0] == e { at[1] } else { at[0] };
        }
        chains.push((verts, edges));
    };
    for v in (0..vertices as u32).filter(|&v| is_end(v)) {
        for &e in seams_of(v) {
            if !done[e as usize] && !is_fixed[e as usize] {
                follow(v, e, &mut done);
            }
        }
    }
    for e in 0..is_seam.len() {
        if is_seam[e] && !done[e] && !is_fixed[e] && data.edge_alive[e] {
            follow(data.edge_v0[e], e as u32, &mut done);
        }
    }

    let arc_length = ((data.face_count() as f32).sqrt() * 0.35).max(8.0) as usize;
    let mut router = Router::new(charts, &edges_starts, &edges_flat);
    for (verts, edges) in chains {
        let closed = verts.first() == verts.last();
        if edges.len() < if closed { 9 } else { 3 } {
            continue;
        }
        // Long chains are drawn in arcs, so that none can take a short cut past an arm or a leg.
        let arcs = edges.len().div_ceil(arc_length).max(if closed { 3 } else { 1 });
        let mut path = router.redraw(verts[0], &edges, arcs, is_seam, &mut on_seam);
        // The points between the arcs held still, so the chain is drawn once more from others.
        if closed && !is_end(verts[0]) {
            let verts = chain_vertices(data, verts[0], &path);
            let by = path.len() / arcs / 2;
            path.rotate_left(by);
            router.redraw(verts[by], &path, arcs, is_seam, &mut on_seam);
        } else if arcs > 1 {
            let verts = chain_vertices(data, verts[0], &path);
            let by = path.len() / arcs / 2;
            router.redraw(verts[by], &path[by..path.len() - by], arcs - 1, is_seam, &mut on_seam);
        }
    }
}

fn chain_vertices(data: &MeshSeamData, start: u32, edges: &[u32]) -> Vec<u32> {
    let mut out = vec![start];
    let mut v = start;
    for &e in edges {
        v = if data.edge_v0[e as usize] == v { data.edge_v1[e as usize] } else { data.edge_v0[e as usize] };
        out.push(v);
    }
    out
}

#[inline]
fn bump_gen(epoch: &mut u32, stamps: &mut [u32]) -> u32 {
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        stamps.fill(0);
        *epoch = 1;
    }
    *epoch
}

struct Router<'a> {
    charts: &'a Charts<'a>,
    edges_starts: &'a [u32],
    edges_flat: &'a [u32],
    near_stamp: Vec<u32>,
    near_depth: Vec<u32>,
    near_gen: u32,
    best_stamp: Vec<u32>,
    best_cost: Vec<f32>,
    best_prev: Vec<u32>,
    route_gen: u32,
    vert_seen_stamp: Vec<u32>,
    vert_seen_gen: u32,
    edge_stamp: Vec<u32>,
    edge_bits: Vec<u8>,
    edge_gen: u32,
    face_swept_stamp: Vec<u32>,
    face_swept_plain: Vec<bool>,
    face_swept_gen: u32,
    face_seen_stamp: Vec<u32>,
    face_seen_gen: u32,
    ring: Vec<u32>,
    wider: Vec<u32>,
    heap: BinaryHeap<Reached>,
    changed_edges: Vec<u32>,
    part_stack: Vec<u32>,
    seen_faces: Vec<u32>,
    new_pts: Vec<[f32; 3]>,
}

impl<'a> Router<'a> {
    fn new(charts: &'a Charts<'a>, edges_starts: &'a [u32], edges_flat: &'a [u32]) -> Self {
        Self {
            charts,
            edges_starts,
            edges_flat,
            near_stamp: Vec::new(),
            near_depth: Vec::new(),
            near_gen: 0,
            best_stamp: Vec::new(),
            best_cost: Vec::new(),
            best_prev: Vec::new(),
            route_gen: 0,
            vert_seen_stamp: Vec::new(),
            vert_seen_gen: 0,
            edge_stamp: Vec::new(),
            edge_bits: Vec::new(),
            edge_gen: 0,
            face_swept_stamp: Vec::new(),
            face_swept_plain: Vec::new(),
            face_swept_gen: 0,
            face_seen_stamp: Vec::new(),
            face_seen_gen: 0,
            ring: Vec::new(),
            wider: Vec::new(),
            heap: BinaryHeap::new(),
            changed_edges: Vec::new(),
            part_stack: Vec::new(),
            seen_faces: Vec::new(),
            new_pts: Vec::new(),
        }
    }

    fn ensure_route_buffers(&mut self, edge_count: usize) {
        let vc = self.charts.data.is_bnd_vert.len();
        if self.near_stamp.len() != vc {
            self.near_stamp.resize(vc, 0);
            self.near_depth.resize(vc, 0);
            self.vert_seen_stamp.resize(vc, 0);
        }
        let states = edge_count * 2;
        if self.best_stamp.len() != states {
            self.best_stamp.resize(states, 0);
            self.best_cost.resize(states, 0.0);
            self.best_prev.resize(states, u32::MAX);
        }
    }

    fn ensure_sweep_buffers(&mut self, edge_count: usize) {
        if self.edge_stamp.len() != edge_count {
            self.edge_stamp.resize(edge_count, 0);
            self.edge_bits.resize(edge_count, 0);
        }
        let fc = self.charts.data.face_count();
        if self.face_swept_stamp.len() != fc {
            self.face_swept_stamp.resize(fc, 0);
            self.face_swept_plain.resize(fc, false);
            self.face_seen_stamp.resize(fc, 0);
        }
    }

    /// Draws a chain of edges anew in so many arcs of one length each, and notes which vertices it takes.
    fn redraw(&mut self, start: u32, edges: &[u32], arcs: usize, is_seam: &mut [bool], on_seam: &mut [u16]) -> Vec<u32> {
        let data = self.charts.data;
        let verts = chain_vertices(data, start, edges);
        let mut path = Vec::with_capacity(edges.len());
        for arc in 0..arcs {
            let (from, to) = (edges.len() * arc / arcs, edges.len() * (arc + 1) / arcs);
            for pair in verts[from..=to].windows(2) {
                pair.iter().for_each(|&v| on_seam[v as usize] -= 1);
            }
            let old = &edges[from..to];
            set(is_seam, old, false);
            let found = match self.route(&verts[from..=to], old, is_seam, on_seam) {
                Some(new)
                    if self.stays_close(&verts[from..=to], &chain_vertices(data, verts[from], &new))
                        && self.sweeps_nothing(old, &new, is_seam) =>
                {
                    Some(new)
                }
                _ => None,
            };
            let drawn = found.as_deref().unwrap_or(old);
            set(is_seam, drawn, true);
            for pair in chain_vertices(data, verts[from], drawn).windows(2) {
                pair.iter().for_each(|&v| on_seam[v as usize] += 1);
            }
            path.extend_from_slice(drawn);
        }
        path
    }

    /// Whether no old vertex is far from the new way, as the tip of a finger would be that got skipped.
    fn stays_close(&mut self, old: &[u32], new: &[u32]) -> bool {
        if old.is_empty() {
            return true;
        }
        if new.is_empty() {
            return false;
        }
        let dist2 = |a: [f32; 3], b: [f32; 3]| {
            let way = sub(a, b);
            dot(way, way)
        };
        let geom = self.charts.geom;
        self.new_pts.clear();
        self.new_pts.extend(new.iter().map(|&w| {
            let wu = w as usize;
            [geom.px[wu], geom.py[wu], geom.pz[wu]]
        }));
        let new_pts = &self.new_pts;
        let mut length = 0.0f32;
        let mut prev_p = {
            let wu = old[0] as usize;
            [geom.px[wu], geom.py[wu], geom.pz[wu]]
        };
        for &v in &old[1..] {
            let vu = v as usize;
            let cur_p = [geom.px[vu], geom.py[vu], geom.pz[vu]];
            length += dist2(prev_p, cur_p).sqrt();
            prev_p = cur_p;
        }
        let mean = length / (old.len().saturating_sub(1).max(1)) as f32;
        let most = (length * 0.08).max(mean * 1.6);
        let most2 = most * most;
        let n_old = old.len();
        let n_new = new_pts.len();
        for (i, &v) in old.iter().enumerate() {
            let vu = v as usize;
            let vp = [geom.px[vu], geom.py[vu], geom.pz[vu]];
            // Probe outward from the proportional index along `new_pts` (hits in O(1) for aligned arcs).
            let j0 = (i * n_new / n_old).min(n_new - 1);
            if dist2(vp, new_pts[j0]) <= most2 {
                continue;
            }
            let mut found = false;
            let mut step = 1usize;
            while j0 >= step || j0 + step < n_new {
                if j0 >= step && dist2(vp, new_pts[j0 - step]) <= most2 {
                    found = true;
                    break;
                }
                if j0 + step < n_new && dist2(vp, new_pts[j0 + step]) <= most2 {
                    found = true;
                    break;
                }
                step += 1;
            }
            if !found {
                return false;
            }
        }
        true
    }

    /// Whether only plain faces lie between the old and the new way, so that both part the same things. The new
    /// one could otherwise run along the other side of an arm or a leg.
    fn sweeps_nothing(&mut self, old: &[u32], new: &[u32], is_seam: &[bool]) -> bool {
        self.ensure_sweep_buffers(is_seam.len());
        let data = self.charts.data;
        let eg = bump_gen(&mut self.edge_gen, &mut self.edge_stamp);
        for &e in old {
            let eu = e as usize;
            if self.edge_stamp[eu] != eg {
                self.edge_stamp[eu] = eg;
                self.edge_bits[eu] = 1;
            } else {
                self.edge_bits[eu] |= 1;
            }
        }
        for &e in new {
            let eu = e as usize;
            if self.edge_stamp[eu] != eg {
                self.edge_stamp[eu] = eg;
                self.edge_bits[eu] = 2;
            } else {
                self.edge_bits[eu] |= 2;
            }
        }
        self.changed_edges.clear();
        for &e in old.iter().chain(new.iter()) {
            let eu = e as usize;
            if self.edge_bits[eu] == 1 || self.edge_bits[eu] == 2 {
                self.edge_bits[eu] |= 4;
                self.changed_edges.push(e);
            }
        }
        let fsg = bump_gen(&mut self.face_swept_gen, &mut self.face_swept_stamp);
        let ng = self.near_gen;
        let length: f32 = old.iter().map(|&e| data.edge_length[e as usize]).sum();
        let most = length * length * (0.03 + 1.0 / old.len() as f32);
        let mut area = 0.0f32;
        for ci in 0..self.changed_edges.len() {
            let e = self.changed_edges[ci];
            let mut sides = 0u32;
            for f in data.edge_faces[e as usize] {
                if self.face_swept_stamp[f as usize] == fsg {
                    sides += u32::from(self.face_swept_plain[f as usize]);
                    continue;
                }
                let fseen = bump_gen(&mut self.face_seen_gen, &mut self.face_seen_stamp);
                self.part_stack.clear();
                self.part_stack.push(f);
                self.seen_faces.clear();
                self.seen_faces.push(f);
                self.face_seen_stamp[f as usize] = fseen;
                let mut plain = true;
                while let Some(cur_f) = self.part_stack.pop() {
                    for &fe in data.face_edges_slice(cur_f as usize) {
                        let eu = fe as usize;
                        plain &= self.near_stamp[data.edge_v0[eu] as usize] == ng
                            && self.near_stamp[data.edge_v1[eu] as usize] == ng;
                        if self.edge_stamp[eu] == eg && (self.edge_bits[eu] & 4) != 0 {
                            continue;
                        }
                        plain &= !is_seam[eu] && data.edge_face_cnt[eu] == 2;
                        if !plain {
                            break;
                        }
                        let [f0, f1] = data.edge_faces[eu];
                        let other = if f0 == cur_f { f1 } else { f0 };
                        if self.face_seen_stamp[other as usize] != fseen {
                            self.face_seen_stamp[other as usize] = fseen;
                            self.seen_faces.push(other);
                            self.part_stack.push(other);
                        }
                    }
                    if !plain {
                        break;
                    }
                }
                if plain {
                    area += self.seen_faces.iter().map(|&sf| data.face_area[sf as usize]).sum::<f32>();
                }
                for &sf in &self.seen_faces {
                    self.face_swept_stamp[sf as usize] = fsg;
                    self.face_swept_plain[sf as usize] = plain;
                }
                sides += u32::from(plain);
            }
            if sides != 1 || area > most {
                return false;
            }
        }
        true
    }

    /// The best way from the first to the last vertex that stays near `verts` and off the other seams.
    fn route(&mut self, verts: &[u32], old: &[u32], is_seam: &[bool], on_seam: &[u16]) -> Option<Vec<u32>> {
        let data = self.charts.data;
        let (start, goal) = (verts[0], *verts.last()?);
        if start == goal || old.len() < 3 {
            return None;
        }
        self.ensure_route_buffers(is_seam.len());
        let reach = (verts.len() as u32 / 6).max(2);
        let ng = bump_gen(&mut self.near_gen, &mut self.near_stamp);
        self.ring.clear();
        self.ring.extend_from_slice(verts);
        for &v in verts {
            let vu = v as usize;
            self.near_stamp[vu] = ng;
            self.near_depth[vu] = 0;
        }
        let (edges_starts, edges_flat) = (self.edges_starts, self.edges_flat);
        for depth in 1..=reach {
            self.wider.clear();
            for &v in &self.ring {
                let vu = v as usize;
                for &e in &edges_flat[edges_starts[vu] as usize..edges_starts[vu + 1] as usize] {
                    let to = if data.edge_v0[e as usize] == v { data.edge_v1[e as usize] } else { data.edge_v0[e as usize] };
                    let tu = to as usize;
                    if self.near_stamp[tu] != ng {
                        self.near_stamp[tu] = ng;
                        self.near_depth[tu] = depth;
                        self.wider.push(to);
                    }
                }
            }
            std::mem::swap(&mut self.ring, &mut self.wider);
        }
        let mean: f32 = old.iter().map(|&e| data.edge_length[e as usize]).sum::<f32>() / old.len() as f32;
        let inv_reach_scale = 0.2 / reach as f32;
        let turn_scale = TURN_COST * mean;

        // A state is an edge and the way it is walked, so that turns can be counted.
        let ends = |state: u32| {
            let e = (state >> 1) as usize;
            if state & 1 == 0 { (data.edge_v0[e], data.edge_v1[e]) } else { (data.edge_v1[e], data.edge_v0[e]) }
        };
        let rg = bump_gen(&mut self.route_gen, &mut self.best_stamp);
        self.heap.clear();
        let near_stamp = &self.near_stamp;
        let near_depth = &self.near_depth;
        let open = |to: u32| {
            let tu = to as usize;
            to == goal || (near_stamp[tu] == ng && on_seam[tu] == 0 && !data.is_bnd_vert[tu])
        };
        let price = |state: u32, to: u32| {
            let e = (state >> 1) as usize;
            let tu = to as usize;
            let d = if near_stamp[tu] == ng { near_depth[tu] } else { 0 };
            data.edge_border_cost[e] * (1.0 + d as f32 * inv_reach_scale)
        };
        {
            let su = start as usize;
            for &e in &edges_flat[edges_starts[su] as usize..edges_starts[su + 1] as usize] {
                let eu = e as usize;
                if data.edge_face_cnt[eu] != 2 || is_seam[eu] {
                    continue;
                }
                let (to, state) = if data.edge_v0[eu] == start { (data.edge_v1[eu], e * 2) } else { (data.edge_v0[eu], e * 2 + 1) };
                if !open(to) {
                    continue;
                }
                let cost = price(state, to);
                let st = state as usize;
                self.best_stamp[st] = rg;
                self.best_cost[st] = cost;
                self.best_prev[st] = u32::MAX;
                self.heap.push(Reached { cost, state });
            }
        }
        let geom = self.charts.geom;
        let mut last = None;
        while let Some(Reached { cost, state }) = self.heap.pop() {
            let st = state as usize;
            if self.best_stamp[st] == rg && self.best_cost[st] < cost {
                continue;
            }
            let (from, mid) = ends(state);
            if mid == goal {
                last = Some(state);
                break;
            }
            let (fu, mu) = (from as usize, mid as usize);
            let mx = geom.px[mu];
            let my = geom.py[mu];
            let mz = geom.pz[mu];
            let a = [mx - geom.px[fu], my - geom.py[fu], mz - geom.pz[fu]];
            let aa = dot(a, a);
            for &e in &edges_flat[edges_starts[mu] as usize..edges_starts[mu + 1] as usize] {
                let eu = e as usize;
                if data.edge_face_cnt[eu] != 2 || is_seam[eu] {
                    continue;
                }
                let (to, next) = if data.edge_v0[eu] == mid { (data.edge_v1[eu], e * 2) } else { (data.edge_v0[eu], e * 2 + 1) };
                if to == from || !open(to) {
                    continue;
                }
                let tu = to as usize;
                let b = [geom.px[tu] - mx, geom.py[tu] - my, geom.pz[tu] - mz];
                let cos = dot(a, b) / (aa * dot(b, b)).sqrt().max(1e-20);
                let turn = (1.0 - cos).max(0.0);
                let turned = cost + price(next, to) + turn_scale * turn;
                let nxt = next as usize;
                if self.best_stamp[nxt] != rg || turned < self.best_cost[nxt] {
                    self.best_stamp[nxt] = rg;
                    self.best_cost[nxt] = turned;
                    self.best_prev[nxt] = state;
                    self.heap.push(Reached { cost: turned, state: next });
                }
            }
        }
        let mut state = last?;
        let mut path = Vec::new();
        let vsg = bump_gen(&mut self.vert_seen_gen, &mut self.vert_seen_stamp);
        self.vert_seen_stamp[start as usize] = vsg;
        while state != u32::MAX {
            // A way that crosses itself would cut off a piece of its own.
            let v = ends(state).1 as usize;
            if self.vert_seen_stamp[v] == vsg {
                return None;
            }
            self.vert_seen_stamp[v] = vsg;
            path.push(state >> 1);
            state = self.best_prev[state as usize];
        }
        path.reverse();
        Some(path)
    }
}

#[cfg(test)]
mod tests {
    use crate::attr::AttrDomain;
    use crate::bitset::BitSet;
    use crate::primitives::{make_cube, make_icosphere};
    use crate::scene::Mesh;

    fn quad_sphere() -> Mesh {
        let mut mesh = make_cube(2.0);
        mesh.subdivide_catmull_clark(4);
        mesh.ensure_topology();
        mesh
    }

    fn point(mesh: &Mesh, v: u32) -> [f32; 3] {
        [mesh.geom.px[v as usize], mesh.geom.py[v as usize], mesh.geom.pz[v as usize]]
    }

    /// The edges where the UVs of the two triangles don't meet.
    fn uv_cuts(mesh: &Mesh) -> BitSet {
        let mut cut = mesh.clone();
        let topo = cut.topo.clone().unwrap();
        crate::uv_ext::uv_seams_from_islands(&cut.geom, &topo, &mut cut.attrs);
        cut.attrs.edge_seam
    }

    /// Where a line of edges turns by more than 50 degrees, away from its ends and crossings.
    fn sharp_turns(mesh: &Mesh, edges: &BitSet) -> usize {
        let topo = mesh.topo.as_ref().unwrap();
        let mut around: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        for e in edges.iter_ones() {
            let (a, b) = (topo.edge_v0[e as usize], topo.edge_v1[e as usize]);
            around.entry(a).or_default().push(b);
            around.entry(b).or_default().push(a);
        }
        let is_sharp = |(&v, ends): (&u32, &Vec<u32>)| {
            let [a, b] = ends[..] else { return false };
            let (from, to) = (super::sub(point(mesh, v), point(mesh, a)), super::sub(point(mesh, b), point(mesh, v)));
            super::dot(from, to) < 0.643 * (super::dot(from, from) * super::dot(to, to)).sqrt()
        };
        around.iter().filter(|&at| is_sharp(at)).count()
    }

    fn folded(mesh: &Mesh) -> usize {
        let uvs = mesh.attrs.get_vec2(AttrDomain::Corner, crate::attr::semantic::UV0).unwrap();
        let turns = |t: &[[f32; 2]]| (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
        uvs.chunks_exact(3).filter(|t| turns(t) < -1e-9).count()
    }

    #[test]
    fn a_sphere_gets_one_straight_seam() {
        for mut mesh in [quad_sphere(), make_icosphere(1.0, 4)] {
            mesh.ensure_topology();
            mesh.uv_auto_seams(55.0);
            let turns = sharp_turns(&mesh, &mesh.attrs.edge_seam);
            assert!(turns <= 4, "the seam turns sharply {turns} times");
            assert_eq!(mesh.uv_unwrap_slim(8, 0.02), 2);
            assert_eq!(folded(&mesh), 0);
        }
    }

    #[test]
    fn smart_project_lays_a_sphere_flat_in_two_halves() {
        let mut mesh = quad_sphere();
        assert_eq!(mesh.uv_smart_project(55f32.to_radians(), 0.02), 2);
        assert_eq!(sharp_turns(&mesh, &uv_cuts(&mesh)), 0);
        assert_eq!(folded(&mesh), 0);
        assert_eq!(mesh.attrs.edge_seam.count_ones(), 0, "it cuts the UVs, and marks nothing");
    }

    #[test]
    fn smart_project_cuts_along_marked_seams() {
        let mut mesh = quad_sphere();
        let topo = mesh.topo.clone().unwrap();
        // The three great circles between the halves of the cube.
        for e in topo.edge_alive.iter_ones().map(|e| e as usize) {
            let (a, b) = (point(&mesh, topo.edge_v0[e]), point(&mesh, topo.edge_v1[e]));
            if (0..3).any(|axis| a[axis].abs() < 1e-4 && b[axis].abs() < 1e-4) {
                mesh.attrs.edge_seam.set(e, true);
            }
        }
        let marked = mesh.attrs.edge_seam.clone();
        assert_eq!(marked.count_ones(), 3 * 64);
        assert_eq!(mesh.uv_smart_project(55f32.to_radians(), 0.02), 8);
        assert_eq!(mesh.attrs.edge_seam, marked, "the marks stay as they were");
        assert_eq!(uv_cuts(&mesh), marked, "the UVs are cut there, and nowhere else");
    }

    #[test]
    fn smart_project_follows_auto_seams() {
        let mut mesh = quad_sphere();
        mesh.uv_auto_seams(55.0);
        let marked = mesh.attrs.edge_seam.clone();
        mesh.uv_smart_project(55f32.to_radians(), 0.02);
        assert_eq!(uv_cuts(&mesh), marked);
    }

    #[test]
    fn a_dense_sphere_is_cut_and_unwrapped_as_cleanly() {
        let mut mesh = make_icosphere(1.0, 6);
        mesh.ensure_topology();
        assert_eq!(mesh.uv_smart_project(55f32.to_radians(), 0.01), 2);
        let cuts = uv_cuts(&mesh);
        let turns = sharp_turns(&mesh, &cuts);
        assert!(turns * 20 <= cuts.count_ones(), "{turns} sharp turns on {} edges", cuts.count_ones());
        assert_eq!(folded(&mesh), 0);
    }

    #[test]
    fn measure_rejects_folded_triangles_even_when_singular_values_are_unit() {
        let mesh = Mesh::from_triangles(
            "quad",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 2, 0, 2, 3],
        );
        let clean_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let clean = super::measure(&mesh.geom, &[0, 1], &clean_uvs).expect("valid UVs");
        assert_eq!(clean.folded, 0);
        assert!(clean.is_fine());

        // Reflect the second triangle in UV space: singular values remain 1.0, but det(J) = -1.0.
        let folded_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 0.0]];
        let bad = super::measure(&mesh.geom, &[0, 1], &folded_uvs).expect("measured");
        assert_eq!(bad.folded, 1);
        assert!(!bad.is_fine(), "Folded chart must never pass Stretch::is_fine");
        assert!(!bad.is_within(10.0), "Folded chart must never pass Stretch::is_within");
        assert!(bad.cost() > clean.cost() + 1.0, "Folded chart must incur strong cost penalty");
    }

    #[test]
    fn vented_overhang_shell_auto_seams_and_smart_project_produce_zero_folds() {
        let sphere = make_icosphere(1.0, 3);
        let tc = sphere.geom.tri_count();
        let mut points = Vec::new();
        let mut corners = Vec::new();
        let mut map = std::collections::HashMap::new();
        // Carve a visor opening, two side vents, and a deep rear neck cutout, plus push an overhang lip.
        for t in 0..tc {
            let tri = [0, 1, 2].map(|k| sphere.geom.tri_indices[t * 3 + k] as usize);
            let c = [0, 1, 2].map(|a| {
                let s = |v: usize| match a {
                    0 => sphere.geom.px[v],
                    1 => sphere.geom.py[v],
                    _ => sphere.geom.pz[v],
                };
                (s(tri[0]) + s(tri[1]) + s(tri[2])) / 3.0
            });
            let in_visor = c[2] > 0.72 && c[1].abs() < 0.32 && c[0].abs() < 0.55;
            let in_vent = c[0].abs() > 0.80 && c[1].abs() < 0.22 && c[2] > -0.25 && c[2] < 0.25;
            let in_neck = c[1] < -0.78;
            if in_visor || in_vent || in_neck {
                continue;
            }
            for &v in &tri {
                let id = *map.entry(v).or_insert_with(|| {
                    let mut p = [sphere.geom.px[v], sphere.geom.py[v], sphere.geom.pz[v]];
                    // Add a sharp flared rim / overhang near the visor and rear ridge.
                    if p[2] > 0.45 && p[1] > 0.25 && p[1] < 0.55 {
                        p[2] += 0.28;
                        p[1] -= 0.12;
                    }
                    if p[2] < -0.55 && p[0].abs() < 0.35 {
                        p[2] -= 0.22;
                    }
                    points.extend_from_slice(&p);
                    (points.len() / 3 - 1) as u32
                });
                corners.push(id);
            }
        }
        let mut auto_mesh = Mesh::from_triangles("vented_shell", &points, &corners);
        auto_mesh.ensure_topology();
        auto_mesh.uv_auto_seams(55.0);
        auto_mesh.uv_unwrap_slim(12, 0.02);
        assert_eq!(folded(&auto_mesh), 0, "Auto seams + SLIM must produce 0 folded triangles on vented shell");

        let mut smart_mesh = Mesh::from_triangles("vented_shell_smart", &points, &corners);
        smart_mesh.ensure_topology();
        smart_mesh.uv_smart_project(55f32.to_radians(), 0.02);
        assert_eq!(folded(&smart_mesh), 0, "Smart Project must produce 0 folded triangles on vented shell");
        let _ = sphere.geom.vertex_count();
    }

    #[test]
    fn nearest_face_kd_matches_bruteforce_at_arbitrary_distance() {
        let mut sphere = make_icosphere(1.0, 2);
        sphere.ensure_topology();
        let data = crate::uv_autoseam::build_mesh_seam_data(&sphere.geom, sphere.topo.as_ref().unwrap());
        let nf = super::NearestFace::new(&data);
        let queries = [
            ([0.1, 0.9, 0.2], [0.0, 1.0, 0.0]),
            ([-0.8, -0.4, 0.5], [-0.6, -0.5, 0.6]),
            // Far outside the old 8*cell hash search radius:
            ([25.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([0.0, -30.0, 5.0], [0.0, -1.0, 0.0]),
        ];
        for (at, normal) in queries {
            let got = nf.of(at, normal);
            let mut best = (f32::INFINITY, 0usize);
            for f in 0..data.face_count() {
                let way = super::sub(data.face_centroid[f], at);
                let turned = 1.0 - super::dot(data.face_normal[f], normal);
                let far = super::dot(way, way) + turned * turned * nf.cell2;
                if far < best.0 {
                    best = (far, f);
                }
            }
            let got_way = super::sub(data.face_centroid[got], at);
            let got_turned = 1.0 - super::dot(data.face_normal[got], normal);
            let got_cost = super::dot(got_way, got_way) + got_turned * got_turned * nf.cell2;
            assert!(
                (got_cost - best.0).abs() <= 1e-5,
                "KD NearestFace cost {got_cost} != brute-force {} at {at:?}",
                best.0
            );
        }
    }
}
