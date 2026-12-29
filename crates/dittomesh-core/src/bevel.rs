//! Beveling edges: every selected edge becomes a strip of faces, and the corners it ends in stay closed.

use std::collections::VecDeque;

use crate::det_hash::{DetHashMap, DetHashSet, det_map_with_capacity, det_set_with_capacity};
use std::f32::consts::{FRAC_PI_2, LN_2};

use crate::attr::AttributeStore;
use crate::carry::Carry;
use crate::dirty::DirtyTracker;
use crate::edit::{EditResult, finish_topo_edit, push_topo_undo};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::UndoStack;

/// The corner of a face: its place in the list of touched faces, and the place in that face's ring.
type Corner = (usize, usize);

/// Bevels the selected edges that have a face on both sides. `profile` in `(0.05..=1.0]` shapes the
/// strip: `0.5` is a circular arc, less is hollow, more is sharper.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bevel_edges(
    label: &'static str,
    geom: &mut GeometryStore,
    topo: &mut HalfEdgeMesh,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    width: f32,
    segments: u32,
    profile: f32,
) -> EditResult {
    let edges: Vec<u32> = attrs
        .edge_select
        .iter_ones()
        .filter(|&e| topo.edge_alive.get(e as usize) && topo.edge_radial_count(e) == 2)
        .filter(|&e| {
            // Both faces must run along the edge in opposite directions.
            let he = topo.edge_he[e as usize];
            let twin = topo.he_radial_next[he as usize];
            twin != NONE && topo.he_origin[he as usize] != topo.he_origin[twin as usize]
        })
        .collect();
    if edges.is_empty() || width <= 1e-6 {
        return EditResult::of(geom, topo);
    }
    push_topo_undo(label, geom, &Some(topo.clone()), attrs, undo);
    let mut bevel = Bevel::of(topo, &edges, Carry::new(geom, Some(topo), attrs));
    bevel.place_corners(geom, topo, width);
    let strips = bevel.strips(geom, topo, segments.max(1) as usize, profile);
    let caps = bevel.close_fans();
    let Bevel { faces, rings, chains, mut carry, .. } = bevel;

    for &f in &faces {
        topo.delete_face(f);
    }
    let kept = faces.iter().zip(&rings).zip(&chains).map(|((&f, ring), chains)| {
        let ring = ring.iter().zip(chains).flat_map(|(&v, chain)| if chain.is_empty() { vec![v] } else { chain.clone() }).collect();
        (ring, vec![f])
    });
    for (mut ring, from) in kept.chain(strips).chain(caps).collect::<Vec<(Vec<u32>, Vec<u32>)>>() {
        ring.dedup();
        if ring.len() > 1 && ring.first() == ring.last() {
            ring.pop();
        }
        if ring.len() >= 3 {
            carry.face_joining(topo.add_face(&ring), &from);
        }
    }
    finish_topo_edit(geom, topo, attrs, pbvh, dirty, carry)
}

struct Bevel {
    /// The faces that touch a beveled edge, and their vertices.
    faces: Vec<u32>,
    rings: Vec<Vec<u32>>,
    /// What replaces each corner of each face, in the direction of the face. Empty where the vertex stays.
    chains: Vec<Vec<Vec<u32>>>,
    /// The corner at `a` of the face that runs from `a` to `b`.
    corner_of: DetHashMap<(u32, u32), Corner>,
    beveled: DetHashSet<(u32, u32)>,
    /// The faces around each beveled vertex, in order, and whether they close around it.
    fans: Vec<(Vec<Corner>, bool)>,
    /// The points between two corners at a vertex, from the first to the second.
    profiles: DetHashMap<(u32, u32, u32), Vec<u32>>,
    carry: Carry,
}

impl Bevel {
    fn of(topo: &HalfEdgeMesh, edges: &[u32], carry: Carry) -> Self {
        let mut beveled = det_set_with_capacity(edges.len() * 2);
        let mut touched = det_set_with_capacity(edges.len() * 2);
        let mut seen_hes = det_set_with_capacity(edges.len() * 8);
        let mut seen_faces = det_set_with_capacity(edges.len() * 6);
        let mut queue = VecDeque::with_capacity(edges.len() * 4);
        for &e in edges {
            let (a, b) = (topo.edge_v0[e as usize], topo.edge_v1[e as usize]);
            beveled.insert((a, b));
            beveled.insert((b, a));
            touched.insert(a);
            touched.insert(b);
            let h0 = topo.edge_he[e as usize];
            if h0 != NONE {
                let mut h = h0;
                let mut guard = 0usize;
                loop {
                    if topo.he_alive.get(h as usize) && seen_hes.insert(h) {
                        queue.push_back(h);
                    }
                    h = topo.he_radial_next[h as usize];
                    guard += 1;
                    if h == h0 || h == NONE || guard > 65536 {
                        break;
                    }
                }
            }
        }
        // Local half-edge radial BFS around touched endpoints: O(E * valence), never scans the full mesh.
        while let Some(h) = queue.pop_front() {
            let v = topo.he_origin[h as usize];
            let f = topo.he_face[h as usize];
            if f != NONE && topo.face_alive.get(f as usize) {
                seen_faces.insert(f);
            }
            let prev_h = topo.he_prev[h as usize];
            let incident_edges = [
                topo.he_edge[h as usize],
                if prev_h != NONE { topo.he_edge[prev_h as usize] } else { NONE },
            ];
            for edge in incident_edges {
                if edge == NONE || !topo.edge_alive.get(edge as usize) {
                    continue;
                }
                let r0 = topo.edge_he[edge as usize];
                if r0 == NONE {
                    continue;
                }
                let mut r = r0;
                let mut guard = 0usize;
                loop {
                    if topo.he_alive.get(r as usize) {
                        let cand = if topo.he_origin[r as usize] == v {
                            r
                        } else {
                            let nxt = topo.he_next[r as usize];
                            if nxt != NONE && topo.he_origin[nxt as usize] == v { nxt } else { NONE }
                        };
                        if cand != NONE && seen_hes.insert(cand) {
                            queue.push_back(cand);
                        }
                    }
                    r = topo.he_radial_next[r as usize];
                    guard += 1;
                    if r == r0 || r == NONE || guard > 65536 {
                        break;
                    }
                }
            }
        }
        let mut faces: Vec<u32> = seen_faces.into_iter().collect();
        faces.sort_unstable();
        let mut rings = Vec::with_capacity(faces.len());
        let mut ring = Vec::with_capacity(8);
        for &f in &faces {
            topo.face_vertices(f, &mut ring);
            rings.push(ring.clone());
        }
        let mut corner_of = det_map_with_capacity(faces.len() * 4);
        for (f, ring) in rings.iter().enumerate() {
            for (i, &v) in ring.iter().enumerate() {
                corner_of.entry((v, ring[(i + 1) % ring.len()])).or_insert((f, i));
            }
        }
        let chains = rings.iter().map(|ring| vec![Vec::new(); ring.len()]).collect();
        let mut bevel = Self { faces, rings, chains, corner_of, beveled, fans: Vec::new(), profiles: DetHashMap::default(), carry };
        bevel.find_fans(&touched);
        bevel
    }

    fn before(&self, (f, i): Corner) -> u32 {
        let ring = &self.rings[f];
        ring[(i + ring.len() - 1) % ring.len()]
    }

    fn at(&self, (f, i): Corner) -> u32 {
        self.rings[f][i]
    }

    fn after(&self, (f, i): Corner) -> u32 {
        let ring = &self.rings[f];
        ring[(i + 1) % ring.len()]
    }

    /// Whether the edges into and out of a corner are beveled.
    fn sides(&self, corner: Corner) -> (bool, bool) {
        let v = self.at(corner);
        (self.beveled.contains(&(self.before(corner), v)), self.beveled.contains(&(v, self.after(corner))))
    }

    /// The next corner around the same vertex, across the edge into `corner`.
    fn across(&self, corner: Corner) -> Option<Corner> {
        self.corner_of.get(&(self.at(corner), self.before(corner))).copied()
    }

    fn find_fans(&mut self, touched: &DetHashSet<u32>) {
        let mut seen: Vec<Vec<bool>> = self.rings.iter().map(|ring| vec![false; ring.len()]).collect();
        // A corner that none leads to starts an open fan, so those go first.
        let mut led_to: Vec<Vec<bool>> = seen.clone();
        let corners: Vec<Corner> = (0..self.rings.len())
            .flat_map(|f| (0..self.rings[f].len()).map(move |i| (f, i)))
            .filter(|&corner| touched.contains(&self.at(corner)))
            .collect();
        for &corner in &corners {
            if let Some((f, i)) = self.across(corner) {
                led_to[f][i] = true;
            }
        }
        let (inner, first): (Vec<Corner>, Vec<Corner>) = corners.into_iter().partition(|&(f, i)| led_to[f][i]);
        for start in first.into_iter().chain(inner) {
            let mut fan = Vec::new();
            let mut next = Some(start);
            while let Some((f, i)) = next {
                if std::mem::replace(&mut seen[f][i], true) {
                    break;
                }
                fan.push((f, i));
                next = self.across((f, i));
            }
            let is_beveled = |corner: &Corner| {
                let (into, out) = self.sides(*corner);
                into || out
            };
            if fan.iter().any(is_beveled) {
                self.fans.push((fan, next == Some(start)));
            }
        }
    }

    /// Puts the new corner points: on each edge that is not beveled, or within a face between two that are.
    fn place_corners(&mut self, geom: &mut GeometryStore, topo: &mut HalfEdgeMesh, width: f32) {
        let mut on_edge: DetHashMap<(u32, u32), u32> = DetHashMap::default();
        let fans = std::mem::take(&mut self.fans);
        for (fan, _) in &fans {
            for &corner in fan {
                let (v, before, after) = (self.at(corner), self.before(corner), self.after(corner));
                let p = geom.vertex_pos(v);
                let step = |to: u32| {
                    let q = geom.vertex_pos(to);
                    let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    let t = width.min(len * 0.45) / len;
                    (t, [d[0] * t, d[1] * t, d[2] * t])
                };
                let ((t0, d0), (t1, d1)) = (step(before), step(after));
                let mut slide = |to: u32, t: f32, d: [f32; 3], geom: &mut GeometryStore, topo: &mut HalfEdgeMesh| {
                    *on_edge.entry((v, to)).or_insert_with(|| {
                        let nv = geom.push_vertex([p[0] + d[0], p[1] + d[1], p[2] + d[2]]);
                        topo.add_vertex();
                        self.carry.vert_between(nv, v, to, t);
                        nv
                    })
                };
                let into = self.beveled.contains(&(before, v));
                let out = self.beveled.contains(&(v, after));
                let chain = match (into, out) {
                    (true, true) => {
                        let nv = geom.push_vertex([p[0] + d0[0] + d1[0], p[1] + d0[1] + d1[1], p[2] + d0[2] + d1[2]]);
                        topo.add_vertex();
                        self.carry.vert(nv, &[(v, 1.0 - t0 - t1), (before, t0), (after, t1)]);
                        vec![nv]
                    }
                    (true, false) => vec![slide(after, t1, d1, geom, topo)],
                    (false, true) => vec![slide(before, t0, d0, geom, topo)],
                    (false, false) => vec![slide(before, t0, d0, geom, topo), slide(after, t1, d1, geom, topo)],
                };
                self.chains[corner.0][corner.1] = chain;
            }
        }
        self.fans = fans;
    }

    /// The strip of quads along every beveled edge, with the face each comes from.
    fn strips(&mut self, geom: &mut GeometryStore, topo: &mut HalfEdgeMesh, segments: usize, profile: f32) -> Vec<(Vec<u32>, Vec<u32>)> {
        // The exponent of the superellipse: a profile of 0.5 gives 2, a circle.
        let exponent = (-LN_2 / (1.0 - profile.clamp(0.05, 0.99)).ln()).clamp(0.25, 8.0);
        let mut strips = Vec::new();
        for f in 0..self.rings.len() {
            for i in 0..self.rings[f].len() {
                let (a, b) = (self.at((f, i)), self.after((f, i)));
                if a > b || !self.beveled.contains(&(a, b)) {
                    continue;
                }
                let j = (i + 1) % self.rings[f].len();
                let (g, k) = self.corner_of[&(b, a)];
                let l = (k + 1) % self.rings[g].len();
                let from = self.chains[f][i][0];
                let to = self.chains[g][l][0];
                let at_a = self.profile(geom, topo, a, from, to, segments, exponent);
                let from = self.chains[f][j][0];
                let to = self.chains[g][k][0];
                let at_b = self.profile(geom, topo, b, from, to, segments, exponent);
                for s in 0..segments {
                    let from = if s * 2 < segments { [f, g] } else { [g, f] };
                    strips.push((vec![at_b[s], at_a[s], at_a[s + 1], at_b[s + 1]], from.map(|f| self.faces[f]).to_vec()));
                }
            }
        }
        strips
    }

    /// The `segments + 1` points at vertex `v` that bow from `from` to `to` towards where `v` was.
    #[allow(clippy::too_many_arguments)]
    fn profile(&mut self, geom: &mut GeometryStore, topo: &mut HalfEdgeMesh, v: u32, from: u32, to: u32, segments: usize, exponent: f32) -> Vec<u32> {
        if let Some(points) = self.profiles.get(&(v, from, to)) {
            return points.clone();
        }
        let mut points = vec![from];
        for s in 1..segments {
            if from == to {
                points.push(from);
                continue;
            }
            let (sin, cos) = (s as f32 / segments as f32 * FRAC_PI_2).sin_cos();
            let (w0, w1) = (1.0 - sin.powf(2.0 / exponent), 1.0 - cos.powf(2.0 / exponent));
            let (o, p, q) = (geom.vertex_pos(v), geom.vertex_pos(from), geom.vertex_pos(to));
            let nv = geom.push_vertex(std::array::from_fn(|k| o[k] + (p[k] - o[k]) * w0 + (q[k] - o[k]) * w1));
            topo.add_vertex();
            self.carry.vert(nv, &[(v, 1.0 - w0 - w1), (from, w0), (to, w1)]);
            points.push(nv);
        }
        points.push(to);
        self.profiles.insert((v, to, from), points.iter().rev().copied().collect());
        self.profiles.insert((v, from, to), points.clone());
        points
    }

    /// Closes the opening that is left where a vertex was, with the faces around it.
    fn close_fans(&mut self) -> Vec<(Vec<u32>, Vec<u32>)> {
        let mut caps = Vec::new();
        for (fan, closed) in std::mem::take(&mut self.fans) {
            let v = self.at(fan[0]);
            let mut ring: Vec<u32> = Vec::new();
            let mut strips = Vec::new();
            for (n, &corner) in fan.iter().enumerate() {
                let chain = &self.chains[corner.0][corner.1];
                ring.extend(chain.iter().rev());
                if self.sides(corner).0 && (closed || n + 1 < fan.len()) {
                    let next = fan[(n + 1) % fan.len()];
                    let to = self.chains[next.0][next.1][0];
                    let points = self.profiles[&(v, chain[0], to)].clone();
                    ring.extend(&points[1..points.len() - 1]);
                    strips.push(points);
                }
            }
            if strips.len() == 1 && closed && fan.len() == 3 {
                // One face is left at the end of the strip: it takes the shape of the strip.
                if let Some(&(f, i)) = fan.iter().find(|&&corner| self.sides(corner) == (false, false)) {
                    self.chains[f][i] = strips.remove(0);
                    continue;
                }
            }
            ring.dedup();
            if ring.len() > 1 && ring.first() == ring.last() {
                ring.pop();
            }
            // Two strips that run into each other, or one that ends at a border, leave nothing open.
            let mut distinct = ring.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let runs_through = distinct.len() < ring.len() || (!closed && strips.len() == 1 && ring.len() == strips[0].len());
            if ring.len() >= 3 && !runs_through {
                caps.push((ring, fan.iter().map(|&(f, _)| self.faces[f]).collect()));
            }
        }
        caps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_sculpt_grid;

    #[test]
    fn bevel_of_only_touches_local_incident_faces_independent_of_mesh_size() {
        let mut small = make_sculpt_grid(4.0, 4.0, 4, 4);
        let mut large = make_sculpt_grid(4.0, 4.0, 40, 40);
        small.ensure_topology();
        large.ensure_topology();
        let pick_center_edge = |m: &crate::scene::Mesh| -> u32 {
            let t = m.topo.as_ref().unwrap();
            t.edge_alive
                .iter_ones()
                .filter(|&e| t.edge_radial_count(e) == 2)
                .min_by(|&e0, &e1| {
                    let mid = |e: u32| {
                        let (a, b) = (t.edge_v0[e as usize] as usize, t.edge_v1[e as usize] as usize);
                        let mx = 0.5 * (m.geom.px[a] + m.geom.px[b]);
                        let mz = 0.5 * (m.geom.pz[a] + m.geom.pz[b]);
                        mx * mx + mz * mz
                    };
                    mid(e0).total_cmp(&mid(e1))
                })
                .unwrap()
        };
        let e_small = pick_center_edge(&small);
        let e_large = pick_center_edge(&large);
        let b_small = Bevel::of(small.topo.as_ref().unwrap(), &[e_small], Carry::new(&small.geom, small.topo.as_ref(), &small.attrs));
        let b_large = Bevel::of(large.topo.as_ref().unwrap(), &[e_large], Carry::new(&large.geom, large.topo.as_ref(), &large.attrs));
        assert_eq!(b_small.faces.len(), 10, "interior triangulated-grid edge has 10 incident triangles");
        assert_eq!(b_large.faces.len(), b_small.faces.len(), "bevel scope must not grow with mesh size");
    }
}
