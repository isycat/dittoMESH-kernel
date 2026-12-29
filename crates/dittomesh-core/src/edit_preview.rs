//! What loop cuts and slides would draw, without changing the mesh. The places come from the same code as the edits.

use crate::attr::AttributeStore;
use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::edit::quad_ring;
use crate::edit_b5::{loop_cut_places, loop_cut_start};
use crate::geometry::GeometryStore;
use crate::topology::HalfEdgeMesh;

pub type Line = [[f32; 3]; 2];

/// An edge that a slide moves or turns: where it lies, and where it would lie.
pub type SlidLine = [Line; 2];

/// The edges that `loop_cut_multi` would add across faces. There are none without `start_edge` or a selected edge.
pub(crate) fn loop_cut_lines(
    geom: &GeometryStore,
    topo: &HalfEdgeMesh,
    attrs: &AttributeStore,
    start_edge: u32,
    cuts: u32,
    offset: f32,
) -> Vec<Line> {
    let Some(start) = loop_cut_start(topo, attrs, start_edge) else { return Vec::new() };
    let places = loop_cut_places(cuts, offset);
    let (ring_edges, ring_faces) = quad_ring(topo, start);
    let measured_from: DetHashMap<u32, u32> = ring_edges.into_iter().collect();
    // The cuts of the edge from `a` to `b`, in that order.
    let crossings = |a: u32, b: u32| -> Option<Vec<[f32; 3]>> {
        let from = *measured_from.get(&topo.find_edge(a, b)?)?;
        let (p, q) = if from == a { (geom.vertex_pos(a), geom.vertex_pos(b)) } else { (geom.vertex_pos(b), geom.vertex_pos(a)) };
        let mut points: Vec<[f32; 3]> = places.iter().map(|&t| [0, 1, 2].map(|k| p[k] + (q[k] - p[k]) * t)).collect();
        if from != a {
            points.reverse();
        }
        Some(points)
    };
    let mut lines = Vec::with_capacity(ring_faces.len() * places.len());
    let mut poly = Vec::with_capacity(4);
    for f in ring_faces {
        topo.face_vertices(f, &mut poly);
        let across = (0..2).find_map(|i| Some((crossings(poly[i], poly[i + 1])?, crossings(poly[(i + 3) % 4], poly[i + 2])?)));
        if let Some((near, far)) = across {
            lines.extend(near.into_iter().zip(far).map(|(a, b)| [a, b]));
        }
    }
    lines
}

/// The selected edges before and after `moves`.
pub(crate) fn edge_slide_lines(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &AttributeStore, moves: &[(u32, [f32; 3])]) -> Vec<SlidLine> {
    if moves.is_empty() {
        return Vec::new();
    }
    let moved: DetHashMap<u32, [f32; 3]> = moves.iter().copied().collect();
    let mut lines = Vec::new();
    for e in attrs.edge_select.iter_ones().filter(|&e| topo.edge_alive.get(e as usize)) {
        let ends = [topo.edge_v0[e as usize], topo.edge_v1[e as usize]];
        let old = ends.map(|v| geom.vertex_pos(v));
        lines.push([old, [0, 1].map(|k| moved.get(&ends[k]).copied().unwrap_or(old[k]))]);
    }
    lines
}

/// The edges that end at a vertex of `moves`, before and after them.
pub(crate) fn vertex_slide_lines(geom: &GeometryStore, topo: &HalfEdgeMesh, moves: &[(u32, [f32; 3])]) -> Vec<SlidLine> {
    if moves.is_empty() {
        return Vec::new();
    }
    let mut moved: DetHashMap<u32, [f32; 3]> = det_map_with_capacity(moves.len());
    for &(v, p) in moves {
        moved.insert(v, p);
    }
    if geom.adjacency.valid && moves.len() * 8 < topo.total_edge_slots() {
        let mut incident: Vec<u32> = Vec::with_capacity(moves.len() * 6);
        for &(v, _) in moves {
            if (v as usize) < geom.vertex_count() {
                for &nb in geom.adjacency.neighbors_of(v) {
                    if let Some(e) = topo.find_edge(v, nb) {
                        incident.push(e);
                    }
                }
            }
        }
        incident.sort_unstable();
        incident.dedup();
        let mut lines = Vec::with_capacity(incident.len());
        for e in incident {
            let ends = [topo.edge_v0[e as usize], topo.edge_v1[e as usize]];
            let old = ends.map(|v| geom.vertex_pos(v));
            lines.push([old, [0, 1].map(|k| moved.get(&ends[k]).copied().unwrap_or(old[k]))]);
        }
        return lines;
    }
    let mut lines = Vec::new();
    for e in topo.edge_alive.iter_ones() {
        let ends = [topo.edge_v0[e as usize], topo.edge_v1[e as usize]];
        if ends.iter().any(|v| moved.contains_key(v)) {
            let old = ends.map(|v| geom.vertex_pos(v));
            lines.push([old, [0, 1].map(|k| moved.get(&ends[k]).copied().unwrap_or(old[k]))]);
        }
    }
    lines
}
