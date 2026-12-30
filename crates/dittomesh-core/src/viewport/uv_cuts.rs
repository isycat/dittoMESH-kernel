//! The edges along which the UVs of a mesh are cut, so that both viewports show the borders of its UV
//! islands even where no seam was marked.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::SharedMut;
use super::refresh::{bits, fingerprint};
use crate::attr::{AttrDomain, semantic};
use crate::pool::parallel_for;
use crate::scene::Mesh;

/// How far apart the UVs of two triangles may be along an edge that still counts as joined.
pub(super) const JOINED: f32 = 1e-4;

/// The cut edges of a mesh. Which triangles meet at an edge is worked out once for the same triangles, so
/// that following a drag of the UVs only compares UVs.
#[derive(Debug, Clone, Default)]
pub(super) struct UvCutEdges {
    triangles: u64,
    uvs: u64,
    /// For the edge that starts at each triangle corner, the corner where the first triangle with the
    /// same edge has it.
    first_use: Vec<u32>,
    /// The cut edges by their lower vertex: those of `v` lead to `ends[starts[v]..starts[v + 1]]`. Both
    /// are empty when nothing is cut.
    starts: Vec<u32>,
    ends: Vec<u32>,
}

/// The corners at the lower and at the higher vertex of the edge that starts at corner `c`.
pub(super) fn edge_corners(triangles: &[u32], c: usize) -> (usize, usize) {
    let next = if c % 3 == 2 { c - 2 } else { c + 1 };
    if triangles[c] < triangles[next] { (c, next) } else { (next, c) }
}

pub(super) fn first_uses(triangles: &[u32], vertex_count: usize) -> Vec<u32> {
    // Sorted by lower vertex in one counting pass, which keeps the order of the corners.
    let n = triangles.len();
    let tc = n / 3;
    let mut starts = vec![0u32; vertex_count + 1];
    for t in 0..tc {
        let base = t * 3;
        let v0 = triangles[base];
        let v1 = triangles[base + 1];
        let v2 = triangles[base + 2];
        starts[v0.min(v1) as usize + 1] += 1;
        starts[v1.min(v2) as usize + 1] += 1;
        starts[v2.min(v0) as usize + 1] += 1;
    }
    for v in 0..vertex_count {
        starts[v + 1] += starts[v];
    }
    let mut next = starts.clone();
    let mut uses: Vec<(u32, u32)> = Vec::with_capacity(n);
    // SAFETY: `(u32, u32)` is Copy, `starts[vertex_count] == tc * 3`, and every index `0..tc * 3` is written once below.
    unsafe { uses.set_len(tc * 3) };
    for t in 0..tc {
        let base = t * 3;
        let v0 = triangles[base];
        let v1 = triangles[base + 1];
        let v2 = triangles[base + 2];
        let edges = [(v0, v1, base as u32), (v1, v2, (base + 1) as u32), (v2, v0, (base + 2) as u32)];
        for (a, b, c) in edges {
            let (low, high) = if a < b { (a, b) } else { (b, a) };
            let at = &mut next[low as usize];
            uses[*at as usize] = (high, c);
            *at += 1;
        }
    }
    let mut first_use: Vec<u32> = Vec::with_capacity(tc * 3);
    // SAFETY: `u32` is Copy and every corner `c` in `0..tc * 3` appears once across `uses` and is written in `parallel_for`.
    unsafe { first_use.set_len(tc * 3) };
    let out = SharedMut(first_use.as_mut_ptr());
    parallel_for(vertex_count, 4096, |first, last| {
        let out = &out;
        for v in first..last {
            let around = &uses[starts[v] as usize..starts[v + 1] as usize];
            for &(high, c) in around {
                let earliest = around.iter().find(|edge| edge.0 == high).map_or(c, |edge| edge.1);
                // SAFETY: the edge at every corner has one lower vertex, which belongs to one chunk.
                unsafe { *out.0.add(c as usize) = earliest };
            }
        }
    });
    first_use
}

impl UvCutEdges {
    pub(super) fn sync(&mut self, mesh: &Mesh) {
        let triangles = &mesh.geom.tri_indices;
        let vertex_count = mesh.geom.vertex_count();
        let uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|uvs| !uvs.is_empty() && uvs.len() == triangles.len());
        let Some(uvs) = uvs else {
            *self = Self::default();
            return;
        };
        let key = fingerprint(triangles);
        let same_triangles = self.triangles == key && self.first_use.len() == triangles.len();
        if !same_triangles {
            self.first_use = first_uses(triangles, vertex_count);
            self.triangles = key;
        }
        let uv_key = fingerprint(bits(uvs.as_flattened()));
        if same_triangles && self.uvs == uv_key {
            return;
        }
        self.uvs = uv_key;

        let first_use = &self.first_use;
        let is_cut = |c: usize| {
            let first = first_use[c] as usize;
            if first == c {
                return false;
            }
            let ((a, b), (first_a, first_b)) = (edge_corners(triangles, c), edge_corners(triangles, first));
            let [a, b, first_a, first_b] = [a, b, first_a, first_b].map(|corner| uvs[corner]);
            let apart = (first_a[0] - a[0]).abs() + (first_a[1] - a[1]).abs() + (first_b[0] - b[0]).abs() + (first_b[1] - b[1]).abs();
            apart > JOINED
        };
        const BLOCK: usize = 1 << 12;
        let blocks: Vec<AtomicBool> = std::iter::repeat_with(|| AtomicBool::new(false)).take(triangles.len().div_ceil(BLOCK)).collect();
        parallel_for(blocks.len(), 1, |first, last| {
            for block in first..last {
                let end = ((block + 1) * BLOCK).min(triangles.len());
                blocks[block].store((block * BLOCK..end).any(is_cut), Relaxed);
            }
        });
        let mut cuts: Vec<(u32, u32)> = Vec::new();
        for (block, _) in blocks.iter().enumerate().filter(|(_, any)| any.load(Relaxed)) {
            let end = ((block + 1) * BLOCK).min(triangles.len());
            cuts.extend((block * BLOCK..end).filter(|&c| is_cut(c)).map(|c| {
                let (low, high) = edge_corners(triangles, c);
                (triangles[low], triangles[high])
            }));
        }
        self.starts.clear();
        self.ends.clear();
        if cuts.is_empty() {
            return;
        }
        cuts.sort_unstable();
        cuts.dedup();
        self.starts.resize(vertex_count + 1, 0);
        for &(low, high) in &cuts {
            self.starts[low as usize + 1] += 1;
            self.ends.push(high);
        }
        for v in 0..vertex_count {
            self.starts[v + 1] += self.starts[v];
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    pub(super) fn contains(&self, a: u32, b: u32) -> bool {
        let low = a.min(b) as usize;
        match self.starts.get(low..low + 2) {
            Some(&[start, end]) => self.ends[start as usize..end as usize].contains(&a.max(b)),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::*;
    use crate::primitives::{make_cube, make_icosphere};

    /// Looks every edge up by its vertices.
    fn cuts_one_by_one(mesh: &Mesh) -> HashSet<(u32, u32)> {
        let uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap();
        let mut seen = HashMap::new();
        let mut cuts = HashSet::new();
        for (t, v) in mesh.geom.tri_indices.chunks_exact(3).enumerate() {
            for (k, next) in [(0, 1), (1, 2), (2, 0)] {
                let (low, high) = if v[k] < v[next] { (k, next) } else { (next, k) };
                let now = [uvs[t * 3 + low], uvs[t * 3 + high]];
                let first: &[[f32; 2]; 2] = seen.entry((v[low], v[high])).or_insert(now);
                let apart: f32 = first.as_flattened().iter().zip(now.as_flattened()).map(|(a, b)| (a - b).abs()).sum();
                if apart > JOINED {
                    cuts.insert((v[low], v[high]));
                }
            }
        }
        cuts
    }

    fn assert_right(cuts: &UvCutEdges, mesh: &Mesh, what: &str) -> usize {
        let expected = cuts_one_by_one(mesh);
        let corners = mesh.geom.tri_indices.len();
        for c in 0..corners {
            let (low, high) = edge_corners(&mesh.geom.tri_indices, c);
            let edge = (mesh.geom.tri_indices[low], mesh.geom.tri_indices[high]);
            assert_eq!(cuts.contains(edge.1, edge.0), expected.contains(&edge), "{what}: {edge:?}");
        }
        expected.len()
    }

    #[test]
    fn cut_edges_follow_the_uvs_and_the_triangles() {
        let mut cuts = UvCutEdges::default();
        for mut mesh in [make_icosphere(1.0, 4), make_cube(1.0)] {
            cuts.sync(&mesh);
            assert!(!cuts.contains(0, 1), "nothing is cut without UVs");
            mesh.uv_project_box(1.0);
            cuts.sync(&mesh);
            assert!(assert_right(&cuts, &mesh, "projected") > 0);
            assert!(mesh.uv_select_island_at(0.3, 0.3, false) > 0);
            mesh.uv_transform_selected(0.2, 0.1, 0.3, 1.0, 1.0, false);
            cuts.sync(&mesh);
            assert!(assert_right(&cuts, &mesh, "moved") > 0);
        }
    }
}
