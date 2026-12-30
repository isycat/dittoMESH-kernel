//! Face groups: a number for each face, 0 for none, in the face column `FACE_SET`.

use std::ops::Range;

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::topology::{HalfEdgeMesh, NONE};

/// The face of each triangle.
fn face_of(geom: &GeometryStore, triangle: usize) -> usize {
    geom.tri_to_face.get(triangle).map_or(triangle, |&face| face as usize)
}

fn triangles(geom: &GeometryStore) -> impl Iterator<Item = (usize, [u32; 3])> + '_ {
    geom.tri_indices.chunks_exact(3).enumerate().map(|(t, tri)| (face_of(geom, t), [tri[0], tri[1], tri[2]]))
}

/// The places that a face column of the mesh needs.
fn face_slots(geom: &GeometryStore, attrs: &AttributeStore) -> usize {
    let used = (0..geom.tri_count()).map(|t| face_of(geom, t) + 1).max().unwrap_or(0);
    used.max(attrs.face_select.len()).max(groups(attrs).len())
}

fn groups(attrs: &AttributeStore) -> &[i32] {
    attrs.get_i32(AttrDomain::Face, semantic::FACE_SET).unwrap_or(&[])
}

fn group_of(groups: &[i32], face: usize) -> i32 {
    groups.get(face).copied().unwrap_or(0)
}

fn groups_mut<'a>(geom: &GeometryStore, attrs: &'a mut AttributeStore) -> &'a mut Vec<i32> {
    let slots = face_slots(geom, attrs);
    let AttrColumn::I32(groups) = attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, slots) else {
        unreachable!("the column was just made of this type")
    };
    groups
}

/// A number that no group has yet.
pub fn unused_group(attrs: &AttributeStore) -> i32 {
    groups(attrs).iter().copied().max().unwrap_or(0).max(0) + 1
}

/// Sets of faces or vertices that are joined pair by pair.
struct Joined(Vec<u32>);

impl Joined {
    fn new(count: usize) -> Self {
        Self((0..count as u32).collect())
    }

    fn root(&mut self, mut of: u32) -> u32 {
        while self.0[of as usize] != of {
            let up = self.0[self.0[of as usize] as usize];
            self.0[of as usize] = up;
            of = up;
        }
        of
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// Gives each set of faces its own group, numbered from 1 in the order of the triangles.
fn number_sets(
    geom: &GeometryStore,
    attrs: &mut AttributeStore,
    id_bound: usize,
    mut set_of: impl FnMut(usize, [u32; 3]) -> u32,
) -> u32 {
    let mut numbers = vec![0i32; id_bound];
    let mut next_group = 0i32;
    let groups = groups_mut(geom, attrs);
    groups.fill(0);
    for (face, triangle) in triangles(geom) {
        let key = set_of(face, triangle) as usize;
        let id = numbers[key];
        let assigned = if id != 0 {
            id
        } else {
            next_group += 1;
            numbers[key] = next_group;
            next_group
        };
        groups[face] = assigned;
    }
    next_group as u32
}

/// Makes every loose part of the mesh a group.
pub fn from_loose_parts(geom: &GeometryStore, attrs: &mut AttributeStore) -> u32 {
    let vc = geom.vertex_count();
    let mut parts = Joined::new(vc);
    for (_, [a, b, c]) in triangles(geom) {
        parts.join(a, b);
        parts.join(b, c);
    }
    number_sets(geom, attrs, vc, |_, [a, ..]| parts.root(a))
}

/// Makes a group of every region that sharp edges, or UV seams, enclose.
pub fn from_edge_boundaries(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, use_seams: bool) -> u32 {
    let borders = if use_seams { &attrs.edge_seam } else { &attrs.edge_sharp };
    let slots = face_slots(geom, attrs);
    let mut regions = Joined::new(slots);
    for e in topo.edge_alive.iter_ones() {
        if borders.get(e as usize) {
            continue;
        }
        let start = topo.edge_he[e as usize];
        if start == NONE {
            continue;
        }
        let mut first_face = NONE;
        let mut h = start;
        let mut guard = 0usize;
        loop {
            let f = topo.he_face[h as usize];
            if f != NONE && (f as usize) < slots && topo.face_alive.get(f as usize) {
                if first_face == NONE {
                    first_face = f;
                } else if f != first_face {
                    regions.join(first_face, f);
                }
            }
            h = topo.he_radial_next[h as usize];
            guard += 1;
            if h == start || h == NONE || guard > 1024 {
                break;
            }
        }
    }
    number_sets(geom, attrs, slots, |face, _| regions.root(face as u32))
}

/// Grows or shrinks a group by one ring of faces, and gives the number of faces that changed.
pub fn grow_or_shrink(geom: &GeometryStore, attrs: &mut AttributeStore, group: i32, grow: bool) -> u32 {
    let groups = groups_mut(geom, attrs);
    // At each vertex, the group that spreads from there to the faces around it.
    let mut spreads: Vec<Option<i32>> = vec![None; geom.vertex_count()];
    for (face, triangle) in triangles(geom) {
        if (groups[face] == group) == grow {
            triangle.iter().for_each(|&v| spreads[v as usize] = spreads[v as usize].or(Some(groups[face])));
        }
    }
    let mut changed = 0;
    for (face, triangle) in triangles(geom) {
        if (groups[face] == group) != grow
            && let Some(to) = triangle.iter().find_map(|&v| spreads[v as usize])
        {
            groups[face] = to;
            changed += 1;
        }
    }
    changed
}

/// Shows only the faces of a group, or all if the others are hidden already. Gives the number of
/// faces hidden.
pub fn isolate(geom: &GeometryStore, attrs: &mut AttributeStore, group: i32) -> u32 {
    let slots = face_slots(geom, attrs);
    attrs.face_hide.resize(slots, false);
    attrs.vert_hide.resize(geom.vertex_count(), false);
    let kept: Vec<bool> = (0..slots).map(|face| group_of(groups(attrs), face) == group).collect();
    if !triangles(geom).any(|(face, _)| kept[face]) {
        return 0;
    }
    let isolated = triangles(geom).all(|(face, _)| attrs.face_hide.get(face) != kept[face]);
    attrs.face_hide.clear_all();
    attrs.vert_hide.clear_all();
    if isolated {
        return 0;
    }
    attrs.vert_hide.set_all();
    for (face, triangle) in triangles(geom) {
        attrs.face_hide.set(face, !kept[face]);
        if kept[face] {
            triangle.iter().for_each(|&v| attrs.vert_hide.set(v as usize, false));
        }
    }
    attrs.face_hide.count_ones() as u32
}

/// Gives a group to the faces that lie inside with all their vertices.
pub fn assign_inside(geom: &GeometryStore, attrs: &mut AttributeStore, group: i32, inside: impl Fn([f32; 3]) -> bool + Sync) -> u32 {
    let vc = geom.vertex_count();
    let is_in: Vec<bool> = if vc >= 8_192 {
        let mut flags = Vec::with_capacity(vc);
        // SAFETY: `bool` is Copy; `parallel_for` writes every index `0..vc` before read.
        unsafe { flags.set_len(vc) };
        let dst_p = flags.as_mut_ptr() as usize;
        let inside_ref = &inside;
        parallel_for(vc, 2048, |beg, end| unsafe {
            let dst = dst_p as *mut bool;
            for v in beg..end {
                *dst.add(v) = inside_ref([geom.px[v], geom.py[v], geom.pz[v]]);
            }
        });
        flags
    } else {
        (0..vc).map(|v| inside([geom.px[v], geom.py[v], geom.pz[v]])).collect()
    };
    let groups = groups_mut(geom, attrs);
    let mut whole = vec![true; groups.len()];
    for (face, triangle) in triangles(geom) {
        whole[face] &= triangle.iter().all(|&v| is_in[v as usize]);
    }
    let mut assigned = 0;
    for (face, _) in triangles(geom) {
        if std::mem::take(&mut whole[face]) {
            groups[face] = group;
            assigned += 1;
        }
    }
    assigned
}

/// Gives a group to the triangles from `first` on.
pub fn assign_from_triangle(geom: &GeometryStore, attrs: &mut AttributeStore, group: i32, first: usize) {
    let groups = groups_mut(geom, attrs);
    (first..geom.tri_count()).for_each(|t| groups[face_of(geom, t)] = group);
}

/// Sets the sculpt mask on all vertices of a group's faces, and gives their number.
pub fn mask(geom: &GeometryStore, attrs: &mut AttributeStore, dirty: &mut DirtyTracker, group: i32, value: f32) -> u32 {
    let mut of_group = vec![false; geom.vertex_count()];
    let groups = groups(attrs);
    for (face, triangle) in triangles(geom) {
        if group_of(groups, face) == group {
            triangle.iter().for_each(|&v| of_group[v as usize] = true);
        }
    }
    let count = of_group.iter().filter(|&&of| of).count() as u32;
    if count > 0 {
        attrs.set_mask_enabled(true);
        let mask = attrs.ensure_sculpt_mask(geom.vertex_count());
        for (mask, _) in mask.iter_mut().zip(of_group).filter(|(_, of)| *of) {
            *mask = value.clamp(0.0, 1.0);
        }
        dirty.mark_attribute_dirty(DirtyFlags::MASK, None);
    }
    count
}

/// Gives a group to the faces under a brush: those with a corner or their middle inside it.
pub fn paint(geom: &GeometryStore, attrs: &mut AttributeStore, pbvh: &Pbvh, leaves: &[u32], center: [f32; 3], radius: f32, group: i32) -> u32 {
    // The column is long enough after the first dab, and each dab then costs only what it covers.
    let largest = |li: u32| pbvh.leaf_tris_slice(li as usize).iter().map(|&t| face_of(geom, t as usize)).max();
    let needed = leaves.iter().filter_map(|&li| largest(li)).max().map_or(0, |face| face + 1);
    if groups(attrs).len() < needed {
        groups_mut(geom, attrs);
    }
    let Some(AttrColumn::I32(groups)) = attrs.get_mut(AttrDomain::Face, semantic::FACE_SET) else { return 0 };
    let near = |p: [f32; 3]| (0..3).map(|k| (p[k] - center[k]).powi(2)).sum::<f32>() <= radius * radius;
    let mut painted = 0;
    for &triangle in leaves.iter().flat_map(|&li| pbvh.leaf_tris_slice(li as usize)) {
        let Some(corners) = geom.tri_indices.get(triangle as usize * 3..triangle as usize * 3 + 3) else { continue };
        let at = |v: u32| [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]];
        let [a, b, c] = [at(corners[0]), at(corners[1]), at(corners[2])];
        let middle = [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0);
        let face = face_of(geom, triangle as usize);
        if groups[face] != group && [a, b, c, middle].into_iter().any(near) {
            groups[face] = group;
            painted += 1;
        }
    }
    painted
}

/// How many triangles one thread looks at in a row.
const FILL_CHUNK: usize = 16_384;
/// Three corners of a position and a colour.
pub const FILL_FLOATS: usize = 21;

/// See `Mesh::face_group_fill`.
pub fn fill(geom: &GeometryStore, attrs: &AttributeStore, group: i32, rgba: [f32; 4], out: Option<&mut [f32]>) -> usize {
    let groups = groups(attrs);
    let inside = |triangles: Range<usize>| triangles.filter(|&t| group_of(groups, face_of(geom, t)) == group);
    let total = geom.tri_count();
    let n_chunks = total.div_ceil(FILL_CHUNK);
    let mut counts = vec![0usize; n_chunks];
    if n_chunks >= 2 {
        let counts_p = counts.as_mut_ptr() as usize;
        parallel_for(n_chunks, 1, |c0, c1| unsafe {
            let dst = counts_p as *mut usize;
            for chunk in c0..c1 {
                let start = chunk * FILL_CHUNK;
                *dst.add(chunk) = inside(start..(start + FILL_CHUNK).min(total)).count();
            }
        });
    } else if n_chunks == 1 {
        counts[0] = inside(0..total).count();
    }
    let mut offsets = Vec::with_capacity(n_chunks);
    let mut sum = 0usize;
    for &count in &counts {
        offsets.push(sum);
        sum += count;
    }
    if let Some(out) = out {
        let cap_tris = out.len() / FILL_FLOATS;
        let out_p = out.as_mut_ptr() as usize;
        let counts_ref = &counts;
        let offsets_ref = &offsets;
        parallel_for(n_chunks, 1, |first, last| unsafe {
            for chunk in first..last {
                let off = offsets_ref[chunk];
                if off >= cap_tris {
                    continue;
                }
                let take = counts_ref[chunk].min(cap_tris - off);
                if take == 0 {
                    continue;
                }
                let part = std::slice::from_raw_parts_mut((out_p as *mut f32).add(off * FILL_FLOATS), take * FILL_FLOATS);
                let start = chunk * FILL_CHUNK;
                for (corners, t) in part.chunks_exact_mut(FILL_FLOATS).zip(inside(start..(start + FILL_CHUNK).min(total))) {
                    for (corner, &v) in corners.chunks_exact_mut(7).zip(&geom.tri_indices[t * 3..t * 3 + 3]) {
                        let v = v as usize;
                        corner[..3].copy_from_slice(&[geom.px[v], geom.py[v], geom.pz[v]]);
                        corner[3..].copy_from_slice(&rgba);
                    }
                }
            }
        });
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::scene::{Mesh, MeshMode};
    use crate::sculpt::{BrushKind, BrushParams};

    fn two_grids() -> Mesh {
        let mut mesh = primitives::make_grid(2.0, 2.0, 4, 4);
        let (vertices, faces) = (mesh.geom.vertex_count() as u32, 16);
        for v in 0..vertices as usize {
            mesh.geom.push_vertex([mesh.geom.px[v] + 5.0, mesh.geom.py[v], mesh.geom.pz[v]]);
        }
        for t in 0..mesh.geom.tri_count() {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.geom.tri_indices[t * 3 + k] + vertices);
            let face = mesh.geom.tri_to_face[t] + faces;
            mesh.geom.push_triangle(a, b, c, face);
        }
        mesh.topo = None;
        mesh.geom.recompute_normals_full();
        mesh.pbvh.invalidate();
        mesh.ensure_topology();
        mesh
    }

    #[test]
    fn loose_parts_become_groups_that_can_be_listed_masked_and_isolated() {
        let mut mesh = two_grids();
        assert_eq!(mesh.face_set_init_from_loose_parts(), 2);
        assert_eq!(mesh.list_face_groups(), [(1, 16), (2, 16)]);
        assert_eq!(mesh.mask_by_face_set(2, 1.0), 25);
        let mask = mesh.attrs.sculpt_mask().unwrap();
        assert!((0..50).all(|v| (mask[v] == 1.0) == (mesh.geom.px[v] > 2.5)));
        assert_eq!(mesh.face_set_hide_toggle(1), 16);
        assert!((0..50).all(|v| mesh.attrs.vert_hide.get(v) == (mesh.geom.px[v] > 2.5)));
        assert_eq!(mesh.face_set_hide_toggle(1), 0);
        assert_eq!((mesh.attrs.face_hide.count_ones(), mesh.attrs.vert_hide.count_ones()), (0, 0));
        assert_eq!(mesh.face_set_hide_toggle(9), 0, "a group without faces hides nothing");
    }

    #[test]
    fn seams_part_groups_and_groups_grow_and_shrink_by_a_ring() {
        let mut mesh = primitives::make_grid(4.0, 4.0, 4, 4);
        mesh.ensure_topology();
        let topo = mesh.topo.as_ref().unwrap();
        mesh.attrs.edge_seam.resize(topo.total_edge_slots(), false);
        for edge in 0..topo.total_edge_slots() {
            let middle = [topo.edge_v0[edge], topo.edge_v1[edge]].iter().all(|&v| mesh.geom.px[v as usize].abs() < 1e-5);
            mesh.attrs.edge_seam.set(edge, middle);
        }
        assert_eq!(mesh.face_set_init_from_uv_seams(), 2);
        assert_eq!(mesh.list_face_groups(), [(1, 8), (2, 8)]);
        assert_eq!(mesh.face_set_grow_shrink(1, true), 4);
        assert_eq!(mesh.list_face_groups(), [(1, 12), (2, 4)]);
        mesh.face_set_grow_shrink(1, false);
        assert_eq!(mesh.list_face_groups(), [(1, 8), (2, 8)]);
    }

    #[test]
    fn the_face_set_brush_adds_a_group_and_keeps_the_others() {
        let mut mesh = two_grids();
        mesh.face_set_init_from_loose_parts();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::FaceSet, [-0.75, 0.0, -0.75]);
        let params = BrushParams { kind: BrushKind::FaceSet, radius: 0.2, secondary: 7.0, ..Default::default() };
        let before = mesh.dirty.attribute_generation;
        assert!(mesh.sculpt_dab([-0.75, 0.0, -0.75], [0.0, 1.0, 0.0], params).modified_vertices > 0);
        mesh.end_sculpt_stroke();
        assert_ne!(mesh.dirty.attribute_generation, before);
        assert_eq!(mesh.list_face_groups(), [(1, 15), (2, 16), (7, 1)]);
        assert_eq!(unused_group(&mesh.attrs), 8);

        mesh.begin_sculpt_stroke(BrushKind::FaceSet, [-0.75, 0.0, -0.75]);
        mesh.sculpt_dab([-0.75, 0.0, -0.75], [0.0, 1.0, 0.0], BrushParams { invert: 1, ..params });
        mesh.end_sculpt_stroke();
        assert_eq!(mesh.list_face_groups(), [(0, 1), (1, 15), (2, 16)]);
    }

    #[test]
    fn the_fill_of_a_group_is_its_triangles() {
        let mut mesh = two_grids();
        let colour = [0.1, 0.2, 0.3, 0.4];
        assert_eq!(mesh.face_group_fill(0, colour, None), mesh.geom.tri_count(), "no groups yet");
        assert_eq!(mesh.face_group_fill(1, colour, None), 0);
        mesh.set_mode(MeshMode::Sculpt);
        mesh.sculpt_dab([-0.75, 0.0, -0.75], [0.0, 1.0, 0.0], BrushParams { kind: BrushKind::FaceSet, radius: 0.3, secondary: 1.0, ..Default::default() });
        let inside: Vec<usize> = (0..mesh.geom.tri_count()).filter(|&t| mesh.face_group_at_tri(t) == 1).collect();
        assert!(!inside.is_empty() && inside.len() < mesh.geom.tri_count());
        let mut out = vec![0.0; inside.len() * FILL_FLOATS];
        assert_eq!(mesh.face_group_fill(1, colour, Some(&mut out)), inside.len());
        let expected: Vec<f32> = inside
            .iter()
            .flat_map(|&t| mesh.geom.tri_indices[t * 3..t * 3 + 3].to_vec())
            .flat_map(|v| [mesh.geom.px[v as usize], mesh.geom.py[v as usize], mesh.geom.pz[v as usize], 0.1, 0.2, 0.3, 0.4])
            .collect();
        assert_eq!(out, expected);
        // A buffer that is too small gets whole triangles only, and the count stays the full one.
        let mut short = vec![9.0; FILL_FLOATS + 5];
        assert_eq!(mesh.face_group_fill(1, colour, Some(&mut short)), inside.len());
        assert_eq!((&short[..FILL_FLOATS], &short[FILL_FLOATS..]), (&expected[..FILL_FLOATS], &[9.0; 5][..]));
        assert_eq!(mesh.face_group_fill(0, colour, None), mesh.geom.tri_count() - inside.len());
    }
}
