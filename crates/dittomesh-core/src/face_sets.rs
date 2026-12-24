//! Face groups: a number for each face, 0 for none, in the face column `FACE_SET`.

use std::collections::HashMap;

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::dirty::{DirtyFlags, DirtyTracker};
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::topology::HalfEdgeMesh;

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
fn number_sets(geom: &GeometryStore, attrs: &mut AttributeStore, mut set_of: impl FnMut(usize, [u32; 3]) -> u32) -> u32 {
    let mut numbers: HashMap<u32, i32> = HashMap::new();
    let groups = groups_mut(geom, attrs);
    groups.fill(0);
    for (face, triangle) in triangles(geom) {
        let next = numbers.len() as i32 + 1;
        groups[face] = *numbers.entry(set_of(face, triangle)).or_insert(next);
    }
    numbers.len() as u32
}

/// Makes every loose part of the mesh a group.
pub fn from_loose_parts(geom: &GeometryStore, attrs: &mut AttributeStore) -> u32 {
    let mut parts = Joined::new(geom.vertex_count());
    for (_, [a, b, c]) in triangles(geom) {
        parts.join(a, b);
        parts.join(b, c);
    }
    number_sets(geom, attrs, |_, [a, ..]| parts.root(a))
}

/// Makes a group of every region that sharp edges, or UV seams, enclose.
pub fn from_edge_boundaries(geom: &GeometryStore, topo: &HalfEdgeMesh, attrs: &mut AttributeStore, use_seams: bool) -> u32 {
    let borders = if use_seams { &attrs.edge_seam } else { &attrs.edge_sharp };
    let mut regions = Joined::new(face_slots(geom, attrs));
    let mut seen: HashMap<(u32, u32), u32> = HashMap::with_capacity(geom.tri_count() * 2);
    for (face, [a, b, c]) in triangles(geom) {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            let first = *seen.entry((a.min(b), a.max(b))).or_insert(face as u32);
            if first != face as u32 && !topo.find_edge(a, b).is_some_and(|edge| borders.get(edge as usize)) {
                regions.join(first, face as u32);
            }
        }
    }
    number_sets(geom, attrs, |face, _| regions.root(face as u32))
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
pub fn assign_inside(geom: &GeometryStore, attrs: &mut AttributeStore, group: i32, inside: impl Fn([f32; 3]) -> bool) -> u32 {
    let is_in: Vec<bool> = (0..geom.vertex_count()).map(|v| inside([geom.px[v], geom.py[v], geom.pz[v]])).collect();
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
}
