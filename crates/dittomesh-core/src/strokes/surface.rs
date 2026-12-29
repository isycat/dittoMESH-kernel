//! The triangles of the model in a tree of boxes, to find what a ray meets and what lies near a point.

use super::{V3, add, cross, dot, length, scaled, sub, unit};
use crate::dynamesh::paint::face_slots;
use crate::hidden_backs::HiddenBacks;
use crate::scene::Mesh;

/// Rounding may leave a gap this wide between two triangles.
const EDGE: f32 = 1e-6;
const LEAF: usize = 4;
const TINY: f32 = 1e-12;
/// Boxes and triangles are met this much of the way later at most by rounding.
const ROUNDED_UP: f32 = 1.0 + 1e-6;
/// More than the halves that can wait, as each one has half of the triangles.
const DEEPEST: usize = 40;

/// A place on the model, and where that is on the texture. `texture_scale` is how long a side of the texture is on the model there.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceHit {
    pub position: V3,
    pub normal: V3,
    pub uv: [f32; 2],
    pub texture_scale: f32,
}

/// A triangle that a ray meets, and how much its second and third corner count there.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TriangleHit {
    pub(crate) triangle: usize,
    distance: f32,
    b: f32,
    c: f32,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    low: V3,
    high: V3,
    /// For a leaf, its first place in the order. For a branch, the node of its second half; the first one follows directly.
    link: u32,
    /// How many triangles a leaf has, or 0 for a branch.
    count: u32,
}

/// Whether all numbers are the same to the last bit.
fn is_same<const N: usize>(one: &[[f32; N]], other: &[[f32; N]]) -> bool {
    let bits = |of: &[f32; N]| of.map(f32::to_bits);
    one.len() == other.len() && one.iter().zip(other).all(|(a, b)| bits(a) == bits(b))
}

#[derive(Debug)]
pub struct PaintSurface {
    /// Three of each for every triangle.
    pub(crate) positions: Vec<V3>,
    pub(crate) normals: Vec<V3>,
    pub(crate) uvs: Vec<[f32; 2]>,
    pub(crate) slots: Vec<u32>,
    /// A ray goes through these, as a stroke does while it is painted.
    hidden_backs: HiddenBacks,
    tree: Tree,
}

/// Triangles in boxes, to find those near a place or a ray.
#[derive(Debug, Default)]
pub(crate) struct Tree {
    order: Vec<u32>,
    nodes: Vec<Node>,
}

/// What a surface is made from: three of each for every triangle, and the material slots of the triangles.
struct Corners {
    positions: Vec<V3>,
    normals: Vec<V3>,
    uvs: Vec<[f32; 2]>,
    slots: Vec<u32>,
}

impl PaintSurface {
    pub fn of(mesh: &Mesh) -> Self {
        Self::of_corners(Self::corners_of(mesh), mesh)
    }

    /// The surface of the mesh, or none if it is the `known` one.
    pub fn other_than(known: &Self, mesh: &Mesh) -> Option<Self> {
        let corners = Self::corners_of(mesh);
        let is_known = known.hidden_backs == mesh.hidden_backs
            && known.slots == corners.slots
            && is_same(&known.positions, &corners.positions)
            && is_same(&known.normals, &corners.normals)
            && is_same(&known.uvs, &corners.uvs);
        (!is_known).then(|| Self::of_corners(corners, mesh))
    }

    fn of_corners(Corners { positions, normals, uvs, slots }: Corners, mesh: &Mesh) -> Self {
        Self { hidden_backs: mesh.hidden_backs.clone(), ..Self::new(positions, normals, uvs, slots) }
    }

    fn corners_of(mesh: &Mesh) -> Corners {
        let geom = &mesh.geom;
        let faces = face_slots(&mesh.attrs);
        let slot = |t: usize| geom.tri_to_face.get(t).and_then(|&f| faces.get(f as usize)).copied().unwrap_or(0);
        Corners {
            positions: geom.tri_indices.iter().map(|&v| geom.vertex_pos(v)).collect(),
            normals: mesh.shown_corner_normals(),
            uvs: mesh.extract_triangle_uvs(),
            slots: (0..geom.tri_count()).map(slot).collect(),
        }
    }

    pub(crate) fn tree(&self) -> &Tree {
        &self.tree
    }

    pub fn bytes(&self) -> usize {
        size_of_val(&self.positions[..])
            + size_of_val(&self.normals[..])
            + size_of_val(&self.uvs[..])
            + size_of_val(&self.slots[..])
            + self.tree.bytes()
    }

    pub(crate) fn new(positions: Vec<V3>, normals: Vec<V3>, uvs: Vec<[f32; 2]>, slots: Vec<u32>) -> Self {
        let tree = Tree::of(&positions);
        Self { positions, normals, uvs, slots, hidden_backs: HiddenBacks::default(), tree }
    }

    /// The normal of a whole triangle, on the side that the normals of its corners are on.
    pub(crate) fn flat_normal(&self, triangle: usize) -> V3 {
        let (p, n) = (&self.positions[triangle * 3..][..3], &self.normals[triangle * 3..][..3]);
        let flat = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        if dot(flat, add(add(n[0], n[1]), n[2])) < 0.0 { scaled(flat, -1.0) } else { flat }
    }

    /// Half of the way across the box around the model.
    pub(crate) fn radius(&self) -> f32 {
        self.tree.nodes.first().map_or(0.0, |whole| length(sub(whole.high, whole.low)) / 2.0)
    }

    /// How long a side of the texture is on the model, on average over some triangles.
    pub(crate) fn texture_scale(&self, triangles: impl Iterator<Item = usize>) -> f32 {
        let (mut on_model, mut on_texture) = (0.0f64, 0.0f64);
        for t in triangles {
            let (p, uv) = (&self.positions[t * 3..][..3], &self.uvs[t * 3..][..3]);
            on_model += f64::from(length(cross(sub(p[1], p[0]), sub(p[2], p[0]))));
            let area = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[1][1] - uv[0][1]) * (uv[2][0] - uv[0][0]);
            on_texture += f64::from(area.abs());
        }
        if on_texture > 0.0 { (on_model / on_texture).sqrt() as f32 } else { 0.0 }
    }

    /// The triangles with the material `slot`, or all of them without one.
    pub(crate) fn triangles_of(&self, slot: Option<u32>) -> impl Iterator<Item = usize> + '_ {
        (0..self.slots.len()).filter(move |&t| slot.is_none_or(|slot| self.slots[t] == slot))
    }

    /// After Möller and Trumbore.
    #[inline]
    fn meet(&self, triangle: usize, origin: V3, direction: V3) -> Option<TriangleHit> {
        let p = &self.positions[triangle * 3..][..3];
        let (ab, ac) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let across = cross(direction, ac);
        let determinant = dot(ab, across);
        if determinant == 0.0 {
            return None;
        }
        if determinant < 0.0 && self.hidden_backs.contains(self.slots[triangle]) {
            return None;
        }
        let inv_det = 1.0 / determinant;
        let from = sub(origin, p[0]);
        let b = dot(from, across) * inv_det;
        if b < -EDGE {
            return None;
        }
        let over = cross(from, ab);
        let c = dot(direction, over) * inv_det;
        if c < -EDGE || b + c > 1.0 + EDGE {
            return None;
        }
        let distance = dot(ac, over) * inv_det;
        (distance > 0.0).then_some(TriangleHit { triangle, distance, b, c })
    }

    /// The first triangle that a ray meets. It takes less time with a `guess` that is right, or at least near.
    pub(crate) fn first_met(&self, origin: V3, direction: V3, guess: Option<usize>) -> Option<TriangleHit> {
        let mut nearest = guess.and_then(|triangle| self.meet(triangle, origin, direction));
        let ray = Ray::of(origin, direction);
        let mut waiting = [(0u32, 0.0f32); DEEPEST];
        let mut count = usize::from(!self.tree.nodes.is_empty());
        while count > 0 {
            count -= 1;
            let (mut at, start) = waiting[count];
            let limit = |nearest: &Option<TriangleHit>| nearest.map_or(f32::INFINITY, |hit| hit.distance * ROUNDED_UP);
            if start > limit(&nearest) {
                continue;
            }
            // Down to a leaf, always to the nearer half first.
            loop {
                let node = &self.tree.nodes[at as usize];
                if node.count > 0 {
                    for &t in &self.tree.order[node.link as usize..][..node.count as usize] {
                        if let Some(hit) = self.meet(t as usize, origin, direction) {
                            // Of two triangles that share the place, always the same one.
                            if nearest.is_none_or(|known| (hit.distance, hit.triangle) < (known.distance, known.triangle)) {
                                nearest = Some(hit);
                            }
                        }
                    }
                    break;
                }
                let halves = [at + 1, node.link];
                let limit = limit(&nearest);
                at = match halves.map(|half| self.tree.nodes[half as usize].start_on(&ray, limit)) {
                    [Some(one), Some(other)] => {
                        let is_turned = other < one;
                        waiting[count] = if is_turned { (halves[0], one) } else { (halves[1], other) };
                        count += 1;
                        halves[usize::from(is_turned)]
                    }
                    [Some(_), None] => halves[0],
                    [None, Some(_)] => halves[1],
                    [None, None] => break,
                };
            }
        }
        nearest
    }

    pub(crate) fn uv_at(&self, hit: &TriangleHit) -> [f32; 2] {
        let (uv, a) = (&self.uvs[hit.triangle * 3..][..3], 1.0 - hit.b - hit.c);
        std::array::from_fn(|k| uv[0][k] * a + uv[1][k] * hit.b + uv[2][k] * hit.c)
    }

    /// The first place where a ray meets the model.
    pub fn cast(&self, origin: V3, direction: V3) -> Option<SurfaceHit> {
        let hit = self.first_met(origin, direction, None)?;
        let a = 1.0 - hit.b - hit.c;
        let first = hit.triangle * 3;
        let n = &self.normals[first..][..3];
        let smooth = unit(add(add(scaled(n[0], a), scaled(n[1], hit.b)), scaled(n[2], hit.c)));
        let normal = if smooth == [0.0; 3] { self.flat_normal(hit.triangle) } else { smooth };
        Some(SurfaceHit {
            position: add(origin, scaled(direction, hit.distance)),
            normal: if dot(normal, direction) > 0.0 { scaled(normal, -1.0) } else { normal },
            uv: self.uv_at(&hit),
            texture_scale: self.texture_scale(std::iter::once(hit.triangle)),
        })
    }
}

impl Tree {
    /// Of all triangles with these corners.
    fn of(positions: &[V3]) -> Self {
        let count = positions.len() / 3;
        let mut order: Vec<u32> = (0..count as u32).collect();
        let mut tree = Self { order: Vec::new(), nodes: Vec::with_capacity(count) };
        if count > 0 {
            let centers: Vec<V3> = positions.chunks_exact(3).map(|p| add(add(p[0], p[1]), p[2])).collect();
            tree.build(positions, &mut order, 0, &centers);
            tree.order = order;
        }
        tree
    }

    pub(crate) fn bytes(&self) -> usize {
        size_of_val(&self.order[..]) + size_of_val(&self.nodes[..])
    }

    fn build(&mut self, positions: &[V3], order: &mut [u32], first: usize, centers: &[V3]) -> u32 {
        let node = self.nodes.len();
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in order.iter().flat_map(|&t| &positions[t as usize * 3..][..3]) {
            for k in 0..3 {
                low[k] = low[k].min(p[k]);
                high[k] = high[k].max(p[k]);
            }
        }
        self.nodes.push(Node { low, high, link: first as u32, count: order.len() as u32 });
        if order.len() <= LEAF {
            return node as u32;
        }
        let size = sub(high, low);
        let axis = if size[0] >= size[1] && size[0] >= size[2] { 0 } else if size[1] >= size[2] { 1 } else { 2 };
        let middle = order.len() / 2;
        order.select_nth_unstable_by(middle, |&a, &b| centers[a as usize][axis].total_cmp(&centers[b as usize][axis]).then(a.cmp(&b)));
        let (one, other) = order.split_at_mut(middle);
        self.build(positions, one, first, centers);
        let link = self.build(positions, other, first + middle, centers);
        (self.nodes[node].link, self.nodes[node].count) = (link, 0);
        node as u32
    }

    /// A tree with only those triangles that `keeps` tells. It visits them in the same order as this one.
    pub(crate) fn only(&self, keeps: impl Fn(usize) -> bool) -> Self {
        let mut tree = Self::default();
        if !self.nodes.is_empty() {
            self.copy_to(&mut tree, 0, &keeps);
        }
        tree
    }

    /// Adds what is left of a node, if anything is.
    fn copy_to(&self, tree: &mut Self, at: usize, keeps: &impl Fn(usize) -> bool) -> bool {
        let (node, place, first) = (self.nodes[at], tree.nodes.len(), tree.order.len());
        if node.count > 0 {
            tree.order.extend(self.order[node.link as usize..][..node.count as usize].iter().filter(|&&t| keeps(t as usize)));
            let count = (tree.order.len() - first) as u32;
            if count > 0 {
                tree.nodes.push(Node { link: first as u32, count, ..node });
            }
            return count > 0;
        }
        tree.nodes.push(node);
        if !self.copy_to(tree, at + 1, keeps) {
            tree.nodes.pop();
            return self.copy_to(tree, node.link as usize, keeps);
        }
        let link = tree.nodes.len() as u32;
        if self.copy_to(tree, node.link as usize, keeps) {
            tree.nodes[place].link = link;
        } else {
            // One half is enough, without the box around both.
            tree.nodes.remove(place);
            tree.nodes[place..].iter_mut().filter(|node| node.count == 0).for_each(|node| node.link -= 1);
        }
        true
    }

    /// Gives `visit` every triangle whose box comes within `radius` of `center`.
    pub(crate) fn each_near(&self, center: V3, radius: f32, mut visit: impl FnMut(usize)) {
        let mut stack = vec![0u32; usize::from(!self.nodes.is_empty())];
        while let Some(at) = stack.pop() {
            let node = &self.nodes[at as usize];
            let gap: V3 = std::array::from_fn(|k| (node.low[k] - center[k]).max(center[k] - node.high[k]).max(0.0));
            if dot(gap, gap) > radius * radius {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.link, at + 1]);
                continue;
            }
            self.order[node.link as usize..][..node.count as usize].iter().for_each(|&t| visit(t as usize));
        }
    }
}

struct Ray {
    origin: V3,
    /// How far it goes for each unit along the axes.
    by: V3,
}

impl Ray {
    fn of(origin: V3, direction: V3) -> Self {
        Self { origin, by: direction.map(|k| 1.0 / if k.abs() < TINY { TINY.copysign(k) } else { k }) }
    }
}

impl Node {
    /// How far away a ray gets into the box, or none if it misses it or only meets it after `limit`.
    #[inline(always)]
    fn start_on(&self, ray: &Ray, limit: f32) -> Option<f32> {
        let (mut near, mut far) = (0.0f32, f32::INFINITY);
        for k in 0..3 {
            let (one, other) = ((self.low[k] - ray.origin[k]) * ray.by[k], (self.high[k] - ray.origin[k]) * ray.by[k]);
            near = near.max(one.min(other));
            far = far.min(one.max(other));
        }
        (near <= limit && near <= far * ROUNDED_UP).then_some(near)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ray_meets_the_first_triangle_whatever_was_guessed() {
        let at = |t: usize| [(t * 37 % 101) as f32, (t * 53 % 97) as f32, (t * 71 % 89) as f32];
        let positions: Vec<V3> = (0..2000).flat_map(|t| [at(t), add(at(t), [9.0, 0.0, 4.0]), add(at(t), [0.0, 8.0, 1.0])]).collect();
        let surface = PaintSurface::new(positions, vec![[0.0, 0.0, 1.0]; 6000], vec![[0.0; 2]; 6000], vec![0; 2000]);
        let mut found = 0;
        for ray in 0..400 {
            let (origin, to) = (add(scaled(at(ray * 7), 3.0), [-100.0; 3]), at(ray * 13));
            // Some go along an axis.
            let direction = if ray % 8 == 0 { [0.0, 0.0, 1.0] } else { unit(sub(to, origin)) };
            let origin = if ray % 8 == 0 { [to[0] + 0.5, to[1] + 0.5, -50.0] } else { origin };
            let met = (0..2000).filter_map(|t| surface.meet(t, origin, direction));
            let first = met.min_by(|a, b| a.distance.total_cmp(&b.distance).then(a.triangle.cmp(&b.triangle))).map(|hit| hit.triangle);
            for guess in [None, Some(ray), first] {
                assert_eq!(surface.first_met(origin, direction, guess).map(|hit| hit.triangle), first);
            }
            found += usize::from(first.is_some());
        }
        assert!(found > 200);
    }

    #[test]
    fn a_smaller_tree_visits_what_it_has_in_the_same_order() {
        let at = |t: usize| [(t * 37 % 101) as f32, (t * 53 % 97) as f32, (t * 71 % 89) as f32];
        let positions: Vec<V3> = (0..500).flat_map(|t| [at(t), add(at(t), [3.0, 0.0, 1.0]), add(at(t), [0.0, 2.0, 0.0])]).collect();
        let whole = Tree::of(&positions);
        let keeps: [fn(usize) -> bool; 4] = [|_| true, |t| t % 7 == 3, |t| t == 250, |_| false];
        for keeps in keeps {
            let few = whole.only(keeps);
            assert_eq!(few.order.len(), (0..500).filter(|&t| keeps(t)).count());
            for center in (0..40).map(|k| at(k * 11)) {
                let near = |tree: &Tree| {
                    let mut found = Vec::new();
                    tree.each_near(center, 25.0, |t| found.push(t));
                    found
                };
                assert_eq!(near(&few), near(&whole).into_iter().filter(|&t| keeps(t)).collect::<Vec<_>>());
            }
        }
    }
}
