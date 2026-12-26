//! The triangles of the model in a tree of boxes, to find what a ray meets and what lies near a point.

use super::{V3, add, cross, dot, length, scaled, sub, unit};
use crate::dynamesh::paint::face_slots;
use crate::hidden_backs::HiddenBacks;
use crate::scene::Mesh;

/// Rounding may leave a gap this wide between two triangles.
const EDGE: f32 = 1e-6;
const LEAF: usize = 4;
const TINY: f32 = 1e-12;

/// A place on the model, and where that is on the texture. `texture_scale` is how long a side of the texture is on the model there.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceHit {
    pub position: V3,
    pub normal: V3,
    pub uv: [f32; 2],
    pub texture_scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct TriangleHit {
    triangle: usize,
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

    pub fn bytes(&self) -> usize {
        size_of_val(&self.positions[..])
            + size_of_val(&self.normals[..])
            + size_of_val(&self.uvs[..])
            + size_of_val(&self.slots[..])
            + size_of_val(&self.order[..])
            + size_of_val(&self.nodes[..])
    }

    pub(crate) fn new(positions: Vec<V3>, normals: Vec<V3>, uvs: Vec<[f32; 2]>, slots: Vec<u32>) -> Self {
        let count = slots.len();
        let (order, nodes) = ((0..count as u32).collect(), Vec::with_capacity(count));
        let mut surface = Self { positions, normals, uvs, slots, hidden_backs: HiddenBacks::default(), order, nodes };
        if count > 0 {
            let centers: Vec<V3> = surface.positions.chunks_exact(3).map(|p| add(add(p[0], p[1]), p[2])).collect();
            let mut order = std::mem::take(&mut surface.order);
            surface.build(&mut order, 0, &centers);
            surface.order = order;
        }
        surface
    }

    fn build(&mut self, order: &mut [u32], first: usize, centers: &[V3]) -> u32 {
        let node = self.nodes.len();
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in order.iter().flat_map(|&t| &self.positions[t as usize * 3..][..3]) {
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
        self.build(one, first, centers);
        let link = self.build(other, first + middle, centers);
        (self.nodes[node].link, self.nodes[node].count) = (link, 0);
        node as u32
    }

    /// The normal of a whole triangle, on the side that the normals of its corners are on.
    pub(crate) fn flat_normal(&self, triangle: usize) -> V3 {
        let (p, n) = (&self.positions[triangle * 3..][..3], &self.normals[triangle * 3..][..3]);
        let flat = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        if dot(flat, add(add(n[0], n[1]), n[2])) < 0.0 { scaled(flat, -1.0) } else { flat }
    }

    /// Half of the way across the box around the model.
    pub(crate) fn radius(&self) -> f32 {
        self.nodes.first().map_or(0.0, |whole| length(sub(whole.high, whole.low)) / 2.0)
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
    fn meet(&self, triangle: usize, origin: V3, direction: V3) -> Option<TriangleHit> {
        let p = &self.positions[triangle * 3..][..3];
        let (ab, ac) = (sub(p[1], p[0]), sub(p[2], p[0]));
        let across = cross(direction, ac);
        let determinant = dot(ab, across);
        let from = sub(origin, p[0]);
        let b = dot(from, across) / determinant;
        // Beside the triangle, or along it, where the division gives no number.
        if determinant == 0.0 || b < -EDGE {
            return None;
        }
        if determinant < 0.0 && self.hidden_backs.contains(self.slots[triangle]) {
            return None;
        }
        let over = cross(from, ab);
        let c = dot(direction, over) / determinant;
        if c < -EDGE || b + c > 1.0 + EDGE {
            return None;
        }
        let distance = dot(ac, over) / determinant;
        (distance > 0.0).then_some(TriangleHit { triangle, distance, b, c })
    }

    /// The first place where a ray meets the model.
    pub fn cast(&self, origin: V3, direction: V3) -> Option<SurfaceHit> {
        let mut nearest: Option<TriangleHit> = None;
        let mut stack = vec![0u32; usize::from(!self.nodes.is_empty())];
        while let Some(at) = stack.pop() {
            let node = &self.nodes[at as usize];
            if !node.is_met(origin, direction, nearest.map_or(f32::INFINITY, |hit| hit.distance)) {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.link, at + 1]);
                continue;
            }
            for &t in &self.order[node.link as usize..][..node.count as usize] {
                if let Some(hit) = self.meet(t as usize, origin, direction) {
                    // Of two triangles that share the place, always the same one.
                    if nearest.is_none_or(|known| (hit.distance, hit.triangle) < (known.distance, known.triangle)) {
                        nearest = Some(hit);
                    }
                }
            }
        }
        let hit = nearest?;
        let a = 1.0 - hit.b - hit.c;
        let first = hit.triangle * 3;
        let n = &self.normals[first..][..3];
        let smooth = unit(add(add(scaled(n[0], a), scaled(n[1], hit.b)), scaled(n[2], hit.c)));
        let normal = if smooth == [0.0; 3] { self.flat_normal(hit.triangle) } else { smooth };
        let uv = &self.uvs[first..][..3];
        Some(SurfaceHit {
            position: add(origin, scaled(direction, hit.distance)),
            normal: if dot(normal, direction) > 0.0 { scaled(normal, -1.0) } else { normal },
            uv: std::array::from_fn(|k| uv[0][k] * a + uv[1][k] * hit.b + uv[2][k] * hit.c),
            texture_scale: self.texture_scale(std::iter::once(hit.triangle)),
        })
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

impl Node {
    fn is_met(&self, origin: V3, direction: V3, limit: f32) -> bool {
        let (mut near, mut far) = (0.0f32, limit);
        for k in 0..3 {
            if direction[k].abs() < TINY {
                if origin[k] < self.low[k] || origin[k] > self.high[k] {
                    return false;
                }
                continue;
            }
            let (one, other) = ((self.low[k] - origin[k]) / direction[k], (self.high[k] - origin[k]) / direction[k]);
            near = near.max(one.min(other));
            far = far.min(one.max(other));
        }
        near <= far
    }
}
