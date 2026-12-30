//! The triangles of the model in a tree of boxes, to find what a ray meets and what lies near a point.

use super::{V3, add, cross, dot, length, scaled, sub, unit};
use crate::dynamesh::paint::face_slots_cow;
use crate::hidden_backs::HiddenBacks;
use crate::pool::parallel_for;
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
        let geom = &mesh.geom;
        let tc = geom.tri_count();
        let corners_len = geom.tri_indices.len();
        let faces = face_slots_cow(&mesh.attrs);
        let slot_of = |t: usize| geom.tri_to_face.get(t).and_then(|&f| faces.get(f as usize)).copied().unwrap_or(0);

        if known.hidden_backs != mesh.hidden_backs || known.positions.len() != corners_len || known.slots.len() != tc {
            return Some(Self::of_corners(Self::corners_of(mesh), mesh));
        }
        if (0..tc).any(|t| known.slots[t] != slot_of(t)) {
            return Some(Self::of_corners(Self::corners_of(mesh), mesh));
        }
        let pos_same = (0..corners_len).all(|i| {
            let v = geom.tri_indices[i] as usize;
            let p = known.positions[i];
            p[0].to_bits() == geom.px[v].to_bits()
                && p[1].to_bits() == geom.py[v].to_bits()
                && p[2].to_bits() == geom.pz[v].to_bits()
        });
        if !pos_same {
            return Some(Self::of_corners(Self::corners_of(mesh), mesh));
        }
        let cached_uvs: Option<Vec<[f32; 2]>> = if let Some(corner_uvs) =
            mesh.attrs.get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0).filter(|u| u.len() == corners_len)
        {
            if !is_same(&known.uvs, corner_uvs) {
                return Some(Self::of_corners(Self::corners_of(mesh), mesh));
            }
            None
        } else {
            let uvs = mesh.extract_triangle_uvs();
            if !is_same(&known.uvs, &uvs) {
                let mut corners = Self::corners_of_with_uvs(mesh, uvs, None);
                corners.normals = mesh.shown_corner_normals();
                return Some(Self::of_corners(corners, mesh));
            }
            Some(uvs)
        };
        let normals = mesh.shown_corner_normals();
        if is_same(&known.normals, &normals) {
            return None;
        }
        let uvs = cached_uvs.unwrap_or_else(|| mesh.extract_triangle_uvs());
        Some(Self::of_corners(Self::corners_of_with_uvs(mesh, uvs, Some(normals)), mesh))
    }

    fn of_corners(Corners { positions, normals, uvs, slots }: Corners, mesh: &Mesh) -> Self {
        Self { hidden_backs: mesh.hidden_backs.clone(), ..Self::new(positions, normals, uvs, slots) }
    }

    fn corners_of(mesh: &Mesh) -> Corners {
        let uvs = mesh.extract_triangle_uvs();
        let normals = mesh.shown_corner_normals();
        Self::corners_of_with_uvs(mesh, uvs, Some(normals))
    }

    fn corners_of_with_uvs(mesh: &Mesh, uvs: Vec<[f32; 2]>, normals: Option<Vec<V3>>) -> Corners {
        let geom = &mesh.geom;
        let faces = face_slots_cow(&mesh.attrs);
        let corners_len = geom.tri_indices.len();
        let tc = geom.tri_count();
        let positions = if corners_len < 12_288 {
            geom.tri_indices.iter().map(|&v| geom.vertex_pos(v)).collect()
        } else {
            let mut out: Vec<V3> = Vec::with_capacity(corners_len);
            let out_p = out.as_mut_ptr() as usize;
            let ti = &geom.tri_indices;
            let (px, py, pz) = (&geom.px, &geom.py, &geom.pz);
            parallel_for(corners_len, 4096, |beg, end| unsafe {
                let dst = out_p as *mut V3;
                for i in beg..end {
                    let v = ti[i] as usize;
                    *dst.add(i) = [px[v], py[v], pz[v]];
                }
            });
            // SAFETY: `parallel_for` wrote every slot in `0..corners_len`.
            unsafe { out.set_len(corners_len); }
            out
        };
        let slots = if tc < 4096 {
            (0..tc).map(|t| geom.tri_to_face.get(t).and_then(|&f| faces.get(f as usize)).copied().unwrap_or(0)).collect()
        } else {
            let mut out: Vec<u32> = Vec::with_capacity(tc);
            let out_p = out.as_mut_ptr() as usize;
            let ttf = &geom.tri_to_face;
            parallel_for(tc, 4096, |beg, end| unsafe {
                let dst = out_p as *mut u32;
                for t in beg..end {
                    *dst.add(t) = ttf.get(t).and_then(|&f| faces.get(f as usize)).copied().unwrap_or(0);
                }
            });
            // SAFETY: `parallel_for` wrote every slot in `0..tc`.
            unsafe { out.set_len(tc); }
            out
        };
        Corners {
            positions,
            normals: normals.unwrap_or_default(),
            uvs,
            slots,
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

#[derive(Clone, Copy)]
enum TopTreeNode {
    Branch { low: V3, high: V3, left: usize, right: usize },
    Subtree(usize),
}

impl Tree {
    /// Of all triangles with these corners.
    fn of(positions: &[V3]) -> Self {
        let count = positions.len() / 3;
        if count == 0 {
            return Self::default();
        }
        let mut order: Vec<u32> = (0..count as u32).collect();
        let mut centers: Vec<V3> = Vec::with_capacity(count);
        // SAFETY: `V3` (`[f32; 3]`) is `Copy`; every slot `0..count` is written below.
        unsafe { centers.set_len(count) };
        let cptr = centers.as_mut_ptr() as usize;
        parallel_for(count, 4096, |start, end| {
            let dst = cptr as *mut V3;
            for t in start..end {
                let p = &positions[t * 3..t * 3 + 3];
                // SAFETY: disjoint `[start..end)` within `0..count`.
                unsafe { *dst.add(t) = add(add(p[0], p[1]), p[2]) };
            }
        });
        if count < 16_384 {
            let mut tree = Self { order: Vec::new(), nodes: Vec::with_capacity(count) };
            tree.build(positions, &mut order, 0, &centers);
            tree.order = order;
            return tree;
        }
        // Partition top 4 levels into up to 16 balanced subtrees, build all subtrees in parallel,
        // then stitch into the identical DFS pre-order BVH layout.
        const TOP_DEPTH: usize = 4;
        let mut skeleton: Vec<TopTreeNode> = Vec::with_capacity(32);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(1 << TOP_DEPTH);
        Self::partition_top(positions, &mut order, 0, &centers, TOP_DEPTH, &mut skeleton, &mut ranges);

        let n_tasks = ranges.len();
        let mut sub_nodes: Vec<Vec<Node>> = (0..n_tasks).map(|_| Vec::new()).collect();
        let order_ptr = order.as_mut_ptr() as usize;
        let sn_ptr = sub_nodes.as_mut_ptr() as usize;
        let ranges_ref = &ranges;
        let centers_ref = &centers;
        parallel_for(n_tasks, 1, |start, end| {
            for ti in start..end {
                let (first, len) = ranges_ref[ti];
                // SAFETY: `ranges` partition `order` into disjoint slices; `sub_nodes[ti]` is exclusive to `ti`.
                unsafe {
                    let slice = std::slice::from_raw_parts_mut((order_ptr as *mut u32).add(first), len);
                    let nodes = &mut *(sn_ptr as *mut Vec<Node>).add(ti);
                    nodes.reserve(len);
                    let mut tmp = Self { order: Vec::new(), nodes: std::mem::take(nodes) };
                    tmp.build(positions, slice, first, centers_ref);
                    *nodes = tmp.nodes;
                }
            }
        });

        let total_nodes = skeleton.len().saturating_sub(n_tasks) + sub_nodes.iter().map(Vec::len).sum::<usize>();
        let mut nodes = Vec::with_capacity(total_nodes);
        Self::stitch_top(&skeleton, 0, &sub_nodes, &mut nodes);
        Self { order, nodes }
    }

    fn partition_top(
        positions: &[V3],
        order: &mut [u32],
        first: usize,
        centers: &[V3],
        depth_left: usize,
        skeleton: &mut Vec<TopTreeNode>,
        ranges: &mut Vec<(usize, usize)>,
    ) -> usize {
        if depth_left == 0 || order.len() <= LEAF {
            let task_id = ranges.len();
            ranges.push((first, order.len()));
            let idx = skeleton.len();
            skeleton.push(TopTreeNode::Subtree(task_id));
            return idx;
        }
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in order.iter().flat_map(|&t| &positions[t as usize * 3..][..3]) {
            for k in 0..3 {
                low[k] = low[k].min(p[k]);
                high[k] = high[k].max(p[k]);
            }
        }
        let size = sub(high, low);
        let axis = if size[0] >= size[1] && size[0] >= size[2] { 0 } else if size[1] >= size[2] { 1 } else { 2 };
        let middle = order.len() / 2;
        order.select_nth_unstable_by(middle, |&a, &b| centers[a as usize][axis].total_cmp(&centers[b as usize][axis]).then(a.cmp(&b)));
        let idx = skeleton.len();
        skeleton.push(TopTreeNode::Branch { low, high, left: 0, right: 0 });
        let (one, other) = order.split_at_mut(middle);
        let left = Self::partition_top(positions, one, first, centers, depth_left - 1, skeleton, ranges);
        let right = Self::partition_top(positions, other, first + middle, centers, depth_left - 1, skeleton, ranges);
        skeleton[idx] = TopTreeNode::Branch { low, high, left, right };
        idx
    }

    fn stitch_top(skeleton: &[TopTreeNode], idx: usize, sub_nodes: &[Vec<Node>], nodes: &mut Vec<Node>) {
        match skeleton[idx] {
            TopTreeNode::Branch { low, high, left, right } => {
                let place = nodes.len();
                nodes.push(Node { low, high, link: 0, count: 0 });
                Self::stitch_top(skeleton, left, sub_nodes, nodes);
                let link = nodes.len() as u32;
                nodes[place].link = link;
                Self::stitch_top(skeleton, right, sub_nodes, nodes);
            }
            TopTreeNode::Subtree(ti) => {
                let base = nodes.len() as u32;
                nodes.extend(sub_nodes[ti].iter().map(|n| Node {
                    low: n.low,
                    high: n.high,
                    link: if n.count == 0 { n.link + base } else { n.link },
                    count: n.count,
                }));
            }
        }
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
        let n = self.nodes.len();
        if n == 0 {
            return Self::default();
        }
        // Bottom-up non-empty mask in O(N) so we skip single-child wrappers directly without O(N²) Vec::remove shifts.
        let mut has = vec![false; n];
        for at in (0..n).rev() {
            let node = self.nodes[at];
            has[at] = if node.count > 0 {
                self.order[node.link as usize..][..node.count as usize].iter().any(|&t| keeps(t as usize))
            } else {
                has[at + 1] || has[node.link as usize]
            };
        }
        if !has[0] {
            return Self::default();
        }
        let mut tree = Self::default();
        self.copy_to(&mut tree, 0, &has, &keeps);
        tree
    }

    fn copy_to(&self, tree: &mut Self, at: usize, has: &[bool], keeps: &impl Fn(usize) -> bool) {
        let node = self.nodes[at];
        if node.count > 0 {
            let first = tree.order.len();
            tree.order.extend(self.order[node.link as usize..][..node.count as usize].iter().filter(|&&t| keeps(t as usize)));
            let count = (tree.order.len() - first) as u32;
            tree.nodes.push(Node { link: first as u32, count, ..node });
            return;
        }
        let (left, right) = (at + 1, node.link as usize);
        match (has[left], has[right]) {
            (true, true) => {
                let place = tree.nodes.len();
                tree.nodes.push(node);
                self.copy_to(tree, left, has, keeps);
                let link = tree.nodes.len() as u32;
                tree.nodes[place].link = link;
                self.copy_to(tree, right, has, keeps);
            }
            (true, false) => self.copy_to(tree, left, has, keeps),
            (false, true) => self.copy_to(tree, right, has, keeps),
            (false, false) => {}
        }
    }

    /// Gives `visit` every triangle whose box comes within `radius` of `center`.
    pub(crate) fn each_near(&self, center: V3, radius: f32, mut visit: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let r2 = radius * radius;
        let mut stack = [0u32; 64];
        let mut overflow: Vec<u32> = Vec::new();
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 || !overflow.is_empty() {
            let at = if let Some(idx) = overflow.pop() {
                idx
            } else {
                sp -= 1;
                stack[sp]
            };
            let node = &self.nodes[at as usize];
            let gx = (node.low[0] - center[0]).max(center[0] - node.high[0]).max(0.0);
            let gy = (node.low[1] - center[1]).max(center[1] - node.high[1]).max(0.0);
            let gz = (node.low[2] - center[2]).max(center[2] - node.high[2]).max(0.0);
            if gx * gx + gy * gy + gz * gz > r2 {
                continue;
            }
            if node.count == 0 {
                if sp + 2 <= stack.len() && overflow.is_empty() {
                    stack[sp] = node.link;
                    stack[sp + 1] = at + 1;
                    sp += 2;
                } else {
                    overflow.push(node.link);
                    overflow.push(at + 1);
                }
                continue;
            }
            for &t in &self.order[node.link as usize..][..node.count as usize] {
                visit(t as usize);
            }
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
