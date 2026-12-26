//! Mesh map baker: normal, occlusion, curvature, thickness and other maps of a mesh, in its own UVs.
//!
//! A map can come from the mesh itself or from a more detailed high-poly mesh. Every covered texel is a point on the
//! low-poly surface. With a high-poly mesh, a ray along the smooth low-poly normal carries that point over to the
//! high-poly surface (`Cage`), and normals, curvature, IDs, occlusion and thickness are read there. A texel whose ray
//! finds nothing keeps the low-poly surface.
//!
//! Occlusion and thickness use a few rays per texel. Neighbouring texels cast different rays, 16 patterns in a 4x4
//! block, and `gather_block` averages them over the block's reach, which takes most of the noise out without casting more
//! rays. Large maps cast rays only from some texels.

use std::collections::HashMap;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::data_transfer::{TriSpatialIndex, apply_mesh_transform};
use crate::geometry::GeometryStore;
use crate::material_graph::{MeshMapKind, Tex2D};
use crate::mask_effects::UV_EDGE_REACH;
use crate::material_layers::{dilate_tex2d_batch, tri_uvs_to_atlas_px};
use crate::pbvh::RayHit;
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::tangents::{corner_tangents, encode_tangent_normal};
use crate::viewport::{invert_mat4, mul_mat4};

pub const BAKE_MAP_TANGENT_NORMAL: u32 = 1 << 0;
pub const BAKE_MAP_AO: u32 = 1 << 1;
pub const BAKE_MAP_CURVATURE: u32 = 1 << 2;
pub const BAKE_MAP_WORLD_NORMAL: u32 = 1 << 3;
pub const BAKE_MAP_BENT_NORMAL: u32 = 1 << 4;
pub const BAKE_MAP_THICKNESS: u32 = 1 << 5;
pub const BAKE_MAP_POSITION: u32 = 1 << 6;
pub const BAKE_MAP_ID: u32 = 1 << 7;
/// The maps that masks, effects and the preview use.
pub const BAKE_MAP_ALL: u32 = 0xFF;
/// How far the high-poly surface stands from the low-poly one. For export and material graphs, so not in `BAKE_MAP_ALL`.
pub const BAKE_MAP_HEIGHT: u32 = 1 << 8;

/// The face groups of the low-poly mesh, for masks that follow them. Not in `BAKE_MAP_ALL` either.
pub const BAKE_MAP_FACE_GROUPS: u32 = 1 << 9;

const RAY_MAPS: u32 = BAKE_MAP_AO | BAKE_MAP_BENT_NORMAL | BAKE_MAP_THICKNESS;
const MAX_RAYS: u32 = 1024;
/// From this many rays on, a texel's own rays are even enough and `gather_block` would only blur.
const ENOUGH_RAYS: u32 = 128;
/// Ray starts across an atlas tile. A larger tile leaves out texels between them, up to `MAX_SPACING` apart, because
/// occlusion and thickness change slowly over a surface. `gather_block` fills them in.
const RAY_STARTS: usize = 512;
const MAX_SPACING: usize = 4;
/// Below this much weight in its neighbourhood, a texel casts rays of its own.
const ENOUGH_NEIGHBOURS: f32 = 3.0;
/// How far occlusion rays look, as a share of the mesh's diagonal.
const OCCLUSION_REACH: f32 = 0.35;
/// Lifts secondary rays off the surface they start on, as a share of the mesh's diagonal.
const RAY_LIFT: f32 = 0.0015;
/// The radius of the ball that fills the high-poly curvature range, as a share of the mesh's diagonal.
const CURVATURE_RADIUS: f32 = 0.04;
/// The furthest an automatic cage reaches from the low-poly surface, as a share of its diagonal.
const MAX_AUTO_REACH: f32 = 0.25;
/// High-poly vertices looked at to fit an automatic cage.
const MAX_CAGE_SAMPLES: usize = 200_000;
/// Back faces a transfer ray may pass through before it gives up.
const MAX_BACK_FACES: usize = 16;
const NONE: u32 = u32::MAX;
const FLAT_NORMAL: [f32; 4] = [0.5, 0.5, 1.0, 1.0];

type V3 = [f32; 3];

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `a + b * s`
fn along(a: V3, b: V3, s: f32) -> V3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: V3) -> V3 {
    let l = dot(v, v).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn encode_normal(n: V3) -> [f32; 4] {
    [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5, 1.0]
}

fn gray(v: f32) -> [f32; 4] {
    [v, v, v, 1.0]
}

fn corners(g: &GeometryStore, t: usize) -> [usize; 3] {
    [0, 1, 2].map(|k| g.tri_indices[t * 3 + k] as usize)
}

fn position(g: &GeometryStore, v: usize) -> V3 {
    [g.px[v], g.py[v], g.pz[v]]
}

fn normal(g: &GeometryStore, v: usize) -> V3 {
    [g.nx[v], g.ny[v], g.nz[v]]
}

fn mix3(v: [V3; 3], w: V3) -> V3 {
    [0, 1, 2].map(|k| v[0][k] * w[0] + v[1][k] * w[1] + v[2][k] * w[2])
}

fn mix(v: V3, w: V3) -> f32 {
    dot(v, w)
}

fn diagonal(g: &GeometryStore) -> f32 {
    let e = g.aabb.extent();
    dot(e, e).sqrt().max(1e-4)
}

/// Bakes every mesh map of `mesh` from its own surface. Tangent normals need a high-poly mesh and are not among them.
pub fn bake_mesh_maps(mesh: &mut Mesh, width: u32, height: u32, ao_rays: u32, seam_dilation_px: u32) -> HashMap<MeshMapKind, Tex2D> {
    bake_mesh_maps_udim(mesh, width, height, 1, 1, ao_rays, seam_dilation_px)
}

/// [`bake_mesh_maps`] over a `udim_cols x udim_rows` atlas.
pub fn bake_mesh_maps_udim(
    mesh: &mut Mesh,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    ao_rays: u32,
    seam_dilation_px: u32,
) -> HashMap<MeshMapKind, Tex2D> {
    bake_own_maps(mesh, (width, height), (udim_cols, udim_rows), ao_rays, seam_dilation_px, BAKE_MAP_ALL & !BAKE_MAP_TANGENT_NORMAL)
}

/// The maps in `mask`, from the surface of the mesh itself.
pub(crate) fn bake_own_maps(
    mesh: &mut Mesh,
    (width, height): (u32, u32),
    (udim_cols, udim_rows): (u32, u32),
    ao_rays: u32,
    seam_dilation_px: u32,
    mask: u32,
) -> HashMap<MeshMapKind, Tex2D> {
    mesh.geom.ensure_adjacency();
    mesh.geom.recompute_aabb();
    if mask & RAY_MAPS != 0 {
        mesh.ensure_ray_bvh();
    }
    bake_from_highpoly_udim(mesh, None, width, height, udim_cols, udim_rows, 0.0, ao_rays, seam_dilation_px, mask, false)
}

/// Bakes only the tangent normals of `high` into the UVs of `low`.
pub fn bake_tangent_normal_from_highpoly(
    low: &Mesh,
    high: &Mesh,
    width: u32,
    height: u32,
    cage_extrusion: f32,
    seam_dilation_px: u32,
) -> Tex2D {
    bake_from_highpoly_udim(low, Some(high), width, height, 1, 1, cage_extrusion, 1, seam_dilation_px, BAKE_MAP_TANGENT_NORMAL, false)
        .remove(&MeshMapKind::TangentNormal)
        .unwrap_or_else(|| Tex2D::new(width.max(1), height.max(1), FLAT_NORMAL))
}

/// Bakes the maps in `map_mask` (`BAKE_MAP_*`) into the UVs of `low`, reading the surface of `high` when there is one.
///
/// `cage_extrusion` is how far outside the low-poly surface the high-poly one may be, in mesh units. Half as much again
/// is searched on the inside. Zero or less fits the distance to the two meshes, vertex by vertex.
/// Both meshes need their bounds and `ray_bvh`, and `low` its adjacency.
#[allow(clippy::too_many_arguments)]
pub fn bake_from_highpoly_udim(
    low: &Mesh,
    high: Option<&Mesh>,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    cage_extrusion: f32,
    ao_rays: u32,
    seam_dilation_px: u32,
    map_mask: u32,
    flip_green: bool,
) -> HashMap<MeshMapKind, Tex2D> {
    let (w, h) = (width.max(1), height.max(1));
    let texels = Texels::rasterize(low, w, h, udim_cols, udim_rows);
    let high = high.map(|mesh| HighPoly::new(low, mesh, &texels, cage_extrusion, map_mask));
    let bake = Bake::new(low, high.as_ref(), &texels, ao_rays, map_mask, flip_green);
    let mut maps = bake.run();
    if let Some((_, height)) = maps.iter_mut().find(|(kind, _)| *kind == MeshMapKind::Height) {
        scale_height(height);
    }
    if let Some((_, position)) = maps.iter_mut().find(|(kind, _)| *kind == MeshMapKind::Position) {
        store_edge_distance(position, &texels, low.geom.aabb.extent());
    }
    let mut textures: Vec<&mut Tex2D> = maps.iter_mut().map(|(_, tex)| tex).collect();
    dilate_tex2d_batch(&mut textures, &texels.covered(), seam_dilation_px);
    maps.into_iter().collect()
}

/// Writes how far every texel is from the nearest edge of its UV island into the alpha of the position map: 0 at the
/// edge and 1 from [`UV_EDGE_REACH`] on. Islands that touch are told apart by the jump in position between them.
fn store_edge_distance(position: &mut Tex2D, texels: &Texels, extent: V3) {
    let (w, h) = (texels.width, texels.height);
    let far = (w as f32 * UV_EDGE_REACH).max(1.0);
    let map = &position.data;
    let is_edge = |x: usize, y: usize| {
        let i = y * w + x;
        let tri = texels.tri[i];
        if tri == NONE {
            return true;
        }
        let apart = |j: usize| {
            let other = texels.tri[j];
            if other == NONE {
                return true;
            }
            let step = [0, 1, 2].map(|k| (map[i][k] - map[j][k]) * extent[k]);
            other != tri && dot(step, step).sqrt() > 4.0 * texels.size[tri as usize].max(texels.size[other as usize])
        };
        x == 0 || y == 0 || x + 1 == w || y + 1 == h || apart(i - 1) || apart(i + 1) || apart(i - w) || apart(i + w)
    };
    let mut distance = vec![0.0f32; w * h];
    let out = distance.as_mut_ptr() as usize;
    parallel_for(h, 16, |y0, y1| {
        for y in y0..y1 {
            for x in 0..w {
                if !is_edge(x, y) {
                    // SAFETY: the texel is inside this call's own rows.
                    unsafe { *(out as *mut f32).add(y * w + x) = far };
                }
            }
        }
    });
    // Edges reach the texture's border, so no texel that is still to be measured lies on it.
    let diagonal = std::f32::consts::SQRT_2;
    let nearest = |distance: &[f32], i: usize, near: [usize; 4]| {
        let [side, corner_a, above, corner_b] = near.map(|j| distance[j]);
        distance[i].min(side + 1.0).min(above + 1.0).min(corner_a + diagonal).min(corner_b + diagonal)
    };
    for i in w..distance.len() {
        if distance[i] > 0.0 {
            distance[i] = nearest(&distance, i, [i - 1, i - w - 1, i - w, i - w + 1]);
        }
    }
    for i in (0..distance.len().saturating_sub(w)).rev() {
        if distance[i] > 0.0 {
            distance[i] = nearest(&distance, i, [i + 1, i + w + 1, i + w, i + w - 1]);
        }
    }
    for (texel, distance) in position.data.iter_mut().zip(&distance) {
        texel[3] = distance / far;
    }
}

/// Turns signed distances into grey: 0.5 on the low-poly surface, 1 at the largest distance outside it, 0 at the same
/// distance inside. The alpha keeps that distance, because a grey map alone does not say how deep it is.
fn scale_height(map: &mut Tex2D) {
    let range = map.data.iter().fold(0.0f32, |range, texel| range.max(texel[0].abs()));
    let scale = if range > 0.0 { 0.5 / range } else { 0.0 };
    for texel in &mut map.data {
        let grey = 0.5 + texel[0] * scale;
        *texel = [grey, grey, grey, range];
    }
}

/// `high` as `low` sees it when the two objects are placed differently, or `None` when it can be used as it is.
///
/// Objects are baked where they stand in the scene, except when they stand clear of each other: a pair laid out side by
/// side to compare is meant to be baked as if they were on top of each other.
pub fn placed_over(low: &Mesh, high: &Mesh) -> Option<Mesh> {
    if low.transform == high.transform {
        return None;
    }
    let to_low = mul_mat4(&invert_mat4(&low.transform)?, &high.transform);
    let mut placed = Mesh::from_parts(high.name.clone(), high.geom.clone(), None);
    placed.attrs = high.attrs.clone();
    placed.transform = to_low;
    apply_mesh_transform(&mut placed);
    let (a, b) = (&low.geom.aabb, &placed.geom.aabb);
    if (0..3).any(|k| a.min[k] > b.max[k] || b.min[k] > a.max[k]) {
        return None;
    }
    placed.ensure_ray_bvh();
    Some(placed)
}

/// The low-poly triangle and barycentric weights under every texel.
struct Texels {
    width: usize,
    height: usize,
    /// The shorter side of one atlas tile.
    tile: usize,
    /// `NONE` where no UV triangle covers the texel's centre.
    tri: Vec<u32>,
    weight: Vec<[f32; 2]>,
    /// The size of a texel on the surface, for each triangle.
    size: Vec<f32>,
}

impl Texels {
    fn rasterize(low: &Mesh, w: u32, h: u32, cols: u32, rows: u32) -> Self {
        struct Shape {
            tri: u32,
            p: [[f32; 2]; 3],
            inv_area: f32,
            x: [usize; 2],
            y: [usize; 2],
        }
        let g = &low.geom;
        let (wu, hu) = (w as usize, h as usize);
        let uvs = if low.has_uv0() { low.extract_triangle_uvs() } else { Vec::new() };
        let mut size = vec![0.0f32; g.tri_count()];
        let mut shapes = Vec::with_capacity(g.tri_count());
        for (t, size) in size.iter_mut().enumerate() {
            let Some(&[a, b, c]) = uvs.get(t * 3..t * 3 + 3) else { continue };
            let p = tri_uvs_to_atlas_px([a, b, c], w, h, cols, rows);
            let area = (p[1][1] - p[2][1]) * (p[0][0] - p[2][0]) + (p[2][0] - p[1][0]) * (p[0][1] - p[2][1]);
            if area.abs() < 1e-8 {
                continue;
            }
            let [pa, pb, pc] = corners(g, t).map(|v| position(g, v));
            let normal = cross(sub(pb, pa), sub(pc, pa));
            *size = (dot(normal, normal).sqrt() / area.abs()).sqrt();
            let span = |k: usize, limit: usize| {
                let lo = p[0][k].min(p[1][k]).min(p[2][k]).floor().max(0.0) as usize;
                let hi = p[0][k].max(p[1][k]).max(p[2][k]).ceil().max(0.0) as usize;
                [lo.min(limit - 1), hi.min(limit - 1)]
            };
            shapes.push(Shape { tri: t as u32, p, inv_area: 1.0 / area, x: span(0, wu), y: span(1, hu) });
        }

        let mut tri = vec![NONE; wu * hu];
        let mut weight = vec![[0.0f32; 2]; wu * hu];
        let (tri_out, weight_out) = (tri.as_mut_ptr() as usize, weight.as_mut_ptr() as usize);
        parallel_for(hu, 16, |y_lo, y_hi| {
            for s in &shapes {
                let [p0, p1, p2] = s.p;
                for y in s.y[0].max(y_lo)..(s.y[1] + 1).min(y_hi) {
                    let fy = y as f32 + 0.5 - p2[1];
                    for x in s.x[0]..=s.x[1] {
                        let fx = x as f32 + 0.5 - p2[0];
                        let l0 = ((p1[1] - p2[1]) * fx + (p2[0] - p1[0]) * fy) * s.inv_area;
                        let l1 = ((p2[1] - p0[1]) * fx + (p0[0] - p2[0]) * fy) * s.inv_area;
                        if l0 >= -1e-4 && l1 >= -1e-4 && 1.0 - l0 - l1 >= -1e-4 {
                            // SAFETY: `y` is inside this call's own rows, so no other thread writes this texel.
                            unsafe {
                                *(tri_out as *mut u32).add(y * wu + x) = s.tri;
                                *(weight_out as *mut [f32; 2]).add(y * wu + x) = [l0, l1];
                            }
                        }
                    }
                }
            }
        });
        Self { width: wu, height: hu, tile: (w / cols.max(1)).min(h / rows.max(1)) as usize, tri, weight, size }
    }

    fn at(&self, texel: usize) -> Option<(usize, V3)> {
        let tri = self.tri[texel];
        let [a, b] = self.weight[texel];
        (tri != NONE).then_some((tri as usize, [a, b, 1.0 - a - b]))
    }

    fn covered(&self) -> Vec<u8> {
        self.tri.iter().map(|&t| u8::from(t != NONE)).collect()
    }
}

/// How far along the smooth low-poly normal the high-poly surface is looked for, at every low-poly vertex.
struct Cage {
    up: Vec<V3>,
    outside: Vec<f32>,
    inside: Vec<f32>,
}

impl Cage {
    fn uniform(low: &GeometryStore, distance: f32) -> Self {
        let n = low.vertex_count();
        Self { up: smooth_normals(low), outside: vec![distance; n], inside: vec![distance * 1.5; n] }
    }

    /// The distances that reach every high-poly vertex from the low-poly triangle nearest to it. Local, so that an arm
    /// with thick sculpted detail does not make the rays of the chest start on the far side of the arm.
    fn fitted(low: &GeometryStore, high: &GeometryStore, high_bvh: &RayBvh) -> Self {
        let up = smooth_normals(low);
        let n = low.vertex_count();
        let limit = diagonal(low) * MAX_AUTO_REACH;
        let mut reach = vec![[0.0f32; 2]; n];
        let mut widen = |t: usize, height: f32| {
            for v in corners(low, t) {
                let side = &mut reach[v][usize::from(height < 0.0)];
                *side = side.max(height.abs().min(limit));
            }
        };

        // From the high-poly mesh to the low-poly one: finds detail that the low-poly mesh is too coarse to hit.
        let index = TriSpatialIndex::build(low);
        let count = high.vertex_count();
        let step = count.div_ceil(MAX_CAGE_SAMPLES).max(1);
        let samples = count.div_ceil(step);
        let mut found = vec![(NONE, 0.0f32); samples];
        let out = found.as_mut_ptr() as usize;
        parallel_for(samples, 1024, |s, e| {
            for i in s..e {
                let p = position(high, i * step);
                let Some(hit) = index.nearest(p, Some(limit)) else { continue };
                let c = corners(low, hit.tri);
                let offset = sub(p, mix3(c.map(|v| position(low, v)), hit.bary));
                let side = dot(offset, mix3(c.map(|v| up[v]), hit.bary));
                let height = dot(offset, offset).sqrt().copysign(side);
                // SAFETY: every index is written by the one call whose range holds it.
                unsafe { *(out as *mut (u32, f32)).add(i) = (hit.tri as u32, height) };
            }
        });
        for (tri, height) in found {
            if tri != NONE {
                widen(tri as usize, height);
            }
        }

        // From the low-poly mesh to the high-poly one: finds large high-poly faces that have no vertex nearby.
        for t in 0..low.tri_count() {
            let c = corners(low, t);
            for w in [[1.0 / 3.0; 3], [0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]] {
                let p = mix3(c.map(|v| position(low, v)), w);
                let n = unit(mix3(c.map(|v| up[v]), w));
                let above = high_bvh.raycast(high, p, n, limit).map(|hit| hit.t);
                let below = high_bvh.raycast(high, p, n.map(|x| -x), limit).map(|hit| -hit.t);
                match (above, below) {
                    (Some(a), Some(b)) => widen(t, if a < -b { a } else { b }),
                    (a, b) => {
                        if let Some(height) = a.or(b) {
                            widen(t, height);
                        }
                    }
                }
            }
        }

        // The nearest point is not always straight along the normal, so leave room for slanted rays.
        let room = diagonal(low) * 0.004;
        let side = |k: usize| reach.iter().map(|r| r[k] * 1.25 + room).collect();
        Self { up, outside: side(0), inside: side(1) }
    }
}

/// Vertex normals averaged over vertices in the same place, so that a cage has no gaps along hard edges.
fn smooth_normals(g: &GeometryStore) -> Vec<V3> {
    let key = |v: usize| position(g, v).map(|x| (x + 0.0).to_bits());
    let mut sums: HashMap<[u32; 3], V3> = HashMap::with_capacity(g.vertex_count());
    for v in 0..g.vertex_count() {
        let sum = sums.entry(key(v)).or_default();
        *sum = along(*sum, normal(g, v), 1.0);
    }
    (0..g.vertex_count())
        .map(|v| {
            let sum = sums[&key(v)];
            unit(if dot(sum, sum) > 1e-8 { sum } else { normal(g, v) })
        })
        .collect()
}

struct HighPoly<'a> {
    mesh: &'a Mesh,
    cage: Cage,
    /// `-1` when the mesh is inside out.
    facing: f32,
    curvature: Vec<f32>,
}

impl<'a> HighPoly<'a> {
    fn new(low: &Mesh, mesh: &'a Mesh, texels: &Texels, cage_extrusion: f32, map_mask: u32) -> Self {
        let cage = if cage_extrusion > 0.0 {
            Cage::uniform(&low.geom, cage_extrusion)
        } else {
            Cage::fitted(&low.geom, &mesh.geom, &mesh.ray_bvh)
        };
        let curvature = if map_mask & BAKE_MAP_CURVATURE != 0 {
            surface_curvature(&mesh.geom, diagonal(&low.geom) * CURVATURE_RADIUS)
        } else {
            Vec::new()
        };
        let mut high = Self { mesh, cage, facing: 1.0, curvature };
        let step = (texels.tri.len() / 4096).max(1);
        let mut hits_facing = |facing: f32| {
            high.facing = facing;
            let samples = (0..texels.tri.len()).step_by(step).filter_map(|i| texels.at(i));
            samples.filter(|&(t, w)| high.transfer(&low.geom, t, w).is_some()).count()
        };
        let (outward, inward) = (hits_facing(1.0), hits_facing(-1.0));
        high.facing = if inward > outward * 2 { -1.0 } else { 1.0 };
        high
    }

    /// The transfer ray's origin, direction and length for a point on the low-poly surface.
    fn ray(&self, low: &GeometryStore, tri: usize, w: V3) -> (V3, V3, f32) {
        let c = corners(low, tri);
        let up = unit(mix3(c.map(|v| self.cage.up[v]), w));
        let outside = mix(c.map(|v| self.cage.outside[v]), w).max(1e-6);
        let inside = mix(c.map(|v| self.cage.inside[v]), w).max(1e-6);
        (along(mix3(c.map(|v| position(low, v)), w), up, outside), up.map(|x| -x), outside + inside)
    }

    /// The outermost high-poly surface that faces the ray. Back faces belong to another part's far side.
    fn transfer(&self, low: &GeometryStore, tri: usize, w: V3) -> Option<RayHit> {
        let (origin, dir, reach) = self.ray(low, tri, w);
        let mut start = 0.0f32;
        for _ in 0..MAX_BACK_FACES {
            let hit = self.mesh.ray_bvh.raycast(&self.mesh.geom, along(origin, dir, start), dir, reach - start)?;
            if dot(hit.normal, dir) * self.facing < 0.0 {
                return Some(hit);
            }
            start += hit.t + reach * 1e-4;
            if start >= reach {
                break;
            }
        }
        None
    }
}

/// Mean curvature at every vertex, from how much the normals spread over the triangles around it. Weighted by area, so
/// it does not depend on how finely or evenly the surface is divided. `0.5` is flat, above is a ridge, below is a
/// crease, and a ball of `radius` fills the range.
fn surface_curvature(g: &GeometryStore, radius: f32) -> Vec<f32> {
    let mut sum = vec![[0.0f32; 2]; g.vertex_count()];
    for t in 0..g.tri_count() {
        let c = corners(g, t);
        let p = c.map(|v| position(g, v));
        let area_normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let area2 = dot(area_normal, area_normal).sqrt();
        if area2 <= 1e-20 {
            continue;
        }
        let up = area_normal.map(|x| x / area2);
        // The divergence of the interpolated normal, times twice the area.
        let spread: f32 = (0..3).map(|k| dot(normal(g, c[k]), cross(up, sub(p[(k + 2) % 3], p[(k + 1) % 3])))).sum();
        for v in c {
            sum[v][0] += spread;
            sum[v][1] += area2;
        }
    }
    sum.into_iter().map(|[spread, area2]| (0.5 + spread / area2.max(1e-20) * radius * 0.25).clamp(0.0, 1.0)).collect()
}

/// Curvature of the low-poly mesh itself, from how far each vertex stands out from its neighbours.
fn vertex_curvature(g: &GeometryStore) -> Vec<f32> {
    let mut out = vec![0.5f32; g.vertex_count()];
    let dst = out.as_mut_ptr() as usize;
    parallel_for(g.vertex_count(), 2048, |s, e| {
        for v in s..e {
            let neighbours = g.adjacency.neighbors_of(v as u32);
            if neighbours.is_empty() {
                continue;
            }
            let p = position(g, v);
            let (mut sum, mut length) = ([0.0f32; 3], 0.0f32);
            for &other in neighbours {
                let d = sub(position(g, other as usize), p);
                sum = along(sum, d, 1.0);
                length += dot(d, d).sqrt();
            }
            let n = neighbours.len() as f32;
            let out_by = -dot(sum, normal(g, v)) / n / (length / n).max(1e-5);
            // SAFETY: every vertex is written by the one call whose range holds it.
            unsafe { *(dst as *mut f32).add(v) = (0.5 + out_by * 1.8).clamp(0.0, 1.0) };
        }
    });
    out
}

/// A texel's point on the surface that its maps describe.
struct Surface<'a> {
    mesh: &'a Mesh,
    tri: usize,
    pos: V3,
    /// Smooth normal, for shading.
    nrm: V3,
    /// Normal of the triangle itself, for keeping rays on the right side of it.
    face: V3,
}

/// The sums behind occlusion, bent normal and thickness: `[open, bent x, bent y, bent z, thickness]`.
type RaySums = [f32; 5];

struct Bake<'a> {
    low: &'a Mesh,
    high: Option<&'a HighPoly<'a>>,
    texels: &'a Texels,
    /// By triangle corner, as the low-poly mesh is shaded: a tangent normal bends these.
    shaded: Vec<V3>,
    tangents: Vec<[f32; 4]>,
    curvature: Vec<f32>,
    ao_dirs: Vec<Vec<V3>>,
    thickness_dirs: Vec<Vec<V3>>,
    diag: f32,
    mask: u32,
    green: f32,
    /// Every how many texels rays start. `None` when every texel keeps the result of its own rays.
    spacing: Option<usize>,
}

impl<'a> Bake<'a> {
    fn new(low: &'a Mesh, high: Option<&'a HighPoly<'a>>, texels: &'a Texels, ao_rays: u32, mask: u32, flip_green: bool) -> Self {
        let wants = |bits: u32| mask & bits != 0;
        let (shaded, tangents) = if wants(BAKE_MAP_TANGENT_NORMAL) && high.is_some() && low.has_uv0() {
            let shaded = low.shown_corner_normals();
            let tangents = corner_tangents(&low.geom, &low.extract_triangle_uvs(), &shaded);
            (shaded, tangents)
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            low,
            high,
            texels,
            shaded,
            tangents,
            curvature: if wants(BAKE_MAP_CURVATURE) { vertex_curvature(&low.geom) } else { Vec::new() },
            ao_dirs: if wants(BAKE_MAP_AO | BAKE_MAP_BENT_NORMAL) { ray_patterns(ao_rays) } else { Vec::new() },
            thickness_dirs: if wants(BAKE_MAP_THICKNESS) { ray_patterns(ao_rays / 2) } else { Vec::new() },
            diag: diagonal(&low.geom),
            mask,
            green: if flip_green { -1.0 } else { 1.0 },
            spacing: (ao_rays < ENOUGH_RAYS).then_some((texels.tile / RAY_STARTS).clamp(1, MAX_SPACING)),
        }
    }

    fn run(&self) -> Vec<(MeshMapKind, Tex2D)> {
        use MeshMapKind::*;
        let kinds = [
            (BAKE_MAP_TANGENT_NORMAL, TangentNormal),
            (BAKE_MAP_AO, AmbientOcclusion),
            (BAKE_MAP_CURVATURE, Curvature),
            (BAKE_MAP_WORLD_NORMAL, WorldNormal),
            (BAKE_MAP_BENT_NORMAL, BentNormal),
            (BAKE_MAP_THICKNESS, Thickness),
            (BAKE_MAP_POSITION, Position),
            (BAKE_MAP_ID, IdMap),
            (BAKE_MAP_HEIGHT, Height),
            (BAKE_MAP_FACE_GROUPS, FaceGroups),
        ];
        let (w, h) = (self.texels.width, self.texels.height);
        let mut maps: Vec<(MeshMapKind, Tex2D)> = kinds
            .into_iter()
            .filter(|(bit, ..)| self.mask & bit != 0)
            .map(|(_, kind)| (kind, Tex2D::new(w as u32, h as u32, kind.nothing_baked())))
            .collect();
        let outputs: Vec<(MeshMapKind, usize)> = maps.iter_mut().map(|(kind, tex)| (*kind, tex.data.as_mut_ptr() as usize)).collect();

        let casts = self.mask & RAY_MAPS != 0;
        let spacing = self.spacing.unwrap_or(1);
        let mut rays = RayBuffers::new(if casts { w * h } else { 0 }, w, spacing);
        let buffers = rays.pointers();
        let grid = rays.grid;
        parallel_for(h, 4, |y0, y1| {
            for i in y0 * w..y1 * w {
                let Some((tri, weight)) = self.texels.at(i) else { continue };
                let hit = self.high.and_then(|high| high.transfer(&self.low.geom, tri, weight));
                let surface = self.surface(tri, weight, hit.as_ref());
                for &(kind, out) in &outputs {
                    if let Some(value) = self.surface_map(kind, tri, weight, hit.as_ref(), &surface) {
                        // SAFETY: the texel is inside this call's own rows.
                        unsafe { *(out as *mut [f32; 4]).add(i) = value };
                    }
                }
                if casts {
                    // SAFETY: as above.
                    unsafe { buffers.store_surface(i, surface.pos, surface.nrm) };
                    if let Some((slot, pattern)) = grid.slot(i % w, i / w) {
                        // SAFETY: a slot belongs to one texel.
                        unsafe { buffers.store_sums(slot, self.cast(&surface, pattern)) };
                    }
                }
            }
        });
        if casts {
            self.write_ray_maps(&rays, &outputs);
        }
        maps
    }

    fn surface(&self, tri: usize, w: V3, hit: Option<&RayHit>) -> Surface<'a> {
        if let (Some(high), Some(hit)) = (self.high, hit) {
            let g = &high.mesh.geom;
            let tri = hit.tri_index as usize;
            let weights = [1.0 - hit.u - hit.v, hit.u, hit.v];
            let nrm = unit(mix3(corners(g, tri).map(|v| normal(g, v)), weights));
            return Surface {
                mesh: high.mesh,
                tri,
                pos: hit.position,
                nrm: nrm.map(|x| x * high.facing),
                face: hit.normal.map(|x| x * high.facing),
            };
        }
        let g = &self.low.geom;
        let c = corners(g, tri);
        let p = c.map(|v| position(g, v));
        let nrm = unit(mix3(c.map(|v| normal(g, v)), w));
        let face = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        let face = if dot(face, nrm) < 0.0 { face.map(|x| -x) } else { face };
        Surface { mesh: self.low, tri, pos: mix3(p, w), nrm, face }
    }

    /// The value of a map that needs no rays of its own, or `None` for the others.
    fn surface_map(&self, kind: MeshMapKind, tri: usize, w: V3, hit: Option<&RayHit>, surface: &Surface) -> Option<[f32; 4]> {
        let g = &self.low.geom;
        match kind {
            MeshMapKind::TangentNormal => {
                hit?;
                // Neither is normalized after interpolation: `encode_tangent_normal` undoes a decode that does not either.
                let n = mix3([0, 1, 2].map(|k| self.shaded[tri * 3 + k]), w);
                let t = [0, 1, 2].map(|k| self.tangents[tri * 3 + k]);
                let tangent = mix3(t.map(|t| [t[0], t[1], t[2]]), w);
                let [x, y, z] = encode_tangent_normal(surface.nrm, n, tangent, t[0][3])?;
                Some(encode_normal(unit([x, y * self.green, z.max(0.0)])))
            }
            MeshMapKind::Height => {
                // In mesh units for now: `scale_height` brings it into 0 to 1.
                let p = mix3(corners(g, tri).map(|v| position(g, v)), w);
                let up = unit(mix3(corners(g, tri).map(|v| self.high.map_or(normal(g, v), |high| high.cage.up[v])), w));
                Some([hit.map_or(0.0, |hit| dot(sub(hit.position, p), up)); 4])
            }
            MeshMapKind::WorldNormal => Some(encode_normal(surface.nrm)),
            MeshMapKind::Curvature => Some(gray(match (self.high, hit) {
                (Some(high), Some(hit)) => {
                    let c = corners(&high.mesh.geom, surface.tri).map(|v| high.curvature[v]);
                    let k = mix(c, [1.0 - hit.u - hit.v, hit.u, hit.v]);
                    (0.5 + (k - 0.5) * high.facing).clamp(0.0, 1.0)
                }
                _ => mix(corners(g, tri).map(|v| self.curvature[v]), w).clamp(0.0, 1.0),
            })),
            MeshMapKind::Position => {
                // The low-poly surface, because projection painting looks its texels up by this map.
                let p = mix3(corners(g, tri).map(|v| position(g, v)), w);
                let (min, size) = (g.aabb.min, g.aabb.extent());
                let [x, y, z] = [0, 1, 2].map(|k| ((p[k] - min[k]) / size[k].max(1e-5)).clamp(0.0, 1.0));
                Some([x, y, z, 1.0])
            }
            MeshMapKind::IdMap => {
                let group = face_group(surface.mesh, surface.tri).or_else(|| face_group(self.low, tri));
                Some(id_to_color(group.unwrap_or(0)))
            }
            MeshMapKind::FaceGroups => Some(id_to_color(face_group(self.low, tri).unwrap_or(0))),
            MeshMapKind::AmbientOcclusion | MeshMapKind::Thickness | MeshMapKind::BentNormal => None,
        }
    }

    fn cast(&self, s: &Surface, pattern: usize) -> RaySums {
        let (bvh, geom) = (&s.mesh.ray_bvh, &s.mesh.geom);
        let up = if s.nrm[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let tu = unit(cross(up, s.nrm));
        let tv = cross(s.nrm, tu);
        let turn = |d: V3, z: f32| [0, 1, 2].map(|k| tu[k] * d[0] + tv[k] * d[1] + s.nrm[k] * d[2] * z);
        let lift = self.diag * RAY_LIFT;
        let mut sums = [1.0, s.nrm[0], s.nrm[1], s.nrm[2], 1.0];

        if let Some(dirs) = self.ao_dirs.get(pattern) {
            let origin = along(s.pos, s.face, lift);
            let (mut open, mut cast, mut bent) = (0u32, 0u32, [0.0f32; 3]);
            for &d in dirs {
                let dir = turn(d, 1.0);
                // Below the triangle itself: the smooth normal leans over its edge, but nothing there is occluded.
                if dot(dir, s.face) <= 0.0 {
                    continue;
                }
                cast += 1;
                if !bvh.any_hit(origin, dir, self.diag * OCCLUSION_REACH) {
                    open += 1;
                    bent = along(bent, dir, 1.0);
                }
            }
            sums[0] = if cast == 0 { 1.0 } else { open as f32 / cast as f32 };
            sums[1..4].copy_from_slice(&bent.map(|x| x / cast.max(1) as f32));
        }

        if let Some(dirs) = self.thickness_dirs.get(pattern) {
            let origin = along(s.pos, s.face, -lift);
            let (mut depth, mut cast) = (0.0f32, 0u32);
            for &d in dirs {
                let dir = turn(d, -1.0);
                if dot(dir, s.face) >= 0.0 {
                    continue;
                }
                cast += 1;
                depth += bvh.raycast(geom, origin, dir, self.diag).map_or(1.0, |hit| (hit.t / self.diag).clamp(0.0, 1.0));
            }
            sums[4] = if cast == 0 { 1.0 } else { depth / cast as f32 };
        }
        sums
    }

    fn write_ray_maps(&self, rays: &RayBuffers, outputs: &[(MeshMapKind, usize)]) {
        let w = self.texels.width;
        parallel_for(self.texels.height, 8, |y0, y1| {
            for i in y0 * w..y1 * w {
                if self.texels.tri[i] == NONE {
                    continue;
                }
                let sums = if self.spacing.is_some() { self.gather_block(rays, i) } else { rays.sums[i] };
                for &(kind, out) in outputs {
                    let value = match kind {
                        MeshMapKind::AmbientOcclusion => gray(sums[0].clamp(0.0, 1.0)),
                        MeshMapKind::Thickness => gray(sums[4].clamp(0.0, 1.0)),
                        MeshMapKind::BentNormal => {
                            let bent = [sums[1], sums[2], sums[3]];
                            encode_normal(if dot(bent, bent) > 1e-6 { unit(bent) } else { rays.nrm[i] })
                        }
                        _ => continue,
                    };
                    // SAFETY: the texel is inside this call's own rows.
                    unsafe { *(out as *mut [f32; 4]).add(i) = value };
                }
            }
        });
    }

    /// Averages the ray starts around `i` that lie on the same smooth piece of surface. The window is four starts wide
    /// with sloping sides, so it holds each of the 16 ray patterns with the same weight wherever it is centred.
    fn gather_block(&self, rays: &RayBuffers, i: usize) -> RaySums {
        let (w, h) = (self.texels.width, self.texels.height);
        let (x, y) = (i % w, i / w);
        let (pos, nrm) = (rays.pos[i], rays.nrm[i]);
        let RayGrid { spacing, .. } = rays.grid;
        let step = spacing as f32;
        let texel = self.texels.size[self.texels.tri[i] as usize].max(self.diag * 1e-5) * step;
        let reach = |at: usize, limit: usize| {
            let first = (at / spacing).saturating_sub(3) * spacing + spacing / 2;
            (first..=(at + spacing * 5 / 2).min(limit - 1)).step_by(spacing)
        };
        let slope = |a: usize, b: usize| (2.5 - a.abs_diff(b) as f32 / step).min(1.0);
        let (mut sums, mut total) = ([0.0f32; 5], 0.0f32);
        for ny in reach(y, h) {
            let weight_y = slope(y, ny);
            for nx in reach(x, w) {
                let weight = weight_y * slope(x, nx);
                let j = ny * w + nx;
                if weight <= 0.0 || self.texels.tri[j] == NONE {
                    continue;
                }
                let offset = sub(rays.pos[j], pos);
                let apart = dot(offset, offset) > (6.0 * texel) * (6.0 * texel);
                if apart || dot(offset, nrm).abs() > texel || dot(rays.nrm[j], nrm) < 0.9 {
                    continue;
                }
                let Some((slot, _)) = rays.grid.slot(nx, ny) else { continue };
                total += weight;
                for (sum, value) in sums.iter_mut().zip(rays.sums[slot]) {
                    *sum += value * weight;
                }
            }
        }
        if total < ENOUGH_NEIGHBOURS && spacing > 1 {
            let own = self.cast_at(i);
            total += 1.0;
            for (sum, value) in sums.iter_mut().zip(own) {
                *sum += value;
            }
        }
        if total > 0.0 { sums.map(|s| s / total) } else { self.cast_at(i) }
    }

    /// Rays from a texel that is not a ray start.
    fn cast_at(&self, i: usize) -> RaySums {
        let Some((tri, weight)) = self.texels.at(i) else { return [1.0, 0.0, 0.0, 0.0, 1.0] };
        let hit = self.high.and_then(|high| high.transfer(&self.low.geom, tri, weight));
        self.cast(&self.surface(tri, weight, hit.as_ref()), pattern_of(i % self.texels.width, i / self.texels.width))
    }
}

/// The texels that rays start from.
#[derive(Clone, Copy)]
struct RayGrid {
    spacing: usize,
    columns: usize,
}

impl RayGrid {
    /// Where the sums of a texel's rays are kept, and which pattern it casts. `None` when no rays start there.
    fn slot(self, x: usize, y: usize) -> Option<(usize, usize)> {
        let s = self.spacing;
        (x % s == s / 2 && y % s == s / 2).then(|| (y / s * self.columns + x / s, pattern_of(x / s, y / s)))
    }
}

struct RayBuffers {
    grid: RayGrid,
    sums: Vec<RaySums>,
    pos: Vec<V3>,
    nrm: Vec<V3>,
}

#[derive(Clone, Copy)]
struct RayPointers {
    sums: usize,
    pos: usize,
    nrm: usize,
}

impl RayBuffers {
    fn new(texels: usize, width: usize, spacing: usize) -> Self {
        let grid = RayGrid { spacing, columns: width.div_ceil(spacing) };
        let starts = grid.columns * (texels / width).div_ceil(spacing);
        Self { grid, sums: vec![[0.0; 5]; starts], pos: vec![[0.0; 3]; texels], nrm: vec![[0.0; 3]; texels] }
    }

    fn pointers(&mut self) -> RayPointers {
        RayPointers {
            sums: self.sums.as_mut_ptr() as usize,
            pos: self.pos.as_mut_ptr() as usize,
            nrm: self.nrm.as_mut_ptr() as usize,
        }
    }
}

impl RayPointers {
    /// # Safety
    /// The index must be inside the buffer, and no other thread may use it.
    unsafe fn store_sums(self, slot: usize, sums: RaySums) {
        unsafe { *(self.sums as *mut RaySums).add(slot) = sums };
    }

    /// # Safety
    /// As for `store_sums`.
    unsafe fn store_surface(self, i: usize, pos: V3, nrm: V3) {
        unsafe {
            *(self.pos as *mut V3).add(i) = pos;
            *(self.nrm as *mut V3).add(i) = nrm;
        }
    }
}

/// Which of the 16 ray patterns a texel casts, ordered so that neighbours differ most.
fn pattern_of(x: usize, y: usize) -> usize {
    const ORDER: [usize; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
    ORDER[(y & 3) * 4 + (x & 3)]
}

/// 16 cosine-weighted sets of `count` directions around `+z`. Together they are one even set of `16 * count`.
fn ray_patterns(count: u32) -> Vec<Vec<V3>> {
    let n = count.clamp(4, MAX_RAYS);
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    (0..16)
        .map(|k| {
            (0..n)
                .map(|i| {
                    let u = (i as f32 + (k as f32 + 0.5) / 16.0) / n as f32;
                    let phi = golden * i as f32 + std::f32::consts::TAU * k as f32 / 16.0;
                    let r = u.sqrt();
                    unit([r * phi.cos(), r * phi.sin(), (1.0 - u).sqrt().max(0.02)])
                })
                .collect()
        })
        .collect()
}

fn face_group(mesh: &Mesh, tri: usize) -> Option<u32> {
    let Some(AttrColumn::I32(groups)) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) else { return None };
    let face = mesh.geom.tri_to_face.get(tri).copied().unwrap_or(tri as u32) as usize;
    groups.get(face).map(|&group| group as u32)
}

pub(crate) fn id_to_color(id: u32) -> [f32; 4] {
    let h = ((id.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as f32 / 65535.0;
    let rgb = crate::material_graph::hsl_to_rgb([h, 0.78, 0.55]);
    [rgb[0], rgb[1], rgb[2], 1.0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::AttrType;
    use crate::primitives::{make_cube, make_grid, make_uv_sphere};

    const SIZE: u32 = 128;

    fn reshaped(mut mesh: Mesh, shape: impl Fn(V3) -> V3) -> Mesh {
        for v in 0..mesh.geom.vertex_count() {
            let [x, y, z] = shape(position(&mesh.geom, v));
            (mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]) = (x, y, z);
        }
        mesh.geom.recompute_normals_full();
        ready(mesh)
    }

    fn ready(mut mesh: Mesh) -> Mesh {
        mesh.geom.ensure_adjacency();
        mesh.geom.recompute_aabb();
        mesh.ray_bvh.invalidate();
        mesh.ensure_ray_bvh();
        mesh
    }

    fn bumpy(p: V3) -> V3 {
        let bump = 1.0 + 0.06 * (p[0] * 9.0).sin() * (p[1] * 9.0).cos();
        p.map(|x| x * bump)
    }

    fn bake(low: &Mesh, high: &Mesh, cage: f32, rays: u32, map: u32, kind: MeshMapKind) -> Vec<[f32; 4]> {
        bake_from_highpoly_udim(low, Some(high), SIZE, SIZE, 1, 1, cage, rays, 0, map, false).remove(&kind).unwrap().data
    }

    fn tangent_normals(low: &Mesh, high: &Mesh, cage: f32) -> Vec<[f32; 4]> {
        bake(low, high, cage, 1, BAKE_MAP_TANGENT_NORMAL, MeshMapKind::TangentNormal)
    }

    fn difference(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
        let sum: f32 = a.iter().zip(b).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>()).sum();
        (sum / a.len() as f32).sqrt()
    }

    #[test]
    fn automatic_cage_works_at_any_scale() {
        let at = |scale: f32| {
            let low = reshaped(make_uv_sphere(1.0, 24, 12), |p| p.map(|x| x * scale));
            let high = reshaped(make_uv_sphere(1.0, 192, 96), |p| bumpy(p).map(|x| x * scale));
            tangent_normals(&low, &high, 0.0)
        };
        let normals = at(1.0);
        let by_hand = {
            let high = reshaped(make_uv_sphere(1.0, 192, 96), bumpy);
            tangent_normals(&ready(make_uv_sphere(1.0, 24, 12)), &high, 0.12)
        };
        assert!(difference(&normals, &by_hand) < 0.01, "differs from a cage set by hand");
        let flat = |map: &[[f32; 4]]| map.iter().filter(|n| **n == FLAT_NORMAL).count();
        assert_eq!(flat(&normals), flat(&by_hand), "rays missed");
        assert!(difference(&normals, &at(100.0)) < 0.01, "differs at 100 times the size");
    }

    #[test]
    fn a_high_poly_mesh_that_is_inside_out_bakes_the_same() {
        let low = ready(make_uv_sphere(1.0, 24, 12));
        let high = reshaped(make_uv_sphere(1.0, 192, 96), bumpy);
        let mut turned = high.clone();
        for t in turned.geom.tri_indices.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
        turned.geom.recompute_normals_full();
        let turned = ready(turned);
        assert!(difference(&tangent_normals(&low, &high, 0.12), &tangent_normals(&low, &turned, 0.12)) < 0.002);
        let curvature = |high| bake(&low, high, 0.12, 1, BAKE_MAP_CURVATURE, MeshMapKind::Curvature);
        assert!(difference(&curvature(&high), &curvature(&turned)) < 0.01);
    }

    #[test]
    fn the_far_side_of_another_part_is_not_baked() {
        // The cage starts inside a slab that hangs over the floor, so its underside is hit from behind.
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        let slope = |p: V3| [p[0], p[1] + p[0] * 0.2, p[2]];
        let mut high = reshaped(make_grid(3.0, 3.0, 2, 2), slope);
        let slab = reshaped(make_grid(3.0, 3.0, 2, 2), |p| [p[0], 0.6 + p[2] * 0.1, p[2]]);
        let base = high.geom.vertex_count() as u32;
        for v in 0..slab.geom.vertex_count() {
            high.geom.px.push(slab.geom.px[v]);
            high.geom.py.push(slab.geom.py[v]);
            high.geom.pz.push(slab.geom.pz[v]);
            for n in [&mut high.geom.nx, &mut high.geom.ny, &mut high.geom.nz] {
                n.push(0.0);
            }
        }
        for t in slab.geom.tri_indices.chunks_exact(3) {
            high.geom.tri_indices.extend([t[0] + base, t[2] + base, t[1] + base]);
            high.geom.tri_to_face.push(0);
        }
        high.topo = None;
        high.geom.recompute_normals_full();
        let high = ready(high);
        let alone = reshaped(make_grid(3.0, 3.0, 2, 2), slope);
        assert!(difference(&tangent_normals(&low, &high, 0.9), &tangent_normals(&low, &alone, 0.9)) < 0.002);
    }

    #[test]
    fn occlusion_is_read_on_the_high_poly_surface() {
        // The low-poly floor lies under the high-poly one, where every ray would be blocked.
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        let high = reshaped(make_grid(3.0, 3.0, 4, 4), |p| [p[0], 0.1, p[2]]);
        let open = bake(&low, &high, 0.0, 16, BAKE_MAP_AO, MeshMapKind::AmbientOcclusion);
        assert!(open.iter().all(|a| a[0] > 0.99));
    }

    #[test]
    fn curvature_shows_high_poly_ridges_however_finely_they_are_divided() {
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        let wave = |p: V3| [p[0], 0.04 * (p[0] * 12.0).sin(), p[2]];
        let at = |cells: u32| {
            let high = reshaped(make_grid(2.0, 2.0, cells, 4), wave);
            bake(&low, &high, 0.2, 1, BAKE_MAP_CURVATURE, MeshMapKind::Curvature)
        };
        let (coarse, fine) = (at(100), at(400));
        let range = |map: &[[f32; 4]]| {
            let values = map.iter().map(|c| c[0]);
            (values.clone().fold(1.0, f32::min), values.fold(0.0, f32::max))
        };
        let (crease, ridge) = range(&fine);
        assert!(crease < 0.4 && ridge > 0.6, "creases {crease}, ridges {ridge}");
        assert!(difference(&coarse, &fine) < 0.03, "{}", difference(&coarse, &fine));
    }

    #[test]
    fn few_rays_come_close_to_many() {
        let mesh = reshaped(make_uv_sphere(1.0, 96, 48), |p| {
            let bump = 1.0 + 0.25 * (p[0] * 7.0).sin() * (p[1] * 7.0).cos() * (p[2] * 7.0).cos();
            p.map(|x| x * bump)
        });
        let at = |rays: u32| {
            let mask = BAKE_MAP_AO | BAKE_MAP_THICKNESS;
            let mut maps = bake_from_highpoly_udim(&mesh, None, SIZE, SIZE, 1, 1, 0.0, rays, 0, mask, false);
            [MeshMapKind::AmbientOcclusion, MeshMapKind::Thickness].map(|kind| maps.remove(&kind).unwrap().data)
        };
        let ([ao, thickness], [ao_reference, thickness_reference]) = (at(16), at(512));
        // The three grey channels add up, so this is 0.02 per channel.
        assert!(difference(&ao, &ao_reference) < 0.035, "{}", difference(&ao, &ao_reference));
        assert!(difference(&thickness, &thickness_reference) < 0.035, "{}", difference(&thickness, &thickness_reference));
    }

    #[test]
    fn a_large_map_that_leaves_texels_out_matches_one_that_does_not() {
        let mesh = reshaped(make_uv_sphere(1.0, 96, 48), |p| {
            let bump = 1.0 + 0.25 * (p[0] * 7.0).sin() * (p[1] * 7.0).cos() * (p[2] * 7.0).cos();
            p.map(|x| x * bump)
        });
        let size = RAY_STARTS as u32 * 2;
        let occlusion = |rays: u32| {
            let mut maps = bake_from_highpoly_udim(&mesh, None, size, size, 1, 1, 0.0, rays, 0, BAKE_MAP_AO, false);
            maps.remove(&MeshMapKind::AmbientOcclusion).unwrap().data
        };
        let (few, every_texel) = (occlusion(16), occlusion(ENOUGH_RAYS));
        assert!(difference(&few, &every_texel) < 0.03, "{}", difference(&few, &every_texel));
        let covered = Texels::rasterize(&mesh, size, size, 1, 1).covered();
        let largest = few.iter().zip(&every_texel).zip(&covered).filter(|(_, c)| **c != 0).map(|((a, b), _)| (a[0] - b[0]).abs());
        assert!(largest.fold(0.0, f32::max) < 0.35, "a texel was left without its neighbours");
    }

    #[test]
    fn height_is_the_distance_between_the_surfaces() {
        let low = ready(make_uv_sphere(1.0, 96, 48));
        let high = reshaped(make_uv_sphere(1.0, 192, 96), |p| p.map(|x| x * if p[1] > 0.0 { 1.1 } else { 0.95 }));
        let map = bake(&low, &high, 0.2, 1, BAKE_MAP_HEIGHT, MeshMapKind::Height);
        let range = map[0][3];
        assert!((range - 0.1).abs() < 0.003, "range {range}");
        let texels = Texels::rasterize(&low, SIZE, SIZE, 1, 1);
        for (i, texel) in map.iter().enumerate() {
            let Some((tri, w)) = texels.at(i) else { continue };
            let y = mix3(corners(&low.geom, tri).map(|v| position(&low.geom, v)), w)[1];
            let expected = if y > 0.1 { 0.1 } else if y < -0.1 { -0.05 } else { continue };
            assert!(((texel[0] - 0.5) * 2.0 * range - expected).abs() < 0.004, "{} at height {y}", texel[0]);
        }
    }

    #[test]
    fn ids_come_from_the_high_poly_face_groups() {
        let low = ready(make_grid(2.0, 2.0, 1, 1));
        let mut high = ready(make_grid(3.0, 3.0, 2, 1));
        let faces = high.geom.tri_to_face.iter().max().unwrap() + 1;
        if let AttrColumn::I32(groups) =
            high.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, faces as usize)
        {
            *groups = (0..faces as i32).map(|f| f + 5).collect();
        }
        let ids = bake(&low, &high, 0.1, 1, BAKE_MAP_ID, MeshMapKind::IdMap);
        assert!(ids.contains(&id_to_color(5)) && ids.contains(&id_to_color(6)));
    }

    #[test]
    fn objects_are_baked_where_they_stand_unless_side_by_side() {
        let low = ready(make_cube(2.0));
        let mut high = ready(make_cube(2.0));
        assert!(placed_over(&low, &high).is_none());
        high.transform[12] = 0.5;
        let placed = placed_over(&low, &high).expect("overlapping objects keep their offset");
        assert!((placed.geom.aabb.max[0] - 1.5).abs() < 1e-5);
        high.transform[12] = 5.0;
        assert!(placed_over(&low, &high).is_none());
    }
}
