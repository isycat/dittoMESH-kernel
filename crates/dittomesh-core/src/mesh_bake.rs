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
//!
//! Texels on an edge of the detail are read at several places and averaged (`edges`).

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
use crate::paint_tile_engine::DIRTY_TILE_SIZE;
use crate::scene::Mesh;
use crate::surface_map::{TileTris, UvMesh};
use crate::tangents::{corner_tangents, encode_tangent_normal};
use crate::viewport::{invert_mat4, mul_mat4};

mod edges;
pub mod match_names;

pub use match_names::{BakeAoOcclusion, BakeMatchMode, NameRole, cage_matches, parse_part_name, parts_match};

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
    let inv = 1.0 / dot(v, v).sqrt().max(1e-12);
    [v[0] * inv, v[1] * inv, v[2] * inv]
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
    ready_for_own_maps(mesh, mask);
    bake_from_highpoly_udim(mesh, None, width, height, udim_cols, udim_rows, 0.0, ao_rays, seam_dilation_px, mask, false)
}

/// Prepares a mesh for baking the maps in `mask` from itself.
pub(crate) fn ready_for_own_maps(mesh: &mut Mesh, mask: u32) {
    mesh.geom.ensure_adjacency();
    mesh.geom.recompute_aabb();
    if mask & RAY_MAPS != 0 {
        mesh.ensure_ray_bvh();
    }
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
    let (size, udims) = ((width.max(1), height.max(1)), (udim_cols, udim_rows));
    let tc = low.geom.tri_count();
    let expanded = (low.has_uv0() && !low.attrs.uv0_corner().is_some_and(|u| u.len() == tc * 3))
        .then(|| low.extract_triangle_uvs());
    let index = TileTris::of(&UvMesh { mesh: low, expanded: expanded.as_deref(), size, udims });
    let settings = BakeSettings { cage_extrusion, ao_rays, seam_dilation_px, map_mask, flip_green };
    bake_maps(low, high, expanded.as_deref(), &index, size, udims, &settings)
}

pub(crate) struct BakeSettings {
    pub cage_extrusion: f32,
    pub ao_rays: u32,
    pub seam_dilation_px: u32,
    pub map_mask: u32,
    pub flip_green: bool,
}

/// Settings for [`bake_matched_udim`] and [`MaterialLayerStack::bake_maps_matched`].
#[derive(Debug, Clone, Copy)]
pub struct MatchedBakeSettings {
    pub cage_extrusion: f32,
    pub ao_rays: u32,
    pub seam_dilation_px: u32,
    pub map_mask: u32,
    pub flip_green: bool,
    pub match_mode: BakeMatchMode,
    pub ao_occlusion: BakeAoOcclusion,
}

/// Bakes `map_mask` (`BAKE_MAP_*`) into the UVs of `low`, pairing parts by name (`_low` / `_high`) when
/// `settings.match_mode == BakeMatchMode::ByName` and optionally casting AO / bent-normal occlusion from
/// sibling parts and `occluders` when `settings.ao_occlusion == BakeAoOcclusion::Always`.
#[allow(clippy::too_many_arguments)]
pub fn bake_matched_udim(
    low: &Mesh,
    highs: &[&Mesh],
    occluders: &[&Mesh],
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    settings: &MatchedBakeSettings,
) -> HashMap<MeshMapKind, Tex2D> {
    bake_matched_with_cage_udim(low, highs, occluders, None, width, height, udim_cols, udim_rows, settings)
}

/// [`bake_matched_udim`] with an optional artist-supplied `cage` mesh whose surface defines transfer ray
/// start points and skew directions.
#[allow(clippy::too_many_arguments)]
pub fn bake_matched_with_cage_udim(
    low: &Mesh,
    highs: &[&Mesh],
    occluders: &[&Mesh],
    cage: Option<&Mesh>,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    settings: &MatchedBakeSettings,
) -> HashMap<MeshMapKind, Tex2D> {
    let (size, udims) = ((width.max(1), height.max(1)), (udim_cols, udim_rows));
    let tc = low.geom.tri_count();
    let expanded = (low.has_uv0() && !low.attrs.uv0_corner().is_some_and(|u| u.len() == tc * 3))
        .then(|| low.extract_triangle_uvs());
    let index = TileTris::of(&UvMesh { mesh: low, expanded: expanded.as_deref(), size, udims });
    bake_maps_matched_with_cage(low, highs, occluders, cage, expanded.as_deref(), &index, size, udims, settings)
}

/// [`bake_from_highpoly_udim`] with the triangles that `index` found for each tile of the texture.
pub(crate) fn bake_maps(
    low: &Mesh,
    high: Option<&Mesh>,
    cached_low_uvs: Option<&[[f32; 2]]>,
    index: &TileTris,
    size: (u32, u32),
    udims: (u32, u32),
    settings: &BakeSettings,
) -> HashMap<MeshMapKind, Tex2D> {
    let matched = MatchedBakeSettings {
        cage_extrusion: settings.cage_extrusion,
        ao_rays: settings.ao_rays,
        seam_dilation_px: settings.seam_dilation_px,
        map_mask: settings.map_mask,
        flip_green: settings.flip_green,
        match_mode: BakeMatchMode::All,
        ao_occlusion: BakeAoOcclusion::Always,
    };
    let highs = high.map(|h| vec![h]).unwrap_or_default();
    bake_maps_matched_with_cage(low, &highs, &[], None, cached_low_uvs, index, size, udims, &matched)
}

/// [`bake_matched_with_cage_udim`] with a precomputed `TileTris` index.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bake_maps_matched_with_cage(
    low: &Mesh,
    highs: &[&Mesh],
    occluders: &[&Mesh],
    cage: Option<&Mesh>,
    cached_low_uvs: Option<&[[f32; 2]]>,
    index: &TileTris,
    size: (u32, u32),
    udims: (u32, u32),
    settings: &MatchedBakeSettings,
) -> HashMap<MeshMapKind, Tex2D> {
    use match_names::{
        MaybeOwnedMesh, expand_high_candidates, in_low_space, low_triangle_parts, merge_high_meshes, nearby_occluder,
        pair_low_parts,
    };

    let &MatchedBakeSettings {
        cage_extrusion,
        ao_rays,
        seam_dilation_px,
        map_mask,
        flip_green,
        match_mode,
        ao_occlusion,
    } = settings;
    let tc = low.geom.tri_count();
    let owned_low_uvs;
    let low_uvs: &[[f32; 2]] = match cached_low_uvs {
        Some(uvs) if uvs.len() == tc * 3 => uvs,
        _ => match low.attrs.uv0_corner().filter(|u| u.len() == tc * 3) {
            Some(cuv) => cuv,
            None => {
                owned_low_uvs = if low.has_uv0() { low.extract_triangle_uvs() } else { Vec::new() };
                &owned_low_uvs
            }
        },
    };
    let texels = Texels::rasterize(low, low_uvs, index, size, udims);
    let diag = diagonal(&low.geom);

    // Place optional custom cage mesh into `low`'s local space (zero-copy when transforms already match).
    let cage_storage: Option<MaybeOwnedMesh<'_>> = cage
        .filter(|c| c.geom.tri_count() > 0 && c.geom.vertex_count() > 0)
        .and_then(|c| in_low_space(low, c));
    let custom_cage = cage_storage.as_deref();

    // Prepare nearby sibling AO occluders in `low`'s local space (empty when OnlySameName).
    let occluder_storage: Vec<MaybeOwnedMesh<'_>> = if ao_occlusion == BakeAoOcclusion::Always && (map_mask & RAY_MAPS) != 0 {
        let reach = diag * OCCLUSION_REACH;
        occluders.iter().filter_map(|&occ| nearby_occluder(low, occ, reach)).collect()
    } else {
        Vec::new()
    };

    // Resolve per-part or single high-poly meshes in `low`'s local space.
    let mut part_storage: Vec<MaybeOwnedMesh<'_>> = Vec::new();
    let mut multi_part_tris: Option<(Vec<u32>, Vec<Option<usize>>)> = None;

    if match_mode == BakeMatchMode::ByName && !highs.is_empty() {
        if let Some(tri_part) = low_triangle_parts(low) {
            let mut candidates: Vec<(String, Option<MaybeOwnedMesh<'_>>)> = expand_high_candidates(low, highs)
                .into_iter()
                .map(|(name, mesh)| (name, Some(mesh)))
                .collect();
            let candidate_names: Vec<&str> = candidates.iter().map(|(name, _)| name.as_str()).collect();
            let allow_same_plain = highs.len() == 1 && !highs[0].imported_parts.is_empty();
            let pairings = pair_low_parts(low, &candidate_names, allow_same_plain);
            if pairings.iter().any(|p| !p.is_empty()) {
                let mut part_mesh_idx: Vec<Option<usize>> = Vec::with_capacity(pairings.len());
                for (part_i, cand_indices) in pairings.iter().enumerate() {
                    if cand_indices.is_empty() {
                        part_mesh_idx.push(None);
                    } else if cand_indices.len() == 1 {
                        let mesh_slot = part_storage.len();
                        let taken = candidates[cand_indices[0]].1.take();
                        let mesh = match taken {
                            Some(m) => m,
                            None => {
                                // Shared by two low parts with identical stem: rebuild BVH on clone.
                                let idx = part_mesh_idx.iter().flatten().copied().next().unwrap_or(0);
                                let mut cloned = (*part_storage[idx]).clone();
                                cloned.ensure_ray_bvh();
                                MaybeOwnedMesh::Owned(cloned)
                            }
                        };
                        part_storage.push(mesh);
                        part_mesh_idx.push(Some(mesh_slot));
                    } else {
                        let refs: Vec<&Mesh> = cand_indices.iter().filter_map(|&idx| candidates[idx].1.as_deref()).collect();
                        let mesh_slot = part_storage.len();
                        part_storage.push(MaybeOwnedMesh::Owned(merge_high_meshes(&low.imported_parts[part_i].name, &refs)));
                        part_mesh_idx.push(Some(mesh_slot));
                    }
                }
                multi_part_tris = Some((tri_part, part_mesh_idx));
            }
        }
    }

    let targets = if let Some((tri_part, part_mesh_idx)) = multi_part_tris {
        let mut part_tris: Vec<Vec<usize>> = vec![Vec::new(); part_mesh_idx.len()];
        for (tri, &p) in tri_part.iter().enumerate() {
            if (p as usize) < part_tris.len() {
                part_tris[p as usize].push(tri);
            }
        }
        let parts: Vec<Option<HighPoly<'_>>> = part_mesh_idx
            .iter()
            .enumerate()
            .map(|(part_i, slot)| {
                let mesh = &*part_storage[(*slot)?];
                Some(HighPoly::new(low, mesh, &texels, cage_extrusion, custom_cage, map_mask, Some(&part_tris[part_i])))
            })
            .collect();
        HighTargets::ByPart { tri_part, parts }
    } else if highs.is_empty() {
        HighTargets::None
    } else if highs.len() == 1 {
        let placed = placed_over(low, highs[0]).map(MaybeOwnedMesh::Owned).unwrap_or(MaybeOwnedMesh::Borrowed(highs[0]));
        part_storage.push(placed);
        HighTargets::Single(HighPoly::new(low, &part_storage[0], &texels, cage_extrusion, custom_cage, map_mask, None))
    } else {
        let placed_all: Vec<MaybeOwnedMesh<'_>> = highs
            .iter()
            .map(|&h| placed_over(low, h).map(MaybeOwnedMesh::Owned).unwrap_or(MaybeOwnedMesh::Borrowed(h)))
            .collect();
        let refs: Vec<&Mesh> = placed_all.iter().map(|m| &**m).collect();
        part_storage.push(MaybeOwnedMesh::Owned(merge_high_meshes(&low.name, &refs)));
        HighTargets::Single(HighPoly::new(low, &part_storage[0], &texels, cage_extrusion, custom_cage, map_mask, None))
    };

    let ao_occluder_refs: Vec<&Mesh> = occluder_storage.iter().map(|m| &**m).collect();
    let bake = Bake::new(low, low_uvs, &targets, &ao_occluder_refs, ao_occlusion, &texels, ao_rays, map_mask, flip_green);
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
    let is_interior_edge = |i: usize| {
        let tri = texels.tri[i];
        if tri == NONE {
            return true;
        }
        let tri_size = texels.size[tri as usize];
        let p = map[i];
        let apart = |j: usize| {
            let other = texels.tri[j];
            if other == NONE {
                return true;
            }
            if other == tri {
                return false;
            }
            let q = map[j];
            let dx = (p[0] - q[0]) * extent[0];
            let dy = (p[1] - q[1]) * extent[1];
            let dz = (p[2] - q[2]) * extent[2];
            let thresh = 4.0 * tri_size.max(texels.size[other as usize]);
            dx * dx + dy * dy + dz * dz > thresh * thresh
        };
        apart(i - 1) || apart(i + 1) || apart(i - w) || apart(i + w)
    };
    let mut distance = vec![0.0f32; w * h];
    if w > 2 && h > 2 {
        let out = distance.as_mut_ptr() as usize;
        parallel_for(h - 2, 16, |y0, y1| {
            for y in (y0 + 1)..(y1 + 1) {
                let row = y * w;
                for x in 1..(w - 1) {
                    let i = row + x;
                    if !is_interior_edge(i) {
                        // SAFETY: the texel is inside this call's own rows.
                        unsafe { *(out as *mut f32).add(i) = far };
                    }
                }
            }
        });
    }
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
    let inv_far = 1.0 / far;
    let pos_out = position.data.as_mut_ptr() as usize;
    let dist_ref = &distance;
    parallel_for(h, 16, |y0, y1| {
        let dst = pos_out as *mut [f32; 4];
        for i in y0 * w..y1 * w {
            // SAFETY: each row belongs exclusively to this worker slice.
            unsafe { (*dst.add(i))[3] = dist_ref[i] * inv_far };
        }
    });
}

/// Turns signed distances into grey: 0.5 on the low-poly surface, 1 at the largest distance outside it, 0 at the same
/// distance inside. The alpha keeps that distance, because a grey map alone does not say how deep it is.
fn scale_height(map: &mut Tex2D) {
    let range = max_abs_channel0(&map.data);
    let scale = if range > 0.0 { 0.5 / range } else { 0.0 };
    let w = map.width as usize;
    let h = map.height as usize;
    let out = map.data.as_mut_ptr() as usize;
    parallel_for(h, 16, |y0, y1| {
        let dst = out as *mut [f32; 4];
        for i in y0 * w..y1 * w {
            // SAFETY: each row belongs exclusively to this worker slice.
            unsafe {
                let p = dst.add(i);
                let grey = 0.5 + (*p)[0] * scale;
                *p = [grey, grey, grey, range];
            }
        }
    });
}

pub(super) fn max_abs_channel0(data: &[[f32; 4]]) -> f32 {
    if data.len() < 65_536 {
        return data.iter().fold(0.0f32, |range, texel| range.max(texel[0].abs()));
    }
    let best = std::sync::Mutex::new(0.0f32);
    parallel_for(data.len(), 16_384, |s, e| {
        let mut local = 0.0f32;
        for texel in &data[s..e] {
            local = local.max(texel[0].abs());
        }
        let mut g = best.lock().unwrap();
        if local > *g {
            *g = local;
        }
    });
    best.into_inner().unwrap()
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
    let mut placed = Mesh::from_parts(high.name.clone(), high.geom.clone_for_undo(), None);
    placed.attrs = high.attrs.clone_for_undo();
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
    /// The corners of each triangle in the atlas, in texels.
    uv: Vec<[[f32; 2]; 3]>,
}

impl Texels {
    fn rasterize(low: &Mesh, uvs: &[[f32; 2]], index: &TileTris, (w, h): (u32, u32), (cols, rows): (u32, u32)) -> Self {
        let g = &low.geom;
        let (wu, hu) = (w as usize, h as usize);
        let double_area = |p: &[[f32; 2]; 3]| (p[1][1] - p[2][1]) * (p[0][0] - p[2][0]) + (p[2][0] - p[1][0]) * (p[0][1] - p[2][1]);
        let tc = g.tri_count();
        let uv_tris = uvs.len() / 3;
        let (mut size, mut uv) = if uv_tris == tc {
            let mut size: Vec<f32> = Vec::with_capacity(tc);
            let mut uv: Vec<[[f32; 2]; 3]> = Vec::with_capacity(tc);
            unsafe {
                size.set_len(tc);
                uv.set_len(tc);
            }
            (size, uv)
        } else {
            (vec![0.0f32; tc], vec![[[0.0f32; 2]; 3]; tc])
        };
        let (size_out, uv_out) = (size.as_mut_ptr() as usize, uv.as_mut_ptr() as usize);
        parallel_for(uv_tris, 16_384, |from, to| {
            for t in from..to {
                let p = tri_uvs_to_atlas_px([uvs[t * 3], uvs[t * 3 + 1], uvs[t * 3 + 2]], w, h, cols, rows);
                let area = double_area(&p).abs();
                let [pa, pb, pc] = corners(g, t).map(|v| position(g, v));
                let normal = cross(sub(pb, pa), sub(pc, pa));
                // SAFETY: each triangle is this call's own, and there are three UVs for every one.
                unsafe {
                    *(uv_out as *mut [[f32; 2]; 3]).add(t) = p;
                    *(size_out as *mut f32).add(t) = if area < 1e-8 { 0.0 } else { (dot(normal, normal).sqrt() / area).sqrt() };
                }
            }
        });

        let mut tri = vec![NONE; wu * hu];
        // `weight[i]` is only ever read when `tri[i] != NONE`, and both are written together below.
        let mut weight: Vec<[f32; 2]> = Vec::with_capacity(wu * hu);
        unsafe { weight.set_len(wu * hu) };
        let (tri_out, weight_out) = (tri.as_mut_ptr() as usize, weight.as_mut_ptr() as usize);
        const SIDE: usize = DIRTY_TILE_SIZE as usize;
        parallel_for(index.tiles(), 4, |from, to| {
            for tile in from..to {
                let [left, top] = index.corner(tile);
                let ends = [(left + SIDE).min(wu), (top + SIDE).min(hu)];
                for &t in index.of_tile(tile) {
                    let p = &uv[t as usize];
                    let [p0, p1, p2] = *p;
                    let inv_area = 1.0 / double_area(p);
                    let span = |k: usize, start: usize| {
                        let low = p0[k].min(p1[k]).min(p2[k]).floor().max(0.0) as usize;
                        let high = p0[k].max(p1[k]).max(p2[k]).ceil().max(0.0) as usize;
                        low.max(start)..(high + 1).min(ends[k])
                    };
                    let dl0_dx = (p1[1] - p2[1]) * inv_area;
                    let dl1_dx = (p2[1] - p0[1]) * inv_area;
                    let dl0_dy = (p2[0] - p1[0]) * inv_area;
                    let dl1_dy = (p0[0] - p2[0]) * inv_area;
                    let xs = span(0, left);
                    if xs.is_empty() {
                        continue;
                    }
                    let fx0 = xs.start as f32 + 0.5 - p2[0];
                    let base_l0 = dl0_dx * fx0;
                    let base_l1 = dl1_dx * fx0;
                    let max_t = xs.end - xs.start - 1;
                    let clip_edge = |a: f32, d: f32, lo: &mut f32, hi: &mut f32| -> bool {
                        const BOUND_EPS: f32 = 2e-4;
                        if d.abs() <= 1e-12 {
                            return a >= -BOUND_EPS;
                        }
                        let root = (-BOUND_EPS - a) / d;
                        if d > 0.0 {
                            *lo = (*lo).max(root);
                        } else {
                            *hi = (*hi).min(root);
                        }
                        *lo <= *hi
                    };
                    for y in span(1, top) {
                        let fy = y as f32 + 0.5 - p2[1];
                        let l0_row = base_l0 + dl0_dy * fy;
                        let l1_row = base_l1 + dl1_dy * fy;
                        let (t_lo, t_hi) = if max_t > 4 {
                            let mut lo = 0.0f32;
                            let mut hi = max_t as f32;
                            if !clip_edge(l0_row, dl0_dx, &mut lo, &mut hi)
                                || !clip_edge(l1_row, dl1_dx, &mut lo, &mut hi)
                                || !clip_edge(1.0 - l0_row - l1_row, -dl0_dx - dl1_dx, &mut lo, &mut hi)
                            {
                                continue;
                            }
                            let a = (lo.floor() as i32).clamp(0, max_t as i32) as usize;
                            let b = (hi.ceil() as i32).clamp(0, max_t as i32) as usize;
                            if a > b {
                                continue;
                            }
                            (a, b)
                        } else {
                            (0, max_t)
                        };
                        let tf = t_lo as f32;
                        let mut l0 = l0_row + tf * dl0_dx;
                        let mut l1 = l1_row + tf * dl1_dx;
                        let row = y * wu;
                        for x in (xs.start + t_lo)..=(xs.start + t_hi) {
                            if l0 >= -1e-4 && l1 >= -1e-4 && 1.0 - l0 - l1 >= -1e-4 {
                                // SAFETY: the texel is in this call's own tile, so no other thread writes it.
                                unsafe {
                                    *(tri_out as *mut u32).add(row + x) = t;
                                    *(weight_out as *mut [f32; 2]).add(row + x) = [l0, l1];
                                }
                            }
                            l0 += dl0_dx;
                            l1 += dl1_dx;
                        }
                    }
                }
            }
        });
        Self { width: wu, height: hu, tile: (w / cols.max(1)).min(h / rows.max(1)) as usize, tri, weight, size, uv }
    }

    fn at(&self, texel: usize) -> Option<(usize, V3)> {
        let tri = self.tri[texel];
        let [a, b] = self.weight[texel];
        (tri != NONE).then_some((tri as usize, [a, b, 1.0 - a - b]))
    }

    fn covered(&self) -> Vec<u8> {
        let n = self.tri.len();
        if n < 65_536 {
            return self.tri.iter().map(|&t| u8::from(t != NONE)).collect();
        }
        let mut out: Vec<u8> = Vec::with_capacity(n);
        unsafe { out.set_len(n) };
        let dst_p = out.as_mut_ptr() as usize;
        let tris = &self.tri;
        parallel_for(n, 16_384, |s, e| unsafe {
            let dst = dst_p as *mut u8;
            for i in s..e {
                *dst.add(i) = u8::from(tris[i] != NONE);
            }
        });
        out
    }
}

/// How far along the smooth low-poly normal the high-poly surface is looked for, at every low-poly vertex.
/// When built from an artist-supplied cage mesh (`outer`), transfer rays start on the cage triangle and pass
/// straight through the corresponding low-poly point, giving exact per-vertex reach and skew control.
struct Cage {
    up: Vec<V3>,
    outside: Vec<f32>,
    inside: Vec<f32>,
    outer: Option<Vec<V3>>,
}

impl Cage {
    fn uniform(low: &GeometryStore, distance: f32) -> Self {
        let n = low.vertex_count();
        Self { up: smooth_normals(low), outside: vec![distance; n], inside: vec![distance * 1.5; n], outer: None }
    }

    /// Builds a cage directly from an artist-authored cage mesh in `low`'s local space.
    ///
    /// When `cage` matches `low`'s vertex and triangle topology (the standard workflow of duplicating and
    /// pushing/skewing the low-poly mesh), every vertex uses its exact corresponding cage vertex position for
    /// full skew control. Otherwise each low-poly vertex casts along its smooth normal onto `cage`'s surface.
    fn from_mesh(low: &GeometryStore, cage: &Mesh, fallback_extrusion: f32) -> Self {
        let smooth = smooth_normals(low);
        let n = low.vertex_count();
        let diag = diagonal(low);
        let room = diag * 0.004;
        let min_inside = if fallback_extrusion > 0.0 { fallback_extrusion * 1.5 } else { room };

        let same_topology = cage.geom.vertex_count() == n && cage.geom.tri_indices == low.tri_indices;
        let outer: Vec<V3> = if same_topology {
            (0..n).map(|v| position(&cage.geom, v)).collect()
        } else {
            let limit = diag * MAX_AUTO_REACH;
            let mut bvh_storage = None;
            let bvh = if cage.ray_bvh.is_valid() {
                &cage.ray_bvh
            } else {
                let mut built = RayBvh::default();
                built.build(&cage.geom);
                bvh_storage.insert(built)
            };
            let mut pts = vec![[0.0f32; 3]; n];
            let out = pts.as_mut_ptr() as usize;
            parallel_for(n, 1024, |s, e| {
                for v in s..e {
                    let p = position(low, v);
                    let dir = smooth[v];
                    let hit = bvh
                        .raycast(&cage.geom, p, dir, limit)
                        .or_else(|| bvh.raycast(&cage.geom, p, dir.map(|x| -x), limit));
                    let pos = hit.map_or_else(|| along(p, dir, room), |h| h.position);
                    // SAFETY: each vertex belongs exclusively to this range.
                    unsafe { *(out as *mut V3).add(v) = pos };
                }
            });
            pts
        };

        let mut up = Vec::with_capacity(n);
        let mut outside = Vec::with_capacity(n);
        let mut inside = Vec::with_capacity(n);
        for v in 0..n {
            let delta = sub(outer[v], position(low, v));
            let dist = dot(delta, delta).sqrt();
            up.push(if dist > 1e-6 { delta.map(|x| x / dist) } else { smooth[v] });
            outside.push(dist.max(room));
            inside.push((dist * 1.5).max(min_inside));
        }
        Self { up, outside, inside, outer: Some(outer) }
    }

    /// The distances that reach every high-poly vertex from the low-poly triangle nearest to it. Local, so that an arm
    /// with thick sculpted detail does not make the rays of the chest start on the far side of the arm.
    fn fitted(low: &GeometryStore, high: &GeometryStore, high_bvh: &RayBvh, low_tris: Option<&[usize]>) -> Self {
        let up = smooth_normals(low);
        let n = low.vertex_count();
        let diag = diagonal(low);
        let limit = diag * MAX_AUTO_REACH;
        let mut reach = vec![[0.0f32; 2]; n];
        let mut widen = |t: usize, height: f32| {
            for v in corners(low, t) {
                let side = &mut reach[v][usize::from(height < 0.0)];
                *side = side.max(height.abs().min(limit));
            }
        };

        // From the high-poly mesh to the low-poly one: finds detail that the low-poly mesh is too coarse to hit.
        let index = match low_tris {
            Some(tris) => TriSpatialIndex::build_subset(low, tris),
            None => TriSpatialIndex::build(low),
        };
        let count = high.vertex_count();
        let step = count.div_ceil(MAX_CAGE_SAMPLES).max(1);
        let samples = count.div_ceil(step);
        let mut found: Vec<(u32, f32)> = Vec::with_capacity(samples);
        // SAFETY: `(u32, f32)` is `Copy`; every slot `0..samples` is written in `parallel_for` below.
        unsafe { found.set_len(samples) };
        let out = found.as_mut_ptr() as usize;
        parallel_for(samples, 1024, |s, e| {
            let dst = out as *mut (u32, f32);
            for i in s..e {
                let p = position(high, i * step);
                let val = if let Some(hit) = index.nearest(p, Some(limit)) {
                    let c = corners(low, hit.tri);
                    let offset = sub(p, mix3(c.map(|v| position(low, v)), hit.bary));
                    let side = dot(offset, mix3(c.map(|v| up[v]), hit.bary));
                    let height = dot(offset, offset).sqrt().copysign(side);
                    (hit.tri as u32, height)
                } else {
                    (NONE, 0.0f32)
                };
                // SAFETY: every index is written by the one call whose range holds it.
                unsafe { *dst.add(i) = val };
            }
        });
        for (tri, height) in found {
            if tri != NONE {
                widen(tri as usize, height);
            }
        }

        // From the low-poly mesh to the high-poly one: finds large high-poly faces that have no vertex nearby.
        // Parallelized across low-poly triangles with deterministic merge into `reach`.
        let low_count = low_tris.map_or_else(|| low.tri_count(), <[usize]>::len);
        let mut tri_reach: Vec<[f32; 2]> = Vec::with_capacity(low_count);
        // SAFETY: `[f32; 2]` is `Copy`; every slot `0..low_count` is written in `parallel_for` below.
        unsafe { tri_reach.set_len(low_count) };
        let tr_out = tri_reach.as_mut_ptr() as usize;
        let up_ref = &up;
        parallel_for(low_count, 256, |s, e| {
            let dst = tr_out as *mut [f32; 2];
            for idx in s..e {
                let t = low_tris.map_or(idx, |tris| tris[idx]);
                let c = corners(low, t);
                let pos3 = c.map(|v| position(low, v));
                let up3 = c.map(|v| up_ref[v]);
                let mut local = [0.0f32; 2];
                for w in [[1.0 / 3.0; 3], [0.98, 0.01, 0.01], [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]] {
                    let p = mix3(pos3, w);
                    let n = unit(mix3(up3, w));
                    let above = high_bvh.raycast(high, p, n, limit).map(|hit| hit.t);
                    let below = high_bvh.raycast(high, p, n.map(|x| -x), limit).map(|hit| -hit.t);
                    let height = match (above, below) {
                        (Some(a), Some(b)) => Some(if a < -b { a } else { b }),
                        (a, b) => a.or(b),
                    };
                    if let Some(h) = height {
                        let side = &mut local[usize::from(h < 0.0)];
                        *side = side.max(h.abs().min(limit));
                    }
                }
                // SAFETY: each `idx` is unique to this worker slice.
                unsafe { *dst.add(idx) = local };
            }
        });
        for (idx, [out_h, in_h]) in tri_reach.into_iter().enumerate() {
            if out_h > 0.0 || in_h > 0.0 {
                let t = low_tris.map_or(idx, |tris| tris[idx]);
                for v in corners(low, t) {
                    reach[v][0] = reach[v][0].max(out_h);
                    reach[v][1] = reach[v][1].max(in_h);
                }
            }
        }

        // The nearest point is not always straight along the normal, so leave room for slanted rays.
        let room = diag * 0.004;
        let side = |k: usize| reach.iter().map(|r| r[k] * 1.25 + room).collect();
        Self { up, outside: side(0), inside: side(1), outer: None }
    }
}

/// Vertex normals averaged over vertices in the same place, so that a cage has no gaps along hard edges.
fn smooth_normals(g: &GeometryStore) -> Vec<V3> {
    let vc = g.vertex_count();
    let key = |v: usize| position(g, v).map(|x| (x + 0.0).to_bits());
    let mut map: crate::det_hash::DetHashMap<[u32; 3], usize> =
        crate::det_hash::DetHashMap::with_capacity_and_hasher(vc, Default::default());
    let mut sums: Vec<V3> = Vec::with_capacity(vc);
    let mut slot = vec![0usize; vc];
    for v in 0..vc {
        let idx = *map.entry(key(v)).or_insert_with(|| {
            let i = sums.len();
            sums.push([0.0; 3]);
            i
        });
        slot[v] = idx;
        sums[idx] = along(sums[idx], normal(g, v), 1.0);
    }
    (0..vc)
        .map(|v| {
            let sum = sums[slot[v]];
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
    face_groups: Option<&'a [i32]>,
}

impl<'a> HighPoly<'a> {
    fn new(
        low: &Mesh,
        mesh: &'a Mesh,
        texels: &Texels,
        cage_extrusion: f32,
        custom_cage: Option<&Mesh>,
        map_mask: u32,
        low_tris: Option<&[usize]>,
    ) -> Self {
        let cage = if let Some(cage_mesh) = custom_cage {
            Cage::from_mesh(&low.geom, cage_mesh, cage_extrusion)
        } else if cage_extrusion > 0.0 {
            Cage::uniform(&low.geom, cage_extrusion)
        } else {
            Cage::fitted(&low.geom, &mesh.geom, &mesh.ray_bvh, low_tris)
        };
        let curvature = if map_mask & BAKE_MAP_CURVATURE != 0 {
            surface_curvature(&mesh.geom, diagonal(&low.geom) * CURVATURE_RADIUS)
        } else {
            Vec::new()
        };
        let face_groups = face_group_slice(mesh);
        let mut high = Self { mesh, cage, facing: 1.0, curvature, face_groups };
        let step = (texels.tri.len() / 4096).max(1);
        let matches_subset = |t: usize| low_tris.is_none_or(|tris| tris.binary_search(&t).is_ok());
        let probes: Vec<(usize, V3)> = (0..texels.tri.len())
            .step_by(step)
            .filter_map(|i| texels.at(i))
            .filter(|&(t, _)| matches_subset(t))
            .collect();
        let outward = std::sync::atomic::AtomicUsize::new(0);
        let inward = std::sync::atomic::AtomicUsize::new(0);
        parallel_for(probes.len(), 64, |s, e| {
            let (mut out_c, mut in_c) = (0usize, 0usize);
            for &(t, w) in &probes[s..e] {
                let c = corners(&low.geom, t);
                let low_p = mix3(c.map(|v| position(&low.geom, v)), w);
                let (origin, dir, reach, _) = high.ray_with_low(c, low_p, w);
                if high.transfer_ray_with_facing(origin, dir, reach, 1.0).is_some() {
                    out_c += 1;
                }
                if high.transfer_ray_with_facing(origin, dir, reach, -1.0).is_some() {
                    in_c += 1;
                }
            }
            if out_c > 0 {
                outward.fetch_add(out_c, std::sync::atomic::Ordering::Relaxed);
            }
            if in_c > 0 {
                inward.fetch_add(in_c, std::sync::atomic::Ordering::Relaxed);
            }
        });
        high.facing = if inward.into_inner() > outward.into_inner() * 2 { -1.0 } else { 1.0 };
        high
    }

    /// The transfer ray's origin, direction, length and optional smooth cage up vector for a point on the low-poly surface.
    #[inline(always)]
    fn ray_with_low(&self, c: [usize; 3], low_p: V3, w: V3) -> (V3, V3, f32, Option<V3>) {
        let inside = mix(c.map(|v| self.cage.inside[v]), w).max(1e-6);
        if let Some(outer) = &self.cage.outer {
            let cage_p = mix3(c.map(|v| outer[v]), w);
            let delta = sub(cage_p, low_p);
            let dist = dot(delta, delta).sqrt();
            if dist > 1e-6 {
                let inv = -1.0 / dist;
                return (cage_p, delta.map(|x| x * inv), dist + inside, None);
            }
        }
        let up = unit(mix3(c.map(|v| self.cage.up[v]), w));
        let outside = mix(c.map(|v| self.cage.outside[v]), w).max(1e-6);
        (along(low_p, up, outside), up.map(|x| -x), outside + inside, Some(up))
    }

    #[inline(always)]
    fn transfer_ray_with_facing(&self, origin: V3, dir: V3, reach: f32, facing: f32) -> Option<RayHit> {
        let mut start = 0.0f32;
        for _ in 0..MAX_BACK_FACES {
            let hit = self.mesh.ray_bvh.raycast(&self.mesh.geom, along(origin, dir, start), dir, reach - start)?;
            if dot(hit.normal, dir) * facing < 0.0 {
                return Some(hit);
            }
            start += hit.t + reach * 1e-4;
            if start >= reach {
                break;
            }
        }
        None
    }

    /// The outermost high-poly surface that faces the ray, using a pre-interpolated low-poly point.
    #[inline(always)]
    fn transfer_with_low(&self, c: [usize; 3], low_p: V3, w: V3) -> (Option<RayHit>, Option<V3>) {
        let (origin, dir, reach, cage_up) = self.ray_with_low(c, low_p, w);
        (self.transfer_ray_with_facing(origin, dir, reach, self.facing), cage_up)
    }
}

/// Mean curvature at every vertex, from how much the normals spread over the triangles around it. Weighted by area, so
/// it does not depend on how finely or evenly the surface is divided. `0.5` is flat, above is a ridge, below is a
/// crease, and a ball of `radius` fills the range.
fn surface_curvature(g: &GeometryStore, radius: f32) -> Vec<f32> {
    let tc = g.tri_count();
    let vc = g.vertex_count();
    let mut sum = vec![[0.0f32; 2]; vc];
    if tc >= 16_384 {
        let mut tri_vals: Vec<[f32; 2]> = Vec::with_capacity(tc);
        // SAFETY: `[f32; 2]` is `Copy`; every index `0..tc` is written in `parallel_for` below.
        unsafe { tri_vals.set_len(tc) };
        let out = tri_vals.as_mut_ptr() as usize;
        parallel_for(tc, 4096, |s, e| {
            let dst = out as *mut [f32; 2];
            for t in s..e {
                let c = corners(g, t);
                let p = c.map(|v| position(g, v));
                let area_normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                let area2 = dot(area_normal, area_normal).sqrt();
                if area2 <= 1e-20 {
                    // SAFETY: each triangle belongs exclusively to this range.
                    unsafe { *dst.add(t) = [0.0, 0.0] };
                    continue;
                }
                let inv_area2 = 1.0 / area2;
                let up = area_normal.map(|x| x * inv_area2);
                let spread: f32 = (0..3)
                    .map(|k| dot(normal(g, c[k]), cross(up, sub(p[(k + 2) % 3], p[(k + 1) % 3]))))
                    .sum();
                // SAFETY: each triangle belongs exclusively to this range.
                unsafe { *dst.add(t) = [spread, area2] };
            }
        });
        for (t, [spread, area2]) in tri_vals.into_iter().enumerate() {
            if area2 <= 1e-20 {
                continue;
            }
            for v in corners(g, t) {
                sum[v][0] += spread;
                sum[v][1] += area2;
            }
        }
    } else {
        for t in 0..tc {
            let c = corners(g, t);
            let p = c.map(|v| position(g, v));
            let area_normal = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let area2 = dot(area_normal, area_normal).sqrt();
            if area2 <= 1e-20 {
                continue;
            }
            let inv_area2 = 1.0 / area2;
            let up = area_normal.map(|x| x * inv_area2);
            // The divergence of the interpolated normal, times twice the area.
            let spread: f32 = (0..3)
                .map(|k| dot(normal(g, c[k]), cross(up, sub(p[(k + 2) % 3], p[(k + 1) % 3]))))
                .sum();
            for v in c {
                sum[v][0] += spread;
                sum[v][1] += area2;
            }
        }
    }
    let scale = radius * 0.25;
    sum.into_iter().map(|[spread, area2]| (0.5 + spread / area2.max(1e-20) * scale).clamp(0.0, 1.0)).collect()
}

/// Curvature of the low-poly mesh itself, from how far each vertex stands out from its neighbours.
fn vertex_curvature(g: &GeometryStore) -> Vec<f32> {
    let vc = g.vertex_count();
    let mut out: Vec<f32> = Vec::with_capacity(vc);
    // SAFETY: `f32` is `Copy`; every slot `0..vc` is written in `parallel_for` below.
    unsafe { out.set_len(vc) };
    let dst = out.as_mut_ptr() as usize;
    parallel_for(vc, 2048, |s, e| {
        let out_ptr = dst as *mut f32;
        for v in s..e {
            let neighbours = g.adjacency.neighbors_of(v as u32);
            if neighbours.is_empty() {
                // SAFETY: every vertex is written by the one call whose range holds it.
                unsafe { *out_ptr.add(v) = 0.5 };
                continue;
            }
            let p = position(g, v);
            let (mut sum, mut length) = ([0.0f32; 3], 0.0f32);
            for &other in neighbours {
                let d = sub(position(g, other as usize), p);
                sum = along(sum, d, 1.0);
                length += dot(d, d).sqrt();
            }
            let inv_n = 1.0 / neighbours.len() as f32;
            let out_by = -dot(sum, normal(g, v)) * inv_n / (length * inv_n).max(1e-5);
            // SAFETY: every vertex is written by the one call whose range holds it.
            unsafe { *out_ptr.add(v) = (0.5 + out_by * 1.8).clamp(0.0, 1.0) };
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

enum HighTargets<'a> {
    None,
    Single(HighPoly<'a>),
    ByPart { tri_part: Vec<u32>, parts: Vec<Option<HighPoly<'a>>> },
}

impl<'a> HighTargets<'a> {
    fn any(&self) -> bool {
        match self {
            Self::None => false,
            Self::Single(_) => true,
            Self::ByPart { parts, .. } => parts.iter().any(Option::is_some),
        }
    }

    fn for_tri(&self, tri: usize) -> Option<&HighPoly<'a>> {
        match self {
            Self::None => None,
            Self::Single(high) => Some(high),
            Self::ByPart { tri_part, parts } => {
                let p = *tri_part.get(tri)? as usize;
                parts.get(p)?.as_ref()
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LowTexel {
    tri: usize,
    c: [usize; 3],
    pos: V3,
    w: V3,
    cage_up: Option<V3>,
}

struct Bake<'a> {
    low: &'a Mesh,
    high: &'a HighTargets<'a>,
    /// Nearby sibling meshes in `low`'s local space that block AO / bent-normal rays when `ao_occlusion == Always`.
    ao_occluders: &'a [&'a Mesh],
    has_other_ao_occluders: bool,
    texels: &'a Texels,
    /// By triangle corner, as the low-poly mesh is shaded: a tangent normal bends these.
    shaded: Vec<V3>,
    tangents: Vec<[f32; 4]>,
    low_face_normals: Vec<V3>,
    curvature: Vec<f32>,
    low_face_groups: Option<&'a [i32]>,
    ao_dirs: Vec<Vec<V3>>,
    thickness_dirs: Vec<Vec<V3>>,
    diag: f32,
    inv_diag: f32,
    lift: f32,
    occlusion_reach: f32,
    min_texel_size: f32,
    aabb_min: V3,
    aabb_inv_extent: V3,
    mask: u32,
    green: f32,
    /// Every how many texels rays start. `None` when every texel keeps the result of its own rays.
    spacing: Option<usize>,
}

impl<'a> Bake<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        low: &'a Mesh,
        low_uvs: &[[f32; 2]],
        high: &'a HighTargets<'a>,
        ao_occluders: &'a [&'a Mesh],
        ao_occlusion: BakeAoOcclusion,
        texels: &'a Texels,
        ao_rays: u32,
        mask: u32,
        flip_green: bool,
    ) -> Self {
        let wants = |bits: u32| mask & bits != 0;
        let (shaded, tangents) = if wants(BAKE_MAP_TANGENT_NORMAL) && high.any() && !low_uvs.is_empty() {
            let shaded = low.shown_corner_normals();
            let tangents = corner_tangents(&low.geom, low_uvs, &shaded);
            (shaded, tangents)
        } else {
            (Vec::new(), Vec::new())
        };
        let diag = diagonal(&low.geom);
        let has_other_ao_occluders = ao_occlusion == BakeAoOcclusion::Always
            && (!ao_occluders.is_empty() || matches!(high, HighTargets::ByPart { .. }));
        let tc = low.geom.tri_count();
        let low_face_normals: Vec<V3> = if !wants(RAY_MAPS) {
            Vec::new()
        } else if tc >= 16_384 {
            let mut norms: Vec<V3> = Vec::with_capacity(tc);
            // SAFETY: `[f32; 3]` is `Copy`; every index `0..tc` is written in `parallel_for` below.
            unsafe { norms.set_len(tc) };
            let out = norms.as_mut_ptr() as usize;
            let g = &low.geom;
            parallel_for(tc, 4096, |s, e| {
                let dst = out as *mut V3;
                for t in s..e {
                    let c = corners(g, t);
                    let p = c.map(|v| position(g, v));
                    // SAFETY: each triangle index belongs exclusively to this slice.
                    unsafe { *dst.add(t) = unit(cross(sub(p[1], p[0]), sub(p[2], p[0]))) };
                }
            });
            norms
        } else {
            (0..tc)
                .map(|t| {
                    let c = corners(&low.geom, t);
                    let p = c.map(|v| position(&low.geom, v));
                    unit(cross(sub(p[1], p[0]), sub(p[2], p[0])))
                })
                .collect()
        };
        Self {
            low,
            high,
            ao_occluders,
            has_other_ao_occluders,
            texels,
            shaded,
            tangents,
            low_face_normals,
            curvature: if wants(BAKE_MAP_CURVATURE) { vertex_curvature(&low.geom) } else { Vec::new() },
            low_face_groups: face_group_slice(low),
            ao_dirs: if wants(BAKE_MAP_AO | BAKE_MAP_BENT_NORMAL) { ray_patterns(ao_rays) } else { Vec::new() },
            thickness_dirs: if wants(BAKE_MAP_THICKNESS) { ray_patterns(ao_rays / 2) } else { Vec::new() },
            diag,
            inv_diag: 1.0 / diag,
            lift: diag * RAY_LIFT,
            occlusion_reach: diag * OCCLUSION_REACH,
            min_texel_size: diag * 1e-5,
            aabb_min: low.geom.aabb.min,
            aabb_inv_extent: low.geom.aabb.extent().map(|e| 1.0 / e.max(1e-5)),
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
            .map(|(_, kind)| (kind, unsafe { Tex2D::new_uninit(w as u32, h as u32) }))
            .collect();
        let outputs: Vec<(MeshMapKind, usize)> = maps.iter_mut().map(|(kind, tex)| (*kind, tex.data.as_mut_ptr() as usize)).collect();
        let all_defaults: Vec<(usize, [f32; 4])> = outputs.iter().map(|&(kind, ptr)| (ptr, kind.nothing_baked())).collect();
        let surface_outputs: Vec<(MeshMapKind, usize, [f32; 4])> = outputs
            .iter()
            .copied()
            .filter(|(kind, _)| !matches!(kind, AmbientOcclusion | Thickness | BentNormal))
            .map(|(kind, ptr)| (kind, ptr, kind.nothing_baked()))
            .collect();
        let ray_outputs: Vec<(MeshMapKind, usize)> = outputs
            .iter()
            .copied()
            .filter(|(kind, _)| matches!(kind, AmbientOcclusion | Thickness | BentNormal))
            .collect();

        let casts = !ray_outputs.is_empty();
        let use_starts = self.spacing.is_some();
        let spacing = self.spacing.unwrap_or(1);
        let mut rays = RayBuffers::new(if casts { w * h } else { 0 }, w, spacing, use_starts);
        let buffers = rays.pointers();
        let grid = rays.grid;
        let half_s = spacing / 2;
        parallel_for(h, 4, |y0, y1| {
            let mut id_cache = (0u32, id_to_color(0));
            for y in y0..y1 {
                let row = y * w;
                let is_ray_row = casts && y % spacing == half_s;
                let sy = y / spacing;
                let row_slot_base = sy * grid.columns;
                let mut next_ray_x = half_s;
                let mut sx = 0usize;
                for x in 0..w {
                    let is_ray_texel = if is_ray_row && x == next_ray_x {
                        next_ray_x += spacing;
                        let cur_sx = sx;
                        sx += 1;
                        Some(cur_sx)
                    } else {
                        None
                    };
                    let i = row + x;
                    let Some((tri, weight)) = self.texels.at(i) else {
                        for &(out, default) in &all_defaults {
                            // SAFETY: the texel is inside this call's own rows.
                            unsafe { *(out as *mut [f32; 4]).add(i) = default };
                        }
                        continue;
                    };
                    let low_c = corners(&self.low.geom, tri);
                    let low_pos = mix3(low_c.map(|v| position(&self.low.geom, v)), weight);
                    let high = self.high.for_tri(tri);
                    let (hit, cage_up) = match high {
                        Some(high) => high.transfer_with_low(low_c, low_pos, weight),
                        None => (None, None),
                    };
                    let low_texel = LowTexel { tri, c: low_c, pos: low_pos, w: weight, cage_up };
                    let surface = self.surface_with(low_texel, high, hit.as_ref());
                    for &(kind, out, default) in &surface_outputs {
                        let value = self
                            .surface_map_with(kind, low_texel, high, hit.as_ref(), &surface, &mut id_cache)
                            .unwrap_or(default);
                        // SAFETY: the texel is inside this call's own rows.
                        unsafe { *(out as *mut [f32; 4]).add(i) = value };
                    }
                    if casts {
                        // SAFETY: as above.
                        unsafe { buffers.store_surface(i, surface.pos, surface.nrm) };
                        if let Some(cur_sx) = is_ray_texel {
                            let slot = row_slot_base + cur_sx;
                            let pattern = pattern_of(cur_sx, sy);
                            let sums = self.cast(&surface, pattern);
                            if use_starts {
                                // SAFETY: a slot belongs to one texel.
                                unsafe { buffers.store_start(slot, surface.pos, surface.nrm, sums) };
                            } else {
                                // SAFETY: a slot belongs to one texel.
                                unsafe { buffers.store_sums(slot, sums) };
                            }
                        }
                    }
                }
            }
        });
        if casts {
            self.write_ray_maps(&rays, &ray_outputs);
        }
        self.smooth_edges(casts.then_some(&rays), &outputs);
        maps
    }

    #[inline(always)]
    fn surface_with(&self, low: LowTexel, high: Option<&HighPoly<'a>>, hit: Option<&RayHit>) -> Surface<'a> {
        if let (Some(high), Some(hit)) = (high, hit) {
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
        let nrm = unit(mix3(low.c.map(|v| normal(g, v)), low.w));
        let face = if let Some(&raw_face) = self.low_face_normals.get(low.tri) {
            if dot(raw_face, nrm) < 0.0 { raw_face.map(|x| -x) } else { raw_face }
        } else {
            [0.0; 3]
        };
        Surface { mesh: self.low, tri: low.tri, pos: low.pos, nrm, face }
    }

    /// The value of a map that needs no rays of its own, or `None` for the others.
    #[inline(always)]
    fn surface_map_with(
        &self,
        kind: MeshMapKind,
        low: LowTexel,
        high: Option<&HighPoly<'a>>,
        hit: Option<&RayHit>,
        surface: &Surface,
        id_cache: &mut (u32, [f32; 4]),
    ) -> Option<[f32; 4]> {
        let g = &self.low.geom;
        match kind {
            MeshMapKind::TangentNormal => {
                hit?;
                // Neither is normalized after interpolation: `encode_tangent_normal` undoes a decode that does not either.
                let base = low.tri * 3;
                let n = mix3([self.shaded[base], self.shaded[base + 1], self.shaded[base + 2]], low.w);
                let t0 = self.tangents[base];
                let t1 = self.tangents[base + 1];
                let t2 = self.tangents[base + 2];
                let tangent = mix3([[t0[0], t0[1], t0[2]], [t1[0], t1[1], t1[2]], [t2[0], t2[1], t2[2]]], low.w);
                let [x, y, z] = encode_tangent_normal(surface.nrm, n, tangent, t0[3])?;
                Some(encode_normal(unit([x, y * self.green, z.max(0.0)])))
            }
            MeshMapKind::Height => {
                // In mesh units for now: `scale_height` brings it into 0 to 1.
                let Some(hit) = hit else {
                    return Some([0.0; 4]);
                };
                let up = low
                    .cage_up
                    .unwrap_or_else(|| unit(mix3(low.c.map(|v| high.map_or(normal(g, v), |high| high.cage.up[v])), low.w)));
                Some([dot(sub(hit.position, low.pos), up); 4])
            }
            MeshMapKind::WorldNormal => Some(encode_normal(surface.nrm)),
            MeshMapKind::Curvature => Some(gray(match (high, hit) {
                (Some(high), Some(hit)) => {
                    let hc = corners(&high.mesh.geom, surface.tri).map(|v| high.curvature[v]);
                    let k = mix(hc, [1.0 - hit.u - hit.v, hit.u, hit.v]);
                    (0.5 + (k - 0.5) * high.facing).clamp(0.0, 1.0)
                }
                _ => mix(low.c.map(|v| self.curvature[v]), low.w).clamp(0.0, 1.0),
            })),
            MeshMapKind::Position => {
                // The low-poly surface, because projection painting looks its texels up by this map.
                let x = ((low.pos[0] - self.aabb_min[0]) * self.aabb_inv_extent[0]).clamp(0.0, 1.0);
                let y = ((low.pos[1] - self.aabb_min[1]) * self.aabb_inv_extent[1]).clamp(0.0, 1.0);
                let z = ((low.pos[2] - self.aabb_min[2]) * self.aabb_inv_extent[2]).clamp(0.0, 1.0);
                Some([x, y, z, 1.0])
            }
            MeshMapKind::IdMap => {
                let high_group = high
                    .filter(|_| hit.is_some())
                    .and_then(|h| face_group_from_slice(h.face_groups, &h.mesh.geom, surface.tri));
                let group = high_group.or_else(|| face_group_from_slice(self.low_face_groups, g, low.tri)).unwrap_or(0);
                if group != id_cache.0 {
                    id_cache.0 = group;
                    id_cache.1 = id_to_color(group);
                }
                Some(id_cache.1)
            }
            MeshMapKind::FaceGroups => {
                let group = face_group_from_slice(self.low_face_groups, g, low.tri).unwrap_or(0);
                if group != id_cache.0 {
                    id_cache.0 = group;
                    id_cache.1 = id_to_color(group);
                }
                Some(id_cache.1)
            }
            MeshMapKind::AmbientOcclusion | MeshMapKind::Thickness | MeshMapKind::BentNormal => None,
        }
    }

    fn cast(&self, s: &Surface, pattern: usize) -> RaySums {
        let (bvh, geom) = (&s.mesh.ray_bvh, &s.mesh.geom);
        let up = if s.nrm[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
        let tu = unit(cross(up, s.nrm));
        let tv = cross(s.nrm, tu);
        let f_tu = dot(tu, s.face);
        let f_tv = dot(tv, s.face);
        let f_nrm = dot(s.nrm, s.face);
        let turn = |d: V3, z: f32| {
            let dz = d[2] * z;
            [
                tu[0] * d[0] + tv[0] * d[1] + s.nrm[0] * dz,
                tu[1] * d[0] + tv[1] * d[1] + s.nrm[1] * dz,
                tu[2] * d[0] + tv[2] * d[1] + s.nrm[2] * dz,
            ]
        };
        let mut sums = [1.0, s.nrm[0], s.nrm[1], s.nrm[2], 1.0];

        if let Some(dirs) = self.ao_dirs.get(pattern) {
            let origin = along(s.pos, s.face, self.lift);
            let reach = self.occlusion_reach;
            let wants_bent = (self.mask & BAKE_MAP_BENT_NORMAL) != 0;
            let (mut open, mut cast, mut bent) = (0u32, 0u32, [0.0f32; 3]);
            for &d in dirs {
                // Below the triangle itself: the smooth normal leans over its edge, but nothing there is occluded.
                if f_tu * d[0] + f_tv * d[1] + f_nrm * d[2] <= 0.0 {
                    continue;
                }
                let dir = turn(d, 1.0);
                cast += 1;
                let occluded = bvh.any_hit(origin, dir, reach)
                    || (self.has_other_ao_occluders && self.ao_hit_other_parts(s.mesh, origin, dir, reach));
                if !occluded {
                    open += 1;
                    if wants_bent {
                        bent[0] += dir[0];
                        bent[1] += dir[1];
                        bent[2] += dir[2];
                    }
                }
            }
            if cast == 0 {
                sums[0] = 1.0;
                sums[1] = 0.0;
                sums[2] = 0.0;
                sums[3] = 0.0;
            } else {
                let inv_cast = 1.0 / cast as f32;
                sums[0] = open as f32 * inv_cast;
                if wants_bent {
                    sums[1] = bent[0] * inv_cast;
                    sums[2] = bent[1] * inv_cast;
                    sums[3] = bent[2] * inv_cast;
                }
            }
        }

        if let Some(dirs) = self.thickness_dirs.get(pattern) {
            let origin = along(s.pos, s.face, -self.lift);
            let inv_diag = self.inv_diag;
            let (mut depth, mut cast) = (0.0f32, 0u32);
            for &d in dirs {
                if f_tu * d[0] + f_tv * d[1] - f_nrm * d[2] >= 0.0 {
                    continue;
                }
                let dir = turn(d, -1.0);
                cast += 1;
                depth += bvh.raycast(geom, origin, dir, self.diag).map_or(1.0, |hit| (hit.t * inv_diag).clamp(0.0, 1.0));
            }
            sums[4] = if cast == 0 { 1.0 } else { depth / cast as f32 };
        }
        sums
    }

    /// Tests occlusion against other matched parts (in multi-part bakes) and nearby sibling meshes.
    fn ao_hit_other_parts(&self, own_mesh: &Mesh, origin: V3, dir: V3, reach: f32) -> bool {
        if let HighTargets::ByPart { parts, .. } = self.high {
            for part in parts.iter().flatten() {
                if !std::ptr::eq(part.mesh, own_mesh) && part.mesh.ray_bvh.any_hit(origin, dir, reach) {
                    return true;
                }
            }
        }
        self.ao_occluders
            .iter()
            .any(|occ| !std::ptr::eq(*occ, own_mesh) && occ.ray_bvh.any_hit(origin, dir, reach))
    }

    fn write_ray_maps(&self, rays: &RayBuffers, ray_outputs: &[(MeshMapKind, usize)]) {
        let (w, h) = (self.texels.width, self.texels.height);
        let has_spacing = self.spacing.is_some();
        let spacing = rays.grid.spacing;
        let x_taps_table: Vec<([(usize, f32); 8], usize)> = if has_spacing {
            let mut tbl = Vec::with_capacity(w);
            let mut qx = 0usize;
            let mut rx = 0usize;
            for x in 0..w {
                tbl.push(x_gather_taps(x, w, qx, rays.grid));
                rx += 1;
                if rx == spacing {
                    rx = 0;
                    qx += 1;
                }
            }
            tbl
        } else {
            Vec::new()
        };
        parallel_for(h, 8, |y0, y1| {
            for y in y0..y1 {
                let row = y * w;
                let (y_taps, y_count) = if has_spacing {
                    y_gather_taps(y, h, rays.grid)
                } else {
                    ([(0, 0.0); 8], 0)
                };
                for x in 0..w {
                    let i = row + x;
                    if self.texels.tri[i] != NONE {
                        let sums = if has_spacing {
                            let (ref x_taps, x_count) = x_taps_table[x];
                            self.gathered_with_taps(rays, i, x, y, &x_taps[..x_count], &y_taps[..y_count])
                        } else {
                            rays.sums[i]
                        };
                        let up = rays.nrm[i];
                        for &(kind, out) in ray_outputs {
                            if let Some(value) = ray_value(kind, sums, up) {
                                // SAFETY: the texel is inside this call's own rows.
                                unsafe { *(out as *mut [f32; 4]).add(i) = value };
                            }
                        }
                    }
                }
            }
        });
    }

    /// Averages the ray starts around `i` that lie on the same smooth piece of surface using precomputed
    /// horizontal and vertical gather taps over the compact L2-resident `RayStart` grid.
    fn gather_block_taps(
        &self,
        rays: &RayBuffers,
        i: usize,
        pos: V3,
        nrm: V3,
        x_taps: &[(usize, f32)],
        y_taps: &[(usize, f32)],
    ) -> (RaySums, f32) {
        if x_taps.is_empty() || y_taps.is_empty() {
            return ([0.0; 5], 0.0);
        }
        let step = rays.grid.spacing as f32;
        let texel = self.texels.size[self.texels.tri[i] as usize].max(self.min_texel_size) * step;
        let max_d2 = (6.0 * texel) * (6.0 * texel);
        let starts = rays.starts.as_slice();

        let (mut sums, mut total) = ([0.0f32; 5], 0.0f32);
        for &(row_slot, weight_y) in y_taps {
            let row_starts = &starts[row_slot..];
            for &(tsx, wx) in x_taps {
                let st = row_starts[tsx];
                if st.valid {
                    let offset = sub(st.pos, pos);
                    if dot(offset, offset) <= max_d2
                        && dot(offset, nrm).abs() <= texel
                        && dot(st.nrm, nrm) >= 0.9
                    {
                        let weight = weight_y * wx;
                        total += weight;
                        sums[0] += st.sums[0] * weight;
                        sums[1] += st.sums[1] * weight;
                        sums[2] += st.sums[2] * weight;
                        sums[3] += st.sums[3] * weight;
                        sums[4] += st.sums[4] * weight;
                    }
                }
            }
        }
        (sums, total)
    }

    /// What the rays around texel `i` found, with rays of its own where those are too few.
    fn gathered_with_taps(
        &self,
        rays: &RayBuffers,
        i: usize,
        x: usize,
        y: usize,
        x_taps: &[(usize, f32)],
        y_taps: &[(usize, f32)],
    ) -> RaySums {
        let (mut sums, mut total) = self.gather_block_taps(rays, i, rays.pos[i], rays.nrm[i], x_taps, y_taps);
        if total < ENOUGH_NEIGHBOURS && rays.grid.spacing > 1 {
            let own = self.cast_at_xy(i, x, y);
            total += 1.0;
            for (sum, value) in sums.iter_mut().zip(own) {
                *sum += value;
            }
        }
        if total > 0.0 {
            let inv_total = 1.0 / total;
            sums.map(|s| s * inv_total)
        } else {
            self.cast_at_xy(i, x, y)
        }
    }

    /// Rays from a texel that is not a ray start.
    fn cast_at_xy(&self, i: usize, x: usize, y: usize) -> RaySums {
        let Some((tri, weight)) = self.texels.at(i) else { return [1.0, 0.0, 0.0, 0.0, 1.0] };
        let c = corners(&self.low.geom, tri);
        let pos = mix3(c.map(|v| position(&self.low.geom, v)), weight);
        let high = self.high.for_tri(tri);
        let (hit, cage_up) = match high {
            Some(high) => high.transfer_with_low(c, pos, weight),
            None => (None, None),
        };
        let low = LowTexel { tri, c, pos, w: weight, cage_up };
        self.cast(&self.surface_with(low, high, hit.as_ref()), pattern_of(x, y))
    }
}

/// The texels that rays start from.
#[derive(Clone, Copy)]
struct RayGrid {
    spacing: usize,
    columns: usize,
}

fn y_gather_taps(y: usize, h: usize, grid: RayGrid) -> ([(usize, f32); 8], usize) {
    let RayGrid { spacing, columns } = grid;
    let inv_step = 1.0 / spacing as f32;
    let half_s = spacing / 2;
    let mut sy = (y / spacing).saturating_sub(3);
    let mut ny = sy * spacing + half_s;
    let last_y = (y + spacing * 5 / 2).min(h - 1);
    let mut taps = [(0usize, 0.0f32); 8];
    let mut count = 0usize;
    while ny <= last_y && count < taps.len() {
        let wy = (2.5 - y.abs_diff(ny) as f32 * inv_step).min(1.0);
        if wy > 0.0 {
            taps[count] = (sy * columns, wy);
            count += 1;
        }
        ny += spacing;
        sy += 1;
    }
    (taps, count)
}

#[inline]
fn x_gather_taps(x: usize, w: usize, qx: usize, grid: RayGrid) -> ([(usize, f32); 8], usize) {
    let spacing = grid.spacing;
    let inv_step = 1.0 / spacing as f32;
    let half_s = spacing / 2;
    let mut sx = qx.saturating_sub(3);
    let mut nx = sx * spacing + half_s;
    let last_x = (x + spacing * 5 / 2).min(w - 1);
    let mut taps = [(0usize, 0.0f32); 8];
    let mut count = 0usize;
    while nx <= last_x && count < taps.len() {
        let wx = (2.5 - x.abs_diff(nx) as f32 * inv_step).min(1.0);
        if wx > 0.0 {
            taps[count] = (sx, wx);
            count += 1;
        }
        nx += spacing;
        sx += 1;
    }
    (taps, count)
}

#[derive(Clone, Copy)]
struct RayStart {
    pos: V3,
    nrm: V3,
    sums: RaySums,
    valid: bool,
}

impl RayStart {
    const EMPTY: Self = Self { pos: [0.0; 3], nrm: [0.0; 3], sums: [0.0; 5], valid: false };
}

struct RayBuffers {
    grid: RayGrid,
    sums: Vec<RaySums>,
    starts: Vec<RayStart>,
    pos: Vec<V3>,
    nrm: Vec<V3>,
}

#[derive(Clone, Copy)]
struct RayPointers {
    sums: usize,
    starts: usize,
    pos: usize,
    nrm: usize,
}

impl RayBuffers {
    fn new(texels: usize, width: usize, spacing: usize, use_starts: bool) -> Self {
        let grid = RayGrid { spacing, columns: width.div_ceil(spacing) };
        let start_count = if texels > 0 { grid.columns * (texels / width).div_ceil(spacing) } else { 0 };
        // `pos[i]` and `nrm[i]` are written for every covered texel (`tri[i] != NONE`) before any read.
        let mut pos: Vec<V3> = Vec::with_capacity(texels);
        let mut nrm: Vec<V3> = Vec::with_capacity(texels);
        unsafe {
            pos.set_len(texels);
            nrm.set_len(texels);
        }
        let (sums, starts) = if use_starts {
            (Vec::new(), vec![RayStart::EMPTY; start_count])
        } else {
            // `sums[i]` is written for every covered texel (`tri[i] != NONE`) before any read.
            let mut sums: Vec<RaySums> = Vec::with_capacity(start_count);
            unsafe { sums.set_len(start_count) };
            (sums, Vec::new())
        };
        Self { grid, sums, starts, pos, nrm }
    }

    fn pointers(&mut self) -> RayPointers {
        RayPointers {
            sums: self.sums.as_mut_ptr() as usize,
            starts: self.starts.as_mut_ptr() as usize,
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
    /// The index must be inside the buffer, and no other thread may use it.
    unsafe fn store_start(self, slot: usize, pos: V3, nrm: V3, sums: RaySums) {
        unsafe { *(self.starts as *mut RayStart).add(slot) = RayStart { pos, nrm, sums, valid: true } };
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

/// What a map holds for the rays of a texel, or `None` for a map that needs none. `up` stands in for a bent normal
/// where every ray was blocked.
fn ray_value(kind: MeshMapKind, sums: RaySums, up: V3) -> Option<[f32; 4]> {
    match kind {
        MeshMapKind::AmbientOcclusion => Some(gray(sums[0].clamp(0.0, 1.0))),
        MeshMapKind::Thickness => Some(gray(sums[4].clamp(0.0, 1.0))),
        MeshMapKind::BentNormal => {
            let bent = [sums[1], sums[2], sums[3]];
            Some(encode_normal(if dot(bent, bent) > 1e-6 { unit(bent) } else { up }))
        }
        _ => None,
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

fn face_group_slice(mesh: &Mesh) -> Option<&[i32]> {
    let AttrColumn::I32(groups) = mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET)? else { return None };
    Some(groups.as_slice())
}

fn face_group_from_slice(groups: Option<&[i32]>, geom: &GeometryStore, tri: usize) -> Option<u32> {
    let groups = groups?;
    let face = geom.tri_to_face.get(tri).copied().unwrap_or(tri as u32) as usize;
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

    fn texels_of(mesh: &Mesh, size: u32) -> Texels {
        let (size, udims, uvs) = ((size, size), (1, 1), mesh.extract_triangle_uvs());
        Texels::rasterize(mesh, &uvs, &TileTris::of(&UvMesh { mesh, expanded: Some(&uvs), size, udims }), size, udims)
    }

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
        let covered = texels_of(&mesh, size).covered();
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
        let texels = texels_of(&low, SIZE);
        for (i, texel) in map.iter().enumerate() {
            let Some((tri, w)) = texels.at(i) else { continue };
            let y = mix3(corners(&low.geom, tri).map(|v| position(&low.geom, v)), w)[1];
            let expected = if y > 0.1 { 0.1 } else if y < -0.1 { -0.05 } else { continue };
            assert!(((texel[0] - 0.5) * 2.0 * range - expected).abs() < 0.004, "{} at height {y}", texel[0]);
        }
    }

    #[test]
    fn edges_hold_the_mean_of_what_they_cover() {
        // A step that runs across the texels at an angle.
        let low = ready(make_grid(2.0, 2.0, 1, 1));
        let step = |p: V3| [p[0], if p[0] + p[2] * 0.3 > 0.0 { 0.1 } else { 0.0 }, p[2]];
        let high = reshaped(make_grid(2.0, 2.0, 400, 400), step);
        let at = |size: u32| {
            let map = bake_from_highpoly_udim(&low, Some(&high), size, size, 1, 1, 0.2, 1, 0, BAKE_MAP_HEIGHT, false);
            map[&MeshMapKind::Height].data.clone()
        };
        let (map, fine) = (at(32), at(256));
        let mut between = 0;
        for (i, texel) in map.iter().enumerate() {
            let covered = (0..64).map(|k| fine[(i / 32 * 8 + k / 8) * 256 + i % 32 * 8 + k % 8][0]).sum::<f32>() / 64.0;
            assert!((texel[0] - covered).abs() < 0.08, "{} is not {covered}", texel[0]);
            between += usize::from(texel[0] > 0.55 && texel[0] < 0.95);
        }
        assert!(between >= 20, "only {between} texels lie between the two heights");
    }

    #[test]
    fn ids_are_not_mixed_at_edges() {
        let low = ready(make_grid(2.0, 2.0, 1, 1));
        let mut high = ready(make_grid(2.0, 2.0, 7, 5));
        let faces = high.geom.tri_to_face.iter().max().unwrap() + 1;
        if let AttrColumn::I32(groups) =
            high.attrs.ensure_column(AttrDomain::Face, semantic::FACE_SET, AttrType::I32, faces as usize)
        {
            *groups = (0..faces as i32).collect();
        }
        let known: Vec<_> = (0..faces).map(id_to_color).collect();
        let mask = BAKE_MAP_ID | BAKE_MAP_WORLD_NORMAL;
        let ids = bake_from_highpoly_udim(&low, Some(&high), SIZE, SIZE, 1, 1, 0.1, 1, 0, mask, false);
        assert!(ids[&MeshMapKind::IdMap].data.iter().all(|id| known.contains(id)));
    }

    #[test]
    fn islands_that_touch_only_in_the_uvs_do_not_mix() {
        let mut low = ready(make_cube(2.0));
        low.uv_smart_project(0.65, 0.0);
        let maps = bake_own_maps(&mut low, (SIZE, SIZE), (1, 1), 4, 0, BAKE_MAP_WORLD_NORMAL);
        let texels = texels_of(&low, SIZE);
        for (i, texel) in maps[&MeshMapKind::WorldNormal].data.iter().enumerate() {
            let Some((tri, w)) = texels.at(i) else { continue };
            let n = unit(mix3(corners(&low.geom, tri).map(|v| normal(&low.geom, v)), w));
            let is = [0, 1, 2].map(|k| texel[k] * 2.0 - 1.0);
            assert!(dot(is, n) > 0.5, "{is:?} is not {n:?}");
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

    fn combine_with_parts(name: &str, named_parts: &[(&str, &Mesh, [f32; 2], [f32; 2])]) -> Mesh {
        use crate::io_scene::ImportedPart;
        let mut geom = GeometryStore::default();
        let mut corner_uvs: Vec<[f32; 2]> = Vec::new();
        let mut parts = Vec::new();
        let mut face_cursor = 0usize;
        for &(part_name, src, uv_off, uv_scale) in named_parts {
            let v_start = geom.px.len();
            let f_start = face_cursor;
            geom.px.extend_from_slice(&src.geom.px);
            geom.py.extend_from_slice(&src.geom.py);
            geom.pz.extend_from_slice(&src.geom.pz);
            geom.nx.extend_from_slice(&src.geom.nx);
            geom.ny.extend_from_slice(&src.geom.ny);
            geom.nz.extend_from_slice(&src.geom.nz);
            geom.tri_indices.extend(src.geom.tri_indices.iter().map(|&idx| idx + v_start as u32));
            let tc = src.geom.tri_count();
            for t in 0..tc {
                geom.tri_to_face.push((face_cursor + t) as u32);
            }
            if src.has_uv0() {
                for uv in src.extract_triangle_uvs() {
                    corner_uvs.push([uv_off[0] + uv[0] * uv_scale[0], uv_off[1] + uv[1] * uv_scale[1]]);
                }
            }
            face_cursor += tc;
            parts.push(ImportedPart { name: part_name.to_string(), vertices: v_start..geom.px.len(), faces: f_start..face_cursor });
        }
        geom.recompute_normals_full();
        geom.recompute_aabb();
        let mut mesh = Mesh::from_parts(name, geom, None);
        if !corner_uvs.is_empty() {
            if let AttrColumn::Vec2(dst) =
                mesh.attrs.ensure_column(AttrDomain::Corner, semantic::UV0, AttrType::Vec2, corner_uvs.len())
            {
                *dst = corner_uvs;
            }
        }
        mesh.imported_parts = parts;
        ready(mesh)
    }

    #[test]
    fn matching_parts_by_name_stops_adjacent_parts_from_contaminating_normals() {
        // Two closely stacked parts: `floor` at y = 0 with a tilted high-poly slope, and `lid` at y = 0.08
        // tilted the opposite way. Without name matching, `floor_low` hits `lid_high` above it!
        let floor_low = ready(make_grid(2.0, 2.0, 2, 2));
        let lid_low = reshaped(make_grid(2.0, 2.0, 2, 2), |p| [p[0], 0.08, p[2]]);
        let floor_high = reshaped(make_grid(2.2, 2.2, 4, 4), |p| [p[0], p[0] * 0.15, p[2]]);
        let lid_high = reshaped(make_grid(2.2, 2.2, 4, 4), |p| [p[0], 0.08 - p[0] * 0.25, p[2]]);

        let combined_low = combine_with_parts(
            "asset_low",
            &[("floor_low", &floor_low, [0.02, 0.02], [0.44, 0.94]), ("lid_low", &lid_low, [0.54, 0.02], [0.44, 0.94])],
        );
        let combined_high = combine_with_parts(
            "asset_high",
            &[("floor_high", &floor_high, [0.02, 0.02], [0.44, 0.94]), ("lid_high", &lid_high, [0.54, 0.02], [0.44, 0.94])],
        );

        let by_name = bake_matched_udim(
            &combined_low,
            &[&combined_high],
            &[],
            SIZE,
            SIZE,
            1,
            1,
            &MatchedBakeSettings {
                cage_extrusion: 0.25,
                ao_rays: 8,
                seam_dilation_px: 0,
                map_mask: BAKE_MAP_WORLD_NORMAL,
                flip_green: false,
                match_mode: BakeMatchMode::ByName,
                ao_occlusion: BakeAoOcclusion::OnlySameName,
            },
        )
        .remove(&MeshMapKind::WorldNormal)
        .unwrap();

        let all_together = bake_matched_udim(
            &combined_low,
            &[&combined_high],
            &[],
            SIZE,
            SIZE,
            1,
            1,
            &MatchedBakeSettings {
                cage_extrusion: 0.25,
                ao_rays: 8,
                seam_dilation_px: 0,
                map_mask: BAKE_MAP_WORLD_NORMAL,
                flip_green: false,
                match_mode: BakeMatchMode::All,
                ao_occlusion: BakeAoOcclusion::Always,
            },
        )
        .remove(&MeshMapKind::WorldNormal)
        .unwrap();

        // Sample the middle of the floor island (u ~ 0.24, v ~ 0.5) and lid island (u ~ 0.76, v ~ 0.5).
        let floor_px = by_name.data[(SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 4)];
        let lid_px = by_name.data[(SIZE as usize / 2) * SIZE as usize + (SIZE as usize * 3 / 4)];
        let floor_all_px = all_together.data[(SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 4)];
        let nx = |px: [f32; 4]| px[0] * 2.0 - 1.0;

        // floor_high slopes up in +X so its normal leans toward -X (< 0); lid_high leans toward +X (> 0).
        assert!(nx(floor_px) < -0.08, "floor normal should match floor_high (-X), got {:?}", floor_px);
        assert!(nx(lid_px) > 0.12, "lid normal should match lid_high (+X), got {:?}", lid_px);
        assert!(nx(floor_all_px) > 0.12, "without name matching, floor_low hits lid_high above it: {:?}", floor_all_px);
    }

    #[test]
    fn ao_self_occlusion_controls_whether_neighbour_parts_cast_shadows() {
        let floor_low = ready(make_grid(2.0, 2.0, 2, 2));
        let floor_high = ready(make_grid(2.2, 2.2, 4, 4));
        let lid_high = reshaped(make_grid(2.2, 2.2, 4, 4), |p| [p[0], 0.15, p[2]]);

        let bake_ao = |ao_occlusion: BakeAoOcclusion| {
            bake_matched_udim(
                &floor_low,
                &[&floor_high],
                &[&lid_high],
                SIZE,
                SIZE,
                1,
                1,
                &MatchedBakeSettings {
                    cage_extrusion: 0.25,
                    ao_rays: 16,
                    seam_dilation_px: 0,
                    map_mask: BAKE_MAP_AO | BAKE_MAP_TANGENT_NORMAL,
                    flip_green: false,
                    match_mode: BakeMatchMode::ByName,
                    ao_occlusion,
                },
            )
        };

        let always = bake_ao(BakeAoOcclusion::Always);
        let same_only = bake_ao(BakeAoOcclusion::OnlySameName);
        let center = (SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 2);

        // Lid above floor casts strong AO when Always, none when OnlySameName.
        assert!(
            always[&MeshMapKind::AmbientOcclusion].data[center][0] < 0.25,
            "Always AO must be darkened by sibling occluder, got {:?}",
            always[&MeshMapKind::AmbientOcclusion].data[center]
        );
        assert!(
            same_only[&MeshMapKind::AmbientOcclusion].data[center][0] > 0.95,
            "OnlySameName AO must ignore sibling occluder, got {:?}",
            same_only[&MeshMapKind::AmbientOcclusion].data[center]
        );
        // Tangent normal must NEVER be contaminated by the sibling occluder in either mode.
        assert!(
            difference(&always[&MeshMapKind::TangentNormal].data, &same_only[&MeshMapKind::TangentNormal].data) < 1e-4,
            "Sibling AO occluder must never alter tangent normals"
        );
    }

    #[test]
    fn multiple_high_poly_pieces_for_one_low_mesh_merge_and_bake_cleanly() {
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        let left_high = reshaped(make_grid(1.1, 2.2, 4, 4), |p| [p[0] - 0.5, 0.1, p[2]]);
        let right_high = reshaped(make_grid(1.1, 2.2, 4, 4), |p| [p[0] + 0.5, -0.05, p[2]]);
        let maps = bake_matched_udim(
            &low,
            &[&left_high, &right_high],
            &[],
            SIZE,
            SIZE,
            1,
            1,
            &MatchedBakeSettings {
                cage_extrusion: 0.2,
                ao_rays: 8,
                seam_dilation_px: 0,
                map_mask: BAKE_MAP_HEIGHT,
                flip_green: false,
                match_mode: BakeMatchMode::ByName,
                ao_occlusion: BakeAoOcclusion::Always,
            },
        );
        let height = &maps[&MeshMapKind::Height].data;
        let left_px = height[(SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 4)][0];
        let right_px = height[(SIZE as usize / 2) * SIZE as usize + (SIZE as usize * 3 / 4)][0];
        assert!(left_px > 0.85, "left half should hit +0.1 piece, got {left_px}");
        assert!(right_px < 0.35, "right half should hit -0.05 piece, got {right_px}");
    }

    #[test]
    fn parses_cage_suffix_without_mangling_plain_words() {
        assert_eq!(parse_part_name("armor_cage"), ("armor".into(), NameRole::Cage));
        assert_eq!(parse_part_name("ArmorCage"), ("armor".into(), NameRole::Cage));
        assert_eq!(parse_part_name("helmet-cage.001"), ("helmet".into(), NameRole::Cage));
        assert_eq!(parse_part_name("birdcage"), ("birdcage".into(), NameRole::Plain));
        assert_eq!(parse_part_name("cage"), ("cage".into(), NameRole::Plain));
        assert!(cage_matches("armor_low", "armor_cage"));
        assert!(cage_matches("armor", "armor_cage"));
        assert!(!cage_matches("armor_high", "armor_cage"));
        assert!(!cage_matches("armor_cage", "armor_cage"));
        assert!(!parts_match("armor_low", "armor_cage", true));
        assert!(!parts_match("armor_cage", "armor_high", true));
    }

    #[test]
    fn custom_cage_mesh_controls_ray_skew_direction_and_reach() {
        // Flat low-poly floor at y = 0.
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        // High-poly is flat for x <= 0.10, forms a ridge peaking at x = 0.22 (y = 0.14) and sloping
        // down to y = 0 at x = 0.50 (+X normal ~ +0.45), plus an unwanted distractor roof at y = 0.45 (-X normal).
        let bump = reshaped(make_grid(2.4, 2.4, 48, 48), |p| {
            let bump_y = if p[0] <= 0.10 || p[0] >= 0.50 {
                0.0
            } else if p[0] <= 0.22 {
                (p[0] - 0.10) / 0.12 * 0.14
            } else {
                (0.14 - (p[0] - 0.22) * 0.5).max(0.0)
            };
            [p[0], bump_y, p[2]]
        });
        let distractor = reshaped(make_grid(2.4, 2.4, 4, 4), |p| [p[0], 0.45 + p[0] * 0.3, p[2]]);
        let high = match_names::merge_high_meshes("high", &[&bump, &distractor]);

        // Straight custom cage sits at y = 0.20 (below the 0.45 distractor).
        // Skewed custom cage shifts vertices by +0.50 in X at y = 0.20 so the center ray
        // (0.50, 0.20, 0) -> (0, 0, 0) crosses the ridge's +X slope at (0.278, 0.111, 0).
        let straight_cage = reshaped(make_grid(2.0, 2.0, 2, 2), |p| [p[0], 0.20, p[2]]);
        let skewed_cage = reshaped(make_grid(2.0, 2.0, 2, 2), |p| [p[0] + 0.50, 0.20, p[2]]);

        let bake_normal = |cage: &Mesh| {
            bake_matched_with_cage_udim(
                &low,
                &[&high],
                &[],
                Some(cage),
                SIZE,
                SIZE,
                1,
                1,
                &MatchedBakeSettings {
                    cage_extrusion: 0.6,
                    ao_rays: 8,
                    seam_dilation_px: 0,
                    map_mask: BAKE_MAP_WORLD_NORMAL,
                    flip_green: false,
                    match_mode: BakeMatchMode::All,
                    ao_occlusion: BakeAoOcclusion::Always,
                },
            )
            .remove(&MeshMapKind::WorldNormal)
            .unwrap()
        };

        let center = (SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 2);
        let nx = |px: [f32; 4]| px[0] * 2.0 - 1.0;

        let straight_px = bake_normal(&straight_cage).data[center];
        let skewed_px = bake_normal(&skewed_cage).data[center];

        // Straight cage at y=0.20 ignores the y=0.45 distractor (-X normal) and hits flat y=0.
        assert!(nx(straight_px).abs() < 0.05, "straight custom cage must stop below distractor, got {:?}", straight_px);
        // Skewed cage aims rays onto the shifted ridge's +X slope at (0.278, 0.111, 0), giving strong +X normal.
        assert!(nx(skewed_px) > 0.30, "skewed custom cage must aim rays onto the shifted ridge (+X normal), got {:?}", skewed_px);
    }

    #[test]
    fn arbitrary_topology_cage_mesh_bounds_ray_reach() {
        let low = ready(make_grid(2.0, 2.0, 2, 2));
        let floor_high = reshaped(make_grid(2.2, 2.2, 4, 4), |p| [p[0], 0.05 + p[0] * 0.25, p[2]]);
        let roof_distractor = reshaped(make_grid(2.2, 2.2, 4, 4), |p| [p[0], 0.45 - p[0] * 0.35, p[2]]);
        let high = match_names::merge_high_meshes("high", &[&floor_high, &roof_distractor]);

        // Different topology (5x5 vs 2x2) custom cage sitting at y = 0.20 between floor and roof.
        let other_topo_cage = reshaped(make_grid(2.4, 2.4, 5, 5), |p| [p[0], 0.20, p[2]]);

        let map = bake_matched_with_cage_udim(
            &low,
            &[&high],
            &[],
            Some(&other_topo_cage),
            SIZE,
            SIZE,
            1,
            1,
            &MatchedBakeSettings {
                cage_extrusion: 0.6,
                ao_rays: 8,
                seam_dilation_px: 0,
                map_mask: BAKE_MAP_WORLD_NORMAL,
                flip_green: false,
                match_mode: BakeMatchMode::All,
                ao_occlusion: BakeAoOcclusion::Always,
            },
        )
        .remove(&MeshMapKind::WorldNormal)
        .unwrap();

        let center = (SIZE as usize / 2) * SIZE as usize + (SIZE as usize / 2);
        let nx = map.data[center][0] * 2.0 - 1.0;
        assert!(nx < -0.15, "arbitrary-topology cage at y=0.20 must hit floor_high (-X) not roof (+X), got {:?}", map.data[center]);
    }
}
