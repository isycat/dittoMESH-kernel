//! Photoshop & Substance Painter Multi-Channel Layered PBR Engine + AVX2 Mesh Map Baker (`material_layers.rs`).
//!
//! Covers full layered non-destructive PBR texturing:
//! - **AVX2 BVH8 Mesh Map Baker (`bake_mesh_maps`)**: Ambient Occlusion, Curvature, World Normal,
//!   Tangent Normal (including High-Poly -> Low-Poly raycast cage baking), Position, Thickness,
//!   Bent Normal, and Face-Set/Island ID Map, all with frontier morphological seam dilation!
//! - **Multi-Channel PBR Layer Stack (`MaterialLayerStack`)**:
//!   - `Fill` (UV or seamless 3D Triplanar), `Paint` (multi-channel 3D-to-2D & 2D brushes),
//!     `ProceduralGraph` (live embedded Substance Designer `MaterialGraph`), `Adjustment`, and nested `Group` folders.
//!   - Selective `PbrChannelMask` per layer (`BaseColor`, `Metallic`, `Roughness`, `Height`, `Normal`, `Ao`, `Emissive`).
//!   - 24 Photoshop / Substance blend modes + **Reoriented Normal Mapping (RNM)** height-to-normal combine.
//!   - Full **Mask Stack** per layer: paintable 3D mask bitmap + Smart Mask Generators (`Curvature`, `AO`,
//!     `WorldNormal`, `Position`, `TriplanarNoise`, `IdColorSelect`), **Anchor Points**, and mask filters (`SlopeBlur`,
//!     `Levels`, `HistogramScan`, `Blur`, `Invert`).
//!   - **Incremental Dirty-Rect Compositing**: painting on a 20-layer PBR stack re-composites ONLY the dirty pixels!

#[path = "paint_archive.rs"]
mod paint_archive;

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::geometry::GeometryStore;
use crate::material_graph::{
    ColorDepth, ColorSpace, LayerBlendMode, MaterialGraph, MeshMapKind, PbrTextureSet,
    SlopeBlurMode, Tex2D, blend_layer_rgba_ex, blend_normal_rnm, eval_gaussian_blur,
    eval_gradient_map, eval_height_to_normal_and_blend_rnm_rects_masked, eval_histogram_scan, eval_hsl,
    eval_invert, eval_levels, eval_perlin, eval_sharpen, eval_slope_blur, fbm_3d,
};
use crate::paint_tile_engine::{
    BelowLayerCache, BelowTilePx, DIRTY_TILE_SHIFT, DirtyTileGrid, PACK_CH_ALL, PACK_CH_AORM,
    PACK_CH_BASE, PACK_CH_EMISSIVE, PACK_CH_NORMAL, RibbonScratch, UndoPixelEntry,
    bin_ribbon_triangles_by_uv_tile, pack_channels_for_pbr_mask,
};
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::sculpt::{FalloffCurve, SymmetryFlags};
use crate::sculpt_b5_ext::BrushTextureStamp;

// ============================================================================
// 1. High-Speed AVX2 BVH8 Mesh Map Baker (AO, Curvature, Normal, Position, Thickness, BentNormal, ID)
// ============================================================================

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Detects the active UDIM grid `(tile_cols, tile_rows)` occupied by `mesh`'s UV0 triangles.
/// Returns `(1, 1)` for standard single-tile meshes, or `(cols, rows)` up to `(10, 4)` for multi-tile UDIM assets.
pub fn detect_mesh_udim_grid(mesh: &Mesh) -> (u32, u32) {
    let tc = mesh.geom.tri_count();
    if tc == 0 {
        return (1, 1);
    }
    let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let mut max_u = 0i32;
    let mut max_v = 0i32;
    for t in 0..tc {
        let tb = t * 3;
        let uvs = if let Some(cu) = corner_uvs {
            [cu[tb], cu[tb + 1], cu[tb + 2]]
        } else if let Some(vu) = vert_uvs {
            let (a, b, c) = (
                mesh.geom.tri_indices[tb] as usize,
                mesh.geom.tri_indices[tb + 1] as usize,
                mesh.geom.tri_indices[tb + 2] as usize,
            );
            if a >= vu.len() || b >= vu.len() || c >= vu.len() {
                continue;
            }
            [vu[a], vu[b], vu[c]]
        } else {
            continue;
        };
        let mu = (uvs[0][0] + uvs[1][0] + uvs[2][0]) * (1.0 / 3.0);
        let mv = (uvs[0][1] + uvs[1][1] + uvs[2][1]) * (1.0 / 3.0);
        if mu.is_finite() && mv.is_finite() {
            max_u = max_u.max((mu.floor() as i32).clamp(0, 9));
            max_v = max_v.max((mv.floor() as i32).clamp(0, 3));
        }
    }
    ((max_u + 1) as u32, (max_v + 1) as u32)
}

/// Maps a triangle's 3 UV coordinates into pixel coordinates inside a `(tile_cols × tile_rows)` UDIM atlas.
/// Single-tile stacks (`1 × 1`) keep standard wrapping; multi-tile UDIM stacks isolate each tile cleanly.
#[inline]
pub fn tri_uvs_to_atlas_px(uvs: [[f32; 2]; 3], w: u32, h: u32, tile_cols: u32, tile_rows: u32) -> [[f32; 2]; 3] {
    let cols = tile_cols.max(1);
    let rows = tile_rows.max(1);
    if cols == 1 && rows == 1 {
        let wf = w as f32;
        let hf = h as f32;
        let in_unit_u = uvs.iter().all(|uv| uv[0] >= 0.0 && uv[0] <= 1.0);
        let in_unit_v = uvs.iter().all(|uv| uv[1] >= 0.0 && uv[1] <= 1.0);
        let su = if in_unit_u {
            0.0
        } else {
            let mu = (uvs[0][0] + uvs[1][0] + uvs[2][0]) * (1.0 / 3.0);
            if mu.is_finite() { mu.floor() } else { 0.0 }
        };
        let sv = if in_unit_v {
            0.0
        } else {
            let mv = (uvs[0][1] + uvs[1][1] + uvs[2][1]) * (1.0 / 3.0);
            if mv.is_finite() { mv.floor() } else { 0.0 }
        };
        return [
            [(uvs[0][0] - su).clamp(0.0, 1.0) * wf, (uvs[0][1] - sv).clamp(0.0, 1.0) * hf],
            [(uvs[1][0] - su).clamp(0.0, 1.0) * wf, (uvs[1][1] - sv).clamp(0.0, 1.0) * hf],
            [(uvs[2][0] - su).clamp(0.0, 1.0) * wf, (uvs[2][1] - sv).clamp(0.0, 1.0) * hf],
        ];
    }
    let tile_w = (w / cols).max(1) as f32;
    let tile_h = (h / rows).max(1) as f32;
    let mu = (uvs[0][0] + uvs[1][0] + uvs[2][0]) * (1.0 / 3.0);
    let mv = (uvs[0][1] + uvs[1][1] + uvs[2][1]) * (1.0 / 3.0);
    let tu = (mu.floor() as i32).clamp(0, cols as i32 - 1) as f32;
    let tv = (mv.floor() as i32).clamp(0, rows as i32 - 1) as f32;
    let map_pt = |uv: [f32; 2]| -> [f32; 2] {
        let lu = (uv[0] - tu).clamp(0.0, 1.0);
        let lv = (uv[1] - tv).clamp(0.0, 1.0);
        [(tu + lu) * tile_w, (tv + lv) * tile_h]
    };
    [map_pt(uvs[0]), map_pt(uvs[1]), map_pt(uvs[2])]
}

#[inline]
fn uv_to_atlas_px(uv: [f32; 2], w: u32, h: u32, tile_cols: u32, tile_rows: u32) -> (usize, usize) {
    let cols = tile_cols.max(1);
    let rows = tile_rows.max(1);
    if cols == 1 && rows == 1 {
        let lu = if uv[0] >= 0.0 && uv[0] <= 1.0 { uv[0] } else { uv[0].rem_euclid(1.0) };
        let lv = if uv[1] >= 0.0 && uv[1] <= 1.0 { uv[1] } else { uv[1].rem_euclid(1.0) };
        let px = ((lu * w as f32) as usize).min(w as usize - 1);
        let py = ((lv * h as f32) as usize).min(h as usize - 1);
        return (px, py);
    }
    let tile_w = (w / cols).max(1) as f32;
    let tile_h = (h / rows).max(1) as f32;
    let tu = (uv[0].floor() as i32).clamp(0, cols as i32 - 1) as f32;
    let tv = (uv[1].floor() as i32).clamp(0, rows as i32 - 1) as f32;
    let lu = (uv[0] - tu).clamp(0.0, 0.999_99);
    let lv = (uv[1] - tv).clamp(0.0, 0.999_99);
    let px = (((tu + lu) * tile_w) as usize).min(w as usize - 1);
    let py = (((tv + lv) * tile_h) as usize).min(h as usize - 1);
    (px, py)
}

#[inline(always)]
fn accum_channel_alpha(cur_a: f32, wt: f32) -> (f32, f32) {
    let new_a = (cur_a + wt * (1.0 - cur_a)).clamp(0.0, 1.0);
    let bw = if new_a > 1e-6 { (wt / new_a).clamp(0.0, 1.0) } else { wt };
    (new_a, bw)
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Seamless texture sampling with configurable Hermite tile-edge crossfade (`edge_blend` in `0..0.45`).
/// Eliminates visible rectangular tile grid seams even on non-tileable textures.
#[inline]
fn sample_tex2d_seamless(tex: &Tex2D, u: f32, v: f32, edge_blend: f32) -> [f32; 4] {
    if edge_blend <= 1e-4 {
        return tex.sample_wrap(u, v);
    }
    let b = edge_blend.clamp(0.0, 0.45);
    let fu = u.rem_euclid(1.0);
    let fv = v.rem_euclid(1.0);
    let du = fu.min(1.0 - fu);
    let dv = fv.min(1.0 - fv);
    let wu = if du < b { 0.5 * (1.0 - smoothstep01(du / b)) } else { 0.0 };
    let wv = if dv < b { 0.5 * (1.0 - smoothstep01(dv / b)) } else { 0.0 };
    let c00 = tex.sample_wrap(fu, fv);
    if wu <= 1e-5 && wv <= 1e-5 {
        return c00;
    }
    let c10 = if wu > 1e-5 { tex.sample_wrap(fu + 0.5, fv) } else { c00 };
    let c01 = if wv > 1e-5 { tex.sample_wrap(fu, fv + 0.5) } else { c00 };
    let c11 = if wu > 1e-5 && wv > 1e-5 { tex.sample_wrap(fu + 0.5, fv + 0.5) } else { c00 };
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        let a = c00[k] * (1.0 - wu) + c10[k] * wu;
        let c = c01[k] * (1.0 - wu) + c11[k] * wu;
        out[k] = a * (1.0 - wv) + c * wv;
    }
    out
}

/// Fast frontier morphological dilation on a `Tex2D` given a binary UV coverage buffer `cov` (`1` = covered).
pub fn dilate_tex2d(tex: &mut Tex2D, coverage: &[u8], margin_px: u32) {
    dilate_tex2d_batch(&mut [tex], coverage, margin_px);
}

/// Shared-frontier morphological dilation across multiple `Tex2D` maps sharing one UV `coverage` buffer!
/// Computes the seam BFS frontier ONCE and dilates all textures in lockstep (up to 7x less BFS overhead in `bake_mesh_maps`!).
pub fn dilate_tex2d_batch(texs: &mut [&mut Tex2D], coverage: &[u8], margin_px: u32) {
    if margin_px == 0 || texs.is_empty() || coverage.len() != texs[0].data.len() {
        return;
    }
    let tw = texs[0].width as usize;
    let th = texs[0].height as usize;
    let nt = texs.len();
    let mut cov = coverage.to_vec();

    // Parallel initial seam-frontier discovery (computed ONCE for all maps!)
    let mut row_frontiers: Vec<Vec<u32>> = vec![Vec::new(); th];
    let rf_p = row_frontiers.as_mut_ptr() as usize;
    let cov_ref = cov.as_slice();
    parallel_for(th, 32, |y0, y1| unsafe {
        let rf = rf_p as *mut Vec<u32>;
        for y in y0..y1 {
            let mut local = Vec::new();
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(th - 1);
            let row = y * tw;
            for x in 0..tw {
                if cov_ref[row + x] != 0 { continue; }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(tw - 1);
                'outer: for ny in y_lo..=y_hi {
                    let nrow = ny * tw;
                    for nx in x_lo..=x_hi {
                        if cov_ref[nrow + nx] != 0 {
                            local.push((row + x) as u32);
                            break 'outer;
                        }
                    }
                }
            }
            if !local.is_empty() {
                *rf.add(y) = local;
            }
        }
    });

    let mut frontier: Vec<u32> = Vec::with_capacity(row_frontiers.iter().map(|v| v.len()).sum());
    for mut rf in row_frontiers {
        frontier.append(&mut rf);
    }
    for &idx in &frontier {
        cov[idx as usize] = 2;
    }

    let mut out_colors: Vec<[f32; 4]> = Vec::new();
    let mut next_frontier = Vec::new();
    let tex_ptrs: Vec<usize> = texs.iter_mut().map(|t| t.data.as_mut_ptr() as usize).collect();

    for _ in 0..margin_px {
        if frontier.is_empty() { break; }
        let flen = frontier.len();
        out_colors.resize(flen * nt, [0.0f32; 4]);
        let oc_p = out_colors.as_mut_ptr() as usize;
        let f_ref = &frontier;
        let cov_r = &cov;
        let tp_ref = &tex_ptrs;
        parallel_for(flen, 512, |s, e| unsafe {
            let oc = oc_p as *mut [f32; 4];
            for i in s..e {
                let idx = f_ref[i] as usize;
                let y = idx / tw;
                let x = idx % tw;
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(th - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(tw - 1);
                let mut nbrs = [0usize; 9];
                let mut cnt = 0usize;
                for ny in y_lo..=y_hi {
                    let nrow = ny * tw;
                    for nx in x_lo..=x_hi {
                        if cov_r[nrow + nx] == 1 {
                            nbrs[cnt] = nrow + nx;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    for (t_idx, &tp) in tp_ref.iter().enumerate() {
                        let px_ptr = tp as *const [f32; 4];
                        let (mut sr, mut sg, mut sb, mut sa) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for &ni in &nbrs[..cnt] {
                            let c = *px_ptr.add(ni);
                            sr += c[0]; sg += c[1]; sb += c[2]; sa += c[3];
                        }
                        *oc.add(i * nt + t_idx) = [sr * inv, sg * inv, sb * inv, sa * inv];
                    }
                }
            }
        });
        next_frontier.clear();
        for (i, &idx_u32) in frontier.iter().enumerate() {
            let idx = idx_u32 as usize;
            let base = i * nt;
            for t_idx in 0..nt {
                texs[t_idx].data[idx] = out_colors[base + t_idx];
            }
            cov[idx] = 1;
        }
        for &idx_u32 in &frontier {
            let idx = idx_u32 as usize;
            let y = idx / tw;
            let x = idx % tw;
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(th - 1);
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(tw - 1);
            for ny in y_lo..=y_hi {
                let nrow = ny * tw;
                for nx in x_lo..=x_hi {
                    let ni = nrow + nx;
                    if cov[ni] == 0 {
                        cov[ni] = 2;
                        next_frontier.push(ni as u32);
                    }
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }
}

/// Deterministic Fibonacci hemisphere directions for raytraced AO & Thickness baking.
fn build_hemisphere_dirs(count: u32) -> Vec<[f32; 3]> {
    let n = count.clamp(4, 64) as usize;
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    (0..n)
        .map(|i| {
            let u = (i as f32 + 0.5) / n as f32;
            let r = (1.0 - u).sqrt();
            let z = u.sqrt().max(0.08); // cosine-weighted bias away from grazing self-hit
            let phi = golden * i as f32;
            normalize3([r * phi.cos(), r * phi.sin(), z])
        })
        .collect()
}

pub const BAKE_MAP_TANGENT_NORMAL: u32 = 1 << 0;
pub const BAKE_MAP_AO: u32 = 1 << 1;
pub const BAKE_MAP_CURVATURE: u32 = 1 << 2;
pub const BAKE_MAP_WORLD_NORMAL: u32 = 1 << 3;
pub const BAKE_MAP_BENT_NORMAL: u32 = 1 << 4;
pub const BAKE_MAP_THICKNESS: u32 = 1 << 5;
pub const BAKE_MAP_POSITION: u32 = 1 << 6;
pub const BAKE_MAP_ID: u32 = 1 << 7;
pub const BAKE_MAP_ALL: u32 = 0xFF;

/// Bakes the full Substance Painter / Designer Mesh Map Suite in parallel using `dittomesh`'s AVX2 BVH8 raycaster!
/// Produces: `AmbientOcclusion`, `Curvature`, `WorldNormal`, `Position`, `Thickness`, `BentNormal`, `IdMap`.
pub fn bake_mesh_maps(
    mesh: &mut Mesh,
    width: u32,
    height: u32,
    ao_rays: u32,
    seam_dilation_px: u32,
) -> HashMap<MeshMapKind, Tex2D> {
    bake_mesh_maps_udim(mesh, width, height, 1, 1, ao_rays, seam_dilation_px)
}

/// Multi-Tile UDIM Mesh Map Baker: bakes all 7 mesh maps across a `(udim_cols × udim_rows)` UDIM atlas!
pub fn bake_mesh_maps_udim(
    mesh: &mut Mesh,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    ao_rays: u32,
    seam_dilation_px: u32,
) -> HashMap<MeshMapKind, Tex2D> {
    mesh.geom.ensure_adjacency();
    mesh.geom.recompute_aabb();
    mesh.ensure_ray_bvh();
    bake_mesh_maps_udim_with_target(mesh, None, width, height, udim_cols, udim_rows, ao_rays, seam_dilation_px)
}

/// High-Poly -> Low-Poly **Complete Mesh Map Suite Baker** (Tangent Normal + AO + Curvature +
/// World Normal + Bent Normal + Thickness + Position + Material ID) across 16 cores.
///
/// When `high_target` is `Some((high_geom, high_bvh))`, Tangent Normal cage rays and AO/BentNormal/
/// Thickness rays cast directly against the high-poly mesh so sculpted detail drives live viewport
/// normals and Smart Masks. `map_mask` selects which `BAKE_MAP_*` outputs to include.
#[allow(clippy::too_many_arguments)]
pub fn bake_from_highpoly_udim(
    low_mesh: &Mesh,
    high_target: Option<(&GeometryStore, &RayBvh)>,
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
    let mut maps = if (map_mask & !BAKE_MAP_TANGENT_NORMAL) != 0 {
        let mut baked = bake_mesh_maps_udim_with_target(
            low_mesh,
            high_target,
            width,
            height,
            udim_cols,
            udim_rows,
            ao_rays,
            seam_dilation_px,
        );
        let retain = |k: MeshMapKind| match k {
            MeshMapKind::AmbientOcclusion => (map_mask & BAKE_MAP_AO) != 0,
            MeshMapKind::Curvature => (map_mask & BAKE_MAP_CURVATURE) != 0,
            MeshMapKind::WorldNormal => (map_mask & BAKE_MAP_WORLD_NORMAL) != 0,
            MeshMapKind::BentNormal => (map_mask & BAKE_MAP_BENT_NORMAL) != 0,
            MeshMapKind::Thickness => (map_mask & BAKE_MAP_THICKNESS) != 0,
            MeshMapKind::Position => (map_mask & BAKE_MAP_POSITION) != 0,
            MeshMapKind::IdMap => (map_mask & BAKE_MAP_ID) != 0,
            _ => true,
        };
        baked.retain(|&k, _| retain(k));
        baked
    } else {
        HashMap::new()
    };

    if (map_mask & BAKE_MAP_TANGENT_NORMAL) != 0 {
        let tn = if let Some((high_geom, high_bvh)) = high_target {
            bake_tangent_normal_from_highpoly_udim(
                low_mesh,
                high_geom,
                high_bvh,
                width,
                height,
                udim_cols,
                udim_rows,
                cage_extrusion,
                seam_dilation_px,
                flip_green,
            )
        } else {
            Tex2D::new(width.max(1), height.max(1), [0.5, 0.5, 1.0, 1.0])
        };
        maps.insert(MeshMapKind::TangentNormal, tn);
    }
    maps
}

#[allow(clippy::too_many_arguments)]
fn bake_mesh_maps_udim_with_target(
    mesh: &Mesh,
    ray_target: Option<(&GeometryStore, &RayBvh)>,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    ao_rays: u32,
    seam_dilation_px: u32,
) -> HashMap<MeshMapKind, Tex2D> {

    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    let w = width.max(1);
    let h = height.max(1);
    let n_px = (w as usize) * (h as usize);

    // 1. Compute per-vertex geometric mean curvature (`0.5 = flat`, `>0.5 = convex ridge`, `<0.5 = concave crease`).
    let mut v_curv = vec![0.5f32; vc];
    let adj = &mesh.geom.adjacency;
    let g = &mesh.geom;
    let vc_p = v_curv.as_mut_ptr() as usize;
    let diag = {
        let e = g.aabb.extent();
        (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt().max(1e-4)
    };
    parallel_for(vc, 2048, |s, e| unsafe {
        let dst = vc_p as *mut f32;
        for v in s..e {
            let nbrs = adj.neighbors_of(v as u32);
            if nbrs.is_empty() {
                *dst.add(v) = 0.5;
                continue;
            }
            let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
            let mut avg_len = 0.0f32;
            let (px, py, pz) = (g.px[v], g.py[v], g.pz[v]);
            for &nb in nbrs {
                let nu = nb as usize;
                let dx = g.px[nu] - px;
                let dy = g.py[nu] - py;
                let dz = g.pz[nu] - pz;
                ax += dx;
                ay += dy;
                az += dz;
                avg_len += (dx * dx + dy * dy + dz * dz).sqrt();
            }
            let inv_n = 1.0 / nbrs.len() as f32;
            ax *= inv_n;
            ay *= inv_n;
            az *= inv_n;
            avg_len = (avg_len * inv_n).max(1e-5);
            // Positive when vertex protrudes outward relative to neighbor centroid (convex edge)!
            let lap_dot = -(ax * g.nx[v] + ay * g.ny[v] + az * g.nz[v]) / avg_len;
            *dst.add(v) = (0.5 + lap_dot * 1.8).clamp(0.0, 1.0);
        }
    });

    // 2. Rasterize UV triangles into G-Buffer texels (world pos, smooth world normal, curvature, ID color) in 16-core row bands!
    let mut g_pos = vec![[0.0f32; 3]; n_px];
    let mut g_nrm = vec![[0.0f32, 1.0, 0.0]; n_px];
    let mut g_crv = vec![0.5f32; n_px];
    let mut g_id = vec![[0.5f32, 0.5, 0.5, 1.0]; n_px];
    let mut cov = vec![0u8; n_px];

    let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let face_sets = match mesh.attrs.get(AttrDomain::Face, semantic::FACE_SET) {
        Some(AttrColumn::I32(v)) => Some(v.as_slice()),
        _ => None,
    };

    struct BakeTri {
        pa: [f32; 3], pb: [f32; 3], pc: [f32; 3],
        na: [f32; 3], nb: [f32; 3], nc: [f32; 3],
        ca: f32, cb: f32, cc: f32,
        id_col: [f32; 4],
        p0: [f32; 2], p1: [f32; 2], p2: [f32; 2],
        inv_d: f32,
        x0: u32, x1: u32, y0: u32, y1: u32,
    }
    let _ = (w, h);
    let mut btris = Vec::with_capacity(tc);
    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
        let uvs = if let Some(cu) = corner_uvs {
            [cu[tb], cu[tb + 1], cu[tb + 2]]
        } else if let Some(vu) = vert_uvs {
            if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
            [vu[a], vu[b], vu[c]]
        } else {
            continue;
        };
        let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-8 { continue; }
        let fid = g.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
        let fs_id = face_sets.and_then(|fs| fs.get(fid).copied()).unwrap_or(0) as u32;
        let id_col = id_to_color(fs_id);
        btris.push(BakeTri {
            pa: [g.px[a], g.py[a], g.pz[a]],
            pb: [g.px[b], g.py[b], g.pz[b]],
            pc: [g.px[c], g.py[c], g.pz[c]],
            na: [g.nx[a], g.ny[a], g.nz[a]],
            nb: [g.nx[b], g.ny[b], g.nz[b]],
            nc: [g.nx[c], g.ny[c], g.nz[c]],
            ca: v_curv[a], cb: v_curv[b], cc: v_curv[c],
            id_col,
            p0, p1, p2,
            inv_d: 1.0 / denom,
            x0: (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32,
            x1: (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32,
            y0: (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32,
            y1: (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32,
        });
    }

    let band_h = 16usize;
    let n_bands = (h as usize + band_h - 1) / band_h;
    let gp_p = g_pos.as_mut_ptr() as usize;
    let gn_p = g_nrm.as_mut_ptr() as usize;
    let gc_p = g_crv.as_mut_ptr() as usize;
    let gi_p = g_id.as_mut_ptr() as usize;
    let cv_p = cov.as_mut_ptr() as usize;
    let wu = w as usize;

    parallel_for(n_bands, 1, |b0, b1| unsafe {
        let dpos = gp_p as *mut [f32; 3];
        let dnrm = gn_p as *mut [f32; 3];
        let dcrv = gc_p as *mut f32;
        let did = gi_p as *mut [f32; 4];
        let dcov = cv_p as *mut u8;
        for bi in b0..b1 {
            let r_lo = (bi * band_h) as u32;
            let r_hi = (r_lo + band_h as u32 - 1).min(h - 1);
            for bt in &btris {
                if bt.y1 < r_lo || bt.y0 > r_hi { continue; }
                let yb = bt.y0.max(r_lo);
                let ye = bt.y1.min(r_hi);
                let dl0_dx = (bt.p1[1] - bt.p2[1]) * bt.inv_d;
                let dl1_dx = (bt.p2[1] - bt.p0[1]) * bt.inv_d;
                let dl0_dy = (bt.p2[0] - bt.p1[0]) * bt.inv_d;
                let dl1_dy = (bt.p0[0] - bt.p2[0]) * bt.inv_d;
                let fx0 = bt.x0 as f32 + 0.5;
                for py in yb..=ye {
                    let fy = py as f32 + 0.5;
                    let mut l0 = (bt.p1[1] - bt.p2[1]) * (fx0 - bt.p2[0]) * bt.inv_d + dl0_dy * (fy - bt.p2[1]);
                    let mut l1 = (bt.p2[1] - bt.p0[1]) * (fx0 - bt.p2[0]) * bt.inv_d + dl1_dy * (fy - bt.p2[1]);
                    let row = py as usize * wu;
                    for px in bt.x0..=bt.x1 {
                        let l2 = 1.0 - l0 - l1;
                        if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                            let idx = row + px as usize;
                            *dpos.add(idx) = [
                                bt.pa[0] * l0 + bt.pb[0] * l1 + bt.pc[0] * l2,
                                bt.pa[1] * l0 + bt.pb[1] * l1 + bt.pc[1] * l2,
                                bt.pa[2] * l0 + bt.pb[2] * l1 + bt.pc[2] * l2,
                            ];
                            *dnrm.add(idx) = normalize3([
                                bt.na[0] * l0 + bt.nb[0] * l1 + bt.nc[0] * l2,
                                bt.na[1] * l0 + bt.nb[1] * l1 + bt.nc[1] * l2,
                                bt.na[2] * l0 + bt.nb[2] * l1 + bt.nc[2] * l2,
                            ]);
                            *dcrv.add(idx) = (bt.ca * l0 + bt.cb * l1 + bt.cc * l2).clamp(0.0, 1.0);
                            *did.add(idx) = bt.id_col;
                            *dcov.add(idx) = 1;
                        }
                        l0 += dl0_dx;
                        l1 += dl1_dx;
                    }
                }
            }
        }
    });

    // 3. Parallel AVX2 BVH8 Raytracing on covered UV texels for AO, Bent Normal, Thickness, WorldNormal, Position, Curvature, ID!
    let mut map_ao = Tex2D::new_gray(w, h, 1.0);
    let mut map_curv = Tex2D::new_gray(w, h, 0.5);
    let mut map_wnrm = Tex2D::new(w, h, [0.5, 0.5, 1.0, 1.0]);
    let mut map_pos = Tex2D::new(w, h, [0.5, 0.5, 0.5, 0.0]);
    let mut map_thick = Tex2D::new_gray(w, h, 1.0);
    let mut map_bent = Tex2D::new(w, h, [0.5, 0.5, 1.0, 1.0]);
    let mut map_id = Tex2D::new(w, h, [0.0, 0.0, 0.0, 1.0]);

    let hemi = build_hemisphere_dirs(ao_rays);
    let thick_dirs = build_hemisphere_dirs((ao_rays / 2).max(4));
    let ao_dist = diag * 0.35;
    let eps = diag * 0.0015;
    let bb_min = g.aabb.min;
    let bb_ext = g.aabb.extent();
    let inv_ext = [1.0 / bb_ext[0].max(1e-5), 1.0 / bb_ext[1].max(1e-5), 1.0 / bb_ext[2].max(1e-5)];

    let ao_p = map_ao.data.as_mut_ptr() as usize;
    let crv_p = map_curv.data.as_mut_ptr() as usize;
    let wn_p = map_wnrm.data.as_mut_ptr() as usize;
    let pos_p = map_pos.data.as_mut_ptr() as usize;
    let thk_p = map_thick.data.as_mut_ptr() as usize;
    let bnt_p = map_bent.data.as_mut_ptr() as usize;
    let id_p = map_id.data.as_mut_ptr() as usize;
    let (ray_geom, bvh) = ray_target.unwrap_or((&mesh.geom, &mesh.ray_bvh));

    parallel_for(h as usize, 8, |y0, y1| unsafe {
        let dao = ao_p as *mut [f32; 4];
        let dcrv = crv_p as *mut [f32; 4];
        let dwn = wn_p as *mut [f32; 4];
        let dpos = pos_p as *mut [f32; 4];
        let dthk = thk_p as *mut [f32; 4];
        let dbnt = bnt_p as *mut [f32; 4];
        let did = id_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * wu;
            for x in 0..wu {
                let idx = row + x;
                if cov[idx] == 0 { continue; }
                let p = g_pos[idx];
                let n = g_nrm[idx];
                let c = g_crv[idx];
                *dcrv.add(idx) = [c, c, c, 1.0];
                *dwn.add(idx) = [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5, 1.0];
                *dpos.add(idx) = [
                    ((p[0] - bb_min[0]) * inv_ext[0]).clamp(0.0, 1.0),
                    ((p[1] - bb_min[1]) * inv_ext[1]).clamp(0.0, 1.0),
                    ((p[2] - bb_min[2]) * inv_ext[2]).clamp(0.0, 1.0),
                    1.0,
                ];
                *did.add(idx) = g_id[idx];

                let ref_v = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                let tu = normalize3(cross3(ref_v, n));
                let tv = cross3(n, tu);

                // Raytraced Ambient Occlusion + Bent Normal via AVX2 BVH8!
                let orig = [p[0] + n[0] * eps, p[1] + n[1] * eps, p[2] + n[2] * eps];
                let mut occ = 0.0f32;
                let mut bx = 0.0f32;
                let mut by = 0.0f32;
                let mut bz = 0.0f32;
                for d in &hemi {
                    let rdir = normalize3([
                        tu[0] * d[0] + tv[0] * d[1] + n[0] * d[2],
                        tu[1] * d[0] + tv[1] * d[1] + n[1] * d[2],
                        tu[2] * d[0] + tv[2] * d[1] + n[2] * d[2],
                    ]);
                    if bvh.any_hit(orig, rdir, ao_dist) {
                        occ += 1.0;
                    } else {
                        bx += rdir[0];
                        by += rdir[1];
                        bz += rdir[2];
                    }
                }
                let ao = (1.0 - occ / hemi.len() as f32).clamp(0.0, 1.0);
                *dao.add(idx) = [ao, ao, ao, 1.0];
                let bn = if bx * bx + by * by + bz * bz > 1e-6 { normalize3([bx, by, bz]) } else { n };
                *dbnt.add(idx) = [bn[0] * 0.5 + 0.5, bn[1] * 0.5 + 0.5, bn[2] * 0.5 + 0.5, 1.0];

                // Raytraced Interior Thickness (inward rays along -n)!
                let in_orig = [p[0] - n[0] * eps, p[1] - n[1] * eps, p[2] - n[2] * eps];
                let mut t_sum = 0.0f32;
                for d in &thick_dirs {
                    let rdir = normalize3([
                        tu[0] * d[0] + tv[0] * d[1] - n[0] * d[2],
                        tu[1] * d[0] + tv[1] * d[1] - n[1] * d[2],
                        tu[2] * d[0] + tv[2] * d[1] - n[2] * d[2],
                    ]);
                    let dist = bvh.raycast(ray_geom, in_orig, rdir, diag).map(|hit| hit.t).unwrap_or(diag);
                    t_sum += (dist / diag).clamp(0.0, 1.0);
                }
                let thk = (t_sum / thick_dirs.len() as f32).clamp(0.0, 1.0);
                *dthk.add(idx) = [thk, thk, thk, 1.0];
            }
        }
    });

    // 4. Shared-frontier dilation across all 7 baked maps simultaneously (1x BFS instead of 7x)!
    dilate_tex2d_batch(
        &mut [
            &mut map_ao,
            &mut map_curv,
            &mut map_wnrm,
            &mut map_pos,
            &mut map_thick,
            &mut map_bent,
            &mut map_id,
        ],
        &cov,
        seam_dilation_px,
    );
    let mut out = HashMap::new();
    for (kind, tex) in [
        (MeshMapKind::AmbientOcclusion, map_ao),
        (MeshMapKind::Curvature, map_curv),
        (MeshMapKind::WorldNormal, map_wnrm),
        (MeshMapKind::Position, map_pos),
        (MeshMapKind::Thickness, map_thick),
        (MeshMapKind::BentNormal, map_bent),
        (MeshMapKind::IdMap, map_id),
    ] {
        out.insert(kind, tex);
    }
    out
}

/// High-Poly -> Low-Poly **Tangent-Space Normal Map Baker** using AVX2 BVH8 cage raycasting!
pub fn bake_tangent_normal_from_highpoly(
    low_mesh: &Mesh,
    high_geom: &GeometryStore,
    high_bvh: &RayBvh,
    width: u32,
    height: u32,
    cage_extrusion: f32,
    seam_dilation_px: u32,
) -> Tex2D {
    bake_tangent_normal_from_highpoly_udim(
        low_mesh,
        high_geom,
        high_bvh,
        width,
        height,
        1,
        1,
        cage_extrusion,
        seam_dilation_px,
        false,
    )
}

/// 16-Core UDIM High-Poly -> Low-Poly **Tangent-Space Normal Map Baker** using AVX2 BVH8 cage raycasting!
#[allow(clippy::too_many_arguments)]
pub fn bake_tangent_normal_from_highpoly_udim(
    low_mesh: &Mesh,
    high_geom: &GeometryStore,
    high_bvh: &RayBvh,
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    cage_extrusion: f32,
    seam_dilation_px: u32,
    flip_green: bool,
) -> Tex2D {
    let w = width.max(1);
    let h = height.max(1);
    let wu = w as usize;
    let n_px = wu * (h as usize);
    let tc = low_mesh.geom.tri_count();
    let g = &low_mesh.geom;
    let mut out = Tex2D::new(w, h, [0.5, 0.5, 1.0, 1.0]);
    let mut g_pos = vec![[0.0f32; 3]; n_px];
    let mut g_nrm = vec![[0.0f32, 1.0, 0.0]; n_px];
    let mut g_tan = vec![[1.0f32, 0.0, 0.0]; n_px];
    let mut cov = vec![0u8; n_px];
    let corner_uvs = low_mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = low_mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);

    struct NormalBakeTri {
        pa: [f32; 3],
        pb: [f32; 3],
        pc: [f32; 3],
        na: [f32; 3],
        nb: [f32; 3],
        nc: [f32; 3],
        tri_t: [f32; 3],
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        inv_d: f32,
        x0: u32,
        x1: u32,
        y0: u32,
        y1: u32,
    }

    let mut tris = Vec::with_capacity(tc);
    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
        let uvs = if let Some(cu) = corner_uvs {
            [cu[tb], cu[tb + 1], cu[tb + 2]]
        } else if let Some(vu) = vert_uvs {
            if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
            [vu[a], vu[b], vu[c]]
        } else {
            continue;
        };
        let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-8 { continue; }
        let e1 = [g.px[b] - g.px[a], g.py[b] - g.py[a], g.pz[b] - g.pz[a]];
        let e2 = [g.px[c] - g.px[a], g.py[c] - g.py[a], g.pz[c] - g.pz[a]];
        let du1 = uvs[1][0] - uvs[0][0];
        let dv1 = uvs[1][1] - uvs[0][1];
        let du2 = uvs[2][0] - uvs[0][0];
        let dv2 = uvs[2][1] - uvs[0][1];
        let f_det = du1 * dv2 - du2 * dv1;
        let inv_f = if f_det.abs() > 1e-8 { 1.0 / f_det } else { 0.0 };
        let tri_t = [
            inv_f * (dv2 * e1[0] - dv1 * e2[0]),
            inv_f * (dv2 * e1[1] - dv1 * e2[1]),
            inv_f * (dv2 * e1[2] - dv1 * e2[2]),
        ];
        tris.push(NormalBakeTri {
            pa: [g.px[a], g.py[a], g.pz[a]],
            pb: [g.px[b], g.py[b], g.pz[b]],
            pc: [g.px[c], g.py[c], g.pz[c]],
            na: [g.nx[a], g.ny[a], g.nz[a]],
            nb: [g.nx[b], g.ny[b], g.nz[b]],
            nc: [g.nx[c], g.ny[c], g.nz[c]],
            tri_t,
            p0,
            p1,
            p2,
            inv_d: 1.0 / denom,
            x0: (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32,
            x1: (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32,
            y0: (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32,
            y1: (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32,
        });
    }

    // 1. Rasterize low-poly UV G-Buffer in 16-core horizontal bands.
    let band_h = 16usize;
    let n_bands = (h as usize).div_ceil(band_h);
    let gp_p = g_pos.as_mut_ptr() as usize;
    let gn_p = g_nrm.as_mut_ptr() as usize;
    let gt_p = g_tan.as_mut_ptr() as usize;
    let cv_p = cov.as_mut_ptr() as usize;
    parallel_for(n_bands, 1, |b0, b1| unsafe {
        let dpos = gp_p as *mut [f32; 3];
        let dnrm = gn_p as *mut [f32; 3];
        let dtan = gt_p as *mut [f32; 3];
        let dcov = cv_p as *mut u8;
        let band_y0 = (b0 * band_h) as u32;
        let band_y1 = ((b1 * band_h).min(h as usize)).saturating_sub(1) as u32;
        for tri in &tris {
            if tri.y1 < band_y0 || tri.y0 > band_y1 {
                continue;
            }
            let ry0 = tri.y0.max(band_y0);
            let ry1 = tri.y1.min(band_y1);
            for py in ry0..=ry1 {
                let fy = py as f32 + 0.5;
                let row = (py as usize) * wu;
                for px in tri.x0..=tri.x1 {
                    let fx = px as f32 + 0.5;
                    let l0 = ((tri.p1[1] - tri.p2[1]) * (fx - tri.p2[0]) + (tri.p2[0] - tri.p1[0]) * (fy - tri.p2[1])) * tri.inv_d;
                    let l1 = ((tri.p2[1] - tri.p0[1]) * (fx - tri.p2[0]) + (tri.p0[0] - tri.p2[0]) * (fy - tri.p2[1])) * tri.inv_d;
                    let l2 = 1.0 - l0 - l1;
                    if l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4 {
                        continue;
                    }
                    let idx = row + px as usize;
                    *dcov.add(idx) = 1;
                    *dpos.add(idx) = [
                        tri.pa[0] * l0 + tri.pb[0] * l1 + tri.pc[0] * l2,
                        tri.pa[1] * l0 + tri.pb[1] * l1 + tri.pc[1] * l2,
                        tri.pa[2] * l0 + tri.pb[2] * l1 + tri.pc[2] * l2,
                    ];
                    *dnrm.add(idx) = normalize3([
                        tri.na[0] * l0 + tri.nb[0] * l1 + tri.nc[0] * l2,
                        tri.na[1] * l0 + tri.nb[1] * l1 + tri.nc[1] * l2,
                        tri.na[2] * l0 + tri.nb[2] * l1 + tri.nc[2] * l2,
                    ]);
                    *dtan.add(idx) = tri.tri_t;
                }
            }
        }
    });

    // 2. Cast cage rays against high-poly BVH across 16 cores.
    let cage = cage_extrusion.max(1e-3);
    let max_ray = cage * 2.5;
    let out_p = out.data.as_mut_ptr() as usize;
    let y_sign = if flip_green { -1.0f32 } else { 1.0f32 };
    parallel_for(h as usize, 8, |y0, y1| unsafe {
        let dout = out_p as *mut [f32; 4];
        for y in y0..y1 {
            let row = y * wu;
            for x in 0..wu {
                let idx = row + x;
                if cov[idx] == 0 {
                    continue;
                }
                let pos = g_pos[idx];
                let n = g_nrm[idx];
                let tri_t = g_tan[idx];
                let orig = [pos[0] + n[0] * cage, pos[1] + n[1] * cage, pos[2] + n[2] * cage];
                let dir = [-n[0], -n[1], -n[2]];
                let hit = high_bvh.raycast(high_geom, orig, dir, max_ray).or_else(|| {
                    let back_orig = [pos[0] - n[0] * (cage * 0.5), pos[1] - n[1] * (cage * 0.5), pos[2] - n[2] * (cage * 0.5)];
                    high_bvh.raycast(high_geom, back_orig, n, max_ray)
                });
                if let Some(hit) = hit {
                    let htb = hit.tri_index as usize * 3;
                    let (ha, hb, hc) = (
                        high_geom.tri_indices[htb] as usize,
                        high_geom.tri_indices[htb + 1] as usize,
                        high_geom.tri_indices[htb + 2] as usize,
                    );
                    let hw1 = hit.u;
                    let hw2 = hit.v;
                    let hw0 = (1.0 - hw1 - hw2).max(0.0);
                    let hn = normalize3([
                        high_geom.nx[ha] * hw0 + high_geom.nx[hb] * hw1 + high_geom.nx[hc] * hw2,
                        high_geom.ny[ha] * hw0 + high_geom.ny[hb] * hw1 + high_geom.ny[hc] * hw2,
                        high_geom.nz[ha] * hw0 + high_geom.nz[hb] * hw1 + high_geom.nz[hc] * hw2,
                    ]);
                    let ndt = n[0] * tri_t[0] + n[1] * tri_t[1] + n[2] * tri_t[2];
                    let t_orth = {
                        let rx = tri_t[0] - n[0] * ndt;
                        let ry = tri_t[1] - n[1] * ndt;
                        let rz = tri_t[2] - n[2] * ndt;
                        if rx * rx + ry * ry + rz * rz > 1e-8 {
                            normalize3([rx, ry, rz])
                        } else {
                            let ref_v = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                            normalize3(cross3(ref_v, n))
                        }
                    };
                    let b_orth = cross3(n, t_orth);
                    let tx = hn[0] * t_orth[0] + hn[1] * t_orth[1] + hn[2] * t_orth[2];
                    let ty = (hn[0] * b_orth[0] + hn[1] * b_orth[1] + hn[2] * b_orth[2]) * y_sign;
                    let tz = (hn[0] * n[0] + hn[1] * n[1] + hn[2] * n[2]).max(0.0);
                    let tn = normalize3([tx, ty, tz]);
                    *dout.add(idx) = [tn[0] * 0.5 + 0.5, tn[1] * 0.5 + 0.5, tn[2] * 0.5 + 0.5, 1.0];
                }
            }
        }
    });
    dilate_tex2d(&mut out, &cov, seam_dilation_px);
    out
}

fn id_to_color(id: u32) -> [f32; 4] {
    let h = ((id.wrapping_mul(2_654_435_761) >> 8) & 0xFFFF) as f32 / 65535.0;
    let rgb = crate::material_graph::hsl_to_rgb([h, 0.78, 0.55]);
    [rgb[0], rgb[1], rgb[2], 1.0]
}

// ============================================================================
// 2. Photoshop / Substance Painter Multi-Channel Layered PBR Stack
// ============================================================================

/// Bitflags controlling which PBR channels a layer writes into (selective channel toggles!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PbrChannelMask(pub u32);

impl PbrChannelMask {
    pub const BASE_COLOR: Self = Self(1 << 0);
    pub const METALLIC: Self = Self(1 << 1);
    pub const ROUGHNESS: Self = Self(1 << 2);
    pub const HEIGHT: Self = Self(1 << 3);
    pub const NORMAL: Self = Self(1 << 4);
    pub const AO: Self = Self(1 << 5);
    pub const EMISSIVE: Self = Self(1 << 6);
    pub const OPACITY: Self = Self(1 << 7);
    pub const ALL_SURFACE: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4));
    pub const ALL: Self = Self(0xFF);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl Default for PbrChannelMask {
    fn default() -> Self {
        Self::ALL_SURFACE
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProjectionMode {
    #[default]
    Uv = 0,
    Triplanar = 1,
    Planar = 2,
    Cylindrical = 3,
    Spherical = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PainterTool {
    #[default]
    Brush = 0,
    Eraser = 1,
    Smudge = 2,
    Clone = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolygonFillMode {
    Triangle = 0,
    Face = 1,
    UvIsland = 2,
    ConnectedMesh = 3,
    FaceGroup = 4,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleBrushKind {
    RainDrips = 0,
    Leaks = 1,
    DustSettle = 2,
    FractureSparks = 3,
}

/// Metadata for a user-defined custom PBR / shader channel (e.g., `Opacity`, `Subsurface`, `Coat`, `Sheen`, `User0..N`).
#[derive(Debug, Clone)]
pub struct CustomChannelSpec {
    pub name: String,
    pub default_value: [f32; 4],
    pub color_depth: ColorDepth,
    pub color_space: ColorSpace,
    pub hdr_unclamped: bool,
}

/// Independent per-channel blend mode & opacity overrides (Substance Painter per-channel blending, including custom channels!).
#[derive(Debug, Clone, Default)]
pub struct ChannelBlendOverrides {
    pub base_color: Option<(LayerBlendMode, f32)>,
    pub metallic: Option<(LayerBlendMode, f32)>,
    pub roughness: Option<(LayerBlendMode, f32)>,
    pub height: Option<(LayerBlendMode, f32)>,
    pub normal: Option<(LayerBlendMode, f32)>,
    pub ao: Option<(LayerBlendMode, f32)>,
    pub emissive: Option<(LayerBlendMode, f32)>,
    pub custom: BTreeMap<String, (LayerBlendMode, f32)>,
}

/// O(dirty) Layer-Stack Undo Patch storing ONLY the touched pixels inside `[x0..x1, y0..y1]` before a stroke!
#[derive(Debug, Clone)]
pub struct MaterialUndoPatch {
    pub layer_id: u32,
    pub is_mask: bool,
    pub rect: [u32; 4],
    pub prev_alpha: Vec<[f32; 4]>,
    pub prev_bc: Vec<[f32; 4]>,
    pub prev_mt: Vec<[f32; 4]>,
    pub prev_rg: Vec<[f32; 4]>,
    pub prev_ht: Vec<[f32; 4]>,
    pub prev_em: Vec<[f32; 4]>,
    pub prev_custom: BTreeMap<String, Vec<[f32; 4]>>,
    pub sparse_entries: Vec<(usize, SavedPaintPixel)>,
    pub snapshot_layers: Option<(Vec<MaterialLayer>, u32)>,
    pub snapshot_dims: Option<(u32, u32, u32, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnchorChannel {
    Mask,
    BaseColor,
    Height,
    Roughness,
    Metallic,
    Custom(String),
}

/// Non-destructive Photoshop / Substance live filter attachable to any layer or adjustment layer.
#[derive(Debug, Clone)]
pub enum LayerFilter {
    Levels { in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32 },
    HistogramScan { position: f32, contrast: f32 },
    Hsl { hue_shift: f32, saturation: f32, lightness: f32 },
    Blur { radius: f32 },
    SlopeBlur { intensity: f32, samples: u32, mode: SlopeBlurMode, noise_scale: u32, seed: u32 },
    Sharpen { intensity: f32 },
    GradientMap { stops: Vec<(f32, [f32; 4])> },
    Invert,
}

impl LayerFilter {
    pub fn apply(&self, src: &Tex2D) -> Tex2D {
        match self {
            Self::Levels { in_low, in_mid, in_high, out_low, out_high } => {
                eval_levels(src, *in_low, *in_mid, *in_high, *out_low, *out_high)
            }
            Self::HistogramScan { position, contrast } => eval_histogram_scan(src, *position, *contrast),
            Self::Hsl { hue_shift, saturation, lightness } => eval_hsl(src, *hue_shift, *saturation, *lightness),
            Self::Blur { radius } => eval_gaussian_blur(src, *radius),
            Self::SlopeBlur { intensity, samples, mode, noise_scale, seed } => {
                let slope = eval_perlin(src.width, src.height, (*noise_scale).max(2), *seed);
                eval_slope_blur(src, &slope, *intensity, *samples, *mode)
            }
            Self::Sharpen { intensity } => eval_sharpen(src, *intensity),
            Self::GradientMap { stops } => eval_gradient_map(src, stops),
            Self::Invert => eval_invert(src),
        }
    }
}

/// Non-destructive Smart Mask Generator or Modifier inside a layer's `MaskStack`.
#[derive(Debug, Clone)]
pub enum MaskEffectOp {
    /// Edge Wear / Cavity Smart Mask driven by baked `Curvature` + seamless 3D/2D grunge breakup!
    CurvatureGenerator {
        balance: f32,
        contrast: f32,
        invert: bool,
        grunge_amount: f32,
        grunge_scale: f32,
        seed: u32,
    },
    /// Crevice Dirt / Grime Smart Mask driven by baked `AmbientOcclusion` + grunge!
    AoGenerator {
        balance: f32,
        contrast: f32,
        invert: bool,
        grunge_amount: f32,
        grunge_scale: f32,
        seed: u32,
    },
    /// Directional Top-Down Snow/Dust/Moss Smart Mask driven by baked `WorldNormal`!
    WorldNormalGenerator {
        direction: [f32; 3],
        balance: f32,
        contrast: f32,
    },
    /// Ground-Up Mud/Rust Gradient Smart Mask driven by baked `Position`!
    PositionGenerator {
        axis: u8,
        min_val: f32,
        max_val: f32,
        invert: bool,
    },
    /// Seamless 3D Triplanar FBM noise mask driven by baked `Position` (zero UV seams!).
    TriplanarNoise {
        scale: f32,
        octaves: u32,
        balance: f32,
        contrast: f32,
        seed: u32,
    },
    /// Substance Painter Anchor Point reference: reads a lower layer's live output into this mask!
    AnchorRef {
        anchor_name: String,
        channel: AnchorChannel,
        levels_lo: f32,
        levels_hi: f32,
        invert: bool,
    },
    /// 1-Click Color Selection mask against baked `IdMap`.
    IdColorSelect { target_color: [f32; 3], tolerance: f32 },
    /// Non-destructive Face Group (`FACE_SET`) mask against baked `IdMap` with optional edge feathering (`feather_px`).
    FaceGroupSelect { group_id: i32, feather_px: f32 },
    /// Filter applied directly to the mask (`Levels`, `HistogramScan`, `Blur`, `SlopeBlur`, `Invert`).
    Filter(LayerFilter),
}

#[derive(Debug, Clone)]
pub struct MaskEffect {
    pub op: MaskEffectOp,
    pub blend: LayerBlendMode,
    pub opacity: f32,
    pub enabled: bool,
}

#[derive(Debug, Clone, Default)]
pub struct MaskStack {
    pub enabled: bool,
    pub invert_final: bool,
    /// Optional paintable mask bitmap (`0.0 = hidden`, `1.0 = visible`), CoW-shared across structural undo snapshots.
    pub bitmap: Option<std::sync::Arc<Tex2D>>,
    /// Ordered Smart Mask generators & modifiers stacked non-destructively.
    pub effects: Vec<MaskEffect>,
}

impl MaskStack {
    pub fn black(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(std::sync::Arc::new(Tex2D::new_gray(w, h, 0.0))),
            effects: Vec::new(),
        }
    }

    pub fn white(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(std::sync::Arc::new(Tex2D::new_gray(w, h, 1.0))),
            effects: Vec::new(),
        }
    }

    pub fn push_effect(&mut self, op: MaskEffectOp, blend: LayerBlendMode, opacity: f32) {
        self.enabled = true;
        self.effects.push(MaskEffect { op, blend, opacity, enabled: true });
    }

    pub fn evaluate(
        &self,
        w: u32,
        h: u32,
        mesh_maps: &HashMap<MeshMapKind, Tex2D>,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) -> Tex2D {
        if !self.enabled {
            return Tex2D::new_gray(w, h, 1.0);
        }
        let mut mask = self
            .bitmap
            .as_deref()
            .cloned()
            .unwrap_or_else(|| Tex2D::new_gray(w, h, if self.effects.is_empty() { 1.0 } else { 0.0 }));

        for fx in &self.effects {
            if !fx.enabled || fx.opacity <= 1e-6 {
                continue;
            }
            match &fx.op {
                MaskEffectOp::Filter(flt) => {
                    let filtered = flt.apply(&mask);
                    mask = crate::material_graph::eval_blend(&mask, &filtered, None, fx.blend, fx.opacity);
                }
                _ => {
                    let generated = eval_mask_generator(&fx.op, w, h, mesh_maps, anchors);
                    mask = crate::material_graph::eval_blend(&mask, &generated, None, fx.blend, fx.opacity);
                }
            }
        }
        if self.invert_final {
            mask = eval_invert(&mask);
        }
        mask
    }
}

#[derive(Debug, Clone)]
pub struct AnchorSnapshot {
    pub mask: Tex2D,
    pub base_color: Tex2D,
    pub height: Tex2D,
    pub roughness: Tex2D,
    pub metallic: Tex2D,
    pub custom: BTreeMap<String, Tex2D>,
}

fn eval_mask_generator(
    op: &MaskEffectOp,
    w: u32,
    h: u32,
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    anchors: &HashMap<String, AnchorSnapshot>,
) -> Tex2D {
    let n = (w as usize) * (h as usize);
    let mut out = Tex2D::new_gray(w, h, 0.0);
    let dst_p = out.data.as_mut_ptr() as usize;
    let pos_map = mesh_maps.get(&MeshMapKind::Position);

    match op {
        MaskEffectOp::CurvatureGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            let curv = mesh_maps.get(&MeshMapKind::Curvature);
            let con = contrast.clamp(0.01, 0.999);
            let half = (1.0 - con) * 0.5;
            let lo = (1.0 - balance.clamp(0.0, 1.0)) - half;
            let hi = ((1.0 - balance.clamp(0.0, 1.0)) + half).max(lo + 1e-4);
            let inv_span = 1.0 / (hi - lo);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let mut c = curv.map(|m| m.data[i][0]).unwrap_or(0.5);
                    if *invert { c = 1.0 - c; }
                    if *grunge_amount > 1e-4 {
                        let p = pos_map.map(|m| [m.data[i][0], m.data[i][1], m.data[i][2]]).unwrap_or([0.0; 3]);
                        let g = fbm_3d(p, *grunge_scale, 4, *seed);
                        c = (c + (g - 0.5) * (*grunge_amount)).clamp(0.0, 1.0);
                    }
                    let v = ((c - lo) * inv_span).clamp(0.0, 1.0);
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::AoGenerator { balance, contrast, invert, grunge_amount, grunge_scale, seed } => {
            let ao = mesh_maps.get(&MeshMapKind::AmbientOcclusion);
            let con = contrast.clamp(0.01, 0.999);
            let half = (1.0 - con) * 0.5;
            let lo = (1.0 - balance.clamp(0.0, 1.0)) - half;
            let hi = ((1.0 - balance.clamp(0.0, 1.0)) + half).max(lo + 1e-4);
            let inv_span = 1.0 / (hi - lo);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    // By default AO dirt targets occluded cavities (`1.0 - ao`)
                    let raw = ao.map(|m| m.data[i][0]).unwrap_or(1.0);
                    let mut c = if *invert { raw } else { 1.0 - raw };
                    if *grunge_amount > 1e-4 {
                        let p = pos_map.map(|m| [m.data[i][0], m.data[i][1], m.data[i][2]]).unwrap_or([0.0; 3]);
                        let g = fbm_3d(p, *grunge_scale, 4, *seed);
                        c = (c + (g - 0.5) * (*grunge_amount)).clamp(0.0, 1.0);
                    }
                    let v = ((c - lo) * inv_span).clamp(0.0, 1.0);
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::WorldNormalGenerator { direction, balance, contrast } => {
            let wn = mesh_maps.get(&MeshMapKind::WorldNormal);
            let dir = normalize3(*direction);
            let con = contrast.clamp(0.01, 0.999);
            let half = (1.0 - con) * 0.5;
            let lo = (1.0 - balance.clamp(0.0, 1.0)) - half;
            let hi = ((1.0 - balance.clamp(0.0, 1.0)) + half).max(lo + 1e-4);
            let inv_span = 1.0 / (hi - lo);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let nw = wn
                        .map(|m| [m.data[i][0] * 2.0 - 1.0, m.data[i][1] * 2.0 - 1.0, m.data[i][2] * 2.0 - 1.0])
                        .unwrap_or([0.0, 1.0, 0.0]);
                    let d = (nw[0] * dir[0] + nw[1] * dir[1] + nw[2] * dir[2]) * 0.5 + 0.5;
                    let v = ((d - lo) * inv_span).clamp(0.0, 1.0);
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::PositionGenerator { axis, min_val, max_val, invert } => {
            let ax = (*axis as usize).min(2);
            let inv_span = 1.0 / (max_val - min_val).max(1e-5);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let p = pos_map.map(|m| m.data[i][ax]).unwrap_or(0.5);
                    let mut v = ((p - min_val) * inv_span).clamp(0.0, 1.0);
                    if *invert { v = 1.0 - v; }
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::TriplanarNoise { scale, octaves, balance, contrast, seed } => {
            let con = contrast.clamp(0.01, 0.999);
            let half = (1.0 - con) * 0.5;
            let lo = (1.0 - balance.clamp(0.0, 1.0)) - half;
            let hi = ((1.0 - balance.clamp(0.0, 1.0)) + half).max(lo + 1e-4);
            let inv_span = 1.0 / (hi - lo);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let p = pos_map.map(|m| [m.data[i][0], m.data[i][1], m.data[i][2]]).unwrap_or([0.0; 3]);
                    let g = fbm_3d(p, *scale, *octaves, *seed);
                    let v = ((g - lo) * inv_span).clamp(0.0, 1.0);
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::AnchorRef { anchor_name, channel, levels_lo, levels_hi, invert } => {
            if let Some(anc) = anchors.get(anchor_name) {
                let src_opt = match channel {
                    AnchorChannel::Mask => Some(&anc.mask),
                    AnchorChannel::BaseColor => Some(&anc.base_color),
                    AnchorChannel::Height => Some(&anc.height),
                    AnchorChannel::Roughness => Some(&anc.roughness),
                    AnchorChannel::Metallic => Some(&anc.metallic),
                    AnchorChannel::Custom(cname) => anc.custom.get(cname),
                };
                if let Some(src) = src_opt {
                    out = eval_levels(src, *levels_lo, 1.0, *levels_hi, 0.0, 1.0);
                    if *invert {
                        out = eval_invert(&out);
                    }
                }
            }
        }
        MaskEffectOp::IdColorSelect { target_color, tolerance } => {
            let idm = mesh_maps.get(&MeshMapKind::IdMap);
            let tol = tolerance.max(1e-3);
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let c = idm.map(|m| m.data[i]).unwrap_or([0.0; 4]);
                    let d = ((c[0] - target_color[0]).powi(2)
                        + (c[1] - target_color[1]).powi(2)
                        + (c[2] - target_color[2]).powi(2))
                    .sqrt();
                    let v = if d <= tol { 1.0 } else { 0.0 };
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
        }
        MaskEffectOp::FaceGroupSelect { group_id, feather_px } => {
            let idm = mesh_maps.get(&MeshMapKind::IdMap);
            let target = id_to_color(*group_id as u32);
            let tol = 0.03f32;
            parallel_for(n, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 4];
                for i in s..e {
                    let c = idm.map(|m| m.data[i]).unwrap_or([0.0; 4]);
                    let d = (c[0] - target[0]).abs() + (c[1] - target[1]).abs() + (c[2] - target[2]).abs();
                    let v = if d <= tol { 1.0 } else { 0.0 };
                    *dst.add(i) = [v, v, v, 1.0];
                }
            });
            if *feather_px > 0.25 {
                out = eval_gaussian_blur(&out, feather_px.clamp(0.25, 24.0));
            }
        }
        MaskEffectOp::Filter(_) => {}
    }
    out
}

#[derive(Debug, Clone)]
pub enum MaterialLayerKind {
    Fill {
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
        height: f32,
        emissive: [f32; 3],
        projection: ProjectionMode,
        tiling: f32,
        /// Optional uniform fill values for user-defined custom channels!
        custom: BTreeMap<String, [f32; 4]>,
        /// Optional evaluated PBR texture set (e.g. from a `.dittomat` material) tiled across the fill layer.
        maps: Option<std::sync::Arc<PbrTextureSet>>,
    },
    Paint {
        channels: std::sync::Arc<PbrTextureSet>,
        /// Per-pixel paint opacity mask (`0.0 = untouched`, `1.0 = painted`).
        paint_alpha: std::sync::Arc<Tex2D>,
    },
    ProceduralGraph {
        graph: MaterialGraph,
    },
    Adjustment {
        filter: LayerFilter,
    },
    Group {
        children: Vec<MaterialLayer>,
        pass_through: bool,
    },
}

#[derive(Debug, Clone)]
pub struct MaterialLayer {
    pub id: u32,
    pub name: String,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: LayerBlendMode,
    pub channels: PbrChannelMask,
    /// Optional per-channel blend mode & opacity overrides (e.g. BaseColor=Multiply 0.6, Roughness=Add 1.0!).
    pub channel_overrides: ChannelBlendOverrides,
    /// Projection mode applied to procedural graphs & fill textures (UV / Triplanar / Planar / Cylindrical / Spherical).
    pub projection: ProjectionMode,
    pub triplanar_hardness: f32,
    pub projection_tiling: f32,
    /// UV offset `(u, v)` applied to Fill & procedural projection coordinates.
    pub uv_offset: [f32; 2],
    /// UV rotation (radians) applied to Fill & procedural projection coordinates.
    pub uv_rotation_rad: f32,
    /// Seamless tile-edge Hermite crossfade width (`0.0..0.45`) eliminating rectangular tile borders.
    pub tile_edge_blend: f32,
    pub kind: MaterialLayerKind,
    pub mask: MaskStack,
    pub filters: Vec<LayerFilter>,
    /// Optional Substance Painter Anchor Point name exposed to upper layers.
    pub anchor_name: Option<String>,
    /// Cached evaluated mask & procedural output for O(dirty) sub-millisecond incremental compositing!
    cached_mask: Option<Tex2D>,
    cached_pbr: Option<PbrTextureSet>,
    cache_dirty: bool,
}

impl MaterialLayer {
    /// Structural copy that drops rebuildable derived caches (`cached_mask`, `cached_pbr`) and shares
    /// immutable paint/mask/fill buffers via `Arc` copy-on-write (zero pixel allocations).
    pub(crate) fn clone_for_undo(&self) -> Self {
        let kind = match &self.kind {
            MaterialLayerKind::Group { children, pass_through } => MaterialLayerKind::Group {
                children: children.iter().map(Self::clone_for_undo).collect(),
                pass_through: *pass_through,
            },
            other => other.clone(),
        };
        Self {
            id: self.id,
            name: self.name.clone(),
            visible: self.visible,
            opacity: self.opacity,
            blend_mode: self.blend_mode,
            channels: self.channels,
            channel_overrides: self.channel_overrides.clone(),
            projection: self.projection,
            triplanar_hardness: self.triplanar_hardness,
            projection_tiling: self.projection_tiling,
            uv_offset: self.uv_offset,
            uv_rotation_rad: self.uv_rotation_rad,
            tile_edge_blend: self.tile_edge_blend,
            kind,
            mask: self.mask.clone(),
            filters: self.filters.clone(),
            anchor_name: self.anchor_name.clone(),
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        }
    }

    pub(crate) fn strip_derived_caches(&mut self) {
        self.cached_mask = None;
        self.cached_pbr = None;
        self.cache_dirty = true;
        if let MaterialLayerKind::Group { children, .. } = &mut self.kind {
            for child in children {
                child.strip_derived_caches();
            }
        }
    }
}

fn clone_layers_for_undo(layers: &[MaterialLayer]) -> Vec<MaterialLayer> {
    layers.iter().map(MaterialLayer::clone_for_undo).collect()
}

fn strip_layers_derived_caches(layers: &mut [MaterialLayer]) {
    for layer in layers {
        layer.strip_derived_caches();
    }
}

#[inline]
fn read_emissive_or_default(tex: &Tex2D, idx: usize) -> [f32; 4] {
    if tex.data.is_empty() {
        PbrTextureSet::DEFAULT_PAINT_EMISSIVE
    } else {
        tex.data[idx]
    }
}

/// Multi-Channel 3D Paint Brush Parameters (paints BaseColor, Metallic, Roughness, Height, Emissive in ONE stroke!).
#[derive(Debug, Clone, Copy)]
pub struct MultiChannelBrush {
    pub channels: PbrChannelMask,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub height: f32,
    pub emissive: [f32; 3],
    pub radius: f32,
    pub strength: f32,
    pub falloff: FalloffCurve,
    pub symmetry: SymmetryFlags,
    /// Optional surface/camera normal for backface culling (prevents 3D brush bleed-through on thin geometry!).
    pub front_face_normal: Option<[f32; 3]>,
    /// Minimum `dot(vertex_normal, front_face_normal)` required to paint when `front_face_normal` is `Some` (default `0.05`).
    pub front_face_min_dot: f32,
}

impl Default for MultiChannelBrush {
    fn default() -> Self {
        Self {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.4,
            height: 0.5,
            emissive: [0.0; 3],
            radius: 0.35,
            strength: 0.9,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::NONE,
            front_face_normal: None,
            front_face_min_dot: 0.05,
        }
    }
}

type SavedPaintPixel = ([f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4], [f32; 4]);

#[derive(Debug, Clone)]
struct ActivePaintStrokeUndo {
    layer_id: u32,
    is_mask: bool,
    rect: Option<[u32; 4]>,
    touched: Vec<u64>,
    entries: Vec<(usize, SavedPaintPixel)>,
    mask_entries: Vec<(usize, [f32; 4])>,
    structural_snapshot: Option<(Vec<MaterialLayer>, u32)>,
}

/// Material / brush texture projection alignment mode (set per-material in Designer and overridable per-brush).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BrushAlignment {
    /// Anchored ONCE at stroke start (fixed tangent plane for the entire mouse-hold — zero drift!).
    BrushAligned = 0,
    /// Seamless 3D triplanar in model-local coordinates (sticks to the mesh, zero UV seams).
    #[default]
    ModelAligned = 1,
    /// Seamless 3D triplanar in world coordinates (continuous across multiple scene objects).
    WorldAligned = 2,
    /// Direct UV-space sampling `(u * tiling, v * tiling)`.
    Uv = 3,
}

impl BrushAlignment {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::BrushAligned,
            2 => Self::WorldAligned,
            3 => Self::Uv,
            _ => Self::ModelAligned,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StrokeAnchorFrame {
    origin: [f32; 3],
    tangent: [f32; 3],
    bitangent: [f32; 3],
}

/// Compact Substance-Painter-grade projected 3D brush stroke record (`12 bytes/dab`).
/// Enables lossless resolution changes (`512 -> 1K -> 2K -> 4K`), UDIM repacking, and UV re-unwrapping
/// by cleanly re-projecting every recorded 3D stroke onto the updated UV layout!
#[derive(Debug, Clone)]
pub struct RecordedPaintStroke {
    pub layer_id: u32,
    pub brush: MultiChannelBrush,
    pub hardness: f32,
    pub alignment: BrushAlignment,
    pub tiling: f32,
    pub sym_origin: [f32; 3],
    pub radial_count: u32,
    pub radial_axis: u32,
    pub eraser: bool,
    pub face_group: Option<i32>,
    pub brush_alpha: Option<BrushTextureStamp>,
    pub brush_angle_rad: f32,
    pub maps: Option<std::sync::Arc<PbrTextureSet>>,
    pub dabs: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct UvSeamPair {
    idx_a: u32,
    idx_b: u32,
    dir_a: [f32; 2],
    in_a: [f32; 2],
    dir_b: [f32; 2],
    in_b: [f32; 2],
}

/// Complete Photoshop / Substance Painter / Substance Designer Layered PBR Material Stack
/// with **16-bit/32-bit HDR color depths**, **ACEScg/Rec.2020/sRGB color spaces**, **Multi-Tile UDIMs**,
/// **Face Group isolation/masking**, **3D cross-seam edge blending**, and **arbitrary Custom Channels**!
#[derive(Debug, Clone)]
pub struct MaterialLayerStack {
    pub width: u32,
    pub height: u32,
    /// Active UDIM atlas grid `(udim_cols × udim_rows)` where each tile has size `(width/udim_cols, height/udim_rows)`.
    pub udim_cols: u32,
    pub udim_rows: u32,
    /// Optional Face Group (`FACE_SET`) filter isolating 3D paint/mask/smudge strokes to one group.
    pub active_face_group: Option<i32>,
    /// 3D cross-seam edge feathering radius in texels (`0 = off`, default `2`, max `8`).
    pub seam_blend_px: u32,
    /// When true, baked tangent normals use DirectX (`-Y` green) handedness during seam stitching.
    pub normal_flip_green: bool,
    /// Target export/working color depth (`U8Srgb`, `U8Linear`, `U16Unorm`, `F16Half`, `F32Float`).
    pub color_depth: ColorDepth,
    /// Working color space (`LinearSrgb`, `Srgb`, `AcesCg`, `LinearRec2020`).
    pub color_space: ColorSpace,
    /// When true, HDR channels preserve unclamped values (`> 1.0` bright highlights, `< 0.0` signed displacement).
    pub hdr_unclamped: bool,
    /// Registered arbitrary user-defined custom channels (e.g., `"subsurface"`, `"coat"`, `"sheen"`, `"opacity"`, `"user0"`).
    pub custom_channels: BTreeMap<String, CustomChannelSpec>,
    pub layers: Vec<MaterialLayer>,
    pub mesh_maps: HashMap<MeshMapKind, Tex2D>,
    /// Final composited PBR output (updated in full OR incrementally via `composite_dirty`!).
    pub composite: PbrTextureSet,
    /// Height-to-Normal strength applied when synthesizing tangent normals from composited Height.
    pub height_normal_strength: f32,
    next_id: u32,
    /// Pending dirty rect `(x0, y0, x1, y1)` for O(dirty) sub-millisecond incremental compositing!
    pub dirty_rect: Option<[u32; 4]>,
    /// Union of composited dirty rects since the last GPU/pack readback, enabling O(dirty) partial texture upload.
    pub last_eval_rect: Option<[u32; 4]>,
    /// Cached 6-pixel UV seam gutter source map (`u32::MAX` = interior UV texel or distant empty gutter;
    /// otherwise nearest interior UV texel index to copy from after compositing, eliminating all UV seam lines).
    uv_gutter_source: Vec<u32>,
    uv_inside_mask: Vec<u8>,
    uv_strict_inside: Vec<u8>,
    uv_seam_pairs: Vec<UvSeamPair>,
    uv_gutter_key: (usize, usize, u64),
    /// Cached expanded per-triangle-corner UVs when a mesh uses HalfEdge-indexed Corner UVs (`len != tc * 3`),
    /// eliminating O(N) `extract_triangle_uvs()` allocations on every 3D paint dab/ribbon!
    cached_tri_uvs: Vec<[f32; 2]>,
    cached_tri_uvs_key: (usize, usize, u64),
    /// Active multi-dab interactive paint stroke recorder (flushed into one atomic `MaterialUndoPatch` on stroke end).
    stroke_undo: Option<ActivePaintStrokeUndo>,
    /// Per-symmetry-copy FIXED stroke-start tangent anchors for zero-drift `BrushAligned` strokes.
    stroke_anchors: Vec<StrokeAnchorFrame>,
    /// Active material/brush alignment mode (`BrushAligned`, `ModelAligned`, `WorldAligned`, `Uv`).
    pub brush_alignment: BrushAlignment,
    /// Optional Substance-style 2D grayscale brush alpha stencil modulated onto 3D paint dabs.
    pub brush_alpha: Option<BrushTextureStamp>,
    /// Tangent-plane rotation angle (radians) for `brush_alpha` stamping.
    pub brush_angle_rad: f32,
    /// Active brush emissive RGB color (used by 3D/2D/PolygonFill/Particle painting when `PbrChannelMask::EMISSIVE` is set).
    pub brush_emissive: [f32; 3],
    /// Optional outward view normal for `Front Faces Only` culling on 3D paint and mask brushes.
    pub brush_front_face: Option<[f32; 3]>,
    /// Symmetry origin + radial count/axis shared with 3D mask painting.
    pub brush_sym_origin: [f32; 3],
    pub brush_radial_count: u32,
    pub brush_radial_axis: u32,
    /// Brush falloff hardness `[0, 1]` (0 = soft full-radius taper, 1 = hard flat plateau).
    pub brush_falloff_hardness: f32,
    /// Sparse 64×64 dirty-tile grid + changed channel mask so UV seam/symmetry strokes stay O(touched_tiles).
    dirty_tiles: DirtyTileGrid,
    last_eval_tiles: DirtyTileGrid,
    dirty_channels: u32,
    last_eval_channels: u32,
    /// Spatial index mapping each 64×64 UV tile to the `uv_seam_pairs` indices touching it.
    seam_pairs_by_tile: Vec<Vec<u32>>,
    /// Per-tile flag (1 = tile contains at least one outward UV gutter pixel) to avoid 9× interior tile bloat.
    tile_has_gutter: Vec<u8>,
    /// Spatial index mapping each 64×64 tile to `(dst_gutter_idx, src_interior_idx)` pairs whose
    /// `dst` OR `src` lies in that tile (enables exact O(dirty_gutter) pre/post-padding with zero leaks).
    gutter_by_tile: Vec<Vec<(u32, u32)>>,
    /// True when the pending dirty edit is known to vary height (skips redundant 2-pass `defer_normal` re-composite).
    dirty_height_varied: bool,
    /// Reusable zero-alloc scratch for dirty gutter `(dst, src)` copies in `evaluate_dirty`.
    eval_gutter_scratch: Vec<(u32, u32)>,
    /// Reusable zero-alloc scratch for sort-and-reduce cross-seam blending (eliminates per-dab `HashMap`!).
    seam_accum_scratch: Vec<(u32, [f32; 3], f32, f32, f32, [f32; 3], f32)>,
    /// Reusable zero-allocation scratch buffers for multi-threaded tile-binned 3D ribbon painting.
    ribbon_scratch: RibbonScratch,
    /// Lazy per-tile cache of flattened layers strictly below `last_edited_layer_id` (O(1) compositing!).
    below_cache: Option<BelowLayerCache>,
    // make_mut detaches on first write. Weak handles never retain unused atlas storage.
    blank_paint: (std::sync::Weak<PbrTextureSet>, std::sync::Weak<Tex2D>),
    last_edited_layer_id: Option<u32>,
    /// Counter of layer-compositing passes executed by `evaluate_dirty` (for O(1) work-count tests).
    last_eval_layer_passes: u32,
    /// Non-destructive projected 3D brush stroke records for lossless resolution/UV/UDIM re-projection!
    pub recorded_strokes: Vec<RecordedPaintStroke>,
    active_recorded_stroke: Option<RecordedPaintStroke>,
    replaying_strokes: bool,
    /// O(dirty) Undo / Redo history stacks for interactive painting & mask strokes!
    pub undo_stack: Vec<MaterialUndoPatch>,
    pub redo_stack: Vec<MaterialUndoPatch>,
}

impl MaterialLayerStack {
    pub fn new(width: u32, height: u32) -> Self {
        Self::new_udim(width, height, 1, 1)
    }

    /// Creates a multi-tile UDIM Material Layer Stack with `(cols × rows)` tiles of `(tile_w × tile_h)` each.
    pub fn new_udim(tile_w: u32, tile_h: u32, cols: u32, rows: u32) -> Self {
        let udim_cols = cols.clamp(1, 10);
        let udim_rows = rows.clamp(1, 4);
        let w = tile_w.max(1) * udim_cols;
        let h = tile_h.max(1) * udim_rows;
        let mut dirty_tiles = DirtyTileGrid::new(w, h);
        dirty_tiles.mark_all();
        let mut last_eval_tiles = DirtyTileGrid::new(w, h);
        last_eval_tiles.mark_all();
        Self {
            width: w,
            height: h,
            udim_cols,
            udim_rows,
            active_face_group: None,
            seam_blend_px: 0,
            normal_flip_green: false,
            color_depth: ColorDepth::F16Half,
            color_space: ColorSpace::LinearSrgb,
            hdr_unclamped: true,
            custom_channels: BTreeMap::new(),
            layers: Vec::new(),
            mesh_maps: HashMap::new(),
            composite: PbrTextureSet::new(w, h),
            height_normal_strength: 8.0,
            next_id: 1,
            dirty_rect: Some([0, 0, w, h]),
            last_eval_rect: Some([0, 0, w, h]),
            uv_gutter_source: Vec::new(),
            uv_inside_mask: Vec::new(),
            uv_strict_inside: Vec::new(),
            uv_seam_pairs: Vec::new(),
            uv_gutter_key: (0, 0, 0),
            cached_tri_uvs: Vec::new(),
            cached_tri_uvs_key: (0, 0, 0),
            stroke_undo: None,
            stroke_anchors: Vec::new(),
            brush_alignment: BrushAlignment::ModelAligned,
            brush_alpha: None,
            brush_angle_rad: 0.0,
            brush_emissive: [0.0; 3],
            brush_front_face: None,
            brush_sym_origin: [0.0; 3],
            brush_radial_count: 1,
            brush_radial_axis: 1,
            brush_falloff_hardness: 0.0,
            dirty_tiles,
            last_eval_tiles,
            dirty_channels: PACK_CH_ALL,
            last_eval_channels: PACK_CH_ALL,
            seam_pairs_by_tile: Vec::new(),
            tile_has_gutter: Vec::new(),
            gutter_by_tile: Vec::new(),
            dirty_height_varied: false,
            eval_gutter_scratch: Vec::new(),
            seam_accum_scratch: Vec::new(),
            ribbon_scratch: RibbonScratch::default(),
            below_cache: None,
            blank_paint: Default::default(),
            last_edited_layer_id: None,
            last_eval_layer_passes: 0,
            recorded_strokes: Vec::new(),
            active_recorded_stroke: None,
            replaying_strokes: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    pub fn tile_width(&self) -> u32 {
        (self.width / self.udim_cols.max(1)).max(1)
    }

    pub fn tile_height(&self) -> u32 {
        (self.height / self.udim_rows.max(1)).max(1)
    }

    /// Updates projection, UV tiling, offset, rotation, triplanar blend hardness, and seamless tile-edge blend.
    #[allow(clippy::too_many_arguments)]
    pub fn set_layer_uv_transform(
        &mut self,
        layer_id: u32,
        projection: ProjectionMode,
        tiling: f32,
        offset_u: f32,
        offset_v: f32,
        rotation_rad: f32,
        triplanar_hardness: f32,
        tile_edge_blend: f32,
    ) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return false;
        };
        layer.projection = projection;
        layer.projection_tiling = tiling.clamp(0.05, 64.0);
        layer.uv_offset = [offset_u, offset_v];
        layer.uv_rotation_rad = rotation_rad;
        layer.triplanar_hardness = triplanar_hardness.clamp(0.5, 16.0);
        layer.tile_edge_blend = tile_edge_blend.clamp(0.0, 0.45);
        if let MaterialLayerKind::Fill { projection: fp, tiling: ft, .. } = &mut layer.kind {
            *fp = projection;
            *ft = layer.projection_tiling;
        }
        layer.cache_dirty = true;
        self.mark_full_dirty();
        true
    }

    /// Extracts a single UDIM tile `(tile_u, tile_v)` from a composited channel (`0=BaseColor, 1=Metallic,
    /// 2=Roughness, 3=Height, 4=Normal, 5=AO, 6=Emissive`) for standard `<name>.1001.png` UDIM export.
    pub fn extract_udim_tile_tex(&self, channel_code: u32, tile_u: u32, tile_v: u32) -> Option<Tex2D> {
        if tile_u >= self.udim_cols || tile_v >= self.udim_rows {
            return None;
        }
        let src = match channel_code {
            0 => &self.composite.base_color,
            1 => &self.composite.metallic,
            2 => &self.composite.roughness,
            3 => &self.composite.height,
            4 => &self.composite.normal,
            5 => &self.composite.ao,
            6 => &self.composite.emissive,
            _ => return None,
        };
        let tw = self.tile_width();
        let th = self.tile_height();
        let ox = tile_u * tw;
        let oy = tile_v * th;
        let wu = self.width as usize;
        let mut out = Tex2D::new(tw, th, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..th {
            let src_off = (oy + y) as usize * wu + ox as usize;
            let dst_off = (y * tw) as usize;
            out.data[dst_off..dst_off + tw as usize].copy_from_slice(&src.data[src_off..src_off + tw as usize]);
        }
        Some(out)
    }

    /// O(1) UV fingerprint (64 strided samples directly on raw Corner/Vertex UV0, zero full-mesh copy).
    fn uv_fingerprint(mesh: &Mesh) -> (usize, usize, u64) {
        let tc = mesh.geom.tri_count();
        let vc = mesh.geom.vertex_count();
        let raw_corner = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| !u.is_empty());
        let raw_vert = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).filter(|u| !u.is_empty());
        let sample_slice: &[[f32; 2]] = raw_corner.or(raw_vert).unwrap_or(&[]);
        let mut h_val: u64 = 0xcbf2_9ce4_8422_2325;
        h_val = (h_val ^ (sample_slice.len() as u64)).wrapping_mul(0x100_0000_01b3);
        h_val = (h_val ^ (if raw_corner.is_some() { 1u64 } else { 0u64 })).wrapping_mul(0x100_0000_01b3);
        if !sample_slice.is_empty() {
            let stride = (sample_slice.len() / 64).max(1);
            let mut idx = 0usize;
            while idx < sample_slice.len() {
                let u = sample_slice[idx];
                h_val = (h_val ^ (u[0].to_bits() as u64)).wrapping_mul(0x100_0000_01b3);
                h_val = (h_val ^ (u[1].to_bits() as u64)).wrapping_mul(0x100_0000_01b3);
                idx += stride;
            }
            let last = sample_slice[sample_slice.len() - 1];
            h_val = (h_val ^ (last[0].to_bits() as u64)).wrapping_mul(0x100_0000_01b3);
            h_val = (h_val ^ (last[1].to_bits() as u64)).wrapping_mul(0x100_0000_01b3);
        }
        (vc, tc, h_val)
    }

    /// Lazily caches expanded per-triangle UVs ONLY for meshes whose Corner UV0 is HalfEdge-indexed (`len != tc * 3`).
    fn ensure_cached_tri_uvs(&mut self, mesh: &Mesh) {
        let tc = mesh.geom.tri_count();
        if tc == 0 {
            self.cached_tri_uvs.clear();
            self.cached_tri_uvs_key = (0, 0, 0);
            return;
        }
        let raw_corner = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| !u.is_empty());
        let needs_expand = raw_corner.is_some_and(|u| u.len() != tc * 3);
        if !needs_expand {
            if !self.cached_tri_uvs.is_empty() {
                self.cached_tri_uvs.clear();
                self.cached_tri_uvs_key = (0, 0, 0);
            }
            return;
        }
        let key = Self::uv_fingerprint(mesh);
        if self.cached_tri_uvs_key == key && self.cached_tri_uvs.len() == tc * 3 {
            return;
        }
        self.cached_tri_uvs = mesh.extract_triangle_uvs();
        self.cached_tri_uvs_key = key;
    }

    /// Builds and caches a 6-pixel outward UV seam gutter source map for `mesh` so every UV island
    /// border texel copies exact composited PBR channels into its adjacent gutter (zero white seam lines).
    pub fn sync_uv_gutter(&mut self, mesh: &Mesh) {
        let tc = mesh.geom.tri_count();
        let vc = mesh.geom.vertex_count();
        if tc == 0 || vc == 0 {
            return;
        }
        let key = Self::uv_fingerprint(mesh);
        let total = (self.width as usize) * (self.height as usize);
        if self.uv_gutter_key == key && self.uv_gutter_source.len() == total {
            self.ensure_cached_tri_uvs(mesh);
            return;
        }
        self.ensure_cached_tri_uvs(mesh);
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let cached_opt = (self.cached_tri_uvs.len() == tc * 3).then_some(self.cached_tri_uvs.as_slice());
        let uv_slice = corner_uvs.or(cached_opt);
        self.uv_gutter_key = key;
        let w = self.width;
        let h = self.height;
        let cols = self.udim_cols.max(1);
        let rows = self.udim_rows.max(1);
        let tile_w = self.tile_width() as i32;
        let tile_h = self.tile_height() as i32;
        let wu = w as usize;
        let hu = h as usize;

        let mut inside = vec![0u8; total];
        let mut strict_inside = vec![0u8; total];
        let g = &mesh.geom;
        // Track undirected 3D edges -> first triangle's UV edge & inward normal to detect all 3D UV seams!
        #[derive(Clone, Copy)]
        struct SeamEdgeHalf {
            p0: [f32; 2],
            p1: [f32; 2],
            opp: [f32; 2],
            dir: [f32; 2],
            inward: [f32; 2],
        }
        let track_seams = self.seam_blend_px > 0 || tc <= 65_536;
        let mut edge_map: HashMap<(u32, u32), SeamEdgeHalf> = if track_seams {
            HashMap::with_capacity(tc * 2)
        } else {
            HashMap::new()
        };
        let mut seam_pairs: Vec<UvSeamPair> = Vec::new();

        if !track_seams && tc >= 16_384 {
            let inside_p = inside.as_mut_ptr() as usize;
            let strict_p = strict_inside.as_mut_ptr() as usize;
            parallel_for(tc, 4096, |start, end| unsafe {
                let ins_ptr = inside_p as *mut u8;
                let str_ptr = strict_p as *mut u8;
                for t in start..end {
                    let tb = t * 3;
                    let uvs = if let Some(cu) = uv_slice {
                        [cu[tb], cu[tb + 1], cu[tb + 2]]
                    } else if let Some(vu) = vert_uvs {
                        let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
                        if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                        [vu[a], vu[b], vu[c]]
                    } else {
                        continue;
                    };
                    let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, cols, rows);
                    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
                    if denom.abs() < 1e-8 { continue; }
                    let inv_d = 1.0 / denom;
                    let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(0, w as i32 - 1) as u32;
                    let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(0, w as i32 - 1) as u32;
                    let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(0, h as i32 - 1) as u32;
                    let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(0, h as i32 - 1) as u32;
                    let dl0_dx = (p1[1] - p2[1]) * inv_d;
                    let dl1_dx = (p2[1] - p0[1]) * inv_d;
                    let dl0_dy = (p2[0] - p1[0]) * inv_d;
                    let dl1_dy = (p0[0] - p2[0]) * inv_d;
                    let dl2_dx = -(dl0_dx + dl1_dx);
                    let dl2_dy = -(dl0_dy + dl1_dy);
                    let pad0 = 0.75 * (dl0_dx.abs() + dl0_dy.abs());
                    let pad1 = 0.75 * (dl1_dx.abs() + dl1_dy.abs());
                    let pad2 = 0.75 * (dl2_dx.abs() + dl2_dy.abs());
                    let fx0 = x0 as f32 + 0.5;
                    let mut hit_strict = false;
                    for py in y0..=y1 {
                        let fy = py as f32 + 0.5;
                        let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                        let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                        let row = py as usize * wu;
                        for px in x0..=x1 {
                            let l2 = 1.0 - l0 - l1;
                            if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                                *str_ptr.add(row + px as usize) = 1;
                                *ins_ptr.add(row + px as usize) = 1;
                                hit_strict = true;
                            } else if l0 >= -pad0 && l1 >= -pad1 && l2 >= -pad2 {
                                *ins_ptr.add(row + px as usize) = 1;
                            }
                            l0 += dl0_dx;
                            l1 += dl1_dx;
                        }
                    }
                    if !hit_strict {
                        let cx = (((p0[0] + p1[0] + p2[0]) * (1.0 / 3.0)).floor() as i32).clamp(0, w as i32 - 1) as usize;
                        let cy = (((p0[1] + p1[1] + p2[1]) * (1.0 / 3.0)).floor() as i32).clamp(0, h as i32 - 1) as usize;
                        *str_ptr.add(cy * wu + cx) = 1;
                        *ins_ptr.add(cy * wu + cx) = 1;
                    }
                }
            });
        } else {
        for t in 0..tc {
            let tb = t * 3;
            let uvs = if let Some(cu) = uv_slice {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
                if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                [vu[a], vu[b], vu[c]]
            } else {
                continue;
            };
            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, cols, rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if denom.abs() < 1e-8 { continue; }
            let inv_d = 1.0 / denom;
            let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(0, w as i32 - 1) as u32;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(0, w as i32 - 1) as u32;
            let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(0, h as i32 - 1) as u32;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(0, h as i32 - 1) as u32;
            let dl0_dx = (p1[1] - p2[1]) * inv_d;
            let dl1_dx = (p2[1] - p0[1]) * inv_d;
            let dl0_dy = (p2[0] - p1[0]) * inv_d;
            let dl1_dy = (p0[0] - p2[0]) * inv_d;
            let dl2_dx = -(dl0_dx + dl1_dx);
            let dl2_dy = -(dl0_dy + dl1_dy);
            let pad0 = 0.75 * (dl0_dx.abs() + dl0_dy.abs());
            let pad1 = 0.75 * (dl1_dx.abs() + dl1_dy.abs());
            let pad2 = 0.75 * (dl2_dx.abs() + dl2_dy.abs());
            let fx0 = x0 as f32 + 0.5;
            let mut hit_strict = false;
            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                let row = py as usize * wu;
                for px in x0..=x1 {
                    let l2 = 1.0 - l0 - l1;
                    if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                        strict_inside[row + px as usize] = 1;
                        inside[row + px as usize] = 1;
                        hit_strict = true;
                    } else if l0 >= -pad0 && l1 >= -pad1 && l2 >= -pad2 {
                        inside[row + px as usize] = 1;
                    }
                    l0 += dl0_dx;
                    l1 += dl1_dx;
                }
            }
            if !hit_strict {
                let cx = (((p0[0] + p1[0] + p2[0]) * (1.0 / 3.0)).floor() as i32).clamp(0, w as i32 - 1) as usize;
                let cy = (((p0[1] + p1[1] + p2[1]) * (1.0 / 3.0)).floor() as i32).clamp(0, h as i32 - 1) as usize;
                strict_inside[cy * wu + cx] = 1;
                inside[cy * wu + cx] = 1;
            }

            // Record 3D seam edge pairings (catches both intra-tile UV seams AND cross-UDIM-tile seams!).
            let verts = [g.tri_indices[tb], g.tri_indices[tb + 1], g.tri_indices[tb + 2]];
            let pts = [p0, p1, p2];
            for e in 0..3 {
                let e1 = (e + 1) % 3;
                let opp = (e + 2) % 3;
                let (va, vb) = (verts[e], verts[e1]);
                let (ep0, ep1) = if va < vb { (pts[e], pts[e1]) } else { (pts[e1], pts[e]) };
                let key = if va < vb { (va, vb) } else { (vb, va) };
                let edx = ep1[0] - ep0[0];
                let edy = ep1[1] - ep0[1];
                let elen = (edx * edx + edy * edy).sqrt().max(1e-5);
                let mut nrm = [-edy / elen, edx / elen];
                let mid = [(ep0[0] + ep1[0]) * 0.5, (ep0[1] + ep1[1]) * 0.5];
                let to_opp = [pts[opp][0] - mid[0], pts[opp][1] - mid[1]];
                if nrm[0] * to_opp[0] + nrm[1] * to_opp[1] < 0.0 {
                    nrm = [-nrm[0], -nrm[1]];
                }
                let half = SeamEdgeHalf {
                    p0: ep0,
                    p1: ep1,
                    opp: pts[opp],
                    dir: [edx / elen, edy / elen],
                    inward: nrm,
                };
                if let Some(other) = edge_map.remove(&key) {
                    let diff0 = (other.p0[0] - half.p0[0]).abs() + (other.p0[1] - half.p0[1]).abs();
                    let diff1 = (other.p1[0] - half.p1[0]).abs() + (other.p1[1] - half.p1[1]).abs();
                    if diff0 > 0.75 || diff1 > 0.75 {
                        let len_a = ((other.p1[0] - other.p0[0]).hypot(other.p1[1] - other.p0[1])).max(1.0);
                        let len_b = ((half.p1[0] - half.p0[0]).hypot(half.p1[1] - half.p0[1])).max(1.0);
                        let steps = (len_a.max(len_b).ceil() as usize).clamp(1, 512);
                        let cen_a = [
                            (other.p0[0] + other.p1[0] + other.opp[0]) * (1.0 / 3.0),
                            (other.p0[1] + other.p1[1] + other.opp[1]) * (1.0 / 3.0),
                        ];
                        let cen_b = [
                            (half.p0[0] + half.p1[0] + half.opp[0]) * (1.0 / 3.0),
                            (half.p0[1] + half.p1[1] + half.opp[1]) * (1.0 / 3.0),
                        ];
                        for s in 0..steps {
                            let frac = (s as f32 + 0.5) / steps as f32;
                            let ea = [
                                other.p0[0] + (other.p1[0] - other.p0[0]) * frac,
                                other.p0[1] + (other.p1[1] - other.p0[1]) * frac,
                            ];
                            let eb = [
                                half.p0[0] + (half.p1[0] - half.p0[0]) * frac,
                                half.p0[1] + (half.p1[1] - half.p0[1]) * frac,
                            ];
                            let da = [cen_a[0] - ea[0], cen_a[1] - ea[1]];
                            let da_len = da[0].hypot(da[1]).max(1e-5);
                            let step_a = da_len.min(0.6);
                            let db = [cen_b[0] - eb[0], cen_b[1] - eb[1]];
                            let db_len = db[0].hypot(db[1]).max(1e-5);
                            let step_b = db_len.min(0.6);
                            let ax = ((ea[0] + da[0] / da_len * step_a).floor() as i32).clamp(0, w as i32 - 1) as usize;
                            let ay = ((ea[1] + da[1] / da_len * step_a).floor() as i32).clamp(0, h as i32 - 1) as usize;
                            let bx = ((eb[0] + db[0] / db_len * step_b).floor() as i32).clamp(0, w as i32 - 1) as usize;
                            let by = ((eb[1] + db[1] / db_len * step_b).floor() as i32).clamp(0, h as i32 - 1) as usize;
                            let idx_a = ay * wu + ax;
                            let idx_b = by * wu + bx;
                            if idx_a != idx_b && strict_inside[idx_a] != 0 && strict_inside[idx_b] != 0 {
                                seam_pairs.push(UvSeamPair {
                                    idx_a: idx_a as u32,
                                    idx_b: idx_b as u32,
                                    dir_a: other.dir,
                                    in_a: other.inward,
                                    dir_b: half.dir,
                                    in_b: half.inward,
                                });
                            }
                        }
                    }
                } else {
                    edge_map.insert(key, half);
                }
            }
        }
        }

        // 8-pass 8-connected BFS strictly from `strict_inside` UV island borders outward into EVERY
        // exterior/gutter pixel (strictly per UDIM tile!), so PolygonFill, Paint, and Mask never leak grey seams.
        let mut gutter_src = vec![u32::MAX; total];
        let mut frontier: Vec<u32> = Vec::new();
        let mut next_frontier: Vec<u32> = Vec::new();
        for py in 0..hu {
            let row = py * wu;
            let ty = (py as i32) / tile_h;
            for px in 0..wu {
                let idx = row + px;
                if strict_inside[idx] == 0 {
                    continue;
                }
                let tx = (px as i32) / tile_w;
                let mut has_gutter_nb = false;
                for dy in -1i32..=1 {
                    let ny = py as i32 + dy;
                    if ny < 0 || ny >= hu as i32 || (ny / tile_h) != ty { continue; }
                    let nrow = ny as usize * wu;
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 { continue; }
                        let nx = px as i32 + dx;
                        if nx < 0 || nx >= wu as i32 || (nx / tile_w) != tx { continue; }
                        if strict_inside[nrow + nx as usize] == 0 {
                            has_gutter_nb = true;
                            break;
                        }
                    }
                    if has_gutter_nb { break; }
                }
                if has_gutter_nb {
                    frontier.push(idx as u32);
                }
            }
        }
        for _pass in 0..8 {
            next_frontier.clear();
            for &cur in &frontier {
                let ci = cur as usize;
                let root_src = if strict_inside[ci] != 0 { cur } else { gutter_src[ci] };
                if root_src == u32::MAX {
                    continue;
                }
                let cx = (ci % wu) as i32;
                let cy = (ci / wu) as i32;
                let tx = cx / tile_w;
                let ty = cy / tile_h;
                // Prefer cardinal neighbors first (distance 1), then diagonals (distance sqrt(2)).
                const OFFSETS: [(i32, i32); 8] = [
                    (-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (1, -1), (-1, 1), (1, 1),
                ];
                for &(dx, dy) in &OFFSETS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    if nx < 0 || nx >= wu as i32 || ny < 0 || ny >= hu as i32 {
                        continue;
                    }
                    if (nx / tile_w) != tx || (ny / tile_h) != ty {
                        continue;
                    }
                    let ni = ny as usize * wu + nx as usize;
                    if strict_inside[ni] == 0 && gutter_src[ni] == u32::MAX {
                        gutter_src[ni] = root_src;
                        next_frontier.push(ni as u32);
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
        let tile_cols = self.dirty_tiles.cols as usize;
        let tile_rows = self.dirty_tiles.rows as usize;
        let mut tile_has_gutter = vec![0u8; tile_cols * tile_rows];
        let mut gutter_by_tile: Vec<Vec<(u32, u32)>> = vec![Vec::new(); tile_cols * tile_rows];
        for py in 0..hu {
            let row = py * wu;
            let ty_base = (py >> DIRTY_TILE_SHIFT) * tile_cols;
            for px in 0..wu {
                let dst = row + px;
                let src = gutter_src[dst];
                if src != u32::MAX {
                    let dt = ty_base + (px >> DIRTY_TILE_SHIFT);
                    tile_has_gutter[dt] = 1;
                    let s = src as usize;
                    let st = ((s / wu) >> DIRTY_TILE_SHIFT) * tile_cols + ((s % wu) >> DIRTY_TILE_SHIFT);
                    if dt < gutter_by_tile.len() {
                        gutter_by_tile[dt].push((dst as u32, src));
                    }
                    if st != dt && st < gutter_by_tile.len() {
                        gutter_by_tile[st].push((dst as u32, src));
                    }
                }
            }
        }
        let mut pairs_by_tile: Vec<Vec<u32>> = vec![Vec::new(); tile_cols * tile_rows];
        for (pi, pair) in seam_pairs.iter().enumerate() {
            let ia = pair.idx_a as usize;
            let ib = pair.idx_b as usize;
            let ta = ((ia / wu) >> DIRTY_TILE_SHIFT) * tile_cols + ((ia % wu) >> DIRTY_TILE_SHIFT);
            let tb = ((ib / wu) >> DIRTY_TILE_SHIFT) * tile_cols + ((ib % wu) >> DIRTY_TILE_SHIFT);
            if ta < pairs_by_tile.len() {
                pairs_by_tile[ta].push(pi as u32);
            }
            if tb != ta && tb < pairs_by_tile.len() {
                pairs_by_tile[tb].push(pi as u32);
            }
        }
        self.uv_inside_mask = inside;
        self.uv_strict_inside = strict_inside;
        self.uv_seam_pairs = seam_pairs;
        self.seam_pairs_by_tile = pairs_by_tile;
        self.tile_has_gutter = tile_has_gutter;
        self.gutter_by_tile = gutter_by_tile;
        self.uv_gutter_source = gutter_src;
    }

    /// Captures a structural snapshot of the entire layer/mask hierarchy onto the undo stack
    /// (used before adding/removing/reordering layers, adding/clearing/inverting masks, or applying filters).
    pub fn push_structural_undo_snapshot(&mut self) {
        const MAX_STRUCTURAL_UNDO: usize = 48;
        self.undo_stack.push(MaterialUndoPatch {
            layer_id: 0,
            is_mask: false,
            rect: [0, 0, 0, 0],
            prev_alpha: Vec::new(),
            prev_bc: Vec::new(),
            prev_mt: Vec::new(),
            prev_rg: Vec::new(),
            prev_ht: Vec::new(),
            prev_em: Vec::new(),
            prev_custom: BTreeMap::new(),
            sparse_entries: Vec::new(),
            snapshot_layers: Some((clone_layers_for_undo(&self.layers), self.next_id)),
            snapshot_dims: Some((self.width, self.height, self.udim_cols, self.udim_rows)),
        });
        if self.undo_stack.len() > MAX_STRUCTURAL_UNDO {
            let excess = self.undo_stack.len() - MAX_STRUCTURAL_UNDO;
            self.undo_stack.drain(0..excess);
        }
        self.redo_stack.clear();
    }

    /// Starts an atomic interactive paint or mask stroke on `layer_id` so every dab before `end_paint_stroke()`
    /// collapses into a single O(dirty) `MaterialUndoPatch`.
    pub fn begin_paint_stroke(&mut self, layer_id: u32) -> bool {
        if self.stroke_undo.is_some() {
            self.end_paint_stroke();
        }
        if self.get_layer_mut(layer_id).is_none() {
            return false;
        }
        let total_px = (self.width as usize) * (self.height as usize);
        let words = (total_px + 63) >> 6;
        self.stroke_anchors.clear();
        self.active_recorded_stroke = None;
        self.stroke_undo = Some(ActivePaintStrokeUndo {
            layer_id,
            is_mask: false,
            rect: None,
            touched: vec![0u64; words],
            entries: Vec::with_capacity(4096),
            mask_entries: Vec::new(),
            structural_snapshot: None,
        });
        true
    }

    /// Finalizes the active interactive paint or mask stroke into a single O(dirty) undo patch.
    pub fn end_paint_stroke(&mut self) -> bool {
        self.stroke_anchors.clear();
        if let Some(rec) = self.active_recorded_stroke.take() {
            if !self.replaying_strokes && !rec.dabs.is_empty() {
                self.recorded_strokes.push(rec);
            }
        }
        let Some(stroke) = self.stroke_undo.take() else { return false; };
        if let Some(snap) = stroke.structural_snapshot {
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: stroke.layer_id,
                is_mask: stroke.is_mask,
                rect: [0, 0, 0, 0],
                prev_alpha: Vec::new(),
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: Some(snap),
                snapshot_dims: Some((self.width, self.height, self.udim_cols, self.udim_rows)),
            });
            self.redo_stack.clear();
            return true;
        }
        let Some([x0, y0, x1, y1]) = stroke.rect else { return false; };
        if x0 >= x1 || y0 >= y1 {
            return false;
        }
        let wu = self.width as usize;
        let rw = (x1 - x0) as usize;
        if stroke.is_mask {
            if stroke.mask_entries.is_empty() {
                return false;
            }
            let Some(layer) = self.get_layer_mut(stroke.layer_id) else { return false; };
            let Some(bmp) = &layer.mask.bitmap else { return false; };
            let cap = ((x1 - x0) * (y1 - y0)) as usize;
            let mut prev_mask = Vec::with_capacity(cap);
            for y in y0..y1 {
                let row = y as usize * wu;
                for x in x0..x1 {
                    prev_mask.push(bmp.data[row + x as usize]);
                }
            }
            for (i, prev_v) in stroke.mask_entries {
                let x = (i % wu) as u32;
                let y = (i / wu) as u32;
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    prev_mask[(y - y0) as usize * rw + (x - x0) as usize] = prev_v;
                }
            }
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: stroke.layer_id,
                is_mask: true,
                rect: [x0, y0, x1, y1],
                prev_alpha: prev_mask,
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: None,
                snapshot_dims: None,
            });
            self.redo_stack.clear();
            return true;
        }
        if stroke.entries.is_empty() {
            return false;
        }
        let Some(layer) = self.get_layer_mut(stroke.layer_id) else { return false; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &layer.kind else { return false; };
        let cap = ((x1 - x0) * (y1 - y0)) as usize;
        if channels.custom.is_empty() && cap > 16_384 && cap > stroke.entries.len().saturating_mul(4) {
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: stroke.layer_id,
                is_mask: false,
                rect: [x0, y0, x1, y1],
                prev_alpha: Vec::new(),
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: stroke.entries,
                snapshot_layers: None,
                snapshot_dims: None,
            });
            self.redo_stack.clear();
            return true;
        }
        let has_em = !channels.emissive.data.is_empty();
        let (mut ppa, mut pbc, mut pmt, mut prg, mut pht, mut pem) = (
            Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap),
            Vec::with_capacity(cap), Vec::with_capacity(cap),
            if has_em { Vec::with_capacity(cap) } else { Vec::new() },
        );
        let mut p_custom: BTreeMap<String, Vec<[f32; 4]>> = BTreeMap::new();
        for (cname, ctex) in &channels.custom {
            let mut v = Vec::with_capacity(cap);
            for y in y0..y1 {
                let row = y as usize * wu;
                for x in x0..x1 {
                    v.push(ctex.data[row + x as usize]);
                }
            }
            p_custom.insert(cname.clone(), v);
        }
        for y in y0..y1 {
            let row = y as usize * wu;
            for x in x0..x1 {
                let i = row + x as usize;
                ppa.push(paint_alpha.data[i]);
                pbc.push(channels.base_color.data[i]);
                pmt.push(channels.metallic.data[i]);
                prg.push(channels.roughness.data[i]);
                pht.push(channels.height.data[i]);
                if has_em {
                    pem.push(channels.emissive.data[i]);
                }
            }
        }
        for (i, (pa, bc, mt, rg, ht, em)) in stroke.entries {
            let x = (i % wu) as u32;
            let y = (i / wu) as u32;
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                let dst = (y - y0) as usize * rw + (x - x0) as usize;
                ppa[dst] = pa;
                pbc[dst] = bc;
                pmt[dst] = mt;
                prg[dst] = rg;
                pht[dst] = ht;
                if has_em {
                    pem[dst] = em;
                }
            }
        }
        self.undo_stack.push(MaterialUndoPatch {
            layer_id: stroke.layer_id,
            is_mask: false,
            rect: [x0, y0, x1, y1],
            prev_alpha: ppa,
            prev_bc: pbc,
            prev_mt: pmt,
            prev_rg: prg,
            prev_ht: pht,
            prev_em: pem,
            prev_custom: p_custom,
            sparse_entries: Vec::new(),
            snapshot_layers: None,
            snapshot_dims: None,
        });
        self.redo_stack.clear();
        true
    }

    /// Evaluates any pending dirty region and packs ONLY the changed sub-rect directly into caller-owned
    /// top-down `0xAARRGGBB` BaseColor (sRGB), AORM (linear AO/Roughness/Metallic), and optional Normal + Emissive
    /// buffers with zero heap allocations. Returns the flipped top-down dirty rect `[x, y, width, height]`.
    pub fn pack_dirty_pbr_argb_flipped(
        &mut self,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        mut out_normal: Option<&mut [u32]>,
        mut out_emissive: Option<&mut [u32]>,
        full_repack: bool,
    ) -> [u32; 4] {
        let w = self.width;
        let h = self.height;
        let needed = (w as usize) * (h as usize);
        if out_base.len() < needed || out_aorm.len() < needed {
            return [0, 0, 0, 0];
        }
        if let Some(n) = out_normal.as_deref() {
            if n.len() < needed { return [0, 0, 0, 0]; }
        }
        if let Some(e) = out_emissive.as_deref() {
            if e.len() < needed { return [0, 0, 0, 0]; }
        }
        if self.dirty_rect.is_some() || !self.dirty_tiles.is_empty() {
            self.evaluate_dirty();
        }
        let [x0, y0, x1, y1] = if full_repack {
            self.last_eval_rect = None;
            self.last_eval_tiles.clear();
            self.last_eval_channels = 0;
            [0, 0, w, h]
        } else {
            let Some(r) = self.last_eval_rect.take() else {
                return [0, 0, 0, 0];
            };
            self.last_eval_tiles.clear();
            self.last_eval_channels = 0;
            r
        };
        let x0 = x0.min(w);
        let y0 = y0.min(h);
        let x1 = x1.min(w);
        let y1 = y1.min(h);
        if x0 >= x1 || y0 >= y1 {
            return [0, 0, 0, 0];
        }
        let wu = w as usize;
        let bc_data = &self.composite.base_color.data;
        let ao_data = &self.composite.ao.data;
        let rg_data = &self.composite.roughness.data;
        let mt_data = &self.composite.metallic.data;
        let ht_data = &self.composite.height.data;
        let nrm_data = &self.composite.normal.data;
        let em_data = &self.composite.emissive.data;
        let srgb_lut = linear_to_srgb_lut();
        let rows = (y1 - y0) as usize;
        let dirty_px = rows * (x1 - x0) as usize;
        let base_p = out_base.as_mut_ptr() as usize;
        let aorm_p = out_aorm.as_mut_ptr() as usize;
        let nrm_p = out_normal.as_deref_mut().map_or(0usize, |s| s.as_mut_ptr() as usize);
        let em_p = out_emissive.as_deref_mut().map_or(0usize, |s| s.as_mut_ptr() as usize);
        let pack_rows = |r0: usize, r1: usize| unsafe {
            let db = base_p as *mut u32;
            let da = aorm_p as *mut u32;
            let dn = nrm_p as *mut u32;
            let de = em_p as *mut u32;
            for ry in r0..r1 {
                let y = y0 + ry as u32;
                let src_row = y as usize * wu;
                let dst_row = (h - 1 - y) as usize * wu;
                for x in x0..x1 {
                    let xu = x as usize;
                    let si = src_row + xu;
                    let di = dst_row + xu;
                    let bc = bc_data[si];
                    let r = linear_to_srgb_lut_u8(srgb_lut, bc[0]);
                    let g = linear_to_srgb_lut_u8(srgb_lut, bc[1]);
                    let b = linear_to_srgb_lut_u8(srgb_lut, bc[2]);
                    *db.add(di) = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                    let ao = linear_to_u8(ao_data[si][0]);
                    let rg = linear_to_u8(rg_data[si][0]);
                    let mt = linear_to_u8(mt_data[si][0]);
                    let ht = linear_to_u8(ht_data[si][0]);
                    *da.add(di) = (ht << 24) | (ao << 16) | (rg << 8) | mt;
                    if !dn.is_null() {
                        let n = nrm_data[si];
                        let nx = linear_to_u8(n[0]);
                        // Invert green channel when flipping V top-down so tangent bitangent matches `uv.y = 1 - v`.
                        let ny = linear_to_u8(1.0 - n[1]);
                        let nz = linear_to_u8(n[2]);
                        *dn.add(di) = 0xFF00_0000 | (nx << 16) | (ny << 8) | nz;
                    }
                    if !de.is_null() {
                        let em = em_data[si];
                        let er = linear_to_srgb_lut_u8(srgb_lut, em[0]);
                        let eg = linear_to_srgb_lut_u8(srgb_lut, em[1]);
                        let eb = linear_to_srgb_lut_u8(srgb_lut, em[2]);
                        *de.add(di) = 0xFF00_0000 | (er << 16) | (eg << 8) | eb;
                    }
                }
            }
        };
        if dirty_px >= 2_048 {
            parallel_for(rows, 8, pack_rows);
        } else {
            pack_rows(0, rows);
        }
        [x0, h - y1, x1 - x0, y1 - y0]
    }

    pub fn pack_dirty_base_aorm_argb_flipped(
        &mut self,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        full_repack: bool,
    ) -> [u32; 4] {
        self.pack_dirty_pbr_argb_flipped(out_base, out_aorm, None, None, full_repack)
    }

    /// Sparse-tile selective-channel packer: evaluates pending dirty tiles, packs ONLY the merged
    /// dirty 64×64 tile rects and ONLY the channels in `last_eval_channels` (skipping untouched Normal,
    /// Emissive, or AORM!), writes flipped top-down `[x, y, w, h]` rects into `out_rects`, and returns
    /// `(rect_count, packed_channel_mask)`.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_dirty_pbr_tiles_argb_flipped(
        &mut self,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        mut out_normal: Option<&mut [u32]>,
        mut out_emissive: Option<&mut [u32]>,
        out_rects: &mut [[u32; 4]],
        full_repack: bool,
    ) -> (u32, u32) {
        let w = self.width;
        let h = self.height;
        let needed = (w as usize) * (h as usize);
        if out_base.len() < needed || out_aorm.len() < needed || out_rects.is_empty() {
            return (0, 0);
        }
        if let Some(n) = out_normal.as_deref() {
            if n.len() < needed { return (0, 0); }
        }
        if let Some(e) = out_emissive.as_deref() {
            if e.len() < needed { return (0, 0); }
        }
        if self.dirty_rect.is_some() || !self.dirty_tiles.is_empty() {
            self.evaluate_dirty();
        }
        let mut rects: Vec<[u32; 4]> = Vec::new();
        let ch_mask = if full_repack {
            self.last_eval_tiles.clear();
            self.last_eval_rect = None;
            self.last_eval_channels = 0;
            rects.push([0, 0, w, h]);
            PACK_CH_ALL
        } else {
            if self.last_eval_tiles.is_empty() {
                self.last_eval_rect = None;
                self.last_eval_channels = 0;
                return (0, 0);
            }
            self.last_eval_tiles.collect_merged_rects(&mut rects);
            let m = if self.last_eval_channels == 0 { PACK_CH_ALL } else { self.last_eval_channels };
            self.last_eval_tiles.clear();
            self.last_eval_rect = None;
            self.last_eval_channels = 0;
            m
        };
        if rects.is_empty() {
            return (0, 0);
        }
        // If merged strip count exceeds caller buffer capacity, collapse to bounding box safely.
        if rects.len() > out_rects.len() {
            let mut bx0 = w;
            let mut by0 = h;
            let mut bx1 = 0u32;
            let mut by1 = 0u32;
            for &[rx0, ry0, rx1, ry1] in &rects {
                bx0 = bx0.min(rx0);
                by0 = by0.min(ry0);
                bx1 = bx1.max(rx1);
                by1 = by1.max(ry1);
            }
            rects.clear();
            rects.push([bx0, by0, bx1, by1]);
        }

        let pack_base = (ch_mask & PACK_CH_BASE) != 0;
        let pack_nrm = (ch_mask & PACK_CH_NORMAL) != 0 && out_normal.is_some();
        let pack_aorm = (ch_mask & (PACK_CH_AORM | PACK_CH_NORMAL)) != 0;
        let pack_em = (ch_mask & PACK_CH_EMISSIVE) != 0 && out_emissive.is_some();
        let out_ch_mask = if pack_aorm { ch_mask | PACK_CH_AORM } else { ch_mask };

        let wu = w as usize;
        let bc_data = &self.composite.base_color.data;
        let ao_data = &self.composite.ao.data;
        let rg_data = &self.composite.roughness.data;
        let mt_data = &self.composite.metallic.data;
        let ht_data = &self.composite.height.data;
        let nrm_data = &self.composite.normal.data;
        let em_data = &self.composite.emissive.data;
        let srgb_lut = linear_to_srgb_lut();
        let bc_src_p = bc_data.as_ptr() as usize;
        let ao_src_p = ao_data.as_ptr() as usize;
        let rg_src_p = rg_data.as_ptr() as usize;
        let mt_src_p = mt_data.as_ptr() as usize;
        let ht_src_p = ht_data.as_ptr() as usize;
        let nr_src_p = nrm_data.as_ptr() as usize;
        let em_src_p = em_data.as_ptr() as usize;
        let base_p = if pack_base { out_base.as_mut_ptr() as usize } else { 0usize };
        let aorm_p = if pack_aorm { out_aorm.as_mut_ptr() as usize } else { 0usize };
        let nrm_p = if pack_nrm { out_normal.as_deref_mut().map_or(0usize, |s| s.as_mut_ptr() as usize) } else { 0usize };
        let em_p = if pack_em { out_emissive.as_deref_mut().map_or(0usize, |s| s.as_mut_ptr() as usize) } else { 0usize };

        let pack_row = |y: u32, x0: u32, x1: u32| unsafe {
            let sbc = bc_src_p as *const [f32; 4];
            let sao = ao_src_p as *const [f32; 4];
            let srg = rg_src_p as *const [f32; 4];
            let smt = mt_src_p as *const [f32; 4];
            let sht = ht_src_p as *const [f32; 4];
            let snr = nr_src_p as *const [f32; 4];
            let sem = em_src_p as *const [f32; 4];
            let db = base_p as *mut u32;
            let da = aorm_p as *mut u32;
            let dn = nrm_p as *mut u32;
            let de = em_p as *mut u32;
            let src_row = y as usize * wu;
            let dst_row = (h - 1 - y) as usize * wu;
            if pack_base && !pack_aorm && !pack_nrm && !pack_em {
                for x in (x0 as usize)..(x1 as usize) {
                    let bc = *sbc.add(src_row + x);
                    let r = linear_to_srgb_lut_u8(srgb_lut, bc[0]);
                    let g = linear_to_srgb_lut_u8(srgb_lut, bc[1]);
                    let b = linear_to_srgb_lut_u8(srgb_lut, bc[2]);
                    let a = linear_to_u8(bc[3]);
                    *db.add(dst_row + x) = (a << 24) | (r << 16) | (g << 8) | b;
                }
            } else if pack_base && pack_aorm && pack_nrm && !pack_em {
                for x in (x0 as usize)..(x1 as usize) {
                    let si = src_row + x;
                    let di = dst_row + x;
                    let bc = *sbc.add(si);
                    *db.add(di) = (linear_to_u8(bc[3]) << 24)
                        | (linear_to_srgb_lut_u8(srgb_lut, bc[0]) << 16)
                        | (linear_to_srgb_lut_u8(srgb_lut, bc[1]) << 8)
                        | linear_to_srgb_lut_u8(srgb_lut, bc[2]);
                    *da.add(di) = (linear_to_u8((*sht.add(si))[0]) << 24)
                        | (linear_to_u8((*sao.add(si))[0]) << 16)
                        | (linear_to_u8((*srg.add(si))[0]) << 8)
                        | linear_to_u8((*smt.add(si))[0]);
                    let n = *snr.add(si);
                    *dn.add(di) = 0xFF00_0000
                        | (linear_to_u8(n[0]) << 16)
                        | (linear_to_u8(1.0 - n[1]) << 8)
                        | linear_to_u8(n[2]);
                }
            } else {
                for x in (x0 as usize)..(x1 as usize) {
                    let si = src_row + x;
                    let di = dst_row + x;
                    if !db.is_null() {
                        let bc = *sbc.add(si);
                        *db.add(di) = (linear_to_u8(bc[3]) << 24)
                            | (linear_to_srgb_lut_u8(srgb_lut, bc[0]) << 16)
                            | (linear_to_srgb_lut_u8(srgb_lut, bc[1]) << 8)
                            | linear_to_srgb_lut_u8(srgb_lut, bc[2]);
                    }
                    if !da.is_null() {
                        *da.add(di) = (linear_to_u8((*sht.add(si))[0]) << 24)
                            | (linear_to_u8((*sao.add(si))[0]) << 16)
                            | (linear_to_u8((*srg.add(si))[0]) << 8)
                            | linear_to_u8((*smt.add(si))[0]);
                    }
                    if !dn.is_null() {
                        let n = *snr.add(si);
                        *dn.add(di) = 0xFF00_0000
                            | (linear_to_u8(n[0]) << 16)
                            | (linear_to_u8(1.0 - n[1]) << 8)
                            | linear_to_u8(n[2]);
                    }
                    if !de.is_null() {
                        let em = *sem.add(si);
                        *de.add(di) = 0xFF00_0000
                            | (linear_to_srgb_lut_u8(srgb_lut, em[0]) << 16)
                            | (linear_to_srgb_lut_u8(srgb_lut, em[1]) << 8)
                            | linear_to_srgb_lut_u8(srgb_lut, em[2]);
                    }
                }
            }
        };

        let mut total_rows = 0usize;
        let mut total_px = 0usize;
        let mut prefix: Vec<(usize, usize, [u32; 4])> = Vec::with_capacity(rects.len());
        for (ri, &[x0, y0, x1, y1]) in rects.iter().enumerate() {
            let rows = (y1 - y0) as usize;
            total_px += rows * (x1 - x0) as usize;
            prefix.push((total_rows, total_rows + rows, [x0, y0, x1, y1]));
            total_rows += rows;
            out_rects[ri] = [x0, h - y1, x1 - x0, y1 - y0];
        }
        if total_px >= 4_096 {
            parallel_for(total_rows, 8, |g0, g1| {
                for &(s, e, r) in &prefix {
                    let lo = g0.max(s);
                    let hi = g1.min(e);
                    if lo < hi {
                        for gi in lo..hi {
                            pack_row(r[1] + (gi - s) as u32, r[0], r[2]);
                        }
                    }
                }
            });
        } else {
            for &(_, _, r) in &prefix {
                for y in r[1]..r[3] {
                    pack_row(y, r[0], r[2]);
                }
            }
        }
        (rects.len() as u32, out_ch_mask)
    }

    /// Packs registered OpenPBR secondary-lobe custom channels (`Coat`, `Coat Roughness`, `Sheen`/`Fuzz`, `Subsurface`)
    /// into a Y-flipped ARGB `u32` buffer (`A=subsurface, R=coat_weight, G=coat_roughness, B=fuzz_weight`) over `rects`,
    /// and optionally writes `Opacity` into `out_base`'s alpha byte. Returns `false` in O(1) when no OpenPBR lobe
    /// custom channels are registered on this stack.
    pub fn pack_openpbr_lobes_argb_flipped(
        &self,
        out_openpbr: &mut [u32],
        mut out_base: Option<&mut [u32]>,
        rects: &[[u32; 4]],
    ) -> bool {
        let find = |names: &[&str]| -> Option<&[ [f32; 4] ]> {
            self.composite.custom.iter().find_map(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                if names.iter().any(|&n| kl == n) { Some(v.data.as_slice()) } else { None }
            })
        };
        let coat = find(&["coat", "clearcoat"]);
        let coat_r = find(&["coat_roughness", "coat roughness", "clearcoat_roughness"]);
        let fuzz = find(&["sheen", "fuzz"]);
        let sss = find(&["subsurface"]);
        let opacity = find(&["opacity"]);
        if coat.is_none() && coat_r.is_none() && fuzz.is_none() && sss.is_none() && opacity.is_none() {
            return false;
        }
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let needed = wu * (h as usize);
        if out_openpbr.len() < needed {
            return false;
        }
        let has_lobes = coat.is_some() || coat_r.is_some() || fuzz.is_some() || sss.is_some();
        for &[rx0, ry0, rx1, ry1] in rects {
            let x0 = rx0.min(w) as usize;
            let x1 = rx1.min(w) as usize;
            let y0 = ry0.min(h);
            let y1 = ry1.min(h);
            for y in y0..y1 {
                let src_row = (y as usize) * wu;
                let dst_row = ((h - 1 - y) as usize) * wu;
                for x in x0..x1 {
                    let si = src_row + x;
                    let di = dst_row + x;
                    if has_lobes {
                        let cw = coat.map_or(0u32, |d| linear_to_u8(d[si][0]));
                        let cr = coat_r.map_or(26u32, |d| linear_to_u8(d[si][0])); // default 0.10
                        let fw = fuzz.map_or(0u32, |d| linear_to_u8(d[si][0]));
                        let sw = sss.map_or(0u32, |d| linear_to_u8(d[si][0]));
                        out_openpbr[di] = (sw << 24) | (cw << 16) | (cr << 8) | fw;
                    }
                    if let (Some(op_d), Some(base_s)) = (opacity, out_base.as_deref_mut()) {
                        if di < base_s.len() {
                            let a = linear_to_u8(op_d[si][0]);
                            base_s[di] = (a << 24) | (base_s[di] & 0x00FF_FFFF);
                        }
                    }
                }
            }
        }
        has_lobes
    }

    /// Packs any named custom channel (`self.composite.custom`, case-insensitive) into flipped top-down
    /// ARGB `u32` pixels (`0xFF_RR_GG_BB`) for direct viewport solo inspection.
    pub fn pack_custom_channel_argb_flipped(&self, name: &str, out_argb: &mut [u32]) -> bool {
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let needed = wu * (h as usize);
        if needed == 0 || out_argb.len() < needed {
            return false;
        }
        let target = name.trim();
        let tex = self.composite.custom.get(target).or_else(|| {
            self.composite.custom.iter().find_map(|(k, v)| k.eq_ignore_ascii_case(target).then_some(v))
        });
        let Some(tex) = tex else {
            return false;
        };
        if tex.data.len() < needed {
            return false;
        }
        let src_data = &tex.data;
        let dst_p = out_argb.as_mut_ptr() as usize;
        let pack_rows = |r0: usize, r1: usize| unsafe {
            let dst = dst_p as *mut u32;
            for y in r0..r1 {
                let src_row = y * wu;
                let dst_row = ((h as usize) - 1 - y) * wu;
                for x in 0..wu {
                    let px = src_data[src_row + x];
                    let r = linear_to_u8(px[0]);
                    let g = linear_to_u8(px[1]);
                    let b = linear_to_u8(px[2]);
                    *dst.add(dst_row + x) = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
            }
        };
        if needed >= 4_096 {
            parallel_for(h as usize, 8, pack_rows);
        } else {
            pack_rows(0, h as usize);
        }
        true
    }

    /// Creates a stack configured for explicit bit depth (`U16Unorm`, `F16Half`, `F32Float`, etc.) and color space (`AcesCg`, etc.).
    pub fn new_with_color(width: u32, height: u32, color_depth: ColorDepth, color_space: ColorSpace) -> Self {
        let mut s = Self::new(width, height);
        s.color_depth = color_depth;
        s.color_space = color_space;
        s.hdr_unclamped = color_depth.is_hdr();
        s
    }

    /// Registers a named **Custom Channel** (e.g. `"subsurface"`, `"coat"`, `"sheen"`, `"opacity"`, `"user0"`),
    /// allocating backing textures on `composite` and all existing `Paint` layers!
    pub fn register_custom_channel(
        &mut self,
        name: impl Into<String>,
        default_value: [f32; 4],
        color_depth: ColorDepth,
        color_space: ColorSpace,
        hdr_unclamped: bool,
    ) {
        let cname = name.into();
        let w = self.width;
        let h = self.height;
        self.custom_channels.insert(
            cname.clone(),
            CustomChannelSpec {
                name: cname.clone(),
                default_value,
                color_depth,
                color_space,
                hdr_unclamped,
            },
        );
        self.composite.custom.entry(cname.clone()).or_insert_with(|| Tex2D::new(w, h, default_value));
        fn init_layers(list: &mut [MaterialLayer], cname: &str, def: [f32; 4], w: u32, h: u32) {
            for l in list.iter_mut() {
                match &mut l.kind {
                    MaterialLayerKind::Paint { channels, .. } => {
                        std::sync::Arc::make_mut(channels)
                            .custom
                            .entry(cname.to_string())
                            .or_insert_with(|| Tex2D::new(w, h, [def[0], def[1], def[2], 0.0]));
                    }
                    MaterialLayerKind::Group { children, .. } => init_layers(children, cname, def, w, h),
                    _ => {}
                }
            }
        }
        init_layers(&mut self.layers, &cname, default_value, w, h);
        self.invalidate_layer_caches();
    }

    /// Updates uniform PBR values on an existing `Fill` layer (BaseColor, Metallic, Roughness, Height, Emissive).
    #[allow(clippy::too_many_arguments)]
    pub fn set_fill_values(
        &mut self,
        layer_id: u32,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
        height: f32,
        emissive: [f32; 3],
    ) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false; };
        if let MaterialLayerKind::Fill {
            base_color: bc,
            metallic: mt,
            roughness: rg,
            height: ht,
            emissive: em,
            ..
        } = &mut layer.kind
        {
            *bc = base_color;
            *mt = metallic;
            *rg = roughness;
            *ht = height;
            *em = emissive;
            layer.cache_dirty = true;
            self.mark_full_dirty();
            true
        } else {
            false
        }
    }

    /// Assigns (or clears when `None`) a full evaluated multi-channel PBR texture set onto a `Fill` layer.
    pub fn set_fill_pbr_maps(&mut self, layer_id: u32, pbr_maps: Option<PbrTextureSet>) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false; };
        if let MaterialLayerKind::Fill { maps, .. } = &mut layer.kind {
            *maps = pbr_maps.map(std::sync::Arc::new);
            layer.cache_dirty = true;
            self.mark_full_dirty();
            true
        } else {
            false
        }
    }

    /// Paints a 3D brush dab onto a `Paint` layer by sampling a full multi-channel PBR material (`maps`)
    /// at each affected texel's tiled UV, with configurable mirror symmetry origin and radial symmetry.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_material_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        center: [f32; 3],
        brush: MultiChannelBrush,
        maps: Option<&PbrTextureSet>,
        tiling: f32,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
        eraser: bool,
    ) -> u32 {
        self.sync_uv_gutter(mesh);
        if !self.replaying_strokes {
            if let Some(rec) = &mut self.active_recorded_stroke {
                if rec.layer_id == layer_id {
                    rec.dabs.push(center);
                }
            } else if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
                self.active_recorded_stroke = Some(RecordedPaintStroke {
                    layer_id,
                    brush,
                    hardness: self.brush_falloff_hardness,
                    alignment: self.brush_alignment,
                    tiling,
                    sym_origin,
                    radial_count,
                    radial_axis,
                    eraser,
                    face_group: self.active_face_group,
                    brush_alpha: self.brush_alpha.clone(),
                    brush_angle_rad: self.brush_angle_rad,
                    maps: maps.map(|m| std::sync::Arc::new(m.clone())),
                    dabs: vec![center],
                });
            }
        }
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let tile_w = self.tile_width();
        let tile_h = self.tile_height();
        let inv_tw = 1.0 / tile_w as f32;
        let inv_th = 1.0 / tile_h as f32;
        let ext = mesh.geom.aabb.extent();
        let aabb_center = mesh.geom.aabb.center();
        let obj_size = ext[0].max(ext[1]).max(ext[2]);
        let ref_size = if obj_size.is_finite() && obj_size > 1e-3 { obj_size } else { 2.0 };
        let pattern_scale = tiling.max(0.05) / (ref_size * 0.75);
        let world_scale = tiling.max(0.05) * 0.5;
        let uv_tiling = tiling.max(0.05);
        let alignment = self.brush_alignment;
        let wu = w as usize;
        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        let mut stroke_anchors = std::mem::take(&mut self.stroke_anchors);
        let brush_alpha = self.brush_alpha.clone();
        let brush_angle = self.brush_angle_rad;
        let inv_diam = 0.5 / brush.radius.max(1e-5);
        let (ang_s, ang_c) = brush_angle.sin_cos();
        let eff_front_face = brush.front_face_normal.or(self.brush_front_face);
        let eff_front_dot = if brush.front_face_normal.is_some() { brush.front_face_min_dot } else { 0.05 };
        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if !eraser && brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }

        let mut centers: Vec<[f32; 3]> = Vec::with_capacity(16);
        let base_rel = [center[0] - sym_origin[0], center[1] - sym_origin[1], center[2] - sym_origin[2]];
        let rad_n = radial_count.clamp(1, 16);
        for ri in 0..rad_n {
            let ang = (ri as f32) * std::f32::consts::TAU / (rad_n as f32);
            let (sa, ca) = ang.sin_cos();
            let rot = match radial_axis {
                0 => [base_rel[0], base_rel[1] * ca - base_rel[2] * sa, base_rel[1] * sa + base_rel[2] * ca],
                2 => [base_rel[0] * ca - base_rel[1] * sa, base_rel[0] * sa + base_rel[1] * ca, base_rel[2]],
                _ => [base_rel[0] * ca + base_rel[2] * sa, base_rel[1], -base_rel[0] * sa + base_rel[2] * ca],
            };
            let mut mirrored = vec![rot];
            if brush.symmetry.0 & SymmetryFlags::X.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([-mirrored[i][0], mirrored[i][1], mirrored[i][2]]); }
            }
            if brush.symmetry.0 & SymmetryFlags::Y.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([mirrored[i][0], -mirrored[i][1], mirrored[i][2]]); }
            }
            if brush.symmetry.0 & SymmetryFlags::Z.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([mirrored[i][0], mirrored[i][1], -mirrored[i][2]]); }
            }
            for m in mirrored {
                centers.push([m[0] + sym_origin[0], m[1] + sym_origin[1], m[2] + sym_origin[2]]);
            }
        }

        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let reset_frames = stroke_anchors.len() != centers.len();
        if reset_frames {
            stroke_anchors.clear();
        }
        let mut total_hits = 0u32;
        let mut union_rect: Option<[u32; 4]> = None;
        for (ci, cpos) in centers.into_iter().enumerate() {
            // Capture an IMMUTABLE stroke-start tangent frame ONCE per symmetry copy so BrushAligned
            // NEVER drifts or slides during the same brushstroke / mouse-hold!
            let anchor = if ci < stroke_anchors.len() {
                stroke_anchors[ci]
            } else {
                let local_n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, cpos, brush.radius);
                let init = init_anchor_frame(cpos, local_n);
                stroke_anchors.push(init);
                init
            };
            let (hits, rect) = rasterize_3d_dab_generic(
                &mesh.geom,
                &mesh.attrs,
                cached_tri_uvs_ref,
                bvh_ref,
                pbvh_ref,
                strict_inside_ref,
                w,
                h,
                udim_cols,
                udim_rows,
                face_group_filter,
                cpos,
                brush.radius,
                brush.strength,
                brush.falloff,
                SymmetryFlags::NONE,
                eff_front_face,
                eff_front_dot,
                |idx, wt, world_pos, world_nrm| {
                    if let Some(su) = &mut stroke_undo {
                        let w_idx = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if w_idx < su.touched.len() && (su.touched[w_idx] & bit) == 0 {
                            su.touched[w_idx] |= bit;
                            su.entries.push((idx, (
                                paint_alpha.data[idx],
                                channels.base_color.data[idx],
                                channels.metallic.data[idx],
                                channels.roughness.data[idx],
                                channels.height.data[idx],
                                read_emissive_or_default(&channels.emissive, idx),
                            )));
                        }
                    }
                    let mut alpha_mul = 1.0f32;
                    if let Some(ref stamp) = brush_alpha {
                        let rel = [world_pos[0] - cpos[0], world_pos[1] - cpos[1], world_pos[2] - cpos[2]];
                        let lx = (rel[0] * anchor.tangent[0] + rel[1] * anchor.tangent[1] + rel[2] * anchor.tangent[2]) * inv_diam;
                        let ly = (rel[0] * anchor.bitangent[0] + rel[1] * anchor.bitangent[1] + rel[2] * anchor.bitangent[2]) * inv_diam;
                        let rx = lx * ang_c - ly * ang_s;
                        let ry = lx * ang_s + ly * ang_c;
                        alpha_mul = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                        if alpha_mul <= 1e-4 {
                            return;
                        }
                    }
                    let wt = (wt * alpha_mul).clamp(0.0, 1.0);
                    if eraser {
                        let keep = (1.0 - wt).clamp(0.0, 1.0);
                        let pa = &mut paint_alpha.data[idx];
                        for k in 0..4 { pa[k] = (pa[k] * keep).clamp(0.0, 1.0); }
                        channels.metallic.data[idx][3] = (channels.metallic.data[idx][3] * keep).clamp(0.0, 1.0);
                        if !channels.emissive.data.is_empty() {
                            channels.emissive.data[idx][3] = (channels.emissive.data[idx][3] * keep).clamp(0.0, 1.0);
                        }
                        return;
                    }
                    let has_op = brush.channels.contains(PbrChannelMask::OPACITY);
                    let eff_wt = if has_op { wt } else { (wt * brush.base_color[3].clamp(0.0, 1.0)).clamp(0.0, 1.0) };

                    let (bc, mt, rg, ht, em) = if let Some(m) = maps {
                        let (mbc, mmt, mrg, mht, mem) = match alignment {
                            BrushAlignment::BrushAligned => sample_pbr_stroke_anchor(m, world_pos, anchor, pattern_scale),
                            BrushAlignment::ModelAligned => {
                                let local_p = [
                                    world_pos[0] - aabb_center[0],
                                    world_pos[1] - aabb_center[1],
                                    world_pos[2] - aabb_center[2],
                                ];
                                sample_pbr_triplanar(m, local_p, world_nrm, pattern_scale)
                            }
                            BrushAlignment::WorldAligned => sample_pbr_triplanar(m, world_pos, world_nrm, world_scale),
                            BrushAlignment::Uv => {
                                let lx = (idx % wu) % (tile_w as usize);
                                let ly = (idx / wu) % (tile_h as usize);
                                let u = ((lx as f32 + 0.5) * inv_tw * uv_tiling).rem_euclid(1.0);
                                let v = ((ly as f32 + 0.5) * inv_th * uv_tiling).rem_euclid(1.0);
                                (
                                    m.base_color.sample_wrap(u, v),
                                    m.metallic.sample_wrap(u, v)[0],
                                    m.roughness.sample_wrap(u, v)[0],
                                    m.height.sample_wrap(u, v)[0],
                                    {
                                        let sem = m.emissive.sample_wrap(u, v);
                                        [sem[0], sem[1], sem[2]]
                                    },
                                )
                            }
                        };
                        let eff_em = if mem[0] + mem[1] + mem[2] > 1e-5 { mem } else { brush.emissive };
                        (mbc, mmt, mrg, mht, eff_em)
                    } else {
                        (brush.base_color, brush.metallic, brush.roughness, brush.height, brush.emissive)
                    };

                    if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                        let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], eff_wt);
                        paint_alpha.data[idx][0] = na;
                        let c = &mut channels.base_color.data[idx];
                        c[0] += (bc[0] - c[0]) * bw;
                        c[1] += (bc[1] - c[1]) * bw;
                        c[2] += (bc[2] - c[2]) * bw;
                    }
                    if has_op {
                        let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], wt);
                        channels.metallic.data[idx][3] = na;
                        channels.base_color.data[idx][3] += (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                    }
                    if brush.channels.contains(PbrChannelMask::METALLIC) {
                        let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], eff_wt);
                        paint_alpha.data[idx][1] = na;
                        let m = &mut channels.metallic.data[idx];
                        let v = m[0] + (mt - m[0]) * bw;
                        m[0] = v;
                        m[1] = v;
                        m[2] = v;
                    }
                    if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                        let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], eff_wt);
                        paint_alpha.data[idx][2] = na;
                        let v = channels.roughness.data[idx][0] + (rg - channels.roughness.data[idx][0]) * bw;
                        channels.roughness.data[idx] = [v, v, v, 1.0];
                    }
                    if brush.channels.contains(PbrChannelMask::HEIGHT) {
                        let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], eff_wt);
                        paint_alpha.data[idx][3] = na;
                        let v = channels.height.data[idx][0] + (ht - channels.height.data[idx][0]) * bw;
                        channels.height.data[idx] = [v, v, v, 1.0];
                    }
                    if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                        let c = &mut channels.emissive.data[idx];
                        let (na, bw) = accum_channel_alpha(c[3], eff_wt);
                        c[0] += (em[0] - c[0]) * bw;
                        c[1] += (em[1] - c[1]) * bw;
                        c[2] += (em[2] - c[2]) * bw;
                        c[3] = na;
                    }
                },
            );
            total_hits = total_hits.saturating_add(hits);
            if let Some([x0, y0, x1, y1]) = rect {
                union_rect = Some(match union_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
        }
        if let Some([x0, y0, x1, y1]) = union_rect {
            if let Some(su) = &mut stroke_undo {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.mark_dirty_rect_channels(x0, y0, x1, y1, pack_channels_for_pbr_mask(brush.channels, eraser));
        }
        if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
            self.stroke_anchors = stroke_anchors;
        }
        total_hits
    }

    /// Multi-Threaded Tile-Binned Single-Pass 3D Material Ribbon Painter:
    /// - Evaluates an entire polyline of `points` across all symmetry/radial copies in **ONE** BVH pass
    /// - Bins candidate triangles into 64×64 UV tiles and rasterizes all touched tiles in parallel across CPU cores
    /// - Accumulates exact analytical over-composited ribbon weight `1 - prod(1 - wt_k)` per texel (1× triangle scan,
    ///   1× material map sample, 1× channel write instead of K×!), marking ONLY touched 64×64 tiles & dirty channels!
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_material_ribbon(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        points: &[[f32; 3]],
        brush: MultiChannelBrush,
        maps: Option<&PbrTextureSet>,
        tiling: f32,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
        eraser: bool,
    ) -> u32 {
        self.paint_3d_material_ribbon_impl(
            mesh,
            layer_id,
            points,
            brush,
            maps.map(RibbonMaterialInput::Raw),
            tiling,
            sym_origin,
            radial_count,
            radial_axis,
            eraser,
        )
    }

    /// Cached-stamp variant of `paint_3d_material_ribbon`: samples an interleaved `BrushMaterialStamp`
    /// with fused bilinear + culled triplanar lookups and records `Arc::clone(&stamp.source)` with zero
    /// 7.34 MB `PbrTextureSet` clone on stroke start.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_material_ribbon_stamped(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        points: &[[f32; 3]],
        brush: MultiChannelBrush,
        stamp: Option<&std::sync::Arc<BrushMaterialStamp>>,
        tiling: f32,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
        eraser: bool,
    ) -> u32 {
        self.paint_3d_material_ribbon_impl(
            mesh,
            layer_id,
            points,
            brush,
            stamp.map(RibbonMaterialInput::Stamp),
            tiling,
            sym_origin,
            radial_count,
            radial_axis,
            eraser,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_3d_material_ribbon_impl(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        points: &[[f32; 3]],
        brush: MultiChannelBrush,
        mat_input: Option<RibbonMaterialInput<'_>>,
        tiling: f32,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
        eraser: bool,
    ) -> u32 {
        if points.is_empty() || !brush.radius.is_finite() || !brush.strength.is_finite() {
            return 0;
        }
        if !self.replaying_strokes {
            if let Some(rec) = &mut self.active_recorded_stroke {
                if rec.layer_id == layer_id {
                    rec.dabs.extend_from_slice(points);
                }
            } else if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
                self.active_recorded_stroke = Some(RecordedPaintStroke {
                    layer_id,
                    brush,
                    hardness: self.brush_falloff_hardness,
                    alignment: self.brush_alignment,
                    tiling,
                    sym_origin,
                    radial_count,
                    radial_axis,
                    eraser,
                    face_group: self.active_face_group,
                    brush_alpha: self.brush_alpha.clone(),
                    brush_angle_rad: self.brush_angle_rad,
                    maps: match mat_input {
                        Some(RibbonMaterialInput::Stamp(s)) => Some(std::sync::Arc::clone(&s.source)),
                        Some(RibbonMaterialInput::Raw(m)) => Some(std::sync::Arc::new(m.clone())),
                        None => None,
                    },
                    dabs: points.to_vec(),
                });
            }
        }
        self.sync_uv_gutter(mesh);
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let tile_w = self.tile_width();
        let tile_h = self.tile_height();
        let inv_tw = 1.0 / tile_w as f32;
        let inv_th = 1.0 / tile_h as f32;
        let ext = mesh.geom.aabb.extent();
        let aabb_center = mesh.geom.aabb.center();
        let obj_size = ext[0].max(ext[1]).max(ext[2]);
        let ref_size = if obj_size.is_finite() && obj_size > 1e-3 { obj_size } else { 2.0 };
        let pattern_scale = tiling.max(0.05) / (ref_size * 0.75);
        let world_scale = tiling.max(0.05) * 0.5;
        let uv_tiling = tiling.max(0.05);
        let alignment = self.brush_alignment;
        let brush_angle = self.brush_angle_rad;
        let r = brush.radius.max(1e-5);
        let r2 = r * r;
        let inv_r = 1.0 / r;
        let inv_diam = 0.5 / r;
        let (ang_s, ang_c) = brush_angle.sin_cos();
        let eff_front_face = brush.front_face_normal.or(self.brush_front_face);
        let eff_front_dot = if brush.front_face_normal.is_some() { brush.front_face_min_dot } else { 0.05 };

        // Build per-symmetry-copy ribbon groups + their matching front-face normals and AABBs ONCE!
        let mut sym_xforms: Vec<(f32, f32, [f32; 3])> = Vec::with_capacity(16);
        let rad_n = radial_count.clamp(1, 16);
        for ri in 0..rad_n {
            let ang = (ri as f32) * std::f32::consts::TAU / (rad_n as f32);
            let (sa, ca) = ang.sin_cos();
            let mut signs = vec![[1.0f32, 1.0, 1.0]];
            if brush.symmetry.0 & SymmetryFlags::X.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([-signs[i][0], signs[i][1], signs[i][2]]); }
            }
            if brush.symmetry.0 & SymmetryFlags::Y.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([signs[i][0], -signs[i][1], signs[i][2]]); }
            }
            if brush.symmetry.0 & SymmetryFlags::Z.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([signs[i][0], signs[i][1], -signs[i][2]]); }
            }
            for sgn in signs {
                sym_xforms.push((sa, ca, sgn));
            }
        }
        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let mesh_diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-3);
        // Only mirrored copies project back onto the surface. The original uses the
        // brush facing direction directly, so avoid a second BVH walk on every dab.
        let proj_base_n = if sym_xforms.len() > 1 {
            let mid = points[points.len() / 2];
            let n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, mid, r.max(mesh_diag * 0.025));
            if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 0.25 { Some(n) } else { eff_front_face }
        } else {
            None
        };

        let mut sym_groups: Vec<Vec<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
        let mut group_bounds: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(sym_xforms.len());
        let mut group_normals: Vec<Option<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
        for (xi, &(sa, ca, sgn)) in sym_xforms.iter().enumerate() {
            let xform_dir = |n: [f32; 3]| -> [f32; 3] {
                let rn = match radial_axis {
                    0 => [n[0], n[1] * ca - n[2] * sa, n[1] * sa + n[2] * ca],
                    2 => [n[0] * ca - n[1] * sa, n[0] * sa + n[1] * ca, n[2]],
                    _ => [n[0] * ca + n[2] * sa, n[1], -n[0] * sa + n[2] * ca],
                };
                normalize3([rn[0] * sgn[0], rn[1] * sgn[1], rn[2] * sgn[2]])
            };
            let proj_dir = proj_base_n.map(xform_dir);
            let mut pts = Vec::with_capacity(points.len());
            let mut gmin = [f32::INFINITY; 3];
            let mut gmax = [f32::NEG_INFINITY; 3];
            let mut last_hit_norm: Option<[f32; 3]> = None;
            for &p in points {
                let rel = [p[0] - sym_origin[0], p[1] - sym_origin[1], p[2] - sym_origin[2]];
                let rot = match radial_axis {
                    0 => [rel[0], rel[1] * ca - rel[2] * sa, rel[1] * sa + rel[2] * ca],
                    2 => [rel[0] * ca - rel[1] * sa, rel[0] * sa + rel[1] * ca, rel[2]],
                    _ => [rel[0] * ca + rel[2] * sa, rel[1], -rel[0] * sa + rel[2] * ca],
                };
                let c_raw = [
                    rot[0] * sgn[0] + sym_origin[0],
                    rot[1] * sgn[1] + sym_origin[1],
                    rot[2] * sgn[2] + sym_origin[2],
                ];
                let (c, hit_n) = if xi > 0 {
                    let dir = proj_dir.unwrap_or_else(|| {
                        normalize3([c_raw[0] - aabb_center[0], c_raw[1] - aabb_center[1], c_raw[2] - aabb_center[2]])
                    });
                    project_symmetry_point_onto_surface(&mesh.geom, bvh_ref, c_raw, dir, mesh_diag, r)
                } else {
                    (c_raw, None)
                };
                if hit_n.is_some() {
                    last_hit_norm = hit_n;
                }
                for k in 0..3 {
                    gmin[k] = gmin[k].min(c[k] - r);
                    gmax[k] = gmax[k].max(c[k] + r);
                }
                pts.push(c);
            }
            sym_groups.push(pts);
            group_bounds.push((gmin, gmax));
            let gn = if xi == 0 {
                eff_front_face.map(xform_dir)
            } else if eff_front_face.is_some() {
                last_hit_norm.or(proj_dir)
            } else {
                None
            };
            group_normals.push(gn);
        }

        let tc = mesh.geom.tri_count();
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let cached_tri_uvs_opt = (self.cached_tri_uvs.len() == tc * 3).then_some(self.cached_tri_uvs.as_slice());
        let group_slices: Vec<&[[f32; 3]]> = sym_groups.iter().map(|v| v.as_slice()).collect();

        let mut scratch = std::mem::take(&mut self.ribbon_scratch);
        bin_ribbon_triangles_by_uv_tile(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_opt,
            bvh_ref,
            pbvh_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            &group_slices,
            r,
            eff_front_face,
            eff_front_dot,
            &mut scratch,
        );
        if scratch.active_tiles.is_empty() {
            self.ribbon_scratch = scratch;
            return 0;
        }

        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        let mut stroke_anchors = std::mem::take(&mut self.stroke_anchors);
        if stroke_anchors.len() != sym_groups.len() {
            stroke_anchors.clear();
            for grp in &sym_groups {
                let c0 = grp[0];
                let local_n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, c0, r);
                stroke_anchors.push(init_anchor_frame(c0, local_n));
            }
        }
        // For radial symmetry copies (gi > 0), ensure front-face normal follows projected surface normal.
        if rad_n > 1 && eff_front_face.is_some() {
            for gi in 1..group_normals.len() {
                if group_normals[gi].is_none() {
                    let mid_pt = sym_groups[gi][sym_groups[gi].len() / 2];
                    let ln = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, mid_pt, r);
                    let len2 = ln[0] * ln[0] + ln[1] * ln[1] + ln[2] * ln[2];
                    group_normals[gi] = if len2 > 0.25 { Some(ln) } else { None };
                }
            }
        }
        let tile_cols = self.dirty_tiles.cols;
        let strict_p = self.uv_strict_inside.as_ptr() as usize;
        let strict_len = self.uv_strict_inside.len();
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            self.ribbon_scratch = scratch;
            self.stroke_undo = stroke_undo;
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            self.ribbon_scratch = scratch;
            self.stroke_undo = stroke_undo;
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if !eraser && brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }

        let num_active = scratch.active_tiles.len();
        scratch.tile_hits.clear();
        scratch.tile_hits.resize(num_active, 0u32);
        scratch.tile_px_bounds.clear();
        scratch.tile_px_bounds.resize(num_active, [64, 64, 0, 0]);
        if stroke_undo.is_some() {
            if scratch.tile_undos.len() < num_active {
                scratch.tile_undos.resize_with(num_active, Vec::new);
            }
            for u in &mut scratch.tile_undos[..num_active] {
                u.clear();
            }
        }

        let pa_p = paint_alpha.data.as_mut_ptr() as usize;
        let bc_p = channels.base_color.data.as_mut_ptr() as usize;
        let mt_p = channels.metallic.data.as_mut_ptr() as usize;
        let rg_p = channels.roughness.data.as_mut_ptr() as usize;
        let ht_p = channels.height.data.as_mut_ptr() as usize;
        let em_p = if channels.emissive.data.is_empty() { 0usize } else { channels.emissive.data.as_mut_ptr() as usize };
        let th_p = scratch.tile_hits.as_mut_ptr() as usize;
        let tb_p = scratch.tile_px_bounds.as_mut_ptr() as usize;
        let tu_p = if stroke_undo.is_some() { scratch.tile_undos.as_mut_ptr() as usize } else { 0usize };
        let su_touched_ro: &[u64] = stroke_undo.as_ref().map_or(&[], |u| u.touched.as_slice());

        let geom = &mesh.geom;
        let effective_cu = corner_uvs.or_else(|| {
            (self.cached_tri_uvs.len() == tc * 3).then_some(self.cached_tri_uvs.as_slice())
        });
        let active_ref = &scratch.active_tiles;
        let bins_ref = &scratch.tile_bins;
        let anchors_ref = &stroke_anchors;
        let groups_ref = &sym_groups;
        let bounds_ref = &group_bounds;
        let normals_ref = &group_normals;
        let alpha_ref = self.brush_alpha.as_ref();
        let single_group = groups_ref.len() == 1;
        let single_fnrm = if single_group { normals_ref[0] } else { None };
        let single_anchor = anchors_ref[0];
        let has_base = brush.channels.contains(PbrChannelMask::BASE_COLOR);
        let has_op = brush.channels.contains(PbrChannelMask::OPACITY);
        let alpha_factor = if has_op { 1.0 } else { brush.base_color[3].clamp(0.0, 1.0) };
        let has_mt = brush.channels.contains(PbrChannelMask::METALLIC);
        let has_rg = brush.channels.contains(PbrChannelMask::ROUGHNESS);
        let has_ht = brush.channels.contains(PbrChannelMask::HEIGHT);
        let has_em = brush.channels.contains(PbrChannelMask::EMISSIVE);
        let need_nrm_interp = eff_front_face.is_some()
            || (mat_input.is_some() && matches!(alignment, BrushAlignment::ModelAligned | BrushAlignment::WorldAligned));

        let hardness = self.brush_falloff_hardness.clamp(0.0, 1.0);
        let run_tiles = |ts: usize, te: usize| unsafe {
            let strict_ptr = strict_p as *const u8;
            let pa_ptr = pa_p as *mut [f32; 4];
            let bc_ptr = bc_p as *mut [f32; 4];
            let mt_ptr = mt_p as *mut [f32; 4];
            let rg_ptr = rg_p as *mut [f32; 4];
            let ht_ptr = ht_p as *mut [f32; 4];
            let em_ptr = em_p as *mut [f32; 4];
            let hits_ptr = th_p as *mut u32;
            let bounds_ptr = tb_p as *mut [u8; 4];
            let undos_ptr = tu_p as *mut Vec<UndoPixelEntry>;

            for ti in ts..te {
                let (tile_id, bin_s, bin_e) = active_ref[ti];
                let tx0 = (tile_id % tile_cols) << DIRTY_TILE_SHIFT;
                let ty0 = (tile_id / tile_cols) << DIRTY_TILE_SHIFT;
                let tx1 = (tx0 + 64).min(w) - 1;
                let ty1 = (ty0 + 64).min(h) - 1;
                let mut local_hits = 0u32;
                let mut min_lx = 64u8;
                let mut min_ly = 64u8;
                let mut max_lx = 0u8;
                let mut max_ly = 0u8;
                let mut local_seen = [0u64; 64];
                let mut pixel_written = [0u64; 64];
                let mut undo_buf = if !undos_ptr.is_null() { Some(&mut *undos_ptr.add(ti)) } else { None };
                let mut local_dabs = [([0.0f32; 3], 0u16); 64];
                let _ = (strict_ptr, strict_len);

                // Single strict pass only: never lets a neighbor triangle reach across an internal shared edge.
                for bi in bin_s..bin_e {
                    let t = bins_ref[bi].1 as usize;
                    let tb = t * 3;
                    let (a, b, c) = (
                        geom.tri_indices[tb] as usize,
                        geom.tri_indices[tb + 1] as usize,
                        geom.tri_indices[tb + 2] as usize,
                    );
                    let (ax, ay, az) = (geom.px[a], geom.py[a], geom.pz[a]);
                    let (bx, by, bz) = (geom.px[b], geom.py[b], geom.pz[b]);
                    let (cx, cy, cz) = (geom.px[c], geom.py[c], geom.pz[c]);
                    let tmin_x = ax.min(bx).min(cx) - r;
                    let tmax_x = ax.max(bx).max(cx) + r;
                    let tmin_y = ay.min(by).min(cy) - r;
                    let tmax_y = ay.max(by).max(cy) + r;
                    let tmin_z = az.min(bz).min(cz) - r;
                    let tmax_z = az.max(bz).max(cz) + r;

                    let (anx, any, anz) = (geom.nx[a], geom.ny[a], geom.nz[a]);
                    let (bnx, bny, bnz) = (geom.nx[b], geom.ny[b], geom.nz[b]);
                    let (cnx, cny, cnz) = (geom.nx[c], geom.ny[c], geom.nz[c]);

                    let mut local_cnt = 0usize;
                    let mut local_overflow = false;
                    for gi in 0..groups_ref.len() {
                        let (gmin, gmax) = bounds_ref[gi];
                        if tmax_x < gmin[0] || tmin_x > gmax[0]
                            || tmax_y < gmin[1] || tmin_y > gmax[1]
                            || tmax_z < gmin[2] || tmin_z > gmax[2]
                        {
                            continue;
                        }
                        if let Some(fnrm) = normals_ref[gi] {
                            let da = anx * fnrm[0] + any * fnrm[1] + anz * fnrm[2];
                            let db = bnx * fnrm[0] + bny * fnrm[1] + bnz * fnrm[2];
                            let dc = cnx * fnrm[0] + cny * fnrm[1] + cnz * fnrm[2];
                            if da.max(db).max(dc) < eff_front_dot {
                                continue;
                            }
                        }
                        for &cpos in &groups_ref[gi] {
                            if cpos[0] >= tmin_x && cpos[0] <= tmax_x
                                && cpos[1] >= tmin_y && cpos[1] <= tmax_y
                                && cpos[2] >= tmin_z && cpos[2] <= tmax_z
                            {
                                if local_cnt < local_dabs.len() {
                                    local_dabs[local_cnt] = (cpos, gi as u16);
                                    local_cnt += 1;
                                } else {
                                    local_overflow = true;
                                }
                            }
                        }
                    }
                    if local_cnt == 0 && !local_overflow {
                        continue;
                    }

                    let uvs = if let Some(cu) = effective_cu {
                        [cu[tb], cu[tb + 1], cu[tb + 2]]
                    } else if let Some(vu) = vert_uvs {
                        [vu[a], vu[b], vu[c]]
                    } else {
                        continue;
                    };
                    let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
                    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
                    if denom.abs() < 1e-8 {
                        continue;
                    }
                    let inv_d = 1.0 / denom;
                    let x0 = ((p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(tx0 as i32, tx1 as i32)) as u32;
                    let x1 = ((p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(tx0 as i32, tx1 as i32)) as u32;
                    let y0 = ((p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(ty0 as i32, ty1 as i32)) as u32;
                    let y1 = ((p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(ty0 as i32, ty1 as i32)) as u32;
                    let dl0_dx = (p1[1] - p2[1]) * inv_d;
                    let dl1_dx = (p2[1] - p0[1]) * inv_d;
                    let dl0_dy = (p2[0] - p1[0]) * inv_d;
                    let dl1_dy = (p0[0] - p2[0]) * inv_d;
                    let fx0 = x0 as f32 + 0.5;
                    let ac_x = ax - cx;
                    let ac_y = ay - cy;
                    let ac_z = az - cz;
                    let bc_x = bx - cx;
                    let bc_y = by - cy;
                    let bc_z = bz - cz;
                    let dwx_dx = dl0_dx * ac_x + dl1_dx * bc_x;
                    let dwy_dx = dl0_dx * ac_y + dl1_dx * bc_y;
                    let dwz_dx = dl0_dx * ac_z + dl1_dx * bc_z;
                    let dwx_dy = dl0_dy * ac_x + dl1_dy * bc_x;
                    let dwy_dy = dl0_dy * ac_y + dl1_dy * bc_y;
                    let dwz_dy = dl0_dy * ac_z + dl1_dy * bc_z;
                    let texel_world = (dwx_dx * dwx_dx + dwy_dx * dwy_dx + dwz_dx * dwz_dx)
                        .max(dwx_dy * dwx_dy + dwy_dy * dwy_dy + dwz_dy * dwz_dy)
                        .sqrt();
                    let tri_hardness = hardness.min((1.0 - texel_world * 1.25 * inv_r).clamp(0.0, 0.995));
                    let an_c_x = anx - cnx;
                    let an_c_y = any - cny;
                    let an_c_z = anz - cnz;
                    let bn_c_x = bnx - cnx;
                    let bn_c_y = bny - cny;
                    let bn_c_z = bnz - cnz;
                    let dnx_dx = dl0_dx * an_c_x + dl1_dx * bn_c_x;
                    let dny_dx = dl0_dx * an_c_y + dl1_dx * bn_c_y;
                    let dnz_dx = dl0_dx * an_c_z + dl1_dx * bn_c_z;

                    for py in y0..=y1 {
                        let fy = py as f32 + 0.5;
                        let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                        let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                        let mut wx = cx + ac_x * l0 + bc_x * l1;
                        let mut wy = cy + ac_y * l0 + bc_y * l1;
                        let mut wz = cz + ac_z * l0 + bc_z * l1;
                        let mut nx = cnx + an_c_x * l0 + bn_c_x * l1;
                        let mut ny = cny + an_c_y * l0 + bn_c_y * l1;
                        let mut nz = cnz + an_c_z * l0 + bn_c_z * l1;
                        let row = py as usize * wu;
                        let ly_tile = (py - ty0) as usize;
                        for px in x0..=x1 {
                            let l2 = 1.0 - l0 - l1;
                            if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                                let idx = row + px as usize;
                                let lx_tile = (px - tx0) as usize;
                                let lbit = 1u64 << lx_tile;
                                if (pixel_written[ly_tile] & lbit) == 0 {
                                    let (ewx, ewy, ewz, enx, eny, enz) = (wx, wy, wz, nx, ny, nz);
                                    let mut rem = 1.0f32;
                                    let mut hit_anchor_idx = 0usize;
                                    if single_group && !local_overflow {
                                        let mut skip_pixel = false;
                                        let mut normal_w = 1.0f32;
                                        if let Some(fnrm) = single_fnrm {
                                            let nd = enx * fnrm[0] + eny * fnrm[1] + enz * fnrm[2];
                                            if nd < eff_front_dot {
                                                skip_pixel = true;
                                            } else {
                                                normal_w = ((nd - eff_front_dot) * (1.0 / 0.15)).clamp(0.0, 1.0);
                                            }
                                        }
                                        if !skip_pixel {
                                            let base_scale = brush.strength * normal_w;
                                            for di in 0..local_cnt {
                                                let cpos = local_dabs[di].0;
                                                let dx = ewx - cpos[0];
                                                let dy = ewy - cpos[1];
                                                let dz = ewz - cpos[2];
                                                let d2 = dx * dx + dy * dy + dz * dz;
                                                if d2 >= r2 {
                                                    continue;
                                                }
                                                let mut wt = eval_falloff_with_hardness(brush.falloff, d2.sqrt() * inv_r, tri_hardness) * base_scale;
                                                if wt <= 1e-6 {
                                                    continue;
                                                }
                                                if let Some(stamp) = alpha_ref {
                                                    let lx = (dx * single_anchor.tangent[0] + dy * single_anchor.tangent[1] + dz * single_anchor.tangent[2]) * inv_diam;
                                                    let ly = (dx * single_anchor.bitangent[0] + dy * single_anchor.bitangent[1] + dz * single_anchor.bitangent[2]) * inv_diam;
                                                    let rx = lx * ang_c - ly * ang_s;
                                                    let ry = lx * ang_s + ly * ang_c;
                                                    let am = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                                                    if am <= 1e-4 {
                                                        continue;
                                                    }
                                                    wt *= am;
                                                }
                                                let step_w = if eraser { wt.clamp(0.0, 1.0) } else { (wt * alpha_factor).clamp(0.0, 1.0) };
                                                rem *= 1.0 - step_w;
                                                if rem <= 1e-4 {
                                                    break;
                                                }
                                            }
                                        }
                                    } else if !local_overflow {
                                        for di in 0..local_cnt {
                                            let (cpos, gi_u16) = local_dabs[di];
                                            let dx = ewx - cpos[0];
                                            let dy = ewy - cpos[1];
                                            let dz = ewz - cpos[2];
                                            let d2 = dx * dx + dy * dy + dz * dz;
                                            if d2 >= r2 {
                                                continue;
                                            }
                                            let gi = gi_u16 as usize;
                                            let mut normal_w = 1.0f32;
                                            if let Some(fnrm) = normals_ref[gi] {
                                                let nd = enx * fnrm[0] + eny * fnrm[1] + enz * fnrm[2];
                                                if nd < eff_front_dot {
                                                    continue;
                                                }
                                                normal_w = ((nd - eff_front_dot) / 0.15).clamp(0.0, 1.0);
                                            }
                                            let mut wt = eval_falloff_with_hardness(brush.falloff, d2.sqrt() * inv_r, tri_hardness) * brush.strength * normal_w;
                                            if wt <= 1e-6 {
                                                continue;
                                            }
                                            if let Some(stamp) = alpha_ref {
                                                let anchor = anchors_ref[gi];
                                                let lx = (dx * anchor.tangent[0] + dy * anchor.tangent[1] + dz * anchor.tangent[2]) * inv_diam;
                                                let ly = (dx * anchor.bitangent[0] + dy * anchor.bitangent[1] + dz * anchor.bitangent[2]) * inv_diam;
                                                let rx = lx * ang_c - ly * ang_s;
                                                let ry = lx * ang_s + ly * ang_c;
                                                let am = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                                                if am <= 1e-4 {
                                                    continue;
                                                }
                                                wt *= am;
                                            }
                                            let step_w = if eraser { wt.clamp(0.0, 1.0) } else { (wt * alpha_factor).clamp(0.0, 1.0) };
                                            rem *= 1.0 - step_w;
                                            hit_anchor_idx = gi;
                                            if rem <= 1e-4 {
                                                break;
                                            }
                                        }
                                    } else {
                                        for gi in 0..groups_ref.len() {
                                            let (gmin, gmax) = bounds_ref[gi];
                                            if ewx < gmin[0] || ewx > gmax[0] || ewy < gmin[1] || ewy > gmax[1] || ewz < gmin[2] || ewz > gmax[2] {
                                                continue;
                                            }
                                            let mut normal_w = 1.0f32;
                                            if let Some(fnrm) = normals_ref[gi] {
                                                let nd = enx * fnrm[0] + eny * fnrm[1] + enz * fnrm[2];
                                                if nd < eff_front_dot {
                                                    continue;
                                                }
                                                normal_w = ((nd - eff_front_dot) / 0.15).clamp(0.0, 1.0);
                                            }
                                            let anchor = anchors_ref[gi];
                                            for &cpos in &groups_ref[gi] {
                                                let dx = ewx - cpos[0];
                                                let dy = ewy - cpos[1];
                                                let dz = ewz - cpos[2];
                                                let d2 = dx * dx + dy * dy + dz * dz;
                                                if d2 >= r2 {
                                                    continue;
                                                }
                                                let mut wt = eval_falloff_with_hardness(brush.falloff, d2.sqrt() * inv_r, tri_hardness) * brush.strength * normal_w;
                                                if wt <= 1e-6 {
                                                    continue;
                                                }
                                                if let Some(stamp) = alpha_ref {
                                                    let lx = (dx * anchor.tangent[0] + dy * anchor.tangent[1] + dz * anchor.tangent[2]) * inv_diam;
                                                    let ly = (dx * anchor.bitangent[0] + dy * anchor.bitangent[1] + dz * anchor.bitangent[2]) * inv_diam;
                                                    let rx = lx * ang_c - ly * ang_s;
                                                    let ry = lx * ang_s + ly * ang_c;
                                                    let am = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                                                    if am <= 1e-4 {
                                                        continue;
                                                    }
                                                    wt *= am;
                                                }
                                                let step_w = if eraser { wt.clamp(0.0, 1.0) } else { (wt * alpha_factor).clamp(0.0, 1.0) };
                                                rem *= 1.0 - step_w;
                                                hit_anchor_idx = gi;
                                                if rem <= 1e-4 {
                                                    break;
                                                }
                                            }
                                            if rem <= 1e-4 {
                                                break;
                                            }
                                        }
                                    }

                                    let comb_w = (1.0 - rem).clamp(0.0, 1.0);
                                    if comb_w > 1e-6 {
                                        pixel_written[ly_tile] |= lbit;
                                        let lx_u8 = lx_tile as u8;
                                        let ly_u8 = ly_tile as u8;
                                        if lx_u8 < min_lx { min_lx = lx_u8; }
                                        if ly_u8 < min_ly { min_ly = ly_u8; }
                                        if lx_u8 + 1 > max_lx { max_lx = lx_u8 + 1; }
                                        if ly_u8 + 1 > max_ly { max_ly = ly_u8 + 1; }
                                        if let Some(ref mut ub) = undo_buf {
                                            if (local_seen[ly_tile] & lbit) == 0 {
                                                let w_idx = idx >> 6;
                                                let bit = 1u64 << (idx & 63);
                                                if w_idx < su_touched_ro.len() && (su_touched_ro[w_idx] & bit) == 0 {
                                                    local_seen[ly_tile] |= lbit;
                                                    ub.push((idx, (
                                                        *pa_ptr.add(idx),
                                                        *bc_ptr.add(idx),
                                                        *mt_ptr.add(idx),
                                                        *rg_ptr.add(idx),
                                                        *ht_ptr.add(idx),
                                                        if em_ptr.is_null() { PbrTextureSet::DEFAULT_PAINT_EMISSIVE } else { *em_ptr.add(idx) },
                                                    )));
                                                }
                                            }
                                        }
                                        local_hits += 1;
                                        if eraser {
                                            let keep = (1.0 - comb_w).clamp(0.0, 1.0);
                                            let pa = &mut *pa_ptr.add(idx);
                                            for k in 0..4 { pa[k] = (pa[k] * keep).clamp(0.0, 1.0); }
                                            let m = &mut *mt_ptr.add(idx);
                                            m[3] = (m[3] * keep).clamp(0.0, 1.0);
                                            if !em_ptr.is_null() {
                                                let em = &mut *em_ptr.add(idx);
                                                em[3] = (em[3] * keep).clamp(0.0, 1.0);
                                            }
                                        } else {
                                            let (bc, mt, rg, ht, em) = match mat_input {
                                                Some(RibbonMaterialInput::Stamp(st_map)) => {
                                                    let (surf, mem) = match alignment {
                                                        BrushAlignment::BrushAligned => st_map.sample_stroke_anchor(
                                                            [ewx, ewy, ewz],
                                                            anchors_ref[hit_anchor_idx],
                                                            pattern_scale,
                                                            has_em,
                                                        ),
                                                        BrushAlignment::ModelAligned => st_map.sample_triplanar(
                                                            [ewx - aabb_center[0], ewy - aabb_center[1], ewz - aabb_center[2]],
                                                            [enx, eny, enz],
                                                            pattern_scale,
                                                            has_em,
                                                        ),
                                                        BrushAlignment::WorldAligned => st_map.sample_triplanar(
                                                            [ewx, ewy, ewz],
                                                            [enx, eny, enz],
                                                            world_scale,
                                                            has_em,
                                                        ),
                                                        BrushAlignment::Uv => {
                                                            let lx = (idx % wu) % (tile_w as usize);
                                                            let ly = (idx / wu) % (tile_h as usize);
                                                            let u = (lx as f32 + 0.5) * inv_tw * uv_tiling;
                                                            let v = (ly as f32 + 0.5) * inv_th * uv_tiling;
                                                            st_map.sample_bilinear(u, v, has_em)
                                                        }
                                                    };
                                                    let eff_em = if has_em && st_map.has_emissive && (mem[0] + mem[1] + mem[2] > 1e-5) {
                                                        mem
                                                    } else {
                                                        brush.emissive
                                                    };
                                                    ([surf[0], surf[1], surf[2], 1.0], surf[3], surf[4], surf[5], eff_em)
                                                }
                                                Some(RibbonMaterialInput::Raw(m)) => {
                                                    let (mbc, mmt, mrg, mht, mem) = match alignment {
                                                        BrushAlignment::BrushAligned => {
                                                            sample_pbr_stroke_anchor(m, [ewx, ewy, ewz], anchors_ref[hit_anchor_idx], pattern_scale)
                                                        }
                                                        BrushAlignment::ModelAligned => sample_pbr_triplanar(
                                                            m,
                                                            [ewx - aabb_center[0], ewy - aabb_center[1], ewz - aabb_center[2]],
                                                            [enx, eny, enz],
                                                            pattern_scale,
                                                        ),
                                                        BrushAlignment::WorldAligned => {
                                                            sample_pbr_triplanar(m, [ewx, ewy, ewz], [enx, eny, enz], world_scale)
                                                        }
                                                        BrushAlignment::Uv => {
                                                            let lx = (idx % wu) % (tile_w as usize);
                                                            let ly = (idx / wu) % (tile_h as usize);
                                                            let u = ((lx as f32 + 0.5) * inv_tw * uv_tiling).rem_euclid(1.0);
                                                            let v = ((ly as f32 + 0.5) * inv_th * uv_tiling).rem_euclid(1.0);
                                                            let sem = m.emissive.sample_wrap(u, v);
                                                            (
                                                                m.base_color.sample_wrap(u, v),
                                                                m.metallic.sample_wrap(u, v)[0],
                                                                m.roughness.sample_wrap(u, v)[0],
                                                                m.height.sample_wrap(u, v)[0],
                                                                [sem[0], sem[1], sem[2]],
                                                            )
                                                        }
                                                    };
                                                    let eff_em = if mem[0] + mem[1] + mem[2] > 1e-5 { mem } else { brush.emissive };
                                                    (mbc, mmt, mrg, mht, eff_em)
                                                }
                                                None => {
                                                    (brush.base_color, brush.metallic, brush.roughness, brush.height, brush.emissive)
                                                }
                                            };
                                            let pa = &mut *pa_ptr.add(idx);
                                            if has_base {
                                                let (na, bw) = accum_channel_alpha(pa[0], comb_w);
                                                pa[0] = na;
                                                let c = &mut *bc_ptr.add(idx);
                                                c[0] += (bc[0] - c[0]) * bw;
                                                c[1] += (bc[1] - c[1]) * bw;
                                                c[2] += (bc[2] - c[2]) * bw;
                                            }
                                            if has_op {
                                                let m = &mut *mt_ptr.add(idx);
                                                let (na, bw) = accum_channel_alpha(m[3], comb_w);
                                                m[3] = na;
                                                let c = &mut *bc_ptr.add(idx);
                                                c[3] += (brush.base_color[3].clamp(0.0, 1.0) - c[3]) * bw;
                                            }
                                            if has_mt {
                                                let (na, bw) = accum_channel_alpha(pa[1], comb_w);
                                                pa[1] = na;
                                                let m = &mut *mt_ptr.add(idx);
                                                let v = m[0] + (mt - m[0]) * bw;
                                                m[0] = v;
                                                m[1] = v;
                                                m[2] = v;
                                            }
                                            if has_rg {
                                                let (na, bw) = accum_channel_alpha(pa[2], comb_w);
                                                pa[2] = na;
                                                let cur = (*rg_ptr.add(idx))[0];
                                                let v = cur + (rg - cur) * bw;
                                                *rg_ptr.add(idx) = [v, v, v, 1.0];
                                            }
                                            if has_ht {
                                                let (na, bw) = accum_channel_alpha(pa[3], comb_w);
                                                pa[3] = na;
                                                let cur = (*ht_ptr.add(idx))[0];
                                                let v = cur + (ht - cur) * bw;
                                                *ht_ptr.add(idx) = [v, v, v, 1.0];
                                            }
                                            if has_em {
                                                let c = &mut *em_ptr.add(idx);
                                                let (na, bw) = accum_channel_alpha(c[3], comb_w);
                                                c[0] += (em[0] - c[0]) * bw;
                                                c[1] += (em[1] - c[1]) * bw;
                                                c[2] += (em[2] - c[2]) * bw;
                                                c[3] = na;
                                            }
                                        }
                                    }
                                }
                            }
                            l0 += dl0_dx;
                            l1 += dl1_dx;
                            wx += dwx_dx;
                            wy += dwy_dx;
                            wz += dwz_dx;
                            if need_nrm_interp {
                                nx += dnx_dx;
                                ny += dny_dx;
                                nz += dnz_dx;
                            }
                        }
                    }
                }
                *hits_ptr.add(ti) = local_hits;
                if local_hits > 0 {
                    *bounds_ptr.add(ti) = [min_lx, min_ly, max_lx, max_ly];
                }
            }
        };

        if num_active >= 2 {
            parallel_for(num_active, 1, run_tiles);
        } else {
            run_tiles(0, num_active);
        }

        let mut total_hits = 0u32;
        let ch_bits = pack_channels_for_pbr_mask(brush.channels, eraser);
        let mut union_rect: Option<[u32; 4]> = None;
        for ti in 0..num_active {
            let h_cnt = scratch.tile_hits[ti];
            if h_cnt == 0 {
                continue;
            }
            total_hits = total_hits.saturating_add(h_cnt);
            let tile_id = scratch.active_tiles[ti].0;
            let b = scratch.tile_px_bounds[ti];
            self.dirty_tiles.mark_tile_local_rect(tile_id, b[0], b[1], b[2], b[3]);
            let ox = (tile_id % tile_cols) << DIRTY_TILE_SHIFT;
            let oy = (tile_id / tile_cols) << DIRTY_TILE_SHIFT;
            let tb = [
                ox + b[0] as u32,
                oy + b[1] as u32,
                (ox + b[2] as u32).min(w),
                (oy + b[3] as u32).min(h),
            ];
            union_rect = Some(match union_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(tb[0]), ay0.min(tb[1]), ax1.max(tb[2]), ay1.max(tb[3])],
                None => tb,
            });
        }
        if total_hits > 0 {
            self.dirty_channels |= ch_bits;
            if has_ht {
                let varied = match mat_input {
                    Some(RibbonMaterialInput::Stamp(s)) => s.has_height_variation,
                    Some(RibbonMaterialInput::Raw(_)) => true,
                    None => (brush.height - 0.5).abs() > 1e-4,
                };
                if varied {
                    self.dirty_height_varied = true;
                }
            }
            // The paint planes are read directly. Preserve the evaluated layer mask.
            self.note_layer_edit(layer_id);
            if let Some([x0, y0, x1, y1]) = union_rect {
                self.dirty_rect = Some(match self.dirty_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
                if let Some(su) = &mut stroke_undo {
                    su.rect = Some(match su.rect {
                        Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                        None => [x0, y0, x1, y1],
                    });
                    let total_new_undo: usize = scratch.tile_undos[..num_active].iter().map(Vec::len).sum();
                    su.entries.reserve(total_new_undo);
                    for bucket in &mut scratch.tile_undos[..num_active] {
                        for entry in bucket.drain(..) {
                            let idx = entry.0;
                            let w_idx = idx >> 6;
                            let bit = 1u64 << (idx & 63);
                            if w_idx < su.touched.len() && (su.touched[w_idx] & bit) == 0 {
                                su.touched[w_idx] |= bit;
                                su.entries.push(entry);
                            }
                        }
                    }
                }
            }
        }
        self.ribbon_scratch = scratch;
        if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
            self.stroke_anchors = stroke_anchors;
        }
        total_hits
    }

    /// 3D **Smudge** paint dab: samples average PBR channels around `prev_pos` and blends them smoothly
    /// into `cur_pos` on `layer_id` (Substance Painter Smudge tool), honoring `brush_front_face`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_smudge_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        prev_pos: [f32; 3],
        cur_pos: [f32; 3],
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
    ) -> u32 {
        self.paint_3d_smudge_dab_ex(
            mesh,
            layer_id,
            prev_pos,
            cur_pos,
            radius,
            strength,
            falloff,
            SymmetryFlags::NONE,
            [0.0; 3],
            1,
            1,
        )
    }

    /// 3D **Smudge** paint dab with full planar + radial symmetry and front-face inheritance.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_smudge_dab_ex(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        prev_pos: [f32; 3],
        cur_pos: [f32; 3],
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
        symmetry: SymmetryFlags,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
    ) -> u32 {
        let Some([r, g, b, mt, rg, ht]) = self.sample_pbr_at_world(mesh, prev_pos) else {
            return 0;
        };
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [r, g, b, 1.0],
            metallic: mt,
            roughness: rg,
            height: ht,
            emissive: [0.0; 3],
            radius,
            strength: (strength * 0.65).clamp(0.02, 0.95),
            falloff,
            symmetry,
            front_face_normal: self.brush_front_face,
            front_face_min_dot: 0.05,
        };
        self.paint_3d_material_dab(
            mesh,
            layer_id,
            cur_pos,
            brush,
            None,
            1.0,
            sym_origin,
            radial_count,
            radial_axis,
            false,
        )
    }

    /// 3D **Clone Stamp** dab: samples composited PBR channels at `src_pos` and stamps them onto `dst_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_clone_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        src_pos: [f32; 3],
        dst_pos: [f32; 3],
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
        symmetry: SymmetryFlags,
        sym_origin: [f32; 3],
        radial_count: u32,
        radial_axis: u32,
    ) -> u32 {
        self.evaluate_dirty();
        let Some([r, g, b, mt, rg, ht]) = self.sample_pbr_at_world(mesh, src_pos) else {
            return 0;
        };
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [r, g, b, 1.0],
            metallic: mt,
            roughness: rg,
            height: ht,
            emissive: [0.0; 3],
            radius,
            strength: strength.clamp(0.02, 1.0),
            falloff,
            symmetry,
            front_face_normal: self.brush_front_face,
            front_face_min_dot: 0.05,
        };
        self.paint_3d_material_dab(
            mesh,
            layer_id,
            dst_pos,
            brush,
            None,
            1.0,
            sym_origin,
            radial_count,
            radial_axis,
            false,
        )
    }

    /// 3D **2D Stencil Projection** dab: projects a 2D RGBA image (or built-in stencil pattern when `stencil_rgba`
    /// is empty) in camera-aligned `(cam_right, cam_up)` space onto `layer_id` inside `radius`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_stencil_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        center: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        stencil_scale: f32,
        stencil_angle_rad: f32,
        pattern_code: u32,
        stencil_w: u32,
        stencil_h: u32,
        stencil_rgba: Option<&[u8]>,
        brush: MultiChannelBrush,
    ) -> u32 {
        self.ensure_cached_tri_uvs(mesh);
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let alpha_stamp = self.brush_alpha.clone();
        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            return 0;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            return 0;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }
        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let right = normalize3(cam_right);
        let up = normalize3(cam_up);
        let inv_scale = 1.0 / stencil_scale.max(1e-3);
        let (sa, ca) = stencil_angle_rad.sin_cos();
        let rgba_valid = stencil_rgba.filter(|b| stencil_w > 0 && stencil_h > 0 && b.len() >= (stencil_w * stencil_h * 4) as usize);
        let rgba_opaque_luma_mask = rgba_valid.is_some_and(|bytes| {
            let n = (stencil_w * stencil_h) as usize;
            let step = (n / 1024).max(1);
            let mut has_transparent = false;
            let mut has_chroma = false;
            let mut i = 0;
            while i < n {
                let o = i * 4;
                if bytes[o + 3] < 250 {
                    has_transparent = true;
                    break;
                }
                let r = bytes[o] as i32;
                let g = bytes[o + 1] as i32;
                let b = bytes[o + 2] as i32;
                if (r - g).abs() > 8 || (g - b).abs() > 8 {
                    has_chroma = true;
                }
                i += step;
            }
            !has_transparent && !has_chroma
        });

        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_ref,
            bvh_ref,
            pbvh_ref,
            strict_inside_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            center,
            brush.radius,
            brush.strength,
            brush.falloff,
            brush.symmetry,
            brush.front_face_normal,
            brush.front_face_min_dot,
            |idx, w_falloff, pos, _nrm| {
                let d = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
                let px_u = (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) * inv_scale;
                let px_v = (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) * inv_scale;
                let u = (px_u * ca - px_v * sa) + 0.5;
                let v = (px_u * sa + px_v * ca) + 0.5;
                let (sr, sg, sb, mask_a) = if let Some(bytes) = rgba_valid {
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        return;
                    }
                    let sx = ((u * stencil_w as f32) as u32).min(stencil_w - 1);
                    let sy = (((1.0 - v) * stencil_h as f32) as u32).min(stencil_h - 1);
                    let off = ((sy * stencil_w + sx) * 4) as usize;
                    let r = bytes[off] as f32 / 255.0;
                    let g = bytes[off + 1] as f32 / 255.0;
                    let b = bytes[off + 2] as f32 / 255.0;
                    let a_byte = bytes[off + 3] as f32 / 255.0;
                    if rgba_opaque_luma_mask {
                        let lum = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0);
                        (brush.base_color[0], brush.base_color[1], brush.base_color[2], lum)
                    } else {
                        (r, g, b, a_byte)
                    }
                } else if let Some(stamp) = &alpha_stamp {
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        return;
                    }
                    let pat = stamp.sample(u, 1.0 - v).clamp(0.0, 1.0);
                    (brush.base_color[0], brush.base_color[1], brush.base_color[2], pat)
                } else {
                    let pat = eval_procedural_stencil(pattern_code, u, v);
                    (brush.base_color[0], brush.base_color[1], brush.base_color[2], pat)
                };
                let a = (w_falloff * mask_a).clamp(0.0, 1.0);
                if a <= 1e-5 {
                    return;
                }
                if let Some(su) = &mut stroke_undo {
                    let wd = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if wd < su.touched.len() && (su.touched[wd] & bit) == 0 {
                        su.touched[wd] |= bit;
                        su.entries.push((
                            idx,
                            (
                                paint_alpha.data[idx],
                                channels.base_color.data[idx],
                                channels.metallic.data[idx],
                                channels.roughness.data[idx],
                                channels.height.data[idx],
                                read_emissive_or_default(&channels.emissive, idx),
                            ),
                        ));
                    }
                }
                if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], a);
                    paint_alpha.data[idx][0] = na;
                    let c = &mut channels.base_color.data[idx];
                    c[0] += (sr - c[0]) * bw;
                    c[1] += (sg - c[1]) * bw;
                    c[2] += (sb - c[2]) * bw;
                }
                if brush.channels.contains(PbrChannelMask::OPACITY) {
                    let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], a);
                    channels.metallic.data[idx][3] = na;
                    channels.base_color.data[idx][3] += (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                }
                if brush.channels.contains(PbrChannelMask::METALLIC) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], a);
                    paint_alpha.data[idx][1] = na;
                    let m = &mut channels.metallic.data[idx];
                    let v = m[0] + (brush.metallic - m[0]) * bw;
                    m[0] = v;
                    m[1] = v;
                    m[2] = v;
                }
                if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], a);
                    paint_alpha.data[idx][2] = na;
                    let v = channels.roughness.data[idx][0] + (brush.roughness - channels.roughness.data[idx][0]) * bw;
                    channels.roughness.data[idx] = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::HEIGHT) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], a);
                    paint_alpha.data[idx][3] = na;
                    let ht = (0.5 + (brush.height - 0.5) * mask_a).clamp(0.0, 1.0);
                    let v = channels.height.data[idx][0] + (ht - channels.height.data[idx][0]) * bw;
                    channels.height.data[idx] = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                    let c = &mut channels.emissive.data[idx];
                    let (na, bw) = accum_channel_alpha(c[3], a);
                    c[0] += (brush.emissive[0] - c[0]) * bw;
                    c[1] += (brush.emissive[1] - c[1]) * bw;
                    c[2] += (brush.emissive[2] - c[2]) * bw;
                    c[3] = na;
                }
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            layer.cache_dirty = true;
            if let Some(su) = &mut stroke_undo {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
            self.stroke_undo = stroke_undo;
            self.note_layer_edit(layer_id);
            let ch_mask = pack_channels_for_pbr_mask(brush.channels, false);
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                None => [x0, y0, x1, y1],
            });
            self.dirty_tiles.mark_rect(x0, y0, x1, y1);
            self.dirty_channels |= ch_mask;
        } else if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
        }
        hits
    }

    /// Builds a channel-packed export texture for major game engines & pipelines:
    /// - `0` = **Unreal Engine ORM** (`R = AO`, `G = Roughness`, `B = Metallic`, `A = 1`)
    /// - `1` = **Unity HDRP/URP MaskMap** (`R = Metallic`, `G = AO`, `B = 0.5`, `A = 1 - Roughness`)
    /// - `2` = **glTF MetallicRoughness** (`R = 1`, `G = Roughness`, `B = Metallic`, `A = 1`)
    pub fn build_packed_export_tex(&self, preset_code: u32) -> Tex2D {
        let w = self.width;
        let h = self.height;
        let mut out = Tex2D::new(w, h, [1.0, 1.0, 1.0, 1.0]);
        let ao = &self.composite.ao.data;
        let rg = &self.composite.roughness.data;
        let mt = &self.composite.metallic.data;
        let dst_p = out.data.as_mut_ptr() as usize;
        parallel_for(out.data.len(), 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            for i in s..e {
                let a = ao[i][0].clamp(0.0, 1.0);
                let r = rg[i][0].clamp(0.0, 1.0);
                let m = mt[i][0].clamp(0.0, 1.0);
                *dst.add(i) = match preset_code {
                    1 => [m, a, 0.5, (1.0 - r).clamp(0.0, 1.0)],
                    2 => [1.0, r, m, 1.0],
                    _ => [a, r, m, 1.0],
                };
            }
        });
        out
    }

    /// Sets a custom channel's fill value on a `Fill` layer.
    pub fn set_fill_custom_channel(&mut self, layer_id: u32, name: impl Into<String>, value: [f32; 4]) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false; };
        if let MaterialLayerKind::Fill { custom, .. } = &mut layer.kind {
            custom.insert(name.into(), value);
            layer.cache_dirty = true;
            self.mark_full_dirty();
            true
        } else {
            false
        }
    }

    /// Multi-channel 3D brush dab painting a named **Custom Channel** directly on a `Paint` layer (supports unclamped HDR!).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_custom_3d_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        channel_name: &str,
        center: [f32; 3],
        value: [f32; 4],
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
        symmetry: SymmetryFlags,
    ) -> u32 {
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let def_val = self.custom_channels.get(channel_name).map(|s| s.default_value).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let eff_front_face = self.brush_front_face;
        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return 0; };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        let ctex = channels
            .custom
            .entry(channel_name.to_string())
            .or_insert_with(|| Tex2D::new(w, h, [def_val[0], def_val[1], def_val[2], 0.0]));
        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let _ = paint_alpha;
        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_ref,
            bvh_ref,
            pbvh_ref,
            strict_inside_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            center,
            radius,
            strength,
            falloff,
            symmetry,
            eff_front_face,
            0.05,
            |idx, wt, _, _| {
                let c = &mut ctex.data[idx];
                let (new_a, bw) = accum_channel_alpha(c[3], wt);
                for k in 0..3 {
                    c[k] += (value[k] - c[k]) * bw;
                }
                c[3] = new_a;
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.mark_dirty_rect(x0, y0, x1, y1);
        }
        hits
    }

    /// Multi-Tile UDIM **2D Custom Channel Brush Dab**: paints a named custom channel in UV space
    /// without altering BaseColor, Roughness, Metallic, Height, or Emissive.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_custom_2d_udim_dab(
        &mut self,
        layer_id: u32,
        channel_name: &str,
        u: f32,
        v: f32,
        value: [f32; 4],
        radius_uv: f32,
        strength: f32,
        falloff: FalloffCurve,
        eraser: bool,
    ) -> u32 {
        if !u.is_finite() || !v.is_finite() || !radius_uv.is_finite() || radius_uv <= 0.0 {
            return 0;
        }
        let w = self.width;
        let h = self.height;
        let tw = self.tile_width() as f32;
        let th = self.tile_height() as f32;
        let cx = (u.clamp(0.0, self.udim_cols as f32) * tw).clamp(0.0, w as f32);
        let cy = (v.clamp(0.0, self.udim_rows as f32) * th).clamp(0.0, h as f32);
        let rx = (radius_uv * tw).max(1.0);
        let ry = (radius_uv * th).max(1.0);
        let x0 = ((cx - rx).floor() as i32).clamp(0, w as i32 - 1) as u32;
        let y0 = ((cy - ry).floor() as i32).clamp(0, h as i32 - 1) as u32;
        let x1 = ((cx + rx).ceil() as i32).clamp(0, w as i32) as u32;
        let y1 = ((cy + ry).ceil() as i32).clamp(0, h as i32) as u32;
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }
        let hardness = self.brush_falloff_hardness.clamp(0.0, 1.0);
        let alpha_stamp = self.brush_alpha.clone();
        let (ang_s, ang_c) = self.brush_angle_rad.sin_cos();
        let def_val = self.custom_channels.get(channel_name).map(|s| s.default_value).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, .. } = &mut layer.kind else { return 0; };
        let channels = std::sync::Arc::make_mut(channels);
        let ctex = channels
            .custom
            .entry(channel_name.to_string())
            .or_insert_with(|| Tex2D::new(w, h, [def_val[0], def_val[1], def_val[2], 0.0]));
        let inv_rx = 1.0 / rx;
        let inv_ry = 1.0 / ry;
        let str_clamped = strength.clamp(0.0, 1.0);
        let mut painted = 0u32;
        for py in y0..y1 {
            let dy = (py as f32 + 0.5 - cy) * inv_ry;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5 - cx) * inv_rx;
                let d = (dx * dx + dy * dy).sqrt();
                if d > 1.0 {
                    continue;
                }
                let mut a = (eval_falloff_with_hardness(falloff, d, hardness) * str_clamped).clamp(0.0, 1.0);
                if let Some(stamp) = &alpha_stamp {
                    let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                    let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                    a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                }
                if a <= 1e-6 {
                    continue;
                }
                let idx = (py * w + px) as usize;
                let c = &mut ctex.data[idx];
                if eraser {
                    c[3] = (c[3] * (1.0 - a)).clamp(0.0, 1.0);
                } else {
                    let (new_a, bw) = accum_channel_alpha(c[3], a);
                    for k in 0..3 {
                        c[k] += (value[k] - c[k]) * bw;
                    }
                    c[3] = new_a;
                }
                painted += 1;
            }
        }
        if painted > 0 {
            layer.cache_dirty = true;
            self.mark_dirty_rect(x0, y0, x1, y1);
        }
        painted
    }

    pub fn invalidate_layer_caches(&mut self) {
        fn mark(list: &mut [MaterialLayer]) {
            for l in list.iter_mut() {
                l.cache_dirty = true;
                if let MaterialLayerKind::Group { children, .. } = &mut l.kind {
                    mark(children);
                }
            }
        }
        mark(&mut self.layers);
        self.mark_full_dirty();
    }

    pub fn set_mesh_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>) {
        self.mesh_maps = maps;
        self.invalidate_layer_caches();
    }

    pub fn merge_mesh_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>) {
        for (k, v) in maps {
            self.mesh_maps.insert(k, v);
        }
        self.invalidate_layer_caches();
    }

    pub fn mark_full_dirty(&mut self) {
        self.dirty_rect = Some([0, 0, self.width, self.height]);
        self.dirty_tiles.mark_all();
        self.dirty_channels = PACK_CH_ALL;
        self.last_edited_layer_id = None;
        if let Some(bc) = &mut self.below_cache {
            bc.invalidate();
        }
    }

    pub fn mark_dirty_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        self.mark_dirty_rect_channels(x0, y0, x1, y1, PACK_CH_ALL);
    }

    pub fn mark_dirty_rect_channels(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, channels: u32) {
        self.mark_rect_for_edit(x0, y0, x1, y1, channels, None);
    }

    fn mark_rect_for_edit(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, channels: u32, edit: Option<u32>) {
        let nx0 = x0.min(self.width);
        let ny0 = y0.min(self.height);
        let nx1 = x1.min(self.width);
        let ny1 = y1.min(self.height);
        if nx0 >= nx1 || ny0 >= ny1 {
            return;
        }
        self.dirty_rect = Some(match self.dirty_rect {
            Some([ax0, ay0, ax1, ay1]) => [ax0.min(nx0), ay0.min(ny0), ax1.max(nx1), ay1.max(ny1)],
            None => [nx0, ny0, nx1, ny1],
        });
        self.dirty_tiles.mark_rect(nx0, ny0, nx1, ny1);
        self.dirty_channels |= channels;
        if let Some(id) = edit {
            self.note_layer_edit(id);
            return;
        }
        self.last_edited_layer_id = None;
        if let Some(bc) = &mut self.below_cache {
            bc.invalidate();
        }
    }

    #[inline]
    fn note_layer_edit(&mut self, layer_id: u32) {
        match self.last_edited_layer_id {
            Some(prev) if prev == layer_id => {}
            _ => {
                if let Some(bc) = &mut self.below_cache {
                    if bc.active_layer_id != layer_id {
                        bc.invalidate();
                    }
                }
                self.last_edited_layer_id = Some(layer_id);
            }
        }
    }

    pub fn last_eval_layer_pass_count(&self) -> u32 {
        self.last_eval_layer_passes
    }

    pub fn dirty_tile_count(&self) -> u32 {
        self.dirty_tiles.dirty_count()
    }

    pub fn last_eval_tile_count(&self) -> u32 {
        self.last_eval_tiles.dirty_count()
    }

    pub fn add_fill_layer(
        &mut self,
        name: impl Into<String>,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
        height: f32,
    ) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            channels: PbrChannelMask::ALL,
            channel_overrides: ChannelBlendOverrides::default(),
            projection: ProjectionMode::Uv,
            triplanar_hardness: 4.0,
            projection_tiling: 1.0,
            uv_offset: [0.0, 0.0],
            uv_rotation_rad: 0.0,
            tile_edge_blend: 0.0,
            kind: MaterialLayerKind::Fill {
                base_color,
                metallic,
                roughness,
                height,
                emissive: [0.0; 3],
                projection: ProjectionMode::Uv,
                tiling: 1.0,
                custom: BTreeMap::new(),
                maps: None,
            },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        });
        self.mark_full_dirty();
        id
    }

    fn blank_paint_planes(&mut self) -> (std::sync::Arc<PbrTextureSet>, std::sync::Arc<Tex2D>) {
        use std::sync::Arc;
        if self.custom_channels.is_empty() {
            if let (Some(pbr), Some(alpha)) = (self.blank_paint.0.upgrade(), self.blank_paint.1.upgrade()) {
                if alpha.width == self.width && alpha.height == self.height {
                    return (pbr, alpha);
                }
            }
        }
        let mut pbr = PbrTextureSet::new_for_paint(self.width, self.height);
        for (cname, spec) in &self.custom_channels {
            let dv = spec.default_value;
            pbr.custom.insert(cname.clone(), Tex2D::new(self.width, self.height, [dv[0], dv[1], dv[2], 0.0]));
        }
        let planes = (Arc::new(pbr), Arc::new(Tex2D::new(self.width, self.height, [0.0; 4])));
        if self.custom_channels.is_empty() {
            self.blank_paint = (Arc::downgrade(&planes.0), Arc::downgrade(&planes.1));
        }
        planes
    }

    pub fn add_paint_layer(&mut self, name: impl Into<String>) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let (channels, paint_alpha) = self.blank_paint_planes();
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            channels: PbrChannelMask::ALL,
            channel_overrides: ChannelBlendOverrides::default(),
            projection: ProjectionMode::Uv,
            triplanar_hardness: 4.0,
            projection_tiling: 1.0,
            uv_offset: [0.0, 0.0],
            uv_rotation_rad: 0.0,
            tile_edge_blend: 0.0,
            kind: MaterialLayerKind::Paint { channels, paint_alpha },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        });
        self.mark_full_dirty();
        id
    }

    /// Duplicates a top-level layer (including its paint maps & mask stack) directly above the source layer.
    pub fn duplicate_layer(&mut self, layer_id: u32) -> Option<u32> {
        let pos = self.layers.iter().position(|l| l.id == layer_id)?;
        let mut cloned = self.layers[pos].clone_for_undo();
        let new_id = self.next_id;
        self.next_id += 1;
        cloned.id = new_id;
        cloned.name = format!("{} Copy", cloned.name);
        self.layers.insert(pos + 1, cloned);
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        Some(new_id)
    }

    /// Samples composited PBR channels `(r, g, b, metallic, roughness, height)` at a 3D world point on `mesh`.
    pub fn sample_pbr_at_world(&self, mesh: &Mesh, pos: [f32; 3]) -> Option<[f32; 6]> {
        let tc = mesh.geom.tri_count();
        if tc == 0 || self.width == 0 || self.height == 0 {
            return None;
        }
        let corner_uvs = (self.cached_tri_uvs.len() == tc * 3)
            .then_some(self.cached_tri_uvs.as_slice())
            .or_else(|| mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3));
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let fallback_uvs = if corner_uvs.is_none() && vert_uvs.is_none() && mesh.attrs.uv0_corner().is_some() {
            Some(mesh.extract_triangle_uvs())
        } else {
            None
        };
        let eff_cu = corner_uvs.or(fallback_uvs.as_deref());
        let g = &mesh.geom;
        let mut best_d2 = f32::MAX;
        let mut best_uv = [0.0f32; 2];
        let mut found = false;

        let test_tri = |t: usize, best_d2: &mut f32, best_uv: &mut [f32; 2], found: &mut bool| {
            let tb = t * 3;
            let i0 = g.tri_indices[tb] as usize;
            let i1 = g.tri_indices[tb + 1] as usize;
            let i2 = g.tri_indices[tb + 2] as usize;
            let a = [g.px[i0], g.py[i0], g.pz[i0]];
            let b = [g.px[i1], g.py[i1], g.pz[i1]];
            let c = [g.px[i2], g.py[i2], g.pz[i2]];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let ap = [pos[0] - a[0], pos[1] - a[1], pos[2] - a[2]];
            let d00 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            let d01 = ab[0] * ac[0] + ab[1] * ac[1] + ab[2] * ac[2];
            let d11 = ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2];
            let d20 = ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2];
            let d21 = ap[0] * ac[0] + ap[1] * ac[1] + ap[2] * ac[2];
            let denom = d00 * d11 - d01 * d01;
            if denom.abs() < 1e-12 {
                return;
            }
            let v = ((d11 * d20 - d01 * d21) / denom).clamp(0.0, 1.0);
            let w = ((d00 * d21 - d01 * d20) / denom).clamp(0.0, 1.0);
            let (v, w) = if v + w > 1.0 {
                let s = v + w;
                (v / s, w / s)
            } else {
                (v, w)
            };
            let u = 1.0 - v - w;
            let qx = a[0] * u + b[0] * v + c[0] * w;
            let qy = a[1] * u + b[1] * v + c[1] * w;
            let qz = a[2] * u + b[2] * v + c[2] * w;
            let dx = pos[0] - qx;
            let dy = pos[1] - qy;
            let dz = pos[2] - qz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < *best_d2 {
                let (uv0, uv1, uv2) = if let Some(cu) = eff_cu {
                    (cu[tb], cu[tb + 1], cu[tb + 2])
                } else if let Some(vu) = vert_uvs {
                    if i0 >= vu.len() || i1 >= vu.len() || i2 >= vu.len() {
                        return;
                    }
                    (vu[i0], vu[i1], vu[i2])
                } else if g.moonshine_vertices.len() > i0.max(i1).max(i2) {
                    (
                        [g.moonshine_vertices[i0].uv0_u, g.moonshine_vertices[i0].uv0_v],
                        [g.moonshine_vertices[i1].uv0_u, g.moonshine_vertices[i1].uv0_v],
                        [g.moonshine_vertices[i2].uv0_u, g.moonshine_vertices[i2].uv0_v],
                    )
                } else {
                    return;
                };
                *best_d2 = d2;
                *best_uv = [
                    uv0[0] * u + uv1[0] * v + uv2[0] * w,
                    uv0[1] * u + uv1[1] * v + uv2[1] * w,
                ];
                *found = true;
            }
        };

        let mut searched_bvh = false;
        if mesh.ray_bvh.is_valid() {
            let diag = {
                let (bmin, bmax) = (mesh.geom.aabb.min, mesh.geom.aabb.max);
                if bmin[0].is_finite() && bmax[0].is_finite() {
                    let dx = bmax[0] - bmin[0];
                    let dy = bmax[1] - bmin[1];
                    let dz = bmax[2] - bmin[2];
                    (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3)
                } else {
                    1.0
                }
            };
            let mut cand_tris = Vec::new();
            for &frac in &[0.005f32, 0.02, 0.08, 0.25] {
                let rad = diag * frac;
                if mesh.ray_bvh.query_sphere(pos, rad, &mut cand_tris) && !cand_tris.is_empty() {
                    for &t in &cand_tris {
                        let ti = t as usize;
                        if ti < tc {
                            test_tri(ti, &mut best_d2, &mut best_uv, &mut found);
                        }
                    }
                    if found && best_d2 <= rad * rad {
                        searched_bvh = true;
                        break;
                    }
                }
            }
        }
        if !searched_bvh {
            for t in 0..tc {
                test_tri(t, &mut best_d2, &mut best_uv, &mut found);
            }
        }
        if !found {
            return None;
        }
        let (px, py) = uv_to_atlas_px(best_uv, self.width, self.height, self.udim_cols, self.udim_rows);
        let idx = py * self.width as usize + px;
        let bc = self.composite.base_color.data[idx];
        let met = self.composite.metallic.data[idx][0];
        let rough = self.composite.roughness.data[idx][0];
        let h = self.composite.height.data[idx][0];
        Some([bc[0], bc[1], bc[2], met, rough, h])
    }

    /// Removes a layer by `layer_id` (recursing into nested `Group` folders), returning `true` if removed.
    pub fn remove_layer(&mut self, layer_id: u32) -> bool {
        if !remove_layer_recursive(&mut self.layers, layer_id) {
            return false;
        }
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        true
    }

    /// Moves `layer_id` into `group_id` (or back to the top-level root when `group_id == 0`).
    /// Prevents moving a group into itself or one of its own descendants.
    pub fn move_layer_into_group(&mut self, layer_id: u32, group_id: u32) -> bool {
        if layer_id == group_id {
            return false;
        }
        if group_id != 0 {
            let Some(src) = find_layer_ref(&self.layers, layer_id) else {
                return false;
            };
            if layer_contains_id(src, group_id) {
                return false;
            }
            if !matches!(
                find_layer_ref(&self.layers, group_id).map(|l| &l.kind),
                Some(MaterialLayerKind::Group { .. })
            ) {
                return false;
            }
        }
        let Some(extracted) = take_layer_recursive(&mut self.layers, layer_id) else {
            return false;
        };
        if group_id == 0 {
            self.layers.push(extracted);
        } else if let Some(MaterialLayerKind::Group { children, .. }) =
            find_layer_mut(&mut self.layers, group_id).map(|g| &mut g.kind)
        {
            children.push(extracted);
        } else {
            self.layers.push(extracted);
            return false;
        }
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        true
    }

    /// Total flattened layer count including nested `Group` children (parent before children).
    pub fn flat_layer_count(&self) -> usize {
        count_layers_recursive(&self.layers)
    }

    /// Returns `(layer, depth, parent_group_id)` for flattened index `idx` (`parent_group_id == 0` at root).
    pub fn flat_layer_at(&self, idx: usize) -> Option<(&MaterialLayer, u32, u32)> {
        let mut rem = idx;
        find_flat_layer(&self.layers, 0, 0, &mut rem)
    }

    /// Imports an OpenPBR MaterialX (`.mtlx`) XML document as a new named Fill layer on this stack.
    pub fn import_openpbr_materialx_layer(&mut self, xml: &str) -> Result<u32, String> {
        let desc = crate::io_scene::import_openpbr_materialx(xml)?;
        let name = if desc.name.trim().is_empty() {
            "MaterialX".to_string()
        } else {
            desc.name.clone()
        };
        let id = self.add_fill_layer(
            name,
            [
                desc.base_color[0].clamp(0.0, 1.0),
                desc.base_color[1].clamp(0.0, 1.0),
                desc.base_color[2].clamp(0.0, 1.0),
                desc.geometry_opacity.clamp(0.0, 1.0),
            ],
            desc.base_metalness.clamp(0.0, 1.0),
            desc.specular_roughness.clamp(0.02, 1.0),
            0.5,
        );
        if let Some(layer) = self.get_layer_mut(id) {
            if let MaterialLayerKind::Fill { emissive, .. } = &mut layer.kind {
                let lum = desc.emission_luminance.max(0.0);
                *emissive = [
                    desc.emission_color[0] * lum,
                    desc.emission_color[1] * lum,
                    desc.emission_color[2] * lum,
                ];
                if lum > 1e-4 {
                    layer.channels = PbrChannelMask(layer.channels.0 | PbrChannelMask::EMISSIVE.0);
                }
            }
            layer.cache_dirty = true;
        }
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        Ok(id)
    }

    /// Reorders a top-level layer from `from_idx` to `to_idx`.
    pub fn move_layer(&mut self, from_idx: usize, to_idx: usize) -> bool {
        if from_idx >= self.layers.len() || to_idx >= self.layers.len() {
            return false;
        }
        if from_idx == to_idx {
            return true;
        }
        let item = self.layers.remove(from_idx);
        self.layers.insert(to_idx, item);
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        true
    }

    /// Copies (bilinearly resampling if dimensions differ) an existing `Tex2D` image into a `Paint`
    /// layer channel (`0=BaseColor, 1=Metallic, 2=Roughness, 3=Height, 4=Normal, 5=AO, 6=Emissive`)
    /// and marks the paint layer opaque (`paint_alpha = 1.0`), enabling painting directly on top of
    /// imported hand-painted textures!
    pub fn load_tex_into_paint_layer(&mut self, layer_id: u32, channel_id: u32, src: &Tex2D) -> bool {
        let w = self.width;
        let h = self.height;
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return false;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            return false;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        let dst = match channel_id {
            0 => &mut channels.base_color,
            1 => &mut channels.metallic,
            2 => &mut channels.roughness,
            3 => &mut channels.height,
            4 => {
                channels.normal.ensure_allocated(PbrTextureSet::DEFAULT_NORMAL);
                &mut channels.normal
            }
            5 => {
                channels.ao.ensure_allocated(PbrTextureSet::DEFAULT_AO);
                &mut channels.ao
            }
            6 => {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
                &mut channels.emissive
            }
            _ => return false,
        };
        if src.width == w && src.height == h {
            dst.data.copy_from_slice(&src.data);
        } else {
            for y in 0..h {
                let v = (y as f32 + 0.5) / h as f32;
                for x in 0..w {
                    let u = (x as f32 + 0.5) / w as f32;
                    dst.data[(y * w + x) as usize] = src.sample_clamp(u, v);
                }
            }
        }
        for px in &mut paint_alpha.data {
            *px = [1.0, 1.0, 1.0, 1.0];
        }
        layer.cache_dirty = true;
        self.mark_full_dirty();
        true
    }

    /// Direct 2D UV canvas multi-channel brush dab (for painting inside the 2D UV editor panel).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_2d_dab(
        &mut self,
        layer_id: u32,
        u: f32,
        v: f32,
        brush: MultiChannelBrush,
        radius_uv: f32,
        record_undo: bool,
    ) -> u32 {
        if !u.is_finite() || !v.is_finite() || !radius_uv.is_finite() || radius_uv <= 0.0 {
            return 0;
        }
        let w = self.width;
        let h = self.height;
        let cx = u.clamp(0.0, 1.0) * w as f32;
        let cy = (1.0 - v.clamp(0.0, 1.0)) * h as f32;
        let rx = (radius_uv * w as f32).max(1.0);
        let ry = (radius_uv * h as f32).max(1.0);
        let x0 = ((cx - rx).floor() as i32).clamp(0, w as i32 - 1) as u32;
        let y0 = ((cy - ry).floor() as i32).clamp(0, h as i32 - 1) as u32;
        let x1 = ((cx + rx).ceil() as i32).clamp(0, w as i32) as u32;
        let y1 = ((cy + ry).ceil() as i32).clamp(0, h as i32) as u32;
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }
        if record_undo {
            if let Some(layer) = self.get_layer_mut(layer_id) {
                if let MaterialLayerKind::Paint { channels, paint_alpha } = &layer.kind {
                    let rw = (x1 - x0) as usize;
                    let rh = (y1 - y0) as usize;
                    let cap = rw * rh;
                    let has_em = !channels.emissive.data.is_empty() || brush.channels.contains(PbrChannelMask::EMISSIVE);
                    let mut ppa = Vec::with_capacity(cap);
                    let mut pbc = Vec::with_capacity(cap);
                    let mut pmt = Vec::with_capacity(cap);
                    let mut prg = Vec::with_capacity(cap);
                    let mut pht = Vec::with_capacity(cap);
                    let mut pem = if has_em { Vec::with_capacity(cap) } else { Vec::new() };
                    for py in y0..y1 {
                        for px in x0..x1 {
                            let idx = (py * w + px) as usize;
                            ppa.push(paint_alpha.data[idx]);
                            pbc.push(channels.base_color.data[idx]);
                            pmt.push(channels.metallic.data[idx]);
                            prg.push(channels.roughness.data[idx]);
                            pht.push(channels.height.data[idx]);
                            if has_em {
                                pem.push(read_emissive_or_default(&channels.emissive, idx));
                            }
                        }
                    }
                    self.undo_stack.push(MaterialUndoPatch {
                        layer_id,
                        is_mask: false,
                        rect: [x0, y0, x1, y1],
                        prev_alpha: ppa,
                        prev_bc: pbc,
                        prev_mt: pmt,
                        prev_rg: prg,
                        prev_ht: pht,
                        prev_em: pem,
                        prev_custom: BTreeMap::new(),
                        sparse_entries: Vec::new(),
                        snapshot_layers: None,
                        snapshot_dims: None,
                    });
                    self.redo_stack.clear();
                }
            }
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return 0;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            return 0;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }
        let mut painted = 0u32;
        let inv_rx = 1.0 / rx;
        let inv_ry = 1.0 / ry;
        let strength = brush.strength.clamp(0.0, 1.0);
        for py in y0..y1 {
            let dy = (py as f32 + 0.5 - cy) * inv_ry;
            for px in x0..x1 {
                let dx = (px as f32 + 0.5 - cx) * inv_rx;
                let d = (dx * dx + dy * dy).sqrt();
                if d > 1.0 {
                    continue;
                }
                let a = (eval_falloff_curve(brush.falloff, d) * strength).clamp(0.0, 1.0);
                if a <= 1e-6 {
                    continue;
                }
                let idx = (py * w + px) as usize;
                if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], a);
                    paint_alpha.data[idx][0] = na;
                    let c = &mut channels.base_color.data[idx];
                    for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                }
                if brush.channels.contains(PbrChannelMask::OPACITY) {
                    let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], a);
                    channels.metallic.data[idx][3] = na;
                    channels.base_color.data[idx][3] += (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                }
                if brush.channels.contains(PbrChannelMask::METALLIC) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], a);
                    paint_alpha.data[idx][1] = na;
                    let m = &mut channels.metallic.data[idx];
                    let v = m[0] + (brush.metallic - m[0]) * bw;
                    m[0] = v;
                    m[1] = v;
                    m[2] = v;
                }
                if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], a);
                    paint_alpha.data[idx][2] = na;
                    let v = channels.roughness.data[idx][0] + (brush.roughness - channels.roughness.data[idx][0]) * bw;
                    channels.roughness.data[idx] = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::HEIGHT) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], a);
                    paint_alpha.data[idx][3] = na;
                    let v = channels.height.data[idx][0] + (brush.height - channels.height.data[idx][0]) * bw;
                    channels.height.data[idx] = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                    let em = &mut channels.emissive.data[idx];
                    let (na, bw) = accum_channel_alpha(em[3], a);
                    for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                    em[3] = na;
                }
                painted += 1;
            }
        }
        // Painting changes coverage and channel data, never the independent mask stack.
        if painted > 0 {
            self.mark_rect_for_edit(x0, y0, x1, y1, pack_channels_for_pbr_mask(brush.channels, false), Some(layer_id));
        }
        painted
    }

    pub fn add_procedural_layer(&mut self, name: impl Into<String>, graph: MaterialGraph) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            channels: PbrChannelMask::ALL,
            channel_overrides: ChannelBlendOverrides::default(),
            projection: ProjectionMode::Uv,
            triplanar_hardness: 4.0,
            projection_tiling: 1.0,
            uv_offset: [0.0, 0.0],
            uv_rotation_rad: 0.0,
            tile_edge_blend: 0.0,
            kind: MaterialLayerKind::ProceduralGraph { graph },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        });
        self.mark_full_dirty();
        id
    }

    pub fn add_adjustment_layer(&mut self, name: impl Into<String>, filter: LayerFilter) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            channels: PbrChannelMask::BASE_COLOR,
            channel_overrides: ChannelBlendOverrides::default(),
            projection: ProjectionMode::Uv,
            triplanar_hardness: 4.0,
            projection_tiling: 1.0,
            uv_offset: [0.0, 0.0],
            uv_rotation_rad: 0.0,
            tile_edge_blend: 0.0,
            kind: MaterialLayerKind::Adjustment { filter },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        });
        self.mark_full_dirty();
        id
    }

    pub fn add_group_layer(&mut self, name: impl Into<String>, children: Vec<MaterialLayer>, pass_through: bool) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: if pass_through { LayerBlendMode::PassThrough } else { LayerBlendMode::Normal },
            channels: PbrChannelMask::ALL,
            channel_overrides: ChannelBlendOverrides::default(),
            projection: ProjectionMode::Uv,
            triplanar_hardness: 4.0,
            projection_tiling: 1.0,
            uv_offset: [0.0, 0.0],
            uv_rotation_rad: 0.0,
            tile_edge_blend: 0.0,
            kind: MaterialLayerKind::Group { children, pass_through },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
        });
        self.mark_full_dirty();
        id
    }

    pub fn get_layer_mut(&mut self, id: u32) -> Option<&mut MaterialLayer> {
        find_layer_mut(&mut self.layers, id)
    }

    /// Multi-channel 3D-to-2D projection brush dab onto a `Paint` layer (paints ALL enabled PBR channels at once!).
    pub fn paint_3d_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        center: [f32; 3],
        brush: MultiChannelBrush,
    ) -> u32 {
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let dirty_tiles = &mut self.dirty_tiles;
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return 0; };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }

        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_ref,
            bvh_ref,
            pbvh_ref,
            strict_inside_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            center,
            brush.radius,
            brush.strength,
            brush.falloff,
            brush.symmetry,
            brush.front_face_normal,
            brush.front_face_min_dot,
            |idx, wt, _, _| {
                dirty_tiles.mark_tile((idx % wu) as u32 >> DIRTY_TILE_SHIFT, (idx / wu) as u32 >> DIRTY_TILE_SHIFT);
                if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], wt);
                    paint_alpha.data[idx][0] = na;
                    let c = &mut channels.base_color.data[idx];
                    for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                }
                if brush.channels.contains(PbrChannelMask::OPACITY) {
                    let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], wt);
                    channels.metallic.data[idx][3] = na;
                    channels.base_color.data[idx][3] += (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                }
                if brush.channels.contains(PbrChannelMask::METALLIC) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], wt);
                    paint_alpha.data[idx][1] = na;
                    let m = &mut channels.metallic.data[idx];
                    let v = m[0] + (brush.metallic - m[0]) * bw;
                    m[0] = v;
                    m[1] = v;
                    m[2] = v;
                }
                if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], wt);
                    paint_alpha.data[idx][2] = na;
                    let r = &mut channels.roughness.data[idx];
                    let v = r[0] + (brush.roughness - r[0]) * bw;
                    *r = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::HEIGHT) {
                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], wt);
                    paint_alpha.data[idx][3] = na;
                    let hh = &mut channels.height.data[idx];
                    let v = hh[0] + (brush.height - hh[0]) * bw;
                    *hh = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                    let em = &mut channels.emissive.data[idx];
                    let (na, bw) = accum_channel_alpha(em[3], wt);
                    for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                    em[3] = na;
                }
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                None => [x0, y0, x1, y1],
            });
            self.dirty_channels |= pack_channels_for_pbr_mask(brush.channels, false);
            self.note_layer_edit(layer_id);
        }
        hits
    }

    /// **3D Hard-Edged Oriented Box / Decal Projection Paint**: projects a crisp 3D rectangle/box
    /// `(origin, right_axis, up_axis, fwd_axis, half_extents)` directly from 3D world space onto UV texels
    /// via exact barycentric triangle rasterization (with optional front-face normal gating `dot(N, fwd) >= min_ndotf`).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_box_projection(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        origin: [f32; 3],
        right_axis: [f32; 3],
        up_axis: [f32; 3],
        fwd_axis: [f32; 3],
        half_extents: [f32; 3],
        min_ndotf: f32,
        brush: MultiChannelBrush,
    ) -> u32 {
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let wu = w as usize;
        let tc = mesh.geom.tri_count();
        if tc == 0 { return 0; }
        let corner_uvs = (self.cached_tri_uvs.len() == tc * 3)
            .then_some(self.cached_tri_uvs.as_slice())
            .or_else(|| mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3));
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        if corner_uvs.is_none() && vert_uvs.is_none() { return 0; }
        let dirty_tiles = &mut self.dirty_tiles;
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return 0; };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }

        let r_ax = normalize3(right_axis);
        let u_ax = normalize3(up_axis);
        let f_ax = normalize3(fwd_axis);
        let g = &mesh.geom;
        let mut hits = 0u32;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
        let box_rad = (half_extents[0] * half_extents[0]
            + half_extents[1] * half_extents[1]
            + half_extents[2] * half_extents[2])
            .sqrt()
            .max(1e-4);
        let mut cand_tris: Vec<u32> = Vec::new();
        let use_bvh = mesh.ray_bvh.is_valid() && mesh.ray_bvh.query_sphere(origin, box_rad, &mut cand_tris);
        let iter_count = if use_bvh { cand_tris.len() } else { tc };

        for iter_i in 0..iter_count {
            let t = if use_bvh { cand_tris[iter_i] as usize } else { iter_i };
            if t >= tc { continue; }
            let tb = t * 3;
            let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
            let uvs = if let Some(cu) = corner_uvs {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                [vu[a], vu[b], vu[c]]
            } else { continue; };

            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if denom.abs() < 1e-8 { continue; }
            let inv_d = 1.0 / denom;
            let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(0, w as i32 - 1) as u32;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(0, w as i32 - 1) as u32;
            let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(0, h as i32 - 1) as u32;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(0, h as i32 - 1) as u32;
            let dl0_dx = (p1[1] - p2[1]) * inv_d;
            let dl1_dx = (p2[1] - p0[1]) * inv_d;
            let dl0_dy = (p2[0] - p1[0]) * inv_d;
            let dl1_dy = (p0[0] - p2[0]) * inv_d;
            // Analytic world-space-per-texel gradient (fwidth) for silky 1-texel anti-aliased hard edges!
            let lax = (g.px[a] - origin[0]) * r_ax[0] + (g.py[a] - origin[1]) * r_ax[1] + (g.pz[a] - origin[2]) * r_ax[2];
            let lbx = (g.px[b] - origin[0]) * r_ax[0] + (g.py[b] - origin[1]) * r_ax[1] + (g.pz[b] - origin[2]) * r_ax[2];
            let lcx = (g.px[c] - origin[0]) * r_ax[0] + (g.py[c] - origin[1]) * r_ax[1] + (g.pz[c] - origin[2]) * r_ax[2];
            let dlx_dx = (lax - lcx) * dl0_dx + (lbx - lcx) * dl1_dx;
            let dlx_dy = (lax - lcx) * dl0_dy + (lbx - lcx) * dl1_dy;
            let aa_x = (dlx_dx * dlx_dx + dlx_dy * dlx_dy).sqrt().max(1e-4);

            let lay = (g.px[a] - origin[0]) * u_ax[0] + (g.py[a] - origin[1]) * u_ax[1] + (g.pz[a] - origin[2]) * u_ax[2];
            let lby = (g.px[b] - origin[0]) * u_ax[0] + (g.py[b] - origin[1]) * u_ax[1] + (g.pz[b] - origin[2]) * u_ax[2];
            let lcy = (g.px[c] - origin[0]) * u_ax[0] + (g.py[c] - origin[1]) * u_ax[1] + (g.pz[c] - origin[2]) * u_ax[2];
            let dly_dx = (lay - lcy) * dl0_dx + (lby - lcy) * dl1_dx;
            let dly_dy = (lay - lcy) * dl0_dy + (lby - lcy) * dl1_dy;
            let aa_y = (dly_dx * dly_dx + dly_dy * dly_dy).sqrt().max(1e-4);

            let fx0 = x0 as f32 + 0.5;
            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                let row = py as usize * wu;
                for px in x0..=x1 {
                    let l2 = 1.0 - l0 - l1;
                    if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                        let wx = g.px[a] * l0 + g.px[b] * l1 + g.px[c] * l2 - origin[0];
                        let wy = g.py[a] * l0 + g.py[b] * l1 + g.py[c] * l2 - origin[1];
                        let wz = g.pz[a] * l0 + g.pz[b] * l1 + g.pz[c] * l2 - origin[2];
                        let lx = wx * r_ax[0] + wy * r_ax[1] + wz * r_ax[2];
                        let ly = wx * u_ax[0] + wy * u_ax[1] + wz * u_ax[2];
                        let lz = wx * f_ax[0] + wy * f_ax[1] + wz * f_ax[2];
                        let cov_x = ((half_extents[0] - lx.abs()) / aa_x + 0.5).clamp(0.0, 1.0);
                        let cov_y = ((half_extents[1] - ly.abs()) / aa_y + 0.5).clamp(0.0, 1.0);
                        let cov = cov_x * cov_y;
                        if cov > 1e-4 && lz.abs() <= half_extents[2] {
                            let nx = g.nx[a] * l0 + g.nx[b] * l1 + g.nx[c] * l2;
                            let ny = g.ny[a] * l0 + g.ny[b] * l1 + g.ny[c] * l2;
                            let nz = g.nz[a] * l0 + g.nz[b] * l1 + g.nz[c] * l2;
                            let ndf = nx * f_ax[0] + ny * f_ax[1] + nz * f_ax[2];
                            if ndf >= min_ndotf {
                                let idx = row + px as usize;
                                let wt = (brush.strength * cov).clamp(0.0, 1.0);
                                if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], wt);
                                    paint_alpha.data[idx][0] = na;
                                    let col = &mut channels.base_color.data[idx];
                                    for k in 0..3 { col[k] += (brush.base_color[k] - col[k]) * bw; }
                                }
                                if brush.channels.contains(PbrChannelMask::OPACITY) {
                                    let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], wt);
                                    channels.metallic.data[idx][3] = na;
                                    channels.base_color.data[idx][3] +=
                                        (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                                }
                                if brush.channels.contains(PbrChannelMask::METALLIC) {
                                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], wt);
                                    paint_alpha.data[idx][1] = na;
                                    let m = &mut channels.metallic.data[idx];
                                    let v = m[0] + (brush.metallic - m[0]) * bw;
                                    m[0] = v;
                                    m[1] = v;
                                    m[2] = v;
                                }
                                if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], wt);
                                    paint_alpha.data[idx][2] = na;
                                    let r = &mut channels.roughness.data[idx];
                                    let v = r[0] + (brush.roughness - r[0]) * bw;
                                    *r = [v, v, v, 1.0];
                                }
                                if brush.channels.contains(PbrChannelMask::HEIGHT) {
                                    let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], wt);
                                    paint_alpha.data[idx][3] = na;
                                    let hh = &mut channels.height.data[idx];
                                    let v = hh[0] + (brush.height - hh[0]) * bw;
                                    *hh = [v, v, v, 1.0];
                                }
                                if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                                    let em = &mut channels.emissive.data[idx];
                                    let (na, bw) = accum_channel_alpha(em[3], wt);
                                    for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                                    em[3] = na;
                                }
                                hits += 1;
                                dirty_tiles.mark_tile(px >> DIRTY_TILE_SHIFT, py >> DIRTY_TILE_SHIFT);
                                min_x = min_x.min(px);
                                min_y = min_y.min(py);
                                max_x = max_x.max(px + 1);
                                max_y = max_y.max(py + 1);
                            }
                        }
                    }
                    l0 += dl0_dx;
                    l1 += dl1_dx;
                }
            }
        }
        if hits > 0 {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            let rx1 = max_x.min(w);
            let ry1 = max_y.min(h);
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(min_x), ay0.min(min_y), ax1.max(rx1), ay1.max(ry1)],
                None => [min_x, min_y, rx1, ry1],
            });
            self.dirty_channels |= pack_channels_for_pbr_mask(brush.channels, false);
            self.note_layer_edit(layer_id);
        }
        hits
    }

    /// Extended Substance Painter 3D Brush Tool: supports **Brush, Eraser, Smudge, Clone**,
    /// **2D Alpha Stencil Stamp**, stroke rotation, and O(dirty) automatic undo snapshot!
    #[allow(clippy::too_many_arguments)]
    pub fn paint_3d_dab_ex(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        center: [f32; 3],
        brush: MultiChannelBrush,
        tool: PainterTool,
        stamp: Option<&BrushTextureStamp>,
        clone_uv_offset: [f32; 2],
        record_undo: bool,
    ) -> u32 {
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let wu = w as usize;
        let hu = h as usize;
        let snapshot_bc = if matches!(tool, PainterTool::Smudge | PainterTool::Clone) {
            self.get_layer_mut(layer_id).and_then(|l| match &l.kind {
                MaterialLayerKind::Paint { channels, .. } => Some(channels.base_color.clone()),
                _ => None,
            })
        } else {
            None
        };
        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let dirty_tiles = &mut self.dirty_tiles;
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return 0; };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        if matches!(tool, PainterTool::Brush) && brush.channels.contains(PbrChannelMask::EMISSIVE) {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }

        // O(dirty) zero-full-clone undo capture: saves ONLY the pixels actually modified by this dab!
        let mut undo_saved: HashMap<usize, SavedPaintPixel> = HashMap::new();
        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let inv_r = 1.0 / brush.radius.max(1e-5);
        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_ref,
            bvh_ref,
            pbvh_ref,
            strict_inside_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            center,
            brush.radius,
            brush.strength,
            brush.falloff,
            brush.symmetry,
            brush.front_face_normal,
            brush.front_face_min_dot,
            |idx, mut wt, _, _| {
                if let Some(st) = stamp {
                    let px = (idx % wu) as f32 / w as f32;
                    let py = (idx / wu) as f32 / h as f32;
                    wt *= st.sample((px * inv_r * 0.5).rem_euclid(1.0), (py * inv_r * 0.5).rem_euclid(1.0));
                }
                if wt <= 1e-6 { return; }
                dirty_tiles.mark_tile((idx % wu) as u32 >> DIRTY_TILE_SHIFT, (idx / wu) as u32 >> DIRTY_TILE_SHIFT);
                if record_undo {
                    undo_saved.entry(idx).or_insert((
                        paint_alpha.data[idx],
                        channels.base_color.data[idx],
                        channels.metallic.data[idx],
                        channels.roughness.data[idx],
                        channels.height.data[idx],
                        read_emissive_or_default(&channels.emissive, idx),
                    ));
                }
                match tool {
                    PainterTool::Eraser => {
                        let keep = (1.0 - wt).clamp(0.0, 1.0);
                        let pa = &mut paint_alpha.data[idx];
                        for k in 0..4 { pa[k] = (pa[k] * keep).clamp(0.0, 1.0); }
                        channels.metallic.data[idx][3] = (channels.metallic.data[idx][3] * keep).clamp(0.0, 1.0);
                        if !channels.emissive.data.is_empty() {
                            channels.emissive.data[idx][3] = (channels.emissive.data[idx][3] * keep).clamp(0.0, 1.0);
                        }
                    }
                    PainterTool::Clone | PainterTool::Smudge => {
                        if let Some(snap) = &snapshot_bc {
                            let sx = ((idx % wu) as i32 + (clone_uv_offset[0] * w as f32) as i32).clamp(0, wu as i32 - 1) as usize;
                            let sy = ((idx / wu) as i32 + (clone_uv_offset[1] * h as f32) as i32).clamp(0, hu as i32 - 1) as usize;
                            let src = snap.data[sy * wu + sx];
                            let (new_a, _) = accum_channel_alpha(paint_alpha.data[idx][0], wt);
                            paint_alpha.data[idx][0] = new_a;
                            let c = &mut channels.base_color.data[idx];
                            for k in 0..3 { c[k] += (src[k] - c[k]) * wt; }
                        }
                    }
                    PainterTool::Brush => {
                        if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], wt);
                            paint_alpha.data[idx][0] = na;
                            let c = &mut channels.base_color.data[idx];
                            for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                        }
                        if brush.channels.contains(PbrChannelMask::OPACITY) {
                            let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], wt);
                            channels.metallic.data[idx][3] = na;
                            channels.base_color.data[idx][3] +=
                                (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                        }
                        if brush.channels.contains(PbrChannelMask::METALLIC) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], wt);
                            paint_alpha.data[idx][1] = na;
                            let m = &mut channels.metallic.data[idx];
                            let v = m[0] + (brush.metallic - m[0]) * bw;
                            m[0] = v;
                            m[1] = v;
                            m[2] = v;
                        }
                        if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], wt);
                            paint_alpha.data[idx][2] = na;
                            let r = &mut channels.roughness.data[idx];
                            let v = r[0] + (brush.roughness - r[0]) * bw;
                            *r = [v, v, v, 1.0];
                        }
                        if brush.channels.contains(PbrChannelMask::HEIGHT) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], wt);
                            paint_alpha.data[idx][3] = na;
                            let hh = &mut channels.height.data[idx];
                            let v = hh[0] + (brush.height - hh[0]) * bw;
                            *hh = [v, v, v, 1.0];
                        }
                        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                            let em = &mut channels.emissive.data[idx];
                            let (na, bw) = accum_channel_alpha(em[3], wt);
                            for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                            em[3] = na;
                        }
                    }
                }
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            if record_undo && !undo_saved.is_empty() {
                let rw = (x1 - x0) as usize;
                let rh = (y1 - y0) as usize;
                let cap = rw * rh;
                if channels.custom.is_empty() && cap > 16_384 && cap > undo_saved.len().saturating_mul(4) {
                    self.undo_stack.push(MaterialUndoPatch {
                        layer_id, is_mask: false, rect: [x0, y0, x1, y1],
                        prev_alpha: Vec::new(), prev_bc: Vec::new(), prev_mt: Vec::new(),
                        prev_rg: Vec::new(), prev_ht: Vec::new(), prev_em: Vec::new(),
                        prev_custom: BTreeMap::new(),
                        sparse_entries: undo_saved.into_iter().collect(),
                        snapshot_layers: None, snapshot_dims: None,
                    });
                    self.redo_stack.clear();
                } else {
                    let has_em = !channels.emissive.data.is_empty();
                    let (mut ppa, mut pbc, mut pmt, mut prg, mut pht, mut pem) = (
                        Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap),
                        Vec::with_capacity(cap), Vec::with_capacity(cap),
                        if has_em { Vec::with_capacity(cap) } else { Vec::new() },
                    );
                    let mut p_custom: BTreeMap<String, Vec<[f32; 4]>> = BTreeMap::new();
                    for (cname, ctex) in &channels.custom {
                        let mut v = Vec::with_capacity(cap);
                        for y in y0..y1 {
                            let row = y as usize * wu;
                            for x in x0..x1 {
                                v.push(ctex.data[row + x as usize]);
                            }
                        }
                        p_custom.insert(cname.clone(), v);
                    }
                    for y in y0..y1 {
                        let row = y as usize * wu;
                        for x in x0..x1 {
                            let i = row + x as usize;
                            if let Some(&(pa, bc, mt, rg, ht, em)) = undo_saved.get(&i) {
                                ppa.push(pa); pbc.push(bc); pmt.push(mt);
                                prg.push(rg); pht.push(ht);
                                if has_em { pem.push(em); }
                            } else {
                                ppa.push(paint_alpha.data[i]);
                                pbc.push(channels.base_color.data[i]);
                                pmt.push(channels.metallic.data[i]);
                                prg.push(channels.roughness.data[i]);
                                pht.push(channels.height.data[i]);
                                if has_em { pem.push(channels.emissive.data[i]); }
                            }
                        }
                    }
                    self.undo_stack.push(MaterialUndoPatch {
                        layer_id, is_mask: false, rect: [x0, y0, x1, y1],
                        prev_alpha: ppa, prev_bc: pbc, prev_mt: pmt, prev_rg: prg, prev_ht: pht, prev_em: pem,
                        prev_custom: p_custom, sparse_entries: Vec::new(), snapshot_layers: None, snapshot_dims: None,
                    });
                    self.redo_stack.clear();
                }
            }
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            let ch_bits = match tool {
                PainterTool::Eraser => PACK_CH_ALL,
                PainterTool::Clone | PainterTool::Smudge => PACK_CH_BASE,
                PainterTool::Brush => pack_channels_for_pbr_mask(brush.channels, false),
            };
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                None => [x0, y0, x1, y1],
            });
            self.dirty_channels |= ch_bits;
            self.note_layer_edit(layer_id);
        }
        hits
    }

    fn restore_snapshot_dims(&mut self, dims: (u32, u32, u32, u32)) {
        let (pw, ph, pcols, prows) = dims;
        if pw == self.width && ph == self.height && pcols == self.udim_cols && prows == self.udim_rows {
            return;
        }
        self.width = pw;
        self.height = ph;
        self.udim_cols = pcols.max(1);
        self.udim_rows = prows.max(1);
        self.dirty_tiles = DirtyTileGrid::new(pw, ph);
        self.dirty_tiles.mark_all();
        self.last_eval_tiles = DirtyTileGrid::new(pw, ph);
        self.last_eval_tiles.mark_all();
        self.dirty_channels = PACK_CH_ALL;
        self.last_eval_channels = PACK_CH_ALL;
        self.last_edited_layer_id = None;
        self.seam_pairs_by_tile.clear();
        self.tile_has_gutter.clear();
        self.gutter_by_tile.clear();
        self.dirty_height_varied = false;
        self.uv_gutter_key = (0, 0, 0);
        self.composite = PbrTextureSet::new(pw, ph);
        for (cname, spec) in &self.custom_channels {
            self.composite.custom.insert(cname.clone(), Tex2D::new(pw, ph, spec.default_value));
        }
    }

    /// Unified O(dirty) + Structural Layer-Stack Undo: restores paint strokes, mask strokes,
    /// polygon fills, mask add/remove/invert, UDIM reprojections, and layer hierarchy edits cleanly.
    pub fn undo(&mut self) -> bool {
        let Some(patch) = self.undo_stack.pop() else { return false; };
        if let Some((prev_layers, prev_next_id)) = patch.snapshot_layers {
            let cur_dims = (self.width, self.height, self.udim_cols, self.udim_rows);
            let mut cur_layers = std::mem::replace(&mut self.layers, prev_layers);
            strip_layers_derived_caches(&mut cur_layers);
            let cur_next_id = std::mem::replace(&mut self.next_id, prev_next_id);
            self.redo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id,
                is_mask: patch.is_mask,
                rect: [0, 0, 0, 0],
                prev_alpha: Vec::new(),
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: Some((cur_layers, cur_next_id)),
                snapshot_dims: Some(cur_dims),
            });
            if let Some(prev_dims) = patch.snapshot_dims {
                self.restore_snapshot_dims(prev_dims);
            }
            self.invalidate_layer_caches();
            self.below_cache = None;
            self.mark_full_dirty();
            return true;
        }
        let w_u32 = self.width;
        let w = w_u32 as usize;
        let h = self.height;
        let [x0, y0, x1, y1] = patch.rect;
        let Some(layer) = self.get_layer_mut(patch.layer_id) else { return false; };
        if patch.is_mask {
            layer.mask.enabled = true;
            let bmp = std::sync::Arc::make_mut(
                layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w_u32, h, 0.0))),
            );
            let cap = ((x1 - x0) * (y1 - y0)) as usize;
            let mut rmask = Vec::with_capacity(cap);
            let mut k = 0usize;
            for y in y0..y1 {
                let row = y as usize * w;
                for x in x0..x1 {
                    let i = row + x as usize;
                    rmask.push(bmp.data[i]);
                    if k < patch.prev_alpha.len() {
                        bmp.data[i] = patch.prev_alpha[k];
                    }
                    k += 1;
                }
            }
            layer.cache_dirty = true;
            self.redo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id,
                is_mask: true,
                rect: patch.rect,
                prev_alpha: rmask,
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: None,
                snapshot_dims: None,
            });
            self.mark_dirty_rect(x0, y0, x1, y1);
            return true;
        }
        if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
            let channels = std::sync::Arc::make_mut(channels);
            let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
            if !patch.sparse_entries.is_empty() {
                let any_em = patch.sparse_entries.iter().any(|(_, (_, _, _, _, _, em))| em[3] > 0.0);
                if any_em {
                    channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
                }
                let has_em = !channels.emissive.data.is_empty();
                let mut redo_sparse = Vec::with_capacity(patch.sparse_entries.len());
                let mut touched_indices = Vec::with_capacity(patch.sparse_entries.len());
                for (i, (pa, bc, mt, rg, ht, em)) in patch.sparse_entries {
                    if i >= paint_alpha.data.len() {
                        continue;
                    }
                    let cur_em = read_emissive_or_default(&channels.emissive, i);
                    redo_sparse.push((
                        i,
                        (
                            paint_alpha.data[i],
                            channels.base_color.data[i],
                            channels.metallic.data[i],
                            channels.roughness.data[i],
                            channels.height.data[i],
                            cur_em,
                        ),
                    ));
                    paint_alpha.data[i] = pa;
                    channels.base_color.data[i] = bc;
                    channels.metallic.data[i] = mt;
                    channels.roughness.data[i] = rg;
                    channels.height.data[i] = ht;
                    if has_em {
                        channels.emissive.data[i] = em;
                    }
                    touched_indices.push(i);
                }
                layer.cache_dirty = true;
                for i in touched_indices {
                    self.dirty_tiles.mark_tile((i % w) as u32 >> DIRTY_TILE_SHIFT, (i / w) as u32 >> DIRTY_TILE_SHIFT);
                }
                self.dirty_rect = Some(match self.dirty_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
                self.dirty_channels |= PACK_CH_ALL;
                self.note_layer_edit(patch.layer_id);
                self.redo_stack.push(MaterialUndoPatch {
                    layer_id: patch.layer_id, is_mask: false, rect: patch.rect,
                    prev_alpha: Vec::new(), prev_bc: Vec::new(), prev_mt: Vec::new(),
                    prev_rg: Vec::new(), prev_ht: Vec::new(), prev_em: Vec::new(),
                    prev_custom: BTreeMap::new(), sparse_entries: redo_sparse,
                    snapshot_layers: None, snapshot_dims: None,
                });
                return true;
            }
            let cap = ((x1 - x0) * (y1 - y0)) as usize;
            let restore_em = !patch.prev_em.is_empty();
            if restore_em {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            }
            let track_em = restore_em || !channels.emissive.data.is_empty();
            let (mut rpa, mut rbc, mut rmt, mut rrg, mut rht, mut rem) = (
                Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap),
                Vec::with_capacity(cap), Vec::with_capacity(cap),
                if track_em { Vec::with_capacity(cap) } else { Vec::new() },
            );
            let mut r_custom: BTreeMap<String, Vec<[f32; 4]>> = BTreeMap::new();
            for (cname, prev_vals) in &patch.prev_custom {
                if let Some(ctex) = channels.custom.get_mut(cname) {
                    let mut rv = Vec::with_capacity(cap);
                    let mut ck = 0usize;
                    for y in y0..y1 {
                        let row = y as usize * w;
                        for x in x0..x1 {
                            let i = row + x as usize;
                            rv.push(ctex.data[i]);
                            if ck < prev_vals.len() { ctex.data[i] = prev_vals[ck]; }
                            ck += 1;
                        }
                    }
                    r_custom.insert(cname.clone(), rv);
                }
            }
            let mut k = 0usize;
            for y in y0..y1 {
                let row = y as usize * w;
                for x in x0..x1 {
                    let i = row + x as usize;
                    rpa.push(paint_alpha.data[i]); rbc.push(channels.base_color.data[i]);
                    rmt.push(channels.metallic.data[i]); rrg.push(channels.roughness.data[i]);
                    rht.push(channels.height.data[i]);
                    paint_alpha.data[i] = patch.prev_alpha[k];
                    channels.base_color.data[i] = patch.prev_bc[k];
                    channels.metallic.data[i] = patch.prev_mt[k];
                    channels.roughness.data[i] = patch.prev_rg[k];
                    channels.height.data[i] = patch.prev_ht[k];
                    if track_em {
                        rem.push(channels.emissive.data[i]);
                        channels.emissive.data[i] = if restore_em {
                            patch.prev_em[k]
                        } else {
                            PbrTextureSet::DEFAULT_PAINT_EMISSIVE
                        };
                    }
                    k += 1;
                }
            }
            layer.cache_dirty = true;
            self.redo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id, is_mask: false, rect: patch.rect,
                prev_alpha: rpa, prev_bc: rbc, prev_mt: rmt, prev_rg: rrg, prev_ht: rht, prev_em: rem,
                prev_custom: r_custom, sparse_entries: Vec::new(), snapshot_layers: None, snapshot_dims: None,
            });
            self.mark_dirty_rect(x0, y0, x1, y1);
            return true;
        }
        false
    }

    /// Unified O(dirty) + Structural Layer-Stack Redo: re-applies the last undone paint, mask, or layer edit.
    pub fn redo(&mut self) -> bool {
        let Some(patch) = self.redo_stack.pop() else { return false; };
        if let Some((next_layers, next_id)) = patch.snapshot_layers {
            let cur_dims = (self.width, self.height, self.udim_cols, self.udim_rows);
            let mut cur_layers = std::mem::replace(&mut self.layers, next_layers);
            strip_layers_derived_caches(&mut cur_layers);
            let cur_next_id = std::mem::replace(&mut self.next_id, next_id);
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id,
                is_mask: patch.is_mask,
                rect: [0, 0, 0, 0],
                prev_alpha: Vec::new(),
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: Some((cur_layers, cur_next_id)),
                snapshot_dims: Some(cur_dims),
            });
            if let Some(next_dims) = patch.snapshot_dims {
                self.restore_snapshot_dims(next_dims);
            }
            self.invalidate_layer_caches();
            self.below_cache = None;
            self.mark_full_dirty();
            return true;
        }
        let w_u32 = self.width;
        let w = w_u32 as usize;
        let h = self.height;
        let [x0, y0, x1, y1] = patch.rect;
        let Some(layer) = self.get_layer_mut(patch.layer_id) else { return false; };
        if patch.is_mask {
            layer.mask.enabled = true;
            let bmp = std::sync::Arc::make_mut(
                layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w_u32, h, 0.0))),
            );
            let cap = ((x1 - x0) * (y1 - y0)) as usize;
            let mut umask = Vec::with_capacity(cap);
            let mut k = 0usize;
            for y in y0..y1 {
                let row = y as usize * w;
                for x in x0..x1 {
                    let i = row + x as usize;
                    umask.push(bmp.data[i]);
                    if k < patch.prev_alpha.len() {
                        bmp.data[i] = patch.prev_alpha[k];
                    }
                    k += 1;
                }
            }
            layer.cache_dirty = true;
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id,
                is_mask: true,
                rect: patch.rect,
                prev_alpha: umask,
                prev_bc: Vec::new(),
                prev_mt: Vec::new(),
                prev_rg: Vec::new(),
                prev_ht: Vec::new(),
                prev_em: Vec::new(),
                prev_custom: BTreeMap::new(),
                sparse_entries: Vec::new(),
                snapshot_layers: None,
                snapshot_dims: None,
            });
            self.mark_dirty_rect(x0, y0, x1, y1);
            return true;
        }
        if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
            let channels = std::sync::Arc::make_mut(channels);
            let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
            if !patch.sparse_entries.is_empty() {
                let any_em = patch.sparse_entries.iter().any(|(_, (_, _, _, _, _, em))| em[3] > 0.0);
                if any_em {
                    channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
                }
                let has_em = !channels.emissive.data.is_empty();
                let mut undo_sparse = Vec::with_capacity(patch.sparse_entries.len());
                let mut touched_indices = Vec::with_capacity(patch.sparse_entries.len());
                for (i, (pa, bc, mt, rg, ht, em)) in patch.sparse_entries {
                    if i >= paint_alpha.data.len() {
                        continue;
                    }
                    let cur_em = read_emissive_or_default(&channels.emissive, i);
                    undo_sparse.push((
                        i,
                        (
                            paint_alpha.data[i],
                            channels.base_color.data[i],
                            channels.metallic.data[i],
                            channels.roughness.data[i],
                            channels.height.data[i],
                            cur_em,
                        ),
                    ));
                    paint_alpha.data[i] = pa;
                    channels.base_color.data[i] = bc;
                    channels.metallic.data[i] = mt;
                    channels.roughness.data[i] = rg;
                    channels.height.data[i] = ht;
                    if has_em {
                        channels.emissive.data[i] = em;
                    }
                    touched_indices.push(i);
                }
                layer.cache_dirty = true;
                for i in touched_indices {
                    self.dirty_tiles.mark_tile((i % w) as u32 >> DIRTY_TILE_SHIFT, (i / w) as u32 >> DIRTY_TILE_SHIFT);
                }
                self.dirty_rect = Some(match self.dirty_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
                self.dirty_channels |= PACK_CH_ALL;
                self.note_layer_edit(patch.layer_id);
                self.undo_stack.push(MaterialUndoPatch {
                    layer_id: patch.layer_id, is_mask: false, rect: patch.rect,
                    prev_alpha: Vec::new(), prev_bc: Vec::new(), prev_mt: Vec::new(),
                    prev_rg: Vec::new(), prev_ht: Vec::new(), prev_em: Vec::new(),
                    prev_custom: BTreeMap::new(), sparse_entries: undo_sparse,
                    snapshot_layers: None, snapshot_dims: None,
                });
                return true;
            }
            let cap = ((x1 - x0) * (y1 - y0)) as usize;
            let restore_em = !patch.prev_em.is_empty();
            if restore_em {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            }
            let track_em = restore_em || !channels.emissive.data.is_empty();
            let (mut upa, mut ubc, mut umt, mut urg, mut uht, mut uem) = (
                Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap),
                Vec::with_capacity(cap), Vec::with_capacity(cap),
                if track_em { Vec::with_capacity(cap) } else { Vec::new() },
            );
            let mut u_custom: BTreeMap<String, Vec<[f32; 4]>> = BTreeMap::new();
            for (cname, next_vals) in &patch.prev_custom {
                if let Some(ctex) = channels.custom.get_mut(cname) {
                    let mut uv = Vec::with_capacity(cap);
                    let mut ck = 0usize;
                    for y in y0..y1 {
                        let row = y as usize * w;
                        for x in x0..x1 {
                            let i = row + x as usize;
                            uv.push(ctex.data[i]);
                            if ck < next_vals.len() { ctex.data[i] = next_vals[ck]; }
                            ck += 1;
                        }
                    }
                    u_custom.insert(cname.clone(), uv);
                }
            }
            let mut k = 0usize;
            for y in y0..y1 {
                let row = y as usize * w;
                for x in x0..x1 {
                    let i = row + x as usize;
                    upa.push(paint_alpha.data[i]); ubc.push(channels.base_color.data[i]);
                    umt.push(channels.metallic.data[i]); urg.push(channels.roughness.data[i]);
                    uht.push(channels.height.data[i]);
                    paint_alpha.data[i] = patch.prev_alpha[k];
                    channels.base_color.data[i] = patch.prev_bc[k];
                    channels.metallic.data[i] = patch.prev_mt[k];
                    channels.roughness.data[i] = patch.prev_rg[k];
                    channels.height.data[i] = patch.prev_ht[k];
                    if track_em {
                        uem.push(channels.emissive.data[i]);
                        channels.emissive.data[i] = if restore_em {
                            patch.prev_em[k]
                        } else {
                            PbrTextureSet::DEFAULT_PAINT_EMISSIVE
                        };
                    }
                    k += 1;
                }
            }
            layer.cache_dirty = true;
            self.undo_stack.push(MaterialUndoPatch {
                layer_id: patch.layer_id, is_mask: false, rect: patch.rect,
                prev_alpha: upa, prev_bc: ubc, prev_mt: umt, prev_rg: urg, prev_ht: uht, prev_em: uem,
                prev_custom: u_custom, sparse_entries: Vec::new(), snapshot_layers: None, snapshot_dims: None,
            });
            self.mark_dirty_rect(x0, y0, x1, y1);
            return true;
        }
        false
    }

    /// Substance Painter **Polygon / Face / UV-Island / Connected-Mesh Fill Tool**:
    /// 1-click fills the selected topology scope directly into a Paint layer OR Layer Mask!
    pub fn polygon_fill_3d(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        seed_tri: usize,
        mode: PolygonFillMode,
        fill_mask: bool,
        brush: MultiChannelBrush,
        mask_value: f32,
    ) -> u32 {
        let tc = mesh.geom.tri_count();
        if seed_tri >= tc { return 0; }
        let g = &mesh.geom;
        let tris_to_fill: Vec<usize> = match mode {
            PolygonFillMode::Triangle => vec![seed_tri],
            PolygonFillMode::Face => {
                let fid = g.tri_to_face.get(seed_tri).copied().unwrap_or(seed_tri as u32);
                (0..tc).filter(|&t| g.tri_to_face.get(t).copied().unwrap_or(t as u32) == fid).collect()
            }
            PolygonFillMode::UvIsland => {
                if let Some(AttrColumn::U32(ids)) = mesh.attrs.get(AttrDomain::Vertex, semantic::UV_ISLAND) {
                    let seed_v = g.tri_indices[seed_tri * 3] as usize;
                    let target_isl = ids.get(seed_v).copied().unwrap_or(0);
                    (0..tc).filter(|&t| ids.get(g.tri_indices[t * 3] as usize).copied().unwrap_or(u32::MAX) == target_isl).collect()
                } else {
                    // UV-continuous BFS across triangles sharing vertices with matching UV coordinates!
                    let cu = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
                    let mut v2t: Vec<Vec<(usize, usize)>> = vec![Vec::new(); g.vertex_count()];
                    for t in 0..tc {
                        for k in 0..3 {
                            v2t[g.tri_indices[t * 3 + k] as usize].push((t, t * 3 + k));
                        }
                    }
                    let mut vis = vec![false; tc];
                    let mut q = vec![seed_tri];
                    vis[seed_tri] = true;
                    let mut head = 0usize;
                    while head < q.len() {
                        let t = q[head];
                        head += 1;
                        for k in 0..3 {
                            let c0 = t * 3 + k;
                            let v = g.tri_indices[c0] as usize;
                            for &(nt, nc) in &v2t[v] {
                                if vis[nt] { continue; }
                                let uv_match = if let Some(cuv) = cu {
                                    (cuv[c0][0] - cuv[nc][0]).abs() < 1e-3 && (cuv[c0][1] - cuv[nc][1]).abs() < 1e-3
                                } else {
                                    true
                                };
                                if uv_match {
                                    vis[nt] = true;
                                    q.push(nt);
                                }
                            }
                        }
                    }
                    q
                }
            }
            PolygonFillMode::ConnectedMesh => {
                // BFS across shared vertices from `seed_tri`!
                let mut v2t: Vec<Vec<usize>> = vec![Vec::new(); g.vertex_count()];
                for t in 0..tc {
                    for k in 0..3 {
                        v2t[g.tri_indices[t * 3 + k] as usize].push(t);
                    }
                }
                let mut vis = vec![false; tc];
                let mut q = vec![seed_tri];
                vis[seed_tri] = true;
                let mut head = 0usize;
                while head < q.len() {
                    let t = q[head];
                    head += 1;
                    for k in 0..3 {
                        for &nt in &v2t[g.tri_indices[t * 3 + k] as usize] {
                            if !vis[nt] { vis[nt] = true; q.push(nt); }
                        }
                    }
                }
                q
            }
            PolygonFillMode::FaceGroup => {
                let face_sets = mesh.attrs.get_i32(AttrDomain::Face, semantic::FACE_SET);
                let seed_fid = g.tri_to_face.get(seed_tri).copied().unwrap_or(seed_tri as u32) as usize;
                let target_gid = face_sets.and_then(|fs| fs.get(seed_fid).copied()).unwrap_or(0);
                (0..tc)
                    .filter(|&t| {
                        let fid = g.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                        face_sets.and_then(|fs| fs.get(fid).copied()).unwrap_or(0) == target_gid
                    })
                    .collect()
            }
        };

        self.sync_uv_gutter(mesh);
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let wu = w as usize;
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let mut owned_local_undo = false;
        if !fill_mask && self.stroke_undo.as_ref().map(|u| u.layer_id) != Some(layer_id) {
            owned_local_undo = self.begin_paint_stroke(layer_id);
        }
        let mut stroke_undo = if !fill_mask && self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            return 0;
        };
        let mut filled = 0u32;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
        let mut mask_undo_entries: Vec<(usize, [f32; 4])> = Vec::new();
        let mut mask_touched = if fill_mask { vec![0u64; ((w as usize * h as usize) + 63) >> 6] } else { Vec::new() };

        for &t in &tris_to_fill {
            let tb = t * 3;
            let uvs = if let Some(cu) = corner_uvs {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
                if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                [vu[a], vu[b], vu[c]]
            } else { continue; };
            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if denom.abs() < 1e-8 { continue; }
            let inv_d = 1.0 / denom;
            let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32;
            let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32;
            let mut write_px = |px: u32, py: u32| {
                let idx = py as usize * wu + px as usize;
                if fill_mask {
                    layer.mask.enabled = true;
                    let bmp = std::sync::Arc::make_mut(
                        layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w, h, 0.0))),
                    );
                    let wd = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if (mask_touched[wd] & bit) == 0 {
                        mask_touched[wd] |= bit;
                        mask_undo_entries.push((idx, bmp.data[idx]));
                    }
                    let mv = mask_value.clamp(0.0, 1.0);
                    bmp.data[idx] = [mv, mv, mv, 1.0];
                    layer.cache_dirty = true;
                } else if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
                    let channels = std::sync::Arc::make_mut(channels);
                    let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
                    if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                        channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_EMISSIVE);
                    }
                    if let Some(su) = &mut stroke_undo {
                        let wd = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if (su.touched[wd] & bit) == 0 {
                            su.touched[wd] |= bit;
                            su.entries.push((
                                idx,
                                (
                                    paint_alpha.data[idx],
                                    channels.base_color.data[idx],
                                    channels.metallic.data[idx],
                                    channels.roughness.data[idx],
                                    channels.height.data[idx],
                                    read_emissive_or_default(&channels.emissive, idx),
                                ),
                            ));
                        }
                    }
                    if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                        paint_alpha.data[idx][0] = 1.0;
                        let c = &mut channels.base_color.data[idx];
                        c[0] = brush.base_color[0];
                        c[1] = brush.base_color[1];
                        c[2] = brush.base_color[2];
                    }
                    if brush.channels.contains(PbrChannelMask::OPACITY) {
                        channels.metallic.data[idx][3] = 1.0;
                        channels.base_color.data[idx][3] = brush.base_color[3].clamp(0.0, 1.0);
                    }
                    if brush.channels.contains(PbrChannelMask::METALLIC) {
                        paint_alpha.data[idx][1] = 1.0;
                        let m = &mut channels.metallic.data[idx];
                        m[0] = brush.metallic;
                        m[1] = brush.metallic;
                        m[2] = brush.metallic;
                    }
                    if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                        paint_alpha.data[idx][2] = 1.0;
                        channels.roughness.data[idx] = [brush.roughness, brush.roughness, brush.roughness, 1.0];
                    }
                    if brush.channels.contains(PbrChannelMask::HEIGHT) {
                        paint_alpha.data[idx][3] = 1.0;
                        channels.height.data[idx] = [brush.height, brush.height, brush.height, 1.0];
                    }
                    if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                        channels.emissive.data[idx] = [brush.emissive[0], brush.emissive[1], brush.emissive[2], 1.0];
                    }
                    layer.cache_dirty = true;
                }
                filled += 1;
                min_x = min_x.min(px); min_y = min_y.min(py);
                max_x = max_x.max(px + 1); max_y = max_y.max(py + 1);
            };
            let mut hit_any_tri = false;
            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                for px in x0..=x1 {
                    let fx = px as f32 + 0.5;
                    let l0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                    let l1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                    let l2 = 1.0 - l0 - l1;
                    if l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4 { continue; }
                    hit_any_tri = true;
                    write_px(px, py);
                }
            }
            if !hit_any_tri {
                let cx = (((p0[0] + p1[0] + p2[0]) * (1.0 / 3.0)).floor() as i32).clamp(0, w as i32 - 1) as u32;
                let cy = (((p0[1] + p1[1] + p2[1]) * (1.0 / 3.0)).floor() as i32).clamp(0, h as i32 - 1) as u32;
                write_px(cx, cy);
            }
        }
        if filled > 0 {
            let rx0 = min_x;
            let ry0 = min_y;
            let rx1 = max_x.min(w);
            let ry1 = max_y.min(h);
            if fill_mask && !mask_undo_entries.is_empty() && rx0 < rx1 && ry0 < ry1 {
                if let Some(layer) = find_layer_mut(&mut self.layers, layer_id) {
                    if let Some(bmp) = &layer.mask.bitmap {
                        let rw = (rx1 - rx0) as usize;
                        let mut prev_mask = Vec::with_capacity(((rx1 - rx0) * (ry1 - ry0)) as usize);
                        for y in ry0..ry1 {
                            let row = y as usize * wu;
                            for x in rx0..rx1 {
                                prev_mask.push(bmp.data[row + x as usize]);
                            }
                        }
                        for (i, prev_v) in mask_undo_entries {
                            let x = (i % wu) as u32;
                            let y = (i / wu) as u32;
                            if x >= rx0 && x < rx1 && y >= ry0 && y < ry1 {
                                prev_mask[(y - ry0) as usize * rw + (x - rx0) as usize] = prev_v;
                            }
                        }
                        self.undo_stack.push(MaterialUndoPatch {
                            layer_id,
                            is_mask: true,
                            rect: [rx0, ry0, rx1, ry1],
                            prev_alpha: prev_mask,
                            prev_bc: Vec::new(),
                            prev_mt: Vec::new(),
                            prev_rg: Vec::new(),
                            prev_ht: Vec::new(),
                            prev_em: Vec::new(),
                            prev_custom: BTreeMap::new(),
                            sparse_entries: Vec::new(),
                            snapshot_layers: None,
                            snapshot_dims: None,
                        });
                        self.redo_stack.clear();
                    }
                }
            } else if let Some(su) = &mut stroke_undo {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(rx0), ay0.min(ry0), ax1.max(rx1), ay1.max(ry1)],
                    None => [rx0, ry0, rx1, ry1],
                });
            }
            let ch_mask = if fill_mask { PACK_CH_ALL } else { pack_channels_for_pbr_mask(brush.channels, false) };
            self.mark_dirty_rect_channels(rx0, ry0, rx1, ry1, ch_mask);
        }
        if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
            if owned_local_undo {
                self.end_paint_stroke();
            }
        }
        filled
    }

    /// Bakes imported face-corner or vertex colors (`COLOR0`, e.g. from 3MF / PLY / GLB) into an editable
    /// Paint layer (`sRGB -> linear` matching viewport `vColor` shading 1:1) with sub-pixel centroid coverage
    /// and 8-px UV gutter syncing so imported multi-color models are immediately paintable/erasable/maskable.
    /// Prefers `AttrDomain::Corner` `COLOR0` when present so per-triangle 3MF boundaries stay razor-sharp.
    pub fn bake_vertex_colors_to_layer(&mut self, mesh: &Mesh, layer_id: u32) -> bool {
        let tc = mesh.geom.tri_count();
        let vc = mesh.geom.vertex_count();
        if tc == 0 || vc == 0 {
            return false;
        }
        let corner_cols = mesh
            .attrs
            .get_vec4(AttrDomain::Corner, semantic::COLOR0)
            .filter(|c| c.len() == tc * 3);
        let vert_cols = mesh
            .attrs
            .get_vec4(AttrDomain::Vertex, semantic::COLOR0)
            .filter(|c| c.len() >= vc);
        if corner_cols.is_none() && vert_cols.is_none() {
            return false;
        }
        let has_color = if let Some(cc) = corner_cols {
            cc.iter().any(|c| {
                (c[0] - 1.0).abs() > 0.02 || (c[1] - 1.0).abs() > 0.02 || (c[2] - 1.0).abs() > 0.02
            })
        } else if let Some(vc_slice) = vert_cols {
            vc_slice.iter().take(vc).any(|c| {
                (c[0] - 1.0).abs() > 0.02 || (c[1] - 1.0).abs() > 0.02 || (c[2] - 1.0).abs() > 0.02
            })
        } else {
            false
        };
        if !has_color {
            return false;
        }

        self.sync_uv_gutter(mesh);
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let fallback_uvs = if corner_uvs.is_none() && vert_uvs.is_none() {
            Some(mesh.extract_triangle_uvs())
        } else {
            None
        };
        let eff_cu = corner_uvs.or(fallback_uvs.as_deref());
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return false;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            return false;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);

        #[inline]
        fn srgb_to_lin(c: f32) -> f32 {
            let v = c.clamp(0.0, 1.0);
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        }

        let g = &mesh.geom;
        let baked_any = if tc >= 16_384 {
            let bc_p = channels.base_color.data.as_mut_ptr() as usize;
            let pa_p = paint_alpha.data.as_mut_ptr() as usize;
            let any_flag = std::sync::atomic::AtomicBool::new(false);
            parallel_for(tc, 4096, |start, end| unsafe {
                let dbc = bc_p as *mut [f32; 4];
                let dpa = pa_p as *mut [f32; 4];
                let mut local_baked = false;
                for t in start..end {
                    let tb = t * 3;
                    let (a, b, c) = (
                        g.tri_indices[tb] as usize,
                        g.tri_indices[tb + 1] as usize,
                        g.tri_indices[tb + 2] as usize,
                    );
                    if a >= vc || b >= vc || c >= vc {
                        continue;
                    }
                    let uvs = if let Some(cu) = eff_cu {
                        [cu[tb], cu[tb + 1], cu[tb + 2]]
                    } else if let Some(vu) = vert_uvs {
                        [vu[a], vu[b], vu[c]]
                    } else {
                        continue;
                    };
                    let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
                    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
                    if denom.abs() < 1e-8 {
                        continue;
                    }
                    let inv_d = 1.0 / denom;
                    let (raw_a, raw_b, raw_c) = if let Some(cc) = corner_cols {
                        (cc[tb], cc[tb + 1], cc[tb + 2])
                    } else {
                        let vcols = vert_cols.unwrap();
                        (vcols[a], vcols[b], vcols[c])
                    };
                    let ca = [srgb_to_lin(raw_a[0]), srgb_to_lin(raw_a[1]), srgb_to_lin(raw_a[2])];
                    let cb = [srgb_to_lin(raw_b[0]), srgb_to_lin(raw_b[1]), srgb_to_lin(raw_b[2])];
                    let cc = [srgb_to_lin(raw_c[0]), srgb_to_lin(raw_c[1]), srgb_to_lin(raw_c[2])];
                    let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32;
                    let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32;
                    let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32;
                    let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32;
                    let mut hit_any = false;
                    for py in y0..=y1 {
                        let fy = py as f32 + 0.5;
                        let row = py as usize * wu;
                        for px in x0..=x1 {
                            let fx = px as f32 + 0.5;
                            let l0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                            let l1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                            let l2 = 1.0 - l0 - l1;
                            if l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4 {
                                continue;
                            }
                            hit_any = true;
                            local_baked = true;
                            let idx = row + px as usize;
                            let r = (ca[0] * l0 + cb[0] * l1 + cc[0] * l2).clamp(0.0, 1.0);
                            let gr = (ca[1] * l0 + cb[1] * l1 + cc[1] * l2).clamp(0.0, 1.0);
                            let bl = (ca[2] * l0 + cb[2] * l1 + cc[2] * l2).clamp(0.0, 1.0);
                            *dbc.add(idx) = [r, gr, bl, 1.0];
                            (*dpa.add(idx))[0] = 1.0;
                        }
                    }
                    if !hit_any {
                        let cx = (((p0[0] + p1[0] + p2[0]) * (1.0 / 3.0)).floor() as i32).clamp(0, w as i32 - 1) as usize;
                        let cy = (((p0[1] + p1[1] + p2[1]) * (1.0 / 3.0)).floor() as i32).clamp(0, h as i32 - 1) as usize;
                        let idx = cy * wu + cx;
                        let r = ((ca[0] + cb[0] + cc[0]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                        let gr = ((ca[1] + cb[1] + cc[1]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                        let bl = ((ca[2] + cb[2] + cc[2]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                        *dbc.add(idx) = [r, gr, bl, 1.0];
                        (*dpa.add(idx))[0] = 1.0;
                        local_baked = true;
                    }
                }
                if local_baked {
                    any_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            any_flag.load(std::sync::atomic::Ordering::Relaxed)
        } else {
        let mut baked_any = false;
        for t in 0..tc {
            let tb = t * 3;
            let (a, b, c) = (
                g.tri_indices[tb] as usize,
                g.tri_indices[tb + 1] as usize,
                g.tri_indices[tb + 2] as usize,
            );
            if a >= vc || b >= vc || c >= vc {
                continue;
            }
            let uvs = if let Some(cu) = eff_cu {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                [vu[a], vu[b], vu[c]]
            } else {
                continue;
            };
            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if denom.abs() < 1e-8 {
                continue;
            }
            let inv_d = 1.0 / denom;
            let (raw_a, raw_b, raw_c) = if let Some(cc) = corner_cols {
                (cc[tb], cc[tb + 1], cc[tb + 2])
            } else {
                let vcols = vert_cols.unwrap();
                (vcols[a], vcols[b], vcols[c])
            };
            let ca = [srgb_to_lin(raw_a[0]), srgb_to_lin(raw_a[1]), srgb_to_lin(raw_a[2])];
            let cb = [srgb_to_lin(raw_b[0]), srgb_to_lin(raw_b[1]), srgb_to_lin(raw_b[2])];
            let cc = [srgb_to_lin(raw_c[0]), srgb_to_lin(raw_c[1]), srgb_to_lin(raw_c[2])];
            let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32;
            let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32;
            let mut hit_any = false;
            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                let row = py as usize * wu;
                for px in x0..=x1 {
                    let fx = px as f32 + 0.5;
                    let l0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                    let l1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                    let l2 = 1.0 - l0 - l1;
                    if l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4 {
                        continue;
                    }
                    hit_any = true;
                    baked_any = true;
                    let idx = row + px as usize;
                    let r = (ca[0] * l0 + cb[0] * l1 + cc[0] * l2).clamp(0.0, 1.0);
                    let gr = (ca[1] * l0 + cb[1] * l1 + cc[1] * l2).clamp(0.0, 1.0);
                    let bl = (ca[2] * l0 + cb[2] * l1 + cc[2] * l2).clamp(0.0, 1.0);
                    channels.base_color.data[idx] = [r, gr, bl, 1.0];
                    paint_alpha.data[idx][0] = 1.0;
                }
            }
            if !hit_any {
                let cx = (((p0[0] + p1[0] + p2[0]) * (1.0 / 3.0)).floor() as i32).clamp(0, w as i32 - 1) as usize;
                let cy = (((p0[1] + p1[1] + p2[1]) * (1.0 / 3.0)).floor() as i32).clamp(0, h as i32 - 1) as usize;
                let idx = cy * wu + cx;
                let r = ((ca[0] + cb[0] + cc[0]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                let gr = ((ca[1] + cb[1] + cc[1]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                let bl = ((ca[2] + cb[2] + cc[2]) * (1.0 / 3.0)).clamp(0.0, 1.0);
                channels.base_color.data[idx] = [r, gr, bl, 1.0];
                paint_alpha.data[idx][0] = 1.0;
                baked_any = true;
            }
        }
        baked_any
        };
        if baked_any {
            let strict_inside = &self.uv_strict_inside;
            if strict_inside.len() == (w as usize) * (h as usize) {
                let hu = h as usize;
                let mut fills: Vec<(usize, [f32; 4])> = Vec::new();
                for y in 0..hu {
                    let row = y * wu;
                    for x in 0..wu {
                        let idx = row + x;
                        if strict_inside[idx] != 0 && paint_alpha.data[idx][0] <= 1e-6 {
                            let mut sum = [0.0f32; 3];
                            let mut cnt = 0.0f32;
                            for dy in -1i32..=1 {
                                let ny = y as i32 + dy;
                                if ny < 0 || ny >= hu as i32 {
                                    continue;
                                }
                                let nrow = ny as usize * wu;
                                for dx in -1i32..=1 {
                                    let nx = x as i32 + dx;
                                    if (dx == 0 && dy == 0) || nx < 0 || nx >= wu as i32 {
                                        continue;
                                    }
                                    let ni = nrow + nx as usize;
                                    if paint_alpha.data[ni][0] > 0.5 {
                                        let c = channels.base_color.data[ni];
                                        sum[0] += c[0];
                                        sum[1] += c[1];
                                        sum[2] += c[2];
                                        cnt += 1.0;
                                    }
                                }
                            }
                            if cnt > 0.0 {
                                let inv = 1.0 / cnt;
                                fills.push((idx, [sum[0] * inv, sum[1] * inv, sum[2] * inv, 1.0]));
                            }
                        }
                    }
                }
                for (idx, col) in fills {
                    channels.base_color.data[idx] = col;
                    paint_alpha.data[idx][0] = 1.0;
                }
            }
            layer.name = "Imported Colors".to_string();
            layer.cache_dirty = true;
            self.mark_full_dirty();
        }
        baked_any
    }

    /// Substance Painter **Physics Particle Brush** (`RainDrips`, `Leaks`, `DustSettle`, `FractureSparks`):
    /// spawns physical particles at `emitter_pos` that slide along the 3D surface under gravity/velocity
    /// via AVX2 `RayBvh` projection and paint weathering streaks directly onto the PBR layer stack!
    #[allow(clippy::too_many_arguments)]
    pub fn paint_particle_brush(
        &mut self,
        mesh: &mut Mesh,
        layer_id: u32,
        emitter_pos: [f32; 3],
        kind: ParticleBrushKind,
        particle_count: u32,
        steps: u32,
        gravity: [f32; 3],
        brush: MultiChannelBrush,
        seed: u32,
    ) -> u32 {
        mesh.ensure_ray_bvh();
        let mut total_texels = 0u32;
        let dt = 0.035f32;
        for p in 0..particle_count.clamp(1, 64) {
            let h1 = ((p.wrapping_mul(747_796_405) ^ seed.wrapping_mul(2_891_336_453)) & 0xFFFF) as f32 / 65535.0;
            let h2 = ((p.wrapping_mul(277_803_737) ^ seed.wrapping_mul(1_597_334_677)) & 0xFFFF) as f32 / 65535.0;
            let ang = h1 * std::f32::consts::TAU;
            let spread = brush.radius * (0.2 + 0.8 * h2);
            let mut pos = [
                emitter_pos[0] + ang.cos() * spread,
                emitter_pos[1] + (h2 - 0.5) * spread * 0.4,
                emitter_pos[2] + ang.sin() * spread,
            ];
            let mut vel = match kind {
                ParticleBrushKind::RainDrips | ParticleBrushKind::Leaks => [ang.cos() * 0.12, -0.35, ang.sin() * 0.12],
                ParticleBrushKind::DustSettle => [ang.cos() * 0.4, -0.15, ang.sin() * 0.4],
                ParticleBrushKind::FractureSparks => [ang.cos() * 0.85, (h2 - 0.5) * 0.85, ang.sin() * 0.85],
            };
            for st in 0..steps.clamp(1, 40) {
                let fade = 1.0 - (st as f32 / steps.max(1) as f32);
                vel[0] += gravity[0] * dt;
                vel[1] += gravity[1] * dt;
                vel[2] += gravity[2] * dt;
                let next_p = [pos[0] + vel[0] * dt, pos[1] + vel[1] * dt, pos[2] + vel[2] * dt];
                // Project onto mesh surface via AVX2 RayBvh from outward offset!
                let to_origin = normalize3([-next_p[0], -next_p[1], -next_p[2]]);
                let ray_o = [next_p[0] - to_origin[0] * 0.35, next_p[1] - to_origin[1] * 0.35, next_p[2] - to_origin[2] * 0.35];
                if let Some(hit) = mesh.ray_bvh.raycast(&mesh.geom, ray_o, to_origin, 1.5) {
                    pos = hit.position;
                    // Remove normal velocity component so particle slides tangentially along surface!
                    let vn = vel[0] * hit.normal[0] + vel[1] * hit.normal[1] + vel[2] * hit.normal[2];
                    vel[0] -= hit.normal[0] * vn;
                    vel[1] -= hit.normal[1] * vn;
                    vel[2] -= hit.normal[2] * vn;
                    let mut step_b = brush;
                    step_b.radius = (brush.radius * (0.28 + 0.45 * fade)).max(0.015);
                    step_b.strength = brush.strength * fade;
                    total_texels += self.paint_3d_dab(mesh, layer_id, pos, step_b);
                } else {
                    pos = next_p;
                }
            }
        }
        total_texels
    }

    /// Exports a portable, human-readable **Smart Material Preset** summary of this stack's non-destructive recipe!
    pub fn export_smart_material_preset(&self) -> String {
        let mut out = format!("DITTOMESH_SMART_MATERIAL v1 {}x{}\n", self.width, self.height);
        for l in &self.layers {
            let kind_tag = match &l.kind {
                MaterialLayerKind::Fill { .. } => "FILL",
                MaterialLayerKind::Paint { .. } => "PAINT",
                MaterialLayerKind::ProceduralGraph { .. } => "GRAPH",
                MaterialLayerKind::Adjustment { .. } => "ADJUST",
                MaterialLayerKind::Group { .. } => "GROUP",
            };
            out.push_str(&format!(
                "LAYER id={} name=\"{}\" kind={} vis={} op={:.3} blend={} proj={} ch={} mask_fx={}\n",
                l.id, l.name, kind_tag, l.visible as u8, l.opacity, l.blend_mode as u32,
                l.projection as u32, l.channels.0, l.mask.effects.len()
            ));
        }
        out
    }

    /// 3D-to-2D projection painting directly onto ANY layer's `MaskStack` bitmap (`target_value = 1.0` reveal / `0.0` erase)!
    pub fn paint_mask_3d_dab(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        center: [f32; 3],
        target_value: f32,
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
        symmetry: SymmetryFlags,
    ) -> u32 {
        self.sync_uv_gutter(mesh);
        let w = self.width;
        let h = self.height;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let sym_origin = self.brush_sym_origin;
        let radial_count = self.brush_radial_count;
        let radial_axis = self.brush_radial_axis;
        let front_face = self.brush_front_face;
        let brush_alpha = self.brush_alpha.clone();
        let brush_angle = self.brush_angle_rad;
        let inv_diam = 0.5 / radius.max(1e-5);
        let (ang_s, ang_c) = brush_angle.sin_cos();
        let mut stroke_anchors = std::mem::take(&mut self.stroke_anchors);

        let needs_bake = self
            .layers
            .iter()
            .find(|l| l.id == layer_id)
            .is_some_and(|l| l.mask.enabled && l.mask.bitmap.is_none() && !l.mask.effects.is_empty());
        let baked_smart = if needs_bake {
            let empty_anchors = HashMap::new();
            self.layers
                .iter()
                .find(|l| l.id == layer_id)
                .map(|l| l.mask.evaluate(w, h, &self.mesh_maps, &empty_anchors))
        } else {
            None
        };

        let strict_inside_ref = self.uv_strict_inside.as_slice();
        let cached_tri_uvs_ref = (self.cached_tri_uvs.len() == mesh.geom.tri_count() * 3)
            .then_some(self.cached_tri_uvs.as_slice());
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        let was_disabled = !layer.mask.enabled;
        let mut full_dirty = was_disabled;
        if let Some(baked) = baked_smart {
            layer.mask.bitmap = Some(std::sync::Arc::new(baked));
            layer.mask.effects.clear();
            layer.mask.invert_final = false;
            full_dirty = true;
        }
        layer.mask.enabled = true;
        let tv_raw = target_value.clamp(0.0, 1.0);
        let init_fill = if was_disabled && tv_raw < 0.5 { 1.0 } else { 0.0 };
        if layer.mask.bitmap.is_none() {
            full_dirty = true;
        }
        let tv = if layer.mask.invert_final { 1.0 - tv_raw } else { tv_raw };
        let bmp = std::sync::Arc::make_mut(
            layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w, h, init_fill))),
        );

        let mut centers: Vec<[f32; 3]> = Vec::with_capacity(16);
        let base_rel = [center[0] - sym_origin[0], center[1] - sym_origin[1], center[2] - sym_origin[2]];
        let rad_n = radial_count.clamp(1, 16);
        for ri in 0..rad_n {
            let ang = (ri as f32) * std::f32::consts::TAU / (rad_n as f32);
            let (sa, ca) = ang.sin_cos();
            let rot = match radial_axis {
                0 => [base_rel[0], base_rel[1] * ca - base_rel[2] * sa, base_rel[1] * sa + base_rel[2] * ca],
                2 => [base_rel[0] * ca - base_rel[1] * sa, base_rel[0] * sa + base_rel[1] * ca, base_rel[2]],
                _ => [base_rel[0] * ca + base_rel[2] * sa, base_rel[1], -base_rel[0] * sa + base_rel[2] * ca],
            };
            let mut mirrored = vec![rot];
            if symmetry.0 & SymmetryFlags::X.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([-mirrored[i][0], mirrored[i][1], mirrored[i][2]]); }
            }
            if symmetry.0 & SymmetryFlags::Y.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([mirrored[i][0], -mirrored[i][1], mirrored[i][2]]); }
            }
            if symmetry.0 & SymmetryFlags::Z.0 != 0 {
                let n = mirrored.len();
                for i in 0..n { mirrored.push([mirrored[i][0], mirrored[i][1], -mirrored[i][2]]); }
            }
            for m in mirrored {
                centers.push([m[0] + sym_origin[0], m[1] + sym_origin[1], m[2] + sym_origin[2]]);
            }
        }

        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        if stroke_anchors.len() != centers.len() {
            stroke_anchors.clear();
        }
        let mut total_hits = 0u32;
        let mut union_rect: Option<[u32; 4]> = None;
        for (ci, cpos) in centers.into_iter().enumerate() {
            let anchor = if ci < stroke_anchors.len() {
                stroke_anchors[ci]
            } else {
                let local_n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, cpos, radius);
                let init = init_anchor_frame(cpos, local_n);
                stroke_anchors.push(init);
                init
            };
            let (hits, rect) = rasterize_3d_dab_generic(
                &mesh.geom,
                &mesh.attrs,
                cached_tri_uvs_ref,
                bvh_ref,
                pbvh_ref,
                strict_inside_ref,
                w,
                h,
                udim_cols,
                udim_rows,
                face_group_filter,
                cpos,
                radius,
                strength,
                falloff,
                SymmetryFlags::NONE,
                front_face,
                0.05,
                |idx, wt, world_pos, _| {
                    let mut alpha_mul = 1.0f32;
                    if let Some(ref stamp) = brush_alpha {
                        let rel = [world_pos[0] - cpos[0], world_pos[1] - cpos[1], world_pos[2] - cpos[2]];
                        let lx = (rel[0] * anchor.tangent[0] + rel[1] * anchor.tangent[1] + rel[2] * anchor.tangent[2]) * inv_diam;
                        let ly = (rel[0] * anchor.bitangent[0] + rel[1] * anchor.bitangent[1] + rel[2] * anchor.bitangent[2]) * inv_diam;
                        let rx = lx * ang_c - ly * ang_s;
                        let ry = lx * ang_s + ly * ang_c;
                        alpha_mul = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                        if alpha_mul <= 1e-4 {
                            return;
                        }
                    }
                    let eff_wt = (wt * alpha_mul).clamp(0.0, 1.0);
                    let v = (bmp.data[idx][0] + (tv - bmp.data[idx][0]) * eff_wt).clamp(0.0, 1.0);
                    bmp.data[idx] = [v, v, v, 1.0];
                },
            );
            total_hits = total_hits.saturating_add(hits);
            if let Some([x0, y0, x1, y1]) = rect {
                union_rect = Some(match union_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
        }
        self.stroke_anchors = stroke_anchors;
        if full_dirty {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.mark_full_dirty();
        } else if let Some([x0, y0, x1, y1]) = union_rect {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.mark_dirty_rect(x0, y0, x1, y1);
        }
        total_hits
    }

    /// Multi-Threaded Tile-Binned Single-Pass 3D Mask Ribbon Painter (full parity with material brush ribbon!).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_mask_3d_ribbon(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        points: &[[f32; 3]],
        target_value: f32,
        radius: f32,
        strength: f32,
        falloff: FalloffCurve,
        symmetry: SymmetryFlags,
    ) -> u32 {
        if points.is_empty() || !radius.is_finite() || !strength.is_finite() {
            return 0;
        }
        self.sync_uv_gutter(mesh);
        let w = self.width;
        let h = self.height;
        let wu = w as usize;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let face_group_filter = self.active_face_group;
        let sym_origin = self.brush_sym_origin;
        let radial_count = self.brush_radial_count;
        let radial_axis = self.brush_radial_axis;
        let front_face = self.brush_front_face;
        let brush_alpha = self.brush_alpha.clone();
        let brush_angle = self.brush_angle_rad;
        let r = radius.max(1e-5);
        let r2 = r * r;
        let inv_r = 1.0 / r;
        let inv_diam = 0.5 / r;
        let (ang_s, ang_c) = brush_angle.sin_cos();

        let needs_bake = self
            .layers
            .iter()
            .find(|l| l.id == layer_id)
            .is_some_and(|l| l.mask.enabled && l.mask.bitmap.is_none() && !l.mask.effects.is_empty());
        let baked_smart = if needs_bake {
            let empty_anchors = HashMap::new();
            self.layers
                .iter()
                .find(|l| l.id == layer_id)
                .map(|l| l.mask.evaluate(w, h, &self.mesh_maps, &empty_anchors))
        } else {
            None
        };

        let mut sym_xforms: Vec<(f32, f32, [f32; 3])> = Vec::with_capacity(16);
        let rad_n = radial_count.clamp(1, 16);
        for ri in 0..rad_n {
            let ang = (ri as f32) * std::f32::consts::TAU / (rad_n as f32);
            let (sa, ca) = ang.sin_cos();
            let mut signs = vec![[1.0f32, 1.0, 1.0]];
            if symmetry.0 & SymmetryFlags::X.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([-signs[i][0], signs[i][1], signs[i][2]]); }
            }
            if symmetry.0 & SymmetryFlags::Y.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([signs[i][0], -signs[i][1], signs[i][2]]); }
            }
            if symmetry.0 & SymmetryFlags::Z.0 != 0 {
                let n = signs.len();
                for i in 0..n { signs.push([signs[i][0], signs[i][1], -signs[i][2]]); }
            }
            for sgn in signs {
                sym_xforms.push((sa, ca, sgn));
            }
        }
        let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
        let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
        let ext = mesh.geom.aabb.extent();
        let aabb_center = mesh.geom.aabb.center();
        let mesh_diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-3);
        // Only mirrored copies project back onto the surface. The original uses the
        // brush facing direction directly, so avoid a second BVH walk on every dab.
        let proj_base_n = if sym_xforms.len() > 1 {
            let mid = points[points.len() / 2];
            let n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, mid, r.max(mesh_diag * 0.025));
            if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 0.25 { Some(n) } else { front_face }
        } else {
            None
        };

        let mut sym_groups: Vec<Vec<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
        let mut group_bounds: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(sym_xforms.len());
        let mut group_normals: Vec<Option<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
        for (xi, &(sa, ca, sgn)) in sym_xforms.iter().enumerate() {
            let xform_dir = |n: [f32; 3]| -> [f32; 3] {
                let rn = match radial_axis {
                    0 => [n[0], n[1] * ca - n[2] * sa, n[1] * sa + n[2] * ca],
                    2 => [n[0] * ca - n[1] * sa, n[0] * sa + n[1] * ca, n[2]],
                    _ => [n[0] * ca + n[2] * sa, n[1], -n[0] * sa + n[2] * ca],
                };
                normalize3([rn[0] * sgn[0], rn[1] * sgn[1], rn[2] * sgn[2]])
            };
            let proj_dir = proj_base_n.map(xform_dir);
            let mut pts = Vec::with_capacity(points.len());
            let mut gmin = [f32::INFINITY; 3];
            let mut gmax = [f32::NEG_INFINITY; 3];
            let mut last_hit_norm: Option<[f32; 3]> = None;
            for &p in points {
                let rel = [p[0] - sym_origin[0], p[1] - sym_origin[1], p[2] - sym_origin[2]];
                let rot = match radial_axis {
                    0 => [rel[0], rel[1] * ca - rel[2] * sa, rel[1] * sa + rel[2] * ca],
                    2 => [rel[0] * ca - rel[1] * sa, rel[0] * sa + rel[1] * ca, rel[2]],
                    _ => [rel[0] * ca + rel[2] * sa, rel[1], -rel[0] * sa + rel[2] * ca],
                };
                let c_raw = [
                    rot[0] * sgn[0] + sym_origin[0],
                    rot[1] * sgn[1] + sym_origin[1],
                    rot[2] * sgn[2] + sym_origin[2],
                ];
                let (c, hit_n) = if xi > 0 {
                    let dir = proj_dir.unwrap_or_else(|| {
                        normalize3([c_raw[0] - aabb_center[0], c_raw[1] - aabb_center[1], c_raw[2] - aabb_center[2]])
                    });
                    project_symmetry_point_onto_surface(&mesh.geom, bvh_ref, c_raw, dir, mesh_diag, r)
                } else {
                    (c_raw, None)
                };
                if hit_n.is_some() {
                    last_hit_norm = hit_n;
                }
                for k in 0..3 {
                    gmin[k] = gmin[k].min(c[k] - r);
                    gmax[k] = gmax[k].max(c[k] + r);
                }
                pts.push(c);
            }
            sym_groups.push(pts);
            group_bounds.push((gmin, gmax));
            let gn = if xi == 0 {
                front_face.map(xform_dir)
            } else if front_face.is_some() {
                last_hit_norm.or(proj_dir)
            } else {
                None
            };
            group_normals.push(gn);
        }

        let tc = mesh.geom.tri_count();
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let cached_tri_uvs_opt = (self.cached_tri_uvs.len() == tc * 3).then_some(self.cached_tri_uvs.as_slice());
        let group_slices: Vec<&[[f32; 3]]> = sym_groups.iter().map(|v| v.as_slice()).collect();

        let mut scratch = std::mem::take(&mut self.ribbon_scratch);
        bin_ribbon_triangles_by_uv_tile(
            &mesh.geom,
            &mesh.attrs,
            cached_tri_uvs_opt,
            bvh_ref,
            pbvh_ref,
            w,
            h,
            udim_cols,
            udim_rows,
            face_group_filter,
            &group_slices,
            r,
            front_face,
            0.05,
            &mut scratch,
        );
        let mut stroke_anchors = std::mem::take(&mut self.stroke_anchors);
        if stroke_anchors.len() != sym_groups.len() {
            stroke_anchors.clear();
            for grp in &sym_groups {
                let c0 = grp[0];
                let local_n = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, c0, r);
                stroke_anchors.push(init_anchor_frame(c0, local_n));
            }
        }
        // For radial symmetry copies (gi > 0), ensure front-face normal follows projected surface normal.
        if rad_n > 1 && front_face.is_some() {
            for gi in 1..group_normals.len() {
                if group_normals[gi].is_none() {
                    let mid_pt = sym_groups[gi][sym_groups[gi].len() / 2];
                    let ln = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, mid_pt, r);
                    let len2 = ln[0] * ln[0] + ln[1] * ln[1] + ln[2] * ln[2];
                    group_normals[gi] = if len2 > 0.25 { Some(ln) } else { None };
                }
            }
        }

        let tile_cols = self.dirty_tiles.cols;
        let strict_p = self.uv_strict_inside.as_ptr() as usize;
        let strict_len = self.uv_strict_inside.len();
        let pre_mask_disabled = self.layers.iter().find(|l| l.id == layer_id).is_some_and(|l| !l.mask.enabled);
        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        if let Some(su) = &mut stroke_undo {
            su.is_mask = true;
            if (pre_mask_disabled || baked_smart.is_some()) && su.structural_snapshot.is_none() {
                su.structural_snapshot = Some((clone_layers_for_undo(&self.layers), self.next_id));
            }
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            self.ribbon_scratch = scratch;
            self.stroke_anchors = stroke_anchors;
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            return 0;
        };
        let was_disabled = !layer.mask.enabled;
        let mut full_dirty = was_disabled;
        if let Some(baked) = baked_smart {
            layer.mask.bitmap = Some(std::sync::Arc::new(baked));
            layer.mask.effects.clear();
            layer.mask.invert_final = false;
            full_dirty = true;
        }
        layer.mask.enabled = true;
        let tv_raw = target_value.clamp(0.0, 1.0);
        let init_fill = if was_disabled && tv_raw < 0.5 { 1.0 } else { 0.0 };
        if was_disabled {
            // Auto-created mask starts full white (1.0) when erasing/hiding, or empty black (0.0) when revealing.
            layer.mask.bitmap = Some(std::sync::Arc::new(Tex2D::new_gray(w, h, init_fill)));
            layer.mask.effects.clear();
            layer.mask.invert_final = false;
            full_dirty = true;
        } else if layer.mask.bitmap.is_none() {
            full_dirty = true;
        }
        let tv = if layer.mask.invert_final { 1.0 - tv_raw } else { tv_raw };
        let layer_ch_bits = pack_channels_for_pbr_mask(layer.channels, false) | PACK_CH_BASE;
        let bmp = std::sync::Arc::make_mut(
            layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w, h, init_fill))),
        );

        let num_active = scratch.active_tiles.len();
        if num_active == 0 {
            self.ribbon_scratch = scratch;
            self.stroke_anchors = stroke_anchors;
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            if full_dirty {
                if let Some(l) = self.get_layer_mut(layer_id) {
                    l.cache_dirty = true;
                }
                self.mark_full_dirty();
            }
            return 0;
        }
        if let Some(su) = &mut stroke_undo {
            if su.structural_snapshot.is_none() {
                for &(tile_id, _, _) in &scratch.active_tiles {
                    let tx0 = (tile_id % tile_cols) << DIRTY_TILE_SHIFT;
                    let ty0 = (tile_id / tile_cols) << DIRTY_TILE_SHIFT;
                    let tx1 = (tx0 + 64).min(w);
                    let ty1 = (ty0 + 64).min(h);
                    for py in ty0..ty1 {
                        let row = py as usize * wu;
                        for px in tx0..tx1 {
                            let idx = row + px as usize;
                            let wd = idx >> 6;
                            let bit = 1u64 << (idx & 63);
                            if (su.touched[wd] & bit) == 0 {
                                su.touched[wd] |= bit;
                                su.mask_entries.push((idx, bmp.data[idx]));
                            }
                        }
                    }
                }
            }
        }

        scratch.tile_hits.clear();
        scratch.tile_hits.resize(num_active, 0u32);
        scratch.tile_px_bounds.clear();
        scratch.tile_px_bounds.resize(num_active, [64, 64, 0, 0]);
        let bmp_p = bmp.data.as_mut_ptr() as usize;
        let th_p = scratch.tile_hits.as_mut_ptr() as usize;
        let tb_p = scratch.tile_px_bounds.as_mut_ptr() as usize;
        let geom = &mesh.geom;
        let effective_cu = corner_uvs.or_else(|| {
            (self.cached_tri_uvs.len() == tc * 3).then_some(self.cached_tri_uvs.as_slice())
        });
        let active_ref = &scratch.active_tiles;
        let bins_ref = &scratch.tile_bins;
        let anchors_ref = &stroke_anchors;
        let groups_ref = &sym_groups;
        let bounds_ref = &group_bounds;
        let normals_ref = &group_normals;
        let alpha_ref = brush_alpha.as_ref();
        let need_nrm_interp = front_face.is_some();

        let hardness = self.brush_falloff_hardness.clamp(0.0, 1.0);
        let run_tiles = |ts: usize, te: usize| unsafe {
            let strict_ptr = strict_p as *const u8;
            let bmp_ptr = bmp_p as *mut [f32; 4];
            let hits_ptr = th_p as *mut u32;
            let bounds_ptr = tb_p as *mut [u8; 4];
            let mut local_dabs = [([0.0f32; 3], 0u16); 64];
            for ti in ts..te {
                let (tile_id, bin_s, bin_e) = active_ref[ti];
                let tx0 = (tile_id % tile_cols) << DIRTY_TILE_SHIFT;
                let ty0 = (tile_id / tile_cols) << DIRTY_TILE_SHIFT;
                let tx1 = (tx0 + 64).min(w) - 1;
                let ty1 = (ty0 + 64).min(h) - 1;
                let mut local_hits = 0u32;
                let mut min_lx = 64u8;
                let mut min_ly = 64u8;
                let mut max_lx = 0u8;
                let mut max_ly = 0u8;
                let mut pixel_written = [0u64; 64];
                let _ = (strict_ptr, strict_len);

                for bi in bin_s..bin_e {
                    let t = bins_ref[bi].1 as usize;
                    let tb = t * 3;
                    let (a, b, c) = (
                        geom.tri_indices[tb] as usize,
                        geom.tri_indices[tb + 1] as usize,
                        geom.tri_indices[tb + 2] as usize,
                    );
                    let (ax, ay, az) = (geom.px[a], geom.py[a], geom.pz[a]);
                    let (bx, by, bz) = (geom.px[b], geom.py[b], geom.pz[b]);
                    let (cx, cy, cz) = (geom.px[c], geom.py[c], geom.pz[c]);
                    let tmin_x = ax.min(bx).min(cx) - r;
                    let tmax_x = ax.max(bx).max(cx) + r;
                    let tmin_y = ay.min(by).min(cy) - r;
                    let tmax_y = ay.max(by).max(cy) + r;
                    let tmin_z = az.min(bz).min(cz) - r;
                    let tmax_z = az.max(bz).max(cz) + r;
                    let (anx, any, anz) = (geom.nx[a], geom.ny[a], geom.nz[a]);
                    let (bnx, bny, bnz) = (geom.nx[b], geom.ny[b], geom.nz[b]);
                    let (cnx, cny, cnz) = (geom.nx[c], geom.ny[c], geom.nz[c]);

                    let mut local_cnt = 0usize;
                    let mut local_overflow = false;
                    for gi in 0..groups_ref.len() {
                        let (gmin, gmax) = bounds_ref[gi];
                        if tmax_x < gmin[0] || tmin_x > gmax[0]
                            || tmax_y < gmin[1] || tmin_y > gmax[1]
                            || tmax_z < gmin[2] || tmin_z > gmax[2]
                        {
                            continue;
                        }
                        if let Some(fnrm) = normals_ref[gi] {
                            let da = anx * fnrm[0] + any * fnrm[1] + anz * fnrm[2];
                            let db = bnx * fnrm[0] + bny * fnrm[1] + bnz * fnrm[2];
                            let dc = cnx * fnrm[0] + cny * fnrm[1] + cnz * fnrm[2];
                            if da.max(db).max(dc) < 0.05 {
                                continue;
                            }
                        }
                        for &cpos in &groups_ref[gi] {
                            if cpos[0] >= tmin_x && cpos[0] <= tmax_x
                                && cpos[1] >= tmin_y && cpos[1] <= tmax_y
                                && cpos[2] >= tmin_z && cpos[2] <= tmax_z
                            {
                                if local_cnt < local_dabs.len() {
                                    local_dabs[local_cnt] = (cpos, gi as u16);
                                    local_cnt += 1;
                                } else {
                                    local_overflow = true;
                                }
                            }
                        }
                    }
                    if local_cnt == 0 && !local_overflow {
                        continue;
                    }

                    let uvs = if let Some(cu) = effective_cu {
                        [cu[tb], cu[tb + 1], cu[tb + 2]]
                    } else if let Some(vu) = vert_uvs {
                        [vu[a], vu[b], vu[c]]
                    } else {
                        continue;
                    };
                    let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
                    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
                    if denom.abs() < 1e-8 {
                        continue;
                    }
                    let inv_d = 1.0 / denom;
                    let x0 = ((p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(tx0 as i32, tx1 as i32)) as u32;
                    let x1 = ((p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(tx0 as i32, tx1 as i32)) as u32;
                    let y0 = ((p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(ty0 as i32, ty1 as i32)) as u32;
                    let y1 = ((p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(ty0 as i32, ty1 as i32)) as u32;
                    let dl0_dx = (p1[1] - p2[1]) * inv_d;
                    let dl1_dx = (p2[1] - p0[1]) * inv_d;
                    let dl0_dy = (p2[0] - p1[0]) * inv_d;
                    let dl1_dy = (p0[0] - p2[0]) * inv_d;
                    let fx0 = x0 as f32 + 0.5;
                    let (ac_x, ac_y, ac_z) = (ax - cx, ay - cy, az - cz);
                    let (bc_x, bc_y, bc_z) = (bx - cx, by - cy, bz - cz);
                    let (dwx_dx, dwy_dx, dwz_dx) = (dl0_dx * ac_x + dl1_dx * bc_x, dl0_dx * ac_y + dl1_dx * bc_y, dl0_dx * ac_z + dl1_dx * bc_z);
                    let (dwx_dy, dwy_dy, dwz_dy) = (dl0_dy * ac_x + dl1_dy * bc_x, dl0_dy * ac_y + dl1_dy * bc_y, dl0_dy * ac_z + dl1_dy * bc_z);
                    let texel_world = (dwx_dx * dwx_dx + dwy_dx * dwy_dx + dwz_dx * dwz_dx)
                        .max(dwx_dy * dwx_dy + dwy_dy * dwy_dy + dwz_dy * dwz_dy)
                        .sqrt();
                    let tri_hardness = hardness.min((1.0 - texel_world * 1.25 * inv_r).clamp(0.0, 0.995));
                    let (an_c_x, an_c_y, an_c_z) = (anx - cnx, any - cny, anz - cnz);
                    let (bn_c_x, bn_c_y, bn_c_z) = (bnx - cnx, bny - cny, bnz - cnz);
                    let (dnx_dx, dny_dx, dnz_dx) = (dl0_dx * an_c_x + dl1_dx * bn_c_x, dl0_dx * an_c_y + dl1_dx * bn_c_y, dl0_dx * an_c_z + dl1_dx * bn_c_z);

                    for py in y0..=y1 {
                        let fy = py as f32 + 0.5;
                        let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                        let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                        let mut wx = cx + ac_x * l0 + bc_x * l1;
                        let mut wy = cy + ac_y * l0 + bc_y * l1;
                        let mut wz = cz + ac_z * l0 + bc_z * l1;
                        let mut nx = cnx + an_c_x * l0 + bn_c_x * l1;
                        let mut ny = cny + an_c_y * l0 + bn_c_y * l1;
                        let mut nz = cnz + an_c_z * l0 + bn_c_z * l1;
                        let row = py as usize * wu;
                        let ly_tile = (py - ty0) as usize;
                        for px in x0..=x1 {
                            let l2 = 1.0 - l0 - l1;
                            if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                                let idx = row + px as usize;
                                let lx_tile = (px - tx0) as usize;
                                let lbit = 1u64 << lx_tile;
                                if (pixel_written[ly_tile] & lbit) == 0 {
                                    let (ewx, ewy, ewz, enx, eny, enz) = (wx, wy, wz, nx, ny, nz);
                                    let mut rem = 1.0f32;
                                    if !local_overflow {
                                        for di in 0..local_cnt {
                                            let (cpos, gi_u16) = local_dabs[di];
                                            let dx = ewx - cpos[0];
                                            let dy = ewy - cpos[1];
                                            let dz = ewz - cpos[2];
                                            let d2 = dx * dx + dy * dy + dz * dz;
                                            if d2 >= r2 {
                                                continue;
                                            }
                                            let gi = gi_u16 as usize;
                                            let mut normal_w = 1.0f32;
                                            if let Some(fnrm) = normals_ref[gi] {
                                                let nd = enx * fnrm[0] + eny * fnrm[1] + enz * fnrm[2];
                                                if nd < 0.05 {
                                                    continue;
                                                }
                                                normal_w = ((nd - 0.05) / 0.15).clamp(0.0, 1.0);
                                            }
                                            let mut wt = eval_falloff_with_hardness(falloff, d2.sqrt() * inv_r, tri_hardness) * strength * normal_w;
                                            if wt <= 1e-6 {
                                                continue;
                                            }
                                            if let Some(stamp) = alpha_ref {
                                                let anchor = anchors_ref[gi];
                                                let lx = (dx * anchor.tangent[0] + dy * anchor.tangent[1] + dz * anchor.tangent[2]) * inv_diam;
                                                let ly = (dx * anchor.bitangent[0] + dy * anchor.bitangent[1] + dz * anchor.bitangent[2]) * inv_diam;
                                                let rx = lx * ang_c - ly * ang_s;
                                                let ry = lx * ang_s + ly * ang_c;
                                                let am = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                                                if am <= 1e-4 {
                                                    continue;
                                                }
                                                wt *= am;
                                            }
                                            rem *= 1.0 - wt.clamp(0.0, 1.0);
                                            if rem <= 1e-4 {
                                                break;
                                            }
                                        }
                                    } else {
                                        for gi in 0..groups_ref.len() {
                                            let (gmin, gmax) = bounds_ref[gi];
                                            if ewx < gmin[0] || ewx > gmax[0] || ewy < gmin[1] || ewy > gmax[1] || ewz < gmin[2] || ewz > gmax[2] {
                                                continue;
                                            }
                                            let mut normal_w = 1.0f32;
                                            if let Some(fnrm) = normals_ref[gi] {
                                                let nd = enx * fnrm[0] + eny * fnrm[1] + enz * fnrm[2];
                                                if nd < 0.05 {
                                                    continue;
                                                }
                                                normal_w = ((nd - 0.05) / 0.15).clamp(0.0, 1.0);
                                            }
                                            let anchor = anchors_ref[gi];
                                            for &cpos in &groups_ref[gi] {
                                                let dx = ewx - cpos[0];
                                                let dy = ewy - cpos[1];
                                                let dz = ewz - cpos[2];
                                                let d2 = dx * dx + dy * dy + dz * dz;
                                                if d2 >= r2 {
                                                    continue;
                                                }
                                                let mut wt = eval_falloff_with_hardness(falloff, d2.sqrt() * inv_r, tri_hardness) * strength * normal_w;
                                                if wt <= 1e-6 {
                                                    continue;
                                                }
                                                if let Some(stamp) = alpha_ref {
                                                    let lx = (dx * anchor.tangent[0] + dy * anchor.tangent[1] + dz * anchor.tangent[2]) * inv_diam;
                                                    let ly = (dx * anchor.bitangent[0] + dy * anchor.bitangent[1] + dz * anchor.bitangent[2]) * inv_diam;
                                                    let rx = lx * ang_c - ly * ang_s;
                                                    let ry = lx * ang_s + ly * ang_c;
                                                    let am = stamp.sample(rx + 0.5, ry + 0.5).clamp(0.0, 1.0);
                                                    if am <= 1e-4 {
                                                        continue;
                                                    }
                                                    wt *= am;
                                                }
                                                rem *= 1.0 - wt.clamp(0.0, 1.0);
                                                if rem <= 1e-4 {
                                                    break;
                                                }
                                            }
                                            if rem <= 1e-4 {
                                                break;
                                            }
                                        }
                                    }
                                    let comb_w = (1.0 - rem).clamp(0.0, 1.0);
                                    if comb_w > 1e-6 {
                                        pixel_written[ly_tile] |= lbit;
                                        let lx_u8 = lx_tile as u8;
                                        let ly_u8 = ly_tile as u8;
                                        if lx_u8 < min_lx { min_lx = lx_u8; }
                                        if ly_u8 < min_ly { min_ly = ly_u8; }
                                        if lx_u8 + 1 > max_lx { max_lx = lx_u8 + 1; }
                                        if ly_u8 + 1 > max_ly { max_ly = ly_u8 + 1; }
                                        let cur = (*bmp_ptr.add(idx))[0];
                                        let v = (cur + (tv - cur) * comb_w).clamp(0.0, 1.0);
                                        *bmp_ptr.add(idx) = [v, v, v, 1.0];
                                        local_hits += 1;
                                    }
                                }
                            }
                            l0 += dl0_dx;
                            l1 += dl1_dx;
                            wx += dwx_dx;
                            wy += dwy_dx;
                            wz += dwz_dx;
                            if need_nrm_interp {
                                nx += dnx_dx;
                                ny += dny_dx;
                                nz += dnz_dx;
                            }
                        }
                    }
                }
                *hits_ptr.add(ti) = local_hits;
                if local_hits > 0 {
                    *bounds_ptr.add(ti) = [min_lx, min_ly, max_lx, max_ly];
                }
            }
        };

        if num_active >= 2 {
            parallel_for(num_active, 1, run_tiles);
        } else {
            run_tiles(0, num_active);
        }

        let mut total_hits = 0u32;
        let mut union_rect: Option<[u32; 4]> = None;
        for ti in 0..num_active {
            let h_cnt = scratch.tile_hits[ti];
            if h_cnt == 0 {
                continue;
            }
            total_hits = total_hits.saturating_add(h_cnt);
            let tile_id = scratch.active_tiles[ti].0;
            let b = scratch.tile_px_bounds[ti];
            self.dirty_tiles.mark_tile_local_rect(tile_id, b[0], b[1], b[2], b[3]);
            let ox = (tile_id % tile_cols) << DIRTY_TILE_SHIFT;
            let oy = (tile_id / tile_cols) << DIRTY_TILE_SHIFT;
            let tb = [
                ox + b[0] as u32,
                oy + b[1] as u32,
                (ox + b[2] as u32).min(w),
                (oy + b[3] as u32).min(h),
            ];
            union_rect = Some(match union_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(tb[0]), ay0.min(tb[1]), ax1.max(tb[2]), ay1.max(tb[3])],
                None => tb,
            });
        }
        self.ribbon_scratch = scratch;
        self.stroke_anchors = stroke_anchors;
        if let Some(mut su) = stroke_undo {
            if let Some([x0, y0, x1, y1]) = union_rect {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
            self.stroke_undo = Some(su);
        }
        if full_dirty {
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
            self.mark_full_dirty();
        } else if total_hits > 0 {
            self.dirty_channels |= layer_ch_bits;
            self.note_layer_edit(layer_id);
            if let Some([x0, y0, x1, y1]) = union_rect {
                self.dirty_rect = Some(match self.dirty_rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
            if let Some(l) = self.get_layer_mut(layer_id) {
                l.cache_dirty = true;
            }
        }
        total_hits
    }

    /// Re-composites the full multi-layer PBR stack (including Smart Masks, Anchor Points, Filters & RNM Normals).
    pub fn evaluate_full(&mut self) {
        self.invalidate_layer_caches();
        self.mark_full_dirty();
        self.evaluate_dirty();
    }

    /// True O(touched_tiles) Sparse-Tile Incremental Compositor:
    /// - Evaluates ONLY the merged 64×64 dirty tile strips (never unioning distant UV islands or symmetry mirrors!)
    /// - Reuses cached per-layer masks & procedural graphs (zero 16 MB bitmap clones)
    /// - Visits ONLY seam pairs indexed in dirty tiles (O(dirty_seams), never O(total_seams)!)
    /// - Skips Height-to-Normal Scharr + RNM + normal seam stitching completely when Height/Normal didn't change!
    pub fn evaluate_dirty(&mut self) -> [u32; 4] {
        let legacy_rect = self.dirty_rect.take();
        if self.dirty_tiles.is_empty() {
            if let Some([x0, y0, x1, y1]) = legacy_rect {
                self.dirty_tiles.mark_rect(x0, y0, x1, y1);
            } else {
                return [0, 0, 0, 0];
            }
        }
        let w = self.width;
        let h = self.height;
        let mut eval_tiles = self.dirty_tiles.clone();
        self.dirty_tiles.clear();
        let mut eval_channels = if self.dirty_channels == 0 { PACK_CH_ALL } else { self.dirty_channels };
        self.dirty_channels = 0;
        let height_known_varied = self.dirty_height_varied;
        self.dirty_height_varied = false;

        let is_full = match legacy_rect {
            // Dabs across a UV seam may span the atlas but touch just two tiles.
            Some([0, 0, rx1, ry1]) if rx1 >= w && ry1 >= h => eval_tiles.is_full(),
            Some(_) => false,
            None => eval_tiles.is_full(),
        };
        let any_proc_normal = self.layers.iter().any(|l| {
            matches!(l.kind, MaterialLayerKind::ProceduralGraph { .. } | MaterialLayerKind::Group { .. })
        });
        let need_normal = is_full || (eval_channels & PACK_CH_NORMAL) != 0 || any_proc_normal;
        let need_base = is_full || (eval_channels & PACK_CH_BASE) != 0;
        let need_aorm = is_full || (eval_channels & PACK_CH_AORM) != 0;
        let need_emissive = is_full || (eval_channels & PACK_CH_EMISSIVE) != 0;

        let custom_specs_empty = self.custom_channels.is_empty();
        let below_eligible = !is_full
            && self.layers.len() >= 2
            && custom_specs_empty
            && cacheable_layers(&self.layers);
        let edit_idx_opt = if below_eligible {
            self.last_edited_layer_id
                .and_then(|eid| {
                    // For nested paint, replay its containing group but reuse the stable prefix.
                    self.layers.iter().position(|l| l.id == eid || matches!(
                        &l.kind, MaterialLayerKind::Group { children, .. } if find_layer_ref(children, eid).is_some()
                    )).map(|idx| (eid, idx))
                })
                .filter(|&(_, idx)| idx >= 1)
        } else {
            None
        };
        let top_fast = edit_idx_opt.is_some_and(|(_, edit_idx)| {
            edit_idx == self.layers.len() - 1 && {
                let top = &self.layers[edit_idx];
                top.visible
                    && top.opacity > 1e-6
                    && top.blend_mode == LayerBlendMode::Normal
                    && top.channel_overrides.base_color.is_none()
                    && top.channel_overrides.metallic.is_none()
                    && top.channel_overrides.roughness.is_none()
                    && top.channel_overrides.height.is_none()
                    && top.channel_overrides.normal.is_none()
                    && top.channel_overrides.ao.is_none()
                    && top.channel_overrides.emissive.is_none()
                    && matches!(top.kind, MaterialLayerKind::Paint { .. })
                    && (!top.mask.enabled || (top.mask.effects.is_empty() && !top.mask.invert_final && top.mask.bitmap.is_some()))
            }
        });
        let top_has_direct_normal = edit_idx_opt.is_some_and(|(_, edit_idx)| {
            let top = &self.layers[edit_idx];
            if let MaterialLayerKind::Paint { channels, .. } = &top.kind {
                top.channels.contains(PbrChannelMask::NORMAL) && !channels.normal.data.is_empty()
            } else {
                false
            }
        });
        // Defer ±1px Scharr halo & normal seam expansion ONLY when a fast top paint stroke may leave height unchanged
        // (skipping Pass 2 re-composite & 2nd-hop seam cascade completely for textured height materials like Brushed Copper!).
        let defer_normal = !is_full && need_normal && top_fast && !top_has_direct_normal && !height_known_varied;
        let eager_normal_expand = !is_full && need_normal && !defer_normal;

        // Expand ONLY exact per-tile dirty pixel bounds by ±1px for 3×3 Scharr halos (never exploding into 8 untouched neighbor tiles!).
        if eager_normal_expand {
            eval_tiles.expand_pixels_by(1);
        }
        // Include ONLY 1-hop seam partner pixel boxes for seam pairs within `halo` of actually dirty pixels
        // (queries neighbor tile seam buckets ONLY when dirty pixels lie within `halo` of a tile border).
        if !is_full && (self.seam_blend_px > 0 || eager_normal_expand) && !self.seam_pairs_by_tile.is_empty() {
            let wu_t = w as usize;
            let halo = self.seam_blend_px.min(8) + if eager_normal_expand { 1 } else { 0 };
            let mut query_grid = eval_tiles.clone();
            query_grid.expand_pixels_by(halo);
            let mut query_ids: Vec<u32> = Vec::new();
            query_grid.collect_dirty_tile_indices(&mut query_ids);
            let mut partner_marks: Vec<[u32; 4]> = Vec::new();
            for tid in query_ids {
                if let Some(bucket) = self.seam_pairs_by_tile.get(tid as usize) {
                    for &pi in bucket {
                        let pair = self.uv_seam_pairs[pi as usize];
                        let ia = pair.idx_a as usize;
                        let ib = pair.idx_b as usize;
                        let ax = (ia % wu_t) as u32;
                        let ay = (ia / wu_t) as u32;
                        let bx = (ib % wu_t) as u32;
                        let by = (ib / wu_t) as u32;
                        if !query_grid.contains_pixel(ax, ay) && !query_grid.contains_pixel(bx, by) {
                            continue;
                        }
                        partner_marks.push([
                            ax.saturating_sub(halo),
                            ay.saturating_sub(halo),
                            (ax + halo + 1).min(w),
                            (ay + halo + 1).min(h),
                        ]);
                        partner_marks.push([
                            bx.saturating_sub(halo),
                            by.saturating_sub(halo),
                            (bx + halo + 1).min(w),
                            (by + halo + 1).min(h),
                        ]);
                    }
                }
            }
            for [mx0, my0, mx1, my1] in partner_marks {
                eval_tiles.mark_rect(mx0, my0, mx1, my1);
            }
            // Close any unpaired seam endpoints touched by narrow-island partner halos so
            // incremental seam/normal stitching never mixes a freshly recomputed side with a stale partner.
            let mut closure_ids: Vec<u32> = Vec::new();
            eval_tiles.collect_dirty_tile_indices(&mut closure_ids);
            let mut closure_marks: Vec<[u32; 4]> = Vec::new();
            for tid in closure_ids {
                if let Some(bucket) = self.seam_pairs_by_tile.get(tid as usize) {
                    for &pi in bucket {
                        let pair = self.uv_seam_pairs[pi as usize];
                        let ia = pair.idx_a as usize;
                        let ib = pair.idx_b as usize;
                        let ax = (ia % wu_t) as u32;
                        let ay = (ia / wu_t) as u32;
                        let bx = (ib % wu_t) as u32;
                        let by = (ib / wu_t) as u32;
                        let a_in = eval_tiles.contains_pixel(ax, ay);
                        let b_in = eval_tiles.contains_pixel(bx, by);
                        if a_in != b_in {
                            let (mx, my) = if a_in { (bx, by) } else { (ax, ay) };
                            closure_marks.push([
                                mx.saturating_sub(halo),
                                my.saturating_sub(halo),
                                (mx + halo + 1).min(w),
                                (my + halo + 1).min(h),
                            ]);
                        }
                    }
                }
            }
            for [mx0, my0, mx1, my1] in closure_marks {
                eval_tiles.mark_rect(mx0, my0, mx1, my1);
            }
        }

        let mut comp_rects: Vec<[u32; 4]> = Vec::new();
        if is_full {
            comp_rects.push([0, 0, w, h]);
        } else {
            eval_tiles.collect_tight_merged_rects(&mut comp_rects);
        }
        if comp_rects.is_empty() {
            return [0, 0, 0, 0];
        }
        let mut union_comp = [w, h, 0u32, 0u32];
        for &r in &comp_rects {
            union_comp[0] = union_comp[0].min(r[0]);
            union_comp[1] = union_comp[1].min(r[1]);
            union_comp[2] = union_comp[2].max(r[2]);
            union_comp[3] = union_comp[3].max(r[3]);
        }

        let mut anchors: HashMap<String, AnchorSnapshot> = HashMap::new();
        let mesh_maps = &self.mesh_maps;
        let wu = w as usize;
        let hdr_mode = self.hdr_unclamped;
        let udim_cols = self.udim_cols;
        let udim_rows = self.udim_rows;
        let custom_specs = &self.custom_channels;
        let ch_gate = if is_full { PACK_CH_ALL } else { eval_channels };

        let mut layer_passes = 0u32;
        let mut actual_need_normal = need_normal;
        let mut normal_comp_rects: Vec<[u32; 4]> = Vec::new();
        let mut uniform_base_fill_cache: Option<BelowTilePx> = None;

        if let Some((edit_id, edit_idx)) = edit_idx_opt {
            // Case A (Zero-Alloc 2-Layer Register Fast Path): Layer 0 is a simple uniform Fill and Layer 1 is top Normal Paint!
            let uniform_base_fill = if edit_idx == 1 && top_fast {
                let l0 = &self.layers[0];
                if l0.visible
                    && l0.opacity >= 1.0 - 1e-6
                    && l0.blend_mode == LayerBlendMode::Normal
                    && !l0.mask.enabled
                    && l0.filters.is_empty()
                    && l0.channel_overrides.base_color.is_none()
                    && l0.channel_overrides.metallic.is_none()
                    && l0.channel_overrides.roughness.is_none()
                    && l0.channel_overrides.height.is_none()
                    && l0.channel_overrides.emissive.is_none()
                {
                    if let MaterialLayerKind::Fill { base_color, metallic, roughness, height, emissive, maps: None, .. } = &l0.kind {
                        let ch0 = l0.channels;
                        let mut bc = if ch0.contains(PbrChannelMask::BASE_COLOR) { *base_color } else { [0.5; 4] };
                        bc[3] = if ch0.contains(PbrChannelMask::OPACITY) { base_color[3].clamp(0.0, 1.0) } else { 1.0 };
                        Some(BelowTilePx {
                            bc,
                            mt: if ch0.contains(PbrChannelMask::METALLIC) { *metallic } else { 0.0 },
                            rg: if ch0.contains(PbrChannelMask::ROUGHNESS) { *roughness } else { 0.5 },
                            ht: if ch0.contains(PbrChannelMask::HEIGHT) { *height } else { 0.5 },
                            ao: 1.0,
                            nr: [0.5, 0.5, 1.0],
                            em: if ch0.contains(PbrChannelMask::EMISSIVE) { *emissive } else { [0.0, 0.0, 0.0] },
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            uniform_base_fill_cache = uniform_base_fill;

            if let Some(fill_px) = uniform_base_fill {
                let top = &mut self.layers[edit_idx];
                top.cache_dirty = false;
                let mask_ref = if top.mask.enabled { top.mask.bitmap.as_deref() } else { None };
                let MaterialLayerKind::Paint { channels, paint_alpha } = &top.kind else { unreachable!() };
                let nrm_changed = fused_uniform_fill_and_blend_normal_paint(
                    &mut self.composite,
                    fill_px,
                    mesh_maps,
                    channels,
                    paint_alpha,
                    mask_ref,
                    &comp_rects,
                    top.channels,
                    top.opacity,
                    hdr_mode,
                    ch_gate,
                    defer_normal,
                );
                if defer_normal && !nrm_changed {
                    actual_need_normal = false;
                    eval_channels &= !PACK_CH_NORMAL;
                }
                layer_passes = 1;
            } else {
                // Case B (Sparse 64×64 Cache-Line-Packed BelowLayerCache): O(1) layers for 3..N layer stacks!
                let recreate = match &self.below_cache {
                    Some(bc) => bc.width != w || bc.height != h,
                    None => true,
                };
                if recreate {
                    self.below_cache = Some(BelowLayerCache::new(w, h, edit_id, edit_idx));
                } else if let Some(bc) = &mut self.below_cache {
                    if bc.active_layer_id != edit_id || bc.active_layer_idx != edit_idx {
                        bc.active_layer_id = edit_id;
                        bc.active_layer_idx = edit_idx;
                        bc.invalidate();
                    }
                }
                let bc = self.below_cache.as_mut().unwrap();
                let mut missing_grid = DirtyTileGrid::new(w, h);
                let mut missing_ids: Vec<u32> = Vec::new();
                for &[dx0, dy0, dx1, dy1] in &comp_rects {
                    let tx0 = dx0 >> DIRTY_TILE_SHIFT;
                    let ty0 = dy0 >> DIRTY_TILE_SHIFT;
                    let tx1 = (dx1 - 1) >> DIRTY_TILE_SHIFT;
                    let ty1 = (dy1 - 1) >> DIRTY_TILE_SHIFT;
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            if !bc.valid_tiles.is_tile_dirty(tx, ty) {
                                missing_grid.mark_tile(tx, ty);
                                bc.valid_tiles.mark_tile(tx, ty);
                                missing_ids.push(ty * bc.cols + tx);
                            }
                        }
                    }
                }
                if !missing_ids.is_empty() {
                    // Snapshot & restore live self.composite across miss_rects so populating BelowLayerCache
                    // NEVER wipes surrounding pixels in (miss_rects \ comp_rects) or untouched channels
                    // outside ch_gate (e.g. BaseColor-only brush strokes or ±1px normal expansion).
                    let saved_composite = save_composite_tiles(&self.composite, bc.width, bc.height, bc.cols, &missing_ids);
                    let mut miss_rects: Vec<[u32; 4]> = Vec::new();
                    missing_grid.collect_merged_rects(&mut miss_rects);
                    init_pbr_rects(&mut self.composite, &miss_rects, mesh_maps, PACK_CH_ALL);
                    for layer in &mut self.layers[..edit_idx] {
                        for &rect in &miss_rects {
                            composite_layer_into(
                                layer,
                                &mut self.composite,
                                rect,
                                udim_cols,
                                udim_rows,
                                mesh_maps,
                                &mut anchors,
                                hdr_mode,
                                custom_specs,
                                PACK_CH_ALL,
                            );
                        }
                    }
                    snapshot_below_tiles(bc, &self.composite, &missing_ids);
                    restore_composite_tiles(&mut self.composite, bc.width, bc.height, bc.cols, &missing_ids, &saved_composite);
                }

                if top_fast {
                    let top = &mut self.layers[edit_idx];
                    top.cache_dirty = false;
                    let mask_ref = if top.mask.enabled { top.mask.bitmap.as_deref() } else { None };
                    let MaterialLayerKind::Paint { channels, paint_alpha } = &top.kind else { unreachable!() };
                    let nrm_changed = fused_sparse_below_and_blend_normal_paint(
                        &mut self.composite,
                        bc,
                        channels,
                        paint_alpha,
                        mask_ref,
                        &comp_rects,
                        top.channels,
                        top.opacity,
                        hdr_mode,
                        ch_gate,
                        defer_normal,
                    );
                    if defer_normal && !nrm_changed {
                        actual_need_normal = false;
                        eval_channels &= !PACK_CH_NORMAL;
                    }
                    layer_passes = 1;
                } else {
                    restore_sparse_below_rects(&mut self.composite, bc, &comp_rects, ch_gate);
                    for layer in &mut self.layers[edit_idx..] {
                        layer_passes += 1;
                        for &rect in &comp_rects {
                            composite_layer_into(
                                layer,
                                &mut self.composite,
                                rect,
                                udim_cols,
                                udim_rows,
                                mesh_maps,
                                &mut anchors,
                                hdr_mode,
                                custom_specs,
                                ch_gate,
                            );
                        }
                    }
                }
            }
        } else {
            init_pbr_rects(&mut self.composite, &comp_rects, mesh_maps, ch_gate);
            if !custom_specs.is_empty() {
                for &[dx0, dy0, dx1, dy1] in &comp_rects {
                    for (cname, spec) in custom_specs {
                        let ctex = self.composite.custom.entry(cname.clone()).or_insert_with(|| Tex2D::new(w, h, spec.default_value));
                        let dv = spec.default_value;
                        for y in dy0..dy1 {
                            let row = y as usize * wu;
                            for x in dx0..dx1 {
                                ctex.data[row + x as usize] = dv;
                            }
                        }
                    }
                }
            }
            for layer in &mut self.layers {
                layer_passes += 1;
                for &rect in &comp_rects {
                    composite_layer_into(
                        layer,
                        &mut self.composite,
                        rect,
                        udim_cols,
                        udim_rows,
                        mesh_maps,
                        &mut anchors,
                        hdr_mode,
                        custom_specs,
                        ch_gate,
                    );
                }
            }
        }
        self.last_eval_layer_passes = layer_passes;

        // If deferred height check detected actual height changes (non-textured bumpy brush),
        // expand ONLY exact per-tile dirty pixel bounds by ±1px and 1-hop touched seam partners.
        let pre_defer_tiles = if defer_normal && actual_need_normal { Some(eval_tiles.clone()) } else { None };
        if defer_normal && actual_need_normal {
            eval_tiles.expand_pixels_by(1);
            if !self.seam_pairs_by_tile.is_empty() {
                let wu_t = w as usize;
                let halo = self.seam_blend_px.min(8) + 1;
                let mut query_grid = eval_tiles.clone();
                query_grid.expand_pixels_by(halo);
                let mut query_ids: Vec<u32> = Vec::new();
                query_grid.collect_dirty_tile_indices(&mut query_ids);
                let mut partner_marks: Vec<[u32; 4]> = Vec::new();
                for tid in query_ids {
                    if let Some(bucket) = self.seam_pairs_by_tile.get(tid as usize) {
                        for &pi in bucket {
                            let pair = self.uv_seam_pairs[pi as usize];
                            let ia = pair.idx_a as usize;
                            let ib = pair.idx_b as usize;
                            let ax = (ia % wu_t) as u32;
                            let ay = (ia / wu_t) as u32;
                            let bx = (ib % wu_t) as u32;
                            let by = (ib / wu_t) as u32;
                            if !query_grid.contains_pixel(ax, ay) && !query_grid.contains_pixel(bx, by) {
                                continue;
                            }
                            partner_marks.push([
                                ax.saturating_sub(halo),
                                ay.saturating_sub(halo),
                                (ax + halo + 1).min(w),
                                (ay + halo + 1).min(h),
                            ]);
                            partner_marks.push([
                                bx.saturating_sub(halo),
                                by.saturating_sub(halo),
                                (bx + halo + 1).min(w),
                                (by + halo + 1).min(h),
                            ]);
                        }
                    }
                }
                for [mx0, my0, mx1, my1] in partner_marks {
                    eval_tiles.mark_rect(mx0, my0, mx1, my1);
                }
            }
            eval_tiles.collect_tight_merged_rects(&mut normal_comp_rects);
            for &r in &normal_comp_rects {
                union_comp[0] = union_comp[0].min(r[0]);
                union_comp[1] = union_comp[1].min(r[1]);
                union_comp[2] = union_comp[2].max(r[2]);
                union_comp[3] = union_comp[3].max(r[3]);
            }
            if let Some((_, edit_idx)) = edit_idx_opt {
                if let Some(fill_px) = uniform_base_fill_cache {
                    let top = &self.layers[edit_idx];
                    let mask_ref = if top.mask.enabled { top.mask.bitmap.as_deref() } else { None };
                    let MaterialLayerKind::Paint { channels, paint_alpha } = &top.kind else { unreachable!() };
                    fused_uniform_fill_and_blend_normal_paint(
                        &mut self.composite,
                        fill_px,
                        mesh_maps,
                        channels,
                        paint_alpha,
                        mask_ref,
                        &normal_comp_rects,
                        top.channels,
                        top.opacity,
                        hdr_mode,
                        PACK_CH_NORMAL,
                        false,
                    );
                } else if let Some(bc) = self.below_cache.as_mut() {
                    let mut missing_grid = DirtyTileGrid::new(w, h);
                    let mut missing_ids: Vec<u32> = Vec::new();
                    for &[dx0, dy0, dx1, dy1] in &normal_comp_rects {
                        let tx0 = dx0 >> DIRTY_TILE_SHIFT;
                        let ty0 = dy0 >> DIRTY_TILE_SHIFT;
                        let tx1 = (dx1 - 1) >> DIRTY_TILE_SHIFT;
                        let ty1 = (dy1 - 1) >> DIRTY_TILE_SHIFT;
                        for ty in ty0..=ty1 {
                            for tx in tx0..=tx1 {
                                if !bc.valid_tiles.is_tile_dirty(tx, ty) {
                                    missing_grid.mark_tile(tx, ty);
                                    bc.valid_tiles.mark_tile(tx, ty);
                                    missing_ids.push(ty * bc.cols + tx);
                                }
                            }
                        }
                    }
                    if !missing_ids.is_empty() {
                        let saved_composite = save_composite_tiles(&self.composite, bc.width, bc.height, bc.cols, &missing_ids);
                        let mut miss_rects: Vec<[u32; 4]> = Vec::new();
                        missing_grid.collect_merged_rects(&mut miss_rects);
                        init_pbr_rects(&mut self.composite, &miss_rects, mesh_maps, PACK_CH_ALL);
                        for layer in &mut self.layers[..edit_idx] {
                            for &rect in &miss_rects {
                                composite_layer_into(
                                    layer,
                                    &mut self.composite,
                                    rect,
                                    udim_cols,
                                    udim_rows,
                                    mesh_maps,
                                    &mut anchors,
                                    hdr_mode,
                                    custom_specs,
                                    PACK_CH_ALL,
                                );
                            }
                        }
                        snapshot_below_tiles(bc, &self.composite, &missing_ids);
                        restore_composite_tiles(&mut self.composite, bc.width, bc.height, bc.cols, &missing_ids, &saved_composite);
                    }
                    let top = &self.layers[edit_idx];
                    let mask_ref = if top.mask.enabled { top.mask.bitmap.as_deref() } else { None };
                    let MaterialLayerKind::Paint { channels, paint_alpha } = &top.kind else { unreachable!() };
                    fused_sparse_below_and_blend_normal_paint(
                        &mut self.composite,
                        bc,
                        channels,
                        paint_alpha,
                        mask_ref,
                        &normal_comp_rects,
                        top.channels,
                        top.opacity,
                        hdr_mode,
                        PACK_CH_NORMAL,
                        false,
                    );
                }
            }
        }
        let active_normal_rects: &[[u32; 4]] = if !normal_comp_rects.is_empty() {
            &normal_comp_rects
        } else {
            &comp_rects
        };

        // O(dirty_seams) 3D Cross-Seam Edge Blending across paired UV seam texels (strictly on dirty channels)!
        // Use pre-defer tiles when Pass 2 expanded normal-only pixels so non-recomposited height/color never double-blends.
        let seam_margin = self.seam_blend_px.min(8);
        let seam_ch_gate = if is_full { PACK_CH_ALL } else { eval_channels };
        if seam_margin > 0 && !self.uv_seam_pairs.is_empty() && self.uv_inside_mask.len() == (w as usize) * (h as usize) {
            let seam_tiles = pre_defer_tiles.as_ref().unwrap_or(&eval_tiles);
            self.apply_3d_seam_blend_tiles(seam_tiles, is_full, seam_margin, seam_ch_gate);
        }

        let has_gutter = self.uv_gutter_source.len() == (w as usize) * (h as usize);
        let tile_cols = self.last_eval_tiles.cols as usize;
        let tile_rows = self.last_eval_tiles.rows as usize;
        let has_gutter_index = has_gutter && self.gutter_by_tile.len() == tile_cols * tile_rows;
        let mut union_pad = [w, h, 0u32, 0u32];
        for &[dx0, dy0, dx1, dy1] in active_normal_rects {
            self.last_eval_tiles.mark_rect(dx0, dy0, dx1, dy1);
            union_pad[0] = union_pad[0].min(dx0);
            union_pad[1] = union_pad[1].min(dy0);
            union_pad[2] = union_pad[2].max(dx1);
            union_pad[3] = union_pad[3].max(dy1);
        }

        // Collect ONLY gutter `(dst, src)` pairs whose `src` was updated OR whose `dst` was overwritten in `eval_tiles`
        // (zero ±8px 64×64 neighbor-tile bloat, zero duplicates for parallel_for safety, zero grey multi-stroke leaks!).
        let mut gutter_pairs = std::mem::take(&mut self.eval_gutter_scratch);
        gutter_pairs.clear();
        if has_gutter && !is_full && has_gutter_index {
            let mut dirty_ids: Vec<u32> = Vec::new();
            eval_tiles.collect_dirty_tile_indices(&mut dirty_ids);
            for tid in dirty_ids {
                if let Some(bucket) = self.gutter_by_tile.get(tid as usize) {
                    for &(dst, src) in bucket {
                        let d = dst as usize;
                        let dx = (d % wu) as u32;
                        let dy = (d / wu) as u32;
                        let dt = ((dy >> DIRTY_TILE_SHIFT) as usize * tile_cols + (dx >> DIRTY_TILE_SHIFT) as usize) as u32;
                        if dt != tid && eval_tiles.is_tile_dirty(dx >> DIRTY_TILE_SHIFT, dy >> DIRTY_TILE_SHIFT) {
                            continue;
                        }
                        let s = src as usize;
                        let sx = (s % wu) as u32;
                        let sy = (s / wu) as u32;
                        if eval_tiles.contains_pixel(sx, sy) || eval_tiles.contains_pixel(dx, dy) {
                            gutter_pairs.push((dst, src));
                        }
                    }
                }
            }
            for &(dst, _) in &gutter_pairs {
                let d = dst as usize;
                let dx = (d % wu) as u32;
                let dy = (d / wu) as u32;
                self.last_eval_tiles.mark_pixel(dx, dy);
                union_pad[0] = union_pad[0].min(dx);
                union_pad[1] = union_pad[1].min(dy);
                union_pad[2] = union_pad[2].max(dx + 1);
                union_pad[3] = union_pad[3].max(dy + 1);
            }
        } else if has_gutter && is_full {
            union_pad = [0, 0, w, h];
        }

        if actual_need_normal {
            // Pre-pad Height into UV gutters BEFORE Scharr normal synthesis so UV borders never create fake normal cliffs.
            if has_gutter {
                let ht_pad_p = self.composite.height.data.as_mut_ptr() as usize;
                if is_full {
                    let gutter_ref = &self.uv_gutter_source;
                    let pre_pad_full = |r0: usize, r1: usize| unsafe {
                        let dht = ht_pad_p as *mut [f32; 4];
                        for y in r0..r1 {
                            let row = y * wu;
                            for x in 0..wu {
                                let i = row + x;
                                let src = *gutter_ref.get_unchecked(i);
                                if src != u32::MAX {
                                    *dht.add(i) = *dht.add(src as usize);
                                }
                            }
                        }
                    };
                    if (w as usize) * (h as usize) >= 4_096 {
                        parallel_for(h as usize, 8, pre_pad_full);
                    } else {
                        pre_pad_full(0, h as usize);
                    }
                } else if !gutter_pairs.is_empty() {
                    let gp_ref = gutter_pairs.as_slice();
                    let pre_pad_sparse = |p0: usize, p1: usize| unsafe {
                        let dht = ht_pad_p as *mut [f32; 4];
                        for &(dst, src) in &gp_ref[p0..p1] {
                            *dht.add(dst as usize) = *dht.add(src as usize);
                        }
                    };
                    if gp_ref.len() >= 8_192 {
                        parallel_for(gp_ref.len(), 2048, pre_pad_sparse);
                    } else {
                        pre_pad_sparse(0, gp_ref.len());
                    }
                }
            }
            // Scale Scharr gradient strength linearly with tile resolution so physical UV height slopes
            // render with identical bump depth at 256, 512, 1K, 2K, and 4K resolutions.
            let res_scale = (self.tile_width() as f32 / 256.0).max(1.0);
            let inside_opt = (has_gutter && self.uv_inside_mask.len() == (w as usize) * (h as usize))
                .then_some(self.uv_inside_mask.as_slice());
            eval_height_to_normal_and_blend_rnm_rects_masked(
                &self.composite.height,
                &mut self.composite.normal,
                active_normal_rects,
                self.height_normal_strength * res_scale,
                inside_opt,
            );
            if !self.uv_seam_pairs.is_empty() && self.uv_inside_mask.len() == (w as usize) * (h as usize) {
                self.apply_3d_normal_seam_blend_tiles(&eval_tiles, is_full);
            }
        }

        // Post-composite UV seam gutter padding strictly on modified gutter pairs & dirty channels (1 pass, 0 extra barriers)!
        if has_gutter {
            let bc_pad_p = self.composite.base_color.data.as_mut_ptr() as usize;
            let mt_pad_p = self.composite.metallic.data.as_mut_ptr() as usize;
            let rg_pad_p = self.composite.roughness.data.as_mut_ptr() as usize;
            let ao_pad_p = self.composite.ao.data.as_mut_ptr() as usize;
            let nr_pad_p = self.composite.normal.data.as_mut_ptr() as usize;
            let em_pad_p = self.composite.emissive.data.as_mut_ptr() as usize;
            if is_full {
                let gutter_ref = &self.uv_gutter_source;
                let post_pad_full = |r0: usize, r1: usize| unsafe {
                    let dbc = bc_pad_p as *mut [f32; 4];
                    let dmt = mt_pad_p as *mut [f32; 4];
                    let drg = rg_pad_p as *mut [f32; 4];
                    let dao = ao_pad_p as *mut [f32; 4];
                    let dnr = nr_pad_p as *mut [f32; 4];
                    let dem = em_pad_p as *mut [f32; 4];
                    for y in r0..r1 {
                        let row = y * wu;
                        for x in 0..wu {
                            let i = row + x;
                            let src = *gutter_ref.get_unchecked(i);
                            if src != u32::MAX {
                                let s = src as usize;
                                if need_base { *dbc.add(i) = *dbc.add(s); }
                                if need_aorm {
                                    *dmt.add(i) = *dmt.add(s);
                                    *drg.add(i) = *drg.add(s);
                                    *dao.add(i) = *dao.add(s);
                                }
                                if actual_need_normal { *dnr.add(i) = *dnr.add(s); }
                                if need_emissive { *dem.add(i) = *dem.add(s); }
                            }
                        }
                    }
                };
                if (w as usize) * (h as usize) >= 4_096 {
                    parallel_for(h as usize, 8, post_pad_full);
                } else {
                    post_pad_full(0, h as usize);
                }
            } else if !gutter_pairs.is_empty() {
                let gp_ref = gutter_pairs.as_slice();
                let post_pad_sparse = |p0: usize, p1: usize| unsafe {
                    let dbc = bc_pad_p as *mut [f32; 4];
                    let dmt = mt_pad_p as *mut [f32; 4];
                    let drg = rg_pad_p as *mut [f32; 4];
                    let dao = ao_pad_p as *mut [f32; 4];
                    let dnr = nr_pad_p as *mut [f32; 4];
                    let dem = em_pad_p as *mut [f32; 4];
                    for &(dst, src) in &gp_ref[p0..p1] {
                        let i = dst as usize;
                        let s = src as usize;
                        if need_base { *dbc.add(i) = *dbc.add(s); }
                        if need_aorm {
                            *dmt.add(i) = *dmt.add(s);
                            *drg.add(i) = *drg.add(s);
                            *dao.add(i) = *dao.add(s);
                        }
                        if actual_need_normal { *dnr.add(i) = *dnr.add(s); }
                        if need_emissive { *dem.add(i) = *dem.add(s); }
                    }
                };
                if gp_ref.len() >= 8_192 {
                    parallel_for(gp_ref.len(), 2048, post_pad_sparse);
                } else {
                    post_pad_sparse(0, gp_ref.len());
                }
            }
        }
        self.eval_gutter_scratch = gutter_pairs;

        self.last_eval_channels |= eval_channels;
        self.last_eval_rect = Some(match self.last_eval_rect {
            Some([ax0, ay0, ax1, ay1]) => [
                ax0.min(union_pad[0]),
                ay0.min(union_pad[1]),
                ax1.max(union_pad[2]),
                ay1.max(union_pad[3]),
            ],
            None => union_pad,
        });
        union_comp
    }

    /// O(dirty_seams) 3D Cross-Seam Edge Blending using `seam_pairs_by_tile` + reusable sort-and-reduce scratch (zero HashMap!).
    fn apply_3d_seam_blend_tiles(&mut self, eval_tiles: &DirtyTileGrid, is_full: bool, radius_px: u32, ch_gate: u32) {
        let do_bc = (ch_gate & PACK_CH_BASE) != 0;
        let do_aorm = (ch_gate & PACK_CH_AORM) != 0;
        let do_ht = (ch_gate & PACK_CH_NORMAL) != 0;
        let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0;
        if !do_bc && !do_aorm && !do_ht && !do_em {
            return;
        }
        let w = self.width as i32;
        let h = self.height as i32;
        let wu = self.width as usize;
        let tile_w = self.tile_width() as i32;
        let tile_h = self.tile_height() as i32;
        let rad = radius_px.clamp(1, 8) as i32;
        let inv_rad = 1.0 / (rad as f32 + 0.5);
        let inside = &self.uv_inside_mask;

        #[inline]
        fn blend4(dst: &mut [f32; 4], target: [f32; 4], w: f32) {
            for k in 0..3 {
                dst[k] += (target[k] - dst[k]) * w;
            }
        }

        let mut pair_indices: Vec<u32> = Vec::new();
        if is_full || self.seam_pairs_by_tile.is_empty() {
            pair_indices.extend(0..self.uv_seam_pairs.len() as u32);
        } else {
            let mut dirty_ids: Vec<u32> = Vec::new();
            eval_tiles.collect_dirty_tile_indices(&mut dirty_ids);
            for tid in dirty_ids {
                if let Some(bucket) = self.seam_pairs_by_tile.get(tid as usize) {
                    pair_indices.extend_from_slice(bucket);
                }
            }
            pair_indices.sort_unstable();
            pair_indices.dedup();
        }
        if pair_indices.is_empty() {
            return;
        }

        // Precompute step weights once outside the inner loop.
        let mut step_wts = [0.0f32; 9];
        step_wts[0] = 1.0;
        for step in 1..=(rad as usize) {
            step_wts[step] = smoothstep01(1.0 - step as f32 * inv_rad) * 0.25;
        }

        // Accumulate into reusable flat Vec + sort_unstable_by_key + linear reduce (zero HashMap / SipHash!).
        let mut accum = std::mem::take(&mut self.seam_accum_scratch);
        accum.clear();
        for &pi in &pair_indices {
            let pair = self.uv_seam_pairs[pi as usize];
            let ia = pair.idx_a as usize;
            let ib = pair.idx_b as usize;
            if inside[ia] == 0 || inside[ib] == 0 {
                continue;
            }
            let ax0 = (ia % wu) as i32;
            let ay0 = (ia / wu) as i32;
            let bx0 = (ib % wu) as i32;
            let by0 = (ib / wu) as i32;
            // Only blend seam pairs whose BOTH endpoints were freshly recomposited in `eval_tiles`
            // (prevents 2nd-hop untouched tiles from ever drifting across incremental strokes!).
            if !is_full
                && (!eval_tiles.contains_pixel(ax0 as u32, ay0 as u32)
                    || !eval_tiles.contains_pixel(bx0 as u32, by0 as u32))
            {
                continue;
            }
            let mid_bc = if do_bc {
                let a = self.composite.base_color.data[ia];
                let b = self.composite.base_color.data[ib];
                [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
            } else {
                [0.0; 3]
            };
            let (mid_mt, mid_rg) = if do_aorm {
                (
                    0.5 * (self.composite.metallic.data[ia][0] + self.composite.metallic.data[ib][0]),
                    0.5 * (self.composite.roughness.data[ia][0] + self.composite.roughness.data[ib][0]),
                )
            } else {
                (0.0, 0.0)
            };
            let mid_ht = if do_ht {
                0.5 * (self.composite.height.data[ia][0] + self.composite.height.data[ib][0])
            } else {
                0.0
            };
            let mid_em = if do_em {
                let a = self.composite.emissive.data[ia];
                let b = self.composite.emissive.data[ib];
                [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
            } else {
                [0.0; 3]
            };
            let endpoints = [
                (ax0, ay0, ax0 / tile_w, ay0 / tile_h, pair.in_a),
                (bx0, by0, bx0 / tile_w, by0 / tile_h, pair.in_b),
            ];
            for (ex0, ey0, tx0, ty0, inward) in endpoints {
                for step in 0..=rad {
                    let wt = step_wts[step as usize];
                    let fs = step as f32;
                    let px = (ex0 as f32 + inward[0] * fs).round() as i32;
                    let py = (ey0 as f32 + inward[1] * fs).round() as i32;
                    if px >= 0 && px < w && py >= 0 && py < h && (px / tile_w) == tx0 && (py / tile_h) == ty0 {
                        if !is_full && !eval_tiles.contains_pixel(px as u32, py as u32) {
                            continue;
                        }
                        let idx = py as usize * wu + px as usize;
                        if step == 0 || inside[idx] != 0 {
                            accum.push((idx as u32, mid_bc, mid_mt, mid_rg, mid_ht, mid_em, wt));
                        }
                    }
                }
            }
        }
        if accum.is_empty() {
            self.seam_accum_scratch = accum;
            return;
        }
        accum.sort_unstable_by_key(|e| e.0);
        let mut cursor = 0usize;
        let len = accum.len();
        while cursor < len {
            let idx_u32 = accum[cursor].0;
            let mut bc_s = [0.0f32; 3];
            let mut mt_s = 0.0f32;
            let mut rg_s = 0.0f32;
            let mut ht_s = 0.0f32;
            let mut em_s = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            let mut max_wt = 0.0f32;
            while cursor < len && accum[cursor].0 == idx_u32 {
                let (_, bc, mt, rg, ht, em, wt) = accum[cursor];
                bc_s[0] += bc[0] * wt;
                bc_s[1] += bc[1] * wt;
                bc_s[2] += bc[2] * wt;
                mt_s += mt * wt;
                rg_s += rg * wt;
                ht_s += ht * wt;
                em_s[0] += em[0] * wt;
                em_s[1] += em[1] * wt;
                em_s[2] += em[2] * wt;
                w_sum += wt;
                if wt > max_wt {
                    max_wt = wt;
                }
                cursor += 1;
            }
            if w_sum <= 1e-6 {
                continue;
            }
            let idx = idx_u32 as usize;
            let inv_w = 1.0 / w_sum;
            let blend_w = max_wt.clamp(0.0, 1.0);
            if do_bc {
                blend4(&mut self.composite.base_color.data[idx], [bc_s[0] * inv_w, bc_s[1] * inv_w, bc_s[2] * inv_w, 1.0], blend_w);
            }
            if do_aorm {
                let mt_avg = mt_s * inv_w;
                let rg_avg = rg_s * inv_w;
                blend4(&mut self.composite.metallic.data[idx], [mt_avg; 4], blend_w);
                blend4(&mut self.composite.roughness.data[idx], [rg_avg; 4], blend_w);
            }
            if do_ht {
                let ht_avg = ht_s * inv_w;
                blend4(&mut self.composite.height.data[idx], [ht_avg; 4], blend_w);
            }
            if do_em {
                blend4(&mut self.composite.emissive.data[idx], [em_s[0] * inv_w, em_s[1] * inv_w, em_s[2] * inv_w, 1.0], blend_w);
            }
            let px = (idx % wu) as u32;
            let py = (idx / wu) as u32;
            self.last_eval_tiles.mark_pixel(px, py);
        }
        self.seam_accum_scratch = accum;
    }

    /// O(dirty_seams) Re-oriented tangent-space normal stitching across 3D UV seams.
    fn apply_3d_normal_seam_blend_tiles(&mut self, eval_tiles: &DirtyTileGrid, is_full: bool) {
        let wu = self.width as usize;
        let inside = &self.uv_inside_mask;
        let mut pair_indices: Vec<u32> = Vec::new();
        if is_full || self.seam_pairs_by_tile.is_empty() {
            pair_indices.extend(0..self.uv_seam_pairs.len() as u32);
        } else {
            let mut dirty_ids: Vec<u32> = Vec::new();
            eval_tiles.collect_dirty_tile_indices(&mut dirty_ids);
            for tid in dirty_ids {
                if let Some(bucket) = self.seam_pairs_by_tile.get(tid as usize) {
                    pair_indices.extend_from_slice(bucket);
                }
            }
            pair_indices.sort_unstable();
            pair_indices.dedup();
        }
        for pi in pair_indices {
            let pair = self.uv_seam_pairs[pi as usize];
            let ia = pair.idx_a as usize;
            let ib = pair.idx_b as usize;
            if inside[ia] == 0 || inside[ib] == 0 {
                continue;
            }
            let ax = (ia % wu) as u32;
            let ay = (ia / wu) as u32;
            let bx = (ib % wu) as u32;
            let by = (ib / wu) as u32;
            let a_dirty = is_full || eval_tiles.contains_pixel(ax, ay);
            let b_dirty = is_full || eval_tiles.contains_pixel(bx, by);
            if !a_dirty && !b_dirty {
                continue;
            }
            let y_sign = if self.normal_flip_green { -1.0f32 } else { 1.0f32 };
            let na = self.composite.normal.data[ia];
            let nb = self.composite.normal.data[ib];
            let (ax_n, ay_n) = (na[0] * 2.0 - 1.0, (na[1] * 2.0 - 1.0) * y_sign);
            let (bx_n, by_n) = (nb[0] * 2.0 - 1.0, (nb[1] * 2.0 - 1.0) * y_sign);
            let ta = ax_n * pair.dir_a[0] + ay_n * pair.dir_a[1];
            let ba = ax_n * pair.in_a[0] + ay_n * pair.in_a[1];
            let tb = bx_n * pair.dir_b[0] + by_n * pair.dir_b[1];
            let bb = -(bx_n * pair.in_b[0] + by_n * pair.in_b[1]);
            // When only one endpoint was freshly recomposited (2nd-hop partner tile), mirror the untouched
            // already-stitched neighbor normal instead of re-averaging it so incremental eval is 100% idempotent!
            let (t_mid, b_mid) = match (a_dirty, b_dirty) {
                (true, true) => (0.5 * (ta + tb), 0.5 * (ba + bb)),
                (true, false) => (tb, bb),
                (false, true) => (ta, ba),
                (false, false) => continue,
            };
            if a_dirty {
                let nax = (t_mid * pair.dir_a[0] + b_mid * pair.in_a[0]).clamp(-0.98, 0.98);
                let nay = (t_mid * pair.dir_a[1] + b_mid * pair.in_a[1]).clamp(-0.98, 0.98);
                let naz = (1.0 - nax * nax - nay * nay).max(0.01).sqrt();
                self.composite.normal.data[ia] = [nax * 0.5 + 0.5, (nay * y_sign) * 0.5 + 0.5, naz * 0.5 + 0.5, 1.0];
                self.last_eval_tiles.mark_pixel(ax, ay);
            }
            if b_dirty {
                let nbx = (t_mid * pair.dir_b[0] - b_mid * pair.in_b[0]).clamp(-0.98, 0.98);
                let nby = (t_mid * pair.dir_b[1] - b_mid * pair.in_b[1]).clamp(-0.98, 0.98);
                let nbz = (1.0 - nbx * nbx - nby * nby).max(0.01).sqrt();
                self.composite.normal.data[ib] = [nbx * 0.5 + 0.5, (nby * y_sign) * 0.5 + 0.5, nbz * 0.5 + 0.5, 1.0];
                self.last_eval_tiles.mark_pixel(bx, by);
            }
        }
    }

    /// **Crack-Free Seamless Geometric Height Displacement**: displaces mesh vertices along their smooth normals
    /// using the composited Height map (supporting multi-tile UDIMs!). Averages Height samples AND normals across
    /// all incident UV corners AND any coincident 3D seam-split vertices so UV seams NEVER crack, step, or pinch!
    pub fn displace_mesh_from_height(&self, mesh: &mut Mesh, strength: f32, midlevel: f32) -> u32 {
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        if vc == 0 || tc == 0 || !strength.is_finite() || strength.abs() < 1e-6 {
            return 0;
        }
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
        let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
        let cols = self.udim_cols.max(1);
        let rows = self.udim_rows.max(1);
        let tile_w = self.tile_width() as f32;
        let tile_h = self.tile_height() as f32;
        let w = self.width as f32;
        let h = self.height as f32;

        // Bilinear height sample strictly inside each UDIM tile!
        let sample_height = |uv: [f32; 2]| -> f32 {
            if cols == 1 && rows == 1 {
                return self.composite.height.sample_wrap(uv[0], uv[1])[0];
            }
            let tu = (uv[0].floor() as i32).clamp(0, cols as i32 - 1) as f32;
            let tv = (uv[1].floor() as i32).clamp(0, rows as i32 - 1) as f32;
            let lu = (uv[0] - tu).clamp(0.0005, 0.9995);
            let lv = (uv[1] - tv).clamp(0.0005, 0.9995);
            let au = (tu + lu) * tile_w / w;
            let av = (tv + lv) * tile_h / h;
            self.composite.height.sample_clamp(au, av)[0]
        };

        // Accumulate height & normal per quantized 3D world position so even split UV-seam vertices
        // receive the EXACT SAME displacement vector (mathematically guaranteed 0 cracks!).
        #[inline]
        fn quant_pos(x: f32, y: f32, z: f32) -> (i64, i64, i64) {
            (
                (x as f64 * 10_000.0).round() as i64,
                (y as f64 * 10_000.0).round() as i64,
                (z as f64 * 10_000.0).round() as i64,
            )
        }
        let mut pos_acc: HashMap<(i64, i64, i64), (f64, u32, [f64; 3])> = HashMap::with_capacity(vc);
        for t in 0..tc {
            let tb = t * 3;
            for k in 0..3 {
                let v = mesh.geom.tri_indices[tb + k] as usize;
                let uv = if let Some(cu) = corner_uvs {
                    cu[tb + k]
                } else if let Some(vu) = vert_uvs {
                    if v >= vu.len() { continue; }
                    vu[v]
                } else {
                    continue;
                };
                let hv = sample_height(uv) as f64;
                let key = quant_pos(mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
                let entry = pos_acc.entry(key).or_insert((0.0, 0, [0.0; 3]));
                entry.0 += hv;
                entry.1 += 1;
                entry.2[0] += mesh.geom.nx[v] as f64;
                entry.2[1] += mesh.geom.ny[v] as f64;
                entry.2[2] += mesh.geom.nz[v] as f64;
            }
        }
        let mut moved = 0u32;
        for v in 0..vc {
            let key = quant_pos(mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
            let Some(&(h_sum, cnt, n_sum)) = pos_acc.get(&key) else { continue; };
            if cnt == 0 { continue; }
            let avg_h = (h_sum / cnt as f64) as f32;
            let disp = (avg_h - midlevel) * strength;
            let nlen = (n_sum[0] * n_sum[0] + n_sum[1] * n_sum[1] + n_sum[2] * n_sum[2]).sqrt();
            if nlen > 1e-8 && disp.abs() > 1e-7 {
                let nx = (n_sum[0] / nlen) as f32;
                let ny = (n_sum[1] / nlen) as f32;
                let nz = (n_sum[2] / nlen) as f32;
                mesh.geom.px[v] += nx * disp;
                mesh.geom.py[v] += ny * disp;
                mesh.geom.pz[v] += nz * disp;
                moved += 1;
            }
        }
        if moved > 0 {
            mesh.geom.recompute_normals_full();
            mesh.geom.recompute_aabb();
            mesh.dirty.mark_all_dirty(vc as u32);
            mesh.ray_bvh.invalidate();
        }
        moved
    }

    /// Multi-Tile UDIM **2D Texture Canvas Dab** (supports painting Paint layers, Eraser, OR Layer Masks
    /// directly inside the 2D Texture Map pane with `u in [0..udim_cols]`, `v in [0..udim_rows]`).
    #[allow(clippy::too_many_arguments)]
    pub fn paint_2d_udim_dab(
        &mut self,
        layer_id: u32,
        u: f32,
        v: f32,
        brush: MultiChannelBrush,
        radius_uv: f32,
        eraser: bool,
        paint_mask: bool,
        mask_value: f32,
    ) -> u32 {
        if !u.is_finite() || !v.is_finite() || !radius_uv.is_finite() || radius_uv <= 0.0 {
            return 0;
        }
        let w = self.width;
        let h = self.height;
        let tw = self.tile_width() as f32;
        let th = self.tile_height() as f32;
        let cx = (u.clamp(0.0, self.udim_cols as f32) * tw).clamp(0.0, w as f32);
        let cy = (v.clamp(0.0, self.udim_rows as f32) * th).clamp(0.0, h as f32);
        let rx = (radius_uv * tw).max(1.0);
        let ry = (radius_uv * th).max(1.0);
        let x0 = ((cx - rx).floor() as i32).clamp(0, w as i32 - 1) as u32;
        let y0 = ((cy - ry).floor() as i32).clamp(0, h as i32 - 1) as u32;
        let x1 = ((cx + rx).ceil() as i32).clamp(0, w as i32) as u32;
        let y1 = ((cy + ry).ceil() as i32).clamp(0, h as i32) as u32;
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }
        let hardness = self.brush_falloff_hardness.clamp(0.0, 1.0);
        let alpha_stamp = self.brush_alpha.clone();
        let (ang_s, ang_c) = self.brush_angle_rad.sin_cos();
        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
        } else {
            None
        };
        let pre_mask_disabled = self.layers.iter().find(|l| l.id == layer_id).is_some_and(|l| !l.mask.enabled);
        let auto_mask_snap = if paint_mask && pre_mask_disabled && stroke_undo.as_ref().is_some_and(|u| u.structural_snapshot.is_none()) {
            Some((clone_layers_for_undo(&self.layers), self.next_id))
        } else {
            None
        };
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            if stroke_undo.is_some() { self.stroke_undo = stroke_undo; }
            return 0;
        };
        let inv_rx = 1.0 / rx;
        let inv_ry = 1.0 / ry;
        let strength = brush.strength.clamp(0.0, 1.0);
        let mut painted = 0u32;
        if paint_mask {
            if let Some(su) = &mut stroke_undo {
                su.is_mask = true;
                if let Some(snap) = auto_mask_snap {
                    su.structural_snapshot = Some(snap);
                }
            }
            let init_v = if mask_value < 0.5 { 1.0 } else { 0.0 };
            layer.mask.enabled = true;
            let bmp = std::sync::Arc::make_mut(
                layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(Tex2D::new_gray(w, h, init_v))),
            );
            let target = mask_value.clamp(0.0, 1.0);
            for py in y0..y1 {
                let dy = (py as f32 + 0.5 - cy) * inv_ry;
                for px in x0..x1 {
                    let dx = (px as f32 + 0.5 - cx) * inv_rx;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d > 1.0 { continue; }
                    let mut a = (eval_falloff_with_hardness(brush.falloff, d, hardness) * strength).clamp(0.0, 1.0);
                    if let Some(stamp) = &alpha_stamp {
                        let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                        let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                        a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                    }
                    if a <= 1e-6 { continue; }
                    let idx = (py * w + px) as usize;
                    if let Some(su) = &mut stroke_undo {
                        let wd = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if wd < su.touched.len() && (su.touched[wd] & bit) == 0 {
                            su.touched[wd] |= bit;
                            su.mask_entries.push((idx, bmp.data[idx]));
                        }
                    }
                    let next = (bmp.data[idx][0] + (target - bmp.data[idx][0]) * a).clamp(0.0, 1.0);
                    bmp.data[idx] = [next, next, next, 1.0];
                    painted += 1;
                }
            }
            layer.cache_dirty = true;
        } else if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
            let channels = std::sync::Arc::make_mut(channels);
            let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
            if !eraser && brush.channels.contains(PbrChannelMask::EMISSIVE) {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            }
            for py in y0..y1 {
                let dy = (py as f32 + 0.5 - cy) * inv_ry;
                for px in x0..x1 {
                    let dx = (px as f32 + 0.5 - cx) * inv_rx;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d > 1.0 { continue; }
                    let mut a = (eval_falloff_with_hardness(brush.falloff, d, hardness) * strength).clamp(0.0, 1.0);
                    if let Some(stamp) = &alpha_stamp {
                        let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                        let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                        a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                    }
                    if a <= 1e-6 { continue; }
                    let idx = (py * w + px) as usize;
                    if let Some(su) = &mut stroke_undo {
                        let wd = idx >> 6;
                        let bit = 1u64 << (idx & 63);
                        if wd < su.touched.len() && (su.touched[wd] & bit) == 0 {
                            su.touched[wd] |= bit;
                            su.entries.push((
                                idx,
                                (
                                    paint_alpha.data[idx],
                                    channels.base_color.data[idx],
                                    channels.metallic.data[idx],
                                    channels.roughness.data[idx],
                                    channels.height.data[idx],
                                    read_emissive_or_default(&channels.emissive, idx),
                                ),
                            ));
                        }
                    }
                    if eraser {
                        let keep = (1.0 - a).clamp(0.0, 1.0);
                        let pa = &mut paint_alpha.data[idx];
                        for k in 0..4 { pa[k] = (pa[k] * keep).clamp(0.0, 1.0); }
                        channels.metallic.data[idx][3] = (channels.metallic.data[idx][3] * keep).clamp(0.0, 1.0);
                        if !channels.emissive.data.is_empty() {
                            channels.emissive.data[idx][3] = (channels.emissive.data[idx][3] * keep).clamp(0.0, 1.0);
                        }
                    } else {
                        if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][0], a);
                            paint_alpha.data[idx][0] = na;
                            let c = &mut channels.base_color.data[idx];
                            for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                        }
                        if brush.channels.contains(PbrChannelMask::OPACITY) {
                            let (na, bw) = accum_channel_alpha(channels.metallic.data[idx][3], a);
                            channels.metallic.data[idx][3] = na;
                            channels.base_color.data[idx][3] += (brush.base_color[3].clamp(0.0, 1.0) - channels.base_color.data[idx][3]) * bw;
                        }
                        if brush.channels.contains(PbrChannelMask::METALLIC) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][1], a);
                            paint_alpha.data[idx][1] = na;
                            let m = &mut channels.metallic.data[idx];
                            let v = m[0] + (brush.metallic - m[0]) * bw;
                            m[0] = v;
                            m[1] = v;
                            m[2] = v;
                        }
                        if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][2], a);
                            paint_alpha.data[idx][2] = na;
                            let v = channels.roughness.data[idx][0] + (brush.roughness - channels.roughness.data[idx][0]) * bw;
                            channels.roughness.data[idx] = [v, v, v, 1.0];
                        }
                        if brush.channels.contains(PbrChannelMask::HEIGHT) {
                            let (na, bw) = accum_channel_alpha(paint_alpha.data[idx][3], a);
                            paint_alpha.data[idx][3] = na;
                            let v = channels.height.data[idx][0] + (brush.height - channels.height.data[idx][0]) * bw;
                            channels.height.data[idx] = [v, v, v, 1.0];
                        }
                        if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                            let em = &mut channels.emissive.data[idx];
                            let (na, bw) = accum_channel_alpha(em[3], a);
                            for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                            em[3] = na;
                        }
                    }
                    painted += 1;
                }
            }
            layer.cache_dirty = true;
        }
        if painted > 0 {
            if let Some(su) = &mut stroke_undo {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                    None => [x0, y0, x1, y1],
                });
            }
            self.note_layer_edit(layer_id);
            let ch_mask = if paint_mask { PACK_CH_ALL } else { pack_channels_for_pbr_mask(brush.channels, eraser) };
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                None => [x0, y0, x1, y1],
            });
            self.dirty_tiles.mark_rect(x0, y0, x1, y1);
            self.dirty_channels |= ch_mask;
        }
        if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
        }
        painted
    }

    /// **Substance Painter Non-Destructive Stroke Re-Projection**: resizes the stack to `(new_tile_w, new_tile_h)`
    /// across `(new_cols × new_rows)` UDIM tiles, re-syncs UV gutters & 3D seam pairs, re-bakes mesh maps if any
    /// existed, and replays EVERY recorded 3D brush stroke onto the new UVs / UDIMs / resolution with ZERO loss!
    pub fn reproject_strokes(
        &mut self,
        mesh: &mut Mesh,
        new_tile_w: u32,
        new_tile_h: u32,
        new_cols: u32,
        new_rows: u32,
    ) -> u32 {
        let (prev_w, prev_h, prev_cols, prev_rows) = (self.width, self.height, self.udim_cols, self.udim_rows);
        let cols = new_cols.clamp(1, 10);
        let rows = new_rows.clamp(1, 4);
        let nw = new_tile_w.max(16) * cols;
        let nh = new_tile_h.max(16) * rows;
        self.udim_cols = cols;
        self.udim_rows = rows;
        self.width = nw;
        self.height = nh;
        self.dirty_tiles = DirtyTileGrid::new(nw, nh);
        self.dirty_tiles.mark_all();
        self.last_eval_tiles = DirtyTileGrid::new(nw, nh);
        self.last_eval_tiles.mark_all();
        self.dirty_channels = PACK_CH_ALL;
        self.last_eval_channels = PACK_CH_ALL;
        self.below_cache = None;
        self.last_edited_layer_id = None;
        self.seam_pairs_by_tile.clear();
        self.tile_has_gutter.clear();
        self.gutter_by_tile.clear();
        self.dirty_height_varied = false;
        self.composite = PbrTextureSet::new(nw, nh);
        for (cname, spec) in &self.custom_channels {
            self.composite.custom.insert(cname.clone(), Tex2D::new(nw, nh, spec.default_value));
        }

        fn resample_tex(src: &Tex2D, nw: u32, nh: u32) -> Tex2D {
            if src.width == nw && src.height == nh {
                return src.clone();
            }
            let mut dst = Tex2D::new(nw, nh, [0.0, 0.0, 0.0, 1.0]);
            for y in 0..nh {
                let v = (y as f32 + 0.5) / nh as f32;
                for x in 0..nw {
                    let u = (x as f32 + 0.5) / nw as f32;
                    dst.data[(y * nw + x) as usize] = src.sample_clamp(u, v);
                }
            }
            dst
        }

        fn resize_layers(layers: &mut [MaterialLayer], custom: &BTreeMap<String, CustomChannelSpec>, nw: u32, nh: u32) {
            for l in layers.iter_mut() {
                if let Some(ref bmp) = l.mask.bitmap {
                    l.mask.bitmap = Some(std::sync::Arc::new(resample_tex(bmp, nw, nh)));
                }
                match &mut l.kind {
                    MaterialLayerKind::Paint { channels, paint_alpha } => {
                        let mut pbr = PbrTextureSet::new_for_paint(nw, nh);
                        for (cname, spec) in custom {
                            let dv = spec.default_value;
                            pbr.custom.insert(cname.clone(), Tex2D::new(nw, nh, [dv[0], dv[1], dv[2], 0.0]));
                        }
                        *channels = std::sync::Arc::new(pbr);
                        *paint_alpha = std::sync::Arc::new(Tex2D::new(nw, nh, [0.0, 0.0, 0.0, 0.0]));
                    }
                    MaterialLayerKind::Group { children, .. } => resize_layers(children, custom, nw, nh),
                    _ => {}
                }
                l.cached_mask = None;
                l.cached_pbr = None;
                l.cache_dirty = true;
            }
        }
        resize_layers(&mut self.layers, &self.custom_channels, nw, nh);
        self.uv_gutter_key = (0, 0, 0);
        self.sync_uv_gutter(mesh);
        if !self.mesh_maps.is_empty() {
            let maps = bake_mesh_maps_udim(mesh, nw, nh, cols, rows, 8, 4);
            self.set_mesh_maps(maps);
        }

        let strokes = self.recorded_strokes.clone();
        let saved_align = self.brush_alignment;
        let saved_alpha = self.brush_alpha.clone();
        let saved_angle = self.brush_angle_rad;
        let saved_hardness = self.brush_falloff_hardness;
        let saved_fg = self.active_face_group;
        self.replaying_strokes = true;
        let mut replayed_dabs = 0u32;
        for st in &strokes {
            self.brush_alignment = st.alignment;
            self.brush_alpha = st.brush_alpha.clone();
            self.brush_angle_rad = st.brush_angle_rad;
            self.brush_falloff_hardness = st.hardness;
            self.active_face_group = st.face_group;
            self.stroke_anchors.clear();
            if !st.dabs.is_empty() {
                self.paint_3d_material_ribbon(
                    mesh,
                    st.layer_id,
                    &st.dabs,
                    st.brush,
                    st.maps.as_deref(),
                    st.tiling,
                    st.sym_origin,
                    st.radial_count,
                    st.radial_axis,
                    st.eraser,
                );
                replayed_dabs += st.dabs.len() as u32;
            }
            self.stroke_anchors.clear();
        }
        self.replaying_strokes = false;
        self.brush_alignment = saved_align;
        self.brush_alpha = saved_alpha;
        self.brush_angle_rad = saved_angle;
        self.brush_falloff_hardness = saved_hardness;
        self.active_face_group = saved_fg;
        let dims_changed = nw != prev_w || nh != prev_h || cols != prev_cols || rows != prev_rows;
        let has_dim_snapshot = self.undo_stack.last().is_some_and(|p| p.snapshot_dims.is_some());
        if dims_changed && !has_dim_snapshot {
            self.undo_stack.clear();
        }
        self.redo_stack.clear();
        self.evaluate_full();
        replayed_dabs
    }
}

const SRGB_LUT_MAX: usize = 4096;

fn linear_to_srgb_lut() -> &'static [u8; SRGB_LUT_MAX + 1] {
    static LUT: std::sync::OnceLock<[u8; SRGB_LUT_MAX + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; SRGB_LUT_MAX + 1];
        for (i, slot) in table.iter_mut().enumerate() {
            let x = i as f32 / SRGB_LUT_MAX as f32;
            let s = if x <= 0.003_130_8 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        table
    })
}

#[inline]
fn linear_to_srgb_lut_u8(lut: &[u8; SRGB_LUT_MAX + 1], v: f32) -> u32 {
    let idx = (v.clamp(0.0, 1.0) * SRGB_LUT_MAX as f32 + 0.5) as usize;
    lut[idx.min(SRGB_LUT_MAX)] as u32
}

#[inline]
fn linear_to_u8(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u32
}

/// Samples a `Tex2D` seamlessly via 3D **Triplanar**, **Planar**, **Cylindrical**, or **Spherical** projection
/// using baked `Position` & `WorldNormal` maps — eliminating UV seams across the entire mesh!
/// Empty UV background texels (`Position.a < 0.5`) receive `neutral_fallback` so normal maps stay flat `[0.5, 0.5, 1.0]`.
fn project_tex2d(
    src: &Tex2D,
    mode: ProjectionMode,
    tiling: f32,
    hardness: f32,
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    neutral_fallback: [f32; 4],
) -> Tex2D {
    if mode == ProjectionMode::Uv {
        return src.clone();
    }
    let Some(pos_map) = mesh_maps.get(&MeshMapKind::Position) else { return src.clone(); };
    let nrm_map = mesh_maps.get(&MeshMapKind::WorldNormal);
    let w = src.width;
    let h = src.height;
    let mut out = Tex2D::new(w, h, neutral_fallback);
    let dst_p = out.data.as_mut_ptr() as usize;
    let sc = tiling.max(0.05);
    let hard = hardness.clamp(1.0, 16.0);
    parallel_for(out.data.len(), 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let p = pos_map.data[i];
            if p[3] < 0.5 {
                *dst.add(i) = neutral_fallback;
                continue;
            }
            let col = match mode {
                ProjectionMode::Uv => src.data[i],
                ProjectionMode::Planar => src.sample_wrap(p[0] * sc, p[1] * sc),
                ProjectionMode::Cylindrical => {
                    let u = ((p[2] - 0.5).atan2(p[0] - 0.5) / std::f32::consts::TAU + 0.5) * sc;
                    src.sample_wrap(u, p[1] * sc)
                }
                ProjectionMode::Spherical => {
                    let dx = p[0] - 0.5;
                    let dy = p[1] - 0.5;
                    let dz = p[2] - 0.5;
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    let u = (dz.atan2(dx) / std::f32::consts::TAU + 0.5) * sc;
                    let v = ((dy / r).clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5) * sc;
                    src.sample_wrap(u, v)
                }
                ProjectionMode::Triplanar => {
                    let nw = nrm_map
                        .map(|nm| [nm.data[i][0] * 2.0 - 1.0, nm.data[i][1] * 2.0 - 1.0, nm.data[i][2] * 2.0 - 1.0])
                        .unwrap_or([0.0, 1.0, 0.0]);
                    let wx = nw[0].abs().powf(hard);
                    let wy = nw[1].abs().powf(hard);
                    let wz = nw[2].abs().powf(hard);
                    let inv = 1.0 / (wx + wy + wz).max(1e-6);
                    let cx = src.sample_wrap(p[2] * sc, p[1] * sc);
                    let cy = src.sample_wrap(p[0] * sc, p[2] * sc);
                    let cz = src.sample_wrap(p[0] * sc, p[1] * sc);
                    [
                        (cx[0] * wx + cy[0] * wy + cz[0] * wz) * inv,
                        (cx[1] * wx + cy[1] * wy + cz[1] * wz) * inv,
                        (cx[2] * wx + cy[2] * wy + cz[2] * wz) * inv,
                        (cx[3] * wx + cy[3] * wy + cz[3] * wz) * inv,
                    ]
                }
            };
            *dst.add(i) = col;
        }
    });
    out
}

fn init_pbr_rects(
    dst: &mut PbrTextureSet,
    rects: &[[u32; 4]],
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    ch_gate: u32,
) {
    let wu = dst.base_color.width as usize;
    let need_base = (ch_gate & PACK_CH_BASE) != 0;
    let need_aorm = (ch_gate & PACK_CH_AORM) != 0;
    let need_normal = (ch_gate & PACK_CH_NORMAL) != 0;
    let need_emissive = (ch_gate & PACK_CH_EMISSIVE) != 0;
    let bc_p = dst.base_color.data.as_mut_ptr() as usize;
    let mt_p = dst.metallic.data.as_mut_ptr() as usize;
    let rg_p = dst.roughness.data.as_mut_ptr() as usize;
    let ht_p = dst.height.data.as_mut_ptr() as usize;
    let nr_p = dst.normal.data.as_mut_ptr() as usize;
    let ao_p = dst.ao.data.as_mut_ptr() as usize;
    let em_p = dst.emissive.data.as_mut_ptr() as usize;
    let baked_ao = mesh_maps.get(&MeshMapKind::AmbientOcclusion);
    let baked_tn = mesh_maps.get(&MeshMapKind::TangentNormal);

    for &[dx0, dy0, dx1, dy1] in rects {
        let rows = (dy1 - dy0) as usize;
        let dirty_px = rows * (dx1 - dx0) as usize;
        let init_rows = |r0: usize, r1: usize| unsafe {
            let dbc = bc_p as *mut [f32; 4];
            let dmt = mt_p as *mut [f32; 4];
            let drg = rg_p as *mut [f32; 4];
            let dht = ht_p as *mut [f32; 4];
            let dnr = nr_p as *mut [f32; 4];
            let dao = ao_p as *mut [f32; 4];
            let dem = em_p as *mut [f32; 4];
            for ry in r0..r1 {
                let row = (dy0 as usize + ry) * wu;
                for x in (dx0 as usize)..(dx1 as usize) {
                    let i = row + x;
                    if need_base {
                        *dbc.add(i) = [0.5, 0.5, 0.5, 1.0];
                    }
                    if need_aorm {
                        *dmt.add(i) = [0.0, 0.0, 0.0, 1.0];
                        *drg.add(i) = [0.5, 0.5, 0.5, 1.0];
                        *dao.add(i) = baked_ao.map(|t| t.data[i]).unwrap_or([1.0, 1.0, 1.0, 1.0]);
                    }
                    if need_normal {
                        *dht.add(i) = [0.5, 0.5, 0.5, 1.0];
                        *dnr.add(i) = baked_tn.map(|t| t.data[i]).unwrap_or([0.5, 0.5, 1.0, 1.0]);
                    }
                    if need_emissive {
                        *dem.add(i) = [0.0, 0.0, 0.0, 1.0];
                    }
                }
            }
        };
        if dirty_px >= 4_096 {
            parallel_for(rows, 8, init_rows);
        } else {
            init_rows(0, rows);
        }
    }
}

fn save_composite_tiles(
    src: &PbrTextureSet,
    w: u32,
    h: u32,
    cols: u32,
    tile_ids: &[u32],
) -> Vec<Box<[BelowTilePx; 4096]>> {
    let wu = w as usize;
    let mut saved = Vec::with_capacity(tile_ids.len());
    for &tid in tile_ids {
        let tx0 = (tid % cols) << DIRTY_TILE_SHIFT;
        let ty0 = (tid / cols) << DIRTY_TILE_SHIFT;
        let tx1 = (tx0 + 64).min(w);
        let ty1 = (ty0 + 64).min(h);
        let mut buf = Box::new([BelowTilePx::default(); 4096]);
        for y in ty0..ty1 {
            let src_row = y as usize * wu;
            let tile_row = ((y - ty0) as usize) << 6;
            for x in tx0..tx1 {
                let si = src_row + x as usize;
                let ti = tile_row + (x - tx0) as usize;
                let b = src.base_color.data[si];
                let n = src.normal.data[si];
                let e = src.emissive.data[si];
                buf[ti] = BelowTilePx {
                    bc: b,
                    mt: src.metallic.data[si][0],
                    rg: src.roughness.data[si][0],
                    ht: src.height.data[si][0],
                    ao: src.ao.data[si][0],
                    nr: [n[0], n[1], n[2]],
                    em: [e[0], e[1], e[2]],
                };
            }
        }
        saved.push(buf);
    }
    saved
}

fn restore_composite_tiles(
    dst: &mut PbrTextureSet,
    w: u32,
    h: u32,
    cols: u32,
    tile_ids: &[u32],
    saved: &[Box<[BelowTilePx; 4096]>],
) {
    let wu = w as usize;
    for (&tid, buf) in tile_ids.iter().zip(saved.iter()) {
        let tx0 = (tid % cols) << DIRTY_TILE_SHIFT;
        let ty0 = (tid / cols) << DIRTY_TILE_SHIFT;
        let tx1 = (tx0 + 64).min(w);
        let ty1 = (ty0 + 64).min(h);
        for y in ty0..ty1 {
            let dst_row = y as usize * wu;
            let tile_row = ((y - ty0) as usize) << 6;
            for x in tx0..tx1 {
                let di = dst_row + x as usize;
                let p = buf[tile_row + (x - tx0) as usize];
                dst.base_color.data[di] = p.bc;
                dst.metallic.data[di] = [p.mt, p.mt, p.mt, 1.0];
                dst.roughness.data[di] = [p.rg, p.rg, p.rg, 1.0];
                dst.height.data[di] = [p.ht, p.ht, p.ht, 1.0];
                dst.ao.data[di] = [p.ao, p.ao, p.ao, 1.0];
                dst.normal.data[di] = [p.nr[0], p.nr[1], p.nr[2], 1.0];
                dst.emissive.data[di] = [p.em[0], p.em[1], p.em[2], 1.0];
            }
        }
    }
}

fn snapshot_below_tiles(bc: &mut BelowLayerCache, src: &PbrTextureSet, tile_ids: &[u32]) {
    let w = bc.width;
    let h = bc.height;
    let wu = w as usize;
    let cols = bc.cols;
    for &tid in tile_ids {
        let tx0 = (tid % cols) << DIRTY_TILE_SHIFT;
        let ty0 = (tid / cols) << DIRTY_TILE_SHIFT;
        let tx1 = (tx0 + 64).min(w);
        let ty1 = (ty0 + 64).min(h);
        let slot = bc.tiles[tid as usize].get_or_insert_with(|| Box::new([BelowTilePx::default(); 4096]));
        for y in ty0..ty1 {
            let src_row = y as usize * wu;
            let tile_row = ((y - ty0) as usize) << 6;
            for x in tx0..tx1 {
                let si = src_row + x as usize;
                let ti = tile_row + (x - tx0) as usize;
                let b = src.base_color.data[si];
                let n = src.normal.data[si];
                let e = src.emissive.data[si];
                slot[ti] = BelowTilePx {
                    bc: b,
                    mt: src.metallic.data[si][0],
                    rg: src.roughness.data[si][0],
                    ht: src.height.data[si][0],
                    ao: src.ao.data[si][0],
                    nr: [n[0], n[1], n[2]],
                    em: [e[0], e[1], e[2]],
                };
            }
        }
    }
}

fn restore_sparse_below_rects(dst: &mut PbrTextureSet, bc: &BelowLayerCache, rects: &[[u32; 4]], ch_gate: u32) {
    let wu = dst.base_color.width as usize;
    let cols = bc.cols as usize;
    let do_bc = (ch_gate & PACK_CH_BASE) != 0;
    let do_aorm = (ch_gate & PACK_CH_AORM) != 0;
    let do_nrm = (ch_gate & PACK_CH_NORMAL) != 0;
    let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0;
    for &[dx0, dy0, dx1, dy1] in rects {
        for y in (dy0 as usize)..(dy1 as usize) {
            let ty = y >> 6;
            let ly = (y & 63) << 6;
            let row = y * wu;
            let mut x = dx0 as usize;
            let x_end = dx1 as usize;
            while x < x_end {
                let tx = x >> 6;
                let seg_end = (((tx + 1) << 6)).min(x_end);
                if let Some(tile) = bc.tiles[ty * cols + tx].as_deref() {
                    for px in x..seg_end {
                        let p = tile[ly + (px & 63)];
                        let i = row + px;
                        if do_bc { dst.base_color.data[i] = p.bc; }
                        if do_aorm {
                            dst.metallic.data[i] = [p.mt, p.mt, p.mt, 1.0];
                            dst.roughness.data[i] = [p.rg, p.rg, p.rg, 1.0];
                            dst.ao.data[i] = [p.ao, p.ao, p.ao, 1.0];
                        }
                        if do_nrm {
                            dst.height.data[i] = [p.ht, p.ht, p.ht, 1.0];
                            dst.normal.data[i] = [p.nr[0], p.nr[1], p.nr[2], 1.0];
                        }
                        if do_em { dst.emissive.data[i] = [p.em[0], p.em[1], p.em[2], 1.0]; }
                    }
                }
                x = seg_end;
            }
        }
    }
}

/// Zero-alloc register fast path for 2-layer stack (`Uniform Fill` + top `Normal Paint`)!
#[allow(clippy::too_many_arguments)]
fn fused_uniform_fill_and_blend_normal_paint(
    dst: &mut PbrTextureSet,
    fill_px: BelowTilePx,
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    layer_ch: &PbrTextureSet,
    paint_alpha: &Tex2D,
    mask: Option<&Tex2D>,
    rects: &[[u32; 4]],
    ch: PbrChannelMask,
    opacity: f32,
    hdr_mode: bool,
    ch_gate: u32,
    defer_normal_write: bool,
) -> bool {
    let wu = dst.base_color.width as usize;
    let do_bc = (ch_gate & PACK_CH_BASE) != 0;
    let do_aorm = (ch_gate & PACK_CH_AORM) != 0;
    let do_nrm = (ch_gate & PACK_CH_NORMAL) != 0;
    let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0;
    let ch_bc = do_bc && ch.contains(PbrChannelMask::BASE_COLOR);
    let ch_mt = do_aorm && ch.contains(PbrChannelMask::METALLIC);
    let ch_rg = do_aorm && ch.contains(PbrChannelMask::ROUGHNESS);
    let ch_ao = do_aorm && ch.contains(PbrChannelMask::AO) && !layer_ch.ao.data.is_empty();
    let ch_ht = do_nrm && ch.contains(PbrChannelMask::HEIGHT);
    let ch_nr = do_nrm && ch.contains(PbrChannelMask::NORMAL) && !layer_ch.normal.data.is_empty();
    let ch_em = do_em && ch.contains(PbrChannelMask::EMISSIVE) && !layer_ch.emissive.data.is_empty();

    let bc_p = dst.base_color.data.as_mut_ptr() as usize;
    let mt_p = dst.metallic.data.as_mut_ptr() as usize;
    let rg_p = dst.roughness.data.as_mut_ptr() as usize;
    let ht_p = dst.height.data.as_mut_ptr() as usize;
    let nr_p = dst.normal.data.as_mut_ptr() as usize;
    let ao_p = dst.ao.data.as_mut_ptr() as usize;
    let em_p = dst.emissive.data.as_mut_ptr() as usize;

    let baked_ao = mesh_maps.get(&MeshMapKind::AmbientOcclusion).map(|t| t.data.as_slice());
    let baked_tn = mesh_maps.get(&MeshMapKind::TangentNormal).map(|t| t.data.as_slice());
    let s_bc = &layer_ch.base_color.data;
    let s_mt = &layer_ch.metallic.data;
    let s_rg = &layer_ch.roughness.data;
    let s_ht = &layer_ch.height.data;
    let s_nr = &layer_ch.normal.data;
    let s_ao = &layer_ch.ao.data;
    let s_em = &layer_ch.emissive.data;
    let pa_data = &paint_alpha.data;
    let mk_data = mask.map(|m| m.data.as_slice());

    let f_bc = fill_px.bc;
    let f_mt = [fill_px.mt, fill_px.mt, fill_px.mt, 1.0];
    let f_rg = [fill_px.rg, fill_px.rg, fill_px.rg, 1.0];
    let f_ht = [fill_px.ht, fill_px.ht, fill_px.ht, 1.0];
    let f_em = [fill_px.em[0], fill_px.em[1], fill_px.em[2], 1.0];
    let nrm_changed = AtomicBool::new(do_nrm && (!defer_normal_write || ch_nr));

    let process_row = |y: usize, x0: usize, x1: usize| unsafe {
        let dbc = bc_p as *mut [f32; 4];
        let dmt = mt_p as *mut [f32; 4];
        let drg = rg_p as *mut [f32; 4];
        let dht = ht_p as *mut [f32; 4];
        let dnr = nr_p as *mut [f32; 4];
        let dao = ao_p as *mut [f32; 4];
        let dem = em_p as *mut [f32; 4];
        let row = y * wu;
        let mut row_ht_changed = false;
        for x in x0..x1 {
            let i = row + x;
            let pa = pa_data[i];
            let mv = mk_data.map_or(1.0, |m| m[i][0]);
            let mvo = mv * opacity;
            let a_bc = (pa[0] * mvo).clamp(0.0, 1.0);
            let a_mt = (pa[1] * mvo).clamp(0.0, 1.0);
            let a_rg = (pa[2] * mvo).clamp(0.0, 1.0);
            let a_ht = (pa[3] * mvo).clamp(0.0, 1.0);
            let a_op = (s_mt[i][3] * mvo).clamp(0.0, 1.0);
            let a_em = if ch_em { (s_em[i][3] * mvo).clamp(0.0, 1.0) } else { 0.0 };
            let a_max = a_bc.max(a_mt).max(a_rg).max(a_ht).max(a_op).max(a_em);
            if a_max <= 1e-6 {
                if do_bc { *dbc.add(i) = f_bc; }
                if do_aorm {
                    *dmt.add(i) = f_mt;
                    *drg.add(i) = f_rg;
                    *dao.add(i) = baked_ao.map_or([1.0, 1.0, 1.0, 1.0], |t| t[i]);
                }
                if do_nrm {
                    if defer_normal_write {
                        if ((*dht.add(i))[0] - fill_px.ht).abs() > 1e-6 {
                            *dht.add(i) = f_ht;
                            row_ht_changed = true;
                        }
                    } else {
                        *dht.add(i) = f_ht;
                        *dnr.add(i) = baked_tn.map_or([0.5, 0.5, 1.0, 1.0], |t| t[i]);
                    }
                }
                if do_em { *dem.add(i) = f_em; }
                continue;
            }
            if do_bc {
                let top = s_bc[i];
                let out_a = if ch.contains(PbrChannelMask::OPACITY) && a_op > 1e-6 {
                    (f_bc[3] + (top[3] - f_bc[3]) * a_op).clamp(0.0, 1.0)
                } else {
                    f_bc[3]
                };
                *dbc.add(i) = if ch_bc && a_bc > 1e-6 {
                    if hdr_mode {
                        [f_bc[0] + (top[0] - f_bc[0]) * a_bc, f_bc[1] + (top[1] - f_bc[1]) * a_bc, f_bc[2] + (top[2] - f_bc[2]) * a_bc, out_a]
                    } else {
                        [
                            (f_bc[0] + (top[0] - f_bc[0]) * a_bc).clamp(0.0, 1.0),
                            (f_bc[1] + (top[1] - f_bc[1]) * a_bc).clamp(0.0, 1.0),
                            (f_bc[2] + (top[2] - f_bc[2]) * a_bc).clamp(0.0, 1.0),
                            out_a,
                        ]
                    }
                } else {
                    [f_bc[0], f_bc[1], f_bc[2], out_a]
                };
            }
            if do_aorm {
                *dmt.add(i) = if ch_mt && a_mt > 1e-6 {
                    let v = (fill_px.mt + (s_mt[i][0] - fill_px.mt) * a_mt).clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                } else {
                    f_mt
                };
                *drg.add(i) = if ch_rg && a_rg > 1e-6 {
                    let v = (fill_px.rg + (s_rg[i][0] - fill_px.rg) * a_rg).clamp(0.0, 1.0);
                    [v, v, v, 1.0]
                } else {
                    f_rg
                };
                let ba = baked_ao.map_or([1.0, 1.0, 1.0, 1.0], |t| t[i]);
                *dao.add(i) = if ch_ao && a_bc > 1e-6 {
                    blend_layer_rgba_ex(ba, s_ao[i], a_bc, LayerBlendMode::Multiply, false)
                } else {
                    ba
                };
            }
            if do_nrm {
                let next_ht = if ch_ht && a_ht > 1e-6 {
                    let v = fill_px.ht + (s_ht[i][0] - fill_px.ht) * a_ht;
                    if hdr_mode { v } else { v.clamp(0.0, 1.0) }
                } else {
                    fill_px.ht
                };
                if defer_normal_write {
                    if ((*dht.add(i))[0] - next_ht).abs() > 1e-6 {
                        *dht.add(i) = [next_ht, next_ht, next_ht, 1.0];
                        row_ht_changed = true;
                    }
                } else {
                    *dht.add(i) = [next_ht, next_ht, next_ht, 1.0];
                    let bn = baked_tn.map_or([0.5, 0.5, 1.0, 1.0], |t| t[i]);
                    *dnr.add(i) = if ch_nr && a_ht > 1e-6 {
                        blend_normal_rnm(bn, s_nr[i], a_ht)
                    } else {
                        bn
                    };
                }
            }
            if do_em {
                *dem.add(i) = if ch_em && a_em > 1e-6 {
                    let te = s_em[i];
                    [(f_em[0] + te[0] * a_em).max(0.0), (f_em[1] + te[1] * a_em).max(0.0), (f_em[2] + te[2] * a_em).max(0.0), 1.0]
                } else {
                    f_em
                };
            }
        }
        if row_ht_changed {
            nrm_changed.store(true, Ordering::Relaxed);
        }
    };

    let mut total_rows = 0usize;
    let mut total_px = 0usize;
    let mut prefix: Vec<(usize, usize, [u32; 4])> = Vec::with_capacity(rects.len());
    for &rect in rects {
        let r = (rect[3] - rect[1]) as usize;
        if r > 0 {
            total_px += r * (rect[2] - rect[0]) as usize;
            prefix.push((total_rows, total_rows + r, rect));
            total_rows += r;
        }
    }
    if total_px >= 4_096 {
        parallel_for(total_rows, 8, |g0, g1| {
            for &(s, e, rect) in &prefix {
                let lo = g0.max(s);
                let hi = g1.min(e);
                if lo < hi {
                    let x0 = rect[0] as usize;
                    let x1 = rect[2] as usize;
                    for gi in lo..hi {
                        process_row(rect[1] as usize + (gi - s), x0, x1);
                    }
                }
            }
        });
    } else {
        for &(_, _, rect) in &prefix {
            let x0 = rect[0] as usize;
            let x1 = rect[2] as usize;
            for y in (rect[1] as usize)..(rect[3] as usize) {
                process_row(y, x0, x1);
            }
        }
    }
    nrm_changed.load(Ordering::Relaxed)
}

/// Fused single-pass `dst[i] = lerp(sparse_below[i], layer[i], alpha)` strictly on `ch_gate` channels across all `rects`!
#[allow(clippy::too_many_arguments)]
fn fused_sparse_below_and_blend_normal_paint(
    dst: &mut PbrTextureSet,
    bc: &BelowLayerCache,
    layer_ch: &PbrTextureSet,
    paint_alpha: &Tex2D,
    mask: Option<&Tex2D>,
    rects: &[[u32; 4]],
    ch: PbrChannelMask,
    opacity: f32,
    hdr_mode: bool,
    ch_gate: u32,
    defer_normal_write: bool,
) -> bool {
    let wu = dst.base_color.width as usize;
    let cols = bc.cols as usize;
    let do_bc = (ch_gate & PACK_CH_BASE) != 0;
    let do_aorm = (ch_gate & PACK_CH_AORM) != 0;
    let do_nrm = (ch_gate & PACK_CH_NORMAL) != 0;
    let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0;
    let ch_bc = do_bc && ch.contains(PbrChannelMask::BASE_COLOR);
    let ch_mt = do_aorm && ch.contains(PbrChannelMask::METALLIC);
    let ch_rg = do_aorm && ch.contains(PbrChannelMask::ROUGHNESS);
    let ch_ao = do_aorm && ch.contains(PbrChannelMask::AO) && !layer_ch.ao.data.is_empty();
    let ch_ht = do_nrm && ch.contains(PbrChannelMask::HEIGHT);
    let ch_nr = do_nrm && ch.contains(PbrChannelMask::NORMAL) && !layer_ch.normal.data.is_empty();
    let ch_em = do_em && ch.contains(PbrChannelMask::EMISSIVE) && !layer_ch.emissive.data.is_empty();

    let bc_p = dst.base_color.data.as_mut_ptr() as usize;
    let mt_p = dst.metallic.data.as_mut_ptr() as usize;
    let rg_p = dst.roughness.data.as_mut_ptr() as usize;
    let ht_p = dst.height.data.as_mut_ptr() as usize;
    let nr_p = dst.normal.data.as_mut_ptr() as usize;
    let ao_p = dst.ao.data.as_mut_ptr() as usize;
    let em_p = dst.emissive.data.as_mut_ptr() as usize;

    let s_bc = &layer_ch.base_color.data;
    let s_mt = &layer_ch.metallic.data;
    let s_rg = &layer_ch.roughness.data;
    let s_ht = &layer_ch.height.data;
    let s_nr = &layer_ch.normal.data;
    let s_ao = &layer_ch.ao.data;
    let s_em = &layer_ch.emissive.data;
    let pa_data = &paint_alpha.data;
    let mk_data = mask.map(|m| m.data.as_slice());
    let nrm_changed = AtomicBool::new(do_nrm && (!defer_normal_write || ch_nr));

    let process_row = |y: usize, x0: usize, x1: usize| unsafe {
        let dbc = bc_p as *mut [f32; 4];
        let dmt = mt_p as *mut [f32; 4];
        let drg = rg_p as *mut [f32; 4];
        let dht = ht_p as *mut [f32; 4];
        let dnr = nr_p as *mut [f32; 4];
        let dao = ao_p as *mut [f32; 4];
        let dem = em_p as *mut [f32; 4];
        let row = y * wu;
        let ty = y >> 6;
        let ly = (y & 63) << 6;
        let mut row_ht_changed = false;
        let mut x = x0;
        while x < x1 {
            let tx = x >> 6;
            let seg_end = ((tx + 1) << 6).min(x1);
            let Some(tile) = bc.tiles[ty * cols + tx].as_deref() else {
                x = seg_end;
                continue;
            };
            for px in x..seg_end {
                let p = tile[ly + (px & 63)];
                let i = row + px;
                let pa = pa_data[i];
                let mv = mk_data.map_or(1.0, |m| m[i][0]);
                let mvo = mv * opacity;
                let a_bc = (pa[0] * mvo).clamp(0.0, 1.0);
                let a_mt = (pa[1] * mvo).clamp(0.0, 1.0);
                let a_rg = (pa[2] * mvo).clamp(0.0, 1.0);
                let a_ht = (pa[3] * mvo).clamp(0.0, 1.0);
                let a_op = (s_mt[i][3] * mvo).clamp(0.0, 1.0);
                let a_em = if ch_em { (s_em[i][3] * mvo).clamp(0.0, 1.0) } else { 0.0 };
                let a_max = a_bc.max(a_mt).max(a_rg).max(a_ht).max(a_op).max(a_em);
                if a_max <= 1e-6 {
                    if do_bc { *dbc.add(i) = p.bc; }
                    if do_aorm {
                        *dmt.add(i) = [p.mt, p.mt, p.mt, 1.0];
                        *drg.add(i) = [p.rg, p.rg, p.rg, 1.0];
                        *dao.add(i) = [p.ao, p.ao, p.ao, 1.0];
                    }
                    if do_nrm {
                        if defer_normal_write {
                            if ((*dht.add(i))[0] - p.ht).abs() > 1e-6 {
                                *dht.add(i) = [p.ht, p.ht, p.ht, 1.0];
                                row_ht_changed = true;
                            }
                        } else {
                            *dht.add(i) = [p.ht, p.ht, p.ht, 1.0];
                            *dnr.add(i) = [p.nr[0], p.nr[1], p.nr[2], 1.0];
                        }
                    }
                    if do_em { *dem.add(i) = [p.em[0], p.em[1], p.em[2], 1.0]; }
                    continue;
                }
                if do_bc {
                    let top = s_bc[i];
                    let out_a = if ch.contains(PbrChannelMask::OPACITY) && a_op > 1e-6 {
                        (p.bc[3] + (top[3] - p.bc[3]) * a_op).clamp(0.0, 1.0)
                    } else {
                        p.bc[3]
                    };
                    *dbc.add(i) = if ch_bc && a_bc > 1e-6 {
                        if hdr_mode {
                            [p.bc[0] + (top[0] - p.bc[0]) * a_bc, p.bc[1] + (top[1] - p.bc[1]) * a_bc, p.bc[2] + (top[2] - p.bc[2]) * a_bc, out_a]
                        } else {
                            [
                                (p.bc[0] + (top[0] - p.bc[0]) * a_bc).clamp(0.0, 1.0),
                                (p.bc[1] + (top[1] - p.bc[1]) * a_bc).clamp(0.0, 1.0),
                                (p.bc[2] + (top[2] - p.bc[2]) * a_bc).clamp(0.0, 1.0),
                                out_a,
                            ]
                        }
                    } else {
                        [p.bc[0], p.bc[1], p.bc[2], out_a]
                    };
                }
                if do_aorm {
                    *dmt.add(i) = if ch_mt && a_mt > 1e-6 {
                        let v = (p.mt + (s_mt[i][0] - p.mt) * a_mt).clamp(0.0, 1.0);
                        [v, v, v, 1.0]
                    } else {
                        [p.mt, p.mt, p.mt, 1.0]
                    };
                    *drg.add(i) = if ch_rg && a_rg > 1e-6 {
                        let v = (p.rg + (s_rg[i][0] - p.rg) * a_rg).clamp(0.0, 1.0);
                        [v, v, v, 1.0]
                    } else {
                        [p.rg, p.rg, p.rg, 1.0]
                    };
                    let ba = [p.ao, p.ao, p.ao, 1.0];
                    *dao.add(i) = if ch_ao && a_bc > 1e-6 {
                        blend_layer_rgba_ex(ba, s_ao[i], a_bc, LayerBlendMode::Multiply, false)
                    } else {
                        ba
                    };
                }
                if do_nrm {
                    let next_ht = if ch_ht && a_ht > 1e-6 {
                        let v = p.ht + (s_ht[i][0] - p.ht) * a_ht;
                        if hdr_mode { v } else { v.clamp(0.0, 1.0) }
                    } else {
                        p.ht
                    };
                    if defer_normal_write {
                        if ((*dht.add(i))[0] - next_ht).abs() > 1e-6 {
                            *dht.add(i) = [next_ht, next_ht, next_ht, 1.0];
                            row_ht_changed = true;
                        }
                    } else {
                        *dht.add(i) = [next_ht, next_ht, next_ht, 1.0];
                        let bn = [p.nr[0], p.nr[1], p.nr[2], 1.0];
                        *dnr.add(i) = if ch_nr && a_ht > 1e-6 {
                            blend_normal_rnm(bn, s_nr[i], a_ht)
                        } else {
                            bn
                        };
                    }
                }
                if do_em {
                    *dem.add(i) = if ch_em && a_em > 1e-6 {
                        let te = s_em[i];
                        [(p.em[0] + te[0] * a_em).max(0.0), (p.em[1] + te[1] * a_em).max(0.0), (p.em[2] + te[2] * a_em).max(0.0), 1.0]
                    } else {
                        [p.em[0], p.em[1], p.em[2], 1.0]
                    };
                }
            }
            x = seg_end;
        }
        if row_ht_changed {
            nrm_changed.store(true, Ordering::Relaxed);
        }
    };

    let mut total_rows = 0usize;
    let mut total_px = 0usize;
    let mut prefix: Vec<(usize, usize, [u32; 4])> = Vec::with_capacity(rects.len());
    for &rect in rects {
        let r = (rect[3] - rect[1]) as usize;
        if r > 0 {
            total_px += r * (rect[2] - rect[0]) as usize;
            prefix.push((total_rows, total_rows + r, rect));
            total_rows += r;
        }
    }
    if total_px >= 4_096 {
        parallel_for(total_rows, 8, |g0, g1| {
            for &(s, e, rect) in &prefix {
                let lo = g0.max(s);
                let hi = g1.min(e);
                if lo < hi {
                    let x0 = rect[0] as usize;
                    let x1 = rect[2] as usize;
                    for gi in lo..hi {
                        process_row(rect[1] as usize + (gi - s), x0, x1);
                    }
                }
            }
        });
    } else {
        for &(_, _, rect) in &prefix {
            let x0 = rect[0] as usize;
            let x1 = rect[2] as usize;
            for y in (rect[1] as usize)..(rect[3] as usize) {
                process_row(y, x0, x1);
            }
        }
    }
    nrm_changed.load(Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
fn composite_layer_into(
    layer: &mut MaterialLayer,
    dst: &mut PbrTextureSet,
    rect: [u32; 4],
    udim_cols: u32,
    udim_rows: u32,
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    anchors: &mut HashMap<String, AnchorSnapshot>,
    hdr_mode: bool,
    custom_specs: &BTreeMap<String, CustomChannelSpec>,
    ch_gate: u32,
) {
    if !layer.visible || layer.opacity <= 1e-6 {
        return;
    }
    let w = dst.base_color.width;
    let h = dst.base_color.height;
    let [x0, y0, x1, y1] = rect;
    let wu = w as usize;
    let rows = (y1 - y0) as usize;
    let dirty_px = rows * (x1 - x0) as usize;
    let has_anchor_ref = layer.mask.effects.iter().any(|fx| matches!(fx.op, MaskEffectOp::AnchorRef { .. }));
    let direct_bitmap = layer.mask.enabled
        && layer.mask.effects.is_empty()
        && !layer.mask.invert_final
        && layer.mask.bitmap.is_some();
    if direct_bitmap {
        layer.cached_mask = None;
    } else if layer.mask.enabled && (layer.cache_dirty || layer.cached_mask.is_none() || has_anchor_ref) {
        layer.cached_mask = Some(layer.mask.evaluate(w, h, mesh_maps, anchors));
    } else if !layer.mask.enabled {
        layer.cached_mask = None;
    }
    let ch = layer.channels;
    let do_bc = (ch_gate & PACK_CH_BASE) != 0 && ch.contains(PbrChannelMask::BASE_COLOR);
    let do_op = (ch_gate & PACK_CH_BASE) != 0 && ch.contains(PbrChannelMask::OPACITY);
    let do_mt = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::METALLIC);
    let do_rg = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::ROUGHNESS);
    let do_ao = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::AO);
    let do_ht = (ch_gate & PACK_CH_NORMAL) != 0 && ch.contains(PbrChannelMask::HEIGHT);
    let do_nr = (ch_gate & PACK_CH_NORMAL) != 0 && ch.contains(PbrChannelMask::NORMAL);
    let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0 && ch.contains(PbrChannelMask::EMISSIVE);
    let op = layer.opacity;
    let mode = layer.blend_mode;
    let ov = layer.channel_overrides.clone();
    let proj = layer.projection;
    let tri_h = layer.triplanar_hardness;
    let proj_t = layer.projection_tiling;
    let uv_off = layer.uv_offset;
    let uv_rot = layer.uv_rotation_rad;
    let edge_blend = layer.tile_edge_blend;
    let mask_ref: Option<&Tex2D> = if direct_bitmap {
        layer.mask.bitmap.as_deref()
    } else if layer.mask.enabled {
        layer.cached_mask.as_ref()
    } else {
        None
    };

    match &mut layer.kind {
        MaterialLayerKind::Fill { base_color, metallic, roughness, height, emissive, custom, maps, .. } => {
            let mk = mask_ref;
            let bc_p = dst.base_color.data.as_mut_ptr() as usize;
            let mt_p = dst.metallic.data.as_mut_ptr() as usize;
            let rg_p = dst.roughness.data.as_mut_ptr() as usize;
            let ht_p = dst.height.data.as_mut_ptr() as usize;
            let nr_p = dst.normal.data.as_mut_ptr() as usize;
            let ao_p = dst.ao.data.as_mut_ptr() as usize;
            let em_p = dst.emissive.data.as_mut_ptr() as usize;
            let (bc_m, bc_o) = ov.base_color.unwrap_or((mode, op));
            let (mt_m, mt_o) = ov.metallic.unwrap_or((mode, op));
            let (rg_m, rg_o) = ov.roughness.unwrap_or((mode, op));
            let (ht_m, ht_o) = ov.height.unwrap_or((mode, op));
            let (_nr_m, nr_o) = ov.normal.unwrap_or((LayerBlendMode::NormalCombine, op));
            let (ao_m, ao_o) = ov.ao.unwrap_or((LayerBlendMode::Multiply, op));
            let (em_m, em_o) = ov.emissive.unwrap_or((LayerBlendMode::Add, op));
            // Zero-allocation fast path for uniform Fill layers (no texture maps, no filters, no anchor):
            // skips allocating 5×16 MB Tex2D buffers on every live color/roughness/metallic drag tick!
            if maps.is_none() && layer.filters.is_empty() && layer.anchor_name.is_none() {
                layer.cache_dirty = false;
                let u_bc = *base_color;
                let u_mt = [*metallic, *metallic, *metallic, 1.0];
                let u_rg = [*roughness, *roughness, *roughness, 1.0];
                let u_ht = [*height, *height, *height, 1.0];
                let u_em = [emissive[0], emissive[1], emissive[2], 1.0];
                let run_uniform_fill = |r0: usize, r1: usize| unsafe {
                    let dbc = bc_p as *mut [f32; 4];
                    let dmt = mt_p as *mut [f32; 4];
                    let drg = rg_p as *mut [f32; 4];
                    let dht = ht_p as *mut [f32; 4];
                    let dem = em_p as *mut [f32; 4];
                    for ry in r0..r1 {
                        let row = (y0 as usize + ry) * wu;
                        for x in (x0 as usize)..(x1 as usize) {
                            let i = row + x;
                            let mv = mk.map_or(1.0, |m| m.data[i][0]);
                            if mv <= 1e-6 { continue; }
                            if do_bc || do_op {
                                let cur = *dbc.add(i);
                                let mut next = if do_bc {
                                    blend_layer_rgba_ex(cur, [u_bc[0], u_bc[1], u_bc[2], 1.0], bc_o * mv, bc_m, hdr_mode)
                                } else {
                                    cur
                                };
                                next[3] = if do_op {
                                    (cur[3] + (u_bc[3] - cur[3]) * (bc_o * mv)).clamp(0.0, 1.0)
                                } else {
                                    cur[3]
                                };
                                *dbc.add(i) = next;
                            }
                            if do_mt {
                                *dmt.add(i) = blend_layer_rgba_ex(*dmt.add(i), u_mt, mt_o * mv, mt_m, false);
                            }
                            if do_rg {
                                *drg.add(i) = blend_layer_rgba_ex(*drg.add(i), u_rg, rg_o * mv, rg_m, false);
                            }
                            if do_ht {
                                *dht.add(i) = blend_layer_rgba_ex(*dht.add(i), u_ht, ht_o * mv, ht_m, hdr_mode);
                            }
                            if do_em {
                                *dem.add(i) = blend_layer_rgba_ex(*dem.add(i), u_em, em_o * mv, em_m, true);
                            }
                        }
                    }
                };
                if dirty_px >= 2_048 {
                    parallel_for(rows, 8, run_uniform_fill);
                } else {
                    run_uniform_fill(0, rows);
                }
            } else {
                if layer.cache_dirty || layer.cached_pbr.is_none() {
                    let mut pbr = PbrTextureSet::new(w, h);
                    if let Some(src_maps) = maps.as_deref() {
                        let tile = proj_t.max(0.05);
                        let tw = (w / udim_cols.max(1)).max(1) as usize;
                        let th = (h / udim_rows.max(1)).max(1) as usize;
                        let inv_tw = 1.0 / tw as f32;
                        let inv_th = 1.0 / th as f32;
                        let (rs, rc) = uv_rot.sin_cos();
                        let pos_map = mesh_maps.get(&MeshMapKind::Position);
                        let nrm_map = mesh_maps.get(&MeshMapKind::WorldNormal);
                        let hard = tri_h.clamp(0.5, 16.0);
                        let n = (w * h) as usize;
                        let pbc_p = pbr.base_color.data.as_mut_ptr() as usize;
                        let pmt_p = pbr.metallic.data.as_mut_ptr() as usize;
                        let prg_p = pbr.roughness.data.as_mut_ptr() as usize;
                        let pht_p = pbr.height.data.as_mut_ptr() as usize;
                        let pnr_p = pbr.normal.data.as_mut_ptr() as usize;
                        let pao_p = pbr.ao.data.as_mut_ptr() as usize;
                        let pem_p = pbr.emissive.data.as_mut_ptr() as usize;
                        let has_src_nr = !src_maps.normal.data.is_empty();
                        let has_src_ao = !src_maps.ao.data.is_empty();
                        let em_off = *emissive;
                        parallel_for(n, 4096, |s, e| unsafe {
                            let dbc = pbc_p as *mut [f32; 4];
                            let dmt = pmt_p as *mut [f32; 4];
                            let drg = prg_p as *mut [f32; 4];
                            let dht = pht_p as *mut [f32; 4];
                            let dnr = pnr_p as *mut [f32; 4];
                            let dao = pao_p as *mut [f32; 4];
                            let dem = pem_p as *mut [f32; 4];
                            let xform_uv = |raw_u: f32, raw_v: f32| -> (f32, f32) {
                                let cu = raw_u - 0.5;
                                let cv = raw_v - 0.5;
                                let ru = (cu * rc - cv * rs) * tile + 0.5 + uv_off[0];
                                let rv = (cu * rs + cv * rc) * tile + 0.5 + uv_off[1];
                                (ru, rv)
                            };
                            for i in s..e {
                                if proj != ProjectionMode::Uv {
                                    if let Some(pm) = pos_map {
                                        let p = pm.data[i];
                                        if p[3] >= 0.5 {
                                            match proj {
                                                ProjectionMode::Triplanar => {
                                                    let nw = nrm_map
                                                        .map(|nm| [nm.data[i][0] * 2.0 - 1.0, nm.data[i][1] * 2.0 - 1.0, nm.data[i][2] * 2.0 - 1.0])
                                                        .unwrap_or([0.0, 1.0, 0.0]);
                                                    let wx = nw[0].abs().powf(hard);
                                                    let wy = nw[1].abs().powf(hard);
                                                    let wz = nw[2].abs().powf(hard);
                                                    let inv = 1.0 / (wx + wy + wz).max(1e-6);
                                                    let (ux, vx) = xform_uv(p[2], p[1]);
                                                    let (uy, vy) = xform_uv(p[0], p[2]);
                                                    let (uz, vz) = xform_uv(p[0], p[1]);
                                                    let mix_t = |tex: &Tex2D| -> [f32; 4] {
                                                        let cx = sample_tex2d_seamless(tex, ux, vx, edge_blend);
                                                        let cy = sample_tex2d_seamless(tex, uy, vy, edge_blend);
                                                        let cz = sample_tex2d_seamless(tex, uz, vz, edge_blend);
                                                        [
                                                            (cx[0] * wx + cy[0] * wy + cz[0] * wz) * inv,
                                                            (cx[1] * wx + cy[1] * wy + cz[1] * wz) * inv,
                                                            (cx[2] * wx + cy[2] * wy + cz[2] * wz) * inv,
                                                            1.0,
                                                        ]
                                                    };
                                                    *dbc.add(i) = mix_t(&src_maps.base_color);
                                                    *dmt.add(i) = mix_t(&src_maps.metallic);
                                                    *drg.add(i) = mix_t(&src_maps.roughness);
                                                    *dht.add(i) = mix_t(&src_maps.height);
                                                    if has_src_nr {
                                                        *dnr.add(i) = mix_t(&src_maps.normal);
                                                    }
                                                    if has_src_ao {
                                                        *dao.add(i) = mix_t(&src_maps.ao);
                                                    }
                                                    let em_s = mix_t(&src_maps.emissive);
                                                    *dem.add(i) = [em_s[0] + em_off[0], em_s[1] + em_off[1], em_s[2] + em_off[2], 1.0];
                                                    continue;
                                                }
                                                ProjectionMode::Planar | ProjectionMode::Cylindrical | ProjectionMode::Spherical => {
                                                    let (bu, bv) = match proj {
                                                        ProjectionMode::Planar => (p[0], p[1]),
                                                        ProjectionMode::Cylindrical => (
                                                            (p[2] - 0.5).atan2(p[0] - 0.5) / std::f32::consts::TAU + 0.5,
                                                            p[1],
                                                        ),
                                                        _ => {
                                                            let (dx, dy, dz) = (p[0] - 0.5, p[1] - 0.5, p[2] - 0.5);
                                                            let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                                                            (
                                                                dz.atan2(dx) / std::f32::consts::TAU + 0.5,
                                                                (dy / r).clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5,
                                                            )
                                                        }
                                                    };
                                                    let (u, v) = xform_uv(bu, bv);
                                                    *dbc.add(i) = sample_tex2d_seamless(&src_maps.base_color, u, v, edge_blend);
                                                    *dmt.add(i) = sample_tex2d_seamless(&src_maps.metallic, u, v, edge_blend);
                                                    *drg.add(i) = sample_tex2d_seamless(&src_maps.roughness, u, v, edge_blend);
                                                    *dht.add(i) = sample_tex2d_seamless(&src_maps.height, u, v, edge_blend);
                                                    if has_src_nr {
                                                        *dnr.add(i) = sample_tex2d_seamless(&src_maps.normal, u, v, edge_blend);
                                                    }
                                                    if has_src_ao {
                                                        *dao.add(i) = sample_tex2d_seamless(&src_maps.ao, u, v, edge_blend);
                                                    }
                                                    let em_s = sample_tex2d_seamless(&src_maps.emissive, u, v, edge_blend);
                                                    *dem.add(i) = [em_s[0] + em_off[0], em_s[1] + em_off[1], em_s[2] + em_off[2], 1.0];
                                                    continue;
                                                }
                                                ProjectionMode::Uv => {}
                                            }
                                        }
                                    }
                                }
                                let lx = (i % wu) % tw;
                                let ly = (i / wu) % th;
                                let (u, v) = xform_uv((lx as f32 + 0.5) * inv_tw, (ly as f32 + 0.5) * inv_th);
                                *dbc.add(i) = sample_tex2d_seamless(&src_maps.base_color, u, v, edge_blend);
                                *dmt.add(i) = sample_tex2d_seamless(&src_maps.metallic, u, v, edge_blend);
                                *drg.add(i) = sample_tex2d_seamless(&src_maps.roughness, u, v, edge_blend);
                                *dht.add(i) = sample_tex2d_seamless(&src_maps.height, u, v, edge_blend);
                                if has_src_nr {
                                    *dnr.add(i) = sample_tex2d_seamless(&src_maps.normal, u, v, edge_blend);
                                }
                                if has_src_ao {
                                    *dao.add(i) = sample_tex2d_seamless(&src_maps.ao, u, v, edge_blend);
                                }
                                let em_s = sample_tex2d_seamless(&src_maps.emissive, u, v, edge_blend);
                                *dem.add(i) = [em_s[0] + em_off[0], em_s[1] + em_off[1], em_s[2] + em_off[2], 1.0];
                            }
                        });
                        for flt in &layer.filters {
                            pbr.base_color = flt.apply(&pbr.base_color);
                        }
                    } else {
                        let mut layer_bc = Tex2D::new(w, h, *base_color);
                        for flt in &layer.filters {
                            layer_bc = flt.apply(&layer_bc);
                        }
                        pbr.base_color = layer_bc;
                        pbr.metallic = Tex2D::new_gray(w, h, *metallic);
                        pbr.roughness = Tex2D::new_gray(w, h, *roughness);
                        pbr.height = Tex2D::new_gray(w, h, *height);
                        pbr.emissive = Tex2D::new(w, h, [emissive[0], emissive[1], emissive[2], 1.0]);
                    }
                    layer.cached_pbr = Some(pbr);
                    layer.cache_dirty = false;
                }
                let lpbr = layer.cached_pbr.as_ref().unwrap();
                let lbc = &lpbr.base_color;
                let lmt = &lpbr.metallic;
                let lrg = &lpbr.roughness;
                let lht = &lpbr.height;
                let lnr = &lpbr.normal;
                let lao = &lpbr.ao;
                let lem = &lpbr.emissive;
                let fill_has_maps = maps.is_some();
                let fill_do_nr = do_nr && fill_has_maps && !lnr.data.is_empty();
                let fill_do_ao = do_ao && fill_has_maps && !lao.data.is_empty();
                if let Some(anc) = &layer.anchor_name {
                    let mut anc_custom = BTreeMap::new();
                    for (cn, &cv) in custom.iter() {
                        anc_custom.insert(cn.clone(), Tex2D::new(w, h, cv));
                    }
                    anchors.insert(
                        anc.clone(),
                        AnchorSnapshot {
                            mask: mk.cloned().unwrap_or_else(|| Tex2D::new_gray(w, h, 1.0)),
                            base_color: lbc.clone(),
                            height: lht.clone(),
                            roughness: lrg.clone(),
                            metallic: lmt.clone(),
                            custom: anc_custom,
                        },
                    );
                }
                let run_fill = |r0: usize, r1: usize| unsafe {
                    let dbc = bc_p as *mut [f32; 4];
                    let dmt = mt_p as *mut [f32; 4];
                    let drg = rg_p as *mut [f32; 4];
                    let dht = ht_p as *mut [f32; 4];
                    let dnr = nr_p as *mut [f32; 4];
                    let dao = ao_p as *mut [f32; 4];
                    let dem = em_p as *mut [f32; 4];
                    for ry in r0..r1 {
                        let row = (y0 as usize + ry) * wu;
                        for x in (x0 as usize)..(x1 as usize) {
                            let i = row + x;
                            let mv = mk.map_or(1.0, |m| m.data[i][0]);
                            if mv <= 1e-6 { continue; }
                            if do_bc {
                                *dbc.add(i) = blend_layer_rgba_ex(*dbc.add(i), lbc.data[i], bc_o * mv, bc_m, hdr_mode);
                            }
                            if do_mt {
                                *dmt.add(i) = blend_layer_rgba_ex(*dmt.add(i), lmt.data[i], mt_o * mv, mt_m, false);
                            }
                            if do_rg {
                                *drg.add(i) = blend_layer_rgba_ex(*drg.add(i), lrg.data[i], rg_o * mv, rg_m, false);
                            }
                            if do_ht {
                                *dht.add(i) = blend_layer_rgba_ex(*dht.add(i), lht.data[i], ht_o * mv, ht_m, hdr_mode);
                            }
                            if fill_do_nr {
                                *dnr.add(i) = blend_normal_rnm(*dnr.add(i), lnr.data[i], nr_o * mv);
                            }
                            if fill_do_ao {
                                *dao.add(i) = blend_layer_rgba_ex(*dao.add(i), lao.data[i], ao_o * mv, ao_m, false);
                            }
                            if do_em {
                                *dem.add(i) = blend_layer_rgba_ex(*dem.add(i), lem.data[i], em_o * mv, em_m, true);
                            }
                        }
                    }
                };
                if dirty_px >= 2_048 {
                    parallel_for(rows, 8, run_fill);
                } else {
                    run_fill(0, rows);
                }
            }
            for (cname, &cval) in custom.iter() {
                if let Some(dtex) = dst.custom.get_mut(cname) {
                    let (cm, co) = ov.custom.get(cname).copied().unwrap_or((mode, op));
                    let chdr = custom_specs.get(cname).map(|s| s.hdr_unclamped).unwrap_or(hdr_mode);
                    for y in y0..y1 {
                        let row = y as usize * wu;
                        for x in x0..x1 {
                            let i = row + x as usize;
                            let mv = mk.map_or(1.0, |m| m.data[i][0]);
                            if mv > 1e-6 {
                                dtex.data[i] = blend_layer_rgba_ex(dtex.data[i], cval, co * mv, cm, chdr);
                            }
                        }
                    }
                }
            }
        }
        MaterialLayerKind::Paint { channels, paint_alpha } => {
            layer.cache_dirty = false;
            if let Some(anc) = &layer.anchor_name {
                anchors.insert(
                    anc.clone(),
                    AnchorSnapshot {
                        mask: (**paint_alpha).clone(),
                        base_color: channels.base_color.clone(),
                        height: channels.height.clone(),
                        roughness: channels.roughness.clone(),
                        metallic: channels.metallic.clone(),
                        custom: channels.custom.clone(),
                    },
                );
            }
            blend_pbr_into(dst, channels, Some(paint_alpha), mask_ref, rect, ch, op, mode, &ov, hdr_mode, custom_specs, ch_gate);
        }
        MaterialLayerKind::ProceduralGraph { graph } => {
            if layer.cache_dirty || layer.cached_pbr.is_none() {
                let externals = HashMap::new();
                let (mut pbr, _) = graph.evaluate_pbr(w, h, mesh_maps, &externals);
                if proj != ProjectionMode::Uv {
                    pbr.base_color = project_tex2d(&pbr.base_color, proj, proj_t, tri_h, mesh_maps, [0.5, 0.5, 0.5, 1.0]);
                    pbr.metallic = project_tex2d(&pbr.metallic, proj, proj_t, tri_h, mesh_maps, [0.0, 0.0, 0.0, 1.0]);
                    pbr.roughness = project_tex2d(&pbr.roughness, proj, proj_t, tri_h, mesh_maps, [0.5, 0.5, 0.5, 1.0]);
                    pbr.height = project_tex2d(&pbr.height, proj, proj_t, tri_h, mesh_maps, [0.5, 0.5, 0.5, 1.0]);
                    pbr.normal = project_tex2d(&pbr.normal, proj, proj_t, tri_h, mesh_maps, [0.5, 0.5, 1.0, 1.0]);
                    for (cn, ctex) in pbr.custom.iter_mut() {
                        let def = custom_specs.get(cn).map(|s| s.default_value).unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        *ctex = project_tex2d(ctex, proj, proj_t, tri_h, mesh_maps, def);
                    }
                }
                for flt in &layer.filters {
                    pbr.base_color = flt.apply(&pbr.base_color);
                }
                layer.cached_pbr = Some(pbr);
                layer.cache_dirty = false;
            }
            let pbr = layer.cached_pbr.as_ref().unwrap();
            if let Some(anc) = &layer.anchor_name {
                anchors.insert(
                    anc.clone(),
                    AnchorSnapshot {
                        mask: mask_ref.cloned().unwrap_or_else(|| Tex2D::new_gray(w, h, 1.0)),
                        base_color: pbr.base_color.clone(),
                        height: pbr.height.clone(),
                        roughness: pbr.roughness.clone(),
                        metallic: pbr.metallic.clone(),
                        custom: pbr.custom.clone(),
                    },
                );
            }
            blend_pbr_into(dst, pbr, None, mask_ref, rect, ch, op, mode, &ov, hdr_mode, custom_specs, ch_gate);
        }
        MaterialLayerKind::Adjustment { filter } => {
            layer.cache_dirty = false;
            if ch.contains(PbrChannelMask::BASE_COLOR) {
                let filtered = filter.apply(&dst.base_color);
                dst.base_color = crate::material_graph::eval_blend(&dst.base_color, &filtered, mask_ref, mode, op);
            }
            if ch.contains(PbrChannelMask::ROUGHNESS) {
                let filtered = filter.apply(&dst.roughness);
                dst.roughness = crate::material_graph::eval_blend(&dst.roughness, &filtered, mask_ref, mode, op);
            }
            if ch.contains(PbrChannelMask::HEIGHT) {
                let filtered = filter.apply(&dst.height);
                dst.height = crate::material_graph::eval_blend(&dst.height, &filtered, mask_ref, mode, op);
            }
        }
        MaterialLayerKind::Group { children, pass_through } => {
            layer.cache_dirty = false;
            if *pass_through {
                for child in children.iter_mut() {
                    composite_layer_into(child, dst, rect, udim_cols, udim_rows, mesh_maps, anchors, hdr_mode, custom_specs, ch_gate);
                }
            } else if dirty_px < (w as usize * h as usize) / 2 && !has_adjustment(children) {
                // Children normally touch only rect. Save the backdrop locally, render in
                // place, then exchange the two regions for the final masked group blend.
                let mut patch = group_backdrop(dst, rect);
                for child in children.iter_mut() {
                    composite_layer_into(child, dst, rect, udim_cols, udim_rows, mesh_maps, anchors, hdr_mode, custom_specs, ch_gate);
                }
                exchange_group_rect(dst, &mut patch, rect);
                blend_pbr_into(dst, &patch, None, mask_ref, rect, ch, op, mode, &ov, hdr_mode, custom_specs, ch_gate);
            } else {
                // Adjustments can read neighbours and replace entire planes.
                let mut isolated = dst.clone();
                for child in children.iter_mut() {
                    composite_layer_into(child, &mut isolated, rect, udim_cols, udim_rows, mesh_maps, anchors, hdr_mode, custom_specs, ch_gate);
                }
                blend_pbr_into(dst, &isolated, None, mask_ref, rect, ch, op, mode, &ov, hdr_mode, custom_specs, ch_gate);
            }
        }
    }
}

fn has_adjustment(layers: &[MaterialLayer]) -> bool {
    layers.iter().any(|layer| match &layer.kind {
        MaterialLayerKind::Adjustment { .. } => true,
        MaterialLayerKind::Group { children, .. } => has_adjustment(children),
        _ => false,
    })
}

#[cfg(test)]
std::thread_local! {
    static BACKDROP_PIXELS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn group_backdrop(src: &PbrTextureSet, [x0, y0, x1, y1]: [u32; 4]) -> PbrTextureSet {
    let width = x1 - x0;
    let height = y1 - y0;
    #[cfg(test)]
    BACKDROP_PIXELS.with(|n| n.set(n.get() + width as usize * height as usize));
    let crop = |plane: &Tex2D| {
        let mut data = Vec::with_capacity(width as usize * height as usize);
        for y in y0..y1 {
            let start = y as usize * plane.width as usize + x0 as usize;
            data.extend_from_slice(&plane.data[start..start + width as usize]);
        }
        Tex2D { width, height, data }
    };
    PbrTextureSet {
        base_color: crop(&src.base_color),
        metallic: crop(&src.metallic),
        roughness: crop(&src.roughness),
        height: crop(&src.height),
        normal: crop(&src.normal),
        ao: crop(&src.ao),
        emissive: crop(&src.emissive),
        custom: src.custom.iter().map(|(key, plane)| (key.clone(), crop(plane))).collect(),
    }
}

fn exchange_group_rect(dst: &mut PbrTextureSet, patch: &mut PbrTextureSet, [x, y, _, _]: [u32; 4]) {
    let exchange = |plane: &mut Tex2D, region: &mut Tex2D| {
        for (dy, row) in region.data.chunks_exact_mut(region.width as usize).enumerate() {
            let start = (y as usize + dy) * plane.width as usize + x as usize;
            plane.data[start..start + row.len()].swap_with_slice(row);
        }
    };
    exchange(&mut dst.base_color, &mut patch.base_color);
    exchange(&mut dst.metallic, &mut patch.metallic);
    exchange(&mut dst.roughness, &mut patch.roughness);
    exchange(&mut dst.height, &mut patch.height);
    exchange(&mut dst.normal, &mut patch.normal);
    exchange(&mut dst.ao, &mut patch.ao);
    exchange(&mut dst.emissive, &mut patch.emissive);
    for (name, region) in &mut patch.custom {
        if let Some(plane) = dst.custom.get_mut(name) {
            exchange(plane, region);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_pbr_into(
    dst: &mut PbrTextureSet,
    src: &PbrTextureSet,
    extra_alpha: Option<&Tex2D>,
    mask: Option<&Tex2D>,
    rect: [u32; 4],
    ch: PbrChannelMask,
    opacity: f32,
    mode: LayerBlendMode,
    ov: &ChannelBlendOverrides,
    hdr_mode: bool,
    custom_specs: &BTreeMap<String, CustomChannelSpec>,
    ch_gate: u32,
) {
    let [x0, y0, x1, y1] = rect;
    let wu = dst.base_color.width as usize;
    // Paint and procedural sources use atlas coordinates. Isolated group
    // patches are tightly packed at (0, 0). Masks always use atlas coordinates.
    let stride = src.base_color.width as usize;
    let local = stride != wu || src.base_color.height != dst.base_color.height;
    let rows = (y1 - y0) as usize;
    let dirty_px = rows * (x1 - x0) as usize;
    let bc_p = dst.base_color.data.as_mut_ptr() as usize;
    let mt_p = dst.metallic.data.as_mut_ptr() as usize;
    let rg_p = dst.roughness.data.as_mut_ptr() as usize;
    let ht_p = dst.height.data.as_mut_ptr() as usize;
    let nr_p = dst.normal.data.as_mut_ptr() as usize;
    let ao_p = dst.ao.data.as_mut_ptr() as usize;
    let em_p = dst.emissive.data.as_mut_ptr() as usize;

    let (bc_m, bc_o) = ov.base_color.unwrap_or((mode, opacity));
    let (mt_m, mt_o) = ov.metallic.unwrap_or((mode, opacity));
    let (rg_m, rg_o) = ov.roughness.unwrap_or((mode, opacity));
    let (ht_m, ht_o) = ov.height.unwrap_or((mode, opacity));
    let (_nr_m, nr_o) = ov.normal.unwrap_or((LayerBlendMode::NormalCombine, opacity));
    let (ao_m, ao_o) = ov.ao.unwrap_or((LayerBlendMode::Multiply, opacity));
    let (em_m, em_o) = ov.emissive.unwrap_or((LayerBlendMode::Add, opacity));

    let do_bc = (ch_gate & PACK_CH_BASE) != 0 && ch.contains(PbrChannelMask::BASE_COLOR);
    let do_op = (ch_gate & PACK_CH_BASE) != 0 && ch.contains(PbrChannelMask::OPACITY);
    let do_mt = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::METALLIC);
    let do_rg = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::ROUGHNESS);
    let do_ht = (ch_gate & PACK_CH_NORMAL) != 0 && ch.contains(PbrChannelMask::HEIGHT);
    let do_nr = (ch_gate & PACK_CH_NORMAL) != 0 && ch.contains(PbrChannelMask::NORMAL) && !src.normal.data.is_empty();
    let do_ao = (ch_gate & PACK_CH_AORM) != 0 && ch.contains(PbrChannelMask::AO) && !src.ao.data.is_empty();
    let do_em = (ch_gate & PACK_CH_EMISSIVE) != 0 && ch.contains(PbrChannelMask::EMISSIVE) && !src.emissive.data.is_empty();

    let run_blend = |r0: usize, r1: usize| unsafe {
        let dbc = bc_p as *mut [f32; 4];
        let dmt = mt_p as *mut [f32; 4];
        let drg = rg_p as *mut [f32; 4];
        let dht = ht_p as *mut [f32; 4];
        let dnr = nr_p as *mut [f32; 4];
        let dao = ao_p as *mut [f32; 4];
        let dem = em_p as *mut [f32; 4];
        for ry in r0..r1 {
            let row = (y0 as usize + ry) * wu;
            let source_row = if local { ry * stride } else { row + x0 as usize };
            for x in (x0 as usize)..(x1 as usize) {
                let i = row + x;
                let si = source_row + (x - x0 as usize);
                let mv = mask.map_or(1.0, |m| m.data[i][0]);
                if mv <= 1e-6 { continue; }
                let (a_bc, a_mt, a_rg, a_ht, a_op, a_em) = if let Some(pa_tex) = extra_alpha {
                    let pa = pa_tex.data[i];
                    (
                        (mv * pa[0]).clamp(0.0, 1.0),
                        (mv * pa[1]).clamp(0.0, 1.0),
                        (mv * pa[2]).clamp(0.0, 1.0),
                        (mv * pa[3]).clamp(0.0, 1.0),
                        (mv * src.metallic.data[si][3]).clamp(0.0, 1.0),
                        if do_em { (mv * src.emissive.data[si][3]).clamp(0.0, 1.0) } else { 0.0 },
                    )
                } else {
                    (mv, mv, mv, mv, mv, mv)
                };
                if a_bc.max(a_mt).max(a_rg).max(a_ht).max(a_op).max(a_em) <= 1e-6 { continue; }
                if (do_bc && a_bc > 1e-6) || (do_op && a_op > 1e-6) {
                    let sbc = src.base_color.data[si];
                    let cur = *dbc.add(i);
                    let mut next = if do_bc && a_bc > 1e-6 {
                        blend_layer_rgba_ex(cur, [sbc[0], sbc[1], sbc[2], 1.0], bc_o * a_bc, bc_m, hdr_mode)
                    } else {
                        cur
                    };
                    next[3] = if do_op && a_op > 1e-6 {
                        (cur[3] + (sbc[3] - cur[3]) * (bc_o * a_op)).clamp(0.0, 1.0)
                    } else {
                        cur[3]
                    };
                    *dbc.add(i) = next;
                }
                if do_mt && a_mt > 1e-6 {
                    let smt = src.metallic.data[si];
                    *dmt.add(i) = blend_layer_rgba_ex(*dmt.add(i), [smt[0], smt[1], smt[2], 1.0], mt_o * a_mt, mt_m, false);
                }
                if do_rg && a_rg > 1e-6 {
                    *drg.add(i) = blend_layer_rgba_ex(*drg.add(i), src.roughness.data[si], rg_o * a_rg, rg_m, false);
                }
                if do_ht && a_ht > 1e-6 {
                    *dht.add(i) = blend_layer_rgba_ex(*dht.add(i), src.height.data[si], ht_o * a_ht, ht_m, hdr_mode);
                }
                if do_nr && a_ht > 1e-6 {
                    *dnr.add(i) = blend_normal_rnm(*dnr.add(i), src.normal.data[si], nr_o * a_ht);
                }
                if do_ao && a_bc > 1e-6 {
                    *dao.add(i) = blend_layer_rgba_ex(*dao.add(i), src.ao.data[si], ao_o * a_bc, ao_m, false);
                }
                if do_em && a_em > 1e-6 {
                    let sem = src.emissive.data[si];
                    *dem.add(i) = blend_layer_rgba_ex(*dem.add(i), [sem[0], sem[1], sem[2], 1.0], em_o * a_em, em_m, true);
                }
            }
        }
    };
    if dirty_px >= 2_048 {
        parallel_for(rows, 8, run_blend);
    } else {
        run_blend(0, rows);
    }
    for (cname, stex) in &src.custom {
        if let Some(dtex) = dst.custom.get_mut(cname) {
            let (cm, co) = ov.custom.get(cname).copied().unwrap_or((mode, opacity));
            let chdr = custom_specs.get(cname).map(|s| s.hdr_unclamped).unwrap_or(hdr_mode);
            for y in y0..y1 {
                let row = y as usize * wu;
                for x in x0..x1 {
                    let i = row + x as usize;
                    let si = if local { (y - y0) as usize * stride + (x - x0) as usize } else { i };
                    let ea = if extra_alpha.is_some() { stex.data[si][3] } else { 1.0 };
                    let mv = mask.map_or(1.0, |m| m.data[i][0]);
                    let base_a = (mv * ea).clamp(0.0, 1.0);
                    if base_a > 1e-6 {
                        let sc = stex.data[si];
                        dtex.data[i] = blend_layer_rgba_ex(dtex.data[i], [sc[0], sc[1], sc[2], 1.0], co * base_a, cm, chdr);
                    }
                }
            }
        }
    }
}

/// Multi-Tile **UDIM Material Stack (`1001, 1002, ...`)**: manages one synchronized `MaterialLayerStack`
/// per UDIM tile so multi-tile hero assets bake, paint, and composite seamlessly across tile boundaries!
#[derive(Debug, Clone, Default)]
pub struct UdimMaterialStack {
    pub tiles: HashMap<u32, MaterialLayerStack>,
}

impl UdimMaterialStack {
    pub fn new(udims: &[u32], width: u32, height: u32) -> Self {
        let mut tiles = HashMap::new();
        for &id in udims {
            tiles.insert(id, MaterialLayerStack::new(width, height));
        }
        Self { tiles }
    }

    pub fn add_tile(&mut self, udim: u32, width: u32, height: u32) {
        self.tiles.entry(udim).or_insert_with(|| MaterialLayerStack::new(width, height));
    }

    pub fn bake_all_tiles(&mut self, mesh: &mut Mesh, ao_rays: u32, seam_dilation_px: u32) {
        for (&_udim, stack) in self.tiles.iter_mut() {
            let maps = bake_mesh_maps(mesh, stack.width, stack.height, ao_rays, seam_dilation_px);
            stack.set_mesh_maps(maps);
        }
    }

    pub fn evaluate_all_dirty(&mut self) {
        for stack in self.tiles.values_mut() {
            stack.evaluate_dirty();
        }
    }
}

#[inline]
fn eval_falloff_with_hardness(curve: FalloffCurve, d_norm: f32, hardness: f32) -> f32 {
    let h = hardness.clamp(0.0, 1.0);
    if d_norm >= 1.0 {
        return 0.0;
    }
    if h >= 0.999 {
        return 1.0;
    }
    let remapped = ((d_norm - h) / (1.0 - h)).clamp(0.0, 1.0);
    eval_falloff_curve(curve, remapped)
}

#[inline]
fn eval_falloff_curve(curve: FalloffCurve, d_norm: f32) -> f32 {
    let t = (1.0 - d_norm).clamp(0.0, 1.0);
    match curve {
        FalloffCurve::Smooth => t * t * (3.0 - 2.0 * t),
        FalloffCurve::Sphere => (1.0 - d_norm * d_norm).max(0.0).sqrt(),
        FalloffCurve::Root => t.sqrt(),
        FalloffCurve::Sharp => t * t,
        FalloffCurve::Linear => t,
        FalloffCurve::Constant => 1.0,
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn estimate_local_surface_normal(
    geom: &GeometryStore,
    ray_bvh: Option<&crate::ray_bvh::RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    center: [f32; 3],
    radius: f32,
) -> [f32; 3] {
    let tc = geom.tri_count();
    let probe_r = radius.clamp(0.02, 0.35);
    let r2 = probe_r * probe_r;
    let mut cand: Vec<u32> = Vec::new();
    let use_bvh = if ray_bvh.is_some_and(|bvh| bvh.query_sphere(center, probe_r, &mut cand)) {
        true
    } else if let Some(p) = pbvh.filter(|p| p.valid && !p.leaves.is_empty()) {
        let mut leaves = Vec::new();
        p.query_sphere(center, probe_r, &mut leaves);
        for li in leaves {
            cand.extend_from_slice(p.leaf_tris_slice(li as usize));
        }
        true
    } else {
        false
    };
    let n_iter = if use_bvh { cand.len() } else { tc };
    let mut sum = [0.0f32; 3];
    for i in 0..n_iter {
        let t = if use_bvh { cand[i] as usize } else { i };
        if t >= tc { continue; }
        let tb = t * 3;
        for k in 0..3 {
            let v = geom.tri_indices[tb + k] as usize;
            let dx = geom.px[v] - center[0];
            let dy = geom.py[v] - center[1];
            let dz = geom.pz[v] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= r2 {
                let w = 1.0 / (d2 + 1e-4);
                sum[0] += geom.nx[v] * w;
                sum[1] += geom.ny[v] * w;
                sum[2] += geom.nz[v] * w;
            }
        }
    }
    let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    if len > 1e-5 {
        [sum[0] / len, sum[1] / len, sum[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn init_anchor_frame(pos: [f32; 3], normal: [f32; 3]) -> StrokeAnchorFrame {
    let n = normalize3(normal);
    let up = if n[1].abs() < 0.92 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let t = normalize3(cross3(up, n));
    let b = normalize3(cross3(n, t));
    StrokeAnchorFrame {
        origin: pos,
        tangent: t,
        bitangent: b,
    }
}

#[derive(Clone, Copy)]
enum RibbonMaterialInput<'a> {
    Stamp(&'a std::sync::Arc<BrushMaterialStamp>),
    Raw(&'a PbrTextureSet),
}

/// Cache-friendly, pre-interleaved PBR brush stamp for high-rate material dabbing.
/// Packs `[base_r, base_g, base_b, metallic, roughness, height]` per texel into a single contiguous
/// array so bilinear sampling fetches 1 cache line instead of 5 separate heap textures, and skips
/// emissive reads entirely when `!has_emissive`.
#[derive(Debug, Clone)]
pub struct BrushMaterialStamp {
    pub width: u32,
    pub height: u32,
    pub has_emissive: bool,
    pub has_height_variation: bool,
    is_pow2: bool,
    mask_w: usize,
    mask_h: usize,
    pub surface: Vec<[f32; 6]>,
    pub emissive: Vec<[f32; 3]>,
    pub source: std::sync::Arc<PbrTextureSet>,
}

impl BrushMaterialStamp {
    pub fn from_pbr(set: PbrTextureSet) -> Self {
        let width = set.base_color.width.max(1);
        let height = set.base_color.height.max(1);
        let count = (width as usize) * (height as usize);
        let bc = &set.base_color.data;
        let mt = &set.metallic.data;
        let rg = &set.roughness.data;
        let ht = &set.height.data;
        let mut surface = Vec::with_capacity(count);
        if bc.len() == count && mt.len() == count && rg.len() == count && ht.len() == count {
            for i in 0..count {
                let b = bc[i];
                surface.push([b[0], b[1], b[2], mt[i][0], rg[i][0], ht[i][0]]);
            }
        } else {
            let inv_w = 1.0 / width as f32;
            let inv_h = 1.0 / height as f32;
            for i in 0..count {
                let u = ((i % width as usize) as f32 + 0.5) * inv_w;
                let v = ((i / width as usize) as f32 + 0.5) * inv_h;
                let b = bc.get(i).copied().unwrap_or([0.5, 0.5, 0.5, 1.0]);
                let m = if mt.len() == count { mt[i][0] } else { set.metallic.sample_wrap(u, v)[0] };
                let r = if rg.len() == count { rg[i][0] } else { set.roughness.sample_wrap(u, v)[0] };
                let h = if ht.len() == count { ht[i][0] } else { set.height.sample_wrap(u, v)[0] };
                surface.push([b[0], b[1], b[2], m, r, h]);
            }
        }
        let has_height_variation = surface.first().is_some_and(|first| {
            let h0 = first[5];
            surface.iter().any(|s| (s[5] - h0).abs() > 1e-5)
        });
        let em_data = &set.emissive.data;
        let has_emissive = em_data.iter().any(|e| e[0] > 1e-5 || e[1] > 1e-5 || e[2] > 1e-5);
        let emissive = if has_emissive {
            let mut em = Vec::with_capacity(count);
            if em_data.len() == count {
                for e in em_data {
                    em.push([e[0], e[1], e[2]]);
                }
            } else {
                let inv_w = 1.0 / width as f32;
                let inv_h = 1.0 / height as f32;
                for i in 0..count {
                    let u = ((i % width as usize) as f32 + 0.5) * inv_w;
                    let v = ((i / width as usize) as f32 + 0.5) * inv_h;
                    let e = set.emissive.sample_wrap(u, v);
                    em.push([e[0], e[1], e[2]]);
                }
            }
            em
        } else {
            Vec::new()
        };
        let is_pow2 = width.is_power_of_two() && height.is_power_of_two();
        Self {
            width,
            height,
            has_emissive,
            has_height_variation,
            is_pow2,
            mask_w: (width as usize).saturating_sub(1),
            mask_h: (height as usize).saturating_sub(1),
            surface,
            emissive,
            source: std::sync::Arc::new(set),
        }
    }

    #[inline(always)]
    pub fn sample_bilinear(&self, u: f32, v: f32, want_emissive: bool) -> ([f32; 6], [f32; 3]) {
        let wu = self.width as usize;
        let (x0, x1, y0, y1, tx, ty) = if self.is_pow2 {
            let fu = if u.is_finite() { u * (self.width as f32) - 0.5 } else { 0.0 };
            let fv = if v.is_finite() { v * (self.height as f32) - 0.5 } else { 0.0 };
            let ix0 = fu.floor() as i32;
            let iy0 = fv.floor() as i32;
            let x0 = (ix0 as usize) & self.mask_w;
            let y0 = (iy0 as usize) & self.mask_h;
            (x0, (x0 + 1) & self.mask_w, y0, (y0 + 1) & self.mask_h, fu - ix0 as f32, fv - iy0 as f32)
        } else {
            let w = self.width as i32;
            let h = self.height as i32;
            let hu = self.height as usize;
            let uf = u - u.floor();
            let vf = v - v.floor();
            let fu = (if uf.is_finite() { uf } else { 0.0 }) * (w as f32) - 0.5;
            let fv = (if vf.is_finite() { vf } else { 0.0 }) * (h as f32) - 0.5;
            let ix0 = fu.floor() as i32;
            let iy0 = fv.floor() as i32;
            let x0 = if ix0 < 0 { w - 1 } else if ix0 >= w { 0 } else { ix0 } as usize;
            let x1 = if x0 + 1 == wu { 0 } else { x0 + 1 };
            let y0 = if iy0 < 0 { h - 1 } else if iy0 >= h { 0 } else { iy0 } as usize;
            let y1 = if y0 + 1 == hu { 0 } else { y0 + 1 };
            (x0, x1, y0, y1, fu - ix0 as f32, fv - iy0 as f32)
        };
        let om_tx = 1.0 - tx;
        let om_ty = 1.0 - ty;
        let w00 = om_tx * om_ty;
        let w10 = tx * om_ty;
        let w01 = om_tx * ty;
        let w11 = tx * ty;
        let r0 = y0 * wu;
        let r1 = y1 * wu;
        let i00 = r0 + x0;
        let i10 = r0 + x1;
        let i01 = r1 + x0;
        let i11 = r1 + x1;
        let (c00, c10, c01, c11) = unsafe {
            (
                *self.surface.get_unchecked(i00),
                *self.surface.get_unchecked(i10),
                *self.surface.get_unchecked(i01),
                *self.surface.get_unchecked(i11),
            )
        };
        let s = [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
            c00[4] * w00 + c10[4] * w10 + c01[4] * w01 + c11[4] * w11,
            c00[5] * w00 + c10[5] * w10 + c01[5] * w01 + c11[5] * w11,
        ];
        let em = if want_emissive && self.has_emissive {
            let (e00, e10, e01, e11) = unsafe {
                (
                    *self.emissive.get_unchecked(i00),
                    *self.emissive.get_unchecked(i10),
                    *self.emissive.get_unchecked(i01),
                    *self.emissive.get_unchecked(i11),
                )
            };
            [
                e00[0] * w00 + e10[0] * w10 + e01[0] * w01 + e11[0] * w11,
                e00[1] * w00 + e10[1] * w10 + e01[1] * w01 + e11[1] * w11,
                e00[2] * w00 + e10[2] * w10 + e01[2] * w01 + e11[2] * w11,
            ]
        } else {
            [0.0; 3]
        };
        (s, em)
    }

    #[inline]
    fn sample_stroke_anchor(
        &self,
        pos: [f32; 3],
        anchor: StrokeAnchorFrame,
        scale: f32,
        want_emissive: bool,
    ) -> ([f32; 6], [f32; 3]) {
        let rel = [pos[0] - anchor.origin[0], pos[1] - anchor.origin[1], pos[2] - anchor.origin[2]];
        let u = dot3(rel, anchor.tangent) * scale;
        let v = dot3(rel, anchor.bitangent) * scale;
        self.sample_bilinear(u, v, want_emissive)
    }

    #[inline]
    pub fn sample_triplanar(
        &self,
        pos: [f32; 3],
        nrm: [f32; 3],
        scale: f32,
        want_emissive: bool,
    ) -> ([f32; 6], [f32; 3]) {
        // Quartic triplanar weights are scale-invariant (1/|n|^4 cancels on normalization -> zero sqrt!).
        let nx2 = nrm[0] * nrm[0];
        let ny2 = nrm[1] * nrm[1];
        let nz2 = nrm[2] * nrm[2];
        let mut wx = nx2 * nx2;
        let mut wy = ny2 * ny2;
        let mut wz = nz2 * nz2;
        let sum0 = wx + wy + wz;
        let inv0 = if sum0 > 1e-24 { 1.0 / sum0 } else { 1.0 };
        wx *= inv0;
        wy *= inv0;
        wz *= inv0;
        if wx < 0.01 { wx = 0.0; }
        if wy < 0.01 { wy = 0.0; }
        if wz < 0.01 { wz = 0.0; }
        let sum = wx + wy + wz;
        let inv = if sum > 1e-6 { 1.0 / sum } else { 1.0 };
        wx *= inv;
        wy *= inv;
        wz *= inv;

        let mut s = [0.0f32; 6];
        let mut em = [0.0f32; 3];
        if wx > 0.0 {
            let (sx, ex) = self.sample_bilinear(pos[2] * scale, pos[1] * scale, want_emissive);
            for k in 0..6 { s[k] += sx[k] * wx; }
            if want_emissive && self.has_emissive {
                for k in 0..3 { em[k] += ex[k] * wx; }
            }
        }
        if wy > 0.0 {
            let (sy, ey) = self.sample_bilinear(pos[0] * scale, pos[2] * scale, want_emissive);
            for k in 0..6 { s[k] += sy[k] * wy; }
            if want_emissive && self.has_emissive {
                for k in 0..3 { em[k] += ey[k] * wy; }
            }
        }
        if wz > 0.0 {
            let (sz, ez) = self.sample_bilinear(pos[0] * scale, pos[1] * scale, want_emissive);
            for k in 0..6 { s[k] += sz[k] * wz; }
            if want_emissive && self.has_emissive {
                for k in 0..3 { em[k] += ez[k] * wz; }
            }
        }
        (s, em)
    }
}

/// Fixed-anchor brush-aligned sampling: anchored ONCE at mouse-down so dragging back and forth
/// or holding the mouse during one brushstroke NEVER drifts or slides!
#[inline]
fn sample_pbr_stroke_anchor(
    m: &PbrTextureSet,
    pos: [f32; 3],
    anchor: StrokeAnchorFrame,
    scale: f32,
) -> ([f32; 4], f32, f32, f32, [f32; 3]) {
    let rel = [pos[0] - anchor.origin[0], pos[1] - anchor.origin[1], pos[2] - anchor.origin[2]];
    let u = (dot3(rel, anchor.tangent) * scale).rem_euclid(1.0);
    let v = (dot3(rel, anchor.bitangent) * scale).rem_euclid(1.0);
    let bc = m.base_color.sample_wrap(u, v);
    let mt = m.metallic.sample_wrap(u, v)[0];
    let rg = m.roughness.sample_wrap(u, v)[0];
    let ht = m.height.sample_wrap(u, v)[0];
    let sem = m.emissive.sample_wrap(u, v);
    (bc, mt, rg, ht, [sem[0], sem[1], sem[2]])
}

/// Seamless 3D triplanar PBR sampling (for Model-Aligned or World-Aligned materials — zero UV seams, zero stroke drift).
#[inline]
fn sample_pbr_triplanar(
    m: &PbrTextureSet,
    pos: [f32; 3],
    nrm: [f32; 3],
    scale: f32,
) -> ([f32; 4], f32, f32, f32, [f32; 3]) {
    let n = normalize3(nrm);
    let wx = n[0].abs().powi(4);
    let wy = n[1].abs().powi(4);
    let wz = n[2].abs().powi(4);
    let inv = 1.0 / (wx + wy + wz).max(1e-6);
    let ux = (pos[2] * scale).rem_euclid(1.0);
    let vx = (pos[1] * scale).rem_euclid(1.0);
    let uy = (pos[0] * scale).rem_euclid(1.0);
    let vy = (pos[2] * scale).rem_euclid(1.0);
    let uz = (pos[0] * scale).rem_euclid(1.0);
    let vz = (pos[1] * scale).rem_euclid(1.0);
    let mix4 = |tex: &Tex2D| -> [f32; 4] {
        let cx = tex.sample_wrap(ux, vx);
        let cy = tex.sample_wrap(uy, vy);
        let cz = tex.sample_wrap(uz, vz);
        [
            (cx[0] * wx + cy[0] * wy + cz[0] * wz) * inv,
            (cx[1] * wx + cy[1] * wy + cz[1] * wz) * inv,
            (cx[2] * wx + cy[2] * wy + cz[2] * wz) * inv,
            (cx[3] * wx + cy[3] * wy + cz[3] * wz) * inv,
        ]
    };
    let bc = mix4(&m.base_color);
    let mt = mix4(&m.metallic)[0];
    let rg = mix4(&m.roughness)[0];
    let ht = mix4(&m.height)[0];
    let em = mix4(&m.emissive);
    (bc, mt, rg, ht, [em[0], em[1], em[2]])
}

fn cacheable_layers(layers: &[MaterialLayer]) -> bool {
    layers.iter().all(|l| {
        l.anchor_name.is_none()
            && !l.mask.effects.iter().any(|fx| matches!(fx.op, MaskEffectOp::AnchorRef { .. }))
            && match &l.kind {
                MaterialLayerKind::Adjustment { .. } => false,
                MaterialLayerKind::Group { children, .. } => cacheable_layers(children),
                _ => true,
            }
    })
}

fn find_layer_mut(list: &mut [MaterialLayer], id: u32) -> Option<&mut MaterialLayer> {
    for l in list.iter_mut() {
        if l.id == id {
            return Some(l);
        }
        if let MaterialLayerKind::Group { children, .. } = &mut l.kind {
            if let Some(found) = find_layer_mut(children, id) {
                return Some(found);
            }
        }
    }
    None
}

fn find_layer_ref(list: &[MaterialLayer], id: u32) -> Option<&MaterialLayer> {
    for l in list {
        if l.id == id {
            return Some(l);
        }
        if let MaterialLayerKind::Group { children, .. } = &l.kind {
            if let Some(found) = find_layer_ref(children, id) {
                return Some(found);
            }
        }
    }
    None
}

fn layer_contains_id(layer: &MaterialLayer, target_id: u32) -> bool {
    if layer.id == target_id {
        return true;
    }
    if let MaterialLayerKind::Group { children, .. } = &layer.kind {
        return children.iter().any(|c| layer_contains_id(c, target_id));
    }
    false
}

fn remove_layer_recursive(list: &mut Vec<MaterialLayer>, id: u32) -> bool {
    if let Some(pos) = list.iter().position(|l| l.id == id) {
        list.remove(pos);
        return true;
    }
    for l in list.iter_mut() {
        if let MaterialLayerKind::Group { children, .. } = &mut l.kind {
            if remove_layer_recursive(children, id) {
                return true;
            }
        }
    }
    false
}

fn take_layer_recursive(list: &mut Vec<MaterialLayer>, id: u32) -> Option<MaterialLayer> {
    if let Some(pos) = list.iter().position(|l| l.id == id) {
        return Some(list.remove(pos));
    }
    for l in list.iter_mut() {
        if let MaterialLayerKind::Group { children, .. } = &mut l.kind {
            if let Some(found) = take_layer_recursive(children, id) {
                return Some(found);
            }
        }
    }
    None
}

fn count_layers_recursive(list: &[MaterialLayer]) -> usize {
    let mut n = 0;
    for l in list {
        n += 1;
        if let MaterialLayerKind::Group { children, .. } = &l.kind {
            n += count_layers_recursive(children);
        }
    }
    n
}

fn find_flat_layer<'a>(
    list: &'a [MaterialLayer],
    depth: u32,
    parent_id: u32,
    rem: &mut usize,
) -> Option<(&'a MaterialLayer, u32, u32)> {
    for l in list {
        if *rem == 0 {
            return Some((l, depth, parent_id));
        }
        *rem -= 1;
        if let MaterialLayerKind::Group { children, .. } = &l.kind {
            if let Some(found) = find_flat_layer(children, depth + 1, l.id, rem) {
                return Some(found);
            }
        }
    }
    None
}

fn eval_procedural_stencil(pattern_code: u32, u: f32, v: f32) -> f32 {
    let fu = u.rem_euclid(1.0);
    let fv = v.rem_euclid(1.0);
    match pattern_code {
        1 => {
            // Slotted vents
            let cell_v = (fv * 6.0).fract();
            if (0.15..=0.85).contains(&fu) && (0.25..=0.75).contains(&cell_v) { 1.0 } else { 0.0 }
        }
        2 => {
            // Hex / grid holes
            let gx = (fu * 4.0).fract() - 0.5;
            let gy = (fv * 4.0).fract() - 0.5;
            let d = (gx * gx + gy * gy).sqrt();
            1.0 - smoothstep01((d - 0.28) / 0.08)
        }
        3 => {
            // Rivet studs
            let gx = (fu * 5.0).fract() - 0.5;
            let gy = (fv * 5.0).fract() - 0.5;
            let d = (gx * gx + gy * gy).sqrt();
            1.0 - smoothstep01((d - 0.18) / 0.06)
        }
        4 => {
            // Diagonal hazard stripes
            let stripe = ((fu + fv) * 6.0).fract();
            if stripe < 0.5 { 1.0 } else { 0.0 }
        }
        _ => {
            // Crisp checker stencil
            let cx = ((fu * 4.0).floor() as i32) & 1;
            let cy = ((fv * 4.0).floor() as i32) & 1;
            if (cx ^ cy) == 0 { 1.0 } else { 0.0 }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_3d_dab_generic<F: FnMut(usize, f32, [f32; 3], [f32; 3])>(
    geom: &GeometryStore,
    attrs: &crate::attr::AttributeStore,
    precomputed_tri_uvs: Option<&[[f32; 2]]>,
    ray_bvh: Option<&crate::ray_bvh::RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    strict_inside: &[u8],
    w: u32,
    h: u32,
    udim_cols: u32,
    udim_rows: u32,
    face_group_filter: Option<i32>,
    center: [f32; 3],
    radius: f32,
    strength: f32,
    falloff: FalloffCurve,
    symmetry: SymmetryFlags,
    front_face_normal: Option<[f32; 3]>,
    front_face_min_dot: f32,
    mut write_pixel: F,
) -> (u32, Option<[u32; 4]>) {
    let tc = geom.tri_count();
    if tc == 0 || !center[0].is_finite() || !center[1].is_finite() || !center[2].is_finite() || !radius.is_finite() || !strength.is_finite() {
        return (0, None);
    }
    let corner_uvs = precomputed_tri_uvs
        .filter(|u| u.len() == tc * 3)
        .or_else(|| attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3));
    let vert_uvs = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    if corner_uvs.is_none() && vert_uvs.is_none() {
        return (0, None);
    }
    let face_sets = if face_group_filter.is_some() {
        attrs.get_i32(AttrDomain::Face, semantic::FACE_SET)
    } else {
        None
    };
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let wu = w as usize;

    let mut signs = vec![[1.0f32, 1.0, 1.0]];
    if (symmetry.0 & SymmetryFlags::X.0) != 0 {
        let n = signs.len();
        for i in 0..n { signs.push([-signs[i][0], signs[i][1], signs[i][2]]); }
    }
    if (symmetry.0 & SymmetryFlags::Y.0) != 0 {
        let n = signs.len();
        for i in 0..n { signs.push([signs[i][0], -signs[i][1], signs[i][2]]); }
    }
    if (symmetry.0 & SymmetryFlags::Z.0) != 0 {
        let n = signs.len();
        for i in 0..n { signs.push([signs[i][0], signs[i][1], -signs[i][2]]); }
    }

    let mut hits = 0u32;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut cand_tris: Vec<u32> = Vec::new();
    let mut pbvh_leaves: Vec<u32> = Vec::new();
    let tile_cols = ((w + 63) >> 6).max(1);
    let mut seen_tiles: HashMap<u32, [u64; 64]> = HashMap::new();
    let _ = strict_inside;

    for sym in signs {
        for bits in seen_tiles.values_mut() {
            *bits = [0u64; 64];
        }
        let sc = [center[0] * sym[0], center[1] * sym[1], center[2] * sym[2]];
        let sn = front_face_normal.map(|n| normalize3([n[0] * sym[0], n[1] * sym[1], n[2] * sym[2]]));
        let use_bvh = if ray_bvh.is_some_and(|bvh| bvh.query_sphere(sc, r, &mut cand_tris)) {
            true
        } else if let Some(p) = pbvh.filter(|p| p.valid && !p.leaves.is_empty()) {
            p.query_sphere(sc, r, &mut pbvh_leaves);
            cand_tris.clear();
            for &li in &pbvh_leaves {
                cand_tris.extend_from_slice(p.leaf_tris_slice(li as usize));
            }
            cand_tris.sort_unstable();
            cand_tris.dedup();
            true
        } else {
            false
        };
        let tri_count_iter = if use_bvh { cand_tris.len() } else { tc };
        for iter_i in 0..tri_count_iter {
            let t = if use_bvh { cand_tris[iter_i] as usize } else { iter_i };
            if t >= tc { continue; }
            if let Some(target_gid) = face_group_filter {
                let fid = geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
                let gid = face_sets.and_then(|fs| fs.get(fid).copied()).unwrap_or(0);
                if gid != target_gid {
                    continue;
                }
            }
            let tb = t * 3;
            let (a, b, c) = (geom.tri_indices[tb] as usize, geom.tri_indices[tb + 1] as usize, geom.tri_indices[tb + 2] as usize);
            let minx = geom.px[a].min(geom.px[b]).min(geom.px[c]);
            let maxx = geom.px[a].max(geom.px[b]).max(geom.px[c]);
            if sc[0] + r < minx || sc[0] - r > maxx { continue; }
            let miny = geom.py[a].min(geom.py[b]).min(geom.py[c]);
            let maxy = geom.py[a].max(geom.py[b]).max(geom.py[c]);
            if sc[1] + r < miny || sc[1] - r > maxy { continue; }
            let minz = geom.pz[a].min(geom.pz[b]).min(geom.pz[c]);
            let maxz = geom.pz[a].max(geom.pz[b]).max(geom.pz[c]);
            if sc[2] + r < minz || sc[2] - r > maxz { continue; }

            // Fast triangle-level backface culling when front_face_normal is enabled!
            if let Some(fnrm) = sn {
                let da = geom.nx[a] * fnrm[0] + geom.ny[a] * fnrm[1] + geom.nz[a] * fnrm[2];
                let db = geom.nx[b] * fnrm[0] + geom.ny[b] * fnrm[1] + geom.nz[b] * fnrm[2];
                let dc = geom.nx[c] * fnrm[0] + geom.ny[c] * fnrm[1] + geom.nz[c] * fnrm[2];
                if da.max(db).max(dc) < front_face_min_dot {
                    continue;
                }
            }

            let uvs = if let Some(cu) = corner_uvs {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                [vu[a], vu[b], vu[c]]
            } else { continue; };

            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            if denom.abs() < 1e-8 { continue; }
            let inv_d = 1.0 / denom;
            let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32 - 1).clamp(0, w as i32 - 1) as u32;
            let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32 + 1).clamp(0, w as i32 - 1) as u32;
            let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32 - 1).clamp(0, h as i32 - 1) as u32;
            let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32 + 1).clamp(0, h as i32 - 1) as u32;
            let dl0_dx = (p1[1] - p2[1]) * inv_d;
            let dl1_dx = (p2[1] - p0[1]) * inv_d;
            let dl0_dy = (p2[0] - p1[0]) * inv_d;
            let dl1_dy = (p0[0] - p2[0]) * inv_d;
            let fx0 = x0 as f32 + 0.5;
            for py in y0..=y1 {
                let fy = py as f32 + 0.5;
                let mut l0 = (p1[1] - p2[1]) * (fx0 - p2[0]) * inv_d + dl0_dy * (fy - p2[1]);
                let mut l1 = (p2[1] - p0[1]) * (fx0 - p2[0]) * inv_d + dl1_dy * (fy - p2[1]);
                let row = py as usize * wu;
                for px in x0..=x1 {
                    let l2 = 1.0 - l0 - l1;
                    if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                        let idx = row + px as usize;
                        let tile_key = (py >> 6) * tile_cols + (px >> 6);
                        let local_y = (py & 63) as usize;
                        let local_bit = 1u64 << (px & 63);
                        if seen_tiles.get(&tile_key).is_some_and(|b| (b[local_y] & local_bit) != 0) {
                            l0 += dl0_dx;
                            l1 += dl1_dx;
                            continue;
                        }
                        let (bl0, bl1, bl2) = (l0, l1, l2);
                        let wx = geom.px[a] * bl0 + geom.px[b] * bl1 + geom.px[c] * bl2;
                        let wy = geom.py[a] * bl0 + geom.py[b] * bl1 + geom.py[c] * bl2;
                        let wz = geom.pz[a] * bl0 + geom.pz[b] * bl1 + geom.pz[c] * bl2;
                        let d2 = (wx - sc[0]).powi(2) + (wy - sc[1]).powi(2) + (wz - sc[2]).powi(2);
                        if d2 < r2 {
                            let nx = geom.nx[a] * bl0 + geom.nx[b] * bl1 + geom.nx[c] * bl2;
                            let ny = geom.ny[a] * bl0 + geom.ny[b] * bl1 + geom.ny[c] * bl2;
                            let nz = geom.nz[a] * bl0 + geom.nz[b] * bl1 + geom.nz[c] * bl2;
                            let mut normal_w = 1.0f32;
                            if let Some(fnrm) = sn {
                                let nd = nx * fnrm[0] + ny * fnrm[1] + nz * fnrm[2];
                                if nd < front_face_min_dot {
                                    l0 += dl0_dx;
                                    l1 += dl1_dx;
                                    continue;
                                }
                                // Smooth grazing attenuation over 0.15 dot band above threshold
                                normal_w = ((nd - front_face_min_dot) / 0.15).clamp(0.0, 1.0);
                            }
                            let wt = (eval_falloff_curve(falloff, d2.sqrt() * inv_r) * strength * normal_w).clamp(0.0, 1.0);
                            if wt > 1e-6 {
                                seen_tiles.entry(tile_key).or_insert([0u64; 64])[local_y] |= local_bit;
                                write_pixel(idx, wt, [wx, wy, wz], [nx, ny, nz]);
                                hits += 1;
                                min_x = min_x.min(px);
                                min_y = min_y.min(py);
                                max_x = max_x.max(px + 1);
                                max_y = max_y.max(py + 1);
                            }
                        }
                    }
                    l0 += dl0_dx;
                    l1 += dl1_dx;
                }
            }
        }
    }
    let rect = if hits > 0 { Some([min_x, min_y, max_x.min(w), max_y.min(h)]) } else { None };
    (hits, rect)
}

/// Substance-Painter-grade surface projection for mirrored and radial symmetry copies:
/// projects `raw_pt` onto the nearest outer surface skin along `±dir` whose outward normal agrees
/// with `dir`, so strokes on a flat side project cleanly onto puffy or indented asymmetric opposite
/// surfaces (and radial copies on sculpted shapes never miss the surface).
fn project_symmetry_point_onto_surface(
    geom: &GeometryStore,
    bvh: Option<&RayBvh>,
    raw_pt: [f32; 3],
    dir: [f32; 3],
    mesh_diag: f32,
    brush_radius: f32,
) -> ([f32; 3], Option<[f32; 3]>) {
    let Some(bvh) = bvh else {
        return (raw_pt, None);
    };
    let dlen = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dlen < 1e-5 {
        return (raw_pt, None);
    }
    let dn = [dir[0] / dlen, dir[1] / dlen, dir[2] / dlen];
    let neg_dn = [-dn[0], -dn[1], -dn[2]];
    let span = (mesh_diag * 0.6).max(brush_radius * 4.0);
    let max_snap = span * 0.85;
    let eps = (mesh_diag * 1e-4).max(1e-5);

    let mut best_pos = raw_pt;
    let mut best_nrm: Option<[f32; 3]> = None;
    let mut best_dist = max_snap;

    let mut consider = |hit: crate::pbvh::RayHit| {
        let dot = hit.normal[0] * dn[0] + hit.normal[1] * dn[1] + hit.normal[2] * dn[2];
        if dot < -0.05 {
            return;
        }
        let dx = hit.position[0] - raw_pt[0];
        let dy = hit.position[1] - raw_pt[1];
        let dz = hit.position[2] - raw_pt[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist < best_dist {
            best_dist = dist;
            best_pos = hit.position;
            best_nrm = Some(normalize3(hit.normal));
        }
    };

    // 1. Outward from raw_pt (escapes straight out of a puffy lump to its outer skin).
    let o_out = [raw_pt[0] - dn[0] * eps, raw_pt[1] - dn[1] * eps, raw_pt[2] - dn[2] * eps];
    if let Some(h) = bvh.raycast(geom, o_out, dn, span) {
        consider(h);
    }
    // 2. Inward from raw_pt (lands on an indented/recessed surface).
    let o_in = [raw_pt[0] + dn[0] * eps, raw_pt[1] + dn[1] * eps, raw_pt[2] + dn[2] * eps];
    if let Some(h) = bvh.raycast(geom, o_in, neg_dn, span) {
        consider(h);
    }
    // 3. Outside-in from beyond the puff (catches outer skin even if raycast is single-sided).
    let o_far = [raw_pt[0] + dn[0] * span, raw_pt[1] + dn[1] * span, raw_pt[2] + dn[2] * span];
    if let Some(h) = bvh.raycast(geom, o_far, neg_dn, span * 2.0) {
        consider(h);
    }

    if best_nrm.is_some() && best_dist > brush_radius * 0.2 {
        (best_pos, best_nrm)
    } else {
        (raw_pt, best_nrm)
    }
}

#[cfg(test)]
mod symmetry_and_artifact_tests {
    use super::*;
    use crate::primitives::make_uv_sphere;

    #[test]
    fn sequential_paint_ribbons_never_mutate_prior_stroke_or_inject_seam_smears() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(256, 256);
        assert_eq!(stack.seam_blend_px, 0, "default seam_blend_px must be 0 so 3D strokes never smear");
        stack.add_fill_layer("Base", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0 | PbrChannelMask::HEIGHT.0),
            base_color: [0.9, 0.2, 0.9, 1.0],
            roughness: 0.3,
            height: 0.5,
            radius: 0.22,
            strength: 0.9,
            ..Default::default()
        };
        // Stroke 1 crosses the UV meridian seam at z = +1.0 / x = 0.0.
        let s1 = [[-0.25, 0.35, 0.90], [0.0, 0.35, 0.936], [0.25, 0.35, 0.90]];
        assert!(stack.paint_3d_material_ribbon(&mesh, paint_id, &s1, brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack.evaluate_dirty();
        let snap_after_s1 = stack.composite.base_color.data.clone();

        // Stroke 2 paints elsewhere on the sphere (bottom hemisphere).
        let s2 = [[-0.25, -0.65, 0.71], [0.0, -0.65, 0.76], [0.25, -0.65, 0.71]];
        assert!(stack.paint_3d_material_ribbon(&mesh, paint_id, &s2, brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack.evaluate_dirty();

        // Pixels from stroke 1 (top half of sphere, v > 0.65) must NOT morph or drift during stroke 2!
        let w = stack.width as usize;
        let h = stack.height as usize;
        let mut drifted = 0usize;
        for y in (h * 65 / 100)..h {
            for x in 0..w {
                let idx = y * w + x;
                let a = snap_after_s1[idx];
                let b = stack.composite.base_color.data[idx];
                if (a[0] - b[0]).abs() > 1e-4 || (a[1] - b[1]).abs() > 1e-4 || (a[2] - b[2]).abs() > 1e-4 {
                    drifted += 1;
                }
            }
        }
        assert_eq!(drifted, 0, "later paint ribbon must never drift or smear prior stroke pixels");
    }

    #[test]
    fn puffy_asymmetric_y_mirror_projects_cleanly_onto_outer_skin() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        // Puff the top hemisphere outward by +0.28 so raw Y-mirror from bottom sits deep inside the puff!
        for v in 0..mesh.geom.vertex_count() {
            if mesh.geom.py[v] > 0.1 {
                mesh.geom.px[v] *= 1.28;
                mesh.geom.py[v] *= 1.28;
                mesh.geom.pz[v] *= 1.28;
            }
        }
        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
        mesh.ray_bvh.invalidate();
        mesh.ensure_ray_bvh();

        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("Base", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.brush_front_face = Some([0.0, 0.0, 1.0]);
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.05, 0.05, 0.05, 1.0],
            radius: 0.08, // 3.5x smaller than the 0.28 puff offset!
            strength: 1.0,
            symmetry: SymmetryFlags::Y,
            ..Default::default()
        };
        // Paint on the bottom hemisphere at (0, -0.5, +0.866)
        let pts = [[0.0, -0.5, 0.866]];
        stack.paint_3d_material_ribbon(&mesh, paint_id, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false);
        stack.evaluate_dirty();

        // Top hemisphere (y > 0.55 * h) MUST receive crisp dark paint projected onto the puffy outer skin!
        let w = stack.width as usize;
        let h = stack.height as usize;
        let mut top_dark_px = 0usize;
        let mut min_top_r = 1.0f32;
        for y in (h * 55 / 100)..h {
            for x in 0..w {
                let r_val = stack.composite.base_color.data[y * w + x][0];
                if r_val < min_top_r { min_top_r = r_val; }
                if r_val < 0.25 { top_dark_px += 1; }
            }
        }
        assert!(top_dark_px >= 6 && min_top_r < 0.15, "puffy asymmetric top must receive full-strength mirrored stroke, got {top_dark_px} px, min_r={min_top_r}");
    }

    #[test]
    fn painting_single_channel_never_contaminates_other_channels() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(256, 256);
        // Distinct vibrant base fill: bright orange base color, metallic=0.15, roughness=0.72, height=0.5
        stack.add_fill_layer("Base", [0.85, 0.35, 0.12, 1.0], 0.15, 0.72, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.evaluate_full();
        let orig_bc = stack.composite.base_color.data.clone();
        let orig_mt = stack.composite.metallic.data.clone();
        let orig_rg = stack.composite.roughness.data.clone();
        let orig_ht = stack.composite.height.data.clone();

        // 1) Paint ONLY Height via 3D ribbon with black base_color — BaseColor/Metallic/Roughness MUST stay bit-exact!
        let ht_brush = MultiChannelBrush {
            channels: PbrChannelMask::HEIGHT,
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: 1.0,
            roughness: 0.0,
            height: 0.95,
            radius: 0.45,
            strength: 1.0,
            ..Default::default()
        };
        let hits = stack.paint_3d_material_ribbon(&mesh, paint_id, &[[0.0, 0.0, 1.0]], ht_brush, None, 1.0, [0.0; 3], 1, 1, false);
        assert!(hits > 0, "height-only ribbon must hit pixels");
        stack.evaluate_dirty();

        let ht_changed = stack.composite.height.data.iter().zip(orig_ht.iter()).filter(|(a, b)| (a[0] - b[0]).abs() > 0.1).count();
        assert!(ht_changed > 10, "height channel must change ({ht_changed} px)");

        let max_bc_err = stack.composite.base_color.data.iter().zip(orig_bc.iter()).map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())).fold(0.0f32, f32::max);
        let max_mt_err = stack.composite.metallic.data.iter().zip(orig_mt.iter()).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        let max_rg_err = stack.composite.roughness.data.iter().zip(orig_rg.iter()).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_bc_err < 1e-5, "height-only paint MUST NOT contaminate base color (err={max_bc_err})");
        assert!(max_mt_err < 1e-5, "height-only paint MUST NOT contaminate metallic (err={max_mt_err})");
        assert!(max_rg_err < 1e-5, "height-only paint MUST NOT contaminate roughness (err={max_rg_err})");

        // 2) Paint ONLY Roughness via 2D UDIM dab — BaseColor, Metallic, Height MUST stay identical!
        let prev_ht = stack.composite.height.data.clone();
        let rg_brush = MultiChannelBrush {
            channels: PbrChannelMask::ROUGHNESS,
            base_color: [0.0, 1.0, 0.0, 1.0],
            metallic: 0.9,
            roughness: 0.05,
            height: 0.1,
            radius: 0.15,
            strength: 1.0,
            ..Default::default()
        };
        assert!(stack.paint_2d_udim_dab(paint_id, 0.5, 0.5, rg_brush, 0.15, false, false, 0.0) > 0);
        stack.evaluate_dirty();

        let rg_changed = stack.composite.roughness.data.iter().zip(orig_rg.iter()).filter(|(a, b)| (a[0] - b[0]).abs() > 0.1).count();
        assert!(rg_changed > 10, "roughness-only 2D paint must change roughness");
        let max_bc_err2 = stack.composite.base_color.data.iter().zip(orig_bc.iter()).map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())).fold(0.0f32, f32::max);
        let max_ht_err2 = stack.composite.height.data.iter().zip(prev_ht.iter()).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_bc_err2 < 1e-5, "roughness-only 2D paint MUST NOT contaminate base color (err={max_bc_err2})");
        assert!(max_ht_err2 < 1e-5, "roughness-only 2D paint MUST NOT contaminate height (err={max_ht_err2})");

        // 3) Paint ONLY Emissive via 3D ribbon (even with a non-emissive material map) — Emissive MUST pack, BaseColor MUST NOT change!
        let mut dark_mat = PbrTextureSet::new(16, 16);
        dark_mat.emissive = Tex2D::new(16, 16, [0.0, 0.0, 0.0, 1.0]);
        let em_brush = MultiChannelBrush {
            channels: PbrChannelMask::EMISSIVE,
            base_color: [0.0, 0.0, 0.0, 1.0],
            emissive: [1.0, 0.4, 0.1],
            radius: 0.45,
            strength: 1.0,
            ..Default::default()
        };
        assert!(stack.paint_3d_material_ribbon(&mesh, paint_id, &[[0.0, 0.0, 1.0]], em_brush, Some(&dark_mat), 1.0, [0.0; 3], 1, 1, false) > 0);
        let cnt = (stack.width * stack.height) as usize;
        let mut p_base = vec![0u32; cnt];
        let mut p_aorm = vec![0u32; cnt];
        let mut p_nrm = vec![0u32; cnt];
        let mut p_em = vec![0u32; cnt];
        let mut p_rects = [[0u32; 4]; 64];
        let (rcnt, ch_mask) = stack.pack_dirty_pbr_tiles_argb_flipped(&mut p_base, &mut p_aorm, Some(&mut p_nrm), Some(&mut p_em), &mut p_rects, false);
        assert!(rcnt > 0 && (ch_mask & PACK_CH_EMISSIVE) != 0, "3D emissive ribbon must pack PACK_CH_EMISSIVE (rcnt={rcnt}, ch={ch_mask})");
        let bright_em = p_em.iter().filter(|&&px| ((px >> 16) & 0xFF) > 150).count();
        assert!(bright_em > 10, "3D emissive ribbon must produce bright emissive pixels (got {bright_em})");

        // 4) Force full re-evaluate (general blend_pbr_into path via extra layer) — STILL zero contamination!
        let _top = stack.add_paint_layer("TopEmpty");
        stack.evaluate_full();
        let max_bc_err3 = stack.composite.base_color.data.iter().zip(orig_bc.iter()).map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())).fold(0.0f32, f32::max);
        assert!(max_bc_err3 < 1e-5, "general blend_pbr_into MUST NOT contaminate base color (err={max_bc_err3})");
    }

    #[test]
    fn paint_3d_stencil_uses_brush_alpha_and_records_undo() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.evaluate_full();
        let before: Vec<[f32; 4]> = stack.composite.base_color.data.clone();

        // Set a solid 16x16 brush alpha so Stencil shares the Brush Alpha directly!
        stack.brush_alpha = Some(crate::sculpt_b5_ext::BrushTextureStamp::new(16, 16, vec![1.0f32; 256]));
        assert!(stack.begin_paint_stroke(paint_id));
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.1, 0.2, 0.9, 1.0],
            radius: 0.4,
            strength: 1.0,
            ..Default::default()
        };
        let hits = stack.paint_3d_stencil_dab(
            &mesh,
            paint_id,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.5,
            0.0,
            0,
            0,
            0,
            None,
            brush,
        );
        assert!(hits > 0, "stencil dab must paint pixels using shared brush alpha");
        assert!(stack.end_paint_stroke(), "stencil stroke must record an undo patch");
        stack.evaluate_dirty();
        let changed = stack.composite.base_color.data.iter().zip(before.iter()).filter(|(a, b)| (a[0] - b[0]).abs() > 0.05).count();
        assert!(changed > 0, "stencil stroke must alter composite base color");

        assert!(stack.undo(), "undo must revert stencil stroke");
        stack.evaluate_dirty();
        let max_diff = stack.composite.base_color.data.iter().zip(before.iter()).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "undo must completely restore pixels after stencil stroke (max_diff={max_diff})");
    }

    #[test]
    fn radial_paint_6_fold_hits_all_6_sectors() {
        let mut mesh = make_uv_sphere(1.0, 32, 20);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.brush_front_face = Some([0.0, 0.3, 0.95]);
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.1, 0.1, 0.9, 1.0],
            radius: 0.12,
            strength: 1.0,
            ..Default::default()
        };
        // Paint at equator (0, 0, 1) with 6-fold radial symmetry around Y!
        let pts = [[0.0, 0.0, 1.0]];
        stack.paint_3d_material_ribbon(&mesh, paint_id, &pts, brush, None, 1.0, [0.0; 3], 6, 1, false);
        stack.evaluate_dirty();

        // Check all 6 longitudinal 60-degree bands in UV space (u in [0..1]) got painted!
        let w = stack.width as usize;
        let h = stack.height as usize;
        let mut hit_sectors = 0;
        for sec in 0..6 {
            let x0 = sec * w / 6;
            let x1 = ((sec + 1) * w / 6).min(w);
            let mut found = false;
            for y in (h * 35 / 100)..(h * 65 / 100) {
                for x in x0..x1 {
                    if stack.composite.base_color.data[y * w + x][0] < 0.4 {
                        found = true;
                        break;
                    }
                }
                if found { break; }
            }
            if found { hit_sectors += 1; }
        }
        assert_eq!(hit_sectors, 6, "6-fold radial paint must hit all 6 sectors");
    }

    #[test]
    fn polygon_fill_3d_records_undo_and_restores_cleanly() {
        let mesh = make_uv_sphere(1.0, 16, 12);
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.evaluate_full();
        let before = stack.composite.base_color.data.clone();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.05, 0.1, 0.95, 1.0],
            ..Default::default()
        };
        assert!(stack.begin_paint_stroke(paint_id));
        let filled = stack.polygon_fill_3d(&mesh, paint_id, 42, PolygonFillMode::Face, false, brush, 1.0);
        assert!(filled > 0 && (filled as usize) < (128 * 128) / 4, "Face fill must only fill the clicked face, not the whole model (filled={filled})");
        assert!(stack.end_paint_stroke(), "polygon_fill_3d must record an atomic undo patch");
        stack.evaluate_dirty();

        let painted_px = stack.composite.base_color.data.iter().filter(|c| c[0] < 0.25 && c[2] > 0.7).count();
        assert!(painted_px > 0, "Filled face must appear in composited BaseColor");

        assert!(stack.undo(), "Undo must revert polygon_fill_3d");
        stack.evaluate_dirty();
        let diff_after_undo = stack.composite.base_color.data.iter().zip(before.iter())
            .filter(|(a, b)| (a[0] - b[0]).abs() > 0.02 || (a[2] - b[2]).abs() > 0.02)
            .count();
        assert_eq!(diff_after_undo, 0, "Undo must restore every filled texel cleanly");

        assert!(stack.redo(), "Redo must re-apply polygon_fill_3d");
        stack.evaluate_dirty();
        let painted_after_redo = stack.composite.base_color.data.iter().filter(|c| c[0] < 0.25 && c[2] > 0.7).count();
        assert_eq!(painted_after_redo, painted_px, "Redo must restore exact filled texels");
    }

    #[test]
    fn mask_auto_create_erase_and_undo_redo_work_cleanly() {
        let mut mesh = make_uv_sphere(1.0, 20, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Bottom", [0.9, 0.1, 0.1, 1.0], 0.0, 0.5, 0.5);
        let top_id = stack.add_fill_layer("Top", [0.1, 0.2, 0.9, 1.0], 0.0, 0.5, 0.5);
        stack.evaluate_full();
        assert!(!stack.layers.iter().find(|l| l.id == top_id).unwrap().mask.enabled);

        // Erasing mask (target=0) on unmasked layer must auto-create a FULL WHITE mask and punch a hole where painted.
        assert!(stack.begin_paint_stroke(top_id));
        let hits = stack.paint_mask_3d_ribbon(&mesh, top_id, &[[0.0, 0.0, 1.0]], 0.0, 0.3, 1.0, FalloffCurve::Smooth, SymmetryFlags::NONE);
        assert!(hits > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();
        assert!(stack.layers.iter().find(|l| l.id == top_id).unwrap().mask.enabled);
        let red_px = stack.composite.base_color.data.iter().filter(|c| c[0] > 0.6 && c[2] < 0.4).count();
        let blue_px = stack.composite.base_color.data.iter().filter(|c| c[2] > 0.6 && c[0] < 0.4).count();
        assert!(red_px > 0 && blue_px > red_px, "Erase mask must start full white (keep blue outside, reveal red inside): red={red_px}, blue={blue_px}");

        // Undo must remove the auto-created mask cleanly!
        assert!(stack.undo());
        stack.evaluate_dirty();
        assert!(!stack.layers.iter().find(|l| l.id == top_id).unwrap().mask.enabled);

        // Redo must restore the auto-created mask with the exact hole!
        assert!(stack.redo());
        stack.evaluate_dirty();
        assert!(stack.layers.iter().find(|l| l.id == top_id).unwrap().mask.enabled);
        let red_after_redo = stack.composite.base_color.data.iter().filter(|c| c[0] > 0.6 && c[2] < 0.4).count();
        assert_eq!(red_after_redo, red_px);

        // Second mask stroke (on existing mask) must also undo/redo cleanly!
        assert!(stack.begin_paint_stroke(top_id));
        let hits2 = stack.paint_mask_3d_ribbon(&mesh, top_id, &[[0.0, 1.0, 0.0]], 0.0, 0.3, 1.0, FalloffCurve::Smooth, SymmetryFlags::NONE);
        assert!(hits2 > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();
        let red_after_second = stack.composite.base_color.data.iter().filter(|c| c[0] > 0.6 && c[2] < 0.4).count();
        assert!(red_after_second > red_px);
        assert!(stack.undo());
        stack.evaluate_dirty();
        let red_after_undo2 = stack.composite.base_color.data.iter().filter(|c| c[0] > 0.6 && c[2] < 0.4).count();
        assert_eq!(red_after_undo2, red_px);
    }

    #[test]
    fn diagnose_smart_project_uv_seam_bleed() {
        let mut mesh = make_uv_sphere(1.0, 48, 32);
        mesh.uv_smart_project(0.95, 0.02);
        mesh.ensure_ray_bvh();
        let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap().to_vec();
        let tc = mesh.geom.tri_count();

        let sample_bilinear = |tex: &Tex2D, u: f32, v: f32| -> [f32; 4] {
            let fx = u.rem_euclid(1.0) * tex.width as f32 - 0.5;
            let fy = v.rem_euclid(1.0) * tex.height as f32 - 0.5;
            let x0 = (fx.floor() as i32).rem_euclid(tex.width as i32) as usize;
            let y0 = (fy.floor() as i32).rem_euclid(tex.height as i32) as usize;
            let x1 = (x0 + 1) % tex.width as usize;
            let y1 = (y0 + 1) % tex.height as usize;
            let tx = fx - fx.floor();
            let ty = fy - fy.floor();
            let c00 = tex.data[y0 * tex.width as usize + x0];
            let c10 = tex.data[y0 * tex.width as usize + x1];
            let c01 = tex.data[y1 * tex.width as usize + x0];
            let c11 = tex.data[y1 * tex.width as usize + x1];
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                let a = c00[k] + (c10[k] - c00[k]) * tx;
                let b = c01[k] + (c11[k] - c01[k]) * tx;
                out[k] = a + (b - a) * ty;
            }
            out
        };

        let check_all_tri_edges = |label: &str, stack: &MaterialLayerStack| {
            let mut max_lum = 0.0f32;
            let mut bad_samples = 0usize;
            for t in 0..tc {
                let tb = t * 3;
                let uvs = [corner_uvs[tb], corner_uvs[tb + 1], corner_uvs[tb + 2]];
                for e in 0..3 {
                    let a = uvs[e];
                    let b = uvs[(e + 1) % 3];
                    for s in 0..=4 {
                        let f = s as f32 * 0.25;
                        let u = a[0] + (b[0] - a[0]) * f;
                        let v = a[1] + (b[1] - a[1]) * f;
                        let c = sample_bilinear(&stack.composite.base_color, u, v);
                        let lum = (c[0] + c[1] + c[2]) / 3.0;
                        if lum > max_lum { max_lum = lum; }
                        if lum > 0.15 { bad_samples += 1; }
                    }
                }
            }
            eprintln!("[SEAM DIAG {label}] max_lum={max_lum:.4}, bad_samples={bad_samples}");
            (max_lum, bad_samples)
        };

        // Case A: Polygon fill whole mesh black
        let mut stack_a = MaterialLayerStack::new(512, 512);
        stack_a.add_fill_layer("Base", [0.75, 0.75, 0.75, 1.0], 0.0, 0.5, 0.5);
        let pid_a = stack_a.add_paint_layer("Paint");
        stack_a.evaluate_full();
        let black = MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [0.02, 0.02, 0.02, 1.0],
            radius: 3.0,
            strength: 1.0,
            falloff: FalloffCurve::Constant,
            ..Default::default()
        };
        stack_a.polygon_fill_3d(&mesh, pid_a, 0, PolygonFillMode::ConnectedMesh, false, black, 1.0);
        stack_a.evaluate_dirty();
        let (max_a, bad_a) = check_all_tri_edges("PolygonFill", &stack_a);

        // Case B: 3D Paint ribbon covering whole mesh black
        let mut stack_b = MaterialLayerStack::new(512, 512);
        stack_b.add_fill_layer("Base", [0.75, 0.75, 0.75, 1.0], 0.0, 0.5, 0.5);
        let pid_b = stack_b.add_paint_layer("Paint");
        stack_b.evaluate_full();
        stack_b.paint_3d_material_ribbon(&mesh, pid_b, &[[0.0, 0.0, 0.0]], black, None, 1.0, [0.0; 3], 1, 1, false);
        stack_b.evaluate_dirty();
        let (max_b, bad_b) = check_all_tri_edges("PaintRibbon-Full", &stack_b);

        // Case C: Realistic interactive multi-stroke paint (26 directions around sphere)
        let mut stack_c = MaterialLayerStack::new(512, 512);
        stack_c.add_fill_layer("Base", [0.75, 0.75, 0.75, 1.0], 0.0, 0.5, 0.5);
        let pid_c = stack_c.add_paint_layer("Paint");
        stack_c.evaluate_full();
        let soft_black = MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [0.02, 0.02, 0.02, 1.0],
            radius: 1.35,
            strength: 1.0,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        for ix in -1..=1 {
            for iy in -1..=1 {
                for iz in -1..=1 {
                    if ix == 0 && iy == 0 && iz == 0 { continue; }
                    let p = normalize3([ix as f32, iy as f32, iz as f32]);
                    stack_c.paint_3d_material_ribbon(&mesh, pid_c, &[p], soft_black, None, 1.0, [0.0; 3], 1, 1, false);
                    stack_c.evaluate_dirty();
                }
            }
        }
        let (max_c, bad_c) = check_all_tri_edges("PaintRibbon-MultiStroke", &stack_c);

        // Case D: Sub-pixel dense sculpted mesh (128x96 = 24,576 tris!) smart-projected + PolygonFill & PaintRibbon
        let mut dense = make_uv_sphere(1.0, 96, 64);
        dense.uv_smart_project(0.95, 0.02);
        dense.ensure_ray_bvh();
        let dense_uvs = dense.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).unwrap().to_vec();
        let mut stack_d = MaterialLayerStack::new(512, 512);
        stack_d.add_fill_layer("Base", [0.75, 0.75, 0.75, 1.0], 0.0, 0.5, 0.5);
        let pid_d = stack_d.add_paint_layer("Paint");
        stack_d.evaluate_full();
        stack_d.polygon_fill_3d(&dense, pid_d, 0, PolygonFillMode::ConnectedMesh, false, black, 1.0);
        stack_d.evaluate_dirty();
        let mut max_d = 0.0f32;
        for t in 0..dense.geom.tri_count() {
            let tb = t * 3;
            for e in 0..3 {
                let a = dense_uvs[tb + e];
                let b = dense_uvs[tb + (e + 1) % 3];
                let c = sample_bilinear(&stack_d.composite.base_color, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]));
                max_d = max_d.max((c[0] + c[1] + c[2]) / 3.0);
            }
        }
        eprintln!("[SEAM DIAG Dense-12K-PolygonFill] max_lum={max_d:.4}");

        assert!(max_a < 0.05 && bad_a == 0, "PolygonFill leaked grey UV seam! max_lum={max_a}, bad={bad_a}");
        assert!(max_b < 0.05 && bad_b == 0, "PaintRibbon-Full leaked grey UV seam! max_lum={max_b}, bad={bad_b}");
        assert!(max_c < 0.05 && bad_c == 0, "PaintRibbon-MultiStroke leaked grey UV seam! max_lum={max_c}, bad={bad_c}");
        assert!(max_d < 0.05, "Dense 12K sculpted mesh leaked grey UV seam! max_lum={max_d}");
    }

    #[test]
    fn bake_3mf_vertex_colors_and_all_paint_tools_have_zero_seams_or_fringes() {
        let mut mesh = make_uv_sphere(0.05, 32, 24); // Realistic 50 mm 3MF figurine scale!
        mesh.uv_smart_project(0.95, 0.02);
        mesh.ensure_ray_bvh();
        let vc = mesh.geom.vertex_count();
        // Assign crisp 2-tone 3MF vertex colors (orange top + blue bottom).
        let cols: Vec<[f32; 4]> = (0..vc)
            .map(|v| if mesh.geom.py[v] >= 0.0 { [0.95, 0.45, 0.1, 1.0] } else { [0.1, 0.35, 0.9, 1.0] })
            .collect();
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(cols));

        let mut stack = MaterialLayerStack::new(256, 256);
        stack.add_fill_layer("Base", [0.75, 0.75, 0.75, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        assert!(stack.bake_vertex_colors_to_layer(&mesh, paint_id), "3MF vertex colors must bake into Paint layer");
        stack.evaluate_dirty();

        let orange_px = stack.composite.base_color.data.iter().filter(|c| c[0] > 0.7 && c[2] < 0.1).count();
        let blue_px = stack.composite.base_color.data.iter().filter(|c| c[2] > 0.6 && c[0] < 0.1).count();
        assert!(orange_px > 500 && blue_px > 500, "Baked 3MF colors must preserve both zones (orange={orange_px}, blue={blue_px})");

        // Verify 2D paint with undo + zero dark premultiply fringe on empty layer!
        let mut stack2 = MaterialLayerStack::new(128, 128);
        stack2.add_fill_layer("White", [1.0, 1.0, 1.0, 1.0], 0.0, 0.5, 0.5);
        let pid2 = stack2.add_paint_layer("Paint");
        stack2.evaluate_full();
        let white_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [1.0, 1.0, 1.0, 1.0],
            strength: 0.4,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        assert!(stack2.begin_paint_stroke(pid2));
        assert!(stack2.paint_2d_udim_dab(pid2, 0.5, 0.5, white_brush, 0.2, false, false, 1.0) > 0);
        assert!(stack2.end_paint_stroke());
        stack2.evaluate_dirty();
        let min_white = stack2.composite.base_color.data.iter().map(|c| c[0].min(c[1]).min(c[2])).fold(1.0f32, f32::min);
        assert!(min_white > 0.99, "Soft 2D white brush over white fill must never create a dark premultiplication fringe (min={min_white})");
        assert!(stack2.undo(), "2D paint stroke must undo cleanly");
    }

    #[test]
    fn seam_blend_partner_tiles_stay_idempotent_with_fresh_gutters() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        mesh.uv_smart_project(0.95, 0.02);
        mesh.ensure_ray_bvh();

        let mut stack = MaterialLayerStack::new(256, 256);
        stack.seam_blend_px = 2;
        stack.add_fill_layer("Base", [0.8, 0.8, 0.8, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Paint");
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR.union(PbrChannelMask::HEIGHT),
            base_color: [0.05, 0.25, 0.85, 1.0],
            height: 0.85,
            radius: 0.35,
            strength: 0.8,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        // Repeatedly dab on a seam location using incremental `evaluate_dirty`!
        for _ in 0..4 {
            stack.paint_3d_material_ribbon(&mesh, pid, &[[0.7, 0.7, 0.0]], brush, None, 1.0, [0.0; 3], 1, 1, false);
            stack.evaluate_dirty();
        }
        let inc_bc = stack.composite.base_color.data.clone();
        let inc_nr = stack.composite.normal.data.clone();

        // Compare against a fresh full evaluation — must match with zero cumulative seam drift or stale gutters!
        stack.evaluate_full();
        let max_bc_diff = inc_bc
            .iter()
            .zip(stack.composite.base_color.data.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        let max_nr_diff = inc_nr
            .iter()
            .zip(stack.composite.normal.data.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_bc_diff < 1e-4, "Partner seam tiles & gutters drifted during incremental paint! max_bc_diff={max_bc_diff}");
        assert!(max_nr_diff < 1e-3, "Partner seam normal maps drifted during incremental paint! max_nr_diff={max_nr_diff}");
    }

    #[test]
    fn bake_corner_colors_preserves_sharp_3mf_triangle_boundaries() {
        let mut geom = GeometryStore::default();
        // Two triangles sharing edge (1, 2): tri 0 = (0,1,2), tri 1 = (1,3,2).
        geom.px = vec![0.0, 1.0, 0.0, 1.0];
        geom.py = vec![0.0, 0.0, 1.0, 1.0];
        geom.pz = vec![0.0, 0.0, 0.0, 0.0];
        geom.tri_indices = vec![0, 1, 2, 1, 3, 2];
        let mut mesh = Mesh::from_parts("Sharp3MF", geom, None);
        mesh.attrs.set_column(
            AttrDomain::Corner,
            semantic::UV0,
            AttrColumn::Vec2(vec![
                [0.1, 0.1], [0.9, 0.1], [0.1, 0.9],
                [0.9, 0.1], [0.9, 0.9], [0.1, 0.9],
            ]),
        );
        // Tri 0 pure red, Tri 1 pure blue — even though they share vertices 1 & 2!
        mesh.attrs.set_column(
            AttrDomain::Corner,
            semantic::COLOR0,
            AttrColumn::Vec4(vec![
                [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0],
            ]),
        );
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Imported");
        assert!(stack.bake_vertex_colors_to_layer(&mesh, pid));
        stack.evaluate_full();
        // Interior of tri 0 near (0.25, 0.25) must be pure red; interior of tri 1 near (0.75, 0.75) pure blue!
        let c0 = stack.composite.base_color.data[32 * 128 + 32];
        let c1 = stack.composite.base_color.data[96 * 128 + 96];
        assert!(c0[0] > 0.95 && c0[2] < 0.01, "Tri 0 must stay pure red without vertex-averaging bleed: {c0:?}");
        assert!(c1[2] > 0.95 && c1[0] < 0.01, "Tri 1 must stay pure blue without vertex-averaging bleed: {c1:?}");
    }

    #[test]
    fn paint_stack_lazy_channels_and_cow_structural_undo_stay_bounded() {
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.2, 0.2, 0.2, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Paint");
        stack.evaluate_full();

        // 1. Untouched normal/ao/emissive stay 0 bytes (lazy) on creation and non-emissive 2D paint.
        let non_em_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR.union(PbrChannelMask::ROUGHNESS),
            base_color: [0.9, 0.1, 0.2, 1.0],
            roughness: 0.25,
            strength: 1.0,
            ..Default::default()
        };
        assert!(stack.begin_paint_stroke(pid));
        assert!(stack.paint_2d_udim_dab(pid, 0.5, 0.5, non_em_brush, 0.1, false, false, 1.0) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();

        let (orig_ch_ptr, orig_pa_ptr) = {
            let layer = stack.get_layer_mut(pid).unwrap();
            layer.mask = MaskStack::white(128, 128);
            let MaterialLayerKind::Paint { channels, paint_alpha } = &layer.kind else {
                panic!("expected Paint layer");
            };
            assert_eq!(channels.normal.data.capacity(), 0, "untouched normal must stay unallocated");
            assert_eq!(channels.ao.data.capacity(), 0, "untouched ao must stay unallocated");
            assert_eq!(channels.emissive.data.capacity(), 0, "untouched emissive must stay unallocated");
            (std::sync::Arc::clone(channels), std::sync::Arc::clone(paint_alpha))
        };
        let orig_mask_ptr = std::sync::Arc::clone(
            stack.get_layer_mut(pid).unwrap().mask.bitmap.as_ref().unwrap(),
        );
        // Last undo patch must also omit prev_em when emissive was never allocated.
        assert!(stack.undo_stack.last().unwrap().prev_em.is_empty());

        // 2. Archive round-trip preserves lazy empty channels at 0 bytes.
        let archived = stack.to_archive();
        let restored = MaterialLayerStack::from_archive(&archived).unwrap();
        assert_eq!(restored.to_archive(), archived);
        if let MaterialLayerKind::Paint { channels, .. } = &restored.layers[1].kind {
            assert_eq!(channels.normal.data.capacity(), 0);
            assert_eq!(channels.ao.data.capacity(), 0);
            assert_eq!(channels.emissive.data.capacity(), 0);
        } else {
            panic!("expected Paint layer after restore");
        }

        // 3. Ten structural undo snapshots share Arcs in O(1) with 0 duplicated pixel buffers and stripped caches.
        for _ in 0..10 {
            stack.push_structural_undo_snapshot();
        }
        for patch in stack.undo_stack.iter().rev().take(10) {
            let (snap_layers, _) = patch.snapshot_layers.as_ref().expect("structural snapshot");
            for layer in snap_layers {
                assert!(layer.cached_mask.is_none());
                assert!(layer.cached_pbr.is_none());
            }
            let paint_snap = &snap_layers[1];
            assert!(std::sync::Arc::ptr_eq(
                paint_snap.mask.bitmap.as_ref().unwrap(),
                &orig_mask_ptr,
            ));
            let MaterialLayerKind::Paint { channels, paint_alpha } = &paint_snap.kind else {
                panic!("expected Paint layer in snapshot");
            };
            assert!(std::sync::Arc::ptr_eq(channels, &orig_ch_ptr));
            assert!(std::sync::Arc::ptr_eq(paint_alpha, &orig_pa_ptr));
        }

        // 4. Painting with EMISSIVE lazily allocates emissive only, detaches CoW cleanly, and undoes/redoes/archives.
        let em_brush = MultiChannelBrush {
            channels: PbrChannelMask::EMISSIVE,
            emissive: [0.0, 2.5, 0.5],
            strength: 1.0,
            ..Default::default()
        };
        assert!(stack.begin_paint_stroke(pid));
        assert!(stack.paint_2d_udim_dab(pid, 0.5, 0.5, em_brush, 0.08, false, false, 1.0) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();

        let center_idx = 64 * 128 + 64;
        assert!(stack.composite.emissive.data[center_idx][1] > 1.5, "emissive stroke must render");
        if let MaterialLayerKind::Paint { channels, .. } = &stack.layers[1].kind {
            assert_eq!(channels.normal.data.capacity(), 0, "normal stays lazy even after emissive paint");
            assert_eq!(channels.ao.data.capacity(), 0, "ao stays lazy even after emissive paint");
            assert_eq!(channels.emissive.data.len(), 128 * 128, "emissive materialized on demand");
            assert!(!std::sync::Arc::ptr_eq(channels, &orig_ch_ptr), "CoW detached live layer from undo snapshot");
        }
        assert_eq!(orig_ch_ptr.emissive.data.capacity(), 0, "undo snapshot stayed immutable");

        // Archive round-trip preserves painted emissive while keeping normal/ao lazy.
        let em_bytes = stack.to_archive();
        let em_restored = MaterialLayerStack::from_archive(&em_bytes).unwrap();
        if let MaterialLayerKind::Paint { channels, .. } = &em_restored.layers[1].kind {
            assert_eq!(channels.normal.data.capacity(), 0);
            assert_eq!(channels.ao.data.capacity(), 0);
            assert!(channels.emissive.data[center_idx][1] > 1.5);
        }

        assert!(stack.undo());
        stack.evaluate_dirty();
        assert!(stack.composite.emissive.data[center_idx][1] < 1e-4, "emissive undo must restore default");
        assert!(stack.redo());
        stack.evaluate_dirty();
        assert!(stack.composite.emissive.data[center_idx][1] > 1.5, "emissive redo must restore glow");
    }

    #[test]
    fn sparse_dirty_tiles_skip_bbox_fill_skip_flat_normals_and_avoid_interior_gutter_bloat() {
        let mut stack = MaterialLayerStack::new(1024, 1024);
        stack.add_fill_layer("Fill 0", [0.46, 0.48, 0.51, 1.0], 0.0, 0.48, 0.0);
        let pid = stack.add_paint_layer("Paint 1");
        stack.evaluate_full();
        stack.last_eval_tiles.clear();
        stack.last_eval_channels = 0;

        // Paint two tiny dabs in opposite corners (tiles (1,1) and (14,14)) with HEIGHT enabled at fill height (0.0):
        // 1. Must NOT fill the 14×14 = 196-tile bounding box between them.
        // 2. Must skip normal synthesis/packing because height did not change.
        let flat_brush = MultiChannelBrush {
            channels: PbrChannelMask(
                PbrChannelMask::BASE_COLOR.0
                    | PbrChannelMask::METALLIC.0
                    | PbrChannelMask::ROUGHNESS.0
                    | PbrChannelMask::HEIGHT.0,
            ),
            base_color: [0.85, 0.2, 0.4, 1.0],
            metallic: 0.25,
            roughness: 0.35,
            height: 0.0,
            strength: 1.0,
            ..Default::default()
        };
        assert!(stack.begin_paint_stroke(pid));
        assert!(stack.paint_2d_udim_dab(pid, 96.0 / 1024.0, 96.0 / 1024.0, flat_brush, 0.01, false, false, 1.0) > 0);
        assert!(stack.paint_2d_udim_dab(pid, 928.0 / 1024.0, 928.0 / 1024.0, flat_brush, 0.01, false, false, 1.0) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();

        let flat_tiles = stack.last_eval_tiles.dirty_count();
        assert_eq!(
            flat_tiles, 2,
            "sparse 2-corner flat dab must touch exactly 2 tiles (not 196 bbox tiles!), got {flat_tiles}"
        );
        assert_eq!(
            stack.last_eval_channels & PACK_CH_NORMAL,
            0,
            "flat height dab matching fill height must skip normal synthesis and packing"
        );

        // Now paint two tiny BUMPY dabs (height = 0.9) in opposite corners:
        // 1. Must trigger normal synthesis & PACK_CH_NORMAL.
        // 2. Must STILL stay strictly sparse (never bounding-box filled to 196 tiles!).
        // 3. Must match evaluate_full() bit-for-bit across the entire 1024×1024 composite!
        stack.last_eval_tiles.clear();
        stack.last_eval_channels = 0;
        let bump_brush = MultiChannelBrush {
            height: 0.9,
            ..flat_brush
        };
        assert!(stack.begin_paint_stroke(pid));
        assert!(stack.paint_2d_udim_dab(pid, 96.0 / 1024.0, 96.0 / 1024.0, bump_brush, 0.01, false, false, 1.0) > 0);
        assert!(stack.paint_2d_udim_dab(pid, 928.0 / 1024.0, 928.0 / 1024.0, bump_brush, 0.01, false, false, 1.0) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();

        let bump_tiles = stack.last_eval_tiles.dirty_count();
        assert!(
            bump_tiles <= 18,
            "sparse 2-corner bumpy dab must stay local (<= 18 tiles, never 196 bbox tiles!), got {bump_tiles}"
        );
        assert_ne!(
            stack.last_eval_channels & PACK_CH_NORMAL,
            0,
            "bumpy height dab must synthesize and pack normals"
        );
        let inc_bc = stack.composite.base_color.data.clone();
        let inc_nr = stack.composite.normal.data.clone();
        stack.evaluate_full();
        for (i, (a, b)) in inc_bc.iter().zip(stack.composite.base_color.data.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    (a[c] - b[c]).abs() <= 1e-5,
                    "base_color mismatch at px {i} ch {c}: inc={} full={}",
                    a[c],
                    b[c]
                );
            }
        }
        for (i, (a, b)) in inc_nr.iter().zip(stack.composite.normal.data.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    (a[c] - b[c]).abs() <= 1e-5,
                    "normal mismatch at px {i} ch {c}: inc={} full={}",
                    a[c],
                    b[c]
                );
            }
        }
    }

    #[test]
    fn highpoly_to_lowpoly_bake_produces_all_maps_and_flips_directx_green() {
        let mut low = crate::primitives::make_icosphere(1.0, 2);
        low.uv_smart_project(0.65, 0.02);
        low.geom.ensure_adjacency();
        low.geom.recompute_aabb();
        low.ensure_ray_bvh();

        let mut high = crate::primitives::make_icosphere(1.0, 4);
        // Sculpt deterministic ridge ripples onto high-poly so its surface normals deviate from low-poly!
        for i in 0..high.geom.vertex_count() {
            let x = high.geom.px[i];
            let y = high.geom.py[i];
            let z = high.geom.pz[i];
            let bump = 1.0 + 0.08 * (x * 8.0).sin() * (y * 8.0).cos();
            high.geom.px[i] = x * bump;
            high.geom.py[i] = y * bump;
            high.geom.pz[i] = z * bump;
        }
        high.geom.recompute_normals_full();
        high.geom.recompute_aabb();
        high.ensure_ray_bvh();

        let maps_gl = bake_from_highpoly_udim(
            &low,
            Some((&high.geom, &high.ray_bvh)),
            64,
            64,
            1,
            1,
            0.25,
            8,
            4,
            BAKE_MAP_ALL,
            false,
        );
        assert_eq!(maps_gl.len(), 8, "Expected all 8 baked maps (TangentNormal + 7 mesh maps)");
        let tn_gl = maps_gl.get(&MeshMapKind::TangentNormal).expect("Missing TangentNormal");
        let non_flat = tn_gl
            .data
            .iter()
            .filter(|px| (px[0] - 0.5).abs() > 0.04 || (px[1] - 0.5).abs() > 0.04)
            .count();
        assert!(non_flat > 200, "High-poly ridges must produce detailed non-flat tangent normals, got {non_flat}");

        let maps_dx = bake_from_highpoly_udim(
            &low,
            Some((&high.geom, &high.ray_bvh)),
            64,
            64,
            1,
            1,
            0.25,
            8,
            4,
            BAKE_MAP_TANGENT_NORMAL,
            true,
        );
        assert_eq!(maps_dx.len(), 1, "Mask filter must bake only TangentNormal");
        let tn_dx = maps_dx.get(&MeshMapKind::TangentNormal).expect("Missing DX TangentNormal");
        let flipped_ok = tn_gl
            .data
            .iter()
            .zip(tn_dx.data.iter())
            .filter(|(a, _)| (a[1] - 0.5).abs() > 0.05)
            .all(|(a, b)| ((a[1] + b[1]) - 1.0).abs() < 0.02);
        assert!(flipped_ok, "DirectX flip_green must invert tangent normal green channel around 0.5");

        // Verify MaterialLayerStack composites baked TangentNormal + AO straight into live PBR output!
        let mut stack = MaterialLayerStack::new(64, 64);
        stack.set_mesh_maps(maps_gl);
        stack.evaluate_full();
        let live_non_flat = stack
            .composite
            .normal
            .data
            .iter()
            .filter(|px| (px[0] - 0.5).abs() > 0.04 || (px[1] - 0.5).abs() > 0.04)
            .count();
        assert!(live_non_flat > 200, "Composite normal must carry baked high-poly TangentNormal");
    }

    #[test]
    fn paint_depth_clone_stencil_groups_anchor_and_mtlx_import() {
        let mut mesh = crate::primitives::make_grid(2.0, 2.0, 4, 4);
        mesh.uv_smart_project(0.95, 0.02);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(64, 64);

        // 1. Base fill + Paint layer + Clone Stamp + 2D Stencil projection
        let base_id = stack.add_fill_layer("Base", [0.1, 0.2, 0.8, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        let stencil_brush = MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [0.95, 0.2, 0.1, 1.0],
            metallic: 0.9,
            roughness: 0.2,
            height: 0.9,
            emissive: [0.0; 3],
            radius: 0.6,
            strength: 1.0,
            falloff: FalloffCurve::Constant,
            symmetry: SymmetryFlags::NONE,
            front_face_normal: None,
            front_face_min_dot: 0.0,
        };
        let stencil_hits = stack.paint_3d_stencil_dab(
            &mesh, paint_id, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
            1.0, 0.0, 0, 0, 0, None, stencil_brush,
        );
        assert!(stencil_hits > 0, "2D stencil dab must stamp pixels onto mesh");

        let clone_hits = stack.paint_3d_clone_dab(
            &mesh, paint_id, [-0.5, 0.0, 0.0], [0.5, 0.0, 0.0],
            0.35, 1.0, FalloffCurve::Smooth, SymmetryFlags::NONE, [0.0; 3], 1, 1,
        );
        assert!(clone_hits > 0, "Clone stamp dab must transfer PBR pixels");

        // 2. Nested Layer Groups + Move into/out of group + Flattened listing
        let group_id = stack.add_group_layer("Folder", Vec::new(), true);
        assert!(stack.move_layer_into_group(paint_id, group_id));
        assert!(!stack.move_layer_into_group(group_id, group_id));
        assert_eq!(stack.flat_layer_count(), 3);
        let (child, depth, parent) = stack.flat_layer_at(2).expect("Nested child");
        assert_eq!(child.id, paint_id);
        assert_eq!(depth, 1);
        assert_eq!(parent, group_id);

        // 3. Anchor Point reference mask
        stack.get_layer_mut(base_id).unwrap().anchor_name = Some("BaseAnchor".into());
        stack.get_layer_mut(paint_id).unwrap().mask.push_effect(
            MaskEffectOp::AnchorRef {
                anchor_name: "BaseAnchor".into(),
                channel: AnchorChannel::BaseColor,
                levels_lo: 0.0,
                levels_hi: 1.0,
                invert: false,
            },
            LayerBlendMode::Normal,
            1.0,
        );
        stack.evaluate_full();

        // 4. MaterialX .mtlx import
        let mtlx = crate::io_scene::export_openpbr_materialx(&crate::io_scene::OpenPbrMaterialDesc {
            name: "ImportedGold".into(),
            base_color: [0.95, 0.78, 0.25],
            base_metalness: 1.0,
            specular_roughness: 0.18,
            ..Default::default()
        });
        let imported_id = stack.import_openpbr_materialx_layer(&mtlx).expect("MaterialX import");
        assert_eq!(stack.flat_layer_count(), 4);
        assert_eq!(stack.get_layer_mut(imported_id).unwrap().name, "ImportedGold");
    }

    #[test]
    fn height_paint_at_2k_synthesizes_crisp_normals_packs_aorm_alpha_and_custom_channel_packs() {
        let mut mesh = make_uv_sphere(1.0, 32, 24);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(2048, 2048);
        let fill_id = stack.add_fill_layer("Base", [0.5, 0.5, 0.5, 1.0], 0.0, 0.45, 0.5);
        let paint_id = stack.add_paint_layer("Paint");
        stack.register_custom_channel("Wear", [0.1, 0.1, 0.1, 1.0], ColorDepth::default(), ColorSpace::default(), false);
        assert!(stack.set_fill_custom_channel(fill_id, "Wear", [0.75, 0.75, 0.75, 1.0]));
        stack.evaluate_full();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::HEIGHT,
            height: 1.0,
            radius: 0.25,
            strength: 1.0,
            falloff: FalloffCurve::Smooth,
            ..Default::default()
        };
        let pts = [[0.0, 0.0, 1.0]];
        assert!(stack.paint_3d_material_ribbon(&mesh, paint_id, &pts, brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);

        let count = 2048 * 2048;
        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut nrm = vec![0u32; count];
        let mut em = vec![0u32; count];
        let mut rects = [[0u32; 4]; 64];
        let (rcnt, ch_mask) = stack.pack_dirty_pbr_tiles_argb_flipped(
            &mut base,
            &mut aorm,
            Some(&mut nrm),
            Some(&mut em),
            &mut rects,
            false,
        );
        assert!(rcnt > 0, "height paint at 2K must produce dirty tile rects");
        assert_ne!(ch_mask & PACK_CH_NORMAL, 0, "height paint must trigger normal pack");
        assert_ne!(ch_mask & PACK_CH_AORM, 0, "height paint must update aorm alpha height channel");

        let mut max_nrm_dev = 0.0f32;
        let mut max_ht_alpha = 0u32;
        let mut min_ht_alpha = 255u32;
        for &[rx, ry, rw, rh] in &rects[..rcnt as usize] {
            for y in ry..(ry + rh) {
                let row = y as usize * 2048;
                for x in rx..(rx + rw) {
                    let i = row + x as usize;
                    let np = nrm[i];
                    let nx = ((np >> 16) & 0xFF) as f32 / 255.0;
                    let ny = ((np >> 8) & 0xFF) as f32 / 255.0;
                    max_nrm_dev = max_nrm_dev.max((nx - 0.5).abs()).max((ny - 0.5).abs());
                    let ha = (aorm[i] >> 24) & 0xFF;
                    max_ht_alpha = max_ht_alpha.max(ha);
                    min_ht_alpha = min_ht_alpha.min(ha);
                }
            }
        }
        assert!(
            max_nrm_dev >= 0.18,
            "2K height stroke must synthesize crisp normal slope (max_nrm_dev={max_nrm_dev})"
        );
        assert!(max_ht_alpha >= 230 && min_ht_alpha <= 135, "aorm.a must hold height range 0.5..1.0 (got {min_ht_alpha}..{max_ht_alpha})");

        let mut custom_buf = vec![0u32; count];
        assert!(stack.pack_custom_channel_argb_flipped("wear", &mut custom_buf));
        let cr = (custom_buf[0] >> 16) & 0xFF;
        assert!((cr as i32 - 191).abs() <= 2, "custom channel Wear=0.75 must pack to ~191 (got {cr})");
    }

    #[test]
    fn mega_mesh_uv_smart_project_and_vertex_color_bake_stays_bounded_and_preserves_colors() {
        let mut mesh = crate::primitives::make_icosphere(1.0, 7);
        assert!(mesh.geom.tri_count() >= 120_000, "expected >=120k tris, got {}", mesh.geom.tri_count());
        let vc = mesh.geom.vertex_count();
        let mut cols = vec![[1.0f32, 1.0, 1.0, 1.0]; vc];
        for v in 0..vc {
            cols[v] = if mesh.geom.px[v] >= 0.0 {
                [0.95, 0.12, 0.10, 1.0]
            } else {
                [0.10, 0.25, 0.95, 1.0]
            };
        }
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, crate::attr::AttrColumn::Vec4(cols));
        let islands = mesh.uv_smart_project(0.95, 0.02);
        assert!((1..=128).contains(&islands), "mega-mesh smart UV must avoid shattering into thousands of shards (got {islands})");

        let mut stack = MaterialLayerStack::new(512, 512);
        stack.add_fill_layer("Base", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Paint");
        assert!(stack.bake_vertex_colors_to_layer(&mesh, pid));
        stack.evaluate_full();

        let mut red_px = 0usize;
        let mut blue_px = 0usize;
        for px in &stack.composite.base_color.data {
            if px[0] > 0.5 && px[2] < 0.15 {
                red_px += 1;
            }
            if px[2] > 0.5 && px[0] < 0.15 {
                blue_px += 1;
            }
        }
        assert!(red_px > 5_000 && blue_px > 5_000, "baked colors must keep high atlas coverage (red={red_px}, blue={blue_px})");
    }

    #[test]
    fn reproject_strokes_udim_undo_redo_restores_pixels_and_dims() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.set_mode(crate::scene::MeshMode::Edit);
        mesh.uv_auto_seams(60.0);
        mesh.uv_unwrap_slim(6, 0.02);

        let mut stack = MaterialLayerStack::new_udim(64, 64, 1, 1);
        stack.add_fill_layer("Base", [0.2, 0.2, 0.2, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Paint");
        stack.sync_uv_gutter(&mesh);

        // Paint a bright red 3D stroke on the +Z face so it is recorded in `recorded_strokes`.
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.95, 0.05, 0.05, 1.0],
            radius: 0.65,
            strength: 1.0,
            ..Default::default()
        };
        stack.begin_paint_stroke(pid);
        stack.paint_3d_material_ribbon(
            &mesh,
            pid,
            &[[0.0, 0.0, 1.0], [0.25, 0.1, 1.0]],
            brush,
            None,
            1.0,
            [0.0; 3],
            1,
            0,
            false,
        );
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();
        let before_pixels = stack.composite.base_color.data.clone();
        let before_red = before_pixels.iter().filter(|p| p[0] > 0.7 && p[2] < 0.2).count();
        assert!(before_red > 10, "expected red stroke before UV change, got {before_red}");

        // Push structural snapshot (including dimensions & UDIM grid), change UVs to 2x1 UDIM, and reproject!
        stack.push_structural_undo_snapshot();
        mesh.uv_pack_udim(2, 0.02);
        let replayed = stack.reproject_strokes(&mut mesh, 64, 64, 2, 1);
        assert!(replayed > 0, "reproject_strokes must replay recorded 3D dabs");
        assert_eq!((stack.width, stack.height, stack.udim_cols, stack.udim_rows), (128, 64, 2, 1));
        assert_eq!(stack.composite.base_color.data.len(), 128 * 64);
        let after_pixels = stack.composite.base_color.data.clone();
        let after_red = after_pixels.iter().filter(|p| p[0] > 0.7 && p[2] < 0.2).count();
        assert!(after_red > 10, "expected reprojected red stroke on 2x1 UDIM, got {after_red}");

        // Undo must restore exact 1x1 (64x64) dims, dirty_tiles, composite, AND pixels!
        assert!(stack.undo(), "undo must succeed after push_structural_undo_snapshot + reproject_strokes");
        stack.evaluate_dirty();
        assert_eq!((stack.width, stack.height, stack.udim_cols, stack.udim_rows), (64, 64, 1, 1));
        assert_eq!(stack.composite.base_color.data.len(), 64 * 64);
        assert_eq!(stack.composite.base_color.data, before_pixels, "undo must restore exact pre-reproject pixels");

        // Redo must restore exact 2x1 (128x64) dims, dirty_tiles, composite, AND reprojected pixels!
        assert!(stack.redo(), "redo must succeed after undoing reproject_strokes");
        stack.evaluate_dirty();
        assert_eq!((stack.width, stack.height, stack.udim_cols, stack.udim_rows), (128, 64, 2, 1));
        assert_eq!(stack.composite.base_color.data.len(), 128 * 64);
        assert_eq!(stack.composite.base_color.data, after_pixels, "redo must restore exact reprojected pixels");
    }

    #[test]
    fn height_only_paint_leaves_base_color_bit_exact_and_fill_height_applies_immediately() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();

        // 1) Neutral height baseline works cleanly even with NO fill layer.
        let mut no_fill = MaterialLayerStack::new(128, 128);
        let pl0 = no_fill.add_paint_layer("PaintOnly");
        no_fill.evaluate_full();
        for px in &no_fill.composite.height.data {
            assert_eq!(px[0], 0.5, "neutral height baseline without fill layer must be 0.5");
        }
        let orig_bc_nofill: Vec<[u32; 4]> = no_fill.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();
        let ht_brush = MultiChannelBrush {
            channels: PbrChannelMask::HEIGHT,
            base_color: [0.0, 0.0, 0.0, 1.0],
            metallic: 1.0,
            roughness: 0.0,
            height: 0.95,
            radius: 0.4,
            strength: 1.0,
            ..Default::default()
        };
        assert!(no_fill.paint_3d_material_ribbon(&mesh, pl0, &[[0.0, 0.0, 1.0]], ht_brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        no_fill.evaluate_dirty();
        assert!(no_fill.paint_3d_dab(&mesh, pl0, [0.0, 1.0, 0.0], ht_brush) > 0);
        no_fill.evaluate_dirty();
        assert!(no_fill.paint_2d_udim_dab(pl0, 0.25, 0.25, ht_brush, 0.1, false, false, 0.0) > 0);
        no_fill.evaluate_dirty();
        assert!(no_fill.paint_2d_dab(pl0, 0.75, 0.75, ht_brush, 0.1, false) > 0);
        no_fill.evaluate_dirty();
        let after_bc_nofill: Vec<[u32; 4]> = no_fill.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();
        assert_eq!(orig_bc_nofill, after_bc_nofill, "Height-only painting across all 3D/2D paths MUST leave BaseColor bit-exact unchanged");

        // 2) Fill layer height=0.0 (sunken) and height=0.5 (neutral) apply immediately on creation & update.
        let mut fill_stack = MaterialLayerStack::new(64, 64);
        let fl = fill_stack.add_fill_layer("Fill", [0.4, 0.5, 0.6, 1.0], 0.0, 0.5, 0.0);
        fill_stack.evaluate_dirty();
        assert_eq!(fill_stack.composite.height.data[0][0], 0.0, "Fill height=0.0 must apply immediately");
        assert!(fill_stack.set_fill_values(fl, [0.4, 0.5, 0.6, 1.0], 0.0, 0.5, 0.5, [0.0; 3]));
        fill_stack.evaluate_dirty();
        assert_eq!(fill_stack.composite.height.data[0][0], 0.5, "Fill height=0.5 must apply immediately");
    }

    #[test]
    fn emissive_3d_and_2d_paint_keep_unpainted_transparent_and_separate_strokes_undo_individually() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.2, 0.3, 0.4, 1.0], 0.0, 0.5, 0.5);
        let pl = stack.add_paint_layer("Paint");
        stack.evaluate_full();
        let orig_bc: Vec<[u32; 4]> = stack.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();

        let em_brush = MultiChannelBrush {
            channels: PbrChannelMask::EMISSIVE,
            emissive: [2.0, 0.8, 0.2],
            radius: 0.35,
            strength: 1.0,
            ..Default::default()
        };
        // Stroke 1: 3D Emissive
        assert!(stack.begin_paint_stroke(pl));
        assert!(stack.paint_3d_material_ribbon(&mesh, pl, &[[0.0, 0.0, 1.0]], em_brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();
        let after_s1_em = stack.composite.emissive.data.clone();
        assert!(after_s1_em.iter().any(|p| p[0] > 0.5), "3D emissive stroke must write emissive");

        // Stroke 2: 2D Emissive at separate UV corner
        assert!(stack.begin_paint_stroke(pl));
        assert!(stack.paint_2d_udim_dab(pl, 0.15, 0.15, em_brush, 0.08, false, false, 0.0) > 0);
        assert!(stack.end_paint_stroke());
        stack.evaluate_dirty();
        let after_s2_em = stack.composite.emissive.data.clone();
        assert_ne!(after_s2_em, after_s1_em, "2D emissive stroke must add emissive");

        // BaseColor must stay bit-exact untouched by both 3D & 2D emissive strokes.
        let cur_bc: Vec<[u32; 4]> = stack.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();
        assert_eq!(orig_bc, cur_bc, "Emissive-only strokes must leave BaseColor bit-exact unchanged");

        // Unpainted corner pixel on Paint layer must still have emissive alpha == 0.0 (never DEFAULT_EMISSIVE 1.0!).
        if let MaterialLayerKind::Paint { channels, .. } = &stack.layers[1].kind {
            assert_eq!(channels.emissive.data[128 * 127 + 127][3], 0.0, "Unpainted emissive texel must stay transparent (alpha=0)");
        }

        // Separate strokes MUST undo one stroke at a time!
        assert!(stack.undo());
        stack.evaluate_dirty();
        assert_eq!(stack.composite.emissive.data, after_s1_em, "First undo must revert ONLY stroke 2");
        assert!(stack.undo());
        stack.evaluate_dirty();
        assert!(stack.composite.emissive.data.iter().all(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0), "Second undo must revert stroke 1");
    }

    #[test]
    fn custom_channel_3d_and_2d_paint_packs_cleanly_without_contaminating_pbr() {
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 24, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.6, 0.3, 0.2, 1.0], 0.1, 0.4, 0.5);
        let pl = stack.add_paint_layer("Paint");
        stack.register_custom_channel("WearMask", [0.0, 0.0, 0.0, 1.0], ColorDepth::U8Linear, ColorSpace::LinearSrgb, false);
        stack.evaluate_full();
        let orig_bc: Vec<[u32; 4]> = stack.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();

        assert!(stack.paint_custom_3d_dab(&mesh, pl, "WearMask", [0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], 0.35, 1.0, FalloffCurve::Smooth, SymmetryFlags::NONE) > 0);
        assert!(stack.paint_custom_2d_udim_dab(pl, "WearMask", 0.15, 0.15, [0.8, 0.8, 0.8, 1.0], 0.08, 1.0, FalloffCurve::Smooth, false) > 0);
        stack.evaluate_dirty();

        let after_bc: Vec<[u32; 4]> = stack.composite.base_color.data.iter().map(|p| p.map(f32::to_bits)).collect();
        assert_eq!(orig_bc, after_bc, "Custom channel painting must leave BaseColor bit-exact unchanged");

        let mut packed = vec![0u32; 128 * 128];
        assert!(stack.pack_custom_channel_argb_flipped("WearMask", &mut packed));
        let lit_px = packed.iter().filter(|&&argb| ((argb >> 16) & 0xFF) > 120).count();
        assert!(lit_px > 20, "Packed custom channel must reflect 3D + 2D strokes (lit_px={lit_px})");
    }

    #[test]
    fn multi_island_paint_dab_uses_sparse_dirty_tiles_and_sparse_undo() {
        // Two 3D triangles meeting at origin whose UV islands sit at opposite corners of a 1024x1024 atlas:
        // a single 3D dab touching both MUST mark only ~2 sparse 64x64 tiles (not all 256!) and store a
        // sparse undo patch that round-trips bit-exact through undo() + redo().
        let mut mesh = Mesh::from_triangles(
            "MultiIsland",
            &[
                0.0, 0.0, 0.0,
                0.1, 0.0, 0.0,
                0.0, 0.1, 0.0,
                -0.1, 0.0, 0.0,
                0.0, -0.1, 0.0,
            ],
            &[0, 1, 2, 0, 3, 4],
        );
        mesh.attrs.set_column(
            AttrDomain::Corner,
            semantic::UV0,
            AttrColumn::Vec2(vec![
                [0.01, 0.01], [0.04, 0.01], [0.01, 0.04],
                [0.95, 0.95], [0.98, 0.95], [0.95, 0.98],
            ]),
        );
        mesh.ensure_ray_bvh();

        let mut stack = MaterialLayerStack::new(1024, 1024);
        stack.add_fill_layer("Base", [0.2, 0.3, 0.4, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Paint");
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();
        let before = stack.composite.base_color.data.clone();

        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.9, 0.1, 0.2, 1.0],
            radius: 0.08,
            strength: 1.0,
            falloff: FalloffCurve::Constant,
            ..Default::default()
        };
        let hits = stack.paint_3d_dab_ex(&mesh, pid, [0.0, 0.0, 0.0], brush, PainterTool::Brush, None, [0.0, 0.0], true);
        assert!(hits > 10, "Dab must paint pixels on both UV islands");
        assert!(
            stack.dirty_tile_count() <= 8,
            "Multi-island dab must dirty ONLY touched tiles, not bounding-box atlas (got {} tiles)",
            stack.dirty_tile_count()
        );
        let patch = stack.undo_stack.last().expect("undo patch recorded");
        assert!(!patch.sparse_entries.is_empty(), "Multi-island undo patch must use sparse storage");
        assert!(patch.prev_bc.is_empty(), "Sparse undo patch must not allocate dense bounding rect");
        stack.evaluate_dirty();

        let after = stack.composite.base_color.data.clone();
        assert_ne!(after, before);
        let sampled = stack.sample_pbr_at_world(&mesh, [0.02, 0.02, 0.0]).expect("eyedropper hit");
        assert!(sampled[0] > 0.8 && sampled[1] < 0.2, "BVH eyedropper must sample painted red: {sampled:?}");

        assert!(stack.undo());
        assert!(stack.dirty_tile_count() <= 8, "Sparse undo must dirty only touched tiles");
        stack.evaluate_dirty();
        let max_undo_diff = stack
            .composite
            .base_color
            .data
            .iter()
            .zip(before.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_undo_diff <= 1e-5, "Sparse undo must restore exact pixels (max_diff={max_undo_diff})");

        assert!(stack.redo());
        assert!(stack.dirty_tile_count() <= 8, "Sparse redo must dirty only touched tiles");
        stack.evaluate_dirty();
        let max_redo_diff = stack
            .composite
            .base_color
            .data
            .iter()
            .zip(after.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_redo_diff <= 1e-5, "Sparse redo must restore exact painted pixels (max_diff={max_redo_diff})");
    }

    #[test]
    fn fill_layer_with_maps_preserves_imported_ao_and_normal() {
        let mut stack = MaterialLayerStack::new(16, 16);
        let fill_id = stack.add_fill_layer("Imported Material", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        let mut maps = PbrTextureSet::new(16, 16);
        maps.base_color = Tex2D::new(16, 16, [0.25, 0.5, 0.75, 1.0]);
        maps.ao = Tex2D::new_gray(16, 16, 0.35);
        maps.normal = Tex2D::new(16, 16, [0.72, 0.28, 0.90, 1.0]);
        assert!(stack.set_fill_pbr_maps(fill_id, Some(maps)));
        stack.evaluate_full();

        let ao_px = stack.composite.ao.data[8 * 16 + 8];
        let nr_px = stack.composite.normal.data[8 * 16 + 8];
        assert!((ao_px[0] - 0.35).abs() < 0.02, "Fill layer with maps must preserve AO (got {ao_px:?})");
        assert!(
            (nr_px[0] - 0.72).abs() < 0.05 && (nr_px[1] - 0.28).abs() < 0.05,
            "Fill layer with maps must preserve Normal map (got {nr_px:?})"
        );
    }

    #[test]
    fn brush_material_stamp_matches_reference_triplanar_and_anchor_sampling() {
        let mut pbr = PbrTextureSet::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let idx = (y * 64 + x) as usize;
                let fx = x as f32 / 64.0;
                let fy = y as f32 / 64.0;
                // Smooth brushed-copper-like anisotropic pattern
                let streak = 0.5 + 0.35 * (fy * std::f32::consts::TAU * 6.0).sin() + 0.1 * (fx * std::f32::consts::TAU).cos();
                pbr.base_color.data[idx] = [
                    (0.72 + 0.20 * streak).clamp(0.0, 1.0),
                    (0.36 + 0.15 * fx).clamp(0.0, 1.0),
                    (0.22 + 0.12 * fy).clamp(0.0, 1.0),
                    1.0,
                ];
                let mt = (0.85 + 0.12 * streak).clamp(0.0, 1.0);
                let rg = (0.20 + 0.25 * (1.0 - streak)).clamp(0.0, 1.0);
                let ht = (0.40 + 0.30 * streak).clamp(0.0, 1.0);
                pbr.metallic.data[idx] = [mt, mt, mt, 1.0];
                pbr.roughness.data[idx] = [rg, rg, rg, 1.0];
                pbr.height.data[idx] = [ht, ht, ht, 1.0];
            }
        }
        let stamp_no_em = BrushMaterialStamp::from_pbr(pbr.clone());
        assert!(!stamp_no_em.has_emissive);
        assert!(stamp_no_em.emissive.is_empty());

        let anchor = init_anchor_frame([0.1, -0.2, 0.3], [0.2, 0.9, 0.4]);
        let test_positions = [
            [0.0, 0.0, 0.0],
            [0.37, -0.51, 0.83],
            [-1.25, 0.64, -0.19],
            [2.13, -1.77, 0.42],
        ];
        let test_normals = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.99, 0.12, 0.08],
            [0.577, 0.577, 0.577],
            [-0.707, 0.707, 0.0],
            [0.25, 0.95, 0.18],
        ];
        let mut max_anchor_diff = 0.0f32;
        let mut max_tri_diff = 0.0f32;
        for &pos in &test_positions {
            let (rbc, rmt, rrg, rht, rem) = sample_pbr_stroke_anchor(&pbr, pos, anchor, 1.3);
            let (ss, sem) = stamp_no_em.sample_stroke_anchor(pos, anchor, 1.3, true);
            for d in [
                (rbc[0] - ss[0]).abs(),
                (rbc[1] - ss[1]).abs(),
                (rbc[2] - ss[2]).abs(),
                (rmt - ss[3]).abs(),
                (rrg - ss[4]).abs(),
                (rht - ss[5]).abs(),
                (rem[0] - sem[0]).abs(),
                (rem[1] - sem[1]).abs(),
                (rem[2] - sem[2]).abs(),
            ] {
                max_anchor_diff = max_anchor_diff.max(d);
            }
            for &nrm in &test_normals {
                let (tbc, tmt, trg, tht, tem) = sample_pbr_triplanar(&pbr, pos, nrm, 1.3);
                let (ts, tsem) = stamp_no_em.sample_triplanar(pos, nrm, 1.3, true);
                for d in [
                    (tbc[0] - ts[0]).abs(),
                    (tbc[1] - ts[1]).abs(),
                    (tbc[2] - ts[2]).abs(),
                    (tmt - ts[3]).abs(),
                    (trg - ts[4]).abs(),
                    (tht - ts[5]).abs(),
                    (tem[0] - tsem[0]).abs(),
                    (tem[1] - tsem[1]).abs(),
                    (tem[2] - tsem[2]).abs(),
                ] {
                    max_tri_diff = max_tri_diff.max(d);
                }
            }
        }
        assert!(
            max_anchor_diff < 1e-5,
            "Stroke-anchor sampling must match reference exactly (max_diff={max_anchor_diff})"
        );
        assert!(
            max_tri_diff < 0.015,
            "Culled triplanar sampling must match reference within 0.015 (max_diff={max_tri_diff})"
        );

        // Also verify emissive path when emissive texels are present.
        let mut pbr_em = pbr;
        for y in 0..64u32 {
            for x in 0..64u32 {
                let idx = (y * 64 + x) as usize;
                pbr_em.emissive.data[idx] = [x as f32 / 64.0, y as f32 / 64.0, 0.25, 1.0];
            }
        }
        let stamp_em = BrushMaterialStamp::from_pbr(pbr_em.clone());
        assert!(stamp_em.has_emissive);
        assert_eq!(stamp_em.emissive.len(), 64 * 64);
        let mut max_em_diff = 0.0f32;
        for &pos in &test_positions {
            for &nrm in &test_normals {
                let (_, _, _, _, tem) = sample_pbr_triplanar(&pbr_em, pos, nrm, 1.3);
                let (_, sem) = stamp_em.sample_triplanar(pos, nrm, 1.3, true);
                for k in 0..3 {
                    max_em_diff = max_em_diff.max((tem[k] - sem[k]).abs());
                }
            }
        }
        assert!(
            max_em_diff < 0.015,
            "Emissive triplanar sampling must match reference within 0.015 (max_diff={max_em_diff})"
        );

        // Verify paint_3d_material_ribbon_stamped shares Arc::clone(&stamp.source) with RecordedPaintStroke.
        let mut mesh = crate::primitives::make_uv_sphere(1.0, 16, 12);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(64, 64);
        let pid = stack.add_paint_layer("Copper");
        stack.sync_uv_gutter(&mesh);
        stack.begin_paint_stroke(pid);
        let stamp_arc = std::sync::Arc::new(stamp_no_em);
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::ALL,
            radius: 0.35,
            strength: 1.0,
            ..Default::default()
        };
        let hits = stack.paint_3d_material_ribbon_stamped(
            &mesh,
            pid,
            &[[0.0, 0.0, 1.0], [0.1, 0.0, 0.99]],
            brush,
            Some(&stamp_arc),
            1.0,
            [0.0; 3],
            1,
            1,
            false,
        );
        assert!(hits > 0);
        stack.end_paint_stroke();
        let rec_maps = stack.recorded_strokes.last().and_then(|s| s.maps.as_ref()).expect("recorded maps");
        assert!(
            std::sync::Arc::ptr_eq(rec_maps, &stamp_arc.source),
            "RecordedPaintStroke must share Arc<PbrTextureSet> with BrushMaterialStamp (zero 7.34 MB clone)"
        );
    }
}

#[cfg(test)]
mod incremental_paint_tests {
    use super::*;

    fn check_full(stack: &MaterialLayerStack) {
        let mut reference = stack.clone();
        reference.mark_full_dirty();
        reference.evaluate_dirty();
        let a = &stack.composite;
        let b = &reference.composite;
        for (src, dst) in [
            (&a.base_color, &b.base_color), (&a.metallic, &b.metallic),
            (&a.roughness, &b.roughness), (&a.height, &b.height),
            (&a.normal, &b.normal), (&a.ao, &b.ao), (&a.emissive, &b.emissive),
        ].into_iter().chain(a.custom.iter().map(|(k, plane)| (plane, &b.custom[k]))) {
            for (i, (x, y)) in src.data.iter().zip(&dst.data).enumerate() {
                assert!((0..4).all(|c| (x[c] - y[c]).abs() < 1e-5), "pixel {i}: {x:?} vs {y:?}");
            }
        }
    }

    fn dab(stack: &mut MaterialLayerStack, id: u32, u: f32) {
        let brush = MultiChannelBrush {
            channels: PbrChannelMask(PbrChannelMask::BASE_COLOR.0 | PbrChannelMask::ROUGHNESS.0),
            base_color: [0.8, 0.1, 0.4, 1.0],
            roughness: 0.15,
            strength: 0.8,
            ..Default::default()
        };
        assert!(stack.paint_2d_dab(id, u, 0.12, brush, 0.025, true) > 0);
        stack.evaluate_dirty();
    }

    #[test]
    fn nested_dabs_reuse_prefix_and_crop_masked_groups() {
        for custom in [false, true] {
            let mut s = MaterialLayerStack::new(257, 147);
            if custom {
                s.register_custom_channel("Wear", [0.1; 4], ColorDepth::default(), ColorSpace::default(), false);
            }
            s.add_fill_layer("Base", [0.2, 0.3, 0.6, 0.4], 0.25, 0.6, 0.5);
            let tint = s.add_fill_layer("Tint", [0.7, 0.4, 0.3, 0.7], 0.2, 0.75, 0.5);
            let lower = s.add_group_layer("Lower", vec![], false);
            assert!(s.move_layer_into_group(tint, lower));
            let paint = s.add_paint_layer("Paint");
            let inner = s.add_group_layer("Inner", vec![], false);
            let outer = s.add_group_layer("Outer", vec![], false);
            assert!(s.move_layer_into_group(paint, inner));
            assert!(s.move_layer_into_group(inner, outer));
            let group = s.get_layer_mut(outer).unwrap();
            group.opacity = 0.7;
            group.mask.enabled = true;
            group.mask.bitmap = Some(std::sync::Arc::new(Tex2D::new(257, 147, [0.65; 4])));
            s.evaluate_dirty();
            dab(&mut s, paint, 0.85);
            check_full(&s);
            BACKDROP_PIXELS.with(|v| v.set(0));
            dab(&mut s, paint, 0.86);
            let copied = BACKDROP_PIXELS.with(|v| v.get());
            assert!(copied > 0 && copied < 257 * 147, "{copied}");
            assert_eq!(s.below_cache.is_some(), !custom);
            check_full(&s);
            assert!(s.undo());
            s.evaluate_dirty();
            check_full(&s);
            assert!(s.redo());
            s.evaluate_dirty();
            check_full(&s);
            dab(&mut s, paint, 0.5);
            check_full(&s);
        }
    }

    #[test]
    fn separated_dabs_preserve_opacity_and_skip_untouched_tiles() {
        let mut s = MaterialLayerStack::new(192, 192);
        s.add_fill_layer("Translucent", [0.3, 0.5, 0.7, 0.42], 0.1, 0.4, 0.5);
        let id = s.add_paint_layer("Paint");
        // Consume the initial full upload before counting the two edited tiles.
        let mut base = vec![0; 192 * 192];
        let mut aorm = vec![0; 192 * 192];
        s.pack_dirty_pbr_tiles_argb_flipped(&mut base, &mut aorm, None, None, &mut [[0; 4]; 9], true);
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.9, 0.1, 0.3, 1.0],
            strength: 1.0,
            ..Default::default()
        };
        for u in [0.0, 1.0] {
            assert!(s.paint_2d_dab(id, u, u, brush, 0.02, false) > 0);
        }
        s.evaluate_dirty();
        assert_eq!(s.last_eval_tile_count(), 2);
        assert_eq!(s.last_eval_layer_pass_count(), 1);
        check_full(&s);
    }

    #[test]
    fn blank_planes_detach_on_edit_and_layer_switch_invalidates_prefix() {
        let mut s = MaterialLayerStack::new(146, 80);
        s.add_fill_layer("Base", [0.3, 0.5, 0.7, 1.0], 0.1, 0.4, 0.5);
        let a = s.add_paint_layer("A");
        let b = s.add_paint_layer("B");
        let pristine = s.blank_paint.1.clone();
        assert_eq!(pristine.strong_count(), 2);
        s.evaluate_dirty();
        dab(&mut s, b, 0.66);
        assert_eq!(pristine.strong_count(), 1);
        check_full(&s);
        dab(&mut s, a, 0.66);
        assert!(pristine.upgrade().is_none());
        check_full(&s);
        dab(&mut s, b, 0.67);
        check_full(&s);
        s.add_paint_layer("C");
        assert!(s.blank_paint.1.upgrade().unwrap().data.iter().all(|v| *v == [0.0; 4]));
    }
}
