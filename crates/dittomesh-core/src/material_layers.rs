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
pub use paint_archive::PaintSnapshot;
#[path = "layer_diff.rs"]
mod layer_diff;
#[path = "layer_steps.rs"]
pub mod layer_steps;
use layer_steps::{LayerSteps, MaskStroke, StepContent, StepKind};
#[path = "steps_blob.rs"]
pub mod steps_blob;
#[path = "step_canvas.rs"]
mod step_canvas;
#[path = "layer_pixels.rs"]
mod layer_pixels;
#[path = "paint_edit.rs"]
mod paint_edit;
#[path = "relayout.rs"]
mod relayout;
#[path = "uv_gaps.rs"]
mod uv_gaps;
#[path = "mesh_map_set.rs"]
mod mesh_map_set;
#[path = "paint_memory.rs"]
mod paint_memory;
#[path = "surface_dabs.rs"]
mod surface_dabs;
use surface_dabs::{MirroredDab, Paint};
pub use paint_memory::PaintMemory;
#[path = "live_preview.rs"]
mod live_preview;
pub use live_preview::LivePreview;
pub(crate) use live_preview::Reduce;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, Ordering};

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::geometry::GeometryStore;
pub use layer_pixels::{LayerPixels, PixelValues};
pub use crate::mesh_bake::{
    BAKE_MAP_ALL, BAKE_MAP_AO, BAKE_MAP_BENT_NORMAL, BAKE_MAP_CURVATURE, BAKE_MAP_ID, BAKE_MAP_POSITION,
    BAKE_MAP_HEIGHT, BAKE_MAP_TANGENT_NORMAL, BAKE_MAP_THICKNESS, BAKE_MAP_WORLD_NORMAL, bake_from_highpoly_udim, bake_mesh_maps,
    bake_mesh_maps_udim, bake_tangent_normal_from_highpoly,
};
use crate::baked_map::BakedMap;
use crate::fill_maps::{FillMaps, PackedPbrMaps};
use crate::mask_lanes::{MaskView, generated};
use crate::mask_pictures::{MaskPicture, find_maps};
use crate::layer_filters::{ChannelFilter, eval_oklab, filter_maps, shift_oklab};
use crate::material_graph::{
    histogram_scan_range, levels_lane, shift_hsl,
    ColorDepth, ColorSpace, Composite, LayerBlendMode, MaterialGraph, MeshMapKind, PbrTextureSet, Texture,
    SlopeBlurMode, Tex2D, eval_gaussian_blur,
    eval_gradient_map, eval_height_to_normal_and_blend_rnm_rects_masked, eval_histogram_scan, eval_hsl,
    eval_invert, eval_levels, eval_perlin, eval_sharpen, eval_slope_blur,
};
use crate::texture_pack::{self, Images};
use crate::rect_tex::{MaskPlane, Rect, RectTex, crop};
use crate::tile_blend::{Pass, Relief, StackView, anchors_below, composite, fill_below, fill_sampler};
use crate::paint_tile_engine::{
    BelowLayerCache, DIRTY_TILE_SHIFT, DirtyTileGrid, PACK_CH_ALL, PACK_CH_AORM,
    PACK_CH_BASE, PACK_CH_EMISSIVE, PACK_CH_NORMAL,
    pack_channels_for_pbr_mask,
};
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::sculpt::{FalloffCurve, SymmetryFlags};
use crate::sculpt_b5_ext::BrushTextureStamp;
use crate::surface_map::{Dabs, Hits, Painted, SurfaceMap, UvMesh};
use crate::tiled_tex::{PlaneRef, TexelPlane, Tile, TiledTex, narrow, tile_columns};
use crate::uv_seams::{MAX_RADIUS, SeamFrame, SeamPair, SeamSide, UvSeams};

// ============================================================================
// 1. High-Speed AVX2 BVH8 Mesh Map Baker (AO, Curvature, Normal, Position, Thickness, BentNormal, ID)
// ============================================================================

#[inline]
pub(crate) fn normalize3(v: [f32; 3]) -> [f32; 3] {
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

/// Meshes of up to this many triangles have the seams of their UVs joined without being asked to.
const SEAMS_UP_TO: usize = 65_536;
/// How many texels the gutter reaches out from the UV islands.
const GUTTER_PASSES: usize = 8;
/// The order in which the gutter spreads: sideways first, then to the corners.
const GUTTER_STEPS: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];

/// Visits the texels of a triangle given in texels: those that show it, which mostly have their centre in it,
/// with `true`, and those its rim touches with `false`.
fn stamp_inside([p0, p1, p2]: [[f32; 2]; 3], w: u32, h: u32, mut visit: impl FnMut(bool, usize)) {
    if ![p0, p1, p2].iter().flatten().all(|v| v.is_finite()) { return; }
    let wu = w as usize;
    let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
    if denom.abs() < 1e-8 {
        crate::surface_map::loose_texels([p0, p1, p2], (w, h), false, |[x, y], _| visit(true, y as usize * wu + x as usize));
        return;
    }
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
                visit(true, row + px as usize);
                hit_strict = true;
            } else if l0 >= -pad0 && l1 >= -pad1 && l2 >= -pad2 {
                visit(false, row + px as usize);
            }
            l0 += dl0_dx;
            l1 += dl1_dx;
        }
    }
    crate::surface_map::loose_texels([p0, p1, p2], (w, h), hit_strict, |[x, y], _| visit(true, y as usize * wu + x as usize));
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

#[inline(always)]
fn accum_channel_alpha(cur_a: f32, wt: f32) -> (f32, f32) {
    let new_a = (cur_a + wt * (1.0 - cur_a)).clamp(0.0, 1.0);
    let bw = if new_a > 1e-6 { (wt / new_a).clamp(0.0, 1.0) } else { wt };
    (new_a, bw)
}

#[inline]
pub(crate) fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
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

    // Parallel initial seam-frontier discovery via 3-row sliding column-OR (computed ONCE for all maps).
    let mut row_frontiers: Vec<Vec<u32>> = vec![Vec::new(); th];
    let rf_p = row_frontiers.as_mut_ptr() as usize;
    let cov_ref = cov.as_slice();
    parallel_for(th, 32, |y0, y1| unsafe {
        let rf = rf_p as *mut Vec<u32>;
        for y in y0..y1 {
            let mut local = Vec::new();
            let r_prev = &cov_ref[y.saturating_sub(1) * tw..][..tw];
            let r_cur = &cov_ref[y * tw..][..tw];
            let r_next = &cov_ref[(y + 1).min(th - 1) * tw..][..tw];
            let row = y * tw;
            if tw > 0 {
                let mut prev_col = 0u8;
                let mut cur_col = r_prev[0] | r_cur[0] | r_next[0];
                for x in 0..tw - 1 {
                    let next_col = r_prev[x + 1] | r_cur[x + 1] | r_next[x + 1];
                    if r_cur[x] == 0 && (prev_col | cur_col | next_col) != 0 {
                        local.push((row + x) as u32);
                    }
                    prev_col = cur_col;
                    cur_col = next_col;
                }
                if r_cur[tw - 1] == 0 && (prev_col | cur_col) != 0 {
                    local.push((row + tw - 1) as u32);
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
    let tw_pow2 = tw.is_power_of_two();
    let tw_shift = tw.trailing_zeros();
    let tw_mask = tw.wrapping_sub(1);

    for step in 0..margin_px {
        if frontier.is_empty() { break; }
        let flen = frontier.len();
        let needed = flen * nt;
        if out_colors.capacity() < needed {
            out_colors.reserve(needed - out_colors.len());
        }
        // SAFETY: `[f32; 4]` is Copy; every slot `0..needed` is written in `parallel_for` below.
        unsafe { out_colors.set_len(needed) };
        let oc_p = out_colors.as_mut_ptr() as usize;
        let f_ref = &frontier;
        let cov_r = &cov;
        let tp_ref = &tex_ptrs;
        parallel_for(flen, 512, |s, e| unsafe {
            let oc = oc_p as *mut [f32; 4];
            for i in s..e {
                let idx = f_ref[i] as usize;
                let (y, x) = if tw_pow2 { (idx >> tw_shift, idx & tw_mask) } else { (idx / tw, idx % tw) };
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
                } else {
                    for t_idx in 0..nt {
                        *oc.add(i * nt + t_idx) = [0.0; 4];
                    }
                }
            }
        });
        let cov_p = cov.as_mut_ptr() as usize;
        let oc_r = out_colors.as_slice();
        parallel_for(flen, 1024, |s, e| unsafe {
            let cov_ptr = cov_p as *mut u8;
            for i in s..e {
                let idx = f_ref[i] as usize;
                let base = i * nt;
                for (t_idx, &tp) in tp_ref.iter().enumerate() {
                    *(tp as *mut [f32; 4]).add(idx) = oc_r[base + t_idx];
                }
                *cov_ptr.add(idx) = 1;
            }
        });
        if step + 1 == margin_px {
            break;
        }
        next_frontier.clear();
        for &idx_u32 in &frontier {
            let idx = idx_u32 as usize;
            let (y, x) = if tw_pow2 { (idx >> tw_shift, idx & tw_mask) } else { (idx / tw, idx % tw) };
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

impl ProjectionMode {
    pub fn from_u32(code: u32) -> Self {
        match code {
            1 => Self::Triplanar,
            2 => Self::Planar,
            3 => Self::Cylindrical,
            4 => Self::Spherical,
            _ => Self::Uv,
        }
    }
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
#[derive(Debug, Clone, Default, PartialEq)]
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

/// One entry of the undo or redo history.
#[derive(Debug, Clone)]
pub struct MaterialUndoPatch {
    pub layer_id: u32,
    pub change: UndoChange,
    /// The records of the stroke, which are taken back and repeated along with it.
    strokes: StrokeRecords,
    /// The steps of the layer and of its mask before the edit, if it only swaps tiles.
    steps: Option<KeptSteps>,
}

type KeptSteps = [Option<std::sync::Arc<LayerSteps>>; 2];

#[derive(Debug, Clone)]
enum StrokeRecords {
    /// So many of the last recorded strokes belong to the edit.
    Kept(usize),
    TakenBack(Vec<RecordedPaintStroke>),
}

#[derive(Debug, Clone)]
pub enum UndoChange {
    /// The whole layer list, for edits to its structure. `dims` is `(width, height, udim_cols, udim_rows)`.
    /// `mesh_maps` are the maps baked for the UV layout before the edit, when it changed the layout.
    Structure {
        layers: Vec<MaterialLayer>,
        next_id: u32,
        dims: (u32, u32, u32, u32),
        mesh_maps: Option<HashMap<MeshMapKind, BakedMap>>,
        height_normal_strength: f32,
    },
    /// The tiles that a stroke replaced. They stay shared with the layer wherever it still uses them.
    Tiles(Vec<TileSwap>),
}

impl UndoChange {
    pub fn tiles(&self) -> &[TileSwap] {
        match self {
            Self::Tiles(swaps) => swaps,
            Self::Structure { .. } => &[],
        }
    }
}

/// A tile to put back into a texture plane of a layer.
#[derive(Debug, Clone)]
pub struct TileSwap {
    pub plane: LayerPlane,
    pub slot: u32,
    pub texels: TileTexels,
}

#[derive(Debug, Clone)]
pub enum TileTexels {
    Gray(std::sync::Arc<Tile<1>>),
    Covered(std::sync::Arc<Tile<2>>),
    Color(std::sync::Arc<Tile>),
}

impl TileTexels {
    /// Bounds of the texels that differ, within the tile.
    fn difference(&self, other: &Self) -> Option<[u32; 4]> {
        match (self, other) {
            (Self::Gray(a), Self::Gray(b)) => tile_difference(a, b),
            (Self::Covered(a), Self::Covered(b)) => tile_difference(a, b),
            (Self::Color(a), Self::Color(b)) => tile_difference(a, b),
            _ => Some([0, 0, 1 << DIRTY_TILE_SHIFT, 1 << DIRTY_TILE_SHIFT]),
        }
    }
}

/// The texture planes that brushes write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerPlane {
    Mask,
    Alpha,
    BaseColor,
    Metallic,
    Roughness,
    Height,
    Normal,
    Ao,
    Emissive,
    Custom(std::sync::Arc<str>),
}

/// Channel textures of a Paint layer. Normal, AO and emissive have no texels until they are used.
#[derive(Debug, Clone)]
pub struct PaintChannels {
    pub base_color: TiledTex,
    /// The value, and how much of the opacity in `base_color` is painted.
    pub metallic: TiledTex<2>,
    pub roughness: TiledTex<1>,
    pub height: TiledTex<1>,
    pub normal: TiledTex,
    pub ao: TiledTex<1>,
    pub emissive: TiledTex,
    pub custom: BTreeMap<String, TiledTex>,
}

impl PaintChannels {
    pub(crate) const BLANK_BASE_COLOR: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
    pub(crate) const BLANK_METALLIC: [f32; 2] = [0.0; 2];
    pub(crate) const BLANK_GRAY: [f32; 1] = [0.5];

    fn new(width: u32, height: u32, custom: &BTreeMap<String, CustomChannelSpec>) -> Self {
        Self {
            base_color: TiledTex::new(width, height, Self::BLANK_BASE_COLOR),
            metallic: TiledTex::new(width, height, Self::BLANK_METALLIC),
            roughness: TiledTex::new(width, height, Self::BLANK_GRAY),
            height: TiledTex::new(width, height, Self::BLANK_GRAY),
            normal: TiledTex::empty(width, height),
            ao: TiledTex::empty(width, height),
            emissive: TiledTex::empty(width, height),
            custom: custom
                .iter()
                .map(|(name, spec)| {
                    let [r, g, b, _] = spec.default_value;
                    (name.clone(), TiledTex::new(width, height, [r, g, b, 0.0]))
                })
                .collect(),
        }
    }
}

/// What a layer's textures held before an edit. Taking it copies no texels.
#[derive(Debug, Clone, Default)]
struct LayerTexels {
    mask: Option<std::sync::Arc<TiledTex<1>>>,
    paint: Option<(std::sync::Arc<PaintChannels>, std::sync::Arc<TiledTex>)>,
}

impl LayerTexels {
    /// The paint, if there was any.
    fn painted(&self) -> Option<StepContent> {
        self.paint.as_ref().map(|(channels, alpha)| StepContent::new(channels.clone(), alpha.clone())).filter(|content| !content.is_unpainted())
    }

    fn of(layer: &MaterialLayer) -> Self {
        Self {
            mask: layer.mask.bitmap.clone(),
            paint: match &layer.kind {
                MaterialLayerKind::Paint { channels, paint_alpha } => Some((channels.clone(), paint_alpha.clone())),
                _ => None,
            },
        }
    }

    /// The earlier tiles of every slot that `layer` has written since.
    fn replaced_in(&self, layer: &MaterialLayer) -> Vec<TileSwap> {
        fn compare<const N: usize>(
            swaps: &mut Vec<TileSwap>,
            plane: LayerPlane,
            before: Option<&TiledTex<N>>,
            after: &TiledTex<N>,
            texels: fn(std::sync::Arc<Tile<N>>) -> TileTexels,
        ) {
            let before = before.map_or(&[][..], TiledTex::tiles);
            if !before.is_empty() && before.len() != after.tile_count() {
                return;
            }
            for (slot, now) in after.tiles().iter().enumerate() {
                let was = before.get(slot).unwrap_or(after.blank_tile());
                if !std::sync::Arc::ptr_eq(was, now) {
                    swaps.push(TileSwap { plane: plane.clone(), slot: slot as u32, texels: texels(was.clone()) });
                }
            }
        }
        let mut swaps = Vec::new();
        if let Some(mask) = &layer.mask.bitmap {
            compare(&mut swaps, LayerPlane::Mask, self.mask.as_deref(), mask, TileTexels::Gray);
        }
        if let (Some((was, was_alpha)), MaterialLayerKind::Paint { channels, paint_alpha }) = (&self.paint, &layer.kind) {
            compare(&mut swaps, LayerPlane::Metallic, Some(&was.metallic), &channels.metallic, TileTexels::Covered);
            for (plane, was, now) in [
                (LayerPlane::Roughness, &was.roughness, &channels.roughness),
                (LayerPlane::Height, &was.height, &channels.height),
                (LayerPlane::Ao, &was.ao, &channels.ao),
            ] {
                compare(&mut swaps, plane, Some(was), now, TileTexels::Gray);
            }
            let mut compare = |plane, before: Option<&TiledTex>, after: &TiledTex| compare(&mut swaps, plane, before, after, TileTexels::Color);
            compare(LayerPlane::Alpha, Some(was_alpha), paint_alpha);
            compare(LayerPlane::BaseColor, Some(&was.base_color), &channels.base_color);
            compare(LayerPlane::Normal, Some(&was.normal), &channels.normal);
            compare(LayerPlane::Emissive, Some(&was.emissive), &channels.emissive);
            for (name, after) in &channels.custom {
                compare(LayerPlane::Custom(name.as_str().into()), was.custom.get(name), after);
            }
        }
        swaps
    }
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
#[derive(Debug, Clone, PartialEq)]
pub enum LayerFilter {
    Levels { in_low: f32, in_mid: f32, in_high: f32, out_low: f32, out_high: f32 },
    HistogramScan { position: f32, contrast: f32 },
    Hsl { hue_shift: f32, saturation: f32, lightness: f32 },
    Blur { radius: f32 },
    SlopeBlur { intensity: f32, samples: u32, mode: SlopeBlurMode, noise_scale: u32, seed: u32 },
    Sharpen { intensity: f32 },
    GradientMap { stops: Vec<(f32, [f32; 4])> },
    Invert,
    /// Like [`Self::Hsl`], but by how the eye sees colors: turning the hue keeps them as bright as they looked.
    PerceptiveHsl { hue_shift: f32, saturation: f32, lightness: f32 },
}

impl LayerFilter {
    /// True when each texel depends on nothing but itself, so that a piece can be filtered by itself.
    pub(crate) fn is_local(&self) -> bool {
        match self {
            Self::Levels { .. }
            | Self::HistogramScan { .. }
            | Self::Hsl { .. }
            | Self::PerceptiveHsl { .. }
            | Self::GradientMap { .. }
            | Self::Invert => true,
            Self::Blur { .. } | Self::SlopeBlur { .. } | Self::Sharpen { .. } => false,
        }
    }

    /// Whether [`Self::apply_lanes`] and [`Self::apply_gray_lane`] can stand in for [`Self::apply`].
    pub(crate) fn runs_on_lanes(&self) -> bool {
        matches!(self, Self::Levels { .. } | Self::HistogramScan { .. } | Self::Hsl { .. } | Self::PerceptiveHsl { .. } | Self::Invert)
    }

    /// Filters colors given as one slice per channel.
    pub(crate) fn apply_lanes(&self, lanes: [&mut [f32]; 3]) {
        match self {
            Self::Hsl { hue_shift, saturation, lightness } => shift_hsl(lanes, *hue_shift, *saturation, *lightness),
            Self::PerceptiveHsl { hue_shift, saturation, lightness } => shift_oklab(lanes, *hue_shift, *saturation, *lightness),
            _ => lanes.into_iter().for_each(|lane| self.apply_gray_lane(lane)),
        }
    }

    pub(crate) fn apply_gray_lane(&self, lane: &mut [f32]) {
        match self {
            Self::Levels { in_low, in_mid, in_high, out_low, out_high } => {
                levels_lane(lane, *in_low, *in_mid, *in_high, *out_low, *out_high);
            }
            Self::HistogramScan { position, contrast } => {
                let (low, high) = histogram_scan_range(*position, *contrast);
                levels_lane(lane, low, 1.0, high, 0.0, 1.0);
            }
            Self::Hsl { lightness, .. } => lane.iter_mut().for_each(|v| *v = (*v + lightness).clamp(0.0, 1.0)),
            Self::PerceptiveHsl { lightness, .. } => {
                if lane.len() <= 64 {
                    let mut green = [0.0f32; 64];
                    let mut blue = [0.0f32; 64];
                    let n = lane.len();
                    green[..n].copy_from_slice(lane);
                    blue[..n].copy_from_slice(lane);
                    shift_oklab([lane, &mut green[..n], &mut blue[..n]], 0.0, 0.0, *lightness);
                } else {
                    let (mut green, mut blue) = (lane.to_vec(), lane.to_vec());
                    shift_oklab([lane, &mut green, &mut blue], 0.0, 0.0, *lightness);
                }
            }
            Self::Invert => lane.iter_mut().for_each(|v| *v = 1.0 - *v),
            _ => unreachable!("see runs_on_lanes"),
        }
    }

    pub fn apply(&self, src: &Tex2D) -> Tex2D {
        match self {
            Self::Levels { in_low, in_mid, in_high, out_low, out_high } => {
                eval_levels(src, *in_low, *in_mid, *in_high, *out_low, *out_high)
            }
            Self::HistogramScan { position, contrast } => eval_histogram_scan(src, *position, *contrast),
            Self::Hsl { hue_shift, saturation, lightness } => eval_hsl(src, *hue_shift, *saturation, *lightness),
            Self::PerceptiveHsl { hue_shift, saturation, lightness } => eval_oklab(src, *hue_shift, *saturation, *lightness),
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
#[derive(Debug, Clone, PartialEq)]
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
    /// Thin parts, from baked `Thickness`.
    ThicknessGenerator {
        balance: f32,
        contrast: f32,
        invert: bool,
        grunge_amount: f32,
        grunge_scale: f32,
        seed: u32,
    },
    /// Streaks that run down steep surfaces. `crevices` keeps them to where baked `AmbientOcclusion` is dark.
    RunoffGenerator {
        balance: f32,
        contrast: f32,
        scale: f32,
        length: f32,
        crevices: f32,
        seed: u32,
    },
    /// Ramp along any direction across the object's bounds.
    GradientGenerator { direction: [f32; 3], start: f32, end: f32, invert: bool },
    /// Everything near a point. The point and the radius are shares of the object's bounds.
    DistanceGenerator { center: [f32; 3], radius: f32, softness: f32, invert: bool },
    /// Borders of UV islands. `width` is a share of the texture's width.
    UvEdgeGenerator {
        width: f32,
        softness: f32,
        invert: bool,
        grunge_amount: f32,
        grunge_scale: f32,
        seed: u32,
    },
    /// A picture or a material laid over the surface.
    Picture(MaskPicture),
}

impl MaskEffectOp {
    /// See [`LayerFilter::is_local`].
    pub(crate) fn is_local(&self) -> bool {
        match self {
            Self::Filter(filter) => filter.is_local(),
            Self::FaceGroupSelect { feather_px, .. } => *feather_px <= 0.25,
            _ => true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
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
    pub bitmap: Option<std::sync::Arc<TiledTex<1>>>,
    /// Ordered Smart Mask generators & modifiers stacked non-destructively.
    pub effects: Vec<MaskEffect>,
    /// How the bitmap was painted, if the mask keeps that.
    pub(crate) steps: Option<std::sync::Arc<LayerSteps>>,
}

impl MaskStack {
    pub fn black(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(std::sync::Arc::new(TiledTex::new(w, h, [0.0]))),
            effects: Vec::new(),
            steps: None,
        }
    }

    pub fn white(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(std::sync::Arc::new(TiledTex::new(w, h, [1.0]))),
            effects: Vec::new(),
            steps: None,
        }
    }

    pub fn push_effect(&mut self, op: MaskEffectOp, blend: LayerBlendMode, opacity: f32) {
        self.enabled = true;
        self.effects.push(MaskEffect { op, blend, opacity, enabled: true });
    }

    pub(crate) fn active_effects(&self) -> impl Iterator<Item = &MaskEffect> {
        self.effects.iter().filter(|fx| fx.enabled && fx.opacity > 1e-6)
    }

    fn reads_anchor(&self) -> bool {
        self.effects.iter().any(|fx| matches!(fx.op, MaskEffectOp::AnchorRef { .. }))
    }

    /// See [`LayerFilter::is_local`].
    fn is_local(&self) -> bool {
        self.active_effects().all(|fx| fx.op.is_local())
    }

    pub fn evaluate(
        &self,
        w: u32,
        h: u32,
        mesh_maps: &HashMap<MeshMapKind, BakedMap>,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) -> Tex2D {
        self.evaluate_rect([0, 0, w, h], MaskView { mesh_maps, size: (w, h), udims: (1, 1) }, anchors).to_tex2d()
    }

    /// The whole of a mask that reads no anchor.
    fn evaluate_tiled(&self, view: MaskView) -> TiledTex<1> {
        let (w, h) = view.size;
        let blank = [0.0];
        let anchors = HashMap::new();
        if self.is_local() {
            TiledTex::from_pieces(w, h, blank, |rect| self.evaluate_rect(rect, view, &anchors))
        } else {
            TiledTex::from_tex2d(&self.evaluate_rect([0, 0, w, h], view, &anchors), blank)
        }
    }

    /// The texels of the mask within `rect`, which is the whole of it unless the mask is local. `anchors` holds the same rectangle of its layers.
    fn evaluate_rect(
        &self,
        rect: Rect,
        view: MaskView,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) -> Texture<1> {
        if self.enabled && self.runs_on_lanes() {
            return self.evaluate_lanes(rect, view);
        }
        self.apply_effects(rect, view, anchors).first_channel()
    }

    pub(crate) fn apply_effects(
        &self,
        rect: Rect,
        view: MaskView,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) -> Tex2D {
        let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
        if !self.enabled {
            return Tex2D::new_gray(w, h, 1.0);
        }
        let bitmap = self.bitmap.as_deref().map(|bitmap| crop(bitmap, rect).to_tex2d());
        let mut mask = bitmap.unwrap_or_else(|| Tex2D::new_gray(w, h, if self.effects.is_empty() { 1.0 } else { 0.0 }));

        for fx in self.active_effects() {
            match &fx.op {
                MaskEffectOp::Filter(flt) => {
                    let filtered = flt.apply(&mask);
                    mask = crate::material_graph::eval_blend(&mask, &filtered, None, fx.blend, fx.opacity);
                }
                _ => {
                    let generated = eval_mask_generator(&fx.op, rect, view, anchors);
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

/// What the masks above can read of an anchored layer, within the rectangle being composited.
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
    rect: Rect,
    view: MaskView,
    anchors: &HashMap<String, AnchorSnapshot>,
) -> Tex2D {
    let MaskEffectOp::AnchorRef { anchor_name, channel, levels_lo, levels_hi, invert } = op else {
        let mask = generated(op, rect, view).to_tex2d();
        return match op {
            MaskEffectOp::FaceGroupSelect { feather_px, .. } if !op.is_local() => eval_gaussian_blur(&mask, feather_px.clamp(0.25, 24.0)),
            _ => mask,
        };
    };
    let source = anchors.get(anchor_name).and_then(|anchor| match channel {
        AnchorChannel::Mask => Some(&anchor.mask),
        AnchorChannel::BaseColor => Some(&anchor.base_color),
        AnchorChannel::Height => Some(&anchor.height),
        AnchorChannel::Roughness => Some(&anchor.roughness),
        AnchorChannel::Metallic => Some(&anchor.metallic),
        AnchorChannel::Custom(name) => anchor.custom.get(name),
    });
    let Some(source) = source else { return Tex2D::new_gray(rect[2] - rect[0], rect[3] - rect[1], 0.0) };
    let levels = eval_levels(source, *levels_lo, 1.0, *levels_hi, 0.0, 1.0);
    if *invert { eval_invert(&levels) } else { levels }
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
        maps: Option<FillMaps>,
    },
    Paint {
        channels: std::sync::Arc<PaintChannels>,
        /// Per-pixel paint opacity mask (`0.0 = untouched`, `1.0 = painted`).
        paint_alpha: std::sync::Arc<TiledTex>,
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
    pub filters: Vec<ChannelFilter>,
    /// Optional Substance Painter Anchor Point name exposed to upper layers.
    pub anchor_name: Option<String>,
    /// How a Paint layer was painted, if it keeps that.
    pub(crate) steps: Option<std::sync::Arc<LayerSteps>>,
    /// Cached evaluated mask & procedural output for O(dirty) sub-millisecond incremental compositing!
    cached_mask: Option<TiledTex<1>>,
    pub(crate) cached_pbr: Option<PbrTextureSet>,
    cache_dirty: bool,
    /// The mask bitmap changed within the dirty tiles only, so `cached_mask` still holds everywhere else.
    mask_touched: bool,
}

impl MaterialLayer {
    pub(crate) fn shows(&self) -> bool {
        self.visible && self.opacity > 1e-6
    }

    /// The bitmap is the whole mask.
    fn has_plain_mask(&self) -> bool {
        self.mask.enabled && self.mask.effects.is_empty() && !self.mask.invert_final && self.mask.bitmap.is_some()
    }

    fn contains(&self, id: u32) -> bool {
        self.id == id || matches!(&self.kind, MaterialLayerKind::Group { children, .. } if children.iter().any(|l| l.contains(id)))
    }

    fn any(&self, test: &impl Fn(&MaterialLayer) -> bool) -> bool {
        test(self) || matches!(&self.kind, MaterialLayerKind::Group { children, .. } if children.iter().any(|l| l.any(test)))
    }

    /// Whether other masks can read this layer or one in it.
    pub(crate) fn has_anchor(&self) -> bool {
        self.any(&|layer: &MaterialLayer| layer.anchor_name.is_some())
    }

    /// Whether a filter changes the layer's own maps.
    pub(crate) fn is_filtered(&self) -> bool {
        self.filters.iter().any(ChannelFilter::is_active)
    }

    /// Whether the layer covers everything below it with one value per channel.
    fn is_plain_fill(&self) -> bool {
        !self.mask.enabled && !self.is_filtered() && matches!(self.kind, MaterialLayerKind::Fill { maps: None, .. })
    }

    /// True when a change in a few tiles changes texels elsewhere too.
    fn spreads_changes(&self) -> bool {
        if !self.shows() {
            return false;
        }
        let mask_spreads = self.mask.enabled && (self.mask_touched || self.mask.reads_anchor()) && !self.mask.is_local();
        mask_spreads
            || match &self.kind {
                MaterialLayerKind::Adjustment { filter } => !filter.is_local(),
                MaterialLayerKind::Paint { .. } => self.filters.iter().any(|filter| filter.is_active() && !filter.filter.is_local()),
                MaterialLayerKind::Group { children, .. } => children.iter().any(MaterialLayer::spreads_changes),
                _ => false,
            }
    }

    /// Brings what the layer keeps for compositing up to date within `rect`.
    pub(crate) fn prepare(&mut self, rect: Rect, view: &StackView) {
        if !self.shows() {
            return;
        }
        self.refresh_mask(rect, view.masks());
        // Fills without filters are sampled where they are composited.
        let keeps_maps = match &self.kind {
            MaterialLayerKind::Fill { .. } => self.is_filtered(),
            MaterialLayerKind::ProceduralGraph { .. } => true,
            _ => false,
        };
        if !keeps_maps {
            self.cached_pbr = None;
        } else if self.cache_dirty || self.cached_pbr.is_none() {
            self.cached_pbr = self.evaluate_maps(view);
        }
        self.cache_dirty = false;
        if let MaterialLayerKind::Group { children, .. } = &mut self.kind {
            children.iter_mut().for_each(|child| child.prepare(rect, view));
        }
    }

    fn evaluate_maps(&mut self, view: &StackView) -> Option<PbrTextureSet> {
        let (w, h) = view.size;
        let evaluated = match &mut self.kind {
            MaterialLayerKind::ProceduralGraph { graph } => {
                let mut maps = HashMap::new();
                for node in &graph.nodes {
                    if let crate::material_graph::GraphNodeOp::MeshMapInput { map_kind } = *node {
                        if !maps.contains_key(&map_kind) {
                            if let Some(map) = view.mesh_maps.get(&map_kind) {
                                maps.insert(map_kind, map.to_tex2d());
                            }
                        }
                    }
                }
                Some(graph.evaluate_pbr(w, h, &maps, &HashMap::new()).0)
            },
            _ => None,
        };
        let mut set = match (&self.kind, evaluated) {
            (MaterialLayerKind::Fill { base_color, metallic, roughness, height, emissive, .. }, _) => {
                let mut set = PbrTextureSet::new(w, h);
                if let Some(sampler) = fill_sampler(self, view) {
                    let targets = [
                        &mut set.base_color,
                        &mut set.metallic,
                        &mut set.roughness,
                        &mut set.height,
                        &mut set.normal,
                        &mut set.ao,
                        &mut set.emissive,
                    ]
                    .map(|tex| tex.data.as_mut_ptr() as usize);
                    parallel_for((w * h) as usize, 4096, |from, to| {
                        for i in from..to {
                            let t = sampler.texel(i);
                            for (target, value) in targets.into_iter().zip([t.base_color, t.metallic, t.roughness, t.height, t.normal, t.ao, t.emissive]) {
                                // SAFETY: each texel is written by one thread, and `set` outlives the loop.
                                unsafe { *(target as *mut [f32; 4]).add(i) = value };
                            }
                        }
                    });
                } else {
                    set.base_color = Tex2D::new(w, h, *base_color);
                    set.metallic = Tex2D::new_gray(w, h, *metallic);
                    set.roughness = Tex2D::new_gray(w, h, *roughness);
                    set.height = Tex2D::new_gray(w, h, *height);
                    set.emissive = Tex2D::new(w, h, [emissive[0], emissive[1], emissive[2], 1.0]);
                }
                set
            }
            (_, Some(mut set)) => {
                if self.projection != ProjectionMode::Uv {
                    let project = |tex: &mut Tex2D, blank| {
                        *tex = project_tex2d(tex, self.projection, self.projection_tiling, self.triplanar_hardness, view.mesh_maps, blank);
                    };
                    project(&mut set.base_color, [0.5, 0.5, 0.5, 1.0]);
                    project(&mut set.metallic, [0.0, 0.0, 0.0, 1.0]);
                    project(&mut set.roughness, [0.5, 0.5, 0.5, 1.0]);
                    project(&mut set.height, [0.5, 0.5, 0.5, 1.0]);
                    project(&mut set.normal, [0.5, 0.5, 1.0, 1.0]);
                    for (name, tex) in &mut set.custom {
                        project(tex, view.custom.get(name).map_or([0.0, 0.0, 0.0, 1.0], |spec| spec.default_value));
                    }
                }
                set
            }
            _ => return None,
        };
        filter_maps(&self.filters, &mut set);
        Some(set)
    }

    /// The mask to blend with within `rect`, or nothing without one. Call [`Self::prepare`] before.
    pub(crate) fn mask_within(
        &self,
        rect: Rect,
        view: MaskView,
        anchors: &HashMap<String, AnchorSnapshot>,
    ) -> Option<MaskPlane<'_>> {
        if !self.mask.enabled {
            None
        } else if self.has_plain_mask() {
            self.mask.bitmap.as_deref().map(MaskPlane::Whole)
        } else if self.mask.reads_anchor() {
            Some(MaskPlane::Piece(RectTex::new(self.mask.evaluate_rect(rect, view, anchors), rect, view.size)))
        } else {
            self.cached_mask.as_ref().map(MaskPlane::Whole)
        }
    }

    /// Brings `cached_mask` up to date within `rect`. A mask that reads an anchor or is just a bitmap is not cached.
    fn refresh_mask(&mut self, rect: Rect, view: MaskView) {
        if !self.mask.enabled || self.has_plain_mask() || self.mask.reads_anchor() {
            self.cached_mask = None;
            return;
        }
        let anchors = &HashMap::new();
        let touched = self.mask_touched && !self.cache_dirty;
        match &mut self.cached_mask {
            Some(cached) if touched && self.mask.is_local() => {
                let piece = self.mask.evaluate_rect(rect, view, anchors);
                let width = (rect[2] - rect[0]) as usize;
                for (row, texels) in piece.data.chunks_exact(width).enumerate() {
                    let at = (rect[1] as usize + row) * view.size.0 as usize + rect[0] as usize;
                    for (x, &texel) in texels.iter().enumerate() {
                        cached.data[at + x] = texel;
                    }
                }
            }
            Some(_) if !touched && !self.cache_dirty => {}
            stale => {
                *stale = Some(self.mask.evaluate_tiled(view));
                self.mask_touched = false;
            }
        }
    }

    /// Call before the mask's bitmap is painted.
    pub(crate) fn note_mask_paint(&mut self) {
        // The first bitmap can change the mask everywhere.
        if self.mask.bitmap.is_none() {
            self.cache_dirty = true;
        }
        self.mask_touched = true;
    }

    /// Ends the changes that `mask_touched` stands for. A mask that wasn't composited is evaluated anew when it shows.
    fn settle_mask(&mut self, shown: bool) {
        let shown = shown && self.shows();
        if std::mem::take(&mut self.mask_touched) && !shown {
            self.cached_mask = None;
        }
        if let MaterialLayerKind::Group { children, .. } = &mut self.kind {
            children.iter_mut().for_each(|child| child.settle_mask(shown));
        }
    }

    /// The mask's value at every texel, if it has one that needs no evaluating.
    fn whole_mask(&self) -> Option<&TiledTex<1>> {
        if !self.mask.enabled {
            None
        } else if self.has_plain_mask() {
            self.mask.bitmap.as_deref()
        } else {
            self.cached_mask.as_ref().filter(|_| !self.cache_dirty && !self.mask_touched)
        }
    }

    /// Whether the mask surely hides all of tile `slot`.
    fn masks_out(&self, slot: usize) -> bool {
        self.whole_mask().is_some_and(|mask| mask.is_clear(slot))
    }

    /// Whether the layer can change texels of tile `slot`. The answer is yes when that takes evaluating it.
    fn reaches(&self, slot: usize) -> bool {
        if self.masks_out(slot) {
            return false;
        }
        match &self.kind {
            MaterialLayerKind::Paint { channels, paint_alpha } => {
                let clear = |tex: &TiledTex| tex.is_unpainted(slot);
                !(clear(paint_alpha) && channels.planes().into_iter().all(|plane| plane.is_unpainted(slot)) && channels.custom.values().all(clear))
            }
            _ => true,
        }
    }

    /// Evaluates the layer's own maps again next time, and keeps its mask.
    fn forget_maps(&mut self) {
        self.cached_pbr = None;
    }

    /// Evaluates the mask again next time, and keeps the layer's own maps.
    pub(crate) fn forget_mask(&mut self) {
        self.cached_mask = None;
    }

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
            steps: self.steps.clone(),
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
        }
    }

    fn gray_plane_mut(&mut self, plane: &LayerPlane) -> Option<&mut TiledTex<1>> {
        if *plane == LayerPlane::Mask {
            return self.mask.bitmap.as_mut().map(std::sync::Arc::make_mut);
        }
        let MaterialLayerKind::Paint { channels, .. } = &mut self.kind else { return None };
        let channels = std::sync::Arc::make_mut(channels);
        match plane {
            LayerPlane::Roughness => Some(&mut channels.roughness),
            LayerPlane::Height => Some(&mut channels.height),
            LayerPlane::Ao => Some(&mut channels.ao),
            _ => None,
        }
    }

    fn color_plane_mut(&mut self, plane: &LayerPlane) -> Option<&mut TiledTex> {
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut self.kind else { return None };
        if *plane == LayerPlane::Alpha {
            return Some(std::sync::Arc::make_mut(paint_alpha));
        }
        let channels = std::sync::Arc::make_mut(channels);
        Some(match plane {
            LayerPlane::BaseColor => &mut channels.base_color,
            LayerPlane::Normal => &mut channels.normal,
            LayerPlane::Emissive => &mut channels.emissive,
            LayerPlane::Custom(name) => return channels.custom.get_mut(&**name),
            _ => return None,
        })
    }

    /// Puts a tile in one of the layer's planes and returns the one that was there.
    fn swap_tile(&mut self, plane: &LayerPlane, slot: u32, texels: TileTexels) -> Option<TileTexels> {
        Some(match texels {
            TileTexels::Gray(tile) => TileTexels::Gray(self.gray_plane_mut(plane)?.swap_tile(slot as usize, tile)?),
            TileTexels::Covered(tile) => {
                let MaterialLayerKind::Paint { channels, .. } = &mut self.kind else { return None };
                TileTexels::Covered(std::sync::Arc::make_mut(channels).metallic.swap_tile(slot as usize, tile)?)
            }
            TileTexels::Color(tile) => TileTexels::Color(self.color_plane_mut(plane)?.swap_tile(slot as usize, tile)?),
        })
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

/// Multi-Channel 3D Paint Brush Parameters (paints BaseColor, Metallic, Roughness, Height, Emissive in ONE stroke!).
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// Minimum `dot(normal, front_face_normal)` required to paint, of the shading normal or the triangle's own, when `front_face_normal` is `Some` (default `0.05`).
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

#[derive(Debug, Clone)]
struct ActivePaintStrokeUndo {
    layer_id: u32,
    before: LayerTexels,
    mask: MaskStack,
    steps: KeptSteps,
    rect: Option<[u32; 4]>,
    structural_snapshot: Option<(Vec<MaterialLayer>, u32)>,
}

impl ActivePaintStrokeUndo {
    /// What the mask was everywhere before the stroke, and its texels unless that is all. Nothing for a new mask.
    fn mask_before(&self) -> Option<(f32, Option<StepContent>)> {
        // The first stroke bakes the generators of a mask, or starts it anew.
        let baked = self.structural_snapshot.as_ref().and_then(|(layers, _)| find_layer_ref(layers, self.layer_id)).and_then(|layer| layer.cached_mask.as_ref());
        let bitmap = if self.structural_snapshot.is_some() { baked } else { self.mask.bitmap.as_deref() }?;
        let is_even = bitmap.painted_tile_count() == 0;
        Some((bitmap.blank_value()[0], (!is_even).then(|| StepContent::of_mask(bitmap))))
    }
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
pub(crate) struct StrokeAnchorFrame {
    origin: [f32; 3],
    pub(crate) tangent: [f32; 3],
    pub(crate) bitangent: [f32; 3],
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
    pub brush_alpha: Option<std::sync::Arc<BrushTextureStamp>>,
    pub brush_angle_rad: f32,
    pub maps: Option<std::sync::Arc<PbrTextureSet>>,
    pub dabs: Vec<[f32; 3]>,
    /// Goes on with the stroke of the record before it, after the pen or brush changed.
    pub continues: bool,
}

impl RecordedPaintStroke {
    /// The same pen and brush. One stroke keeps its material and its alpha.
    fn same_settings(&self, other: &Self) -> bool {
        self.layer_id == other.layer_id
            && self.brush == other.brush
            && self.hardness == other.hardness
            && self.alignment == other.alignment
            && self.tiling == other.tiling
            && self.sym_origin == other.sym_origin
            && (self.radial_count, self.radial_axis, self.eraser) == (other.radial_count, other.radial_axis, other.eraser)
            && self.face_group == other.face_group
            && self.brush_angle_rad == other.brush_angle_rad
    }
}

/// Maps for each material slot of a mesh. Materials usually share the UV square, so the maps cannot be one
/// texture before the mesh has a layout in which every face has its own place.
#[derive(Debug, Clone)]
pub(crate) struct SlotMaps {
    /// The Fill layer that shows them.
    pub layer: u32,
    /// They hold while the history of the stack is at this step.
    pub step: u64,
    pub maps: std::collections::BTreeMap<u32, PackedPbrMaps>,
}

impl SlotMaps {
    /// What the faces of a slot show. One without maps shows those of the first.
    pub fn of(&self, slot: u32) -> Option<&PackedPbrMaps> {
        self.maps.get(&slot).or_else(|| self.maps.values().next())
    }
}

/// The [`MaterialLayerStack::height_normal_strength`] of a new stack.
pub const DEFAULT_HEIGHT_NORMAL_STRENGTH: f32 = 8.0;
const MAX_HEIGHT_NORMAL_STRENGTH: f32 = 256.0;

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
    /// When true, exported normal maps use DirectX green (`-Y`). The layers and the composite always use OpenGL green.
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
    pub mesh_maps: HashMap<MeshMapKind, BakedMap>,
    /// Final composited PBR output (updated in full OR incrementally via `composite_dirty`!).
    pub composite: Composite,
    /// Height-to-Normal strength applied when synthesizing tangent normals from composited Height.
    pub height_normal_strength: f32,
    /// The maps that a new Fill layer has for the material slots of the mesh, until they are one.
    pub(crate) slot_maps: Option<std::sync::Arc<SlotMaps>>,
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
    /// The texels that meet at UV seams.
    seams: UvSeams,
    uv_gutter_key: (usize, usize, u64),
    /// Changes with the UV islands and the baked maps.
    surface_version: u64,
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
    pub brush_alpha: Option<std::sync::Arc<BrushTextureStamp>>,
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
    /// Per-tile flag (1 = tile contains at least one outward UV gutter pixel) to avoid 9× interior tile bloat.
    tile_has_gutter: Vec<u8>,
    /// Spatial index mapping each 64×64 tile to `(dst_gutter_idx, src_interior_idx)` pairs whose
    /// `dst` OR `src` lies in that tile (enables exact O(dirty_gutter) pre/post-padding with zero leaks).
    gutter_by_tile: Vec<Vec<(u32, u32)>>,
    /// True when the pending dirty edit is known to vary height (skips redundant 2-pass `defer_normal` re-composite).
    dirty_height_varied: bool,
    /// Reusable zero-alloc scratch for dirty gutter `(dst, src)` copies in `evaluate_dirty`.
    eval_gutter_scratch: Vec<(u32, u32)>,
    /// Reusable zero-alloc scratch for per-frame `evaluate_dirty` / `pack_dirty_pbr_tiles_argb_flipped`.
    eval_tiles_scratch: Option<DirtyTileGrid>,
    eval_dirty_ids_scratch: Vec<u32>,
    eval_rects_scratch: Vec<[u32; 4]>,
    /// Shared by every brush that paints texels under a stroke.
    surface: SurfaceMap,
    /// Lazy per-tile cache of flattened layers strictly below `last_edited_layer_id` (O(1) compositing!).
    below_cache: Option<BelowLayerCache>,
    last_edited_layer_id: Option<u32>,
    /// Counter of layer-compositing passes executed by `evaluate_dirty` (for O(1) work-count tests).
    last_eval_layer_passes: u32,
    /// Strokes from before layers kept their steps, for lossless resolution/UV/UDIM re-projection.
    pub recorded_strokes: Vec<RecordedPaintStroke>,
    /// Records of the open stroke, one for each change of its pen or brush.
    active_records: Vec<RecordedPaintStroke>,
    /// The same for a stroke on a mask.
    active_mask_records: Vec<MaskStroke>,
    steps_cache: layer_steps::StepsCache,
    replaying_strokes: bool,
    /// O(dirty) Undo / Redo history stacks for interactive painting & mask strokes!
    pub undo_stack: Vec<MaterialUndoPatch>,
    pub redo_stack: Vec<MaterialUndoPatch>,
    /// Edits forgotten at the old end of the history.
    forgotten_edits: u64,
    /// What could be repeated when a newer edit took its place, and the position it did so at.
    cleared_redo: Option<(u64, Vec<MaterialUndoPatch>)>,
    /// The layers as the edit in progress found them, between `begin_edit` and `end_edit`.
    open_edit: Option<paint_edit::OpenPaintEdit>,
    /// Bytes that the history may hold on its own.
    history_budget: usize,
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
            composite: Composite::new(w, h),
            height_normal_strength: DEFAULT_HEIGHT_NORMAL_STRENGTH,
            slot_maps: None,
            next_id: 1,
            dirty_rect: Some([0, 0, w, h]),
            last_eval_rect: Some([0, 0, w, h]),
            uv_gutter_source: Vec::new(),
            uv_inside_mask: Vec::new(),
            uv_strict_inside: Vec::new(),
            seams: UvSeams::default(),
            uv_gutter_key: (0, 0, 0),
            surface_version: live_preview::new_surface_version(),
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
            tile_has_gutter: Vec::new(),
            gutter_by_tile: Vec::new(),
            dirty_height_varied: false,
            eval_gutter_scratch: Vec::new(),
            eval_tiles_scratch: None,
            eval_dirty_ids_scratch: Vec::new(),
            eval_rects_scratch: Vec::new(),
            surface: SurfaceMap::default(),
            below_cache: None,
            last_edited_layer_id: None,
            last_eval_layer_passes: 0,
            recorded_strokes: Vec::new(),
            active_mask_records: Vec::new(),
            steps_cache: layer_steps::StepsCache::default(),
            active_records: Vec::new(),
            replaying_strokes: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            forgotten_edits: 0,
            cleared_redo: None,
            open_edit: None,
            history_budget: paint_memory::HISTORY_BUDGET,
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
        layer.forget_maps();
        self.mark_layer_dirty(layer_id);
        true
    }

    /// Changes how a layer blends with the ones below it.
    pub fn set_layer_props(&mut self, layer_id: u32, visible: bool, opacity: f32, blend_mode: LayerBlendMode, channels: PbrChannelMask) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false };
        let opacity = opacity.clamp(0.0, 1.0);
        if (layer.visible, layer.opacity, layer.blend_mode, layer.channels.0) == (visible, opacity, blend_mode, channels.0) {
            return true;
        }
        let shown = layer.shows();
        layer.visible = visible;
        layer.opacity = opacity;
        layer.blend_mode = blend_mode;
        if let MaterialLayerKind::Group { pass_through, .. } = &mut layer.kind {
            *pass_through = blend_mode == LayerBlendMode::PassThrough;
        }
        layer.channels = channels;
        if shown || layer.shows() {
            self.mark_layer_dirty(layer_id);
        }
        true
    }

    /// Sets how steep the bumps are that height makes in the normal map. Zero leaves the surface smooth.
    pub fn set_height_normal_strength(&mut self, strength: f32) -> bool {
        if !strength.is_finite() {
            return false;
        }
        let strength = strength.clamp(0.0, MAX_HEIGHT_NORMAL_STRENGTH);
        if strength != self.height_normal_strength {
            self.height_normal_strength = strength;
            self.mark_full_dirty();
        }
        true
    }

    /// Changes the filters that run over a layer's own maps.
    pub fn edit_layer_filters(&mut self, layer_id: u32, edit: impl FnOnce(&mut Vec<ChannelFilter>)) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false };
        edit(&mut layer.filters);
        layer.forget_maps();
        self.mark_full_dirty();
        true
    }

    /// Changes a layer's mask in a way that can show anywhere. Other layers keep what they have evaluated.
    pub fn edit_layer_mask(&mut self, layer_id: u32, edit: impl FnOnce(&mut MaskStack)) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false };
        edit(&mut layer.mask);
        layer.forget_mask();
        self.mark_full_dirty();
        true
    }

    /// Blends the texels again that a layer can change. Call it after an edit that leaves the layer's coverage as it was.
    pub fn mark_layer_dirty(&mut self, layer_id: u32) {
        let slots = self.dirty_tiles.tile_count();
        match find_layer_ref(&self.layers, layer_id) {
            Some(layer) => self.mark_changed_tiles(layer_id, (0..slots).filter(|&slot| layer.reaches(slot)).collect()),
            None => self.mark_full_dirty(),
        }
    }

    /// Blends the tiles again in which a layer has changed, apart from those that a group around it masks out.
    fn mark_changed_tiles(&mut self, layer_id: u32, mut tiles: Vec<usize>) {
        if self.layers.iter().any(|layer| layer.any(&|layer: &MaterialLayer| layer.mask.reads_anchor())) {
            return self.mark_full_dirty();
        }
        let mut around = &self.layers;
        while let Some(group) = around.iter().find(|layer| layer.id != layer_id && layer.contains(layer_id)) {
            let MaterialLayerKind::Group { children, .. } = &group.kind else { break };
            tiles.retain(|&tile| !group.masks_out(tile));
            around = children;
        }
        if self.mark_slots_dirty(tiles) {
            self.note_layer_edit(layer_id);
        }
    }

    /// Blends some tiles again after an edit that may have changed any layer in them.
    pub(crate) fn show_tiles(&mut self, tiles: Vec<u32>) {
        self.mark_slots_dirty(tiles.into_iter().map(|t| t as usize).collect());
        self.last_edited_layer_id = None;
        self.below_cache = None;
    }

    pub(crate) fn has_mesh_maps(&self) -> bool {
        !self.mesh_maps.is_empty()
    }

    /// Blends some tiles again. Returns false if it makes that all of them.
    fn mark_slots_dirty(&mut self, reached: Vec<usize>) -> bool {
        use crate::paint_tile_engine::DIRTY_TILE_SIZE;
        // One pass over everything beats many small ones, and needs no copy of the layers below.
        if reached.len() * 2 > self.dirty_tiles.tile_count() {
            self.mark_full_dirty();
            return false;
        }
        let columns = self.width.div_ceil(DIRTY_TILE_SIZE) as usize;
        for slot in reached {
            let (x0, y0) = ((slot % columns) as u32 * DIRTY_TILE_SIZE, (slot / columns) as u32 * DIRTY_TILE_SIZE);
            let [x1, y1] = [(x0 + DIRTY_TILE_SIZE).min(self.width), (y0 + DIRTY_TILE_SIZE).min(self.height)];
            self.dirty_rect = Some(match self.dirty_rect {
                Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
                None => [x0, y0, x1, y1],
            });
            self.dirty_tiles.mark_rect(x0, y0, x1, y1);
            self.dirty_channels = PACK_CH_ALL;
        }
        self.dirty_height_varied = true;
        true
    }

    /// The baked height map without the distance in its alpha, for export.
    pub fn export_baked_height(&self) -> Option<Tex2D> {
        let mut out = self.mesh_maps.get(&MeshMapKind::Height)?.to_tex2d();
        out.data.iter_mut().for_each(|texel| texel[3] = 1.0);
        Some(out)
    }

    /// The composited normal map with the green direction chosen for export.
    pub fn export_normal(&self) -> Tex2D {
        let mut out = self.composite.normal.to_tex2d();
        if self.normal_flip_green {
            for px in &mut out.data {
                px[1] = 1.0 - px[1];
            }
        }
        out
    }

    /// Extracts a single UDIM tile `(tile_u, tile_v)` from a composited channel (`0=BaseColor, 1=Metallic,
    /// 2=Roughness, 3=Height, 4=Normal, 5=AO, 6=Emissive,
    /// 7=baked height`) for standard `<name>.1001.png` UDIM export.
    pub fn extract_udim_tile_tex(&self, channel_code: u32, tile_u: u32, tile_v: u32) -> Option<Tex2D> {
        if tile_u >= self.udim_cols || tile_v >= self.udim_rows {
            return None;
        }
        let composite = &self.composite;
        let tile = (tile_u, tile_v);
        Some(match channel_code {
            0 => self.tile_of(&composite.base_color, tile),
            1 => self.tile_of(&composite.metallic, tile).to_tex2d(),
            2 => self.tile_of(&composite.roughness, tile).to_tex2d(),
            3 => self.tile_of(&composite.height, tile).to_tex2d(),
            4 => self.tile_of(&composite.normal, tile).to_tex2d(),
            5 => self.tile_of(&composite.ao, tile).to_tex2d(),
            6 => self.tile_of(&composite.emissive, tile).to_tex2d(),
            7 => {
                let mut height = self.tile_of(&self.mesh_maps.get(&MeshMapKind::Height)?.to_tex2d(), tile);
                height.data.iter_mut().for_each(|texel| texel[3] = 1.0);
                height
            }
            _ => return None,
        })
    }

    /// The largest number of the glow, and 1 for a glow that a picture can hold as it is. Exported pictures are divided by it.
    pub fn glow_strength(&self) -> f32 {
        self.composite.emissive.data.iter().flatten().copied().filter(|v| v.is_finite()).fold(1.0, f32::max)
    }

    /// Makes room in [`extract_udim_tile_tex`](Self::extract_udim_tile_tex) or a whole texture of the glow for what is above 1.
    pub fn fit_glow(&self, mut glow: Tex2D) -> Tex2D {
        let strength = self.glow_strength();
        if strength > 1.0 {
            glow.data.iter_mut().for_each(|px| px[..3].iter_mut().for_each(|v| *v /= strength));
        }
        glow
    }

    /// The part of a whole texture that belongs to one UV tile, with the space between the UV islands filled.
    pub(crate) fn tile_of<const N: usize>(&self, whole: &Texture<N>, (tile_u, tile_v): (u32, u32)) -> Texture<N> {
        if (whole.width, whole.height) != (self.width, self.height) {
            return whole.clone();
        }
        let (width, height) = (self.tile_width(), self.tile_height());
        let first = (tile_u * width) as usize;
        let rows = whole.data.chunks_exact(self.width as usize).skip((tile_v * height) as usize).take(height as usize);
        let mut tile = Texture { width, height, data: rows.flat_map(|row| &row[first..first + width as usize]).copied().collect() };
        self.fill_tile_gaps(&mut tile, (tile_u, tile_v));
        tile
    }

    /// O(1) UV fingerprint (64 strided samples directly on raw Corner/Vertex UV0, zero full-mesh copy).
    fn uv_fingerprint(mesh: &Mesh) -> (usize, usize, u64) {
        Self::layout_key(&mesh.geom, &mesh.attrs)
    }

    /// Tells UV layouts apart: vertices, triangles, and a hash of some UVs. A layout made by a remesh
    /// also brings its name, since it may differ from the last one in a few faces only.
    pub(crate) fn layout_key(geom: &crate::geometry::GeometryStore, attrs: &crate::attr::AttributeStore) -> (usize, usize, u64) {
        let (tc, vc) = (geom.tri_count(), geom.vertex_count());
        let raw_corner = attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| !u.is_empty());
        let raw_vert = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0).filter(|u| !u.is_empty());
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
        if let Some(crate::attr::AttrColumn::U64(name)) = attrs.get(AttrDomain::Mesh, crate::dynamesh::paint::LAYOUT_ATTR) {
            h_val = name.iter().fold(h_val, |h, n| (h ^ n).wrapping_mul(0x100_0000_01b3));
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
        let moved = self.uv_gutter_key != (0, 0, 0);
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
        let corners_of = |t: usize| -> Option<[[f32; 2]; 3]> {
            let tb = t * 3;
            if let Some(cu) = uv_slice {
                return Some([cu[tb], cu[tb + 1], cu[tb + 2]]);
            }
            let vu = vert_uvs?;
            let corner = |k: usize| vu.get(g.tri_indices[tb + k] as usize).copied();
            Some([corner(0)?, corner(1)?, corner(2)?])
        };
        let inside_p = inside.as_mut_ptr() as usize;
        let strict_p = strict_inside.as_mut_ptr() as usize;
        parallel_for(tc, (tc / 64).clamp(1, 256), |start, end| {
            // SAFETY: the texel lies in the texture, and both maps outlive the loop, which only stores to them atomically.
            let set = |map: usize, texel: usize| unsafe { AtomicU8::from_ptr((map as *mut u8).add(texel)).store(1, Ordering::Relaxed) };
            for t in start..end {
                let Some(uvs) = corners_of(t) else { continue };
                let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, cols, rows);
                stamp_inside([p0, p1, p2], w, h, |strict, texel| {
                    if strict {
                        set(strict_p, texel);
                    }
                    set(inside_p, texel);
                });
            }
        });

        #[derive(Clone, Copy)]
        struct SeamEdgeHalf {
            p0: [f32; 2],
            p1: [f32; 2],
            opp: [f32; 2],
            dir: [f32; 2],
            inward: [f32; 2],
        }
        let mut seam_pairs: Vec<SeamPair> = Vec::new();
        // Seams join edges with the same two vertices that lie apart in the atlas.
        if self.seam_blend_px > 0 || tc <= SEAMS_UP_TO {
            let half_at = |corner: u32| -> Option<SeamEdgeHalf> {
                let (t, e) = (corner as usize / 3, corner as usize % 3);
                let pts = tri_uvs_to_atlas_px(corners_of(t)?, w, h, cols, rows);
                let (e1, opp) = ((e + 1) % 3, (e + 2) % 3);
                let ordered = g.tri_indices[t * 3 + e] < g.tri_indices[t * 3 + e1];
                let (ep0, ep1) = if ordered { (pts[e], pts[e1]) } else { (pts[e1], pts[e]) };
                let edx = ep1[0] - ep0[0];
                let edy = ep1[1] - ep0[1];
                let elen = (edx * edx + edy * edy).sqrt().max(1e-5);
                let mut nrm = [-edy / elen, edx / elen];
                let mid = [(ep0[0] + ep1[0]) * 0.5, (ep0[1] + ep1[1]) * 0.5];
                let to_opp = [pts[opp][0] - mid[0], pts[opp][1] - mid[1]];
                if nrm[0] * to_opp[0] + nrm[1] * to_opp[1] < 0.0 {
                    nrm = [-nrm[0], -nrm[1]];
                }
                Some(SeamEdgeHalf {
                    p0: ep0,
                    p1: ep1,
                    opp: pts[opp],
                    dir: [edx / elen, edy / elen],
                    inward: nrm,
                })
            };
            let mut edges: Vec<(u64, u32)> = Vec::with_capacity(tc * 3);
            for t in 0..tc {
                let Some(uvs) = corners_of(t) else { continue };
                let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, cols, rows);
                if ((p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])).abs() < 1e-8 {
                    continue;
                }
                for e in 0..3 {
                    let (a, b) = (g.tri_indices[t * 3 + e], g.tri_indices[t * 3 + (e + 1) % 3]);
                    edges.push((u64::from(a.min(b)) << 32 | u64::from(a.max(b)), (t * 3 + e) as u32));
                }
            }
            edges.sort_unstable();
            let mut twins: Vec<(u32, u32)> = Vec::new();
            for same in edges.chunk_by(|a, b| a.0 == b.0) {
                twins.extend(same.chunks_exact(2).map(|pair| (pair[1].1, pair[0].1)));
            }
            twins.sort_unstable();
            for (half, other) in twins {
                let (Some(half), Some(other)) = (half_at(half), half_at(other)) else { continue };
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
                            seam_pairs.push([
                                SeamSide { texel: idx_a as u32, along: other.dir, inward: other.inward },
                                SeamSide { texel: idx_b as u32, along: half.dir, inward: half.inward },
                            ]);
                        }
                    }
                }
            }
        }

        // 8-pass 8-connected BFS strictly from `strict_inside` UV island borders outward into EVERY
        // exterior/gutter pixel (strictly per UDIM tile!), so PolygonFill, Paint, and Mask never leak grey seams.
        let mut gutter_src = vec![u32::MAX; total];
        let strict = strict_inside.as_slice();
        let borders = std::sync::Mutex::new(Vec::new());
        parallel_for(hu, 64, |from, to| {
            let mut found: Vec<u32> = Vec::new();
            for py in from..to {
                // Rows and columns of the same UDIM tile.
                let ty = py / tile_h as usize * tile_h as usize;
                let near_rows = py.saturating_sub(1).max(ty)..(py + 2).min(ty + tile_h as usize).min(hu);
                let solid = |x0: usize, x1: usize| near_rows.clone().all(|y| strict[y * wu + x0..y * wu + x1].iter().fold(1, |all, v| all & v) != 0);
                let row = &strict[py * wu..(py + 1) * wu];
                for (x0, x1) in tile_columns(0, wu) {
                    if row[x0..x1].iter().fold(0, |any, v| any | v) == 0 || solid(x0.saturating_sub(1), (x1 + 1).min(wu)) {
                        continue;
                    }
                    for px in (x0..x1).filter(|&px| row[px] != 0) {
                        let tx = px / tile_w as usize * tile_w as usize;
                        if !solid(px.saturating_sub(1).max(tx), (px + 2).min(tx + tile_w as usize).min(wu)) {
                            found.push((py * wu + px) as u32);
                        }
                    }
                }
            }
            borders.lock().unwrap_or_else(|e| e.into_inner()).push((from, found));
        });
        let mut borders = borders.into_inner().unwrap_or_else(|e| e.into_inner());
        borders.sort_unstable_by_key(|(from, _)| *from);
        let mut frontier: Vec<u32> = borders.into_iter().flat_map(|(_, found)| found).collect();
        let mut next_frontier: Vec<u32> = Vec::new();
        let mut padded: Vec<u32> = Vec::new();
        let w_pow2 = wu.is_power_of_two();
        let w_mask = wu.saturating_sub(1);
        let w_shift = wu.trailing_zeros();
        let single_tile = cols == 1 && rows == 1;
        let wi = wu as i32;
        let hi = hu as i32;
        for _pass in 0..GUTTER_PASSES {
            next_frontier.clear();
            for &cur in &frontier {
                let ci = cur as usize;
                let root_src = if strict_inside[ci] != 0 { cur } else { gutter_src[ci] };
                if root_src == u32::MAX {
                    continue;
                }
                let (cx, cy) = if w_pow2 {
                    ((ci & w_mask) as i32, (ci >> w_shift) as i32)
                } else {
                    ((ci % wu) as i32, (ci / wu) as i32)
                };
                let (x_lo, x_hi, y_lo, y_hi) = if single_tile {
                    (0, wi, 0, hi)
                } else {
                    let tx0 = (cx / tile_w) * tile_w;
                    let ty0 = (cy / tile_h) * tile_h;
                    (tx0, (tx0 + tile_w).min(wi), ty0, (ty0 + tile_h).min(hi))
                };
                for (dx, dy) in GUTTER_STEPS {
                    let nx = cx + dx;
                    let ny = cy + dy;
                    if nx < x_lo || nx >= x_hi || ny < y_lo || ny >= y_hi {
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
            padded.extend_from_slice(&next_frontier);
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
        padded.sort_unstable();
        self.index_gutter(padded.iter().map(|&dst| (dst, gutter_src[dst as usize])));
        self.uv_inside_mask = inside;
        self.uv_strict_inside = strict_inside;
        let frame = SeamFrame { size: (w, h), udim: (tile_w as u32, tile_h as u32) };
        self.seams = UvSeams::new(seam_pairs, frame, &self.composite);
        self.uv_gutter_source = gutter_src;
        self.surface_version = live_preview::new_surface_version();
        if moved {
            // The texels around the islands copy others now.
            self.mark_full_dirty();
        }
    }

    /// Does what [`Self::sync_uv_gutter`] would, for a mesh of which some triangles have other UVs than
    /// before. `was` is the [`Self::layout_key`] it had. Texels were let go in the tiles `emptied` only,
    /// and changes lie in `touched`, which includes those. `triangles` holds the UVs of all that is new
    /// and of all that reaches an emptied tile. Without what it needs this does nothing, and the next
    /// sync looks at the whole mesh.
    pub(crate) fn patch_uv_gutter(
        &mut self,
        was: (usize, usize, u64),
        geom: &crate::geometry::GeometryStore,
        attrs: &crate::attr::AttributeStore,
        emptied: &[u32],
        touched: &[u32],
        triangles: &[[[f32; 2]; 3]],
    ) {
        const SIDE: usize = crate::paint_tile_engine::DIRTY_TILE_SIZE as usize;
        let (w, h) = (self.width as usize, self.height as usize);
        let (total, cols, rows) = (w * h, self.dirty_tiles.cols as usize, self.dirty_tiles.rows as usize);
        // A small mesh has seams to join, which are not kept by tile.
        let follows = self.uv_gutter_key == was
            && [&self.uv_inside_mask, &self.uv_strict_inside].iter().all(|map| map.len() == total)
            && self.uv_gutter_source.len() == total
            && self.gutter_by_tile.len() == cols * rows
            && self.seams.is_empty()
            && self.seam_blend_px == 0
            && was.1.min(geom.tri_count()) > SEAMS_UP_TO
            && self.udim_cols * self.udim_rows == 1;
        if !follows {
            return;
        }
        let rect = |tile: usize| {
            let (x, y) = (tile % cols * SIDE, tile / cols * SIDE);
            (x..(x + SIDE).min(w), y..(y + SIDE).min(h))
        };
        let part = |map: &[u8], tile: usize| -> Vec<u8> {
            let (xs, ys) = rect(tile);
            ys.flat_map(|y| map[y * w + xs.start..y * w + xs.end].iter().copied()).collect()
        };
        let before: Vec<[Vec<u8>; 2]> = touched.iter().map(|&t| [part(&self.uv_strict_inside, t as usize), part(&self.uv_inside_mask, t as usize)]).collect();
        for &tile in emptied {
            let (xs, ys) = rect(tile as usize);
            for y in ys {
                self.uv_strict_inside[y * w + xs.start..y * w + xs.end].fill(0);
                self.uv_inside_mask[y * w + xs.start..y * w + xs.end].fill(0);
            }
        }
        let (strict_p, inside_p) = (self.uv_strict_inside.as_mut_ptr() as usize, self.uv_inside_mask.as_mut_ptr() as usize);
        parallel_for(triangles.len(), 1024, |from, to| {
            // SAFETY: the texel lies in the texture, and both maps outlive the loop, which only stores to them atomically.
            let set = |map: usize, texel: usize| unsafe { AtomicU8::from_ptr((map as *mut u8).add(texel)).store(1, Ordering::Relaxed) };
            for &uvs in &triangles[from..to] {
                stamp_inside(tri_uvs_to_atlas_px(uvs, w as u32, h as u32, 1, 1), w as u32, h as u32, |strict, texel| {
                    if strict {
                        set(strict_p, texel);
                    }
                    set(inside_p, texel);
                });
            }
        });
        // The tiles to blend again, and those whose gutter can differ: it reaches 8 texels out.
        let mut shown = vec![false; cols * rows];
        let mut gutter = vec![false; cols * rows];
        let widen = |tiles: &[bool]| -> Vec<bool> {
            let mut out = tiles.to_vec();
            for t in (0..tiles.len()).filter(|&t| tiles[t]) {
                let (x, y) = (t % cols, t / cols);
                for ny in y.saturating_sub(1)..(y + 2).min(rows) {
                    out[ny * cols + x.saturating_sub(1)..ny * cols + (x + 2).min(cols)].fill(true);
                }
            }
            out
        };
        for (&tile, [strict, inside]) in touched.iter().zip(&before) {
            gutter[tile as usize] = part(&self.uv_strict_inside, tile as usize) != *strict;
            shown[tile as usize] = gutter[tile as usize] || part(&self.uv_inside_mask, tile as usize) != *inside;
        }
        let gutter = widen(&gutter);
        // One tile more, so that what flows into those tiles is as it would be with all of them.
        let mut slot = vec![u32::MAX; cols * rows];
        let near: Vec<usize> = widen(&gutter).iter().enumerate().filter(|(_, near)| **near).map(|(t, _)| t).collect();
        near.iter().enumerate().for_each(|(n, &t)| slot[t] = n as u32);
        let place = |x: usize, y: usize| {
            let slot = slot[y / SIDE * cols + x / SIDE];
            (slot != u32::MAX).then(|| slot as usize * SIDE * SIDE + y % SIDE * SIDE + x % SIDE)
        };
        let strict = self.uv_strict_inside.as_slice();
        let found = std::sync::Mutex::new(Vec::new());
        parallel_for(near.len(), 8, |from, to| {
            let mut mine: Vec<u32> = Vec::new();
            for &tile in &near[from..to] {
                let (xs, ys) = rect(tile);
                for y in ys {
                    let near_rows = y.saturating_sub(1)..(y + 2).min(h);
                    let row = &strict[y * w..(y + 1) * w];
                    for x in xs.clone().filter(|&x| row[x] != 0) {
                        let (x0, x1) = (x.saturating_sub(1), (x + 2).min(w));
                        if near_rows.clone().any(|y| strict[y * w + x0..y * w + x1].contains(&0)) {
                            mine.push((y * w + x) as u32);
                        }
                    }
                }
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        });
        let mut frontier = found.into_inner().unwrap_or_else(|e| e.into_inner());
        frontier.sort_unstable();
        let mut source = vec![u32::MAX; near.len() * SIDE * SIDE];
        let mut next: Vec<u32> = Vec::new();
        for _ in 0..GUTTER_PASSES {
            next.clear();
            for &cur in &frontier {
                let (x, y) = (cur as usize % w, cur as usize / w);
                let root = if strict[cur as usize] != 0 { cur } else { place(x, y).map_or(u32::MAX, |at| source[at]) };
                if root == u32::MAX {
                    continue;
                }
                for (dx, dy) in GUTTER_STEPS {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    let to = ny as usize * w + nx as usize;
                    if let Some(at) = place(nx as usize, ny as usize).filter(|&at| strict[to] == 0 && source[at] == u32::MAX) {
                        source[at] = root;
                        next.push(to as u32);
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next);
        }
        let mut changed = vec![false; cols * rows];
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for tile in (0..cols * rows).filter(|&t| gutter[t]) {
            let (xs, ys) = rect(tile);
            let from = pairs.len();
            for y in ys {
                for x in xs.clone() {
                    let now = place(x, y).map_or(u32::MAX, |at| source[at]);
                    let was = &mut self.uv_gutter_source[y * w + x];
                    changed[tile] |= *was != now;
                    *was = now;
                    if now != u32::MAX {
                        pairs.push(((y * w + x) as u32, now));
                    }
                }
            }
            if !changed[tile] {
                pairs.truncate(from);
            }
        }
        let tile_of = |texel: u32| texel as usize / w / SIDE * cols + texel as usize % w / SIDE;
        let buckets: Vec<usize> = widen(&changed).iter().enumerate().filter(|(_, near)| **near).map(|(t, _)| t).collect();
        for &t in &buckets {
            self.gutter_by_tile[t].retain(|&(dst, _)| !changed[tile_of(dst)]);
        }
        for t in (0..cols * rows).filter(|&t| changed[t]) {
            self.tile_has_gutter[t] = 0;
        }
        for (dst, src) in pairs {
            let (dt, st) = (tile_of(dst), tile_of(src));
            self.tile_has_gutter[dt] = 1;
            self.gutter_by_tile[dt].push((dst, src));
            if st != dt {
                self.gutter_by_tile[st].push((dst, src));
            }
        }
        for &t in &buckets {
            self.gutter_by_tile[t].sort_unstable();
        }
        self.uv_gutter_key = Self::layout_key(geom, attrs);
        self.surface_version = live_preview::new_surface_version();
        self.show_tiles((0..(cols * rows) as u32).filter(|&t| shown[t as usize] || changed[t as usize]).collect());
    }

    /// Compares what is kept about the texture's borders with what a sync from scratch finds.
    #[cfg(test)]
    pub(crate) fn gutter_is_exact(&self, mesh: &Mesh) -> bool {
        let mut whole = self.clone();
        whole.uv_gutter_key = (0, 0, 0);
        whole.sync_uv_gutter(mesh);
        self.uv_gutter_key == whole.uv_gutter_key
            && self.uv_inside_mask == whole.uv_inside_mask
            && self.uv_strict_inside == whole.uv_strict_inside
            && self.uv_gutter_source == whole.uv_gutter_source
            && self.tile_has_gutter == whole.tile_has_gutter
            && self.gutter_by_tile == whole.gutter_by_tile
    }

    /// Sorts the `(gutter texel, its source)` pairs by the tiles that they touch.
    fn index_gutter(&mut self, pairs: impl Iterator<Item = (u32, u32)>) {
        let (width, tile_cols) = (self.width as usize, self.dirty_tiles.cols as usize);
        let tiles = tile_cols * self.dirty_tiles.rows as usize;
        let mut tile_has_gutter = vec![0u8; tiles];
        let mut gutter_by_tile: Vec<Vec<(u32, u32)>> = vec![Vec::new(); tiles];
        let tile_of = |texel: usize| ((texel / width) >> DIRTY_TILE_SHIFT) * tile_cols + ((texel % width) >> DIRTY_TILE_SHIFT);
        for (dst, src) in pairs {
            let (dt, st) = (tile_of(dst as usize), tile_of(src as usize));
            tile_has_gutter[dt] = 1;
            gutter_by_tile[dt].push((dst, src));
            if st != dt {
                gutter_by_tile[st].push((dst, src));
            }
        }
        self.tile_has_gutter = tile_has_gutter;
        self.gutter_by_tile = gutter_by_tile;
    }

    /// Captures a structural snapshot of the entire layer/mask hierarchy onto the undo stack
    /// (used before adding/removing/reordering layers, adding/clearing/inverting masks, or applying filters).
    pub fn push_structural_undo_snapshot(&mut self) {
        const MAX_STRUCTURAL_UNDO: usize = 200;
        let layers = clone_layers_for_undo(&self.layers);
        self.push_structure_undo(0, layers, self.next_id);
        self.forget_oldest_edits(self.undo_stack.len().saturating_sub(MAX_STRUCTURAL_UNDO));
    }

    fn push_structure_undo(&mut self, layer_id: u32, layers: Vec<MaterialLayer>, next_id: u32) {
        let dims = (self.width, self.height, self.udim_cols, self.udim_rows);
        let change = UndoChange::Structure { layers, next_id, dims, mesh_maps: None, height_normal_strength: self.height_normal_strength };
        self.undo_stack.push(MaterialUndoPatch { layer_id, change, strokes: StrokeRecords::Kept(0), steps: None });
        self.set_redo_aside(self.history_position() - 1);
        self.trim_history();
    }

    /// Records what changed in a layer's textures since `before`.
    fn push_texel_undo(&mut self, layer_id: u32, before: &LayerTexels) {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return };
        let change = UndoChange::Tiles(before.replaced_in(layer));
        let steps = Some(layer.kept_steps());
        layer.settle_steps();
        self.undo_stack.push(MaterialUndoPatch { layer_id, change, strokes: StrokeRecords::Kept(0), steps });
        self.set_redo_aside(self.history_position() - 1);
        self.trim_history();
    }

    /// The angle for `brush_angle_rad` that points the top of the tip along `ahead`. `at` is where the next dab goes.
    /// The stroke's copies point along theirs with the same angle.
    pub fn path_angle(&self, mesh: &Mesh, at: [f32; 3], ahead: [f32; 3], radius: f32) -> f32 {
        let begun = self.stroke_anchors.first().copied();
        let frame = begun.unwrap_or_else(|| stroke_frames(mesh, &[at], radius, SymmetryFlags::NONE, 1, 1)[0]);
        let (across, along) = (dot3(ahead, frame.tangent), dot3(ahead, frame.bitangent));
        if across == 0.0 && along == 0.0 { 0.0 } else { across.atan2(along) }
    }

    /// Starts an atomic interactive paint or mask stroke on `layer_id` so every dab before `end_paint_stroke()`
    /// collapses into a single O(dirty) `MaterialUndoPatch`.
    pub fn begin_paint_stroke(&mut self, layer_id: u32) -> bool {
        if self.stroke_undo.is_some() {
            self.end_paint_stroke();
        }
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return false;
        };
        layer.settle_steps();
        let (before, mask, steps) = (LayerTexels::of(layer), layer.mask.clone(), layer.kept_steps());
        self.stroke_anchors.clear();
        self.active_records.clear();
        self.active_mask_records.clear();
        self.stroke_undo = Some(ActivePaintStrokeUndo { layer_id, before, mask, steps, rect: None, structural_snapshot: None });
        true
    }

    /// Finalizes the active interactive paint or mask stroke into a single O(dirty) undo patch.
    pub fn end_paint_stroke(&mut self) -> bool {
        self.stroke_anchors.clear();
        let records = std::mem::take(&mut self.active_records);
        let mask_records = std::mem::take(&mut self.active_mask_records);
        let Some(stroke) = self.stroke_undo.take() else { return false; };
        let layer_id = stroke.layer_id;
        let (before, mask_before, steps) = (stroke.before.clone(), stroke.mask_before(), stroke.steps.clone());
        // Nothing was painted, so nothing is there to be painted again, or to be undone.
        let Some(change) = self.stroke_change(stroke) else { return false };
        if let Some(layer) = find_layer_mut(&mut self.layers, layer_id) {
            if !records.is_empty() {
                layer.add_painted(false, StepKind::Painted(std::sync::Arc::new(records)), || (0.0, before.painted()));
            }
            if !mask_records.is_empty() {
                let blank = layer.mask.bitmap.as_ref().map_or(0.0, |bitmap| bitmap.blank_value()[0]);
                layer.add_painted(true, StepKind::PaintedMask(std::sync::Arc::new(mask_records)), || mask_before.unwrap_or((blank, None)));
            }
            layer.settle_steps();
        }
        let steps = matches!(change, UndoChange::Tiles(_)).then_some(steps);
        self.undo_stack.push(MaterialUndoPatch { layer_id, change, strokes: StrokeRecords::Kept(0), steps });
        self.set_redo_aside(self.history_position() - 1);
        self.trim_history();
        true
    }

    /// Takes back the open stroke as if it had never begun. The undo and redo history stay as they were.
    pub fn cancel_paint_stroke(&mut self) -> bool {
        self.stroke_anchors.clear();
        self.active_records.clear();
        self.active_mask_records.clear();
        let Some(mut stroke) = self.stroke_undo.take() else { return false; };
        let layer_id = stroke.layer_id;
        let (mask, texels) = (std::mem::take(&mut stroke.mask), stroke.before.clone());
        let undone = self
            .stroke_change(stroke)
            .and_then(|change| self.apply_undo_patch(MaterialUndoPatch { layer_id, change, strokes: StrokeRecords::Kept(0), steps: None }))
            .is_some();
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return undone };
        // The first paint in a channel allocates its plane, which isn't kept either.
        if let (Some(paint), MaterialLayerKind::Paint { channels, paint_alpha }) = (texels.paint, &mut layer.kind) {
            (*channels, *paint_alpha) = paint;
        }
        // The first stroke on a mask creates its bitmap, and bakes its generators into it.
        let created = layer.mask.bitmap.is_some() && mask.bitmap.is_none();
        let reshaped = created || layer.mask.enabled != mask.enabled;
        layer.mask = mask;
        if !reshaped {
            return undone;
        }
        self.below_cache = None;
        self.invalidate_layer_caches();
        true
    }

    /// What a stroke changed, or nothing when it left no mark.
    fn stroke_change(&self, stroke: ActivePaintStrokeUndo) -> Option<UndoChange> {
        if let Some((layers, next_id)) = stroke.structural_snapshot {
            let dims = (self.width, self.height, self.udim_cols, self.udim_rows);
            return Some(UndoChange::Structure { layers, next_id, dims, mesh_maps: None, height_normal_strength: self.height_normal_strength });
        }
        let replaced = stroke.before.replaced_in(find_layer_ref(&self.layers, stroke.layer_id)?);
        (stroke.rect.is_some() || !replaced.is_empty()).then_some(UndoChange::Tiles(replaced))
    }

    /// The strokes of the paint brush, one for each change of its pen or settings.
    pub fn stroke_records(&self) -> Vec<RecordedPaintStroke> {
        let mut records = self.recorded_strokes.clone();
        for (layer_id, _, steps) in layer_steps::all_steps(&self.layers) {
            let painted = steps.steps.iter().filter_map(|step| if let StepKind::Painted(records) = &step.kind { Some(records) } else { None });
            records.extend(painted.flat_map(|painted| painted.iter()).map(|record| RecordedPaintStroke { layer_id, ..record.clone() }));
        }
        records
    }

    /// Strokes that painting on another texture size or UV layout would repeat.
    pub fn stroke_count(&self) -> usize {
        self.recorded_strokes.iter().filter(|stroke| !stroke.continues).count() + layer_steps::count_strokes(&self.layers)
    }

    fn record_paint(&mut self, mut record: RecordedPaintStroke) {
        if self.replaying_strokes || self.stroke_undo.as_ref().map(|u| u.layer_id) != Some(record.layer_id) {
            return;
        }
        match self.active_records.last_mut() {
            Some(last) if last.same_settings(&record) => last.dabs.append(&mut record.dabs),
            last => {
                record.continues = last.is_some();
                self.active_records.push(record);
            }
        }
    }

    fn record_mask_paint(&mut self, record: MaskStroke) {
        if !self.active_mask_records.last_mut().is_some_and(|last| last.goes_on_with(&record)) {
            self.active_mask_records.push(record);
        }
    }

    /// Evaluates any pending dirty region and packs ONLY the changed sub-rect directly into caller-owned
    /// top-down `0xAARRGGBB` BaseColor (sRGB), AORM (linear AO/Roughness/Metallic), and optional Normal + Emissive
    /// buffers with zero heap allocations. Returns the flipped top-down dirty rect `[x, y, width, height]`.
    pub fn pack_dirty_pbr_argb_flipped(
        &mut self,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        out_normal: Option<&mut [u32]>,
        out_emissive: Option<&mut [u32]>,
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
        let mut images = Images { base: Some(out_base), aorm: Some(out_aorm), normal: out_normal, emissive: out_emissive };
        texture_pack::pack_direct(&self.composite, (w, h), &[[x0, y0, x1, y1]], &mut images, true);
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

    /// Blends what is pending and packs it into images that hold what the last call left there. Returns how many of
    /// `out_rects` it filled with `[x, y, w, h]`, and the `PACK_CH_*` bits of the images it changed. Those rectangles hold
    /// every pixel that changed. `full_repack` is for images with unknown content: it writes and reports all of them.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_dirty_pbr_tiles_argb_flipped(
        &mut self,
        out_base: &mut [u32],
        out_aorm: &mut [u32],
        out_normal: Option<&mut [u32]>,
        out_emissive: Option<&mut [u32]>,
        out_rects: &mut [[u32; 4]],
        full_repack: bool,
    ) -> (u32, u32) {
        let (w, h) = (self.width, self.height);
        let mut images = Images { base: Some(out_base), aorm: Some(out_aorm), normal: out_normal, emissive: out_emissive };
        if !images.fit((w, h)) || out_rects.is_empty() {
            return (0, 0);
        }
        if self.dirty_rect.is_some() || !self.dirty_tiles.is_empty() {
            self.evaluate_dirty();
        }
        let pending = std::mem::replace(&mut self.last_eval_channels, 0);
        self.last_eval_rect = None;
        let mut rects = std::mem::take(&mut self.eval_rects_scratch);
        rects.clear();
        self.last_eval_tiles.collect_merged_rects(&mut rects);
        self.last_eval_tiles.clear();
        if full_repack {
            self.eval_rects_scratch = rects;
            texture_pack::pack_direct(&self.composite, (w, h), &[[0, 0, w, h]], &mut images, false);
            out_rects[0] = [0, 0, w, h];
            return (1, PACK_CH_ALL);
        }
        let pending = if pending == 0 { PACK_CH_ALL } else { pending };
        if pending & PACK_CH_BASE == 0 {
            images.base = None;
        }
        // The normal comes from the height, which the second image holds.
        if pending & (PACK_CH_AORM | PACK_CH_NORMAL) == 0 {
            images.aorm = None;
        }
        if pending & PACK_CH_NORMAL == 0 {
            images.normal = None;
        }
        if pending & PACK_CH_EMISSIVE == 0 {
            images.emissive = None;
        }
        let packed = texture_pack::pack(&self.composite, (w, h), &rects, &mut images, false);
        let mut channels = packed.iter().fold(0, |all, (_, changed)| all | changed);
        // Callers pack custom channels over the same rectangles, and one of those goes into the first image.
        if self.custom_channels.is_empty() {
            // Reuse `self.last_eval_tiles` (just cleared above) to avoid allocating a fresh `DirtyTileGrid` per paint frame.
            packed.iter().filter(|(_, changed)| *changed != 0).for_each(|([x, y, ..], _)| self.last_eval_tiles.mark_pixel(*x, *y));
            self.last_eval_tiles.collect_merged_rects(&mut rects);
            self.last_eval_tiles.clear();
        } else if !rects.is_empty() {
            channels |= PACK_CH_BASE;
        }
        texture_pack::join(&mut rects, out_rects.len());
        let rect_count = rects.len() as u32;
        for (out, [x0, y0, x1, y1]) in out_rects.iter_mut().zip(&rects) {
            *out = [*x0, h - y1, x1 - x0, y1 - y0];
        }
        self.eval_rects_scratch = rects;
        (rect_count, channels)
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
                if names.iter().any(|&n| k.eq_ignore_ascii_case(n)) { Some(v.data.as_slice()) } else { None }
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
        let lobes_p = out_openpbr.as_mut_ptr() as usize;
        let base_info = out_base.as_deref_mut().map(|b| (b.as_mut_ptr() as usize, b.len()));
        for &[rx0, ry0, rx1, ry1] in rects {
            let x0 = rx0.min(w) as usize;
            let x1 = rx1.min(w) as usize;
            let y0 = ry0.min(h) as usize;
            let y1 = ry1.min(h) as usize;
            let rows = y1.saturating_sub(y0);
            let cols = x1.saturating_sub(x0);
            if rows == 0 || cols == 0 {
                continue;
            }
            let pack_band = |r0: usize, r1: usize| unsafe {
                let lobes_ptr = lobes_p as *mut u32;
                let base_pair = opacity.zip(base_info);
                for dy in r0..r1 {
                    let y = y0 + dy;
                    let src_row = y * wu;
                    let dst_row = (h as usize - 1 - y) * wu;
                    if has_lobes {
                        for x in x0..x1 {
                            let si = src_row + x;
                            let di = dst_row + x;
                            let cw = coat.map_or(0u32, |d| linear_to_u8(d[si][0]));
                            let cr = coat_r.map_or(26u32, |d| linear_to_u8(d[si][0])); // default 0.10
                            let fw = fuzz.map_or(0u32, |d| linear_to_u8(d[si][0]));
                            let sw = sss.map_or(0u32, |d| linear_to_u8(d[si][0]));
                            *lobes_ptr.add(di) = (sw << 24) | (cw << 16) | (cr << 8) | fw;
                        }
                    }
                    if let Some((op_d, (base_p, base_len))) = base_pair {
                        let base_ptr = base_p as *mut u32;
                        for x in x0..x1 {
                            let si = src_row + x;
                            let di = dst_row + x;
                            if di < base_len {
                                let a = linear_to_u8(op_d[si][0]);
                                let prev = *base_ptr.add(di);
                                *base_ptr.add(di) = (a << 24) | (prev & 0x00FF_FFFF);
                            }
                        }
                    }
                }
            };
            if rows * cols >= 4_096 && rows >= 8 {
                parallel_for(rows, 8, pack_band);
            } else {
                pack_band(0, rows);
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
                            .or_insert_with(|| TiledTex::new(w, h, [def[0], def[1], def[2], 0.0]));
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
            layer.forget_maps();
            self.mark_layer_dirty(layer_id);
            true
        } else {
            false
        }
    }

    /// Assigns (or clears when `None`) a full evaluated multi-channel PBR texture set onto a `Fill` layer.
    pub fn set_fill_pbr_maps(&mut self, layer_id: u32, pbr_maps: Option<PbrTextureSet>) -> bool {
        self.set_fill_maps(layer_id, pbr_maps.map(|maps| FillMaps::Float(std::sync::Arc::new(maps))))
    }

    /// Gives a `Fill` layer packed maps, shared with every fill and mask that has the same ones.
    pub fn set_fill_packed_maps(&mut self, layer_id: u32, maps: PackedPbrMaps) -> bool {
        let shared = find_maps(&self.layers, &maps).unwrap_or_else(|| std::sync::Arc::new(maps));
        self.set_fill_maps(layer_id, Some(FillMaps::Packed(shared)))
    }

    /// Notes what a `Fill` layer shows on the faces of a material slot. Counts until the next step of the
    /// history: [`Self::join_slot_maps`] or a remesh makes one set of maps of them.
    pub fn set_slot_maps(&mut self, layer_id: u32, slot: u32, maps: PackedPbrMaps) {
        let step = self.history_position();
        let same = self.slot_maps.take().filter(|s| s.layer == layer_id && s.step == step);
        let mut slots = same.map_or_else(|| SlotMaps { layer: layer_id, step, maps: Default::default() }, std::sync::Arc::unwrap_or_clone);
        slots.maps.insert(slot, maps);
        self.slot_maps = Some(std::sync::Arc::new(slots));
    }

    /// Edge of a `Fill` layer's square source maps, and the edge that gives every texel of the texture set
    /// its own detail at the layer's tiling. Nothing for a layer without maps.
    pub fn fill_map_detail(&mut self, layer_id: u32) -> Option<(u32, u32)> {
        let tile = (self.width / self.udim_cols.max(1)).max(self.height / self.udim_rows.max(1));
        let layer = find_layer_mut(&mut self.layers, layer_id)?;
        let MaterialLayerKind::Fill { maps: Some(maps), .. } = &layer.kind else { return None };
        let (width, height) = maps.size();
        let wanted = (tile as f32 / layer.projection_tiling.max(0.05)).ceil() as u32;
        Some((width.max(height), wanted.max(1).next_power_of_two()))
    }

    fn set_fill_maps(&mut self, layer_id: u32, new_maps: Option<FillMaps>) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false; };
        if let MaterialLayerKind::Fill { maps, .. } = &mut layer.kind {
            *maps = new_maps;
            layer.forget_maps();
            self.mark_layer_dirty(layer_id);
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
        if !self.replaying_strokes && self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            let first = self.active_records.first();
            // The way the surface has to face is part of the stroke, wherever it comes from.
            let brush = match brush.front_face_normal.or(self.brush_front_face) {
                Some(_) if brush.front_face_normal.is_some() => brush,
                front_face_normal => MultiChannelBrush { front_face_normal, front_face_min_dot: 0.05, ..brush },
            };
            self.record_paint(RecordedPaintStroke {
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
                brush_alpha: match first {
                    Some(first) => first.brush_alpha.clone(),
                    None => self.brush_alpha.clone(),
                },
                brush_angle_rad: self.brush_angle_rad,
                maps: match first {
                    Some(first) => first.maps.clone(),
                    None => maps.map(|m| std::sync::Arc::new(m.clone())),
                },
                dabs: vec![center],
                continues: false,
            });
        }
        if !surface_dabs::is_sound(center, brush.radius, brush.strength) {
            return 0;
        }
        let radius = brush.radius.max(1e-5);
        let copies = surface_dabs::dab_copies(center, brush.symmetry, sym_origin, radial_count, radial_axis);
        let fronts = surface_dabs::dab_fronts(brush.front_face_normal.or(self.brush_front_face), brush.symmetry, radial_count, radial_axis);
        let mut frames = std::mem::take(&mut self.stroke_anchors);
        if frames.len() != copies.len() {
            frames = stroke_frames(mesh, &first_points(&copies), radius, brush.symmetry, radial_count, radial_axis);
        }
        // Where copies overlap, each lays the material as it lies in its own frame.
        let each = if maps.is_some() && self.brush_alignment == BrushAlignment::BrushAligned { 1 } else { copies.len() };
        let stamp = self.brush_alpha.take();
        let mut texels = 0u32;
        for from in (0..copies.len()).step_by(each) {
            let to = from + each;
            let dabs = Dabs {
                copies: &copies[from..to],
                fronts: &fronts[from..to],
                front_min: if brush.front_face_normal.is_some() { brush.front_face_min_dot } else { 0.05 },
                frames: &frames[from..to],
                radius,
                falloff: brush.falloff,
                hardness: 0.0,
                strength: brush.strength,
                flow: if eraser || brush.channels.contains(PbrChannelMask::OPACITY) { 1.0 } else { brush.base_color[3].clamp(0.0, 1.0) },
                stamp: stamp.as_deref(),
                angle: self.brush_angle_rad,
                face_group: self.active_face_group,
            };
            texels = texels.saturating_add(self.lay_material(mesh, layer_id, &dabs, &brush, maps.map(RibbonMaterialInput::Raw), tiling, eraser));
        }
        self.brush_alpha = stamp;
        // The frames of a stroke stay as they were at its start.
        if self.stroke_undo.as_ref().is_some_and(|stroke| stroke.layer_id == layer_id) {
            self.stroke_anchors = frames;
        }
        texels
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
        if !self.replaying_strokes && self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            let first = self.active_records.first();
            // The way the surface has to face is part of the stroke, wherever it comes from.
            let brush = match brush.front_face_normal.or(self.brush_front_face) {
                Some(_) if brush.front_face_normal.is_some() => brush,
                front_face_normal => MultiChannelBrush { front_face_normal, front_face_min_dot: 0.05, ..brush },
            };
            self.record_paint(RecordedPaintStroke {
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
                brush_alpha: match first {
                    Some(first) => first.brush_alpha.clone(),
                    None => self.brush_alpha.clone(),
                },
                brush_angle_rad: self.brush_angle_rad,
                maps: match first {
                    Some(first) => first.maps.clone(),
                    None => match mat_input {
                        Some(RibbonMaterialInput::Stamp(s)) => Some(std::sync::Arc::clone(&s.source)),
                        Some(RibbonMaterialInput::Raw(m)) => Some(std::sync::Arc::new(m.clone())),
                        None => None,
                    },
                },
                dabs: points.to_vec(),
                continues: false,
            });
        }
        self.sync_uv_gutter(mesh);
        let r = brush.radius.max(1e-5);
        let front_face = brush.front_face_normal.or(self.brush_front_face);
        let (copies, fronts) = brush_copies(mesh, points, r, brush.symmetry, sym_origin, radial_count, radial_axis, front_face);
        let mut frames = std::mem::take(&mut self.stroke_anchors);
        if frames.len() != copies.len() {
            frames = stroke_frames(mesh, &first_points(&copies), r, brush.symmetry, radial_count, radial_axis);
        }
        let stamp = self.brush_alpha.take();
        let dabs = Dabs {
            copies: &copies,
            fronts: &fronts,
            front_min: if brush.front_face_normal.is_some() { brush.front_face_min_dot } else { 0.05 },
            frames: &frames,
            radius: r,
            falloff: brush.falloff,
            hardness: self.brush_falloff_hardness.clamp(0.0, 1.0),
            strength: brush.strength,
            flow: if eraser || brush.channels.contains(PbrChannelMask::OPACITY) { 1.0 } else { brush.base_color[3].clamp(0.0, 1.0) },
            stamp: stamp.as_deref(),
            angle: self.brush_angle_rad,
            face_group: self.active_face_group,
        };
        let texels = self.lay_material(mesh, layer_id, &dabs, &brush, mat_input, tiling, eraser);
        self.brush_alpha = stamp;
        if self.stroke_undo.as_ref().is_some_and(|stroke| stroke.layer_id == layer_id) {
            self.stroke_anchors = frames;
        }
        texels
    }

    /// Lays a brush's material, or its even paint without one, on the texels under `dabs`, or erases them.
    #[allow(clippy::too_many_arguments)]
    fn lay_material(
        &mut self,
        mesh: &Mesh,
        layer_id: u32,
        dabs: &Dabs,
        brush: &MultiChannelBrush,
        mat_input: Option<RibbonMaterialInput<'_>>,
        tiling: f32,
        eraser: bool,
    ) -> u32 {
        if eraser || mat_input.is_none() {
            return self.paint_evenly(mesh, layer_id, dabs, brush, eraser);
        }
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
        let has_em = brush.channels.contains(PbrChannelMask::EMISSIVE);
        let frames = dabs.frames;
        let tile_cols = self.dirty_tiles.cols;
        let tw = tile_w as usize;
        let th = tile_h as usize;
        let u_step = inv_tw * uv_tiling;
        let v_step = inv_th * uv_tiling;
        #[inline(always)]
        fn apply_stamp<const WANT_EM: bool, const PBR4: bool>(
            planes: &mut surface_dabs::PaintTile,
            texel: usize,
            comb_w: f32,
            surf: [f32; 6],
            mem: [f32; 3],
            fallback_em: [f32; 3],
        ) {
            if PBR4 {
                // SAFETY: the planes are those that `paint_tiles` opened for this thread, and `is_standard_pbr4()` was verified.
                unsafe { planes.lay_pbr4(texel, comb_w, [surf[0], surf[1], surf[2]], surf[3], surf[4], surf[5]) };
                return;
            }
            let emissive = if WANT_EM && (mem[0] + mem[1] + mem[2] > 1e-5) { mem } else { fallback_em };
            let paint = Paint {
                base_color: [surf[0], surf[1], surf[2]],
                metallic: surf[3],
                roughness: surf[4],
                height: surf[5],
                emissive,
            };
            // SAFETY: the planes are those that `paint_tiles` opened for this thread.
            unsafe { planes.lay(texel, comb_w, &paint) };
        }
        #[inline(always)]
        fn apply_raw(
            planes: &mut surface_dabs::PaintTile,
            texel: usize,
            comb_w: f32,
            (mbc, mmt, mrg, mht, mem): ([f32; 4], f32, f32, f32, [f32; 3]),
            fallback_em: [f32; 3],
        ) {
            let emissive = if mem[0] + mem[1] + mem[2] > 1e-5 { mem } else { fallback_em };
            let paint = Paint {
                base_color: [mbc[0], mbc[1], mbc[2]],
                metallic: mmt,
                roughness: mrg,
                height: mht,
                emissive,
            };
            // SAFETY: the planes are those that `paint_tiles` opened for this thread.
            unsafe { planes.lay(texel, comb_w, &paint) };
        }
        let uniform_paint = Paint::of(&brush);
        let painted = self.paint_tiles(mesh, layer_id, dabs, brush, |tile, planes, hits| {
            let (tx0, ty0) = ((tile % tile_cols) as usize * 64, (tile / tile_cols) as usize * 64);
            match mat_input {
                Some(RibbonMaterialInput::Stamp(st_map)) => {
                    macro_rules! run_stamp {
                        ($pow2:expr, $want_em:expr, $pbr4:expr) => {
                            match alignment {
                                BrushAlignment::BrushAligned => hits.for_each(|texel, comb_w| {
                                    let (surf, mem) = st_map.sample_stroke_anchor_ex::<$pow2, $want_em>(
                                        hits.position(texel),
                                        frames[usize::from(hits.copy[texel])],
                                        pattern_scale,
                                    );
                                    apply_stamp::<$want_em, $pbr4>(planes, texel, comb_w, surf, mem, brush.emissive);
                                }),
                                BrushAlignment::ModelAligned => hits.for_each(|texel, comb_w| {
                                    let at = hits.position(texel);
                                    let (surf, mem) = st_map.sample_triplanar_ex::<$pow2, $want_em>(
                                        [at[0] - aabb_center[0], at[1] - aabb_center[1], at[2] - aabb_center[2]],
                                        hits.normal(texel),
                                        pattern_scale,
                                    );
                                    apply_stamp::<$want_em, $pbr4>(planes, texel, comb_w, surf, mem, brush.emissive);
                                }),
                                BrushAlignment::WorldAligned => hits.for_each(|texel, comb_w| {
                                    let (surf, mem) = st_map.sample_triplanar_ex::<$pow2, $want_em>(
                                        hits.position(texel),
                                        hits.normal(texel),
                                        world_scale,
                                    );
                                    apply_stamp::<$want_em, $pbr4>(planes, texel, comb_w, surf, mem, brush.emissive);
                                }),
                                BrushAlignment::Uv => {
                                    let in_tile = tx0 + 64 <= tw && ty0 + 64 <= th;
                                    if in_tile {
                                        hits.for_each(|texel, comb_w| {
                                            let (surf, mem) = st_map.sample_bilinear_ex::<$pow2, $want_em>(
                                                ((tx0 + (texel & 63)) as f32 + 0.5) * u_step,
                                                ((ty0 + (texel >> 6)) as f32 + 0.5) * v_step,
                                            );
                                            apply_stamp::<$want_em, $pbr4>(planes, texel, comb_w, surf, mem, brush.emissive);
                                        });
                                    } else {
                                        hits.for_each(|texel, comb_w| {
                                            let gx = tx0 + (texel & 63);
                                            let gy = ty0 + (texel >> 6);
                                            let lx = if gx < tw { gx } else { gx % tw };
                                            let ly = if gy < th { gy } else { gy % th };
                                            let (surf, mem) = st_map.sample_bilinear_ex::<$pow2, $want_em>(
                                                (lx as f32 + 0.5) * u_step,
                                                (ly as f32 + 0.5) * v_step,
                                            );
                                            apply_stamp::<$want_em, $pbr4>(planes, texel, comb_w, surf, mem, brush.emissive);
                                        });
                                    }
                                }
                            }
                        };
                    }
                    let want_em = has_em && st_map.has_emissive;
                    let pbr4 = !want_em && planes.is_standard_pbr4();
                    match (st_map.is_pow2, want_em, pbr4) {
                        (true, false, true) => run_stamp!(true, false, true),
                        (true, false, false) => run_stamp!(true, false, false),
                        (true, true, _) => run_stamp!(true, true, false),
                        (false, false, true) => run_stamp!(false, false, true),
                        (false, false, false) => run_stamp!(false, false, false),
                        (false, true, _) => run_stamp!(false, true, false),
                    }
                }
                Some(RibbonMaterialInput::Raw(m)) => match alignment {
                    BrushAlignment::BrushAligned => hits.for_each(|texel, comb_w| {
                        let sample = sample_pbr_stroke_anchor(
                            m,
                            hits.position(texel),
                            frames[usize::from(hits.copy[texel])],
                            pattern_scale,
                        );
                        apply_raw(planes, texel, comb_w, sample, brush.emissive);
                    }),
                    BrushAlignment::ModelAligned => hits.for_each(|texel, comb_w| {
                        let at = hits.position(texel);
                        let sample = sample_pbr_triplanar(
                            m,
                            [at[0] - aabb_center[0], at[1] - aabb_center[1], at[2] - aabb_center[2]],
                            hits.normal(texel),
                            pattern_scale,
                        );
                        apply_raw(planes, texel, comb_w, sample, brush.emissive);
                    }),
                    BrushAlignment::WorldAligned => hits.for_each(|texel, comb_w| {
                        let sample = sample_pbr_triplanar(m, hits.position(texel), hits.normal(texel), world_scale);
                        apply_raw(planes, texel, comb_w, sample, brush.emissive);
                    }),
                    BrushAlignment::Uv => hits.for_each(|texel, comb_w| {
                        let gx = tx0 + (texel & 63);
                        let gy = ty0 + (texel >> 6);
                        let lx = if gx < tw { gx } else { gx % tw };
                        let ly = if gy < th { gy } else { gy % th };
                        let u = (lx as f32 + 0.5) * u_step;
                        let v = (ly as f32 + 0.5) * v_step;
                        let sem = m.emissive.sample_wrap(u, v);
                        let sample = (
                            m.base_color.sample_wrap(u, v),
                            m.metallic.sample_wrap(u, v)[0],
                            m.roughness.sample_wrap(u, v)[0],
                            m.height.sample_wrap(u, v)[0],
                            [sem[0], sem[1], sem[2]],
                        );
                        apply_raw(planes, texel, comb_w, sample, brush.emissive);
                    }),
                },
                None => hits.for_each(|texel, comb_w| {
                    // SAFETY: the planes are those that `paint_tiles` opened for this thread.
                    unsafe { planes.lay(texel, comb_w, &uniform_paint) };
                }),
            }
        });
        let texels = self.note_painted(layer_id, &painted.unwrap_or_default(), pack_channels_for_pbr_mask(brush.channels, eraser));
        if texels > 0 && brush.channels.contains(PbrChannelMask::HEIGHT) {
            self.dirty_height_varied |= !matches!(mat_input, Some(RibbonMaterialInput::Stamp(stamp)) if !stamp.has_height_variation);
        }
        texels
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
        // The composite may have been freed since it was last shown.
        self.evaluate_dirty();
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
        if !surface_dabs::is_sound(center, brush.radius, brush.strength) {
            return 0;
        }
        let alpha_stamp = self.brush_alpha.clone();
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

        // What the picture shows at a place on the surface: a color and how much of it.
        let shown = |pos: [f32; 3]| -> Option<([f32; 3], f32)> {
            let d = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
            let px_u = (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) * inv_scale;
            let px_v = (d[0] * up[0] + d[1] * up[1] + d[2] * up[2]) * inv_scale;
            let u = (px_u * ca - px_v * sa) + 0.5;
            let v = (px_u * sa + px_v * ca) + 0.5;
            let (sr, sg, sb, mask_a) = if let Some(bytes) = rgba_valid {
                if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                    return None;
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
                    return None;
                }
                let pat = stamp.sample(u, 1.0 - v).clamp(0.0, 1.0);
                (brush.base_color[0], brush.base_color[1], brush.base_color[2], pat)
            } else {
                let pat = eval_procedural_stencil(pattern_code, u, v);
                (brush.base_color[0], brush.base_color[1], brush.base_color[2], pat)
            };
            Some(([sr, sg, sb], mask_a))
        };

        let dab = MirroredDab::new(center, brush.symmetry, brush.front_face_normal);
        let mut texels = 0u32;
        for dabs in dab.whole(brush.front_face_min_dot, brush.radius, brush.strength, brush.falloff, self.active_face_group).one_by_one() {
            let painted = self.paint_tiles(mesh, layer_id, &dabs, &brush, |_, planes, hits| {
                hits.for_each(|texel, weight| {
                    let Some((base_color, mask)) = shown(hits.position(texel)) else { return };
                    let weight = (weight * mask).clamp(0.0, 1.0);
                    if weight > 1e-5 {
                        let height = (0.5 + (brush.height - 0.5) * mask).clamp(0.0, 1.0);
                        // SAFETY: the planes are those that `paint_tiles` opened for this thread.
                        unsafe { planes.lay(texel, weight, &Paint { base_color, height, ..Paint::of(&brush) }) };
                    }
                });
            });
            texels = texels.saturating_add(self.note_painted(layer_id, &painted.unwrap_or_default(), pack_channels_for_pbr_mask(brush.channels, false)));
        }
        texels
    }

    /// Builds a channel-packed export texture for major game engines & pipelines:
    /// - `0` = **Unreal Engine ORM** (`R = AO`, `G = Roughness`, `B = Metallic`, `A = 1`)
    /// - `1` = **Unity HDRP/URP MaskMap** (`R = Metallic`, `G = AO`, `B = 0.5`, `A = 1 - Roughness`)
    /// - `2` = **glTF MetallicRoughness** (`R = 1`, `G = Roughness`, `B = Metallic`, `A = 1`)
    pub fn build_packed_export_tex(&self, preset_code: u32) -> Tex2D {
        let w = self.width;
        let h = self.height;
        let n = (w as usize) * (h as usize);
        let mut data: Vec<[f32; 4]> = Vec::with_capacity(n);
        let ao = &self.composite.ao.data;
        let rg = &self.composite.roughness.data;
        let mt = &self.composite.metallic.data;
        let dst_p = data.as_mut_ptr() as usize;
        parallel_for(n, 4096, |s, e| unsafe {
            let dst = dst_p as *mut [f32; 4];
            match preset_code {
                1 => {
                    for i in s..e {
                        let a = ao[i][0].clamp(0.0, 1.0);
                        let r = rg[i][0].clamp(0.0, 1.0);
                        let m = mt[i][0].clamp(0.0, 1.0);
                        dst.add(i).write([m, a, 0.5, (1.0 - r).clamp(0.0, 1.0)]);
                    }
                }
                2 => {
                    for i in s..e {
                        let r = rg[i][0].clamp(0.0, 1.0);
                        let m = mt[i][0].clamp(0.0, 1.0);
                        dst.add(i).write([1.0, r, m, 1.0]);
                    }
                }
                _ => {
                    for i in s..e {
                        let a = ao[i][0].clamp(0.0, 1.0);
                        let r = rg[i][0].clamp(0.0, 1.0);
                        let m = mt[i][0].clamp(0.0, 1.0);
                        dst.add(i).write([a, r, m, 1.0]);
                    }
                }
            }
        });
        // SAFETY: `parallel_for` wrote every element in `0..n`.
        unsafe { data.set_len(n) };
        let mut out = Tex2D { width: w, height: h, data };
        self.fill_gaps([&mut out]);
        out
    }

    /// Sets a custom channel's fill value on a `Fill` layer.
    pub fn set_fill_custom_channel(&mut self, layer_id: u32, name: impl Into<String>, value: [f32; 4]) -> bool {
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return false; };
        if let MaterialLayerKind::Fill { custom, .. } = &mut layer.kind {
            custom.insert(name.into(), value);
            layer.forget_maps();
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
        if !surface_dabs::is_sound(center, radius, strength) {
            return 0;
        }
        self.ensure_cached_tri_uvs(mesh);
        let size = (self.width, self.height);
        let source = surface_dabs::uv_mesh(mesh, &self.cached_tri_uvs, size, (self.udim_cols, self.udim_rows));
        let [r, g, b, _] = self.custom_channels.get(channel_name).map_or([0.0, 0.0, 0.0, 1.0], |spec| spec.default_value);
        let Some(MaterialLayerKind::Paint { channels, .. }) = find_layer_mut(&mut self.layers, layer_id).map(|layer| &mut layer.kind) else { return 0 };
        let channels = std::sync::Arc::make_mut(channels);
        let slots = channels.custom.entry(channel_name.to_string()).or_insert_with(|| TiledTex::new(size.0, size.1, [r, g, b, 0.0])).slots();
        let dab = MirroredDab::new(center, symmetry, self.brush_front_face);
        let dabs = dab.whole(0.05, radius, strength, falloff, self.active_face_group);
        let painted = self.surface.paint(&source, &dabs, |tile, hits| {
            // SAFETY: a tile is painted by one thread at a time, and the channel outlives the call.
            let texels = unsafe { &mut *slots.write(tile as usize) };
            hits.for_each(|texel, weight| {
                let color = &mut texels[texel];
                let (alpha, share) = accum_channel_alpha(color[3], weight);
                for k in 0..3 {
                    color[k] += (value[k] - color[k]) * share;
                }
                color[3] = alpha;
            });
        });
        self.note_painted(layer_id, &painted, PACK_CH_ALL)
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
            .or_insert_with(|| TiledTex::new(w, h, [def_val[0], def_val[1], def_val[2], 0.0]));
        let inv_rx = 1.0 / rx;
        let inv_ry = 1.0 / ry;
        let str_clamped = strength.clamp(0.0, 1.0);
        let tcols = ctex.tile_cols();
        let tx0 = x0 >> 6;
        let tx1 = (x1 - 1) >> 6;
        let ty0 = y0 >> 6;
        let ty1 = (y1 - 1) >> 6;
        let mut hit_tiles: Vec<(usize, u32, u32, u32, u32)> =
            Vec::with_capacity(((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize);
        for ty in ty0..=ty1 {
            let ly0 = y0.max(ty << 6);
            let ly1 = y1.min((ty + 1) << 6);
            let near_y = (cy.clamp(ly0 as f32 + 0.5, (ly1 - 1) as f32 + 0.5) - cy) * inv_ry;
            let near_y2 = near_y * near_y;
            for tx in tx0..=tx1 {
                let lx0 = x0.max(tx << 6);
                let lx1 = x1.min((tx + 1) << 6);
                let near_x = (cx.clamp(lx0 as f32 + 0.5, (lx1 - 1) as f32 + 0.5) - cx) * inv_rx;
                if near_x * near_x + near_y2 > 1.0 {
                    continue;
                }
                hit_tiles.push((ty as usize * tcols + tx as usize, lx0, lx1, ly0, ly1));
            }
        }
        let ctex_slots = ctex.slots();
        let painted_atomic = std::sync::atomic::AtomicU32::new(0);
        let run_tiles = |beg: usize, end: usize| {
            let mut local_painted = 0u32;
            for &(slot, lx0, lx1, ly0, ly1) in &hit_tiles[beg..end] {
                // SAFETY: each entry in `hit_tiles` has a distinct `slot`, and `ctex` outlives the loop.
                let tile = unsafe { &mut *ctex_slots.write(slot) };
                for py in ly0..ly1 {
                    let dy = (py as f32 + 0.5 - cy) * inv_ry;
                    let dy2 = dy * dy;
                    if dy2 > 1.0 {
                        continue;
                    }
                    let span = (1.0 - dy2).sqrt() * rx;
                    let row_x0 = ((cx - span).floor() as i32 - 1).max(lx0 as i32) as u32;
                    let row_x1 = ((cx + span).ceil() as i32 + 1).min(lx1 as i32) as u32;
                    let row_off = ((py & 63) << 6) as usize;
                    for px in row_x0..row_x1 {
                        let dx = (px as f32 + 0.5 - cx) * inv_rx;
                        let d2 = dx * dx + dy2;
                        if d2 > 1.0 {
                            continue;
                        }
                        let d = d2.sqrt();
                        let mut a = (eval_falloff_with_hardness(falloff, d, hardness) * str_clamped).clamp(0.0, 1.0);
                        if let Some(stamp) = &alpha_stamp {
                            let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                            let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                            a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                        }
                        if a <= 1e-6 {
                            continue;
                        }
                        let c = &mut tile[row_off | (px & 63) as usize];
                        if eraser {
                            c[3] = (c[3] * (1.0 - a)).clamp(0.0, 1.0);
                        } else {
                            let (new_a, bw) = accum_channel_alpha(c[3], a);
                            for k in 0..3 {
                                c[k] += (value[k] - c[k]) * bw;
                            }
                            c[3] = new_a;
                        }
                        local_painted += 1;
                    }
                }
            }
            if local_painted > 0 {
                painted_atomic.fetch_add(local_painted, std::sync::atomic::Ordering::Relaxed);
            }
        };
        if hit_tiles.len() >= 4 {
            parallel_for(hit_tiles.len(), 1, run_tiles);
        } else if !hit_tiles.is_empty() {
            run_tiles(0, hit_tiles.len());
        }
        let painted = painted_atomic.load(std::sync::atomic::Ordering::Relaxed);
        if painted > 0 {
            self.mark_rect_for_edit(x0, y0, x1, y1, PACK_CH_ALL, Some(layer_id));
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
        for patch in self.undo_stack.iter_mut().chain(&mut self.redo_stack) {
            if let UndoChange::Structure { layers, .. } = &mut patch.change {
                strip_layers_derived_caches(layers);
            }
        }
        self.mark_full_dirty();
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

    /// Marks a rectangle that `edit` changed, or any number of layers without it. What is kept of the layers below the edited one stays.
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
            steps: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
        });
        self.mark_full_dirty();
        id
    }

    pub fn add_paint_layer(&mut self, name: impl Into<String>) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        let channels = PaintChannels::new(self.width, self.height, &self.custom_channels);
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
            kind: MaterialLayerKind::Paint {
                channels: std::sync::Arc::new(channels),
                paint_alpha: std::sync::Arc::new(TiledTex::new(self.width, self.height, [0.0, 0.0, 0.0, 0.0])),
            },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
            steps: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
        });
        self.mark_full_dirty();
        id
    }

    /// Duplicates a layer with its paint, masks and children directly above the source. The copy and its children get new ids.
    pub fn duplicate_layer(&mut self, layer_id: u32) -> Option<u32> {
        let mut copy = find_layer_ref(&self.layers, layer_id)?.clone_for_undo();
        copy.name = format!("{} Copy", copy.name);
        let mut ids = Vec::new();
        renew_ids(&mut copy, &mut self.next_id, &mut ids);
        // The records go with the step, so only an open edit can take them back.
        if self.open_edit.is_some() {
            let records: Vec<_> = ids
                .iter()
                .flat_map(|&(was, id)| self.recorded_strokes.iter().filter(move |stroke| stroke.layer_id == was).map(move |stroke| RecordedPaintStroke { layer_id: id, ..stroke.clone() }))
                .collect();
            self.recorded_strokes.extend(records);
        }
        let id = copy.id;
        let (list, at) = list_of(&mut self.layers, layer_id)?;
        list.insert(at + 1, copy);
        self.mark_full_dirty();
        Some(id)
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

        let lookup_tri_uv = |ti: usize, u: f32, v: f32, w: f32| -> Option<[f32; 2]> {
            let tb = ti * 3;
            let i0 = g.tri_indices[tb] as usize;
            let i1 = g.tri_indices[tb + 1] as usize;
            let i2 = g.tri_indices[tb + 2] as usize;
            let (uv0, uv1, uv2) = if let Some(cu) = eff_cu {
                (cu[tb], cu[tb + 1], cu[tb + 2])
            } else if let Some(vu) = vert_uvs {
                if i0 >= vu.len() || i1 >= vu.len() || i2 >= vu.len() {
                    return None;
                }
                (vu[i0], vu[i1], vu[i2])
            } else if g.moonshine_vertices.len() > i0.max(i1).max(i2) {
                (
                    [g.moonshine_vertices[i0].uv0_u, g.moonshine_vertices[i0].uv0_v],
                    [g.moonshine_vertices[i1].uv0_u, g.moonshine_vertices[i1].uv0_v],
                    [g.moonshine_vertices[i2].uv0_u, g.moonshine_vertices[i2].uv0_v],
                )
            } else {
                return None;
            };
            Some([
                uv0[0] * u + uv1[0] * v + uv2[0] * w,
                uv0[1] * u + uv1[1] * v + uv2[1] * w,
            ])
        };

        // Fast exact O(log T) branch-and-bound nearest-triangle lookup via quantized RayBvh8 (zero heap allocs).
        if mesh.ray_bvh.is_valid()
            && let Some((ti, _d2, bary)) = mesh.ray_bvh.nearest_triangle(pos, None)
            && ti < tc
            && let Some(uv) = lookup_tri_uv(ti, bary[0], bary[1], bary[2])
        {
            best_uv = uv;
            found = true;
        }

        if !found {
            for t in 0..tc {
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
                    continue;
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
                if d2 < best_d2 && let Some(uv) = lookup_tri_uv(t, u, v, w) {
                    best_d2 = d2;
                    best_uv = uv;
                    found = true;
                }
            }
        }
        if !found {
            return None;
        }
        let cols = self.udim_cols.max(1);
        let rows = self.udim_rows.max(1);
        let tile_w = (self.width / cols).max(1);
        let tile_h = (self.height / rows).max(1);
        let (tu, tv, lu, lv) = if cols == 1 && rows == 1 {
            let lu = if best_uv[0] >= 0.0 && best_uv[0] <= 1.0 { best_uv[0] } else { best_uv[0] - best_uv[0].floor() };
            let lv = if best_uv[1] >= 0.0 && best_uv[1] <= 1.0 { best_uv[1] } else { best_uv[1] - best_uv[1].floor() };
            (0u32, 0u32, lu, lv)
        } else {
            let tu = (best_uv[0].floor() as i32).clamp(0, cols as i32 - 1) as u32;
            let tv = (best_uv[1].floor() as i32).clamp(0, rows as i32 - 1) as u32;
            let lu = (best_uv[0] - tu as f32).clamp(0.0, 1.0);
            let lv = (best_uv[1] - tv as f32).clamp(0.0, 1.0);
            (tu, tv, lu, lv)
        };
        let x_lo = (tu * tile_w) as usize;
        let y_lo = (tv * tile_h) as usize;
        let x_hi = ((tu + 1) * tile_w).min(self.width).saturating_sub(1) as usize;
        let y_hi = ((tv + 1) * tile_h).min(self.height).saturating_sub(1) as usize;
        let fx = (lu * tile_w as f32 - 0.5).clamp(0.0, (tile_w - 1) as f32);
        let fy = (lv * tile_h as f32 - 0.5).clamp(0.0, (tile_h - 1) as f32);
        let dx0 = fx.floor() as usize;
        let dy0 = fy.floor() as usize;
        let tx = fx - dx0 as f32;
        let ty = fy - dy0 as f32;
        let ix0 = (x_lo + dx0).min(x_hi);
        let ix1 = (ix0 + 1).min(x_hi);
        let iy0 = (y_lo + dy0).min(y_hi);
        let iy1 = (iy0 + 1).min(y_hi);
        let wu = self.width as usize;
        let i00 = iy0 * wu + ix0;
        let i10 = iy0 * wu + ix1;
        let i01 = iy1 * wu + ix0;
        let i11 = iy1 * wu + ix1;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let b00 = self.composite.base_color.data[i00];
        let b10 = self.composite.base_color.data[i10];
        let b01 = self.composite.base_color.data[i01];
        let b11 = self.composite.base_color.data[i11];
        let r = b00[0] * w00 + b10[0] * w10 + b01[0] * w01 + b11[0] * w11;
        let g = b00[1] * w00 + b10[1] * w10 + b01[1] * w01 + b11[1] * w11;
        let b = b00[2] * w00 + b10[2] * w10 + b01[2] * w01 + b11[2] * w11;
        let met = self.composite.metallic.data[i00][0] * w00
            + self.composite.metallic.data[i10][0] * w10
            + self.composite.metallic.data[i01][0] * w01
            + self.composite.metallic.data[i11][0] * w11;
        let rough = self.composite.roughness.data[i00][0] * w00
            + self.composite.roughness.data[i10][0] * w10
            + self.composite.roughness.data[i01][0] * w01
            + self.composite.roughness.data[i11][0] * w11;
        let h = self.composite.height.data[i00][0] * w00
            + self.composite.height.data[i10][0] * w10
            + self.composite.height.data[i01][0] * w01
            + self.composite.height.data[i11][0] * w11;
        Some([r, g, b, met, rough, h])
    }

    /// Removes a layer by `layer_id` (recursing into nested `Group` folders), returning `true` if removed.
    pub fn remove_layer(&mut self, layer_id: u32) -> bool {
        if !remove_layer_recursive(&mut self.layers, layer_id) {
            return false;
        }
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
        self.mark_full_dirty();
        true
    }

    /// Puts a layer directly above or below another one, in the same list. Not into itself.
    pub fn place_layer(&mut self, layer_id: u32, target_id: u32, above: bool) -> bool {
        let Some(layer) = find_layer_ref(&self.layers, layer_id) else { return false };
        if layer_contains_id(layer, target_id) || find_layer_ref(&self.layers, target_id).is_none() {
            return false;
        }
        let Some(layer) = take_layer_recursive(&mut self.layers, layer_id) else { return false };
        let Some((list, at)) = list_of(&mut self.layers, target_id) else { return false };
        list.insert(at + usize::from(above), layer);
        self.mark_full_dirty();
        true
    }

    /// Moves the layer at flattened index `from` within its own list to where the one at `to` is. For a layer in a group further
    /// down or up the group counts, and for one inside the moved layer the next layer that way.
    pub fn move_flat_layer(&mut self, from: usize, to: usize) -> bool {
        let id = |at: usize| self.flat_layer_at(at).map(|(layer, ..)| layer.id);
        let (Some(id), Some(target)) = (id(from), id(to)) else { return false };
        let Some((list, at)) = list_of(&mut self.layers, id) else { return false };
        let inside = |layer: &MaterialLayer| layer_contains_id(layer, target);
        let to = match list.iter().position(inside) {
            Some(same) if same == at && to > from => at + 1,
            Some(there) => there,
            None => return false,
        };
        if to >= list.len() {
            return false;
        }
        if to != at {
            let layer = list.remove(at);
            list.insert(to, layer);
            self.mark_full_dirty();
        }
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
        }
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
        fn lay_rgba(dst: &mut TiledTex, src: &Tex2D, default: [f32; 4]) {
            let blank = if dst.is_empty() { default } else { dst.blank_value() };
            *dst = TiledTex::from_tex2d(src, blank);
        }
        fn lay_narrow<const N: usize>(dst: &mut TiledTex<N>, src: &Tex2D, default: [f32; N]) {
            let blank = if dst.is_empty() { default } else { dst.blank_value() };
            let texels = Texture { width: src.width, height: src.height, data: src.data.iter().map(|&color| narrow(color)).collect() };
            *dst = TiledTex::from_tex2d(&texels, blank);
        }
        let src = &if src.width == w && src.height == h { Cow::Borrowed(src) } else { Cow::Owned(resample_tex(src, w, h)) };
        match channel_id {
            0 => lay_rgba(&mut channels.base_color, src, PaintChannels::BLANK_BASE_COLOR),
            1 => lay_narrow(&mut channels.metallic, src, PaintChannels::BLANK_METALLIC),
            2 => lay_narrow(&mut channels.roughness, src, PaintChannels::BLANK_GRAY),
            3 => lay_narrow(&mut channels.height, src, PaintChannels::BLANK_GRAY),
            4 => lay_rgba(&mut channels.normal, src, PbrTextureSet::DEFAULT_NORMAL),
            5 => lay_narrow(&mut channels.ao, src, [1.0]),
            6 => lay_rgba(&mut channels.emissive, src, PbrTextureSet::DEFAULT_PAINT_EMISSIVE),
            _ => return false,
        }
        paint_alpha.fill([1.0; 4]);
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
        let before = record_undo.then(|| find_layer_ref(&self.layers, layer_id).map(LayerTexels::of)).flatten();
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            return 0;
        };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else {
            return 0;
        };
        let channels = std::sync::Arc::make_mut(channels);
        let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
        let do_base = brush.channels.contains(PbrChannelMask::BASE_COLOR);
        let do_opacity = brush.channels.contains(PbrChannelMask::OPACITY);
        let do_metallic = brush.channels.contains(PbrChannelMask::METALLIC);
        let do_roughness = brush.channels.contains(PbrChannelMask::ROUGHNESS);
        let do_height = brush.channels.contains(PbrChannelMask::HEIGHT);
        let do_emissive = brush.channels.contains(PbrChannelMask::EMISSIVE);
        if do_emissive {
            channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
        }
        let inv_rx = 1.0 / rx;
        let inv_ry = 1.0 / ry;
        let strength = brush.strength.clamp(0.0, 1.0);
        let opacity_val = brush.base_color[3].clamp(0.0, 1.0);
        let cols = paint_alpha.tile_cols();
        let tile_side = crate::paint_tile_engine::DIRTY_TILE_SIZE;
        let tx0 = x0 >> DIRTY_TILE_SHIFT;
        let tx1 = (x1 - 1) >> DIRTY_TILE_SHIFT;
        let ty0 = y0 >> DIRTY_TILE_SHIFT;
        let ty1 = (y1 - 1) >> DIRTY_TILE_SHIFT;
        let need_alpha = do_base || do_metallic || do_roughness || do_height;
        let need_base = do_base || do_opacity;
        let need_metal = do_metallic || do_opacity;
        let mut hit_tiles: Vec<(usize, u32, u32, u32, u32)> =
            Vec::with_capacity(((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize);
        for ty in ty0..=ty1 {
            let py_start = y0.max(ty << DIRTY_TILE_SHIFT);
            let py_end = y1.min((ty + 1) << DIRTY_TILE_SHIFT);
            let near_y = (cy.clamp(py_start as f32 + 0.5, py_end as f32 - 0.5) - cy) * inv_ry;
            let near_y2 = near_y * near_y;
            for tx in tx0..=tx1 {
                let px_start = x0.max(tx << DIRTY_TILE_SHIFT);
                let px_end = x1.min((tx + 1) << DIRTY_TILE_SHIFT);
                // Quick circle-vs-tile-AABB rejection so corner tiles outside the brush disk never trigger CoW.
                let near_x = (cx.clamp(px_start as f32 + 0.5, px_end as f32 - 0.5) - cx) * inv_rx;
                if near_x * near_x + near_y2 > 1.0 {
                    continue;
                }
                hit_tiles.push((ty as usize * cols + tx as usize, px_start, px_end, py_start, py_end));
            }
        }
        let pa_slots = need_alpha.then(|| paint_alpha.slots());
        let bc_slots = need_base.then(|| channels.base_color.slots());
        let mt_slots = need_metal.then(|| channels.metallic.slots());
        let rg_slots = do_roughness.then(|| channels.roughness.slots());
        let ht_slots = do_height.then(|| channels.height.slots());
        let em_slots = do_emissive.then(|| channels.emissive.slots());
        let all_four_pbr = do_base && do_metallic && do_roughness && do_height;
        let mask = (tile_side - 1) as usize;
        let painted_atomic = std::sync::atomic::AtomicU32::new(0);
        let run_tiles = |beg: usize, end: usize| {
            let mut local_painted = 0u32;
            for &(slot, px_start, px_end, py_start, py_end) in &hit_tiles[beg..end] {
                // SAFETY: each entry in `hit_tiles` has a distinct `slot`, and planes outlive the loop.
                let pa_tile = pa_slots.map(|s| unsafe { &mut *s.write(slot) });
                let bc_tile = bc_slots.map(|s| unsafe { &mut *s.write(slot) });
                let mt_tile = mt_slots.map(|s| unsafe { &mut *s.write(slot) });
                let rg_tile = rg_slots.map(|s| unsafe { &mut *s.write(slot) });
                let ht_tile = ht_slots.map(|s| unsafe { &mut *s.write(slot) });
                let em_tile = em_slots.map(|s| unsafe { &mut *s.write(slot) });
                let mut pa_tile = pa_tile;
                let mut bc_tile = bc_tile;
                let mut mt_tile = mt_tile;
                let mut rg_tile = rg_tile;
                let mut ht_tile = ht_tile;
                let mut em_tile = em_tile;
                for py in py_start..py_end {
                    let dy = (py as f32 + 0.5 - cy) * inv_ry;
                    let dy2 = dy * dy;
                    if dy2 > 1.0 {
                        continue;
                    }
                    let span = (1.0 - dy2).sqrt() * rx;
                    let row_x0 = ((cx - span).floor() as i32 - 1).max(px_start as i32) as u32;
                    let row_x1 = ((cx + span).ceil() as i32 + 1).min(px_end as i32) as u32;
                    let row_off = (py as usize & mask) << DIRTY_TILE_SHIFT;
                    for px in row_x0..row_x1 {
                        let dx = (px as f32 + 0.5 - cx) * inv_rx;
                        let d2 = dx * dx + dy2;
                        if d2 > 1.0 {
                            continue;
                        }
                        let d = d2.sqrt();
                        let a = (eval_falloff_curve(brush.falloff, d) * strength).clamp(0.0, 1.0);
                        if a <= 1e-6 {
                            continue;
                        }
                        let loc = row_off | (px as usize & mask);
                        if all_four_pbr {
                            let pa = pa_tile.as_deref_mut().unwrap();
                            let p = pa[loc];
                            if p[0] == p[1] && p[1] == p[2] && p[2] == p[3] {
                                let (na, bw) = accum_channel_alpha(p[0], a);
                                pa[loc] = [na; 4];
                                let c = &mut bc_tile.as_deref_mut().unwrap()[loc];
                                for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                                let m = &mut mt_tile.as_deref_mut().unwrap()[loc];
                                m[0] += (brush.metallic - m[0]) * bw;
                                let r = &mut rg_tile.as_deref_mut().unwrap()[loc];
                                r[0] += (brush.roughness - r[0]) * bw;
                                let hh = &mut ht_tile.as_deref_mut().unwrap()[loc];
                                hh[0] += (brush.height - hh[0]) * bw;
                            } else {
                                let (na0, bw0) = accum_channel_alpha(p[0], a);
                                let (na1, bw1) = accum_channel_alpha(p[1], a);
                                let (na2, bw2) = accum_channel_alpha(p[2], a);
                                let (na3, bw3) = accum_channel_alpha(p[3], a);
                                pa[loc] = [na0, na1, na2, na3];
                                let c = &mut bc_tile.as_deref_mut().unwrap()[loc];
                                for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw0; }
                                let m = &mut mt_tile.as_deref_mut().unwrap()[loc];
                                m[0] += (brush.metallic - m[0]) * bw1;
                                let r = &mut rg_tile.as_deref_mut().unwrap()[loc];
                                r[0] += (brush.roughness - r[0]) * bw2;
                                let hh = &mut ht_tile.as_deref_mut().unwrap()[loc];
                                hh[0] += (brush.height - hh[0]) * bw3;
                            }
                            if do_opacity {
                                let mt = &mut mt_tile.as_deref_mut().unwrap()[loc];
                                let (na, bw) = accum_channel_alpha(mt[1], a);
                                mt[1] = na;
                                let bc = &mut bc_tile.as_deref_mut().unwrap()[loc];
                                bc[3] += (opacity_val - bc[3]) * bw;
                            }
                        } else {
                            if do_base {
                                let pa = pa_tile.as_deref_mut().unwrap();
                                let (na, bw) = accum_channel_alpha(pa[loc][0], a);
                                pa[loc][0] = na;
                                let c = &mut bc_tile.as_deref_mut().unwrap()[loc];
                                for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                            }
                            if do_opacity {
                                let mt = &mut mt_tile.as_deref_mut().unwrap()[loc];
                                let (na, bw) = accum_channel_alpha(mt[1], a);
                                mt[1] = na;
                                let bc = &mut bc_tile.as_deref_mut().unwrap()[loc];
                                bc[3] += (opacity_val - bc[3]) * bw;
                            }
                            if do_metallic {
                                let pa = pa_tile.as_deref_mut().unwrap();
                                let (na, bw) = accum_channel_alpha(pa[loc][1], a);
                                pa[loc][1] = na;
                                let m = &mut mt_tile.as_deref_mut().unwrap()[loc];
                                m[0] += (brush.metallic - m[0]) * bw;
                            }
                            if do_roughness {
                                let pa = pa_tile.as_deref_mut().unwrap();
                                let (na, bw) = accum_channel_alpha(pa[loc][2], a);
                                pa[loc][2] = na;
                                let r = &mut rg_tile.as_deref_mut().unwrap()[loc];
                                r[0] += (brush.roughness - r[0]) * bw;
                            }
                            if do_height {
                                let pa = pa_tile.as_deref_mut().unwrap();
                                let (na, bw) = accum_channel_alpha(pa[loc][3], a);
                                pa[loc][3] = na;
                                let hh = &mut ht_tile.as_deref_mut().unwrap()[loc];
                                hh[0] += (brush.height - hh[0]) * bw;
                            }
                        }
                        if do_emissive {
                            let em = &mut em_tile.as_deref_mut().unwrap()[loc];
                            let (na, bw) = accum_channel_alpha(em[3], a);
                            for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                            em[3] = na;
                        }
                        local_painted += 1;
                    }
                }
            }
            if local_painted > 0 {
                painted_atomic.fetch_add(local_painted, std::sync::atomic::Ordering::Relaxed);
            }
        };
        if hit_tiles.len() >= 4 {
            parallel_for(hit_tiles.len(), 1, run_tiles);
        } else if !hit_tiles.is_empty() {
            run_tiles(0, hit_tiles.len());
        }
        let painted = painted_atomic.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(before) = before {
            self.push_texel_undo(layer_id, &before);
        }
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
            steps: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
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
            steps: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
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
            steps: None,
            cached_mask: None,
            cached_pbr: None,
            cache_dirty: true,
            mask_touched: false,
        });
        self.mark_full_dirty();
        id
    }

    pub fn get_layer(&self, id: u32) -> Option<&MaterialLayer> {
        find_layer_ref(&self.layers, id)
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
        if !surface_dabs::is_sound(center, brush.radius, brush.strength) {
            return 0;
        }
        let dab = MirroredDab::new(center, brush.symmetry, brush.front_face_normal);
        let dabs = dab.whole(brush.front_face_min_dot, brush.radius, brush.strength, brush.falloff, self.active_face_group);
        self.paint_evenly(mesh, layer_id, &dabs, &brush, false)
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
        let tcols = paint_alpha.tile_cols();
        let do_base = brush.channels.contains(PbrChannelMask::BASE_COLOR);
        let do_op = brush.channels.contains(PbrChannelMask::OPACITY);
        let do_met = brush.channels.contains(PbrChannelMask::METALLIC);
        let do_rough = brush.channels.contains(PbrChannelMask::ROUGHNESS);
        let do_height = brush.channels.contains(PbrChannelMask::HEIGHT);
        let do_em = brush.channels.contains(PbrChannelMask::EMISSIVE);
        let need_pa = do_base || do_met || do_rough || do_height;
        let need_bc = do_base || do_op;
        let need_met = do_met || do_op;
        let brush_op = brush.base_color[3].clamp(0.0, 1.0);
        let mut cur_slot = usize::MAX;
        let mut pa_ptr: *mut [f32; 4] = std::ptr::null_mut();
        let mut bc_ptr: *mut [f32; 4] = std::ptr::null_mut();
        let mut met_ptr: *mut [f32; 2] = std::ptr::null_mut();
        let mut rough_ptr: *mut [f32; 1] = std::ptr::null_mut();
        let mut h_ptr: *mut [f32; 1] = std::ptr::null_mut();
        let mut em_ptr: *mut [f32; 4] = std::ptr::null_mut();
        let mut hits = 0u32;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
        let box_rad = (half_extents[0] * half_extents[0]
            + half_extents[1] * half_extents[1]
            + half_extents[2] * half_extents[2])
            .sqrt()
            .max(1e-4);
        let mut shown = Vec::new();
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

            let (dax, day, daz) = (g.px[a] - origin[0], g.py[a] - origin[1], g.pz[a] - origin[2]);
            let (dbx, dby, dbz) = (g.px[b] - origin[0], g.py[b] - origin[1], g.pz[b] - origin[2]);
            let (dcx, dcy, dcz) = (g.px[c] - origin[0], g.py[c] - origin[1], g.pz[c] - origin[2]);
            let laz = dax * f_ax[0] + day * f_ax[1] + daz * f_ax[2];
            let lbz = dbx * f_ax[0] + dby * f_ax[1] + dbz * f_ax[2];
            let lcz = dcx * f_ax[0] + dcy * f_ax[1] + dcz * f_ax[2];
            if laz.max(lbz).max(lcz) < -half_extents[2] || laz.min(lbz).min(lcz) > half_extents[2] {
                continue;
            }
            let check_normal = min_ndotf > -1.0;
            let (na_f, nb_f, nc_f) = if check_normal {
                let na = g.nx[a] * f_ax[0] + g.ny[a] * f_ax[1] + g.nz[a] * f_ax[2];
                let nb = g.nx[b] * f_ax[0] + g.ny[b] * f_ax[1] + g.nz[b] * f_ax[2];
                let nc = g.nx[c] * f_ax[0] + g.ny[c] * f_ax[1] + g.nz[c] * f_ax[2];
                if na.max(nb).max(nc) < min_ndotf - 1e-5 {
                    continue;
                }
                (na, nb, nc)
            } else {
                (0.0, 0.0, 0.0)
            };

            let [p0, p1, p2] = tri_uvs_to_atlas_px(uvs, w, h, udim_cols, udim_rows);
            let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
            let inv_d = if denom.abs() >= 1e-8 { 1.0 / denom } else { 0.0 };
            let dl0_dx = (p1[1] - p2[1]) * inv_d;
            let dl1_dx = (p2[1] - p0[1]) * inv_d;
            let dl0_dy = (p2[0] - p1[0]) * inv_d;
            let dl1_dy = (p0[0] - p2[0]) * inv_d;
            // Analytic world-space-per-texel gradient (fwidth) for silky 1-texel anti-aliased hard edges!
            let lax = dax * r_ax[0] + day * r_ax[1] + daz * r_ax[2];
            let lbx = dbx * r_ax[0] + dby * r_ax[1] + dbz * r_ax[2];
            let lcx = dcx * r_ax[0] + dcy * r_ax[1] + dcz * r_ax[2];
            let dlx_dx = (lax - lcx) * dl0_dx + (lbx - lcx) * dl1_dx;
            let dlx_dy = (lax - lcx) * dl0_dy + (lbx - lcx) * dl1_dy;
            let min_lx = lax.min(lbx).min(lcx);
            let max_lx = lax.max(lbx).max(lcx);
            let tri_span_x = max_lx - min_lx;
            let aa_x = (dlx_dx * dlx_dx + dlx_dy * dlx_dy).sqrt().min(tri_span_x).max(1e-4);
            let lim_x = half_extents[0] + 0.5 * aa_x;
            if max_lx < -lim_x || min_lx > lim_x {
                continue;
            }

            let lay = dax * u_ax[0] + day * u_ax[1] + daz * u_ax[2];
            let lby = dbx * u_ax[0] + dby * u_ax[1] + dbz * u_ax[2];
            let lcy = dcx * u_ax[0] + dcy * u_ax[1] + dcz * u_ax[2];
            let dly_dx = (lay - lcy) * dl0_dx + (lby - lcy) * dl1_dx;
            let dly_dy = (lay - lcy) * dl0_dy + (lby - lcy) * dl1_dy;
            let min_ly = lay.min(lby).min(lcy);
            let max_ly = lay.max(lby).max(lcy);
            let tri_span_y = max_ly - min_ly;
            let aa_y = (dly_dx * dly_dx + dly_dy * dly_dy).sqrt().min(tri_span_y).max(1e-4);
            let lim_y = half_extents[1] + 0.5 * aa_y;
            if max_ly < -lim_y || min_ly > lim_y {
                continue;
            }

            crate::surface_map::shown_texels([p0, p1, p2], (w, h), &mut shown);
            let inv_aa_x = 1.0 / aa_x;
            let inv_aa_y = 1.0 / aa_y;
            for &([px, py], [l0, l1]) in &shown {
                let l2 = 1.0 - l0 - l1;
                let lx = lax * l0 + lbx * l1 + lcx * l2;
                let ly = lay * l0 + lby * l1 + lcy * l2;
                let lz = laz * l0 + lbz * l1 + lcz * l2;
                let cov_x = ((half_extents[0] - lx.abs()) * inv_aa_x + 0.5).clamp(0.0, 1.0);
                let cov_y = ((half_extents[1] - ly.abs()) * inv_aa_y + 0.5).clamp(0.0, 1.0);
                let cov = cov_x * cov_y;
                if cov > 1e-4 && lz.abs() <= half_extents[2] {
                    let normal_ok = !check_normal || (na_f * l0 + nb_f * l1 + nc_f * l2 >= min_ndotf);
                    if normal_ok {
                        let tx = (px >> 6) as usize;
                        let ty = (py >> 6) as usize;
                        let slot = ty * tcols + tx;
                        if slot != cur_slot {
                            cur_slot = slot;
                            if need_pa { pa_ptr = paint_alpha.tile_mut(slot).as_mut_ptr(); }
                            if need_bc { bc_ptr = channels.base_color.tile_mut(slot).as_mut_ptr(); }
                            if need_met { met_ptr = channels.metallic.tile_mut(slot).as_mut_ptr(); }
                            if do_rough { rough_ptr = channels.roughness.tile_mut(slot).as_mut_ptr(); }
                            if do_height { h_ptr = channels.height.tile_mut(slot).as_mut_ptr(); }
                            if do_em { em_ptr = channels.emissive.tile_mut(slot).as_mut_ptr(); }
                        }
                        let t_idx = (((py & 63) << 6) | (px & 63)) as usize;
                        let wt = (brush.strength * cov).clamp(0.0, 1.0);
                        // SAFETY: pointers were obtained from `tile_mut(cur_slot)` for this exact tile and `t_idx < 4096`.
                        unsafe {
                            if do_base {
                                let pa = &mut *pa_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(pa[0], wt);
                                pa[0] = na;
                                let col = &mut *bc_ptr.add(t_idx);
                                for k in 0..3 { col[k] += (brush.base_color[k] - col[k]) * bw; }
                            }
                            if do_op {
                                let m = &mut *met_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(m[1], wt);
                                m[1] = na;
                                let col = &mut *bc_ptr.add(t_idx);
                                col[3] += (brush_op - col[3]) * bw;
                            }
                            if do_met {
                                let pa = &mut *pa_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(pa[1], wt);
                                pa[1] = na;
                                let m = &mut *met_ptr.add(t_idx);
                                m[0] += (brush.metallic - m[0]) * bw;
                            }
                            if do_rough {
                                let pa = &mut *pa_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(pa[2], wt);
                                pa[2] = na;
                                let r = &mut *rough_ptr.add(t_idx);
                                r[0] += (brush.roughness - r[0]) * bw;
                            }
                            if do_height {
                                let pa = &mut *pa_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(pa[3], wt);
                                pa[3] = na;
                                let hh = &mut *h_ptr.add(t_idx);
                                hh[0] += (brush.height - hh[0]) * bw;
                            }
                            if do_em {
                                let em = &mut *em_ptr.add(t_idx);
                                let (na, bw) = accum_channel_alpha(em[3], wt);
                                for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                                em[3] = na;
                            }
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
        }
        if hits > 0 {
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
        if !surface_dabs::is_sound(center, brush.radius, brush.strength) {
            return 0;
        }
        let before = record_undo.then(|| find_layer_ref(&self.layers, layer_id).map(LayerTexels::of)).flatten();
        let (w, h, columns) = (self.width as usize, self.height as usize, self.dirty_tiles.cols as usize);
        let place = |tile: u32, texel: usize| (tile as usize % columns * 64 + texel % 64, tile as usize / columns * 64 + texel / 64);
        let inv_r = 1.0 / brush.radius.max(1e-5);
        let stamp_sx = (inv_r * 0.5) / w as f32;
        let stamp_sy = (inv_r * 0.5) / h as f32;
        let stamped = |x: usize, y: usize| {
            stamp.map_or(1.0, |stamp| {
                let u = x as f32 * stamp_sx;
                let v = y as f32 * stamp_sy;
                stamp.sample(u - u.floor(), v - v.floor())
            })
        };
        let source = match find_layer_ref(&self.layers, layer_id).map(|layer| &layer.kind) {
            Some(MaterialLayerKind::Paint { channels, .. }) => matches!(tool, PainterTool::Clone | PainterTool::Smudge).then(|| channels.base_color.clone()),
            _ => return 0,
        };
        let shift = [(clone_uv_offset[0] * w as f32) as i32, (clone_uv_offset[1] * h as f32) as i32];
        let dab = MirroredDab::new(center, brush.symmetry, brush.front_face_normal);
        let mut texels = 0u32;
        for dabs in dab.whole(brush.front_face_min_dot, brush.radius, brush.strength, brush.falloff, self.active_face_group).one_by_one() {
            let (painted, channels) = match (tool, &source) {
                (PainterTool::Eraser, _) => (self.erase_tiles(mesh, layer_id, &dabs, &brush, stamped), PACK_CH_ALL),
                (PainterTool::Clone | PainterTool::Smudge, Some(source)) => {
                    let color = MultiChannelBrush { channels: PbrChannelMask::BASE_COLOR, ..brush };
                    let painted = self.paint_tiles(mesh, layer_id, &dabs, &color, |tile, planes, hits| {
                        hits.for_each(|texel, weight| {
                            let (x, y) = place(tile, texel);
                            let from = |at: usize, shift: i32, size: usize| (at as i32 + shift).clamp(0, size as i32 - 1) as usize;
                            let [r, g, b, _] = source.data[from(y, shift[1], h) * w + from(x, shift[0], w)];
                            // SAFETY: the planes are those that `paint_tiles` opened for this thread.
                            unsafe { planes.mix_color(texel, weight * stamped(x, y), [r, g, b]) };
                        });
                    });
                    (painted, PACK_CH_BASE)
                }
                _ => {
                    let paint = Paint::of(&brush);
                    let painted = self.paint_tiles(mesh, layer_id, &dabs, &brush, |tile, planes, hits| {
                        hits.for_each(|texel, weight| {
                            let (x, y) = place(tile, texel);
                            // SAFETY: as above.
                            unsafe { planes.lay(texel, weight * stamped(x, y), &paint) };
                        });
                    });
                    (painted, pack_channels_for_pbr_mask(brush.channels, false))
                }
            };
            texels = texels.saturating_add(self.note_painted(layer_id, &painted.unwrap_or_default(), channels));
        }
        if let Some(before) = before.filter(|_| texels > 0) {
            self.push_texel_undo(layer_id, &before);
        }
        texels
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
        self.seams = UvSeams::default();
        self.tile_has_gutter.clear();
        self.gutter_by_tile.clear();
        self.dirty_height_varied = false;
        self.uv_gutter_key = (0, 0, 0);
        self.composite = Composite::new(pw, ph);
        self.fit_mesh_maps();
        for (cname, spec) in &self.custom_channels {
            self.composite.custom.insert(cname.clone(), Tex2D::new(pw, ph, spec.default_value));
        }
    }

    /// Takes back the last stroke, fill, mask or layer edit.
    pub fn undo(&mut self) -> bool {
        self.cleared_redo = None;
        let Some(patch) = self.undo_stack.pop() else { return false; };
        let Some(reverse) = self.apply_undo_patch(patch) else { return false; };
        self.redo_stack.push(reverse);
        true
    }

    /// Repeats the last edit that was undone.
    pub fn redo(&mut self) -> bool {
        self.cleared_redo = None;
        let Some(patch) = self.redo_stack.pop() else { return false; };
        let Some(reverse) = self.apply_undo_patch(patch) else { return false; };
        self.undo_stack.push(reverse);
        true
    }

    /// Puts other layers in place, blends again what differs, and returns the old ones.
    fn replace_layers(&mut self, layers: Vec<MaterialLayer>) -> Vec<MaterialLayer> {
        let was = std::mem::replace(&mut self.layers, layers);
        layer_diff::keep_evaluated(&mut self.layers, &was);
        match layer_diff::changed_tiles(&self.layers, &was, self.dirty_tiles.tile_count()) {
            Some(slots) => {
                self.mark_slots_dirty(slots);
            }
            None => self.mark_full_dirty(),
        }
        self.last_edited_layer_id = None;
        self.below_cache = None;
        was
    }

    /// Swaps the state in `patch` with the current one, which it returns as the opposite patch.
    fn apply_undo_patch(&mut self, patch: MaterialUndoPatch) -> Option<MaterialUndoPatch> {
        let layer_id = patch.layer_id;
        let change = match patch.change {
            UndoChange::Structure { layers, next_id, dims, mesh_maps, height_normal_strength } => {
                let was_strength = self.height_normal_strength;
                let current_dims = (self.width, self.height, self.udim_cols, self.udim_rows);
                let next_id = std::mem::replace(&mut self.next_id, next_id);
                let layers = if dims == current_dims {
                    let mut layers = self.replace_layers(layers);
                    layer_diff::strip_for_history(&mut layers, &self.layers);
                    layers
                } else {
                    let mut layers = std::mem::replace(&mut self.layers, layers);
                    strip_layers_derived_caches(&mut layers);
                    self.restore_snapshot_dims(dims);
                    self.invalidate_layer_caches();
                    layers
                };
                self.below_cache = None;
                let mesh_maps = mesh_maps.map(|maps| {
                    let was = std::mem::replace(&mut self.mesh_maps, maps);
                    self.surface_version = live_preview::new_surface_version();
                    self.invalidate_layer_caches();
                    was
                });
                self.set_height_normal_strength(height_normal_strength);
                UndoChange::Structure { layers, next_id, dims: current_dims, mesh_maps, height_normal_strength: was_strength }
            }
            UndoChange::Tiles(mut swaps) => {
                let (w, h, cols) = (self.width, self.height, self.dirty_tiles.cols);
                let layer = find_layer_mut(&mut self.layers, layer_id)?;
                // Changed texels per tile, as `[x0, y0, x1, y1]` within it.
                let mut changed: BTreeMap<u32, [u32; 4]> = BTreeMap::new();
                let mut pairs = Vec::with_capacity(swaps.len());
                for swap in &mut swaps {
                    let Some(current) = layer.swap_tile(&swap.plane, swap.slot, swap.texels.clone()) else { continue };
                    let restored = std::mem::replace(&mut swap.texels, current.clone());
                    pairs.push((swap.slot, restored, current, None::<[u32; 4]>));
                }
                let compared = pairs.as_mut_ptr() as usize;
                parallel_for(pairs.len(), 8, |from, to| {
                    // SAFETY: each pair is given to one thread, and `pairs` outlives the loop.
                    let pairs = unsafe {
                        std::slice::from_raw_parts_mut((compared as *mut (u32, TileTexels, TileTexels, Option<[u32; 4]>)).add(from), to - from)
                    };
                    for (_, a, b, difference) in pairs {
                        *difference = a.difference(b);
                    }
                });
                for (slot, _, _, difference) in &pairs {
                    if let &Some([x0, y0, x1, y1]) = difference {
                        let rect = changed.entry(*slot).or_insert([x0, y0, x1, y1]);
                        *rect = [rect[0].min(x0), rect[1].min(y0), rect[2].max(x1), rect[3].max(y1)];
                    }
                }
                if swaps.iter().any(|s| s.plane == LayerPlane::Mask) {
                    layer.mask.enabled = true;
                    layer.mask_touched = true;
                }
                for (slot, [x0, y0, x1, y1]) in changed {
                    let (left, top) = ((slot % cols) << DIRTY_TILE_SHIFT, (slot / cols) << DIRTY_TILE_SHIFT);
                    let rect = [left + x0, top + y0, (left + x1).min(w), (top + y1).min(h)];
                    self.dirty_tiles.mark_rect(rect[0], rect[1], rect[2], rect[3]);
                    self.grow_dirty_rect(rect);
                }
                self.dirty_channels |= PACK_CH_ALL;
                self.note_layer_edit(layer_id);
                UndoChange::Tiles(swaps)
            }
        };
        let strokes = match patch.strokes {
            StrokeRecords::Kept(count) => {
                let first = self.recorded_strokes.len().saturating_sub(count);
                StrokeRecords::TakenBack(self.recorded_strokes.split_off(first))
            }
            StrokeRecords::TakenBack(strokes) => {
                let count = strokes.len();
                self.recorded_strokes.extend(strokes);
                StrokeRecords::Kept(count)
            }
        };
        let steps = patch.steps.and_then(|steps| Some(find_layer_mut(&mut self.layers, layer_id)?.swap_steps(steps)));
        Some(MaterialUndoPatch { layer_id, change, strokes, steps })
    }

    fn grow_dirty_rect(&mut self, [x0, y0, x1, y1]: [u32; 4]) {
        self.dirty_rect = Some(match self.dirty_rect {
            Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
            None => [x0, y0, x1, y1],
        });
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
                    // UV-continuous BFS across triangles sharing vertices with matching UV coordinates.
                    // Reuse existing geometry adjacency CSR when available to avoid full-mesh CSR rebuild.
                    let cu = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
                    let vc = g.vertex_count();
                    let mut vis = vec![false; tc];
                    let mut q = vec![seed_tri];
                    vis[seed_tri] = true;
                    let mut head = 0usize;
                    if g.adjacency.vert_tri_offsets.len() == vc + 1 {
                        while head < q.len() {
                            let t = q[head];
                            head += 1;
                            for k in 0..3 {
                                let c0 = t * 3 + k;
                                let v = g.tri_indices[c0];
                                for &nt_u32 in g.adjacency.tris_of(v) {
                                    let nt = nt_u32 as usize;
                                    if vis[nt] { continue; }
                                    let uv_match = if let Some(cuv) = cu {
                                        let nb = nt * 3;
                                        let mut matched = false;
                                        for nk in 0..3 {
                                            if g.tri_indices[nb + nk] == v {
                                                let nc = nb + nk;
                                                if (cuv[c0][0] - cuv[nc][0]).abs() < 1e-3 && (cuv[c0][1] - cuv[nc][1]).abs() < 1e-3 {
                                                    matched = true;
                                                    break;
                                                }
                                            }
                                        }
                                        matched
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
                    } else {
                        let mut offsets = vec![0u32; vc + 1];
                        for &vi in &g.tri_indices[..tc * 3] {
                            offsets[vi as usize + 1] += 1;
                        }
                        for i in 0..vc {
                            offsets[i + 1] += offsets[i];
                        }
                        let mut cursor = offsets[..vc].to_vec();
                        let mut v2t: Vec<(u32, u32)> = vec![(0, 0); tc * 3];
                        for t in 0..tc {
                            for k in 0..3 {
                                let c = t * 3 + k;
                                let v = g.tri_indices[c] as usize;
                                let slot = cursor[v] as usize;
                                cursor[v] += 1;
                                v2t[slot] = (t as u32, c as u32);
                            }
                        }
                        while head < q.len() {
                            let t = q[head];
                            head += 1;
                            for k in 0..3 {
                                let c0 = t * 3 + k;
                                let v = g.tri_indices[c0] as usize;
                                let (lo, hi) = (offsets[v] as usize, offsets[v + 1] as usize);
                                for &(nt, nc) in &v2t[lo..hi] {
                                    let nt = nt as usize;
                                    if vis[nt] { continue; }
                                    let uv_match = if let Some(cuv) = cu {
                                        (cuv[c0][0] - cuv[nc as usize][0]).abs() < 1e-3 && (cuv[c0][1] - cuv[nc as usize][1]).abs() < 1e-3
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
                    }
                    q
                }
            }
            PolygonFillMode::ConnectedMesh => {
                // BFS across shared vertices from `seed_tri`, reusing existing geometry adjacency CSR when built.
                let vc = g.vertex_count();
                let mut vis = vec![false; tc];
                let mut q = vec![seed_tri];
                vis[seed_tri] = true;
                let mut head = 0usize;
                if g.adjacency.vert_tri_offsets.len() == vc + 1 {
                    while head < q.len() {
                        let t = q[head];
                        head += 1;
                        for k in 0..3 {
                            let v = g.tri_indices[t * 3 + k];
                            for &nt in g.adjacency.tris_of(v) {
                                let nt = nt as usize;
                                if !vis[nt] { vis[nt] = true; q.push(nt); }
                            }
                        }
                    }
                } else {
                    let mut offsets = vec![0u32; vc + 1];
                    for &vi in &g.tri_indices[..tc * 3] {
                        offsets[vi as usize + 1] += 1;
                    }
                    for i in 0..vc {
                        offsets[i + 1] += offsets[i];
                    }
                    let mut cursor = offsets[..vc].to_vec();
                    let mut v2t: Vec<u32> = vec![0; tc * 3];
                    for t in 0..tc {
                        for k in 0..3 {
                            let v = g.tri_indices[t * 3 + k] as usize;
                            let slot = cursor[v] as usize;
                            cursor[v] += 1;
                            v2t[slot] = t as u32;
                        }
                    }
                    while head < q.len() {
                        let t = q[head];
                        head += 1;
                        for k in 0..3 {
                            let v = g.tri_indices[t * 3 + k] as usize;
                            let (lo, hi) = (offsets[v] as usize, offsets[v + 1] as usize);
                            for &nt in &v2t[lo..hi] {
                                let nt = nt as usize;
                                if !vis[nt] { vis[nt] = true; q.push(nt); }
                            }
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
        let dirty_tiles = &mut self.dirty_tiles;
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else {
            if stroke_undo.is_some() {
                self.stroke_undo = stroke_undo;
            }
            return 0;
        };
        let mut filled = 0u32;
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
        let before = LayerTexels::of(layer);
        let mut shown = Vec::new();
        let do_base = brush.channels.contains(PbrChannelMask::BASE_COLOR);
        let do_opacity = brush.channels.contains(PbrChannelMask::OPACITY);
        let do_metallic = brush.channels.contains(PbrChannelMask::METALLIC);
        let do_roughness = brush.channels.contains(PbrChannelMask::ROUGHNESS);
        let do_height = brush.channels.contains(PbrChannelMask::HEIGHT);
        let do_emissive = brush.channels.contains(PbrChannelMask::EMISSIVE);
        let mv = mask_value.clamp(0.0, 1.0);
        let opacity_val = brush.base_color[3].clamp(0.0, 1.0);
        let tile_mask = (crate::paint_tile_engine::DIRTY_TILE_SIZE - 1) as usize;
        if fill_mask {
            let mut bmp: Option<&mut TiledTex<1>> = None;
            let mut cols = 0usize;
            let mut cur_slot = usize::MAX;
            let mut tile_ptr: *mut Tile<1> = std::ptr::null_mut();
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
                crate::surface_map::shown_texels([p0, p1, p2], (w, h), &mut shown);
                if shown.is_empty() {
                    continue;
                }
                if bmp.is_none() {
                    layer.mask.enabled = true;
                    layer.note_mask_paint();
                    let tex = std::sync::Arc::make_mut(
                        layer.mask.bitmap.get_or_insert_with(|| std::sync::Arc::new(TiledTex::new(w, h, [0.0]))),
                    );
                    cols = tex.tile_cols();
                    bmp = Some(tex);
                }
                let bmp = bmp.as_deref_mut().unwrap();
                for &([px, py], _) in &shown {
                    let slot = (py as usize >> DIRTY_TILE_SHIFT) * cols + (px as usize >> DIRTY_TILE_SHIFT);
                    if slot != cur_slot {
                        cur_slot = slot;
                        tile_ptr = bmp.tile_mut(slot) as *mut Tile<1>;
                    }
                    let loc = ((py as usize & tile_mask) << DIRTY_TILE_SHIFT) | (px as usize & tile_mask);
                    // SAFETY: `tile_ptr` points to the exclusively owned CoW tile inside `bmp` for `cur_slot`.
                    unsafe { (*tile_ptr)[loc] = [mv] };
                    dirty_tiles.mark_pixel(px, py);
                    filled += 1;
                    min_x = min_x.min(px); min_y = min_y.min(py);
                    max_x = max_x.max(px + 1); max_y = max_y.max(py + 1);
                }
            }
        } else if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
            let channels = std::sync::Arc::make_mut(channels);
            let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
            if do_emissive {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            }
            let cols = paint_alpha.tile_cols();
            let need_alpha = do_base || do_metallic || do_roughness || do_height;
            let need_base = do_base || do_opacity;
            let need_metal = do_metallic || do_opacity;
            let mut cur_slot = usize::MAX;
            let mut pa_ptr: *mut Tile<4> = std::ptr::null_mut();
            let mut bc_ptr: *mut Tile<4> = std::ptr::null_mut();
            let mut mt_ptr: *mut Tile<2> = std::ptr::null_mut();
            let mut rg_ptr: *mut Tile<1> = std::ptr::null_mut();
            let mut ht_ptr: *mut Tile<1> = std::ptr::null_mut();
            let mut em_ptr: *mut Tile<4> = std::ptr::null_mut();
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
                crate::surface_map::shown_texels([p0, p1, p2], (w, h), &mut shown);
                for &([px, py], _) in &shown {
                    let slot = (py as usize >> DIRTY_TILE_SHIFT) * cols + (px as usize >> DIRTY_TILE_SHIFT);
                    if slot != cur_slot {
                        cur_slot = slot;
                        if need_alpha { pa_ptr = paint_alpha.tile_mut(slot) as *mut Tile<4>; }
                        if need_base { bc_ptr = channels.base_color.tile_mut(slot) as *mut Tile<4>; }
                        if need_metal { mt_ptr = channels.metallic.tile_mut(slot) as *mut Tile<2>; }
                        if do_roughness { rg_ptr = channels.roughness.tile_mut(slot) as *mut Tile<1>; }
                        if do_height { ht_ptr = channels.height.tile_mut(slot) as *mut Tile<1>; }
                        if do_emissive { em_ptr = channels.emissive.tile_mut(slot) as *mut Tile<4>; }
                    }
                    let loc = ((py as usize & tile_mask) << DIRTY_TILE_SHIFT) | (px as usize & tile_mask);
                    // SAFETY: each non-null pointer targets an exclusively owned CoW tile on a distinct channel plane.
                    unsafe {
                        if do_base {
                            (*pa_ptr)[loc][0] = 1.0;
                            let c = &mut (*bc_ptr)[loc];
                            c[0] = brush.base_color[0];
                            c[1] = brush.base_color[1];
                            c[2] = brush.base_color[2];
                        }
                        if do_opacity {
                            (*mt_ptr)[loc][1] = 1.0;
                            (*bc_ptr)[loc][3] = opacity_val;
                        }
                        if do_metallic {
                            (*pa_ptr)[loc][1] = 1.0;
                            (*mt_ptr)[loc][0] = brush.metallic;
                        }
                        if do_roughness {
                            (*pa_ptr)[loc][2] = 1.0;
                            (*rg_ptr)[loc] = [brush.roughness];
                        }
                        if do_height {
                            (*pa_ptr)[loc][3] = 1.0;
                            (*ht_ptr)[loc] = [brush.height];
                        }
                        if do_emissive {
                            (*em_ptr)[loc] = [brush.emissive[0], brush.emissive[1], brush.emissive[2], 1.0];
                        }
                    }
                    dirty_tiles.mark_pixel(px, py);
                    filled += 1;
                    min_x = min_x.min(px); min_y = min_y.min(py);
                    max_x = max_x.max(px + 1); max_y = max_y.max(py + 1);
                }
            }
        }
        if filled > 0 {
            let rx0 = min_x;
            let ry0 = min_y;
            let rx1 = max_x.min(w);
            let ry1 = max_y.min(h);
            if fill_mask {
                self.push_texel_undo(layer_id, &before);
            } else if let Some(su) = &mut stroke_undo {
                su.rect = Some(match su.rect {
                    Some([ax0, ay0, ax1, ay1]) => [ax0.min(rx0), ay0.min(ry0), ax1.max(rx1), ay1.max(ry1)],
                    None => [rx0, ry0, rx1, ry1],
                });
            }
            let ch_mask = if fill_mask { PACK_CH_ALL } else { pack_channels_for_pbr_mask(brush.channels, false) };
            self.grow_dirty_rect([rx0, ry0, rx1, ry1]);
            self.dirty_channels |= ch_mask;
            self.note_layer_edit(layer_id);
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
        let corner_cols = mesh.corner_colors().filter(|c| c.len() == tc * 3);
        let corner_cols = corner_cols.as_deref();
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
        // Triangles land anywhere in the atlas, so they are baked into whole textures and tiled afterwards.
        let (mut base, mut alpha) = (channels.base_color.to_texture(), paint_alpha.to_texture());

        #[inline]
        fn srgb_to_lin(c: f32) -> f32 {
            let v = c.clamp(0.0, 1.0);
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        }

        // Pre-convert per-vertex sRGB colors once so shared vertices avoid repeated `powf(2.4)` per triangle.
        let lin_vert_cols: Option<Vec<[f32; 3]>> = if corner_cols.is_none() {
            vert_cols.map(|vcols| {
                vcols
                    .iter()
                    .map(|c| [srgb_to_lin(c[0]), srgb_to_lin(c[1]), srgb_to_lin(c[2])])
                    .collect()
            })
        } else {
            None
        };

        let g = &mesh.geom;
        let bc_p = base.data.as_mut_ptr() as usize;
        let pa_p = alpha.data.as_mut_ptr() as usize;
        let any_flag = std::sync::atomic::AtomicBool::new(false);
        let bake_range = |start: usize, end: usize| unsafe {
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
                let e0x = p1[1] - p2[1];
                let e0y = p2[0] - p1[0];
                let e1x = p2[1] - p0[1];
                let e1y = p0[0] - p2[0];
                let denom = e0x * (p0[0] - p2[0]) + e0y * (p0[1] - p2[1]);
                if denom.abs() < 1e-8 {
                    continue;
                }
                let inv_d = 1.0 / denom;
                let (ca, cb, cc) = if let Some(cc_src) = corner_cols {
                    let (ra, rb, rc) = (cc_src[tb], cc_src[tb + 1], cc_src[tb + 2]);
                    let ca = [srgb_to_lin(ra[0]), srgb_to_lin(ra[1]), srgb_to_lin(ra[2])];
                    let cb = if rb[0].to_bits() == ra[0].to_bits()
                        && rb[1].to_bits() == ra[1].to_bits()
                        && rb[2].to_bits() == ra[2].to_bits()
                    {
                        ca
                    } else {
                        [srgb_to_lin(rb[0]), srgb_to_lin(rb[1]), srgb_to_lin(rb[2])]
                    };
                    let cc = if rc[0].to_bits() == ra[0].to_bits()
                        && rc[1].to_bits() == ra[1].to_bits()
                        && rc[2].to_bits() == ra[2].to_bits()
                    {
                        ca
                    } else if rc[0].to_bits() == rb[0].to_bits()
                        && rc[1].to_bits() == rb[1].to_bits()
                        && rc[2].to_bits() == rb[2].to_bits()
                    {
                        cb
                    } else {
                        [srgb_to_lin(rc[0]), srgb_to_lin(rc[1]), srgb_to_lin(rc[2])]
                    };
                    (ca, cb, cc)
                } else {
                    let lvc = lin_vert_cols.as_ref().unwrap();
                    (lvc[a], lvc[b], lvc[c])
                };
                let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32;
                let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32;
                let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32;
                let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32;
                let dl0_dx = e0x * inv_d;
                let dl1_dx = e1x * inv_d;
                let dl0_dy = e0y * inv_d;
                let dl1_dy = e1y * inv_d;
                let fx0 = x0 as f32 + 0.5 - p2[0];
                let fy0 = y0 as f32 + 0.5 - p2[1];
                let dl2_dx = -(dl0_dx + dl1_dx);
                let mut l0_row = dl0_dx * fx0 + dl0_dy * fy0;
                let mut l1_row = dl1_dx * fx0 + dl1_dy * fy0;
                let span_w = (x1 - x0) as f32;
                let use_clip = x1 - x0 >= 8;
                let mut hit_any = false;
                for py in y0..=y1 {
                    let row = py as usize * wu;
                    let (kx0, kx1) = if use_clip {
                        let mut lo = 0.0f32;
                        let mut hi = span_w;
                        let mut ok = true;
                        for (val, slope) in [
                            (l0_row + 2e-4, dl0_dx),
                            (l1_row + 2e-4, dl1_dx),
                            (1.0 + 2e-4 - l0_row - l1_row, dl2_dx),
                        ] {
                            if slope > 1e-12 {
                                lo = lo.max(-val / slope);
                            } else if slope < -1e-12 {
                                hi = hi.min(-val / slope);
                            } else if val < 0.0 {
                                ok = false;
                                break;
                            }
                        }
                        if !ok || lo > hi {
                            l0_row += dl0_dy;
                            l1_row += dl1_dy;
                            continue;
                        }
                        let a = (lo.floor() as i32 - 1).max(0) as u32;
                        let b = (hi.ceil() as i32 + 1).min((x1 - x0) as i32) as u32;
                        (a, b)
                    } else {
                        (0u32, x1 - x0)
                    };
                    let mut l0 = l0_row + kx0 as f32 * dl0_dx;
                    let mut l1 = l1_row + kx0 as f32 * dl1_dx;
                    for px in (x0 + kx0)..=(x0 + kx1) {
                        let l2 = 1.0 - l0 - l1;
                        if l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4 {
                            hit_any = true;
                            local_baked = true;
                            let idx = row + px as usize;
                            let r = (ca[0] * l0 + cb[0] * l1 + cc[0] * l2).clamp(0.0, 1.0);
                            let gr = (ca[1] * l0 + cb[1] * l1 + cc[1] * l2).clamp(0.0, 1.0);
                            let bl = (ca[2] * l0 + cb[2] * l1 + cc[2] * l2).clamp(0.0, 1.0);
                            *dbc.add(idx) = [r, gr, bl, 1.0];
                            (*dpa.add(idx))[0] = 1.0;
                        }
                        l0 += dl0_dx;
                        l1 += dl1_dx;
                    }
                    l0_row += dl0_dy;
                    l1_row += dl1_dy;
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
        };
        if tc >= 16_384 {
            parallel_for(tc, 4096, bake_range);
        } else {
            bake_range(0, tc);
        }
        let baked_any = any_flag.load(std::sync::atomic::Ordering::Relaxed);
        if baked_any {
            let strict_inside = &self.uv_strict_inside;
            if strict_inside.len() == (w as usize) * (h as usize) {
                // Texels that only show the edge of a triangle take the colors around them, from one to the next.
                let mut bare: Vec<usize> = (0..strict_inside.len()).filter(|&at| strict_inside[at] != 0 && alpha.data[at][0] <= 1e-6).collect();
                loop {
                    let mut fills: Vec<(usize, [f32; 4])> = Vec::new();
                    bare.retain(|&at| {
                        let (x, y) = (at % wu, at / wu);
                        let near = (y.saturating_sub(1)..(y + 2).min(h as usize)).flat_map(|y| (x.saturating_sub(1)..(x + 2).min(wu)).map(move |x| y * wu + x));
                        let (mut sum, mut count) = ([0.0f32; 3], 0.0f32);
                        for other in near.filter(|&other| alpha.data[other][0] > 0.5) {
                            (0..3).for_each(|k| sum[k] += base.data[other][k]);
                            count += 1.0;
                        }
                        if count > 0.0 {
                            let [r, g, b] = sum.map(|v| v / count);
                            fills.push((at, [r, g, b, 1.0]));
                        }
                        count == 0.0
                    });
                    if fills.is_empty() {
                        break;
                    }
                    for (at, color) in fills {
                        base.data[at] = color;
                        alpha.data[at][0] = 1.0;
                    }
                }
            }
            channels.base_color = TiledTex::from_tex2d(&base, channels.base_color.blank_value());
            *paint_alpha = TiledTex::from_tex2d(&alpha, paint_alpha.blank_value());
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
        if !surface_dabs::is_sound(center, radius, strength) {
            return 0;
        }
        self.sync_uv_gutter(mesh);
        let radius = radius.max(1e-5);
        let copies = surface_dabs::dab_copies(center, symmetry, self.brush_sym_origin, self.brush_radial_count, self.brush_radial_axis);
        let fronts = surface_dabs::dab_fronts(self.brush_front_face, symmetry, self.brush_radial_count, self.brush_radial_axis);
        let mut frames = std::mem::take(&mut self.stroke_anchors);
        if frames.len() != copies.len() {
            frames = stroke_frames(mesh, &first_points(&copies), radius, symmetry, self.brush_radial_count, self.brush_radial_axis);
        }
        let stamp = self.brush_alpha.take();
        let dabs = Dabs {
            copies: &copies,
            fronts: &fronts,
            front_min: 0.05,
            frames: &frames,
            radius,
            falloff,
            hardness: 0.0,
            strength,
            flow: 1.0,
            stamp: stamp.as_deref(),
            angle: self.brush_angle_rad,
            face_group: self.active_face_group,
        };
        let texels = self.open_mask(layer_id, target_value).map_or(0, |(value, everywhere)| self.lay_mask(mesh, layer_id, &dabs, value, everywhere));
        self.brush_alpha = stamp;
        self.stroke_anchors = frames;
        texels
    }

    /// Brings the open mask of a layer closer to `value` under `dabs`. `everywhere` says that opening it changed all of it.
    fn lay_mask(&mut self, mesh: &Mesh, layer_id: u32, dabs: &Dabs, value: f32, everywhere: bool) -> u32 {
        self.ensure_cached_tri_uvs(mesh);
        let source = surface_dabs::uv_mesh(mesh, &self.cached_tri_uvs, (self.width, self.height), (self.udim_cols, self.udim_rows));
        let Some(layer) = find_layer_mut(&mut self.layers, layer_id) else { return 0 };
        let channels = pack_channels_for_pbr_mask(layer.channels, false) | PACK_CH_BASE;
        let Some(slots) = layer.mask.bitmap.as_mut().map(|bitmap| std::sync::Arc::make_mut(bitmap).slots()) else { return 0 };
        let painted = self.surface.paint(&source, dabs, |tile, hits| {
            // SAFETY: a tile is painted by one thread at a time, and the mask outlives the call.
            let texels = unsafe { &mut *slots.write(tile as usize) };
            hits.for_each(|texel, weight| {
                let [old] = texels[texel];
                texels[texel] = [(old + (value - old) * weight).clamp(0.0, 1.0)];
            });
        });
        let texels = self.note_painted(layer_id, &painted, channels);
        if let Some(layer) = find_layer_mut(&mut self.layers, layer_id) {
            layer.cache_dirty |= everywhere;
            layer.mask_touched |= !everywhere && texels > 0;
        }
        if everywhere {
            self.mark_full_dirty();
        }
        texels
    }

    /// The mask's generators as a bitmap to paint on, and whether the composite shows just that already.
    fn bake_mask(&mut self, layer_id: u32) -> Option<(TiledTex<1>, bool)> {
        let layer = find_layer_mut(&mut self.layers, layer_id)?;
        let size = (self.width, self.height);
        if layer.mask.reads_anchor() {
            // The anchored layers have to be up to date for the mask to read them.
            self.evaluate_dirty();
            let view = StackView {
                size,
                udims: (self.udim_cols, self.udim_rows),
                mesh_maps: &self.mesh_maps,
                hdr: self.hdr_unclamped,
                custom: &self.custom_channels,
                gate: PACK_CH_ALL,
                pass: Pass::Channels,
            };
            let rect = [0, 0, size.0, size.1];
            let anchors = anchors_below(&self.layers, layer_id, &view, rect);
            let mask = &find_layer_ref(&self.layers, layer_id)?.mask;
            return Some((TiledTex::from_tex2d(&mask.evaluate_rect(rect, view.masks(), &anchors), [0.0]), false));
        }
        if !layer.cache_dirty && !layer.mask_touched {
            if let Some(evaluated) = layer.cached_mask.take() {
                return Some((evaluated, true));
            }
        }
        let view = MaskView { mesh_maps: &self.mesh_maps, size, udims: (self.udim_cols, self.udim_rows) };
        Some((layer.mask.evaluate_tiled(view), false))
    }

    /// Gets the mask of a layer ready for a brush that paints `value`: there is one, and it is a bitmap instead of generators. An
    /// open stroke notes how the layers were. Returns the value for the bitmap, and whether the mask may have changed everywhere.
    fn open_mask(&mut self, layer_id: u32, value: f32) -> Option<(f32, bool)> {
        let mask = &find_layer_ref(&self.layers, layer_id)?.mask;
        let created = !mask.enabled;
        let bakes = mask.enabled && mask.bitmap.is_none() && !mask.effects.is_empty();
        let baked = if bakes { self.bake_mask(layer_id) } else { None };
        if let Some(stroke) = self.stroke_undo.as_mut().filter(|stroke| stroke.layer_id == layer_id && stroke.structural_snapshot.is_none()) {
            if created || baked.is_some() {
                let mut layers = clone_layers_for_undo(&self.layers);
                // Undo shows the generators again. The bitmap shares these tiles until they are painted.
                if let (Some((baked, _)), Some(layer)) = (&baked, find_layer_mut(&mut layers, layer_id)) {
                    layer.cached_mask = Some(baked.clone());
                }
                stroke.structural_snapshot = Some((layers, self.next_id));
            }
        }
        let size = (self.width, self.height);
        let mask = &mut find_layer_mut(&mut self.layers, layer_id)?.mask;
        let value = value.clamp(0.0, 1.0);
        let mut everywhere = created || mask.bitmap.is_none();
        // A new mask starts white (1.0) when the brush hides, and black (0.0) when it reveals.
        let blank = if created && value < 0.5 { 1.0 } else { 0.0 };
        if let Some((baked, shown)) = baked {
            mask.bitmap = Some(std::sync::Arc::new(baked));
            everywhere = !shown;
        } else if created || mask.bitmap.is_none() {
            mask.bitmap = Some(std::sync::Arc::new(TiledTex::new(size.0, size.1, [blank])));
        }
        if created || bakes {
            mask.effects.clear();
            mask.invert_final = false;
            mask.steps = None;
        }
        mask.enabled = true;
        Some((if mask.invert_final { 1.0 - value } else { value }, everywhere))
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
        let sym_origin = self.brush_sym_origin;
        let radial_count = self.brush_radial_count;
        let radial_axis = self.brush_radial_axis;
        let front_face = self.brush_front_face;
        let brush_alpha = self.brush_alpha.clone();
        let r = radius.max(1e-5);

        let (copies, fronts) = brush_copies(mesh, points, r, symmetry, sym_origin, radial_count, radial_axis, front_face);
        let mut stroke_anchors = std::mem::take(&mut self.stroke_anchors);
        if stroke_anchors.len() != copies.len() {
            stroke_anchors = stroke_frames(mesh, &first_points(&copies), r, symmetry, radial_count, radial_axis);
        }
        let Some((tv, full_dirty)) = self.open_mask(layer_id, target_value) else {
            self.stroke_anchors = stroke_anchors;
            return 0;
        };
        if !self.replaying_strokes && self.stroke_undo.as_ref().is_some_and(|stroke| stroke.layer_id == layer_id) {
            self.record_mask_paint(MaskStroke {
                dabs: points.to_vec(),
                value: tv,
                radius,
                strength,
                falloff,
                symmetry,
                sym_origin,
                radial_count,
                radial_axis,
                front_face,
                hardness: self.brush_falloff_hardness,
                face_group: self.active_face_group,
                brush_alpha: match self.active_mask_records.first() {
                    Some(first) => first.brush_alpha.clone(),
                    None => brush_alpha.clone(),
                },
                brush_angle_rad: self.brush_angle_rad,
            });
        }
        let dabs = Dabs {
            copies: &copies,
            fronts: &fronts,
            front_min: 0.05,
            frames: &stroke_anchors,
            radius: r,
            falloff,
            hardness: self.brush_falloff_hardness.clamp(0.0, 1.0),
            strength,
            flow: 1.0,
            stamp: brush_alpha.as_deref(),
            angle: self.brush_angle_rad,
            face_group: self.active_face_group,
        };
        let texels = self.lay_mask(mesh, layer_id, &dabs, tv, full_dirty);
        self.stroke_anchors = stroke_anchors;
        texels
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
        self.regain_composite();
        let spreads = self.layers.iter().any(MaterialLayer::spreads_changes);
        if spreads && (self.dirty_rect.is_some() || !self.dirty_tiles.is_empty()) {
            self.mark_full_dirty();
        }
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
        let mut eval_tiles = match self.eval_tiles_scratch.take() {
            Some(mut scratch) if scratch.width == w && scratch.height == h => {
                scratch.clear();
                scratch
            }
            _ => DirtyTileGrid::new(w, h),
        };
        std::mem::swap(&mut eval_tiles, &mut self.dirty_tiles);
        let mut eval_channels = if self.dirty_channels == 0 { PACK_CH_ALL } else { self.dirty_channels };
        self.dirty_channels = 0;
        let height_known_varied = self.dirty_height_varied;
        self.dirty_height_varied = false;

        // Changes in opposite corners span the whole texture without covering it.
        let is_full = eval_tiles.is_fully_dirty();
        let need_normal = is_full || (eval_channels & PACK_CH_NORMAL) != 0;
        let need_base = is_full || (eval_channels & PACK_CH_BASE) != 0;
        let need_aorm = is_full || (eval_channels & PACK_CH_AORM) != 0;
        let need_emissive = is_full || (eval_channels & PACK_CH_EMISSIVE) != 0;

        let custom_specs_empty = self.custom_channels.is_empty();
        let below_eligible = !is_full
            && self.layers.len() >= 2
            && custom_specs_empty
            && !self.layers.iter().any(|l| {
                l.any(&|l: &MaterialLayer| {
                    l.anchor_name.is_some()
                        || l.mask.reads_anchor()
                        // The cache keeps gray channels as one number, and a gradient can color them.
                        || matches!(l.kind, MaterialLayerKind::Adjustment { filter: LayerFilter::GradientMap { .. } })
                })
            });
        let edit_idx_opt = if below_eligible {
            self.last_edited_layer_id
                .and_then(|eid| self.layers.iter().position(|l| l.contains(eid)))
                .map(|idx| (self.layers[idx].id, idx))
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
        let seams_fit = !self.seams.is_empty() && self.uv_inside_mask.len() == (w as usize) * (h as usize);
        let has_gutter = self.uv_gutter_source.len() == (w as usize) * (h as usize);
        let seam_blend = Some(self.seam_blend_px.min(MAX_RADIUS)).filter(|&radius| radius > 0 && seams_fit);
        if let Some(radius) = seam_blend.filter(|_| !is_full) {
            self.seams.spread(&mut eval_tiles, radius);
        }
        // A changed height tilts the texels next to it, and those next to the gutter that copies it.
        let expand_for_normals = |tiles: &mut DirtyTileGrid| (0..=u32::from(has_gutter)).for_each(|_| tiles.expand_for_normals());
        if !is_full && need_normal && !defer_normal {
            expand_for_normals(&mut eval_tiles);
        }

        let mut comp_rects = std::mem::take(&mut self.eval_rects_scratch);
        comp_rects.clear();
        if is_full {
            comp_rects.push([0, 0, w, h]);
        } else {
            eval_tiles.collect_tight_merged_rects(&mut comp_rects);
        }
        if comp_rects.is_empty() {
            self.eval_rects_scratch = comp_rects;
            self.eval_tiles_scratch = Some(eval_tiles);
            return [0, 0, 0, 0];
        }
        let mut union_comp = [w, h, 0u32, 0u32];
        for &r in &comp_rects {
            union_comp[0] = union_comp[0].min(r[0]);
            union_comp[1] = union_comp[1].min(r[1]);
            union_comp[2] = union_comp[2].max(r[2]);
            union_comp[3] = union_comp[3].max(r[3]);
        }

        let mesh_maps = &self.mesh_maps;
        let wu = w as usize;
        let hdr_mode = self.hdr_unclamped;
        let ch_gate = if is_full { PACK_CH_ALL } else { eval_channels };
        let view = StackView { size: (w, h), udims: (self.udim_cols, self.udim_rows), mesh_maps, hdr: hdr_mode, custom: &self.custom_channels, gate: ch_gate, pass: Pass::Channels };

        let mut layer_passes = 0u32;
        let mut actual_need_normal = need_normal;
        let mut normal_comp_rects: Vec<[u32; 4]> = Vec::new();
        let mut keeps_below = false;

        if let Some((edit_id, edit_idx)) = edit_idx_opt {
            // A plain fill is as quick to blend again as to look up.
            keeps_below = edit_idx > 1 || !self.layers[0].is_plain_fill();
            let below = if keeps_below {
                let cache = match self.below_cache.take() {
                    Some(mut cache) if cache.width == w && cache.height == h => {
                        if cache.active_layer_id != edit_id || cache.active_layer_idx != edit_idx {
                            cache.active_layer_id = edit_id;
                            cache.active_layer_idx = edit_idx;
                            cache.invalidate();
                        }
                        cache
                    }
                    _ => BelowLayerCache::new(w, h, edit_id, edit_idx),
                };
                let cache = self.below_cache.insert(cache);
                fill_below(&mut self.layers[..edit_idx], cache, &comp_rects, &view);
                Some(&*cache)
            } else {
                None
            };
            let layers = &mut self.layers[if keeps_below { edit_idx } else { 0 }..];
            layer_passes = layers.len() as u32;
            let height_changed = composite(layers, &mut self.composite, &comp_rects, below, false, if defer_normal { Relief::Height } else { Relief::Both }, &view);
            if defer_normal && !height_changed {
                actual_need_normal = false;
                eval_channels &= !PACK_CH_NORMAL;
            }
        } else {
            composite(&mut self.layers, &mut self.composite, &comp_rects, None, spreads, Relief::Both, &view);
            layer_passes += self.layers.len() as u32;
        }
        self.last_eval_layer_passes = layer_passes;
        self.layers.iter_mut().for_each(|layer| layer.settle_mask(true));

        // Blended here, while `eval_tiles` holds just the texels that were composited.
        if let Some(radius) = seam_blend {
            self.seams.blend(&mut self.composite, &eval_tiles, radius, if is_full { PACK_CH_ALL } else { eval_channels }, &self.uv_inside_mask);
        }

        // The stroke did change heights, so the normals around them need to be composited.
        if defer_normal && actual_need_normal {
            expand_for_normals(&mut eval_tiles);
            eval_tiles.collect_tight_merged_rects(&mut normal_comp_rects);
            for &r in &normal_comp_rects {
                union_comp[0] = union_comp[0].min(r[0]);
                union_comp[1] = union_comp[1].min(r[1]);
                union_comp[2] = union_comp[2].max(r[2]);
                union_comp[3] = union_comp[3].max(r[3]);
            }
            if let Some((_, edit_idx)) = edit_idx_opt {
                let view = StackView { gate: PACK_CH_NORMAL, ..view };
                let mut below = self.below_cache.as_mut().filter(|_| keeps_below);
                if let Some(cache) = &mut below {
                    fill_below(&mut self.layers[..edit_idx], cache, &normal_comp_rects, &view);
                }
                let layers = &mut self.layers[if keeps_below { edit_idx } else { 0 }..];
                composite(layers, &mut self.composite, &normal_comp_rects, below.as_deref(), false, Relief::Normal, &view);
            }
        }
        let active_normal_rects: &[[u32; 4]] = if !normal_comp_rects.is_empty() {
            &normal_comp_rects
        } else {
            &comp_rects
        };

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
            let mut dirty_ids = std::mem::take(&mut self.eval_dirty_ids_scratch);
            dirty_ids.clear();
            eval_tiles.collect_dirty_tile_indices(&mut dirty_ids);
            let w_pow2 = wu.is_power_of_two();
            let w_mask = wu.saturating_sub(1);
            let w_shift = wu.trailing_zeros();
            let xy_of = |idx: usize| -> (u32, u32) {
                if w_pow2 {
                    ((idx & w_mask) as u32, (idx >> w_shift) as u32)
                } else {
                    ((idx % wu) as u32, (idx / wu) as u32)
                }
            };
            for &tid in &dirty_ids {
                if let Some(bucket) = self.gutter_by_tile.get(tid as usize) {
                    for &(dst, src) in bucket {
                        let (dx, dy) = xy_of(dst as usize);
                        let dt = ((dy >> DIRTY_TILE_SHIFT) as usize * tile_cols + (dx >> DIRTY_TILE_SHIFT) as usize) as u32;
                        if dt != tid && eval_tiles.is_tile_dirty(dx >> DIRTY_TILE_SHIFT, dy >> DIRTY_TILE_SHIFT) {
                            continue;
                        }
                        let (sx, sy) = xy_of(src as usize);
                        if eval_tiles.contains_pixel(sx, sy) || eval_tiles.contains_pixel(dx, dy) {
                            gutter_pairs.push((dst, src));
                            self.last_eval_tiles.mark_pixel(dx, dy);
                            union_pad[0] = union_pad[0].min(dx);
                            union_pad[1] = union_pad[1].min(dy);
                            union_pad[2] = union_pad[2].max(dx + 1);
                            union_pad[3] = union_pad[3].max(dy + 1);
                        }
                    }
                }
            }
            self.eval_dirty_ids_scratch = dirty_ids;
        } else if has_gutter && is_full {
            union_pad = [0, 0, w, h];
        }

        if actual_need_normal {
            // Pad heights into UV gutters first, so that UV borders don't look like cliffs.
            if has_gutter {
                let gutter = Gutter::new(
                    is_full,
                    has_gutter_index,
                    wu,
                    tile_cols,
                    &self.uv_gutter_source,
                    &self.tile_has_gutter,
                    &self.gutter_by_tile,
                    &gutter_pairs,
                );
                gutter.pad(&mut self.composite.height);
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
            if seams_fit {
                let w_pow2 = wu.is_power_of_two();
                let w_mask = wu.saturating_sub(1);
                let w_shift = wu.trailing_zeros();
                let xy_of = |idx: u32| -> (u32, u32) {
                    let i = idx as usize;
                    if w_pow2 {
                        ((i & w_mask) as u32, (i >> w_shift) as u32)
                    } else {
                        ((i % wu) as u32, (i / wu) as u32)
                    }
                };
                for texel in self.seams.stitch_normals(&mut self.composite, &eval_tiles) {
                    let (tx, ty) = xy_of(texel);
                    self.last_eval_tiles.mark_pixel(tx, ty);
                    union_pad = [union_pad[0].min(tx), union_pad[1].min(ty), union_pad[2].max(tx + 1), union_pad[3].max(ty + 1)];
                    // The gutter that copies the texel, unless it is copied already.
                    let tile = (ty >> DIRTY_TILE_SHIFT) as usize * tile_cols + (tx >> DIRTY_TILE_SHIFT) as usize;
                    let copies = self.gutter_by_tile.get(tile).into_iter().flatten().filter(|&&(_, source)| source == texel);
                    for &(copy, source) in copies {
                        let (cx, cy) = xy_of(copy);
                        if !eval_tiles.contains_pixel(cx, cy) {
                            self.last_eval_tiles.mark_pixel(cx, cy);
                            union_pad = [union_pad[0].min(cx), union_pad[1].min(cy), union_pad[2].max(cx + 1), union_pad[3].max(cy + 1)];
                            gutter_pairs.push((copy, source));
                        }
                    }
                }
            }
        }

        if has_gutter {
            let gutter = Gutter::new(
                is_full,
                has_gutter_index,
                wu,
                tile_cols,
                &self.uv_gutter_source,
                &self.tile_has_gutter,
                &self.gutter_by_tile,
                &gutter_pairs,
            );
            gutter.pad_composite(&mut self.composite, need_base, need_aorm, actual_need_normal, need_emissive);
        }
        self.eval_gutter_scratch = gutter_pairs;
        self.eval_rects_scratch = comp_rects;
        self.eval_tiles_scratch = Some(eval_tiles);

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

    /// **Crack-Free Seamless Geometric Height Displacement**: displaces mesh vertices along their smooth normals
    /// using the composited Height map (supporting multi-tile UDIMs!). Averages Height samples AND normals across
    /// all incident UV corners AND any coincident 3D seam-split vertices so UV seams NEVER crack, step, or pinch!
    pub fn displace_mesh_from_height(&self, mesh: &mut Mesh, strength: f32, midlevel: f32) -> u32 {
        displace_mesh_from_heights(&[(None, self)], mesh, strength, midlevel)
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
        let opened = if paint_mask { self.open_mask(layer_id, mask_value) } else { None };
        let everywhere = opened.is_some_and(|(_, everywhere)| everywhere);
        let mut stroke_undo = if self.stroke_undo.as_ref().map(|u| u.layer_id) == Some(layer_id) {
            self.stroke_undo.take()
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
        let tx0 = x0 >> 6;
        let tx1 = (x1 - 1) >> 6;
        let ty0 = y0 >> 6;
        let ty1 = (y1 - 1) >> 6;
        let mut painted = 0u32;
        if let Some((target, _)) = opened {
            layer.note_mask_paint();
            layer.cache_dirty |= everywhere;
            let Some(bmp) = layer.mask.bitmap.as_mut().map(std::sync::Arc::make_mut) else { return 0 };
            let tcols = bmp.tile_cols();
            let mut hit_tiles: Vec<(usize, u32, u32, u32, u32)> =
                Vec::with_capacity(((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize);
            for ty in ty0..=ty1 {
                let ly0 = y0.max(ty << 6);
                let ly1 = y1.min((ty + 1) << 6);
                let near_y = (cy.clamp(ly0 as f32 + 0.5, (ly1 - 1) as f32 + 0.5) - cy) * inv_ry;
                let near_y2 = near_y * near_y;
                for tx in tx0..=tx1 {
                    let lx0 = x0.max(tx << 6);
                    let lx1 = x1.min((tx + 1) << 6);
                    let near_x = (cx.clamp(lx0 as f32 + 0.5, (lx1 - 1) as f32 + 0.5) - cx) * inv_rx;
                    if near_x * near_x + near_y2 > 1.0 { continue; }
                    hit_tiles.push((ty as usize * tcols + tx as usize, lx0, lx1, ly0, ly1));
                }
            }
            let bmp_slots = bmp.slots();
            let stamp_ref = alpha_stamp.as_deref();
            let painted_atomic = std::sync::atomic::AtomicU32::new(0);
            let run = |beg: usize, end: usize| {
                let mut local = 0u32;
                for &(slot, lx0, lx1, ly0, ly1) in &hit_tiles[beg..end] {
                    let bmp_tile = unsafe { &mut *bmp_slots.write(slot) };
                    for py in ly0..ly1 {
                        let dy = (py as f32 + 0.5 - cy) * inv_ry;
                        let dy2 = dy * dy;
                        if dy2 > 1.0 { continue; }
                        let span = (1.0 - dy2).sqrt() * rx;
                        let row_x0 = ((cx - span).floor() as i32 - 1).max(lx0 as i32) as u32;
                        let row_x1 = ((cx + span).ceil() as i32 + 1).min(lx1 as i32) as u32;
                        let row_off = ((py & 63) << 6) as usize;
                        for px in row_x0..row_x1 {
                            let dx = (px as f32 + 0.5 - cx) * inv_rx;
                            let d2 = dx * dx + dy2;
                            if d2 > 1.0 { continue; }
                            let d = d2.sqrt();
                            let mut a = (eval_falloff_with_hardness(brush.falloff, d, hardness) * strength).clamp(0.0, 1.0);
                            if let Some(stamp) = stamp_ref {
                                let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                                let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                                a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                            }
                            if a <= 1e-6 { continue; }
                            let t_idx = row_off | (px & 63) as usize;
                            let cur = bmp_tile[t_idx][0];
                            bmp_tile[t_idx] = [(cur + (target - cur) * a).clamp(0.0, 1.0)];
                            local += 1;
                        }
                    }
                }
                if local > 0 {
                    painted_atomic.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                }
            };
            if hit_tiles.len() >= 4 {
                parallel_for(hit_tiles.len(), 1, run);
            } else if !hit_tiles.is_empty() {
                run(0, hit_tiles.len());
            }
            painted = painted_atomic.load(std::sync::atomic::Ordering::Relaxed);
        } else if let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind {
            let channels = std::sync::Arc::make_mut(channels);
            let paint_alpha = std::sync::Arc::make_mut(paint_alpha);
            if !eraser && brush.channels.contains(PbrChannelMask::EMISSIVE) {
                channels.emissive.ensure_allocated(PbrTextureSet::DEFAULT_PAINT_EMISSIVE);
            }
            let tcols = paint_alpha.tile_cols();
            let do_base = brush.channels.contains(PbrChannelMask::BASE_COLOR);
            let do_op = brush.channels.contains(PbrChannelMask::OPACITY);
            let do_met = brush.channels.contains(PbrChannelMask::METALLIC);
            let do_rough = brush.channels.contains(PbrChannelMask::ROUGHNESS);
            let do_height = brush.channels.contains(PbrChannelMask::HEIGHT);
            let do_em = brush.channels.contains(PbrChannelMask::EMISSIVE);
            let has_em = !channels.emissive.data.is_empty();
            let brush_op = brush.base_color[3].clamp(0.0, 1.0);
            let mut hit_tiles: Vec<(usize, u32, u32, u32, u32)> =
                Vec::with_capacity(((tx1 - tx0 + 1) * (ty1 - ty0 + 1)) as usize);
            for ty in ty0..=ty1 {
                let ly0 = y0.max(ty << 6);
                let ly1 = y1.min((ty + 1) << 6);
                let near_y = (cy.clamp(ly0 as f32 + 0.5, (ly1 - 1) as f32 + 0.5) - cy) * inv_ry;
                let near_y2 = near_y * near_y;
                for tx in tx0..=tx1 {
                    let lx0 = x0.max(tx << 6);
                    let lx1 = x1.min((tx + 1) << 6);
                    let near_x = (cx.clamp(lx0 as f32 + 0.5, (lx1 - 1) as f32 + 0.5) - cx) * inv_rx;
                    if near_x * near_x + near_y2 > 1.0 { continue; }
                    hit_tiles.push((ty as usize * tcols + tx as usize, lx0, lx1, ly0, ly1));
                }
            }
            let stamp_ref = alpha_stamp.as_deref();
            let painted_atomic = std::sync::atomic::AtomicU32::new(0);
            if eraser {
                let pa_slots = paint_alpha.slots();
                let met_slots = channels.metallic.slots();
                let em_slots = has_em.then(|| channels.emissive.slots());
                let run = |beg: usize, end: usize| {
                    let mut local = 0u32;
                    for &(slot, lx0, lx1, ly0, ly1) in &hit_tiles[beg..end] {
                        let pa_tile = unsafe { &mut *pa_slots.write(slot) };
                        let met_tile = unsafe { &mut *met_slots.write(slot) };
                        let mut em_tile = em_slots.map(|s| unsafe { &mut *s.write(slot) });
                        for py in ly0..ly1 {
                            let dy = (py as f32 + 0.5 - cy) * inv_ry;
                            let dy2 = dy * dy;
                            if dy2 > 1.0 { continue; }
                            let span = (1.0 - dy2).sqrt() * rx;
                            let row_x0 = ((cx - span).floor() as i32 - 1).max(lx0 as i32) as u32;
                            let row_x1 = ((cx + span).ceil() as i32 + 1).min(lx1 as i32) as u32;
                            let row_off = ((py & 63) << 6) as usize;
                            for px in row_x0..row_x1 {
                                let dx = (px as f32 + 0.5 - cx) * inv_rx;
                                let d2 = dx * dx + dy2;
                                if d2 > 1.0 { continue; }
                                let d = d2.sqrt();
                                let mut a = (eval_falloff_with_hardness(brush.falloff, d, hardness) * strength).clamp(0.0, 1.0);
                                if let Some(stamp) = stamp_ref {
                                    let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                                    let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                                    a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                                }
                                if a <= 1e-6 { continue; }
                                let t_idx = row_off | (px & 63) as usize;
                                let keep = (1.0 - a).clamp(0.0, 1.0);
                                let pa = &mut pa_tile[t_idx];
                                for k in 0..4 { pa[k] = (pa[k] * keep).clamp(0.0, 1.0); }
                                met_tile[t_idx][1] = (met_tile[t_idx][1] * keep).clamp(0.0, 1.0);
                                if let Some(em) = em_tile.as_deref_mut() {
                                    em[t_idx][3] = (em[t_idx][3] * keep).clamp(0.0, 1.0);
                                }
                                local += 1;
                            }
                        }
                    }
                    if local > 0 {
                        painted_atomic.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                    }
                };
                if hit_tiles.len() >= 4 {
                    parallel_for(hit_tiles.len(), 1, run);
                } else if !hit_tiles.is_empty() {
                    run(0, hit_tiles.len());
                }
            } else {
                let pa_slots = (do_base || do_met || do_rough || do_height).then(|| paint_alpha.slots());
                let bc_slots = (do_base || do_op).then(|| channels.base_color.slots());
                let met_slots = (do_met || do_op).then(|| channels.metallic.slots());
                let rough_slots = do_rough.then(|| channels.roughness.slots());
                let h_slots = do_height.then(|| channels.height.slots());
                let em_slots = do_em.then(|| channels.emissive.slots());
                let all_four_pbr = do_base && do_met && do_rough && do_height;
                let run = |beg: usize, end: usize| {
                    let mut local = 0u32;
                    for &(slot, lx0, lx1, ly0, ly1) in &hit_tiles[beg..end] {
                        let mut pa_tile = pa_slots.map(|s| unsafe { &mut *s.write(slot) });
                        let mut bc_tile = bc_slots.map(|s| unsafe { &mut *s.write(slot) });
                        let mut met_tile = met_slots.map(|s| unsafe { &mut *s.write(slot) });
                        let mut rough_tile = rough_slots.map(|s| unsafe { &mut *s.write(slot) });
                        let mut h_tile = h_slots.map(|s| unsafe { &mut *s.write(slot) });
                        let mut em_tile = em_slots.map(|s| unsafe { &mut *s.write(slot) });
                        for py in ly0..ly1 {
                            let dy = (py as f32 + 0.5 - cy) * inv_ry;
                            let dy2 = dy * dy;
                            if dy2 > 1.0 { continue; }
                            let span = (1.0 - dy2).sqrt() * rx;
                            let row_x0 = ((cx - span).floor() as i32 - 1).max(lx0 as i32) as u32;
                            let row_x1 = ((cx + span).ceil() as i32 + 1).min(lx1 as i32) as u32;
                            let row_off = ((py & 63) << 6) as usize;
                            for px in row_x0..row_x1 {
                                let dx = (px as f32 + 0.5 - cx) * inv_rx;
                                let d2 = dx * dx + dy2;
                                if d2 > 1.0 { continue; }
                                let d = d2.sqrt();
                                let mut a = (eval_falloff_with_hardness(brush.falloff, d, hardness) * strength).clamp(0.0, 1.0);
                                if let Some(stamp) = stamp_ref {
                                    let rx_u = (dx * ang_c - dy * ang_s) * 0.5 + 0.5;
                                    let ry_v = (dx * ang_s + dy * ang_c) * 0.5 + 0.5;
                                    a *= stamp.sample(rx_u, ry_v).clamp(0.0, 1.0);
                                }
                                if a <= 1e-6 { continue; }
                                let t_idx = row_off | (px & 63) as usize;
                                if all_four_pbr {
                                    let pa = pa_tile.as_deref_mut().unwrap();
                                    let p = pa[t_idx];
                                    if p[0] == p[1] && p[1] == p[2] && p[2] == p[3] {
                                        let (na, bw) = accum_channel_alpha(p[0], a);
                                        pa[t_idx] = [na; 4];
                                        let c = &mut bc_tile.as_deref_mut().unwrap()[t_idx];
                                        for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                                        let m = &mut met_tile.as_deref_mut().unwrap()[t_idx];
                                        m[0] += (brush.metallic - m[0]) * bw;
                                        let r = &mut rough_tile.as_deref_mut().unwrap()[t_idx];
                                        r[0] += (brush.roughness - r[0]) * bw;
                                        let hh = &mut h_tile.as_deref_mut().unwrap()[t_idx];
                                        hh[0] += (brush.height - hh[0]) * bw;
                                    } else {
                                        let (na0, bw0) = accum_channel_alpha(p[0], a);
                                        let (na1, bw1) = accum_channel_alpha(p[1], a);
                                        let (na2, bw2) = accum_channel_alpha(p[2], a);
                                        let (na3, bw3) = accum_channel_alpha(p[3], a);
                                        pa[t_idx] = [na0, na1, na2, na3];
                                        let c = &mut bc_tile.as_deref_mut().unwrap()[t_idx];
                                        for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw0; }
                                        let m = &mut met_tile.as_deref_mut().unwrap()[t_idx];
                                        m[0] += (brush.metallic - m[0]) * bw1;
                                        let r = &mut rough_tile.as_deref_mut().unwrap()[t_idx];
                                        r[0] += (brush.roughness - r[0]) * bw2;
                                        let hh = &mut h_tile.as_deref_mut().unwrap()[t_idx];
                                        hh[0] += (brush.height - hh[0]) * bw3;
                                    }
                                    if do_op {
                                        let m = met_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(m[t_idx][1], a);
                                        m[t_idx][1] = na;
                                        let c = &mut bc_tile.as_deref_mut().unwrap()[t_idx];
                                        c[3] += (brush_op - c[3]) * bw;
                                    }
                                } else {
                                    if do_base {
                                        let pa = pa_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(pa[t_idx][0], a);
                                        pa[t_idx][0] = na;
                                        let c = &mut bc_tile.as_deref_mut().unwrap()[t_idx];
                                        for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * bw; }
                                    }
                                    if do_op {
                                        let m = met_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(m[t_idx][1], a);
                                        m[t_idx][1] = na;
                                        let c = &mut bc_tile.as_deref_mut().unwrap()[t_idx];
                                        c[3] += (brush_op - c[3]) * bw;
                                    }
                                    if do_met {
                                        let pa = pa_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(pa[t_idx][1], a);
                                        pa[t_idx][1] = na;
                                        let m = &mut met_tile.as_deref_mut().unwrap()[t_idx];
                                        m[0] += (brush.metallic - m[0]) * bw;
                                    }
                                    if do_rough {
                                        let pa = pa_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(pa[t_idx][2], a);
                                        pa[t_idx][2] = na;
                                        let r = &mut rough_tile.as_deref_mut().unwrap()[t_idx];
                                        r[0] += (brush.roughness - r[0]) * bw;
                                    }
                                    if do_height {
                                        let pa = pa_tile.as_deref_mut().unwrap();
                                        let (na, bw) = accum_channel_alpha(pa[t_idx][3], a);
                                        pa[t_idx][3] = na;
                                        let hh = &mut h_tile.as_deref_mut().unwrap()[t_idx];
                                        hh[0] += (brush.height - hh[0]) * bw;
                                    }
                                }
                                if do_em {
                                    let em = &mut em_tile.as_deref_mut().unwrap()[t_idx];
                                    let (na, bw) = accum_channel_alpha(em[3], a);
                                    for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * bw; }
                                    em[3] = na;
                                }
                                local += 1;
                            }
                        }
                    }
                    if local > 0 {
                        painted_atomic.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                    }
                };
                if hit_tiles.len() >= 4 {
                    parallel_for(hit_tiles.len(), 1, run);
                } else if !hit_tiles.is_empty() {
                    run(0, hit_tiles.len());
                }
            }
            painted = painted_atomic.load(std::sync::atomic::Ordering::Relaxed);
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
        if everywhere {
            self.mark_full_dirty();
        }
        if stroke_undo.is_some() {
            self.stroke_undo = stroke_undo;
        }
        painted
    }
}

/// Bounds `[x0, y0, x1, y1]` of the texels that differ between two tiles.
fn tile_difference<const N: usize>(a: &Tile<N>, b: &Tile<N>) -> Option<[u32; 4]> {
    let side = 1usize << DIRTY_TILE_SHIFT;
    let mut bounds: Option<[usize; 4]> = None;
    for (y, (a, b)) in a.chunks_exact(side).zip(b.chunks_exact(side)).enumerate() {
        if a == b {
            continue;
        }
        let first = a.iter().zip(b).position(|(a, b)| a != b).unwrap_or(0);
        let last = a.iter().zip(b).rposition(|(a, b)| a != b).unwrap_or(side - 1);
        let [x0, y0, x1, _] = bounds.unwrap_or([first, y, last + 1, y + 1]);
        bounds = Some([x0.min(first), y0, x1.max(last + 1), y + 1]);
    }
    bounds.map(|b| b.map(|v| v as u32))
}

fn resample_tex(src: &Tex2D, nw: u32, nh: u32) -> Tex2D {
    if src.width == nw && src.height == nh {
        return src.clone();
    }
    let sw = src.width as usize;
    let sw_i = src.width as i32;
    let sh_i = src.height as i32;
    let sw_f = src.width as f32;
    let sh_f = src.height as f32;
    let sw_max_f = (sw_i - 1) as f32;
    let sh_max_f = (sh_i - 1) as f32;
    let nw_u = nw as usize;
    let nh_u = nh as usize;
    let total = nw_u * nh_u;
    let inv_nw = 1.0 / nw as f32;
    let inv_nh = 1.0 / nh as f32;
    let x_lut: Vec<(usize, usize, f32)> = (0..nw_u)
        .map(|x| {
            let u = (x as f32 + 0.5) * inv_nw;
            let fu = (u.clamp(0.0, 1.0) * sw_f - 0.5).clamp(0.0, sw_max_f);
            let x0 = (fu.floor() as i32).clamp(0, sw_i - 1);
            let x1 = (x0 + 1).min(sw_i - 1);
            (x0 as usize, x1 as usize, fu - x0 as f32)
        })
        .collect();
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(total);
    // SAFETY: `[f32; 4]` is Copy; every texel `0..total` is written below.
    unsafe { data.set_len(total) };
    let dst_p = data.as_mut_ptr() as usize;
    let src_data = &src.data;
    let x_lut_ref = &x_lut;
    parallel_for(nh_u, 16, |from, to| unsafe {
        let dp = dst_p as *mut [f32; 4];
        for y in from..to {
            let v = (y as f32 + 0.5) * inv_nh;
            let fv = (v.clamp(0.0, 1.0) * sh_f - 0.5).clamp(0.0, sh_max_f);
            let y0 = (fv.floor() as i32).clamp(0, sh_i - 1);
            let y1 = (y0 + 1).min(sh_i - 1);
            let ty = fv - y0 as f32;
            let row0 = &src_data[y0 as usize * sw..];
            let row1 = &src_data[y1 as usize * sw..];
            let dst_row = y * nw_u;
            for (x, &(x0, x1, tx)) in x_lut_ref.iter().enumerate() {
                let c00 = row0[x0];
                let c10 = row0[x1];
                let c01 = row1[x0];
                let c11 = row1[x1];
                let mut out = [0.0f32; 4];
                for k in 0..4 {
                    let a = c00[k] + (c10[k] - c00[k]) * tx;
                    let b = c01[k] + (c11[k] - c01[k]) * tx;
                    out[k] = a + (b - a) * ty;
                }
                *dp.add(dst_row + x) = out;
            }
        }
    });
    Tex2D { width: nw, height: nh, data }
}

/// For maps whose texels are identifiers.
fn resample_nearest(src: &Tex2D, nw: u32, nh: u32) -> Tex2D {
    if src.width == nw && src.height == nh {
        return src.clone();
    }
    let at = |i: u32, from: u32, to: u32| (u64::from(i) * u64::from(from) / u64::from(to)) as usize;
    let sw = src.width as usize;
    let nw_u = nw as usize;
    let nh_u = nh as usize;
    let total = nw_u * nh_u;
    let sx_lut: Vec<usize> = (0..nw).map(|x| at(x, src.width, nw)).collect();
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(total);
    // SAFETY: `[f32; 4]` is Copy; every texel `0..total` is written below.
    unsafe { data.set_len(total) };
    let fill_rows = |from: usize, to: usize, dst_p: usize| unsafe {
        let dp = dst_p as *mut [f32; 4];
        for y in from..to {
            let src_row = &src.data[at(y as u32, src.height, nh) * sw..];
            let dst_row = y * nw_u;
            for (x, &sx) in sx_lut.iter().enumerate() {
                *dp.add(dst_row + x) = src_row[sx];
            }
        }
    };
    let dst_p = data.as_mut_ptr() as usize;
    if total >= 16_384 {
        parallel_for(nh_u, 16, |from, to| fill_rows(from, to, dst_p));
    } else {
        fill_rows(0, nh_u, dst_p);
    }
    Tex2D { width: nw, height: nh, data }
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
    mesh_maps: &HashMap<MeshMapKind, BakedMap>,
    neutral_fallback: [f32; 4],
) -> Tex2D {
    if mode == ProjectionMode::Uv {
        return src.clone();
    }
    let Some(pos_map) = mesh_maps.get(&MeshMapKind::Position) else { return src.clone(); };
    let nrm_map = mesh_maps.get(&MeshMapKind::WorldNormal);
    let w = src.width;
    let h = src.height;
    let total = (w as usize) * (h as usize);
    let mut data: Vec<[f32; 4]> = Vec::with_capacity(total);
    // SAFETY: `[f32; 4]` is Copy; every texel `0..total` is written below.
    unsafe { data.set_len(total) };
    let dst_p = data.as_mut_ptr() as usize;
    let sc = tiling.max(0.05);
    let hard = hardness.clamp(1.0, 16.0);
    let hard_int = ((hard - hard.round()).abs() < 1e-4).then_some(hard.round() as i32);
    let pow2 = (w as usize).is_power_of_two() && (h as usize).is_power_of_two();
    let w_shift = (w as usize).trailing_zeros();
    let w_mask = (w as usize).saturating_sub(1);
    let h_mask = (h as usize).saturating_sub(1);
    let sample_at = |u: f32, v: f32| {
        if pow2 {
            src.sample_wrap_pow2(u, v, w_shift, w_mask, h_mask)
        } else {
            src.sample_wrap(u, v)
        }
    };
    const INV_TAU: f32 = 1.0 / std::f32::consts::TAU;
    const INV_PI: f32 = 1.0 / std::f32::consts::PI;
    parallel_for(total, 4096, |s, e| unsafe {
        let dst = dst_p as *mut [f32; 4];
        for i in s..e {
            let p = pos_map.texel(i);
            if p[3] < 0.5 {
                *dst.add(i) = neutral_fallback;
                continue;
            }
            let col = match mode {
                ProjectionMode::Uv => src.data[i],
                ProjectionMode::Planar => sample_at(p[0] * sc, p[1] * sc),
                ProjectionMode::Cylindrical => {
                    let u = ((p[2] - 0.5).atan2(p[0] - 0.5) * INV_TAU + 0.5) * sc;
                    sample_at(u, p[1] * sc)
                }
                ProjectionMode::Spherical => {
                    let dx = p[0] - 0.5;
                    let dy = p[1] - 0.5;
                    let dz = p[2] - 0.5;
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
                    let u = (dz.atan2(dx) * INV_TAU + 0.5) * sc;
                    let v = ((dy / r).clamp(-1.0, 1.0).asin() * INV_PI + 0.5) * sc;
                    sample_at(u, v)
                }
                ProjectionMode::Triplanar => {
                    let nw = nrm_map
                        .map(|nm| nm.texel(i).map(|n| n * 2.0 - 1.0))
                        .map(|[x, y, z, _]| [x, y, z])
                        .unwrap_or([0.0, 1.0, 0.0]);
                    let (ax, ay, az) = (nw[0].abs(), nw[1].abs(), nw[2].abs());
                    let (wx, wy, wz) = match hard_int {
                        Some(p_int) => (ax.powi(p_int), ay.powi(p_int), az.powi(p_int)),
                        None => (ax.powf(hard), ay.powf(hard), az.powf(hard)),
                    };
                    let inv = 1.0 / (wx + wy + wz).max(1e-6);
                    let (wx, wy, wz) = (wx * inv, wy * inv, wz * inv);
                    let mut acc = [0.0f32; 4];
                    if wx > 1e-4 {
                        let cx = sample_at(p[2] * sc, p[1] * sc);
                        for k in 0..4 { acc[k] += cx[k] * wx; }
                    }
                    if wy > 1e-4 {
                        let cy = sample_at(p[0] * sc, p[2] * sc);
                        for k in 0..4 { acc[k] += cy[k] * wy; }
                    }
                    if wz > 1e-4 {
                        let cz = sample_at(p[0] * sc, p[1] * sc);
                        for k in 0..4 { acc[k] += cz[k] * wz; }
                    }
                    acc
                }
            };
            *dst.add(i) = col;
        }
    });
    Tex2D { width: w, height: h, data }
}

/// Where the texels around UV islands take their values from.
enum Gutter<'a> {
    /// For each texel, the one to copy.
    Whole(&'a [u32]),
    /// Only tiles with gutter pixels, avoiding full-texture scans on full evaluations.
    Indexed {
        width: usize,
        tile_cols: usize,
        tile_has_gutter: &'a [u8],
        by_tile: &'a [Vec<(u32, u32)>],
    },
    /// Texels to write, each with the one to copy.
    Pairs(&'a [(u32, u32)]),
}

impl<'a> Gutter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        whole: bool,
        has_index: bool,
        width: usize,
        tile_cols: usize,
        sources: &'a [u32],
        tile_has_gutter: &'a [u8],
        by_tile: &'a [Vec<(u32, u32)>],
        pairs: &'a [(u32, u32)],
    ) -> Self {
        if !whole {
            Self::Pairs(pairs)
        } else if has_index && tile_has_gutter.len() == by_tile.len() {
            Self::Indexed { width, tile_cols, tile_has_gutter, by_tile }
        } else {
            Self::Whole(sources)
        }
    }

    fn pad<const N: usize>(&self, tex: &mut Texture<N>) {
        let texels = tex.data.as_mut_ptr() as usize;
        // SAFETY: sources lie within UV islands and are never written, and no texel is written twice.
        let copy = |to: usize, from: u32| unsafe {
            let texels = texels as *mut [f32; N];
            *texels.add(to) = *texels.add(from as usize);
        };
        match *self {
            Self::Whole(sources) => parallel_for(sources.len().min(tex.data.len()), 1 << 15, |from, to| {
                for (i, &source) in sources[from..to].iter().enumerate().filter(|(_, source)| **source != u32::MAX) {
                    copy(from + i, source);
                }
            }),
            Self::Indexed { width, tile_cols, tile_has_gutter, by_tile } => {
                let w_pow2 = width.is_power_of_two();
                let w_mask = width.saturating_sub(1);
                let w_shift = width.trailing_zeros();
                let y_shift = w_shift + DIRTY_TILE_SHIFT;
                let total = tex.data.len();
                parallel_for(by_tile.len(), 16, |from, to| {
                    for tid in from..to {
                        if tile_has_gutter[tid] == 0 {
                            continue;
                        }
                        let ty = tid / tile_cols;
                        let tx = tid - ty * tile_cols;
                        for &(dst, src) in &by_tile[tid] {
                            let d = dst as usize;
                            let belongs = if w_pow2 {
                                (d >> y_shift) == ty && ((d & w_mask) >> DIRTY_TILE_SHIFT) == tx
                            } else {
                                ((d / width) >> DIRTY_TILE_SHIFT) == ty && ((d % width) >> DIRTY_TILE_SHIFT) == tx
                            };
                            if belongs && d < total && (src as usize) < total {
                                copy(d, src);
                            }
                        }
                    }
                });
            }
            Self::Pairs(pairs) => {
                let run = |from: usize, to: usize| pairs[from..to].iter().for_each(|&(to, from)| copy(to as usize, from));
                if pairs.len() >= 8_192 { parallel_for(pairs.len(), 2048, run) } else { run(0, pairs.len()) }
            }
        }
    }

    /// Pads all active composite channels in a single pass over the gutter mapping.
    fn pad_composite(&self, composite: &mut Composite, need_base: bool, need_aorm: bool, need_normal: bool, need_emissive: bool) {
        if !(need_base || need_aorm || need_normal || need_emissive) {
            return;
        }
        let total = composite.base_color.data.len();
        let bc_p = need_base.then(|| composite.base_color.data.as_mut_ptr() as usize);
        let mt_p = need_aorm.then(|| composite.metallic.data.as_mut_ptr() as usize);
        let rg_p = need_aorm.then(|| composite.roughness.data.as_mut_ptr() as usize);
        let ao_p = need_aorm.then(|| composite.ao.data.as_mut_ptr() as usize);
        let nr_p = need_normal.then(|| composite.normal.data.as_mut_ptr() as usize);
        let em_p = need_emissive.then(|| composite.emissive.data.as_mut_ptr() as usize);
        // SAFETY: sources lie within UV islands and are never written, and each gutter `to` is written at most once.
        let copy_all = |to: usize, from: usize| unsafe {
            if let Some(p) = bc_p {
                let ptr = p as *mut [f32; 4];
                *ptr.add(to) = *ptr.add(from);
            }
            if let Some(p) = mt_p {
                let ptr = p as *mut [f32; 1];
                *ptr.add(to) = *ptr.add(from);
            }
            if let Some(p) = rg_p {
                let ptr = p as *mut [f32; 1];
                *ptr.add(to) = *ptr.add(from);
            }
            if let Some(p) = ao_p {
                let ptr = p as *mut [f32; 1];
                *ptr.add(to) = *ptr.add(from);
            }
            if let Some(p) = nr_p {
                let ptr = p as *mut [f32; 3];
                *ptr.add(to) = *ptr.add(from);
            }
            if let Some(p) = em_p {
                let ptr = p as *mut [f32; 3];
                *ptr.add(to) = *ptr.add(from);
            }
        };
        match *self {
            Self::Whole(sources) => parallel_for(sources.len().min(total), 1 << 15, |from, to| {
                for (i, &source) in sources[from..to].iter().enumerate() {
                    if source != u32::MAX {
                        copy_all(from + i, source as usize);
                    }
                }
            }),
            Self::Indexed { width, tile_cols, tile_has_gutter, by_tile } => {
                let w_pow2 = width.is_power_of_two();
                let w_mask = width.saturating_sub(1);
                let w_shift = width.trailing_zeros();
                let y_shift = w_shift + DIRTY_TILE_SHIFT;
                parallel_for(by_tile.len(), 16, |from, to| {
                    for tid in from..to {
                        if tile_has_gutter[tid] == 0 {
                            continue;
                        }
                        let ty = tid / tile_cols;
                        let tx = tid - ty * tile_cols;
                        for &(dst, src) in &by_tile[tid] {
                            let d = dst as usize;
                            let belongs = if w_pow2 {
                                (d >> y_shift) == ty && ((d & w_mask) >> DIRTY_TILE_SHIFT) == tx
                            } else {
                                ((d / width) >> DIRTY_TILE_SHIFT) == ty && ((d % width) >> DIRTY_TILE_SHIFT) == tx
                            };
                            if belongs && d < total && (src as usize) < total {
                                copy_all(d, src as usize);
                            }
                        }
                    }
                });
            }
            Self::Pairs(pairs) => {
                let run = |from: usize, to: usize| {
                    for &(dst, src) in &pairs[from..to] {
                        copy_all(dst as usize, src as usize);
                    }
                };
                if pairs.len() >= 8_192 { parallel_for(pairs.len(), 2048, run) } else { run(0, pairs.len()) }
            }
        }
    }
}

/// The channels of a composited texture set or of a Paint layer, for blending either.
pub(crate) trait PbrPlanes: Sync {
    type Plane: TexelPlane;
    /// Base colour, metallic, roughness, height, normal, AO and emissive.
    fn planes(&self) -> [PlaneRef<'_>; 7];
    fn custom(&self) -> &BTreeMap<String, Self::Plane>;
}

impl PbrPlanes for PbrTextureSet {
    type Plane = Tex2D;
    fn planes(&self) -> [PlaneRef<'_>; 7] {
        [&self.base_color, &self.metallic, &self.roughness, &self.height, &self.normal, &self.ao, &self.emissive].map(PlaneRef::Whole)
    }
    fn custom(&self) -> &BTreeMap<String, Tex2D> {
        &self.custom
    }
}

impl PbrPlanes for PaintChannels {
    type Plane = TiledTex;
    fn planes(&self) -> [PlaneRef<'_>; 7] {
        [
            PlaneRef::Color(&self.base_color),
            PlaneRef::Covered(&self.metallic),
            PlaneRef::Gray(&self.roughness),
            PlaneRef::Gray(&self.height),
            PlaneRef::Color(&self.normal),
            PlaneRef::Gray(&self.ao),
            PlaneRef::Color(&self.emissive),
        ]
    }
    fn custom(&self) -> &BTreeMap<String, TiledTex> {
        &self.custom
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

/// The triangles that may lie within `radius` of `center`, or all of them without a tree to ask.
fn triangles_near(
    geom: &GeometryStore,
    ray_bvh: Option<&crate::ray_bvh::RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    center: [f32; 3],
    radius: f32,
) -> Vec<u32> {
    let mut near: Vec<u32> = Vec::new();
    if ray_bvh.is_some_and(|bvh| bvh.query_sphere(center, radius, &mut near)) {
        return near;
    }
    let Some(tree) = pbvh.filter(|tree| tree.valid && !tree.leaves.is_empty()) else {
        return (0..geom.tri_count() as u32).collect();
    };
    let mut leaves = Vec::new();
    tree.query_sphere(center, radius, &mut leaves);
    near.clear();
    for leaf in leaves {
        near.extend_from_slice(tree.leaf_tris_slice(leaf as usize));
    }
    near
}

/// The direction that the face at `center` looks. It needs no vertex nearby, so it also holds in the middle of a large face.
fn face_normal_at(geom: &GeometryStore, triangles: &[u32], center: [f32; 3]) -> Option<[f32; 3]> {
    let mut nearest = f32::INFINITY;
    let mut normal = None;
    for &triangle in triangles.iter().filter(|&&triangle| (triangle as usize) < geom.tri_count()) {
        let [a, b, c] = std::array::from_fn(|k| {
            let v = geom.tri_indices[triangle as usize * 3 + k] as usize;
            [geom.px[v], geom.py[v], geom.pz[v]]
        });
        let away = crate::data_transfer::closest_point_on_triangle(center, a, b, c).0;
        let across = cross3([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        if away < nearest && dot3(across, across) > 0.0 {
            nearest = away;
            normal = Some(normalize3(across));
        }
    }
    normal
}

/// The plane in which a brush lays its tip where a stroke begins.
fn stroke_frame(
    geom: &GeometryStore,
    ray_bvh: Option<&crate::ray_bvh::RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    center: [f32; 3],
    radius: f32,
) -> StrokeAnchorFrame {
    let near = triangles_near(geom, ray_bvh, pbvh, center, radius);
    init_anchor_frame(center, face_normal_at(geom, &near, center).unwrap_or([0.0, 0.0, 1.0]))
}

fn estimate_local_surface_normal(
    geom: &GeometryStore,
    ray_bvh: Option<&crate::ray_bvh::RayBvh>,
    pbvh: Option<&crate::pbvh::Pbvh>,
    center: [f32; 3],
    radius: f32,
) -> [f32; 3] {
    let probe_r = radius.clamp(0.02, 0.35);
    let r2 = probe_r * probe_r;
    let near = triangles_near(geom, ray_bvh, pbvh, center, probe_r);
    let mut sum = [0.0f32; 3];
    for &t in &near {
        let t = t as usize;
        if t >= geom.tri_count() { continue; }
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
        face_normal_at(geom, &near, center).unwrap_or([0.0, 0.0, 1.0])
    }
}

/// What symmetry does to a brush for each of its copies: the sine and cosine of a turn, and then the sign of each axis.
fn symmetry_copies(symmetry: SymmetryFlags, radial_count: u32) -> Vec<(f32, f32, [f32; 3])> {
    let mut copies = Vec::with_capacity(16);
    let turns = radial_count.clamp(1, 16);
    for turn in 0..turns {
        let (sin, cos) = (turn as f32 * std::f32::consts::TAU / turns as f32).sin_cos();
        let mut signs = vec![[1.0f32; 3]];
        for (axis, flag) in [SymmetryFlags::X, SymmetryFlags::Y, SymmetryFlags::Z].into_iter().enumerate() {
            if symmetry.0 & flag.0 != 0 {
                for i in 0..signs.len() {
                    let mut mirrored = signs[i];
                    mirrored[axis] = -mirrored[axis];
                    signs.push(mirrored);
                }
            }
        }
        copies.extend(signs.into_iter().map(|sign| (sin, cos, sign)));
    }
    copies
}

/// The direction `n` as one of the [`symmetry_copies`] has it.
fn copied_direction((sin, cos, sign): (f32, f32, [f32; 3]), radial_axis: u32, n: [f32; 3]) -> [f32; 3] {
    let turned = match radial_axis {
        0 => [n[0], n[1] * cos - n[2] * sin, n[1] * sin + n[2] * cos],
        2 => [n[0] * cos - n[1] * sin, n[0] * sin + n[1] * cos, n[2]],
        _ => [n[0] * cos + n[2] * sin, n[1], -n[0] * sin + n[2] * cos],
    };
    normalize3([turned[0] * sign[0], turned[1] * sign[1], turned[2] * sign[2]])
}

/// The copies of a brush step that symmetry makes: the dab centers of each, and the direction its faces must look, if they must.
#[allow(clippy::too_many_arguments)]
fn brush_copies(
    mesh: &Mesh,
    points: &[[f32; 3]],
    r: f32,
    symmetry: SymmetryFlags,
    sym_origin: [f32; 3],
    radial_count: u32,
    radial_axis: u32,
    front_face: Option<[f32; 3]>,
) -> (Vec<Vec<[f32; 3]>>, Vec<Option<[f32; 3]>>) {
    let sym_xforms = symmetry_copies(symmetry, radial_count);
    let ext = mesh.geom.aabb.extent();
    let aabb_center = mesh.geom.aabb.center();
    let bvh_ref = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
    let pbvh_ref = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
    let mesh_diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-3);
    let src_mid = points[points.len() / 2];
    let src_surf_n = if sym_xforms.len() > 1 { estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, src_mid, r.max(mesh_diag * 0.025)) } else { [0.0; 3] };
    let src_surf_ok = (src_surf_n[0] * src_surf_n[0] + src_surf_n[1] * src_surf_n[1] + src_surf_n[2] * src_surf_n[2]) > 0.25;
    let proj_base_n = if src_surf_ok { Some(src_surf_n) } else { front_face };

    let mut sym_groups: Vec<Vec<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
    let mut group_normals: Vec<Option<[f32; 3]>> = Vec::with_capacity(sym_xforms.len());
    for (xi, &(sa, ca, sgn)) in sym_xforms.iter().enumerate() {
        let xform_dir = |n: [f32; 3]| copied_direction((sa, ca, sgn), radial_axis, n);
        let proj_dir = proj_base_n.map(xform_dir);
        let mut pts = Vec::with_capacity(points.len());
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
            pts.push(c);
        }
        sym_groups.push(pts);
        let gn = if xi == 0 {
            front_face.map(xform_dir)
        } else if front_face.is_some() {
            last_hit_norm.or(proj_dir)
        } else {
            None
        };
        group_normals.push(gn);
    }
    // Radial copies must face along the surface they land on.
    if radial_count > 1 && front_face.is_some() {
        for (points, normal) in sym_groups.iter().zip(&mut group_normals).skip(1).filter(|(_, normal)| normal.is_none()) {
            let local = estimate_local_surface_normal(&mesh.geom, bvh_ref, pbvh_ref, points[points.len() / 2], r);
            *normal = (dot3(local, local) > 0.25).then_some(local);
        }
    }
    (sym_groups, group_normals)
}

/// [`MaterialLayerStack::displace_mesh_from_height`] for a mesh with several sets of layers, each with the material slot that
/// it belongs to. Vertices on the border between two materials move by the average of both, so that no crack opens.
pub fn displace_mesh_from_heights(stacks: &[(Option<u32>, &MaterialLayerStack)], mesh: &mut Mesh, strength: f32, midlevel: f32) -> u32 {
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    if vc == 0 || tc == 0 || !strength.is_finite() || strength.abs() < 1e-6 {
        return 0;
    }
    let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let slots = if matches!(stacks, [(None, _)]) { Vec::new() } else { crate::dynamesh::paint::face_slots(&mesh.attrs) };
    let stack_of = |t: usize| {
        let slot = mesh.geom.tri_to_face.get(t).and_then(|&f| slots.get(f as usize)).copied().unwrap_or(0);
        crate::slot_part::set_for(stacks, slot).map(|set| stacks[set].1)
    };

    // Bilinear height sample strictly inside each UDIM tile!
    let sample_height = |stack: &MaterialLayerStack, uv: [f32; 2]| -> f32 {
        let cols = stack.udim_cols.max(1);
        let rows = stack.udim_rows.max(1);
        let tile_w = stack.tile_width() as f32;
        let tile_h = stack.tile_height() as f32;
        let w = stack.width as f32;
        let h = stack.height as f32;
        if cols == 1 && rows == 1 {
            return stack.composite.height.sample_wrap(uv[0], uv[1])[0];
        }
        let tu = (uv[0].floor() as i32).clamp(0, cols as i32 - 1) as f32;
        let tv = (uv[1].floor() as i32).clamp(0, rows as i32 - 1) as f32;
        let lu = (uv[0] - tu).clamp(0.0005, 0.9995);
        let lv = (uv[1] - tv).clamp(0.0005, 0.9995);
        let au = (tu + lu) * tile_w / w;
        let av = (tv + lv) * tile_h / h;
        stack.composite.height.sample_clamp(au, av)[0]
    };

    // Accumulate height per vertex first in O(1) array indexing, then merge by quantized 3D position
    // so split UV-seam vertices get identical displacement with 6x fewer hash probes.
    #[inline]
    fn quant_pos(x: f32, y: f32, z: f32) -> (i64, i64, i64) {
        (
            (x as f64 * 10_000.0).round() as i64,
            (y as f64 * 10_000.0).round() as i64,
            (z as f64 * 10_000.0).round() as i64,
        )
    }
    let mut vert_h = vec![0.0f64; vc];
    let mut vert_cnt = vec![0u32; vc];
    if tc >= 8192 && (corner_uvs.is_some() || vert_uvs.is_some()) {
        // Sample bilinear heights across all corners in parallel, then accumulate per vertex in deterministic order.
        let mut corner_h = vec![f32::NAN; tc * 3];
        let ch_p = corner_h.as_mut_ptr() as usize;
        let tri_idx = mesh.geom.tri_indices.as_slice();
        parallel_for(tc, 2048, |beg, end| unsafe {
            let dst = ch_p as *mut f32;
            for t in beg..end {
                let tb = t * 3;
                let stack = stack_of(t);
                for k in 0..3 {
                    let v = tri_idx[tb + k] as usize;
                    let uv = if let Some(cu) = corner_uvs {
                        cu[tb + k]
                    } else if let Some(vu) = vert_uvs {
                        if v >= vu.len() { continue; }
                        vu[v]
                    } else {
                        continue;
                    };
                    *dst.add(tb + k) = stack.map_or(midlevel, |stack| sample_height(stack, uv));
                }
            }
        });
        for t in 0..tc {
            let tb = t * 3;
            for k in 0..3 {
                let h = corner_h[tb + k];
                if !h.is_nan() {
                    let v = mesh.geom.tri_indices[tb + k] as usize;
                    vert_h[v] += h as f64;
                    vert_cnt[v] += 1;
                }
            }
        }
    } else {
        for t in 0..tc {
            let tb = t * 3;
            let stack = stack_of(t);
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
                vert_h[v] += stack.map_or(midlevel, |stack| sample_height(stack, uv)) as f64;
                vert_cnt[v] += 1;
            }
        }
    }
    let mut pos_map: crate::det_hash::DetHashMap<(i64, i64, i64), u32> = crate::det_hash::det_map_with_capacity(vc);
    let mut pos_acc: Vec<(f64, u32, [f64; 3])> = Vec::with_capacity(vc);
    let mut vert_slot = vec![u32::MAX; vc];
    for v in 0..vc {
        let cnt = vert_cnt[v];
        if cnt == 0 { continue; }
        let key = quant_pos(mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
        let slot = *pos_map.entry(key).or_insert_with(|| {
            let idx = pos_acc.len() as u32;
            pos_acc.push((0.0, 0, [0.0; 3]));
            idx
        });
        vert_slot[v] = slot;
        let entry = &mut pos_acc[slot as usize];
        entry.0 += vert_h[v];
        entry.1 += cnt;
        let cf = cnt as f64;
        entry.2[0] += mesh.geom.nx[v] as f64 * cf;
        entry.2[1] += mesh.geom.ny[v] as f64 * cf;
        entry.2[2] += mesh.geom.nz[v] as f64 * cf;
    }
    // Preserve exact behavior for any zero-triangle vertex sharing a quantized position with a live vertex.
    for v in 0..vc {
        if vert_slot[v] == u32::MAX {
            let key = quant_pos(mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
            if let Some(&slot) = pos_map.get(&key) {
                vert_slot[v] = slot;
            }
        }
    }
    let slot_deltas: Vec<Option<[f32; 3]>> = pos_acc
        .iter()
        .map(|&(h_sum, cnt, n_sum)| {
            if cnt == 0 { return None; }
            let avg_h = (h_sum / cnt as f64) as f32;
            let disp = (avg_h - midlevel) * strength;
            let nlen = (n_sum[0] * n_sum[0] + n_sum[1] * n_sum[1] + n_sum[2] * n_sum[2]).sqrt();
            if nlen > 1e-8 && disp.abs() > 1e-7 {
                let nx = (n_sum[0] / nlen) as f32;
                let ny = (n_sum[1] / nlen) as f32;
                let nz = (n_sum[2] / nlen) as f32;
                Some([nx * disp, ny * disp, nz * disp])
            } else {
                None
            }
        })
        .collect();
    let moved_atomic = std::sync::atomic::AtomicU32::new(0);
    let px_p = mesh.geom.px.as_mut_ptr() as usize;
    let py_p = mesh.geom.py.as_mut_ptr() as usize;
    let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
    let apply = |beg: usize, end: usize| unsafe {
        let px = px_p as *mut f32;
        let py = py_p as *mut f32;
        let pz = pz_p as *mut f32;
        let mut local = 0u32;
        for v in beg..end {
            let slot = vert_slot[v];
            if slot != u32::MAX && let Some(d) = slot_deltas[slot as usize] {
                *px.add(v) += d[0];
                *py.add(v) += d[1];
                *pz.add(v) += d[2];
                local += 1;
            }
        }
        if local > 0 {
            moved_atomic.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
        }
    };
    if vc >= 8192 {
        parallel_for(vc, 4096, apply);
    } else {
        apply(0, vc);
    }
    let moved = moved_atomic.load(std::sync::atomic::Ordering::Relaxed);
    if moved > 0 {
        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
        mesh.dirty.mark_all_dirty(vc as u32);
        mesh.ray_bvh.invalidate();
        mesh.pbvh.invalidate();
    }
    moved
}

fn first_points(copies: &[Vec<[f32; 3]>]) -> Vec<[f32; 3]> {
    copies.iter().map(|points| points[0]).collect()
}

/// The frame in which each copy of a brush starts its stroke at `starts`. The copies mirror and turn the frame of the first
/// one, and with it the tip, and lay it on the surface where they start.
fn stroke_frames(mesh: &Mesh, starts: &[[f32; 3]], radius: f32, symmetry: SymmetryFlags, radial_count: u32, radial_axis: u32) -> Vec<StrokeAnchorFrame> {
    let bvh = mesh.ray_bvh.is_valid().then_some(&mesh.ray_bvh);
    let pbvh = (mesh.pbvh.valid && !mesh.pbvh.leaves.is_empty()).then_some(&mesh.pbvh);
    let mut frames: Vec<StrokeAnchorFrame> = Vec::with_capacity(starts.len());
    for (&start, copy) in starts.iter().zip(symmetry_copies(symmetry, radial_count)) {
        let mut frame = stroke_frame(&mesh.geom, bvh, pbvh, start, radius);
        if let Some(first) = frames.first() {
            let normal = cross3(frame.tangent, frame.bitangent);
            let up = copied_direction(copy, radial_axis, first.bitangent);
            let side = copied_direction(copy, radial_axis, first.tangent);
            let lean = dot3(up, normal);
            let laid = std::array::from_fn(|k| up[k] - normal[k] * lean);
            if dot3(laid, laid) > 1e-6 {
                frame.bitangent = normalize3(laid);
                let across = cross3(frame.bitangent, normal);
                frame.tangent = if dot3(across, side) < 0.0 { across.map(|k| -k) } else { across };
            }
        }
        frames.push(frame);
    }
    frames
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
    width_f: f32,
    height_f: f32,
    pub has_emissive: bool,
    pub has_height_variation: bool,
    is_pow2: bool,
    shift_w: u32,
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
        let mut surface: Vec<[f32; 6]> = Vec::with_capacity(count);
        let exact_sizes = bc.len() == count && mt.len() == count && rg.len() == count && ht.len() == count;
        if count >= 16_384 {
            // SAFETY: `[f32; 6]` is Copy and `parallel_for` writes every index `0..count`.
            unsafe { surface.set_len(count) };
            let dst_p = surface.as_mut_ptr() as usize;
            let wu = width as usize;
            let inv_w = 1.0 / width as f32;
            let inv_h = 1.0 / height as f32;
            let set_ref = &set;
            parallel_for(count, 4096, |s, e| unsafe {
                let dst = dst_p as *mut [f32; 6];
                if exact_sizes {
                    for i in s..e {
                        let b = bc[i];
                        *dst.add(i) = [b[0], b[1], b[2], mt[i][0], rg[i][0], ht[i][0]];
                    }
                } else {
                    for i in s..e {
                        let u = ((i % wu) as f32 + 0.5) * inv_w;
                        let v = ((i / wu) as f32 + 0.5) * inv_h;
                        let b = bc.get(i).copied().unwrap_or([0.5, 0.5, 0.5, 1.0]);
                        let m = if mt.len() == count { mt[i][0] } else { set_ref.metallic.sample_wrap(u, v)[0] };
                        let r = if rg.len() == count { rg[i][0] } else { set_ref.roughness.sample_wrap(u, v)[0] };
                        let h = if ht.len() == count { ht[i][0] } else { set_ref.height.sample_wrap(u, v)[0] };
                        *dst.add(i) = [b[0], b[1], b[2], m, r, h];
                    }
                }
            });
        } else if exact_sizes {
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
            let mut em: Vec<[f32; 3]> = Vec::with_capacity(count);
            if count >= 16_384 {
                // SAFETY: `[f32; 3]` is Copy and `parallel_for` writes every index `0..count`.
                unsafe { em.set_len(count) };
                let dst_p = em.as_mut_ptr() as usize;
                let wu = width as usize;
                let inv_w = 1.0 / width as f32;
                let inv_h = 1.0 / height as f32;
                let em_exact = em_data.len() == count;
                let set_ref = &set;
                parallel_for(count, 4096, |s, e| unsafe {
                    let dst = dst_p as *mut [f32; 3];
                    if em_exact {
                        for i in s..e {
                            let ev = em_data[i];
                            *dst.add(i) = [ev[0], ev[1], ev[2]];
                        }
                    } else {
                        for i in s..e {
                            let u = ((i % wu) as f32 + 0.5) * inv_w;
                            let v = ((i / wu) as f32 + 0.5) * inv_h;
                            let ev = set_ref.emissive.sample_wrap(u, v);
                            *dst.add(i) = [ev[0], ev[1], ev[2]];
                        }
                    }
                });
            } else if em_data.len() == count {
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
            width_f: width as f32,
            height_f: height as f32,
            has_emissive,
            has_height_variation,
            is_pow2,
            shift_w: width.trailing_zeros(),
            mask_w: (width as usize).saturating_sub(1),
            mask_h: (height as usize).saturating_sub(1),
            surface,
            emissive,
            source: std::sync::Arc::new(set),
        }
    }

    #[inline(always)]
    pub fn sample_bilinear(&self, u: f32, v: f32, want_emissive: bool) -> ([f32; 6], [f32; 3]) {
        match (self.is_pow2, want_emissive && self.has_emissive) {
            (true, true) => self.sample_bilinear_ex::<true, true>(u, v),
            (true, false) => self.sample_bilinear_ex::<true, false>(u, v),
            (false, true) => self.sample_bilinear_ex::<false, true>(u, v),
            (false, false) => self.sample_bilinear_ex::<false, false>(u, v),
        }
    }

    #[inline(always)]
    pub(crate) fn sample_bilinear_ex<const POW2: bool, const WANT_EMISSIVE: bool>(
        &self,
        u: f32,
        v: f32,
    ) -> ([f32; 6], [f32; 3]) {
        let (x0, x1, y0, y1, tx, ty) = if POW2 {
            let fu = if u.is_finite() { u * self.width_f - 0.5 } else { 0.0 };
            let fv = if v.is_finite() { v * self.height_f - 0.5 } else { 0.0 };
            let fl_u = fu.floor();
            let fl_v = fv.floor();
            let x0 = (fl_u as i32 as usize) & self.mask_w;
            let y0 = (fl_v as i32 as usize) & self.mask_h;
            (x0, (x0 + 1) & self.mask_w, y0, (y0 + 1) & self.mask_h, fu - fl_u, fv - fl_v)
        } else {
            let w = self.width as i32;
            let h = self.height as i32;
            let wu = self.width as usize;
            let hu = self.height as usize;
            let uf = u - u.floor();
            let vf = v - v.floor();
            let fu = (if uf.is_finite() { uf } else { 0.0 }) * self.width_f - 0.5;
            let fv = (if vf.is_finite() { vf } else { 0.0 }) * self.height_f - 0.5;
            let fl_u = fu.floor();
            let fl_v = fv.floor();
            let ix0 = fl_u as i32;
            let iy0 = fl_v as i32;
            let x0 = if ix0 < 0 { w - 1 } else if ix0 >= w { 0 } else { ix0 } as usize;
            let x1 = if x0 + 1 == wu { 0 } else { x0 + 1 };
            let y0 = if iy0 < 0 { h - 1 } else if iy0 >= h { 0 } else { iy0 } as usize;
            let y1 = if y0 + 1 == hu { 0 } else { y0 + 1 };
            (x0, x1, y0, y1, fu - fl_u, fv - fl_v)
        };
        let om_tx = 1.0 - tx;
        let om_ty = 1.0 - ty;
        let w00 = om_tx * om_ty;
        let w10 = tx * om_ty;
        let w01 = om_tx * ty;
        let w11 = tx * ty;
        let (r0, r1) = if POW2 {
            (y0 << self.shift_w, y1 << self.shift_w)
        } else {
            let wu = self.width as usize;
            (y0 * wu, y1 * wu)
        };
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
        let em = if WANT_EMISSIVE {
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

    #[inline(always)]
    fn sample_stroke_anchor_ex<const POW2: bool, const WANT_EMISSIVE: bool>(
        &self,
        pos: [f32; 3],
        anchor: StrokeAnchorFrame,
        scale: f32,
    ) -> ([f32; 6], [f32; 3]) {
        let rel = [pos[0] - anchor.origin[0], pos[1] - anchor.origin[1], pos[2] - anchor.origin[2]];
        let u = dot3(rel, anchor.tangent) * scale;
        let v = dot3(rel, anchor.bitangent) * scale;
        self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(u, v)
    }

    #[cfg(test)]
    #[inline]
    fn sample_stroke_anchor(
        &self,
        pos: [f32; 3],
        anchor: StrokeAnchorFrame,
        scale: f32,
        want_emissive: bool,
    ) -> ([f32; 6], [f32; 3]) {
        match (self.is_pow2, want_emissive && self.has_emissive) {
            (true, true) => self.sample_stroke_anchor_ex::<true, true>(pos, anchor, scale),
            (true, false) => self.sample_stroke_anchor_ex::<true, false>(pos, anchor, scale),
            (false, true) => self.sample_stroke_anchor_ex::<false, true>(pos, anchor, scale),
            (false, false) => self.sample_stroke_anchor_ex::<false, false>(pos, anchor, scale),
        }
    }

    #[inline(always)]
    pub(crate) fn sample_triplanar_ex<const POW2: bool, const WANT_EMISSIVE: bool>(
        &self,
        pos: [f32; 3],
        nrm: [f32; 3],
        scale: f32,
    ) -> ([f32; 6], [f32; 3]) {
        // Quartic triplanar weights are scale-invariant (1/|n|^4 cancels on normalization -> zero sqrt!).
        let nx2 = nrm[0] * nrm[0];
        let ny2 = nrm[1] * nrm[1];
        let nz2 = nrm[2] * nrm[2];
        let mut wx = nx2 * nx2;
        let mut wy = ny2 * ny2;
        let mut wz = nz2 * nz2;
        let sum0 = wx + wy + wz;
        if sum0 <= 1e-24 {
            return ([0.0; 6], [0.0; 3]);
        }
        let cut = sum0 * 0.01;
        if wx < cut { wx = 0.0; }
        if wy < cut { wy = 0.0; }
        if wz < cut { wz = 0.0; }
        let px = pos[0] * scale;
        let py = pos[1] * scale;
        let pz = pos[2] * scale;
        if wy == 0.0 && wz == 0.0 {
            return self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(pz, py);
        }
        if wx == 0.0 && wz == 0.0 {
            return self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(px, pz);
        }
        if wx == 0.0 && wy == 0.0 {
            return self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(px, py);
        }
        let sum = wx + wy + wz;
        let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
        wx *= inv;
        wy *= inv;
        wz *= inv;

        let mut s = [0.0f32; 6];
        let mut em = [0.0f32; 3];
        if wx > 0.0 {
            let (sx, ex) = self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(pz, py);
            for k in 0..6 { s[k] += sx[k] * wx; }
            if WANT_EMISSIVE {
                for k in 0..3 { em[k] += ex[k] * wx; }
            }
        }
        if wy > 0.0 {
            let (sy, ey) = self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(px, pz);
            for k in 0..6 { s[k] += sy[k] * wy; }
            if WANT_EMISSIVE {
                for k in 0..3 { em[k] += ey[k] * wy; }
            }
        }
        if wz > 0.0 {
            let (sz, ez) = self.sample_bilinear_ex::<POW2, WANT_EMISSIVE>(px, py);
            for k in 0..6 { s[k] += sz[k] * wz; }
            if WANT_EMISSIVE {
                for k in 0..3 { em[k] += ez[k] * wz; }
            }
        }
        (s, em)
    }

    #[inline]
    pub fn sample_triplanar(
        &self,
        pos: [f32; 3],
        nrm: [f32; 3],
        scale: f32,
        want_emissive: bool,
    ) -> ([f32; 6], [f32; 3]) {
        match (self.is_pow2, want_emissive && self.has_emissive) {
            (true, true) => self.sample_triplanar_ex::<true, true>(pos, nrm, scale),
            (true, false) => self.sample_triplanar_ex::<true, false>(pos, nrm, scale),
            (false, true) => self.sample_triplanar_ex::<false, true>(pos, nrm, scale),
            (false, false) => self.sample_triplanar_ex::<false, false>(pos, nrm, scale),
        }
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
    let u = dot3(rel, anchor.tangent) * scale;
    let v = dot3(rel, anchor.bitangent) * scale;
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
    let nx2 = nrm[0] * nrm[0];
    let ny2 = nrm[1] * nrm[1];
    let nz2 = nrm[2] * nrm[2];
    let wx = nx2 * nx2;
    let wy = ny2 * ny2;
    let wz = nz2 * nz2;
    let sum = wx + wy + wz;
    let inv = if sum > 1e-24 { 1.0 / sum } else { 1.0 };
    let (wx, wy, wz) = (wx * inv, wy * inv, wz * inv);
    let ux = pos[2] * scale;
    let vx = pos[1] * scale;
    let uy = pos[0] * scale;
    let vy = pos[2] * scale;
    let uz = pos[0] * scale;
    let vz = pos[1] * scale;
    let mix4 = |tex: &Tex2D| -> [f32; 4] {
        let mut out = [0.0f32; 4];
        if wx > 0.0 {
            let cx = tex.sample_wrap(ux, vx);
            for k in 0..4 { out[k] += cx[k] * wx; }
        }
        if wy > 0.0 {
            let cy = tex.sample_wrap(uy, vy);
            for k in 0..4 { out[k] += cy[k] * wy; }
        }
        if wz > 0.0 {
            let cz = tex.sample_wrap(uz, vz);
            for k in 0..4 { out[k] += cz[k] * wz; }
        }
        out
    };
    let bc = mix4(&m.base_color);
    let mt = mix4(&m.metallic)[0];
    let rg = mix4(&m.roughness)[0];
    let ht = mix4(&m.height)[0];
    let em = mix4(&m.emissive);
    (bc, mt, rg, ht, [em[0], em[1], em[2]])
}

pub(crate) fn find_layer_mut(list: &mut [MaterialLayer], id: u32) -> Option<&mut MaterialLayer> {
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

/// The list that holds a layer, and where in it.
fn list_of(list: &mut Vec<MaterialLayer>, id: u32) -> Option<(&mut Vec<MaterialLayer>, usize)> {
    if let Some(at) = list.iter().position(|layer| layer.id == id) {
        return Some((list, at));
    }
    list.iter_mut().find_map(|layer| match &mut layer.kind {
        MaterialLayerKind::Group { children, .. } => list_of(children, id),
        _ => None,
    })
}

/// Gives a layer and all within it ids of their own, and notes the old and the new ones.
fn renew_ids(layer: &mut MaterialLayer, next_id: &mut u32, ids: &mut Vec<(u32, u32)>) {
    ids.push((layer.id, *next_id));
    layer.id = *next_id;
    *next_id += 1;
    if let MaterialLayerKind::Group { children, .. } = &mut layer.kind {
        children.iter_mut().for_each(|child| renew_ids(child, next_id, ids));
    }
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
    let fu = u - u.floor();
    let fv = v - v.floor();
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
        stack.brush_alpha = Some(std::sync::Arc::new(crate::sculpt_b5_ext::BrushTextureStamp::new(16, 16, vec![1.0f32; 256])));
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
    fn flat_face_toward_the_camera_takes_paint_evenly() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.uv_smart_project(0.95, 0.02);
        mesh.ensure_ray_bvh();
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [1.0, 0.0, 0.0, 1.0],
            radius: 0.3,
            strength: 1.0,
            ..Default::default()
        };
        // Corner normals on the far side point away from this camera, though the whole top is in view.
        let eye = Some(normalize3([0.6, 0.5, 0.6]));
        let paint = |tool: usize, front: Option<[f32; 3]>, at: [f32; 3]| -> Vec<f32> {
            let mut stack = MaterialLayerStack::new(512, 512);
            stack.add_fill_layer("Base", [0.0, 0.0, 0.0, 1.0], 0.0, 0.5, 0.5);
            stack.brush_front_face = front;
            match tool {
                0 => {
                    let layer = stack.add_paint_layer("Paint");
                    stack.paint_3d_material_ribbon(&mesh, layer, &[at], brush, None, 1.0, [0.0; 3], 1, 1, false);
                }
                1 => {
                    let layer = stack.add_paint_layer("Paint");
                    stack.paint_3d_dab(&mesh, layer, at, MultiChannelBrush { front_face_normal: front, ..brush });
                }
                _ => {
                    let layer = stack.add_fill_layer("Masked", [1.0, 0.0, 0.0, 1.0], 0.0, 0.5, 0.5);
                    stack.paint_mask_3d_ribbon(&mesh, layer, &[at], 0.0, 0.3, 1.0, FalloffCurve::Smooth, SymmetryFlags::NONE);
                }
            }
            stack.evaluate_full();
            let red = stack.composite.base_color.data.iter().map(|c| c[0]);
            if tool < 2 { red.collect() } else { red.map(|r| 1.0 - r).collect() }
        };
        for tool in 0..3 {
            for (x, z) in [(-0.5, 0.0), (0.5, 0.0), (-0.5, -0.5), (0.0, -0.5)] {
                let at = [x, 1.0, z];
                let all = paint(tool, None, at);
                assert!(all.iter().sum::<f32>() > 100.0, "tool {tool} paints at {at:?}");
                let off = all.iter().zip(paint(tool, eye, at)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(off < 1e-3, "tool {tool} at {at:?} is {off} short of the paint without the front faces filter");
            }
            let under = paint(tool, eye, [-0.5, -1.0, -0.5]).into_iter().fold(0.0f32, f32::max);
            assert!(under < 1e-3, "tool {tool} painted the underside by {under}");
        }
    }

    #[test]
    fn glowing_polygon_fill_keeps_the_glow_of_lower_layers() {
        let mut mesh = make_uv_sphere(1.0, 20, 16);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(128, 128);
        let lower = stack.add_paint_layer("Lower");
        let upper = stack.add_paint_layer("Upper");
        let glow = |emissive| MultiChannelBrush {
            channels: PbrChannelMask::EMISSIVE,
            emissive,
            ..Default::default()
        };
        assert!(stack.polygon_fill_3d(&mesh, lower, 0, PolygonFillMode::ConnectedMesh, false, glow([0.0, 1.0, 0.0]), 1.0) > 0);
        stack.evaluate_full();
        let lit = |stack: &MaterialLayerStack| stack.composite.emissive.data.iter().filter(|e| e[0] + e[1] > 0.5).count();
        let before = lit(&stack);
        assert!(stack.polygon_fill_3d(&mesh, upper, 0, PolygonFillMode::Face, false, glow([1.0, 0.0, 0.0]), 1.0) > 0);
        stack.evaluate_full();
        assert_eq!(lit(&stack), before, "one glowing face must not darken the rest");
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
            assert_eq!(channels.normal.data.len(), 0, "untouched normal must stay unallocated");
            assert_eq!(channels.ao.data.len(), 0, "untouched ao must stay unallocated");
            assert_eq!(channels.emissive.data.len(), 0, "untouched emissive must stay unallocated");
            (std::sync::Arc::clone(channels), std::sync::Arc::clone(paint_alpha))
        };
        let orig_mask_ptr = std::sync::Arc::clone(
            stack.get_layer_mut(pid).unwrap().mask.bitmap.as_ref().unwrap(),
        );
        // Last undo patch must also omit prev_em when emissive was never allocated.
        assert!(stack.undo_stack.last().unwrap().change.tiles().iter().all(|t| t.plane != LayerPlane::Emissive));

        // 2. Archive round-trip preserves lazy empty channels at 0 bytes.
        let archived = stack.to_archive();
        let restored = MaterialLayerStack::from_archive(&archived).unwrap();
        assert_eq!(restored.to_archive(), archived);
        if let MaterialLayerKind::Paint { channels, .. } = &restored.layers[1].kind {
            assert_eq!(channels.normal.data.len(), 0);
            assert_eq!(channels.ao.data.len(), 0);
            assert_eq!(channels.emissive.data.len(), 0);
        } else {
            panic!("expected Paint layer after restore");
        }

        // 3. Ten structural undo snapshots share Arcs in O(1) with 0 duplicated pixel buffers and stripped caches.
        for _ in 0..10 {
            stack.push_structural_undo_snapshot();
        }
        for patch in stack.undo_stack.iter().rev().take(10) {
            let UndoChange::Structure { layers: snap_layers, .. } = &patch.change else { panic!("structural snapshot") };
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
            assert_eq!(channels.normal.data.len(), 0, "normal stays lazy even after emissive paint");
            assert_eq!(channels.ao.data.len(), 0, "ao stays lazy even after emissive paint");
            assert_eq!(channels.emissive.data.len(), 128 * 128, "emissive materialized on demand");
            assert!(!std::sync::Arc::ptr_eq(channels, &orig_ch_ptr), "CoW detached live layer from undo snapshot");
        }
        assert_eq!(orig_ch_ptr.emissive.data.len(), 0, "undo snapshot stayed immutable");

        // Archive round-trip preserves painted emissive while keeping normal/ao lazy.
        let em_bytes = stack.to_archive();
        let em_restored = MaterialLayerStack::from_archive(&em_bytes).unwrap();
        if let MaterialLayerKind::Paint { channels, .. } = &em_restored.layers[1].kind {
            assert_eq!(channels.normal.data.len(), 0);
            assert_eq!(channels.ao.data.len(), 0);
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
            for c in 0..3 {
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
            Some(&high),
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
            Some(&high),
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
    fn added_and_subtracted_heights_count_from_the_level_surface() {
        for (mode, raised, level) in [(LayerBlendMode::Add, 0.85, 0.6), (LayerBlendMode::Subtract, 0.35, 0.6)] {
            for grouped in [false, true] {
                let mut stack = MaterialLayerStack::new(64, 64);
                let color = [0.4, 0.5, 0.6, 1.0];
                stack.add_fill_layer("Ground", color, 0.0, 0.5, 0.6);
                let upper = stack.add_fill_layer("Upper", color, 0.0, 0.5, 0.75);
                let mut blended = upper;
                if grouped {
                    blended = stack.add_group_layer("Group", Vec::new(), false);
                    assert!(stack.move_layer_into_group(upper, blended));
                }
                stack.get_layer_mut(blended).unwrap().channel_overrides.height = Some((mode, 1.0));
                stack.evaluate_full();
                assert!((stack.composite.height.data[0][0] - raised).abs() < 1e-6, "{mode:?} grouped={grouped}: {:?}", stack.composite.height.data[0]);
                assert!(stack.set_fill_values(upper, color, 0.0, 0.5, 0.5, [0.0; 3]));
                stack.evaluate_full();
                assert!((stack.composite.height.data[0][0] - level).abs() < 1e-6, "{mode:?} grouped={grouped}: a level layer changes nothing");
            }
        }
    }

    #[test]
    fn a_group_adds_up_its_own_heights_and_covers_what_its_layers_cover() {
        let add = |layer: &mut MaterialLayer| layer.channel_overrides.height = Some((LayerBlendMode::Add, 1.0));
        // A group at a quarter, over ground at 0.6, with a layer at 0.9 that is added within the group.
        for (group_adds, half_covered, expected) in [
            (true, false, 0.6 + 0.25 * 0.4),
            (true, true, 0.6 + 0.25 * 0.5 * 0.4),
            (false, false, 0.6 + 0.25 * (0.9 - 0.6)),
            (false, true, 0.6 + 0.25 * 0.5 * (0.9 - 0.6)),
        ] {
            let mut stack = MaterialLayerStack::new(64, 64);
            let color = [0.4, 0.5, 0.6, 1.0];
            stack.add_fill_layer("Ground", color, 0.0, 0.5, 0.6);
            let upper = stack.add_fill_layer("Upper", color, 0.0, 0.5, 0.9);
            add(stack.get_layer_mut(upper).unwrap());
            if half_covered {
                stack.get_layer_mut(upper).unwrap().channel_overrides.height = Some((LayerBlendMode::Add, 0.5));
            }
            let group = stack.add_group_layer("Group", Vec::new(), false);
            assert!(stack.move_layer_into_group(upper, group));
            let layer = stack.get_layer_mut(group).unwrap();
            layer.opacity = 0.25;
            if group_adds {
                layer.channel_overrides.height = Some((LayerBlendMode::Add, 0.25));
            }
            stack.evaluate_full();
            let height = stack.composite.height.data[0][0];
            assert!((height - expected).abs() < 1e-5, "group adds {group_adds}, half covered {half_covered}: {height} instead of {expected}");
        }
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
        let base_tiles = patch.change.tiles().iter().filter(|t| t.plane == LayerPlane::BaseColor).count();
        assert!((1..=8).contains(&base_tiles), "undo must hold only the touched tiles (got {base_tiles})");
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
        let rec_maps = stack.stroke_records().last().and_then(|s| s.maps.clone()).expect("recorded maps");
        assert!(
            std::sync::Arc::ptr_eq(&rec_maps, &stamp_arc.source),
            "RecordedPaintStroke must share Arc<PbrTextureSet> with BrushMaterialStamp (zero 7.34 MB clone)"
        );
    }
}

#[cfg(test)]
mod incremental_paint_tests {
    use super::*;

    fn check_full(stack: &MaterialLayerStack) {
        let mut reference = stack.clone();
        reference.evaluate_full();
        fn close<const N: usize>(name: &str, a: &[[f32; N]], b: &[[f32; N]]) {
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((0..N).all(|c| (x[c] - y[c]).abs() < 1e-5), "{name} texel {i}: {x:?} vs {y:?}");
            }
        }
        let (a, b) = (&stack.composite, &reference.composite);
        close("base color", &a.base_color.data, &b.base_color.data);
        close("metallic", &a.metallic.data, &b.metallic.data);
        close("roughness", &a.roughness.data, &b.roughness.data);
        close("height", &a.height.data, &b.height.data);
        close("normal", &a.normal.data, &b.normal.data);
        close("ao", &a.ao.data, &b.ao.data);
        close("emissive", &a.emissive.data, &b.emissive.data);
        for (name, plane) in &a.custom {
            close(name, &plane.data, &b.custom[name].data);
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
    fn nested_dabs_keep_the_layers_below_their_group() {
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
            group.mask.bitmap = Some(std::sync::Arc::new(TiledTex::new(257, 147, [0.65])));
            s.evaluate_dirty();
            dab(&mut s, paint, 0.85);
            check_full(&s);
            dab(&mut s, paint, 0.86);
            assert_eq!(s.below_cache.is_some(), !custom);
            assert_eq!(s.last_eval_layer_pass_count(), if custom { 3 } else { 1 });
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
        s.add_paint_layer("Between");
        let id = s.add_paint_layer("Paint");
        // The first upload takes every tile, and tiles are counted since the last upload.
        let (mut base, mut aorm) = (vec![0; 192 * 192], vec![0; 192 * 192]);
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
    fn switching_layers_forgets_what_was_kept_below_the_other() {
        let mut s = MaterialLayerStack::new(146, 80);
        s.add_fill_layer("Base", [0.3, 0.5, 0.7, 1.0], 0.1, 0.4, 0.5);
        let a = s.add_paint_layer("A");
        let b = s.add_paint_layer("B");
        s.evaluate_dirty();
        for (id, u) in [(b, 0.66), (a, 0.66), (b, 0.67)] {
            dab(&mut s, id, u);
            check_full(&s);
        }
    }
}
#[cfg(test)]
#[path = "layer_bug_tests.rs"]
mod layer_bug_tests;

#[cfg(test)]
#[path = "paint_gaps_tests.rs"]
mod paint_gaps_tests;
