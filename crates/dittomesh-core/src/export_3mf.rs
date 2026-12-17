//! Bambu Studio / OrcaSlicer & Standard 3MF Multi-Color Painted Exporter (`export_3mf.rs`).
//!
//! Zero third-party dependencies. Exports a painted `Mesh` (with an optional live `MaterialLayerStack`
//! or per-corner / per-vertex `COLOR0`) as a valid `.3mf` ZIP package that Bambu Studio, OrcaSlicer,
//! PrusaSlicer, and standard 3MF viewers accept directly with filament colors ready to slice:
//!
//! - Exact Bambu Studio `paint_color` MMU segmentation nibble codes (`"4"`, `"8"`, `"0C"`, `"1C"`, ..., `"DC"`)
//!   matching `TriangleSelector::serialize` and `ThreeMfColorDecoder`.
//! - Standard 3MF Materials Extension `<m:colorgroup>` (`pid`/`p1`) on every triangle.
//! - 3MF Production Extension (`3D/3dmodel.model` -> `3D/Objects/object_1.model`) with
//!   `BambuStudio:3mfVersion`, `Metadata/project_settings.config` (`filament_colour`, `filament_type`,
//!   `filament_settings_id`), and `Metadata/model_settings.config` (`object` / `part` / `extruder` / `plate`).
//! - Adaptive watertight red-green edge-midpoint subdivision along painted UV color boundaries so
//!   hand-painted brush strokes stay razor-sharp even on low-poly meshes without T-junctions.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::material_layers::MaterialLayerStack;
use crate::scene::Mesh;

const MAX_AMS_SLOTS: u32 = 16;
const DEFAULT_FILAMENT_RGB: [u8; 3] = [200, 200, 204];
const NEAR_DUP_DIST_SQ: f64 = 64.0;
const BAMBU_APP_NAME: &str = "BambuStudio-02.00.02.01";
const BAMBU_VERSION: &str = "02.00.02.01";
const BAMBU_PLATE_CENTER_MM: f32 = 128.0;

/// Configuration for Bambu Studio / multi-color 3MF export.
#[derive(Debug, Clone)]
pub struct ThreeMfExportOptions {
    /// Maximum number of filament color slots (clamped to `1..=16`, matching Bambu AMS).
    pub max_colors: u32,
    /// Scale multiplier converting scene coordinates to millimeters (1000.0 for meters -> mm).
    pub scale_to_mm: f32,
    /// Adaptive watertight boundary refinement passes (`0..=3`) along painted UV color transitions.
    pub max_subdiv: u32,
    /// Display name written into 3MF metadata and Bambu Studio's object list.
    pub model_name: String,
}

impl Default for ThreeMfExportOptions {
    fn default() -> Self {
        Self {
            max_colors: 8,
            scale_to_mm: 1000.0,
            max_subdiv: 2,
            model_name: "Model".to_string(),
        }
    }
}

/// Summary of the exported 3MF mesh and quantized filament palette.
#[derive(Debug, Clone)]
pub struct ThreeMfExportResult {
    pub bytes: Vec<u8>,
    pub filament_colors: Vec<[u8; 3]>,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

/// Encodes a 1-based Bambu Studio / PrusaSlicer `TriangleSelector` unsplit leaf `paint_color` hex code.
/// Returns `None` when the triangle uses the object's default extruder (omitted in XML).
pub fn encode_bambu_paint_color(extruder_1based: u32, default_extruder: u32) -> Option<String> {
    if extruder_1based == 0 || extruder_1based == default_extruder {
        return None;
    }
    match extruder_1based {
        1 => Some("4".to_string()),
        2 => Some("8".to_string()),
        3..=18 => Some(format!("{:X}C", extruder_1based - 3)),
        _ => None,
    }
}

/// Exports `mesh` (with optional live `MaterialLayerStack`) as a Bambu Studio-compatible `.3mf` ZIP archive.
pub fn export_painted_3mf(
    mesh: &Mesh,
    stack: Option<&MaterialLayerStack>,
    options: &ThreeMfExportOptions,
) -> Vec<u8> {
    export_painted_3mf_detailed(mesh, stack, options).bytes
}

/// Exports `mesh` as a Bambu Studio-compatible `.3mf` archive and returns palette & geometry metadata.
pub fn export_painted_3mf_detailed(
    mesh: &Mesh,
    stack: Option<&MaterialLayerStack>,
    options: &ThreeMfExportOptions,
) -> ThreeMfExportResult {
    let max_colors = options.max_colors.clamp(1, MAX_AMS_SLOTS) as usize;
    let scale_to_mm = if options.scale_to_mm.is_finite() && options.scale_to_mm > 1e-6 {
        options.scale_to_mm
    } else {
        1000.0
    };
    let max_subdiv = options.max_subdiv.min(3);
    let model_name = if options.model_name.trim().is_empty() {
        if mesh.name.trim().is_empty() { "Model" } else { mesh.name.trim() }
    } else {
        options.model_name.trim()
    };

    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    if vc == 0 || tc == 0 {
        let palette = vec![DEFAULT_FILAMENT_RGB];
        let bytes = package_3mf_zip(model_name, &[], &[], &[], &palette, scale_to_mm);
        return ThreeMfExportResult { bytes, filament_colors: palette, vertex_count: 0, triangle_count: 0 };
    }

    let mut positions: Vec<[f32; 3]> = (0..vc).map(|v| [g.px[v], g.py[v], g.pz[v]]).collect();
    let mut tris: Vec<[u32; 3]> = (0..tc)
        .map(|t| [g.tri_indices[t * 3], g.tri_indices[t * 3 + 1], g.tri_indices[t * 3 + 2]])
        .collect();

    let texture_sampler = stack.and_then(|st| TextureColorSampler::from_mesh_and_stack(mesh, st));
    let mut tri_uvs: Vec<[[f32; 2]; 3]> = if let Some(ref ts) = texture_sampler {
        ts.initial_tri_uvs.clone()
    } else {
        Vec::new()
    };

    let corner_colors = extract_corner_colors_srgb(mesh, tc);
    let vertex_colors = extract_vertex_colors_srgb(mesh, vc);

    // 1. Collect area-weighted color samples across the mesh to build the filament palette.
    let mut samples: Vec<([u8; 3], f64)> = Vec::with_capacity(tc * 4);
    for (t, tri) in tris.iter().enumerate() {
        let area = triangle_area(&positions, *tri).max(1e-9);
        if let Some(ref ts) = texture_sampler {
            let uvs = tri_uvs[t];
            let w = area * 0.25;
            samples.push((ts.sample_uv(bary_uv(uvs, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)), w));
            samples.push((ts.sample_uv(bary_uv(uvs, 0.7, 0.15, 0.15)), w));
            samples.push((ts.sample_uv(bary_uv(uvs, 0.15, 0.7, 0.15)), w));
            samples.push((ts.sample_uv(bary_uv(uvs, 0.15, 0.15, 0.7)), w));
        } else if let Some(ref cc) = corner_colors {
            let w = area / 3.0;
            samples.push((cc[t * 3], w));
            samples.push((cc[t * 3 + 1], w));
            samples.push((cc[t * 3 + 2], w));
        } else if let Some(ref vc_col) = vertex_colors {
            let w = area / 3.0;
            samples.push((vc_col[tri[0] as usize], w));
            samples.push((vc_col[tri[1] as usize], w));
            samples.push((vc_col[tri[2] as usize], w));
        } else {
            samples.push((DEFAULT_FILAMENT_RGB, area));
        }
    }

    let mut palette = quantize_filament_palette(&samples, max_colors);
    if palette.is_empty() {
        palette.push(DEFAULT_FILAMENT_RGB);
    }

    // 2. Adaptive watertight boundary subdivision for textured painted meshes so strokes stay crisp.
    if let Some(ref ts) = texture_sampler {
        if palette.len() > 1 && max_subdiv > 0 {
            for _ in 0..max_subdiv {
                let split_count = refine_boundary_triangles(&mut positions, &mut tris, &mut tri_uvs, ts, &palette);
                if split_count == 0 {
                    break;
                }
            }
        }
    }

    // 3. Assign each final triangle to its nearest filament slot (0-based), then sort slots by area
    //    so Slot 1 (index 0) is always the dominant base filament.
    let mut tri_slots: Vec<usize> = Vec::with_capacity(tris.len());
    let mut slot_areas: Vec<f64> = vec![0.0; palette.len()];

    for (t, tri) in tris.iter().enumerate() {
        let area = triangle_area(&positions, *tri).max(1e-9);
        let slot = if let Some(ref ts) = texture_sampler {
            vote_triangle_texture_slot(tri_uvs[t], ts, &palette)
        } else if let Some(ref cc) = corner_colors {
            let c = average_rgb(&[cc[t * 3], cc[t * 3 + 1], cc[t * 3 + 2]]);
            nearest_palette_slot(c, &palette)
        } else if let Some(ref vc_col) = vertex_colors {
            let c = average_rgb(&[
                vc_col[tri[0] as usize],
                vc_col[tri[1] as usize],
                vc_col[tri[2] as usize],
            ]);
            nearest_palette_slot(c, &palette)
        } else {
            0
        };
        tri_slots.push(slot);
        slot_areas[slot] += area;
    }

    // Drop unused palette slots and sort remaining slots by descending total area.
    let mut order: Vec<usize> = (0..palette.len()).filter(|&i| slot_areas[i] > 0.0).collect();
    if order.is_empty() {
        order.push(0);
    }
    order.sort_by(|&a, &b| slot_areas[b].total_cmp(&slot_areas[a]).then(a.cmp(&b)));

    let mut remap = vec![0usize; palette.len()];
    let mut final_palette = Vec::with_capacity(order.len());
    for (new_idx, &old_idx) in order.iter().enumerate() {
        remap[old_idx] = new_idx;
        final_palette.push(palette[old_idx]);
    }
    for s in &mut tri_slots {
        *s = remap[*s];
    }

    let bytes = package_3mf_zip(model_name, &positions, &tris, &tri_slots, &final_palette, scale_to_mm);
    ThreeMfExportResult {
        bytes,
        filament_colors: final_palette,
        vertex_count: positions.len(),
        triangle_count: tris.len(),
    }
}

struct TextureColorSampler<'a> {
    data: &'a [[f32; 4]],
    width: u32,
    height: u32,
    udim_cols: u32,
    udim_rows: u32,
    initial_tri_uvs: Vec<[[f32; 2]; 3]>,
}

impl<'a> TextureColorSampler<'a> {
    fn from_mesh_and_stack(mesh: &Mesh, stack: &'a MaterialLayerStack) -> Option<Self> {
        if stack.width == 0 || stack.height == 0 || stack.composite.base_color.data.is_empty() {
            return None;
        }
        let tc = mesh.geom.tri_count();
        let flat_uvs = mesh.extract_triangle_uvs();
        let initial_tri_uvs = if flat_uvs.len() == tc * 3 {
            (0..tc).map(|t| [flat_uvs[t * 3], flat_uvs[t * 3 + 1], flat_uvs[t * 3 + 2]]).collect()
        } else if let Some(v_uvs) = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
            if v_uvs.len() < mesh.geom.vertex_count() {
                return None;
            }
            (0..tc)
                .map(|t| {
                    let i0 = mesh.geom.tri_indices[t * 3] as usize;
                    let i1 = mesh.geom.tri_indices[t * 3 + 1] as usize;
                    let i2 = mesh.geom.tri_indices[t * 3 + 2] as usize;
                    [v_uvs[i0], v_uvs[i1], v_uvs[i2]]
                })
                .collect()
        } else {
            return None;
        };
        Some(Self {
            data: &stack.composite.base_color.data,
            width: stack.width,
            height: stack.height,
            udim_cols: stack.udim_cols.max(1),
            udim_rows: stack.udim_rows.max(1),
            initial_tri_uvs,
        })
    }

    #[inline]
    fn sample_uv(&self, uv: [f32; 2]) -> [u8; 3] {
        let u_raw = if uv[0].is_finite() { uv[0] } else { 0.0 };
        let v_raw = if uv[1].is_finite() { uv[1] } else { 0.0 };
        let cols = self.udim_cols;
        let rows = self.udim_rows;
        let tile_u = (u_raw.floor() as i32).clamp(0, (cols - 1) as i32) as u32;
        let tile_v = (v_raw.floor() as i32).clamp(0, (rows - 1) as i32) as u32;
        let local_u = (u_raw - tile_u as f32).clamp(0.0, 1.0);
        let local_v = (v_raw - tile_v as f32).clamp(0.0, 1.0);
        let tile_w = (self.width / cols).max(1);
        let tile_h = (self.height / rows).max(1);
        let lx = ((local_u * tile_w as f32).floor() as u32).min(tile_w - 1);
        let ly = ((local_v * tile_h as f32).floor() as u32).min(tile_h - 1);
        let px = (tile_u * tile_w + lx).min(self.width - 1) as usize;
        let py = (tile_v * tile_h + ly).min(self.height - 1) as usize;
        let c = self.data[py * self.width as usize + px];
        [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]
    }
}

fn extract_corner_colors_srgb(mesh: &Mesh, tc: usize) -> Option<Vec<[u8; 3]>> {
    if let Some(AttrColumn::Vec4(cols)) = mesh.attrs.get(AttrDomain::Corner, semantic::COLOR0) {
        if cols.len() == tc * 3 {
            return Some(cols.iter().map(|c| [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]).collect());
        }
    }
    None
}

fn extract_vertex_colors_srgb(mesh: &Mesh, vc: usize) -> Option<Vec<[u8; 3]>> {
    if let Some(AttrColumn::Vec4(cols)) = mesh.attrs.get(AttrDomain::Vertex, semantic::COLOR0) {
        if cols.len() == vc {
            return Some(cols.iter().map(|c| [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]).collect());
        }
    }
    None
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn bary_uv(uvs: [[f32; 2]; 3], a: f32, b: f32, c: f32) -> [f32; 2] {
    [
        uvs[0][0] * a + uvs[1][0] * b + uvs[2][0] * c,
        uvs[0][1] * a + uvs[1][1] * b + uvs[2][1] * c,
    ]
}

#[inline]
fn mid_uv(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

#[inline]
fn average_rgb(cols: &[[u8; 3]]) -> [u8; 3] {
    let n = cols.len().max(1) as u32;
    let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
    for c in cols {
        r += c[0] as u32;
        g += c[1] as u32;
        b += c[2] as u32;
    }
    [((r + n / 2) / n) as u8, ((g + n / 2) / n) as u8, ((b + n / 2) / n) as u8]
}

fn triangle_area(positions: &[[f32; 3]], tri: [u32; 3]) -> f64 {
    let a = positions[tri[0] as usize];
    let b = positions[tri[1] as usize];
    let c = positions[tri[2] as usize];
    let ab = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64, (b[2] - a[2]) as f64];
    let ac = [(c[0] - a[0]) as f64, (c[1] - a[1]) as f64, (c[2] - a[2]) as f64];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    0.5 * (cx * cx + cy * cy + cz * cz).sqrt()
}

/// Perceptual redmean-weighted RGB squared distance (smooth approximation of CIE perceptual distance).
#[inline]
fn perceptual_dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let rmean = 0.5 * (a[0] + b[0]);
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (2.0 + rmean / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - rmean) / 256.0) * db * db
}

#[inline]
fn nearest_palette_slot(rgb: [u8; 3], palette: &[[u8; 3]]) -> usize {
    let p = [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64];
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, c) in palette.iter().enumerate() {
        let d = perceptual_dist_sq(p, [c[0] as f64, c[1] as f64, c[2] as f64]);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn quantize_filament_palette(samples: &[([u8; 3], f64)], max_colors: usize) -> Vec<[u8; 3]> {
    // 1. Aggregate exact RGB counts into a deterministic histogram.
    let mut hist: HashMap<[u8; 3], f64> = HashMap::new();
    for &(rgb, weight) in samples {
        *hist.entry(rgb).or_insert(0.0) += weight.max(1e-12);
    }
    let mut buckets: Vec<([u8; 3], f64)> = hist.into_iter().collect();
    buckets.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    if buckets.is_empty() {
        return vec![DEFAULT_FILAMENT_RGB];
    }

    // Fast lossless path: if distinct colors already fit within max_colors (and aren't near-duplicates).
    if buckets.len() <= max_colors {
        let mut out: Vec<[u8; 3]> = Vec::with_capacity(buckets.len());
        for (rgb, _) in &buckets {
            let p = [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64];
            let dup = out.iter().any(|c| {
                perceptual_dist_sq(p, [c[0] as f64, c[1] as f64, c[2] as f64]) < NEAR_DUP_DIST_SQ
            });
            if !dup {
                out.push(*rgb);
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2. Deterministic farthest-point seeding (weighted slightly by log-area so tiny specks don't dominate,
    //    while vivid painted accents like eyes or runes are guaranteed their own filament slot).
    let mut centers: Vec<[f64; 3]> = Vec::with_capacity(max_colors);
    let first = buckets[0].0;
    centers.push([first[0] as f64, first[1] as f64, first[2] as f64]);

    let total_weight: f64 = buckets.iter().map(|b| b.1).sum::<f64>().max(1e-12);
    let min_significant = total_weight * 1e-4;

    while centers.len() < max_colors {
        let mut best_score = 0.0f64;
        let mut best_rgb: Option<[f64; 3]> = None;
        for &(rgb, w) in &buckets {
            if w < min_significant {
                continue;
            }
            let p = [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64];
            let min_d = centers.iter().map(|&c| perceptual_dist_sq(p, c)).fold(f64::INFINITY, f64::min);
            if min_d < NEAR_DUP_DIST_SQ * 4.0 {
                continue;
            }
            let score = min_d * (1.0 + (w / min_significant).ln().max(0.0));
            if score > best_score {
                best_score = score;
                best_rgb = Some(p);
            }
        }
        match best_rgb {
            Some(c) => centers.push(c),
            None => break,
        }
    }

    // 3. Weighted k-means refinement until convergence.
    let k = centers.len();
    let mut assign = vec![usize::MAX; buckets.len()];
    loop {
        let mut changed = false;
        let mut sum_rgb = vec![[0.0f64; 3]; k];
        let mut sum_w = vec![0.0f64; k];

        for (i, &(rgb, w)) in buckets.iter().enumerate() {
            let p = [rgb[0] as f64, rgb[1] as f64, rgb[2] as f64];
            let mut best = 0usize;
            let mut best_d = f64::INFINITY;
            for (ci, &c) in centers.iter().enumerate() {
                let d = perceptual_dist_sq(p, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            if assign[i] != best {
                assign[i] = best;
                changed = true;
            }
            sum_rgb[best][0] += p[0] * w;
            sum_rgb[best][1] += p[1] * w;
            sum_rgb[best][2] += p[2] * w;
            sum_w[best] += w;
        }

        for ci in 0..k {
            if sum_w[ci] > 0.0 {
                centers[ci] = [
                    sum_rgb[ci][0] / sum_w[ci],
                    sum_rgb[ci][1] / sum_w[ci],
                    sum_rgb[ci][2] / sum_w[ci],
                ];
            }
        }
        if !changed {
            break;
        }
    }

    centers
        .into_iter()
        .map(|c| [
            c[0].round().clamp(0.0, 255.0) as u8,
            c[1].round().clamp(0.0, 255.0) as u8,
            c[2].round().clamp(0.0, 255.0) as u8,
        ])
        .collect()
}

/// Watertight red-green edge-midpoint subdivision along UV color transitions.
/// Returns the number of newly created triangles.
fn refine_boundary_triangles(
    positions: &mut Vec<[f32; 3]>,
    tris: &mut Vec<[u32; 3]>,
    tri_uvs: &mut Vec<[[f32; 2]; 3]>,
    ts: &TextureColorSampler<'_>,
    palette: &[[u8; 3]],
) -> usize {
    let mut edge_midpoints: HashMap<(u32, u32), u32> = HashMap::new();

    // Mark edges that cross a quantized filament boundary (or belong to a multi-color triangle).
    for (t, tri) in tris.iter().enumerate() {
        let uvs = tri_uvs[t];
        let s0 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.85, 0.075, 0.075)), palette);
        let s1 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.075, 0.85, 0.075)), palette);
        let s2 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.075, 0.075, 0.85)), palette);
        let sm01 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.45, 0.45, 0.10)), palette);
        let sm12 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.10, 0.45, 0.45)), palette);
        let sm20 = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 0.45, 0.10, 0.45)), palette);
        let sc = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)), palette);

        let all_same = s0 == s1 && s1 == s2 && s2 == sm01 && sm01 == sm12 && sm12 == sm20 && sm20 == sc;
        if all_same {
            continue;
        }
        let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in edges {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_midpoints.entry(key).or_insert_with(|| {
                let pa = positions[a as usize];
                let pb = positions[b as usize];
                let idx = positions.len() as u32;
                positions.push([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5]);
                idx
            });
        }
    }

    if edge_midpoints.is_empty() {
        return 0;
    }

    let orig_count = tris.len();
    let mut new_tris = Vec::with_capacity(orig_count + edge_midpoints.len() * 2);
    let mut new_uvs = Vec::with_capacity(orig_count + edge_midpoints.len() * 2);

    let lookup_mid = |a: u32, b: u32| -> Option<u32> {
        let key = if a < b { (a, b) } else { (b, a) };
        edge_midpoints.get(&key).copied()
    };

    for (t, &tri) in tris.iter().enumerate() {
        let uv = tri_uvs[t];
        let m01 = lookup_mid(tri[0], tri[1]);
        let m12 = lookup_mid(tri[1], tri[2]);
        let m20 = lookup_mid(tri[2], tri[0]);

        match (m01, m12, m20) {
            (None, None, None) => {
                new_tris.push(tri);
                new_uvs.push(uv);
            }
            (Some(a), Some(b), Some(c)) => {
                let u01 = mid_uv(uv[0], uv[1]);
                let u12 = mid_uv(uv[1], uv[2]);
                let u20 = mid_uv(uv[2], uv[0]);
                new_tris.push([tri[0], a, c]);
                new_uvs.push([uv[0], u01, u20]);
                new_tris.push([a, tri[1], b]);
                new_uvs.push([u01, uv[1], u12]);
                new_tris.push([c, b, tri[2]]);
                new_uvs.push([u20, u12, uv[2]]);
                new_tris.push([a, b, c]);
                new_uvs.push([u01, u12, u20]);
            }
            // Rotate triangle so single split edge is (v0, v1)
            (Some(m), None, None) => push_split_1(&mut new_tris, &mut new_uvs, tri, uv, m),
            (None, Some(m), None) => push_split_1(
                &mut new_tris,
                &mut new_uvs,
                [tri[1], tri[2], tri[0]],
                [uv[1], uv[2], uv[0]],
                m,
            ),
            (None, None, Some(m)) => push_split_1(
                &mut new_tris,
                &mut new_uvs,
                [tri[2], tri[0], tri[1]],
                [uv[2], uv[0], uv[1]],
                m,
            ),
            // Rotate triangle so the two split edges are (v0, v1) and (v2, v0)
            (Some(a), None, Some(c)) => push_split_2(&mut new_tris, &mut new_uvs, tri, uv, a, c),
            (Some(a), Some(b), None) => push_split_2(
                &mut new_tris,
                &mut new_uvs,
                [tri[1], tri[2], tri[0]],
                [uv[1], uv[2], uv[0]],
                b,
                a,
            ),
            (None, Some(b), Some(c)) => push_split_2(
                &mut new_tris,
                &mut new_uvs,
                [tri[2], tri[0], tri[1]],
                [uv[2], uv[0], uv[1]],
                c,
                b,
            ),
        }
    }

    let added = new_tris.len().saturating_sub(orig_count);
    *tris = new_tris;
    *tri_uvs = new_uvs;
    added
}

fn push_split_1(
    out_tris: &mut Vec<[u32; 3]>,
    out_uvs: &mut Vec<[[f32; 2]; 3]>,
    tri: [u32; 3],
    uv: [[f32; 2]; 3],
    m01: u32,
) {
    let u01 = mid_uv(uv[0], uv[1]);
    out_tris.push([tri[0], m01, tri[2]]);
    out_uvs.push([uv[0], u01, uv[2]]);
    out_tris.push([m01, tri[1], tri[2]]);
    out_uvs.push([u01, uv[1], uv[2]]);
}

fn push_split_2(
    out_tris: &mut Vec<[u32; 3]>,
    out_uvs: &mut Vec<[[f32; 2]; 3]>,
    tri: [u32; 3],
    uv: [[f32; 2]; 3],
    m01: u32,
    m20: u32,
) {
    let u01 = mid_uv(uv[0], uv[1]);
    let u20 = mid_uv(uv[2], uv[0]);
    out_tris.push([tri[0], m01, m20]);
    out_uvs.push([uv[0], u01, u20]);
    out_tris.push([m01, tri[1], tri[2]]);
    out_uvs.push([u01, uv[1], uv[2]]);
    out_tris.push([m01, tri[2], m20]);
    out_uvs.push([u01, uv[2], u20]);
}

fn vote_triangle_texture_slot(uvs: [[f32; 2]; 3], ts: &TextureColorSampler<'_>, palette: &[[u8; 3]]) -> usize {
    let barys: [(f32, f32, f32, u32); 7] = [
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 3),
        (0.7, 0.15, 0.15, 1),
        (0.15, 0.7, 0.15, 1),
        (0.15, 0.15, 0.7, 1),
        (0.45, 0.45, 0.10, 1),
        (0.10, 0.45, 0.45, 1),
        (0.45, 0.10, 0.45, 1),
    ];
    let mut votes = [0u32; MAX_AMS_SLOTS as usize];
    for &(a, b, c, weight) in &barys {
        let slot = nearest_palette_slot(ts.sample_uv(bary_uv(uvs, a, b, c)), palette);
        votes[slot] += weight;
    }
    let mut best = 0usize;
    let mut best_v = 0u32;
    for (i, &v) in votes.iter().take(palette.len()).enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

fn package_3mf_zip(
    model_name: &str,
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    tri_slots: &[usize],
    palette: &[[u8; 3]],
    scale_to_mm: f32,
) -> Vec<u8> {
    let escaped_name = xml_escape(model_name);
    let (item_tx, item_ty, item_tz) = compute_plate_placement_mm(positions, scale_to_mm);
    let content_types = build_content_types_xml();
    let root_rels = build_root_rels_xml();
    let model_rels = build_model_rels_xml();
    let object_model = build_object_model_xml(positions, tris, tri_slots, palette, scale_to_mm);
    let root_model = build_root_model_xml(&escaped_name, item_tx, item_ty, item_tz);
    let model_settings = build_model_settings_xml(&escaped_name, tris.len());
    let project_settings = build_project_settings_json(palette);
    let slice_info = build_slice_info_xml();

    let mut zip = ZipWriter::new();
    zip.add_stored("[Content_Types].xml", content_types.as_bytes());
    zip.add_stored("_rels/.rels", root_rels.as_bytes());
    zip.add_stored("3D/_rels/3dmodel.model.rels", model_rels.as_bytes());
    zip.add_stored("3D/Objects/object_1.model", object_model.as_bytes());
    zip.add_stored("3D/3dmodel.model", root_model.as_bytes());
    zip.add_stored("Metadata/model_settings.config", model_settings.as_bytes());
    zip.add_stored("Metadata/project_settings.config", project_settings.as_bytes());
    zip.add_stored("Metadata/slice_info.config", slice_info.as_bytes());
    zip.finish()
}

/// Centers the Z-up millimeter bounding box on a 256×256 mm build plate with its bottom resting at `z = 0`.
fn compute_plate_placement_mm(positions: &[[f32; 3]], scale_to_mm: f32) -> (f32, f32, f32) {
    if positions.is_empty() {
        return (BAMBU_PLATE_CENTER_MM, BAMBU_PLATE_CENTER_MM, 0.0);
    }
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut min_z = f32::INFINITY;
    for p in positions {
        let x = p[0] * scale_to_mm;
        let y = -p[2] * scale_to_mm;
        let z = p[1] * scale_to_mm;
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
        if z < min_z { min_z = z; }
    }
    (
        BAMBU_PLATE_CENTER_MM - 0.5 * (min_x + max_x),
        BAMBU_PLATE_CENTER_MM - 0.5 * (min_y + max_y),
        -min_z,
    )
}

fn build_content_types_xml() -> String {
    String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
           <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
           <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n\
           <Default Extension=\"config\" ContentType=\"text/xml\"/>\n\
         </Types>\n",
    )
}

fn build_root_rels_xml() -> String {
    String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
           <Relationship Target=\"/3D/3dmodel.model\" Id=\"rel-1\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n\
         </Relationships>\n",
    )
}

fn build_model_rels_xml() -> String {
    String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
           <Relationship Target=\"/3D/Objects/object_1.model\" Id=\"rel-1\" Type=\"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel\"/>\n\
         </Relationships>\n",
    )
}

fn build_object_model_xml(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    tri_slots: &[usize],
    palette: &[[u8; 3]],
    scale_to_mm: f32,
) -> String {
    let mut xml = String::with_capacity(positions.len() * 44 + tris.len() * 56 + 1024);
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <model unit=\"millimeter\" xml:lang=\"en-US\" \
         xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" \
         xmlns:m=\"http://schemas.microsoft.com/3dmanufacturing/material/2015/02\" \
         xmlns:p=\"http://schemas.microsoft.com/3dmanufacturing/production/2015/06\" \
         xmlns:BambuStudio=\"http://schemas.bambulab.com/package/2021\" \
         requiredextensions=\"p\">\n\
         \x20<metadata name=\"BambuStudio:3mfVersion\">1</metadata>\n\
         \x20<resources>\n\
         \x20\x20<m:colorgroup id=\"1\">\n",
    );
    for c in palette {
        let _ = writeln!(xml, "   <m:color color=\"#{:02X}{:02X}{:02X}FF\"/>", c[0], c[1], c[2]);
    }
    xml.push_str(
        "  </m:colorgroup>\n\
         \x20\x20<object id=\"1\" p:UUID=\"00000001-0000-0000-0000-000000000001\" type=\"model\">\n\
         \x20\x20\x20<mesh>\n\
         \x20\x20\x20\x20<vertices>\n",
    );
    // Exact inverse of ThreeMfImporter Y-up transform: (x, y, z)_Y-up -> (x, -z, y)_Z-up in mm.
    for p in positions {
        let x_mm = p[0] * scale_to_mm;
        let y_mm = -p[2] * scale_to_mm;
        let z_mm = p[1] * scale_to_mm;
        let _ = writeln!(xml, "     <vertex x=\"{x_mm:.5}\" y=\"{y_mm:.5}\" z=\"{z_mm:.5}\"/>");
    }
    xml.push_str("    </vertices>\n    <triangles>\n");
    for (t, tri) in tris.iter().enumerate() {
        let slot0 = tri_slots.get(t).copied().unwrap_or(0);
        let extruder_1based = (slot0 + 1) as u32;
        if let Some(paint_hex) = encode_bambu_paint_color(extruder_1based, 1) {
            let _ = writeln!(
                xml,
                "     <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\" pid=\"1\" p1=\"{}\" paint_color=\"{}\"/>",
                tri[0], tri[1], tri[2], slot0, paint_hex
            );
        } else {
            let _ = writeln!(
                xml,
                "     <triangle v1=\"{}\" v2=\"{}\" v3=\"{}\" pid=\"1\" p1=\"{}\"/>",
                tri[0], tri[1], tri[2], slot0
            );
        }
    }
    xml.push_str(
        "    </triangles>\n\
         \x20\x20\x20</mesh>\n\
         \x20\x20</object>\n\
         \x20</resources>\n\
         \x20<build/>\n\
         </model>\n",
    );
    xml
}

fn build_root_model_xml(escaped_name: &str, tx: f32, ty: f32, tz: f32) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <model unit=\"millimeter\" xml:lang=\"en-US\" \
         xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" \
         xmlns:m=\"http://schemas.microsoft.com/3dmanufacturing/material/2015/02\" \
         xmlns:p=\"http://schemas.microsoft.com/3dmanufacturing/production/2015/06\" \
         xmlns:BambuStudio=\"http://schemas.bambulab.com/package/2021\" \
         requiredextensions=\"p\">\n\
         \x20<metadata name=\"Application\">{BAMBU_APP_NAME}</metadata>\n\
         \x20<metadata name=\"BambuStudio:3mfVersion\">1</metadata>\n\
         \x20<metadata name=\"Title\">{escaped_name}</metadata>\n\
         \x20<resources>\n\
         \x20\x20<object id=\"2\" p:UUID=\"00000002-0000-0000-0000-000000000002\" type=\"model\">\n\
         \x20\x20\x20<components>\n\
         \x20\x20\x20\x20<component p:path=\"/3D/Objects/object_1.model\" objectid=\"1\" \
         p:UUID=\"00000003-0000-0000-0000-000000000003\" transform=\"1 0 0 0 1 0 0 0 1 0 0 0\"/>\n\
         \x20\x20\x20</components>\n\
         \x20\x20</object>\n\
         \x20</resources>\n\
         \x20<build p:UUID=\"00000004-0000-0000-0000-000000000004\">\n\
         \x20\x20<item objectid=\"2\" p:UUID=\"00000005-0000-0000-0000-000000000005\" \
         transform=\"1 0 0 0 1 0 0 0 1 {tx:.5} {ty:.5} {tz:.5}\" printable=\"1\"/>\n\
         \x20</build>\n\
         </model>\n"
    )
}

fn build_model_settings_xml(escaped_name: &str, face_count: usize) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <config>\n\
         \x20<object id=\"2\">\n\
         \x20\x20<metadata key=\"name\" value=\"{escaped_name}\"/>\n\
         \x20\x20<metadata key=\"extruder\" value=\"1\"/>\n\
         \x20\x20<metadata face_count=\"{face_count}\"/>\n\
         \x20\x20<part id=\"1\" subtype=\"normal_part\">\n\
         \x20\x20\x20<metadata key=\"name\" value=\"{escaped_name}\"/>\n\
         \x20\x20\x20<metadata key=\"matrix\" value=\"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\"/>\n\
         \x20\x20\x20<metadata key=\"source_file\" value=\"{escaped_name}.3mf\"/>\n\
         \x20\x20\x20<metadata key=\"source_object_id\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"source_volume_id\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"source_offset_x\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"source_offset_y\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"source_offset_z\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"extruder\" value=\"1\"/>\n\
         \x20\x20</part>\n\
         \x20</object>\n\
         \x20<plate>\n\
         \x20\x20<metadata key=\"plater_id\" value=\"1\"/>\n\
         \x20\x20<metadata key=\"plater_name\" value=\"\"/>\n\
         \x20\x20<metadata key=\"locked\" value=\"false\"/>\n\
         \x20\x20<model_instance>\n\
         \x20\x20\x20<metadata key=\"object_id\" value=\"2\"/>\n\
         \x20\x20\x20<metadata key=\"instance_id\" value=\"0\"/>\n\
         \x20\x20\x20<metadata key=\"identify_id\" value=\"1\"/>\n\
         \x20\x20</model_instance>\n\
         \x20</plate>\n\
         </config>\n"
    )
}

fn build_slice_info_xml() -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <config>\n\
         \x20<header>\n\
         \x20\x20<header_item key=\"X-BBL-Client-Type\" value=\"slicer\"/>\n\
         \x20\x20<header_item key=\"X-BBL-Client-Version\" value=\"{BAMBU_VERSION}\"/>\n\
         \x20</header>\n\
         </config>\n"
    )
}

fn json_str_array(value: &str, count: usize) -> String {
    vec![format!("\"{value}\""); count].join(", ")
}

fn build_project_settings_json(palette: &[[u8; 3]]) -> String {
    let n = palette.len().max(1);
    let colours: Vec<String> = palette
        .iter()
        .map(|c| format!("\"#{:02X}{:02X}{:02X}\"", c[0], c[1], c[2]))
        .collect();
    let mut flush_matrix = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            flush_matrix.push(if i == j { "\"0\"" } else { "\"280\"" });
        }
    }
    let flush_vector = json_str_array("140", n * 2);
    format!(
        "{{\n\
         \x20 \"cool_plate_temp\": [{}],\n\
         \x20 \"cool_plate_temp_initial_layer\": [{}],\n\
         \x20 \"eng_plate_temp\": [{}],\n\
         \x20 \"eng_plate_temp_initial_layer\": [{}],\n\
         \x20 \"filament_colour\": [{}],\n\
         \x20 \"filament_density\": [{}],\n\
         \x20 \"filament_diameter\": [{}],\n\
         \x20 \"filament_end_gcode\": [{}],\n\
         \x20 \"filament_ids\": [{}],\n\
         \x20 \"filament_scarf_seam_type\": [{}],\n\
         \x20 \"filament_settings_id\": [{}],\n\
         \x20 \"filament_type\": [{}],\n\
         \x20 \"filament_vendor\": [{}],\n\
         \x20 \"flush_volumes_matrix\": [{}],\n\
         \x20 \"flush_volumes_vector\": [{}],\n\
         \x20 \"hot_plate_temp\": [{}],\n\
         \x20 \"hot_plate_temp_initial_layer\": [{}],\n\
         \x20 \"nozzle_diameter\": \"0.4\",\n\
         \x20 \"nozzle_temperature\": [{}],\n\
         \x20 \"nozzle_temperature_initial_layer\": [{}],\n\
         \x20 \"print_settings_id\": \"0.20mm Standard @BBL X1C\",\n\
         \x20 \"printable_area\": [\"0x0\", \"256x0\", \"256x256\", \"0x256\"],\n\
         \x20 \"printable_height\": \"256\",\n\
         \x20 \"printer_model\": \"Bambu Lab X1 Carbon\",\n\
         \x20 \"printer_settings_id\": \"Bambu Lab X1 Carbon 0.4 nozzle\",\n\
         \x20 \"printer_technology\": \"FFF\",\n\
         \x20 \"printer_variant\": \"0.4\",\n\
         \x20 \"textured_plate_temp\": [{}],\n\
         \x20 \"textured_plate_temp_initial_layer\": [{}],\n\
         \x20 \"version\": \"{BAMBU_VERSION}\"\n\
         }}\n",
        json_str_array("35", n),
        json_str_array("35", n),
        json_str_array("55", n),
        json_str_array("55", n),
        colours.join(", "),
        json_str_array("1.24", n),
        json_str_array("1.75", n),
        json_str_array(" ", n),
        json_str_array("", n),
        json_str_array("none", n),
        json_str_array("Bambu PLA Basic @BBL X1C", n),
        json_str_array("PLA", n),
        json_str_array("Bambu Lab", n),
        flush_matrix.join(", "),
        flush_vector,
        json_str_array("55", n),
        json_str_array("55", n),
        json_str_array("220", n),
        json_str_array("220", n),
        json_str_array("55", n),
        json_str_array("55", n),
    )
}

fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

// ============================================================================
// Zero-Dependency PKZIP Archive Writer (STORE + IEEE 802.3 CRC32)
// ============================================================================

struct ZipEntryMeta {
    name: Vec<u8>,
    crc32: u32,
    size: u32,
    local_offset: u32,
}

struct ZipWriter {
    buf: Vec<u8>,
    entries: Vec<ZipEntryMeta>,
}

impl ZipWriter {
    fn new() -> Self {
        Self { buf: Vec::with_capacity(16_384), entries: Vec::with_capacity(8) }
    }

    fn add_stored(&mut self, name: &str, data: &[u8]) {
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let local_offset = self.buf.len() as u32;

        // Local file header (30 bytes + name + data)
        self.buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        self.buf.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // method: STORE
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        self.buf.extend_from_slice(name_bytes);
        self.buf.extend_from_slice(data);

        self.entries.push(ZipEntryMeta {
            name: name_bytes.to_vec(),
            crc32: crc,
            size,
            local_offset,
        });
    }

    fn finish(mut self) -> Vec<u8> {
        let cd_offset = self.buf.len() as u32;
        for e in &self.entries {
            self.buf.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version made by
            self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            self.buf.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // STORE
            self.buf.extend_from_slice(&0u16.to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes());
            self.buf.extend_from_slice(&e.crc32.to_le_bytes());
            self.buf.extend_from_slice(&e.size.to_le_bytes());
            self.buf.extend_from_slice(&e.size.to_le_bytes());
            self.buf.extend_from_slice(&(e.name.len() as u16).to_le_bytes());
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment len
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk start
            self.buf.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            self.buf.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            self.buf.extend_from_slice(&e.local_offset.to_le_bytes());
            self.buf.extend_from_slice(&e.name);
        }
        let cd_size = (self.buf.len() as u32) - cd_offset;
        let count = self.entries.len() as u16;

        // End of Central Directory (22 bytes)
        self.buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk number
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // disk with CD
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&count.to_le_bytes());
        self.buf.extend_from_slice(&cd_size.to_le_bytes());
        self.buf.extend_from_slice(&cd_offset.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // comment len
        self.buf
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
    use crate::material_layers::{MaterialLayerStack, MultiChannelBrush, PbrChannelMask};
    use crate::primitives::make_uv_sphere;

    fn read_zip_entries(zip: &[u8]) -> HashMap<String, String> {
        let mut out = HashMap::new();
        let mut pos = 0usize;
        while pos + 30 <= zip.len() && &zip[pos..pos + 4] == b"PK\x03\x04" {
            let name_len = u16::from_le_bytes([zip[pos + 26], zip[pos + 27]]) as usize;
            let extra_len = u16::from_le_bytes([zip[pos + 28], zip[pos + 29]]) as usize;
            let comp_size = u32::from_le_bytes([zip[pos + 18], zip[pos + 19], zip[pos + 20], zip[pos + 21]]) as usize;
            let crc = u32::from_le_bytes([zip[pos + 14], zip[pos + 15], zip[pos + 16], zip[pos + 17]]);
            let name_start = pos + 30;
            let data_start = name_start + name_len + extra_len;
            let name = std::str::from_utf8(&zip[name_start..name_start + name_len]).unwrap().to_string();
            let data = &zip[data_start..data_start + comp_size];
            assert_eq!(crc32_ieee(data), crc, "CRC32 mismatch for {name}");
            out.insert(name, std::str::from_utf8(data).unwrap().to_string());
            pos = data_start + comp_size;
        }
        out
    }

    #[test]
    fn bambu_paint_color_codes_match_triangle_selector_spec() {
        assert_eq!(encode_bambu_paint_color(1, 1), None);
        assert_eq!(encode_bambu_paint_color(1, 2).as_deref(), Some("4"));
        assert_eq!(encode_bambu_paint_color(2, 1).as_deref(), Some("8"));
        assert_eq!(encode_bambu_paint_color(3, 1).as_deref(), Some("0C"));
        assert_eq!(encode_bambu_paint_color(4, 1).as_deref(), Some("1C"));
        assert_eq!(encode_bambu_paint_color(16, 1).as_deref(), Some("DC"));
    }

    #[test]
    fn exports_painted_material_stack_to_bambu_3mf_with_crisp_boundary_refinement() {
        let mesh = make_uv_sphere(0.05, 16, 12);
        let mut stack = MaterialLayerStack::new(256, 256);
        let _ = stack.add_fill_layer("Base", [0.85, 0.85, 0.85, 1.0], 0.0, 0.5, 0.5);
        let paint_id = stack.add_paint_layer("Paint 1");
        let red_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.90, 0.12, 0.12, 1.0],
            radius: 0.025,
            strength: 1.0,
            ..Default::default()
        };
        stack.paint_3d_dab(&mesh, paint_id, [0.0, 0.05, 0.0], red_brush);
        let blue_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.10, 0.28, 0.92, 1.0],
            radius: 0.025,
            strength: 1.0,
            ..Default::default()
        };
        stack.paint_3d_dab(&mesh, paint_id, [0.0, -0.05, 0.0], blue_brush);
        stack.evaluate_dirty();

        let opts = ThreeMfExportOptions {
            max_colors: 4,
            scale_to_mm: 1000.0,
            max_subdiv: 1,
            model_name: "PaintedSphere".to_string(),
        };
        let res = export_painted_3mf_detailed(&mesh, Some(&stack), &opts);
        assert!(res.filament_colors.len() >= 3, "expected base + red + blue slots, got {:?}", res.filament_colors);
        assert!(res.triangle_count > mesh.geom.tri_count(), "boundary refinement should split mixed triangles");

        let entries = read_zip_entries(&res.bytes);
        assert!(entries.contains_key("[Content_Types].xml"));
        assert!(entries.contains_key("_rels/.rels"));
        assert!(entries.contains_key("3D/_rels/3dmodel.model.rels"));
        assert!(entries.contains_key("3D/3dmodel.model"));
        assert!(entries.contains_key("3D/Objects/object_1.model"));
        assert!(entries.contains_key("Metadata/model_settings.config"));
        assert!(entries.contains_key("Metadata/project_settings.config"));
        assert!(entries.contains_key("Metadata/slice_info.config"));

        let root_xml = &entries["3D/3dmodel.model"];
        assert!(root_xml.contains("BambuStudio:3mfVersion"));
        assert!(root_xml.contains("/3D/Objects/object_1.model"));
        assert!(root_xml.contains("128.00000 128.00000 50.00000"), "sphere of radius 50mm should sit at plate center z=0: {root_xml}");

        let obj_xml = &entries["3D/Objects/object_1.model"];
        assert!(obj_xml.contains("<metadata name=\"BambuStudio:3mfVersion\">1</metadata>"));
        assert!(obj_xml.contains("<m:colorgroup id=\"1\">"));
        assert!(obj_xml.contains("paint_color=\"8\""), "slot 2 triangles must carry paint_color=\"8\"");
        assert!(obj_xml.contains("paint_color=\"0C\""), "slot 3 triangles must carry paint_color=\"0C\"");

        let proj_json = &entries["Metadata/project_settings.config"];
        assert!(proj_json.contains("\"filament_colour\""));
        assert!(proj_json.contains("\"filament_type\""));
        assert!(proj_json.contains("\"flush_volumes_matrix\""));
        assert!(proj_json.contains("\"textured_plate_temp_initial_layer\""));
        assert!(proj_json.contains("\"printer_settings_id\""));
    }

    #[test]
    fn exports_corner_colored_mesh_preserving_exact_filament_colors() {
        let mut mesh = make_uv_sphere(0.04, 8, 6);
        let tc = mesh.geom.tri_count();
        let orange = [1.0, 0.5647, 0.0863, 1.0]; // #FF9016
        let purple = [0.2824, 0.1608, 0.3765, 1.0]; // #482960
        let mut cols = Vec::with_capacity(tc * 3);
        for t in 0..tc {
            let c = if t < tc * 2 / 3 { orange } else { purple };
            cols.push(c);
            cols.push(c);
            cols.push(c);
        }
        if let AttrColumn::Vec4(dst) = mesh.attrs.ensure_column(AttrDomain::Corner, semantic::COLOR0, AttrType::Vec4, tc * 3) {
            dst.copy_from_slice(&cols);
        }

        let res = export_painted_3mf_detailed(&mesh, None, &ThreeMfExportOptions::default());
        assert_eq!(res.filament_colors.len(), 2);
        assert_eq!(res.filament_colors[0], [0xFF, 0x90, 0x16]);
        assert_eq!(res.filament_colors[1], [0x48, 0x29, 0x60]);

        let entries = read_zip_entries(&res.bytes);
        let proj = &entries["Metadata/project_settings.config"];
        assert!(proj.contains("#FF9016"));
        assert!(proj.contains("#482960"));
        assert!(entries["3D/Objects/object_1.model"].contains("paint_color=\"8\""));
    }
}
