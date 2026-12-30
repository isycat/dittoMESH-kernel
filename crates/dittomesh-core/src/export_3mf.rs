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

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::det_hash::DetHashMap;
use crate::material_graph::{ColorSpace, SRGB_LUT_STEPS, linear_to_srgb_sqrt_lut, linear_to_srgb_with_lut};
use crate::material_layers::MaterialLayerStack;
use crate::pool::parallel_for;
use crate::scene::Mesh;

const MAX_AMS_SLOTS: u32 = 16;
const DEFAULT_FILAMENT_RGB: [u8; 3] = [200, 200, 204];
const NEAR_DUP_DIST_SQ: f64 = 64.0;
const BAMBU_APP_NAME: &str = "BambuStudio-02.00.02.01";
const BAMBU_VERSION: &str = "02.00.02.01";
const BAMBU_PLATE_CENTER_MM: f32 = 128.0;
/// Minimum triangle edge length (in mm) eligible for boundary subdivision (0.35 mm < 0.4 mm FDM nozzle).
const MIN_SUBDIV_EDGE_MM: f32 = 0.35;
const MAX_KMEANS_ITERS: usize = 64;

/// Controls how surface colors and slicer metadata are written into exported `.3mf` packages.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreeMfPaintMethod {
    /// Pure 3MF Core Specification geometry only (no color groups, no paint subdivision, no slicer metadata).
    GeometryOnly = 0,
    /// Standard 3MF Materials Extension (`<m:colorgroup>` `pid`/`p1`), no Bambu Studio `paint_color` or slicer config.
    StandardMaterials = 1,
    /// Bambu Studio / OrcaSlicer MMU painting (`paint_color` nibbles + `<m:colorgroup>` + filament palette config).
    #[default]
    BambuPaint = 2,
}

impl ThreeMfPaintMethod {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::GeometryOnly,
            1 => Self::StandardMaterials,
            _ => Self::BambuPaint,
        }
    }
}

/// Configuration for standard 3MF and Bambu Studio multi-color 3MF export.
#[derive(Debug, Clone)]
pub struct ThreeMfExportOptions {
    /// Maximum number of filament color slots (clamped to `1..=16`, matching Bambu AMS).
    pub max_colors: u32,
    /// Scale multiplier converting scene coordinates to millimeters (1000.0 for meters -> mm).
    pub scale_to_mm: f32,
    /// Adaptive watertight boundary refinement passes (`0..=3`) along painted UV color transitions.
    pub max_subdiv: u32,
    /// Display name written into 3MF metadata and slicer object lists.
    pub model_name: String,
    /// Export mode: geometry-only Core 3MF, standard 3MF materials, or Bambu Studio `paint_color`.
    pub paint_method: ThreeMfPaintMethod,
}

impl Default for ThreeMfExportOptions {
    fn default() -> Self {
        Self {
            max_colors: 8,
            scale_to_mm: 1000.0,
            max_subdiv: 2,
            model_name: "Model".to_string(),
            paint_method: ThreeMfPaintMethod::BambuPaint,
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

const BAMBU_PAINT_CODES: [&str; 18] = [
    "4", "8", "0C", "1C", "2C", "3C", "4C", "5C", "6C", "7C", "8C", "9C", "AC", "BC", "CC", "DC",
    "EC", "FC",
];

/// Zero-allocation static lookup for Bambu Studio / PrusaSlicer `paint_color` hex codes.
#[inline]
fn encode_bambu_paint_color_str(extruder_1based: u32, default_extruder: u32) -> Option<&'static str> {
    if extruder_1based == 0 || extruder_1based == default_extruder {
        return None;
    }
    BAMBU_PAINT_CODES.get((extruder_1based - 1) as usize).copied()
}

/// Encodes a 1-based Bambu Studio / PrusaSlicer `TriangleSelector` unsplit leaf `paint_color` hex code.
/// Returns `None` when the triangle uses the object's default extruder (omitted in XML).
pub fn encode_bambu_paint_color(extruder_1based: u32, default_extruder: u32) -> Option<String> {
    encode_bambu_paint_color_str(extruder_1based, default_extruder).map(str::to_owned)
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
    let whole = stack.map(|stack| (None, stack));
    export_3mf_with_stacks(mesh, whole.as_slice(), options)
}

/// [`export_painted_3mf_detailed`] for a mesh with several sets of layers, each with the material that it belongs to.
pub fn export_3mf_with_stacks(
    mesh: &Mesh,
    stacks: &[(Option<u32>, &MaterialLayerStack)],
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
    let paint_method = options.paint_method;
    if vc == 0 || tc == 0 {
        let palette = if paint_method == ThreeMfPaintMethod::GeometryOnly {
            Vec::new()
        } else {
            vec![DEFAULT_FILAMENT_RGB]
        };
        let bytes = package_3mf_zip(model_name, &[], &[], &[], &palette, scale_to_mm, paint_method);
        return ThreeMfExportResult { bytes, filament_colors: palette, vertex_count: 0, triangle_count: 0 };
    }

    let mut positions: Vec<[f32; 3]> = if vc >= 16_384 {
        let mut out: Vec<[f32; 3]> = Vec::with_capacity(vc);
        let out_p = out.as_mut_ptr() as usize;
        crate::pool::parallel_for(vc, 4096, |start, end| unsafe {
            let dst = out_p as *mut [f32; 3];
            for v in start..end {
                dst.add(v).write([g.px[v], g.py[v], g.pz[v]]);
            }
        });
        unsafe { out.set_len(vc); }
        out
    } else {
        (0..vc).map(|v| [g.px[v], g.py[v], g.pz[v]]).collect()
    };
    let mut tris: Vec<[u32; 3]> = if tc >= 16_384 {
        let mut out: Vec<[u32; 3]> = Vec::with_capacity(tc);
        let out_p = out.as_mut_ptr() as usize;
        crate::pool::parallel_for(tc, 4096, |start, end| unsafe {
            let dst = out_p as *mut [u32; 3];
            for t in start..end {
                let tb = t * 3;
                dst.add(t).write([g.tri_indices[tb], g.tri_indices[tb + 1], g.tri_indices[tb + 2]]);
            }
        });
        unsafe { out.set_len(tc); }
        out
    } else {
        (0..tc)
            .map(|t| [g.tri_indices[t * 3], g.tri_indices[t * 3 + 1], g.tri_indices[t * 3 + 2]])
            .collect()
    };

    if paint_method == ThreeMfPaintMethod::GeometryOnly {
        let bytes = package_3mf_zip(model_name, &positions, &tris, &[], &[], scale_to_mm, paint_method);
        return ThreeMfExportResult {
            bytes,
            filament_colors: Vec::new(),
            vertex_count: positions.len(),
            triangle_count: tris.len(),
        };
    }

    let (texture_sampler, mut tri_uvs) = match PaintedColors::of(mesh, stacks) {
        Some((ts, uvs)) => (Some(ts), uvs),
        None => (None, Vec::new()),
    };

    let corner_colors = if texture_sampler.is_none() { extract_corner_colors_srgb(mesh, tc) } else { None };
    let vertex_colors = if texture_sampler.is_none() && corner_colors.is_none() {
        extract_vertex_colors_srgb(mesh, vc)
    } else {
        None
    };

    // 1. Collect area-weighted color histogram across the mesh (parallelized for mega-meshes).
    let mut palette = build_quantized_palette(
        &positions,
        &tris,
        texture_sampler.as_ref(),
        &tri_uvs,
        corner_colors.as_deref(),
        vertex_colors.as_deref(),
        max_colors,
    );
    if palette.is_empty() {
        palette.push(DEFAULT_FILAMENT_RGB);
    }

    // 2. Adaptive watertight boundary subdivision for textured painted meshes so strokes stay crisp
    //    on low-poly geometry without exploding already-sub-nozzle mega-meshes.
    if let Some(ref ts) = texture_sampler {
        if palette.len() > 1 && max_subdiv > 0 {
            let min_edge_scene = MIN_SUBDIV_EDGE_MM / scale_to_mm;
            let min_edge_sq = min_edge_scene * min_edge_scene;
            for _ in 0..max_subdiv {
                let split_count = refine_boundary_triangles(&mut positions, &mut tris, &mut tri_uvs, ts, &palette, min_edge_sq);
                if split_count == 0 {
                    break;
                }
            }
        }
    }

    // 3. Assign each final triangle to its nearest filament slot (0-based, parallelized for mega-meshes),
    //    then sort slots by total area so Slot 1 (index 0) is always the dominant base filament.
    let final_tc = tris.len();
    let mut tri_slots: Vec<usize> = Vec::with_capacity(final_tc);
    let mut slot_areas: Vec<f64> = vec![0.0; palette.len()];

    if final_tc >= 8_192 {
        let slots_ptr = tri_slots.as_mut_ptr() as usize;
        let areas_mutex = std::sync::Mutex::new(vec![0.0f64; palette.len()]);
        let pos_ref = &positions;
        let tris_ref = &tris;
        let uvs_ref = &tri_uvs;
        let ts_ref = texture_sampler.as_ref();
        let cc_ref = corner_colors.as_deref();
        let vc_ref = vertex_colors.as_deref();
        let pal_ref = &palette;
        parallel_for(final_tc, 4096, |start, end| {
            let mut local_areas = vec![0.0f64; pal_ref.len()];
            let dst = slots_ptr as *mut usize;
            for t in start..end {
                let tri = tris_ref[t];
                let area = triangle_area(pos_ref, tri).max(1e-9);
                let slot = assign_triangle_slot(t, tri, uvs_ref, ts_ref, cc_ref, vc_ref, pal_ref);
                unsafe { dst.add(t).write(slot); }
                local_areas[slot] += area;
            }
            let mut guard = areas_mutex.lock().unwrap();
            for i in 0..guard.len() {
                guard[i] += local_areas[i];
            }
        });
        unsafe { tri_slots.set_len(final_tc); }
        slot_areas = areas_mutex.into_inner().unwrap();
    } else {
        for (t, &tri) in tris.iter().enumerate() {
            let area = triangle_area(&positions, tri).max(1e-9);
            let slot = assign_triangle_slot(
                t,
                tri,
                &tri_uvs,
                texture_sampler.as_ref(),
                corner_colors.as_deref(),
                vertex_colors.as_deref(),
                &palette,
            );
            tri_slots.push(slot);
            slot_areas[slot] += area;
        }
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

    let bytes = package_3mf_zip(model_name, &positions, &tris, &tri_slots, &final_palette, scale_to_mm, paint_method);
    ThreeMfExportResult {
        bytes,
        filament_colors: final_palette,
        vertex_count: positions.len(),
        triangle_count: tris.len(),
    }
}

#[inline]
fn assign_triangle_slot(
    t: usize,
    tri: [u32; 3],
    tri_uvs: &[TriTexture],
    texture_sampler: Option<&PaintedColors<'_>>,
    corner_colors: Option<&[[u8; 3]]>,
    vertex_colors: Option<&[[u8; 3]]>,
    palette: &[[u8; 3]],
) -> usize {
    if palette.len() <= 1 {
        return 0;
    }
    if let Some(ts) = texture_sampler {
        vote_triangle_texture_slot(tri_uvs[t].uv, ts.set(tri_uvs[t]), palette)
    } else if let Some(cc) = corner_colors {
        let c = average_rgb(&[cc[t * 3], cc[t * 3 + 1], cc[t * 3 + 2]]);
        nearest_palette_slot(c, palette)
    } else if let Some(vc_col) = vertex_colors {
        let c = average_rgb(&[
            vc_col[tri[0] as usize],
            vc_col[tri[1] as usize],
            vc_col[tri[2] as usize],
        ]);
        nearest_palette_slot(c, palette)
    } else {
        0
    }
}

fn build_quantized_palette(
    positions: &[[f32; 3]],
    tris: &[[u32; 3]],
    texture_sampler: Option<&PaintedColors<'_>>,
    tri_uvs: &[TriTexture],
    corner_colors: Option<&[[u8; 3]]>,
    vertex_colors: Option<&[[u8; 3]]>,
    max_colors: usize,
) -> Vec<[u8; 3]> {
    let tc = tris.len();
    let hist = if tc >= 8_192 {
        let global_hist = std::sync::Mutex::new(DetHashMap::<[u8; 3], f64>::default());
        parallel_for(tc, 4096, |start, end| {
            let mut local: DetHashMap<[u8; 3], f64> = DetHashMap::with_capacity_and_hasher(256, Default::default());
            for t in start..end {
                accumulate_tri_color_hist(
                    t,
                    positions,
                    tris[t],
                    texture_sampler,
                    tri_uvs,
                    corner_colors,
                    vertex_colors,
                    &mut local,
                );
            }
            let mut guard = global_hist.lock().unwrap();
            for (k, w) in local {
                *guard.entry(k).or_insert(0.0) += w;
            }
        });
        global_hist.into_inner().unwrap()
    } else {
        let mut local: DetHashMap<[u8; 3], f64> = DetHashMap::with_capacity_and_hasher(256, Default::default());
        for t in 0..tc {
            accumulate_tri_color_hist(
                t,
                positions,
                tris[t],
                texture_sampler,
                tri_uvs,
                corner_colors,
                vertex_colors,
                &mut local,
            );
        }
        local
    };
    quantize_filament_histogram(hist, max_colors)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_tri_color_hist(
    t: usize,
    positions: &[[f32; 3]],
    tri: [u32; 3],
    texture_sampler: Option<&PaintedColors<'_>>,
    tri_uvs: &[TriTexture],
    corner_colors: Option<&[[u8; 3]]>,
    vertex_colors: Option<&[[u8; 3]]>,
    hist: &mut DetHashMap<[u8; 3], f64>,
) {
    let area = triangle_area(positions, tri).max(1e-9);
    if let Some(ts) = texture_sampler {
        let (uvs, ts) = (tri_uvs[t].uv, ts.set(tri_uvs[t]));
        let c0 = ts.sample_uv(bary_uv(uvs, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));
        let c1 = ts.sample_uv(bary_uv(uvs, 0.7, 0.15, 0.15));
        let c2 = ts.sample_uv(bary_uv(uvs, 0.15, 0.7, 0.15));
        let c3 = ts.sample_uv(bary_uv(uvs, 0.15, 0.15, 0.7));
        if c0 == c1 && c0 == c2 && c0 == c3 {
            *hist.entry(c0).or_insert(0.0) += area;
        } else {
            let w = area * 0.25;
            *hist.entry(c0).or_insert(0.0) += w;
            *hist.entry(c1).or_insert(0.0) += w;
            *hist.entry(c2).or_insert(0.0) += w;
            *hist.entry(c3).or_insert(0.0) += w;
        }
    } else if let Some(cc) = corner_colors {
        let (c0, c1, c2) = (cc[t * 3], cc[t * 3 + 1], cc[t * 3 + 2]);
        if c0 == c1 && c0 == c2 {
            *hist.entry(c0).or_insert(0.0) += area;
        } else {
            let w = area / 3.0;
            *hist.entry(c0).or_insert(0.0) += w;
            *hist.entry(c1).or_insert(0.0) += w;
            *hist.entry(c2).or_insert(0.0) += w;
        }
    } else if let Some(vc_col) = vertex_colors {
        let (c0, c1, c2) = (vc_col[tri[0] as usize], vc_col[tri[1] as usize], vc_col[tri[2] as usize]);
        if c0 == c1 && c0 == c2 {
            *hist.entry(c0).or_insert(0.0) += area;
        } else {
            let w = area / 3.0;
            *hist.entry(c0).or_insert(0.0) += w;
            *hist.entry(c1).or_insert(0.0) += w;
            *hist.entry(c2).or_insert(0.0) += w;
        }
    } else {
        *hist.entry(DEFAULT_FILAMENT_RGB).or_insert(0.0) += area;
    }
}

struct TextureColorSampler<'a> {
    data: &'a [[f32; 4]],
    width: u32,
    height: u32,
    width_f: f32,
    height_f: f32,
    udim_cols: u32,
    udim_rows: u32,
    tile_w: u32,
    tile_h: u32,
    tile_w_f: f32,
    tile_h_f: f32,
    srgb_lut: Option<&'static [f32; SRGB_LUT_STEPS + 1]>,
}

/// Where a triangle finds its colours.
#[derive(Clone, Copy)]
struct TriTexture {
    /// Which of [`PaintedColors::sets`].
    set: u32,
    uv: [[f32; 2]; 3],
}

/// The painted colours of a mesh.
struct PaintedColors<'a> {
    sets: Vec<TextureColorSampler<'a>>,
}

impl<'a> PaintedColors<'a> {
    fn of(mesh: &Mesh, stacks: &[(Option<u32>, &'a MaterialLayerStack)]) -> Option<(Self, Vec<TriTexture>)> {
        let mut sets: Vec<_> = stacks.iter().map(|(_, stack)| TextureColorSampler::of_stack(stack)).collect::<Option<_>>()?;
        if sets.is_empty() || !mesh.has_uvs() {
            return None;
        }
        let tc = mesh.geom.tri_count();
        let owned_uvs;
        let uvs: &[[f32; 2]] = match mesh.attrs.uv0_corner().filter(|u| u.len() == tc * 3) {
            Some(cuv) => cuv,
            None => {
                owned_uvs = mesh.extract_triangle_uvs();
                &owned_uvs
            }
        };
        let of_face = crate::dynamesh::paint::face_slots_cow(&mesh.attrs);
        let plain = sets.len() as u32;
        let set_of = |t: usize| {
            let slot = mesh.geom.tri_to_face.get(t).and_then(|&f| of_face.get(f as usize)).copied().unwrap_or(0);
            crate::slot_part::set_for(stacks, slot).map_or(plain, |set| set as u32)
        };
        let triangles: Vec<TriTexture> = if tc >= 16_384 {
            let mut out: Vec<TriTexture> = Vec::with_capacity(tc);
            let out_p = out.as_mut_ptr() as usize;
            crate::pool::parallel_for(tc, 4096, |start, end| unsafe {
                let dst = out_p as *mut TriTexture;
                for t in start..end {
                    let tb = t * 3;
                    dst.add(t).write(TriTexture { set: set_of(t), uv: [uvs[tb], uvs[tb + 1], uvs[tb + 2]] });
                }
            });
            unsafe { out.set_len(tc); }
            out
        } else {
            uvs.chunks_exact(3).enumerate().map(|(t, uv)| TriTexture { set: set_of(t), uv: [uv[0], uv[1], uv[2]] }).collect()
        };
        sets.push(TextureColorSampler::PLAIN);
        Some((Self { sets }, triangles))
    }

    fn set(&self, triangle: TriTexture) -> &TextureColorSampler<'a> {
        &self.sets[triangle.set as usize]
    }
}

impl<'a> TextureColorSampler<'a> {
    /// For materials without layers.
    const PLAIN: TextureColorSampler<'static> = TextureColorSampler {
        data: &[[DEFAULT_FILAMENT_RGB[0] as f32 / 255.0, DEFAULT_FILAMENT_RGB[1] as f32 / 255.0, DEFAULT_FILAMENT_RGB[2] as f32 / 255.0, 1.0]],
        width: 1,
        height: 1,
        width_f: 1.0,
        height_f: 1.0,
        udim_cols: 1,
        udim_rows: 1,
        tile_w: 1,
        tile_h: 1,
        tile_w_f: 1.0,
        tile_h_f: 1.0,
        srgb_lut: None,
    };

    fn of_stack(stack: &'a MaterialLayerStack) -> Option<Self> {
        if stack.width == 0 || stack.height == 0 || stack.composite.base_color.data.is_empty() {
            return None;
        }
        let udim_cols = stack.udim_cols.max(1);
        let udim_rows = stack.udim_rows.max(1);
        let tile_w = (stack.width / udim_cols).max(1);
        let tile_h = (stack.height / udim_rows).max(1);
        let srgb_lut = if matches!(stack.color_space, ColorSpace::Srgb) {
            None
        } else {
            Some(linear_to_srgb_sqrt_lut())
        };
        Some(Self {
            data: &stack.composite.base_color.data,
            width: stack.width,
            height: stack.height,
            width_f: stack.width as f32,
            height_f: stack.height as f32,
            udim_cols,
            udim_rows,
            tile_w,
            tile_h,
            tile_w_f: tile_w as f32,
            tile_h_f: tile_h as f32,
            srgb_lut,
        })
    }

    #[inline]
    fn sample_uv(&self, uv: [f32; 2]) -> [u8; 3] {
        let u_raw = if uv[0].is_finite() { uv[0] } else { 0.0 };
        let v_raw = if uv[1].is_finite() { uv[1] } else { 0.0 };
        let cols = self.udim_cols;
        let rows = self.udim_rows;
        let (px, py) = if cols == 1 && rows == 1 {
            let lu = if (0.0..=1.0).contains(&u_raw) { u_raw } else { u_raw - u_raw.floor() };
            let lv = if (0.0..=1.0).contains(&v_raw) { v_raw } else { v_raw - v_raw.floor() };
            let lx = ((lu * self.width_f) as u32).min(self.width - 1);
            let ly = ((lv * self.height_f) as u32).min(self.height - 1);
            (lx as usize, ly as usize)
        } else {
            let tile_u = (u_raw.floor() as i32).clamp(0, (cols - 1) as i32) as u32;
            let tile_v = (v_raw.floor() as i32).clamp(0, (rows - 1) as i32) as u32;
            let local_u = (u_raw - tile_u as f32).clamp(0.0, 1.0);
            let local_v = (v_raw - tile_v as f32).clamp(0.0, 1.0);
            let lx = ((local_u * self.tile_w_f) as u32).min(self.tile_w - 1);
            let ly = ((local_v * self.tile_h_f) as u32).min(self.tile_h - 1);
            (
                (tile_u * self.tile_w + lx).min(self.width - 1) as usize,
                (tile_v * self.tile_h + ly).min(self.height - 1) as usize,
            )
        };
        let c = self.data[py * self.width as usize + px];
        if let Some(lut) = self.srgb_lut {
            [
                f32_to_u8(linear_to_srgb_with_lut(c[0], lut)),
                f32_to_u8(linear_to_srgb_with_lut(c[1], lut)),
                f32_to_u8(linear_to_srgb_with_lut(c[2], lut)),
            ]
        } else {
            [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]
        }
    }
}

fn extract_corner_colors_srgb(mesh: &Mesh, tc: usize) -> Option<Vec<[u8; 3]>> {
    if let Some(cols) = mesh.corner_colors() {
        if cols.len() == tc * 3 {
            if cols.len() >= 16_384 {
                let mut out: Vec<[u8; 3]> = Vec::with_capacity(cols.len());
                let out_p = out.as_mut_ptr() as usize;
                crate::pool::parallel_for(cols.len(), 4096, |start, end| unsafe {
                    let dst = out_p as *mut [u8; 3];
                    for i in start..end {
                        let c = cols[i];
                        dst.add(i).write([f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]);
                    }
                });
                unsafe { out.set_len(cols.len()); }
                return Some(out);
            }
            return Some(cols.iter().map(|c| [f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]).collect());
        }
    }
    None
}

fn extract_vertex_colors_srgb(mesh: &Mesh, vc: usize) -> Option<Vec<[u8; 3]>> {
    if let Some(AttrColumn::Vec4(cols)) = mesh.attrs.get(AttrDomain::Vertex, semantic::COLOR0) {
        if cols.len() == vc {
            if cols.len() >= 16_384 {
                let mut out: Vec<[u8; 3]> = Vec::with_capacity(cols.len());
                let out_p = out.as_mut_ptr() as usize;
                crate::pool::parallel_for(cols.len(), 4096, |start, end| unsafe {
                    let dst = out_p as *mut [u8; 3];
                    for i in start..end {
                        let c = cols[i];
                        dst.add(i).write([f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])]);
                    }
                });
                unsafe { out.set_len(cols.len()); }
                return Some(out);
            }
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

/// Exact `512 * perceptual_dist_sq` for `u8` RGB triples (zero float casts or divisions).
#[inline]
fn perceptual_dist_sq_u8_x512(a: [u8; 3], b: [u8; 3]) -> u32 {
    let rsum = a[0] as u32 + b[0] as u32;
    let dr = a[0] as i32 - b[0] as i32;
    let dg = a[1] as i32 - b[1] as i32;
    let db = a[2] as i32 - b[2] as i32;
    (1024 + rsum) * (dr * dr) as u32 + 2048 * (dg * dg) as u32 + (1534 - rsum) * (db * db) as u32
}

#[inline]
fn nearest_palette_slot(rgb: [u8; 3], palette: &[[u8; 3]]) -> usize {
    let mut best = 0usize;
    let mut best_d = u32::MAX;
    for (i, &c) in palette.iter().enumerate() {
        let d = perceptual_dist_sq_u8_x512(rgb, c);
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn quantize_filament_histogram(hist: DetHashMap<[u8; 3], f64>, max_colors: usize) -> Vec<[u8; 3]> {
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

    // Aggregate fine 24-bit gradient shades into 5-bit RGB cells (preserving exact area-weighted mean
    // per cell) so soft-falloff painted strokes accumulate their true combined area instead of being
    // fragmented below `min_significant`, while flat filament colors stay bit-exact.
    let mut cells: DetHashMap<u16, ([f64; 3], f64)> = DetHashMap::with_capacity_and_hasher(buckets.len().min(2048), Default::default());
    for &(rgb, w) in &buckets {
        let key = (((rgb[0] as u16) >> 3) << 10) | (((rgb[1] as u16) >> 3) << 5) | ((rgb[2] as u16) >> 3);
        let entry = cells.entry(key).or_insert(([0.0; 3], 0.0));
        entry.0[0] += rgb[0] as f64 * w;
        entry.0[1] += rgb[1] as f64 * w;
        entry.0[2] += rgb[2] as f64 * w;
        entry.1 += w;
    }
    let mut cell_buckets: Vec<([f64; 3], f64)> = cells
        .into_values()
        .filter(|(_, w)| *w > 0.0)
        .map(|(s, w)| ([s[0] / w, s[1] / w, s[2] / w], w))
        .collect();
    cell_buckets.sort_by(|a, b| b.1.total_cmp(&a.1));

    // 2. Deterministic farthest-point seeding (weighted slightly by log-area so tiny specks don't dominate,
    //    while vivid painted accents like eyes, runes, or soft brush strokes are guaranteed a filament slot).
    let mut centers: Vec<[f64; 3]> = Vec::with_capacity(max_colors);
    centers.push(cell_buckets[0].0);

    let total_weight: f64 = cell_buckets.iter().map(|b| b.1).sum::<f64>().max(1e-12);
    let min_significant = total_weight * 1e-4;
    let mut seed_candidates: Vec<([f64; 3], f64, f64)> = cell_buckets
        .iter()
        .filter(|&&(_, w)| w >= min_significant)
        .map(|&(p, w)| (p, 1.0 + (w / min_significant).ln().max(0.0), f64::INFINITY))
        .collect();

    while centers.len() < max_colors {
        let last_center = *centers.last().unwrap();
        let mut best_score = 0.0f64;
        let mut best_rgb: Option<[f64; 3]> = None;
        for &mut (p, log_bonus, ref mut min_d) in &mut seed_candidates {
            let d = perceptual_dist_sq(p, last_center);
            if d < *min_d {
                *min_d = d;
            }
            if *min_d < NEAR_DUP_DIST_SQ * 4.0 {
                continue;
            }
            let score = *min_d * log_bonus;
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

    // 3. Weighted k-means refinement until convergence (bounded to prevent tie-break cycling).
    let k = centers.len();
    let mut assign = vec![usize::MAX; cell_buckets.len()];
    for _ in 0..MAX_KMEANS_ITERS {
        let mut changed = false;
        let mut sum_rgb = vec![[0.0f64; 3]; k];
        let mut sum_w = vec![0.0f64; k];

        for (i, &(p, w)) in cell_buckets.iter().enumerate() {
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

#[inline]
fn max_tri_edge_len_sq(positions: &[[f32; 3]], tri: [u32; 3]) -> f32 {
    let a = positions[tri[0] as usize];
    let b = positions[tri[1] as usize];
    let c = positions[tri[2] as usize];
    let (dx0, dy0, dz0) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let (dx1, dy1, dz1) = (c[0] - b[0], c[1] - b[1], c[2] - b[2]);
    let (dx2, dy2, dz2) = (a[0] - c[0], a[1] - c[1], a[2] - c[2]);
    let d0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
    let d1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
    let d2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2;
    d0.max(d1).max(d2)
}

/// Watertight red-green edge-midpoint subdivision along UV color transitions.
/// Triangles whose longest 3D edge is already below `min_edge_sq` (sub-nozzle scale) are skipped
/// to prevent dense high-poly meshes from exploding into microscopic slivers.
/// Returns the number of newly created triangles.
fn refine_boundary_triangles(
    positions: &mut Vec<[f32; 3]>,
    tris: &mut Vec<[u32; 3]>,
    tri_uvs: &mut Vec<TriTexture>,
    painted: &PaintedColors<'_>,
    palette: &[[u8; 3]],
    min_edge_sq: f32,
) -> usize {
    let is_boundary_tri = |t: usize| -> bool {
        let tri = tris[t];
        if max_tri_edge_len_sq(positions, tri) <= min_edge_sq {
            return false;
        }
        let (uvs, ts) = (tri_uvs[t].uv, painted.set(tri_uvs[t]));
        let rgb0 = ts.sample_uv(bary_uv(uvs, 0.85, 0.075, 0.075));
        let s0 = nearest_palette_slot(rgb0, palette);
        const REST_BARYS: [(f32, f32, f32); 6] = [
            (0.075, 0.85, 0.075),
            (0.075, 0.075, 0.85),
            (0.45, 0.45, 0.10),
            (0.10, 0.45, 0.45),
            (0.45, 0.10, 0.45),
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        ];
        for &(a, b, c) in &REST_BARYS {
            let rgb = ts.sample_uv(bary_uv(uvs, a, b, c));
            if rgb != rgb0 && nearest_palette_slot(rgb, palette) != s0 {
                return true;
            }
        }
        false
    };

    // Mark edges that cross a quantized filament boundary (parallelized across cores on dense meshes).
    let tc = tris.len();
    let mut boundary_flags = vec![0u8; tc];
    if tc >= 8_192 {
        let flags_ptr = boundary_flags.as_mut_ptr() as usize;
        parallel_for(tc, 2048, |t0, t1| unsafe {
            let dst = flags_ptr as *mut u8;
            for t in t0..t1 {
                if is_boundary_tri(t) {
                    *dst.add(t) = 1;
                }
            }
        });
    } else {
        for t in 0..tc {
            if is_boundary_tri(t) {
                boundary_flags[t] = 1;
            }
        }
    }

    let boundary_count: usize = boundary_flags.iter().map(|&f| f as usize).sum();
    if boundary_count == 0 {
        return 0;
    }
    let mut edge_midpoints: DetHashMap<u64, u32> =
        DetHashMap::with_capacity_and_hasher(boundary_count * 2, Default::default());
    let orig_vc = positions.len();
    let mut vert_has_split = vec![0u8; orig_vc];

    for (t, tri) in tris.iter().enumerate() {
        if boundary_flags[t] == 0 {
            continue;
        }
        let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in edges {
            vert_has_split[a as usize] = 1;
            vert_has_split[b as usize] = 1;
            let key = if a < b { ((a as u64) << 32) | b as u64 } else { ((b as u64) << 32) | a as u64 };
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
    let est = orig_count + edge_midpoints.len() * 2;
    let mut new_tris = Vec::with_capacity(est);
    let mut new_tri_uvs: Vec<TriTexture> = Vec::with_capacity(est);

    let lookup_mid = |a: u32, b: u32| -> Option<u32> {
        let key = if a < b { ((a as u64) << 32) | b as u64 } else { ((b as u64) << 32) | a as u64 };
        edge_midpoints.get(&key).copied()
    };

    for (t, &tri) in tris.iter().enumerate() {
        let TriTexture { set, uv } = tri_uvs[t];
        let v0s = vert_has_split[tri[0] as usize];
        let v1s = vert_has_split[tri[1] as usize];
        let v2s = vert_has_split[tri[2] as usize];
        if (v0s | v1s | v2s) == 0 {
            new_tris.push(tri);
            new_tri_uvs.push(TriTexture { set, uv });
            continue;
        }
        let m01 = if (v0s & v1s) != 0 { lookup_mid(tri[0], tri[1]) } else { None };
        let m12 = if (v1s & v2s) != 0 { lookup_mid(tri[1], tri[2]) } else { None };
        let m20 = if (v2s & v0s) != 0 { lookup_mid(tri[2], tri[0]) } else { None };

        match (m01, m12, m20) {
            (None, None, None) => {
                new_tris.push(tri);
                new_tri_uvs.push(TriTexture { set, uv });
            }
            (Some(a), Some(b), Some(c)) => {
                let u01 = mid_uv(uv[0], uv[1]);
                let u12 = mid_uv(uv[1], uv[2]);
                let u20 = mid_uv(uv[2], uv[0]);
                new_tris.push([tri[0], a, c]);
                new_tri_uvs.push(TriTexture { set, uv: [uv[0], u01, u20] });
                new_tris.push([a, tri[1], b]);
                new_tri_uvs.push(TriTexture { set, uv: [u01, uv[1], u12] });
                new_tris.push([c, b, tri[2]]);
                new_tri_uvs.push(TriTexture { set, uv: [u20, u12, uv[2]] });
                new_tris.push([a, b, c]);
                new_tri_uvs.push(TriTexture { set, uv: [u01, u12, u20] });
            }
            // Rotate triangle so single split edge is (v0, v1)
            (Some(m), None, None) => push_split_1(&mut new_tris, &mut new_tri_uvs, set, tri, uv, m),
            (None, Some(m), None) => push_split_1(
                &mut new_tris,
                &mut new_tri_uvs,
                set,
                [tri[1], tri[2], tri[0]],
                [uv[1], uv[2], uv[0]],
                m,
            ),
            (None, None, Some(m)) => push_split_1(
                &mut new_tris,
                &mut new_tri_uvs,
                set,
                [tri[2], tri[0], tri[1]],
                [uv[2], uv[0], uv[1]],
                m,
            ),
            // Rotate triangle so the two split edges are (v0, v1) and (v2, v0)
            (Some(a), None, Some(c)) => push_split_2(&mut new_tris, &mut new_tri_uvs, set, tri, uv, a, c),
            (Some(a), Some(b), None) => push_split_2(
                &mut new_tris,
                &mut new_tri_uvs,
                set,
                [tri[1], tri[2], tri[0]],
                [uv[1], uv[2], uv[0]],
                b,
                a,
            ),
            (None, Some(b), Some(c)) => push_split_2(
                &mut new_tris,
                &mut new_tri_uvs,
                set,
                [tri[2], tri[0], tri[1]],
                [uv[2], uv[0], uv[1]],
                c,
                b,
            ),
        }
    }

    let added = new_tris.len().saturating_sub(orig_count);
    *tris = new_tris;
    *tri_uvs = new_tri_uvs;
    added
}

fn push_split_1(
    out_tris: &mut Vec<[u32; 3]>,
    out_uvs: &mut Vec<TriTexture>,
    set: u32,
    tri: [u32; 3],
    uv: [[f32; 2]; 3],
    m01: u32,
) {
    let u01 = mid_uv(uv[0], uv[1]);
    out_tris.push([tri[0], m01, tri[2]]);
    out_uvs.push(TriTexture { set, uv: [uv[0], u01, uv[2]] });
    out_tris.push([m01, tri[1], tri[2]]);
    out_uvs.push(TriTexture { set, uv: [u01, uv[1], uv[2]] });
}

fn push_split_2(
    out_tris: &mut Vec<[u32; 3]>,
    out_uvs: &mut Vec<TriTexture>,
    set: u32,
    tri: [u32; 3],
    uv: [[f32; 2]; 3],
    m01: u32,
    m20: u32,
) {
    let u01 = mid_uv(uv[0], uv[1]);
    let u20 = mid_uv(uv[2], uv[0]);
    out_tris.push([tri[0], m01, m20]);
    out_uvs.push(TriTexture { set, uv: [uv[0], u01, u20] });
    out_tris.push([m01, tri[1], tri[2]]);
    out_uvs.push(TriTexture { set, uv: [u01, uv[1], uv[2]] });
    out_tris.push([m01, tri[2], m20]);
    out_uvs.push(TriTexture { set, uv: [u01, uv[2], u20] });
}

fn vote_triangle_texture_slot(uvs: [[f32; 2]; 3], ts: &TextureColorSampler<'_>, palette: &[[u8; 3]]) -> usize {
    const REST_BARYS: [(f32, f32, f32); 6] = [
        (0.7, 0.15, 0.15),
        (0.15, 0.7, 0.15),
        (0.15, 0.15, 0.7),
        (0.45, 0.45, 0.10),
        (0.10, 0.45, 0.45),
        (0.45, 0.10, 0.45),
    ];
    let mut votes = [0u32; MAX_AMS_SLOTS as usize];
    let rgb0 = ts.sample_uv(bary_uv(uvs, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0));
    let slot0 = nearest_palette_slot(rgb0, palette);
    votes[slot0] = 3;
    for &(a, b, c) in &REST_BARYS {
        let rgb = ts.sample_uv(bary_uv(uvs, a, b, c));
        let slot = if rgb == rgb0 { slot0 } else { nearest_palette_slot(rgb, palette) };
        votes[slot] += 1;
        // Total weight is 9, so 5 votes guarantees an unbeatable strict majority.
        if votes[slot] >= 5 {
            return slot;
        }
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
    paint_method: ThreeMfPaintMethod,
) -> Vec<u8> {
    let escaped_name = xml_escape(model_name);
    let (item_tx, item_ty, item_tz) = compute_plate_placement_mm(positions, scale_to_mm);
    let content_types = build_content_types_xml(paint_method);
    let root_rels = build_root_rels_xml();

    match paint_method {
        ThreeMfPaintMethod::GeometryOnly | ThreeMfPaintMethod::StandardMaterials => {
            let include_materials = paint_method == ThreeMfPaintMethod::StandardMaterials;
            let (head, mid, tail) = build_standard_model_shell(
                &escaped_name,
                palette,
                include_materials,
                item_tx,
                item_ty,
                item_tz,
            );
            let vert_chunks = format_vertices_chunks_parallel(positions, scale_to_mm);
            let tri_chunks = format_triangles_chunks_parallel(tris, tri_slots, include_materials, false);
            let model_len: usize = head.len()
                + vert_chunks.iter().map(String::len).sum::<usize>()
                + mid.len()
                + tri_chunks.iter().map(String::len).sum::<usize>()
                + tail.len();
            let mut zip = ZipWriter::with_capacity(content_types.len() + root_rels.len() + model_len + 2048);
            zip.add_stored("[Content_Types].xml", content_types.as_bytes());
            zip.add_stored("_rels/.rels", root_rels.as_bytes());
            let mut parts: Vec<&[u8]> = Vec::with_capacity(3 + vert_chunks.len() + tri_chunks.len());
            parts.push(head.as_bytes());
            for c in &vert_chunks {
                parts.push(c.as_bytes());
            }
            parts.push(mid.as_bytes());
            for c in &tri_chunks {
                parts.push(c.as_bytes());
            }
            parts.push(tail.as_bytes());
            zip.add_stored_parts("3D/3dmodel.model", &parts);
            zip.finish()
        }
        ThreeMfPaintMethod::BambuPaint => {
            let model_rels = build_model_rels_xml();
            let (obj_head, obj_mid, obj_tail) = build_object_model_shell(palette);
            let vert_chunks = format_vertices_chunks_parallel(positions, scale_to_mm);
            let tri_chunks = format_triangles_chunks_parallel(tris, tri_slots, true, true);
            let object_len: usize = obj_head.len()
                + vert_chunks.iter().map(String::len).sum::<usize>()
                + obj_mid.len()
                + tri_chunks.iter().map(String::len).sum::<usize>()
                + obj_tail.len();
            let root_model = build_root_model_xml(&escaped_name, item_tx, item_ty, item_tz);
            let model_settings = build_model_settings_xml(&escaped_name, tris.len());
            let project_settings = build_project_settings_json(palette);
            let slice_info = build_slice_info_xml();

            let mut zip = ZipWriter::with_capacity(
                content_types.len()
                    + root_rels.len()
                    + model_rels.len()
                    + object_len
                    + root_model.len()
                    + model_settings.len()
                    + project_settings.len()
                    + slice_info.len()
                    + 4096,
            );
            zip.add_stored("[Content_Types].xml", content_types.as_bytes());
            zip.add_stored("_rels/.rels", root_rels.as_bytes());
            zip.add_stored("3D/_rels/3dmodel.model.rels", model_rels.as_bytes());
            let mut parts: Vec<&[u8]> = Vec::with_capacity(3 + vert_chunks.len() + tri_chunks.len());
            parts.push(obj_head.as_bytes());
            for c in &vert_chunks {
                parts.push(c.as_bytes());
            }
            parts.push(obj_mid.as_bytes());
            for c in &tri_chunks {
                parts.push(c.as_bytes());
            }
            parts.push(obj_tail.as_bytes());
            zip.add_stored_parts("3D/Objects/object_1.model", &parts);
            zip.add_stored("3D/3dmodel.model", root_model.as_bytes());
            zip.add_stored("Metadata/model_settings.config", model_settings.as_bytes());
            zip.add_stored("Metadata/project_settings.config", project_settings.as_bytes());
            zip.add_stored("Metadata/slice_info.config", slice_info.as_bytes());
            zip.finish()
        }
    }
}

/// Centers the Z-up millimeter bounding box on a 256×256 mm build plate with its bottom resting at `z = 0`.
fn compute_plate_placement_mm(positions: &[[f32; 3]], scale_to_mm: f32) -> (f32, f32, f32) {
    if positions.is_empty() {
        return (BAMBU_PLATE_CENTER_MM, BAMBU_PLATE_CENTER_MM, 0.0);
    }
    let (min_x, max_x, min_y, max_y, min_z) = if positions.len() >= 16_384 {
        let bounds = std::sync::Mutex::new((f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY));
        parallel_for(positions.len(), 8192, |start, end| {
            let (mut lx0, mut lx1) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut ly0, mut ly1) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut lz0 = f32::INFINITY;
            for p in &positions[start..end] {
                let x = p[0] * scale_to_mm;
                let y = -p[2] * scale_to_mm;
                let z = p[1] * scale_to_mm;
                if x < lx0 { lx0 = x; }
                if x > lx1 { lx1 = x; }
                if y < ly0 { ly0 = y; }
                if y > ly1 { ly1 = y; }
                if z < lz0 { lz0 = z; }
            }
            let mut g = bounds.lock().unwrap();
            if lx0 < g.0 { g.0 = lx0; }
            if lx1 > g.1 { g.1 = lx1; }
            if ly0 < g.2 { g.2 = ly0; }
            if ly1 > g.3 { g.3 = ly1; }
            if lz0 < g.4 { g.4 = lz0; }
        });
        bounds.into_inner().unwrap()
    } else {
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
        (min_x, max_x, min_y, max_y, min_z)
    };
    (
        BAMBU_PLATE_CENTER_MM - 0.5 * (min_x + max_x),
        BAMBU_PLATE_CENTER_MM - 0.5 * (min_y + max_y),
        -min_z,
    )
}

fn build_content_types_xml(paint_method: ThreeMfPaintMethod) -> String {
    if paint_method == ThreeMfPaintMethod::BambuPaint {
        String::from(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
               <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
               <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n\
               <Default Extension=\"config\" ContentType=\"text/xml\"/>\n\
             </Types>\n",
        )
    } else {
        String::from(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
               <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
               <Default Extension=\"model\" ContentType=\"application/vnd.ms-package.3dmanufacturing-3dmodel+xml\"/>\n\
             </Types>\n",
        )
    }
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

#[inline]
fn push_u32(out: &mut String, mut n: u32) {
    let mut buf = [0u8; 10];
    let mut i = 10usize;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    // SAFETY: `buf[i..]` contains only ASCII digits.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
}

#[inline]
fn push_f32_5(out: &mut String, v: f32) {
    if v.is_finite() && v.abs() < 1e9 {
        let scaled = (v as f64 * 100_000.0).round_ties_even() as i64;
        if scaled < 0 || (scaled == 0 && v.is_sign_negative()) {
            out.push('-');
        }
        let abs_s = scaled.unsigned_abs();
        let whole = abs_s / 100_000;
        let frac = (abs_s % 100_000) as u32;
        if whole <= u32::MAX as u64 {
            push_u32(out, whole as u32);
        } else {
            let _ = write!(out, "{whole}");
        }
        let mut fbuf = [b'.', b'0', b'0', b'0', b'0', b'0'];
        let mut rem = frac;
        fbuf[5] = b'0' + (rem % 10) as u8;
        rem /= 10;
        fbuf[4] = b'0' + (rem % 10) as u8;
        rem /= 10;
        fbuf[3] = b'0' + (rem % 10) as u8;
        rem /= 10;
        fbuf[2] = b'0' + (rem % 10) as u8;
        rem /= 10;
        fbuf[1] = b'0' + (rem % 10) as u8;
        // SAFETY: `fbuf` contains only ASCII '.' and digits.
        out.push_str(unsafe { std::str::from_utf8_unchecked(&fbuf) });
    } else {
        let _ = write!(out, "{v:.5}");
    }
}

fn format_vertices_chunks_parallel(positions: &[[f32; 3]], scale_to_mm: f32) -> Vec<String> {
    let n = positions.len();
    if n < 8_192 {
        let mut s = String::with_capacity(n * 48);
        write_vertex_chunk(&mut s, positions, scale_to_mm);
        return vec![s];
    }
    let chunk_size = (n / 16).max(4_096);
    let num_chunks = n.div_ceil(chunk_size);
    let mut chunks: Vec<String> = vec![String::new(); num_chunks];
    let chunks_ptr = chunks.as_mut_ptr() as usize;
    parallel_for(num_chunks, 1, |c0, c1| unsafe {
        let dst = chunks_ptr as *mut String;
        for ci in c0..c1 {
            let beg = ci * chunk_size;
            let end = (beg + chunk_size).min(n);
            let mut buf = String::with_capacity((end - beg) * 48);
            write_vertex_chunk(&mut buf, &positions[beg..end], scale_to_mm);
            *dst.add(ci) = buf;
        }
    });
    chunks
}

#[inline]
fn write_vertex_chunk(out: &mut String, positions: &[[f32; 3]], scale_to_mm: f32) {
    // Exact inverse of ThreeMfImporter Y-up transform: (x, y, z)_Y-up -> (x, -z, y)_Z-up in mm.
    for p in positions {
        out.push_str("     <vertex x=\"");
        push_f32_5(out, p[0] * scale_to_mm);
        out.push_str("\" y=\"");
        push_f32_5(out, -p[2] * scale_to_mm);
        out.push_str("\" z=\"");
        push_f32_5(out, p[1] * scale_to_mm);
        out.push_str("\"/>\n");
    }
}

fn format_triangles_chunks_parallel(
    tris: &[[u32; 3]],
    tri_slots: &[usize],
    include_material: bool,
    include_bambu_paint: bool,
) -> Vec<String> {
    let n = tris.len();
    let per_tri = if include_bambu_paint { 64 } else if include_material { 52 } else { 38 };
    if n < 8_192 {
        let mut s = String::with_capacity(n * per_tri);
        write_triangle_chunk(&mut s, tris, tri_slots, 0, include_material, include_bambu_paint);
        return vec![s];
    }
    let chunk_size = (n / 16).max(4_096);
    let num_chunks = n.div_ceil(chunk_size);
    let mut chunks: Vec<String> = vec![String::new(); num_chunks];
    let chunks_ptr = chunks.as_mut_ptr() as usize;
    parallel_for(num_chunks, 1, |c0, c1| unsafe {
        let dst = chunks_ptr as *mut String;
        for ci in c0..c1 {
            let beg = ci * chunk_size;
            let end = (beg + chunk_size).min(n);
            let mut buf = String::with_capacity((end - beg) * per_tri);
            write_triangle_chunk(&mut buf, &tris[beg..end], tri_slots, beg, include_material, include_bambu_paint);
            *dst.add(ci) = buf;
        }
    });
    chunks
}

#[inline]
fn write_triangle_chunk(
    out: &mut String,
    tris: &[[u32; 3]],
    tri_slots: &[usize],
    base_idx: usize,
    include_material: bool,
    include_bambu_paint: bool,
) {
    if !include_material {
        for tri in tris {
            out.push_str("     <triangle v1=\"");
            push_u32(out, tri[0]);
            out.push_str("\" v2=\"");
            push_u32(out, tri[1]);
            out.push_str("\" v3=\"");
            push_u32(out, tri[2]);
            out.push_str("\"/>\n");
        }
        return;
    }
    if !include_bambu_paint {
        for (i, tri) in tris.iter().enumerate() {
            let slot0 = tri_slots.get(base_idx + i).copied().unwrap_or(0) as u32;
            out.push_str("     <triangle v1=\"");
            push_u32(out, tri[0]);
            out.push_str("\" v2=\"");
            push_u32(out, tri[1]);
            out.push_str("\" v3=\"");
            push_u32(out, tri[2]);
            out.push_str("\" pid=\"1\" p1=\"");
            push_u32(out, slot0);
            out.push_str("\"/>\n");
        }
        return;
    }
    for (i, tri) in tris.iter().enumerate() {
        let slot0 = tri_slots.get(base_idx + i).copied().unwrap_or(0) as u32;
        out.push_str("     <triangle v1=\"");
        push_u32(out, tri[0]);
        out.push_str("\" v2=\"");
        push_u32(out, tri[1]);
        out.push_str("\" v3=\"");
        push_u32(out, tri[2]);
        out.push_str("\" pid=\"1\" p1=\"");
        push_u32(out, slot0);
        if let Some(paint_hex) = encode_bambu_paint_color_str(slot0 + 1, 1) {
            out.push_str("\" paint_color=\"");
            out.push_str(paint_hex);
        }
        out.push_str("\"/>\n");
    }
}

fn build_standard_model_shell(
    escaped_name: &str,
    palette: &[[u8; 3]],
    include_materials: bool,
    tx: f32,
    ty: f32,
    tz: f32,
) -> (String, &'static str, String) {
    let mut head = String::with_capacity(1024);
    if include_materials {
        head.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <model unit=\"millimeter\" xml:lang=\"en-US\" \
             xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\" \
             xmlns:m=\"http://schemas.microsoft.com/3dmanufacturing/material/2015/02\">\n",
        );
    } else {
        head.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <model unit=\"millimeter\" xml:lang=\"en-US\" \
             xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\n",
        );
    }
    let _ = writeln!(head, " <metadata name=\"Title\">{escaped_name}</metadata>");
    head.push_str(" <resources>\n");
    if include_materials {
        head.push_str("  <m:colorgroup id=\"1\">\n");
        for c in palette {
            let _ = writeln!(head, "   <m:color color=\"#{:02X}{:02X}{:02X}FF\"/>", c[0], c[1], c[2]);
        }
        head.push_str("  </m:colorgroup>\n");
    }
    let _ = writeln!(head, "  <object id=\"2\" name=\"{escaped_name}\" type=\"model\">");
    head.push_str("   <mesh>\n    <vertices>\n");
    let tail = format!(
        "    </triangles>\n\
         \x20\x20\x20</mesh>\n\
         \x20\x20</object>\n\
         \x20</resources>\n\
         \x20<build>\n\
         \x20\x20<item objectid=\"2\" transform=\"1 0 0 0 1 0 0 0 1 {tx:.5} {ty:.5} {tz:.5}\"/>\n\
         \x20</build>\n\
         </model>\n"
    );
    (head, "    </vertices>\n    <triangles>\n", tail)
}

fn build_object_model_shell(palette: &[[u8; 3]]) -> (String, &'static str, &'static str) {
    let mut head = String::with_capacity(1024);
    head.push_str(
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
        let _ = writeln!(head, "   <m:color color=\"#{:02X}{:02X}{:02X}FF\"/>", c[0], c[1], c[2]);
    }
    head.push_str(
        "  </m:colorgroup>\n\
         \x20\x20<object id=\"1\" p:UUID=\"00000001-0000-0000-0000-000000000001\" type=\"model\">\n\
         \x20\x20\x20<mesh>\n\
         \x20\x20\x20\x20<vertices>\n",
    );
    (
        head,
        "    </vertices>\n    <triangles>\n",
        "    </triangles>\n\
         \x20\x20\x20</mesh>\n\
         \x20\x20</object>\n\
         \x20</resources>\n\
         \x20<build/>\n\
         </model>\n",
    )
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
    fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap.max(16_384)), entries: Vec::with_capacity(8) }
    }

    fn add_stored(&mut self, name: &str, data: &[u8]) {
        self.add_stored_parts(name, &[data]);
    }

    fn add_stored_parts(&mut self, name: &str, parts: &[&[u8]]) {
        let name_bytes = name.as_bytes();
        let total_size: usize = parts.iter().map(|p| p.len()).sum();
        let crc = if parts.len() > 2 && total_size >= 262_144 {
            let mut part_crcs = vec![0u32; parts.len()];
            let crcs_ptr = part_crcs.as_mut_ptr() as usize;
            parallel_for(parts.len(), 1, |p0, p1| unsafe {
                let dst = crcs_ptr as *mut u32;
                for i in p0..p1 {
                    *dst.add(i) = !crc32_ieee_update(0xFFFF_FFFF, parts[i]);
                }
            });
            let mut combined = part_crcs[0];
            for i in 1..parts.len() {
                combined = crc32_combine(combined, part_crcs[i], parts[i].len());
            }
            combined
        } else {
            let mut crc_state = 0xFFFF_FFFFu32;
            for &part in parts {
                crc_state = crc32_ieee_update(crc_state, part);
            }
            !crc_state
        };
        let size = total_size as u32;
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
        if parts.len() > 2 && total_size >= 262_144 {
            let mut offsets = Vec::with_capacity(parts.len());
            let mut cursor = self.buf.len();
            for &part in parts {
                offsets.push(cursor);
                cursor += part.len();
            }
            self.buf.reserve(total_size);
            let dst_base = self.buf.as_mut_ptr() as usize;
            parallel_for(parts.len(), 1, |p0, p1| unsafe {
                let base = dst_base as *mut u8;
                for i in p0..p1 {
                    let src = parts[i];
                    if !src.is_empty() {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(offsets[i]), src.len());
                    }
                }
            });
            unsafe { self.buf.set_len(cursor); }
        } else {
            self.buf.reserve(total_size);
            for &part in parts {
                self.buf.extend_from_slice(part);
            }
        }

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

#[cfg(test)]
fn crc32_ieee(data: &[u8]) -> u32 {
    !crc32_ieee_update(0xFFFF_FFFF, data)
}

fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    static TABLES: OnceLock<[[u32; 256]; 8]> = OnceLock::new();
    let t = TABLES.get_or_init(|| {
        let mut tables = [[0u32; 256]; 8];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
            }
            tables[0][i] = c;
        }
        for i in 0..256 {
            let mut c = tables[0][i];
            for k in 1..8 {
                c = tables[0][(c & 0xFF) as usize] ^ (c >> 8);
                tables[k][i] = c;
            }
        }
        tables
    });
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[inline]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[inline]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

/// Combines finalized IEEE 802.3 CRC32 values `crc1 = crc(A)` and `crc2 = crc(B)` into `crc(A || B)`.
fn crc32_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = 0xEDB8_8320;
    let mut row = 1u32;
    for n in 1..32 {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);
    loop {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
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
            paint_method: ThreeMfPaintMethod::BambuPaint,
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

    fn read_zip_entries_any(zip: &[u8]) -> HashMap<String, Vec<u8>> {
        let mut out = HashMap::new();
        // Find End of Central Directory (PK\x05\x06) scanning backwards.
        let mut eocd = None;
        let min_off = zip.len().saturating_sub(65557);
        for i in (min_off..=zip.len().saturating_sub(22)).rev() {
            if &zip[i..i + 4] == b"PK\x05\x06" {
                eocd = Some(i);
                break;
            }
        }
        let eocd = eocd.expect("EOCD signature not found");
        let entry_count = u16::from_le_bytes([zip[eocd + 10], zip[eocd + 11]]) as usize;
        let cd_offset = u32::from_le_bytes([zip[eocd + 16], zip[eocd + 17], zip[eocd + 18], zip[eocd + 19]]) as usize;
        let mut pos = cd_offset;
        for _ in 0..entry_count {
            assert_eq!(&zip[pos..pos + 4], b"PK\x01\x02", "CD header");
            let method = u16::from_le_bytes([zip[pos + 10], zip[pos + 11]]);
            let comp_size = u32::from_le_bytes([zip[pos + 20], zip[pos + 21], zip[pos + 22], zip[pos + 23]]) as usize;
            let name_len = u16::from_le_bytes([zip[pos + 28], zip[pos + 29]]) as usize;
            let extra_len = u16::from_le_bytes([zip[pos + 30], zip[pos + 31]]) as usize;
            let comment_len = u16::from_le_bytes([zip[pos + 32], zip[pos + 33]]) as usize;
            let local_off = u32::from_le_bytes([zip[pos + 42], zip[pos + 43], zip[pos + 44], zip[pos + 45]]) as usize;
            let name = std::str::from_utf8(&zip[pos + 46..pos + 46 + name_len]).unwrap().to_string();
            pos += 46 + name_len + extra_len + comment_len;

            assert_eq!(&zip[local_off..local_off + 4], b"PK\x03\x04", "local header");
            let lh_name = u16::from_le_bytes([zip[local_off + 26], zip[local_off + 27]]) as usize;
            let lh_extra = u16::from_le_bytes([zip[local_off + 28], zip[local_off + 29]]) as usize;
            let data_start = local_off + 30 + lh_name + lh_extra;
            let raw = &zip[data_start..data_start + comp_size];
            let data = if method == 0 {
                raw.to_vec()
            } else if method == 8 {
                let mut wrapped = Vec::with_capacity(raw.len() + 6);
                wrapped.extend_from_slice(&[0x78, 0x01]);
                wrapped.extend_from_slice(raw);
                wrapped.extend_from_slice(&[0, 0, 0, 0]);
                crate::image_io::zlib_decode(&wrapped).expect("inflate zip entry")
            } else {
                continue;
            };
            out.insert(name, data);
        }
        out
    }

    fn decode_bambu_paint_color_extruder(hex: &str, default_ext: usize) -> usize {
        fn nib(b: u8) -> i32 {
            match b {
                b'0'..=b'9' => (b - b'0') as i32,
                b'A'..=b'F' => (b - b'A' + 10) as i32,
                b'a'..=b'f' => (b - b'a' + 10) as i32,
                _ => -1,
            }
        }
        let bytes = hex.as_bytes();
        if bytes.is_empty() { return default_ext; }
        let root = nib(bytes[bytes.len() - 1]);
        if root < 0 { return default_ext; }
        if (root & 3) == 0 {
            let state = (root >> 2) & 3;
            return match state {
                0 => default_ext,
                1 | 2 => state as usize,
                3 => {
                    if bytes.len() >= 2 {
                        let e = nib(bytes[bytes.len() - 2]);
                        if e >= 0 { (e as usize) + 3 } else { default_ext }
                    } else { default_ext }
                }
                _ => default_ext,
            };
        }
        fn accum(bytes: &[u8], cursor: &mut isize, def: usize, counts: &mut [u32; 32], depth: u32) {
            if *cursor < 0 || depth > 24 { return; }
            let n = nib(bytes[*cursor as usize]);
            *cursor -= 1;
            if n < 0 { return; }
            let split = n & 3;
            if split == 0 {
                let st = (n >> 2) & 3;
                let ext = if st == 3 && *cursor >= 0 {
                    let e = nib(bytes[*cursor as usize]);
                    *cursor -= 1;
                    if e >= 0 { (e as usize) + 3 } else { def }
                } else if st == 1 || st == 2 {
                    st as usize
                } else {
                    def
                };
                if ext < counts.len() { counts[ext] += 1; }
                return;
            }
            for _ in 0..(split + 1) {
                accum(bytes, cursor, def, counts, depth + 1);
            }
        }
        let mut counts = [0u32; 32];
        let mut cursor = (bytes.len() as isize) - 1;
        accum(bytes, &mut cursor, default_ext, &mut counts, 0);
        let mut best = default_ext;
        let mut best_c = 0;
        for (slot, &c) in counts.iter().enumerate().skip(1) {
            if c > best_c { best_c = c; best = slot; }
        }
        best
    }

    fn parse_3mf_fast(bytes: &[u8]) -> (Mesh, Vec<[u8; 3]>, Vec<[u8; 3]>) {
        let entries = read_zip_entries_any(bytes);
        // Parse filament_colour from Metadata/project_settings.config
        let mut filaments: Vec<[u8; 3]> = Vec::new();
        if let Some(ps_bytes) = entries.get("Metadata/project_settings.config") {
            let ps = std::str::from_utf8(ps_bytes).unwrap();
            if let Some(p) = ps.find("\"filament_colour\"") {
                let rest = &ps[p..];
                if let (Some(lb), Some(rb)) = (rest.find('['), rest.find(']')) {
                    for part in rest[lb + 1..rb].split('#').skip(1) {
                        if part.len() >= 6 {
                            if let (Ok(r), Ok(g), Ok(b)) = (
                                u8::from_str_radix(&part[0..2], 16),
                                u8::from_str_radix(&part[2..4], 16),
                                u8::from_str_radix(&part[4..6], 16),
                            ) {
                                filaments.push([r, g, b]);
                            }
                        }
                    }
                }
            }
        }
        // Find the object .model with <vertices>
        let obj_bytes = entries
            .iter()
            .filter(|(k, _)| k.to_ascii_lowercase().ends_with(".model"))
            .max_by_key(|(_, v)| v.len())
            .expect("model xml")
            .1;
        let xml = std::str::from_utf8(obj_bytes).unwrap();

        let mut colorgroup: Vec<[u8; 3]> = Vec::new();
        let mut positions: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut tri_colors: Vec<[u8; 3]> = Vec::new();

        fn attr_val<'a>(line: &'a str, key: &str) -> Option<&'a str> {
            let p = line.find(key)?;
            let rest = &line[p + key.len()..];
            let end = rest.find('"')?;
            Some(&rest[..end])
        }

        for line in xml.lines() {
            let l = line.trim();
            if l.starts_with("<m:color ") || l.starts_with("<color ") {
                if let Some(hex) = attr_val(l, "color=\"") {
                    let h = hex.trim_start_matches('#');
                    if h.len() >= 6 {
                        if let (Ok(r), Ok(g), Ok(b)) = (
                            u8::from_str_radix(&h[0..2], 16),
                            u8::from_str_radix(&h[2..4], 16),
                            u8::from_str_radix(&h[4..6], 16),
                        ) {
                            colorgroup.push([r, g, b]);
                        }
                    }
                }
            } else if l.starts_with("<vertex ") {
                let x: f32 = attr_val(l, "x=\"").unwrap().parse().unwrap();
                let y: f32 = attr_val(l, "y=\"").unwrap().parse().unwrap();
                let z: f32 = attr_val(l, "z=\"").unwrap().parse().unwrap();
                // 3MF Z-up mm -> ditto3D Y-up meters
                positions.push(x * 0.001);
                positions.push(z * 0.001);
                positions.push(-y * 0.001);
            } else if l.starts_with("<triangle ") {
                let v1: u32 = attr_val(l, "v1=\"").unwrap().parse().unwrap();
                let v2: u32 = attr_val(l, "v2=\"").unwrap().parse().unwrap();
                let v3: u32 = attr_val(l, "v3=\"").unwrap().parse().unwrap();
                indices.push(v1);
                indices.push(v2);
                indices.push(v3);
                let col = if let Some(pc) = attr_val(l, "paint_color=\"") {
                    let ext = decode_bambu_paint_color_extruder(pc, 1);
                    filaments.get(ext.saturating_sub(1)).copied().or_else(|| filaments.first().copied()).unwrap_or([200, 200, 200])
                } else if let Some(p1) = attr_val(l, "p1=\"").and_then(|s| s.parse::<usize>().ok()) {
                    colorgroup.get(p1).copied().or_else(|| filaments.get(p1).copied()).unwrap_or([200, 200, 200])
                } else {
                    filaments.first().copied().unwrap_or([200, 200, 200])
                };
                tri_colors.push(col);
            }
        }
        let mut mesh = Mesh::from_triangles("Parsed3MF", &positions, &indices);
        // Attach BOTH Corner COLOR0 (exact per-triangle) and Vertex COLOR0 (averaged, matching ThreeMfImporter).
        let tc = mesh.geom.tri_count();
        let vc = mesh.geom.vertex_count();
        let mut ccols = Vec::with_capacity(tc * 3);
        let mut vsum = vec![[0.0f32; 3]; vc];
        let mut vcnt = vec![0u32; vc];
        for (t, &rgb) in tri_colors.iter().enumerate() {
            let c = [rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0, 1.0];
            ccols.push(c); ccols.push(c); ccols.push(c);
            for k in 0..3 {
                let vi = indices[t * 3 + k] as usize;
                vsum[vi][0] += c[0]; vsum[vi][1] += c[1]; vsum[vi][2] += c[2];
                vcnt[vi] += 1;
            }
        }
        let vcols: Vec<[f32; 4]> = (0..vc).map(|v| {
            let n = vcnt[v].max(1) as f32;
            [vsum[v][0] / n, vsum[v][1] / n, vsum[v][2] / n, 1.0]
        }).collect();
        if let AttrColumn::Vec4(dst) = mesh.attrs.ensure_column(AttrDomain::Corner, semantic::COLOR0, AttrType::Vec4, tc * 3) {
            dst.copy_from_slice(&ccols);
        }
        if let AttrColumn::Vec4(dst) = mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, vc) {
            dst.copy_from_slice(&vcols);
        }
        (mesh, filaments, tri_colors)
    }

    fn check_mesh_manifold_and_valid(mesh: &Mesh) -> (usize, usize, usize, usize) {
        let g = &mesh.geom;
        let nan_verts = (0..g.vertex_count())
            .filter(|&v| !g.px[v].is_finite() || !g.py[v].is_finite() || !g.pz[v].is_finite())
            .count();
        let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(g.tri_count() * 2);
        let mut dir_edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(g.tri_count() * 2);
        let mut degen = 0usize;
        for t in 0..g.tri_count() {
            let a = g.tri_indices[t * 3];
            let b = g.tri_indices[t * 3 + 1];
            let c = g.tri_indices[t * 3 + 2];
            if a == b || b == c || c == a { degen += 1; continue; }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
                *dir_edge_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        let boundary = edge_counts.values().filter(|&&c| c == 1).count();
        let non_manifold = edge_counts.values().filter(|&&c| c > 2).count();
        let flipped = dir_edge_counts.values().filter(|&&c| c > 1).count();
        (nan_verts + degen, boundary, non_manifold, flipped)
    }

    #[test]
    #[ignore]
    fn diagnose_real_fallfriends_3mf_e2e() {
        let path = std::env::var("FALLFRIENDS_3MF").expect("set FALLFRIENDS_3MF");
        let raw = std::fs::read(path).expect("read FallFriends.3mf");
        println!("FallFriends.3mf file size = {} bytes", raw.len());

        let t0 = std::time::Instant::now();
        let (mut mesh, orig_filaments, orig_tri_cols) = parse_3mf_fast(&raw);
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("LOADED FallFriends: {load_ms:.1}ms, verts={}, tris={}, has_uvs={}, filaments({}): {:?}",
            mesh.geom.vertex_count(), mesh.geom.tri_count(), mesh.has_uvs(), orig_filaments.len(), orig_filaments);

        let (inv0, bnd0, nm0, flp0) = check_mesh_manifold_and_valid(&mesh);
        println!("INPUT MESH TOPOLOGY: invalid/degen={inv0}, boundary_edges={bnd0}, non_manifold_edges={nm0}, flipped_edges={flp0}");

        // Count triangles per original filament color
        let mut orig_hist: HashMap<[u8; 3], usize> = HashMap::new();
        for &c in &orig_tri_cols { *orig_hist.entry(c).or_insert(0) += 1; }
        println!("INPUT COLOR DISTRIBUTION ({} distinct): {:?}", orig_hist.len(), orig_hist);

        // Step A: Enter Paint mode -> auto-unwrap (since 3MF has no UVs), sync_uv_gutter, bake_vertex_colors
        let t_uv = std::time::Instant::now();
        let islands = mesh.uv_smart_project(0.95, 0.02);
        let uv_ms = t_uv.elapsed().as_secs_f64() * 1000.0;
        println!("UV SMART PROJECT: {uv_ms:.1}ms, islands={islands}, has_uvs={}", mesh.has_uvs());

        let t_bvh = std::time::Instant::now();
        mesh.ensure_ray_bvh();
        let bvh_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;
        println!("ENSURE RAY_BVH: {bvh_ms:.1}ms");

        let mut stack = MaterialLayerStack::new(1024, 1024);
        let _fill_id = stack.add_fill_layer("Base", [0.462, 0.476, 0.506, 1.0], 0.0, 0.48, 0.5);
        let paint_id = stack.add_paint_layer("Paint 1");
        let t_gut = std::time::Instant::now();
        stack.sync_uv_gutter(&mesh);
        let gut_ms = t_gut.elapsed().as_secs_f64() * 1000.0;
        println!("SYNC UV GUTTER (1024): {gut_ms:.1}ms");

        let t_bake = std::time::Instant::now();
        let baked = stack.bake_vertex_colors_to_layer(&mesh, paint_id);
        let bake_ms = t_bake.elapsed().as_secs_f64() * 1000.0;
        let t_eval = std::time::Instant::now();
        stack.evaluate_dirty();
        let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
        println!("BAKE COLOR0 TO PAINT LAYER: baked={baked}, bake={bake_ms:.1}ms, eval={eval_ms:.1}ms");

        // Step B: Paint a bright cyan stroke onto FallFriends!
        let mid_v = mesh.geom.vertex_count() / 2;
        let hit_pt = [mesh.geom.px[mid_v], mesh.geom.py[mid_v], mesh.geom.pz[mid_v]];
        let ext = mesh.geom.aabb.extent();
        let rad = ext[0].max(ext[1]).max(ext[2]) * 0.06;
        let cyan_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.0, 0.95, 0.95, 1.0],
            radius: rad,
            strength: 1.0,
            ..Default::default()
        };

        let t_dab = std::time::Instant::now();
        let hits_dab = stack.paint_3d_dab(&mesh, paint_id, hit_pt, cyan_brush);
        let dab_ms = t_dab.elapsed().as_secs_f64() * 1000.0;
        let t_eval2 = std::time::Instant::now();
        stack.evaluate_dirty();
        let eval2_ms = t_eval2.elapsed().as_secs_f64() * 1000.0;
        println!("PAINT_3D_DAB: hits={hits_dab}, dab={dab_ms:.2}ms, eval={eval2_ms:.2}ms");

        let t_dab_ex = std::time::Instant::now();
        let hits_ex = stack.paint_3d_dab_ex(&mesh, paint_id, hit_pt, cyan_brush, crate::material_layers::PainterTool::Brush, None, [0.0, 0.0], true);
        let dab_ex_ms = t_dab_ex.elapsed().as_secs_f64() * 1000.0;
        let t_eval3 = std::time::Instant::now();
        stack.evaluate_dirty();
        let eval3_ms = t_eval3.elapsed().as_secs_f64() * 1000.0;
        println!("PAINT_3D_DAB_EX: hits={hits_ex}, dab_ex={dab_ex_ms:.2}ms, eval={eval3_ms:.2}ms");

        let t_rib = std::time::Instant::now();
        let pts = [hit_pt, [hit_pt[0] + rad * 0.5, hit_pt[1], hit_pt[2]]];
        let hits_rib = stack.paint_3d_material_ribbon(&mesh, paint_id, &pts, cyan_brush, None, 1.0, [0.0; 3], 1, 1, false);
        let rib_ms = t_rib.elapsed().as_secs_f64() * 1000.0;
        let t_eval4 = std::time::Instant::now();
        stack.evaluate_dirty();
        let eval4_ms = t_eval4.elapsed().as_secs_f64() * 1000.0;
        println!("PAINT_3D_MATERIAL_RIBBON: hits={hits_rib}, rib={rib_ms:.2}ms, eval={eval4_ms:.2}ms");

        let t_eye = std::time::Instant::now();
        let sampled = stack.sample_pbr_at_world(&mesh, hit_pt);
        let eye_ms = t_eye.elapsed().as_secs_f64() * 1000.0;
        println!("EYEDROPPER sample_pbr_at_world: {eye_ms:.3}ms, sampled={sampled:?}");

        // Step C: Export iterated painting back as 3MF across all 3 paint methods!
        let opts_geom = ThreeMfExportOptions {
            max_colors: 12,
            scale_to_mm: 1000.0,
            max_subdiv: 2,
            model_name: "FallFriends_GeomOnly".to_string(),
            paint_method: ThreeMfPaintMethod::GeometryOnly,
        };
        let t_g = std::time::Instant::now();
        let exp_geom = export_painted_3mf_detailed(&mesh, Some(&stack), &opts_geom);
        println!("EXPORT 3MF GeometryOnly: {:.1}ms, bytes={}, tris={}", t_g.elapsed().as_secs_f64() * 1000.0, exp_geom.bytes.len(), exp_geom.triangle_count);

        let opts_std = ThreeMfExportOptions {
            max_colors: 12,
            scale_to_mm: 1000.0,
            max_subdiv: 2,
            model_name: "FallFriends_StdMat".to_string(),
            paint_method: ThreeMfPaintMethod::StandardMaterials,
        };
        let t_s = std::time::Instant::now();
        let exp_std = export_painted_3mf_detailed(&mesh, Some(&stack), &opts_std);
        println!("EXPORT 3MF StandardMaterials: {:.1}ms, bytes={}, tris={}, palette={}", t_s.elapsed().as_secs_f64() * 1000.0, exp_std.bytes.len(), exp_std.triangle_count, exp_std.filament_colors.len());

        let opts = ThreeMfExportOptions {
            max_colors: 12,
            scale_to_mm: 1000.0,
            max_subdiv: 2,
            model_name: "FallFriends_Iterated".to_string(),
            paint_method: ThreeMfPaintMethod::BambuPaint,
        };
        let t_exp = std::time::Instant::now();
        let exp = export_painted_3mf_detailed(&mesh, Some(&stack), &opts);
        let exp_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
        println!("EXPORT 3MF BambuPaint (with stack, max_subdiv=2): {exp_ms:.1}ms, bytes={}, verts={}, tris={}, palette({}): {:?}",
            exp.bytes.len(), exp.vertex_count, exp.triangle_count, exp.filament_colors.len(), exp.filament_colors);

        // Step D: Re-import exported 3MF and check manifoldness + color fidelity!
        let t_re = std::time::Instant::now();
        let (re_mesh, re_fils, re_tcols) = parse_3mf_fast(&exp.bytes);
        let re_ms = t_re.elapsed().as_secs_f64() * 1000.0;
        let (inv1, bnd1, nm1, flp1) = check_mesh_manifold_and_valid(&re_mesh);
        let mut re_hist: HashMap<[u8; 3], usize> = HashMap::new();
        for &c in &re_tcols { *re_hist.entry(c).or_insert(0) += 1; }
        println!("RE-IMPORTED 3MF: {re_ms:.1}ms, verts={}, tris={}, invalid/degen={inv1}, boundary={bnd1}, non_manifold={nm1}, flipped={flp1}",
            re_mesh.geom.vertex_count(), re_mesh.geom.tri_count());
        println!("RE-IMPORTED FILAMENTS ({}): {:?}", re_fils.len(), re_fils);
        println!("RE-IMPORTED COLOR DISTRIBUTION: {:?}", re_hist);
        assert_eq!(inv1, 0, "Exported 3MF must have zero NaN/degenerate triangles");
        assert_eq!(bnd1, 0, "Exported 3MF must have zero boundary cracks");
        assert_eq!(nm1, 0, "Exported 3MF must have zero non-manifold edges");
        assert_eq!(flp1, 0, "Exported 3MF must have zero flipped winding edges");
    }

    #[test]
    fn export_3mf_paint_methods_geometry_standard_and_bambu() {
        let mut mesh = crate::primitives::make_uv_sphere(0.05, 16, 12);
        mesh.ensure_ray_bvh();
        let mut stack = MaterialLayerStack::new(128, 128);
        stack.add_fill_layer("Base", [0.05, 0.25, 0.65, 1.0], 0.0, 0.5, 0.5);
        let pid = stack.add_paint_layer("Accent");
        let brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.90, 0.25, 0.02, 1.0],
            radius: 0.03,
            strength: 1.0,
            ..Default::default()
        };
        stack.paint_3d_dab(&mesh, pid, [0.0, 0.05, 0.0], brush);
        stack.evaluate_full();

        let geom_res = export_painted_3mf_detailed(
            &mesh,
            Some(&stack),
            &ThreeMfExportOptions {
                max_colors: 4,
                scale_to_mm: 1000.0,
                max_subdiv: 2,
                model_name: "GeomOnly".into(),
                paint_method: ThreeMfPaintMethod::GeometryOnly,
            },
        );
        assert_eq!(geom_res.triangle_count, mesh.geom.tri_count(), "GeometryOnly must not subdivide");
        assert!(geom_res.filament_colors.is_empty(), "GeometryOnly must have no filament palette");
        let geom_zip = read_zip_entries(&geom_res.bytes);
        let geom_xml = geom_zip.get("3D/3dmodel.model").expect("root model");
        assert!(!geom_xml.contains("paint_color"), "GeometryOnly must not emit paint_color");
        assert!(!geom_xml.contains("colorgroup"), "GeometryOnly must not emit colorgroup");
        assert!(!geom_zip.contains_key("Metadata/project_settings.config"), "GeometryOnly must not emit Bambu config");

        let std_res = export_painted_3mf_detailed(
            &mesh,
            Some(&stack),
            &ThreeMfExportOptions {
                max_colors: 4,
                scale_to_mm: 1000.0,
                max_subdiv: 1,
                model_name: "StdMat".into(),
                paint_method: ThreeMfPaintMethod::StandardMaterials,
            },
        );
        assert!(std_res.filament_colors.len() >= 2, "StandardMaterials must quantize painted colors");
        let std_zip = read_zip_entries(&std_res.bytes);
        let std_xml = std_zip.get("3D/3dmodel.model").expect("root model");
        assert!(std_xml.contains("<m:colorgroup id=\"1\">"), "StandardMaterials must emit m:colorgroup");
        assert!(std_xml.contains("pid=\"1\""), "StandardMaterials must assign per-triangle pid/p1");
        assert!(!std_xml.contains("paint_color"), "StandardMaterials must not emit Bambu paint_color");
        assert!(!std_zip.contains_key("Metadata/project_settings.config"), "StandardMaterials must not emit Bambu config");

        let bambu_res = export_painted_3mf_detailed(
            &mesh,
            Some(&stack),
            &ThreeMfExportOptions {
                max_colors: 4,
                scale_to_mm: 1000.0,
                max_subdiv: 1,
                model_name: "Bambu".into(),
                paint_method: ThreeMfPaintMethod::BambuPaint,
            },
        );
        let bambu_zip = read_zip_entries(&bambu_res.bytes);
        let obj_xml = bambu_zip.get("3D/Objects/object_1.model").expect("object_1");
        assert!(obj_xml.contains("paint_color="), "BambuPaint must emit paint_color");
        assert!(bambu_zip.contains_key("Metadata/project_settings.config"), "BambuPaint must emit Bambu project_settings.config");
    }

    #[test]
    fn fallfriends_synthetic_10color_paint_iterate_and_roundtrip_exact_srgb() {
        // Synthetic 10-band manifold sphere with FallFriends.3mf's exact 10 sRGB filament colors,
        // baked into a MaterialLayerStack, iterated with a new bright cyan stroke on a top Paint layer,
        // exported to 3MF, and re-imported verifying zero sRGB gamma crush and zero topology artifacts.
        let fallfriends_palette: [[u8; 3]; 10] = [
            [67, 114, 48],
            [174, 131, 91],
            [255, 144, 22],
            [203, 198, 184],
            [0, 0, 0],
            [72, 41, 96],
            [193, 46, 31],
            [155, 158, 160],
            [232, 175, 207],
            [77, 51, 36],
        ];
        let mut mesh = crate::primitives::make_uv_sphere(0.06, 40, 20);
        let tc = mesh.geom.tri_count();
        let mut corner_cols = Vec::with_capacity(tc * 3);
        for t in 0..tc {
            let a = mesh.geom.tri_indices[t * 3] as usize;
            let b = mesh.geom.tri_indices[t * 3 + 1] as usize;
            let c = mesh.geom.tri_indices[t * 3 + 2] as usize;
            let cy = (mesh.geom.py[a] + mesh.geom.py[b] + mesh.geom.py[c]) * (1.0 / 3.0);
            let band = (((cy + 0.06) / 0.12) * 10.0).floor().clamp(0.0, 9.0) as usize;
            let col = fallfriends_palette[band];
            let rgba = [col[0] as f32 / 255.0, col[1] as f32 / 255.0, col[2] as f32 / 255.0, 1.0];
            corner_cols.push(rgba);
            corner_cols.push(rgba);
            corner_cols.push(rgba);
        }
        mesh.attrs.set_column(AttrDomain::Corner, semantic::COLOR0, crate::attr::AttrColumn::Vec4(corner_cols));
        mesh.ensure_ray_bvh();

        let mut stack = MaterialLayerStack::new(512, 512);
        stack.add_fill_layer("Base", [0.462, 0.476, 0.506, 1.0], 0.0, 0.48, 0.5);
        let base_paint = stack.add_paint_layer("Paint 1");
        assert!(stack.bake_vertex_colors_to_layer(&mesh, base_paint));
        let top_paint = stack.add_paint_layer("Iterated Stroke");
        let cyan_brush = MultiChannelBrush {
            channels: PbrChannelMask::BASE_COLOR,
            base_color: [0.0, 0.95, 0.95, 1.0],
            radius: 0.018,
            strength: 1.0,
            falloff: crate::sculpt::FalloffCurve::Constant,
            ..Default::default()
        };
        assert!(stack.paint_3d_dab(&mesh, top_paint, [0.06, 0.0, 0.0], cyan_brush) > 20);
        stack.evaluate_full();

        let exp = export_painted_3mf_detailed(
            &mesh,
            Some(&stack),
            &ThreeMfExportOptions {
                max_colors: 12,
                scale_to_mm: 1000.0,
                max_subdiv: 1,
                model_name: "FallFriendsSynthetic".into(),
                paint_method: ThreeMfPaintMethod::BambuPaint,
            },
        );
        let (re_mesh, re_fils, _) = parse_3mf_fast(&exp.bytes);
        let (inv, bnd, nm, flp) = check_mesh_manifold_and_valid(&re_mesh);
        assert_eq!((inv, bnd, nm, flp), (0, 0, 0, 0), "Round-tripped 3MF must have zero topology artifacts");

        // Every original FallFriends sRGB filament color must survive without linear/sRGB gamma crushing!
        for &target in &fallfriends_palette {
            let best_dist = re_fils
                .iter()
                .map(|c| {
                    (c[0] as i32 - target[0] as i32).abs()
                        .max((c[1] as i32 - target[1] as i32).abs())
                        .max((c[2] as i32 - target[2] as i32).abs())
                })
                .min()
                .unwrap_or(255);
            assert!(
                best_dist <= 12,
                "Original sRGB filament {target:?} crushed or lost in exported palette {re_fils:?} (best_dist={best_dist})"
            );
        }
        // Newly painted cyan stroke must also appear in the exported filament palette!
        let has_cyan = re_fils.iter().any(|c| c[0] < 30 && c[1] > 210 && c[2] > 210);
        assert!(has_cyan, "Newly painted cyan stroke must appear in exported palette: {re_fils:?}");
    }

    #[test]
    fn crc32_slice_by_8_and_combine_match_sequential() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        let payload: Vec<u8> = (0..400_000usize).map(|i| ((i.wrapping_mul(31) ^ (i >> 5)) & 0xFF) as u8).collect();
        let expected = crc32_ieee(&payload);
        let splits = [0usize, 1, 7, 8, 9, 137, 65_536, 150_001, 299_999, payload.len()];
        let parts: Vec<&[u8]> = splits.windows(2).map(|w| &payload[w[0]..w[1]]).collect();
        let mut combined = crc32_ieee(parts[0]);
        for &part in &parts[1..] {
            combined = crc32_combine(combined, crc32_ieee(part), part.len());
        }
        assert_eq!(combined, expected, "crc32_combine must match sequential slice-by-8 CRC32");

        let mut zip = ZipWriter::with_capacity(payload.len() + 256);
        zip.add_stored_parts("big.bin", &parts);
        let archive = zip.finish();
        let stored_crc = u32::from_le_bytes([archive[14], archive[15], archive[16], archive[17]]);
        assert_eq!(stored_crc, expected, "parallel ZipWriter::add_stored_parts CRC32 mismatch");
    }
}
