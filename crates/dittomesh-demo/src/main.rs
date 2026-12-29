//! Headless Zero-Dependency Studio Showcase Demo for `dittomesh` (Rust + Zig AVX2/SIMD).
//!
//! Runs a full production 3D asset pipeline headlessly in ~0.4s:
//!   1. Clean Stylized Sci-Fi Sentinel Helmet (100% watertight Surface Nets Voxel Remesh, 0 non-manifold edges)
//!   2. X-Symmetry Multi-Brush Sculpting + Non-Destructive Sculpt Layer
//!   3. Single Back-Seam Tutte Convex-Boundary Disk + Blender 5 SLIM Minimum-Stretch UV Unwrap (unbroken face!)
//!   4. AVX2 BVH8 Mesh Map Baker (7 maps: AO, Curvature, WorldNormal, Position, Thickness, BentNormal, ID)
//!   5. Full Photoshop / Substance Designer & Painter Multi-Layer PBR Stack:
//!      - Layer 1: Substance Designer Procedural Titanium Plate Node Graph (TileGen + FBM + SlopeBlur + Scratches)
//!      - Layer 2: Chrome Edge-Wear Fill Layer w/ Curvature + Grunge Smart Mask
//!      - Layer 3: Crevice Grime Fill Layer w/ Baked AO Smart Mask
//!      - Layer 4: Multi-Channel 3D Projection Paint Layer (Visor Emissive + Gold Crest + Armor Stripes)
//!   6. Full Skeleton Rigging (Hierarchical Bones + Analytical 2-Bone IK + Heat Weights + Zig SIMD DQS Pose)
//!   7. Multi-Threaded AVX2 BVH8 Physically-Based Raytracer -> `showcase_quad.png`, `pbr_channels.png`, `demo_asset.glb`!

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use dittomesh_core::attr::{AttrColumn, AttrDomain, semantic};
use dittomesh_core::io::export_glb;
use dittomesh_core::material_graph::{
    GraphNodeOp, LayerBlendMode, MaterialGraph, MeshMapKind, PbrTextureSet, SlopeBlurMode, Tex2D,
};
use dittomesh_core::material_layers::{
    MaskEffectOp, MaterialLayerStack, MultiChannelBrush, PbrChannelMask, ProjectionMode,
    bake_mesh_maps,
};
use dittomesh_core::pool::parallel_for;
use dittomesh_core::{
    BoneConstraint, BrushKind, BrushParams, FalloffCurve, Mesh, MeshMode, SculptPrimitiveKind,
    Skeleton, SymmetryFlags, WeightBlendMode, WeightBrushKind, WeightBrushParams, primitives,
};

// ============================================================================
// Minimal Zero-Dependency Standard RGBA8 PNG Encoder (DEFLATE Stored Blocks)
// ============================================================================

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = (pos + 65535).min(raw.len());
        let len = (end - pos) as u16;
        zlib.push(if end == raw.len() { 0x01 } else { 0x00 });
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..end]);
        pos = end;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut png = Vec::with_capacity(zlib.len() + 128);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &zlib);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

// ============================================================================
// Crisp 5x7 Pixel Font for Panel Labels
// ============================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

fn draw_label(buf: &mut [u8], img_w: u32, img_h: u32, x0: u32, y0: u32, text: &str, scale: u32) {
    let char_w = 6 * scale;
    let pad = 6u32;
    let box_w = (text.len() as u32) * char_w + pad * 2;
    let box_h = 7 * scale + pad * 2;
    for y in y0..(y0 + box_h).min(img_h) {
        for x in x0..(x0 + box_w).min(img_w) {
            let idx = ((y * img_w + x) * 4) as usize;
            buf[idx] = (buf[idx] as u32 * 30 / 100) as u8;
            buf[idx + 1] = (buf[idx + 1] as u32 * 33 / 100) as u8;
            buf[idx + 2] = (buf[idx + 2] as u32 * 40 / 100) as u8;
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        let g = glyph_5x7(ch);
        let gx = x0 + pad + (ci as u32) * char_w;
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + col * scale + sx;
                            let py = y0 + pad + (row as u32) * scale + sy;
                            if px < img_w && py < img_h {
                                let idx = ((py * img_w + px) * 4) as usize;
                                buf[idx..idx + 4].copy_from_slice(&[246, 248, 252, 255]);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn weight_heatmap(w: f32) -> [f32; 3] {
    let t = w.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t * 4.0;
        [0.04, 0.10 + 0.75 * u, 0.58 + 0.38 * u]
    } else if t < 0.50 {
        let u = (t - 0.25) * 4.0;
        [0.04, 0.85 + 0.10 * u, 0.96 * (1.0 - u) + 0.10 * u]
    } else if t < 0.75 {
        let u = (t - 0.50) * 4.0;
        [0.04 + 0.92 * u, 0.95, 0.10 * (1.0 - u)]
    } else {
        let u = (t - 0.75) * 4.0;
        [0.96, 0.95 * (1.0 - u) + 0.08 * u, 0.04]
    }
}

fn srgb_u8(linear: f32) -> u8 {
    // Filmic ACES-like tone curve before sRGB encode so metallic highlights & emissive glow look crisp!
    let x = linear.max(0.0);
    let mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    (mapped.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8
}

// ============================================================================
// Multi-Threaded AVX2 BVH8 PBR Raytracer
// ============================================================================

#[derive(Clone, Copy)]
enum PanelShader {
    ClayMatcapAo,
    LayeredPbr,
    WeightHeatmap,
    UvCheckerWire,
}

fn render_panel(
    mesh: &Mesh,
    pbr: Option<&PbrTextureSet>,
    shader: PanelShader,
    width: u32,
    height: u32,
    cam_pos: [f32; 3],
    cam_target: [f32; 3],
    fov_deg: f32,
) -> Vec<u8> {
    let fwd = normalize3([cam_target[0] - cam_pos[0], cam_target[1] - cam_pos[1], cam_target[2] - cam_pos[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);
    let aspect = width as f32 / height as f32;
    let half_h = (fov_deg.to_radians() * 0.5).tan();
    let half_w = half_h * aspect;

    let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0);
    let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let skin_bones = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
        Some(AttrColumn::U16x4(v)) => Some(v.as_slice()),
        _ => None,
    };
    let skin_weights = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
        Some(AttrColumn::Vec4(v)) => Some(v.as_slice()),
        _ => None,
    };

    let key_dir = normalize3([0.58, 0.72, 0.62]);
    let fill_dir = normalize3([-0.78, 0.22, 0.48]);
    let rim_dir = normalize3([-0.22, 0.60, -0.78]);
    let ao_dirs: [[f32; 3]; 8] = [
        normalize3([0.52, 0.52, 0.68]),
        normalize3([-0.52, 0.52, 0.68]),
        normalize3([0.52, -0.52, 0.68]),
        normalize3([-0.52, -0.52, 0.68]),
        normalize3([0.80, 0.00, 0.60]),
        normalize3([-0.80, 0.00, 0.60]),
        normalize3([0.00, 0.80, 0.60]),
        normalize3([0.00, -0.80, 0.60]),
    ];

    let mut out = vec![0u8; (width * height * 4) as usize];
    let out_p = out.as_mut_ptr() as usize;
    let wu = width as usize;
    let hu = height as usize;

    parallel_for(hu, 8, |y_beg, y_end| unsafe {
        let dst = out_p as *mut u8;
        for y in y_beg..y_end {
            for x in 0..wu {
                let mut acc = [0.0f32; 3];
                const SUB: [[f32; 2]; 4] = [[0.25, 0.35], [0.75, 0.15], [0.25, 0.85], [0.75, 0.65]];
                for s in &SUB {
                    let u = ((x as f32 + s[0]) / width as f32) * 2.0 - 1.0;
                    let v = 1.0 - ((y as f32 + s[1]) / height as f32) * 2.0;
                    let dir = normalize3([
                        fwd[0] + right[0] * (u * half_w) + up[0] * (v * half_h),
                        fwd[1] + right[1] * (u * half_w) + up[1] * (v * half_h),
                        fwd[2] + right[2] * (u * half_w) + up[2] * (v * half_h),
                    ]);
                    let hit = mesh.ray_bvh.raycast(&mesh.geom, cam_pos, dir, 100.0);
                    let col = if let Some(h) = hit {
                        let tb = h.tri_index as usize * 3;
                        let ia = mesh.geom.tri_indices[tb] as usize;
                        let ib = mesh.geom.tri_indices[tb + 1] as usize;
                        let ic = mesh.geom.tri_indices[tb + 2] as usize;
                        let w1 = h.u;
                        let w2 = h.v;
                        let w0 = (1.0 - w1 - w2).max(0.0);

                        let mut n = normalize3([
                            mesh.geom.nx[ia] * w0 + mesh.geom.nx[ib] * w1 + mesh.geom.nx[ic] * w2,
                            mesh.geom.ny[ia] * w0 + mesh.geom.ny[ib] * w1 + mesh.geom.ny[ic] * w2,
                            mesh.geom.nz[ia] * w0 + mesh.geom.nz[ib] * w1 + mesh.geom.nz[ic] * w2,
                        ]);
                        if dot3(n, dir) > 0.0 { n = [-n[0], -n[1], -n[2]]; }

                        let ref_v = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                        let tan_u = normalize3(cross3(ref_v, n));
                        let tan_v = cross3(n, tan_u);
                        let ao_orig = [h.position[0] + n[0] * 0.004, h.position[1] + n[1] * 0.004, h.position[2] + n[2] * 0.004];
                        let mut occ = 0.0f32;
                        for ad in &ao_dirs {
                            let rdir = normalize3([
                                tan_u[0] * ad[0] + tan_v[0] * ad[1] + n[0] * ad[2],
                                tan_u[1] * ad[0] + tan_v[1] * ad[1] + n[1] * ad[2],
                                tan_u[2] * ad[0] + tan_v[2] * ad[1] + n[2] * ad[2],
                            ]);
                            if mesh.ray_bvh.any_hit(ao_orig, rdir, 0.55) {
                                occ += 1.0;
                            }
                        }
                        let ao = 1.0 - 0.60 * (occ / 8.0);
                        let view_dir = [-dir[0], -dir[1], -dir[2]];
                        let uv = if let Some(cuv) = corner_uvs {
                            if tb + 2 < cuv.len() {
                                [
                                    cuv[tb][0] * w0 + cuv[tb + 1][0] * w1 + cuv[tb + 2][0] * w2,
                                    cuv[tb][1] * w0 + cuv[tb + 1][1] * w1 + cuv[tb + 2][1] * w2,
                                ]
                            } else { [0.0, 0.0] }
                        } else if let Some(vuv) = vert_uvs {
                            [
                                vuv[ia][0] * w0 + vuv[ib][0] * w1 + vuv[ic][0] * w2,
                                vuv[ia][1] * w0 + vuv[ib][1] * w1 + vuv[ic][1] * w2,
                            ]
                        } else { [0.0, 0.0] };

                        match shader {
                            PanelShader::ClayMatcapAo => {
                                let n_key = dot3(n, key_dir).max(0.0);
                                let n_fill = dot3(n, fill_dir).max(0.0);
                                let n_rim = (1.0 - dot3(n, view_dir).max(0.0)).powf(2.6) * (0.35 + 0.65 * dot3(n, rim_dir).max(0.0));
                                let half_v = normalize3([key_dir[0] + view_dir[0], key_dir[1] + view_dir[1], key_dir[2] + view_dir[2]]);
                                let spec = dot3(n, half_v).max(0.0).powf(42.0);
                                let clay = [0.66, 0.35, 0.25];
                                let lit = (0.20 + 0.85 * n_key + 0.26 * n_fill) * ao;
                                [clay[0] * lit + 0.26 * spec + 0.24 * n_rim, clay[1] * lit + 0.22 * spec + 0.26 * n_rim, clay[2] * lit + 0.19 * spec + 0.30 * n_rim]
                            }
                            PanelShader::LayeredPbr => {
                                let (albedo, metal, rough, tn, tex_ao, emissive) = if let Some(p) = pbr {
                                    (
                                        p.base_color.sample_clamp(uv[0], uv[1]),
                                        p.metallic.sample_clamp(uv[0], uv[1])[0].clamp(0.0, 1.0),
                                        p.roughness.sample_clamp(uv[0], uv[1])[0].clamp(0.08, 0.98),
                                        p.normal.sample_clamp(uv[0], uv[1]),
                                        p.ao.sample_clamp(uv[0], uv[1])[0].clamp(0.0, 1.0),
                                        p.emissive.sample_clamp(uv[0], uv[1]),
                                    )
                                } else {
                                    ([0.5, 0.5, 0.5, 1.0], 0.0, 0.5, [0.5, 0.5, 1.0, 1.0], 1.0, [0.0; 4])
                                };
                                // Perturb smooth shading normal by RNM tangent normal map!
                                let tx = (tn[0] * 2.0 - 1.0) * 0.65;
                                let ty = (tn[1] * 2.0 - 1.0) * 0.65;
                                let tz = (tn[2] * 2.0 - 1.0).max(0.2);
                                let sn = normalize3([
                                    tan_u[0] * tx + tan_v[0] * ty + n[0] * tz,
                                    tan_u[1] * tx + tan_v[1] * ty + n[1] * tz,
                                    tan_u[2] * tx + tan_v[2] * ty + n[2] * tz,
                                ]);
                                let comb_ao = (ao * (0.45 + 0.55 * tex_ao)).clamp(0.12, 1.0);
                                let ndv = dot3(sn, view_dir).clamp(0.02, 1.0);
                                // Studio metallic/roughness PBR shading (Schlick Fresnel + Blinn-GGX lobes + studio env reflection)
                                let f0 = [
                                    0.04 + (albedo[0] - 0.04) * metal,
                                    0.04 + (albedo[1] - 0.04) * metal,
                                    0.04 + (albedo[2] - 0.04) * metal,
                                ];
                                let fres = (1.0 - ndv).powf(5.0);
                                let spec_pow = (2.0 / (rough * rough * rough * rough).max(0.002) - 2.0).clamp(6.0, 220.0);
                                let spec_norm = (spec_pow + 8.0) / 28.0;
                                let mut rgb = [0.0f32; 3];
                                // Key + Fill + Rim studio lights
                                let lights = [
                                    (key_dir, [1.55, 1.48, 1.38]),
                                    (fill_dir, [0.42, 0.52, 0.68]),
                                    (rim_dir, [0.75, 0.88, 1.15]),
                                ];
                                for &(ldir, lcol) in &lights {
                                    let ndl = dot3(sn, ldir).max(0.0);
                                    let hv = normalize3([ldir[0] + view_dir[0], ldir[1] + view_dir[1], ldir[2] + view_dir[2]]);
                                    let ndh = dot3(sn, hv).max(0.0);
                                    let sp = ndh.powf(spec_pow) * spec_norm * ndl;
                                    for k in 0..3 {
                                        let fk = f0[k] + (1.0 - f0[k]) * fres;
                                        let diff = albedo[k] * (1.0 - metal) * ndl;
                                        rgb[k] += (diff + fk * sp * 0.35) * lcol[k] * comb_ao;
                                    }
                                }
                                // Studio sky/ground procedural environment reflection (makes chrome/titanium pop!)
                                let refl = normalize3([
                                    2.0 * ndv * sn[0] - view_dir[0],
                                    2.0 * ndv * sn[1] - view_dir[1],
                                    2.0 * ndv * sn[2] - view_dir[2],
                                ]);
                                let sky_t = (refl[1] * 0.5 + 0.5).clamp(0.0, 1.0);
                                let studio_strip = (1.0 - (refl[1] - 0.35).abs() * 3.5).clamp(0.0, 1.0).powf(2.0);
                                let env = [
                                    (0.10 + 0.28 * sky_t + 0.85 * studio_strip * (1.0 - rough * 0.75)) * comb_ao,
                                    (0.12 + 0.32 * sky_t + 0.88 * studio_strip * (1.0 - rough * 0.75)) * comb_ao,
                                    (0.16 + 0.40 * sky_t + 0.96 * studio_strip * (1.0 - rough * 0.75)) * comb_ao,
                                ];
                                for k in 0..3 {
                                    let fk = f0[k] + (1.0 - f0[k]) * fres * (1.0 - rough * 0.6);
                                    rgb[k] += albedo[k] * (1.0 - metal) * 0.14 * comb_ao + fk * env[k] * (0.45 + 0.55 * metal) + emissive[k] * 1.65;
                                }
                                rgb
                            }
                            PanelShader::WeightHeatmap => {
                                let sample_w = |vi: usize| -> f32 {
                                    if let (Some(sb), Some(sw)) = (skin_bones, skin_weights) {
                                        for k in 0..4 {
                                            if sb[vi][k] == 2 { return sw[vi][k]; }
                                        }
                                    }
                                    0.0
                                };
                                let w = sample_w(ia) * w0 + sample_w(ib) * w1 + sample_w(ic) * w2;
                                let hm = weight_heatmap(w);
                                let n_key = dot3(n, key_dir).max(0.0);
                                let n_fill = dot3(n, fill_dir).max(0.0);
                                let n_rim = (1.0 - dot3(n, view_dir).max(0.0)).powf(2.4);
                                let lit = (0.34 + 0.72 * n_key + 0.24 * n_fill) * (0.48 + 0.52 * ao);
                                [hm[0] * lit + 0.14 * n_rim, hm[1] * lit + 0.16 * n_rim, hm[2] * lit + 0.20 * n_rim]
                            }
                            PanelShader::UvCheckerWire => {
                                // Crisp UV calibration checkerboard + subtle topology wireframe!
                                let su = (uv[0] * 24.0).floor() as i32;
                                let sv = (uv[1] * 24.0).floor() as i32;
                                let checker = ((su + sv) & 1) == 0;
                                let hue_u = uv[0].clamp(0.0, 1.0);
                                let hue_v = uv[1].clamp(0.0, 1.0);
                                let mut base = if checker {
                                    [0.86 * (0.50 + 0.50 * hue_u), 0.80 * (0.45 + 0.55 * hue_v), 0.90 * (0.90 - 0.45 * hue_u)]
                                } else {
                                    [0.14, 0.17, 0.24]
                                };
                                let edge_d = w0.min(w1).min(w2);
                                if edge_d < 0.04 {
                                    let wf = 1.0 - (edge_d / 0.04);
                                    base[0] *= 1.0 - 0.52 * wf;
                                    base[1] *= 1.0 - 0.52 * wf;
                                    base[2] *= 1.0 - 0.52 * wf;
                                }
                                let n_key = dot3(n, key_dir).max(0.0);
                                let n_fill = dot3(n, fill_dir).max(0.0);
                                let lit = (0.32 + 0.72 * n_key + 0.24 * n_fill) * (0.52 + 0.48 * ao);
                                [base[0] * lit, base[1] * lit, base[2] * lit]
                            }
                        }
                    } else {
                        let grad = (1.0 - (y as f32 / height as f32)).clamp(0.0, 1.0);
                        let radial = (1.0 - (u * u + v * v) * 0.25).clamp(0.4, 1.0);
                        let b = (0.040 + 0.055 * grad) * radial;
                        [b * 0.88, b * 0.96, b * 1.18]
                    };
                    acc[0] += col[0];
                    acc[1] += col[1];
                    acc[2] += col[2];
                }
                let idx = (y * wu + x) * 4;
                *dst.add(idx) = srgb_u8(acc[0] * 0.25);
                *dst.add(idx + 1) = srgb_u8(acc[1] * 0.25);
                *dst.add(idx + 2) = srgb_u8(acc[2] * 0.25);
                *dst.add(idx + 3) = 255;
            }
        }
    });
    out
}

// ============================================================================
// Clean, Iconic Sci-Fi Sentinel Helmet Builder (100% Watertight Manifold!)
// ============================================================================

fn build_sentinel_helmet() -> Mesh {
    // 1. Clean anatomical/mech helmet silhouette: sleek dome + chin guard + neck + chamfered collar!
    let mut mesh = primitives::make_icosphere(0.84, 3);
    for v in 0..mesh.geom.vertex_count() {
        let (x, y, z) = (mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
        // Sleek aerodynamic helmet dome tapering toward chin guard in front
        let y_new = y * 1.16 + 0.24;
        let front_taper = if y < 0.0 { 1.0 + y * 0.26 } else { 1.0 - y * 0.08 };
        let z_stretch = if z > 0.0 { 1.08 } else { 1.15 };
        mesh.geom.px[v] = x * front_taper * 0.94;
        mesh.geom.py[v] = y_new;
        mesh.geom.pz[v] = z * front_taper * z_stretch;
    }
    mesh.geom.recompute_aabb();
    // Merge clean armored chin-plate, ear-pods, neck, and beveled shoulder collar -> Non-Zero Winding Voxel Remesh!
    mesh.sculpt_add_primitive(SculptPrimitiveKind::Icosphere, [0.0, -0.52, 0.16], 0.36, 3);
    mesh.sculpt_add_primitive(SculptPrimitiveKind::Icosphere, [0.76, 0.22, -0.02], 0.25, 2);
    mesh.sculpt_add_primitive(SculptPrimitiveKind::Icosphere, [-0.76, 0.22, -0.02], 0.25, 2);
    mesh.sculpt_add_primitive(SculptPrimitiveKind::Icosphere, [0.0, -0.78, -0.06], 0.44, 3);
    mesh.sculpt_add_primitive(SculptPrimitiveKind::Cube, [0.0, -1.16, -0.04], 0.80, 2);
    for v in 0..mesh.geom.vertex_count() {
        if mesh.geom.py[v] < -0.92 {
            mesh.geom.px[v] *= 1.42;
            mesh.geom.pz[v] *= 0.92;
            mesh.geom.py[v] = mesh.geom.py[v].max(-1.32);
        }
    }
    mesh.geom.recompute_aabb();

    let t_vr = Instant::now();
    let vr = mesh.voxel_remesh(0.052, 3);
    println!(
        "  [1] Surface Nets Voxel Remesh: {} verts, {} quads ({} tris) in {:.2} ms",
        vr.vert_count, vr.face_count, vr.tri_count, t_vr.elapsed().as_secs_f64() * 1e3
    );
    let audit = mesh.audit_mesh();
    println!(
        "      Mesh Audit: watertight={}, non_manifold_edges={}, boundary_edges={}, volume={:.3}",
        audit.is_watertight, audit.non_manifold_edges, audit.boundary_edges, audit.signed_volume
    );

    // 2. Sculpt crisp Sci-Fi Sentinel helmet lines (X-Symmetry + Non-Destructive Sculpt Layer)!
    let t_sc = Instant::now();
    mesh.set_mode(MeshMode::Sculpt);
    fn dab(mesh: &mut Mesh, kind: BrushKind, c: [f32; 3], n: [f32; 3], radius: f32, strength: f32, invert: bool) {
        mesh.sculpt_dab(
            c,
            n,
            BrushParams {
                kind,
                radius,
                strength,
                falloff: FalloffCurve::Smooth,
                symmetry: SymmetryFlags::X,
                invert: if invert { 1 } else { 0 },
                ..Default::default()
            },
        );
    }

    // Smooth continuous panoramic curved visor recess (28 closely spaced overlapping dabs -> sleek visor, zero dimples!)
    for i in 0..28 {
        let t = i as f32 / 27.0;
        let ang = t * 0.92;
        let vx = ang.sin() * 0.82;
        let vz = ang.cos() * 0.86;
        let vy = 0.28 + t * t * 0.08;
        dab(&mut mesh, BrushKind::Draw, [vx, vy, vz], normalize3([vx, 0.0, vz]), 0.19, 0.065, true);
    }
    // Crisp continuous visor brow & cheek contour lines
    for i in 0..22 {
        let t = i as f32 / 21.0;
        let ang = t * 0.94;
        let vx = ang.sin() * 0.84;
        let vz = ang.cos() * 0.88;
        dab(&mut mesh, BrushKind::ClayStrips, [vx, 0.48 + t * t * 0.07, vz], normalize3([vx, 0.3, vz]), 0.18, 0.045, false);
        dab(&mut mesh, BrushKind::Crease, [vx * 0.95, 0.08 - t * 0.07, vz * 0.96], normalize3([vx, -0.2, vz]), 0.15, 0.06, false);
    }
    // Smooth visor channel & cheekbones so the visor looks machined and sleek
    for i in 0..14 {
        let t = i as f32 / 13.0;
        let ang = t * 0.92;
        let vx = ang.sin() * 0.82;
        let vz = ang.cos() * 0.86;
        dab(&mut mesh, BrushKind::Smooth, [vx, 0.28 + t * t * 0.08, vz], normalize3([vx, 0.0, vz]), 0.22, 0.28, false);
    }
    // Swept aerodynamic central crown fin (non-destructive Sculpt Layer!)
    let crest_layer = mesh.sculpt_layer_add("Sentinel Crown Fin");
    for i in 0..20 {
        let t = i as f32 / 19.0;
        let cy = 0.72 + t * 0.50 - t * t * 0.18;
        let cz = 0.62 - t * 1.25;
        dab(&mut mesh, BrushKind::Draw, [0.0, cy, cz], [0.0, 0.9, -0.3], 0.16, 0.075, false);
        dab(&mut mesh, BrushKind::Pinch, [0.0, cy + 0.03, cz], [0.0, 1.0, 0.0], 0.18, 0.10, false);
    }
    mesh.sculpt_layer_record_active();
    mesh.sculpt_layers.set_strength(crest_layer, 0.95);
    mesh.sculpt_layer_evaluate();

    // Smooth polish pass on helmet dome
    dab(&mut mesh, BrushKind::Smooth, [0.35, 0.65, 0.45], [0.3, 0.6, 0.5], 0.38, 0.20, false);
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    println!(
        "  [2] Sculpting (X-Symmetry + Visor/Armor Creases + Non-Destructive Sculpt Layer): {:.2} ms",
        t_sc.elapsed().as_secs_f64() * 1e3
    );
    mesh
}

fn build_titanium_plate_graph() -> MaterialGraph {
    let mut g = MaterialGraph::new("ForgedTitaniumArmor");
    let tiles = g.add_node("ArmorPanels", GraphNodeOp::TileGenerator {
        cols: 6, rows: 6, offset_row: 0.5, gap_x: 0.025, gap_y: 0.025, bevel: 0.06,
        luminance_random: 0.14, slope_random: 0.04, seed: 101,
    });
    let fbm = g.add_node("SurfaceGrain", GraphNodeOp::FbmNoise { scale: 12, octaves: 4, persistence: 0.55, ridged: false, seed: 19 });
    let brushed = g.add_node("BrushedMetal", GraphNodeOp::DirectionalBlur { input: fbm, length: 6.0, angle_rad: 0.15 });
    let scratches = g.add_node("MicroScratches", GraphNodeOp::Scratches {
        count: 90, length_min: 0.04, length_max: 0.18, width: 0.0025, angle_rad: 0.2, angle_spread: 1.4, seed: 77,
    });
    let panel_worn = g.add_node("SlopeWear", GraphNodeOp::SlopeBlur {
        input: tiles, slope: fbm, intensity: 0.35, samples: 4, mode: SlopeBlurMode::Min,
    });
    let h_detail = g.add_node("HeightDetail", GraphNodeOp::Blend {
        base: panel_worn, top: brushed, mask: None, mode: LayerBlendMode::Overlay, opacity: 0.28,
    });
    let height = g.add_node("HeightFinal", GraphNodeOp::Blend {
        base: h_detail, top: scratches, mask: None, mode: LayerBlendMode::Subtract, opacity: 0.22,
    });
    let albedo = g.add_node("TitaniumRamp", GraphNodeOp::GradientMap {
        input: height,
        stops: vec![
            (0.00, [0.06, 0.08, 0.12, 1.0]),
            (0.35, [0.16, 0.22, 0.30, 1.0]),
            (0.75, [0.24, 0.32, 0.44, 1.0]),
            (1.00, [0.42, 0.50, 0.62, 1.0]),
        ],
    });
    let metallic = g.add_node("Metallic", GraphNodeOp::Levels {
        input: height, in_low: 0.0, in_mid: 1.0, in_high: 1.0, out_low: 0.65, out_high: 0.92,
    });
    let roughness = g.add_node("Roughness", GraphNodeOp::Levels {
        input: brushed, in_low: 0.1, in_mid: 1.0, in_high: 0.9, out_low: 0.22, out_high: 0.46,
    });
    let normal = g.add_node("HeightToNormal", GraphNodeOp::HeightToNormal { input: height, strength: 1.8 });
    g.out_base_color = Some(albedo);
    g.out_metallic = Some(metallic);
    g.out_roughness = Some(roughness);
    g.out_height = Some(height);
    g.out_normal = Some(normal);
    g
}

fn blit_tex_tile(dst: &mut [u8], full_w: u32, src: &Tex2D, ox: u32, oy: u32, tw: u32, th: u32, srgb: bool) {
    let packed = src.pack_rgba8(srgb);
    for y in 0..th {
        let sy = (y * src.height / th).min(src.height - 1);
        for x in 0..tw {
            let sx = (x * src.width / tw).min(src.width - 1);
            let si = ((sy * src.width + sx) * 4) as usize;
            let di = (((oy + y) * full_w + (ox + x)) * 4) as usize;
            dst[di..di + 4].copy_from_slice(&packed[si..si + 4]);
        }
    }
}

fn main() {
    let mut out_dir = PathBuf::from("demo-out");
    let mut witchy_dir: Option<PathBuf> = None;
    let mut sculpt_proof = false;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else if args[i] == "--witchy" && i + 1 < args.len() {
            witchy_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if args[i] == "--sculpt-proof" {
            sculpt_proof = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    if sculpt_proof {
        run_sculpt_proof(&out_dir);
        return;
    }
    if let Some(wroot) = witchy_dir {
        run_witchy_creatures_showcase(&wroot, &out_dir);
        return;
    }
    fs::create_dir_all(&out_dir).expect("create output directory");

    let t_total = Instant::now();
    println!(
        "dittomesh Headless Studio Showcase (Rust + Zig AVX2/SIMD, ABI v{}, threads={})",
        dittomesh_core::zig_abi_version(),
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
    );
    println!("Output directory: {}\n", out_dir.display());

    // Stages 1 & 2: Watertight Sentinel Helmet + Sculpt Layer
    let mut mesh = build_sentinel_helmet();

    // Stage 3: Clean Artist-Placed Seams (2 clean cuts: 1 ring at neck + 1 hidden back-spine cut -> 2 clean islands!)
    // Followed by Tutte Convex-Boundary Disk + Blender 5 SLIM Minimum-Stretch Unwrap!
    let t_uv = Instant::now();
    mesh.set_mode(MeshMode::Edit);
    let mut back_seams = 0u32;
    {
        // Classify triangles cleanly so EVERY seam is strictly 1 edge wide (zero isolated shards!):
        //   1. Neck collar ring separating Helmet (y >= -0.82) from Pedestal (y < -0.82)
        //   2. Hidden back-spine + crown cut separating left/right back halves (z < -0.05 or top y > 0.85)
        let tc = mesh.geom.tri_count();
        let mut edge_tris: std::collections::HashMap<(u32, u32), Vec<usize>> = std::collections::HashMap::with_capacity(tc * 2);
        let mut tri_c = Vec::with_capacity(tc);
        for t in 0..tc {
            let tb = t * 3;
            let a = mesh.geom.tri_indices[tb];
            let b = mesh.geom.tri_indices[tb + 1];
            let c = mesh.geom.tri_indices[tb + 2];
            tri_c.push([
                (mesh.geom.px[a as usize] + mesh.geom.px[b as usize] + mesh.geom.px[c as usize]) / 3.0,
                (mesh.geom.py[a as usize] + mesh.geom.py[b as usize] + mesh.geom.py[c as usize]) / 3.0,
                (mesh.geom.pz[a as usize] + mesh.geom.pz[b as usize] + mesh.geom.pz[c as usize]) / 3.0,
            ]);
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edge_tris.entry(if u < v { (u, v) } else { (v, u) }).or_default().push(t);
            }
        }
        let hm = mesh.topo.as_ref().unwrap();
        mesh.attrs.edge_seam.resize(hm.total_edge_slots(), false);
        for e in hm.edge_alive.iter_ones() {
            let eu = e as usize;
            let a = hm.edge_v0[eu];
            let b = hm.edge_v1[eu];
            let key = if a < b { (a, b) } else { (b, a) };
            let Some(ts) = edge_tris.get(&key) else { continue; };
            if ts.len() < 2 { continue; }
            let c0 = tri_c[ts[0]];
            let c1 = tri_c[ts[1]];
            let crosses_neck = (c0[1] >= -0.82) != (c1[1] >= -0.82);
            let crosses_back = c0[2] < -0.05 && c1[2] < -0.05 && ((c0[0] >= 0.0) != (c1[0] >= 0.0));
            let crosses_crown = c0[1] > 0.85 && c1[1] > 0.85 && c0[2] < 0.25 && c1[2] < 0.25 && ((c0[0] >= 0.0) != (c1[0] >= 0.0));
            if crosses_neck || crosses_back || crosses_crown {
                mesh.attrs.edge_seam.set(eu, true);
                back_seams += 1;
            }
        }
    }
    let slim_islands = mesh.uv_unwrap_slim(12, 0.025);
    let dist = mesh.uv_compute_distortion();
    let mean_angle_stretch = dist.iter().map(|d| d.angle_stretch).sum::<f32>() / dist.len().max(1) as f32;
    let mean_area_stretch = dist.iter().map(|d| d.area_stretch).sum::<f32>() / dist.len().max(1) as f32;
    println!(
        "  [3] Clean Artist-Seam Tutte + Blender 5 SLIM UV ({back_seams} seam edges -> {slim_islands} clean islands): {:.2} ms (angle={mean_angle_stretch:.4}, area={mean_area_stretch:.4})",
        t_uv.elapsed().as_secs_f64() * 1e3
    );

    // Stage 4: AVX2 BVH8 Mesh Map Baker (All 7 Maps @ 512x512 w/ 8-ray AO & 4px Seam Dilation!)
    let t_bake = Instant::now();
    let baked_maps = bake_mesh_maps(&mut mesh, 512, 512, 8, 4);
    println!(
        "  [4] AVX2 BVH8 Mesh Map Baker (7 maps @ 512x512: AO, Curvature, WorldNormal, Pos, Thickness, BentNrm, ID): {:.2} ms",
        t_bake.elapsed().as_secs_f64() * 1e3
    );

    // Stage 5: Photoshop / Substance Designer & Painter 4-Layer PBR Material Stack!
    let t_mat = Instant::now();
    let mut stack = MaterialLayerStack::new(512, 512);
    stack.set_mesh_maps(baked_maps);

    // Layer 1: Substance Designer Procedural Forged Titanium Plate Graph (3D Triplanar Projected!)
    let base_l = stack.add_procedural_layer("ForgedTitaniumGraph", build_titanium_plate_graph());
    {
        let bl = stack.get_layer_mut(base_l).unwrap();
        bl.anchor_name = Some("TitaniumPanels".into());
        bl.projection = ProjectionMode::Triplanar;
        bl.projection_tiling = 1.15;
        bl.triplanar_hardness = 6.0;
    }

    // Layer 2: Scratched Chrome Edge Wear (Fill Layer + Curvature & 3D Grunge Smart Mask!)
    let wear_l = stack.add_fill_layer("ChromeEdgeWear", [0.84, 0.87, 0.92, 1.0], 0.98, 0.16, 0.62);
    stack.get_layer_mut(wear_l).unwrap().mask.push_effect(
        MaskEffectOp::CurvatureGenerator {
            balance: 0.40,
            contrast: 0.72,
            invert: false,
            grunge_amount: 0.28,
            grunge_scale: 8.0,
            seed: 23,
        },
        LayerBlendMode::Normal,
        0.92,
    );

    // Layer 3: Crevice Grime & Oxide (Fill Layer + Baked AO Smart Mask!)
    let grime_l = stack.add_fill_layer("CreviceGrime", [0.06, 0.05, 0.04, 1.0], 0.05, 0.88, 0.44);
    stack.get_layer_mut(grime_l).unwrap().mask.push_effect(
        MaskEffectOp::AoGenerator {
            balance: 0.46,
            contrast: 0.68,
            invert: false,
            grunge_amount: 0.24,
            grunge_scale: 7.0,
            seed: 31,
        },
        LayerBlendMode::Normal,
        0.85,
    );

    // Layer 4: Multi-Channel 3D Projection Paint Layer (Ray-snapped Glowing Cyan Visor + Gold Crown + Crimson Stripes!)
    mesh.ensure_ray_bvh();
    let paint_l = stack.add_paint_layer("HeroPaint");
    // Glowing cybernetic visor band (raycast onto exact sculpted visor groove surface!)
    for i in 0..28 {
        let t = i as f32 / 27.0;
        let ang = t * 0.92;
        let vy = 0.30 + t * t * 0.06;
        let ro = [ang.sin() * 2.5, vy, ang.cos() * 2.5];
        let rd = [-ang.sin(), 0.0, -ang.cos()];
        let center = mesh
            .raycast(ro, rd, 4.0)
            .map(|h| h.position)
            .unwrap_or([ang.sin() * 0.72, vy, ang.cos() * 0.72]);
        stack.paint_3d_dab(&mesh, paint_l, center, MultiChannelBrush {
            channels: PbrChannelMask::ALL,
            base_color: [0.02, 0.88, 1.0, 1.0],
            metallic: 0.12,
            roughness: 0.08,
            height: 0.32,
            emissive: [0.08, 0.92, 1.25],
            radius: 0.13,
            strength: 1.0,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::X,
            ..Default::default()
        });
    }
    // Burnished gold crown crest & ear-pod accents!
    for i in 0..7 {
        let t = i as f32 / 6.0;
        let cy = 0.72 + t * 0.56 - t * t * 0.18;
        let cz = 0.62 - t * 1.25;
        stack.paint_3d_dab(&mesh, paint_l, [0.0, cy, cz], MultiChannelBrush {
            channels: PbrChannelMask::ALL_SURFACE,
            base_color: [0.95, 0.72, 0.22, 1.0],
            metallic: 0.96,
            roughness: 0.20,
            height: 0.75,
            emissive: [0.0; 3],
            radius: 0.17,
            strength: 0.98,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::NONE,
            ..Default::default()
        });
    }
    stack.paint_3d_dab(&mesh, paint_l, [0.76, 0.22, -0.02], MultiChannelBrush {
        channels: PbrChannelMask::ALL_SURFACE,
        base_color: [0.95, 0.72, 0.22, 1.0],
        metallic: 0.96,
        roughness: 0.22,
        height: 0.70,
        emissive: [0.0; 3],
        radius: 0.24,
        strength: 0.95,
        falloff: FalloffCurve::Smooth,
        symmetry: SymmetryFlags::X,
        ..Default::default()
    });
    // Crisp crimson tactical cheek stripes!
    stack.paint_3d_dab(&mesh, paint_l, [0.42, -0.04, 0.66], MultiChannelBrush {
        channels: PbrChannelMask::ALL_SURFACE,
        base_color: [0.85, 0.12, 0.10, 1.0],
        metallic: 0.25,
        roughness: 0.35,
        height: 0.58,
        emissive: [0.0; 3],
        radius: 0.16,
        strength: 0.95,
        falloff: FalloffCurve::Smooth,
        symmetry: SymmetryFlags::X,
        ..Default::default()
    });
    // Hard-edged thin vertical calibration rectangle painted in 3D all the way down the front center of the face!
    // (Verifies exact 3D-to-UV projection mapping, uniform texel density, and zero UV shearing across the face!)
    stack.paint_3d_box_projection(
        &mesh,
        paint_l,
        [0.0, 0.20, 0.60],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.042, 0.95, 0.85],
        0.15,
        MultiChannelBrush {
            channels: PbrChannelMask::ALL,
            base_color: [1.0, 0.36, 0.02, 1.0],
            metallic: 0.05,
            roughness: 0.25,
            height: 0.62,
            emissive: [0.22, 0.06, 0.0],
            radius: 0.05,
            strength: 1.0,
            falloff: FalloffCurve::Constant,
            symmetry: SymmetryFlags::NONE,
            ..Default::default()
        },
    );
    stack.evaluate_full();
    println!(
        "  [5] Layered PBR Stack (Substance Graph + 2 Smart Masks + Multi-Channel 3D Paint + RNM): {:.2} ms",
        t_mat.elapsed().as_secs_f64() * 1e3
    );

    // Stage 6: Full Blender 5.3 Rigging (Skeleton + Analytical 2-Bone IK + Heat/Paint Weights + DQS!)
    let t_rig = Instant::now();
    let mut skel = Skeleton::new("SentinelRig");
    let b_chest = skel.add_bone("Chest", None, [0.0, -1.32, 0.0], [0.0, -0.78, 0.0], 0.0);
    let b_neck = skel.add_bone("Neck", Some(b_chest), [0.0, -0.78, 0.0], [0.0, -0.20, 0.0], 0.0);
    let b_head = skel.add_bone("Head", Some(b_neck), [0.0, -0.20, 0.0], [0.0, 1.10, 0.0], 0.0);
    // Analytical 2-Bone IK turning & tilting the helmet smoothly toward an off-axis target!
    skel.bones[b_head as usize].constraints.push(BoneConstraint::Ik {
        target_pos: [-0.46, 0.96, 0.34],
        pole_target: Some([0.0, 0.2, 2.0]),
        chain_len: 2,
        iterations: 12,
        allow_stretch: false,
        influence: 1.0,
    });
    mesh.skin_compute_automatic_weights(
        &[
            ([0.0, -1.32, 0.0], [0.0, -0.78, 0.0]),
            ([0.0, -0.78, 0.0], [0.0, -0.20, 0.0]),
            ([0.0, -0.20, 0.0], [0.0, 1.10, 0.0]),
        ],
        6,
    );
    let wp = WeightBrushParams {
        kind: WeightBrushKind::Draw,
        blend: WeightBlendMode::Mix,
        falloff: FalloffCurve::Smooth,
        group: 2,
        mirror_group: Some(2),
        target_weight: 1.0,
        radius: 0.92,
        strength: 0.9,
        auto_normalize: true,
        x_mirror: true,
        ..Default::default()
    };
    mesh.set_mode(MeshMode::Sculpt);
    mesh.weight_paint_dab([0.45, 0.55, 0.25], [0.0, 1.0, 0.0], [0.0; 3], &wp);
    mesh.weight_smooth(2, 0.5, 4, 0.0);
    mesh.weight_normalize_all(None);
    mesh.skin.capture_rest_pose(&mesh.geom);
    let rig_setup_ms = t_rig.elapsed().as_secs_f64() * 1e3;

    // Export clean rest-pose glTF 2.0 GLB before posing for Panel 3.
    let glb_path = out_dir.join("demo_asset.glb");
    let glb_bytes = export_glb(&mesh);
    fs::write(&glb_path, &glb_bytes).expect("write demo_asset.glb");

    // Stage 7: Raytrace Panels 1, 2, 4 in Rest Pose, then evaluate Skeleton IK + Zig SIMD DQS for Panel 3!
    let t_bvh = Instant::now();
    mesh.ensure_ray_bvh();
    let bvh1_ms = t_bvh.elapsed().as_secs_f64() * 1e3;

    let t_ren1 = Instant::now();
    let pw = 512u32;
    let ph = 512u32;
    let cam_pos = [0.85, 0.26, 3.72];
    let cam_target = [0.0, 0.06, 0.0];
    let fov = 42.0;

    let p1 = render_panel(&mesh, None, PanelShader::ClayMatcapAo, pw, ph, cam_pos, cam_target, fov);
    let p2 = render_panel(&mesh, Some(&stack.composite.to_pbr()), PanelShader::LayeredPbr, pw, ph, cam_pos, cam_target, fov);
    let p4 = render_panel(&mesh, None, PanelShader::UvCheckerWire, pw, ph, cam_pos, cam_target, fov);
    let ren1_ms = t_ren1.elapsed().as_secs_f64() * 1e3;

    let t_ik = Instant::now();
    let pose = skel.evaluate();
    mesh.skin.evaluate_dqs(&mut mesh.geom, &mesh.attrs, &mut mesh.dirty, &pose.skin_dqs);
    mesh.ray_bvh.invalidate();
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    let ik_dqs_ms = t_ik.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [6] Skeleton 2-Bone IK + Weight Paint + Zig SIMD DQS Pose: {:.2} ms (IK+DQS={:.2} ms)",
        rig_setup_ms + ik_dqs_ms, ik_dqs_ms
    );

    let t_bvh2 = Instant::now();
    mesh.ensure_ray_bvh();
    println!(
        "  [7] Quantized AVX2 BVH8 Build (rest + posed): {:.2} ms",
        bvh1_ms + t_bvh2.elapsed().as_secs_f64() * 1e3
    );

    let t_ren2 = Instant::now();
    let p3 = render_panel(&mesh, None, PanelShader::WeightHeatmap, pw, ph, cam_pos, cam_target, fov);
    let ren_total_ms = ren1_ms + t_ren2.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [8] AVX2 BVH8 PBR Raytracer (1024x1024, 2x2 MSAA + 8-ray AO = ~37M rays): {:.2} ms",
        ren_total_ms
    );

    // Stitch 1024x1024 4-Panel Showcase PNG
    let full_w = pw * 2;
    let full_h = ph * 2;
    let mut quad = vec![0u8; (full_w * full_h * 4) as usize];
    let blit = |dst: &mut [u8], src: &[u8], ox: u32, oy: u32| {
        for y in 0..ph {
            let so = (y * pw * 4) as usize;
            let doff = (((oy + y) * full_w + ox) * 4) as usize;
            dst[doff..doff + (pw * 4) as usize].copy_from_slice(&src[so..so + (pw * 4) as usize]);
        }
    };
    blit(&mut quad, &p1, 0, 0);
    blit(&mut quad, &p2, pw, 0);
    blit(&mut quad, &p3, 0, ph);
    blit(&mut quad, &p4, pw, ph);
    for y in 0..full_h {
        for x in (pw - 1)..=pw {
            let idx = ((y * full_w + x) * 4) as usize;
            quad[idx..idx + 4].copy_from_slice(&[24, 28, 36, 255]);
        }
    }
    for y in (ph - 1)..=ph {
        for x in 0..full_w {
            let idx = ((y * full_w + x) * 4) as usize;
            quad[idx..idx + 4].copy_from_slice(&[24, 28, 36, 255]);
        }
    }
    draw_label(&mut quad, full_w, full_h, 14, 14, "1. WATERTIGHT SCULPT + AO", 2);
    draw_label(&mut quad, full_w, full_h, pw + 14, 14, "2. LAYERED PBR + SMART MASKS", 2);
    draw_label(&mut quad, full_w, full_h, 14, ph + 14, "3. SKELETON IK + WEIGHTS + DQS", 2);
    draw_label(&mut quad, full_w, full_h, pw + 14, ph + 14, "4. SINGLE-SEAM SLIM UV + WIRE", 2);

    // Stitch 1024x512 4x2 PBR Channel Contact Sheet (`pbr_channels.png`)!
    let cw = 1024u32;
    let ch = 512u32;
    let tw = 256u32;
    let th = 256u32;
    let mut sheet = vec![255u8; (cw * ch * 4) as usize];
    blit_tex_tile(&mut sheet, cw, &stack.composite.base_color, 0, 0, tw, th, true);
    blit_tex_tile(&mut sheet, cw, &stack.composite.metallic.to_tex2d(), tw, 0, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.composite.roughness.to_tex2d(), tw * 2, 0, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.composite.normal.to_tex2d(), tw * 3, 0, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.mesh_maps[&MeshMapKind::AmbientOcclusion].to_tex2d(), 0, th, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.mesh_maps[&MeshMapKind::Curvature].to_tex2d(), tw, th, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.mesh_maps[&MeshMapKind::WorldNormal].to_tex2d(), tw * 2, th, tw, th, false);
    blit_tex_tile(&mut sheet, cw, &stack.composite.emissive.to_tex2d(), tw * 3, th, tw, th, true);
    draw_label(&mut sheet, cw, ch, 8, 8, "BASE COLOR", 1);
    draw_label(&mut sheet, cw, ch, tw + 8, 8, "METALLIC", 1);
    draw_label(&mut sheet, cw, ch, tw * 2 + 8, 8, "ROUGHNESS", 1);
    draw_label(&mut sheet, cw, ch, tw * 3 + 8, 8, "RNM NORMAL", 1);
    draw_label(&mut sheet, cw, ch, 8, th + 8, "BAKED AO", 1);
    draw_label(&mut sheet, cw, ch, tw + 8, th + 8, "BAKED CURVATURE", 1);
    draw_label(&mut sheet, cw, ch, tw * 2 + 8, th + 8, "WORLD NORMAL", 1);
    draw_label(&mut sheet, cw, ch, tw * 3 + 8, th + 8, "EMISSIVE", 1);

    let quad_path = out_dir.join("showcase_quad.png");
    let sheet_path = out_dir.join("pbr_channels.png");
    fs::write(&quad_path, encode_png_rgba8(full_w, full_h, &quad)).expect("write showcase_quad.png");
    fs::write(&sheet_path, encode_png_rgba8(cw, ch, &sheet)).expect("write pbr_channels.png");

    println!("\n=== Headless Studio Showcase Complete in {:.2} ms ===", t_total.elapsed().as_secs_f64() * 1e3);
    println!("  4-Panel Render : {} ({full_w}x{full_h} RGBA8 PNG)", quad_path.display());
    println!("  PBR Channels   : {} ({cw}x{ch} 8-Channel Sheet PNG)", sheet_path.display());
    println!("  3D Asset (glTF): {} ({:.1} KB GLB)", glb_path.display(), glb_bytes.len() as f64 / 1024.0);
}

struct CreatureMatSet {
    base_color: Tex2D,
    normal: Option<Tex2D>,
    aorm: Option<Tex2D>,
    emissive: Option<Tex2D>,
}

fn load_tex_png(path: &std::path::Path, is_srgb: bool) -> Result<Tex2D, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    dittomesh_core::image_io::decode_png(&bytes, is_srgb)
}

fn render_creature_panel(
    mesh: &Mesh,
    tri_uvs: &[[f32; 2]],
    face_mats: Option<&[i32]>,
    mat_slots: &[&CreatureMatSet],
    width: u32,
    height: u32,
) -> Vec<u8> {
    let bb = mesh.geom.aabb;
    let center = [
        0.5 * (bb.min[0] + bb.max[0]),
        0.5 * (bb.min[1] + bb.max[1]),
        0.5 * (bb.min[2] + bb.max[2]),
    ];
    let ext = [
        (bb.max[0] - bb.min[0]).max(1e-3),
        (bb.max[1] - bb.min[1]).max(1e-3),
        (bb.max[2] - bb.min[2]).max(1e-3),
    ];
    let radius = 0.5 * (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt();
    let fov_deg = 36.0f32;
    let dist = radius / (fov_deg * 0.5).to_radians().tan() * 1.15;
    // Hero 3/4 front-right slightly elevated studio view
    let cam_pos = [
        center[0] + dist * 0.62,
        center[1] + dist * 0.28,
        center[2] + dist * 0.78,
    ];
    let cam_target = [center[0], center[1] - ext[1] * 0.03, center[2]];

    let fwd = normalize3([cam_target[0] - cam_pos[0], cam_target[1] - cam_pos[1], cam_target[2] - cam_pos[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);
    let aspect = width as f32 / height as f32;
    let half_h = (fov_deg * 0.5).to_radians().tan();
    let half_w = half_h * aspect;
    let ao_dist = radius * 0.35;
    let ao_eps = radius * 0.002;

    let key_dir = normalize3([0.55, 0.72, 0.58]);
    let fill_dir = normalize3([-0.75, 0.30, 0.55]);
    let rim_dir = normalize3([-0.25, 0.55, -0.80]);
    let ao_dirs: [[f32; 3]; 8] = [
        normalize3([0.52, 0.52, 0.68]),
        normalize3([-0.52, 0.52, 0.68]),
        normalize3([0.52, -0.52, 0.68]),
        normalize3([-0.52, -0.52, 0.68]),
        normalize3([0.80, 0.00, 0.60]),
        normalize3([-0.80, 0.00, 0.60]),
        normalize3([0.00, 0.80, 0.60]),
        normalize3([0.00, -0.80, 0.60]),
    ];

    let mut out = vec![0u8; (width * height * 4) as usize];
    let out_p = out.as_mut_ptr() as usize;
    let wu = width as usize;
    let hu = height as usize;
    let t_max = dist * 4.0;

    parallel_for(hu, 8, |y_beg, y_end| unsafe {
        let dst = out_p as *mut u8;
        for y in y_beg..y_end {
            for x in 0..wu {
                let mut acc = [0.0f32; 3];
                const SUB: [[f32; 2]; 4] = [[0.25, 0.35], [0.75, 0.15], [0.25, 0.85], [0.75, 0.65]];
                for s in &SUB {
                    let u = ((x as f32 + s[0]) / width as f32) * 2.0 - 1.0;
                    let v = 1.0 - ((y as f32 + s[1]) / height as f32) * 2.0;
                    let dir = normalize3([
                        fwd[0] + right[0] * (u * half_w) + up[0] * (v * half_h),
                        fwd[1] + right[1] * (u * half_w) + up[1] * (v * half_h),
                        fwd[2] + right[2] * (u * half_w) + up[2] * (v * half_h),
                    ]);
                    let col = if let Some(h) = mesh.ray_bvh.raycast(&mesh.geom, cam_pos, dir, t_max) {
                        let ti = h.tri_index as usize;
                        let tb = ti * 3;
                        let ia = mesh.geom.tri_indices[tb] as usize;
                        let ib = mesh.geom.tri_indices[tb + 1] as usize;
                        let ic = mesh.geom.tri_indices[tb + 2] as usize;
                        let w1 = h.u;
                        let w2 = h.v;
                        let w0 = (1.0 - w1 - w2).max(0.0);

                        let mut n = normalize3([
                            mesh.geom.nx[ia] * w0 + mesh.geom.nx[ib] * w1 + mesh.geom.nx[ic] * w2,
                            mesh.geom.ny[ia] * w0 + mesh.geom.ny[ib] * w1 + mesh.geom.ny[ic] * w2,
                            mesh.geom.nz[ia] * w0 + mesh.geom.nz[ib] * w1 + mesh.geom.nz[ic] * w2,
                        ]);
                        if dot3(n, dir) > 0.0 { n = [-n[0], -n[1], -n[2]]; }

                        let uv0 = tri_uvs[tb];
                        let uv1 = tri_uvs[tb + 1];
                        let uv2 = tri_uvs[tb + 2];
                        let uv_u = uv0[0] * w0 + uv1[0] * w1 + uv2[0] * w2;
                        // FBX/Blender V=0 is bottom; decoded PNG row 0 is top -> sample at (u, 1 - v).
                        let uv_v = 1.0 - (uv0[1] * w0 + uv1[1] * w1 + uv2[1] * w2);

                        let face_id = mesh.geom.tri_to_face.get(ti).copied().unwrap_or(0) as usize;
                        let slot = face_mats
                            .and_then(|fm| fm.get(face_id).copied())
                            .unwrap_or(0)
                            .max(0) as usize;
                        let mat = mat_slots[slot.min(mat_slots.len() - 1)];

                        let albedo = mat.base_color.sample_clamp(uv_u, uv_v);
                        let (tex_ao, rough, metal) = if let Some(ref aorm) = mat.aorm {
                            let s = aorm.sample_clamp(uv_u, uv_v);
                            (s[0].clamp(0.0, 1.0), s[1].clamp(0.08, 0.98), s[2].clamp(0.0, 1.0))
                        } else {
                            (1.0, 0.55, 0.0)
                        };
                        let emissive = mat
                            .emissive
                            .as_ref()
                            .map(|e| e.sample_clamp(uv_u, uv_v))
                            .unwrap_or([0.0; 4]);

                        // Compute tangent frame + apply tangent-space Normal map
                        let ref_v = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                        let tan_u = normalize3(cross3(ref_v, n));
                        let tan_v = cross3(n, tan_u);
                        let sn = if let Some(ref nmap) = mat.normal {
                            let tn = nmap.sample_clamp(uv_u, uv_v);
                            let tx = (tn[0] * 2.0 - 1.0) * 0.55;
                            let ty = (tn[1] * 2.0 - 1.0) * 0.55;
                            let tz = (tn[2] * 2.0 - 1.0).max(0.25);
                            normalize3([
                                tan_u[0] * tx + tan_v[0] * ty + n[0] * tz,
                                tan_u[1] * tx + tan_v[1] * ty + n[1] * tz,
                                tan_u[2] * tx + tan_v[2] * ty + n[2] * tz,
                            ])
                        } else {
                            n
                        };

                        let ao_orig = [h.position[0] + n[0] * ao_eps, h.position[1] + n[1] * ao_eps, h.position[2] + n[2] * ao_eps];
                        let mut occ = 0.0f32;
                        for ad in &ao_dirs {
                            let rdir = normalize3([
                                tan_u[0] * ad[0] + tan_v[0] * ad[1] + n[0] * ad[2],
                                tan_u[1] * ad[0] + tan_v[1] * ad[1] + n[1] * ad[2],
                                tan_u[2] * ad[0] + tan_v[2] * ad[1] + n[2] * ad[2],
                            ]);
                            if mesh.ray_bvh.any_hit(ao_orig, rdir, ao_dist) {
                                occ += 1.0;
                            }
                        }
                        let ray_ao = 1.0 - 0.45 * (occ / 8.0);
                        let comb_ao = (ray_ao * (0.50 + 0.50 * tex_ao)).clamp(0.18, 1.0);
                        let view_dir = [-dir[0], -dir[1], -dir[2]];
                        let ndv = dot3(sn, view_dir).clamp(0.02, 1.0);
                        let f0 = [
                            0.04 + (albedo[0] - 0.04) * metal,
                            0.04 + (albedo[1] - 0.04) * metal,
                            0.04 + (albedo[2] - 0.04) * metal,
                        ];
                        let fres = (1.0 - ndv).powf(5.0);
                        let spec_pow = (2.0 / (rough * rough * rough * rough).max(0.005) - 2.0).clamp(6.0, 160.0);
                        let spec_norm = (spec_pow + 8.0) / 28.0;
                        let mut rgb = [0.0f32; 3];
                        let lights = [
                            (key_dir, [1.45, 1.40, 1.32]),
                            (fill_dir, [0.48, 0.56, 0.72]),
                            (rim_dir, [0.65, 0.78, 1.05]),
                        ];
                        for &(ldir, lcol) in &lights {
                            // Soft wrapped diffuse to flatter stylized hand-painted creatures!
                            let ndl_raw = dot3(sn, ldir);
                            let ndl = ((ndl_raw + 0.25) / 1.25).clamp(0.0, 1.0);
                            let hv = normalize3([ldir[0] + view_dir[0], ldir[1] + view_dir[1], ldir[2] + view_dir[2]]);
                            let ndh = dot3(sn, hv).max(0.0);
                            let sp = ndh.powf(spec_pow) * spec_norm * ndl_raw.max(0.0);
                            for k in 0..3 {
                                let fk = f0[k] + (1.0 - f0[k]) * fres;
                                let diff = albedo[k] * (1.0 - metal) * ndl;
                                rgb[k] += (diff + fk * sp * 0.25) * lcol[k] * comb_ao;
                            }
                        }
                        for k in 0..3 {
                            rgb[k] += albedo[k] * (1.0 - metal) * 0.26 * comb_ao + emissive[k] * 1.8;
                        }
                        rgb
                    } else {
                        let bg_t = (y as f32 / height as f32).clamp(0.0, 1.0);
                        [0.055 + 0.055 * (1.0 - bg_t), 0.068 + 0.065 * (1.0 - bg_t), 0.095 + 0.095 * (1.0 - bg_t)]
                    };
                    acc[0] += col[0];
                    acc[1] += col[1];
                    acc[2] += col[2];
                }
                let r = srgb_u8(acc[0] * 0.25);
                let g = srgb_u8(acc[1] * 0.25);
                let b = srgb_u8(acc[2] * 0.25);
                let p = dst.add((y * wu + x) * 4);
                *p = r; *p.add(1) = g; *p.add(2) = b; *p.add(3) = 255;
            }
        }
    });
    out
}

fn run_witchy_creatures_showcase(creatures_root: &std::path::Path, out_dir: &std::path::Path) {
    use dittomesh_core::{EditTransformSession, io_scene};

    fs::create_dir_all(out_dir).expect("create output dir");
    let t_all = Instant::now();
    println!("=== dittomesh Real Production Asset Stress Test & Showcase (Witchy Creatures) ===");
    println!("Source: {}", creatures_root.display());

    struct CreatureSpec<'a> {
        label: &'a str,
        rel_dir: &'a str,
        fbx: &'a str,
        main_prefix: &'a str,
        acc_prefix: Option<(&'a str, &'a str)>, // (material_name_substr, file_prefix)
    }

    let specs = [
        CreatureSpec { label: "SPIRIT DEER (4K+16B)", rel_dir: "spirit_creatures\\spiritdeer", fbx: "spiritdeer.fbx", main_prefix: "spiritdeer_main", acc_prefix: None },
        CreatureSpec { label: "BUMBLEBEAR (7 MESHES)", rel_dir: "bumblebear", fbx: "bumlebear.fbx", main_prefix: "bumlebear_main", acc_prefix: Some(("access", "bumlebear_accessories")) },
        CreatureSpec { label: "KINDLEKAT (5 MESHES)", rel_dir: "kindlekat", fbx: "kindlekat.fbx", main_prefix: "kindlekat_main", acc_prefix: Some(("access", "kindlekat_accessories")) },
        CreatureSpec { label: "ROCKCRAB (3 MESHES)", rel_dir: "elemental\\rockcrab", fbx: "rockcrab.fbx", main_prefix: "rockcrab_MI_rockcrab", acc_prefix: None },
        CreatureSpec { label: "PEACOCK (2 MATS)", rel_dir: "peacock", fbx: "peacock.fbx", main_prefix: "peacock_main", acc_prefix: Some(("tail", "peacock_tail")) },
        CreatureSpec { label: "TREX SKELLING", rel_dir: "skellings\\trex", fbx: "trex.fbx", main_prefix: "trex_main", acc_prefix: None },
    ];

    let pw = 512u32;
    let ph = 512u32;
    let full_w = pw * 3;
    let full_h = ph * 2;
    let mut sheet = vec![24u8; (full_w * full_h * 4) as usize];

    for (idx, sp) in specs.iter().enumerate() {
        let dir = creatures_root.join(sp.rel_dir);
        let fbx_path = dir.join(sp.fbx);
        let fbx_bytes = fs::read(&fbx_path).unwrap_or_else(|e| panic!("failed to read {}: {e}", fbx_path.display()));
        let t_fbx = Instant::now();
        let mut asset = io_scene::import_fbx_binary(&fbx_bytes)
            .unwrap_or_else(|e| panic!("import_fbx_binary({}) failed: {e}", fbx_path.display()));
        let fbx_ms = t_fbx.elapsed().as_secs_f64() * 1e3;

        let t_png = Instant::now();
        let load_mat = |prefix: &str| -> CreatureMatSet {
            let bc = load_tex_png(&dir.join(format!("{prefix}_BaseColor.png")), true)
                .unwrap_or_else(|e| panic!("BaseColor PNG failed for {prefix}: {e}"));
            let nrm = load_tex_png(&dir.join(format!("{prefix}_Normal.png")), false).ok();
            let aorm = load_tex_png(&dir.join(format!("{prefix}_AORM.png")), false).ok();
            let emi = load_tex_png(&dir.join(format!("{prefix}_Emissive.png")), true).ok();
            CreatureMatSet { base_color: bc, normal: nrm, aorm, emissive: emi }
        };
        let main_mat = load_mat(sp.main_prefix);
        let acc_mat = sp.acc_prefix.map(|(_, pfx)| load_mat(pfx));
        let png_ms = t_png.elapsed().as_secs_f64() * 1e3;

        // Map FBX material_names -> slot textures cleanly
        let mut slot_refs: Vec<&CreatureMatSet> = Vec::new();
        if asset.material_names.is_empty() {
            slot_refs.push(&main_mat);
        } else {
            for mname in &asset.material_names {
                let lower = mname.to_lowercase();
                if let (Some((sub, _)), Some(am)) = (sp.acc_prefix, &acc_mat) {
                    if lower.contains(sub) {
                        slot_refs.push(am);
                        continue;
                    }
                }
                slot_refs.push(&main_mat);
            }
        }

        let mesh = &mut asset.mesh;
        mesh.ensure_ray_bvh();
        let vc = mesh.geom.vertex_count();
        let tc = mesh.geom.tri_count();
        let bones = asset.skeleton.as_ref().map_or(0, |s| s.bones.len());
        let has_weights = mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4).is_some();
        let audit = mesh.audit_mesh();

        // Kernel Stress Tests on Real Asset:
        // 1) Raycast benchmark (1000 rays)
        let bb = mesh.geom.aabb;
        let ctr = [0.5 * (bb.min[0] + bb.max[0]), 0.5 * (bb.min[1] + bb.max[1]), 0.5 * (bb.min[2] + bb.max[2])];
        let rad = 0.5 * ((bb.max[0] - bb.min[0]).powi(2) + (bb.max[1] - bb.min[1]).powi(2) + (bb.max[2] - bb.min[2]).powi(2)).sqrt();
        let t_ray = Instant::now();
        let mut rhits = 0u32;
        for r in 0..1000 {
            let ang = r as f32 * 0.006283;
            let o = [ctr[0] + ang.cos() * rad * 2.0, ctr[1], ctr[2] + ang.sin() * rad * 2.0];
            let d = [-ang.cos(), 0.0, -ang.sin()];
            if mesh.ray_bvh.raycast(&mesh.geom, o, d, rad * 5.0).is_some() { rhits += 1; }
        }
        let ray_us = t_ray.elapsed().as_secs_f64() * 1e6 / 1000.0;

        // 2) Render beauty panel BEFORE destructive tests (using original rest pose & exact corner UVs!)
        let tri_uvs = mesh.extract_triangle_uvs();
        let face_mats = mesh.attrs.get_i32(AttrDomain::Face, semantic::MATERIAL_SLOT);
        let t_ren = Instant::now();
        let panel = render_creature_panel(mesh, &tri_uvs, face_mats, &slot_refs, pw, ph);
        let ren_ms = t_ren.elapsed().as_secs_f64() * 1e3;

        // 3) O(touched) Edit Gizmo Drag + Undo/Redo roundtrip!
        mesh.geom.ensure_vert_tris();
        mesh.attrs.vert_select.resize(vc, false);
        for v in 0..vc.min(64) { mesh.attrs.vert_select.set(v, true); }
        let mut sess = EditTransformSession::default();
        sess.begin(mesh);
        let t_drag = Instant::now();
        let dmat: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 1.0, 0.0, 1.0];
        sess.update(mesh, &dmat);
        let drag_us = t_drag.elapsed().as_secs_f64() * 1e6;
        sess.cancel(mesh);

        // 4) Real FBX Skeleton + Cluster Skin Weights -> Zig DQS Skinning frame test!
        let skin_ms = if let (Some(skel), true) = (asset.skeleton.as_mut(), has_weights) {
            let mut m_skin = mesh.clone();
            m_skin.capture_skin_rest_pose();
            if skel.bones.len() > 2 {
                skel.bones[1].pose_rotation = dittomesh_core::rigging::quat_from_axis_angle([0.0, 0.0, 1.0], 0.25);
            }
            let t_sk = Instant::now();
            let pose = skel.evaluate();
            m_skin.evaluate_skin_dqs(&pose.skin_dqs);
            m_skin.geom.recompute_normals_full();
            let ms = t_sk.elapsed().as_secs_f64() * 1e3;
            assert!(m_skin.geom.px.iter().all(|v| v.is_finite()), "NaN after DQS skinning {}", sp.label);
            ms
        } else {
            0.0
        };

        // 5) glTF 2.0 .glb Export -> Re-Import roundtrip!
        let t_glb = Instant::now();
        let glb = io_scene::export_glb_scene(mesh, asset.skeleton.as_ref(), &[]);
        let reimp = io_scene::import_glb_scene(&glb).expect("GLB roundtrip on creature");
        let glb_ms = t_glb.elapsed().as_secs_f64() * 1e3;
        assert_eq!(reimp.mesh.geom.vertex_count(), vc);
        assert_eq!(reimp.mesh.geom.tri_count(), tc);

        println!(
            "  [{}/6] {:22} | verts={:6} tris={:6} bones={:2} weights={} mats={:?}",
            idx + 1, sp.label, vc, tc, bones, has_weights, asset.material_names
        );
        println!(
            "        FBX={fbx_ms:.1}ms PNG({}x{})={png_ms:.1}ms Ray={ray_us:.2}us({rhits}/1k) Drag64v={drag_us:.1}us DQS+Nrm={skin_ms:.2}ms GLB-RT={glb_ms:.1}ms Render={ren_ms:.1}ms | bnd_e={} nm_e={}",
            main_mat.base_color.width, main_mat.base_color.height, audit.boundary_edges, audit.non_manifold_edges
        );

        let col_i = (idx as u32) % 3;
        let row_i = (idx as u32) / 3;
        let ox = col_i * pw;
        let oy = row_i * ph;
        for y in 0..ph {
            let so = (y * pw * 4) as usize;
            let doff = (((oy + y) * full_w + ox) * 4) as usize;
            sheet[doff..doff + (pw * 4) as usize].copy_from_slice(&panel[so..so + (pw * 4) as usize]);
        }
        draw_label(&mut sheet, full_w, full_h, ox + 12, oy + 12, sp.label, 2);
    }

    let out_png = out_dir.join("witchy_creatures_showcase.png");
    fs::write(&out_png, encode_png_rgba8(full_w, full_h, &sheet)).expect("write witchy_creatures_showcase.png");
    println!("\n=== Witchy Creatures Showcase Complete in {:.2} ms ===", t_all.elapsed().as_secs_f64() * 1e3);
    println!("  Contact Sheet: {} ({full_w}x{full_h} RGBA8 PNG)", out_png.display());
}

fn render_clay_panel(mesh: &mut Mesh, width: u32, height: u32, show_edges: bool) -> Vec<u8> {
    mesh.ensure_ray_bvh();
    let cam_pos = [3.15f32, 2.35, 3.35];
    let cam_target = [0.0f32, 0.0, 0.0];
    let fwd = normalize3([cam_target[0] - cam_pos[0], cam_target[1] - cam_pos[1], cam_target[2] - cam_pos[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);
    let aspect = width as f32 / height as f32;
    let half_h = (34.0f32 * 0.5).to_radians().tan();
    let half_w = half_h * aspect;

    let key_dir = normalize3([0.55, 0.78, 0.50]);
    let fill_dir = normalize3([-0.72, 0.28, 0.62]);
    let rim_dir = normalize3([-0.30, 0.50, -0.82]);

    let mut out = vec![0u8; (width * height * 4) as usize];
    let out_p = out.as_mut_ptr() as usize;
    let wu = width as usize;
    let hu = height as usize;

    parallel_for(hu, 8, |y_beg, y_end| unsafe {
        let dst = out_p as *mut u8;
        for y in y_beg..y_end {
            for x in 0..wu {
                let mut acc = [0.0f32; 3];
                const SUB: [[f32; 2]; 4] = [[0.25, 0.35], [0.75, 0.15], [0.25, 0.85], [0.75, 0.65]];
                for s in &SUB {
                    let u = ((x as f32 + s[0]) / width as f32) * 2.0 - 1.0;
                    let v = 1.0 - ((y as f32 + s[1]) / height as f32) * 2.0;
                    let dir = normalize3([
                        fwd[0] + right[0] * (u * half_w) + up[0] * (v * half_h),
                        fwd[1] + right[1] * (u * half_w) + up[1] * (v * half_h),
                        fwd[2] + right[2] * (u * half_w) + up[2] * (v * half_h),
                    ]);
                    let col = if let Some(h) = mesh.ray_bvh.raycast(&mesh.geom, cam_pos, dir, 20.0) {
                        let ti = h.tri_index as usize;
                        let tb = ti * 3;
                        let ia = mesh.geom.tri_indices[tb] as usize;
                        let ib = mesh.geom.tri_indices[tb + 1] as usize;
                        let ic = mesh.geom.tri_indices[tb + 2] as usize;
                        let w1 = h.u;
                        let w2 = h.v;
                        let w0 = (1.0 - w1 - w2).max(0.0);

                        // Flat-vs-smooth blend: preserve crisp corners on raw/subdivided cube while shading smooth clay.
                        let p0 = [mesh.geom.px[ia], mesh.geom.py[ia], mesh.geom.pz[ia]];
                        let p1 = [mesh.geom.px[ib], mesh.geom.py[ib], mesh.geom.pz[ib]];
                        let p2 = [mesh.geom.px[ic], mesh.geom.py[ic], mesh.geom.pz[ic]];
                        let fn_ = normalize3(cross3(
                            [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                            [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
                        ));
                        let cn = |vi: usize| -> [f32; 3] {
                            let vn = [mesh.geom.nx[vi], mesh.geom.ny[vi], mesh.geom.nz[vi]];
                            if dot3(fn_, vn) < 0.766 { fn_ } else { vn }
                        };
                        let na = cn(ia);
                        let nb = cn(ib);
                        let nc = cn(ic);
                        let mut n = normalize3([
                            na[0] * w0 + nb[0] * w1 + nc[0] * w2,
                            na[1] * w0 + nb[1] * w1 + nc[1] * w2,
                            na[2] * w0 + nb[2] * w1 + nc[2] * w2,
                        ]);
                        if dot3(n, dir) > 0.0 {
                            n = [-n[0], -n[1], -n[2]];
                        }
                        let view = [-dir[0], -dir[1], -dir[2]];
                        let ndl_key = dot3(n, key_dir).max(0.0);
                        let ndl_fill = dot3(n, fill_dir).max(0.0);
                        let ndl_rim = (1.0 - dot3(n, view).max(0.0)).powf(2.5) * dot3(n, rim_dir).max(0.15);
                        let h_vec = normalize3([key_dir[0] + view[0], key_dir[1] + view[1], key_dir[2] + view[2]]);
                        let spec = dot3(n, h_vec).max(0.0).powf(28.0) * 0.22;

                        // Neutral warm studio clay (no purple tint!)
                        let base = [0.64f32, 0.62, 0.59];
                        let mut c = [
                            base[0] * (0.20 + 0.72 * ndl_key + 0.24 * ndl_fill) + 0.18 * ndl_rim + spec,
                            base[1] * (0.20 + 0.70 * ndl_key + 0.26 * ndl_fill) + 0.20 * ndl_rim + spec,
                            base[2] * (0.22 + 0.66 * ndl_key + 0.30 * ndl_fill) + 0.24 * ndl_rim + spec,
                        ];
                        if show_edges {
                            let min_b = w0.min(w1).min(w2);
                            if min_b < 0.018 {
                                let k = (min_b / 0.018).clamp(0.0, 1.0);
                                for ch in 0..3 {
                                    c[ch] = c[ch] * (0.55 + 0.45 * k);
                                }
                            }
                        }
                        c
                    } else {
                        let bg_t = (y as f32 / height as f32).clamp(0.0, 1.0);
                        [0.095 + 0.025 * (1.0 - bg_t), 0.100 + 0.025 * (1.0 - bg_t), 0.110 + 0.028 * (1.0 - bg_t)]
                    };
                    acc[0] += col[0];
                    acc[1] += col[1];
                    acc[2] += col[2];
                }
                let off = (y * wu + x) * 4;
                for ch in 0..3 {
                    let lin = (acc[ch] * 0.25).clamp(0.0, 1.0);
                    let srgb = (lin / (lin + 0.82) * 1.45).clamp(0.0, 1.0).powf(1.0 / 2.2);
                    *dst.add(off + ch) = (srgb * 255.0).round() as u8;
                }
                *dst.add(off + 3) = 255;
            }
        }
    });
    out
}

fn run_sculpt_proof(out_dir: &PathBuf) {
    fs::create_dir_all(out_dir).expect("create output directory");
    let pw = 512u32;
    let ph = 512u32;
    let full_w = pw * 3;
    let mut sheet = vec![0u8; (full_w * ph * 4) as usize];

    // Panel 1: Simple Subdivide (exact sharp cube, zero rounding!)
    let mut cube_sub = primitives::make_cube(2.0);
    cube_sub.subdivide_simple(2);
    let a_sub = cube_sub.audit_mesh();
    println!(
        "Panel 1 [Simple Subdivide]: verts={} tris={} watertight={} vol={:.4} area={:.4}",
        a_sub.vertex_count, a_sub.tri_count, a_sub.is_watertight, a_sub.signed_volume, a_sub.surface_area
    );
    let p1 = render_clay_panel(&mut cube_sub, pw, ph, true);

    // Panel 2: Dyntopo Sculpt on raw 8-vertex Cube (Draw + Clay + Inflate + Smooth strokes!)
    let mut cube = primitives::make_cube(2.0);
    cube.set_mode(MeshMode::Sculpt);
    let strokes: [(BrushKind, f32, f32, [f32; 3], [f32; 3], [f32; 3]); 4] = [
        // 1. Draw curved ridge on +Z face
        (BrushKind::Draw, 0.52, 0.65, [-0.55, -0.35, 5.0], [0.55, 0.40, 5.0], [0.0, 0.0, -1.0]),
        // 2. Clay build-up on +X face
        (BrushKind::Clay, 0.48, 0.70, [5.0, -0.45, -0.35], [5.0, 0.45, 0.35], [-1.0, 0.0, 0.0]),
        // 3. Inflate dome on +Y top face
        (BrushKind::Inflate, 0.50, 0.60, [-0.30, 5.0, -0.25], [0.30, 5.0, 0.25], [0.0, -1.0, 0.0]),
        // 4. Smooth pass across +Z ridge
        (BrushKind::Smooth, 0.55, 0.45, [-0.50, -0.30, 5.0], [0.50, 0.35, 5.0], [0.0, 0.0, -1.0]),
    ];
    for (kind, radius, strength, start_o, end_o, dir) in strokes {
        let detail = (radius * 0.16).clamp(0.04, 0.12);
        if let Some(h0) = cube.raycast(start_o, dir, 20.0) {
            cube.dyntopo_refine_in_sphere(h0.position, radius, detail);
            cube.begin_sculpt_stroke(kind, h0.position);
            let params = BrushParams { kind, radius, strength, falloff: FalloffCurve::Smooth, ..Default::default() };
            cube.sculpt_dab(h0.position, h0.normal, params);
            for step in 1..=12 {
                let t = step as f32 / 12.0;
                let ro = [
                    start_o[0] + (end_o[0] - start_o[0]) * t,
                    start_o[1] + (end_o[1] - start_o[1]) * t,
                    start_o[2] + (end_o[2] - start_o[2]) * t,
                ];
                if let Some(h) = cube.raycast(ro, dir, 20.0) {
                    cube.dyntopo_refine_in_sphere(h.position, radius, detail);
                    cube.sculpt_stroke_to(h.position, h.normal, params, 0.15);
                }
            }
            cube.end_sculpt_stroke();
        }
    }
    let a_sc = cube.audit_mesh();
    println!(
        "Panel 2 [Dyntopo Sculpt]:   verts={} tris={} bnd={} nm={} degen={} watertight={} undo_steps={}",
        a_sc.vertex_count, a_sc.tri_count, a_sc.boundary_edges, a_sc.non_manifold_edges, a_sc.degenerate_tris, a_sc.is_watertight, cube.undo.undo_len()
    );
    let p2 = render_clay_panel(&mut cube, pw, ph, false);

    // Panel 3: After Ctrl+Z (undo all 4 strokes back to exact 8-vertex Cube!)
    while cube.undo() {}
    let a_un = cube.audit_mesh();
    println!(
        "Panel 3 [After Ctrl+Z]:     verts={} tris={} watertight={} vol={:.4} area={:.4}",
        a_un.vertex_count, a_un.tri_count, a_un.is_watertight, a_un.signed_volume, a_un.surface_area
    );
    let p3 = render_clay_panel(&mut cube, pw, ph, true);

    let panels = [
        (&p1, "1. SIMPLE SUBDIVIDE"),
        (&p2, "2. DYNTOPO SCULPT"),
        (&p3, "3. AFTER CTRL-Z UNDO"),
    ];
    for (idx, (panel, label)) in panels.iter().enumerate() {
        let ox = idx as u32 * pw;
        for y in 0..ph {
            let so = (y * pw * 4) as usize;
            let doff = ((y * full_w + ox) * 4) as usize;
            sheet[doff..doff + (pw * 4) as usize].copy_from_slice(&panel[so..so + (pw * 4) as usize]);
        }
        draw_label(&mut sheet, full_w, ph, ox + 14, 14, label, 2);
    }

    let out_png = out_dir.join("dyntopo_sculpt_proof.png");
    fs::write(&out_png, encode_png_rgba8(full_w, ph, &sheet)).expect("write dyntopo_sculpt_proof.png");
    println!("Wrote {}", out_png.display());
}
