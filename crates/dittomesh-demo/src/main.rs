//! Headless Zero-Dependency Showcase Demo for `dittomesh` (Rust + Zig AVX2/SIMD).
//!
//! Runs a complete end-to-end production 3D pipeline headlessly:
//!   1. Procedural base + Surface Nets Voxel Remesh (watertight all-quad manifold) + Mesh Audit
//!   2. Multi-brush Sculpting with X-Symmetry + Non-Destructive Sculpt Layers
//!   3. Auto-Seam + Smart UV / Blender 5 SLIM Minimum-Stretch UV Unwrap + Distortion Audit
//!   4. Dirty Vertex Colors (cavity/AO) + 3D-to-2D UDIM Texture Projection Paint + Seam Dilation
//!   5. Automatic Heat-Diffusion Skinning + PBVH Weight Paint (Auto-Normalize + X-Mirror) + DQS Pose
//!   6. Multi-threaded AVX2 BVH8 Raytracer rendering a 1024x1024 4-panel showcase PNG + UV atlas PNG + GLB!

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use dittomesh_core::attr::{AttrColumn, AttrDomain, semantic};
use dittomesh_core::io::export_glb;
use dittomesh_core::pool::parallel_for;
use dittomesh_core::{
    BrushKind, BrushParams, DualQuat, FalloffCurve, Mesh, MeshMode, PaintBlendMode, PaintBrushKind,
    PaintBrushParams, SymmetryFlags, UdimTextureSet, WeightBlendMode, WeightBrushKind,
    WeightBrushParams, primitives,
};

// ============================================================================
// Minimal Zero-Dependency Standard RGBA8 PNG Encoder (DEFLATE Stored Blocks)
// ============================================================================

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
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
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0); // PNG filter type 0 (None)
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Wrap raw scanlines in valid zlib stream using uncompressed DEFLATE stored blocks (max 65535B each).
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = (pos + 65535).min(raw.len());
        let len = (end - pos) as u16;
        let is_final = end == raw.len();
        zlib.push(if is_final { 0x01 } else { 0x00 });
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
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    push_png_chunk(&mut png, b"IDAT", &zlib);
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}

// ============================================================================
// Tiny 5x7 Pixel Font for Crisp Panel Labels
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
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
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
    // Translucent dark badge behind label
    for y in y0..(y0 + box_h).min(img_h) {
        for x in x0..(x0 + box_w).min(img_w) {
            let idx = ((y * img_w + x) * 4) as usize;
            buf[idx] = (buf[idx] as u32 * 35 / 100) as u8;
            buf[idx + 1] = (buf[idx + 1] as u32 * 38 / 100) as u8;
            buf[idx + 2] = (buf[idx + 2] as u32 * 44 / 100) as u8;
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
                                buf[idx] = 245;
                                buf[idx + 1] = 247;
                                buf[idx + 2] = 252;
                                buf[idx + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Vector Math & Colormap Helpers
// ============================================================================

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
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let a = normalize3(axis);
    let half = 0.5 * angle_rad;
    let s = half.sin();
    [a[0] * s, a[1] * s, a[2] * s, half.cos()]
}

/// Classic Blender Weight Paint heatmap: 0.0=Blue -> 0.25=Cyan -> 0.5=Green -> 0.75=Yellow -> 1.0=Red.
fn weight_heatmap(w: f32) -> [f32; 3] {
    let t = w.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t * 4.0;
        [0.04, 0.08 + 0.75 * u, 0.55 + 0.40 * u]
    } else if t < 0.50 {
        let u = (t - 0.25) * 4.0;
        [0.04, 0.83 + 0.12 * u, 0.95 * (1.0 - u) + 0.12 * u]
    } else if t < 0.75 {
        let u = (t - 0.50) * 4.0;
        [0.04 + 0.92 * u, 0.95, 0.12 * (1.0 - u)]
    } else {
        let u = (t - 0.75) * 4.0;
        [0.96, 0.95 * (1.0 - u) + 0.10 * u, 0.04]
    }
}

fn srgb_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (c * 255.0 + 0.5) as u8
}

// ============================================================================
// Multi-Threaded AVX2 BVH8 Software Raytracer (Powered by dittomesh's RayBvh!)
// ============================================================================

#[derive(Clone, Copy)]
enum PanelShader {
    ClayMatcapAo,
    PaintedAlbedo,
    WeightHeatmap,
    UvCheckerWire,
}

fn render_panel(
    mesh: &Mesh,
    canvas: Option<&UdimTextureSet>,
    shader: PanelShader,
    width: u32,
    height: u32,
    cam_pos: [f32; 3],
    cam_target: [f32; 3],
    fov_deg: f32,
) -> Vec<u8> {
    let fwd = normalize3([
        cam_target[0] - cam_pos[0],
        cam_target[1] - cam_pos[1],
        cam_target[2] - cam_pos[2],
    ]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);
    let aspect = width as f32 / height as f32;
    let half_h = (fov_deg.to_radians() * 0.5).tan();
    let half_w = half_h * aspect;

    let corner_uvs = mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0);
    let vert_uvs = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    let vert_colors = mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::COLOR0);
    let skin_bones = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
        Some(AttrColumn::U16x4(v)) => Some(v.as_slice()),
        _ => None,
    };
    let skin_weights = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
        Some(AttrColumn::Vec4(v)) => Some(v.as_slice()),
        _ => None,
    };

    // Studio 3-point lighting + 8 deterministic hemisphere AO directions.
    let key_dir = normalize3([0.55, 0.72, 0.65]);
    let fill_dir = normalize3([-0.75, 0.25, 0.45]);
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
    let w_usize = width as usize;
    let h_usize = height as usize;

    parallel_for(h_usize, 8, |y_beg, y_end| unsafe {
        let dst = out_p as *mut u8;
        for y in y_beg..y_end {
            for x in 0..w_usize {
                let mut acc = [0.0f32; 3];
                // 2x2 rotated-grid MSAA for razor-sharp silhouettes and crisp wireframes!
                const SUB: [[f32; 2]; 4] = [
                    [0.25, 0.35],
                    [0.75, 0.15],
                    [0.25, 0.85],
                    [0.75, 0.65],
                ];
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

                        // Smooth vertex normal interpolation
                        let mut n = normalize3([
                            mesh.geom.nx[ia] * w0 + mesh.geom.nx[ib] * w1 + mesh.geom.nx[ic] * w2,
                            mesh.geom.ny[ia] * w0 + mesh.geom.ny[ib] * w1 + mesh.geom.ny[ic] * w2,
                            mesh.geom.nz[ia] * w0 + mesh.geom.nz[ib] * w1 + mesh.geom.nz[ic] * w2,
                        ]);
                        if dot3(n, dir) > 0.0 {
                            n = [-n[0], -n[1], -n[2]];
                        }

                        // Tangent basis around smooth normal for 8-ray cosine-hemisphere AO!
                        let ref_v = if n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
                        let tan_u = normalize3(cross3(ref_v, n));
                        let tan_v = cross3(n, tan_u);
                        let ao_orig = [
                            h.position[0] + n[0] * 0.004,
                            h.position[1] + n[1] * 0.004,
                            h.position[2] + n[2] * 0.004,
                        ];
                        let mut occ = 0.0f32;
                        for ad in &ao_dirs {
                            let rdir = normalize3([
                                tan_u[0] * ad[0] + tan_v[0] * ad[1] + n[0] * ad[2],
                                tan_u[1] * ad[0] + tan_v[1] * ad[1] + n[1] * ad[2],
                                tan_u[2] * ad[0] + tan_v[2] * ad[1] + n[2] * ad[2],
                            ]);
                            if mesh.ray_bvh.raycast(&mesh.geom, ao_orig, rdir, 0.55).is_some() {
                                occ += 1.0;
                            }
                        }
                        let ao = 1.0 - 0.62 * (occ / 8.0);

                        let view_dir = [-dir[0], -dir[1], -dir[2]];
                        let n_key = dot3(n, key_dir).max(0.0);
                        let n_fill = dot3(n, fill_dir).max(0.0);
                        let n_rim = (1.0 - dot3(n, view_dir).max(0.0)).powf(2.6)
                            * (0.35 + 0.65 * dot3(n, rim_dir).max(0.0));
                        let half_v = normalize3([
                            key_dir[0] + view_dir[0],
                            key_dir[1] + view_dir[1],
                            key_dir[2] + view_dir[2],
                        ]);
                        let spec = dot3(n, half_v).max(0.0).powf(36.0);

                        // Sample interpolated UV if present
                        let uv = if let Some(cuv) = corner_uvs {
                            if tb + 2 < cuv.len() {
                                [
                                    cuv[tb][0] * w0 + cuv[tb + 1][0] * w1 + cuv[tb + 2][0] * w2,
                                    cuv[tb][1] * w0 + cuv[tb + 1][1] * w1 + cuv[tb + 2][1] * w2,
                                ]
                            } else {
                                [0.0, 0.0]
                            }
                        } else if let Some(vuv) = vert_uvs {
                            [
                                vuv[ia][0] * w0 + vuv[ib][0] * w1 + vuv[ic][0] * w2,
                                vuv[ia][1] * w0 + vuv[ib][1] * w1 + vuv[ic][1] * w2,
                            ]
                        } else {
                            [0.0, 0.0]
                        };

                        match shader {
                            PanelShader::ClayMatcapAo => {
                                // Warm ZBrush-style terracotta clay matcap + raytraced AO
                                let clay = [0.68, 0.34, 0.24];
                                let lit = 0.20 * ao + 0.78 * n_key * ao + 0.24 * n_fill * ao;
                                [
                                    clay[0] * lit + 0.22 * spec + 0.20 * n_rim,
                                    clay[1] * lit + 0.19 * spec + 0.22 * n_rim,
                                    clay[2] * lit + 0.17 * spec + 0.26 * n_rim,
                                ]
                            }
                            PanelShader::PaintedAlbedo => {
                                let tex = canvas
                                    .and_then(|c| c.sample_uv(uv[0], uv[1]))
                                    .unwrap_or([0.5, 0.5, 0.5, 1.0]);
                                // Modulate subtly with dirty cavity vertex colors for crisp crevice depth!
                                let cav = if let Some(vc) = vert_colors {
                                    let c = vc[ia][0] * w0 + vc[ib][0] * w1 + vc[ic][0] * w2;
                                    0.65 + 0.35 * c
                                } else {
                                    1.0
                                };
                                let lit = (0.24 + 0.76 * n_key + 0.26 * n_fill) * ao * cav;
                                [
                                    tex[0] * lit + 0.28 * spec + 0.16 * n_rim,
                                    tex[1] * lit + 0.28 * spec + 0.20 * n_rim,
                                    tex[2] * lit + 0.30 * spec + 0.26 * n_rim,
                                ]
                            }
                            PanelShader::WeightHeatmap => {
                                // Show Head bone (group 2) weight heatmap on the DQS-posed mesh!
                                let sample_w = |vi: usize| -> f32 {
                                    if let (Some(sb), Some(sw)) = (skin_bones, skin_weights) {
                                        for k in 0..4 {
                                            if sb[vi][k] == 2 {
                                                return sw[vi][k];
                                            }
                                        }
                                    }
                                    0.0
                                };
                                let w = sample_w(ia) * w0 + sample_w(ib) * w1 + sample_w(ic) * w2;
                                let hm = weight_heatmap(w);
                                let lit = (0.34 + 0.66 * n_key + 0.22 * n_fill) * (0.45 + 0.55 * ao);
                                [
                                    hm[0] * lit + 0.14 * spec + 0.14 * n_rim,
                                    hm[1] * lit + 0.14 * spec + 0.16 * n_rim,
                                    hm[2] * lit + 0.16 * spec + 0.20 * n_rim,
                                ]
                            }
                            PanelShader::UvCheckerWire => {
                                // Crisp UV calibration checkerboard + subtle topology wireframe!
                                let su = (uv[0] * 18.0).floor() as i32;
                                let sv = (uv[1] * 18.0).floor() as i32;
                                let checker = ((su + sv) & 1) == 0;
                                let hue_u = uv[0].clamp(0.0, 1.0);
                                let hue_v = uv[1].clamp(0.0, 1.0);
                                let mut base = if checker {
                                    [0.82 * (0.55 + 0.45 * hue_u), 0.78 * (0.45 + 0.55 * hue_v), 0.85 * (0.85 - 0.45 * hue_u)]
                                } else {
                                    [0.14, 0.17, 0.23]
                                };
                                // Subtle quad/tri edge wireframe via minimum barycentric coordinate
                                let edge_d = w0.min(w1).min(w2);
                                if edge_d < 0.045 {
                                    let wf = 1.0 - (edge_d / 0.045);
                                    base[0] = base[0] * (1.0 - 0.55 * wf) + 0.06 * (0.55 * wf);
                                    base[1] = base[1] * (1.0 - 0.55 * wf) + 0.08 * (0.55 * wf);
                                    base[2] = base[2] * (1.0 - 0.55 * wf) + 0.12 * (0.55 * wf);
                                }
                                let lit = (0.30 + 0.70 * n_key + 0.24 * n_fill) * (0.50 + 0.50 * ao);
                                [
                                    base[0] * lit + 0.12 * spec + 0.14 * n_rim,
                                    base[1] * lit + 0.12 * spec + 0.16 * n_rim,
                                    base[2] * lit + 0.14 * spec + 0.18 * n_rim,
                                ]
                            }
                        }
                    } else {
                        // Clean radial studio backdrop gradient
                        let grad = (1.0 - (y as f32 / height as f32)).clamp(0.0, 1.0);
                        let radial = (1.0 - (u * u + v * v) * 0.25).clamp(0.4, 1.0);
                        let b = (0.045 + 0.055 * grad) * radial;
                        [b * 0.90, b * 0.98, b * 1.18]
                    };
                    acc[0] += col[0];
                    acc[1] += col[1];
                    acc[2] += col[2];
                }
                let idx = (y * w_usize + x) * 4;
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
// Stylized Sculpted Guardian Bust Pipeline (100% Real dittomesh Kernel Calls)
// ============================================================================

fn build_and_sculpt_bust() -> Mesh {
    // 1. Start from an icosphere + fuse neck/pedestal collar via Surface Nets Voxel Remesh!
    let mut mesh = primitives::make_icosphere(0.88, 3);
    // Elongate base slightly into cranium proportions
    for v in 0..mesh.geom.vertex_count() {
        let y = mesh.geom.py[v];
        mesh.geom.py[v] = y * 1.18 + 0.22;
        if y < 0.0 {
            let taper = 1.0 + y * 0.30;
            mesh.geom.px[v] *= taper;
            mesh.geom.pz[v] *= taper * 0.94 + 0.06;
        }
    }
    mesh.geom.recompute_aabb();
    // Add neck cylinder/sphere + flared shoulder pedestal via Sculpt Add Primitive!
    mesh.sculpt_add_primitive(dittomesh_core::SculptPrimitiveKind::Icosphere, [0.0, -0.68, -0.05], 0.44, 3);
    mesh.sculpt_add_primitive(dittomesh_core::SculptPrimitiveKind::Cube, [0.0, -1.06, -0.04], 0.72, 2);
    // Flatten pedestal & widen shoulders slightly before voxel remesh
    for v in 0..mesh.geom.vertex_count() {
        if mesh.geom.py[v] < -0.78 {
            mesh.geom.px[v] *= 1.48;
            mesh.geom.pz[v] *= 0.85;
            mesh.geom.py[v] = mesh.geom.py[v].max(-1.28);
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

    // 2. Sculpt Mode: Morton PBVH + X-Symmetry multi-brush sculpting!
    let t_sc = Instant::now();
    mesh.set_mode(MeshMode::Sculpt);
    fn dab(mesh: &mut Mesh, kind: BrushKind, c: [f32; 3], n: [f32; 3], radius: f32, strength: f32, invert: bool) {
        let params = BrushParams {
            kind,
            radius,
            strength,
            falloff: FalloffCurve::Smooth,
            symmetry: SymmetryFlags::X,
            invert: if invert { 1 } else { 0 },
            ..Default::default()
        };
        mesh.sculpt_dab(c, n, params);
    }

    // Sculpt sweeping curved horns emerging from upper brow/temples!
    for step in 0..7 {
        let t = step as f32 / 6.0;
        let x = 0.42 + t * 0.48;
        let y = 0.82 + t * 0.56 - t * t * 0.14;
        let z = 0.25 - t * 0.55;
        let rad = 0.34 - t * 0.15;
        let dir = normalize3([0.55, 0.72 - 0.3 * t, -0.58]);
        dab(&mut mesh, BrushKind::Draw, [x, y, z], dir, rad, 0.24, false);
        dab(&mut mesh, BrushKind::Inflate, [x, y, z], dir, rad * 0.85, 0.14, false);
    }

    // Brow ridge & cheekbones (positive ClayStrips / Draw)
    for i in 0..4 {
        let t = i as f32 / 3.0;
        dab(&mut mesh, BrushKind::ClayStrips, [0.10 + t * 0.36, 0.50 + 0.05 * t, 0.76 - 0.22 * t], [0.0, 0.1, 1.0], 0.22, 0.22, false);
        dab(&mut mesh, BrushKind::ClayStrips, [0.22 + t * 0.34, 0.12 - 0.04 * t, 0.68 - 0.28 * t], [0.3, 0.0, 0.9], 0.24, 0.22, false);
    }

    // Deep stylized eye sockets (inverted Draw / Carve)
    dab(&mut mesh, BrushKind::Draw, [0.30, 0.32, 0.72], [0.15, 0.0, 0.98], 0.23, 0.36, true);
    dab(&mut mesh, BrushKind::Draw, [0.30, 0.32, 0.72], [0.15, 0.0, 0.98], 0.16, 0.26, true);

    // Sculpted nose bridge & tip
    for i in 0..5 {
        let t = i as f32 / 4.0;
        dab(&mut mesh, BrushKind::Draw, [0.0, 0.40 - t * 0.34, 0.80 + t * 0.08], [0.0, -0.1, 1.0], 0.16 - t * 0.03, 0.18, false);
    }
    dab(&mut mesh, BrushKind::Pinch, [0.0, 0.22, 0.86], [0.0, 0.0, 1.0], 0.16, 0.35, false);

    // Jawline & chin contour + subtle recessed mouth line
    dab(&mut mesh, BrushKind::Draw, [0.0, -0.24, 0.72], [0.0, -0.1, 1.0], 0.24, 0.16, false);
    dab(&mut mesh, BrushKind::Crease, [0.12, -0.08, 0.75], [0.0, 0.0, 1.0], 0.16, 0.30, false);
    dab(&mut mesh, BrushKind::Crease, [0.42, -0.06, 0.42], [0.6, -0.2, 0.7], 0.26, 0.26, false);

    // Sculpted armor-like shoulder collar ridges
    for i in 0..4 {
        let t = i as f32 / 3.0;
        dab(&mut mesh, BrushKind::Crease, [0.22 + t * 0.52, -0.82 - t * 0.14, 0.42 - t * 0.18], [0.2, 0.4, 0.9], 0.20, 0.28, false);
    }

    // Smooth pass to polish broad forms
    dab(&mut mesh, BrushKind::Smooth, [0.32, 0.28, 0.68], [0.0, 0.0, 1.0], 0.45, 0.25, false);
    dab(&mut mesh, BrushKind::Smooth, [0.55, 0.95, 0.00], [0.5, 0.5, 0.0], 0.42, 0.22, false);

    // 3. Beyond-Blender Non-Destructive Sculpt Layer: ornamental brow crest & forehead sigil!
    let layer_id = mesh.sculpt_layer_add("Ornamental Crest");
    for i in 0..5 {
        let t = i as f32 / 4.0;
        dab(&mut mesh, BrushKind::Draw, [0.0, 0.56 + t * 0.45, 0.76 - t * 0.40], [0.0, 0.4, 0.9], 0.13, 0.22, false);
        dab(&mut mesh, BrushKind::Draw, [0.18 + t * 0.18, 0.62 + t * 0.18, 0.70 - t * 0.22], [0.2, 0.2, 0.9], 0.11, 0.16, false);
    }
    mesh.sculpt_layer_record_active();
    mesh.sculpt_layers.set_strength(layer_id, 0.90);
    mesh.sculpt_layer_evaluate();
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    println!(
        "  [2] Sculpting (X-Symmetry + 6 brush types + Non-Destructive Sculpt Layer): {:.2} ms",
        t_sc.elapsed().as_secs_f64() * 1e3
    );

    mesh
}

fn main() {
    let mut out_dir = PathBuf::from("demo-out");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    fs::create_dir_all(&out_dir).expect("create output directory");

    let t_total = Instant::now();
    println!(
        "dittomesh Headless Kernel Showcase (Rust + Zig AVX2/SIMD, ABI v{}, threads={})",
        dittomesh_core::zig_abi_version(),
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
    );
    println!("Output directory: {}\n", out_dir.display());

    // Stages 1 & 2: Base, Surface Nets Voxel Remesh, Audit, Sculpting & Sculpt Layers
    let mut mesh = build_and_sculpt_bust();

    // Stage 3: Smart UV Project (66 deg) -> Seams from Islands -> Blender 5 SLIM Minimum-Stretch Unwrap!
    let t_uv = Instant::now();
    let smart_islands = mesh.uv_smart_project(66.0f32.to_radians(), 0.02);
    let seams_marked = mesh.uv_seams_from_islands();
    let slim_islands = mesh.uv_unwrap_slim(8, 0.02);
    let dist = mesh.uv_compute_distortion();
    let mean_area_stretch = dist.iter().map(|d| d.area_stretch).sum::<f32>() / dist.len().max(1) as f32;
    let mean_angle_stretch = dist.iter().map(|d| d.angle_stretch).sum::<f32>() / dist.len().max(1) as f32;
    println!(
        "  [3] UV Engine (Smart Project {smart_islands} isl -> {seams_marked} seam edges -> SLIM {slim_islands} isl): {:.2} ms (avg stretch area={mean_area_stretch:.3}, angle={mean_angle_stretch:.3})",
        t_uv.elapsed().as_secs_f64() * 1e3
    );

    // Stage 4: Dirty Vertex Colors (cavity/AO) + 3D-to-2D UDIM Texture Projection Paint + Seam Dilation!
    let t_paint = Instant::now();
    mesh.vertex_paint_dirty_colors(0.55, 2, 2.0, 0.65, false);
    let mut canvas = UdimTextureSet::new_single(512, 512, [0.16, 0.14, 0.15, 1.0]);
    let mut paint3d = |c: [f32; 3], n: [f32; 3], color: [f32; 4], radius: f32, strength: f32, sym: SymmetryFlags| {
        mesh.texture_paint_3d_dab(
            &mut canvas,
            c,
            n,
            PaintBrushParams {
                kind: PaintBrushKind::Draw,
                blend: PaintBlendMode::Mix,
                falloff: FalloffCurve::Smooth,
                color,
                radius,
                strength,
                symmetry: sym,
                ..Default::default()
            },
            None,
        );
    };
    // Warm alabaster-sandstone face base
    paint3d([0.0, 0.22, 0.72], [0.0, 0.0, 1.0], [0.80, 0.68, 0.56, 1.0], 0.88, 0.95, SymmetryFlags::NONE);
    // Burnished gold/copper horns & forehead crest
    for step in 0..6 {
        let t = step as f32 / 5.0;
        paint3d([0.42 + t * 0.48, 0.82 + t * 0.54, 0.22 - t * 0.52], [0.4, 0.6, -0.4], [0.92, 0.66, 0.22, 1.0], 0.36, 0.95, SymmetryFlags::X);
    }
    paint3d([0.0, 0.78, 0.55], [0.0, 0.4, 0.9], [0.95, 0.72, 0.25, 1.0], 0.24, 0.92, SymmetryFlags::NONE);
    // Deep cobalt-obsidian shoulder armor + gold trim
    paint3d([0.0, -1.04, 0.0], [0.0, 0.2, 1.0], [0.10, 0.16, 0.26, 1.0], 1.10, 0.92, SymmetryFlags::NONE);
    paint3d([0.45, -0.86, 0.35], [0.2, 0.3, 0.9], [0.88, 0.62, 0.20, 1.0], 0.26, 0.85, SymmetryFlags::X);
    // Luminous turquoise-cyan stylized face warpaint & glowing eye sockets (X-Symmetry!)
    paint3d([0.30, 0.32, 0.72], [0.1, 0.0, 1.0], [0.04, 0.88, 0.96, 1.0], 0.21, 0.96, SymmetryFlags::X);
    paint3d([0.38, 0.12, 0.60], [0.3, 0.0, 0.9], [0.08, 0.64, 0.84, 1.0], 0.19, 0.78, SymmetryFlags::X);
    paint3d([0.0, 0.60, 0.76], [0.0, 0.1, 1.0], [0.06, 0.82, 0.94, 1.0], 0.12, 0.88, SymmetryFlags::NONE);
    // Subtle crimson terracotta accents along nose & cheeks
    paint3d([0.16, 0.06, 0.74], [0.1, 0.0, 1.0], [0.78, 0.24, 0.18, 1.0], 0.18, 0.45, SymmetryFlags::X);

    mesh.dilate_uv_seams(&mut canvas, 4);
    println!(
        "  [4] Paint Engine (Dirty Cavity + 3D-to-2D 512x512 UDIM Paint + 4px Seam Dilation): {:.2} ms",
        t_paint.elapsed().as_secs_f64() * 1e3
    );

    // Stage 5: Automatic Weights + Weight Paint (Auto-Normalize + X-Mirror) + Zig SIMD DQS Rig Pose!
    let t_rig = Instant::now();
    let bones = [
        ([0.0, -1.25, 0.0], [0.0, -0.78, 0.0]), // Bone 0: Chest / Pedestal
        ([0.0, -0.78, 0.0], [0.0, -0.22, 0.0]), // Bone 1: Neck
        ([0.0, -0.22, 0.0], [0.0, 1.15, 0.0]),  // Bone 2: Head + Horns
    ];
    mesh.skin_compute_automatic_weights(&bones, 5);
    // Reinforce head & horn weights with PBVH Weight Paint (Auto-Normalize + X-Mirror)
    let wp = WeightBrushParams {
        kind: WeightBrushKind::Draw,
        blend: WeightBlendMode::Mix,
        falloff: FalloffCurve::Smooth,
        group: 2,
        mirror_group: Some(2),
        target_weight: 1.0,
        radius: 0.95,
        strength: 0.85,
        auto_normalize: true,
        x_mirror: true,
        ..Default::default()
    };
    mesh.weight_paint_dab([0.45, 0.75, 0.15], [0.0, 1.0, 0.0], [0.0; 3], &wp);
    mesh.weight_smooth(2, 0.5, 4, 0.0);
    mesh.weight_normalize_all(None);
    mesh.skin.capture_rest_pose(&mesh.geom);
    let rig_setup_ms = t_rig.elapsed().as_secs_f64() * 1e3;

    // Export clean rest-pose glTF 2.0 GLB before applying DQS pose for Panel 3.
    let glb_path = out_dir.join("demo_asset.glb");
    let glb_bytes = export_glb(&mesh);
    fs::write(&glb_path, &glb_bytes).expect("write demo_asset.glb");

    // Stage 6: Build AVX2 RayBvh on rest mesh and raytrace Panels 1, 2, 4!
    let t_bvh = Instant::now();
    mesh.ensure_ray_bvh();
    let bvh1_ms = t_bvh.elapsed().as_secs_f64() * 1e3;

    let t_ren1 = Instant::now();
    let pw = 512u32;
    let ph = 512u32;
    let cam_pos = [0.76, 0.34, 3.85];
    let cam_target = [0.0, 0.10, 0.0];
    let fov = 42.0;

    let p1 = render_panel(&mesh, None, PanelShader::ClayMatcapAo, pw, ph, cam_pos, cam_target, fov);
    let p2 = render_panel(&mesh, Some(&canvas), PanelShader::PaintedAlbedo, pw, ph, cam_pos, cam_target, fov);
    let p4 = render_panel(&mesh, None, PanelShader::UvCheckerWire, pw, ph, cam_pos, cam_target, fov);
    let ren1_ms = t_ren1.elapsed().as_secs_f64() * 1e3;

    // Apply Zig SIMD Dual-Quaternion Skinning pose for Panel 3 (Weight Paint Heatmap + DQS Pose)!
    let t_dqs = Instant::now();
    let q_neck = quat_from_axis_angle([0.0, 1.0, 0.25], 0.18);
    let q_head = quat_from_axis_angle([0.12, 0.92, -0.36], 0.42);
    let dqs_bones = [
        DualQuat::IDENTITY,
        DualQuat::from_rotation_translation(q_neck, [0.0, 0.0, 0.0]),
        DualQuat::from_rotation_translation(q_head, [0.04, 0.02, 0.03]),
    ];
    mesh.skin.evaluate_dqs(&mut mesh.geom, &mesh.attrs, &mut mesh.dirty, &dqs_bones);
    mesh.ray_bvh.invalidate();
    mesh.geom.recompute_normals_full();
    mesh.geom.recompute_aabb();
    let dqs_ms = t_dqs.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [5] Weight Paint (Heat Weights + PBVH Auto-Norm/X-Mirror + Smooth) & Zig SIMD DQS Pose: {:.2} ms (DQS={:.2} ms)",
        rig_setup_ms + dqs_ms, dqs_ms
    );

    let t_bvh2 = Instant::now();
    mesh.ensure_ray_bvh();
    println!(
        "  [6] Quantized AVX2 BVH8 Build (rest + posed): {:.2} ms",
        bvh1_ms + t_bvh2.elapsed().as_secs_f64() * 1e3
    );

    let t_ren2 = Instant::now();
    let p3 = render_panel(&mesh, None, PanelShader::WeightHeatmap, pw, ph, cam_pos, cam_target, fov);
    let ren_total_ms = ren1_ms + t_ren2.elapsed().as_secs_f64() * 1e3;

    // Stitch into crisp 1024x1024 4-panel showcase image with subtle 2px divider cross and labels!
    let full_w = pw * 2;
    let full_h = ph * 2;
    let mut quad = vec![0u8; (full_w * full_h * 4) as usize];
    let blit = |dst: &mut [u8], src: &[u8], ox: u32, oy: u32| {
        for y in 0..ph {
            let src_off = (y * pw * 4) as usize;
            let dst_off = (((oy + y) * full_w + ox) * 4) as usize;
            dst[dst_off..dst_off + (pw * 4) as usize].copy_from_slice(&src[src_off..src_off + (pw * 4) as usize]);
        }
    };
    blit(&mut quad, &p1, 0, 0);
    blit(&mut quad, &p2, pw, 0);
    blit(&mut quad, &p3, 0, ph);
    blit(&mut quad, &p4, pw, ph);

    // Subtle 2px divider cross
    for y in 0..full_h {
        for x in (pw - 1)..=(pw) {
            let i = ((y * full_w + x) * 4) as usize;
            quad[i..i + 4].copy_from_slice(&[26, 30, 38, 255]);
        }
    }
    for y in (ph - 1)..=(ph) {
        for x in 0..full_w {
            let i = ((y * full_w + x) * 4) as usize;
            quad[i..i + 4].copy_from_slice(&[26, 30, 38, 255]);
        }
    }

    draw_label(&mut quad, full_w, full_h, 14, 14, "1. SCULPT + LAYER + AO", 2);
    draw_label(&mut quad, full_w, full_h, pw + 14, 14, "2. 3D UDIM TEXTURE PAINT", 2);
    draw_label(&mut quad, full_w, full_h, 14, ph + 14, "3. WEIGHT PAINT + DQS POSE", 2);
    draw_label(&mut quad, full_w, full_h, pw + 14, ph + 14, "4. SLIM UV + WIREFRAME", 2);

    println!(
        "  [7] AVX2 BVH8 Raytracer (1024x1024, 2x2 MSAA + 8-ray AO = ~37M rays): {:.2} ms",
        ren_total_ms
    );

    // Stage 7: Save showcase_quad.png & painted_uv_atlas.png (demo_asset.glb already saved in rest pose)!
    let quad_path = out_dir.join("showcase_quad.png");
    let atlas_path = out_dir.join("painted_uv_atlas.png");

    fs::write(&quad_path, encode_png_rgba8(full_w, full_h, &quad)).expect("write showcase_quad.png");
    let tile = &canvas.tiles[&1001];
    let atlas_rgba = tile.pack_rgba8();
    fs::write(&atlas_path, encode_png_rgba8(tile.width, tile.height, &atlas_rgba)).expect("write painted_uv_atlas.png");

    println!("\n=== Headless Showcase Complete in {:.2} ms ===", t_total.elapsed().as_secs_f64() * 1e3);
    println!("  4-Panel Render : {} ({full_w}x{full_h} RGBA8 PNG)", quad_path.display());
    println!("  UV Atlas (1001): {} ({}x{} RGBA8 PNG)", atlas_path.display(), tile.width, tile.height);
    println!("  3D Asset (glTF): {} ({:.1} KB GLB)", glb_path.display(), glb_bytes.len() as f64 / 1024.0);
}
