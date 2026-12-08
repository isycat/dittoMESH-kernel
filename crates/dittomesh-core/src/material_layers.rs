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

use std::collections::HashMap;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::geometry::GeometryStore;
use crate::material_graph::{
    LayerBlendMode, MaterialGraph, MeshMapKind, PbrTextureSet, SlopeBlurMode, Tex2D,
    blend_layer_rgba, blend_normal_rnm, eval_gaussian_blur, eval_gradient_map, eval_height_to_normal,
    eval_histogram_scan, eval_hsl, eval_invert, eval_levels, eval_perlin, eval_sharpen, eval_slope_blur,
    fbm_3d,
};
use crate::pool::parallel_for;
use crate::ray_bvh::RayBvh;
use crate::scene::Mesh;
use crate::sculpt::{FalloffCurve, SymmetryFlags};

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

/// Fast frontier morphological dilation on a `Tex2D` given a binary UV coverage buffer `cov` (`1` = covered).
pub fn dilate_tex2d(tex: &mut Tex2D, coverage: &[u8], margin_px: u32) {
    if margin_px == 0 || coverage.len() != tex.data.len() {
        return;
    }
    let tw = tex.width as usize;
    let th = tex.height as usize;
    let mut cov = coverage.to_vec();

    // Parallel initial seam-frontier discovery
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

    let mut out_colors = Vec::new();
    let mut next_frontier = Vec::new();
    for _ in 0..margin_px {
        if frontier.is_empty() { break; }
        out_colors.resize(frontier.len(), [0.0f32; 4]);
        let oc_p = out_colors.as_mut_ptr() as usize;
        let f_ref = &frontier;
        let px_ref = &tex.data;
        let cov_r = &cov;
        parallel_for(f_ref.len(), 512, |s, e| unsafe {
            let oc = oc_p as *mut [f32; 4];
            for i in s..e {
                let idx = f_ref[i] as usize;
                let y = idx / tw;
                let x = idx % tw;
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(th - 1);
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(tw - 1);
                let (mut sr, mut sg, mut sb, mut sa, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0u32);
                for ny in y_lo..=y_hi {
                    let nrow = ny * tw;
                    for nx in x_lo..=x_hi {
                        if cov_r[nrow + nx] == 1 {
                            let c = px_ref[nrow + nx];
                            sr += c[0]; sg += c[1]; sb += c[2]; sa += c[3];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    let inv = 1.0 / cnt as f32;
                    *oc.add(i) = [sr * inv, sg * inv, sb * inv, sa * inv];
                }
            }
        });
        next_frontier.clear();
        for (i, &idx_u32) in frontier.iter().enumerate() {
            let idx = idx_u32 as usize;
            tex.data[idx] = out_colors[i];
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

/// Bakes the full Substance Painter / Designer Mesh Map Suite in parallel using `dittomesh`'s AVX2 BVH8 raycaster!
/// Produces: `AmbientOcclusion`, `Curvature`, `WorldNormal`, `Position`, `Thickness`, `BentNormal`, `IdMap`.
pub fn bake_mesh_maps(
    mesh: &mut Mesh,
    width: u32,
    height: u32,
    ao_rays: u32,
    seam_dilation_px: u32,
) -> HashMap<MeshMapKind, Tex2D> {
    mesh.geom.ensure_adjacency();
    mesh.geom.recompute_aabb();
    mesh.ensure_ray_bvh();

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
    let wf = w as f32;
    let hf = h as f32;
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
        let p0 = [uvs[0][0].rem_euclid(1.0) * wf, uvs[0][1].rem_euclid(1.0) * hf];
        let p1 = [uvs[1][0].rem_euclid(1.0) * wf, uvs[1][1].rem_euclid(1.0) * hf];
        let p2 = [uvs[2][0].rem_euclid(1.0) * wf, uvs[2][1].rem_euclid(1.0) * hf];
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
    let mut map_pos = Tex2D::new(w, h, [0.5, 0.5, 0.5, 1.0]);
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
    let bvh = &mesh.ray_bvh;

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
                    if bvh.raycast(g, orig, rdir, ao_dist).is_some() {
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
                    let dist = bvh.raycast(g, in_orig, rdir, diag).map(|hit| hit.t).unwrap_or(diag);
                    t_sum += (dist / diag).clamp(0.0, 1.0);
                }
                let thk = (t_sum / thick_dirs.len() as f32).clamp(0.0, 1.0);
                *dthk.add(idx) = [thk, thk, thk, 1.0];
            }
        }
    });

    // 4. Dilate every baked map across UV seams!
    let mut out = HashMap::new();
    for (kind, mut tex) in [
        (MeshMapKind::AmbientOcclusion, map_ao),
        (MeshMapKind::Curvature, map_curv),
        (MeshMapKind::WorldNormal, map_wnrm),
        (MeshMapKind::Position, map_pos),
        (MeshMapKind::Thickness, map_thick),
        (MeshMapKind::BentNormal, map_bent),
        (MeshMapKind::IdMap, map_id),
    ] {
        dilate_tex2d(&mut tex, &cov, seam_dilation_px);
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
    let w = width.max(1);
    let h = height.max(1);
    let tc = low_mesh.geom.tri_count();
    let g = &low_mesh.geom;
    let mut out = Tex2D::new(w, h, [0.5, 0.5, 1.0, 1.0]);
    let mut cov = vec![0u8; (w as usize) * (h as usize)];
    let corner_uvs = low_mesh.attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = low_mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);

    let wf = w as f32;
    let hf = h as f32;
    let wu = w as usize;
    let max_ray = cage_extrusion.max(1e-3) * 2.5;

    for t in 0..tc {
        let tb = t * 3;
        let (a, b, c) = (g.tri_indices[tb] as usize, g.tri_indices[tb + 1] as usize, g.tri_indices[tb + 2] as usize);
        let uvs = if let Some(cu) = corner_uvs {
            [cu[tb], cu[tb + 1], cu[tb + 2]]
        } else if let Some(vu) = vert_uvs {
            if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
            [vu[a], vu[b], vu[c]]
        } else { continue; };
        let p0 = [uvs[0][0].rem_euclid(1.0) * wf, uvs[0][1].rem_euclid(1.0) * hf];
        let p1 = [uvs[1][0].rem_euclid(1.0) * wf, uvs[1][1].rem_euclid(1.0) * hf];
        let p2 = [uvs[2][0].rem_euclid(1.0) * wf, uvs[2][1].rem_euclid(1.0) * hf];
        let denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1]);
        if denom.abs() < 1e-8 { continue; }
        let inv_d = 1.0 / denom;

        // Per-triangle MikkTSpace-compatible UV tangent frame `(T, B)`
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

        let x0 = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).clamp(0, w as i32 - 1) as u32;
        let x1 = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).clamp(0, w as i32 - 1) as u32;
        let y0 = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).clamp(0, h as i32 - 1) as u32;
        let y1 = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).clamp(0, h as i32 - 1) as u32;

        for py in y0..=y1 {
            let fy = py as f32 + 0.5;
            for px in x0..=x1 {
                let fx = px as f32 + 0.5;
                let l0 = ((p1[1] - p2[1]) * (fx - p2[0]) + (p2[0] - p1[0]) * (fy - p2[1])) * inv_d;
                let l1 = ((p2[1] - p0[1]) * (fx - p2[0]) + (p0[0] - p2[0]) * (fy - p2[1])) * inv_d;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-4 || l1 < -1e-4 || l2 < -1e-4 { continue; }
                let idx = py as usize * wu + px as usize;
                cov[idx] = 1;
                let pos = [
                    g.px[a] * l0 + g.px[b] * l1 + g.px[c] * l2,
                    g.py[a] * l0 + g.py[b] * l1 + g.py[c] * l2,
                    g.pz[a] * l0 + g.pz[b] * l1 + g.pz[c] * l2,
                ];
                let n = normalize3([
                    g.nx[a] * l0 + g.nx[b] * l1 + g.nx[c] * l2,
                    g.ny[a] * l0 + g.ny[b] * l1 + g.ny[c] * l2,
                    g.nz[a] * l0 + g.nz[b] * l1 + g.nz[c] * l2,
                ]);
                let orig = [pos[0] + n[0] * cage_extrusion, pos[1] + n[1] * cage_extrusion, pos[2] + n[2] * cage_extrusion];
                let dir = [-n[0], -n[1], -n[2]];
                if let Some(hit) = high_bvh.raycast(high_geom, orig, dir, max_ray) {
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
                    // Gram-Schmidt orthogonalize T against N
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
                    let ty = hn[0] * b_orth[0] + hn[1] * b_orth[1] + hn[2] * b_orth[2];
                    let tz = (hn[0] * n[0] + hn[1] * n[1] + hn[2] * n[2]).max(0.0);
                    let tn = normalize3([tx, ty, tz]);
                    out.data[idx] = [tn[0] * 0.5 + 0.5, tn[1] * 0.5 + 0.5, tn[2] * 0.5 + 0.5, 1.0];
                }
            }
        }
    }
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
    pub const ALL_SURFACE: Self = Self((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4));
    pub const ALL: Self = Self(0x7F);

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
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorChannel {
    Mask = 0,
    BaseColor = 1,
    Height = 2,
    Roughness = 3,
    Metallic = 4,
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
    /// Optional paintable mask bitmap (`0.0 = hidden`, `1.0 = visible`).
    pub bitmap: Option<Tex2D>,
    /// Ordered Smart Mask generators & modifiers stacked non-destructively.
    pub effects: Vec<MaskEffect>,
}

impl MaskStack {
    pub fn black(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(Tex2D::new_gray(w, h, 0.0)),
            effects: Vec::new(),
        }
    }

    pub fn white(w: u32, h: u32) -> Self {
        Self {
            enabled: true,
            invert_final: false,
            bitmap: Some(Tex2D::new_gray(w, h, 1.0)),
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
            .clone()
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
                let src = match channel {
                    AnchorChannel::Mask => &anc.mask,
                    AnchorChannel::BaseColor => &anc.base_color,
                    AnchorChannel::Height => &anc.height,
                    AnchorChannel::Roughness => &anc.roughness,
                    AnchorChannel::Metallic => &anc.metallic,
                };
                out = eval_levels(src, *levels_lo, 1.0, *levels_hi, 0.0, 1.0);
                if *invert {
                    out = eval_invert(&out);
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
    },
    Paint {
        channels: PbrTextureSet,
        /// Per-pixel paint opacity mask (`0.0 = untouched`, `1.0 = painted`).
        paint_alpha: Tex2D,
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
    pub kind: MaterialLayerKind,
    pub mask: MaskStack,
    pub filters: Vec<LayerFilter>,
    /// Optional Substance Painter Anchor Point name exposed to upper layers.
    pub anchor_name: Option<String>,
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
        }
    }
}

/// Complete Photoshop / Substance Painter / Substance Designer Layered PBR Material Stack!
#[derive(Debug, Clone)]
pub struct MaterialLayerStack {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<MaterialLayer>,
    pub mesh_maps: HashMap<MeshMapKind, Tex2D>,
    /// Final composited PBR output (updated in full OR incrementally via `composite_dirty`!).
    pub composite: PbrTextureSet,
    /// Height-to-Normal strength applied when synthesizing tangent normals from composited Height.
    pub height_normal_strength: f32,
    next_id: u32,
    /// Pending dirty rect `(x0, y0, x1, y1)` for O(dirty) sub-millisecond incremental compositing!
    pub dirty_rect: Option<[u32; 4]>,
}

impl MaterialLayerStack {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            layers: Vec::new(),
            mesh_maps: HashMap::new(),
            composite: PbrTextureSet::new(w, h),
            height_normal_strength: 2.2,
            next_id: 1,
            dirty_rect: Some([0, 0, w, h]),
        }
    }

    pub fn set_mesh_maps(&mut self, maps: HashMap<MeshMapKind, Tex2D>) {
        self.mesh_maps = maps;
        self.mark_full_dirty();
    }

    pub fn mark_full_dirty(&mut self) {
        self.dirty_rect = Some([0, 0, self.width, self.height]);
    }

    pub fn mark_dirty_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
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
            channels: PbrChannelMask::ALL_SURFACE,
            kind: MaterialLayerKind::Fill {
                base_color,
                metallic,
                roughness,
                height,
                emissive: [0.0; 3],
                projection: ProjectionMode::Uv,
                tiling: 1.0,
            },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
        });
        self.mark_full_dirty();
        id
    }

    pub fn add_paint_layer(&mut self, name: impl Into<String>) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.layers.push(MaterialLayer {
            id,
            name: name.into(),
            visible: true,
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            channels: PbrChannelMask::ALL,
            kind: MaterialLayerKind::Paint {
                channels: PbrTextureSet::new(self.width, self.height),
                paint_alpha: Tex2D::new_gray(self.width, self.height, 0.0),
            },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
        });
        self.mark_full_dirty();
        id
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
            kind: MaterialLayerKind::ProceduralGraph { graph },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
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
            kind: MaterialLayerKind::Adjustment { filter },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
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
            kind: MaterialLayerKind::Group { children, pass_through },
            mask: MaskStack::default(),
            filters: Vec::new(),
            anchor_name: None,
        });
        self.mark_full_dirty();
        id
    }

    pub fn get_layer_mut(&mut self, id: u32) -> Option<&mut MaterialLayer> {
        fn find(list: &mut [MaterialLayer], id: u32) -> Option<&mut MaterialLayer> {
            for l in list.iter_mut() {
                if l.id == id { return Some(l); }
                if let MaterialLayerKind::Group { children, .. } = &mut l.kind {
                    if let Some(found) = find(children, id) { return Some(found); }
                }
            }
            None
        }
        find(&mut self.layers, id)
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
        let Some(layer) = self.get_layer_mut(layer_id) else { return 0; };
        let MaterialLayerKind::Paint { channels, paint_alpha } = &mut layer.kind else { return 0; };

        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            w,
            h,
            center,
            brush.radius,
            brush.strength,
            brush.falloff,
            brush.symmetry,
            |idx, wt| {
                let cur_a = paint_alpha.data[idx][0];
                let new_a = (cur_a + wt * (1.0 - cur_a)).clamp(0.0, 1.0);
                let blend_w = if new_a > 1e-6 { (wt / new_a).clamp(0.0, 1.0) } else { wt };
                paint_alpha.data[idx] = [new_a, new_a, new_a, 1.0];
                if brush.channels.contains(PbrChannelMask::BASE_COLOR) {
                    let c = &mut channels.base_color.data[idx];
                    for k in 0..3 { c[k] += (brush.base_color[k] - c[k]) * blend_w; }
                    c[3] = 1.0;
                }
                if brush.channels.contains(PbrChannelMask::METALLIC) {
                    let m = &mut channels.metallic.data[idx];
                    let v = m[0] + (brush.metallic - m[0]) * blend_w;
                    *m = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::ROUGHNESS) {
                    let r = &mut channels.roughness.data[idx];
                    let v = r[0] + (brush.roughness - r[0]) * blend_w;
                    *r = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::HEIGHT) {
                    let hh = &mut channels.height.data[idx];
                    let v = hh[0] + (brush.height - hh[0]) * blend_w;
                    *hh = [v, v, v, 1.0];
                }
                if brush.channels.contains(PbrChannelMask::EMISSIVE) {
                    let em = &mut channels.emissive.data[idx];
                    for k in 0..3 { em[k] += (brush.emissive[k] - em[k]) * blend_w; }
                    em[3] = 1.0;
                }
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            self.mark_dirty_rect(x0, y0, x1, y1);
        }
        hits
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
        let w = self.width;
        let h = self.height;
        let Some(layer) = self.get_layer_mut(layer_id) else { return 0; };
        layer.mask.enabled = true;
        let bmp = layer.mask.bitmap.get_or_insert_with(|| Tex2D::new_gray(w, h, 0.0));
        let tv = target_value.clamp(0.0, 1.0);
        let (hits, rect) = rasterize_3d_dab_generic(
            &mesh.geom,
            &mesh.attrs,
            w,
            h,
            center,
            radius,
            strength,
            falloff,
            symmetry,
            |idx, wt| {
                let v = (bmp.data[idx][0] + (tv - bmp.data[idx][0]) * wt).clamp(0.0, 1.0);
                bmp.data[idx] = [v, v, v, 1.0];
            },
        );
        if let Some([x0, y0, x1, y1]) = rect {
            self.mark_dirty_rect(x0, y0, x1, y1);
        }
        hits
    }

    /// Re-composites the full multi-layer PBR stack (including Smart Masks, Anchor Points, Filters & RNM Normals).
    pub fn evaluate_full(&mut self) {
        self.dirty_rect = Some([0, 0, self.width, self.height]);
        self.evaluate_dirty();
    }

    /// Incremental dirty-rect compositor: composites ONLY `[x0..x1, y0..y1]` when no global spatial filter changed!
    pub fn evaluate_dirty(&mut self) -> [u32; 4] {
        let Some([dx0, dy0, dx1, dy1]) = self.dirty_rect.take() else {
            return [0, 0, 0, 0];
        };
        let w = self.width;
        let h = self.height;
        let is_full = dx0 == 0 && dy0 == 0 && dx1 == w && dy1 == h;

        // If any layer uses global filters or procedural graphs, evaluate those cleanly (they are cached per-node!),
        // and composite only the dirty pixel rectangle `[dx0..dx1, dy0..dy1]` across 16 cores!
        let mut anchors: HashMap<String, AnchorSnapshot> = HashMap::new();
        let mesh_maps = self.mesh_maps.clone();

        // Initialize dirty region of `composite` to neutral base PBR state.
        let wu = w as usize;
        let rows = (dy1 - dy0) as usize;
        let bc_p = self.composite.base_color.data.as_mut_ptr() as usize;
        let mt_p = self.composite.metallic.data.as_mut_ptr() as usize;
        let rg_p = self.composite.roughness.data.as_mut_ptr() as usize;
        let ht_p = self.composite.height.data.as_mut_ptr() as usize;
        let nr_p = self.composite.normal.data.as_mut_ptr() as usize;
        let ao_p = self.composite.ao.data.as_mut_ptr() as usize;
        let em_p = self.composite.emissive.data.as_mut_ptr() as usize;
        let baked_ao = mesh_maps.get(&MeshMapKind::AmbientOcclusion);
        let baked_tn = mesh_maps.get(&MeshMapKind::TangentNormal);

        parallel_for(rows, 8, |r0, r1| unsafe {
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
                    *dbc.add(i) = [0.5, 0.5, 0.5, 1.0];
                    *dmt.add(i) = [0.0, 0.0, 0.0, 1.0];
                    *drg.add(i) = [0.5, 0.5, 0.5, 1.0];
                    *dht.add(i) = [0.5, 0.5, 0.5, 1.0];
                    *dnr.add(i) = baked_tn.map(|t| t.data[i]).unwrap_or([0.5, 0.5, 1.0, 1.0]);
                    *dao.add(i) = baked_ao.map(|t| t.data[i]).unwrap_or([1.0, 1.0, 1.0, 1.0]);
                    *dem.add(i) = [0.0, 0.0, 0.0, 1.0];
                }
            }
        });

        let rect = [dx0, dy0, dx1, dy1];
        for layer in &mut self.layers {
            composite_layer_into(layer, &mut self.composite, rect, &mesh_maps, &mut anchors);
        }

        // Synthesize micro-surface tangent normal from composited Height & combine via Reoriented Normal Mapping (RNM)!
        let height_nrm = eval_height_to_normal(&self.composite.height, self.height_normal_strength);
        let nr_p2 = self.composite.normal.data.as_mut_ptr() as usize;
        let hn_ref = &height_nrm;
        let pad_y0 = if is_full { 0 } else { dy0.saturating_sub(1) };
        let pad_y1 = if is_full { h } else { (dy1 + 1).min(h) };
        let pad_x0 = if is_full { 0 } else { dx0.saturating_sub(1) };
        let pad_x1 = if is_full { w } else { (dx1 + 1).min(w) };
        parallel_for((pad_y1 - pad_y0) as usize, 8, |r0, r1| unsafe {
            let dnr = nr_p2 as *mut [f32; 4];
            for ry in r0..r1 {
                let row = (pad_y0 as usize + ry) * wu;
                for x in (pad_x0 as usize)..(pad_x1 as usize) {
                    let i = row + x;
                    *dnr.add(i) = blend_normal_rnm(*dnr.add(i), hn_ref.data[i], 1.0);
                }
            }
        });

        rect
    }
}

fn composite_layer_into(
    layer: &mut MaterialLayer,
    dst: &mut PbrTextureSet,
    rect: [u32; 4],
    mesh_maps: &HashMap<MeshMapKind, Tex2D>,
    anchors: &mut HashMap<String, AnchorSnapshot>,
) {
    if !layer.visible || layer.opacity <= 1e-6 {
        return;
    }
    let w = dst.base_color.width;
    let h = dst.base_color.height;
    let [x0, y0, x1, y1] = rect;
    let wu = w as usize;
    let rows = (y1 - y0) as usize;
    let mask = layer.mask.evaluate(w, h, mesh_maps, anchors);
    let ch = layer.channels;
    let op = layer.opacity;
    let mode = layer.blend_mode;

    match &mut layer.kind {
        MaterialLayerKind::Fill { base_color, metallic, roughness, height, emissive, .. } => {
            let mut layer_bc = Tex2D::new(w, h, *base_color);
            for flt in &layer.filters {
                layer_bc = flt.apply(&layer_bc);
            }
            if let Some(anc) = &layer.anchor_name {
                anchors.insert(
                    anc.clone(),
                    AnchorSnapshot {
                        mask: mask.clone(),
                        base_color: layer_bc.clone(),
                        height: Tex2D::new_gray(w, h, *height),
                        roughness: Tex2D::new_gray(w, h, *roughness),
                        metallic: Tex2D::new_gray(w, h, *metallic),
                    },
                );
            }
            let bc_p = dst.base_color.data.as_mut_ptr() as usize;
            let mt_p = dst.metallic.data.as_mut_ptr() as usize;
            let rg_p = dst.roughness.data.as_mut_ptr() as usize;
            let ht_p = dst.height.data.as_mut_ptr() as usize;
            let em_p = dst.emissive.data.as_mut_ptr() as usize;
            let lbc = &layer_bc;
            let mk = &mask;
            let (m_val, r_val, h_val, e_val) = (*metallic, *roughness, *height, *emissive);
            parallel_for(rows, 8, |r0, r1| unsafe {
                let dbc = bc_p as *mut [f32; 4];
                let dmt = mt_p as *mut [f32; 4];
                let drg = rg_p as *mut [f32; 4];
                let dht = ht_p as *mut [f32; 4];
                let dem = em_p as *mut [f32; 4];
                for ry in r0..r1 {
                    let row = (y0 as usize + ry) * wu;
                    for x in (x0 as usize)..(x1 as usize) {
                        let i = row + x;
                        let a = op * mk.data[i][0];
                        if a <= 1e-6 { continue; }
                        if ch.contains(PbrChannelMask::BASE_COLOR) {
                            *dbc.add(i) = blend_layer_rgba(*dbc.add(i), lbc.data[i], a, mode);
                        }
                        if ch.contains(PbrChannelMask::METALLIC) {
                            *dmt.add(i) = blend_layer_rgba(*dmt.add(i), [m_val, m_val, m_val, 1.0], a, mode);
                        }
                        if ch.contains(PbrChannelMask::ROUGHNESS) {
                            *drg.add(i) = blend_layer_rgba(*drg.add(i), [r_val, r_val, r_val, 1.0], a, mode);
                        }
                        if ch.contains(PbrChannelMask::HEIGHT) {
                            *dht.add(i) = blend_layer_rgba(*dht.add(i), [h_val, h_val, h_val, 1.0], a, mode);
                        }
                        if ch.contains(PbrChannelMask::EMISSIVE) {
                            *dem.add(i) = blend_layer_rgba(*dem.add(i), [e_val[0], e_val[1], e_val[2], 1.0], a, LayerBlendMode::Add);
                        }
                    }
                }
            });
        }
        MaterialLayerKind::Paint { channels, paint_alpha } => {
            if let Some(anc) = &layer.anchor_name {
                anchors.insert(
                    anc.clone(),
                    AnchorSnapshot {
                        mask: paint_alpha.clone(),
                        base_color: channels.base_color.clone(),
                        height: channels.height.clone(),
                        roughness: channels.roughness.clone(),
                        metallic: channels.metallic.clone(),
                    },
                );
            }
            blend_pbr_into(dst, channels, Some(paint_alpha), &mask, rect, ch, op, mode);
        }
        MaterialLayerKind::ProceduralGraph { graph } => {
            let externals = HashMap::new();
            let (mut pbr, _) = graph.evaluate_pbr(w, h, mesh_maps, &externals);
            for flt in &layer.filters {
                pbr.base_color = flt.apply(&pbr.base_color);
            }
            if let Some(anc) = &layer.anchor_name {
                anchors.insert(
                    anc.clone(),
                    AnchorSnapshot {
                        mask: mask.clone(),
                        base_color: pbr.base_color.clone(),
                        height: pbr.height.clone(),
                        roughness: pbr.roughness.clone(),
                        metallic: pbr.metallic.clone(),
                    },
                );
            }
            blend_pbr_into(dst, &pbr, None, &mask, rect, ch, op, mode);
        }
        MaterialLayerKind::Adjustment { filter } => {
            if ch.contains(PbrChannelMask::BASE_COLOR) {
                let filtered = filter.apply(&dst.base_color);
                dst.base_color = crate::material_graph::eval_blend(&dst.base_color, &filtered, Some(&mask), mode, op);
            }
            if ch.contains(PbrChannelMask::ROUGHNESS) {
                let filtered = filter.apply(&dst.roughness);
                dst.roughness = crate::material_graph::eval_blend(&dst.roughness, &filtered, Some(&mask), mode, op);
            }
            if ch.contains(PbrChannelMask::HEIGHT) {
                let filtered = filter.apply(&dst.height);
                dst.height = crate::material_graph::eval_blend(&dst.height, &filtered, Some(&mask), mode, op);
            }
        }
        MaterialLayerKind::Group { children, pass_through } => {
            if *pass_through {
                for child in children.iter_mut() {
                    composite_layer_into(child, dst, rect, mesh_maps, anchors);
                }
            } else {
                let mut isolated = dst.clone();
                for child in children.iter_mut() {
                    composite_layer_into(child, &mut isolated, rect, mesh_maps, anchors);
                }
                blend_pbr_into(dst, &isolated, None, &mask, rect, ch, op, mode);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_pbr_into(
    dst: &mut PbrTextureSet,
    src: &PbrTextureSet,
    extra_alpha: Option<&Tex2D>,
    mask: &Tex2D,
    rect: [u32; 4],
    ch: PbrChannelMask,
    opacity: f32,
    mode: LayerBlendMode,
) {
    let [x0, y0, x1, y1] = rect;
    let wu = dst.base_color.width as usize;
    let rows = (y1 - y0) as usize;
    let bc_p = dst.base_color.data.as_mut_ptr() as usize;
    let mt_p = dst.metallic.data.as_mut_ptr() as usize;
    let rg_p = dst.roughness.data.as_mut_ptr() as usize;
    let ht_p = dst.height.data.as_mut_ptr() as usize;
    let nr_p = dst.normal.data.as_mut_ptr() as usize;
    let ao_p = dst.ao.data.as_mut_ptr() as usize;
    let em_p = dst.emissive.data.as_mut_ptr() as usize;

    parallel_for(rows, 8, |r0, r1| unsafe {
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
                let ea = extra_alpha.map(|t| t.data[i][0]).unwrap_or(1.0);
                let a = (opacity * mask.data[i][0] * ea).clamp(0.0, 1.0);
                if a <= 1e-6 { continue; }
                if ch.contains(PbrChannelMask::BASE_COLOR) {
                    *dbc.add(i) = blend_layer_rgba(*dbc.add(i), src.base_color.data[i], a, mode);
                }
                if ch.contains(PbrChannelMask::METALLIC) {
                    *dmt.add(i) = blend_layer_rgba(*dmt.add(i), src.metallic.data[i], a, mode);
                }
                if ch.contains(PbrChannelMask::ROUGHNESS) {
                    *drg.add(i) = blend_layer_rgba(*drg.add(i), src.roughness.data[i], a, mode);
                }
                if ch.contains(PbrChannelMask::HEIGHT) {
                    *dht.add(i) = blend_layer_rgba(*dht.add(i), src.height.data[i], a, mode);
                }
                if ch.contains(PbrChannelMask::NORMAL) {
                    *dnr.add(i) = blend_normal_rnm(*dnr.add(i), src.normal.data[i], a);
                }
                if ch.contains(PbrChannelMask::AO) {
                    *dao.add(i) = blend_layer_rgba(*dao.add(i), src.ao.data[i], a, LayerBlendMode::Multiply);
                }
                if ch.contains(PbrChannelMask::EMISSIVE) {
                    *dem.add(i) = blend_layer_rgba(*dem.add(i), src.emissive.data[i], a, LayerBlendMode::Add);
                }
            }
        }
    });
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

#[allow(clippy::too_many_arguments)]
fn rasterize_3d_dab_generic<F: FnMut(usize, f32)>(
    geom: &GeometryStore,
    attrs: &crate::attr::AttributeStore,
    w: u32,
    h: u32,
    center: [f32; 3],
    radius: f32,
    strength: f32,
    falloff: FalloffCurve,
    symmetry: SymmetryFlags,
    mut write_pixel: F,
) -> (u32, Option<[u32; 4]>) {
    let tc = geom.tri_count();
    let corner_uvs = attrs.get_vec2(AttrDomain::Corner, semantic::UV0).filter(|u| u.len() == tc * 3);
    let vert_uvs = attrs.get_vec2(AttrDomain::Vertex, semantic::UV0);
    if corner_uvs.is_none() && vert_uvs.is_none() {
        return (0, None);
    }
    let r = radius.max(1e-5);
    let r2 = r * r;
    let inv_r = 1.0 / r;
    let wf = w as f32;
    let hf = h as f32;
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

    for sym in signs {
        let sc = [center[0] * sym[0], center[1] * sym[1], center[2] * sym[2]];
        for t in 0..tc {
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

            let uvs = if let Some(cu) = corner_uvs {
                [cu[tb], cu[tb + 1], cu[tb + 2]]
            } else if let Some(vu) = vert_uvs {
                if a >= vu.len() || b >= vu.len() || c >= vu.len() { continue; }
                [vu[a], vu[b], vu[c]]
            } else { continue; };

            let p0 = [uvs[0][0].rem_euclid(1.0) * wf, uvs[0][1].rem_euclid(1.0) * hf];
            let p1 = [uvs[1][0].rem_euclid(1.0) * wf, uvs[1][1].rem_euclid(1.0) * hf];
            let p2 = [uvs[2][0].rem_euclid(1.0) * wf, uvs[2][1].rem_euclid(1.0) * hf];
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
                        let wx = geom.px[a] * l0 + geom.px[b] * l1 + geom.px[c] * l2;
                        let wy = geom.py[a] * l0 + geom.py[b] * l1 + geom.py[c] * l2;
                        let wz = geom.pz[a] * l0 + geom.pz[b] * l1 + geom.pz[c] * l2;
                        let d2 = (wx - sc[0]).powi(2) + (wy - sc[1]).powi(2) + (wz - sc[2]).powi(2);
                        if d2 < r2 {
                            let wt = (eval_falloff_curve(falloff, d2.sqrt() * inv_r) * strength).clamp(0.0, 1.0);
                            if wt > 1e-6 {
                                write_pixel(row + px as usize, wt);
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
