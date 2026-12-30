//! Per-corner tangent frames that follow the MikkTSpace rules, so a baked normal map decodes the same
//! way here and in the programs it is exported to.
//!
//! This is an independent, altered implementation of the algorithm in Morten S. Mikkelsen's
//! `mikktspace.c`. It is not the original software. Its notice is kept here:
//!
//! Copyright (C) 2011 by Morten S. Mikkelsen
//!
//! This software is provided 'as-is', without any express or implied warranty. In no event will the
//! authors be held liable for any damages arising from the use of this software.
//!
//! Permission is granted to anyone to use this software for any purpose, including commercial
//! applications, and to alter it and redistribute it freely, subject to the following restrictions:
//!
//! 1. The origin of this software must not be misrepresented; you must not claim that you wrote the
//!    original software. If you use this software in a product, an acknowledgment in the product
//!    documentation would be appreciated but is not required.
//! 2. Altered source versions must be plainly marked as such, and must not be misrepresented as being
//!    the original software.
//! 3. This notice may not be removed or altered from any source distribution.

use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::geometry::GeometryStore;
use crate::pool::parallel_for;

type V3 = [f32; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// Unit vector, or `None` when `a` has no usable direction.
#[inline]
fn unit(a: V3) -> Option<V3> {
    let l = dot(a, a).sqrt();
    if l > f32::MIN_POSITIVE && l.is_finite() {
        let inv = 1.0 / l;
        Some([a[0] * inv, a[1] * inv, a[2] * inv])
    } else {
        None
    }
}
/// `a` without its part along the unit vector `n`, normalized.
#[inline]
fn on_plane(a: V3, n: V3) -> Option<V3> {
    let d = dot(a, n);
    unit([a[0] - n[0] * d, a[1] - n[1] * d, a[2] - n[2] * d])
}

/// Any unit vector at right angles to the unit vector `n`.
fn any_perpendicular(n: V3) -> V3 {
    let r = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    on_plane(r, n).unwrap_or([1.0, 0.0, 0.0])
}

/// A unit vector at right angles to `normal`, for vertices that have no UV direction.
pub fn any_tangent(normal: [f32; 3]) -> [f32; 3] {
    any_perpendicular(unit(normal).unwrap_or([0.0, 1.0, 0.0]))
}

#[derive(Clone, Copy)]
struct TriFrame {
    /// Unit direction of increasing U, `None` when the triangle has no area in UV space or in 3D.
    tangent: Option<V3>,
    /// `false` when the UVs are mirrored.
    upright: bool,
}

/// One `[x, y, z, w]` tangent per triangle corner (`tri_count * 3`), in `tri_indices` order.
///
/// `tri_uvs` holds one UV per corner with V up, `normals` one unit normal. `xyz` is a unit vector at right
/// angles to that normal and `w` is `1`, or `-1` on mirrored UVs, so that `w * cross(normal, xyz)` points towards
/// increasing V. Corners with the same position, normal and UV share a frame unless their triangles
/// disagree on mirroring. Corners without a usable UV direction get an arbitrary frame with `w = 1`.
pub fn corner_tangents(geom: &GeometryStore, tri_uvs: &[[f32; 2]], normals: &[[f32; 3]]) -> Vec<[f32; 4]> {
    let tc = geom.tri_count();
    if tri_uvs.len() != tc * 3 || normals.len() != tc * 3 {
        return Vec::new();
    }
    let vert_pos = |v: usize| [geom.px[v], geom.py[v], geom.pz[v]];

    // 1. Weld corners by value, not by index: an unwrapped mesh may or may not share vertices.
    let mut welded = Vec::with_capacity(tc * 3);
    let mut ids: DetHashMap<[u32; 8], u32> = det_map_with_capacity(geom.vertex_count());
    for (corner, &uv) in tri_uvs.iter().enumerate() {
        let v = geom.tri_indices[corner] as usize;
        let n = normals[corner];
        let key = [geom.px[v], geom.py[v], geom.pz[v], n[0], n[1], n[2], uv[0], uv[1]]
            .map(|x| (x + 0.0).to_bits()); // `+ 0.0` turns -0.0 into 0.0
        let next = ids.len() as u32;
        welded.push(*ids.entry(key).or_insert(next));
    }
    let weld_count = ids.len();
    drop(ids);

    // 2. One U direction and one orientation per triangle (parallelized).
    let mut frames: Vec<TriFrame> = Vec::with_capacity(tc);
    // SAFETY: `TriFrame` is `Copy`; `parallel_for` below writes every index `0..tc`.
    unsafe { frames.set_len(tc) };
    let frames_p = frames.as_mut_ptr() as usize;
    parallel_for(tc, 4096, |t0, t1| unsafe {
        let dst = frames_p as *mut TriFrame;
        for t in t0..t1 {
            let c = t * 3;
            let p = [0, 1, 2].map(|k| vert_pos(geom.tri_indices[c + k] as usize));
            let (d1, d2) = (sub(p[1], p[0]), sub(p[2], p[0]));
            let (u1, v1) = (tri_uvs[c + 1][0] - tri_uvs[c][0], tri_uvs[c + 1][1] - tri_uvs[c][1]);
            let (u2, v2) = (tri_uvs[c + 2][0] - tri_uvs[c][0], tri_uvs[c + 2][1] - tri_uvs[c][1]);
            let area = u1 * v2 - u2 * v1;
            let upright = area > 0.0;
            let s = if upright { 1.0 } else { -1.0 };
            let n3 = cross(d1, d2);
            let n3_len = dot(n3, n3).sqrt();
            let has_area = area != 0.0 && area.is_finite() && n3_len > f32::MIN_POSITIVE && n3_len.is_finite();
            let tangent = has_area
                .then(|| unit([0, 1, 2].map(|k| s * (v2 * d1[k] - v1 * d2[k]))))
                .flatten();
            *dst.add(t) = TriFrame { tangent, upright };
        }
    });

    // 3. Corners around each welded vertex, as a compressed list.
    let mut start = vec![0u32; weld_count + 1];
    for &w in &welded {
        start[w as usize + 1] += 1;
    }
    for i in 0..weld_count {
        start[i + 1] += start[i];
    }
    let mut fill = start[..weld_count].to_vec();
    let mut around: Vec<u32> = Vec::with_capacity(tc * 3);
    let around_p = around.as_mut_ptr();
    for (corner, &w) in welded.iter().enumerate() {
        let slot = fill[w as usize] as usize;
        fill[w as usize] += 1;
        // SAFETY: `start` prefix sums count exact occurrences of each `w` summing to `tc * 3`.
        unsafe { around_p.add(slot).write(corner as u32); }
    }
    // SAFETY: every slot `0..tc * 3` was written above.
    unsafe { around.set_len(tc * 3); }

    // 4. Around a vertex, triangles that share an edge and a mirroring form a group. A group's tangent
    //    is the sum of its triangles' U directions weighted by the angle each one spans there.
    let mut out: Vec<[f32; 4]> = Vec::with_capacity(tc * 3);
    // SAFETY: `[f32; 4]` is `Copy`; welded vertices partition `0..tc * 3` so every corner is written below.
    unsafe { out.set_len(tc * 3) };
    let out_p = out.as_mut_ptr() as usize;
    parallel_for(weld_count, 1024, |w0, w1| {
        let dst = out_p as *mut [f32; 4];
        let mut group: Vec<usize> = Vec::new();
        let mut by_next: Vec<(u32, usize)> = Vec::new();
        let mut sums: Vec<V3> = Vec::new();
        for w in w0..w1 {
            let corners = &around[start[w] as usize..start[w + 1] as usize];
            let frame = |corner: u32| &frames[corner as usize / 3];
            let n = unit(normals[corners[0] as usize]).unwrap_or([0.0, 1.0, 0.0]);
            if corners.len() == 1 {
                let c = corners[0];
                let f = frame(c);
                let (t, sign) = match f.tangent {
                    Some(raw) => (
                        on_plane(raw, n).unwrap_or_else(|| any_perpendicular(n)),
                        if f.upright { 1.0 } else { -1.0 },
                    ),
                    None => (any_perpendicular(n), 1.0),
                };
                // SAFETY: every corner belongs to exactly one welded vertex, so no two threads write it.
                unsafe { *dst.add(c as usize) = [t[0], t[1], t[2], sign] };
                continue;
            }
            let other = |corner: u32, step: u32| {
                let tri = corner / 3 * 3;
                let local = corner - tri;
                let next = local + step;
                welded[(tri + if next >= 3 { next - 3 } else { next }) as usize]
            };

            group.clear();
            group.extend(0..corners.len());
            by_next.clear();
            by_next.extend(corners.iter().enumerate().map(|(i, &c)| (other(c, 1), i)));
            by_next.sort_unstable();
            fn root(group: &mut [usize], mut i: usize) -> usize {
                while group[i] != i {
                    group[i] = group[group[i]];
                    i = group[i];
                }
                i
            }
            for (i, &c) in corners.iter().enumerate() {
                let Some(_) = frame(c).tangent else { continue };
                let edge = other(c, 2);
                let first = by_next.partition_point(|e| e.0 < edge);
                for &(_, j) in by_next[first..].iter().take_while(|e| e.0 == edge) {
                    let f = frame(corners[j]);
                    if f.tangent.is_some() && f.upright == frame(c).upright {
                        let (a, b) = (root(&mut group, i), root(&mut group, j));
                        group[a.max(b)] = a.min(b);
                    }
                }
            }

            sums.clear();
            sums.resize(corners.len(), [0.0; 3]);
            for (i, &c) in corners.iter().enumerate() {
                let Some(t) = frame(c).tangent.and_then(|t| on_plane(t, n)) else { continue };
                let tri = c / 3 * 3;
                let local = c - tri;
                let l1 = if local == 2 { 0 } else { local + 1 };
                let l2 = if local == 0 { 2 } else { local - 1 };
                let p0 = vert_pos(geom.tri_indices[c as usize] as usize);
                let p1 = vert_pos(geom.tri_indices[(tri + l1) as usize] as usize);
                let p2 = vert_pos(geom.tri_indices[(tri + l2) as usize] as usize);
                let (Some(e1), Some(e2)) = (on_plane(sub(p1, p0), n), on_plane(sub(p2, p0), n)) else { continue };
                let angle = dot(e1, e2).clamp(-1.0, 1.0).acos();
                let g = root(&mut group, i);
                for k in 0..3 {
                    sums[g][k] += t[k] * angle;
                }
            }

            // Triangles without a UV direction borrow the frame of a neighbour at the same vertex.
            let borrowed = corners.iter().position(|&c| frame(c).tangent.is_some());
            for (i, &c) in corners.iter().enumerate() {
                let source = if frame(c).tangent.is_some() { Some(i) } else { borrowed };
                let value = source.map_or_else(
                    || (any_perpendicular(n), 1.0),
                    |s| {
                        let g = root(&mut group, s);
                        let sign = if frame(corners[s]).upright { 1.0 } else { -1.0 };
                        let t = on_plane(sums[g], n)
                            .or_else(|| frame(corners[s]).tangent.and_then(|t| on_plane(t, n)))
                            .unwrap_or_else(|| any_perpendicular(n));
                        (t, sign)
                    },
                );
                // SAFETY: every corner belongs to exactly one welded vertex, so no two threads write it.
                unsafe { *dst.add(c as usize) = [value.0[0], value.0[1], value.0[2], value.1] };
            }
        }
    });
    out
}

/// Expresses the direction `dir` in the frame of an interpolated normal and tangent, as the inverse of
/// the MikkTSpace decode `x * tangent + y * sign * cross(normal, tangent) + z * normal`.
///
/// `normal` and `tangent` are used as interpolated, without normalizing them. `None` when they are
/// parallel or zero.
#[inline]
pub fn encode_tangent_normal(dir: V3, normal: V3, tangent: V3, sign: f32) -> Option<V3> {
    let bitangent = cross(normal, tangent);
    let area2 = dot(bitangent, bitangent);
    if area2 <= 1e-12 {
        return None;
    }
    let inv_area2 = 1.0 / area2;
    let x = dot(dir, cross(bitangent, normal)) * inv_area2;
    let z = dot(dir, cross(tangent, bitangent)) * inv_area2;
    let y = sign * dot(dir, bitangent) * inv_area2;
    unit([x, y, z])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::attr::{AttrColumn, AttrDomain, semantic};
    use crate::image_io;
    use crate::io_scene::{export_glb_scene, export_glb_scene_with_pbr, export_usda, import_glb_scene, import_usda};
    use crate::material_graph::{ColorDepth, PbrTextureSet, Tex2D};
    use crate::material_layers::bake_tangent_normal_from_highpoly;
    use crate::primitives::{make_cylinder, make_grid, make_uv_sphere};
    use crate::scene::Mesh;

    const SIZE: u32 = 256;

    fn with_corner_uvs(mut mesh: Mesh, map: impl Fn([f32; 2]) -> [f32; 2]) -> Mesh {
        let uvs: Vec<[f32; 2]> = mesh.extract_triangle_uvs().into_iter().map(map).collect();
        mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
        mesh
    }

    /// Adds a fixed tilt to every normal and leaves the surface where it is, so the baked map has to
    /// carry a known world direction.
    fn tilted(low: &Mesh) -> Mesh {
        let mut high = low.clone();
        for v in 0..high.geom.vertex_count() {
            let n = unit([high.geom.nx[v] + 0.3, high.geom.ny[v] + 0.2, high.geom.nz[v] + 0.35]).unwrap();
            (high.geom.nx[v], high.geom.ny[v], high.geom.nz[v]) = (n[0], n[1], n[2]);
        }
        high.geom.recompute_aabb();
        high.ray_bvh.invalidate();
        high.ensure_ray_bvh();
        high
    }

    fn bake(low: &Mesh, high: &Mesh) -> Tex2D {
        bake_tangent_normal_from_highpoly(low, high, SIZE, SIZE, 0.05, 0)
    }

    /// Largest angle in degrees between the high-poly normal and the baked normal, read back at each
    /// triangle's centre with the U and V directions its own UVs define, as the viewport does.
    fn worst_error(low: &Mesh, high: &Mesh) -> (f32, usize) {
        let map = bake(low, high);
        let (g, uvs, shown) = (&low.geom, low.extract_triangle_uvs(), low.shown_corner_normals());
        let mut worst = 0.0f32;
        let mut checked = 0;
        for t in 0..g.tri_count() {
            let c = t * 3;
            let vs = [0, 1, 2].map(|k| g.tri_indices[c + k] as usize);
            let p = vs.map(|v| [g.px[v], g.py[v], g.pz[v]]);
            let (d1, d2) = (sub(p[1], p[0]), sub(p[2], p[0]));
            let (a, b) = (sub2(uvs[c + 1], uvs[c]), sub2(uvs[c + 2], uvs[c]));
            let area = a[0] * b[1] - b[0] * a[1];
            // Skip slivers: their centre texel can belong to a neighbour.
            if area.abs() * (SIZE * SIZE) as f32 <= 8.0 {
                continue;
            }
            // The texel under the centre, and that texel's own position in the triangle.
            let mid = [0, 1].map(|k| (uvs[c][k] + uvs[c + 1][k] + uvs[c + 2][k]) / 3.0);
            let texel = mid.map(|x| ((x * SIZE as f32) as usize).min(SIZE as usize - 1));
            let q = sub2(texel.map(|x| (x as f32 + 0.5) / SIZE as f32), uvs[c]);
            let (w1, w2) = ((q[0] * b[1] - b[0] * q[1]) / area, (a[0] * q[1] - q[0] * a[1]) / area);
            let mix = |of: [V3; 3]| unit([0, 1, 2].map(|k| of[0][k] * (1.0 - w1 - w2) + of[1][k] * w1 + of[2][k] * w2)).unwrap();
            let n = mix([shown[c], shown[c + 1], shown[c + 2]]);
            let dp_du = [0, 1, 2].map(|k| (b[1] * d1[k] - a[1] * d2[k]) / area);
            let dp_dv = [0, 1, 2].map(|k| (a[0] * d2[k] - b[0] * d1[k]) / area);
            let (tu, tv) = (on_plane(dp_du, n).unwrap(), on_plane(dp_dv, n).unwrap());
            let px = map.data[texel[1] * SIZE as usize + texel[0]];
            let m = [0, 1, 2].map(|k| px[k] * 2.0 - 1.0);
            let got = unit([0, 1, 2].map(|k| tu[k] * m[0] + tv[k] * m[1] + n[k] * m[2])).unwrap();
            worst = worst.max(dot(got, mix(vs.map(|v| [high.geom.nx[v], high.geom.ny[v], high.geom.nz[v]]))).clamp(-1.0, 1.0).acos().to_degrees());
            checked += 1;
        }
        (worst, checked)
    }

    fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] - b[0], a[1] - b[1]]
    }

    #[test]
    fn baked_normals_decode_right_on_every_mirroring() {
        for (name, mirror) in [
            ("built-in", (|uv| uv) as fn([f32; 2]) -> [f32; 2]),
            ("mirrored in U", |uv| [1.0 - uv[0], uv[1]]),
            ("mirrored in V", |uv| [uv[0], 1.0 - uv[1]]),
            ("mirrored in both", |uv| [1.0 - uv[0], 1.0 - uv[1]]),
        ] {
            let low = with_corner_uvs(make_grid(2.0, 2.0, 4, 4), mirror);
            let (worst, checked) = worst_error(&low, &tilted(&low));
            assert_eq!(checked, 32, "{name}");
            assert!(worst < 1.0, "{name}: {worst} degrees off");
        }
    }

    #[test]
    fn baked_normals_decode_right_on_built_in_curved_shapes() {
        // The viewport's per-triangle frame and the smooth tangent differ a little on curved surfaces.
        for (name, low, limit) in [
            ("sphere", make_uv_sphere(1.0, 32, 16), 5.0),
            ("cylinder", make_cylinder(1.0, 2.0, 32, true), 5.0),
        ] {
            let (worst, checked) = worst_error(&low, &tilted(&low));
            println!("{name}: {worst} degrees over {checked} triangles");
            assert!(checked > 20, "{name}: only {checked} triangles");
            assert!(worst < limit, "{name}: {worst} degrees off");
        }
    }

    #[test]
    fn a_smooth_sphere_baked_from_itself_is_flat() {
        let mut low = make_uv_sphere(1.0, 24, 12);
        low.ensure_ray_bvh();
        let map = bake(&low, &low);
        for px in &map.data {
            assert!((px[0] - 0.5).abs() < 0.01 && (px[1] - 0.5).abs() < 0.01 && px[2] > 0.99, "not flat: {px:?}");
        }
    }

    #[test]
    fn frames_are_orthonormal_and_shared_across_smooth_edges() {
        let mesh = make_uv_sphere(1.0, 24, 12);
        let uvs = mesh.extract_triangle_uvs();
        let frames = corner_tangents(&mesh.geom, &uvs, &mesh.shown_corner_normals());
        let mut at: HashMap<[u32; 3], [f32; 4]> = HashMap::new();
        for (c, t) in frames.iter().enumerate() {
            let v = mesh.geom.tri_indices[c] as usize;
            let n = [mesh.geom.nx[v], mesh.geom.ny[v], mesh.geom.nz[v]];
            assert!((dot([t[0], t[1], t[2]], [t[0], t[1], t[2]]) - 1.0).abs() < 1e-4);
            assert!(dot([t[0], t[1], t[2]], n).abs() < 1e-3);
            assert_eq!(t[3], -1.0, "the built-in sphere UVs are mirrored");
            let key = [v as u32, uvs[c][0].to_bits(), uvs[c][1].to_bits()];
            assert_eq!(*at.entry(key).or_insert(*t), *t, "one frame per vertex and UV");
        }
    }

    #[test]
    fn degenerate_uvs_and_triangles_still_give_unit_frames() {
        let flat = with_corner_uvs(make_grid(1.0, 1.0, 2, 2), |_| [0.5, 0.5]);
        let mut collapsed = make_grid(1.0, 1.0, 2, 2);
        collapsed.geom.px.iter_mut().for_each(|x| *x = 0.0);
        for mesh in [flat, collapsed] {
            for t in corner_tangents(&mesh.geom, &mesh.extract_triangle_uvs(), &mesh.shown_corner_normals()) {
                assert!(t.iter().all(|c| c.is_finite()));
                assert!((dot([t[0], t[1], t[2]], [t[0], t[1], t[2]]) - 1.0).abs() < 1e-4 && t[3].abs() == 1.0);
            }
        }
    }

    /// Two quads that share an edge in 3D, laid out mirrored on the same UV square.
    fn mirrored_pair() -> Mesh {
        let grid = make_grid(2.0, 1.0, 2, 1);
        with_corner_uvs(grid, |uv| [if uv[0] > 0.5 { 1.0 - uv[0] } else { uv[0] }, uv[1]])
    }

    #[test]
    fn glb_keeps_both_sides_of_a_seam_with_v_down_and_tangents() {
        let mesh = mirrored_pair();
        let glb = export_glb_scene(&mesh, None, &[]);
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert!(std::str::from_utf8(&glb[20..20 + json_len]).unwrap().contains("\"TANGENT\""));
        let back = import_glb_scene(&glb).unwrap().mesh;
        assert_eq!(back.geom.vertex_count(), mesh.geom.vertex_count() + 2, "the two vertices on the fold are repeated");
        for (a, b) in back.extract_triangle_uvs().iter().zip(mesh.extract_triangle_uvs()) {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5, "{a:?} {b:?}");
        }

        let mut seams = make_uv_sphere(1.0, 16, 8);
        seams.uv_smart_project(0.65, 0.02);
        let back = import_glb_scene(&export_glb_scene(&seams, None, &[])).unwrap().mesh;
        for (a, b) in back.extract_triangle_uvs().iter().zip(seams.extract_triangle_uvs()) {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5, "{a:?} {b:?}");
        }
    }

    #[test]
    fn usd_keeps_seams() {
        let mesh = mirrored_pair();
        let back = import_usda(&export_usda(&mesh, None)).unwrap().mesh;
        for (a, b) in back.extract_triangle_uvs().iter().zip(mesh.extract_triangle_uvs()) {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5, "{a:?} {b:?}");
        }
    }

    #[test]
    fn exported_images_put_the_top_of_the_map_first() {
        let mut set = PbrTextureSet::new(4, 4);
        for x in 0..4 {
            set.base_color.data[x] = [1.0, 0.0, 0.0, 1.0]; // V = 0, the bottom
        }
        let glb = export_glb_scene_with_pbr(&make_grid(1.0, 1.0, 1, 1), None, &[], Some(&set), crate::io_scene::TextureFormat::Png);
        let png = glb.windows(8).position(|w| w == b"\x89PNG\r\n\x1a\n").unwrap();
        let first = image_io::decode_png(&glb[png..], true).unwrap();
        assert!(first.data[12][0] > 0.9 && first.data[12][1] < 0.1, "bottom row last in the file");
        let back = import_glb_scene(&glb).unwrap().pbr_textures.unwrap();
        assert!(back.base_color.data[0][0] > 0.9 && back.base_color.data[0][1] < 0.1);
        let (_, _, exr) = image_io::decode_exr_channels(&image_io::encode_exr_pbr_set(&set, ColorDepth::F32Float)).unwrap();
        assert_eq!((exr["R"][12], exr["G"][12]), (1.0, 0.0));
    }
}
