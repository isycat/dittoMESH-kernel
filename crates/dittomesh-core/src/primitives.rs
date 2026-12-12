//! Procedural primitive mesh generators (Box, Grid, UV Sphere, Icosphere, Cylinder, Torus).

use std::collections::HashMap;
use std::f32::consts::TAU;

use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::geometry::GeometryStore;
use crate::scene::Mesh;
use crate::topology::HalfEdgeMesh;

/// Builds a quad unit cube centered at the origin with side length `size`.
pub fn make_cube(size: f32) -> Mesh {
    let h = size * 0.5;
    let verts = [
        [-h, -h, -h],
        [h, -h, -h],
        [h, h, -h],
        [-h, h, -h],
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
    ];
    let quads: [[u32; 4]; 6] = [
        [0, 3, 2, 1], // -Z
        [4, 5, 6, 7], // +Z
        [0, 1, 5, 4], // -Y
        [2, 3, 7, 6], // +Y
        [0, 4, 7, 3], // -X
        [1, 2, 6, 5], // +X
    ];
    let mut offsets = Vec::with_capacity(7);
    let mut flat = Vec::with_capacity(24);
    offsets.push(0);
    for q in &quads {
        flat.extend_from_slice(q);
        offsets.push(flat.len() as u32);
    }
    Mesh::from_polygons("Cube", &verts, &offsets, &flat)
}

/// Builds a subdivided planar grid in the XZ plane (`cols` x `rows` quads, centered at origin) with clean UV0.
pub fn make_grid(width: f32, depth: f32, cols: u32, rows: u32) -> Mesh {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let vx = (cols + 1) as usize;
    let vz = (rows + 1) as usize;
    let v_count = vx * vz;
    let f_count = (cols * rows) as usize;

    let mut geom = GeometryStore::with_capacity(v_count, f_count * 2);
    let mut uvs = Vec::with_capacity(v_count);
    for iz in 0..vz {
        let v = iz as f32 / rows as f32;
        let z = (v - 0.5) * depth;
        for ix in 0..vx {
            let u = ix as f32 / cols as f32;
            let x = (u - 0.5) * width;
            geom.push_vertex([x, 0.0, z]);
            uvs.push([u, v]);
        }
    }

    let mut offsets = Vec::with_capacity(f_count + 1);
    let mut flat = Vec::with_capacity(f_count * 4);
    offsets.push(0);
    for iz in 0..rows as usize {
        for ix in 0..cols as usize {
            let a = (iz * vx + ix) as u32;
            let b = a + 1;
            let c = ((iz + 1) * vx + ix + 1) as u32;
            let d = ((iz + 1) * vx + ix) as u32;
            // Winding counter-clockwise from +Y
            flat.extend_from_slice(&[a, d, c, b]);
            offsets.push(flat.len() as u32);
        }
    }

    let topo = HalfEdgeMesh::from_polygons(v_count, &offsets, &flat);
    let mut mesh = Mesh::from_parts("Grid", geom, Some(topo));
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, v_count)
    {
        *col = uvs;
    }
    mesh
}

/// Builds a fast high-resolution triangle grid (ideal for sculpting benchmarks: e.g. 1000x1000 = 1M verts, 2M tris!).
/// Skips HalfEdge construction initially (`topo = None`, promoted lazily on Edit Mode entry) for instant startup.
pub fn make_sculpt_grid(width: f32, depth: f32, cols: u32, rows: u32) -> Mesh {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let vx = (cols + 1) as usize;
    let vz = (rows + 1) as usize;
    let v_count = vx * vz;
    let t_count = (cols as usize) * (rows as usize) * 2;

    let mut geom = GeometryStore::with_capacity(v_count, t_count);
    for iz in 0..vz {
        let v = iz as f32 / rows as f32;
        let z = (v - 0.5) * depth;
        for ix in 0..vx {
            let u = ix as f32 / cols as f32;
            let x = (u - 0.5) * width;
            geom.px.push(x);
            geom.py.push(0.0);
            geom.pz.push(z);
            geom.nx.push(0.0);
            geom.ny.push(1.0);
            geom.nz.push(0.0);
        }
    }
    for iz in 0..rows as usize {
        for ix in 0..cols as usize {
            let a = (iz * vx + ix) as u32;
            let b = a + 1;
            let c = ((iz + 1) * vx + ix + 1) as u32;
            let d = ((iz + 1) * vx + ix) as u32;
            geom.tri_indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    geom.tri_to_face = (0..t_count as u32).collect();
    geom.recompute_aabb();
    Mesh::from_parts("SculptGrid", geom, None)
}

/// Builds a subdivided geodesic icosphere with `subdivisions` levels (0 = 20 tris, 5 = 20k tris, 7 = 327k tris, 8 = 1.3M tris!).
pub fn make_icosphere(radius: f32, subdivisions: u32) -> Mesh {
    let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw_verts: [[f32; 3]; 12] = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let mut verts: Vec<[f32; 3]> = raw_verts
        .iter()
        .map(|p| normalize_scaled(*p, radius))
        .collect();

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
    for _ in 0..subdivisions {
        mid_cache.clear();
        mid_cache.reserve(tris.len() * 3 / 2);
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = get_mid(&mut verts, &mut mid_cache, a, b, radius);
            let bc = get_mid(&mut verts, &mut mid_cache, b, c, radius);
            let ca = get_mid(&mut verts, &mut mid_cache, c, a, radius);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut geom = GeometryStore::with_capacity(verts.len(), tris.len());
    for p in &verts {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
        geom.px.push(p[0]);
        geom.py.push(p[1]);
        geom.pz.push(p[2]);
        geom.nx.push(p[0] / len);
        geom.ny.push(p[1] / len);
        geom.nz.push(p[2] / len);
    }
    for [a, b, c] in &tris {
        geom.tri_indices.extend_from_slice(&[*a, *b, *c]);
    }
    geom.tri_to_face = (0..tris.len() as u32).collect();
    geom.recompute_aabb();
    let topo = if subdivisions <= 4 {
        Some(HalfEdgeMesh::from_triangles(verts.len(), &geom.tri_indices))
    } else {
        None
    };
    Mesh::from_parts("Icosphere", geom, topo)
}

/// Builds a quad torus centered at the origin in the XZ plane.
pub fn make_torus(major_radius: f32, minor_radius: f32, major_segs: u32, minor_segs: u32) -> Mesh {
    let major = major_segs.max(3) as usize;
    let minor = minor_segs.max(3) as usize;
    let mut verts = Vec::with_capacity(major * minor);
    for i in 0..major {
        let u = (i as f32 / major as f32) * TAU;
        let (su, cu) = u.sin_cos();
        for j in 0..minor {
            let v = (j as f32 / minor as f32) * TAU;
            let (sv, cv) = v.sin_cos();
            let r = major_radius + minor_radius * cv;
            verts.push([r * cu, minor_radius * sv, r * su]);
        }
    }
    let mut offsets = Vec::with_capacity(major * minor + 1);
    let mut flat = Vec::with_capacity(major * minor * 4);
    offsets.push(0);
    for i in 0..major {
        let ni = (i + 1) % major;
        for j in 0..minor {
            let nj = (j + 1) % minor;
            let a = (i * minor + j) as u32;
            let b = (ni * minor + j) as u32;
            let c = (ni * minor + nj) as u32;
            let d = (i * minor + nj) as u32;
            flat.extend_from_slice(&[a, b, c, d]);
            offsets.push(flat.len() as u32);
        }
    }
    let _ = AttributeStore::default();
    Mesh::from_polygons("Torus", &verts, &offsets, &flat)
}

/// Builds a quad plane in the XZ plane with clean UV0.
pub fn make_plane(size: f32) -> Mesh {
    make_grid(size.max(1e-4), size.max(1e-4), 1, 1)
}

/// Builds a circular disk/ngon or triangle-fan circle in the XZ plane (`fill_type`: 0=none/fan, 1=ngon, 2=trifan).
pub fn make_circle(radius: f32, vertices: u32, fill_ngon: bool) -> Mesh {
    let n = vertices.clamp(3, 256) as usize;
    let r = radius.max(1e-4);
    let mut verts = Vec::with_capacity(n + 1);
    let mut uvs = Vec::with_capacity(n + 1);
    for i in 0..n {
        let a = (i as f32 / n as f32) * TAU;
        let (sa, ca) = a.sin_cos();
        verts.push([ca * r, 0.0, sa * r]);
        uvs.push([0.5 + 0.5 * ca, 0.5 + 0.5 * sa]);
    }
    let mut offsets = vec![0u32];
    let mut flat = Vec::new();
    if fill_ngon {
        // CCW from +Y: reverse angle order
        for i in (0..n).rev() {
            flat.push(i as u32);
        }
        offsets.push(flat.len() as u32);
    } else {
        let center = n as u32;
        verts.push([0.0, 0.0, 0.0]);
        uvs.push([0.5, 0.5]);
        for i in 0..n {
            let ni = (i + 1) % n;
            flat.extend_from_slice(&[center, ni as u32, i as u32]);
            offsets.push(flat.len() as u32);
        }
    }
    let mut mesh = Mesh::from_polygons("Circle", &verts, &offsets, &flat);
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = uvs;
    }
    mesh
}

/// Builds a standard Blender UV Sphere (`segments` meridians x `rings` latitudes) with clean poles and UV0.
pub fn make_uv_sphere(radius: f32, segments: u32, rings: u32) -> Mesh {
    let segs = segments.clamp(3, 256) as usize;
    let rgs = rings.clamp(3, 128) as usize;
    let r = radius.max(1e-4);
    let mut verts = Vec::with_capacity(2 + (rgs - 1) * segs);
    let mut uvs = Vec::with_capacity(2 + (rgs - 1) * segs);

    // Top pole (0) and bottom pole (1)
    verts.push([0.0, r, 0.0]);
    uvs.push([0.5, 1.0]);
    verts.push([0.0, -r, 0.0]);
    uvs.push([0.5, 0.0]);

    for ri in 1..rgs {
        let v = 1.0 - (ri as f32 / rgs as f32);
        let phi = (ri as f32 / rgs as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for si in 0..segs {
            let u = si as f32 / segs as f32;
            let theta = u * TAU;
            let (st, ct) = theta.sin_cos();
            verts.push([r * sp * ct, r * cp, r * sp * st]);
            uvs.push([u, v]);
        }
    }

    let mut offsets = vec![0u32];
    let mut flat = Vec::new();
    let ring_start = |ri: usize| -> u32 { (2 + (ri - 1) * segs) as u32 };

    // Top cap triangles
    for si in 0..segs {
        let nsi = (si + 1) % segs;
        flat.extend_from_slice(&[0, ring_start(1) + nsi as u32, ring_start(1) + si as u32]);
        offsets.push(flat.len() as u32);
    }
    // Middle quads
    for ri in 1..(rgs - 1) {
        let r0 = ring_start(ri);
        let r1 = ring_start(ri + 1);
        for si in 0..segs {
            let nsi = (si + 1) % segs;
            flat.extend_from_slice(&[r0 + si as u32, r0 + nsi as u32, r1 + nsi as u32, r1 + si as u32]);
            offsets.push(flat.len() as u32);
        }
    }
    // Bottom cap triangles
    let last_r = ring_start(rgs - 1);
    for si in 0..segs {
        let nsi = (si + 1) % segs;
        flat.extend_from_slice(&[1, last_r + si as u32, last_r + nsi as u32]);
        offsets.push(flat.len() as u32);
    }

    let mut mesh = Mesh::from_polygons("UvSphere", &verts, &offsets, &flat);
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = uvs.clone();
    }
    assign_unwrapped_corner_uvs(&mut mesh, &uvs);
    mesh
}

/// Builds a cylinder or truncated cone/frustum along Y (`radius_bottom`, `radius_top`, `depth`, `vertices`, `cap_ends`).
pub fn make_cone(radius_bottom: f32, radius_top: f32, depth: f32, vertices: u32, cap_ends: bool) -> Mesh {
    let segs = vertices.clamp(3, 256) as usize;
    let rb = radius_bottom.max(0.0);
    let rt = radius_top.max(0.0);
    let hy = depth.max(1e-4) * 0.5;
    let mut verts = Vec::new();
    let mut uvs = Vec::new();
    let mut offsets = vec![0u32];
    let mut flat = Vec::new();

    if rb <= 1e-6 && rt <= 1e-6 {
        return make_cube(depth.max(1e-4));
    }

    if rt <= 1e-6 {
        // Pointed cone: bottom ring + apex
        let apex = segs as u32;
        for i in 0..segs {
            let u = i as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            verts.push([c * rb, -hy, s * rb]);
            uvs.push([u, 0.0]);
        }
        verts.push([0.0, hy, 0.0]);
        uvs.push([0.5, 1.0]);
        for i in 0..segs {
            let ni = (i + 1) % segs;
            flat.extend_from_slice(&[i as u32, apex, ni as u32]);
            offsets.push(flat.len() as u32);
        }
        if cap_ends {
            let bc = verts.len() as u32;
            verts.push([0.0, -hy, 0.0]);
            uvs.push([0.5, 0.5]);
            for i in 0..segs {
                let ni = (i + 1) % segs;
                flat.extend_from_slice(&[bc, i as u32, ni as u32]);
                offsets.push(flat.len() as u32);
            }
        }
    } else if rb <= 1e-6 {
        // Inverted cone: top ring + bottom apex
        let apex = segs as u32;
        for i in 0..segs {
            let u = i as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            verts.push([c * rt, hy, s * rt]);
            uvs.push([u, 1.0]);
        }
        verts.push([0.0, -hy, 0.0]);
        uvs.push([0.5, 0.0]);
        for i in 0..segs {
            let ni = (i + 1) % segs;
            flat.extend_from_slice(&[i as u32, ni as u32, apex]);
            offsets.push(flat.len() as u32);
        }
        if cap_ends {
            let tc = verts.len() as u32;
            verts.push([0.0, hy, 0.0]);
            uvs.push([0.5, 0.5]);
            for i in 0..segs {
                let ni = (i + 1) % segs;
                flat.extend_from_slice(&[tc, ni as u32, i as u32]);
                offsets.push(flat.len() as u32);
            }
        }
    } else {
        // Cylinder or Frustum
        for i in 0..segs {
            let u = i as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            verts.push([c * rb, -hy, s * rb]);
            uvs.push([u, 0.0]);
        }
        for i in 0..segs {
            let u = i as f32 / segs as f32;
            let (s, c) = (u * TAU).sin_cos();
            verts.push([c * rt, hy, s * rt]);
            uvs.push([u, 1.0]);
        }
        for i in 0..segs {
            let ni = (i + 1) % segs;
            let b0 = i as u32;
            let b1 = ni as u32;
            let t0 = (segs + i) as u32;
            let t1 = (segs + ni) as u32;
            flat.extend_from_slice(&[b0, t0, t1, b1]);
            offsets.push(flat.len() as u32);
        }
        if cap_ends {
            let bc = verts.len() as u32;
            verts.push([0.0, -hy, 0.0]);
            uvs.push([0.5, 0.5]);
            let tc = verts.len() as u32;
            verts.push([0.0, hy, 0.0]);
            uvs.push([0.5, 0.5]);
            for i in 0..segs {
                let ni = (i + 1) % segs;
                flat.extend_from_slice(&[bc, i as u32, ni as u32]);
                offsets.push(flat.len() as u32);
                flat.extend_from_slice(&[tc, (segs + ni) as u32, (segs + i) as u32]);
                offsets.push(flat.len() as u32);
            }
        }
    }

    let mut mesh = Mesh::from_polygons("Cone", &verts, &offsets, &flat);
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = uvs.clone();
    }
    assign_unwrapped_corner_uvs(&mut mesh, &uvs);
    mesh
}

/// Builds a cylinder along Y (`radius`, `depth`, `vertices`, `cap_ends`) with clean UV0.
pub fn make_cylinder(radius: f32, depth: f32, vertices: u32, cap_ends: bool) -> Mesh {
    let mut m = make_cone(radius.max(1e-4), radius.max(1e-4), depth, vertices, cap_ends);
    m.name = "Cylinder".into();
    m
}

/// Builds a watertight capsule along Y (`radius`, cylinder body `height`, `segments`, hemisphere `rings`).
pub fn make_capsule(radius: f32, height: f32, segments: u32, hemi_rings: u32) -> Mesh {
    let segs = segments.clamp(3, 128) as usize;
    let hr = hemi_rings.clamp(2, 32) as usize;
    let r = radius.max(1e-4);
    let half_h = height.max(0.0) * 0.5;
    let mut verts = Vec::new();
    let mut uvs = Vec::new();

    // Top pole (0), Bottom pole (1)
    verts.push([0.0, half_h + r, 0.0]);
    uvs.push([0.5, 1.0]);
    verts.push([0.0, -half_h - r, 0.0]);
    uvs.push([0.5, 0.0]);

    let mut ring_starts = Vec::new();
    // Upper hemisphere rings (1..=hr)
    for ri in 1..=hr {
        let phi = (ri as f32 / hr as f32) * (std::f32::consts::FRAC_PI_2);
        let (sp, cp) = phi.sin_cos();
        let y = half_h + r * cp;
        let v = 1.0 - 0.35 * (ri as f32 / hr as f32);
        ring_starts.push(verts.len() as u32);
        for si in 0..segs {
            let u = si as f32 / segs as f32;
            let (st, ct) = (u * TAU).sin_cos();
            verts.push([r * sp * ct, y, r * sp * st]);
            uvs.push([u, v]);
        }
    }
    // Lower hemisphere rings (0..hr)
    for ri in 0..hr {
        let phi = std::f32::consts::FRAC_PI_2 + (ri as f32 / hr as f32) * std::f32::consts::FRAC_PI_2;
        let (sp, cp) = phi.sin_cos();
        let y = -half_h + r * cp;
        let v = 0.35 * (1.0 - ri as f32 / hr as f32);
        ring_starts.push(verts.len() as u32);
        for si in 0..segs {
            let u = si as f32 / segs as f32;
            let (st, ct) = (u * TAU).sin_cos();
            verts.push([r * sp * ct, y, r * sp * st]);
            uvs.push([u, v]);
        }
    }

    let mut offsets = vec![0u32];
    let mut flat = Vec::new();
    let first_r = ring_starts[0];
    for si in 0..segs {
        let nsi = (si + 1) % segs;
        flat.extend_from_slice(&[0, first_r + nsi as u32, first_r + si as u32]);
        offsets.push(flat.len() as u32);
    }
    for w in ring_starts.windows(2) {
        let (r0, r1) = (w[0], w[1]);
        for si in 0..segs {
            let nsi = (si + 1) % segs;
            flat.extend_from_slice(&[r0 + si as u32, r0 + nsi as u32, r1 + nsi as u32, r1 + si as u32]);
            offsets.push(flat.len() as u32);
        }
    }
    let last_r = *ring_starts.last().unwrap();
    for si in 0..segs {
        let nsi = (si + 1) % segs;
        flat.extend_from_slice(&[1, last_r + si as u32, last_r + nsi as u32]);
        offsets.push(flat.len() as u32);
    }

    let mut mesh = Mesh::from_polygons("Capsule", &verts, &offsets, &flat);
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = uvs.clone();
    }
    assign_unwrapped_corner_uvs(&mut mesh, &uvs);
    mesh
}

/// Writes per-corner UV0 unwrapped across the `u = 1.0 -> 0.0` meridian seam (with polar corners
/// centered on their triangle base) so closing strips never fold backward across the whole texture.
fn assign_unwrapped_corner_uvs(mesh: &mut Mesh, vert_uvs: &[[f32; 2]]) {
    let tc = mesh.geom.tri_count();
    let mut corner_uvs = Vec::with_capacity(tc * 3);
    for t in 0..tc {
        let tb = t * 3;
        let idx = [
            mesh.geom.tri_indices[tb] as usize,
            mesh.geom.tri_indices[tb + 1] as usize,
            mesh.geom.tri_indices[tb + 2] as usize,
        ];
        let mut tri_uv = [vert_uvs[idx[0]], vert_uvs[idx[1]], vert_uvs[idx[2]]];
        let mut on_axis = [false; 3];
        for k in 0..3 {
            let vi = idx[k];
            let r2 = mesh.geom.px[vi] * mesh.geom.px[vi] + mesh.geom.pz[vi] * mesh.geom.pz[vi];
            on_axis[k] = r2 < 1e-8;
        }
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        for k in 0..3 {
            if !on_axis[k] {
                min_u = min_u.min(tri_uv[k][0]);
                max_u = max_u.max(tri_uv[k][0]);
            }
        }
        if max_u - min_u > 0.5 {
            for k in 0..3 {
                if !on_axis[k] && tri_uv[k][0] < 0.5 {
                    tri_uv[k][0] += 1.0;
                }
            }
        }
        for k in 0..3 {
            if on_axis[k] {
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for j in 0..3 {
                    if !on_axis[j] {
                        sum += tri_uv[j][0];
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    tri_uv[k][0] = sum / cnt;
                }
            }
        }
        corner_uvs.extend_from_slice(&tri_uv);
    }
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Corner, semantic::UV0, AttrType::Vec2, tc * 3)
    {
        *col = corner_uvs;
    }
}

#[inline]
fn normalize_scaled(p: [f32; 3], radius: f32) -> [f32; 3] {
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
    let s = radius / len;
    [p[0] * s, p[1] * s, p[2] * s]
}

fn get_mid(
    verts: &mut Vec<[f32; 3]>,
    cache: &mut HashMap<(u32, u32), u32>,
    a: u32,
    b: u32,
    radius: f32,
) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&id) = cache.get(&key) {
        return id;
    }
    let pa = verts[a as usize];
    let pb = verts[b as usize];
    let mid = normalize_scaled(
        [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])],
        radius,
    );
    let id = verts.len() as u32;
    verts.push(mid);
    cache.insert(key, id);
    id
}
