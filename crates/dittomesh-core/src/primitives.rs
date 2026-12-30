//! Procedural primitive mesh generators (Box, Grid, UV Sphere, Icosphere, Cylinder, Torus).

use std::f32::consts::TAU;

use crate::det_hash::DetHashMap;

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

    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let mut geom = GeometryStore::default();
    if v_count >= 16_384 {
        let mut px = vec![0.0f32; v_count];
        let mut pz = vec![0.0f32; v_count];
        let px_ptr = px.as_mut_ptr() as usize;
        let pz_ptr = pz.as_mut_ptr() as usize;
        let inv_cols = 1.0 / cols as f32;
        let inv_rows = 1.0 / rows as f32;
        crate::pool::parallel_for(vz, 8, |z_beg, z_end| unsafe {
            let pxp = px_ptr as *mut f32;
            let pzp = pz_ptr as *mut f32;
            for iz in z_beg..z_end {
                let z = (iz as f32 * inv_rows - 0.5) * depth;
                let row_off = iz * vx;
                for ix in 0..vx {
                    let x = (ix as f32 * inv_cols - 0.5) * width;
                    *pxp.add(row_off + ix) = x;
                    *pzp.add(row_off + ix) = z;
                }
            }
        });
        let mut tri_indices = vec![0u32; t_count * 3];
        let idx_ptr = tri_indices.as_mut_ptr() as usize;
        crate::pool::parallel_for(rows_u, 8, |z_beg, z_end| unsafe {
            let ip = idx_ptr as *mut u32;
            for iz in z_beg..z_end {
                let row_v0 = iz * vx;
                let row_v1 = (iz + 1) * vx;
                let row_i = iz * cols_u * 6;
                for ix in 0..cols_u {
                    let a = (row_v0 + ix) as u32;
                    let b = a + 1;
                    let d = (row_v1 + ix) as u32;
                    let c = d + 1;
                    let off = row_i + ix * 6;
                    *ip.add(off) = a;
                    *ip.add(off + 1) = d;
                    *ip.add(off + 2) = c;
                    *ip.add(off + 3) = a;
                    *ip.add(off + 4) = c;
                    *ip.add(off + 5) = b;
                }
            }
        });
        let mut tri_to_face = vec![0u32; t_count];
        let tf_ptr = tri_to_face.as_mut_ptr() as usize;
        crate::pool::parallel_for(t_count, 16_384, |beg, end| unsafe {
            let tp = tf_ptr as *mut u32;
            for i in beg..end {
                *tp.add(i) = i as u32;
            }
        });
        geom.px = px;
        geom.py = vec![0.0; v_count];
        geom.pz = pz;
        geom.nx = vec![0.0; v_count];
        geom.ny = vec![1.0; v_count];
        geom.nz = vec![0.0; v_count];
        geom.tri_indices = tri_indices;
        geom.tri_to_face = tri_to_face;
        let hx = 0.5 * width;
        let hz = 0.5 * depth;
        geom.aabb = crate::geometry::Aabb {
            min: [(-hx).min(hx), 0.0, (-hz).min(hz)],
            max: [(-hx).max(hx), 0.0, (-hz).max(hz)],
        };
    } else {
        geom = GeometryStore::with_capacity(v_count, t_count);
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
        for iz in 0..rows_u {
            for ix in 0..cols_u {
                let a = (iz * vx + ix) as u32;
                let b = a + 1;
                let c = ((iz + 1) * vx + ix + 1) as u32;
                let d = ((iz + 1) * vx + ix) as u32;
                geom.tri_indices.extend_from_slice(&[a, d, c, a, c, b]);
            }
        }
        geom.tri_to_face = (0..t_count as u32).collect();
        geom.recompute_aabb();
    }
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

    let mut mid_cache: DetHashMap<u64, u32> = DetHashMap::default();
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

    let v_count = verts.len();
    let t_count = tris.len();
    let mut geom = if v_count >= 16_384 {
        let mut g = GeometryStore::default();
        let mut px = vec![0.0f32; v_count];
        let mut py = vec![0.0f32; v_count];
        let mut pz = vec![0.0f32; v_count];
        let mut nx = vec![0.0f32; v_count];
        let mut ny = vec![0.0f32; v_count];
        let mut nz = vec![0.0f32; v_count];
        let pxp = px.as_mut_ptr() as usize;
        let pyp = py.as_mut_ptr() as usize;
        let pzp = pz.as_mut_ptr() as usize;
        let nxp = nx.as_mut_ptr() as usize;
        let nyp = ny.as_mut_ptr() as usize;
        let nzp = nz.as_mut_ptr() as usize;
        crate::pool::parallel_for(v_count, 4096, |beg, end| unsafe {
            for i in beg..end {
                let p = verts[i];
                let inv_len = 1.0 / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
                *(pxp as *mut f32).add(i) = p[0];
                *(pyp as *mut f32).add(i) = p[1];
                *(pzp as *mut f32).add(i) = p[2];
                *(nxp as *mut f32).add(i) = p[0] * inv_len;
                *(nyp as *mut f32).add(i) = p[1] * inv_len;
                *(nzp as *mut f32).add(i) = p[2] * inv_len;
            }
        });
        let mut tri_indices = vec![0u32; t_count * 3];
        let mut tri_to_face = vec![0u32; t_count];
        let ip = tri_indices.as_mut_ptr() as usize;
        let tfp = tri_to_face.as_mut_ptr() as usize;
        crate::pool::parallel_for(t_count, 8192, |beg, end| unsafe {
            let idx = ip as *mut u32;
            let tf = tfp as *mut u32;
            for i in beg..end {
                let [a, b, c] = tris[i];
                *idx.add(i * 3) = a;
                *idx.add(i * 3 + 1) = b;
                *idx.add(i * 3 + 2) = c;
                *tf.add(i) = i as u32;
            }
        });
        g.px = px;
        g.py = py;
        g.pz = pz;
        g.nx = nx;
        g.ny = ny;
        g.nz = nz;
        g.tri_indices = tri_indices;
        g.tri_to_face = tri_to_face;
        g
    } else {
        let mut g = GeometryStore::with_capacity(v_count, t_count);
        for p in &verts {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            g.px.push(p[0]);
            g.py.push(p[1]);
            g.pz.push(p[2]);
            g.nx.push(p[0] / len);
            g.ny.push(p[1] / len);
            g.nz.push(p[2] / len);
        }
        for [a, b, c] in &tris {
            g.tri_indices.extend_from_slice(&[*a, *b, *c]);
        }
        g.tri_to_face = (0..t_count as u32).collect();
        g
    };
    geom.recompute_aabb();
    let topo = if subdivisions <= 4 {
        Some(HalfEdgeMesh::from_triangles(verts.len(), &geom.tri_indices))
    } else {
        None
    };
    let mut mesh = Mesh::from_parts("Icosphere", geom, topo);
    set_mesh_smooth(&mut mesh);
    mesh
}

/// Builds a quad torus centered at the origin in the XZ plane.
pub fn make_torus(major_radius: f32, minor_radius: f32, major_segs: u32, minor_segs: u32) -> Mesh {
    let major = major_segs.max(3) as usize;
    let minor = minor_segs.max(3) as usize;
    let mut verts = Vec::with_capacity(major * minor);
    let minor_sc: Vec<(f32, f32)> = (0..minor)
        .map(|j| ((j as f32 / minor as f32) * TAU).sin_cos())
        .collect();
    for i in 0..major {
        let u = (i as f32 / major as f32) * TAU;
        let (su, cu) = u.sin_cos();
        for &(sv, cv) in &minor_sc {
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
            flat.extend_from_slice(&[a, d, c, b]);
            offsets.push(flat.len() as u32);
        }
    }
    let _ = AttributeStore::default();
    let mut mesh = Mesh::from_polygons("Torus", &verts, &offsets, &flat);
    set_mesh_smooth(&mut mesh);
    mesh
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

    let seg_sc: Vec<(f32, f32, f32)> = (0..segs)
        .map(|si| {
            let u = si as f32 / segs as f32;
            let (st, ct) = (u * TAU).sin_cos();
            (u, st, ct)
        })
        .collect();
    for ri in 1..rgs {
        let v = 1.0 - (ri as f32 / rgs as f32);
        let phi = (ri as f32 / rgs as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        let r_sp = r * sp;
        let y = r * cp;
        for &(u, st, ct) in &seg_sc {
            verts.push([r_sp * ct, y, r_sp * st]);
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
    set_mesh_smooth(&mut mesh);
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
        let ring_sc: Vec<(f32, f32, f32)> = (0..segs)
            .map(|i| {
                let u = i as f32 / segs as f32;
                let (s, c) = (u * TAU).sin_cos();
                (u, s, c)
            })
            .collect();
        for &(u, s, c) in &ring_sc {
            verts.push([c * rb, -hy, s * rb]);
            uvs.push([u, 0.0]);
        }
        for &(u, s, c) in &ring_sc {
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

    let seg_sc: Vec<(f32, f32, f32)> = (0..segs)
        .map(|si| {
            let u = si as f32 / segs as f32;
            let (st, ct) = (u * TAU).sin_cos();
            (u, st, ct)
        })
        .collect();
    let mut ring_starts = Vec::with_capacity(hr * 2);
    // Upper hemisphere rings (1..=hr)
    for ri in 1..=hr {
        let phi = (ri as f32 / hr as f32) * (std::f32::consts::FRAC_PI_2);
        let (sp, cp) = phi.sin_cos();
        let r_sp = r * sp;
        let y = half_h + r * cp;
        let v = 1.0 - 0.35 * (ri as f32 / hr as f32);
        ring_starts.push(verts.len() as u32);
        for &(u, st, ct) in &seg_sc {
            verts.push([r_sp * ct, y, r_sp * st]);
            uvs.push([u, v]);
        }
    }
    // Lower hemisphere rings (0..hr)
    for ri in 0..hr {
        let phi = std::f32::consts::FRAC_PI_2 + (ri as f32 / hr as f32) * std::f32::consts::FRAC_PI_2;
        let (sp, cp) = phi.sin_cos();
        let r_sp = r * sp;
        let y = -half_h + r * cp;
        let v = 0.35 * (1.0 - ri as f32 / hr as f32);
        ring_starts.push(verts.len() as u32);
        for &(u, st, ct) in &seg_sc {
            verts.push([r_sp * ct, y, r_sp * st]);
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
fn set_mesh_smooth(mesh: &mut Mesh) {
    if let AttrColumn::F32(col) = mesh.attrs.ensure_column(
        AttrDomain::Mesh,
        "auto_smooth_cos",
        AttrType::F32,
        1,
    ) {
        if col.is_empty() {
            col.push(-1.1);
        } else {
            col[0] = -1.1;
        }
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
    cache: &mut DetHashMap<u64, u32>,
    a: u32,
    b: u32,
    radius: f32,
) -> u32 {
    let key = if a < b { ((a as u64) << 32) | b as u64 } else { ((b as u64) << 32) | a as u64 };
    *cache.entry(key).or_insert_with(|| {
        let pa = verts[a as usize];
        let pb = verts[b as usize];
        let mid = normalize_scaled(
            [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])],
            radius,
        );
        let id = verts.len() as u32;
        verts.push(mid);
        id
    })
}

/// Builds a pole-free **Quad Sphere** (watertight all-quad cube-sphere using Everitt–Nowell equal-area
/// projection) with exact analytical sphere normals and isotropic tileable corner UVs:
/// - Zero polar pinch, zero radial triangle fan, and zero tangent singularity at `+Y`/`-Y` poles!
/// - Continuous C0 tileable UVs across all 4 equatorial faces (`u in [0, 2]`) and front-to-poles (`+Z <-> ±Y`).
/// Ideal for Material Preview spheres and isotropic sculpting/painting.
pub fn make_quad_sphere(radius: f32, subdivisions: u32) -> Mesh {
    let n = subdivisions.clamp(2, 64) as usize;
    let r = radius.max(1e-4);

    let faces: [([f32; 3], [f32; 3], [f32; 3], f32, f32); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0, 0.25),   // +Z Front
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], 0.5, 0.25),  // +X Right
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, 0.25), // -Z Back
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 1.5, 0.25),  // -X Left
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.0, 0.75),  // +Y Top
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, -0.25), // -Y Bottom
    ];

    let mut vert_map: DetHashMap<(i32, i32, i32), u32> = DetHashMap::with_capacity_and_hasher(6 * n * n + 2, Default::default());
    let mut verts: Vec<[f32; 3]> = Vec::with_capacity(6 * n * n + 2);
    let mut vert_uvs: Vec<[f32; 2]> = Vec::with_capacity(6 * n * n + 2);
    let mut offsets: Vec<u32> = Vec::with_capacity(6 * n * n + 1);
    let mut flat: Vec<u32> = Vec::with_capacity(6 * n * n * 4);
    let mut quad_vids: Vec<[u32; 4]> = Vec::with_capacity(6 * n * n);
    let mut quad_uvs: Vec<[[f32; 2]; 4]> = Vec::with_capacity(6 * n * n);
    offsets.push(0);

    let inv_n = 1.0 / n as f32;
    let mut grid_vid = vec![0u32; (n + 1) * (n + 1)];
    let mut grid_uv = vec![[0.0f32; 2]; (n + 1) * (n + 1)];
    for &(nf, rf, uf, u0, v0) in &faces {
        for iy in 0..=n {
            let fy = iy as f32 * inv_n;
            let ty = fy * 2.0 - 1.0;
            for ix in 0..=n {
                let fx = ix as f32 * inv_n;
                let tx = fx * 2.0 - 1.0;
                let cx = nf[0] + rf[0] * tx + uf[0] * ty;
                let cy = nf[1] + rf[1] * tx + uf[1] * ty;
                let cz = nf[2] + rf[2] * tx + uf[2] * ty;
                let key = (
                    (cx * n as f32).round() as i32,
                    (cy * n as f32).round() as i32,
                    (cz * n as f32).round() as i32,
                );
                let uv = [u0 + fx * 0.5, v0 + fy * 0.5];
                let vid = *vert_map.entry(key).or_insert_with(|| {
                    let x2 = cx * cx;
                    let y2 = cy * cy;
                    let z2 = cz * cz;
                    let sx = cx * (1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0).max(0.0).sqrt();
                    let sy = cy * (1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0).max(0.0).sqrt();
                    let sz = cz * (1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0).max(0.0).sqrt();
                    let id = verts.len() as u32;
                    verts.push([sx * r, sy * r, sz * r]);
                    vert_uvs.push(uv);
                    id
                });
                grid_vid[iy * (n + 1) + ix] = vid;
                grid_uv[iy * (n + 1) + ix] = uv;
            }
        }
        for iy in 0..n {
            for ix in 0..n {
                let i00 = iy * (n + 1) + ix;
                let i10 = i00 + 1;
                let i11 = i00 + (n + 1) + 1;
                let i01 = i00 + (n + 1);
                let qv = [grid_vid[i00], grid_vid[i10], grid_vid[i11], grid_vid[i01]];
                let qu = [grid_uv[i00], grid_uv[i10], grid_uv[i11], grid_uv[i01]];
                flat.extend_from_slice(&qv);
                offsets.push(flat.len() as u32);
                quad_vids.push(qv);
                quad_uvs.push(qu);
            }
        }
    }

    let mut mesh = Mesh::from_polygons("QuadSphere", &verts, &offsets, &flat);
    for i in 0..mesh.geom.vertex_count() {
        let len = (mesh.geom.px[i].powi(2) + mesh.geom.py[i].powi(2) + mesh.geom.pz[i].powi(2)).sqrt().max(1e-12);
        mesh.geom.nx[i] = mesh.geom.px[i] / len;
        mesh.geom.ny[i] = mesh.geom.py[i] / len;
        mesh.geom.nz[i] = mesh.geom.pz[i] / len;
    }
    // Bind exact corner UVs matching `topo.extract_triangles` diagonal split order!
    let tc = mesh.geom.tri_count();
    let mut tri_corner_uvs = vec![[0.0f32; 2]; tc * 3];
    for t in 0..tc {
        let fid = mesh.geom.tri_to_face[t] as usize;
        let qv = quad_vids[fid];
        let qu = quad_uvs[fid];
        for k in 0..3 {
            let vid = mesh.geom.tri_indices[t * 3 + k];
            let pos = qv.iter().position(|&v| v == vid).unwrap_or(0);
            tri_corner_uvs[t * 3 + k] = qu[pos];
        }
    }
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Vertex, semantic::UV0, AttrType::Vec2, verts.len())
    {
        *col = vert_uvs;
    }
    if let AttrColumn::Vec2(col) =
        mesh.attrs.ensure_column(AttrDomain::Corner, semantic::UV0, AttrType::Vec2, tri_corner_uvs.len())
    {
        *col = tri_corner_uvs;
    }
    set_mesh_smooth(&mut mesh);
    mesh
}

#[cfg(test)]
mod sphere_uv_tests {
    use super::*;

    #[test]
    fn quad_sphere_eliminates_uv_sphere_pole_singularity_and_keeps_uniform_texel_density() {
        let mut qs = make_quad_sphere(1.15, 16);
        let tc = qs.geom.tri_count();
        assert_eq!(tc, 6 * 16 * 16 * 2);
        let uvs = qs.attrs.uv0_corner().expect("quad sphere corner UVs");
        assert_eq!(uvs.len(), tc * 3);

        // 1. Verify outward 3D winding, consistent UV orientation (0 flipped UV tris), and uniform texel density!
        let mut min_td = f32::INFINITY;
        let mut max_td = 0.0f32;
        for t in 0..tc {
            let tb = t * 3;
            let (a, b, c) = (
                qs.geom.tri_indices[tb] as usize,
                qs.geom.tri_indices[tb + 1] as usize,
                qs.geom.tri_indices[tb + 2] as usize,
            );
            let p0 = [qs.geom.px[a], qs.geom.py[a], qs.geom.pz[a]];
            let p1 = [qs.geom.px[b], qs.geom.py[b], qs.geom.pz[b]];
            let p2 = [qs.geom.px[c], qs.geom.py[c], qs.geom.pz[c]];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let cen = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0];
            assert!(n[0] * cen[0] + n[1] * cen[1] + n[2] * cen[2] > 0.0, "Tri {t} must face outward");

            let area3d = 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let u0 = uvs[tb];
            let u1 = uvs[tb + 1];
            let u2 = uvs[tb + 2];
            let area_uv = 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]));
            assert!(area_uv > 1e-8, "QuadSphere tri {t} must have positive non-flipped UV area, got {area_uv}");
            let td = (area_uv / area3d.max(1e-12)).sqrt();
            min_td = min_td.min(td);
            max_td = max_td.max(td);
        }
        assert!(
            max_td / min_td < 1.35,
            "QuadSphere texel density ratio must stay uniform everywhere (< 1.35x), got {:.2}x",
            max_td / min_td
        );

        // 2. Verify zero UV seam discontinuity at the +Y and -Y poles!
        let mut sc = crate::viewport::SurfaceRenderCache::default();
        sc.sync(&mut qs);
        let pole_verts: Vec<usize> = (0..qs.geom.vertex_count())
            .filter(|&v| qs.geom.px[v].abs() < 1e-4 && qs.geom.pz[v].abs() < 1e-4)
            .collect();
        assert_eq!(pole_verts.len(), 2, "Expected exact +Y and -Y pole vertices");
        for &pv in &pole_verts {
            let rv_cnt = sc.source_verts.iter().filter(|&&sv| sv as usize == pv).count();
            assert_eq!(rv_cnt, 1, "QuadSphere pole vertex {pv} must have ZERO UV seam splits (got {rv_cnt})");
        }

        // 3. Contrast: verify UV Sphere preserves exact lat-long tool semantics (no flipped UV tris, exact pole normal).
        let mut uvsph = make_uv_sphere(1.15, 48, 32);
        let uv_c = uvsph.attrs.uv0_corner().expect("uv sphere corner UVs");
        for t in 0..uvsph.geom.tri_count() {
            let u0 = uv_c[t * 3];
            let u1 = uv_c[t * 3 + 1];
            let u2 = uv_c[t * 3 + 2];
            let area_uv = (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
            assert!(area_uv < -1e-9, "UV sphere tri {t} must keep consistent non-folded UV orientation");
        }
        let mut sc2 = crate::viewport::SurfaceRenderCache::default();
        sc2.sync(&mut uvsph);
        // Pole vertex 0 has 48 split UV corners on a lat-long UV sphere — confirming why Material Preview needs QuadSphere!
        let pole0_splits = sc2.source_verts.iter().filter(|&&sv| sv == 0).count();
        assert_eq!(pole0_splits, 48);
    }

    #[test]
    fn all_closed_primitives_are_watertight_with_positive_volume() {
        let meshes = [
            ("cube", make_cube(2.0)),
            ("uv_sphere", make_uv_sphere(1.0, 24, 12)),
            ("icosphere", make_icosphere(1.0, 2)),
            ("quad_sphere", make_quad_sphere(1.0, 8)),
            ("torus", make_torus(1.0, 0.35, 48, 24)),
            ("cylinder", make_cylinder(0.6, 2.0, 24, true)),
            ("cone_pointed", make_cone(0.8, 0.0, 2.0, 24, true)),
            ("cone_inverted", make_cone(0.0, 0.8, 2.0, 24, true)),
            ("cone_frustum", make_cone(0.8, 0.4, 2.0, 24, true)),
            ("capsule", make_capsule(0.5, 1.2, 24, 6)),
        ];
        for (name, m) in &meshes {
            let g = &m.geom;
            let mut dir_edges: DetHashMap<(u32, u32), i32> = DetHashMap::default();
            let mut vol6 = 0.0f64;
            for tri in g.tri_indices.chunks_exact(3) {
                for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    *dir_edges.entry((u, v)).or_insert(0) += 1;
                }
                let p = |i: u32| [g.px[i as usize] as f64, g.py[i as usize] as f64, g.pz[i as usize] as f64];
                let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
                let cr = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
                vol6 += a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2];
            }
            let open = dir_edges.iter().filter(|&(&(u, v), &c)| dir_edges.get(&(v, u)).copied().unwrap_or(0) != c).count();
            let non_man = dir_edges.values().filter(|&&c| c > 1).count();
            let vol = vol6 / 6.0;
            assert_eq!(open, 0, "{name}: expected 0 open edges, got {open}");
            assert_eq!(non_man, 0, "{name}: expected 0 non-manifold edges, got {non_man}");
            assert!(vol > 0.0, "{name}: expected positive signed volume, got {vol}");
        }
    }
}
