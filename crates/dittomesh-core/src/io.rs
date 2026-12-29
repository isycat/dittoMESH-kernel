//! Fast zero-bloat Wavefront OBJ import/export (with full n-gon preservation) and binary PLY export.

use std::fmt::Write as _;

use crate::det_hash::{DetHashMap, det_map_with_capacity};
use crate::geometry::GeometryStore;
use crate::io_scene::{attach_face_slots, attach_polygon_corner_uvs, expand_polygon_corners_to_triangles};
use crate::own_normals;
use crate::pool::{map_parts, parallel_for};
use crate::scene::Mesh;

/// Parses Wavefront `.obj` text into a `Mesh`, preserving arbitrary n-gons.
pub fn import_obj(name: &str, obj_text: &str) -> Result<Mesh, String> {
    let est = obj_text.len() / 64;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(est);
    let mut face_offsets: Vec<u32> = Vec::with_capacity(est + 1);
    face_offsets.push(0);
    let mut face_verts: Vec<u32> = Vec::with_capacity(est * 3);
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    // Lazily populated only once a face corner references a `vt` / `vn` entry.
    let mut corner_uvs: Vec<[f32; 2]> = Vec::new();
    let mut any_uv = false;
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut corner_normals: Vec<[f32; 3]> = Vec::new();
    let mut any_normal = false;
    let mut materials: Vec<String> = Vec::new();
    let mut slots: Vec<u32> = Vec::with_capacity(est);
    // Faces before the first material.
    const NO_MATERIAL: u32 = u32::MAX;
    let mut slot = NO_MATERIAL;

    for (line_no, raw_line) in obj_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let x = parse_f32(parts.next(), line_no)?;
                let y = parse_f32(parts.next(), line_no)?;
                let z = parse_f32(parts.next(), line_no)?;
                positions.push([x, y, z]);
            }
            "vt" => {
                let u = parse_f32(parts.next(), line_no)?;
                let v = parts.next().map_or(Ok(0.0), |v| parse_f32(Some(v), line_no))?;
                uvs.push([u, v]);
            }
            "vn" => normals.push([parse_f32(parts.next(), line_no)?, parse_f32(parts.next(), line_no)?, parse_f32(parts.next(), line_no)?]),
            "usemtl" => {
                let name = line["usemtl".len()..].trim();
                let known = materials.iter().position(|m| m == name).unwrap_or_else(|| {
                    materials.push(name.to_string());
                    materials.len() - 1
                });
                slot = known as u32;
            }
            "f" => {
                let start_len = face_verts.len();
                let mut face_had_uv = false;
                let mut face_had_normal = false;
                for tok in parts {
                    let mut refs = tok.split('/');
                    let v_str = refs.next().unwrap_or("");
                    let uv = refs.next().and_then(|t| listed(&uvs, t));
                    let normal = refs.next().and_then(|n| listed(&normals, n));
                    let raw_idx: i64 = v_str
                        .parse()
                        .map_err(|_| format!("line {}: invalid face vertex index '{tok}'", line_no + 1))?;
                    let idx = if raw_idx > 0 {
                        (raw_idx - 1) as usize
                    } else if raw_idx < 0 {
                        let signed = positions.len() as i64 + raw_idx;
                        if signed < 0 {
                            return Err(format!("line {}: negative index out of range", line_no + 1));
                        }
                        signed as usize
                    } else {
                        return Err(format!("line {}: OBJ indices are 1-based", line_no + 1));
                    };
                    if idx >= positions.len() {
                        return Err(format!("line {}: vertex index {} out of bounds", line_no + 1, idx));
                    }
                    face_verts.push(idx as u32);
                    if let Some(uv) = uv {
                        if corner_uvs.is_empty() {
                            corner_uvs.reserve(est.saturating_mul(3).max(face_verts.len()));
                            corner_uvs.resize(face_verts.len() - 1, [0.0; 2]);
                        }
                        corner_uvs.push(uv);
                        face_had_uv = true;
                    } else if !corner_uvs.is_empty() {
                        corner_uvs.push([0.0; 2]);
                    }
                    if let Some(normal) = normal {
                        if corner_normals.is_empty() {
                            corner_normals.reserve(est.saturating_mul(3).max(face_verts.len()));
                            corner_normals.resize(face_verts.len() - 1, [0.0; 3]);
                        }
                        corner_normals.push(normal);
                        face_had_normal = true;
                    } else if !corner_normals.is_empty() {
                        corner_normals.push([0.0; 3]);
                    }
                }
                if face_verts.len() - start_len >= 3 {
                    face_offsets.push(face_verts.len() as u32);
                    slots.push(slot);
                    any_uv |= face_had_uv;
                    any_normal |= face_had_normal;
                } else {
                    face_verts.truncate(start_len);
                    if any_uv {
                        corner_uvs.truncate(start_len);
                    } else {
                        corner_uvs.clear();
                    }
                    if any_normal {
                        corner_normals.truncate(start_len);
                    } else {
                        corner_normals.clear();
                    }
                }
            }
            _ => {}
        }
    }

    let mut mesh = Mesh::from_polygons(name, &positions, &face_offsets, &face_verts);
    if any_uv {
        attach_polygon_corner_uvs(&mut mesh, positions.len(), &face_offsets, &face_verts, &corner_uvs);
    }
    if any_normal {
        let corner_normals = expand_polygon_corners_to_triangles(&mesh, &face_offsets, &face_verts, &corner_normals);
        own_normals::keep_imported(&mut mesh, &corner_normals);
    }
    if !materials.is_empty() && slots.contains(&NO_MATERIAL) {
        materials.push("Default".into());
    }
    let last = materials.len().saturating_sub(1) as u32;
    for s in &mut slots {
        *s = (*s).min(last);
    }
    attach_face_slots(&mut mesh, slots);
    mesh.material_names = materials;
    Ok(mesh)
}

/// What a corner of a face names: counted from 1, or back from the last one so far if it is negative.
fn listed<T: Copy>(list: &[T], number: &str) -> Option<T> {
    let number: isize = number.parse().ok()?;
    let at = if number < 0 { list.len().checked_add_signed(number) } else { number.unsigned_abs().checked_sub(1) };
    list.get(at?).copied()
}

/// Exports a `Mesh` to Wavefront `.obj` text (preserving n-gon faces when topology is present).
pub fn export_obj(mesh: &Mesh) -> String {
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    let mut out = String::with_capacity(vc * 32 + tc * 20 + 64);
    let _ = writeln!(out, "# Exported by dittomesh");
    let _ = writeln!(out, "o {}", mesh.name);
    if vc >= 8192 {
        let g = &mesh.geom;
        let v_bytes = map_parts(vc, 4096, |range| {
            let mut buf = String::with_capacity((range.end - range.start) * 32);
            for v in range {
                let _ = writeln!(buf, "v {:.6} {:.6} {:.6}", g.px[v], g.py[v], g.pz[v]);
            }
            buf.into_bytes()
        });
        // SAFETY: `v_bytes` contains strictly ASCII formatted floats and newlines.
        out.push_str(unsafe { std::str::from_utf8_unchecked(&v_bytes) });
    } else {
        for v in 0..vc {
            let _ = writeln!(
                out,
                "v {:.6} {:.6} {:.6}",
                mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]
            );
        }
    }
    if let Some(topo) = &mesh.topo {
        let faces: Vec<u32> = topo.face_alive.iter_ones().collect();
        if faces.len() >= 8192 {
            let f_bytes = map_parts(faces.len(), 4096, |range| {
                let mut buf = String::with_capacity((range.end - range.start) * 24);
                let mut ring = Vec::with_capacity(16);
                for &f in &faces[range] {
                    topo.face_vertices(f, &mut ring);
                    if ring.len() < 3 {
                        continue;
                    }
                    buf.push('f');
                    for &v in &ring {
                        let _ = write!(buf, " {}", v + 1);
                    }
                    buf.push('\n');
                }
                buf.into_bytes()
            });
            // SAFETY: `f_bytes` contains strictly ASCII digits, spaces, `'f'`, and `'\n'`.
            out.push_str(unsafe { std::str::from_utf8_unchecked(&f_bytes) });
        } else {
            let mut ring = Vec::with_capacity(16);
            for f in faces {
                topo.face_vertices(f, &mut ring);
                if ring.len() < 3 {
                    continue;
                }
                out.push('f');
                for &v in &ring {
                    let _ = write!(out, " {}", v + 1);
                }
                out.push('\n');
            }
        }
    } else if tc >= 8192 {
        let tris = &mesh.geom.tri_indices;
        let f_bytes = map_parts(tc, 4096, |range| {
            let mut buf = String::with_capacity((range.end - range.start) * 24);
            for t in range {
                let b = t * 3;
                let _ = writeln!(buf, "f {} {} {}", tris[b] + 1, tris[b + 1] + 1, tris[b + 2] + 1);
            }
            buf.into_bytes()
        });
        // SAFETY: `f_bytes` contains strictly ASCII digits, spaces, `'f'`, and `'\n'`.
        out.push_str(unsafe { std::str::from_utf8_unchecked(&f_bytes) });
    } else {
        for tri in mesh.geom.tri_indices.chunks_exact(3) {
            let _ = writeln!(out, "f {} {} {}", tri[0] + 1, tri[1] + 1, tri[2] + 1);
        }
    }
    out
}

/// Exports a `Mesh` to compact little-endian binary `.ply` bytes (positions + normals + triangles).
pub fn export_ply_binary(mesh: &Mesh) -> Vec<u8> {
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    let header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {vc}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nelement face {tc}\nproperty list uchar int vertex_indices\nend_header\n"
    );
    let hlen = header.len();
    let vbytes = vc * 24;
    let total = hlen + vbytes + tc * 13;
    let mut bytes: Vec<u8> = Vec::with_capacity(total);
    bytes.extend_from_slice(header.as_bytes());

    let out_addr = bytes.as_mut_ptr() as usize;
    let g = &mesh.geom;
    parallel_for(vc, 4096, |beg, end| unsafe {
        let base = (out_addr as *mut u8).add(hlen);
        for v in beg..end {
            let dst = base.add(v * 24);
            std::ptr::copy_nonoverlapping(g.px[v].to_le_bytes().as_ptr(), dst, 4);
            std::ptr::copy_nonoverlapping(g.py[v].to_le_bytes().as_ptr(), dst.add(4), 4);
            std::ptr::copy_nonoverlapping(g.pz[v].to_le_bytes().as_ptr(), dst.add(8), 4);
            std::ptr::copy_nonoverlapping(g.nx[v].to_le_bytes().as_ptr(), dst.add(12), 4);
            std::ptr::copy_nonoverlapping(g.ny[v].to_le_bytes().as_ptr(), dst.add(16), 4);
            std::ptr::copy_nonoverlapping(g.nz[v].to_le_bytes().as_ptr(), dst.add(20), 4);
        }
    });
    let tri_base = hlen + vbytes;
    let indices = &g.tri_indices;
    parallel_for(tc, 4096, |beg, end| unsafe {
        let base = (out_addr as *mut u8).add(tri_base);
        for t in beg..end {
            let dst = base.add(t * 13);
            let tb = t * 3;
            *dst = 3u8;
            std::ptr::copy_nonoverlapping((indices[tb] as i32).to_le_bytes().as_ptr(), dst.add(1), 4);
            std::ptr::copy_nonoverlapping((indices[tb + 1] as i32).to_le_bytes().as_ptr(), dst.add(5), 4);
            std::ptr::copy_nonoverlapping((indices[tb + 2] as i32).to_le_bytes().as_ptr(), dst.add(9), 4);
        }
    });
    // SAFETY: header plus all `vc * 24` vertex bytes and `tc * 13` triangle bytes were written.
    unsafe { bytes.set_len(total) };
    bytes
}

fn parse_f32(tok: Option<&str>, line_no: usize) -> Result<f32, String> {
    tok.ok_or_else(|| format!("line {}: missing coordinate", line_no + 1))?
        .parse::<f32>()
        .map_err(|_| format!("line {}: invalid float", line_no + 1))
}

/// STL files say neither their unit nor which way is up. Slicers and CAD programs take them as millimeters with Z up,
/// while a scene is in meters with Y up.
const STL_UNITS_PER_METER: f32 = 1000.0;
const INV_STL_UNITS_PER_METER: f32 = 1.0 / STL_UNITS_PER_METER;

#[inline]
fn stl_to_scene([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x * INV_STL_UNITS_PER_METER, z * INV_STL_UNITS_PER_METER, -y * INV_STL_UNITS_PER_METER]
}

#[inline]
fn scene_to_stl([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x * STL_UNITS_PER_METER, -z * STL_UNITS_PER_METER, y * STL_UNITS_PER_METER]
}

/// Joins the corners that triangles share. STL files store the position of each corner on its own.
struct StlWelder {
    geom: GeometryStore,
    known: DetHashMap<[i64; 3], u32>,
    inv_cell: f64,
}

impl StlWelder {
    /// `largest` is the largest coordinate of the file. Numbers that differ by rounding only are one position, at any size.
    fn new(largest: f32, triangles: usize) -> Self {
        let cell = (f64::from(largest) * 2f64.powi(-21)).max(f64::from(f32::MIN_POSITIVE));
        Self {
            geom: GeometryStore::with_capacity(triangles / 2 + 16, triangles),
            known: det_map_with_capacity(triangles),
            inv_cell: 1.0 / cell,
        }
    }

    #[inline]
    fn add(&mut self, corners: [[f32; 3]; 3], face: u32) -> bool {
        let inv = self.inv_cell;
        let ids = corners.map(|p| {
            let key = [
                (f64::from(p[0]) * inv).round() as i64,
                (f64::from(p[1]) * inv).round() as i64,
                (f64::from(p[2]) * inv).round() as i64,
            ];
            *self.known.entry(key).or_insert_with(|| self.geom.push_vertex(stl_to_scene(p)))
        });
        let whole = ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0];
        if whole {
            self.geom.push_triangle(ids[0], ids[1], ids[2], face);
        }
        whole
    }

    fn finish(mut self, name: impl Into<String>) -> Mesh {
        self.geom.recompute_normals_full();
        self.geom.recompute_aabb();
        Mesh::from_parts(name, self.geom, None)
    }
}

fn largest(coordinates: impl Iterator<Item = f32>) -> f32 {
    coordinates.map(f32::abs).filter(|c| c.is_finite()).fold(0.0, f32::max)
}

/// Exports triangles to **Binary STL** in millimeters with Z up (`80B header + u32 tri_count + 50B per triangle`).
pub fn export_stl_binary(geom: &GeometryStore) -> Vec<u8> {
    let tc = geom.tri_count();
    let total = 84 + tc * 50;
    let mut buf: Vec<u8> = Vec::with_capacity(total);
    let label = b"dittomesh binary STL";
    let mut header = [0u8; 84];
    header[..label.len()].copy_from_slice(label);
    header[80..84].copy_from_slice(&(tc as u32).to_le_bytes());
    buf.extend_from_slice(&header);

    let buf_addr = buf.as_mut_ptr() as usize;
    parallel_for(tc, 4096, |beg, end| unsafe {
        let base = (buf_addr as *mut u8).add(84);
        for t in beg..end {
            let tb = t * 3;
            let a = geom.tri_indices[tb] as usize;
            let b = geom.tri_indices[tb + 1] as usize;
            let c = geom.tri_indices[tb + 2] as usize;
            let [pa, pb, pc] = [a, b, c].map(|v| scene_to_stl([geom.px[v], geom.py[v], geom.pz[v]]));
            let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let l = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(f32::MIN_POSITIVE);
            let n = [cr[0] / l, cr[1] / l, cr[2] / l];
            let dst = base.add(t * 50);
            let mut off = 0usize;
            for v in [n, pa, pb, pc] {
                for f in v {
                    std::ptr::copy_nonoverlapping(f.to_le_bytes().as_ptr(), dst.add(off), 4);
                    off += 4;
                }
            }
            *dst.add(48) = 0;
            *dst.add(49) = 0;
        }
    });
    // SAFETY: 84-byte header plus all `tc * 50` triangle bytes were written.
    unsafe { buf.set_len(total) };
    buf
}

/// Imports a **Binary STL** buffer in millimeters with Z up into a watertight `Mesh`.
pub fn import_stl_binary(name: impl Into<String>, bytes: &[u8]) -> Option<Mesh> {
    let count = u32::from_le_bytes(bytes.get(80..84)?.try_into().ok()?) as usize;
    let (triangles, _) = bytes.get(84..84usize.checked_add(count.checked_mul(50)?)?)?.as_chunks::<50>();
    let coordinate = |t: &[u8; 50], at: usize| f32::from_le_bytes([t[at], t[at + 1], t[at + 2], t[at + 3]]);
    // A normal comes first.
    let largest = if triangles.len() >= 16_384 {
        let maxes = map_parts(triangles.len(), 4096, |range| {
            let mut m = 0.0f32;
            for t in &triangles[range] {
                for k in 0..9 {
                    let a = coordinate(t, 12 + k * 4).abs();
                    if a.is_finite() && a > m {
                        m = a;
                    }
                }
            }
            vec![m]
        });
        maxes.into_iter().fold(0.0f32, f32::max)
    } else {
        largest(triangles.iter().flat_map(|t| (0..9).map(move |k| coordinate(t, 12 + k * 4))))
    };
    let mut mesh = StlWelder::new(largest, count);
    for (face, t) in triangles.iter().enumerate() {
        mesh.add(std::array::from_fn(|c| std::array::from_fn(|k| coordinate(t, 12 + c * 12 + k * 4))), face as u32);
    }
    Some(mesh.finish(name))
}

/// Imports an **ASCII STL** text in millimeters with Z up into a watertight `Mesh`.
pub fn import_stl_ascii(name: impl Into<String>, text: &str) -> Option<Mesh> {
    let mut triangles: Vec<[[f32; 3]; 3]> = Vec::with_capacity(text.len() / 220);
    let mut corners: Vec<[f32; 3]> = Vec::with_capacity(3);
    let mut max_abs = 0.0f32;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        if tag.eq_ignore_ascii_case("vertex") {
            let mut next = || parts.next()?.parse::<f32>().ok();
            let p = [next()?, next()?, next()?];
            for c in p {
                let a = c.abs();
                if a.is_finite() && a > max_abs {
                    max_abs = a;
                }
            }
            corners.push(p);
            if let Ok(triangle) = <[_; 3]>::try_from(corners.as_slice()) {
                triangles.push(triangle);
                corners.clear();
            }
        } else if tag.eq_ignore_ascii_case("endloop") || tag.eq_ignore_ascii_case("endfacet") {
            corners.clear();
        }
    }
    let mut mesh = StlWelder::new(max_abs, triangles.len());
    let mut face = 0;
    for triangle in triangles {
        face += u32::from(mesh.add(triangle, face));
    }
    (face > 0).then(|| mesh.finish(name))
}

/// Auto-detects **Binary STL** vs **ASCII STL** and imports into a watertight `Mesh`.
pub fn import_stl_auto(name: impl Into<String>, bytes: &[u8]) -> Option<Mesh> {
    let label = name.into();
    // Exact binary STL size check first (some binary STLs start their 80-byte header with "solid").
    if bytes.len() >= 84 {
        let tc = u32::from_le_bytes(bytes[80..84].try_into().ok()?) as usize;
        if let Some(expected) = tc.checked_mul(50).and_then(|n| n.checked_add(84))
            && bytes.len() == expected
            && tc > 0
        {
            return import_stl_binary(label, bytes);
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes)
        && text.trim_start().get(..5).is_some_and(|head| head.eq_ignore_ascii_case("solid"))
        && let Some(mesh) = import_stl_ascii(label.clone(), text)
    {
        return Some(mesh);
    }
    import_stl_binary(label, bytes)
}

/// Exports a `Mesh` to a self-contained **glTF 2.0 Binary (`.glb`)** buffer (positions, normals, tangents, optional UV0, u32 indices).
pub fn export_glb(mesh: &Mesh) -> Vec<u8> {
    crate::io_scene::export_glb_scene(mesh, None, &[])
}
