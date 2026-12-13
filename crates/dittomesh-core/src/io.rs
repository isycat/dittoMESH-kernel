//! Fast zero-bloat Wavefront OBJ import/export (with full n-gon preservation) and binary PLY export.

use std::fmt::Write as _;

use crate::geometry::GeometryStore;
use crate::scene::Mesh;

/// Parses Wavefront `.obj` text into a `Mesh`, preserving arbitrary n-gons.
pub fn import_obj(name: &str, obj_text: &str) -> Result<Mesh, String> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut face_offsets: Vec<u32> = vec![0];
    let mut face_verts: Vec<u32> = Vec::new();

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
            "f" => {
                let start_len = face_verts.len();
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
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
                }
                if face_verts.len() - start_len >= 3 {
                    face_offsets.push(face_verts.len() as u32);
                } else {
                    face_verts.truncate(start_len);
                }
            }
            _ => {}
        }
    }

    Ok(Mesh::from_polygons(name, &positions, &face_offsets, &face_verts))
}

/// Exports a `Mesh` to Wavefront `.obj` text (preserving n-gon faces when topology is present).
pub fn export_obj(mesh: &Mesh) -> String {
    let mut out = String::with_capacity(mesh.geom.vertex_count() * 32);
    let _ = writeln!(out, "# Exported by dittomesh");
    let _ = writeln!(out, "o {}", mesh.name);
    for v in 0..mesh.geom.vertex_count() {
        let _ = writeln!(
            out,
            "v {:.6} {:.6} {:.6}",
            mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]
        );
    }
    if let Some(topo) = &mesh.topo {
        let mut ring = Vec::with_capacity(16);
        for f in topo.face_alive.iter_ones() {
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
    let mut bytes = Vec::with_capacity(header.len() + vc * 24 + tc * 13);
    bytes.extend_from_slice(header.as_bytes());
    for v in 0..vc {
        bytes.extend_from_slice(&mesh.geom.px[v].to_le_bytes());
        bytes.extend_from_slice(&mesh.geom.py[v].to_le_bytes());
        bytes.extend_from_slice(&mesh.geom.pz[v].to_le_bytes());
        bytes.extend_from_slice(&mesh.geom.nx[v].to_le_bytes());
        bytes.extend_from_slice(&mesh.geom.ny[v].to_le_bytes());
        bytes.extend_from_slice(&mesh.geom.nz[v].to_le_bytes());
    }
    for tri in mesh.geom.tri_indices.chunks_exact(3) {
        bytes.push(3u8);
        bytes.extend_from_slice(&(tri[0] as i32).to_le_bytes());
        bytes.extend_from_slice(&(tri[1] as i32).to_le_bytes());
        bytes.extend_from_slice(&(tri[2] as i32).to_le_bytes());
    }
    bytes
}

fn parse_f32(tok: Option<&str>, line_no: usize) -> Result<f32, String> {
    tok.ok_or_else(|| format!("line {}: missing coordinate", line_no + 1))?
        .parse::<f32>()
        .map_err(|_| format!("line {}: invalid float", line_no + 1))
}

/// Exports triangles to **Binary STL** (`80B header + u32 tri_count + 50B per triangle`).
pub fn export_stl_binary(geom: &GeometryStore) -> Vec<u8> {
    let tc = geom.tri_count();
    let mut buf = Vec::with_capacity(84 + tc * 50);
    let mut header = [0u8; 80];
    let label = b"dittomesh binary STL";
    header[..label.len()].copy_from_slice(label);
    buf.extend_from_slice(&header);
    buf.extend_from_slice(&(tc as u32).to_le_bytes());

    for t in 0..tc {
        let tb = t * 3;
        let a = geom.tri_indices[tb] as usize;
        let b = geom.tri_indices[tb + 1] as usize;
        let c = geom.tri_indices[tb + 2] as usize;
        let pa = [geom.px[a], geom.py[a], geom.pz[a]];
        let pb = [geom.px[b], geom.py[b], geom.pz[b]];
        let pc = [geom.px[c], geom.py[c], geom.pz[c]];
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let l = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-12);
        let n = [cr[0] / l, cr[1] / l, cr[2] / l];
        for v in [n, pa, pb, pc] {
            for f in v {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    buf
}

/// Imports a **Binary STL** buffer with fast spatial-hash vertex welding into a watertight `Mesh`!
pub fn import_stl_binary(name: impl Into<String>, bytes: &[u8]) -> Option<Mesh> {
    use std::collections::HashMap;
    if bytes.len() < 84 {
        return None;
    }
    let tc = u32::from_le_bytes(bytes[80..84].try_into().ok()?) as usize;
    if bytes.len() < 84 + tc * 50 {
        return None;
    }
    let mut g = GeometryStore::with_capacity(tc / 2 + 16, tc);
    let mut weld: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(tc);
    let inv = 1e4f32;
    let read_f32 = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());

    for t in 0..tc {
        let base = 84 + t * 50 + 12;
        let mut ids = [0u32; 3];
        for (k, id) in ids.iter_mut().enumerate() {
            let o = base + k * 12;
            let p = [read_f32(o), read_f32(o + 4), read_f32(o + 8)];
            let key = ((p[0] * inv).round() as i32, (p[1] * inv).round() as i32, (p[2] * inv).round() as i32);
            *id = *weld.entry(key).or_insert_with(|| g.push_vertex(p));
        }
        if ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0] {
            g.push_triangle(ids[0], ids[1], ids[2], t as u32);
        }
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    Some(Mesh::from_parts(name, g, None))
}

/// Imports an **ASCII STL** text buffer with spatial-hash vertex welding into a watertight `Mesh`.
pub fn import_stl_ascii(name: impl Into<String>, text: &str) -> Option<Mesh> {
    use std::collections::HashMap;
    let mut g = GeometryStore::with_capacity(256, 256);
    let mut weld: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let inv = 1e4f32;
    let mut loop_ids = [0u32; 3];
    let mut loop_count = 0usize;
    let mut tri_id = 0u32;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        if tag.eq_ignore_ascii_case("vertex") {
            let x: f32 = parts.next()?.parse().ok()?;
            let y: f32 = parts.next()?.parse().ok()?;
            let z: f32 = parts.next()?.parse().ok()?;
            let key = ((x * inv).round() as i32, (y * inv).round() as i32, (z * inv).round() as i32);
            let id = *weld.entry(key).or_insert_with(|| g.push_vertex([x, y, z]));
            if loop_count < 3 {
                loop_ids[loop_count] = id;
                loop_count += 1;
            }
            if loop_count == 3 {
                if loop_ids[0] != loop_ids[1] && loop_ids[1] != loop_ids[2] && loop_ids[2] != loop_ids[0] {
                    g.push_triangle(loop_ids[0], loop_ids[1], loop_ids[2], tri_id);
                    tri_id += 1;
                }
                loop_count = 0;
            }
        } else if tag.eq_ignore_ascii_case("endloop") || tag.eq_ignore_ascii_case("endfacet") {
            loop_count = 0;
        }
    }
    if g.tri_count() == 0 {
        return None;
    }
    g.recompute_normals_full();
    g.recompute_aabb();
    Some(Mesh::from_parts(name, g, None))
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
        && text.trim_start().to_ascii_lowercase().starts_with("solid")
        && let Some(mesh) = import_stl_ascii(label.clone(), text)
    {
        return Some(mesh);
    }
    import_stl_binary(label, bytes)
}

/// Exports a `Mesh` to a self-contained **glTF 2.0 Binary (`.glb`)** buffer (positions, normals, optional UV0, u32 indices).
pub fn export_glb(mesh: &Mesh) -> Vec<u8> {
    use crate::attr::{AttrColumn, AttrDomain, semantic};
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    let uvs = match mesh.attrs.get(AttrDomain::Vertex, semantic::UV0) {
        Some(AttrColumn::Vec2(v)) if v.len() == vc => Some(v.as_slice()),
        _ => None,
    };

    let pos_bytes = vc * 12;
    let nrm_bytes = vc * 12;
    let uv_bytes = if uvs.is_some() { vc * 8 } else { 0 };
    let idx_bytes = tc * 12;
    let raw_bin_len = pos_bytes + nrm_bytes + uv_bytes + idx_bytes;
    let bin_len = (raw_bin_len + 3) & !3;

    let mut bin = Vec::with_capacity(bin_len);
    for v in 0..vc {
        bin.extend_from_slice(&g.px[v].to_le_bytes());
        bin.extend_from_slice(&g.py[v].to_le_bytes());
        bin.extend_from_slice(&g.pz[v].to_le_bytes());
    }
    for v in 0..vc {
        bin.extend_from_slice(&g.nx[v].to_le_bytes());
        bin.extend_from_slice(&g.ny[v].to_le_bytes());
        bin.extend_from_slice(&g.nz[v].to_le_bytes());
    }
    if let Some(uv) = uvs {
        for &[u, v] in uv {
            bin.extend_from_slice(&u.to_le_bytes());
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    for &i in &g.tri_indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    while bin.len() < bin_len {
        bin.push(0);
    }

    let bb = g.aabb;
    let json_str = if uvs.is_some() {
        format!(
            concat!(
                r#"{{"asset":{{"version":"2.0","generator":"dittomesh"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}],"#,
                r#""buffers":[{{"byteLength":{}}}],"#,
                r#""bufferViews":["#,
                r#"{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}],"#,
                r#""accessors":["#,
                r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},"#,
                r#"{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},"#,
                r#"{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC2"}},"#,
                r#"{{"bufferView":3,"componentType":5125,"count":{},"type":"SCALAR"}}]}}"#
            ),
            bin_len,
            pos_bytes,
            pos_bytes, nrm_bytes,
            pos_bytes + nrm_bytes, uv_bytes,
            pos_bytes + nrm_bytes + uv_bytes, idx_bytes,
            vc, bb.min[0], bb.min[1], bb.min[2], bb.max[0], bb.max[1], bb.max[2],
            vc, vc, tc * 3
        )
    } else {
        format!(
            concat!(
                r#"{{"asset":{{"version":"2.0","generator":"dittomesh"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2}}]}}],"#,
                r#""buffers":[{{"byteLength":{}}}],"#,
                r#""bufferViews":["#,
                r#"{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}],"#,
                r#""accessors":["#,
                r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},"#,
                r#"{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},"#,
                r#"{{"bufferView":2,"componentType":5125,"count":{},"type":"SCALAR"}}]}}"#
            ),
            bin_len,
            pos_bytes,
            pos_bytes, nrm_bytes,
            pos_bytes + nrm_bytes, idx_bytes,
            vc, bb.min[0], bb.min[1], bb.min[2], bb.max[0], bb.max[1], bb.max[2],
            vc, tc * 3
        )
    };

    let mut json_bytes = json_str.into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}
