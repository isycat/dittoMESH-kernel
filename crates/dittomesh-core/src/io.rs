//! Fast zero-bloat Wavefront OBJ import/export (with full n-gon preservation) and binary PLY export.

use std::fmt::Write as _;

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
