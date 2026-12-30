//! Native multi-object `.d3d` binary scene archive (`io_d3d.rs`).
//!
//! Losslessly saves and restores an entire `Scene` (every mesh's name, transform, visibility,
//! mode, positions, topology polygons, vertex/corner UV0, vertex COLOR0, face MATERIAL_SLOT,
//! material names, edge seams/sharpness/creases, skin weights) plus an optional `Skeleton`.
//! The rest of a mesh, and further skeletons, follow in chunks that older readers don't look at (`io_d3d_extras.rs`).

#[path = "io_d3d_extras.rs"]
mod extras;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::rigging::{Bone, Skeleton};
use crate::scene::{Mesh, MeshMode, Scene};
use crate::topology::NONE;

const D3D_MAGIC: &[u8; 8] = b"D3D1\0\0\0\0";
const D3D_VERSION: u32 = 1;

fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
fn write_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}
#[inline]
fn write_le_slice<T: Copy>(out: &mut Vec<u8>, slice: &[T]) {
    const { assert!(cfg!(target_endian = "little"), ".d3d archives are little endian") };
    if slice.is_empty() {
        return;
    }
    // SAFETY: little-endian platform asserted above; only called with packed primitive/array types (`u32`, `[f32; N]`).
    let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) };
    out.extend_from_slice(bytes);
}

fn read_le_vec<T: Copy>(r: &mut Reader<'_>, count: usize) -> Result<Vec<T>, String> {
    const { assert!(cfg!(target_endian = "little"), ".d3d archives are little endian") };
    let byte_len = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| "overflow in .d3d".to_string())?;
    let bytes = r.take(byte_len)?;
    let mut out: Vec<T> = Vec::with_capacity(count);
    // SAFETY: little-endian platform asserted above; `bytes.len() == count * size_of::<T>()`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), byte_len);
        out.set_len(count);
    }
    Ok(out)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.data.len() - self.pos {
            return Err(format!("unexpected EOF in .d3d at byte {}", self.pos));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    /// Reads how many items follow, which take `size` bytes each or more. A damaged count is found here, before
    /// anyone reserves memory for it.
    fn read_count(&mut self, size: usize) -> Result<usize, String> {
        let count = self.read_u32()? as usize;
        if count > (self.data.len() - self.pos) / size {
            return Err(format!("invalid count in .d3d at byte {}", self.pos - 4));
        }
        Ok(count)
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 string in .d3d".to_string())
    }
}

/// Serializes every mesh in `scene` and an optional `skeleton` into a `.d3d` binary archive.
pub fn export_d3d_scene(scene: &Scene, skeleton: Option<&Skeleton>) -> Vec<u8> {
    export_d3d(&scene.meshes.values().collect::<Vec<_>>(), skeleton.as_slice())
}

/// Serializes `meshes` and `skeletons` in this order. Readers that know a single skeleton get the first one.
pub fn export_d3d(meshes: &[&Mesh], skeletons: &[&Skeleton]) -> Vec<u8> {
    // What a clip shows is no edit, so files don't have it.
    let still: Vec<_> = meshes.iter().map(|mesh| mesh.without_clip()).collect();
    let meshes: Vec<&Mesh> = still.iter().map(|mesh| &**mesh).collect();
    // Quads and n-gons of a mesh without a topology are only known from the numbers of its triangles.
    let with_polygons: Vec<Option<Mesh>> = meshes.iter().map(|mesh| mesh.with_polygons()).collect();
    let shapes: Vec<&Mesh> = meshes.iter().zip(&with_polygons).map(|(mesh, shape)| shape.as_ref().unwrap_or(mesh)).collect();
    let mut out = Vec::with_capacity(64 * 1024);
    out.extend_from_slice(D3D_MAGIC);
    write_u32(&mut out, D3D_VERSION);
    write_u32(&mut out, meshes.len() as u32);
    write_u8(&mut out, u8::from(!skeletons.is_empty()));

    for mesh in &shapes {
        write_mesh(&mut out, mesh);
    }
    if let Some(skel) = skeletons.first() {
        write_skeleton(&mut out, skel);
    }
    write_triangle_uvs(&mut out, &shapes);
    let sources: Vec<_> = meshes.iter().zip(shapes).map(|(mesh, shape)| extras::Source { mesh, shape }).collect();
    extras::write(&mut out, &sources, skeletons);
    out
}

// A projected UV set can split the two sides of a quad diagonal. The original polygon record has
// only one UV per corner and the importer may choose another diagonal. Keep the polygon data for
// older readers, then preserve the exact triangle order and seam splits in an optional trailer.
const TRIANGLE_UV_MAGIC: &[u8; 8] = b"D3DTRIUV";

fn projected_uvs(mesh: &Mesh) -> Option<&[[f32; 2]]> {
    let uv = mesh.attrs.uv0_corner()?;
    let topo = mesh.topo.as_ref()?;
    let geom = &mesh.geom;
    (uv.len() == geom.tri_indices.len()
        && geom.tri_count() != topo.live_face_count()
        && geom.tri_to_face.len() == geom.tri_count()
        && geom.tri_to_face.iter().all(|&face| {
            (face as usize) < topo.total_face_slots() && topo.face_first_he[face as usize] != NONE
        }))
        .then_some(uv)
}

fn write_triangle_uvs(out: &mut Vec<u8>, meshes: &[&Mesh]) {
    let count = meshes.iter().filter(|mesh| projected_uvs(mesh).is_some()).count();
    if count == 0 { return; }
    out.extend_from_slice(TRIANGLE_UV_MAGIC);
    write_u32(out, count as u32);
    for (ordinal, mesh) in meshes.iter().enumerate() {
        let Some(uv) = projected_uvs(mesh) else { continue; };
        let topo = mesh.topo.as_ref().unwrap();
        let mut face_ids = vec![NONE; topo.total_face_slots()];
        for (i, face) in topo.face_alive.iter_ones().enumerate() {
            face_ids[face as usize] = i as u32;
        }
        let tc = mesh.geom.tri_count();
        write_u32(out, ordinal as u32);
        write_u32(out, tc as u32);
        out.reserve(tc * 40);
        let mut chunk = [0u8; 40 * 128];
        let mut used = 0usize;
        for (tri, indices) in mesh.geom.tri_indices.chunks_exact(3).enumerate() {
            if used == chunk.len() {
                out.extend_from_slice(&chunk);
                used = 0;
            }
            let dst = &mut chunk[used..used + 40];
            dst[0..4].copy_from_slice(&face_ids[mesh.geom.tri_to_face[tri] as usize].to_le_bytes());
            for j in 0..3 {
                let o = 4 + j * 12;
                let [u, v] = uv[3 * tri + j];
                dst[o..o + 4].copy_from_slice(&indices[j].to_le_bytes());
                dst[o + 4..o + 8].copy_from_slice(&u.to_le_bytes());
                dst[o + 8..o + 12].copy_from_slice(&v.to_le_bytes());
            }
            used += 40;
        }
        if used > 0 {
            out.extend_from_slice(&chunk[..used]);
        }
    }
}

fn read_triangle_uvs(r: &mut Reader<'_>, meshes: &mut [Mesh]) -> Result<(), String> {
    if !r.data[r.pos..].starts_with(TRIANGLE_UV_MAGIC) { return Ok(()); }
    r.take(TRIANGLE_UV_MAGIC.len())?;
    let count = r.read_u32()? as usize;
    if count > meshes.len() { return Err("invalid UV mesh count".into()); }
    let mut previous = None;
    for _ in 0..count {
        let ordinal = r.read_u32()? as usize;
        if previous.is_some_and(|p| p >= ordinal) { return Err("invalid UV mesh order".into()); }
        previous = Some(ordinal);
        let mesh = meshes.get_mut(ordinal).ok_or("missing UV mesh")?;
        let topo = mesh.topo.as_ref().ok_or("missing UV topology")?;
        let tc = r.read_u32()? as usize;
        if tc != mesh.geom.tri_count() { return Err("invalid UV triangle count".into()); }
        let mut uv = Vec::with_capacity(tc * 3);
        for t in 0..tc {
            let face = r.read_u32()?;
            let start = *topo.face_first_he.get(face as usize).ok_or("invalid UV face")?;
            if start == NONE { return Err("empty UV face".into()); }
            mesh.geom.tri_to_face[t] = face;
            for index in &mut mesh.geom.tri_indices[3 * t..3 * t + 3] {
                let v = r.read_u32()?;
                let mut he = start;
                while topo.he_origin[he as usize] != v {
                    he = topo.he_next[he as usize];
                    if he == start || he == NONE { return Err("invalid UV triangle vertex".into()); }
                }
                *index = v;
                uv.push([r.read_f32()?, r.read_f32()?]);
            }
        }
        mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uv));
        mesh.geom.adjacency = Default::default();
        mesh.geom.recompute_normals_full();
    }
    Ok(())
}

fn write_mesh(out: &mut Vec<u8>, mesh: &Mesh) {
    write_str(out, &mesh.name);
    write_le_slice(out, &mesh.transform);
    write_u8(out, u8::from(mesh.visible));
    write_u32(out, mesh.mode as u32);

    // Material names
    write_u32(out, mesh.material_names.len() as u32);
    for mn in &mesh.material_names {
        write_str(out, mn);
    }

    // Vertices
    let vc = mesh.geom.vertex_count();
    let tc_est = mesh.geom.tri_count();
    out.reserve(vc * 20 + tc_est * 24 + 512);
    write_u32(out, vc as u32);
    let mut pos_chunk = [[0.0f32; 3]; 256];
    let mut base = 0usize;
    while base < vc {
        let count = (vc - base).min(pos_chunk.len());
        for k in 0..count {
            let idx = base + k;
            pos_chunk[k] = [mesh.geom.px[idx], mesh.geom.py[idx], mesh.geom.pz[idx]];
        }
        write_le_slice(out, &pos_chunk[..count]);
        base += count;
    }

    // Polygons (prefer HalfEdgeMesh faces to preserve quads/n-gons + corner UVs; else triangles)
    let mut face_offsets: Vec<u32> = vec![0];
    let mut face_verts_owned: Vec<u32> = Vec::new();
    let mut face_mat_slots: Vec<u32> = Vec::new();
    let mut corner_uvs_owned: Vec<[f32; 2]> = Vec::new();
    let mut borrowed_face_verts: Option<&[u32]> = None;
    let mut borrowed_corner_uvs: Option<&[[f32; 2]]> = None;
    let has_corner_uv = mesh.attrs.uv0_corner().is_some();
    let fslots = crate::dynamesh::paint::face_slots(&mesh.attrs);

    if let Some(hm) = mesh.topo.as_ref() {
        let live_f = hm.live_face_count();
        face_offsets.reserve(live_f);
        face_verts_owned.reserve(hm.total_corner_slots());
        face_mat_slots.reserve(live_f);
        if has_corner_uv {
            corner_uvs_owned.reserve(hm.total_corner_slots());
        }
        let projected = projected_uvs(mesh).map(|uv| {
            let mut corners = vec![[0.0; 2]; hm.total_corner_slots()];
            for (t, indices) in mesh.geom.tri_indices.chunks_exact(3).enumerate() {
                let face = mesh.geom.tri_to_face[t] as usize;
                let start = hm.face_first_he[face];
                let mut he = start;
                while he != NONE {
                    if let Some(i) = indices.iter().position(|&v| v == hm.he_origin[he as usize]) {
                        corners[he as usize] = uv[3 * t + i];
                    }
                    he = hm.he_next[he as usize];
                    if he == start { break; }
                }
            }
            corners
        });
        let corner_uvs = projected.as_deref().or_else(|| mesh.attrs.uv0_corner());
        for f in hm.face_alive.iter_ones() {
            let start = hm.face_first_he[f as usize];
            if start == NONE {
                continue;
            }
            let mut he = start;
            let mut guard = 0usize;
            let mut count = 0usize;
            loop {
                face_verts_owned.push(hm.he_origin[he as usize]);
                if let Some(cuv) = corner_uvs {
                    corner_uvs_owned.push(cuv.get(he as usize).copied().unwrap_or([0.0, 0.0]));
                }
                count += 1;
                he = hm.he_next[he as usize];
                guard += 1;
                if he == start || he == NONE || guard > hm.total_corner_slots() {
                    break;
                }
            }
            if count >= 3 {
                face_offsets.push(face_verts_owned.len() as u32);
                let ms = fslots.get(f as usize).copied().unwrap_or(0);
                face_mat_slots.push(ms);
            } else {
                face_verts_owned.truncate(*face_offsets.last().unwrap() as usize);
                if has_corner_uv {
                    corner_uvs_owned.truncate(*face_offsets.last().unwrap() as usize);
                }
            }
        }
    } else {
        let tc = mesh.geom.tri_count();
        face_offsets.reserve(tc);
        face_mat_slots.reserve(tc);
        borrowed_face_verts = Some(&mesh.geom.tri_indices[..tc * 3]);
        for t in 0..tc {
            face_offsets.push(((t + 1) * 3) as u32);
            let f = mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32) as usize;
            face_mat_slots.push(fslots.get(f).copied().unwrap_or(0));
        }
        if has_corner_uv {
            match mesh.attrs.uv0_corner() {
                Some(cuv) if cuv.len() == tc * 3 => borrowed_corner_uvs = Some(cuv),
                _ => corner_uvs_owned = mesh.extract_triangle_uvs(),
            }
        }
    }

    let face_verts = borrowed_face_verts.unwrap_or(&face_verts_owned);
    let corner_uvs_out = borrowed_corner_uvs.unwrap_or(&corner_uvs_owned);
    let fc = face_offsets.len().saturating_sub(1);
    write_u32(out, fc as u32);
    write_le_slice(out, &face_offsets);
    write_u32(out, face_verts.len() as u32);
    write_le_slice(out, face_verts);

    // Face material slots
    let has_mats = face_mat_slots.iter().any(|&s| s != 0);
    write_u8(out, u8::from(has_mats));
    if has_mats {
        write_le_slice(out, &face_mat_slots);
    }

    // Vertex UV0
    let vuv = mesh.attrs.uv0_vertex().filter(|s| s.len() == vc);
    write_u8(out, u8::from(vuv.is_some()));
    if let Some(uvs) = vuv {
        write_le_slice(out, uvs);
    }

    // Corner UV0 (aligned with face_verts order)
    let write_cuv = has_corner_uv && corner_uvs_out.len() == face_verts.len();
    write_u8(out, u8::from(write_cuv));
    if write_cuv {
        write_le_slice(out, corner_uvs_out);
    }

    // Vertex Color0
    let vcol = mesh.attrs.color0_vertex().filter(|s| s.len() == vc);
    write_u8(out, u8::from(vcol.is_some()));
    if let Some(cols) = vcol {
        write_le_slice(out, cols);
    }

    // Skin weights (top-4 GPU attributes)
    let skin_idx = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) {
        Some(AttrColumn::U16x4(v)) if v.len() == vc => Some(v),
        _ => None,
    };
    let skin_wgt = match mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4) {
        Some(AttrColumn::Vec4(v)) if v.len() == vc => Some(v),
        _ => None,
    };
    let has_skin = skin_idx.is_some() && skin_wgt.is_some();
    write_u8(out, u8::from(has_skin));
    if let (Some(si), Some(sw)) = (skin_idx, skin_wgt) {
        out.reserve(vc * 24);
        let mut chunk = [0u8; 24 * 256];
        let mut used = 0usize;
        for i in 0..vc {
            if used == chunk.len() {
                out.extend_from_slice(&chunk);
                used = 0;
            }
            let dst = &mut chunk[used..used + 24];
            let idx = si[i];
            let wgt = sw[i];
            for k in 0..4 {
                dst[k * 2..k * 2 + 2].copy_from_slice(&idx[k].to_le_bytes());
                dst[8 + k * 4..12 + k * 4].copy_from_slice(&wgt[k].to_le_bytes());
            }
            used += 24;
        }
        if used > 0 {
            out.extend_from_slice(&chunk[..used]);
        }
    }

    // Edge tags (seams, sharp, creases) keyed by sorted vertex pair (v0, v1)
    let mut edge_tags: Vec<(u32, u32, u8, f32)> = Vec::new();
    if let Some(hm) = mesh.topo.as_ref() {
        let creases = mesh.attrs.get_f32(AttrDomain::Edge, semantic::EDGE_CREASE);
        for e in hm.edge_alive.iter_ones() {
            let ei = e as usize;
            let seam = mesh.attrs.edge_seam.get(ei);
            let sharp = mesh.attrs.edge_sharp.get(ei);
            let crease = creases.and_then(|c| c.get(ei).copied()).unwrap_or(0.0);
            if seam || sharp || crease > 0.0 {
                let a = hm.edge_v0[ei];
                let b = hm.edge_v1[ei];
                let flags = u8::from(seam) | (u8::from(sharp) << 1);
                edge_tags.push((a.min(b), a.max(b), flags, crease));
            }
        }
    }
    write_u32(out, edge_tags.len() as u32);
    for (a, b, flags, crease) in edge_tags {
        write_u32(out, a);
        write_u32(out, b);
        write_u8(out, flags);
        write_f32(out, crease);
    }
}

fn write_skeleton(out: &mut Vec<u8>, skel: &Skeleton) {
    write_str(out, &skel.name);
    write_u32(out, skel.bones.len() as u32);
    for b in &skel.bones {
        write_str(out, &b.name);
        write_i32(out, b.parent.map_or(-1, |p| p as i32));
        write_u8(out, u8::from(b.connected) | (u8::from(b.deform) << 1));
        for v in b.head { write_f32(out, v); }
        for v in b.tail { write_f32(out, v); }
        write_f32(out, b.roll);
        for v in b.pose_location { write_f32(out, v); }
        for v in b.pose_rotation { write_f32(out, v); }
        for v in b.pose_scale { write_f32(out, v); }
    }
}

/// Imports a `.d3d` binary scene archive into `scene`, returning `(loaded_mesh_ids, optional_skeleton)`.
pub fn import_d3d_scene(scene: &mut Scene, bytes: &[u8]) -> Result<(Vec<u64>, Option<Skeleton>), String> {
    import_d3d(scene, bytes).map(|(ids, skeletons)| (ids, skeletons.into_iter().next()))
}

/// Imports a `.d3d` archive into `scene`, and returns the ids of its meshes and all of its skeletons, in stored order.
pub fn import_d3d(scene: &mut Scene, bytes: &[u8]) -> Result<(Vec<u64>, Vec<Skeleton>), String> {
    let mut r = Reader::new(bytes);
    let magic = r.take(8)?;
    if magic != D3D_MAGIC {
        return Err("invalid .d3d file header".into());
    }
    let version = r.read_u32()?;
    if version != D3D_VERSION {
        return Err(format!("unsupported .d3d version {version}"));
    }
    let mesh_count = r.read_u32()? as usize;
    let has_skel = r.read_u8()? != 0;

    let mut meshes = Vec::new();
    for _ in 0..mesh_count {
        meshes.push(read_mesh(&mut r)?);
    }
    let mut skeletons = Vec::new();
    if has_skel {
        skeletons.push(read_skeleton(&mut r)?);
    }
    read_triangle_uvs(&mut r, &mut meshes)?;
    extras::read(&mut r, &mut meshes, &mut skeletons)?;
    Ok((meshes.into_iter().map(|mesh| scene.add_mesh(mesh)).collect(), skeletons))
}

fn read_mesh(r: &mut Reader<'_>) -> Result<Mesh, String> {
    let name = r.read_str()?;
    let mut transform = [0.0f32; 16];
    for m in &mut transform {
        *m = r.read_f32()?;
    }
    let visible = r.read_u8()? != 0;
    let mode_u32 = r.read_u32()?;
    let mode = match mode_u32 {
        1 => MeshMode::Edit,
        2 => MeshMode::Sculpt,
        3 => MeshMode::UvEdit,
        4 => MeshMode::Paint,
        5 => MeshMode::WeightPaint,
        _ => MeshMode::Object,
    };

    let mat_count = r.read_count(4)?;
    let mut material_names = Vec::with_capacity(mat_count);
    for _ in 0..mat_count {
        material_names.push(r.read_str()?);
    }

    let vc = r.read_count(12)?;
    let positions: Vec<[f32; 3]> = read_le_vec(r, vc)?;

    let fc = r.read_count(4)?;
    let face_offsets: Vec<u32> = read_le_vec(r, fc + 1)?;
    let fv_len = r.read_count(4)?;
    let face_verts: Vec<u32> = read_le_vec(r, fv_len)?;
    if !face_offsets.is_sorted() || face_offsets[fc] as usize > fv_len || face_verts.iter().any(|&v| v as usize >= vc) {
        return Err("invalid faces in .d3d".into());
    }

    let mut mesh = Mesh::from_polygons(&name, &positions, &face_offsets, &face_verts);
    mesh.transform = transform;
    mesh.visible = visible;
    mesh.mode = mode;
    mesh.material_names = material_names;

    // Face material slots
    let has_mats = r.read_u8()? != 0;
    if has_mats {
        let mut slots: Vec<u32> = read_le_vec(r, fc)?;
        let target_fc = mesh.topo.as_ref().map(|t| t.total_face_slots()).unwrap_or(fc);
        slots.resize(target_fc, 0);
        mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(slots));
    }

    // Vertex UV0
    if r.read_u8()? != 0 {
        let uvs: Vec<[f32; 2]> = read_le_vec(r, vc)?;
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::UV0, AttrColumn::Vec2(uvs));
    }

    // Corner UV0
    if r.read_u8()? != 0 {
        let cuvs: Vec<[f32; 2]> = read_le_vec(r, fv_len)?;
        if let Some(hm) = mesh.topo.as_ref() {
            let mut by_he = vec![[0.0f32; 2]; hm.total_corner_slots()];
            let mut cur = 0usize;
            for f in hm.face_alive.iter_ones() {
                let start = hm.face_first_he[f as usize];
                if start == NONE {
                    continue;
                }
                let mut he = start;
                let mut guard = 0usize;
                loop {
                    if cur < cuvs.len() && (he as usize) < by_he.len() {
                        by_he[he as usize] = cuvs[cur];
                    }
                    cur += 1;
                    he = hm.he_next[he as usize];
                    guard += 1;
                    if he == start || he == NONE || guard > hm.total_corner_slots() {
                        break;
                    }
                }
            }
            mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(by_he));
        }
    }

    // Vertex Color0
    if r.read_u8()? != 0 {
        let cols: Vec<[f32; 4]> = read_le_vec(r, vc)?;
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(cols));
    }

    // Skin weights
    if r.read_u8()? != 0 {
        let byte_len = vc.checked_mul(24).ok_or_else(|| "overflow in .d3d".to_string())?;
        let raw = r.take(byte_len)?;
        let mut si = Vec::with_capacity(vc);
        let mut sw = Vec::with_capacity(vc);
        for chunk in raw.chunks_exact(24) {
            si.push([
                u16::from_le_bytes(chunk[0..2].try_into().unwrap()),
                u16::from_le_bytes(chunk[2..4].try_into().unwrap()),
                u16::from_le_bytes(chunk[4..6].try_into().unwrap()),
                u16::from_le_bytes(chunk[6..8].try_into().unwrap()),
            ]);
            sw.push([
                f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                f32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                f32::from_le_bytes(chunk[16..20].try_into().unwrap()),
                f32::from_le_bytes(chunk[20..24].try_into().unwrap()),
            ]);
        }
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(si));
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(sw));
    }

    // Edge tags
    let tag_count = r.read_count(13)?;
    if tag_count > 0 {
        let raw = r.take(tag_count * 13)?;
        let mut tags = Vec::with_capacity(tag_count);
        for chunk in raw.chunks_exact(13) {
            let a = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let fl = chunk[8];
            let cr = f32::from_le_bytes(chunk[9..13].try_into().unwrap());
            tags.push((a, b, fl, cr));
        }
        mesh.ensure_topology();
        if let Some(hm) = mesh.topo.as_ref() {
            let ec = hm.total_edge_slots();
            mesh.attrs.edge_seam.resize(ec, false);
            mesh.attrs.edge_sharp.resize(ec, false);
            let mut creases: Vec<f32> = Vec::new();
            for (a, b, fl, cr) in tags {
                if let Some(e) = hm.find_edge(a, b) {
                    let ei = e as usize;
                    if (fl & 1) != 0 { mesh.attrs.edge_seam.set(ei, true); }
                    if (fl & 2) != 0 { mesh.attrs.edge_sharp.set(ei, true); }
                    if cr > 0.0 {
                        if creases.is_empty() {
                            creases.resize(ec, 0.0);
                        }
                        creases[ei] = cr;
                    }
                }
            }
            if !creases.is_empty() {
                mesh.attrs.set_column(AttrDomain::Edge, semantic::EDGE_CREASE, AttrColumn::F32(creases));
            }
        }
    }

    mesh.dirty.mark_all_dirty(mesh.geom.vertex_count() as u32);
    Ok(mesh)
}

fn read_skeleton(r: &mut Reader<'_>) -> Result<Skeleton, String> {
    let name = r.read_str()?;
    let bone_count = r.read_u32()? as usize;
    let mut skel = Skeleton::new(name);
    for _ in 0..bone_count {
        let bname = r.read_str()?;
        let parent_i32 = r.read_i32()?;
        let parent = if parent_i32 < 0 { None } else { Some(parent_i32 as u16) };
        let flags = r.read_u8()?;
        let head = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let tail = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let roll = r.read_f32()?;
        let pose_location = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let pose_rotation = [r.read_f32()?, r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let pose_scale = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let id = skel.add_bone(bname, parent, head, tail, roll);
        let b: &mut Bone = &mut skel.bones[id as usize];
        b.connected = (flags & 1) != 0;
        b.deform = (flags & 2) != 0;
        b.pose_location = pose_location;
        b.pose_rotation = pose_rotation;
        b.pose_scale = pose_scale;
    }
    Ok(skel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materials_of_faces_survive_in_either_number_type() {
        for column in [AttrColumn::I32((0..6).collect()), AttrColumn::U32((0..6).collect())] {
            let mut mesh = crate::primitives::make_cube(2.0);
            mesh.ensure_topology();
            mesh.attrs.columns.insert((AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()), column);
            let mut scene = Scene::new();
            scene.add_mesh(mesh);
            let bytes = export_d3d_scene(&scene, None);
            let mut loaded = Scene::new();
            let (ids, _) = import_d3d_scene(&mut loaded, &bytes).unwrap();
            let slots = crate::dynamesh::paint::face_slots(&loaded.get(ids[0]).unwrap().attrs);
            assert_eq!(slots, [0, 1, 2, 3, 4, 5]);
        }
    }

    #[test]
    fn a_damaged_number_is_an_error_and_never_a_huge_allocation() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.material_names = vec!["Body".into()];
        mesh.ensure_topology();
        mesh.attrs.edge_seam.set(0, true);
        mesh.uv_smart_project(0.95, 0.02);
        let mut scene = Scene::new();
        scene.add_mesh(mesh);
        let bytes = export_d3d_scene(&scene, None);
        let mut loaded = Scene::new();
        for at in 12..bytes.len() - 4 {
            for value in [u32::MAX, 0x7FFF_FFFF, 0x0400_0000] {
                let mut damaged = bytes.clone();
                damaged[at..at + 4].copy_from_slice(&value.to_le_bytes());
                // Most places hold values that any number fits. The others must be refused.
                let _ = import_d3d_scene(&mut loaded, &damaged);
                loaded.meshes.clear();
            }
        }
        // Right after the name, the transform, the visibility and the mode comes the number of materials.
        let materials = 17 + 4 + scene.meshes.values().next().unwrap().name.len() + 64 + 1 + 4;
        let vertices = materials + 4 + 4 + "Body".len();
        for count in [materials, vertices, vertices + 4 + 8 * 12] {
            let mut damaged = bytes.clone();
            damaged[count..count + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(import_d3d_scene(&mut loaded, &damaged).unwrap_err().contains("count"));
        }
    }

    #[test]
    fn projected_quad_uvs_survive_scene_roundtrip() {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.subdivide_catmull_clark(4);
        mesh.ensure_topology();
        mesh.uv_smart_project(0.95, 0.02);
        let mut scene = Scene::new();
        let id = scene.add_mesh(mesh);
        let bytes = export_d3d_scene(&scene, None);
        let mut loaded = Scene::new();
        let (ids, _) = import_d3d_scene(&mut loaded, &bytes).unwrap();
        let a = scene.get(id).unwrap();
        let b = loaded.get(ids[0]).unwrap();
        assert_eq!(a.geom.tri_indices, b.geom.tri_indices);
        assert_eq!(a.extract_triangle_uvs(), b.extract_triangle_uvs());
        assert_eq!(bytes, export_d3d_scene(&loaded, None));
        assert!(import_d3d_scene(&mut loaded, &bytes[..bytes.len()-1]).is_err());
        assert_eq!(loaded.meshes.len(), 1);
    }
}
