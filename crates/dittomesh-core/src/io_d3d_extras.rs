//! What a `.d3d` archive keeps after the records that every reader knows: the other skeletons, all clips, and for each mesh its
//! other attributes, hidden parts, material slots with hidden backs, sculpt layers, shape keys, subdivision levels and the pose that its skin rests in.
//!
//! These are chunks with a tag and a length, so readers skip those they don't know, and older ones stop before them.

use std::sync::Arc;

use super::{Reader, read_skeleton, write_f32, write_i32, write_skeleton, write_str, write_u8, write_u32};
use crate::attr::{AttrColumn, AttrDomain, AttrType, AttributeStore, semantic};
use crate::bitset::BitSet;
use crate::geometry::GeometryStore;
use crate::own_normals;
use crate::multires::{MultiresLevel, MultiresStack};
use crate::rigging::{BoneKeyframe, KeyframeInterp, RigAction, Skeleton};
use crate::scene::Mesh;
use crate::sculpt_layers::{SculptLayer, SculptLayerStack};
use crate::shapekeys::{ShapeKey, ShapeKeyStack};
use crate::skin::SkinData;
use crate::skin_rest::{Palette, PosedShape};
use crate::topology::{HalfEdgeMesh, NONE};
use crate::zig_ffi::{BoneMat3x4, DualQuat};

const PREFIX: &[u8; 4] = b"D3DX";
const MESH: &[u8; 4] = b"MESH";
const SKELETON: &[u8; 4] = b"SKEL";
const CLIP: &[u8; 4] = b"CLIP";

// The parts of a mesh chunk. Do not reuse the numbers.
const COLUMNS: u8 = 1;
const EDGE_COLUMNS: u8 = 2;
const FLAGS: u8 = 3;
const SCULPT_LAYERS: u8 = 4;
const SHAPE_KEYS: u8 = 5;
const LEVELS: u8 = 6;
const SKIN: u8 = 7;
const TRIANGLES: u8 = 8;
const LEVEL_ATTRIBUTES: u8 = 9;
const PLACEMENT: u8 = 10;
const OWN_NORMALS: u8 = 11;
const HIDDEN_BACKS: u8 = 12;

/// A mesh to write: `shape` has its polygons, and `mesh` everything that belongs to vertices.
pub(super) struct Source<'a> {
    pub mesh: &'a Mesh,
    pub shape: &'a Mesh,
}

/// Writes what the records before the chunks don't have. Of the skeletons, that is all but the first, and every clip.
pub(super) fn write(out: &mut Vec<u8>, meshes: &[Source<'_>], skeletons: &[&Skeleton]) {
    for skeleton in skeletons.iter().skip(1) {
        chunk(out, SKELETON, |out| write_skeleton(out, skeleton));
    }
    for (ordinal, skeleton) in skeletons.iter().enumerate() {
        for clip in &skeleton.actions {
            chunk(out, CLIP, |out| {
                write_u32(out, ordinal as u32);
                write_clip(out, clip);
            });
        }
    }
    for (ordinal, source) in meshes.iter().enumerate() {
        let start = out.len();
        let mut empty = true;
        chunk(out, MESH, |out| {
            write_u32(out, ordinal as u32);
            let records = out.len();
            write_mesh(out, source);
            empty = out.len() == records;
        });
        if empty {
            out.truncate(start);
        }
    }
}

pub(super) fn read(r: &mut Reader<'_>, meshes: &mut [Mesh], skeletons: &mut Vec<Skeleton>) -> Result<(), String> {
    while r.data[r.pos..].starts_with(PREFIX) {
        r.take(PREFIX.len())?;
        let tag = r.take(4)?;
        let len = read_len(r)?;
        let mut body = Reader::new(r.take(len)?);
        if tag == SKELETON {
            skeletons.push(read_skeleton(&mut body)?);
        } else if tag == CLIP {
            let ordinal = body.read_u32()? as usize;
            let skeleton = skeletons.get_mut(ordinal).ok_or("missing skeleton of a clip")?;
            let clip = read_clip(&mut body, skeleton.bones.len())?;
            skeleton.actions.push(Arc::new(clip));
        } else if tag == MESH {
            let ordinal = body.read_u32()? as usize;
            read_mesh(&mut body, meshes.get_mut(ordinal).ok_or("missing mesh of a chunk")?)?;
        }
    }
    Ok(())
}

fn write_clip(out: &mut Vec<u8>, clip: &RigAction) {
    write_str(out, &clip.name);
    write_u32(out, clip.keyframes.len() as u32);
    for key in &clip.keyframes {
        write_u32(out, u32::from(key.bone_id));
        write_u8(out, key.interp as u8);
        write_f32(out, key.time);
        key.location.iter().chain(&key.rotation).chain(&key.scale).for_each(|&v| write_f32(out, v));
    }
}

fn read_clip(r: &mut Reader<'_>, bones: usize) -> Result<RigAction, String> {
    let name = r.read_str()?;
    // The bytes of one key.
    let count = r.read_count(49)?;
    let raw = r.take(count * 49)?;
    let mut keyframes = Vec::with_capacity(count);
    for rec in raw.chunks_exact(49) {
        let bone_id = u16::try_from(u32::from_le_bytes(rec[0..4].try_into().unwrap()))
            .ok()
            .filter(|&b| usize::from(b) < bones)
            .ok_or("invalid bone of a clip in .d3d")?;
        let interp = match rec[4] {
            0 => KeyframeInterp::Step,
            2 => KeyframeInterp::SmoothStep,
            _ => KeyframeInterp::Linear,
        };
        let mut v = [0.0f32; 11];
        for (dst, b) in v.iter_mut().zip(rec[5..49].chunks_exact(4)) {
            *dst = f32::from_le_bytes(b.try_into().unwrap());
        }
        let [time, x, y, z, rx, ry, rz, rw, sx, sy, sz] = v;
        keyframes.push(BoneKeyframe { time, bone_id, location: [x, y, z], rotation: [rx, ry, rz, rw], scale: [sx, sy, sz], interp });
    }
    Ok(crate::clips::in_order(name, keyframes))
}

fn sized(out: &mut Vec<u8>, write: impl FnOnce(&mut Vec<u8>)) {
    let at = out.len();
    out.extend_from_slice(&[0; 8]);
    write(out);
    let len = (out.len() - at - 8) as u64;
    out[at..at + 8].copy_from_slice(&len.to_le_bytes());
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], write: impl FnOnce(&mut Vec<u8>)) {
    out.extend_from_slice(PREFIX);
    out.extend_from_slice(tag);
    sized(out, write);
}

fn record(out: &mut Vec<u8>, kind: u8, write: impl FnOnce(&mut Vec<u8>)) {
    write_u8(out, kind);
    sized(out, write);
}

fn read_len(r: &mut Reader<'_>) -> Result<usize, String> {
    let len = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
    usize::try_from(len).map_err(|_| "chunk too long in .d3d".to_string())
}

/// The faces that a file stores, in its order.
fn stored_faces(topo: &HalfEdgeMesh) -> impl Iterator<Item = u32> + '_ {
    topo.face_alive.iter_ones().filter(|&face| {
        let start = topo.face_first_he[face as usize];
        start != NONE && topo.face_vert_count[face as usize] >= 3
    })
}

/// Where the attributes of a mesh lie, in the order in which a file stores the faces and their corners.
struct Places {
    faces: Vec<u32>,
    corners: Vec<u32>,
}

impl Places {
    fn of(mesh: &Mesh) -> Self {
        let Some(topo) = &mesh.topo else {
            let triangles = mesh.geom.tri_count();
            let face = |t: usize| mesh.geom.tri_to_face.get(t).copied().unwrap_or(t as u32);
            return Self { faces: (0..triangles).map(face).collect(), corners: (0..triangles as u32 * 3).collect() };
        };
        let faces: Vec<u32> = stored_faces(topo).collect();
        let mut corners = Vec::with_capacity(topo.total_corner_slots());
        for &face in &faces {
            let start = topo.face_first_he[face as usize];
            let mut he = start;
            loop {
                corners.push(he);
                he = topo.he_next[he as usize];
                if he == start || he == NONE {
                    break;
                }
            }
        }
        Self { faces, corners }
    }
}

/// How the faces are cut into triangles, as places in the loops of their corners. The cut depends on the shape that the
/// mesh had when it was made, so it can't be found again. `None` if the triangles don't lie in the order of `faces`.
fn cuts(topo: &HalfEdgeMesh, faces: impl Iterator<Item = u32>, triangles: &[u32], tri_to_face: &[u32]) -> Option<Vec<u8>> {
    let mut cuts = Vec::with_capacity(triangles.len());
    let mut left = triangles.chunks_exact(3).zip(tri_to_face);
    let mut ring = Vec::new();
    for face in faces {
        topo.face_vertices(face, &mut ring);
        for _ in 2..ring.len() {
            let (triangle, &of) = left.next()?;
            if of != face {
                return None;
            }
            for v in triangle {
                cuts.push(u8::try_from(ring.iter().position(|at| at == v)?).ok()?);
            }
        }
    }
    left.next().is_none().then_some(cuts)
}

/// The triangles that [`cuts`] describes.
fn cut(topo: &HalfEdgeMesh, faces: impl Iterator<Item = u32>, cuts: &[u8]) -> Option<Vec<u32>> {
    let mut triangles = Vec::with_capacity(cuts.len());
    let mut ring = Vec::new();
    for face in faces {
        topo.face_vertices(face, &mut ring);
        let from = triangles.len();
        for &place in cuts.get(from..from + 3 * ring.len().saturating_sub(2))? {
            triangles.push(*ring.get(place as usize)?);
        }
    }
    (triangles.len() == cuts.len()).then_some(triangles)
}

fn write_cuts(out: &mut Vec<u8>, cuts: &[u8]) {
    write_u32(out, cuts.len() as u32);
    out.extend_from_slice(cuts);
}

fn read_cuts<'a>(r: &mut Reader<'a>) -> Result<&'a [u8], String> {
    let len = r.read_u32()? as usize;
    r.take(len)
}

/// Whether the records before the chunks, or the renderer, bring this column back.
fn stored_elsewhere(domain: AttrDomain, name: &str) -> bool {
    match domain {
        AttrDomain::Vertex => {
            [semantic::UV0, semantic::COLOR0, semantic::SKIN_INDICES4, semantic::SKIN_WEIGHTS4, semantic::TANGENT0].contains(&name)
        }
        AttrDomain::Face => name == semantic::MATERIAL_SLOT,
        AttrDomain::Corner => [semantic::UV0, semantic::TANGENT0, semantic::OWN_NORMAL].contains(&name),
        AttrDomain::Edge => name == semantic::EDGE_CREASE,
        AttrDomain::Mesh => false,
    }
}

fn raw(column: &AttrColumn) -> &[u8] {
    let (bytes, len) = column.as_raw_bytes();
    // SAFETY: the column owns these bytes, and any number may be read as bytes.
    unsafe { std::slice::from_raw_parts(bytes, len) }
}

fn is_zero(column: &AttrColumn) -> bool {
    raw(column).iter().all(|&byte| byte == 0)
}

fn write_column(out: &mut Vec<u8>, domain: AttrDomain, name: &str, column: &AttrColumn) {
    write_u8(out, domain as u8);
    write_str(out, name);
    write_u8(out, column.attr_type() as u8);
    write_u32(out, column.len() as u32);
    out.extend_from_slice(raw(column));
}

fn read_column(r: &mut Reader<'_>) -> Result<(AttrDomain, String, AttrColumn), String> {
    use AttrDomain as Domain;
    let domain = *[Domain::Vertex, Domain::Edge, Domain::Face, Domain::Corner, Domain::Mesh]
        .get(r.read_u8()? as usize)
        .ok_or("unknown attribute domain in .d3d")?;
    let name = r.read_str()?;
    use AttrType as Type;
    let kind = *[Type::F32, Type::Vec2, Type::Vec3, Type::Vec4, Type::U32, Type::I32, Type::U8, Type::U16x4, Type::U64]
        .get(r.read_u8()? as usize)
        .ok_or("unknown attribute type in .d3d")?;
    let len = r.read_u32()? as usize;
    let bytes = r.take(len.checked_mul(kind.byte_stride()).ok_or("attribute too long in .d3d")?)?;
    let mut column = AttrColumn::new(kind, len);
    let (into, size) = column.as_raw_bytes_mut();
    // SAFETY: a new column of `len` values owns `size` bytes, which is the length of `bytes`, and takes any bits.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), into, size) };
    Ok((domain, name, column))
}

/// The set bits, by their place in `order`.
fn write_bits(out: &mut Vec<u8>, bits: &BitSet, order: impl Iterator<Item = u32>) {
    if bits.count_ones() == 0 {
        write_u32(out, 0);
        return;
    }
    let set: Vec<u32> = (0u32..).zip(order).filter(|&(_, at)| bits.get(at as usize)).map(|(i, _)| i).collect();
    write_indices(out, &set);
}

fn read_bits(r: &mut Reader<'_>, bits: &mut BitSet, len: usize, place: impl Fn(usize) -> Option<u32>) -> Result<(), String> {
    bits.resize(len, false);
    let count = r.read_count(4)?;
    let raw = r.take(count * 4)?;
    for chunk in raw.chunks_exact(4) {
        let idx = u32::from_le_bytes(chunk.try_into().unwrap()) as usize;
        let at = place(idx).filter(|&at| (at as usize) < len).ok_or("invalid flag in .d3d")?;
        bits.set(at as usize, true);
    }
    Ok(())
}

/// Numbers of which often all are zero.
fn write_floats(out: &mut Vec<u8>, values: &[f32]) {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    write_u32(out, values.len() as u32);
    let zero = values.iter().all(|v| v.to_bits() == 0);
    write_u8(out, u8::from(!zero));
    if !zero {
        // SAFETY: `f32` values are little-endian with no padding.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
        out.extend_from_slice(bytes);
    }
}

fn read_floats(r: &mut Reader<'_>, len: usize) -> Result<Vec<f32>, String> {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    if r.read_u32()? as usize != len {
        return Err("invalid number of values in .d3d".into());
    }
    if r.read_u8()? == 0 {
        return Ok(vec![0.0; len]);
    }
    let byte_len = len.checked_mul(4).ok_or("too many values in .d3d")?;
    let bytes = r.take(byte_len)?;
    let mut out: Vec<f32> = Vec::with_capacity(len);
    // SAFETY: `out` has capacity `len`, `bytes.len() == len * 4`, little-endian target.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), byte_len);
        out.set_len(len);
    }
    Ok(out)
}

/// Three lists of `len` numbers.
fn read_xyz(r: &mut Reader<'_>, len: usize) -> Result<[Vec<f32>; 3], String> {
    Ok([read_floats(r, len)?, read_floats(r, len)?, read_floats(r, len)?])
}

fn write_all(out: &mut Vec<u8>, lists: &[&Vec<f32>]) {
    lists.iter().for_each(|values| write_floats(out, values));
}

fn write_mesh(out: &mut Vec<u8>, source: &Source<'_>) {
    let Source { mesh, shape } = source;
    let places = Places::of(shape);
    if let Some(topo) = &shape.topo
        && let Some(cuts) = cuts(topo, places.faces.iter().copied(), &shape.geom.tri_indices, &shape.geom.tri_to_face)
        && cuts.chunks_exact(3).any(|cut| cut != [0, 1, 2])
    {
        record(out, TRIANGLES, |out| write_cuts(out, &cuts));
    }
    write_own_normals(out, shape);
    write_columns(out, shape, &places);
    write_edge_columns(out, shape);
    let flags = &shape.attrs;
    if flags.mask_disabled || [&flags.vert_hide, &flags.face_hide, &flags.uv_pinned].iter().any(|bits| bits.count_ones() > 0) {
        record(out, FLAGS, |out| {
            write_u8(out, u8::from(flags.mask_disabled));
            write_bits(out, &flags.vert_hide, 0..shape.geom.vertex_count() as u32);
            write_bits(out, &flags.face_hide, places.faces.iter().copied());
            write_bits(out, &flags.uv_pinned, places.corners.iter().copied());
        });
    }
    write_sculpt_layers(out, &mesh.sculpt_layers);
    write_shape_keys(out, &mesh.shape_keys, &mesh.geom);
    write_levels(out, &mesh.multires, &mesh.geom);
    write_level_attributes(out, &mesh.multires, &mesh.geom);
    write_skin(out, &mesh.skin, &mesh.geom);
    if let Some(placement) = &mesh.placement {
        record(out, PLACEMENT, |out| placement.iter().for_each(|&v| write_f32(out, v)));
    }
    if !mesh.hidden_backs.is_empty() {
        record(out, HIDDEN_BACKS, |out| write_indices(out, mesh.hidden_backs.slots()));
    }
}

fn read_mesh(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    while r.pos < r.data.len() {
        let kind = r.read_u8()?;
        let len = read_len(r)?;
        let body = &mut Reader::new(r.take(len)?);
        match kind {
            COLUMNS => read_columns(body, mesh)?,
            EDGE_COLUMNS => read_edge_columns(body, mesh)?,
            FLAGS => read_flags(body, mesh)?,
            SCULPT_LAYERS => mesh.sculpt_layers = read_sculpt_layers(body)?,
            SHAPE_KEYS => mesh.shape_keys = read_shape_keys(body, &mesh.geom)?,
            LEVELS => {
                let levels = read_levels(body)?;
                let active = levels.levels.get(levels.active_level as usize).ok_or("invalid subdivision level in .d3d")?;
                if active.base_px.len() == mesh.geom.vertex_count() {
                    mesh.multires = levels;
                }
            }
            TRIANGLES => read_triangles(body, mesh)?,
            OWN_NORMALS => read_own_normals(body, mesh)?,
            LEVEL_ATTRIBUTES => read_level_attributes(body, &mut mesh.multires)?,
            PLACEMENT => {
                let mut placement = [0.0; 16];
                for value in &mut placement {
                    *value = body.read_f32()?;
                }
                mesh.placement = Some(placement);
            }
            HIDDEN_BACKS => mesh.hidden_backs = read_indices(body, usize::MAX)?.into_iter().collect(),
            SKIN => mesh.skin = read_skin(body, &mesh.geom)?,
            _ => {}
        }
    }
    Ok(())
}

fn read_triangles(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    let triangles = mesh.topo.as_ref().and_then(|topo| cut(topo, stored_faces(topo), read_cuts(r).ok()?));
    let triangles = triangles.filter(|triangles| triangles.len() == mesh.geom.tri_indices.len()).ok_or("invalid triangles in .d3d")?;
    if triangles != mesh.geom.tri_indices {
        mesh.geom.tri_indices = triangles;
        mesh.geom.adjacency = Default::default();
        mesh.geom.recompute_normals_full();
    }
    Ok(())
}

/// The normals that the model came with, by the corners of its triangles: a mesh that is read numbers these anew.
fn write_own_normals(out: &mut Vec<u8>, mesh: &Mesh) {
    let Some(codes) = own_normals::codes(&mesh.geom, &mesh.attrs) else { return };
    record(out, OWN_NORMALS, |out| {
        write_indices(out, &mesh.geom.tri_indices);
        write_indices(out, codes);
    });
}

fn read_own_normals(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    let triangles = read_indices(r, mesh.geom.vertex_count())?;
    let codes = read_indices(r, usize::MAX)?;
    if triangles.len() != codes.len() || !codes.len().is_multiple_of(3) {
        return Err("invalid normals in .d3d".into());
    }
    let from = own_normals::same_triangles(&triangles, |v| v, &mesh.geom.tri_indices, |v| v);
    let codes = from.iter().map(|&corner| codes.get(corner as usize).copied().unwrap_or(0)).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::OWN_NORMAL, AttrColumn::U32(codes));
    Ok(())
}

fn write_columns(out: &mut Vec<u8>, mesh: &Mesh, places: &Places) {
    let vertices = mesh.geom.vertex_count();
    let mut faces_identity: Option<bool> = None;
    let mut corners_identity: Option<bool> = None;
    for ((domain, name), column) in &mesh.attrs.columns {
        let empty_mask = name == semantic::SCULPT_MASK && is_zero(column);
        if *domain == AttrDomain::Edge || column.is_empty() || empty_mask || stored_elsewhere(*domain, name) {
            continue;
        }
        let borrowed = match domain {
            AttrDomain::Vertex => column.len() == vertices,
            AttrDomain::Face => {
                column.len() == places.faces.len()
                    && *faces_identity.get_or_insert_with(|| places.faces.iter().enumerate().all(|(i, &f)| i as u32 == f))
            }
            AttrDomain::Corner => {
                column.len() == places.corners.len()
                    && *corners_identity.get_or_insert_with(|| places.corners.iter().enumerate().all(|(i, &c)| i as u32 == c))
            }
            AttrDomain::Mesh => true,
            AttrDomain::Edge => false,
        };
        if borrowed {
            record(out, COLUMNS, |out| write_column(out, *domain, name, column));
            continue;
        }
        let mut column = column.clone();
        match domain {
            AttrDomain::Vertex => column.resize(vertices),
            AttrDomain::Face => column.permute(&places.faces),
            AttrDomain::Corner => column.permute(&places.corners),
            AttrDomain::Edge | AttrDomain::Mesh => {}
        }
        record(out, COLUMNS, |out| write_column(out, *domain, name, &column));
    }
}

fn read_columns(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    let (domain, name, column) = read_column(r)?;
    let column = match (domain, &mesh.topo) {
        (AttrDomain::Vertex, _) => sized_column(column, mesh.geom.vertex_count())?,
        (AttrDomain::Face, Some(topo)) => sized_column(column, topo.total_face_slots())?,
        (AttrDomain::Corner, Some(_)) => {
            let corners = Places::of(mesh).corners;
            let column = sized_column(column, corners.len())?;
            if corners.iter().enumerate().all(|(i, &c)| c as usize == i) {
                column
            } else {
                let mut placed = AttrColumn::new(column.attr_type(), corners.len());
                placed.set_places(&corners, &column);
                placed
            }
        }
        (AttrDomain::Edge, _) => return Err("misplaced edge attribute in .d3d".into()),
        _ => column,
    };
    mesh.attrs.set_column(domain, &name, column);
    Ok(())
}

fn sized_column(column: AttrColumn, len: usize) -> Result<AttrColumn, String> {
    if column.len() == len { Ok(column) } else { Err("invalid attribute length in .d3d".into()) }
}

/// Edges have other numbers in the mesh that a file is read into, so each one is stored with its two vertices.
fn write_edge_columns(out: &mut Vec<u8>, mesh: &Mesh) {
    let Some(topo) = &mesh.topo else { return };
    let columns: Vec<_> = mesh
        .attrs
        .columns
        .iter()
        .filter(|((domain, name), column)| *domain == AttrDomain::Edge && !stored_elsewhere(*domain, name) && !is_zero(column))
        .collect();
    if columns.is_empty() {
        return;
    }
    let edges: Vec<u32> = topo.edge_alive.iter_ones().collect();
    record(out, EDGE_COLUMNS, |out| {
        write_u32(out, edges.len() as u32);
        out.reserve(edges.len() * 8);
        for &edge in &edges {
            write_u32(out, topo.edge_v0[edge as usize]);
            write_u32(out, topo.edge_v1[edge as usize]);
        }
        let identity = edges.len() == topo.total_edge_slots()
            && edges.iter().enumerate().all(|(i, &e)| e as usize == i);
        write_u32(out, columns.len() as u32);
        for ((domain, name), column) in columns {
            if identity && column.len() == edges.len() {
                write_column(out, *domain, name, column);
            } else {
                let mut column = column.clone();
                column.permute(&edges);
                write_column(out, *domain, name, &column);
            }
        }
    });
}

fn read_edge_columns(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    let topo = mesh.ensure_topology();
    let slots = topo.total_edge_slots();
    let count = r.read_count(8)?;
    let raw = r.take(count * 8)?;
    let mut edges = Vec::with_capacity(count);
    for pair in raw.chunks_exact(8) {
        let a = u32::from_le_bytes(pair[0..4].try_into().unwrap());
        let b = u32::from_le_bytes(pair[4..8].try_into().unwrap());
        // `set_places` passes over an edge that is not there.
        edges.push(topo.find_edge(a, b).unwrap_or(NONE));
    }
    for _ in 0..r.read_u32()? {
        let (_, name, column) = read_column(r)?;
        let mut placed = AttrColumn::new(column.attr_type(), slots);
        placed.set_places(&edges, &sized_column(column, count)?);
        mesh.attrs.set_column(AttrDomain::Edge, &name, placed);
    }
    Ok(())
}

fn read_flags(r: &mut Reader<'_>, mesh: &mut Mesh) -> Result<(), String> {
    let places = Places::of(mesh);
    let AttributeStore { mask_disabled, vert_hide, face_hide, uv_pinned, .. } = &mut mesh.attrs;
    *mask_disabled = r.read_u8()? != 0;
    read_bits(r, vert_hide, mesh.geom.vertex_count(), |i| Some(i as u32))?;
    read_bits(r, face_hide, places.faces.len(), |i| places.faces.get(i).copied())?;
    let corners = uv_pinned.len().max(places.corners.len());
    read_bits(r, uv_pinned, corners, |i| places.corners.get(i).copied())
}

fn write_sculpt_layers(out: &mut Vec<u8>, stack: &SculptLayerStack) {
    let len = stack.base_px.len();
    let whole = stack.layers.iter().all(|layer| [&layer.dx, &layer.dy, &layer.dz].iter().all(|d| d.len() == len));
    if stack.layers.is_empty() || !whole {
        return;
    }
    record(out, SCULPT_LAYERS, |out| {
        write_u32(out, len as u32);
        write_all(out, &[&stack.base_px, &stack.base_py, &stack.base_pz]);
        write_i32(out, stack.active_layer.map_or(-1, |i| i as i32));
        write_u32(out, stack.layers.len() as u32);
        for layer in &stack.layers {
            write_str(out, &layer.name);
            write_f32(out, layer.strength);
            write_u8(out, u8::from(layer.muted));
            write_all(out, &[&layer.dx, &layer.dy, &layer.dz]);
        }
    });
}

fn read_sculpt_layers(r: &mut Reader<'_>) -> Result<SculptLayerStack, String> {
    let len = r.read_u32()? as usize;
    let [base_px, base_py, base_pz] = read_xyz(r, len)?;
    let active = r.read_i32()?;
    let mut layers = Vec::new();
    for _ in 0..r.read_u32()? {
        let (name, strength, muted) = (r.read_str()?, r.read_f32()?, r.read_u8()? != 0);
        let [dx, dy, dz] = read_xyz(r, len)?;
        layers.push(SculptLayer { name, strength, muted, dx, dy, dz });
    }
    let active_layer = usize::try_from(active).ok().filter(|&i| i < layers.len());
    Ok(SculptLayerStack { base_px, base_py, base_pz, layers, active_layer })
}

/// Where a stack or a skin last left the mesh: a byte, then the places unless they are those of the mesh.
fn write_places(out: &mut Vec<u8>, places: Option<&[Vec<f32>; 3]>, geom: &GeometryStore) {
    let Some([x, y, z]) = places.filter(|places| places[0].len() == geom.vertex_count()) else {
        return write_u8(out, 0);
    };
    if [x, y, z] == [&geom.px, &geom.py, &geom.pz] {
        return write_u8(out, 1);
    }
    write_u8(out, 2);
    write_all(out, &[x, y, z]);
}

fn read_places(r: &mut Reader<'_>, geom: &GeometryStore) -> Result<Option<[Vec<f32>; 3]>, String> {
    // Files from before this was saved end here.
    if r.pos == r.data.len() {
        return Ok(None);
    }
    Ok(match r.read_u8()? {
        1 => Some([&geom.px, &geom.py, &geom.pz].map(Vec::clone)),
        2 => Some(read_xyz(r, geom.vertex_count())?),
        _ => None,
    })
}

fn write_shape_keys(out: &mut Vec<u8>, stack: &ShapeKeyStack, geom: &GeometryStore) {
    let len = stack.basis_px.len();
    let whole = stack.keys.iter().all(|key| [&key.dx, &key.dy, &key.dz].iter().all(|d| d.len() == len));
    if !stack.is_active() || !whole {
        return;
    }
    record(out, SHAPE_KEYS, |out| {
        write_u32(out, len as u32);
        write_all(out, &[&stack.basis_px, &stack.basis_py, &stack.basis_pz]);
        write_u32(out, stack.keys.len() as u32);
        for key in &stack.keys {
            write_str(out, &key.name);
            [key.weight, key.min_weight, key.max_weight].iter().for_each(|&v| write_f32(out, v));
            write_u8(out, u8::from(key.muted));
            write_all(out, &[&key.dx, &key.dy, &key.dz]);
        }
        write_places(out, stack.shown.as_ref(), geom);
    });
}

fn read_shape_keys(r: &mut Reader<'_>, geom: &GeometryStore) -> Result<ShapeKeyStack, String> {
    let len = r.read_u32()? as usize;
    let [basis_px, basis_py, basis_pz] = read_xyz(r, len)?;
    let mut keys = Vec::new();
    for _ in 0..r.read_u32()? {
        let (name, weight, min_weight, max_weight) = (r.read_str()?, r.read_f32()?, r.read_f32()?, r.read_f32()?);
        let muted = r.read_u8()? != 0;
        let [dx, dy, dz] = read_xyz(r, len)?;
        keys.push(ShapeKey { name, weight, min_weight, max_weight, muted, dx, dy, dz });
    }
    Ok(ShapeKeyStack { basis_px, basis_py, basis_pz, keys, shown: read_places(r, geom)? })
}

/// The coarsest level in full, and of the finer ones only their detail: the rest follows from the level below.
fn write_levels(out: &mut Vec<u8>, stack: &MultiresStack, geom: &GeometryStore) {
    let Some(active) = stack.levels.get(stack.active_level as usize) else { return };
    if active.base_px.len() != geom.vertex_count() {
        return;
    }
    let sculpted = active.detail_of(geom);
    record(out, LEVELS, |out| {
        write_u32(out, stack.active_level);
        write_u32(out, stack.levels.len() as u32);
        for (i, level) in stack.levels.iter().enumerate() {
            write_u32(out, level.base_px.len() as u32);
            if i == 0 {
                write_all(out, &[&level.base_px, &level.base_py, &level.base_pz, &level.base_nx, &level.base_ny, &level.base_nz]);
                level.topo.write(out);
                write_indices(out, &level.tri_indices);
                write_indices(out, &level.tri_to_face);
            } else {
                let faces = level.topo.face_alive.iter_ones();
                write_cuts(out, &cuts(&level.topo, faces, &level.tri_indices, &level.tri_to_face).unwrap_or_default());
            }
            if i == stack.active_level as usize {
                write_all(out, &[&sculpted[0], &sculpted[1], &sculpted[2]]);
            } else {
                write_all(out, &[&level.disp_t, &level.disp_b, &level.disp_n]);
            }
        }
    });
}

fn read_levels(r: &mut Reader<'_>) -> Result<MultiresStack, String> {
    let active_level = r.read_u32()?;
    let count = r.read_u32()?;
    let mut levels: Vec<MultiresLevel> = Vec::new();
    for level in 0..count {
        let len = r.read_u32()? as usize;
        let mut next = match levels.last() {
            Some(below) => {
                let mut finer = below.subdivided();
                let cuts = read_cuts(r)?;
                if !cuts.is_empty() {
                    let triangles = cut(&finer.topo, finer.topo.face_alive.iter_ones(), cuts);
                    let whole = triangles.filter(|triangles| triangles.len() == finer.tri_indices.len());
                    finer.tri_indices = whole.ok_or("invalid triangles in .d3d")?;
                }
                finer
            }
            None => {
                let [base_px, base_py, base_pz] = read_xyz(r, len)?;
                let [base_nx, base_ny, base_nz] = read_xyz(r, len)?;
                let topo = HalfEdgeMesh::read(r.data, &mut r.pos).ok_or("invalid topology in .d3d")?;
                let (tri_indices, tri_to_face) = (read_indices(r, len)?, read_indices(r, topo.total_face_slots())?);
                if topo.vert_count != len || tri_indices.len() != tri_to_face.len() * 3 {
                    return Err("invalid subdivision base in .d3d".into());
                }
                let (disp_t, disp_b, disp_n) = (Vec::new(), Vec::new(), Vec::new());
                MultiresLevel { level, base_px, base_py, base_pz, base_nx, base_ny, base_nz, disp_t, disp_b, disp_n, topo, tri_indices, tri_to_face, attrs: None }
            }
        };
        if next.base_px.len() != len {
            return Err("invalid subdivision level in .d3d".into());
        }
        [next.disp_t, next.disp_b, next.disp_n] = read_xyz(r, len)?;
        levels.push(next);
    }
    Ok(MultiresStack { levels, active_level })
}

/// What the mesh carried on the levels above the one in use. Their elements have the numbers that a
/// subdivision gives them, so they come back in the same order.
fn write_level_attributes(out: &mut Vec<u8>, stack: &MultiresStack, geom: &GeometryStore) {
    let kept: Vec<(usize, &AttributeStore)> = stack.levels.iter().enumerate().filter_map(|(at, level)| Some((at, level.attrs.as_deref()?))).collect();
    if kept.is_empty() || !stack.fits(geom) {
        return;
    }
    record(out, LEVEL_ATTRIBUTES, |out| {
        write_u32(out, kept.len() as u32);
        for (at, attrs) in kept {
            write_u32(out, at as u32);
            write_u8(out, u8::from(attrs.mask_disabled));
            for flags in level_flags(attrs) {
                write_u32(out, flags.len() as u32);
                write_bits(out, flags, 0..flags.len() as u32);
            }
            write_u32(out, attrs.columns.len() as u32);
            for ((domain, name), column) in &attrs.columns {
                write_column(out, *domain, name, column);
            }
        }
    });
}

fn level_flags(attrs: &AttributeStore) -> [&BitSet; 8] {
    let AttributeStore { vert_select, edge_select, face_select, vert_hide, face_hide, edge_seam, edge_sharp, uv_pinned, .. } = attrs;
    [vert_select, edge_select, face_select, vert_hide, face_hide, edge_seam, edge_sharp, uv_pinned]
}

fn read_level_attributes(r: &mut Reader<'_>, stack: &mut MultiresStack) -> Result<(), String> {
    for _ in 0..r.read_u32()? {
        let at = r.read_u32()? as usize;
        let mut attrs = AttributeStore { mask_disabled: r.read_u8()? != 0, ..Default::default() };
        let most = stack.levels.get(at).map_or(0, |level| level.base_px.len().max(level.topo.total_corner_slots()));
        let AttributeStore { vert_select, edge_select, face_select, vert_hide, face_hide, edge_seam, edge_sharp, uv_pinned, .. } = &mut attrs;
        for flags in [vert_select, edge_select, face_select, vert_hide, face_hide, edge_seam, edge_sharp, uv_pinned] {
            let len = r.read_u32()? as usize;
            if len > most {
                return Err("invalid flags in .d3d".into());
            }
            read_bits(r, flags, len, |i| u32::try_from(i).ok())?;
        }
        for _ in 0..r.read_u32()? {
            let (domain, name, column) = read_column(r)?;
            attrs.set_column(domain, &name, column);
        }
        if let Some(level) = stack.levels.get_mut(at) {
            level.attrs = Some(std::sync::Arc::new(attrs));
        }
    }
    Ok(())
}

fn write_indices(out: &mut Vec<u8>, values: &[u32]) {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    write_u32(out, values.len() as u32);
    // SAFETY: `u32` values are little-endian with no padding.
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) };
    out.extend_from_slice(bytes);
}

/// Reads indices that are all below `end`.
fn read_indices(r: &mut Reader<'_>, end: usize) -> Result<Vec<u32>, String> {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    let len = r.read_u32()? as usize;
    let byte_len = len.checked_mul(4).ok_or("too many indices in .d3d")?;
    let bytes = r.take(byte_len)?;
    let mut values: Vec<u32> = Vec::with_capacity(len);
    // SAFETY: `values` has capacity `len`, `bytes.len() == len * 4`, little-endian target.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), values.as_mut_ptr().cast::<u8>(), byte_len);
        values.set_len(len);
    }
    if values.iter().any(|&v| v as usize >= end) {
        return Err("invalid index in .d3d".into());
    }
    Ok(values)
}

fn write_palette(out: &mut Vec<u8>, palette: &Palette) {
    let mut bones = |kind: u8, values: Vec<f32>| {
        write_u8(out, kind);
        write_u32(out, values.len() as u32);
        write_floats(out, &values);
    };
    match palette {
        Palette::Rest => bones(0, Vec::new()),
        Palette::Linear(all) => bones(1, all.iter().flat_map(|b| b.to_floats()).collect()),
        Palette::Dual(all) => bones(2, all.iter().flat_map(|b| b.to_floats()).collect()),
    }
}

fn read_palette(r: &mut Reader<'_>) -> Result<Palette, String> {
    let kind = r.read_u8()?;
    let len = r.read_u32()? as usize;
    let values = read_floats(r, len)?;
    Ok(match kind {
        1 => Palette::Linear(values.as_chunks().0.iter().map(|b| BoneMat3x4::from_floats(*b)).collect()),
        2 => Palette::Dual(values.as_chunks().0.iter().map(|b| DualQuat::from_floats(*b)).collect()),
        _ => Palette::Rest,
    })
}

fn write_skin(out: &mut Vec<u8>, skin: &SkinData, geom: &GeometryStore) {
    if *skin == SkinData::default() {
        return;
    }
    record(out, SKIN, |out| {
        write_u32(out, skin.bone_names.len() as u32);
        for (i, name) in skin.bone_names.iter().enumerate() {
            write_str(out, name);
            write_i32(out, skin.bone_parents.get(i).copied().unwrap_or(-1));
        }
        write_u32(out, skin.rest_px.len() as u32);
        write_all(out, &[&skin.rest_px, &skin.rest_py, &skin.rest_pz, &skin.rest_nx, &skin.rest_ny, &skin.rest_nz]);
        write_places(out, skin.posed.as_ref().map(|posed| &posed.at), geom);
        write_palette(out, skin.posed.as_ref().map_or(&Palette::Rest, |posed| &posed.palette));
    });
}

fn read_skin(r: &mut Reader<'_>, geom: &GeometryStore) -> Result<SkinData, String> {
    let mut skin = SkinData::default();
    for _ in 0..r.read_u32()? {
        let name = r.read_str()?;
        skin.add_bone(name, r.read_i32()?);
    }
    let len = r.read_u32()? as usize;
    [skin.rest_px, skin.rest_py, skin.rest_pz] = read_xyz(r, len)?;
    [skin.rest_nx, skin.rest_ny, skin.rest_nz] = read_xyz(r, len)?;
    if let Some(at) = read_places(r, geom)? {
        skin.posed = Some(Arc::new(PosedShape { at, palette: read_palette(r)? }));
    }
    Ok(skin)
}

#[cfg(test)]
mod tests {
    use super::super::{export_d3d, export_d3d_scene, import_d3d};
    use super::*;
    use crate::scene::Scene;

    /// The mesh as it is after saving and opening it.
    fn reopened(mesh: &Mesh) -> Mesh {
        let loaded = opened(mesh);
        assert!(export_d3d(&[&loaded], &[]) == export_d3d(&[mesh], &[]), "a second file differs from the first");
        loaded
    }

    fn opened(mesh: &Mesh) -> Mesh {
        let bytes = export_d3d(&[mesh], &[]);
        let mut scene = Scene::new();
        let (ids, _) = import_d3d(&mut scene, &bytes).unwrap();
        let loaded = scene.get(ids[0]).unwrap().clone();
        for end in [bytes.len() - 1, bytes.len() / 2, 40] {
            assert!(import_d3d(&mut scene, &bytes[..end]).is_err());
        }
        loaded
    }

    fn cube() -> Mesh {
        let mut mesh = crate::primitives::make_cube(2.0);
        mesh.ensure_topology();
        mesh
    }

    #[test]
    fn attributes_follow_their_faces_edges_and_corners() {
        let mut mesh = cube();
        let topo = mesh.topo.as_mut().unwrap();
        topo.delete_face(1);
        let (faces, corners, edges) = (topo.total_face_slots(), topo.total_corner_slots(), topo.total_edge_slots());
        let numbered = |n: usize| AttrColumn::I32((0..n as i32).map(|i| i + 10).collect());
        mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, numbered(faces));
        mesh.attrs.set_column(AttrDomain::Corner, "order", numbered(corners));
        mesh.attrs.set_column(AttrDomain::Edge, semantic::BEVEL_WEIGHT, numbered(edges));
        mesh.attrs.set_column(AttrDomain::Vertex, semantic::SCULPT_MASK, AttrColumn::F32((0..8).map(|v| v as f32 / 8.0).collect()));
        mesh.attrs.set_column(AttrDomain::Mesh, "auto_smooth_cos", AttrColumn::F32(vec![0.5]));
        mesh.attrs.face_hide.set(3, true);
        mesh.attrs.vert_hide.set(6, true);
        mesh.attrs.uv_pinned.resize(corners, false);
        mesh.attrs.uv_pinned.set(corners - 1, true);
        mesh.attrs.mask_disabled = true;
        // Without the face, the edges get other numbers.
        let loaded = opened(&mesh);

        let (old, new) = (mesh.topo.as_ref().unwrap(), loaded.topo.as_ref().unwrap());
        assert_eq!(new.total_face_slots(), 5);
        let value = |mesh: &Mesh, domain, name: &str, at: u32| match mesh.attrs.get(domain, name) {
            Some(AttrColumn::I32(values)) => values[at as usize],
            _ => panic!("no {name}"),
        };
        for (face, before) in [0, 2, 3, 4, 5].into_iter().enumerate() {
            let face = face as u32;
            assert_eq!(value(&loaded, AttrDomain::Face, semantic::FACE_SET, face), before as i32 + 10);
            assert_eq!(loaded.attrs.face_hide.get(face as usize), before == 3);
            let (mut a, mut b) = (old.face_first_he[before], new.face_first_he[face as usize]);
            for _ in 0..4 {
                assert_eq!(value(&loaded, AttrDomain::Corner, "order", b), a as i32 + 10);
                assert_eq!(loaded.attrs.uv_pinned.get(b as usize), a as usize == corners - 1);
                assert_eq!(value(&loaded, AttrDomain::Edge, semantic::BEVEL_WEIGHT, new.he_edge[b as usize]), old.he_edge[a as usize] as i32 + 10);
                (a, b) = (old.he_next[a as usize], new.he_next[b as usize]);
            }
        }
        assert!(loaded.attrs.vert_hide.iter_ones().eq([6]));
        assert!(loaded.attrs.mask_disabled);
        assert_eq!(loaded.attrs.get_f32(AttrDomain::Vertex, semantic::SCULPT_MASK).unwrap()[7], 0.875);
        assert_eq!(loaded.attrs.get_f32(AttrDomain::Mesh, "auto_smooth_cos").unwrap(), [0.5]);
    }

    #[test]
    fn quads_survive_without_a_topology() {
        let mut mesh = cube();
        mesh.topo = None;
        mesh.attrs.set_column(AttrDomain::Face, semantic::FACE_SET, AttrColumn::I32((0..6).collect()));
        let loaded = reopened(&mesh);
        assert_eq!(loaded.topo.as_ref().unwrap().live_face_count(), 6);
        assert_eq!(loaded.geom.tri_count(), 12);
        assert!(matches!(loaded.attrs.get(AttrDomain::Face, semantic::FACE_SET), Some(AttrColumn::I32(v)) if v[..] == [0, 1, 2, 3, 4, 5]));
        assert!(mesh.topo.is_none(), "saving must not change the scene");
    }

    #[test]
    fn quads_stay_cut_the_way_they_were() {
        let mut mesh = cube();
        // Bent far enough to be cut along the other diagonal if it were cut now.
        for v in [0, 2, 5, 7] {
            mesh.geom.px[v] *= 3.0;
        }
        let mut cut_now = mesh.clone();
        let topo = cut_now.topo.take().unwrap();
        cut_now.geom.tri_indices.clear();
        cut_now.geom.tri_to_face.clear();
        topo.extract_triangles(&mut cut_now.geom);
        assert_ne!(cut_now.geom.tri_indices, mesh.geom.tri_indices);
        assert_eq!(reopened(&mesh).geom.tri_indices, mesh.geom.tri_indices);
    }

    #[test]
    fn a_face_with_many_corners_stays_whole() {
        let n = 1100u32;
        let ring: Vec<[f32; 3]> = (0..n).map(|i| (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos()).map(|(s, c)| [c, s, 0.0]).collect();
        let mesh = Mesh::from_polygons("Disc", &ring, &[0, n], &(0..n).collect::<Vec<_>>());
        assert_eq!(reopened(&mesh).geom.tri_count(), mesh.geom.tri_count());
    }

    #[test]
    fn sculpt_layers_shape_keys_and_the_skins_rest_pose_come_back() {
        let mut mesh = cube();
        mesh.sculpt_layer_add("Pores");
        mesh.geom.px[2] += 0.5;
        mesh.sculpt_layer_record_active();
        mesh.sculpt_layer_add("Wrinkles");
        mesh.sculpt_layers.set_strength(0, 0.25);
        mesh.sculpt_layers.set_muted(1, true);
        mesh.shape_keys.capture_basis(&mesh.geom);
        mesh.geom.py[1] += 0.75;
        mesh.shape_keys.add_key_from_current("Smile", &mesh.geom);
        mesh.shape_keys.set_weight(0, 0.5);
        mesh.skin.add_bone("Root", -1);
        mesh.skin.add_bone("Tip", 0);
        mesh.skin.capture_rest_pose(&mesh.geom);
        let loaded = reopened(&mesh);
        assert_eq!(loaded.sculpt_layers, mesh.sculpt_layers);
        assert_eq!(loaded.shape_keys, mesh.shape_keys);
        assert_eq!(loaded.skin, mesh.skin);
        assert_eq!(loaded.geom.px, mesh.geom.px);
    }

    #[test]
    fn masks_of_finer_levels_come_back() {
        let mut mesh = cube();
        mesh.multires_add_level();
        mesh.multires_add_level();
        let vc = mesh.geom.vertex_count();
        let painted: Vec<f32> = (0..vc).map(|v| (v % 7) as f32 / 7.0).collect();
        mesh.attrs.ensure_sculpt_mask(vc).copy_from_slice(&painted);
        mesh.attrs.edge_seam.set(17, true);
        let sharp = mesh.topo.as_ref().map(|topo| (topo.edge_v0[17], topo.edge_v1[17])).unwrap();
        assert!(mesh.multires_switch_level(0));
        let mut loaded = reopened(&mesh);
        assert!(loaded.multires_switch_level(2));
        assert_eq!(loaded.attrs.sculpt_mask().unwrap(), &painted);
        let topo = loaded.topo.as_ref().unwrap();
        let seams: Vec<(u32, u32)> = loaded.attrs.edge_seam.iter_ones().map(|e| (topo.edge_v0[e as usize], topo.edge_v1[e as usize])).collect();
        assert_eq!(seams, [sharp]);
    }

    fn switch(mesh: &mut Mesh, level: u32) {
        let Mesh { multires, geom, topo, attrs, pbvh, dirty, .. } = mesh;
        assert!(multires.switch_level(level, geom, topo, attrs, pbvh, dirty));
    }

    #[test]
    fn subdivision_levels_keep_their_detail_at_every_level() {
        for active in 0..=2 {
            let mut mesh = cube();
            for _ in 0..2 {
                let Mesh { multires, geom, topo, attrs, pbvh, dirty, .. } = &mut mesh;
                multires.add_subdivision_level(geom, topo, attrs, pbvh, dirty);
                let last = mesh.geom.vertex_count() - 1;
                mesh.geom.px[last] += 0.3;
                mesh.geom.pz[3] -= 0.2;
            }
            switch(&mut mesh, active);
            // Sculpted since the level was entered, so not yet part of its detail.
            mesh.geom.py[5] += 0.125;
            let mut loaded = reopened(&mesh);
            assert_eq!((loaded.multires.level_count(), loaded.multires.active_level), (3, active));
            for level in [2, 0, 1, 2] {
                switch(&mut mesh, level);
                switch(&mut loaded, level);
                assert_eq!(loaded.geom.tri_indices, mesh.geom.tri_indices);
                for (a, b) in [(&loaded.geom.px, &mesh.geom.px), (&loaded.geom.py, &mesh.geom.py), (&loaded.geom.pz, &mesh.geom.pz)] {
                    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "level {level} from {active}");
                }
            }
        }
    }

    #[test]
    fn every_skeleton_is_stored_and_unknown_chunks_are_passed_over() {
        let mut skeletons = vec![Skeleton::new("Body"), Skeleton::new("Tail"), Skeleton::new("Empty")];
        skeletons[0].add_bone("Spine", None, [0.0; 3], [0.0, 1.0, 0.0], 0.0);
        let id = skeletons[1].add_bone("Tip", None, [0.0; 3], [1.0, 0.0, 0.0], 0.5);
        skeletons[1].bones[id as usize].pose_rotation = [0.0, 0.6, 0.0, 0.8];
        for (skeleton, name) in [(0, "Walk"), (1, "Wag"), (1, "Rest")] {
            let mut clip = RigAction::new(name);
            clip.add_keyframe(0.0, 0, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3], KeyframeInterp::Step);
            clip.add_keyframe(0.5, 0, [1.0, 2.0, 3.0], [0.0, 0.6, 0.0, 0.8], [1.0, 2.0, 1.0], KeyframeInterp::SmoothStep);
            skeletons[skeleton].actions.push(Arc::new(clip));
        }
        let mut bytes = export_d3d(&[&cube()], &skeletons.iter().collect::<Vec<_>>());
        chunk(&mut bytes, b"NEW!", |out| out.extend_from_slice(b"from a later version"));
        // The paint of a project follows, and readers of a whole project file get to see it.
        bytes.extend_from_slice(b"DMPAINT2 and so on");
        let mut scene = Scene::new();
        let (ids, loaded) = import_d3d(&mut scene, &bytes).unwrap();
        assert_eq!((ids.len(), &loaded), (1, &skeletons));
        assert_eq!(export_d3d_scene(&scene, None), export_d3d(&[&cube()], &[]));
    }
}
