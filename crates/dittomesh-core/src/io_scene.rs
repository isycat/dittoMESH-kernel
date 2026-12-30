//! Zero-Dependency 3D Interchange Codec Suite (`io_scene.rs`):
//! - **glTF 2.0 `.glb` Full Import & Export**: Meshes (`POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`,
//!   `JOINTS_0`, `WEIGHTS_0`, `u16`/`u32` indices), **`Skeleton` Joint Hierarchy + Inverse Bind Matrices**,
//!   and **`RigAction` Keyframe Animation Clips** (with an embedded zero-dep JSON parser!).
//! - **OpenUSD ASCII (`.usda`) Import & Export**: `def Mesh` (n-gon `faceVertexCounts`/`faceVertexIndices`,
//!   `points`, `normals`, `primvars:st`) + `def Skeleton` (`joints`, `bindTransforms`).
//! - **Autodesk FBX ASCII (`.fbx`) Import & Export**: `Geometry` (`Vertices`, `PolygonVertexIndex`,
//!   `LayerElementNormal`, `LayerElementUV`) + `Model::LimbNode` Skeleton hierarchy!

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::image_io;
use crate::material_graph::{PbrTextureSet, Tex2D, srgb_to_linear};
use crate::material_layers::{MaterialLayerStack, SlotMaps};
use crate::rigging::{RigAction, Skeleton};
use crate::scene::Mesh;

mod clip_keys;
mod fbx_clips;
mod fbx_text;
mod fbx_write;
mod gltf_clips;
mod gltf_graph;
mod gltf_materials;
mod gltf_read;
mod imported_materials;
mod materialx_files;
mod parts;
mod surface;
mod usd_read;
#[cfg(test)]
mod clip_tests;
#[cfg(test)]
mod exchange_tests;

pub use fbx_write::{export_fbx_ascii, export_fbx_binary};
pub use imported_materials::{ImportedMaterial, ImportedMaterials, ImportedPicture};
pub use materialx_files::{MaterialFile, export_material_file};
pub use parts::ImportedPart;
pub use usd_read::import_usda;

/// Full imported/exported 3D scene bundle (Mesh + optional Skeleton with its Animation Clips + Material Names + PBR Textures).
#[derive(Debug, Clone)]
pub struct SceneAsset {
    pub mesh: Mesh,
    pub skeleton: Option<Skeleton>,
    pub material_names: Vec<String>,
    pub pbr_textures: Option<PbrTextureSet>,
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser (for glTF 2.0 `.glb` Import)
// ============================================================================

#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    fn as_obj(&self) -> Option<&BTreeMap<String, Json>> {
        if let Self::Obj(m) = self { Some(m) } else { None }
    }
    fn as_arr(&self) -> Option<&[Json]> {
        if let Self::Arr(v) = self { Some(v) } else { None }
    }
    fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self { Some(s) } else { None }
    }
    fn as_f64(&self) -> Option<f64> {
        if let Self::Num(v) = self { Some(*v) } else { None }
    }
    fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|v| v.max(0.0) as usize)
    }
    fn get(&self, k: &str) -> Option<&Json> {
        self.as_obj()?.get(k)
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() { self.i += 1; }
    }
    fn parse_val(&mut self) -> Result<Json, String> {
        if self.depth > 128 { return Err("JSON nesting depth exceeded".into()); }
        self.skip_ws();
        if self.i >= self.b.len() { return Err("unexpected EOF in JSON".into()); }
        self.depth += 1;
        let res = match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' if self.b[self.i..].starts_with(b"true") => { self.i += 4; Ok(Json::Bool(true)) }
            b'f' if self.b[self.i..].starts_with(b"false") => { self.i += 5; Ok(Json::Bool(false)) }
            b'n' if self.b[self.i..].starts_with(b"null") => { self.i += 4; Ok(Json::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected JSON char '{}'", c as char)),
        };
        self.depth -= 1;
        res
    }
    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\uXXXX escape in JSON".into());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad utf8 in \\uXXXX")?;
        let code = u16::from_str_radix(s, 16).map_err(|_| format!("invalid \\uXXXX escape {s}"))?;
        self.i += 4;
        Ok(code)
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err("expected '\"' for JSON string".into());
        }
        self.i += 1; // '"'
        let mut s = String::new();
        let mut chunk_start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let tail = std::str::from_utf8(&self.b[chunk_start..self.i]).map_err(|_| "bad utf8 in JSON string")?;
                s.push_str(tail);
                self.i += 1;
                return Ok(s);
            }
            if c == b'\\' {
                let seg = std::str::from_utf8(&self.b[chunk_start..self.i]).map_err(|_| "bad utf8 in JSON string")?;
                s.push_str(seg);
                self.i += 1;
                if self.i >= self.b.len() {
                    return Err("unterminated escape in JSON string".into());
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\u{0008}'),
                    b'f' => s.push('\u{000C}'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi)
                            && self.i + 2 <= self.b.len()
                            && self.b[self.i] == b'\\'
                            && self.b[self.i + 1] == b'u'
                        {
                            self.i += 2;
                            let lo = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&lo) {
                                let cp = 0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                s.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                s.push('\u{FFFD}');
                            }
                        } else {
                            s.push(char::from_u32(hi as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => s.push(esc as char),
                }
                chunk_start = self.i;
            } else {
                self.i += 1;
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<Json, String> {
        let s = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
            self.i += 1;
        }
        let txt = std::str::from_utf8(&self.b[s..self.i]).map_err(|_| "bad utf8")?;
        txt.parse::<f64>().map(Json::Num).map_err(|_| format!("invalid JSON number {txt}"))
    }
    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut v = Vec::new();
        loop {
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b']' { self.i += 1; return Ok(Json::Arr(v)); }
            v.push(self.parse_val()?);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' { self.i += 1; }
        }
    }
    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut m = BTreeMap::new();
        loop {
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b'}' { self.i += 1; return Ok(Json::Obj(m)); }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b':' { self.i += 1; }
            let val = self.parse_val()?;
            m.insert(k, val);
            self.skip_ws();
            if self.i < self.b.len() && self.b[self.i] == b',' { self.i += 1; }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// 1. Full glTF 2.0 `.glb` Export & Import (Mesh + Skeleton + Skin + RigActions!)
// ============================================================================

/// The painted maps that go into a file.
enum SceneMaps<'a> {
    None,
    /// One set for the whole mesh.
    One(&'a PbrTextureSet),
    /// Every material slot has its own.
    Slots(&'a SlotMaps),
    /// What layers show on the material slot they belong to, or on all.
    Layers(&'a [(Option<u32>, &'a MaterialLayerStack)]),
}

impl<'a> SceneMaps<'a> {
    /// What these layers show. A single set for the whole mesh can still hold separate maps for each material.
    fn of(stacks: &'a [(Option<u32>, &'a MaterialLayerStack)]) -> Self {
        match stacks {
            [] => Self::None,
            [(None, stack)] => stack.current_slot_maps().map_or(Self::Layers(stacks), Self::Slots),
            _ => Self::Layers(stacks),
        }
    }
}

/// Appends `bytes` as a buffer view, and returns its number.
fn push_bv(bin: &mut Vec<u8>, bvs: &mut Vec<String>, bytes: &[u8], target: Option<u32>) -> usize {
    while bin.len() % 4 != 0 { bin.push(0); }
    let target = target.map_or(String::new(), |t| format!(",\"target\":{t}"));
    bvs.push(format!("{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}{target}}}", bin.len(), bytes.len()));
    bin.extend_from_slice(bytes);
    bvs.len() - 1
}

/// The bounds that glTF asks for with positions.
fn position_range_vec3(positions: &[[f32; 3]]) -> String {
    if positions.is_empty() {
        return ",\"min\":[0,0,0],\"max\":[0,0,0]".to_string();
    }
    let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in positions {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    format!(",\"min\":[{},{},{}],\"max\":[{},{},{}]", min[0], min[1], min[2], max[0], max[1], max[2])
}

/// The vertex buffer glTF needs: one normal, one UV and one tangent per vertex. A vertex on a crease or a UV
/// seam, or between mirrored islands, or between coloured faces, is repeated; the copies follow the original vertices.
struct GltfVertices {
    /// Mesh vertex behind each exported vertex. The first `vertex_count` entries are the mesh's own.
    source: Vec<u32>,
    indices: Vec<u32>,
    normals: Vec<[f32; 3]>,
    /// UVs with V up, as in the mesh.
    uvs: Option<Vec<[f32; 2]>>,
    tangents: Option<Vec<[f32; 4]>>,
    /// sRGB, as in the mesh.
    colors: Option<Vec<[f32; 4]>>,
}

fn gltf_vertices(mesh: &Mesh, colored: bool) -> GltfVertices {
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let mut source: Vec<u32> = (0..vc as u32).collect();
    let mut indices = g.tri_indices.clone();
    let corner_normals = mesh.shown_corner_normals();
    // A vertex no triangle uses keeps its own.
    let mut normals: Vec<[f32; 3]> = (0..vc).map(|v| [g.nx[v], g.ny[v], g.nz[v]]).collect();
    let corner_colors = if colored { mesh.corner_colors() } else { None };
    let mut colors = if colored { mesh.attrs.color0_vertex().filter(|c| c.len() == vc).map(<[_]>::to_vec) } else { None };
    if let (Some(corner_colors), None) = (&corner_colors, &colors) {
        colors = Some(vec![corner_colors[0]; vc]);
    }
    if indices.is_empty() {
        return GltfVertices { source, indices, normals, uvs: None, tangents: None, colors };
    }
    let has_uvs = mesh.has_uv0();
    let owned_tri_uvs;
    let tri_uvs: &[[f32; 2]] = if has_uvs {
        match mesh.attrs.uv0_corner() {
            Some(cuv) if cuv.len() == indices.len() => cuv,
            _ => {
                owned_tri_uvs = mesh.extract_triangle_uvs();
                &owned_tri_uvs
            }
        }
    } else {
        &[]
    };
    let corner_tangents = if has_uvs { crate::tangents::corner_tangents(g, tri_uvs, &corner_normals) } else { Vec::new() };
    let mut uvs = if has_uvs { vec![[0.0f32; 2]; vc] } else { Vec::new() };
    let mut tangents: Vec<[f32; 4]> = if has_uvs { vec![[0.0f32; 4]; vc] } else { Vec::new() };
    let bits = |n: [f32; 3], uv: [f32; 2], t: [f32; 4], c: [f32; 4]| {
        [n[0], n[1], n[2], uv[0], uv[1], t[0], t[1], t[2], t[3], c[0], c[1], c[2], c[3]].map(f32::to_bits)
    };
    let mut used = vec![false; vc];
    let mut copies: crate::det_hash::DetHashMap<(u32, [u32; 13]), u32> = crate::det_hash::DetHashMap::default();
    for (corner, index) in indices.iter_mut().enumerate() {
        let v = *index as usize;
        let n = corner_normals[corner];
        // Triangles without UVs have none to split a vertex by.
        let (uv, t) = if has_uvs { (tri_uvs[corner], corner_tangents[corner]) } else { ([0.0; 2], [0.0; 4]) };
        let own = |at: usize| colors.as_ref().map_or([0.0; 4], |c| c[at]);
        let color = corner_colors.as_ref().map_or_else(|| own(v), |c| c[corner]);
        if !used[v] {
            used[v] = true;
            normals[v] = n;
            if has_uvs {
                uvs[v] = uv;
                tangents[v] = t;
            }
            if let Some(colors) = &mut colors { colors[v] = color; }
        } else {
            let same_n = normals[v][0].to_bits() == n[0].to_bits()
                && normals[v][1].to_bits() == n[1].to_bits()
                && normals[v][2].to_bits() == n[2].to_bits();
            let same_uv = !has_uvs
                || (uvs[v][0].to_bits() == uv[0].to_bits()
                    && uvs[v][1].to_bits() == uv[1].to_bits()
                    && tangents[v][0].to_bits() == t[0].to_bits()
                    && tangents[v][1].to_bits() == t[1].to_bits()
                    && tangents[v][2].to_bits() == t[2].to_bits()
                    && tangents[v][3].to_bits() == t[3].to_bits());
            let same_c = colors.as_ref().is_none_or(|c| {
                let cv = c[v];
                cv[0].to_bits() == color[0].to_bits()
                    && cv[1].to_bits() == color[1].to_bits()
                    && cv[2].to_bits() == color[2].to_bits()
                    && cv[3].to_bits() == color[3].to_bits()
            });
            if !(same_n && same_uv && same_c) {
                let key_bits = bits(n, uv, t, color);
                *index = *copies.entry((v as u32, key_bits)).or_insert_with(|| {
                    source.push(v as u32);
                    normals.push(n);
                    if has_uvs {
                        uvs.push(uv);
                        tangents.push(t);
                    }
                    if let Some(colors) = &mut colors { colors.push(color); }
                    source.len() as u32 - 1
                });
            }
        }
    }
    if has_uvs {
        for (v, &was_used) in used.iter().enumerate() {
            if !was_used {
                let t = crate::tangents::any_tangent([g.nx[v], g.ny[v], g.nz[v]]);
                tangents[v] = [t[0], t[1], t[2], 1.0];
            }
        }
    }
    GltfVertices { source, indices, normals, uvs: has_uvs.then_some(uvs), tangents: has_uvs.then_some(tangents), colors }
}

/// The triangles of one material slot on one UV tile, which become a primitive with vertices of its own.
struct SlotPart {
    slot: u32,
    /// Counted from the lower left. The first one for a material whose textures have no tiles.
    tile: (u32, u32),
    vertices: std::ops::Range<usize>,
    /// Counted from the first of `vertices`.
    indices: std::ops::Range<usize>,
}

impl GltfVertices {
    /// Puts the triangles of every material slot and UV tile together. A vertex between two of them is repeated.
    fn split(&mut self, places: &[Place]) -> Vec<SlotPart> {
        let place_of = |Place { slot, v, u }: Place| (slot, (u, v));
        let first = places.first().copied().unwrap_or_default();
        if places.iter().all(|&p| p == first) {
            let (slot, tile) = place_of(first);
            return vec![SlotPart { slot, tile, vertices: 0..self.source.len(), indices: 0..self.indices.len() }];
        }
        let mut order: Vec<u32> = (0..places.len() as u32).collect();
        order.sort_by_key(|&t| places[t as usize]);
        const NOWHERE: u32 = u32::MAX;
        let mut place = vec![NOWHERE; self.source.len()];
        let mut from: Vec<u32> = Vec::with_capacity(self.source.len());
        let mut indices = Vec::with_capacity(self.indices.len());
        let mut parts = Vec::new();
        for triangles in order.chunk_by(|&a, &b| places[a as usize] == places[b as usize]) {
            let (first_vertex, first_index) = (from.len(), indices.len());
            for v in triangles.iter().flat_map(|&t| &self.indices[t as usize * 3..t as usize * 3 + 3]) {
                let at = &mut place[*v as usize];
                // A place from an earlier part doesn't count.
                if *at == NOWHERE || (*at as usize) < first_vertex {
                    *at = from.len() as u32;
                    from.push(*v);
                }
                indices.push(*at - first_vertex as u32);
            }
            let (slot, tile) = place_of(places[triangles[0] as usize]);
            parts.push(SlotPart { slot, tile, vertices: first_vertex..from.len(), indices: first_index..indices.len() });
        }
        // Vertices without a triangle go with the last part.
        from.extend((0..place.len() as u32).filter(|&v| place[v as usize] == NOWHERE));
        if let Some(last) = parts.last_mut() {
            last.vertices.end = from.len();
        }
        fn pick<T: Copy>(values: &mut Vec<T>, from: &[u32]) {
            *values = from.iter().map(|&v| values[v as usize]).collect();
        }
        pick(&mut self.source, &from);
        pick(&mut self.normals, &from);
        if let Some(uvs) = &mut self.uvs { pick(uvs, &from); }
        if let Some(tangents) = &mut self.tangents { pick(tangents, &from); }
        if let Some(colors) = &mut self.colors { pick(colors, &from); }
        self.indices = indices;
        parts
    }
}

/// How a mesh is shaded: one normal for each vertex if that is enough, or one for each triangle corner.
enum ShownNormals {
    OfVertices(Vec<[f32; 3]>),
    OfCorners(Vec<[f32; 3]>),
}

fn shown_normals(mesh: &Mesh) -> ShownNormals {
    let g = &mesh.geom;
    let corners = mesh.shown_corner_normals();
    let mut of_vertices = vec![None; g.vertex_count()];
    let one_each = corners.iter().zip(&g.tri_indices).all(|(n, &v)| of_vertices[v as usize].get_or_insert(*n) == n);
    if !one_each {
        return ShownNormals::OfCorners(corners);
    }
    ShownNormals::OfVertices(of_vertices.into_iter().enumerate().map(|(v, n)| n.unwrap_or([g.nx[v], g.ny[v], g.nz[v]])).collect())
}

/// Where a triangle belongs. In the order that the materials have in a file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    slot: u32,
    /// The UV tile, counted upwards and to the right.
    v: u32,
    u: u32,
}

/// The material slot of every triangle, and the UV tile for materials whose textures have several.
fn triangle_places(mesh: &Mesh, maps: &SceneMaps) -> Vec<Place> {
    let slots = triangle_slots(mesh);
    let count = slots.iter().max().map_or(0, |&slot| slot + 1);
    let grids: Vec<(u32, u32)> = (0..count).map(|slot| maps.look(slot).map_or((1, 1), |look| look.grid())).collect();
    let tiled = grids.iter().any(|&grid| grid != (1, 1)) && mesh.has_uv0();
    let owned_uvs;
    let uvs: &[[f32; 2]] = if tiled {
        match mesh.attrs.uv0_corner() {
            Some(cuv) if cuv.len() == mesh.geom.tri_count() * 3 => cuv,
            _ => {
                owned_uvs = mesh.extract_triangle_uvs();
                &owned_uvs
            }
        }
    } else {
        &[]
    };
    let place = |(t, &slot): (usize, &u32)| {
        let Some(corners) = uvs.get(t * 3..t * 3 + 3) else { return Place { slot, u: 0, v: 0 } };
        let (columns, rows) = grids[slot as usize];
        let tile = |axis: usize, count: u32| (corners.iter().map(|uv| uv[axis]).sum::<f32>() / 3.0).clamp(0.0, count as f32 - 1.0) as u32;
        Place { slot, u: tile(0, columns), v: tile(1, rows) }
    };
    slots.iter().enumerate().map(place).collect()
}

/// The material slot of every triangle.
fn triangle_slots(mesh: &Mesh) -> Vec<u32> {
    let tc = mesh.geom.tri_count();
    let of_face = crate::dynamesh::paint::face_slots_cow(&mesh.attrs);
    if of_face.is_empty() {
        return vec![0; tc];
    }
    let faces = &mesh.geom.tri_to_face;
    (0..tc).map(|t| of_face.get(faces.get(t).map_or(t, |&f| f as usize)).copied().unwrap_or(0)).collect()
}

/// Bones pose a mesh from its shape at rest, which for one from a file is the shape that it came with.
fn bind_as_read(mesh: &mut Mesh) {
    if crate::skin_rest::influences(&mesh.attrs, mesh.geom.vertex_count()).is_some() {
        mesh.skin.capture_rest_pose(&mesh.geom);
    }
}

/// The bones for a file that shows `mesh` as it is posed now, so their place now is their rest there. None when nothing
/// binds the mesh to them.
pub fn exported_skeleton(mesh: &Mesh, skeleton: &Skeleton) -> Option<Skeleton> {
    let (bones, _) = crate::skin_rest::influences(&mesh.attrs, mesh.geom.vertex_count())?;
    if crate::skin::max_bone_index(bones) >= skeleton.bones.len() {
        return None;
    }
    let mut posed = skeleton.clone();
    posed.apply_pose_as_rest();
    Some(posed)
}

/// The mesh and the bones for a file that has clips: the mesh as it is at rest, and the bones with their clips and the pose
/// that they have now. None when the skeleton has no clips or nothing binds the mesh to it.
pub fn exported_clips(mesh: &Mesh, skeleton: &Skeleton) -> Option<(Mesh, Skeleton)> {
    if skeleton.actions.is_empty() {
        return None;
    }
    let (bones, _) = crate::skin_rest::influences(&mesh.attrs, mesh.geom.vertex_count())?;
    if crate::skin::max_bone_index(bones) >= skeleton.bones.len() {
        return None;
    }
    Some((mesh.at_rest()?, skeleton.clone()))
}

/// The format of the textures in a `.glb`. Channels that need more than 256 steps are PNG in any case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextureFormat {
    /// Lossless and the smallest, with `EXT_texture_webp`. Programs without that extension can't open the file.
    #[default]
    Webp,
    /// Lossless, for every program.
    Png,
    /// Colours lose a little. Everything else, and colours with transparency, is PNG.
    Jpeg,
}

/// Exports a full **glTF 2.0 `.glb`** containing Mesh (`POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, `COLOR_0`,
/// `JOINTS_0`, `WEIGHTS_0`), optional **`Skeleton` hierarchy + Inverse Bind Matrices**, and its clips, with those of `actions`
/// after them. `mesh` is the shape at rest, and the nodes have the pose of the skeleton.
pub fn export_glb_scene(mesh: &Mesh, skeleton: Option<&Skeleton>, actions: &[RigAction]) -> Vec<u8> {
    export_glb_scene_with_pbr(mesh, skeleton, actions, None, TextureFormat::Png)
}

/// Exports a full **glTF 2.0 `.glb`** with optional embedded PBR textures (`baseColor`, `metallicRoughness` + `occlusion`,
/// `normal`, `emissive`).
pub fn export_glb_scene_with_pbr(
    mesh: &Mesh,
    skeleton: Option<&Skeleton>,
    actions: &[RigAction],
    pbr: Option<&PbrTextureSet>,
    format: TextureFormat,
) -> Vec<u8> {
    write_glb(mesh, skeleton, actions, pbr.map_or(SceneMaps::None, SceneMaps::One), format)
}

/// Exports a `.glb` with what the layers of `stack` show. While these still hold separate maps for the material slots
/// of the mesh, every material gets its own.
pub fn export_glb_scene_painted(
    mesh: &Mesh,
    skeleton: Option<&Skeleton>,
    actions: &[RigAction],
    stack: &MaterialLayerStack,
    format: TextureFormat,
) -> Vec<u8> {
    export_glb_scene_with_stacks(mesh, skeleton, actions, &[(None, stack)], format)
}

/// [`export_glb_scene_painted`] for a mesh with several sets of layers, each with the material slot that it belongs to.
pub fn export_glb_scene_with_stacks(
    mesh: &Mesh,
    skeleton: Option<&Skeleton>,
    actions: &[RigAction],
    stacks: &[(Option<u32>, &MaterialLayerStack)],
    format: TextureFormat,
) -> Vec<u8> {
    write_glb(mesh, skeleton, actions, SceneMaps::of(stacks), format)
}

fn write_glb(mesh: &Mesh, skeleton: Option<&Skeleton>, actions: &[RigAction], maps: SceneMaps, format: TextureFormat) -> Vec<u8> {
    let g = &mesh.geom;
    let mesh_vc = g.vertex_count();
    // glTF multiplies vertex colours with the base colour, which already has them once the mesh is painted.
    let mut verts = gltf_vertices(mesh, matches!(maps, SceneMaps::None));
    let parts = verts.split(&triangle_places(mesh, &maps));
    let source_ids = &verts.source;
    let vc = source_ids.len();
    let ic = verts.indices.len();
    let mut bin: Vec<u8> = Vec::with_capacity(vc * 64 + ic * 4 + 4096);
    let mut bvs: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();

    // 0. Indices (u32 SCALAR)
    let bv_idx = push_bv(&mut bin, &mut bvs, slice_le_bytes(&verts.indices), Some(34963));
    let part_indices: Vec<usize> = parts
        .iter()
        .map(|part| {
            let (offset, count) = (part.indices.start * 4, part.indices.len());
            accs.push(format!("{{\"bufferView\":{bv_idx},\"byteOffset\":{offset},\"componentType\":5125,\"count\":{count},\"type\":\"SCALAR\"}}"));
            accs.len() - 1
        })
        .collect();
    // Every part reads its own stretch of the same attributes.
    let mut part_attrs: Vec<Vec<String>> = vec![Vec::new(); parts.len()];
    let mut push_attribute = |bin: &mut Vec<u8>, bvs: &mut Vec<String>, accs: &mut Vec<String>, name: &str, kind: (u32, &str), bytes: &[u8], positions_for_range: Option<&[[f32; 3]]>| {
        let stride = bytes.len().checked_div(vc).unwrap_or(0);
        let bv = push_bv(bin, bvs, bytes, Some(34962));
        if parts.len() > 1 {
            // Accessors that share a view need its stride.
            let view = bvs[bv].len() - 1;
            bvs[bv].insert_str(view, &format!(",\"byteStride\":{stride}"));
        }
        for (part, attrs) in parts.iter().zip(&mut part_attrs) {
            let (offset, count) = (part.vertices.start * stride, part.vertices.len());
            let range = positions_for_range.map_or_else(String::new, |p| position_range_vec3(&p[part.vertices.clone()]));
            attrs.push(format!("\"{name}\":{}", accs.len()));
            accs.push(format!("{{\"bufferView\":{bv},\"byteOffset\":{offset},\"componentType\":{},\"count\":{count},\"type\":\"{}\"{range}}}", kind.0, kind.1));
        }
    };

    // 1. Positions (VEC3 f32 + min/max)
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(vc);
    if vc >= 8192 {
        // SAFETY: `[f32; 3]` is `Copy` and every index `0..vc` is written below.
        unsafe { positions.set_len(vc) };
        let dst = positions.as_mut_ptr() as usize;
        crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
            let dp = dst as *mut [f32; 3];
            for i in beg..end {
                let v = source_ids[i] as usize;
                *dp.add(i) = [g.px[v], g.py[v], g.pz[v]];
            }
        });
    } else {
        positions.extend(source_ids.iter().map(|&v| {
            let v = v as usize;
            [g.px[v], g.py[v], g.pz[v]]
        }));
    }
    push_attribute(&mut bin, &mut bvs, &mut accs, "POSITION", (5126, "VEC3"), slice_le_bytes(&positions), Some(&positions));

    // 2. Normals (VEC3 f32)
    push_attribute(&mut bin, &mut bvs, &mut accs, "NORMAL", (5126, "VEC3"), slice_le_bytes(&verts.normals), None);

    // 3. Optional UV0 (glTF counts V downwards) and MikkTSpace tangents. With V up in `uvs`, the
    //    bitangent `w * cross(normal, tangent)` points to the top of the image, as glTF expects.
    if let (Some(uvs), Some(tangents)) = (&verts.uvs, &verts.tangents) {
        let mut flipped_uvs: Vec<[f32; 2]> = Vec::with_capacity(vc);
        if vc >= 8192 {
            // SAFETY: `[f32; 2]` is `Copy` and every index `0..vc` is written below.
            unsafe { flipped_uvs.set_len(vc) };
            let dst = flipped_uvs.as_mut_ptr() as usize;
            crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
                let dp = dst as *mut [f32; 2];
                for i in beg..end {
                    let uv = uvs[i];
                    *dp.add(i) = [uv[0], 1.0 - uv[1]];
                }
            });
        } else {
            for uv in uvs {
                flipped_uvs.push([uv[0], 1.0 - uv[1]]);
            }
        }
        push_attribute(&mut bin, &mut bvs, &mut accs, "TEXCOORD_0", (5126, "VEC2"), slice_le_bytes(&flipped_uvs), None);

        push_attribute(&mut bin, &mut bvs, &mut accs, "TANGENT", (5126, "VEC4"), slice_le_bytes(tangents), None);
    }

    // 4. Optional COLOR_0, which is linear in glTF
    if let Some(colors) = &verts.colors {
        let mut lin_colors: Vec<[f32; 4]> = Vec::with_capacity(vc);
        if vc >= 8192 {
            // SAFETY: `[f32; 4]` is `Copy` and every index `0..vc` is written below.
            unsafe { lin_colors.set_len(vc) };
            let dst = lin_colors.as_mut_ptr() as usize;
            crate::pool::parallel_for(vc, 2048, |beg, end| unsafe {
                let dp = dst as *mut [f32; 4];
                for i in beg..end {
                    let [r, gr, bl, a] = colors[i];
                    *dp.add(i) = [srgb_to_linear(r), srgb_to_linear(gr), srgb_to_linear(bl), a];
                }
            });
        } else {
            lin_colors.extend(colors.iter().map(|&[r, gr, bl, a]| [srgb_to_linear(r), srgb_to_linear(gr), srgb_to_linear(bl), a]));
        }
        push_attribute(&mut bin, &mut bvs, &mut accs, "COLOR_0", (5126, "VEC4"), slice_le_bytes(&lin_colors), None);
    }

    // 5. Optional Skin JOINTS_0 & WEIGHTS_0
    let has_skin_attrs = match (
        mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4),
        mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4),
    ) {
        (Some(AttrColumn::U16x4(ji)), Some(wi)) if ji.len() == mesh_vc && wi.len() == mesh_vc => {
            if vc == mesh_vc && parts.len() == 1 {
                push_attribute(&mut bin, &mut bvs, &mut accs, "JOINTS_0", (5123, "VEC4"), slice_le_bytes(ji), None);
                push_attribute(&mut bin, &mut bvs, &mut accs, "WEIGHTS_0", (5126, "VEC4"), slice_le_bytes(wi), None);
            } else {
                let mut joints: Vec<[u16; 4]> = Vec::with_capacity(vc);
                let mut weights: Vec<[f32; 4]> = Vec::with_capacity(vc);
                if vc >= 8192 {
                    // SAFETY: `[u16; 4]` and `[f32; 4]` are `Copy` and every index `0..vc` is written below.
                    unsafe {
                        joints.set_len(vc);
                        weights.set_len(vc);
                    }
                    let jd = joints.as_mut_ptr() as usize;
                    let wd = weights.as_mut_ptr() as usize;
                    crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
                        let jp = jd as *mut [u16; 4];
                        let wp = wd as *mut [f32; 4];
                        for i in beg..end {
                            let v = source_ids[i] as usize;
                            *jp.add(i) = ji[v];
                            *wp.add(i) = wi[v];
                        }
                    });
                } else {
                    for &v in source_ids {
                        let v = v as usize;
                        joints.push(ji[v]);
                        weights.push(wi[v]);
                    }
                }
                push_attribute(&mut bin, &mut bvs, &mut accs, "JOINTS_0", (5123, "VEC4"), slice_le_bytes(&joints), None);
                push_attribute(&mut bin, &mut bvs, &mut accs, "WEIGHTS_0", (5126, "VEC4"), slice_le_bytes(&weights), None);
            }
            true
        }
        _ => false,
    };

    // 6. Nodes, optional Skeleton + Inverse Bind Matrices + RigAction Animations!
    let mut nodes: Vec<String> = Vec::new();
    let mut scene_roots = vec![0usize];
    let mut skins_json = String::new();
    let mut anims_json = String::new();

    if let Some(skel) = skeleton {
        if !skel.bones.is_empty() {
            let skin_part = if has_skin_attrs { ",\"skin\":0" } else { "" };
            nodes.push(format!("{{\"name\":\"{}\",\"mesh\":0{skin_part}}}", json_escape(&mesh.name)));
            let base_node = 1usize;
            let nb = skel.bones.len();
            let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
            for (bi, b) in skel.bones.iter().enumerate() {
                if let Some(p) = b.parent {
                    if (p as usize) < nb { children[p as usize].push(base_node + bi); }
                } else {
                    scene_roots.push(base_node + bi);
                }
            }
            // The nodes show the bones as they are posed, and so do the ends of the bones, which glTF doesn't know.
            let mut posed = Skeleton { bones: skel.bones.clone(), ..Skeleton::default() };
            posed.apply_pose_as_rest();
            for (bi, b) in posed.bones.iter().enumerate() {
                let ch_str = if children[bi].is_empty() {
                    String::new()
                } else {
                    let list: Vec<String> = children[bi].iter().map(|c| c.to_string()).collect();
                    format!(",\"children\":[{}]", list.join(","))
                };
                nodes.push(format!(
                    "{{\"name\":\"{}\",{},\"extras\":{{\"tail\":[{},{},{}],\"roll\":{}}}{ch_str}}}",
                    json_escape(&b.name),
                    gltf_clips::node_place(skel, bi),
                    b.tail[0], b.tail[1], b.tail[2],
                    b.roll
                ));
            }
            let mut ibm_bytes = Vec::with_capacity(nb * 64);
            for b in &skel.bones {
                let bind = clip_keys::matrix_of(&b.rest_transform().inverse());
                for val in bind { ibm_bytes.extend_from_slice(&(val as f32).to_le_bytes()); }
            }
            let bv_ibm = push_bv(&mut bin, &mut bvs, &ibm_bytes, None);
            let acc_ibm = accs.len();
            accs.push(format!("{{\"bufferView\":{bv_ibm},\"componentType\":5126,\"count\":{nb},\"type\":\"MAT4\"}}"));
            let j_list: Vec<String> = (0..nb).map(|i| (base_node + i).to_string()).collect();
            skins_json = format!(",\"skins\":[{{\"name\":\"{}\",\"inverseBindMatrices\":{acc_ibm},\"joints\":[{}]}}]", json_escape(&skel.name), j_list.join(","));

            let clips: Vec<&RigAction> = skel.actions.iter().map(Arc::as_ref).chain(actions).collect();
            anims_json = gltf_clips::write(skel, &clips, base_node, &mut bin, &mut bvs, &mut accs);
        } else {
            nodes.push(format!("{{\"name\":\"{}\",\"mesh\":0}}", json_escape(&mesh.name)));
        }
    } else {
        nodes.push(format!("{{\"name\":\"{}\",\"mesh\":0}}", json_escape(&mesh.name)));
    }

    // 7. A material for every slot, with its textures
    let materials = gltf_materials::write(mesh, &parts, &maps, format, &mut bin, &mut bvs);
    // Blender numbers the materials by the primitives that use them, so those come in the order of the materials.
    let mut order: Vec<usize> = (0..parts.len()).collect();
    order.sort_by_key(|&part| materials.of_parts.get(part));
    let primitives: Vec<String> = order
        .into_iter()
        .map(|part| {
            let (attrs, indices) = (&part_attrs[part], part_indices[part]);
            let material = materials.of_parts.get(part).map_or_else(String::new, |material| format!(",\"material\":{material}"));
            format!("{{\"attributes\":{{{}}},\"indices\":{indices}{material}}}", attrs.join(","))
        })
        .collect();

    while bin.len() % 4 != 0 { bin.push(0); }
    let roots_str: Vec<String> = scene_roots.iter().map(|r| r.to_string()).collect();
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"dittomesh\"}}{},\"scene\":0,\"scenes\":[{{\"nodes\":[{}]}}],\"nodes\":[{}],\"meshes\":[{{\"name\":\"{}\",\"primitives\":[{}]}}]{}{skins_json}{anims_json},\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[{}]}}",
        materials.extensions,
        roots_str.join(","),
        nodes.join(","),
        json_escape(&mesh.name),
        primitives.join(","),
        materials.json,
        bin.len(),
        bvs.join(","),
        accs.join(","),
    );
    let mut jbytes = json.into_bytes();
    while jbytes.len() % 4 != 0 { jbytes.push(b' '); }

    let total_len = (12 + 8 + jbytes.len() + 8 + bin.len()) as u32;
    let mut glb = Vec::with_capacity(total_len as usize);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total_len.to_le_bytes());
    glb.extend_from_slice(&(jbytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&jbytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN
    glb.extend_from_slice(&bin);
    glb
}

/// Imports a full **glTF 2.0 `.glb`** binary, with the animations of its joints as clips of the skeleton.
pub fn import_glb_scene(bytes: &[u8]) -> Result<SceneAsset, String> {
    read_glb(bytes, true)
}

/// As [`import_glb_scene`], without decoding the pictures of the first material, which takes a while. All pictures are in
/// [`Mesh::imported_materials`] as they lie in the file.
pub fn import_glb_scene_undecoded(bytes: &[u8]) -> Result<SceneAsset, String> {
    read_glb(bytes, false)
}

fn read_glb(bytes: &[u8], decode: bool) -> Result<SceneAsset, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("invalid GLB magic".into());
    }
    let mut pos = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ty = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        pos += 8;
        if pos.checked_add(len).is_none_or(|end| end > bytes.len()) { return Err("truncated GLB chunk".into()); }
        if ty == 0x4E4F_534A { json_slice = Some(&bytes[pos..pos + len]); }
        else if ty == 0x004E_4942 { bin_slice = Some(&bytes[pos..pos + len]); }
        pos += len;
    }
    let js = json_slice.ok_or("missing GLB JSON chunk")?;
    let bin = bin_slice.unwrap_or(&[]);
    let root = JsonParser { b: js, i: 0, depth: 0 }.parse_val()?;

    let bvs = root.get("bufferViews").and_then(Json::as_arr).ok_or("missing bufferViews")?;
    let accs = root.get("accessors").and_then(Json::as_arr).ok_or("missing accessors")?;

    let data = gltf_read::Accessors { views: bvs, accessors: accs, bin };
    let nodes = gltf_read::Nodes::of(&root);
    let rig = gltf_read::Rig::read(&root, &nodes, &data);
    let mut mesh = gltf_read::read_mesh(&root, &nodes, rig.as_ref(), &data)?;
    mesh.imported_materials = imported_materials::of_gltf(&root, bin);
    let skeleton = rig.map(|mut rig| {
        rig.skeleton.actions = gltf_clips::read(&root, &nodes, &rig, &data).into_iter().map(Arc::new).collect();
        rig.skeleton
    });

    let material_names = mesh.material_names.clone();
    let mut pbr_textures: Option<PbrTextureSet> = None;
    let gltf_textures = root.get("textures").and_then(Json::as_arr);
    let gltf_images = root.get("images").and_then(Json::as_arr);

    let decode_gltf_tex = |tex_idx: usize, decode_srgb: bool| -> Option<Tex2D> {
        let tex_obj = gltf_textures?.get(tex_idx)?;
        // Resolve Khronos `EXT_texture_webp` first, falling back to standard `source`.
        let img_idx = tex_obj
            .get("extensions")
            .and_then(|e| e.get("EXT_texture_webp"))
            .and_then(|w| w.get("source"))
            .and_then(Json::as_usize)
            .or_else(|| tex_obj.get("source").and_then(Json::as_usize))?;
        let img_obj = gltf_images?.get(img_idx)?;
        let bv_i = img_obj.get("bufferView").and_then(Json::as_usize)?;
        let bv = bvs.get(bv_i)?;
        let off = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let len = bv.get("byteLength").and_then(Json::as_usize)?;
        let end = off.checked_add(len)?;
        if end > bin.len() {
            return None;
        }
        let img_bytes = &bin[off..end];
        let tex = if image_io::is_webp(img_bytes) {
            image_io::decode_webp(img_bytes, decode_srgb).ok()
        } else if img_bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            image_io::decode_png(img_bytes, decode_srgb).ok()
        } else {
            None
        };
        tex.map(|mut t| {
            t.flip_v_in_place();
            t
        })
    };

    if let Some(mats) = root.get("materials").and_then(Json::as_arr).filter(|_| decode) {
        if let Some(m0) = mats.first() {
            let pbr_obj = m0.get("pbrMetallicRoughness");
            let tex_specs: [(Option<usize>, bool); 5] = [
                (pbr_obj.and_then(|p| p.get("baseColorTexture")).and_then(|t| t.get("index")).and_then(Json::as_usize), true),
                (pbr_obj.and_then(|p| p.get("metallicRoughnessTexture")).and_then(|t| t.get("index")).and_then(Json::as_usize), false),
                (m0.get("occlusionTexture").and_then(|t| t.get("index")).and_then(Json::as_usize), false),
                (m0.get("normalTexture").and_then(|t| t.get("index")).and_then(Json::as_usize), false),
                (m0.get("emissiveTexture").and_then(|t| t.get("index")).and_then(Json::as_usize), true),
            ];
            let mut decoded: [Option<Tex2D>; 5] = [None, None, None, None, None];
            let dec_ptr = decoded.as_mut_ptr() as usize;
            crate::pool::parallel_for(5, 1, |s, e| {
                for idx in s..e {
                    if let (Some(ti), srgb) = tex_specs[idx] {
                        let tex = decode_gltf_tex(ti, srgb);
                        // SAFETY: each slot `0..5` is written exclusively by one task.
                        unsafe { *(dec_ptr as *mut Option<Tex2D>).add(idx) = tex; }
                    }
                }
            });
            let [bc, mr, occ, nrm, em] = decoded;

            if let Some(ref sample) = bc.as_ref().or(mr.as_ref()).or(nrm.as_ref()).or(em.as_ref()) {
                let mut set = PbrTextureSet::new(sample.width, sample.height);
                if let Some(t) = bc {
                    set.base_color = t;
                }
                if let Some(ref mtex) = mr {
                    let n = mtex.data.len();
                    let mut mt_data: Vec<[f32; 4]> = Vec::with_capacity(n);
                    let mut rg_data: Vec<[f32; 4]> = Vec::with_capacity(n);
                    // SAFETY: `[f32; 4]` is Copy; `parallel_for` writes every pixel `0..n`.
                    unsafe {
                        mt_data.set_len(n);
                        rg_data.set_len(n);
                    }
                    let mt_p = mt_data.as_mut_ptr() as usize;
                    let rg_p = rg_data.as_mut_ptr() as usize;
                    let src = &mtex.data;
                    crate::pool::parallel_for(n, 4096, |s, e| unsafe {
                        let mtd = mt_p as *mut [f32; 4];
                        let rgd = rg_p as *mut [f32; 4];
                        for i in s..e {
                            let r_val = src[i][1];
                            let m_val = src[i][2];
                            *rgd.add(i) = [r_val, r_val, r_val, 1.0];
                            *mtd.add(i) = [m_val, m_val, m_val, 1.0];
                        }
                    });
                    set.metallic = Tex2D { width: mtex.width, height: mtex.height, data: mt_data };
                    set.roughness = Tex2D { width: mtex.width, height: mtex.height, data: rg_data };
                }
                if let Some(ref otex) = occ {
                    let n = otex.data.len();
                    let mut ao_data: Vec<[f32; 4]> = Vec::with_capacity(n);
                    // SAFETY: `[f32; 4]` is Copy; `parallel_for` writes every pixel `0..n`.
                    unsafe { ao_data.set_len(n); }
                    let ao_p = ao_data.as_mut_ptr() as usize;
                    let src = &otex.data;
                    crate::pool::parallel_for(n, 4096, |s, e| unsafe {
                        let aod = ao_p as *mut [f32; 4];
                        for i in s..e {
                            let a_val = src[i][0];
                            *aod.add(i) = [a_val, a_val, a_val, 1.0];
                        }
                    });
                    set.ao = Tex2D { width: otex.width, height: otex.height, data: ao_data };
                }
                if let Some(t) = nrm {
                    set.normal = t;
                }
                if let Some(t) = em {
                    set.emissive = t;
                }
                let map_gray = |data: &mut [[f32; 4]], f: &(dyn Fn([f32; 4]) -> f32 + Sync)| {
                    let n = data.len();
                    if n >= 16_384 {
                        let ptr = data.as_mut_ptr() as usize;
                        crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                            let dp = ptr as *mut [f32; 4];
                            for i in beg..end {
                                let v = f(*dp.add(i));
                                *dp.add(i) = [v, v, v, 1.0];
                            }
                        });
                    } else {
                        for px in data.iter_mut() {
                            let v = f(*px);
                            *px = [v, v, v, 1.0];
                        }
                    }
                };
                if let Some(exts) = m0.get("extensions") {
                    if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                        let cf = cc.get("clearcoatFactor").and_then(Json::as_f64).map_or(0.0, |v| v as f32);
                        if let Some(mut ct) = cc
                            .get("clearcoatTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, false))
                        {
                            map_gray(&mut ct.data, &|px| (px[0] * cf).clamp(0.0, 1.0));
                            set.custom.insert("coat".to_string(), ct);
                        } else if cf > 1e-4 {
                            set.custom.insert("coat".to_string(), Tex2D::new(set.base_color.width, set.base_color.height, [cf, cf, cf, 1.0]));
                        }
                        let crf = cc.get("clearcoatRoughnessFactor").and_then(Json::as_f64).map_or(0.1, |v| v as f32);
                        if let Some(mut crt) = cc
                            .get("clearcoatRoughnessTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, false))
                        {
                            map_gray(&mut crt.data, &|px| (px[1] * crf).clamp(0.0, 1.0));
                            set.custom.insert("coat_roughness".to_string(), crt);
                        }
                    }
                    if let Some(sh) = exts.get("KHR_materials_sheen") {
                        if let Some(mut st) = sh
                            .get("sheenColorTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, true))
                        {
                            map_gray(&mut st.data, &|px| px[0].max(px[1]).max(px[2]).clamp(0.0, 1.0));
                            set.custom.insert("sheen".to_string(), st);
                        }
                    }
                }
                if let Some(sss) = m0.get("extras").and_then(|e| e.get("open_pbr_surface")) {
                    let weight = sss.get("subsurface_weight").and_then(Json::as_f64).map_or(1.0, |v| v as f32);
                    if let Some(mut st) = sss
                        .get("subsurface_weight_texture")
                        .and_then(|t| t.get("index"))
                        .and_then(Json::as_usize)
                        .and_then(|ti| decode_gltf_tex(ti, false))
                    {
                        map_gray(&mut st.data, &|px| (px[0] * weight).clamp(0.0, 1.0));
                        set.custom.insert("subsurface".to_string(), st);
                    }
                }
                set.custom.extend(gltf_graph::read_channels(&root, m0, &decode_gltf_tex));
                if let Some(height) = set.custom.remove(gltf_graph::HEIGHT) {
                    let one = (height.data.len() == 1).then(|| Tex2D::new(set.base_color.width, set.base_color.height, height.data[0]));
                    set.height = one.unwrap_or(height);
                }
                if m0.get("alphaMode").and_then(Json::as_str).is_some_and(|m| m != "OPAQUE") {
                    let n = set.base_color.data.len();
                    let mut op_data: Vec<[f32; 4]> = Vec::with_capacity(n);
                    if n >= 16_384 {
                        // SAFETY: `[f32; 4]` is `Copy` and every index `0..n` is written below.
                        unsafe { op_data.set_len(n) };
                        let dst = op_data.as_mut_ptr() as usize;
                        let src = &set.base_color.data;
                        crate::pool::parallel_for(n, 4096, |beg, end| unsafe {
                            let dp = dst as *mut [f32; 4];
                            for i in beg..end {
                                let a = src[i][3];
                                *dp.add(i) = [a, a, a, 1.0];
                            }
                        });
                    } else {
                        op_data.extend(set.base_color.data.iter().map(|src| [src[3], src[3], src[3], 1.0]));
                    }
                    set.custom.insert("opacity".to_string(), Tex2D { width: set.base_color.width, height: set.base_color.height, data: op_data });
                }
                pbr_textures = Some(set);
            }
        }
    }
    bind_as_read(&mut mesh);
    Ok(SceneAsset { mesh, skeleton, material_names, pbr_textures })
}

// ============================================================================
// 2. OpenUSD ASCII (`.usda`) Export & Import (Mesh + Normals + UVs + Skeleton!)
// ============================================================================

/// A name that USD accepts: letters, digits and underscores, with no digit in front.
fn usd_name(name: &str) -> String {
    let mut out: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

fn has_materials(mesh: &Mesh) -> bool {
    if !mesh.material_names.is_empty() {
        return true;
    }
    let of_face = crate::dynamesh::paint::face_slots_cow(&mesh.attrs);
    if of_face.is_empty() {
        return false;
    }
    let faces = &mesh.geom.tri_to_face;
    (0..mesh.geom.tri_count()).any(|t| of_face.get(faces.get(t).map_or(t, |&f| f as usize)).copied().unwrap_or(0) > 0)
}

/// The material slots of a mesh as USD has them.
#[derive(Default)]
struct UsdMaterials {
    /// What the mesh says about them.
    on_mesh: String,
    /// The materials, beside the mesh.
    scope: String,
}

/// `taken` are the names beside the mesh that are in use.
fn usd_materials(mesh: &Mesh, taken: &[&str]) -> UsdMaterials {
    if !has_materials(mesh) {
        return UsdMaterials::default();
    }
    let slots = triangle_slots(mesh);
    let count = slots.iter().max().map_or(0, |&slot| slot as usize + 1).max(mesh.material_names.len());
    let labels: Vec<String> = (0..count).map(|slot| mesh.material_names.get(slot).cloned().unwrap_or_else(|| format!("Material_{slot}"))).collect();
    let names = surface::file_names(labels.iter().map(String::as_str));
    let mut scope = "Materials".to_string();
    while taken.contains(&scope.as_str()) { scope.push('_'); }

    let mut out = UsdMaterials::default();
    let single_slot = slots.first().copied().filter(|&first| slots.iter().all(|&s| s == first));
    if let Some(slot) = single_slot {
        out.on_mesh = format!("        rel material:binding = </Root/{scope}/{}>\n", names[slot as usize]);
    } else {
        use std::fmt::Write as _;
        out.on_mesh.push_str("        uniform token subsetFamily:materialBind:familyType = \"partition\"\n");
        let mut by_slot: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (t, &s) in slots.iter().enumerate() {
            if let Some(bucket) = by_slot.get_mut(s as usize) {
                bucket.push(t);
            }
        }
        for (slot, bucket) in by_slot.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let name = &names[slot];
            let _ = write!(
                out.on_mesh,
                "\n        def GeomSubset \"{name}\" (\n            prepend apiSchemas = [\"MaterialBindingAPI\"]\n        )\n        {{\n            uniform token elementType = \"face\"\n            uniform token familyName = \"materialBind\"\n            int[] indices = ["
            );
            for (i, &t) in bucket.iter().enumerate() {
                if i > 0 {
                    out.on_mesh.push_str(", ");
                }
                let _ = write!(out.on_mesh, "{t}");
            }
            let _ = write!(
                out.on_mesh,
                "]\n            rel material:binding = </Root/{scope}/{name}>\n        }}\n"
            );
        }
    }
    out.scope = format!("    def Scope \"{scope}\"\n    {{\n");
    for (name, label) in names.iter().zip(&labels) {
        let shown = if name == label { String::new() } else { format!(" (\n            displayName = \"{}\"\n        )", json_escape(label)) };
        out.scope.push_str(&format!("        def Material \"{name}\"{shown}\n        {{\n        }}\n"));
    }
    out.scope.push_str("    }\n");
    out
}

fn push_usda_list(out: &mut String, count: usize, bytes_per_item: usize, write_item: impl Fn(&mut String, usize) + Sync) {
    if count >= 8_192 {
        let bytes = crate::pool::map_parts(count, 4_096, |range| {
            let mut buf = String::with_capacity((range.end - range.start) * bytes_per_item);
            for i in range {
                if i > 0 {
                    buf.push_str(", ");
                }
                write_item(&mut buf, i);
            }
            buf.into_bytes()
        });
        // SAFETY: every chunk was written into a valid UTF-8 `String` and concatenated in order.
        out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes) });
    } else {
        out.reserve(count * bytes_per_item);
        for i in 0..count {
            if i > 0 {
                out.push_str(", ");
            }
            write_item(out, i);
        }
    }
}

/// Exports `Mesh` (plus optional `Skeleton`) as standard **OpenUSD ASCII (`.usda` v1.0)**!
pub fn export_usda(mesh: &Mesh, skeleton: Option<&Skeleton>) -> String {
    use std::fmt::Write as _;
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    let mut out = String::with_capacity(vc * 48 + tc * 24 + 512);
    out.push_str("#usda 1.0\n(\n    defaultPrim = \"Root\"\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n\n");
    let skeleton = skeleton.filter(|s| !s.bones.is_empty());
    let influences = skeleton.and_then(|_| crate::skin_rest::influences(&mesh.attrs, vc));
    let mesh_name = usd_name(&mesh.name);
    let skeleton_name = skeleton.map(|s| usd_name(&s.name)).map(|n| if n == mesh_name { format!("{n}_Skeleton") } else { n }).unwrap_or_default();
    let root = if skeleton.is_some() { "SkelRoot" } else { "Xform" };
    let schemas: Vec<&str> = [(influences.is_some(), "\"SkelBindingAPI\""), (has_materials(mesh), "\"MaterialBindingAPI\"")]
        .into_iter()
        .filter_map(|(used, name)| used.then_some(name))
        .collect();
    let schemas = if schemas.is_empty() { String::new() } else { format!(" (\n        prepend apiSchemas = [{}]\n    )", schemas.join(", ")) };
    let _ = write!(out, "def {root} \"Root\"\n{{\n    def Mesh \"{mesh_name}\"{schemas}\n    {{\n");
    // Without this a mesh is the cage of a subdivision surface.
    out.push_str("        uniform token subdivisionScheme = \"none\"\n");
    // USD has this only for a whole mesh, and not for a material.
    let _ = writeln!(out, "        uniform bool doubleSided = {}", u8::from(!mesh.hides_all_backs()));
    out.push_str("        int[] faceVertexCounts = [");
    if tc > 0 {
        const THREES: &str = ", 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3";
        out.reserve(tc * 3);
        out.push('3');
        let mut rem = tc - 1;
        while rem >= 16 {
            out.push_str(THREES);
            rem -= 16;
        }
        if rem > 0 {
            out.push_str(&THREES[..rem * 3]);
        }
    }
    out.push_str("]\n        int[] faceVertexIndices = [");
    push_usda_list(&mut out, g.tri_indices.len(), 8, |buf, i| {
        let _ = write!(buf, "{}", g.tri_indices[i]);
    });
    out.push_str("]\n        point3f[] points = [");
    push_usda_list(&mut out, vc, 32, |buf, v| {
        let _ = write!(buf, "({}, {}, {})", g.px[v], g.py[v], g.pz[v]);
    });
    out.push_str("]\n        normal3f[] normals = [");
    let (normals, interpolation) = match shown_normals(mesh) {
        ShownNormals::OfVertices(normals) => (normals, "vertex"),
        ShownNormals::OfCorners(normals) => (normals, "faceVarying"),
    };
    push_usda_list(&mut out, normals.len(), 32, |buf, i| {
        let n = normals[i];
        let _ = write!(buf, "({}, {}, {})", n[0], n[1], n[2]);
    });
    let _ = write!(out, "] (\n            interpolation = \"{interpolation}\"\n        )\n");
    // Per corner when the mesh has corner UVs: per-vertex UVs cannot hold a seam.
    let owned_st;
    let st: Option<(&[[f32; 2]], &str)> = match mesh.attrs.uv0_corner() {
        Some(c) if c.len() == tc * 3 && !c.is_empty() => Some((c, "faceVarying")),
        Some(c) if !c.is_empty() => {
            owned_st = mesh.extract_triangle_uvs();
            Some((&owned_st, "faceVarying"))
        }
        _ => mesh.attrs.uv0_vertex().filter(|u| u.len() == vc).map(|u| (u, "vertex")),
    };
    if let Some((uvs, interpolation)) = st {
        out.push_str("        texCoord2f[] primvars:st = [");
        push_usda_list(&mut out, uvs.len(), 24, |buf, i| {
            let uv = uvs[i];
            let _ = write!(buf, "({}, {})", uv[0], uv[1]);
        });
        let _ = write!(out, "] (\n            interpolation = \"{interpolation}\"\n        )\n");
    }
    if let Some((bones, weights)) = influences {
        let last = skeleton.map_or(0, |s| s.bones.len() - 1);
        let held = |b: u16, w: f32| if usize::from(b) <= last { (b, w) } else { (0, 0.0) };
        out.push_str("        int[] primvars:skel:jointIndices = [");
        push_usda_list(&mut out, vc * 4, 4, |buf, i| {
            let (v, k) = (i >> 2, i & 3);
            let (b, _) = held(bones[v][k], weights[v][k]);
            let _ = write!(buf, "{b}");
        });
        out.push_str("] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )\n");
        out.push_str("        float[] primvars:skel:jointWeights = [");
        push_usda_list(&mut out, vc * 4, 10, |buf, i| {
            let (v, k) = (i >> 2, i & 3);
            let (_, w) = held(bones[v][k], weights[v][k]);
            let _ = write!(buf, "{w}");
        });
        out.push_str("] (\n            elementSize = 4\n            interpolation = \"vertex\"\n        )\n");
        out.push_str("        matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))\n");
        let _ = writeln!(out, "        rel skel:skeleton = </Root/{skeleton_name}>");
    }
    let materials = usd_materials(mesh, &[&mesh_name, &skeleton_name]);
    out.push_str(&materials.on_mesh);
    out.push_str("    }\n");
    out.push_str(&materials.scope);
    if let Some(skel) = skeleton {
        let parent = |i: usize| skel.bones[i].parent.map(usize::from).filter(|&p| p < skel.bones.len());
        // Bones of the same name under the same parent would be one joint.
        let mut paths: Vec<String> = Vec::with_capacity(skel.bones.len());
        let mut taken = crate::det_hash::DetHashSet::default();
        for i in 0..skel.bones.len() {
            let mut line: Vec<usize> = std::iter::successors(Some(i), |&b| parent(b)).take(skel.bones.len()).collect();
            line.reverse();
            let mut path = line.iter().map(|&b| usd_name(&skel.bones[b].name)).collect::<Vec<_>>().join("/");
            if let Some(p) = parent(i).filter(|&p| p < i) {
                path = format!("{}/{}", paths[p], usd_name(&skel.bones[i].name));
            }
            while !taken.insert(path.clone()) { path.push('_'); }
            paths.push(path);
        }
        let list = |out: &mut String, name: &str, value: &dyn Fn(usize) -> String| {
            let values: Vec<String> = (0..skel.bones.len()).map(value).collect();
            out.push_str(&format!("        uniform {name} = [{}]\n", values.join(", ")));
        };
        let matrix = |t: [f32; 3]| format!("((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({}, {}, {}, 1))", t[0], t[1], t[2]);
        out.push_str(&format!("    def Skeleton \"{skeleton_name}\"\n    {{\n"));
        list(&mut out, "token[] joints", &|i| format!("\"{}\"", paths[i]));
        list(&mut out, "matrix4d[] bindTransforms", &|i| matrix(skel.bones[i].head));
        list(&mut out, "matrix4d[] restTransforms", &|i| {
            let from = parent(i).map_or([0.0; 3], |p| skel.bones[p].head);
            matrix(std::array::from_fn(|k| skel.bones[i].head[k] - from[k]))
        });
        out.push_str("    }\n");
    }
    out.push_str("}\n");
    out
}

// ============================================================================
// 3. Autodesk FBX ASCII (`.fbx` v7.4) Export & Import (Mesh + UVs + Skeleton!)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum FbxMapping {
    ControlPoint,
    Polygon,
    AllSame,
    PolygonVertex,
    Auto,
}

/// The values of a layer of an FBX geometry, UVs or normals, and how they belong to its corners.
struct FbxLayer<'a, const N: usize> {
    layer: i32,
    mapping: FbxMapping,
    indexed: bool,
    values: Vec<[f32; N]>,
    index: std::borrow::Cow<'a, [i32]>,
}

/// A corner of a polygon in an FBX geometry.
struct FbxCorner {
    /// Its place in the list of all corners.
    at: usize,
    vertex: u32,
    polygon: usize,
}

impl<'a, const N: usize> FbxLayer<'a, N> {
    /// Reads a layer whose values and numbers are in the children of these names. None if it has no values.
    fn read(node: &'a FbxNode, values_name: &str, index_name: &str) -> Option<Self> {
        let layer = match node.props.first() {
            Some(FbxProp::I32(v)) => *v,
            Some(FbxProp::I64(v)) => *v as i32,
            _ => 0,
        };
        let child = |name: &str| node.children.iter().find(|c| c.name == name);
        let word = |name: &str| match child(name).and_then(|c| c.props.first()) {
            Some(FbxProp::Str(s)) => s.as_str(),
            _ => "",
        };
        let values: Vec<[f32; N]> = fbx_floats_cow(child(values_name)?)?.as_chunks().0.iter().map(|v: &[f64; N]| v.map(|c| c as f32)).collect();
        let index = child(index_name).and_then(fbx_integers_cow).unwrap_or(std::borrow::Cow::Borrowed(&[]));
        if values.is_empty() {
            return None;
        }
        let mapping = match word("MappingInformationType") {
            "ByControlPoint" | "ByVertice" | "ByVertex" => FbxMapping::ControlPoint,
            "ByPolygon" => FbxMapping::Polygon,
            "AllSame" => FbxMapping::AllSame,
            "ByPolygonVertex" => FbxMapping::PolygonVertex,
            _ => FbxMapping::Auto,
        };
        let reference = word("ReferenceInformationType");
        let indexed = !index.is_empty() && matches!(reference, "" | "IndexToDirect" | "Index");
        Some(Self { layer, mapping, indexed, values, index })
    }

    #[inline]
    fn at(&self, corner: &FbxCorner, vertices: usize, corners: usize) -> Option<[f32; N]> {
        let place = match self.mapping {
            FbxMapping::ControlPoint => corner.vertex as usize,
            FbxMapping::Polygon => corner.polygon,
            FbxMapping::AllSame => 0,
            FbxMapping::PolygonVertex => corner.at,
            FbxMapping::Auto => {
                let len = if self.indexed { self.index.len() } else { self.values.len() };
                if len == vertices && len != corners { corner.vertex as usize } else { corner.at }
            }
        };
        let place = if self.indexed { usize::try_from(*self.index.get(place)?).ok()? } else { place };
        self.values.get(place).copied()
    }
}

/// Expands values of polygon corners (`len == flat.len()`), UVs or normals, into those of triangle corners
/// (`len == tri_count * 3`), preserving seams across shortest-diagonal quad splits and ear-clipped n-gons.
pub(crate) fn expand_polygon_corners_to_triangles<const N: usize>(
    mesh: &Mesh,
    offsets: &[u32],
    flat: &[u32],
    poly_corner_uvs: &[[f32; N]],
) -> Vec<[f32; N]> {
    let tc = mesh.geom.tri_count();
    let mut tri_uvs = vec![[0.0f32; N]; tc * 3];
    if tc == 0 || poly_corner_uvs.len() != flat.len() {
        return tri_uvs;
    }
    let face_count = offsets.len().saturating_sub(1);
    let tri_indices = &mesh.geom.tri_indices;
    let tri_to_face = &mesh.geom.tri_to_face;
    let dst_ptr = tri_uvs.as_mut_ptr() as usize;
    crate::pool::parallel_for(tc, 4096, |beg_t, end_t| {
        let dst = dst_ptr as *mut [f32; N];
        for t in beg_t..end_t {
            let f = tri_to_face.get(t).copied().unwrap_or(u32::MAX) as usize;
            if f >= face_count {
                continue;
            }
            let beg = offsets[f] as usize;
            let end = (offsets[f + 1] as usize).min(flat.len());
            let tb = t * 3;
            if end - beg == 3
                && flat[beg] == tri_indices[tb]
                && flat[beg + 1] == tri_indices[tb + 1]
                && flat[beg + 2] == tri_indices[tb + 2]
            {
                // SAFETY: each `t` writes disjoint slots `tb..tb + 3` within `0..tc * 3`.
                unsafe {
                    std::ptr::copy_nonoverlapping(poly_corner_uvs.as_ptr().add(beg), dst.add(tb), 3);
                }
                continue;
            }
            let mut used_mask = 0u64;
            for c in 0..3 {
                let v = tri_indices[tb + c];
                let mut chosen = None;
                let mut first_match = None;
                for k in beg..end {
                    if flat[k] == v {
                        if first_match.is_none() {
                            first_match = Some(k);
                        }
                        let bit = k - beg;
                        if bit >= 64 || (used_mask & (1u64 << bit)) == 0 {
                            if bit < 64 {
                                used_mask |= 1u64 << bit;
                            }
                            chosen = Some(k);
                            break;
                        }
                    }
                }
                if let Some(k) = chosen.or(first_match) {
                    // SAFETY: each `t` writes disjoint slots `tb + c` within `0..tc * 3`.
                    unsafe {
                        *dst.add(tb + c) = poly_corner_uvs[k];
                    }
                }
            }
        }
    });
    tri_uvs
}

/// Gives every face the slot of its material. A mesh with one slot needs none.
pub(crate) fn attach_face_slots(mesh: &mut Mesh, slots: Vec<u32>) {
    let faces = mesh.topo.as_ref().map_or(mesh.geom.tri_count(), |t| t.face_alive.len());
    if slots.len() == faces && slots.iter().any(|&s| s != 0) {
        mesh.attrs.columns.insert((AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()), AttrColumn::U32(slots));
    }
}

pub(crate) fn attach_polygon_corner_uvs(
    mesh: &mut Mesh,
    vert_count: usize,
    offsets: &[u32],
    flat: &[u32],
    poly_corner_uvs: &[[f32; 2]],
) {
    if poly_corner_uvs.len() != flat.len() || mesh.geom.tri_count() == 0 {
        return;
    }
    let tri_uvs = expand_polygon_corners_to_triangles(mesh, offsets, flat, poly_corner_uvs);
    let mut vert_uvs = vec![[0.0f32; 2]; vert_count];
    let mut seen = vec![false; vert_count];
    for (&vi, &uv) in flat.iter().zip(poly_corner_uvs.iter()) {
        let idx = vi as usize;
        if idx < vert_uvs.len() && !seen[idx] {
            vert_uvs[idx] = uv;
            seen[idx] = true;
        }
    }
    mesh.attrs.columns.insert((AttrDomain::Corner, semantic::UV0.to_string()), AttrColumn::Vec2(tri_uvs));
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(vert_uvs));
}

// ============================================================================
// 4. Autodesk FBX Binary 7.4 / 7.5 (`.fbx` Kaydara Binary) Export & Import!
// ============================================================================

const FBX_BIN_MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \0\x1a\0";

#[derive(Debug, Clone)]
enum FbxProp {
    I32(i32),
    I64(i64),
    F64(f64),
    Str(String),
    ArrF64(Vec<f64>),
    ArrF32(Vec<f32>),
    ArrI32(Vec<i32>),
    ArrI64(Vec<i64>),
    Bool(bool),
    Raw(Vec<u8>),
    Other,
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

/// Reinterprets a slice of plain little-endian numbers as raw bytes without copying.
#[inline]
fn slice_le_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    // SAFETY: `T` is a plain numeric primitive or tightly packed array of primitives with no padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

fn read_le_vec<T: Copy>(raw: &[u8], arr_len: usize, err: &str) -> Result<Vec<T>, String> {
    const { assert!(cfg!(target_endian = "little"), "little-endian target required") };
    let byte_len = arr_len.checked_mul(std::mem::size_of::<T>()).ok_or(err)?;
    if byte_len > raw.len() {
        return Err(err.into());
    }
    let mut v: Vec<T> = Vec::with_capacity(arr_len);
    // SAFETY: `v` has capacity `arr_len`, `raw` has at least `byte_len` bytes, and `T` is a plain little-endian number.
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr().cast::<u8>(), byte_len);
        v.set_len(arr_len);
    }
    Ok(v)
}

fn fbx_write_slice<T: Copy>(out: &mut Vec<u8>, kind: u8, arr: &[T], compress: bool) {
    out.push(kind);
    out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
    let raw = slice_le_bytes(arr);
    let packed = (compress && raw.len() > 64).then(|| crate::image_io::zlib_encode_stored(raw));
    out.extend_from_slice(&u32::from(packed.is_some()).to_le_bytes());
    let bytes = packed.as_deref().unwrap_or(raw);
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn fbx_write_node(out: &mut Vec<u8>, node: &FbxNode, compress_arrays: bool) {
    let hdr_pos = out.len();
    out.extend_from_slice(&[0u8; 12]); // end_offset, num_props, prop_list_len
    let name_b = node.name.as_bytes();
    out.push(name_b.len().min(255) as u8);
    out.extend_from_slice(&name_b[..name_b.len().min(255)]);

    let prop_start = out.len();
    for p in &node.props {
        match p {
            FbxProp::I32(v) => {
                out.push(b'I');
                out.extend_from_slice(&v.to_le_bytes());
            }
            FbxProp::I64(v) => {
                out.push(b'L');
                out.extend_from_slice(&v.to_le_bytes());
            }
            FbxProp::F64(v) => {
                out.push(b'D');
                out.extend_from_slice(&v.to_le_bytes());
            }
            FbxProp::Str(s) => {
                out.push(b'S');
                let sb = s.as_bytes();
                out.extend_from_slice(&(sb.len() as u32).to_le_bytes());
                out.extend_from_slice(sb);
            }
            FbxProp::ArrF64(arr) => fbx_write_slice(out, b'd', arr, compress_arrays),
            FbxProp::ArrF32(arr) => fbx_write_slice(out, b'f', arr, compress_arrays),
            FbxProp::ArrI32(arr) => fbx_write_slice(out, b'i', arr, compress_arrays),
            FbxProp::ArrI64(arr) => fbx_write_slice(out, b'l', arr, compress_arrays),
            FbxProp::Bool(v) => {
                out.push(b'C');
                out.push(u8::from(*v));
            }
            FbxProp::Raw(bytes) => {
                out.push(b'R');
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            FbxProp::Other => {}
        }
    }
    let prop_len = (out.len() - prop_start) as u32;
    if !node.children.is_empty() || node.props.is_empty() {
        for ch in &node.children {
            fbx_write_node(out, ch, compress_arrays);
        }
        out.extend_from_slice(&[0u8; 13]); // v7.4 null sentinel
    }
    let end_off = out.len() as u32;
    out[hdr_pos..hdr_pos + 4].copy_from_slice(&end_off.to_le_bytes());
    let written = node.props.iter().filter(|p| !matches!(p, FbxProp::Other)).count() as u32;
    out[hdr_pos + 4..hdr_pos + 8].copy_from_slice(&written.to_le_bytes());
    out[hdr_pos + 8..hdr_pos + 12].copy_from_slice(&prop_len.to_le_bytes());
}

fn fbx_read_node(b: &[u8], pos: &mut usize, is_64: bool, depth: usize) -> Result<Option<FbxNode>, String> {
    if depth > 64 { return Err("FBX binary nesting depth exceeded".into()); }
    let hdr_sz = if is_64 { 25 } else { 13 };
    if pos.checked_add(hdr_sz).is_none_or(|e| e > b.len()) {
        return Err("truncated FBX binary node header".into());
    }
    let (end_off, num_props, prop_len, name_len) = if is_64 {
        let e = u64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap()) as usize;
        let np = u64::from_le_bytes(b[*pos + 8..*pos + 16].try_into().unwrap()) as usize;
        let pl = u64::from_le_bytes(b[*pos + 16..*pos + 24].try_into().unwrap()) as usize;
        let nl = b[*pos + 24] as usize;
        *pos += 25;
        (e, np, pl, nl)
    } else {
        let e = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap()) as usize;
        let np = u32::from_le_bytes(b[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
        let pl = u32::from_le_bytes(b[*pos + 8..*pos + 12].try_into().unwrap()) as usize;
        let nl = b[*pos + 12] as usize;
        *pos += 13;
        (e, np, pl, nl)
    };
    if end_off == 0 && num_props == 0 && prop_len == 0 && name_len == 0 {
        return Ok(None); // Null sentinel
    }
    if end_off > b.len() || end_off < *pos || pos.checked_add(name_len).is_none_or(|e| e > end_off) {
        return Err("invalid FBX binary node bounds".into());
    }
    let name = String::from_utf8_lossy(&b[*pos..*pos + name_len]).to_string();
    *pos += name_len;
    let props_end = pos.checked_add(prop_len).ok_or("FBX prop_len overflow")?;
    if props_end > end_off { return Err("FBX prop_len exceeds end_offset".into()); }

    let mut props = Vec::with_capacity(num_props.min(1024));
    for _ in 0..num_props {
        if *pos >= props_end { return Err("truncated FBX property".into()); }
        let code = b[*pos];
        *pos += 1;
        let prop = match code {
            b'Y' => { if *pos + 2 > props_end { return Err("truncated Y".into()); } *pos += 2; FbxProp::Other }
            b'C' => { if *pos + 1 > props_end { return Err("truncated C".into()); } *pos += 1; FbxProp::Bool(b[*pos - 1] != 0) }
            b'I' => {
                if *pos + 4 > props_end { return Err("truncated I".into()); }
                let v = i32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
                *pos += 4;
                FbxProp::I32(v)
            }
            b'F' => {
                if *pos + 4 > props_end { return Err("truncated F".into()); }
                let v = f32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap()) as f64;
                *pos += 4;
                FbxProp::F64(v)
            }
            b'D' => {
                if *pos + 8 > props_end { return Err("truncated D".into()); }
                let v = f64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
                *pos += 8;
                FbxProp::F64(v)
            }
            b'L' => {
                if *pos + 8 > props_end { return Err("truncated L".into()); }
                let v = i64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
                *pos += 8;
                FbxProp::I64(v)
            }
            b'S' | b'R' => {
                if *pos + 4 > props_end { return Err("truncated S/R len".into()); }
                let sl = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                if pos.checked_add(sl).is_none_or(|e| e > props_end) { return Err("truncated S/R payload".into()); }
                let prop = if code == b'S' {
                    FbxProp::Str(String::from_utf8_lossy(&b[*pos..*pos + sl]).into_owned())
                } else {
                    FbxProp::Other
                };
                *pos += sl;
                prop
            }
            b'd' | b'f' | b'i' | b'l' | b'b' => {
                if *pos + 12 > props_end { return Err("truncated FBX array header".into()); }
                let arr_len = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap()) as usize;
                let encoding = u32::from_le_bytes(b[*pos + 4..*pos + 8].try_into().unwrap());
                let comp_len = u32::from_le_bytes(b[*pos + 8..*pos + 12].try_into().unwrap()) as usize;
                *pos += 12;
                if pos.checked_add(comp_len).is_none_or(|e| e > props_end) { return Err("truncated FBX array payload".into()); }
                let raw_slice = &b[*pos..*pos + comp_len];
                *pos += comp_len;
                let decoded_owned;
                let raw = if encoding == 1 {
                    let elem_size = match code {
                        b'd' | b'l' => 8usize,
                        b'f' | b'i' => 4usize,
                        _ => 1usize,
                    };
                    // Pre-size zlib output to the declared array byte length, capped against corrupt headers.
                    let max_hint = raw_slice.len().saturating_mul(256).max(65_536);
                    let hint = arr_len.saturating_mul(elem_size).min(max_hint);
                    decoded_owned = crate::image_io::zlib_decode_with_capacity(raw_slice, hint)?;
                    decoded_owned.as_slice()
                } else if encoding == 0 {
                    raw_slice
                } else {
                    return Err(format!("unsupported FBX array encoding {encoding}"));
                };
                match code {
                    b'd' => FbxProp::ArrF64(read_le_vec::<f64>(raw, arr_len, "truncated f64 FBX array")?),
                    b'l' => FbxProp::ArrI64(read_le_vec::<i64>(raw, arr_len, "truncated i64 FBX array")?),
                    b'f' => {
                        let byte_len = arr_len.checked_mul(4).ok_or("truncated f32 FBX array")?;
                        if byte_len > raw.len() { return Err("truncated f32 FBX array".into()); }
                        let mut v = Vec::with_capacity(arr_len);
                        if arr_len >= 16_384 {
                            // SAFETY: `f64` is `Copy` and every index `0..arr_len` is written below.
                            unsafe { v.set_len(arr_len) };
                            let dst = v.as_mut_ptr() as usize;
                            crate::pool::parallel_for(arr_len, 4096, |beg, end| unsafe {
                                let dp = dst as *mut f64;
                                for i in beg..end {
                                    let o = i * 4;
                                    *dp.add(i) = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as f64;
                                }
                            });
                        } else {
                            for chunk in raw[..byte_len].chunks_exact(4) {
                                v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64);
                            }
                        }
                        FbxProp::ArrF64(v)
                    }
                    b'i' => FbxProp::ArrI32(read_le_vec::<i32>(raw, arr_len, "truncated i32 FBX array")?),
                    _ => FbxProp::Other,
                }
            }
            c => return Err(format!("unknown FBX binary property type 0x{c:02X}")),
        };
        props.push(prop);
    }
    *pos = props_end;

    let mut children = Vec::new();
    while *pos < end_off {
        if let Some(ch) = fbx_read_node(b, pos, is_64, depth + 1)? {
            children.push(ch);
        } else {
            break;
        }
    }
    *pos = end_off;
    Ok(Some(FbxNode { name, props, children }))
}

fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_euler_xyz_deg(deg: [f64; 3]) -> [f64; 16] {
    let (rx, ry, rz) = (deg[0].to_radians(), deg[1].to_radians(), deg[2].to_radians());
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let mx = [1.0, 0.0, 0.0, 0.0,  0.0, cx, sx, 0.0,  0.0, -sx, cx, 0.0,  0.0, 0.0, 0.0, 1.0];
    let my = [cy, 0.0, -sy, 0.0,  0.0, 1.0, 0.0, 0.0,  sy, 0.0, cy, 0.0,  0.0, 0.0, 0.0, 1.0];
    let mz = [cz, sz, 0.0, 0.0,  -sz, cz, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0];
    mat4_mul(&mz, &mat4_mul(&my, &mx))
}

fn mat4_translation(t: [f64; 3]) -> [f64; 16] {
    let mut m = mat4_identity();
    m[12..15].copy_from_slice(&t);
    m
}

fn mat4_scale(s: [f64; 3]) -> [f64; 16] {
    let mut m = mat4_identity();
    (m[0], m[5], m[10]) = (s[0], s[1], s[2]);
    m
}

/// Turns by `deg` around the three axes, the first of `order` first.
fn mat4_euler_deg(deg: [f64; 3], order: [usize; 3]) -> [f64; 16] {
    order.iter().fold(mat4_identity(), |m, &axis| {
        let mut one = [0.0; 3];
        one[axis] = deg[axis];
        mat4_mul(&mat4_euler_xyz_deg(one), &m)
    })
}

/// The inverse of a matrix whose last row is `0 0 0 1`.
fn mat4_inverse(m: &[f64; 16]) -> Option<[f64; 16]> {
    let det = mat4_det3(m);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let mut out = mat4_identity();
    for c in 0..3 {
        for r in 0..3 {
            let (a, b) = ((c + 1) % 3, (c + 2) % 3);
            let (d, e) = ((r + 1) % 3, (r + 2) % 3);
            out[c * 4 + r] = (m[d * 4 + a] * m[e * 4 + b] - m[e * 4 + a] * m[d * 4 + b]) / det;
        }
    }
    for r in 0..3 {
        out[12 + r] = -(0..3).map(|c| out[c * 4 + r] * m[12 + c]).sum::<f64>();
    }
    Some(out)
}

/// The local transform of an FBX object: `T Roff Rp Rpre R Rpost⁻¹ Rp⁻¹ Soff Sp S Sp⁻¹`.
#[derive(Clone)]
struct FbxTransform {
    translation: [f64; 3],
    rotation: [f64; 3],
    scaling: [f64; 3],
    pre_rotation: [f64; 3],
    post_rotation: [f64; 3],
    rotation_order: i64,
    /// Whether the rotation uses the order, the pre-rotation and the post-rotation.
    rotation_active: bool,
    rotation_offset: [f64; 3],
    rotation_pivot: [f64; 3],
    scaling_offset: [f64; 3],
    scaling_pivot: [f64; 3],
}

impl Default for FbxTransform {
    fn default() -> Self {
        let zero = [0.0; 3];
        Self {
            translation: zero,
            rotation: zero,
            scaling: [1.0; 3],
            pre_rotation: zero,
            post_rotation: zero,
            rotation_order: 0,
            rotation_active: true,
            rotation_offset: zero,
            rotation_pivot: zero,
            scaling_offset: zero,
            scaling_pivot: zero,
        }
    }
}

impl FbxTransform {
    fn read(&mut self, property: &FbxNode) {
        let Some(FbxProp::Str(name)) = property.props.first() else { return };
        match name.as_str() {
            "RotationOrder" => self.rotation_order = property.props.last().and_then(fbx_number).unwrap_or(0.0) as i64,
            "RotationActive" => self.rotation_active = property.props.last().and_then(fbx_number) != Some(0.0),
            _ => {
                let slot = match name.as_str() {
                    "Lcl Translation" => &mut self.translation,
                    "Lcl Rotation" => &mut self.rotation,
                    "Lcl Scaling" => &mut self.scaling,
                    "PreRotation" => &mut self.pre_rotation,
                    "PostRotation" => &mut self.post_rotation,
                    "RotationOffset" => &mut self.rotation_offset,
                    "RotationPivot" => &mut self.rotation_pivot,
                    "ScalingOffset" => &mut self.scaling_offset,
                    "ScalingPivot" => &mut self.scaling_pivot,
                    _ => return,
                };
                if let Some(value) = fbx_prop_f64_triple(property) {
                    *slot = value;
                }
            }
        }
    }

    fn matrix(&self) -> [f64; 16] {
        let back = |v: [f64; 3]| mat4_translation(v.map(|c| -c));
        let rotation = if self.rotation_active {
            let order = match self.rotation_order {
                1 => [0, 2, 1],
                2 => [1, 2, 0],
                3 => [1, 0, 2],
                4 => [2, 0, 1],
                5 => [2, 1, 0],
                _ => [0, 1, 2],
            };
            let after = mat4_inverse(&mat4_euler_xyz_deg(self.post_rotation)).unwrap_or_else(mat4_identity);
            mat4_mul(&mat4_mul(&mat4_euler_xyz_deg(self.pre_rotation), &mat4_euler_deg(self.rotation, order)), &after)
        } else {
            mat4_euler_xyz_deg(self.rotation)
        };
        let steps = [
            mat4_translation(self.rotation_offset),
            mat4_translation(self.rotation_pivot),
            rotation,
            back(self.rotation_pivot),
            mat4_translation(self.scaling_offset),
            mat4_translation(self.scaling_pivot),
            mat4_scale(self.scaling),
            back(self.scaling_pivot),
        ];
        steps.iter().fold(mat4_translation(self.translation), |m, step| mat4_mul(&m, step))
    }
}

fn mat4_point(m: &[f64; 16], p: [f64; 3]) -> [f32; 3] {
    [
        (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) as f32,
        (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) as f32,
        (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) as f32,
    ]
}

fn mat4_det3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[9] * m[6])
        - m[4] * (m[1] * m[10] - m[9] * m[2])
        + m[8] * (m[1] * m[6] - m[5] * m[2])
}

fn fbx_number(prop: &FbxProp) -> Option<f64> {
    match *prop {
        FbxProp::F64(v) => Some(v),
        FbxProp::I32(v) => Some(f64::from(v)),
        FbxProp::I64(v) => Some(v as f64),
        FbxProp::Bool(v) => Some(f64::from(u8::from(v))),
        _ => None,
    }
}

/// The last three values of a property.
fn fbx_prop_f64_triple(pn: &FbxNode) -> Option<[f64; 3]> {
    let values: Vec<f64> = pn.props.iter().filter_map(fbx_number).collect();
    values.last_chunk().copied()
}

/// Borrowed or converted float array from an FBX node (zero-copy for binary `ArrF64`).
fn fbx_floats_cow(node: &FbxNode) -> Option<std::borrow::Cow<'_, [f64]>> {
    use std::borrow::Cow;
    match node.props.first()? {
        FbxProp::ArrF64(a) => Some(Cow::Borrowed(a.as_slice())),
        FbxProp::ArrF32(a) => Some(Cow::Owned(a.iter().map(|&v| f64::from(v)).collect())),
        FbxProp::ArrI64(a) => Some(Cow::Owned(a.iter().map(|&v| v as f64).collect())),
        FbxProp::ArrI32(a) => Some(Cow::Owned(a.iter().map(|&v| f64::from(v)).collect())),
        _ => None,
    }
}

/// Borrowed or converted integer array from an FBX node (zero-copy for binary `ArrI32`).
fn fbx_integers_cow(node: &FbxNode) -> Option<std::borrow::Cow<'_, [i32]>> {
    use std::borrow::Cow;
    match node.props.first()? {
        FbxProp::ArrI32(a) => Some(Cow::Borrowed(a.as_slice())),
        FbxProp::ArrF64(a) => Some(Cow::Owned(a.iter().map(|&v| v as i32).collect())),
        _ => None,
    }
}

/// The numbers of an array. Text files do not say whether they are whole.
fn fbx_floats(node: &FbxNode) -> Option<Vec<f64>> {
    fbx_floats_cow(node).map(std::borrow::Cow::into_owned)
}

fn fbx_integers(node: &FbxNode) -> Option<Vec<i32>> {
    fbx_integers_cow(node).map(std::borrow::Cow::into_owned)
}

fn fbx_node_id(n: &FbxNode) -> i64 {
    match n.props.first() {
        Some(FbxProp::I64(id)) => *id,
        Some(FbxProp::I32(id)) => *id as i64,
        _ => 0,
    }
}

fn fbx_clean_name(n: &FbxNode, fallback: &str) -> String {
    n.props
        .get(1)
        .and_then(|p| if let FbxProp::Str(s) = p { Some(s.split('\0').next().unwrap_or(fallback).to_string()) } else { None })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

/// Imports a **Kaydara FBX Binary 7.4 / 7.5+ (`.fbx`)** file (uncompressed & zlib-compressed arrays!)
/// into `SceneAsset`: supports multi-mesh `Geometry`, full `Model` transform hierarchy + `GlobalSettings`
/// `UpAxis` conversion, corner-accurate `LayerElementUV` (`ByPolygonVertex`/`ByControlPoint` × `Direct`/`IndexToDirect`),
/// multi-slot `Material` / `LayerElementMaterial` (`MATERIAL_SLOT`), `Connections` `LimbNode` `Skeleton`
/// hierarchy, and `Deformer`/`Cluster` skin weights (`SKIN_INDICES4` + `SKIN_WEIGHTS4`).
pub fn import_fbx_binary(bytes: &[u8]) -> Result<SceneAsset, String> {
    if bytes.len() < 27 || &bytes[0..23] != FBX_BIN_MAGIC {
        return Err("invalid FBX binary magic header".into());
    }
    let version = u32::from_le_bytes(bytes[23..27].try_into().unwrap());
    let is_64 = version >= 7500;
    let mut pos = 27usize;
    let mut roots = Vec::new();
    while pos < bytes.len() {
        let Some(node) = fbx_read_node(bytes, &mut pos, is_64, 0)? else { break; };
        roots.push(node);
    }
    import_fbx_nodes(&roots)
}

/// Imports a text FBX file, see [`import_fbx_binary`].
pub fn import_fbx_ascii(src: &str) -> Result<SceneAsset, String> {
    import_fbx_nodes(&fbx_text::read(src)?)
}

/// What a `Culling` says when an object shows only the fronts of its faces.
const FBX_HIDES_BACKS: &str = "CullingOnCCW";

/// The scene that the nodes of a binary or a text file describe.
fn import_fbx_nodes(roots: &[FbxNode]) -> Result<SceneAsset, String> {
    // 1. Read GlobalSettings: UpAxis (2 = Z-up -> convert to Y-up via Rx(-90°)) and UnitScaleFactor, the size of a unit in
    //    centimeters. Files without any settings, as ditto3D used to write them, are in meters.
    let mut up_axis = 1i32;
    let mut unit = None;
    let settings = roots.iter().find(|n| n.name == "GlobalSettings");
    if let Some(gs) = settings {
        if let Some(p70) = gs.children.iter().find(|n| n.name == "Properties70") {
            for pn in &p70.children {
                let value = pn.props.last().and_then(fbx_number);
                match pn.props.first() {
                    Some(FbxProp::Str(s)) if s == "UpAxis" => up_axis = value.map_or(up_axis, |v| v as i32),
                    Some(FbxProp::Str(s)) if s == "UnitScaleFactor" => unit = value.filter(|v| *v > 0.0),
                    _ => {}
                }
            }
        }
    }
    let meters = if settings.is_some() { unit.unwrap_or(1.0) / 100.0 } else { 1.0 };
    let turn = if up_axis == 2 { mat4_euler_xyz_deg([-90.0, 0.0, 0.0]) } else { mat4_identity() };
    let axis_fix = mat4_mul(&mat4_scale([meters; 3]), &turn);

    // 2. Parse Connections ("OO", child_id, parent_id).
    let mut child_to_parents: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let mut parent_to_children: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    if let Some(conns) = roots.iter().find(|n| n.name == "Connections") {
        for c in &conns.children {
            if c.name == "C" && c.props.len() >= 3 {
                let is_oo = matches!(c.props.first(), Some(FbxProp::Str(s)) if s == "OO");
                if !is_oo { continue; }
                let cid = match c.props[1] { FbxProp::I64(v) => v, FbxProp::I32(v) => v as i64, _ => continue };
                let pid = match c.props[2] { FbxProp::I64(v) => v, FbxProp::I32(v) => v as i64, _ => continue };
                child_to_parents.entry(cid).or_default().push(pid);
                parent_to_children.entry(pid).or_default().push(cid);
            }
        }
    }

    // 3. Index Objects: Models, Geometries, Materials, Skins, Clusters.
    #[derive(Clone)]
    struct FbxModelInfo {
        name: String,
        kind: String,
        local: FbxTransform,
        geom_mat: [f64; 16],
        hides_backs: bool,
    }
    struct FbxClusterInfo<'a> {
        id: i64,
        indexes: std::borrow::Cow<'a, [i32]>,
        weights: std::borrow::Cow<'a, [f64]>,
        transform_link: Option<[f64; 16]>,
    }

    let mut models: BTreeMap<i64, FbxModelInfo> = BTreeMap::new();
    let mut model_order: Vec<i64> = Vec::new();
    let mut geometries: Vec<&FbxNode> = Vec::new();
    let mut material_id_to_slot: BTreeMap<i64, usize> = BTreeMap::new();
    let mut material_names: Vec<String> = Vec::new();
    let mut looks: Vec<Option<ImportedMaterial>> = Vec::new();
    let template = imported_materials::fbx_template(roots);
    let mut skin_ids: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    let mut clusters: BTreeMap<i64, FbxClusterInfo<'_>> = BTreeMap::new();

    if let Some(objs) = roots.iter().find(|n| n.name == "Objects") {
        for ch in &objs.children {
            match ch.name.as_str() {
                "Geometry" => {
                    geometries.push(ch);
                }
                "Material" => {
                    let id = fbx_node_id(ch);
                    let mname = fbx_clean_name(ch, "Material");
                    let slot = material_names.len();
                    material_names.push(mname);
                    looks.push(Some(imported_materials::of_fbx(ch, template)));
                    if id != 0 { material_id_to_slot.insert(id, slot); }
                }
                "Model" => {
                    let id = fbx_node_id(ch);
                    let mname = fbx_clean_name(ch, "Model");
                    let kind = ch.props.get(2)
                        .and_then(|p| if let FbxProp::Str(s) = p { Some(s.clone()) } else { None })
                        .unwrap_or_default();
                    let mut local = FbxTransform::default();
                    let (mut geo_t, mut geo_r, mut geo_s) = ([0.0; 3], [0.0; 3], [1.0; 3]);
                    if let Some(p70) = ch.children.iter().find(|n| n.name == "Properties70") {
                        for pn in &p70.children {
                            local.read(pn);
                            let (Some(FbxProp::Str(name)), Some(value)) = (pn.props.first(), fbx_prop_f64_triple(pn)) else { continue };
                            match name.as_str() {
                                "GeometricTranslation" => geo_t = value,
                                "GeometricRotation" => geo_r = value,
                                "GeometricScaling" => geo_s = value,
                                _ => {}
                            }
                        }
                    }
                    let info = FbxModelInfo {
                        name: mname,
                        kind,
                        local,
                        geom_mat: FbxTransform { translation: geo_t, rotation: geo_r, scaling: geo_s, ..Default::default() }.matrix(),
                        hides_backs: ch.children.iter().any(|n| {
                            n.name == "Culling" && matches!(n.props.first(), Some(FbxProp::Str(culling)) if culling == FBX_HIDES_BACKS)
                        }),
                    };
                    models.insert(id, info);
                    model_order.push(id);
                }
                "Deformer" => {
                    let id = fbx_node_id(ch);
                    let kind = ch.props.get(2)
                        .and_then(|p| if let FbxProp::Str(s) = p { Some(s.as_str()) } else { None })
                        .unwrap_or("");
                    if kind == "Skin" {
                        skin_ids.insert(id);
                    } else if kind == "Cluster" {
                        let mut indexes = std::borrow::Cow::Borrowed(&[][..]);
                        let mut weights = std::borrow::Cow::Borrowed(&[][..]);
                        let mut transform_link = None;
                        for dc in &ch.children {
                            match dc.name.as_str() {
                                "Indexes" => indexes = fbx_integers_cow(dc).unwrap_or(std::borrow::Cow::Borrowed(&[])),
                                "Weights" => weights = fbx_floats_cow(dc).unwrap_or(std::borrow::Cow::Borrowed(&[])),
                                "TransformLink" => if let Some(a) = fbx_floats_cow(dc) {
                                    if a.len() == 16 {
                                        let mut m = [0.0f64; 16];
                                        m.copy_from_slice(&a);
                                        transform_link = Some(m);
                                    }
                                },
                                _ => {}
                            }
                        }
                        clusters.insert(id, FbxClusterInfo { id, indexes, weights, transform_link });
                    }
                }
                _ => {}
            }
        }
    }

    fn compute_model_world(
        id: i64,
        models: &BTreeMap<i64, FbxModelInfo>,
        child_to_parents: &BTreeMap<i64, Vec<i64>>,
        cache: &mut BTreeMap<i64, [f64; 16]>,
        depth: usize,
    ) -> [f64; 16] {
        if let Some(&m) = cache.get(&id) { return m; }
        if depth > 64 { return mat4_identity(); }
        let Some(info) = models.get(&id) else { return mat4_identity(); };
        let parent_m = child_to_parents
            .get(&id)
            .and_then(|ps| ps.iter().copied().find(|pid| models.contains_key(pid)))
            .map(|pid| compute_model_world(pid, models, child_to_parents, cache, depth + 1))
            .unwrap_or_else(mat4_identity);
        let w = mat4_mul(&parent_m, &info.local.matrix());
        cache.insert(id, w);
        w
    }

    let mut world_cache: BTreeMap<i64, [f64; 16]> = BTreeMap::new();

    // 4. Build merged multi-mesh geometry, corner UVs, vertex UVs, and per-face Material IDs!
    let mut all_verts: Vec<[f32; 3]> = Vec::new();
    let mut offsets: Vec<u32> = vec![0u32];
    let mut flat: Vec<u32> = Vec::new();
    let mut corner_uvs: Vec<[f32; 2]> = Vec::new();
    let mut has_any_uv = false;
    // Zeros for corners without a normal.
    let mut corner_normals: Vec<[f32; 3]> = Vec::new();
    let mut has_any_normal = false;
    let mut face_mat_ids: Vec<u32> = Vec::new();
    let mut geom_vert_base: BTreeMap<i64, Vec<(usize, usize)>> = BTreeMap::new();
    let mut parts: Vec<ImportedPart> = Vec::new();
    let mut parts_hide_backs: Vec<bool> = Vec::new();

    // Where the vertices of each geometry are, once for every object that shows it.
    for gnode in &geometries {
        let gid = fbx_node_id(gnode);
        let mut raw_verts: std::borrow::Cow<'_, [f64]> = std::borrow::Cow::Borrowed(&[]);
        let mut pvi: std::borrow::Cow<'_, [i32]> = std::borrow::Cow::Borrowed(&[]);
        let mut uvs: Option<FbxLayer<2>> = None;
        let mut normals: Option<FbxLayer<3>> = None;
        let mut mat_indices: std::borrow::Cow<'_, [i32]> = std::borrow::Cow::Borrowed(&[]);
        let mut mat_mapping = String::new();

        for gch in &gnode.children {
            match gch.name.as_str() {
                "Vertices" => {
                    if let Some(a) = fbx_floats_cow(gch) {
                        raw_verts = a;
                    }
                }
                "PolygonVertexIndex" => {
                    if let Some(a) = fbx_integers_cow(gch) {
                        pvi = a;
                    }
                }
                "LayerElementUV" => {
                    let found = FbxLayer::read(gch, "UV", "UVIndex");
                    uvs = [uvs, found].into_iter().flatten().min_by_key(|l| l.layer);
                }
                "LayerElementNormal" => {
                    let found = FbxLayer::read(gch, "Normals", "NormalsIndex");
                    normals = [normals, found].into_iter().flatten().min_by_key(|l| l.layer);
                }
                "LayerElementMaterial" if mat_indices.is_empty() => {
                    for sc in &gch.children {
                        match sc.name.as_str() {
                            "MappingInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { mat_mapping = s.clone(); },
                            "Materials" => if let Some(a) = fbx_integers_cow(sc) { mat_indices = a; },
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        let raw_vert_count = raw_verts.len() / 3;
        if raw_vert_count == 0 || pvi.is_empty() {
            continue;
        }

        let owners: Vec<i64> =
            child_to_parents.get(&gid).into_iter().flatten().copied().filter(|pid| models.contains_key(pid)).collect();
        let owners = if owners.is_empty() { vec![None] } else { owners.into_iter().map(Some).collect() };
        for owner_model_id in owners {
            let xform = if let Some(mid) = owner_model_id {
                let wm = compute_model_world(mid, &models, &child_to_parents, &mut world_cache, 0);
                let gm = models[&mid].geom_mat;
                mat4_mul(&axis_fix, &mat4_mul(&wm, &gm))
            } else {
                axis_fix
            };
            let nmat = gltf_read::NormalMat::from_mat4(&xform);
            let model_mats: Vec<i32> = owner_model_id
                .and_then(|mid| parent_to_children.get(&mid))
                .map(|ch_ids| {
                    ch_ids
                        .iter()
                        .filter_map(|cid| material_id_to_slot.get(cid).map(|&s| s as i32))
                        .collect()
                })
                .unwrap_or_default();

            let v_base = all_verts.len();
            let first_face = face_mat_ids.len();
            all_verts.reserve(raw_vert_count);
            let dst_ptr = unsafe { all_verts.as_mut_ptr().add(v_base) } as usize;
            let src_floats: &[f64] = &raw_verts;
            crate::pool::parallel_for(raw_vert_count, 4096, |beg, end| unsafe {
                let dst = dst_ptr as *mut [f32; 3];
                for i in beg..end {
                    let off = i * 3;
                    dst.add(i).write(mat4_point(&xform, [src_floats[off], src_floats[off + 1], src_floats[off + 2]]));
                }
            });
            // SAFETY: `parallel_for` wrote every element in `v_base..v_base + raw_vert_count`.
            unsafe { all_verts.set_len(v_base + raw_vert_count) };
            geom_vert_base.entry(gid).or_default().push((v_base, raw_vert_count));

            let flip_winding = mat4_det3(&xform) < 0.0;
            let max_local = raw_vert_count as u32;
            let est_polys = pvi.len() / 3;
            flat.reserve(pvi.len());
            offsets.reserve(est_polys);
            face_mat_ids.reserve(est_polys);
            if uvs.is_some() && !has_any_uv {
                has_any_uv = true;
                corner_uvs.resize(flat.len(), [0.0; 2]);
            }
            if has_any_uv {
                corner_uvs.reserve(pvi.len());
            }
            if normals.is_some() && !has_any_normal {
                has_any_normal = true;
                corner_normals.resize(flat.len(), [0.0; 3]);
            }
            if has_any_normal {
                corner_normals.reserve(pvi.len());
            }
            let mut poly: Vec<u32> = Vec::with_capacity(8);
            let mut poly_uvs: Vec<[f32; 2]> = Vec::with_capacity(8);
            let mut poly_normals: Vec<[f32; 3]> = Vec::with_capacity(8);
            let mut local_poly_idx = 0usize;
            let all_same_mat = mat_mapping == "AllSame";
            let all_same_slot = if all_same_mat { mat_indices.first().copied().unwrap_or(0) } else { 0 };

            for (pv_i, &iv) in pvi.iter().enumerate() {
                let is_end = iv < 0;
                let local_vi = if is_end { (!iv) as u32 } else { iv as u32 };
                let corner = FbxCorner { at: pv_i, vertex: local_vi, polygon: local_poly_idx };

                poly.push(local_vi);
                if has_any_uv {
                    poly_uvs.push(uvs.as_ref().and_then(|uvs| uvs.at(&corner, raw_vert_count, pvi.len())).unwrap_or_default());
                }
                if has_any_normal {
                    let normal = normals.as_ref().and_then(|normals| normals.at(&corner, raw_vert_count, pvi.len()));
                    poly_normals.push(normal.map_or([0.0; 3], |n| nmat.apply(n)));
                }

                if is_end {
                    if poly.len() >= 3 && poly.iter().all(|&vi| vi < max_local) {
                        if flip_winding {
                            poly.reverse();
                            if has_any_uv {
                                poly_uvs.reverse();
                            }
                            if has_any_normal {
                                poly_normals.reverse();
                            }
                        }
                        for &vi in &poly {
                            flat.push((v_base as u32) + vi);
                        }
                        if has_any_uv {
                            corner_uvs.extend_from_slice(&poly_uvs);
                        }
                        if has_any_normal {
                            corner_normals.extend_from_slice(&poly_normals);
                        }
                        offsets.push(flat.len() as u32);

                        let local_slot = if all_same_mat {
                            all_same_slot
                        } else {
                            mat_indices.get(local_poly_idx).copied().unwrap_or(0)
                        };
                        let global_slot = model_mats
                            .get(local_slot.max(0) as usize)
                            .copied()
                            .unwrap_or(local_slot.max(0));
                        face_mat_ids.push(global_slot.max(0) as u32);
                    }
                    poly.clear();
                    poly_uvs.clear();
                    poly_normals.clear();
                    local_poly_idx += 1;
                }
            }
            parts.push(ImportedPart {
                name: owner_model_id.map_or_else(|| "Mesh".to_string(), |id| models[&id].name.clone()),
                vertices: v_base..all_verts.len(),
                faces: first_face..face_mat_ids.len(),
            });
            parts_hide_backs.push(owner_model_id.is_some_and(|id| models[&id].hides_backs));
        }
    }

    if all_verts.is_empty() {
        return Err("there is no mesh in the file".into());
    }
    let name = model_order.iter().filter_map(|id| models.get(id)).find(|m| m.kind == "Mesh").map_or("Mesh", |m| &m.name);
    let mut mesh = Mesh::from_polygons(name, &all_verts, &offsets, &flat);
    if has_any_uv && corner_uvs.len() == flat.len() {
        attach_polygon_corner_uvs(&mut mesh, all_verts.len(), &offsets, &flat, &corner_uvs);
    }
    if has_any_normal && corner_normals.len() == flat.len() {
        let normals = expand_polygon_corners_to_triangles(&mesh, &offsets, &flat, &corner_normals);
        crate::own_normals::keep_imported(&mut mesh, &normals);
    }
    mesh.hidden_backs = parts::hidden_backs(&parts, &parts_hide_backs, &face_mat_ids);
    if !face_mat_ids.is_empty() && face_mat_ids.len() == mesh.topo.as_ref().map_or(0, |t| t.face_alive.len()) {
        mesh.attrs.columns.insert((AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()), AttrColumn::U32(face_mat_ids));
    }

    // 5. Build real Skeleton hierarchy from LimbNode models + Connections!
    let mut skel = Skeleton::new("Skeleton");
    let limb_ids: Vec<i64> = model_order
        .iter()
        .copied()
        .filter(|id| models.get(id).is_some_and(|m| m.kind == "LimbNode"))
        .collect();
    if !limb_ids.is_empty() {
        let mut bone_bind_world: BTreeMap<i64, [f64; 16]> = BTreeMap::new();
        for cl in clusters.values() {
            if let Some(tl) = cl.transform_link {
                if let Some(ch_ids) = parent_to_children.get(&cl.id) {
                    for &cid in ch_ids {
                        if models.get(&cid).is_some_and(|m| m.kind == "LimbNode") {
                            bone_bind_world.entry(cid).or_insert(tl);
                        }
                    }
                }
            }
        }
        let limb_set: std::collections::BTreeSet<i64> = limb_ids.iter().copied().collect();
        let mut bone_id_map: BTreeMap<i64, u16> = BTreeMap::new();
        let mut head_by_id: BTreeMap<i64, [f32; 3]> = BTreeMap::new();
        let mut place_by_id: BTreeMap<i64, [f64; 16]> = BTreeMap::new();
        for &lid in &limb_ids {
            let m = bone_bind_world.get(&lid).copied().unwrap_or_else(|| {
                compute_model_world(lid, &models, &child_to_parents, &mut world_cache, 0)
            });
            let w = mat4_mul(&axis_fix, &m);
            head_by_id.insert(lid, [w[12] as f32, w[13] as f32, w[14] as f32]);
            place_by_id.insert(lid, w);
        }

        let mut remaining = limb_ids.clone();
        let mut guard = remaining.len() + 2;
        while !remaining.is_empty() && guard > 0 {
            guard -= 1;
            let mut next_rem = Vec::new();
            for lid in remaining {
                let parent_limb = child_to_parents
                    .get(&lid)
                    .and_then(|ps| ps.iter().copied().find(|pid| limb_set.contains(pid)));
                if let Some(pl) = parent_limb {
                    if !bone_id_map.contains_key(&pl) && guard > 1 {
                        next_rem.push(lid);
                        continue;
                    }
                }
                let parent_idx = parent_limb.and_then(|pl| bone_id_map.get(&pl).copied());
                let head = head_by_id[&lid];
                let tail = parent_to_children
                    .get(&lid)
                    .and_then(|chs| chs.iter().copied().find(|c| limb_set.contains(c)))
                    .and_then(|c| head_by_id.get(&c).copied())
                    .filter(|t| {
                        let d2 = (t[0] - head[0]).powi(2) + (t[1] - head[1]).powi(2) + (t[2] - head[2]).powi(2);
                        d2 > 1e-6
                    })
                    .unwrap_or_else(|| end_of_last_bone(&skel, parent_idx, head));
                let bidx = skel.add_bone(&models[&lid].name, parent_idx, head, tail, 0.0);
                bone_id_map.insert(lid, bidx);
            }
            remaining = next_rem;
        }

        // A bone moves with all objects between it and the bone that it hangs on.
        let holder = |id: i64| child_to_parents.get(&id).and_then(|ps| ps.iter().copied().find(|p| models.contains_key(p)));
        let file_bones: Vec<fbx_clips::FileBone> = bone_id_map
            .iter()
            .filter_map(|(&lid, &bone)| {
                let hangs_on = |id: &i64| skel.bones[usize::from(bone)].parent.is_some_and(|p| bone_id_map.get(id) == Some(&p));
                let mut way: Vec<i64> = std::iter::successors(Some(lid), |&id| holder(id)).take(models.len()).take_while(|id| !hangs_on(id)).collect();
                let above = way.last().and_then(|&top| holder(top)).and_then(|id| place_by_id.get(&id)).unwrap_or(&axis_fix);
                way.reverse();
                Some(fbx_clips::FileBone { way, place: clip_keys::BonePlace::new(&skel, bone, above, &place_by_id[&lid])? })
            })
            .collect();
        let transforms = models.iter().map(|(&id, model)| (id, &model.local)).collect();
        skel.actions = fbx_clips::read(roots, &transforms, &file_bones).into_iter().map(Arc::new).collect();

        // 6. Populate real Deformer/Cluster skin weights -> SparseWeightTable -> GPU Top-4!
        let mut sw = crate::rigging::SparseWeightTable::new(all_verts.len());
        let mut any_weights = false;
        for cl in clusters.values() {
            if cl.indexes.is_empty() || cl.weights.is_empty() { continue; }
            let Some(bone_id) = parent_to_children
                .get(&cl.id)
                .and_then(|chs| chs.iter().find_map(|c| bone_id_map.get(c).copied()))
            else { continue; };
            let ranges = child_to_parents
                .get(&cl.id)
                .and_then(|ps| ps.iter().copied().find(|p| skin_ids.contains(p)))
                .and_then(|sid| child_to_parents.get(&sid))
                .and_then(|ps| ps.iter().find_map(|gid| geom_vert_base.get(gid).cloned()))
                .unwrap_or_else(|| vec![(0, all_verts.len())]);
            let n = cl.indexes.len().min(cl.weights.len());
            for (first, count) in ranges {
                for k in 0..n {
                    let vi = cl.indexes[k];
                    let w = cl.weights[k] as f32;
                    if vi >= 0 && (vi as usize) < count && w.is_finite() && w > 1e-6 {
                        let gv = first + (vi as usize);
                        let prev = sw.get_weight(gv, bone_id);
                        sw.set_weight(gv, bone_id, (prev + w).min(1.0));
                        any_weights = true;
                    }
                }
            }
        }
        if any_weights {
            sw.normalize_all();
            sw.bake_to_gpu_top4(&mut mesh.attrs);
        }
    }

    mesh.material_names = material_names.clone();
    mesh.imported_materials = ImportedMaterials { slots: looks, ..Default::default() };
    let skeleton = if skel.bones.is_empty() { None } else { Some(skel) };
    bind_as_read(&mut mesh);
    parts::note_parts(&mut mesh, parts);
    Ok(SceneAsset { mesh, skeleton, material_names, pbr_textures: None })
}

/// Where a bone ends that no other bone hangs on. A file of joints doesn't say, so the bone goes on in the direction
/// from the bone it hangs on, and is as long as that one.
fn end_of_last_bone(skeleton: &Skeleton, parent: Option<u16>, head: [f32; 3]) -> [f32; 3] {
    let Some(above) = parent.and_then(|p| skeleton.bones.get(usize::from(p))) else {
        return [head[0], head[1] + 0.25, head[2]];
    };
    let length = |v: [f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let along = |to: [f32; 3]| std::array::from_fn::<f32, 3, _>(|k| to[k] - above.head[k]);
    let whole = along(above.tail);
    let way = if length(along(head)) > 1e-5 { along(head) } else { whole };
    let scale = length(whole) / length(way).max(1e-9);
    std::array::from_fn(|k| head[k] + way[k] * scale)
}

/// Auto-detects **Binary FBX 7.4/7.5+** vs **ASCII FBX** and imports into `SceneAsset`!
pub fn import_fbx_auto(bytes: &[u8]) -> Result<SceneAsset, String> {
    if bytes.len() >= 23 && &bytes[0..23] == FBX_BIN_MAGIC {
        import_fbx_binary(bytes)
    } else {
        import_fbx_ascii(&String::from_utf8_lossy(bytes))
    }
}

// ============================================================================
// 5. Academy Software Foundation MaterialX v1.39 OpenPBR Surface v1.0 (`.mtlx`)
// ============================================================================

/// Typed OpenPBR Surface v1.0 material descriptor for MaterialX (`.mtlx`) interchange.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenPbrMaterialDesc {
    pub name: String,
    pub base_weight: f32,
    pub base_color: [f32; 3],
    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    pub specular_weight: f32,
    pub specular_color: [f32; 3],
    pub specular_roughness: f32,
    pub specular_ior: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    pub fuzz_weight: f32,
    pub fuzz_roughness: f32,
    pub fuzz_color: [f32; 3],
    pub subsurface_weight: f32,
    pub subsurface_color: [f32; 3],
    pub emission_luminance: f32,
    pub emission_color: [f32; 3],
    pub geometry_opacity: f32,
}

impl Default for OpenPbrMaterialDesc {
    fn default() -> Self {
        Self {
            name: "OpenPBR_Material".to_string(),
            base_weight: 1.0,
            base_color: [0.8, 0.8, 0.8],
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            specular_roughness: 0.3,
            specular_ior: 1.5,
            coat_weight: 0.0,
            coat_roughness: 0.1,
            coat_ior: 1.5,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_roughness: 0.5,
            fuzz_color: [1.0, 1.0, 1.0],
            subsurface_weight: 0.0,
            subsurface_color: [0.8, 0.8, 0.8],
            emission_luminance: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            geometry_opacity: 1.0,
        }
    }
}

impl OpenPbrMaterialDesc {
    /// Summarizes a composited `PbrTextureSet` (plus OpenPBR custom channels) into an `OpenPbrMaterialDesc`.
    pub fn from_pbr_set(name: impl Into<String>, set: &PbrTextureSet) -> Self {
        let mean_rgb = |tex: &Tex2D, fallback: [f32; 3]| -> [f32; 3] {
            if tex.data.is_empty() {
                return fallback;
            }
            let mut acc = [0.0f64; 3];
            for p in &tex.data {
                acc[0] += p[0] as f64;
                acc[1] += p[1] as f64;
                acc[2] += p[2] as f64;
            }
            let inv = 1.0 / tex.data.len() as f64;
            [(acc[0] * inv) as f32, (acc[1] * inv) as f32, (acc[2] * inv) as f32]
        };
        let mean_scalar = |tex: &Tex2D, ch: usize, fallback: f32| -> f32 {
            if tex.data.is_empty() {
                return fallback;
            }
            let sum: f64 = tex.data.iter().map(|p| p[ch] as f64).sum();
            (sum / tex.data.len() as f64) as f32
        };
        let custom_scalar = |names: &[&str], fallback: f32| -> f32 {
            set.custom
                .iter()
                .find(|(k, _)| {
                    let kl = k.to_ascii_lowercase();
                    names.iter().any(|&n| kl == n)
                })
                .map_or(fallback, |(_, t)| mean_scalar(t, 0, fallback))
        };
        let bc = mean_rgb(&set.base_color, [0.5, 0.5, 0.5]);
        let em = mean_rgb(&set.emissive, [0.0, 0.0, 0.0]);
        let em_lum = em[0].max(em[1]).max(em[2]);
        let em_col = if em_lum > 1e-5 { [em[0] / em_lum, em[1] / em_lum, em[2] / em_lum] } else { [1.0, 1.0, 1.0] };
        let rough = mean_scalar(&set.roughness, 0, 0.48);
        let opacity = custom_scalar(&["opacity"], mean_scalar(&set.base_color, 3, 1.0));
        Self {
            name: name.into(),
            base_weight: 1.0,
            base_color: bc,
            base_metalness: mean_scalar(&set.metallic, 0, 0.0).clamp(0.0, 1.0),
            // No painted map drives it, so it stays at OpenPBR's default, which is also what the viewport shows.
            base_diffuse_roughness: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            specular_roughness: rough.clamp(0.0, 1.0),
            specular_ior: 1.5,
            coat_weight: custom_scalar(&["coat", "clearcoat"], 0.0).clamp(0.0, 1.0),
            coat_roughness: custom_scalar(&["coat_roughness", "coat roughness", "clearcoat_roughness"], 0.1).clamp(0.0, 1.0),
            coat_ior: 1.5,
            coat_darkening: 1.0,
            fuzz_weight: custom_scalar(&["sheen", "fuzz"], 0.0).clamp(0.0, 1.0),
            fuzz_roughness: 0.5,
            fuzz_color: [1.0, 1.0, 1.0],
            subsurface_weight: custom_scalar(&["subsurface"], 0.0).clamp(0.0, 1.0),
            subsurface_color: bc,
            emission_luminance: em_lum.max(0.0),
            emission_color: em_col,
            geometry_opacity: opacity.clamp(0.0, 1.0),
        }
    }
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

/// Exports an `OpenPbrMaterialDesc` as a standard MaterialX v1.39 `<open_pbr_surface>` (`.mtlx`) XML document.
pub fn export_openpbr_materialx(desc: &OpenPbrMaterialDesc) -> String {
    let safe_name = xml_escape_attr(&desc.name.replace(' ', "_"));
    let shader_name = format!("SR_{safe_name}");
    format!(
        "<?xml version=\"1.0\"?>\n\
<materialx version=\"1.39\">\n\
  <open_pbr_surface name=\"{shader_name}\" type=\"surfaceshader\">\n\
    <input name=\"base_weight\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"base_color\" type=\"color3\" value=\"{:.6}, {:.6}, {:.6}\" />\n\
    <input name=\"base_metalness\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"base_diffuse_roughness\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"specular_weight\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"specular_color\" type=\"color3\" value=\"{:.6}, {:.6}, {:.6}\" />\n\
    <input name=\"specular_roughness\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"specular_ior\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"coat_weight\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"coat_roughness\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"coat_ior\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"coat_darkening\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"fuzz_weight\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"fuzz_roughness\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"fuzz_color\" type=\"color3\" value=\"{:.6}, {:.6}, {:.6}\" />\n\
    <input name=\"subsurface_weight\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"subsurface_color\" type=\"color3\" value=\"{:.6}, {:.6}, {:.6}\" />\n\
    <input name=\"emission_luminance\" type=\"float\" value=\"{:.6}\" />\n\
    <input name=\"emission_color\" type=\"color3\" value=\"{:.6}, {:.6}, {:.6}\" />\n\
    <input name=\"geometry_opacity\" type=\"float\" value=\"{:.6}\" />\n\
  </open_pbr_surface>\n\
  <surfacematerial name=\"{safe_name}\" type=\"material\">\n\
    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"{shader_name}\" />\n\
  </surfacematerial>\n\
</materialx>\n",
        desc.base_weight,
        desc.base_color[0], desc.base_color[1], desc.base_color[2],
        desc.base_metalness,
        desc.base_diffuse_roughness,
        desc.specular_weight,
        desc.specular_color[0], desc.specular_color[1], desc.specular_color[2],
        desc.specular_roughness,
        desc.specular_ior,
        desc.coat_weight,
        desc.coat_roughness,
        desc.coat_ior,
        desc.coat_darkening,
        desc.fuzz_weight,
        desc.fuzz_roughness,
        desc.fuzz_color[0], desc.fuzz_color[1], desc.fuzz_color[2],
        desc.subsurface_weight,
        desc.subsurface_color[0], desc.subsurface_color[1], desc.subsurface_color[2],
        desc.emission_luminance,
        desc.emission_color[0], desc.emission_color[1], desc.emission_color[2],
        desc.geometry_opacity,
    )
}

/// Imports a MaterialX v1.39 `<open_pbr_surface>` (`.mtlx`) document into `OpenPbrMaterialDesc`.
pub fn import_openpbr_materialx(xml: &str) -> Result<OpenPbrMaterialDesc, String> {
    let start = xml
        .find("<open_pbr_surface")
        .ok_or_else(|| "MaterialX document does not contain <open_pbr_surface>".to_string())?;
    let end = xml[start..]
        .find("</open_pbr_surface>")
        .map(|off| start + off)
        .ok_or_else(|| "Unclosed <open_pbr_surface> element".to_string())?;
    let block = &xml[start..end];

    let extract_attr = |tag: &str, attr: &str| -> Option<String> {
        let needle = format!("{attr}=\"");
        let pos = tag.find(&needle)? + needle.len();
        let rest = &tag[pos..];
        let close = rest.find('"')?;
        Some(rest[..close].to_string())
    };
    let parse_f32 = |s: &str| -> Option<f32> { s.trim().parse::<f32>().ok() };
    let parse_vec3 = |s: &str| -> Option<[f32; 3]> {
        let parts: Vec<f32> = s.split(',').filter_map(|p| p.trim().parse::<f32>().ok()).collect();
        if parts.len() == 3 { Some([parts[0], parts[1], parts[2]]) } else { None }
    };

    let mut desc = OpenPbrMaterialDesc::default();
    if let Some(mat_pos) = xml.find("<surfacematerial") {
        let mat_tag_end = xml[mat_pos..].find('>').map_or(xml.len(), |o| mat_pos + o);
        if let Some(n) = extract_attr(&xml[mat_pos..mat_tag_end], "name") {
            desc.name = n;
        }
    }

    let mut cursor = 0usize;
    while let Some(rel) = block[cursor..].find("<input") {
        let tag_start = cursor + rel;
        let Some(rel_end) = block[tag_start..].find('>') else {
            break;
        };
        let tag = &block[tag_start..tag_start + rel_end];
        cursor = tag_start + rel_end + 1;
        let (Some(name), Some(val)) = (extract_attr(tag, "name"), extract_attr(tag, "value")) else {
            continue;
        };
        match name.as_str() {
            "base_weight" => if let Some(v) = parse_f32(&val) { desc.base_weight = v; },
            "base_color" => if let Some(v) = parse_vec3(&val) { desc.base_color = v; },
            "base_metalness" => if let Some(v) = parse_f32(&val) { desc.base_metalness = v; },
            "base_diffuse_roughness" => if let Some(v) = parse_f32(&val) { desc.base_diffuse_roughness = v; },
            "specular_weight" => if let Some(v) = parse_f32(&val) { desc.specular_weight = v; },
            "specular_color" => if let Some(v) = parse_vec3(&val) { desc.specular_color = v; },
            "specular_roughness" => if let Some(v) = parse_f32(&val) { desc.specular_roughness = v; },
            "specular_ior" => if let Some(v) = parse_f32(&val) { desc.specular_ior = v; },
            "coat_weight" => if let Some(v) = parse_f32(&val) { desc.coat_weight = v; },
            "coat_roughness" => if let Some(v) = parse_f32(&val) { desc.coat_roughness = v; },
            "coat_ior" => if let Some(v) = parse_f32(&val) { desc.coat_ior = v; },
            "coat_darkening" => if let Some(v) = parse_f32(&val) { desc.coat_darkening = v; },
            "fuzz_weight" => if let Some(v) = parse_f32(&val) { desc.fuzz_weight = v; },
            "fuzz_roughness" => if let Some(v) = parse_f32(&val) { desc.fuzz_roughness = v; },
            "fuzz_color" => if let Some(v) = parse_vec3(&val) { desc.fuzz_color = v; },
            "subsurface_weight" => if let Some(v) = parse_f32(&val) { desc.subsurface_weight = v; },
            "subsurface_color" => if let Some(v) = parse_vec3(&val) { desc.subsurface_color = v; },
            "emission_luminance" => if let Some(v) = parse_f32(&val) { desc.emission_luminance = v; },
            "emission_color" => if let Some(v) = parse_vec3(&val) { desc.emission_color = v; },
            "geometry_opacity" => if let Some(v) = parse_f32(&val) { desc.geometry_opacity = v; },
            _ => {}
        }
    }
    Ok(desc)
}

#[cfg(test)]
mod webp_glb_tests {
    use super::*;

    #[test]
    fn glb_ext_texture_webp_and_png_pbr_roundtrip() {
        let mesh = crate::primitives::make_cube(1.0);
        let mut set = PbrTextureSet::new(16, 16);
        for i in 0..set.base_color.data.len() {
            set.base_color.data[i] = [0.8, 0.25, 0.1, 1.0];
            set.metallic.data[i] = [0.75, 0.75, 0.75, 1.0];
            set.roughness.data[i] = [0.35, 0.35, 0.35, 1.0];
            set.ao.data[i] = [0.9, 0.9, 0.9, 1.0];
            set.normal.data[i] = [0.5, 0.5, 1.0, 1.0];
            set.emissive.data[i] = [0.4, 0.1, 0.05, 1.0];
        }

        // 1. Khronos EXT_texture_webp GLB roundtrip!
        let glb_webp = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), TextureFormat::Webp);
        let json_len = u32::from_le_bytes(glb_webp[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&glb_webp[20..20 + json_len]).unwrap();
        assert!(json_str.contains("EXT_texture_webp"), "GLB must declare EXT_texture_webp");
        assert!(json_str.contains("image/webp"), "GLB must embed image/webp bufferViews");

        let reimp_webp = import_glb_scene(&glb_webp).expect("import WebP GLB");
        let tex_w = reimp_webp.pbr_textures.expect("decoded WebP PBR texture set");
        assert_eq!((tex_w.base_color.width, tex_w.base_color.height), (16, 16));
        assert!((tex_w.base_color.data[0][0] - 0.8).abs() < 0.015);
        assert!((tex_w.metallic.data[0][0] - 0.75).abs() < 0.015);
        assert!((tex_w.roughness.data[0][0] - 0.35).abs() < 0.015);
        assert!((tex_w.ao.data[0][0] - 0.9).abs() < 0.015);
        assert!((tex_w.emissive.data[0][0] - 0.4).abs() < 0.015);

        // 2. Standard PNG GLB fallback roundtrip!
        let glb_png = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), TextureFormat::Png);
        let reimp_png = import_glb_scene(&glb_png).expect("import PNG GLB");
        let tex_p = reimp_png.pbr_textures.expect("decoded PNG PBR texture set");
        assert!((tex_p.base_color.data[0][0] - 0.8).abs() < 0.015);
        assert!((tex_p.metallic.data[0][0] - 0.75).abs() < 0.015);
        assert!((tex_p.roughness.data[0][0] - 0.35).abs() < 0.015);
    }

    #[test]
    fn glb_openpbr_clearcoat_sheen_subsurface_and_opacity_roundtrip() {
        let mesh = crate::primitives::make_cube(1.0);
        let mut set = PbrTextureSet::new(8, 8);
        for p in &mut set.base_color.data {
            *p = [0.6, 0.2, 0.15, 1.0];
        }
        set.custom.insert("Coat".into(), Tex2D::new(8, 8, [0.85, 0.85, 0.85, 1.0]));
        set.custom.insert("Coat Roughness".into(), Tex2D::new(8, 8, [0.15, 0.15, 0.15, 1.0]));
        set.custom.insert("Sheen".into(), Tex2D::new(8, 8, [0.7, 0.7, 0.7, 1.0]));
        set.custom.insert("Subsurface".into(), Tex2D::new(8, 8, [0.4, 0.4, 0.4, 1.0]));
        set.custom.insert("Opacity".into(), Tex2D::new(8, 8, [0.5, 0.5, 0.5, 1.0]));

        let glb = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), TextureFormat::Png);
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
        assert!(json_str.contains("KHR_materials_clearcoat"));
        assert!(json_str.contains("KHR_materials_sheen"));
        assert!(json_str.contains("\"alphaMode\":\"BLEND\""));

        let imported = import_glb_scene(&glb).expect("import OpenPBR GLB");
        let tex = imported.pbr_textures.expect("decoded OpenPBR textures");
        assert!((tex.custom["coat"].data[0][0] - 0.85).abs() < 0.02);
        assert!((tex.custom["coat_roughness"].data[0][0] - 0.15).abs() < 0.02);
        assert!((tex.custom["sheen"].data[0][0] - 0.7).abs() < 0.02);
        assert!((tex.custom["subsurface"].data[0][0] - 0.4).abs() < 0.02);
        assert!((tex.custom["opacity"].data[0][0] - 0.5).abs() < 0.02);
    }

    #[test]
    fn materialx_openpbr_surface_v1_roundtrip() {
        let mut set = PbrTextureSet::new(4, 4);
        for i in 0..16 {
            set.base_color.data[i] = [0.72, 0.31, 0.18, 1.0];
            set.metallic.data[i] = [0.25, 0.25, 0.25, 1.0];
            set.roughness.data[i] = [0.42, 0.42, 0.42, 1.0];
            set.emissive.data[i] = [0.6, 0.3, 0.0, 1.0];
        }
        set.custom.insert("Coat".into(), Tex2D::new(4, 4, [0.9, 0.9, 0.9, 1.0]));
        set.custom.insert("Sheen".into(), Tex2D::new(4, 4, [0.4, 0.4, 0.4, 1.0]));
        set.custom.insert("Subsurface".into(), Tex2D::new(4, 4, [0.65, 0.65, 0.65, 1.0]));
        set.custom.insert("Opacity".into(), Tex2D::new(4, 4, [0.8, 0.8, 0.8, 1.0]));

        let desc = OpenPbrMaterialDesc::from_pbr_set("Lacquered Jade", &set);
        let xml = export_openpbr_materialx(&desc);
        assert!(xml.contains("<materialx version=\"1.39\">"));
        assert!(xml.contains("<open_pbr_surface"));

        let parsed = import_openpbr_materialx(&xml).expect("parse OpenPBR MaterialX");
        assert_eq!(parsed.name, "Lacquered_Jade");
        assert!((parsed.base_color[0] - 0.72).abs() < 1e-4);
        assert!((parsed.base_metalness - 0.25).abs() < 1e-4);
        assert!((parsed.specular_roughness - 0.42).abs() < 1e-4);
        assert!(parsed.base_diffuse_roughness.abs() < 1e-4);
        assert!((parsed.coat_weight - 0.9).abs() < 1e-4);
        assert!((parsed.fuzz_weight - 0.4).abs() < 1e-4);
        assert!((parsed.subsurface_weight - 0.65).abs() < 1e-4);
        assert!((parsed.emission_luminance - 0.6).abs() < 1e-4);
        assert!((parsed.geometry_opacity - 0.8).abs() < 1e-4);
    }
}

#[cfg(test)]
mod fbx_uv_tests {
    use super::*;

    fn build_binary_fbx(
        verts: &[f64],
        pvi: &[i32],
        uv_layers: Vec<FbxNode>,
        lcl_scale: Option<[f64; 3]>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(FBX_BIN_MAGIC);
        out.extend_from_slice(&7400u32.to_le_bytes());

        let mut geom_children = vec![
            FbxNode { name: "Vertices".into(), props: vec![FbxProp::ArrF64(verts.to_vec())], children: Vec::new() },
            FbxNode { name: "PolygonVertexIndex".into(), props: vec![FbxProp::ArrI32(pvi.to_vec())], children: Vec::new() },
        ];
        geom_children.extend(uv_layers);

        let mut obj_children = vec![FbxNode {
            name: "Geometry".into(),
            props: vec![FbxProp::I64(1001), FbxProp::Str("TestGeom\0\x01Geometry".into()), FbxProp::Str("Mesh".into())],
            children: geom_children,
        }];
        let mut conn_children = Vec::new();
        if let Some(s) = lcl_scale {
            obj_children.push(FbxNode {
                name: "Model".into(),
                props: vec![FbxProp::I64(2001), FbxProp::Str("TestModel\0\x01Model".into()), FbxProp::Str("Mesh".into())],
                children: vec![FbxNode {
                    name: "Properties70".into(),
                    props: Vec::new(),
                    children: vec![FbxNode {
                        name: "P".into(),
                        props: vec![
                            FbxProp::Str("Lcl Scaling".into()),
                            FbxProp::Str("Lcl Scaling".into()),
                            FbxProp::Str(String::new()),
                            FbxProp::Str("A".into()),
                            FbxProp::F64(s[0]),
                            FbxProp::F64(s[1]),
                            FbxProp::F64(s[2]),
                        ],
                        children: Vec::new(),
                    }],
                }],
            });
            conn_children.push(FbxNode {
                name: "C".into(),
                props: vec![FbxProp::Str("OO".into()), FbxProp::I64(1001), FbxProp::I64(2001)],
                children: Vec::new(),
            });
        }

        let hdr = FbxNode {
            name: "FBXHeaderExtension".into(),
            props: Vec::new(),
            children: vec![FbxNode { name: "FBXVersion".into(), props: vec![FbxProp::I32(7400)], children: Vec::new() }],
        };
        let objs = FbxNode { name: "Objects".into(), props: Vec::new(), children: obj_children };
        fbx_write_node(&mut out, &hdr, false);
        fbx_write_node(&mut out, &objs, false);
        if !conn_children.is_empty() {
            let conns = FbxNode { name: "Connections".into(), props: Vec::new(), children: conn_children };
            fbx_write_node(&mut out, &conns, false);
        }
        out.extend_from_slice(&[0u8; 13]);
        out
    }

    fn uv_layer_node(idx: i32, mapping: &str, ref_type: &str, uvs: &[f64], uv_indices: Option<&[i32]>) -> FbxNode {
        let mut ch = vec![
            FbxNode { name: "MappingInformationType".into(), props: vec![FbxProp::Str(mapping.into())], children: Vec::new() },
            FbxNode { name: "ReferenceInformationType".into(), props: vec![FbxProp::Str(ref_type.into())], children: Vec::new() },
            FbxNode { name: "UV".into(), props: vec![FbxProp::ArrF64(uvs.to_vec())], children: Vec::new() },
        ];
        if let Some(indices) = uv_indices {
            ch.push(FbxNode { name: "UVIndex".into(), props: vec![FbxProp::ArrI32(indices.to_vec())], children: Vec::new() });
        }
        FbxNode { name: "LayerElementUV".into(), props: vec![FbxProp::I32(idx)], children: ch }
    }

    fn assert_uv_close(actual: [f32; 2], expected: [f32; 2], label: &str) {
        assert!(
            (actual[0] - expected[0]).abs() < 1e-5 && (actual[1] - expected[1]).abs() < 1e-5,
            "{label}: expected {:?}, got {:?}",
            expected,
            actual
        );
    }

    #[test]
    fn fbx_binary_by_polygon_vertex_index_to_direct_quad_seam_and_ngon_preserved() {
        // Two adjacent quads sharing vertices 1 & 2 across a UV seam, plus a pentagon (5-gon) on top.
        // Vertices:
        // 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0) -> Quad 0
        // 4:(2,0,0), 5:(2,1,0) -> Quad 1 uses [1,4,5,2]
        // 6:(0.5,2,0), 7:(1.5,2,0) -> Pentagon 2 uses [3,2,5,7,6]
        let verts = [
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
            2.0, 0.0, 0.0,
            2.0, 1.0, 0.0,
            0.5, 2.0, 0.0,
            1.5, 2.0, 0.0,
        ];
        let pvi = [
            0, 1, 2, -4,       // Quad 0: [0,1,2,3]
            1, 4, 5, -3,       // Quad 1: [1,4,5,2] (shares v1, v2 with Quad 0 across UV seam!)
            3, 2, 5, 7, -7,    // Pentagon 2: [3,2,5,7,6]
        ];
        // UV table with distinct islands for Quad 0 ([0.0..0.3]), Quad 1 ([0.6..0.9]), and Pentagon 2 ([0.1..0.4, 0.7..0.95]).
        let uv_pool = [
            0.05, 0.10, // 0: Q0 v0
            0.30, 0.10, // 1: Q0 v1
            0.30, 0.40, // 2: Q0 v2
            0.05, 0.40, // 3: Q0 v3
            0.60, 0.10, // 4: Q1 v1 (seam!)
            0.90, 0.10, // 5: Q1 v4
            0.90, 0.40, // 6: Q1 v5
            0.60, 0.40, // 7: Q1 v2 (seam!)
            0.10, 0.70, // 8: P2 v3
            0.25, 0.70, // 9: P2 v2
            0.40, 0.70, // 10: P2 v5
            0.35, 0.95, // 11: P2 v7
            0.15, 0.95, // 12: P2 v6
        ];
        let uv_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        // Include a decoy LayerElementUV: 1 (lightmap) that must NEVER overwrite UV0!
        let bytes = build_binary_fbx(
            &verts,
            &pvi,
            vec![
                uv_layer_node(0, "ByPolygonVertex", "IndexToDirect", &uv_pool, Some(&uv_idx)),
                uv_layer_node(1, "AllSame", "Direct", &[0.99, 0.99], None),
            ],
            None,
        );
        let asset = import_fbx_auto(&bytes).expect("import binary FBX with seam quads + pentagon");
        let mesh = &asset.mesh;
        assert!(mesh.has_uvs(), "imported FBX mesh must report has_uvs() == true");

        let tc = mesh.geom.tri_count();
        assert_eq!(tc, 2 + 2 + 3, "2 quads + 1 pentagon must triangulate to 7 triangles");
        let cuv = mesh.attrs.uv0_corner().expect("AttrDomain::Corner UV0 must exist");
        assert_eq!(cuv.len(), tc * 3, "AttrDomain::Corner UV0 must use tri_count * 3 layout for quads/ngons");

        let expected_for_face_vert = |face: u32, v: u32| -> [f32; 2] {
            match (face, v) {
                (0, 0) => [0.05, 0.10],
                (0, 1) => [0.30, 0.10],
                (0, 2) => [0.30, 0.40],
                (0, 3) => [0.05, 0.40],
                (1, 1) => [0.60, 0.10],
                (1, 4) => [0.90, 0.10],
                (1, 5) => [0.90, 0.40],
                (1, 2) => [0.60, 0.40],
                (2, 3) => [0.10, 0.70],
                (2, 2) => [0.25, 0.70],
                (2, 5) => [0.40, 0.70],
                (2, 7) => [0.35, 0.95],
                (2, 6) => [0.15, 0.95],
                other => panic!("unexpected (face, vert) = {other:?}"),
            }
        };
        for t in 0..tc {
            let f = mesh.geom.tri_to_face[t];
            for c in 0..3 {
                let v = mesh.geom.tri_indices[t * 3 + c];
                assert_uv_close(cuv[t * 3 + c], expected_for_face_vert(f, v), &format!("tri {t} corner {c} (f={f}, v={v})"));
            }
        }
    }

    #[test]
    fn fbx_binary_direct_control_point_oob_and_negative_scale_preserve_uvs() {
        let verts = [
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        let pvi = [0, 1, 2, -4];

        // 1. ByPolygonVertex + Direct on a quad.
        let direct_uvs = [0.1, 0.2, 0.8, 0.2, 0.8, 0.9, 0.1, 0.9];
        let b_dir = build_binary_fbx(
            &verts,
            &pvi,
            vec![uv_layer_node(0, "ByPolygonVertex", "Direct", &direct_uvs, None)],
            None,
        );
        let m_dir = import_fbx_auto(&b_dir).expect("ByPolygonVertex Direct").mesh;
        assert!(m_dir.has_uvs());
        let c_dir = m_dir.attrs.uv0_corner().unwrap();
        assert_eq!(c_dir.len(), 6);
        let expected_v = [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9]];
        for c in 0..6 {
            let v = m_dir.geom.tri_indices[c] as usize;
            assert_uv_close(c_dir[c], expected_v[v], "ByPolygonVertex Direct");
        }

        // 2. ByControlPoint + IndexToDirect (with negative/OOB index fallback + legacy ByVertice alias).
        let cp_uvs = [0.25, 0.25, 0.75, 0.25, 0.75, 0.75];
        let cp_idx = [2, 1, 0, -1];
        let b_cp = build_binary_fbx(
            &verts,
            &pvi,
            vec![
                // Empty UV0 stub must not leak stale mapping into Layer 1!
                uv_layer_node(0, "AllSame", "Direct", &[], None),
                uv_layer_node(1, "ByVertice", "Index", &cp_uvs, Some(&cp_idx)),
            ],
            None,
        );
        let m_cp = import_fbx_auto(&b_cp).expect("ByVertice Index").mesh;
        assert!(m_cp.has_uvs());
        let c_cp = m_cp.attrs.uv0_corner().unwrap();
        assert_eq!(c_cp.len(), 6);
        let expected_cp = [[0.75, 0.75], [0.75, 0.25], [0.25, 0.25], [0.0, 0.0]];
        for c in 0..6 {
            let v = m_cp.geom.tri_indices[c] as usize;
            assert_uv_close(c_cp[c], expected_cp[v], "ByVertice IndexToDirect");
        }

        // 3. Negative-scale model transform (det < 0): winding flips to keep +Z normal AND corner UVs stay matched!
        let b_neg = build_binary_fbx(
            &verts,
            &pvi,
            vec![uv_layer_node(0, "ByPolygonVertex", "Direct", &direct_uvs, None)],
            Some([-1.0, 1.0, 1.0]),
        );
        let m_neg = import_fbx_auto(&b_neg).expect("negative-scale FBX").mesh;
        assert!(m_neg.has_uvs());
        assert!(m_neg.geom.nz[0] > 0.5, "negative-scale winding reversal must keep +Z normal, got {}", m_neg.geom.nz[0]);
        let c_neg = m_neg.attrs.uv0_corner().unwrap();
        assert_eq!(c_neg.len(), 6);
        for c in 0..6 {
            let v = m_neg.geom.tri_indices[c] as usize;
            assert_uv_close(c_neg[c], expected_v[v], "negative-scale UV preservation");
        }
    }

    #[test]
    fn fbx_ascii_by_polygon_vertex_index_to_direct_quad_seam() {
        let ascii = r#"; FBX 7.4.0
FBXHeaderExtension: {
    FBXVersion: 7400
}
Objects: {
    Geometry: 1001, "Geometry::QuadSeam", "Mesh" {
        Vertices: *18 {
            a: 0,0,0,1,0,0,1,1,0,0,1,0,2,0,0,2,1,0
        }
        PolygonVertexIndex: *8 {
            a: 0,1,2,-4,1,4,5,-3
        }
        LayerElementUV: 0 {
            Version: 101
            Name: "UVMap"
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            UV: *16 {
                a: 0.0,0.0, 0.4,0.0, 0.4,0.5, 0.0,0.5, 0.6,0.0, 1.0,0.0, 1.0,0.5, 0.6,0.5
            }
            UVIndex: *8 {
                a: 0,1,2,3,4,5,6,7
            }
        }
        LayerElementUV: 1 {
            MappingInformationType: "AllSame"
            ReferenceInformationType: "Direct"
            UV: *2 {
                a: 0.99,0.99
            }
        }
    }
}
"#;
        let asset = import_fbx_auto(ascii.as_bytes()).expect("import ASCII FBX with ByPolygonVertex + IndexToDirect");
        let mesh = &asset.mesh;
        assert!(mesh.has_uvs(), "ASCII FBX mesh must report has_uvs() == true");
        let tc = mesh.geom.tri_count();
        assert_eq!(tc, 4);
        let cuv = mesh.attrs.uv0_corner().expect("ASCII FBX corner UV0");
        assert_eq!(cuv.len(), tc * 3);
        for t in 0..tc {
            let f = mesh.geom.tri_to_face[t];
            for c in 0..3 {
                let v = mesh.geom.tri_indices[t * 3 + c];
                let expected = match (f, v) {
                    (0, 0) => [0.0, 0.0],
                    (0, 1) => [0.4, 0.0],
                    (0, 2) => [0.4, 0.5],
                    (0, 3) => [0.0, 0.5],
                    (1, 1) => [0.6, 0.0],
                    (1, 4) => [1.0, 0.0],
                    (1, 5) => [1.0, 0.5],
                    (1, 2) => [0.6, 0.5],
                    other => panic!("unexpected {other:?}"),
                };
                assert_uv_close(cuv[t * 3 + c], expected, "ASCII FBX quad seam");
            }
        }
    }

    #[test]
    #[ignore]
    fn diagnose_real_anglerfish_fbx() {
        let dir = std::env::var("ANGLERFISH_DIR").expect("set ANGLERFISH_DIR");
        let path = format!("{dir}/anglerfish.fbx");
        let bytes = std::fs::read(&path).expect("read anglerfish.fbx");
        println!("anglerfish.fbx size = {} bytes, binary_magic = {}", bytes.len(), bytes.starts_with(FBX_BIN_MAGIC));
        let version = u32::from_le_bytes(bytes[23..27].try_into().unwrap());
        let is_64 = version >= 7500;
        println!("FBX version = {version} (is_64={is_64})");

        let mut pos = 27usize;
        let mut roots = Vec::new();
        while pos < bytes.len() {
            let Some(node) = fbx_read_node(&bytes, &mut pos, is_64, 0).expect("read node") else { break; };
            roots.push(node);
        }
        println!("Top-level nodes: {:?}", roots.iter().map(|n| &n.name).collect::<Vec<_>>());
        if let Some(gs) = roots.iter().find(|n| n.name == "GlobalSettings") {
            if let Some(p70) = gs.children.iter().find(|n| n.name == "Properties70") {
                for pn in &p70.children {
                    println!("  GlobalSetting: {:?}", pn.props);
                }
            }
        }
        if let Some(objs) = roots.iter().find(|n| n.name == "Objects") {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for ch in &objs.children {
                *counts.entry(ch.name.clone()).or_insert(0) += 1;
            }
            println!("Objects counts: {counts:?}");
            for ch in &objs.children {
                if ch.name == "Geometry" {
                    let id = fbx_node_id(ch);
                    let name = fbx_clean_name(ch, "?");
                    let mut vc = 0;
                    let mut pvi_len = 0;
                    let mut poly_count = 0;
                    let mut tri_polys = 0;
                    let mut quad_polys = 0;
                    let mut ngon_polys = 0;
                    let mut uv_layers = Vec::new();
                    for gch in &ch.children {
                        match gch.name.as_str() {
                            "Vertices" => if let Some(FbxProp::ArrF64(a)) = gch.props.first() { vc = a.len() / 3; },
                            "PolygonVertexIndex" => if let Some(FbxProp::ArrI32(a)) = gch.props.first() {
                                pvi_len = a.len();
                                let mut plen = 0;
                                for &iv in a {
                                    plen += 1;
                                    if iv < 0 {
                                        poly_count += 1;
                                        match plen { 3 => tri_polys += 1, 4 => quad_polys += 1, _ => ngon_polys += 1 }
                                        plen = 0;
                                    }
                                }
                            },
                            "LayerElementUV" => {
                                let lidx = gch.props.first().cloned();
                                let mut lname = String::new();
                                let mut map = String::new();
                                let mut rtype = String::new();
                                let mut uv_n = 0;
                                let mut idx_n = 0;
                                let mut min_u = f64::INFINITY;
                                let mut max_u = f64::NEG_INFINITY;
                                let mut min_v = f64::INFINITY;
                                let mut max_v = f64::NEG_INFINITY;
                                let mut neg_idx = 0;
                                let mut oob_idx = 0;
                                for sc in &gch.children {
                                    match sc.name.as_str() {
                                        "Name" => if let Some(FbxProp::Str(s)) = sc.props.first() { lname = s.clone(); },
                                        "MappingInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { map = s.clone(); },
                                        "ReferenceInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { rtype = s.clone(); },
                                        "UV" => if let Some(FbxProp::ArrF64(a)) = sc.props.first() {
                                            uv_n = a.len() / 2;
                                            for c in a.chunks_exact(2) {
                                                min_u = min_u.min(c[0]); max_u = max_u.max(c[0]);
                                                min_v = min_v.min(c[1]); max_v = max_v.max(c[1]);
                                            }
                                        },
                                        "UVIndex" => if let Some(FbxProp::ArrI32(a)) = sc.props.first() {
                                            idx_n = a.len();
                                            for &i in a {
                                                if i < 0 { neg_idx += 1; }
                                                else if (i as usize) >= uv_n && uv_n > 0 { oob_idx += 1; }
                                            }
                                        },
                                        _ => {}
                                    }
                                }
                                uv_layers.push(format!("idx={lidx:?} name='{lname}' map='{map}' ref='{rtype}' uvs={uv_n} uvidx={idx_n} range=([{min_u:.4}..{max_u:.4}], [{min_v:.4}..{max_v:.4}]) neg={neg_idx} oob={oob_idx}"));
                            }
                            _ => {}
                        }
                    }
                    println!("  Geometry id={id} name='{name}' verts={vc} pvi={pvi_len} polys={poly_count} (tri={tri_polys}, quad={quad_polys}, ngon={ngon_polys})");
                    for ul in uv_layers { println!("    UV: {ul}"); }
                } else if ch.name == "Model" {
                    let id = fbx_node_id(ch);
                    let name = fbx_clean_name(ch, "?");
                    let kind = ch.props.get(2).cloned();
                    println!("  Model id={id} name='{name}' kind={kind:?}");
                    if let Some(p70) = ch.children.iter().find(|n| n.name == "Properties70") {
                        for pn in &p70.children {
                            if let Some(FbxProp::Str(s)) = pn.props.first() {
                                if s.contains("Translation") || s.contains("Rotation") || s.contains("Scaling") || s.contains("Pivot") || s.contains("Order") {
                                    println!("    P: {:?}", pn.props);
                                }
                            }
                        }
                    }
                } else if ch.name == "Material" || ch.name == "Texture" || ch.name == "Video" {
                    println!("  {} id={} name='{}'", ch.name, fbx_node_id(ch), fbx_clean_name(ch, "?"));
                    for sc in &ch.children {
                        if matches!(sc.name.as_str(), "FileName" | "RelativeFilename" | "Content") {
                            if sc.name == "Content" {
                                println!("    Content present");
                            } else {
                                println!("    {}: {:?}", sc.name, sc.props);
                            }
                        }
                    }
                }
            }
        }

        let t0 = std::time::Instant::now();
        let asset = import_fbx_auto(&bytes).expect("import anglerfish.fbx");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let m = &asset.mesh;
        println!("IMPORTED: load={load_ms:.2}ms verts={} tris={} faces={} has_uvs={} materials={:?} skel={:?}",
            m.geom.vertex_count(), m.geom.tri_count(), m.topo.as_ref().map_or(0, |t| t.face_alive.len()),
            m.has_uvs(), asset.material_names, asset.skeleton.as_ref().map(|s| s.bones.len()));
        if let Some(cuv) = m.attrs.uv0_corner() {
            let mut mnu = f32::INFINITY; let mut mxu = f32::NEG_INFINITY;
            let mut mnv = f32::INFINITY; let mut mxv = f32::NEG_INFINITY;
            let mut zero_cnt = 0; let mut nan_cnt = 0;
            let mut huge_tri_uv = 0;
            for uv in cuv {
                if !uv[0].is_finite() || !uv[1].is_finite() { nan_cnt += 1; continue; }
                if uv[0] == 0.0 && uv[1] == 0.0 { zero_cnt += 1; }
                mnu = mnu.min(uv[0]); mxu = mxu.max(uv[0]);
                mnv = mnv.min(uv[1]); mxv = mxv.max(uv[1]);
            }
            for tri in cuv.chunks_exact(3) {
                let du = (tri[0][0] - tri[1][0]).abs().max((tri[1][0] - tri[2][0]).abs()).max((tri[2][0] - tri[0][0]).abs());
                let dv = (tri[0][1] - tri[1][1]).abs().max((tri[1][1] - tri[2][1]).abs()).max((tri[2][1] - tri[0][1]).abs());
                if du > 0.35 || dv > 0.35 { huge_tri_uv += 1; }
            }
            println!("  Corner UV0 len={} range=([{mnu:.4}..{mxu:.4}], [{mnv:.4}..{mxv:.4}]) zeros={zero_cnt} nans={nan_cnt} huge_span_tris={huge_tri_uv}", cuv.len());
        }
        if let Some(vuv) = m.attrs.uv0_vertex() {
            let mut huge_v_uv = 0;
            for t in 0..m.geom.tri_count() {
                let tb = t * 3;
                let a = vuv[m.geom.tri_indices[tb] as usize];
                let b = vuv[m.geom.tri_indices[tb + 1] as usize];
                let c = vuv[m.geom.tri_indices[tb + 2] as usize];
                let du = (a[0] - b[0]).abs().max((b[0] - c[0]).abs()).max((c[0] - a[0]).abs());
                let dv = (a[1] - b[1]).abs().max((b[1] - c[1]).abs()).max((c[1] - a[1]).abs());
                if du > 0.35 || dv > 0.35 { huge_v_uv += 1; }
            }
            println!("  Vertex UV0 len={} huge_span_tris_if_vertex_uv_used={huge_v_uv}", vuv.len());
        }
        let b = m.geom.aabb;
        println!("  Bounds: min={:?}, max={:?}, extent={:?}", b.min, b.max, b.extent());

        // Verify UV alignment against the real companion texture anglerfish_MI_anglerfish_BaseColor.png!
        let tex_path = format!("{dir}/anglerfish_MI_anglerfish_BaseColor.png");
        if let Ok(png_bytes) = std::fs::read(&tex_path) {
            let tex = crate::image_io::decode_png(&png_bytes, false).expect("decode BaseColor.png");
            println!("  BaseColor.png decoded: {}x{}", tex.width, tex.height);
            // Sample corner UVs with raw V vs flipped (1-V) and compare brightness/saturation/non-bg coverage!
            if let Some(cuv) = m.attrs.uv0_corner() {
                let bg = tex.data[0]; // top-left corner is background padding
                let mut match_raw = 0usize;
                let mut match_flip = 0usize;
                let mut sample_cnt = 0usize;
                for tri in cuv.chunks_exact(3) {
                    let u = (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0;
                    let v = (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0;
                    let px = ((u.clamp(0.0, 0.9999) * tex.width as f32) as usize).min(tex.width as usize - 1);
                    let py_raw = ((v.clamp(0.0, 0.9999) * tex.height as f32) as usize).min(tex.height as usize - 1);
                    let py_flip = (((1.0 - v).clamp(0.0, 0.9999) * tex.height as f32) as usize).min(tex.height as usize - 1);
                    let c_raw = tex.data[py_raw * tex.width as usize + px];
                    let c_flip = tex.data[py_flip * tex.width as usize + px];
                    let diff_raw = (c_raw[0] - bg[0]).abs() + (c_raw[1] - bg[1]).abs() + (c_raw[2] - bg[2]).abs();
                    let diff_flip = (c_flip[0] - bg[0]).abs() + (c_flip[1] - bg[1]).abs() + (c_flip[2] - bg[2]).abs();
                    if diff_raw > 0.05 { match_raw += 1; }
                    if diff_flip > 0.05 { match_flip += 1; }
                    sample_cnt += 1;
                }
                println!("  Texture UV alignment (bg={bg:?}): non-bg tris raw_v={match_raw}/{sample_cnt}, flip_1_minus_v={match_flip}/{sample_cnt}");
            }
        }

        // End-to-end Paint-mode check on anglerfish.fbx with all 4 real 2K companion maps!
        let mut mesh = asset.mesh;
        mesh.ensure_ray_bvh();
        let load_png = |fname: &str, srgb: bool| {
            let p = format!("{dir}/{fname}");
            let raw = std::fs::read(&p).expect(&p);
            crate::image_io::decode_png(&raw, srgb).expect(&p)
        };
        let bc = load_png("anglerfish_MI_anglerfish_BaseColor.png", true);
        let aorm = load_png("anglerfish_MI_anglerfish_AORM.png", false);
        let em = load_png("anglerfish_MI_anglerfish_Emissive.png", true);
        let nrm = load_png("anglerfish_MI_anglerfish_Normal.png", false);
        let mut maps = crate::material_graph::PbrTextureSet::new(bc.width, bc.height);
        // Flip top-down decoded PNG rows to bottom-up stack rows (matching ImportedFillMaps.kt)
        let (tw, th) = (bc.width as usize, bc.height as usize);
        for y in 0..th {
            let sy = th - 1 - y;
            for x in 0..tw {
                let di = y * tw + x;
                let si = sy * tw + x;
                maps.base_color.data[di] = bc.data[si];
                let a = aorm.data[si];
                maps.ao.data[di] = [a[0], a[0], a[0], 1.0];
                maps.roughness.data[di] = [a[1], a[1], a[1], 1.0];
                maps.metallic.data[di] = [a[2], a[2], a[2], 1.0];
                maps.height.data[di] = [0.5, 0.5, 0.5, 1.0];
                maps.emissive.data[di] = em.data[si];
                maps.normal.data[di] = nrm.data[si];
            }
        }
        let mut stack = crate::material_layers::MaterialLayerStack::new(bc.width, bc.height);
        let fid = stack.add_fill_layer("Imported Material", [0.5, 0.5, 0.5, 1.0], 0.0, 0.5, 0.5);
        assert!(stack.set_fill_pbr_maps(fid, Some(maps)));
        let pid = stack.add_paint_layer("Paint 1");
        let t_init = std::time::Instant::now();
        stack.sync_uv_gutter(&mesh);
        stack.evaluate_full();
        let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
        let rg_varied = stack.composite.roughness.data.iter().filter(|p| (p[0] - 0.5).abs() > 0.1).count();
        let mt_varied = stack.composite.metallic.data.iter().filter(|p| p[0] > 0.1).count();
        let nrm_varied = stack.composite.normal.data.iter().filter(|p| (p[0] - 0.5).abs() > 0.004 || (p[1] - 0.5).abs() > 0.004).count();
        let em_lit = stack.composite.emissive.data.iter().filter(|p| p[0] > 0.1 || p[1] > 0.1 || p[2] > 0.1).count();
        println!("  PAINT 2K INIT: {init_ms:.1}ms, rough_varied_px={rg_varied}, metal_varied_px={mt_varied}, normal_varied_px={nrm_varied}, emissive_lit_px={em_lit}");
        assert!(rg_varied > 10_000, "Anglerfish AORM Roughness map must survive Paint mode compositing");
        assert!(mt_varied > 1_000, "Anglerfish AORM Metallic map must survive Paint mode compositing");
        assert!(nrm_varied > 1_000, "Anglerfish Normal map must survive Paint mode compositing");
        assert!(em_lit > 100, "Anglerfish Emissive map must survive Paint mode compositing");

        let mid_v = mesh.geom.vertex_count() / 2;
        let hit_pt = [mesh.geom.px[mid_v], mesh.geom.py[mid_v], mesh.geom.pz[mid_v]];
        let rad = mesh.geom.aabb.extent()[0] * 0.05;
        let brush = crate::material_layers::MultiChannelBrush {
            channels: crate::material_layers::PbrChannelMask::BASE_COLOR,
            base_color: [0.1, 0.9, 0.3, 1.0],
            radius: rad,
            strength: 1.0,
            ..Default::default()
        };
        let t_dab = std::time::Instant::now();
        let hits = stack.paint_3d_dab_ex(&mesh, pid, hit_pt, brush, crate::material_layers::PainterTool::Brush, None, [0.0, 0.0], true);
        let dab_ms = t_dab.elapsed().as_secs_f64() * 1000.0;
        let dirty_tiles = stack.dirty_tile_count();
        let t_ev = std::time::Instant::now();
        stack.evaluate_dirty();
        let ev_ms = t_ev.elapsed().as_secs_f64() * 1000.0;
        let t_eye = std::time::Instant::now();
        let sample = stack.sample_pbr_at_world(&mesh, hit_pt);
        let eye_ms = t_eye.elapsed().as_secs_f64() * 1000.0;
        println!("  ANGLERFISH 2K PAINT: hits={hits}, dirty_tiles={dirty_tiles}, dab_ex={dab_ms:.2}ms, eval={ev_ms:.2}ms, eyedropper={eye_ms:.3}ms, sample={sample:?}");
        assert!(mesh.has_uvs(), "Entering paint & painting must never wipe Anglerfish UVs");
        assert!(hits > 0, "3D paint dab must hit Anglerfish mesh");
    }
}
