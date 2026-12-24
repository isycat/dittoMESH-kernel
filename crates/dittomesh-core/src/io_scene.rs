//! Zero-Dependency 3D Interchange Codec Suite (`io_scene.rs`):
//! - **glTF 2.0 `.glb` Full Import & Export**: Meshes (`POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`,
//!   `JOINTS_0`, `WEIGHTS_0`, `u16`/`u32` indices), **`Skeleton` Joint Hierarchy + Inverse Bind Matrices**,
//!   and **`RigAction` Keyframe Animation Clips** (with an embedded zero-dep JSON parser!).
//! - **OpenUSD ASCII (`.usda`) Import & Export**: `def Mesh` (n-gon `faceVertexCounts`/`faceVertexIndices`,
//!   `points`, `normals`, `primvars:st`) + `def Skeleton` (`joints`, `bindTransforms`).
//! - **Autodesk FBX ASCII (`.fbx`) Import & Export**: `Geometry` (`Vertices`, `PolygonVertexIndex`,
//!   `LayerElementNormal`, `LayerElementUV`) + `Model::LimbNode` Skeleton hierarchy!

use std::collections::BTreeMap;

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::image_io;
use crate::material_graph::{PbrTextureSet, Tex2D};
use crate::rigging::{BoneKeyframe, KeyframeInterp, RigAction, Skeleton};
use crate::scene::Mesh;

/// Full imported/exported 3D scene bundle (Mesh + optional Skeleton + Animation Clips + Material Names + PBR Textures).
#[derive(Debug, Clone)]
pub struct SceneAsset {
    pub mesh: Mesh,
    pub skeleton: Option<Skeleton>,
    pub actions: Vec<RigAction>,
    pub material_names: Vec<String>,
    pub pbr_textures: Option<PbrTextureSet>,
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser (for glTF 2.0 `.glb` Import)
// ============================================================================

#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool,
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
            b't' if self.b[self.i..].starts_with(b"true") => { self.i += 4; Ok(Json::Bool) }
            b'f' if self.b[self.i..].starts_with(b"false") => { self.i += 5; Ok(Json::Bool) }
            b'n' if self.b[self.i..].starts_with(b"null") => { self.i += 4; Ok(Json::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected JSON char '{}'", c as char)),
        };
        self.depth -= 1;
        res
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err("expected '\"' for JSON string".into());
        }
        self.i += 1; // '"'
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return Ok(s); }
            if c == b'\\' && self.i < self.b.len() {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    _ => s.push(esc as char),
                }
            } else {
                s.push(c as char);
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
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

// ============================================================================
// 1. Full glTF 2.0 `.glb` Export & Import (Mesh + Skeleton + Skin + RigActions!)
// ============================================================================

/// The vertex buffer glTF needs: one UV and one tangent per vertex. A vertex on a UV seam or between
/// mirrored islands is repeated; the copies follow the original vertices.
struct GltfVertices {
    /// Mesh vertex behind each exported vertex. The first `vertex_count` entries are the mesh's own.
    source: Vec<u32>,
    indices: Vec<u32>,
    /// UVs with V up, as in the mesh.
    uvs: Option<Vec<[f32; 2]>>,
    tangents: Option<Vec<[f32; 4]>>,
}

fn gltf_vertices(mesh: &Mesh) -> GltfVertices {
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let mut source: Vec<u32> = (0..vc as u32).collect();
    let mut indices = g.tri_indices.clone();
    if !mesh.has_uv0() || indices.is_empty() {
        return GltfVertices { source, indices, uvs: None, tangents: None };
    }
    let tri_uvs = mesh.extract_triangle_uvs();
    let corner_tangents = crate::tangents::corner_tangents(g, &tri_uvs);
    // A vertex no triangle uses keeps these.
    let mut uvs = vec![[0.0f32; 2]; vc];
    let mut tangents: Vec<[f32; 4]> = (0..vc)
        .map(|v| {
            let t = crate::tangents::any_tangent([g.nx[v], g.ny[v], g.nz[v]]);
            [t[0], t[1], t[2], 1.0]
        })
        .collect();
    let bits = |uv: [f32; 2], t: [f32; 4]| [uv[0], uv[1], t[0], t[1], t[2], t[3]].map(f32::to_bits);
    let mut used = vec![false; vc];
    let mut copies: std::collections::HashMap<(u32, [u32; 6]), u32> = std::collections::HashMap::new();
    for (corner, index) in indices.iter_mut().enumerate() {
        let v = *index as usize;
        let (uv, t) = (tri_uvs[corner], corner_tangents[corner]);
        if !used[v] {
            used[v] = true;
            uvs[v] = uv;
            tangents[v] = t;
        } else if bits(uvs[v], tangents[v]) != bits(uv, t) {
            *index = *copies.entry((v as u32, bits(uv, t))).or_insert_with(|| {
                source.push(v as u32);
                uvs.push(uv);
                tangents.push(t);
                source.len() as u32 - 1
            });
        }
    }
    GltfVertices { source, indices, uvs: Some(uvs), tangents: Some(tangents) }
}

/// Exports a full **glTF 2.0 `.glb`** containing Mesh (`POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, `COLOR_0`,
/// `JOINTS_0`, `WEIGHTS_0`), optional **`Skeleton` hierarchy + Inverse Bind Matrices**, and **`RigAction` animations**!
pub fn export_glb_scene(mesh: &Mesh, skeleton: Option<&Skeleton>, actions: &[RigAction]) -> Vec<u8> {
    export_glb_scene_with_pbr(mesh, skeleton, actions, None, false)
}

/// Exports a full **glTF 2.0 `.glb`** with optional embedded PBR textures (`baseColor`, `metallicRoughness` + `occlusion`,
/// `normal`, `emissive`). When `use_webp` is true, embeds RFC 9649 lossless WebP images using Khronos `EXT_texture_webp`!
pub fn export_glb_scene_with_pbr(
    mesh: &Mesh,
    skeleton: Option<&Skeleton>,
    actions: &[RigAction],
    pbr: Option<&PbrTextureSet>,
    use_webp: bool,
) -> Vec<u8> {
    let g = &mesh.geom;
    let mesh_vc = g.vertex_count();
    let verts = gltf_vertices(mesh);
    let source = || verts.source.iter().map(|&v| v as usize);
    let vc = verts.source.len();
    let ic = verts.indices.len();
    let mut bin: Vec<u8> = Vec::with_capacity(vc * 64 + ic * 4 + 4096);
    let mut bvs: Vec<String> = Vec::new();
    let mut accs: Vec<String> = Vec::new();

    let push_bv = |bin: &mut Vec<u8>, bvs: &mut Vec<String>, bytes: &[u8], target: Option<u32>| -> usize {
        while bin.len() % 4 != 0 { bin.push(0); }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let id = bvs.len();
        if let Some(t) = target {
            bvs.push(format!("{{\"buffer\":0,\"byteOffset\":{off},\"byteLength\":{},\"target\":{t}}}", bytes.len()));
        } else {
            bvs.push(format!("{{\"buffer\":0,\"byteOffset\":{off},\"byteLength\":{}}}", bytes.len()));
        }
        id
    };

    // 0. Indices (u32 SCALAR)
    let mut idx_bytes = Vec::with_capacity(ic * 4);
    for &i in &verts.indices { idx_bytes.extend_from_slice(&i.to_le_bytes()); }
    let bv_idx = push_bv(&mut bin, &mut bvs, &idx_bytes, Some(34963));
    let acc_idx = accs.len();
    accs.push(format!("{{\"bufferView\":{bv_idx},\"componentType\":5125,\"count\":{ic},\"type\":\"SCALAR\"}}"));

    // 1. Positions (VEC3 f32 + min/max)
    let mut pos_bytes = Vec::with_capacity(vc * 12);
    let (mut mn, mut mx) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for v in source() {
        let p = [g.px[v], g.py[v], g.pz[v]];
        for k in 0..3 { mn[k] = mn[k].min(p[k]); mx[k] = mx[k].max(p[k]); pos_bytes.extend_from_slice(&p[k].to_le_bytes()); }
    }
    if vc == 0 { mn = [0.0; 3]; mx = [0.0; 3]; }
    let bv_pos = push_bv(&mut bin, &mut bvs, &pos_bytes, Some(34962));
    let acc_pos = accs.len();
    accs.push(format!(
        "{{\"bufferView\":{bv_pos},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}}",
        mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]
    ));

    // 2. Normals (VEC3 f32)
    let mut nrm_bytes = Vec::with_capacity(vc * 12);
    for v in source() {
        for val in [g.nx.get(v).copied().unwrap_or(0.0), g.ny.get(v).copied().unwrap_or(1.0), g.nz.get(v).copied().unwrap_or(0.0)] {
            nrm_bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
    let bv_nrm = push_bv(&mut bin, &mut bvs, &nrm_bytes, Some(34962));
    let acc_nrm = accs.len();
    accs.push(format!("{{\"bufferView\":{bv_nrm},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC3\"}}"));

    let mut prim_attrs = vec![format!("\"POSITION\":{acc_pos}"), format!("\"NORMAL\":{acc_nrm}")];

    // 3. Optional UV0 (glTF counts V downwards) and MikkTSpace tangents. With V up in `uvs`, the
    //    bitangent `w * cross(normal, tangent)` points to the top of the image, as glTF expects.
    if let (Some(uvs), Some(tangents)) = (&verts.uvs, &verts.tangents) {
        let mut b = Vec::with_capacity(vc * 8);
        for uv in uvs { b.extend_from_slice(&uv[0].to_le_bytes()); b.extend_from_slice(&(1.0 - uv[1]).to_le_bytes()); }
        let bv = push_bv(&mut bin, &mut bvs, &b, Some(34962));
        let acc = accs.len();
        accs.push(format!("{{\"bufferView\":{bv},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC2\"}}"));
        prim_attrs.push(format!("\"TEXCOORD_0\":{acc}"));

        let mut b = Vec::with_capacity(vc * 16);
        for t in tangents { for c in t { b.extend_from_slice(&c.to_le_bytes()); } }
        let bv = push_bv(&mut bin, &mut bvs, &b, Some(34962));
        let acc = accs.len();
        accs.push(format!("{{\"bufferView\":{bv},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC4\"}}"));
        prim_attrs.push(format!("\"TANGENT\":{acc}"));
    }

    // 4. Optional COLOR_0
    if let Some(cols) = mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::COLOR0) {
        if cols.len() == mesh_vc {
            let mut b = Vec::with_capacity(vc * 16);
            for v in source() { for k in 0..4 { b.extend_from_slice(&cols[v][k].to_le_bytes()); } }
            let bv = push_bv(&mut bin, &mut bvs, &b, Some(34962));
            let acc = accs.len();
            accs.push(format!("{{\"bufferView\":{bv},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC4\"}}"));
            prim_attrs.push(format!("\"COLOR_0\":{acc}"));
        }
    }

    // 5. Optional Skin JOINTS_0 & WEIGHTS_0
    let has_skin_attrs = match (
        mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4),
        mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4),
    ) {
        (Some(AttrColumn::U16x4(ji)), Some(wi)) if ji.len() == mesh_vc && wi.len() == mesh_vc => {
            let mut jb = Vec::with_capacity(vc * 8);
            for v in source() { for k in 0..4 { jb.extend_from_slice(&ji[v][k].to_le_bytes()); } }
            let bv_j = push_bv(&mut bin, &mut bvs, &jb, Some(34962));
            let acc_j = accs.len();
            accs.push(format!("{{\"bufferView\":{bv_j},\"componentType\":5123,\"count\":{vc},\"type\":\"VEC4\"}}"));
            prim_attrs.push(format!("\"JOINTS_0\":{acc_j}"));

            let mut wb = Vec::with_capacity(vc * 16);
            for v in source() { for k in 0..4 { wb.extend_from_slice(&wi[v][k].to_le_bytes()); } }
            let bv_w = push_bv(&mut bin, &mut bvs, &wb, Some(34962));
            let acc_w = accs.len();
            accs.push(format!("{{\"bufferView\":{bv_w},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC4\"}}"));
            prim_attrs.push(format!("\"WEIGHTS_0\":{acc_w}"));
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
            for (bi, b) in skel.bones.iter().enumerate() {
                let rel_pos = if let Some(p) = b.parent {
                    let ph = skel.bones[p as usize].head;
                    [b.head[0] - ph[0], b.head[1] - ph[1], b.head[2] - ph[2]]
                } else {
                    b.head
                };
                let ch_str = if children[bi].is_empty() {
                    String::new()
                } else {
                    let list: Vec<String> = children[bi].iter().map(|c| c.to_string()).collect();
                    format!(",\"children\":[{}]", list.join(","))
                };
                nodes.push(format!(
                    "{{\"name\":\"{}\",\"translation\":[{},{},{}],\"extras\":{{\"tail\":[{},{},{}],\"roll\":{}}}{ch_str}}}",
                    json_escape(&b.name),
                    rel_pos[0], rel_pos[1], rel_pos[2],
                    b.tail[0], b.tail[1], b.tail[2],
                    b.roll
                ));
            }
            // Inverse Bind Matrices (column-major 4x4 translation = -head)
            let mut ibm_bytes = Vec::with_capacity(nb * 64);
            for b in &skel.bones {
                let m: [f32; 16] = [
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -b.head[0], -b.head[1], -b.head[2], 1.0,
                ];
                for val in m { ibm_bytes.extend_from_slice(&val.to_le_bytes()); }
            }
            let bv_ibm = push_bv(&mut bin, &mut bvs, &ibm_bytes, None);
            let acc_ibm = accs.len();
            accs.push(format!("{{\"bufferView\":{bv_ibm},\"componentType\":5126,\"count\":{nb},\"type\":\"MAT4\"}}"));
            let j_list: Vec<String> = (0..nb).map(|i| (base_node + i).to_string()).collect();
            skins_json = format!(",\"skins\":[{{\"name\":\"{}\",\"inverseBindMatrices\":{acc_ibm},\"joints\":[{}]}}]", json_escape(&skel.name), j_list.join(","));

            // Serialize RigActions as glTF `animations`!
            if !actions.is_empty() {
                let mut anim_entries = Vec::new();
                for act in actions {
                    let mut channels = Vec::new();
                    let mut samplers = Vec::new();
                    // Group flat RigAction keyframes by bone_id for glTF channels
                    let mut grouped: BTreeMap<u16, Vec<&BoneKeyframe>> = BTreeMap::new();
                    for kf in &act.keyframes {
                        grouped.entry(kf.bone_id).or_default().push(kf);
                    }
                    for (bone_idx, kfs) in grouped {
                        if (bone_idx as usize) >= nb || kfs.is_empty() { continue; }
                        let mut tb = Vec::with_capacity(kfs.len() * 4);
                        let mut rb = Vec::with_capacity(kfs.len() * 16);
                        let mut trb = Vec::with_capacity(kfs.len() * 12);
                        let (mut tmin, mut tmax) = (f32::INFINITY, f32::NEG_INFINITY);
                        let rest_rel = if let Some(p) = skel.bones[bone_idx as usize].parent {
                            let ph = skel.bones[p as usize].head;
                            let h = skel.bones[bone_idx as usize].head;
                            [h[0] - ph[0], h[1] - ph[1], h[2] - ph[2]]
                        } else {
                            skel.bones[bone_idx as usize].head
                        };
                        for kf in &kfs {
                            let sec = kf.time;
                            tmin = tmin.min(sec); tmax = tmax.max(sec);
                            tb.extend_from_slice(&sec.to_le_bytes());
                            for c in kf.rotation { rb.extend_from_slice(&c.to_le_bytes()); }
                            for k in 0..3 { trb.extend_from_slice(&(rest_rel[k] + kf.location[k]).to_le_bytes()); }
                        }
                        let bv_t = push_bv(&mut bin, &mut bvs, &tb, None);
                        let acc_t = accs.len();
                        accs.push(format!("{{\"bufferView\":{bv_t},\"componentType\":5126,\"count\":{},\"type\":\"SCALAR\",\"min\":[{tmin}],\"max\":[{tmax}]}}", kfs.len()));

                        let bv_r = push_bv(&mut bin, &mut bvs, &rb, None);
                        let acc_r = accs.len();
                        accs.push(format!("{{\"bufferView\":{bv_r},\"componentType\":5126,\"count\":{},\"type\":\"VEC4\"}}", kfs.len()));
                        let samp_r = samplers.len();
                        samplers.push(format!("{{\"input\":{acc_t},\"interpolation\":\"LINEAR\",\"output\":{acc_r}}}"));
                        channels.push(format!("{{\"sampler\":{samp_r},\"target\":{{\"node\":{},\"path\":\"rotation\"}}}}", base_node + bone_idx as usize));

                        let bv_tr = push_bv(&mut bin, &mut bvs, &trb, None);
                        let acc_tr = accs.len();
                        accs.push(format!("{{\"bufferView\":{bv_tr},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}}", kfs.len()));
                        let samp_tr = samplers.len();
                        samplers.push(format!("{{\"input\":{acc_t},\"interpolation\":\"LINEAR\",\"output\":{acc_tr}}}"));
                        channels.push(format!("{{\"sampler\":{samp_tr},\"target\":{{\"node\":{},\"path\":\"translation\"}}}}", base_node + bone_idx as usize));
                    }
                    if !channels.is_empty() {
                        anim_entries.push(format!(
                            "{{\"name\":\"{}\",\"channels\":[{}],\"samplers\":[{}]}}",
                            json_escape(&act.name), channels.join(","), samplers.join(",")
                        ));
                    }
                }
                if !anim_entries.is_empty() {
                    anims_json = format!(",\"animations\":[{}]", anim_entries.join(","));
                }
            }
        } else {
            nodes.push(format!("{{\"name\":\"{}\",\"mesh\":0}}", json_escape(&mesh.name)));
        }
    } else {
        nodes.push(format!("{{\"name\":\"{}\",\"mesh\":0}}", json_escape(&mesh.name)));
    }

    // 7. Optional embedded PBR textures (glTF 2.0 PNG or Khronos `EXT_texture_webp`!)
    let mut extensions_json = String::new();
    let mut materials_json = String::new();
    let mut textures_json = String::new();
    let mut images_json = String::new();
    let mut prim_mat_suffix = String::new();

    if let Some(set) = pbr {
        let mime = if use_webp { "image/webp" } else { "image/png" };
        let encode_img = |tex: &Tex2D, srgb: bool| -> Vec<u8> {
            let tex = tex.flipped_v();
            if use_webp {
                image_io::encode_webp_lossless(&tex, srgb)
            } else {
                image_io::encode_png(&tex, false, srgb)
            }
        };
        let mut img_entries: Vec<String> = Vec::new();
        let mut tex_entries: Vec<String> = Vec::new();
        let mut push_tex = |bin: &mut Vec<u8>, bvs: &mut Vec<String>, tex: &Tex2D, srgb: bool| -> usize {
            let encoded = encode_img(tex, srgb);
            let bv = push_bv(bin, bvs, &encoded, None);
            let img_idx = img_entries.len();
            img_entries.push(format!("{{\"bufferView\":{bv},\"mimeType\":\"{mime}\"}}"));
            let tex_idx = tex_entries.len();
            if use_webp {
                tex_entries.push(format!("{{\"extensions\":{{\"EXT_texture_webp\":{{\"source\":{img_idx}}}}}}}"));
            } else {
                tex_entries.push(format!("{{\"source\":{img_idx}}}"));
            }
            tex_idx
        };

        let find_custom = |names: &[&str]| -> Option<&Tex2D> {
            set.custom.iter().find_map(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                if names.iter().any(|&n| kl == n) { Some(v) } else { None }
            })
        };
        let opacity_custom = find_custom(&["opacity"]);
        let mut base_for_glb = set.base_color.clone();
        let mut has_alpha = false;
        for (i, p) in base_for_glb.data.iter_mut().enumerate() {
            if let Some(op) = opacity_custom {
                let a = op.data.get(i).map_or(p[3], |o| o[0]).clamp(0.0, 1.0);
                p[3] = a;
            }
            if p[3] < 0.995 {
                has_alpha = true;
            }
        }
        let bc_tex = push_tex(&mut bin, &mut bvs, &base_for_glb, true);
        // glTF standard ORM packing: R = AO, G = Roughness, B = Metallic, A = 1
        let mut orm = Tex2D::new(set.roughness.width, set.roughness.height, [1.0, 0.5, 0.0, 1.0]);
        for i in 0..orm.data.len() {
            let ao = set.ao.data.get(i).map_or(1.0, |p| p[0]);
            let rg = set.roughness.data.get(i).map_or(0.5, |p| p[0]);
            let mt = set.metallic.data.get(i).map_or(0.0, |p| p[0]);
            orm.data[i] = [ao, rg, mt, 1.0];
        }
        let orm_tex = push_tex(&mut bin, &mut bvs, &orm, false);
        let nrm_tex = push_tex(&mut bin, &mut bvs, &set.normal, false);
        let has_emissive = set.emissive.data.iter().any(|p| p[0] > 1e-3 || p[1] > 1e-3 || p[2] > 1e-3);
        let em_part = if has_emissive {
            let em_tex = push_tex(&mut bin, &mut bvs, &set.emissive, true);
            format!(",\"emissiveTexture\":{{\"index\":{em_tex}}},\"emissiveFactor\":[1,1,1]")
        } else {
            String::new()
        };

        let mut used_exts: Vec<&str> = Vec::new();
        let mut req_exts: Vec<&str> = Vec::new();
        if use_webp {
            used_exts.push("EXT_texture_webp");
            req_exts.push("EXT_texture_webp");
        }
        let mut mat_exts: Vec<String> = Vec::new();
        if let Some(coat_tex_data) = find_custom(&["coat", "clearcoat"]) {
            if coat_tex_data.data.iter().any(|p| p[0] > 1e-3) {
                used_exts.push("KHR_materials_clearcoat");
                let cc_tex = push_tex(&mut bin, &mut bvs, coat_tex_data, false);
                let mut cc_fields = format!("\"clearcoatFactor\":1,\"clearcoatTexture\":{{\"index\":{cc_tex}}}");
                if let Some(cr_data) = find_custom(&["coat_roughness", "coat roughness", "clearcoat_roughness"]) {
                    let mut cr_g = Tex2D::new(cr_data.width, cr_data.height, [0.0, 0.1, 0.0, 1.0]);
                    for (dst, src) in cr_g.data.iter_mut().zip(cr_data.data.iter()) {
                        let v = src[0].clamp(0.0, 1.0);
                        *dst = [v, v, v, 1.0];
                    }
                    let cr_tex = push_tex(&mut bin, &mut bvs, &cr_g, false);
                    cc_fields.push_str(&format!(
                        ",\"clearcoatRoughnessFactor\":1,\"clearcoatRoughnessTexture\":{{\"index\":{cr_tex}}}"
                    ));
                } else {
                    cc_fields.push_str(",\"clearcoatRoughnessFactor\":0.1");
                }
                mat_exts.push(format!("\"KHR_materials_clearcoat\":{{{cc_fields}}}"));
            }
        }
        if let Some(sheen_data) = find_custom(&["sheen", "fuzz"]) {
            if sheen_data.data.iter().any(|p| p[0] > 1e-3) {
                used_exts.push("KHR_materials_sheen");
                let sh_tex = push_tex(&mut bin, &mut bvs, sheen_data, true);
                mat_exts.push(format!(
                    "\"KHR_materials_sheen\":{{\"sheenColorFactor\":[1,1,1],\"sheenRoughnessFactor\":0.5,\"sheenColorTexture\":{{\"index\":{sh_tex}}}}}"
                ));
            }
        }
        // No glTF extension covers subsurface yet: KHR_materials_diffuse_transmission is for thin sheets and would make
        // a solid object translucent. `extras` keeps the painted weight for readers that look for it (red channel).
        let extras_part = match find_custom(&["subsurface"]) {
            Some(sss) if sss.data.iter().any(|p| p[0] > 1e-3) => {
                let sss_tex = push_tex(&mut bin, &mut bvs, sss, false);
                format!(",\"extras\":{{\"open_pbr_surface\":{{\"subsurface_weight\":1,\"subsurface_weight_texture\":{{\"index\":{sss_tex}}}}}}}")
            }
            _ => String::new(),
        };
        let mat_ext_part = if mat_exts.is_empty() {
            String::new()
        } else {
            format!(",\"extensions\":{{{}}}", mat_exts.join(","))
        };
        let alpha_part = if has_alpha { ",\"alphaMode\":\"BLEND\"" } else { "" };

        let mat_name = mesh.material_names.first().map(|s| s.as_str()).unwrap_or("Material");
        if !used_exts.is_empty() {
            let u_json: Vec<String> = used_exts.iter().map(|e| format!("\"{e}\"")).collect();
            let r_part = if req_exts.is_empty() {
                String::new()
            } else {
                let r_json: Vec<String> = req_exts.iter().map(|e| format!("\"{e}\"")).collect();
                format!(",\"extensionsRequired\":[{}]", r_json.join(","))
            };
            extensions_json = format!(",\"extensionsUsed\":[{}]{r_part}", u_json.join(","));
        }
        images_json = format!(",\"images\":[{}]", img_entries.join(","));
        textures_json = format!(",\"textures\":[{}]", tex_entries.join(","));
        materials_json = format!(
            ",\"materials\":[{{\"name\":\"{}\",\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":{bc_tex}}},\"metallicRoughnessTexture\":{{\"index\":{orm_tex}}},\"metallicFactor\":1,\"roughnessFactor\":1}},\"occlusionTexture\":{{\"index\":{orm_tex}}},\"normalTexture\":{{\"index\":{nrm_tex}}}{em_part}{alpha_part}{mat_ext_part}{extras_part}}}]",
            json_escape(mat_name)
        );
        prim_mat_suffix = ",\"material\":0".to_string();
    }

    while bin.len() % 4 != 0 { bin.push(0); }
    let roots_str: Vec<String> = scene_roots.iter().map(|r| r.to_string()).collect();
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"dittomesh\"}}{extensions_json},\"scene\":0,\"scenes\":[{{\"nodes\":[{}]}}],\"nodes\":[{}],\"meshes\":[{{\"name\":\"{}\",\"primitives\":[{{\"attributes\":{{{}}},\"indices\":{acc_idx}{prim_mat_suffix}}}]}}]{materials_json}{textures_json}{images_json}{skins_json}{anims_json},\"buffers\":[{{\"byteLength\":{}}}],\"bufferViews\":[{}],\"accessors\":[{}]}}",
        roots_str.join(","),
        nodes.join(","),
        json_escape(&mesh.name),
        prim_attrs.join(","),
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

/// Imports a full **glTF 2.0 `.glb`** binary into `SceneAsset { mesh, skeleton, actions }`!
pub fn import_glb_scene(bytes: &[u8]) -> Result<SceneAsset, String> {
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

    let read_acc_slice = |acc_idx: usize| -> Result<(&[u8], usize, u32, usize), String> {
        let acc = accs.get(acc_idx).ok_or("accessor OOB")?;
        let bv_i = acc.get("bufferView").and_then(Json::as_usize).ok_or("missing bufferView")?;
        let bv = bvs.get(bv_i).ok_or("bufferView OOB")?;
        let bv_off = bv.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let acc_off = acc.get("byteOffset").and_then(Json::as_usize).unwrap_or(0);
        let count = acc.get("count").and_then(Json::as_usize).unwrap_or(0);
        let ctype = acc.get("componentType").and_then(Json::as_usize).unwrap_or(5126) as u32;
        let stride = bv.get("byteStride").and_then(Json::as_usize).unwrap_or(0);
        let start = bv_off.checked_add(acc_off).ok_or("accessor offset overflow")?;
        if start > bin.len() { return Err("accessor offset OOB".into()); }
        Ok((&bin[start..], count, ctype, stride))
    };

    let read_f32s = |acc_idx: usize, comps: usize| -> Result<Vec<f32>, String> {
        let (sl, cnt, _, stride) = read_acc_slice(acc_idx)?;
        let step = if stride > 0 { stride } else { comps * 4 };
        let req_bytes = cnt.saturating_sub(1).checked_mul(step).and_then(|v| v.checked_add(comps * 4)).unwrap_or(usize::MAX);
        if cnt > 0 && req_bytes > sl.len() { return Err("truncated float accessor".into()); }
        let mut out = Vec::with_capacity(cnt * comps);
        for i in 0..cnt {
            let base = i * step;
            for k in 0..comps {
                let o = base + k * 4;
                out.push(f32::from_le_bytes(sl[o..o + 4].try_into().unwrap()));
            }
        }
        Ok(out)
    };

    let meshes = root.get("meshes").and_then(Json::as_arr).ok_or("missing meshes")?;
    let m0 = meshes.first().ok_or("empty meshes")?;
    let m_name = m0.get("name").and_then(Json::as_str).unwrap_or("GltfMesh").to_string();
    let prim = m0.get("primitives").and_then(Json::as_arr).and_then(|a| a.first()).ok_or("missing primitive")?;
    let attrs = prim.get("attributes").ok_or("missing attributes")?;

    let pos_acc = attrs.get("POSITION").and_then(Json::as_usize).ok_or("missing POSITION")?;
    let pos_xyz = read_f32s(pos_acc, 3)?;
    let vc = pos_xyz.len() / 3;

    let indices: Vec<u32> = if let Some(ia) = prim.get("indices").and_then(Json::as_usize) {
        let (sl, cnt, ctype, _) = read_acc_slice(ia)?;
        let elem_sz = match ctype { 5125 => 4usize, 5123 => 2, 5121 => 1, _ => return Err(format!("unsupported index componentType {ctype}")) };
        if cnt.checked_mul(elem_sz).is_none_or(|b| b > sl.len()) { return Err("truncated index accessor".into()); }
        let mut idx = Vec::with_capacity(cnt);
        match ctype {
            5125 => for i in 0..cnt { idx.push(u32::from_le_bytes(sl[i * 4..i * 4 + 4].try_into().unwrap())); },
            5123 => for i in 0..cnt { idx.push(u16::from_le_bytes([sl[i * 2], sl[i * 2 + 1]]) as u32); },
            5121 => for i in 0..cnt { idx.push(sl[i] as u32); },
            _ => unreachable!(),
        }
        if idx.iter().any(|&v| v as usize >= vc) { return Err("GLB vertex index out of bounds".into()); }
        idx
    } else {
        (0..vc as u32).collect()
    };

    let mut mesh = Mesh::from_triangles(m_name, &pos_xyz, &indices);
    if let Some(na) = attrs.get("NORMAL").and_then(Json::as_usize) {
        if let Ok(nrms) = read_f32s(na, 3) {
            if nrms.len() == vc * 3 {
                for v in 0..vc { mesh.geom.nx[v] = nrms[v * 3]; mesh.geom.ny[v] = nrms[v * 3 + 1]; mesh.geom.nz[v] = nrms[v * 3 + 2]; }
            }
        }
    }
    if let Some(ua) = attrs.get("TEXCOORD_0").and_then(Json::as_usize) {
        if let Ok(uvs) = read_f32s(ua, 2) {
            if uvs.len() == vc * 2 {
                let v2: Vec<[f32; 2]> = (0..vc).map(|i| [uvs[i * 2], 1.0 - uvs[i * 2 + 1]]).collect(); // V up
                mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(v2));
            }
        }
    }
    if let Some(ca) = attrs.get("COLOR_0").and_then(Json::as_usize) {
        if let Ok(cols) = read_f32s(ca, 4) {
            if cols.len() == vc * 4 {
                let v4: Vec<[f32; 4]> = (0..vc).map(|i| [cols[i * 4], cols[i * 4 + 1], cols[i * 4 + 2], cols[i * 4 + 3]]).collect();
                mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(v4));
            }
        }
    }
    if let Some(ja) = attrs.get("JOINTS_0").and_then(Json::as_usize) {
        let (sl, cnt, ctype, stride) = read_acc_slice(ja)?;
        let elem_w = if ctype == 5123 { 8usize } else { 4 };
        let step = if stride > 0 { stride } else { elem_w };
        let req = cnt.saturating_sub(1).checked_mul(step).and_then(|v| v.checked_add(elem_w)).unwrap_or(usize::MAX);
        if cnt > 0 && req > sl.len() { return Err("truncated JOINTS_0 accessor".into()); }
        let mut j4 = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let b = i * step;
            let row = if ctype == 5123 {
                [
                    u16::from_le_bytes([sl[b], sl[b + 1]]),
                    u16::from_le_bytes([sl[b + 2], sl[b + 3]]),
                    u16::from_le_bytes([sl[b + 4], sl[b + 5]]),
                    u16::from_le_bytes([sl[b + 6], sl[b + 7]]),
                ]
            } else {
                [sl[b] as u16, sl[b + 1] as u16, sl[b + 2] as u16, sl[b + 3] as u16]
            };
            j4.push(row);
        }
        if j4.len() == vc {
            mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_INDICES4.to_string()), AttrColumn::U16x4(j4));
        }
    }
    if let Some(wa) = attrs.get("WEIGHTS_0").and_then(Json::as_usize) {
        if let Ok(wts) = read_f32s(wa, 4) {
            if wts.len() == vc * 4 {
                let v4: Vec<[f32; 4]> = (0..vc).map(|i| [wts[i * 4], wts[i * 4 + 1], wts[i * 4 + 2], wts[i * 4 + 3]]).collect();
                mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SKIN_WEIGHTS4.to_string()), AttrColumn::Vec4(v4));
            }
        }
    }

    // Reconstruct Skeleton & RigActions if `skins` exists!
    let mut skeleton = None;
    let mut actions = Vec::new();
    let mut node_to_bone: BTreeMap<usize, u16> = BTreeMap::new();
    let mut bone_rest_rel: Vec<[f32; 3]> = Vec::new();

    if let (Some(nodes), Some(skins)) = (root.get("nodes").and_then(Json::as_arr), root.get("skins").and_then(Json::as_arr)) {
        if let Some(skin) = skins.first() {
            let sname = skin.get("name").and_then(Json::as_str).unwrap_or("Skeleton");
            let joints: Vec<usize> = skin.get("joints").and_then(Json::as_arr)
                .map(|a| a.iter().filter_map(Json::as_usize).collect())
                .unwrap_or_default();
            let mut parent_node: BTreeMap<usize, usize> = BTreeMap::new();
            for (ni, nd) in nodes.iter().enumerate() {
                if let Some(chs) = nd.get("children").and_then(Json::as_arr) {
                    for c in chs {
                        if let Some(ci) = c.as_usize() { parent_node.insert(ci, ni); }
                    }
                }
            }
            let ibms: Vec<f32> = skin.get("inverseBindMatrices").and_then(Json::as_usize)
                .and_then(|ia| read_f32s(ia, 16).ok())
                .unwrap_or_default();

            let mut skel = Skeleton::new(sname);
            for (ji, &nid) in joints.iter().enumerate() {
                node_to_bone.insert(nid, ji as u16);
            }
            for (ji, &nid) in joints.iter().enumerate() {
                let nd = &nodes[nid];
                let bname = nd.get("name").and_then(Json::as_str).unwrap_or("Bone");
                let parent_b = parent_node.get(&nid).and_then(|pn| node_to_bone.get(pn).copied());
                let head = if ibms.len() >= (ji + 1) * 16 {
                    [-ibms[ji * 16 + 12], -ibms[ji * 16 + 13], -ibms[ji * 16 + 14]]
                } else {
                    nd.get("translation").and_then(Json::as_arr)
                        .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32])
                        .unwrap_or([0.0; 3])
                };
                let tail = nd.get("extras").and_then(|e| e.get("tail")).and_then(Json::as_arr)
                    .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32])
                    .unwrap_or([head[0], head[1] + 0.25, head[2]]);
                let roll = nd.get("extras").and_then(|e| e.get("roll")).and_then(Json::as_f64).unwrap_or(0.0) as f32;
                let rel = nd.get("translation").and_then(Json::as_arr)
                    .map(|a| [a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32])
                    .unwrap_or([0.0; 3]);
                bone_rest_rel.push(rel);
                skel.add_bone(bname, parent_b, head, tail, roll);
            }
            skeleton = Some(skel);
        }
    }

    if let Some(anims) = root.get("animations").and_then(Json::as_arr) {
        for an in anims {
            let aname = an.get("name").and_then(Json::as_str).unwrap_or("Action");
            let mut act = RigAction::new(aname);
            let samplers = an.get("samplers").and_then(Json::as_arr).unwrap_or(&[]);
            let channels = an.get("channels").and_then(Json::as_arr).unwrap_or(&[]);
            // Collect per-bone keyframes keyed by timestamp index
            let mut bone_kfs: BTreeMap<u16, Vec<BoneKeyframe>> = BTreeMap::new();
            for ch in channels {
                let Some(si) = ch.get("sampler").and_then(Json::as_usize) else { continue; };
                let Some(samp) = samplers.get(si) else { continue; };
                let Some(tgt) = ch.get("target") else { continue; };
                let Some(nid) = tgt.get("node").and_then(Json::as_usize) else { continue; };
                let Some(&bi) = node_to_bone.get(&nid) else { continue; };
                let path = tgt.get("path").and_then(Json::as_str).unwrap_or("");
                let (Some(in_acc), Some(out_acc)) = (samp.get("input").and_then(Json::as_usize), samp.get("output").and_then(Json::as_usize)) else { continue; };
                let times = read_f32s(in_acc, 1).unwrap_or_default();
                let entry = bone_kfs.entry(bi).or_insert_with(|| {
                    times.iter().map(|&t| BoneKeyframe {
                        time: t,
                        bone_id: bi,
                        location: [0.0; 3],
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        scale: [1.0; 3],
                        interp: KeyframeInterp::Linear,
                    }).collect()
                });
                match path {
                    "rotation" => {
                        if let Ok(rots) = read_f32s(out_acc, 4) {
                            for (k, kf) in entry.iter_mut().enumerate() {
                                if (k + 1) * 4 <= rots.len() {
                                    kf.rotation = [rots[k * 4], rots[k * 4 + 1], rots[k * 4 + 2], rots[k * 4 + 3]];
                                }
                            }
                        }
                    }
                    "translation" => {
                        if let Ok(trs) = read_f32s(out_acc, 3) {
                            let rest = bone_rest_rel.get(bi as usize).copied().unwrap_or([0.0; 3]);
                            for (k, kf) in entry.iter_mut().enumerate() {
                                if (k + 1) * 3 <= trs.len() {
                                    kf.location = [trs[k * 3] - rest[0], trs[k * 3 + 1] - rest[1], trs[k * 3 + 2] - rest[2]];
                                }
                            }
                        }
                    }
                    "scale" => {
                        if let Ok(scs) = read_f32s(out_acc, 3) {
                            for (k, kf) in entry.iter_mut().enumerate() {
                                if (k + 1) * 3 <= scs.len() {
                                    kf.scale = [scs[k * 3], scs[k * 3 + 1], scs[k * 3 + 2]];
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (_bi, kfs) in bone_kfs {
                for kf in kfs {
                    act.add_keyframe(kf.time, kf.bone_id, kf.location, kf.rotation, kf.scale, kf.interp);
                }
            }
            actions.push(act);
        }
    }

    let mut material_names = Vec::new();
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
        tex.map(|t| t.flipped_v())
    };

    if let Some(mats) = root.get("materials").and_then(Json::as_arr) {
        for (mi, m) in mats.iter().enumerate() {
            let mname = m
                .get("name")
                .and_then(Json::as_str)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("Material_{mi}"));
            material_names.push(mname);
        }
        if let Some(m0) = mats.first() {
            let pbr_obj = m0.get("pbrMetallicRoughness");
            let bc = pbr_obj
                .and_then(|p| p.get("baseColorTexture"))
                .and_then(|t| t.get("index"))
                .and_then(Json::as_usize)
                .and_then(|ti| decode_gltf_tex(ti, true));
            let mr = pbr_obj
                .and_then(|p| p.get("metallicRoughnessTexture"))
                .and_then(|t| t.get("index"))
                .and_then(Json::as_usize)
                .and_then(|ti| decode_gltf_tex(ti, false));
            let occ = m0
                .get("occlusionTexture")
                .and_then(|t| t.get("index"))
                .and_then(Json::as_usize)
                .and_then(|ti| decode_gltf_tex(ti, false));
            let nrm = m0
                .get("normalTexture")
                .and_then(|t| t.get("index"))
                .and_then(Json::as_usize)
                .and_then(|ti| decode_gltf_tex(ti, false));
            let em = m0
                .get("emissiveTexture")
                .and_then(|t| t.get("index"))
                .and_then(Json::as_usize)
                .and_then(|ti| decode_gltf_tex(ti, true));

            if let Some(ref sample) = bc.as_ref().or(mr.as_ref()).or(nrm.as_ref()).or(em.as_ref()) {
                let mut set = PbrTextureSet::new(sample.width, sample.height);
                if let Some(t) = bc {
                    set.base_color = t;
                }
                if let Some(ref mtex) = mr {
                    let mut mt = Tex2D::new(mtex.width, mtex.height, [0.0, 0.0, 0.0, 1.0]);
                    let mut rg = Tex2D::new(mtex.width, mtex.height, [0.5, 0.5, 0.5, 1.0]);
                    for i in 0..mtex.data.len() {
                        let r_val = mtex.data[i][1];
                        let m_val = mtex.data[i][2];
                        rg.data[i] = [r_val, r_val, r_val, 1.0];
                        mt.data[i] = [m_val, m_val, m_val, 1.0];
                    }
                    set.metallic = mt;
                    set.roughness = rg;
                }
                if let Some(ref otex) = occ {
                    let mut ao = Tex2D::new(otex.width, otex.height, [1.0, 1.0, 1.0, 1.0]);
                    for i in 0..otex.data.len() {
                        let a_val = otex.data[i][0];
                        ao.data[i] = [a_val, a_val, a_val, 1.0];
                    }
                    set.ao = ao;
                }
                if let Some(t) = nrm {
                    set.normal = t;
                }
                if let Some(t) = em {
                    set.emissive = t;
                }
                if let Some(exts) = m0.get("extensions") {
                    if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                        let cf = cc.get("clearcoatFactor").and_then(Json::as_f64).map_or(0.0, |v| v as f32);
                        if let Some(ct) = cc
                            .get("clearcoatTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, false))
                        {
                            let mut coat = Tex2D::new(ct.width, ct.height, [0.0, 0.0, 0.0, 1.0]);
                            for (dst, src) in coat.data.iter_mut().zip(ct.data.iter()) {
                                let v = (src[0] * cf).clamp(0.0, 1.0);
                                *dst = [v, v, v, 1.0];
                            }
                            set.custom.insert("coat".to_string(), coat);
                        } else if cf > 1e-4 {
                            set.custom.insert("coat".to_string(), Tex2D::new(set.base_color.width, set.base_color.height, [cf, cf, cf, 1.0]));
                        }
                        let crf = cc.get("clearcoatRoughnessFactor").and_then(Json::as_f64).map_or(0.1, |v| v as f32);
                        if let Some(crt) = cc
                            .get("clearcoatRoughnessTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, false))
                        {
                            let mut cr = Tex2D::new(crt.width, crt.height, [0.1, 0.1, 0.1, 1.0]);
                            for (dst, src) in cr.data.iter_mut().zip(crt.data.iter()) {
                                let v = (src[1] * crf).clamp(0.0, 1.0);
                                *dst = [v, v, v, 1.0];
                            }
                            set.custom.insert("coat_roughness".to_string(), cr);
                        }
                    }
                    if let Some(sh) = exts.get("KHR_materials_sheen") {
                        if let Some(st) = sh
                            .get("sheenColorTexture")
                            .and_then(|t| t.get("index"))
                            .and_then(Json::as_usize)
                            .and_then(|ti| decode_gltf_tex(ti, true))
                        {
                            let mut sheen = Tex2D::new(st.width, st.height, [0.0, 0.0, 0.0, 1.0]);
                            for (dst, src) in sheen.data.iter_mut().zip(st.data.iter()) {
                                let v = src[0].max(src[1]).max(src[2]).clamp(0.0, 1.0);
                                *dst = [v, v, v, 1.0];
                            }
                            set.custom.insert("sheen".to_string(), sheen);
                        }
                    }
                }
                if let Some(sss) = m0.get("extras").and_then(|e| e.get("open_pbr_surface")) {
                    let weight = sss.get("subsurface_weight").and_then(Json::as_f64).map_or(1.0, |v| v as f32);
                    if let Some(st) = sss
                        .get("subsurface_weight_texture")
                        .and_then(|t| t.get("index"))
                        .and_then(Json::as_usize)
                        .and_then(|ti| decode_gltf_tex(ti, false))
                    {
                        let mut subsurface = Tex2D::new(st.width, st.height, [0.0, 0.0, 0.0, 1.0]);
                        for (dst, src) in subsurface.data.iter_mut().zip(st.data.iter()) {
                            let v = (src[0] * weight).clamp(0.0, 1.0);
                            *dst = [v, v, v, 1.0];
                        }
                        set.custom.insert("subsurface".to_string(), subsurface);
                    }
                }
                if m0.get("alphaMode").and_then(Json::as_str).is_some_and(|m| m != "OPAQUE") {
                    let mut op = Tex2D::new(set.base_color.width, set.base_color.height, [1.0, 1.0, 1.0, 1.0]);
                    for (dst, src) in op.data.iter_mut().zip(set.base_color.data.iter()) {
                        *dst = [src[3], src[3], src[3], 1.0];
                    }
                    set.custom.insert("opacity".to_string(), op);
                }
                pbr_textures = Some(set);
            }
        }
    }
    mesh.material_names = material_names.clone();
    Ok(SceneAsset { mesh, skeleton, actions, material_names, pbr_textures })
}

// ============================================================================
// 2. OpenUSD ASCII (`.usda`) Export & Import (Mesh + Normals + UVs + Skeleton!)
// ============================================================================

/// Exports `Mesh` (plus optional `Skeleton`) as standard **OpenUSD ASCII (`.usda` v1.0)**!
pub fn export_usda(mesh: &Mesh, skeleton: Option<&Skeleton>) -> String {
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    let mut out = String::with_capacity(vc * 40 + tc * 20 + 512);
    out.push_str("#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n\n");
    out.push_str(&format!("def Xform \"Root\"\n{{\n    def Mesh \"{}\"\n    {{\n", mesh.name.replace(' ', "_")));
    out.push_str("        int[] faceVertexCounts = [");
    for t in 0..tc {
        if t > 0 { out.push_str(", "); }
        out.push('3');
    }
    out.push_str("]\n        int[] faceVertexIndices = [");
    for (i, &idx) in g.tri_indices.iter().enumerate() {
        if i > 0 { out.push_str(", "); }
        out.push_str(&idx.to_string());
    }
    out.push_str("]\n        point3f[] points = [");
    for v in 0..vc {
        if v > 0 { out.push_str(", "); }
        out.push_str(&format!("({}, {}, {})", g.px[v], g.py[v], g.pz[v]));
    }
    out.push_str("]\n        normal3f[] normals = [");
    for v in 0..vc {
        if v > 0 { out.push_str(", "); }
        out.push_str(&format!("({}, {}, {})", g.nx[v], g.ny[v], g.nz[v]));
    }
    out.push_str("] (\n            interpolation = \"vertex\"\n        )\n");
    // Per corner when the mesh has corner UVs: per-vertex UVs cannot hold a seam.
    let per_vertex = || mesh.attrs.uv0_vertex().filter(|u| u.len() == vc).map(<[_]>::to_vec);
    let st = match mesh.attrs.uv0_corner() {
        Some(c) if !c.is_empty() => Some((mesh.extract_triangle_uvs(), "faceVarying")),
        _ => per_vertex().map(|u| (u, "vertex")),
    };
    if let Some((uvs, interpolation)) = st {
        out.push_str("        texCoord2f[] primvars:st = [");
        for (i, uv) in uvs.iter().enumerate() {
            if i > 0 { out.push_str(", "); }
            out.push_str(&format!("({}, {})", uv[0], uv[1]));
        }
        out.push_str(&format!("] (\n            interpolation = \"{interpolation}\"\n        )\n"));
    }
    out.push_str("    }\n");
    if let Some(skel) = skeleton {
        if !skel.bones.is_empty() {
            out.push_str(&format!("    def Skeleton \"{}\"\n    {{\n        uniform token[] joints = [", skel.name.replace(' ', "_")));
            for (i, b) in skel.bones.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                out.push_str(&format!("\"{}\"", b.name));
            }
            out.push_str("]\n        uniform matrix4d[] bindTransforms = [");
            for (i, b) in skel.bones.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                out.push_str(&format!("((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), ({}, {}, {}, 1))", b.head[0], b.head[1], b.head[2]));
            }
            out.push_str("]\n    }\n");
        }
    }
    out.push_str("}\n");
    out
}

/// Imports an **OpenUSD ASCII (`.usda`)** file into `SceneAsset` (supports arbitrary n-gons, normals, UVs & `Skeleton`!)
pub fn import_usda(src: &str) -> Result<SceneAsset, String> {
    let extract_bracket = |key: &str| -> Option<String> {
        let p = src.find(key)?;
        let rest = &src[p + key.len()..];
        let eq = rest.find('=')?;
        let after = &rest[eq + 1..];
        let s = after.find('[')?;
        let mut depth = 0i32;
        for (idx, ch) in after[s..].char_indices() {
            if ch == '[' { depth += 1; }
            else if ch == ']' {
                depth -= 1;
                if depth == 0 {
                    return Some(after[s + 1..s + idx].to_string());
                }
            }
        }
        None
    };

    let parse_nums = |s: &str| -> Vec<f32> {
        s.split(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<f32>().ok())
            .collect()
    };

    let pts_raw = extract_bracket("points").ok_or("missing USDA points")?;
    let pts = parse_nums(&pts_raw);
    let fvc_raw = extract_bracket("faceVertexCounts").ok_or("missing USDA faceVertexCounts")?;
    let fvc: Vec<usize> = parse_nums(&fvc_raw).into_iter().map(|v| v as usize).collect();
    let fvi_raw = extract_bracket("faceVertexIndices").ok_or("missing USDA faceVertexIndices")?;
    let fvi: Vec<u32> = parse_nums(&fvi_raw).into_iter().map(|v| v as u32).collect();

    let verts: Vec<[f32; 3]> = pts.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let mut offsets = Vec::with_capacity(fvc.len() + 1);
    let mut flat = Vec::with_capacity(fvi.len());
    offsets.push(0u32);
    let mut cur = 0usize;
    let max_v = verts.len() as u32;
    for cnt in fvc {
        if let Some(end) = cur.checked_add(cnt) {
            if end <= fvi.len() && cnt >= 3 && fvi[cur..end].iter().all(|&vi| vi < max_v) {
                flat.extend_from_slice(&fvi[cur..end]);
                offsets.push(flat.len() as u32);
            }
            cur = end;
        } else {
            break;
        }
    }
    let mut mesh = Mesh::from_polygons("UsdMesh", &verts, &offsets, &flat);
    if let Some(uv_raw) = extract_bracket("primvars:st") {
        let uvs = parse_nums(&uv_raw);
        let after = src.find("primvars:st").and_then(|p| src[p..].find(']').map(|e| &src[p + e..])).unwrap_or("");
        let per_corner = after
            .strip_prefix(']')
            .and_then(|a| a.trim_start().strip_prefix('('))
            .and_then(|a| a.split(')').next())
            .is_some_and(|meta| meta.contains("faceVarying"));
        if per_corner && uvs.len() == flat.len() * 2 {
            let corners: Vec<[f32; 2]> = uvs.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
            attach_polygon_corner_uvs(&mut mesh, verts.len(), &offsets, &flat, &corners);
        } else if uvs.len() == verts.len() * 2 {
            let v2: Vec<[f32; 2]> = uvs.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
            mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(v2));
        }
    }

    let mut skeleton = None;
    if let Some(joints_raw) = extract_bracket("joints") {
        let jnames: Vec<String> = joints_raw.split('"').enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, s)| s.to_string()).collect();
        let binds = extract_bracket("bindTransforms").map(|s| parse_nums(&s)).unwrap_or_default();
        if !jnames.is_empty() {
            let mut skel = Skeleton::new("UsdSkeleton");
            for (i, jn) in jnames.iter().enumerate() {
                let head = if binds.len() >= (i + 1) * 16 {
                    [binds[i * 16 + 12], binds[i * 16 + 13], binds[i * 16 + 14]]
                } else { [0.0; 3] };
                let parent = if i == 0 { None } else { Some((i - 1) as u16) };
                skel.add_bone(jn, parent, head, [head[0], head[1] + 0.25, head[2]], 0.0);
            }
            skeleton = Some(skel);
        }
    }
    Ok(SceneAsset { mesh, skeleton, actions: Vec::new(), material_names: Vec::new(), pbr_textures: None })
}

// ============================================================================
// 3. Autodesk FBX ASCII (`.fbx` v7.4) Export & Import (Mesh + UVs + Skeleton!)
// ============================================================================

/// Exports `Mesh` (plus optional `Skeleton`) as standard **FBX ASCII 7.4 (`.fbx`)**!
pub fn export_fbx_ascii(mesh: &Mesh, skeleton: Option<&Skeleton>) -> String {
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    let mut out = String::with_capacity(vc * 36 + tc * 24 + 512);
    out.push_str("; FBX 7.4.0 project file (generated by dittomesh)\n");
    out.push_str("FBXHeaderExtension: {\n    FBXVersion: 7400\n}\n\nObjects: {\n");
    out.push_str(&format!("    Geometry: 1001, \"Geometry::{}\", \"Mesh\" {{\n", mesh.name));
    out.push_str(&format!("        Vertices: *{} {{\n            a: ", vc * 3));
    for v in 0..vc {
        if v > 0 { out.push(','); }
        out.push_str(&format!("{},{},{}", g.px[v], g.py[v], g.pz[v]));
    }
    out.push_str(&format!("\n        }}\n        PolygonVertexIndex: *{} {{\n            a: ", tc * 3));
    for t in 0..tc {
        if t > 0 { out.push(','); }
        let tb = t * 3;
        let a = g.tri_indices[tb] as i32;
        let b = g.tri_indices[tb + 1] as i32;
        let c = -(g.tri_indices[tb + 2] as i32) - 1; // FBX negative bitwise-NOT marks polygon end!
        out.push_str(&format!("{a},{b},{c}"));
    }
    out.push_str("\n        }\n");
    let tri_uvs = mesh.attrs.uv0_corner().filter(|u| u.len() == tc * 3);
    if let Some(uvs) = tri_uvs {
        out.push_str(&format!(
            "        LayerElementUV: 0 {{\n            MappingInformationType: \"ByPolygonVertex\"\n            ReferenceInformationType: \"Direct\"\n            UV: *{} {{\n                a: ",
            uvs.len() * 2
        ));
        for (i, uv) in uvs.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&format!("{},{}", uv[0], uv[1]));
        }
        out.push_str("\n            }\n        }\n");
    } else if let Some(uvs) = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
        if uvs.len() == vc {
            out.push_str(&format!(
                "        LayerElementUV: 0 {{\n            MappingInformationType: \"ByControlPoint\"\n            ReferenceInformationType: \"Direct\"\n            UV: *{} {{\n                a: ",
                vc * 2
            ));
            for (v, uv) in uvs.iter().enumerate() {
                if v > 0 { out.push(','); }
                out.push_str(&format!("{},{}", uv[0], uv[1]));
            }
            out.push_str("\n            }\n        }\n");
        }
    }
    out.push_str("    }\n");
    if let Some(skel) = skeleton {
        for (bi, b) in skel.bones.iter().enumerate() {
            out.push_str(&format!(
                "    Model: {}, \"Model::{}\", \"LimbNode\" {{\n        Properties70: {{\n            P: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{},{},{}\n        }}\n    }}\n",
                2000 + bi, b.name, b.head[0], b.head[1], b.head[2]
            ));
        }
    }
    out.push_str("}\n");
    out
}

fn fbx_resolve_uv(
    uv_mapping: &str,
    uv_ref: &str,
    uv_raw: &[[f32; 2]],
    uv_idx: &[i32],
    vert_count: usize,
    pvi_len: usize,
    pv_i: usize,
    local_vi: u32,
    local_poly_idx: usize,
) -> [f32; 2] {
    if uv_raw.is_empty() {
        return [0.0, 0.0];
    }
    let indexed = !uv_idx.is_empty() && (uv_ref.is_empty() || uv_ref == "IndexToDirect" || uv_ref == "Index");
    let map_i = match uv_mapping {
        "ByControlPoint" | "ByVertice" => local_vi as usize,
        "ByPolygon" => local_poly_idx,
        "AllSame" => 0,
        "ByPolygonVertex" => pv_i,
        _ => {
            let domain_len = if indexed { uv_idx.len() } else { uv_raw.len() };
            if domain_len == vert_count && domain_len != pvi_len {
                local_vi as usize
            } else {
                pv_i
            }
        }
    };
    let lookup = if indexed {
        uv_idx.get(map_i).copied().unwrap_or(-1)
    } else {
        map_i as i32
    };
    if lookup >= 0 && (lookup as usize) < uv_raw.len() {
        uv_raw[lookup as usize]
    } else {
        [0.0, 0.0]
    }
}

/// Expands polygon-corner UVs (`len == flat.len()`) into exact triangle-corner UVs (`len == tri_count * 3`),
/// preserving per-corner UV seams across shortest-diagonal quad splits and ear-clipped n-gons.
fn expand_polygon_corner_uvs_to_triangles(
    mesh: &Mesh,
    offsets: &[u32],
    flat: &[u32],
    poly_corner_uvs: &[[f32; 2]],
) -> Vec<[f32; 2]> {
    let tc = mesh.geom.tri_count();
    let mut tri_uvs = vec![[0.0f32; 2]; tc * 3];
    if tc == 0 || poly_corner_uvs.len() != flat.len() {
        return tri_uvs;
    }
    let face_count = offsets.len().saturating_sub(1);
    for t in 0..tc {
        let f = mesh.geom.tri_to_face.get(t).copied().unwrap_or(u32::MAX) as usize;
        if f >= face_count {
            continue;
        }
        let beg = offsets[f] as usize;
        let end = (offsets[f + 1] as usize).min(flat.len());
        let tb = t * 3;
        let mut used_mask = 0u64;
        for c in 0..3 {
            let v = mesh.geom.tri_indices[tb + c];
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
                tri_uvs[tb + c] = poly_corner_uvs[k];
            }
        }
    }
    tri_uvs
}

fn attach_polygon_corner_uvs(
    mesh: &mut Mesh,
    vert_count: usize,
    offsets: &[u32],
    flat: &[u32],
    poly_corner_uvs: &[[f32; 2]],
) {
    if poly_corner_uvs.len() != flat.len() || mesh.geom.tri_count() == 0 {
        return;
    }
    let tri_uvs = expand_polygon_corner_uvs_to_triangles(mesh, offsets, flat, poly_corner_uvs);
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

fn fbx_ascii_extract_block(src: &str, open_brace: usize) -> Option<&str> {
    let bytes = src.as_bytes();
    if bytes.get(open_brace) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = open_brace;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            in_str = !in_str;
        } else if !in_str {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&src[open_brace + 1..i]);
                }
            }
        }
        i += 1;
    }
    None
}

fn fbx_ascii_extract_a_in(src: &str, section: &str) -> Option<Vec<f32>> {
    let mut cursor = src;
    while let Some(p) = cursor.find(section) {
        let prev_ok = p == 0
            || !matches!(
                cursor.as_bytes()[p - 1],
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_'
            );
        if prev_ok {
            let rest = &cursor[p + section.len()..];
            let a_pos = rest.find("a:")?;
            let after = &rest[a_pos + 2..];
            let end = after.find('}')?;
            let nums: Vec<f32> = after[..end]
                .split(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            return Some(nums);
        }
        cursor = &cursor[p + section.len()..];
    }
    None
}

fn fbx_ascii_extract_quoted(src: &str, key: &str) -> Option<String> {
    let p = src.find(key)?;
    let rest = &src[p + key.len()..];
    let q0 = rest.find('"')?;
    let after = &rest[q0 + 1..];
    let q1 = after.find('"')?;
    Some(after[..q1].to_string())
}

/// Imports an **FBX ASCII (`.fbx`)** file into `SceneAsset` (decodes n-gon negative-end `PolygonVertexIndex`, UVs, and `LimbNode` Skeleton)!
pub fn import_fbx_ascii(src: &str) -> Result<SceneAsset, String> {
    let v_raw = fbx_ascii_extract_a_in(src, "Vertices:").ok_or("missing FBX Vertices")?;
    let pvi_raw = fbx_ascii_extract_a_in(src, "PolygonVertexIndex:").ok_or("missing FBX PolygonVertexIndex")?;
    let verts: Vec<[f32; 3]> = v_raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

    // Parse all LayerElementUV blocks and pick the lowest-index non-empty UV layer (UV0).
    let mut best_layer_idx = i32::MAX;
    let mut uv_raw: Vec<[f32; 2]> = Vec::new();
    let mut uv_idx: Vec<i32> = Vec::new();
    let mut uv_mapping = String::new();
    let mut uv_ref = String::new();
    let mut uv_cursor = src;
    while let Some(pos) = uv_cursor.find("LayerElementUV:") {
        let after = &uv_cursor[pos + "LayerElementUV:".len()..];
        let Some(brace_rel) = after.find('{') else { break; };
        let layer_idx = after[..brace_rel].trim().parse::<i32>().unwrap_or(0);
        if let Some(block) = fbx_ascii_extract_block(after, brace_rel) {
            if let Some(raw_f) = fbx_ascii_extract_a_in(block, "UV:") {
                if raw_f.len() >= 2 && layer_idx < best_layer_idx {
                    best_layer_idx = layer_idx;
                    uv_raw = raw_f.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
                    uv_idx = fbx_ascii_extract_a_in(block, "UVIndex:")
                        .map(|a| a.into_iter().map(|v| v.round() as i32).collect())
                        .unwrap_or_default();
                    uv_mapping = fbx_ascii_extract_quoted(block, "MappingInformationType:").unwrap_or_default();
                    uv_ref = fbx_ascii_extract_quoted(block, "ReferenceInformationType:").unwrap_or_default();
                }
            }
            uv_cursor = &after[brace_rel + 1..];
        } else {
            break;
        }
    }
    if uv_raw.is_empty() {
        if let Some(raw_f) = fbx_ascii_extract_a_in(src, "UV:") {
            uv_raw = raw_f.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        }
    }

    let mut offsets = vec![0u32];
    let mut flat = Vec::with_capacity(pvi_raw.len());
    let mut corner_uvs: Vec<[f32; 2]> = Vec::with_capacity(pvi_raw.len());
    let mut poly = Vec::new();
    let mut poly_uvs = Vec::new();
    let max_v = verts.len() as u32;
    let pvi_len = pvi_raw.len();
    let mut poly_idx = 0usize;
    for (pv_i, &v) in pvi_raw.iter().enumerate() {
        let iv = v as i32;
        let is_end = iv < 0;
        let local_vi = if is_end { (!iv) as u32 } else { iv as u32 };
        let uv_pt = fbx_resolve_uv(&uv_mapping, &uv_ref, &uv_raw, &uv_idx, verts.len(), pvi_len, pv_i, local_vi, poly_idx);
        poly.push(local_vi);
        poly_uvs.push(uv_pt);
        if is_end {
            if poly.len() >= 3 && poly.iter().all(|&vi| vi < max_v) {
                flat.extend_from_slice(&poly);
                corner_uvs.extend_from_slice(&poly_uvs);
                offsets.push(flat.len() as u32);
            }
            poly.clear();
            poly_uvs.clear();
            poly_idx += 1;
        }
    }
    let mut mesh = Mesh::from_polygons("FbxMesh", &verts, &offsets, &flat);
    if !uv_raw.is_empty() {
        attach_polygon_corner_uvs(&mut mesh, verts.len(), &offsets, &flat, &corner_uvs);
    }

    // Parse any `Model::..., "LimbNode"` entries into a `Skeleton`.
    let mut skel = Skeleton::new("FbxSkeleton");
    let mut cursor = src;
    while let Some(pos) = cursor.find("\"LimbNode\"") {
        let before = &cursor[..pos];
        let bname = before.rsplit("\"Model::").next()
            .and_then(|s| s.split('"').next())
            .unwrap_or("Bone")
            .to_string();
        let after = &cursor[pos..];
        let head = after.find("\"Lcl Translation\"").and_then(|tp| {
            let line = after[tp..].lines().next()?;
            let nums: Vec<f32> = line.split(',').filter_map(|t| t.trim().parse::<f32>().ok()).collect();
            if nums.len() >= 3 { Some([nums[nums.len() - 3], nums[nums.len() - 2], nums[nums.len() - 1]]) } else { None }
        }).unwrap_or([0.0; 3]);
        let parent = if skel.bones.is_empty() { None } else { Some((skel.bones.len() - 1) as u16) };
        skel.add_bone(&bname, parent, head, [head[0], head[1] + 0.25, head[2]], 0.0);
        cursor = &cursor[pos + 10..];
    }
    let skeleton = if skel.bones.is_empty() { None } else { Some(skel) };
    Ok(SceneAsset { mesh, skeleton, actions: Vec::new(), material_names: Vec::new(), pbr_textures: None })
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
    ArrI32(Vec<i32>),
    Other,
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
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
            FbxProp::ArrF64(arr) => {
                out.push(b'd');
                let mut raw = Vec::with_capacity(arr.len() * 8);
                for &v in arr { raw.extend_from_slice(&v.to_le_bytes()); }
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                if compress_arrays && raw.len() > 64 {
                    let z = crate::image_io::zlib_encode_stored(&raw);
                    out.extend_from_slice(&1u32.to_le_bytes());
                    out.extend_from_slice(&(z.len() as u32).to_le_bytes());
                    out.extend_from_slice(&z);
                } else {
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
                    out.extend_from_slice(&raw);
                }
            }
            FbxProp::ArrI32(arr) => {
                out.push(b'i');
                let mut raw = Vec::with_capacity(arr.len() * 4);
                for &v in arr { raw.extend_from_slice(&v.to_le_bytes()); }
                out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
                if compress_arrays && raw.len() > 64 {
                    let z = crate::image_io::zlib_encode_stored(&raw);
                    out.extend_from_slice(&1u32.to_le_bytes());
                    out.extend_from_slice(&(z.len() as u32).to_le_bytes());
                    out.extend_from_slice(&z);
                } else {
                    out.extend_from_slice(&0u32.to_le_bytes());
                    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
                    out.extend_from_slice(&raw);
                }
            }
            FbxProp::Other => {}
        }
    }
    let prop_len = (out.len() - prop_start) as u32;
    if !node.children.is_empty() {
        for ch in &node.children {
            fbx_write_node(out, ch, compress_arrays);
        }
        out.extend_from_slice(&[0u8; 13]); // v7.4 null sentinel
    }
    let end_off = out.len() as u32;
    out[hdr_pos..hdr_pos + 4].copy_from_slice(&end_off.to_le_bytes());
    out[hdr_pos + 4..hdr_pos + 8].copy_from_slice(&(node.props.len() as u32).to_le_bytes());
    out[hdr_pos + 8..hdr_pos + 12].copy_from_slice(&prop_len.to_le_bytes());
}

/// Exports `Mesh` (plus optional `Skeleton`) as standard **Kaydara FBX Binary 7.4 (`.fbx`)**
/// with zlib-compressed vertex/index/UV arrays!
pub fn export_fbx_binary(mesh: &Mesh, skeleton: Option<&Skeleton>) -> Vec<u8> {
    let g = &mesh.geom;
    let vc = g.vertex_count();
    let tc = g.tri_count();
    let mut out = Vec::with_capacity(vc * 32 + tc * 16 + 1024);
    out.extend_from_slice(FBX_BIN_MAGIC);
    out.extend_from_slice(&7400u32.to_le_bytes());

    let mut verts_d = Vec::with_capacity(vc * 3);
    for v in 0..vc {
        verts_d.push(g.px[v] as f64);
        verts_d.push(g.py[v] as f64);
        verts_d.push(g.pz[v] as f64);
    }
    let mut pvi = Vec::with_capacity(tc * 3);
    for t in 0..tc {
        let tb = t * 3;
        pvi.push(g.tri_indices[tb] as i32);
        pvi.push(g.tri_indices[tb + 1] as i32);
        pvi.push(-(g.tri_indices[tb + 2] as i32) - 1);
    }

    let mut geom_children = vec![
        FbxNode { name: "Vertices".into(), props: vec![FbxProp::ArrF64(verts_d)], children: Vec::new() },
        FbxNode { name: "PolygonVertexIndex".into(), props: vec![FbxProp::ArrI32(pvi)], children: Vec::new() },
    ];
    let tri_uvs = mesh.attrs.uv0_corner().filter(|u| u.len() == tc * 3);
    if let Some(uvs) = tri_uvs {
        let mut uv_d = Vec::with_capacity(uvs.len() * 2);
        for uv in uvs { uv_d.push(uv[0] as f64); uv_d.push(uv[1] as f64); }
        geom_children.push(FbxNode {
            name: "LayerElementUV".into(),
            props: vec![FbxProp::I32(0)],
            children: vec![
                FbxNode { name: "MappingInformationType".into(), props: vec![FbxProp::Str("ByPolygonVertex".into())], children: Vec::new() },
                FbxNode { name: "ReferenceInformationType".into(), props: vec![FbxProp::Str("Direct".into())], children: Vec::new() },
                FbxNode { name: "UV".into(), props: vec![FbxProp::ArrF64(uv_d)], children: Vec::new() },
            ],
        });
    } else if let Some(uvs) = mesh.attrs.get_vec2(AttrDomain::Vertex, semantic::UV0) {
        if uvs.len() == vc {
            let mut uv_d = Vec::with_capacity(vc * 2);
            for uv in uvs { uv_d.push(uv[0] as f64); uv_d.push(uv[1] as f64); }
            geom_children.push(FbxNode {
                name: "LayerElementUV".into(),
                props: vec![FbxProp::I32(0)],
                children: vec![
                    FbxNode { name: "MappingInformationType".into(), props: vec![FbxProp::Str("ByControlPoint".into())], children: Vec::new() },
                    FbxNode { name: "ReferenceInformationType".into(), props: vec![FbxProp::Str("Direct".into())], children: Vec::new() },
                    FbxNode { name: "UV".into(), props: vec![FbxProp::ArrF64(uv_d)], children: Vec::new() },
                ],
            });
        }
    }

    let mut obj_children = vec![FbxNode {
        name: "Geometry".into(),
        props: vec![FbxProp::I64(1001), FbxProp::Str(format!("{}\0\x01Geometry", mesh.name)), FbxProp::Str("Mesh".into())],
        children: geom_children,
    }];
    if let Some(skel) = skeleton {
        for (bi, b) in skel.bones.iter().enumerate() {
            obj_children.push(FbxNode {
                name: "Model".into(),
                props: vec![FbxProp::I64(2000 + bi as i64), FbxProp::Str(format!("{}\0\x01Model", b.name)), FbxProp::Str("LimbNode".into())],
                children: vec![FbxNode {
                    name: "Properties70".into(),
                    props: Vec::new(),
                    children: vec![FbxNode {
                        name: "P".into(),
                        props: vec![
                            FbxProp::Str("Lcl Translation".into()),
                            FbxProp::Str("Lcl Translation".into()),
                            FbxProp::Str(String::new()),
                            FbxProp::Str("A".into()),
                            FbxProp::F64(b.head[0] as f64),
                            FbxProp::F64(b.head[1] as f64),
                            FbxProp::F64(b.head[2] as f64),
                        ],
                        children: Vec::new(),
                    }],
                }],
            });
        }
    }

    let hdr_node = FbxNode {
        name: "FBXHeaderExtension".into(),
        props: Vec::new(),
        children: vec![FbxNode { name: "FBXVersion".into(), props: vec![FbxProp::I32(7400)], children: Vec::new() }],
    };
    let objs_node = FbxNode { name: "Objects".into(), props: Vec::new(), children: obj_children };
    fbx_write_node(&mut out, &hdr_node, true);
    fbx_write_node(&mut out, &objs_node, true);
    out.extend_from_slice(&[0u8; 13]); // Root null sentinel
    out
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
            b'C' => { if *pos + 1 > props_end { return Err("truncated C".into()); } *pos += 1; FbxProp::Other }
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
                let s = String::from_utf8_lossy(&b[*pos..*pos + sl]).to_string();
                *pos += sl;
                if code == b'S' { FbxProp::Str(s) } else { FbxProp::Other }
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
                    decoded_owned = crate::image_io::zlib_decode(raw_slice)?;
                    decoded_owned.as_slice()
                } else if encoding == 0 {
                    raw_slice
                } else {
                    return Err(format!("unsupported FBX array encoding {encoding}"));
                };
                match code {
                    b'd' => {
                        if arr_len.checked_mul(8).is_none_or(|n| n > raw.len()) { return Err("truncated f64 FBX array".into()); }
                        let v: Vec<f64> = (0..arr_len).map(|k| f64::from_le_bytes(raw[k * 8..k * 8 + 8].try_into().unwrap())).collect();
                        FbxProp::ArrF64(v)
                    }
                    b'f' => {
                        if arr_len.checked_mul(4).is_none_or(|n| n > raw.len()) { return Err("truncated f32 FBX array".into()); }
                        let v: Vec<f64> = (0..arr_len).map(|k| f32::from_le_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap()) as f64).collect();
                        FbxProp::ArrF64(v)
                    }
                    b'i' => {
                        if arr_len.checked_mul(4).is_none_or(|n| n > raw.len()) { return Err("truncated i32 FBX array".into()); }
                        let v: Vec<i32> = (0..arr_len).map(|k| i32::from_le_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap())).collect();
                        FbxProp::ArrI32(v)
                    }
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

fn fbx_mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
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

fn fbx_mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn fbx_mat4_euler_xyz_deg(deg: [f64; 3]) -> [f64; 16] {
    let (rx, ry, rz) = (deg[0].to_radians(), deg[1].to_radians(), deg[2].to_radians());
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let mx = [1.0, 0.0, 0.0, 0.0,  0.0, cx, sx, 0.0,  0.0, -sx, cx, 0.0,  0.0, 0.0, 0.0, 1.0];
    let my = [cy, 0.0, -sy, 0.0,  0.0, 1.0, 0.0, 0.0,  sy, 0.0, cy, 0.0,  0.0, 0.0, 0.0, 1.0];
    let mz = [cz, sz, 0.0, 0.0,  -sz, cz, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0];
    fbx_mat4_mul(&mz, &fbx_mat4_mul(&my, &mx))
}

fn fbx_mat4_trs(t: [f64; 3], pre_r: [f64; 3], lcl_r: [f64; 3], s: [f64; 3]) -> [f64; 16] {
    let mt = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  t[0], t[1], t[2], 1.0];
    let mr_pre = fbx_mat4_euler_xyz_deg(pre_r);
    let mr_lcl = fbx_mat4_euler_xyz_deg(lcl_r);
    let ms = [s[0], 0.0, 0.0, 0.0,  0.0, s[1], 0.0, 0.0,  0.0, 0.0, s[2], 0.0,  0.0, 0.0, 0.0, 1.0];
    fbx_mat4_mul(&mt, &fbx_mat4_mul(&mr_pre, &fbx_mat4_mul(&mr_lcl, &ms)))
}

fn fbx_mat4_point(m: &[f64; 16], p: [f64; 3]) -> [f32; 3] {
    [
        (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) as f32,
        (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) as f32,
        (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) as f32,
    ]
}

fn fbx_mat4_det3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[9] * m[6])
        - m[4] * (m[1] * m[10] - m[9] * m[2])
        + m[8] * (m[1] * m[6] - m[5] * m[2])
}

fn fbx_prop_f64_triple(pn: &FbxNode) -> Option<[f64; 3]> {
    let mut vals = Vec::new();
    for p in &pn.props {
        match *p {
            FbxProp::F64(v) => vals.push(v),
            FbxProp::I32(v) => vals.push(v as f64),
            _ => {}
        }
    }
    if vals.len() >= 3 {
        let n = vals.len();
        Some([vals[n - 3], vals[n - 2], vals[n - 1]])
    } else {
        None
    }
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

    // 1. Read GlobalSettings UpAxis (2 = Z-up -> convert to Y-up via Rx(-90°)).
    let mut up_axis = 1i32;
    if let Some(gs) = roots.iter().find(|n| n.name == "GlobalSettings") {
        if let Some(p70) = gs.children.iter().find(|n| n.name == "Properties70") {
            for pn in &p70.children {
                if matches!(pn.props.first(), Some(FbxProp::Str(s)) if s == "UpAxis") {
                    if let Some(FbxProp::I32(v)) = pn.props.last() {
                        up_axis = *v;
                    }
                }
            }
        }
    }
    let axis_fix = if up_axis == 2 {
        fbx_mat4_euler_xyz_deg([-90.0, 0.0, 0.0])
    } else {
        fbx_mat4_identity()
    };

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
        lcl_mat: [f64; 16],
        geom_mat: [f64; 16],
    }
    struct FbxClusterInfo {
        id: i64,
        indexes: Vec<i32>,
        weights: Vec<f64>,
        transform_link: Option<[f64; 16]>,
    }

    let mut models: BTreeMap<i64, FbxModelInfo> = BTreeMap::new();
    let mut model_order: Vec<i64> = Vec::new();
    let mut geometries: Vec<&FbxNode> = Vec::new();
    let mut material_id_to_slot: BTreeMap<i64, usize> = BTreeMap::new();
    let mut material_names: Vec<String> = Vec::new();
    let mut skin_ids: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
    let mut clusters: BTreeMap<i64, FbxClusterInfo> = BTreeMap::new();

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
                    if id != 0 { material_id_to_slot.insert(id, slot); }
                }
                "Model" => {
                    let id = fbx_node_id(ch);
                    let mname = fbx_clean_name(ch, "Model");
                    let kind = ch.props.get(2)
                        .and_then(|p| if let FbxProp::Str(s) = p { Some(s.clone()) } else { None })
                        .unwrap_or_default();
                    let mut lcl_t = [0.0f64; 3];
                    let mut pre_r = [0.0f64; 3];
                    let mut lcl_r = [0.0f64; 3];
                    let mut lcl_s = [1.0f64; 3];
                    let mut geo_t = [0.0f64; 3];
                    let mut geo_r = [0.0f64; 3];
                    let mut geo_s = [1.0f64; 3];
                    if let Some(p70) = ch.children.iter().find(|n| n.name == "Properties70") {
                        for pn in &p70.children {
                            let Some(FbxProp::Str(pname)) = pn.props.first() else { continue; };
                            if let Some(v) = fbx_prop_f64_triple(pn) {
                                match pname.as_str() {
                                    "Lcl Translation" => lcl_t = v,
                                    "PreRotation" => pre_r = v,
                                    "Lcl Rotation" => lcl_r = v,
                                    "Lcl Scaling" => lcl_s = v,
                                    "GeometricTranslation" => geo_t = v,
                                    "GeometricRotation" => geo_r = v,
                                    "GeometricScaling" => geo_s = v,
                                    _ => {}
                                }
                            }
                        }
                    }
                    let info = FbxModelInfo {
                        name: mname,
                        kind,
                        lcl_mat: fbx_mat4_trs(lcl_t, pre_r, lcl_r, lcl_s),
                        geom_mat: fbx_mat4_trs(geo_t, [0.0; 3], geo_r, geo_s),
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
                        let mut indexes = Vec::new();
                        let mut weights = Vec::new();
                        let mut transform_link = None;
                        for dc in &ch.children {
                            match dc.name.as_str() {
                                "Indexes" => if let Some(FbxProp::ArrI32(a)) = dc.props.first() { indexes = a.clone(); },
                                "Weights" => if let Some(FbxProp::ArrF64(a)) = dc.props.first() { weights = a.clone(); },
                                "TransformLink" => if let Some(FbxProp::ArrF64(a)) = dc.props.first() {
                                    if a.len() == 16 {
                                        let mut m = [0.0f64; 16];
                                        m.copy_from_slice(a);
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
        if depth > 64 { return fbx_mat4_identity(); }
        let Some(info) = models.get(&id) else { return fbx_mat4_identity(); };
        let parent_m = child_to_parents
            .get(&id)
            .and_then(|ps| ps.iter().copied().find(|pid| models.contains_key(pid)))
            .map(|pid| compute_model_world(pid, models, child_to_parents, cache, depth + 1))
            .unwrap_or_else(fbx_mat4_identity);
        let w = fbx_mat4_mul(&parent_m, &info.lcl_mat);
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
    let mut face_mat_ids: Vec<u32> = Vec::new();
    let mut geom_vert_base: BTreeMap<i64, (usize, usize)> = BTreeMap::new();

    for gnode in &geometries {
        let gid = fbx_node_id(gnode);
        let mut raw_verts: Vec<[f64; 3]> = Vec::new();
        let mut pvi: Vec<i32> = Vec::new();
        let mut uv_best_layer = i32::MAX;
        let mut uv_raw: Vec<[f32; 2]> = Vec::new();
        let mut uv_idx: Vec<i32> = Vec::new();
        let mut uv_mapping = String::new();
        let mut uv_ref = String::new();
        let mut mat_indices: Vec<i32> = Vec::new();
        let mut mat_mapping = String::new();

        for gch in &gnode.children {
            match gch.name.as_str() {
                "Vertices" => {
                    if let Some(FbxProp::ArrF64(a)) = gch.props.first() {
                        raw_verts = a.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                    }
                }
                "PolygonVertexIndex" => {
                    if let Some(FbxProp::ArrI32(a)) = gch.props.first() {
                        pvi = a.clone();
                    }
                }
                "LayerElementUV" => {
                    let layer_idx = match gch.props.first() {
                        Some(FbxProp::I32(v)) => *v,
                        Some(FbxProp::I64(v)) => *v as i32,
                        _ => 0,
                    };
                    let mut cand_raw: Vec<[f32; 2]> = Vec::new();
                    let mut cand_idx: Vec<i32> = Vec::new();
                    let mut cand_mapping = String::new();
                    let mut cand_ref = String::new();
                    for sc in &gch.children {
                        match sc.name.as_str() {
                            "MappingInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { cand_mapping = s.clone(); },
                            "ReferenceInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { cand_ref = s.clone(); },
                            "UV" => if let Some(FbxProp::ArrF64(a)) = sc.props.first() {
                                cand_raw = a.chunks_exact(2).map(|c| [c[0] as f32, c[1] as f32]).collect();
                            },
                            "UVIndex" => if let Some(FbxProp::ArrI32(a)) = sc.props.first() { cand_idx = a.clone(); },
                            _ => {}
                        }
                    }
                    if !cand_raw.is_empty() && layer_idx < uv_best_layer {
                        uv_best_layer = layer_idx;
                        uv_raw = cand_raw;
                        uv_idx = cand_idx;
                        uv_mapping = cand_mapping;
                        uv_ref = cand_ref;
                    }
                }
                "LayerElementMaterial" if mat_indices.is_empty() => {
                    for sc in &gch.children {
                        match sc.name.as_str() {
                            "MappingInformationType" => if let Some(FbxProp::Str(s)) = sc.props.first() { mat_mapping = s.clone(); },
                            "Materials" => if let Some(FbxProp::ArrI32(a)) = sc.props.first() { mat_indices = a.clone(); },
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if raw_verts.is_empty() || pvi.is_empty() {
            continue;
        }

        let owner_model_id = child_to_parents
            .get(&gid)
            .and_then(|ps| ps.iter().copied().find(|pid| models.contains_key(pid)));
        let xform = if let Some(mid) = owner_model_id {
            let wm = compute_model_world(mid, &models, &child_to_parents, &mut world_cache, 0);
            let gm = models[&mid].geom_mat;
            fbx_mat4_mul(&axis_fix, &fbx_mat4_mul(&wm, &gm))
        } else {
            axis_fix
        };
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
        for p in &raw_verts {
            all_verts.push(fbx_mat4_point(&xform, *p));
        }
        geom_vert_base.insert(gid, (v_base, raw_verts.len()));

        let flip_winding = fbx_mat4_det3(&xform) < 0.0;
        let max_local = raw_verts.len() as u32;
        let pvi_len = pvi.len();
        if !uv_raw.is_empty() {
            has_any_uv = true;
        }
        let mut poly: Vec<u32> = Vec::with_capacity(8);
        let mut poly_uvs: Vec<[f32; 2]> = Vec::with_capacity(8);
        let mut local_poly_idx = 0usize;

        for (pv_i, &iv) in pvi.iter().enumerate() {
            let is_end = iv < 0;
            let local_vi = if is_end { (!iv) as u32 } else { iv as u32 };
            let uv_pt = fbx_resolve_uv(
                &uv_mapping,
                &uv_ref,
                &uv_raw,
                &uv_idx,
                raw_verts.len(),
                pvi_len,
                pv_i,
                local_vi,
                local_poly_idx,
            );

            poly.push(local_vi);
            poly_uvs.push(uv_pt);

            if is_end {
                if poly.len() >= 3 && poly.iter().all(|&vi| vi < max_local) {
                    if flip_winding {
                        poly.reverse();
                        poly_uvs.reverse();
                    }
                    for &vi in &poly {
                        flat.push((v_base as u32) + vi);
                    }
                    corner_uvs.extend_from_slice(&poly_uvs);
                    offsets.push(flat.len() as u32);

                    let local_slot = if mat_mapping == "AllSame" {
                        mat_indices.first().copied().unwrap_or(0)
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
                local_poly_idx += 1;
            }
        }
    }

    if all_verts.is_empty() {
        return Err("no Geometry Vertices found in binary FBX".into());
    }
    let mut mesh = Mesh::from_polygons("FbxBinMesh", &all_verts, &offsets, &flat);
    if has_any_uv && corner_uvs.len() == flat.len() {
        attach_polygon_corner_uvs(&mut mesh, all_verts.len(), &offsets, &flat, &corner_uvs);
    }
    if !face_mat_ids.is_empty() && face_mat_ids.len() == mesh.topo.as_ref().map_or(0, |t| t.face_alive.len()) {
        mesh.attrs.columns.insert((AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()), AttrColumn::U32(face_mat_ids));
    }

    // 5. Build real Skeleton hierarchy from LimbNode models + Connections!
    let mut skel = Skeleton::new("FbxBinSkeleton");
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
        for &lid in &limb_ids {
            let m = bone_bind_world.get(&lid).copied().unwrap_or_else(|| {
                compute_model_world(lid, &models, &child_to_parents, &mut world_cache, 0)
            });
            let w = fbx_mat4_mul(&axis_fix, &m);
            head_by_id.insert(lid, [w[12] as f32, w[13] as f32, w[14] as f32]);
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
                    .unwrap_or([head[0], head[1] + 0.25, head[2]]);
                let bidx = skel.add_bone(&models[&lid].name, parent_idx, head, tail, 0.0);
                bone_id_map.insert(lid, bidx);
            }
            remaining = next_rem;
        }

        // 6. Populate real Deformer/Cluster skin weights -> SparseWeightTable -> GPU Top-4!
        let mut sw = crate::rigging::SparseWeightTable::new(all_verts.len());
        let mut any_weights = false;
        for cl in clusters.values() {
            if cl.indexes.is_empty() || cl.weights.is_empty() { continue; }
            let Some(bone_id) = parent_to_children
                .get(&cl.id)
                .and_then(|chs| chs.iter().find_map(|c| bone_id_map.get(c).copied()))
            else { continue; };
            let geom_base = child_to_parents
                .get(&cl.id)
                .and_then(|ps| ps.iter().copied().find(|p| skin_ids.contains(p)))
                .and_then(|sid| child_to_parents.get(&sid))
                .and_then(|ps| ps.iter().find_map(|gid| geom_vert_base.get(gid).copied()))
                .unwrap_or((0, all_verts.len()));
            let n = cl.indexes.len().min(cl.weights.len());
            for k in 0..n {
                let vi = cl.indexes[k];
                let w = cl.weights[k] as f32;
                if vi >= 0 && (vi as usize) < geom_base.1 && w.is_finite() && w > 1e-6 {
                    let gv = geom_base.0 + (vi as usize);
                    let prev = sw.get_weight(gv, bone_id);
                    sw.set_weight(gv, bone_id, (prev + w).min(1.0));
                    any_weights = true;
                }
            }
        }
        if any_weights {
            sw.normalize_all();
            sw.bake_to_gpu_top4(&mut mesh.attrs);
        }
    }

    mesh.material_names = material_names.clone();
    let skeleton = if skel.bones.is_empty() { None } else { Some(skel) };
    Ok(SceneAsset { mesh, skeleton, actions: Vec::new(), material_names, pbr_textures: None })
}

/// Auto-detects **Binary FBX 7.4/7.5+** vs **ASCII FBX** and imports into `SceneAsset`!
pub fn import_fbx_auto(bytes: &[u8]) -> Result<SceneAsset, String> {
    if bytes.len() >= 23 && &bytes[0..23] == FBX_BIN_MAGIC {
        import_fbx_binary(bytes)
    } else {
        let s = std::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in ASCII FBX")?;
        import_fbx_ascii(s)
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
        let glb_webp = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), true);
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
        let glb_png = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), false);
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

        let glb = export_glb_scene_with_pbr(&mesh, None, &[], Some(&set), false);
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
        let path = "F:/zWitchy/3D_1/anglerfish/anglerfish.fbx";
        let bytes = std::fs::read(path).expect("read anglerfish.fbx");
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
        let tex_path = "F:/zWitchy/3D_1/anglerfish/anglerfish_MI_anglerfish_BaseColor.png";
        if let Ok(png_bytes) = std::fs::read(tex_path) {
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
        let dir = "F:/zWitchy/3D_1/anglerfish";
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
