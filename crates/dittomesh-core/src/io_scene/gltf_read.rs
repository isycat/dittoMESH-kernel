//! The nodes of a glTF file: where every mesh, primitive and joint of its scene is.

use std::collections::BTreeMap;

use super::parts::note_parts;
use super::{ImportedPart, Json, attach_face_slots, mat4_det3, mat4_identity, mat4_inverse, mat4_mul, mat4_point};
use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::material_graph::linear_to_srgb;
use crate::rigging::Skeleton;
use crate::scene::Mesh;

type Mat4 = [f64; 16];

/// The numbers of a file.
pub(super) struct Accessors<'a> {
    pub(super) views: &'a [Json],
    pub(super) accessors: &'a [Json],
    pub(super) bin: &'a [u8],
}

/// Values that whole numbers stand for.
#[derive(Clone, Copy, PartialEq)]
enum Whole {
    /// As the accessor says.
    AsStored,
    /// Always a part of one, as for colours and weights.
    Fraction,
}

impl Accessors<'_> {
    /// The bytes from the first element on, how many elements there are, their component type and their stride.
    fn slice(&self, index: usize) -> Result<(&[u8], usize, u32, usize), String> {
        let acc = self.accessors.get(index).ok_or("accessor OOB")?;
        let view = acc.get("bufferView").and_then(Json::as_usize).ok_or("missing bufferView")?;
        let view = self.views.get(view).ok_or("bufferView OOB")?;
        let number = |of: &Json, key: &str| of.get(key).and_then(Json::as_usize).unwrap_or(0);
        let start = number(view, "byteOffset").checked_add(number(acc, "byteOffset")).ok_or("accessor offset overflow")?;
        if start > self.bin.len() {
            return Err("accessor offset OOB".into());
        }
        let kind = acc.get("componentType").and_then(Json::as_usize).unwrap_or(5126) as u32;
        Ok((&self.bin[start..], number(acc, "count"), kind, number(view, "byteStride")))
    }

    fn components(&self, index: usize) -> Result<usize, String> {
        match self.accessors.get(index).and_then(|a| a.get("type")).and_then(Json::as_str) {
            Some("SCALAR") => Ok(1),
            Some("VEC2") => Ok(2),
            Some("VEC3") => Ok(3),
            Some("VEC4" | "MAT2") => Ok(4),
            Some("MAT3") => Ok(9),
            Some("MAT4") => Ok(16),
            _ => Err("accessor without a type".into()),
        }
    }

    /// Reads elements of `components` numbers of any component type.
    pub(super) fn floats(&self, index: usize, components: usize) -> Result<Vec<f32>, String> {
        self.read(index, components, Whole::AsStored)
    }

    fn read(&self, index: usize, components: usize, whole: Whole) -> Result<Vec<f32>, String> {
        if self.components(index)? != components {
            return Err("accessor of another type than expected".into());
        }
        let (bytes, count, kind, stride) = self.slice(index)?;
        let size = match kind {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return Err(format!("unknown componentType {kind}")),
        };
        let step = if stride > 0 { stride } else { components * size };
        let needed = count.saturating_sub(1).checked_mul(step).and_then(|n| n.checked_add(components * size));
        if count > 0 && needed.is_none_or(|n| n > bytes.len()) {
            return Err("truncated accessor".into());
        }
        let normalized = matches!(self.accessors[index].get("normalized"), Some(Json::Bool(true)));
        let fraction = whole == Whole::Fraction || normalized;
        let scale = if !fraction {
            1.0f32
        } else {
            match kind {
                5120 => 1.0 / 127.0,
                5121 => 1.0 / 255.0,
                5122 => 1.0 / 32767.0,
                5123 => 1.0 / 65535.0,
                5125 => 1.0 / u32::MAX as f32,
                _ => 1.0,
            }
        };
        let part = |value: f32| if fraction { (value * scale).max(-1.0) } else { value };
        let total = count * components;
        let mut out: Vec<f32> = Vec::with_capacity(total);
        if step == components * size {
            match kind {
                5126 => {
                    #[cfg(target_endian = "little")]
                    {
                        // SAFETY: `out` has capacity `total`, `bytes` has at least `total * 4` bytes, and `f32` is little-endian.
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), total * 4);
                            out.set_len(total);
                        }
                    }
                    #[cfg(not(target_endian = "little"))]
                    for b in bytes[..total * 4].chunks_exact(4) {
                        out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    }
                }
                5120 => out.extend(bytes[..total].iter().map(|&b| part(f32::from(b as i8)))),
                5121 => out.extend(bytes[..total].iter().map(|&b| part(f32::from(b)))),
                5122 => out.extend(bytes[..total * 2].chunks_exact(2).map(|b| part(f32::from(i16::from_le_bytes([b[0], b[1]]))))),
                5123 => out.extend(bytes[..total * 2].chunks_exact(2).map(|b| part(f32::from(u16::from_le_bytes([b[0], b[1]]))))),
                _ => out.extend(bytes[..total * 4].chunks_exact(4).map(|b| part(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32))),
            }
            return Ok(out);
        }
        for i in 0..count {
            let base = i * step;
            for k in 0..components {
                let at = base + k * size;
                let b = &bytes[at..at + size];
                out.push(match kind {
                    5120 => part(f32::from(b[0] as i8)),
                    5121 => part(f32::from(b[0])),
                    5122 => part(f32::from(i16::from_le_bytes([b[0], b[1]]))),
                    5123 => part(f32::from(u16::from_le_bytes([b[0], b[1]]))),
                    5125 => part(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32),
                    _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                });
            }
        }
        Ok(out)
    }

    fn integers(&self, index: usize, components: usize) -> Result<Vec<u32>, String> {
        let (bytes, count, kind, stride) = self.slice(index)?;
        let size = match kind {
            5121 => 1,
            5123 => 2,
            5125 => 4,
            _ => return Err(format!("unsupported index componentType {kind}")),
        };
        let step = if stride > 0 { stride } else { components * size };
        let needed = count.saturating_sub(1).checked_mul(step).and_then(|n| n.checked_add(components * size));
        if count > 0 && needed.is_none_or(|n| n > bytes.len()) {
            return Err("truncated index accessor".into());
        }
        let total = count * components;
        let mut out: Vec<u32> = Vec::with_capacity(total);
        if step == components * size {
            match kind {
                5121 => out.extend(bytes[..total].iter().map(|&b| u32::from(b))),
                5123 => out.extend(bytes[..total * 2].chunks_exact(2).map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))),
                _ => {
                    #[cfg(target_endian = "little")]
                    {
                        // SAFETY: `out` has capacity `total`, `bytes` has at least `total * 4` bytes, and `u32` is little-endian.
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), total * 4);
                            out.set_len(total);
                        }
                    }
                    #[cfg(not(target_endian = "little"))]
                    out.extend(bytes[..total * 4].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                }
            }
            return Ok(out);
        }
        for i in 0..count {
            let base = i * step;
            for k in 0..components {
                let at = base + k * size;
                out.push(match kind {
                    5121 => u32::from(bytes[at]),
                    5123 => u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])),
                    _ => u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]),
                });
            }
        }
        Ok(out)
    }
}

/// The nodes of a file, with where each of them is.
pub(super) struct Nodes<'a> {
    pub(super) nodes: &'a [Json],
    parent: Vec<Option<usize>>,
    pub(super) world: Vec<Mat4>,
    in_scene: Vec<bool>,
}

pub(super) fn numbers<const N: usize>(node: &Json, key: &str, fallback: [f64; N]) -> [f64; N] {
    let Some(values) = node.get(key).and_then(Json::as_arr) else { return fallback };
    let mut out = fallback;
    for (o, v) in out.iter_mut().zip(values) {
        *o = v.as_f64().unwrap_or(*o);
    }
    out
}

fn local_matrix(node: &Json) -> Mat4 {
    if node.get("matrix").is_some() {
        return numbers(node, "matrix", mat4_identity());
    }
    transform(numbers(node, "translation", [0.0; 3]), numbers(node, "rotation", [0.0, 0.0, 0.0, 1.0]), numbers(node, "scale", [1.0; 3]))
}

pub(super) fn transform(t: [f64; 3], [x, y, z, w]: [f64; 4], s: [f64; 3]) -> Mat4 {
    [
        (1.0 - 2.0 * (y * y + z * z)) * s[0], 2.0 * (x * y + z * w) * s[0], 2.0 * (x * z - y * w) * s[0], 0.0,
        2.0 * (x * y - z * w) * s[1], (1.0 - 2.0 * (x * x + z * z)) * s[1], 2.0 * (y * z + x * w) * s[1], 0.0,
        2.0 * (x * z + y * w) * s[2], 2.0 * (y * z - x * w) * s[2], (1.0 - 2.0 * (x * x + y * y)) * s[2], 0.0,
        t[0], t[1], t[2], 1.0,
    ]
}

impl<'a> Nodes<'a> {
    pub(super) fn of(root: &'a Json) -> Self {
        let nodes = root.get("nodes").and_then(Json::as_arr).unwrap_or(&[]);
        let children = |n: usize| nodes[n].get("children").and_then(Json::as_arr).unwrap_or(&[]).iter().filter_map(Json::as_usize);
        let mut parent = vec![None; nodes.len()];
        for n in 0..nodes.len() {
            for c in children(n).filter(|&c| c < nodes.len()) {
                parent[c] = Some(n);
            }
        }
        // Nodes that only have each other as parents are reached from nowhere.
        let mut world = vec![mat4_identity(); nodes.len()];
        let mut open: Vec<usize> = (0..nodes.len()).filter(|&n| parent[n].is_none()).collect();
        let tops = open.clone();
        while let Some(n) = open.pop() {
            let local = local_matrix(&nodes[n]);
            world[n] = parent[n].map_or(local, |p| mat4_mul(&world[p], &local));
            open.extend(children(n).filter(|&c| c < nodes.len() && parent[c] == Some(n)));
        }
        let scene = root.get("scene").and_then(Json::as_usize).unwrap_or(0);
        let listed = root.get("scenes").and_then(Json::as_arr).and_then(|s| s.get(scene)).and_then(|s| s.get("nodes")).and_then(Json::as_arr);
        let mut open = listed.map_or(tops, |l| l.iter().filter_map(Json::as_usize).filter(|&n| n < nodes.len()).collect());
        let mut in_scene = vec![false; nodes.len()];
        while let Some(n) = open.pop() {
            if !std::mem::replace(&mut in_scene[n], true) {
                open.extend(children(n).filter(|&c| c < nodes.len()));
            }
        }
        Self { nodes, parent, world, in_scene }
    }

    pub(super) fn local(&self, node: usize) -> Mat4 {
        local_matrix(&self.nodes[node])
    }

    pub(super) fn above(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(self.parent[node], |&n| self.parent[n]).take(self.nodes.len())
    }
}

/// How a skin moves its vertices from where the file stores them, one matrix per joint.
struct Skin {
    bones: Vec<u16>,
    matrices: Vec<Mat4>,
    /// Whether the file says where the joints were as the mesh was bound to them.
    has_bind: bool,
}

impl Skin {
    /// Where the end of a bone goes that was straight on from its parent at the time of binding. The nodes of a file
    /// have a pose, and a last joint can be turned in it.
    fn turned_since_bind(&self, parent: u16, bone: u16, head: [f32; 3], end: [f32; 3]) -> Option<[f32; 3]> {
        let matrix = |b: u16| self.bones.iter().position(|&x| x == b).map(|at| &self.matrices[at]);
        let (above, own) = (matrix(parent)?, matrix(bone)?);
        let mut turn = mat4_mul(own, &mat4_inverse(above).filter(|_| self.has_bind)?);
        turn[12..15].fill(0.0);
        let way: [f64; 3] = std::array::from_fn(|k| f64::from(end[k]) - f64::from(head[k]));
        let turned = mat4_point(&turn, way);
        let length = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = length(way) / length(turned.map(f64::from));
        let end = std::array::from_fn(|k| (f64::from(head[k]) + f64::from(turned[k]) * scale) as f32);
        end.iter().all(|v: &f32| v.is_finite()).then_some(end)
    }
}

/// The joints of all skins as one skeleton, at the pose that the nodes of the file have.
pub(super) struct Rig {
    pub(super) skeleton: Skeleton,
    pub(super) bone_of_node: BTreeMap<usize, u16>,
    skins: Vec<Skin>,
}

fn near_identity(m: &Mat4) -> bool {
    m.iter().zip(mat4_identity()).all(|(a, b)| (a - b).abs() < 1e-5)
}

impl Rig {
    pub(super) fn read(root: &Json, nodes: &Nodes, data: &Accessors) -> Option<Self> {
        let skins = root.get("skins").and_then(Json::as_arr).filter(|s| !s.is_empty())?;
        let joints_of = |skin: &Json| -> Vec<usize> {
            let list = skin.get("joints").and_then(Json::as_arr).unwrap_or(&[]);
            list.iter().filter_map(Json::as_usize).filter(|&n| n < nodes.nodes.len()).collect()
        };
        let joints: Vec<Vec<usize>> = skins.iter().map(joints_of).collect();
        let mut found: Vec<usize> = Vec::new();
        let mut known = vec![false; nodes.nodes.len()];
        for &n in joints.iter().flatten() {
            if !std::mem::replace(&mut known[n], true) {
                found.push(n);
            }
        }
        // A bone comes after the one it hangs on.
        found.sort_by_key(|&n| nodes.above(n).filter(|&a| known[a]).count());
        let bone_of_node: BTreeMap<usize, u16> = found.iter().enumerate().map(|(b, &n)| (n, b as u16)).collect();

        let name = skins[0].get("name").and_then(Json::as_str).unwrap_or("Skeleton");
        let skins = skins.iter().zip(&joints).map(|(skin, joints)| {
            let inverse = skin.get("inverseBindMatrices").and_then(Json::as_usize).and_then(|a| data.floats(a, 16).ok()).unwrap_or_default();
            let matrix = |(j, &n): (usize, &usize)| match inverse.get(j * 16..j * 16 + 16) {
                Some(bind) => mat4_mul(&nodes.world[n], &std::array::from_fn(|k| f64::from(bind[k]))),
                None => nodes.world[n],
            };
            Skin { has_bind: !inverse.is_empty(), bones: joints.iter().map(|n| bone_of_node[n]).collect(), matrices: joints.iter().enumerate().map(matrix).collect() }
        });
        let skins: Vec<Skin> = skins.collect();
        let mut skeleton = Skeleton::new(name);
        let head = |n: usize| [12, 13, 14].map(|k| nodes.world[n][k] as f32);
        for &n in &found {
            let node = &nodes.nodes[n];
            let parent = nodes.above(n).find_map(|a| bone_of_node.get(&a).copied());
            let at = head(n);
            let extras = node.get("extras");
            let tail = extras
                .filter(|e| e.get("tail").is_some())
                .map(|e| numbers(e, "tail", at.map(f64::from)).map(|v| v as f32))
                .or_else(|| {
                    let next = found.iter().find(|&&c| nodes.above(c).find(|&a| known[a]) == Some(n))?;
                    Some(head(*next)).filter(|t| (0..3).any(|k| (t[k] - at[k]).abs() > 1e-6))
                })
                .unwrap_or_else(|| {
                    let end = super::end_of_last_bone(&skeleton, parent, at);
                    let turned = parent.and_then(|p| skins.iter().find_map(|skin| skin.turned_since_bind(p, bone_of_node[&n], at, end)));
                    turned.unwrap_or(end)
                });
            let roll = extras.and_then(|e| e.get("roll")).and_then(Json::as_f64).unwrap_or(0.0) as f32;
            skeleton.add_bone(node.get("name").and_then(Json::as_str).unwrap_or("Bone"), parent, at, tail, roll);
        }
        Some(Self { skeleton, bone_of_node, skins })
    }
}

/// A column that some of the merged parts have. The others get `fill`.
struct Column<T> {
    values: Vec<T>,
    fill: T,
}

impl<T: Clone> Column<T> {
    fn new(fill: T) -> Self {
        Self { values: Vec::new(), fill }
    }

    fn put(&mut self, first: usize, values: impl IntoIterator<Item = T>) {
        self.values.resize(first, self.fill.clone());
        self.values.extend(values);
    }

    fn finish(mut self, count: usize) -> Option<Vec<T>> {
        if self.values.is_empty() {
            return None;
        }
        self.values.resize(count, self.fill.clone());
        Some(self.values)
    }
}

struct Parts {
    positions: Vec<f32>,
    indices: Vec<u32>,
    slots: Vec<u32>,
    normals: Column<Option<[f32; 3]>>,
    uvs: Column<[f32; 2]>,
    colors: Column<[f32; 4]>,
    joints: Column<[u16; 4]>,
    weights: Column<[f32; 4]>,
    without_material: bool,
}

/// Turns the ways glTF has of listing triangles into plain ones. `None` for points and lines.
fn triangles(mode: usize, list: Vec<u32>) -> Option<Vec<u32>> {
    match mode {
        4 => Some(list),
        5 => Some((2..list.len()).flat_map(|i| if i % 2 == 0 { [list[i - 2], list[i - 1], list[i]] } else { [list[i - 1], list[i - 2], list[i]] }).collect()),
        6 => Some((2..list.len()).flat_map(|i| [list[0], list[i - 1], list[i]]).collect()),
        _ => None,
    }
}

fn blend(matrices: &[Mat4], joints: [u16; 4], weights: [f32; 4]) -> Option<Mat4> {
    let mut sum = [0.0; 16];
    let mut total = 0.0;
    for (j, w) in joints.into_iter().zip(weights) {
        if let Some(m) = matrices.get(usize::from(j)).filter(|_| w > 0.0) {
            total += f64::from(w);
            sum.iter_mut().zip(m).for_each(|(s, v)| *s += v * f64::from(w));
        }
    }
    (total > 0.0).then(|| sum.map(|v| v / total))
}

/// Precomputed cofactor matrix for transforming normals by a fixed `Mat4`.
pub(super) struct NormalMat {
    cx: [f64; 3],
    cy: [f64; 3],
    cz: [f64; 3],
    side: f64,
}

impl NormalMat {
    #[inline]
    pub(super) fn from_mat4(m: &Mat4) -> Self {
        let col = |c: usize| [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        Self {
            cx: cross(col(1), col(2)),
            cy: cross(col(2), col(0)),
            cz: cross(col(0), col(1)),
            side: mat4_det3(m).signum(),
        }
    }

    #[inline]
    pub(super) fn apply(&self, n: [f32; 3]) -> [f32; 3] {
        let [x, y, z] = n.map(f64::from);
        let ox = (self.cx[0] * x + self.cy[0] * y + self.cz[0] * z) * self.side;
        let oy = (self.cx[1] * x + self.cy[1] * y + self.cz[1] * z) * self.side;
        let oz = (self.cx[2] * x + self.cy[2] * y + self.cz[2] * z) * self.side;
        let length = (ox * ox + oy * oy + oz * oz).sqrt();
        if length > 0.0 {
            let inv = 1.0 / length;
            [(ox * inv) as f32, (oy * inv) as f32, (oz * inv) as f32]
        } else {
            n
        }
    }
}

/// A normal after `m`, whatever `m` does to its length.
pub(super) fn mat4_normal(m: &Mat4, n: [f32; 3]) -> [f32; 3] {
    NormalMat::from_mat4(m).apply(n)
}

/// All meshes of the scene as one, with a material slot per face.
pub(super) fn read_mesh(root: &Json, nodes: &Nodes, rig: Option<&Rig>, data: &Accessors) -> Result<Mesh, String> {
    let meshes = root.get("meshes").and_then(Json::as_arr).ok_or("missing meshes")?;
    let mut placed: Vec<(usize, Option<usize>)> = (0..nodes.nodes.len())
        .filter(|&n| nodes.in_scene[n])
        .filter_map(|n| Some((nodes.nodes[n].get("mesh")?.as_usize()?, Some(n))))
        .collect();
    if placed.is_empty() {
        placed = (0..meshes.len()).map(|m| (m, None)).collect();
    }
    let mut parts = Parts {
        positions: Vec::new(),
        indices: Vec::new(),
        slots: Vec::new(),
        normals: Column::new(None),
        uvs: Column::new([0.0; 2]),
        colors: Column::new([1.0; 4]),
        joints: Column::new([0; 4]),
        weights: Column::new([0.0; 4]),
        without_material: false,
    };
    let materials = root.get("materials").and_then(Json::as_arr).map_or(0, <[Json]>::len);
    let mut name = None;
    let mut objects = Vec::new();
    for (index, node) in placed {
        let mesh = meshes.get(index).ok_or("mesh OOB")?;
        let (vertices, faces) = (parts.positions.len() / 3, parts.slots.len());
        name = name.or_else(|| mesh.get("name").and_then(Json::as_str));
        for primitive in mesh.get("primitives").and_then(Json::as_arr).unwrap_or(&[]) {
            parts.add(primitive, node, nodes, rig, data, materials)?;
        }
        let own = node.and_then(|n| nodes.nodes[n].get("name")).or_else(|| mesh.get("name")).and_then(Json::as_str);
        objects.push(ImportedPart {
            name: own.unwrap_or("Mesh").to_string(),
            vertices: vertices..parts.positions.len() / 3,
            faces: faces..parts.slots.len(),
        });
    }
    if parts.indices.is_empty() {
        return Err("no triangles in the file".into());
    }
    let count = parts.positions.len() / 3;
    let mut mesh = Mesh::from_triangles(name.unwrap_or("GltfMesh"), &parts.positions, &parts.indices);
    if let Some(normals) = parts.normals.finish(count) {
        for (v, normal) in normals.iter().enumerate() {
            if let Some([x, y, z]) = *normal {
                (mesh.geom.nx[v], mesh.geom.ny[v], mesh.geom.nz[v]) = (x, y, z);
            }
        }
        let of_corners: Vec<[f32; 3]> = mesh.geom.tri_indices.iter().map(|&v| normals[v as usize].unwrap_or_default()).collect();
        crate::own_normals::keep_imported(&mut mesh, &of_corners);
    }
    let mut set = |name: &str, column: Option<AttrColumn>| {
        if let Some(column) = column {
            mesh.attrs.columns.insert((AttrDomain::Vertex, name.to_string()), column);
        }
    };
    set(semantic::UV0, parts.uvs.finish(count).map(AttrColumn::Vec2));
    set(semantic::COLOR0, parts.colors.finish(count).map(AttrColumn::Vec4));
    set(semantic::SKIN_INDICES4, parts.joints.finish(count).map(AttrColumn::U16x4));
    set(semantic::SKIN_WEIGHTS4, parts.weights.finish(count).map(AttrColumn::Vec4));
    let material_names = root.get("materials").and_then(Json::as_arr).unwrap_or(&[]);
    mesh.material_names = (material_names.iter().enumerate())
        .map(|(i, m)| m.get("name").and_then(Json::as_str).map_or_else(|| format!("Material_{i}"), str::to_string))
        .collect();
    let two_sided = |m: &Json| matches!(m.get("doubleSided"), Some(Json::Bool(true)));
    mesh.hidden_backs = (0u32..).zip(material_names).filter(|(_, m)| !two_sided(m)).map(|(slot, _)| slot).collect();
    if parts.without_material && materials > 0 {
        mesh.material_names.push("Default".into());
    }
    attach_face_slots(&mut mesh, parts.slots);
    note_parts(&mut mesh, objects);
    Ok(mesh)
}

impl Parts {
    fn add(&mut self, primitive: &Json, node: Option<usize>, nodes: &Nodes, rig: Option<&Rig>, data: &Accessors, materials: usize) -> Result<(), String> {
        let attrs = primitive.get("attributes").ok_or("missing attributes")?;
        let accessor = |name: &str| attrs.get(name).and_then(Json::as_usize);
        let mode = primitive.get("mode").and_then(Json::as_usize).unwrap_or(4);
        let mut positions = data.floats(accessor("POSITION").ok_or("missing POSITION")?, 3)?;
        let count = positions.len() / 3;
        let list = match primitive.get("indices").and_then(Json::as_usize) {
            Some(a) => data.integers(a, 1)?,
            None => (0..count as u32).collect(),
        };
        if list.iter().any(|&v| v as usize >= count) {
            return Err("GLB vertex index out of bounds".into());
        }
        let Some(mut indices) = triangles(mode, list) else { return Ok(()) };
        indices.truncate(indices.len() / 3 * 3);

        let of_all = |values: Vec<f32>, n: usize| (values.len() == count * n).then_some(values);
        let floats = |name: &str, n: usize, whole: Whole| accessor(name).and_then(|a| data.read(a, n, whole).ok()).and_then(|v| of_all(v, n));
        let mut normals = floats("NORMAL", 3, Whole::AsStored);
        let first = self.positions.len() / 3;

        let skin = node.and_then(|n| nodes.nodes[n].get("skin")).and_then(Json::as_usize);
        let skin = rig.and_then(|r| r.skins.get(skin?));
        let joints = accessor("JOINTS_0").map(|a| data.integers(a, 4)).transpose()?.filter(|j| j.len() == count * 4);
        let weights = floats("WEIGHTS_0", 4, Whole::Fraction);
        let place = node.map_or_else(mat4_identity, |n| nodes.world[n]);
        match (skin, joints, weights) {
            (Some(skin), Some(joints), Some(weights)) => {
                let joints: Vec<[u16; 4]> = joints.chunks_exact(4).map(|j| std::array::from_fn(|k| j[k].min(u32::from(u16::MAX)) as u16)).collect();
                let weights: Vec<[f32; 4]> = weights.chunks_exact(4).map(|w| std::array::from_fn(|k| w[k])).collect();
                if !skin.matrices.iter().all(near_identity) {
                    let p_ptr = positions.as_mut_ptr() as usize;
                    let n_ptr = normals.as_deref_mut().map_or(0usize, |n| n.as_mut_ptr() as usize);
                    let skin_mats = &skin.matrices;
                    let j_ref = &joints;
                    let w_ref = &weights;
                    crate::pool::parallel_for(count, 4096, |beg, end| unsafe {
                        let p_base = p_ptr as *mut f32;
                        let n_base = n_ptr as *mut f32;
                        for v in beg..end {
                            if let Some(m) = blend(skin_mats, j_ref[v], w_ref[v]) {
                                let off = v * 3;
                                let moved = mat4_point(&m, [f64::from(*p_base.add(off)), f64::from(*p_base.add(off + 1)), f64::from(*p_base.add(off + 2))]);
                                *p_base.add(off) = moved[0];
                                *p_base.add(off + 1) = moved[1];
                                *p_base.add(off + 2) = moved[2];
                                if !n_base.is_null() {
                                    let turned = mat4_normal(&m, [*n_base.add(off), *n_base.add(off + 1), *n_base.add(off + 2)]);
                                    *n_base.add(off) = turned[0];
                                    *n_base.add(off + 1) = turned[1];
                                    *n_base.add(off + 2) = turned[2];
                                }
                            }
                        }
                    });
                }
                let bone = |j: u16| skin.bones.get(usize::from(j)).copied().unwrap_or(0);
                self.joints.put(first, joints.into_iter().map(|j| j.map(bone)));
                self.weights.put(first, weights);
            }
            _ => {
                if place != mat4_identity() {
                    let nmat = normals.as_ref().map(|_| NormalMat::from_mat4(&place));
                    let p_ptr = positions.as_mut_ptr() as usize;
                    let n_ptr = normals.as_deref_mut().map_or(0usize, |n| n.as_mut_ptr() as usize);
                    crate::pool::parallel_for(count, 4096, |beg, end| unsafe {
                        let p_base = p_ptr as *mut f32;
                        let n_base = n_ptr as *mut f32;
                        for v in beg..end {
                            let off = v * 3;
                            let moved = mat4_point(&place, [f64::from(*p_base.add(off)), f64::from(*p_base.add(off + 1)), f64::from(*p_base.add(off + 2))]);
                            *p_base.add(off) = moved[0];
                            *p_base.add(off + 1) = moved[1];
                            *p_base.add(off + 2) = moved[2];
                            if let Some(ref nm) = nmat {
                                let turned = nm.apply([*n_base.add(off), *n_base.add(off + 1), *n_base.add(off + 2)]);
                                *n_base.add(off) = turned[0];
                                *n_base.add(off + 1) = turned[1];
                                *n_base.add(off + 2) = turned[2];
                            }
                        }
                    });
                    if mat4_det3(&place) < 0.0 {
                        indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
                    }
                }
                // A part that hangs on a joint moves with it.
                let holder = node.zip(rig).and_then(|(n, r)| std::iter::once(n).chain(nodes.above(n)).find_map(|a| r.bone_of_node.get(&a).copied()));
                if let Some(bone) = holder {
                    self.joints.put(first, std::iter::repeat_n([bone, 0, 0, 0], count));
                    self.weights.put(first, std::iter::repeat_n([1.0, 0.0, 0.0, 0.0], count));
                }
            }
        }
        if let Some(normals) = normals {
            self.normals.put(first, normals.chunks_exact(3).map(|n| Some([n[0], n[1], n[2]])));
        }
        if let Some(uvs) = floats("TEXCOORD_0", 2, Whole::AsStored) {
            self.uvs.put(first, uvs.chunks_exact(2).map(|uv| [uv[0], 1.0 - uv[1]])); // V up
        }
        // glTF colours are linear, those of a mesh sRGB.
        let convert_colors = |colors: &[f32], stride: usize| -> Vec<[f32; 4]> {
            let n = colors.len() / stride;
            let mut out: Vec<[f32; 4]> = Vec::with_capacity(n);
            if n >= 8192 {
                // SAFETY: `[f32; 4]` is `Copy` and every index `0..n` is written below.
                unsafe { out.set_len(n) };
                let dst = out.as_mut_ptr() as usize;
                crate::pool::parallel_for(n, 2048, |beg, end| unsafe {
                    let dp = dst as *mut [f32; 4];
                    if stride == 4 {
                        for i in beg..end {
                            let o = i * 4;
                            *dp.add(i) = [
                                linear_to_srgb(colors[o]),
                                linear_to_srgb(colors[o + 1]),
                                linear_to_srgb(colors[o + 2]),
                                colors[o + 3],
                            ];
                        }
                    } else {
                        for i in beg..end {
                            let o = i * 3;
                            *dp.add(i) = [
                                linear_to_srgb(colors[o]),
                                linear_to_srgb(colors[o + 1]),
                                linear_to_srgb(colors[o + 2]),
                                1.0,
                            ];
                        }
                    }
                });
            } else if stride == 4 {
                out.extend(colors.chunks_exact(4).map(|c| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]), c[3]]));
            } else {
                out.extend(colors.chunks_exact(3).map(|c| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]), 1.0]));
            }
            out
        };
        if let Some(colors) = floats("COLOR_0", 4, Whole::Fraction) {
            self.colors.put(first, convert_colors(&colors, 4));
        } else if let Some(colors) = floats("COLOR_0", 3, Whole::Fraction) {
            self.colors.put(first, convert_colors(&colors, 3));
        }
        let slot = primitive.get("material").and_then(Json::as_usize).filter(|&m| m < materials);
        self.without_material |= slot.is_none();
        self.slots.resize(self.slots.len() + indices.len() / 3, slot.unwrap_or(materials) as u32);
        if first == 0 {
            self.indices.append(&mut indices);
        } else {
            self.indices.extend(indices.iter().map(|&i| i + first as u32));
        }
        self.positions.append(&mut positions);
        Ok(())
    }
}
