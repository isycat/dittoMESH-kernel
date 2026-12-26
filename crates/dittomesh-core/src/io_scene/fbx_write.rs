//! Writes a mesh and its skeleton as an FBX scene: the settings of the file, its objects and how they are connected.

use super::{FBX_BIN_MAGIC, FbxNode, FbxProp, ShownNormals, fbx_text, fbx_write_node};
use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::rigging::Skeleton;
use crate::scene::Mesh;

const VERSION: i32 = 7400;
/// The size of a scene unit, a meter, in centimeters.
const UNIT_SCALE: f64 = 100.0;

const DOCUMENT: i64 = 1000;
const GEOMETRY: i64 = 1001;
const MODEL: i64 = 1002;
const SKIN: i64 = 1003;
const BIND_POSE: i64 = 1004;
const MATERIALS: i64 = 100_000;
const BONES: i64 = 200_000;
const BONE_ATTRIBUTES: i64 = 300_000;
const CLUSTERS: i64 = 400_000;

// FBX readers check these against the time in the file, so all three stay as they are.
const FILE_ID: [u8; 16] = [0x28, 0xb3, 0x2a, 0xeb, 0xb6, 0x24, 0xcc, 0xc2, 0xbf, 0xc8, 0xb0, 0x2a, 0xa9, 0x2b, 0xfc, 0xf1];
const CREATION_TIME: &str = "1970-01-01 10:00:00:000";
const FOOT_ID: [u8; 16] = [0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e];
const FOOT_MAGIC: [u8; 16] = [0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b];

fn node(name: &str, props: Vec<FbxProp>, children: Vec<FbxNode>) -> FbxNode {
    FbxNode { name: name.into(), props, children }
}

fn text(value: &str) -> FbxProp {
    FbxProp::Str(value.into())
}

fn number(name: &str, value: i32) -> FbxNode {
    node(name, vec![FbxProp::I32(value)], Vec::new())
}

fn word(name: &str, value: &str) -> FbxNode {
    node(name, vec![text(value)], Vec::new())
}

fn floats(name: &str, values: Vec<f64>) -> FbxNode {
    node(name, vec![FbxProp::ArrF64(values)], Vec::new())
}

fn integers(name: &str, values: Vec<i32>) -> FbxNode {
    node(name, vec![FbxProp::ArrI32(values)], Vec::new())
}

fn property(name: &str, kind: &str, label: &str, flags: &str, values: Vec<FbxProp>) -> FbxNode {
    let mut props = vec![text(name), text(kind), text(label), text(flags)];
    props.extend(values);
    node("P", props, Vec::new())
}

fn properties(list: Vec<FbxNode>) -> FbxNode {
    node("Properties70", Vec::new(), list)
}

fn object(class: &str, id: i64, name: &str, kind: &str, children: Vec<FbxNode>) -> FbxNode {
    let class_name = if class == "Deformer" && kind == "Cluster" { "SubDeformer" } else { class };
    // A zero byte separates the name from the class.
    let name = name.replace('\0', "");
    node(class, vec![FbxProp::I64(id), FbxProp::Str(format!("{name}\0\x01{class_name}")), text(kind)], children)
}

fn at(p: [f32; 3]) -> Vec<f64> {
    let mut m = super::mat4_identity();
    (m[12], m[13], m[14]) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
    m.to_vec()
}

fn global_settings() -> FbxNode {
    let int = |name: &str, value: i32| property(name, "int", "Integer", "", vec![FbxProp::I32(value)]);
    let double = |name: &str, value: f64| property(name, "double", "Number", "", vec![FbxProp::F64(value)]);
    let list = vec![
        int("UpAxis", 1),
        int("UpAxisSign", 1),
        int("FrontAxis", 2),
        int("FrontAxisSign", 1),
        int("CoordAxis", 0),
        int("CoordAxisSign", 1),
        int("OriginalUpAxis", 1),
        int("OriginalUpAxisSign", 1),
        double("UnitScaleFactor", UNIT_SCALE),
        double("OriginalUnitScaleFactor", UNIT_SCALE),
    ];
    node("GlobalSettings", Vec::new(), vec![number("Version", 1000), properties(list)])
}

/// The slots of the triangles, if the mesh has materials.
fn material_slots(mesh: &Mesh) -> Option<Vec<i32>> {
    let last = mesh.material_names.len().checked_sub(1)? as u32;
    let slots = mesh.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT);
    let faces = &mesh.geom.tri_to_face;
    let slot = |t: usize| slots.and_then(|s| s.get(faces.get(t).map_or(t, |&f| f as usize))).map_or(0, |&s| s.min(last));
    Some((0..mesh.geom.tri_count()).map(|t| slot(t) as i32).collect())
}

fn geometry(mesh: &Mesh) -> FbxNode {
    let g = &mesh.geom;
    let (vertices, triangles) = (g.vertex_count(), g.tri_count());
    let points = |x: &[f32], y: &[f32], z: &[f32]| (0..vertices).flat_map(|v| [x[v], y[v], z[v]].map(f64::from)).collect();
    // The last corner of a polygon is stored as its complement.
    let corners = g.tri_indices.iter().enumerate().map(|(i, &v)| if i % 3 == 2 { !(v as i32) } else { v as i32 }).collect();
    let mapped = |by: &str, how: &str| [word("MappingInformationType", by), word("ReferenceInformationType", how)];
    let mut children = vec![
        number("GeometryVersion", 124),
        floats("Vertices", points(&g.px, &g.py, &g.pz)),
        integers("PolygonVertexIndex", corners),
    ];
    let mut layer = vec![number("Version", 100)];
    let mut add = |kind: &str, version: i32, by: &str, how: &str, name: &str, values: Vec<FbxNode>| {
        let mut parts = vec![number("Version", version), word("Name", name)];
        parts.extend(mapped(by, how));
        parts.extend(values);
        children.push(node(kind, vec![FbxProp::I32(0)], parts));
        layer.push(node("LayerElement", Vec::new(), vec![word("Type", kind), number("TypedIndex", 0)]));
    };
    let (by, normals) = match super::shown_normals(mesh) {
        ShownNormals::OfVertices(normals) => ("ByVertice", normals),
        ShownNormals::OfCorners(normals) => ("ByPolygonVertex", normals),
    };
    add("LayerElementNormal", 101, by, "Direct", "", vec![floats("Normals", normals.iter().flat_map(|n| n.map(f64::from)).collect())]);
    let flat = |uvs: &[[f32; 2]]| uvs.iter().flat_map(|uv| uv.map(f64::from)).collect();
    if let Some(uvs) = mesh.attrs.uv0_corner().filter(|u| u.len() == triangles * 3) {
        let index = (0..uvs.len() as i32).collect();
        add("LayerElementUV", 101, "ByPolygonVertex", "IndexToDirect", "UVMap", vec![floats("UV", flat(uvs)), integers("UVIndex", index)]);
    } else if let Some(uvs) = mesh.attrs.uv0_vertex().filter(|u| u.len() == vertices) {
        let index = g.tri_indices.iter().map(|&v| v as i32).collect();
        add("LayerElementUV", 101, "ByPolygonVertex", "IndexToDirect", "UVMap", vec![floats("UV", flat(uvs)), integers("UVIndex", index)]);
    }
    if let Some(slots) = material_slots(mesh) {
        add("LayerElementMaterial", 101, "ByPolygon", "IndexToDirect", "", vec![integers("Materials", slots)]);
    }
    children.push(node("Layer", vec![FbxProp::I32(0)], layer));
    object("Geometry", GEOMETRY, &mesh.name, "Mesh", children)
}

fn model(id: i64, name: &str, kind: &str, place: [f32; 3], culling: &str) -> FbxNode {
    let place = place.map(|v| FbxProp::F64(f64::from(v))).to_vec();
    let list = vec![
        property("Lcl Translation", "Lcl Translation", "", "A", place),
        property("DefaultAttributeIndex", "int", "Integer", "", vec![FbxProp::I32(0)]),
    ];
    object("Model", id, name, kind, vec![number("Version", 232), properties(list), node("Shading", vec![FbxProp::Bool(true)], Vec::new()), word("Culling", culling)])
}

fn material(id: i64, name: &str) -> FbxNode {
    let color = [0.8; 3].map(FbxProp::F64).to_vec();
    let list = vec![property("DiffuseColor", "Color", "", "A", color)];
    object("Material", id, name, "", vec![number("Version", 102), word("ShadingModel", "phong"), number("MultiLayer", 0), properties(list)])
}

/// The bones, how the mesh hangs on them, and the pose in which it was bound.
fn rig(mesh: &Mesh, skeleton: &Skeleton, objects: &mut Vec<FbxNode>, links: &mut Vec<(i64, i64)>) {
    let mut pose = vec![node("PoseNode", Vec::new(), vec![node("Node", vec![FbxProp::I64(MODEL)], Vec::new()), floats("Matrix", at([0.0; 3]))])];
    for (i, bone) in skeleton.bones.iter().enumerate() {
        let id = BONES + i as i64;
        let parent = bone.parent.map(usize::from).filter(|&p| p < skeleton.bones.len());
        let from = parent.map_or([0.0; 3], |p| skeleton.bones[p].head);
        let size = property("Size", "double", "Number", "", vec![FbxProp::F64(1.0)]);
        objects.push(object("NodeAttribute", BONE_ATTRIBUTES + i as i64, &bone.name, "LimbNode", vec![word("TypeFlags", "Skeleton"), properties(vec![size])]));
        objects.push(model(id, &bone.name, "LimbNode", std::array::from_fn(|k| bone.head[k] - from[k]), "CullingOff"));
        links.push((BONE_ATTRIBUTES + i as i64, id));
        links.push((id, parent.map_or(0, |p| BONES + p as i64)));
        pose.push(node("PoseNode", Vec::new(), vec![node("Node", vec![FbxProp::I64(id)], Vec::new()), floats("Matrix", at(bone.head))]));
    }
    let vertices = mesh.geom.vertex_count();
    let (Some(AttrColumn::U16x4(bones)), Some(weights)) =
        (mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4), mesh.attrs.get_vec4(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4))
    else {
        return;
    };
    if bones.len() != vertices || weights.len() != vertices {
        return;
    }
    let mut held: Vec<(Vec<i32>, Vec<f64>)> = vec![Default::default(); skeleton.bones.len()];
    for (v, (bones, weights)) in bones.iter().zip(weights).enumerate() {
        for (k, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
            // The same bone can be named twice.
            let earlier = (0..k).any(|e| bones[e] == bones[k] && weights[e] > 0.0);
            if let Some((indexes, values)) = held.get_mut(usize::from(bones[k])) {
                if earlier {
                    *values.last_mut().unwrap() += f64::from(w);
                } else {
                    indexes.push(v as i32);
                    values.push(f64::from(w));
                }
            }
        }
    }
    let accuracy = node("Link_DeformAcuracy", vec![FbxProp::F64(50.0)], Vec::new());
    objects.push(object("Deformer", SKIN, &mesh.name, "Skin", vec![number("Version", 101), accuracy]));
    links.push((SKIN, GEOMETRY));
    for (i, (bone, (indexes, values))) in skeleton.bones.iter().zip(held).enumerate() {
        if indexes.is_empty() {
            continue;
        }
        let id = CLUSTERS + i as i64;
        let parts = vec![
            number("Version", 100),
            node("UserData", vec![text(""), text("")], Vec::new()),
            integers("Indexes", indexes),
            floats("Weights", values),
            floats("Transform", at(bone.head.map(|v| -v))),
            floats("TransformLink", at(bone.head)),
        ];
        objects.push(object("Deformer", id, &bone.name, "Cluster", parts));
        links.push((id, SKIN));
        links.push((BONES + i as i64, id));
    }
    let mut parts = vec![word("Type", "BindPose"), number("Version", 100), number("NbPoseNodes", pose.len() as i32)];
    parts.append(&mut pose);
    objects.push(object("Pose", BIND_POSE, &mesh.name, "BindPose", parts));
}

fn scene(mesh: &Mesh, skeleton: Option<&Skeleton>) -> Vec<FbxNode> {
    // FBX has this only for a whole object, and not for a material.
    let culling = if mesh.hides_all_backs() { super::FBX_HIDES_BACKS } else { "CullingOff" };
    let mut objects = vec![geometry(mesh), model(MODEL, &mesh.name, "Mesh", [0.0; 3], culling)];
    let mut links = vec![(MODEL, 0), (GEOMETRY, MODEL)];
    for (i, name) in mesh.material_names.iter().enumerate() {
        objects.push(material(MATERIALS + i as i64, name));
        links.push((MATERIALS + i as i64, MODEL));
    }
    if let Some(skeleton) = skeleton.filter(|s| !s.bones.is_empty()) {
        rig(mesh, skeleton, &mut objects, &mut links);
    }

    let mut kinds: Vec<(&str, i32)> = vec![("GlobalSettings", 1)];
    for object in &objects {
        match kinds.iter_mut().find(|(name, _)| *name == object.name) {
            Some((_, count)) => *count += 1,
            None => kinds.push((&object.name, 1)),
        }
    }
    let mut definitions = vec![number("Version", 100), number("Count", kinds.iter().map(|(_, n)| n).sum())];
    definitions.extend(kinds.iter().map(|(name, count)| node("ObjectType", vec![text(name)], vec![number("Count", *count)])));

    let header = vec![number("FBXHeaderVersion", 1003), number("FBXVersion", VERSION), number("EncryptionType", 0), word("Creator", "dittoMESH")];
    let document = vec![node("RootNode", vec![FbxProp::I64(0)], Vec::new())];
    let document = node("Document", vec![FbxProp::I64(DOCUMENT), text("Scene"), text("Scene")], document);
    let link = |(child, parent): (i64, i64)| node("C", vec![text("OO"), FbxProp::I64(child), FbxProp::I64(parent)], Vec::new());
    vec![
        node("FBXHeaderExtension", Vec::new(), header),
        node("FileId", vec![FbxProp::Raw(FILE_ID.to_vec())], Vec::new()),
        word("CreationTime", CREATION_TIME),
        word("Creator", "dittoMESH"),
        global_settings(),
        node("Documents", Vec::new(), vec![number("Count", 1), document]),
        node("References", Vec::new(), Vec::new()),
        node("Definitions", Vec::new(), definitions),
        node("Objects", Vec::new(), objects),
        node("Connections", Vec::new(), links.into_iter().map(link).collect()),
        node("Takes", Vec::new(), vec![word("Current", "")]),
    ]
}

/// Exports `mesh`, on `skeleton` if there is one, as an **FBX 7.4** text file.
pub fn export_fbx_ascii(mesh: &Mesh, skeleton: Option<&Skeleton>) -> String {
    let mut nodes = scene(mesh, skeleton);
    nodes.retain(|n| n.name != "FileId");
    fbx_text::write(&nodes)
}

/// Exports `mesh`, on `skeleton` if there is one, as an **FBX 7.4** binary file.
pub fn export_fbx_binary(mesh: &Mesh, skeleton: Option<&Skeleton>) -> Vec<u8> {
    let version = (VERSION as u32).to_le_bytes();
    let mut out = Vec::with_capacity(mesh.geom.vertex_count() * 64 + mesh.geom.tri_count() * 64 + 4096);
    out.extend_from_slice(FBX_BIN_MAGIC);
    out.extend_from_slice(&version);
    for node in &scene(mesh, skeleton) {
        fbx_write_node(&mut out, node, true);
    }
    out.extend_from_slice(&[0; 13]);
    out.extend_from_slice(&FOOT_ID);
    out.extend_from_slice(&[0; 4]);
    out.resize(out.len() + 16 - out.len() % 16, 0);
    out.extend_from_slice(&version);
    out.extend_from_slice(&[0; 120]);
    out.extend_from_slice(&FOOT_MAGIC);
    out
}
