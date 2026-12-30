//! Files as other programs write them, and what other programs need in the files written here.

use super::*;
use crate::material_graph::{ColorDepth, ColorSpace};
use crate::primitives::make_cube;

fn bounds(mesh: &Mesh) -> ([f32; 3], [f32; 3]) {
    let g = &mesh.geom;
    let range = |c: &[f32]| c.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let (x, y, z) = (range(&g.px), range(&g.py), range(&g.pz));
    ([x.0, y.0, z.0], [x.1, y.1, z.1])
}

fn assert_bounds(mesh: &Mesh, min: [f32; 3], max: [f32; 3]) {
    let found = bounds(mesh);
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
    assert!(near(found.0, min) && near(found.1, max), "{found:?} instead of {:?}", (min, max));
}

/// Positive when the faces point outwards.
fn volume(mesh: &Mesh) -> f32 {
    let g = &mesh.geom;
    let p = |v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]];
    let six = |t: &[u32]| {
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    g.tri_indices.chunks_exact(3).map(six).sum::<f32>() / 6.0
}

fn slots(mesh: &Mesh) -> Vec<u32> {
    let slots = mesh.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT).expect("material slots");
    mesh.geom.tri_to_face.iter().map(|&f| slots[f as usize]).collect()
}

pub(super) fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut json = json.as_bytes().to_vec();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut out = b"glTF\x02\0\0\0".to_vec();
    out.extend(((28 + json.len() + bin.len()) as u32).to_le_bytes());
    out.extend((json.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(json);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

fn json_of(glb: &[u8]) -> Json {
    let length = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    JsonParser { b: &glb[20..20 + length], i: 0, depth: 0 }.parse_val().unwrap()
}

/// A right-angled triangle in the ground plane, then a list of further accessors.
fn triangle_glb(nodes: &str, meshes: &str, more: &str, data: &[u8]) -> Vec<u8> {
    let mut bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    bin.extend(data);
    bin.resize(bin.len().next_multiple_of(4) + 64, 0x7f);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,{nodes},{meshes},
        "bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":{}}}],
        "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}}{more}]}}"#,
        data.len()
    );
    glb(&json, &bin)
}

#[test]
fn glb_reads_every_part_where_its_nodes_put_it() {
    let nodes = r#""scenes":[{"nodes":[0,3]}],"nodes":[
        {"scale":[2,2,2],"children":[1,2]},
        {"mesh":0,"translation":[1,0,0]},
        {"mesh":1,"rotation":[0,0,0.70710678,0.70710678]},
        {"mesh":0,"matrix":[-1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,5,1]},
        {"mesh":0,"translation":[100,0,0]}]"#;
    let meshes = r#""materials":[{"name":"Skin"},{"name":"Eyes"}],"meshes":[
        {"name":"Body","primitives":[{"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":0},"material":1}]},
        {"primitives":[{"attributes":{"POSITION":0}}]}]"#;
    let mesh = import_glb_scene(&triangle_glb(nodes, meshes, "", &[])).unwrap().mesh;
    assert_eq!(mesh.geom.tri_count(), 5, "the node outside the scene stays away");
    assert_eq!(slots(&mesh), [0, 1, 2, 0, 1]);
    assert_eq!(mesh.material_names, ["Skin", "Eyes", "Default"]);
    assert_bounds(&mesh, [-2.0, 0.0, 0.0], [4.0, 2.0, 5.0]);
    assert!(mesh.geom.nz.iter().all(|&n| n > 0.99), "a mirrored part keeps its outside");
}

#[test]
fn glb_reads_whole_numbers_and_colours_without_alpha() {
    let mut data: Vec<u8> = Vec::new();
    for uv in [[0u16, 0], [65535, 0], [0, 65535]] {
        data.extend(uv.iter().flat_map(|v| v.to_le_bytes()));
    }
    data.extend([255, 0, 55, 0, 0, 255, 0, 0, 0, 0, 255, 0]); // three bytes and a gap
    let more = r#",{"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5121,"normalized":true,"count":3,"type":"VEC3"}"#;
    let meshes = r#""meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"COLOR_0":2}}]}]"#;
    let file = triangle_glb(r#""nodes":[{"mesh":0}]"#, meshes, more, &data);
    let length = u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize;
    let json = std::str::from_utf8(&file[20..20 + length]).unwrap();
    let json = json.replace(r#""byteLength":24}]"#, r#""byteLength":12},{"buffer":0,"byteOffset":48,"byteLength":12,"byteStride":4}]"#);
    let mesh = import_glb_scene(&glb(&json, &file[28 + length..])).unwrap().mesh;
    assert_eq!(mesh.attrs.uv0_vertex().unwrap(), [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]);
    let colors = mesh.attrs.color0_vertex().unwrap();
    assert!([colors[0][0], colors[0][3], colors[1][1]].iter().all(|c| (c - 1.0).abs() < 1e-5), "{colors:?}");
    assert!((colors[0][2] - linear_to_srgb(55.0 / 255.0)).abs() < 1e-4, "{}", colors[0][2]);
}

fn linear_to_srgb(c: f32) -> f32 {
    crate::material_graph::linear_to_srgb(c)
}

#[test]
fn glb_strips_and_fans_become_triangles() {
    let data: Vec<u8> = [0u8, 1, 2, 1].to_vec();
    let more = r#",{"bufferView":1,"componentType":5121,"count":4,"type":"SCALAR"}"#;
    for (mode, triangles) in [(5, [0, 1, 2, 2, 1, 1]), (6, [0, 1, 2, 0, 2, 1])] {
        let meshes = format!(r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"mode":{mode}}}]}}]"#);
        let mesh = import_glb_scene(&triangle_glb(r#""nodes":[{"mesh":0}]"#, &meshes, more, &data)).unwrap().mesh;
        assert_eq!(mesh.geom.tri_indices, triangles, "mode {mode}");
    }
}

#[test]
fn glb_bones_are_where_the_turned_joints_are() {
    // The hip is turned a quarter and lies at a hundredth of the size that the mesh is stored in.
    let mut data: Vec<u8> = Vec::new();
    data.extend([1u8, 0, 0, 0].repeat(3));
    data.extend([255u8, 0, 0, 0].repeat(3));
    let inverse = |t: [f32; 3]| [0.0f32, -100.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, t[0], t[1], t[2], 1.0];
    // Two joints: the hip at 0 1 0 and the knee at 0 2 0, both turned by 90 degrees around Z.
    for t in [[-100.0, 0.0, 0.0], [-200.0, 0.0, 0.0]] {
        data.extend(inverse(t).iter().flat_map(|v| v.to_le_bytes()));
    }
    let more = r#",{"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
        {"bufferView":1,"byteOffset":12,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"},
        {"bufferView":1,"byteOffset":24,"componentType":5126,"count":2,"type":"MAT4"}"#;
    // The knee comes first in the list of joints.
    let nodes = r#""nodes":[
        {"scale":[0.01,0.01,0.01],"children":[1,3]},
        {"name":"Hip","translation":[0,100,0],"rotation":[0,0,0.70710678,0.70710678],"children":[2]},
        {"name":"Knee","translation":[100,0,0]},
        {"mesh":0,"skin":0,"translation":[7,7,7]}],"scenes":[{"nodes":[0]}],
        "skins":[{"joints":[2,1],"inverseBindMatrices":3}]"#;
    let meshes = r#""meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}}]}]"#;
    let mut file = triangle_glb(nodes, meshes, more, &data);
    // The matrices belong to the joints in the order of the list.
    let start = file.len() - 64 - 128;
    let (hip, knee) = (file[start..start + 64].to_vec(), file[start + 64..start + 128].to_vec());
    file[start..start + 64].copy_from_slice(&knee);
    file[start + 64..start + 128].copy_from_slice(&hip);

    let asset = import_glb_scene(&file).unwrap();
    let bones = asset.skeleton.unwrap().bones;
    assert_eq!((bones[0].name.as_str(), bones[1].name.as_str(), bones[1].parent), ("Hip", "Knee", Some(0)));
    for (bone, at) in bones.iter().zip([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]) {
        assert!(bone.head.iter().zip(at).all(|(a, b)| (a - b).abs() < 1e-5), "{} is at {:?}", bone.name, bone.head);
    }
    assert!((bones[0].tail[1] - 2.0).abs() < 1e-5, "a bone reaches to the next one");
    assert_bounds(&asset.mesh, [0.0; 3], [1.0, 1.0, 0.0]);
    let Some(AttrColumn::U16x4(joints)) = asset.mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!() };
    assert_eq!(joints[0][0], 0, "the second joint of the list is the first bone");
}

#[test]
fn glb_writes_linear_colours_and_none_beside_a_painted_texture() {
    let mut cube = make_cube(1.0);
    let colors = vec![[0.5, 0.5, 1.0, 0.25]; cube.geom.vertex_count()];
    cube.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(colors));
    let file = export_glb_scene(&cube, None, &[]);
    let json = json_of(&file);
    let attributes = |json: &Json| json.get("meshes").unwrap().as_arr().unwrap()[0].get("primitives").unwrap().as_arr().unwrap()[0].get("attributes").unwrap().clone();
    let accessor = attributes(&json).get("COLOR_0").and_then(Json::as_usize).unwrap();
    let data = gltf_read::Accessors {
        views: json.get("bufferViews").unwrap().as_arr().unwrap(),
        accessors: json.get("accessors").unwrap().as_arr().unwrap(),
        bin: &file[28 + u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize..],
    };
    let written = data.floats(accessor, 4).unwrap();
    assert!((written[0] - 0.214).abs() < 1e-3 && written[2] == 1.0 && written[3] == 0.25, "{:?}", &written[..4]);
    let back = import_glb_scene(&file).unwrap().mesh;
    assert!((back.attrs.color0_vertex().unwrap()[0][0] - 0.5).abs() < 1e-5);

    let painted = export_glb_scene_with_pbr(&cube, None, &[], Some(&PbrTextureSet::new(4, 4)), TextureFormat::Png);
    assert!(attributes(&json_of(&painted)).get("COLOR_0").is_none(), "viewers would multiply the two");
}

#[test]
fn glb_keeps_the_edges_between_coloured_faces() {
    let mut cube = make_cube(1.0);
    let color = |t: usize| [(t / 2) as f32 / 6.0, 1.0, 0.0, 1.0];
    let corners: Vec<_> = (0..cube.geom.tri_count()).flat_map(|t| [color(t); 3]).collect();
    assert!(cube.set_corner_colors(corners));
    let back = import_glb_scene(&export_glb_scene(&cube, None, &[])).unwrap().mesh;
    let colors = back.attrs.color0_vertex().unwrap();
    for (corner, &v) in back.geom.tri_indices.iter().enumerate() {
        assert!((colors[v as usize][0] - color(corner / 3)[0]).abs() < 1e-4, "corner {corner}");
    }
}

const FBX_SCENE: &str = r#"; FBX 7.4.0 project file
; ----------------------------------------------------
FBXHeaderExtension:  {
	FBXVersion: 7400
	Creator: "Maker; of {things}"
}
GlobalSettings:  {
	Properties70:  {
		P: "UpAxis", "int", "Integer", "",2
		P: "UnitScaleFactor", "double", "Number", "",1
	}
}
Objects:  {
	Geometry: 10, "Geometry::", "Mesh" {
		Vertices: *12 {
			a: 0,0,0,100,0,0,
0,100,0,0,0,1e2
		} 
		PolygonVertexIndex: *12 {
			a: 0,2,-2,0,1,-4,0,3,-3,1,2,-4
		}
		LayerElementMaterial: 0 {
			MappingInformationType: "ByPolygon"
			Materials: *4 {
				a: 0,1,0,1
			}
		}
	}
	Model: 20, "Model::Left", "Mesh" {
		Properties70:  {
			P: "Lcl Translation", "Lcl Translation", "", "A",1000,0,0
			P: "RotationPivot", "Vector3D", "Vector", "",100,0,0
			P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,180
		}
		Shading: Y
		Culling: "CullingOff"
	}
	Model: 21, "Model::Right", "Mesh" {
		Properties70:  {
			P: "Lcl Scaling", "Lcl Scaling", "", "A",-1,1,1
		}
	}
	Material: 30, "Material::Glass", "" {
	}
	Material: 31, "Material::Steel", "" {
	}
}
Connections:  {
	;Model::Left, Model::RootNode
	C: "OO",20,0
	C: "OO",21,0
	C: "OO",10,20
	C: "OO",10,21
	C: "OO",30,20
	C: "OO",31,20
	C: "OO",31,21
	C: "OO",30,21
}
"#;

#[test]
fn fbx_text_and_binary_place_every_object_in_meters() {
    let mut binary = FBX_BIN_MAGIC.to_vec();
    binary.extend(7400u32.to_le_bytes());
    fbx_text::read(FBX_SCENE).unwrap().iter().for_each(|node| fbx_write_node(&mut binary, node, true));
    binary.extend([0; 13]);
    for file in [FBX_SCENE.as_bytes(), &binary] {
        let mesh = import_fbx_auto(file).unwrap().mesh;
        assert_eq!(mesh.geom.tri_count(), 8, "both objects show the one geometry");
        // Left turns around its pivot at 1 0 0 and moves by 10: x from 11 to 12. Right is mirrored: x from -1 to 0.
        assert_bounds(&mesh, [-1.0, 0.0, -1.0], [12.0, 1.0, 1.0]);
        assert!((volume(&mesh) - 2.0 / 6.0).abs() < 1e-4, "volume {}", volume(&mesh));
        assert_eq!(mesh.material_names, ["Glass", "Steel"]);
        assert_eq!(slots(&mesh), [0, 1, 0, 1, 1, 0, 1, 0], "each object has its own list of materials");
    }
}

#[test]
fn fbx_uses_the_order_of_rotation_and_both_kinds_of_pivots() {
    let property = |name: &str, values: &[f64]| {
        let mut props = vec![FbxProp::Str(name.into())];
        props.extend(values.iter().map(|&v| FbxProp::F64(v)));
        FbxNode { name: "P".into(), props, children: Vec::new() }
    };
    let matrix = |list: &[(&str, &[f64])]| {
        let mut transform = FbxTransform::default();
        list.iter().for_each(|(name, values)| transform.read(&property(name, values)));
        transform.matrix()
    };
    let close = |a: [f32; 3], b: [f32; 3]| assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} instead of {b:?}");
    let turn: (&str, &[f64]) = ("Lcl Rotation", &[90.0, 0.0, 90.0]);
    close(mat4_point(&matrix(&[turn]), [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
    close(mat4_point(&matrix(&[turn, ("RotationOrder", &[5.0])]), [0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0]);
    let scale: (&str, &[f64]) = ("Lcl Scaling", &[2.0, 1.0, 1.0]);
    close(mat4_point(&matrix(&[scale, ("ScalingPivot", &[1.0, 0.0, 0.0])]), [2.0, 0.0, 0.0]), [3.0, 0.0, 0.0]);
    close(mat4_point(&matrix(&[scale, ("ScalingOffset", &[0.0, 4.0, 0.0])]), [2.0, 0.0, 0.0]), [4.0, 4.0, 0.0]);
    let post: (&str, &[f64]) = ("PostRotation", &[0.0, 0.0, 90.0]);
    close(mat4_point(&matrix(&[("PreRotation", &[0.0, 0.0, 90.0]), post]), [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
}

/// A cube on two bones, with two materials.
pub(super) fn rigged_cube() -> (Mesh, Skeleton) {
    let mut cube = make_cube(2.0);
    cube.name = "Cube.001".into();
    cube.uv_smart_project(1.0, 0.02);
    cube.ensure_topology();
    cube.material_names = vec!["Skin".into(), "Eyes".into()];
    let faces = cube.topo.as_ref().unwrap().face_alive.len();
    attach_face_slots(&mut cube, (0..faces as u32).map(|f| f % 2).collect());
    let mut skeleton = Skeleton::new("2 Rig");
    let hip = skeleton.add_bone("Hip.L", None, [0.0, -1.0, 0.0], [0.0; 3], 0.0);
    skeleton.add_bone("Knee", Some(hip), [0.0, 0.5, 0.0], [0.0, 1.0, 0.0], 0.0);
    let vertices = cube.geom.vertex_count();
    let bones = (0..vertices).map(|v| if cube.geom.py[v] > 0.0 { [1, 0, 0, 0] } else { [0; 4] }).collect();
    cube.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_INDICES4, AttrColumn::U16x4(bones));
    cube.attrs.set_column(AttrDomain::Vertex, semantic::SKIN_WEIGHTS4, AttrColumn::Vec4(vec![[1.0, 0.0, 0.0, 0.0]; vertices]));
    (cube, skeleton)
}

fn assert_same_rig(asset: &mut SceneAsset, skeleton: &Skeleton) {
    let bones = &asset.skeleton.as_ref().expect("skeleton").bones;
    assert_eq!(bones.len(), skeleton.bones.len());
    for (a, b) in bones.iter().zip(&skeleton.bones) {
        assert_eq!(a.parent, b.parent);
        assert!(a.head.iter().zip(b.head).all(|(a, b)| (a - b).abs() < 1e-5), "{:?} instead of {:?}", a.head, b.head);
    }
    let Some(AttrColumn::U16x4(bones)) = asset.mesh.attrs.get(AttrDomain::Vertex, semantic::SKIN_INDICES4) else { panic!("no weights") };
    assert!((0..asset.mesh.geom.vertex_count()).all(|v| bones[v][0] == u16::from(asset.mesh.geom.py[v] > 0.0)));
    let mut posed = skeleton.clone();
    posed.bones[1].pose_location = [0.0, 0.5, 0.0];
    assert!(asset.mesh.evaluate_skin_dqs(&posed.evaluate().skin_dqs));
    assert!((bounds(&asset.mesh).1[1] - 1.5).abs() < 1e-4, "the bones move the mesh: {:?}", bounds(&asset.mesh));
}

#[test]
fn fbx_files_have_settings_an_object_and_its_connections() {
    let (cube, skeleton) = rigged_cube();
    let text = export_fbx_ascii(&cube, Some(&skeleton));
    let nodes = fbx_text::read(&text).unwrap();
    for needed in ["FBXHeaderExtension", "GlobalSettings", "Definitions", "Objects", "Connections"] {
        assert!(nodes.iter().any(|n| n.name == needed), "no {needed}");
    }
    for file in [text.into_bytes(), export_fbx_binary(&cube, Some(&skeleton))] {
        let mut asset = import_fbx_auto(&file).unwrap();
        assert_bounds(&asset.mesh, [-1.0; 3], [1.0; 3]);
        assert_eq!(asset.mesh.material_names, cube.material_names);
        assert_eq!(slots(&asset.mesh), slots(&cube));
        for (a, b) in asset.mesh.extract_triangle_uvs().iter().zip(cube.extract_triangle_uvs()) {
            assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5);
        }
        assert_same_rig(&mut asset, &skeleton);
    }
}

#[test]
fn fbx_files_from_before_the_settings_were_written_stay_in_meters() {
    let cut = |text: &str, name: &str| {
        let start = text.find(&format!("\n{name}: ")).unwrap() + 1;
        let end = start + text[start..].find("\n}\n").unwrap() + 3;
        format!("{}{}", &text[..start], &text[end..])
    };
    let text = cut(&cut(&export_fbx_ascii(&make_cube(2.0), None), "GlobalSettings"), "Connections");
    assert_bounds(&import_fbx_ascii(&text).unwrap().mesh, [-1.0; 3], [1.0; 3]);
}

const USD_SCENE: &str = r#"#usda 1.0
(
    "Two parts" # a note
    metersPerUnit = 0.01
    upAxis = "Z"
)

class "_Prototype" { def Mesh "Unseen" { int[] faceVertexCounts = [3] } }

def Xform "Root" (
    prepend apiSchemas = ["X"]
    customData = { string note = "def Mesh \"No\" {" }
)
{
    double3 xformOp:translate = (0, 0, 100)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Mesh "Plain"
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
        rel material:binding = </Root/Red>
    }

    def Mesh "Mapped" (active = true)
    {
        uniform token orientation = "leftHanded"
        int[] faceVertexCounts = [4, 3]
        int[] faceVertexIndices = [0, 3, 2, 1, 0, 1, 2]
        point3f[] points.timeSamples = { 0: [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)], 1: [] }
        texCoord2f[] primvars:UVMap = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "faceVarying"
        )
        int[] primvars:UVMap:indices = [0, 3, 2, 1, 3, 3, 3]
        float3 xformOp:rotateXYZ = (0, 0, 90)
        float3 xformOp:scale = (2, 1, 1)
        float3 xformOp:translate:pivot = (100, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate:pivot", "xformOp:rotateXYZ", "xformOp:scale", "!invert!xformOp:translate:pivot"]

        def GeomSubset "Lid" { int[] indices = [1]
            rel material:binding = </Root/Blue> }
    }

    def Mesh "Off" (
        active = false
    )
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (9000, 0, 0), (0, 9000, 0)]
    }
}
"#;

#[test]
fn usd_reads_every_mesh_in_meters_with_y_up() {
    let mesh = import_usda(USD_SCENE).unwrap().mesh;
    assert_eq!(mesh.geom.tri_count(), 4);
    assert_eq!(mesh.material_names, ["Red", "Blue", "Default"]);
    assert_eq!(slots(&mesh), [0, 2, 2, 1]);
    // Mapped: scaled along X to -1..1 around the pivot at 1, then turned, so it is 0..1 wide and 0..2 deep.
    assert_bounds(&mesh, [0.0, 1.0, -1.0], [1.0, 1.0, 2.0]);
    assert!(mesh.geom.ny[0] > 0.99, "up in the file is up in the scene");
    let uvs = mesh.extract_triangle_uvs();
    assert_eq!(uvs[..3], [[0.0; 2]; 3], "a mesh without UVs does not take those of the next");
    let quad = &mesh.geom.tri_indices[3..9];
    for (uv, &v) in uvs[3..9].iter().zip(quad) {
        assert_eq!(*uv, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]][v as usize - 3]);
    }
    assert_eq!(uvs[9..], [[0.0, 1.0]; 3]);
}

#[test]
fn usd_files_have_valid_names_and_are_no_subdivision_cages() {
    let (cube, skeleton) = rigged_cube();
    let text = export_usda(&cube, Some(&skeleton));
    assert!(text.contains("def Mesh \"Cube_001\"") && text.contains("def Skeleton \"_2_Rig\""), "{}", &text[..300]);
    assert!(text.contains("uniform token subdivisionScheme = \"none\""));
    assert!(text.contains("\"Hip_L\", \"Hip_L/Knee\""));
    let mut asset = import_usda(&text).unwrap();
    assert_bounds(&asset.mesh, [-1.0; 3], [1.0; 3]);
    assert_same_rig(&mut asset, &skeleton);
}

#[test]
fn damaged_text_files_end_in_an_error() {
    for (text, step) in [(FBX_SCENE, 7), (USD_SCENE, 7)] {
        for end in (0..text.len()).step_by(step) {
            let _ = (import_fbx_ascii(&text[..end]), import_usda(&text[..end]));
        }
    }
    assert!(import_usda(&"def Xform \"a\" {".repeat(5000)).is_err());
    assert!(import_fbx_ascii(&"a: {".repeat(5000)).is_err());
    let loops = r#""scenes":[{"nodes":[0,1]}],"nodes":[{"children":[1]},{"mesh":0,"children":[0]}]"#;
    let meshes = r#""meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]"#;
    assert_eq!(import_glb_scene(&triangle_glb(loops, meshes, "", &[])).unwrap().mesh.geom.tri_count(), 1);
}

#[test]
fn obj_keeps_uvs_and_materials() {
    let text = "mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\nvt 0 0\nvt .5 0\nvt .5 1\nvt 0 1\nvt 0.6 0.1\n\
        f 1 2 3\nusemtl Red paint\nf 1/1/1 2/2/1 3/3/1 4/4/1\nusemtl Blue\nf 2/-1 5/2 6/3 3/4\nusemtl Red paint\nf 1//1 2//1 3//1\n";
    let mesh = crate::io::import_obj("a", text).unwrap();
    assert_eq!(mesh.material_names, ["Red paint", "Blue", "Default"]);
    assert_eq!(slots(&mesh), [2, 0, 0, 1, 1, 0]);
    let uvs = mesh.extract_triangle_uvs();
    for t in 0..mesh.geom.tri_count() {
        for c in t * 3..t * 3 + 3 {
            let expected = match (mesh.geom.tri_to_face[t], mesh.geom.tri_indices[c]) {
                (1, 0) => [0.0, 0.0],
                (1, 1) | (2, 4) => [0.5, 0.0],
                (1, 2) | (2, 5) => [0.5, 1.0],
                (1, 3) | (2, 2) => [0.0, 1.0],
                (2, 1) => [0.6, 0.1],
                _ => [0.0, 0.0],
            };
            assert_eq!(uvs[c], expected, "triangle {t}");
        }
    }
}

#[test]
fn obj_keeps_its_own_normals() {
    let text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nvn 0.6 0 0.8\nf 1//1 2//2 3//-1 4//-2\n";
    let mesh = crate::io::import_obj("a", text).unwrap();
    let shown = mesh.shown_corner_normals();
    for (&corner, normal) in mesh.geom.tri_indices.iter().zip(shown) {
        let expected: [f32; 3] = if corner == 0 || corner == 3 { [0.0, 0.0, 1.0] } else { [0.6, 0.0, 0.8] };
        assert!(normal.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-3), "corner {corner}: {normal:?}");
    }
}

#[test]
fn stl_is_in_millimeters_with_z_up_and_keeps_detail_at_any_size() {
    let binary = |scale: f32| {
        let corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let mut out = vec![0; 80];
        out.extend(4u32.to_le_bytes());
        for t in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            out.extend([0; 12]);
            t.iter().flat_map(|&c| corners[c]).for_each(|v: f32| out.extend((v * scale).to_le_bytes()));
            out.extend([0; 2]);
        }
        out
    };
    // From a grain of dust to a mountain range.
    for scale in [1e-6, 0.01, 50.0, 1e9] {
        let mesh = crate::io::import_stl_auto("a", &binary(scale)).unwrap();
        assert_eq!((mesh.geom.vertex_count(), mesh.geom.tri_count()), (4, 4), "at {scale}");
        let (min, max) = bounds(&mesh);
        let size = scale / 1000.0;
        assert!((max[1] / size - 2.0).abs() < 1e-5 && (min[2] / size + 1.0).abs() < 1e-5, "{min:?} {max:?} at {scale}");
        let written = crate::io::export_stl_binary(&mesh.geom);
        let number = |at: usize| f32::from_le_bytes(written[at..at + 4].try_into().unwrap());
        let top = (0..12).map(|c| number(84 + c / 3 * 50 + 12 + c % 3 * 12 + 8)).fold(0.0, f32::max);
        assert!((top / (2.0 * scale) - 1.0).abs() < 1e-5, "{top} at {scale}");
    }
}

#[test]
fn a_file_with_several_objects_comes_apart_into_them() {
    let nodes = r#""scenes":[{"nodes":[0,1,2]}],"nodes":[
        {"name":"Crab","mesh":0},{"name":"Old","mesh":1,"translation":[0,0,4]},{"mesh":0,"translation":[9,0,0]}]"#;
    let meshes = r#""materials":[{"name":"Skin"},{"name":"Eyes"}],"meshes":[
        {"name":"Body","primitives":[{"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":0},"material":1}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":1}]}]"#;
    let whole = import_glb_scene(&triangle_glb(nodes, meshes, "", &[])).unwrap().mesh;
    let parts = whole.split_imported_parts().expect("three objects");
    assert_eq!(parts.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["Crab", "Old", "Body"]);
    assert_eq!(parts[0].material_names, ["Skin", "Eyes"]);
    assert_eq!(slots(&parts[0]), [0, 1]);
    assert_eq!(parts[1].material_names, ["Eyes"]);
    assert_bounds(&parts[1], [0.0, 0.0, 4.0], [1.0, 1.0, 4.0]);
    assert_bounds(&parts[2], [9.0, 0.0, 0.0], [10.0, 1.0, 0.0]);
    assert!(import_glb_scene(&export_glb_scene(&parts[0], None, &[])).unwrap().mesh.split_imported_parts().is_none());
}

#[test]
fn bodies_of_an_fbx_keep_their_own_weights_and_uvs() {
    // The same body twice, as two geometries on the same two bones, the second one half a meter up and with other weights.
    let geometry = |id: u32, y: f32, u: f32| {
        format!(
            "Geometry: {id}, \"Geometry::\", \"Mesh\" {{
                Vertices: *12 {{ a: 0,{y},0, 100,{y},0, 100,{y},-100, 0,{y},-100 }}
                PolygonVertexIndex: *4 {{ a: 0,1,2,-4 }}
                LayerElementUV: 0 {{
                    MappingInformationType: \"ByPolygonVertex\"
                    ReferenceInformationType: \"Direct\"
                    UV: *8 {{ a: {u},0, 1,0, 1,1, 0,1 }}
                }}
            }}\n"
        )
    };
    let skin = |id: u32, bone_of: [u32; 2]| {
        let cluster = |n: u32, points: &str| {
            format!("Deformer: {}, \"SubDeformer::\", \"Cluster\" {{ Indexes: *2 {{ a: {points} }} Weights: *2 {{ a: 1,1 }} }}\n", id + n)
        };
        let objects = format!("Deformer: {id}, \"Deformer::\", \"Skin\" {{ }}\n") + &cluster(1, "0,1") + &cluster(2, "2,3");
        let links = format!(
            "C: \"OO\",{0},{id}\nC: \"OO\",{1},{id}\nC: \"OO\",{2},{0}\nC: \"OO\",{3},{1}\n",
            id + 1, id + 2, bone_of[0], bone_of[1]
        );
        (objects, links)
    };
    let (skin_a, links_a) = skin(50, [30, 31]);
    let (skin_b, links_b) = skin(60, [31, 30]);
    let file = format!(
        "; FBX 7.4.0 project file\nGlobalSettings: {{ Properties70: {{ P: \"UpAxis\", \"int\", \"Integer\", \"\",1\nP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1 }} }}
        Objects: {{\n{}{}
            Model: 20, \"Model::body\", \"Mesh\" {{ }}
            Model: 21, \"Model::body.old\", \"Mesh\" {{ }}
            Model: 30, \"Model::Root\", \"LimbNode\" {{ }}
            Model: 31, \"Model::Tip\", \"LimbNode\" {{ }}
            {skin_a}{skin_b}
        }}
        Connections: {{
            C: \"OO\",10,20\nC: \"OO\",11,21\nC: \"OO\",20,0\nC: \"OO\",21,0\nC: \"OO\",30,0\nC: \"OO\",31,30
            C: \"OO\",50,10\nC: \"OO\",60,11
            {links_a}{links_b}
        }}\n",
        geometry(10, 0.0, 0.25), geometry(11, 50.0, 0.75)
    );
    let asset = import_fbx_ascii(&file).unwrap();
    assert_eq!(asset.skeleton.as_ref().unwrap().bones.len(), 2);
    let parts = asset.mesh.split_imported_parts().expect("two bodies");
    assert_eq!(parts.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["body", "body.old"]);
    assert_bounds(&parts[1], [0.0, 0.5, -1.0], [1.0, 0.5, 0.0]);
    for (part, bones, u) in [(&parts[0], [0, 0, 1, 1], 0.25), (&parts[1], [1, 1, 0, 0], 0.75)] {
        assert_eq!(part.topo.as_ref().unwrap().face_alive.len(), 1, "a quad stays one");
        let (joints, _) = crate::skin_rest::influences(&part.attrs, 4).expect("weights");
        assert_eq!(joints.iter().map(|j| j[0]).collect::<Vec<_>>(), bones);
        assert_eq!(part.attrs.uv0_vertex().unwrap()[0], [u, 0.0]);
        assert!(exported_skeleton(part, asset.skeleton.as_ref().unwrap()).is_some());
    }
}

#[test]
fn bones_that_nothing_hangs_on_go_on_as_long_as_the_one_above() {
    let (cube, _) = rigged_cube();
    let mut skeleton = Skeleton::new("Leg");
    let thigh = skeleton.add_bone("Thigh", None, [0.0; 3], [0.02, 0.0, 0.0], 0.0);
    skeleton.add_bone("Foot", Some(thigh), [0.02, 0.0, 0.0], [0.03, 0.0, 0.0], 0.0);
    skeleton.add_bone("Claw", Some(thigh), [0.0, 0.0, 0.05], [0.0, 0.0, 0.06], 0.0);
    // The files that ditto3D writes as GLB say where a bone ends. Those of others don't.
    let mut glb = export_glb_scene(&cube, Some(&skeleton), &[]);
    let named: Vec<usize> = (0..glb.len() - 6).filter(|&i| glb[i..].starts_with(b"\"tail\"")).collect();
    assert_eq!(named.len(), 3);
    for at in named {
        glb[at + 1] = b'_';
    }
    let read = [
        ("fbx", import_fbx_auto(&export_fbx_binary(&cube, Some(&skeleton)))),
        ("glb", import_glb_scene(&glb)),
        ("usd", import_usda(&export_usda(&cube, Some(&skeleton)))),
    ];
    for (kind, asset) in read {
        let bones = asset.unwrap().skeleton.expect("skeleton").bones;
        for (name, end) in [("Thigh", [0.02, 0.0, 0.0]), ("Foot", [0.04, 0.0, 0.0]), ("Claw", [0.0, 0.0, 0.07])] {
            let bone = bones.iter().find(|b| b.name == name).unwrap();
            assert!(bone.tail.iter().zip(end).all(|(a, b)| (a - b).abs() < 1e-5), "{kind} {name}: {:?} instead of {end:?}", bone.tail);
        }
    }
}

#[test]
fn the_last_bone_of_a_posed_glb_is_turned_with_its_joint() {
    let (cube, _) = rigged_cube();
    let mut skeleton = Skeleton::new("Arm");
    let lower = skeleton.add_bone("Lower", None, [0.1, -1.0, 0.0], [0.1, 0.0, 0.0], 0.0);
    skeleton.add_bone("Upper", Some(lower), [0.1, 0.0, 0.0], [0.1, 1.0, 0.0], 0.0);
    let around_z = |degrees: f32| {
        let half = degrees.to_radians() / 2.0;
        [0.0, 0.0, half.sin(), half.cos()]
    };
    for (first, last) in [(0.0, 0.0), (0.0, 45.0), (30.0, 0.0), (30.0, 45.0)] {
        skeleton.bones[0].pose_rotation = around_z(first);
        skeleton.bones[1].pose_rotation = around_z(last);
        let mut glb = export_glb_scene(&cube, Some(&skeleton), &[]);
        // As in the files of others, which don't say where a bone ends.
        let named: Vec<usize> = (0..glb.len() - 6).filter(|&i| glb[i..].starts_with(b"\"tail\"")).collect();
        assert_eq!(named.len(), 2);
        for at in named {
            glb[at + 1] = b'_';
        }
        let bones = import_glb_scene(&glb).unwrap().skeleton.expect("skeleton").bones;
        for (bone, end) in bones.iter().zip(skeleton.evaluate().world_tails) {
            let off = bone.tail.iter().zip(end).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(off < 1e-5, "{first} {last} {}: {:?} instead of {end:?}", bone.name, bone.tail);
        }
    }
}

/// A cube with a top of its own material, and one more material that no face has.
fn two_material_cube() -> Mesh {
    let mut cube = make_cube(1.0);
    let g = &cube.geom;
    let mut slots = vec![0u32; g.tri_to_face.iter().max().map_or(0, |&f| f as usize + 1)];
    for t in 0..g.tri_count() {
        if g.tri_indices[t * 3..t * 3 + 3].iter().all(|&v| g.py[v as usize] > 0.0) {
            slots[g.tri_to_face[t] as usize] = 1;
        }
    }
    attach_face_slots(&mut cube, slots);
    cube.material_names = vec!["Body".into(), "Outline \"glow\"".into(), "Spare".into()];
    cube
}

/// The slot, height of the middle and winding of every triangle, in no particular order.
fn slot_triangles(mesh: &Mesh) -> Vec<(u32, [i32; 3])> {
    let g = &mesh.geom;
    let middle = |c: &[f32], t: usize| (g.tri_indices[t * 3..t * 3 + 3].iter().map(|&v| c[v as usize]).sum::<f32>() * 100.0).round() as i32;
    let mut found: Vec<_> = slots(mesh).into_iter().enumerate().map(|(t, s)| (s, [middle(&g.px, t), middle(&g.py, t), middle(&g.pz, t)])).collect();
    found.sort_unstable();
    found
}

fn list<'a>(json: &'a Json, key: &str) -> &'a [Json] {
    json.get(key).and_then(Json::as_arr).unwrap_or(&[])
}

#[test]
fn glb_keeps_the_material_slots() {
    let cube = two_material_cube();
    let set = PbrTextureSet::new(4, 4);
    for maps in [None, Some(&set)] {
        let file = export_glb_scene_with_pbr(&cube, None, &[], maps, TextureFormat::Png);
        let json = json_of(&file);
        let primitives = list(&list(&json, "meshes")[0], "primitives");
        let materials: Vec<_> = primitives.iter().map(|p| p.get("material").and_then(Json::as_usize)).collect();
        assert_eq!(materials, [Some(0), Some(1)]);
        assert_eq!(list(&json, "images").len(), if maps.is_some() { 3 } else { 0 }, "materials share the maps of the mesh");
        let back = import_glb_scene(&file).unwrap().mesh;
        assert_eq!(back.material_names, cube.material_names);
        assert_eq!(slot_triangles(&back), slot_triangles(&cube));
        assert!((volume(&back) - volume(&cube)).abs() < 1e-5);
        assert_eq!(back.geom.vertex_count(), 24, "each side has its own vertices, for its edges are sharp");
    }
}

#[test]
fn glb_gives_every_material_its_own_maps() {
    use crate::fill_maps::PackedPbrMaps;
    let mut cube = two_material_cube();
    let vertices = cube.geom.vertex_count();
    cube.attrs.set_column(AttrDomain::Vertex, semantic::UV0, AttrColumn::Vec2(vec![[0.25, 0.75]; vertices]));
    let flat = |size: u32, colour: i32| PackedPbrMaps::new(size, size, &vec![colour; (size * size) as usize], None, None).unwrap();
    let mut stack = MaterialLayerStack::new(8, 8);
    let layer = stack.add_fill_layer("Imported Material", [1.0; 4], 0.0, 0.5, 0.5);
    stack.set_slot_maps(layer, 0, flat(8, 0x00FF_0000));
    stack.set_slot_maps(layer, 1, flat(1, 0x0000_FF00));
    stack.set_slot_maps(layer, 2, flat(8, 0x00FF_0000));
    stack.evaluate_dirty();
    let json = json_of(&export_glb_scene_painted(&cube, None, &[], &stack, TextureFormat::Png));
    let materials = list(&json, "materials");
    let look = |slot: usize| materials[slot].get("pbrMetallicRoughness").unwrap();
    let texture = |slot: usize| look(slot).get("baseColorTexture").and_then(|t| t.get("index")).and_then(Json::as_usize);
    assert_eq!((materials.len(), texture(0), texture(1), texture(2)), (3, Some(0), None, Some(0)));
    let colour: Vec<f64> = list(look(1), "baseColorFactor").iter().filter_map(Json::as_f64).collect();
    assert_eq!(colour, [0.0, 1.0, 0.0, 1.0], "a material without textures keeps its plain colour");
    assert_eq!(list(&json, "images").len(), 3);
}

#[test]
fn files_say_which_materials_hide_their_backs() {
    let mut cube = two_material_cube();
    let glb = |cube: &Mesh| import_glb_scene(&export_glb_scene(cube, None, &[])).unwrap().mesh.hidden_backs.slots().to_vec();
    let of_objects = |cube: &Mesh| {
        let files = [import_fbx_binary(&export_fbx_binary(cube, None)), import_usda(&export_usda(cube, None))];
        files.map(|read| read.unwrap().mesh.hidden_backs.slots().to_vec())
    };
    assert!(glb(&cube).is_empty() && of_objects(&cube).iter().all(Vec::is_empty));
    cube.hidden_backs.set(1, true);
    assert_eq!(glb(&cube), [1]);
    assert!(of_objects(&cube).iter().all(Vec::is_empty), "FBX and USD can say it only of a whole object");
    cube.hidden_backs.set(0, true);
    assert_eq!(glb(&cube), [0, 1]);
    assert_eq!(of_objects(&cube)[0], [0, 1]);
    assert!(!of_objects(&cube)[1].is_empty());
    let mut bare = make_cube(1.0);
    assert!(glb(&bare).is_empty());
    bare.hidden_backs.set(0, true);
    assert_eq!(glb(&bare), [0]);
}

/// Two triangles with a material each, in a text FBX. The first leans although it is flat.
const TWO_LOOKS: &str = r#"; FBX 7.4.0 project file
Definitions: {
    ObjectType: "Material" {
        PropertyTemplate: "FbxSurfacePhong" {
            Properties70: {
                P: "DiffuseColor", "Color", "", "A",0.5,0.5,0.5
                P: "DiffuseFactor", "Number", "", "A",0.5
            }
        }
    }
}
Objects: {
    Geometry: 1, "Geometry::", "Mesh" {
        Vertices: *12 { a: 0,0,0, 1,0,0, 0,1,0, 1,1,0 }
        PolygonVertexIndex: *6 { a: 0,1,-3,1,3,-3 }
        LayerElementNormal: 0 {
            MappingInformationType: "ByPolygonVertex"
            ReferenceInformationType: "IndexToDirect"
            Normals: *6 { a: 0.6,0,0.8, 0,0,1 }
            NormalsIndex: *6 { a: 0,0,0,1,1,1 }
        }
        LayerElementMaterial: 0 {
            MappingInformationType: "ByPolygon"
            ReferenceInformationType: "IndexToDirect"
            Materials: *2 { a: 0,1 }
        }
    }
    Model: 2, "Model::Flag", "Mesh" {
        Properties70: { P: "Lcl Scaling", "Lcl Scaling", "", "A",SCALE }
    }
    Material: 3, "Material::Cloth", "" {
        Properties70: { P: "DiffuseColor", "Color", "", "A",0.2,0.4,1 }
    }
    Material: 4, "Material::Glow", "" {
        Properties70: {
            P: "EmissiveColor", "Color", "", "A",0,1,0.5
            P: "EmissiveFactor", "Number", "", "A",3
        }
    }
}
Connections: {
    C: "OO",1,2
    C: "OO",2,0
    C: "OO",3,2
    C: "OO",4,2
}
"#;

#[test]
fn fbx_keeps_normals_and_plain_colours() {
    // Stretched and mirrored in X: the normal leans the other way, and less than before.
    let lean = |x: f32, z: f32| [x / x.hypot(z), 0.0, z / x.hypot(z)];
    for (scale, leaning) in [("1,1,1", lean(0.6, 0.8)), ("-2,1,1", lean(-0.3, 0.8))] {
        let mesh = import_fbx_ascii(&TWO_LOOKS.replace("SCALE", scale)).unwrap().mesh;
        assert_eq!(mesh.material_names, ["Cloth", "Glow"]);
        let shown = mesh.shown_corner_normals();
        for (corners, slot) in shown.chunks_exact(3).zip(slots(&mesh)) {
            let expected = if slot == 0 { leaning } else { [0.0, 0.0, 1.0] };
            for n in corners {
                assert!(n.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-3), "{n:?} instead of {expected:?} at scale {scale}");
            }
        }
        let cloth = mesh.imported_materials.slot(0).unwrap();
        assert_eq!((cloth.base_color, cloth.emissive), ([0.1, 0.2, 0.5, 1.0], [0.0; 3]));
        let glow = mesh.imported_materials.slot(1).unwrap();
        assert_eq!((glow.base_color, glow.emissive), ([0.25, 0.25, 0.25, 1.0], [0.0, 3.0, 1.5]));
        assert_eq!((glow.base_picture, glow.metallic, glow.roughness), (None, 0.0, 0.5));
    }
}

#[test]
fn glb_hands_out_its_colours_and_pictures() {
    let nodes = r#""scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":1}]"#;
    let meshes = r#""materials":[
        {"name":"Unused"},
        {"name":"Skin","pbrMetallicRoughness":{"baseColorTexture":{"index":1},"metallicRoughnessTexture":{"index":0}},
         "occlusionTexture":{"index":0,"strength":0.5},"normalTexture":{"index":2,"scale":2}},
        {"name":"Glass","alphaMode":"BLEND","emissiveFactor":[0.5,0,1],"extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":4}},
         "pbrMetallicRoughness":{"baseColorFactor":[0.1,0.2,0.3,0.4],"metallicFactor":0.25}}],
        "textures":[{"source":1},{"source":0,"extensions":{"EXT_texture_webp":{"source":2}}},{"source":7}],
        "images":[{"bufferView":1},{"bufferView":1,"name":"orm.PNG"},{"bufferView":1,"name":"skin"}],
        "meshes":[{"name":"A","primitives":[{"attributes":{"POSITION":0},"material":2}]},
                  {"name":"B","primitives":[{"attributes":{"POSITION":0},"material":1},{"attributes":{"POSITION":0}}]}]"#;
    let picture = b"\x89PNG and not a picture";
    let whole = import_glb_scene_undecoded(&triangle_glb(nodes, meshes, "", picture)).unwrap().mesh;
    let parts = whole.split_imported_parts().unwrap();
    assert_eq!(parts[0].material_names, ["Glass"]);
    assert_eq!([&parts[0], &parts[1]].map(|part| part.hidden_backs.slots()), [[0], [0]], "only a material shows one side unless it says otherwise");
    let glass = parts[0].imported_materials.slot(0).unwrap();
    assert_eq!((glass.base_color, glass.metallic, glass.roughness), ([0.1, 0.2, 0.3, 0.4], 0.25, 1.0));
    assert_eq!((glass.emissive, glass.opaque, glass.base_picture), ([2.0, 0.0, 4.0], false, None));

    assert_eq!(parts[1].material_names, ["Skin", "Default"]);
    let looks = &parts[1].imported_materials;
    let skin = looks.slot(0).unwrap();
    assert_eq!(skin.metal_rough_picture, skin.occlusion_picture, "one picture serves both");
    assert_eq!((skin.normal_picture, skin.occlusion_strength), (None, 0.5), "a missing picture is left out");
    let named = |at: Option<u32>| looks.pictures[at.unwrap() as usize].name.as_str();
    assert_eq!((named(skin.base_picture), named(skin.metal_rough_picture)), ("skin.png", "orm.PNG"));
    assert_eq!((looks.pictures.len(), looks.pictures[0].bytes.as_slice()), (2, picture.as_slice()));
    assert!(looks.slot(1).is_none(), "a part without a material says nothing");
}

/// Two squares beside each other, each on a UV tile of its own.
fn two_tiles() -> Mesh {
    let positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0];
    let triangles = [0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2];
    let mut mesh = Mesh::from_triangles("Two tiles", &positions, &triangles);
    let uvs = triangles.iter().map(|&v| [positions[v as usize * 3], positions[v as usize * 3 + 1]]).collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
    mesh.material_names = vec!["Coat".into()];
    mesh
}

/// The value of texel `x` in the lowest row, of an image that a file holds.
fn texel(json: &Json, file: &[u8], image: &str, x: usize, srgb: bool) -> [f32; 4] {
    let images = list(json, "images");
    let found = images.iter().find(|i| i.get("name").and_then(Json::as_str) == Some(image)).unwrap_or_else(|| panic!("no {image}"));
    let view = &list(json, "bufferViews")[found.get("bufferView").and_then(Json::as_usize).unwrap()];
    let number = |key: &str| view.get(key).and_then(Json::as_usize).unwrap();
    let bin = 28 + u32::from_le_bytes(file[12..16].try_into().unwrap()) as usize + number("byteOffset");
    let tex = crate::image_io::decode_png(&file[bin..bin + number("byteLength")], srgb).unwrap();
    tex.data[(tex.height as usize - 1) * tex.width as usize + x]
}

fn is_near(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.01)
}

#[test]
fn glb_has_a_material_for_every_uv_tile() {
    let mesh = two_tiles();
    let mut stack = MaterialLayerStack::new_udim(8, 8, 2, 1);
    stack.add_fill_layer("Base", [1.0; 4], 0.0, 0.5, 0.5);
    stack.evaluate_full();
    for (i, px) in stack.composite.base_color.data.iter_mut().enumerate() {
        *px = if i % 16 < 8 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] };
    }
    let file = export_glb_scene_painted(&mesh, None, &[], &stack, TextureFormat::Png);
    let json = json_of(&file);
    let names: Vec<_> = list(&json, "materials").iter().filter_map(|m| m.get("name").and_then(Json::as_str)).collect();
    assert_eq!(names, ["Coat.1001", "Coat.1002"]);
    assert_eq!(list(&list(&json, "meshes")[0], "primitives").len(), 2);
    assert!(is_near(&texel(&json, &file, "Coat_1001_base_color", 7, true), &[1.0, 0.0, 0.0]));
    assert!(is_near(&texel(&json, &file, "Coat_1002_base_color", 0, true), &[0.0, 0.0, 1.0]));
    let back = import_glb_scene(&file).unwrap().mesh;
    assert_eq!(slots(&back), [0, 0, 1, 1]);
    assert!(back.extract_triangle_uvs().iter().any(|uv| uv[0] == 2.0), "the UVs stay where they were");

    // The number of a slot stays the same.
    let mut both = two_tiles();
    both.material_names = vec!["Coat".into(), "Eyes".into()];
    let json = json_of(&export_glb_scene_painted(&both, None, &[], &stack, TextureFormat::Png));
    let names: Vec<_> = list(&json, "materials").iter().filter_map(|m| m.get("name").and_then(Json::as_str)).collect();
    assert_eq!(names, ["Coat.1001", "Eyes", "Coat.1002"]);

    // So do programs that count by the primitives.
    both.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(vec![0, 1, 0, 0]));
    let json = json_of(&export_glb_scene_painted(&both, None, &[], &stack, TextureFormat::Png));
    let order: Vec<_> = list(&list(&json, "meshes")[0], "primitives").iter().filter_map(|p| p.get("material").and_then(Json::as_usize)).collect();
    assert_eq!(order, [0, 1, 2]);

    // A mesh that lies on one of them has a material with its own name.
    let mut right = two_tiles();
    let uvs = right.extract_triangle_uvs().into_iter().map(|[u, v]| [u / 2.0 + 1.0, v]).collect();
    right.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
    let file = export_glb_scene_painted(&right, None, &[], &stack, TextureFormat::Png);
    let json = json_of(&file);
    assert_eq!(list(&json, "materials").len(), 1);
    assert!(is_near(&texel(&json, &file, "Coat_base_color", 0, true), &[0.0, 0.0, 1.0]));

    let paths: Vec<String> = (0..).map_while(|i| export_material_file(&mesh, &[(None, &stack)], "Cup 1", "tex", i)).map(|f| f.path).collect();
    assert_eq!(paths[..3], ["Cup 1.mtlx", "tex/Coat_base_color.1001.png", "tex/Coat_base_color.1002.png"]);
    assert_eq!(paths.len(), 1 + 6 * 2);
    let xml = String::from_utf8(export_material_file(&mesh, &[(None, &stack)], "Cup 1", "tex", 0).unwrap().bytes).unwrap();
    assert!(xml.contains("value=\"tex/Coat_base_color.&lt;UDIM&gt;.png\" colorspace=\"srgb_texture\""), "{xml}");
}

/// Layers with a glow of 4, one channel that OpenPBR has and three that it doesn't.
fn stack_with_channels() -> MaterialLayerStack {
    let mut stack = MaterialLayerStack::new(4, 4);
    let layer = stack.add_fill_layer("Base", [0.8, 0.4, 0.2, 1.0], 0.0, 0.5, 0.5);
    stack.register_custom_channel("Emission mask", [0.0; 4], ColorDepth::U8Linear, ColorSpace::Data, false);
    stack.register_custom_channel("emission_mask", [0.0; 4], ColorDepth::F16Half, ColorSpace::Data, true);
    stack.register_custom_channel("Flow", [0.0; 4], ColorDepth::F16Half, ColorSpace::LinearSrgb, true);
    stack.register_custom_channel("Subsurface", [0.0; 4], ColorDepth::U8Linear, ColorSpace::Data, false);
    stack.set_fill_custom_channel(layer, "Emission mask", [0.6, 0.6, 0.6, 1.0]);
    stack.set_fill_custom_channel(layer, "emission_mask", [-3.0, -3.0, -3.0, 1.0]);
    stack.set_fill_custom_channel(layer, "Flow", [2.0, -1.0, 0.0, 1.0]);
    stack.set_fill_custom_channel(layer, "Subsurface", [0.2, 0.2, 0.2, 1.0]);
    stack.evaluate_full();
    stack.composite.height.data.iter_mut().for_each(|px| *px = [0.25]);
    stack.composite.emissive.data.iter_mut().enumerate().for_each(|(i, px)| *px = if i == 0 { [4.0, 2.0, 0.0] } else { [0.0; 3] });
    stack
}

#[test]
fn glb_keeps_bright_glow_and_every_channel() {
    let mut cube = make_cube(1.0);
    cube.uv_smart_project(1.0, 0.02);
    let stack = stack_with_channels();
    let file = export_glb_scene_painted(&cube, None, &[], &stack, TextureFormat::Png);
    let json = json_of(&file);
    let material = &list(&json, "materials")[0];
    let strength = material.get("extensions").and_then(|e| e.get("KHR_materials_emissive_strength")).and_then(|e| e.get("emissiveStrength"));
    assert_eq!(strength.and_then(Json::as_f64), Some(4.0));
    assert!(is_near(&texel(&json, &file, "Material_emission_color", 0, true), &[1.0, 0.5, 0.0]));
    assert_eq!(texel(&json, &file, "Material_emission_color", 1, true)[..3], [0.0; 3], "what doesn't glow stays black");

    let graph = &list(json.get("extensions").unwrap().get("KHR_texture_procedurals").unwrap(), "procedurals")[0];
    let Some(Json::Obj(outputs)) = graph.get("outputs") else { panic!("no outputs") };
    let found: Vec<_> = outputs.iter().map(|(name, o)| (name.as_str(), o.get("type").and_then(Json::as_str).unwrap())).collect();
    let expected = [
        ("Emission_mask", "float"),
        ("Flow", "vector3"),
        ("base_color", "color3"),
        ("emission_mask_2", "float"),
        ("height", "float"),
        ("subsurface_color", "color3"),
        ("subsurface_weight", "float"),
    ];
    assert_eq!(found, expected);
    assert_eq!(outputs["Emission_mask"].get("uiname").and_then(Json::as_str), Some("Emission mask"));

    let maps = import_glb_scene(&file).unwrap().pbr_textures.unwrap();
    assert!(is_near(&maps.height.data[0], &[0.25]) && maps.height.data.len() == 16, "{:?}", maps.height.data);
    let custom = maps.custom;
    assert!(!custom.contains_key("height"));
    let first = |name: &str| custom[name].data[0];
    assert!(is_near(&first("Emission mask"), &[0.6]) && is_near(&first("emission_mask"), &[-3.0]), "{:?}", first("emission_mask"));
    assert!(is_near(&first("Flow"), &[2.0, -1.0, 0.0]) && is_near(&first("subsurface"), &[0.2]));
}

#[test]
fn glb_has_reflections_and_thin_films_where_gltf_puts_them() {
    let mut cube = make_cube(1.0);
    cube.uv_smart_project(1.0, 0.02);
    let mut stack = MaterialLayerStack::new(4, 4);
    let layer = stack.add_fill_layer("Base", [0.8, 0.4, 0.2, 1.0], 0.0, 0.5, 0.5);
    let channels = [("Specular IOR", 1.8), ("Specular weight", 0.0), ("Thin film", 0.6), ("Thin film thickness", 2.0), ("Thin film IOR", 0.5)];
    for (name, value) in channels {
        stack.register_custom_channel(name, [0.0; 4], ColorDepth::F16Half, ColorSpace::Data, true);
        stack.set_fill_custom_channel(layer, name, [value, value, value, 1.0]);
    }
    stack.evaluate_full();
    let file = export_glb_scene_painted(&cube, None, &[], &stack, TextureFormat::Png);
    let json = json_of(&file);
    let extensions = list(&json, "materials")[0].get("extensions").unwrap();
    let number = |extension: &str, field: &str| extensions.get(extension).and_then(|e| e.get(field)).and_then(Json::as_f64).unwrap() as f32;
    assert!((number("KHR_materials_ior", "ior") - 1.8).abs() < 1e-3);
    assert_eq!(number("KHR_materials_iridescence", "iridescenceThicknessMaximum"), 2000.0);
    assert_eq!(number("KHR_materials_iridescence", "iridescenceIor"), 1.4, "glTF allows none below 1");
    assert!(extensions.get("KHR_materials_specular").and_then(|e| e.get("specularTexture")).is_some());
    assert_eq!(texel(&json, &file, "Material_specular_weight", 0, false)[3], 0.0, "no reflection is not the same as nothing said");
    let graph = &list(json.get("extensions").unwrap().get("KHR_texture_procedurals").unwrap(), "procedurals")[0];
    let Some(Json::Obj(outputs)) = graph.get("outputs") else { panic!("no outputs") };
    assert_eq!(outputs.keys().collect::<Vec<_>>(), ["base_color", "thin_film_ior"]);
}

#[test]
fn glb_keeps_fine_steps_and_height_beyond_the_range_of_a_picture() {
    let mut cube = make_cube(1.0);
    cube.uv_smart_project(1.0, 0.02);
    let mut stack = MaterialLayerStack::new(4, 4);
    let layer = stack.add_fill_layer("Base", [0.8, 0.4, 0.2, 1.0], 0.0, 0.5, 0.5);
    for (name, value) in [("Opacity", 0.5012), ("Anisotropy", 0.3012), ("Fuzz", 1.0), ("Fuzz roughness", 0.7012)] {
        stack.register_custom_channel(name, [0.0; 4], ColorDepth::F16Half, ColorSpace::Data, true);
        stack.set_fill_custom_channel(layer, name, [value, value, value, 1.0]);
    }
    stack.evaluate_full();
    let plain = json_of(&export_glb_scene_painted(&cube, None, &[], &stack, TextureFormat::Png));
    assert!(plain.get("extensions").is_none(), "without a height or channels of its own, it needs no graph");

    stack.composite.height.data.iter_mut().enumerate().for_each(|(i, px)| *px = [i as f32 / 10.0 - 0.3]);
    for format in [TextureFormat::Webp, TextureFormat::Png, TextureFormat::Jpeg] {
        let file = export_glb_scene_painted(&cube, None, &[], &stack, format);
        let json = json_of(&file);
        let fine = |image: &str, at: usize, value: f32| {
            let found = texel(&json, &file, image, 0, false)[at];
            assert!((found - value).abs() < 1e-4, "{image}: {found} is not {value}");
        };
        fine("Material_base_color", 3, 0.5012);
        fine("Material_specular_roughness_anisotropy", 2, 0.3012);
        fine("Material_sheen_color", 3, 0.7012);
        let height = import_glb_scene(&file).unwrap().pbr_textures.unwrap().height;
        assert!(height.data.iter().enumerate().all(|(i, px)| (px[0] - (i as f32 / 10.0 - 0.3)).abs() < 1e-4), "{:?}", height.data);
    }
}

#[test]
fn glb_textures_have_the_chosen_format_where_it_keeps_them_right() {
    let mut cube = make_cube(1.0);
    cube.uv_smart_project(1.0, 0.02);
    let mut stack = stack_with_channels();
    let kinds = |stack: &MaterialLayerStack, format| {
        let json = json_of(&export_glb_scene_painted(&cube, None, &[], stack, format));
        let kind = |i: &Json| (i.get("name").and_then(Json::as_str).unwrap().replace("Material_", ""), i.get("mimeType").and_then(Json::as_str).unwrap()["image/".len()..].to_string());
        let required = json.get("extensionsRequired").is_some();
        (list(&json, "images").iter().map(kind).collect::<std::collections::BTreeMap<_, _>>(), required)
    };
    let (png, required) = kinds(&stack, TextureFormat::Png);
    assert!(png.values().all(|kind| kind == "png") && !required);
    let (webp, required) = kinds(&stack, TextureFormat::Webp);
    let fine: Vec<_> = webp.iter().filter(|(_, kind)| *kind != "webp").map(|(name, _)| name.as_str()).collect();
    assert_eq!(fine, ["Flow", "emission_mask_2", "height"], "more than 256 steps");
    assert!(required);
    let (jpeg, required) = kinds(&stack, TextureFormat::Jpeg);
    let colors: Vec<_> = jpeg.iter().filter(|(_, kind)| *kind == "jpeg").map(|(name, _)| name.as_str()).collect();
    assert_eq!(colors, ["base_color", "emission_color"]);
    assert!(!required && jpeg.values().all(|kind| kind != "webp"));
    stack.composite.base_color.data[0][3] = 0.5;
    assert_eq!(kinds(&stack, TextureFormat::Jpeg).0["base_color"], "png", "JPEG has no transparency");
}

#[test]
fn materialx_has_a_surface_for_every_slot_and_all_channels() {
    let cube = two_material_cube();
    let stack = stack_with_channels();
    let files: Vec<_> = (0..).map_while(|i| export_material_file(&cube, &[(Some(0), &stack)], "Cup", "", i)).collect();
    let xml = std::str::from_utf8(&files[0].bytes).unwrap();
    for needed in [
        "<surfacematerial name=\"Body\" type=\"material\">",
        "<surfacematerial name=\"Outline__glow_\" type=\"material\" uiname=\"Outline &quot;glow&quot;\">",
        "<surfacematerial name=\"Spare\"",
        "<input name=\"base_color\" type=\"color3\" nodegraph=\"NG_Body\" output=\"base_color\" ditto3d_average=\"0.8",
        "<input name=\"emission_luminance\" type=\"float\" value=\"4\" />",
        "<input name=\"subsurface_weight\" type=\"float\" nodegraph=\"NG_Body\"",
        "<output name=\"Emission_mask\" type=\"float\" nodename=\"Emission_mask__image\" uiname=\"Emission mask\" />",
        "<output name=\"height\" type=\"float\"",
    ] {
        assert!(xml.contains(needed), "no {needed} in {xml}");
    }
    assert!(!xml.contains("<input name=\"Emission_mask\""), "the surface has no such input");
    let names: Vec<_> = files[1..].iter().map(|f| f.path.as_str()).collect();
    assert_eq!(names[..2], ["Body_base_color.png", "Body_base_metalness.png"]);
    assert!(names.iter().all(|name| xml.contains(name)) && names.len() == 11, "{names:?}");
    assert!(files[1..].iter().all(|f| crate::image_io::decode_png(&f.bytes, false).is_ok()));
}

#[test]
fn usd_keeps_the_material_slots() {
    let mut cube = two_material_cube();
    let back = import_usda(&export_usda(&cube, None)).unwrap().mesh;
    assert_eq!(back.material_names, cube.material_names[..2]);
    assert_eq!(slot_triangles(&back), slot_triangles(&cube));
    cube.attrs.remove(AttrDomain::Face, semantic::MATERIAL_SLOT);
    assert_eq!(import_usda(&export_usda(&cube, None)).unwrap().mesh.material_names, ["Body"]);
}

#[test]
fn glb_preserves_utf8_and_json_escaped_material_and_mesh_names() {
    let mut cube = make_cube(1.0);
    cube.name = "Café\tモデル\n\"A\\B\"".into();
    cube.material_names = vec!["émail 🐰".into()];
    let bytes = export_glb_scene(&cube, None, &[]);
    let back = import_glb_scene(&bytes).unwrap().mesh;
    assert_eq!(back.name, cube.name);
    assert_eq!(back.material_names, cube.material_names);

    // Also decode explicit \uXXXX + surrogate pair escapes directly in JSON strings.
    let raw = br#""Caf\u00e9 \ud83d\udc30 \b\f""#;
    let parsed = JsonParser { b: raw, i: 0, depth: 0 }.parse_val().unwrap();
    assert_eq!(parsed.as_str(), Some("Café 🐰 \u{0008}\u{000C}"));
}

#[test]
fn parallel_usda_and_fbx_ascii_export_roundtrip() {
    // 10,242 verts and 20,480 tris (61,440 corner indices) exercises parallel chunks in both USDA and FBX ASCII.
    let mesh = crate::primitives::make_icosphere(1.0, 5);
    let vc = mesh.geom.vertex_count();
    let tc = mesh.geom.tri_count();
    assert!(vc >= 8_192 && tc * 3 >= 16_384);

    let usda = export_usda(&mesh, None);
    let back_usd = import_usda(&usda).unwrap().mesh;
    assert_eq!(back_usd.geom.vertex_count(), vc);
    assert_eq!(back_usd.geom.tri_count(), tc);
    assert_eq!(back_usd.geom.tri_indices, mesh.geom.tri_indices);

    let fbx = export_fbx_ascii(&mesh, None);
    let back_fbx = import_fbx_ascii(&fbx).unwrap().mesh;
    assert_eq!(back_fbx.geom.vertex_count(), vc);
    assert_eq!(back_fbx.geom.tri_count(), tc);
    assert_eq!(back_fbx.geom.tri_indices, mesh.geom.tri_indices);
}
