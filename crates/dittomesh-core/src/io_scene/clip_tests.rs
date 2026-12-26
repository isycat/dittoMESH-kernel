//! Clips as other programs write them, and as they come back from the files written here.

use super::exchange_tests::{glb, rigged_cube};
use super::*;
use crate::rigging::{BoneKeyframe, KeyframeInterp, quat_from_axis_angle};

fn assert_near(found: [f32; 3], wanted: [f32; 3], within: f32, what: &str) {
    assert!(found.iter().zip(wanted).all(|(a, b)| (a - b).abs() < within), "{what}: {found:?} instead of {wanted:?}");
}

/// A mesh of one triangle on two joints with a plain node between them, moved by two animations.
fn animated_glb() -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut add = |values: &[f32], kind: &str, size: usize| {
        views.push(format!(r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#, bin.len(), values.len() * 4));
        accessors.push(format!(r#"{{"bufferView":{},"componentType":5126,"count":{},"type":"{kind}"}}"#, accessors.len(), values.len() / size));
        bin.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    };
    let half = std::f32::consts::FRAC_1_SQRT_2;
    add(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", 3);
    add(&[0.0, 1.0], "SCALAR", 1);
    add(&[0.0, 0.0, half, half, 0.0, 0.0, 1.0, 0.0], "VEC4", 4);
    // Slope before, value and slope after of each key.
    let slow = [[0.0; 3], [100.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [200.0, 0.0, 0.0], [0.0; 3]];
    add(slow.as_flattened(), "VEC3", 3);
    add(&[0.0, 100.0, 0.0, 0.0, 200.0, 0.0], "VEC3", 3);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0,4]}}],"nodes":[
        {{"scale":[0.01,0.01,0.01],"children":[1]}},
        {{"name":"Hip","translation":[0,100,0],"rotation":[0,0,{half},{half}],"children":[2]}},
        {{"translation":[100,0,0],"children":[3]}},
        {{"name":"Knee"}},{{"mesh":0}}],
        "skins":[{{"joints":[1,3]}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
        "animations":[
        {{"name":"Bend","channels":[
            {{"sampler":0,"target":{{"node":1,"path":"rotation"}}}},{{"sampler":1,"target":{{"node":2,"path":"translation"}}}},
            {{"sampler":9,"target":{{"node":1,"path":"scale"}}}},{{"sampler":0,"target":{{"node":4,"path":"rotation"}}}}],
          "samplers":[{{"input":1,"output":2}},{{"input":1,"output":3,"interpolation":"CUBICSPLINE"}}]}},
        {{"channels":[{{"sampler":0,"target":{{"node":1,"path":"translation"}}}}],
          "samplers":[{{"input":1,"output":4,"interpolation":"STEP"}}]}},
        {{"name":"Of the mesh","channels":[{{"sampler":0,"target":{{"node":4,"path":"translation"}}}}],"samplers":[{{"input":1,"output":4}}]}}],
        "bufferViews":[{}],"accessors":[{}]}}"#,
        views.join(","),
        accessors.join(",")
    );
    glb(&json, &bin)
}

#[test]
fn glb_clips_take_the_bones_where_the_nodes_go() {
    let skeleton = import_glb_scene(&animated_glb()).unwrap().skeleton.unwrap();
    let names: Vec<&str> = skeleton.actions.iter().map(|clip| clip.name.as_str()).collect();
    assert_eq!(names, ["Bend", "Animation 2"], "what moves no bone is no clip");
    for time in [0.0f32, 0.25, 0.5, 0.8, 1.0] {
        let pose = skeleton.clip_pose(0, time).unwrap();
        // The hip turns on from a quarter to a half turn, while the node between moves out, slowly at both ends.
        let (sin, cos) = ((1.0 + time) * std::f32::consts::FRAC_PI_2).sin_cos();
        let out = 1.0 + time * time * (3.0 - 2.0 * time);
        assert_near(pose.heads[0], [0.0, 1.0, 0.0], 1e-5, "hip");
        assert_near(pose.heads[1], [out * cos, 1.0 + out * sin, 0.0], 1e-3, "knee");
    }
    assert_eq!(skeleton.actions[1].keyframes[0].interp, KeyframeInterp::Step);
    for (time, height) in [(0.0, 1.0), (0.9, 1.0), (1.0, 2.0), (3.0, 2.0)] {
        assert_near(skeleton.clip_pose(1, time).unwrap().heads[0], [0.0, height, 0.0], 1e-5, "jump");
    }
}

fn key(time: f32, bone_id: u16, location: [f32; 3], rotation: [f32; 4], interp: KeyframeInterp) -> BoneKeyframe {
    BoneKeyframe { time, bone_id, location, rotation, scale: [1.0; 3], interp }
}

/// The rigged cube, posed, with bones that lean and three clips.
fn dancing_cube() -> (Mesh, Skeleton) {
    let (cube, _) = rigged_cube();
    let mut skeleton = Skeleton::new("Rig");
    let hip = skeleton.add_bone("Hip.L", None, [0.0, -1.0, 0.0], [0.3, 0.2, 0.1], 0.4);
    let knee = skeleton.add_bone("Knee", Some(hip), [0.3, 0.2, 0.1], [0.0, 1.0, -0.5], -0.7);
    skeleton.bones[1].pose_location = [0.1, 0.2, 0.0];
    skeleton.bones[1].pose_rotation = quat_from_axis_angle([0.0, 0.6, 0.8], 0.5);
    let turn = |axis: [f32; 3], angle: f32| quat_from_axis_angle(axis, angle);
    let (still, straight, jump) = ([0.0, 0.0, 0.0, 1.0], KeyframeInterp::Linear, KeyframeInterp::Step);
    let wave = vec![
        key(0.0, hip, [0.0; 3], still, straight),
        key(0.5, hip, [0.1, 0.0, 0.3], turn([0.6, 0.0, 0.8], 2.5), KeyframeInterp::SmoothStep),
        key(2.0, hip, [0.0, 0.5, 0.0], turn([0.0, 1.0, 0.0], -1.0), straight),
        key(0.25, knee, [0.0; 3], turn([1.0, 0.0, 0.0], 1.0), jump),
        key(1.0, knee, [0.0, 0.2, 0.0], turn([0.0, 0.0, 1.0], 1.5), straight),
        key(1.5, knee, [0.0, 0.2, 0.0], turn([0.0, 0.0, 1.0], 3.0), straight),
    ];
    let mut grow = key(1.0, hip, [0.0; 3], still, jump);
    grow.scale = [2.0; 3];
    let jumps = vec![key(0.0, hip, [0.0; 3], still, jump), grow];
    let one = vec![key(0.0, knee, [0.0, 1.0, 0.0], still, straight)];
    for (name, keys) in [("Wave", wave), ("Grow \"up\"", jumps), ("Still", one)] {
        skeleton.actions.push(Arc::new(crate::clips::in_order(name.into(), keys)));
    }
    (cube, skeleton)
}

#[test]
fn clips_come_back_from_the_files_written_here() {
    let (cube, skeleton) = dancing_cube();
    let files = [
        ("GLB", import_glb_scene(&export_glb_scene(&cube, Some(&skeleton), &[]))),
        ("FBX text", import_fbx_ascii(&export_fbx_ascii(&cube, Some(&skeleton)))),
        ("FBX binary", import_fbx_binary(&export_fbx_binary(&cube, Some(&skeleton)))),
    ];
    for (file, asset) in files {
        let back = asset.unwrap().skeleton.unwrap();
        assert_eq!(back.actions.len(), 3, "{file}");
        for (clip, own) in skeleton.actions.iter().enumerate() {
            assert_eq!(back.actions[clip].name, own.name, "{file}");
            assert!((back.actions[clip].length() - own.length()).abs() < 1e-5, "{file}");
            for time in [0.0, 0.1, 0.25, 0.4, 0.7, 0.99, 1.0, 1.3, 1.75, 2.0] {
                let (a, b) = (back.clip_pose(clip, time).unwrap(), skeleton.clip_pose(clip, time).unwrap());
                let what = format!("{} in {file} at {time}", own.name);
                assert_near(a.heads[0], b.heads[0], 2e-3, &what);
                // The knee, where a clip doesn't move it, stays as it is posed.
                assert_near(a.heads[1], b.heads[1], 2e-3, &what);
            }
        }
    }
}

/// Two bones in centimeters with Z up, as animation programs write them: the knee has angles of its own beside those that
/// move, and the curves have jumps, straight lines and slopes. The stack starts one second into its curves.
const FBX_CURVES: &str = r#"
GlobalSettings: {
	Properties70: {
		P: "UpAxis", "int", "Integer", "",2
		P: "UnitScaleFactor", "double", "Number", "",1
	}
}
Objects: {
	Geometry: 10, "Geometry::", "Mesh" {
		Vertices: *9 { a: 0,0,0,100,0,0,0,100,0 }
		PolygonVertexIndex: *3 { a: 0,1,-3 }
	}
	Model: 20, "Model::Hip", "LimbNode" {
		Properties70: {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,0,100
		}
	}
	Model: 21, "Model::Knee", "LimbNode" {
		Properties70: {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,0,100
			P: "PreRotation", "Vector3D", "Vector", "",90,0,0
			P: "RotationActive", "bool", "", "",1
		}
	}
	Model: 22, "Model::Foot", "LimbNode" {
		Properties70: {
			P: "Lcl Translation", "Lcl Translation", "", "A",0,100,0
		}
	}
	AnimationStack: 30, "AnimStack::Kick", "" {
		Properties70: {
			P: "LocalStart", "KTime", "Time", "",46186158000
			P: "LocalStop", "KTime", "Time", "",138558474000
		}
	}
	AnimationLayer: 31, "AnimLayer::Base", "" {
	}
	AnimationLayer: 32, "AnimLayer::Over", "" {
	}
	AnimationCurveNode: 40, "AnimCurveNode::R", "" {
	}
	AnimationCurveNode: 41, "AnimCurveNode::T", "" {
	}
	AnimationCurveNode: 42, "AnimCurveNode::T", "" {
	}
	AnimationCurve: 50, "AnimCurve::", "" {
		KeyTime: *2 { a: 46186158000,138558474000 }
		KeyValueFloat: *2 { a: 0,180 }
		KeyAttrFlags: *1 { a: 4 }
		KeyAttrDataFloat: *4 { a: 0,0,0,0 }
		KeyAttrRefCount: *1 { a: 2 }
	}
	AnimationCurve: 51, "AnimCurve::", "" {
		KeyTime: *3 { a: 46186158000,92372316000,138558474000 }
		KeyValueFloat: *3 { a: 0,100,200 }
		KeyAttrFlags: *2 { a: 2,50331656 }
		KeyAttrDataFloat: *8 { a: 0,0,0,0,0,0,327685000,0 }
		KeyAttrRefCount: *2 { a: 1,2 }
	}
	AnimationCurve: 52, "AnimCurve::", "" {
		KeyTime: *1 { a: 0 }
		KeyValueFloat: *1 { a: 7000 }
	}
}
Connections: {
	C: "OO",10,0
	C: "OO",20,0
	C: "OO",21,20
	C: "OO",22,21
	C: "OO",31,30
	C: "OO",32,30
	C: "OO",40,31
	C: "OO",41,31
	C: "OO",42,32
	C: "OP",40,21,"Lcl Rotation"
	C: "OP",41,20,"Lcl Translation"
	C: "OP",42,20,"Lcl Translation"
	C: "OP",50,40,"d|Z"
	C: "OP",51,41,"d|X"
	C: "OP",52,42,"d|X"
}
"#;

#[test]
fn fbx_curves_take_the_bones_where_they_say() {
    let mut binary = FBX_BIN_MAGIC.to_vec();
    binary.extend(7400u32.to_le_bytes());
    fbx_text::read(FBX_CURVES).unwrap().iter().for_each(|node| fbx_write_node(&mut binary, node, true));
    binary.extend([0; 13]);
    for file in [FBX_CURVES.as_bytes(), &binary] {
        let skeleton = import_fbx_auto(file).unwrap().skeleton.unwrap();
        assert_eq!(skeleton.actions.len(), 1);
        assert_eq!((skeleton.actions[0].name.as_str(), skeleton.actions[0].length()), ("Kick", 2.0));
        assert_near(skeleton.bones[2].head, [0.0, 3.0, 0.0], 1e-5, "the foot at rest");
        // Up to one second the hip waits. Then it goes from 1 to 2 with flat ends that are equally far apart.
        for (time, x) in [(0.0f32, 0.0), (0.9, 0.0), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)] {
            let pose = skeleton.clip_pose(0, time).unwrap();
            assert_near(pose.heads[0], [x, 1.0, 0.0], 1e-3, "hip");
            // With its own quarter turn, the knee turns in the plane of X and the height.
            let (sin, cos) = (time * std::f32::consts::FRAC_PI_2).sin_cos();
            assert_near(pose.heads[2], [x - sin, 2.0 + cos, 0.0], 1e-3, "foot");
        }
    }
}

#[test]
fn broken_animations_are_left_out() {
    for (from, to) in [("KeyTime: *2 { a: 46186158000,138558474000 }", "KeyTime: *1 { a: 5 }"), ("0,180 }", "0,nan }"), ("\"d|Z\"", "\"d|Q\"")] {
        assert!(FBX_CURVES.contains(from));
        let asset = import_fbx_ascii(&FBX_CURVES.replace(from, to)).unwrap();
        let pose = asset.skeleton.unwrap().clip_pose(0, 2.0).unwrap();
        assert_near(pose.heads[2], [2.0, 3.0, 0.0], 1e-3, to);
    }
    let whole = animated_glb();
    let length = whole.len();
    for (at, byte) in [(length - 24, 0xff), (length - 100, 0xff), (length - 1, 0x7f)] {
        let mut file = whole.clone();
        file[at..(at + 4).min(length)].fill(byte);
        if let Ok(SceneAsset { skeleton: Some(skeleton), .. }) = import_glb_scene(&file) {
            let numbers = skeleton.actions.iter().flat_map(|clip| &clip.keyframes).flat_map(|key| [key.time, key.location[0], key.rotation[3], key.scale[0]]);
            assert!(numbers.into_iter().all(f32::is_finite), "at {at}");
        }
    }
}
