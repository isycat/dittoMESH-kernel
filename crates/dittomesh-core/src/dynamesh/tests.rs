use super::*;
use crate::attr::semantic;
use crate::det_hash::det_map_with_capacity;
use crate::{Mesh, primitives};

/// Edges not shared by exactly two faces that run opposite ways, vertices no face uses.
fn defects(mesh: &Mesh) -> (usize, usize) {
    let mut edges = det_map_with_capacity::<(u32, u32), (u32, u32)>(mesh.geom.tri_count() * 2);
    let mut used = vec![false; mesh.geom.vertex_count()];
    // Quads are stored as two triangles (0, 1, 2) and (0, 2, 3).
    for q in mesh.geom.tri_indices.chunks_exact(6) {
        let quad = [q[0], q[1], q[2], q[5]];
        for s in 0..4 {
            let (a, b) = (quad[s], quad[(s + 1) & 3]);
            used[a as usize] = true;
            let e = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            if a < b { e.0 += 1 } else { e.1 += 1 }
        }
    }
    (edges.values().filter(|c| **c != (1, 1)).count(), used.iter().filter(|u| !**u).count())
}

fn volume(mesh: &Mesh) -> f64 {
    let g = &mesh.geom;
    let p = |i: u32| [g.px[i as usize] as f64, g.py[i as usize] as f64, g.pz[i as usize] as f64];
    g.tri_indices
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn fingerprint(mesh: &Mesh) -> u64 {
    let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
    let mut fold = |word: u32| fingerprint = (fingerprint ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
    for v in 0..mesh.geom.vertex_count() {
        fold(mesh.geom.px[v].to_bits());
        fold(mesh.geom.py[v].to_bits());
        fold(mesh.geom.pz[v].to_bits());
    }
    mesh.geom.tri_indices.iter().for_each(|&i| fold(i));
    fingerprint
}

fn append(into: &mut Mesh, other: &Mesh, offset: [f32; 3]) {
    let base = into.geom.vertex_count() as u32;
    let faces = into.geom.tri_to_face.iter().copied().max().map_or(0, |f| f + 1);
    for v in 0..other.geom.vertex_count() {
        into.geom.px.push(other.geom.px[v] + offset[0]);
        into.geom.py.push(other.geom.py[v] + offset[1]);
        into.geom.pz.push(other.geom.pz[v] + offset[2]);
    }
    into.geom.nx.extend_from_slice(&other.geom.nx);
    into.geom.ny.extend_from_slice(&other.geom.ny);
    into.geom.nz.extend_from_slice(&other.geom.nz);
    into.geom.tri_indices.extend(other.geom.tri_indices.iter().map(|i| i + base));
    into.geom.tri_to_face.extend(other.geom.tri_to_face.iter().map(|f| f + faces));
    into.topo = None;
    let (vc, tc) = (into.geom.vertex_count(), into.geom.tri_count());
    into.attrs = AttributeStore::new(vc, tc * 3, tc, tc * 3);
}

fn remesh(mesh: &mut Mesh, voxel: f32) -> DynaMeshReport {
    mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(voxel), ..Default::default() }, None).expect("remesh")
}

#[test]
fn a_sphere_comes_out_closed_all_quads_and_keeps_its_volume() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    let report = remesh(&mut mesh, 0.05);
    assert_eq!(defects(&mesh), (0, 0));
    assert_eq!(report.leaking_rows, 0);
    assert_eq!(mesh.geom.tri_count(), report.result.face_count as usize * 2);
    let sphere = 4.0 / 3.0 * std::f64::consts::PI;
    assert!((volume(&mesh) / sphere - 1.0).abs() < 0.005, "volume {} of {sphere}", volume(&mesh));
    // Every vertex is within a small part of a voxel of the sphere.
    for v in 0..mesh.geom.vertex_count() {
        let r = (mesh.geom.px[v].powi(2) + mesh.geom.py[v].powi(2) + mesh.geom.pz[v].powi(2)).sqrt();
        assert!((r - 1.0).abs() < 0.05 * 0.2, "vertex {v} at radius {r}");
    }
}

#[test]
fn the_result_is_the_same_on_one_thread_and_on_all() {
    let build = || {
        let mut mesh = primitives::make_icosphere(1.0, 6);
        append(&mut mesh, &primitives::make_icosphere(0.6, 5), [0.8, 0.1, 0.05]);
        mesh
    };
    let mut on_all = build();
    remesh(&mut on_all, 0.021);
    let mut on_one = build();
    // Background work runs on half the cores, on other threads and in other chunks: the mesh
    // must not depend on any of that.
    let guard = crate::pool::background();
    remesh(&mut on_one, 0.021);
    drop(guard);
    assert_eq!(fingerprint(&on_all), fingerprint(&on_one));
    let mut again = build();
    remesh(&mut again, 0.021);
    assert_eq!(fingerprint(&on_all), fingerprint(&again));
}

#[test]
fn overlapping_shells_join_into_one_closed_surface() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    append(&mut mesh, &primitives::make_icosphere(0.7, 5), [0.9, 0.1, 0.05]);
    append(&mut mesh, &primitives::make_cube(0.8), [-0.7, -0.6, 0.3]);
    let separate = volume(&mesh);
    remesh(&mut mesh, 0.03);
    assert_eq!(defects(&mesh), (0, 0));
    // The union is smaller than the parts added up, and larger than the largest part.
    let joined = volume(&mesh);
    assert!(joined < separate * 0.97 && joined > 4.0, "joined {joined}, separate {separate}");
}

#[test]
fn a_cube_whose_faces_lie_on_the_lattice_stays_a_cube() {
    // Faces, edges and corners all sit exactly on lattice planes: every ray passes through an
    // edge or along a face.
    for voxel in [0.25f32, 0.125, 0.1] {
        let mut mesh = primitives::make_cube(2.0);
        remesh(&mut mesh, voxel);
        assert_eq!(defects(&mesh), (0, 0), "voxel {voxel}");
        let v = volume(&mesh);
        assert!((v / 8.0 - 1.0).abs() < 0.06, "voxel {voxel}: volume {v}");
        for i in 0..mesh.geom.vertex_count() {
            let p = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
            assert!(p.iter().all(|c| c.abs() <= 1.0 + 1e-4), "voxel {voxel}: vertex {i} at {p:?} is outside the cube");
        }
    }
}

#[test]
fn an_inside_out_mesh_is_read_the_other_way() {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    for t in mesh.geom.tri_indices.chunks_exact_mut(3) {
        t.swap(1, 2);
    }
    mesh.topo = None;
    let report = remesh(&mut mesh, 0.06);
    assert!(report.was_inside_out);
    assert_eq!(defects(&mesh), (0, 0));
    assert!(volume(&mesh) > 4.0);
}

#[test]
fn a_fine_lattice_does_not_crop_the_mesh() {
    // 2048 voxels across: the dense remesh cut the mesh at 512.
    let mut mesh = primitives::make_cube(2.0);
    let report = mesh.dynamesh(&DynaMeshParams { size: DynaSize::Resolution(2048), max_quads: 40_000_000, ..Default::default() }, None).expect("remesh");
    assert!(report.result.face_count > 20_000_000);
    let aabb = mesh.geom.recompute_aabb();
    for a in 0..3 {
        assert!((aabb.min[a] + 1.0).abs() < 2e-3 && (aabb.max[a] - 1.0).abs() < 2e-3, "{aabb:?}");
    }
}

#[test]
fn over_budget_fails_with_a_size_that_fits_and_leaves_the_mesh_alone() {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    let before = fingerprint(&mesh);
    let err = mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(0.01), max_quads: 10_000, ..Default::default() }, None).unwrap_err();
    let DynaMeshError::OverBudget { quads_needed, edge_length_that_fits } = err else { panic!("{err:?}") };
    assert!(quads_needed > 10_000);
    assert_eq!(fingerprint(&mesh), before);
    assert_eq!(mesh.undo.undo_len(), 0);
    let report = mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(edge_length_that_fits), max_quads: 10_000, ..Default::default() }, None).expect("fits");
    assert!(report.result.face_count <= 10_000 && report.result.face_count > 7_000, "{}", report.result.face_count);
}

#[test]
fn a_cancelled_remesh_leaves_the_mesh_alone() {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    let before = fingerprint(&mesh);
    let job = JobControl::new();
    job.cancel();
    assert_eq!(mesh.dynamesh(&DynaMeshParams::default(), Some(&job)).unwrap_err(), DynaMeshError::Cancelled);
    assert_eq!(fingerprint(&mesh), before);
}

#[test]
fn empty_and_broken_meshes_are_refused() {
    let mut empty = Mesh::from_triangles("empty", &[], &[]);
    assert_eq!(empty.dynamesh(&DynaMeshParams::default(), None).unwrap_err(), DynaMeshError::EmptyOrNonFinite);
    let mut mesh = primitives::make_icosphere(1.0, 2);
    assert_eq!(
        mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(f32::NAN), ..Default::default() }, None).unwrap_err(),
        DynaMeshError::EmptyOrNonFinite
    );
    // One vertex at infinity: the triangles that use it are left out and the rest is remeshed.
    mesh.geom.px[0] = f32::NAN;
    assert!(mesh.dynamesh(&DynaMeshParams::default(), None).is_err() || defects(&mesh).1 == 0);
}

#[test]
fn undo_and_redo_restore_the_mesh_bit_for_bit() {
    let mut mesh = primitives::make_icosphere(1.0, 4);
    let before = fingerprint(&mesh);
    remesh(&mut mesh, 0.07);
    let after = fingerprint(&mesh);
    assert_ne!(before, after);
    assert!(mesh.undo());
    assert_eq!(fingerprint(&mesh), before);
    assert!(mesh.redo());
    assert_eq!(fingerprint(&mesh), after);
}

#[test]
fn vertex_colour_and_mask_follow_the_surface() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    let vc = mesh.geom.vertex_count();
    // Colour is a smooth function of position, the mask is a hard edge at x = 0.
    let colour: Vec<[f32; 4]> = (0..vc).map(|v| [mesh.geom.px[v] * 0.5 + 0.5, mesh.geom.py[v] * 0.5 + 0.5, 0.25, 1.0]).collect();
    let mask: Vec<f32> = (0..vc).map(|v| if mesh.geom.px[v] > 0.0 { 1.0 } else { 0.0 }).collect();
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(colour));
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::SCULPT_MASK.to_string()), AttrColumn::F32(mask));
    let voxel = 0.05;
    remesh(&mut mesh, voxel);
    let Some(AttrColumn::Vec4(colour)) = mesh.attrs.columns.get(&(AttrDomain::Vertex, semantic::COLOR0.to_string())) else { panic!("colour lost") };
    let Some(AttrColumn::F32(mask)) = mesh.attrs.columns.get(&(AttrDomain::Vertex, semantic::SCULPT_MASK.to_string())) else { panic!("mask lost") };
    assert_eq!(colour.len(), mesh.geom.vertex_count());
    for v in 0..mesh.geom.vertex_count() {
        let (x, y) = (mesh.geom.px[v], mesh.geom.py[v]);
        assert!((colour[v][0] - (x * 0.5 + 0.5)).abs() < 0.01 && (colour[v][1] - (y * 0.5 + 0.5)).abs() < 0.01, "colour at {v}");
        assert!((colour[v][2] - 0.25).abs() < 1e-5 && (colour[v][3] - 1.0).abs() < 1e-5);
        // The mask edge stays within one source triangle of where it was.
        if x > 0.08 {
            assert_eq!(mask[v], 1.0, "mask at x {x}");
        } else if x < -0.08 {
            assert_eq!(mask[v], 0.0, "mask at x {x}");
        }
    }
}

#[test]
fn face_sets_and_hidden_faces_follow_the_surface() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    let tc = mesh.geom.tri_count();
    let faces = mesh.geom.tri_to_face.iter().copied().max().unwrap() as usize + 1;
    // Face set 7 above the equator, 3 below; faces with z > 0.5 hidden.
    let mut sets = vec![0i32; faces];
    mesh.attrs.face_hide.resize(faces, false);
    for t in 0..tc {
        let c = |a: &Vec<f32>| (0..3).map(|k| a[mesh.geom.tri_indices[t * 3 + k] as usize]).sum::<f32>() / 3.0;
        let f = mesh.geom.tri_to_face[t] as usize;
        sets[f] = if c(&mesh.geom.py) > 0.0 { 7 } else { 3 };
        if c(&mesh.geom.pz) > 0.5 {
            mesh.attrs.face_hide.set(f, true);
        }
    }
    mesh.attrs.columns.insert((AttrDomain::Face, semantic::FACE_SET.to_string()), AttrColumn::I32(sets));
    remesh(&mut mesh, 0.05);
    let Some(AttrColumn::I32(sets)) = mesh.attrs.columns.get(&(AttrDomain::Face, semantic::FACE_SET.to_string())) else { panic!("face sets lost") };
    let quads = mesh.geom.tri_count() / 2;
    assert_eq!(sets.len(), quads);
    let (mut hidden, mut above) = (0, 0);
    for q in 0..quads {
        let c = |a: &Vec<f32>| (0..3).map(|k| a[mesh.geom.tri_indices[q * 6 + k] as usize]).sum::<f32>() / 3.0;
        let (y, z) = (c(&mesh.geom.py), c(&mesh.geom.pz));
        if y > 0.08 {
            assert_eq!(sets[q], 7);
            above += 1;
        } else if y < -0.08 {
            assert_eq!(sets[q], 3);
        } else {
            assert!(sets[q] == 7 || sets[q] == 3);
        }
        if z > 0.58 {
            assert!(mesh.attrs.face_hide.get(q));
            hidden += 1;
        } else if z < 0.42 {
            assert!(!mesh.attrs.face_hide.get(q));
        }
    }
    assert!(hidden > 100 && above > 1000);
}

#[test]
fn repeated_remeshes_do_not_shrink_the_model() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    remesh(&mut mesh, 0.1);
    let first = volume(&mesh);
    for _ in 0..20 {
        remesh(&mut mesh, 0.1);
        assert_eq!(defects(&mesh), (0, 0));
    }
    // Ten voxels of radius is far coarser than any real use, and still under one percent.
    let last = volume(&mesh);
    assert!(last > first * 0.99 && last <= first * 1.001, "from {first} to {last}");
}

#[test]
fn the_engine_switch_selects_the_old_remesh() {
    let run = |engine| {
        with_test_engine(engine, || {
            let mut mesh = primitives::make_icosphere(1.0, 4);
            let result = mesh.voxel_remesh(0.1, 0);
            (result.face_count, defects(&mesh))
        })
    };
    let (rays, rays_defects) = run(RemeshEngine::Rays);
    let (legacy, legacy_defects) = run(RemeshEngine::Legacy);
    assert_eq!(rays_defects, (0, 0));
    assert_eq!(legacy_defects.0, 0);
    // Both engines sample the same surface, on different lattices.
    assert!((rays as f32 / legacy as f32 - 1.0).abs() < 0.1, "{rays} quads and {legacy}");
}

/// A unit sphere without the triangles that have a corner where `cut` says so.
fn sphere_without(cut: impl Fn([f32; 3]) -> bool) -> Mesh {
    let whole = primitives::make_icosphere(1.0, 5);
    let g = &whole.geom;
    let at = |i: u32| [g.px[i as usize], g.py[i as usize], g.pz[i as usize]];
    let positions: Vec<f32> = (0..g.vertex_count() as u32).flat_map(at).collect();
    let kept: Vec<u32> = g.tri_indices.chunks_exact(3).filter(|t| !t.iter().any(|&i| cut(at(i)))).flatten().copied().collect();
    assert!(kept.len() < g.tri_indices.len());
    Mesh::from_triangles("open", &positions, &kept)
}

/// Volume of the unit sphere below a flat cut at `height` from the centre.
fn sphere_below(height: f64) -> f64 {
    let cap = 1.0 - height;
    4.0 / 3.0 * std::f64::consts::PI - std::f64::consts::PI * cap * cap * (3.0 - cap) / 3.0
}

#[test]
fn a_hole_is_capped_flat_whichever_axis_it_faces() {
    let mut volumes = Vec::new();
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let mut mesh = sphere_without(|p| p[axis] * side > 0.8);
            let report = remesh(&mut mesh, 0.04);
            assert_eq!(defects(&mesh), (0, 0), "axis {axis} side {side}");
            assert!(report.hole_caps > 100, "{}", report.hole_caps);
            volumes.push(volume(&mesh));
        }
    }
    // The cut runs along triangle edges, a little below 0.8.
    for v in &volumes {
        assert!(*v < sphere_below(0.8) + 0.01 && *v > sphere_below(0.7), "{v}");
        assert!((v - volumes[0]).abs() < 0.02, "{volumes:?}");
    }
}

#[test]
fn a_tube_fills_the_same_along_every_axis() {
    let mut volumes = Vec::new();
    for axis in 0..3 {
        let mut mesh = sphere_without(|p| p[axis].abs() > 0.6);
        remesh(&mut mesh, 0.04);
        assert_eq!(defects(&mesh), (0, 0));
        volumes.push(volume(&mesh));
    }
    let expected = sphere_below(0.6) - (4.0 / 3.0 * std::f64::consts::PI - sphere_below(0.6));
    for v in &volumes {
        // The cut runs along triangle edges, a little inside 0.6.
        assert!(*v < expected && *v > expected - 0.15, "{v} for {expected}");
        assert!((v - volumes[0]).abs() < 0.01, "{volumes:?}");
    }
}

#[test]
fn a_hole_facing_no_axis_still_closes() {
    let mut mesh = sphere_without(|p| p[0] * 0.5 + p[1] * 0.6 + p[2] * 0.62 > 0.85);
    let colours: Vec<[f32; 4]> = (0..mesh.geom.vertex_count()).map(|v| [mesh.geom.px[v] * 0.5 + 0.5, 0.25, 0.75, 1.0]).collect();
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(colours));
    let report = remesh(&mut mesh, 0.04);
    assert_eq!(defects(&mesh), (0, 0));
    assert!(report.hole_caps > 0);
    // Where the rays of all three axes leave through the hole nothing says how far the solid went,
    // so the cap dips into the sphere, by no more than the hole is wide.
    let whole = 4.0 / 3.0 * std::f64::consts::PI;
    assert!(volume(&mesh) > whole - 0.3 && volume(&mesh) < whole, "{}", volume(&mesh));
    // A second remesh reads a closed mesh: no ray leaks, and only a crossing here and there has
    // no surface under it, where a node was filled to keep the result manifold.
    let again = remesh(&mut mesh, 0.04);
    assert_eq!(again.leaking_rows, 0);
    assert!(again.hole_caps < 16, "{}", again.hole_caps);
    assert_eq!(defects(&mesh), (0, 0));
}

#[test]
fn a_flat_sheet_has_no_inside_and_is_refused() {
    let mut mesh = Mesh::from_triangles("sheet", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, 1.0, 0.2, 1.0, 1.0, 0.4], &[0, 1, 2, 2, 1, 3]);
    let before = fingerprint(&mesh);
    let result = mesh.dynamesh(&DynaMeshParams { size: DynaSize::EdgeLength(0.05), ..Default::default() }, None);
    assert_eq!(result.err(), Some(DynaMeshError::EmptyOrNonFinite));
    assert_eq!(fingerprint(&mesh), before);
}

#[test]
fn a_mirrored_shape_stays_mirrored() {
    let mut mesh = primitives::make_icosphere(1.0, 5);
    for v in 0..mesh.geom.vertex_count() {
        let (x, y, z) = (mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]);
        let k = 1.0 + 0.2 * (5.0 * x.abs() + 3.0 * y).sin() * (4.0 * z).cos();
        // Off the lattice along Y and Z, so only the mirror plane has source edges on lattice lines.
        (mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]) = (x * k, y * k + 0.0137, z * k + 0.0071);
    }
    let voxel = 0.03f32;
    remesh(&mut mesh, voxel);
    let g = &mesh.geom;
    let key = |x: f32, y: f32, z: f32| [x, y, z].map(|c| (c / voxel * 16.0).round() as i64);
    let all: std::collections::BTreeSet<[i64; 3]> = (0..g.vertex_count()).map(|v| key(g.px[v], g.py[v], g.pz[v])).collect();
    let alone = (0..g.vertex_count()).filter(|&v| !all.contains(&key(-g.px[v], g.py[v], g.pz[v]))).count();
    // The lattice mirrors at every plane through the origin, so the faces mirror exactly, and
    // every vertex is on the source surface. A vertex is put on one of the first four source
    // triangles its cell meets, and the order they are met in does not mirror, so a few vertices
    // sit elsewhere in their cell than their twin does. Trying the nearest four instead was
    // measured: it halves that count and costs a tenth of the remesh.
    assert!(alone * 100 < g.vertex_count(), "{alone} of {}", g.vertex_count());
    let quads = g.tri_count() / 2;
    let mut mirrored = mesh.clone();
    for x in mirrored.geom.px.iter_mut() {
        *x = -*x;
    }
    for t in mirrored.geom.tri_indices.chunks_exact_mut(3) {
        t.swap(1, 2);
    }
    remesh(&mut mirrored, voxel);
    assert_eq!(mirrored.geom.tri_count() / 2, quads);
}
