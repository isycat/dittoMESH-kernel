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
        with_test_incremental(false, || remesh(&mut mesh, 0.1));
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
    let again = with_test_incremental(false, || remesh(&mut mesh, 0.04));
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

/// Colours that tell places apart, for the attribute checks of incremental remeshes.
fn paint_by_place(mesh: &mut Mesh) {
    let sets: Vec<i32> = (0..mesh.geom.tri_to_face.iter().max().map_or(0, |f| f + 1) as i32).map(|f| f % 977).collect();
    mesh.attrs.columns.insert((AttrDomain::Face, semantic::FACE_SET.to_string()), AttrColumn::I32(sets));
    let g = &mesh.geom;
    let colours: Vec<[f32; 4]> = (0..g.vertex_count()).map(|v| [g.px[v] * 0.5 + 0.5, (g.py[v] * 9.0).sin() * 0.5 + 0.5, g.pz[v] * 0.5 + 0.5, 1.0]).collect();
    mesh.attrs.columns.insert((AttrDomain::Vertex, semantic::COLOR0.to_string()), AttrColumn::Vec4(colours));
}

/// A repeatable source of numbers from 0 to 1.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// Moves the vertices within `radius` of `at` by `by`, less towards the rim.
fn push(mesh: &mut Mesh, at: [f32; 3], radius: f32, by: [f32; 3]) {
    for v in 0..mesh.geom.vertex_count() {
        let p = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        let d = ((p[0] - at[0]).powi(2) + (p[1] - at[1]).powi(2) + (p[2] - at[2]).powi(2)).sqrt() / radius;
        if d < 1.0 {
            let k = (1.0 - d * d).powi(2);
            mesh.geom.px[v] += by[0] * k;
            mesh.geom.py[v] += by[1] * k;
            mesh.geom.pz[v] += by[2] * k;
        }
    }
    mesh.pbvh.invalidate();
    mesh.geom.recompute_normals_full();
}

/// Remeshes `mesh` twice, in full on a copy and as it comes, and holds the second against the
/// first: the same solid and the same quads everywhere, the same vertices bit for bit in every
/// redone cell, and nothing changed at all in the others. Up to `flicker` in a thousand cells may
/// be read another way by the full remesh. Says whether it was incremental.
fn remesh_against_full(mesh: &mut Mesh, voxel: f32, flicker: usize, what: &str) -> bool {
    with_test_incremental(true, || {
        let mut full = mesh.clone();
        assert!(!remesh(&mut full, voxel).incremental);
        let before = (mesh.geom.clone(), mesh.attrs.clone());
        let had = mesh.dyna_state.clone();
        let report = remesh(mesh, voxel);
        assert_eq!(defects(mesh), (0, 0), "{what}");
        if !report.incremental {
            assert_eq!(fingerprint(mesh), fingerprint(&full), "{what}: a remesh in full");
            return false;
        }
        assert_eq!(report.result.vert_count as usize, mesh.geom.vertex_count());
        let (edges, cells) = mesh.dyna_state.as_ref().unwrap().layout(&mesh.geom);
        let (full_edges, full_cells) = full.dyna_state.as_ref().unwrap().layout(&full.geom);
        assert_eq!(cells.len(), mesh.geom.vertex_count(), "{what}");
        // Where a vertex was pressed against the side of its cell the surface can run exactly through
        // a lattice node, and a remesh in full may then read that node the other way, edit or none.
        // The kept solid does not flicker like that. So the two may differ in a few places, and there
        // the vertices around them cannot be compared.
        let (ours, theirs): (std::collections::BTreeSet<u64>, std::collections::BTreeSet<u64>) = (edges.iter().copied().collect(), full_edges.iter().copied().collect());
        let mut unlike = std::collections::BTreeSet::new();
        for &e in ours.symmetric_difference(&theirs) {
            unlike.extend(incremental::cells_of_edge(e));
        }
        let inside = unlike.iter().filter(|c| report.redone_cells.binary_search_by(|r| [r[2], r[1], r[0]].cmp(&[c[2], c[1], c[0]])).is_ok()).count();
        println!("{what}: {} of {} cells differ, {inside} of them among the {} redone", unlike.len(), cells.len(), report.redone[1]);
        assert!(unlike.len() * 1000 <= cells.len() * flicker, "{what}: {} of {} cells differ from a full remesh", unlike.len(), cells.len());
        // What was there before, by place.
        let mut old_at = det_map_with_capacity::<[u32; 3], u32>(before.0.vertex_count());
        for v in 0..before.0.vertex_count() {
            old_at.insert([before.0.px[v], before.0.py[v], before.0.pz[v]].map(f32::to_bits), v as u32);
        }
        let colours = |a: &AttributeStore| match a.columns.get(&(AttrDomain::Vertex, semantic::COLOR0.to_string())) {
            Some(AttrColumn::Vec4(c)) => c.clone(),
            _ => Vec::new(),
        };
        let (now, then, whole) = (colours(&mesh.attrs), colours(&before.1), colours(&full.attrs));
        let redone: std::collections::BTreeSet<[i32; 3]> = report.redone_cells.iter().copied().collect();
        let at = |g: &GeometryStore, v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]].map(f32::to_bits);
        for (cell, &v) in &cells {
            let p = at(&mesh.geom, v);
            if unlike.contains(cell) {
                continue;
            }
            if redone.contains(cell) {
                let f = full_cells[cell];
                assert_eq!(p, at(&full.geom, f), "{what}: cell {cell:?} is rebuilt as a full remesh builds it");
                if !now.is_empty() {
                    assert_eq!(now[v as usize], whole[f as usize], "{what}: colour in cell {cell:?}");
                }
            } else {
                let o = *old_at.get(&p).unwrap_or_else(|| panic!("{what}: cell {cell:?} was to stay"));
                if !now.is_empty() {
                    assert_eq!(now[v as usize], then[o as usize], "{what}: colour in cell {cell:?} was to stay");
                }
            }
            let n = [mesh.geom.nx[v as usize], mesh.geom.ny[v as usize], mesh.geom.nz[v as usize]];
            assert!((n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-3, "{what}: normal");
        }
        // Face sets: a new quad has that of the full remesh, a kept one its own.
        let sets = |m: &AttributeStore| match m.columns.get(&(AttrDomain::Face, semantic::FACE_SET.to_string())) {
            Some(AttrColumn::I32(c)) => c.clone(),
            _ => Vec::new(),
        };
        let (now, whole) = (sets(&mesh.attrs), sets(&full.attrs));
        let by_edge: std::collections::BTreeMap<u64, i32> = full.dyna_state.as_ref().unwrap().edges().iter().copied().zip(whole).collect();
        for (q, e) in mesh.dyna_state.as_ref().unwrap().edges().iter().enumerate() {
            if incremental::cells_of_edge(*e).iter().all(|c| redone.contains(c) && !unlike.contains(c)) {
                assert_eq!(now[q], by_edge[e], "{what}: face set of quad {q}");
            }
        }
        // Normals follow the new surface.
        let mut again = mesh.geom.clone();
        again.invalidate_adjacency();
        again.recompute_normals_full();
        for v in 0..again.vertex_count() {
            let d = (again.nx[v] - mesh.geom.nx[v]).abs() + (again.ny[v] - mesh.geom.ny[v]).abs() + (again.nz[v] - mesh.geom.nz[v]).abs();
            assert!(d < 1e-3, "{what}: normal of vertex {v} is off by {d}");
        }
        // One step of the history, both ways, bit for bit.
        let after = (mesh.geom.clone(), mesh.attrs.clone());
        use crate::mesh_delta::same_mesh_state;
        assert!(mesh.undo());
        assert!(same_mesh_state(&mesh.geom, &mesh.attrs, &before.0, &before.1), "{what}: undo");
        assert!(mesh.redo());
        assert!(same_mesh_state(&mesh.geom, &mesh.attrs, &after.0, &after.1), "{what}: redo");
        drop(had);
        true
    })
}

/// A mesh that was just remeshed with a state for the next remesh.
fn remeshed(mut mesh: Mesh, voxel: f32) -> Mesh {
    paint_by_place(&mut mesh);
    with_test_incremental(true, || remesh(&mut mesh, voxel));
    assert!(mesh.dyna_state.is_some());
    mesh
}

#[test]
fn an_incremental_remesh_equals_a_full_one_where_the_edit_was() {
    let voxel = 0.03;
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), voxel);
    let mut dice = Dice(5);
    let mut incremental = 0;
    for round in 0..40 {
        let v = (dice.next() * mesh.geom.vertex_count() as f32) as usize;
        let at = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        let n = [mesh.geom.nx[v], mesh.geom.ny[v], mesh.geom.nz[v]];
        // From under a voxel to many voxels, in and out.
        let (radius, by) = (dice.between(0.1, 0.4), dice.between(-0.2, 0.25));
        push(&mut mesh, at, radius, n.map(|x| x * by));
        incremental += usize::from(remesh_against_full(&mut mesh, voxel, 0, &format!("round {round}")));
    }
    println!("{incremental} of 40 incremental");
    assert!(incremental >= 38, "{incremental} of 40");
}

#[test]
fn noise_under_the_brush_and_renumbered_vertices_do_not_matter() {
    let voxel = 0.03;
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), voxel);
    let mut dice = Dice(11);
    let mut incremental = 0;
    for round in 0..25 {
        let v = (dice.next() * mesh.geom.vertex_count() as f32) as usize;
        let at = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        for v in 0..mesh.geom.vertex_count() {
            let p = [mesh.geom.px[v] - at[0], mesh.geom.py[v] - at[1], mesh.geom.pz[v] - at[2]];
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] < 0.04 {
                mesh.geom.px[v] += dice.between(-0.03, 0.03);
                mesh.geom.py[v] += dice.between(-0.03, 0.03);
                mesh.geom.pz[v] += dice.between(-0.03, 0.03);
            }
        }
        mesh.pbvh.invalidate();
        if round % 2 == 0 {
            mesh.ensure_pbvh(true);
        }
        incremental += usize::from(remesh_against_full(&mut mesh, voxel, 5, &format!("round {round}")));
    }
    println!("{incremental} of 25 incremental");
    assert!(incremental >= 20, "{incremental} of 25");
}

#[test]
fn a_remesh_with_no_edit_changes_nothing() {
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), 0.04);
    let before = fingerprint(&mesh);
    let steps = mesh.undo.undo_len();
    let report = with_test_incremental(true, || remesh(&mut mesh, 0.04));
    assert!(report.incremental && report.redone == [0; 3]);
    assert_eq!(fingerprint(&mesh), before);
    assert_eq!(mesh.undo.undo_len(), steps + 1);
    assert!(mesh.undo() && fingerprint(&mesh) == before);
}

#[test]
fn a_cube_on_the_lattice_remeshes_in_part() {
    for voxel in [0.125f32, 0.1, 0.07] {
        let mut mesh = remeshed(primitives::make_cube(2.0), voxel);
        for (n, at) in [[1.0f32, 0.1, 0.2], [0.3, 1.0, 1.0], [-1.0, -1.0, -1.0]].into_iter().enumerate() {
            push(&mut mesh, at, 0.4, [0.13, 0.21, -0.11]);
            with_test_incremental(true, || remesh(&mut mesh, voxel));
            assert_eq!(defects(&mesh), (0, 0), "voxel {voxel} push {n}");
            mesh.dyna_state.as_ref().unwrap().layout(&mesh.geom);
        }
    }
}

/// Every leaf of the spatial index lists the triangles that have a vertex in it, and its box holds them.
fn index_is_exact(mesh: &Mesh, what: &str) {
    let (g, pbvh) = (&mesh.geom, &mesh.pbvh);
    assert!(pbvh.is_consistent_with(g), "{what}");
    let size = pbvh.leaf_size.max(64) as usize;
    let mut lists = vec![Vec::new(); g.vertex_count().div_ceil(size)];
    for (t, tri) in g.tri_indices.chunks_exact(3).enumerate() {
        let mut leaves: Vec<usize> = tri.iter().map(|&v| v as usize / size).collect();
        leaves.sort_unstable();
        leaves.dedup();
        leaves.into_iter().for_each(|l| lists[l].push(t as u32));
    }
    assert_eq!(lists.len(), pbvh.leaf_count(), "{what}");
    for (l, list) in lists.iter().enumerate() {
        let mut listed = pbvh.leaf_tris_slice(l).to_vec();
        listed.sort_unstable();
        assert!(listed == *list, "{what}: leaf {l} lists other triangles");
        let b = pbvh.leaf_aabb(l);
        for &v in list.iter().flat_map(|&t| &g.tri_indices[t as usize * 3..t as usize * 3 + 3]) {
            let p = [g.px[v as usize], g.py[v as usize], g.pz[v as usize]];
            assert!((0..3).all(|a| b.min[a] <= p[a] && p[a] <= b.max[a]), "{what}: vertex {v} lies outside the box of leaf {l}");
        }
    }
}

#[test]
fn brush_strokes_and_the_spatial_index_go_with_incremental_remeshes() {
    use crate::{BrushKind, BrushParams, MeshMode};
    let voxel = 0.025;
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), voxel);
    mesh.set_mode(MeshMode::Sculpt);
    let mut dice = Dice(3);
    let mut incremental = 0;
    // What the app draws from. It takes only the vertices marked as changed.
    let mut drawn = crate::viewport::SurfaceRenderCache::default();
    let mut draw = |mesh: &mut Mesh, what: &str| {
        let marked: u32 = mesh.sync_moonshine_render_buffer().iter().map(|r| r.count).sum();
        let mut whole = mesh.clone();
        whole.geom.moonshine_vertices.clear();
        whole.sync_moonshine_render_buffer();
        assert!(mesh.geom.moonshine_vertices == whole.geom.moonshine_vertices, "{what}: every changed vertex is marked");
        drawn.sync(mesh);
        mesh.clear_gpu_dirty_ranges();
        assert!(drawn.vertices == whole.geom.moonshine_vertices, "{what}: the drawn vertices are those of the mesh");
        assert!(drawn.tri_indices == mesh.geom.tri_indices, "{what}: and so are the triangles");
        marked as usize
    };
    draw(&mut mesh, "before");
    let (mut sent_little, mut patched) = (0, 0);
    for round in 0..200 {
        let v = (dice.next() * mesh.geom.vertex_count() as f32) as usize;
        let at = [mesh.geom.px[v], mesh.geom.py[v], mesh.geom.pz[v]];
        let n = [mesh.geom.nx[v], mesh.geom.ny[v], mesh.geom.nz[v]];
        mesh.ensure_pbvh(true);
        mesh.begin_sculpt_stroke(BrushKind::Draw, at);
        for d in 0..3 {
            let to = [at[0] + d as f32 * 0.03, at[1], at[2]];
            mesh.sculpt_dab(to, n, BrushParams { kind: BrushKind::Draw, radius: 0.2, strength: dice.between(-1.0, 1.0), ..Default::default() });
        }
        mesh.end_sculpt_stroke();
        let report = with_test_incremental(true, || remesh(&mut mesh, voxel));
        incremental += usize::from(report.incremental);
        sent_little += usize::from(draw(&mut mesh, &format!("round {round}")) * 3 < mesh.geom.vertex_count());
        if round % 5 == 0 {
            assert_eq!(defects(&mesh), (0, 0), "round {round}");
            if mesh.pbvh.valid {
                index_is_exact(&mesh, &format!("round {round}"));
                patched += 1;
            }
        }
    }
    assert!(patched >= 25, "the index is patched and not built again: {patched} of 40");
    assert!(sent_little >= 120, "most remeshes send a small part of the mesh: {sent_little} of 200");
    assert!(incremental >= 195, "{incremental} of 200");
    assert_eq!(defects(&mesh), (0, 0));
}

#[test]
fn an_edit_that_changes_the_topology_is_found_too() {
    use crate::MeshMode;
    let voxel = 0.04;
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), voxel);
    mesh.set_mode(MeshMode::Sculpt);
    for round in 0..6 {
        let a = round as f32;
        let at = [a.cos(), a.sin(), 0.0];
        assert!(mesh.dyntopo_refine_in_sphere(at, 0.25, 0.02) > 0);
        push(&mut mesh, at, 0.25, [0.0, 0.1, 0.05]);
        remesh_against_full(&mut mesh, voxel, 0, &format!("refined {round}"));
    }
}

#[test]
fn an_open_mesh_falls_back_to_a_full_remesh() {
    let voxel = 0.04;
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), voxel);
    mesh.geom.tri_indices.truncate(mesh.geom.tri_indices.len() - 60);
    mesh.geom.tri_to_face.truncate(mesh.geom.tri_to_face.len() - 20);
    assert!(!remesh_against_full(&mut mesh, voxel, 0, "cut open"));
}

/// A sphere without the caps around both ends of the X axis that a cone of this radius cuts off.
fn sphere_with_a_hole_on_both_x_sides(radius: f32) -> Mesh {
    sphere_without(|p| p[1].hypot(p[2]) < radius)
}

#[test]
fn small_matching_holes_on_both_x_sides_leave_no_tunnel() {
    for radius in [0.02, 0.05, 0.1] {
        let mut mesh = sphere_with_a_hole_on_both_x_sides(radius);
        let whole = volume(&primitives::make_icosphere(1.0, 5));
        remesh(&mut mesh, 0.01);
        assert_eq!(defects(&mesh), (0, 0));
        assert!((volume(&mesh) / whole - 1.0).abs() < 2e-3, "holes of {radius}: {} of {whole}", volume(&mesh));
        let inside = (0..mesh.geom.vertex_count()).filter(|&v| mesh.geom.px[v].hypot(mesh.geom.py[v]).hypot(mesh.geom.pz[v]) < 0.9).count();
        assert_eq!(inside, 0, "holes of {radius}: vertices of a tunnel");
    }
}

#[test]
fn an_open_mesh_away_from_the_origin_is_remeshed_as_at_the_origin() {
    let bowl = || sphere_without(|p| p[1] > 0.0);
    let mut here = bowl();
    remesh(&mut here, 0.05);
    for offset in [[0.0, 5.0, 0.0], [0.0, -5.0, 0.0], [20.0, 40.0, -10.0]] {
        let mut there = bowl();
        for v in 0..there.geom.vertex_count() {
            there.geom.px[v] += offset[0];
            there.geom.py[v] += offset[1];
            there.geom.pz[v] += offset[2];
        }
        let report = remesh(&mut there, 0.05);
        assert!(!report.was_inside_out);
        assert!((volume(&there) / volume(&here) - 1.0).abs() < 0.01, "{offset:?}: {} for {}", volume(&there), volume(&here));
    }
}

#[test]
fn a_voxel_far_too_fine_is_refused_before_it_takes_memory() {
    let mut mesh = primitives::make_icosphere(100.0, 3);
    let params = DynaMeshParams { size: DynaSize::EdgeLength(0.001), ..Default::default() };
    // The hits would take about 40 TB.
    let Err(DynaMeshError::OverBudget { quads_needed, edge_length_that_fits }) = mesh.dynamesh(&params, None) else { panic!("not refused") };
    // A sphere shows a disc along each axis, from both sides.
    let expected = 6.0 * std::f64::consts::PI * 100.0f64.powi(2) / 1e-6;
    assert!((quads_needed as f64 / expected - 1.0).abs() < 0.02, "{quads_needed} for {expected}");
    assert!((0.1..0.2).contains(&edge_length_that_fits), "{edge_length_that_fits}");
}

#[test]
fn the_expected_hits_are_those_found() {
    for mesh in [primitives::make_icosphere(1.0, 4), primitives::make_cube(1.37)] {
        let g = &mesh.geom;
        let src = Source { px: &g.px, py: &g.py, pz: &g.pz, tris: &g.tri_indices };
        let found = rays::cast(&src, 0.01, None).unwrap().total() as f64;
        let expected = rays::expected_hits(&src, 0.01, g.tri_count(), |t| t as u32) as f64;
        assert!((expected / found - 1.0).abs() < 0.03, "{expected} for {found}");
    }
}

#[test]
fn a_remesh_leaves_no_multires_levels_of_the_old_mesh() {
    let mut mesh = primitives::make_icosphere(1.0, 2);
    mesh.multires_add_level();
    mesh.multires_add_level();
    let (vertices, levels) = (mesh.geom.vertex_count(), mesh.multires_level_count());
    remesh(&mut mesh, 0.25);
    let coarse = mesh.geom.vertex_count();
    assert!(coarse < vertices);
    assert_eq!(mesh.multires_level_count(), 0);
    assert!(!mesh.multires_switch_level(0), "the old mesh must not come back");
    assert_eq!(mesh.geom.vertex_count(), coarse);
    assert!(mesh.undo());
    assert_eq!((mesh.geom.vertex_count(), mesh.multires_level_count()), (vertices, levels));
    assert!(mesh.multires_switch_level(1));
    assert!(mesh.multires_switch_level(2));
    assert_eq!(mesh.geom.vertex_count(), vertices);
    assert!(mesh.redo());
    assert_eq!((mesh.geom.vertex_count(), mesh.multires_level_count()), (coarse, 0));
    // Levels of the new mesh: every face of it in four.
    let faces = mesh.geom.tri_count();
    mesh.multires_add_level();
    assert_eq!((mesh.multires_level_count(), mesh.geom.tri_count()), (2, faces * 4));
}

#[test]
fn levels_of_a_mesh_changed_in_another_way_are_not_used() {
    let mut mesh = primitives::make_icosphere(1.0, 2);
    mesh.multires_add_level();
    mesh.subdivide_catmull_clark(1);
    let (vertices, faces) = (mesh.geom.vertex_count(), mesh.geom.tri_count());
    assert_eq!(mesh.multires_level_count(), 0);
    assert!(!mesh.multires_switch_level(0) && !mesh.multires_conform_base() && !mesh.multires_apply_base());
    assert_eq!(mesh.geom.vertex_count(), vertices);
    mesh.multires_add_level();
    assert_eq!((mesh.multires_level_count(), mesh.geom.tri_count()), (2, faces * 4));
}

/// The mesh with its layers and keys, for comparisons.
fn with_its_layers(mesh: &Mesh) -> (u64, crate::SculptLayerStack, crate::shapekeys::ShapeKeyStack) {
    (fingerprint(mesh), mesh.sculpt_layers.clone(), mesh.shape_keys.clone())
}

#[test]
fn shape_keys_and_sculpt_layers_go_on_working_after_remeshes() {
    let mut mesh = remeshed(primitives::make_icosphere(1.0, 5), 0.04);
    mesh.shape_keys.capture_basis(&mesh.geom);
    // A key that lifts everything by its height, at a quarter.
    for v in 0..mesh.geom.vertex_count() {
        mesh.geom.py[v] += 0.4 * mesh.geom.px[v];
    }
    let geom = mesh.geom.clone();
    mesh.shape_keys.add_key_from_current("tilt", &geom);
    mesh.shape_keys.set_weight(0, 0.25);
    assert!(mesh.evaluate_shape_keys());
    let geom = mesh.geom.clone();
    mesh.sculpt_layers.add_layer("bump", &geom);
    push(&mut mesh, [0.0, 0.0, 1.0], 0.5, [0.0, 0.0, 0.2]);
    let geom = mesh.geom.clone();
    assert!(mesh.sculpt_layers.record_current_to_active(&geom));
    let top = |mesh: &Mesh| mesh.geom.pz.iter().copied().fold(0.0f32, f32::max);
    assert!(top(&mesh) > 1.15);

    let mut parts = 0;
    for round in 0..4 {
        let before = with_its_layers(&mesh);
        let report = remesh(&mut mesh, 0.04);
        parts += usize::from(report.incremental);
        let after = with_its_layers(&mesh);
        assert!(!mesh.attrs.columns.keys().any(|(_, name)| name.starts_with("dyna_layer_")));
        assert!(mesh.undo());
        assert!(with_its_layers(&mesh) == before, "round {round}: undo");
        assert!(!mesh.attrs.columns.keys().any(|(_, name)| name.starts_with("dyna_layer_")));
        assert!(mesh.redo());
        assert!(with_its_layers(&mesh) == after, "round {round}: redo");

        // At the present settings the stacks make the mesh as it is.
        let mut same = mesh.clone();
        assert!(same.sculpt_layers.evaluate(&mut same.geom, &mut same.pbvh, &mut same.dirty));
        let off = (0..same.geom.vertex_count()).map(|v| (same.geom.pz[v] - mesh.geom.pz[v]).abs()).fold(0.0f32, f32::max);
        assert!(off < 1e-5, "round {round}: {off}");
        // Without the bump the top is that of the sphere again.
        same.sculpt_layers.set_strength(0, 0.0);
        assert!(same.sculpt_layers.evaluate(&mut same.geom, &mut same.pbvh, &mut same.dirty));
        assert!((top(&same) - 1.0).abs() < 0.02, "round {round}: {}", top(&same));
        // Without the key nothing is tilted. The strokes below came after the key, so it knows
        // nothing of them.
        let mut flat = mesh.clone();
        flat.shape_keys.set_weight(0, 0.0);
        assert!(flat.evaluate_shape_keys());
        for v in (0..flat.geom.vertex_count()).filter(|&v| mesh.geom.px[v] > -0.9) {
            let (tilted, level) = (mesh.geom.py[v], flat.geom.py[v]);
            assert!((tilted - level - 0.1 * mesh.geom.px[v]).abs() < 0.01, "round {round}: vertex {v}");
        }
        // A stroke elsewhere, so that the next remesh is one in part.
        push(&mut mesh, [-1.0, 0.0, 0.0], 0.2, [-0.05, 0.0, 0.0]);
    }
    assert!(parts >= 3, "{parts} remeshes in part");
}
