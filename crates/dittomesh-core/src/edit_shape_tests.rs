//! Edits must leave a sound surface: closed where it was closed, and wound the same way throughout.

use std::collections::HashMap;

use crate::boolean::BooleanOp;
use crate::scene::Mesh;

/// A box of `n` quads along each side, from the origin to `size`.
fn block(n: u32, size: f32) -> Mesh {
    let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
    let (mut positions, mut verts) = (Vec::new(), Vec::new());
    for axis in 0..3 {
        for (side, i, j) in (0..2).flat_map(|s| (0..n).flat_map(move |i| (0..n).map(move |j| (s, i, j)))) {
            let mut quad = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(|[a, b]| {
                let mut p = [0; 3];
                p[axis] = side * n;
                p[(axis + 1) % 3] = a;
                p[(axis + 2) % 3] = b;
                p
            });
            if side == 0 {
                quad.reverse();
            }
            for p in quad {
                verts.push(*ids.entry(p).or_insert_with(|| {
                    positions.push(p.map(|x| x as f32 * size / n as f32));
                    positions.len() as u32 - 1
                }));
            }
        }
    }
    let offsets: Vec<u32> = (0..=verts.len() as u32 / 4).map(|f| f * 4).collect();
    Mesh::from_polygons("block", &positions, &offsets, &verts)
}

fn grid(n: u32) -> Mesh {
    let w = n + 1;
    let positions: Vec<[f32; 3]> = (0..w * w).map(|v| [(v % w) as f32, (v / w) as f32, 0.0]).collect();
    let verts: Vec<u32> = (0..n * n).flat_map(|f| { let v = f / n * w + f % n; [v, v + 1, v + w + 1, v + w] }).collect();
    let offsets: Vec<u32> = (0..=n * n).map(|f| f * 4).collect();
    Mesh::from_polygons("grid", &positions, &offsets, &verts)
}

fn volume(mesh: &Mesh) -> f32 {
    mesh.geom
        .tri_indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.geom.vertex_pos(t[k]));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

fn area(mesh: &Mesh) -> f32 {
    mesh.geom
        .tri_indices
        .chunks_exact(3)
        .map(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.geom.vertex_pos(t[k]));
            let (u, v): ([f32; 3], [f32; 3]) = (std::array::from_fn(|k| b[k] - a[k]), std::array::from_fn(|k| c[k] - a[k]));
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            n.iter().map(|x| x * x).sum::<f32>().sqrt() / 2.0
        })
        .sum()
}

/// How many sides of triangles have no partner that runs the other way.
fn open_sides(mesh: &Mesh) -> i32 {
    let mut sides: HashMap<(u32, u32), i32> = HashMap::new();
    for t in mesh.geom.tri_indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *sides.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    sides.values().map(|n| n.abs()).sum()
}

/// Selects the edges whose ends both pass `at`.
fn select_edges(mesh: &mut Mesh, at: impl Fn([f32; 3]) -> bool) -> usize {
    mesh.ensure_topology();
    let topo = mesh.topo.as_ref().unwrap();
    for e in topo.edge_alive.iter_ones() {
        let on = [topo.edge_v0[e as usize], topo.edge_v1[e as usize]].iter().all(|&v| at(mesh.geom.vertex_pos(v)));
        mesh.attrs.edge_select.set(e as usize, on);
    }
    mesh.attrs.edge_select.count_ones()
}

#[test]
fn a_beveled_block_stays_closed() {
    let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
    // How many quads the block has along a side, and which of its edges to bevel.
    type Case<'a> = (&'a str, u32, &'a dyn Fn([f32; 3]) -> bool, usize);
    let cases: [Case; 6] = [
        ("one edge of a cube", 1, &|p| near(p[0], 0.0) && near(p[1], 0.0), 1),
        ("all edges of a cube", 1, &|_| true, 12),
        ("one side of a cube", 1, &|p| near(p[2], 0.0), 4),
        ("part of an edge", 4, &|p| near(p[0], 0.0) && near(p[1], 0.0) && p[2] > 0.4 && p[2] < 1.6, 2),
        ("a line across a flat side", 4, &|p| near(p[2], 0.0) && near(p[1], 1.0) && p[0] > 0.4 && p[0] < 1.6, 2),
        ("a corner of a flat side", 4, &|p| near(p[2], 0.0) && p[0] > 0.4 && p[1] > 0.4 && p[0] < 1.1 && p[1] < 1.1, 4),
    ];
    let mut wrong = Vec::new();
    for (name, n, at, edges) in cases {
        for segments in [1, 2, 5] {
            let mut mesh = block(n, 2.0);
            assert_eq!(select_edges(&mut mesh, at), edges, "{name}");
            mesh.bevel_edges_profile(0.1, segments, 0.5);
            let (open, volume) = (open_sides(&mesh), volume(&mesh));
            if open != 0 || !(7.5..=8.001).contains(&volume) {
                wrong.push(format!("{name}, {segments} segments: {open} open sides, volume {volume}"));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn a_bevel_that_reaches_the_border_leaves_no_hole() {
    for segments in [1, 3] {
        let mut mesh = grid(4);
        let border = open_sides(&mesh);
        assert_eq!(select_edges(&mut mesh, |p| p[0] == 2.0), 4);
        mesh.bevel_edges_profile(0.1, segments, 0.5);
        assert!((area(&mesh) - 16.0).abs() < 1e-3, "{segments} segments: area {}", area(&mesh));
        assert!(open_sides(&mesh) <= border + 2 * segments as i32);
    }
}

#[test]
fn a_loop_cut_off_the_middle_stays_parallel() {
    // Two rows of vertices along y, numbered so that the lower number is now on one side and now on the other.
    let positions: Vec<[f32; 3]> = (0..10).map(|v| [f32::from((v % 2 == 1) != (v / 2 % 2 == 1)), (v / 2) as f32, 0.0]).collect();
    let at = |x: u32, y: u32| y * 2 + if y % 2 == 1 { 1 - x } else { x };
    let verts: Vec<u32> = (0..4).flat_map(|y| [at(0, y), at(1, y), at(1, y + 1), at(0, y + 1)]).collect();
    for cuts in [1, 2] {
        let mut mesh = Mesh::from_polygons("strip", &positions, &[0, 4, 8, 12, 16], &verts);
        let start = mesh.topo.as_ref().unwrap().find_edge(at(0, 0), at(1, 0)).unwrap();
        if cuts == 1 {
            mesh.loop_cut(start, 0.25);
        } else {
            mesh.loop_cut_multi(start, cuts, 0.4);
        }
        let mut xs: Vec<i32> = mesh.geom.px[10..].iter().map(|x| (x * 1000.0).round() as i32).collect();
        assert_eq!(xs.len(), 5 * cuts as usize);
        xs.sort_unstable();
        xs.dedup();
        assert_eq!(xs.len(), cuts as usize, "the cuts lie at {xs:?}");
        assert!((area(&mesh) - 4.0).abs() < 1e-4);
    }
}

#[test]
fn a_cut_along_existing_edges_is_capped() {
    for (at, n) in [(1.0, 2), (0.7, 2), (1.0, 4)] {
        for (inner, outer) in [(true, false), (false, true)] {
            let mut mesh = block(n, 2.0);
            mesh.bisect_plane([at, 0.0, 0.0], [1.0, 0.0, 0.0], inner, outer, true);
            let want = if inner { (2.0 - at) * 4.0 } else { at * 4.0 };
            assert_eq!(open_sides(&mesh), 0, "cut at {at} of {n}");
            assert!((volume(&mesh) - want).abs() < 1e-3, "cut at {at} of {n}: volume {} for {want}", volume(&mesh));
        }
    }
}

#[test]
fn an_open_cut_gets_no_cap() {
    // A sheet that the plane cuts in a line, which encloses nothing.
    let mut mesh = grid(4);
    mesh.bisect_plane([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], true, false, true);
    assert_eq!(mesh.topo.as_ref().unwrap().live_face_count(), 8);
}

#[test]
fn dissolving_all_faces_of_a_closed_mesh_keeps_it() {
    let mut mesh = block(2, 2.0);
    let faces = mesh.topo.as_ref().unwrap().live_face_count();
    for f in 0..faces {
        mesh.attrs.face_select.set(f, true);
    }
    assert_eq!(mesh.dissolve_selected_faces().face_count as usize, faces);
    assert!((volume(&mesh) - 8.0).abs() < 1e-4);
}

#[test]
fn wireframe_and_solidify_take_the_selected_faces_after_others_were_deleted() {
    for solidify in [false, true] {
        let mut mesh = grid(4);
        for f in [0, 1, 2] {
            mesh.attrs.face_select.set(f, true);
        }
        mesh.delete_selected_faces();
        mesh.attrs.face_select.clear_all();
        mesh.attrs.face_select.set(15, true);
        if solidify {
            mesh.edit_solidify_faces(0.5);
        } else {
            mesh.edit_wireframe_faces(0.1, 0.5);
        }
        let raised: Vec<[f32; 3]> = (0..mesh.geom.vertex_count() as u32).map(|v| mesh.geom.vertex_pos(v)).filter(|p| p[2] != 0.0).collect();
        assert!(!raised.is_empty() && raised.iter().all(|p| p[0] > 2.9 && p[1] > 2.9), "{raised:?}");
    }
}

#[test]
fn subdividing_an_edge_with_three_faces_works() {
    // Three quads that share the edge from 0 to 1.
    let positions = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
    for levels in 1..=4 {
        let mut mesh = Mesh::from_polygons("fin", &positions, &[0, 4, 8, 12], &[0, 2, 3, 1, 1, 5, 4, 0, 0, 6, 7, 1]);
        mesh.subdivide_catmull_clark(levels);
        assert_eq!(mesh.geom.tri_count(), 6 * 4usize.pow(levels));
        let (lo, hi) = mesh.geom.px.iter().fold((0.0f32, 0.0f32), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        assert!(lo >= -1.0 && hi <= 1.0 && mesh.geom.pz.iter().all(|z| (-0.5..=1.0).contains(z)));
        let count = mesh.geom.vertex_count() as u32;
        assert!(mesh.geom.tri_indices.iter().all(|&v| v < count));
    }
}

#[test]
fn a_quad_with_a_notch_is_split_across_the_notch() {
    // An arrowhead whose notch is corner 2. The shorter diagonal lies outside.
    let positions = [[0.0, 2.0, 0.0], [0.8, -1.0, 0.0], [0.0, 0.0, 0.0], [-0.8, -1.0, 0.0]];
    for turn in 0..4u32 {
        let verts: Vec<u32> = (0..4).map(|k| (3 - k + turn) % 4).collect();
        let mesh = Mesh::from_polygons("arrow", &positions, &[0, 4], &verts);
        assert!((area(&mesh) - 1.6).abs() < 1e-5, "turned {turn}: area {} in {:?}", area(&mesh), mesh.geom.tri_indices);
    }
}

fn solid(tris: &[[[f32; 3]; 3]]) -> Mesh {
    let mut places: HashMap<[u32; 3], u32> = HashMap::new();
    let (mut positions, mut indices) = (Vec::new(), Vec::new());
    for p in tris.iter().flatten() {
        let next = places.len() as u32;
        let v = *places.entry(p.map(f32::to_bits)).or_insert(next);
        if v == next {
            positions.extend_from_slice(p);
        }
        indices.push(v);
    }
    Mesh::from_triangles("solid", &positions, &indices)
}

/// An upright column with a regular polygon as its base.
fn column(sides: usize, radius: f32, low: f32, high: f32, turn: f32) -> Mesh {
    let at = |i: usize, z: f32| {
        let a = (i % sides) as f32 / sides as f32 * std::f32::consts::TAU + turn;
        [a.cos() * radius, a.sin() * radius, z]
    };
    let mut tris = Vec::new();
    for i in 0..sides {
        tris.push([at(i, low), at(i + 1, low), at(i + 1, high)]);
        tris.push([at(i, low), at(i + 1, high), at(i, high)]);
        tris.push([at(i, high), at(i + 1, high), [0.0, 0.0, high]]);
        tris.push([at(i + 1, low), at(i, low), [0.0, 0.0, low]]);
    }
    solid(&tris)
}

fn boundary(mesh: &Mesh) -> Vec<(u32, u32)> {
    let mut uses = HashMap::new();
    for t in mesh.geom.tri_indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    uses.into_iter().filter(|&(_, n)| n == 1).map(|(edge, _)| edge).collect()
}

#[test]
fn a_boolean_with_many_sides_cuts_all_the_way_round() {
    for sides in [12, 100, 400] {
        let mut block = column(4, 3.0, -1.0, 1.0, 0.1);
        let drill = column(sides, 1.0, -2.0, 2.0, 0.0);
        let hole = sides as f32 * (std::f32::consts::TAU / sides as f32).sin();
        let expected = volume(&block) - hole;
        block.mesh_boolean(&drill.geom, BooleanOp::Difference);
        assert!((volume(&block) - expected).abs() < 1e-3, "{sides} sides: volume {} of {expected}", volume(&block));
        if sides == 12 {
            assert_eq!(boundary(&block), []);
        }
    }
}

#[test]
fn decimate_keeps_the_outline_of_an_open_mesh() {
    let n = 24;
    let mut mesh = grid(n);
    mesh.decimate_qem(0.1, true);
    let area = area(&mesh);
    assert!((area - (n * n) as f32).abs() < 0.5, "area {area}");
    assert!(mesh.geom.tri_count() <= 140, "{} triangles", mesh.geom.tri_count());
}
