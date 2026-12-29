use std::collections::HashSet;

use crate::edit_preview::Line;
use crate::scene::Mesh;

/// A sheet of `w` by `h` quads whose columns get wider along x.
fn sheet(w: u32, h: u32) -> Mesh {
    let positions: Vec<[f32; 3]> = (0..=h).flat_map(|y| (0..=w).map(move |x| [(x * (x + 1)) as f32, y as f32, 0.0])).collect();
    let verts: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| {
            let v = y * (w + 1) + x;
            [v, v + 1, v + w + 2, v + w + 1]
        }))
        .collect();
    let offsets: Vec<u32> = (0..=w * h).map(|f| f * 4).collect();
    Mesh::from_polygons("sheet", &positions, &offsets, &verts)
}

fn cube() -> Mesh {
    let positions: Vec<[f32; 3]> = (0..8).map(|v| [(v & 1) as f32, (v >> 1 & 1) as f32, (v >> 2) as f32]).collect();
    let verts = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5];
    Mesh::from_polygons("cube", &positions, &[0, 4, 8, 12, 16, 20, 24], &verts)
}

fn key(line: Line) -> [[i32; 3]; 2] {
    let mut ends = line.map(|p| p.map(|x| (x * 1e4).round() as i32));
    ends.sort_unstable();
    ends
}

fn edges(mesh: &Mesh) -> HashSet<[[i32; 3]; 2]> {
    let topo = mesh.topo.as_ref().unwrap();
    topo.edge_alive
        .iter_ones()
        .map(|e| key([topo.edge_v0[e as usize], topo.edge_v1[e as usize]].map(|v| mesh.geom.vertex_pos(v))))
        .collect()
}

fn edge(mesh: &Mesh, a: u32, b: u32) -> u32 {
    mesh.topo.as_ref().unwrap().find_edge(a, b).unwrap()
}

#[test]
fn a_loop_cut_adds_the_lines_it_showed() {
    for (make, a, b, open) in [(cube as fn() -> Mesh, 0, 1, false), (cube, 5, 7, false), (|| sheet(3, 4), 5, 6, true), (|| sheet(3, 4), 1, 5, true)] {
        for (cuts, offset) in [(1, 0.0), (1, 0.35), (1, -0.95), (3, 0.0), (4, 0.4)] {
            let mut mesh = make();
            let start = edge(&mesh, a, b);
            let before = edges(&mesh);
            let shown = mesh.loop_cut_lines(start, cuts, offset);
            assert_eq!(edges(&mesh), before, "showing the cut changes nothing");
            mesh.loop_cut_multi(start, cuts, offset);
            let after = edges(&mesh);
            let shown: HashSet<_> = shown.into_iter().map(key).collect();
            assert!(!shown.is_empty() && shown.is_subset(&after), "{cuts} cuts at {offset}");
            // What else is new are the pieces of the edges that were cut, which lie across the loops.
            let ring = shown.len() / cuts as usize + usize::from(open);
            assert_eq!(after.difference(&before).count(), shown.len() + ring * (cuts as usize + 1), "{cuts} cuts at {offset}");
        }
    }
}

#[test]
fn a_loop_cut_starts_at_the_selected_edge_or_nowhere() {
    let mut mesh = cube();
    assert!(mesh.loop_cut_lines(u32::MAX, 1, 0.0).is_empty());
    let selected = edge(&mesh, 5, 7);
    mesh.attrs.edge_select.set(selected as usize, true);
    assert_eq!(mesh.loop_cut_lines(u32::MAX, 2, 0.1), mesh.loop_cut_lines(selected, 2, 0.1));
    assert_eq!(mesh.loop_cut_lines(u32::MAX, 2, 0.1).len(), 8);
}

#[test]
fn an_edge_slide_ends_where_it_showed() {
    for (factor, clamp, even) in [(0.25, true, false), (-0.5, true, false), (0.5, true, true), (-0.5, true, true), (1.5, false, false)] {
        let mut mesh = sheet(3, 4);
        for y in 0..4 {
            let e = edge(&mesh, y * 4 + 1, y * 4 + 5);
            mesh.attrs.edge_select.set(e as usize, true);
        }
        let before = edges(&mesh);
        let shown = mesh.edge_slide_lines(factor, clamp, even);
        assert_eq!(edges(&mesh), before);
        assert_eq!(shown.len(), 4);
        assert!(shown.iter().all(|&[old, _]| before.contains(&key(old))));
        assert_eq!(mesh.edge_slide(factor, clamp, even), 5);
        let after = edges(&mesh);
        assert!(shown.iter().all(|&[_, new]| after.contains(&key(new))), "{factor} {clamp} {even}");
    }
    assert!(sheet(3, 4).edge_slide_lines(0.25, true, false).is_empty());
}

#[test]
fn a_loop_slides_to_one_side() {
    // Off the middle of every kind of loop: the new one of a cut, whose edges are numbered in no particular order.
    for cuts in [1, 3] {
        for factor in [0.4, -0.4] {
            let mut mesh = cube();
            let start = edge(&mesh, 0, 1);
            let lines = mesh.loop_cut_lines(start, cuts, 0.0);
            let loop_at = lines[0][0][0];
            mesh.loop_cut_multi(start, cuts, 0.0);
            let topo = mesh.topo.as_ref().unwrap();
            let on_loop: Vec<u32> = topo
                .edge_alive
                .iter_ones()
                .filter(|&e| [topo.edge_v0[e as usize], topo.edge_v1[e as usize]].iter().all(|&v| (mesh.geom.px[v as usize] - loop_at).abs() < 1e-5))
                .collect();
            assert_eq!(on_loop.len(), 4);
            for e in on_loop {
                mesh.attrs.edge_select.set(e as usize, true);
            }
            let to: Vec<f32> = mesh.edge_slide_lines(factor, true, false).iter().flat_map(|[_, new]| new.map(|p| p[0])).collect();
            assert!(to.iter().all(|x| (x - to[0]).abs() < 1e-5), "{cuts} cuts, slid by {factor}: {to:?}");
        }
    }
}

#[test]
fn a_vertex_slide_ends_where_it_showed() {
    for (guide, clamp) in [([1.0, 0.0, 0.0], true), ([0.0, -1.0, 0.0], true), ([0.0; 3], false)] {
        let mut mesh = sheet(3, 4);
        for v in [5, 6] {
            mesh.attrs.vert_select.set(v as usize, true);
        }
        let shown = mesh.vertex_slide_lines(0.3, guide, clamp);
        assert_eq!(shown.len(), 7, "both have four edges and share one");
        assert_eq!(mesh.vertex_slide_ex(0.3, guide, clamp), 2);
        let after = edges(&mesh);
        assert!(shown.iter().all(|&[_, new]| after.contains(&key(new))));
    }
}

#[test]
fn a_loop_slides_to_one_side_whatever_the_order_of_the_faces() {
    // Two columns of quads. In every other row the right one comes first.
    let positions: Vec<[f32; 3]> = (0..15).map(|v| [(v % 3) as f32, (v / 3) as f32, 0.0]).collect();
    let quad = |x: u32, y: u32| [y * 3 + x, y * 3 + x + 1, y * 3 + x + 4, y * 3 + x + 3];
    let verts: Vec<u32> = (0..4).flat_map(|y| [quad(y % 2, y), quad(1 - y % 2, y)]).flatten().collect();
    let offsets: Vec<u32> = (0..=8).map(|f| f * 4).collect();
    for (factor, even) in [(0.4, false), (-0.4, false), (0.4, true), (-0.4, true)] {
        let mut mesh = Mesh::from_polygons("strip", &positions, &offsets, &verts);
        for y in 0..4 {
            let e = edge(&mesh, y * 3 + 1, y * 3 + 4);
            mesh.attrs.edge_select.set(e as usize, true);
        }
        let to: Vec<f32> = mesh.edge_slide_lines(factor, true, even).iter().flat_map(|[_, new]| new.map(|p| p[0])).collect();
        assert!(to.iter().all(|x| (x - to[0]).abs() < 1e-5), "slid by {factor}: {to:?}");
    }
}
