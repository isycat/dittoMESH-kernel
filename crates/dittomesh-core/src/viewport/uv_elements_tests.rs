//! What the UV view shows and selects, on meshes on both sides of the size from which it once left lines out.

use super::*;
use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::viewport::{EDGE_FLAG_UV_CUT, UvOverlayCache};

/// A sheet of `n` by `n` quads whose left and right half are islands of their own, with a gap between them.
fn two_islands(n: usize) -> Mesh {
    let w = n + 1;
    let positions: Vec<[f32; 3]> = (0..w * w).map(|v| [(v % w) as f32, (v / w) as f32, 0.0]).collect();
    let verts: Vec<u32> = (0..n * n)
        .flat_map(|f| {
            let v = (f / n * w + f % n) as u32;
            [v, v + 1, v + w as u32 + 1, v + w as u32]
        })
        .collect();
    let offsets: Vec<u32> = (0..=n * n).map(|f| f as u32 * 4).collect();
    let mut mesh = Mesh::from_polygons("sheet", &positions, &offsets, &verts);
    let uvs = mesh.geom.tri_indices.chunks_exact(3).flat_map(|t| {
        let at = |v: u32| [(v as usize % w) as f32, (v as usize / w) as f32];
        let right = t.iter().any(|&v| at(v)[0] > (n / 2) as f32);
        [t[0], t[1], t[2]].map(|v| [at(v)[0] / n as f32 * 0.8 + if right { 0.2 } else { 0.0 }, at(v)[1] / n as f32])
    });
    let uvs: Vec<[f32; 2]> = uvs.collect();
    mesh.attrs.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(uvs));
    mesh.dirty.attribute_generation += 1;
    mesh
}

fn overlay(mesh: &Mesh) -> UvOverlayCache {
    let mut overlay = UvOverlayCache::default();
    overlay.sync(mesh);
    overlay
}

fn lines_with(mesh: &Mesh, flag: u8) -> Vec<[f32; 4]> {
    let overlay = overlay(mesh);
    let lines = overlay.uv_edge_pairs.chunks_exact(4).zip(&overlay.uv_edge_flags);
    lines.filter(|(_, flags)| **flags & flag != 0).map(|(line, _)| [line[0], line[1], line[2], line[3]]).collect()
}

const DOMAINS: [SelectionDomain; 3] = [SelectionDomain::Vertex, SelectionDomain::Edge, SelectionDomain::Face];

#[test]
fn every_edge_is_shown_however_dense_the_mesh() {
    for n in [6, 40, 300] {
        for with_topology in [false, true] {
            let mut mesh = two_islands(n);
            if with_topology {
                mesh.ensure_topology();
            } else {
                mesh.topo = None;
            }
            let overlay = overlay(&mesh);
            // The edges of the sheet and, as they are cut, those along the middle once more. No line across a quad.
            assert_eq!(overlay.uv_edge_flags.len(), 2 * n * (n + 1) + n, "{n} {with_topology}");
            let cut = overlay.uv_edge_flags.iter().filter(|flags| **flags & EDGE_FLAG_UV_CUT != 0).count();
            assert_eq!(cut, 2 * n, "{n} {with_topology}");
        }
    }
}

#[test]
fn a_box_selects_what_it_covers_and_nothing_else() {
    for n in [20, 300] {
        let mut mesh = two_islands(n);
        // From inside one quad to inside another one, in the left island.
        let quad = [0.8 / n as f32, 1.0 / n as f32];
        let (min, max) = ([quad[0] * 2.5, quad[1] * 3.5], [quad[0] * 5.5, quad[1] * 8.5]);
        let count = |mesh: &mut Mesh, domain| mesh.uv_select_elements_in_box(domain, min, max, SelectOpMode::Replace);
        assert_eq!(count(&mut mesh, SelectionDomain::Vertex), 3 * 5);
        assert_eq!(mesh.attrs.vert_select.count_ones(), 3 * 5);
        assert_eq!(count(&mut mesh, SelectionDomain::Edge), 5 * 4 + 3 * 6);
        assert_eq!(mesh.attrs.edge_select.count_ones(), 5 * 4 + 3 * 6);
        assert_eq!(mesh.attrs.vert_select.count_ones(), 0);
        assert_eq!(count(&mut mesh, SelectionDomain::Face), 4 * 6);
        assert_eq!(mesh.attrs.face_select.count_ones(), 4 * 6);
        // A box inside one quad reaches only that quad.
        let (min, max) = (quad.map(|q| q * 2.4), quad.map(|q| q * 2.6));
        for (domain, expected) in DOMAINS.into_iter().zip([0, 0, 1]) {
            assert_eq!(mesh.uv_select_elements_in_box(domain, min, max, SelectOpMode::Replace), expected);
            assert_eq!(lines_with(&mesh, EDGE_FLAG_SELECTED).len(), expected as usize * 4);
        }
    }
}

#[test]
fn boxes_add_and_take_away() {
    for domain in DOMAINS {
        let mut mesh = two_islands(10);
        let chosen = |mesh: &Mesh| mesh.selected_in(domain).count_ones();
        mesh.uv_select_elements_in_box(domain, [0.05, 0.05], [0.15, 0.95], SelectOpMode::Replace);
        let first = chosen(&mesh);
        mesh.uv_select_elements_in_box(domain, [0.85, 0.05], [0.95, 0.95], SelectOpMode::Add);
        assert_eq!(chosen(&mesh), first * 2, "{domain:?}");
        mesh.uv_select_elements_in_box(domain, [0.05, 0.05], [0.15, 0.95], SelectOpMode::Subtract);
        assert_eq!(chosen(&mesh), first, "{domain:?}");
        assert!(lines_with(&mesh, EDGE_FLAG_SELECTED).iter().all(|line| line[0] > 0.5), "{domain:?}");
    }
}

#[test]
fn a_seam_is_selected_on_the_side_of_the_box() {
    for domain in [SelectionDomain::Vertex, SelectionDomain::Edge] {
        let mut mesh = two_islands(10);
        // The border of the left island is at 0.4 and that of the right one, the same edges, at 0.6.
        mesh.uv_select_elements_in_box(domain, [0.39, 0.0], [0.41, 1.0], SelectOpMode::Replace);
        let lines = lines_with(&mesh, EDGE_FLAG_SELECTED);
        assert!(lines.len() >= 10 && lines.iter().all(|line| line[0] < 0.5 && line[2] < 0.5), "{domain:?} {lines:?}");
        let before = mesh.extract_triangle_uvs();
        assert!(mesh.uv_transform_selected(0.01, 0.0, 0.0, 1.0, 1.0, false) > 0);
        let after = mesh.extract_triangle_uvs();
        assert!(before.iter().zip(&after).all(|(b, a)| b[0] < 0.5 || a == b), "{domain:?}");
        assert!(before.iter().zip(&after).all(|(b, a)| (b[0] - 0.4).abs() > 1e-5 || a[0] > b[0] + 0.005), "{domain:?}");
        // A selection from elsewhere has no side.
        let all = mesh.selected_in(domain).clone();
        mesh.uv_pick = UvPick::default();
        assert_eq!(*mesh.selected_in(domain), all);
        assert!(lines_with(&mesh, EDGE_FLAG_SELECTED).iter().any(|line| line[0] > 0.5));
    }
}

#[test]
fn a_lone_vertex_shows_at_the_ends_of_its_edges() {
    let mut mesh = two_islands(10);
    mesh.uv_select_elements_in_box(SelectionDomain::Vertex, [0.15, 0.15], [0.17, 0.25], SelectOpMode::Replace);
    assert_eq!(mesh.attrs.vert_select.count_ones(), 1);
    let starts = lines_with(&mesh, EDGE_FLAG_START_SELECTED).into_iter().map(|l| [l[0], l[1]]);
    let ends = lines_with(&mesh, EDGE_FLAG_END_SELECTED).into_iter().map(|l| [l[2], l[3]]);
    let places: Vec<[f32; 2]> = starts.chain(ends).collect();
    assert_eq!(places.len(), 4);
    assert!(places.iter().all(|p| (p[0] - 0.16).abs() < 1e-5 && (p[1] - 0.2).abs() < 1e-5), "{places:?}");
}

#[test]
fn moving_a_part_keeps_its_island_together() {
    for domain in DOMAINS {
        let mut mesh = two_islands(10);
        let lines = overlay(&mesh).uv_edge_flags.len();
        mesh.uv_select_elements_in_box(domain, [0.1, 0.1], [0.2, 0.3], SelectOpMode::Replace);
        assert!(mesh.uv_transform_selected(0.01, 0.01, 0.0, 1.0, 1.0, false) > 0);
        mesh.dirty.attribute_generation += 1;
        assert_eq!(overlay(&mesh).uv_edge_flags.len(), lines, "{domain:?}: a new cut");
    }
}

#[test]
fn a_click_selects_one_island_even_where_two_touch() {
    for domain in DOMAINS {
        let mut mesh = two_islands(10);
        // The border of the right island moves onto that of the left one, turned over so that no edge matches.
        let Some(AttrColumn::Vec2(uvs)) = mesh.attrs.get_mut(AttrDomain::Corner, semantic::UV0) else { panic!() };
        uvs.iter_mut().filter(|uv| uv[0] > 0.5).for_each(|uv| *uv = [uv[0] - 0.2, 1.0 - uv[1]]);
        mesh.dirty.attribute_generation += 1;
        assert!(mesh.uv_select_island_elements(domain, 0.1, 0.5, false) > 0);
        assert!(lines_with(&mesh, EDGE_FLAG_SELECTED).iter().all(|line| line[0] < 0.401 && line[2] < 0.401), "{domain:?}");
        mesh.uv_select_island_elements(domain, 0.7, 0.55, true);
        assert_eq!(lines_with(&mesh, EDGE_FLAG_SELECTED).len(), overlay(&mesh).uv_edge_flags.len(), "{domain:?}");
        mesh.uv_select_island_elements(domain, 0.1, 0.55, true);
        assert!(lines_with(&mesh, EDGE_FLAG_SELECTED).iter().all(|line| line[0] > 0.399 && line[2] > 0.399), "{domain:?}");
        assert!(mesh.selected_in(domain).count_ones() > 0);
    }
}

#[test]
fn tiny_triangles_are_told_apart() {
    // Quads of 0.0003 by 0.0003, so that whole triangles are smaller than any fixed allowance.
    let n = 40;
    let mut mesh = two_islands(n);
    let Some(AttrColumn::Vec2(uvs)) = mesh.attrs.get_mut(AttrDomain::Corner, semantic::UV0) else { panic!() };
    uvs.iter_mut().for_each(|uv| *uv = uv.map(|p| p * 0.0125));
    let quad = 0.0125 * 0.8 / n as f32;
    // The left island ends at 0.005. Near its border a click still takes it and not the other one.
    assert!(mesh.uv_select_island_elements(SelectionDomain::Face, 0.005 - quad * 0.1, 0.00601, false) > 0);
    assert_eq!(mesh.attrs.face_select.count_ones(), n * n / 2);
    let tall = 0.0125 / n as f32;
    let (min, max) = ([quad * 3.4, tall * 3.4], [quad * 3.6, tall * 3.6]);
    assert_eq!(mesh.uv_select_elements_in_box(SelectionDomain::Face, min, max, SelectOpMode::Replace), 1);
    assert_eq!(mesh.uv_select_elements_in_box(SelectionDomain::Edge, min, max, SelectOpMode::Replace), 0);
}

/// `cargo test --release -p dittomesh-core --lib uv_elements -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn how_long_a_dense_mesh_takes() {
    let mut mesh = two_islands(700);
    mesh.ensure_topology();
    let mut shown = UvOverlayCache::default();
    let time = |what: &str, work: &mut dyn FnMut()| {
        let start = std::time::Instant::now();
        work();
        println!("{what}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    println!("{} triangles", mesh.geom.tri_count());
    time("first view", &mut || shown.sync(&mesh));
    for domain in DOMAINS {
        time("box", &mut || {
            mesh.uv_select_elements_in_box(domain, [0.1, 0.1], [0.3, 0.3], SelectOpMode::Replace);
        });
        time("view", &mut || shown.sync(&mesh));
        time("move", &mut || {
            mesh.uv_transform_selected(0.01, 0.0, 0.0, 1.0, 1.0, false);
        });
        time("view", &mut || shown.sync(&mesh));
    }
    time("island", &mut || {
        mesh.uv_select_island_elements(SelectionDomain::Face, 0.2, 0.2, false);
    });
}

#[test]
fn a_box_over_the_model_selects_what_it_covers_after_edits_left_gaps() {
    let mut mesh = two_islands(20);
    mesh.ensure_topology();
    mesh.attrs.face_select.clear_all();
    [3, 4, 30].into_iter().for_each(|f| mesh.attrs.face_select.set(f, true));
    mesh.delete_selected_faces();
    // Looks straight at the sheet, which spans 0..20, from above.
    let scale = 0.1;
    let view = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, -0.01, 0.0, -1.0, -1.0, 0.0, 1.0];
    let at = |p: f32| p * scale - 1.0;
    let (min, max) = ([at(10.5); 2], [at(13.5), at(15.5)]);
    for (domain, expected) in DOMAINS.into_iter().zip([3 * 5, 5 * 4 + 3 * 6, 4 * 6]) {
        for xray in [false, true] {
            let count = crate::viewport::select_in_screen_box(&mut mesh, &view, domain, min, max, SelectOpMode::Replace, xray);
            assert_eq!((count, mesh.selected_in(domain).count_ones()), (expected, expected as usize), "{domain:?} {xray}");
        }
    }
    for f in mesh.attrs.face_select.iter_ones() {
        let mut ring = Vec::new();
        mesh.topo.as_ref().unwrap().face_vertices(f, &mut ring);
        assert!(ring.iter().all(|&v| (10.0..=14.0).contains(&mesh.geom.px[v as usize]) && (10.0..=16.0).contains(&mesh.geom.py[v as usize])));
    }
}
