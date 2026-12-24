//! The colours of face corners, which keep the edges between coloured faces sharp.

use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::scene::Mesh;

/// Differences that averaging and storing colours make.
const CLOSE: f32 = 1e-3;

impl Mesh {
    /// Stores one sRGB colour per triangle corner, and their average per vertex for everything that works on vertices.
    pub fn set_corner_colors(&mut self, corners: Vec<[f32; 4]>) -> bool {
        if corners.is_empty() || corners.len() != self.geom.tri_indices.len() {
            return false;
        }
        let vertices = average(&self.geom.tri_indices, &corners, self.geom.vertex_count());
        let mut each = self.geom.tri_indices.iter().zip(&corners);
        let has_edges = each.any(|(&v, color)| color.iter().zip(vertices[v as usize]).any(|(a, b)| (a - b).abs() > CLOSE));
        // Without edges between colours the vertices say it all, in a sixth of the memory.
        if has_edges {
            self.attrs.set_column(AttrDomain::Corner, semantic::COLOR0, AttrColumn::Vec4(corners));
        } else {
            self.attrs.columns.remove(&(AttrDomain::Corner, semantic::COLOR0.to_string()));
        }
        self.attrs.set_column(AttrDomain::Vertex, semantic::COLOR0, AttrColumn::Vec4(vertices));
        self.dirty.mark_attribute_dirty(crate::dirty::DirtyFlags::COLORS_PAINT, None);
        true
    }

    /// The colours per triangle corner, if the mesh has any. Vertices painted since have their new colour at every corner.
    pub fn corner_colors(&self) -> Option<Vec<[f32; 4]>> {
        let triangles = &self.geom.tri_indices;
        let mut corners = self.attrs.get_vec4(AttrDomain::Corner, semantic::COLOR0).filter(|c| !c.is_empty() && c.len() == triangles.len())?.to_vec();
        let count = self.geom.vertex_count();
        if let Some(vertices) = self.attrs.get_vec4(AttrDomain::Vertex, semantic::COLOR0).filter(|c| c.len() == count) {
            let expected = average(triangles, &corners, count);
            let same = |v: usize| vertices[v].iter().zip(expected[v]).all(|(a, b)| (a - b).abs() <= CLOSE);
            let kept: Vec<bool> = (0..count).map(same).collect();
            for (corner, &v) in corners.iter_mut().zip(triangles) {
                if !kept[v as usize] {
                    *corner = vertices[v as usize];
                }
            }
        }
        Some(corners)
    }
}

fn average(triangles: &[u32], corners: &[[f32; 4]], vertices: usize) -> Vec<[f32; 4]> {
    let mut sums = vec![([0.0f32; 4], 0.0f32); vertices];
    for (&v, color) in triangles.iter().zip(corners) {
        if let Some((sum, count)) = sums.get_mut(v as usize) {
            sum.iter_mut().zip(color).for_each(|(s, c)| *s += c);
            *count += 1.0;
        }
    }
    sums.into_iter().map(|(sum, count)| if count > 0.0 { sum.map(|s| s / count) } else { [1.0; 4] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_cube;

    #[test]
    fn one_colour_needs_no_corners() {
        let mut cube = make_cube(1.0);
        let corners = cube.geom.tri_indices.len();
        assert!(cube.set_corner_colors(vec![[0.25, 0.5, 0.75, 1.0]; corners]));
        assert!(cube.corner_colors().is_none());
        assert!(cube.attrs.color0_vertex().unwrap().iter().all(|c| *c == [0.25, 0.5, 0.75, 1.0]));
    }

    #[test]
    fn a_painted_vertex_replaces_the_colours_of_its_corners_only() {
        let mut cube = make_cube(1.0);
        let corners: Vec<[f32; 4]> = (0..cube.geom.tri_count()).flat_map(|t| [[(t / 2) as f32 / 6.0, 0.0, 0.0, 1.0]; 3]).collect();
        assert!(cube.set_corner_colors(corners.clone()));
        assert_eq!(cube.corner_colors().unwrap(), corners);
        let Some(AttrColumn::Vec4(vertices)) = cube.attrs.get_mut(AttrDomain::Vertex, semantic::COLOR0) else { panic!() };
        vertices[3] = [0.0, 1.0, 0.0, 1.0];
        for ((color, before), &v) in cube.corner_colors().unwrap().iter().zip(&corners).zip(&cube.geom.tri_indices) {
            assert_eq!(*color, if v == 3 { [0.0, 1.0, 0.0, 1.0] } else { *before });
        }
    }
}
