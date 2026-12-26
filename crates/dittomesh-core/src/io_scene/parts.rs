//! The objects of an imported file. Reading makes one mesh of them, which [`Mesh::split_imported_parts`] takes apart.

use std::collections::BTreeMap;
use std::ops::Range;

use super::{attach_face_slots, bind_as_read};
use crate::attr::{AttrColumn, AttrDomain, semantic};
use crate::hidden_backs::HiddenBacks;
use crate::scene::Mesh;

/// The place of one object of a file in the mesh that holds them all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedPart {
    pub name: String,
    pub vertices: Range<usize>,
    pub faces: Range<usize>,
}

/// Notes the parts of a mesh that was just read, if there are several.
pub(super) fn note_parts(mesh: &mut Mesh, mut parts: Vec<ImportedPart>) {
    parts.retain(|p| !p.faces.is_empty());
    mesh.imported_parts = if parts.len() > 1 { parts } else { Vec::new() };
}

/// The slots that show only on parts that hide the backs of their faces, for files that say so of an object.
pub(super) fn hidden_backs(parts: &[ImportedPart], hide: &[bool], slots: &[u32]) -> HiddenBacks {
    let mut all_hide = BTreeMap::new();
    for (part, hides) in parts.iter().zip(hide) {
        for slot in slots.get(part.faces.clone()).unwrap_or_default() {
            *all_hide.entry(*slot).or_insert(true) &= hides;
        }
    }
    all_hide.into_iter().filter(|(_, hides)| *hides).map(|(slot, _)| slot).collect()
}

fn cut(column: &AttrColumn, range: Range<usize>) -> Option<AttrColumn> {
    Some(match column {
        AttrColumn::F32(v) => AttrColumn::F32(v.get(range)?.to_vec()),
        AttrColumn::Vec2(v) => AttrColumn::Vec2(v.get(range)?.to_vec()),
        AttrColumn::Vec3(v) => AttrColumn::Vec3(v.get(range)?.to_vec()),
        AttrColumn::Vec4(v) => AttrColumn::Vec4(v.get(range)?.to_vec()),
        AttrColumn::U32(v) => AttrColumn::U32(v.get(range)?.to_vec()),
        AttrColumn::I32(v) => AttrColumn::I32(v.get(range)?.to_vec()),
        AttrColumn::U8(v) => AttrColumn::U8(v.get(range)?.to_vec()),
        AttrColumn::U16x4(v) => AttrColumn::U16x4(v.get(range)?.to_vec()),
        AttrColumn::U64(v) => AttrColumn::U64(v.get(range)?.to_vec()),
    })
}

impl Mesh {
    /// A mesh for each object of the file that this mesh was read from, with its own materials and weights. None when
    /// the file has a single one, or when the mesh has changed since.
    pub fn split_imported_parts(&self) -> Option<Vec<Mesh>> {
        let parts = &self.imported_parts;
        let faces = self.topo.as_ref().map_or(self.geom.tri_count(), |t| t.face_alive.len());
        let whole = parts.last().is_some_and(|p| p.vertices.end <= self.geom.vertex_count() && p.faces.end == faces);
        if !whole || self.geom.tri_to_face.len() != self.geom.tri_count() || !self.geom.tri_to_face.is_sorted() {
            return None;
        }
        Some(parts.iter().map(|part| self.imported_part(part)).collect())
    }

    fn imported_part(&self, part: &ImportedPart) -> Mesh {
        let geom = &self.geom;
        let first = part.vertices.start as u32;
        let triangle = |face: usize| geom.tri_to_face.partition_point(|&f| (f as usize) < face);
        let corners = triangle(part.faces.start) * 3..triangle(part.faces.end) * 3;
        let mut mesh = if let Some(topo) = &self.topo {
            let points: Vec<[f32; 3]> = part.vertices.clone().map(|v| geom.vertex_pos(v as u32)).collect();
            let (mut offsets, mut flat, mut ring) = (vec![0u32], Vec::new(), Vec::new());
            for face in part.faces.clone() {
                topo.face_vertices(face as u32, &mut ring);
                flat.extend(ring.iter().map(|&v| v - first));
                offsets.push(flat.len() as u32);
            }
            Mesh::from_polygons(part.name.as_str(), &points, &offsets, &flat)
        } else {
            let points: Vec<f32> = part.vertices.clone().flat_map(|v| geom.vertex_pos(v as u32)).collect();
            let indices: Vec<u32> = geom.tri_indices[corners.clone()].iter().map(|&v| v - first).collect();
            Mesh::from_triangles(part.name.as_str(), &points, &indices)
        };
        for (to, from) in [(&mut mesh.geom.nx, &geom.nx), (&mut mesh.geom.ny, &geom.ny), (&mut mesh.geom.nz, &geom.nz)] {
            to.copy_from_slice(&from[part.vertices.clone()]);
        }
        for ((domain, name), column) in &self.attrs.columns {
            let range = match domain {
                AttrDomain::Vertex => part.vertices.clone(),
                AttrDomain::Face => part.faces.clone(),
                AttrDomain::Corner => corners.clone(),
                _ => continue,
            };
            if let Some(column) = cut(column, range) {
                mesh.attrs.columns.insert((*domain, name.clone()), column);
            }
        }
        self.keep_own_materials(&mut mesh, part);
        bind_as_read(&mut mesh);
        mesh
    }

    /// Gives a part those of the file's materials that it shows.
    fn keep_own_materials(&self, mesh: &mut Mesh, part: &ImportedPart) {
        if self.material_names.is_empty() {
            return;
        }
        let of_file = self.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT).and_then(|s| s.get(part.faces.clone()));
        let of_file = of_file.map_or_else(|| vec![0; part.faces.len()], <[u32]>::to_vec);
        let mut used = of_file.clone();
        used.sort_unstable();
        used.dedup();
        mesh.material_names = used
            .iter()
            .map(|&s| self.material_names.get(s as usize).cloned().unwrap_or_else(|| "Default".into()))
            .collect();
        mesh.hidden_backs = self.hidden_backs.only(&used);
        mesh.imported_materials = self.imported_materials.only(&used);
        mesh.attrs.columns.remove(&(AttrDomain::Face, semantic::MATERIAL_SLOT.to_string()));
        let own = of_file.iter().map(|s| used.partition_point(|u| u < s) as u32).collect();
        attach_face_slots(mesh, own);
    }
}
