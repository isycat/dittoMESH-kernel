//! Paint layers that belong to one material of a mesh.
//!
//! Materials usually share the UV square, so one set of layers cannot show different things on them. Layers for a single
//! material work on a [`SlotPart`]: the same mesh with only the triangles of that material. Painting, baking and moving to
//! other UVs then never reach the other materials, however close those lie in space or in the UVs.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::dynamesh::paint::face_slots;
use crate::edit_history::OpenEdit;
use crate::geometry::GeometryStore;
use crate::material_layers::MaterialLayerStack;
use crate::pbvh::RayHit;
use crate::scene::{Mesh, triangle_uvs};
use crate::topology::HalfEdgeMesh;

/// Layers, and the material they belong to. Without a material they show on the whole mesh.
pub struct SlotPaint<'a> {
    pub slot: Option<u32>,
    pub stack: &'a mut MaterialLayerStack,
}

impl SlotPaint<'_> {
    /// Runs `act` on what the layers lie on.
    pub fn on_surface<R>(&mut self, mesh: &mut Mesh, act: impl FnOnce(&mut MaterialLayerStack, &mut Mesh) -> R) -> R {
        match self.slot {
            Some(slot) => act(self.stack, &mut SlotPart::of(mesh, slot).mesh),
            None => act(self.stack, mesh),
        }
    }

    /// [`MaterialLayerStack::reproject_strokes`] for layers that may belong to one material.
    pub fn reproject_strokes(&mut self, mesh: &mut Mesh, tile: (u32, u32), grid: (u32, u32)) -> u32 {
        let Some(slot) = self.slot else { return self.stack.reproject_strokes(mesh, tile.0, tile.1, grid.0, grid.1) };
        let mut part = SlotPart::of(mesh, slot);
        part.mesh.open_edit = mesh.open_edit.as_ref().map(|edit| Box::new(edit.of_slot(slot, &part.mesh)));
        self.stack.reproject_strokes_on(&mut part.mesh, Some((mesh, slot)), tile.0, tile.1, grid.0, grid.1)
    }
}

/// Which of several sets of layers a material shows: its own, or else those of the whole mesh.
pub(crate) fn set_for(sets: &[(Option<u32>, &MaterialLayerStack)], slot: u32) -> Option<usize> {
    let of = |slot| sets.iter().position(|(of, _)| *of == slot);
    of(Some(slot)).or_else(|| of(None))
}

/// How the mesh was when a part was made of it.
#[derive(Debug, PartialEq, Eq)]
struct Key {
    generations: [u64; 3],
    stores: [usize; 6],
    counts: [usize; 2],
    sample: u64,
}

impl Key {
    fn of(mesh: &Mesh) -> Self {
        let (geom, dirty) = (&mesh.geom, &mesh.dirty);
        let uvs = mesh.attrs.uv0_corner().or(mesh.attrs.uv0_vertex()).unwrap_or(&[]);
        let slots = mesh.attrs.get_u32(AttrDomain::Face, semantic::MATERIAL_SLOT).unwrap_or(&[]);
        let mut sample = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |bits: u32| sample = (sample ^ u64::from(bits)).wrapping_mul(0x100_0000_01b3);
        uvs.iter().step_by((uvs.len() / 64).max(1)).flatten().for_each(|c| mix(c.to_bits()));
        slots.iter().step_by((slots.len() / 1024).max(1)).for_each(|&slot| mix(slot));
        Self {
            generations: [dirty.geometry_generation, dirty.topology_generation, dirty.attribute_generation],
            stores: [
                geom.px.as_ptr() as usize,
                geom.nx.as_ptr() as usize,
                geom.tri_indices.as_ptr() as usize,
                uvs.as_ptr() as usize,
                slots.as_ptr() as usize,
                slots.len(),
            ],
            counts: [geom.vertex_count(), geom.tri_count()],
            sample,
        }
    }
}

/// The triangles of `geom` that have the material `slot`.
pub(crate) fn triangles_of(geom: &GeometryStore, attrs: &AttributeStore, slot: u32) -> Vec<u32> {
    let slots = face_slots(attrs);
    let of = |t: usize| geom.tri_to_face.get(t).and_then(|&f| slots.get(f as usize)).copied().unwrap_or(0);
    (0..geom.tri_count()).filter(|&t| of(t) == slot).map(|t| t as u32).collect()
}

/// The values of three corners a triangle, for these triangles.
fn pick<T: Copy>(corners: &[T], triangles: &[u32]) -> Vec<T> {
    triangles.iter().flat_map(|&t| [0, 1, 2].map(|k| corners[t as usize * 3 + k])).collect()
}

fn has_uvs(attrs: &AttributeStore) -> bool {
    [attrs.uv0_corner(), attrs.uv0_vertex()].into_iter().flatten().any(|uvs| !uvs.is_empty())
}

/// These triangles with all vertices and the faces they had, and the attributes that paint reads.
fn keep(geom: &GeometryStore, topo: Option<&HalfEdgeMesh>, attrs: &AttributeStore, triangles: &[u32]) -> (GeometryStore, AttributeStore) {
    use crate::geometry::copy_on_all_cores as copy;
    let part = GeometryStore {
        px: copy(&geom.px),
        py: copy(&geom.py),
        pz: copy(&geom.pz),
        nx: copy(&geom.nx),
        ny: copy(&geom.ny),
        nz: copy(&geom.nz),
        tri_indices: pick(&geom.tri_indices, triangles),
        tri_to_face: triangles.iter().map(|&t| geom.tri_to_face.get(t as usize).copied().unwrap_or(t)).collect(),
        moonshine_vertices: Vec::new(),
        adjacency: Default::default(),
        aabb: geom.aabb,
    };
    let mut kept = AttributeStore::default();
    let paint_reads = [
        (AttrDomain::Vertex, semantic::UV_ISLAND),
        (AttrDomain::Vertex, semantic::COLOR0),
        (AttrDomain::Face, semantic::FACE_SET),
        (AttrDomain::Face, semantic::MATERIAL_SLOT),
    ];
    for (domain, name) in paint_reads {
        if let Some(column) = attrs.get(domain, name) {
            kept.set_column(domain, name, column.clone());
        }
    }
    if has_uvs(attrs) {
        let picked = match attrs.uv0_corner().filter(|u| u.len() == geom.tri_indices.len()) {
            Some(cuv) => pick(cuv, triangles),
            None => {
                let uvs = triangle_uvs(geom, topo, attrs);
                pick(&uvs, triangles)
            }
        };
        kept.set_column(AttrDomain::Corner, semantic::UV0, AttrColumn::Vec2(picked));
    }
    (part, kept)
}

/// The triangles of one material as a mesh of their own. Vertices and faces keep their numbers.
#[derive(Debug)]
pub struct SlotPart {
    pub mesh: Mesh,
    slot: u32,
    key: Key,
    /// The number of each triangle in the whole mesh.
    triangles: Vec<u32>,
}

impl SlotPart {
    pub fn of(mesh: &Mesh, slot: u32) -> Self {
        let triangles = triangles_of(&mesh.geom, &mesh.attrs, slot);
        let (geom, mut attrs) = keep(&mesh.geom, mesh.topo.as_ref(), &mesh.attrs, &triangles);
        if let Some(corners) = mesh.corner_colors() {
            attrs.remove(AttrDomain::Vertex, semantic::COLOR0);
            attrs.set_column(AttrDomain::Corner, semantic::COLOR0, AttrColumn::Vec4(pick(&corners, &triangles)));
        }
        let mut part = Mesh::from_parts(mesh.name.clone(), geom, None);
        part.attrs = attrs;
        part.transform = mesh.transform;
        part.dirty = mesh.dirty.clone();
        part.ensure_ray_bvh();
        Self { mesh: part, slot, key: Key::of(mesh), triangles }
    }

    /// Whether this still is what `mesh` shows with the material `slot`.
    pub fn is_current(&self, mesh: &Mesh, slot: u32) -> bool {
        self.slot == slot && self.key == Key::of(mesh)
    }

    /// The first triangle that a ray meets, with its number in the whole mesh.
    pub fn raycast(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32) -> Option<RayHit> {
        let hit = self.mesh.raycast(origin, dir, t_max)?;
        Some(RayHit { tri_index: self.triangles[hit.tri_index as usize], ..hit })
    }

    /// The triangle with this number in the whole mesh, if it is one of the part.
    pub fn triangle(&self, of_mesh: u32) -> Option<u32> {
        self.triangles.binary_search(&of_mesh).ok().map(|t| t as u32)
    }
}

impl OpenEdit {
    /// What the edit found of one material of the mesh, of which `part` is what that shows now.
    fn of_slot(&self, slot: u32, part: &Mesh) -> Self {
        let triangles = triangles_of(self.geometry(), self.attributes(), slot);
        let (geom, attrs) = keep(self.geometry(), self.topology(), self.attributes(), &triangles);
        Self::found(part, geom, attrs)
    }
}

/// How far behind the front the surface of the chosen material may lie to be the one that is meant, as a part of the size of
/// the mesh. A shell around a model covers it closely.
const REACH: f32 = 0.03;

impl Mesh {
    /// The material that a stroke is for which starts along this ray: the `chosen` one where it lies in front or close behind,
    /// otherwise the one in front. A surface seen from behind hides nothing.
    pub fn pick_material_slot(&mut self, origin: [f32; 3], dir: [f32; 3], t_max: f32, chosen: Option<u32>) -> Option<u32> {
        let slots = face_slots(&self.attrs);
        let hits = self.raycast_all_hits(origin, dir, t_max);
        let front = hits.iter().find(|hit| hit.entering).or(hits.first())?;
        let slot_of = |t: u32| self.geom.tri_to_face.get(t as usize).and_then(|&f| slots.get(f as usize)).copied().unwrap_or(0);
        let in_front = slot_of(front.tri_index);
        let Some(chosen) = chosen.filter(|&chosen| chosen != in_front) else { return Some(in_front) };
        let length = dir.iter().map(|c| c * c).sum::<f32>().sqrt();
        let extent = self.geom.aabb.extent();
        let reach = front.t + REACH * extent.iter().map(|c| c * c).sum::<f32>().sqrt();
        let max_t = reach.min(t_max);
        let ray = (origin, dir.map(|c| c / length), max_t);
        // Of surfaces in the same place the hits name only one, so the triangles themselves are asked.
        let reached = hits.iter().any(|h| h.t <= max_t && slot_of(h.tri_index) == chosen)
            || self
                .ray_bvh
                .any_ray_tri_matching(ray.0, ray.1, ray.2, |t| slot_of(t) == chosen && meets(&self.geom, t, ray))
                .unwrap_or_else(|| triangles_of(&self.geom, &self.attrs, chosen).into_iter().any(|t| meets(&self.geom, t, ray)));
        Some(if reached { chosen } else { in_front })
    }
}

/// Whether a ray with its direction and length meets a triangle, from either side.
fn meets(geom: &GeometryStore, triangle: u32, (origin, dir, length): ([f32; 3], [f32; 3], f32)) -> bool {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let [a, b, c] = [0, 1, 2].map(|k| {
        let v = geom.tri_indices[triangle as usize * 3 + k] as usize;
        [geom.px[v], geom.py[v], geom.pz[v]]
    });
    let (ab, ac) = (sub(b, a), sub(c, a));
    let across = cross(dir, ac);
    let volume = dot(ab, across);
    if volume == 0.0 {
        return false;
    }
    let from = sub(origin, a);
    let over = cross(from, ab);
    let (u, v, t) = (dot(from, across) / volume, dot(dir, over) / volume, dot(ac, over) / volume);
    // A ray through an edge belongs to both triangles.
    let edge = -1e-5;
    u >= edge && v >= edge && u + v <= 1.0 - edge && (0.0..=length).contains(&t)
}

#[cfg(test)]
#[path = "slot_part_tests.rs"]
mod tests;
