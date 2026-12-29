//! The material slots whose faces are not shown where they are seen from behind, as an outline shell that lies inside out
//! around a model needs it.

use crate::attr::{AttrColumn, AttrDomain, AttributeStore, semantic};
use crate::geometry::GeometryStore;
use crate::pbvh::RayHit;
use crate::scene::Mesh;

/// Numbers of material slots. A mesh starts with none, so both sides of all its faces show.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HiddenBacks {
    /// In order.
    slots: Vec<u32>,
}

impl HiddenBacks {
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub fn contains(&self, slot: u32) -> bool {
        self.slots.binary_search(&slot).is_ok()
    }

    /// Returns whether this changed anything.
    pub fn set(&mut self, slot: u32, hidden: bool) -> bool {
        match (self.slots.binary_search(&slot), hidden) {
            (Err(at), true) => self.slots.insert(at, slot),
            (Ok(at), false) => {
                self.slots.remove(at);
            }
            _ => return false,
        }
        true
    }

    /// For a part of the mesh whose slots are those that `used` lists, in this order.
    pub(crate) fn only(&self, used: &[u32]) -> Self {
        (0u32..).zip(used).filter(|(_, slot)| self.contains(**slot)).map(|(new, _)| new).collect()
    }

    /// The first hit of a ray that shows there. `cast` finds the first of all from a point on, up to a distance.
    pub(crate) fn first_shown(
        &self,
        geom: &GeometryStore,
        attrs: &AttributeStore,
        origin: [f32; 3],
        dir: [f32; 3],
        t_max: f32,
        cast: impl Fn([f32; 3], f32) -> Option<RayHit>,
    ) -> Option<RayHit> {
        if self.is_empty() {
            return cast(origin, t_max);
        }
        let (mut from, mut last, mut step) = (0.0f32, None, 0.0f32);
        while from < t_max {
            let mut hit = cast([0, 1, 2].map(|k| origin[k] + dir[k] * from), t_max - from)?;
            if !self.contains(slot_of(attrs, hit.face_index)) || !from_behind(geom, hit.tri_index, dir) {
                hit.t += from;
                return Some(hit);
            }
            // Just behind the face. Rounding can find the same one again, and then it goes farther.
            step = if last == Some(hit.tri_index) { step * 2.0 } else { ((from + hit.t) * 1e-6).max(f32::MIN_POSITIVE) };
            last = Some(hit.tri_index);
            from += hit.t + step;
        }
        None
    }
}

impl Mesh {
    /// Whether no face shows its back, for files that say it of a whole object.
    pub(crate) fn hides_all_backs(&self) -> bool {
        let faces = &self.geom.tri_to_face;
        !self.hidden_backs.is_empty() && (0..self.geom.tri_count()).all(|t| self.hidden_backs.contains(slot_of(&self.attrs, faces.get(t).map_or(t as u32, |&f| f))))
    }
}

impl FromIterator<u32> for HiddenBacks {
    fn from_iter<I: IntoIterator<Item = u32>>(slots: I) -> Self {
        let mut slots: Vec<u32> = slots.into_iter().collect();
        slots.sort_unstable();
        slots.dedup();
        Self { slots }
    }
}

fn slot_of(attrs: &AttributeStore, face: u32) -> u32 {
    match attrs.columns.get(&(AttrDomain::Face, semantic::MATERIAL_SLOT.to_string())) {
        Some(AttrColumn::U32(slots)) => slots.get(face as usize).copied().unwrap_or(0),
        Some(AttrColumn::I32(slots)) => slots.get(face as usize).map_or(0, |&slot| slot.max(0) as u32),
        _ => 0,
    }
}

fn from_behind(geom: &GeometryStore, triangle: u32, dir: [f32; 3]) -> bool {
    let Some(corners) = geom.tri_indices.get(triangle as usize * 3..triangle as usize * 3 + 3) else { return false };
    let [a, b, c] = [0, 1, 2].map(|k| corners[k] as usize).map(|v| [geom.px[v], geom.py[v], geom.pz[v]]);
    let (u, v) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| c[k] - a[k]));
    let normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2] > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{MeshMode, Scene};
    use crate::strokes::PaintSurface;

    /// A square that faces +Z in slot 0, and one before it that faces away in slot 1.
    fn body_and_shell() -> Mesh {
        let square = |z: f32| [[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]];
        let points = [square(0.0), square(0.5)].concat();
        let mut mesh = Mesh::from_polygons("Body", &points, &[0, 4, 8], &[0, 1, 2, 3, 7, 6, 5, 4]);
        mesh.attrs.set_column(AttrDomain::Face, semantic::MATERIAL_SLOT, AttrColumn::U32(vec![0, 1]));
        mesh.material_names = vec!["Body".into(), "Outline".into()];
        mesh
    }

    #[test]
    fn a_ray_passes_through_hidden_backs() {
        let (above, below) = (([0.2, 0.3, 5.0], [0.0, 0.0, -1.0]), ([0.2, 0.3, -5.0], [0.0, 0.0, 1.0]));
        for mode in [MeshMode::Object, MeshMode::Sculpt] {
            let mut mesh = body_and_shell();
            mesh.mode = mode;
            mesh.ensure_pbvh(true);
            let depth = |(from, dir): ([f32; 3], [f32; 3]), mesh: &mut Mesh| mesh.raycast(from, dir, 20.0).map(|hit| (hit.t * 10.0).round() / 10.0);
            assert_eq!([depth(above, &mut mesh), depth(below, &mut mesh)], [Some(4.5), Some(5.0)]);
            assert!(mesh.hidden_backs.set(1, true) && !mesh.hidden_backs.set(1, true));
            assert_eq!([depth(above, &mut mesh), depth(below, &mut mesh)], [Some(5.0), Some(5.0)]);
            mesh.hidden_backs.set(0, true);
            assert_eq!([depth(above, &mut mesh), depth(below, &mut mesh)], [Some(5.0), Some(5.5)]);
        }
    }

    #[test]
    fn a_kept_stroke_passes_through_hidden_backs() {
        let mut mesh = body_and_shell();
        let depth = |mesh: &Mesh| PaintSurface::of(mesh).cast([0.2, 0.3, 5.0], [0.0, 0.0, -1.0]).map(|hit| hit.position[2]);
        assert_eq!(depth(&mesh), Some(0.5));
        mesh.hidden_backs.set(1, true);
        assert_eq!(depth(&mesh), Some(0.0));
        mesh.hidden_backs.set(0, true);
        assert_eq!(depth(&mesh), Some(0.0));
    }

    #[test]
    fn undo_and_copies_keep_what_is_hidden() {
        let mut mesh = body_and_shell();
        mesh.begin_edit();
        mesh.hidden_backs.set(1, true);
        assert!(mesh.end_edit());
        assert_eq!(mesh.clone().hidden_backs.slots(), [1]);
        assert_eq!(mesh.bare_copy().hidden_backs.slots(), [1]);
        assert!(mesh.undo());
        assert!(mesh.hidden_backs.is_empty());
        assert!(mesh.redo());
        assert_eq!(mesh.hidden_backs.slots(), [1]);
        mesh.begin_edit();
        mesh.hidden_backs.set(1, true);
        assert!(!mesh.end_edit(), "nothing changed");
    }

    #[test]
    fn a_project_keeps_what_is_hidden() {
        let mut mesh = body_and_shell();
        let plain = mesh.clone();
        mesh.hidden_backs.set(1, true);
        let bytes = crate::io_d3d::export_d3d(&[&plain, &mesh], &[]);
        let mut read = Scene::default();
        let (ids, _) = crate::io_d3d::import_d3d(&mut read, &bytes).unwrap();
        assert_eq!(ids.len(), 2);
        assert!(read.get(ids[0]).unwrap().hidden_backs.is_empty());
        assert_eq!(read.get(ids[1]).unwrap().hidden_backs.slots(), [1]);
    }

    #[test]
    fn a_part_keeps_those_of_its_slots() {
        let hidden: HiddenBacks = [4, 1, 4].into_iter().collect();
        assert_eq!(hidden.slots(), [1, 4]);
        assert_eq!(hidden.only(&[0, 4, 7]).slots(), [1]);
    }
}
