//! Parallel Columnar Shape Keys / Blendshapes (`shapekeys.rs`).
//!
//! Stores a Basis pose plus any number of named relative delta keys (`dx, dy, dz`), supporting
//! per-key weights, `[min, max]` clamping, muting, optional vertex masking, and parallel evaluation.

use crate::dirty::DirtyTracker;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;

#[derive(Debug, Clone, PartialEq)]
pub struct ShapeKey {
    pub name: String,
    pub weight: f32,
    pub min_weight: f32,
    pub max_weight: f32,
    pub muted: bool,
    /// Relative per-vertex deltas from Basis (`dx, dy, dz`, length = `basis_px.len()`).
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShapeKeyStack {
    pub basis_px: Vec<f32>,
    pub basis_py: Vec<f32>,
    pub basis_pz: Vec<f32>,
    pub keys: Vec<ShapeKey>,
    /// The mesh as the stack last made or read it. What differs from it was changed on the mesh since, and no key
    /// holds it. None if that is not known, as in files from before it was saved.
    pub(crate) shown: Option<[Vec<f32>; 3]>,
}

impl ShapeKeyStack {
    pub fn is_active(&self) -> bool {
        !self.basis_px.is_empty()
    }

    pub fn capture_basis(&mut self, geom: &GeometryStore) {
        self.basis_px = geom.px.clone();
        self.basis_py = geom.py.clone();
        self.basis_pz = geom.pz.clone();
        self.note_shown(geom);
    }

    pub(crate) fn note_shown(&mut self, geom: &GeometryStore) {
        let here = [&geom.px, &geom.py, &geom.pz];
        match &mut self.shown {
            Some(shown) => shown.iter_mut().zip(here).for_each(|(kept, now)| kept.clone_from(now)),
            None => self.shown = Some(here.map(Vec::clone)),
        }
    }

    /// Adds what changed on the mesh since the stack last made it to the basis, so that every key goes with it.
    pub(crate) fn take_in_edits(&mut self, geom: &GeometryStore) {
        let count = geom.vertex_count();
        let Some(shown) = self.shown.as_ref().filter(|shown| shown[0].len() == count && self.basis_px.len() == count) else {
            return;
        };
        let basis = [&mut self.basis_px, &mut self.basis_py, &mut self.basis_pz];
        for ((basis, shown), now) in basis.into_iter().zip(shown).zip([&geom.px, &geom.py, &geom.pz]) {
            if shown != now {
                basis.iter_mut().zip(shown).zip(now).for_each(|((b, then), now)| *b += now - then);
            }
        }
        self.note_shown(geom);
    }

    /// Moves the basis, and turns and scales the keys, along with a mesh that was transformed as a whole.
    pub(crate) fn transform(&mut self, mat4: &[f32; 16]) {
        let apply = |x: &mut [f32], y: &mut [f32], z: &mut [f32], w: f32| {
            for ((x, y), z) in x.iter_mut().zip(y).zip(z) {
                let p = [*x, *y, *z];
                let row = |r: usize| mat4[r] * p[0] + mat4[4 + r] * p[1] + mat4[8 + r] * p[2] + mat4[12 + r] * w;
                (*x, *y, *z) = (row(0), row(1), row(2));
            }
        };
        apply(&mut self.basis_px, &mut self.basis_py, &mut self.basis_pz, 1.0);
        if let Some([x, y, z]) = &mut self.shown {
            apply(x, y, z, 1.0);
        }
        for key in &mut self.keys {
            apply(&mut key.dx, &mut key.dy, &mut key.dz, 0.0);
        }
    }

    /// Adds a new shape key recording the delta between `geom`'s current positions and Basis.
    pub fn add_key_from_current(&mut self, name: impl Into<String>, geom: &GeometryStore) -> usize {
        if self.basis_px.len() != geom.vertex_count() {
            self.capture_basis(geom);
        }
        let vc = geom.vertex_count();
        let mut dx = vec![0.0f32; vc];
        let mut dy = vec![0.0f32; vc];
        let mut dz = vec![0.0f32; vc];
        for v in 0..vc {
            dx[v] = geom.px[v] - self.basis_px[v];
            dy[v] = geom.py[v] - self.basis_py[v];
            dz[v] = geom.pz[v] - self.basis_pz[v];
        }
        self.note_shown(geom);
        let idx = self.keys.len();
        self.keys.push(ShapeKey {
            name: name.into(),
            weight: 0.0,
            min_weight: 0.0,
            max_weight: 1.0,
            muted: false,
            dx,
            dy,
            dz,
        });
        idx
    }

    pub fn set_weight(&mut self, idx: usize, weight: f32) -> bool {
        let Some(k) = self.keys.get_mut(idx) else {
            return false;
        };
        k.weight = weight.clamp(k.min_weight, k.max_weight);
        true
    }

    pub fn set_muted(&mut self, idx: usize, muted: bool) -> bool {
        let Some(k) = self.keys.get_mut(idx) else {
            return false;
        };
        k.muted = muted;
        true
    }

    pub fn remove_key(&mut self, idx: usize) -> bool {
        if idx >= self.keys.len() {
            return false;
        }
        self.keys.remove(idx);
        true
    }

    /// Resets `geom` to stored Basis positions without modifying key weights.
    pub fn reset_to_basis(&mut self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        let vc = self.basis_px.len();
        if vc == 0 || vc != geom.vertex_count() {
            return false;
        }
        geom.px.copy_from_slice(&self.basis_px);
        geom.py.copy_from_slice(&self.basis_py);
        geom.pz.copy_from_slice(&self.basis_pz);
        geom.recompute_normals_full();
        geom.recompute_aabb();
        self.note_shown(geom);
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
        true
    }

    /// Evaluates Basis + weighted sum of all unmuted Shape Keys in a single parallel pass directly into `geom`!
    /// What was sculpted or moved since, and is in no key, goes into the basis first.
    pub fn evaluate(&mut self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        let vc = self.basis_px.len();
        if vc == 0 || vc != geom.vertex_count() {
            return false;
        }
        self.take_in_edits(geom);
        let active: Vec<(usize, usize, usize, f32)> = self
            .keys
            .iter()
            .filter(|k| !k.muted && k.weight.abs() >= 1e-7 && k.dx.len() == vc && k.dy.len() == vc && k.dz.len() == vc)
            .map(|k| (k.dx.as_ptr() as usize, k.dy.as_ptr() as usize, k.dz.as_ptr() as usize, k.weight))
            .collect();
        if active.is_empty() {
            geom.px.copy_from_slice(&self.basis_px);
            geom.py.copy_from_slice(&self.basis_py);
            geom.pz.copy_from_slice(&self.basis_pz);
        } else {
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let bx = &self.basis_px;
            let by = &self.basis_py;
            let bz = &self.basis_pz;
            let active_ref = &active;
            parallel_for(vc, 8192, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                for v in beg..end {
                    let mut x = bx[v];
                    let mut y = by[v];
                    let mut z = bz[v];
                    for &(dx_p, dy_p, dz_p, w) in active_ref {
                        x += *(dx_p as *const f32).add(v) * w;
                        y += *(dy_p as *const f32).add(v) * w;
                        z += *(dz_p as *const f32).add(v) * w;
                    }
                    *px.add(v) = x;
                    *py.add(v) = y;
                    *pz.add(v) = z;
                }
            });
        }

        geom.recompute_normals_full();
        geom.recompute_aabb();
        self.note_shown(geom);
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
        true
    }

    /// Bakes the currently active blendshape mix into a brand-new Shape Key (`New Shape from Mix`).
    pub fn bake_mix_to_new_key(&mut self, name: impl Into<String>) -> Option<usize> {
        let vc = self.basis_px.len();
        if vc == 0 {
            return None;
        }
        let mut dx = vec![0.0f32; vc];
        let mut dy = vec![0.0f32; vc];
        let mut dz = vec![0.0f32; vc];
        for k in &self.keys {
            if k.muted || k.weight.abs() < 1e-7 || k.dx.len() != vc {
                continue;
            }
            let w = k.weight;
            for v in 0..vc {
                dx[v] += k.dx[v] * w;
                dy[v] += k.dy[v] * w;
                dz[v] += k.dz[v] * w;
            }
        }
        let idx = self.keys.len();
        self.keys.push(ShapeKey {
            name: name.into(),
            weight: 0.0,
            min_weight: 0.0,
            max_weight: 1.0,
            muted: false,
            dx,
            dy,
            dz,
        });
        Some(idx)
    }
}
