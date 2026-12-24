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
}

impl ShapeKeyStack {
    pub fn is_active(&self) -> bool {
        !self.basis_px.is_empty()
    }

    pub fn capture_basis(&mut self, geom: &GeometryStore) {
        self.basis_px = geom.px.clone();
        self.basis_py = geom.py.clone();
        self.basis_pz = geom.pz.clone();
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
    pub fn reset_to_basis(&self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        let vc = self.basis_px.len();
        if vc == 0 || vc != geom.vertex_count() {
            return false;
        }
        geom.px.copy_from_slice(&self.basis_px);
        geom.py.copy_from_slice(&self.basis_py);
        geom.pz.copy_from_slice(&self.basis_pz);
        geom.recompute_normals_full();
        geom.recompute_aabb();
        pbvh.invalidate();
        dirty.mark_all_dirty(vc as u32);
        true
    }

    /// Evaluates Basis + weighted sum of all unmuted Shape Keys in parallel directly into `geom`!
    pub fn evaluate(&self, geom: &mut GeometryStore, pbvh: &mut Pbvh, dirty: &mut DirtyTracker) -> bool {
        let vc = self.basis_px.len();
        if vc == 0 || vc != geom.vertex_count() {
            return false;
        }
        geom.px.copy_from_slice(&self.basis_px);
        geom.py.copy_from_slice(&self.basis_py);
        geom.pz.copy_from_slice(&self.basis_pz);

        for k in &self.keys {
            if k.muted || k.weight.abs() < 1e-7 || k.dx.len() != vc {
                continue;
            }
            let w = k.weight;
            let px_p = geom.px.as_mut_ptr() as usize;
            let py_p = geom.py.as_mut_ptr() as usize;
            let pz_p = geom.pz.as_mut_ptr() as usize;
            let dx_p = k.dx.as_ptr() as usize;
            let dy_p = k.dy.as_ptr() as usize;
            let dz_p = k.dz.as_ptr() as usize;
            parallel_for(vc, 8192, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                let dx = dx_p as *const f32;
                let dy = dy_p as *const f32;
                let dz = dz_p as *const f32;
                for v in beg..end {
                    *px.add(v) += *dx.add(v) * w;
                    *py.add(v) += *dy.add(v) * w;
                    *pz.add(v) += *dz.add(v) * w;
                }
            });
        }

        geom.recompute_normals_full();
        geom.recompute_aabb();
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
