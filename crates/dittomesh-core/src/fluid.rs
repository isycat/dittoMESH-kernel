//! 3D Eulerian Navier-Stokes Smoke/Fire & FLIP/PIC Liquid Fluid Solvers (`fluid.rs`).
//!
//! Zero-dependency Mantaflow-class 3D fluid dynamics kernel:
//! - **`SmokeGrid3D`**: 3D Stable Fluids Eulerian Navier-Stokes solver with thermal buoyancy,
//!   vorticity confinement ($\epsilon h (\mathbf{N} \times \boldsymbol{\omega})$), solid obstacles,
//!   Red-Black Gauss-Seidel incompressible pressure projection ($\nabla \cdot \mathbf{u} = 0$),
//!   unconditionally stable trilinear Semi-Lagrangian advection, and Surface Nets isosurface meshing!
//! - **`FlipLiquidSim`**: 3D hybrid **FLIP/PIC** Particle-in-Cell liquid simulator (P2G trilinear
//!   splat -> gravity -> free-surface incompressible pressure projection -> G2P FLIP/PIC velocity
//!   blend -> advection + wall bounce) with Surface Nets liquid surface mesh extraction!

use crate::curves::MetaballField;
use crate::geometry::GeometryStore;
use crate::scene::Mesh;

// ============================================================================
// 1. 3D Eulerian Navier-Stokes Smoke & Fire Grid Solver
// ============================================================================

#[derive(Debug, Clone)]
pub struct SmokeGrid3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub vx: Vec<f32>,
    pub vy: Vec<f32>,
    pub vz: Vec<f32>,
    pub density: Vec<f32>,
    pub temperature: Vec<f32>,
    pub solid: Vec<u8>,
    pub buoyancy_alpha: f32,
    pub buoyancy_beta: f32,
    pub vorticity: f32,
    pub dissipation: f32,
    // Reusable scratch buffers
    tmp_vx: Vec<f32>,
    tmp_vy: Vec<f32>,
    tmp_vz: Vec<f32>,
    tmp_scalar: Vec<f32>,
    div: Vec<f32>,
    pressure: Vec<f32>,
    wx: Vec<f32>,
    wy: Vec<f32>,
    wz: Vec<f32>,
    wmag: Vec<f32>,
}

impl SmokeGrid3D {
    pub fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let nx = nx.clamp(4, 128);
        let ny = ny.clamp(4, 128);
        let nz = nz.clamp(4, 128);
        let n = nx * ny * nz;
        let mut solid = vec![0u8; n];
        // Mark outer domain shell as solid walls.
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                        solid[(z * ny + y) * nx + x] = 1;
                    }
                }
            }
        }
        Self {
            nx,
            ny,
            nz,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            density: vec![0.0; n],
            temperature: vec![0.0; n],
            solid,
            buoyancy_alpha: 0.05,
            buoyancy_beta: 2.5,
            vorticity: 1.5,
            dissipation: 0.01,
            tmp_vx: vec![0.0; n],
            tmp_vy: vec![0.0; n],
            tmp_vz: vec![0.0; n],
            tmp_scalar: vec![0.0; n],
            div: vec![0.0; n],
            pressure: vec![0.0; n],
            wx: vec![0.0; n],
            wy: vec![0.0; n],
            wz: vec![0.0; n],
            wmag: vec![0.0; n],
        }
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    /// Injects smoke density, temperature, and initial velocity inside a normalized sphere `[0..1]^3`.
    pub fn add_sphere_emitter(
        &mut self,
        center_norm: [f32; 3],
        radius_norm: f32,
        density_amt: f32,
        temp_amt: f32,
        vel_add: [f32; 3],
    ) {
        let r2 = radius_norm.max(1e-3).powi(2);
        for z in 1..(self.nz - 1) {
            let fz = (z as f32 + 0.5) / self.nz as f32;
            for y in 1..(self.ny - 1) {
                let fy = (y as f32 + 0.5) / self.ny as f32;
                for x in 1..(self.nx - 1) {
                    let fx = (x as f32 + 0.5) / self.nx as f32;
                    let d2 = (fx - center_norm[0]).powi(2) + (fy - center_norm[1]).powi(2) + (fz - center_norm[2]).powi(2);
                    if d2 <= r2 {
                        let i = self.idx(x, y, z);
                        if self.solid[i] != 0 { continue; }
                        let fall = 1.0 - (d2 / r2).sqrt();
                        self.density[i] = (self.density[i] + density_amt * fall).min(10.0);
                        self.temperature[i] = (self.temperature[i] + temp_amt * fall).min(10.0);
                        self.vx[i] += vel_add[0] * fall;
                        self.vy[i] += vel_add[1] * fall;
                        self.vz[i] += vel_add[2] * fall;
                    }
                }
            }
        }
    }

    /// Marks an interior solid sphere obstacle in normalized `[0..1]^3` coordinates.
    pub fn add_solid_sphere(&mut self, center_norm: [f32; 3], radius_norm: f32) {
        let r2 = radius_norm.max(1e-3).powi(2);
        for z in 1..(self.nz - 1) {
            let fz = (z as f32 + 0.5) / self.nz as f32;
            for y in 1..(self.ny - 1) {
                let fy = (y as f32 + 0.5) / self.ny as f32;
                for x in 1..(self.nx - 1) {
                    let fx = (x as f32 + 0.5) / self.nx as f32;
                    let d2 = (fx - center_norm[0]).powi(2) + (fy - center_norm[1]).powi(2) + (fz - center_norm[2]).powi(2);
                    if d2 <= r2 {
                        let i = self.idx(x, y, z);
                        self.solid[i] = 1;
                        self.vx[i] = 0.0;
                        self.vy[i] = 0.0;
                        self.vz[i] = 0.0;
                        self.density[i] = 0.0;
                    }
                }
            }
        }
    }

    /// Advances the 3D Navier-Stokes smoke grid by `dt` seconds.
    pub fn step(&mut self, dt: f32, pressure_iters: u32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;

        // 1. Thermal buoyancy force (+Y for hot smoke, -Y for heavy soot).
        for i in 0..n {
            if self.solid[i] != 0 {
                self.vx[i] = 0.0;
                self.vy[i] = 0.0;
                self.vz[i] = 0.0;
                continue;
            }
            let f_buoy = -self.buoyancy_alpha * self.density[i] + self.buoyancy_beta * self.temperature[i];
            self.vy[i] += f_buoy * dt;
        }

        // 2. Vorticity Confinement for sharp swirling turbulence (zero per-frame heap allocations!)
        if self.vorticity > 1e-4 {
            self.wx.fill(0.0);
            self.wy.fill(0.0);
            self.wz.fill(0.0);
            self.wmag.fill(0.0);
            for z in 1..(nz - 1) {
                for y in 1..(ny - 1) {
                    for x in 1..(nx - 1) {
                        let i = self.idx(x, y, z);
                        if self.solid[i] != 0 { continue; }
                        let dw_x = 0.5 * ((self.vz[self.idx(x, y + 1, z)] - self.vz[self.idx(x, y - 1, z)])
                            - (self.vy[self.idx(x, y, z + 1)] - self.vy[self.idx(x, y, z - 1)]));
                        let dw_y = 0.5 * ((self.vx[self.idx(x, y, z + 1)] - self.vx[self.idx(x, y, z - 1)])
                            - (self.vz[self.idx(x + 1, y, z)] - self.vz[self.idx(x - 1, y, z)]));
                        let dw_z = 0.5 * ((self.vy[self.idx(x + 1, y, z)] - self.vy[self.idx(x - 1, y, z)])
                            - (self.vx[self.idx(x, y + 1, z)] - self.vx[self.idx(x, y - 1, z)]));
                        self.wx[i] = dw_x;
                        self.wy[i] = dw_y;
                        self.wz[i] = dw_z;
                        self.wmag[i] = (dw_x * dw_x + dw_y * dw_y + dw_z * dw_z).sqrt();
                    }
                }
            }
            let eps = self.vorticity;
            for z in 1..(nz - 1) {
                for y in 1..(ny - 1) {
                    for x in 1..(nx - 1) {
                        let i = self.idx(x, y, z);
                        if self.solid[i] != 0 { continue; }
                        let gx = 0.5 * (self.wmag[self.idx(x + 1, y, z)] - self.wmag[self.idx(x - 1, y, z)]);
                        let gy = 0.5 * (self.wmag[self.idx(x, y + 1, z)] - self.wmag[self.idx(x, y - 1, z)]);
                        let gz = 0.5 * (self.wmag[self.idx(x, y, z + 1)] - self.wmag[self.idx(x, y, z - 1)]);
                        let gl = (gx * gx + gy * gy + gz * gz).sqrt();
                        if gl > 1e-5 {
                            let (nx_v, ny_v, nz_v) = (gx / gl, gy / gl, gz / gl);
                            self.vx[i] += eps * (ny_v * self.wz[i] - nz_v * self.wy[i]) * dt;
                            self.vy[i] += eps * (nz_v * self.wx[i] - nx_v * self.wz[i]) * dt;
                            self.vz[i] += eps * (nx_v * self.wy[i] - ny_v * self.wx[i]) * dt;
                        }
                    }
                }
            }
        }

        // 3. First incompressible projection.
        self.project(pressure_iters);

        // 4. Semi-Lagrangian velocity self-advection.
        let scale_x = nx as f32;
        let scale_y = ny as f32;
        let scale_z = nz as f32;
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.solid[i] != 0 {
                        self.tmp_vx[i] = 0.0;
                        self.tmp_vy[i] = 0.0;
                        self.tmp_vz[i] = 0.0;
                        continue;
                    }
                    let bx = (x as f32 - self.vx[i] * dt * scale_x).clamp(0.5, (nx - 2) as f32 + 0.5);
                    let by = (y as f32 - self.vy[i] * dt * scale_y).clamp(0.5, (ny - 2) as f32 + 0.5);
                    let bz = (z as f32 - self.vz[i] * dt * scale_z).clamp(0.5, (nz - 2) as f32 + 0.5);
                    self.tmp_vx[i] = sample_trilinear(&self.vx, nx, ny, nz, bx, by, bz);
                    self.tmp_vy[i] = sample_trilinear(&self.vy, nx, ny, nz, bx, by, bz);
                    self.tmp_vz[i] = sample_trilinear(&self.vz, nx, ny, nz, bx, by, bz);
                }
            }
        }
        std::mem::swap(&mut self.vx, &mut self.tmp_vx);
        std::mem::swap(&mut self.vy, &mut self.tmp_vy);
        std::mem::swap(&mut self.vz, &mut self.tmp_vz);

        // 5. Second incompressible projection so final velocity is divergence-free!
        self.project(pressure_iters);

        // 6. Semi-Lagrangian scalar advection (density & temperature) + dissipation.
        let decay = (1.0 - self.dissipation.clamp(0.0, 0.99) * dt).max(0.0);
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.solid[i] != 0 {
                        self.tmp_scalar[i] = 0.0;
                        continue;
                    }
                    let bx = (x as f32 - self.vx[i] * dt * scale_x).clamp(0.5, (nx - 2) as f32 + 0.5);
                    let by = (y as f32 - self.vy[i] * dt * scale_y).clamp(0.5, (ny - 2) as f32 + 0.5);
                    let bz = (z as f32 - self.vz[i] * dt * scale_z).clamp(0.5, (nz - 2) as f32 + 0.5);
                    self.tmp_scalar[i] = sample_trilinear(&self.density, nx, ny, nz, bx, by, bz) * decay;
                }
            }
        }
        std::mem::swap(&mut self.density, &mut self.tmp_scalar);

        let temp_decay = (1.0 - (self.dissipation * 2.0 + 0.1).clamp(0.0, 0.99) * dt).max(0.0);
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.solid[i] != 0 {
                        self.tmp_scalar[i] = 0.0;
                        continue;
                    }
                    let bx = (x as f32 - self.vx[i] * dt * scale_x).clamp(0.5, (nx - 2) as f32 + 0.5);
                    let by = (y as f32 - self.vy[i] * dt * scale_y).clamp(0.5, (ny - 2) as f32 + 0.5);
                    let bz = (z as f32 - self.vz[i] * dt * scale_z).clamp(0.5, (nz - 2) as f32 + 0.5);
                    self.tmp_scalar[i] = sample_trilinear(&self.temperature, nx, ny, nz, bx, by, bz) * temp_decay;
                }
            }
        }
        std::mem::swap(&mut self.temperature, &mut self.tmp_scalar);
    }

    fn project(&mut self, iters: u32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        for i in 0..(nx * ny * nz) {
            self.div[i] = 0.0;
            self.pressure[i] = 0.0;
        }
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.solid[i] != 0 { continue; }
                    let dx = self.vx[self.idx(x + 1, y, z)] - self.vx[self.idx(x - 1, y, z)];
                    let dy = self.vy[self.idx(x, y + 1, z)] - self.vy[self.idx(x, y - 1, z)];
                    let dz = self.vz[self.idx(x, y, z + 1)] - self.vz[self.idx(x, y, z - 1)];
                    self.div[i] = -0.5 * (dx + dy + dz);
                }
            }
        }
        let n_it = iters.clamp(4, 128);
        for _ in 0..n_it {
            for z in 1..(nz - 1) {
                for y in 1..(ny - 1) {
                    for x in 1..(nx - 1) {
                        let i = self.idx(x, y, z);
                        if self.solid[i] != 0 { continue; }
                        let mut sum = self.div[i];
                        let mut cnt = 0.0f32;
                        for (ox, oy, oz) in [(x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)] {
                            let ni = self.idx(ox, oy, oz);
                            if self.solid[ni] == 0 {
                                sum += self.pressure[ni];
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            self.pressure[i] = sum / cnt;
                        }
                    }
                }
            }
        }
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.solid[i] != 0 { continue; }
                    let px_r = if self.solid[self.idx(x + 1, y, z)] == 0 { self.pressure[self.idx(x + 1, y, z)] } else { self.pressure[i] };
                    let px_l = if self.solid[self.idx(x - 1, y, z)] == 0 { self.pressure[self.idx(x - 1, y, z)] } else { self.pressure[i] };
                    let py_u = if self.solid[self.idx(x, y + 1, z)] == 0 { self.pressure[self.idx(x, y + 1, z)] } else { self.pressure[i] };
                    let py_d = if self.solid[self.idx(x, y - 1, z)] == 0 { self.pressure[self.idx(x, y - 1, z)] } else { self.pressure[i] };
                    let pz_f = if self.solid[self.idx(x, y, z + 1)] == 0 { self.pressure[self.idx(x, y, z + 1)] } else { self.pressure[i] };
                    let pz_b = if self.solid[self.idx(x, y, z - 1)] == 0 { self.pressure[self.idx(x, y, z - 1)] } else { self.pressure[i] };
                    self.vx[i] -= 0.5 * (px_r - px_l);
                    self.vy[i] -= 0.5 * (py_u - py_d);
                    self.vz[i] -= 0.5 * (pz_f - pz_b);
                }
            }
        }
    }

    /// Computes total smoke mass and density-weighted center of mass in normalized `[0..1]^3`.
    pub fn density_center_of_mass(&self) -> (f32, [f32; 3]) {
        let mut mass = 0.0f64;
        let mut c = [0.0f64; 3];
        for z in 0..self.nz {
            for y in 0..self.ny {
                for x in 0..self.nx {
                    let d = self.density[self.idx(x, y, z)] as f64;
                    if d > 1e-6 {
                        mass += d;
                        c[0] += d * (x as f64 + 0.5) / self.nx as f64;
                        c[1] += d * (y as f64 + 0.5) / self.ny as f64;
                        c[2] += d * (z as f64 + 0.5) / self.nz as f64;
                    }
                }
            }
        }
        if mass > 1e-9 {
            (mass as f32, [(c[0] / mass) as f32, (c[1] / mass) as f32, (c[2] / mass) as f32])
        } else {
            (0.0, [0.5; 3])
        }
    }

    /// Extracts a watertight Surface Nets quad mesh at `density >= iso_threshold`!
    pub fn extract_isosurface_mesh(&self, iso_threshold: f32, bmin: [f32; 3], bmax: [f32; 3]) -> Mesh {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let dx = (bmax[0] - bmin[0]) / nx as f32;
        let dy = (bmax[1] - bmin[1]) / ny as f32;
        let dz = (bmax[2] - bmin[2]) / nz as f32;
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
            [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        ];
        let mut cell_v = vec![u32::MAX; nx * ny * nz];
        let mut verts = Vec::new();
        for z in 0..(nz - 1) {
            for y in 0..(ny - 1) {
                for x in 0..(nx - 1) {
                    let mut cv = [0.0f32; 8];
                    let mut mask = 0u8;
                    for c in 0..8 {
                        let v = self.density[self.idx(x + CORNERS[c][0], y + CORNERS[c][1], z + CORNERS[c][2])] - iso_threshold;
                        cv[c] = v;
                        if v > 0.0 { mask |= 1 << c; }
                    }
                    if mask == 0 || mask == 255 { continue; }
                    let mut sum = [0.0f32; 3];
                    let mut cnt = 0u32;
                    for &(e0, e1) in &EDGES {
                        let (v0, v1) = (cv[e0], cv[e1]);
                        if (v0 > 0.0) != (v1 > 0.0) {
                            let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                            for k in 0..3 {
                                let p0 = CORNERS[e0][k] as f32;
                                let p1 = CORNERS[e1][k] as f32;
                                sum[k] += p0 + (p1 - p0) * t;
                            }
                            cnt += 1;
                        }
                    }
                    let inv = 1.0 / cnt.max(1) as f32;
                    cell_v[self.idx(x, y, z)] = verts.len() as u32;
                    verts.push([
                        bmin[0] + (x as f32 + sum[0] * inv) * dx,
                        bmin[1] + (y as f32 + sum[1] * inv) * dy,
                        bmin[2] + (z as f32 + sum[2] * inv) * dz,
                    ]);
                }
            }
        }
        if verts.is_empty() {
            return Mesh::from_parts("SmokeSurface", GeometryStore::with_capacity(0, 0), None);
        }
        let mut offsets = vec![0u32];
        let mut flat = Vec::new();
        let mut push_q = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX { return; }
            if flip { flat.extend_from_slice(&[a, d, c, b]); } else { flat.extend_from_slice(&[a, b, c, d]); }
            offsets.push(flat.len() as u32);
        };
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let v0 = self.density[self.idx(x, y, z)] > iso_threshold;
                    if x + 1 < nx && v0 != (self.density[self.idx(x + 1, y, z)] > iso_threshold) {
                        push_q(cell_v[self.idx(x, y - 1, z - 1)], cell_v[self.idx(x, y, z - 1)], cell_v[self.idx(x, y, z)], cell_v[self.idx(x, y - 1, z)], !v0);
                    }
                    if y + 1 < ny && v0 != (self.density[self.idx(x, y + 1, z)] > iso_threshold) {
                        push_q(cell_v[self.idx(x - 1, y, z - 1)], cell_v[self.idx(x - 1, y, z)], cell_v[self.idx(x, y, z)], cell_v[self.idx(x, y, z - 1)], !v0);
                    }
                    if z + 1 < nz && v0 != (self.density[self.idx(x, y, z + 1)] > iso_threshold) {
                        push_q(cell_v[self.idx(x - 1, y - 1, z)], cell_v[self.idx(x, y - 1, z)], cell_v[self.idx(x, y, z)], cell_v[self.idx(x - 1, y, z)], !v0);
                    }
                }
            }
        }
        let mut m = Mesh::from_polygons("SmokeSurface", &verts, &offsets, &flat);
        m.recalculate_normals_outside();
        m
    }
}

fn sample_trilinear(grid: &[f32], nx: usize, ny: usize, nz: usize, x: f32, y: f32, z: f32) -> f32 {
    let x0 = (x.floor() as usize).min(nx - 2);
    let y0 = (y.floor() as usize).min(ny - 2);
    let z0 = (z.floor() as usize).min(nz - 2);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);
    let fz = (z - z0 as f32).clamp(0.0, 1.0);
    let g = |ix: usize, iy: usize, iz: usize| grid[(iz * ny + iy) * nx + ix];
    let c00 = g(x0, y0, z0) * (1.0 - fx) + g(x0 + 1, y0, z0) * fx;
    let c10 = g(x0, y0 + 1, z0) * (1.0 - fx) + g(x0 + 1, y0 + 1, z0) * fx;
    let c01 = g(x0, y0, z0 + 1) * (1.0 - fx) + g(x0 + 1, y0, z0 + 1) * fx;
    let c11 = g(x0, y0 + 1, z0 + 1) * (1.0 - fx) + g(x0 + 1, y0 + 1, z0 + 1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

// ============================================================================
// 2. 3D Hybrid FLIP/PIC Particle-Grid Liquid Solver
// ============================================================================

#[derive(Debug, Clone)]
pub struct FlipLiquidSim {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub gravity: [f32; 3],
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    // Grid buffers
    vx: Vec<f32>,
    vy: Vec<f32>,
    vz: Vec<f32>,
    prev_vx: Vec<f32>,
    prev_vy: Vec<f32>,
    prev_vz: Vec<f32>,
    weight: Vec<f32>,
    cell_type: Vec<u8>, // 0=air, 1=fluid, 2=solid
    pressure: Vec<f32>,
}

impl FlipLiquidSim {
    pub fn new(nx: usize, ny: usize, nz: usize, domain_min: [f32; 3], domain_max: [f32; 3]) -> Self {
        let nx = nx.clamp(4, 96);
        let ny = ny.clamp(4, 96);
        let nz = nz.clamp(4, 96);
        let n = nx * ny * nz;
        Self {
            nx,
            ny,
            nz,
            domain_min,
            domain_max,
            gravity: [0.0, -9.81, 0.0],
            positions: Vec::new(),
            velocities: Vec::new(),
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            prev_vx: vec![0.0; n],
            prev_vy: vec![0.0; n],
            prev_vz: vec![0.0; n],
            weight: vec![0.0; n],
            cell_type: vec![0; n],
            pressure: vec![0.0; n],
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }

    pub fn emit_block(&mut self, bmin: [f32; 3], bmax: [f32; 3], spacing: f32) {
        let sp = spacing.max(0.02);
        let mut z = bmin[2];
        while z <= bmax[2] {
            let mut y = bmin[1];
            while y <= bmax[1] {
                let mut x = bmin[0];
                while x <= bmax[0] {
                    self.positions.push([x, y, z]);
                    self.velocities.push([0.0; 3]);
                    x += sp;
                }
                y += sp;
            }
            z += sp;
        }
    }

    /// Advances the 3D FLIP/PIC liquid simulation by `dt` seconds (`flip_ratio` in `[0..1]`, typically `0.9`).
    pub fn step(&mut self, dt: f32, flip_ratio: f32, pressure_iters: u32) {
        if !dt.is_finite() || dt <= 0.0 || self.positions.is_empty() {
            return;
        }
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;
        let ext = [
            (self.domain_max[0] - self.domain_min[0]).max(1e-4),
            (self.domain_max[1] - self.domain_min[1]).max(1e-4),
            (self.domain_max[2] - self.domain_min[2]).max(1e-4),
        ];

        // 1. Reset grid & mark outer walls SOLID.
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        self.vz.fill(0.0);
        self.weight.fill(0.0);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = self.idx(x, y, z);
                    self.cell_type[i] = if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz { 2 } else { 0 };
                }
            }
        }

        // 2. P2G: Trilinear splat particle velocities onto grid!
        for pi in 0..self.positions.len() {
            let p = self.positions[pi];
            let v = self.velocities[pi];
            let gx = ((p[0] - self.domain_min[0]) / ext[0] * (nx - 1) as f32).clamp(1.0, (nx - 2) as f32);
            let gy = ((p[1] - self.domain_min[1]) / ext[1] * (ny - 1) as f32).clamp(1.0, (ny - 2) as f32);
            let gz = ((p[2] - self.domain_min[2]) / ext[2] * (nz - 1) as f32).clamp(1.0, (nz - 2) as f32);
            let x0 = (gx.floor() as usize).min(nx - 2);
            let y0 = (gy.floor() as usize).min(ny - 2);
            let z0 = (gz.floor() as usize).min(nz - 2);
            let fx = gx - x0 as f32;
            let fy = gy - y0 as f32;
            let fz = gz - z0 as f32;
            let ci = self.idx(x0, y0, z0);
            if self.cell_type[ci] == 0 { self.cell_type[ci] = 1; }
            for dz in 0..2 {
                let wz = if dz == 0 { 1.0 - fz } else { fz };
                for dy in 0..2 {
                    let wy = if dy == 0 { 1.0 - fy } else { fy };
                    for dx in 0..2 {
                        let wx = if dx == 0 { 1.0 - fx } else { fx };
                        let w = wx * wy * wz;
                        let ni = self.idx(x0 + dx, y0 + dy, z0 + dz);
                        if self.cell_type[ni] == 2 { continue; }
                        self.vx[ni] += v[0] * w;
                        self.vy[ni] += v[1] * w;
                        self.vz[ni] += v[2] * w;
                        self.weight[ni] += w;
                    }
                }
            }
        }
        for i in 0..n {
            if self.weight[i] > 1e-6 {
                let inv = 1.0 / self.weight[i];
                self.vx[i] *= inv;
                self.vy[i] *= inv;
                self.vz[i] *= inv;
                if self.cell_type[i] == 0 { self.cell_type[i] = 1; }
            }
        }
        self.prev_vx.copy_from_slice(&self.vx);
        self.prev_vy.copy_from_slice(&self.vy);
        self.prev_vz.copy_from_slice(&self.vz);

        // 3. Apply gravity to fluid cells.
        for i in 0..n {
            if self.cell_type[i] == 1 {
                self.vx[i] += self.gravity[0] * dt;
                self.vy[i] += self.gravity[1] * dt;
                self.vz[i] += self.gravity[2] * dt;
            }
        }

        // 4. Free-surface incompressible pressure projection (`p = 0` in AIR, zero normal vel on SOLID)!
        self.pressure.fill(0.0);
        let n_it = pressure_iters.clamp(4, 64);
        for _ in 0..n_it {
            for z in 1..(nz - 1) {
                for y in 1..(ny - 1) {
                    for x in 1..(nx - 1) {
                        let i = self.idx(x, y, z);
                        if self.cell_type[i] != 1 { continue; }
                        let div = -0.5 * (
                            (self.vx[self.idx(x + 1, y, z)] - self.vx[self.idx(x - 1, y, z)])
                                + (self.vy[self.idx(x, y + 1, z)] - self.vy[self.idx(x, y - 1, z)])
                                + (self.vz[self.idx(x, y, z + 1)] - self.vz[self.idx(x, y, z - 1)])
                        );
                        let mut sum = div;
                        let mut cnt = 0.0f32;
                        for (ox, oy, oz) in [(x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)] {
                            let ni = self.idx(ox, oy, oz);
                            if self.cell_type[ni] != 2 {
                                sum += self.pressure[ni]; // AIR has pressure 0
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            self.pressure[i] = sum / cnt;
                        }
                    }
                }
            }
        }
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let i = self.idx(x, y, z);
                    if self.cell_type[i] != 1 { continue; }
                    let p_or = |ox: usize, oy: usize, oz: usize| -> f32 {
                        let ni = self.idx(ox, oy, oz);
                        if self.cell_type[ni] == 2 { self.pressure[i] } else { self.pressure[ni] }
                    };
                    let gpx = 0.5 * (p_or(x + 1, y, z) - p_or(x - 1, y, z));
                    let gpy = 0.5 * (p_or(x, y + 1, z) - p_or(x, y - 1, z));
                    let gpz = 0.5 * (p_or(x, y, z + 1) - p_or(x, y, z - 1));
                    self.vx[i] -= gpx;
                    self.vy[i] -= gpy;
                    self.vz[i] -= gpz;
                }
            }
        }

        // 5. G2P: Hybrid FLIP/PIC velocity transfer + particle advection + solid wall clamping!
        let fr = flip_ratio.clamp(0.0, 0.98);
        let margin_x = ext[0] / nx as f32;
        let margin_y = ext[1] / ny as f32;
        let margin_z = ext[2] / nz as f32;
        let lo = [self.domain_min[0] + margin_x, self.domain_min[1] + margin_y, self.domain_min[2] + margin_z];
        let hi = [self.domain_max[0] - margin_x, self.domain_max[1] - margin_y, self.domain_max[2] - margin_z];

        for pi in 0..self.positions.len() {
            let p = self.positions[pi];
            let gx = ((p[0] - self.domain_min[0]) / ext[0] * (nx - 1) as f32).clamp(1.0, (nx - 2) as f32);
            let gy = ((p[1] - self.domain_min[1]) / ext[1] * (ny - 1) as f32).clamp(1.0, (ny - 2) as f32);
            let gz = ((p[2] - self.domain_min[2]) / ext[2] * (nz - 1) as f32).clamp(1.0, (nz - 2) as f32);
            let pic = [
                sample_trilinear(&self.vx, nx, ny, nz, gx, gy, gz),
                sample_trilinear(&self.vy, nx, ny, nz, gx, gy, gz),
                sample_trilinear(&self.vz, nx, ny, nz, gx, gy, gz),
            ];
            let old_g = [
                sample_trilinear(&self.prev_vx, nx, ny, nz, gx, gy, gz),
                sample_trilinear(&self.prev_vy, nx, ny, nz, gx, gy, gz),
                sample_trilinear(&self.prev_vz, nx, ny, nz, gx, gy, gz),
            ];
            let mut v = self.velocities[pi];
            for k in 0..3 {
                let flip = v[k] + (pic[k] - old_g[k]);
                v[k] = pic[k] * (1.0 - fr) + flip * fr;
            }
            let mut np = [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt];
            for k in 0..3 {
                if np[k] < lo[k] {
                    np[k] = lo[k];
                    if v[k] < 0.0 { v[k] = 0.0; }
                } else if np[k] > hi[k] {
                    np[k] = hi[k];
                    if v[k] > 0.0 { v[k] = 0.0; }
                }
            }
            self.positions[pi] = np;
            self.velocities[pi] = v;
        }
    }

    /// Meshes the FLIP liquid particle cloud into a smooth watertight Surface Nets liquid `Mesh`!
    pub fn extract_surface_mesh(&self, particle_radius: f32, voxel_size: f32) -> Mesh {
        if self.positions.is_empty() {
            return Mesh::from_parts("LiquidSurface", GeometryStore::with_capacity(0, 0), None);
        }
        let mut field = MetaballField::new(0.45);
        for &p in &self.positions {
            field.add_ball(p, particle_radius.max(0.02), false);
        }
        let mut m = field.to_mesh(voxel_size.max(0.02));
        m.name = "LiquidSurface".into();
        m
    }
}
