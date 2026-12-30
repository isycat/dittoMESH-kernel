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
use crate::pool::parallel_for;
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
        let r = radius_norm.max(1e-3);
        let r2 = r * r;
        let inv_r2 = 1.0 / r2;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let inv_nx = 1.0 / nx as f32;
        let inv_ny = 1.0 / ny as f32;
        let inv_nz = 1.0 / nz as f32;
        let x0 = (((center_norm[0] - r) * nx as f32).floor() as isize - 1).clamp(1, (nx - 2) as isize) as usize;
        let x1 = (((center_norm[0] + r) * nx as f32).ceil() as isize + 1).clamp(1, (nx - 2) as isize) as usize;
        let y0 = (((center_norm[1] - r) * ny as f32).floor() as isize - 1).clamp(1, (ny - 2) as isize) as usize;
        let y1 = (((center_norm[1] + r) * ny as f32).ceil() as isize + 1).clamp(1, (ny - 2) as isize) as usize;
        let z0 = (((center_norm[2] - r) * nz as f32).floor() as isize - 1).clamp(1, (nz - 2) as isize) as usize;
        let z1 = (((center_norm[2] + r) * nz as f32).ceil() as isize + 1).clamp(1, (nz - 2) as isize) as usize;
        let slice_len = nx * ny;
        for z in z0..=z1 {
            let dz = (z as f32 + 0.5) * inv_nz - center_norm[2];
            let dz2 = dz * dz;
            if dz2 > r2 { continue; }
            let z_base = z * slice_len;
            for y in y0..=y1 {
                let dy = (y as f32 + 0.5) * inv_ny - center_norm[1];
                let dyz2 = dy * dy + dz2;
                if dyz2 > r2 { continue; }
                let row = z_base + y * nx;
                for x in x0..=x1 {
                    let dx = (x as f32 + 0.5) * inv_nx - center_norm[0];
                    let d2 = dx * dx + dyz2;
                    if d2 <= r2 {
                        let i = row + x;
                        if self.solid[i] != 0 { continue; }
                        let fall = 1.0 - (d2 * inv_r2).sqrt();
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
        let r = radius_norm.max(1e-3);
        let r2 = r * r;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let inv_nx = 1.0 / nx as f32;
        let inv_ny = 1.0 / ny as f32;
        let inv_nz = 1.0 / nz as f32;
        let x0 = (((center_norm[0] - r) * nx as f32).floor() as isize - 1).clamp(1, (nx - 2) as isize) as usize;
        let x1 = (((center_norm[0] + r) * nx as f32).ceil() as isize + 1).clamp(1, (nx - 2) as isize) as usize;
        let y0 = (((center_norm[1] - r) * ny as f32).floor() as isize - 1).clamp(1, (ny - 2) as isize) as usize;
        let y1 = (((center_norm[1] + r) * ny as f32).ceil() as isize + 1).clamp(1, (ny - 2) as isize) as usize;
        let z0 = (((center_norm[2] - r) * nz as f32).floor() as isize - 1).clamp(1, (nz - 2) as isize) as usize;
        let z1 = (((center_norm[2] + r) * nz as f32).ceil() as isize + 1).clamp(1, (nz - 2) as isize) as usize;
        let slice_len = nx * ny;
        for z in z0..=z1 {
            let dz = (z as f32 + 0.5) * inv_nz - center_norm[2];
            let dz2 = dz * dz;
            if dz2 > r2 { continue; }
            let z_base = z * slice_len;
            for y in y0..=y1 {
                let dy = (y as f32 + 0.5) * inv_ny - center_norm[1];
                let dyz2 = dy * dy + dz2;
                if dyz2 > r2 { continue; }
                let row = z_base + y * nx;
                for x in x0..=x1 {
                    let dx = (x as f32 + 0.5) * inv_nx - center_norm[0];
                    if dx * dx + dyz2 <= r2 {
                        let i = row + x;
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
        let slice_len = nx * ny;

        // 1. Thermal buoyancy force (+Y for hot smoke, -Y for heavy soot), parallel over Z slabs.
        {
            let alpha = self.buoyancy_alpha;
            let beta = self.buoyancy_beta;
            let solid = &self.solid;
            let density = &self.density;
            let temperature = &self.temperature;
            let vx_addr = self.vx.as_mut_ptr() as usize;
            let vy_addr = self.vy.as_mut_ptr() as usize;
            let vz_addr = self.vz.as_mut_ptr() as usize;
            parallel_for(nz, 2, |zs, ze| {
                let start = zs * slice_len;
                let len = (ze - zs) * slice_len;
                let vx = unsafe { std::slice::from_raw_parts_mut((vx_addr as *mut f32).add(start), len) };
                let vy = unsafe { std::slice::from_raw_parts_mut((vy_addr as *mut f32).add(start), len) };
                let vz = unsafe { std::slice::from_raw_parts_mut((vz_addr as *mut f32).add(start), len) };
                for local in 0..len {
                    let i = start + local;
                    if solid[i] != 0 {
                        vx[local] = 0.0;
                        vy[local] = 0.0;
                        vz[local] = 0.0;
                    } else {
                        let f_buoy = -alpha * density[i] + beta * temperature[i];
                        vy[local] += f_buoy * dt;
                    }
                }
            });
        }

        // 2. Vorticity Confinement for sharp swirling turbulence (zero per-frame heap allocations!)
        if self.vorticity > 1e-4 {
            let inner_z = nz - 2;
            {
                let solid = &self.solid;
                let vx = &self.vx;
                let vy = &self.vy;
                let vz = &self.vz;
                let wx_addr = self.wx.as_mut_ptr() as usize;
                let wy_addr = self.wy.as_mut_ptr() as usize;
                let wz_addr = self.wz.as_mut_ptr() as usize;
                let wmag_addr = self.wmag.as_mut_ptr() as usize;
                parallel_for(inner_z, 2, |zs, ze| {
                    for z in (zs + 1)..(ze + 1) {
                        let base = z * slice_len;
                        let wx = unsafe { std::slice::from_raw_parts_mut((wx_addr as *mut f32).add(base), slice_len) };
                        let wy = unsafe { std::slice::from_raw_parts_mut((wy_addr as *mut f32).add(base), slice_len) };
                        let wz = unsafe { std::slice::from_raw_parts_mut((wz_addr as *mut f32).add(base), slice_len) };
                        let wmag = unsafe { std::slice::from_raw_parts_mut((wmag_addr as *mut f32).add(base), slice_len) };
                        for y in 1..(ny - 1) {
                            let row = y * nx;
                            for x in 1..(nx - 1) {
                                let local = row + x;
                                let i = base + local;
                                if solid[i] != 0 {
                                    wx[local] = 0.0;
                                    wy[local] = 0.0;
                                    wz[local] = 0.0;
                                    wmag[local] = 0.0;
                                    continue;
                                }
                                let dw_x = 0.5 * ((vz[i + nx] - vz[i - nx])
                                    - (vy[i + slice_len] - vy[i - slice_len]));
                                let dw_y = 0.5 * ((vx[i + slice_len] - vx[i - slice_len])
                                    - (vz[i + 1] - vz[i - 1]));
                                let dw_z = 0.5 * ((vy[i + 1] - vy[i - 1])
                                    - (vx[i + nx] - vx[i - nx]));
                                wx[local] = dw_x;
                                wy[local] = dw_y;
                                wz[local] = dw_z;
                                wmag[local] = (dw_x * dw_x + dw_y * dw_y + dw_z * dw_z).sqrt();
                            }
                        }
                    }
                });
            }
            let eps = self.vorticity;
            {
                let solid = &self.solid;
                let wx = &self.wx;
                let wy = &self.wy;
                let wz = &self.wz;
                let wmag = &self.wmag;
                let vx_addr = self.vx.as_mut_ptr() as usize;
                let vy_addr = self.vy.as_mut_ptr() as usize;
                let vz_addr = self.vz.as_mut_ptr() as usize;
                let eps_dt = eps * dt;
                parallel_for(inner_z, 2, |zs, ze| {
                    for z in (zs + 1)..(ze + 1) {
                        let base = z * slice_len;
                        let vx = unsafe { std::slice::from_raw_parts_mut((vx_addr as *mut f32).add(base), slice_len) };
                        let vy = unsafe { std::slice::from_raw_parts_mut((vy_addr as *mut f32).add(base), slice_len) };
                        let vz = unsafe { std::slice::from_raw_parts_mut((vz_addr as *mut f32).add(base), slice_len) };
                        for y in 1..(ny - 1) {
                            let row = y * nx;
                            for x in 1..(nx - 1) {
                                let i = base + row + x;
                                if solid[i] != 0 { continue; }
                                let gx = 0.5 * (wmag[i + 1] - wmag[i - 1]);
                                let gy = 0.5 * (wmag[i + nx] - wmag[i - nx]);
                                let gz = 0.5 * (wmag[i + slice_len] - wmag[i - slice_len]);
                                let gl = (gx * gx + gy * gy + gz * gz).sqrt();
                                if gl > 1e-5 {
                                    let inv_gl = 1.0 / gl;
                                    let (nx_v, ny_v, nz_v) = (gx * inv_gl, gy * inv_gl, gz * inv_gl);
                                    let local = row + x;
                                    vx[local] += eps_dt * (ny_v * wz[i] - nz_v * wy[i]);
                                    vy[local] += eps_dt * (nz_v * wx[i] - nx_v * wz[i]);
                                    vz[local] += eps_dt * (nx_v * wy[i] - ny_v * wx[i]);
                                }
                            }
                        }
                    }
                });
            }
        }

        // 3. First incompressible projection.
        self.project(pressure_iters);

        // 4. Semi-Lagrangian velocity self-advection (parallel over Z slabs).
        let dt_sx = dt * nx as f32;
        let dt_sy = dt * ny as f32;
        let dt_sz = dt * nz as f32;
        let max_bx = (nx - 2) as f32 + 0.5;
        let max_by = (ny - 2) as f32 + 0.5;
        let max_bz = (nz - 2) as f32 + 0.5;
        let inner_z = nz - 2;
        {
            let solid = &self.solid;
            let vx = &self.vx;
            let vy = &self.vy;
            let vz = &self.vz;
            let tmp_vx_addr = self.tmp_vx.as_mut_ptr() as usize;
            let tmp_vy_addr = self.tmp_vy.as_mut_ptr() as usize;
            let tmp_vz_addr = self.tmp_vz.as_mut_ptr() as usize;
            parallel_for(inner_z, 2, |zs, ze| {
                for z in (zs + 1)..(ze + 1) {
                    let base = z * slice_len;
                    let tvx = unsafe { std::slice::from_raw_parts_mut((tmp_vx_addr as *mut f32).add(base), slice_len) };
                    let tvy = unsafe { std::slice::from_raw_parts_mut((tmp_vy_addr as *mut f32).add(base), slice_len) };
                    let tvz = unsafe { std::slice::from_raw_parts_mut((tmp_vz_addr as *mut f32).add(base), slice_len) };
                    for y in 1..(ny - 1) {
                        let row = y * nx;
                        for x in 1..(nx - 1) {
                            let local = row + x;
                            let i = base + local;
                            if solid[i] != 0 {
                                tvx[local] = 0.0;
                                tvy[local] = 0.0;
                                tvz[local] = 0.0;
                                continue;
                            }
                            let bx = (x as f32 - vx[i] * dt_sx).clamp(0.5, max_bx);
                            let by = (y as f32 - vy[i] * dt_sy).clamp(0.5, max_by);
                            let bz = (z as f32 - vz[i] * dt_sz).clamp(0.5, max_bz);
                            let smp = TrilinearSample::new(nx, ny, nz, slice_len, bx, by, bz);
                            tvx[local] = smp.sample(vx);
                            tvy[local] = smp.sample(vy);
                            tvz[local] = smp.sample(vz);
                        }
                    }
                }
            });
        }
        std::mem::swap(&mut self.vx, &mut self.tmp_vx);
        std::mem::swap(&mut self.vy, &mut self.tmp_vy);
        std::mem::swap(&mut self.vz, &mut self.tmp_vz);

        // 5. Second incompressible projection so final velocity is divergence-free!
        self.project(pressure_iters);

        // 6. Fused Semi-Lagrangian scalar advection (density & temperature) + dissipation (1 pass, shared trilinear).
        let decay = (1.0 - self.dissipation.clamp(0.0, 0.99) * dt).max(0.0);
        let temp_decay = (1.0 - (self.dissipation * 2.0 + 0.1).clamp(0.0, 0.99) * dt).max(0.0);
        {
            let solid = &self.solid;
            let vx = &self.vx;
            let vy = &self.vy;
            let vz = &self.vz;
            let density = &self.density;
            let temperature = &self.temperature;
            let dst_d_addr = self.tmp_scalar.as_mut_ptr() as usize;
            let dst_t_addr = self.tmp_vx.as_mut_ptr() as usize;
            parallel_for(inner_z, 2, |zs, ze| {
                for z in (zs + 1)..(ze + 1) {
                    let base = z * slice_len;
                    let dst_d = unsafe { std::slice::from_raw_parts_mut((dst_d_addr as *mut f32).add(base), slice_len) };
                    let dst_t = unsafe { std::slice::from_raw_parts_mut((dst_t_addr as *mut f32).add(base), slice_len) };
                    for y in 1..(ny - 1) {
                        let row = y * nx;
                        for x in 1..(nx - 1) {
                            let local = row + x;
                            let i = base + local;
                            if solid[i] != 0 {
                                dst_d[local] = 0.0;
                                dst_t[local] = 0.0;
                                continue;
                            }
                            let bx = (x as f32 - vx[i] * dt_sx).clamp(0.5, max_bx);
                            let by = (y as f32 - vy[i] * dt_sy).clamp(0.5, max_by);
                            let bz = (z as f32 - vz[i] * dt_sz).clamp(0.5, max_bz);
                            let smp = TrilinearSample::new(nx, ny, nz, slice_len, bx, by, bz);
                            dst_d[local] = smp.sample(density) * decay;
                            dst_t[local] = smp.sample(temperature) * temp_decay;
                        }
                    }
                }
            });
        }
        std::mem::swap(&mut self.density, &mut self.tmp_scalar);
        std::mem::swap(&mut self.temperature, &mut self.tmp_vx);
    }

    fn project(&mut self, iters: u32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slice_len = nx * ny;
        let inner_z = nz - 2;
        {
            let solid = &self.solid;
            let vx = &self.vx;
            let vy = &self.vy;
            let vz = &self.vz;
            let div_addr = self.div.as_mut_ptr() as usize;
            let p_addr = self.pressure.as_mut_ptr() as usize;
            parallel_for(inner_z, 2, |zs, ze| {
                for z in (zs + 1)..(ze + 1) {
                    let base = z * slice_len;
                    let div_slab = unsafe { std::slice::from_raw_parts_mut((div_addr as *mut f32).add(base), slice_len) };
                    let p_slab = unsafe { std::slice::from_raw_parts_mut((p_addr as *mut f32).add(base), slice_len) };
                    for y in 1..(ny - 1) {
                        let row = y * nx;
                        for x in 1..(nx - 1) {
                            let local = row + x;
                            let i = base + local;
                            p_slab[local] = 0.0;
                            if solid[i] != 0 {
                                div_slab[local] = 0.0;
                                continue;
                            }
                            let dx = vx[i + 1] - vx[i - 1];
                            let dy = vy[i + nx] - vy[i - nx];
                            let dz = vz[i + slice_len] - vz[i - slice_len];
                            div_slab[local] = -0.5 * (dx + dy + dz);
                        }
                    }
                }
            });
        }

        // Parallel Red-Black Gauss-Seidel: cells of one parity depend strictly on opposite-parity neighbors.
        const INV_CNT: [f32; 7] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 1.0 / 6.0];
        let n_it = iters.clamp(4, 128);
        let solid = &self.solid;
        let div = &self.div;
        let p_addr = self.pressure.as_mut_ptr() as usize;
        for _ in 0..n_it {
            for parity in 0..2usize {
                parallel_for(inner_z, 2, |zs, ze| {
                    let p_ptr = p_addr as *mut f32;
                    for z in (zs + 1)..(ze + 1) {
                        let base = z * slice_len;
                        for y in 1..(ny - 1) {
                            let row = base + y * nx;
                            let mut x = 1 + (((1 + y + z) ^ parity) & 1);
                            while x < nx - 1 {
                                let i = row + x;
                                if solid[i] == 0 {
                                    let m0 = u8::from(solid[i + 1] == 0);
                                    let m1 = u8::from(solid[i - 1] == 0);
                                    let m2 = u8::from(solid[i + nx] == 0);
                                    let m3 = u8::from(solid[i - nx] == 0);
                                    let m4 = u8::from(solid[i + slice_len] == 0);
                                    let m5 = u8::from(solid[i - slice_len] == 0);
                                    let cnt = (m0 + m1 + m2 + m3 + m4 + m5) as usize;
                                    if cnt > 0 {
                                        let sum = div[i]
                                            + f32::from(m0) * unsafe { *p_ptr.add(i + 1) }
                                            + f32::from(m1) * unsafe { *p_ptr.add(i - 1) }
                                            + f32::from(m2) * unsafe { *p_ptr.add(i + nx) }
                                            + f32::from(m3) * unsafe { *p_ptr.add(i - nx) }
                                            + f32::from(m4) * unsafe { *p_ptr.add(i + slice_len) }
                                            + f32::from(m5) * unsafe { *p_ptr.add(i - slice_len) };
                                        unsafe { *p_ptr.add(i) = sum * INV_CNT[cnt]; }
                                    }
                                }
                                x += 2;
                            }
                        }
                    }
                });
            }
        }

        let pressure = &self.pressure;
        let vx_addr = self.vx.as_mut_ptr() as usize;
        let vy_addr = self.vy.as_mut_ptr() as usize;
        let vz_addr = self.vz.as_mut_ptr() as usize;
        parallel_for(inner_z, 2, |zs, ze| {
            for z in (zs + 1)..(ze + 1) {
                let base = z * slice_len;
                let vx = unsafe { std::slice::from_raw_parts_mut((vx_addr as *mut f32).add(base), slice_len) };
                let vy = unsafe { std::slice::from_raw_parts_mut((vy_addr as *mut f32).add(base), slice_len) };
                let vz = unsafe { std::slice::from_raw_parts_mut((vz_addr as *mut f32).add(base), slice_len) };
                for y in 1..(ny - 1) {
                    let row = y * nx;
                    for x in 1..(nx - 1) {
                        let local = row + x;
                        let i = base + local;
                        if solid[i] != 0 { continue; }
                        let pi = pressure[i];
                        let px_r = if solid[i + 1] == 0 { pressure[i + 1] } else { pi };
                        let px_l = if solid[i - 1] == 0 { pressure[i - 1] } else { pi };
                        let py_u = if solid[i + nx] == 0 { pressure[i + nx] } else { pi };
                        let py_d = if solid[i - nx] == 0 { pressure[i - nx] } else { pi };
                        let pz_f = if solid[i + slice_len] == 0 { pressure[i + slice_len] } else { pi };
                        let pz_b = if solid[i - slice_len] == 0 { pressure[i - slice_len] } else { pi };
                        vx[local] -= 0.5 * (px_r - px_l);
                        vy[local] -= 0.5 * (py_u - py_d);
                        vz[local] -= 0.5 * (pz_f - pz_b);
                    }
                }
            }
        });
    }

    /// Computes total smoke mass and density-weighted center of mass in normalized `[0..1]^3`.
    pub fn density_center_of_mass(&self) -> (f32, [f32; 3]) {
        let mut mass = 0.0f64;
        let mut c = [0.0f64; 3];
        let inv_nx = 1.0 / self.nx as f64;
        let inv_ny = 1.0 / self.ny as f64;
        let inv_nz = 1.0 / self.nz as f64;
        let slice_len = self.nx * self.ny;
        for z in 0..self.nz {
            let z_base = z * slice_len;
            let fz = (z as f64 + 0.5) * inv_nz;
            for y in 0..self.ny {
                let row = z_base + y * self.nx;
                let fy = (y as f64 + 0.5) * inv_ny;
                for x in 0..self.nx {
                    let d = self.density[row + x] as f64;
                    if d > 1e-6 {
                        mass += d;
                        c[0] += d * (x as f64 + 0.5) * inv_nx;
                        c[1] += d * fy;
                        c[2] += d * fz;
                    }
                }
            }
        }
        if mass > 1e-9 {
            let inv_m = 1.0 / mass;
            (mass as f32, [(c[0] * inv_m) as f32, (c[1] * inv_m) as f32, (c[2] * inv_m) as f32])
        } else {
            (0.0, [0.5; 3])
        }
    }

    /// Extracts a watertight Surface Nets quad mesh at `density >= iso_threshold`!
    pub fn extract_isosurface_mesh(&self, iso_threshold: f32, bmin: [f32; 3], bmax: [f32; 3]) -> Mesh {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slice_len = nx * ny;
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
        let z_cells = nz - 1;
        let mut slab_verts: Vec<Vec<(usize, [f32; 3])>> = (0..z_cells).map(|_| Vec::new()).collect();
        let slab_addr = slab_verts.as_mut_ptr() as usize;
        let density_ref = &self.density;
        parallel_for(z_cells, 2, |z_start, z_end| {
            for z in z_start..z_end {
                let out = unsafe { &mut *(slab_addr as *mut Vec<(usize, [f32; 3])>).add(z) };
                let z_base = z * slice_len;
                for y in 0..(ny - 1) {
                    let row = z_base + y * nx;
                    for x in 0..(nx - 1) {
                        let base = row + x;
                        let base_y = base + nx;
                        let base_z = base + slice_len;
                        let base_yz = base_z + nx;
                        let cv = [
                            density_ref[base] - iso_threshold,
                            density_ref[base + 1] - iso_threshold,
                            density_ref[base_y] - iso_threshold,
                            density_ref[base_y + 1] - iso_threshold,
                            density_ref[base_z] - iso_threshold,
                            density_ref[base_z + 1] - iso_threshold,
                            density_ref[base_yz] - iso_threshold,
                            density_ref[base_yz + 1] - iso_threshold,
                        ];
                        let mut mask = 0u8;
                        for (c, &v) in cv.iter().enumerate() {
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
                        out.push((
                            base,
                            [
                                bmin[0] + (x as f32 + sum[0] * inv) * dx,
                                bmin[1] + (y as f32 + sum[1] * inv) * dy,
                                bmin[2] + (z as f32 + sum[2] * inv) * dz,
                            ],
                        ));
                    }
                }
            }
        });
        let total_verts: usize = slab_verts.iter().map(Vec::len).sum();
        if total_verts == 0 {
            return Mesh::from_parts("SmokeSurface", GeometryStore::with_capacity(0, 0), None);
        }
        let mut cell_v = vec![u32::MAX; nx * ny * nz];
        let mut verts = Vec::with_capacity(total_verts);
        for slab in slab_verts {
            for (ci, pos) in slab {
                cell_v[ci] = verts.len() as u32;
                verts.push(pos);
            }
        }
        let z_slabs = nz.saturating_sub(2);
        let mut slab_quads: Vec<Vec<[u32; 4]>> = vec![Vec::new(); z_slabs];
        let sq_p = slab_quads.as_mut_ptr() as usize;
        let cell_v_ref = cell_v.as_slice();
        let density = self.density.as_slice();
        parallel_for(z_slabs, 1, |sbeg, send| unsafe {
            let sq = sq_p as *mut Vec<[u32; 4]>;
            for s in sbeg..send {
                let z = s + 1;
                let z_base = z * slice_len;
                let out = &mut *sq.add(s);
                let mut push_q = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                        return;
                    }
                    if flip {
                        out.push([a, d, c, b]);
                    } else {
                        out.push([a, b, c, d]);
                    }
                };
                for y in 1..(ny - 1) {
                    let row = z_base + y * nx;
                    for x in 1..(nx - 1) {
                        let i = row + x;
                        let v0 = density[i] > iso_threshold;
                        if v0 != (density[i + 1] > iso_threshold) {
                            push_q(cell_v_ref[i - nx - slice_len], cell_v_ref[i - slice_len], cell_v_ref[i], cell_v_ref[i - nx], !v0);
                        }
                        if v0 != (density[i + nx] > iso_threshold) {
                            push_q(cell_v_ref[i - 1 - slice_len], cell_v_ref[i - 1], cell_v_ref[i], cell_v_ref[i - slice_len], !v0);
                        }
                        if v0 != (density[i + slice_len] > iso_threshold) {
                            push_q(cell_v_ref[i - 1 - nx], cell_v_ref[i - nx], cell_v_ref[i], cell_v_ref[i - 1], !v0);
                        }
                    }
                }
            }
        });
        let total_quads: usize = slab_quads.iter().map(Vec::len).sum();
        let mut offsets = Vec::with_capacity(total_quads + 1);
        offsets.push(0u32);
        let mut flat = Vec::with_capacity(total_quads * 4);
        for slab in slab_quads {
            for q in slab {
                flat.extend_from_slice(&q);
                offsets.push(flat.len() as u32);
            }
        }
        let mut m = Mesh::from_polygons("SmokeSurface", &verts, &offsets, &flat);
        m.recalculate_normals_outside();
        m
    }
}

struct TrilinearSample {
    base: usize,
    base_y: usize,
    base_z: usize,
    base_yz: usize,
    fx: f32,
    fy: f32,
    fz: f32,
    omx: f32,
    omy: f32,
    omz: f32,
}

impl TrilinearSample {
    #[inline]
    fn new(nx: usize, ny: usize, nz: usize, slice_len: usize, x: f32, y: f32, z: f32) -> Self {
        let x0 = (x.floor() as usize).min(nx - 2);
        let y0 = (y.floor() as usize).min(ny - 2);
        let z0 = (z.floor() as usize).min(nz - 2);
        let fx = (x - x0 as f32).clamp(0.0, 1.0);
        let fy = (y - y0 as f32).clamp(0.0, 1.0);
        let fz = (z - z0 as f32).clamp(0.0, 1.0);
        let base = z0 * slice_len + y0 * nx + x0;
        let base_y = base + nx;
        let base_z = base + slice_len;
        Self { base, base_y, base_z, base_yz: base_z + nx, fx, fy, fz, omx: 1.0 - fx, omy: 1.0 - fy, omz: 1.0 - fz }
    }

    #[inline]
    fn sample(&self, grid: &[f32]) -> f32 {
        let c00 = grid[self.base] * self.omx + grid[self.base + 1] * self.fx;
        let c10 = grid[self.base_y] * self.omx + grid[self.base_y + 1] * self.fx;
        let c01 = grid[self.base_z] * self.omx + grid[self.base_z + 1] * self.fx;
        let c11 = grid[self.base_yz] * self.omx + grid[self.base_yz + 1] * self.fx;
        let c0 = c00 * self.omy + c10 * self.fy;
        let c1 = c01 * self.omy + c11 * self.fy;
        c0 * self.omz + c1 * self.fz
    }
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
    div: Vec<f32>,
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
            div: vec![0.0; n],
            pressure: vec![0.0; n],
        }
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
        let slice_len = nx * ny;
        let inner_z = nz - 2;
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        self.vz.fill(0.0);
        self.weight.fill(0.0);
        self.cell_type.fill(0);
        self.cell_type[..slice_len].fill(2);
        self.cell_type[(nz - 1) * slice_len..].fill(2);
        for z in 1..(nz - 1) {
            let z_base = z * slice_len;
            self.cell_type[z_base..z_base + nx].fill(2);
            let top = z_base + (ny - 1) * nx;
            self.cell_type[top..top + nx].fill(2);
            for y in 1..(ny - 1) {
                let row = z_base + y * nx;
                self.cell_type[row] = 2;
                self.cell_type[row + nx - 1] = 2;
            }
        }

        // 2. P2G: Trilinear splat particle velocities onto grid!
        let dmin = self.domain_min;
        let inv_ext = [
            (nx - 1) as f32 / ext[0],
            (ny - 1) as f32 / ext[1],
            (nz - 1) as f32 / ext[2],
        ];
        let max_gx = (nx - 2) as f32;
        let max_gy = (ny - 2) as f32;
        let max_gz = (nz - 2) as f32;
        for pi in 0..self.positions.len() {
            let p = self.positions[pi];
            let v = self.velocities[pi];
            let gx = ((p[0] - dmin[0]) * inv_ext[0]).clamp(1.0, max_gx);
            let gy = ((p[1] - dmin[1]) * inv_ext[1]).clamp(1.0, max_gy);
            let gz = ((p[2] - dmin[2]) * inv_ext[2]).clamp(1.0, max_gz);
            let x0 = (gx.floor() as usize).min(nx - 2);
            let y0 = (gy.floor() as usize).min(ny - 2);
            let z0 = (gz.floor() as usize).min(nz - 2);
            let fx = gx - x0 as f32;
            let fy = gy - y0 as f32;
            let fz = gz - z0 as f32;
            let ci = z0 * slice_len + y0 * nx + x0;
            if self.cell_type[ci] == 0 { self.cell_type[ci] = 1; }
            let wx = [1.0 - fx, fx];
            let wy = [1.0 - fy, fy];
            let wz = [1.0 - fz, fz];
            let z_offs = [ci, ci + slice_len];
            for dz in 0..2 {
                let wz_v = wz[dz];
                let zb = z_offs[dz];
                let y_offs = [zb, zb + nx];
                for dy in 0..2 {
                    let wyz = wy[dy] * wz_v;
                    let yb = y_offs[dy];
                    for dx in 0..2 {
                        let ni = yb + dx;
                        if self.cell_type[ni] == 2 { continue; }
                        let w = wx[dx] * wyz;
                        self.vx[ni] += v[0] * w;
                        self.vy[ni] += v[1] * w;
                        self.vz[ni] += v[2] * w;
                        self.weight[ni] += w;
                    }
                }
            }
        }
        // Fused P2G normalization + pre-gravity snapshot (`prev_v*`) + gravity pass in one parallel sweep.
        {
            let gx_dt = self.gravity[0] * dt;
            let gy_dt = self.gravity[1] * dt;
            let gz_dt = self.gravity[2] * dt;
            let weight = &self.weight;
            let vx_addr = self.vx.as_mut_ptr() as usize;
            let vy_addr = self.vy.as_mut_ptr() as usize;
            let vz_addr = self.vz.as_mut_ptr() as usize;
            let pvx_addr = self.prev_vx.as_mut_ptr() as usize;
            let pvy_addr = self.prev_vy.as_mut_ptr() as usize;
            let pvz_addr = self.prev_vz.as_mut_ptr() as usize;
            let ct_addr = self.cell_type.as_mut_ptr() as usize;
            parallel_for(n, 1024, |s, e| {
                let len = e - s;
                let vx = unsafe { std::slice::from_raw_parts_mut((vx_addr as *mut f32).add(s), len) };
                let vy = unsafe { std::slice::from_raw_parts_mut((vy_addr as *mut f32).add(s), len) };
                let vz = unsafe { std::slice::from_raw_parts_mut((vz_addr as *mut f32).add(s), len) };
                let pvx = unsafe { std::slice::from_raw_parts_mut((pvx_addr as *mut f32).add(s), len) };
                let pvy = unsafe { std::slice::from_raw_parts_mut((pvy_addr as *mut f32).add(s), len) };
                let pvz = unsafe { std::slice::from_raw_parts_mut((pvz_addr as *mut f32).add(s), len) };
                let ct = unsafe { std::slice::from_raw_parts_mut((ct_addr as *mut u8).add(s), len) };
                for k in 0..len {
                    let w = weight[s + k];
                    let mut x = vx[k];
                    let mut y = vy[k];
                    let mut z = vz[k];
                    if w > 1e-6 {
                        let inv = 1.0 / w;
                        x *= inv;
                        y *= inv;
                        z *= inv;
                        if ct[k] == 0 { ct[k] = 1; }
                    }
                    pvx[k] = x;
                    pvy[k] = y;
                    pvz[k] = z;
                    if ct[k] == 1 {
                        vx[k] = x + gx_dt;
                        vy[k] = y + gy_dt;
                        vz[k] = z + gz_dt;
                    } else {
                        vx[k] = x;
                        vy[k] = y;
                        vz[k] = z;
                    }
                }
            });
        }

        // 4. Free-surface incompressible pressure projection (`p = 0` in AIR, zero normal vel on SOLID)!
        // Precompute divergence once outside the pressure iteration loop and solve via parallel Red-Black GS.
        {
            let ct = &self.cell_type;
            let vx = &self.vx;
            let vy = &self.vy;
            let vz = &self.vz;
            let div_addr = self.div.as_mut_ptr() as usize;
            let p_addr = self.pressure.as_mut_ptr() as usize;
            parallel_for(inner_z, 2, |zs, ze| {
                for z in (zs + 1)..(ze + 1) {
                    let base = z * slice_len;
                    let div_slab = unsafe { std::slice::from_raw_parts_mut((div_addr as *mut f32).add(base), slice_len) };
                    let p_slab = unsafe { std::slice::from_raw_parts_mut((p_addr as *mut f32).add(base), slice_len) };
                    for y in 1..(ny - 1) {
                        let row = y * nx;
                        for x in 1..(nx - 1) {
                            let local = row + x;
                            let i = base + local;
                            p_slab[local] = 0.0;
                            if ct[i] != 1 {
                                div_slab[local] = 0.0;
                                continue;
                            }
                            div_slab[local] = -0.5 * (
                                (vx[i + 1] - vx[i - 1])
                                    + (vy[i + nx] - vy[i - nx])
                                    + (vz[i + slice_len] - vz[i - slice_len])
                            );
                        }
                    }
                }
            });
        }
        let n_it = pressure_iters.clamp(4, 64);
        {
            const INV_CNT: [f32; 7] = [0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 1.0 / 6.0];
            let ct = &self.cell_type;
            let div = &self.div;
            let p_addr = self.pressure.as_mut_ptr() as usize;
            for _ in 0..n_it {
                for parity in 0..2usize {
                    parallel_for(inner_z, 2, |zs, ze| {
                        let p_ptr = p_addr as *mut f32;
                        for z in (zs + 1)..(ze + 1) {
                            let base = z * slice_len;
                            for y in 1..(ny - 1) {
                                let row = base + y * nx;
                                let mut x = 1 + (((1 + y + z) ^ parity) & 1);
                                while x < nx - 1 {
                                    let i = row + x;
                                    if ct[i] == 1 {
                                        let m0 = u8::from(ct[i + 1] != 2);
                                        let m1 = u8::from(ct[i - 1] != 2);
                                        let m2 = u8::from(ct[i + nx] != 2);
                                        let m3 = u8::from(ct[i - nx] != 2);
                                        let m4 = u8::from(ct[i + slice_len] != 2);
                                        let m5 = u8::from(ct[i - slice_len] != 2);
                                        let cnt = (m0 + m1 + m2 + m3 + m4 + m5) as usize;
                                        if cnt > 0 {
                                            let sum = div[i]
                                                + f32::from(m0) * unsafe { *p_ptr.add(i + 1) }
                                                + f32::from(m1) * unsafe { *p_ptr.add(i - 1) }
                                                + f32::from(m2) * unsafe { *p_ptr.add(i + nx) }
                                                + f32::from(m3) * unsafe { *p_ptr.add(i - nx) }
                                                + f32::from(m4) * unsafe { *p_ptr.add(i + slice_len) }
                                                + f32::from(m5) * unsafe { *p_ptr.add(i - slice_len) };
                                            unsafe { *p_ptr.add(i) = sum * INV_CNT[cnt]; }
                                        }
                                    }
                                    x += 2;
                                }
                            }
                        }
                    });
                }
            }
        }
        {
            let ct = &self.cell_type;
            let pressure = &self.pressure;
            let vx_addr = self.vx.as_mut_ptr() as usize;
            let vy_addr = self.vy.as_mut_ptr() as usize;
            let vz_addr = self.vz.as_mut_ptr() as usize;
            parallel_for(inner_z, 2, |zs, ze| {
                for z in (zs + 1)..(ze + 1) {
                    let base = z * slice_len;
                    let vx = unsafe { std::slice::from_raw_parts_mut((vx_addr as *mut f32).add(base), slice_len) };
                    let vy = unsafe { std::slice::from_raw_parts_mut((vy_addr as *mut f32).add(base), slice_len) };
                    let vz = unsafe { std::slice::from_raw_parts_mut((vz_addr as *mut f32).add(base), slice_len) };
                    for y in 1..(ny - 1) {
                        let row = y * nx;
                        for x in 1..(nx - 1) {
                            let local = row + x;
                            let i = base + local;
                            if ct[i] != 1 { continue; }
                            let pi = pressure[i];
                            let p_r = if ct[i + 1] == 2 { pi } else { pressure[i + 1] };
                            let p_l = if ct[i - 1] == 2 { pi } else { pressure[i - 1] };
                            let p_u = if ct[i + nx] == 2 { pi } else { pressure[i + nx] };
                            let p_d = if ct[i - nx] == 2 { pi } else { pressure[i - nx] };
                            let p_f = if ct[i + slice_len] == 2 { pi } else { pressure[i + slice_len] };
                            let p_b = if ct[i - slice_len] == 2 { pi } else { pressure[i - slice_len] };
                            vx[local] -= 0.5 * (p_r - p_l);
                            vy[local] -= 0.5 * (p_u - p_d);
                            vz[local] -= 0.5 * (p_f - p_b);
                        }
                    }
                }
            });
        }

        // 5. G2P: Hybrid FLIP/PIC velocity transfer + particle advection + solid wall clamping (parallel).
        let fr = flip_ratio.clamp(0.0, 0.98);
        let margin_x = ext[0] / nx as f32;
        let margin_y = ext[1] / ny as f32;
        let margin_z = ext[2] / nz as f32;
        let lo = [self.domain_min[0] + margin_x, self.domain_min[1] + margin_y, self.domain_min[2] + margin_z];
        let hi = [self.domain_max[0] - margin_x, self.domain_max[1] - margin_y, self.domain_max[2] - margin_z];
        let vx = &self.vx;
        let vy = &self.vy;
        let vz = &self.vz;
        let prev_vx = &self.prev_vx;
        let prev_vy = &self.prev_vy;
        let prev_vz = &self.prev_vz;
        let n_particles = self.positions.len();
        let pos_addr = self.positions.as_mut_ptr() as usize;
        let vel_addr = self.velocities.as_mut_ptr() as usize;

        parallel_for(n_particles, 256, |s, e| {
            let len = e - s;
            let pos = unsafe { std::slice::from_raw_parts_mut((pos_addr as *mut [f32; 3]).add(s), len) };
            let vel = unsafe { std::slice::from_raw_parts_mut((vel_addr as *mut [f32; 3]).add(s), len) };
            for k in 0..len {
                let p = pos[k];
                let gx = ((p[0] - dmin[0]) * inv_ext[0]).clamp(1.0, max_gx);
                let gy = ((p[1] - dmin[1]) * inv_ext[1]).clamp(1.0, max_gy);
                let gz = ((p[2] - dmin[2]) * inv_ext[2]).clamp(1.0, max_gz);
                let smp = TrilinearSample::new(nx, ny, nz, slice_len, gx, gy, gz);
                let pic = [smp.sample(vx), smp.sample(vy), smp.sample(vz)];
                let old_g = [smp.sample(prev_vx), smp.sample(prev_vy), smp.sample(prev_vz)];
                let mut v = vel[k];
                for c in 0..3 {
                    let flip = v[c] + (pic[c] - old_g[c]);
                    v[c] = pic[c] * (1.0 - fr) + flip * fr;
                }
                let mut np = [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt];
                for c in 0..3 {
                    if np[c] < lo[c] {
                        np[c] = lo[c];
                        if v[c] < 0.0 { v[c] = 0.0; }
                    } else if np[c] > hi[c] {
                        np[c] = hi[c];
                        if v[c] > 0.0 { v[c] = 0.0; }
                    }
                }
                pos[k] = np;
                vel[k] = v;
            }
        });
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
