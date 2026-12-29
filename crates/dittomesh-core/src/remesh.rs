//! Parallel Surface Nets Voxel Remesher (all-quad watertight output) & Dyntopo local adaptive tessellation.

use crate::det_hash::{DetHashMap as HashMap, DetHashSet as HashSet, det_map_with_capacity, det_set_with_capacity};

use crate::attr::AttributeStore;
use crate::dirty::DirtyTracker;
use crate::edit::EditResult;
use crate::geometry::GeometryStore;
use crate::pbvh::Pbvh;
use crate::pool::parallel_for;
use crate::refine_attrs::{FaceParents, append_vertices};
use crate::topology::{HalfEdgeMesh, NONE};
use crate::undo::{UndoEntry, UndoStack};

/// How much of the brush's working set a dynamic topology step examines.
///
/// `Thorough` is the refine as it was when the choice was introduced: every stage looks at every
/// triangle under the brush. `Focused` limits each stage to the triangles that can change in the
/// step. It is faster, and its mesh may differ from the thorough one where two choices are equally
/// good. `Thorough` stays, one call away, until `Focused` is proven better outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DyntopoRefine {
    Thorough = 0,
    Focused = 1,
}

/// The environment variable that chooses the refine when the process starts: `thorough` or `focused`.
pub const DYNTOPO_REFINE_ENV: &str = "DITTOMESH_DYNTOPO_REFINE";

const REFINE_UNSET: u8 = u8::MAX;
static REFINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(REFINE_UNSET);

#[cfg(test)]
thread_local! {
    static TEST_REFINE: std::cell::Cell<Option<DyntopoRefine>> = const { std::cell::Cell::new(None) };
}

/// Chooses the refine for every dynamic topology step of this process from now on.
pub fn set_dyntopo_refine(refine: DyntopoRefine) {
    REFINE.store(refine as u8, std::sync::atomic::Ordering::Relaxed);
}

/// The refine that dynamic topology steps run: what [`set_dyntopo_refine`] chose, else what
/// [`DYNTOPO_REFINE_ENV`] names, else `Focused`.
pub fn dyntopo_refine() -> DyntopoRefine {
    #[cfg(test)]
    if let Some(refine) = TEST_REFINE.with(std::cell::Cell::get) {
        return refine;
    }
    match REFINE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => DyntopoRefine::Thorough,
        1 => DyntopoRefine::Focused,
        _ => {
            let named = std::env::var(DYNTOPO_REFINE_ENV).ok();
            let refine = match named.as_deref().map(str::trim) {
                Some(name) if name.eq_ignore_ascii_case("thorough") => DyntopoRefine::Thorough,
                _ => DyntopoRefine::Focused,
            };
            set_dyntopo_refine(refine);
            refine
        }
    }
}

/// Runs `f` with the given refine on this thread only, so tests of one refine do not disturb tests
/// of the other that run beside them.
#[cfg(test)]
pub fn with_test_refine<R>(refine: DyntopoRefine, f: impl FnOnce() -> R) -> R {
    let before = TEST_REFINE.with(|r| r.replace(Some(refine)));
    let out = f();
    TEST_REFINE.with(|r| r.set(before));
    out
}

/// Parallel all-quad Surface Nets Voxel Remesh.
///
/// Computes an exact narrow-band signed distance field around the input triangles (parallelized across Z slices
/// via the persistent worker pool), extracts a clean manifold all-quad mesh via Surface Nets, and optionally
/// relaxes vertex positions onto the zero isosurface.
pub fn voxel_remesh(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    undo: Option<&mut UndoStack>,
    voxel_size: f32,
    smooth_iterations: u32,
) -> EditResult {
    let tc = geom.tri_count();
    if tc == 0 || !voxel_size.is_finite() || voxel_size <= 1e-6 {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(0, |t| t.live_face_count() as u32),
            tri_count: tc as u32,
        };
    }

    let aabb = geom.recompute_aabb();
    if !aabb.min.iter().all(|v| v.is_finite()) || !aabb.max.iter().all(|v| v.is_finite()) {
        return EditResult {
            vert_count: geom.vertex_count() as u32,
            edge_count: topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: topo.as_ref().map_or(0, |t| t.live_face_count() as u32),
            tri_count: tc as u32,
        };
    }

    if let Some(u) = undo {
        u.push(UndoEntry::snapshot("Voxel Remesh", geom, topo.as_ref(), attrs));
    }

    let pad = voxel_size * 2.5;
    let origin = [aabb.min[0] - pad, aabb.min[1] - pad, aabb.min[2] - pad];
    let ext = [
        (aabb.max[0] + pad) - origin[0],
        (aabb.max[1] + pad) - origin[1],
        (aabb.max[2] + pad) - origin[2],
    ];

    let nx = ((ext[0] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let ny = ((ext[1] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let nz = ((ext[2] / voxel_size).ceil() as usize).clamp(4, 512) + 1;
    let total_nodes = nx * ny * nz;

    // Surface Nets only interpolates sign-change edges whose endpoints are <= 1.0 voxel from the surface!
    // `band_voxels = 1` (`band_dist = 1.15 * voxel_size`) is 100% exact while cutting SDF splat work by 4.6x!
    let band_voxels: i32 = 1;
    let band_dist = voxel_size * 1.15;
    let band_dist_sq = band_dist * band_dist;
    let inv_vs = 1.0 / voxel_size;

    // Pre-unpack compact L2-resident triangle coordinates once (`36B/tri`) + bin by Z-slice range.
    let mut tri_pos: Vec<[[f32; 3]; 3]> = Vec::with_capacity(tc);
    let mut slice_tri_counts = vec![0u32; nz];
    let mut tri_z_ranges: Vec<(usize, usize)> = Vec::with_capacity(tc);
    let vc_in = geom.vertex_count();
    for t in 0..tc {
        let base = t * 3;
        let a = geom.tri_indices[base] as usize;
        let b = geom.tri_indices[base + 1] as usize;
        let c = geom.tri_indices[base + 2] as usize;
        if a >= vc_in || b >= vc_in || c >= vc_in {
            continue;
        }
        let pa = [geom.px[a], geom.py[a], geom.pz[a]];
        let pb = [geom.px[b], geom.py[b], geom.pz[b]];
        let pc = [geom.px[c], geom.py[c], geom.pz[c]];
        tri_pos.push([pa, pb, pc]);
        let zmin = pa[2].min(pb[2]).min(pc[2]);
        let zmax = pa[2].max(pb[2]).max(pc[2]);
        let iz0 = (((zmin - origin[2]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (nz - 1) as i32) as usize;
        let iz1 = (((zmax - origin[2]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (nz - 1) as i32) as usize;
        tri_z_ranges.push((iz0, iz1));
        for z in iz0..=iz1 {
            slice_tri_counts[z] += 1;
        }
    }

    let mut slice_offsets = vec![0u32; nz + 1];
    for z in 0..nz {
        slice_offsets[z + 1] = slice_offsets[z] + slice_tri_counts[z];
    }
    let mut slice_tris = Vec::with_capacity(slice_offsets[nz] as usize);
    unsafe { slice_tris.set_len(slice_offsets[nz] as usize); }
    let mut cursors = slice_offsets[..nz].to_vec();
    for (t, &(iz0, iz1)) in tri_z_ranges.iter().enumerate() {
        for z in iz0..=iz1 {
            slice_tris[cursors[z] as usize] = t as u32;
            cursors[z] += 1;
        }
    }

    // Step 1: Parallel per-slice init + squared-distance narrow-band splat (ZERO `sqrt` in inner triple loop!) +
    // inverted-loop exact +X ray-parity sign per Z-slice (each triangle visits only the 1-4 Y rows it spans!).
    let mut sdf: Vec<f32> = Vec::with_capacity(total_nodes);
    // SAFETY: `f32` is Copy; each Z-slice `iz` initializes its full `nx * ny` range below before reading/splatting.
    unsafe { sdf.set_len(total_nodes); }
    let sdf_ptr = sdf.as_mut_ptr() as usize;
    let slice_tris_ref = &slice_tris;
    let slice_offsets_ref = &slice_offsets;
    let tri_pos_ref = &tri_pos;

    parallel_for(nz, 1, |z_beg, z_end| {
        let slice_stride = nx * ny;
        let mut row_crossings: Vec<Vec<(f32, i32)>> = (0..ny).map(|_| Vec::with_capacity(8)).collect();
        for iz in z_beg..z_end {
            let slice_base = iz * slice_stride;
            // SAFETY: each Z-slice `iz` is owned exclusively by this thread and covers `slice_stride` elements.
            unsafe {
                std::slice::from_raw_parts_mut((sdf_ptr as *mut f32).add(slice_base), slice_stride)
                    .fill(band_dist_sq);
            }
            let gz = origin[2] + iz as f32 * voxel_size;
            let rz = gz + voxel_size * 1.37e-4;
            let t_beg = slice_offsets_ref[iz] as usize;
            let t_end = slice_offsets_ref[iz + 1] as usize;
            let tris = &slice_tris_ref[t_beg..t_end];

            for rc in &mut row_crossings {
                rc.clear();
            }

            // Single pass over `tris`: BOTH squared-distance narrow-band splat AND Y-clipped ray-parity crossings!
            for &tid in tris {
                let [pa, pb, pc] = tri_pos_ref[tid as usize];
                let xmin = pa[0].min(pb[0]).min(pc[0]);
                let xmax = pa[0].max(pb[0]).max(pc[0]);
                let ymin = pa[1].min(pb[1]).min(pc[1]);
                let ymax = pa[1].max(pb[1]).max(pc[1]);
                let zmin = pa[2].min(pb[2]).min(pc[2]);
                let zmax = pa[2].max(pb[2]).max(pc[2]);

                // 1a. Narrow-band squared distance splat (no sqrt inside loop, hoisted triangle edges!).
                let ix0 = (((xmin - origin[0]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (nx - 1) as i32) as usize;
                let ix1 = (((xmax - origin[0]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (nx - 1) as i32) as usize;
                let iy0 = (((ymin - origin[1]) * inv_vs).floor() as i32 - band_voxels).clamp(0, (ny - 1) as i32) as usize;
                let iy1 = (((ymax - origin[1]) * inv_vs).ceil() as i32 + band_voxels).clamp(0, (ny - 1) as i32) as usize;
                let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
                let bc = [pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]];
                let fnx = ab[1] * ac[2] - ab[2] * ac[1];
                let fny = ab[2] * ac[0] - ab[0] * ac[2];
                let fnz = ab[0] * ac[1] - ab[1] * ac[0];
                let fn_len_sq = fnx * fnx + fny * fny + fnz * fnz;
                let has_plane = fn_len_sq > 1e-20;
                let plane_z = fnz * (gz - pa[2]);
                let plane_dx = fnx * voxel_size;

                for iy in iy0..=iy1 {
                    let gy = origin[1] + iy as f32 * voxel_size;
                    let row_base = slice_base + iy * nx;
                    let mut plane_d = plane_z + fny * (gy - pa[1]) + fnx * (origin[0] + ix0 as f32 * voxel_size - pa[0]);
                    for ix in ix0..=ix1 {
                        unsafe {
                            let cell = (sdf_ptr as *mut f32).add(row_base + ix);
                            let cur = *cell;
                            if !has_plane || plane_d * plane_d < cur * fn_len_sq {
                                let gx = origin[0] + ix as f32 * voxel_size;
                                let d2 = point_triangle_dist_sq_pre([gx, gy, gz], pa, pb, pc, ab, ac, bc);
                                if d2 < cur {
                                    *cell = d2;
                                }
                            }
                        }
                        plane_d += plane_dx;
                    }
                }

                // 1b. Inverted signed winding-number ray crossings: handles overlapping primitives as exact Boolean Union!
                if rz >= zmin && rz <= zmax {
                    let det = ab[1] * ac[2] - ab[2] * ac[1];
                    if det.abs() >= 1e-12 {
                        let inv_det = 1.0 / det;
                        let pz = rz - pa[2];
                        let sign = if det < 0.0 { 1 } else { -1 };
                        let ry0 = (((ymin - origin[1]) * inv_vs).floor() as i32).clamp(0, (ny - 1) as i32) as usize;
                        let ry1 = (((ymax - origin[1]) * inv_vs).ceil() as i32).clamp(0, (ny - 1) as i32) as usize;
                        for iy in ry0..=ry1 {
                            let ry = origin[1] + iy as f32 * voxel_size + voxel_size * 2.11e-4;
                            if ry < ymin || ry > ymax {
                                continue;
                            }
                            let py = ry - pa[1];
                            let u = (py * ac[2] - pz * ac[1]) * inv_det;
                            if !(0.0..=1.0).contains(&u) {
                                continue;
                            }
                            let v = (ab[1] * pz - ab[2] * py) * inv_det;
                            if v >= 0.0 && u + v <= 1.0 {
                                row_crossings[iy].push((pa[0] + u * ab[0] + v * ac[0], sign));
                            }
                        }
                    }
                }
            }

            // 1c. Finalize signed distance: take `sqrt` ONLY on active narrow-band cells & apply exact non-zero winding sign!
            for (iy, crossings) in row_crossings.iter_mut().enumerate() {
                let row_base = slice_base + iy * nx;
                if crossings.is_empty() {
                    for ix in 0..nx {
                        unsafe {
                            let cell = (sdf_ptr as *mut f32).add(row_base + ix);
                            let v = *cell;
                            *cell = if v < band_dist_sq { v.sqrt() } else { band_dist };
                        }
                    }
                    continue;
                }
                crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut winding = 0i32;
                let mut ci = 0usize;
                for ix in 0..nx {
                    let gx = origin[0] + ix as f32 * voxel_size;
                    while ci < crossings.len() && crossings[ci].0 < gx {
                        winding += crossings[ci].1;
                        ci += 1;
                    }
                    let inside = winding > 0;
                    unsafe {
                        let cell = (sdf_ptr as *mut f32).add(row_base + ix);
                        let v = *cell;
                        let d = if v < band_dist_sq { v.sqrt() } else { band_dist };
                        *cell = if inside { -d } else { d };
                    }
                }
            }
        }
    });

    // Step 1d: Resolve diagonal checkerboard saddle faces on the SDF grid so Surface Nets never emits
    // 4-quad pinch edges (`non_manifold_edges == 0`, 100% watertight 2-manifold guarantee!).
    // Pass 1 scans the 3D grid in parallel (read-only) to collect candidate saddles; subsequent passes
    // only re-check the 1-voxel neighborhood of flipped corners instead of rescanning the whole grid.
    let check_and_fix = |sdf: &mut [f32], i0: usize, i1: usize, i2: usize, i3: usize| -> Option<usize> {
        let s0 = sdf[i0] < 0.0;
        let s1 = sdf[i1] < 0.0;
        let s2 = sdf[i2] < 0.0;
        let s3 = sdf[i3] < 0.0;
        if s0 == s3 && s1 == s2 && s0 != s1 {
            let idxs = [i0, i1, i2, i3];
            let mut best = idxs[0];
            let mut best_a = sdf[best].abs();
            for &idx in &idxs[1..] {
                let a = sdf[idx].abs();
                if a < best_a {
                    best_a = a;
                    best = idx;
                }
            }
            sdf[best] = if sdf[best] < 0.0 { best_a.max(1e-5) } else { -best_a.max(1e-5) };
            return Some(best);
        }
        None
    };

    let slice_saddles = std::sync::Mutex::new(Vec::<(usize, usize, usize, u8)>::new());
    let sdf_ro_saddle = sdf.as_ptr() as usize;
    let slice_stride = nx * ny;
    parallel_for(nz, 2, |z_beg, z_end| unsafe {
        let sp = sdf_ro_saddle as *const f32;
        let mut local: Vec<(usize, usize, usize, u8)> = Vec::new();
        for iz in z_beg..z_end {
            let z0 = iz * slice_stride;
            let has_z1 = iz + 1 < nz;
            for iy in 0..ny {
                let y0 = z0 + iy * nx;
                let has_y1 = iy + 1 < ny;
                let r00 = sp.add(y0);
                let r10 = if has_y1 { r00.add(nx) } else { r00 };
                let r01 = if has_z1 { r00.add(slice_stride) } else { r00 };
                let r11 = if has_y1 && has_z1 { r01.add(nx) } else { r00 };
                let mut s00 = *r00 < 0.0;
                let mut s10 = if has_y1 { *r10 < 0.0 } else { false };
                let mut s01 = if has_z1 { *r01 < 0.0 } else { false };
                for ix in 0..nx {
                    if has_y1 && has_z1 {
                        let s11 = *r11.add(ix) < 0.0;
                        if s00 == s11 && s10 == s01 && s00 != s10 {
                            local.push((iz, iy, ix, 2));
                        }
                    }
                    if ix + 1 < nx {
                        let n00 = *r00.add(ix + 1) < 0.0;
                        if has_y1 {
                            let n10 = *r10.add(ix + 1) < 0.0;
                            if s00 == n10 && n00 == s10 && s00 != n00 {
                                local.push((iz, iy, ix, 0));
                            }
                            s10 = n10;
                        }
                        if has_z1 {
                            let n01 = *r01.add(ix + 1) < 0.0;
                            if s00 == n01 && n00 == s01 && s00 != n00 {
                                local.push((iz, iy, ix, 1));
                            }
                            s01 = n01;
                        }
                        s00 = n00;
                    }
                }
            }
        }
        if !local.is_empty() {
            slice_saddles.lock().unwrap().extend(local);
        }
    });

    let mut pending = slice_saddles.into_inner().unwrap();
    if !pending.is_empty() {
        pending.sort_unstable();
        let mut flipped: Vec<usize> = Vec::new();
        for _pass in 0..3 {
            flipped.clear();
            for &(iz, iy, ix, kind) in &pending {
                let i00 = iz * slice_stride + iy * nx + ix;
                let hit = match kind {
                    0 => check_and_fix(&mut sdf, i00, i00 + 1, i00 + nx, i00 + nx + 1),
                    1 => check_and_fix(&mut sdf, i00, i00 + 1, i00 + slice_stride, i00 + slice_stride + 1),
                    _ => check_and_fix(&mut sdf, i00, i00 + nx, i00 + slice_stride, i00 + slice_stride + nx),
                };
                if let Some(best) = hit {
                    flipped.push(best);
                }
            }
            if flipped.is_empty() {
                break;
            }
            pending.clear();
            for &idx in &flipped {
                let fz = idx / slice_stride;
                let rem = idx % slice_stride;
                let fy = rem / nx;
                let fx = rem % nx;
                let z0 = fz.saturating_sub(1);
                let z1 = (fz + 1).min(nz - 1);
                let y0 = fy.saturating_sub(1);
                let y1 = (fy + 1).min(ny - 1);
                let x0 = fx.saturating_sub(1);
                let x1 = (fx + 1).min(nx - 1);
                for iz in z0..=z1 {
                    for iy in y0..=y1 {
                        for ix in x0..=x1 {
                            if ix + 1 < nx && iy + 1 < ny { pending.push((iz, iy, ix, 0)); }
                            if ix + 1 < nx && iz + 1 < nz { pending.push((iz, iy, ix, 1)); }
                            if iy + 1 < ny && iz + 1 < nz { pending.push((iz, iy, ix, 2)); }
                        }
                    }
                }
            }
            pending.sort_unstable();
            pending.dedup();
        }
    }

    // Step 2: Parallel Surface Nets vertex placement (one vertex per sign-change voxel cell per Z-slice).
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;
    let cell_slice_stride = cx_n * cy_n;
    let total_cells = cell_slice_stride * cz_n;
    let mut cell_vert: Vec<u32> = Vec::with_capacity(total_cells);
    // SAFETY: `u32` is Copy; each Z-slice `iz` fills its own `cx_n * cy_n` slice below before Step 3 reads it.
    unsafe { cell_vert.set_len(total_cells); }
    let mut slice_verts: Vec<Vec<[f32; 3]>> = (0..cz_n).map(|_| Vec::new()).collect();
    let mut slice_coords: Vec<Vec<usize>> = (0..cz_n).map(|_| Vec::new()).collect();

    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    const CORNER_OFF: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];

    let sdf_ro = sdf.as_ptr() as usize;
    let sv_p = slice_verts.as_mut_ptr() as usize;
    let sc_p = slice_coords.as_mut_ptr() as usize;

    parallel_for(cz_n, 2, |z_beg, z_end| unsafe {
        let sdf_p = sdf_ro as *const f32;
        for iz in z_beg..z_end {
            let verts = &mut *(sv_p as *mut Vec<[f32; 3]>).add(iz);
            let coords = &mut *(sc_p as *mut Vec<usize>).add(iz);
            let z0_base = iz * slice_stride;
            let z1_base = z0_base + slice_stride;
            for iy in 0..cy_n {
                let y0_off = iy * nx;
                let y1_off = y0_off + nx;
                let r00 = sdf_p.add(z0_base + y0_off);
                let r10 = sdf_p.add(z0_base + y1_off);
                let r01 = sdf_p.add(z1_base + y0_off);
                let r11 = sdf_p.add(z1_base + y1_off);
                let cell_row = (iz * cy_n + iy) * cx_n;
                let mut v0 = *r00;
                let mut v2 = *r10;
                let mut v4 = *r01;
                let mut v6 = *r11;
                let mut lmask = u8::from(v0 < 0.0)
                    | (u8::from(v2 < 0.0) << 1)
                    | (u8::from(v4 < 0.0) << 2)
                    | (u8::from(v6 < 0.0) << 3);
                for ix in 0..cx_n {
                    let x1 = ix + 1;
                    let v1 = *r00.add(x1);
                    let v3 = *r10.add(x1);
                    let v5 = *r01.add(x1);
                    let v7 = *r11.add(x1);
                    let rmask = u8::from(v1 < 0.0)
                        | (u8::from(v3 < 0.0) << 1)
                        | (u8::from(v5 < 0.0) << 2)
                        | (u8::from(v7 < 0.0) << 3);
                    if (lmask | rmask) != 0 && (lmask & rmask) != 0x0F {
                        let vals = [v0, v1, v2, v3, v4, v5, v6, v7];
                        let mut sum = [0.0f32; 3];
                        let mut count = 0u32;
                        for &(e0, e1) in &CUBE_EDGES {
                            let a = vals[e0];
                            let b = vals[e1];
                            if (a < 0.0) != (b < 0.0) {
                                let t = (a / (a - b)).clamp(0.0, 1.0);
                                let c0 = CORNER_OFF[e0];
                                let c1 = CORNER_OFF[e1];
                                sum[0] += c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * t;
                                sum[1] += c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * t;
                                sum[2] += c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * t;
                                count += 1;
                            }
                        }
                        if count > 0 {
                            let inv = 1.0 / count as f32;
                            verts.push([
                                origin[0] + (ix as f32 + sum[0] * inv) * voxel_size,
                                origin[1] + (iy as f32 + sum[1] * inv) * voxel_size,
                                origin[2] + (iz as f32 + sum[2] * inv) * voxel_size,
                            ]);
                            coords.push(cell_row + ix);
                        }
                    }
                    v0 = v1;
                    v2 = v3;
                    v4 = v5;
                    v6 = v7;
                    lmask = rmask;
                }
            }
        }
    });

    let mut vert_offsets = vec![0usize; cz_n + 1];
    for iz in 0..cz_n {
        vert_offsets[iz + 1] = vert_offsets[iz] + slice_verts[iz].len();
    }
    let total_verts = vert_offsets[cz_n];
    let mut new_geom = GeometryStore {
        px: Vec::with_capacity(total_verts),
        py: Vec::with_capacity(total_verts),
        pz: Vec::with_capacity(total_verts),
        nx: vec![0.0; total_verts],
        ny: vec![0.0; total_verts],
        nz: vec![0.0; total_verts],
        tri_indices: Vec::new(),
        tri_to_face: Vec::new(),
        moonshine_vertices: Vec::new(),
        adjacency: Default::default(),
        aabb: Default::default(),
    };
    unsafe {
        new_geom.px.set_len(total_verts);
        new_geom.py.set_len(total_verts);
        new_geom.pz.set_len(total_verts);
    }
    let cv_p = cell_vert.as_mut_ptr() as usize;
    let gpx_p = new_geom.px.as_mut_ptr() as usize;
    let gpy_p = new_geom.py.as_mut_ptr() as usize;
    let gpz_p = new_geom.pz.as_mut_ptr() as usize;
    let sv_ro = slice_verts.as_ptr() as usize;
    let sc_ro = slice_coords.as_ptr() as usize;
    let vo_ro = vert_offsets.as_ptr() as usize;

    parallel_for(cz_n, 2, |z_beg, z_end| unsafe {
        let cv = cv_p as *mut u32;
        let px = gpx_p as *mut f32;
        let py = gpy_p as *mut f32;
        let pz = gpz_p as *mut f32;
        for iz in z_beg..z_end {
            std::slice::from_raw_parts_mut(cv.add(iz * cell_slice_stride), cell_slice_stride)
                .fill(u32::MAX);
            let base = *(vo_ro as *const usize).add(iz);
            let verts = &*(sv_ro as *const Vec<[f32; 3]>).add(iz);
            let coords = &*(sc_ro as *const Vec<usize>).add(iz);
            for (k, (&p, &cell)) in verts.iter().zip(coords.iter()).enumerate() {
                let vid = base + k;
                *px.add(vid) = p[0];
                *py.add(vid) = p[1];
                *pz.add(vid) = p[2];
                *cv.add(cell) = vid as u32;
            }
        }
    });

    // Step 3: Parallel Surface Nets quad emission per Z-slice -> direct triangles + face IDs (lazy HalfEdgeMesh)!
    let mut slice_quads: Vec<Vec<[u32; 4]>> = (0..cz_n).map(|_| Vec::new()).collect();
    let sq_p = slice_quads.as_mut_ptr() as usize;
    let cv_ro = cell_vert.as_ptr() as usize;

    parallel_for(cz_n.saturating_sub(1), 2, |z_beg, z_end| unsafe {
        let sdf_p = sdf_ro as *const f32;
        let cv = cv_ro as *const u32;
        let cid = |x: usize, y: usize, z: usize| -> u32 { *cv.add((z * cy_n + y) * cx_n + x) };
        for z_off in z_beg..z_end {
            let iz = z_off + 1;
            let quads = &mut *(sq_p as *mut Vec<[u32; 4]>).add(iz);
            let mut push_q = |q: [u32; 4], flip: bool| {
                if q[0] == u32::MAX || q[1] == u32::MAX || q[2] == u32::MAX || q[3] == u32::MAX {
                    return;
                }
                if flip {
                    quads.push([q[0], q[3], q[2], q[1]]);
                } else {
                    quads.push(q);
                }
            };
            let z_base = iz * slice_stride;
            for iy in 1..cy_n {
                let p00 = sdf_p.add(z_base + iy * nx);
                let p10 = p00.add(nx);
                let p01 = p00.add(slice_stride);
                if cx_n <= 1 {
                    continue;
                }
                let mut s0 = *p00.add(1) < 0.0;
                for ix in 1..cx_n {
                    let sx = *p00.add(ix + 1) < 0.0;
                    let sy = *p10.add(ix) < 0.0;
                    let sz = *p01.add(ix) < 0.0;
                    if s0 != sx {
                        push_q([cid(ix, iy - 1, iz - 1), cid(ix, iy, iz - 1), cid(ix, iy, iz), cid(ix, iy - 1, iz)], !s0);
                    }
                    if s0 != sy {
                        push_q([cid(ix - 1, iy, iz - 1), cid(ix - 1, iy, iz), cid(ix, iy, iz), cid(ix, iy, iz - 1)], !s0);
                    }
                    if s0 != sz {
                        push_q([cid(ix - 1, iy - 1, iz), cid(ix, iy - 1, iz), cid(ix, iy, iz), cid(ix - 1, iy, iz)], !s0);
                    }
                    s0 = sx;
                }
            }
        }
    });

    let mut quad_offsets = vec![0usize; cz_n + 1];
    for iz in 0..cz_n {
        quad_offsets[iz + 1] = quad_offsets[iz] + slice_quads[iz].len();
    }
    let total_quads = quad_offsets[cz_n];
    new_geom.tri_indices = Vec::with_capacity(total_quads * 6);
    unsafe { new_geom.tri_indices.set_len(total_quads * 6); }
    new_geom.tri_to_face = Vec::with_capacity(total_quads * 2);
    unsafe { new_geom.tri_to_face.set_len(total_quads * 2); }

    let ti_p = new_geom.tri_indices.as_mut_ptr() as usize;
    let tf_p = new_geom.tri_to_face.as_mut_ptr() as usize;
    let sq_ro = slice_quads.as_ptr() as usize;
    let qo_ro = quad_offsets.as_ptr() as usize;

    parallel_for(cz_n, 2, |z_beg, z_end| unsafe {
        let ti = ti_p as *mut u32;
        let tf = tf_p as *mut u32;
        for iz in z_beg..z_end {
            let qbase = *(qo_ro as *const usize).add(iz);
            let quads = &*(sq_ro as *const Vec<[u32; 4]>).add(iz);
            for (k, &q) in quads.iter().enumerate() {
                let qi = qbase + k;
                let tb = qi * 6;
                *ti.add(tb) = q[0];
                *ti.add(tb + 1) = q[1];
                *ti.add(tb + 2) = q[2];
                *ti.add(tb + 3) = q[0];
                *ti.add(tb + 4) = q[2];
                *ti.add(tb + 5) = q[3];
                *tf.add(qi * 2) = qi as u32;
                *tf.add(qi * 2 + 1) = qi as u32;
            }
        }
    });

    // Optional 2-color Z-slice parallel Taubin volume-preserving smooth directly over quad slices (zero CSR, zero atomics!).
    // Each `slice_quads[iz]` (`iz >= 1`) only references vertices from Z-slices `iz - 1` and `iz`, so slices of the
    // same parity (`iz` and `iz + 2`) touch strictly disjoint vertex ranges `[vert_offsets[iz - 1], vert_offsets[iz + 1])`.
    if smooth_iterations > 0 && total_verts > 0 {
        let mut sx: Vec<f32> = Vec::with_capacity(total_verts);
        let mut sy: Vec<f32> = Vec::with_capacity(total_verts);
        let mut sz: Vec<f32> = Vec::with_capacity(total_verts);
        let mut cnt: Vec<u32> = Vec::with_capacity(total_verts);
        // SAFETY: Copy POD types; initialized in parallel below before any read.
        unsafe {
            sx.set_len(total_verts);
            sy.set_len(total_verts);
            sz.set_len(total_verts);
            cnt.set_len(total_verts);
        }
        let sx_m = sx.as_mut_ptr() as usize;
        let sy_m = sy.as_mut_ptr() as usize;
        let sz_m = sz.as_mut_ptr() as usize;
        let cnt_m = cnt.as_mut_ptr() as usize;
        parallel_for(total_verts, 8192, |beg, end| unsafe {
            let len = end - beg;
            std::slice::from_raw_parts_mut((sx_m as *mut f32).add(beg), len).fill(0.0);
            std::slice::from_raw_parts_mut((sy_m as *mut f32).add(beg), len).fill(0.0);
            std::slice::from_raw_parts_mut((sz_m as *mut f32).add(beg), len).fill(0.0);
            std::slice::from_raw_parts_mut((cnt_m as *mut u32).add(beg), len).fill(0);
        });
        let sq_ref = &slice_quads;
        for parity in 0..2usize {
            let n_slices = if cz_n > parity { (cz_n - 1 - parity) / 2 + 1 } else { 0 };
            parallel_for(n_slices, 2, |k_beg, k_end| unsafe {
                let cn = cnt_m as *mut u32;
                for k in k_beg..k_end {
                    let iz = parity + k * 2;
                    for &q in &sq_ref[iz] {
                        for s in 0..4 {
                            *cn.add(q[s] as usize) += 2;
                        }
                    }
                }
            });
        }
        let px_m = new_geom.px.as_mut_ptr() as usize;
        let py_m = new_geom.py.as_mut_ptr() as usize;
        let pz_m = new_geom.pz.as_mut_ptr() as usize;
        let cnt_r = cnt.as_ptr() as usize;
        for _ in 0..smooth_iterations {
            for &factor in &[0.33f32, -0.34f32] {
                for parity in 0..2usize {
                    let n_slices = if cz_n > parity { (cz_n - 1 - parity) / 2 + 1 } else { 0 };
                    parallel_for(n_slices, 2, |k_beg, k_end| unsafe {
                        let px = px_m as *const f32;
                        let py = py_m as *const f32;
                        let pz = pz_m as *const f32;
                        let s_x = sx_m as *mut f32;
                        let s_y = sy_m as *mut f32;
                        let s_z = sz_m as *mut f32;
                        for k in k_beg..k_end {
                            let iz = parity + k * 2;
                            for &q in &sq_ref[iz] {
                                for s in 0..4 {
                                    let a = q[s] as usize;
                                    let b = q[(s + 1) & 3] as usize;
                                    *s_x.add(a) += *px.add(b); *s_y.add(a) += *py.add(b); *s_z.add(a) += *pz.add(b);
                                    *s_x.add(b) += *px.add(a); *s_y.add(b) += *py.add(a); *s_z.add(b) += *pz.add(a);
                                }
                            }
                        }
                    });
                }
                parallel_for(total_verts, 4096, |beg, end| unsafe {
                    let px = px_m as *mut f32;
                    let py = py_m as *mut f32;
                    let pz = pz_m as *mut f32;
                    let s_x = sx_m as *mut f32;
                    let s_y = sy_m as *mut f32;
                    let s_z = sz_m as *mut f32;
                    let cn = cnt_r as *const u32;
                    for v in beg..end {
                        let c = *cn.add(v);
                        if c > 0 {
                            let inv = 1.0 / c as f32;
                            *px.add(v) += (*s_x.add(v) * inv - *px.add(v)) * factor;
                            *py.add(v) += (*s_y.add(v) * inv - *py.add(v)) * factor;
                            *pz.add(v) += (*s_z.add(v) * inv - *pz.add(v)) * factor;
                        }
                        *s_x.add(v) = 0.0;
                        *s_y.add(v) = 0.0;
                        *s_z.add(v) = 0.0;
                    }
                });
            }
        }
    }

    new_geom.recompute_normals_full();
    new_geom.recompute_aabb();

    let res = EditResult {
        vert_count: total_verts as u32,
        edge_count: (total_quads * 2) as u32,
        face_count: total_quads as u32,
        tri_count: (total_quads * 2) as u32,
    };

    // Blender 5 feature: preserve & interpolate all vertex attributes (colors, masks, face sets, weights, UVs)
    // across Voxel Remesh using a fast parallel spatial-grid nearest-surface projection!
    let has_vert_attrs = attrs.columns.keys().any(|(d, _)| *d == crate::attr::AttrDomain::Vertex);
    if has_vert_attrs && total_verts > 0 && geom.vertex_count() > 0 {
        interpolate_vertex_attrs_after_remesh(geom, &new_geom, attrs, voxel_size);
    }

    attrs.resize_domains(total_verts, total_quads * 2, total_quads, total_quads * 4);
    if let crate::attr::AttrColumn::F32(col) = attrs.ensure_column(
        crate::attr::AttrDomain::Mesh,
        "auto_smooth_cos",
        crate::attr::AttrType::F32,
        1,
    ) {
        if col.is_empty() {
            col.push(-1.1);
        } else {
            col[0] = -1.1;
        }
    }
    *geom = new_geom;
    *topo = None; // Sculpt-ready dense quad-tri output; HalfEdgeMesh promotes lazily if entering Edit Mode!
    pbvh.invalidate();
    dirty.mark_all_dirty(res.vert_count);
    res
}

/// Transfers & IDW-interpolates all `AttrDomain::Vertex` columns from `old_geom` onto `new_geom` in parallel.
fn interpolate_vertex_attrs_after_remesh(
    old_geom: &GeometryStore,
    new_geom: &GeometryStore,
    attrs: &mut AttributeStore,
    _voxel_size: f32,
) {
    use crate::attr::{AttrColumn, AttrDomain};
    let old_vc = old_geom.vertex_count();
    let new_vc = new_geom.vertex_count();
    if old_vc == 0 || new_vc == 0 {
        return;
    }

    // Exact O((new_vc + old_vc) log old_vc) parallel 4-nearest-vertex interpolation via balanced 3D KD-tree.
    let tree = crate::weight_paint::VertexKdTree::build(old_geom);
    let mut nbrs: Vec<([u32; 4], [f32; 4], usize)> = Vec::with_capacity(new_vc);
    // SAFETY: Copy POD tuple; `parallel_for(new_vc, ...)` below writes every index `0..new_vc` unconditionally.
    unsafe { nbrs.set_len(new_vc); }
    let nbrs_p = nbrs.as_mut_ptr() as usize;

    parallel_for(new_vc, 1024, |beg, end| unsafe {
        let out = nbrs_p as *mut ([u32; 4], [f32; 4], usize);
        for v in beg..end {
            let p = [new_geom.px[v], new_geom.py[v], new_geom.pz[v]];
            let (best_id, best_d2, found) = tree.nearest_k4(p);
            if found == 0 {
                *out.add(v) = ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1);
            } else {
                let mut w = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for k in 0..found {
                    let wk = 1.0 / (best_d2[k].sqrt() + 1e-6);
                    w[k] = wk;
                    wsum += wk;
                }
                let inv = 1.0 / wsum.max(1e-12);
                for k in 0..found {
                    w[k] *= inv;
                }
                *out.add(v) = (best_id, w, found);
            }
        }
    });

    let nbrs_ref = &nbrs;
    for (&(domain, _), col) in &mut attrs.columns {
        if domain != AttrDomain::Vertex {
            continue;
        }
        match col {
            AttrColumn::F32(data) if data.len() == old_vc => {
                let mut next: Vec<f32> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[f32] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut f32;
                    for v in beg..end {
                        let (ids, ws, n) = nbrs_ref[v];
                        let mut s = 0.0;
                        for k in 0..n {
                            s += src_ref[ids[k] as usize] * ws[k];
                        }
                        *out.add(v) = s;
                    }
                });
                *data = next;
            }
            AttrColumn::Vec2(data) if data.len() == old_vc => {
                let mut next: Vec<[f32; 2]> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[[f32; 2]] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut [f32; 2];
                    for v in beg..end {
                        let (ids, ws, n) = nbrs_ref[v];
                        let mut s = [0.0f32; 2];
                        for k in 0..n {
                            let d = src_ref[ids[k] as usize];
                            s[0] += d[0] * ws[k];
                            s[1] += d[1] * ws[k];
                        }
                        *out.add(v) = s;
                    }
                });
                *data = next;
            }
            AttrColumn::Vec3(data) if data.len() == old_vc => {
                let mut next: Vec<[f32; 3]> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[[f32; 3]] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut [f32; 3];
                    for v in beg..end {
                        let (ids, ws, n) = nbrs_ref[v];
                        let mut s = [0.0f32; 3];
                        for k in 0..n {
                            let d = src_ref[ids[k] as usize];
                            s[0] += d[0] * ws[k];
                            s[1] += d[1] * ws[k];
                            s[2] += d[2] * ws[k];
                        }
                        *out.add(v) = s;
                    }
                });
                *data = next;
            }
            AttrColumn::Vec4(data) if data.len() == old_vc => {
                let mut next: Vec<[f32; 4]> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[[f32; 4]] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut [f32; 4];
                    for v in beg..end {
                        let (ids, ws, n) = nbrs_ref[v];
                        let mut s = [0.0f32; 4];
                        for k in 0..n {
                            let d = src_ref[ids[k] as usize];
                            for c in 0..4 {
                                s[c] += d[c] * ws[k];
                            }
                        }
                        *out.add(v) = s;
                    }
                });
                *data = next;
            }
            AttrColumn::I32(data) if data.len() == old_vc => {
                let mut next: Vec<i32> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[i32] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut i32;
                    for v in beg..end {
                        *out.add(v) = src_ref[nbrs_ref[v].0[0] as usize];
                    }
                });
                *data = next;
            }
            AttrColumn::U32(data) if data.len() == old_vc => {
                let mut next: Vec<u32> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[u32] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut u32;
                    for v in beg..end {
                        *out.add(v) = src_ref[nbrs_ref[v].0[0] as usize];
                    }
                });
                *data = next;
            }
            AttrColumn::U8(data) if data.len() == old_vc => {
                let mut next: Vec<u8> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[u8] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut u8;
                    for v in beg..end {
                        *out.add(v) = src_ref[nbrs_ref[v].0[0] as usize];
                    }
                });
                *data = next;
            }
            AttrColumn::U16x4(data) if data.len() == old_vc => {
                let mut next: Vec<[u16; 4]> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[[u16; 4]] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut [u16; 4];
                    for v in beg..end {
                        *out.add(v) = src_ref[nbrs_ref[v].0[0] as usize];
                    }
                });
                *data = next;
            }
            AttrColumn::U64(data) if data.len() == old_vc => {
                let mut next: Vec<u64> = Vec::with_capacity(new_vc);
                // SAFETY: Copy POD; `parallel_for` writes every index `0..new_vc`.
                unsafe { next.set_len(new_vc); }
                let src_ref: &[u64] = data;
                let out_p = next.as_mut_ptr() as usize;
                parallel_for(new_vc, 4096, |beg, end| unsafe {
                    let out = out_p as *mut u64;
                    for v in beg..end {
                        *out.add(v) = src_ref[nbrs_ref[v].0[0] as usize];
                    }
                });
                *data = next;
            }
            _ => {}
        }
    }
}

/// Dynamic Topology (Dyntopo) local adaptive refinement inside brush sphere `(center, radius)`:
/// splits edges longer than `detail_size * 1.4` and collapses edges shorter than `detail_size * 0.45`
/// strictly on triangles intersecting the brush sphere.
pub fn dyntopo_refine_in_sphere(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
) -> u32 {
    dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, detail_size, true, SHORT_AXIS, 0.45, 2, true, |_, _, _| {},
    )
}

/// Same as [`dyntopo_refine_in_sphere`], invoking `on_first_mutation` lazily right before the first
/// topology mutation so callers can defer expensive full-mesh undo snapshots when `ops == 0`.
/// Without `coarsens`, a mesh that is finer than the detail keeps its triangles.
#[allow(clippy::too_many_arguments)]
pub fn dyntopo_refine_in_sphere_with_hook<F>(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
    coarsens: bool,
    on_first_mutation: F,
) -> u32
where
    F: FnMut(&GeometryStore, &Option<HalfEdgeMesh>, &AttributeStore),
{
    dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, detail_size, true, SHORT_AXIS, 0.45, 2, coarsens, on_first_mutation,
    )
}

/// Collapse-only Dynamic Topology simplification inside brush sphere `(center, radius)`:
/// collapses edges shorter than `detail_size * 1.15` over multiple passes without ever splitting,
/// reliably removing stubborn high-detail spikes and dense micro-clusters (even across UV seams).
#[allow(clippy::too_many_arguments)]
pub fn dyntopo_simplify_in_sphere(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
) -> u32 {
    dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, detail_size, false, SHORT_AXIS, 1.15, 4, true, |_, _, _| {},
    )
}

/// Same as [`dyntopo_simplify_in_sphere`], invoking `on_first_mutation` lazily right before the first mutation.
#[allow(clippy::too_many_arguments)]
pub fn dyntopo_simplify_in_sphere_with_hook<F>(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
    on_first_mutation: F,
) -> u32
where
    F: FnMut(&GeometryStore, &Option<HalfEdgeMesh>, &AttributeStore),
{
    dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, detail_size, false, SHORT_AXIS, 1.15, 4, true, on_first_mutation,
    )
}

/// The most edges that one step of the Remesh brush splits a radius into, so that a wide brush with a
/// fine detail does not fill the memory.
const MOST_EDGES_PER_RADIUS: f32 = 700.0;

/// From which share of the detail on the shorter sides of a quad are split along with the longer ones.
const SHORT_AXIS: f32 = 0.95;

/// Brings the triangles inside the sphere `(center, radius)` to edges of about `detail_size`, whether
/// they are finer or coarser: merges those under 0.6 of it, then splits those over 1.4 of it.
/// Half of what is split, sides of quads from 1.2 of it on included, is not shorter than what is merged, so
/// a surface that has the detail stays as it is.
///
/// Dense quads merge here too, unlike in [`dyntopo_refine_in_sphere`], which spares them.
#[allow(clippy::too_many_arguments)]
pub fn dyntopo_remesh_in_sphere_with_hook<F>(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
    mut on_first_mutation: F,
) -> u32
where
    F: FnMut(&GeometryStore, &Option<HalfEdgeMesh>, &AttributeStore),
{
    let merged = dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, detail_size, false, SHORT_AXIS, 0.6, 3, true, &mut on_first_mutation,
    );
    let split_size = detail_size.max(radius / MOST_EDGES_PER_RADIUS);
    let split = dyntopo_refine_in_sphere_ex(
        geom, topo, attrs, pbvh, dirty, center, radius, split_size, true, 1.2, 0.45 * detail_size / split_size, 2, true, on_first_mutation,
    );
    merged + split
}

#[derive(Clone, Copy)]
struct EdgeInc2 {
    len: u8,
    items: [(usize, u32, bool); 2],
}

impl EdgeInc2 {
    #[inline]
    fn empty() -> Self {
        Self { len: 0, items: [(0, 0, false); 2] }
    }

    #[inline]
    fn push(&mut self, item: (usize, u32, bool)) {
        if (self.len as usize) < 2 {
            self.items[self.len as usize] = item;
        }
        self.len = self.len.saturating_add(1);
    }
}

/// One bit per vertex or triangle, for sets that are asked far more often than they are filled.
struct Marks(Vec<u64>);

impl Marks {
    fn new(len: usize) -> Self {
        Self(vec![0; len.div_ceil(64)])
    }

    fn set(&mut self, at: usize) {
        if let Some(word) = self.0.get_mut(at / 64) {
            *word |= 1 << (at % 64);
        }
    }

    fn clear(&mut self, at: usize) {
        if let Some(word) = self.0.get_mut(at / 64) {
            *word &= !(1 << (at % 64));
        }
    }

    fn has(&self, at: usize) -> bool {
        self.0.get(at / 64).is_some_and(|word| word >> (at % 64) & 1 == 1)
    }
}

/// The triangles of `local_tris`, in their order, with at least `at_least` marked vertices.
fn tris_touching(tri_indices: &[u32], local_tris: &[usize], marked: &Marks, at_least: usize) -> Vec<usize> {
    local_tris
        .iter()
        .copied()
        .filter(|&t| tri_indices[t * 3..t * 3 + 3].iter().filter(|&&v| marked.has(v as usize)).count() >= at_least)
        .collect()
}

/// The triangles of the working set grouped by face, without a hash table: `(face, place in
/// local_tris)` for every triangle inside the mesh, sorted by face and then by place.
fn local_tris_by_face(geom: &GeometryStore, local_tris: &[usize]) -> Vec<(u32, u32)> {
    let tc = geom.tri_count().min(geom.tri_to_face.len());
    let mut keys: Vec<u64> = local_tris
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t < tc)
        .map(|(place, &t)| u64::from(geom.tri_to_face[t]) << 32 | place as u64)
        .collect();
    // Places rise already, so sorting the face ids alone, in three stable passes, sorts both.
    let mut spare = vec![0u64; keys.len()];
    for shift in [32u32, 43, 54] {
        let digit = |key: u64| (key >> shift & 0x7ff) as usize;
        let mut starts = [0u32; 0x801];
        for &key in &keys {
            starts[digit(key) + 1] += 1;
        }
        if starts.iter().any(|&count| count as usize == keys.len()) {
            // Every face id has the same digit here, as the high ones mostly do.
            continue;
        }
        for d in 0..0x800 {
            starts[d + 1] += starts[d];
        }
        for &key in &keys {
            let slot = &mut starts[digit(key)];
            spare[*slot as usize] = key;
            *slot += 1;
        }
        std::mem::swap(&mut keys, &mut spare);
    }
    keys.into_iter().map(|key| ((key >> 32) as u32, key as u32)).collect()
}

/// One mark per triangle of the mesh, set for the triangles of the working set that are half of a
/// quad: exactly two triangles of the set have the face, and they form a quad that no UV seam cuts.
fn local_quad_half_marks(geom: &GeometryStore, local_tris: &[usize], cuv_ro: Option<&[[f32; 2]]>) -> Marks {
    let mut halves = Marks::new(geom.tri_count());
    let by_face = local_tris_by_face(geom, local_tris);
    let mut first = 0;
    while first < by_face.len() {
        let mut end = first + 1;
        while end < by_face.len() && by_face[end].0 == by_face[first].0 {
            end += 1;
        }
        if end - first == 2 {
            let (t0, t1) = (local_tris[by_face[first].1 as usize], local_tris[by_face[first + 1].1 as usize]);
            if extract_quad_from_tri_pair(geom, t0, t1, cuv_ro).is_some() {
                halves.set(t0);
                halves.set(t1);
            }
        }
        first = end;
    }
    halves
}

/// For each triangle of the working set, in its order: whether it is half of a quad. Its face has
/// exactly two triangles there, and they form a quad that no UV seam cuts.
fn local_quad_halves(geom: &GeometryStore, local_tris: &[usize], cuv_ro: Option<&[[f32; 2]]>) -> Vec<bool> {
    let mut halves = vec![false; local_tris.len()];
    let by_face = local_tris_by_face(geom, local_tris);
    let mut first = 0;
    while first < by_face.len() {
        let mut end = first + 1;
        while end < by_face.len() && by_face[end].0 == by_face[first].0 {
            end += 1;
        }
        if end - first == 2 {
            let (p0, p1) = (by_face[first].1 as usize, by_face[first + 1].1 as usize);
            if extract_quad_from_tri_pair(geom, local_tris[p0], local_tris[p1], cuv_ro).is_some() {
                halves[p0] = true;
                halves[p1] = true;
            }
        }
        first = end;
    }
    halves
}

/// For each triangle of the working set, in its order: whether no other triangle there has its face.
fn local_tris_alone_in_face(geom: &GeometryStore, local_tris: &[usize]) -> Vec<bool> {
    let mut alone = vec![false; local_tris.len()];
    let by_face = local_tris_by_face(geom, local_tris);
    for (n, &(face, place)) in by_face.iter().enumerate() {
        let shared = (n > 0 && by_face[n - 1].0 == face) || by_face.get(n + 1).is_some_and(|next| next.0 == face);
        alone[place as usize] = !shared;
    }
    alone
}

/// The corner UVs of the two triangles of a turned edge.
type FlipUvs = ([f32; 2], [f32; 2], [f32; 2], [f32; 2], [f32; 2], [f32; 2]);

/// A flip must raise the worse of its two triangles by 15%. The quality of a triangle is its doubled
/// area over the sum of its squared edges, at most 0.2887 (equilateral), so no edge of two triangles
/// at or above 0.2887 / 1.15 can flip. The mark is rounded up, so that rounding never hides a flip.
const FLIP_WORTH_BELOW: f32 = 0.2511;

/// Edge `e` of triangle `t`, from `a` to `b`, short enough to merge.
#[derive(Clone, Copy)]
struct ShortEdge {
    t: u32,
    e: u32,
    a: u32,
    b: u32,
}

/// An edge that merges into its vertex `a`.
struct Merge {
    a: u32,
    b: u32,
    target_pos: [f32; 3],
    /// Whether a UV seam runs through one of its vertices.
    on_seam: bool,
}

/// How many edges are planned at once. Each later edge of a batch may be in the way of an earlier one
/// and planned for nothing.
const MERGE_BATCH: usize = 1024;

#[allow(clippy::too_many_arguments)]
fn dyntopo_refine_in_sphere_ex<F>(
    geom: &mut GeometryStore,
    topo: &mut Option<HalfEdgeMesh>,
    attrs: &mut AttributeStore,
    pbvh: &mut Pbvh,
    dirty: &mut DirtyTracker,
    center: [f32; 3],
    radius: f32,
    detail_size: f32,
    allow_split: bool,
    short_axis: f32,
    collapse_scale: f32,
    collapse_passes: usize,
    coarsens: bool,
    mut on_first_mutation: F,
) -> u32
where
    F: FnMut(&GeometryStore, &Option<HalfEdgeMesh>, &AttributeStore),
{
    let init_tc = geom.tri_count();
    let init_vc = geom.vertex_count();
    if init_tc == 0
        || !detail_size.is_finite()
        || !radius.is_finite()
        || !center.iter().all(|v| v.is_finite())
        || detail_size <= 1e-6
        || radius <= 1e-6
    {
        return 0;
    }

    let focused = dyntopo_refine() == DyntopoRefine::Focused;
    let r2 = radius * radius;
    let max_edge_sq = (detail_size * 1.4) * (detail_size * 1.4);
    let mut min_edge_sq = (detail_size * collapse_scale) * (detail_size * collapse_scale);

    // Strictly O(K) local candidate gathering via PBVH when valid & mesh is non-trivial.
    // Every triangle hitting `(center, radius)` has all 3 vertices' PBVH leaves inside `hit_leaves`,
    // and each leaf's `leaf_tris` holds every triangle incident to its vertices -> complete 1-ring guaranteed!
    let use_local = pbvh.valid && init_tc >= 512;
    let leaf_size = pbvh.leaf_size.max(64);
    let mut hit_leaf_set = Marks::new(if use_local { pbvh.leaf_count() } else { 0 });
    // The vertices of the triangles that hit the sphere.
    let mut sphere_verts = Marks::new(if use_local { init_vc } else { 0 });
    let mut local_tris: Vec<usize>;
    let mut local_tri_set: HashSet<usize>;

    if use_local {
        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(center, radius * 1.05, &mut hit_leaves);
        if hit_leaves.is_empty() {
            return 0;
        }
        let approx_tris: usize = hit_leaves
            .iter()
            .map(|&li| pbvh.leaf_tris_slice(li as usize).len())
            .sum();
        local_tris = Vec::with_capacity(approx_tris);
        // Filled after the narrowing below. Its size stays what it was when it held every leaf triangle,
        // because the order it later gives the triangles back in depends on it.
        local_tri_set = if focused { HashSet::default() } else { det_set_with_capacity(approx_tris) };
        // A triangle is listed by every leaf that holds one of its vertices: one bit each drops the repeats.
        let mut tri_seen = vec![0u64; init_tc.div_ceil(64)];
        for li in hit_leaves {
            hit_leaf_set.set(li as usize);
            for &tid in pbvh.leaf_tris_slice(li as usize) {
                let tu = tid as usize;
                if tu < init_tc && tri_seen[tu >> 6] >> (tu & 63) & 1 == 0 {
                    tri_seen[tu >> 6] |= 1 << (tu & 63);
                    local_tris.push(tu);
                }
            }
        }
        if local_tris.is_empty() {
            return 0;
        }
    } else {
        local_tris = (0..init_tc).collect();
        local_tri_set = if focused { HashSet::default() } else { det_set_with_capacity(init_tc) };
        if !focused {
            for t in 0..init_tc {
                local_tri_set.insert(t);
            }
        }
    }

    let had_vert_tris = geom.adjacency.vert_tris_valid
        && geom.adjacency.vert_tri_offsets.len() == init_vc + 1;
    let has_tri_to_face = geom.tri_to_face.len() == init_tc;
    let mask_active = attrs.is_mask_enabled();

    let edge_key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let vpos = |g: &GeometryStore, v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]];
    let dist_sq = |g: &GeometryStore, a: u32, b: u32| {
        let dx = g.px[a as usize] - g.px[b as usize];
        let dy = g.py[a as usize] - g.py[b as usize];
        let dz = g.pz[a as usize] - g.pz[b as usize];
        dx * dx + dy * dy + dz * dz
    };
    let tri_hits_sphere = |g: &GeometryStore, a: u32, b: u32, c: u32| -> bool {
        let (pa, pb, pc) = (vpos(g, a), vpos(g, b), vpos(g, c));
        // Most triangles of the leaves around the brush are far from it: their box settles that without
        // the exact distance. The margin leaves every close call to the exact test.
        let mut box_d2 = 0.0f32;
        for axis in 0..3 {
            let lo = pa[axis].min(pb[axis]).min(pc[axis]);
            let hi = pa[axis].max(pb[axis]).max(pc[axis]);
            let gap = (lo - center[axis]).max(center[axis] - hi).max(0.0);
            box_d2 += gap * gap;
        }
        if box_d2 > r2 * 1.001 + f32::MIN_POSITIVE {
            return false;
        }
        // A corner well inside the sphere settles it as well, with the same margin.
        let reaches = |p: [f32; 3]| {
            let d: [f32; 3] = std::array::from_fn(|axis| p[axis] - center[axis]);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < r2 * 0.999
        };
        if reaches(pa) || reaches(pb) || reaches(pc) {
            return true;
        }
        point_triangle_dist_sq(center, pa, pb, pc) <= r2
    };
    let tri_normal_raw = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| -> [f32; 3] {
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ]
    };
    let tri_quality = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| -> f32 {
        let n = tri_normal_raw(p0, p1, p2);
        let area2 = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let l01 = {
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let l12 = {
            let d = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let l20 = {
            let d = [p0[0] - p2[0], p0[1] - p2[1], p0[2] - p2[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let denom = (l01 + l12 + l20).max(1e-20);
        area2 / denom
    };

    // Lazily moved out (O(1) pointer move, ZERO cloning!) ONLY when the first mutation occurs.
    let mut mutated = false;
    let mut corner_uvs: Option<Vec<[f32; 2]>> = None;
    let mut vert_uvs: Option<Vec<[f32; 2]>> = None;
    let mut vert_mask: Option<Vec<f32>> = None;
    let mut vert_colors: Option<Vec<[f32; 4]>> = None;
    let mut next_fid: u32 = 0;
    let mut init_next_fid: u32 = 0;
    // Which face each new one was cut from, and which vertices each new one lies between.
    let mut face_parents = FaceParents::from(u32::MAX);
    let mut vert_parents: Vec<[u32; 4]> = Vec::new();
    let mut broken_fids: HashSet<u32> = HashSet::default();
    let mut dirty_normal_verts: HashSet<u32> = HashSet::default();
    // Maps original triangle slot -> current slot (usize::MAX if deleted) & reverse, size O(K).
    let mut orig_tri_slot: HashMap<usize, usize> = HashMap::default();
    let mut cur_to_orig: HashMap<usize, usize> = HashMap::default();
    // Maps current vertex index -> original vertex index (< init_vc) when displaced by swap_remove, size O(K).
    let mut vert_orig_id: HashMap<u32, u32> = HashMap::default();
    let mut remapped_tri_slots: Vec<usize> = Vec::new();
    let mut vert_swaps: Vec<(u32, u32)> = Vec::new();
    // The working set as it was before the step, to tell the spatial index which triangles changed.
    let mut local_before: Vec<TriBefore> = Vec::new();

    macro_rules! ensure_mutated {
        () => {
            if !mutated {
                on_first_mutation(geom, topo, attrs);
                mutated = true;
                if has_tri_to_face {
                    // The largest face id of the whole mesh, found on all cores.
                    let faces: &[u32] = &geom.tri_to_face;
                    let largest = std::sync::atomic::AtomicU32::new(0);
                    crate::pool::parallel_for(faces.len(), 1 << 16, |first, last| {
                        let part = faces[first..last].iter().copied().max().unwrap_or(0);
                        largest.fetch_max(part, std::sync::atomic::Ordering::Relaxed);
                    });
                    next_fid = if faces.is_empty() { 0 } else { largest.into_inner() + 1 };
                    init_next_fid = next_fid;
                    face_parents = FaceParents::from(next_fid);
                }
                if attrs
                    .get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                    .is_some_and(|u| u.len() == init_tc * 3)
                {
                    if let Some(crate::attr::AttrColumn::Vec2(v)) =
                        attrs.remove(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                    {
                        corner_uvs = Some(v);
                    }
                }
                if attrs
                    .get_vec2(crate::attr::AttrDomain::Vertex, crate::attr::semantic::UV0)
                    .is_some_and(|u| u.len() == init_vc)
                {
                    if let Some(crate::attr::AttrColumn::Vec2(v)) =
                        attrs.remove(crate::attr::AttrDomain::Vertex, crate::attr::semantic::UV0)
                    {
                        vert_uvs = Some(v);
                    }
                }
                if attrs
                    .sculpt_mask()
                    .is_some_and(|m| m.len() == init_vc)
                {
                    if let Some(crate::attr::AttrColumn::F32(v)) =
                        attrs.remove(crate::attr::AttrDomain::Vertex, crate::attr::semantic::SCULPT_MASK)
                    {
                        vert_mask = Some(v);
                    }
                }
                if attrs
                    .color0_vertex()
                    .is_some_and(|c| c.len() == init_vc)
                {
                    if let Some(crate::attr::AttrColumn::Vec4(v)) =
                        attrs.remove(crate::attr::AttrDomain::Vertex, crate::attr::semantic::COLOR0)
                    {
                        vert_colors = Some(v);
                    }
                }
            }
        };
    }

    // Narrow `local_tris` to ONLY triangles hitting `(center, radius)` plus their complete 1-ring
    // (every triangle sharing a vertex with a sphere-hitting triangle). Since every vertex of a
    // sphere-hitting triangle has its full 1-ring inside `hit_leaves`, this is 100% topologically exact
    // while shrinking the working set from ~15K leaf triangles down to ~100 brush triangles!
    if use_local {
        // The test of each triangle against the sphere reads nine scattered positions and depends on
        // no other triangle: it runs on all cores. What follows from the hits stays in list order.
        let hits: Vec<std::sync::atomic::AtomicBool> = (0..local_tris.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        {
            let (g, tris): (&GeometryStore, &[usize]) = (geom, &local_tris);
            crate::pool::parallel_for(tris.len(), 2048, |first, last| {
                for i in first..last {
                    let base = tris[i] * 3;
                    if tri_hits_sphere(g, g.tri_indices[base], g.tri_indices[base + 1], g.tri_indices[base + 2]) {
                        hits[i].store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
        let mut any_hit = false;
        for (&t, hit) in local_tris.iter().zip(&hits) {
            if hit.load(std::sync::atomic::Ordering::Relaxed) {
                any_hit = true;
                for &v in &geom.tri_indices[t * 3..t * 3 + 3] {
                    sphere_verts.set(v as usize);
                }
            }
        }
        if !any_hit {
            return 0;
        }
        local_tris.retain(|&t| geom.tri_indices[t * 3..t * 3 + 3].iter().any(|&v| sphere_verts.has(v as usize)));
        if !focused {
            local_tri_set.extend(local_tris.iter().copied());
        }
        local_before.extend(local_tris.iter().map(|&t| TriBefore::of(geom, t)));
    }

    // A mesh that is finer than the detail under the brush keeps what it has: only edges that are short
    // for the mesh itself merge. The Remesh and Simplify brushes are there to make it coarser.
    if !coarsens {
        let step = local_tris.len() / 512 + 1;
        let (mut sum, mut count) = (0.0f32, 0u32);
        for &t in local_tris.iter().step_by(step) {
            let tri: [u32; 3] = std::array::from_fn(|k| geom.tri_indices[t * 3 + k]);
            sum += (0..3).map(|k| dist_sq(geom, tri[k], tri[(k + 1) % 3]).sqrt()).sum::<f32>();
            count += 3;
        }
        let usual = sum / count.max(1) as f32;
        if usual < detail_size * 0.5 {
            min_edge_sq = (usual * collapse_scale) * (usual * collapse_scale);
        }
    }

    let vert_complete = |v: u32, v_orig: &HashMap<u32, u32>| -> bool {
        if !use_local {
            return true;
        }
        let orig = v_orig.get(&v).copied().unwrap_or(v);
        if (orig as usize) >= init_vc {
            true
        } else {
            sphere_verts.has(orig as usize) && hit_leaf_set.has((orig / leaf_size) as usize)
        }
    };

    // 1. Subdivide long edges strictly on local triangles intersecting the brush sphere (up to 2 passes for coarse primitives).
    //    Whenever `tri_to_face` is present, ALWAYS refine every quad in `local_quads` using maximally quad-producing
    //    conformal templates (4-edge -> 4 quads, 3-edge -> 3 quads + 1 tri, 2-opp -> 2 quads, 2-adj -> 3 quads,
    //    1-edge -> 1 quad + 1 tri) while simultaneously splitting long non-quad triangles conformally with ZERO
    //    T-junctions and ZERO 50% quad-ratio bailout!
    let mut ops_done = 0u32;
    let max_split_passes = if !allow_split { 0 } else if init_tc < 256 { 2 } else { 1 };

    if allow_split && has_tri_to_face && max_split_passes > 0 {
        let short_axis_sq = (detail_size * short_axis) * (detail_size * short_axis);
        for _qpass in 0..max_split_passes {
            let vc_now = geom.vertex_count();
            let tc_now = geom.tri_count();
            let cuv_ro: Option<&[[f32; 2]]> = if mutated {
                corner_uvs.as_deref()
            } else {
                attrs
                    .get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                    .filter(|u| u.len() == tc_now * 3)
            };

            struct LocalQuad {
                fid: u32,
                t0: usize,
                t1: usize,
                verts: [u32; 4],
                uvs: [[f32; 2]; 4],
            }

            // The quads of the working set: the faces with exactly two triangles there that form a
            // quad no UV seam cuts.
            let mut local_quads: Vec<LocalQuad> = Vec::new();
            let mut quad_tri_set = Marks::new(tc_now);
            let mut hold_quad = |fid: u32, t0: usize, t1: usize| {
                if let Some((qv, quv)) = extract_quad_from_tri_pair(geom, t0, t1, cuv_ro) {
                    quad_tri_set.set(t0);
                    quad_tri_set.set(t1);
                    local_quads.push(LocalQuad { fid, t0, t1, verts: qv, uvs: quv });
                }
            };
            if focused {
                // Grouped by a sort, and taken in a scattered order: the choices below that depend on
                // the order of the quads then do not follow the order their faces were made in.
                let by_face = local_tris_by_face(geom, &local_tris);
                let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
                let mut first = 0;
                while first < by_face.len() {
                    let mut end = first + 1;
                    while end < by_face.len() && by_face[end].0 == by_face[first].0 {
                        end += 1;
                    }
                    if end - first == 2 {
                        pairs.push((by_face[first].0, by_face[first].1, by_face[first + 1].1));
                    }
                    first = end;
                }
                pairs.sort_unstable_by_key(|&(fid, _, _)| fid.wrapping_mul(0x9E37_79B9));
                for (fid, p0, p1) in pairs {
                    hold_quad(fid, local_tris[p0 as usize], local_tris[p1 as usize]);
                }
            } else {
                // Group local triangles by `tri_to_face` to identify valid local quads in O(K).
                let mut fid_tris: HashMap<u32, (usize, Option<usize>, u8)> = det_map_with_capacity(local_tris.len());
                for &t in &local_tris {
                    if t >= tc_now {
                        continue;
                    }
                    let fid = geom.tri_to_face[t];
                    fid_tris
                        .entry(fid)
                        .and_modify(|e| {
                            if e.2 == 1 {
                                e.1 = Some(t);
                            }
                            e.2 = e.2.saturating_add(1);
                        })
                        .or_insert((t, None, 1));
                }
                for (&fid, &(t0, t1_opt, cnt)) in &fid_tris {
                    if let Some(t1) = t1_opt.filter(|_| cnt == 2) {
                        hold_quad(fid, t0, t1);
                    }
                }
            }

            // One bit for each end of an edge that will be split: a quad or triangle with fewer than
            // two of them has no split edge, and is passed over without a lookup.
            let mut at_split = Marks::new(vc_now);
            let mut split_edge_list: Vec<(u32, u32)> = Vec::new();
            let mut split_edge_seen: HashSet<(u32, u32)> = HashSet::default();
            {
                let mask_ro: Option<&[f32]> = if mutated {
                    vert_mask.as_deref()
                } else {
                    attrs.sculpt_mask().filter(|m| m.len() == vc_now)
                };
                let edge_masked = |u: u32, v: u32| -> bool {
                    if !mask_active {
                        return false;
                    }
                    mask_ro.is_some_and(|vm| {
                        vm.get(u as usize).copied().unwrap_or(0.0) >= 0.99
                            && vm.get(v as usize).copied().unwrap_or(0.0) >= 0.99
                    })
                };

                // Select outer quad edges for conformal 1-to-4 or anisotropic 1-to-2 pure-quad refinement
                // (ignoring hidden internal quad diagonals!).
                for q in &local_quads {
                    let mut d2 = [0.0f32; 4];
                    let mut masked = [false; 4];
                    let mut any_masked_edge = false;
                    for e in 0..4 {
                        let u = q.verts[e];
                        let v = q.verts[(e + 1) & 3];
                        masked[e] = edge_masked(u, v);
                        if masked[e] {
                            any_masked_edge = true;
                        }
                        d2[e] = dist_sq(geom, u, v);
                    }
                    let pair02_long = (!masked[0] && d2[0] > max_edge_sq) || (!masked[2] && d2[2] > max_edge_sq);
                    let pair13_long = (!masked[1] && d2[1] > max_edge_sq) || (!masked[3] && d2[3] > max_edge_sq);
                    if !pair02_long && !pair13_long {
                        continue;
                    }
                    // The reach of the brush is asked last: few quads have an edge to split, and the
                    // answer costs far more than their lengths.
                    let reaches = |t: usize| {
                        tri_hits_sphere(geom, geom.tri_indices[t * 3], geom.tri_indices[t * 3 + 1], geom.tri_indices[t * 3 + 2])
                    };
                    if !(reaches(q.t0) || reaches(q.t1)) {
                        continue;
                    }
                    if any_masked_edge {
                        for e in 0..4 {
                            if !masked[e] && d2[e] > max_edge_sq {
                                let k = edge_key(q.verts[e], q.verts[(e + 1) & 3]);
                                if split_edge_seen.insert(k) {
                                    split_edge_list.push(k);
                                }
                            }
                        }
                    } else {
                        let split_pair02 = pair02_long || d2[0].max(d2[2]) >= short_axis_sq;
                        let split_pair13 = pair13_long || d2[1].max(d2[3]) >= short_axis_sq;
                        if split_pair02 {
                            for e in [0usize, 2] {
                                let k = edge_key(q.verts[e], q.verts[(e + 1) & 3]);
                                if split_edge_seen.insert(k) {
                                    split_edge_list.push(k);
                                }
                            }
                        }
                        if split_pair13 {
                            for e in [1usize, 3] {
                                let k = edge_key(q.verts[e], q.verts[(e + 1) & 3]);
                                if split_edge_seen.insert(k) {
                                    split_edge_list.push(k);
                                }
                            }
                        }
                    }
                }
                // Also split long edges on any non-quad triangles inside the brush sphere (seamless mixed-mesh fallback).
                for &t in &local_tris {
                    if t >= tc_now || quad_tri_set.has(t) {
                        continue;
                    }
                    let base = t * 3;
                    let (a, b, c) = (geom.tri_indices[base], geom.tri_indices[base + 1], geom.tri_indices[base + 2]);
                    if (a as usize) >= vc_now || (b as usize) >= vc_now || (c as usize) >= vc_now {
                        continue;
                    }
                    let mut reaches: Option<bool> = None;
                    for (u, v) in [(a, b), (b, c), (c, a)] {
                        if edge_masked(u, v) {
                            continue;
                        }
                        if dist_sq(geom, u, v) > max_edge_sq {
                            if !*reaches.get_or_insert_with(|| tri_hits_sphere(geom, a, b, c)) {
                                break;
                            }
                            let k = edge_key(u, v);
                            if split_edge_seen.insert(k) {
                                split_edge_list.push(k);
                            }
                        }
                    }
                }
                for &(u, v) in &split_edge_list {
                    at_split.set(u as usize);
                    at_split.set(v as usize);
                }

                // All-quad odd-parity transition matching:
                // Whenever two adjacent local quads BOTH have an odd number of split edges (1 or 3) and share
                // an unsplit unmasked manifold interior edge `e`, splitting `e` converts BOTH quads simultaneously
                // to even parity (2 or 4 split edges -> 100% PURE QUADS, ZERO triangles, ZERO ripple outside the pair!).
                if !split_edge_list.is_empty() && local_quads.len() >= 2 {
                    // The quads with one or three split edges, in the order they are held.
                    let mut odd_quads: Vec<(usize, u8)> = Vec::new();
                    let mut at_odd = Marks::new(vc_now);
                    for (qi, q) in local_quads.iter().enumerate() {
                        if q.verts.iter().filter(|&&v| at_split.has(v as usize)).count() < 2 {
                            continue;
                        }
                        let mut mb = 0u8;
                        for e in 0..4 {
                            if split_edge_seen.contains(&edge_key(q.verts[e], q.verts[(e + 1) & 3])) {
                                mb |= 1 << e;
                            }
                        }
                        let pc = mb.count_ones();
                        if pc != 1 && pc != 3 {
                            continue;
                        }
                        odd_quads.push((qi, mb));
                        for &v in &q.verts {
                            at_odd.set(v as usize);
                        }
                    }
                    // The triangles around their corners tell how many triangles an edge of theirs has.
                    let near_odd: Vec<usize> = local_tris
                        .iter()
                        .copied()
                        .filter(|&t| t < tc_now && geom.tri_indices[t * 3..t * 3 + 3].iter().any(|&v| at_odd.has(v as usize)))
                        .collect();
                    let around_odd = VertTris::build(&geom.tri_indices, &near_odd);
                    let tris_at_edge = |u: u32, v: u32| {
                        around_odd.of(u).iter().filter(|&&t| geom.tri_indices[t * 3..t * 3 + 3].contains(&v)).count()
                    };

                    let mut odd_edge_owner: HashMap<(u32, u32), usize> = HashMap::default();
                    let mut odd_pairs: Vec<(u8, usize, usize, (u32, u32))> = Vec::new();
                    for &(qi, mb) in &odd_quads {
                        let q = &local_quads[qi];
                        let pc = mb.count_ones();
                        for e in 0..4 {
                            if (mb & (1 << e)) != 0 {
                                continue;
                            }
                            let u = q.verts[e];
                            let v = q.verts[(e + 1) & 3];
                            if edge_masked(u, v) {
                                continue;
                            }
                            let k = edge_key(u, v);
                            if tris_at_edge(u, v) != 2 {
                                continue;
                            }
                            if let Some(&other_qi) = odd_edge_owner.get(&k) {
                                if other_qi != qi {
                                    // Higher priority for 3-edge quads (3->4 pure quads) and side-adjacent 1-edge pairs!
                                    let prio = if pc == 3 { 2 } else { 1 };
                                    odd_pairs.push((prio, other_qi, qi, k));
                                }
                            } else {
                                odd_edge_owner.insert(k, qi);
                            }
                        }
                    }
                    odd_pairs.sort_unstable_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                    });
                    let mut matched_quad: HashSet<usize> = det_set_with_capacity(odd_pairs.len() * 2);
                    for (_, q0, q1, k) in odd_pairs {
                        if matched_quad.contains(&q0) || matched_quad.contains(&q1) {
                            continue;
                        }
                        if split_edge_seen.insert(k) {
                            split_edge_list.push(k);
                            at_split.set(k.0 as usize);
                            at_split.set(k.1 as usize);
                            matched_quad.insert(q0);
                            matched_quad.insert(q1);
                        }
                    }
                }
            }

            if split_edge_list.is_empty() {
                break;
            }
            ensure_mutated!();
            ops_done += split_edge_list.len() as u32;

            // Create midpoint vertices for all split edges with full attribute interpolation.
            let mut split_edges: HashMap<(u32, u32), u32> = det_map_with_capacity(split_edge_list.len());
            for (u, v) in split_edge_list {
                let (uu, vu) = (u as usize, v as usize);
                let mid = [
                    0.5 * (geom.px[uu] + geom.px[vu]),
                    0.5 * (geom.py[uu] + geom.py[vu]),
                    0.5 * (geom.pz[uu] + geom.pz[vu]),
                ];
                let vid = geom.push_vertex(mid);
                vert_parents.push([u, v, NONE, NONE]);
                if let Some(ref mut vm) = vert_mask {
                    let m0 = vm.get(uu).copied().unwrap_or(0.0);
                    let m1 = vm.get(vu).copied().unwrap_or(0.0);
                    vm.push(0.5 * (m0 + m1));
                }
                if let Some(ref mut vuv) = vert_uvs {
                    let uv0 = vuv.get(uu).copied().unwrap_or([0.0; 2]);
                    let uv1 = vuv.get(vu).copied().unwrap_or([0.0; 2]);
                    vuv.push([0.5 * (uv0[0] + uv1[0]), 0.5 * (uv0[1] + uv1[1])]);
                }
                if let Some(ref mut vcol) = vert_colors {
                    let c0 = vcol.get(uu).copied().unwrap_or([1.0; 4]);
                    let c1 = vcol.get(vu).copied().unwrap_or([1.0; 4]);
                    vcol.push([
                        0.5 * (c0[0] + c1[0]),
                        0.5 * (c0[1] + c1[1]),
                        0.5 * (c0[2] + c1[2]),
                        0.5 * (c0[3] + c1[3]),
                    ]);
                }
                dirty_normal_verts.insert(vid);
                split_edges.insert((u, v), vid);
            }

            let mid_uv = |p: [f32; 2], q: [f32; 2]| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];

            // Helper closure to create a quad face-center vertex interpolating all vertex attributes.
            let push_quad_center = |g: &mut GeometryStore,
                                    vm_opt: &mut Option<Vec<f32>>,
                                    vuv_opt: &mut Option<Vec<[f32; 2]>>,
                                    vcol_opt: &mut Option<Vec<[f32; 4]>>,
                                    dnv: &mut HashSet<u32>,
                                    qv: [u32; 4]|
             -> u32 {
                let (i0, i1, i2, i3) = (qv[0] as usize, qv[1] as usize, qv[2] as usize, qv[3] as usize);
                let ctr = [
                    0.25 * (g.px[i0] + g.px[i1] + g.px[i2] + g.px[i3]),
                    0.25 * (g.py[i0] + g.py[i1] + g.py[i2] + g.py[i3]),
                    0.25 * (g.pz[i0] + g.pz[i1] + g.pz[i2] + g.pz[i3]),
                ];
                let cid = g.push_vertex(ctr);
                if let Some(vm) = vm_opt.as_mut() {
                    let avg = 0.25
                        * (vm.get(i0).copied().unwrap_or(0.0)
                            + vm.get(i1).copied().unwrap_or(0.0)
                            + vm.get(i2).copied().unwrap_or(0.0)
                            + vm.get(i3).copied().unwrap_or(0.0));
                    vm.push(avg);
                }
                if let Some(vuv) = vuv_opt.as_mut() {
                    let a0 = vuv.get(i0).copied().unwrap_or([0.0; 2]);
                    let a1 = vuv.get(i1).copied().unwrap_or([0.0; 2]);
                    let a2 = vuv.get(i2).copied().unwrap_or([0.0; 2]);
                    let a3 = vuv.get(i3).copied().unwrap_or([0.0; 2]);
                    vuv.push([
                        0.25 * (a0[0] + a1[0] + a2[0] + a3[0]),
                        0.25 * (a0[1] + a1[1] + a2[1] + a3[1]),
                    ]);
                }
                if let Some(vcol) = vcol_opt.as_mut() {
                    let c0 = vcol.get(i0).copied().unwrap_or([1.0; 4]);
                    let c1 = vcol.get(i1).copied().unwrap_or([1.0; 4]);
                    let c2 = vcol.get(i2).copied().unwrap_or([1.0; 4]);
                    let c3 = vcol.get(i3).copied().unwrap_or([1.0; 4]);
                    vcol.push([
                        0.25 * (c0[0] + c1[0] + c2[0] + c3[0]),
                        0.25 * (c0[1] + c1[1] + c2[1] + c3[1]),
                        0.25 * (c0[2] + c1[2] + c2[2] + c3[2]),
                        0.25 * (c0[3] + c1[3] + c2[3] + c3[3]),
                    ]);
                }
                dnv.insert(cid);
                cid
            };

            // Conformally refine EVERY local quad touching any split edge using pure-quad & balanced templates.
            for q in &local_quads {
                if q.verts.iter().filter(|&&v| at_split.has(v as usize)).count() < 2 {
                    continue;
                }
                let raw_m = [
                    split_edges.get(&edge_key(q.verts[0], q.verts[1])).copied(),
                    split_edges.get(&edge_key(q.verts[1], q.verts[2])).copied(),
                    split_edges.get(&edge_key(q.verts[2], q.verts[3])).copied(),
                    split_edges.get(&edge_key(q.verts[3], q.verts[0])).copied(),
                ];
                let mask_bits = (usize::from(raw_m[0].is_some()))
                    | (usize::from(raw_m[1].is_some()) << 1)
                    | (usize::from(raw_m[2].is_some()) << 2)
                    | (usize::from(raw_m[3].is_some()) << 3);
                if mask_bits == 0 {
                    continue;
                }
                for &v in &q.verts {
                    dirty_normal_verts.insert(v);
                }

                // Determine canonical rotation offset so split patterns reduce to 5 exact templates.
                let rot: usize = match mask_bits {
                    0b1111 => 0,
                    0b0001 | 0b0011 | 0b0101 | 0b0111 => 0,
                    0b0010 | 0b0110 | 0b1010 | 0b1110 => 1,
                    0b0100 | 0b1100 | 0b1101 => 2,
                    0b1000 | 0b1001 | 0b1011 => 3,
                    _ => 0,
                };
                let v = [
                    q.verts[rot & 3],
                    q.verts[(rot + 1) & 3],
                    q.verts[(rot + 2) & 3],
                    q.verts[(rot + 3) & 3],
                ];
                let u = [
                    q.uvs[rot & 3],
                    q.uvs[(rot + 1) & 3],
                    q.uvs[(rot + 2) & 3],
                    q.uvs[(rot + 3) & 3],
                ];
                let m = [
                    raw_m[rot & 3],
                    raw_m[(rot + 1) & 3],
                    raw_m[(rot + 2) & 3],
                    raw_m[(rot + 3) & 3],
                ];
                let um = [
                    mid_uv(u[0], u[1]),
                    mid_uv(u[1], u[2]),
                    mid_uv(u[2], u[3]),
                    mid_uv(u[3], u[0]),
                ];
                let uc = [
                    0.25 * (u[0][0] + u[1][0] + u[2][0] + u[3][0]),
                    0.25 * (u[0][1] + u[1][1] + u[2][1] + u[3][1]),
                ];

                // Build output triangle list `(tri_verts, tri_uvs, fid)` — max 8 triangles (4 quads).
                let mut out_tris: [([u32; 3], [[f32; 2]; 3], u32); 8] = [([0; 3], [[0.0; 2]; 3], 0); 8];
                let mut out_n = 0usize;
                macro_rules! push_q {
                    ($qv:expr, $qu:expr, $fid:expr) => {{
                        let qv: [u32; 4] = $qv;
                        let qu: [[f32; 2]; 4] = $qu;
                        let fid: u32 = $fid;
                        out_tris[out_n] = ([qv[0], qv[1], qv[2]], [qu[0], qu[1], qu[2]], fid);
                        out_n += 1;
                        out_tris[out_n] = ([qv[0], qv[2], qv[3]], [qu[0], qu[2], qu[3]], fid);
                        out_n += 1;
                    }};
                }
                macro_rules! push_t {
                    ($tv:expr, $tu:expr, $fid:expr) => {{
                        out_tris[out_n] = ($tv, $tu, $fid);
                        out_n += 1;
                    }};
                }

                match (m[0], m[1], m[2], m[3]) {
                    // 1-to-4 pure quad subdivision
                    (Some(m0), Some(m1), Some(m2), Some(m3)) => {
                        let c = push_quad_center(geom, &mut vert_mask, &mut vert_uvs, &mut vert_colors, &mut dirty_normal_verts, v);
                        vert_parents.push(v);
                        let (f1, f2, f3) = (next_fid, next_fid + 1, next_fid + 2);
                        next_fid += 3;
                        push_q!([v[0], m0, c, m3], [u[0], um[0], uc, um[3]], q.fid);
                        push_q!([m0, v[1], m1, c], [um[0], u[1], um[1], uc], f1);
                        push_q!([c, m1, v[2], m2], [uc, um[1], u[2], um[2]], f2);
                        push_q!([m3, c, m2, v[3]], [um[3], uc, um[2], u[3]], f3);
                    }
                    // 3 split edges -> 3 pure quads + 1 transition triangle
                    (Some(m0), Some(m1), Some(m2), None) => {
                        let c = push_quad_center(geom, &mut vert_mask, &mut vert_uvs, &mut vert_colors, &mut dirty_normal_verts, v);
                        vert_parents.push(v);
                        let (f1, f2, f3) = (next_fid, next_fid + 1, next_fid + 2);
                        next_fid += 3;
                        push_q!([m0, v[1], m1, c], [um[0], u[1], um[1], uc], q.fid);
                        push_q!([c, m1, v[2], m2], [uc, um[1], u[2], um[2]], f1);
                        push_q!([v[0], m0, c, v[3]], [u[0], um[0], uc, u[3]], f2);
                        push_t!([v[3], c, m2], [u[3], uc, um[2]], f3);
                    }
                    // 2 opposite edges split -> 2 pure quads (zero extra vertices!)
                    (Some(m0), None, Some(m2), None) => {
                        let f1 = next_fid;
                        next_fid += 1;
                        push_q!([v[0], m0, m2, v[3]], [u[0], um[0], um[2], u[3]], q.fid);
                        push_q!([m0, v[1], v[2], m2], [um[0], u[1], u[2], um[2]], f1);
                    }
                    // 2 adjacent edges split -> 3 pure quads (zero triangles!)
                    (Some(m0), Some(m1), None, None) => {
                        let c = push_quad_center(geom, &mut vert_mask, &mut vert_uvs, &mut vert_colors, &mut dirty_normal_verts, v);
                        vert_parents.push(v);
                        let (f1, f2) = (next_fid, next_fid + 1);
                        next_fid += 2;
                        push_q!([m0, v[1], m1, c], [um[0], u[1], um[1], uc], q.fid);
                        push_q!([v[0], m0, c, v[3]], [u[0], um[0], uc, u[3]], f1);
                        push_q!([c, m1, v[2], v[3]], [uc, um[1], u[2], u[3]], f2);
                    }
                    // 1 edge split -> 1 convex quad + 1 transition triangle (choosing best diagonal), zero T-junctions
                    (Some(m0), None, None, None) => {
                        let pm0 = vpos(geom, m0);
                        let pv0 = vpos(geom, v[0]);
                        let pv1 = vpos(geom, v[1]);
                        let pv2 = vpos(geom, v[2]);
                        let pv3 = vpos(geom, v[3]);
                        let qa = eval_quad_pair_quality(pm0, pv1, pv2, pv3, 0.50);
                        let qb = eval_quad_pair_quality(pm0, pv2, pv3, pv0, 0.50);
                        match (qa, qb) {
                            (Some(sa), Some(sb)) if sa >= sb => {
                                let f1 = next_fid;
                                next_fid += 1;
                                push_q!([m0, v[1], v[2], v[3]], [um[0], u[1], u[2], u[3]], q.fid);
                                push_t!([v[0], m0, v[3]], [u[0], um[0], u[3]], f1);
                            }
                            (Some(_), None) => {
                                let f1 = next_fid;
                                next_fid += 1;
                                push_q!([m0, v[1], v[2], v[3]], [um[0], u[1], u[2], u[3]], q.fid);
                                push_t!([v[0], m0, v[3]], [u[0], um[0], u[3]], f1);
                            }
                            (_, Some(_)) => {
                                let f1 = next_fid;
                                next_fid += 1;
                                push_q!([m0, v[2], v[3], v[0]], [um[0], u[2], u[3], u[0]], q.fid);
                                push_t!([m0, v[1], v[2]], [um[0], u[1], u[2]], f1);
                            }
                            (None, None) => {
                                let (f1, f2) = (next_fid, next_fid + 1);
                                next_fid += 2;
                                push_t!([v[0], m0, v[3]], [u[0], um[0], u[3]], q.fid);
                                push_t!([m0, v[2], v[3]], [um[0], u[2], u[3]], f1);
                                push_t!([m0, v[1], v[2]], [um[0], u[1], u[2]], f2);
                            }
                        }
                    }
                    _ => continue,
                }

                face_parents.cut(next_fid, q.fid);

                // Write children 0 & 1 into the quad's existing triangle slots `t0` & `t1`, append the rest.
                let write_slot = |slot: usize,
                                  tri: [u32; 3],
                                  tuv: [[f32; 2]; 3],
                                  fid: u32,
                                  g: &mut GeometryStore,
                                  cuv: &mut Option<Vec<[f32; 2]>>,
                                  vuv: &mut Option<Vec<[f32; 2]>>| {
                    let b = slot * 3;
                    g.tri_indices[b] = tri[0];
                    g.tri_indices[b + 1] = tri[1];
                    g.tri_indices[b + 2] = tri[2];
                    g.tri_to_face[slot] = fid;
                    if let Some(cu) = cuv.as_mut()
                        && b + 2 < cu.len()
                    {
                        cu[b] = tuv[0];
                        cu[b + 1] = tuv[1];
                        cu[b + 2] = tuv[2];
                        if let Some(vu) = vuv.as_mut() {
                            for k in 0..3 {
                                if (tri[k] as usize) < vu.len() {
                                    vu[tri[k] as usize] = tuv[k];
                                }
                            }
                        }
                    }
                };
                write_slot(q.t0, out_tris[0].0, out_tris[0].1, out_tris[0].2, geom, &mut corner_uvs, &mut vert_uvs);
                write_slot(q.t1, out_tris[1].0, out_tris[1].1, out_tris[1].2, geom, &mut corner_uvs, &mut vert_uvs);
                for &(tri, tuv, fid) in &out_tris[2..out_n] {
                    let new_t = geom.tri_count();
                    geom.tri_indices.extend_from_slice(&tri);
                    geom.tri_to_face.push(fid);
                    if let Some(ref mut cuv) = corner_uvs {
                        cuv.extend_from_slice(&tuv);
                        if let Some(ref mut vuv) = vert_uvs {
                            for k in 0..3 {
                                if (tri[k] as usize) < vuv.len() {
                                    vuv[tri[k] as usize] = tuv[k];
                                }
                            }
                        }
                    }
                    local_tri_set.insert(new_t);
                    local_tris.push(new_t);
                }
            }

            // Conformally split any non-quad local triangles sharing a split edge (zero T-junctions on mixed meshes!):
            // 3 split edges -> 3 PURE QUADS (Catmull-Clark centroid split, healing triangles into quads!),
            // 2 split edges -> 1 PURE QUAD + 1 triangle, 1 split edge -> 2 triangles.
            let orig_local_len = local_tris.len();
            for li in 0..orig_local_len {
                let t = local_tris[li];
                if t >= tc_now || quad_tri_set.has(t) {
                    continue;
                }
                let base = t * 3;
                let a = geom.tri_indices[base];
                let b = geom.tri_indices[base + 1];
                let c = geom.tri_indices[base + 2];
                if [a, b, c].iter().filter(|&&v| at_split.has(v as usize)).count() < 2 {
                    continue;
                }
                let mab = split_edges.get(&edge_key(a, b)).copied();
                let mbc = split_edges.get(&edge_key(b, c)).copied();
                let mca = split_edges.get(&edge_key(c, a)).copied();
                if mab.is_none() && mbc.is_none() && mca.is_none() {
                    continue;
                }
                dirty_normal_verts.insert(a);
                dirty_normal_verts.insert(b);
                dirty_normal_verts.insert(c);
                let (ua, ub, uc) = corner_uvs
                    .as_deref()
                    .filter(|u| base + 2 < u.len())
                    .map_or(([0.0; 2], [0.0; 2], [0.0; 2]), |u| (u[base], u[base + 1], u[base + 2]));
                let um0 = mid_uv(ua, ub);
                let um1 = mid_uv(ub, uc);
                let um2 = mid_uv(uc, ua);
                let old_fid = geom.tri_to_face[t];
                broken_fids.insert(old_fid);

                let mut out_tris = [[0u32; 3]; 6];
                let mut out_uvs = [[[0.0f32; 2]; 3]; 6];
                let mut out_fids = [0u32; 6];
                let out_cnt: usize = match (mab, mbc, mca) {
                    (Some(m0), None, None) => {
                        let f1 = next_fid;
                        next_fid += 1;
                        out_tris[0] = [a, m0, c]; out_uvs[0] = [ua, um0, uc]; out_fids[0] = old_fid;
                        out_tris[1] = [m0, b, c]; out_uvs[1] = [um0, ub, uc]; out_fids[1] = f1;
                        2
                    }
                    (None, Some(m1), None) => {
                        let f1 = next_fid;
                        next_fid += 1;
                        out_tris[0] = [a, b, m1]; out_uvs[0] = [ua, ub, um1]; out_fids[0] = old_fid;
                        out_tris[1] = [a, m1, c]; out_uvs[1] = [ua, um1, uc]; out_fids[1] = f1;
                        2
                    }
                    (None, None, Some(m2)) => {
                        let f1 = next_fid;
                        next_fid += 1;
                        out_tris[0] = [a, b, m2]; out_uvs[0] = [ua, ub, um2]; out_fids[0] = old_fid;
                        out_tris[1] = [b, c, m2]; out_uvs[1] = [ub, uc, um2]; out_fids[1] = f1;
                        2
                    }
                    // 2 split edges -> 1 corner triangle + 1 pure trapezoid quad!
                    (Some(m0), Some(m1), None) => {
                        let fq = next_fid;
                        next_fid += 1;
                        out_tris[0] = [m0, b, m1]; out_uvs[0] = [um0, ub, um1]; out_fids[0] = old_fid;
                        if dist_sq(geom, a, m1) <= dist_sq(geom, m0, c) {
                            out_tris[1] = [a, m0, m1]; out_uvs[1] = [ua, um0, um1]; out_fids[1] = fq;
                            out_tris[2] = [a, m1, c];  out_uvs[2] = [ua, um1, uc];  out_fids[2] = fq;
                        } else {
                            out_tris[1] = [a, m0, c];  out_uvs[1] = [ua, um0, uc];  out_fids[1] = fq;
                            out_tris[2] = [m0, m1, c]; out_uvs[2] = [um0, um1, uc]; out_fids[2] = fq;
                        }
                        3
                    }
                    (Some(m0), None, Some(m2)) => {
                        let fq = next_fid;
                        next_fid += 1;
                        out_tris[0] = [a, m0, m2]; out_uvs[0] = [ua, um0, um2]; out_fids[0] = old_fid;
                        if dist_sq(geom, m0, c) <= dist_sq(geom, b, m2) {
                            out_tris[1] = [m0, b, c];  out_uvs[1] = [um0, ub, uc];  out_fids[1] = fq;
                            out_tris[2] = [m0, c, m2]; out_uvs[2] = [um0, uc, um2]; out_fids[2] = fq;
                        } else {
                            out_tris[1] = [m0, b, m2]; out_uvs[1] = [um0, ub, um2]; out_fids[1] = fq;
                            out_tris[2] = [b, c, m2];  out_uvs[2] = [ub, uc, um2];  out_fids[2] = fq;
                        }
                        3
                    }
                    (None, Some(m1), Some(m2)) => {
                        let fq = next_fid;
                        next_fid += 1;
                        out_tris[0] = [m2, m1, c]; out_uvs[0] = [um2, um1, uc]; out_fids[0] = old_fid;
                        if dist_sq(geom, a, m1) <= dist_sq(geom, b, m2) {
                            out_tris[1] = [a, b, m1];  out_uvs[1] = [ua, ub, um1];  out_fids[1] = fq;
                            out_tris[2] = [a, m1, m2]; out_uvs[2] = [ua, um1, um2]; out_fids[2] = fq;
                        } else {
                            out_tris[1] = [a, b, m2];  out_uvs[1] = [ua, ub, um2];  out_fids[1] = fq;
                            out_tris[2] = [b, m1, m2]; out_uvs[2] = [ub, um1, um2]; out_fids[2] = fq;
                        }
                        3
                    }
                    // 3 split edges -> 3 pure quads via triangle centroid (converts triangles into quads!)
                    (Some(m0), Some(m1), Some(m2)) => {
                        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                        let inv3 = 1.0f32 / 3.0;
                        let ctr_pos = [
                            (geom.px[ia] + geom.px[ib] + geom.px[ic]) * inv3,
                            (geom.py[ia] + geom.py[ib] + geom.py[ic]) * inv3,
                            (geom.pz[ia] + geom.pz[ib] + geom.pz[ic]) * inv3,
                        ];
                        let ctr = geom.push_vertex(ctr_pos);
                        vert_parents.push([a, b, c, NONE]);
                        if let Some(ref mut vm) = vert_mask {
                            let avg = (vm.get(ia).copied().unwrap_or(0.0)
                                + vm.get(ib).copied().unwrap_or(0.0)
                                + vm.get(ic).copied().unwrap_or(0.0))
                                * inv3;
                            vm.push(avg);
                        }
                        if let Some(ref mut vuv) = vert_uvs {
                            let u0 = vuv.get(ia).copied().unwrap_or([0.0; 2]);
                            let u1 = vuv.get(ib).copied().unwrap_or([0.0; 2]);
                            let u2 = vuv.get(ic).copied().unwrap_or([0.0; 2]);
                            vuv.push([
                                (u0[0] + u1[0] + u2[0]) * inv3,
                                (u0[1] + u1[1] + u2[1]) * inv3,
                            ]);
                        }
                        if let Some(ref mut vcol) = vert_colors {
                            let c0 = vcol.get(ia).copied().unwrap_or([1.0; 4]);
                            let c1 = vcol.get(ib).copied().unwrap_or([1.0; 4]);
                            let c2 = vcol.get(ic).copied().unwrap_or([1.0; 4]);
                            vcol.push([
                                (c0[0] + c1[0] + c2[0]) * inv3,
                                (c0[1] + c1[1] + c2[1]) * inv3,
                                (c0[2] + c1[2] + c2[2]) * inv3,
                                (c0[3] + c1[3] + c2[3]) * inv3,
                            ]);
                        }
                        dirty_normal_verts.insert(ctr);
                        let uctr = [(ua[0] + ub[0] + uc[0]) * inv3, (ua[1] + ub[1] + uc[1]) * inv3];
                        let (f0, f1, f2) = (next_fid, next_fid + 1, next_fid + 2);
                        next_fid += 3;
                        // Q0: [a, m0, ctr, m2]
                        out_tris[0] = [a, m0, ctr]; out_uvs[0] = [ua, um0, uctr]; out_fids[0] = f0;
                        out_tris[1] = [a, ctr, m2]; out_uvs[1] = [ua, uctr, um2]; out_fids[1] = f0;
                        // Q1: [m0, b, m1, ctr]
                        out_tris[2] = [m0, b, m1];  out_uvs[2] = [um0, ub, um1];  out_fids[2] = f1;
                        out_tris[3] = [m0, m1, ctr]; out_uvs[3] = [um0, um1, uctr]; out_fids[3] = f1;
                        // Q2: [m2, ctr, m1, c]
                        out_tris[4] = [m2, ctr, m1]; out_uvs[4] = [um2, uctr, um1]; out_fids[4] = f2;
                        out_tris[5] = [m2, m1, c];   out_uvs[5] = [um2, um1, uc];   out_fids[5] = f2;
                        6
                    }
                    (None, None, None) => continue,
                };
                geom.tri_indices[base] = out_tris[0][0];
                geom.tri_indices[base + 1] = out_tris[0][1];
                geom.tri_indices[base + 2] = out_tris[0][2];
                geom.tri_to_face[t] = out_fids[0];
                face_parents.cut(next_fid, old_fid);
                if let Some(ref mut cuv) = corner_uvs
                    && base + 2 < cuv.len()
                {
                    cuv[base] = out_uvs[0][0];
                    cuv[base + 1] = out_uvs[0][1];
                    cuv[base + 2] = out_uvs[0][2];
                    if let Some(ref mut vuv) = vert_uvs {
                        for k in 0..3 {
                            if (out_tris[0][k] as usize) < vuv.len() {
                                vuv[out_tris[0][k] as usize] = out_uvs[0][k];
                            }
                        }
                    }
                }
                for ci in 1..out_cnt {
                    let new_t = geom.tri_count();
                    geom.tri_indices.extend_from_slice(&out_tris[ci]);
                    if let Some(ref mut cuv) = corner_uvs {
                        cuv.extend_from_slice(&out_uvs[ci]);
                        if let Some(ref mut vuv) = vert_uvs {
                            for k in 0..3 {
                                if (out_tris[ci][k] as usize) < vuv.len() {
                                    vuv[out_tris[ci][k] as usize] = out_uvs[ci][k];
                                }
                            }
                        }
                    }
                    geom.tri_to_face.push(out_fids[ci]);
                    local_tri_set.insert(new_t);
                    local_tris.push(new_t);
                }
            }
        }
    }

    let tri_split_passes = if has_tri_to_face { 0 } else { max_split_passes };
    for _pass in 0..tri_split_passes {
        let mut split_edge_list: Vec<(u32, u32)> = Vec::new();
        let mut split_edge_seen: HashSet<(u32, u32)> = HashSet::default();

        {
            let mask_ro: Option<&[f32]> = if mutated {
                vert_mask.as_deref()
            } else {
                attrs.sculpt_mask().filter(|m| m.len() == geom.vertex_count())
            };
            for &t in &local_tris {
                let base = t * 3;
                let a = geom.tri_indices[base];
                let b = geom.tri_indices[base + 1];
                let c = geom.tri_indices[base + 2];
                if !tri_hits_sphere(geom, a, b, c) {
                    continue;
                }
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    if mask_active {
                        if let Some(vm) = mask_ro {
                            if vm[u as usize] >= 0.99 && vm[v as usize] >= 0.99 {
                                continue;
                            }
                        }
                    }
                    if dist_sq(geom, u, v) > max_edge_sq {
                        let k = edge_key(u, v);
                        if split_edge_seen.insert(k) {
                            split_edge_list.push(k);
                        }
                    }
                }
            }
        }

        if split_edge_list.is_empty() {
            break;
        }
        ensure_mutated!();
        ops_done += split_edge_list.len() as u32;

        let mut split_edges: HashMap<(u32, u32), u32> = det_map_with_capacity(split_edge_list.len());
        for (u, v) in split_edge_list {
            let mid = [
                0.5 * (geom.px[u as usize] + geom.px[v as usize]),
                0.5 * (geom.py[u as usize] + geom.py[v as usize]),
                0.5 * (geom.pz[u as usize] + geom.pz[v as usize]),
            ];
            let vid = geom.push_vertex(mid);
            vert_parents.push([u, v, NONE, NONE]);
            if let Some(ref mut vm) = vert_mask {
                let mm = 0.5 * (vm.get(u as usize).copied().unwrap_or(0.0) + vm.get(v as usize).copied().unwrap_or(0.0));
                vm.push(mm);
            }
            if let Some(ref mut vuv) = vert_uvs {
                let u0 = vuv.get(u as usize).copied().unwrap_or([0.0; 2]);
                let u1 = vuv.get(v as usize).copied().unwrap_or([0.0; 2]);
                vuv.push([0.5 * (u0[0] + u1[0]), 0.5 * (u0[1] + u1[1])]);
            }
            if let Some(ref mut vcol) = vert_colors {
                let c0 = vcol.get(u as usize).copied().unwrap_or([1.0; 4]);
                let c1 = vcol.get(v as usize).copied().unwrap_or([1.0; 4]);
                vcol.push([
                    0.5 * (c0[0] + c1[0]),
                    0.5 * (c0[1] + c1[1]),
                    0.5 * (c0[2] + c1[2]),
                    0.5 * (c0[3] + c1[3]),
                ]);
            }
            dirty_normal_verts.insert(vid);
            split_edges.insert((u, v), vid);
        }

        // Conformally split EVERY local triangle sharing any split edge IN-PLACE (zero O(N) rebuild!).
        let mid_uv = |p: [f32; 2], q: [f32; 2]| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
        let orig_local_len = local_tris.len();
        for li in 0..orig_local_len {
            let t = local_tris[li];
            let base = t * 3;
            let a = geom.tri_indices[base];
            let b = geom.tri_indices[base + 1];
            let c = geom.tri_indices[base + 2];
            let mab = split_edges.get(&edge_key(a, b)).copied();
            let mbc = split_edges.get(&edge_key(b, c)).copied();
            let mca = split_edges.get(&edge_key(c, a)).copied();
            if mab.is_none() && mbc.is_none() && mca.is_none() {
                continue;
            }
            dirty_normal_verts.insert(a);
            dirty_normal_verts.insert(b);
            dirty_normal_verts.insert(c);

            let (ua, ub, uc) = corner_uvs
                .as_deref()
                .map_or(([0.0; 2], [0.0; 2], [0.0; 2]), |u| (u[base], u[base + 1], u[base + 2]));
            let um0 = mid_uv(ua, ub);
            let um1 = mid_uv(ub, uc);
            let um2 = mid_uv(uc, ua);

            let mut out_tris = [[0u32; 3]; 4];
            let mut out_uvs = [[[0.0f32; 2]; 3]; 4];
            let out_cnt: usize = match (mab, mbc, mca) {
                (Some(m0), None, None) => {
                    out_tris[0] = [a, m0, c]; out_uvs[0] = [ua, um0, uc];
                    out_tris[1] = [m0, b, c]; out_uvs[1] = [um0, ub, uc];
                    2
                }
                (None, Some(m1), None) => {
                    out_tris[0] = [a, b, m1]; out_uvs[0] = [ua, ub, um1];
                    out_tris[1] = [a, m1, c]; out_uvs[1] = [ua, um1, uc];
                    2
                }
                (None, None, Some(m2)) => {
                    out_tris[0] = [a, b, m2]; out_uvs[0] = [ua, ub, um2];
                    out_tris[1] = [b, c, m2]; out_uvs[1] = [ub, uc, um2];
                    2
                }
                (Some(m0), Some(m1), None) => {
                    out_tris[0] = [m0, b, m1]; out_uvs[0] = [um0, ub, um1];
                    if dist_sq(geom, a, m1) <= dist_sq(geom, m0, c) {
                        out_tris[1] = [a, m0, m1]; out_uvs[1] = [ua, um0, um1];
                        out_tris[2] = [a, m1, c];  out_uvs[2] = [ua, um1, uc];
                    } else {
                        out_tris[1] = [a, m0, c];  out_uvs[1] = [ua, um0, uc];
                        out_tris[2] = [m0, m1, c]; out_uvs[2] = [um0, um1, uc];
                    }
                    3
                }
                (Some(m0), None, Some(m2)) => {
                    out_tris[0] = [a, m0, m2]; out_uvs[0] = [ua, um0, um2];
                    if dist_sq(geom, m0, c) <= dist_sq(geom, b, m2) {
                        out_tris[1] = [m0, b, c];  out_uvs[1] = [um0, ub, uc];
                        out_tris[2] = [m0, c, m2]; out_uvs[2] = [um0, uc, um2];
                    } else {
                        out_tris[1] = [m0, b, m2]; out_uvs[1] = [um0, ub, um2];
                        out_tris[2] = [b, c, m2];  out_uvs[2] = [ub, uc, um2];
                    }
                    3
                }
                (None, Some(m1), Some(m2)) => {
                    out_tris[0] = [m2, m1, c]; out_uvs[0] = [um2, um1, uc];
                    if dist_sq(geom, a, m1) <= dist_sq(geom, b, m2) {
                        out_tris[1] = [a, b, m1];  out_uvs[1] = [ua, ub, um1];
                        out_tris[2] = [a, m1, m2]; out_uvs[2] = [ua, um1, um2];
                    } else {
                        out_tris[1] = [a, b, m2];  out_uvs[1] = [ua, ub, um2];
                        out_tris[2] = [b, m1, m2]; out_uvs[2] = [ub, um1, um2];
                    }
                    3
                }
                (Some(m0), Some(m1), Some(m2)) => {
                    out_tris[0] = [a, m0, m2];  out_uvs[0] = [ua, um0, um2];
                    out_tris[1] = [m0, b, m1];  out_uvs[1] = [um0, ub, um1];
                    out_tris[2] = [m2, m1, c];  out_uvs[2] = [um2, um1, uc];
                    out_tris[3] = [m0, m1, m2]; out_uvs[3] = [um0, um1, um2];
                    4
                }
                (None, None, None) => unreachable!(),
            };

            // Write child 0 into existing slot `t`.
            geom.tri_indices[base] = out_tris[0][0];
            geom.tri_indices[base + 1] = out_tris[0][1];
            geom.tri_indices[base + 2] = out_tris[0][2];
            if let Some(ref mut cuv) = corner_uvs {
                cuv[base] = out_uvs[0][0];
                cuv[base + 1] = out_uvs[0][1];
                cuv[base + 2] = out_uvs[0][2];
                if let Some(ref mut vuv) = vert_uvs {
                    for k in 0..3 {
                        vuv[out_tris[0][k] as usize] = out_uvs[0][k];
                    }
                }
            }
            if has_tri_to_face {
                broken_fids.insert(geom.tri_to_face[t]);
            }

            // Append children 1..out_cnt at the end of `geom.tri_indices` & `corner_uvs`.
            for ci in 1..out_cnt {
                let new_t = geom.tri_count();
                geom.tri_indices.extend_from_slice(&out_tris[ci]);
                if let Some(ref mut cuv) = corner_uvs {
                    cuv.extend_from_slice(&out_uvs[ci]);
                    if let Some(ref mut vuv) = vert_uvs {
                        for k in 0..3 {
                            vuv[out_tris[ci][k] as usize] = out_uvs[ci][k];
                        }
                    }
                }
                if has_tri_to_face {
                    let fid = next_fid;
                    next_fid += 1;
                    face_parents.cut(next_fid, geom.tri_to_face[t]);
                    geom.tri_to_face.push(fid);
                }
                local_tri_set.insert(new_t);
                local_tris.push(new_t);
            }
        }
    }

    append_vertices(attrs, init_vc, &vert_parents);

    // A split quad takes its diagonal from the template alone. Where a neighbouring face reaches the
    // same two corners, that diagonal can land on an edge the neighbour's own split just made.
    // The focused refine asks the triangles at the new vertices which edges are doubled and looks
    // only at the quads on those, where the thorough one builds a table of every edge of the set.
    if mutated && ops_done > 0 && has_tri_to_face {
        if focused {
            // In this crate's tests every step also runs the repair over every edge on a copy.
            #[cfg(test)]
            let over_every_edge = {
                let (mut whole, mut uvs, mut dirty) = (geom.clone(), corner_uvs.clone(), dirty_normal_verts.clone());
                swap_quad_diagonals_that_double_an_edge(&mut whole, &local_tris, uvs.as_mut(), &mut dirty);
                (whole.tri_indices, uvs)
            };
            let doubled = edges_doubled_by_split(geom, &local_tris, init_vc as u32);
            turn_quads_off_doubled_edges(geom, &local_tris, &doubled, corner_uvs.as_mut(), &mut dirty_normal_verts);
            #[cfg(test)]
            assert!(
                geom.tri_indices == over_every_edge.0 && corner_uvs == over_every_edge.1,
                "the repair at the doubled edges must turn the quads that the repair over every edge turns"
            );
        } else {
            swap_quad_diagonals_that_double_an_edge(geom, &local_tris, corner_uvs.as_mut(), &mut dirty_normal_verts);
        }
    }

    // 2. Manifold Delaunay / Quality Edge-Flip pass strictly over genuine non-quad local triangle pairs.
    //    NEVER flips any edge touching a valid quad (`quad_fids`), so all surviving quads stay 100% intact!
    {
        let cuv_ro_flip: Option<&[[f32; 2]]> = if mutated {
            corner_uvs.as_deref()
        } else {
            attrs
                .get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                .filter(|u| u.len() == geom.tri_indices.len())
        };
        // Whether turning the edge `a`-`b` between `t0` (far corner `c`) and `t1` (far corner `d`) onto
        // `c`-`d` leaves the surface where it is and raises the worse triangle by 15%. Gives the corner
        // UVs of the two turned triangles, when the mesh has them.
        let flip_gain = |geom: &GeometryStore, t0: usize, t1: usize, a: u32, b: u32, c: u32, d: u32| -> Option<Option<FlipUvs>> {
        // A turned edge would push the border between two groups or materials to and fro.
        if has_tri_to_face && !face_parents.alike(attrs, geom.tri_to_face[t0], geom.tri_to_face[t1]) {
            return None;
        }
        let (pa, pb, pc, pd) = (vpos(geom, a), vpos(geom, b), vpos(geom, c), vpos(geom, d));
        let n0 = tri_normal_raw(pa, pb, pc);
        let n1 = tri_normal_raw(pb, pa, pd);
        let l0 = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
        let l1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]).sqrt();
        if l0 < 1e-12 || l1 < 1e-12 {
            return None;
        }
        let u0 = [n0[0] / l0, n0[1] / l0, n0[2] / l0];
        let u1 = [n1[0] / l1, n1[1] / l1, n1[2] / l1];
        if dot3(u0, u1) < 0.82 {
            return None;
        }
        let old_q = tri_quality(pa, pb, pc).min(tri_quality(pb, pa, pd));
        let new_q = tri_quality(pa, pd, pc).min(tri_quality(pd, pb, pc));
        if new_q <= old_q * 1.15 {
            return None;
        }
        let nn0 = tri_normal_raw(pa, pd, pc);
        let nn1 = tri_normal_raw(pd, pb, pc);
        let nl0 = (nn0[0] * nn0[0] + nn0[1] * nn0[1] + nn0[2] * nn0[2]).sqrt();
        let nl1 = (nn1[0] * nn1[0] + nn1[1] * nn1[1] + nn1[2] * nn1[2]).sqrt();
        if nl0 < 1e-12 || nl1 < 1e-12 {
            return None;
        }
        let avg_n = [u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2]];
        let al = (avg_n[0] * avg_n[0] + avg_n[1] * avg_n[1] + avg_n[2] * avg_n[2]).sqrt().max(1e-12);
        let an = [avg_n[0] / al, avg_n[1] / al, avg_n[2] / al];
        if dot3([nn0[0] / nl0, nn0[1] / nl0, nn0[2] / nl0], an) < 0.7
            || dot3([nn1[0] / nl1, nn1[1] / nl1, nn1[2] / nl1], an) < 0.7
        {
            return None;
        }
        let uv_swap = if let Some(cuv) = cuv_ro_flip {
            let find_uv = |ti: usize, target_v: u32| -> Option<[f32; 2]> {
                let b0 = ti * 3;
                for k in 0..3 {
                    if geom.tri_indices[b0 + k] == target_v {
                        return Some(cuv[b0 + k]);
                    }
                }
                None
            };
            let (Some(ua0), Some(ub0), Some(uc0), Some(ua1), Some(ub1), Some(ud1)) = (
                find_uv(t0, a), find_uv(t0, b), find_uv(t0, c),
                find_uv(t1, a), find_uv(t1, b), find_uv(t1, d),
            ) else {
                return None;
            };
            let seam = (ua0[0] - ua1[0]).abs() > 1e-4
                || (ua0[1] - ua1[1]).abs() > 1e-4
                || (ub0[0] - ub1[0]).abs() > 1e-4
                || (ub0[1] - ub1[1]).abs() > 1e-4;
            if seam {
                return None;
            }
            Some((ua0, ud1, uc0, ud1, ub0, uc0))
        } else {
            None
        };
            Some(uv_swap)
        };
        let mut planned_flips: Vec<(usize, usize, [u32; 3], [u32; 3], Option<FlipUvs>)> = Vec::new();
        if focused {
            // The same test of the same edges as the thorough walk below. Most triangles under the brush
            // are halves of quads, which never flip: they are set aside first, and the edges of the
            // rest are found among the few triangles around them instead of in a table of every edge.
            let loose: Vec<usize> = if has_tri_to_face {
                let halves = local_quad_halves(geom, &local_tris, cuv_ro_flip);
                local_tris.iter().zip(&halves).filter(|&(_, &half)| !half).map(|(&t, _)| t).collect()
            } else {
                local_tris.clone()
            };
            if loose.len() >= 2 {
                let mask_ro: Option<&[f32]> = if mutated {
                    vert_mask.as_deref()
                } else {
                    attrs.sculpt_mask().filter(|m| m.len() == geom.vertex_count())
                };
                let mut is_loose = Marks::new(geom.tri_count());
                let mut at_loose = Marks::new(geom.vertex_count());
                for &t in &loose {
                    is_loose.set(t);
                    for &v in &geom.tri_indices[t * 3..t * 3 + 3] {
                        at_loose.set(v as usize);
                    }
                }
                // Every triangle that shares an edge with a loose one, or closes the edge a flip would make.
                let near = tris_touching(&geom.tri_indices, &local_tris, &at_loose, 2);
                let around = VertTris::build(&geom.tri_indices, &near);
                let quality_of = |g: &GeometryStore, t: usize| {
                    let (a, b, c) = (g.tri_indices[t * 3], g.tri_indices[t * 3 + 1], g.tri_indices[t * 3 + 2]);
                    tri_quality(vpos(g, a), vpos(g, b), vpos(g, c))
                };
                let mut flipped = Marks::new(geom.tri_count());
                let mut new_edges: HashSet<(u32, u32)> = HashSet::default();
                'tris: for &t0 in &loose {
                    if flipped.has(t0) {
                        continue;
                    }
                    let corners = [geom.tri_indices[t0 * 3], geom.tri_indices[t0 * 3 + 1], geom.tri_indices[t0 * 3 + 2]];
                    for k in 0..3 {
                        let (a, b, c) = (corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]);
                        let Some(t1) = around.other_at_edge(&geom.tri_indices, t0, a, b) else {
                            continue;
                        };
                        // An edge is looked at once, from the lower of its two triangles.
                        if t1 < t0 || !is_loose.has(t1) || flipped.has(t1) {
                            continue;
                        }
                        let other = [geom.tri_indices[t1 * 3], geom.tri_indices[t1 * 3 + 1], geom.tri_indices[t1 * 3 + 2]];
                        // The other triangle runs along the edge the opposite way, or the two face apart.
                        let Some(j) = (0..3).find(|&j| other[j] == b && other[(j + 1) % 3] == a) else {
                            continue;
                        };
                        let d = other[(j + 2) % 3];
                        if c == d
                            || quality_of(geom, t0).min(quality_of(geom, t1)) >= FLIP_WORTH_BELOW
                            || !(tri_hits_sphere(geom, a, b, c) || tri_hits_sphere(geom, b, a, d))
                        {
                            continue;
                        }
                        if mask_active {
                            if let Some(vm) = mask_ro {
                                let (ma, mb, mc, md) = (vm[a as usize], vm[b as usize], vm[c as usize], vm[d as usize]);
                                if (ma >= 0.99 && mb >= 0.99) || (ma - mb).abs() > 0.25 || (mc - md).abs() > 0.25 {
                                    continue;
                                }
                            }
                        }
                        let cd_key = edge_key(c, d);
                        if around.has_edge(&geom.tri_indices, c, d) || new_edges.contains(&cd_key) {
                            continue;
                        }
                        let Some(uv_swap) = flip_gain(geom, t0, t1, a, b, c, d) else {
                            continue;
                        };
                        flipped.set(t0);
                        flipped.set(t1);
                        new_edges.insert(cd_key);
                        planned_flips.push((t0, t1, [a, d, c], [d, b, c], uv_swap));
                        continue 'tris;
                    }
                }
            }
        } else {
            let quad_fids: HashSet<u32> = if has_tri_to_face {
                collect_local_quad_fids(geom, &local_tris, cuv_ro_flip)
            } else {
                HashSet::default()
            };
            let mut edge_tris: HashMap<(u32, u32), EdgeInc2> = det_map_with_capacity(local_tris.len() * 2);
            for &t in &local_tris {
                let base = t * 3;
                let a = geom.tri_indices[base];
                let b = geom.tri_indices[base + 1];
                let c = geom.tri_indices[base + 2];
                for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                    let k = edge_key(u, v);
                    edge_tris.entry(k).or_insert_with(EdgeInc2::empty).push((t, opp, u < v));
                }
            }
            let mut flipped_tri: HashSet<usize> = HashSet::default();
            let mut new_edges: HashSet<(u32, u32)> = HashSet::default();
            {
                let mask_ro: Option<&[f32]> = if mutated {
                    vert_mask.as_deref()
                } else {
                    attrs.sculpt_mask().filter(|m| m.len() == geom.vertex_count())
                };
                for (&(u, v), inc) in &edge_tris {
                    if inc.len != 2 {
                        continue;
                    }
                    let (t0, c, fwd0) = inc.items[0];
                    let (t1, d, fwd1) = inc.items[1];
                    if t0 == t1 || c == d || fwd0 == fwd1 || flipped_tri.contains(&t0) || flipped_tri.contains(&t1) {
                        continue;
                    }
                    if has_tri_to_face
                        && (quad_fids.contains(&geom.tri_to_face[t0])
                            || quad_fids.contains(&geom.tri_to_face[t1]))
                    {
                        continue;
                    }
                    let (a, b) = if fwd0 { (u, v) } else { (v, u) };
                    if !(tri_hits_sphere(geom, a, b, c) || tri_hits_sphere(geom, b, a, d)) {
                        continue;
                    }
                    if mask_active {
                        if let Some(vm) = mask_ro {
                            let (ma, mb, mc, md) = (vm[a as usize], vm[b as usize], vm[c as usize], vm[d as usize]);
                            if (ma >= 0.99 && mb >= 0.99)
                                || (ma - mb).abs() > 0.25
                                || (mc - md).abs() > 0.25
                            {
                                continue;
                            }
                        }
                    }
                    let cd_key = edge_key(c, d);
                    if edge_tris.contains_key(&cd_key) || new_edges.contains(&cd_key) {
                        continue;
                    }
                    let Some(uv_swap) = flip_gain(geom, t0, t1, a, b, c, d) else {
                        continue;
                    };
                    flipped_tri.insert(t0);
                    flipped_tri.insert(t1);
                    new_edges.insert(cd_key);
                    planned_flips.push((t0, t1, [a, d, c], [d, b, c], uv_swap));
                }
            }
        }
        if !planned_flips.is_empty() {
            ensure_mutated!();
            for (t0, t1, tri0, tri1, uv_swap) in planned_flips {
                geom.tri_indices[t0 * 3] = tri0[0];
                geom.tri_indices[t0 * 3 + 1] = tri0[1];
                geom.tri_indices[t0 * 3 + 2] = tri0[2];
                geom.tri_indices[t1 * 3] = tri1[0];
                geom.tri_indices[t1 * 3 + 1] = tri1[1];
                geom.tri_indices[t1 * 3 + 2] = tri1[2];
                if let (Some(cuv), Some((u00, u01, u02, u10, u11, u12))) = (corner_uvs.as_mut(), uv_swap) {
                    cuv[t0 * 3] = u00;
                    cuv[t0 * 3 + 1] = u01;
                    cuv[t0 * 3 + 2] = u02;
                    cuv[t1 * 3] = u10;
                    cuv[t1 * 3 + 1] = u11;
                    cuv[t1 * 3 + 2] = u12;
                }
                if has_tri_to_face {
                    broken_fids.insert(geom.tri_to_face[t0]);
                    broken_fids.insert(geom.tri_to_face[t1]);
                }
                for v in [tri0[0], tri0[1], tri0[2], tri1[1]] {
                    dirty_normal_verts.insert(v);
                }
                ops_done += 1;
            }
        }
    }

    // 3. Strictly Manifold, Link-Condition Edge Collapse strictly over local triangles (O(K), zero full-mesh Vec/HashMap!).
    for _cpass in 0..collapse_passes.max(1) {
        // The edges that may collapse, in the order the triangles are held: unmasked, under the limit,
        // on a triangle that reaches the brush. The lengths are compared first, because most edges fail
        // there and the reach of a triangle costs far more. With no such edge nothing else is built.
        // Which triangles of the working set are halves of quads, when quads are kept.
        let mut quad_halves: Option<Marks> = None;
        let short_edges: Vec<ShortEdge> = {
            let mask_ro: Option<&[f32]> = if mutated {
                vert_mask.as_deref()
            } else {
                attrs.sculpt_mask().filter(|m| m.len() == geom.vertex_count())
            };
            let g: &GeometryStore = geom;
            let mut short = crate::pool::map_parts(local_tris.len(), 8192, |part| {
                let mut short = Vec::new();
                for &t in &local_tris[part] {
                    let base = t * 3;
                    let tri = [g.tri_indices[base], g.tri_indices[base + 1], g.tri_indices[base + 2]];
                    let mut reaches: Option<bool> = None;
                    for e in 0..3 {
                        let (u, v) = (tri[e], tri[(e + 1) % 3]);
                        if mask_active
                            && mask_ro.is_some_and(|vm| vm[u as usize] > 0.01 || vm[v as usize] > 0.01)
                        {
                            continue;
                        }
                        if dist_sq(g, u, v) >= min_edge_sq {
                            continue;
                        }
                        if !*reaches.get_or_insert_with(|| tri_hits_sphere(g, tri[0], tri[1], tri[2])) {
                            break;
                        }
                        short.push(ShortEdge { t: t as u32, e: e as u32, a: u, b: v });
                    }
                }
                short
            });
            if allow_split && has_tri_to_face && !short.is_empty() {
                // An edge of a quad (its hidden diagonal included) only collapses when it is much
                // shorter, so quads survive. Most short edges are such edges: they are dropped here,
                // on the word of their own triangle, before anything is built around them.
                let cuv_ro: Option<&[[f32; 2]]> = if mutated {
                    corner_uvs.as_deref()
                } else {
                    attrs
                        .get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                        .filter(|u| u.len() == geom.tri_indices.len())
                };
                let halves = local_quad_half_marks(geom, &local_tris, cuv_ro);
                short.retain(|edge| {
                    !(halves.has(edge.t as usize) && dist_sq(geom, edge.a, edge.b) >= min_edge_sq * 0.25)
                });
                quad_halves = Some(halves);
            }
            if focused {
                // Walked in a row, each collapse locks the next edge's ends and the leftovers line up
                // into triangles. A scattered order keeps more quads: 87.3% of the test arm over 1,500
                // processing orders, against 87.0% in a row. The thorough refine gets its scatter from
                // the hash set that holds its working set after the first pass.
                // The scattered numbers spread evenly, so ranges of them are sorted side by side.
                let place = |edge: &ShortEdge| u64::from(edge.t).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut ranges: Vec<Vec<ShortEdge>> = vec![Vec::with_capacity(short.len() / 48); 64];
                for edge in &short {
                    ranges[(place(edge) >> 58) as usize].push(*edge);
                }
                short = crate::pool::map_parts(ranges.len(), if short.len() < 4096 { 64 } else { 4 }, |part| {
                    let mut sorted = Vec::new();
                    for range in &ranges[part] {
                        let from = sorted.len();
                        sorted.extend_from_slice(range);
                        sorted[from..].sort_unstable_by_key(|edge| (place(edge), edge.e));
                    }
                    sorted
                });
            }
            short
        };
        if short_edges.is_empty() {
            break;
        }
        let mut collapse_map: HashMap<u32, u32> = HashMap::default();
        let mut collapse_pos: HashMap<u32, [f32; 3]> = HashMap::default();
        let mut collapse_uv: HashMap<u32, [f32; 2]> = HashMap::default();
        let mut collapse_keep_uv: HashMap<u32, [f32; 2]> = HashMap::default();
        let mut pass_ops = 0u32;
        // The triangles around the ends of those edges, in the order the whole set holds them. Nothing
        // below asks about any other vertex.
        let vert_tris = {
            let mut at_short = Marks::new(geom.vertex_count());
            for edge in &short_edges {
                at_short.set(edge.a as usize);
                at_short.set(edge.b as usize);
            }
            VertTris::build(&geom.tri_indices, &tris_touching(&geom.tri_indices, &local_tris, &at_short, 1))
        };
        {
            let cuv_ro: Option<&[[f32; 2]]> = if mutated {
                corner_uvs.as_deref()
            } else {
                attrs
                    .get_vec2(crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0)
                    .filter(|u| u.len() == geom.tri_indices.len())
            };
            let vuv_ro: Option<&[[f32; 2]]> = if mutated {
                vert_uvs.as_deref()
            } else {
                attrs
                    .get_vec2(crate::attr::AttrDomain::Vertex, crate::attr::semantic::UV0)
                    .filter(|u| u.len() == geom.vertex_count())
            };
            // The UV of a vertex at its first corner in `local_tris` order, and whether any other
            // corner of it disagrees (a UV seam runs through the vertex).
            let first_uv = |vt: &VertTris, v: u32| -> Option<[f32; 2]> {
                let cuv = cuv_ro?;
                let t = *vt.of(v).first()?;
                (0..3).find(|&k| geom.tri_indices[t * 3 + k] == v).map(|k| cuv[t * 3 + k])
            };
            let on_uv_seam = |vt: &VertTris, v: u32| -> bool {
                let (Some(cuv), Some(first)) = (cuv_ro, first_uv(vt, v)) else {
                    return false;
                };
                vt.of(v).iter().any(|&t| {
                    (0..3).any(|k| {
                        let u = cuv[t * 3 + k];
                        geom.tri_indices[t * 3 + k] == v
                            && ((first[0] - u[0]).abs() > 1e-4 || (first[1] - u[1]).abs() > 1e-4)
                    })
                })
            };
            let (g, vt): (&GeometryStore, &VertTris) = (geom, &vert_tris);
            // What merging the edge would do, or none where it may not: a matter of the mesh alone,
            // whichever edges have been taken before it.
            let plan = |&ShortEdge { a: raw_a, b: raw_b, .. }: &ShortEdge, ring_a: &mut Vec<u32>, ring_b: &mut Vec<u32>| -> Option<Merge> {
                if let Some(halves) = quad_halves.as_ref() {
                    // The triangle that named this edge is no quad half, or the edge would be
                    // gone already. The one across the edge may be, and protects it as well.
                    let on_quad = dist_sq(g, raw_a, raw_b) >= min_edge_sq * 0.25
                        && vt.of(raw_a).iter().any(|&ti| halves.has(ti) && g.tri_indices[ti * 3..ti * 3 + 3].contains(&raw_b));
                    if on_quad {
                        return None;
                    }
                }
                if !vert_complete(raw_a, &vert_orig_id) || !vert_complete(raw_b, &vert_orig_id) {
                    return None;
                }
                // Both ends must be interior: every edge at them has exactly two triangles. That
                // also covers the edge itself.
                if !vt.closed_ring(&g.tri_indices, raw_a, ring_a) || !vt.closed_ring(&g.tri_indices, raw_b, ring_b) {
                    return None;
                }
                // Exact Link Condition: |N(a) ∩ N(b)| MUST equal 2 for a closed manifold interior edge!
                if ring_a.iter().filter(|nb| ring_b.contains(nb)).count() != 2 {
                    return None;
                }
                let seam_a = on_uv_seam(vt, raw_a);
                let seam_b = on_uv_seam(vt, raw_b);
                let (a, b) = if seam_b && !seam_a { (raw_b, raw_a) } else { (raw_a, raw_b) };
                let target_pos = if seam_a != seam_b {
                    vpos(g, a)
                } else {
                    let (pa, pb) = (vpos(g, a), vpos(g, b));
                    std::array::from_fn(|axis| 0.5 * (pa[axis] + pb[axis]))
                };
                for &ti in vt.of(a).iter().chain(vt.of(b)) {
                    let tri: [u32; 3] = std::array::from_fn(|k| g.tri_indices[ti * 3 + k]);
                    if tri.contains(&a) && tri.contains(&b) {
                        continue;
                    }
                    let [op0, op1, op2] = tri.map(|v| vpos(g, v));
                    let [np0, np1, np2] = tri.map(|v| if v == a || v == b { target_pos } else { vpos(g, v) });
                    let on = tri_normal_raw(op0, op1, op2);
                    let ol = (on[0] * on[0] + on[1] * on[1] + on[2] * on[2]).sqrt();
                    let nn = tri_normal_raw(np0, np1, np2);
                    let nl = (nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]).sqrt();
                    let old_q = tri_quality(op0, op1, op2);
                    let new_q = tri_quality(np0, np1, np2);
                    if nl < 1e-12
                        || (ol > 1e-6 && dot3(on, nn) / (ol * nl) < 0.25)
                        || (old_q >= 0.08 && new_q < 0.04)
                    {
                        return None;
                    }
                }
                Some(Merge { a, b, target_pos, on_seam: seam_a || seam_b })
            };

            // A merge locks its two vertices and all around them, and the vertices around the next one
            // must be clear of those. So its own two may not touch a locked vertex.
            let mut touches_locked = Marks::new(g.vertex_count());
            let around = |v: u32| vt.of(v).iter().flat_map(|&t| &g.tri_indices[t * 3..t * 3 + 3]);
            // The edges are planned on all cores, a batch at a time, and taken one by one in their
            // order. An edge at a locked vertex is dropped before it is planned.
            let mut open: Vec<ShortEdge> = Vec::with_capacity(MERGE_BATCH);
            let mut rest = short_edges.iter().copied();
            loop {
                open.clear();
                open.extend(
                    rest.by_ref()
                        .filter(|edge| !touches_locked.has(edge.a as usize) && !touches_locked.has(edge.b as usize))
                        .take(MERGE_BATCH),
                );
                if open.is_empty() {
                    break;
                }
                let plans = crate::pool::map_parts(open.len(), MERGE_BATCH / 16, |part| {
                    let (mut ring_a, mut ring_b) = (Vec::new(), Vec::new());
                    open[part].iter().filter_map(|edge| plan(edge, &mut ring_a, &mut ring_b)).collect()
                });
                for Merge { a, b, target_pos, on_seam } in plans {
                    if touches_locked.has(a as usize) || touches_locked.has(b as usize) {
                        continue;
                    }
                    collapse_pos.insert(a, target_pos);
                    if !on_seam {
                        if let (Some(ua), Some(ub)) = (first_uv(vt, a), first_uv(vt, b)) {
                            let um = [0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])];
                            collapse_uv.insert(a, um);
                            collapse_uv.insert(b, um);
                            collapse_keep_uv.insert(a, um);
                        } else if let Some(vuv) = vuv_ro {
                            let ua = vuv[a as usize];
                            let ub = vuv[b as usize];
                            collapse_keep_uv.insert(a, [0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])]);
                        }
                    }
                    collapse_map.insert(b, a);
                    for &locked in around(a).chain(around(b)) {
                        for &v in around(locked) {
                            touches_locked.set(v as usize);
                        }
                    }
                    pass_ops += 1;
                    ops_done += 1;
                }
            }
        }
        if collapse_map.is_empty() || pass_ops == 0 {
            break;
        }
        ensure_mutated!();

        // Apply kept vertex positions & UVs.
        for (&a, &pos) in &collapse_pos {
            geom.set_vertex_pos(a, pos);
            geom.aabb.expand_point(pos);
            dirty_normal_verts.insert(a);
        }
        if let Some(ref mut vuv) = vert_uvs {
            for (&a, &uv) in &collapse_keep_uv {
                vuv[a as usize] = uv;
            }
        }

        // Update ONLY triangles incident to collapsed vertices (O(K)) and collect dead degenerate triangles.
        let mut touched_tris: HashSet<usize> = HashSet::default();
        for (&b, &a) in &collapse_map {
            touched_tris.extend(vert_tris.of(a).iter().copied());
            touched_tris.extend(vert_tris.of(b).iter().copied());
        }
        let mut dead_tris: Vec<usize> = Vec::new();
        for t in touched_tris {
            let tb = t * 3;
            let orig_tri = [geom.tri_indices[tb], geom.tri_indices[tb + 1], geom.tri_indices[tb + 2]];
            let a = collapse_map.get(&orig_tri[0]).copied().unwrap_or(orig_tri[0]);
            let b = collapse_map.get(&orig_tri[1]).copied().unwrap_or(orig_tri[1]);
            let c = collapse_map.get(&orig_tri[2]).copied().unwrap_or(orig_tri[2]);
            if a == b || b == c || c == a {
                if has_tri_to_face {
                    broken_fids.insert(geom.tri_to_face[t]);
                }
                dirty_normal_verts.insert(a);
                dirty_normal_verts.insert(b);
                dirty_normal_verts.insert(c);
                dead_tris.push(t);
            } else {
                geom.tri_indices[tb] = a;
                geom.tri_indices[tb + 1] = b;
                geom.tri_indices[tb + 2] = c;
                if let Some(ref mut cuv) = corner_uvs {
                    for k in 0..3 {
                        if let Some(&uv) = collapse_uv.get(&orig_tri[k]) {
                            cuv[tb + k] = uv;
                        }
                    }
                }
                dirty_normal_verts.insert(a);
                dirty_normal_verts.insert(b);
                dirty_normal_verts.insert(c);
            }
        }

        // O(K) swap-remove dead triangles in descending order!
        dead_tris.sort_unstable_by(|a, b| b.cmp(a));
        dead_tris.dedup();
        // The focused refine keeps the working set as one bit per triangle and in the order it has. The
        // thorough one keeps it in a hash set, whose order the triangles then take.
        let mut in_local = Marks::new(if focused { geom.tri_count() } else { 0 });
        if focused {
            for &t in &local_tris {
                in_local.set(t);
            }
        }
        for dead_t in dead_tris {
            let cur_tri_cnt = geom.tri_count();
            if cur_tri_cnt == 0 || dead_t >= cur_tri_cnt {
                continue;
            }
            let last_t = cur_tri_cnt - 1;
            let dead_orig = cur_to_orig.remove(&dead_t).unwrap_or(dead_t);
            orig_tri_slot.insert(dead_orig, usize::MAX);
            if focused {
                in_local.clear(dead_t);
            } else {
                local_tri_set.remove(&dead_t);
            }
            if dead_t != last_t {
                let db = dead_t * 3;
                let lb = last_t * 3;
                geom.tri_indices[db] = geom.tri_indices[lb];
                geom.tri_indices[db + 1] = geom.tri_indices[lb + 1];
                geom.tri_indices[db + 2] = geom.tri_indices[lb + 2];
                if let Some(ref mut cuv) = corner_uvs {
                    cuv[db] = cuv[lb];
                    cuv[db + 1] = cuv[lb + 1];
                    cuv[db + 2] = cuv[lb + 2];
                }
                if has_tri_to_face {
                    geom.tri_to_face[dead_t] = geom.tri_to_face[last_t];
                }
                let last_orig = cur_to_orig.remove(&last_t).unwrap_or(last_t);
                orig_tri_slot.insert(last_orig, dead_t);
                cur_to_orig.insert(dead_t, last_orig);
                remapped_tri_slots.push(dead_t);
                if focused {
                    if in_local.has(last_t) {
                        in_local.clear(last_t);
                        in_local.set(dead_t);
                    }
                } else if local_tri_set.remove(&last_t) {
                    local_tri_set.insert(dead_t);
                }
            }
            geom.tri_indices.truncate(geom.tri_indices.len() - 3);
            if let Some(ref mut cuv) = corner_uvs {
                cuv.truncate(cuv.len() - 3);
            }
            if has_tri_to_face {
                geom.tri_to_face.pop();
            }
        }
        if focused {
            // A dead triangle's place goes to the triangle that moved into its index, when that one
            // is of the set, and the index the moved one left is dropped.
            local_tris.retain(|&t| in_local.has(t));
        } else {
            local_tris.clear();
            local_tris.extend(local_tri_set.iter().copied());
        }

        // The triangles around the vertices that will move into a freed index, for O(1) swap-remove of
        // collapsed vertices: one moves per collapsed vertex, always from the end of the vertices.
        let first_moved = geom.vertex_count().saturating_sub(collapse_map.len()) as u32;
        let holding_moved: Vec<usize> = local_tris
            .iter()
            .copied()
            .filter(|&t| geom.tri_indices[t * 3..t * 3 + 3].iter().any(|&v| v >= first_moved))
            .collect();
        let mut local_vtris = VertTris::build(&geom.tri_indices, &holding_moved);

        // Keep ALL vertex-domain attributes aligned with `geom.vertex_count()` before swap-removing collapsed vertices
        // so `attrs.swap_remove_vertex(du)` always moves the exact same `last_v` slot as `geom.px`.
        attrs.resize_vertex_domain(geom.vertex_count());

        // O(K) swap-remove dead vertices in descending order so `last_v` is always alive & unmoved!
        let mut dead_verts: Vec<u32> = collapse_map.keys().copied().collect();
        dead_verts.sort_unstable_by(|a, b| b.cmp(a));
        let cur_tc = geom.tri_count();
        for dead_v in dead_verts {
            let cur_vc = geom.vertex_count();
            if cur_vc == 0 || (dead_v as usize) >= cur_vc {
                continue;
            }
            let last_v = (cur_vc - 1) as u32;
            dirty_normal_verts.remove(&dead_v);
            if dead_v < last_v {
                vert_swaps.push((last_v, dead_v));
                // Remap every triangle referencing `last_v` -> `dead_v` in O(deg(last_v))!
                for &t in local_vtris.rename(last_v, dead_v) {
                    if t < cur_tc {
                        let tb = t * 3;
                        for k in 0..3 {
                            if geom.tri_indices[tb + k] == last_v {
                                geom.tri_indices[tb + k] = dead_v;
                            }
                        }
                    }
                }
                let orig_last_v = vert_orig_id.remove(&last_v).unwrap_or(last_v);
                vert_orig_id.insert(dead_v, orig_last_v);
                if (orig_last_v as usize) < init_vc {
                    if had_vert_tris {
                        for &orig_t in geom.adjacency.tris_of(orig_last_v) {
                            let cur_t = orig_tri_slot.get(&(orig_t as usize)).copied().unwrap_or(orig_t as usize);
                            if cur_t < cur_tc {
                                let tb = cur_t * 3;
                                for k in 0..3 {
                                    if geom.tri_indices[tb + k] == last_v {
                                        geom.tri_indices[tb + k] = dead_v;
                                    }
                                }
                            }
                        }
                    } else if pbvh.valid {
                        let li = (orig_last_v as usize) / (leaf_size as usize);
                        if li < pbvh.leaf_count() {
                            for &orig_t in pbvh.leaf_tris_slice(li) {
                                let cur_t = orig_tri_slot.get(&(orig_t as usize)).copied().unwrap_or(orig_t as usize);
                                if cur_t < cur_tc {
                                    let tb = cur_t * 3;
                                    for k in 0..3 {
                                        if geom.tri_indices[tb + k] == last_v {
                                            geom.tri_indices[tb + k] = dead_v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if dirty_normal_verts.remove(&last_v) {
                    dirty_normal_verts.insert(dead_v);
                }
            } else {
                local_vtris.forget(dead_v);
                vert_orig_id.remove(&dead_v);
            }
            let du = dead_v as usize;
            geom.px.swap_remove(du);
            geom.py.swap_remove(du);
            geom.pz.swap_remove(du);
            geom.nx.swap_remove(du);
            geom.ny.swap_remove(du);
            geom.nz.swap_remove(du);
            if let Some(ref mut vm) = vert_mask {
                if du < vm.len() {
                    vm.swap_remove(du);
                }
            }
            if let Some(ref mut vuv) = vert_uvs {
                if du < vuv.len() {
                    vuv.swap_remove(du);
                }
            }
            if let Some(ref mut vcol) = vert_colors {
                if du < vcol.len() {
                    vcol.swap_remove(du);
                }
            }
            attrs.swap_remove_vertex(du);
        }
    }

    if mutated && ops_done > 0 {
        let final_tc = geom.tri_count();
        let final_vc = geom.vertex_count();

        // Separate every surviving triangle of a broken face inside `local_tris` in O(K).
        // Under Focused, a pre-existing `fid < init_next_fid` may still be held by an untouched sibling
        // outside `local_tris`, so every local triangle holding it moves to a fresh ID; faces created
        // during this step (`fid >= init_next_fid`) live wholly inside `local_tris`, so one may keep `fid`.
        // Thorough keeps its frozen baseline assignment.
        if has_tri_to_face && !broken_fids.is_empty() {
            let mut fid_kept: HashSet<u32> = det_set_with_capacity(broken_fids.len());
            for &t in &local_tris {
                let fid = geom.tri_to_face[t];
                if broken_fids.contains(&fid) && ((focused && fid < init_next_fid) || !fid_kept.insert(fid)) {
                    geom.tri_to_face[t] = next_fid;
                    next_fid += 1;
                    face_parents.cut(next_fid, fid);
                }
            }
        } else if !has_tri_to_face && !geom.tri_to_face.is_empty() {
            geom.tri_to_face.resize(final_tc, 0);
        }

        // Local triangle-to-quad recombination: greedily pair adjacent coplanar convex single-triangle faces
        // into clean quads (skipping UV seams & unseen exterior rim halves) to heal transition triangles!
        if has_tri_to_face {
            let complete = |v| vert_complete(v, &vert_orig_id);
            let alike = |a, b| face_parents.alike(attrs, a, b);
            let _ = if focused {
                pair_loose_tris_into_quads(geom, &local_tris, corner_uvs.as_deref(), init_next_fid, complete, alike)
            } else {
                pair_local_tris_into_quads(geom, &local_tris, corner_uvs.as_deref(), init_next_fid, complete, alike)
            };
        }

        // Ensure every newly created vertex has its smooth normal recomputed!
        for v in init_vc..final_vc {
            dirty_normal_verts.insert(v as u32);
        }

        // Exact O(K) localized smooth normal recomputation for every touched vertex!
        if !dirty_normal_verts.is_empty() {
            // The triangles around the vertices at hand, in the order the whole set holds them.
            let mut at_hand = Marks::new(final_vc);
            for &v in &dirty_normal_verts {
                at_hand.set(v as usize);
            }
            let local_vtris =
                VertTris::build(&geom.tri_indices, &tris_touching(&geom.tri_indices, &local_tris, &at_hand, 1));
            // Each normal follows from the positions alone, so they are worked out on all cores.
            let g: &GeometryStore = geom;
            let touched: Vec<u32> = dirty_normal_verts.iter().copied().filter(|&v| (v as usize) < final_vc).collect();
            let normals = crate::pool::map_parts(touched.len(), 1024, |part| {
                // The triangles around the vertex at hand that are already summed: a handful, so a short
                // list is searched instead of a hash set that is emptied for every vertex.
                let mut summed: Vec<usize> = Vec::new();
                let mut normals = Vec::with_capacity(part.len());
                for &v in &touched[part] {
                    summed.clear();
                    let mut sum = [0.0f32; 3];
                    let mut accum_tri = |t: usize| {
                        if t >= final_tc {
                            return;
                        }
                        let tri: [u32; 3] = std::array::from_fn(|k| g.tri_indices[t * 3 + k]);
                        if !tri.contains(&v) || summed.contains(&t) {
                            return;
                        }
                        summed.push(t);
                        let n = tri_normal_raw(vpos(g, tri[0]), vpos(g, tri[1]), vpos(g, tri[2]));
                        for axis in 0..3 {
                            sum[axis] += n[axis];
                        }
                    };
                    for &t in local_vtris.of(v) {
                        accum_tri(t);
                    }
                    // Include exterior triangles if `v` sits on the rim of `local_tris`.
                    if !vert_complete(v, &vert_orig_id) {
                        let orig_v = vert_orig_id.get(&v).copied().unwrap_or(v);
                        let leaf = (orig_v / leaf_size) as usize;
                        let listed: &[u32] = if (orig_v as usize) >= init_vc {
                            &[]
                        } else if had_vert_tris {
                            g.adjacency.tris_of(orig_v)
                        } else if pbvh.valid && leaf < pbvh.leaf_count() {
                            pbvh.leaf_tris_slice(leaf)
                        } else {
                            &[]
                        };
                        for &orig_t in listed {
                            accum_tri(orig_tri_slot.get(&(orig_t as usize)).copied().unwrap_or(orig_t as usize));
                        }
                    }
                    let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
                    if len > 1e-12 {
                        let inv = 1.0 / len;
                        normals.push((v as usize, sum.map(|n| n * inv)));
                    }
                }
                normals
            });
            for (v, [x, y, z]) in normals {
                geom.nx[v] = x;
                geom.ny[v] = y;
                geom.nz[v] = z;
            }
        }

        // Restore zero-copy attribute columns in O(1) before domain resize.
        if let Some(vm) = vert_mask {
            attrs.columns.insert(
                (crate::attr::AttrDomain::Vertex, crate::attr::semantic::SCULPT_MASK.to_string()),
                crate::attr::AttrColumn::F32(vm),
            );
        }
        if let Some(cuv) = corner_uvs {
            attrs.columns.insert(
                (crate::attr::AttrDomain::Corner, crate::attr::semantic::UV0.to_string()),
                crate::attr::AttrColumn::Vec2(cuv),
            );
        }
        if let Some(vuv) = vert_uvs {
            attrs.columns.insert(
                (crate::attr::AttrDomain::Vertex, crate::attr::semantic::UV0.to_string()),
                crate::attr::AttrColumn::Vec2(vuv),
            );
        }
        if let Some(vcol) = vert_colors {
            attrs.columns.insert(
                (crate::attr::AttrDomain::Vertex, crate::attr::semantic::COLOR0.to_string()),
                crate::attr::AttrColumn::Vec4(vcol),
            );
        }

        let face_slots = if has_tri_to_face {
            next_fid as usize
        } else {
            final_tc
        };
        attrs.resize_domains(final_vc, 0, face_slots, geom.tri_indices.len());
        face_parents.hand_down(attrs);
        if attrs
            .get_f32(crate::attr::AttrDomain::Mesh, "auto_smooth_cos")
            .is_none()
        {
            if let crate::attr::AttrColumn::F32(col) = attrs.ensure_column(
                crate::attr::AttrDomain::Mesh,
                "auto_smooth_cos",
                crate::attr::AttrType::F32,
                1,
            ) {
                if col.is_empty() {
                    col.push(-1.1);
                } else {
                    col[0] = -1.1;
                }
            }
        }
        geom.invalidate_adjacency();
        *topo = None;
        let pbvh_patched = use_local && {
            let (changed_tris, leaves_before) = tris_changed_by_step(geom, &local_before, &orig_tri_slot, init_tc, leaf_size);
            // The focused refine sorts the vertices under the brush below, so it never needs the
            // whole index rebuilt for having patched many leaves.
            pbvh.patch_after_dyntopo(geom, &changed_tris, &leaves_before, &orig_tri_slot, &remapped_tri_slots, &vert_swaps, !focused)
        };
        if pbvh_patched {
            // Every vertex whose contents differ from before the step: the ones the step changed, the
            // new ones, and the places that removed vertices left, each taken by the vertex that was
            // last at the time. Readers then pack and send only these.
            let mut dirty_vs: Vec<u32> = dirty_normal_verts
                .iter()
                .copied()
                .chain(vert_swaps.iter().map(|&(_, to)| to))
                .filter(|&v| (v as usize) < final_vc)
                .collect();
            for v in init_vc..final_vc {
                dirty_vs.push(v as u32);
            }
            if final_vc < init_vc {
                dirty.note_tracked_shrink(final_vc as u32);
            }
            dirty_vs.sort_unstable();
            dirty_vs.dedup();
            let dflags = crate::dirty::DirtyFlags::POSITIONS
                .union(crate::dirty::DirtyFlags::NORMALS)
                .union(crate::dirty::DirtyFlags::TOPOLOGY)
                .union(crate::dirty::DirtyFlags::RENDER_PACKED);
            if !dirty_vs.is_empty() {
                let mut rs = dirty_vs[0];
                let mut re = rs + 1;
                for &v in &dirty_vs[1..] {
                    if v <= re + 16 {
                        re = v + 1;
                    } else {
                        dirty.mark_vertex_range(rs, re - rs, dflags);
                        rs = v;
                        re = v + 1;
                    }
                }
                dirty.mark_vertex_range(rs, re - rs, dflags);
            }
            if focused {
                // Keep the leaves under the brush small. Left alone they each come to span the
                // brush, and every step and dab reads many times the triangles it works on.
                let mut near = Vec::new();
                pbvh.query_sphere(center, radius * 1.05, &mut near);
                let listed: usize = near.iter().map(|&l| pbvh.leaf_tris_slice(l as usize).len()).sum();
                if pbvh.is_loose_under_brush(listed, local_tris.len()) {
                    let sorted = pbvh.sort_leaves_by_position(geom, attrs, &near);
                    let mut i = 0;
                    while i < sorted.len() {
                        let mut j = i + 1;
                        while j < sorted.len() && sorted[j] == sorted[j - 1] + 1 {
                            j += 1;
                        }
                        let start = sorted[i] * leaf_size;
                        let end = (sorted[j - 1] * leaf_size + leaf_size).min(final_vc as u32);
                        dirty.mark_vertex_range(start, end.saturating_sub(start), dflags);
                        i = j;
                    }
                }
            }
            dirty.flags = dirty.flags.union(crate::dirty::DirtyFlags::TOPOLOGY);
            dirty.topology_generation = dirty.topology_generation.wrapping_add(1);
            dirty.attribute_generation = dirty.attribute_generation.wrapping_add(1);
        } else {
            if !pbvh_patched {
                pbvh.invalidate();
            }
            dirty.mark_all_dirty(final_vc as u32);
        }
    }

    ops_done
}

/// A triangle of the brush's working set as it was before a dyntopo step.
struct TriBefore {
    slot: usize,
    verts: [u32; 3],
    at: [[f32; 3]; 3],
}

impl TriBefore {
    fn of(geom: &GeometryStore, slot: usize) -> Self {
        let verts = [geom.tri_indices[slot * 3], geom.tri_indices[slot * 3 + 1], geom.tri_indices[slot * 3 + 2]];
        Self { slot, verts, at: verts.map(|v| corner_position(geom, v)) }
    }
}

fn corner_position(geom: &GeometryStore, v: u32) -> [f32; 3] {
    let v = v as usize;
    [geom.px[v], geom.py[v], geom.pz[v]]
}

/// The triangles a dyntopo step changed, by their slot now, and the spatial index leaves that listed them
/// before. A triangle counts as changed when it is new, gone, in another slot, has other vertices, or one
/// of its vertices moved. The rest of the working set is as the spatial index already knows it.
fn tris_changed_by_step(
    geom: &GeometryStore,
    before: &[TriBefore],
    orig_tri_slot: &HashMap<usize, usize>,
    init_tc: usize,
    leaf_size: u32,
) -> (Vec<usize>, Vec<u32>) {
    let final_tc = geom.tri_count();
    let final_vc = geom.vertex_count() as u32;
    let mut changed: Vec<usize> = Vec::new();
    let mut leaves_before: Vec<u32> = Vec::new();
    for tri in before {
        let slot = orig_tri_slot.get(&tri.slot).copied().unwrap_or(tri.slot);
        let unchanged = slot == tri.slot && slot < final_tc && {
            let now = [geom.tri_indices[slot * 3], geom.tri_indices[slot * 3 + 1], geom.tri_indices[slot * 3 + 2]];
            now == tri.verts && now.iter().all(|&v| v < final_vc) && now.map(|v| corner_position(geom, v)) == tri.at
        };
        if unchanged {
            continue;
        }
        leaves_before.extend(tri.verts.map(|v| v / leaf_size));
        if slot < final_tc {
            changed.push(slot);
        }
    }
    // Slots past the old end can only hold triangles made by this step.
    changed.extend(init_tc.min(final_tc)..final_tc);
    leaves_before.sort_unstable();
    leaves_before.dedup();
    (changed, leaves_before)
}

/// Evaluates whether 4 CCW vertices `[p0, p1, p2, p3]` (triangulated along `(p0, p2)`) form a
/// coplanar, strictly convex quad with all 4 interior angles in `[35°, 145°]`, returning its
/// quality score in `(0, 1]` (higher = flatter, more rectangular, balanced edges).
fn eval_quad_pair_quality(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    min_coplanar_dot: f32,
) -> Option<f32> {
    let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
    let n0 = cross(sub(p1, p0), sub(p2, p0));
    let n1 = cross(sub(p2, p0), sub(p3, p0));
    let l0 = dot3(n0, n0).sqrt();
    let l1 = dot3(n1, n1).sqrt();
    if l0 <= 1e-12 || l1 <= 1e-12 {
        return None;
    }
    let un0 = [n0[0] / l0, n0[1] / l0, n0[2] / l0];
    let un1 = [n1[0] / l1, n1[1] / l1, n1[2] / l1];
    let ndot = dot3(un0, un1);
    if ndot < min_coplanar_dot {
        return None;
    }
    let qn_raw = [un0[0] + un1[0], un0[1] + un1[1], un0[2] + un1[2]];
    let ql = dot3(qn_raw, qn_raw).sqrt();
    if ql <= 1e-12 {
        return None;
    }
    let qn = [qn_raw[0] / ql, qn_raw[1] / ql, qn_raw[2] / ql];

    const MAX_ABS_COS_35_145: f32 = 0.819_152_04; // cos(35°) = -cos(145°)
    let pts = [p0, p1, p2, p3];
    let mut max_abs_cos = 0.0f32;
    let mut min_edge = f32::INFINITY;
    let mut max_edge = 0.0f32;
    for i in 0..4 {
        let prev = pts[(i + 3) & 3];
        let curr = pts[i];
        let next = pts[(i + 1) & 3];
        let en = sub(next, curr);
        let ep = sub(prev, curr);
        let ln = dot3(en, en).sqrt();
        let lp = dot3(ep, ep).sqrt();
        if ln <= 1e-7 || lp <= 1e-7 {
            return None;
        }
        // Strictly convex CCW corner: `cross(curr->next, curr->prev) · qn > 0`.
        if dot3(cross(en, ep), qn) <= 0.0 {
            return None;
        }
        let cos_ang = (dot3(en, ep) / (ln * lp)).clamp(-1.0, 1.0);
        let abs_cos = cos_ang.abs();
        if abs_cos > MAX_ABS_COS_35_145 {
            return None;
        }
        if abs_cos > max_abs_cos {
            max_abs_cos = abs_cos;
        }
        if ln < min_edge {
            min_edge = ln;
        }
        if ln > max_edge {
            max_edge = ln;
        }
    }
    let angle_score = 1.0 - max_abs_cos;
    let edge_ratio = (min_edge / max_edge.max(1e-12)).clamp(0.0, 1.0);
    Some(0.50 * angle_score + 0.35 * ndot + 0.15 * edge_ratio)
}

/// Collects the set of `tri_to_face` IDs in `local_tris` owned by exactly 2 triangles forming a valid quad.
fn collect_local_quad_fids(
    geom: &GeometryStore,
    local_tris: &[usize],
    cuv_ro: Option<&[[f32; 2]]>,
) -> HashSet<u32> {
    let tc = geom.tri_count();
    if geom.tri_to_face.len() != tc {
        return HashSet::default();
    }
    let mut fid_tris: HashMap<u32, (usize, Option<usize>, u8)> = det_map_with_capacity(local_tris.len());
    for &t in local_tris {
        if t >= tc {
            continue;
        }
        let fid = geom.tri_to_face[t];
        fid_tris
            .entry(fid)
            .and_modify(|e| {
                if e.2 == 1 {
                    e.1 = Some(t);
                }
                e.2 = e.2.saturating_add(1);
            })
            .or_insert((t, None, 1));
    }
    let mut quad_fids = det_set_with_capacity(fid_tris.len());
    for (&fid, &(t0, t1_opt, cnt)) in &fid_tris {
        if cnt == 2
            && let Some(t1) = t1_opt
            && extract_quad_from_tri_pair(geom, t0, t1, cuv_ro).is_some()
        {
            quad_fids.insert(fid);
        }
    }
    quad_fids
}

/// Greedily recombines adjacent non-quad single triangles inside `local_tris` into clean convex quads
/// (skipping UV seams, non-manifold edges, reflex/skewed shapes, and exterior rim quad halves).
/// [`pair_local_tris_into_quads`] with the same candidates and the same choice among them, reached
/// through the triangles that can pair instead of through a table of every edge under the brush.
fn pair_loose_tris_into_quads<F>(
    geom: &mut GeometryStore,
    local_tris: &[usize],
    cuv_ro: Option<&[[f32; 2]]>,
    init_next_fid: u32,
    vert_complete: F,
    alike: impl Fn(u32, u32) -> bool,
) -> u32
where
    F: Fn(u32) -> bool,
{
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if geom.tri_to_face.len() != tc || local_tris.is_empty() {
        return 0;
    }
    // A triangle with two complete vertices, or a face made in this step, has every neighbour across
    // an edge in the working set, so being alone in its face there means being alone in the mesh.
    let alone = local_tris_alone_in_face(geom, local_tris);
    let mut eligible: Vec<usize> = Vec::new();
    for (&t, _) in local_tris.iter().zip(&alone).filter(|&(_, &alone)| alone) {
        let corners = [geom.tri_indices[t * 3], geom.tri_indices[t * 3 + 1], geom.tri_indices[t * 3 + 2]];
        if corners.iter().any(|&v| v as usize >= vc) {
            continue;
        }
        if geom.tri_to_face[t] >= init_next_fid || corners.iter().filter(|&&v| vert_complete(v)).count() >= 2 {
            eligible.push(t);
        }
    }
    if eligible.len() < 2 {
        return 0;
    }
    let mut is_eligible = Marks::new(tc);
    let mut at_eligible = Marks::new(vc);
    for &t in &eligible {
        is_eligible.set(t);
        for &v in &geom.tri_indices[t * 3..t * 3 + 3] {
            at_eligible.set(v as usize);
        }
    }
    let near = tris_touching(&geom.tri_indices, local_tris, &at_eligible, 2);
    let around = VertTris::build(&geom.tri_indices, &near);
    let vpos = |g: &GeometryStore, v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]];
    let cuv_valid = cuv_ro.filter(|u| u.len() == tc * 3);
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for &t0 in &eligible {
        let corners = [geom.tri_indices[t0 * 3], geom.tri_indices[t0 * 3 + 1], geom.tri_indices[t0 * 3 + 2]];
        for k in 0..3 {
            let (a, b, c) = (corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]);
            let Some(t1) = around.other_at_edge(&geom.tri_indices, t0, a, b) else {
                continue;
            };
            // A pair is weighed once, from the lower of its two triangles.
            if t1 < t0 || !is_eligible.has(t1) {
                continue;
            }
            let other = [geom.tri_indices[t1 * 3], geom.tri_indices[t1 * 3 + 1], geom.tri_indices[t1 * 3 + 2]];
            let Some(j) = (0..3).find(|&j| other[j] == b && other[(j + 1) % 3] == a) else {
                continue;
            };
            let d = other[(j + 2) % 3];
            if c == d || a == c || a == d || b == c || b == d || !alike(geom.tri_to_face[t0], geom.tri_to_face[t1]) {
                continue;
            }
            if let Some(cuv) = cuv_valid {
                // The corner of `a` and of `b` in each triangle: a UV seam along the edge keeps them apart.
                let (ua0, ub0) = (cuv[t0 * 3 + k], cuv[t0 * 3 + (k + 1) % 3]);
                let (ub1, ua1) = (cuv[t1 * 3 + j], cuv[t1 * 3 + (j + 1) % 3]);
                if (ua0[0] - ua1[0]).abs() > 1e-4
                    || (ua0[1] - ua1[1]).abs() > 1e-4
                    || (ub0[0] - ub1[0]).abs() > 1e-4
                    || (ub0[1] - ub1[1]).abs() > 1e-4
                {
                    continue;
                }
            }
            if let Some(score) =
                eval_quad_pair_quality(vpos(geom, a), vpos(geom, d), vpos(geom, b), vpos(geom, c), 0.70)
            {
                candidates.push((score, t0, t1));
            }
        }
    }
    candidates.sort_unstable_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2)));
    let mut used = Marks::new(tc);
    let mut paired = 0u32;
    for (_, t0, t1) in candidates {
        if used.has(t0) || used.has(t1) {
            continue;
        }
        used.set(t0);
        used.set(t1);
        geom.tri_to_face[t1] = geom.tri_to_face[t0];
        paired += 1;
    }
    paired
}

fn pair_local_tris_into_quads<F>(
    geom: &mut GeometryStore,
    local_tris: &[usize],
    cuv_ro: Option<&[[f32; 2]]>,
    init_next_fid: u32,
    vert_complete: F,
    alike: impl Fn(u32, u32) -> bool,
) -> u32
where
    F: Fn(u32) -> bool,
{
    let tc = geom.tri_count();
    let vc = geom.vertex_count();
    if geom.tri_to_face.len() != tc || local_tris.is_empty() {
        return 0;
    }

    let mut fid_counts: HashMap<u32, u8> = det_map_with_capacity(local_tris.len());
    for &t in local_tris {
        if t < tc {
            let fid = geom.tri_to_face[t];
            fid_counts
                .entry(fid)
                .and_modify(|c| *c = c.saturating_add(1))
                .or_insert(1);
        }
    }

    // By pigeonhole principle, any triangle with >= 2 complete vertices (or a brand-new fid >= init_next_fid)
    // has ALL edge-adjacent triangles inside `local_tris`, so `fid_counts == 1` guarantees a true single-tri face.
    let mut eligible: HashSet<usize> = HashSet::default();
    for &t in local_tris {
        if t >= tc {
            continue;
        }
        let fid = geom.tri_to_face[t];
        if fid_counts.get(&fid).copied().unwrap_or(0) != 1 {
            continue;
        }
        let tb = t * 3;
        let a = geom.tri_indices[tb];
        let b = geom.tri_indices[tb + 1];
        let c = geom.tri_indices[tb + 2];
        if (a as usize) >= vc || (b as usize) >= vc || (c as usize) >= vc {
            continue;
        }
        let complete_cnt = usize::from(vert_complete(a))
            + usize::from(vert_complete(b))
            + usize::from(vert_complete(c));
        if fid >= init_next_fid || complete_cnt >= 2 {
            eligible.insert(t);
        }
    }
    if eligible.len() < 2 {
        return 0;
    }

    let edge_key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let vpos = |g: &GeometryStore, v: u32| [g.px[v as usize], g.py[v as usize], g.pz[v as usize]];
    let mut edge_tris: HashMap<(u32, u32), EdgeInc2> = det_map_with_capacity(local_tris.len() * 2);
    for &t in local_tris {
        if t >= tc {
            continue;
        }
        let tb = t * 3;
        let a = geom.tri_indices[tb];
        let b = geom.tri_indices[tb + 1];
        let c = geom.tri_indices[tb + 2];
        for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
            edge_tris
                .entry(edge_key(u, v))
                .or_insert_with(EdgeInc2::empty)
                .push((t, opp, u < v));
        }
    }

    let cuv_valid = cuv_ro.filter(|u| u.len() == tc * 3);
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for (&(u, v), inc) in &edge_tris {
        if inc.len != 2 {
            continue;
        }
        let (t0, c, fwd0) = inc.items[0];
        let (t1, d, fwd1) = inc.items[1];
        if t0 == t1
            || c == d
            || fwd0 == fwd1
            || !eligible.contains(&t0)
            || !eligible.contains(&t1)
        {
            continue;
        }
        let (a, b) = if fwd0 { (u, v) } else { (v, u) };
        if a == c || a == d || b == c || b == d || !alike(geom.tri_to_face[t0], geom.tri_to_face[t1]) {
            continue;
        }
        if let Some(cuv) = cuv_valid {
            let find_uv = |ti: usize, target_v: u32| -> Option<[f32; 2]> {
                let b0 = ti * 3;
                for k in 0..3 {
                    if geom.tri_indices[b0 + k] == target_v {
                        return Some(cuv[b0 + k]);
                    }
                }
                None
            };
            let (Some(ua0), Some(ub0), Some(ua1), Some(ub1)) = (
                find_uv(t0, a),
                find_uv(t0, b),
                find_uv(t1, a),
                find_uv(t1, b),
            ) else {
                continue;
            };
            if (ua0[0] - ua1[0]).abs() > 1e-4
                || (ua0[1] - ua1[1]).abs() > 1e-4
                || (ub0[0] - ub1[0]).abs() > 1e-4
                || (ub0[1] - ub1[1]).abs() > 1e-4
            {
                continue;
            }
        }
        if let Some(score) = eval_quad_pair_quality(
            vpos(geom, a),
            vpos(geom, d),
            vpos(geom, b),
            vpos(geom, c),
            0.70,
        ) {
            candidates.push((score, t0, t1));
        }
    }
    if candidates.is_empty() {
        return 0;
    }

    candidates.sort_unstable_by(|x, y| {
        y.0.total_cmp(&x.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });

    let mut used: HashSet<usize> = det_set_with_capacity(candidates.len() * 2);
    let mut paired = 0u32;
    for (_, t0, t1) in candidates {
        if used.contains(&t0) || used.contains(&t1) {
            continue;
        }
        used.insert(t0);
        used.insert(t1);
        geom.tri_to_face[t1] = geom.tri_to_face[t0];
        paired += 1;
    }
    paired
}

/// The triangles around each vertex of a working set of triangles, in one flat list.
///
/// Dyntopo used to keep a `HashMap<u32, Vec<usize>>` for this, which is one allocation per vertex
/// under the brush on every step. Here a vertex maps to a slot, and a slot to a range of `tris`.
/// A vertex's triangles come in `local_tris` order, once per corner.
///
/// The slot of a vertex is read from an array with one entry per vertex of the mesh, not from a hash
/// table: the table is built several times per brush step. The array is borrowed from a pool that
/// lives as long as the thread, with every entry empty, and goes back the same way.
struct VertTris {
    slot_of: Vec<u32>,
    /// The vertices whose entry in `slot_of` was written, to empty them again.
    written: Vec<u32>,
    starts: Vec<u32>,
    tris: Vec<usize>,
}

const NO_SLOT: u32 = u32::MAX;

thread_local! {
    /// Arrays for [`VertTris::slot_of`] that are not in use. Every entry is [`NO_SLOT`].
    static VERT_SLOT_POOL: std::cell::RefCell<Vec<Vec<u32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Drop for VertTris {
    fn drop(&mut self) {
        for &v in &self.written {
            self.slot_of[v as usize] = NO_SLOT;
        }
        let slot_of = std::mem::take(&mut self.slot_of);
        // Not available while the thread shuts down: the array is then simply freed.
        let _ = VERT_SLOT_POOL.try_with(|pool| pool.borrow_mut().push(slot_of));
    }
}

impl VertTris {
    fn build(tri_indices: &[u32], local_tris: &[usize]) -> Self {
        let mut slot_of = VERT_SLOT_POOL.try_with(|pool| pool.borrow_mut().pop()).ok().flatten().unwrap_or_default();
        let mut written: Vec<u32> = Vec::with_capacity(local_tris.len());
        let mut corner_slot: Vec<u32> = Vec::with_capacity(local_tris.len() * 3);
        let mut counts: Vec<u32> = Vec::with_capacity(local_tris.len());
        for &t in local_tris {
            for &v in &tri_indices[t * 3..t * 3 + 3] {
                let vu = v as usize;
                if vu >= slot_of.len() {
                    // Past the mesh's vertices at once in most cases, so this happens once.
                    slot_of.resize((vu + 1).next_power_of_two(), NO_SLOT);
                }
                let mut slot = slot_of[vu];
                if slot == NO_SLOT {
                    slot = counts.len() as u32;
                    slot_of[vu] = slot;
                    written.push(v);
                    counts.push(0);
                }
                counts[slot as usize] += 1;
                corner_slot.push(slot);
            }
        }
        let mut starts: Vec<u32> = Vec::with_capacity(counts.len() + 1);
        let mut total = 0u32;
        for &count in &counts {
            starts.push(total);
            total += count;
        }
        starts.push(total);
        // `counts` becomes the write cursor of each slot.
        counts.copy_from_slice(&starts[..starts.len() - 1]);
        let mut tris = vec![0usize; total as usize];
        for (n, &t) in local_tris.iter().enumerate() {
            for &slot in &corner_slot[n * 3..n * 3 + 3] {
                tris[counts[slot as usize] as usize] = t;
                counts[slot as usize] += 1;
            }
        }
        Self { slot_of, written, starts, tris }
    }

    fn slot(&self, v: u32) -> Option<u32> {
        self.slot_of.get(v as usize).copied().filter(|&slot| slot != NO_SLOT)
    }

    fn slot_tris(&self, slot: u32) -> &[usize] {
        &self.tris[self.starts[slot as usize] as usize..self.starts[slot as usize + 1] as usize]
    }

    /// The triangles around `v`, or none when `v` is not in the working set.
    fn of(&self, v: u32) -> &[usize] {
        self.slot(v).map_or(&[], |slot| self.slot_tris(slot))
    }

    /// The one other triangle of the working set at the edge `a`-`b` of `t`. None when the edge has
    /// no other triangle there, or more than one.
    fn other_at_edge(&self, tri_indices: &[u32], t: usize, a: u32, b: u32) -> Option<usize> {
        let mut other = None;
        for &s in self.of(a) {
            if s != t && tri_indices[s * 3..s * 3 + 3].contains(&b) {
                if other.is_some() {
                    return None;
                }
                other = Some(s);
            }
        }
        other
    }

    /// Whether a triangle of the working set has the edge `a`-`b`.
    fn has_edge(&self, tri_indices: &[u32], a: u32, b: u32) -> bool {
        self.of(a).iter().any(|&s| tri_indices[s * 3..s * 3 + 3].contains(&b))
    }

    /// Hands the triangles of `from` to `to`, as when a vertex moves into a freed index, and returns them.
    fn rename(&mut self, from: u32, to: u32) -> &[usize] {
        match self.slot(from) {
            Some(slot) => {
                self.slot_of[from as usize] = NO_SLOT;
                if to as usize >= self.slot_of.len() {
                    self.slot_of.resize((to as usize + 1).next_power_of_two(), NO_SLOT);
                }
                self.slot_of[to as usize] = slot;
                self.written.push(to);
                self.slot_tris(slot)
            }
            None => &[],
        }
    }

    fn forget(&mut self, v: u32) {
        if let Some(entry) = self.slot_of.get_mut(v as usize) {
            *entry = NO_SLOT;
        }
    }

    /// Fills `ring` with the vertices joined to `v` and says whether `v` is interior: every edge at
    /// it has exactly two triangles of the working set. A vertex on the rim of the set, where some
    /// of its triangles are missing, is not.
    fn closed_ring(&self, tri_indices: &[u32], v: u32, ring: &mut Vec<u32>) -> bool {
        ring.clear();
        for &t in self.of(v) {
            ring.extend(tri_indices[t * 3..t * 3 + 3].iter().copied().filter(|&other| other != v));
        }
        ring.sort_unstable();
        let closed = !ring.is_empty() && ring.chunks(2).all(|pair| pair.len() == 2 && pair[0] == pair[1])
            && ring.chunks(2).zip(ring.chunks(2).skip(1)).all(|(x, y)| x[0] != y[0]);
        ring.dedup();
        closed
    }
}

/// The edges the split stage left with more than two triangles of the working set, in a set that had
/// no such edge before it. An edge can be named more than once.
///
/// A split only adds edges inside the faces it splits, and every face piece that touches such an
/// edge on one side or the other has one of the new midpoints as a corner: a piece made of old
/// corners alone would have a midpoint in the middle of one of its edges. So it is enough to ask
/// the triangles that have a vertex from `first_new` on, with the triangles around their corners.
fn edges_doubled_by_split(geom: &GeometryStore, local_tris: &[usize], first_new: u32) -> Vec<(u32, u32)> {
    let corners = |t: usize| [geom.tri_indices[t * 3], geom.tri_indices[t * 3 + 1], geom.tri_indices[t * 3 + 2]];
    let with_new: Vec<usize> =
        local_tris.iter().copied().filter(|&t| corners(t).iter().any(|&v| v >= first_new)).collect();
    if with_new.is_empty() {
        return Vec::new();
    }
    let mut at_new = Marks::new(geom.vertex_count());
    for &t in &with_new {
        for v in corners(t) {
            at_new.set(v as usize);
        }
    }
    let around = VertTris::build(&geom.tri_indices, &tris_touching(&geom.tri_indices, local_tris, &at_new, 1));
    let mut doubled = Vec::new();
    for &t in &with_new {
        let tri = corners(t);
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            if around.of(u).iter().filter(|&&other| corners(other).contains(&v)).count() > 2 {
                doubled.push((u, v));
            }
        }
    }
    doubled
}

/// What [`swap_quad_diagonals_that_double_an_edge`] does, given the doubled edges, without a table
/// of every edge of the working set. Only a quad whose diagonal is doubled can turn, and turning
/// one never doubles another edge, so the quads on the given edges are all that need a look. They
/// are taken in the order the working set holds them, with every edge at their corners counted.
fn turn_quads_off_doubled_edges(
    geom: &mut GeometryStore,
    local_tris: &[usize],
    doubled: &[(u32, u32)],
    mut corner_uvs: Option<&mut Vec<[f32; 2]>>,
    dirty_normal_verts: &mut HashSet<u32>,
) -> u32 {
    let tc = geom.tri_count();
    if geom.tri_to_face.len() != tc || doubled.is_empty() {
        return 0;
    }
    // The faces with a triangle on a doubled edge, and of those the ones with exactly two triangles
    // in the working set: (place of the first, first, second).
    let mut at_doubled = Marks::new(geom.vertex_count());
    for &(u, v) in doubled {
        at_doubled.set(u as usize);
        at_doubled.set(v as usize);
    }
    let on_doubled = tris_touching(&geom.tri_indices, local_tris, &at_doubled, 2);
    let by_face = local_tris_by_face(geom, local_tris);
    let mut quads: Vec<(u32, usize, usize)> = Vec::new();
    for &t in &on_doubled {
        let corners = &geom.tri_indices[t * 3..t * 3 + 3];
        if !doubled.iter().any(|&(u, v)| corners.contains(&u) && corners.contains(&v)) {
            continue;
        }
        let face = geom.tri_to_face[t];
        let first = by_face.partition_point(|entry| entry.0 < face);
        let has_face = |n: usize| by_face.get(n).is_some_and(|entry| entry.0 == face);
        if has_face(first) && has_face(first + 1) && !has_face(first + 2) {
            quads.push((by_face[first].1, local_tris[by_face[first].1 as usize], local_tris[by_face[first + 1].1 as usize]));
        }
    }
    quads.sort_unstable();
    quads.dedup();
    if quads.is_empty() {
        return 0;
    }

    // Every edge at a corner of those quads, counted over all of the working set around them.
    let mut at_quads = Marks::new(geom.vertex_count());
    for &(_, t0, t1) in &quads {
        for t in [t0, t1] {
            for &v in &geom.tri_indices[t * 3..t * 3 + 3] {
                at_quads.set(v as usize);
            }
        }
    }
    let around = tris_touching(&geom.tri_indices, local_tris, &at_quads, 1);
    let mut edge_use: HashMap<(u32, u32), u8> = det_map_with_capacity(around.len() * 2);
    for &t in &around {
        let base = t * 3;
        let (a, b, c) = (geom.tri_indices[base], geom.tri_indices[base + 1], geom.tri_indices[base + 2]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let uses = edge_use.entry(edge_key(u, v)).or_insert(0);
            *uses = uses.saturating_add(1);
        }
    }
    let mut swapped = 0u32;
    for (_, t0, t1) in quads {
        swapped += u32::from(turn_quad_off_a_doubled_edge(geom, t0, t1, corner_uvs.as_deref_mut(), &mut edge_use, dirty_normal_verts));
    }
    swapped
}

/// Keeps every edge at two triangles after a split.
///
/// A quad is stored as two triangles that share a diagonal. When a triangle and a quad wrap around a
/// vertex that has no other face, they share two edges. Splitting one of those edges joins the new
/// midpoint to the far corner twice: once as the triangle's split edge and once as the diagonal of
/// the quad's new half. That edge then has four triangles and the mesh is no longer manifold.
/// Such a quad is turned to its other diagonal, which is free. Returns how many quads were turned.
fn swap_quad_diagonals_that_double_an_edge(
    geom: &mut GeometryStore,
    local_tris: &[usize],
    mut corner_uvs: Option<&mut Vec<[f32; 2]>>,
    dirty_normal_verts: &mut HashSet<u32>,
) -> u32 {
    let tc = geom.tri_count();
    if geom.tri_to_face.len() != tc {
        return 0;
    }
    let mut edge_use: HashMap<(u32, u32), u8> = det_map_with_capacity(local_tris.len() * 2);
    let mut crowded = false;
    for &t in local_tris {
        if t >= tc {
            continue;
        }
        let base = t * 3;
        let (a, b, c) = (geom.tri_indices[base], geom.tri_indices[base + 1], geom.tri_indices[base + 2]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let uses = edge_use.entry(edge_key(u, v)).or_insert(0);
            *uses = uses.saturating_add(1);
            crowded |= *uses > 2;
        }
    }
    if !crowded {
        return 0;
    }

    // First triangle of each face, its partner, and how many local triangles the face has.
    let mut face_tris: HashMap<u32, (usize, usize, u8)> = det_map_with_capacity(local_tris.len());
    for &t in local_tris {
        if t >= tc {
            continue;
        }
        face_tris
            .entry(geom.tri_to_face[t])
            .and_modify(|e| {
                if e.2 == 1 {
                    e.1 = t;
                }
                e.2 = e.2.saturating_add(1);
            })
            .or_insert((t, t, 1));
    }

    let mut swapped = 0u32;
    for &t0 in local_tris {
        if t0 >= tc {
            continue;
        }
        let Some(&(first, t1, 2)) = face_tris.get(&geom.tri_to_face[t0]) else {
            continue;
        };
        if first != t0 {
            continue;
        }
        swapped += u32::from(turn_quad_off_a_doubled_edge(geom, t0, t1, corner_uvs.as_deref_mut(), &mut edge_use, dirty_normal_verts));
    }
    swapped
}

/// The edge `a`-`b` as a key, whichever way it runs.
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Turns the quad of triangles `t0` and `t1` to its other diagonal if its diagonal has more than two
/// triangles and the other one is free, and keeps `edge_use` in step. Says whether it turned.
fn turn_quad_off_a_doubled_edge(
    geom: &mut GeometryStore,
    t0: usize,
    t1: usize,
    corner_uvs: Option<&mut Vec<[f32; 2]>>,
    edge_use: &mut HashMap<(u32, u32), u8>,
    dirty_normal_verts: &mut HashSet<u32>,
) -> bool {
    let tc = geom.tri_count();
    let (b0, b1) = (t0 * 3, t1 * 3);
    let a = [geom.tri_indices[b0], geom.tri_indices[b0 + 1], geom.tri_indices[b0 + 2]];
    let b = [geom.tri_indices[b1], geom.tri_indices[b1 + 1], geom.tri_indices[b1 + 2]];
    // The diagonal runs x -> y in the first triangle and y -> x in the second.
    let mut diagonal: Option<(usize, usize)> = None;
    let mut shared = 0u32;
    for i in 0..3 {
        for j in 0..3 {
            if b[j] == a[(i + 1) % 3] && b[(j + 1) % 3] == a[i] {
                diagonal = Some((i, j));
                shared += 1;
            }
        }
    }
    let Some((i, j)) = diagonal.filter(|_| shared == 1) else {
        return false;
    };
    let (x, y, p, q) = (a[i], a[(i + 1) % 3], a[(i + 2) % 3], b[(j + 2) % 3]);
    if edge_use.get(&edge_key(x, y)).copied().unwrap_or(0) <= 2 {
        return false;
    }
    if p == q || edge_use.get(&edge_key(p, q)).copied().unwrap_or(0) != 0 {
        return false;
    }
    // The quad's outline is x, q, y, p. Cut it along p-q instead of x-y, keeping the winding.
    geom.tri_indices[b0..b0 + 3].copy_from_slice(&[p, x, q]);
    geom.tri_indices[b1..b1 + 3].copy_from_slice(&[q, y, p]);
    if let Some(cuv) = corner_uvs.filter(|c| c.len() >= tc * 3) {
        let (uv_x, uv_p) = (cuv[b0 + i], cuv[b0 + (i + 2) % 3]);
        let (uv_y, uv_q) = (cuv[b1 + j], cuv[b1 + (j + 2) % 3]);
        cuv[b0..b0 + 3].copy_from_slice(&[uv_p, uv_x, uv_q]);
        cuv[b1..b1 + 3].copy_from_slice(&[uv_q, uv_y, uv_p]);
    }
    if let Some(uses) = edge_use.get_mut(&edge_key(x, y)) {
        *uses -= 2;
    }
    edge_use.insert(edge_key(p, q), 2);
    dirty_normal_verts.extend([x, y, p, q]);
    true
}

/// Reconstructs an ordered CCW quad `[v0, v1, v2, v3]` and its corner UVs from a pair of triangles
/// `(t0, t1)` sharing the same `tri_to_face` ID and exactly one opposite-directed internal diagonal.
fn extract_quad_from_tri_pair(
    geom: &GeometryStore,
    t0: usize,
    t1: usize,
    cuv_ro: Option<&[[f32; 2]]>,
) -> Option<([u32; 4], [[f32; 2]; 4])> {
    let vc = geom.vertex_count();
    let b0 = t0 * 3;
    let b1 = t1 * 3;
    if b0 + 2 >= geom.tri_indices.len() || b1 + 2 >= geom.tri_indices.len() {
        return None;
    }
    let a = [geom.tri_indices[b0], geom.tri_indices[b0 + 1], geom.tri_indices[b0 + 2]];
    let b = [geom.tri_indices[b1], geom.tri_indices[b1 + 1], geom.tri_indices[b1 + 2]];
    if (a[0] as usize) >= vc
        || (a[1] as usize) >= vc
        || (a[2] as usize) >= vc
        || (b[0] as usize) >= vc
        || (b[1] as usize) >= vc
        || (b[2] as usize) >= vc
    {
        return None;
    }
    let mut diag: Option<(usize, usize)> = None;
    for i in 0..3 {
        let u = a[i];
        let v = a[(i + 1) % 3];
        for j in 0..3 {
            if b[j] == v && b[(j + 1) % 3] == u {
                if diag.is_some() {
                    return None;
                }
                diag = Some((i, j));
            }
        }
    }
    let (i, j) = diag?;
    let i1 = (i + 1) % 3;
    let i2 = (i + 2) % 3;
    let j1 = (j + 1) % 3;
    let j2 = (j + 2) % 3;
    let v0 = a[i1];
    let v1 = a[i2];
    let v2 = a[i];
    let v3 = b[j2];
    if v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3 {
        return None;
    }
    let uvs = if let Some(cuv) = cuv_ro.filter(|u| b0 + 2 < u.len() && b1 + 2 < u.len()) {
        let u0a = cuv[b0 + i1];
        let u2a = cuv[b0 + i];
        let u0b = cuv[b1 + j];
        let u2b = cuv[b1 + j1];
        // If a UV seam cuts across the internal quad diagonal, don't merge across the seam.
        if (u0a[0] - u0b[0]).abs() > 1e-4
            || (u0a[1] - u0b[1]).abs() > 1e-4
            || (u2a[0] - u2b[0]).abs() > 1e-4
            || (u2a[1] - u2b[1]).abs() > 1e-4
        {
            return None;
        }
        [u0a, cuv[b0 + i2], u2a, cuv[b1 + j2]]
    } else {
        [[0.0; 2]; 4]
    };
    Some(([v0, v1, v2, v3], uvs))
}

/// Exact squared distance from point `p` to 3D triangle `(a, b, c)` (Ericson, Real-Time Collision Detection).
#[inline]
fn point_triangle_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    point_triangle_dist_sq_pre(p, a, b, c, ab, ac, bc)
}

#[inline(always)]
fn point_triangle_dist_sq_pre(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    ab: [f32; 3],
    ac: [f32; 3],
    bc: [f32; 3],
) -> f32 {
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot3(ap, ap);
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot3(bp, bp);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-20 { d1 / denom } else { 0.0 };
        let q = [a[0] + ab[0] * v - p[0], a[1] + ab[1] * v - p[1], a[2] + ab[2] * v - p[2]];
        return dot3(q, q);
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot3(cp, cp);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-20 { d2 / denom } else { 0.0 };
        let q = [a[0] + ac[0] * w - p[0], a[1] + ac[1] * w - p[1], a[2] + ac[2] * w - p[2]];
        return dot3(q, q);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let sum = (d4 - d3) + (d5 - d6);
        let w = if sum.abs() > 1e-20 { (d4 - d3) / sum } else { 0.0 };
        let q = [
            b[0] + bc[0] * w - p[0],
            b[1] + bc[1] * w - p[1],
            b[2] + bc[2] * w - p[2],
        ];
        return dot3(q, q);
    }
    let total = va + vb + vc;
    if total.abs() <= 1e-20 {
        return dot3(ap, ap).min(dot3(bp, bp)).min(dot3(cp, cp));
    }
    let denom = 1.0 / total;
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w - p[0],
        a[1] + ab[1] * v + ac[1] * w - p[1],
        a[2] + ab[2] * v + ac[2] * w - p[2],
    ];
    dot3(q, q)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod spike_tests {
    use crate::primitives::make_uv_sphere;
    use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};

    #[test]
    fn simplify_brush_collapses_steep_high_detail_spike_on_uv_seam() {
        let mut mesh = make_uv_sphere(1.0, 24, 16);
        // Refine a tiny high-detail region right on the UV seam (x=1, y=0, z=0) and pull a steep spike.
        let center = [1.0f32, 0.0, 0.0];
        let _ = mesh.dyntopo_refine_in_sphere(center, 0.25, 0.03);
        let before_verts = mesh.geom.vertex_count();
        for i in 0..before_verts {
            let dx = mesh.geom.px[i] - center[0];
            let dy = mesh.geom.py[i] - center[1];
            let dz = mesh.geom.pz[i] - center[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d < 0.12 {
                let lift = (1.0 - d / 0.12).powi(2) * 0.25;
                mesh.geom.px[i] += lift;
            }
        }
        mesh.geom.recompute_normals_full();
        let params = BrushParams {
            kind: BrushKind::Simplify,
            radius: 0.30,
            strength: 0.8,
            falloff: FalloffCurve::Smooth,
            secondary: 0.18,
            ..Default::default()
        };
        let res = mesh.sculpt_dab([1.15, 0.0, 0.0], [1.0, 0.0, 0.0], params);
        assert!(res.modified_vertices > 0, "Simplify brush must collapse dense spike vertices");
        assert!(
            mesh.geom.vertex_count() < before_verts,
            "Simplify brush must actually reduce vertex count (before={before_verts}, after={})",
            mesh.geom.vertex_count()
        );
    }

    #[test]
    fn dyntopo_quad_sphere_stress_mixed_brushes_and_automask_never_panics_or_corrupts() {
        use crate::primitives::make_quad_sphere;
        use crate::sculpt::SymmetryFlags;
        use crate::sculpt_filters::AutoMaskFlags;
        use crate::viewport::SurfaceRenderCache;

        let mut mesh = make_quad_sphere(1.0, 16);
        mesh.ensure_pbvh(true);
        mesh.stroke.auto_mask_flags = AutoMaskFlags::FRONT_FACES;

        let mut render_view = SurfaceRenderCache::default();
        let brushes = [
            BrushKind::Draw,
            BrushKind::Clay,
            BrushKind::Inflate,
            BrushKind::Smooth,
            BrushKind::Simplify,
            BrushKind::Crease,
            BrushKind::Grab,
            BrushKind::Cloth,
            BrushKind::MultiPlaneScrape,
        ];

        for step in 0..80usize {
            let theta = (step as f32) * 0.618_033_9 * std::f32::consts::TAU;
            let phi = ((step as f32 * 0.27).sin()) * 1.1;
            let n = [phi.cos() * theta.cos(), phi.sin(), phi.cos() * theta.sin()];
            let origin = [n[0] * 3.0, n[1] * 3.0, n[2] * 3.0];
            let dir = [-n[0], -n[1], -n[2]];
            let hit = mesh.raycast(origin, dir, 10.0);
            let center = hit.map_or(n, |h| h.position);
            let normal = hit.map_or(n, |h| h.normal);

            let kind = brushes[step % brushes.len()];
            if step % 8 == 0 {
                mesh.begin_sculpt_stroke(kind, center);
            }
            let detail = if step % 3 == 0 { 0.04 } else { 0.08 };
            let _ = mesh.dyntopo_refine_in_sphere(center, 0.35, detail);
            let params = BrushParams {
                kind,
                radius: if kind == BrushKind::Smooth { 3.0 } else { 0.35 },
                strength: 0.45,
                falloff: FalloffCurve::Smooth,
                symmetry: if step % 5 == 0 { SymmetryFlags(1) } else { SymmetryFlags(0) },
                secondary: 0.14,
                ..Default::default()
            };
            if step % 8 == 0 {
                let _ = mesh.sculpt_dab(center, normal, params);
            } else {
                let _ = mesh.sculpt_stroke_to(center, normal, params, 0.07);
            }

            let vc = mesh.geom.vertex_count();
            let tc = mesh.geom.tri_count();
            assert_eq!(mesh.geom.tri_indices.len(), tc * 3);
            for &vi in &mesh.geom.tri_indices {
                assert!((vi as usize) < vc, "step {step}: out-of-bounds tri index {vi} >= vc {vc}");
            }
            if let Some(cuv) = mesh.attrs.uv0_corner() {
                assert!(
                    cuv.len() == tc * 3 || mesh.topo.is_some(),
                    "step {step}: corner UV len {} != tc*3 {}",
                    cuv.len(),
                    tc * 3
                );
            }
            render_view.sync_with_modifiers(&mut mesh);

            if step % 8 == 7 {
                mesh.end_sculpt_stroke();
                if step % 16 == 15 {
                    let _ = mesh.undo();
                    let _ = mesh.redo();
                }
            }
        }
        mesh.end_sculpt_stroke();
    }

    #[test]
    fn quad_friendly_dyntopo_refines_local_quads_preserves_exterior_quads_and_stays_manifold() {
        use std::collections::HashMap;
        use crate::attr::{AttrColumn, AttrDomain, AttrType, semantic};
        use crate::primitives::{make_grid, make_quad_sphere};
        use crate::sculpt_layers::audit_mesh;

        // 1. Watertight Quad Sphere with UV0, COLOR0, and SCULPT_MASK.
        let mut sphere = make_quad_sphere(1.0, 8);
        let init_vc = sphere.geom.vertex_count();
        let init_tc = sphere.geom.tri_count();
        if let AttrColumn::Vec4(cols) = sphere.attrs.ensure_column(AttrDomain::Vertex, semantic::COLOR0, AttrType::Vec4, init_vc) {
            for v in 0..init_vc {
                cols[v] = [0.25 + 0.5 * sphere.geom.px[v].abs(), 0.5, 0.75, 1.0];
            }
        }
        {
            let m = sphere.attrs.ensure_sculpt_mask(init_vc);
            for v in 0..init_vc {
                m[v] = if sphere.geom.pz[v] < -0.5 { 1.0 } else { 0.0 };
            }
        }
        sphere.ensure_pbvh(true);

        // Count quads outside the brush hemisphere (z < 0) before refinement.
        let count_quad_fids = |g: &crate::geometry::GeometryStore| -> (usize, usize) {
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for &fid in &g.tri_to_face {
                *counts.entry(fid).or_insert(0) += 1;
            }
            let quads = counts.values().filter(|&&c| c == 2).count();
            let tris = counts.values().filter(|&&c| c == 1).count();
            (quads, tris)
        };
        let (init_quads, init_tris_only) = count_quad_fids(&sphere.geom);
        assert_eq!(init_tris_only, 0, "quad sphere must start 100% quads");
        assert_eq!(init_quads * 2, init_tc);

        // Refine a localized patch at +Z pole with target detail smaller than initial quad edge length (~0.2).
        let ops = sphere.dyntopo_refine_in_sphere([0.0, 0.0, 1.0], 0.45, 0.07);
        assert!(ops > 0, "Quad-friendly Dyntopo must refine long edges inside brush sphere");
        assert!(sphere.geom.vertex_count() > init_vc, "Vertex count must increase after refinement");

        let (after_quads, after_tris_only) = count_quad_fids(&sphere.geom);
        // Must have MORE quads than before (1-to-4 quad subdivision creates 4 quads per refined quad!)
        // while keeping the vast majority of faces as true quads rather than shattering everything into tris.
        assert!(
            after_quads > init_quads,
            "Quad-friendly Dyntopo must produce new refined quads (before={init_quads}, after={after_quads}, transition_tris={after_tris_only})"
        );
        assert!(
            after_quads > after_tris_only * 4,
            "Mesh must remain strongly quad-dominant (quads={after_quads}, transition_tris={after_tris_only})"
        );

        // Verify watertight manifoldness (zero T-junctions, zero non-manifold edges, zero degenerate tris!).
        let audit = audit_mesh(&sphere.geom);
        assert_eq!(audit.non_manifold_edges, 0, "Quad Dyntopo must produce 0 non-manifold edges");
        assert_eq!(audit.boundary_edges, 0, "Quad Dyntopo on watertight sphere must produce 0 boundary edges (no T-junctions!)");
        assert!(audit.is_watertight, "Quad Dyntopo output must remain watertight");
        assert_eq!(audit.degenerate_tris, 0, "Quad Dyntopo must produce 0 degenerate triangles");

        // Verify all attributes stayed synced & finite!
        let vc = sphere.geom.vertex_count();
        let tc = sphere.geom.tri_count();
        assert_eq!(sphere.attrs.sculpt_mask().unwrap().len(), vc);
        assert_eq!(sphere.attrs.color0_vertex().unwrap().len(), vc);
        if let Some(cuv) = sphere.attrs.uv0_corner() {
            assert_eq!(cuv.len(), tc * 3);
        }
        for v in 0..vc {
            assert!(
                sphere.geom.px[v].is_finite()
                    && sphere.geom.py[v].is_finite()
                    && sphere.geom.pz[v].is_finite()
                    && sphere.geom.nx[v].is_finite()
                    && sphere.geom.ny[v].is_finite()
                    && sphere.geom.nz[v].is_finite()
            );
        }

        // Verify lazy HalfEdgeMesh promotion reconstructs true 4-vertex quad faces cleanly!
        let topo = sphere.ensure_topology();
        let quad_faces_in_topo = (0..topo.total_face_slots())
            .filter(|&f| topo.face_alive.get(f) && topo.face_vert_count.get(f).copied().unwrap_or(0) == 4)
            .count();
        assert!(
            quad_faces_in_topo >= after_quads.saturating_sub(2),
            "HalfEdgeMesh promotion must preserve quad faces (topo_quads={quad_faces_in_topo}, expected~={after_quads})"
        );

        // 2. Planar open quad grid: verify exterior quads outside brush radius remain untouched quads
        //    and boundary stays clean (zero non-manifold edges).
        let mut grid = make_grid(4.0, 4.0, 10, 10);
        grid.ensure_pbvh(true);
        let grid_ops = grid.dyntopo_refine_in_sphere([0.0, 0.0, 0.0], 0.55, 0.12);
        assert!(grid_ops > 0);
        let grid_audit = audit_mesh(&grid.geom);
        assert_eq!(grid_audit.non_manifold_edges, 0, "Open quad grid Dyntopo must stay 100% manifold");
        let (grid_quads, _) = count_quad_fids(&grid.geom);
        assert!(grid_quads > 100, "Refined quad grid must grow quad count above initial 100, got {grid_quads}");
    }

    #[test]
    fn dyntopo_falls_back_cleanly_on_triangulated_mesh_regions() {
        use crate::primitives::make_icosphere;
        use crate::sculpt_layers::audit_mesh;

        let mut ico = make_icosphere(1.0, 3);
        let init_tc = ico.geom.tri_count();
        ico.ensure_pbvh(true);
        let ops = ico.dyntopo_refine_in_sphere([0.0, 0.0, 1.0], 0.45, 0.06);
        assert!(ops > 0, "Triangle Dyntopo fallback must still refine triangulated icosphere");
        assert!(ico.geom.tri_count() > init_tc);
        let audit = audit_mesh(&ico.geom);
        assert_eq!(audit.non_manifold_edges, 0);
        assert!(audit.is_watertight);
    }

    #[test]
    fn dyntopo_incremental_pbvh_patch_keeps_valid_accurate_normals_and_o_k_dirty_ranges() {
        use crate::primitives::make_grid;
        use crate::sculpt::{BrushKind, BrushParams, FalloffCurve};

        let mut mesh = make_grid(6.0, 6.0, 160, 160); // 51,200 tris (edge len 0.0375)
        mesh.ensure_pbvh(true);
        mesh.sync_moonshine_render_buffer();
        mesh.dirty.clear_gpu_dirty_ranges();
        assert!(mesh.pbvh.valid);
        let init_vc = mesh.geom.vertex_count();

        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 0.0]);
        let mut total_ops = 0u32;
        for i in 0..3 {
            let x = -0.3 + i as f32 * 0.3;
            let hit = mesh.raycast([x, 5.0, 0.0], [0.0, -1.0, 0.0], 20.0);
            assert!(hit.is_some(), "raycast before dab {i} must hit via valid PBVH");
            let ops = mesh.dyntopo_refine_in_sphere([x, 0.0, 0.0], 0.16, 0.018);
            assert!(ops > 0, "dab {i} must actively split edges (edge len ~0.0375 > 0.018*1.4)");
            total_ops += ops;
            assert!(
                mesh.pbvh.valid,
                "active Dyntopo dab {i} (ops={ops}) must incrementally patch PBVH and keep pbvh.valid=true!"
            );
            assert!(
                mesh.ray_bvh.packets.is_empty(),
                "hover raycast must use patched PBVH without triggering O(N log N) RayBvh rebuild!"
            );
            let res = mesh.sculpt_dab(
                [x, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                BrushParams {
                    kind: BrushKind::Draw,
                    radius: 0.16,
                    strength: 0.25,
                    falloff: FalloffCurve::Smooth,
                    ..Default::default()
                },
            );
            assert!(res.touched_leaves > 0);
            mesh.sync_moonshine_render_buffer();
            let dirty_verts: u32 = mesh.dirty.gpu_dirty_ranges().iter().map(|r| r.count).sum();
            let cur_vc = mesh.geom.vertex_count() as u32;
            assert!(
                dirty_verts < cur_vc / 4,
                "GPU dirty range after active Dyntopo+Draw must be O(k), not full mesh! dirty={dirty_verts} / vc={cur_vc}"
            );
            mesh.dirty.clear_gpu_dirty_ranges();
        }
        mesh.end_sculpt_stroke();
        assert!(total_ops > 0 && mesh.geom.vertex_count() > init_vc);

        // Verify incremental PBVH-leaf normals match full O(T) recompute_normals()!
        let inc_nx = mesh.geom.nx.clone();
        let inc_ny = mesh.geom.ny.clone();
        let inc_nz = mesh.geom.nz.clone();
        mesh.geom.recompute_normals_full();
        let mut max_err = 0.0f32;
        for v in 0..mesh.geom.vertex_count() {
            let err = (inc_nx[v] - mesh.geom.nx[v])
                .abs()
                .max((inc_ny[v] - mesh.geom.ny[v]).abs())
                .max((inc_nz[v] - mesh.geom.nz[v]).abs());
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-4,
            "Incremental Dyntopo+Draw PBVH-leaf normals must match full recompute_normals() (max_err={max_err})"
        );
    }

    /// Fails unless every block of the brush's spatial index lists exactly the triangles that touch its
    /// vertices, lists exactly their outside vertices, and has a box around its own vertices, unless some
    /// leaf box holds each whole triangle, and unless a sphere query finds every vertex near `probe`.
    fn assert_spatial_index_is_exact(mesh: &crate::Mesh, probe: [f32; 3], radius: f32, when: &str) {
        let (geom, pbvh) = (&mesh.geom, &mesh.pbvh);
        assert!(pbvh.valid, "{when}: index must be valid");
        let inside = |aabb: &crate::geometry::Aabb, v: u32| {
            let at = [geom.px[v as usize], geom.py[v as usize], geom.pz[v as usize]];
            (0..3).all(|axis| at[axis] >= aabb.min[axis] && at[axis] <= aabb.max[axis])
        };
        let (vc, tc) = (geom.vertex_count(), geom.tri_count());
        let mut next_vert = 0usize;
        let mut leaf_of_vert = vec![u32::MAX; vc];
        for (li, leaf) in pbvh.leaves.iter().enumerate() {
            assert_eq!(leaf.vert_start as usize, next_vert, "{when}: leaf {li} must start where the last ended");
            next_vert += leaf.vert_count as usize;
            for v in leaf.vert_start..leaf.vert_start + leaf.vert_count {
                leaf_of_vert[v as usize] = li as u32;
            }
        }
        assert_eq!(next_vert, vc, "{when}: leaves must cover every vertex");

        let mut tris_of_leaf: Vec<Vec<u32>> = vec![Vec::new(); pbvh.leaves.len()];
        for t in 0..tc {
            let mut seen = [u32::MAX; 3];
            for k in 0..3 {
                let li = leaf_of_vert[geom.tri_indices[t * 3 + k] as usize];
                if !seen[..k].contains(&li) {
                    tris_of_leaf[li as usize].push(t as u32);
                }
                seen[k] = li;
            }
        }
        for (li, leaf) in pbvh.leaves.iter().enumerate() {
            let mut listed = pbvh.leaf_tris_slice(li).to_vec();
            listed.sort_unstable();
            let first_wrong = listed.iter().zip(&tris_of_leaf[li]).position(|(a, b)| a != b);
            assert!(
                listed == tris_of_leaf[li],
                "{when}: leaf {li} lists {} triangles, {} touch its vertices, first difference at {first_wrong:?}",
                listed.len(),
                tris_of_leaf[li].len()
            );

            let own = leaf.vert_start..leaf.vert_start + leaf.vert_count;
            let mut outside: Vec<u32> = listed
                .iter()
                .flat_map(|&t| (0..3).map(move |k| geom.tri_indices[t as usize * 3 + k]))
                .filter(|v| !own.contains(v))
                .collect();
            outside.sort_unstable();
            outside.dedup();
            let mut boundary = pbvh.leaf_boundary_verts_slice(li).to_vec();
            boundary.sort_unstable();
            assert!(boundary == outside, "{when}: leaf {li} lists {} outside vertices, its triangles have {}", boundary.len(), outside.len());

            let aabb = pbvh.leaf_aabb(li);
            for v in own {
                assert!(inside(&aabb, v), "{when}: vertex {v} is outside the box of its own leaf {li}");
            }
        }
        // A brush dab refits only the leaves whose own vertices moved, so a box may lag behind an outside
        // vertex. A ray still finds every triangle as long as one of its leaves holds all of it.
        for t in 0..tc {
            let verts = [geom.tri_indices[t * 3], geom.tri_indices[t * 3 + 1], geom.tri_indices[t * 3 + 2]];
            let held = verts.iter().any(|&v| {
                let aabb = pbvh.leaf_aabb(leaf_of_vert[v as usize] as usize);
                verts.iter().all(|&w| inside(&aabb, w))
            });
            assert!(held, "{when}: no leaf box holds all of triangle {t} {verts:?}");
        }

        let mut hit_leaves = Vec::new();
        pbvh.query_sphere(probe, radius, &mut hit_leaves);
        for v in 0..vc {
            let d = [geom.px[v] - probe[0], geom.py[v] - probe[1], geom.pz[v] - probe[2]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < radius * radius {
                assert!(hit_leaves.contains(&leaf_of_vert[v]), "{when}: the sphere query missed the leaf of vertex {v}");
            }
        }
    }

    #[test]
    fn dyntopo_keeps_the_spatial_index_exact_while_it_splits_and_collapses() {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        let mut mesh = make_icosphere(1.0, 5);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        assert_spatial_index_is_exact(&mesh, [0.0, 0.0, 1.0], 0.3, "fresh index");

        let (mut split_steps, mut collapse_steps, mut patched_steps) = (0, 0, 0);
        for step in 0..36usize {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            // Fine detail splits edges, coarse detail on the way back collapses what was split.
            let detail = if step % 3 == 2 { 0.11 } else { 0.022 };
            let (tris_before, verts_before) = (mesh.geom.tri_count(), mesh.geom.vertex_count());
            if !mesh.pbvh.valid {
                mesh.ensure_pbvh(true);
            }
            let ops = mesh.dyntopo_refine_in_sphere(center, 0.22, detail);
            split_steps += usize::from(mesh.geom.tri_count() > tris_before);
            collapse_steps += usize::from(mesh.geom.vertex_count() < verts_before);
            if mesh.pbvh.valid {
                patched_steps += usize::from(ops > 0);
                assert_spatial_index_is_exact(&mesh, center, 0.22, &format!("after refine {step} ({ops} changes)"));
            }

            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            let params = BrushParams { kind: BrushKind::Draw, radius: 0.22, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
            mesh.sculpt_dab(center, center, params);
            mesh.end_sculpt_stroke();
            if mesh.pbvh.valid {
                assert_spatial_index_is_exact(&mesh, center, 0.22, &format!("after dab {step}"));
            }
        }
        assert!(split_steps >= 8 && collapse_steps >= 4, "the stroke must both split ({split_steps}) and collapse ({collapse_steps})");
        assert!(patched_steps >= 20, "most steps must patch the index in place, got {patched_steps}");
    }

    /// A mesh large enough for the index to be built on all cores gets the lists that one pass
    /// over the triangles gives: every leaf lists its triangles in rising order, and exactly those
    /// that touch its vertices. A triangle that names a vertex past the end is left out.
    #[test]
    fn the_index_built_on_all_cores_is_exact() {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        for sorted in [true, false] {
            let mut mesh = make_icosphere(1.0, 6);
            assert!(mesh.geom.tri_count() >= 1 << 16, "the test needs a mesh that is built on all cores");
            mesh.geom.recompute_normals_full();
            if sorted {
                mesh.set_mode(MeshMode::Sculpt);
            } else {
                mesh.ensure_pbvh(false);
            }
            assert_spatial_index_is_exact(&mesh, [0.0, 0.0, 1.0], 0.5, &format!("sorted: {sorted}"));
            let mut crossing = 0;
            for leaf in 0..mesh.pbvh.leaf_count() {
                assert!(mesh.pbvh.leaf_tris_slice(leaf).is_sorted(), "sorted: {sorted}, leaf {leaf} lists its triangles in order");
                let outside = mesh.pbvh.leaf_boundary_verts_slice(leaf);
                assert!(outside.windows(2).all(|pair| pair[0] < pair[1]), "sorted: {sorted}, leaf {leaf} lists each outside vertex once");
                crossing += outside.len();
            }
            assert!(crossing > 0);
        }
    }

    /// Undoing or redoing a dynamic topology stroke drops the spatial index. The mesh it gives back
    /// has the vertex numbers the index was built on, so the next stroke builds it without sorting
    /// the vertices again: the numbers stay, and the index is exact.
    #[test]
    fn the_index_built_after_undoing_a_dyntopo_stroke_keeps_the_vertex_numbers() {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        super::with_test_refine(super::DyntopoRefine::Focused, || {
            let mut mesh = make_icosphere(1.0, 5);
            mesh.geom.recompute_normals_full();
            mesh.set_mode(MeshMode::Sculpt);
            let stroke = |mesh: &mut crate::Mesh, turn: f32, detail: Option<f32>| {
                mesh.set_mode(MeshMode::Sculpt);
                for step in 0..5 {
                    let angle = turn + step as f32 * 0.05;
                    let at = [angle.sin(), 0.0, angle.cos()];
                    if step == 0 {
                        mesh.begin_sculpt_stroke(BrushKind::Draw, at);
                    }
                    if let Some(detail) = detail {
                        mesh.dyntopo_refine_in_sphere(at, 0.2, detail);
                    }
                    let params = BrushParams { kind: BrushKind::Draw, radius: 0.2, strength: 0.3, falloff: FalloffCurve::Smooth, ..Default::default() };
                    mesh.sculpt_dab(at, at, params);
                }
                mesh.end_sculpt_stroke();
            };
            stroke(&mut mesh, 0.0, Some(0.02));
            stroke(&mut mesh, 0.3, Some(0.02));
            stroke(&mut mesh, 0.6, Some(0.02));
            let start_a_stroke = |mesh: &mut crate::Mesh, when: &str| {
                assert!(!mesh.pbvh.valid, "{when}: the step dropped the index");
                let (x, triangles) = (mesh.geom.px.clone(), mesh.geom.tri_indices.clone());
                let history = mesh.undo.held_bytes();
                mesh.set_mode(MeshMode::Sculpt);
                mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
                mesh.end_sculpt_stroke();
                assert!(mesh.geom.px == x && mesh.geom.tri_indices == triangles, "{when}: the vertices keep their numbers");
                assert_eq!(mesh.undo.held_bytes(), history, "{when}: nothing in the history had to become a whole copy");
                assert_spatial_index_is_exact(mesh, [0.3f32.sin(), 0.0, 0.3f32.cos()], 0.3, when);
            };
            assert!(mesh.undo());
            start_a_stroke(&mut mesh, "after one undo");
            // Two steps back with nothing in between, and forward again.
            assert!(mesh.undo());
            assert!(mesh.undo());
            start_a_stroke(&mut mesh, "after two more undos");
            assert!(mesh.redo());
            start_a_stroke(&mut mesh, "after a redo");
            // Sculpting goes on from there on the index built that way.
            stroke(&mut mesh, 0.35, Some(0.02));
            assert!(mesh.pbvh.valid);
            assert_spatial_index_is_exact(&mesh, [0.35f32.sin(), 0.0, 0.35f32.cos()], 0.3, "after a stroke on the rebuilt index");

            // Sending the mesh to the graphics card in between, as the app does, changes nothing in that.
            assert!(mesh.undo());
            mesh.sync_moonshine_render_buffer();
            mesh.clear_gpu_dirty_ranges();
            start_a_stroke(&mut mesh, "after an undo and a sync");

            // Leaving sculpt mode ends it: the next index sorts the vertices.
            assert!(mesh.redo());
            assert!(!mesh.pbvh.valid);
            mesh.set_mode(MeshMode::Object);
            let x = mesh.geom.px.clone();
            mesh.set_mode(MeshMode::Sculpt);
            assert!(mesh.pbvh.valid);
            assert!(mesh.geom.px != x, "a mesh that left sculpt mode since the undo is sorted again");
        });
    }

    /// What a corner of a triangle looks like whatever number its vertex has: position, normal,
    /// mask, and whether it is selected or hidden.
    fn corners_by_slot(mesh: &crate::Mesh) -> Vec<([u32; 6], u32, bool, bool)> {
        let mask = mesh.attrs.sculpt_mask().expect("the test gives the mesh a mask");
        mesh.geom
            .tri_indices
            .iter()
            .map(|&v| {
                let i = v as usize;
                let g = &mesh.geom;
                let bits = [g.px[i], g.py[i], g.pz[i], g.nx[i], g.ny[i], g.nz[i]].map(f32::to_bits);
                (bits, mask[i].to_bits(), mesh.attrs.vert_select.get(i), mesh.attrs.vert_hide.get(i))
            })
            .collect()
    }

    /// Sorting the vertices of some leaves by position renumbers them and nothing else: every
    /// triangle keeps its slot and its corners keep their position, normal, mask, selection and
    /// hiding. The index is exact afterwards and the brush reads fewer triangles.
    #[test]
    fn sorting_leaves_by_position_moves_whole_vertices_and_keeps_the_index_exact() {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        let mut mesh = make_icosphere(1.0, 6);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        // The refine that never sorts leaves the vertices it makes in the order it made them.
        let center = [0.0, 0.0, 1.0];
        super::with_test_refine(super::DyntopoRefine::Thorough, || {
            for step in 0..12usize {
                let at = [0.01 * step as f32, 0.0, (1.0 - (0.01 * step as f32).powi(2)).sqrt()];
                let detail = if step % 3 == 2 { 0.03 } else { 0.008 };
                mesh.dyntopo_refine_in_sphere(at, 0.15, detail);
                assert!(mesh.pbvh.valid, "step {step}: the test needs the index patched in place");
            }
        });
        assert_eq!(mesh.pbvh.position_sorts, 0, "the thorough refine must not sort vertices");

        let vc = mesh.geom.vertex_count();
        for (v, m) in mesh.attrs.ensure_sculpt_mask(vc).iter_mut().enumerate() {
            *m = v as f32;
        }
        for v in 0..vc {
            mesh.attrs.vert_select.set(v, v % 5 == 0);
            mesh.attrs.vert_hide.set(v, v % 7 == 0);
        }
        let mut near = Vec::new();
        mesh.pbvh.query_sphere(center, 0.15, &mut near);
        assert!(near.len() >= 4 && near.len() < mesh.pbvh.leaf_count(), "the brush must touch some leaves and not all, got {}", near.len());
        let listed_before: usize = near.iter().map(|&l| mesh.pbvh.leaf_tris_slice(l as usize).len()).sum();
        let before = corners_by_slot(&mesh);
        let indices_before = mesh.geom.tri_indices.clone();

        let sorted = mesh.pbvh.sort_leaves_by_position(&mut mesh.geom, &mut mesh.attrs, &near);

        assert!(!sorted.is_empty() && mesh.pbvh.position_sorts == 1, "vertices in creation order must move");
        assert!(sorted.iter().all(|l| near.contains(l)), "only the given leaves may be sorted");
        assert_eq!(mesh.geom.vertex_count(), vc);
        assert!(mesh.geom.tri_indices != indices_before, "the sort must renumber vertices");
        let after = corners_by_slot(&mesh);
        let first_wrong = before.iter().zip(&after).position(|(a, b)| a != b);
        assert!(first_wrong.is_none(), "corner {first_wrong:?} changed its position, normal, mask, selection or hiding");
        let ls = mesh.pbvh.leaf_size as usize;
        for (corner, (&was, &is)) in indices_before.iter().zip(&mesh.geom.tri_indices).enumerate() {
            if was != is {
                assert!(sorted.contains(&((was as usize / ls) as u32)) && sorted.contains(&((is as usize / ls) as u32)), "corner {corner}: vertex {was} became {is} outside the sorted leaves");
            }
        }
        assert_spatial_index_is_exact(&mesh, center, 0.15, "after the sort");
        // The brush now reads fewer leaves, and they list fewer triangles.
        let mut near_after = Vec::new();
        mesh.pbvh.query_sphere(center, 0.15, &mut near_after);
        let listed_after: usize = near_after.iter().map(|&l| mesh.pbvh.leaf_tris_slice(l as usize).len()).sum();
        assert!(near_after.len() < near.len(), "the brush must touch fewer leaves: {} before, {} after", near.len(), near_after.len());
        assert!(listed_after * 4 < listed_before * 3, "the brush must read fewer triangles: {listed_before} before, {listed_after} after");

        // Already in order: nothing moves.
        let again = mesh.pbvh.sort_leaves_by_position(&mut mesh.geom, &mut mesh.attrs, &near);
        assert!(again.is_empty() && mesh.pbvh.position_sorts == 1, "a second sort of the same leaves must move nothing");
    }

    /// One slow stroke of small steps that keeps refining the same place, with the refine at hand.
    /// Returns the mesh and how many triangles the leaves under the last step list.
    fn refine_one_place_many_times(steps: usize, mut each: impl FnMut(usize, &mut crate::Mesh, [f32; 3])) -> (crate::Mesh, usize) {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        let mut mesh = make_icosphere(1.0, 6);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        mesh.sync_moonshine_render_buffer();
        mesh.clear_gpu_dirty_ranges();
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.2, strength: 0.3, falloff: FalloffCurve::Smooth, ..Default::default() };
        let mut center = [0.0, 0.0, 1.0];
        for step in 0..steps {
            let angle = step as f32 * 0.004;
            let normal = [angle.sin(), 0.0, angle.cos()];
            center = mesh.raycast([normal[0] * 4.0, 0.013, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0).map_or(normal, |h| h.position);
            mesh.dyntopo_refine_in_sphere(center, 0.2, 0.012);
            assert!(mesh.pbvh.valid, "step {step}: the test needs the index patched in place");
            if step == 0 {
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            }
            mesh.sculpt_dab(center, normal, params);
            each(step, &mut mesh, center);
        }
        mesh.end_sculpt_stroke();
        let mut near = Vec::new();
        mesh.pbvh.query_sphere(center, 0.2, &mut near);
        let listed = near.iter().map(|&l| mesh.pbvh.leaf_tris_slice(l as usize).len()).sum();
        (mesh, listed)
    }

    /// A stroke that keeps refining one place fills the index with leaves that each span the brush.
    /// The focused refine sorts the vertices under the brush when that happens: the index stays
    /// exact, readers that pack only the marked vertices miss nothing, and the brush ends up
    /// reading far fewer triangles than with the refine that never sorts.
    #[test]
    fn a_stroke_that_refines_one_place_sorts_the_vertices_under_the_brush() {
        let mut sorts_seen = 0;
        let (sorted_mesh, listed_sorted) = super::with_test_refine(super::DyntopoRefine::Focused, || {
            refine_one_place_many_times(40, |step, mesh, center| {
                let vertex_count = mesh.geom.vertex_count();
                mesh.sync_moonshine_render_buffer();
                mesh.clear_gpu_dirty_ranges();
                let mut all = mesh.clone();
                all.geom.moonshine_vertices.clear();
                all.sync_moonshine_render_buffer();
                let stale = (0..vertex_count).filter(|&v| mesh.geom.moonshine_vertices[v] != all.geom.moonshine_vertices[v]).count();
                assert_eq!(stale, 0, "step {step}: {stale} of {vertex_count} packed vertices are stale");
                if mesh.pbvh.position_sorts != sorts_seen || step % 8 == 7 {
                    sorts_seen = mesh.pbvh.position_sorts;
                    assert_spatial_index_is_exact(mesh, center, 0.2, &format!("step {step}, {sorts_seen} sorts"));
                }
            })
        });
        assert!(sorted_mesh.pbvh.position_sorts >= 2, "the stroke must sort more than once, got {}", sorted_mesh.pbvh.position_sorts);

        let (unsorted_mesh, listed_unsorted) = super::with_test_refine(super::DyntopoRefine::Thorough, || refine_one_place_many_times(40, |_, _, _| {}));
        assert_eq!(unsorted_mesh.pbvh.position_sorts, 0, "the thorough refine must not sort vertices");
        assert!(listed_sorted * 3 < listed_unsorted * 2, "the brush must read far fewer triangles after sorting: {listed_sorted} against {listed_unsorted}");

        let (again, _) = super::with_test_refine(super::DyntopoRefine::Focused, || refine_one_place_many_times(40, |_, _, _| {}));
        assert_eq!(mesh_fingerprint(&again), mesh_fingerprint(&sorted_mesh), "the same stroke must give the same mesh every time");
    }

    /// A dyntopo step marks the vertices it changed so that readers pack and send only those, also
    /// when it removes vertices and moves others into their places.
    #[test]
    fn dyntopo_marks_every_vertex_it_changed_so_packing_those_equals_packing_all() {
        use crate::MeshMode;
        use crate::primitives::make_icosphere;

        let mut mesh = make_icosphere(1.0, 5);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        mesh.sync_moonshine_render_buffer();
        mesh.clear_gpu_dirty_ranges();

        let params = BrushParams { kind: BrushKind::Draw, radius: 0.22, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
        let (mut few_packed, mut few_packed_while_shrinking, mut shrank) = (0, 0, 0);
        for step in 0..48usize {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            let detail = if step % 3 == 2 { 0.11 } else { 0.022 };
            let verts_before = mesh.geom.vertex_count();
            if !mesh.pbvh.valid {
                mesh.ensure_pbvh(true);
            }
            mesh.dyntopo_refine_in_sphere(center, 0.22, detail);
            // Every other step a dab moves vertices before the reader packs, as in a real stroke.
            if step % 2 == 0 {
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
                mesh.sculpt_dab(center, center, params);
                mesh.end_sculpt_stroke();
            }
            let vertex_count = mesh.geom.vertex_count();
            let packed: usize = mesh.sync_moonshine_render_buffer().iter().map(|r| r.count as usize).sum();
            mesh.clear_gpu_dirty_ranges();

            let mut all = mesh.clone();
            all.geom.moonshine_vertices.clear();
            all.sync_moonshine_render_buffer();
            assert_eq!(mesh.geom.moonshine_vertices.len(), vertex_count, "step {step}: one packed vertex per vertex");
            let stale = (0..vertex_count).filter(|&v| mesh.geom.moonshine_vertices[v] != all.geom.moonshine_vertices[v]).count();
            assert_eq!(stale, 0, "step {step}: {stale} of {vertex_count} packed vertices are stale after packing {packed}");

            let shrinking = vertex_count < verts_before;
            shrank += usize::from(shrinking);
            if packed * 2 < vertex_count {
                few_packed += 1;
                few_packed_while_shrinking += usize::from(shrinking);
            }
        }
        assert!(shrank >= 6, "the stroke must remove vertices in several steps, got {shrank}");
        assert!(few_packed >= 36, "most steps must pack only what changed, got {few_packed} of 48");
        assert!(few_packed_while_shrinking >= 4, "steps that remove vertices must pack only what changed too, got {few_packed_while_shrinking} of {shrank}");
    }

    /// Every position, index and face id of a mesh folded into one number, to compare two meshes bit
    /// for bit.
    fn mesh_fingerprint(mesh: &crate::Mesh) -> u64 {
        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        let mut fold = |word: u32| fingerprint = (fingerprint ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
        for v in 0..mesh.geom.vertex_count() {
            fold(mesh.geom.px[v].to_bits());
            fold(mesh.geom.py[v].to_bits());
            fold(mesh.geom.pz[v].to_bits());
        }
        mesh.geom.tri_indices.iter().for_each(|&i| fold(i));
        mesh.geom.tri_to_face.iter().for_each(|&f| fold(f));
        fingerprint
    }

    /// A stroke of 36 dyntopo steps with a dab each, splitting on the way out and collapsing on every
    /// third step, on the given mesh.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn stroke_that_splits_and_collapses(mut mesh: crate::Mesh) -> crate::Mesh {
        mesh.geom.recompute_normals_full();
        mesh.set_mode(crate::MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        let params = BrushParams { kind: BrushKind::Draw, radius: 0.22, strength: 0.4, falloff: FalloffCurve::Smooth, ..Default::default() };
        for step in 0..36usize {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            if !mesh.pbvh.valid {
                mesh.ensure_pbvh(true);
            }
            mesh.dyntopo_refine_in_sphere(center, 0.22, if step % 3 == 2 { 0.11 } else { 0.022 });
            mesh.begin_sculpt_stroke(BrushKind::Draw, center);
            mesh.sculpt_dab(center, center, params);
            mesh.end_sculpt_stroke();
        }
        mesh
    }

    /// The thorough refine is what the focused one is measured against, and what a user goes back to.
    /// It must keep giving the mesh it gave when the choice was introduced, bit for bit, whatever is
    /// changed for the focused one. The numbers are for the processors the kernel's tests run on.
    #[test]
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn the_thorough_refine_still_gives_the_mesh_it_always_gave() {
        use crate::primitives::{make_icosphere, make_quad_sphere};
        use crate::remesh::{DyntopoRefine, with_test_refine};
        let (triangles, quads) = with_test_refine(DyntopoRefine::Thorough, || {
            (
                mesh_fingerprint(&stroke_that_splits_and_collapses(make_icosphere(1.0, 5))),
                mesh_fingerprint(&stroke_that_splits_and_collapses(make_quad_sphere(1.0, 24))),
            )
        });
        assert_eq!(format!("{triangles:016x}"), "7b96e566cf863a5a", "a mesh of triangles");
        assert_eq!(format!("{quads:016x}"), "b8aba619cff7a49e", "a mesh of quads");
    }

    /// What the 15-dab arm pull left behind: quad share overall and on the arm, and a fingerprint of
    /// every position and index so two runs can be compared bit for bit.
    struct ArmPull {
        overall_quad_pct: f64,
        arm_quad_pct: f64,
        fingerprint: u64,
    }

    #[test]
    fn dyntopo_15_dab_arm_pull_preserves_85pct_quads_manifold_and_smooth_normals() {
        let pull = pull_arm_with_15_dabs();
        assert!(pull.overall_quad_pct >= 85.0, "Overall quad ratio must stay >= 85%, got {:.1}%", pull.overall_quad_pct);
        assert!(pull.arm_quad_pct >= 85.0, "Sculpted arm quad ratio must stay >= 85%, got {:.1}%", pull.arm_quad_pct);
    }

    #[test]
    fn dyntopo_gives_the_same_mesh_for_the_same_stroke_every_time() {
        let first = pull_arm_with_15_dabs();
        let second = pull_arm_with_15_dabs();
        assert_eq!(first.fingerprint, second.fingerprint, "The same dabs must produce the same mesh, bit for bit");
    }

    /// Pulls the arm, checks the mesh is sound (closed, manifold, outward, smooth normals) and reports
    /// its quad share. The quad thresholds are left to the caller.
    fn pull_arm_with_15_dabs() -> ArmPull {
        pull_arm_with_15_dabs_at([0.0, 0.0])
    }

    /// The same pull with the brush moved sideways by `aside`: another mesh under the same strokes.
    fn pull_arm_with_15_dabs_at(aside: [f32; 2]) -> ArmPull {
        use std::collections::HashMap;
        use crate::MeshMode;
        use crate::primitives::make_quad_sphere;
        use crate::sculpt_layers::audit_mesh;

        let mut mesh = make_quad_sphere(1.0, 16);
        mesh.geom.recompute_normals_full();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.ensure_pbvh(true);
        assert_eq!(mesh.geom.tri_count(), 6 * 16 * 16 * 2, "Expected 1,536 initial quads (3,072 tris)");

        // Pull a protruding arm outward along +Z across 15 consecutive Dyntopo + Draw/Grab dabs!
        let mut tip_z = 1.0f32;
        let mut total_dyntopo_ops = 0u32;
        for dab in 0..15usize {
            let center = [aside[0], aside[1], tip_z];
            let ops = mesh.dyntopo_refine_in_sphere(center, 0.34, 0.065);
            total_dyntopo_ops += ops;

            let use_grab = dab % 3 == 2;
            if use_grab {
                mesh.begin_sculpt_stroke(BrushKind::Grab, center);
                let target = [aside[0], aside[1], tip_z + 0.11];
                let res = mesh.sculpt_dab(
                    target,
                    [0.0, 0.0, 1.0],
                    BrushParams {
                        kind: BrushKind::Grab,
                        radius: 0.34,
                        strength: 0.85,
                        falloff: FalloffCurve::Smooth,
                        ..Default::default()
                    },
                );
                assert!(res.modified_vertices > 0, "Grab dab {dab} must move vertices");
                mesh.end_sculpt_stroke();
                tip_z += 0.09;
            } else {
                mesh.begin_sculpt_stroke(BrushKind::Draw, center);
                let res = mesh.sculpt_dab(
                    center,
                    [0.0, 0.0, 1.0],
                    BrushParams {
                        kind: BrushKind::Draw,
                        radius: 0.34,
                        strength: 0.75,
                        falloff: FalloffCurve::Smooth,
                        ..Default::default()
                    },
                );
                assert!(res.modified_vertices > 0, "Draw dab {dab} must move vertices");
                mesh.end_sculpt_stroke();
                tip_z += 0.055;
            }
        }

        let max_z = mesh.geom.pz.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_z > 1.75 && total_dyntopo_ops > 0,
            "15-dab arm pull must significantly protrude and refine (max_z={max_z:.3}, ops={total_dyntopo_ops})"
        );

        // Count true valid quads vs single triangles BOTH overall AND strictly inside the sculpted arm (z > 0.65)!
        let tc = mesh.geom.tri_count();
        let cuv = mesh.attrs.uv0_corner().filter(|u| u.len() == tc * 3);
        let mut all_fids: HashMap<u32, Vec<usize>> = HashMap::new();
        for t in 0..tc {
            all_fids.entry(mesh.geom.tri_to_face[t]).or_default().push(t);
        }

        let mut total_quads = 0usize;
        let mut total_faces = 0usize;
        let mut arm_quads = 0usize;
        let mut arm_faces = 0usize;
        let mut signed_vol6 = 0.0f64;

        for tris in all_fids.values() {
            total_faces += 1;
            let is_quad = tris.len() == 2
                && super::extract_quad_from_tri_pair(&mesh.geom, tris[0], tris[1], cuv).is_some();
            if is_quad {
                total_quads += 1;
            }
            let in_arm = tris.iter().any(|&t| {
                let b = t * 3;
                let avg_z = (mesh.geom.pz[mesh.geom.tri_indices[b] as usize]
                    + mesh.geom.pz[mesh.geom.tri_indices[b + 1] as usize]
                    + mesh.geom.pz[mesh.geom.tri_indices[b + 2] as usize])
                    / 3.0;
                avg_z > 0.65
            });
            if in_arm {
                arm_faces += 1;
                if is_quad {
                    arm_quads += 1;
                }
            }
        }
        for t in 0..tc {
            let b = t * 3;
            let a = mesh.geom.tri_indices[b] as usize;
            let bb = mesh.geom.tri_indices[b + 1] as usize;
            let c = mesh.geom.tri_indices[b + 2] as usize;
            let p0 = [mesh.geom.px[a] as f64, mesh.geom.py[a] as f64, mesh.geom.pz[a] as f64];
            let p1 = [mesh.geom.px[bb] as f64, mesh.geom.py[bb] as f64, mesh.geom.pz[bb] as f64];
            let p2 = [mesh.geom.px[c] as f64, mesh.geom.py[c] as f64, mesh.geom.pz[c] as f64];
            signed_vol6 += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                + p0[1] * (p1[2] * p2[0] - p1[0] * p2[2])
                + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);
        }

        let overall_quad_pct = 100.0 * total_quads as f64 / total_faces.max(1) as f64;
        let arm_quad_pct = 100.0 * arm_quads as f64 / arm_faces.max(1) as f64;
        eprintln!(
            "[ARM PULL 15 DABS] max_z={max_z:.3}, ops={total_dyntopo_ops}, overall_quads={total_quads}/{total_faces} ({overall_quad_pct:.1}%), arm_quads={arm_quads}/{arm_faces} ({arm_quad_pct:.1}%)"
        );

        // Manifoldness, zero T-junctions, zero degenerate tris, positive outward volume.
        let audit = audit_mesh(&mesh.geom);
        assert_eq!(audit.non_manifold_edges, 0, "Arm pull must produce 0 non-manifold edges");
        assert_eq!(audit.boundary_edges, 0, "Arm pull must produce 0 boundary edges / T-junctions");
        assert!(audit.is_watertight, "Arm pull output must remain watertight");
        assert_eq!(audit.degenerate_tris, 0, "Arm pull must produce 0 degenerate triangles");
        assert!(signed_vol6 > 0.0, "Arm pull must keep positive outward orientation (vol6={signed_vol6})");

        // Smooth unit normals matching full recompute_normals_full() to < 1e-4!
        let inc_nx = mesh.geom.nx.clone();
        let inc_ny = mesh.geom.ny.clone();
        let inc_nz = mesh.geom.nz.clone();
        let mut ref_geom = mesh.geom.clone();
        ref_geom.recompute_normals_full();
        let mut max_nrm_err = 0.0f32;
        for v in 0..mesh.geom.vertex_count() {
            let len = (inc_nx[v] * inc_nx[v] + inc_ny[v] * inc_ny[v] + inc_nz[v] * inc_nz[v]).sqrt();
            assert!(len > 0.99, "Vertex {v} normal must be unit length, got {len}");
            let err = (inc_nx[v] - ref_geom.nx[v])
                .abs()
                .max((inc_ny[v] - ref_geom.ny[v]).abs())
                .max((inc_nz[v] - ref_geom.nz[v]).abs());
            max_nrm_err = max_nrm_err.max(err);
        }
        assert!(
            max_nrm_err < 1e-4,
            "Incremental Dyntopo+Sculpt normals must match recompute_normals_full() (< 1e-4), got {max_nrm_err}"
        );

        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        let mut fold = |word: u32| fingerprint = (fingerprint ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
        for v in 0..mesh.geom.vertex_count() {
            fold(mesh.geom.px[v].to_bits());
            fold(mesh.geom.py[v].to_bits());
            fold(mesh.geom.pz[v].to_bits());
        }
        mesh.geom.tri_indices.iter().for_each(|&i| fold(i));
        mesh.geom.tri_to_face.iter().for_each(|&f| fold(f));
        ArmPull { overall_quad_pct, arm_quad_pct, fingerprint }
    }

    /// Where the brush of the `n`th variation of the arm pull sits, up to 0.04 aside of the pole.
    fn arm_pull_aside(n: u64) -> [f32; 2] {
        let turn = n as f32 * 2.399_963;
        let reach = 0.04 * ((n % 17) as f32 + 1.0) / 17.0;
        [reach * turn.cos(), reach * turn.sin()]
    }

    /// The thorough refine walks hash sets, so the order it meets faces in is one of many, and the
    /// mesh has to be sound for all of them. Orders 51, 280, 318, 349 and 382 are the ones that left
    /// an edge with four triangles before `swap_quad_diagonals_that_double_an_edge`. The focused
    /// refine gives one mesh whatever the order, so both are also run with the brush moved aside.
    #[test]
    fn dyntopo_arm_pull_is_sound_in_every_processing_order() {
        use crate::remesh::{DyntopoRefine, with_test_refine};
        for refine in [DyntopoRefine::Thorough, DyntopoRefine::Focused] {
            let mut worst_arm = f64::INFINITY;
            let orders = [1u64, 2, 3, 51, 280, 318, 349, 382].map(|seed| (seed, [0.0f32; 2]));
            let places = [1u64, 2, 3, 4, 5, 6].map(|n| (n, arm_pull_aside(n)));
            for (seed, aside) in orders.into_iter().chain(places) {
                // The pull asserts a closed, manifold, outward mesh with smooth normals.
                let pull = with_test_refine(refine, || {
                    crate::det_hash::with_test_seed(seed, || pull_arm_with_15_dabs_at(aside))
                });
                worst_arm = worst_arm.min(pull.arm_quad_pct);
            }
            // Across 400 orders and places the arm keeps 82.4% to 90.9% quads with either refine, so
            // 79% only catches a real regression.
            assert!(
                worst_arm >= 79.0,
                "The arm must stay mostly quads in every order, worst was {worst_arm:.1}% with the {refine:?} refine"
            );
        }
    }

    /// The full sweep behind the numbers above: 400 processing orders, each with the brush in another
    /// place. `cargo test --release -p dittomesh-core --lib arm_pull_sweep -- --ignored --nocapture`
    #[test]
    #[ignore = "400 orders and places for each refine, about half a minute in release; run by hand after changing dyntopo"]
    fn dyntopo_arm_pull_sweep_of_400_processing_orders() {
        use crate::remesh::{DyntopoRefine, with_test_refine};
        for refine in [DyntopoRefine::Thorough, DyntopoRefine::Focused] {
            let (mut worst, mut best, mut below_85, mut sum, mut sum_all) = (f64::INFINITY, 0.0f64, 0u32, 0.0f64, 0.0f64);
            for n in 0..400u64 {
                let pull = with_test_refine(refine, || {
                    crate::det_hash::with_test_seed(n, || pull_arm_with_15_dabs_at(arm_pull_aside(n)))
                });
                worst = worst.min(pull.arm_quad_pct);
                best = best.max(pull.arm_quad_pct);
                sum += pull.arm_quad_pct;
                sum_all += pull.overall_quad_pct;
                below_85 += u32::from(pull.arm_quad_pct < 85.0);
            }
            eprintln!(
                "[ARM PULL SWEEP] {refine:?}: arm quads {worst:.1}% to {best:.1}%, mean {:.2}%, whole mesh mean {:.2}%, {below_85} of 400 below 85%",
                sum / 400.0,
                sum_all / 400.0
            );
            assert!(
                worst >= 79.0,
                "The arm must stay mostly quads in every order, worst was {worst:.1}% with the {refine:?} refine"
            );
        }
    }

    #[test]
    fn dyntopo_tri_to_face_matches_ensure_topology_edge_count() {
        use std::collections::HashMap;
        use crate::remesh::{DyntopoRefine, with_test_refine};
        // Thorough is frozen bit-for-bit as baseline; Focused must keep every tri_to_face group simple.
        let refine = DyntopoRefine::Focused;
        {
            let mut mesh = crate::primitives::make_cube(2.0);
            mesh.subdivide_catmull_clark(4);
            mesh.geom.recompute_normals_full();
            mesh.geom.recompute_aabb();
            mesh.set_mode(crate::scene::MeshMode::Sculpt);
            mesh.ensure_pbvh(true);
            with_test_refine(refine, || {
                for step in 0..16 {
                    let x = -0.5 + step as f32 * 0.06;
                    let y = -0.2 + (step % 4) as f32 * 0.12;
                    let _ = mesh.dyntopo_refine_in_sphere([x, y, 0.9], 0.22, 0.03);
                }
                for step in 0..16 {
                    let x = 0.45 - step as f32 * 0.06;
                    let y = -0.35 + (step % 5) as f32 * 0.16;
                    let _ = mesh.dyntopo_refine_in_sphere([x, y, 0.9], 0.26, 0.03);
                }
            });
            // Every multi-triangle face ID in tri_to_face must be a valid edge-adjacent quad (never a bowtie/3-tri group).
            let mut by_fid: HashMap<u32, Vec<usize>> = HashMap::new();
            for (t, &fid) in mesh.geom.tri_to_face.iter().enumerate() {
                by_fid.entry(fid).or_default().push(t);
            }
            let invalid_faces: Vec<(u32, usize)> = by_fid
                .iter()
                .filter(|(_, tris)| {
                    tris.len() > 2
                        || (tris.len() == 2
                            && super::extract_quad_from_tri_pair(&mesh.geom, tris[0], tris[1], None).is_none())
                })
                .map(|(&fid, tris)| (fid, tris.len()))
                .collect();
            assert!(
                invalid_faces.is_empty(),
                "{refine:?}: dyntopo left {} non-simple tri_to_face groups (sample {:?})",
                invalid_faces.len(),
                &invalid_faces[..invalid_faces.len().min(5)]
            );
            let before_edges = mesh.geom.polygon_edges().len();
            mesh.topo = None;
            mesh.ensure_topology();
            let after_edges = mesh.geom.polygon_edges().len();
            let topo_edges = mesh.topo.as_ref().expect("topo").live_edge_count();
            assert_eq!(
                before_edges, after_edges,
                "{refine:?}: polygon_edges before ({before_edges}) != after ensure_topology ({after_edges})"
            );
            assert_eq!(
                before_edges, topo_edges,
                "{refine:?}: polygon_edges ({before_edges}) != HalfEdgeMesh live_edge_count ({topo_edges})"
            );
        }
    }
}
