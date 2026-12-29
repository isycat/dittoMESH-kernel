const m = @import("math.zig");
const LANE = m.LANE;
const V8 = m.V8;

pub const AabbResult = extern struct {
    min_x: f32,
    min_y: f32,
    min_z: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    modified_count: u32,
    _pad: u32,
};

pub const AreaSampleResult = extern struct {
    avg_px: f32,
    avg_py: f32,
    avg_pz: f32,
    avg_nx: f32,
    avg_ny: f32,
    avg_nz: f32,
    weight_sum: f32,
    hit_count: u32,
};

inline fn load8(ptr: [*]const f32, idx: usize) V8 {
    return ptr[idx..][0..LANE].*;
}

inline fn store8(ptr: [*]f32, idx: usize, val: V8) void {
    ptr[idx..][0..LANE].* = val;
}

inline fn loadMaskFactor8(mask_ptr: ?[*]const f32, idx: usize) V8 {
    if (mask_ptr) |mp| {
        return @max(m.ZERO8, m.ONE8 - load8(mp, idx));
    }
    return m.ONE8;
}

inline fn loadMaskFactorScalar(mask_ptr: ?[*]const f32, idx: usize) f32 {
    if (mask_ptr) |mp| {
        return @max(0.0, 1.0 - mp[idx]);
    }
    return 1.0;
}

inline fn finishAabb(min_xv: V8, min_yv: V8, min_zv: V8, max_xv: V8, max_yv: V8, max_zv: V8, mod_count: u32) AabbResult {
    return .{
        .min_x = @reduce(.Min, min_xv),
        .min_y = @reduce(.Min, min_yv),
        .min_z = @reduce(.Min, min_zv),
        .max_x = @reduce(.Max, max_xv),
        .max_y = @reduce(.Max, max_yv),
        .max_z = @reduce(.Max, max_zv),
        .modified_count = mod_count,
        ._pad = 0,
    };
}

/// Computes exact AABB of SoA vertex positions `[0..count]` in 8-wide SIMD.
pub export fn dm_zig_compute_aabb_range(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    count: usize,
) callconv(.c) AabbResult {
    if (count == 0) {
        return .{ .min_x = 0, .min_y = 0, .min_z = 0, .max_x = 0, .max_y = 0, .max_z = 0, .modified_count = 0, ._pad = 0 };
    }
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const vx = load8(px, i);
        const vy = load8(py, i);
        const vz = load8(pz, i);
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, 0);
    while (i < count) : (i += 1) {
        const vx = px[i];
        const vy = py[i];
        const vz = pz[i];
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Samples weighted average position and normal within a brush sphere in 8-wide SIMD.
pub export fn dm_zig_sample_brush_area(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    nx: [*]const f32,
    ny: [*]const f32,
    nz: [*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
) callconv(.c) AreaSampleResult {
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);

    var sum_px: V8 = m.ZERO8;
    var sum_py: V8 = m.ZERO8;
    var sum_pz: V8 = m.ZERO8;
    var sum_nx: V8 = m.ZERO8;
    var sum_ny: V8 = m.ZERO8;
    var sum_nz: V8 = m.ZERO8;
    var sum_w: V8 = m.ZERO8;
    var hits: u32 = 0;

    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const vx = load8(px, i);
        const vy = load8(py, i);
        const vz = load8(pz, i);
        const dx = vx - cxv;
        const dy = vy - cyv;
        const dz = vz - czv;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const w = m.evalFalloff8(d2, inv_r2, m.FALLOFF_SMOOTH);
            const lane_hits = m.countMask8(w > m.ZERO8);
            if (lane_hits > 0) {
                hits += lane_hits;
                sum_px += vx * w;
                sum_py += vy * w;
                sum_pz += vz * w;
                sum_nx += load8(nx, i) * w;
                sum_ny += load8(ny, i) * w;
                sum_nz += load8(nz, i) * w;
                sum_w += w;
            }
        }
    }

    var spx = @reduce(.Add, sum_px);
    var spy = @reduce(.Add, sum_py);
    var spz = @reduce(.Add, sum_pz);
    var snx = @reduce(.Add, sum_nx);
    var sny = @reduce(.Add, sum_ny);
    var snz = @reduce(.Add, sum_nz);
    var sw = @reduce(.Add, sum_w);

    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        const vx = px[i];
        const vy = py[i];
        const vz = pz[i];
        const dx = vx - cx;
        const dy = vy - cy;
        const dz = vz - cz;
        const d2 = dx * dx + dy * dy + dz * dz;
        const w = m.evalFalloffScalar(d2, inv_r2_s, m.FALLOFF_SMOOTH);
        if (w > 0.0) {
            hits += 1;
            spx += vx * w;
            spy += vy * w;
            spz += vz * w;
            snx += nx[i] * w;
            sny += ny[i] * w;
            snz += nz[i] * w;
            sw += w;
        }
    }

    return .{
        .avg_px = spx,
        .avg_py = spy,
        .avg_pz = spz,
        .avg_nx = snx,
        .avg_ny = sny,
        .avg_nz = snz,
        .weight_sum = sw,
        .hit_count = hits,
    };
}

/// Sculpt Draw brush: displaces vertices along `(dir_x, dir_y, dir_z)` scaled by falloff * strength * (1 - mask).
/// Updates AABB in the exact same single pass.
pub export fn dm_zig_sculpt_draw(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const dx_scale: V8 = @splat(dir_x * strength);
    const dy_scale: V8 = @splat(dir_y * strength);
    const dz_scale: V8 = @splat(dir_z * strength);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                modified += h;
                vx += dx_scale * f;
                vy += dy_scale * f;
                vz += dz_scale * f;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            res.modified_count += 1;
            const s = strength * f;
            vx += dir_x * s;
            vy += dir_y * s;
            vz += dir_z * s;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Inflate/Deflate brush: displaces each vertex along its own normal in 8-wide SIMD.
pub export fn dm_zig_sculpt_inflate(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    nx: [*]const f32,
    ny: [*]const f32,
    nz: [*]const f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const str_v: V8 = @splat(strength);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                modified += h;
                const s = f * str_v;
                vx += load8(nx, i) * s;
                vy += load8(ny, i) * s;
                vz += load8(nz, i) * s;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            res.modified_count += 1;
            const s = strength * f;
            vx += nx[i] * s;
            vy += ny[i] * s;
            vz += nz[i] * s;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Flatten / Scrape / Fill / Clay plane brush in 8-wide SIMD.
/// `mode`: 0 = Flatten (pull both sides toward plane), 1 = Scrape (only above plane), 2 = Fill (only below plane), 3 = Clay (flatten + offset plane).
pub export fn dm_zig_sculpt_plane(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    plane_x: f32,
    plane_y: f32,
    plane_z: f32,
    plane_nx: f32,
    plane_ny: f32,
    plane_nz: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
    mode: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const p0x: V8 = @splat(plane_x);
    const p0y: V8 = @splat(plane_y);
    const p0z: V8 = @splat(plane_z);
    const pnx: V8 = @splat(plane_nx);
    const pny: V8 = @splat(plane_ny);
    const pnz: V8 = @splat(plane_nz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const str_v: V8 = @splat(@min(1.0, @max(0.0, strength)));

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                const signed_dist = (vx - p0x) * pnx + (vy - p0y) * pny + (vz - p0z) * pnz;
                const active_dist: V8 = switch (mode) {
                    1 => @max(m.ZERO8, signed_dist), // Scrape: push down only what's above plane
                    2 => @min(m.ZERO8, signed_dist), // Fill: pull up only what's below plane
                    else => signed_dist, // Flatten / Clay: pull toward plane
                };
                const disp = -active_dist * f * str_v;
                vx += pnx * disp;
                vy += pny * disp;
                vz += pnz * disp;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
                modified += h;
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const str_s = @min(1.0, @max(0.0, strength));
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            const signed_dist = (vx - plane_x) * plane_nx + (vy - plane_y) * plane_ny + (vz - plane_z) * plane_nz;
            const active_dist: f32 = switch (mode) {
                1 => @max(0.0, signed_dist),
                2 => @min(0.0, signed_dist),
                else => signed_dist,
            };
            const disp = -active_dist * f * str_s;
            vx += plane_nx * disp;
            vy += plane_ny * disp;
            vz += plane_nz * disp;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
            res.modified_count += 1;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Grab brush: computes `p = orig_p + delta * falloff(orig_p, start_center) * (1 - mask)` in 8-wide SIMD.
pub export fn dm_zig_sculpt_grab(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    orig_px: [*]const f32,
    orig_py: [*]const f32,
    orig_pz: [*]const f32,
    mask: ?[*]const f32,
    count: usize,
    start_cx: f32,
    start_cy: f32,
    start_cz: f32,
    delta_x: f32,
    delta_y: f32,
    delta_z: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(start_cx);
    const cyv: V8 = @splat(start_cy);
    const czv: V8 = @splat(start_cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const dxv: V8 = @splat(delta_x * strength);
    const dyv: V8 = @splat(delta_y * strength);
    const dzv: V8 = @splat(delta_z * strength);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const ox = load8(orig_px, i);
        const oy = load8(orig_py, i);
        const oz = load8(orig_pz, i);
        const rx = ox - cxv;
        const ry = oy - cyv;
        const rz = oz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        var vx = ox;
        var vy = oy;
        var vz = oz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                vx = ox + dxv * f;
                vy = oy + dyv * f;
                vz = oz + dzv * f;
                modified += h;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        const ox = orig_px[i];
        const oy = orig_py[i];
        const oz = orig_pz[i];
        const rx = ox - start_cx;
        const ry = oy - start_cy;
        const rz = oz - start_cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        var vx = ox;
        var vy = oy;
        var vz = oz;
        if (f > 0.0) {
            res.modified_count += 1;
            const s = strength * f;
            vx = ox + delta_x * s;
            vy = oy + delta_y * s;
            vz = oz + delta_z * s;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Layer brush: raises vertices along `(dir_x, dir_y, dir_z)` until they stand
/// `height * falloff * (1 - mask)` above `orig_p`, or lowers them if `height` is negative. One that is
/// already further stays where it is.
pub export fn dm_zig_sculpt_layer(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    orig_px: [*]const f32,
    orig_py: [*]const f32,
    orig_pz: [*]const f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    radius_sq: f32,
    height: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const dxv: V8 = @splat(dir_x);
    const dyv: V8 = @splat(dir_y);
    const dzv: V8 = @splat(dir_z);
    const side: f32 = if (height < 0.0) -1.0 else 1.0;
    const sidev: V8 = @splat(side);
    const hv: V8 = @splat(height);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const inv_r2: V8 = @splat(inv_r2_s);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const ox = load8(orig_px, i);
        const oy = load8(orig_py, i);
        const oz = load8(orig_pz, i);
        const rx = ox - cxv;
        const ry = oy - cyv;
        const rz = oz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const missing = hv * f - ((vx - ox) * dxv + (vy - oy) * dyv + (vz - oz) * dzv);
            const push = @select(f32, f > m.ZERO8, sidev * @max(m.ZERO8, sidev * missing), m.ZERO8);
            const h = m.countMask8(push != m.ZERO8);
            if (h > 0) {
                modified += h;
                vx += dxv * push;
                vy += dyv * push;
                vz += dzv * push;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (i < count) : (i += 1) {
        const rx = orig_px[i] - cx;
        const ry = orig_py[i] - cy;
        const rz = orig_pz[i] - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            const up = (px[i] - orig_px[i]) * dir_x + (py[i] - orig_py[i]) * dir_y + (pz[i] - orig_pz[i]) * dir_z;
            const push = side * @max(0.0, side * (height * f - up));
            if (push != 0.0) {
                res.modified_count += 1;
                px[i] += dir_x * push;
                py[i] += dir_y * push;
                pz[i] += dir_z * push;
            }
        }
        res.min_x = @min(res.min_x, px[i]);
        res.min_y = @min(res.min_y, py[i]);
        res.min_z = @min(res.min_z, pz[i]);
        res.max_x = @max(res.max_x, px[i]);
        res.max_y = @max(res.max_y, py[i]);
        res.max_z = @max(res.max_z, pz[i]);
    }
    return res;
}

/// Sculpt Pinch / Crease brush: pulls toward brush center (`pinch_strength`) and optionally pushes along `(dir_x, dir_y, dir_z)` (`normal_strength`).
pub export fn dm_zig_sculpt_pinch_crease(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    radius_sq: f32,
    pinch_strength: f32,
    normal_strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const pstr: V8 = @splat(pinch_strength);
    const ndx: V8 = @splat(dir_x * normal_strength);
    const ndy: V8 = @splat(dir_y * normal_strength);
    const ndz: V8 = @splat(dir_z * normal_strength);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = cxv - vx;
        const ry = cyv - vy;
        const rz = czv - vz;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                modified += h;
                const pf = f * pstr;
                vx += rx * pf + ndx * f;
                vy += ry * pf + ndy * f;
                vz += rz * pf + ndz * f;
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = cx - vx;
        const ry = cy - vy;
        const rz = cz - vz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            res.modified_count += 1;
            const pf = f * pinch_strength;
            vx += rx * pf + dir_x * normal_strength * f;
            vy += ry * pf + dir_y * normal_strength * f;
            vz += rz * pf + dir_z * normal_strength * f;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Smooth brush (Jacobi Laplacian over CSR 1-ring adjacency): reads from `src_p`, writes into `dst_p[start..start+count]`.
/// Lock-free across parallel PBVH leaves because all reads come from immutable `src_p`.
pub export fn dm_zig_sculpt_smooth_range(
    src_px: [*]const f32,
    src_py: [*]const f32,
    src_pz: [*]const f32,
    dst_px: [*]f32,
    dst_py: [*]f32,
    dst_pz: [*]f32,
    mask: ?[*]const f32,
    adj_offsets: [*]const u32,
    adj_neighbors: [*]const u32,
    start: usize,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);
    const inv_r2 = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const str = @min(1.0, @max(0.0, strength));
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2v: V8 = @splat(inv_r2);

    var modified: u32 = 0;
    var local: usize = 0;
    while (local + LANE <= count) : (local += LANE) {
        const v_base = start + local;
        var vx = load8(src_px, v_base);
        var vy = load8(src_py, v_base);
        var vz = load8(src_pz, v_base);
        store8(dst_px, local, vx);
        store8(dst_py, local, vy);
        store8(dst_pz, local, vz);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        var inside_bits: u8 = @bitCast((rx * rx + ry * ry + rz * rz) * inv_r2v < m.ONE8);
        if (inside_bits != 0) {
            while (inside_bits != 0) {
                const lane = @ctz(inside_bits);
                inside_bits &= inside_bits - 1;
                const v = v_base + lane;
                const sx = src_px[v];
                const sy = src_py[v];
                const sz = src_pz[v];
                const lrx = sx - cx;
                const lry = sy - cy;
                const lrz = sz - cz;
                const f = m.evalFalloffScalar(lrx * lrx + lry * lry + lrz * lrz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
                if (f > 0.0) {
                    const beg = adj_offsets[v];
                    const end = adj_offsets[v + 1];
                    const deg = end - beg;
                    if (deg > 0) {
                        var ax: f32 = 0.0;
                        var ay: f32 = 0.0;
                        var az: f32 = 0.0;
                        var k: u32 = beg;
                        while (k < end) : (k += 1) {
                            const nb = adj_neighbors[k];
                            ax += src_px[nb];
                            ay += src_py[nb];
                            az += src_pz[nb];
                        }
                        const inv_deg = 1.0 / @as(f32, @floatFromInt(deg));
                        const t = f * str;
                        dst_px[local + lane] = sx + (ax * inv_deg - sx) * t;
                        dst_py[local + lane] = sy + (ay * inv_deg - sy) * t;
                        dst_pz[local + lane] = sz + (az * inv_deg - sz) * t;
                        modified += 1;
                    }
                }
            }
            vx = load8(dst_px, local);
            vy = load8(dst_py, local);
            vz = load8(dst_pz, local);
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (local < count) : (local += 1) {
        const v = start + local;
        var vx = src_px[v];
        var vy = src_py[v];
        var vz = src_pz[v];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
        if (f > 0.0) {
            const beg = adj_offsets[v];
            const end = adj_offsets[v + 1];
            const deg = end - beg;
            if (deg > 0) {
                var ax: f32 = 0.0;
                var ay: f32 = 0.0;
                var az: f32 = 0.0;
                var k: u32 = beg;
                while (k < end) : (k += 1) {
                    const nb = adj_neighbors[k];
                    ax += src_px[nb];
                    ay += src_py[nb];
                    az += src_pz[nb];
                }
                const inv_deg = 1.0 / @as(f32, @floatFromInt(deg));
                const t = f * str;
                vx += (ax * inv_deg - vx) * t;
                vy += (ay * inv_deg - vy) * t;
                vz += (az * inv_deg - vz) * t;
                res.modified_count += 1;
            }
        }
        dst_px[local] = vx;
        dst_py[local] = vy;
        dst_pz[local] = vz;
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Smooth brush directly over `vert_tris` CSR (zero separate 1-ring neighbor table build!).
/// Averages all neighboring triangle corners around each vertex in `[start..start+count)` weighted by falloff * (1 - mask).
pub export fn dm_zig_sculpt_smooth_vert_tris(
    src_px: [*]const f32,
    src_py: [*]const f32,
    src_pz: [*]const f32,
    dst_px: [*]f32,
    dst_py: [*]f32,
    dst_pz: [*]f32,
    mask: ?[*]const f32,
    tri_indices: [*]const u32,
    vert_tri_offsets: [*]const u32,
    vert_tris: [*]const u32,
    start: usize,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);
    const inv_r2 = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const str = @min(1.0, @max(0.0, strength));
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2v: V8 = @splat(inv_r2);

    var modified: u32 = 0;
    var local: usize = 0;
    while (local + LANE <= count) : (local += LANE) {
        const v_base = start + local;
        var vx = load8(src_px, v_base);
        var vy = load8(src_py, v_base);
        var vz = load8(src_pz, v_base);
        store8(dst_px, local, vx);
        store8(dst_py, local, vy);
        store8(dst_pz, local, vz);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        var inside_bits: u8 = @bitCast((rx * rx + ry * ry + rz * rz) * inv_r2v < m.ONE8);
        if (inside_bits != 0) {
            while (inside_bits != 0) {
                const lane = @ctz(inside_bits);
                inside_bits &= inside_bits - 1;
                const v = v_base + lane;
                const sx = src_px[v];
                const sy = src_py[v];
                const sz = src_pz[v];
                const lrx = sx - cx;
                const lry = sy - cy;
                const lrz = sz - cz;
                const f = m.evalFalloffScalar(lrx * lrx + lry * lry + lrz * lrz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
                if (f > 0.0) {
                    const beg = vert_tri_offsets[v];
                    const end = vert_tri_offsets[v + 1];
                    const vu: u32 = @intCast(v);
                    var ax: f32 = 0.0;
                    var ay: f32 = 0.0;
                    var az: f32 = 0.0;
                    var nb_count: u32 = 0;
                    var k: u32 = beg;
                    while (k < end) : (k += 1) {
                        const base = @as(usize, vert_tris[k]) * 3;
                        const a = tri_indices[base];
                        const b = tri_indices[base + 1];
                        const c = tri_indices[base + 2];
                        if (a != vu) {
                            ax += src_px[a];
                            ay += src_py[a];
                            az += src_pz[a];
                            nb_count += 1;
                        }
                        if (b != vu) {
                            ax += src_px[b];
                            ay += src_py[b];
                            az += src_pz[b];
                            nb_count += 1;
                        }
                        if (c != vu) {
                            ax += src_px[c];
                            ay += src_py[c];
                            az += src_pz[c];
                            nb_count += 1;
                        }
                    }
                    if (nb_count > 0) {
                        const inv_deg = 1.0 / @as(f32, @floatFromInt(nb_count));
                        const t = f * str;
                        dst_px[local + lane] = sx + (ax * inv_deg - sx) * t;
                        dst_py[local + lane] = sy + (ay * inv_deg - sy) * t;
                        dst_pz[local + lane] = sz + (az * inv_deg - sz) * t;
                        modified += 1;
                    }
                }
            }
            vx = load8(dst_px, local);
            vy = load8(dst_py, local);
            vz = load8(dst_pz, local);
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (local < count) : (local += 1) {
        const v = start + local;
        var vx = src_px[v];
        var vy = src_py[v];
        var vz = src_pz[v];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
        if (f > 0.0) {
            const beg = vert_tri_offsets[v];
            const end = vert_tri_offsets[v + 1];
            const vu: u32 = @intCast(v);
            var ax: f32 = 0.0;
            var ay: f32 = 0.0;
            var az: f32 = 0.0;
            var nb_count: u32 = 0;
            var k: u32 = beg;
            while (k < end) : (k += 1) {
                const base = @as(usize, vert_tris[k]) * 3;
                const a = tri_indices[base];
                const b = tri_indices[base + 1];
                const c = tri_indices[base + 2];
                if (a != vu) {
                    ax += src_px[a];
                    ay += src_py[a];
                    az += src_pz[a];
                    nb_count += 1;
                }
                if (b != vu) {
                    ax += src_px[b];
                    ay += src_py[b];
                    az += src_pz[b];
                    nb_count += 1;
                }
                if (c != vu) {
                    ax += src_px[c];
                    ay += src_py[c];
                    az += src_pz[c];
                    nb_count += 1;
                }
            }
            if (nb_count > 0) {
                const inv_deg = 1.0 / @as(f32, @floatFromInt(nb_count));
                const t = f * str;
                vx += (ax * inv_deg - vx) * t;
                vy += (ay * inv_deg - vy) * t;
                vz += (az * inv_deg - vz) * t;
                res.modified_count += 1;
            }
        }
        dst_px[local] = vx;
        dst_py[local] = vy;
        dst_pz[local] = vz;
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Paints a per-vertex scalar channel (sculpt mask or skin weight) in `[0, 1]` using 8-wide SIMD.
/// `target_value`: e.g. 1.0 for paint/mask, 0.0 for erase. `strength`: blend rate in `[0, 1]`.
pub export fn dm_zig_paint_scalar_range(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    values: [*]f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    target_value: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) u32 {
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const tgt: V8 = @splat(@max(0.0, @min(1.0, target_value)));
    const str_v: V8 = @splat(@max(0.0, @min(1.0, strength)));

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const rx = load8(px, i) - cxv;
        const ry = load8(py, i) - cyv;
        const rz = load8(pz, i) - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                modified += h;
                const cur = load8(values, i);
                const alpha = f * str_v;
                const next = @max(m.ZERO8, @min(m.ONE8, cur + (tgt - cur) * alpha));
                store8(values, i, next);
            }
        }
    }

    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const tgt_s = @max(0.0, @min(1.0, target_value));
    const str_s = @max(0.0, @min(1.0, strength));
    while (i < count) : (i += 1) {
        const rx = px[i] - cx;
        const ry = py[i] - cy;
        const rz = pz[i] - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve);
        if (f > 0.0) {
            modified += 1;
            const cur = values[i];
            values[i] = @max(0.0, @min(1.0, cur + (tgt_s - cur) * (f * str_s)));
        }
    }
    return modified;
}

/// Regularized Kelvinlet Elastic Deform (volume-preserving analytical elasticity) in 8-wide SIMD.
/// Operates from pre-stroke `orig_p` with displacement vector `(delta_x, delta_y, delta_z)` and Poisson ratio `nu` (~0.4).
pub export fn dm_zig_sculpt_elastic(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    orig_px: [*]const f32,
    orig_py: [*]const f32,
    orig_pz: [*]const f32,
    mask: ?[*]const f32,
    count: usize,
    start_cx: f32,
    start_cy: f32,
    start_cz: f32,
    delta_x: f32,
    delta_y: f32,
    delta_z: f32,
    radius: f32,
    poisson_ratio: f32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const eps = @max(1e-4, radius * 0.5);
    const eps2 = eps * eps;
    const nu = @max(0.0, @min(0.49, poisson_ratio));
    const a: f32 = 1.0;
    const b: f32 = a / (4.0 * (1.0 - nu));
    // Normalize so displacement at r = 0 equals exactly delta!
    const norm_at_zero = (a - b) / eps + (0.5 * a * eps2) / (eps * eps * eps);
    const inv_norm = if (norm_at_zero > 1e-12) 1.0 / norm_at_zero else 0.0;
    const fx = delta_x * inv_norm;
    const fy = delta_y * inv_norm;
    const fz = delta_z * inv_norm;
    const cutoff_r2 = (radius * 2.5) * (radius * 2.5);

    const cxv: V8 = @splat(start_cx);
    const cyv: V8 = @splat(start_cy);
    const czv: V8 = @splat(start_cz);
    const fxv: V8 = @splat(fx);
    const fyv: V8 = @splat(fy);
    const fzv: V8 = @splat(fz);
    const eps2v: V8 = @splat(eps2);
    const amb_v: V8 = @splat(a - b);
    const bv: V8 = @splat(b);
    const half_a_eps2: V8 = @splat(0.5 * a * eps2);
    const cut_v: V8 = @splat(cutoff_r2);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const ox = load8(orig_px, i);
        const oy = load8(orig_py, i);
        const oz = load8(orig_pz, i);
        const rx = ox - cxv;
        const ry = oy - cyv;
        const rz = oz - czv;
        const r2 = rx * rx + ry * ry + rz * rz;
        const inside = r2 < cut_v;
        const h = m.countMask8(inside);
        var vx = ox;
        var vy = oy;
        var vz = oz;
        if (h > 0) {
            const re = @sqrt(r2 + eps2v);
            const inv_re = m.ONE8 / re;
            const inv_re3 = inv_re * inv_re * inv_re;
            const smooth_cut = @max(m.ZERO8, m.ONE8 - r2 / cut_v);
            const mf = loadMaskFactor8(mask, i) * smooth_cut * smooth_cut;
            const k1 = (amb_v * inv_re + half_a_eps2 * inv_re3) * mf;
            const k2 = bv * inv_re3 * (fxv * rx + fyv * ry + fzv * rz) * mf;
            vx = @select(f32, inside, ox + fxv * k1 + rx * k2, ox);
            vy = @select(f32, inside, oy + fyv * k1 + ry * k2, oy);
            vz = @select(f32, inside, oz + fzv * k1 + rz * k2, oz);
            store8(px, i, vx);
            store8(py, i, vy);
            store8(pz, i, vz);
            modified += h;
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (i < count) : (i += 1) {
        const ox = orig_px[i];
        const oy = orig_py[i];
        const oz = orig_pz[i];
        const rx = ox - start_cx;
        const ry = oy - start_cy;
        const rz = oz - start_cz;
        const r2 = rx * rx + ry * ry + rz * rz;
        var vx = ox;
        var vy = oy;
        var vz = oz;
        if (r2 < cutoff_r2) {
            const re = @sqrt(r2 + eps2);
            const inv_re = 1.0 / re;
            const inv_re3 = inv_re * inv_re * inv_re;
            const sc = 1.0 - r2 / cutoff_r2;
            const mf = loadMaskFactorScalar(mask, i) * sc * sc;
            const k1 = ((a - b) * inv_re + 0.5 * a * eps2 * inv_re3) * mf;
            const k2 = b * inv_re3 * (fx * rx + fy * ry + fz * rz) * mf;
            vx = ox + fx * k1 + rx * k2;
            vy = oy + fy * k1 + ry * k2;
            vz = oz + fz * k1 + rz * k2;
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
            res.modified_count += 1;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Twist / Pose / Rotate brush: rotates vertices around `(cx, cy, cz)` and unit axis `(ax, ay, az)`
/// by `angle * falloff * (1 - mask)` using Rodrigues' rotation formula in 8-wide SIMD!
pub export fn dm_zig_sculpt_twist(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    ax: f32,
    ay: f32,
    az: f32,
    radius_sq: f32,
    angle: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);

    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const axv: V8 = @splat(ax);
    const ayv: V8 = @splat(ay);
    const azv: V8 = @splat(az);
    const inv_r2: V8 = @splat(if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0);
    const ang_v: V8 = @splat(angle);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        const d2 = rx * rx + ry * ry + rz * rz;
        if (@as(u8, @bitCast(d2 * inv_r2 < m.ONE8)) != 0) {
            const f = m.evalFalloff8(d2, inv_r2, falloff_curve) * loadMaskFactor8(mask, i);
            const h = m.countMask8(f > m.ZERO8);
            if (h > 0) {
                modified += h;
                const theta = f * ang_v;
                const c = @cos(theta);
                const s = @sin(theta);
                const omc = m.ONE8 - c;
                const dot = axv * rx + ayv * ry + azv * rz;
                const crx = ayv * rz - azv * ry;
                const cry = azv * rx - axv * rz;
                const crz = axv * ry - ayv * rx;
                vx = cxv + rx * c + crx * s + axv * (dot * omc);
                vy = cyv + ry * c + cry * s + ayv * (dot * omc);
                vz = czv + rz * c + crz * s + azv * (dot * omc);
                store8(px, i, vx);
                store8(py, i, vy);
                store8(pz, i, vz);
            }
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    const inv_r2_s = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2_s, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            res.modified_count += 1;
            const theta = f * angle;
            const c = @cos(theta);
            const s = @sin(theta);
            const omc = 1.0 - c;
            const dot = ax * rx + ay * ry + az * rz;
            const crx = ay * rz - az * ry;
            const cry = az * rx - ax * rz;
            const crz = ax * ry - ay * rx;
            vx = cx + rx * c + crx * s + ax * (dot * omc);
            vy = cy + ry * c + cry * s + ay * (dot * omc);
            vz = cz + rz * c + crz * s + az * (dot * omc);
            px[i] = vx;
            py[i] = vy;
            pz[i] = vz;
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Slide-Relax brush: relaxes vertex spacing strictly along each vertex's tangent plane
/// (preserving silhouette & volume!) using `vert_tris` CSR.
pub export fn dm_zig_sculpt_slide_relax(
    src_px: [*]const f32,
    src_py: [*]const f32,
    src_pz: [*]const f32,
    src_nx: [*]const f32,
    src_ny: [*]const f32,
    src_nz: [*]const f32,
    dst_px: [*]f32,
    dst_py: [*]f32,
    dst_pz: [*]f32,
    mask: ?[*]const f32,
    tri_indices: [*]const u32,
    vert_tri_offsets: [*]const u32,
    vert_tris: [*]const u32,
    start: usize,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    strength: f32,
    falloff_curve: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);
    const inv_r2 = if (radius_sq > 1e-20) 1.0 / radius_sq else 0.0;
    const str = @min(1.0, @max(0.0, strength));
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2v: V8 = @splat(inv_r2);

    var modified: u32 = 0;
    var local: usize = 0;
    while (local + LANE <= count) : (local += LANE) {
        const v_base = start + local;
        var vx = load8(src_px, v_base);
        var vy = load8(src_py, v_base);
        var vz = load8(src_pz, v_base);
        store8(dst_px, local, vx);
        store8(dst_py, local, vy);
        store8(dst_pz, local, vz);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        var inside_bits: u8 = @bitCast((rx * rx + ry * ry + rz * rz) * inv_r2v < m.ONE8);
        if (inside_bits != 0) {
            while (inside_bits != 0) {
                const lane = @ctz(inside_bits);
                inside_bits &= inside_bits - 1;
                const v = v_base + lane;
                const sx = src_px[v];
                const sy = src_py[v];
                const sz = src_pz[v];
                const lrx = sx - cx;
                const lry = sy - cy;
                const lrz = sz - cz;
                const f = m.evalFalloffScalar(lrx * lrx + lry * lry + lrz * lrz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
                if (f > 0.0) {
                    const beg = vert_tri_offsets[v];
                    const end = vert_tri_offsets[v + 1];
                    const vu: u32 = @intCast(v);
                    var ax: f32 = 0.0;
                    var ay: f32 = 0.0;
                    var az: f32 = 0.0;
                    var nb_count: u32 = 0;
                    var k: u32 = beg;
                    while (k < end) : (k += 1) {
                        const base = @as(usize, vert_tris[k]) * 3;
                        const a = tri_indices[base];
                        const b = tri_indices[base + 1];
                        const c = tri_indices[base + 2];
                        if (a != vu) { ax += src_px[a]; ay += src_py[a]; az += src_pz[a]; nb_count += 1; }
                        if (b != vu) { ax += src_px[b]; ay += src_py[b]; az += src_pz[b]; nb_count += 1; }
                        if (c != vu) { ax += src_px[c]; ay += src_py[c]; az += src_pz[c]; nb_count += 1; }
                    }
                    if (nb_count > 0) {
                        const inv_deg = 1.0 / @as(f32, @floatFromInt(nb_count));
                        const lx = ax * inv_deg - sx;
                        const ly = ay * inv_deg - sy;
                        const lz = az * inv_deg - sz;
                        const vnx = src_nx[v];
                        const vny = src_ny[v];
                        const vnz = src_nz[v];
                        const ldn = lx * vnx + ly * vny + lz * vnz;
                        const t = f * str;
                        dst_px[local + lane] = sx + (lx - ldn * vnx) * t;
                        dst_py[local + lane] = sy + (ly - ldn * vny) * t;
                        dst_pz[local + lane] = sz + (lz - ldn * vnz) * t;
                        modified += 1;
                    }
                }
            }
            vx = load8(dst_px, local);
            vy = load8(dst_py, local);
            vz = load8(dst_pz, local);
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (local < count) : (local += 1) {
        const v = start + local;
        var vx = src_px[v];
        var vy = src_py[v];
        var vz = src_pz[v];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, v);
        if (f > 0.0) {
            const beg = vert_tri_offsets[v];
            const end = vert_tri_offsets[v + 1];
            const vu: u32 = @intCast(v);
            var ax: f32 = 0.0;
            var ay: f32 = 0.0;
            var az: f32 = 0.0;
            var nb_count: u32 = 0;
            var k: u32 = beg;
            while (k < end) : (k += 1) {
                const base = @as(usize, vert_tris[k]) * 3;
                const a = tri_indices[base];
                const b = tri_indices[base + 1];
                const c = tri_indices[base + 2];
                if (a != vu) { ax += src_px[a]; ay += src_py[a]; az += src_pz[a]; nb_count += 1; }
                if (b != vu) { ax += src_px[b]; ay += src_py[b]; az += src_pz[b]; nb_count += 1; }
                if (c != vu) { ax += src_px[c]; ay += src_py[c]; az += src_pz[c]; nb_count += 1; }
            }
            if (nb_count > 0) {
                const inv_deg = 1.0 / @as(f32, @floatFromInt(nb_count));
                const lx = ax * inv_deg - vx;
                const ly = ay * inv_deg - vy;
                const lz = az * inv_deg - vz;
                // Project Laplacian displacement onto tangent plane: d_tan = l - (l . n) * n
                const vnx = src_nx[v];
                const vny = src_ny[v];
                const vnz = src_nz[v];
                const ldn = lx * vnx + ly * vny + lz * vnz;
                const t = f * str;
                vx += (lx - ldn * vnx) * t;
                vy += (ly - ldn * vny) * t;
                vz += (lz - ldn * vnz) * t;
                res.modified_count += 1;
            }
        }
        dst_px[local] = vx;
        dst_py[local] = vy;
        dst_pz[local] = vz;
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// Sculpt Draw with 2D tangent-space alpha stamp texture modulation (`alpha_tex` width x height in `[0, 1]`).
pub export fn dm_zig_sculpt_draw_textured(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    mask: ?[*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    dir_x: f32,
    dir_y: f32,
    dir_z: f32,
    tan_x: f32,
    tan_y: f32,
    tan_z: f32,
    bit_x: f32,
    bit_y: f32,
    bit_z: f32,
    radius: f32,
    strength: f32,
    falloff_curve: u32,
    alpha_tex: [*]const f32,
    tex_w: u32,
    tex_h: u32,
) callconv(.c) AabbResult {
    const inf: f32 = 3.402823466e+38;
    var min_xv: V8 = @splat(inf);
    var min_yv: V8 = @splat(inf);
    var min_zv: V8 = @splat(inf);
    var max_xv: V8 = @splat(-inf);
    var max_yv: V8 = @splat(-inf);
    var max_zv: V8 = @splat(-inf);
    const r2 = radius * radius;
    const inv_r2 = if (r2 > 1e-20) 1.0 / r2 else 0.0;
    const inv_2r = if (radius > 1e-10) 0.5 / radius else 0.0;
    const wf = @as(f32, @floatFromInt(tex_w - 1));
    const hf = @as(f32, @floatFromInt(tex_h - 1));
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const inv_r2v: V8 = @splat(inv_r2);
    const w_usize = @as(usize, tex_w);

    var modified: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        var vx = load8(px, i);
        var vy = load8(py, i);
        var vz = load8(pz, i);
        const rx = vx - cxv;
        const ry = vy - cyv;
        const rz = vz - czv;
        var inside_bits: u8 = @bitCast((rx * rx + ry * ry + rz * rz) * inv_r2v < m.ONE8);
        if (inside_bits != 0) {
            while (inside_bits != 0) {
                const lane = @ctz(inside_bits);
                inside_bits &= inside_bits - 1;
                const idx = i + lane;
                const sx = px[idx];
                const sy = py[idx];
                const sz = pz[idx];
                const lrx = sx - cx;
                const lry = sy - cy;
                const lrz = sz - cz;
                const f = m.evalFalloffScalar(lrx * lrx + lry * lry + lrz * lrz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, idx);
                if (f > 0.0) {
                    const u = @max(0.0, @min(1.0, (lrx * tan_x + lry * tan_y + lrz * tan_z) * inv_2r + 0.5));
                    const v = @max(0.0, @min(1.0, (lrx * bit_x + lry * bit_y + lrz * bit_z) * inv_2r + 0.5));
                    const fx = u * wf;
                    const fy = v * hf;
                    const x0: u32 = @intFromFloat(fx);
                    const y0: u32 = @intFromFloat(fy);
                    const x1 = @min(x0 + 1, tex_w - 1);
                    const y1 = @min(y0 + 1, tex_h - 1);
                    const tx = fx - @as(f32, @floatFromInt(x0));
                    const ty = fy - @as(f32, @floatFromInt(y0));
                    const a00 = alpha_tex[@as(usize, y0) * w_usize + x0];
                    const a10 = alpha_tex[@as(usize, y0) * w_usize + x1];
                    const a01 = alpha_tex[@as(usize, y1) * w_usize + x0];
                    const a11 = alpha_tex[@as(usize, y1) * w_usize + x1];
                    const sample = (a00 * (1.0 - tx) + a10 * tx) * (1.0 - ty) + (a01 * (1.0 - tx) + a11 * tx) * ty;
                    const s = strength * f * sample;
                    if (s != 0.0) {
                        px[idx] = sx + dir_x * s;
                        py[idx] = sy + dir_y * s;
                        pz[idx] = sz + dir_z * s;
                        modified += 1;
                    }
                }
            }
            vx = load8(px, i);
            vy = load8(py, i);
            vz = load8(pz, i);
        }
        min_xv = @min(min_xv, vx);
        min_yv = @min(min_yv, vy);
        min_zv = @min(min_zv, vz);
        max_xv = @max(max_xv, vx);
        max_yv = @max(max_yv, vy);
        max_zv = @max(max_zv, vz);
    }

    var res = finishAabb(min_xv, min_yv, min_zv, max_xv, max_yv, max_zv, modified);
    while (i < count) : (i += 1) {
        var vx = px[i];
        var vy = py[i];
        var vz = pz[i];
        const rx = vx - cx;
        const ry = vy - cy;
        const rz = vz - cz;
        const f = m.evalFalloffScalar(rx * rx + ry * ry + rz * rz, inv_r2, falloff_curve) * loadMaskFactorScalar(mask, i);
        if (f > 0.0) {
            const u = @max(0.0, @min(1.0, (rx * tan_x + ry * tan_y + rz * tan_z) * inv_2r + 0.5));
            const v = @max(0.0, @min(1.0, (rx * bit_x + ry * bit_y + rz * bit_z) * inv_2r + 0.5));
            const fx = u * wf;
            const fy = v * hf;
            const x0: u32 = @intFromFloat(fx);
            const y0: u32 = @intFromFloat(fy);
            const x1 = @min(x0 + 1, tex_w - 1);
            const y1 = @min(y0 + 1, tex_h - 1);
            const tx = fx - @as(f32, @floatFromInt(x0));
            const ty = fy - @as(f32, @floatFromInt(y0));
            const a00 = alpha_tex[@as(usize, y0) * w_usize + x0];
            const a10 = alpha_tex[@as(usize, y0) * w_usize + x1];
            const a01 = alpha_tex[@as(usize, y1) * w_usize + x0];
            const a11 = alpha_tex[@as(usize, y1) * w_usize + x1];
            const sample = (a00 * (1.0 - tx) + a10 * tx) * (1.0 - ty) + (a01 * (1.0 - tx) + a11 * tx) * ty;
            const s = strength * f * sample;
            if (s != 0.0) {
                vx += dir_x * s;
                vy += dir_y * s;
                vz += dir_z * s;
                px[i] = vx;
                py[i] = vy;
                pz[i] = vz;
                res.modified_count += 1;
            }
        }
        res.min_x = @min(res.min_x, vx);
        res.min_y = @min(res.min_y, vy);
        res.min_z = @min(res.min_z, vz);
        res.max_x = @max(res.max_x, vx);
        res.max_y = @max(res.max_y, vy);
        res.max_z = @max(res.max_z, vz);
    }
    return res;
}

/// 8-wide SIMD 4x4 column-major affine matrix transform on SoA positions `[0..count)`.
pub export fn dm_zig_transform_mat4_range(
    px: [*]f32,
    py: [*]f32,
    pz: [*]f32,
    count: usize,
    mat4: [*]const f32,
) callconv(.c) void {
    const m00: V8 = @splat(mat4[0]);
    const m10: V8 = @splat(mat4[1]);
    const m20: V8 = @splat(mat4[2]);
    const m01: V8 = @splat(mat4[4]);
    const m11: V8 = @splat(mat4[5]);
    const m21: V8 = @splat(mat4[6]);
    const m02: V8 = @splat(mat4[8]);
    const m12: V8 = @splat(mat4[9]);
    const m22: V8 = @splat(mat4[10]);
    const tx: V8 = @splat(mat4[12]);
    const ty: V8 = @splat(mat4[13]);
    const tz: V8 = @splat(mat4[14]);

    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const vx = load8(px, i);
        const vy = load8(py, i);
        const vz = load8(pz, i);
        store8(px, i, m00 * vx + m01 * vy + m02 * vz + tx);
        store8(py, i, m10 * vx + m11 * vy + m12 * vz + ty);
        store8(pz, i, m20 * vx + m21 * vy + m22 * vz + tz);
    }
    while (i < count) : (i += 1) {
        const vx = px[i];
        const vy = py[i];
        const vz = pz[i];
        px[i] = mat4[0] * vx + mat4[4] * vy + mat4[8] * vz + mat4[12];
        py[i] = mat4[1] * vx + mat4[5] * vy + mat4[9] * vz + mat4[13];
        pz[i] = mat4[2] * vx + mat4[6] * vy + mat4[10] * vz + mat4[14];
    }
}
