const m = @import("math.zig");
const LANE = m.LANE;
const V8 = m.V8;

pub const RayHitResult = extern struct {
    t: f32,
    u: f32,
    v: f32,
    tri_index: u32,
};

pub const NO_HIT: u32 = 0xFFFFFFFF;

/// Tests `count` SoA leaf AABBs against a sphere `(cx, cy, cz, radius_sq)` in 8-wide SIMD.
/// Appends intersecting leaf indices to `out_hits` and returns the number of hits.
pub export fn dm_zig_sphere_aabb_cull(
    min_x: [*]const f32,
    min_y: [*]const f32,
    min_z: [*]const f32,
    max_x: [*]const f32,
    max_y: [*]const f32,
    max_z: [*]const f32,
    count: usize,
    cx: f32,
    cy: f32,
    cz: f32,
    radius_sq: f32,
    out_hits: [*]u32,
) callconv(.c) u32 {
    const cxv: V8 = @splat(cx);
    const cyv: V8 = @splat(cy);
    const czv: V8 = @splat(cz);
    const r2v: V8 = @splat(radius_sq);

    var hit_count: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const min_xv: V8 = min_x[i..][0..LANE].*;
        const min_yv: V8 = min_y[i..][0..LANE].*;
        const min_zv: V8 = min_z[i..][0..LANE].*;
        const max_xv: V8 = max_x[i..][0..LANE].*;
        const max_yv: V8 = max_y[i..][0..LANE].*;
        const max_zv: V8 = max_z[i..][0..LANE].*;
        const qx = @max(min_xv, @min(cxv, max_xv));
        const qy = @max(min_yv, @min(cyv, max_yv));
        const qz = @max(min_zv, @min(czv, max_zv));
        const dx = qx - cxv;
        const dy = qy - cyv;
        const dz = qz - czv;
        const d2 = dx * dx + dy * dy + dz * dz;
        const hit_mask: @Vector(LANE, bool) = d2 <= r2v;
        const bits: u8 = @bitCast(hit_mask);
        if (bits != 0) {
            var b = bits;
            while (b != 0) {
                const lane = @ctz(b);
                out_hits[hit_count] = @intCast(i + lane);
                hit_count += 1;
                b &= b - 1;
            }
        }
    }

    while (i < count) : (i += 1) {
        const qx = @max(min_x[i], @min(cx, max_x[i]));
        const qy = @max(min_y[i], @min(cy, max_y[i]));
        const qz = @max(min_z[i], @min(cz, max_z[i]));
        const dx = qx - cx;
        const dy = qy - cy;
        const dz = qz - cz;
        if (dx * dx + dy * dy + dz * dz <= radius_sq) {
            out_hits[hit_count] = @intCast(i);
            hit_count += 1;
        }
    }

    return hit_count;
}

/// Tests `count` SoA leaf AABBs against a ray `(ox, oy, oz) + t * (dx, dy, dz)` in 8-wide SIMD.
/// Outputs hit leaf indices and their entry `t_near` values for front-to-back traversal.
pub export fn dm_zig_ray_aabb_cull(
    min_x: [*]const f32,
    min_y: [*]const f32,
    min_z: [*]const f32,
    max_x: [*]const f32,
    max_y: [*]const f32,
    max_z: [*]const f32,
    count: usize,
    ox: f32,
    oy: f32,
    oz: f32,
    inv_dx: f32,
    inv_dy: f32,
    inv_dz: f32,
    t_max: f32,
    out_hits: [*]u32,
    out_tnear: [*]f32,
) callconv(.c) u32 {
    const oxv: V8 = @splat(ox);
    const oyv: V8 = @splat(oy);
    const ozv: V8 = @splat(oz);
    const idxv: V8 = @splat(inv_dx);
    const idyv: V8 = @splat(inv_dy);
    const idzv: V8 = @splat(inv_dz);
    const tmax_v: V8 = @splat(t_max);

    var hit_count: u32 = 0;
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const min_xv: V8 = min_x[i..][0..LANE].*;
        const min_yv: V8 = min_y[i..][0..LANE].*;
        const min_zv: V8 = min_z[i..][0..LANE].*;
        const max_xv: V8 = max_x[i..][0..LANE].*;
        const max_yv: V8 = max_y[i..][0..LANE].*;
        const max_zv: V8 = max_z[i..][0..LANE].*;
        const tx1 = (min_xv - oxv) * idxv;
        const tx2 = (max_xv - oxv) * idxv;
        const ty1 = (min_yv - oyv) * idyv;
        const ty2 = (max_yv - oyv) * idyv;
        const tz1 = (min_zv - ozv) * idzv;
        const tz2 = (max_zv - ozv) * idzv;

        const tmin = @max(m.ZERO8, @max(@min(tx1, tx2), @max(@min(ty1, ty2), @min(tz1, tz2))));
        const tmax = @min(tmax_v, @min(@max(tx1, tx2), @min(@max(ty1, ty2), @max(tz1, tz2))));

        const hit_mask: @Vector(LANE, bool) = tmin <= tmax;
        const bits: u8 = @bitCast(hit_mask);
        if (bits != 0) {
            const tmin_arr: [LANE]f32 = tmin;
            var b = bits;
            while (b != 0) {
                const lane = @ctz(b);
                out_hits[hit_count] = @intCast(i + lane);
                out_tnear[hit_count] = tmin_arr[lane];
                hit_count += 1;
                b &= b - 1;
            }
        }
    }

    while (i < count) : (i += 1) {
        const tx1 = (min_x[i] - ox) * inv_dx;
        const tx2 = (max_x[i] - ox) * inv_dx;
        const ty1 = (min_y[i] - oy) * inv_dy;
        const ty2 = (max_y[i] - oy) * inv_dy;
        const tz1 = (min_z[i] - oz) * inv_dz;
        const tz2 = (max_z[i] - oz) * inv_dz;
        const tmin = @max(0.0, @max(@min(tx1, tx2), @max(@min(ty1, ty2), @min(tz1, tz2))));
        const tmax = @min(t_max, @min(@max(tx1, tx2), @min(@max(ty1, ty2), @max(tz1, tz2))));
        if (tmin <= tmax) {
            out_hits[hit_count] = @intCast(i);
            out_tnear[hit_count] = tmin;
            hit_count += 1;
        }
    }

    return hit_count;
}

/// Möller–Trumbore ray-triangle intersection over a list of triangle indices inside a PBVH leaf.
pub export fn dm_zig_ray_tris_subset(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    tri_indices: [*]const u32,
    subset_tris: [*]const u32,
    subset_count: usize,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max: f32,
) callconv(.c) RayHitResult {
    var best = RayHitResult{ .t = t_max, .u = 0.0, .v = 0.0, .tri_index = NO_HIT };

    var k: usize = 0;
    while (k < subset_count) : (k += 1) {
        const tid = subset_tris[k];
        const base = @as(usize, tid) * 3;
        const a = tri_indices[base];
        const b = tri_indices[base + 1];
        const c = tri_indices[base + 2];

        const ax = px[a];
        const ay = py[a];
        const az = pz[a];
        const e1x = px[b] - ax;
        const e1y = py[b] - ay;
        const e1z = pz[b] - az;
        const e2x = px[c] - ax;
        const e2y = py[c] - ay;
        const e2z = pz[c] - az;

        const hx = dy * e2z - dz * e2y;
        const hy = dz * e2x - dx * e2z;
        const hz = dx * e2y - dy * e2x;

        const det = e1x * hx + e1y * hy + e1z * hz;
        if (@abs(det) < 1e-12) continue;

        const inv_det = 1.0 / det;
        const sx = ox - ax;
        const sy = oy - ay;
        const sz = oz - az;
        const u = (sx * hx + sy * hy + sz * hz) * inv_det;
        if (u < 0.0 or u > 1.0) continue;

        const qx = sy * e1z - sz * e1y;
        const qy = sz * e1x - sx * e1z;
        const qz = sx * e1y - sy * e1x;
        const v = (dx * qx + dy * qy + dz * qz) * inv_det;
        if (v < 0.0 or u + v > 1.0) continue;

        const t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
        if (t > 1e-6 and t < best.t) {
            best.t = t;
            best.u = u;
            best.v = v;
            best.tri_index = tid;
        }
    }

    return best;
}
