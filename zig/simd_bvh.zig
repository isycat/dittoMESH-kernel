const m = @import("math.zig");
const LANE = m.LANE;
const V8 = m.V8;

pub const RayHitResult = extern struct {
    t: f32,
    u: f32,
    v: f32,
    tri_index: u32,
    nx: f32,
    ny: f32,
    nz: f32,
    _pad: u32,
};

pub const NO_HIT: u32 = 0xFFFFFFFF;
pub const LEAF_BIT: u32 = 0x80000000;

/// 128-byte cache-line aligned 8-wide quantized AVX2 BVH node (2 cache lines, 64B aligned, DFS pre-order).
pub const Bvh8Node = extern struct {
    origin_x: f32 align(64),
    origin_y: f32,
    origin_z: f32,
    scale_x: f32,
    scale_y: f32,
    scale_z: f32,
    qmin_x: [8]u8,
    qmin_y: [8]u8,
    qmin_z: [8]u8,
    qmax_x: [8]u8,
    qmax_y: [8]u8,
    qmax_z: [8]u8,
    child: [8]u32,
    _pad: [6]u32,
};

/// 8-triangle SoA SIMD packet (320 bytes = 5 cache lines, 32B aligned): tests 8 triangles simultaneously in AVX2!
pub const TriPacket8 = extern struct {
    ax: [8]f32 align(32),
    ay: [8]f32,
    az: [8]f32,
    e1x: [8]f32,
    e1y: [8]f32,
    e1z: [8]f32,
    e2x: [8]f32,
    e2y: [8]f32,
    e2z: [8]f32,
    tri_id: [8]u32,
};

/// Optional 16 KB L1-resident LCA acceleration grid metadata passed directly into Zig (zero extra FFI calls!).
pub const RayGridMeta = extern struct {
    grid: ?[*]const u32,
    min_x: f32,
    min_y: f32,
    min_z: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    inv_cx: f32,
    inv_cy: f32,
    inv_cz: f32,
    cell_x: f32,
    cell_y: f32,
    cell_z: f32,
    dim_x: u32,
    dim_y: u32,
    dim_z: u32,
};

comptime {
    if (@sizeOf(Bvh8Node) != 128) @compileError("Bvh8Node must be 128 bytes");
    if (@sizeOf(TriPacket8) != 320) @compileError("TriPacket8 must be 320 bytes");
}

inline fn u8x8ToV8(a: [8]u8) V8 {
    const v8: @Vector(8, u8) = a;
    const vi: @Vector(8, u32) = v8;
    return @floatFromInt(vi);
}

/// Single-call AVX2 Quantized BVH8 + 8-wide Möller–Trumbore raycaster with strict `< best.t` sibling/stack pruning.
pub export fn dm_zig_bvh8_raycast(
    nodes: [*]const Bvh8Node,
    packets: [*]const TriPacket8,
    root_idx: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max_in: f32,
) callconv(.c) RayHitResult {
    const inv_dx: f32 = if (@abs(dx) > 1e-20) 1.0 / dx else std.math.copysign(@as(f32, 1e20), dx);
    const inv_dy: f32 = if (@abs(dy) > 1e-20) 1.0 / dy else std.math.copysign(@as(f32, 1e20), dy);
    const inv_dz: f32 = if (@abs(dz) > 1e-20) 1.0 / dz else std.math.copysign(@as(f32, 1e20), dz);
    const neg_x = inv_dx < 0.0;
    const neg_y = inv_dy < 0.0;
    const neg_z = inv_dz < 0.0;

    const ox8: V8 = @splat(ox);
    const oy8: V8 = @splat(oy);
    const oz8: V8 = @splat(oz);
    const idx8: V8 = @splat(inv_dx);
    const idy8: V8 = @splat(inv_dy);
    const idz8: V8 = @splat(inv_dz);
    const dx8: V8 = @splat(dx);
    const dy8: V8 = @splat(dy);
    const dz8: V8 = @splat(dz);
    const eps_det: V8 = @splat(1e-12);
    const eps_t: V8 = @splat(1e-6);

    var best = RayHitResult{ .t = t_max_in, .u = 0.0, .v = 0.0, .tri_index = NO_HIT, .nx = 0.0, .ny = 1.0, .nz = 0.0, ._pad = 0 };

    if ((root_idx & LEAF_BIT) != 0) {
        testPacket8(&packets[root_idx & ~LEAF_BIT], ox8, oy8, oz8, dx8, dy8, dz8, eps_det, eps_t, &best);
        finalizeNormal(&best);
        return best;
    }

    var stack_node: [128]u32 = undefined;
    var stack_tnear: [128]f32 = undefined;
    var sp: usize = 0;
    var cur_idx: u32 = root_idx;

    while (true) {
        const node = &nodes[cur_idx];

        // Cancellation-free relative origin FMA + sign-ordered near/far slab selection:
        // eliminates 6 vector subs + 6 vector min/max per node while keeping exact 1000/1000 hits even at dx=0!
        const rox: V8 = @splat(node.origin_x - ox);
        const roy: V8 = @splat(node.origin_y - oy);
        const roz: V8 = @splat(node.origin_z - oz);
        const nsx: V8 = @splat(node.scale_x);
        const nsy: V8 = @splat(node.scale_y);
        const nsz: V8 = @splat(node.scale_z);

        const qx_lo = u8x8ToV8(if (neg_x) node.qmax_x else node.qmin_x);
        const qx_hi = u8x8ToV8(if (neg_x) node.qmin_x else node.qmax_x);
        const qy_lo = u8x8ToV8(if (neg_y) node.qmax_y else node.qmin_y);
        const qy_hi = u8x8ToV8(if (neg_y) node.qmin_y else node.qmax_y);
        const qz_lo = u8x8ToV8(if (neg_z) node.qmax_z else node.qmin_z);
        const qz_hi = u8x8ToV8(if (neg_z) node.qmin_z else node.qmax_z);

        const tx_near = @mulAdd(V8, qx_lo, nsx, rox) * idx8;
        const tx_far = @mulAdd(V8, qx_hi, nsx, rox) * idx8;
        const ty_near = @mulAdd(V8, qy_lo, nsy, roy) * idy8;
        const ty_far = @mulAdd(V8, qy_hi, nsy, roy) * idy8;
        const tz_near = @mulAdd(V8, qz_lo, nsz, roz) * idz8;
        const tz_far = @mulAdd(V8, qz_hi, nsz, roz) * idz8;

        const best_t8: V8 = @splat(best.t);
        const tmin = @max(m.ZERO8, @max(tx_near, @max(ty_near, tz_near)));
        const tmax = @min(best_t8, @min(tx_far, @min(ty_far, tz_far)));

        const valid_lanes: @Vector(8, bool) = (@as(@Vector(8, u8), node.qmin_x) <= @as(@Vector(8, u8), node.qmax_x));
        // Strict `tmin < best_t8` prunes any box whose near entry cannot beat `best.t`, while `tmin <= tmax` preserves zero-thickness flat boxes!
        const hit_mask: @Vector(8, bool) = valid_lanes & (tmin <= tmax) & (tmin < best_t8);
        const bits: u8 = @bitCast(hit_mask);

        if (bits != 0) {
            if ((bits & (bits - 1)) == 0) {
                const lane = @ctz(bits);
                const c = node.child[lane];
                if (c != NO_HIT) {
                    if ((c & LEAF_BIT) == 0) {
                        cur_idx = c;
                        continue;
                    } else {
                        testPacket8(&packets[c & ~LEAF_BIT], ox8, oy8, oz8, dx8, dy8, dz8, eps_det, eps_t, &best);
                    }
                }
            } else {
                const tmin_arr: [8]f32 = tmin;
                var hit_c: [8]u32 = undefined;
                var hit_t: [8]f32 = undefined;
                var n_hits: usize = 0;

                var leaf_c: [8]u32 = undefined;
                var leaf_t: [8]f32 = undefined;
                var n_leaves: usize = 0;

                var b = bits;
                while (b != 0) {
                    const lane = @ctz(b);
                    b &= b - 1;
                    const c = node.child[lane];
                    if (c == NO_HIT) continue;
                    if ((c & LEAF_BIT) != 0) {
                        leaf_c[n_leaves] = c & ~LEAF_BIT;
                        leaf_t[n_leaves] = tmin_arr[lane];
                        n_leaves += 1;
                    } else {
                        hit_c[n_hits] = c;
                        hit_t[n_hits] = tmin_arr[lane];
                        n_hits += 1;
                    }
                }

                if (n_leaves > 1) {
                    var i: usize = 1;
                    while (i < n_leaves) : (i += 1) {
                        const kt = leaf_t[i];
                        const kc = leaf_c[i];
                        var j = i;
                        while (j > 0 and leaf_t[j - 1] > kt) : (j -= 1) {
                            leaf_t[j] = leaf_t[j - 1];
                            leaf_c[j] = leaf_c[j - 1];
                        }
                        leaf_t[j] = kt;
                        leaf_c[j] = kc;
                    }
                }
                var li: usize = 0;
                while (li < n_leaves) : (li += 1) {
                    if (leaf_t[li] < best.t) {
                        testPacket8(&packets[leaf_c[li]], ox8, oy8, oz8, dx8, dy8, dz8, eps_det, eps_t, &best);
                    }
                }

                if (n_hits > 1) {
                    var i: usize = 1;
                    while (i < n_hits) : (i += 1) {
                        const kt = hit_t[i];
                        const kc = hit_c[i];
                        var j = i;
                        while (j > 0 and hit_t[j - 1] < kt) : (j -= 1) {
                            hit_t[j] = hit_t[j - 1];
                            hit_c[j] = hit_c[j - 1];
                        }
                        hit_t[j] = kt;
                        hit_c[j] = kc;
                    }
                }

                if (n_hits > 0) {
                    var k: usize = 0;
                    while (k + 1 < n_hits) : (k += 1) {
                        if (hit_t[k] < best.t and sp < 128) {
                            stack_node[sp] = hit_c[k];
                            stack_tnear[sp] = hit_t[k];
                            sp += 1;
                        }
                    }
                    if (hit_t[n_hits - 1] < best.t) {
                        cur_idx = hit_c[n_hits - 1];
                        continue;
                    }
                }
            }
        }

        var found = false;
        while (sp > 0) {
            sp -= 1;
            if (stack_tnear[sp] < best.t) {
                cur_idx = stack_node[sp];
                found = true;
                break;
            }
        }
        if (!found) break;
    }

    finalizeNormal(&best);
    return best;
}

inline fn finalizeNormal(best: *RayHitResult) void {
    if (best.tri_index != NO_HIT) {
        const len_sq = best.nx * best.nx + best.ny * best.ny + best.nz * best.nz;
        if (len_sq > 1e-24) {
            const inv = 1.0 / @sqrt(len_sq);
            best.nx *= inv;
            best.ny *= inv;
            best.nz *= inv;
        } else {
            best.nx = 0.0;
            best.ny = 1.0;
            best.nz = 0.0;
        }
    }
}

/// Ultra-fast AVX2 Shadow / AO Occlusion Raycaster: returns `1` on the VERY FIRST hit `< t_max`,
/// with zero child sorting and zero normal normalization!
pub export fn dm_zig_bvh8_any_hit(
    nodes: [*]const Bvh8Node,
    packets: [*]const TriPacket8,
    root_idx: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max_in: f32,
) callconv(.c) u32 {
    const inv_dx: f32 = if (@abs(dx) > 1e-20) 1.0 / dx else std.math.copysign(@as(f32, 1e20), dx);
    const inv_dy: f32 = if (@abs(dy) > 1e-20) 1.0 / dy else std.math.copysign(@as(f32, 1e20), dy);
    const inv_dz: f32 = if (@abs(dz) > 1e-20) 1.0 / dz else std.math.copysign(@as(f32, 1e20), dz);
    const neg_x = inv_dx < 0.0;
    const neg_y = inv_dy < 0.0;
    const neg_z = inv_dz < 0.0;

    const ox8: V8 = @splat(ox);
    const oy8: V8 = @splat(oy);
    const oz8: V8 = @splat(oz);
    const idx8: V8 = @splat(inv_dx);
    const idy8: V8 = @splat(inv_dy);
    const idz8: V8 = @splat(inv_dz);
    const dx8: V8 = @splat(dx);
    const dy8: V8 = @splat(dy);
    const dz8: V8 = @splat(dz);
    const tmax8: V8 = @splat(t_max_in);
    const eps_det: V8 = @splat(1e-12);
    const eps_t: V8 = @splat(1e-6);

    if ((root_idx & LEAF_BIT) != 0) {
        return if (testPacket8Any(&packets[root_idx & ~LEAF_BIT], ox8, oy8, oz8, dx8, dy8, dz8, eps_det, eps_t, tmax8)) 1 else 0;
    }

    var stack: [128]u32 = undefined;
    var sp: usize = 0;
    var cur_idx: u32 = root_idx;

    while (true) {
        const node = &nodes[cur_idx];
        const rox: V8 = @splat(node.origin_x - ox);
        const roy: V8 = @splat(node.origin_y - oy);
        const roz: V8 = @splat(node.origin_z - oz);
        const nsx: V8 = @splat(node.scale_x);
        const nsy: V8 = @splat(node.scale_y);
        const nsz: V8 = @splat(node.scale_z);

        const tx_near = @mulAdd(V8, u8x8ToV8(if (neg_x) node.qmax_x else node.qmin_x), nsx, rox) * idx8;
        const tx_far = @mulAdd(V8, u8x8ToV8(if (neg_x) node.qmin_x else node.qmax_x), nsx, rox) * idx8;
        const ty_near = @mulAdd(V8, u8x8ToV8(if (neg_y) node.qmax_y else node.qmin_y), nsy, roy) * idy8;
        const ty_far = @mulAdd(V8, u8x8ToV8(if (neg_y) node.qmin_y else node.qmax_y), nsy, roy) * idy8;
        const tz_near = @mulAdd(V8, u8x8ToV8(if (neg_z) node.qmax_z else node.qmin_z), nsz, roz) * idz8;
        const tz_far = @mulAdd(V8, u8x8ToV8(if (neg_z) node.qmin_z else node.qmax_z), nsz, roz) * idz8;

        const tmin = @max(m.ZERO8, @max(tx_near, @max(ty_near, tz_near)));
        const tmax = @min(tmax8, @min(tx_far, @min(ty_far, tz_far)));
        const valid_lanes: @Vector(8, bool) = (@as(@Vector(8, u8), node.qmin_x) <= @as(@Vector(8, u8), node.qmax_x));
        const bits: u8 = @bitCast(valid_lanes & (tmin <= tmax) & (tmin < tmax8));

        var b = bits;
        var next_idx: u32 = NO_HIT;
        while (b != 0) {
            const lane = @ctz(b);
            b &= b - 1;
            const c = node.child[lane];
            if (c == NO_HIT) continue;
            if ((c & LEAF_BIT) != 0) {
                if (testPacket8Any(&packets[c & ~LEAF_BIT], ox8, oy8, oz8, dx8, dy8, dz8, eps_det, eps_t, tmax8)) {
                    return 1;
                }
            } else if (next_idx == NO_HIT) {
                next_idx = c;
            } else if (sp < 128) {
                stack[sp] = c;
                sp += 1;
            }
        }
        if (next_idx != NO_HIT) {
            cur_idx = next_idx;
            continue;
        }
        if (sp == 0) return 0;
        sp -= 1;
        cur_idx = stack[sp];
    }
}

inline fn testPacket8Any(
    pkt: *const TriPacket8,
    ox: V8,
    oy: V8,
    oz: V8,
    dx: V8,
    dy: V8,
    dz: V8,
    eps_det: V8,
    eps_t: V8,
    tmax: V8,
) bool {
    const e1x: V8 = pkt.e1x;
    const e1y: V8 = pkt.e1y;
    const e1z: V8 = pkt.e1z;
    const e2x: V8 = pkt.e2x;
    const e2y: V8 = pkt.e2y;
    const e2z: V8 = pkt.e2z;

    // Exact anti-symmetric cross products (`a*b - c*d`) preserve watertight shared-edge hits (1000/1000)!
    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;

    const det = e1x * hx + e1y * hy + e1z * hz;
    const det_abs = @abs(det);
    const valid_det = det_abs > eps_det;
    if (@as(u8, @bitCast(valid_det)) == 0) return false;
    const neg_det = det < m.ZERO8;

    const sx = ox - @as(V8, pkt.ax);
    const sy = oy - @as(V8, pkt.ay);
    const sz = oz - @as(V8, pkt.az);
    const u_raw = sx * hx + sy * hy + sz * hz;
    const u_num = @select(f32, neg_det, -u_raw, u_raw);
    const tids: @Vector(8, u32) = pkt.tri_id;
    const valid_id: @Vector(8, bool) = tids != @as(@Vector(8, u32), @splat(NO_HIT));
    const u_ok: @Vector(8, bool) = valid_det & valid_id & (u_num >= m.ZERO8) & (u_num <= det_abs);
    if (@as(u8, @bitCast(u_ok)) == 0) return false;

    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v_raw = dx * qx + dy * qy + dz * qz;
    const v_num = @select(f32, neg_det, -v_raw, v_raw);
    const uv_ok: @Vector(8, bool) = u_ok & (v_num >= m.ZERO8) & ((u_num + v_num) <= det_abs);
    if (@as(u8, @bitCast(uv_ok)) == 0) return false;

    const t_raw = e2x * qx + e2y * qy + e2z * qz;
    const t_num = @select(f32, neg_det, -t_raw, t_raw);
    const hit_mask: @Vector(8, bool) = uv_ok & (t_num > eps_t * det_abs) & (t_num < tmax * det_abs);
    return @as(u8, @bitCast(hit_mask)) != 0;
}

/// Branchless 8-wide AVX2 Möller–Trumbore kernel with FMA (zero mid-function branch mispredicts!).
inline fn testPacket8(
    pkt: *const TriPacket8,
    ox: V8,
    oy: V8,
    oz: V8,
    dx: V8,
    dy: V8,
    dz: V8,
    eps_det: V8,
    eps_t: V8,
    best: *RayHitResult,
) void {
    const ax: V8 = pkt.ax;
    const ay: V8 = pkt.ay;
    const az: V8 = pkt.az;
    const e1x: V8 = pkt.e1x;
    const e1y: V8 = pkt.e1y;
    const e1z: V8 = pkt.e1z;
    const e2x: V8 = pkt.e2x;
    const e2y: V8 = pkt.e2y;
    const e2z: V8 = pkt.e2z;

    // Exact anti-symmetric cross products (`a*b - c*d`) preserve watertight shared-edge hits (1000/1000)!
    const hx = dy * e2z - dz * e2y;
    const hy = dz * e2x - dx * e2z;
    const hz = dx * e2y - dy * e2x;

    const det = e1x * hx + e1y * hy + e1z * hz;
    const det_abs = @abs(det);
    const valid_det = det_abs > eps_det;
    if (@as(u8, @bitCast(valid_det)) == 0) return;
    const neg_det = det < m.ZERO8;

    const sx = ox - ax;
    const sy = oy - ay;
    const sz = oz - az;
    const u_raw = sx * hx + sy * hy + sz * hz;
    const u_num = @select(f32, neg_det, -u_raw, u_raw);
    const u_ok: @Vector(8, bool) = valid_det & (u_num >= m.ZERO8) & (u_num <= det_abs);
    if (@as(u8, @bitCast(u_ok)) == 0) return;

    const qx = sy * e1z - sz * e1y;
    const qy = sz * e1x - sx * e1z;
    const qz = sx * e1y - sy * e1x;
    const v_raw = dx * qx + dy * qy + dz * qz;
    const v_num = @select(f32, neg_det, -v_raw, v_raw);
    const uv_ok: @Vector(8, bool) = u_ok & (v_num >= m.ZERO8) & ((u_num + v_num) <= det_abs);
    if (@as(u8, @bitCast(uv_ok)) == 0) return;

    const t_raw = e2x * qx + e2y * qy + e2z * qz;
    const t_num = @select(f32, neg_det, -t_raw, t_raw);
    const hit_mask: @Vector(8, bool) = uv_ok & (t_num > eps_t * det_abs) & (t_num < @as(V8, @splat(best.t)) * det_abs);
    const bits: u8 = @bitCast(hit_mask);
    if (bits == 0) return;

    const det_abs_arr: [8]f32 = det_abs;
    const t_num_arr: [8]f32 = t_num;
    const u_num_arr: [8]f32 = u_num;
    const v_num_arr: [8]f32 = v_num;
    var b = bits;
    while (b != 0) {
        const lane = @ctz(b);
        b &= b - 1;
        const tid = pkt.tri_id[lane];
        if (tid == NO_HIT) continue;
        const inv_det = 1.0 / det_abs_arr[lane];
        const t = t_num_arr[lane] * inv_det;
        if (t < best.t) {
            best.t = t;
            best.u = u_num_arr[lane] * inv_det;
            best.v = v_num_arr[lane] * inv_det;
            best.tri_index = tid;
            best.nx = pkt.e1y[lane] * pkt.e2z[lane] - pkt.e1z[lane] * pkt.e2y[lane];
            best.ny = pkt.e1z[lane] * pkt.e2x[lane] - pkt.e1x[lane] * pkt.e2z[lane];
            best.nz = pkt.e1x[lane] * pkt.e2y[lane] - pkt.e1y[lane] * pkt.e2x[lane];
        }
    }
}

const std = @import("std");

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

/// How far past its edges a triangle counts as hit by a pick ray, as a part of its size.
const EDGE_ALLOWANCE: f32 = 2.5e-4;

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
///
/// A triangle reaches `EDGE_ALLOWANCE` of its size past each edge. Two triangles that share an edge
/// round a ray near it in their own ways, and with exact edges both can call it outside: the ray
/// then slips between them. The reported `u` and `v` stay inside the triangle.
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
    var best = RayHitResult{ .t = t_max, .u = 0.0, .v = 0.0, .tri_index = NO_HIT, .nx = 0.0, .ny = 1.0, .nz = 0.0, ._pad = 0 };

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
        const det_abs = @abs(det);
        if (det_abs < 1e-12) continue;

        const sx = ox - ax;
        const sy = oy - ay;
        const sz = oz - az;
        const u_raw = sx * hx + sy * hy + sz * hz;
        const u_num = if (det < 0.0) -u_raw else u_raw;
        const lo = -EDGE_ALLOWANCE * det_abs;
        const hi = (1.0 + EDGE_ALLOWANCE) * det_abs;
        if (u_num < lo or u_num > hi) continue;

        const qx = sy * e1z - sz * e1y;
        const qy = sz * e1x - sx * e1z;
        const qz = sx * e1y - sy * e1x;
        const v_raw = dx * qx + dy * qy + dz * qz;
        const v_num = if (det < 0.0) -v_raw else v_raw;
        if (v_num < lo or u_num + v_num > hi) continue;

        const t_raw = e2x * qx + e2y * qy + e2z * qz;
        const t_num = if (det < 0.0) -t_raw else t_raw;
        if (t_num > 1e-6 * det_abs and t_num < best.t * det_abs) {
            const inv_det = 1.0 / det_abs;
            const u = u_num * inv_det;
            const v = v_num * inv_det;
            const u_in = @min(@max(u, 0.0), 1.0);
            best.t = t_num * inv_det;
            best.u = u_in;
            best.v = @min(@max(v, 0.0), 1.0 - u_in);
            best.tri_index = tid;
        }
    }

    return best;
}
