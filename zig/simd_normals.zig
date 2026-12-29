const m = @import("math.zig");
const LANE = m.LANE;
const V8 = m.V8;

/// Exact 48-byte GPU vertex layout matching `moonshine.render.MeshData.packVertices` (`VERTEX_WORDS = 12`).
pub const MoonshineVertex48 = extern struct {
    px: f32,
    py: f32,
    pz: f32,
    oct_normal: u32,
    snorm8_tangent: u32,
    unorm8_color: u32,
    uv0_u: f32,
    uv0_v: f32,
    uv1_u: f32,
    uv1_v: f32,
    uv2_u: f32,
    uv2_v: f32,
};

comptime {
    if (@sizeOf(MoonshineVertex48) != 48) {
        @compileError("MoonshineVertex48 must be exactly 48 bytes");
    }
}

/// Accumulates area-weighted triangle face normals into vertex normal buffers (unnormalized).
/// Caller clears the touched vertex normal entries to 0 beforehand (or runs `dm_zig_recompute_normals_full`).
pub export fn dm_zig_accum_tri_normals(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    tri_indices: [*]const u32,
    tri_count: usize,
    nx: [*]f32,
    ny: [*]f32,
    nz: [*]f32,
) callconv(.c) void {
    var t: usize = 0;
    while (t < tri_count) : (t += 1) {
        const base = t * 3;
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

        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;

        nx[a] += fnx;
        ny[a] += fny;
        nz[a] += fnz;
        nx[b] += fnx;
        ny[b] += fny;
        nz[b] += fnz;
        nx[c] += fnx;
        ny[c] += fny;
        nz[c] += fnz;
    }
}

/// Accumulates area-weighted normals for an indexed subset of triangles (for localized PBVH dirty normal updates).
pub export fn dm_zig_accum_tri_normals_subset(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    tri_indices: [*]const u32,
    dirty_tris: [*]const u32,
    dirty_tri_count: usize,
    nx: [*]f32,
    ny: [*]f32,
    nz: [*]f32,
) callconv(.c) void {
    var k: usize = 0;
    while (k < dirty_tri_count) : (k += 1) {
        const base = @as(usize, dirty_tris[k]) * 3;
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

        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;

        nx[a] += fnx;
        ny[a] += fny;
        nz[a] += fnz;
        nx[b] += fnx;
        ny[b] += fny;
        nz[b] += fnz;
        nx[c] += fnx;
        ny[c] += fny;
        nz[c] += fnz;
    }
}

/// Normalizes `(nx, ny, nz)[0..count]` in 8-wide SIMD; degenerate normals fall back to `(0, 1, 0)`.
pub export fn dm_zig_normalize_normals_range(
    nx: [*]f32,
    ny: [*]f32,
    nz: [*]f32,
    count: usize,
) callconv(.c) void {
    var i: usize = 0;
    while (i + LANE <= count) : (i += LANE) {
        const vx: V8 = nx[i..][0..LANE].*;
        const vy: V8 = ny[i..][0..LANE].*;
        const vz: V8 = nz[i..][0..LANE].*;
        const len_sq = vx * vx + vy * vy + vz * vz;
        const valid = len_sq > m.EPS8;
        const inv_len = m.ONE8 / @sqrt(@select(f32, valid, len_sq, m.ONE8));
        nx[i..][0..LANE].* = @select(f32, valid, vx * inv_len, m.ZERO8);
        ny[i..][0..LANE].* = @select(f32, valid, vy * inv_len, m.ONE8);
        nz[i..][0..LANE].* = @select(f32, valid, vz * inv_len, m.ZERO8);
    }
    while (i < count) : (i += 1) {
        const vx = nx[i];
        const vy = ny[i];
        const vz = nz[i];
        const len_sq = vx * vx + vy * vy + vz * vz;
        if (len_sq > 1e-20) {
            const inv_len = 1.0 / @sqrt(len_sq);
            nx[i] = vx * inv_len;
            ny[i] = vy * inv_len;
            nz[i] = vz * inv_len;
        } else {
            nx[i] = 0.0;
            ny[i] = 1.0;
            nz[i] = 0.0;
        }
    }
}

/// Recomputes exact unit area-weighted vertex normals for a contiguous range `[start..start+count)`
/// using `vert_tris` CSR, completely lock-free across disjoint PBVH leaves!
pub export fn dm_zig_recompute_normals_range_csr(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    tri_indices: [*]const u32,
    vert_tri_offsets: [*]const u32,
    vert_tris: [*]const u32,
    nx: [*]f32,
    ny: [*]f32,
    nz: [*]f32,
    start: usize,
    count: usize,
) callconv(.c) void {
    var local: usize = 0;
    while (local < count) : (local += 1) {
        const v = start + local;
        const beg = vert_tri_offsets[v];
        const end = vert_tri_offsets[v + 1];
        var sx: f32 = 0.0;
        var sy: f32 = 0.0;
        var sz: f32 = 0.0;
        var k: u32 = beg;
        while (k < end) : (k += 1) {
            const base = @as(usize, vert_tris[k]) * 3;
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
            sx += e1y * e2z - e1z * e2y;
            sy += e1z * e2x - e1x * e2z;
            sz += e1x * e2y - e1y * e2x;
        }
        nx[v] = sx;
        ny[v] = sy;
        nz[v] = sz;
    }
    dm_zig_normalize_normals_range(nx + start, ny + start, nz + start, count);
}

/// Packs a contiguous range of SoA vertices directly into `moonshine`'s 48-byte GPU vertex buffer.
/// Optional pointers (`tangents`, `colors`, `uv0`, `uv1`, `uv2`) default cleanly when null.
pub export fn dm_zig_pack_moonshine_vertices(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    nx: [*]const f32,
    ny: [*]const f32,
    nz: [*]const f32,
    tangents_xyzw: ?[*]const f32,
    colors_rgba: ?[*]const f32,
    uv0: ?[*]const f32,
    uv1: ?[*]const f32,
    uv2: ?[*]const f32,
    out: [*]MoonshineVertex48,
    start: usize,
    count: usize,
) callconv(.c) void {
    const default_tan: u32 = m.snorm8(1.0) | (m.snorm8(0.0) << 8) | (m.snorm8(0.0) << 16) | (m.snorm8(1.0) << 24);
    const default_col: u32 = 0xFFFFFFFF;

    var k: usize = 0;
    while (k + LANE <= count) : (k += LANE) {
        const v0 = start + k;
        const pxs: [LANE]f32 = px[v0..][0..LANE].*;
        const pys: [LANE]f32 = py[v0..][0..LANE].*;
        const pzs: [LANE]f32 = pz[v0..][0..LANE].*;
        const nxs: V8 = nx[v0..][0..LANE].*;
        const nys: V8 = ny[v0..][0..LANE].*;
        const nzs: V8 = nz[v0..][0..LANE].*;
        const octs: [LANE]u32 = m.packOctahedral8(nxs, nys, nzs);

        var tans: [LANE]u32 = @splat(default_tan);
        if (tangents_xyzw) |tp| {
            inline for (0..LANE) |lane| {
                const b = (v0 + lane) * 4;
                tans[lane] = m.packSnorm8x4(tp[b..][0..4].*);
            }
        }

        var cols: [LANE]u32 = @splat(default_col);
        if (colors_rgba) |cp| {
            inline for (0..LANE) |lane| {
                const b = (v0 + lane) * 4;
                cols[lane] = m.packUnorm8x4(cp[b..][0..4].*);
            }
        }

        if (uv1 == null and uv2 == null) {
            if (uv0) |p0| {
                inline for (0..LANE) |lane| {
                    const v = v0 + lane;
                    const uv_idx = v * 2;
                    out[v] = .{
                        .px = pxs[lane],
                        .py = pys[lane],
                        .pz = pzs[lane],
                        .oct_normal = octs[lane],
                        .snorm8_tangent = tans[lane],
                        .unorm8_color = cols[lane],
                        .uv0_u = p0[uv_idx],
                        .uv0_v = p0[uv_idx + 1],
                        .uv1_u = 0.0,
                        .uv1_v = 0.0,
                        .uv2_u = 0.0,
                        .uv2_v = 0.0,
                    };
                }
            } else {
                inline for (0..LANE) |lane| {
                    const v = v0 + lane;
                    out[v] = .{
                        .px = pxs[lane],
                        .py = pys[lane],
                        .pz = pzs[lane],
                        .oct_normal = octs[lane],
                        .snorm8_tangent = tans[lane],
                        .unorm8_color = cols[lane],
                        .uv0_u = 0.0,
                        .uv0_v = 0.0,
                        .uv1_u = 0.0,
                        .uv1_v = 0.0,
                        .uv2_u = 0.0,
                        .uv2_v = 0.0,
                    };
                }
            }
        } else {
            inline for (0..LANE) |lane| {
                const v = v0 + lane;
                const uv_idx = v * 2;
                const t_u0, const t_v0 = if (uv0) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };
                const t_u1, const t_v1 = if (uv1) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };
                const t_u2, const t_v2 = if (uv2) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };
                out[v] = .{
                    .px = pxs[lane],
                    .py = pys[lane],
                    .pz = pzs[lane],
                    .oct_normal = octs[lane],
                    .snorm8_tangent = tans[lane],
                    .unorm8_color = cols[lane],
                    .uv0_u = t_u0,
                    .uv0_v = t_v0,
                    .uv1_u = t_u1,
                    .uv1_v = t_v1,
                    .uv2_u = t_u2,
                    .uv2_v = t_v2,
                };
            }
        }
    }

    while (k < count) : (k += 1) {
        const v = start + k;
        const packed_n = m.packOctahedral(nx[v], ny[v], nz[v]);
        const packed_t = if (tangents_xyzw) |tp| blk: {
            const b = v * 4;
            break :blk m.packSnorm8x4(tp[b..][0..4].*);
        } else default_tan;
        const packed_c = if (colors_rgba) |cp| blk: {
            const b = v * 4;
            break :blk m.packUnorm8x4(cp[b..][0..4].*);
        } else default_col;

        const uv_idx = v * 2;
        const t_u0, const t_v0 = if (uv0) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };
        const t_u1, const t_v1 = if (uv1) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };
        const t_u2, const t_v2 = if (uv2) |p| .{ p[uv_idx], p[uv_idx + 1] } else .{ @as(f32, 0.0), @as(f32, 0.0) };

        out[v] = .{
            .px = px[v],
            .py = py[v],
            .pz = pz[v],
            .oct_normal = packed_n,
            .snorm8_tangent = packed_t,
            .unorm8_color = packed_c,
            .uv0_u = t_u0,
            .uv0_v = t_v0,
            .uv1_u = t_u1,
            .uv1_v = t_v1,
            .uv2_u = t_u2,
            .uv2_v = t_v2,
        };
    }
}
