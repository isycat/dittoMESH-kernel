const builtin = @import("builtin");

pub const LANE: usize = 8;
pub const V8 = @Vector(LANE, f32);
pub const B8 = @Vector(LANE, bool);

pub const ZERO8: V8 = @splat(0.0);
pub const ONE8: V8 = @splat(1.0);
pub const TWO8: V8 = @splat(2.0);
pub const THREE8: V8 = @splat(3.0);
pub const EPS8: V8 = @splat(1e-20);

/// Brush falloff curve modes matching `FalloffCurve` in Rust & C ABI.
pub const FALLOFF_SMOOTH: u32 = 0;
pub const FALLOFF_SPHERE: u32 = 1;
pub const FALLOFF_ROOT: u32 = 2;
pub const FALLOFF_SHARP: u32 = 3;
pub const FALLOFF_LINEAR: u32 = 4;
pub const FALLOFF_CONSTANT: u32 = 5;

/// Counts true lanes in an 8-wide boolean vector via a single bitmask + popcnt.
pub inline fn countMask8(mask: B8) u32 {
    return @popCount(@as(u8, @bitCast(mask)));
}

/// Evaluates 8 brush falloff weights in SIMD for `dist_sq` in `[0, radius_sq]`.
/// Bits `0..7` of `curve` select `FalloffCurve`; bits `8..15` optionally encode hardness `0..255` (`0.0..1.0`).
/// Values with `dist_sq >= radius_sq` evaluate strictly to `0.0`.
pub inline fn evalFalloff8(dist_sq: V8, inv_radius_sq: V8, curve: u32) V8 {
    const raw_t_sq = @min(ONE8, dist_sq * inv_radius_sq);
    const inside: B8 = raw_t_sq < ONE8;
    if (@as(u8, @bitCast(inside)) == 0) return ZERO8;
    const base_curve = curve & 0xFF;
    const hard_u8 = (curve >> 8) & 0xFF;
    if (base_curve == FALLOFF_CONSTANT) {
        return @select(f32, inside, ONE8, ZERO8);
    }
    if (base_curve == FALLOFF_SPHERE) {
        const t_sq: V8 = if (hard_u8 == 0)
            raw_t_sq
        else if (hard_u8 >= 254)
            ZERO8
        else blk: {
            const h_s = @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0);
            const h: V8 = @splat(h_s);
            const inv_span: V8 = @splat(1.0 / (1.0 - h_s));
            const t_eff = @max(ZERO8, (@sqrt(@max(ZERO8, raw_t_sq)) - h) * inv_span);
            break :blk t_eff * t_eff;
        };
        return @select(f32, inside, @sqrt(@max(ZERO8, ONE8 - t_sq)), ZERO8);
    }
    const t: V8 = if (hard_u8 == 0)
        @sqrt(@max(ZERO8, raw_t_sq))
    else if (hard_u8 >= 254)
        ZERO8
    else blk: {
        const h_s = @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0);
        const h: V8 = @splat(h_s);
        const inv_span: V8 = @splat(1.0 / (1.0 - h_s));
        break :blk @max(ZERO8, (@sqrt(@max(ZERO8, raw_t_sq)) - h) * inv_span);
    };
    const raw: V8 = switch (base_curve) {
        FALLOFF_ROOT => ONE8 - @sqrt(t),
        FALLOFF_SHARP => blk: {
            const omt = ONE8 - t;
            break :blk omt * omt;
        },
        FALLOFF_LINEAR => ONE8 - t,
        else => blk: {
            // Smooth cubic Hermite: 1 - 3t^2 + 2t^3 = (1 - t)^2 * (1 + 2t)
            const omt = ONE8 - t;
            break :blk omt * omt * (ONE8 + TWO8 * t);
        },
    };
    return @select(f32, inside, raw, ZERO8);
}

/// Scalar brush falloff for tail elements (< 8 vertices).
pub inline fn evalFalloffScalar(dist_sq: f32, inv_radius_sq: f32, curve: u32) f32 {
    const raw_t_sq = dist_sq * inv_radius_sq;
    if (raw_t_sq >= 1.0) return 0.0;
    const base_curve = curve & 0xFF;
    const hard_u8 = (curve >> 8) & 0xFF;
    if (base_curve == FALLOFF_CONSTANT) return 1.0;
    if (base_curve == FALLOFF_SPHERE) {
        const t_sq: f32 = if (hard_u8 == 0)
            raw_t_sq
        else if (hard_u8 >= 254)
            0.0
        else blk: {
            const h = @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0);
            const t_eff = @max(0.0, (@sqrt(@max(0.0, raw_t_sq)) - h) / (1.0 - h));
            break :blk t_eff * t_eff;
        };
        return @sqrt(@max(0.0, 1.0 - t_sq));
    }
    const t: f32 = if (hard_u8 == 0)
        @sqrt(@max(0.0, raw_t_sq))
    else if (hard_u8 >= 254)
        0.0
    else blk: {
        const h = @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0);
        break :blk @max(0.0, (@sqrt(@max(0.0, raw_t_sq)) - h) / (1.0 - h));
    };
    return switch (base_curve) {
        FALLOFF_ROOT => 1.0 - @sqrt(t),
        FALLOFF_SHARP => blk: {
            const omt = 1.0 - t;
            break :blk omt * omt;
        },
        FALLOFF_LINEAR => 1.0 - t,
        else => blk: {
            const omt = 1.0 - t;
            break :blk omt * omt * (1.0 + 2.0 * t);
        },
    };
}

/// Octahedral encoding of a unit normal into 2x snorm16 packed in u32 (y fold axis),
/// bit-compatible with `moonshine.render.MeshData.packOctahedral`.
pub inline fn packOctahedral(x: f32, y: f32, z: f32) u32 {
    const s = @abs(x) + @abs(y) + @abs(z);
    if (s < 1e-12) return 0;
    const inv_s = 1.0 / s;
    var px = x * inv_s;
    var pz = z * inv_s;
    if (y * inv_s < 0.0) {
        const fx = (1.0 - @abs(pz)) * (if (px >= 0.0) @as(f32, 1.0) else @as(f32, -1.0));
        const fz = (1.0 - @abs(px)) * (if (pz >= 0.0) @as(f32, 1.0) else @as(f32, -1.0));
        px = fx;
        pz = fz;
    }
    return snorm16(px) | (snorm16(pz) << 16);
}

pub inline fn snorm16(v: f32) u32 {
    const clamped = @max(-1.0, @min(1.0, v));
    const q: i32 = @intFromFloat(@round(clamped * 32767.0));
    return @as(u32, @bitCast(q)) & 0xFFFF;
}

pub inline fn snorm8(v: f32) u32 {
    const clamped = @max(-1.0, @min(1.0, v));
    const q: i32 = @intFromFloat(@round(clamped * 127.0));
    return @as(u32, @bitCast(q)) & 0xFF;
}

pub inline fn unorm8(v: f32) u32 {
    const clamped = @max(0.0, @min(1.0, v));
    const q: u32 = @intFromFloat(@round(clamped * 255.0));
    return q & 0xFF;
}

/// Packs 8 unit normals into 8x octahedral snorm16x2 u32 values in 8-wide SIMD,
/// bit-compatible with `packOctahedral`.
pub inline fn packOctahedral8(x: V8, y: V8, z: V8) @Vector(LANE, u32) {
    const U8 = @Vector(LANE, u32);
    const I8 = @Vector(LANE, i32);
    const s = @abs(x) + @abs(y) + @abs(z);
    const valid: B8 = s >= @as(V8, @splat(1e-12));
    const inv_s = ONE8 / @select(f32, valid, s, ONE8);
    const px0 = x * inv_s;
    const py0 = y * inv_s;
    const pz0 = z * inv_s;
    const fold: B8 = py0 < ZERO8;
    const neg_one: V8 = @splat(-1.0);
    const sx = @select(f32, px0 >= ZERO8, ONE8, neg_one);
    const sz = @select(f32, pz0 >= ZERO8, ONE8, neg_one);
    const px = @select(f32, fold, (ONE8 - @abs(pz0)) * sx, px0);
    const pz = @select(f32, fold, (ONE8 - @abs(px0)) * sz, pz0);
    const scale: V8 = @splat(32767.0);
    const cx = @max(neg_one, @min(ONE8, px));
    const cz = @max(neg_one, @min(ONE8, pz));
    const qx_i: I8 = @intFromFloat(@round(cx * scale));
    const qz_i: I8 = @intFromFloat(@round(cz * scale));
    const mask16: U8 = @splat(0xFFFF);
    const shift16: @Vector(LANE, u5) = @splat(16);
    const qx_u: U8 = @as(U8, @bitCast(qx_i)) & mask16;
    const qz_u: U8 = @as(U8, @bitCast(qz_i)) & mask16;
    const packed_v: U8 = qx_u | (qz_u << shift16);
    return @select(u32, valid, packed_v, @as(U8, @splat(0)));
}

/// Packs 4 f32 values in `[-1, 1]` into 4x snorm8 in a single u32.
pub inline fn packSnorm8x4(v: @Vector(4, f32)) u32 {
    const neg_one: @Vector(4, f32) = @splat(-1.0);
    const one: @Vector(4, f32) = @splat(1.0);
    const scale: @Vector(4, f32) = @splat(127.0);
    const clamped = @max(neg_one, @min(one, v));
    const q: @Vector(4, i32) = @intFromFloat(@round(clamped * scale));
    if (comptime builtin.cpu.arch.endian() == .little) {
        const b: @Vector(4, i8) = @intCast(q);
        return @bitCast(b);
    } else {
        const u: [4]u32 = @bitCast(q);
        return (u[0] & 0xFF) | ((u[1] & 0xFF) << 8) | ((u[2] & 0xFF) << 16) | ((u[3] & 0xFF) << 24);
    }
}

/// Packs 4 f32 values in `[0, 1]` into 4x unorm8 in a single u32.
pub inline fn packUnorm8x4(v: @Vector(4, f32)) u32 {
    const zero: @Vector(4, f32) = @splat(0.0);
    const one: @Vector(4, f32) = @splat(1.0);
    const scale: @Vector(4, f32) = @splat(255.0);
    const clamped = @max(zero, @min(one, v));
    const q: @Vector(4, u32) = @intFromFloat(@round(clamped * scale));
    if (comptime builtin.cpu.arch.endian() == .little) {
        const b: @Vector(4, u8) = @intCast(q);
        return @bitCast(b);
    } else {
        const u: [4]u32 = q;
        return (u[0] & 0xFF) | ((u[1] & 0xFF) << 8) | ((u[2] & 0xFF) << 16) | ((u[3] & 0xFF) << 24);
    }
}
