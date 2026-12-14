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

/// Evaluates 8 brush falloff weights in SIMD for `dist_sq` in `[0, radius_sq]`.
/// Bits `0..7` of `curve` select `FalloffCurve`; bits `8..15` optionally encode hardness `0..255` (`0.0..1.0`).
/// Values with `dist_sq >= radius_sq` evaluate strictly to `0.0`.
pub inline fn evalFalloff8(dist_sq: V8, inv_radius_sq: V8, curve: u32) V8 {
    const raw_t_sq = @min(ONE8, dist_sq * inv_radius_sq);
    const inside: B8 = raw_t_sq < ONE8;
    const base_curve = curve & 0xFF;
    const hard_u8 = (curve >> 8) & 0xFF;
    const t_sq: V8 = if (hard_u8 == 0)
        raw_t_sq
    else if (hard_u8 >= 254)
        ZERO8
    else blk: {
        const h: V8 = @splat(@as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0));
        const inv_span: V8 = @splat(1.0 / (1.0 - @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0)));
        const t = @sqrt(@max(ZERO8, raw_t_sq));
        const t_eff = @max(ZERO8, (t - h) * inv_span);
        break :blk t_eff * t_eff;
    };
    const raw: V8 = switch (base_curve) {
        FALLOFF_SPHERE => @sqrt(@max(ZERO8, ONE8 - t_sq)),
        FALLOFF_ROOT => blk: {
            const t = @sqrt(@max(ZERO8, t_sq));
            break :blk ONE8 - @sqrt(t);
        },
        FALLOFF_SHARP => blk: {
            const one_minus_t = ONE8 - @sqrt(@max(ZERO8, t_sq));
            break :blk one_minus_t * one_minus_t;
        },
        FALLOFF_LINEAR => ONE8 - @sqrt(@max(ZERO8, t_sq)),
        FALLOFF_CONSTANT => ONE8,
        else => blk: {
            // Smooth cubic Hermite: 1 - 3t^2 + 2t^3 = (1 - t)^2 * (1 + 2t)
            const t = @sqrt(@max(ZERO8, t_sq));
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
    const t_sq: f32 = if (hard_u8 == 0)
        raw_t_sq
    else if (hard_u8 >= 254)
        0.0
    else blk: {
        const h = @as(f32, @floatFromInt(hard_u8)) * (1.0 / 255.0);
        const t = @sqrt(@max(0.0, raw_t_sq));
        const t_eff = @max(0.0, (t - h) / (1.0 - h));
        break :blk t_eff * t_eff;
    };
    return switch (base_curve) {
        FALLOFF_SPHERE => @sqrt(@max(0.0, 1.0 - t_sq)),
        FALLOFF_ROOT => 1.0 - @sqrt(@sqrt(@max(0.0, t_sq))),
        FALLOFF_SHARP => blk: {
            const omt = 1.0 - @sqrt(@max(0.0, t_sq));
            break :blk omt * omt;
        },
        FALLOFF_LINEAR => 1.0 - @sqrt(@max(0.0, t_sq)),
        FALLOFF_CONSTANT => 1.0,
        else => blk: {
            const t = @sqrt(@max(0.0, t_sq));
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
