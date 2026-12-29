/// Bone affine 3x4 row-major matrix (12 floats per bone) for Linear Blend Skinning.
pub const BoneMat3x4 = extern struct {
    m00: f32,
    m01: f32,
    m02: f32,
    tx: f32,
    m10: f32,
    m11: f32,
    m12: f32,
    ty: f32,
    m20: f32,
    m21: f32,
    m22: f32,
    tz: f32,
};

/// Dual quaternion `(real: xyzw, dual: xyzw)` for volume-preserving Dual-Quaternion Skinning (DQS).
pub const DualQuat = extern struct {
    rx: f32,
    ry: f32,
    rz: f32,
    rw: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    dw: f32,
};

/// 4-influence Linear Blend Skinning over SoA rest positions and normals.
pub export fn dm_zig_lbs_deform(
    rest_px: [*]const f32,
    rest_py: [*]const f32,
    rest_pz: [*]const f32,
    rest_nx: [*]const f32,
    rest_ny: [*]const f32,
    rest_nz: [*]const f32,
    bone_indices: [*]const u16, // 4 u16 per vertex
    bone_weights: [*]const f32, // 4 f32 per vertex
    bones: [*]const BoneMat3x4,
    out_px: [*]f32,
    out_py: [*]f32,
    out_pz: [*]f32,
    out_nx: [*]f32,
    out_ny: [*]f32,
    out_nz: [*]f32,
    start: usize,
    count: usize,
) callconv(.c) void {
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const v = start + k;
        const base = v * 4;

        const rpx = rest_px[v];
        const rpy = rest_py[v];
        const rpz = rest_pz[v];
        const rnx = rest_nx[v];
        const rny = rest_ny[v];
        const rnz = rest_nz[v];

        var px: f32 = 0.0;
        var py: f32 = 0.0;
        var pz: f32 = 0.0;
        var nx: f32 = 0.0;
        var ny: f32 = 0.0;
        var nz: f32 = 0.0;

        const w0 = bone_weights[base];
        const w1 = bone_weights[base + 1];
        const w2 = bone_weights[base + 2];
        const w3 = bone_weights[base + 3];
        if (w1 == 0.0 and w2 == 0.0 and w3 == 0.0) {
            if (w0 > 0.0) {
                const b = bones[bone_indices[base]];
                px = b.m00 * rpx + b.m01 * rpy + b.m02 * rpz + b.tx;
                py = b.m10 * rpx + b.m11 * rpy + b.m12 * rpz + b.ty;
                pz = b.m20 * rpx + b.m21 * rpy + b.m22 * rpz + b.tz;
                nx = b.m00 * rnx + b.m01 * rny + b.m02 * rnz;
                ny = b.m10 * rnx + b.m11 * rny + b.m12 * rnz;
                nz = b.m20 * rnx + b.m21 * rny + b.m22 * rnz;
                if (w0 != 1.0) {
                    px *= w0;
                    py *= w0;
                    pz *= w0;
                    nx *= w0;
                    ny *= w0;
                    nz *= w0;
                }
            }
        } else {
            const ws = [4]f32{ w0, w1, w2, w3 };
            inline for (0..4) |inf| {
                const w = ws[inf];
                if (w > 0.0) {
                    const b = bones[bone_indices[base + inf]];
                    px += w * (b.m00 * rpx + b.m01 * rpy + b.m02 * rpz + b.tx);
                    py += w * (b.m10 * rpx + b.m11 * rpy + b.m12 * rpz + b.ty);
                    pz += w * (b.m20 * rpx + b.m21 * rpy + b.m22 * rpz + b.tz);
                    nx += w * (b.m00 * rnx + b.m01 * rny + b.m02 * rnz);
                    ny += w * (b.m10 * rnx + b.m11 * rny + b.m12 * rnz);
                    nz += w * (b.m20 * rnx + b.m21 * rny + b.m22 * rnz);
                }
            }
        }

        const nlen_sq = nx * nx + ny * ny + nz * nz;
        if (nlen_sq > 1e-20) {
            const inv = 1.0 / @sqrt(nlen_sq);
            nx *= inv;
            ny *= inv;
            nz *= inv;
        } else {
            nx = rnx;
            ny = rny;
            nz = rnz;
        }

        out_px[v] = px;
        out_py[v] = py;
        out_pz[v] = pz;
        out_nx[v] = nx;
        out_ny[v] = ny;
        out_nz[v] = nz;
    }
}

/// 4-influence Dual-Quaternion Skinning (hemisphere-aligned for zero candy-wrapper twist collapse).
pub export fn dm_zig_dqs_deform(
    rest_px: [*]const f32,
    rest_py: [*]const f32,
    rest_pz: [*]const f32,
    rest_nx: [*]const f32,
    rest_ny: [*]const f32,
    rest_nz: [*]const f32,
    bone_indices: [*]const u16,
    bone_weights: [*]const f32,
    bones: [*]const DualQuat,
    out_px: [*]f32,
    out_py: [*]f32,
    out_pz: [*]f32,
    out_nx: [*]f32,
    out_ny: [*]f32,
    out_nz: [*]f32,
    start: usize,
    count: usize,
) callconv(.c) void {
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const v = start + k;
        const base = v * 4;

        const w0 = bone_weights[base];
        const w1 = bone_weights[base + 1];
        const w2 = bone_weights[base + 2];
        const w3 = bone_weights[base + 3];

        var brx: f32 = 0.0;
        var bry: f32 = 0.0;
        var brz: f32 = 0.0;
        var brw: f32 = 0.0;
        var bdx: f32 = 0.0;
        var bdy: f32 = 0.0;
        var bdz: f32 = 0.0;
        var bdw: f32 = 0.0;

        if (w1 == 0.0 and w2 == 0.0 and w3 == 0.0) {
            if (w0 > 0.0) {
                const q0 = bones[bone_indices[base]];
                brx = q0.rx;
                bry = q0.ry;
                brz = q0.rz;
                brw = q0.rw;
                bdx = q0.dx;
                bdy = q0.dy;
                bdz = q0.dz;
                bdw = q0.dw;
            }
        } else {
            const q0 = bones[bone_indices[base]];
            const ws = [4]f32{ w0, w1, w2, w3 };
            inline for (0..4) |inf| {
                var w = ws[inf];
                if (w > 0.0) {
                    const q = if (inf == 0) q0 else bones[bone_indices[base + inf]];
                    if (inf > 0) {
                        const dot = q0.rx * q.rx + q0.ry * q.ry + q0.rz * q.rz + q0.rw * q.rw;
                        if (dot < 0.0) w = -w;
                    }
                    brx += w * q.rx;
                    bry += w * q.ry;
                    brz += w * q.rz;
                    brw += w * q.rw;
                    bdx += w * q.dx;
                    bdy += w * q.dy;
                    bdz += w * q.dz;
                    bdw += w * q.dw;
                }
            }
        }

        const rlen_sq = brx * brx + bry * bry + brz * brz + brw * brw;
        if (@abs(rlen_sq - 1.0) > 1e-6 and rlen_sq > 1e-20) {
            const inv_len = 1.0 / @sqrt(rlen_sq);
            brx *= inv_len;
            bry *= inv_len;
            brz *= inv_len;
            brw *= inv_len;
            bdx *= inv_len;
            bdy *= inv_len;
            bdz *= inv_len;
            bdw *= inv_len;
        }

        // Extract translation t = 2 * (dual * conj(real))
        const tx = 2.0 * (bdx * brw - bdw * brx + bdy * brz - bdz * bry);
        const ty = 2.0 * (bdy * brw - bdw * bry + bdz * brx - bdx * brz);
        const tz = 2.0 * (bdz * brw - bdw * brz + bdx * bry - bdy * brx);

        // Rotate rest position: p' = p + 2 * cross(q.xyz, cross(q.xyz, p) + q.w * p) + t
        const rpx = rest_px[v];
        const rpy = rest_py[v];
        const rpz = rest_pz[v];
        const cx1 = bry * rpz - brz * rpy + brw * rpx;
        const cy1 = brz * rpx - brx * rpz + brw * rpy;
        const cz1 = brx * rpy - bry * rpx + brw * rpz;
        out_px[v] = rpx + 2.0 * (bry * cz1 - brz * cy1) + tx;
        out_py[v] = rpy + 2.0 * (brz * cx1 - brx * cz1) + ty;
        out_pz[v] = rpz + 2.0 * (brx * cy1 - bry * cx1) + tz;

        const rnx = rest_nx[v];
        const rny = rest_ny[v];
        const rnz = rest_nz[v];
        const nx1 = bry * rnz - brz * rny + brw * rnx;
        const ny1 = brz * rnx - brx * rnz + brw * rny;
        const nz1 = brx * rny - bry * rnx + brw * rnz;
        out_nx[v] = rnx + 2.0 * (bry * nz1 - brz * ny1);
        out_ny[v] = rny + 2.0 * (brz * nx1 - brx * nz1);
        out_nz[v] = rnz + 2.0 * (brx * ny1 - bry * nx1);
    }
}
