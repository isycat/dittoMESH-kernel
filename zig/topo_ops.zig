pub const NONE: u32 = 0xFFFFFFFF;

/// Batch-computes n-gon face centroids and unit Newell normals over compact half-edge loops.
/// Zero heap allocation, flat u32 array indexing (no pointer chasing).
pub export fn dm_zig_topo_face_centroids_normals(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    face_first_he: [*]const u32,
    he_origin: [*]const u32,
    he_next: [*]const u32,
    face_count: usize,
    out_cx: [*]f32,
    out_cy: [*]f32,
    out_cz: [*]f32,
    out_nx: [*]f32,
    out_ny: [*]f32,
    out_nz: [*]f32,
) callconv(.c) void {
    var f: usize = 0;
    while (f < face_count) : (f += 1) {
        const start_he = face_first_he[f];
        if (start_he == NONE) {
            out_cx[f] = 0.0;
            out_cy[f] = 0.0;
            out_cz[f] = 0.0;
            out_nx[f] = 0.0;
            out_ny[f] = 1.0;
            out_nz[f] = 0.0;
            continue;
        }
        var he = start_he;
        var sx: f32 = 0.0;
        var sy: f32 = 0.0;
        var sz: f32 = 0.0;
        var nx: f32 = 0.0;
        var ny: f32 = 0.0;
        var nz: f32 = 0.0;
        var n_verts: u32 = 0;

        while (true) {
            const nxt = he_next[he];
            const v0 = he_origin[he];
            const v1 = he_origin[nxt];
            const x0 = px[v0];
            const y0 = py[v0];
            const z0 = pz[v0];
            const x1 = px[v1];
            const y1 = py[v1];
            const z1 = pz[v1];

            sx += x0;
            sy += y0;
            sz += z0;

            // Newell's method for robust n-gon normals.
            nx += (y0 - y1) * (z0 + z1);
            ny += (z0 - z1) * (x0 + x1);
            nz += (x0 - x1) * (y0 + y1);

            n_verts += 1;
            he = nxt;
            if (he == start_he or he == NONE or n_verts > 65535) break;
        }

        const inv_n = if (n_verts > 0) 1.0 / @as(f32, @floatFromInt(n_verts)) else 0.0;
        out_cx[f] = sx * inv_n;
        out_cy[f] = sy * inv_n;
        out_cz[f] = sz * inv_n;

        const len_sq = nx * nx + ny * ny + nz * nz;
        if (len_sq > 1e-20) {
            const inv_len = 1.0 / @sqrt(len_sq);
            out_nx[f] = nx * inv_len;
            out_ny[f] = ny * inv_len;
            out_nz[f] = nz * inv_len;
        } else {
            out_nx[f] = 0.0;
            out_ny[f] = 1.0;
            out_nz[f] = 0.0;
        }
    }
}

/// Evaluates Catmull-Clark subdivided positions for all original vertices, edges, and faces.
/// - `face_pt`: already filled with face centroids (`face_count`).
/// - Computes `edge_pt` (`edge_count`) and updated `vert_pt` (`vert_count`) with boundary preservation.
pub export fn dm_zig_catmull_clark_positions(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    vert_count: usize,
    edge_v0: [*]const u32,
    edge_v1: [*]const u32,
    edge_f0: [*]const u32,
    edge_f1: [*]const u32,
    edge_crease: ?[*]const f32,
    edge_count: usize,
    face_px: [*]const f32,
    face_py: [*]const f32,
    face_pz: [*]const f32,
    out_edge_px: [*]f32,
    out_edge_py: [*]f32,
    out_edge_pz: [*]f32,
    out_vert_px: [*]f32,
    out_vert_py: [*]f32,
    out_vert_pz: [*]f32,
    // Caller-provided scratch arrays of length `vert_count` (zero heap allocation!)
    scratch_fx: [*]f32,
    scratch_fy: [*]f32,
    scratch_fz: [*]f32,
    scratch_fcount: [*]u32,
    scratch_rx: [*]f32,
    scratch_ry: [*]f32,
    scratch_rz: [*]f32,
    scratch_ecount: [*]u32,
    scratch_bx: [*]f32,
    scratch_by: [*]f32,
    scratch_bz: [*]f32,
    scratch_bcount: [*]u32,
) callconv(.c) void {
    var v: usize = 0;
    while (v < vert_count) : (v += 1) {
        scratch_fx[v] = 0.0;
        scratch_fy[v] = 0.0;
        scratch_fz[v] = 0.0;
        scratch_fcount[v] = 0;
        scratch_rx[v] = 0.0;
        scratch_ry[v] = 0.0;
        scratch_rz[v] = 0.0;
        scratch_ecount[v] = 0;
        scratch_bx[v] = 0.0;
        scratch_by[v] = 0.0;
        scratch_bz[v] = 0.0;
        scratch_bcount[v] = 0;
    }

    // Pass 1: Edge points + accumulate edge midpoints and incident face points onto endpoints.
    var e: usize = 0;
    while (e < edge_count) : (e += 1) {
        const v0 = edge_v0[e];
        const v1 = edge_v1[e];
        if (v0 == NONE or v1 == NONE) continue;

        const mx = 0.5 * (px[v0] + px[v1]);
        const my = 0.5 * (py[v0] + py[v1]);
        const mz = 0.5 * (pz[v0] + pz[v1]);

        const f0 = edge_f0[e];
        const f1 = edge_f1[e];
        const crease = if (edge_crease) |ec| ec[e] else 0.0;
        const is_boundary = (f0 == NONE) or (f1 == NONE);

        if (is_boundary or crease >= 1.0) {
            out_edge_px[e] = mx;
            out_edge_py[e] = my;
            out_edge_pz[e] = mz;
            scratch_bx[v0] += mx;
            scratch_by[v0] += my;
            scratch_bz[v0] += mz;
            scratch_bcount[v0] += 1;
            scratch_bx[v1] += mx;
            scratch_by[v1] += my;
            scratch_bz[v1] += mz;
            scratch_bcount[v1] += 1;
        } else {
            const smooth_x = 0.25 * (px[v0] + px[v1] + face_px[f0] + face_px[f1]);
            const smooth_y = 0.25 * (py[v0] + py[v1] + face_py[f0] + face_py[f1]);
            const smooth_z = 0.25 * (pz[v0] + pz[v1] + face_pz[f0] + face_pz[f1]);
            out_edge_px[e] = smooth_x + (mx - smooth_x) * crease;
            out_edge_py[e] = smooth_y + (my - smooth_y) * crease;
            out_edge_pz[e] = smooth_z + (mz - smooth_z) * crease;
        }

        // Accumulate R (average of edge midpoints around v).
        scratch_rx[v0] += mx;
        scratch_ry[v0] += my;
        scratch_rz[v0] += mz;
        scratch_ecount[v0] += 1;
        scratch_rx[v1] += mx;
        scratch_ry[v1] += my;
        scratch_rz[v1] += mz;
        scratch_ecount[v1] += 1;

        // Each interior face incident to vertex v is shared by exactly 2 edges around v;
        // accumulating both f0 and f1 per edge gives 2 * sum(F) and 2 * count(F), whose ratio is exact!
        if (f0 != NONE) {
            scratch_fx[v0] += face_px[f0];
            scratch_fy[v0] += face_py[f0];
            scratch_fz[v0] += face_pz[f0];
            scratch_fcount[v0] += 1;
            scratch_fx[v1] += face_px[f0];
            scratch_fy[v1] += face_py[f0];
            scratch_fz[v1] += face_pz[f0];
            scratch_fcount[v1] += 1;
        }
        if (f1 != NONE) {
            scratch_fx[v0] += face_px[f1];
            scratch_fy[v0] += face_py[f1];
            scratch_fz[v0] += face_pz[f1];
            scratch_fcount[v0] += 1;
            scratch_fx[v1] += face_px[f1];
            scratch_fy[v1] += face_py[f1];
            scratch_fz[v1] += face_pz[f1];
            scratch_fcount[v1] += 1;
        }
    }

    // Pass 2: Original vertex stencil: (F + 2R + (n - 3)P) / n, or boundary rule (B0 + B1 + 6P) / 8.
    v = 0;
    while (v < vert_count) : (v += 1) {
        const bc = scratch_bcount[v];
        if (bc == 2) {
            // Smooth boundary crease rule: (m0 + m1 + 2*P) / 4 = (0.5*(P+v0) + 0.5*(P+v1) + 2*P)/4 = (v0 + v1 + 6P)/8
            out_vert_px[v] = 0.25 * (scratch_bx[v] + 2.0 * px[v]);
            out_vert_py[v] = 0.25 * (scratch_by[v] + 2.0 * py[v]);
            out_vert_pz[v] = 0.25 * (scratch_bz[v] + 2.0 * pz[v]);
        } else if (bc >= 3) {
            // Sharp corner vertex stays pinned.
            out_vert_px[v] = px[v];
            out_vert_py[v] = py[v];
            out_vert_pz[v] = pz[v];
        } else {
            const n = scratch_ecount[v];
            const fc = scratch_fcount[v];
            if (n >= 3 and fc > 0) {
                const nf = @as(f32, @floatFromInt(n));
                const inv_n = 1.0 / nf;
                const inv_fc = 1.0 / @as(f32, @floatFromInt(fc));
                const fx = scratch_fx[v] * inv_fc;
                const fy = scratch_fy[v] * inv_fc;
                const fz = scratch_fz[v] * inv_fc;
                const rx = scratch_rx[v] * inv_n;
                const ry = scratch_ry[v] * inv_n;
                const rz = scratch_rz[v] * inv_n;
                out_vert_px[v] = (fx + 2.0 * rx + (nf - 3.0) * px[v]) * inv_n;
                out_vert_py[v] = (fy + 2.0 * ry + (nf - 3.0) * py[v]) * inv_n;
                out_vert_pz[v] = (fz + 2.0 * rz + (nf - 3.0) * pz[v]) * inv_n;
            } else {
                out_vert_px[v] = px[v];
                out_vert_py[v] = py[v];
                out_vert_pz[v] = pz[v];
            }
        }
    }
}

/// Whether the triangle `a b c` is wound around `normal`.
inline fn turns(px: [*]const f32, py: [*]const f32, pz: [*]const f32, a: u32, b: u32, c: u32, normal: [3]f32) bool {
    const ux = px[b] - px[a];
    const uy = py[b] - py[a];
    const uz = pz[b] - pz[a];
    const vx = px[c] - px[a];
    const vy = py[c] - py[a];
    const vz = pz[c] - pz[a];
    return (uy * vz - uz * vy) * normal[0] + (uz * vx - ux * vz) * normal[1] + (ux * vy - uy * vx) * normal[2] > 0.0;
}

/// Ear-clipping triangulation for an arbitrary simple 3D n-gon (projected to its dominant Newell plane).
/// Writes `(vert_count - 2) * 3` vertex indices to `out_tris` and returns triangle count.
/// Uses caller-provided `scratch_ring` (`len >= vert_count`) for zero heap allocation.
pub export fn dm_zig_triangulate_ngon(
    px: [*]const f32,
    py: [*]const f32,
    pz: [*]const f32,
    poly_verts: [*]const u32,
    vert_count: usize,
    nx: f32,
    ny: f32,
    nz: f32,
    scratch_ring: [*]u32,
    out_tris: [*]u32,
) callconv(.c) u32 {
    if (vert_count < 3) return 0;
    if (vert_count == 3) {
        out_tris[0] = poly_verts[0];
        out_tris[1] = poly_verts[1];
        out_tris[2] = poly_verts[2];
        return 1;
    }
    if (vert_count == 4) {
        // The shorter diagonal gives the better triangles, but the one of a quad with a notch must start there.
        const a = poly_verts[0];
        const b = poly_verts[1];
        const c = poly_verts[2];
        const d = poly_verts[3];
        const d_ac = sqDist(px, py, pz, a, c);
        const d_bd = sqDist(px, py, pz, b, d);
        const normal = [3]f32{ nx, ny, nz };
        const ac_fits = turns(px, py, pz, a, b, c, normal) and turns(px, py, pz, a, c, d, normal);
        const bd_fits = turns(px, py, pz, a, b, d, normal) and turns(px, py, pz, b, c, d, normal);
        if (if (ac_fits == bd_fits) d_ac <= d_bd else ac_fits) {
            out_tris[0] = a;
            out_tris[1] = b;
            out_tris[2] = c;
            out_tris[3] = a;
            out_tris[4] = c;
            out_tris[5] = d;
        } else {
            out_tris[0] = a;
            out_tris[1] = b;
            out_tris[2] = d;
            out_tris[3] = b;
            out_tris[4] = c;
            out_tris[5] = d;
        }
        return 2;
    }

    // Project onto dominant axis plane (drop largest normal component).
    const anx = @abs(nx);
    const any = @abs(ny);
    const anz = @abs(nz);
    const drop_axis: u2 = if (anx >= any and anx >= anz) 0 else if (any >= anz) 1 else 2;
    const sign: f32 = switch (drop_axis) {
        0 => if (nx >= 0.0) 1.0 else -1.0,
        1 => if (ny >= 0.0) -1.0 else 1.0, // (x, z) right-handedness when dropping y
        else => if (nz >= 0.0) 1.0 else -1.0,
    };

    var rem: usize = vert_count;
    for (0..vert_count) |k| scratch_ring[k] = poly_verts[k];

    var tri_out: u32 = 0;
    var guard: usize = vert_count * vert_count;
    while (rem > 3 and guard > 0) {
        guard -= 1;
        var clipped = false;
        var i: usize = 0;
        while (i < rem) : (i += 1) {
            const prev_i = if (i == 0) rem - 1 else i - 1;
            const next_i = if (i + 1 == rem) 0 else i + 1;
            const a = scratch_ring[prev_i];
            const b = scratch_ring[i];
            const c = scratch_ring[next_i];

            const ax = projU(px, py, a, drop_axis);
            const ay = projV(py, pz, a, drop_axis);
            const bx = projU(px, py, b, drop_axis);
            const by = projV(py, pz, b, drop_axis);
            const cx = projU(px, py, c, drop_axis);
            const cy = projV(py, pz, c, drop_axis);

            const cross = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) * sign;
            if (cross <= 1e-12) continue;

            var contains_other = false;
            var j: usize = 0;
            while (j < rem) : (j += 1) {
                if (j == prev_i or j == i or j == next_i) continue;
                const p = scratch_ring[j];
                const pu = projU(px, py, p, drop_axis);
                const pv = projV(py, pz, p, drop_axis);
                if (pointInTri2D(pu, pv, ax, ay, bx, by, cx, cy, sign)) {
                    contains_other = true;
                    break;
                }
            }
            if (!contains_other) {
                const base = @as(usize, tri_out) * 3;
                out_tris[base] = a;
                out_tris[base + 1] = b;
                out_tris[base + 2] = c;
                tri_out += 1;
                var m_idx = i;
                while (m_idx + 1 < rem) : (m_idx += 1) {
                    scratch_ring[m_idx] = scratch_ring[m_idx + 1];
                }
                rem -= 1;
                clipped = true;
                break;
            }
        }
        if (!clipped) {
            // Degenerate/collinear fallback: clip first remaining vertex to guarantee termination.
            const base = @as(usize, tri_out) * 3;
            out_tris[base] = scratch_ring[rem - 1];
            out_tris[base + 1] = scratch_ring[0];
            out_tris[base + 2] = scratch_ring[1];
            tri_out += 1;
            var m_idx: usize = 0;
            while (m_idx + 1 < rem) : (m_idx += 1) {
                scratch_ring[m_idx] = scratch_ring[m_idx + 1];
            }
            rem -= 1;
        }
    }

    if (rem == 3) {
        const base = @as(usize, tri_out) * 3;
        out_tris[base] = scratch_ring[0];
        out_tris[base + 1] = scratch_ring[1];
        out_tris[base + 2] = scratch_ring[2];
        tri_out += 1;
    }

    return tri_out;
}

inline fn sqDist(px: [*]const f32, py: [*]const f32, pz: [*]const f32, a: u32, b: u32) f32 {
    const dx = px[a] - px[b];
    const dy = py[a] - py[b];
    const dz = pz[a] - pz[b];
    return dx * dx + dy * dy + dz * dz;
}

inline fn projU(px: [*]const f32, py: [*]const f32, v: u32, drop_axis: u2) f32 {
    return switch (drop_axis) {
        0 => py[v],
        else => px[v],
    };
}

inline fn projV(py: [*]const f32, pz: [*]const f32, v: u32, drop_axis: u2) f32 {
    return switch (drop_axis) {
        0, 1 => pz[v],
        else => py[v],
    };
}

inline fn pointInTri2D(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, sign: f32) bool {
    const c1 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * sign;
    const c2 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * sign;
    const c3 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * sign;
    return c1 >= 0.0 and c2 >= 0.0 and c3 >= 0.0;
}
