pub const math = @import("math.zig");
pub const simd_sculpt = @import("simd_sculpt.zig");
pub const simd_normals = @import("simd_normals.zig");
pub const simd_bvh = @import("simd_bvh.zig");
pub const simd_skinning = @import("simd_skinning.zig");
pub const topo_ops = @import("topo_ops.zig");

comptime {
    // Force export of all C ABI symbols across Zig kernel modules.
    _ = simd_sculpt;
    _ = simd_normals;
    _ = simd_bvh;
    _ = simd_skinning;
    _ = topo_ops;
}

pub export fn dm_zig_abi_version() callconv(.c) u32 {
    return 1;
}
