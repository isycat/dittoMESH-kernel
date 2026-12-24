//! Internal FFI bindings to the statically linked Zig SIMD & topology library (`zig/lib.zig`).

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZigAabbResult {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    pub modified_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZigAreaSampleResult {
    pub avg_px: f32,
    pub avg_py: f32,
    pub avg_pz: f32,
    pub avg_nx: f32,
    pub avg_ny: f32,
    pub avg_nz: f32,
    pub weight_sum: f32,
    pub hit_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZigRayHitResult {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_index: u32,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub _pad: u32,
}

pub const ZIG_NO_HIT: u32 = 0xFFFF_FFFF;

/// 128-byte cache-line aligned 8-wide quantized AVX2 BVH node (2 cache lines, 64-byte aligned, DFS pre-order).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct Bvh8Node {
    pub origin_x: f32,
    pub origin_y: f32,
    pub origin_z: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub scale_z: f32,
    pub qmin_x: [u8; 8],
    pub qmin_y: [u8; 8],
    pub qmin_z: [u8; 8],
    pub qmax_x: [u8; 8],
    pub qmax_y: [u8; 8],
    pub qmax_z: [u8; 8],
    pub child: [u32; 8],
    pub _pad: [u32; 6],
}

impl Bvh8Node {
    pub const EMPTY: Self = Self {
        origin_x: 0.0,
        origin_y: 0.0,
        origin_z: 0.0,
        scale_x: 0.0,
        scale_y: 0.0,
        scale_z: 0.0,
        qmin_x: [255; 8],
        qmin_y: [255; 8],
        qmin_z: [255; 8],
        qmax_x: [0; 8],
        qmax_y: [0; 8],
        qmax_z: [0; 8],
        child: [ZIG_NO_HIT; 8],
        _pad: [0; 6],
    };
}

/// 8-triangle SoA SIMD packet (320 bytes = 5 cache lines, 32-byte AVX2 aligned).
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default)]
pub struct TriPacket8 {
    pub ax: [f32; 8],
    pub ay: [f32; 8],
    pub az: [f32; 8],
    pub e1x: [f32; 8],
    pub e1y: [f32; 8],
    pub e1z: [f32; 8],
    pub e2x: [f32; 8],
    pub e2y: [f32; 8],
    pub e2z: [f32; 8],
    pub tri_id: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<Bvh8Node>() == 128);
const _: () = assert!(std::mem::size_of::<TriPacket8>() == 320);

/// Exact 48-byte GPU vertex layout matching `moonshine.render.MeshData.packVertices`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoonshineVertex48 {
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub oct_normal: u32,
    pub snorm8_tangent: u32,
    pub unorm8_color: u32,
    pub uv0_u: f32,
    pub uv0_v: f32,
    pub uv1_u: f32,
    pub uv1_v: f32,
    pub uv2_u: f32,
    pub uv2_v: f32,
}

const _: () = assert!(std::mem::size_of::<MoonshineVertex48>() == 48);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BoneMat3x4 {
    pub m00: f32,
    pub m01: f32,
    pub m02: f32,
    pub tx: f32,
    pub m10: f32,
    pub m11: f32,
    pub m12: f32,
    pub ty: f32,
    pub m20: f32,
    pub m21: f32,
    pub m22: f32,
    pub tz: f32,
}

impl BoneMat3x4 {
    pub(crate) fn to_floats(self) -> [f32; 12] {
        let Self { m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz } = self;
        [m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz]
    }

    pub(crate) fn from_floats([m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz]: [f32; 12]) -> Self {
        Self { m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz }
    }

    pub const IDENTITY: Self = Self {
        m00: 1.0, m01: 0.0, m02: 0.0, tx: 0.0,
        m10: 0.0, m11: 1.0, m12: 0.0, ty: 0.0,
        m20: 0.0, m21: 0.0, m22: 1.0, tz: 0.0,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DualQuat {
    pub rx: f32,
    pub ry: f32,
    pub rz: f32,
    pub rw: f32,
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
    pub dw: f32,
}

impl DualQuat {
    pub(crate) fn to_floats(self) -> [f32; 8] {
        let Self { rx, ry, rz, rw, dx, dy, dz, dw } = self;
        [rx, ry, rz, rw, dx, dy, dz, dw]
    }

    pub(crate) fn from_floats([rx, ry, rz, rw, dx, dy, dz, dw]: [f32; 8]) -> Self {
        Self { rx, ry, rz, rw, dx, dy, dz, dw }
    }

    pub const IDENTITY: Self = Self {
        rx: 0.0, ry: 0.0, rz: 0.0, rw: 1.0,
        dx: 0.0, dy: 0.0, dz: 0.0, dw: 0.0,
    };

    pub fn from_rotation_translation(q: [f32; 4], t: [f32; 3]) -> Self {
        let (rx, ry, rz, rw) = (q[0], q[1], q[2], q[3]);
        // dual = 0.5 * (t, 0) * real
        let dx = 0.5 * (t[0] * rw + t[1] * rz - t[2] * ry);
        let dy = 0.5 * (-t[0] * rz + t[1] * rw + t[2] * rx);
        let dz = 0.5 * (t[0] * ry - t[1] * rx + t[2] * rw);
        let dw = -0.5 * (t[0] * rx + t[1] * ry + t[2] * rz);
        Self { rx, ry, rz, rw, dx, dy, dz, dw }
    }
}

unsafe extern "C" {
    pub fn dm_zig_abi_version() -> u32;

    pub fn dm_zig_compute_aabb_range(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        count: usize,
    ) -> ZigAabbResult;

    pub fn dm_zig_sample_brush_area(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        nx: *const f32,
        ny: *const f32,
        nz: *const f32,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
    ) -> ZigAreaSampleResult;

    pub fn dm_zig_sculpt_draw(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_inflate(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        nx: *const f32,
        ny: *const f32,
        nz: *const f32,
        mask: *const f32,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        strength: f32,
        falloff_curve: u32,
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_plane(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_grab(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        orig_px: *const f32,
        orig_py: *const f32,
        orig_pz: *const f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_layer(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        orig_px: *const f32,
        orig_py: *const f32,
        orig_pz: *const f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_pinch_crease(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_smooth_range(
        src_px: *const f32,
        src_py: *const f32,
        src_pz: *const f32,
        dst_px: *mut f32,
        dst_py: *mut f32,
        dst_pz: *mut f32,
        mask: *const f32,
        adj_offsets: *const u32,
        adj_neighbors: *const u32,
        start: usize,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        strength: f32,
        falloff_curve: u32,
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_smooth_vert_tris(
        src_px: *const f32,
        src_py: *const f32,
        src_pz: *const f32,
        dst_px: *mut f32,
        dst_py: *mut f32,
        dst_pz: *mut f32,
        mask: *const f32,
        tri_indices: *const u32,
        vert_tri_offsets: *const u32,
        vert_tris: *const u32,
        start: usize,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        strength: f32,
        falloff_curve: u32,
    ) -> ZigAabbResult;

    pub fn dm_zig_paint_scalar_range(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        values: *mut f32,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        target_value: f32,
        strength: f32,
        falloff_curve: u32,
    ) -> u32;

    pub fn dm_zig_sculpt_elastic(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        orig_px: *const f32,
        orig_py: *const f32,
        orig_pz: *const f32,
        mask: *const f32,
        count: usize,
        start_cx: f32,
        start_cy: f32,
        start_cz: f32,
        delta_x: f32,
        delta_y: f32,
        delta_z: f32,
        radius: f32,
        poisson_ratio: f32,
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_twist(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        mask: *const f32,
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
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_slide_relax(
        src_px: *const f32,
        src_py: *const f32,
        src_pz: *const f32,
        src_nx: *const f32,
        src_ny: *const f32,
        src_nz: *const f32,
        dst_px: *mut f32,
        dst_py: *mut f32,
        dst_pz: *mut f32,
        mask: *const f32,
        tri_indices: *const u32,
        vert_tri_offsets: *const u32,
        vert_tris: *const u32,
        start: usize,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        strength: f32,
        falloff_curve: u32,
    ) -> ZigAabbResult;

    pub fn dm_zig_sculpt_draw_textured(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        mask: *const f32,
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
        alpha_tex: *const f32,
        tex_w: u32,
        tex_h: u32,
    ) -> ZigAabbResult;

    pub fn dm_zig_transform_mat4_range(
        px: *mut f32,
        py: *mut f32,
        pz: *mut f32,
        count: usize,
        mat4: *const f32,
    );

    pub fn dm_zig_accum_tri_normals(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        tri_indices: *const u32,
        tri_count: usize,
        nx: *mut f32,
        ny: *mut f32,
        nz: *mut f32,
    );

    pub fn dm_zig_accum_tri_normals_subset(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        tri_indices: *const u32,
        dirty_tris: *const u32,
        dirty_tri_count: usize,
        nx: *mut f32,
        ny: *mut f32,
        nz: *mut f32,
    );

    pub fn dm_zig_normalize_normals_range(
        nx: *mut f32,
        ny: *mut f32,
        nz: *mut f32,
        count: usize,
    );

    pub fn dm_zig_recompute_normals_range_csr(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        tri_indices: *const u32,
        vert_tri_offsets: *const u32,
        vert_tris: *const u32,
        nx: *mut f32,
        ny: *mut f32,
        nz: *mut f32,
        start: usize,
        count: usize,
    );

    pub fn dm_zig_pack_moonshine_vertices(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        nx: *const f32,
        ny: *const f32,
        nz: *const f32,
        tangents_xyzw: *const f32,
        colors_rgba: *const f32,
        uv0: *const f32,
        uv1: *const f32,
        uv2: *const f32,
        out: *mut MoonshineVertex48,
        start: usize,
        count: usize,
    );

    pub fn dm_zig_bvh8_raycast(
        nodes: *const Bvh8Node,
        packets: *const TriPacket8,
        root_idx: u32,
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        t_max: f32,
    ) -> ZigRayHitResult;

    pub fn dm_zig_bvh8_any_hit(
        nodes: *const Bvh8Node,
        packets: *const TriPacket8,
        root_idx: u32,
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        t_max: f32,
    ) -> u32;

    pub fn dm_zig_sphere_aabb_cull(
        min_x: *const f32,
        min_y: *const f32,
        min_z: *const f32,
        max_x: *const f32,
        max_y: *const f32,
        max_z: *const f32,
        count: usize,
        cx: f32,
        cy: f32,
        cz: f32,
        radius_sq: f32,
        out_hits: *mut u32,
    ) -> u32;

    pub fn dm_zig_ray_aabb_cull(
        min_x: *const f32,
        min_y: *const f32,
        min_z: *const f32,
        max_x: *const f32,
        max_y: *const f32,
        max_z: *const f32,
        count: usize,
        ox: f32,
        oy: f32,
        oz: f32,
        inv_dx: f32,
        inv_dy: f32,
        inv_dz: f32,
        t_max: f32,
        out_hits: *mut u32,
        out_tnear: *mut f32,
    ) -> u32;

    pub fn dm_zig_ray_tris_subset(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        tri_indices: *const u32,
        subset_tris: *const u32,
        subset_count: usize,
        ox: f32,
        oy: f32,
        oz: f32,
        dx: f32,
        dy: f32,
        dz: f32,
        t_max: f32,
    ) -> ZigRayHitResult;

    pub fn dm_zig_lbs_deform(
        rest_px: *const f32,
        rest_py: *const f32,
        rest_pz: *const f32,
        rest_nx: *const f32,
        rest_ny: *const f32,
        rest_nz: *const f32,
        bone_indices: *const u16,
        bone_weights: *const f32,
        bones: *const BoneMat3x4,
        out_px: *mut f32,
        out_py: *mut f32,
        out_pz: *mut f32,
        out_nx: *mut f32,
        out_ny: *mut f32,
        out_nz: *mut f32,
        start: usize,
        count: usize,
    );

    pub fn dm_zig_dqs_deform(
        rest_px: *const f32,
        rest_py: *const f32,
        rest_pz: *const f32,
        rest_nx: *const f32,
        rest_ny: *const f32,
        rest_nz: *const f32,
        bone_indices: *const u16,
        bone_weights: *const f32,
        bones: *const DualQuat,
        out_px: *mut f32,
        out_py: *mut f32,
        out_pz: *mut f32,
        out_nx: *mut f32,
        out_ny: *mut f32,
        out_nz: *mut f32,
        start: usize,
        count: usize,
    );

    pub fn dm_zig_topo_face_centroids_normals(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        face_first_he: *const u32,
        he_origin: *const u32,
        he_next: *const u32,
        face_count: usize,
        out_cx: *mut f32,
        out_cy: *mut f32,
        out_cz: *mut f32,
        out_nx: *mut f32,
        out_ny: *mut f32,
        out_nz: *mut f32,
    );

    pub fn dm_zig_catmull_clark_positions(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        vert_count: usize,
        edge_v0: *const u32,
        edge_v1: *const u32,
        edge_f0: *const u32,
        edge_f1: *const u32,
        edge_crease: *const f32,
        edge_count: usize,
        face_px: *const f32,
        face_py: *const f32,
        face_pz: *const f32,
        out_edge_px: *mut f32,
        out_edge_py: *mut f32,
        out_edge_pz: *mut f32,
        out_vert_px: *mut f32,
        out_vert_py: *mut f32,
        out_vert_pz: *mut f32,
        scratch_fx: *mut f32,
        scratch_fy: *mut f32,
        scratch_fz: *mut f32,
        scratch_fcount: *mut u32,
        scratch_rx: *mut f32,
        scratch_ry: *mut f32,
        scratch_rz: *mut f32,
        scratch_ecount: *mut u32,
        scratch_bx: *mut f32,
        scratch_by: *mut f32,
        scratch_bz: *mut f32,
        scratch_bcount: *mut u32,
    );

    pub fn dm_zig_triangulate_ngon(
        px: *const f32,
        py: *const f32,
        pz: *const f32,
        poly_verts: *const u32,
        vert_count: usize,
        nx: f32,
        ny: f32,
        nz: f32,
        scratch_ring: *mut u32,
        out_tris: *mut u32,
    ) -> u32;
}
