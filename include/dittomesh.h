#ifndef DITTOMESH_H
#define DITTOMESH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DM_ABI_VERSION 1u
#define DM_INVALID_MESH_ID 0ull
#define DM_NO_HIT 0xFFFFFFFFu

typedef struct DmScene DmScene;
typedef uint64_t DmMeshId;

typedef enum DmMeshMode {
    DM_MODE_OBJECT = 0,
    DM_MODE_EDIT = 1,
    DM_MODE_SCULPT = 2,
    DM_MODE_UV_EDIT = 3,
    DM_MODE_PAINT = 4,
    DM_MODE_WEIGHT_PAINT = 5
} DmMeshMode;

typedef enum DmBrushKind {
    DM_BRUSH_DRAW = 0,
    DM_BRUSH_CLAY = 1,
    DM_BRUSH_CLAY_STRIPS = 2,
    DM_BRUSH_INFLATE = 3,
    DM_BRUSH_SMOOTH = 4,
    DM_BRUSH_GRAB = 5,
    DM_BRUSH_PINCH = 6,
    DM_BRUSH_CREASE = 7,
    DM_BRUSH_FLATTEN = 8,
    DM_BRUSH_SCRAPE = 9,
    DM_BRUSH_FILL = 10,
    DM_BRUSH_MASK = 11,
    DM_BRUSH_WEIGHT_PAINT = 12,
    DM_BRUSH_ELASTIC = 13,
    DM_BRUSH_SNAKE_HOOK = 14,
    DM_BRUSH_TWIST = 15,
    DM_BRUSH_SLIDE_RELAX = 16,
    DM_BRUSH_FACE_SET = 17,
    DM_BRUSH_DRAW_SHARP = 18,
    DM_BRUSH_LAYER = 19,
    DM_BRUSH_THUMB = 20,
    DM_BRUSH_NUDGE = 21,
    DM_BRUSH_BLOB = 22,
    DM_BRUSH_POSE = 23,
    DM_BRUSH_BOUNDARY = 24,
    DM_BRUSH_CLOTH = 25,
    DM_BRUSH_VERTEX_PAINT = 26,
    DM_BRUSH_PAINT_SMEAR = 27,
    DM_BRUSH_MULTI_PLANE_SCRAPE = 28,
    DM_BRUSH_SCENE_PROJECT = 29,
    DM_BRUSH_SIMPLIFY = 30,
    DM_BRUSH_REMESH = 31
} DmBrushKind;

typedef enum DmFalloffCurve {
    DM_FALLOFF_SMOOTH = 0,
    DM_FALLOFF_SPHERE = 1,
    DM_FALLOFF_ROOT = 2,
    DM_FALLOFF_SHARP = 3,
    DM_FALLOFF_LINEAR = 4,
    DM_FALLOFF_CONSTANT = 5
} DmFalloffCurve;

typedef enum DmAttrDomain {
    DM_DOMAIN_VERTEX = 0,
    DM_DOMAIN_EDGE = 1,
    DM_DOMAIN_FACE = 2,
    DM_DOMAIN_CORNER = 3,
    DM_DOMAIN_MESH = 4
} DmAttrDomain;

typedef enum DmAttrType {
    DM_ATTR_F32 = 0,
    DM_ATTR_VEC2 = 1,
    DM_ATTR_VEC3 = 2,
    DM_ATTR_VEC4 = 3,
    DM_ATTR_U32 = 4,
    DM_ATTR_I32 = 5,
    DM_ATTR_U8 = 6,
    DM_ATTR_U16X4 = 7,
    DM_ATTR_U64 = 8
} DmAttrType;

typedef enum DmSymmetryFlags {
    DM_SYM_NONE = 0,
    DM_SYM_X = 1 << 0,
    DM_SYM_Y = 1 << 1,
    DM_SYM_Z = 1 << 2
} DmSymmetryFlags;

typedef struct DmDirtyRange {
    uint32_t start;
    uint32_t count;
} DmDirtyRange;

/* Exact 48-byte GPU vertex layout matching moonshine.render.MeshData (VERTEX_WORDS = 12). */
typedef struct DmMoonshineVertex48 {
    float px, py, pz;
    uint32_t oct_normal;
    uint32_t snorm8_tangent;
    uint32_t unorm8_color;
    float uv0_u, uv0_v;
    float uv1_u, uv1_v;
    float uv2_u, uv2_v;
} DmMoonshineVertex48;

typedef struct DmBrushParams {
    uint32_t kind;      /* DmBrushKind */
    uint32_t falloff;   /* DmFalloffCurve */
    float radius;
    float strength;
    float secondary;
    uint32_t invert;
    uint32_t symmetry;  /* DmSymmetryFlags bitmask */
    uint32_t radial_x;  /* 0 or 1 = off */
    uint32_t radial_y;
    uint32_t radial_z;
} DmBrushParams;

typedef struct DmDabResult {
    uint32_t touched_leaves;
    uint32_t modified_vertices;
} DmDabResult;

typedef struct DmEditResult {
    uint32_t vert_count;
    uint32_t edge_count;
    uint32_t face_count;
    uint32_t tri_count;
} DmEditResult;

typedef struct DmRayHit {
    float t;
    float u;
    float v;
    uint32_t tri_index;
    uint32_t face_index;
    uint32_t hit; /* 1 if hit, 0 if miss */
    float pos_x, pos_y, pos_z;
    float norm_x, norm_y, norm_z;
} DmRayHit;

typedef struct DmCadFaceRef {
    uint64_t body_id;
    uint32_t face_id;
    uint32_t valid; /* 1 if present, 0 if not CAD-origin */
} DmCadFaceRef;

/* Zero-copy view into pinned native geometry & moonshine 48-byte GPU buffers.
 * Valid until the next topology-mutating call on the same mesh. */
typedef struct DmRenderView {
    const float* px;
    const float* py;
    const float* pz;
    const float* nx;
    const float* ny;
    const float* nz;
    const uint32_t* tri_indices;
    const DmMoonshineVertex48* moonshine_vertices;
    const DmDirtyRange* dirty_ranges;
    uint32_t vertex_count;
    uint32_t tri_count;
    uint32_t dirty_range_count;
    uint32_t _pad;
    uint64_t geometry_generation;
    uint64_t topology_generation;
    uint64_t attribute_generation;
} DmRenderView;

/* Zero-copy view into any named columnar attribute (UVs, paint layers, skin weights, masks, CAD IDs). */
typedef struct DmAttrView {
    const uint8_t* data;
    size_t byte_len;
    uint32_t elem_count;
    uint32_t attr_type; /* DmAttrType */
    uint32_t valid;     /* 1 if found, 0 if missing */
    uint32_t _pad;
} DmAttrView;

typedef struct DmBoneMat3x4 {
    float m00, m01, m02, tx;
    float m10, m11, m12, ty;
    float m20, m21, m22, tz;
} DmBoneMat3x4;

typedef struct DmDualQuat {
    float rx, ry, rz, rw;
    float dx, dy, dz, dw;
} DmDualQuat;

/* --- Version & Lifecycle --- */
uint32_t dm_abi_version(void);

/* Tells callback of every panic (kind 1) and every refused allocation (kind 2) from now on, on the thread where it
 * happens. The kernel catches most panics and returns an error, but a process without memory ends right after. The text is
 * UTF-8 and only valid during the call. NULL ends this. */
void dm_on_failure(void (*callback)(uint32_t kind, const uint8_t* text, size_t len));
/* Fails on purpose, to check that a program reports it: 1 a panic that the kernel catches, 2 a panic that ends the process,
 * 3 no memory, 4 a write to address 0, 5 a stack overflow, 6 a call that takes 30 seconds. */
void dm_fail_on_purpose(uint32_t kind);
uint32_t dm_zig_version(void);

DmScene* dm_scene_create(void);
void dm_scene_destroy(DmScene* scene);
uint32_t dm_scene_mesh_count(const DmScene* scene);
int32_t dm_scene_remove_mesh(DmScene* scene, DmMeshId mesh_id);

/* --- Mesh Creation & Primitives --- */
DmMeshId dm_mesh_create_cube(DmScene* scene, float size);
DmMeshId dm_mesh_create_grid(DmScene* scene, float width, float depth, uint32_t cols, uint32_t rows);
DmMeshId dm_mesh_create_sculpt_grid(DmScene* scene, float width, float depth, uint32_t cols, uint32_t rows);
DmMeshId dm_mesh_create_icosphere(DmScene* scene, float radius, uint32_t subdivisions);
DmMeshId dm_mesh_create_torus(DmScene* scene, float major_radius, float minor_radius, uint32_t major_segs, uint32_t minor_segs);
DmMeshId dm_mesh_create_from_triangles(
    DmScene* scene,
    const float* positions_xyz,
    uint32_t vert_count,
    const uint32_t* tri_indices,
    uint32_t tri_count
);
DmMeshId dm_mesh_import_obj(DmScene* scene, const char* obj_utf8, size_t byte_len);

/* --- Mode & Zero-Copy Render / Attribute Sync --- */
int32_t dm_mesh_set_mode(DmScene* scene, DmMeshId mesh_id, uint32_t mode);
int32_t dm_mesh_sync_render_view(DmScene* scene, DmMeshId mesh_id, DmRenderView* out_view);
int32_t dm_mesh_clear_gpu_dirty_ranges(DmScene* scene, DmMeshId mesh_id);
int32_t dm_mesh_get_attr_view(
    const DmScene* scene,
    DmMeshId mesh_id,
    uint32_t domain,
    const char* name_utf8,
    size_t name_len,
    DmAttrView* out_view
);

/* --- Raycasting --- */
DmRayHit dm_mesh_raycast(
    DmScene* scene,
    DmMeshId mesh_id,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_max
);

/* --- Sculpting --- */
int32_t dm_sculpt_begin_stroke(
    DmScene* scene,
    DmMeshId mesh_id,
    uint32_t brush_kind,
    float cx, float cy, float cz
);
DmDabResult dm_sculpt_dab(
    DmScene* scene,
    DmMeshId mesh_id,
    float cx, float cy, float cz,
    float nx, float ny, float nz,
    const DmBrushParams* params
);
DmDabResult dm_sculpt_stroke_to(
    DmScene* scene,
    DmMeshId mesh_id,
    float tx, float ty, float tz,
    float nx, float ny, float nz,
    const DmBrushParams* params,
    float spacing_ratio
);
int32_t dm_sculpt_end_stroke(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_set_alpha_stencil(DmScene* scene, DmMeshId mesh_id, const float* alpha, uint32_t width, uint32_t height);
int32_t dm_sculpt_mask_clear(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_mask_invert(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_mask_smooth(DmScene* scene, DmMeshId mesh_id, uint32_t iterations);
int32_t dm_sculpt_mask_grow_shrink(DmScene* scene, DmMeshId mesh_id, uint32_t grow, uint32_t iterations);
int32_t dm_sculpt_set_mask_enabled(DmScene* scene, DmMeshId mesh_id, uint32_t enabled);
int32_t dm_sculpt_get_mask_enabled(const DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_set_auto_mask(DmScene* scene, DmMeshId mesh_id, uint32_t flags);
uint32_t dm_sculpt_get_auto_mask(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_sculpt_mesh_filter(DmScene* scene, DmMeshId mesh_id, uint32_t filter_kind, float strength, uint32_t iterations);
uint32_t dm_sculpt_cloth_step(
    DmScene* scene, DmMeshId mesh_id, uint32_t force_kind,
    float cx, float cy, float cz, float dx, float dy, float dz,
    float radius, float strength, uint32_t substeps
);
uint32_t dm_sculpt_color_filter(
    DmScene* scene, DmMeshId mesh_id, uint32_t filter_kind,
    float r, float g, float b, float a, float strength
);
uint32_t dm_sculpt_box_mask(DmScene* scene, DmMeshId mesh_id, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z, float value);
uint32_t dm_sculpt_line_project(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float nx, float ny, float nz);
DmMeshId dm_sculpt_mask_extract(DmScene* scene, DmMeshId mesh_id, float threshold, float thickness);
DmEditResult dm_sculpt_mask_slice(DmScene* scene, DmMeshId mesh_id, float threshold);

/* --- Remesh, Dyntopo, Decimation & Multiresolution --- */
DmEditResult dm_mesh_voxel_remesh(DmScene* scene, DmMeshId mesh_id, float voxel_size, uint32_t smooth_iterations);

typedef struct DmDynaMeshReport {
    /* 0 remeshed, 1 cancelled, 2 over the quad budget, 3 nothing to remesh, 4 a bad argument, 5 the painted
       layers cannot move to a new UV layout (UDIM tiles). The mesh and the layers are untouched unless this is 0. */
    uint32_t status;
    DmEditResult result;
    float voxel_size;
    /* When over the budget: the quads the size asked for, and an edge length that fits. */
    uint64_t quads_needed;
    float edge_length_that_fits;
    uint32_t leaking_rows;
    uint32_t was_inside_out;
    /* 1 when the painted layers moved to a new UV layout, which is one step of their own history. */
    uint32_t paint_transferred;
    uint32_t paint_charts;
    uint64_t texels_copied;
    uint64_t texels_resampled;
    uint64_t texels_new;
    float texel_scale;
    float texel_scale_before;
    float remesh_ms;
    float paint_ms;
} DmDynaMeshReport;
struct DmMaterialStack;
/* Rebuilds the mesh as even quads. edge_length is the size of the quads; when it is not above zero, resolution quads
   span the longest side. project from 0 to 1 pulls the new vertices onto the old surface. max_quads of 0 means the
   kernel's own budget. With a stack, the mesh gets a new UV layout and the painted layers move to it; stack and
   out_report may be NULL. One undo step of the mesh, and one of the stack. Returns 1 when the mesh was remeshed. */
int32_t dm_mesh_dynamesh(
    DmScene* scene, DmMeshId mesh_id, float edge_length, uint32_t resolution, float project,
    uint32_t smooth_iterations, uint32_t max_quads, struct DmMaterialStack* stack, DmDynaMeshReport* out_report
);
/* Cuts the mesh inside the sphere down to detail_size, as a stroke goes. A mesh that is finer than that keeps its triangles:
   DM_BRUSH_REMESH makes it coarser. */
uint32_t dm_mesh_dyntopo_refine(DmScene* scene, DmMeshId mesh_id, float cx, float cy, float cz, float radius, float detail_size);
/* Which refine dynamic topology steps run: 0 thorough (every triangle under the brush), 1 focused (only
   those that can change). The environment variable DITTOMESH_DYNTOPO_REFINE=thorough|focused sets the start value. */
int32_t dm_set_dyntopo_refine(uint32_t refine);
uint32_t dm_dyntopo_refine(void);
DmEditResult dm_mesh_decimate_qem(DmScene* scene, DmMeshId mesh_id, float target_ratio, uint32_t preserve_boundaries);
uint32_t dm_multires_add_level(DmScene* scene, DmMeshId mesh_id);
int32_t dm_multires_switch_level(DmScene* scene, DmMeshId mesh_id, uint32_t target_level);
uint32_t dm_multires_level_count(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_multires_active_level(const DmScene* scene, DmMeshId mesh_id);

/* --- Selection & Mesh Editing --- */
int32_t dm_edit_clear_selection(DmScene* scene, DmMeshId mesh_id, uint32_t domain);
int32_t dm_edit_select_all(DmScene* scene, DmMeshId mesh_id, uint32_t domain);
int32_t dm_edit_set_selected(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t index, uint32_t selected);
DmEditResult dm_edit_subdivide_catmull_clark(DmScene* scene, DmMeshId mesh_id, uint32_t levels);
DmEditResult dm_edit_subdivide_simple(DmScene* scene, DmMeshId mesh_id, uint32_t levels);
DmEditResult dm_edit_extrude_selected_faces(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dist_along_normal);
DmEditResult dm_edit_inset_selected_faces(DmScene* scene, DmMeshId mesh_id, float thickness, float depth);
DmEditResult dm_edit_bevel_selected_edges(DmScene* scene, DmMeshId mesh_id, float width);
DmEditResult dm_edit_loop_cut(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, float factor);
DmEditResult dm_edit_delete_selected_faces(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_merge_vertices_by_distance(DmScene* scene, DmMeshId mesh_id, float threshold);
uint32_t dm_edit_translate_selected(DmScene* scene, DmMeshId mesh_id, float dx, float dy, float dz);
uint32_t dm_edit_transform_mat4(DmScene* scene, DmMeshId mesh_id, const float* mat4_col_major);
uint32_t dm_edit_proportional_translate(
    DmScene* scene, DmMeshId mesh_id,
    float dx, float dy, float dz,
    float radius, uint32_t falloff, uint32_t connected_only
);
DmEditResult dm_edit_bisect_plane(
    DmScene* scene, DmMeshId mesh_id,
    float ox, float oy, float oz,
    float nx, float ny, float nz,
    uint32_t clear_inner, uint32_t clear_outer, uint32_t fill_cap
);
DmEditResult dm_edit_solidify(DmScene* scene, DmMeshId mesh_id, float thickness, float offset);
DmEditResult dm_edit_mirror(DmScene* scene, DmMeshId mesh_id, uint32_t axis, uint32_t bisect_first, float weld_threshold);
DmEditResult dm_edit_tris_to_quads(DmScene* scene, DmMeshId mesh_id, float max_angle_rad);
DmEditResult dm_edit_poke_selected_faces(DmScene* scene, DmMeshId mesh_id, float offset);
DmEditResult dm_edit_flip_normals(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_recalculate_normals_outside(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_edit_select_more(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_edit_select_less(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_edit_select_boundary_edges(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_edit_select_shortest_path(DmScene* scene, DmMeshId mesh_id, uint32_t start_vert, uint32_t end_vert);
uint32_t dm_edit_select_coplanar_faces(DmScene* scene, DmMeshId mesh_id, uint32_t seed_face, float max_angle_rad);
uint32_t dm_edit_mark_sharp_by_angle(DmScene* scene, DmMeshId mesh_id, float angle_rad);
DmEditResult dm_edit_bevel_edges_profile(DmScene* scene, DmMeshId mesh_id, float width, uint32_t segments, float profile);
DmEditResult dm_edit_bevel_selected_vertices(DmScene* scene, DmMeshId mesh_id, float width);
DmEditResult dm_edit_dissolve_selected_edges(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_limited_dissolve(DmScene* scene, DmMeshId mesh_id, float max_angle_rad);
DmEditResult dm_edit_fill_holes(DmScene* scene, DmMeshId mesh_id, uint32_t max_sides);
uint32_t dm_edit_shrink_fatten(DmScene* scene, DmMeshId mesh_id, float distance);
uint32_t dm_edit_select_edge_ring(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge);
uint32_t dm_edit_select_faces_by_sides(DmScene* scene, DmMeshId mesh_id, uint32_t min_sides, uint32_t max_sides);
uint32_t dm_edit_checker_deselect_vertices(DmScene* scene, DmMeshId mesh_id, uint32_t nth);

/* --- Blender 5 Sculpt, Multires, Edit Mode, Booleans & Shape Keys --- */
DmEditResult dm_sculpt_add_primitive(DmScene* scene, DmMeshId mesh_id, uint32_t prim_kind, float cx, float cy, float cz, float size, uint32_t subdivisions);
uint32_t dm_sculpt_mesh_fairing(DmScene* scene, DmMeshId mesh_id, uint32_t tangency_c1, uint32_t iterations);
DmEditResult dm_sculpt_line_trim(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float nx, float ny, float nz, uint32_t fill_cap);
DmEditResult dm_sculpt_box_trim(DmScene* scene, DmMeshId mesh_id, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z);
uint32_t dm_sculpt_face_set_init_loose(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_sculpt_face_set_hide_toggle(DmScene* scene, DmMeshId mesh_id, int32_t keep_face_set);
int32_t dm_sculpt_visibility_reveal_all(DmScene* scene, DmMeshId mesh_id);
int32_t dm_multires_conform_base(DmScene* scene, DmMeshId mesh_id);
int32_t dm_multires_apply_base(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_multires_rebuild_subdivisions(DmScene* scene, DmMeshId mesh_id, uint32_t max_levels);
DmEditResult dm_edit_make_face(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_connect_vertex_path(DmScene* scene, DmMeshId mesh_id, uint32_t v_start, uint32_t v_end);
DmEditResult dm_edit_grid_fill(DmScene* scene, DmMeshId mesh_id, uint32_t span, int32_t offset);
uint32_t dm_edit_edge_slide(DmScene* scene, DmMeshId mesh_id, float factor, uint32_t clamp, uint32_t even);
DmEditResult dm_edit_loop_cut_multi(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, uint32_t cuts, float offset);
DmEditResult dm_edit_extrude_individual_faces(DmScene* scene, DmMeshId mesh_id, float distance);
DmEditResult dm_edit_extrude_manifold(DmScene* scene, DmMeshId mesh_id, float distance);
DmEditResult dm_edit_dissolve_selected_vertices(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_dissolve_selected_faces(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_collapse_selected_edges(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_edge_split_selected(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_rip_selected_vertices(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, uint32_t fill);
DmEditResult dm_edit_triangulate_faces(DmScene* scene, DmMeshId mesh_id, uint32_t method);
DmEditResult dm_edit_convex_hull(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_edit_symmetrize(DmScene* scene, DmMeshId mesh_id, uint32_t axis, float weld_threshold);
DmEditResult dm_mesh_boolean(DmScene* scene, DmMeshId mesh_a, DmMeshId mesh_b, uint32_t boolean_op);
uint32_t dm_shapekey_add_from_current(DmScene* scene, DmMeshId mesh_id, const char* name_utf8, size_t name_len);
int32_t dm_shapekey_set_weight(DmScene* scene, DmMeshId mesh_id, uint32_t key_idx, float weight);
int32_t dm_shapekey_evaluate(DmScene* scene, DmMeshId mesh_id);
int32_t dm_shapekey_capture_basis(DmScene* scene, DmMeshId mesh_id);
int32_t dm_shapekey_reset_to_basis(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_shapekey_count(const DmScene* scene, DmMeshId mesh_id);
int32_t dm_shapekey_set_muted(DmScene* scene, DmMeshId mesh_id, uint32_t key_idx, uint32_t muted);
int32_t dm_shapekey_remove(DmScene* scene, DmMeshId mesh_id, uint32_t key_idx);
uint32_t dm_shapekey_bake_mix(DmScene* scene, DmMeshId mesh_id, const char* name_utf8, size_t name_len);
int32_t dm_shapekey_get_info(
    const DmScene* scene,
    DmMeshId mesh_id,
    uint32_t key_idx,
    float* out_weight,
    uint32_t* out_muted,
    uint8_t* out_name_utf8,
    size_t name_cap
);

/* --- Beyond-Blender 5: Sculpt Layers, Procedural Masks, UV Engine & Audit --- */
uint32_t dm_sculpt_layer_add(DmScene* scene, DmMeshId mesh_id, const char* name_utf8, size_t name_len);
uint32_t dm_sculpt_layer_count(const DmScene* scene, DmMeshId mesh_id);
/* The layer that strokes go to, or -1. */
int32_t dm_sculpt_layer_active(const DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_layer_get(const DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx, float* out_strength, uint32_t* out_muted);
/* Copies the name with a closing zero and returns its length. Without a buffer, returns the length that it needs. */
uint32_t dm_sculpt_layer_name(const DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx, char* out_utf8, uint32_t cap);
int32_t dm_sculpt_layer_record_active(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_layer_set_strength(DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx, float strength);
int32_t dm_sculpt_layer_evaluate(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_layer_set_muted(DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx, uint32_t muted);
int32_t dm_sculpt_layer_merge_down(DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx);
int32_t dm_sculpt_layer_bake_all(DmScene* scene, DmMeshId mesh_id);
int32_t dm_sculpt_layer_remove(DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx);
int32_t dm_sculpt_layer_move(DmScene* scene, DmMeshId mesh_id, uint32_t from_idx, uint32_t to_idx);
int32_t dm_sculpt_layer_set_active(DmScene* scene, DmMeshId mesh_id, uint32_t layer_idx);
uint32_t dm_sculpt_mask_by_cavity(DmScene* scene, DmMeshId mesh_id, float factor, uint32_t invert);
uint32_t dm_sculpt_mask_by_normal(DmScene* scene, DmMeshId mesh_id, float nx, float ny, float nz, float power);
uint32_t dm_sculpt_transform(
    DmScene* scene, DmMeshId mesh_id,
    float px, float py, float pz,
    float tx, float ty, float tz,
    float ax, float ay, float az, float angle_rad,
    float sx, float sy, float sz
);
DmEditResult dm_sculpt_dyntopo_flood_fill(DmScene* scene, DmMeshId mesh_id, float target_edge_length, uint32_t max_passes);

/* --- Extended Edit Mode Ops --- */
DmEditResult dm_edit_offset_edge_loop_slide(DmScene* scene, DmMeshId mesh_id, float factor);
uint32_t dm_edit_smooth_vertices(DmScene* scene, DmMeshId mesh_id, float factor, uint32_t iterations);
uint32_t dm_edit_laplacian_smooth(DmScene* scene, DmMeshId mesh_id, float lambda, uint32_t iterations, uint32_t preserve_volume);
DmEditResult dm_edit_wireframe_faces(DmScene* scene, DmMeshId mesh_id, float thickness, float depth);
uint32_t dm_edit_custom_normals(DmScene* scene, DmMeshId mesh_id, uint32_t op, float tx, float ty, float tz, float ax, float ay, float az, float angle_rad);

/* --- Full Auto & Manual UV Engine --- */
uint32_t dm_uv_unwrap_lscm(DmScene* scene, DmMeshId mesh_id, float margin, uint32_t relax_iters);
uint32_t dm_uv_unwrap_slim(DmScene* scene, DmMeshId mesh_id, uint32_t iterations, float margin);
uint32_t dm_uv_unwrap_pelt(DmScene* scene, DmMeshId mesh_id, uint32_t iterations, float margin, float stretcher_tension);
uint32_t dm_uv_smart_project(DmScene* scene, DmMeshId mesh_id, float angle_limit_rad, float margin);
uint32_t dm_uv_lightmap_pack(DmScene* scene, DmMeshId mesh_id, float margin);
uint32_t dm_uv_follow_active_quads(DmScene* scene, DmMeshId mesh_id, uint32_t active_face);
uint32_t dm_uv_auto_seams(DmScene* scene, DmMeshId mesh_id, float angle_deg);
uint32_t dm_uv_seams_from_islands(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_uv_pack_udim(DmScene* scene, DmMeshId mesh_id, uint32_t tile_count, float margin);
uint32_t dm_uv_average_islands_scale(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_uv_relax(DmScene* scene, DmMeshId mesh_id, uint32_t iterations);
uint32_t dm_uv_sculpt_dab(DmScene* scene, DmMeshId mesh_id, uint32_t brush, float cu, float cv, float du, float dv, float radius, float strength, uint32_t falloff, uint32_t lock_borders);

/* --- Vertex Color Painting & 3D-to-2D UDIM Texture Projection Painting --- */
typedef struct DmTextureSet DmTextureSet;
uint32_t dm_paint_vertex_dab(
    DmScene* scene, DmMeshId mesh_id,
    float cx, float cy, float cz, float nx, float ny, float nz,
    uint32_t brush_kind, uint32_t blend_mode, uint32_t falloff,
    float r, float g, float b, float a,
    float radius, float strength, uint32_t symmetry
);
uint32_t dm_paint_vertex_gradient(
    DmScene* scene, DmMeshId mesh_id,
    float p0x, float p0y, float p0z, float p1x, float p1y, float p1z,
    float r0, float g0, float b0, float a0,
    float r1, float g1, float b1, float a1,
    uint32_t gradient_kind, float strength, uint32_t blend_mode
);
uint32_t dm_paint_vertex_dirty_colors(DmScene* scene, DmMeshId mesh_id, float blur_strength, uint32_t blur_iterations, float highlight_angle_rad, float dirt_angle_rad, uint32_t dirt_only);
DmTextureSet* dm_texture_set_create(uint32_t width, uint32_t height, float r, float g, float b, float a);
void dm_texture_set_destroy(DmTextureSet* tex);
int32_t dm_texture_set_add_tile(DmTextureSet* tex, uint32_t udim, uint32_t width, uint32_t height, float r, float g, float b, float a);
uint32_t dm_paint_texture_3d_dab(
    const DmScene* scene, DmMeshId mesh_id, DmTextureSet* tex,
    float cx, float cy, float cz, float nx, float ny, float nz,
    uint32_t brush_kind, uint32_t blend_mode, uint32_t falloff,
    float r, float g, float b, float a,
    float radius, float strength, uint32_t symmetry
);
int32_t dm_paint_texture_dilate_seams(const DmScene* scene, DmMeshId mesh_id, DmTextureSet* tex, uint32_t margin_px);
uint32_t dm_paint_bake_vertex_to_texture(const DmScene* scene, DmMeshId mesh_id, DmTextureSet* tex, uint32_t seam_bleed_px);

/* --- Weight Painting (PBVH Brushes, Auto-Normalize, X-Mirror, Full Weights Menu) --- */
uint32_t dm_weight_paint_dab(
    DmScene* scene, DmMeshId mesh_id,
    float cx, float cy, float cz, float nx, float ny, float nz,
    uint16_t group, int32_t mirror_group,
    uint32_t brush_kind, uint32_t blend_mode, uint32_t falloff,
    float target_weight, float radius, float strength,
    uint32_t auto_normalize, uint32_t x_mirror
);
uint32_t dm_weight_paint_gradient(
    DmScene* scene, DmMeshId mesh_id, uint16_t group,
    float p0x, float p0y, float p0z, float p1x, float p1y, float p1z,
    float w0, float w1, uint32_t gradient_kind, float strength, uint32_t blend_mode, uint32_t auto_normalize
);
uint32_t dm_weight_normalize_all(DmScene* scene, DmMeshId mesh_id, int32_t lock_active_group);
uint32_t dm_weight_mirror_group(DmScene* scene, DmMeshId mesh_id, uint16_t src_group, uint16_t dst_group, uint32_t auto_normalize);
uint32_t dm_weight_clear_group(DmScene* scene, DmMeshId mesh_id, uint16_t group, uint32_t auto_normalize);
uint32_t dm_weight_smooth(DmScene* scene, DmMeshId mesh_id, uint16_t group, float factor, uint32_t iterations, float expand);
uint32_t dm_weight_limit_total(DmScene* scene, DmMeshId mesh_id, uint32_t max_influences);
uint32_t dm_weight_transfer(DmScene* scene, DmMeshId src_mesh_id, DmMeshId dst_mesh_id);

/* --- Undo / Redo --- */
int32_t dm_mesh_undo(DmScene* scene, DmMeshId mesh_id);
int32_t dm_mesh_redo(DmScene* scene, DmMeshId mesh_id);
/* One edit is one step of the history, whatever the calls in between save themselves. */
int32_t dm_mesh_begin_edit(DmScene* scene, DmMeshId mesh_id);
/* 1 if the edit left a step to undo, 0 if it changed nothing. */
int32_t dm_mesh_end_edit(DmScene* scene, DmMeshId mesh_id);
/* Steps behind the mesh, counting those given up for memory. */
uint64_t dm_mesh_history_position(DmScene* scene, DmMeshId mesh_id);
/* Undoes or redoes up to a position. 0, with nothing changed, if the history no longer reaches it. */
int32_t dm_mesh_seek_history(DmScene* scene, DmMeshId mesh_id, uint64_t position);
/* Takes back all steps after a position as if they had never been done. */
int32_t dm_mesh_cancel_history(DmScene* scene, DmMeshId mesh_id, uint64_t position);

/* --- Rigging, Skeletons (FK/IK/Limits/Constraints/B-Bones) & Skinning --- */
typedef struct DmSkeleton DmSkeleton;
DmSkeleton* dm_skeleton_create(void);
/* A copy with the same bones and pose, which the caller owns. It starts a history of its own. */
DmSkeleton* dm_skeleton_duplicate(const DmSkeleton* skel);
void dm_skeleton_destroy(DmSkeleton* skel);
uint16_t dm_skeleton_add_bone(DmSkeleton* skel, int32_t parent_or_neg1, float hx, float hy, float hz, float tx, float ty, float tz, float roll);
uint32_t dm_skeleton_subdivide_bone(DmSkeleton* skel, uint16_t bone_id, uint32_t cuts);
uint32_t dm_skeleton_symmetrize_x(DmSkeleton* skel);
uint32_t dm_skeleton_recalculate_roll(DmSkeleton* skel, uint32_t mode, float cx, float cy, float cz);
int32_t dm_skeleton_set_pose_trs(DmSkeleton* skel, uint16_t bone_id, float tx, float ty, float tz, float rx, float ry, float rz, float rw, float sx, float sy, float sz);
int32_t dm_skeleton_set_ik_limits(
    DmSkeleton* skel, uint16_t bone_id, uint32_t lock_mask, uint32_t use_limit_mask,
    float min_x, float min_y, float min_z, float max_x, float max_y, float max_z,
    float stiff_x, float stiff_y, float stiff_z
);
int32_t dm_skeleton_add_ik_constraint(
    DmSkeleton* skel, uint16_t tip_bone,
    float tx, float ty, float tz,
    uint32_t has_pole, float px, float py, float pz,
    uint32_t chain_len, uint32_t iterations, uint32_t allow_stretch, float influence
);
int32_t dm_skeleton_add_floor_constraint(
    DmSkeleton* skel, uint16_t bone_id,
    float ox, float oy, float oz, float nx, float ny, float nz, float offset, float influence
);
int32_t dm_skeleton_set_bbone(
    DmSkeleton* skel, uint16_t bone_id, uint32_t segments,
    float curve_in_x, float curve_in_z, float curve_out_x, float curve_out_z,
    float ease_in, float ease_out
);
int32_t dm_skeleton_compute_envelope_weights(const DmSkeleton* skel, DmScene* scene, DmMeshId mesh_id);
int32_t dm_skeleton_evaluate_and_skin(const DmSkeleton* skel, DmScene* scene, DmMeshId mesh_id, uint32_t use_dqs);
int32_t dm_skeleton_deform_bbones(const DmSkeleton* skel, DmScene* scene, DmMeshId mesh_id);

int32_t dm_skin_capture_rest_pose(DmScene* scene, DmMeshId mesh_id);
int32_t dm_skin_set_vertex_weight(DmScene* scene, DmMeshId mesh_id, uint32_t vertex, uint16_t bone_id, float weight);
int32_t dm_skin_evaluate_lbs(DmScene* scene, DmMeshId mesh_id, const DmBoneMat3x4* bones, uint32_t bone_count);
int32_t dm_skin_evaluate_dqs(DmScene* scene, DmMeshId mesh_id, const DmDualQuat* bones, uint32_t bone_count);

/* --- Substance Designer Procedural Material Node Graph --- */
typedef struct DmMaterialGraph DmMaterialGraph;
DmMaterialGraph* dm_mat_graph_create(void);
void dm_mat_graph_destroy(DmMaterialGraph* graph);
uint32_t dm_mat_graph_add_perlin(DmMaterialGraph* graph, uint32_t scale, uint32_t seed);
uint32_t dm_mat_graph_add_fbm(DmMaterialGraph* graph, uint32_t scale, uint32_t octaves, float persistence, uint32_t ridged, uint32_t seed);
uint32_t dm_mat_graph_add_voronoi(DmMaterialGraph* graph, uint32_t scale, float jitter, uint32_t mode, uint32_t seed);
uint32_t dm_mat_graph_add_tile_generator(
    DmMaterialGraph* graph, uint32_t cols, uint32_t rows, float offset_row,
    float gap_x, float gap_y, float bevel, float luminance_random, float slope_random, uint32_t seed
);
uint32_t dm_mat_graph_add_flood_fill(DmMaterialGraph* graph, uint32_t input, float threshold);
uint32_t dm_mat_graph_add_flood_fill_random(DmMaterialGraph* graph, uint32_t flood_fill, uint32_t color, uint32_t seed);
uint32_t dm_mat_graph_add_distance(DmMaterialGraph* graph, uint32_t mask, int32_t source_or_neg1, float max_distance, uint32_t combine_source);
uint32_t dm_mat_graph_add_edge_detect(DmMaterialGraph* graph, uint32_t input, float edge_width, float roundness, uint32_t invert);
uint32_t dm_mat_graph_add_slope_blur(DmMaterialGraph* graph, uint32_t input, uint32_t slope, float intensity, uint32_t samples, uint32_t mode);
uint32_t dm_mat_graph_add_blend(DmMaterialGraph* graph, uint32_t base, uint32_t top, int32_t mask_or_neg1, uint32_t mode, float opacity);
uint32_t dm_mat_graph_add_levels(DmMaterialGraph* graph, uint32_t input, float in_min, float in_max, float gamma, float out_min, float out_max);
uint32_t dm_mat_graph_add_histogram_scan(DmMaterialGraph* graph, uint32_t input, float position, float contrast);
uint32_t dm_mat_graph_add_height_to_normal(DmMaterialGraph* graph, uint32_t input, float strength);
int32_t dm_mat_graph_set_custom_output(DmMaterialGraph* graph, const char* name, uint32_t node_id);
int32_t dm_mat_graph_set_outputs(
    DmMaterialGraph* graph, int32_t base_color, int32_t metallic, int32_t roughness,
    int32_t height, int32_t normal, int32_t ao, int32_t emissive
);

/* --- Photoshop / Substance Painter & Designer Multi-Layer PBR Material Stack & Baker --- */
typedef struct DmMaterialStack DmMaterialStack;
DmMaterialStack* dm_mat_stack_create(uint32_t width, uint32_t height);
/* Release serialized bytes with dm_bytes_free. The returned stack is owned by the caller. */
uint8_t* dm_mat_stack_serialize(const DmMaterialStack* stack, size_t* out_len);
/* The paint of a stack as it is now. It can be serialized on any thread, also while the stack is painted on, to the same
   bytes as dm_mat_stack_serialize gives. */
typedef struct DmPaintSnapshot DmPaintSnapshot;
DmPaintSnapshot* dm_mat_stack_snapshot(const DmMaterialStack* stack);
uint8_t* dm_paint_snapshot_serialize(const DmPaintSnapshot* snapshot, size_t* out_len);
void dm_paint_snapshot_destroy(DmPaintSnapshot* snapshot);
DmMaterialStack* dm_mat_stack_deserialize(const DmScene* scene, uint64_t mesh_id, const uint8_t* bytes, size_t len);
void dm_mat_stack_destroy(DmMaterialStack* stack);
int32_t dm_mat_stack_bake_mesh_maps(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, uint32_t ao_rays, uint32_t seam_dilation_px);
// Bakes only the maps that the stack does not have yet. Returns how many, or -1.
int32_t dm_mat_stack_bake_missing_mesh_maps(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, uint32_t ao_rays, uint32_t seam_dilation_px);
int32_t dm_mat_stack_bake_face_groups(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mat_stack_add_fill_layer(DmMaterialStack* stack, float r, float g, float b, float a, float metallic, float roughness, float height);
uint32_t dm_mat_stack_add_paint_layer(DmMaterialStack* stack);
uint32_t dm_mat_stack_add_procedural_layer_from_graph(DmMaterialStack* stack, const DmMaterialGraph* graph);
int32_t dm_mat_stack_set_layer_props(DmMaterialStack* stack, uint32_t layer_id, uint32_t visible, float opacity, uint32_t blend_mode, uint32_t channel_mask);
int32_t dm_mat_stack_set_layer_projection(DmMaterialStack* stack, uint32_t layer_id, uint32_t proj_mode, float tiling, float triplanar_hardness);
int32_t dm_mat_stack_set_channel_override(DmMaterialStack* stack, uint32_t layer_id, uint32_t channel_id, uint32_t enabled, uint32_t blend_mode, float opacity);
int32_t dm_mat_stack_add_mask_curvature(
    DmMaterialStack* stack, uint32_t layer_id,
    float balance, float contrast, uint32_t invert,
    float grunge_amount, float grunge_scale, uint32_t seed,
    uint32_t blend_mode, float opacity
);
int32_t dm_mat_stack_add_mask_ao(
    DmMaterialStack* stack, uint32_t layer_id,
    float balance, float contrast, uint32_t invert,
    float grunge_amount, float grunge_scale, uint32_t seed,
    uint32_t blend_mode, float opacity
);
uint32_t dm_mat_stack_paint_3d_dab(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    float cx, float cy, float cz, uint32_t channel_mask,
    float r, float g, float b, float a, float metallic, float roughness, float height,
    float radius, float strength, uint32_t falloff, uint32_t symmetry
);
uint32_t dm_mat_stack_paint_3d_dab_ex(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    float cx, float cy, float cz, uint32_t channel_mask,
    float r, float g, float b, float a, float metallic, float roughness, float height,
    float radius, float strength, uint32_t falloff, uint32_t symmetry,
    uint32_t tool, float clone_du, float clone_dv, uint32_t record_undo
);
uint32_t dm_mat_stack_polygon_fill_3d(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    uint32_t seed_tri, uint32_t fill_mode, uint32_t fill_mask, uint32_t channel_mask,
    float r, float g, float b, float a, float metallic, float roughness, float height, float mask_value
);
uint32_t dm_mat_stack_paint_particle_brush(
    DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    float ex, float ey, float ez, uint32_t kind, uint32_t particle_count, uint32_t steps,
    float gx, float gy, float gz,
    float r, float g, float b, float a, float metallic, float roughness, float height,
    float radius, float strength, uint32_t seed
);
int32_t dm_mat_stack_undo(DmMaterialStack* stack);
int32_t dm_mat_stack_redo(DmMaterialStack* stack);
/* The same for the layers of a painted material. */
int32_t dm_mat_stack_begin_edit(DmMaterialStack* stack);
/* 1 if the edit left a step: when it changed the material, or with `always`. */
int32_t dm_mat_stack_end_edit(DmMaterialStack* stack, int32_t always);
uint64_t dm_mat_stack_history_position(DmMaterialStack* stack);
int32_t dm_mat_stack_seek_history(DmMaterialStack* stack, uint64_t position);
/* color_space: 0 linear Rec.709, 1 sRGB, 2 ACEScg, 3 linear Rec.2020, 4 no colour but one number, such as a mask. */
int32_t dm_mat_stack_set_color_format(DmMaterialStack* stack, uint32_t color_depth, uint32_t color_space, uint32_t hdr_unclamped);
int32_t dm_mat_stack_register_custom_channel(
    DmMaterialStack* stack, const char* name,
    float r, float g, float b, float a,
    uint32_t color_depth, uint32_t color_space, uint32_t hdr_unclamped
);
int32_t dm_mat_stack_set_fill_custom_channel(DmMaterialStack* stack, uint32_t layer_id, const char* name, float r, float g, float b, float a);
uint32_t dm_mat_stack_paint_custom_3d_dab(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    const char* name, float cx, float cy, float cz, float r, float g, float b, float a,
    float radius, float strength, uint32_t falloff, uint32_t symmetry
);
const float* dm_mat_stack_custom_channel_ptr(const DmMaterialStack* stack, const char* name, uint32_t* out_width, uint32_t* out_height);
uint32_t dm_mat_stack_pack_channel_u16(const DmMaterialStack* stack, uint32_t channel_id, const char* custom_name_or_null, uint32_t srgb, uint16_t* out_u16, uint32_t out_cap);
uint32_t dm_mat_stack_pack_channel_f16(const DmMaterialStack* stack, uint32_t channel_id, const char* custom_name_or_null, uint16_t* out_u16, uint32_t out_cap);

/* --- First-Class Boolean Splits, Planar Cuts/Splits & Infinite-Line / Ray Operations --- */
typedef struct DmLineHit {
    float t;
    float pos_x, pos_y, pos_z;
    float nx, ny, nz;
    uint32_t tri_index;
    uint32_t entering;
} DmLineHit;

typedef struct DmLineClosest {
    uint32_t hit;
    float distance;
    float line_t;
    float line_x, line_y, line_z;
    float mesh_x, mesh_y, mesh_z;
    uint32_t tri_index;
    uint32_t nearest_vertex;
} DmLineClosest;

int32_t dm_boolean_split(DmScene* scene, DmMeshId mesh_a, DmMeshId mesh_b, DmMeshId* out_outer_id, DmMeshId* out_inner_id);
DmEditResult dm_planar_cut(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float nx, float ny, float nz, uint32_t keep_positive, uint32_t cap_holes);
int32_t dm_planar_split(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float nx, float ny, float nz, uint32_t cap_holes, DmMeshId* out_pos_id, DmMeshId* out_neg_id);
int32_t dm_line_planar_split(
    DmScene* scene, DmMeshId mesh_id,
    float ox, float oy, float oz, float dx, float dy, float dz,
    float vx, float vy, float vz, uint32_t cap_holes,
    DmMeshId* out_pos_id, DmMeshId* out_neg_id
);
DmEditResult dm_line_drill_hole(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz, float radius, uint32_t segments);
uint32_t dm_mesh_raycast_all_hits(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz, float t_max, DmLineHit* out_hits, uint32_t max_hits);
uint32_t dm_mesh_infinite_line_intersect(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz, DmLineHit* out_hits, uint32_t max_hits);
DmLineClosest dm_mesh_closest_point_to_line(const DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz);
uint32_t dm_mat_stack_paint_mask_3d_dab(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    float cx, float cy, float cz, float target_value,
    float radius, float strength, uint32_t falloff, uint32_t symmetry
);
int32_t dm_mat_stack_evaluate_dirty(DmMaterialStack* stack);
// RGBA texels. For channels other than 0, a copy that lasts until the next call for the same channel.
const float* dm_mat_stack_channel_ptr(const DmMaterialStack* stack, uint32_t channel_id, uint32_t* out_width, uint32_t* out_height);

int32_t dm_skeleton_compute_heat_weights(const DmSkeleton* skel, DmScene* scene, DmMeshId mesh_id, uint32_t diffusion_strength);
uint32_t dm_mat_stack_paint_3d_box_projection(
    DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id,
    float ox, float oy, float oz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float fx, float fy, float fz,
    float hx, float hy, float hz,
    float min_ndotf,
    uint32_t channel_mask,
    float r, float g, float b, float a, float metallic, float roughness, float height, float strength
);

/* --- Complete Selection & Topological Traversal Engine --- */
uint32_t dm_select_convert(DmScene* scene, DmMeshId mesh_id, uint32_t from_domain, uint32_t to_domain, uint32_t mode);
uint32_t dm_select_region_boundary_loop(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_select_loop_inner_region(DmScene* scene, DmMeshId mesh_id, uint32_t pick_smaller);
uint32_t dm_select_edge_chain(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, float max_turn_angle_rad, uint32_t stop_at_junctions, uint32_t stop_at_seams, uint32_t stop_at_sharp);
uint32_t dm_select_edge_loop(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, uint32_t stop_at_seams, uint32_t stop_at_sharp);
uint32_t dm_select_edge_ring_nth(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, uint32_t step_nth, uint32_t offset);
uint32_t dm_select_face_loop(DmScene* scene, DmMeshId mesh_id, uint32_t start_face, uint32_t guide_edge);
uint32_t dm_select_linked_flat_faces(DmScene* scene, DmMeshId mesh_id, uint32_t seed_face, float max_angle_rad, uint32_t coplanar_only);
uint32_t dm_select_linked_delimited(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t seed, uint32_t delimit_flags, float normal_angle_rad);
uint32_t dm_select_shortest_path_edge(DmScene* scene, DmMeshId mesh_id, uint32_t start_edge, uint32_t end_edge, uint32_t topology_distance);
uint32_t dm_select_shortest_path_face(DmScene* scene, DmMeshId mesh_id, uint32_t start_face, uint32_t end_face, uint32_t fill_region);
uint32_t dm_select_more(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t face_step);
uint32_t dm_select_less(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t face_step);
uint32_t dm_select_checker_deselect(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t keep_nth, uint32_t skip, uint32_t offset);
uint32_t dm_select_all(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t select);
uint32_t dm_select_invert(DmScene* scene, DmMeshId mesh_id, uint32_t domain);
uint32_t dm_select_random(DmScene* scene, DmMeshId mesh_id, uint32_t domain, float ratio, uint32_t seed);
uint32_t dm_select_mirror(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t axis, uint32_t extend);
uint32_t dm_select_similar(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t kind, uint32_t compare, float threshold);
uint32_t dm_select_by_trait(DmScene* scene, DmMeshId mesh_id, uint32_t kind, float param);
uint32_t dm_mesh_get_selected_indices(const DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t* out_indices, uint32_t max_count);
uint32_t dm_scene_enforce_selection_invariant(DmScene* scene, const uint64_t* allowed_ids, uint32_t allowed_count, int32_t allowed_domain);

/* --- Complete Blender 5.3 Menu Algorithm Suite (Normals, Clean Up, Shading, Topology, Sculpt/UV Menus) --- */
int32_t dm_normals_recompute_full(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_normals_recalculate_inside(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_normals_weighted(DmScene* scene, DmMeshId mesh_id, uint32_t mode, float weight_power);
uint32_t dm_normals_smooth(DmScene* scene, DmMeshId mesh_id, float factor, uint32_t iterations);
uint32_t dm_normals_spherize(DmScene* scene, DmMeshId mesh_id, float cx, float cy, float cz, float factor);
uint32_t dm_shade_faces(DmScene* scene, DmMeshId mesh_id, uint32_t smooth);
uint32_t dm_shade_auto_smooth(DmScene* scene, DmMeshId mesh_id, float angle_rad);
DmEditResult dm_clean_delete_loose(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_clean_make_planar_faces(DmScene* scene, DmMeshId mesh_id, float factor, uint32_t iterations);
uint32_t dm_mesh_snap_to_symmetry(DmScene* scene, DmMeshId mesh_id, uint32_t axis, float threshold, float factor, uint32_t pos_to_neg);
DmEditResult dm_mesh_split_selection(DmScene* scene, DmMeshId mesh_id);
DmEditResult dm_mesh_merge_at_center(DmScene* scene, DmMeshId mesh_id);
int32_t dm_mesh_set_origin(DmScene* scene, DmMeshId mesh_id, uint32_t mode);
int32_t dm_edge_rotate(DmScene* scene, DmMeshId mesh_id, uint32_t edge_id, uint32_t cw);
uint32_t dm_face_beautify_fill(DmScene* scene, DmMeshId mesh_id, float max_angle_rad, uint32_t max_passes);
DmEditResult dm_edge_unsubdivide(DmScene* scene, DmMeshId mesh_id, uint32_t iterations);
uint32_t dm_select_side_of_active(DmScene* scene, DmMeshId mesh_id, uint32_t domain, uint32_t active_idx, uint32_t axis, uint32_t positive_side, float threshold);
uint32_t dm_sculpt_mask_sharpen(DmScene* scene, DmMeshId mesh_id, float contrast);
uint32_t dm_sculpt_face_set_from_masked(DmScene* scene, DmMeshId mesh_id, float threshold, int32_t new_face_set_id);
uint32_t dm_uv_randomize_islands(DmScene* scene, DmMeshId mesh_id, float off_u, float off_v, float max_rot_rad, float scale_min, float scale_max, uint32_t seed);

/* --- CAD Provenance Bridge (dittoCAD) --- */
DmMeshId dm_cad_ingest_tessellation(
    DmScene* scene,
    uint64_t body_id,
    const float* positions_xyz,
    const float* normals_xyz, /* nullable */
    uint32_t vert_count,
    const uint32_t* tri_indices,
    const uint32_t* tri_cad_face_ids,
    uint32_t tri_count
);
DmCadFaceRef dm_cad_provenance_of_face(const DmScene* scene, DmMeshId mesh_id, uint32_t mesh_face);
uint32_t dm_cad_select_by_face(DmScene* scene, DmMeshId mesh_id, uint64_t body_id, uint32_t cad_face_id);

/* --- Zero-Dep Scene Interchange (glTF 2.0 GLB / USD ASCII / FBX ASCII) & OpenEXR/PNG --- */
void dm_bytes_free(uint8_t* ptr, size_t len);
uint8_t* dm_io_export_glb_scene(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, size_t* out_len);
DmMeshId dm_io_import_glb_scene(DmScene* scene, const uint8_t* bytes, size_t len, DmSkeleton** out_skel);
uint8_t* dm_io_export_usda(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, size_t* out_len);
DmMeshId dm_io_import_usda(DmScene* scene, const uint8_t* bytes, size_t len, DmSkeleton** out_skel);
uint8_t* dm_io_export_fbx_ascii(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, size_t* out_len);
DmMeshId dm_io_import_fbx_ascii(DmScene* scene, const uint8_t* bytes, size_t len, DmSkeleton** out_skel);
uint8_t* dm_mat_stack_export_exr(const DmMaterialStack* stack, uint32_t use_half_f16, size_t* out_len);
uint8_t* dm_mat_stack_export_png(const DmMaterialStack* stack, uint32_t channel_idx, uint32_t bits16, uint32_t srgb, size_t* out_len);

/* --- Bezier F-Curve & NLA Multi-Track Animation Engine --- */
typedef struct DmNlaStack DmNlaStack;
DmNlaStack* dm_nla_create(void);
void dm_nla_destroy(DmNlaStack* stack);
uint32_t dm_nla_add_track(DmNlaStack* stack, const char* name);
int32_t dm_nla_add_fcurve_strip(DmNlaStack* stack, uint32_t track_idx, float start_frame, float end_frame, uint32_t blend_mode, float influence, const char* data_path, const float* frames, const float* values, uint32_t key_count);
float dm_nla_evaluate_scalar(const DmNlaStack* stack, float frame, const char* data_path);
uint32_t dm_nla_apply_to_shape_keys(const DmNlaStack* stack, DmScene* scene, DmMeshId mesh_id, float frame);

/* --- General Procedural Geometry Nodes DAG VM --- */
typedef struct DmGeoGraph DmGeoGraph;
DmGeoGraph* dm_geo_graph_create(void);
void dm_geo_graph_destroy(DmGeoGraph* g);
uint32_t dm_geo_graph_add_cube(DmGeoGraph* g, float size);
uint32_t dm_geo_graph_add_icosphere(DmGeoGraph* g, float radius, uint32_t subdivisions);
uint32_t dm_geo_graph_add_curve_helix(DmGeoGraph* g, float radius, float height, float turns, uint32_t resolution);
uint32_t dm_geo_graph_add_curve_to_mesh(DmGeoGraph* g, uint32_t curve_node, float profile_radius, uint32_t profile_sides, uint32_t fill_caps);
uint32_t dm_geo_graph_add_set_position_noise(DmGeoGraph* g, uint32_t input, float scale, float amplitude, uint32_t octaves, uint32_t seed, uint32_t along_normal);
uint32_t dm_geo_graph_add_distribute_points(DmGeoGraph* g, uint32_t input, uint32_t count, float min_distance, uint32_t seed);
uint32_t dm_geo_graph_add_instance_on_points(DmGeoGraph* g, uint32_t points, uint32_t instance, uint32_t align_to_normal, float scale_min, float scale_max, uint32_t random_yaw, uint32_t seed);
void dm_geo_graph_set_output(DmGeoGraph* g, uint32_t node_id);
DmMeshId dm_geo_graph_evaluate_into_scene(DmGeoGraph* g, DmScene* scene);
DmMeshId dm_geo_graph_eval_bytecode(
    DmScene* scene, DmMeshId target_mesh_id, uint32_t node_count,
    const uint32_t* kinds, const uint32_t* in0s, const uint32_t* in1s,
    const float* params, uint32_t output_idx);

/* --- XPBD Cloth / Soft-Body & 3D Rigid-Body Physics Solvers --- */
typedef struct DmClothSim DmClothSim;
typedef struct DmRigidWorld DmRigidWorld;
DmClothSim* dm_cloth_create(const DmScene* scene, DmMeshId mesh_id, uint32_t use_pressure, float pressure, float stretch_compliance, float bend_compliance);
void dm_cloth_destroy(DmClothSim* sim);
uint32_t dm_cloth_pin_y_above(DmClothSim* sim, const DmScene* scene, DmMeshId mesh_id, float y_min);
int32_t dm_cloth_set_wind(DmClothSim* sim, float wx, float wy, float wz, float drag);
int32_t dm_cloth_step(DmClothSim* sim, DmScene* scene, DmMeshId mesh_id, float dt, uint32_t substeps, uint32_t has_sphere, float cx, float cy, float cz, float radius, uint32_t has_ground, float ground_y);
DmRigidWorld* dm_rigid_world_create(float gravity_y, uint32_t has_ground, float ground_y);
void dm_rigid_world_destroy(DmRigidWorld* w);
uint32_t dm_rigid_world_add_sphere(DmRigidWorld* w, float x, float y, float z, float radius, float mass, float restitution, float friction);
uint32_t dm_rigid_world_add_box(DmRigidWorld* w, float x, float y, float z, float hx, float hy, float hz, float mass, float restitution, float friction);
int32_t dm_rigid_world_step(DmRigidWorld* w, float dt, uint32_t substeps);
int32_t dm_rigid_world_get_pose(const DmRigidWorld* w, uint32_t body_idx, float* out_pos3, float* out_quat4);

/* --- Additional Primitives, Curves/NURBS/Metaballs, Data Transfer, Dual Mesh & Cloth Self-Collision --- */
DmMeshId dm_mesh_create_uv_sphere(DmScene* scene, float radius, uint32_t segments, uint32_t rings);
DmMeshId dm_mesh_create_quad_sphere(DmScene* scene, float radius, uint32_t subdivisions);
DmMeshId dm_mesh_create_cylinder(DmScene* scene, float radius, float depth, uint32_t vertices, uint32_t cap_ends);
DmMeshId dm_mesh_create_cone(DmScene* scene, float radius_bottom, float radius_top, float depth, uint32_t vertices, uint32_t cap_ends);
DmMeshId dm_mesh_create_capsule(DmScene* scene, float radius, float height, uint32_t segments, uint32_t hemi_rings);
DmMeshId dm_mesh_create_bezier_tube(DmScene* scene, const float* points_xyz, uint32_t point_count, uint32_t cyclic, uint32_t samples_per_seg, float radius, uint32_t sides, uint32_t fill_caps);
DmMeshId dm_mesh_create_metaballs(DmScene* scene, const float* balls_xyzr, uint32_t ball_count, float threshold, float voxel_size);
DmMeshId dm_mesh_dual(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_transfer_data(DmScene* scene, DmMeshId source_id, DmMeshId target_id, uint32_t flags, float max_distance);
int32_t dm_mesh_apply_transform(DmScene* scene, DmMeshId mesh_id);
int32_t dm_cloth_set_self_collision(DmClothSim* sim, uint32_t enabled, float self_thickness);

/* --- Binary FBX 7.4, Hair Grooming/XPBD, 3D Smoke/Fluid & Grease Pencil v3 --- */
uint8_t* dm_io_export_fbx_binary(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, size_t* out_len);
DmMeshId dm_io_import_fbx_auto(DmScene* scene, const uint8_t* bytes, size_t len, DmSkeleton** out_skel);
/* Takes the mesh of an imported file apart into the objects of the file. Returns their number, or 0 for a single one.
   When they fit in out_ids, the mesh is gone and the new meshes are written there. */
size_t dm_mesh_split_imported_parts(DmScene* scene, DmMeshId mesh_id, DmMeshId* out_ids, size_t cap);
typedef struct DmHairGroom DmHairGroom;
DmHairGroom* dm_hair_scatter_on_mesh(const DmScene* scene, DmMeshId mesh_id, uint32_t strand_count, uint32_t points_per_strand, float length, float root_radius, float tip_radius, uint32_t seed);
void dm_hair_destroy(DmHairGroom* h);
uint32_t dm_hair_groom_brush(DmHairGroom* h, uint32_t kind, float cx, float cy, float cz, float dx, float dy, float dz, float radius, float strength);
int32_t dm_hair_step_physics(DmHairGroom* h, float gx, float gy, float gz, float wx, float wy, float wz, float stiffness, float damping, float dt, uint32_t substeps);
DmMeshId dm_hair_to_ribbon_mesh(const DmHairGroom* h, DmScene* scene, float cam_x, float cam_y, float cam_z);
typedef struct DmSmokeGrid DmSmokeGrid;
DmSmokeGrid* dm_smoke_create(uint32_t nx, uint32_t ny, uint32_t nz);
void dm_smoke_destroy(DmSmokeGrid* s);
int32_t dm_smoke_add_emitter(DmSmokeGrid* s, float cx, float cy, float cz, float radius, float density, float temp, float vx, float vy, float vz);
int32_t dm_smoke_step(DmSmokeGrid* s, float dt, uint32_t pressure_iters);
DmMeshId dm_smoke_extract_mesh(const DmSmokeGrid* s, DmScene* scene, float iso_threshold, float min_x, float min_y, float min_z, float max_x, float max_y, float max_z);
typedef struct DmGreasePencil DmGreasePencil;
DmGreasePencil* dm_gp_create(void);
void dm_gp_destroy(DmGreasePencil* gp);
int32_t dm_gp_add_stroke(DmGreasePencil* gp, int32_t frame_number, const float* pts_xyzp, uint32_t point_count, float line_width, uint32_t cyclic, float r, float g, float b, float a);
DmMeshId dm_gp_to_render_mesh(const DmGreasePencil* gp, DmScene* scene, int32_t frame_number, float cam_x, float cam_y, float cam_z);

/* --- Frontend Viewport Engine (Multi-Object Raycast, Zero-Copy Edit Overlay, Gizmo Drag, Box/Circle/Lasso Pick) --- */
typedef struct DmSceneRayHit {
    DmMeshId mesh_id;
    DmRayHit hit;
} DmSceneRayHit;

typedef struct DmEditOverlayView {
    const uint32_t* edge_pairs;
    const uint8_t* edge_flags; /* bit0=selected, bit1=seam, bit2=sharp, bit3=boundary */
    uint32_t edge_count;
    uint32_t _pad0;
    const uint64_t* vert_select_words;
    uint32_t vert_select_word_count;
    uint32_t face_select_word_count;
    const uint64_t* face_select_words;
    const float* uv0_xy;
    const float* color0_rgba;
    const float* sculpt_mask;
    const int32_t* face_set;
    uint32_t vertex_count;
    uint32_t face_count;
} DmEditOverlayView;

uint32_t dm_scene_mesh_count(const DmScene* scene);
/* Draws the meshes with or without the colours of their vertices. Cheap enough to call for every frame. */
void dm_scene_show_vertex_colors(DmScene* scene, uint32_t shown);
uint32_t dm_scene_mesh_ids(const DmScene* scene, DmMeshId* out_ids, uint32_t max_count);
DmMeshId dm_scene_duplicate_mesh(DmScene* scene, DmMeshId mesh_id);
int32_t dm_mesh_set_transform(DmScene* scene, DmMeshId mesh_id, const float* mat4_col_major);
int32_t dm_mesh_get_transform(const DmScene* scene, DmMeshId mesh_id, float* out_mat4_col_major);
int32_t dm_mesh_set_visible(DmScene* scene, DmMeshId mesh_id, uint32_t visible);
int32_t dm_mesh_get_visible(const DmScene* scene, DmMeshId mesh_id);
DmSceneRayHit dm_scene_raycast(DmScene* scene, float ox, float oy, float oz, float dx, float dy, float dz, float t_max);
/* The visible meshes a ray meets, front to back: ids and distances of at most max. Returns how many. */
uint32_t dm_scene_raycast_all(DmScene* scene, float ox, float oy, float oz, float dx, float dy, float dz, float t_max, uint64_t* out_ids, float* out_t, uint32_t max);
int32_t dm_mesh_sync_edit_overlay(DmScene* scene, DmMeshId mesh_id, DmEditOverlayView* out_view);
uint32_t dm_edit_begin_transform(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_edit_update_transform(DmScene* scene, DmMeshId mesh_id, const float* delta_mat4);
int32_t dm_edit_end_transform(DmScene* scene, DmMeshId mesh_id);
int32_t dm_edit_cancel_transform(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_select_box_ndc(DmScene* scene, DmMeshId mesh_id, const float* view_proj16, uint32_t domain, float min_x, float min_y, float max_x, float max_y, uint32_t op_mode, uint32_t xray);
uint32_t dm_select_circle_ndc(DmScene* scene, DmMeshId mesh_id, const float* view_proj16, uint32_t domain, float cx, float cy, float radius_ndc, float aspect, uint32_t op_mode, uint32_t xray);
uint32_t dm_select_lasso_ndc(DmScene* scene, DmMeshId mesh_id, const float* view_proj16, uint32_t domain, const float* poly_xy, uint32_t point_count, uint32_t op_mode, uint32_t xray);

/* --- Diagnostics, Seam-Split Surface Render, Seam-Clean 2D UV Overlay, Fast PNG Decode --- */
typedef struct DmSurfaceRenderView {
    const DmMoonshineVertex48* moonshine_vertices;
    const uint32_t* tri_indices;
    const uint32_t* tri_material_slots;
    uint32_t vertex_count;
    uint32_t tri_count;
    uint32_t material_count;
    uint32_t _pad0;
    float bounds_min[3];
    float bounds_max[3];
    uint64_t geometry_generation;
    uint64_t topology_generation;
    uint64_t attribute_generation;
} DmSurfaceRenderView;

typedef struct DmUvOverlayView {
    const float* uv_edge_pairs; /* [u0, v0, u1, v1, ...] */
    const uint8_t* uv_edge_flags;
    uint32_t edge_count;
    uint32_t _pad0;
} DmUvOverlayView;

typedef struct DmMeshStats {
    uint32_t vertex_count;
    uint32_t edge_count;
    uint32_t face_count;
    uint32_t tri_count;
    uint32_t boundary_edges;
    uint32_t non_manifold_edges;
    uint32_t degenerate_tris;
    uint32_t is_watertight;
    float surface_area;
    float signed_volume;
    uint32_t material_count;
    uint32_t _pad0;
} DmMeshStats;

typedef struct DmBoneInfo {
    int32_t parent;
    float head[3];
    float tail[3];
    float roll;
    float pose_location[3];
    float pose_rotation[4];
    float pose_scale[3];
    uint32_t deform;
    uint32_t connected;
} DmBoneInfo;

uint32_t dm_last_error_len(void);
uint32_t dm_last_error_copy(uint8_t* out_utf8, uint32_t cap);

int32_t dm_mesh_sync_surface_render_view(DmScene* scene, DmMeshId mesh_id, DmSurfaceRenderView* out_view);
int32_t dm_mesh_sync_uv_overlay(DmScene* scene, DmMeshId mesh_id, DmUvOverlayView* out_view);
uint32_t dm_mesh_material_count(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_material_name(const DmScene* scene, DmMeshId mesh_id, uint32_t slot_idx, uint8_t* out_utf8, uint32_t cap);
/* Whether a material slot shows only the fronts of its faces. Rays pass through hidden backs too. */
uint32_t dm_mesh_material_hides_backs(const DmScene* scene, DmMeshId mesh_id, uint32_t slot_idx);
uint32_t dm_mesh_set_material_hides_backs(DmScene* scene, DmMeshId mesh_id, uint32_t slot_idx, uint32_t hides);

/* What an imported FBX or GLB file says about a material. Channels are linear and multiply the pictures, which are numbers
   for dm_mesh_imported_picture, or -1. The opacity in base_color counts only when opaque is 0. */
typedef struct DmImportedMaterial {
    float base_color[4];
    float metallic;
    float roughness;
    float emissive[3];
    float normal_scale;
    float occlusion_strength;
    uint32_t opaque;
    int32_t base_picture;
    int32_t metal_rough_picture; /* roughness in green, metal in blue */
    int32_t occlusion_picture;   /* in red */
    int32_t normal_picture;
    int32_t emissive_picture;
} DmImportedMaterial;
/* Returns 0 when the file says nothing about the slot. */
uint32_t dm_mesh_imported_material(const DmScene* scene, DmMeshId mesh_id, uint32_t slot_idx, DmImportedMaterial* out);
/* A PNG, JPEG or WebP file from inside the imported file. The bytes stay until the materials are forgotten. */
const uint8_t* dm_mesh_imported_picture(const DmScene* scene, DmMeshId mesh_id, uint32_t picture, size_t* out_len);
uint32_t dm_mesh_imported_picture_name(const DmScene* scene, DmMeshId mesh_id, uint32_t picture, uint8_t* out_utf8, uint32_t cap);
/* Call this once they have been read. Pictures shared with other meshes of the file stay for those. */
void dm_mesh_forget_imported_materials(DmScene* scene, DmMeshId mesh_id);

uint8_t* dm_image_decode_png_rgba8(const uint8_t* png_bytes, size_t png_len, uint32_t* out_width, uint32_t* out_height, size_t* out_byte_len);
float* dm_image_decode_png_rgba32f(const uint8_t* png_bytes, size_t png_len, uint32_t srgb_to_linear, uint32_t* out_width, uint32_t* out_height, size_t* out_float_len);
void dm_floats_free(float* ptr, size_t float_len);

uint32_t dm_mesh_get_name(const DmScene* scene, DmMeshId mesh_id, uint8_t* out_utf8, uint32_t cap);
int32_t dm_mesh_set_name(DmScene* scene, DmMeshId mesh_id, const uint8_t* name_utf8, size_t name_len);
int32_t dm_mesh_get_bounds(const DmScene* scene, DmMeshId mesh_id, float* out_min3, float* out_max3);
int32_t dm_mesh_audit_stats(const DmScene* scene, DmMeshId mesh_id, DmMeshStats* out_stats);
int32_t dm_mesh_repair_manifold(DmScene* scene, DmMeshId mesh_id, float weld_eps);
uint32_t dm_mesh_undo_count(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_redo_count(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_undo_label(const DmScene* scene, DmMeshId mesh_id, uint32_t idx, uint8_t* out_utf8, uint32_t cap);
uint32_t dm_mesh_redo_label(const DmScene* scene, DmMeshId mesh_id, uint32_t idx, uint8_t* out_utf8, uint32_t cap);
int32_t dm_mesh_clear_undo(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_pick_vertex_ndc(const DmScene* scene, DmMeshId mesh_id, const float* view_proj16, float ndc_x, float ndc_y, float max_ndc_dist);
uint32_t dm_mesh_pick_edge_ndc(DmScene* scene, DmMeshId mesh_id, const float* view_proj16, float ndc_x, float ndc_y, float max_ndc_dist);
/* All vertices (domain 0), edges (1) or faces (2) under a place of the view: what shows first, then what is covered, front to back. Returns how many. */
uint32_t dm_mesh_elements_under_ndc(DmScene* scene, DmMeshId mesh_id, const float* view_proj16, uint32_t domain, float ndc_x, float ndc_y, float reach, float aspect, uint32_t* out_indices, uint32_t max);
int32_t dm_mesh_edge(const DmScene* scene, DmMeshId mesh_id, uint32_t edge_id, uint32_t* out_vertices2, uint32_t* out_selected);
int32_t dm_edit_set_edge_seam(DmScene* scene, DmMeshId mesh_id, uint32_t edge_id, uint32_t seam);
int32_t dm_edit_set_edge_sharp(DmScene* scene, DmMeshId mesh_id, uint32_t edge_id, uint32_t sharp);
int32_t dm_edit_set_edge_crease(DmScene* scene, DmMeshId mesh_id, uint32_t edge_id, float crease);

uint32_t dm_skeleton_bone_count(const DmSkeleton* skel);
int32_t dm_skeleton_get_bone_info(const DmSkeleton* skel, uint32_t bone_idx, DmBoneInfo* out_info);
uint32_t dm_skeleton_get_bone_name(const DmSkeleton* skel, uint32_t bone_idx, uint8_t* out_utf8, uint32_t cap);
/* The clips of a skeleton. Imported files bring them, and projects, GLB and FBX files keep them. */
uint32_t dm_skeleton_clip_count(const DmSkeleton* skel);
uint32_t dm_skeleton_get_clip_name(const DmSkeleton* skel, uint32_t clip, uint8_t* out_utf8, uint32_t cap);
/* The seconds from the start of a clip to its last key. */
float dm_skeleton_get_clip_length(const DmSkeleton* skel, uint32_t clip);
/* Writes where the bones are at a moment of a clip, six numbers each: head and tail. Returns how many bones there are. */
uint32_t dm_skeleton_eval_clip_bones(const DmSkeleton* skel, uint32_t clip, float time, float* out_heads_tails, uint32_t max_bones);
/* Shows a mesh at a moment of a clip, until dm_mesh_end_clip. That is no edit: files, and the next edit, have the mesh as it
   was before. The skeleton keeps its pose. */
int32_t dm_skeleton_show_clip(const DmSkeleton* skel, DmScene* scene, DmMeshId mesh_id, uint32_t clip, float time);
int32_t dm_mesh_end_clip(DmScene* scene, DmMeshId mesh_id);
int32_t dm_skeleton_set_bone_name(DmSkeleton* skel, uint32_t bone_idx, const uint8_t* name_utf8, size_t name_len);
/* Changes the rest of a bone so that, in the pose it has now, it goes from a head to a tail. The roll is that at rest. */
int32_t dm_skeleton_place_bone(DmSkeleton* skel, uint16_t bone_id, float hx, float hy, float hz, float tx, float ty, float tz, float roll);
/* Makes the pose of a skeleton its rest. The meshes it moves take their shape as theirs with dm_skin_capture_rest_pose. */
int32_t dm_skeleton_apply_pose(DmSkeleton* skel);
/* Moves, turns and scales all bones at rest with a column-major matrix. They keep their pose. A mesh that is moved with
   them keeps its own with dm_skin_transform. 0, with nothing changed, if the matrix flattens space. */
int32_t dm_skeleton_transform(DmSkeleton* skel, const float* mat4);
/* Tells a mesh that its bones were moved with it, by the matrix that its vertices were just moved with. Undo takes this
   back as part of the edit that is open, so call it between dm_mesh_begin_edit and dm_mesh_end_edit. */
int32_t dm_skin_transform(DmScene* scene, DmMeshId mesh_id, const float* mat4);
/* Takes a bone out of use: no name, no weights when binding, its children go to its parent. Its number stays. */
int32_t dm_skeleton_retire_bone(DmSkeleton* skel, uint16_t bone_id);
/* The rolls at rest in radians. Returns how many it wrote. */
uint32_t dm_skeleton_get_rolls(const DmSkeleton* skel, float* out_rolls, uint32_t max_bones);
/* Position of the skeleton as it is now in its history: a new one if it changed since the last call. It starts at 0. */
uint64_t dm_skeleton_history_position(DmSkeleton* skel);
/* Puts the skeleton back as it was at a position. 0, with nothing changed, if there is no such position. */
int32_t dm_skeleton_seek_history(DmSkeleton* skel, uint64_t position);
uint32_t dm_skeleton_eval_world_bones(const DmSkeleton* skel, float* out_heads_xyz, float* out_tails_xyz, uint32_t max_bones);
int32_t dm_nla_add_bone_strip(DmNlaStack* stack, uint32_t track_idx, float start_frame, float end_frame, uint32_t blend_mode, float influence, uint16_t bone_id, const float* times, const float* locs_xyz, const float* rots_xyzw, const float* scales_xyz, uint32_t key_count);
uint32_t dm_nla_apply_to_skeleton(const DmNlaStack* stack, DmSkeleton* skel, float frame);

uint32_t dm_modifier_count(const DmScene* scene, DmMeshId mesh_id);
uint32_t dm_modifier_get_info(const DmScene* scene, DmMeshId mesh_id, uint32_t idx, uint32_t* out_kind, uint32_t* out_enabled, uint8_t* out_name_utf8, uint32_t name_cap);
int32_t dm_modifier_set_enabled(DmScene* scene, DmMeshId mesh_id, uint32_t idx, uint32_t enabled);
int32_t dm_modifier_remove(DmScene* scene, DmMeshId mesh_id, uint32_t idx);
int32_t dm_modifier_move(DmScene* scene, DmMeshId mesh_id, uint32_t from_idx, uint32_t to_idx);
int32_t dm_modifier_clear(DmScene* scene, DmMeshId mesh_id);
int32_t dm_modifier_set_slot(
    DmScene* scene, DmMeshId mesh_id, uint32_t idx, uint32_t kind, uint32_t enabled,
    float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7);
DmEditResult dm_modifier_apply_at(DmScene* scene, DmMeshId mesh_id, uint32_t idx);
uint32_t dm_modifier_add_subsurf(DmScene* scene, DmMeshId mesh_id, uint32_t levels);
uint32_t dm_modifier_add_mirror(DmScene* scene, DmMeshId mesh_id, uint32_t axis, uint32_t bisect, float weld_threshold);
uint32_t dm_modifier_add_solidify(DmScene* scene, DmMeshId mesh_id, float thickness, float offset);
uint32_t dm_modifier_add_bevel(DmScene* scene, DmMeshId mesh_id, float width, uint32_t segments, float profile);
uint32_t dm_modifier_add_decimate(DmScene* scene, DmMeshId mesh_id, float ratio, uint32_t preserve_boundaries);
uint32_t dm_modifier_add_voxel_remesh(DmScene* scene, DmMeshId mesh_id, float voxel_size, uint32_t smooth_iters);
uint32_t dm_modifier_add_smooth(DmScene* scene, DmMeshId mesh_id, float strength, uint32_t iterations);
uint32_t dm_modifier_add_array(DmScene* scene, DmMeshId mesh_id, uint32_t count, float ox, float oy, float oz);
DmEditResult dm_modifier_apply_all(DmScene* scene, DmMeshId mesh_id);
/// Applies the modifier at `idx`, or with UINT32_MAX every enabled one, to a mesh with painted textures. A Voxel Remesh
/// among them moves the layers of `stack` (may be null) to a new UV layout. The status codes are those of
/// dm_mesh_dynamesh; on an error, 0 is returned and nothing has changed.
int32_t dm_modifier_apply_painted(
    DmScene* scene,
    DmMeshId mesh_id,
    uint32_t idx,
    DmMaterialStack* stack,
    DmDynaMeshReport* out_report
);

uint32_t dm_mat_stack_layer_count(const DmMaterialStack* stack);
uint32_t dm_mat_stack_layer_info(const DmMaterialStack* stack, uint32_t idx, uint32_t* out_id, uint32_t* out_kind, uint32_t* out_visible, float* out_opacity, uint32_t* out_blend, uint32_t* out_channels, uint8_t* out_name_utf8, uint32_t name_cap);
int32_t dm_mat_stack_remove_layer(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_move_layer(DmMaterialStack* stack, uint32_t from_idx, uint32_t to_idx);
// Puts a layer directly above (above != 0) or below another one, into the list or group that holds it.
int32_t dm_mat_stack_place_layer(DmMaterialStack* stack, uint32_t layer_id, uint32_t target_id, uint32_t above);
int32_t dm_mat_stack_udim_grid(const DmMaterialStack* stack, uint32_t* out_cols, uint32_t* out_rows);
/* Replaces a channel of a Paint layer with finished pixels, the row at v = 0 first. channel is 0 to 6 as in
   dm_mat_stack_load_png_into_paint_layer, 7 for opacity, or 8 for the custom channel `name`, which must be registered.
   9 is the mask of a layer of any kind, which starts anew from the picture: 0 hides and 1 shows, and what coverage leaves
   out is hidden.
   components is 1, 3 or 4 (the fourth is left out). depth is 0 for uint8_t and 1 for uint16_t, whose largest value stands
   for 1, or 2 for float. srgb != 0 converts colors to linear light. coverage says how much of each texel is painted, has one
   component and the same size, and may be null for all of it. Normals share theirs with the height and AO with the base color.
   Pictures of another size than the texture set are resampled. Returns 1 when set. */
int32_t dm_mat_stack_set_layer_pixels(DmMaterialStack* stack, uint32_t layer_id, uint32_t channel, const char* name, uint32_t width, uint32_t height, uint32_t components, uint32_t depth, const void* texels, uint32_t srgb, uint32_t coverage_depth, const void* coverage);
/* Paint layers and masks can keep how they were painted: steps, the lowest first, which are strokes or finished pixels. The layer
   shows what they come out as, and is painted again when they change. Strokes of the paint brush become steps by themselves.
   docs/layer-steps.md describes the bytes. */
/* Hands over a picture for the next dm_mat_stack_set_layer_steps, where it is named by the number that this returns (from 0,
   or -1). The top row comes first, components is 1 to 4 with an opacity as the last of 2 or 4, and depth and srgb are as in
   dm_mat_stack_set_layer_pixels. */
int32_t dm_mat_stack_stage_step_picture(DmMaterialStack* stack, uint32_t width, uint32_t height, uint32_t components, uint32_t depth, uint32_t srgb, const void* texels);
/* Gives a Paint layer other steps, or the mask of any layer if of_mask != 0, and paints them on the mesh. One step of the
   history. With len 0 the layer stays as it is and forgets its steps. Forgets the staged pictures. Returns 1, or 0 when nothing
   changed because something in the bytes is wrong. */
int32_t dm_mat_stack_set_layer_steps(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id, uint32_t of_mask, const uint8_t* bytes, size_t len);
/* The steps of a layer or its mask, or null without any. Free them with dm_bytes_free. */
uint8_t* dm_mat_stack_layer_steps(DmMaterialStack* stack, uint32_t layer_id, uint32_t of_mask, size_t* out_len);
/* Strokes without any layers, for importers that mix them on their own. A model has three corners for each triangle, with three
   floats for each position and normal and two for each uv, and the material slot of each triangle. */
typedef struct DmStrokeModel DmStrokeModel;
DmStrokeModel* dm_stroke_model_create(const float* positions, const float* normals, const float* uvs, const uint32_t* slots, uint32_t triangle_count);
void dm_stroke_model_destroy(DmStrokeModel* model);
/* As dm_mat_stack_stage_step_picture, but the model keeps its pictures until it is destroyed. */
int32_t dm_stroke_model_add_picture(DmStrokeModel* model, uint32_t width, uint32_t height, uint32_t components, uint32_t depth, uint32_t srgb, const void* texels);
/* Paints runs of strokes, each on its own, on the faces with the material `slot` (UINT32_MAX for all) and a texture of this size.
   docs/layer-steps.md describes the bytes that go in and come out. Free them with dm_bytes_free. Null if something is wrong. */
uint8_t* dm_stroke_model_paint(DmStrokeModel* model, uint32_t slot, uint32_t width, uint32_t height, const uint8_t* bytes, size_t len, size_t* out_len);
/* Drags what is painted along with runs of strokes, on `count` canvases at once. `components` has the numbers of color of each,
   1 to 4, and `canvases` holds one canvas after the other: the colors of all its texels, and then how much of each is covered.
   docs/layer-steps.md tells what `sources` and `clear` have for each texel. Returns 1, or 0 when nothing changed because something
   is wrong. */
int32_t dm_stroke_model_smudge(DmStrokeModel* model, uint32_t slot, uint32_t width, uint32_t height, const uint8_t* bytes, size_t len, const uint32_t* sources, const uint8_t* clear, const uint32_t* components, uint32_t count, float* canvases);
int32_t dm_mat_stack_load_png_into_paint_layer(DmMaterialStack* stack, uint32_t layer_id, uint32_t channel_id, const uint8_t* png_bytes, size_t png_len, uint32_t srgb_to_linear);
uint32_t dm_mat_stack_paint_2d_dab(DmMaterialStack* stack, uint32_t layer_id, float u, float v, uint32_t channel_mask, float r, float g, float b, float a, float metallic, float roughness, float height, float radius_uv, float strength, uint32_t falloff, uint32_t record_undo);
uint32_t dm_mat_stack_pack_channel_rgba8(const DmMaterialStack* stack, uint32_t channel_id, uint32_t srgb, uint8_t* out_rgba8, uint32_t out_cap);
int32_t dm_mat_stack_dirty_rect(const DmMaterialStack* stack, uint32_t* out_rect4);
const uint32_t* dm_mesh_tri_to_face(const DmScene* scene, DmMeshId mesh_id, uint32_t* out_count);
int32_t dm_mat_stack_set_fill_values(DmMaterialStack* stack, uint32_t layer_id, float r, float g, float b, float a, float metallic, float roughness, float height, float em_r, float em_g, float em_b);
/* The emissive map of a fill or a brush is linear. Its alpha tells how bright it is, as in dm_mat_stack_pack_dirty_pbr. */
int32_t dm_mat_stack_set_fill_pbr_maps(DmMaterialStack* stack, uint32_t layer_id, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb);
/* For a mesh with several materials: notes what a Fill layer that was just added shows on the faces of material `slot`.
   normal_argb holds tangent normals with green along V. Every pointer but base_argb may be null. The notes hold until
   the next step of the history: joining them or a remesh makes one set of maps of them. Returns 1 when noted. */
int32_t dm_mat_stack_set_slot_maps(DmMaterialStack* stack, uint32_t layer_id, uint32_t slot, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb, const int32_t* normal_argb);
/* Makes one set of maps of the noted ones if every material has its own place in the UV square. Returns 0 when materials
   share texels: a remesh with this stack still gives each its own maps, but until then the layers show one in place of
   the others. */
int32_t dm_mat_stack_join_slot_maps(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id);
/* Returns 1 while the layers show one material in place of others. */
int32_t dm_mat_stack_has_slot_maps(const DmMaterialStack* stack);
/* For a fill layer with maps: the edge of its maps in the low 32 bits, and the edge that would match the detail
   of the texture set in the high 32 bits. 0 for any other layer. */
uint64_t dm_mat_stack_fill_map_detail(DmMaterialStack* stack, uint32_t layer_id);
uint32_t dm_mat_stack_paint_3d_material_dab(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id, float cx, float cy, float cz, uint32_t channel_mask, float r, float g, float b, float a, float metallic, float roughness, float height, float radius, float strength, uint32_t falloff, uint32_t symmetry, float sym_ox, float sym_oy, float sym_oz, uint32_t radial_count, uint32_t radial_axis, uint32_t eraser, float tiling, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb);

uint8_t* dm_scene_export_d3d(const DmScene* scene, const DmSkeleton* skel, size_t* out_len);
uint32_t dm_scene_import_d3d(DmScene* scene, const uint8_t* bytes, size_t len, DmMeshId* out_mesh_ids, uint32_t max_ids, DmSkeleton** out_skel);

/* Serializes the given meshes and skeletons, in this order. Null on failure, see dm_last_error. */
uint8_t* dm_scene_export_project(const DmScene* scene, const DmMeshId* mesh_ids, uint32_t mesh_count, const DmSkeleton* const* skeletons, uint32_t skeleton_count, size_t* out_len);
/* Adds the meshes of a .d3d archive and returns how many there were, or -1, see dm_last_error. They are the last ones
   that dm_scene_mesh_ids lists. */
int32_t dm_scene_import_project(DmScene* scene, const uint8_t* bytes, size_t len);
/* The next skeleton that dm_scene_import_project read, or null after the last one. The caller owns it. */
DmSkeleton* dm_scene_take_skeleton(DmScene* scene);

/* Cross-platform Vulkan/Metal hardware 3D viewport renderer (dittomesh-gpu via wgpu). */
typedef struct DmGpuContext DmGpuContext;

typedef struct DmGpuMaterialSlot {
    uint64_t base_tex_key;
    uint64_t aorm_tex_key;
    uint64_t emissive_tex_key;
    uint64_t normal_tex_key;
    uint64_t openpbr_tex_key;
    int32_t udim_cols;
    int32_t udim_rows;
} DmGpuMaterialSlot;

typedef struct DmGpuMeshDraw {
    DmMeshId mesh_id;
    uint32_t selected;
    float opacity;
    const DmGpuMaterialSlot* slots_ptr;
    uint32_t slot_count;
    uint32_t _pad;
} DmGpuMeshDraw;

typedef struct DmGpuFrameDesc {
    uint32_t width;
    uint32_t height;
    float view_proj[16];
    float camera_pos[3];
    uint32_t camera_ortho;
    float camera_view_dir[3];
    float camera_distance;
    float camera_right[3];
    float grid_minor_step;
    float camera_up[3];
    float grid_fade_radius;
    float grid_half_size[2];
    float grid_center_xz[2];
    int32_t shading_mode;
    int32_t channel_solo;
    uint32_t show_grid;
    uint32_t bloom;
    float top_color[4];
    float bottom_color[4];
    float outline_color[4];
    float grid_line_color[4];
    float grid_axis_x_color[4];
    float grid_axis_z_color[4];
} DmGpuFrameDesc;

typedef struct DmGpuOverlayDesc {
    const float* depth_line_verts;
    const float* overlay_line_verts;
    const float* depth_point_verts;
    const float* overlay_point_verts;
    const float* sym_plane_verts;
    const float* depth_tri_verts;
    uint32_t depth_line_vert_count;
    uint32_t overlay_line_vert_count;
    uint32_t depth_point_vert_count;
    uint32_t overlay_point_vert_count;
    uint32_t sym_plane_vert_count;
    uint32_t depth_tri_vert_count;
} DmGpuOverlayDesc;

typedef struct DmGpuOverlayGenerations {
    uint64_t depth_lines_gen;
    uint64_t overlay_lines_gen;
    uint64_t depth_points_gen;
    uint64_t overlay_points_gen;
    uint64_t sym_planes_gen;
    uint64_t depth_tris_gen;
} DmGpuOverlayGenerations;

typedef struct DmGpuViewportStats {
    uint64_t frames_submitted;
    uint64_t frames_read_back;
    uint64_t blocking_wait_count;
    uint64_t vbo_bytes_uploaded;
    uint64_t vbo_partial_uploads;
    uint64_t vbo_full_uploads;
    uint64_t ibo_uploads;
    uint64_t overlay_hash_bytes;
    uint64_t overlay_upload_bytes;
    uint64_t overlay_upload_count;
    uint64_t mesh_bg_creates;
} DmGpuViewportStats;

DmGpuContext* dm_gpu_create(void);
void dm_gpu_destroy(DmGpuContext* gpu);
uint32_t dm_gpu_backend_name(const DmGpuContext* gpu, uint8_t* out_utf8, uint32_t cap);
int32_t dm_gpu_sync_mesh(DmGpuContext* gpu, DmScene* scene, DmMeshId mesh_id);
void dm_gpu_remove_mesh(DmGpuContext* gpu, DmMeshId mesh_id);
void dm_gpu_mark_colour_texture(DmGpuContext* gpu, uint64_t tex_key);
int32_t dm_gpu_upload_texture_bgra(DmGpuContext* gpu, uint64_t tex_key, uint32_t width, uint32_t height, const uint32_t* pixels_argb, uint64_t revision);
int32_t dm_gpu_upload_texture_rect_bgra(DmGpuContext* gpu, uint64_t tex_key, uint32_t full_width, uint32_t full_height, uint32_t x, uint32_t y, uint32_t rw, uint32_t rh, const uint32_t* full_pixels_argb, uint64_t revision);
int32_t dm_gpu_upload_texture_rects_bgra(DmGpuContext* gpu, uint64_t tex_key, uint32_t full_width, uint32_t full_height, const uint32_t* rects_xywh, uint32_t rect_count, const uint32_t* full_pixels_argb, uint64_t revision);
void dm_gpu_remove_texture(DmGpuContext* gpu, uint64_t tex_key);
int32_t dm_gpu_render_frame(DmGpuContext* gpu, DmScene* scene, const DmGpuFrameDesc* frame_desc, const DmGpuMeshDraw* meshes, uint32_t mesh_count, const DmGpuOverlayDesc* overlays, uint8_t* out_bgra, uint32_t out_cap);
void dm_gpu_set_overlay_generations(DmGpuContext* gpu, const DmGpuOverlayGenerations* gens);
int32_t dm_gpu_render_frame_pipelined(DmGpuContext* gpu, DmScene* scene, const DmGpuFrameDesc* frame_desc, const DmGpuMeshDraw* meshes, uint32_t mesh_count, const DmGpuOverlayDesc* overlays, uint8_t* out_bgra, uint32_t out_cap);
int32_t dm_gpu_flush_readback(DmGpuContext* gpu, uint8_t* out_bgra, uint32_t out_cap);
int32_t dm_gpu_take_ready_frame(DmGpuContext* gpu, uint8_t* out_bgra, uint32_t out_cap);
int32_t dm_gpu_get_stats(const DmGpuContext* gpu, DmGpuViewportStats* out_stats);
void dm_gpu_reset_stats(DmGpuContext* gpu);

/* --- Additional C ABI Exports for Full Native Parity (STL, Sculpt, UV, Material Stack, UDIM, Face Groups) --- */
DmMeshId dm_mesh_import_stl(DmScene* scene, const uint8_t* stl_bytes, size_t byte_len);
uint8_t* dm_mesh_export_stl(const DmScene* scene, DmMeshId mesh_id, size_t* out_len);
int32_t dm_sculpt_set_symmetry_origin(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz);
int32_t dm_sculpt_set_falloff_hardness(DmScene* scene, DmMeshId mesh_id, float hardness);
int32_t dm_mesh_set_vertex_colors(DmScene* scene, DmMeshId mesh_id, const float* rgba_floats, uint32_t vert_count);
int32_t dm_mesh_set_corner_colors(DmScene* scene, DmMeshId mesh_id, const float* rgba_floats, uint32_t corner_count);
uint32_t dm_sculpt_mask_by_face_set(DmScene* scene, DmMeshId mesh_id, int32_t face_set_id, float value);
uint32_t dm_sculpt_topology_rake(DmScene* scene, DmMeshId mesh_id, float cx, float cy, float cz, float dx, float dy, float dz, float radius, float strength);
/* Draws the mesh in a heatmap of the weights of a group, or in its own colours again if group_id < 0. */
int32_t dm_weight_preview_to_color0(DmScene* scene, DmMeshId mesh_id, int32_t group_id);
int32_t dm_mat_stack_bake_vertex_colors(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id);
int32_t dm_mat_stack_sync_uv_gutter(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id);
int32_t dm_mat_stack_begin_paint_stroke(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_end_paint_stroke(DmMaterialStack* stack);
int32_t dm_mat_stack_cancel_paint_stroke(DmMaterialStack* stack);
/* The alpha of the emissive image tells how bright it is: its colour as it is at 255, up to 16 times that at 0. */
int32_t dm_mat_stack_pack_dirty_pbr(DmMaterialStack* stack, uint32_t* out_base_argb, uint32_t* out_aorm_argb, uint32_t* out_normal_argb, uint32_t* out_emissive_argb, uint32_t pixel_cap, uint32_t full_repack, uint32_t* out_rect4);
int32_t dm_mat_stack_pack_dirty_base_aorm(DmMaterialStack* stack, uint32_t* out_base_argb, uint32_t* out_aorm_argb, uint32_t pixel_cap, uint32_t full_repack, uint32_t* out_rect4);
int32_t dm_mat_stack_push_undo_snapshot(DmMaterialStack* stack);
/* `texture_format`: 0 PNG, 1 lossless WebP, 2 JPEG for colours without transparency and PNG for the rest. */
uint8_t* dm_io_export_glb_scene_pbr(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, const DmMaterialStack* stack, uint32_t texture_format, size_t* out_len);
uint8_t* dm_mat_stack_export_webp(const DmMaterialStack* stack, uint32_t channel_idx, uint32_t srgb, size_t* out_len);
/* Fills the space between the UV islands in a picture that was packed from the stack, for a file. It has as many pixels as the texture, with the top row first. Returns 0 if count is another number. */
int32_t dm_mat_stack_fill_gaps_argb_flipped(const DmMaterialStack* stack, int32_t* pixels, uint32_t count);
int32_t dm_mesh_surface_consume_dirty_ranges(DmScene* scene, DmMeshId mesh_id, DmDirtyRange* out_ranges, uint32_t max_ranges);

/* One part of a mesh's indices, drawn with the material of one slot. */
typedef struct DmMaterialRun {
    uint32_t slot;
    uint32_t first_index;
    uint32_t index_count;
} DmMaterialRun;

/* The buffers already hold the mesh: there is nothing to send. */
#define DM_UPLOAD_NONE 0u
/* Send vertex_ranges and index_ranges. Everything else in the buffers is right. */
#define DM_UPLOAD_RANGES 1u
/* Send all vertices and all indices. With no vertices there is nothing to draw. */
#define DM_UPLOAD_WHOLE 2u

/* What brings a renderer's copy of a mesh up to date. The pointers hold until the next call for any mesh that
 * changes or removes this one. */
typedef struct DmMeshUpload {
    const DmMoonshineVertex48* vertices;
    /* The triangles of each run together. NULL unless mode is DM_UPLOAD_WHOLE or the mesh has a single run:
     * otherwise the indices have not changed. */
    const uint32_t* indices;
    const DmMaterialRun* runs;
    /* In vertices and in indices, not bytes. */
    const DmDirtyRange* vertex_ranges;
    const DmDirtyRange* index_ranges;
    /* Names what the buffers hold once this has been sent. Pass it to the next call for this mesh. */
    uint64_t state;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t run_count;
    uint32_t vertex_range_count;
    uint32_t index_range_count;
    uint32_t mode;
} DmMeshUpload;

/* Brings the mesh's render copy up to date and tells what to send to buffers that are in held_state, 0 for new ones.
 * A mesh has one record of what changed. So only one reader may take it: do not also draw the mesh through dm_gpu_*
 * or call dm_mesh_surface_consume_dirty_ranges for it. Returns 1, or 0 when there is no such mesh. */
int32_t dm_mesh_take_upload(DmScene* scene, DmMeshId mesh_id, uint64_t held_state, DmMeshUpload* out_upload);
int32_t dm_uv_project_box(DmScene* scene, DmMeshId mesh_id, float scale);
int32_t dm_uv_project_cylindrical(DmScene* scene, DmMeshId mesh_id);
int32_t dm_uv_project_spherical(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_uv_reset(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_uv_mark_selected_seams(DmScene* scene, DmMeshId mesh_id, int32_t seam);
uint32_t dm_uv_select_island_at(DmScene* scene, DmMeshId mesh_id, float u, float v, int32_t additive);
uint32_t dm_uv_select_box(DmScene* scene, DmMeshId mesh_id, float min_u, float min_v, float max_u, float max_v, uint32_t op);
/* Selects the vertices, edges or faces (domain 0, 1, 2) that a box in the UV view covers. */
uint32_t dm_uv_select_elements_box(DmScene* scene, DmMeshId mesh_id, uint32_t domain, float min_u, float min_v, float max_u, float max_v, uint32_t op);
/* Selects the UV island at a point, as vertices, edges or faces. */
uint32_t dm_uv_select_island_elements(DmScene* scene, DmMeshId mesh_id, uint32_t domain, float u, float v, int32_t toggle);
uint32_t dm_uv_transform_selected(DmScene* scene, DmMeshId mesh_id, float du, float dv, float rot_rad, float scale_u, float scale_v, int32_t record_undo);
uint32_t dm_uv_orient_selected(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mat_stack_duplicate_layer(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_add_mask_fill(DmMaterialStack* stack, uint32_t layer_id, int32_t white);
int32_t dm_mat_stack_invert_mask(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_clear_mask(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_add_mask_noise(DmMaterialStack* stack, uint32_t layer_id, float scale, float balance, float contrast, uint32_t seed);

/* One mask effect of a layer. Kinds and their params, where "grunge" breaks the mask up with noise:
   0 curvature, 1 AO and 14 thickness {balance, contrast, grunge amount, grunge scale};
   2 world normal {balance, contrast, direction xyz}; 3 position {axis, from, to};
   4 noise {balance, contrast, scale, octaves}; 5 anchor {low, high, channel (0 mask, 1 base color, 2 height, 3 roughness, 4 metallic)};
   6 ID color {r, g, b, tolerance}; 7 face group {group, feather in px};
   8 levels {in low, in mid, in high, out low, out high}; 9 histogram scan {position, contrast}; 10 blur {radius};
   11 slope blur {intensity, samples, mode, noise scale}; 12 invert; 13 sharpen {intensity};
   15 runoff {balance, contrast, scale, length, crevices}; 16 gradient {start, end, direction xyz};
   17 distance {radius, softness, center xyz}; 18 UV edges {width up to 1/16 of the texture, softness, grunge amount, grunge scale};
   19 a picture and 20 a material laid over the surface {channel, projection (0 UV, 1 triplanar, 2 planar, 3 cylindrical, 4 spherical),
   tiling, offset u, offset v, rotation in radians, triplanar hardness, tile edge blend}, with channel 0 brightness, 1 red, 2 green,
   3 blue, 4 opacity, 5 height, 6 roughness, 7 metallic, 8 AO, 9 glow. anchor holds the name of the picture, or what the editor calls
   the material. Written back, they keep the texels of the effect that source names if that has the same kind and anchor, and
   otherwise have none, which leaves the mask black, until dm_mat_stack_set_mask_maps;
   255 an effect that does not fit here: written back, it keeps the effect that source names. */
typedef struct DmMaskEffect {
    uint32_t kind;
    uint32_t blend;
    uint32_t enabled;
    uint32_t invert;
    uint32_t seed;
    uint32_t source; /* its place in the list it was read from */
    float opacity;
    float params[8];
    uint32_t anchor_len;
    uint8_t anchor[64]; /* UTF-8, not terminated */
} DmMaskEffect;

/* Returns how many effects the layer's mask has, or -1 without such a layer, and writes at most cap of them. */
int32_t dm_mat_stack_mask_effects(DmMaterialStack* stack, uint32_t layer_id, DmMaskEffect* out_effects, uint32_t cap);
/* Replaces the effects and keeps the painted mask. Returns 0 and changes nothing when one is invalid. */
int32_t dm_mat_stack_set_mask_effects(DmMaterialStack* stack, uint32_t layer_id, const DmMaskEffect* effects, uint32_t count);
/* Gives the picture or material at place `effect` in the list its texels, as in dm_mat_stack_set_fill_pbr_maps and with the
   opacity of a picture in the top byte of base_argb. Returns 0 for any other effect. */
int32_t dm_mat_stack_set_mask_maps(DmMaterialStack* stack, uint32_t layer_id, uint32_t effect, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb);
/* As dm_mat_stack_fill_map_detail, for the picture or material at that place. 0 for any other effect. */
uint64_t dm_mat_stack_mask_map_detail(DmMaterialStack* stack, uint32_t layer_id, uint32_t effect);
/* Copies a baked map as width * height linear RGBA floats. kind as in DmMatGraphMeshMap. Returns 0 when it is not baked. */
int32_t dm_mat_stack_baked_map(const DmMaterialStack* stack, uint32_t kind, uint32_t width, uint32_t height, float* out_rgba);
int32_t dm_mat_stack_add_layer_filter(DmMaterialStack* stack, uint32_t layer_id, uint32_t filter_kind, float p0, float p1, float p2);

/* One filter of a layer. It changes the layer's own maps before they are blended. Kinds and their params:
   0 levels {in low, in mid, in high, out low, out high}; 1 hue, saturation and lightness {hue in turns, saturation as a factor,
   lightness to add}; 2 blur {radius}; 3 sharpen {intensity}; 4 invert; 5 the same as 1, by how the eye sees colors;
   6 histogram scan {position, contrast}; 7 slope blur {intensity, samples, mode, noise scale};
   255 a filter that does not fit here: written back, it keeps the filter that source names. */
typedef struct DmLayerFilter {
    uint32_t kind;
    uint32_t channels; /* bits: 1 base color, 2 metallic, 4 roughness, 8 height, 32 AO, 64 glow */
    uint32_t enabled;
    uint32_t seed;
    uint32_t source; /* its place in the list it was read from */
    float params[5];
} DmLayerFilter;

/* Returns how many filters the layer has, or -1 without such a layer, and writes at most cap of them. */
int32_t dm_mat_stack_layer_filters(DmMaterialStack* stack, uint32_t layer_id, DmLayerFilter* out_filters, uint32_t cap);
/* Replaces the filters. Returns 0 and changes nothing when one is invalid. */
int32_t dm_mat_stack_set_layer_filters(DmMaterialStack* stack, uint32_t layer_id, const DmLayerFilter* filters, uint32_t count);
int32_t dm_mat_stack_set_brush_alignment(DmMaterialStack* stack, uint32_t alignment_mode);
int32_t dm_mat_stack_clear_layer_filters(DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_rename_layer(DmMaterialStack* stack, uint32_t layer_id, const uint8_t* name_utf8, size_t name_len);
int32_t dm_mat_stack_has_mask(const DmMaterialStack* stack, uint32_t layer_id);
int32_t dm_mat_stack_add_mask_world_normal(DmMaterialStack* stack, uint32_t layer_id, float dx, float dy, float dz, float balance, float contrast);
int32_t dm_mat_stack_add_mask_position(DmMaterialStack* stack, uint32_t layer_id, uint32_t axis, float min_val, float max_val, uint32_t invert);
int32_t dm_mat_stack_set_anchor(DmMaterialStack* stack, uint32_t layer_id, const uint8_t* name_utf8, size_t name_len);
int32_t dm_mat_stack_set_brush_alpha(DmMaterialStack* stack, uint32_t width, uint32_t height, const float* data_ptr, float angle_rad);
uint32_t dm_mat_stack_paint_3d_smudge(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id, float px, float py, float pz, float cx, float cy, float cz, float radius, float strength, uint32_t falloff);
uint8_t* dm_mat_stack_export_packed_png(const DmMaterialStack* stack, uint32_t preset_code, size_t* out_len);
DmEditResult dm_mesh_connect_vertex_pairs(DmScene* scene, DmMeshId mesh_id);
uint32_t dm_mesh_mask_sharpen(DmScene* scene, DmMeshId mesh_id, float contrast);
uint32_t dm_mesh_cloth_filter(DmScene* scene, DmMeshId mesh_id, uint32_t force_kind, float strength, uint32_t substeps);
uint32_t dm_uv_mirror_selected(DmScene* scene, DmMeshId mesh_id, uint32_t axis);
int32_t dm_mat_stack_sample_pbr_at_world(const DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, float px, float py, float pz, float* out_pbr6);
/// A copy of the layers for another mesh with the same UVs, without their undo history.
DmMaterialStack* dm_mat_stack_clone(const DmMaterialStack* stack);
DmMaterialStack* dm_mat_stack_create_udim(uint32_t tile_w, uint32_t tile_h, uint32_t udim_cols, uint32_t udim_rows);
int32_t dm_mat_stack_set_layer_uv_transform(DmMaterialStack* stack, uint32_t layer_id, uint32_t proj_mode, float tiling, float offset_u, float offset_v, float rotation_rad, float triplanar_hardness, float tile_edge_blend);
int32_t dm_mat_stack_set_active_face_group(DmMaterialStack* stack, uint32_t enabled, int32_t group_id);
int32_t dm_mat_stack_set_seam_blend(DmMaterialStack* stack, uint32_t seam_blend_px);
/* How steep the bumps are that height makes in the normal map: 8 in a new stack, 0 for a smooth surface, 256 at most.
   It belongs to the stack, is saved with it and can be undone. Setting returns 0 when the strength is not a number. */
float dm_mat_stack_height_strength(const DmMaterialStack* stack);
int32_t dm_mat_stack_set_height_strength(DmMaterialStack* stack, float strength);
int32_t dm_mat_stack_add_mask_face_group(DmMaterialStack* stack, uint32_t layer_id, int32_t group_id, float feather_px);
uint32_t dm_mat_stack_displace_mesh(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, float strength, float midlevel);
size_t dm_mat_stack_export_udim_tile_png(const DmMaterialStack* stack, uint32_t channel_code, uint32_t tile_u, uint32_t tile_v, uint8_t* out_ptr, size_t out_cap);
int32_t dm_mesh_detect_udim_grid(const DmScene* scene, DmMeshId mesh_id, uint32_t* out_cols, uint32_t* out_rows);
uint32_t dm_mesh_assign_face_group_from_selection(DmScene* scene, DmMeshId mesh_id, int32_t group_id, int32_t* out_assigned_id);
uint32_t dm_mesh_list_face_groups(const DmScene* scene, DmMeshId mesh_id, int32_t* out_ids, uint32_t* out_counts, uint32_t cap);
uint32_t dm_mesh_select_face_group(DmScene* scene, DmMeshId mesh_id, int32_t group_id, uint32_t additive);
int32_t dm_mesh_face_group_at_tri(const DmScene* scene, DmMeshId mesh_id, uint32_t tri_index);
/* Counts the triangles of a face group, and writes the corners of at most max_tris of them to out_verts unless it is null: seven floats a corner, the position and then rgba. */
uint32_t dm_mesh_face_group_fill(const DmScene* scene, DmMeshId mesh_id, int32_t group_id, const float* rgba, float* out_verts, uint32_t max_tris);
uint32_t dm_mat_stack_paint_2d_udim(DmMaterialStack* stack, uint32_t layer_id, float u, float v, uint32_t channel_mask, float r, float g, float b, float metallic, float roughness, float height, float radius_uv, float strength, uint32_t falloff, uint32_t eraser, uint32_t paint_mask, float mask_value);
uint32_t dm_mat_stack_reproject_strokes(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, uint32_t new_tile_w, uint32_t new_tile_h, uint32_t new_cols, uint32_t new_rows);
int32_t dm_mat_stack_set_brush_emissive(DmMaterialStack* stack, float r, float g, float b);
int32_t dm_mat_stack_set_brush_front_face(DmMaterialStack* stack, int32_t enabled, float nx, float ny, float nz);
// The angle for dm_mat_stack_set_brush_alpha that points the top of the tip along (dx, dy, dz) for a dab at (x, y, z).
float dm_mat_stack_brush_path_angle(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, float x, float y, float z, float dx, float dy, float dz, float radius);
int32_t dm_mat_stack_set_brush_hardness(DmMaterialStack* stack, float hardness);
int32_t dm_mat_stack_set_brush_symmetry_frame(DmMaterialStack* stack, float ox, float oy, float oz, uint32_t radial_count, uint32_t radial_axis);
#define DM_USE_CACHED_BRUSH_STAMP 0xFFFFFFFFu
int32_t dm_mat_stack_set_brush_material_maps(DmMaterialStack* stack, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb);
uint32_t dm_mat_stack_paint_3d_material_ribbon(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id, const float* points_xyz, uint32_t point_count, uint32_t channel_mask, float r, float g, float b, float a, float metallic, float roughness, float height, float radius, float strength, uint32_t falloff, uint32_t symmetry, float sym_ox, float sym_oy, float sym_oz, uint32_t radial_count, uint32_t radial_axis, uint32_t eraser, float tiling, uint32_t tex_w, uint32_t tex_h, const int32_t* base_argb, const int32_t* aorm_argb, const int32_t* emissive_argb);
uint32_t dm_mat_stack_paint_mask_3d_ribbon(DmMaterialStack* stack, const DmScene* scene, DmMeshId mesh_id, uint32_t layer_id, const float* points_xyz, uint32_t point_count, float target_value, float radius, float strength, uint32_t falloff, uint32_t symmetry);
/* As dm_mat_stack_pack_dirty_pbr. */
int32_t dm_mat_stack_pack_dirty_pbr_tiles_argb_flipped(DmMaterialStack* stack, int32_t* out_base_argb, int32_t* out_aorm_argb, int32_t* out_normal_argb, int32_t* out_emissive_argb, uint32_t pixel_cap, int32_t full_repack, int32_t* out_rects_xywh, uint32_t max_rects, int32_t* out_channel_mask);
uint64_t dm_mat_stack_memory(const DmMaterialStack* stack);
// Frees all that can be computed again. The next use blends the texture anew.
void dm_mat_stack_rest(DmMaterialStack* stack);
void dm_mat_stack_set_history_budget(DmMaterialStack* stack, uint64_t bytes);
// A small copy of the stack for showing edits while they are being made. The stack owns it: it is valid until the next call. NULL when none is needed; max_edge 0 frees it.
DmMaterialStack* dm_mat_stack_live_preview(DmMaterialStack* stack, uint32_t max_edge, uint32_t* out_size);
int32_t dm_mat_stack_pack_openpbr_lobes_argb_flipped(const DmMaterialStack* stack, int32_t* out_openpbr_argb, int32_t* out_base_argb, uint32_t pixel_cap, const int32_t* rects_xywh, uint32_t rect_count);
uint8_t* dm_mat_stack_export_mtlx(const DmMaterialStack* stack, const char* material_name, size_t* out_len);
uint8_t* dm_mesh_export_3mf(const DmScene* scene, DmMeshId mesh_id, const DmMaterialStack* stack, const char* model_name, uint32_t max_colors, float scale_to_mm, uint32_t max_subdiv, size_t* out_len);
uint8_t* dm_mesh_export_3mf_with_mode(const DmScene* scene, DmMeshId mesh_id, const DmMaterialStack* stack, const char* model_name, uint32_t max_colors, float scale_to_mm, uint32_t max_subdiv, uint32_t paint_mode, size_t* out_len);
uint32_t dm_mat_stack_stroke_count(const DmMaterialStack* stack);
/* How many times brighter the glow is than its exported pictures, from 1 on. */
float dm_mat_stack_glow_strength(const DmMaterialStack* stack);
float dm_mat_stack_baked_height_range(const DmMaterialStack* stack);
void dm_mat_stack_set_normal_flip_green(DmMaterialStack* stack, uint32_t flip_green);
int32_t dm_mat_stack_bake_from_highpoly(DmMaterialStack* stack, DmScene* scene, DmMeshId low_mesh_id, DmMeshId high_mesh_id, float cage_extrusion, uint32_t ao_rays, uint32_t seam_dilation_px, uint32_t map_mask, uint32_t flip_green);
int32_t dm_mat_stack_bake_matched(DmMaterialStack* stack, DmScene* scene, DmMeshId low_mesh_id, const DmMeshId* high_mesh_ids, uint32_t high_mesh_count, const DmMeshId* occluder_mesh_ids, uint32_t occluder_mesh_count, float cage_extrusion, uint32_t ao_rays, uint32_t seam_dilation_px, uint32_t map_mask, uint32_t flip_green, uint32_t match_mode, uint32_t ao_self_occlusion);
int32_t dm_mat_stack_bake_matched_with_cage(DmMaterialStack* stack, DmScene* scene, DmMeshId low_mesh_id, const DmMeshId* high_mesh_ids, uint32_t high_mesh_count, const DmMeshId* occluder_mesh_ids, uint32_t occluder_mesh_count, DmMeshId cage_mesh_id, float cage_extrusion, uint32_t ao_rays, uint32_t seam_dilation_px, uint32_t map_mask, uint32_t flip_green, uint32_t match_mode, uint32_t ao_self_occlusion);
int32_t dm_mat_stack_has_baked_map(const DmMaterialStack* stack, uint32_t map_index);

/* --- Layers that belong to one material of a mesh --- */
/* Makes the layers belong to the faces with this material slot, or with slot -1 to the whole mesh. Every function that
   takes a stack with its mesh then works on those faces alone, also where materials share UVs. A copy of the stack belongs
   to the same slot. The slot is not part of the undo history, nor of a saved stack. */
int32_t dm_mat_stack_set_material_slot(DmMaterialStack* stack, int32_t slot);
/* The slot that the layers belong to, or -1. */
int32_t dm_mat_stack_material_slot(const DmMaterialStack* stack);
/* Like dm_mesh_raycast, through every material that the layers do not belong to. Triangles have the numbers of the mesh. */
DmRayHit dm_mat_stack_raycast(DmMaterialStack* stack, DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz, float t_max);
/* The slot that a stroke along this ray is for, or -1 if it meets nothing: the chosen one where it lies in front or close
   behind, as with a shell around a model, otherwise the one in front. chosen is -1 when none is. */
int32_t dm_mesh_pick_material_slot(DmScene* scene, DmMeshId mesh_id, float ox, float oy, float oz, float dx, float dy, float dz, float t_max, int32_t chosen);
/* These do for a mesh with several stacks what the functions with one stack do. Of the stacks, each either belongs to one
   slot or to the whole mesh. For a remesh their sizes have to be whole multiples of the smallest one (status 5 otherwise). */
int32_t dm_mesh_dynamesh_with_stacks(
    DmScene* scene, DmMeshId mesh_id, float edge_length, uint32_t resolution, float project, uint32_t smooth_iterations,
    uint32_t max_quads, DmMaterialStack* const* stacks, uint32_t stack_count, DmDynaMeshReport* out_report
);
int32_t dm_modifier_apply_with_stacks(DmScene* scene, DmMeshId mesh_id, uint32_t idx, DmMaterialStack* const* stacks, uint32_t stack_count, DmDynaMeshReport* out_report);
uint32_t dm_mesh_displace_by_stacks(DmScene* scene, DmMeshId mesh_id, DmMaterialStack* const* stacks, uint32_t stack_count, float strength, float midlevel);
uint8_t* dm_io_export_glb_scene_with_stacks(const DmScene* scene, DmMeshId mesh_id, const DmSkeleton* skel, DmMaterialStack* const* stacks, uint32_t stack_count, uint32_t texture_format, size_t* out_len);
/* File `index` of a MaterialX document with an OpenPBR material for every material slot of the mesh: `<name>.mtlx` first, then
   its textures, which belong in `folder` beside it (next to it when that is empty). The buffer holds the length of the path as
   four little-endian bytes, the path in UTF-8, and then the file. NULL after the last one. */
uint8_t* dm_io_export_material_file(const DmScene* scene, DmMeshId mesh_id, DmMaterialStack* const* stacks, uint32_t stack_count, const char* name, const char* folder, uint32_t index, size_t* out_len);
uint8_t* dm_mesh_export_3mf_with_stacks(const DmScene* scene, DmMeshId mesh_id, DmMaterialStack* const* stacks, uint32_t stack_count, const char* model_name, uint32_t max_colors, float scale_to_mm, uint32_t max_subdiv, uint32_t paint_mode, size_t* out_len);

/* --- 16-Core Procedural .dittomat Layer-Stack Evaluator with Bounded DAG Cache --- */
typedef struct DmDittoMatEvaluator DmDittoMatEvaluator;

typedef struct DmDittoMatCustomSlot {
    uint32_t channel_index;
    float value;
} DmDittoMatCustomSlot;

typedef struct DmDittoMatEvalLayer {
    uint32_t kind;
    uint32_t blend_mode;
    uint32_t generator;
    uint32_t mask_kind;
    uint32_t enable_flags;
    uint32_t mask_invert;
    float opacity;
    float base_r;
    float base_g;
    float base_b;
    float roughness;
    float metallic;
    float height;
    float emissive;
    float scale;
    float mask_balance;
    float mask_contrast;
    uint32_t custom_offset;
    uint32_t custom_count;
    uint32_t _pad;
} DmDittoMatEvalLayer;

typedef struct DmDittoMatEvalStats {
    uint64_t cache_hits;
    uint64_t prefix_layers_reused;
    uint64_t patterns_computed;
    uint64_t patterns_reused;
    uint64_t layers_blended;
    uint64_t packs_computed;
} DmDittoMatEvalStats;

DmDittoMatEvaluator* dm_dittomat_eval_create(void);
void dm_dittomat_eval_destroy(DmDittoMatEvaluator* eval);
void dm_dittomat_eval_clear_cache(DmDittoMatEvaluator* eval);
int32_t dm_dittomat_eval_stats(const DmDittoMatEvaluator* eval, DmDittoMatEvalStats* out_stats);
void dm_dittomat_eval_reset_stats(DmDittoMatEvaluator* eval);
int32_t dm_dittomat_eval_stack(
    DmDittoMatEvaluator* eval,
    uint32_t size,
    const DmDittoMatEvalLayer* layers_ptr,
    uint32_t layer_count,
    const float* custom_defaults_ptr,
    uint32_t custom_count,
    const DmDittoMatCustomSlot* custom_slots_ptr,
    uint32_t custom_slot_count,
    const int32_t* role_indices_5,
    int32_t solo_custom_idx,
    uint32_t* out_base_argb,
    uint32_t* out_aorm_argb,
    uint32_t* out_emissive_argb,
    uint32_t* out_normal_argb,
    uint32_t* out_openpbr_argb);

/* Surface-snapped Retopology & Empty Mesh creation (D3D-33) */
uint64_t dm_scene_create_empty_mesh(DmScene* scene);
int32_t dm_retopo_snap_point(
    const DmScene* scene,
    uint64_t target_id,
    float x,
    float y,
    float z,
    float offset,
    float* out_pos_nrm6);
DmEditResult dm_retopo_add_quad(
    DmScene* scene,
    uint64_t mesh_id,
    uint64_t target_id,
    const float* corners12,
    float weld_radius,
    float offset);
DmEditResult dm_retopo_extrude_edge(
    DmScene* scene,
    uint64_t mesh_id,
    uint64_t target_id,
    float x,
    float y,
    float z,
    float weld_radius,
    float offset);
uint32_t dm_retopo_snap_relax(
    DmScene* scene,
    uint64_t mesh_id,
    uint64_t target_id,
    float offset,
    float relax_strength,
    uint32_t iterations,
    uint32_t selected_only);

/* Incremental Procedural Material Graph Evaluator (D3D-34, node kinds 0 to 52) */
typedef struct DmMatGraphRunner DmMatGraphRunner;

typedef struct DmMatGraphNodeDesc {
    uint32_t kind;
    int32_t inputs[5];
    float params[12];
} DmMatGraphNodeDesc;

typedef struct DmMatGraphEvalStats {
    uint64_t cache_hits;
    uint64_t nodes_evaluated;
    uint64_t nodes_reused;
    uint64_t packs_computed;
} DmMatGraphEvalStats;

DmMatGraphRunner* dm_mat_graph_eval_create(void);
void dm_mat_graph_eval_destroy(DmMatGraphRunner* runner);
void dm_mat_graph_eval_clear_cache(DmMatGraphRunner* runner);
int32_t dm_mat_graph_eval_stats(const DmMatGraphRunner* runner, DmMatGraphEvalStats* out_stats);
void dm_mat_graph_eval_reset_stats(DmMatGraphRunner* runner);
int32_t dm_mat_graph_eval_sync(
    DmMatGraphRunner* runner,
    uint32_t size,
    const DmMatGraphNodeDesc* nodes_ptr,
    uint32_t node_count,
    const int32_t* outputs_7,
    uint32_t* out_base_argb,
    uint32_t* out_aorm_argb,
    uint32_t* out_emissive_argb,
    uint32_t* out_normal_argb);

/* A baked mesh map as linear RGBA floats, with row 0 at V = 0. */
typedef struct DmMatGraphMeshMap {
    uint32_t kind;
    uint32_t width;
    uint32_t height;
    const float* rgba;
} DmMatGraphMeshMap;

/* Like dm_mat_graph_eval_sync, with function programs, mesh maps and a cancel flag that another thread may set.
   Returns -2 when cancelled. */
int32_t dm_mat_graph_eval(
    DmMatGraphRunner* runner,
    uint32_t size,
    const DmMatGraphNodeDesc* nodes_ptr,
    uint32_t node_count,
    const int32_t* outputs_7,
    const float* programs,
    uint32_t program_len,
    const DmMatGraphMeshMap* mesh_maps,
    uint32_t mesh_map_count,
    const int32_t* cancel,
    uint32_t* out_base_argb,
    uint32_t* out_aorm_argb,
    uint32_t* out_emissive_argb,
    uint32_t* out_normal_argb);

/* Interactive Modeling & Snapping APIs (D3D-35) */
DmEditResult dm_edit_knife_cut_polyline(
    DmScene* scene,
    uint64_t mesh_id,
    const float* points_xyz,
    uint32_t point_count,
    float vx,
    float vy,
    float vz);
uint32_t dm_edit_vertex_slide(
    DmScene* scene,
    uint64_t mesh_id,
    float factor,
    float gx,
    float gy,
    float gz,
    uint32_t clamp);
/* What loop cuts and slides would draw. The mesh stays as it is. Each call writes up to max_lines lines and returns how many
   there are, so out_lines may be NULL to ask for the number. */
/* The edges that dm_edit_loop_cut_multi would add across faces, as [a.xyz, b.xyz]. None without start_edge or a selected edge. */
uint32_t dm_preview_loop_cut(
    DmScene* scene, uint64_t mesh_id, uint32_t start_edge, uint32_t cuts, float offset, float* out_lines, uint32_t max_lines);
/* The selected edges and where a slide would put them, as [old_a.xyz, old_b.xyz, new_a.xyz, new_b.xyz]. */
uint32_t dm_preview_edge_slide(
    DmScene* scene, uint64_t mesh_id, float factor, uint32_t clamp, uint32_t even, float* out_lines, uint32_t max_lines);
/* The edges at the selected vertices and where a slide would put them, laid out the same way. */
uint32_t dm_preview_vertex_slide(
    DmScene* scene, uint64_t mesh_id, float factor, float gx, float gy, float gz, uint32_t clamp, float* out_lines, uint32_t max_lines);
DmEditResult dm_edit_bridge_selected_loops(DmScene* scene, uint64_t mesh_id, uint32_t segments);
uint32_t dm_snap_query(
    const DmScene* scene,
    uint64_t ignore_mesh_id,
    float px,
    float py,
    float pz,
    uint32_t snap_mask,
    float max_dist,
    float* out_pos_nrm6);

/* Full Sculpt Asset Toolkit APIs (D3D-37) */
DmEditResult dm_sculpt_lasso_trim(
    DmScene* scene,
    uint64_t mesh_id,
    const float* poly_uv,
    uint32_t point_count,
    float ux, float uy, float uz,
    float vx, float vy, float vz,
    uint32_t invert);
int32_t dm_sculpt_compute_pivot(
    const DmScene* scene,
    uint64_t mesh_id,
    uint32_t mode,
    uint32_t active_vert,
    float sx, float sy, float sz,
    float* out_xyz3);
uint32_t dm_sculpt_dab_vdm_preset(
    DmScene* scene,
    uint64_t mesh_id,
    uint32_t preset_id,
    float cx, float cy, float cz,
    float nx, float ny, float nz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    float angle,
    uint32_t invert);
uint32_t dm_sculpt_dab_textured_preset(
    DmScene* scene,
    uint64_t mesh_id,
    uint32_t preset_id,
    uint32_t mapping_mode,
    float cx, float cy, float cz,
    float nx, float ny, float nz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    float angle,
    float scale,
    uint32_t invert);
uint32_t dm_sculpt_multi_plane_scrape(
    DmScene* scene,
    uint64_t mesh_id,
    float cx, float cy, float cz,
    float nx, float ny, float nz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    float plane_angle_rad,
    uint32_t invert);
uint32_t dm_sculpt_boundary_deform(
    DmScene* scene,
    uint64_t mesh_id,
    float cx, float cy, float cz,
    float nx, float ny, float nz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    uint32_t mode);
uint32_t dm_sculpt_scene_project(
    DmScene* scene,
    uint64_t mesh_id,
    uint64_t target_id,
    float cx, float cy, float cz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    float max_dist);

/* Curves/Splines, Rational NURBS & Metaballs APIs (D3D-36) */
uint64_t dm_curve_bezier_mesh(
    DmScene* scene,
    uint64_t target_mesh_id,
    const float* points_xyzrt,
    uint32_t point_count,
    uint32_t cyclic,
    uint32_t samples_per_seg,
    float base_radius,
    uint32_t sides,
    uint32_t profile_kind,
    uint32_t fill_caps);
uint64_t dm_nurbs_surface_mesh(
    DmScene* scene,
    uint64_t target_mesh_id,
    uint32_t nu,
    uint32_t nv,
    uint32_t degree_u,
    uint32_t degree_v,
    const float* grid_xyzw,
    uint32_t res_u,
    uint32_t res_v);
uint64_t dm_metaball_field_mesh(
    DmScene* scene,
    uint64_t target_mesh_id,
    const float* prims_f32_10,
    uint32_t prim_count,
    float threshold,
    float voxel_size);

/* Full Paint Depth APIs (D3D-38) */
uint32_t dm_mat_stack_layer_hierarchy(
    const DmMaterialStack* stack,
    uint32_t idx,
    uint32_t* out_depth,
    uint32_t* out_parent_id,
    uint8_t* out_anchor_utf8,
    uint32_t anchor_cap);
uint32_t dm_mat_stack_add_group_layer(
    DmMaterialStack* stack,
    const uint8_t* name_utf8,
    size_t name_len,
    uint32_t pass_through);
int32_t dm_mat_stack_group_move_layer(
    DmMaterialStack* stack,
    uint32_t layer_id,
    uint32_t group_id);
int32_t dm_mat_stack_add_mask_anchor_ref(
    DmMaterialStack* stack,
    uint32_t layer_id,
    const uint8_t* anchor_utf8,
    size_t anchor_len,
    uint32_t channel_code,
    float levels_lo,
    float levels_hi,
    uint32_t invert,
    uint32_t blend_mode,
    float opacity);
uint32_t dm_mat_stack_paint_3d_clone(
    DmMaterialStack* stack,
    const DmScene* scene,
    uint64_t mesh_id,
    uint32_t layer_id,
    float sx, float sy, float sz,
    float dx, float dy, float dz,
    float radius,
    float strength,
    uint32_t falloff,
    uint32_t symmetry_mask);
uint32_t dm_mat_stack_paint_3d_stencil(
    DmMaterialStack* stack,
    const DmScene* scene,
    uint64_t mesh_id,
    uint32_t layer_id,
    float cx, float cy, float cz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float stencil_scale,
    float stencil_angle_rad,
    uint32_t pattern_code,
    uint32_t stencil_w,
    uint32_t stencil_h,
    const uint8_t* stencil_rgba,
    uint32_t channel_mask,
    float r, float g, float b,
    float metallic,
    float roughness,
    float height,
    float radius,
    float strength,
    uint32_t falloff,
    uint32_t symmetry_mask);
uint32_t dm_mat_stack_import_mtlx(
    DmMaterialStack* stack,
    const uint8_t* xml_utf8,
    size_t xml_len);
int32_t dm_mesh_has_uvs(const DmScene* scene, uint64_t mesh_id);
int32_t dm_mat_stack_pack_custom_channel_argb_flipped(
    const DmMaterialStack* stack,
    const char* name,
    int32_t* out_argb,
    uint32_t pixel_cap);

/* Generalized Active Symmetry Ops (Planar multi-plane + Rotational + Origin) */
DmEditResult dm_edit_symmetrize_ex(
    DmScene* scene,
    DmMeshId mesh_id,
    uint32_t axis_mask,
    uint32_t radial_axis,
    uint32_t radial_count,
    float ox,
    float oy,
    float oz,
    float weld_threshold);
uint32_t dm_mesh_snap_to_symmetry_ex(
    DmScene* scene,
    DmMeshId mesh_id,
    uint32_t axis_mask,
    uint32_t radial_axis,
    uint32_t radial_count,
    float ox,
    float oy,
    float oz,
    float threshold,
    float factor,
    uint32_t pos_to_neg);

#ifdef __cplusplus
}
#endif

#endif /* DITTOMESH_H */
