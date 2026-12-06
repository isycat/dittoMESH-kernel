//! Zero-copy C ABI implementation matching `include/dittomesh.h`.
//!
//! Designed for zero-overhead consumption by:
//! - Kotlin JVM via Java 21+ FFM (`java.lang.foreign.MemorySegment`)
//! - Kotlin Native via `cinterop`
//! - C/C++ or Rust hosts (`moonshine` / `dittoCAD`)

#![allow(clippy::missing_safety_doc)]

use std::slice;

use dittomesh_core::{
    AttrDomain, BoneMat3x4, BrushKind, BrushParams, DabResult, DirtyRange, DualQuat, EditResult,
    FalloffCurve, Mesh, MeshMode, MoonshineVertex48, Scene, SymmetryFlags, io, primitives,
    skin::SkinData, zig_abi_version,
};

pub const DM_ABI_VERSION: u32 = 1;
pub const DM_INVALID_MESH_ID: u64 = 0;
pub const DM_NO_HIT: u32 = 0xFFFF_FFFF;

pub struct DmScene {
    inner: Scene,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmBrushParams {
    pub kind: u32,
    pub falloff: u32,
    pub radius: f32,
    pub strength: f32,
    pub secondary: f32,
    pub invert: u32,
    pub symmetry: u32,
}

impl From<DmBrushParams> for BrushParams {
    fn from(p: DmBrushParams) -> Self {
        let kind = match p.kind {
            1 => BrushKind::Clay,
            2 => BrushKind::ClayStrips,
            3 => BrushKind::Inflate,
            4 => BrushKind::Smooth,
            5 => BrushKind::Grab,
            6 => BrushKind::Pinch,
            7 => BrushKind::Crease,
            8 => BrushKind::Flatten,
            9 => BrushKind::Scrape,
            10 => BrushKind::Fill,
            11 => BrushKind::Mask,
            12 => BrushKind::WeightPaint,
            _ => BrushKind::Draw,
        };
        let falloff = match p.falloff {
            1 => FalloffCurve::Sphere,
            2 => FalloffCurve::Root,
            3 => FalloffCurve::Sharp,
            4 => FalloffCurve::Linear,
            5 => FalloffCurve::Constant,
            _ => FalloffCurve::Smooth,
        };
        Self {
            kind,
            falloff,
            radius: p.radius,
            strength: p.strength,
            secondary: p.secondary,
            invert: p.invert,
            symmetry: SymmetryFlags(p.symmetry),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmRayHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_index: u32,
    pub face_index: u32,
    pub hit: u32,
    pub pos_x: f32,
    pub pos_y: f32,
    pub pos_z: f32,
    pub norm_x: f32,
    pub norm_y: f32,
    pub norm_z: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmCadFaceRef {
    pub body_id: u64,
    pub face_id: u32,
    pub valid: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmRenderView {
    pub px: *const f32,
    pub py: *const f32,
    pub pz: *const f32,
    pub nx: *const f32,
    pub ny: *const f32,
    pub nz: *const f32,
    pub tri_indices: *const u32,
    pub moonshine_vertices: *const MoonshineVertex48,
    pub dirty_ranges: *const DirtyRange,
    pub vertex_count: u32,
    pub tri_count: u32,
    pub dirty_range_count: u32,
    pub _pad: u32,
    pub geometry_generation: u64,
    pub topology_generation: u64,
    pub attribute_generation: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmAttrView {
    pub data: *const u8,
    pub byte_len: usize,
    pub elem_count: u32,
    pub attr_type: u32,
    pub valid: u32,
    pub _pad: u32,
}

fn domain_from_u32(v: u32) -> AttrDomain {
    match v {
        1 => AttrDomain::Edge,
        2 => AttrDomain::Face,
        3 => AttrDomain::Corner,
        4 => AttrDomain::Mesh,
        _ => AttrDomain::Vertex,
    }
}

fn mode_from_u32(v: u32) -> MeshMode {
    match v {
        1 => MeshMode::Edit,
        2 => MeshMode::Sculpt,
        3 => MeshMode::UvEdit,
        4 => MeshMode::Paint,
        5 => MeshMode::WeightPaint,
        _ => MeshMode::Object,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_abi_version() -> u32 {
    DM_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_zig_version() -> u32 {
    zig_abi_version()
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_scene_create() -> *mut DmScene {
    Box::into_raw(Box::new(DmScene { inner: Scene::new() }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_destroy(scene: *mut DmScene) {
    if !scene.is_null() {
        unsafe { drop(Box::from_raw(scene)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_mesh_count(scene: *const DmScene) -> u32 {
    if scene.is_null() {
        return 0;
    }
    unsafe { (*scene).inner.mesh_count() as u32 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_remove_mesh(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    i32::from(unsafe { (*scene).inner.remove_mesh(mesh_id).is_some() })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_cube(scene: *mut DmScene, size: f32) -> u64 {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_cube(size)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_grid(
    scene: *mut DmScene,
    width: f32,
    depth: f32,
    cols: u32,
    rows: u32,
) -> u64 {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_grid(width, depth, cols, rows)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_sculpt_grid(
    scene: *mut DmScene,
    width: f32,
    depth: f32,
    cols: u32,
    rows: u32,
) -> u64 {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_sculpt_grid(width, depth, cols, rows)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_icosphere(
    scene: *mut DmScene,
    radius: f32,
    subdivisions: u32,
) -> u64 {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_icosphere(radius, subdivisions)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_torus(
    scene: *mut DmScene,
    major_radius: f32,
    minor_radius: f32,
    major_segs: u32,
    minor_segs: u32,
) -> u64 {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe {
        (*scene)
            .inner
            .add_mesh(primitives::make_torus(major_radius, minor_radius, major_segs, minor_segs))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_from_triangles(
    scene: *mut DmScene,
    positions_xyz: *const f32,
    vert_count: u32,
    tri_indices: *const u32,
    tri_count: u32,
) -> u64 {
    if scene.is_null() || positions_xyz.is_null() || tri_indices.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let pos = unsafe { slice::from_raw_parts(positions_xyz, vert_count as usize * 3) };
    let idx = unsafe { slice::from_raw_parts(tri_indices, tri_count as usize * 3) };
    unsafe { (*scene).inner.add_mesh(Mesh::from_triangles("Imported", pos, idx)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_import_obj(
    scene: *mut DmScene,
    obj_utf8: *const u8,
    byte_len: usize,
) -> u64 {
    if scene.is_null() || obj_utf8.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let bytes = unsafe { slice::from_raw_parts(obj_utf8, byte_len) };
    let Ok(text) = std::str::from_utf8(bytes) else {
        return DM_INVALID_MESH_ID;
    };
    let Ok(mesh) = io::import_obj("ObjMesh", text) else {
        return DM_INVALID_MESH_ID;
    };
    unsafe { (*scene).inner.add_mesh(mesh) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_mode(scene: *mut DmScene, mesh_id: u64, mode: u32) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.set_mode(mode_from_u32(mode));
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_sync_render_view(
    scene: *mut DmScene,
    mesh_id: u64,
    out_view: *mut DmRenderView,
) -> i32 {
    if scene.is_null() || out_view.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.sync_moonshine_render_buffer();
    let ranges = mesh.dirty.gpu_dirty_ranges();
    unsafe {
        *out_view = DmRenderView {
            px: mesh.geom.px.as_ptr(),
            py: mesh.geom.py.as_ptr(),
            pz: mesh.geom.pz.as_ptr(),
            nx: mesh.geom.nx.as_ptr(),
            ny: mesh.geom.ny.as_ptr(),
            nz: mesh.geom.nz.as_ptr(),
            tri_indices: mesh.geom.tri_indices.as_ptr(),
            moonshine_vertices: mesh.geom.moonshine_vertices.as_ptr(),
            dirty_ranges: ranges.as_ptr(),
            vertex_count: mesh.geom.vertex_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
            dirty_range_count: ranges.len() as u32,
            _pad: 0,
            geometry_generation: mesh.dirty.geometry_generation,
            topology_generation: mesh.dirty.topology_generation,
            attribute_generation: mesh.dirty.attribute_generation,
        };
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_clear_gpu_dirty_ranges(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.clear_gpu_dirty_ranges();
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_attr_view(
    scene: *const DmScene,
    mesh_id: u64,
    domain: u32,
    name_utf8: *const u8,
    name_len: usize,
    out_view: *mut DmAttrView,
) -> i32 {
    if scene.is_null() || name_utf8.is_null() || out_view.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return 0;
    };
    let name_bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
    let Ok(name) = std::str::from_utf8(name_bytes) else {
        return 0;
    };
    if let Some(col) = mesh.attrs.get(domain_from_u32(domain), name) {
        let (ptr, byte_len) = col.as_raw_bytes();
        unsafe {
            *out_view = DmAttrView {
                data: ptr,
                byte_len,
                elem_count: col.len() as u32,
                attr_type: col.attr_type() as u32,
                valid: 1,
                _pad: 0,
            };
        }
        1
    } else {
        unsafe {
            *out_view = DmAttrView {
                data: std::ptr::null(),
                byte_len: 0,
                elem_count: 0,
                attr_type: 0,
                valid: 0,
                _pad: 0,
            };
        }
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_raycast(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max: f32,
) -> DmRayHit {
    if scene.is_null() {
        return DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() };
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() };
    };
    match mesh.raycast([ox, oy, oz], [dx, dy, dz], t_max) {
        Some(h) => DmRayHit {
            t: h.t,
            u: h.u,
            v: h.v,
            tri_index: h.tri_index,
            face_index: h.face_index,
            hit: 1,
            pos_x: h.position[0],
            pos_y: h.position[1],
            pos_z: h.position[2],
            norm_x: h.normal[0],
            norm_y: h.normal[1],
            norm_z: h.normal[2],
        },
        None => DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() },
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_begin_stroke(
    scene: *mut DmScene,
    mesh_id: u64,
    brush_kind: u32,
    cx: f32,
    cy: f32,
    cz: f32,
) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let params = BrushParams::from(DmBrushParams { kind: brush_kind, ..Default::default() });
    mesh.begin_sculpt_stroke(params.kind, [cx, cy, cz]);
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_dab(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32,
    cy: f32,
    cz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    params: *const DmBrushParams,
) -> DabResult {
    if scene.is_null() || params.is_null() {
        return DabResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return DabResult::default();
    };
    let p = BrushParams::from(unsafe { *params });
    mesh.sculpt_dab([cx, cy, cz], [nx, ny, nz], p)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_stroke_to(
    scene: *mut DmScene,
    mesh_id: u64,
    tx: f32,
    ty: f32,
    tz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    params: *const DmBrushParams,
    spacing_ratio: f32,
) -> DabResult {
    if scene.is_null() || params.is_null() {
        return DabResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return DabResult::default();
    };
    let p = BrushParams::from(unsafe { *params });
    mesh.sculpt_stroke_to([tx, ty, tz], [nx, ny, nz], p, spacing_ratio)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_end_stroke(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.end_sculpt_stroke();
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_clear_selection(scene: *mut DmScene, mesh_id: u64, domain: u32) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    match domain_from_u32(domain) {
        AttrDomain::Vertex => mesh.attrs.vert_select.clear_all(),
        AttrDomain::Edge => mesh.attrs.edge_select.clear_all(),
        AttrDomain::Face => mesh.attrs.face_select.clear_all(),
        _ => {}
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_all(scene: *mut DmScene, mesh_id: u64, domain: u32) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    match domain_from_u32(domain) {
        AttrDomain::Vertex => mesh.attrs.vert_select.set_all(),
        AttrDomain::Edge => mesh.attrs.edge_select.set_all(),
        AttrDomain::Face => mesh.attrs.face_select.set_all(),
        _ => {}
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_set_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    domain: u32,
    index: u32,
    selected: u32,
) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let idx = index as usize;
    let val = selected != 0;
    match domain_from_u32(domain) {
        AttrDomain::Vertex if idx < mesh.attrs.vert_select.len() => mesh.attrs.vert_select.set(idx, val),
        AttrDomain::Edge if idx < mesh.attrs.edge_select.len() => mesh.attrs.edge_select.set(idx, val),
        AttrDomain::Face if idx < mesh.attrs.face_select.len() => mesh.attrs.face_select.set(idx, val),
        _ => return 0,
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_subdivide_catmull_clark(
    scene: *mut DmScene,
    mesh_id: u64,
    levels: u32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.subdivide_catmull_clark(levels)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_extrude_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dist_along_normal: f32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.extrude_selected_faces([ox, oy, oz], dist_along_normal)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_inset_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    thickness: f32,
    depth: f32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.inset_selected_faces(thickness, depth)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bevel_selected_edges(
    scene: *mut DmScene,
    mesh_id: u64,
    width: f32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.bevel_selected_edges(width)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_loop_cut(
    scene: *mut DmScene,
    mesh_id: u64,
    start_edge: u32,
    factor: f32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.loop_cut(start_edge, factor)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_delete_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.delete_selected_faces()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_merge_vertices_by_distance(
    scene: *mut DmScene,
    mesh_id: u64,
    threshold: f32,
) -> EditResult {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.merge_vertices_by_distance(threshold)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_translate_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    dx: f32,
    dy: f32,
    dz: f32,
) -> u32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.translate_selected([dx, dy, dz])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_undo(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    i32::from(mesh.undo())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_redo(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    i32::from(mesh.redo())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_capture_rest_pose(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.capture_skin_rest_pose();
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_set_vertex_weight(
    scene: *mut DmScene,
    mesh_id: u64,
    vertex: u32,
    bone_id: u16,
    weight: f32,
) -> i32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let vc = mesh.geom.vertex_count();
    SkinData::set_vertex_weight(&mut mesh.attrs, vc, vertex, bone_id, weight);
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_evaluate_lbs(
    scene: *mut DmScene,
    mesh_id: u64,
    bones: *const BoneMat3x4,
    bone_count: u32,
) -> i32 {
    if scene.is_null() || bones.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let slice = unsafe { slice::from_raw_parts(bones, bone_count as usize) };
    i32::from(mesh.evaluate_skin_lbs(slice))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_evaluate_dqs(
    scene: *mut DmScene,
    mesh_id: u64,
    bones: *const DualQuat,
    bone_count: u32,
) -> i32 {
    if scene.is_null() || bones.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let slice = unsafe { slice::from_raw_parts(bones, bone_count as usize) };
    i32::from(mesh.evaluate_skin_dqs(slice))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_ingest_tessellation(
    scene: *mut DmScene,
    body_id: u64,
    positions_xyz: *const f32,
    normals_xyz: *const f32,
    vert_count: u32,
    tri_indices: *const u32,
    tri_cad_face_ids: *const u32,
    tri_count: u32,
) -> u64 {
    if scene.is_null() || positions_xyz.is_null() || tri_indices.is_null() || tri_cad_face_ids.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let pos = unsafe { slice::from_raw_parts(positions_xyz, vert_count as usize * 3) };
    let norms = if normals_xyz.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(normals_xyz, vert_count as usize * 3) })
    };
    let tris = unsafe { slice::from_raw_parts(tri_indices, tri_count as usize * 3) };
    let cad_faces = unsafe { slice::from_raw_parts(tri_cad_face_ids, tri_count as usize) };

    let mut mesh = Mesh::from_triangles("CadBody", pos, tris);
    mesh.ingest_cad_tessellation(body_id, pos, norms, tris, cad_faces);
    unsafe { (*scene).inner.add_mesh(mesh) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_provenance_of_face(
    scene: *const DmScene,
    mesh_id: u64,
    mesh_face: u32,
) -> DmCadFaceRef {
    if scene.is_null() {
        return DmCadFaceRef::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return DmCadFaceRef::default();
    };
    match mesh.cad_provenance_of_face(mesh_face) {
        Some(r) => DmCadFaceRef {
            body_id: r.body_id,
            face_id: r.face_id,
            valid: 1,
        },
        None => DmCadFaceRef::default(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_select_by_face(
    scene: *mut DmScene,
    mesh_id: u64,
    body_id: u64,
    cad_face_id: u32,
) -> u32 {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.select_by_cad_face(body_id, cad_face_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_zero_copy_sculpt_and_render_view_roundtrip() {
        unsafe {
            assert_eq!(dm_abi_version(), 1);
            assert_eq!(dm_zig_version(), 1);

            let scene = dm_scene_create();
            let id = dm_mesh_create_sculpt_grid(scene, 2.0, 2.0, 32, 32);
            assert_ne!(id, DM_INVALID_MESH_ID);
            assert_eq!(dm_mesh_set_mode(scene, id, 2), 1);

            let mut view = std::mem::zeroed::<DmRenderView>();
            assert_eq!(dm_mesh_sync_render_view(scene, id, &mut view), 1);
            assert_eq!(view.vertex_count, 33 * 33);
            assert_eq!(view.tri_count, 32 * 32 * 2);
            assert!(!view.moonshine_vertices.is_null());
            assert_eq!(dm_mesh_clear_gpu_dirty_ranges(scene, id), 1);

            let hit = dm_mesh_raycast(scene, id, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 20.0);
            assert_eq!(hit.hit, 1);
            assert!((hit.t - 5.0).abs() < 1e-3);

            let params = DmBrushParams {
                kind: 0,
                falloff: 0,
                radius: 0.4,
                strength: 0.2,
                secondary: 0.5,
                invert: 0,
                symmetry: 0,
            };
            dm_sculpt_begin_stroke(scene, id, 0, hit.pos_x, hit.pos_y, hit.pos_z);
            let dab = dm_sculpt_dab(scene, id, hit.pos_x, hit.pos_y, hit.pos_z, 0.0, 1.0, 0.0, &params);
            dm_sculpt_end_stroke(scene, id);
            assert!(dab.modified_vertices > 10);

            assert_eq!(dm_mesh_sync_render_view(scene, id, &mut view), 1);
            assert!(view.dirty_range_count >= 1);
            assert_eq!(dm_mesh_undo(scene, id), 1);
            assert_eq!(dm_mesh_redo(scene, id), 1);

            dm_scene_destroy(scene);
        }
    }
}
