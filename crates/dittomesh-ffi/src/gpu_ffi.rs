//! C ABI exports for `dittomesh-gpu` (Vulkan on Windows/Linux, Metal on macOS/iOS).

use std::slice;

use dittomesh_gpu::{
    GpuFrameDesc, GpuMeshDraw, GpuOverlayDesc, GpuOverlayGenerations, GpuViewport, GpuViewportStats,
};

use crate::{DmScene, catch_ffi_panic, clear_last_error, copy_utf8_to_c, set_last_error};

pub struct DmGpuContext {
    inner: GpuViewport,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_gpu_create() -> *mut DmGpuContext {
    clear_last_error();
    catch_ffi_panic("dm_gpu_create", std::ptr::null_mut(), || match GpuViewport::new() {
        Ok(inner) => Box::into_raw(Box::new(DmGpuContext { inner })),
        Err(err) => {
            set_last_error(err);
            std::ptr::null_mut()
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_destroy(gpu: *mut DmGpuContext) {
    if !gpu.is_null() {
        unsafe { drop(Box::from_raw(gpu)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_backend_name(gpu: *const DmGpuContext, out_utf8: *mut u8, cap: u32) -> u32 {
    if gpu.is_null() {
        return 0;
    }
    let name = unsafe { (*gpu).inner.backend_name() };
    unsafe { copy_utf8_to_c(name, out_utf8, cap) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_sync_mesh(gpu: *mut DmGpuContext, scene: *mut DmScene, mesh_id: u64) -> i32 {
    if gpu.is_null() || scene.is_null() {
        return 0;
    }
    let ok = catch_ffi_panic("dm_gpu_sync_mesh", false, || unsafe {
        (*gpu).inner.sync_mesh(&mut (*scene).inner, mesh_id)
    });
    i32::from(ok)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_remove_mesh(gpu: *mut DmGpuContext, mesh_id: u64) {
    if !gpu.is_null() {
        unsafe { (*gpu).inner.remove_mesh(mesh_id) };
    }
}

/// Says that a texture holds sRGB colour (base colour, emissive) and not plain numbers. Call it before the first upload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_mark_colour_texture(gpu: *mut DmGpuContext, tex_key: u64) {
    if !gpu.is_null() {
        unsafe { (*gpu).inner.mark_colour_texture(tex_key) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_upload_texture_bgra(
    gpu: *mut DmGpuContext,
    tex_key: u64,
    width: u32,
    height: u32,
    pixels_argb: *const u32,
    revision: u64,
) -> i32 {
    if gpu.is_null() || pixels_argb.is_null() || width == 0 || height == 0 {
        return 0;
    }
    let count = (width as usize).saturating_mul(height as usize);
    let pixels = unsafe { slice::from_raw_parts(pixels_argb, count) };
    i32::from(catch_ffi_panic("dm_gpu_upload_texture_bgra", false, || unsafe {
        (*gpu).inner.upload_texture_bgra(tex_key, width, height, pixels, revision)
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_upload_texture_rect_bgra(
    gpu: *mut DmGpuContext,
    tex_key: u64,
    full_width: u32,
    full_height: u32,
    x: u32,
    y: u32,
    rw: u32,
    rh: u32,
    full_pixels_argb: *const u32,
    revision: u64,
) -> i32 {
    if gpu.is_null() || full_pixels_argb.is_null() || full_width == 0 || full_height == 0 {
        return 0;
    }
    let count = (full_width as usize).saturating_mul(full_height as usize);
    let pixels = unsafe { slice::from_raw_parts(full_pixels_argb, count) };
    i32::from(catch_ffi_panic("dm_gpu_upload_texture_rect_bgra", false, || unsafe {
        (*gpu)
            .inner
            .upload_texture_rect_bgra(tex_key, full_width, full_height, x, y, rw, rh, pixels, revision)
    }))
}

/// Batched sparse sub-rect upload: uploads `rect_count` `[x, y, rw, rh]` dirty rects in one FFI call,
/// tightly packing mip-0 rows and coalescing CPU/GPU mip-chain updates once per mip level.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_upload_texture_rects_bgra(
    gpu: *mut DmGpuContext,
    tex_key: u64,
    full_width: u32,
    full_height: u32,
    rects_xywh: *const u32,
    rect_count: u32,
    full_pixels_argb: *const u32,
    revision: u64,
) -> i32 {
    if gpu.is_null() || full_pixels_argb.is_null() || full_width == 0 || full_height == 0 {
        return 0;
    }
    if rect_count == 0 {
        return 1;
    }
    if rects_xywh.is_null() {
        return 0;
    }
    let count = (full_width as usize).saturating_mul(full_height as usize);
    let pixels = unsafe { slice::from_raw_parts(full_pixels_argb, count) };
    let rc = (rect_count as usize).min(256);
    let raw_rects = unsafe { slice::from_raw_parts(rects_xywh, rc * 4) };
    let mut rects = Vec::with_capacity(rc);
    for i in 0..rc {
        rects.push([
            raw_rects[i * 4],
            raw_rects[i * 4 + 1],
            raw_rects[i * 4 + 2],
            raw_rects[i * 4 + 3],
        ]);
    }
    i32::from(catch_ffi_panic("dm_gpu_upload_texture_rects_bgra", false, || unsafe {
        (*gpu)
            .inner
            .upload_texture_rects_bgra(tex_key, full_width, full_height, &rects, pixels, revision)
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_remove_texture(gpu: *mut DmGpuContext, tex_key: u64) {
    if !gpu.is_null() {
        unsafe { (*gpu).inner.remove_texture(tex_key) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_render_frame(
    gpu: *mut DmGpuContext,
    scene: *mut DmScene,
    frame_desc: *const GpuFrameDesc,
    meshes: *const GpuMeshDraw,
    mesh_count: u32,
    overlays: *const GpuOverlayDesc,
    out_bgra: *mut u8,
    out_cap: u32,
) -> i32 {
    clear_last_error();
    if gpu.is_null() || scene.is_null() || frame_desc.is_null() || out_bgra.is_null() {
        set_last_error("dm_gpu_render_frame: null required argument");
        return -1;
    }
    let desc = unsafe { &*frame_desc };
    let draws: &[GpuMeshDraw] = if meshes.is_null() || mesh_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(meshes, mesh_count as usize) }
    };
    let default_ov = GpuOverlayDesc::default();
    let ov = if overlays.is_null() {
        &default_ov
    } else {
        unsafe { &*overlays }
    };
    let out_buf = unsafe { slice::from_raw_parts_mut(out_bgra, out_cap as usize) };
    catch_ffi_panic("dm_gpu_render_frame", -1, || {
        match unsafe { (*gpu).inner.render_frame(&mut (*scene).inner, desc, draws, ov, out_buf) } {
            Ok(written) => written as i32,
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_set_overlay_generations(
    gpu: *mut DmGpuContext,
    gens: *const GpuOverlayGenerations,
) {
    if gpu.is_null() || gens.is_null() {
        return;
    }
    unsafe { (*gpu).inner.set_overlay_generations(*gens) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_render_frame_pipelined(
    gpu: *mut DmGpuContext,
    scene: *mut DmScene,
    frame_desc: *const GpuFrameDesc,
    meshes: *const GpuMeshDraw,
    mesh_count: u32,
    overlays: *const GpuOverlayDesc,
    out_bgra: *mut u8,
    out_cap: u32,
) -> i32 {
    clear_last_error();
    if gpu.is_null() || scene.is_null() || frame_desc.is_null() || out_bgra.is_null() {
        set_last_error("dm_gpu_render_frame_pipelined: null required argument");
        return -1;
    }
    let desc = unsafe { &*frame_desc };
    let draws: &[GpuMeshDraw] = if meshes.is_null() || mesh_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(meshes, mesh_count as usize) }
    };
    let default_ov = GpuOverlayDesc::default();
    let ov = if overlays.is_null() {
        &default_ov
    } else {
        unsafe { &*overlays }
    };
    let out_buf = unsafe { slice::from_raw_parts_mut(out_bgra, out_cap as usize) };
    catch_ffi_panic("dm_gpu_render_frame_pipelined", -1, || {
        match unsafe { (*gpu).inner.render_frame_pipelined(&mut (*scene).inner, desc, draws, ov, out_buf) } {
            Ok(written) => written as i32,
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_flush_readback(
    gpu: *mut DmGpuContext,
    out_bgra: *mut u8,
    out_cap: u32,
) -> i32 {
    clear_last_error();
    if gpu.is_null() || out_bgra.is_null() {
        set_last_error("dm_gpu_flush_readback: null required argument");
        return -1;
    }
    let out_buf = unsafe { slice::from_raw_parts_mut(out_bgra, out_cap as usize) };
    catch_ffi_panic("dm_gpu_flush_readback", -1, || {
        match unsafe { (*gpu).inner.flush_readback(out_buf) } {
            Ok(written) => written as i32,
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    })
}

/// Copies a frame that finished since the last harvest into `out_bgra` without waiting or drawing.
/// Returns the bytes written, `0` while no newer frame is ready, or `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_take_ready_frame(
    gpu: *mut DmGpuContext,
    out_bgra: *mut u8,
    out_cap: u32,
) -> i32 {
    clear_last_error();
    if gpu.is_null() || out_bgra.is_null() {
        set_last_error("dm_gpu_take_ready_frame: null required argument");
        return -1;
    }
    let out_buf = unsafe { slice::from_raw_parts_mut(out_bgra, out_cap as usize) };
    catch_ffi_panic("dm_gpu_take_ready_frame", -1, || {
        match unsafe { (*gpu).inner.take_ready_frame(out_buf) } {
            Ok(written) => written as i32,
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_get_stats(
    gpu: *const DmGpuContext,
    out_stats: *mut GpuViewportStats,
) -> i32 {
    if gpu.is_null() || out_stats.is_null() {
        return 0;
    }
    unsafe {
        *out_stats = (*gpu).inner.stats();
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gpu_reset_stats(gpu: *mut DmGpuContext) {
    if !gpu.is_null() {
        unsafe { (*gpu).inner.reset_stats() };
    }
}
