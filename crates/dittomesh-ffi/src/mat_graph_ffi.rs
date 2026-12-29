//! C ABI exports for incremental Substance Designer `MaterialGraph` evaluation (`D3D-34`).

use std::collections::HashMap;
use std::slice;
use std::sync::atomic::{AtomicI32, Ordering};

use dittomesh_core::mat_graph_runner::{
    MatGraphEvalStats, MatGraphNodeDesc, MatGraphSources, MaterialGraphRunner, mesh_map_kind,
};

use crate::{clear_last_error, set_last_error};

pub struct DmMatGraphRunner {
    inner: MaterialGraphRunner,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_mat_graph_eval_create() -> *mut DmMatGraphRunner {
    Box::into_raw(Box::new(DmMatGraphRunner {
        inner: MaterialGraphRunner::default(),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval_destroy(runner: *mut DmMatGraphRunner) {
    if !runner.is_null() {
        unsafe { drop(Box::from_raw(runner)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval_clear_cache(runner: *mut DmMatGraphRunner) {
    if !runner.is_null() {
        unsafe { (*runner).inner.clear_cache() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval_stats(
    runner: *const DmMatGraphRunner,
    out_stats: *mut MatGraphEvalStats,
) -> i32 {
    if runner.is_null() || out_stats.is_null() {
        return 0;
    }
    unsafe {
        *out_stats = (*runner).inner.stats();
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval_reset_stats(runner: *mut DmMatGraphRunner) {
    if !runner.is_null() {
        unsafe { (*runner).inner.reset_stats() };
    }
}

/// One baked mesh map that mesh map nodes read, as linear RGBA floats with row 0 at V = 0.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmMatGraphMeshMap {
    /// `MeshMapKind` code.
    pub kind: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: *const f32,
}

/// Evaluates a graph without programs or mesh maps. See [`dm_mat_graph_eval`].
///
/// # Safety
/// The requirements of [`dm_mat_graph_eval`] apply.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval_sync(
    runner: *mut DmMatGraphRunner,
    size: u32,
    nodes_ptr: *const MatGraphNodeDesc,
    node_count: u32,
    outputs_7: *const i32,
    out_base_argb: *mut u32,
    out_aorm_argb: *mut u32,
    out_emissive_argb: *mut u32,
    out_normal_argb: *mut u32,
) -> i32 {
    unsafe {
        dm_mat_graph_eval(
            runner,
            size,
            nodes_ptr,
            node_count,
            outputs_7,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            out_base_argb,
            out_aorm_argb,
            out_emissive_argb,
            out_normal_argb,
        )
    }
}

/// Evaluates the nodes of a material graph that earlier evaluations have not computed yet, and packs the
/// PBR outputs as ARGB.
///
/// `programs` holds the encoded programs of function nodes. Another thread may set `*cancel` to a nonzero
/// value to stop before the next node.
///
/// Returns bitmask `1 = has_emissive | 2 = has_normal` on success, `-1` on error, or `-2` when cancelled.
///
/// # Safety
/// Non-null pointers must be valid for the given counts: `size * size` for each output image, 7 for
/// `outputs_7`, and `width * height * 4` floats for each mesh map. `cancel` must stay valid during the call.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_eval(
    runner: *mut DmMatGraphRunner,
    size: u32,
    nodes_ptr: *const MatGraphNodeDesc,
    node_count: u32,
    outputs_7: *const i32,
    programs: *const f32,
    program_len: u32,
    mesh_maps: *const DmMatGraphMeshMap,
    mesh_map_count: u32,
    cancel: *const i32,
    out_base_argb: *mut u32,
    out_aorm_argb: *mut u32,
    out_emissive_argb: *mut u32,
    out_normal_argb: *mut u32,
) -> i32 {
    clear_last_error();
    if runner.is_null() || size == 0 || out_base_argb.is_null() {
        set_last_error("dm_mat_graph_eval: null required argument or zero size");
        return -1;
    }
    let Some(count) = (size as usize).checked_mul(size as usize).filter(|&c| c > 0) else {
        set_last_error("dm_mat_graph_eval: size overflow");
        return -1;
    };
    let descs = unsafe { slice_or_empty(nodes_ptr, node_count as usize) };
    let outs: [i32; 7] = unsafe { slice_or_empty(outputs_7, 7) }.try_into().unwrap_or([-1; 7]);
    let mut borrowed_maps = HashMap::new();
    if mesh_map_count > 0 && descs.iter().any(|d| d.kind == 52) {
        for map in unsafe { slice_or_empty(mesh_maps, mesh_map_count as usize) } {
            let pixels = map.width as usize * map.height as usize;
            if map.rgba.is_null() || pixels == 0 {
                continue;
            }
            let data = unsafe { slice::from_raw_parts(map.rgba.cast::<[f32; 4]>(), pixels) };
            borrowed_maps.insert(mesh_map_kind(map.kind as f32), (map.width, map.height, data));
        }
    }
    let sources = MatGraphSources {
        programs: unsafe { slice_or_empty(programs, program_len as usize) },
        mesh_maps: HashMap::new(),
        borrowed_mesh_maps: borrowed_maps,
    };
    // SAFETY: the caller keeps `cancel` valid, and AtomicI32 has the layout of i32.
    let cancel = unsafe { cancel.cast::<AtomicI32>().as_ref() };
    let stop = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed) != 0);
    unsafe {
        (*runner).inner.eval(
            size,
            descs,
            &sources,
            outs,
            &stop,
            slice::from_raw_parts_mut(out_base_argb, count),
            slice_or_empty_mut(out_aorm_argb, count),
            slice_or_empty_mut(out_emissive_argb, count),
            slice_or_empty_mut(out_normal_argb, count),
        )
    }
}

unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if ptr.is_null() || len == 0 { &[] } else { unsafe { slice::from_raw_parts(ptr, len) } }
}

unsafe fn slice_or_empty_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if ptr.is_null() { &mut [] } else { unsafe { slice::from_raw_parts_mut(ptr, len) } }
}
