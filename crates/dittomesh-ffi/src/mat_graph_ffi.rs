//! C ABI exports for incremental Substance Designer `MaterialGraph` evaluation (`D3D-34`).

use std::slice;

use dittomesh_core::mat_graph_runner::{MatGraphEvalStats, MatGraphNodeDesc, MaterialGraphRunner};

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

/// Synchronizes the procedural material DAG descriptors (`0..=45` atomic Substance Designer nodes),
/// incrementally evaluates only dirty downstream nodes, and packs PBR ARGB outputs.
///
/// Returns bitmask `1 = has_emissive | 2 = has_normal` on success, or `-1` on error.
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
    clear_last_error();
    if runner.is_null() || size == 0 || out_base_argb.is_null() {
        set_last_error("dm_mat_graph_eval_sync: null required argument or zero size");
        return -1;
    }
    let Some(count) = (size as usize).checked_mul(size as usize).filter(|&c| c > 0) else {
        set_last_error("dm_mat_graph_eval_sync: size overflow");
        return -1;
    };
    let descs = if nodes_ptr.is_null() || node_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(nodes_ptr, node_count as usize) }
    };
    let outs = if outputs_7.is_null() {
        [-1i32; 7]
    } else {
        let s = unsafe { slice::from_raw_parts(outputs_7, 7) };
        [s[0], s[1], s[2], s[3], s[4], s[5], s[6]]
    };

    let mut empty_aorm = Vec::new();
    let mut empty_em = Vec::new();
    let mut empty_nm = Vec::new();

    let base_slice = unsafe { slice::from_raw_parts_mut(out_base_argb, count) };
    let aorm_slice = if out_aorm_argb.is_null() {
        &mut empty_aorm[..]
    } else {
        unsafe { slice::from_raw_parts_mut(out_aorm_argb, count) }
    };
    let em_slice = if out_emissive_argb.is_null() {
        &mut empty_em[..]
    } else {
        unsafe { slice::from_raw_parts_mut(out_emissive_argb, count) }
    };
    let nm_slice = if out_normal_argb.is_null() {
        &mut empty_nm[..]
    } else {
        unsafe { slice::from_raw_parts_mut(out_normal_argb, count) }
    };

    unsafe {
        (*runner)
            .inner
            .eval_sync(size, descs, outs, base_slice, aorm_slice, em_slice, nm_slice)
    }
}
