//! C ABI exports for 16-core procedural `.dittomat` layer-stack evaluation & bounded DAG caching.

use std::slice;

use dittomesh_core::dittomat::{
    DittoMatCustomSlot, DittoMatEvalLayer, DittoMatEvalStats, DittoMatEvaluatorEngine,
};

use crate::{clear_last_error, set_last_error};

pub struct DmDittoMatEvaluator {
    inner: DittoMatEvaluatorEngine,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_dittomat_eval_create() -> *mut DmDittoMatEvaluator {
    Box::into_raw(Box::new(DmDittoMatEvaluator {
        inner: DittoMatEvaluatorEngine::default(),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_dittomat_eval_destroy(eval: *mut DmDittoMatEvaluator) {
    if !eval.is_null() {
        unsafe { drop(Box::from_raw(eval)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_dittomat_eval_clear_cache(eval: *mut DmDittoMatEvaluator) {
    if !eval.is_null() {
        unsafe { (*eval).inner.clear_cache() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_dittomat_eval_stats(
    eval: *const DmDittoMatEvaluator,
    out_stats: *mut DittoMatEvalStats,
) -> i32 {
    if eval.is_null() || out_stats.is_null() {
        return 0;
    }
    unsafe {
        *out_stats = (*eval).inner.stats();
    }
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_dittomat_eval_reset_stats(eval: *mut DmDittoMatEvaluator) {
    if !eval.is_null() {
        unsafe { (*eval).inner.reset_stats() };
    }
}

/// Evaluates the flattened visible `.dittomat` layer stack across all CPU cores with bounded
/// full-result, prefix-DAG, and pattern×mask caching.
///
/// Returns a non-negative bitmask of `DITTOMAT_FLAG_HAS_*` (`1=emissive, 2=normal, 4=openpbr`)
/// on success, or `-1` on error.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_dittomat_eval_stack(
    eval: *mut DmDittoMatEvaluator,
    size: u32,
    layers_ptr: *const DittoMatEvalLayer,
    layer_count: u32,
    custom_defaults_ptr: *const f32,
    custom_count: u32,
    custom_slots_ptr: *const DittoMatCustomSlot,
    custom_slot_count: u32,
    role_indices_5: *const i32,
    solo_custom_idx: i32,
    out_base_argb: *mut u32,
    out_aorm_argb: *mut u32,
    out_emissive_argb: *mut u32,
    out_normal_argb: *mut u32,
    out_openpbr_argb: *mut u32,
) -> i32 {
    clear_last_error();
    if eval.is_null() || size == 0 || out_base_argb.is_null() {
        set_last_error("dm_dittomat_eval_stack: null required argument or zero size");
        return -1;
    }
    let count = match (size as usize).checked_mul(size as usize) {
        Some(c) if c > 0 => c,
        _ => {
            set_last_error("dm_dittomat_eval_stack: size overflow");
            return -1;
        }
    };
    let layers = if layers_ptr.is_null() || layer_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(layers_ptr, layer_count as usize) }
    };
    let custom_defaults = if custom_defaults_ptr.is_null() || custom_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(custom_defaults_ptr, custom_count as usize) }
    };
    let custom_slots = if custom_slots_ptr.is_null() || custom_slot_count == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(custom_slots_ptr, custom_slot_count as usize) }
    };
    let roles = if role_indices_5.is_null() {
        [-1i32; 5]
    } else {
        let s = unsafe { slice::from_raw_parts(role_indices_5, 5) };
        [s[0], s[1], s[2], s[3], s[4]]
    };

    let mut empty_aorm = Vec::new();
    let mut empty_em = Vec::new();
    let mut empty_norm = Vec::new();
    let mut empty_op = Vec::new();

    let base_slice = unsafe { slice::from_raw_parts_mut(out_base_argb, count) };
    let aorm_slice = if out_aorm_argb.is_null() {
        empty_aorm.as_mut_slice()
    } else {
        unsafe { slice::from_raw_parts_mut(out_aorm_argb, count) }
    };
    let em_slice = if out_emissive_argb.is_null() {
        empty_em.as_mut_slice()
    } else {
        unsafe { slice::from_raw_parts_mut(out_emissive_argb, count) }
    };
    let norm_slice = if out_normal_argb.is_null() {
        empty_norm.as_mut_slice()
    } else {
        unsafe { slice::from_raw_parts_mut(out_normal_argb, count) }
    };
    let op_slice = if out_openpbr_argb.is_null() {
        empty_op.as_mut_slice()
    } else {
        unsafe { slice::from_raw_parts_mut(out_openpbr_argb, count) }
    };

    match unsafe {
        (*eval).inner.evaluate(
            size,
            layers,
            custom_defaults,
            custom_slots,
            roles,
            solo_custom_idx,
            base_slice,
            aorm_slice,
            em_slice,
            norm_slice,
            op_slice,
        )
    } {
        Ok(flags) => flags as i32,
        Err(err) => {
            set_last_error(err);
            -1
        }
    }
}
