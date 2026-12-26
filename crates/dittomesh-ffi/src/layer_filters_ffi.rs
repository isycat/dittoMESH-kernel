//! C ABI exports that read and replace the filters of a layer.

use std::slice;

use dittomesh_core::PbrChannelMask;
use dittomesh_core::layer_filters::{LAYER_FILTER_PARAMS, LayerFilterDesc};

use crate::{DmMaterialStack, FfiFallback, catch_ffi_panic};

const MAX_FILTERS: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmLayerFilter {
    kind: u32,
    channels: u32,
    enabled: u32,
    seed: u32,
    source: u32,
    params: [f32; LAYER_FILTER_PARAMS],
}

impl DmLayerFilter {
    fn of(desc: &LayerFilterDesc) -> Self {
        let LayerFilterDesc { kind, channels, enabled, seed, source, params } = *desc;
        Self { kind, channels: channels.0, enabled: u32::from(enabled), seed, source, params }
    }

    fn desc(&self) -> LayerFilterDesc {
        let Self { kind, channels, enabled, seed, source, params } = *self;
        LayerFilterDesc { kind, channels: PbrChannelMask(channels), enabled: enabled != 0, seed, source, params }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_layer_filters(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    out_filters: *mut DmLayerFilter,
    cap: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_layer_filters", -1, || {
        if stack.is_null() {
            return -1;
        }
        let Some(filters) = (unsafe { (*stack).inner.layer_filters(layer_id) }) else { return -1 };
        if !out_filters.is_null() {
            for (i, filter) in filters.iter().take(cap as usize).enumerate() {
                unsafe { out_filters.add(i).write(DmLayerFilter::of(filter)) };
            }
        }
        filters.len() as i32
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_filters(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    filters: *const DmLayerFilter,
    count: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_filters", FfiFallback::ffi_fallback(), || {
        if stack.is_null() || count > MAX_FILTERS || (filters.is_null() && count > 0) {
            return 0;
        }
        let filters = if count == 0 { &[] } else { unsafe { slice::from_raw_parts(filters, count as usize) } };
        let filters: Vec<LayerFilterDesc> = filters.iter().map(DmLayerFilter::desc).collect();
        i32::from(unsafe { (*stack).inner.set_layer_filters(layer_id, &filters) })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    #[test]
    fn filters_and_the_strength_of_bumps_cross_the_c_interface() {
        unsafe {
            let stack = dm_mat_stack_create(32, 32);
            let layer = dm_mat_stack_add_fill_layer(stack, 0.9, 0.2, 0.1, 1.0, 0.0, 0.5, 0.5);
            assert_eq!(dm_mat_stack_layer_filters(stack, layer + 9, std::ptr::null_mut(), 0), -1);
            assert_eq!(dm_mat_stack_add_layer_filter(stack, layer, 1, 0.5, 0.2, 0.0), 1);
            let mut read = [DmLayerFilter::of(&LayerFilterDesc {
                kind: 5,
                channels: PbrChannelMask::EMISSIVE,
                enabled: true,
                seed: 0,
                source: 1,
                params: [0.1, 0.5, 0.0, 0.0, 0.0],
            }); 2];
            assert_eq!(dm_mat_stack_layer_filters(stack, layer, read.as_mut_ptr(), 1), 1);
            assert_eq!((read[0].kind, read[0].channels, read[0].enabled, read[0].params[1]), (1, 1, 1, 0.2));
            assert_eq!(dm_mat_stack_set_layer_filters(stack, layer, read.as_ptr(), 2), 1);
            assert_eq!(dm_mat_stack_layer_filters(stack, layer, read.as_mut_ptr(), 2), 2);
            assert_eq!((read[1].kind, read[1].channels), (5, 64));
            read[1].kind = 77;
            assert_eq!(dm_mat_stack_set_layer_filters(stack, layer, read.as_ptr(), 2), 0);
            assert_eq!(dm_mat_stack_set_layer_filters(stack, layer, std::ptr::null(), 0), 1);
            assert_eq!(dm_mat_stack_layer_filters(stack, layer, std::ptr::null_mut(), 0), 0);

            assert_eq!(dm_mat_stack_height_strength(stack), 8.0);
            assert_eq!(dm_mat_stack_set_height_strength(stack, 0.5), 1);
            assert_eq!(dm_mat_stack_set_height_strength(stack, f32::NAN), 0);
            assert_eq!(dm_mat_stack_height_strength(stack), 0.5);
            dm_mat_stack_destroy(stack);
        }
    }
}
