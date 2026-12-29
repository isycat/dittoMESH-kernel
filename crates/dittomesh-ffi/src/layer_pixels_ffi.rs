//! C ABI export that gives a paint layer finished pixels.

use std::ffi::{CStr, c_char, c_void};
use std::slice;

use dittomesh_core::material_layers::{LayerPixels, LayerPlane, PixelValues};

use crate::{DmMaterialStack, catch_ffi_panic};

const MAX_SIDE: u32 = 65536;

/// # Safety
/// `texels` is aligned for its depth and holds `count` numbers, which outlive the result.
unsafe fn values<'a>(depth: u32, texels: *const c_void, count: usize) -> Option<PixelValues<'a>> {
    // SAFETY: as above.
    unsafe {
        match depth {
            0 => Some(PixelValues::Bits8(slice::from_raw_parts(texels.cast(), count))),
            1 => Some(PixelValues::Bits16(slice::from_raw_parts(texels.cast(), count))),
            2 => Some(PixelValues::Float(slice::from_raw_parts(texels.cast(), count))),
            _ => None,
        }
    }
}

/// # Safety
/// `name` is null or ends with a zero byte.
unsafe fn plane(channel: u32, name: *const c_char) -> Option<LayerPlane> {
    Some(match channel {
        0 => LayerPlane::BaseColor,
        1 => LayerPlane::Metallic,
        2 => LayerPlane::Roughness,
        3 => LayerPlane::Height,
        4 => LayerPlane::Normal,
        5 => LayerPlane::Ao,
        6 => LayerPlane::Emissive,
        7 => LayerPlane::Alpha,
        8 if !name.is_null() => LayerPlane::Custom(unsafe { CStr::from_ptr(name) }.to_str().ok()?.into()),
        9 => LayerPlane::Mask,
        _ => return None,
    })
}

/// Replaces a channel of a Paint layer or the mask of a layer, see `dittomesh.h`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_pixels(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    channel: u32,
    name: *const c_char,
    width: u32,
    height: u32,
    components: u32,
    depth: u32,
    texels: *const c_void,
    srgb: u32,
    coverage_depth: u32,
    coverage: *const c_void,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_pixels", 0, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return 0 };
        let sized = (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height) && matches!(components, 1 | 3 | 4);
        if texels.is_null() || !sized {
            return 0;
        }
        let count = width as usize * height as usize;
        // SAFETY: the caller gives pictures of this size.
        let (Some(plane), Some(texels)) = (unsafe { (plane(channel, name), values(depth, texels, count * components as usize)) }) else { return 0 };
        let covered = if coverage.is_null() {
            None
        } else {
            let Some(values) = (unsafe { values(coverage_depth, coverage, count) }) else { return 0 };
            Some(LayerPixels { width, height, components: 1, values, srgb: false })
        };
        let pixels = LayerPixels { width, height, components, values: texels, srgb: srgb != 0 };
        i32::from(stack.inner.set_layer_pixels(layer_id, &plane, pixels, covered))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    #[test]
    fn a_layer_takes_pixels_and_refuses_what_it_cannot_read() {
        unsafe {
            let stack = dm_mat_stack_create(4, 4);
            let layer = dm_mat_stack_add_paint_layer(stack);
            let set = |channel, name: *const c_char, components, depth, texels: *const c_void, coverage| {
                dm_mat_stack_set_layer_pixels(stack, layer, channel, name, 2, 2, components, depth, texels, 0, 1, coverage)
            };
            let bytes = [255u8; 16];
            let words = [u16::MAX; 4];
            let floats = [0.5f32; 4];
            assert_eq!(set(0, std::ptr::null(), 4, 0, bytes.as_ptr().cast(), std::ptr::null()), 1);
            assert_eq!(set(2, std::ptr::null(), 1, 1, words.as_ptr().cast(), words.as_ptr().cast()), 1);
            assert_eq!(set(3, std::ptr::null(), 1, 2, floats.as_ptr().cast(), std::ptr::null()), 1);
            assert_eq!(set(8, std::ptr::null(), 1, 1, words.as_ptr().cast(), std::ptr::null()), 0);
            assert_eq!(set(8, c"Unknown".as_ptr(), 1, 1, words.as_ptr().cast(), std::ptr::null()), 0);
            assert_eq!(set(2, std::ptr::null(), 2, 1, words.as_ptr().cast(), std::ptr::null()), 0);
            assert_eq!(set(2, std::ptr::null(), 1, 3, words.as_ptr().cast(), std::ptr::null()), 0);
            dm_mat_stack_destroy(stack);
        }
    }
}
