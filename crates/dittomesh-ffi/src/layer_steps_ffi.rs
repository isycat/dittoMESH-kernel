//! C ABI exports for the strokes and pixels that paint layers and masks keep.

use std::ffi::c_void;
use std::slice;
use std::sync::Arc;

use dittomesh_core::material_layers::layer_steps::StepGround;
use dittomesh_core::material_layers::steps_blob::{Known, read_steps, write_steps};
use dittomesh_core::strokes::{StoredValues, StrokePicture};

use crate::{DmMaterialStack, DmScene, catch_ffi_panic, into_boxed_c_bytes, surface_of};

const MAX_SIDE: u32 = 16384;

/// Hands over a picture for the next steps, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_stage_step_picture(
    stack: *mut DmMaterialStack,
    width: u32,
    height: u32,
    components: u32,
    depth: u32,
    srgb: u32,
    texels: *const c_void,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_stage_step_picture", -1, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return -1 };
        let sides = 1..=MAX_SIDE;
        if texels.is_null() || !sides.contains(&width) || !sides.contains(&height) || !(1..=4).contains(&components) {
            return -1;
        }
        let count = width as usize * height as usize * components as usize;
        // SAFETY: the caller gives a picture of this size.
        let values = unsafe {
            match depth {
                0 => StoredValues::Bits8(slice::from_raw_parts(texels.cast::<u8>(), count).to_vec()),
                1 => StoredValues::Bits16(slice::from_raw_parts(texels.cast::<u16>(), count).to_vec()),
                2 => StoredValues::Float(slice::from_raw_parts(texels.cast::<f32>(), count).to_vec()),
                _ => return -1,
            }
        };
        stack.staged.push(Arc::new(StrokePicture { width, height, components, srgb: srgb != 0, values }));
        stack.staged.len() as i32 - 1
    })
}

/// Gives a layer or its mask other steps, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_steps(
    stack: *mut DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    layer_id: u32,
    of_mask: u32,
    bytes: *const u8,
    len: usize,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_steps", 0, || {
        if len == 0 {
            return unsafe { stack.as_mut() }.map_or(0, |stack| i32::from(stack.inner.flatten_layer_steps(layer_id, of_mask != 0)));
        }
        if stack.is_null() || scene.is_null() || bytes.is_null() {
            return 0;
        }
        // SAFETY: the caller gives live handles and `len` bytes.
        let (bytes, staged) = unsafe { (slice::from_raw_parts(bytes, len), std::mem::take(&mut (*stack).staged)) };
        let Some((part, whole)) = (unsafe { surface_of(stack, scene, mesh_id).zip((*scene).inner.get(mesh_id)) }) else { return 0 };
        let stack = unsafe { &mut *stack };
        let of_mask = of_mask != 0;
        let known = stack.inner.layer_steps(layer_id, of_mask);
        let steps = known.as_ref().map_or(&[][..], |known| &known.steps);
        let Some(read) = read_steps(bytes, Known { steps, staged: &staged }, of_mask) else { return 0 };
        let ground = StepGround { mesh: part, whole: stack.slot.map(|slot| (whole, slot)) };
        i32::from(stack.inner.set_layer_steps(layer_id, of_mask, read.start, read.steps, &read.flat, ground))
    })
}

/// The steps of a layer or its mask, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_layer_steps(stack: *mut DmMaterialStack, layer_id: u32, of_mask: u32, out_len: *mut usize) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_layer_steps", std::ptr::null_mut(), || {
        let (Some(stack), Some(out_len)) = (unsafe { (stack.as_mut(), out_len.as_mut()) }) else { return std::ptr::null_mut() };
        *out_len = 0;
        let Some(steps) = stack.inner.layer_steps(layer_id, of_mask != 0) else { return std::ptr::null_mut() };
        into_boxed_c_bytes(write_steps(steps.start, &steps.steps), out_len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    /// A mask step with one picture, handed over beforehand.
    fn picture_step() -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut int = |value: u32| bytes.extend_from_slice(&value.to_le_bytes());
        // The version, the start 0, and the picture with its size, which only is there to be read.
        [1, 0, 1, 1, 0, 0, 0, 0, 0, 0].into_iter().for_each(&mut int);
        // One step with pixels, without a name, shown, mixed as usual and fully opaque, for the mask, without coverage.
        [1, 1, u32::MAX, 0, 1, 0, 1.0f32.to_bits(), 1, 9, 0, 0, u32::MAX].into_iter().for_each(&mut int);
        bytes
    }

    #[test]
    fn steps_go_in_and_come_back() {
        unsafe {
            let scene = dm_scene_create();
            let mesh = dm_mesh_create_icosphere(scene, 1.0, 2);
            let stack = dm_mat_stack_create(32, 32);
            let layer = dm_mat_stack_add_fill_layer(stack, 0.5, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5);
            let mut len = 0;
            assert!(dm_mat_stack_layer_steps(stack, layer, 1, &mut len).is_null());
            let bytes = picture_step();
            let set = |bytes: &[u8]| dm_mat_stack_set_layer_steps(stack, scene, mesh, layer, 1, bytes.as_ptr(), bytes.len());
            assert_eq!(set(&bytes), 0, "the picture is missing");
            let half = [128u8; 4];
            assert_eq!(dm_mat_stack_stage_step_picture(stack, 2, 2, 5, 0, 0, half.as_ptr().cast()), -1);
            assert_eq!(dm_mat_stack_stage_step_picture(stack, 2, 2, 1, 0, 0, half.as_ptr().cast()), 0);
            assert_eq!(set(&bytes), 1);
            let mask = (*stack).inner.get_layer(layer).unwrap().mask.bitmap.as_ref().unwrap().data[77][0];
            assert!((mask - 128.0 / 255.0).abs() < 1e-6);
            let back = dm_mat_stack_layer_steps(stack, layer, 1, &mut len);
            let again = slice::from_raw_parts(back, len).to_vec();
            dm_bytes_free(back, len);
            assert_eq!(set(&again), 1);
            assert_eq!(set(&[]), 1);
            assert!(dm_mat_stack_layer_steps(stack, layer, 1, &mut len).is_null());
            assert_eq!(dm_mat_stack_undo(stack), 1);
            let back = dm_mat_stack_layer_steps(stack, layer, 1, &mut len);
            assert_eq!(slice::from_raw_parts(back, len), again);
            dm_bytes_free(back, len);
            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }
}
