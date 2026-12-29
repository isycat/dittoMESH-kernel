//! C ABI exports for the strokes and pixels that paint layers and masks keep.

use std::ffi::c_void;
use std::slice;
use std::sync::Arc;

use dittomesh_core::material_layers::layer_steps::StepGround;
use dittomesh_core::material_layers::layer_steps::stroke_amounts::StrokeModel;
use dittomesh_core::material_layers::layer_steps::stroke_amounts::smudge::{Canvas, Gaps};
use dittomesh_core::material_layers::steps_blob::{Known, read_runs, read_steps, write_amounts, write_steps};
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
        // SAFETY: the caller gives a picture of this size.
        let Some(picture) = (unsafe { picture_from([width, height, components, depth], srgb, texels) }) else { return -1 };
        stack.staged.push(picture);
        stack.staged.len() as i32 - 1
    })
}

unsafe fn picture_from([width, height, components, depth]: [u32; 4], srgb: u32, texels: *const c_void) -> Option<Arc<StrokePicture>> {
    let sides = 1..=MAX_SIDE;
    if texels.is_null() || !sides.contains(&width) || !sides.contains(&height) || !(1..=4).contains(&components) {
        return None;
    }
    let count = width as usize * height as usize * components as usize;
    // SAFETY: the caller gives a picture of this size.
    let values = unsafe {
        match depth {
            0 => StoredValues::Bits8(slice::from_raw_parts(texels.cast::<u8>(), count).to_vec()),
            1 => StoredValues::Bits16(slice::from_raw_parts(texels.cast::<u16>(), count).to_vec()),
            2 => StoredValues::Float(slice::from_raw_parts(texels.cast::<f32>(), count).to_vec()),
            _ => return None,
        }
    };
    Some(Arc::new(StrokePicture { width, height, components, srgb: srgb != 0, values }))
}

/// A model that strokes are cast on without any layers.
pub struct DmStrokeModel {
    inner: StrokeModel,
    staged: Vec<Arc<StrokePicture>>,
}

/// Prepares a model for strokes, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_stroke_model_create(
    positions: *const f32,
    normals: *const f32,
    uvs: *const f32,
    slots: *const u32,
    triangle_count: u32,
) -> *mut DmStrokeModel {
    catch_ffi_panic("dm_stroke_model_create", std::ptr::null_mut(), || {
        if triangle_count == 0 || positions.is_null() || normals.is_null() || uvs.is_null() || slots.is_null() {
            return std::ptr::null_mut();
        }
        let count = triangle_count as usize;
        // SAFETY: the caller gives three corners for each triangle, and a slot.
        let (positions, normals, uvs, slots) = unsafe {
            (
                slice::from_raw_parts(positions.cast::<[f32; 3]>(), count * 3).to_vec(),
                slice::from_raw_parts(normals.cast::<[f32; 3]>(), count * 3).to_vec(),
                slice::from_raw_parts(uvs.cast::<[f32; 2]>(), count * 3).to_vec(),
                slice::from_raw_parts(slots, count).to_vec(),
            )
        };
        Box::into_raw(Box::new(DmStrokeModel { inner: StrokeModel::new(positions, normals, uvs, slots), staged: Vec::new() }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_stroke_model_destroy(model: *mut DmStrokeModel) {
    catch_ffi_panic("dm_stroke_model_destroy", (), || {
        if !model.is_null() {
            // SAFETY: it came out of a box in `dm_stroke_model_create`.
            drop(unsafe { Box::from_raw(model) });
        }
    });
}

/// Hands over a picture for the strokes to come, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_stroke_model_add_picture(
    model: *mut DmStrokeModel,
    width: u32,
    height: u32,
    components: u32,
    depth: u32,
    srgb: u32,
    texels: *const c_void,
) -> i32 {
    catch_ffi_panic("dm_stroke_model_add_picture", -1, || {
        let Some(model) = (unsafe { model.as_mut() }) else { return -1 };
        // SAFETY: the caller gives a picture of this size.
        let Some(picture) = (unsafe { picture_from([width, height, components, depth], srgb, texels) }) else { return -1 };
        model.staged.push(picture);
        model.staged.len() as i32 - 1
    })
}

/// Paints runs of strokes, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_stroke_model_paint(
    model: *mut DmStrokeModel,
    slot: u32,
    width: u32,
    height: u32,
    bytes: *const u8,
    len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_stroke_model_paint", std::ptr::null_mut(), || {
        let (Some(model), Some(out_len)) = (unsafe { (model.as_mut(), out_len.as_mut()) }) else { return std::ptr::null_mut() };
        *out_len = 0;
        let sides = 1..=MAX_SIDE;
        if bytes.is_null() || !sides.contains(&width) || !sides.contains(&height) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller gives `len` bytes.
        let Some(runs) = read_runs(unsafe { slice::from_raw_parts(bytes, len) }, &model.staged) else { return std::ptr::null_mut() };
        let painted = model.inner.paint(&runs, (slot != u32::MAX).then_some(slot), (width, height));
        into_boxed_c_bytes(write_amounts(&painted), out_len)
    })
}

/// Drags what is on some canvases along with runs of strokes, see `dittomesh.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_stroke_model_smudge(
    model: *mut DmStrokeModel,
    slot: u32,
    width: u32,
    height: u32,
    bytes: *const u8,
    len: usize,
    sources: *const u32,
    clear: *const u8,
    components: *const u32,
    count: u32,
    canvases: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_stroke_model_smudge", 0, || {
        let Some(model) = (unsafe { model.as_mut() }) else { return 0 };
        let sides = 1..=MAX_SIDE;
        let is_missing = bytes.is_null() || sources.is_null() || clear.is_null() || components.is_null() || canvases.is_null();
        if is_missing || !sides.contains(&width) || !sides.contains(&height) {
            return 0;
        }
        let texels = width as usize * height as usize;
        // SAFETY: the caller gives `len` bytes, two numbers for each texel, and one for each canvas.
        let (bytes, gaps, components) = unsafe {
            let gaps = Gaps { sources: slice::from_raw_parts(sources, texels), clear: slice::from_raw_parts(clear, texels) };
            (slice::from_raw_parts(bytes, len), gaps, slice::from_raw_parts(components, count as usize))
        };
        if components.iter().any(|own| !(1..=4).contains(own)) || gaps.sources.iter().any(|&source| source as usize >= texels) {
            return 0;
        }
        let Some(runs) = read_runs(bytes, &model.staged) else { return 0 };
        let numbers = components.iter().map(|&own| (own as usize + 1) * texels).sum();
        // SAFETY: the caller gives the colors and the coverage of each canvas.
        let mut left = unsafe { slice::from_raw_parts_mut(canvases, numbers) };
        let mut all = Vec::with_capacity(components.len());
        for &own in components {
            let (values, rest) = left.split_at_mut(own as usize * texels);
            let (coverage, rest) = rest.split_at_mut(texels);
            all.push(Canvas { components: own as usize, values, coverage });
            left = rest;
        }
        model.inner.smudge(&runs, (slot != u32::MAX).then_some(slot), (width, height), gaps, &mut all);
        1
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

    /// A model whose texture lies flat on it.
    fn square() -> *mut DmStrokeModel {
        let corners = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let positions = corners.map(|[u, v]| [u, v, 0.0]);
        let normals = [[0.0f32, 0.0, 1.0]; 6];
        unsafe { dm_stroke_model_create(positions.as_ptr().cast(), normals.as_ptr().cast(), corners.as_ptr().cast(), [0u32; 2].as_ptr(), 2) }
    }

    /// A run with one stroke over these points.
    fn one_run(points: &[[f32; 3]]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut words = |words: &[u32]| words.iter().for_each(|word| bytes.extend_from_slice(&word.to_le_bytes()));
        let [half, one, tenth] = [0.5f32, 1.0, 0.1].map(f32::to_bits);
        // The version and no pictures. One run, which adds, with full opacity.
        words(&[1, 0, 1, 0, one]);
        // A square tip, a tenth of the texture wide and flat on it, with flow and spacing. It has none of the other settings.
        words(&[1, tenth, 2, 2, one, tenth]);
        words(&[0; 13]);
        // Two paints for the mask, with half and full opacity.
        words(&[2, 9, 0, half, 0, one, one, one, 9, 0, one, 0, one, one, one]);
        // A stroke on the texture with full pressure.
        words(&[1, 0, 0, points.len() as u32]);
        points.iter().for_each(|point| words(&point.map(f32::to_bits)));
        words(&[1, 0, one]);
        bytes
    }

    #[test]
    fn strokes_come_out_as_amounts() {
        let bytes = one_run(&[[0.5, 0.5, 0.0]]);
        let [half, one] = [0.5f32, 1.0].map(f32::to_bits);
        unsafe {
            let model = square();
            let mut len = 0;
            let mut paint = |bytes: &[u8]| {
                let out = dm_stroke_model_paint(model, u32::MAX, 64, 64, bytes.as_ptr(), bytes.len(), &mut len);
                if out.is_null() {
                    return Vec::new();
                }
                let copy = slice::from_raw_parts(out, len).chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
                dm_bytes_free(out, len);
                copy
            };
            assert!(paint(&bytes[..bytes.len() - 4]).is_empty());
            let out: Vec<u32> = paint(&bytes);
            let count = out[2] as usize;
            assert!(count > 20 && out.len() == 2 * (3 + 2 * count) && out[..2] == [0, 0]);
            let middle = out[3..][..count].iter().position(|&texel| texel == 32 * 64 + 32).unwrap();
            assert_eq!([out[3 + count + middle], out[6 + 3 * count + middle]], [half, one]);
            dm_stroke_model_destroy(model);
        }
    }

    #[test]
    fn strokes_drag_what_canvases_show() {
        const TEXELS: usize = 64 * 64;
        let bytes = one_run(&[[0.25, 0.5, 0.0], [0.5, 0.5, 1.0]]);
        let sources: Vec<u32> = (0..TEXELS as u32).collect();
        // One canvas with a color and one with a gray, both with paint in the left half.
        let has = |texel: usize| f32::from(u8::from(texel % 64 < 20));
        let before: Vec<f32> = [3, 1, 1, 1].into_iter().flat_map(|own| (0..TEXELS * own).map(move |at| has(at / own))).collect();
        let mut canvases = before.clone();
        unsafe {
            let model = square();
            let mut smudge = |sources: &[u32]| {
                dm_stroke_model_smudge(model, u32::MAX, 64, 64, bytes.as_ptr(), bytes.len(), sources.as_ptr(), [0u8; TEXELS].as_ptr(), [3, 1].as_ptr(), 2, canvases.as_mut_ptr())
            };
            assert_eq!(smudge(&[TEXELS as u32; TEXELS]), 0);
            assert_eq!(smudge(&sources), 1);
            dm_stroke_model_destroy(model);
        }
        let middle = 32 * 64 + 28;
        for at in [middle * 3, 3 * TEXELS + middle, 4 * TEXELS + middle, 5 * TEXELS + middle] {
            assert!(before[at] == 0.0 && canvases[at] > 0.5, "{at}");
        }
        assert_eq!(canvases[..64 * 3], before[..64 * 3]);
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
