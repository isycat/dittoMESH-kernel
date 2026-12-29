//! C ABI exports that read and replace a layer's mask effects, and read baked maps.

use std::slice;

use dittomesh_core::mask_effects::{MASK_EFFECT_KEPT, MASK_EFFECT_PARAMS, MaskEffectDesc};
use dittomesh_core::mat_graph_runner::mesh_map_kind;

use crate::{DmMaterialStack, FfiFallback, catch_ffi_panic};

const ANCHOR_BYTES: usize = 64;
const MAX_EFFECTS: u32 = 256;
const MAX_MAP_SIZE: u32 = 16384;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DmMaskEffect {
    kind: u32,
    blend: u32,
    enabled: u32,
    invert: u32,
    seed: u32,
    source: u32,
    opacity: f32,
    params: [f32; MASK_EFFECT_PARAMS],
    anchor_len: u32,
    anchor: [u8; ANCHOR_BYTES],
}

impl DmMaskEffect {
    fn of(desc: &MaskEffectDesc) -> Self {
        let name = desc.anchor.as_bytes();
        let fits = name.len() <= ANCHOR_BYTES;
        let mut anchor = [0; ANCHOR_BYTES];
        if fits {
            anchor[..name.len()].copy_from_slice(name);
        }
        Self {
            kind: if fits { desc.kind } else { MASK_EFFECT_KEPT },
            blend: desc.blend,
            enabled: u32::from(desc.enabled),
            invert: u32::from(desc.invert),
            seed: desc.seed,
            source: desc.source,
            opacity: desc.opacity,
            params: desc.params,
            anchor_len: if fits { name.len() as u32 } else { 0 },
            anchor,
        }
    }

    fn desc(&self) -> Option<MaskEffectDesc> {
        let name = self.anchor.get(..self.anchor_len as usize)?;
        Some(MaskEffectDesc {
            kind: self.kind,
            blend: self.blend,
            enabled: self.enabled != 0,
            invert: self.invert != 0,
            seed: self.seed,
            source: self.source,
            opacity: self.opacity,
            params: self.params,
            anchor: std::str::from_utf8(name).ok()?.to_owned(),
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_mask_effects(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    out_effects: *mut DmMaskEffect,
    cap: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_mask_effects", -1, || {
        if stack.is_null() {
            return -1;
        }
        let Some(effects) = (unsafe { (*stack).inner.mask_effects(layer_id) }) else { return -1 };
        if !out_effects.is_null() {
            for (i, effect) in effects.iter().take(cap as usize).enumerate() {
                unsafe { out_effects.add(i).write(DmMaskEffect::of(effect)) };
            }
        }
        effects.len() as i32
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_mask_effects(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    effects: *const DmMaskEffect,
    count: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_mask_effects", FfiFallback::ffi_fallback(), || {
        if stack.is_null() || count > MAX_EFFECTS || (effects.is_null() && count > 0) {
            return 0;
        }
        let effects = if count == 0 { &[] } else { unsafe { slice::from_raw_parts(effects, count as usize) } };
        let Some(effects) = effects.iter().map(DmMaskEffect::desc).collect::<Option<Vec<_>>>() else { return 0 };
        i32::from(unsafe { (*stack).inner.set_mask_effects(layer_id, &effects) })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_baked_map(
    stack: *const DmMaterialStack,
    kind: u32,
    width: u32,
    height: u32,
    out_rgba: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_baked_map", FfiFallback::ffi_fallback(), || {
        let sized = (1..=MAX_MAP_SIZE).contains(&width) && (1..=MAX_MAP_SIZE).contains(&height);
        if stack.is_null() || out_rgba.is_null() || kind > 7 || !sized {
            return 0;
        }
        let Some(map) = (unsafe { &(*stack).inner }).baked_map(mesh_map_kind(kind as f32), width, height) else {
            return 0;
        };
        unsafe { std::ptr::copy_nonoverlapping(map.data.as_ptr().cast::<f32>(), out_rgba, map.data.len() * 4) };
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;

    #[test]
    fn mask_effects_and_baked_maps_cross_the_c_interface() {
        unsafe {
            let scene = dm_scene_create();
            let mesh = dm_mesh_create_cube(scene, 2.0);
            dm_uv_smart_project(scene, mesh, 0.95, 0.02);
            let stack = dm_mat_stack_create(32, 32);
            let layer = dm_mat_stack_add_fill_layer(stack, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.5);
            assert_eq!(dm_mat_stack_mask_effects(stack, layer + 9, std::ptr::null_mut(), 0), -1);
            assert_eq!(dm_mat_stack_add_mask_noise(stack, layer, 4.0, 0.5, 0.5, 3), 1);

            let mut read = [DmMaskEffect::of(&noise()); 2];
            assert_eq!(dm_mat_stack_mask_effects(stack, layer, read.as_mut_ptr(), 2), 1);
            assert_eq!((read[0].kind, read[0].seed, read[0].params[2]), (4, 3, 4.0));
            read[1].kind = 5;
            read[1].anchor[..5].copy_from_slice(b"Joint");
            read[1].anchor_len = 5;
            assert_eq!(dm_mat_stack_set_mask_effects(stack, layer, read.as_ptr(), 2), 1);
            assert_eq!(dm_mat_stack_mask_effects(stack, layer, read.as_mut_ptr(), 2), 2);
            assert_eq!(&read[1].anchor[..read[1].anchor_len as usize], b"Joint");

            read[1] = DmMaskEffect { kind: 19, params: [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0, 0.0], ..read[1] };
            assert_eq!(dm_mat_stack_set_mask_effects(stack, layer, read.as_ptr(), 2), 1);
            assert_eq!(dm_mat_stack_mask_map_detail(stack, layer, 1), 16 << 32);
            let red = [0x00FF_0000; 2];
            let give = |effect| dm_mat_stack_set_mask_maps(stack, layer, effect, 2, 1, red.as_ptr(), std::ptr::null(), std::ptr::null());
            assert_eq!((give(0), give(1), give(2)), (0, 1, 0));
            assert_eq!(dm_mat_stack_mask_map_detail(stack, layer, 1), 16 << 32 | 2);
            assert_eq!(dm_mat_stack_mask_map_detail(stack, layer, 0), 0);
            read[1].anchor_len = 65;
            assert_eq!(dm_mat_stack_set_mask_effects(stack, layer, read.as_ptr(), 2), 0);
            assert_eq!(dm_mat_stack_set_mask_effects(stack, layer, std::ptr::null(), 0), 1);

            let mut map = vec![0.0f32; 16 * 16 * 4];
            assert_eq!(dm_mat_stack_baked_map(stack, 4, 16, 16, map.as_mut_ptr()), 0);
            assert_eq!(dm_mat_stack_bake_mesh_maps(stack, scene, mesh, 4, 2), 1);
            assert_eq!(dm_mat_stack_baked_map(stack, 4, 16, 16, map.as_mut_ptr()), 1);
            assert!(map.chunks_exact(4).all(|texel| texel[3] == 1.0));
            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }

    fn noise() -> MaskEffectDesc {
        MaskEffectDesc {
            kind: 4,
            blend: 0,
            enabled: true,
            invert: false,
            seed: 1,
            source: 0,
            opacity: 1.0,
            params: [0.5; MASK_EFFECT_PARAMS],
            anchor: String::new(),
        }
    }
}
