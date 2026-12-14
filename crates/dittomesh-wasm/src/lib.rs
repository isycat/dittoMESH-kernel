//! Browser entry points use the same ABI implementation as native hosts.
pub use dittomesh::*;

use std::alloc::{Layout, alloc_zeroed, dealloc};

/// Returns zeroed, 16-byte aligned linear memory, or null on allocation failure.
#[unsafe(no_mangle)]
pub extern "C" fn dm_wasm_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    Layout::from_size_align(size, 16)
        .map(|layout| unsafe { alloc_zeroed(layout) })
        .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// Pass the live pointer and exact size from a single call to `dm_wasm_alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_wasm_free(ptr: *mut u8, size: usize) {
    if !ptr.is_null() {
        let layout = Layout::from_size_align(size, 16).expect("invalid allocation size");
        unsafe { dealloc(ptr, layout) };
    }
}
