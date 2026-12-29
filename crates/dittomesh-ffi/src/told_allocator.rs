//! Tells the program when the system refuses memory. The browser's kernel keeps its own allocator.

use crate::failure::{Failure, tell};
use std::alloc::{GlobalAlloc, Layout, System};

/// The system's allocator. It says when the system refuses memory.
struct ToldAllocator;

#[cold]
#[inline(never)]
fn refused(size: usize) {
    // Written without allocating.
    let mut text = [0u8; 64];
    let mut rest = &mut text[..];
    let _ = std::io::Write::write_fmt(&mut rest, format_args!("out of memory: {size} bytes were refused"));
    let left = rest.len();
    let len = text.len() - left;
    tell(Failure::OutOfMemory, std::str::from_utf8(&text[..len]).unwrap_or("out of memory"));
}

// SAFETY: every call goes to `System` as it is.
unsafe impl GlobalAlloc for ToldAllocator {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let memory = unsafe { System.alloc(layout) };
        if memory.is_null() {
            refused(layout.size());
        }
        memory
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let memory = unsafe { System.alloc_zeroed(layout) };
        if memory.is_null() {
            refused(layout.size());
        }
        memory
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let memory = unsafe { System.realloc(at, layout, size) };
        if memory.is_null() {
            refused(size);
        }
        memory
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: ToldAllocator = ToldAllocator;
