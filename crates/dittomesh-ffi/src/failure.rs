//! Tells the program what goes wrong inside the kernel, while the failing thread still stands where it failed.
//!
//! Rust ends a process that ran out of memory, or that panicked where it can't unwind, in a way that no crash handler
//! sees. So the program hears of it first and can write a report.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What a [`FailureCallback`] is told of.
#[repr(u32)]
#[derive(Clone, Copy)]
pub(crate) enum Failure {
    /// Rust panicked. The kernel catches most panics and returns an error.
    Panic = 1,
    /// The system refused memory. Most code can't go on without it, and the process ends right after.
    #[cfg(not(target_arch = "wasm32"))]
    OutOfMemory = 2,
}

/// Gets one of [`Failure`], and a text in UTF-8 that is only valid during the call.
type FailureCallback = extern "C" fn(kind: u32, text: *const u8, len: usize);

static CALLBACK: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TELLING: Cell<bool> = const { Cell::new(false) };
}

/// Tells the program's callback, if there is one, and returns whether there was. What fails inside the callback is not told.
pub(crate) fn tell(kind: Failure, text: &str) -> bool {
    let callback = CALLBACK.load(Ordering::Acquire);
    if callback == 0 {
        return false;
    }
    let already = TELLING.try_with(|telling| telling.replace(true)).unwrap_or(true);
    if !already {
        // SAFETY: `dm_on_failure` stores nothing but callbacks of this type.
        let callback: FailureCallback = unsafe { std::mem::transmute(callback) };
        callback(kind as u32, text.as_ptr(), text.len());
        let _ = TELLING.try_with(|telling| telling.set(false));
    }
    true
}

/// Has `callback` told of every panic and every refused allocation from now on, on the thread where it happens. NULL ends that.
#[unsafe(no_mangle)]
pub extern "C" fn dm_on_failure(callback: Option<FailureCallback>) {
    CALLBACK.store(callback.map_or(0, |c| c as usize), Ordering::Release);
    crate::install_rust_panic_hook();
}

/// Fails the way `kind` says, to check that the program reports it: 1 a panic the kernel catches, 2 a panic that ends the
/// process, 3 no memory, 4 a write to address 0, 5 a stack overflow, 6 a call that takes 30 seconds. Anything else does nothing.
#[unsafe(no_mangle)]
pub extern "C" fn dm_fail_on_purpose(kind: u32) {
    match kind {
        1 => crate::catch_ffi_panic("dm_fail_on_purpose", (), || panic!("failed on purpose")),
        2 => panic!("failed on purpose, where nothing can unwind"),
        3 => drop(std::hint::black_box(Vec::<u8>::with_capacity(isize::MAX as usize / 2))),
        // SAFETY: none. The point is to crash.
        4 => unsafe { std::hint::black_box(std::ptr::null_mut::<u32>()).write_volatile(1) },
        5 => {
            let _ = std::thread::spawn(|| std::hint::black_box(overflow(1))).join();
        }
        6 => std::thread::sleep(std::time::Duration::from_secs(30)),
        _ => {}
    }
}

#[allow(unconditional_recursion)]
fn overflow(depth: u64) -> u64 {
    let room = std::hint::black_box([depth; 64]);
    overflow(depth + 1) + room[depth as usize % 64]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TOLD: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());

    extern "C" fn told(kind: u32, text: *const u8, len: usize) {
        let text = unsafe { std::slice::from_raw_parts(text, len) };
        TOLD.lock().unwrap().push((kind, String::from_utf8_lossy(text).into_owned()));
    }

    #[test]
    fn the_program_is_told_of_panics_and_refused_memory() {
        dm_on_failure(Some(told));
        dm_fail_on_purpose(1);
        assert!(Vec::<u8>::new().try_reserve_exact(isize::MAX as usize / 2).is_err());
        dm_on_failure(None);
        let told = TOLD.lock().unwrap();
        assert!(
            told.iter().any(|(kind, text)| *kind == 1 && text.contains("failed on purpose") && text.contains("failure.rs")),
            "{told:?}"
        );
        assert!(told.iter().any(|(kind, text)| *kind == 2 && text.contains("out of memory")), "{told:?}");
    }
}
