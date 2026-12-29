//! Zero-dependency persistent fork-join worker pool for low-latency PBVH & kernel parallel dispatch.
//!
//! Cache-line pads atomic counters to eliminate false sharing across cores, spins briefly (~2-3 us)
//! for back-to-back parallel passes without burning SMT/Turbo headroom during serial sections, and
//! skips `done_lock` unless the calling thread actually sleeps.

use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    static BACKGROUND: Cell<bool> = const { Cell::new(false) };
}

/// Materials larger than this take long enough to be evaluated in the [`background`].
pub(crate) const BACKGROUND_EDGE: u32 = 512;

/// Keeps long work off the shared pool while it lives. See [`background`].
pub struct Background {
    outer: bool,
    /// The mark belongs to one thread.
    _thread: PhantomData<*const ()>,
}

/// Marks this thread's work as background work: until the guard is dropped, its [`parallel_for`] calls use
/// half of the cores on threads of their own. The pool then stays free for painting, which would otherwise
/// find it busy and fall back to one core.
pub fn background() -> Background {
    Background { outer: BACKGROUND.replace(true), _thread: PhantomData }
}

impl Drop for Background {
    fn drop(&mut self) {
        BACKGROUND.set(self.outer);
    }
}

#[cfg(target_arch = "wasm32")]
pub fn parallel_for<F: Fn(usize, usize) + Sync>(total: usize, _min_chunk: usize, f: F) {
    if total > 0 {
        f(0, total);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_pool {
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct Job {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    total: usize,
    chunk: usize,
}

unsafe impl Sync for Job {}

#[repr(align(64))]
struct CachePadded<T>(T);

pub struct WorkerPool {
    num_threads: usize,
    generation: CachePadded<AtomicUsize>,
    sleeping: CachePadded<AtomicUsize>,
    next_idx: CachePadded<AtomicUsize>,
    active_workers: CachePadded<AtomicUsize>,
    caller_waiting: CachePadded<AtomicBool>,
    job_ptr: CachePadded<AtomicPtr<Job>>,
    state: Mutex<usize>,
    wake: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

static GLOBAL_POOL_REF: OnceLock<&'static WorkerPool> = OnceLock::new();

fn background_for<F: Fn(usize, usize) + Sync>(total: usize, min_chunk: usize, f: F) {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).max(1);
    let chunk = (total / (threads * 4)).max(min_chunk).max(1);
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            f(start, (start + chunk).min(total));
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads.min(total.div_ceil(chunk)) {
            scope.spawn(work);
        }
        work();
    });
}

pub fn parallel_for<F: Fn(usize, usize) + Sync>(total: usize, min_chunk: usize, f: F) {
    if total == 0 {
        return;
    }
    if super::BACKGROUND.get() {
        background_for(total, min_chunk, f);
        return;
    }
    let pool = *GLOBAL_POOL_REF.get_or_init(|| {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 32);
        let pool: &'static WorkerPool = Box::leak(Box::new(WorkerPool {
            num_threads: n,
            generation: CachePadded(AtomicUsize::new(0)),
            sleeping: CachePadded(AtomicUsize::new(0)),
            next_idx: CachePadded(AtomicUsize::new(0)),
            active_workers: CachePadded(AtomicUsize::new(0)),
            caller_waiting: CachePadded(AtomicBool::new(false)),
            job_ptr: CachePadded(AtomicPtr::new(std::ptr::null_mut())),
            state: Mutex::new(0),
            wake: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        }));
        for _ in 1..n {
            std::thread::Builder::new()
                .name("dittomesh-worker".into())
                .spawn(move || pool.worker_loop())
                .expect("failed to spawn dittomesh worker");
        }
        pool
    });

    if pool.num_threads <= 1 || total <= min_chunk {
        f(0, total);
        return;
    }

    fn trampoline<F: Fn(usize, usize) + Sync>(start: usize, end: usize, ctx: *const ()) {
        let closure = unsafe { &*(ctx as *const F) };
        closure(start, end);
    }

    static CALLER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let Ok(_caller_guard) = CALLER_LOCK.get_or_init(|| Mutex::new(())).try_lock() else {
        // Pool is already busy with another concurrent or outer parallel_for: run inline immediately
        // instead of stalling interactive threads or deadlocking on nested calls.
        f(0, total);
        return;
    };

    let chunk = (total / (pool.num_threads * 2)).max(min_chunk).max(1);
    let job = Job {
        func: trampoline::<F>,
        ctx: (&f as *const F).cast(),
        total,
        chunk,
    };

    pool.next_idx.0.store(0, Ordering::Relaxed);
    pool.caller_waiting.0.store(false, Ordering::Relaxed);
    pool.active_workers.0.store(pool.num_threads - 1, Ordering::Release);
    pool.job_ptr.0.store((&job as *const Job).cast_mut(), Ordering::Release);

    let new_gen = pool.generation.0.fetch_add(1, Ordering::Release).wrapping_add(1);
    if pool.sleeping.0.load(Ordering::SeqCst) > 0 {
        let mut st = pool.state.lock().unwrap();
        *st = new_gen;
        pool.wake.notify_all();
    }

    pool.drain_job(&job);

    let mut spins = 0u32;
    while pool.active_workers.0.load(Ordering::Acquire) > 0 {
        if spins < 2000 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            let guard = pool.done_lock.lock().unwrap();
            // The last worker counts itself out and then looks for a waiting caller, while the caller says that it
            // waits and then looks at the count. All four must be SeqCst, or both can miss the other.
            pool.caller_waiting.0.store(true, Ordering::SeqCst);
            if pool.active_workers.0.load(Ordering::SeqCst) > 0 {
                drop(pool.done_cv.wait(guard).unwrap());
            }
            pool.caller_waiting.0.store(false, Ordering::Relaxed);
        }
    }

    pool.job_ptr.0.store(std::ptr::null_mut(), Ordering::Release);
}

impl WorkerPool {
    fn drain_job(&self, job: &Job) {
        loop {
            let start = self.next_idx.0.fetch_add(job.chunk, Ordering::Relaxed);
            if start >= job.total {
                break;
            }
            let end = (start + job.chunk).min(job.total);
            (job.func)(start, end, job.ctx);
        }
    }

    fn worker_loop(&self) {
        let mut seen_gen = 0usize;
        loop {
            // Short spin (~3-5 us) catches back-to-back parallel_for passes without burning SMT/Turbo.
            let mut spins = 0u32;
            let mut cur_gen = self.generation.0.load(Ordering::Acquire);
            while cur_gen == seen_gen && spins < 1500 {
                std::hint::spin_loop();
                spins += 1;
                cur_gen = self.generation.0.load(Ordering::Acquire);
            }

            if cur_gen == seen_gen {
                self.sleeping.0.fetch_add(1, Ordering::SeqCst);
                {
                    let mut st = self.state.lock().unwrap();
                    loop {
                        cur_gen = self.generation.0.load(Ordering::Acquire);
                        if cur_gen != seen_gen {
                            break;
                        }
                        st = self.wake.wait(st).unwrap();
                    }
                }
                self.sleeping.0.fetch_sub(1, Ordering::SeqCst);
            }
            seen_gen = cur_gen;

            let ptr = self.job_ptr.0.load(Ordering::Acquire);
            if !ptr.is_null() {
                let job = unsafe { &*ptr };
                self.drain_job(job);
            }
            if self.active_workers.0.fetch_sub(1, Ordering::SeqCst) == 1
                && self.caller_waiting.0.load(Ordering::SeqCst)
            {
                let _g = self.done_lock.lock().unwrap();
                self.done_cv.notify_one();
            }
        }
    }
}
}

#[cfg(not(target_arch = "wasm32"))]
pub use native_pool::parallel_for;

/// Joins what `make` gives for the parts of `0..total`, in order.
pub fn map_parts<T: Send + Sync>(total: usize, per_part: usize, make: impl Fn(std::ops::Range<usize>) -> Vec<T> + Sync) -> Vec<T> {
    let parts: Vec<std::sync::OnceLock<Vec<T>>> = std::iter::repeat_with(Default::default).take(total.div_ceil(per_part)).collect();
    parallel_for(parts.len(), 1, |first, last| {
        for (i, part) in parts.iter().enumerate().take(last).skip(first) {
            let _ = part.set(make(i * per_part..((i + 1) * per_part).min(total)));
        }
    });
    // One more, as some callers add an end.
    let mut out = Vec::with_capacity(parts.iter().filter_map(|part| part.get()).map(Vec::len).sum::<usize>() + 1);
    parts.into_iter().filter_map(std::sync::OnceLock::into_inner).for_each(|mut part| out.append(&mut part));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn background_work_covers_everything_once_and_ends_with_its_guard() {
        let hits: Vec<AtomicU32> = (0..10_000).map(|_| AtomicU32::new(0)).collect();
        {
            let _background = background();
            parallel_for(hits.len(), 7, |from, to| {
                for hit in &hits[from..to] {
                    hit.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(BACKGROUND.get());
        }
        assert!(!BACKGROUND.get());
        assert!(hits.iter().all(|hit| hit.load(Ordering::Relaxed) == 1));
    }
}
