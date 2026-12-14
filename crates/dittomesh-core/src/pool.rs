//! Zero-dependency persistent fork-join worker pool for low-latency PBVH & kernel parallel dispatch.
//!
//! Cache-line pads atomic counters to eliminate false sharing across cores, spins briefly (~2-3 us)
//! for back-to-back parallel passes without burning SMT/Turbo headroom during serial sections, and
//! skips `done_lock` unless the calling thread actually sleeps.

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

pub fn parallel_for<F: Fn(usize, usize) + Sync>(total: usize, min_chunk: usize, f: F) {
    if total == 0 {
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
            pool.caller_waiting.0.store(true, Ordering::SeqCst);
            if pool.active_workers.0.load(Ordering::Acquire) > 0 {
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
            if self.active_workers.0.fetch_sub(1, Ordering::AcqRel) == 1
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
