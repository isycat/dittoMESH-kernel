//! Zero-dependency persistent fork-join worker pool for microsecond-latency PBVH parallel dispatch.
//!
//! Avoids OS thread creation (`CreateThread` / `pthread_create`) per sculpt dab by keeping
//! persistent worker threads parked on a generation counter with a brief spin before sleeping.

use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

struct Job {
    func: fn(usize, usize, *const ()),
    ctx: *const (),
    total: usize,
    chunk: usize,
}

unsafe impl Sync for Job {}

struct PoolState {
    generation: usize,
}

pub struct WorkerPool {
    num_threads: usize,
    state: Mutex<PoolState>,
    wake: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    job_ptr: AtomicPtr<Job>,
    next_idx: AtomicUsize,
    active_workers: AtomicUsize,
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
            state: Mutex::new(PoolState { generation: 0 }),
            wake: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
            next_idx: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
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

    // Serialize concurrent callers onto the global pool cleanly.
    static CALLER_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _caller_guard = CALLER_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();

    let chunk = (total / (pool.num_threads * 2)).max(min_chunk).max(1);
    let job = Job {
        func: trampoline::<F>,
        ctx: (&f as *const F).cast(),
        total,
        chunk,
    };

    pool.next_idx.store(0, Ordering::Relaxed);
    pool.active_workers.store(pool.num_threads - 1, Ordering::Release);
    pool.job_ptr.store((&job as *const Job).cast_mut(), Ordering::Release);

    {
        let mut st = pool.state.lock().unwrap();
        st.generation = st.generation.wrapping_add(1);
        pool.wake.notify_all();
    }

    // Calling thread executes chunks alongside workers.
    pool.drain_job(&job);

    // Brief spin wait before condvar wait for sub-microsecond completion.
    let mut spins = 0u32;
    while pool.active_workers.load(Ordering::Acquire) > 0 {
        if spins < 2000 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            let guard = pool.done_lock.lock().unwrap();
            if pool.active_workers.load(Ordering::Acquire) > 0 {
                drop(pool.done_cv.wait(guard).unwrap());
            }
        }
    }

    pool.job_ptr.store(std::ptr::null_mut(), Ordering::Release);
}

impl WorkerPool {
    fn drain_job(&self, job: &Job) {
        loop {
            let start = self.next_idx.fetch_add(job.chunk, Ordering::Relaxed);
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
            {
                let mut st = self.state.lock().unwrap();
                while st.generation == seen_gen {
                    st = self.wake.wait(st).unwrap();
                }
                seen_gen = st.generation;
            }
            let ptr = self.job_ptr.load(Ordering::Acquire);
            if !ptr.is_null() {
                let job = unsafe { &*ptr };
                self.drain_job(job);
            }
            if self.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _g = self.done_lock.lock().unwrap();
                self.done_cv.notify_one();
            }
        }
    }
}
