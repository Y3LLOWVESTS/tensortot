// One producer and three private helpers. The producer owns slot 0.
// Workers park outside a decode. Publishing a stack job and acknowledging
// completion both use release/acquire, just as for a synchronous fork/join.
use std::{
    cell::{Cell, OnceCell},
    ptr,
    sync::{
        atomic::{
            AtomicBool, AtomicPtr,
            Ordering::{Acquire, Release},
        },
        Arc,
    },
    thread,
};
struct Job {
    func: unsafe extern "C" fn(*const (), *mut f32, usize, usize),
    context: *const (),
    dest: *mut f32,
    width: usize,
}
#[repr(align(128))]
#[derive(Default)]
struct Slot {
    task: AtomicPtr<Job>,
    active: AtomicBool,
    stop: AtomicBool,
}
struct Worker {
    slot: Arc<Slot>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Worker {
    fn start(i: usize) -> Self {
        let slot = Arc::new(Slot::default());
        let s = slot.clone();
        let handle = thread::spawn(move || loop {
            while !s.active.load(Acquire) {
                if s.stop.load(Acquire) {
                    return;
                }
                thread::park();
            }
            let ptr = s.task.load(Acquire);
            if ptr.is_null() {
                std::hint::spin_loop();
                continue;
            }
            // The producer waits for all three null acknowledgements before
            // reusing either stack storage or the partitioned output buffer.
            unsafe {
                let j = &*ptr;
                (j.func)(j.context, j.dest, j.width, i);
            }
            s.task.store(ptr::null_mut(), Release);
        });
        Self {
            slot,
            handle: Some(handle),
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.slot.active.store(false, Release);
        self.slot.stop.store(true, Release);
        let handle = self.handle.take().unwrap();
        handle.thread().unpark();
        let _ = handle.join();
    }
}
thread_local! {
    static POOL:OnceCell<[Worker;3]>=const{OnceCell::new()};
    static ENABLED:Cell<bool>=const{Cell::new(false)};
}
pub fn set(active: bool) {
    if ENABLED.replace(active) == active {
        return;
    }
    POOL.with(|p| {
        for w in p.get_or_init(|| std::array::from_fn(|i| Worker::start(i + 1))) {
            w.slot.active.store(active, Release);
            if active {
                w.handle.as_ref().unwrap().thread().unpark();
            }
        }
    });
}
pub fn split<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
    if !ENABLED.get() {
        return super::standard::run(out, f);
    }
    assert_eq!(out.len() % 4, 0);
    // No unwind can escape the callback while a borrowed job is live.
    unsafe extern "C" fn work<F: Fn(usize, &mut [f32]) + Sync>(
        ctx: *const (),
        p: *mut f32,
        n: usize,
        i: usize,
    ) {
        let f = &*ctx.cast::<F>();
        f(n * i, std::slice::from_raw_parts_mut(p.add(n * i), n));
    }
    POOL.with(|pool| {
        let ws = pool.get().unwrap();
        let job = Job {
            func: work::<F>,
            context: ptr::from_ref(&f).cast(),
            dest: out.as_mut_ptr(),
            width: out.len() / 4,
        };
        let ptr = ptr::from_ref(&job).cast_mut();
        for w in ws {
            w.slot.task.store(ptr, Release);
        }
        unsafe {
            (job.func)(job.context, job.dest, job.width, 0);
        }
        for w in ws {
            while !w.slot.task.load(Acquire).is_null() {
                std::hint::spin_loop();
            }
        }
    })
}
