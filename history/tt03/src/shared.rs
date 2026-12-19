const LIMIT: usize = 64;
const CASES: [(&str, &[usize]); 3] = [
    (
        "story",
        &[
            1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257,
        ],
    ),
    (
        "forest",
        &[
            1, 3118, 2462, 29892, 297, 278, 13569, 29892, 263, 2217, 11203,
        ],
    ),
    (
        "boy",
        &[
            1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 8023, 4257, 4335, 29889,
        ],
    ),
];
const PARTS: usize = 4;
fn split<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
    assert_eq!(out.len() % PARTS, 0);
    if PARTS == 1 {
        return f(0, out);
    }
    struct Job<'a, T> {
        p: *mut f32,
        n: usize,
        f: &'a T,
    }
    extern "C" fn work<T: Fn(usize, &mut [f32]) + Sync>(ctx: *mut (), i: usize) {
        unsafe {
            let job = &*ctx.cast::<Job<T>>();
            let offset = i * job.n;
            (job.f)(
                offset,
                std::slice::from_raw_parts_mut(job.p.add(offset), job.n),
            );
        }
    }
    extern "C" {
        fn dispatch_get_global_queue(priority: isize, flags: usize) -> *mut ();
        fn dispatch_apply_f(n: usize, q: *mut (), ctx: *mut (), cb: extern "C" fn(*mut (), usize));
    }
    // Synchronous dispatch runs each index once on disjoint output ranges.
    let mut job = Job {
        p: out.as_mut_ptr(),
        n: out.len() / PARTS,
        f: &f,
    };
    unsafe {
        dispatch_apply_f(
            PARTS,
            dispatch_get_global_queue(0, 0),
            (&mut job as *mut Job<F>).cast(),
            work::<F>,
        )
    }
}
