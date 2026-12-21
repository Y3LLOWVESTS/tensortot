use super::*;
use metal::*;
use objc::{msg_send, sel, sel_impl};
pub struct Engine {
    q: CommandQueue,
    w: Buffer,
    s: Buffer,
    p: Vec<ComputePipelineState>,
    m: usize,
}
pub fn new(weights: &[u32], m: usize) -> Engine {
    let d = Device::system_default().expect("Metal unavailable");
    let opt = CompileOptions::new();
    opt.set_fast_math_enabled(false);
    let l = d
        .new_library_with_source(
            &format!("#define MODE {m}\n{}", include_str!("field.metal")),
            &opt,
        )
        .unwrap();
    let p: Vec<_> = STEPS
        .iter()
        .map(|(name, _)| {
            let f = l.get_function(name, None).unwrap();
            let p = d.new_compute_pipeline_state_with_function(&f).unwrap();
            assert!(p.max_total_threads_per_threadgroup() >= 32);
            p
        })
        .collect();
    if m == 0 {
        println!(
            "Native Metal {} | execution width {} | max threads {}",
            d.name(),
            p[1].thread_execution_width(),
            p[1].max_total_threads_per_threadgroup()
        );
    }
    let mem = MTLResourceOptions::StorageModeShared;
    let w = d.new_buffer_with_data(weights.as_ptr().cast(), weights.len() as u64 * 4, mem);
    let s = d.new_buffer(N as u64 * 4, mem);
    Engine {
        q: d.new_command_queue(),
        w,
        s,
        p,
        m,
    }
}
impl Runner for Engine {
    fn run(&self, input: &[u32], audit: bool) -> (Vec<u32>, f64) {
        objc::rc::autoreleasepool(|| unsafe {
            let ptr = self.s.contents().cast::<u32>();
            std::ptr::copy_nonoverlapping(input.as_ptr(), ptr, input.len());
            let cb = self.q.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_buffer(0, Some(&self.w), 0);
            enc.set_buffer(1, Some(&self.s), 0);
            for (i, (_, n)) in STEPS.iter().enumerate() {
                if (self.m == 0 && i % 2 == 0) || (i == 4 && !audit) {
                    continue;
                }
                enc.set_compute_pipeline_state(&self.p[i]);
                enc.dispatch_thread_groups(MTLSize::new(*n, 1, 1), MTLSize::new(32, 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
            let a: f64 = msg_send![cb, GPUStartTime];
            let b: f64 = msg_send![cb, GPUEndTime];
            let (offset, len) = if audit { (0, N) } else { (1344, 288) };
            (
                std::slice::from_raw_parts(ptr.add(offset), len).to_vec(),
                (b - a) * 1e6,
            )
        })
    }
}
