use super::{model, Case, First, Head, Instant};
use metal::*;
use objc::{msg_send, sel, sel_impl};

const HEADER: usize = 132;
const KV: usize = 2 * 6 * 128 * 288;
const WORDS: usize = HEADER + KV + 288 + 768 + 864 + 9 + 288 + 2 * 471 + 288 + 768 + 9 + 24;
const KERNELS: [(&str, u64, u64); 15] = [
    ("rms02", 1, 64),
    ("qkv02", 216, 64),
    ("att02", 6, 64),
    ("out02", 72, 64),
    ("gate02", 192, 64),
    ("down02", 72, 64),
    ("head02", 471, 32),
    ("pick02", 1, 64),
    ("ffnorm02", 1, 64),
    ("rms05", 1, 64),
    ("qkv05", 216, 64),
    ("kv05", 6, 64),
    ("ffnorm05", 1, 64),
    ("relay05", 24, 256),
    ("consume05", 72, 64),
];
pub struct Gpu {
    queue: CommandQueue,
    arena: Buffer,
    weights: Vec<Buffer>,
    pipes: Vec<ComputePipelineState>,
    hot: Vec<u32>,
}
pub struct Run {
    pub ids: Vec<usize>,
    pub ns: u128,
    pub device_ns: u128,
    pub commands: usize,
    pub encode_ns: u128,
    pub hot_hits: usize,
}
fn upload<T: Copy>(d: &DeviceRef, v: &[T]) -> Buffer {
    assert!(!v.is_empty());
    d.new_buffer_with_data(
        v.as_ptr().cast(),
        std::mem::size_of_val(v) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
impl Gpu {
    pub fn new(net: &model::Fused, head: &Head, table: &First) -> Self {
        let d = Device::system_default().expect("No Metal device");
        let opt = CompileOptions::new();
        opt.set_fast_math_enabled(false);
        let pipes: Vec<ComputePipelineState> = {
            let src = format!("#define PACKED 1\n{}", include_str!("decoder.metal"));
            let lib = d
                .new_library_with_source(&src, &opt)
                .unwrap_or_else(|e| panic!("Metal GPU05: {e}"));
            KERNELS
                .iter()
                .map(|&(name, _, n)| {
                    let f = lib.get_function(name, None).unwrap();
                    let p = d.new_compute_pipeline_state_with_function(&f).unwrap();
                    assert!(
                        p.max_total_threads_per_threadgroup() >= n,
                        "{name} thread limit"
                    );
                    p
                })
                .collect()
        };
        println!(
            "Metal {} | width {} | 6 layers | 15072 unique Q8 rows | strict math",
            d.name(),
            pipes[1].thread_execution_width()
        );
        let img = net.image02();
        let (codes, factors, first) = head.planes02();
        let (hot, qkv) = net.hot05(table);
        println!(
            "GPU05 stateless QKV cache: {} rows / {} bytes including map",
            qkv.len() / 864,
            4 * (qkv.len() + hot.len())
        );
        let weights = vec![
            upload(&d, &img.embeds),
            upload(&d, &img.norms),
            upload(&d, &img.digits),
            upload(&d, &img.scales),
            upload(&d, &img.rot),
            upload(&d, &codes),
            upload(&d, &factors),
            upload(&d, &first),
            upload(&d, &hot),
            upload(&d, &qkv),
        ];
        let arena = d.new_buffer((WORDS * 4) as u64, MTLResourceOptions::StorageModeShared);
        Self {
            queue: d.new_command_queue(),
            arena,
            weights,
            pipes,
            hot,
        }
    }
    fn issue<const STAGE: u8>(
        &self,
        layout: usize,
        lo: usize,
        hi: usize,
        prompt: usize,
    ) -> (u128, u128) {
        objc::rc::autoreleasepool(|| {
            let tic = Instant::now();
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_buffer(0, Some(&self.arena), 0);
            for (i, w) in self.weights.iter().enumerate() {
                enc.set_buffer(2 + i as u64, Some(w), 0);
            }
            let dispatch = |k: usize| {
                let (_, groups, threads) = KERNELS[k];
                enc.set_compute_pipeline_state(&self.pipes[k]);
                enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
            };
            for pos in lo..hi {
                let set = |j: usize| {
                    let step = [pos as u32, j as u32];
                    enc.set_bytes(1, 8, step.as_ptr().cast());
                };
                if STAGE != 2 {
                    for layer in 0..6 {
                        set(layer);
                        if layout == 0 {
                            dispatch(0);
                            dispatch(1);
                        } else {
                            dispatch(9);
                            dispatch(10);
                            if layer == 5 && pos + 1 < prompt {
                                dispatch(11);
                                continue;
                            }
                        }
                        dispatch(2);
                        dispatch(3);
                        if layout == 2 {
                            dispatch(12);
                            dispatch(13);
                            dispatch(14);
                        } else {
                            dispatch(8);
                            dispatch(4);
                            dispatch(5);
                        }
                    }
                }
                if STAGE != 1 && pos + 1 >= prompt {
                    set(6);
                    dispatch(0);
                    dispatch(6);
                    dispatch(7);
                }
            }
            enc.end_encoding();
            let encode = tic.elapsed().as_nanos();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(
                cb.status(),
                MTLCommandBufferStatus::Completed,
                "Metal command failed at positions {lo}..{hi}"
            );
            let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
            let b: f64 = unsafe { msg_send![cb, GPUEndTime] };
            (
                if b > a && a > 0. {
                    ((b - a) * 1e9) as u128
                } else {
                    0
                },
                encode,
            )
        })
    }
    // Only prompt IDs enter the arena. A new request overwrites KV in causal
    // order. The untimed audit poisons old entries to detect missing writes.
    pub fn run(&mut self, c: &Case, layout: usize, chunk: usize, poison: bool) -> Run {
        let n = c.p.len();
        assert!(n > 0 && c.limit > 0 && n + c.limit <= 129 && chunk > 0);
        let ptr = self.arena.contents().cast::<u32>();
        unsafe {
            if poison {
                std::ptr::write_bytes(ptr, 0xff, WORDS);
            }
        }
        let tic = Instant::now();
        unsafe {
            std::ptr::write_bytes(ptr, 0, HEADER);
            for (i, &id) in c.p.iter().enumerate() {
                assert!(id < 32000);
                ptr.add(3 + i).write(id as u32);
            }
        }
        let mut device_ns = 0;
        let mut encode_ns = 0;
        let mut commands = 0;
        let mut valid = true;
        let end = n + c.limit - 1;
        for lo in (0..end).step_by(chunk) {
            let hi = (lo + chunk).min(end);
            let (device, encode) = self.issue::<0>(layout, lo, hi, n);
            commands += 1;
            valid &= device != 0;
            device_ns += device;
            encode_ns += encode;
            unsafe {
                assert_eq!(ptr.add(2).read(), 0, "Nonfinite output in {}", c.label);
                if ptr.read() != 0 {
                    break;
                }
            }
        }
        let count = unsafe { ptr.add(1).read() as usize };
        assert!(count > 0 && count <= c.limit);
        let ids: Vec<_> = unsafe { std::slice::from_raw_parts(ptr.add(3 + n), count) }
            .iter()
            .map(|&x| x as usize)
            .collect();
        let ns = tic.elapsed().as_nanos();
        assert!(ids.iter().all(|&x| x < 32000) && !ids[..count - 1].contains(&2));
        assert_eq!(unsafe { ptr.read() }, (ids[count - 1] == 2) as u32);
        assert!(count == c.limit || ids[count - 1] == 2);
        let hot_hits = if layout == 0 {
            0
        } else {
            c.p.iter()
                .chain(ids.iter().take(ids.len() - 1))
                .filter(|&&t| self.hot[t] != u32::MAX)
                .count()
        };
        Run {
            ids,
            hot_hits,
            ns,
            device_ns: if valid { device_ns } else { 0 },
            commands,
            encode_ns,
        }
    }
    // Replay only the last causal position of the just-completed warmup.
    // No future entries are read. Keep split command timings out of the race.
    pub fn profile(&mut self, c: &Case, layout: usize, run: &Run) -> String {
        let t = c.p.len() + run.ids.len() - 2;
        let ptr = self.arena.contents().cast::<u32>();
        let mut times = [0u128; 2];
        for _ in 0..3 {
            unsafe {
                ptr.write(0);
                ptr.add(1).write(run.ids.len() as u32 - 1);
            }
            let (body, _) = self.issue::<1>(layout, t, t + 1, c.p.len());
            let (head, _) = self.issue::<2>(layout, t, t + 1, c.p.len());
            unsafe {
                assert_eq!(ptr.add(2).read(), 0);
                assert_eq!(ptr.add(1).read() as usize, run.ids.len());
                assert_eq!(
                    ptr.add(4 + t).read() as usize,
                    *run.ids.last().unwrap(),
                    "Split replay changed winner"
                );
            }
            if body == 0 || head == 0 {
                return "n/a".into();
            }
            times[0] += body;
            times[1] += head;
        }
        format!(
            "{:.1}/{:.1} us",
            times[0] as f64 / 3000.,
            times[1] as f64 / 3000.
        )
    }
    pub fn dissect06(&mut self, c: &Case, layout: usize, baseline: &Run) -> Vec<(usize, usize, usize, u128, u128)> {
        let n = c.p.len();
        let ptr = self.arena.contents().cast::<u32>();
        let positions = n + baseline.ids.len() - 1;
        let expected: Vec<u32> = self.kv().iter().map(|x| x.to_bits()).collect();
        unsafe {
            std::ptr::write_bytes(ptr, 0xff, WORDS);
            std::ptr::write_bytes(ptr, 0, HEADER);
            for (i, &id) in c.p.iter().enumerate() { ptr.add(3+i).write(id as u32); }
        }
        let mut rows = Vec::new();
        for pos in 0..positions {
            let layer = std::cell::Cell::new(0usize);
            let set = |j| layer.set(j);
            let mut dispatch = |k: usize| {
                let (dev, wall) = objc::rc::autoreleasepool(|| {
                    let tic = Instant::now();
                    let cb = self.queue.new_command_buffer();
                    let enc = cb.new_compute_command_encoder();
                    enc.set_buffer(0, Some(&self.arena), 0);
                    for (i,w) in self.weights.iter().enumerate() { enc.set_buffer(2+i as u64, Some(w), 0); }
                    let step = [pos as u32, layer.get() as u32];
                    enc.set_bytes(1, 8, step.as_ptr().cast());
                    let (_,groups,threads) = KERNELS[k];
                    enc.set_compute_pipeline_state(&self.pipes[k]);
                    enc.dispatch_thread_groups(MTLSize::new(groups,1,1), MTLSize::new(threads,1,1));
                    enc.end_encoding();
                    cb.commit(); cb.wait_until_completed();
                    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
                    let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
                    let b: f64 = unsafe { msg_send![cb, GPUEndTime] };
                    assert!(a > 0. && b > a, "Missing Metal timestamps");
                    (((b-a)*1e9) as u128, tic.elapsed().as_nanos())
                });
                rows.push((pos,layer.get(),k,dev,wall));
            };
            for j in 0..6 {
                set(j);
                if layout == 0 { dispatch(0); dispatch(1); }
                else {
                    dispatch(9); dispatch(10);
                    if j == 5 && pos+1 < n { dispatch(11); continue; }
                }
                dispatch(2); dispatch(3);
                if layout == 2 { dispatch(12); dispatch(13); dispatch(14); }
                else { dispatch(8); dispatch(4); dispatch(5); }
            }
            if pos+1 >= n { set(6); dispatch(0); dispatch(6); dispatch(7); }
            unsafe {
                assert_eq!(ptr.add(2).read(),0);
                if pos+1 >= n { assert_eq!(ptr.add(4+pos).read() as usize, baseline.ids[pos+1-n], "Split replay token mismatch"); }
                assert_eq!(ptr.read()!=0, pos+1==positions && baseline.ids.last()==Some(&2));
            }
        }
        unsafe { assert_eq!(ptr.add(1).read() as usize, baseline.ids.len()); }
        for bank in 0..2 { for layer in 0..6 {
            let start = (bank*6+layer)*128*288;
            for i in start..start+positions*288 { assert_eq!(self.kv()[i].to_bits(),expected[i], "Split replay KV mismatch at {i}"); }
        }}
        rows
    }
    pub fn kernel06(k: usize) -> &'static str { KERNELS[k].0 }
    pub fn kv(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.arena.contents().cast::<f32>().add(HEADER), KV) }
    }
}

