use super::{field::Path08, model, pack::Planes, Case, First, Head, Instant};
use metal::*;
use objc::{msg_send, sel, sel_impl};

const HEADER: usize = 132;
const KV: usize = 2 * 6 * 128 * 288;
const WORDS: usize = HEADER + KV + 288 + 768 + 864 + 9 + 288 + 2 * 471 + 288 + 768 + 9 + 24 + 288;
const WIDTH: u64 = 256;
const KERNELS: [(&str, u64, u64); 17] = [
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
    ("orbit08", 1, WIDTH),
    ("qkv08", 108, 128),
    ("out08", 72, 64),
    ("gate08", 96, 128),
    ("down08", 72, 64),
];
pub struct Gpu {
    queue: CommandQueue,
    arena: Buffer,
    weights: Vec<Buffer>,
    pipes: Vec<Option<ComputePipelineState>>,
    orbit_width: u64,
}
pub struct Run {
    pub ids: Vec<usize>,
    pub ns: u128,
    pub device_ns: u128,
    pub commands: usize,
    pub encode_ns: u128,
}
fn upload<T: Copy>(d: &DeviceRef, v: &[T]) -> Buffer {
    assert!(!v.is_empty());
    d.new_buffer_with_data(
        v.as_ptr().cast(),
        std::mem::size_of_val(v) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
fn library08(
    d: &DeviceRef,
    text: &str,
    start: usize,
    end: usize,
    width: u64,
) -> Result<Vec<ComputePipelineState>, String> {
    let opt = CompileOptions::new();
    opt.set_fast_math_enabled(false);
    let base = include_str!("decoder.metal");
    let src = format!("#define PACKED 1\n#define WIDTH08 {width}u\n{base}\n{text}");
    let lib = d.new_library_with_source(&src, &opt)?;
    let mut kernels = Vec::new();
    for (i, &(name, _, threads)) in KERNELS.iter().enumerate().take(end).skip(start) {
        let f = lib.get_function(name, None)?;
        let p = d.new_compute_pipeline_state_with_function(&f)?;
        if p.max_total_threads_per_threadgroup() < if i == 12 { width } else { threads }
            || p.static_threadgroup_memory_length() > d.max_threadgroup_memory_length()
        {
            return Err(format!("{name}: thread or shared memory limit"));
        }
        kernels.push(p);
    }
    Ok(kernels)
}
impl Gpu {
    pub fn new(
        net: &model::Fused,
        head: &Head,
        table: &First,
        path: &Path08,
        planes: &Planes,
    ) -> Self {
        let d = Device::system_default()
            .expect("Metal unavailable in this session. Run micro from a Mac Terminal.");
        let mut pipes: Vec<_> = library08(&d, "", 0, 12, WIDTH)
            .expect("Control shaders")
            .into_iter()
            .map(Some)
            .collect();
        let mut orbit_width = WIDTH;
        let orbit = library08(&d, include_str!("orbit.metal"), 12, 13, WIDTH).or_else(|err| {
            if !err.contains("thread or shared memory limit") {
                return Err(err);
            }
            orbit_width = 128;
            library08(&d, include_str!("orbit.metal"), 12, 13, 128)
        });
        match orbit {
            Ok(p) => pipes.extend(p.into_iter().map(Some)),
            Err(e) => {
                println!(
                    "Orbit unavailable | {}",
                    e.chars().take(450).collect::<String>()
                );
                pipes.push(None);
            }
        }
        match library08(&d, include_str!("bands.metal"), 13, 17, WIDTH) {
            Ok(p) => pipes.extend(p.into_iter().map(Some)),
            Err(e) => {
                println!(
                    "Bands unavailable | {}",
                    e.chars().take(450).collect::<String>()
                );
                pipes.extend((0..4).map(|_| None));
            }
        }
        println!(
            "Metal {} | strict | Orbit group {} | six distinct fields",
            d.name(),
            orbit_width
        );
        let img = net.image02();
        let (codes, factors, first) = head.planes02();
        let (hot, qkv) = net.hot05(table);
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
            upload(&d, &path.shift),
            upload(&d, &[0u32; 13]),
            upload(&d, &planes.codes),
            upload(&d, &planes.scales),
        ];
        let arena = d.new_buffer((WORDS * 4) as u64, MTLResourceOptions::StorageModeShared);
        Self {
            queue: d.new_command_queue(),
            arena,
            weights,
            pipes,
            orbit_width,
        }
    }
    pub fn available(&self, layout: usize) -> bool {
        match layout {
            0 => true,
            1 | 2 => self.pipes[12].is_some(),
            3 | 4 => self.pipes[13].is_some(),
            _ => false,
        }
    }
    fn issue(&self, layout: usize, lo: usize, hi: usize, prompt: usize) -> (u128, u128) {
        objc::rc::autoreleasepool(|| {
            let tic = Instant::now();
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            enc.set_buffer(0, Some(&self.arena), 0);
            for (i, w) in self.weights[..10].iter().enumerate() {
                enc.set_buffer(2 + i as u64, Some(w), 0);
            }
            if layout != 0 {
                let index = if layout == 2 || layout == 4 { 11 } else { 10 };
                enc.set_buffer(14, Some(&self.weights[index]), 0);
                if layout <= 2 {
                    enc.set_buffer(15, Some(&self.weights[12]), 0);
                    enc.set_buffer(16, Some(&self.weights[13]), 0);
                }
            }
            let dispatch = |k: usize| {
                let (_, groups, n) = KERNELS[k];
                let threads = if k == 12 { self.orbit_width } else { n };
                enc.set_compute_pipeline_state(self.pipes[k].as_ref().unwrap());
                enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
            };
            for pos in lo..hi {
                let decision = pos + 1 >= prompt;
                let set = |j: usize| {
                    let step = [pos as u32, j as u32];
                    enc.set_bytes(1, 8, step.as_ptr().cast());
                };
                if layout == 1 || layout == 2 {
                    set(decision as usize);
                    dispatch(12);
                } else {
                    for layer in 0..6 {
                        set(layer);
                        if layout == 0 {
                            dispatch(9);
                            dispatch(10);
                        } else {
                            dispatch(13);
                        }
                        if layer == 5 && !decision {
                            dispatch(11);
                            continue;
                        }
                        dispatch(2);
                        if layout == 0 {
                            dispatch(3);
                            dispatch(8);
                            dispatch(4);
                            dispatch(5);
                        } else {
                            dispatch(14);
                            dispatch(15);
                            dispatch(16);
                        }
                    }
                }
                if decision {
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
                "Metal command failed at {lo}..{hi}"
            );
            let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
            let b: f64 = unsafe { msg_send![cb, GPUEndTime] };
            (
                if a > 0. && b > a {
                    ((b - a) * 1e9) as u128
                } else {
                    0
                },
                encode,
            )
        })
    }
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
            let (device, encode) = self.issue(layout, lo, hi, n);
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
        Run {
            ids,
            ns,
            device_ns: if valid { device_ns } else { 0 },
            commands,
            encode_ns,
        }
    }
    pub fn kv(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.arena.contents().cast::<f32>().add(HEADER), KV) }
    }
    pub fn bits(&self, n: usize) -> Vec<u32> {
        let ptr = self.arena.contents().cast::<u32>();
        let mut data = Vec::with_capacity(12 * n * 288 + 2 * 288 + 9 + 942);
        for bank in 0..12 {
            let k = bank * 128 * 288;
            data.extend(self.kv()[k..k + n * 288].iter().map(|v| v.to_bits()));
        }
        // Check last residual and all inputs and partial winners of the last head.
        let x = HEADER + KV;
        let tail = x + 288 + 768 + 864;
        unsafe {
            data.extend_from_slice(std::slice::from_raw_parts(ptr.add(x), 288));
            data.extend_from_slice(std::slice::from_raw_parts(ptr.add(tail), 9 + 288 + 942));
        }
        data
    }
}
