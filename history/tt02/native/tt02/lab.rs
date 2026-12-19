// Single-thread comparison adapter for the frozen stories15M-q4_0 file only.
#[allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
mod model;
mod projection;
#[allow(dead_code)]
mod reference;
use model::{Cache, Decoder, VOC};
use projection::Head;
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};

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
struct Sample {
    ids: Vec<usize>,
    stop: &'static str,
    prefill: u128,
    first: u128,
    decode: u128,
}
fn generate(
    engines: &(reference::Decoder, Decoder),
    head: &mut Head,
    prompt: &[usize],
    reuse: bool,
    audit: bool,
) -> Sample {
    let mut cache = Cache::new();
    let mut old = reference::Cache::new();
    let mut step = |id| {
        let a = if reuse {
            engines.1.step(id, &mut cache)
        } else {
            engines.0.step(id, &mut old)
        };
        if audit {
            assert_eq!(
                a.map(f32::to_bits),
                engines.1.step(id, &mut cache).map(f32::to_bits)
            );
        }
        a
    };
    let mut scores = vec![0f32; VOC];
    let mut other = if audit { vec![0f32; VOC] } else { vec![] };
    let mut ids = Vec::with_capacity(LIMIT);
    let mut stop = "limit";
    let mut pending = *prompt.last().unwrap();
    let start = Instant::now();
    for &token in &prompt[..prompt.len() - 1] {
        std::hint::black_box(step(token));
    }
    let before = Instant::now();
    let mut first = 0;
    for pos in 0..LIMIT {
        let x = step(pending);
        head.apply(&x, reuse, &mut scores);
        if audit {
            head.apply(&x, !reuse, &mut other);
            for (id, (&a, &b)) in scores.iter().zip(&other).enumerate() {
                assert!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "logit mismatch at step {pos}, id {id}"
                );
            }
        }
        let mut best = 0;
        for i in 1..VOC {
            if scores[i] > scores[best] {
                best = i;
            }
        }
        if pos == 0 {
            first = start.elapsed().as_nanos();
        }
        if best == 2 {
            stop = "eos";
            break;
        }
        ids.push(best);
        pending = best;
    }
    let decode = before.elapsed().as_nanos();
    assert!(!ids.is_empty());
    Sample {
        ids,
        stop,
        prefill: before.duration_since(start).as_nanos(),
        first,
        decode,
    }
}
fn rate(n: usize, t: u128) -> f64 {
    (n as f64) * 1e9 / (t as f64)
}
fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}
fn main() {
    let args: Vec<_> = env::args_os().collect();
    let path = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    let reps: usize = args[3].to_str().unwrap().parse().unwrap();
    assert!(matches!(reps, 1 | 3 | 5));
    let m = gguf::Model::open(path).unwrap();
    let t = m.get("output.weight").unwrap();
    assert_eq!(t.rank, 2);
    assert_eq!((t.kind, t.width, t.rows, t.stride), (8, 288, VOC, 306));
    use std::io::Read;
    let mut dictionary = vec![0u8; 1 << 20];
    fs::File::open(path)
        .unwrap()
        .read_exact(&mut dictionary)
        .unwrap();
    let vocab = model::vocab(&dictionary);
    let dec = (reference::Decoder::new(&m), Decoder::new(&m));
    let t0 = Instant::now();
    let mut head = Head::new(t.data(&m));
    let setup = t0.elapsed().as_nanos();
    let mut log=String::from("case\trep\torder\tmode\tprefix_ids\tcommitted\tstop\tprefill_ns\tfirst_ns\tdecode_ns\ttotal_ns\n");
    let mut summary =
        String::from("case\tids\tstop\tTT01_tok_s\tTT02_tok_s\tpaired_median_x\tmin_x\tmax_x\n");
    let mut total_ns = [0u128; 2];
    let mut total_n = 0;
    let mut checked = 0;
    let mut preview = String::new();
    for (case, (label, prompt)) in CASES.iter().enumerate() {
        let base = generate(&dec, &mut head, prompt, false, true);
        let alt = generate(&dec, &mut head, prompt, true, false);
        assert_eq!((&base.ids, base.stop), (&alt.ids, alt.stop));
        checked += (base.ids.len() + usize::from(base.stop == "eos")) * VOC;
        let render = |ids: &[usize]| {
            ids.iter()
                .map(|&i| vocab[i])
                .collect::<String>()
                .replace('▁', " ")
                .replace("<0x0A>", "\n")
        };
        writeln!(
            preview,
            "{label}\nPrompt: {}\nOutput: {}\n",
            render(&prompt[1..]),
            render(&base.ids)
        )
        .unwrap();
        fs::write(
            out.join(format!("{label}.ids")),
            format!("{:?}\n", base.ids),
        )
        .unwrap();
        let mut ns = [0u128; 2];
        let mut ratios = Vec::new();
        for k in 0..reps {
            let first = (case + k) % 2;
            let mut pair = [0u128; 2];
            for (order, mode) in [first, 1 - first].into_iter().enumerate() {
                let s = generate(&dec, &mut head, prompt, mode == 1, false);
                assert_eq!(
                    (&s.ids, s.stop),
                    (&base.ids, base.stop),
                    "ID or stop drift {label} rep {k}"
                );
                ns[mode] += s.decode;
                pair[mode] = s.decode;
                let name = ["TT01", "TT02"][mode];
                writeln!(
                    log,
                    "{label}\t{}\t{}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    k + 1,
                    order + 1,
                    prompt.len(),
                    s.ids.len(),
                    s.stop,
                    s.prefill,
                    s.first,
                    s.decode,
                    s.prefill + s.decode
                )
                .unwrap();
            }
            ratios.push(pair[0] as f64 / pair[1] as f64);
        }
        total_n += base.ids.len() * reps;
        for i in 0..2 {
            total_ns[i] += ns[i];
        }
        let n = base.ids.len() * reps;
        let lo = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ratios.iter().copied().fold(0f64, f64::max);
        writeln!(
            summary,
            "{label}\t{}\t{}\t{:.2}\t{:.2}\t{:.3}\t{lo:.3}\t{hi:.3}",
            base.ids.len(),
            base.stop,
            rate(n, ns[0]),
            rate(n, ns[1]),
            median(ratios)
        )
        .unwrap();
    }
    let full = rate(total_n, total_ns[0]);
    let fast = rate(total_n, total_ns[1]);
    let result=format!("TinyStories | Rust CPU, TT01 serial vs TT02 {PARTS} partitions | {total_n} tokens per mode | {checked} scores bit-equal | IDs and stops PASS\nTT01 {full:.2} tok/s | TT02 {fast:.2} tok/s | {:.3}x | head setup {:.2} ms\n",fast/full,setup as f64/1e6);
    for (name, s) in [
        ("samples.tsv", &log),
        ("summary.tsv", &summary),
        ("output.txt", &preview),
        ("result.txt", &result),
    ] {
        fs::write(out.join(name), s).unwrap();
    }
    print!("{summary}{result}");
}

const PARTS: usize = if cfg!(parallel) { 4 } else { 1 };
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
