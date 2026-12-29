mod adapter;
mod codec;
mod field;
#[cfg(target_os = "macos")]
mod stream;
use codec::*;
use field::Bank;
use std::{
    env,
    fs::{self, File},
    hint::black_box,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};
type Pair = [Vec<u8>; 2];
const LABELS: [&str; 4] = ["packed", "field4", "center3", "shared3"];
const PASSES: usize = 4;
const REPS: usize = 3;
fn sums(x: &[i8]) -> Vec<i32> {
    x.chunks_exact(32)
        .map(|a| a.iter().map(|&z| z as i32).sum())
        .collect()
}
fn input() -> Vec<i8> {
    let mut state = 0x724588121903531au64;
    (0..WIDTH)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state % 255) as i16 - 127) as i8
        })
        .collect()
}
struct Case {
    raw: Pair,
    four: Pair,
    three: Pair,
}
impl Case {
    fn run<const AUDIT: bool>(&self, id: usize, x: &[i8], out: &mut [f32]) {
        let n = self.raw[0].len() / ROW;
        assert_eq!(out.len(), 2 * n);
        if id == 0 {
            adapter::run(x, &self.raw, out);
            return;
        }
        let shared = if id == 2 { None } else { Some(Bank::new(x)) };
        for (side, rows) in out.chunks_exact_mut(n).enumerate() {
            let own;
            let bank = match &shared {
                Some(b) => b,
                None => {
                    own = Bank::new(x);
                    &own
                }
            };
            if id == 1 {
                adapter::apply::<4, AUDIT>(x, bank, &self.four[side], &self.raw[side], rows);
            } else {
                adapter::apply::<3, AUDIT>(x, bank, &self.three[side], &self.raw[side], rows);
            }
        }
    }
    fn verify(&self, x: &[i8]) -> Vec<f32> {
        let mut gold = vec![0.; 2 * self.raw[0].len() / ROW];
        self.run::<true>(0, x, &mut gold);
        let mut y = vec![0.; gold.len()];
        for i in 1..4 {
            self.run::<true>(i, x, &mut y);
            check(&gold, &y);
        }
        gold
    }
}
fn check(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        assert!(
            u.is_finite() && u.to_bits() == v.to_bits(),
            "row {i}: {u} vs {v}"
        );
    }
}
fn build(raw: Pair) -> (Case, [u128; 2], usize) {
    assert_eq!(raw[0].len(), raw[1].len());
    let now = Instant::now();
    let four = raw.each_ref().map(|a| encode::<4>(a));
    let t4 = now.elapsed().as_micros();
    let now = Instant::now();
    let three = raw.each_ref().map(|a| encode::<3>(a));
    let t3 = now.elapsed().as_micros();
    let mut escapes = 0;
    for i in 0..2 {
        audit::<4>(&raw[i], &four[i]);
        escapes += audit::<3>(&raw[i], &three[i]);
    }
    (Case { raw, four, three }, [t4, t3], escapes)
}
fn synthetic() {
    let v = [-128, 127, -57, 41];
    let table = field::subset(&v);
    for m in 0..16 {
        assert_eq!(
            table[m],
            (0..4)
                .filter(|k| m & (1 << k) != 0)
                .map(|k| v[k] as i16)
                .sum::<i16>()
        );
    }
    let mut raw = [vec![0; STRIPE], vec![0; STRIPE]];
    for (j, a) in raw.iter_mut().enumerate() {
        for (r, b) in a.chunks_exact_mut(144).enumerate() {
            b[..4].copy_from_slice(&[0, 60, 0, 56]);
            for k in 4..144 {
                b[k] = if j == 0 && k >= 16 {
                    0x77
                } else {
                    (r * 13 + k * 71) as u8
                };
            }
        }
    }
    let (case, _, count) = build(raw);
    assert!(count > 0);
    case.verify(&input());
    case.verify(&vec![-128; WIDTH]);
    case.verify(&vec![127; WIDTH]);
    println!("GFA03 check PASS | complements, 3/4-bit inverse, escapes, extreme inputs, AVX2 row agreement");
}
fn digest(a: &[u8]) -> String {
    let mut p = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    p.stdin.take().unwrap().write_all(a).unwrap();
    let out = p.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned()
}
fn read_sample(model: &Path, dir: &Path) -> (Pair, u128) {
    let inventory = fs::read_to_string(dir.join("tensors.tsv")).unwrap();
    let mut src = File::open(model).unwrap();
    let meta = src.metadata().unwrap();
    assert_eq!(meta.len(), 15686273440);
    let mut raw = [vec![0; 8 * STRIPE], vec![0; 8 * STRIPE]];
    let t = Instant::now();
    for (side, name) in ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]
        .iter()
        .enumerate()
    {
        let p: Vec<_> = inventory
            .lines()
            .find(|s| s.split('\t').next() == Some(*name))
            .expect("missing target tensor")
            .split('\t')
            .collect();
        assert_eq!((&p[1..3], p[4]), (&["Q4_K", "6656x19968"][..], "74760192"));
        let start = p[3].parse::<u64>().unwrap();
        assert!(start <= meta.len() - 74760192);
        for (i, span) in raw[side].chunks_exact_mut(8 * ROW).enumerate() {
            src.seek(SeekFrom::Start(start + ((i * 2496 / 16) * 8 * ROW) as u64))
                .unwrap();
            src.read_exact(span).unwrap();
        }
    }
    let us = t.elapsed().as_micros();
    assert_eq!(
        meta.modified().unwrap(),
        src.metadata().unwrap().modified().unwrap()
    );
    let hashes = raw.each_ref().map(|a| digest(a));
    assert_eq!(
        hashes[0], "c6a8af96c1865b9b4424097bd3e38a49b8b4849c448952e14858c8209cae7769",
        "gate sample changed"
    );
    assert_eq!(
        hashes[1], "ef7e4d12f2c0a4a0cce45b29ce7360c9d1cf50304ba289cfc861a5e2dd3e2ce6",
        "up sample changed"
    );
    fs::write(
        dir.join("manifest.txt"),
        format!(
            "gate={}\nup={}\nseed=724588121903531a\nthreads=1 passes={PASSES} reps={REPS}\n",
            hashes[0], hashes[1]
        ),
    )
    .unwrap();
    (raw, us)
}
fn median(mut a: [u128; PASSES]) -> u128 {
    a.sort_unstable();
    (a[1] + a[2]) / 2
}
fn screen(model: &Path, dir: &Path, streaming: bool) {
    let (raw, read) = read_sample(model, dir);
    let (case, prep, esc) = build(raw);
    let x = input();
    let gold = case.verify(&x);
    let mut y = vec![0.; gold.len()];
    let mut times = [[0u128; PASSES]; 4];
    for pass in 0..PASSES {
        for id in [0, 1, 3, 2].map(|k| (k + pass) % 4) {
            let now = Instant::now();
            for _ in 0..REPS {
                black_box(&case).run::<false>(id, black_box(&x), black_box(&mut y));
                black_box(&y);
            }
            times[id][pass] = now.elapsed().as_nanos() / REPS as u128;
            check(&gold, &y);
        }
    }
    let payload = |v: &Pair| v.iter().map(Vec::len).sum::<usize>();
    let sizes = [
        payload(&case.raw),
        payload(&case.four),
        payload(&case.three),
        payload(&case.three),
    ];
    println!("GFA03 | 128 gate + 128 up rows | single input | one CPU worker | resident");
    println!(
        "Outside timer | sample read {read} us | encode 4/3-bit {}/{} us | {esc} exceptions",
        prep[0], prep[1]
    );
    report_times(dir, "times.tsv", times, sizes);
    if streaming {
        #[cfg(target_os = "macos")]
        {
            let streamed = stream::measure(&case, dir, &x, &gold);
            println!("Sequential read + compute | F_NOCACHE requested | sample only");
            report_times(dir, "stream.tsv", streamed, sizes);
        }
        #[cfg(not(target_os = "macos"))]
        panic!("stream mode requires macOS");
    }
    println!("PASS | exact codes, headers, group dots and 256 f32 scores per arm | no inference");
}
fn report_times(dir: &Path, name: &str, times: [[u128; PASSES]; 4], sizes: [usize; 4]) {
    let mut report = File::create(dir.join(name)).unwrap();
    writeln!(
        report,
        "arm\tpayload_B\tp1_ns\tp2_ns\tp3_ns\tp4_ns\tmedian_ns\tpaired_x1000"
    )
    .unwrap();
    for id in 0..4 {
        let t = times[id];
        let mid = median(t);
        let ratio = median(std::array::from_fn(|p| times[0][p] * 1000 / t[p]));
        println!(
            "{:9} {:7} B | {:5}.{:03} us | {}.{:03}x",
            LABELS[id],
            sizes[id],
            mid / 1000,
            mid % 1000,
            ratio / 1000,
            ratio % 1000
        );
        writeln!(
            report,
            "{}\t{}\t{}\t{}\t{}\t{}\t{mid}\t{ratio}",
            LABELS[id], sizes[id], t[0], t[1], t[2], t[3]
        )
        .unwrap();
    }
}
fn main() {
    assert!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"),
        "requires AVX2 and F16C"
    );
    let args: Vec<_> = env::args_os().collect();
    match args.len() {
        1 => synthetic(),
        4 => screen(
            Path::new(&args[1]),
            Path::new(&args[2]),
            args[3] == "stream",
        ),
        _ => panic!("use scripts/gfa03.sh"),
    }
}
