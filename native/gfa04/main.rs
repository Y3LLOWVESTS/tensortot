#![allow(dead_code)]
#[path = "../gfa03/codec.rs"]
mod codec;
use codec::*;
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
#[path = "../gfa03/adapter.rs"]
mod adapter;
mod field;
mod hybrid;
use field::Bank;

const LABELS: [&str; 4] = ["packed", "shared3", "simd3", "prebuilt"];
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
            "gate={}\nup={}\nthreads=1\n",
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

fn apply<const AUDIT: bool>(case: &Case, x: &[i8], bank: &Bank, out: &mut [f32]) {
    let count = case.raw[0].len() / ROW;
    assert_eq!(out.len(), 2 * count);
    for (i, rows) in out.chunks_exact_mut(count).enumerate() {
        hybrid::apply::<AUDIT>(x, bank, &case.three[i], &case.raw[i], rows);
    }
}
fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
    let args: Vec<_> = env::args_os().collect();
    let dir = Path::new(&args[2]);
    let (raw, _) = read_sample(Path::new(&args[1]), dir);
    let (case, prep, escapes) = build(raw);
    let x = input();
    let bank = Bank::new(&x);
    let gold = case.verify(&x);
    let mut y = vec![0.; gold.len()];
    apply::<true>(&case, &x, &bank, &mut y);
    check(&gold, &y);
    let mut times = [[0u128; PASSES]; 4];
    let mut banks = [0u128; PASSES];
    for pass in 0..PASSES {
        let t = Instant::now();
        for _ in 0..REPS {
            black_box(Bank::new(black_box(&x)));
        }
        banks[pass] = t.elapsed().as_nanos() / REPS as u128;
        for id in [0, 1, 3, 2].map(|v| (v + pass) % 4) {
            let t = Instant::now();
            for _ in 0..REPS {
                let c = black_box(&case);
                let input = black_box(&x);
                let out = black_box(&mut y);
                match id {
                    0 => adapter::run(input, &c.raw, out),
                    1 => c.run::<false>(3, input, out),
                    2 => apply::<false>(c, input, &Bank::new(input), out),
                    _ => apply::<false>(c, input, black_box(&bank), out),
                }
                black_box(&y);
            }
            times[id][pass] = t.elapsed().as_nanos() / REPS as u128;
            check(&gold, &y);
        }
    }
    let packed = case.raw.iter().map(Vec::len).sum::<usize>();
    let coded = case.three.iter().map(Vec::len).sum::<usize>();
    println!("GFA04 | resident | 128 gate + 128 up | one signed input");
    println!("Encode {} us outside timer | {escapes} escapes | bank {} ns | prebuilt excludes bank", prep[1], median(banks));
    report_times(dir, "times.tsv", times, [packed, coded, coded, coded]);
    println!("PASS | exact codes, headers, integer dots and 256 bitwise scores | no inference");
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
