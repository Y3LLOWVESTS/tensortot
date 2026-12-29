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
mod kernel;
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
        format!("gate={}\nup={}\nthreads=1\n", hashes[0], hashes[1]),
    )
    .unwrap();
    (raw, us)
}
fn factors(row: &[u8; 144], j: usize) -> (i64, i64) {
    let h = &row[4..16];
    let (s, z) = if j < 4 {
        (h[j] & 63, h[j + 4] & 63)
    } else {
        (
            (h[j + 4] & 15) | ((h[j - 4] >> 6) << 4),
            (h[j + 4] >> 4) | ((h[j] >> 6) << 4),
        )
    };
    (s as i64, z as i64)
}
// Finite binary16 times 2^24, evaluated exactly.
fn scaled(bytes: &[u8]) -> i64 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let exp = (bits >> 10) & 31;
    assert!(exp < 31, "nonfinite header");
    let m = i64::from(bits & 1023);
    let val = if exp == 0 { m } else { (1024 + m) << (exp - 1) };
    if bits >> 15 == 0 {
        val
    } else {
        -val
    }
}

// Only lane zero uses the recorded token pair. Other IDs are fixtures.
// Their embeddings are a proxy for studying change, not a capture of the FFN input.
fn embeddings(model: &Path, dir: &Path) -> Vec<Vec<i8>> {
    let index = fs::read_to_string(dir.join("tensors.tsv")).unwrap();
    let cols: Vec<_> = index
        .lines()
        .find(|l| l.starts_with("token_embd.weight\t"))
        .expect("missing embedding tensor")
        .split('\t')
        .collect();
    assert_eq!(
        (cols[1], cols[2], cols[4]),
        ("Q4_K", "6656x202048", "756467712")
    );
    let start: u64 = cols[3].parse().unwrap();
    let mut f = File::open(model).unwrap();
    let mut data = Vec::with_capacity(WIDTH * 16);
    for id in [
        13796u64, 100, 501, 1024, 3072, 4096, 8192, 17001, 26, 101, 502, 1025, 3073, 4097, 8193,
        17002,
    ] {
        f.seek(SeekFrom::Start(start + id * ROW as u64)).unwrap();
        for _ in 0..BLOCKS {
            let mut b = [0u8; 144];
            f.read_exact(&mut b).unwrap();
            for j in 0..8 {
                let (s, z) = factors(&b, j);
                for k in 0..32 {
                    data.push(scaled(&b) * s * i64::from(code(&b, j, k)) - scaled(&b[2..]) * z);
                }
            }
        }
    }
    let peak = data.iter().map(|v| v.abs() as i128).max().unwrap();
    assert!(peak > 0);
    data.chunks_exact(WIDTH)
        .map(|row| {
            row.iter()
                .map(|&v| {
                    let mag = (i128::from(v.abs()) * 127 + peak / 2) / peak;
                    (mag * i128::from(v.signum())) as i8
                })
                .collect()
        })
        .collect()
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
const N: usize = 8;
const ROWS: usize = 256;
const ARMS: [&str; 5] = ["packed", "shared8", "reuse", "combined", "adaptive"];
type Batch = [Vec<Vec<i8>>; N];

fn batch(rows: Vec<Vec<i8>>) -> Batch {
    assert_eq!(rows.len() % N, 0);
    let mut lanes: Batch = std::array::from_fn(|_| Vec::new());
    for (i, row) in rows.into_iter().enumerate() {
        lanes[i % N].push(row);
    }
    lanes
}
fn trace(path: &Path) -> Batch {
    let stride = (N * WIDTH) as u64;
    let size = fs::metadata(path).expect("GFA07_TRACE").len();
    assert!(
        size % stride == 0 && (2..=64).contains(&(size / stride)),
        "expected 2..64 steps, eight 6656-byte signed vectors per step"
    );
    let data = fs::read(path).unwrap();
    assert_eq!(data.len() as u64, size);
    batch(
        data.chunks_exact(WIDTH)
            .map(|s| s.iter().map(|&b| b as i8).collect())
            .collect(),
    )
}
fn control(mixed: bool) -> Batch {
    let seed = input();
    std::array::from_fn(|l| {
        let mut x = seed.clone();
        x.rotate_left(l * 307);
        x[0] = -128;
        let mut seq = vec![x.clone()];
        for t in 1..9 {
            if mixed && (t == 4 || t == 5) {
                for v in &mut x {
                    *v = !*v;
                }
            } else if mixed {
                for b in 0..BLOCKS {
                    let n = match (b + l + t) % 8 {
                        0 => 256,
                        1 => 9,
                        2 => 8,
                        3 => 1,
                        _ => 0,
                    };
                    for v in &mut x[b * 256..][..n] {
                        *v = !*v;
                    }
                }
            } else if t > 1 {
                let b = (l * 3 + t - 2) % BLOCKS;
                let n = if t == 8 { 9 } else { 8 };
                for v in &mut x[b * 256..][..n] {
                    *v = !*v;
                }
            }
            seq.push(x.clone());
        }
        seq
    })
}
fn median(mut a: [u128; 5]) -> u128 {
    a.sort_unstable();
    a[2]
}
fn compare(label: &str, raw: &Pair, xs: Batch, file: &mut File, manifest: &mut File) {
    let steps = xs[0].len();
    assert!(xs
        .iter()
        .all(|lane| lane.len() == steps && lane.iter().all(|x| x.len() == WIDTH)));
    let bytes: Vec<u8> = (0..steps)
        .flat_map(|t| {
            xs.iter()
                .flat_map(move |lane| lane[t].iter().map(|&v| v as u8))
        })
        .collect();
    writeln!(manifest, "{label}_sha256={}", digest(&bytes)).unwrap();
    let mut counts = [0usize; 4];
    for lane in &xs {
        for (dst, n) in counts.iter_mut().zip(kernel::stats(lane)) {
            *dst += n;
        }
    }
    println!(
        "{label} | {steps} steps | changed {}/{} | keep/delta/full {}/{}/{}",
        counts[0],
        N * (steps - 1) * WIDTH,
        counts[1],
        counts[2],
        counts[3]
    );
    let ops: [fn(&Pair, &Batch, &mut [f32]) -> usize; 5] = [
        kernel::run::<0>,
        kernel::run::<1>,
        kernel::run::<2>,
        kernel::run::<3>,
        kernel::run::<4>,
    ];
    let mut gold = vec![0.; steps * N * ROWS];
    ops[0](raw, &xs, &mut gold);
    let mut y = vec![0.; gold.len()];
    let mut ns = [[0u128; 5]; 5];
    let mut visits = [0usize; 5];
    for id in 0..5 {
        visits[id] = ops[id](raw, &xs, &mut y);
        check(&gold, &y);
    }
    for pass in 0..5 {
        for offset in 0..5 {
            let id = (pass + offset) % 5;
            y.fill(f32::NAN);
            let start = Instant::now();
            let n = ops[id](black_box(raw), black_box(&xs), black_box(&mut y));
            ns[id][pass] = start.elapsed().as_nanos().max(1);
            assert_eq!(n, visits[id]);
            check(&gold, &y);
            writeln!(
                file,
                "{label}\t{steps}\t{}\t{pass}\t{}\t{}\t{}\t{}",
                ARMS[id],
                ns[id][pass],
                n,
                n * 144,
                [0, 0, kernel::CACHE, kernel::CACHE * N, kernel::CACHE * N][id]
            )
            .unwrap();
        }
    }
    let ratio = |a: usize, b: usize| median(std::array::from_fn(|p| ns[a][p] * 1000 / ns[b][p]));
    for id in 0..5 {
        let p = ratio(0, id);
        let s = ratio(1, id);
        println!(
            "  {:9} {:6} us | {}.{:03}x packed | {}.{:03}x shared8 | {} block visits",
            ARMS[id],
            median(ns[id]) / 1000,
            p / 1000,
            p % 1000,
            s / 1000,
            s % 1000,
            visits[id]
        );
    }
    println!("  PASS | {} bitwise scores per arm", gold.len());
}
fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
    let args: Vec<_> = env::args_os().collect();
    let (model, dir) = (Path::new(&args[1]), Path::new(&args[2]));
    let (raw, _) = read_sample(model, dir);
    let mut f = File::create(dir.join("times.tsv")).unwrap();
    let mut manifest = fs::OpenOptions::new()
        .append(true)
        .open(dir.join("manifest.txt"))
        .unwrap();
    writeln!(
        f,
        "source\tsteps\tarm\tpass\ttotal_ns\tblock_visits\tblock_equivalent_B\tpeak_slot_B"
    )
    .unwrap();
    println!("GFA07 | 8 lanes | 128 gate + 128 up | resident | combined slots {} B | cold start included",kernel::CACHE*N);
    if let Some(path) = env::var_os("GFA07_TRACE") {
        compare(
            "external_i8",
            &raw,
            trace(Path::new(&path)),
            &mut f,
            &mut manifest,
        );
    } else {
        println!("Embedding proxy uses fixed token IDs, no captured FFN activations");
        compare(
            "embedding_proxy",
            &raw,
            batch(embeddings(model, dir)),
            &mut f,
            &mut manifest,
        );
    }
    compare(
        "synthetic_sparse",
        &raw,
        control(false),
        &mut f,
        &mut manifest,
    );
    compare(
        "synthetic_mixed",
        &raw,
        control(true),
        &mut f,
        &mut manifest,
    );
    println!("PASS | logical block visits only | no inference");
}
