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
        format!(
            "gate={}\nup={}\nthreads=1\n",
            hashes[0], hashes[1]
        ),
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

// The IDs are the two consecutive output tokens in the recorded CPU response.
// Their embeddings are a proxy for studying change, not a capture of the FFN input.
fn embeddings(model: &Path, dir: &Path) -> Vec<Vec<i8>> {
    let index = fs::read_to_string(dir.join("tensors.tsv")).unwrap();
    let cols: Vec<_> = index.lines().find(|l| l.starts_with("token_embd.weight\t"))
        .expect("missing embedding tensor").split('\t').collect();
    assert_eq!((cols[1],cols[2],cols[4]), ("Q4_K","6656x202048","756467712"));
    let start: u64 = cols[3].parse().unwrap();
    let mut f = File::open(model).unwrap();
    let mut data = Vec::with_capacity(WIDTH*2);
    for id in [13796u64,26] {
        f.seek(SeekFrom::Start(start + id * ROW as u64)).unwrap();
        for _ in 0..BLOCKS {
            let mut b = [0u8;144];
            f.read_exact(&mut b).unwrap();
            for j in 0..8 {
                let (s,z) = factors(&b,j);
                for k in 0..32 {
                    data.push(scaled(&b)*s*i64::from(code(&b,j,k)) - scaled(&b[2..])*z);
                }
            }
        }
    }
    let peak = data.iter().map(|v| v.abs() as i128).max().unwrap();
    assert!(peak > 0);
    data.chunks_exact(WIDTH).map(|row| row.iter().map(|&v| {
        let mag = (i128::from(v.abs())*127 + peak/2)/peak;
        (mag * i128::from(v.signum())) as i8
    }).collect()).collect()
}

fn trace(file: &Path) -> Vec<Vec<i8>> {
    let bytes = fs::metadata(file).expect("GFA_TRACE path").len();
    assert!((2*WIDTH as u64..=64*WIDTH as u64).contains(&bytes) && bytes % WIDTH as u64 == 0,
        "GFA_TRACE requires 2..64 raw signed-byte rows of 6656 values");
    let raw = fs::read(file).unwrap();
    assert_eq!(raw.len() as u64, bytes);
    raw.chunks_exact(WIDTH).map(|s| s.iter().map(|&v| v as i8).collect()).collect()
}
fn controls() -> Vec<Vec<i8>> {
    let mut x = input();
    x[0] = -128;
    let mut list = vec![x.clone(), x.clone()];
    for step in 0..6 {
        let start = step * 256;
        for k in 0..8 {
            x[start+k] = !x[start+k];
        }
        list.push(x.clone());
    }
    // Exactly nine changes trigger the vector rebuild branch.
    for k in 0..9 { x[k] = !x[k]; }
    list.push(x);
    list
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
const PASSES: usize = 4;
fn median(mut a: [u128; PASSES]) -> u128 {
    a.sort_unstable();
    (a[1] + a[2]) / 2
}
fn compare(label: &str, raw: &Pair, xs: &[Vec<i8>], report: &mut File, manifest: &mut File) {
    let bytes: Vec<u8> = xs.iter().flatten().map(|&x| x as u8).collect();
    writeln!(manifest, "{label}_sha256={}", digest(&bytes)).unwrap();
    let [changed, kept, delta, rebuilt] = kernel::stats(xs);
    let mut gold = vec![0.; xs.len()*256];
    let mut trial = vec![0.; gold.len()];
    kernel::replay::<false>(raw, xs, &mut gold);
    kernel::replay::<true>(raw, xs, &mut trial);
    check(&gold, &trial);
    let mut times = [[0u128; PASSES]; 2];
    for p in 0..PASSES {
        for arm in [p%2, 1-p%2] {
            let t = Instant::now();
            if arm == 0 {
                kernel::replay::<false>(black_box(raw), black_box(xs), &mut trial);
            } else {
                kernel::replay::<true>(black_box(raw), black_box(xs), &mut trial);
            }
            times[arm][p] = t.elapsed().as_nanos();
            check(&gold,&trial);
            writeln!(report, "{label}\t{}\t{changed}\t{kept}\t{delta}\t{rebuilt}\t{p}\t{arm}\t{}",
                xs.len(), times[arm][p]).unwrap();
        }
    }
    let ratio = median(std::array::from_fn(|p| times[0][p]*1000/times[1][p]));
    let total = WIDTH*(xs.len()-1);
    println!("{label} | {} steps | changed {changed}/{total} | blocks kept/delta/rebuilt {kept}/{delta}/{rebuilt}",
        xs.len());
    println!("  packed {} us | reuse {} us | {}.{:03}x | {} scores PASS",
        median(times[0])/1000,median(times[1])/1000,ratio/1000,ratio%1000,gold.len());
}
fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
    let args: Vec<_> = env::args_os().collect();
    let (model, dir) = (Path::new(&args[1]),Path::new(&args[2]));
    let (raw,_) = read_sample(model,dir);
    let mut report = File::create(dir.join("times.tsv")).unwrap();
    writeln!(report,"source\tsteps\tchanged\tkept\tdelta\trebuilt\tpass\tarm_0packed_1reuse\ttotal_ns").unwrap();
    let mut manifest = fs::OpenOptions::new().append(true).open(dir.join("manifest.txt")).unwrap();
    println!("GFA05 | temporal reuse | cache {} B | cold first step included",kernel::CACHE);
    if let Some(file) = env::var_os("GFA_TRACE") {
        compare("external_i8", &raw, &trace(Path::new(&file)), &mut report, &mut manifest);
    } else {
        println!("No trace | token embeddings 13796 -> 26 are a proxy, not FFN activations");
        compare("embedding_proxy",&raw,&embeddings(model,dir),&mut report,&mut manifest);
    }
    compare("synthetic_control",&raw,&controls(),&mut report,&mut manifest);
    println!("PASS | bitwise sampled gate/up | no inference");
}
