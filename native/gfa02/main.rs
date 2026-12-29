mod format {
    pub type Tile = [[u8; 144]; 8];
}
mod plane {
    pub type Grid = [i64; 256];
    pub type Input = [i64; 32];
}
#[allow(dead_code)]
#[path = "../gfa01/q4k.rs"]
mod q4k;
use format::Tile;
use plane::*;
const COUNT: usize = 416;
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
};
const NAME: &str = "blk.0.ffn_up.weight";
fn sample(model: &Path, dir: &Path) -> (Vec<Tile>, [u8; 32], String) {
    let inventory = fs::read_to_string(dir.join("tensors.tsv")).unwrap();
    let p: Vec<_> = inventory
        .lines()
        .find(|s| s.split('\t').next() == Some(NAME))
        .expect("missing up projection")
        .split('\t')
        .collect();
    assert_eq!((&p[1..3], p[4]), (&["Q4_K", "6656x19968"][..], "74760192"));
    let start = p[3].parse::<u64>().unwrap();
    let mut file = File::open(model).unwrap();
    let before = file.metadata().unwrap();
    assert_eq!(before.len(), 15686273440);
    assert!(start <= before.len() - 74760192);
    let mut tiles = Vec::new();
    let mut sha = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("requires shasum");
    let mut data = vec![0u8; 8 * 26 * 144];
    for i in 0..16 {
        let offset = start + (i * 2496 / 16) * data.len() as u64;
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.read_exact(&mut data).unwrap();
        sha.stdin.as_mut().unwrap().write_all(&data).unwrap();
        for b in 0..26 {
            tiles.push(std::array::from_fn(|r| {
                let j = (r * 26 + b) * 144;
                data[j..j + 144].try_into().unwrap()
            }));
        }
    }
    let after = file.metadata().unwrap();
    assert_eq!(before.modified().unwrap(), after.modified().unwrap());
    assert_eq!(before.len(), after.len());
    let result = sha.wait_with_output().unwrap();
    assert!(result.status.success());
    let hash = std::str::from_utf8(&result.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    assert_eq!(
        hash, "ef7e4d12f2c0a4a0cce45b29ce7360c9d1cf50304ba289cfc861a5e2dd3e2ce6",
        "unexpected GFA01 sample SHA-256"
    );
    (
        tiles,
        std::array::from_fn(|i| u8::from_str_radix(&hash[2 * i..2 * i + 2], 16).unwrap()),
        hash,
    )
}
type Order = [usize; 32];
#[derive(Clone, Copy, PartialEq)]
enum Method {
    Center,
    Ramp,
    Pair,
}
use Method::*;
struct Bits {
    data: Vec<u8>,
    pos: usize,
}
impl Bits {
    fn new() -> Self {
        Self {
            data: vec![],
            pos: 0,
        }
    }
    fn put(&mut self, v: i64, n: usize) {
        assert!((0..1 << n).contains(&v));
        for i in 0..n {
            if self.pos % 8 == 0 {
                self.data.push(0)
            }
            self.data[self.pos / 8] |= (((v >> i) & 1) as u8) << (self.pos % 8);
            self.pos += 1;
        }
    }
    fn get(&mut self, n: usize) -> i64 {
        let mut v = 0;
        for i in 0..n {
            v |= i64::from((self.data[self.pos / 8] >> (self.pos % 8)) & 1) << i;
            self.pos += 1;
        }
        v
    }
}
// One shared slope per 8-row field, one intercept per row. For each
// candidate maximize the number of values within +/-3 of the prediction.
fn ramp(k: usize, n: usize) -> i64 {
    (4 * k / n) as i64 - 1
}
fn encode(b: &mut Bits, y: &Grid, n: usize, width: usize, flat: bool) {
    let mut best = None;
    for slope in -1i64..=1 {
        if flat && slope != 0 {
            continue;
        }
        let mut intercept = [0i64; 8];
        let mut escapes = 0;
        for r in 0..8 {
            let mut hist = [0i32; 40];
            for k in 0..n {
                let v = y[r * 32 + k] - slope * ramp(k, n);
                hist[(v + 4) as usize] += 1;
            }
            let mut hits: i32 = hist[1..8].iter().sum();
            let mut peak = hits;
            for a in 1..1usize << width {
                hits += hist[a + 7] - hist[a];
                if hits > peak {
                    peak = hits;
                    intercept[r] = a as i64;
                }
            }
            escapes += n - peak as usize;
        }
        let key = (escapes, slope.abs(), slope, intercept);
        best = Some(best.map_or(key, |old| std::cmp::min(old, key)));
    }
    let (_, _, slope, intercept) = best.unwrap();
    if !flat {
        b.put(slope + 1, 2);
    }
    for r in 0..8 {
        b.put(intercept[r], width);
        for k in 0..n {
            let v = y[r * 32 + k];
            let e = v - intercept[r] - slope * ramp(k, n);
            if e.abs() <= 3 {
                b.put(e + 3, 3)
            } else {
                b.put(7, 3);
                b.put(v, width);
            }
        }
    }
}
// Decode residuals into moment contributions. The returned grid is used
// only for the independent reconstruction check.
fn decode(
    b: &mut Bits,
    x: &Input,
    n: usize,
    width: usize,
    flat: bool,
    bias: i64,
) -> (Grid, [i64; 8], usize, bool) {
    let slope = if flat { 0 } else { b.get(2) - 1 };
    assert!(slope <= 1);
    let a: i64 = x[..n].iter().sum();
    let h: i64 = (0..n).map(|k| ramp(k, n) * x[k]).sum();
    let mut grid = [0; 256];
    let mut dot = [0; 8];
    let mut escapes = 0;
    for r in 0..8 {
        let base = b.get(width) - bias;
        dot[r] = base * a + slope * h;
        for k in 0..n {
            let pred = base + slope * ramp(k, n);
            let code = b.get(3);
            let e = if code == 7 {
                escapes += 1;
                b.get(width) - bias - pred
            } else {
                code - 3
            };
            grid[r * 32 + k] = pred + e;
            dot[r] += e * x[k];
        }
    }
    (grid, dot, escapes, slope != 0)
}
#[derive(Default)]
struct Stats {
    bytes: usize,
    forced: usize,
    raw: usize,
    esc: usize,
    slopes: usize,
}
fn group(q: &Grid, x: &Input, p: &Order, m: Method, s: &mut Stats) -> [i64; 8] {
    let mut b = Bits::new();
    let mut l = [0; 256];
    let mut d = [0; 256];
    let mut a = [0; 32];
    let mut z = [0; 32];
    let pair = m == Pair;
    let n = if pair { 16 } else { 32 };
    let w = if pair { 5 } else { 4 };
    for k in 0..n {
        let i = p[k];
        let j = p[(k + 16) % 32];
        a[k] = if pair { x[i] + x[j] } else { x[i] };
        z[k] = x[i] - x[j];
        for r in 0..8 {
            let u = q[r * 32 + i];
            let v = q[r * 32 + j];
            l[r * 32 + k] = if pair { u + v } else { u };
            d[r * 32 + k] = u - v + 15;
        }
    }
    encode(&mut b, &l, n, w, m == Center);
    if pair {
        encode(&mut b, &d, n, w, false);
    }
    let end = b.pos;
    b.pos = 0;
    let (left, mut t, e, h) = decode(&mut b, &a, n, w, m == Center, 0);
    s.esc += e;
    s.slopes += h as usize;
    let mut back = [0; 256];
    if pair {
        let (right, other, e, h) = decode(&mut b, &z, n, w, false, 15);
        s.esc += e;
        s.slopes += h as usize;
        for r in 0..8 {
            let sum = t[r] + other[r];
            assert_eq!(sum % 2, 0);
            t[r] = sum / 2;
            for k in 0..16 {
                let i = r * 32 + k;
                let (u, v) = (left[i], right[i]);
                assert_eq!((u + v) % 2, 0);
                back[r * 32 + p[k]] = (u + v) / 2;
                back[r * 32 + p[k + 16]] = (u - v) / 2;
            }
        }
    } else {
        for r in 0..8 {
            for k in 0..32 {
                back[32 * r + p[k]] = left[32 * r + k];
            }
        }
    }
    assert_eq!(b.pos, end);
    assert_eq!(&back, q);
    for r in 0..8 {
        assert_eq!(t[r], (0..32).map(|k| q[r * 32 + k] * x[k]).sum::<i64>());
    }
    let size = b.data.len();
    s.forced += size;
    s.bytes += size.min(128);
    s.raw += usize::from(size >= 128);
    t
}
fn identity() -> Order {
    std::array::from_fn(|k| k)
}
fn shuffle() -> Order {
    let mut p = identity();
    let mut state = 0x724588121903531au64;
    for k in (1..32).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        p.swap(k, state as usize % (k + 1));
    }
    p
}
fn learned(train: &[Tile]) -> Vec<Order> {
    (0..208)
        .map(|g| {
            let mut mean = [0i64; 32];
            for tile in train.iter().skip(g / 8).step_by(26) {
                let q = q4k::grid(tile, g % 8);
                for (i, &v) in q.iter().enumerate() {
                    mean[i % 32] += v;
                }
            }
            let mut p = identity();
            p.sort_by_key(|&k| (mean[k], k));
            p
        })
        .collect()
}
fn check() {
    q4k::check();
    let x = q4k::fixture()[0][0];
    for p in [identity(), shuffle()] {
        for m in [Center, Ramp, Pair] {
            for q in [
                [0; 256],
                [15; 256],
                std::array::from_fn(|i| (i * 7 % 16) as i64),
                std::array::from_fn(|i| 4 + ramp(i % 32, 32)),
            ] {
                group(&q, &x, &p, m, &mut Stats::default());
            }
        }
    }
    println!("GFA02 PASS | bounds, ramps, signed moments, pair parity and inverse order");
}
fn screen(model: &Path, dir: &Path) {
    let (tiles, _, hash) = sample(model, dir);
    assert_eq!(tiles.len(), COUNT);
    let (train, test) = tiles.split_at(COUNT / 2);
    let fitted = learned(train);
    let adjacent = std::array::from_fn(|k| 2 * (k % 16) + k / 16);
    let stride = std::array::from_fn(|k| (7 * k + 3) % 32);
    let vectors = q4k::fixture();
    let raw = test.len() * 1152;
    let mut out = File::create(dir.join("summary.tsv")).unwrap();
    writeln!(out,"method\tsource_B\tmap_B\tmetadata_B\theader_B\tforced_codes_B\tselected_codes_B\ttotal_B\traw_groups\tescapes\tsloped_fields").unwrap();
    fs::write(dir.join("manifest.txt"),format!("GFA02 v1 sample_sha256={hash} train_spans=0..7 evaluation_spans=8..15 seed=724588121903531a\n")).unwrap();
    println!("GFA02 | {NAME} | 64 fit rows, 64 evaluation rows | raw {raw} B");
    let mut best = ("packed", raw);
    for (label, m, fixed) in [
        ("center", Center, Some(identity())),
        ("natural", Ramp, Some(identity())),
        ("stride", Ramp, Some(stride)),
        ("shuffle", Ramp, Some(shuffle())),
        ("learned", Ramp, None),
        ("opposite", Pair, Some(identity())),
        ("adjacent", Pair, Some(adjacent)),
        ("randomPair", Pair, Some(shuffle())),
        ("learnPair", Pair, None),
    ] {
        let maps = if let Some(p) = fixed {
            vec![p; 208]
        } else {
            fitted.clone()
        };
        for mut p in maps.iter().copied() {
            p.sort_unstable();
            assert_eq!(p, identity());
        }
        let mut s = Stats::default();
        for (i, tile) in test.iter().enumerate() {
            let x = &vectors[i % 26];
            let mut uv = [[0; 2]; 8];
            for j in 0..8 {
                let q = q4k::grid(tile, j);
                let t = group(&q, &x[j], &maps[i % 26 * 8 + j], m, &mut s);
                q4k::accumulate(&mut uv, tile, j, &x[j], t);
            }
            assert_eq!(uv, q4k::reference(tile, x));
        }
        // Sequential stream, one fallback bit per grid; byte-aligned records.
        let map = if fixed.is_none() { 208 * 32 } else { 0 };
        let meta = 128 + test.len();
        let headers = 128 * test.len();
        let total = map + meta + headers + s.bytes;
        writeln!(
            out,
            "{label}\t{raw}\t{map}\t{meta}\t{headers}\t{}\t{}\t{total}\t{}\t{}\t{}",
            s.forced, s.bytes, s.raw, s.esc, s.slopes
        )
        .unwrap();
        println!(
            "{label:10} {total} B | raw {}/1664 | escapes {}",
            s.raw, s.esc
        );
        if total < best.1 {
            best = (label, total);
        }
    }
    println!(
        "Exact codes, dots and U/V PASS | best {} {} B | 10% storage gate {} | no timing",
        best.0,
        best.1,
        if best.1 * 10 <= raw * 9 {
            "PASS"
        } else {
            "STOP"
        }
    );
}
fn main() {
    let args: Vec<_> = env::args_os().collect();
    match args.len() {
        1 => check(),
        3 => screen(Path::new(&args[1]), Path::new(&args[2])),
        _ => panic!("use scripts/gfa02.sh"),
    }
}
