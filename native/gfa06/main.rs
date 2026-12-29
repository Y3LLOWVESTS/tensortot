#![allow(dead_code)]
#[path = "../gfa03/codec.rs"]
mod codec;
use codec::*;
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};
type Pair = [Vec<u8>; 2];
mod color;
mod record;
mod preview;
use color::*;
use record::{decode,encode as field_record,scalar};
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

#[derive(Default)]
struct Stats {
    bytes: usize,
    forced: usize,
    fallback: usize,
    escapes: usize,
    slopes: usize,
    grids: usize,
}
#[derive(Default)]
struct Relation {
    count: usize,
    same: usize,
    complement: usize,
    difference: usize,
}
impl Relation {
    fn observe(&mut self,q: &Grid,kind: usize) {
        for (i,j) in pairs(kind) {
            for row in q.chunks_exact(32) {
                let (a,b) = (row[i],row[j]);
                self.count+=1;
                self.same+=usize::from(a==b);
                self.complement+=usize::from(a+b==15);
                self.difference+=usize::from(a.abs_diff(b));
            }
        }
    }
}
type Tile = [[u8;144];8];
type Input = [i64;32];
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
pub type UV = [[i64; 2]; 8];
pub fn accumulate(uv: &mut UV, tile: &Tile, j: usize, x: &Input, t: [i64; 8]) {
    let a: i64 = x.iter().sum();
    for r in 0..8 {
        let (s, z) = factors(&tile[r], j);
        uv[r][0] += s * t[r];
        uv[r][1] += z * a;
    }
}
// Independent scalar walk over the packed pairs. Extract high group scale
// bits by division and accumulate both terms one element at a time.
pub fn reference(tile: &Tile, x: &[Input; 8]) -> UV {
    let mut uv = [[0; 2]; 8];
    for (r, row) in tile.iter().enumerate() {
        for (p, packed) in row[16..].chunks_exact(32).enumerate() {
            for (k, &byte) in packed.iter().enumerate() {
                for (side, code) in [byte % 16, byte / 16].into_iter().enumerate() {
                    let j = 2 * p + side;
                    let id = j % 4;
                    let low = row[4 + id];
                    let high = row[8 + id];
                    let ext = row[12 + id];
                    let (s, z) = if j < 4 {
                        (low % 64, high % 64)
                    } else {
                        (ext % 16 + 16 * (low / 64), ext / 16 + 16 * (high / 64))
                    };
                    uv[r][0] += i64::from(s) * i64::from(code) * x[j][k];
                    uv[r][1] += i64::from(z) * x[j][k];
                }
            }
        }
    }
    uv
}

fn grid(tile: &Tile,j: usize) -> Grid {
    std::array::from_fn(|i| inverse(rgb(code(&tile[i/32],j,i%32))))
}

fn inspect(tile: &Tile,x: &[i8],stats: &mut [Stats;4],relation: &mut [Relation;2]) {
    let mut streams: [Vec<u8>;4] = std::array::from_fn(|_| Vec::new());
    for arm in 0..4 {
        for row in tile { streams[arm].extend_from_slice(&row[..16]); }
        stats[arm].forced += 128;
    }
    for j in 0..8 {
        let q = grid(tile,j);
        let part = &x[j*32..][..32];
        let gold = scalar(&q,part);
        relation[0].observe(&q,2);
        relation[1].observe(&q,3);
        let packed = record::raw(&q);
        for arm in 0..4 {
            let f = fit(arm,&q);
            let rec = field_record(f,&q);
            let mut bytes = rec.as_slice();
            let (back,dots) = decode(&mut bytes,part);
            assert!(bytes.is_empty());
            assert_eq!(q,back);
            assert_eq!(dots,gold);
            let st = &mut stats[arm];
            st.grids += 1;
            st.forced += rec.len();
            st.escapes += f.misses;
            st.slopes += usize::from(f.g != 0);
            if rec.len() < packed.len() {
                streams[arm].extend_from_slice(&rec);
            } else {
                st.fallback += 1;
                streams[arm].extend_from_slice(&packed);
            }
        }
    }
    let xx: [Input;8] = std::array::from_fn(|j| std::array::from_fn(|k| i64::from(x[j*32+k])));
    let expected = reference(tile,&xx);
    for (arm,stream) in streams.iter().enumerate() {
        stats[arm].bytes += stream.len();
        let mut data = stream.as_slice();
        let mut back = [[0u8;144];8];
        for row in &mut back { row[..16].copy_from_slice(take(&mut data,16)); }
        let mut uv = [[0i64;2];8];
        for j in 0..8 {
            let (q,dots) = decode(&mut data,&x[j*32..][..32]);
            accumulate(&mut uv,&back,j,&xx[j],dots.map(i64::from));
            for r in 0..8 {
                for k in 0..32 {
                    back[r][16+j/2*32+k] |= q[r*32+k] << (4*(j%2));
                }
            }
        }
        assert!(data.is_empty());
        assert_eq!(&back,tile);
        assert_eq!(uv,expected);
    }
}

fn main() {
    invariants();
    // Force a nonzero rotating field even if all sampled fits prefer flat.
    let fixture: Grid = std::array::from_fn(|i| (6+coord(2,i/32,i%32)) as u8);
    let exact = Fit {kind:2,c:[6;8],g:1,..Fit::default()};
    let signed: [i8;32] = std::array::from_fn(|k| (k as i32*8-128) as i8);
    let rec = field_record(exact,&fixture);
    let mut bytes = rec.as_slice();
    assert_eq!(decode(&mut bytes,&signed),(fixture,scalar(&fixture,&signed)));
    assert!(bytes.is_empty());
    let args: Vec<_> = env::args_os().collect();
    let dir = Path::new(&args[2]);
    let (raw,_) = read_sample(Path::new(&args[1]),dir);
    let x = input();
    let mut stats = [Stats::default(),Stats::default(),Stats::default(),Stats::default()];
    let mut rel = [Relation::default(),Relation::default()];
    let mut first = true;
    for src in &raw {
        for span in src.chunks_exact(8*ROW) {
            for b in 0..BLOCKS {
                let tile: Tile = std::array::from_fn(|r| span[r*ROW+144*b..][..144].try_into().unwrap());
                if first {
                    preview::save(dir,&grid(&tile,0));
                    first = false;
                }
                inspect(&tile,&x[b*256..][..256],&mut stats,&mut rel);
            }
        }
    }
    let total = raw.iter().map(Vec::len).sum::<usize>();
    let mut tsv = File::create(dir.join("summary.tsv")).unwrap();
    writeln!(tsv,"arm\tbytes\tforced_B\tgrids\traw_grids\tforced_escapes\tnonzero_g").unwrap();
    writeln!(tsv,"packed\t{total}\t{total}\t{}\t{}\t0\t0",stats[0].grids,stats[0].grids).unwrap();
    println!("GFA06 | gate + up | {} grids | packed {total} B",stats[0].grids);
    for (name,s) in NAMES.iter().zip(&stats) {
        println!("{name:9} {} B | forced {} B | escapes {} | raw {} | g!=0 {}",
            s.bytes,s.forced,s.escapes,s.fallback,s.slopes);
        writeln!(tsv,"{name}\t{}\t{}\t{}\t{}\t{}\t{}",s.bytes,s.forced,s.grids,s.fallback,s.escapes,s.slopes).unwrap();
    }
    for (label,v) in ["opposite","shuffled"].iter().zip(&rel) {
        println!("{label} | {} pairs | equal {} | sum=15 {} | sum abs diff {}",
            v.count,v.same,v.complement,v.difference);
    }
    let difference = |i: usize| stats[i].bytes as i64 - stats[2].bytes as i64;
    println!("Frustum savings | vs row {:+} B | vs shuffle {:+} B | positive favors frustum", difference(0),difference(3));
    println!("PASS | inverse colors, half turns, field dots, U/V, exact packed bytes | no inference");
}
