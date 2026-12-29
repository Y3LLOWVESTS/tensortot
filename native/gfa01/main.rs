mod format;
mod plane;
mod q4k;
use format::{Sample, Tile, COUNT, INDEX};
use plane::*;
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    process::{Command, Stdio},
};
const NAME: &str = "blk.0.ffn_up.weight";
const RAW: usize = COUNT * 1152;
fn fingerprint(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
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
fn direct(q: &Grid, x: &Input) -> [i64; 8] {
    std::array::from_fn(|r| (0..32).map(|k| q[32 * r + k] * x[k]).sum())
}
fn record(q: &Grid, x: &Input, f: &Field) -> (Vec<u8>, usize, [i64; 8]) {
    let (bytes, k) = format::encode(f, q);
    let mut src = bytes.as_slice();
    let (field, errors) = format::decode(&mut src);
    assert!(src.is_empty());
    assert_eq!(&field, f);
    assert_eq!(errors.len(), k);
    assert_eq!(&format::recover(&field, &errors), q);
    let t = field.dot(x, &errors);
    assert_eq!(t, direct(q, x));
    (bytes, k, t)
}
fn check() {
    q4k::check();
    assert_eq!(
        explain(&std::array::from_fn(|i| (i % 32) as i64)),
        Some(1 << 24)
    );
    let mut f = Field::new(Family::Plane);
    f.a = 2;
    f.b = 1;
    f.g = 2;
    let mut x = [0; 32];
    x[..5].copy_from_slice(&[1, 2, 3, 4, 5]);
    assert_eq!(f.dot(&x, &[])[..4], [110, 125, 140, 155]);
    assert_eq!(f.dot(&x, &[(67, -2)])[..4], [110, 125, 132, 155]);
    x[..5].copy_from_slice(&[-2, -1, 0, 1, 2]);
    assert_eq!(f.dot(&x, &[]), [20; 8]);
    let mut sample = Sample::new(Family::Plane, &[0; 32]);
    let mut tiles = Vec::new();
    let x = q4k::fixture()[0];
    for id in 0..COUNT {
        let mut tile = [[0u8; 144]; 8];
        for (r, row) in tile.iter_mut().enumerate() {
            row[0..4].copy_from_slice(&[0, 60, 0, 56]);
            for k in 4..16 {
                row[k] = (k * 19 + r) as u8;
            }
            for k in 16..144 {
                row[k] = if id % 2 == 0 && k >= 48 {
                    ((k * 71 + r * 17) % 256) as u8
                } else {
                    0x11 * (r as u8 + 1)
                };
            }
        }
        let mut groups = Vec::new();
        let mut uv = [[0; 2]; 8];
        for j in 0..8 {
            let q = q4k::grid(&tile, j);
            let (v, k, t) = record(&q, &x[j], &fit(&q, Family::Plane));
            q4k::accumulate(&mut uv, &tile, j, &x[j], t);
            groups.push(if v.len() < 129 {
                (v, 7, k)
            } else {
                (format::raw(&q), 0, 0)
            });
        }
        assert_eq!(uv, q4k::reference(&tile, &x));
        if id == 0 {
            groups = vec![(vec![0; 129], 0, 0); 8];
        }
        sample.add(id, &tile, &groups);
        tiles.push(tile);
    }
    assert!(sample.raw_groups > 8 && sample.fields > 0);
    sample.verify(&tiles);
    for n in [0, 1, 30, 31, 256] {
        let q = std::array::from_fn(|i| i64::from(i < n));
        for kind in FAMILIES {
            let (_, k, _) = record(&q, &x[0], &Field::new(kind));
            assert_eq!(k, n);
        }
    }
    println!("GFA01 check PASS | 110 125 140 155 | correction, signed input, Q4_K, sparse, bitmap, mixed and raw");
}
// Mean fraction of within-group variance explained by the two slopes.
// Binary long division avoids multiplying large dyadic energies by 2^24.
fn explain(q: &Grid) -> Option<u64> {
    let (u, v, s) = moments(q);
    if s == 0 {
        return None;
    }
    let mut n = u * u * 341 + v * v * 21;
    let d = s * 21 * 341;
    assert!(n <= d);
    let mut z = (n / d) as u64;
    n %= d;
    for _ in 0..24 {
        n *= 2;
        z = 2 * z + (n / d) as u64;
        n %= d;
    }
    Some(z)
}
fn screen(model: &Path, dir: &Path) {
    let (tiles, digest, hash) = sample(model, dir);
    assert_eq!(tiles.len(), COUNT);
    let vectors = q4k::fixture();
    let mut report = File::create(dir.join("summary.tsv")).unwrap();
    writeln!(report,"variant\tsource_B\theader_B\tfield_B\tresidual_B\traw_B\tindex_B\ttotal_B\tforced_group_B\tK10\tK50\tK90\thorizontal_groups\tvertical_groups\traw_groups\tfield_corrections\tgroups\texact").unwrap();
    writeln!(
        report,
        "C0\t{RAW}\t0\t0\t0\t{RAW}\t0\t{RAW}\tNA\tNA\tNA\tNA\tNA\tNA\t3328\t0\t3328\tYES"
    )
    .unwrap();
    let mut manifest = File::create(dir.join("manifest.txt")).unwrap();
    writeln!(
        manifest,
        "recipe=GFA01LE1 tensor={NAME} tile=8x256 sample_sha256={hash} seed=724588121903531a"
    )
    .unwrap();
    println!("GFA01 | {NAME} | 16 spans, 416 tiles, 3328 groups | C0 {RAW} B");
    let mut energy = [(0u64, 0u64); 2];
    let mut winner = ("C0", RAW);
    let mut best_forced = ("", usize::MAX);
    for kind in FAMILIES {
        let mut artifact = Sample::new(kind, &digest);
        let mut counts = Vec::new();
        let (mut horiz, mut vert, mut forced) = (0, 0, 0);
        for (id, tile) in tiles.iter().enumerate() {
            let inputs = &vectors[id % 26];
            let mut groups = Vec::new();
            let mut uv = [[0; 2]; 8];
            for j in 0..8 {
                let q = q4k::grid(tile, j);
                if kind == Family::Constant {
                    for (idx, data) in [q, q4k::effective(tile, j, &q)].iter().enumerate() {
                        if let Some(v) = explain(data) {
                            energy[idx].0 += v;
                            energy[idx].1 += 1;
                        }
                    }
                }
                let f = fit(&q, kind);
                let (bytes, k, t) = record(&q, &inputs[j], &f);
                q4k::accumulate(&mut uv, tile, j, &inputs[j], t);
                counts.push(k);
                horiz += usize::from(f.g != 0);
                vert += usize::from(f.b != 0);
                forced += bytes.len();
                groups.push(if bytes.len() < 129 {
                    (bytes, 1 + kind.params(), k)
                } else {
                    (format::raw(&q), 0, 0)
                });
            }
            assert_eq!(
                uv,
                q4k::reference(tile, inputs),
                "{} tile {}",
                kind.name(),
                id
            );
            artifact.add(id, tile, &groups);
        }
        artifact.verify(&tiles);
        counts.sort_unstable();
        let pct = |p: usize| counts[p * (counts.len() - 1) / 100];
        let name = kind.name();
        let total = artifact.bytes.len();
        let fallback = artifact.raw_groups;
        let h = artifact.headers;
        let fields = artifact.fields;
        let e = artifact.residual;
        let raw = artifact.raw;
        let corrected = artifact.corrected;
        writeln!(report,"{name}\t{RAW}\t{h}\t{fields}\t{e}\t{raw}\t{INDEX}\t{total}\t{forced}\t{}\t{}\t{}\t{horiz}\t{vert}\t{fallback}\t{corrected}\t3328\tYES",pct(10),pct(50),pct(90)).unwrap();
        let tenth = fallback * 1000 / 3328;
        println!("{name:6} {total:6} B | corrections/256 p10/50/90 {}/{}/{} | raw {}.{}% | horizontal {horiz}/3328",pct(10),pct(50),pct(90),tenth/10,tenth%10);
        if total < winner.1 {
            winner = (name, total);
        }
        if forced < best_forced.1 {
            best_forced = (name, forced);
        }
    }
    for (name, (v, n)) in ["code", "effective"].into_iter().zip(energy) {
        let ppm = if n == 0 {
            "NA".to_owned()
        } else {
            ((v * 1000000 / n) >> 24).to_string()
        };
        writeln!(
            manifest,
            "{name}_mean_plane_r2_ppm={ppm} varying_groups={n}"
        )
        .unwrap();
        println!("{name} mean plane R² {ppm} ppm ({n} varying groups)");
    }
    println!("PASS | all field dots, U/V and packed bytes | lowest total {} {} B | smallest forced group stream {} {} B vs 425984 B codes",winner.0,winner.1,best_forced.0,best_forced.1);
    println!(
        "10% storage gate {} | speed and tokens unmeasured",
        if winner.1 * 10 <= RAW * 9 {
            "PASS: confirm on held-out data"
        } else {
            "STOP: keep packed baseline"
        }
    );
}
fn main() {
    let args: Vec<_> = env::args_os().collect();
    match args.len() {
        1 => check(),
        3 => screen(Path::new(&args[1]), Path::new(&args[2])),
        _ => panic!("use bash scripts/gfa01.sh check|screen"),
    }
}
