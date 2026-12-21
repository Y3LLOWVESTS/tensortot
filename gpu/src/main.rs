use std::{fs, time::Instant};
const B: usize = 20736;
const N: usize = 2721 + 3 * B;
const STEPS: [(&str, u64); 5] = [
    ("prep", 9),
    ("gateup", 24),
    ("repack", 24),
    ("outputrow", 9),
    ("audit", 648),
];
trait Runner {
    fn run(&self, input: &[u32], audit: bool) -> (Vec<u32>, f64);
}
#[cfg(target_os = "macos")]
mod apple;
mod portable;
fn coeff(w: &[u32], i: usize, j: usize) -> i32 {
    ((w[i * 5 + j % 16 / 4] >> (8 * (j % 4) + 4 * (j / 16))) & 15) as i32 - 8
}
fn layout(w: &[u32], mode: usize) -> Vec<u32> {
    if mode == 0 {
        return (0..B * 32)
            .map(|k| {
                (coeff(w, k / 32, k % 32) as f32 * f32::from_bits(w[k / 32 * 5 + 4])).to_bits()
            })
            .collect();
    }
    if mode == 1 {
        return w.to_vec();
    }
    let mut t = vec![0; w.len()];
    for (base, n, rows) in [(0, 9, 1536), (13824, 24, 288)] {
        for r in 0..rows {
            for j in 0..n {
                for k in 0..5 {
                    t[(base + r / 32 * 32 * n + j * 32) * 5 + k * 32 + r % 32] =
                        w[(base + r * n + j) * 5 + k]
                }
            }
        }
    }
    t
}
fn audit(w: &[u32], s: &[u32], refv: &[u32], mode: usize) -> (f64, f64, usize, usize) {
    let f = f32::from_bits;
    let mut peak = 0f64;
    let mut sq = 0.;
    let mut digits = 0;
    let mut scales = 0;
    for i in 576..1632 {
        let d = f(s[i]) as f64 - f(refv[i]) as f64;
        assert!(d.is_finite());
        peak = peak.max(d.abs());
        sq += d * d;
    }
    if mode > 0 {
        for b in 0..33 {
            let off = 1632 + b * 25;
            assert!(f(s[2688 + b]).is_finite());
            scales += usize::from(s[2688 + b] != refv[off]);
            for j in 0..32 {
                for k in 0..3 {
                    let a = (s[1632 + 32 * b + j] >> (8 * k)) as u8;
                    let z = (refv[off + 1 + 8 * k + j / 4] >> (8 * (j % 4))) as u8;
                    digits += usize::from(a != z);
                }
            }
        }
        for i in 0..B {
            let b = if i < 13824 {
                i % 9
            } else {
                9 + (i - 13824) % 24
            };
            for k in 0..3 {
                let mut v = 0;
                for j in 0..32 {
                    v += coeff(w, i, j) * ((s[1632 + 32 * b + j] >> (k * 8)) as i8 as i32);
                }
                assert_eq!(v, s[2721 + 3 * i + k] as i32, "integer block {i} plane {k}");
            }
        }
    }
    (peak, sq, digits, scales)
}
fn median(a: &mut [f64]) -> f64 {
    a.sort_by(f64::total_cmp);
    let n = a.len();
    (a[n / 2] + a[(n - 1) / 2]) * 0.5
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let api = args[1].as_str();
    if api == "devices" {
        portable::list();
        return;
    }
    let data = fs::read(&args[2]).unwrap();
    assert_eq!(&data[..8], b"TTG01LE1");
    let a: Vec<_> = data[8..]
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let (w, z) = a.split_at(B * 5);
    let (samples, t) = z.split_at(16 * 2457);
    assert_eq!(t.len(), 16);
    let cases: Vec<_> = samples.chunks_exact(2457).collect();
    let mut cpu: Vec<_> = t[8..].iter().map(|v| *v as f64 / 1000.).collect();
    let base = median(&mut cpu);
    println!(
        "Intel Relay capture | confirmation median {base:.2} us | 8 development + 8 confirmation"
    );
    if api == "cpu" {
        return;
    }
    let start = Instant::now();
    let mut engines: Vec<Box<dyn Runner>> = vec![];
    for m in 0..3 {
        let weights = layout(w, m);
        let e: Box<dyn Runner> = match api {
            #[cfg(target_os = "macos")]
            "metal" => Box::new(apple::new(&weights, m)),
            "wgpu" => Box::new(portable::new(&weights, m)),
            _ => panic!("Select cpu, metal or wgpu"),
        };
        engines.push(e);
    }
    println!(
        "Setup {:.2}s | expanded 2654208 B | packed 414720 B per layout",
        start.elapsed().as_secs_f64()
    );
    let mut eligible = [true; 3];
    for (m, e) in engines.iter().enumerate() {
        let (mut peak, mut sq, mut digits, mut scales) = (0f64, 0., 0, 0);
        for c in &cases {
            let (s, _) = e.run(&c[..576], true);
            let (p, q, d, k) = audit(w, &s, c, m);
            peak = peak.max(p);
            sq += q;
            digits += d;
            scales += k;
        }
        eligible[m] = peak <= 0.001;
        println!(
            "{} | {} | hidden+residual max {:.3e} RMS {:.3e} | digit/scale differences {} | {}",
            ["FP32", "Q4 row", "Q4 tile"][m],
            if m == 0 {
                "control"
            } else {
                "995328 integer dots PASS"
            },
            peak,
            (sq / 16896.).sqrt(),
            if m == 0 {
                "n/a".into()
            } else {
                format!("{digits}/{scales}")
            },
            if eligible[m] { "screen PASS" } else { "DRIFT" }
        );
    }
    let mut logs = String::from("set\tpass\tcase\tmode\twall_us\tdevice_us\n");
    let mut pick = 1;
    for split in 0..2 {
        let mut times = [[0f64; 2]; 3];
        let mut wall: [Vec<f64>; 3] = Default::default();
        let mut gpu = wall.clone();
        for pass in 0..2 {
            for k in 0..8 {
                let i = split * 8 + if pass == 0 { k } else { 7 - k };
                for j in 0..3 {
                    let m = (i + if pass == 0 { j } else { 2 - j }) % 3;
                    let st = Instant::now();
                    let (v, d) = engines[m].run(&cases[i][..576], false);
                    let us = st.elapsed().as_secs_f64() * 1e6;
                    for (x, y) in v.iter().zip(&cases[i][1344..1632]) {
                        let delta = (f32::from_bits(*x) - f32::from_bits(*y)).abs();
                        assert!(delta.is_finite());
                        if delta > 0.001 {
                            eligible[m] = false
                        }
                    }
                    assert_eq!(v.len(), 288);
                    times[m][pass] += us;
                    wall[m].push(us);
                    if d > 0. {
                        gpu[m].push(d)
                    }
                    logs += &format!("{split}\t{pass}\t{i}\t{m}\t{us:.3}\t{d:.3}\n");
                }
            }
        }
        if split == 0 {
            if (0..2).all(|p| times[2][p] < times[1][p] * 0.97) {
                pick = 2
            }
            println!("Development choice {} (timing only)", pick);
            continue;
        }
        for m in 0..3 {
            let g = if gpu[m].is_empty() {
                "n/a".into()
            } else {
                format!("{:.2}", median(&mut gpu[m]))
            };
            let us = median(&mut wall[m]);
            println!("{} | wall {us:.2} us | device {g} us | CPU/wall {:.3}x | pass means {:.2}/{:.2} us | {}",["FP32","Q4 row","Q4 tile"][m],base/us,times[m][0]/8.,times[m][1]/8.,if eligible[m]{"within screen"}else{"DRIFT"});
        }
    }
    fs::write(&args[3], logs).unwrap();
    println!("Operator only | sample tolerance 1e-3 | no decoder promotion");
}
#[test]
fn validate() {
    for m in 0..3 {
        let shader = naga::front::wgsl::parse_str(&portable::shader(m)).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&shader)
        .unwrap();
    }
}
#[test]
#[ignore]
fn synthetic() {
    let mut w = vec![0; B * 5];
    for i in 0..B {
        w[5 * i + 4] = (1f32 / 1024.).to_bits();
        for j in 0..4 {
            w[i * 5 + j] = ((i * 4 + j) as u32).wrapping_mul(2891336453);
        }
    }
    let mut c = vec![0; 2457];
    for i in 0..576 {
        c[i] = (((i * 37 % 97) as f32 - 48.) / 64.).to_bits();
    }
    let mut gold = vec![];
    for api in ["metal", "wgpu"] {
        for m in 0..3 {
            let weights = layout(&w, m);
            let e: Box<dyn Runner> = match api {
                #[cfg(target_os = "macos")]
                "metal" => Box::new(apple::new(&weights, m)),
                _ => Box::new(portable::new(&weights, m)),
            };
            let (s, _) = e.run(&c[..576], true);
            if gold.is_empty() {
                gold = s.clone();
                assert!(s[576..1344].iter().any(|v| *v != 0));
            }
            let (p, _, _, _) = audit(&w, &s, &gold, m);
            assert!(p < 0.001, "{api} {m} {p}");
            let (y, _) = e.run(&c[..576], false);
            assert_eq!(y, s[1344..1632]);
        }
    }
}
