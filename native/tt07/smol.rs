// Adapter for the single pinned SmolLM2 checkpoint. The two execution
// paths use the same decoded block metadata and independent rolling caches.
use crate::{
    best,
    gguf::Model,
    model::{scale, smol_digits},
    split,
};
use std::{arch::x86_64::*, fmt::Write as _, path::Path, time::Instant};
const D: usize = 576;
const K: usize = 192;
const F: usize = 1536;
const N: usize = 30;
const V: usize = 49152;
const CAP: usize = 16;
struct Block {
    code: [i8; 32],
    gain: [f32; 2],
    add: f32,
}
impl Block {
    fn decode(kind: u32, b: &[u8], g: usize) -> Self {
        let mut add = 0.;
        let gain = match kind {
            6 | 8 => [scale(b); 2],
            12 => {
                let s = &b[4..16];
                let (a, m) = if g < 4 {
                    (s[g] & 63, s[g + 4] & 63)
                } else {
                    (
                        (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                        (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                    )
                };
                add = -scale(&b[2..]) * m as f32;
                [scale(b) * a as f32; 2]
            }
            14 => std::array::from_fn(|i| scale(&b[208..]) * (b[192 + 2 * g + i] as i8) as f32),
            _ => unreachable!(),
        };
        let code = std::array::from_fn(|i| match kind {
            6 => {
                let lo = (b[6 + i % 16] >> (4 * (i / 16))) & 15;
                let hi = (b[2 + i / 8] >> (i % 8)) & 1;
                (lo | hi << 4) as i8 - 16
            }
            8 => b[2 + i] as i8,
            12 => ((b[16 + 32 * (g / 2) + i] >> (4 * (g % 2))) & 15) as i8,
            14 => {
                let lo = (b[64 * (g / 4) + 32 * (g % 2) + i] >> (4 * ((g / 2) % 2))) & 15;
                let hi = (b[128 + 32 * (g / 4) + i] >> (2 * (g % 4))) & 3;
                (lo | hi << 4) as i8 - 32
            }
            _ => unreachable!(),
        });
        Self { code, gain, add }
    }
    fn at(&self, j: usize) -> f32 {
        self.gain[j / 16] * self.code[j] as f32 + self.add
    }
}
struct Matrix {
    blocks: Vec<Block>,
    n: usize,
}
#[inline(always)]
unsafe fn isum(w: __m256i, x: [i32; 8]) -> __m256 {
    let a = _mm256_abs_epi8(w);
    let b = _mm256_sign_epi8(std::mem::transmute::<[i32; 8], __m256i>(x), w);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(
        _mm256_maddubs_epi16(a, b),
        _mm256_set1_epi16(1),
    ))
}
impl Matrix {
    fn load(m: &Model, name: &str, rows: usize, width: usize) -> Self {
        let t = m.get(name).unwrap();
        assert_eq!((t.rows, t.width), (rows, width));
        let (size, count) = match t.kind {
            6 => (22, 1),
            8 => (34, 1),
            12 => (144, 8),
            14 => (210, 8),
            _ => panic!("format {}", t.kind),
        };
        let mut blocks = Vec::with_capacity(rows * width / 32);
        for b in t.data(m).chunks_exact(size) {
            for g in 0..count {
                blocks.push(Block::decode(t.kind, b, g));
            }
        }
        assert_eq!(blocks.len(), rows * width / 32);
        Self {
            blocks,
            n: width / 32,
        }
    }
    fn mul<const P: usize>(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.n * 32);
        let mut out = vec![0.; self.blocks.len() / self.n];
        let mut digits = [([[0; 8]; 3], 0f32, 0f32); F / 32];
        if P > 0 {
            for (dst, u) in digits.iter_mut().zip(x.chunks_exact(32)) {
                let (q, s) = smol_digits::<P>(u);
                *dst = (q, s, u.iter().sum());
            }
        }
        split(&mut out, |start, ys| unsafe {
            let rows = self.blocks[start * self.n..].chunks_exact(self.n);
            for (row, dst) in rows.zip(ys) {
                let mut a = _mm256_setzero_ps();
                let mut offset = 0f32;
                for (j, b) in row.iter().enumerate() {
                    if P == 0 {
                        for r in 0..4 {
                            let z = _mm_loadl_epi64(b.code.as_ptr().add(8 * r).cast());
                            let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(z));
                            let w = _mm256_add_ps(
                                _mm256_mul_ps(w, _mm256_set1_ps(b.gain[r / 2])),
                                _mm256_set1_ps(b.add),
                            );
                            let v = _mm256_loadu_ps(x.as_ptr().add(j * 32 + 8 * r));
                            a = _mm256_add_ps(a, _mm256_mul_ps(w, v));
                        }
                    } else {
                        let (q, s, sum) = *digits.get_unchecked(j);
                        let w = _mm256_loadu_si256(b.code.as_ptr().cast());
                        let mut v = isum(w, q[0]);
                        if P >= 2 {
                            let mut lo = isum(w, q[1]);
                            if P == 3 {
                                lo = _mm256_add_ps(
                                    lo,
                                    _mm256_mul_ps(isum(w, q[2]), _mm256_set1_ps(1. / 254.)),
                                );
                            }
                            v = _mm256_add_ps(v, _mm256_mul_ps(lo, _mm256_set1_ps(1. / 254.)));
                        }
                        let gain =
                            _mm256_set_m128(_mm_set1_ps(s * b.gain[1]), _mm_set1_ps(s * b.gain[0]));
                        a = _mm256_add_ps(a, _mm256_mul_ps(v, gain));
                        offset += b.add * sum;
                    }
                }
                let lanes: [f32; 8] = std::mem::transmute(a);
                *dst = lanes.iter().sum::<f32>() + offset;
            }
        });
        out
    }
    fn check(&self) {
        let x: Vec<_> = (0..self.n * 32)
            .map(|j| (((j * 43 + 29) % 211) as f32 - 105.) / 83.)
            .collect();
        let d = self.mul::<0>(&x);
        let f = self.mul::<3>(&x);
        for i in [0, d.len() / 2, d.len() - 1] {
            let mut total = 0.;
            let mut mag = 0.;
            for (j, &a) in x.iter().enumerate() {
                let p = self.blocks[i * self.n + j / 32].at(j % 32) as f64 * a as f64;
                total += p;
                mag += p.abs();
            }
            for y in [d[i], f[i]] {
                assert!((y as f64 - total).abs() < 1e-5 * (1. + mag));
            }
        }
    }
}
struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    an: Vec<f32>,
    fnorm: Vec<f32>,
}
struct Net {
    emb: Matrix,
    ls: Vec<Layer>,
    out: Vec<f32>,
}
#[derive(Clone, Default)]
struct Kv {
    ks: Vec<Vec<f32>>,
    vs: Vec<Vec<f32>>,
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s = (x.iter().map(|&a| a * a).sum::<f32>() / D as f32 + 1e-5)
        .sqrt()
        .recip();
    x.iter().zip(w).map(|(&a, &b)| a * s * b).collect()
}
fn rotate(q: &mut [f32], t: usize) {
    for (i, p) in q.chunks_exact_mut(2).enumerate() {
        let (s, c) = (t as f32 * 100000f32.powf(-((i % 32) as f32) / 32.)).sin_cos();
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
    }
}
impl Net {
    fn new(m: &Model) -> Self {
        let floats = |name: &str| {
            let t = m.get(name).unwrap();
            assert_eq!((t.kind, t.width, t.rows), (0, D, 1));
            t.data(m)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let ls = (0..N)
            .map(|l| {
                let name = |s: &str| format!("blk.{l}.{s}.weight");
                let load = |s: &str, r, w| Matrix::load(m, &name(s), r, w);
                Layer {
                    an: floats(&name("attn_norm")),
                    fnorm: floats(&name("ffn_norm")),
                    q: load("attn_q", D, D),
                    k: load("attn_k", K, D),
                    v: load("attn_v", K, D),
                    o: load("attn_output", D, D),
                    gate: load("ffn_gate", F, D),
                    up: load("ffn_up", F, D),
                    down: load("ffn_down", D, F),
                }
            })
            .collect();
        Self {
            emb: Matrix::load(m, "token_embd.weight", V, D),
            out: floats("output_norm.weight"),
            ls,
        }
    }
    fn step<const P: usize>(&self, id: usize, kv: &mut [Kv], head: bool) -> usize {
        let n = D / 32;
        let mut x: Vec<_> = (0..D)
            .map(|i| self.emb.blocks[id * n + i / 32].at(i % 32))
            .collect();
        for (l, c) in self.ls.iter().zip(kv) {
            let u = norm(&x, &l.an);
            let t = c.ks.len();
            let mut q = l.q.mul::<P>(&u);
            let mut k = l.k.mul::<P>(&u);
            rotate(&mut q, t);
            rotate(&mut k, t);
            c.ks.push(k);
            c.vs.push(l.v.mul::<P>(&u));
            let mut a = [0.; D];
            for h in 0..9 {
                let r = h * 64;
                let b = h / 3 * 64;
                let mut scores = [0.; CAP + 4];
                let p = &mut scores[..=t];
                for (s, key) in p.iter_mut().zip(&c.ks) {
                    *s = (0..64).map(|i| q[r + i] * key[b + i]).sum::<f32>() / 8.;
                }
                let peak = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in p.iter_mut() {
                    *s = (*s - peak).exp();
                }
                let z = p.iter().sum::<f32>();
                for (&s, v) in p.iter().zip(&c.vs) {
                    let w = s / z;
                    for i in 0..64 {
                        a[r + i] += w * v[b + i];
                    }
                }
            }
            for (dst, z) in x.iter_mut().zip(l.o.mul::<P>(&a)) {
                *dst += z;
            }
            let u = norm(&x, &l.fnorm);
            let mut g = l.gate.mul::<P>(&u);
            for (v, y) in g.iter_mut().zip(l.up.mul::<P>(&u)) {
                *v = *v / (1. + (-*v).exp()) * y;
            }
            for (dst, z) in x.iter_mut().zip(l.down.mul::<P>(&g)) {
                *dst += z;
            }
        }
        if !head {
            return 0;
        }
        let scores = self.emb.mul::<P>(&norm(&x, &self.out));
        assert!(scores.iter().all(|v| v.is_finite()));
        best(&scores)
    }
}
pub fn run(path: &Path, out: &Path) {
    let start = Instant::now();
    let n = Net::new(&Model::open(path).unwrap());
    for m in [&n.emb, &n.ls[0].q, &n.ls[0].down, &n.ls[15].down] {
        m.check();
    }
    println!(
        "H SmolLM2-135M | 30 layers | raw completions | setup and checks {:.2}s",
        start.elapsed().as_secs_f64()
    );
    let mut log = String::from("prompt\tmode\torder\toutputs\tns\tfirst_difference\tids\n");
    let mut stats = [(0usize, 0u128, 0usize); 6];
    let names = [
        "Dense", "Residual", "Fine", "TeamBase", "TeamPair", "TeamQ8",
    ];
    for (j, p) in [
        [6403, 1980, 253, 655],
        [504, 1838, 8180, 436],
        [49, 2066, 2382, 1076],
        [2705, 1194, 260, 2644],
    ]
    .into_iter()
    .enumerate()
    {
        let mut kv = vec![Kv::default(); N];
        for &id in &p[..3] {
            n.step::<0>(id, &mut kv, false);
        }
        let mut outputs: [Vec<usize>; 6] = Default::default();
        let mut times = [0; 6];
        for order in 0..6 {
            let a = (j * 5 + order) % 6;
            let mut k = kv.clone();
            let mut t = p[3];
            let timer = Instant::now();
            crate::team::set(a >= 3);
            for _ in 0..CAP {
                t = match a {
                    0 | 3 => n.step::<0>(t, &mut k, true),
                    5 => n.step::<1>(t, &mut k, true),
                    1 | 4 => n.step::<2>(t, &mut k, true),
                    _ => n.step::<3>(t, &mut k, true),
                };
                if t == 2 {
                    break;
                }
                outputs[a].push(t);
            }
            crate::team::set(false);
            times[a] = timer.elapsed().as_nanos();
        }
        assert!(!outputs[0].is_empty());
        assert_eq!(outputs[0], outputs[3]);
        assert_eq!(outputs[1], outputs[4]);
        for (i, ids) in outputs.iter().enumerate() {
            let diff = (0..ids.len().max(outputs[0].len()))
                .find(|&u| ids.get(u) != outputs[0].get(u))
                .map_or(0, |u| u + 1);
            stats[i].0 += ids.len();
            stats[i].1 += times[i];
            stats[i].2 += usize::from(diff == 0);
            writeln!(
                log,
                "{j}\t{}\t{}\t{}\t{}\t{diff}\t{ids:?}",
                names[i],
                (i + j) % 6,
                ids.len(),
                times[i]
            )
            .unwrap();
        }
    }
    let rate = stats.map(|(n, t, _)| n as f64 * 1e9 / t as f64);
    for (i, &r) in rate.iter().enumerate() {
        println!(
            "H {:9} {:.2} tok/s {:.3}x | {} outputs | {}/4 replies",
            names[i],
            r,
            r / rate[0],
            stats[i].0,
            stats[i].2
        );
    }
    std::fs::write(out.join("smol.tsv"), log).unwrap();
}
