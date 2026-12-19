// Isolated TinyStories comparison adapter. All model arithmetic stays outside the field core.
use crate::{blocks, gguf::Model};
pub const D: usize = 288;
const H: usize = 48;
const F: usize = 768;
const L: usize = 6;
const MAX: usize = 128;
pub const VOC: usize = 32000;
pub type State = [f32; D];

fn bytes<'a>(m: &'a Model, name: &str, kind: u32, width: usize, rows: usize) -> &'a [u8] {
    let t = m.get(name).unwrap_or_else(|| panic!("missing {name}"));
    assert_eq!((t.kind, t.width, t.rows), (kind, width, rows), "{name}");
    t.data(m)
}
fn norm_weights(m: &Model, name: &str) -> State {
    let b = bytes(m, name, 0, D, 1);
    std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}
pub fn scale(b: &[u8]) -> f32 {
    blocks::half_units(b) as f32 * (1.0 / 16777216.0)
}
fn expand(b: &[u8], out: &mut [f32]) {
    assert_eq!(b.len() * 32, out.len() * 18);
    for (q, v) in b.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = scale(q);
        for (x, c) in v.iter_mut().zip(blocks::codes(q)) {
            *x = c as f32 * d;
        }
    }
}
struct Matrix {
    data: Vec<u8>,
    scales: Vec<f32>,
}
fn matrix(m: &Model, name: &str, w: usize, r: usize) -> Matrix {
    let data = bytes(m, name, 2, w, r).to_vec();
    Matrix {
        scales: data.chunks_exact(18).map(scale).collect(),
        data,
    }
}
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 16, 0);
    let mut s = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum()
}

fn norm(x: &State, w: &State) -> State {
    let inv = (dot(x, x) / D as f32 + 1e-5).sqrt().recip();
    std::array::from_fn(|i| x[i] * inv * w[i])
}
struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    an: State,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    fnorm: State,
}
pub struct Decoder<'a> {
    embedding: &'a [u8],
    layers: Vec<Layer>,
    output: State,
    rot: Vec<[(f32, f32); H / 2]>,
}
pub struct Cache {
    key: Vec<State>,
    value: Vec<State>,
    pos: usize,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            key: vec![[0.; D]; MAX * L],
            value: vec![[0.; D]; MAX * L],
            pos: 0,
        }
    }
}
impl<'a> Decoder<'a> {
    pub fn new(m: &'a Model) -> Self {
        let embedding = bytes(m, "token_embd.weight", 2, D, VOC);
        let output = norm_weights(m, "output_norm.weight");
        let layers = (0..L)
            .map(|l| {
                let read = |n: &str, w, r| matrix(m, &format!("blk.{l}.{n}.weight"), w, r);
                let norm = |n: &str| norm_weights(m, &format!("blk.{l}.{n}.weight"));
                Layer {
                    q: read("attn_q", D, D),
                    k: read("attn_k", D, D),
                    v: read("attn_v", D, D),
                    o: read("attn_output", D, D),
                    an: norm("attn_norm"),
                    gate: read("ffn_gate", D, F),
                    up: read("ffn_up", D, F),
                    down: read("ffn_down", F, D),
                    fnorm: norm("ffn_norm"),
                }
            })
            .collect();
        let rot = (0..MAX)
            .map(|pos| {
                std::array::from_fn(|i| {
                    (pos as f32 * 10000f32.powf(-(2. * i as f32) / H as f32)).sin_cos()
                })
            })
            .collect();
        Self {
            embedding,
            layers,
            output,
            rot,
        }
    }
    pub fn step(&self, token: usize, kv: &mut Cache) -> State {
        let t = kv.pos;
        assert!(t < MAX && token < VOC);
        let mut x = [0.; D];
        let stride = D / 32 * 18;
        expand(
            &self.embedding[token * stride..(token + 1) * stride],
            &mut x,
        );
        for (l, layer) in self.layers.iter().enumerate() {
            let base = l * MAX;
            let xn = norm(&x, &layer.an);
            let mut q: State = mul(&layer.q, &xn);
            let mut k: State = mul(&layer.k, &xn);
            for z in [&mut q, &mut k] {
                for pair in z
                    .chunks_exact_mut(H)
                    .flat_map(|v| v.chunks_exact_mut(2).enumerate())
                {
                    let (i, p) = pair;
                    let (s, c) = self.rot[t][i];
                    (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
                }
            }
            kv.key[base + t] = k;
            kv.value[base + t] = mul(&layer.v, &xn);
            let mut a = [0.; D];
            for h in (0..D).step_by(H) {
                let mut scores = [0.; MAX];
                let mut peak = f32::NEG_INFINITY;
                for (p, v) in scores[..=t].iter_mut().enumerate() {
                    *v = dot(&q[h..h + H], &kv.key[base + p][h..h + H]) / (H as f32).sqrt();
                    peak = peak.max(*v);
                }
                let mut sum = 0.;
                for v in &mut scores[..=t] {
                    *v = (*v - peak).exp();
                    sum += *v;
                }
                for (p, v) in scores[..=t].iter().enumerate() {
                    let weight = v / sum;
                    for i in h..h + H {
                        a[i] += weight * kv.value[base + p][i];
                    }
                }
            }
            let att: State = mul(&layer.o, &a);
            for i in 0..D {
                x[i] += att[i];
            }
            let n = norm(&x, &layer.fnorm);
            let mut gate: [f32; F] = mul(&layer.gate, &n);
            let up: [f32; F] = mul(&layer.up, &n);
            for i in 0..F {
                gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
            }
            let down: State = mul(&layer.down, &gate);
            for i in 0..D {
                x[i] += down[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.output)
    }
}
pub fn vocab(data: &[u8]) -> Vec<&str> {
    // This digest-locked GGUF stores the vocabulary as its first metadata item.
    let key = b"tokenizer.ggml.tokens";
    let mut p = 32 + key.len();
    assert_eq!(&data[32..p], key);
    assert_eq!(&data[p..p + 8], &[9, 0, 0, 0, 8, 0, 0, 0]);
    p += 8;
    let mut read = || {
        let n = u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
        p += 8;
        n as usize
    };
    assert_eq!(read(), VOC);
    (0..VOC)
        .map(|_| {
            let n = u64::from_le_bytes(data[p..p + 8].try_into().unwrap()) as usize;
            p += 8;
            let v = std::str::from_utf8(&data[p..p + n]).unwrap();
            p += n;
            v
        })
        .collect()
}

#[cfg(not(target_feature = "avx2"))]
compile_error!("TT02 needs AVX2");
fn mul<const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    use std::arch::x86_64::*;
    let n = x.len() / 32;
    assert!(n > 0 && x.len() == 32 * n && w.data.len() == 18 * N * n && w.scales.len() == N * n);
    let mut out = [0.; N];
    // Each block has a two-byte scale followed by sixteen paired nibbles.
    // Keep TT01's sixteen separate sums and the original reduction order.
    crate::split(&mut out, |start, out| unsafe {
        let mask = _mm_set1_epi8(15);
        let bias = _mm_set1_epi8(8);
        for (r, y) in out.iter_mut().enumerate() {
            let mut a = _mm256_setzero_ps();
            let mut b = a;
            for j in 0..n {
                let i = (start + r) * n + j;
                let q = _mm_loadu_si128(w.data.as_ptr().add(18 * i + 2).cast());
                let d = _mm256_set1_ps(w.scales[i]);
                for (v, k) in [(q, 0), (_mm_srli_epi16::<4>(q), 16)] {
                    let c = _mm_sub_epi8(_mm_and_si128(v, mask), bias);
                    let p = x.as_ptr().add(j * 32 + k);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(c)));
                    a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_mul_ps(d, lo), _mm256_loadu_ps(p)));
                    b = _mm256_add_ps(
                        b,
                        _mm256_mul_ps(_mm256_mul_ps(d, hi), _mm256_loadu_ps(p.add(8))),
                    );
                }
            }
            let mut s = [0.; 16];
            _mm256_storeu_ps(s.as_mut_ptr(), a);
            _mm256_storeu_ps(s.as_mut_ptr().add(8), b);
            *y = s.iter().sum();
        }
    });
    out
}
