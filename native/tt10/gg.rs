// Pinned llama.cpp CPU comparison adapter. Only documented row ABIs cross the boundary.
use crate::{gguf::Model, split};
use std::arch::x86_64::*;
use std::ffi::c_void;
type Dot = unsafe extern "C" fn(i32, *mut f32, usize, *const u8, usize, *const u8, usize, i32);
type Convert = unsafe extern "C" fn(*const f32, *mut u8, i64);
extern "C" {
    fn dlopen(name: *const i8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const i8) -> *mut c_void;
}
pub struct Api {
    q: Convert,
    k: Convert,
    dots: [Dot; 5],
}
impl Api {
    pub fn new(dir: &str) -> Self {
        fn name(s: &str) -> std::ffi::CString {
            std::ffi::CString::new(s).unwrap()
        }
        unsafe {
            let h = dlopen(name(&format!("{dir}/libggml-cpu-haswell.so")).as_ptr(), 2);
            assert!(!h.is_null(), "could not load the pinned CPU module");
            let sym = |s: &str| {
                let p = dlsym(h, name(s).as_ptr());
                assert!(!p.is_null(), "symbol {s}");
                p
            };
            let init =
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(sym("ggml_cpu_init"));
            init();
            let convert = |s| std::mem::transmute::<*mut c_void, Convert>(sym(s));
            let dots = [
                "q4_0_q8_0",
                "q5_0_q8_0",
                "q8_0_q8_0",
                "q4_K_q8_K",
                "q6_K_q8_K",
            ]
            .map(|s| std::mem::transmute::<*mut c_void, Dot>(sym(&format!("ggml_vec_dot_{s}"))));
            Self {
                q: convert("quantize_row_q8_0"),
                k: convert("quantize_row_q8_K"),
                dots,
            }
        }
    }
}
#[repr(align(64))]
struct Buffer([u8; 2048]);
struct Raw<'a> {
    w: &'a [u8],
    stride: usize,
    width: usize,
    dot: Dot,
    pack: Convert,
}
impl<'a> Raw<'a> {
    fn load(m: &'a Model, api: &Api, name: &str, r: usize, d: usize) -> Self {
        let t = m.get(name).unwrap();
        assert_eq!((t.width, t.rows), (d, r));
        let (j, n, b) = match t.kind {
            2 => (0, 32, 18),
            6 => (1, 32, 22),
            8 => (2, 32, 34),
            12 => (3, 256, 144),
            14 => (4, 256, 210),
            _ => panic!("unexpected kind"),
        };
        assert!(
            d % n == 0
                && t.stride == d / n * b
                && d <= 1536
                && d / n * if j < 3 { 34 } else { 292 } <= 2048
                && r % 4 == 0
        );
        let w = t.data(m);
        assert_eq!(w.len(), r * t.stride);
        Self {
            w,
            stride: t.stride,
            width: d,
            dot: api.dots[j],
            pack: if j < 3 { api.q } else { api.k },
        }
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.width);
        let mut q = Buffer([0; 2048]);
        unsafe { (self.pack)(x.as_ptr(), q.0.as_mut_ptr(), x.len() as i64) };
        let mut y = vec![0.; self.w.len() / self.stride];
        split(&mut y, |off, ys| {
            for (s, b) in ys
                .iter_mut()
                .zip(self.w[off * self.stride..].chunks_exact(self.stride))
            {
                unsafe {
                    (self.dot)(self.width as i32, s, 0, b.as_ptr(), 0, q.0.as_ptr(), 0, 1);
                }
            }
        });
        y
    }
}
pub fn half(x: &mut [f32]) {
    assert_eq!(x.len() % 8, 0);
    for v in x.chunks_exact_mut(8) {
        unsafe {
            let z = _mm256_loadu_ps(v.as_ptr());
            _mm256_storeu_ps(v.as_mut_ptr(), _mm256_cvtph_ps(_mm256_cvtps_ph::<0>(z)));
        }
    }
}
pub struct Net<'a> {
    emb: Vec<f32>,
    layers: Vec<[Raw<'a>; 7]>,
    head: Raw<'a>,
    norms: Vec<[Vec<f32>; 2]>,
    out: Vec<f32>,
    d: usize,
    k: usize,
    h: usize,
    rot: Vec<Vec<(f32, f32)>>,
}
#[derive(Default, Clone)]
pub struct Kv {
    ks: Vec<Vec<f32>>,
    vs: Vec<Vec<f32>>,
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let sum = x.iter().fold(0f64, |s, &x| s + (x * x) as f64);
    let s = (sum as f32 / x.len() as f32 + 1e-5).sqrt().recip();
    x.iter().zip(w).map(|(&x, &w)| x * s * w).collect()
}
impl<'a> Net<'a> {
    pub fn new(m: &'a Model, api: &Api, tiny: bool) -> Self {
        let (d, k, h, f, l, v, theta) = if tiny {
            (288, 288, 48, 768, 6, 32000, 10000f32)
        } else {
            (576, 192, 64, 1536, 30, 49152, 100000f32)
        };
        let floats = |name: &str| {
            let t = m.get(name).unwrap();
            assert_eq!((t.kind, t.width, t.rows), (0, d, 1));
            t.data(m)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let mut norms = vec![];
        let layers = (0..l)
            .map(|i| {
                let name = |s: &str| format!("blk.{i}.{s}.weight");
                norms.push([floats(&name("attn_norm")), floats(&name("ffn_norm"))]);
                [
                    ("attn_q", d, d),
                    ("attn_k", k, d),
                    ("attn_v", k, d),
                    ("attn_output", d, d),
                    ("ffn_gate", f, d),
                    ("ffn_up", f, d),
                    ("ffn_down", d, f),
                ]
                .map(|(s, r, c)| Raw::load(m, api, &name(s), r, c))
            })
            .collect();
        let t = m.get("token_embd.weight").unwrap();
        assert_eq!((t.width, t.rows), (d, v));
        let mut emb = Vec::with_capacity(d * v);
        for b in t.data(m).chunks_exact(match t.kind {
            2 => 18,
            8 => 34,
            6 => 22,
            _ => unreachable!(),
        }) {
            let s = crate::model::scale(b);
            for i in 0..32 {
                let code = match t.kind {
                    2 => ((b[2 + i % 16] >> (4 * (i / 16))) & 15) as i8 - 8,
                    8 => b[i + 2] as i8,
                    6 => {
                        (((b[6 + i % 16] >> (4 * (i / 16))) & 15)
                            | (((b[2 + i / 8] >> (i % 8)) & 1) << 4)) as i8
                            - 16
                    }
                    _ => unreachable!(),
                };
                emb.push(s * code as f32);
            }
        }
        let base = theta.powf(-2. / h as f32);
        let rot = (0..128)
            .map(|p| {
                let mut a = p as f32;
                (0..h / 2)
                    .map(|_| {
                        let sc = a.sin_cos();
                        a *= base;
                        sc
                    })
                    .collect()
            })
            .collect();
        Self {
            emb,
            layers,
            norms,
            head: Raw::load(
                m,
                api,
                if tiny {
                    "output.weight"
                } else {
                    "token_embd.weight"
                },
                v,
                d,
            ),
            out: floats("output_norm.weight"),
            d,
            k,
            h,
            rot,
        }
    }
    pub fn fresh(&self) -> Vec<Kv> {
        vec![Kv::default(); self.layers.len()]
    }
    pub fn step(&self, id: usize, kv: &mut [Kv], fp16: bool, head: bool) -> Vec<f32> {
        let (d, k, h) = (self.d, self.k, self.h);
        let mut x = self.emb[id * d..][..d].to_vec();
        for ((w, n), c) in self.layers.iter().zip(&self.norms).zip(kv) {
            let t = c.ks.len();
            let u = norm(&x, &n[0]);
            let mut q = w[0].apply(&u);
            let mut key = w[1].apply(&u);
            let mut val = w[2].apply(&u);
            for z in [&mut q, &mut key] {
                for (i, a) in z.chunks_exact_mut(2).enumerate() {
                    let (s, co) = self.rot[t][i % (h / 2)];
                    (a[0], a[1]) = (a[0] * co - a[1] * s, a[0] * s + a[1] * co);
                }
            }
            if fp16 {
                half(&mut key);
                half(&mut val);
            }
            c.ks.push(key);
            c.vs.push(val);
            let mut a = vec![0.; d];
            let groups = k / h;
            let nquery = d / k;
            let mut result = [0f32; 768];
            let chunk = if groups == 3 { 192 } else { 96 };
            split(&mut result[..4 * chunk], |start, dest| {
                for (j, out) in dest.chunks_exact_mut(nquery * h).enumerate() {
                    let g = start / (nquery * h) + j;
                    if g >= groups {
                        continue;
                    }
                    let mut score = [[0f32; 128]; 3];
                    let qi = g * h * nquery;
                    for (p, key) in c.ks.iter().enumerate() {
                        for r in 0..nquery {
                            let mut accum = [0f32; 8];
                            for (xs, ys) in q[qi + h * r..][..h]
                                .chunks_exact(8)
                                .zip(key[g * h..][..h].chunks_exact(8))
                            {
                                for i in 0..8 {
                                    accum[i] += xs[i] * ys[i]
                                }
                            }
                            score[r][p] = accum.iter().sum::<f32>() * (h as f32).sqrt().recip();
                        }
                    }
                    for r in 0..nquery {
                        let p = &mut score[r][..=t];
                        let max = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for z in p.iter_mut() {
                            *z = (*z - max).exp()
                        }
                        let s = p.iter().sum::<f32>().recip();
                        let ys = &mut out[r * h..][..h];
                        for (&weight, v) in p.iter().zip(&c.vs) {
                            let w = weight * s;
                            for (u, &z) in ys.iter_mut().zip(&v[g * h..][..h]) {
                                *u += z * w;
                            }
                        }
                    }
                }
            });
            a.copy_from_slice(&result[..d]);
            for (v, b) in x.iter_mut().zip(w[3].apply(&a)) {
                *v += b
            }
            let u = norm(&x, &n[1]);
            let mut z = w[4].apply(&u);
            for (v, a) in z.iter_mut().zip(w[5].apply(&u)) {
                *v = *v / (1. + (-*v).exp()) * a
            }
            for (v, a) in x.iter_mut().zip(w[6].apply(&z)) {
                *v += a
            }
        }
        if !head {
            return vec![];
        }
        let logits = self.head.apply(&norm(&x, &self.out));
        assert!(logits.iter().all(|v| v.is_finite()) && logits.iter().any(|v| *v != 0.));
        logits
    }
}
