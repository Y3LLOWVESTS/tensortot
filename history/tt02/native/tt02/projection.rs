use crate::model::{scale, State, D, VOC};
use std::collections::HashMap;
const STRIDE: usize = D / 32 * 34;
const U: usize = 15072;
pub struct Head {
    packed: Vec<u8>,
    unique_scales: Vec<f32>,
    map: Vec<u16>,
    buf: Vec<f32>,
}
struct Input {
    d: f32,
    q: [i8; 32],
}
impl Input {
    fn make(x: &[f32]) -> Self {
        let a = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = a / 127.;
        let inv = if d > 0. { 1. / d } else { 0. };
        Self {
            d,
            q: std::array::from_fn(|i| (x[i] * inv).round().clamp(-127., 127.) as i8),
        }
    }
}
fn project(weights: &[u8], scales: &[f32], x: &[Input; D / 32], out: &mut [f32]) {
    assert_eq!(weights.len(), out.len() * STRIDE);
    for ((dst, w), ds) in out
        .iter_mut()
        .zip(weights.chunks_exact(STRIDE))
        .zip(scales.chunks_exact(D / 32))
    {
        let mut y = 0f32;
        for ((q, b), &d) in x.iter().zip(w.chunks_exact(34)).zip(ds) {
            // |dot| <= 32 * 128 * 127. Widened accumulation always fits i32.
            let mut s = 0i32;
            for i in 0..32 {
                s = s.wrapping_add(i32::from(b[i + 2] as i8) * i32::from(q.q[i]));
            }
            y += s as f32 * (d * q.d);
        }
        *dst = y;
    }
}
impl Head {
    pub fn new(raw: &[u8]) -> Self {
        assert_eq!(raw.len(), STRIDE * VOC);
        let mut ids = HashMap::new();
        let mut map = Vec::with_capacity(VOC);
        let mut packed = Vec::with_capacity(U * STRIDE);
        for w in raw.chunks_exact(STRIDE) {
            let i = *ids.entry(w).or_insert_with(|| {
                let id = u16::try_from(packed.len() / STRIDE).unwrap();
                packed.extend_from_slice(w);
                id
            });
            map.push(i);
        }
        assert_eq!(packed.len(), U * STRIDE);
        for (&i, w) in map.iter().zip(raw.chunks_exact(STRIDE)) {
            let p = usize::from(i) * STRIDE;
            assert_eq!(&packed[p..p + STRIDE], w);
        }
        Self {
            unique_scales: packed.chunks_exact(34).map(scale).collect(),
            packed,
            map,
            buf: vec![0.; U],
        }
    }
    pub fn apply(&mut self, state: &State, reuse: bool, out: &mut [f32]) {
        let x = std::array::from_fn(|i| Input::make(&state[i * 32..i * 32 + 32]));
        let kernel = if reuse { fast_project } else { project };
        if reuse {
            crate::split(&mut self.buf, |start, out| {
                let end = start + out.len();
                kernel(
                    &self.packed[start * 306..end * 306],
                    &self.unique_scales[start * 9..end * 9],
                    &x,
                    out,
                )
            })
        } else {
            kernel(&self.packed, &self.unique_scales, &x, &mut self.buf);
        }
        for (y, &i) in out.iter_mut().zip(&self.map) {
            *y = self.buf[usize::from(i)];
        }
    }
}

fn fast_project(weights: &[u8], scales: &[f32], x: &[Input; 9], out: &mut [f32]) {
    use std::arch::x86_64::*;
    assert_eq!(weights.len(), out.len() * 306);
    assert_eq!(scales.len(), out.len() * 9);
    // abs(weight) <= 128 and quantized inputs exclude -128, so pairs fit i16.
    unsafe {
        for (r, y) in out.iter_mut().enumerate() {
            let mut sum = 0.;
            for (j, g) in x.iter().enumerate() {
                let i = 9 * r + j;
                let w = _mm256_loadu_si256(weights.as_ptr().add(i * 34 + 2).cast());
                let v = _mm256_loadu_si256(g.q.as_ptr().cast());
                let p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(v, w));
                let h = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
                let z = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));
                let t = _mm_hadd_epi32(z, z);
                let dot = _mm_cvtsi128_si32(_mm_hadd_epi32(t, t));
                sum += dot as f32 * (scales[i] * g.d);
            }
            *y = sum;
        }
    }
}
