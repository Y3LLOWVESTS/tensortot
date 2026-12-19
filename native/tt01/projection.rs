use crate::model::{scale, State, D, VOC};
use std::collections::HashMap;
const STRIDE: usize = D / 32 * 34;
const U: usize = 15072;
pub struct Head<'a> {
    raw: &'a [u8],
    packed: Vec<u8>,
    scales: Vec<f32>,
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
impl<'a> Head<'a> {
    pub fn new(raw: &'a [u8]) -> Self {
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
            raw,
            scales: raw.chunks_exact(34).map(scale).collect(),
            unique_scales: packed.chunks_exact(34).map(scale).collect(),
            packed,
            map,
            buf: vec![0.; U],
        }
    }
    pub fn apply(&mut self, state: &State, reuse: bool, out: &mut [f32]) {
        let x = std::array::from_fn(|i| Input::make(&state[i * 32..i * 32 + 32]));
        if reuse {
            project(&self.packed, &self.unique_scales, &x, &mut self.buf);
            for (y, &i) in out.iter_mut().zip(&self.map) {
                *y = self.buf[usize::from(i)];
            }
        } else {
            project(self.raw, &self.scales, &x, out);
        }
    }
}
