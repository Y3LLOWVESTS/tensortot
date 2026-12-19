// Reuse the same matrix descriptor. In the mode-1 decoder only, data is
// one signed byte per coefficient in physical dot order, scales unchanged.
impl Fused<'_> {
    pub fn unpack(&mut self) -> usize {
        let mut bytes = 0;
        for l in &mut self.0.layers {
            for m in [&mut l.q, &mut l.o, &mut l.gate, &mut l.down] {
                let mut data = Vec::with_capacity(m.scales.len() * 32);
                for block in m.data.chunks_exact(18) {
                    data.extend(blocks::codes(block).map(|v| v as i8 as u8));
                }
                assert_eq!(data.len(), m.scales.len() * 32);
                bytes += data.len() + 4 * m.scales.len();
                m.data = data;
            }
        }
        bytes
    }
    pub fn expanded(&self, t: usize, kv: &mut Cache) -> State {
        self.0.fused::<1>(t, kv, 0, None, |_, _, _, _, _| {})
    }
    pub fn capture(
        &self,
        t: usize,
        kv: &mut Cache,
        f: impl FnMut(usize, &State, &State, &[f32; F], &State),
    ) -> State {
        self.0.fused::<2>(t, kv, 0, None, f)
    }
    // Only slot pos is touched. Replay candidates before restoring the dense slot.
    pub fn replay(&self, kv: &mut Cache, pos: usize, l: usize, after: State) -> State {
        kv.rewind(pos);
        self.0
            .fused::<0>(0, kv, l + 1, Some(after), |_, _, _, _, _| {})
    }
    pub fn weights(&self, l: usize) -> Vec<State> {
        let mut cols = vec![[0.; D]; F];
        for (r, row) in self.0.layers[l].down.data.chunks_exact(18 * 24).enumerate() {
            let mut a = [0.; F];
            expand(row, &mut a);
            for j in 0..F {
                cols[j][r] = a[j];
            }
        }
        cols
    }
    pub fn ff(&self, l: usize, x: &State) -> State {
        let gu = self.pair(l, x);
        let z: [f32; F] = std::array::from_fn(|i| gu[i] / (1. + (-gu[i]).exp()) * gu[i + F]);
        mul(&self.0.layers[l].down, &z)
    }
    pub fn group(&self, l: usize, x: &State, b: usize) -> [f32; 32] {
        let m = &self.0.layers[l].gate;
        let mut g = [0.; 32];
        for (j, v) in g.iter_mut().enumerate() {
            let row = b * 32 + j;
            let a = one(m, x, row);
            *v = a / (1. + (-a).exp()) * one(m, x, row + F);
        }
        g
    }
}
fn one(w: &Matrix, x: &State, row: usize) -> f32 {
    let mut acc = [0f32; 16];
    let start = row * 9;
    for j in 0..9 {
        let i = start + j;
        let d = w.scales[i];
        let q = &w.data[i * 18 + 2..i * 18 + 18];
        for k in 0..16 {
            acc[k] += d * ((q[k] & 15) as f32 - 8.) * x[j * 32 + k];
        }
        for k in 0..16 {
            acc[k] += d * ((q[k] >> 4) as f32 - 8.) * x[j * 32 + k + 16];
        }
    }
    acc.iter().sum()
}
#[inline]
fn project_mode<const MODE: usize, const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    if MODE != 1 {
        return mul(w, x);
    }
    use std::arch::x86_64::*;
    let n = x.len() / 32;
    assert!(n * 32 == x.len() && w.scales.len() == N * n && w.data.len() == N * n * 32);
    let mut out = [0.; N];
    crate::split(&mut out, |start, ys| unsafe {
        for (i, y) in ys.iter_mut().enumerate() {
            let mut a = _mm256_setzero_ps();
            let mut b = a;
            for j in 0..n {
                let t = (start + i) * n + j;
                let scale = _mm256_set1_ps(w.scales[t]);
                for k in [0, 16] {
                    let ptr = w.data.as_ptr().add(32 * t + k);
                    let input = x.as_ptr().add(32 * j + k);
                    let coeff = |p: *const u8| {
                        _mm256_mul_ps(
                            scale,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast()))),
                        )
                    };
                    a = _mm256_add_ps(a, _mm256_mul_ps(coeff(ptr), _mm256_loadu_ps(input)));
                    b = _mm256_add_ps(
                        b,
                        _mm256_mul_ps(coeff(ptr.add(8)), _mm256_loadu_ps(input.add(8))),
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
