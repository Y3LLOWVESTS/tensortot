// Causal multi-position scoring. Batch-major inputs and row-major temporary output.
// Each job owns complete output rows, each weight is expanded once per group of up to four positions.
fn panel<const K: usize, const N: usize>(w: &Matrix, x: &[[f32; K]]) -> Vec<[f32; N]> {
    use std::arch::x86_64::*;
    let n = K / 32;
    let count = x.len();
    assert!(
        K == 32 * n
            && N % 4 == 0
            && count > 0
            && w.data.len() == 18 * N * n
            && w.scales.len() == N * n
    );
    let mut tmp = vec![0f32; N * count];
    crate::split(&mut tmp, |start, rows| unsafe {
        let mask = _mm_set1_epi8(15);
        let bias = _mm_set1_epi8(8);
        for (r, y) in rows.chunks_exact_mut(count).enumerate() {
            for (p, group) in x.chunks(4).enumerate() {
                let mut a = [_mm256_setzero_ps(); 4];
                let mut b = a;
                for j in 0..n {
                    let i = (start / count + r) * n + j;
                    let q = _mm_loadu_si128(w.data.as_ptr().add(18 * i + 2).cast());
                    let d = _mm256_set1_ps(w.scales[i]);
                    for (v, k) in [(q, 0), (_mm_srli_epi16::<4>(q), 16)] {
                        let c = _mm_sub_epi8(_mm_and_si128(v, mask), bias);
                        let lo = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)));
                        let hi = _mm256_mul_ps(
                            d,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(c))),
                        );
                        for (u, col) in group.iter().enumerate() {
                            let ptr = col.as_ptr().add(j * 32 + k);
                            a[u] = _mm256_add_ps(a[u], _mm256_mul_ps(lo, _mm256_loadu_ps(ptr)));
                            b[u] =
                                _mm256_add_ps(b[u], _mm256_mul_ps(hi, _mm256_loadu_ps(ptr.add(8))));
                        }
                    }
                }
                for u in 0..group.len() {
                    let mut s = [0.; 16];
                    _mm256_storeu_ps(s.as_mut_ptr(), a[u]);
                    _mm256_storeu_ps(s.as_mut_ptr().add(8), b[u]);
                    y[4 * p + u] = s.iter().sum();
                }
            }
        }
    });
    (0..count)
        .map(|p| std::array::from_fn(|r| tmp[r * count + p]))
        .collect()
}
impl Fused<'_> {
    pub fn verify_batch(&self, tokens: &[usize], kv: &mut Cache) -> Vec<State> {
        assert!(!tokens.is_empty() && kv.pos + tokens.len() <= MAX);
        let stride = D / 32 * 18;
        let mut x = vec![[0f32; D]; tokens.len()];
        for (col, &token) in x.iter_mut().zip(tokens) {
            assert!(token < VOC);
            expand(&self.0.embedding[token * stride..(token + 1) * stride], col);
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let base = l * MAX;
            let xn: Vec<_> = x.iter().map(|col| norm(col, &layer.an)).collect();
            let vectors = panel::<D, { 3 * D }>(&layer.q, &xn);
            let mut attn = Vec::with_capacity(tokens.len());
            for (p, qkv) in vectors.iter().enumerate() {
                let t = kv.pos + p;
                let mut q: State = qkv[..D].try_into().unwrap();
                let mut k: State = qkv[D..2 * D].try_into().unwrap();
                for z in [&mut q, &mut k] {
                    for pair in z
                        .chunks_exact_mut(H)
                        .flat_map(|v| v.chunks_exact_mut(2).enumerate())
                    {
                        let (i, p) = pair;
                        let (s, c) = self.0.rot[t][i];
                        (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
                    }
                }
                kv.key[base + t] = k;
                kv.value[base + t] = qkv[2 * D..].try_into().unwrap();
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

                attn.push(a);
            }
            let att = panel::<D, D>(&layer.o, &attn);
            for (row, col) in x.iter_mut().zip(att) {
                for i in 0..D {
                    row[i] += col[i];
                }
            }
            let n: Vec<_> = x.iter().map(|col| norm(col, &layer.fnorm)).collect();
            let gu = panel::<D, { F * 2 }>(&layer.gate, &n);
            let gates: Vec<[f32; F]> = gu
                .iter()
                .map(|r| std::array::from_fn(|i| r[i] / (1. + (-r[i]).exp()) * r[i + F]))
                .collect();
            let down = panel::<F, D>(&layer.down, &gates);
            for (row, col) in x.iter_mut().zip(down) {
                for i in 0..D {
                    row[i] += col[i];
                }
            }
        }
        kv.pos += tokens.len();
        for row in &mut x {
            *row = norm(row, &self.0.output);
        }
        x
    }
}
impl Cache {
    pub fn rewind(&mut self, pos: usize) {
        assert!(pos <= self.pos);
        self.pos = pos;
    }
}
