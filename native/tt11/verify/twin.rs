// Each output row uses the same 16 accumulators, in the same order,
// as TT10 Dense. One unpacked weight block feeds both causal positions.
fn dual<const K: usize, const N: usize>(m: &Matrix, x: &[[f32; K]; 2]) -> [[f32; N]; 2] {
    let n = K / 32;
    assert!(n * 32 == K && N % 4 == 0 && m.data.len() == 18 * n * N && m.scales.len() == n * N);
    let mut tmp = [[0f32; N]; 2];
    crate::split(tmp.as_flattened_mut(), |start, ys| unsafe {
        let mask = _mm_set1_epi8(15);
        let bias = _mm_set1_epi8(8);
        for (r, pair) in ys.chunks_exact_mut(2).enumerate() {
            let mut a = [_mm256_setzero_ps(); 2];
            let mut b = a;
            let base = (start / 2 + r) * n;
            for j in 0..n {
                let idx = base + j;
                let bits = _mm_loadu_si128(m.data.as_ptr().add(idx * 18 + 2).cast());
                let d = _mm256_set1_ps(*m.scales.get_unchecked(idx));
                for (q, k) in [(bits, 0), (_mm_srli_epi16::<4>(bits), 16)] {
                    let c = _mm_sub_epi8(_mm_and_si128(q, mask), bias);
                    let lo = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)));
                    let hi = _mm256_mul_ps(
                        d,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(c))),
                    );
                    for u in 0..2 {
                        let p = x[u].as_ptr().add(32 * j + k);
                        a[u] = _mm256_add_ps(a[u], _mm256_mul_ps(lo, _mm256_loadu_ps(p)));
                        b[u] = _mm256_add_ps(b[u], _mm256_mul_ps(hi, _mm256_loadu_ps(p.add(8))));
                    }
                }
            }
            for u in 0..2 {
                let mut vals = [0f32; 16];
                _mm256_storeu_ps(vals.as_mut_ptr(), a[u]);
                _mm256_storeu_ps(vals.as_mut_ptr().add(8), b[u]);
                pair[u] = vals.iter().sum();
            }
        }
    });
    let cols = tmp.as_flattened();
    std::array::from_fn(|i| std::array::from_fn(|r| cols[2 * r + i]))
}
impl Fused<'_> {
    pub fn twin(&self, tokens: [usize; 2], kv: &mut Cache, tiles: &Stripes) -> [State; 2] {
        let t = kv.pos;
        assert!(t + 2 <= MAX && tokens.iter().all(|&v| v < VOC));
        let mut x = [[0f32; D]; 2];
        for i in 0..2 {
            let n = D / 32 * 18;
            expand(&self.0.embedding[tokens[i] * n..][..n], &mut x[i]);
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let qkv = dual::<D, { 3 * D }>(&layer.q, &x.map(|r| norm(&r, &layer.an)));
            let mut queries = [[0f32; D]; 2];
            for i in 0..2 {
                let q = &mut queries[i];
                q.copy_from_slice(&qkv[i][..D]);
                let mut k: State = qkv[i][D..2 * D].try_into().unwrap();
                for z in [q, &mut k] {
                    for (j, v) in z
                        .chunks_exact_mut(H)
                        .flat_map(|s| s.chunks_exact_mut(2).enumerate())
                    {
                        let (s, c) = self.0.rot[t + i][j];
                        (v[0], v[1]) = (v[0] * c - v[1] * s, v[0] * s + v[1] * c);
                    }
                }
                kv.key[b + t + i] = k;
                kv.value[b + t + i].copy_from_slice(&qkv[i][2 * D..]);
            }
            let mut att = [[0f32; D]; 2];
            crate::split(att.as_flattened_mut(), |off, ys| {
                for (j, o) in ys.chunks_exact_mut(H).enumerate() {
                    let h = off / H + j;
                    // The first query ends at t even though t+1 is already in memory.
                    attend::<false>(&queries[h / 6], kv, b, t + h / 6, tiles, h % 6, o);
                }
            });
            let delta = dual::<D, D>(&layer.o, &att);
            for i in 0..2 {
                for j in 0..D {
                    x[i][j] += delta[i][j];
                }
            }
            let gu = dual::<D, { 2 * F }>(&layer.gate, &x.map(|r| norm(&r, &layer.fnorm)));
            let g = gu.map(|r| std::array::from_fn(|k| r[k] / (1. + (-r[k]).exp()) * r[k + F]));
            let delta = dual::<F, D>(&layer.down, &g);
            for i in 0..2 {
                for j in 0..D {
                    x[i][j] += delta[i][j];
                }
            }
        }
        kv.pos += 2;
        x.map(|r| norm(&r, &self.0.output))
    }
}
impl Cache {
    pub fn same_position(&self, other: &Cache, p: usize) {
        assert!(p < self.pos && p < other.pos);
        for l in 0..L {
            let i = l * MAX + p;
            for (a, b) in [
                (&self.key[i], &other.key[i]),
                (&self.value[i], &other.value[i]),
            ] {
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "cache mismatch layer {l} at {p}"
                );
            }
        }
    }
}
