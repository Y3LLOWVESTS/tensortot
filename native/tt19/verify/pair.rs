#[inline(always)]
unsafe fn paired_code(m: *const u8, pair: [&Digits; 2]) -> [__m256; 2] {
    let mask = _mm256_set1_epi8(15);
    let mut sums = [[_mm256_setzero_si256(); 3]; 2];
    let digits = pair.map(|p| [&p.high, &p.low, &p.tail]);
    for k in 0..4 {
        let both = _mm256_loadu_si256(m.add(32 * k).cast());
        let lo = _mm256_and_si256(both, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(both), mask);
        for u in 0..2 {
            for j in 0..3 {
                let a = _mm256_maddubs_epi16(lo, _mm256_set1_epi32(digits[u][j].q[k]));
                let b = _mm256_maddubs_epi16(hi, _mm256_set1_epi32(digits[u][j].q[k + 4]));
                sums[u][j] = _mm256_add_epi16(sums[u][j], _mm256_add_epi16(a, b));
            }
        }
    }
    std::array::from_fn(|u| {
        let value = |i: usize| {
            let v = _mm256_madd_epi16(sums[u][i], _mm256_set1_epi16(1));
            _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(digits[u][i].bias)))
        };
        let mut result = value(0);
        {
            result = _mm256_add_ps(result, _mm256_mul_ps(value(1), _mm256_set1_ps(1. / 254.)));
        }
        {
            result = _mm256_add_ps(
                result,
                _mm256_mul_ps(value(2), _mm256_set1_ps(1. / (254. * 254.))),
            );
        }
        result
    })
}
// Each worker owns a multiple of 8 rows. Two dependent positions
// consume the same weights. A row is never split across workers.
fn two<const IN: usize, const OUT: usize>(w: &Matrix, x: &[[f32; IN]; 2]) -> [[f32; OUT]; 2] {
    let n = IN / 32;
    assert!(
        n <= 24
            && n * 32 == IN
            && OUT % 32 == 0
            && w.data.len() == 16 * OUT * n
            && w.scales.len() == OUT * n
    );
    let mut q = [[Digits::default(); 24]; 2];
    for u in 0..2 {
        for (g, d) in x[u].chunks_exact(32).zip(&mut q[u]) {
            *d = quant::<3>(g);
        }
    }
    let mut tmp = [[0.; OUT]; 2];
    crate::split(tmp.as_flattened_mut(), |start, ys| unsafe {
        for (r, o) in ys.chunks_exact_mut(16).enumerate() {
            let mut sum = [_mm256_setzero_ps(); 2];
            let base = (start / 2 + 8 * r) * n;
            for j in 0..n {
                let i = base + 8 * j;
                let v = paired_code(w.data.as_ptr().add(16 * i), [&q[0][j], &q[1][j]]);
                let scale = _mm256_loadu_ps(w.scales.as_ptr().add(i));
                for u in 0..2 {
                    let factor = _mm256_mul_ps(scale, _mm256_set1_ps(q[u][j].scale));
                    sum[u] = _mm256_add_ps(sum[u], _mm256_mul_ps(v[u], factor));
                }
            }
            for u in 0..2 {
                _mm256_storeu_ps(o.as_mut_ptr().add(u * 8), sum[u]);
            }
        }
    });
    let mut out = [[0.; OUT]; 2];
    for (r, row) in tmp.as_flattened().chunks_exact(16).enumerate() {
        for u in 0..2 {
            out[u][8 * r..][..8].copy_from_slice(&row[8 * u..][..8]);
        }
    }
    out
}
impl Fused<'_> {
    pub fn step_pair(
        &self,
        tokens: [usize; 2],
        kv: &mut Cache,
        tiles: &Stripes,
        first: &First,
    ) -> [State; 2] {
        let t = kv.pos;
        assert!(t + 2 <= MAX && tokens.iter().all(|&v| v < VOC));
        let mut x = [[0f32; D]; 2];
        for i in 0..2 {
            let n = D / 32 * 18;
            expand(&self.0.embedding[tokens[i] * n..][..n], &mut x[i]);
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let qkv = if l == 0 {
                tokens.map(|id| {
                    first
                        .rows
                        .get(first.map[id])
                        .map(|(_, q)| *q)
                        .unwrap_or_else(|| {
                            let mut e = [0.; D];
                            expand(&self.0.embedding[id * 162..][..162], &mut e);
                            tandem::<3, { 3 * D }>(&layer.q, &norm(&e, &layer.an))
                        })
                })
            } else {
                two::<D, { 3 * D }>(&layer.q, &x.map(|r| norm(&r, &layer.an)))
            };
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
            let delta = two::<D, D>(&layer.o, &att);
            for i in 0..2 {
                for j in 0..D {
                    x[i][j] += delta[i][j];
                }
            }
            let gu = two::<D, { 2 * F }>(&layer.gate, &x.map(|r| norm(&r, &layer.fnorm)));
            let g = gu.map(|r| activate(&r));
            let delta = two::<F, D>(&layer.down, &g);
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
