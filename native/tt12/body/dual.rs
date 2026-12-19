// Process the two halves of a packed Q4 block in tandem. The signed
// activation digits share every weight load. Keep the TT06 scale order.
#[inline(always)]
unsafe fn dual_code<const N: usize>(m: *const u8, p: &Digits) -> __m256 {
    let mask = _mm256_set1_epi8(15);
    let mut sums = [_mm256_setzero_si256(); 3];
    let digits = [&p.high, &p.low, &p.tail];
    for k in 0..4 {
        let both = _mm256_loadu_si256(m.add(32 * k).cast());
        let lo = _mm256_and_si256(both, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(both), mask);
        for j in 0..N {
            let a = _mm256_maddubs_epi16(lo, _mm256_set1_epi32(digits[j].q[k]));
            let b = _mm256_maddubs_epi16(hi, _mm256_set1_epi32(digits[j].q[k + 4]));
            sums[j] = _mm256_add_epi16(sums[j], _mm256_add_epi16(a, b));
        }
    }
    let value = |i: usize| {
        let v = _mm256_madd_epi16(sums[i], _mm256_set1_epi16(1));
        _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(digits[i].bias)))
    };
    let mut result = value(0);
    if N >= 2 {
        result = _mm256_add_ps(result, _mm256_mul_ps(value(1), _mm256_set1_ps(1. / 254.)));
    }
    if N == 3 {
        result = _mm256_add_ps(
            result,
            _mm256_mul_ps(value(2), _mm256_set1_ps(1. / (254. * 254.))),
        );
    }
    result
}
fn tandem<const N: usize, const OUT: usize>(w: &Matrix, x: &[f32]) -> [f32; OUT] {
    let n = x.len() / 32;
    assert!(
        N > 0
            && N <= 3
            && n <= 24
            && n * 32 == x.len()
            && OUT % 32 == 0
            && w.data.len() == 16 * OUT * n
            && w.scales.len() == OUT * n
    );
    let mut q = [Digits::default(); 24];
    for (g, d) in x.chunks_exact(32).zip(&mut q) {
        *d = quant::<N>(g);
    }
    let mut out = [0.; OUT];
    crate::split(&mut out, |start, ys| unsafe {
        for (r, o) in ys.chunks_exact_mut(8).enumerate() {
            let mut sum = _mm256_setzero_ps();
            let base = (start + 8 * r) * n;
            for (j, d) in q[..n].iter().enumerate() {
                let i = base + 8 * j;
                let v = dual_code::<N>(w.data.as_ptr().add(16 * i), d);
                let factor = _mm256_mul_ps(
                    _mm256_loadu_ps(w.scales.as_ptr().add(i)),
                    _mm256_set1_ps(d.scale),
                );
                sum = _mm256_add_ps(sum, _mm256_mul_ps(v, factor));
            }
            _mm256_storeu_ps(o.as_mut_ptr(), sum);
        }
    });
    out
}
impl Fused<'_> {
    pub fn paired<const MIX: bool>(
        &self,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
    ) -> State {
        self.depth::<MIX, 6>(tok, kv, first, tiles, |_, _| {})
    }
    pub fn depth<const MIX: bool, const STOP: usize>(
        &self,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
        mut tap: impl FnMut(usize, State),
    ) -> State {
        assert!((1..=6).contains(&STOP));
        let t = kv.pos;
        assert!(t < MAX && tok < VOC);
        let entry = first.rows.get(first.map[tok]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e;
        } else {
            expand(&self.0.embedding[tok * 162..][..162], &mut x);
        }
        for (l, layer) in self.0.layers[..STOP].iter().enumerate() {
            let b = l * MAX;
            let qkv = if let (0, Some((_, p))) = (l, entry) {
                *p
            } else {
                tandem::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
            };
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut key: State = qkv[D..D * 2].try_into().unwrap();
            for v in [&mut q, &mut key] {
                for (j, z) in v
                    .chunks_exact_mut(H)
                    .flat_map(|a| a.chunks_exact_mut(2).enumerate())
                {
                    let (s, c) = self.0.rot[t][j];
                    (z[0], z[1]) = (z[0] * c - z[1] * s, z[0] * s + z[1] * c);
                }
            }
            kv.key[b + t] = key;
            kv.value[b + t].copy_from_slice(&qkv[2 * D..]);
            let mut tmp = [0.; 8 * H];
            if t < 15 {
                for (i, h) in tmp[..D].chunks_exact_mut(H).enumerate() {
                    attend::<false>(&q, kv, b, t, tiles, i, h);
                }
            } else {
                crate::split(&mut tmp, |start, part| {
                    for (j, h) in part.chunks_exact_mut(H).enumerate() {
                        let i = start / H + j;
                        if i < 6 {
                            attend::<false>(&q, kv, b, t, tiles, i, h);
                        }
                    }
                });
            }
            let a = tandem::<3, D>(&layer.o, &tmp[..D]);
            for i in 0..D {
                x[i] += a[i];
            }
            let u = norm(&x, &layer.fnorm);
            let g = if MIX && l >= 3 {
                tandem::<2, { 2 * F }>(&layer.gate, &u)
            } else {
                tandem::<3, { 2 * F }>(&layer.gate, &u)
            };
            let a: [f32; F] = std::array::from_fn(|i| g[i] / (1. + (-g[i]).exp()) * g[i + F]);
            let y = if MIX && l >= 3 {
                tandem::<2, D>(&layer.down, &a)
            } else {
                tandem::<3, D>(&layer.down, &a)
            };
            for i in 0..D {
                x[i] += y[i];
            }
            if l < 5 {
                tap(l, norm(&x, &self.0.output));
            }
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
}
