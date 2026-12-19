// Each SIMD lane scores a different row. Four independent inputs share a weight load.
impl Packed {
    pub fn winner(&self, s: &[f32]) -> usize {
        // Reduce eight lanes in parallel, then resolve ties in original ID order.
        let mut peak = [f32::NEG_INFINITY; 8];
        for b in s.chunks_exact(8) {
            for j in 0..8 {
                peak[j] = peak[j].max(b[j]);
            }
        }
        let top = peak.into_iter().fold(f32::NEG_INFINITY, f32::max);
        self.first[s.iter().position(|&v| v == top).unwrap()]
    }
    pub fn joint(&mut self, x: &[State], scratch: &mut [f32], ids: &mut [usize], audit: bool) {
        assert_eq!(x.len(), ids.len());
        let mut offset = 0;
        for group in x.chunks(4) {
            if group.len() != 4 {
                for a in group {
                    ids[offset] = self.pick(a);
                    offset += 1;
                }
                break;
            }
            let input: [[Input; 9]; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|j| Input::make(&group[i][32 * j..32 * j + 32]))
            });
            let buf = &mut scratch[..4 * U];
            let codes = &self.codes;
            let factors = &self.factors;
            assert_eq!(codes.len(), 9 * U);
            crate::split(buf, |start, out| unsafe {
                let ones = _mm256_set1_epi16(1);
                for (i, row) in out.chunks_exact_mut(32).enumerate() {
                    let mut totals = [_mm256_setzero_ps(); 4];
                    for j in 0..9 {
                        let idx = (start / 32 + i) * 9 + j;
                        let mut acc = [_mm256_setzero_si256(); 4];
                        for g in 0..8 {
                            let w = _mm256_loadu_si256(codes[idx * 8 + g].as_ptr().cast());
                            let abs = _mm256_abs_epi8(w);
                            for p in 0..4 {
                                let v = _mm256_set1_epi32(std::ptr::read_unaligned(
                                    input[p][j].q.as_ptr().add(g * 4).cast(),
                                ));
                                let t = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(v, w));
                                acc[p] = _mm256_add_epi32(acc[p], _mm256_madd_epi16(t, ones));
                            }
                        }
                        let f = _mm256_loadu_ps(factors[idx].as_ptr());
                        for p in 0..4 {
                            let d = _mm256_mul_ps(f, _mm256_set1_ps(input[p][j].d));
                            totals[p] = _mm256_add_ps(
                                totals[p],
                                _mm256_mul_ps(_mm256_cvtepi32_ps(acc[p]), d),
                            );
                        }
                    }
                    for p in 0..4 {
                        _mm256_storeu_ps(row.as_mut_ptr().add(p * 8), totals[p]);
                    }
                }
            });
            for p in 0..4 {
                let mut best = f32::NEG_INFINITY;
                let mut index = 0;
                if audit {
                    self.pick(&group[p]);
                }
                for (b, r) in buf.chunks_exact(32).enumerate() {
                    for j in 0..8 {
                        let v = r[p * 8 + j];
                        if audit {
                            assert_eq!(v.to_bits(), self.scores[b * 8 + j].to_bits());
                        }
                        if v > best {
                            best = v;
                            index = b * 8 + j;
                        }
                    }
                }
                ids[offset] = self.first[index];
                offset += 1;
            }
        }
    }
    pub fn margin(&self, h: &Head) -> f32 {
        let mut a = f32::NEG_INFINITY;
        let mut b = a;
        for &i in &h.map {
            let y = self.scores[i as usize];
            if y > a {
                b = a;
                a = y;
            } else {
                b = b.max(y);
            }
        }
        a - b
    }
    pub fn score(&self, h: &Head, i: usize) -> f32 {
        self.scores[h.map[i] as usize]
    }
}
impl Head {
    // Diagnostic with a free true incumbent. Never prunes a live score.
    pub fn screen(&self, x: &State, s: &[f32]) -> [usize; 3] {
        let input: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        let norms = input
            .each_ref()
            .map(|b| b.q.iter().map(|&q| i64::from(q).pow(2)).sum::<i64>());
        let top = s[crate::best(s)];
        let mut skip = [0; 3];
        for (r, row) in self.packed.chunks_exact(306).enumerate() {
            let mut acc = 0f32;
            let mut parts = [0f32; 10];
            let mut bounds = [0f32; 9];
            for (j, q) in row.chunks_exact(34).enumerate() {
                let w = &q[2..];
                let d = self.unique_scales[r * 9 + j] * input[j].d;
                let mut dot = 0;
                let mut n = 0i64;
                for (&a, b) in w.iter().zip(input[j].q) {
                    dot += i32::from(a as i8) * i32::from(b);
                    n += i64::from(a as i8).pow(2);
                }
                acc += dot as f32 * d;
                parts[j + 1] = acc;
                let area = n * norms[j];
                let root = area.isqrt();
                bounds[j] = ((root + i64::from(root * root < area)) as f32 * d.abs()).next_up();
            }
            assert_eq!(s[r].to_bits(), acc.to_bits());
            for (i, j) in [0, 6, 8].into_iter().enumerate() {
                let hi = bounds[j..].iter().fold(parts[j], |a, &b| (a + b).next_up());
                assert!(hi >= acc && hi.is_finite());
                skip[i] += usize::from(hi < top);
            }
        }
        skip
    }
}
