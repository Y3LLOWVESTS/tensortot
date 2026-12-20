impl Bands {
    pub fn proposed<const FOUR: bool, const AUDIT: bool>(
        &mut self,
        e: &mut Envelope,
        original: &Head,
        packed: &Packed,
        x: &State,
        hint: usize,
    ) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        let row = original.row(hint);
        let mut out = [0.];
        fast_project(
            &original.packed[row * 306..][..306],
            &original.unique_scales[row * 9..][..9],
            &q,
            &mut out,
        );
        let mut win = out[0];
        let mut token = hint;
        let (mut z, mut sq) = (0f64, 0f64);
        let mut biases = [0i32; 9];
        for (j, u) in q.iter().enumerate() {
            let mut dot = 0f64;
            let mut ss = 0i32;
            for (k, &v) in u.q.iter().enumerate() {
                dot += e.anchor[j * 32 + k] * v as f64;
                ss += v as i32 * v as i32;
                biases[j] += v as i32;
            }
            z += dot * u.d as f64;
            sq += ss as f64 * (u.d as f64 * u.d as f64);
        }
        let norm = sq.sqrt();
        assert!(norm.is_finite() && norm <= 1e7 && win.is_finite());
        let slack = 1e-5 * (1. + norm);
        let cut = e.bands.partition_point(|b| {
            (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + slack < win as f64
        });
        let end = U - GROUP * cut;
        if AUDIT {
            for &r in &e.order[end..] {
                assert!(packed.scores[r] < win);
            }
        }
        self.touched = end;
        self.survivors = 0;
        let compact = if FOUR { &self.four } else { &self.seven };
        let radii = if FOUR { &self.rad4 } else { &self.rad7 };
        let factors = &e.factors;
        let len = if FOUR { 4 } else { 8 };
        assert_eq!(compact.len(), U / 8 * 9 * len);
        assert_eq!(factors.len(), U / 8 * 9);
        // Quantization remainder plus a conservative rounding allowance for
        // both nine-block sums, radius conversion and the final upper bound.
        let slack = (4e-5 * (1. + norm)) as f32;
        if end > 0 {
            crate::split(&mut e.scores[0..end], |off, dst| unsafe {
                let ones = _mm256_set1_epi16(1);
                let mask = _mm256_set1_epi8(15);
                for (i, out) in dst.chunks_exact_mut(8).enumerate() {
                    let row = 0 + off + i * 8;
                    let mut y = _mm256_setzero_ps();
                    for j in 0..9 {
                        let k = row / 8 * 9 + j;
                        let mut sum = _mm256_setzero_si256();
                        let ptr = compact.as_ptr().add(k * len);
                        let src = q[j].q.as_ptr().cast::<i32>();
                        if FOUR {
                            for g in 0..4 {
                                let w = _mm256_loadu_si256(ptr.add(g).cast());
                                let low = _mm256_and_si256(w, mask);
                                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask);
                                let a = _mm256_set1_epi32(std::ptr::read_unaligned(src.add(g)));
                                let b = _mm256_set1_epi32(std::ptr::read_unaligned(src.add(g + 4)));
                                sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(low, a));
                                sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(hi, b));
                            }
                            sum = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sum, ones));
                        } else {
                            for g in 0..8 {
                                let w = _mm256_loadu_si256(ptr.add(g).cast());
                                let a = _mm256_set1_epi32(std::ptr::read_unaligned(src.add(g)));
                                sum = _mm256_add_epi32(
                                    sum,
                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), ones),
                                );
                            }
                            sum = _mm256_slli_epi32::<2>(sum);
                        }
                        let correction = if FOUR { 241 } else { 255 };
                        let raw = _mm256_sub_epi32(sum, _mm256_set1_epi32(biases[j] * correction));
                        let scale = _mm256_mul_ps(
                            _mm256_set1_ps(0.5 * q[j].d),
                            _mm256_loadu_ps(factors[k].as_ptr()),
                        );
                        y = _mm256_add_ps(y, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(raw)));
                    }
                    let pad = _mm256_mul_ps(
                        _mm256_loadu_ps(radii[row..].as_ptr()),
                        _mm256_set1_ps(norm as f32),
                    );
                    _mm256_storeu_ps(
                        out.as_mut_ptr(),
                        _mm256_add_ps(y, _mm256_add_ps(pad, _mm256_set1_ps(slack))),
                    );
                }
            });
        }
        if AUDIT {
            for i in 0..end {
                let r = e.order[i];
                {
                    assert!(
                        packed.scores[r] <= e.scores[i],
                        "unsafe upper bound row {r}"
                    );
                }
            }
        }
        for base in (0..end).step_by(8) {
            let mut keep = unsafe {
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                    _mm256_loadu_ps(e.scores[base..].as_ptr()),
                    _mm256_set1_ps(win),
                )) as u32
            };
            while keep != 0 {
                let i = base + keep.trailing_zeros() as usize;
                keep &= keep - 1;
                if e.scores[i] < win {
                    continue;
                }
                let row = e.order[i];
                let mut exact = [0.0];
                fast_project(
                    &original.packed[row * 306..][..306],
                    &original.unique_scales[row * 9..][..9],
                    &q,
                    &mut exact,
                );
                if AUDIT {
                    assert_eq!(exact[0].to_bits(), packed.scores[row].to_bits());
                }
                self.survivors += 1;
                if exact[0] > win || (exact[0] == win && e.ids[i] < token) {
                    win = exact[0];
                    token = e.ids[i];
                }
            }
        }
        token
    }
}
