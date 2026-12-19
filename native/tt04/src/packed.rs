use std::arch::x86_64::*;
pub struct Packed {
    codes: Vec<[u8; 32]>,
    factors: Vec<[f32; 8]>,
    first: Vec<usize>,
    pub scores: Vec<f32>,
}
impl Packed {
    pub fn from_head(h: &Head) -> Self {
        let mut first = vec![usize::MAX; U];
        for (id, &idx) in h.map.iter().enumerate() {
            first[idx as usize] = first[idx as usize].min(id);
        }
        assert!(first.windows(2).all(|a| a[0] < a[1]));
        let mut codes = Vec::with_capacity(U * 9);
        let mut factors = Vec::with_capacity(U * 9 / 8);
        for r in (0..U).step_by(8) {
            for j in 0..9 {
                factors.push(std::array::from_fn(|k| h.unique_scales[(r + k) * 9 + j]));
                for g in 0..8 {
                    codes.push(std::array::from_fn(|p| {
                        h.packed[((r + p / 4) * 9 + j) * 34 + 2 + g * 4 + p % 4]
                    }));
                }
            }
        }
        Self {
            codes,
            factors,
            first,
            scores: vec![0.; U],
        }
    }
    pub fn pick(&mut self, x: &State) -> usize {
        self.select::<false>(x)
    }
    pub fn quick(&mut self, x: &State) -> usize {
        self.select::<true>(x)
    }
    fn select<const FAST: bool>(&mut self, x: &State) -> usize {
        let input: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        let Self {
            codes,
            factors,
            first,
            scores,
        } = self;
        // U/4 divides into eight-row panels. A quad sum is bounded by 65024.
        // Activate i8 in [-127,127], hence abs(-128)*127*2 never saturates.
        assert!(
            codes.len() == U * 9 && factors.len() == U * 9 / 8 && scores.len() == U && U % 32 == 0
        );
        crate::split(scores, |start, out| unsafe {
            let ones = _mm256_set1_epi16(1);
            for (i, row) in out.chunks_exact_mut(8).enumerate() {
                let mut total = _mm256_setzero_ps();
                for (j, b) in input.iter().enumerate() {
                    let idx = (start / 8 + i) * 9 + j;
                    let mut acc = _mm256_setzero_si256();
                    for g in 0..8 {
                        let v = _mm256_set1_epi32(std::ptr::read_unaligned(
                            b.q.as_ptr().add(g * 4).cast(),
                        ));
                        let w = _mm256_loadu_si256(codes[idx * 8 + g].as_ptr().cast());
                        let d = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(v, w));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, ones));
                    }
                    let scale =
                        _mm256_mul_ps(_mm256_loadu_ps(factors[idx].as_ptr()), _mm256_set1_ps(b.d));
                    total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_cvtepi32_ps(acc), scale));
                }
                _mm256_storeu_ps(row.as_mut_ptr(), total);
            }
        });
        if FAST {
            self.winner(&self.scores)
        } else {
            first[crate::best(scores)]
        }
    }
    pub fn verify(&self, h: &Head, full: &[f32]) {
        for (id, &idx) in h.map.iter().enumerate() {
            assert!(
                full[id].is_finite() && full[id].to_bits() == self.scores[idx as usize].to_bits(),
                "logit {id}"
            );
        }
    }
}
