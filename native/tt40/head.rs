// Same TT12 upper bounds. Each worker immediately checks its survivors and
// publishes only its exact winner. A local floor can only rise.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Choice {
    score: f32,
    id: usize,
}
impl Choice {
    fn consider(&mut self, score: f32, id: usize) {
        if score > self.score || score == self.score && id < self.id {
            *self = Self { score, id }
        }
    }
}
impl Bands {
    pub fn workers40(&self, e: &mut Envelope, original: &Head, x: &State) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        e.score(&q, 0, FIRST);
        let mut win = f32::NEG_INFINITY;
        let mut token = usize::MAX;
        for i in 0..FIRST {
            if e.scores[i] > win || (e.scores[i] == win && e.ids[i] < token) {
                win = e.scores[i];
                token = e.ids[i];
            }
        }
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

        if end == FIRST {
            return token;
        }
        let compact = &self.four;
        let radii = &self.rad4;
        let factors = &e.factors;
        let len = 4;
        let slack = (4e-5 * (1. + norm)) as f32;
        let width = (end - FIRST) / 4;
        assert!(
            end <= U
                && width % 8 == 0
                && compact.len() == U / 8 * 9 * 4
                && factors.len() == U / 8 * 9
        );
        let mut local = [Choice {
            score: win,
            id: token,
        }; 4];
        crate::team::typed(&mut local, |worker, out| unsafe {
            let mut top = Choice {
                score: win,
                id: token,
            };
            let off = width * worker;
            let ones = _mm256_set1_epi16(1);
            let mask = _mm256_set1_epi8(15);
            for i in 0..width / 8 {
                let row = FIRST + off + i * 8;
                let mut y = _mm256_setzero_ps();
                for j in 0..9 {
                    let k = row / 8 * 9 + j;
                    let mut sum = _mm256_setzero_si256();
                    let ptr = compact.as_ptr().add(k * len);
                    let src = q[j].q.as_ptr().cast::<i32>();
                    {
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
                    }
                    let correction = 241;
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

                let upper = _mm256_add_ps(y, _mm256_add_ps(pad, _mm256_set1_ps(slack)));
                let mut keep = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                    upper,
                    _mm256_set1_ps(top.score),
                )) as u32;
                while keep != 0 {
                    let idx = row + keep.trailing_zeros() as usize;
                    keep &= keep - 1;
                    let r = e.order[idx];
                    let mut exact = [0.0];
                    fast_project(
                        &original.packed[r * 306..][..306],
                        &original.unique_scales[r * 9..][..9],
                        &q,
                        &mut exact,
                    );
                    top.consider(exact[0], e.ids[idx]);
                }
            }
            out[0] = top;
        });
        let mut ans = local[0];
        for c in &local[1..] {
            ans.consider(c.score, c.id)
        }
        ans.id
    }
}

#[cfg(test)]
pub fn synthetic_head() {
    // Artificial rows, two tied maxima in different workers. Reverse the last
    // two contenders' ID order, so a stable merge must handle both tie directions.
    let mut raw = vec![0u8; U * 306];
    raw[301 * 306 + 2] = 127;
    raw[(U - 2) * 306 + 2] = 127;
    raw[400 * 306 + 2] = 128;
    let h = Head {
        packed: raw,
        unique_scales: vec![1. / 4096.; U * 9],
        map: (0..U).map(|i| i as u16).collect(),
        buf: vec![],
    };
    let mut pack = Packed::from_head(&h);
    let mut env = Envelope {
        anchor: [0.; D],
        bands: vec![],
        order: (0..U).collect(),
        codes: pack.codes.clone(),
        factors: pack.factors.clone(),
        scores: vec![0.; U],
        ids: pack.first.clone(),
        scanned: 0,
        upper: 0.,
    };
    // Both rows have the same bits, so only the mapping changes.
    env.order.swap(301, U - 2);
    env.ids.swap(301, U - 2);
    let mut bands = Bands::new(&env);
    for (x, id) in [(1., 301), (-1., 400), (0., 0)] {
        let mut input = [0.; D];
        input[0] = x;
        assert_eq!(pack.pick(&input), id);
        assert_eq!(bands.pick::<true, true>(&mut env, &h, &pack, &input), id);
        assert_eq!(bands.workers40(&mut env, &h, &input), id);
    }
}
