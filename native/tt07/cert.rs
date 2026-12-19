// Score the calibrated rows first. A conservative bound can only discard
// a candidate strictly below an already evaluated score.
pub struct Cert {
    ids: Vec<usize>,
    weights: Vec<u8>,
    scales: Vec<f32>,
    rem: Vec<[u32; 2]>,
    scores: Vec<f32>,
    pub skipped: usize,
    pub calls: usize,
}
const HOT: usize = 512;
impl Cert {
    pub fn new(h: &Head, p: &Packed, order: &[usize]) -> Self {
        let mut ids = vec![];
        let mut weights = vec![];
        let mut scales = vec![];
        let mut rem = vec![];
        assert_eq!(order.len(), U);
        for &row in order {
            let w = &h.packed[row * 306..][..306];
            weights.extend_from_slice(w);
            scales.extend_from_slice(&h.unique_scales[row * 9..][..9]);
            ids.push(p.first[row]);
            rem.push(std::array::from_fn(|j| {
                w[(7 + j) * 34 + 2..][..32]
                    .iter()
                    .map(|&b| (b as i8 as i32).pow(2) as u32)
                    .sum()
            }));
        }
        Self {
            ids,
            weights,
            scales,
            rem,
            scores: vec![0.; U],
            skipped: 0,
            calls: 0,
        }
    }
    pub fn pick(&mut self, x: &State) -> usize {
        let q: [Input; 9] = std::array::from_fn(|i| Input::make(&x[i * 32..][..32]));
        fast_project(
            &self.weights[..HOT * 306],
            &self.scales[..HOT * 9],
            &q,
            &mut self.scores[..HOT],
        );
        let floor = self.scores[crate::best(&self.scores[..HOT])];
        let norm: [u32; 2] =
            std::array::from_fn(|j| q[7 + j].q.iter().map(|&v| (v as i32).pow(2) as u32).sum());
        let w = &self.weights;
        let s = &self.scales;
        let bounds = &self.rem;
        crate::split(&mut self.scores[HOT..], |start, rows| unsafe {
            let ones = _mm256_set1_epi16(1);
            for (r, y) in rows.iter_mut().enumerate() {
                let row = start + HOT + r;
                let term = |j: usize| {
                    let k = row * 9 + j;
                    let v = _mm256_loadu_si256(w[k * 34 + 2..][..32].as_ptr().cast());
                    let a = _mm256_loadu_si256(q[j].q.as_ptr().cast());
                    let a = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(a, v));
                    let z = _mm256_madd_epi16(a, ones);
                    let b =
                        _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256::<1>(z));
                    let t = _mm_hadd_epi32(b, b);
                    (_mm_cvtsi128_si32(_mm_hadd_epi32(t, t)) as f32) * (s[k] * q[j].d)
                };
                let mut score = 0f32;
                for j in 0..7 {
                    score += term(j);
                }
                let mut ub = score;
                for u in 0..2 {
                    let square = u64::from(bounds[row][u]) * u64::from(norm[u]);
                    // The square fits exactly in f64. One step upward before
                    // ceiling also covers a correctly rounded square root.
                    let bound = (square as f64).sqrt().next_up().ceil() as f32;
                    let scale = (s[row * 9 + 7 + u] * q[7 + u].d).abs();
                    ub = (ub + (scale * bound).next_up()).next_up();
                }
                *y = if ub < floor {
                    f32::NEG_INFINITY
                } else {
                    score + term(7) + term(8)
                };
            }
        });
        let mut best = f32::NEG_INFINITY;
        let mut id = usize::MAX;
        for (&v, &i) in self.scores.iter().zip(&self.ids) {
            self.skipped += usize::from(v == f32::NEG_INFINITY);
            if v > best || (v == best && i < id) {
                best = v;
                id = i;
            }
        }
        self.calls += 1;
        id
    }
    pub fn check(&self, p: &Packed, order: &[usize]) {
        let peak = p.scores[crate::best(&p.scores)];
        for (i, &j) in order.iter().enumerate() {
            if self.scores[i] == f32::NEG_INFINITY {
                assert!(p.scores[j] < peak);
            } else {
                assert_eq!(self.scores[i].to_bits(), p.scores[j].to_bits());
            }
        }
    }
}
impl Head {
    pub fn push_winner(&self, y: &State, id: usize) -> State {
        let r = self.map[id] as usize;
        let row: State = std::array::from_fn(|i| {
            let b = r * 9 + i / 32;
            self.unique_scales[b] * self.packed[b * 34 + 2 + i % 32] as i8 as f32
        });
        let sq = row.iter().map(|a| a * a).sum::<f32>().max(1e-12);
        std::array::from_fn(|i| y[i] + 2. * row[i] / sq)
    }
}
