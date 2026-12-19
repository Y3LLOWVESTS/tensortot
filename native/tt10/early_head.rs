impl Envelope {
    pub fn hinted<const SINGLE: bool>(&mut self, x: &State, hint: usize, short: &Short) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        let begin = if SINGLE { 0 } else { FIRST };
        self.score(&q, 0, begin);
        let floor = self.scores[..begin]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let i = short.ids.binary_search(&hint).expect("short candidate");
        let mut score = [0.0];
        fast_project(
            &short.bytes[i * 306..][..306],
            &short.scales[i * 9..][..9],
            &q,
            &mut score,
        );
        let floor = floor.max(score[0] as f64);
        let mut z = 0.;
        let mut square = 0.;
        for (j, u) in q.iter().enumerate() {
            let mut local = 0.;
            let mut sq = 0i32;
            for (k, &b) in u.q.iter().enumerate() {
                local += self.anchor[j * 32 + k] * b as f64;
                sq += (b as i32) * (b as i32);
            }
            let scale = u.d as f64;
            z += local * scale;
            square += sq as f64 * (scale * scale);
        }
        let norm = square.sqrt();
        // The checkpoint's row norms are below 1. The integer dots are exact.
        // Nine rounded scales, products and running additions have error bounded
        // by gamma_10 * ||w|| ||x|| plus underflow. Include ample f64 slack.
        let guard = 1e-5 * (1. + norm);
        let mut count = U;
        self.upper = f64::NEG_INFINITY;
        if norm.is_finite() && norm <= 1e7 && floor.is_finite() {
            // Each band bounds its entire suffix, so binary search is monotone.
            let take = self.bands.partition_point(|b| {
                let upper = (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + guard;
                upper < floor
            });
            count -= take * GROUP;
            if take > 0 {
                let b = &self.bands[take - 1];
                self.upper = (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + guard;
            }
        }
        self.scanned = count;
        self.score(&q, begin, count);
        let mut peak = [f32::NEG_INFINITY; 8];
        for row in self.scores[..count].chunks_exact(8) {
            for k in 0..8 {
                peak[k] = peak[k].max(row[k]);
            }
        }
        let top = peak.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let mut id = usize::MAX;
        for (j, chunk) in self.scores[..count].chunks_exact(8).enumerate() {
            let flags = unsafe {
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(
                    _mm256_loadu_ps(chunk.as_ptr()),
                    _mm256_set1_ps(top),
                ))
            };
            let mut hits = flags as u32;
            while hits != 0 {
                let k = hits.trailing_zeros() as usize;
                id = id.min(self.ids[j * 8 + k]);
                hits &= hits - 1;
            }
        }
        assert!(id < VOC);
        id
    }
}

// Compose the early linear map with common GGUF output rows once, before decoding.
// Skips quantizing the estimated state. It is a draft, even on a very large gap.
pub struct Direct {
    matrix: Vec<[f32; 256]>,
    ids: [usize; 256],
}
impl Direct {
    pub fn new(h: &Head, p: &Packed, order: &[usize], bridge: &crate::bridge::Bridge) -> Self {
        let mut rows = order[..256].to_vec();
        rows.sort_unstable();
        let ids = std::array::from_fn(|i| p.first[rows[i]]);
        let mut matrix = vec![[0.; 256]; D + 1];
        for (idx, &r) in rows.iter().enumerate() {
            let w = weight(h, r).map(|x| x as f32);
            for (out, row) in matrix.iter_mut().zip(bridge.weights()) {
                let mut dots = [0.; 8];
                for (a, b) in w.chunks_exact(8).zip(row.chunks_exact(8)) {
                    for j in 0..8 {
                        dots[j] += a[j] * b[j];
                    }
                }
                out[idx] = dots.iter().sum();
            }
        }
        Self { matrix, ids }
    }
    pub fn pick(&self, x: &State) -> usize {
        let mut scores = self.matrix[D];
        for (&z, w) in x.iter().zip(&self.matrix) {
            for j in 0..256 {
                scores[j] += z * w[j];
            }
        }
        self.ids[crate::best(&scores)]
    }
}
