// TT08: a single shared output row and a bound for each remaining group.
// These calculations live in the inference adapter, outside the observer.
type Vector = [f64; D];
pub const ROWS: usize = U;
const FIRST: usize = 256;
const GROUP: usize = 32;
fn product(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn weight(h: &Head, j: usize) -> Vector {
    std::array::from_fn(|i| {
        h.packed[j * 306 + i / 32 * 34 + i % 32 + 2] as i8 as f64
            * h.unique_scales[j * 9 + i / 32] as f64
    })
}
struct Band {
    lo: f64,
    hi: f64,
    radius: f64,
}
pub struct Envelope {
    anchor: Vector,
    bands: Vec<Band>,
    order: Vec<usize>,
    codes: Vec<[u8; 32]>,
    factors: Vec<[f32; 8]>,
    scores: Vec<f32>,
    ids: Vec<usize>,
    pub scanned: usize,
    upper: f64,
}
impl Envelope {
    pub fn new(h: &Head, p: &Packed, rank: &[usize]) -> Self {
        assert_eq!(rank.len(), U);
        let mut counts = vec![0usize; U];
        for &r in &h.map {
            counts[r as usize] += 1;
        }
        let anchor = weight(h, counts.iter().enumerate().max_by_key(|p| p.1).unwrap().0);
        let square = product(&anchor, &anchor);
        assert!(square > 0.5 && square <= 1.);
        let mut data = Vec::with_capacity(U);
        for row in 0..U {
            let w = weight(h, row);
            assert!(product(&w, &w) < 1.);
            let coeff = (product(&anchor, &w) / square * 32768.).round() / 32768.;
            assert!(coeff.abs() <= 2.);
            let err: Vector = std::array::from_fn(|i| w[i] - anchor[i] * coeff);
            let radius = product(&err, &err).sqrt() + 1e-10;
            data.push((coeff, radius));
        }
        // A small calibration-selected prefix establishes a lower bound.
        // The rest of the vocabulary is ordered by decreasing residual norm.
        let mut order = rank.to_vec();
        order[FIRST..].sort_unstable_by(|&a, &b| data[b].1.total_cmp(&data[a].1).then(a.cmp(&b)));
        let mut seen = vec![false; U];
        for &i in &order {
            assert!(!seen[i]);
            seen[i] = true;
        }
        let mut bands = Vec::new();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for band in order[FIRST..].rchunks_exact(GROUP) {
            for &r in band {
                lo = lo.min(data[r].0);
                hi = hi.max(data[r].0);
            }
            bands.push(Band {
                lo,
                hi,
                radius: data[band[0]].1,
            });
        }
        assert_eq!(bands.len() * GROUP, U - FIRST);
        let mut codes = Vec::with_capacity(U * 9);
        let mut factors = Vec::with_capacity(U * 9 / 8);
        for rows in order.chunks_exact(8) {
            for j in 0..9 {
                factors.push(std::array::from_fn(|k| h.unique_scales[rows[k] * 9 + j]));
                for g in 0..8 {
                    codes.push(std::array::from_fn(|k| {
                        h.packed[rows[k / 4] * 306 + j * 34 + 2 + g * 4 + k % 4]
                    }));
                }
            }
        }
        let ids = order.iter().map(|&i| p.first[i]).collect();
        Self {
            anchor,
            bands,
            order,
            codes,
            factors,
            ids,
            scores: vec![0.; U],
            scanned: U,
            upper: f64::INFINITY,
        }
    }
    #[inline]
    fn score(&mut self, q: &[Input; 9], begin: usize, end: usize) {
        let codes = &self.codes;
        let factors = &self.factors;
        assert!(end <= U && begin <= end && (end - begin) % 32 == 0 && begin % 8 == 0);
        if end == begin {
            return;
        }
        crate::split(&mut self.scores[begin..end], |offset, ys| unsafe {
            let ones = _mm256_set1_epi16(1);
            for (i, dst) in ys.chunks_exact_mut(8).enumerate() {
                let mut sum = _mm256_setzero_ps();
                for (j, b) in q.iter().enumerate() {
                    let k = ((begin + offset) / 8 + i) * 9 + j;
                    let mut a = _mm256_setzero_si256();
                    for g in 0..8 {
                        let v = _mm256_set1_epi32(std::ptr::read_unaligned(
                            b.q.as_ptr().add(g * 4).cast(),
                        ));
                        let w = _mm256_loadu_si256(codes[k * 8 + g].as_ptr().cast());
                        let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(v, w));
                        a = _mm256_add_epi32(a, _mm256_madd_epi16(pair, ones));
                    }
                    let scale =
                        _mm256_mul_ps(_mm256_loadu_ps(factors[k].as_ptr()), _mm256_set1_ps(b.d));
                    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(a), scale));
                }
                _mm256_storeu_ps(dst.as_mut_ptr(), sum);
            }
        });
    }
    pub fn pick(&mut self, x: &State) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        self.score(&q, 0, FIRST);
        let floor = self.scores[..FIRST]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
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
        self.score(&q, FIRST, count);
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
    pub fn audit(&self, p: &Packed) {
        let peak = p.scores[crate::best(&p.scores)];
        for (i, &r) in self.order.iter().enumerate() {
            if i < self.scanned {
                assert_eq!(self.scores[i].to_bits(), p.scores[r].to_bits());
            } else {
                assert!(
                    p.scores[r] as f64 <= self.upper && p.scores[r] < peak,
                    "discarded row {r}"
                );
            }
        }
    }
}
