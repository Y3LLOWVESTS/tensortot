impl Packed {
    pub fn token16(&self, r: usize) -> usize {
        self.first[r]
    }
}
impl Envelope {
    // Empirical exception trigger. The band search is still charged on a miss.
    pub fn tail16(&self, p: &Packed) -> f32 {
        let origin = self.order[..FIRST]
            .iter()
            .map(|&r| p.scores[r])
            .sum::<f32>()
            / FIRST as f32;
        self.order[FIRST..]
            .iter()
            .map(|&r| p.scores[r])
            .fold(f32::NEG_INFINITY, f32::max)
            - origin
    }
    pub fn quick16(&mut self, x: &State, ceil: f32) -> Option<usize> {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        self.score(&q, 0, FIRST);
        let mut id = usize::MAX;
        let mut peak = f32::NEG_INFINITY;
        let mut sum = 0.;
        for i in 0..FIRST {
            let s = self.scores[i];
            sum += s;
            if s > peak || (s == peak && self.ids[i] < id) {
                peak = s;
                id = self.ids[i];
            }
        }
        (peak > sum / FIRST as f32 + ceil + 0.10).then_some(id)
    }
}
const SEED16: usize = 1536;
pub struct Screen16 {
    prefix: Envelope,
    cut: f32,
}
fn moments16(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut s = 0.;
    let mut q = 0.;
    for a in values {
        s += a;
        q += a * a;
    }
    let u = s / FIRST as f32;
    (u, (q / FIRST as f32 - u * u).max(1e-8).sqrt())
}
impl Envelope {
    pub fn update16(&self, p: &Packed, hi: &mut [f32]) {
        let (m, s) = moments16(self.order[..FIRST].iter().map(|&j| p.scores[j]));
        for (r, &v) in hi.iter_mut().zip(&p.scores) {
            *r = r.max((v - m) / s);
        }
    }
}
impl Screen16 {
    pub fn make(h: &Head, p: &Packed, e: &Envelope, hi: &[f32]) -> Self {
        let mut order = e.order.clone();
        order[FIRST..].sort_unstable_by(|&a, &b| hi[b].total_cmp(&hi[a]).then(a.cmp(&b)));
        let cut = hi[order[SEED16]] + 0.35;
        let mut codes = Vec::new();
        let mut factors = Vec::new();
        for rows in order[..SEED16].chunks_exact(8) {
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
        println!("Compiled head | {SEED16} rows | empirical cutoff {cut:.4}");
        Self {
            cut,
            prefix: Envelope {
                anchor: e.anchor,
                bands: vec![],
                order,
                codes,
                factors,
                ids,
                scores: vec![0.; SEED16],
                scanned: 0,
                upper: 0.,
            },
        }
    }
    pub fn pick(&mut self, x: &State) -> Option<usize> {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[32 * j..][..32]));
        self.prefix.score(&q, 0, SEED16);
        let e = &self.prefix;
        let (m, s) = moments16(e.scores[..FIRST].iter().copied());
        let mut id = usize::MAX;
        let mut peak = f32::NEG_INFINITY;
        for (i, &v) in e.scores.iter().enumerate() {
            if v > peak || (v == peak && e.ids[i] < id) {
                peak = v;
                id = e.ids[i];
            }
        }
        (peak > m + s * self.cut).then_some(id)
    }
}
