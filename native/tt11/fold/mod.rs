use super::*;
use std::arch::x86_64::*;
type Row = [f32; 256];
pub struct Fold {
    pub first: model::First,
    map: Vec<usize>,
    offset: Vec<Row>,
    weighted: Vec<Row>,
    norm: Vec<State>,
    bias: Row,
    scale: Row,
    codes: Vec<[i8; 32]>,
    ids: [usize; 256],
}
fn project(e: &State, w: &[Row]) -> Row {
    let mut scores = [0.; 256];
    for (&x, v) in e.iter().zip(w) {
        for j in 0..256 {
            scores[j] += x * v[j];
        }
    }
    scores
}
impl Fold {
    pub fn new(l: &Lab, d: &head::Direct) -> Self {
        let (o, g) = l.dense.output_geometry();
        let mut weighted = d.weights()[..288].to_vec();
        for (w, s) in weighted.iter_mut().zip(g) {
            for v in w {
                *v *= s;
            }
        }
        let mut ids = l.short.tokens().to_vec();
        ids.extend(d.tokens());
        ids.sort();
        ids.dedup();
        let first = model::First::new(&l.panels, &ids);
        let mut map = vec![usize::MAX; 32000];
        let mut offset = Vec::new();
        for &t in &ids {
            map[t] = offset.len();
            offset.push(project(&first.embedding(t), &weighted));
        }
        let mut folded = vec![[0f32; 256]; 288];
        for (i, row) in o.iter().enumerate() {
            for (r, &z) in folded.iter_mut().zip(row) {
                for j in 0..256 {
                    r[j] += z * weighted[i][j];
                }
            }
        }
        let scale: Row = std::array::from_fn(|j| {
            folded.iter().map(|w| w[j].abs()).fold(1e-12f32, f32::max) / 64.
        });
        let mut codes = Vec::new();
        for j in (0..256).step_by(8) {
            for group in folded.chunks_exact(4) {
                codes.push(std::array::from_fn(|k| {
                    (group[k % 4][j + k / 4] / scale[j + k / 4])
                        .round()
                        .clamp(-64., 64.) as i8
                }));
            }
        }
        let norm = (0..96).map(|i| o[i * 3 + 1]).collect();
        Self {
            first,
            map,
            offset,
            weighted,
            norm,
            bias: d.weights()[288],
            scale,
            codes,
            ids: *d.tokens(),
        }
    }
    fn scores(&self, token: usize, e: &State, a: &State) -> Row {
        let mut base = self
            .offset
            .get(self.map[token])
            .copied()
            .unwrap_or_else(|| project(e, &self.weighted));
        let mut square = 0.;
        for (i, w) in self.norm.iter().enumerate() {
            let mut z = [0f32; 8];
            for (x, y) in w.chunks_exact(8).zip(a.chunks_exact(8)) {
                for j in 0..8 {
                    z[j] += x[j] * y[j];
                }
            }
            let v = e[3 * i + 1] + z.iter().sum::<f32>();
            square += v * v;
        }
        let rms = (square / 96. + 1e-5).sqrt();
        let peak = a.iter().fold(1e-12f32, |m, x| m.max(x.abs()));
        let dx = peak / 127.;
        let inv = dx.recip();
        let q: [i8; 288] = a.map(|v| (v * inv).round().clamp(-127., 127.) as i8);
        assert_eq!(self.codes.len(), 32 * 72);
        for (g, bank) in self.codes.chunks_exact(72).enumerate() {
            // abs(weight)<=64 and abs(x)<=127, so adjacent products never saturate.
            unsafe {
                let mut sum = _mm256_setzero_si256();
                let ones = _mm256_set1_epi16(1);
                for (i, w) in bank.iter().enumerate() {
                    let x =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q.as_ptr().add(4 * i).cast()));
                    let w = _mm256_loadu_si256(w.as_ptr().cast());
                    let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pair, ones));
                }
                let mut vals = [0i32; 8];
                _mm256_storeu_si256(vals.as_mut_ptr().cast(), sum);
                for k in 0..8 {
                    let j = 8 * g + k;
                    base[j] = (base[j] + vals[k] as f32 * dx * self.scale[j]) / rms + self.bias[j];
                }
            }
        }
        base
    }
    pub fn pick(&self, l: &Lab, t: usize, kv: &mut Cache) -> (usize, f32) {
        let (e, a) = l.panels.context(t, kv, &self.first, &l.tiles);
        let scores = self.scores(t, &e, &a);
        let j = best(&scores);
        let runner = scores
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != j)
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        (self.ids[j], scores[j] - runner)
    }
}
