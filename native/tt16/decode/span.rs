// Convert packed Fold back to per-candidate vectors once, then visit
// only the 32 winners of independent eight-row tournaments.
pub struct Span {
    proj: Vec<State>,
    offsets: Vec<Row>,
    bias: Row,
}
#[inline(always)]
fn reduce16(a: &State, b: &State) -> f32 {
    let mut lane = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for k in 0..8 {
            lane[k] += x[k] * y[k];
        }
    }
    lane.into_iter().sum()
}
fn centered16(mut r: Row) -> Row {
    let avg = r.iter().sum::<f32>() / 256.;
    for v in &mut r {
        *v -= avg;
    }
    r
}
impl Span {
    pub fn new(f: &Fold) -> Self {
        let mut proj = vec![[0.; 288]; 256];
        for i in 0..288 {
            let v = centered16(std::array::from_fn(|j| {
                f.codes[j / 8 * 72 + i / 4][(j % 8) * 4 + i % 4] as f32 * f.scale[j]
            }));
            for j in 0..256 {
                proj[j][i] = v[j];
            }
        }
        Self {
            proj,
            offsets: f.offset.iter().copied().map(centered16).collect(),
            bias: centered16(f.bias),
        }
    }
    pub fn choose(
        &self,
        f: &Fold,
        t: usize,
        e: &State,
        a: &State,
        fields: &compiler::Tables,
        h: &compiler::Trail,
    ) -> usize {
        let mut prior = fields.scores(3, h, None);
        let tmp;
        let off = if let Some(s) = self.offsets.get(f.map[t]) {
            s
        } else {
            tmp = centered16(project(e, &f.weighted));
            &tmp
        };
        let mut sq = 0.;
        for i in (1..96).step_by(4) {
            let v = e[3 * i + 1] + reduce16(&f.norm[i], a);
            sq += v * v;
        }
        let scale = 1. / (sq / 24. + 1e-5).sqrt();
        for b in 0..32 {
            let j = b * 8 + best(&prior[b * 8..b * 8 + 8]);
            let x = scale * (off[j] + reduce16(&self.proj[j], a)) + self.bias[j];
            for k in b * 8..b * 8 + 8 {
                if k != j {
                    prior[k] = f32::NEG_INFINITY;
                }
            }
            prior[j] += 0.42 * x;
        }
        fields.ids[best(&prior)]
    }
}
