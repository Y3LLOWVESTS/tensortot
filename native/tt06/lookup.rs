// Layer zero's pre-rotation projection is a pure function of the input token.
// Cache only a calibration-selected vocabulary. Compute every miss on demand.
type InputRow = (State, [f32; 3 * D]);
pub struct Table {
    slot: Vec<usize>,
    rows: Vec<InputRow>,
}
impl Table {
    pub fn new(d: &Fused, ids: &[usize]) -> Self {
        let mut slot = vec![usize::MAX; VOC];
        let mut rows = Vec::with_capacity(ids.len());
        for &id in ids {
            slot[id] = rows.len();
            rows.push(d.input_row(id));
        }
        Self { slot, rows }
    }
    pub fn contains(&self, id: usize) -> bool {
        self.slot[id] != usize::MAX
    }
}
impl Fused<'_> {
    fn input_row(&self, id: usize) -> InputRow {
        let mut x = [0.; D];
        let stride = D / 32 * 18;
        expand(&self.0.embedding[id * stride..][..stride], &mut x);
        let first = &self.0.layers[0];
        let qkv = mul(&first.q, &norm(&x, &first.an));
        (x, qkv)
    }
    pub fn cached<const EARLY: bool>(&self, token: usize, kv: &mut Cache, table: &Table) -> State {
        let t = kv.pos;
        assert!(t < MAX);
        let first = &self.0.layers[0];
        let tmp;
        let (x, qkv) = match table.rows.get(table.slot[token]) {
            Some(row) => row,
            None => {
                tmp = self.input_row(token);
                &tmp
            }
        };
        let mut x = *x;
        let mut q: State = qkv[..D].try_into().unwrap();
        let mut k: State = qkv[D..D * 2].try_into().unwrap();
        for z in [&mut q, &mut k] {
            for pair in z
                .chunks_exact_mut(H)
                .flat_map(|v| v.chunks_exact_mut(2).enumerate())
            {
                let (i, p) = pair;
                let (s, c) = self.0.rot[t][i];
                (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
            }
        }
        kv.key[t] = k;
        kv.value[t] = qkv[D * 2..].try_into().unwrap();
        let mut a = [0.; D];
        for h in (0..D).step_by(H) {
            let mut scores = [0.; MAX];
            let mut peak = f32::NEG_INFINITY;
            for (p, v) in scores[..=t].iter_mut().enumerate() {
                *v = dot(&q[h..h + H], &kv.key[p][h..h + H]) / (H as f32).sqrt();
                peak = peak.max(*v);
            }
            let mut sum = 0.;
            for v in &mut scores[..=t] {
                *v = (*v - peak).exp();
                sum += *v;
            }
            for (p, v) in scores[..=t].iter().enumerate() {
                let weight = v / sum;
                for i in h..h + H {
                    a[i] += weight * kv.value[p][i];
                }
            }
        }
        let att: State = mul(&first.o, &a);
        for i in 0..D {
            x[i] += att[i];
        }
        if EARLY {
            kv.pos += 1;
            return norm(&x, &self.0.output);
        }
        let n = norm(&x, &first.fnorm);
        let pair: [f32; 2 * F] = tile(&first.gate, &n);
        let z: [f32; F] = std::array::from_fn(|i| pair[i] / (1. + (-pair[i]).exp()) * pair[i + F]);
        let down: State = tile(&first.down, &z);
        for i in 0..D {
            x[i] += down[i];
        }
        self.0.fused::<1>(token, kv, 1, Some(x), |_, _, _, _, _| {})
    }
}
