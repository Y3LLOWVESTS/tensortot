// Comparison adapter. Same dot, same KV positions, fewer synchronous dispatches.
impl Matrix {
    fn append(&mut self, rhs: &mut Self) {
        self.data.append(&mut rhs.data);
        self.scales.append(&mut rhs.scales);
    }
}
pub struct Fused<'a>(Decoder<'a>);
impl<'a> Fused<'a> {
    pub fn new(m: &'a Model) -> Self {
        let mut d = Decoder::new(m);
        for l in &mut d.layers {
            l.q.append(&mut l.k);
            l.q.append(&mut l.v);
            l.gate.append(&mut l.up);
        }
        Self(d)
    }
    pub fn step(&self, token: usize, kv: &mut Cache) -> State {
        self.0.fused::<false>(token, kv, |_, _, _, _| {})
    }
    pub fn trace(
        &self,
        token: usize,
        kv: &mut Cache,
        capture: impl FnMut(usize, &State, &[f32; F], &[f32; F]),
    ) -> State {
        self.0.fused::<true>(token, kv, capture)
    }
    pub fn pair(&self, l: usize, x: &State) -> [f32; F * 2] {
        mul(&self.0.layers[l].gate, x)
    }
}
impl Decoder<'_> {
    pub fn fused<const TRACE: bool>(
        &self,
        token: usize,
        kv: &mut Cache,
        mut observe: impl FnMut(usize, &State, &[f32; F], &[f32; F]),
    ) -> State {
        let t = kv.pos;
        assert!(t < MAX && token < VOC);
        let mut x = [0.; D];
        let stride = D / 32 * 18;
        expand(
            &self.embedding[token * stride..(token + 1) * stride],
            &mut x,
        );
        for (l, layer) in self.layers.iter().enumerate() {
            let base = l * MAX;
            let xn = norm(&x, &layer.an);
            let qkv: [f32; D * 3] = mul(&layer.q, &xn);
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut k: State = qkv[D..D * 2].try_into().unwrap();
            for z in [&mut q, &mut k] {
                for pair in z
                    .chunks_exact_mut(H)
                    .flat_map(|v| v.chunks_exact_mut(2).enumerate())
                {
                    let (i, p) = pair;
                    let (s, c) = self.rot[t][i];
                    (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
                }
            }
            kv.key[base + t] = k;
            kv.value[base + t] = qkv[D * 2..].try_into().unwrap();
            let mut a = [0.; D];
            for h in (0..D).step_by(H) {
                let mut scores = [0.; MAX];
                let mut peak = f32::NEG_INFINITY;
                for (p, v) in scores[..=t].iter_mut().enumerate() {
                    *v = dot(&q[h..h + H], &kv.key[base + p][h..h + H]) / (H as f32).sqrt();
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
                        a[i] += weight * kv.value[base + p][i];
                    }
                }
            }
            let att: State = mul(&layer.o, &a);
            for i in 0..D {
                x[i] += att[i];
            }
            let n = norm(&x, &layer.fnorm);
            let gu: [f32; 2 * F] = mul(&layer.gate, &n);
            let mut gate: [f32; F] = gu[..F].try_into().unwrap();
            let up: &[f32; F] = gu[F..].try_into().unwrap();
            if TRACE {
                observe(l, &n, &gate, up);
            }
            for i in 0..F {
                gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
            }
            let down: State = mul(&layer.down, &gate);
            for i in 0..D {
                x[i] += down[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.output)
    }
}
