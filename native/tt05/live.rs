impl Decoder<'_> {
    fn routed(
        &self,
        token: usize,
        kv: &mut Cache,
        mut predict: impl FnMut(usize, &State) -> Option<State>,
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
            if let Some(y) = predict(l, &n) {
                for i in 0..D {
                    x[i] += y[i];
                }
                continue;
            }
            let gu: [f32; 2 * F] = mul(&layer.gate, &n);
            let mut gate: [f32; F] = gu[..F].try_into().unwrap();
            let up: &[f32; F] = gu[F..].try_into().unwrap();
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
impl Fused<'_> {
    pub fn routed(
        &self,
        t: usize,
        kv: &mut Cache,
        f: impl FnMut(usize, &State) -> Option<State>,
    ) -> State {
        self.0.routed(t, kv, f)
    }
}
