// Export only the original (non-panelled) Fused matrices.
pub struct Image {
    pub embeds: Vec<f32>,
    pub norms: Vec<f32>,
    pub rot: Vec<f32>,
    pub expanded: Vec<f32>,
    pub digits: Vec<u8>,
    pub scales: Vec<f32>,
}
impl Fused<'_> {
    pub fn image02(&self) -> Image {
        let mut embeds = vec![0.; VOC * D];
        expand(self.0.embedding, &mut embeds);
        let mut norms = vec![];
        let mut rot = vec![];
        let mut expanded = vec![];
        let mut digits = vec![];
        let mut scales = vec![];
        for l in &self.0.layers {
            norms.extend_from_slice(&l.an);
            norms.extend_from_slice(&l.fnorm);
            for (mat, len) in [
                (&l.q, 3 * D * D),
                (&l.o, D * D),
                (&l.gate, 2 * F * D),
                (&l.down, D * F),
            ] {
                assert_eq!(mat.data.len(), len / 32 * 18);
                let off = expanded.len();
                expanded.resize(off + len, 0.);
                expand(&mat.data, &mut expanded[off..]);
                for b in mat.data.chunks_exact(18) {
                    digits.extend_from_slice(&b[2..]);
                    scales.push(scale(b));
                }
            }
        }
        norms.extend_from_slice(&self.0.output);
        for p in &self.0.rot {
            for &(s, c) in p {
                rot.extend_from_slice(&[s, c]);
            }
        }
        assert_eq!(
            (rot.len(), norms.len(), expanded.len()),
            (128 * 48, 13 * 288, 5971968)
        );
        Image {
            embeds,
            norms,
            rot,
            expanded,
            digits,
            scales,
        }
    }
}
impl Cache {
    pub fn drift02(&self, kv: &[f32], pos: usize) -> [f32; 6] {
        assert_eq!(kv.len(), 2 * MAX * L * D);
        assert!(pos <= self.pos);
        let mut delta = [0f32; 6];
        for (bank, data) in [&self.key, &self.value].into_iter().enumerate() {
            for layer in 0..L {
                for t in 0..pos {
                    let start = ((bank * L + layer) * MAX + t) * D;
                    for (i, &x) in data[layer * MAX + t].iter().enumerate() {
                        let y = kv[start + i];
                        assert!(
                            x.is_finite() && y.is_finite(),
                            "Nonfinite or missing KV at {layer}/{t}/{i}"
                        );
                        delta[layer] = delta[layer].max((x - y).abs());
                    }
                }
            }
        }
        delta
    }
}

impl Fused<'_> {
    // Stateless layer-zero QKV only. No context, rotary position, or answer history.
    pub fn hot05(&self, first: &First) -> (Vec<u32>, Vec<f32>) {
        let mut map = vec![u32::MAX; VOC];
        let mut data = Vec::new();
        for (id, &index) in first.map.iter().enumerate() {
            if index == usize::MAX {
                continue;
            }
            let mut x = [0.; D];
            let stride = D / 32 * 18;
            expand(&self.0.embedding[id * stride..(id + 1) * stride], &mut x);
            let q: [f32; 3 * D] = mul(&self.0.layers[0].q, &norm(&x, &self.0.layers[0].an));
            map[id] = (data.len() / (3 * D)) as u32;
            data.extend_from_slice(&q);
        }
        assert!(!data.is_empty() && data.iter().all(|x| x.is_finite()));
        (map, data)
    }
}

// Real-weight adapter. Each candidate follows the same token prefix with its
// own evolving cache. Approximations never change the gold cache.
impl Fused<'_> {
    pub fn embedding08(&self, id: usize) -> State {
        let mut x = [0.; D];
        let n = D / 32 * 18;
        expand(&self.0.embedding[n * id..n * (id + 1)], &mut x);
        x
    }
    pub fn attention08(&self, x: State, l: usize, kv: &Cache) -> (State, State, State) {
        let t = kv.pos;
        let w = &self.0.layers[l];
        let qkv: [f32; 3 * D] = mul(&w.q, &norm(&x, &w.an));
        let mut q: State = qkv[..D].try_into().unwrap();
        let mut k: State = qkv[D..2 * D].try_into().unwrap();
        let value: State = qkv[2 * D..].try_into().unwrap();
        for z in [&mut q, &mut k] {
            for head in z.chunks_exact_mut(H) {
                for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(&self.0.rot[t]) {
                    (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c);
                }
            }
        }
        let mut a = [0.; D];
        for h in (0..D).step_by(H) {
            let mut logits = [0.; MAX];
            let mut peak = f32::NEG_INFINITY;
            for pos in 0..=t {
                let key = if pos == t { &k } else { &kv.key[l * MAX + pos] };
                logits[pos] = dot(&q[h..h + H], &key[h..h + H]) / (H as f32).sqrt();
                peak = peak.max(logits[pos]);
            }
            let mut sum = 0.;
            for p in &mut logits[..=t] {
                *p = (*p - peak).exp();
                sum += *p;
            }
            for pos in 0..=t {
                let weight = logits[pos] / sum;
                let val = if pos == t {
                    &value
                } else {
                    &kv.value[l * MAX + pos]
                };
                for j in h..h + H {
                    a[j] += weight * val[j];
                }
            }
        }
        let att: State = mul(&w.o, &a);
        (att, k, value)
    }
    pub fn ffn08(&self, middle: State, l: usize) -> State {
        let w = &self.0.layers[l];
        let gu: [f32; 2 * F] = mul(&w.gate, &norm(&middle, &w.fnorm));
        let hidden: [f32; F] = std::array::from_fn(|i| gu[i] / (1. + (-gu[i]).exp()) * gu[i + F]);
        let down: State = mul(&w.down, &hidden);
        down
    }
    pub fn finish08(&self, x: &State) -> State {
        norm(x, &self.0.output)
    }
}
impl Cache {
    pub fn append08(&mut self, layer: usize, key: State, value: State) {
        self.key[layer * MAX + self.pos] = key;
        self.value[layer * MAX + self.pos] = value;
        if layer + 1 == L {
            self.pos += 1;
        }
    }
    pub fn same08(&self, other: &Self) -> usize {
        let t = self.pos - 1;
        assert_eq!(self.pos, other.pos);
        (0..L)
            .filter(|l| {
                let n = l * MAX + t;
                self.key[n].map(f32::to_bits) == other.key[n].map(f32::to_bits)
                    && self.value[n].map(f32::to_bits) == other.value[n].map(f32::to_bits)
            })
            .count()
    }
}
