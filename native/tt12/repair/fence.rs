impl Fused<'_> {
    pub fn fence<const PREFILL: bool>(
        &self,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
        checkpoint: &mut State,
    ) -> State {
        let t = kv.pos;
        assert!(t < MAX && tok < VOC);
        let entry = first.rows.get(first.map[tok]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e;
        } else {
            expand(&self.0.embedding[tok * 162..][..162], &mut x);
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let qkv = if let (0, Some((_, p))) = (l, entry) {
                *p
            } else {
                tandem::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
            };
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut key: State = qkv[D..D * 2].try_into().unwrap();
            for v in [&mut q, &mut key] {
                for (j, z) in v
                    .chunks_exact_mut(H)
                    .flat_map(|a| a.chunks_exact_mut(2).enumerate())
                {
                    let (s, c) = self.0.rot[t][j];
                    (z[0], z[1]) = (z[0] * c - z[1] * s, z[0] * s + z[1] * c);
                }
            }
            kv.key[b + t] = key;
            kv.value[b + t].copy_from_slice(&qkv[2 * D..]);
            let mut tmp = [0.; 8 * H];
            if t < 15 {
                for (i, h) in tmp[..D].chunks_exact_mut(H).enumerate() {
                    attend::<false>(&q, kv, b, t, tiles, i, h);
                }
            } else {
                crate::split(&mut tmp, |start, part| {
                    for (j, h) in part.chunks_exact_mut(H).enumerate() {
                        let i = start / H + j;
                        if i < 6 {
                            attend::<false>(&q, kv, b, t, tiles, i, h);
                        }
                    }
                });
            }
            let a = tandem::<3, D>(&layer.o, &tmp[..D]);
            for i in 0..D {
                x[i] += a[i];
            }
            if l == 5 {
                if PREFILL {
                    break;
                }
                *checkpoint = x;
            }
            let u = norm(&x, &layer.fnorm);
            let g = if l == 5 {
                tandem::<2, { 2 * F }>(&layer.gate, &u)
            } else {
                tandem::<3, { 2 * F }>(&layer.gate, &u)
            };
            let a: [f32; F] = std::array::from_fn(|i| g[i] / (1. + (-g[i]).exp()) * g[i + F]);
            let y = if l == 5 {
                tandem::<2, D>(&layer.down, &a)
            } else {
                tandem::<3, D>(&layer.down, &a)
            };
            for i in 0..D {
                x[i] += y[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
    pub fn resume_last(&self, mut x: State) -> State {
        let layer = &self.0.layers[5];
        let g = tandem::<3, { 2 * F }>(&layer.gate, &norm(&x, &layer.fnorm));
        let a: [f32; F] = std::array::from_fn(|i| g[i] / (1. + (-g[i]).exp()) * g[i + F]);
        let y = tandem::<3, D>(&layer.down, &a);
        for i in 0..D {
            x[i] += y[i];
        }
        norm(&x, &self.0.output)
    }
}
