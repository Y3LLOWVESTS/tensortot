impl Fused<'_> {
    pub fn trace31<const K: usize, const PROFILE: bool>(
        &self,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
        plan: &Plan,
        cost: &mut [u128; 6],
    ) -> [State; 7] {
        let mut timer = if PROFILE {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut lap = |i: usize| {
            if let Some(ref mut t) = timer {
                let now = std::time::Instant::now();
                cost[i] += (now - *t).as_nanos();
                *t = now;
            }
        };
        let t = kv.pos;
        assert!(t < MAX && tok < VOC);
        let entry = first.rows.get(first.map[tok]);
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e;
        } else {
            expand(&self.0.embedding[tok * 162..][..162], &mut x);
        }
        let mut trace = [[0.; D]; 7];
        trace[0] = norm(&x, &self.0.output);
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let strip = &plan.0[l];
            let qkv = if let (0, Some((_, p))) = (l, entry) {
                *p
            } else {
                let u = norm(&x, &layer.an);
                if K == 6 {
                    tandem::<1, { 3 * D }>(&layer.q, &u)
                } else if K == 1 || K == 5 {
                    strip.q.apply::<{ 3 * D }, true>(&u)
                } else {
                    tandem::<3, { 3 * D }>(&layer.q, &u)
                }
            };
            lap(0);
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
            lap(1);
            let a = if K == 6 {
                tandem::<1, D>(&layer.o, &tmp[..D])
            } else if K == 1 || K == 5 {
                strip.o.apply::<D, true>(&tmp[..D])
            } else {
                tandem::<3, D>(&layer.o, &tmp[..D])
            };
            for i in 0..D {
                x[i] += a[i];
            }
            lap(2);
            let u = norm(&x, &layer.fnorm);
            let word = K == 1 || K == 2 || K == 5 || (K == 3 && l >= 3);
            let g = if K == 6 {
                tandem::<1, { 2 * F }>(&layer.gate, &u)
            } else if word {
                strip.g.apply::<{ 2 * F }, true>(&u)
            } else {
                tandem::<3, { 2 * F }>(&layer.gate, &u)
            };
            lap(3);
            let a: [f32; F] = if K >= 4 {
                activate(&g)
            } else {
                std::array::from_fn(|i| g[i] / (1. + (-g[i]).exp()) * g[i + F])
            };
            lap(4);
            let y = if K == 6 {
                tandem::<1, D>(&layer.down, &a)
            } else if word {
                strip.d.apply::<D, true>(&a)
            } else {
                tandem::<3, D>(&layer.down, &a)
            };
            for i in 0..D {
                x[i] += y[i];
            }
            lap(5);
            trace[l + 1] = norm(&x, &self.0.output);
        }
        kv.pos += 1;
        trace
    }
}
