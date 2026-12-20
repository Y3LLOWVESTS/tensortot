impl Fused<'_> {
    pub fn evolve<const TRACE: bool>(
        &self,
        tok: usize,
        kv: &mut Cache,
        first: &First,
        tiles: &Stripes,
        mode: crate::study::Mode,
        fields: &[crate::waves::Map],
        memory: &mut crate::waves::History,
        cost: &mut [u128; 6],
        mut tap: impl FnMut(usize, &State, &State),
    ) -> State {
        use crate::study::Mode::*;
        let mut timer = std::time::Instant::now();
        let mut lap = |i: usize| {
            if TRACE {
                let now = std::time::Instant::now();
                cost[i] += (now - timer).as_nanos();
                timer = now;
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
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let paired = matches!(mode, Joint | Duet | Anchor | Triple);
            let spin = matches!(
                mode,
                Spin | Duet
                    | Anchor
                    | Triple
                    | Ramp
                    | Bend
                    | Cubic
                    | Fine
                    | Safe
                    | Q2
                    | O2
                    | G2
                    | D2
                    | Att2
                    | Ffn2
            );
            let qkv = if let (0, Some((_, p))) = (l, entry) {
                *p
            } else {
                let u = norm(&x, &layer.an);
                match mode {
                    Anchor if l < 3 => tandem::<3, { 3 * D }>(&layer.q, &u),
                    Byte => tandem::<1, { 3 * D }>(&layer.q, &u),
                    Two | Joint | Spin | Duet | Anchor | Ramp | Bend | Cubic | Q2 | Att2 => {
                        tandem::<2, { 3 * D }>(&layer.q, &u)
                    }
                    _ => tandem::<3, { 3 * D }>(&layer.q, &u),
                }
            };
            lap(0);
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut key: State = qkv[D..D * 2].try_into().unwrap();
            if spin {
                rotary(&mut q, &mut key, &self.0.rot[t]);
            } else {
                for v in [&mut q, &mut key] {
                    for (j, z) in v
                        .chunks_exact_mut(H)
                        .flat_map(|a| a.chunks_exact_mut(2).enumerate())
                    {
                        let (s, c) = self.0.rot[t][j];
                        (z[0], z[1]) = (z[0] * c - z[1] * s, z[0] * s + z[1] * c);
                    }
                }
            }
            kv.key[b + t] = key;
            kv.value[b + t].copy_from_slice(&qkv[2 * D..]);
            let mut tmp = [0.; 8 * H];
            if t < 15 {
                for (i, h) in tmp[..D].chunks_exact_mut(H).enumerate() {
                    if spin {
                        match mode {
                            Ramp => lanes::<1>(&q, kv, b, t, i, h),
                            Bend => lanes::<2>(&q, kv, b, t, i, h),
                            Cubic | Safe => lanes::<3>(&q, kv, b, t, i, h),
                            _ => lanes::<0>(&q, kv, b, t, i, h),
                        }
                    } else {
                        attend::<false>(&q, kv, b, t, tiles, i, h);
                    }
                }
            } else {
                crate::split(&mut tmp, |start, part| {
                    for (j, h) in part.chunks_exact_mut(H).enumerate() {
                        let i = start / H + j;
                        if i < 6 {
                            if spin {
                                match mode {
                                    Ramp => lanes::<1>(&q, kv, b, t, i, h),
                                    Bend => lanes::<2>(&q, kv, b, t, i, h),
                                    Cubic | Safe => lanes::<3>(&q, kv, b, t, i, h),
                                    _ => lanes::<0>(&q, kv, b, t, i, h),
                                }
                            } else {
                                attend::<false>(&q, kv, b, t, tiles, i, h);
                            }
                        }
                    }
                });
            }
            lap(1);

            let a = match mode {
                Byte => tandem::<1, D>(&layer.o, &tmp[..D]),
                Two | Joint | Spin | Duet | Anchor | Ramp | Bend | Cubic | O2 | Att2 => {
                    tandem::<2, D>(&layer.o, &tmp[..D])
                }
                _ => tandem::<3, D>(&layer.o, &tmp[..D]),
            };
            for i in 0..D {
                x[i] += a[i];
            }
            lap(2);
            let u = norm(&x, &layer.fnorm);
            let predicted = match mode {
                Flow | Scramble => Some(fields[l].live(mode, &u, &mut memory.prev[l], t)),
                Orbit | Shuffled | Linear => Some(fields[l].estimate(mode, &u)),
                LastWave if l == 5 => Some(fields[l].estimate(Orbit, &u)),
                Replay | Slope => memory.predict(l, tok, &u, mode),
                _ => None,
            };
            let y = if let Some(y) = predicted {
                lap(3);
                y
            } else {
                let second = matches!(
                    mode,
                    Two | Feed | Spin | Joint | Duet | Anchor | Ramp | Bend | Cubic
                ) || (mode == Late && l >= 3);
                let hidden = if paired {
                    if second {
                        paired_gate::<2>(&layer.gate, &u)
                    } else {
                        paired_gate::<3>(&layer.gate, &u)
                    }
                } else {
                    let g = if mode == Byte {
                        tandem::<1, { 2 * F }>(&layer.gate, &u)
                    } else if second || matches!(mode, G2 | Ffn2) {
                        tandem::<2, { 2 * F }>(&layer.gate, &u)
                    } else {
                        tandem::<3, { 2 * F }>(&layer.gate, &u)
                    };
                    lap(3);
                    match mode {
                        Ramp => bend::<1>(&g),
                        Bend => bend::<2>(&g),
                        Cubic | Safe => bend::<3>(&g),
                        _ => activate(&g),
                    }
                };
                lap(4);
                if mode == Byte {
                    tandem::<1, D>(&layer.down, &hidden)
                } else if second || matches!(mode, D2 | Ffn2) {
                    tandem::<2, D>(&layer.down, &hidden)
                } else {
                    tandem::<3, D>(&layer.down, &hidden)
                }
            };
            if matches!(mode, Replay | Slope) && predicted.is_none() {
                memory.record(l, tok, u, y);
            }
            for i in 0..D {
                x[i] += y[i];
            }
            lap(5);
            tap(l, &u, &y);
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
}
