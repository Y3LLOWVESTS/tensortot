// P controls attention precision. G controls the feed-forward projections.
// G=0 stops after the first attention. G=4 uses LAST digits in the first half
// and two thereafter. Other full runs use LAST digits in the final layer.
impl Fused<'_> {
    pub fn resume<const P: usize, const G: usize, const LAST: usize>(
        &self,
        token: usize,
        kv: &mut Cache,
        table: &Table,
        first: &First,
        tiles: &mut Stripes,
        mut hint: impl FnMut(&State),
    ) -> State {
        let t = kv.pos;
        const TEAM: bool = true;
        const STRIPED: bool = false;
        assert!(t < MAX && token < VOC);
        let entry = if P == 1 || P == 2 {
            None
        } else if P > 0 {
            first.rows.get(first.map[token])
        } else {
            table.rows.get(table.slot[token])
        };
        let mut x = [0.; D];
        if let Some((e, _)) = entry {
            x = *e;
        } else {
            let stride = D / 32 * 18;
            expand(&self.0.embedding[token * stride..][..stride], &mut x);
        }
        for (l, layer) in self.0.layers.iter().enumerate() {
            let b = l * MAX;
            let qkv = if let (0, Some((_, q))) = (l, entry) {
                *q
            } else if P > 0 {
                integer::<P, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
            } else if l == 0 {
                mul(&layer.q, &norm(&x, &layer.an))
            } else {
                tile(&layer.q, &norm(&x, &layer.an))
            };
            let mut q: State = qkv[..D].try_into().unwrap();
            let mut key: State = qkv[D..2 * D].try_into().unwrap();
            for z in [&mut q, &mut key] {
                for (i, p) in z
                    .chunks_exact_mut(H)
                    .flat_map(|v| v.chunks_exact_mut(2).enumerate())
                {
                    let (s, c) = self.0.rot[t][i];
                    (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
                }
            }
            kv.key[b + t] = key;
            kv.value[b + t] = qkv[2 * D..].try_into().unwrap();
            if STRIPED && (t + 1) % 8 == 0 {
                tiles.save(b + t - 7, &kv.key[b + t - 7..=b + t]);
            }
            let mut a = [0.; D];
            if TEAM && t >= 15 {
                let mut z = [0.; 8 * H];
                crate::split(&mut z, |start, ys| {
                    for (i, out) in ys.chunks_exact_mut(H).enumerate() {
                        let h = start / H + i;
                        if h < 6 {
                            attend::<STRIPED>(&q, kv, b, t, tiles, h, out);
                        }
                    }
                });
                a.copy_from_slice(&z[..D]);
            } else {
                for (h, out) in a.chunks_exact_mut(H).enumerate() {
                    attend::<STRIPED>(&q, kv, b, t, tiles, h, out);
                }
            }
            let att: State = if P > 0 {
                integer::<P, D>(&layer.o, &a)
            } else if l == 0 {
                mul(&layer.o, &a)
            } else {
                tile(&layer.o, &a)
            };
            for i in 0..D {
                x[i] += att[i];
            }
            if G == 0 {
                kv.pos += 1;
                return norm(&x, &self.0.output);
            }
            if l == 0 {
                hint(&norm(&x, &self.0.output));
            }
            let u = norm(&x, &layer.fnorm);
            let gu: [f32; 2 * F] = if P > 0 {
                if (G == 4 && l < 3) || (G != 4 && l == L - 1) {
                    integer::<LAST, { 2 * F }>(&layer.gate, &u)
                } else if G == 4 {
                    integer::<2, { 2 * F }>(&layer.gate, &u)
                } else {
                    integer::<G, { 2 * F }>(&layer.gate, &u)
                }
            } else {
                tile(&layer.gate, &u)
            };
            let g: [f32; F] = std::array::from_fn(|i| gu[i] / (1. + (-gu[i]).exp()) * gu[i + F]);
            let y: State = if P > 0 {
                if (G == 4 && l < 3) || (G != 4 && l == L - 1) {
                    integer::<LAST, D>(&layer.down, &g)
                } else if G == 4 {
                    integer::<2, D>(&layer.down, &g)
                } else {
                    integer::<G, D>(&layer.down, &g)
                }
            } else {
                tile(&layer.down, &g)
            };
            for i in 0..D {
                x[i] += y[i];
            }
        }
        kv.pos += 1;
        norm(&x, &self.0.output)
    }
}
impl Cache {
    pub fn fork(&self) -> Self {
        Self {
            pos: self.pos,
            key: self.key.clone(),
            value: self.value.clone(),
        }
    }
}
