// Auxiliary keys are time-major within a lane group. Store only the keys that
// are causally available. Incomplete groups are read from the ordinary cache.
pub struct Stripes(Vec<[[f32; 8]; D]>);
impl Stripes {
    pub fn new() -> Self {
        Self(vec![[[0.; 8]; D]; L * MAX / 8])
    }
    fn save(&mut self, base: usize, keys: &[State]) {
        let a = &mut self.0[base / 8];
        assert!(keys.len() == 8 && base % 8 == 0);
        for (j, dst) in a.iter_mut().enumerate() {
            for r in 0..8 {
                dst[r] = keys[r][j]
            }
        }
    }
    pub fn prefix(&mut self, c: &Cache) {
        for l in 0..L {
            for p in 0..c.pos / 8 {
                let b = l * MAX + p * 8;
                self.save(b, &c.key[b..b + 8]);
            }
        }
    }
}
#[inline(always)]
fn attend<const STRIPED: bool>(
    q: &State,
    k: &Cache,
    b: usize,
    t: usize,
    tiles: &Stripes,
    head: usize,
    dst: &mut [f32],
) {
    let h = head * H;
    let mut scores = [0f32; MAX];
    let n = t + 1;
    let den = (H as f32).sqrt();
    let complete = if STRIPED { n / 8 } else { 0 };
    for g in 0..complete {
        let tile = &tiles.0[b / 8 + g];
        let mut z = [0f32; 8];
        for j in 0..16 {
            let mut a = [0f32; 8];
            for offset in [0, 16, 32] {
                let idx = h + j + offset;
                for i in 0..8 {
                    a[i] += q[idx] * tile[idx][i];
                }
            }
            for i in 0..8 {
                z[i] += a[i];
            }
        }
        for i in 0..8 {
            scores[g * 8 + i] = z[i] / den;
        }
    }
    for p in complete * 8..n {
        scores[p] = dot(&q[h..h + H], &k.key[b + p][h..h + H]) / den;
    }
    let peak = scores[..n]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in &mut scores[..n] {
        *v = (*v - peak).exp();
        sum += *v;
    }
    let mut a = [0f32; H];
    for (p, &s) in scores[..n].iter().enumerate() {
        let w = s / sum;
        let v = &k.value[b + p][h..h + H];
        for i in 0..H {
            a[i] += w * v[i];
        }
    }
    dst.copy_from_slice(&a);
}
impl Fused<'_> {
    pub fn striped<const FINE: bool, const TEAM: bool, const STRIPED: bool>(
        &self,
        token: usize,
        kv: &mut Cache,
        table: &Table,
        first: &First,
        tiles: &mut Stripes,
    ) -> State {
        let t = kv.pos;
        assert!(t < MAX && token < VOC);
        let entry = if FINE {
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
            } else if FINE {
                integer::<3, { 3 * D }>(&layer.q, &norm(&x, &layer.an))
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
            let att: State = if FINE {
                integer::<3, D>(&layer.o, &a)
            } else if l == 0 {
                mul(&layer.o, &a)
            } else {
                tile(&layer.o, &a)
            };
            for i in 0..D {
                x[i] += att[i];
            }
            let u = norm(&x, &layer.fnorm);
            let gu: [f32; 2 * F] = if FINE {
                integer::<3, { 2 * F }>(&layer.gate, &u)
            } else {
                tile(&layer.gate, &u)
            };
            let g: [f32; F] = std::array::from_fn(|i| gu[i] / (1. + (-gu[i]).exp()) * gu[i + F]);
            let y: State = if FINE {
                integer::<3, D>(&layer.down, &g)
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
