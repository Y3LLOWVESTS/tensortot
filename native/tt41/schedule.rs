// Measured before looking at scored prompts.
#[derive(Default)]
struct Pilot41 {
    v: [[Vec<u128>; 4]; 2],
}
impl Pilot41 {
    fn add(&mut self, p: usize, k: usize, ns: u128) {
        self.v[p][k].push(ns)
    }
    fn select(&mut self, name: &str, arms: usize, log: &mut String) -> (u8, u8) {
        let mut sum = [[0u128; 2]; 4];
        let mut med = sum;
        for p in 0..2 {
            for k in 0..arms {
                let v = &mut self.v[p][k];
                assert!(!v.is_empty());
                v.sort_unstable();
                sum[k][p] = v.iter().sum();
                let n = v.len();
                med[k][p] = (v[(n - 1) / 2] + v[n / 2]) / 2;
            }
        }
        let qualifies = |a: usize, b: usize| {
            (0..2).all(|p| sum[a][p] * 100 <= sum[b][p] * 97 && med[a][p] * 100 <= med[b][p] * 97)
        };
        let ex = usize::from(qualifies(1, 0));
        let mut fast = ex;
        for a in 2..arms {
            if qualifies(a, ex) && sum[a].iter().sum::<u128>() < sum[fast].iter().sum() {
                fast = a
            }
        }
        for k in 0..arms {
            writeln!(
                log,
                "{name}\t{k}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                self.v[0][k].len(),
                sum[k][0],
                sum[k][1],
                med[k][0],
                med[k][1],
                k == ex,
                k == fast
            )
            .unwrap();
        }
        (ex as u8, fast as u8)
    }
}
struct Sample41 {
    q: State,
    o: State,
    u: State,
    x: State,
}
impl Fused<'_> {
    pub fn tune41(
        &self,
        bank: &Bank41,
        first: &First,
        train: &[Vec<usize>],
        log: &mut String,
    ) -> (Route41, Route41) {
        let mut samples: [Vec<Sample41>; L] = Default::default();
        for seq in train.iter().take(4) {
            let mut live = Live::new();
            for (t, &tok) in seq.iter().take(10).enumerate() {
                let mut f = Frame::empty();
                for (l, layer) in self.0.layers.iter().enumerate() {
                    if l == 0 {
                        expand(&self.0.embedding[tok * 162..][..162], &mut f.x)
                    }
                    let q = norm(&f.x, &layer.an);
                    f.project(self, first, tok, t, l, false);
                    f.publish(&mut live, first, tok, t, l, false);
                    let o = attention40(&f.q, &live, first, l, t, false);
                    let a = tandem::<3, D>(&layer.o, &o);
                    for j in 0..D {
                        f.x[j] += a[j]
                    }
                    let u = norm(&f.x, &layer.fnorm);
                    if t % 2 == 1 {
                        samples[l].push(Sample41 { q, o, u, x: f.x })
                    }
                    ff40::<1>(layer, &u, &mut f.x);
                }
                live.kv.pos = t + 1;
            }
        }
        let mut exact = Route41::flow();
        let mut fast = exact;
        for (l, (layer, r)) in self.0.layers.iter().zip(&bank.layers).enumerate() {
            let n = samples[l].len();
            let mut b: [Pilot41; 3] = Default::default();
            for pass in 0..2 {
                for k in 0..n {
                    let i = if pass == 0 { k } else { n - 1 - k };
                    let s = &samples[l][i];
                    for (op, arms) in [(0, 3), (1, 3), (2, 4)] {
                        let mut outputs = Vec::with_capacity(arms);
                        for slot in 0..arms {
                            let mode = order40(i, slot, arms, pass) as u8;
                            let (out, ns) = match op {
                                0 => {
                                    let a = Instant::now();
                                    let v = proj_route::<{ 3 * D }>(
                                        mode,
                                        &layer.q,
                                        &r.q,
                                        black_box(&s.q),
                                    );
                                    black_box(&v);
                                    let ns = a.elapsed().as_nanos();
                                    (v.to_vec(), ns)
                                }
                                1 => {
                                    let a = Instant::now();
                                    let v = proj_route::<D>(mode, &layer.o, &r.o, black_box(&s.o));
                                    black_box(&v);
                                    let ns = a.elapsed().as_nanos();
                                    (v.to_vec(), ns)
                                }
                                _ => {
                                    let mut x = s.x;
                                    let a = Instant::now();
                                    ff_route(mode, layer, r, black_box(&s.u), &mut x);
                                    black_box(&x);
                                    let ns = a.elapsed().as_nanos();
                                    (x.to_vec(), ns)
                                }
                            };
                            b[op].add(pass, mode as usize, ns);
                            assert!(out.iter().all(|v| v.is_finite()));
                            outputs.push((mode, out));
                        }
                        let a = &outputs.iter().find(|(m, _)| *m == 0).unwrap().1;
                        let z = &outputs.iter().find(|(m, _)| *m == 1).unwrap().1;
                        assert!(
                            a.iter().zip(z).all(|(x, y)| x.to_bits() == y.to_bits()),
                            "operator ring layer {l} group {op} fixture {i}"
                        );
                    }
                }
            }
            for (op, name, arms) in [(0, "qkv", 3), (1, "output", 3), (2, "ffn", 4)] {
                let (e, f) = b[op].select(&format!("{name}_{l}"), arms, log);
                match op {
                    0 => {
                        exact.q[l] = e;
                        fast.q[l] = f
                    }
                    1 => {
                        exact.o[l] = e;
                        fast.o[l] = f
                    }
                    _ => {
                        exact.ff[l] = e;
                        fast.ff[l] = f
                    }
                }
            }
        }
        (exact, fast)
    }
}
