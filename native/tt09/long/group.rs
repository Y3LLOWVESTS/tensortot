// Each group has three queries but only one history of 64-coordinate keys and values.
const LIM: usize = 128;
fn group(q: &[f32], c: &Kv, g: usize, y: &mut [f32]) {
    let mut scores = [[0f32; LIM]; 3];
    let b = g * 64;
    let h = g * 192;
    let n = c.ks.len();
    assert_eq!(n, c.vs.len());
    for (j, k) in c.ks.iter().enumerate() {
        let mut sums = [0.; 3];
        for i in 0..64 {
            let key = k[b + i];
            for r in 0..3 {
                sums[r] += q[h + 64 * r + i] * key;
            }
        }
        for r in 0..3 {
            scores[r][j] = sums[r] / 8.;
        }
    }
    let mut den = [0.; 3];
    for r in 0..3 {
        let v = &mut scores[r][..n];
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in v.iter_mut() {
            *s = (*s - m).exp();
        }
        den[r] = v.iter().sum::<f32>();
    }
    let mut result = [[0.; 64]; 3];
    for (j, v) in c.vs.iter().enumerate() {
        for r in 0..3 {
            let alpha = scores[r][j] / den[r];
            for (z, &x) in result[r].iter_mut().zip(&v[b..b + 64]) {
                *z += alpha * x;
            }
        }
    }
    for (o, x) in y.chunks_exact_mut(64).zip(result) {
        o.copy_from_slice(&x);
    }
}
impl Net {
    fn longer<const MODE: usize>(&self, id: usize, kv: &mut [Kv], layout: &Layout) -> Vec<f32> {
        let n = D / 32;
        let mut x: Vec<_> = (0..D)
            .map(|i| self.emb.blocks[id * n + i / 32].at(i % 32))
            .collect();
        for ((l, c), plan) in self.ls.iter().zip(kv).zip(&layout.layers) {
            let u = norm(&x, &l.an);
            let t = c.ks.len();
            let mut q = plan[0].apply::<1>(&l.q, &u);
            let mut k = plan[1].apply::<1>(&l.k, &u);
            rotate(&mut q, t);
            rotate(&mut k, t);
            c.ks.push(k);
            c.vs.push(plan[2].apply::<1>(&l.v, &u));
            let mut a = [0.; D];
            if MODE == 0 {
                for h in 0..9 {
                    let r = h * 64;
                    let b = h / 3 * 64;
                    let mut scores = [0.; LIM];
                    let p = &mut scores[..=t];
                    for (s, key) in p.iter_mut().zip(&c.ks) {
                        *s = (0..64).map(|i| q[r + i] * key[b + i]).sum::<f32>() / 8.;
                    }
                    let peak = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    for s in p.iter_mut() {
                        *s = (*s - peak).exp();
                    }
                    let z = p.iter().sum::<f32>();
                    for (&s, v) in p.iter().zip(&c.vs) {
                        let w = s / z;
                        for i in 0..64 {
                            a[r + i] += w * v[b + i];
                        }
                    }
                }
            } else if MODE == 1 {
                for (g, y) in a.chunks_exact_mut(192).enumerate() {
                    group(&q, c, g, y);
                }
            } else {
                let mut z = [0.; 768];
                split(&mut z, |offset, y| {
                    if offset < 576 {
                        group(&q, c, offset / 192, y);
                    }
                });
                a.copy_from_slice(&z[..D]);
            }
            for (dst, z) in x.iter_mut().zip(plan[3].apply::<1>(&l.o, &a)) {
                *dst += z;
            }
            let u = norm(&x, &l.fnorm);
            let mut g = plan[4].apply::<1>(&l.gate, &u);
            for (v, y) in g.iter_mut().zip(plan[5].apply::<1>(&l.up, &u)) {
                *v = *v / (1. + (-*v).exp()) * y;
            }
            for (dst, z) in x.iter_mut().zip(plan[6].apply::<1>(&l.down, &g)) {
                *dst += z;
            }
        }
        norm(&x, &self.out)
    }
}
pub fn long(path: &Path, book: &mut crate::Ledger) {
    let m = Model::open(path).unwrap();
    let n = Net::new(&m);
    let (layout, _) = Layout::new(&n, &m);
    drop(m);
    let mut trial = crate::Trial::new(
        "smol",
        &["LongSymByte", "GroupSerial", "GroupTeam"],
        &[0, 0, 0],
    );
    let mut checks = 0;
    for (i, p) in [STARTS[0], STARTS[5], STARTS[10], STARTS[11]]
        .iter()
        .enumerate()
    {
        let c = crate::Case {
            label: format!("long{i}"),
            p: p.to_vec(),
            limit: 112,
            set: "long",
        };
        let base = pre(&n, p);
        if i == 0 {
            let mut k = base.clone();
            crate::team::set(true);
            let mut id = p[3];
            for _ in 0..4 {
                let mut a = k.clone();
                let mut b = k.clone();
                let mut old = k.clone();
                let v = n.longer::<0>(id, &mut k, &layout);
                let va = n.longer::<1>(id, &mut a, &layout);
                let vb = n.longer::<2>(id, &mut b, &layout);
                let gold = n.hidden::<0>(id, &mut old, &layout);
                for u in [&v, &va, &vb] {
                    for (x, y) in u.iter().zip(&gold) {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
                id = best(&n.emb.mul::<0>(&v));
                checks += 1;
            }
            crate::team::set(false);
        }
        let replies = trial.play(&c, i, book, |a| {
            let mut k = base.clone();
            let mut t = p[3];
            crate::trial::measure(c.limit, || {
                let v = match a {
                    0 => n.longer::<0>(t, &mut k, &layout),
                    1 => n.longer::<1>(t, &mut k, &layout),
                    2 => n.longer::<2>(t, &mut k, &layout),
                    _ => unreachable!(),
                };
                let z = layout.head.apply::<1>(&n.emb, &v);
                assert!(z.iter().all(|x| x.is_finite()));
                t = best(&z);
                t
            })
        });
        if i == 0 {
            let mut k = base.clone();
            crate::team::set(true);
            let mut t = p[3];
            for (pos, &want) in replies[0].ids.iter().enumerate() {
                if [31, 63, 95, 111].contains(&pos) {
                    let mut a = k.clone();
                    let mut b = k.clone();
                    let v = n.longer::<0>(t, &mut k, &layout);
                    let va = n.longer::<1>(t, &mut a, &layout);
                    let vb = n.longer::<2>(t, &mut b, &layout);
                    for u in [&va, &vb] {
                        for (x, y) in u.iter().zip(&v) {
                            assert_eq!(x.to_bits(), y.to_bits());
                        }
                    }
                    checks += 1;
                } else {
                    n.longer::<0>(t, &mut k, &layout);
                }
                t = want;
            }
            crate::team::set(false);
        }
    }
    trial.show();
    println!(
        "Long | {checks} final state audits | reference column uses the extended SymByte control"
    );
}
