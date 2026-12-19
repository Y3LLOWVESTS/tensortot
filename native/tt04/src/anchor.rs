// Ridge fits in f64 on calibration examples. Inference uses f32 throughout.
// D * (c + A h) is compiled once. Only selected rows of c + A h are read live.
type Features = [f32; K + 1];
struct Anchor {
    name: &'static str,
    bank: Vec<State>,
    offset: Features,
    coef: Vec<Features>,
    route: [Features; B],
    output: Vec<State>,
}
fn eval(c: &Features, h: &Features) -> f32 {
    c.iter().zip(h).map(|(a, b)| a * b).sum()
}
fn regress(t: &[Features], values: &[Vec<f32>]) -> Vec<Features> {
    let mut l = [[0f64; K + 1]; K + 1];
    let mut w = vec![[0f64; K + 1]; values[0].len()];
    for (x, y) in t.iter().zip(values) {
        for i in 0..=K {
            for j in 0..=i {
                l[i][j] += x[i] as f64 * x[j] as f64;
            }
        }
        for (row, &b) in w.iter_mut().zip(y) {
            for j in 0..=K {
                row[j] += x[j] as f64 * b as f64;
            }
        }
    }
    for i in 0..=K {
        if i != K {
            l[i][i] += 0.02 * t.len() as f64;
        }
        for j in 0..=i {
            let v = l[i][j] - dot(&l[i][..j], &l[j][..j]);
            l[i][j] = if i == j {
                assert!(v > 0.);
                v.sqrt()
            } else {
                v / l[j][j]
            };
        }
    }
    for r in &mut w {
        for j in 0..=K {
            r[j] = (r[j] - dot(&l[j][..j], &r[..j])) / l[j][j];
        }
        for j in (0..=K).rev() {
            r[j] = (r[j] - (j + 1..=K).map(|i| l[i][j] * r[i]).sum::<f64>()) / l[j][j];
        }
    }
    w.into_iter().map(|r| r.map(|v| v as f32)).collect()
}
impl Anchor {
    fn fit(name: &'static str, t: &[Sample], axes: &Table, cols: &[State], mx: &Vector) -> Self {
        let mut bank = vec![];
        let mut offset = [0.; K + 1];
        offset[K] = 1.;
        let waves = [coordinates(name, 0, axes), coordinates(name, 1, axes)];
        for j in 0..K {
            // Cover all three tiles for the same sixteen feature budget.
            let mut v = if name == "pca" {
                axes[j].clone()
            } else if matches!(name, "mapped" | "signed") {
                waves[j % 2][j / 2].clone()
            } else {
                let mut a = vec![0.; D];
                for tile in 0..3 {
                    for (v, &x) in a.iter_mut().zip(&waves[j % 2][8 * tile + j / 2]) {
                        *v += x;
                    }
                }
                a
            };
            let mean = dot(&v, mx);
            let scale = (t
                .iter()
                .map(|r| (v.iter().zip(r.x).map(|(x, y)| x * y as f64).sum::<f64>() - mean).powi(2))
                .sum::<f64>()
                / t.len() as f64)
                .sqrt()
                .max(1e-10);
            for x in &mut v {
                *x /= scale;
            }
            bank.push(std::array::from_fn(|i| v[i] as f32));
            offset[j] = (-mean / scale) as f32;
        }
        let mut a = Self {
            name,
            bank,
            offset,
            coef: vec![],
            route: [[0.; K + 1]; B],
            output: vec![[0.; D]; K + 1],
        };
        let h: Vec<_> = t.iter().map(|r| a.features(&r.x)).collect();
        a.coef = regress(&h, &t.iter().map(|s| s.z.to_vec()).collect::<Vec<_>>());
        for j in 0..=K {
            let z: Z = std::array::from_fn(|i| a.coef[i][j]);
            accumulate(&mut a.output[j], cols, &z);
        }
        let gains: Vec<_> = t
            .iter()
            .zip(&h)
            .map(|(s, f)| {
                let p = a.estimate(f);
                let err = diff(&s.y, &a.base(f));
                let residual = std::array::from_fn(|i| s.z[i] - p[i]);
                parts(cols, &residual)
                    .iter()
                    .map(|v| (2. * dot32(&err, v) - norm(v)) as f32)
                    .collect()
            })
            .collect();
        a.route = regress(&h, &gains).try_into().unwrap();
        a
    }
    fn features(&self, x: &State) -> Features {
        let mut f = self.offset;
        for (v, w) in f.iter_mut().zip(&self.bank) {
            let mut lanes = [0f32; 8];
            for i in (0..D).step_by(8) {
                for j in 0..8 {
                    lanes[j] += x[i + j] * w[i + j];
                }
            }
            *v += lanes.iter().sum::<f32>();
        }
        f
    }
    fn predict(&self, x: &State) -> (Features, [usize; B]) {
        let f = self.features(x);
        (f, order(std::array::from_fn(|i| eval(&self.route[i], &f))))
    }
    fn estimate(&self, h: &Features) -> Z {
        std::array::from_fn(|i| eval(&self.coef[i], h))
    }
    fn base(&self, h: &Features) -> State {
        let mut y = [0.; D];
        accumulate(&mut y, &self.output, h);
        y
    }
    fn live(&self, d: &Fused, l: usize, cols: &[State], x: &State, k: usize) -> State {
        let (f, order) = self.predict(x);
        let mut y = self.base(&f);
        for &b in &order[..k] {
            let mut z = d.group(l, x, b);
            for j in 0..32 {
                z[j] -= eval(&self.coef[32 * b + j], &f);
            }
            accumulate(&mut y, &cols[b * 32..], &z);
        }
        y
    }
    fn bytes(&self) -> usize {
        4 * (K * D + (K + 1) * (1 + F + B + D))
    }
}
