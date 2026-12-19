// One-layer draft. Fit a ridge map from the normalized first-layer state to
// the six-layer state. The vocabulary projection still uses the original GGUF.
use super::*;
use model::D;
const K: usize = D + 1;
pub struct Fit {
    gram: Vec<[f64; K]>,
    cross: Vec<[f64; D]>,
}
pub struct Bridge(Vec<State>);
impl Fit {
    pub fn new() -> Self {
        Self {
            gram: vec![[0.; K]; K],
            cross: vec![[0.; D]; K],
        }
    }
    pub fn add(&mut self, x: &State, y: &State) {
        let mut z = [1f64; K];
        for j in 0..D {
            z[j] = x[j] as f64;
        }
        let target = y.map(f64::from);
        for i in 0..K {
            let row = &mut self.gram[i];
            for j in 0..=i {
                row[j] += z[i] * z[j];
            }
            let row = &mut self.cross[i];
            for j in 0..D {
                row[j] += z[i] * target[j];
            }
        }
    }
    pub fn finish(mut self) -> Bridge {
        // Relative diagonal regularization. Leave the intercept unpenalized.
        for i in 0..D {
            self.gram[i][i] = self.gram[i][i] * 1.03 + 1e-8;
        }
        for i in 0..K {
            for j in 0..=i {
                let mut v = self.gram[i][j];
                for u in 0..j {
                    v -= self.gram[i][u] * self.gram[j][u];
                }
                self.gram[i][j] = if i == j {
                    assert!(v > 0.);
                    v.sqrt()
                } else {
                    v / self.gram[j][j]
                };
            }
        }
        for rev in [false, true] {
            for t in 0..K {
                let i = if rev { K - 1 - t } else { t };
                let mut a = self.cross[i];
                for q in 0..t {
                    let j = if rev { K - 1 - q } else { q };
                    let c = if rev {
                        self.gram[j][i]
                    } else {
                        self.gram[i][j]
                    };
                    for k in 0..D {
                        a[k] -= c * self.cross[j][k];
                    }
                }
                self.cross[i] = a.map(|v| v / self.gram[i][i]);
            }
        }
        Bridge(
            self.cross
                .into_iter()
                .map(|row| row.map(|v| v as f32))
                .collect(),
        )
    }
}
impl Bridge {
    pub fn apply(&self, x: &State) -> State {
        let mut y = self.0[D];
        for (&v, w) in x.iter().zip(&self.0) {
            for j in 0..D {
                y[j] += v * w[j];
            }
        }
        y
    }
}
