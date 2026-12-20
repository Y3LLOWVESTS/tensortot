use super::*;
use model::D;
use std::collections::BTreeMap;
use study::Mode;
pub struct Map {
    basis: [Vec<State>; 2],
    fit: [bridge::Bridge; 3],
}
fn project(rows: &[State], x: &State) -> State {
    let mut a = [0.; D];
    for (d, w) in a.iter_mut().zip(rows) {
        let mut sums = [0.; 8];
        for j in (0..D).step_by(8) {
            for i in 0..8 {
                sums[i] += w[j + i] * x[j + i];
            }
        }
        *d = sums.iter().sum();
    }
    a
}
impl Map {
    pub fn fit(data: &[(State, State)]) -> Self {
        let basis = ["orbit", "shuffle"].map(|kind| {
            (0..2)
                .flat_map(|side| paths::bank(kind, side))
                .map(|w| w.map(|v| v as f32 / 32768.))
                .collect::<Vec<_>>()
        });
        let fit = std::array::from_fn(|j| {
            let mut f = bridge::Fit::new();
            for (x, y) in data {
                let u = if j == 2 { *x } else { project(&basis[j], x) };
                f.add(&u, y);
            }
            f.finish()
        });
        Self { basis, fit }
    }
    pub fn estimate(&self, mode: Mode, x: &State) -> State {
        if mode == Mode::Linear {
            return self.fit[2].apply(x);
        }
        let j = usize::from(mode == Mode::Shuffled);
        let z = project(&self.basis[j], x);
        let rows = self.fit[j].weights();
        let mut y = rows[D];
        for (&a, row) in z.iter().zip(&rows[..48]) {
            for i in 0..D {
                y[i] += a * row[i];
            }
        }
        y
    }
}
#[derive(Default)]
pub struct History {
    points: BTreeMap<(usize, usize), Vec<(State, State)>>,
    pub skips: usize,
}
impl History {
    pub fn record(&mut self, l: usize, t: usize, x: State, y: State) {
        self.points.entry((l, t)).or_default().push((x, y));
    }
    pub fn predict(&mut self, l: usize, t: usize, x: &State, m: Mode) -> Option<State> {
        let data = self.points.get(&(l, t))?;
        let (a, b) = &data[0];
        if m == Mode::Replay {
            self.skips += 1;
            return Some(*b);
        }
        let (c, d) = data.get(1)?;
        let mut norm = 1e-10;
        let mut prod = 0.;
        for i in 0..D {
            norm += (c[i] - a[i]).powi(2);
            prod += (x[i] - a[i]) * (c[i] - a[i]);
        }
        let r = (prod / norm).clamp(-0.5, 1.5);
        self.skips += 1;
        Some(std::array::from_fn(|i| b[i] + r * (d[i] - b[i])))
    }
}
