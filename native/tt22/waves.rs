use super::*;
use model::D;
use std::collections::BTreeMap;
use study::Mode;
pub struct Map {
    basis: [Vec<State>; 2],
    fit: [bridge::Bridge; 5],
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

// On each tick the previous paired projections travel together, half a turn apart.
// Tick is the index in this prompt, independent of the training bank.
fn evolve(z: &mut State, prev: &State, t: usize) {
    for i in 0..48 {
        z[48 + i] = z[i] - prev[i];
    }
    for i in 0..24 {
        let (a, b) = phase::pair(i, t);
        z[96 + i] = (z[i] + z[i + 24]) * (a as f32 * prev[i] + b as f32 * prev[i + 24]) / 32768.;
    }
}
impl Map {
    pub fn fit(data: &[(State, State, State, usize)]) -> Self {
        let basis = ["orbit", "shuffle"].map(|kind| {
            (0..2)
                .flat_map(|side| paths::bank(kind, side))
                .map(|w| w.map(|v| v as f32 / 32768.))
                .collect::<Vec<_>>()
        });
        let fit = std::array::from_fn(|j| {
            let mut f = bridge::Fit::new();
            for (x, y, last, t) in data {
                let mut u = if j == 2 {
                    *x
                } else {
                    project(&basis[j % 3], x)
                };
                if j >= 3 {
                    evolve(&mut u, &project(&basis[j - 3], last), *t);
                }
                f.add(&u, y);
            }
            f.finish()
        });
        Self { basis, fit }
    }
    pub fn estimate(&self, mode: Mode, x: &State) -> State {
        self.live(mode, x, &mut [0.; D], 0)
    }
    pub fn live(&self, mode: Mode, x: &State, last: &mut State, t: usize) -> State {
        if mode == Mode::Linear {
            return self.fit[2].apply(x);
        }
        let temporal = matches!(mode, Mode::Flow | Mode::Scramble);
        let j = usize::from(matches!(mode, Mode::Shuffled | Mode::Scramble))
            + 3 * usize::from(temporal);
        let mut z = project(&self.basis[j % 3], x);
        if temporal {
            evolve(&mut z, last, t);
            *last = z;
        }
        let rows = self.fit[j].weights();
        let mut y = rows[D];
        for (&a, row) in z.iter().zip(&rows[..if temporal { 120 } else { 48 }]) {
            for i in 0..D {
                y[i] += a * row[i];
            }
        }
        y
    }
}
pub struct History {
    pub prev: [State; 6],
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
impl Default for History {
    fn default() -> Self {
        Self {
            prev: [[0.; D]; 6],
            points: BTreeMap::new(),
            skips: 0,
        }
    }
}
