use super::*;
use field::{Map, LAGS, LANES};
pub const N: usize = 512;
type Row = [f32; N];
#[derive(Clone, Copy)]
pub struct Trail([usize; LAGS]);
impl Trail {
    pub fn new(p: &[usize]) -> Self {
        let mut r = Self([32000; LAGS]);
        for &t in p {
            r.push(t);
        }
        r
    }
    pub fn push(&mut self, t: usize) {
        self.0.rotate_right(1);
        self.0[0] = t;
    }
}
pub struct Sample {
    pub history: Trail,
    pub target: usize,
    pub state: State,
}
pub struct Tables {
    pub ids: [usize; N],
    slots: Vec<usize>,
    base: Row,
    tables: Vec<Vec<Row>>,
    pub ceiling: f32,
    pub high: Vec<f32>,
}
impl Tables {
    #[inline]
    pub fn scores(&self, mode: usize, h: &Trail, folded: Option<[f32; 256]>) -> Row {
        let mut y = self.base;
        let tab = &self.tables[mode];
        for (lag, &t) in h.0.iter().enumerate() {
            let v = &tab[self.slots[t] * LAGS + lag];
            for (a, b) in y.iter_mut().zip(v) {
                *a += *b;
            }
        }
        if let Some(v) = folded {
            add_fold(&mut y, &v);
        }
        y
    }
    pub fn pick(&self, mode: usize, h: &Trail, f: Option<[f32; 256]>) -> usize {
        let y = self.scores(mode, h, f);
        self.ids[best(&y)]
    }
}
fn add_fold(y: &mut Row, r: &[f32; 256]) {
    let center = r.iter().sum::<f32>() / 256.;
    for i in 0..256 {
        y[i] += 0.42 * (r[i] - center);
    }
}
fn features(h: &Trail, slots: &[usize], weights: &[[i16; LANES]; LAGS]) -> Vec<(usize, f32)> {
    let mut v = Vec::with_capacity(96);
    for (j, &t) in h.0.iter().enumerate() {
        let slot = slots[t];
        if slot == 0 {
            continue;
        }
        for (lane, &w) in weights[j].iter().enumerate() {
            if w != 0 {
                v.push((slot * LANES + lane, w as f32 / 256.));
            }
        }
    }
    v.sort_by_key(|a| a.0);
    let mut u: Vec<(usize, f32)> = vec![];
    for (i, x) in v {
        if let Some(p) = u.last_mut() {
            if p.0 == i {
                p.1 += x;
                continue;
            }
        }
        u.push((i, x));
    }
    u
}
fn learn(
    map: Map,
    slots: &[usize],
    prior: &[Row],
    bias: &Row,
    obs: &[Sample],
    indices: &[usize],
    folded: Option<&[[f32; 256]]>,
) -> Vec<Row> {
    let weights = std::array::from_fn(|i| field::weights(map, i));
    let features: Vec<_> = obs
        .iter()
        .map(|x| features(&x.history, slots, &weights))
        .collect();
    let mut params = vec![[0.; N]; prior.len() * LANES];
    for (j, v) in prior.iter().enumerate() {
        params[j * LANES] = *v;
    }
    let mut average = vec![[0.; N]; params.len()];
    const PASSES: usize = 6;
    for pass in 0..PASSES {
        for step in 0..obs.len() {
            let i = (step + pass * 887) % obs.len();
            let gold = indices[obs[i].target];
            if gold == usize::MAX {
                continue;
            }
            let mut y = *bias;
            if let Some(f) = folded {
                add_fold(&mut y, &f[i]);
            }
            let mut sq = 0.01;
            for &(idx, x) in &features[i] {
                let p = &params[idx];
                sq += x * x;
                for j in 0..N {
                    y[j] += x * p[j];
                }
            }
            let good = y[gold];
            y[gold] = f32::NEG_INFINITY;
            let alt = best(&y);
            let delta = ((y[alt] + 1. - good) / (2. * sq)).clamp(0., 0.55);
            if delta > 0. {
                for &(idx, x) in &features[i] {
                    params[idx][gold] += x * delta;
                    params[idx][alt] -= x * delta;
                }
            }
        }
        for (a, b) in average.iter_mut().zip(&params) {
            for j in 0..N {
                a[j] += b[j] / PASSES as f32;
            }
        }
    }
    // Compile the linear operator into 16 separate single-token contributions.
    let mut tab = vec![[0.; N]; prior.len() * LAGS];
    for slot in 1..prior.len() {
        for lag in 0..LAGS {
            let out = &mut tab[slot * LAGS + lag];
            for (k, &v) in weights[lag].iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let w = v as f32 / 256.;
                for (a, b) in out.iter_mut().zip(&average[slot * LANES + k]) {
                    *a += w * b;
                }
            }
        }
    }
    for (i, x) in obs.iter().enumerate().step_by(257) {
        let mut direct = [0.; N];
        let mut fast = [0.; N];
        for &(idx, w) in &features[i] {
            for j in 0..N {
                direct[j] += w * average[idx][j];
            }
        }
        for (lag, &t) in x.history.0.iter().enumerate() {
            for j in 0..N {
                fast[j] += tab[slots[t] * LAGS + lag][j];
            }
        }
        for j in 0..N {
            assert!((fast[j] - direct[j]).abs() < 0.0001);
        }
    }
    tab
}
pub fn fit(
    l: &mut Lab,
    head: &Head,
    f: &fold::Fold,
    d: &head::Direct,
    obs: &[Sample],
    traj: &[(usize, bool, State, State)],
) -> Tables {
    let mut counts = vec![0usize; 32000];
    let mut freq = vec![0usize; 32000];
    for x in obs {
        counts[x.target] += 1;
        freq[x.history.0[0]] += 1;
    }
    let mut ids = d.tokens().to_vec();
    let mut rest: Vec<_> = (0..32000)
        .filter(|i| counts[*i] > 0 && !ids.contains(i))
        .collect();
    rest.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
    ids.extend(rest);
    for &row in &l.fit.order {
        if ids.len() >= N {
            break;
        }
        let id = l.h.token16(row);
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let ids: [usize; N] = ids[..N].try_into().unwrap();
    let mut indices = vec![usize::MAX; 32000];
    for (j, &id) in ids.iter().enumerate() {
        indices[id] = j;
    }
    let mut slots = vec![0; 32001];
    let mut n = 1;
    for i in 0..32000 {
        if freq[i] >= 2 {
            slots[i] = n;
            n += 1;
        }
    }
    let mut base = [0.; N];
    let mut prior = vec![[0.; N]; n];
    let mut high = vec![f32::NEG_INFINITY; head::ROWS];
    let mut ceiling = f32::NEG_INFINITY;
    let rows = ids.map(|t| head.row(t));
    for x in obs {
        let id = l.h.pick(&x.state);
        assert_eq!(x.target, id);
        let slot = slots[x.history.0[0]];
        for j in 0..N {
            let val = l.h.scores[rows[j]];
            base[j] += val;
            if slot != 0 {
                prior[slot][j] += val;
            }
        }
        l.bound.update16(&l.h, &mut high);
        ceiling = ceiling.max(l.bound.tail16(&l.h));
    }
    for v in &mut base {
        *v /= obs.len() as f32;
    }
    for (t, &s) in slots.iter().enumerate() {
        if s != 0 {
            let w = freq[t] as f32;
            for j in 0..N {
                prior[s][j] = (prior[s][j] - w * base[j]) / (w + 4.);
            }
        }
    }
    let fold_rows: Vec<_> = traj
        .iter()
        .map(|(t, _, e, a)| fold::partial(f, *t, e, a))
        .collect();
    let tables = vec![
        learn(Map::Orbit, &slots, &prior, &base, obs, &indices, None),
        learn(Map::Shift, &slots, &prior, &base, obs, &indices, None),
        learn(Map::Flat, &slots, &prior, &base, obs, &indices, None),
        learn(
            Map::Orbit,
            &slots,
            &prior,
            &base,
            obs,
            &indices,
            Some(&fold_rows),
        ),
    ];
    println!(
        "TT16 | {} observed tokens with repeats | {} bytes per field | tail max {:.4}",
        n - 1,
        n * LAGS * N * 4,
        ceiling
    );
    Tables {
        ids,
        slots,
        base,
        tables,
        ceiling,
        high,
    }
}
