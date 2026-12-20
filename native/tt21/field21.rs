// Model-side comparison adapter. The field angles are generated in integer turns.
use crate::{
    branch::Sample,
    context::Memory,
    vision::{angle, tri, H, U},
};
const N: usize = 64;
type Row = [f32; N];
#[derive(Clone, Copy)]
pub enum Motion {
    Decay,
    Orbit,
    Gate,
}
#[derive(Clone)]
struct Weights {
    v: Row,
    acc: Row,
}
impl Weights {
    fn random(seed: &mut u64, init: f32) -> Self {
        Self {
            v: std::array::from_fn(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                init + ((*seed >> 40) as f32 / 16777216. - 0.5) * 0.16
            }),
            acc: [0.03; N],
        }
    }
    fn update(&mut self, dir: &Row, factor: f32, eta: f32) {
        for i in 0..N {
            let g = dir[i] * factor;
            self.acc[i] += g * g;
            self.v[i] += eta * g / self.acc[i].sqrt();
        }
    }
}
#[derive(Clone)]
struct Token {
    write: Weights,
    read: Weights,
    output: Weights,
}
pub struct Field {
    slot: Vec<usize>,
    weights: Vec<Token>,
    even: Row,
    odd: Row,
    retain: Option<Vec<Weights>>,
}
#[derive(Clone)]
pub struct Carry {
    prior: Row,
    feature: Row,
}
impl Default for Carry {
    fn default() -> Self {
        Self {
            prior: [0.; N],
            feature: [0.; N],
        }
    }
}
#[inline]
fn dot(a: &Row, b: &Row) -> f32 {
    let mut sums = [0.; 8];
    for j in (0..N).step_by(8) {
        for i in 0..8 {
            sums[i] += a[j + i] * b[j + i];
        }
    }
    sums.iter().sum()
}
impl Field {
    fn new(s: &[Sample], motion: Motion) -> Self {
        let mut slots = vec![0; 32000];
        let mut n = 1;
        for ex in s {
            for &id in ex.past.iter().chain(ex.top.iter().map(|x| &x.0)) {
                if slots[id] == 0 {
                    slots[id] = n;
                    n += 1;
                }
            }
        }
        let mut seed = 21;
        let mut weights: Vec<_> = (0..n)
            .map(|_| Token {
                write: Weights::random(&mut seed, 0.),
                read: Weights::random(&mut seed, 0.7),
                output: Weights::random(&mut seed, 0.),
            })
            .collect();
        weights[0].write.v.fill(0.);
        let mut even = [0.; N];
        let mut odd = [0.; N];
        for p in 0..N / 2 {
            let decay = [0.15, 0.61, 0.88, 0.975][p % 4];
            let step = angle(1).wrapping_sub(angle(0));
            let phase = match motion {
                Motion::Decay => 0,
                Motion::Orbit | Motion::Gate => step
                    .wrapping_mul([0, 1, 2, 4, 8, 16, 25, 36][p / 4])
                    .wrapping_add(if p >= 4 { 2 * U } else { 0 }),
            };
            let side = |a: u32| ((tri(a.wrapping_add(H)) - tri(a)) / 2) as f32;
            let (x, y) = if phase == 0 {
                (1., 0.)
            } else {
                (side(phase), side(phase.wrapping_sub(H / 2)))
            };
            let f = (if matches!(motion, Motion::Gate) {
                1.0
            } else {
                decay
            }) / (x * x + y * y).sqrt();
            even[2 * p] = x * f;
            even[2 * p + 1] = x * f;
            odd[2 * p] = -y * f;
            odd[2 * p + 1] = y * f;
        }
        let retain = matches!(motion, Motion::Gate).then(|| {
            vec![
                Weights {
                    v: std::array::from_fn(|i| [0.15, 0.61, 0.88, 0.975][(i / 2) % 4]),
                    acc: [0.03; N]
                };
                n
            ]
        });
        Self {
            slot: slots,
            weights,
            even,
            odd,
            retain,
        }
    }
    #[inline]
    pub fn advance(&self, h: &mut Carry, t: usize) {
        let w = &self.weights[self.slot[t]];
        let mut next = [0.; N];
        let retention = self.retain.as_ref().map(|a| &a[self.slot[t]].v);
        for i in 0..N {
            let r = self.even[i] * h.prior[i] + self.odd[i] * h.prior[i ^ 1];
            next[i] = w.write.v[i] + r * retention.map_or(1., |a| a[i]);
            h.feature[i] = w.read.v[i] * r;
        }
        h.prior = next;
    }
    #[inline]
    pub fn adjustment(&self, h: &Carry, t: usize) -> f32 {
        dot(&h.feature, &self.weights[self.slot[t]].output.v)
    }
    pub fn train(s: &[Sample], mem: &Memory, motion: Motion) -> Self {
        let mut model = Self::new(s, motion);
        let mut streams = Vec::new();
        let mut at = 0;
        while at < s.len() {
            let start = at;
            while at < s.len() && s[at].stream == s[start].stream {
                at += 1;
            }
            streams.push(&s[start..at]);
        }
        let mut batches = Vec::new();
        for stream in streams {
            let mut state = 0;
            let mut inputs = stream[0].past.clone();
            inputs.extend(stream.iter().take(stream.len() - 1).map(|s| s.top[0].0));
            let mut rows = Vec::new();
            let begin = stream[0].past.len() - 1;
            for (i, &t) in inputs.iter().enumerate() {
                state = mem.update(state, t);
                let mut list = Vec::new();
                if i >= begin {
                    let sample = &stream[i - begin];
                    assert_eq!(sample.past, inputs[..=i]);
                    let mut z = 0.;
                    for &(id, prob) in mem.scores(state, 1) {
                        let y = sample
                            .top
                            .iter()
                            .find(|e| e.0 == id)
                            .map_or(0., |e| (-(e.1 as f32) / 320.).exp());
                        z += y;
                        list.push((model.slot[id], ((prob + 1) as f32).ln(), y));
                    }
                    if z > 0. {
                        for entry in &mut list {
                            entry.2 /= z;
                        }
                    } else {
                        list.clear();
                    }
                }
                rows.push((t, list));
            }
            batches.push(rows);
        }
        let mut saved = vec![Carry::default(); 140];
        let mut grad = vec![[0.; N]; 140];
        for epoch in 0..6 {
            let eta = 0.055 / (1. + 0.18 * epoch as f32);
            for step in 0..batches.len() {
                let rows = &batches[(step * 173 + epoch * 83) % batches.len()];
                let mut h = Carry::default();
                for (j, (id, list)) in rows.iter().enumerate() {
                    model.advance(&mut h, *id);
                    saved[j] = h.clone();
                    grad[j].fill(0.);
                    if list.is_empty() {
                        continue;
                    }
                    let mut scores = [0.; 16];
                    let mut peak = f32::NEG_INFINITY;
                    for (k, &(ix, bias, _)) in list.iter().enumerate() {
                        let score = bias + dot(&h.feature, &model.weights[ix].output.v);
                        scores[k] = score;
                        peak = peak.max(score);
                    }
                    let mut z = 0.;
                    for s in &mut scores[..list.len()] {
                        *s = (*s - peak).exp();
                        z += *s;
                    }
                    for (k, &(ix, _, target)) in list.iter().enumerate() {
                        let delta = target - scores[k] / z;
                        let out = &mut model.weights[ix].output;
                        for i in 0..N {
                            grad[j][i] += out.v[i] * delta;
                        }
                        out.update(&h.feature, delta, eta);
                    }
                }
                let mut future = [0.; N];
                for j in (0..rows.len()).rev() {
                    let w = &mut model.weights[model.slot[rows[j].0]];
                    let mut d_read = [0.; N];
                    let mut through = [0.; N];
                    let mut d_keep = [0.; N];
                    let keep = model.retain.as_mut().map(|a| &mut a[model.slot[rows[j].0]]);
                    for i in 0..N {
                        let r = if j == 0 {
                            0.
                        } else {
                            model.even[i] * saved[j - 1].prior[i]
                                + model.odd[i] * saved[j - 1].prior[i ^ 1]
                        };
                        d_read[i] = grad[j][i] * r;
                        d_keep[i] = future[i] * r;
                        through[i] = future[i] * keep.as_ref().map_or(1., |a| a.v[i])
                            + grad[j][i] * w.read.v[i];
                    }
                    if let Some(k) = keep {
                        k.update(&d_keep, 1., eta);
                        for val in &mut k.v {
                            *val = val.clamp(0., 0.997);
                        }
                    }
                    w.read.update(&d_read, 1., eta);
                    w.write.update(&future, 1., eta);
                    for i in 0..N {
                        future[i] = model.even[i] * through[i] - model.odd[i] * through[i ^ 1];
                    }
                }
            }
        }
        assert!(model.weights.iter().all(|w| w
            .write
            .v
            .iter()
            .chain(&w.read.v)
            .chain(&w.output.v)
            .all(|v| v.is_finite())));
        model
    }
}
