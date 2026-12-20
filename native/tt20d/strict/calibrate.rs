// Calibration never reads a scored reply or a fixture.
use super::*;
const CAL: &[&str] = &[
    "The sun was hot",
    "A man had a small",
    "It was time to go",
    "My friend and I",
    "There was a big red",
    "The cat was very",
    "The dog was little",
    "The man went to the",
    "One day a little",
    "It was a cold",
    "My little cat had",
    "A big dog was",
    "The water was very",
    "One night a man",
    "There was a little",
    "The sun went to",
];
pub struct Stage {
    rows: Vec<State>,
    map: Vec<State>,
}
impl Stage {
    fn features(&self, x: &State) -> State {
        let mut out = [0.; 288];
        for (i, r) in self.rows.iter().enumerate() {
            let mut s = [0f32; 8];
            for (a, b) in r.chunks_exact(8).zip(x.chunks_exact(8)) {
                for k in 0..8 {
                    s[k] += a[k] * b[k];
                }
            }
            let z: f32 = s.iter().sum();
            out[i * 2] = z.max(0.);
            out[i * 2 + 1] = (-z).max(0.);
        }
        out
    }
    fn fit(
        rows: Vec<State>,
        samples: &[Record],
        base: &bridge::Bridge,
        prior: Option<&Stage>,
        boost: bool,
    ) -> Self {
        let mut stage = Self { rows, map: vec![] };
        let mut fit = bridge::Fit::new();
        for r in samples {
            let mut y = base.apply(&r.x);
            if let Some(p) = prior {
                p.add(&r.x, &mut y);
            }
            let target = if boost { &r.goal } else { &r.y };
            fit.add(
                &stage.features(&r.x),
                &std::array::from_fn(|j| target[j] - y[j]),
            );
        }
        let mut weights = fit.finish().take();
        let bias = weights.pop().unwrap();
        weights.truncate(stage.rows.len() * 2);
        weights.push(bias);
        stage.map = weights;
        stage
    }
    pub fn add(&self, x: &State, y: &mut State) {
        let z = self.features(x);
        for i in 0..288 {
            y[i] += self.map.last().unwrap()[i];
        }
        for (&a, w) in z.iter().zip(&self.map[..self.map.len() - 1]) {
            if a > 0. {
                for j in 0..288 {
                    y[j] += a * w[j];
                }
            }
        }
    }
}
struct Record {
    prev: State,
    x: State,
    y: State,
    goal: State,
}
pub struct Learned {
    pub memory: bridge::Bridge,
    pub scout: bridge::Bridge,
    pub late: bridge::Bridge,
    pub order: Vec<usize>,
    pub early: bridge::Bridge,
    pub middle: bridge::Bridge,
    pub first: Stage,
    pub second: Stage,
    pub wave: Stage,
    pub shuffled: Stage,
    pub recovery: Stage,
}
fn waves(name: &str) -> Vec<State> {
    (0..2)
        .flat_map(|side| paths::bank(name, side))
        .map(|w| w.map(|v| v as f32 / 32768.))
        .collect()
}
fn prototypes(data: &[Record], offset: usize) -> Vec<State> {
    // Distinct positions from the independent teacher streams, centered.
    let mut mean = [0f32; 288];
    for r in data {
        for j in 0..288 {
            mean[j] += r.x[j] / data.len() as f32;
        }
    }
    (0..48)
        .map(|i| {
            let r = &data[(i * 19 + offset) % data.len()];
            std::array::from_fn(|k| r.x[k] - mean[k])
        })
        .collect()
}
pub fn train(
    d: &Fused,
    panels: &Fused,
    scout: &Fused,
    h: &mut Packed,
    head: &Head,
    v: &[&str],
    cases: &[Case],
) -> Learned {
    let mut freq = vec![0u32; h.scores.len()];
    let mut early = bridge::Fit::new();
    let mut scoutfit = bridge::Fit::new();
    let mut late = bridge::Fit::new();
    let mut middle = bridge::Fit::new();
    let mut samples = vec![];
    let empty = model::Table::new(d, &[]);
    let blank = model::First::new(panels, &[]);
    for &s in CAL {
        let mut p = words(v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        let mut kv = prefix(d, &p);
        let mut f = prefix(d, &p);
        let mut m = prefix(d, &p);
        let mut skv = prefix(d, &p);
        let mut lkv = prefix(d, &p);
        let mut prev = [0.; 288];
        let mut t = *p.last().unwrap();
        for _ in 0..64 {
            if cases.iter().any(|c| p.starts_with(&c.p)) {
                println!(
                    "Calibration stopped before evaluation prefix at length {}",
                    p.len()
                );
                break;
            }
            let x = d.cached::<true>(t, &mut f, &empty);
            let z = panels.run::<1>(t, &mut m, &blank, 2);
            let y = d.step(t, &mut kv);
            let one = scout.step_mode::<3>(t, &mut skv);
            scoutfit.add(&one, &y);
            let four = panels.run::<1>(t, &mut lkv, &blank, 4);
            late.add(&four, &std::array::from_fn(|i| y[i] - four[i]));
            let id = h.pick(&y);
            let mut ranks: Vec<_> = (0..freq.len()).collect();
            ranks.select_nth_unstable_by(64, |&a, &b| {
                h.scores[b].total_cmp(&h.scores[a]).then(a.cmp(&b))
            });
            for &j in &ranks[..64] {
                freq[j] += 1;
            }
            let goal = head.push_winner(&y, id);
            early.add(&x, &y);
            middle.add(&z, &std::array::from_fn(|i| y[i] - z[i]));
            samples.push(Record { x, y, goal, prev });
            prev = y;
            if id == 2 {
                break;
            }
            p.push(id);
            t = id;
        }
    }
    let mut order: Vec<_> = (0..freq.len()).collect();
    order.sort_unstable_by_key(|&j| (std::cmp::Reverse(freq[j]), j));
    let early = early.finish();
    let mut memory = bridge::Fit::new();
    for r in &samples {
        let base = early.apply(&r.x);
        memory.add(&r.prev, &std::array::from_fn(|i| r.y[i] - base[i]));
    }
    let first = Stage::fit(prototypes(&samples, 0), &samples, &early, None, false);
    let second = Stage::fit(
        prototypes(&samples, 7),
        &samples,
        &early,
        Some(&first),
        false,
    );
    let wave = Stage::fit(waves("orbit"), &samples, &early, None, false);
    let shuffled = Stage::fit(waves("shuffle"), &samples, &early, None, false);
    let recovery = Stage::fit(
        prototypes(&samples, 7),
        &samples,
        &early,
        Some(&first),
        true,
    );
    println!(
        "Teacher calibration {} steps | 16 starts | tables frozen",
        samples.len()
    );
    Learned {
        memory: memory.finish(),
        scout: scoutfit.finish(),
        late: late.finish(),
        order,
        early,
        middle: middle.finish(),
        first,
        second,
        wave,
        shuffled,
        recovery,
    }
}
