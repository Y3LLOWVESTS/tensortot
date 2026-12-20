use super::*;
use crate::field21::{Carry, Field, Motion};
use context::Memory;
use std::hint::black_box;
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Mode {
    Dense,
    TeamDense,
    Simd,
    Recall,
    Wide,
    Last,
    Pair,
    Four,
    Eight,
    Decay,
    Spin,
    Mix,
}
use Mode::*;

struct Draft<'a> {
    recall: &'a branch::Branch,
    tables: &'a model::Address,
    memory: &'a Memory,
    decay: &'a Field,
    spin: &'a Field,
}
#[derive(Default)]
struct History {
    suffix: usize,
    carry: Carry,
    tokens: Vec<usize>,
}
impl Draft<'_> {
    fn push(&self, h: &mut History, m: Mode, t: usize) {
        if !matches!(m, Recall | Wide) {
            h.suffix = self.memory.update(h.suffix, t);
        }
        match m {
            Decay => self.decay.advance(&mut h.carry, t),
            Spin | Mix => self.spin.advance(&mut h.carry, t),
            _ => {}
        }
        h.tokens.push(t);
    }
    fn init(&self, c: &Case, m: Mode) -> History {
        let mut h = History {
            tokens: Vec::with_capacity(c.p.len() + c.limit),
            ..History::default()
        };
        for &id in &c.p {
            self.push(&mut h, m, id);
        }
        h
    }
    fn next(&self, h: &History, m: Mode) -> usize {
        match m {
            Recall => self.recall.fast::<true>(&h.tokens, self.tables).0,
            Wide => self.recall.fast::<false>(&h.tokens, self.tables).0,
            Decay | Spin | Mix => {
                let model = if m == Decay { self.decay } else { self.spin };
                let mut peak = f32::NEG_INFINITY;
                let mut token = 0;
                for &(id, n) in self.memory.scores(h.suffix, 1) {
                    let mut score = ((n + 1) as f32).ln() + model.adjustment(&h.carry, id);
                    if m == Mix {
                        let k = self
                            .memory
                            .scores(h.suffix, 4)
                            .iter()
                            .find(|e| e.0 == id)
                            .map_or(0, |e| e.1);
                        score += 0.55 * (((k + 32) as f32).ln() - ((n + 32) as f32).ln());
                    }
                    if score > peak {
                        peak = score;
                        token = id;
                    }
                }
                token
            }
            Last | Pair | Four | Eight => {
                let width = match m {
                    Last => 1,
                    Pair => 2,
                    Four => 4,
                    _ => 8,
                };
                self.memory.scores(h.suffix, width)[0].0
            }
            _ => unreachable!(),
        }
    }
    fn decode(&self, c: &Case, m: Mode) -> Vec<usize> {
        let mut h = self.init(c, m);
        for _ in 0..c.limit {
            let t = self.next(&h, m);
            self.push(&mut h, m, t);
            if t == 2 {
                break;
            }
        }
        h.tokens.drain(..c.p.len());
        h.tokens
    }
}

fn original(
    l: &mut Lab,
    head: &Head,
    c: &Case,
    m: Mode,
    plan: &model::Plan,
    bands: &mut head::Bands,
) -> Vec<usize> {
    team::set(m != Dense);
    let mut ids = Vec::with_capacity(c.limit);
    let mut k = Cache::new();
    let mut t = c.p[0];
    for j in 0..c.p.len() + c.limit - 1 {
        let y = match m {
            Dense => l.dense.step(t, &mut k),
            TeamDense => l.exact(t, &mut k),
            Simd => l
                .panels
                .step15::<4, false>(t, &mut k, &l.first, &l.tiles, plan, &mut [0; 6]),
            _ => unreachable!(),
        };
        if j + 1 < c.p.len() {
            t = c.p[j + 1];
            continue;
        }
        t = match m {
            Dense => l.h.pick(&y),
            TeamDense => l.bound.pick(&y),
            Simd => bands.pick::<true, false>(&mut l.bound, head, &l.h, &y),
            _ => unreachable!(),
        };
        ids.push(t);
        if t == 2 {
            break;
        }
    }
    team::set(false);
    ids
}

pub fn run(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    sets: [&[Case]; 9],
    cache: &Path,
    out: &Path,
    mode: &str,
) {
    let started = Instant::now();
    let (lessons, samples) = branch::Lessons::restore(l, all, cache);
    let recall = lessons.train(6);
    let memory = Memory::fit(&samples);
    let decay = Field::train(&samples, &memory, Motion::Decay);
    let spin = Field::train(&samples, &memory, Motion::Orbit);
    let draft = Draft {
        decay: &decay,
        spin: &spin,
        recall: &recall,
        tables: &lessons.tables,
        memory: &memory,
    };
    let plan = model::Plan::new(&l.dense);
    let mut bands = head::Bands::new(&l.bound);
    let (cases, limit) = match mode {
        "probe" => (&sets[0][..3], 32),
        "dev" => (sets[7], 32),
        "test" => (sets[8], 48),
        _ => unreachable!(),
    };
    println!(
        "Fit {:.3}s | {mode} | {} starts | prompt included",
        started.elapsed().as_secs_f64(),
        cases.len()
    );
    let mut results=String::from("case\tmode\treps\tns\toutput\tmatch\tfirst\tdecisions\thit\tfixed\tbroke\tbase_first_fixed\tprefix\n");
    let mut raw = String::new();
    let modes = [
        Dense, TeamDense, Simd, Recall, Wide, Last, Pair, Four, Eight, Decay, Spin, Mix,
    ];
    for (i, case) in cases.iter().enumerate() {
        let c = Case {
            label: case.label.clone(),
            p: case.p.clone(),
            set: case.set,
            limit: case.limit.min(limit),
        };
        let mut bench = vec![(0, 0, Vec::new()); modes.len()];
        for j in 0..modes.len() {
            let idx = (j + i) % modes.len();
            let m = modes[idx];
            let control = matches!(m, Dense | TeamDense | Simd);
            let reps = if control { 1 } else { 128 };
            let mut ids = Vec::new();
            let start = Instant::now();
            for _ in 0..reps {
                ids = if control {
                    original(l, head, &c, m, &plan, &mut bands)
                } else {
                    black_box(draft.decode(black_box(&c), m))
                };
            }
            bench[idx] = (reps, start.elapsed().as_nanos(), ids);
        }
        let truth = &bench[0].2;
        assert_eq!(truth, &bench[1].2);
        let mut base = draft.init(&c, Recall);
        let baseline: Vec<_> = truth
            .iter()
            .map(|&t| {
                let guess = draft.next(&base, Recall);
                draft.push(&mut base, Recall, t);
                guess == t
            })
            .collect();
        let first = baseline.iter().position(|x| !*x);
        for (&m, (reps, ns, ids)) in modes.iter().zip(&bench) {
            let prefix = ids.iter().zip(truth).take_while(|(a, b)| a == b).count();
            let diff = if ids == truth { 0 } else { prefix + 1 };
            let n = ids.len() - usize::from(ids.last() == Some(&2));
            let mut counts = [0; 4];
            if !matches!(m, Dense | TeamDense | Simd) {
                let mut h = draft.init(&c, m);
                let mut missed = 0;
                for (j, &t) in truth.iter().enumerate() {
                    let good = draft.next(&h, m) == t;
                    if missed == 0 && !good {
                        missed = j + 1;
                    }
                    counts[0] += usize::from(good);
                    counts[1] += usize::from(good && !baseline[j]);
                    counts[2] += usize::from(!good && baseline[j]);
                    counts[3] += usize::from(good && first == Some(j));
                    draft.push(&mut h, m, t);
                }
                assert_eq!(missed, diff);
            }
            writeln!(
                results,
                "{}\t{m:?}\t{reps}\t{ns}\t{n}\t{}\t{diff}\t{}\t{}\t{}\t{}\t{}\t{prefix}",
                c.label,
                usize::from(ids == truth),
                truth.len(),
                counts[0],
                counts[1],
                counts[2],
                counts[3]
            )
            .unwrap();
            writeln!(raw, "{}\t{m:?}\t{:?}\t{}\t{ids:?}", c.label, c.p, c.limit).unwrap();
        }
    }
    fs::write(out.join("trials.tsv"), results).unwrap();
    fs::write(out.join("output.ids"), raw).unwrap();
}
