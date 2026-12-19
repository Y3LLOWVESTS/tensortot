// Numerical comparison adapter. Predictions cannot enter exact decoding.
use super::*;
use crate::paths::{self, D};
use std::{collections::BTreeMap, hint::black_box};
const F: usize = 768;
const B: usize = 24;
const K: usize = 16;
const LAYERS: [usize; 3] = [0, 5, 2];
const METHODS: [&str; 5] = ["orbit", "shuffle", "signed", "mapped", "pca"];
type Vector = Vec<f64>;
type Table = Vec<Vector>;
type Z = [f32; F];
type Scores = [f32; B];
struct Sample {
    x: State,
    pre: State,
    z: Z,
    y: State,
}
include!("basis.rs");
fn dot32(a: &State, b: &State) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}
fn norm(a: &State) -> f64 {
    dot32(a, a)
}
fn add(a: &State, b: &State) -> State {
    std::array::from_fn(|i| a[i] + b[i])
}
fn diff(a: &State, b: &State) -> State {
    std::array::from_fn(|i| a[i] - b[i])
}
fn accumulate(y: &mut State, cols: &[State], z: &[f32]) {
    for (col, &a) in cols.iter().zip(z) {
        for (v, &c) in y.iter_mut().zip(col) {
            *v += a * c;
        }
    }
}
fn parts(cols: &[State], z: &Z) -> Vec<State> {
    (0..B)
        .map(|b| {
            let mut v = [0.; D];
            accumulate(&mut v, &cols[b * 32..], &z[b * 32..b * 32 + 32]);
            v
        })
        .collect()
}
fn order(s: Scores) -> [usize; B] {
    let mut ids = std::array::from_fn(|i| i);
    ids.sort_unstable_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    ids
}
fn influence(z: &Z, n: &Z) -> Scores {
    std::array::from_fn(|i| (i * 32..i * 32 + 32).map(|j| z[j] * z[j] * n[j]).sum())
}
fn combine(v: &[State], ids: &[usize]) -> State {
    let mut y = [0.; D];
    for &i in ids {
        y = add(&y, &v[i]);
    }
    y
}
fn hindsight(y: &State, v: &[State]) -> ([usize; 6], [usize; 2]) {
    let mut r = *y;
    let mut greedy = [usize::MAX; 6];
    let mut gains = [0.; B];
    let mut pair = [0; 2];
    let mut best = f64::NEG_INFINITY;
    for j in 0..6 {
        let mut score = f64::NEG_INFINITY;
        for (i, w) in v.iter().enumerate() {
            if greedy[..j].contains(&i) {
                continue;
            }
            let a = 2. * dot32(&r, w) - norm(w);
            if j == 0 {
                gains[i] = a;
            }
            if a > score {
                score = a;
                greedy[j] = i;
            }
        }
        r = diff(&r, &v[greedy[j]]);
    }
    for i in 0..B {
        for j in i + 1..B {
            let a = gains[i] + gains[j] - 2. * dot32(&v[i], &v[j]);
            if a > best {
                best = a;
                pair = [i, j];
            }
        }
    }
    (greedy, pair)
}
fn sample(x: &State, pre: &State, z: &Z, y: &State) -> Sample {
    Sample {
        x: *x,
        pre: *pre,
        z: *z,
        y: *y,
    }
}
fn words(vocab: &[&str], s: &str) -> Vec<usize> {
    let mut p = vec![1];
    for w in s.split_whitespace() {
        let piece = format!("▁{w}");
        p.push(
            vocab
                .iter()
                .position(|&t| t == piece)
                .unwrap_or_else(|| panic!("missing {w}")),
        );
    }
    p
}
fn prefix(d: &Fused, p: &[usize]) -> Cache {
    let mut kv = Cache::new();
    for &t in &p[..p.len() - 1] {
        d.step(t, &mut kv);
    }
    kv
}
fn train(d: &Fused, h: &mut Packed, vocab: &[&str]) -> [Vec<Sample>; 3] {
    let mut data: [Vec<_>; 3] = std::array::from_fn(|_| vec![]);
    for s in [
        "The sun was hot",
        "A man had a small",
        "It was time to go",
        "My friend and I",
        "There was a big red",
        "The cat was very",
    ] {
        let p = words(vocab, s);
        let mut kv = prefix(d, &p);
        let mut t = *p.last().unwrap();
        for _ in 0..64 {
            let y = d.capture(t, &mut kv, |l, x, r, z, y| {
                if let Some(i) = LAYERS.iter().position(|&j| j == l) {
                    data[i].push(sample(x, r, z, y));
                }
            });
            t = h.pick(&y);
            if t == 2 {
                break;
            }
        }
    }
    data
}
#[derive(Default)]
struct Metric {
    err: f64,
    total: f64,
    stream: f64,
    per: Vec<f64>,
    zero: usize,
    decisions: usize,
    changed: usize,
    first: String,
    max_delta: f32,
    min_gap: f32,
}
impl Metric {
    fn update(&mut self, s: &Sample, y: &State) {
        let e = norm(&diff(y, &s.y));
        let n = norm(&s.y);
        self.err += e;
        self.total += n;
        self.stream += norm(&add(&s.pre, &s.y));
        if n > 0. {
            self.per.push((e / n).sqrt());
        } else {
            self.zero += 1;
        }
    }
    fn rel(&self) -> f64 {
        (self.err / self.total).sqrt()
    }
}
type Metrics = BTreeMap<(usize, &'static str, &'static str, usize), Metric>;
include!("anchor.rs");

struct Layer {
    cols: Vec<State>,
    norms: Z,
    prior: Scores,
    models: Vec<Anchor>,
}
impl Layer {
    fn new(d: &Fused, l: usize, t: &[Sample]) -> Self {
        let cols = d.weights(l);
        let norms = std::array::from_fn(|i| norm(&cols[i]) as f32);
        let mut prior = [0.; B];
        for s in t {
            for (a, x) in prior.iter_mut().zip(influence(&s.z, &norms)) {
                *a += x / t.len() as f32;
            }
        }
        let mx: Vector = (0..D)
            .map(|i| t.iter().map(|s| s.x[i] as f64).sum::<f64>() / t.len() as f64)
            .collect();
        let axes = pca(t, &mx);
        let models = METHODS
            .map(|name| Anchor::fit(name, t, &axes, &cols, &mx))
            .into_iter()
            .collect();
        Self {
            cols,
            norms,
            prior,
            models,
        }
    }
}
fn run_timing(d: &Fused, l: usize, a: &Layer, inputs: &[Sample], tsv: &mut String) {
    let subset = &inputs[..64];
    let m = &a.models[3];
    for i in 0..B {
        let z = d.group(l, &subset[0].x, i);
        assert_eq!(z, subset[0].z[i * 32..i * 32 + 32]);
    }
    for k in [0, 2, 6, 24] {
        let z = m.predict(&subset[0].x);
        let y = m.live(d, l, &a.cols, &subset[0].x, k);
        let mut copy = m.estimate(&z.0);
        for &b in &z.1[..k] {
            copy[b * 32..b * 32 + 32].copy_from_slice(&subset[0].z[b * 32..b * 32 + 32]);
        }
        let mut reference = [0.; D];
        accumulate(&mut reference, &a.cols, &copy);
        assert!(norm(&diff(&y, &reference)) < 1e-8 * (1. + norm(&reference)));
    }
    for rep in 0..3 {
        for j in 0..7 {
            let arm = (j + rep * 3) % 7;
            let (name, k) = match arm {
                0 => ("dense", 24),
                1 => ("mapped", 0),
                2 => ("mapped", 1),
                3 => ("mapped", 2),
                4 => ("mapped", 3),
                5 => ("mapped", 6),
                _ => ("pca", 2),
            };
            let predictor = if arm == 6 { &a.models[4] } else { m };
            let t = Instant::now();
            for s in subset {
                let y = if arm == 0 {
                    d.ff(l, black_box(&s.x))
                } else {
                    predictor.live(d, l, &a.cols, black_box(&s.x), k)
                };
                black_box(y);
            }
            let ns = t.elapsed().as_nanos();
            writeln!(
                tsv,
                "{l}\t{name}\t{k}\t{rep}\t64\t{ns}\t{}",
                if arm == 0 { 0 } else { predictor.bytes() }
            )
            .unwrap();
        }
    }
}

pub fn run(d: &Fused, h: &mut Packed, vocab: &[&str], out: &Path) {
    let t = train(d, h, vocab);
    let mut timing = String::from("layer\tmethod\tgroups\trep\tn\tns\tpredictor_bytes\n");
    let mut metrics = Metrics::new();
    let layers: Vec<_> = LAYERS
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let a = Layer::new(d, l, &t[i]);
            run_timing(d, l, &a, &t[i], &mut timing);
            a
        })
        .collect();
    fs::write(out.join("operator.tsv"), timing).unwrap();
    let mut cases: Vec<_> = CASES
        .iter()
        .map(|&(name, p)| (name, p.to_vec(), Some(refs(name))))
        .collect();
    for (name, s) in [
        ("rain", "It was a cold day"),
        ("water", "The little fish was in the water"),
        ("home", "One night a girl went home"),
    ] {
        cases.push((name, words(vocab, s), None));
    }
    let mut saved = String::from("split\tcase\tprefix_ids\tpositions\n");
    for (name, p, truth) in cases {
        let split = if truth.is_some() { "legacy" } else { "fresh" };
        let mut kv = prefix(d, &p);
        let mut pending = *p.last().unwrap();
        let mut count = 0;
        for pos in 0..if truth.is_some() { 64 } else { 16 } {
            let depth = p.len() - 1 + pos;
            let mut samples: [Option<Sample>; 3] = [None, None, None];
            let state = d.capture(pending, &mut kv, |l, x, r, z, y| {
                if let Some(i) = LAYERS.iter().position(|&j| j == l) {
                    samples[i] = Some(sample(x, r, z, y));
                }
            });
            let gold = h.pick(&state);
            let scores = h.scores.clone();
            let mut top = [f32::NEG_INFINITY; 2];
            for &v in &scores {
                if v > top[0] {
                    top = [v, top[0]];
                } else {
                    top[1] = top[1].max(v);
                }
            }
            if let Some(ids) = &truth {
                assert_eq!(gold, ids[pos]);
            }
            let replay = split == "fresh" || pos % 16 == 0;
            for (index, &l) in LAYERS.iter().enumerate() {
                let a = &layers[index];
                let s = samples[index].as_ref().unwrap();
                let v = parts(&a.cols, &s.z);
                let (greedy, pair) = hindsight(&s.y, &v);
                let mut judge = |method: &'static str, k: usize, y: State, check: bool| {
                    let q = metrics.entry((l, split, method, k)).or_default();
                    q.update(s, &y);
                    if check && replay {
                        let test = d.replay(&mut kv, depth, l, add(&s.pre, &y));
                        let id = h.pick(&test);
                        let delta = h
                            .scores
                            .iter()
                            .zip(&scores)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        if method == "full" {
                            assert_eq!(test.map(f32::to_bits), state.map(f32::to_bits));
                            assert_eq!(delta, 0.);
                        }
                        if method == "wrong" {
                            assert!(delta > 0.);
                        }
                        let gap = top[0] - top[1];
                        q.min_gap = if q.decisions == 0 {
                            gap
                        } else {
                            gap.min(q.min_gap)
                        };
                        q.decisions += 1;
                        q.max_delta = q.max_delta.max(delta);
                        if id != gold {
                            if q.changed == 0 {
                                q.first = format!("{name}/{}:{gold}>{id}", pos + 1);
                            }
                            q.changed += 1;
                        }
                    }
                };
                if pos == 0 {
                    let full = d.ff(l, &s.x);
                    assert_eq!(full.map(f32::to_bits), s.y.map(f32::to_bits));
                    let sum = combine(&v, &std::array::from_fn::<_, B, _>(|i| i));
                    assert!(norm(&diff(&sum, &full)) < 1e-8 * (1. + norm(&full)));
                    judge("full", 24, full, true);
                    let mut bad = s.z;
                    bad.rotate_left(32);
                    let mut y = [0.; D];
                    accumulate(&mut y, &a.cols, &bad);
                    judge("wrong", 24, y, true);
                }
                judge("zero", 0, [0.; D], false);
                judge("best_pair", 2, combine(&v, &pair), true);
                for (method, idx) in [
                    ("static", order(a.prior)),
                    ("magnitude", order(influence(&s.z, &[1.; F]))),
                    ("influence", order(influence(&s.z, &a.norms))),
                ] {
                    for k in [1, 2, 3, 6] {
                        judge(method, k, combine(&v, &idx[..k]), false);
                    }
                }
                for k in [1, 2, 3, 6] {
                    judge("greedy", k, combine(&v, &greedy[..k]), k == 2);
                }
                for (m, key) in a.models.iter().zip([
                    "orbit_zero",
                    "shuffle_zero",
                    "signed_zero",
                    "mapped_zero",
                    "pca_zero",
                ]) {
                    let (feat, idx) = m.predict(&s.x);
                    let est = m.estimate(&feat);
                    let choice = order(influence(&est, &a.norms));
                    let mut y = m.base(&feat);
                    judge(m.name, 0, y, false);
                    for i in 0..6 {
                        let b = idx[i];
                        let z: [f32; 32] =
                            std::array::from_fn(|j| s.z[32 * b + j] - est[32 * b + j]);
                        accumulate(&mut y, &a.cols[b * 32..], &z);
                        let k = i + 1;
                        if [1, 2, 3, 6].contains(&k) {
                            judge(key, k, combine(&v, &choice[..k]), false);
                            let check = k == 2 && matches!(m.name, "mapped" | "pca" | "signed");
                            if check && replay {
                                let live = m.live(d, l, &a.cols, &s.x, k);
                                assert_eq!(live.map(f32::to_bits), y.map(f32::to_bits));
                            }
                            judge(m.name, k, y, check);
                        }
                    }
                }
            }
            if replay {
                kv.rewind(depth);
                assert_eq!(
                    d.step(pending, &mut kv).map(f32::to_bits),
                    state.map(f32::to_bits)
                );
            }
            count += 1;
            pending = gold;
            if gold == 2 {
                break;
            }
        }
        writeln!(saved, "{split}\t{name}\t{p:?}\t{count}").unwrap();
    }
    fs::write(out.join("cases.tsv"), saved).unwrap();
    let mut log=String::from("layer\tsplit\tmethod\tgroups\tn\tupdate_rel\tstream_rel\tp95\tzero_den\treplayed\tchanged\tfirst_change\tmax_logit_delta\tmin_unique_gap\n");
    for (&(l, split, name, k), q) in &mut metrics {
        q.per.sort_by(f64::total_cmp);
        let p95 = q.per[(q.per.len() * 95).div_ceil(100).saturating_sub(1)];
        writeln!(
            log,
            "{l}\t{split}\t{name}\t{k}\t{}\t{:.7}\t{:.7}\t{p95:.7}\t{}\t{}\t{}\t{}\t{:.7}\t{:.7}",
            q.per.len() + q.zero,
            q.rel(),
            (q.err / q.stream).sqrt(),
            q.zero,
            q.decisions,
            q.changed,
            q.first,
            q.max_delta,
            q.min_gap
        )
        .unwrap();
    }
    fs::write(out.join("field.tsv"), log).unwrap();
    println!(
        "Field | {} calibration positions | fresh two-group update error and changed IDs",
        t[0].len()
    );
    for l in LAYERS {
        let get = |n| &metrics[&(l, "fresh", n, 2)];
        let report = |q: &Metric| format!("{:.1}% {}/{}", q.rel() * 100., q.changed, q.decisions);
        println!(
            "L{l} | best pair {} | mapped+repair {} | PCA+repair {}",
            report(get("best_pair")),
            report(get("mapped")),
            report(get("pca"))
        );
    }
}
