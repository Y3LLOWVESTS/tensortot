use super::*;
use crate::paths::{self, D};
const F: usize = 768;
const B: usize = 24;
const K: usize = 16;
const LAYERS: [usize; 6] = [0, 1, 2, 3, 4, 5];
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
include!("../tt04/src/basis.rs");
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
fn train(d: &Fused, h: &mut Packed, vocab: &[&str]) -> [Vec<Sample>; 6] {
    let mut data: [Vec<_>; 6] = std::array::from_fn(|_| vec![]);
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
include!("../tt04/src/anchor.rs");
pub struct Bank {
    cols: Vec<State>,
    models: Vec<Anchor>,
}
pub fn fit(d: &Fused, h: &mut Packed, v: &[&str], out: &Path) -> Vec<Bank> {
    let t = train(d, h, v);
    let mut log = String::from("layer\trep\tcount\tdense_ns\tmapped2_ns\n");
    let mut elapsed = [0u128; 2];
    let banks = t
        .iter()
        .enumerate()
        .map(|(l, rows)| {
            assert_eq!(rows.len(), 384);
            let cols = d.weights(l);
            let mx: Vector = (0..D)
                .map(|i| rows.iter().map(|s| s.x[i] as f64).sum::<f64>() / rows.len() as f64)
                .collect();
            let axes = pca(rows, &mx);
            let models = METHODS
                .map(|name| Anchor::fit(name, rows, &axes, &cols, &mx))
                .into_iter()
                .collect::<Vec<_>>();
            let m = &models[3];
            let s = &rows[0];
            let y = m.live(d, l, &cols, &s.x, 24);
            assert!(norm(&diff(&s.y, &y)) < 1e-8 * (1. + norm(&s.y)));
            for rep in 0..2 {
                let mut ns = [0; 2];
                for o in 0..2 {
                    let i = (rep + o + l) % 2;
                    let start = Instant::now();
                    for r in &rows[..64] {
                        std::hint::black_box(if i == 0 {
                            d.ff(l, &r.x)
                        } else {
                            m.live(d, l, &cols, &r.x, 2)
                        });
                    }
                    ns[i] = start.elapsed().as_nanos();
                    elapsed[i] += ns[i];
                }
                writeln!(log, "{l}\t{rep}\t64\t{}\t{}", ns[0], ns[1]).unwrap();
            }
            Bank { cols, models }
        })
        .collect::<Vec<_>>();
    fs::write(out.join("operator.tsv"), log).unwrap();
    println!("FFN alone, 6 layers | dense {:.2} mapped+2 {:.2} us | {:.2}x | extra arrays {} B for five banks",elapsed[0] as f64/768000.,elapsed[1] as f64/768000.,elapsed[0] as f64/elapsed[1] as f64,6*(5*banks[0].models[0].bytes()+F*D*4));
    banks
}
pub fn step(d: &Fused, banks: &[Bank], a: Arm, t: usize, kv: &mut Cache) -> State {
    if a.mask == 0 {
        return d.step(t, kv);
    }
    d.routed(t, kv, |l, x| {
        if a.mask & (1 << l) == 0 {
            return None;
        }
        let b = &banks[l];
        Some(b.models[a.method].live(d, l, &b.cols, x, a.k))
    })
}
pub fn prompts(v: &[&str]) -> Vec<(&'static str, Vec<usize>)> {
    let mut p: Vec<_> = CASES.iter().map(|&(n, x)| (n, x.to_vec())).collect();
    for (n, s) in [
        ("dog", "The dog went to the water"),
        ("friend", "My little friend had a red"),
        ("night", "One cold night the cat was"),
    ] {
        p.push((n, words(v, s)));
    }
    p
}
