// Isolated numerical comparison adapter. No candidate ever changes the generating model.
use crate::{
    head::Packed,
    model::{Cache, Fused, State},
    paths::{self, D, R},
    refs, CASES,
};
use std::{fmt::Write as _, path::Path};
const F: usize = 768;
type Vector = Vec<f64>;
type Table = Vec<Vector>;
struct Row {
    x: Vector,
    y: Vector,
}
fn collect(
    d: &Fused,
    h: &mut Packed,
    prompt: &[usize],
    check: Option<Vec<usize>>,
) -> [Vec<Row>; 2] {
    let mut kv = Cache::new();
    let mut rows = [Vec::new(), Vec::new()];
    for &t in &prompt[..prompt.len() - 1] {
        d.step(t, &mut kv);
    }
    let mut pending = *prompt.last().unwrap();
    for pos in 0..64 {
        let state = d.trace(pending, &mut kv, |layer, x, g, u| {
            if layer == 0 || layer == 5 {
                rows[layer / 5].push(Row {
                    x: x.iter().map(|v| *v as f64).collect(),
                    y: g.iter().chain(u.iter()).map(|v| *v as f64).collect(),
                });
            }
        });
        pending = h.pick(&state);
        if let Some(ids) = &check {
            assert_eq!(pending, ids[pos]);
        }
        if pending == 2 {
            break;
        }
    }
    rows
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn center(r: &[Row], input: bool) -> Vector {
    let mut mu = vec![0.; if input { D } else { 2 * F }];
    for row in r {
        let v = if input { &row.x } else { &row.y };
        for (a, b) in mu.iter_mut().zip(v) {
            *a += b / r.len() as f64;
        }
    }
    mu
}
// Training-only ordinary low-rank control. Four covariance power steps with reorthogonalization.
fn pca(train: &[Row], mx: &Vector) -> Table {
    let x: Table = train
        .iter()
        .map(|r| r.x.iter().zip(mx).map(|(x, m)| x - m).collect())
        .collect();
    let mut basis: Table = vec![];
    for k in 0..2 * R {
        let mut v = x[(k * 13) % x.len()].clone();
        for _ in 0..4 {
            let mut w = vec![0.; D];
            for s in &x {
                let c = dot(s, &v);
                for (a, b) in w.iter_mut().zip(s) {
                    *a += c * b;
                }
            }
            for _ in 0..2 {
                for b in &basis {
                    let c = dot(b, &w);
                    for (a, t) in w.iter_mut().zip(b) {
                        *a -= c * t;
                    }
                }
            }
            let n = dot(&w, &w).sqrt();
            assert!(n > 1e-14);
            for a in &mut w {
                *a /= n;
            }
            v = w;
        }
        basis.push(v);
    }
    basis
}
// Map signed activation coordinates to fixed samples, never move the dots.
// Largest |PC| gets largest |triangle| by the rearrangement inequality.
fn coordinates(mode: &str, side: usize, axes: &Table) -> Table {
    let raw = paths::bank(mode, side);
    raw.iter()
        .enumerate()
        .map(|(i, w)| {
            let pc = &axes[2 * i + side];
            if mode == "axes" {
                return pc.clone();
            }
            if !matches!(mode, "mapped" | "signed") {
                return w.iter().map(|&v| v as f64).collect();
            }
            let mut cols: Vec<_> = (0..D).collect();
            cols.sort_by(|&a, &b| pc[b].abs().total_cmp(&pc[a].abs()));
            let mut ticks: Vec<_> = (0..D).filter(|&j| w[j] != 0).collect();
            ticks.sort_by_key(|&j| std::cmp::Reverse(w[j].abs()));
            let mut v = vec![0.; D];
            for (idx, j) in cols.into_iter().zip(ticks) {
                let polarity = if pc[idx].is_sign_negative() { -1 } else { 1 };
                let flip = polarity * w[j].signum();
                let coeff = if mode == "signed" {
                    w[j].signum()
                } else {
                    w[j]
                };
                v[idx] = (flip * coeff) as f64;
            }
            v
        })
        .collect()
}
struct Map {
    bank: Table,
    shift: Vector,
    coef: Table,
}
impl Map {
    fn fit(train: &[Row], mx: &Vector, my: &Vector, mut bank: Table) -> Self {
        let mut shift = vec![];
        for b in &mut bank {
            let off = dot(b, mx);
            let scale = (train
                .iter()
                .map(|r| (dot(&r.x, b) - off).powi(2))
                .sum::<f64>()
                / train.len() as f64)
                .sqrt()
                .max(1e-12);
            for w in b.iter_mut() {
                *w /= scale;
            }
            shift.push(off / scale);
        }
        let mut a = vec![vec![0.; R]; R];
        let mut coef = vec![vec![0.; R]; F * 2];
        for row in train {
            let z: Vector = bank
                .iter()
                .zip(&shift)
                .map(|(b, s)| dot(b, &row.x) - s)
                .collect();
            for (i, t) in a.iter_mut().enumerate() {
                for j in 0..R {
                    t[j] += z[i] * z[j];
                }
            }
            for (i, t) in coef.iter_mut().enumerate() {
                for j in 0..R {
                    t[j] += z[j] * (row.y[i] - my[i]);
                }
            }
        }
        for i in 0..R {
            a[i][i] += 0.02 * train.len() as f64;
            for j in 0..=i {
                let t = a[i][j] - dot(&a[i][..j], &a[j][..j]);
                a[i][j] = if i == j {
                    assert!(t > 0.);
                    t.sqrt()
                } else {
                    t / a[j][j]
                };
            }
        }
        for c in &mut coef {
            for i in 0..R {
                c[i] = (c[i] - dot(&a[i][..i], &c[..i])) / a[i][i];
            }
            for i in (0..R).rev() {
                c[i] = (c[i] - (i + 1..R).map(|j| c[j] * a[j][i]).sum::<f64>()) / a[i][i];
            }
        }
        Self { bank, shift, coef }
    }
    fn z(&self, row: &Row) -> Vector {
        self.bank
            .iter()
            .zip(&self.shift)
            .map(|(b, s)| dot(b, &row.x) - s)
            .collect()
    }
    fn residual(&self, t: &[Row], my: &Vector) -> Table {
        let mut result = vec![vec![0.; t.len()]; F * 2];
        for (j, r) in t.iter().enumerate() {
            let z = self.z(r);
            for (i, c) in self.coef.iter().enumerate() {
                result[i][j] = r.y[i] - my[i] - dot(&z, c);
            }
        }
        result
    }
}
// Minimize both gate and up sum/difference errors over all 105 matchings per 8-channel block.
fn match8(mask: usize, cost: &[[f64; 8]; 8], memo: &mut [(f64, usize); 256]) -> f64 {
    if mask == 0 {
        return 0.;
    }
    if memo[mask].0.is_finite() {
        return memo[mask].0;
    }
    let i = mask.trailing_zeros() as usize;
    let rest = mask ^ (1 << i);
    for j in i + 1..8 {
        if rest & (1 << j) == 0 {
            continue;
        }
        let v = cost[i][j] + match8(rest ^ (1 << j), cost, memo);
        if v < memo[mask].0 {
            memo[mask] = (v, j);
        }
    }
    memo[mask].0
}
type Pair = (usize, usize);
fn match_rows(a: &Table, b: &Table) -> Vec<Pair> {
    let mut pairs = vec![];
    for start in (0..F).step_by(8) {
        let mut cost = [[0.; 8]; 8];
        for i in 0..8 {
            for j in i + 1..8 {
                for off in [start, start + F] {
                    for p in 0..a[0].len() {
                        cost[i][j] += (a[i + off][p] + a[j + off][p]).powi(2)
                            + (b[i + off][p] - b[j + off][p]).powi(2);
                    }
                }
            }
        }
        let mut memo = [(f64::INFINITY, 0); 256];
        let mut mask = 255;
        match8(mask, &cost, &mut memo);
        while mask > 0 {
            let i = mask.trailing_zeros() as usize;
            let j = memo[mask].1;
            pairs.push((start + i, start + j));
            mask ^= (1 << i) | (1 << j);
        }
    }
    pairs
}
fn silu(x: f64) -> f64 {
    x / (1. + (-x).exp())
}
fn mix(y: &[f64], i: usize) -> f64 {
    silu(y[i]) * y[i + F]
}
struct Compiled {
    pairs: Vec<Pair>,
    weights: Table,
    skip: Vec<bool>,
}
impl Compiled {
    fn build(a: &Map, b: &Map, pairs: Vec<Pair>) -> Self {
        let mut weights = vec![vec![0.; R]; 2 * F];
        for &(i, j) in &pairs {
            for o in [0, F] {
                for k in 0..R {
                    weights[o + i][k] = (a.coef[o + i][k] + a.coef[o + j][k]) * 0.5;
                    weights[o + j][k] = (b.coef[o + i][k] - b.coef[o + j][k]) * 0.5;
                }
            }
        }
        Self {
            pairs,
            weights,
            skip: vec![false; F / 2],
        }
    }
    fn apply(&self, a: &Map, b: &Map, my: &Vector, r: &Row) -> Vector {
        let z = a.z(r);
        let w = b.z(r);
        let mut y = my.clone();
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            for o in [0, F] {
                if self.skip[p] {
                    // Simulate an exact row fallback using already recorded teacher values.
                    y[o + i] = r.y[o + i];
                    y[o + j] = r.y[o + j];
                } else {
                    let e = dot(&z, &self.weights[o + i]);
                    let d = dot(&w, &self.weights[o + j]);
                    y[o + i] += e + d;
                    y[o + j] += e - d;
                }
            }
        }
        y
    }
    fn rescue(&mut self, a: &Map, b: &Map, m: &Vector, t: &[Row]) {
        let mut loss = vec![0.; F / 2];
        for r in t {
            let y = self.apply(a, b, m, r);
            for (p, &(i, j)) in self.pairs.iter().enumerate() {
                loss[p] +=
                    (mix(&y, i) - mix(&r.y, i)).powi(2) + (mix(&y, j) - mix(&r.y, j)).powi(2);
            }
        }
        let mut order: Vec<_> = (0..F / 2).collect();
        order.sort_by(|&i, &j| loss[j].total_cmp(&loss[i]));
        for &p in &order[..F / 16] {
            self.skip[p] = true;
        }
    }
}
fn measure(t: &[Row], my: &Vector, apply: impl Fn(&Row) -> Vector) -> [f64; 4] {
    let mut error = [0.; 4];
    let mut norm = [0.; 4];
    for r in t {
        let y = apply(r);
        for i in 0..F {
            for j in 0..2 {
                let ix = i + j * F;
                let e = (y[ix] - r.y[ix]).powi(2);
                error[j] += e;
                norm[j] += r.y[ix] * r.y[ix];
                error[3] += e;
                norm[3] += (r.y[ix] - my[ix]).powi(2);
            }
            error[2] += (mix(&y, i) - mix(&r.y, i)).powi(2);
            norm[2] += mix(&r.y, i).powi(2);
        }
    }
    std::array::from_fn(|j| {
        assert!(norm[j] > 0. && error[j].is_finite());
        (error[j] / norm[j]).sqrt()
    })
}
fn select(
    t: &[Row],
    train: &[Row],
    k: usize,
    policy: &str,
    predict: impl Fn(&Row) -> Vector,
) -> [f64; 2] {
    let loss = |row: &Row, i: usize| mix(&row.y, i).powi(2);
    let avg: Vector = (0..F)
        .map(|i| train.iter().map(|r| loss(r, i)).sum::<f64>())
        .collect();
    let (mut kept, mut all) = (0., 0.);
    for row in t {
        let pred = predict(row);
        let score: Vector = (0..F)
            .map(|i| match policy {
                "oracle" => loss(row, i),
                "static" => avg[i],
                _ => mix(&pred, i).powi(2),
            })
            .collect();
        let mut order: Vec<_> = (0..F).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        kept += order[..k].iter().map(|&i| loss(row, i)).sum::<f64>();
        all += (0..F).map(|i| loss(row, i)).sum::<f64>();
    }
    [kept / all, (1. - kept / all).max(0.).sqrt()]
}
pub fn run(d: &Fused, h: &mut Packed, vocab: &[&str], out: &Path) {
    let mut train = [vec![], vec![]];
    let mut test = [vec![], vec![]];
    for seed in [
        "The sun was hot",
        "A man had a small",
        "It was time to go",
        "My friend and I",
        "There was a big red",
        "The cat was very",
    ] {
        let mut prompt = vec![1];
        for w in seed.split_whitespace() {
            let word = format!("▁{w}");
            prompt.push(
                vocab
                    .iter()
                    .position(|&s| s == word)
                    .unwrap_or_else(|| panic!("need word {word}")),
            );
        }
        for (dest, src) in train.iter_mut().zip(collect(d, h, &prompt, None)) {
            dest.extend(src);
        }
    }
    for (name, ids) in CASES {
        for (dest, src) in test.iter_mut().zip(collect(d, h, ids, Some(refs(name)))) {
            dest.extend(src);
        }
    }
    let mut log =
        String::from("layer\tmap\tgate_rel_l2\tup_rel_l2\tproduct_rel_l2\tcentered_joint_rel_l2\n");
    let mut routing =
        String::from("layer\trouter\tkept_channels\tenergy_fraction\tproduct_rel_l2\n");
    for idx in 0..2 {
        let t = &train[idx];
        let v = &test[idx];
        let mx = center(t, true);
        let my = center(t, false);
        let x: [i32; D] = std::array::from_fn(|j| (v[0].x[j] * 4096.).round() as i32);
        let terms = paths::proof(&x);
        let act: State = std::array::from_fn(|i| v[0].x[i] as f32);
        let check = d.pair(idx * 5, &act);
        assert!(v[0].y.iter().zip(check).all(|(&a, b)| a == b as f64));
        println!(
            "layer {} calibration {} evaluation {} | flat=orbit | exact ramp terms {terms}/4608",
            idx * 5,
            t.len(),
            v.len()
        );
        let mut report = |name: &str, e: [f64; 4]| {
            writeln!(
                log,
                "{}\t{name}\t{:.6}\t{:.6}\t{:.6}\t{:.6}",
                idx * 5,
                e[0],
                e[1],
                e[2],
                e[3]
            )
            .unwrap();
            if [
                "orbit_match",
                "orbit_repair",
                "pca24",
                "mapped_match",
                "signed_match",
            ]
            .contains(&name)
            {
                println!(
                    "{name} | gate/up product rel L2 {:.3} | centered {:.3}",
                    e[2], e[3]
                );
            }
        };
        let mut router = |name: &str, pred: &dyn Fn(&Row) -> Vector| {
            for k in [48, 96, 192] {
                let a = select(v, t, k, name, pred);
                writeln!(
                    routing,
                    "{}\t{name}\t{k}\t{:.6}\t{:.6}",
                    idx * 5,
                    a[0],
                    a[1]
                )
                .unwrap();
            }
        };
        router("oracle", &|_| vec![]);
        router("static", &|_| vec![]);
        report("mean", measure(v, &my, |_| my.clone()));
        let axes = pca(t, &mx);
        if idx == 0 {
            let rows: Vec<[i16; D]> = (0..2)
                .flat_map(|s| coordinates("mapped", s, &axes))
                .map(|v| std::array::from_fn(|i| v[i] as i16))
                .collect();
            let inputs: Vec<[i16; D]> = v
                .iter()
                .map(|r| {
                    let peak = r.x.iter().fold(0f64, |m, t| m.max(t.abs()));
                    assert!(peak > 0.);
                    std::array::from_fn(|i| (r.x[i] * 127. / peak).round() as i16)
                })
                .collect();
            let mut timings = String::from("map\tbank_payload_B\trep\tinputs\tns\n");
            crate::access::measure(&rows, &inputs, &mut timings);
            std::fs::write(out.join("access.tsv"), timings).unwrap();
        }
        for mode in ["orbit", "shuffle", "walsh", "mapped", "signed", "axes"] {
            let build = |side| Map::fit(t, &mx, &my, coordinates(mode, side, &axes));
            let a = build(0);
            let b = build(1);
            let adjacent = Compiled::build(&a, &b, (0..F).step_by(2).map(|i| (i, i + 1)).collect());
            report(
                &format!("{mode}_adjacent"),
                measure(v, &my, |r| adjacent.apply(&a, &b, &my, r)),
            );
            let pairs = match_rows(&a.residual(t, &my), &b.residual(t, &my));
            let mut c = Compiled::build(&a, &b, pairs);
            router(mode, &|r| c.apply(&a, &b, &my, r));
            report(
                &format!("{mode}_match"),
                measure(v, &my, |r| c.apply(&a, &b, &my, r)),
            );
            c.rescue(&a, &b, &my, t);
            report(
                &format!("{mode}_repair"),
                measure(v, &my, |r| c.apply(&a, &b, &my, r)),
            );
        }
        let a = Map::fit(t, &mx, &my, axes[..R].to_vec());
        router("pca24", &|r| {
            let z = a.z(r);
            a.coef
                .iter()
                .zip(&my)
                .map(|(c, b)| dot(c, &z) + b)
                .collect()
        });
        let mut repair = Compiled::build(&a, &a, (0..F).step_by(2).map(|i| (i, i + 1)).collect());
        repair.rescue(&a, &a, &my, t);
        report(
            "pca24_repair",
            measure(v, &my, |r| repair.apply(&a, &a, &my, r)),
        );
        report(
            "pca24",
            measure(v, &my, |r| {
                let z = a.z(r);
                a.coef
                    .iter()
                    .zip(&my)
                    .map(|(c, b)| dot(c, &z) + b)
                    .collect()
            }),
        );
    }
    std::fs::write(out.join("field.tsv"), log).unwrap();
    std::fs::write(out.join("routing.tsv"), routing).unwrap();
}
