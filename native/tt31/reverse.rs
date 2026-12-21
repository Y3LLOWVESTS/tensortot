const R_DIM: usize = 25;
type RVec = [f32; R_DIM];

#[derive(Default)]
struct History31 {
    h: Trail,
    prev: [f32; 8],
    older: [f32; 8],
    steps: usize,
}
impl History31 {
    fn vector(&self, m: &Model26) -> [f32; 8] {
        self.h.h.vector(&m.f.drives).map(|a| a as f32 / 128.)
    }
    fn push(&mut self, m: &Model26, id: usize) {
        self.older = self.prev;
        self.prev = self.vector(m);
        self.h.add(m, id, true);
        self.steps += 1;
    }
    fn features(&self, m: &Model26) -> RVec {
        let now = self.vector(m);
        let mut x = [0.; R_DIM];
        x[0] = 1.;
        for i in 0..8 {
            x[1 + i] = now[i];
            if self.steps >= 2 {
                x[9 + i] = (now[i] - self.prev[i]) * 0.5;
            }
            if self.steps >= 3 {
                x[17 + i] = (now[i] - 2. * self.prev[i] + self.older[i]) * 0.25;
            }
        }
        x
    }
}
struct Reverse31 {
    rows: Vec<RVec>,
    dim: usize,
}
impl Reverse31 {
    fn new(dim: usize) -> Self {
        Self {
            rows: vec![[0.; R_DIM]; VOC],
            dim,
        }
    }
    #[inline]
    fn residual(&self, t: usize, x: &RVec) -> f32 {
        self.rows[t][..self.dim]
            .iter()
            .zip(x)
            .map(|(a, b)| a * b)
            .sum()
    }
    fn learn(&mut self, rows: &[Lesson31], part: Option<usize>) {
        for _ in 0..4 {
            for r in rows {
                let target = part.map_or(r.target, |i| r.parts[i]);
                let err =
                    (target - self.residual(r.a, &r.x) + self.residual(r.b, &r.x)).clamp(-4., 4.);
                let norm = 1. + 2. * r.x[..self.dim].iter().map(|v| v * v).sum::<f32>();
                let eta = 0.18 * err / norm;
                for i in 0..self.dim {
                    let d = eta * r.x[i];
                    self.rows[r.a][i] = self.rows[r.a][i] * 0.9999 + d;
                    self.rows[r.b][i] = self.rows[r.b][i] * 0.9999 - d;
                }
            }
        }
    }
}
struct Lesson31 {
    a: usize,
    b: usize,
    x: RVec,
    target: f32,
    parts: [f32; 3],
}
impl Model26<'_> {
    fn trace31(&self, l: &Lab, t: usize, k: &mut Cache) -> [State; 7] {
        l.panels
            .trace31::<4, false>(t, k, &l.first, &l.tiles, &self.plan, &mut [0; 6])
    }
    fn gate_candidates31(
        &self,
        h: &History31,
        s: &mut Scratch,
        v: Variant,
        mut visit: impl FnMut(usize, f32),
    ) {
        let base = select(&self.f, &h.h.h, v, s, None);
        let threshold = (s.score[base.token] / 32).max(1);
        for &id in &s.touched {
            let id = id as usize;
            let raw = s.score[id];
            if raw >= threshold {
                visit(id, (raw as f32).ln() + self.g.adjustment(&h.h.g, id));
            }
        }
    }
    fn reverse31(&self, h: &History31, s: &mut Scratch, v: Variant, fit: &Reverse31) -> usize {
        let x = h.features(self);
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        self.gate_candidates31(h, s, v, |id, base| {
            let score = base + fit.residual(id, &x);
            if score > best.0 || (score == best.0 && id < best.1) {
                best = (score, id);
            }
        });
        assert!(best.1 < VOC);
        best.1
    }
    fn reverse_reply31(&self, p: &Case, v: Variant, fit: &Reverse31) -> Vec<usize> {
        let mut h = History31::default();
        let mut s = Scratch::new();
        let mut ids = Vec::with_capacity(p.limit);
        for &id in &p.p {
            h.push(self, id);
        }
        for _ in 0..p.limit {
            let id = self.reverse31(&h, &mut s, v, fit);
            ids.push(id);
            if id == 2 {
                break;
            }
            h.push(self, id);
        }
        ids
    }
}
fn margins31(head: &Head, trace: &[State; 7], a: usize, b: usize) -> [f32; 7] {
    std::array::from_fn(|i| head.score31(&trace[i], a) - head.score31(&trace[i], b))
}
fn fit31(
    m: &Model26,
    l: &mut Lab,
    samples: &[branch::Sample],
    all: &[Case],
    v: Variant,
) -> (Reverse31, Reverse31) {
    let mut rows = Vec::new();
    let mut decisions = 0;
    let mut curves = [0f64; 7];
    let mut pairs = 0;
    let mut stream = usize::MAX;
    let mut h = History31::default();
    let mut cache = Cache::new();
    let mut s = Scratch::new();
    let mut trace = [[0.; 288]; 7];
    team::set(true);
    for row in samples.iter().take_while(|r| r.stream < 48) {
        assert!(all.iter().all(|c| !row.past.starts_with(&c.p)));
        if row.stream != stream {
            stream = row.stream;
            h = History31::default();
            cache = Cache::new();
            for &id in &row.past {
                h.push(m, id);
                trace = m.trace31(l, id, &mut cache);
            }
        } else {
            let id = *row.past.last().unwrap();
            trace = m.trace31(l, id, &mut cache);
            h.push(m, id);
        }
        assert_eq!(cache.position(), row.past.len());
        let gold = l.h.pick(&trace[6]);
        assert_eq!(
            gold, row.top[0].0,
            "calibration verifier mismatch stream {stream}"
        );
        let mut cand = Vec::new();
        m.gate_candidates31(&h, &mut s, v, |id, score| cand.push((id, score)));
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let (b, base) = cand[0];
        let x = h.features(m);
        decisions += 1;
        // Correct actual verifier score differences, not one-hot token labels.
        // Top field competitors and teacher top-16 members inside the same gate.
        for (j, &(a, score)) in cand.iter().enumerate().skip(1) {
            if j >= 5 && !row.top.iter().any(|p| p.0 == a) {
                continue;
            }
            let d = margins31(m.head, &trace, a, b);
            let target = (d[6] - (score - base)).clamp(-12., 12.);
            let anchor = d[0] - (score - base);
            let slope = 6. * (d[1] - d[0]);
            let curvature: f32 = (2..7)
                .map(|i| (7 - i) as f32 * (d[i] - 2. * d[i - 1] + d[i - 2]))
                .sum();
            assert!((anchor + slope + curvature - (d[6] - (score - base))).abs() < 0.01);
            rows.push(Lesson31 {
                a,
                b,
                x,
                target,
                parts: [anchor, slope, curvature].map(|x| x.clamp(-24., 24.)),
            });
            for i in 0..7 {
                curves[i] += f64::from(d[i].abs());
            }
            pairs += 1;
        }
    }
    team::set(false);
    assert!(pairs > 0);
    let mut a = Reverse31::new(9);
    let mut b = Reverse31::new(R_DIM);
    a.learn(&rows, None);
    for part in 0..3 {
        let mut component = Reverse31::new(R_DIM);
        component.learn(&rows, Some(part));
        for (dst, src) in b.rows.iter_mut().zip(component.rows) {
            for (x, y) in dst.iter_mut().zip(src) {
                *x += y;
            }
        }
    }
    println!("Reverse fit | {} independent teacher decisions | {} exact margin pairs | {} bytes per table",decisions,pairs,VOC*R_DIM*4);
    println!(
        "Calibration mean |D0..D6| {:?}",
        curves.map(|x| x / pairs as f64)
    );
    (a, b)
}
pub fn direct(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    tokens: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
) {
    let start = Instant::now();
    let f = Fields::fit(cache, all, tokens, l.dense.field_drives());
    let (lessons, samples) = branch::Lessons::restore(l, all, cache);
    let branch = lessons.train(6);
    let mut labels = vec![1023; VOC];
    for (i, &t) in branch.vocabulary().iter().enumerate() {
        labels[t] = i;
    }
    let mut m = Model26 {
        branch,
        address: lessons.tables,
        labels,
        f,
        g: learn(&samples),
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
        head,
    };
    let v = recipe(0);
    let (rev, grad) = fit31(&m, l, &samples, all, v);
    println!(
        "Fit {:.2}s | frozen before evaluation",
        start.elapsed().as_secs_f64()
    );
    let r = references(
        l,
        all.iter()
            .filter(|p| mode == "full" || STRESS.contains(&p.label.as_str()) || p.set == "dev")
            .take(if mode == "micro" { 3 } else { all.len() }),
    );
    let n: usize = r.iter().map(|a| a.gold.len()).sum();
    let dense = n as f64 / r.iter().map(|a| a.dense).sum::<f64>();
    let team = n as f64 / r.iter().map(|a| a.team).sum::<f64>();
    println!(
        "{} starts | {} decisions | Dense {:.1} | TeamDense {:.1} | 400x {:.3} us",
        r.len(),
        n,
        dense,
        team,
        2500. / dense
    );
    let mut audit=String::from("case\tstep\tgate\tgold\treverse\tgradient\tcovered\td0\td1\td2\td3\td4\td5\td6\tg1\tg2\tg3\tg4\tg5\tg6\tk2\tk3\tk4\tk5\tk6\tbound_rows\texact_rows\n");
    let mut hits = [0; 3];
    let mut covered = 0;
    team::set(true);
    for a in &r {
        let mut h = History31::default();
        let mut s = Scratch::new();
        let mut k = Cache::new();
        let mut trace = [[0.; 288]; 7];
        for &t in &a.p.p {
            h.push(&m, t);
            trace = m.trace31(l, t, &mut k);
        }
        for (i, &gold) in a.gold.iter().enumerate() {
            let gate = m.predict(&h.h, &mut s, v, true).0;
            let mut present = false;
            let mut base_candidate = usize::MAX;
            let mut peak = f32::NEG_INFINITY;
            m.gate_candidates31(&h, &mut s, v, |id, z| {
                present |= id == gold;
                if z > peak || (z == peak && id < base_candidate) {
                    peak = z;
                    base_candidate = id;
                }
            });
            assert_eq!(gate, base_candidate);
            let a1 = m.reverse31(&h, &mut s, v, &rev);
            let a2 = m.reverse31(&h, &mut s, v, &grad);
            let exact = m
                .bands
                .seeded::<true, false>(&mut l.bound, head, &l.h, &trace[6], gate);
            assert_eq!(exact, gold, "trace proof mismatch");
            for (j, id) in [gate, a1, a2].into_iter().enumerate() {
                hits[j] += usize::from(id == gold);
            }
            covered += usize::from(present);
            let d = margins31(head, &trace, gold, gate);
            write!(
                audit,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                a.p.label,
                i,
                gate,
                gold,
                a1,
                a2,
                usize::from(present)
            )
            .unwrap();
            for x in d {
                write!(audit, "\t{:.6}", x).unwrap();
            }
            for i in 1..7 {
                write!(audit, "\t{:.6}", d[i] - d[i - 1]).unwrap();
            }
            for i in 2..7 {
                write!(audit, "\t{:.6}", d[i] - 2. * d[i - 1] + d[i - 2]).unwrap();
            }
            writeln!(audit, "\t{}\t{}", m.bands.touched, m.bands.survivors).unwrap();
            if i + 1 < a.gold.len() {
                h.push(&m, gold);
                trace = m.trace31(l, gold, &mut k);
            }
        }
    }
    team::set(false);
    atomic(&out.join("margins.tsv"), &audit);
    println!("Teacher prefix hits | Gate24 {}/{} | Reverse24 {}/{} | Reverse24-G {}/{} | eligible coverage {}/{}",hits[0],n,hits[1],n,hits[2],n,covered,n);
    let names = ["Simd", "Proof24", "Gate24", "Reverse24", "Reverse24-G"];
    let reps = if mode == "full" { 1 } else { 2 };
    let mut sum = [[0u128; 8]; 5];
    let mut log = String::from("case\tmode\tpass\ttokens\tns\tmatch\tfirst_error\tids\n");
    for (i, a) in r.iter().enumerate() {
        for pass in 0..reps {
            for offset in 0..5 {
                let j = (i + if pass == 0 { offset } else { 4 - offset }) % 5;
                let z = if j < 2 {
                    m.checked(l, a.p, v, j)
                } else {
                    let start = Instant::now();
                    let mut ids = Vec::new();
                    for _ in 0..12 {
                        ids = black_box(match j {
                            2 => m.draft(a.p, v, true, false),
                            3 => m.reverse_reply31(a.p, v, &rev),
                            _ => m.reverse_reply31(a.p, v, &grad),
                        });
                    }
                    Stats {
                        ids,
                        ns: start.elapsed().as_nanos() / 12,
                        ..Stats::default()
                    }
                };
                let same = z.ids == a.gold;
                let first = if same {
                    0
                } else {
                    1 + z
                        .ids
                        .iter()
                        .zip(&a.gold)
                        .take_while(|(x, y)| x == y)
                        .count()
                };
                writeln!(
                    log,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
                    a.p.label,
                    names[j],
                    pass,
                    z.ids.len(),
                    z.ns,
                    usize::from(same),
                    first,
                    z.ids
                )
                .unwrap();
                for (k, x) in [
                    z.ids.len() as u128,
                    z.ns,
                    same as u128,
                    z.pre,
                    z.draft,
                    z.body,
                    z.head,
                    z.changed as u128,
                ]
                .into_iter()
                .enumerate()
                {
                    sum[j][k] += x;
                }
            }
        }
    }
    atomic(&out.join("replies.tsv"), &log);
    let expected = r.len() * reps;
    for (name, t) in names.iter().zip(sum) {
        let rate = t[0] as f64 * 1e9 / t[1] as f64;
        let us = |j: usize| t[j] as f64 / t[0] as f64 / 1000.;
        println!("{name} {:.1} tok/s {:.2}x Dense {:.2}x Team | {}/{} | pre/draft/body/head {:.2}/{:.2}/{:.2}/{:.2} us",rate,rate/dense,rate/team,t[2],expected,us(3),us(4),us(5),us(6));
    }
    assert_eq!(sum[0][2], expected as u128, "Simd reference failed");
    assert_eq!(sum[1][2], expected as u128, "Proof24 reference failed");
    for j in 3..5 {
        let rate = sum[j][0] as f64 * 1e9 / sum[j][1] as f64;
        println!(
            "{} target: {}",
            names[j],
            if sum[j][2] == expected as u128 && rate / dense >= 400. && hits[j - 2] == n {
                "PASS (sample only)"
            } else {
                "NOT MET"
            }
        );
    }
}
