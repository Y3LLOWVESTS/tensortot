use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Simd,
    Recall,
    Wide,
    Near1536,
    Near2048,
    Near3072,
    Near4096,
    Cross,
    Proof,
}
const MODES: &[Mode] = &[
    Dense, TeamDense, Simd, Recall, Wide, Near1536, Near2048, Near3072, Near4096, Cross, Proof,
];
#[derive(Default)]
struct Trial {
    ids: Vec<usize>,
    ns: u128,
    exact: usize,
    visited: usize,
    replay: usize,
    pairs: usize,
    start_ns: u128,
    draft_ns: u128,
    body_ns: u128,
    head_ns: u128,
}
#[derive(Default, Clone, Copy)]
struct Totals {
    n: usize,
    ns: u128,
    same: usize,
}
impl Totals {
    fn rate(self) -> f64 {
        1e9 * self.n as f64 / self.ns as f64
    }
}
struct Test<'a> {
    predictors: &'a branch::Branch,
    tables: &'a model::Address,

    samples: Vec<(String, Vec<usize>, Vec<usize>)>,
    head: &'a Head,
    rosters: Vec<head::Roster>,
    bands: head::Bands,

    plan: model::Plan,
}
impl Test<'_> {
    fn body<const P: bool>(
        &self,
        l: &mut Lab,
        m: Mode,
        t: usize,
        k: &mut Cache,
        cost: &mut [u128; 6],
    ) -> State {
        match m {
            Dense => l.dense.step(t, k),
            TeamDense => l.exact(t, k),

            Simd | Near1536 | Near2048 | Near3072 | Near4096 | Cross | Proof => l
                .panels
                .step15::<4, P>(t, k, &l.first, &l.tiles, &self.plan, cost),
            _ => unreachable!(),
        }
    }
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        if matches!(m, Recall | Wide) {
            let pred = self.predictors;
            let mut ids = Vec::with_capacity(c.limit);
            let now = Instant::now();
            let mut p = c.p.clone();
            for _ in 0..c.limit {
                let t = if m == Wide {
                    pred.fast::<false>(&p, self.tables).0
                } else {
                    pred.fast::<true>(&p, self.tables).0
                };
                ids.push(t);
                if t == 2 {
                    break;
                }
                p.push(t);
            }
            return Trial {
                ns: now.elapsed().as_nanos(),
                visited: pred.size() * ids.len(),
                ids,
                ..Trial::default()
            };
        }
        let warm = pre.map(Cache::fork);
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
        let mut past = Vec::new();
        let active = !matches!(m, Dense | TeamDense | Simd);
        if active {
            past.extend_from_slice(&c.p);
        }
        let (mut replay, mut pairs, mut draft_ns) = (0, 0, 0);
        let (mut exact, mut visited) = (0, 0);
        let mut cost = [0; 6];
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                self.body::<false>(l, m, t, &mut k, &mut cost);
            }
        }
        let start_ns = start.elapsed().as_nanos();
        let (mut body_ns, mut head_ns) = (0, 0);
        let mut t = *c.p.last().unwrap();
        for i in 0..c.limit {
            assert_eq!(k.position(), c.p.len() - 1 + i);
            let mark = Instant::now();
            let y = self.body::<false>(l, m, t, &mut k, &mut cost);
            body_ns += mark.elapsed().as_nanos();
            let guess = if matches!(m, Cross | Proof) {
                let a = Instant::now();
                let id = self.predictors.fast::<false>(&past, self.tables).0;
                draft_ns += a.elapsed().as_nanos();
                id
            } else {
                usize::MAX
            };
            let mark = Instant::now();
            t = match m {
                Dense => {
                    exact += head::ROWS;
                    visited += head::ROWS;
                    l.h.pick(&y)
                }
                TeamDense => {
                    let id = l.bound.pick(&y);
                    exact += l.bound.scanned;
                    visited += l.bound.scanned;
                    id
                }
                Proof => {
                    let id =
                        self.bands
                            .seeded::<true, false>(&mut l.bound, self.head, &l.h, &y, guess);
                    exact += self.bands.survivors;
                    visited += self.bands.touched + 1;
                    pairs += (guess != id) as usize;
                    id
                }
                _ if active => {
                    let j = match m {
                        Near1536 => 0,
                        Near2048 | Cross => 1,
                        Near3072 => 2,
                        Near4096 => 3,
                        _ => unreachable!(),
                    };
                    let (id, gap, rows) = self.rosters[j].peek(self.head, &l.h, &y, &past);
                    exact += rows;
                    visited += rows;
                    if m != Cross || (id == guess && gap >= 2.) {
                        id
                    } else {
                        replay += 1;
                        let z = self
                            .bands
                            .pick::<true, false>(&mut l.bound, self.head, &l.h, &y);
                        exact += self.bands.survivors;
                        visited += self.bands.touched;
                        pairs += (z != id) as usize;
                        z
                    }
                }
                _ => {
                    let id = self
                        .bands
                        .pick::<true, false>(&mut l.bound, self.head, &l.h, &y);
                    exact += self.bands.survivors;
                    visited += self.bands.touched;
                    id
                }
            };
            head_ns += mark.elapsed().as_nanos();
            if active {
                past.push(t);
            }
            ids.push(t);
            if t == 2 {
                break;
            }
        }
        team::set(false);
        Trial {
            ids,
            ns: start.elapsed().as_nanos(),
            exact,
            visited,
            replay,
            pairs,
            draft_ns,
            start_ns,
            body_ns,
            head_ns,
            ..Trial::default()
        }
    }
    fn measure(
        &mut self,
        l: &mut Lab,
        cases: &[Case],
        reps: usize,
        out: &Path,
        name: &str,
        cold: bool,
    ) -> Vec<(bool, f64, f64)> {
        let modes = MODES;
        let n = modes.len();
        let mut totals = vec![Totals::default(); n];
        let mut passes = vec![totals.clone(); reps];
        let mut log = String::from(
            "case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\texact\tvisited\tfallback\tchanged\tstart_ns\tdraft_ns\tbody_ns\thead_ns\n",
        );
        let mut answers = String::new();
        for (i, c) in cases.iter().enumerate() {
            let pref = (!cold).then(|| prefix(&l.dense, &c.p));
            let mut previous = Vec::new();
            for rep in 0..reps {
                let mut runs: Vec<_> = (0..n).map(|_| Trial::default()).collect();
                for k in 0..n {
                    let j = (i + if rep % 2 == 0 { k } else { n - 1 - k }) % n;
                    runs[j] = self.decode(l, modes[j], c, pref.as_ref());
                }
                let truth = &runs[0].ids;
                if rep == 0 {
                    self.samples
                        .push((c.label.clone(), c.p.clone(), truth.clone()));
                }
                for (j, r) in runs.iter().enumerate() {
                    let m = modes[j];
                    let eq = truth == &r.ids;
                    if m == Proof {
                        assert_eq!(&runs[2].ids, &r.ids, "seeded search changed Simd");
                    }
                    if matches!(m, TeamDense) {
                        assert!(eq, "{m:?} failed {}", c.label);
                    }
                    if rep == 0 {
                        previous.push(r.ids.clone());
                        writeln!(
                            answers,
                            "{}\t{m:?}\t{:?}\t{}\t{:?}",
                            c.label, c.p, c.limit, r.ids
                        )
                        .unwrap();
                    } else {
                        assert_eq!(previous[j], r.ids, "repeat drift {m:?}");
                    }
                    let diff = if eq {
                        0
                    } else {
                        1 + truth.iter().zip(&r.ids).take_while(|(a, b)| a == b).count()
                    };
                    let eos = r.ids.last() == Some(&2);
                    let stop = if eos { "eos" } else { "limit" };
                    let count = r.ids.len() - eos as usize;
                    writeln!(
                        log,
                        "{}\t{m:?}\t{rep}\t{count}\t{}\t{}\t{diff}\t{stop}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        c.label, r.ns, eq as usize, r.exact, r.visited, r.replay,r.pairs,r.start_ns,r.draft_ns,r.body_ns,r.head_ns
                    )
                    .unwrap();
                    for a in [&mut totals[j], &mut passes[rep][j]] {
                        a.ns += r.ns;
                        a.n += count;
                        a.same += eq as usize;
                    }
                }
            }
        }
        let mut rates =
            String::from("mode\ttok_s\tvs_dense\tvs_teamdense\tsame\tstarts\tmin_pass_x\n");
        let mut matched = Vec::new();
        let mut fastest = (Dense, 0.);
        for (j, &m) in modes.iter().enumerate() {
            let r = totals[j].rate();
            let x = r / totals[0].rate();
            let tx = r / totals[1].rate();
            let min = passes
                .iter()
                .map(|a| a[j].rate() / a[0].rate())
                .fold(f64::INFINITY, f64::min);
            let ok = totals[j].same / reps;
            let all = ok == cases.len();
            if r > fastest.1 && all {
                fastest = (m, r);
            }
            writeln!(
                rates,
                "{m:?}\t{r:.2}\t{x:.4}\t{tx:.4}\t{ok}\t{}\t{min:.4}",
                cases.len()
            )
            .unwrap();
            if name == "warm" || name == "micro" {
                println!(
                    "{m:<10?} {r:8.1} tok/s {x:6.2}x Dense {tx:6.2}x TeamDense  {ok}/{}",
                    cases.len()
                );
            }
            matched.push((all, min, r));
        }
        if name != "warm" && name != "micro" {
            println!(
                "{name} | best matching {0:?} {1:.1} tok/s | {2}/{2}",
                fastest.0,
                fastest.1,
                cases.len()
            );
        }
        fs::write(out.join(format!("{name}.ids")), answers).unwrap();
        fs::write(out.join(format!("{name}.tsv")), log).unwrap();
        fs::write(out.join(format!("{name}-rates.tsv")), rates).unwrap();
        matched
    }
}

impl Test<'_> {
    fn audit(&self, out: &Path) {
        let mut s=String::from("case\tn\trecall\twide\tmiss1536\tmiss2048\tmiss3072\tmiss4096\tfirst1536\tfirst2048\tfirst3072\tfirst4096\n");
        let mut why = String::from("case\tmode\tstep\treason\n");
        let mut sums = [0usize; 7];
        for (name, p, ids) in &self.samples {
            let mut missed = [false; 2];
            let mut a = [0usize; 11];
            let mut p = p.clone();
            for &id in ids {
                a[0] += 1;
                let narrow = self.predictors.fast::<true>(&p, self.tables).0;
                let wide = self.predictors.fast::<false>(&p, self.tables).0;
                a[1] += usize::from(narrow == id);
                a[2] += usize::from(wide == id);
                for (j, g) in [narrow, wide].iter().enumerate() {
                    if !missed[j] && *g != id {
                        missed[j] = true;
                        writeln!(
                            why,
                            "{name}\t{}\t{}\t{}",
                            ["Recall", "Wide"][j],
                            a[0],
                            self.predictors.reason(
                                &p,
                                self.tables,
                                id,
                                if j == 0 { 4 } else { 12 }
                            )
                        )
                        .unwrap();
                    }
                }
                for (i, r) in self.rosters.iter().enumerate() {
                    if !r.contains(self.head, id) && !p.contains(&id) {
                        a[3 + i] += 1;
                        if a[7 + i] == 0 {
                            a[7 + i] = a[0];
                        }
                    }
                }
                p.push(id);
            }
            for j in 0..sums.len() {
                sums[j] += a[j];
            }
            s.push_str(name);
            for v in a {
                write!(s, "\t{v}").unwrap();
            }
            s.push('\n');
        }
        println!(
            "Fixed decisions {} | Recall {} Wide {} | missing from four banks {:?}",
            sums[0],
            sums[1],
            sums[2],
            &sums[3..]
        );
        fs::write(out.join("first.tsv"), why).unwrap();
        fs::write(out.join("audit.tsv"), s).unwrap();
    }
}
pub fn run(
    l: &mut Lab,
    head: &Head,
    out: &Path,
    reps: usize,
    groups: [&[Case]; 8],
    mode: &str,
    predictors: &branch::Branch,
    tables: &model::Address,
    order: &[usize],
) {
    let mut t = Test {
        head,
        predictors,
        tables,
        rosters: [1536, 2048, 3072, 4096]
            .into_iter()
            .map(|n| head::Roster::new(head, &l.h, &l.fit.order, &order[..n]))
            .collect(),
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
        samples: Vec::new(),
    };
    let mut all = vec![(true, f64::INFINITY); MODES.len()];
    for (idx, (name, cases)) in [
        "warm", "cold", "novel", "extended", "holdout", "extra", "blind", "second",
    ]
    .into_iter()
    .zip(groups)
    .enumerate()
    {
        let (name, cases) = if mode == "micro" {
            ("micro", &cases[..3])
        } else {
            (name, cases)
        };
        let rows = t.measure(
            l,
            cases,
            if idx == 0 { reps } else { 1 },
            out,
            name,
            !matches!(idx, 0 | 3),
        );
        for (a, (ok, x, _)) in all.iter_mut().zip(rows) {
            a.0 &= ok;
            a.1 = a.1.min(x);
        }
        if mode != "full" {
            break;
        }
    }
    t.audit(out);
    if mode == "full" {
        let names = |x: f64| {
            MODES
                .iter()
                .zip(&all)
                .filter(|(_, v)| v.0 && v.1 >= x)
                .map(|(m, _)| format!("{m:?}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!("All {} starts matched | {}", t.samples.len(), names(0.));
        let winners = names(600.);
        println!(
            "600x gate | {}",
            if winners.is_empty() {
                "NOT MET"
            } else {
                &winners
            }
        );
    }
}
