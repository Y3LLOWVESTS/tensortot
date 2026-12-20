use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Simd,
    Prune,
    Native,
    Orbit,
    Shift,
    More,
    Recall,
    Lens,
    Agree,
    Margin,
    Lock,
    Seeded,
    Compact,
}
const MODES: &[Mode] = &[
    Dense, TeamDense, Simd, Prune, Native, Orbit, Shift, More, Recall, Lens, Agree, Margin, Lock,
    Seeded, Compact,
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
    predictors: &'a [branch::Branch],
    tables: &'a model::Address,
    packed: Option<compiler::PackedOrbit>,
    samples: Vec<(String, Vec<usize>, Vec<usize>)>,
    head: &'a Head,
    roster: head::Roster,
    bands: head::Bands,
    student: Option<&'a distill::Student>,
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

            Simd | Lens | Agree | Margin | Lock | Seeded => l
                .panels
                .step15::<4, P>(t, k, &l.first, &l.tiles, &self.plan, cost),
            _ => unreachable!(),
        }
    }
    fn draft(&self, m: Mode, p: &[usize], trail: &compiler::Trail) -> (usize, bool) {
        if m == Compact {
            return self.compact(p, trail);
        }
        let i = match m {
            Prune => 0,
            Native => 1,
            Orbit => 2,
            Shift => 3,
            More => 4,
            Recall => 5,
            _ => unreachable!(),
        };
        (self.predictors[i].fast::<true>(p, self.tables).0, false)
    }
    fn fast(&self, m: Mode, c: &Case) -> Trial {
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        let mut past = c.p.clone();
        let mut trail = compiler::Trail::new(&c.p[..c.p.len() - 1]);
        let mut replay = 0;
        for _ in 0..c.limit {
            if m == Compact {
                trail.push(*past.last().unwrap());
            }
            let (t, retry) = self.draft(m, &past, &trail);
            ids.push(t);
            replay += retry as usize;
            if t == 2 {
                break;
            }
            past.push(t);
        }
        Trial {
            ns: start.elapsed().as_nanos(),
            visited: ids.len()
                * if m == Compact {
                    512
                } else {
                    self.predictors[if matches!(m, More | Recall) { 5 } else { 0 }].size()
                },
            replay,
            ids,
            ..Trial::default()
        }
    }
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        if matches!(m, Prune | Native | Orbit | Shift | More | Recall | Compact) {
            return self.fast(m, c);
        }
        let warm = pre.map(Cache::fork);
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
        let mut past = Vec::new();
        let active = matches!(m, Lens | Agree | Margin | Lock | Seeded);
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
            let guess = if matches!(m, Agree | Margin | Lock | Seeded) {
                let a = Instant::now();
                let id = self.predictors[5].fast::<true>(&past, self.tables).0;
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
                Seeded => {
                    let id =
                        self.bands
                            .seeded::<true, false>(&mut l.bound, self.head, &l.h, &y, guess);
                    exact += self.bands.survivors;
                    visited += self.bands.touched + 1;
                    pairs += (guess != id) as usize;
                    id
                }
                _ if active => {
                    let (id, gap, rows) = self.roster.peek(self.head, &l.h, &y, &past);
                    exact += rows;
                    visited += rows;
                    let accept = if m == Lock {
                        id == guess
                            && gap >= 4.
                            && self.predictors[4].fast::<true>(&past, self.tables).0 == id
                    } else {
                        m == Lens || (id == guess && (m == Agree || gap >= 2.0))
                    };
                    if accept {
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
        let modes = if self.student.is_some() {
            MODES
        } else {
            &MODES[..MODES.len() - 1]
        };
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
                    if m == Seeded {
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

fn proposal(fields: &compiler::Tables, h: &compiler::Trail) -> (usize, f32) {
    let y = fields.scores(0, h, None);
    let mut peak = f32::NEG_INFINITY;
    let mut second = peak;
    let mut j = 0;
    for (i, &v) in y.iter().enumerate() {
        if v > peak {
            second = peak;
            peak = v;
            j = i;
        } else if v > second {
            second = v;
        }
    }
    (fields.ids[j], peak - second)
}
fn echo(p: &[usize], original: usize, gap: f32) -> usize {
    let n = p.len();
    if n < 3 {
        return original;
    }
    let (mut longest, mut id) = (1, original);
    for end in (2..n).rev() {
        if p[end - 1] != p[n - 1] || p[end - 2] != p[n - 2] {
            continue;
        }
        let mut k = 2;
        while k < end.min(n - end + 1) && p[end - k - 1] == p[n - k - 1] {
            k += 1;
        }
        if k > longest {
            longest = k;
            id = p[end];
        }
    }
    if id == 1 || id == 2 || longest < 2 || gap > 0.28 * (longest - 1).min(4) as f32 {
        original
    } else {
        id
    }
}

impl Test<'_> {
    fn compact(&self, p: &[usize], h: &compiler::Trail) -> (usize, bool) {
        let f = &self.student.unwrap().fields;
        let (id, gap, e) = self.packed.as_ref().unwrap().predict(f, h);
        if gap > e {
            let a = echo(p, id, gap - e);
            if a == echo(p, id, gap + e) {
                return (a, false);
            }
        }
        let (o, g) = proposal(f, h);
        (echo(p, o, g), true)
    }

    fn audit(&self, out: &Path) {
        let mut log=String::from("case\tn\tprune\tnative\torbit\tshift\tmore\trecall\tcompact\tunion\toutside_bank\toutside_history\tfirst_recall\tfirst_lens_missing\n");
        let mut sums = [0usize; 9];
        for (name, input, ids) in &self.samples {
            let mut p = input.clone();
            let mut trail = compiler::Trail::new(&p[..p.len() - 1]);
            let mut counts = [0usize; 9];
            let mut miss = [0usize; 4];
            for &gold in ids {
                trail.push(*p.last().unwrap());
                counts[0] += 1;
                let mut any = false;
                for (j, m) in [Prune, Native, Orbit, Shift, More, Recall, Compact]
                    .into_iter()
                    .enumerate()
                {
                    if m == Compact && self.student.is_none() {
                        continue;
                    }
                    let id = self.draft(m, &p, &trail).0;
                    if m == Recall && id != gold && miss[2] == 0 {
                        miss[2] = counts[0];
                    }
                    counts[1 + j] += (id == gold) as usize;
                    any |= id == gold;
                }
                let outside = !self.roster.contains(self.head, gold);
                let missing = outside && !p.contains(&gold);
                miss[0] += outside as usize;
                miss[1] += missing as usize;
                if missing && miss[3] == 0 {
                    miss[3] = counts[0];
                }
                counts[8] += any as usize;
                p.push(gold);
            }
            log.push_str(name);
            for (j, n) in counts.iter().enumerate() {
                sums[j] += n;
                write!(log, "\t{n}").unwrap();
            }
            for n in miss {
                write!(log, "\t{n}").unwrap();
            }
            log.push('\n');
        }
        println!("Same history | n {} Prune {} Native {} Orbit {} Shift {} More {} Recall {} Compact {} union {}",sums[0],sums[1],sums[2],sums[3],sums[4],sums[5],sums[6],if self.student.is_some(){sums[7].to_string()}else{"off".into()},sums[8]);
        fs::write(out.join("audit.tsv"), log).unwrap();
    }
}
pub fn run(
    l: &mut Lab,
    student: Option<&distill::Student>,
    head: &Head,
    out: &Path,
    reps: usize,
    groups: [&[Case]; 7],
    mode: &str,
    predictors: &[branch::Branch],
    tables: &model::Address,
) {
    let mut t = Test {
        student,
        head,
        predictors,
        tables,
        roster: head::Roster::new(head, &l.h, &l.fit.order, predictors[5].vocabulary()),
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
        samples: Vec::new(),
        packed: student.map(|x| x.fields.pack19()),
    };
    let mut all = vec![(true, f64::INFINITY); MODES.len()];
    for (idx, (name, cases)) in [
        "warm", "cold", "novel", "extended", "holdout", "extra", "blind",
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
