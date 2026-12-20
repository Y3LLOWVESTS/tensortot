use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Simd,
    Echo,
    Compact,
    Branch,
    EchoPair,
    WidePair,
    SelectPair,
    Carry,
    Vector,
    Prune,
}
const MODES: &[Mode] = &[
    Dense, TeamDense, Simd, Echo, Compact, Branch, EchoPair, WidePair, SelectPair, Carry, Vector,
    Prune,
];
const KEEP: usize = MODES.len();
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
    branch: &'a branch::Branch,
    packed: compiler::PackedOrbit,
    samples: Vec<(String, Vec<usize>, Vec<usize>)>,
    head: &'a Head,
    bands: head::Bands,
    student: &'a distill::Student,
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
            Carry => l.panels.carry19(t, k, &l.first),
            Simd => l
                .panels
                .step15::<4, P>(t, k, &l.first, &l.tiles, &self.plan, cost),
            _ => unreachable!(),
        }
    }
    fn fast(&self, m: Mode, c: &Case) -> Trial {
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        let fields = &self.student.fields;
        let mut h = compiler::Trail::new(&c.p[..c.p.len() - 1]);
        let mut past = c.p.clone();
        let mut replay = 0;
        for _ in 0..c.limit {
            if !matches!(m, Branch | Vector | Prune) {
                h.push(*past.last().unwrap());
            }
            let t = match m {
                Branch => self.branch.pick(&past).0,
                Vector => self.branch.fast::<false>(&past).0,
                Prune => self.branch.fast::<true>(&past).0,
                Compact => {
                    let (id, retry) = self.compact(&past, &h);
                    replay += retry as usize;
                    id
                }
                Echo => {
                    let (o, gap) = proposal(fields, &h);
                    let id = echo(&past, o, gap);
                    replay += (o != id) as usize;
                    id
                }
                _ => unreachable!(),
            };
            ids.push(t);
            if t == 2 {
                break;
            }
            past.push(t);
        }
        Trial {
            ns: start.elapsed().as_nanos(),
            visited: ids.len()
                * if matches!(m, Branch | Vector | Prune) {
                    self.branch.size()
                } else {
                    compiler::N
                },
            ids,
            replay,
            ..Trial::default()
        }
    }
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        if matches!(m, EchoPair | WidePair | SelectPair) {
            return self.verify(l, m, c, pre);
        }
        if matches!(m, Echo | Compact | Branch | Vector | Prune) {
            return self.fast(m, c);
        }
        let warm = pre.map(Cache::fork);
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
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
            "case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\texact\tvisited\treplay\tpairs\tstart_ns\tdraft_ns\tbody_ns\thead_ns\n",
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
                assert_eq!(runs[3].ids, runs[4].ids, "packed draft mismatch");
                assert_eq!(runs[5].ids, runs[10].ids, "vector draft mismatch");
                for (j, r) in runs.iter().enumerate() {
                    if matches!(modes[j], EchoPair | WidePair | SelectPair) {
                        assert_eq!(runs[2].ids, r.ids, "pair diverged from serial Simd");
                    }
                    let m = modes[j];
                    let eq = truth == &r.ids;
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
            if name == "warm" {
                println!(
                    "{m:<10?} {r:8.1} tok/s {x:6.2}x Dense {tx:6.2}x TeamDense  {ok}/{}",
                    cases.len()
                );
            }
            matched.push((all, min, r));
        }
        if name != "warm" {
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
pub fn run(
    l: &mut Lab,
    student: &distill::Student,
    head: &Head,
    out: &Path,
    reps: usize,
    warm: &[Case],
    cold: &[Case],
    novel: &[Case],
    stress: &[Case],
    hold: &[Case],
    new_cases: &[Case],
    full: bool,
    branch: &branch::Branch,
) {
    let setup = Instant::now();
    let mut test = Test {
        branch,
        packed: student.fields.pack19(),
        samples: Vec::new(),
        student,
        plan: model::Plan::new(&l.dense),
        head,
        bands: head::Bands::new(&l.bound),
    };
    println!(
        "Compile matrices and search tables {:.3}s",
        setup.elapsed().as_secs_f64()
    );
    test.check_pair(l, &warm[0]);
    let trial_only = !full;
    let mut ok = test.measure(l, warm, reps, out, "warm", false);
    if trial_only {
        test.diagnose(&test.samples, out);
        test.audit(l, warm, &[], out);
        return;
    }
    let fresh = test.measure(l, novel, 1, out, "novel", true);
    for (a, b) in ok.iter_mut().zip(fresh) {
        a.1 = a.1.min(b.1);
        a.0 &= b.0;
    }
    if full {
        let extra = test.measure(l, cold, 1, out, "cold", true);
        let more = test.measure(l, stress, 1, out, "extended", false);
        let new_set = test.measure(l, new_cases, 1, out, "extra", true);
        let extra_set = test.measure(l, hold, 1, out, "holdout", true);
        test.diagnose(&test.samples, out);
        test.audit(l, warm, hold, out);
        for j in 0..KEEP {
            ok[j].1 = ok[j]
                .1
                .min(extra[j].1)
                .min(more[j].1)
                .min(extra_set[j].1)
                .min(new_set[j].1);
            ok[j].0 &= extra[j].0 && more[j].0 && extra_set[j].0 && new_set[j].0;
        }
    }
    if full {
        for (threshold, rate) in [(600., 0.)] {
            let winners: Vec<_> = MODES
                .iter()
                .zip(&ok)
                .filter(|(_, v)| v.0 && v.1 >= threshold && v.2 >= rate)
                .map(|x| x.0)
                .collect();
            if winners.is_empty() {
                println!("{threshold}x gate | NOT MET");
            } else {
                println!("{threshold}x gate | PASS {winners:?}");
            }
        }
        println!(
            "All {} starts matched | {}",
            warm.len() + cold.len() + novel.len() + stress.len() + hold.len() + new_cases.len(),
            (0..KEEP)
                .filter(|&j| ok[j].0)
                .map(|j| format!("{:?}", MODES[j]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
include!("diagnosis.rs");
include!("verify/commit.rs");
