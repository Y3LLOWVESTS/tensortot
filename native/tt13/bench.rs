use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Combined,
    Fold,
    Recall,
    Guard,
}
const MODES: [Mode; 6] = [Dense, TeamDense, Combined, Fold, Recall, Guard];
const KEEP: usize = MODES.len();
#[derive(Default)]
struct Trial {
    ids: Vec<usize>,
    ns: u128,
    retries: usize,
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
    student: &'a distill::Student,
    head: &'a Head,
    bands: head::Bands,
}
impl Test<'_> {
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        let warm = pre.map(Cache::fork);
        let s = self.student;
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
        let mut hist = if m == Recall { c.p.clone() } else { vec![] };
        let mut save = [0.; 288];
        let mut retries = 0;
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                match m {
                    Dense => {
                        l.dense.step(t, &mut k);
                    }
                    TeamDense => {
                        l.exact(t, &mut k);
                    }
                    Combined => {
                        l.panels.paired::<false>(t, &mut k, &l.first, &l.tiles);
                    }
                    Guard => {
                        l.panels
                            .fence::<true>(t, &mut k, &l.first, &l.tiles, &mut save);
                    }
                    Fold => {
                        l.panels.context(t, &mut k, &s.folded.first, &l.tiles);
                    }
                    Recall => {
                        l.early(t, &mut k);
                    }
                }
            }
        }
        let mut t = *c.p.last().unwrap();
        for i in 0..c.limit {
            assert_eq!(k.position(), c.p.len() - 1 + i);
            t = match m {
                Dense => l.h.pick(&l.dense.step(t, &mut k)),
                TeamDense => {
                    let y = l.exact(t, &mut k);
                    l.bound.pick(&y)
                }
                Combined => {
                    let y = l.panels.paired::<false>(t, &mut k, &l.first, &l.tiles);
                    self.bands
                        .pick::<true, false>(&mut l.bound, self.head, &l.h, &y)
                }
                Fold => s.folded.pick(l, t, &mut k).0,
                Recall => {
                    let z = l.early(t, &mut k);
                    let id = s.memory.pick(&hist, &z, &s.rank);
                    hist.push(id);
                    id
                }
                Guard => {
                    let y = l
                        .panels
                        .fence::<false>(t, &mut k, &l.first, &l.tiles, &mut save);
                    let id = l.h.pick(&y);
                    let w = self.head.row(id);
                    let runner =
                        l.h.scores
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| *j != w)
                            .map(|(_, x)| *x)
                            .fold(f32::NEG_INFINITY, f32::max);
                    if l.h.scores[w] - runner <= 0.1 {
                        retries += 1;
                        l.h.pick(&l.panels.resume_last(save))
                    } else {
                        id
                    }
                }
            };
            ids.push(t);
            if t == 2 {
                break;
            }
        }
        team::set(false);
        Trial {
            ns: start.elapsed().as_nanos(),
            ids,
            retries,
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
        let modes = &MODES[..];
        let n = modes.len();
        let mut totals = vec![Totals::default(); n];
        let mut passes = vec![totals.clone(); reps];
        let mut log =
            String::from("case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\tretries\n");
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
                for (j, r) in runs.iter().enumerate() {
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
                        "{}\t{m:?}\t{rep}\t{count}\t{}\t{}\t{diff}\t{stop}\t{}",
                        c.label, r.ns, eq as usize, r.retries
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
    s: &distill::Student,
    head: &Head,
    out: &Path,
    reps: usize,
    warm: &[Case],
    cold: &[Case],
    novel: &[Case],
    stress: &[Case],
    full: bool,
) {
    let mut test = Test {
        student: s,
        head,
        bands: head::Bands::new(&l.bound),
    };
    let mut ok = test.measure(l, warm, reps, out, "warm", false);
    let fresh = test.measure(l, novel, 1, out, "novel", true);
    for (a, b) in ok.iter_mut().zip(fresh) {
        a.0 &= b.0;
    }
    if full {
        let extra = test.measure(l, cold, 1, out, "cold", true);
        let more = test.measure(l, stress, 1, out, "extended", false);
        for j in 0..KEEP {
            ok[j].0 &= extra[j].0 && more[j].0;
        }
    }
    if full {
        for (threshold, rate) in [(50., 0.), (53.342, 46387.8), (75.9837, 62566.37)] {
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
            warm.len() + cold.len() + novel.len() + stress.len(),
            (0..KEEP)
                .filter(|&j| ok[j].0)
                .map(|j| format!("{:?}", MODES[j]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
