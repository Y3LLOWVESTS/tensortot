use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Combined,
    Rapid,
    Gap1,
    Gap3,
    Gap6,
    Checked,
}
const MODES: [Mode; 8] = [Dense, TeamDense, Combined, Rapid, Gap1, Gap3, Gap6, Checked];
const KEEP: usize = MODES.len();
#[derive(Default)]
struct Trial {
    ids: Vec<usize>,
    ns: u128,
    skips: usize,
    changed: usize,
    replay: usize,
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
    head: &'a Head,
    bands: head::Bands,
}
impl Test<'_> {
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        let warm = pre.map(Cache::fork);
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
        let mut pending = Vec::with_capacity(c.limit);
        let (mut skips, mut changed, mut replay) = (0, 0, 0);
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                match m {
                    Dense => {
                        l.dense.step(t, &mut k);
                    }
                    TeamDense => {
                        l.exact(t, &mut k);
                    }
                    Rapid => {
                        l.early(t, &mut k);
                    }
                    _ => {
                        l.panels.paired::<false>(t, &mut k, &l.first, &l.tiles);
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
                Rapid => {
                    let z = l.early(t, &mut k);
                    l.direct.pick(&z)
                }
                Checked => {
                    let mut hint = usize::MAX;
                    let y = l.panels.resume::<3, 3, 3>(
                        t,
                        &mut k,
                        &l.table,
                        &l.first,
                        &mut l.tiles,
                        |z| hint = l.direct.pick(z),
                    );
                    let id =
                        self.bands
                            .proposed::<true, false>(&mut l.bound, self.head, &l.h, &y, hint);
                    changed += (hint != id) as usize;
                    id
                }
                Gap1 | Gap3 | Gap6 => {
                    let z = l.early(t, &mut k);
                    let scores = l.direct.scores(&z);
                    let j = best(&scores);
                    let hint = l.direct.tokens()[j];
                    let second = scores
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != j)
                        .map(|(_, x)| *x)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let threshold = match m {
                        Gap1 => 1.,
                        Gap3 => 3.,
                        _ => 6.,
                    };
                    pending.push(t);
                    if scores[j] - second >= threshold {
                        skips += 1;
                        hint
                    } else {
                        k.rewind(k.position() - pending.len());
                        replay += pending.len() - 1;
                        let mut y = [0.; 288];
                        for u in pending.drain(..) {
                            y = l.panels.paired::<false>(u, &mut k, &l.first, &l.tiles);
                        }
                        let id = self
                            .bands
                            .pick::<true, false>(&mut l.bound, self.head, &l.h, &y);
                        changed += (hint != id) as usize;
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
            skips,
            changed,
            replay,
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
        let mut log = String::from(
            "case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\tskips\tchanged\treplay\n",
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
                        "{}\t{m:?}\t{rep}\t{count}\t{}\t{}\t{diff}\t{stop}\t{}\t{}\t{}",
                        c.label, r.ns, eq as usize, r.skips, r.changed, r.replay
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
        for (threshold, rate) in [(14., 0.), (50., 0.), (53.342, 46387.8), (75.9837, 62566.37)] {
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
