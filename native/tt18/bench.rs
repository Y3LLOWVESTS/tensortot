use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    Combined,
    Simd,
    Rim,
    Halo,
    Fold,
    Orbit,
    Echo,
    Shift,
    Flat,
    Twin,
    Span,
    Relay20,
    Relay55,
    Relay95,
}
const MODES: &[Mode] = &[Dense, TeamDense, Simd, Orbit, Echo];
const KEEP: usize = MODES.len();
#[derive(Default)]
struct Trial {
    ids: Vec<usize>,
    ns: u128,
    exact: usize,
    visited: usize,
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
    student: &'a distill::Student,
    plan: model::Plan,
    span: fold::Span,
    screen: head::Screen16,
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
            Simd | Rim | Halo => l
                .panels
                .step15::<4, P>(t, k, &l.first, &l.tiles, &self.plan, cost),
            Combined => {
                if P {
                    l.panels
                        .step15::<0, P>(t, k, &l.first, &l.tiles, &self.plan, cost)
                } else {
                    l.panels.paired::<false>(t, k, &l.first, &l.tiles)
                }
            }
            _ => unreachable!(),
        }
    }
    fn fast(&self, l: &Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        let mut k = if matches!(m, Fold | Twin | Span | Relay20 | Relay55 | Relay95) {
            pre.map(Cache::fork)
        } else {
            None
        };
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        let f = &self.student.folded;
        let fields = &self.student.fields;
        let mut h = compiler::Trail::new(&c.p[..c.p.len() - 1]);
        let work = matches!(m, Fold | Twin | Span | Relay20 | Relay55 | Relay95);
        if work {
            team::set(true);
            if k.is_none() {
                let mut z = Cache::new();
                for &id in &c.p[..c.p.len() - 1] {
                    l.panels.context(id, &mut z, &f.first, &l.tiles);
                }
                k = Some(z);
            }
        }
        let mut reads = 0;
        let mut past = Vec::new();
        if m == Echo {
            past.extend_from_slice(&c.p);
        }
        let mut t = *c.p.last().unwrap();
        for _ in 0..c.limit {
            h.push(t);
            t = match m {
                Fold => f.pick(l, t, k.as_mut().unwrap()).0,
                Twin => {
                    let (e, a) = l.panels.context(t, k.as_mut().unwrap(), &f.first, &l.tiles);
                    fields.pick(3, &h, Some(fold::partial(f, t, &e, &a)))
                }
                Span => {
                    let (e, a) = l.panels.context(t, k.as_mut().unwrap(), &f.first, &l.tiles);
                    self.span.choose(f, t, &e, &a, fields, &h)
                }
                Relay20 | Relay55 | Relay95 => {
                    let (id, gap) = proposal(fields, &h);
                    if gap >= 0.55 {
                        l.panels.remember17(t, k.as_mut().unwrap(), &f.first);
                        id
                    } else {
                        reads += 1;
                        let (e, a) = l.panels.context(t, k.as_mut().unwrap(), &f.first, &l.tiles);
                        fields.pick(3, &h, Some(fold::partial(f, t, &e, &a)))
                    }
                }
                Echo => {
                    let (o, gap) = proposal(fields, &h);
                    let next = echo(&past, o, gap);
                    reads += (next != o) as usize;
                    past.push(next);
                    next
                }
                Orbit => fields.pick(0, &h, None),
                Shift => fields.pick(1, &h, None),
                Flat => fields.pick(2, &h, None),
                _ => unreachable!(),
            };
            ids.push(t);
            if t == 2 {
                break;
            }
        }
        if work {
            team::set(false);
        }
        Trial {
            replay: reads,
            ns: start.elapsed().as_nanos(),
            visited: ids.len() * if m == Fold { 256 } else { compiler::N },
            ids,
            ..Trial::default()
        }
    }
    fn decode(&mut self, l: &mut Lab, m: Mode, c: &Case, pre: Option<&Cache>) -> Trial {
        if matches!(
            m,
            Fold | Orbit | Echo | Shift | Flat | Twin | Span | Relay20 | Relay55 | Relay95
        ) {
            return self.fast(l, m, c, pre);
        }
        let warm = pre.map(Cache::fork);
        let mut ids = Vec::with_capacity(c.limit);
        let start = Instant::now();
        team::set(m != Dense);
        let mut k = warm.unwrap_or_else(Cache::new);
        let (mut exact, mut visited, mut replay) = (0, 0, 0);
        let mut cost = [0; 6];
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                self.body::<false>(l, m, t, &mut k, &mut cost);
            }
        }
        let mut t = *c.p.last().unwrap();
        for i in 0..c.limit {
            assert_eq!(k.position(), c.p.len() - 1 + i);
            let y = self.body::<false>(l, m, t, &mut k, &mut cost);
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
                Halo => {
                    exact += 1536;
                    visited += 1536;
                    if let Some(id) = self.screen.pick(&y) {
                        id
                    } else {
                        replay += 1;
                        let id = self
                            .bands
                            .pick::<true, false>(&mut l.bound, self.head, &l.h, &y);
                        exact += self.bands.survivors;
                        visited += self.bands.touched;
                        id
                    }
                }
                Rim => {
                    exact += 256;
                    visited += 256;
                    if let Some(id) = l.bound.quick16(&y, self.student.fields.ceiling) {
                        id
                    } else {
                        replay += 1;
                        let id = self
                            .bands
                            .pick::<true, false>(&mut l.bound, self.head, &l.h, &y);
                        exact += self.bands.survivors;
                        visited += self.bands.touched;
                        id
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
            "case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\texact\tvisited\treplay\n",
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
                        c.label, r.ns, eq as usize, r.exact, r.visited, r.replay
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
    full: bool,
) {
    let setup = Instant::now();
    let mut test = Test {
        student,
        span: fold::Span::new(&student.folded),
        screen: head::Screen16::make(head, &l.h, &l.bound, &student.fields.high),
        plan: model::Plan::new(&l.dense),
        head,
        bands: head::Bands::new(&l.bound),
    };
    println!(
        "Compile matrices and search tables {:.3}s",
        setup.elapsed().as_secs_f64()
    );
    let trial_only = !full;
    let mut ok = test.measure(l, warm, reps, out, "warm", false);
    if trial_only {
        test.audit(l, warm, if full { hold } else { &[] }, out);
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
        let extra_set = test.measure(l, hold, 1, out, "holdout", true);
        test.audit(l, warm, if full { hold } else { &[] }, out);
        for j in 0..KEEP {
            ok[j].1 = ok[j].1.min(extra[j].1).min(more[j].1).min(extra_set[j].1);
            ok[j].0 &= extra[j].0 && more[j].0 && extra_set[j].0;
        }
    }
    if full {
        for (threshold, rate) in [(88., 0.)] {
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
            warm.len() + cold.len() + novel.len() + stress.len() + hold.len(),
            (0..KEEP)
                .filter(|&j| ok[j].0)
                .map(|j| format!("{:?}", MODES[j]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
include!("relay/audit.rs");
