use super::*;
use Mode::*;
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Dense,
    TeamDense,
    TeamFine,
    Tandem,
    Mixed,
    Band4,
    Band7,
    Combined,
    Rapid,
    Rank,
    Fold,
    Context,
    Orbit,
    Shuffle,
    Wide,
    Exit3,
    Exit5,
    Blend,
}
const MODES: [Mode; 18] = [
    Dense, TeamDense, TeamFine, Tandem, Mixed, Band4, Band7, Combined, Rapid, Rank, Fold, Context,
    Orbit, Shuffle, Wide, Exit3, Exit5, Blend,
];
const KEEP: usize = MODES.len();
#[derive(Default)]
struct Trial {
    ids: Vec<usize>,
    ns: u128,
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
impl Lab<'_> {
    fn body(&mut self, m: Mode, t: usize, k: &mut Cache) -> State {
        match m {
            Dense => self.dense.step(t, k),
            TeamFine => self.fine(t, k),
            Tandem | Combined => self.panels.paired::<false>(t, k, &self.first, &self.tiles),
            Mixed | Blend => self.panels.paired::<true>(t, k, &self.first, &self.tiles),
            TeamDense | Band4 | Band7 => self.exact(t, k),
            Rapid | Rank | Wide => self.early(t, k),
            Exit3 => self
                .panels
                .depth::<false, 3>(t, k, &self.first, &self.tiles, |_, _| {}),
            Exit5 => self
                .panels
                .depth::<false, 5>(t, k, &self.first, &self.tiles, |_, _| {}),
            _ => unreachable!(),
        }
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
        let mut ids = Vec::with_capacity(c.limit);
        let s = self.student;
        let start = Instant::now();
        team::set(m != Dense);
        let mut h = fold::History::default();
        let mut k = warm.unwrap_or_else(Cache::new);
        if pre.is_none() {
            for &t in &c.p[..c.p.len() - 1] {
                match m {
                    Fold | Context | Orbit | Shuffle => {
                        l.panels.context(t, &mut k, &s.folded.first, &l.tiles);
                    }
                    _ => {
                        l.body(m, t, &mut k);
                    }
                }
            }
        }
        let mut t = *c.p.last().unwrap();
        for i in 0..c.limit {
            assert_eq!(k.position(), c.p.len() - 1 + i);
            t = match m {
                Fold => s.folded.pick(l, t, &mut k).0,
                Context | Orbit | Shuffle => s.folded.corrected(
                    l,
                    &s.corrections,
                    m as usize - Context as usize,
                    &mut h,
                    t,
                    &mut k,
                ),
                _ => {
                    let y = l.body(m, t, &mut k);
                    match m {
                        Dense => l.h.pick(&y),
                        Band4 | Combined | Blend => {
                            self.bands
                                .pick::<true, false>(&mut l.bound, self.head, &l.h, &y)
                        }
                        Band7 => self
                            .bands
                            .pick::<false, false>(&mut l.bound, self.head, &l.h, &y),
                        Wide => l.bound.pick(&s.wide.apply(&y)),
                        Exit3 => l.bound.pick(&s.depth[2].apply(&y)),
                        Exit5 => l.bound.pick(&s.depth[4].apply(&y)),
                        Rank => s.rank.pick(&y),
                        Rapid => l.direct.pick(&y),
                        _ => l.bound.pick(&y),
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
            ids,
            ns: start.elapsed().as_nanos(),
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
        let mut log = String::from("case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tstop\n");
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
                    if matches!(m, TeamDense | Band4 | Band7) {
                        assert!(eq, "{m:?} failed {}", c.label);
                    }
                    if m == Combined || m == Tandem {
                        assert_eq!(&r.ids, &runs[TeamFine as usize].ids);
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
                        "{}\t{m:?}\t{rep}\t{count}\t{}\t{}\t{diff}\t{stop}",
                        c.label, r.ns, eq as usize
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
    fn audit(&mut self, l: &mut Lab, cases: &[Case], out: &Path, name: &str) {
        let mut rows=String::from("case\tn\tinside256\trapid\trank\tfold\tcontext\torbit\tshuffle\tvisited\tq8_four\tq8_seven\tteamfine\trescued\tbroken\n");
        let mut levels = String::from(
            "case\tn\twide256\twide\tL1\tL2\tL3\tL4\tL5\tL6\trecovered_outside\tfull_only_loss\n",
        );
        let mut dt = [0usize; 10];
        let mut times = String::from("case\tn\tteamfine_body_ns\tbound_ns\ttandem_body_ns\n");
        let mut totals = [0usize; 14];
        let mut cost = [0u128; 3];
        let s = self.student;
        for c in cases {
            let mut refkv = prefix(&l.dense, &c.p);
            let [mut early, mut fine, mut tandem, mut folded] =
                std::array::from_fn(|_| refkv.fork());
            let mut dkv = refkv.fork();
            let mut hits = [0usize; 10];
            let mut k: [Cache; 3] = std::array::from_fn(|_| refkv.fork());
            let mut h: [fold::History; 3] = std::array::from_fn(|_| fold::History::default());
            let mut t = *c.p.last().unwrap();
            let mut n = [0usize; 14];
            let mut ns = [0u128; 3];
            team::set(true);
            for _ in 0..c.limit {
                let y = l.dense.step(t, &mut refkv);
                let gold = l.h.pick(&y);
                assert_eq!(l.bound.pick(&y), gold);
                l.bound.audit(&l.h);
                assert_eq!(
                    self.bands
                        .pick::<true, true>(&mut l.bound, self.head, &l.h, &y),
                    gold
                );
                n[8] += self.bands.touched;
                n[9] += self.bands.survivors;
                assert_eq!(
                    self.bands
                        .pick::<false, true>(&mut l.bound, self.head, &l.h, &y),
                    gold
                );
                n[10] += self.bands.survivors;
                let start = Instant::now();
                let b = l.fine(t, &mut fine);
                ns[0] += start.elapsed().as_nanos();
                let start = Instant::now();
                let w = l.bound.pick(&b);
                ns[1] += start.elapsed().as_nanos();
                n[11] += (w == gold) as usize;
                let start = Instant::now();
                let d = l.body(Tandem, t, &mut tandem);
                ns[2] += start.elapsed().as_nanos();
                assert_eq!(b.map(f32::to_bits), d.map(f32::to_bits));
                fine.same_position(&tandem, fine.position() - 1);
                let z = l.early(t, &mut early);
                let wide = s.wide.apply(&z);
                let win = l.h.pick(&wide);
                let mut restricted = usize::MAX;
                let mut high = f32::NEG_INFINITY;
                for &v in s.rank.tokens() {
                    let score = l.h.scores[self.head.row(v)];
                    if score > high || (score == high && v < restricted) {
                        restricted = v;
                        high = score;
                    }
                }
                hits[0] += (restricted == gold) as usize;
                hits[1] += (win == gold) as usize;
                hits[8] += (win == gold && restricted != gold) as usize;
                hits[9] += (win != gold && restricted == gold) as usize;
                l.panels
                    .depth::<false, 5>(t, &mut dkv, &l.first, &l.tiles, |j, v| {
                        hits[j + 2] += (l.bound.pick(&s.depth[j].apply(&v)) == gold) as usize;
                    });
                hits[7] += (w == gold) as usize;
                n[0] += 1;
                n[1] += s.rank.tokens().contains(&gold) as usize;
                n[2] += (l.direct.pick(&z) == gold) as usize;
                n[3] += (s.rank.pick(&z) == gold) as usize;
                let old = s.folded.pick(l, t, &mut folded).0 == gold;
                n[4] += old as usize;
                for j in 0..3 {
                    let good = s
                        .folded
                        .corrected(l, &s.corrections, j, &mut h[j], t, &mut k[j])
                        == gold;
                    n[5 + j] += good as usize;
                    if j == 1 {
                        n[12] += (good && !old) as usize;
                        n[13] += (!good && old) as usize;
                    }
                }
                if gold == 2 {
                    break;
                }
                t = gold;
            }
            team::set(false);
            write!(levels, "{}\t{}", c.label, n[0]).unwrap();
            for (a, b) in dt.iter_mut().zip(hits) {
                *a += b;
                write!(levels, "\t{b}").unwrap();
            }
            levels.push('\n');
            write!(rows, "{}", c.label).unwrap();
            for (a, b) in totals.iter_mut().zip(n) {
                *a += b;
                write!(rows, "\t{b}").unwrap();
            }
            rows.push('\n');
            writeln!(
                times,
                "{}\t{}\t{}\t{}\t{}",
                c.label, n[0], ns[0], ns[1], ns[2]
            )
            .unwrap();
            for (a, b) in cost.iter_mut().zip(ns) {
                *a += b;
            }
        }
        fs::write(out.join(format!("{name}-depth.tsv")), levels).unwrap();
        println!(
            "{name} | 256 vs full on same estimate {} vs {} | layers 1 to 6 {:?}",
            dt[0],
            dt[1],
            &dt[2..8]
        );
        fs::write(out.join(format!("{name}-audit.tsv")), rows).unwrap();
        fs::write(out.join(format!("{name}-components.tsv")), times).unwrap();
        let [n, inside, r, rank, f, c, o, sh, vis, b4, b7, _, saved, lost] = totals;
        println!("{name} | {n} fixed decisions | in list {inside} | Rapid {r} Rank {rank} Fold {f} Context {c} Orbit {o} Shuffle {sh} | Orbit +{saved} -{lost}");
        println!("Head | {vis} visited | Q8 rows four {b4} seven {b7} | {} total | TeamFine body {:.1} us + head {:.1} us | Tandem body {:.1} us",n*head::ROWS,cost[0] as f64/n as f64/1000.,cost[1] as f64/n as f64/1000.,cost[2] as f64/n as f64/1000.);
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
    test.audit(l, warm, out, "warm");
    test.audit(l, novel, out, "novel");
    if full {
        for (threshold, rate) in [(53.342, 46387.8), (75.9837, 62566.37)] {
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
