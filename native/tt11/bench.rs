use super::*;
use verify::*;
#[derive(Default, Clone, Copy)]
struct Totals {
    ns: u128,
    outputs: usize,
    ok: usize,
    tries: usize,
    accepted: usize,
    rounds: usize,
}
impl Totals {
    fn rate(&self) -> f64 {
        1e9 * self.outputs as f64 / self.ns as f64
    }
}
pub fn measure(
    l: &mut Lab,
    s: &distill::Student,
    cases: &[Case],
    reps: usize,
    out: &Path,
    name: &str,
    cold: bool,
    stress: bool,
) -> Vec<bool> {
    let modes: &[Mode] = if stress {
        &[
            Dense, TeamDense, TeamFine, TwinRapid, TwinRank, Route, Bigram, Select,
        ]
    } else {
        &MODES
    };
    let mut totals = vec![Totals::default(); modes.len()];
    let mut perfect_ns = 0;
    let mut log=String::from("case\tmode\trep\toutputs\tns\tsame\tfirst_diff_1based\tproposed\taccepted\tsingle\trounds\tstop\n");
    let mut answers = String::new();
    let mut diagnostic = String::from("case\toutputs\tns\n");
    let mut pass_rates = vec![vec![Totals::default(); modes.len()]; reps];
    for (i, c) in cases.iter().enumerate() {
        let pref = (!cold).then(|| prefix(&l.dense, &c.p));
        let mut previous = Vec::new();
        for rep in 0..reps {
            let mut runs = (0..modes.len())
                .map(|_| Trial::default())
                .collect::<Vec<_>>();
            for k in 0..modes.len() {
                let j = (i + if rep % 2 == 0 { k } else { modes.len() - 1 - k }) % modes.len();
                runs[j] = decode(l, s, c, pref.as_ref(), modes[j]);
            }
            let truth = &runs[0].ids;
            if rep == 0 && !cold && !stress {
                let n = perfect(l, c, pref.as_ref().unwrap(), truth);
                perfect_ns += n;
                writeln!(diagnostic, "{}\t{}\t{n}", c.label, runs[0].count()).unwrap();
            }
            for (j, r) in runs.iter().enumerate() {
                let m = modes[j];
                if rep == 0 {
                    previous.push(r.ids.clone());
                    writeln!(
                        answers,
                        "{}\t{m:?}\t{:?}\t{}\t{:?}",
                        c.label, c.p, c.limit, r.ids
                    )
                    .unwrap()
                } else {
                    assert_eq!(previous[j], r.ids, "repeat mismatch {m:?} {}", c.label)
                }
                let eq = truth == &r.ids;
                let diff = if eq {
                    0
                } else {
                    1 + truth.iter().zip(&r.ids).take_while(|(x, y)| x == y).count()
                };
                let stop = if r.ids.last() == Some(&2) {
                    "eos"
                } else {
                    "limit"
                };
                writeln!(
                    log,
                    "{}\t{m:?}\t{rep}\t{}\t{}\t{}\t{diff}\t{}\t{}\t{}\t{}\t{stop}",
                    c.label,
                    r.count(),
                    r.ns,
                    eq as usize,
                    r.proposed,
                    r.accepted,
                    r.single,
                    r.rounds
                )
                .unwrap();
                for a in [&mut totals[j], &mut pass_rates[rep][j]] {
                    a.ns += r.ns;
                    a.outputs += r.count();
                    a.ok += eq as usize;
                    a.tries += r.proposed;
                    a.accepted += r.accepted;
                    a.rounds += r.rounds;
                }
            }
        }
    }
    fs::write(out.join(format!("{name}.tsv")), log).unwrap();
    fs::write(out.join(format!("{name}.ids")), answers).unwrap();
    let mut summary = String::from(
        "mode\ttok_s\tvs_dense\tvs_teamdense\tsame\tstarts\tproposals\taccepted\tmin_pass_x\n",
    );
    let mut passed = vec![false; MODES.len()];
    for (j, a) in totals.iter().enumerate() {
        let m = modes[j];
        let min = pass_rates
            .iter()
            .map(|row| row[j].rate() / row[0].rate())
            .fold(f64::INFINITY, f64::min);
        let x = a.rate() / totals[0].rate();
        writeln!(
            summary,
            "{m:?}\t{:.2}\t{x:.4}\t{:.4}\t{}\t{}\t{}\t{}\t{min:.4}",
            a.rate(),
            a.rate() / totals[1].rate(),
            a.ok / reps,
            cases.len(),
            a.tries,
            a.accepted
        )
        .unwrap();
        let same = a.ok == reps * cases.len();
        let verified = matches!(m, TwinRapid | TwinRank | Route | Bigram | Select);
        if verified || m == TeamDense {
            assert!(same, "divergence in {name} {m:?}")
        }
        let idx = MODES.iter().position(|&m2| m2 == m).unwrap();
        passed[idx] = verified && same && (stress || cold || min >= 53.342 && a.rate() >= 46387.8);
        if !cold && !stress {
            println!(
                "{m:11?} {:8.1} tok/s  {x:6.2}x  {}/{}  pairs {}/{}",
                a.rate(),
                a.ok / reps,
                cases.len(),
                a.accepted,
                a.tries
            );
        }
    }
    fs::write(out.join(format!("{name}-rates.tsv")), summary).unwrap();
    if !cold && !stress {
        fs::write(out.join("perfect.tsv"), diagnostic).unwrap();
        let ideal = 1e9 * (totals[0].outputs / reps) as f64 / perfect_ns as f64;
        println!(
            "Offline perfect pairs | {ideal:.1} tok/s | {:.2}x Dense | 53.342x needs {:.1} tok/s",
            ideal / totals[0].rate(),
            totals[0].rate() * 53.342
        );
    } else {
        println!(
            "{name} | {} starts, {} outputs | five verifiers match Dense | TwinRank {:.1} tok/s",
            cases.len(),
            totals[0].outputs / reps,
            totals[modes.iter().position(|&m| m == TwinRank).unwrap()].rate()
        );
    }
    passed
}
