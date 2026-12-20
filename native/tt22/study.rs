use super::*;
use waves::{History, Map};
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Mode {
    Dense,
    TeamDense,
    Simd,
    Replay,
    Slope,
    Orbit,
    Shuffled,
    Linear,
    LastWave,
    Byte,
    Two,
    Feed,
    Late,
    Flow,
    Scramble,
    Joint,
    Spin,
    Duet,
    Triple,
    Anchor,
    Ramp,
    Bend,
    Cubic,
    Fine,
    Safe,
    Q2,
    O2,
    G2,
    D2,
    Att2,
    Ffn2,
}
use Mode::*;
fn fit(l: &Lab, cache: &Path, all: &[Case]) -> Vec<Map> {
    let mut data: [Vec<(State, State, State, usize)>; 6] = std::array::from_fn(|_| Vec::new());
    let raw = fs::read_to_string(cache.join("teacher.tsv")).unwrap();
    team::set(true);
    for line in raw.lines().step_by(16) {
        let mut seq = line.split('\t');
        let mut p: Vec<usize> = seq
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        let mut k = Cache::new();
        let mut h = History::default();
        let mut previous = [[0.; 288]; 6];
        for &id in &p[..p.len() - 1] {
            l.panels.evolve::<false>(
                id,
                &mut k,
                &l.first,
                &l.tiles,
                Simd,
                &[],
                &mut h,
                &mut [0; 6],
                |j, x, _| previous[j] = *x,
            );
        }
        for step in seq.take(20) {
            assert!(all.iter().all(|c| !p.starts_with(&c.p)));
            let tick = p.len() - 1;
            l.panels.evolve::<false>(
                *p.last().unwrap(),
                &mut k,
                &l.first,
                &l.tiles,
                Simd,
                &[],
                &mut h,
                &mut [0; 6],
                |j, x, y| {
                    data[j].push((*x, *y, previous[j], tick));
                    previous[j] = *x;
                },
            );
            p.push(step.split(',').next().unwrap().parse().unwrap());
        }
    }
    team::set(false);
    println!("{} teacher steps per layer", data[0].len());
    data.iter().map(|d| Map::fit(d)).collect()
}
#[derive(Default)]
struct ResultRow {
    ids: Vec<usize>,
    ns: u128,
    body: u128,
    head: u128,
    skips: usize,
}
fn decode(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    c: &Case,
    m: Mode,
    maps: &[Map],
) -> ResultRow {
    let start = Instant::now();
    let mut row = ResultRow::default();
    let mut kv = Cache::new();
    let mut mem = History::default();
    team::set(m != Dense);
    let mut t = c.p[0];
    for i in 0..c.limit + c.p.len() - 1 {
        let now = Instant::now();
        let y = match m {
            Dense => l.dense.step(t, &mut kv),
            TeamDense => l.exact(t, &mut kv),
            _ => l.panels.evolve::<false>(
                t,
                &mut kv,
                &l.first,
                &l.tiles,
                m,
                maps,
                &mut mem,
                &mut [0; 6],
                |_, _, _| {},
            ),
        };
        row.body += now.elapsed().as_nanos();
        if i + 1 < c.p.len() {
            t = c.p[i + 1];
            continue;
        }
        let now = Instant::now();
        t = match m {
            Dense => l.h.pick(&y),
            TeamDense => l.bound.pick(&y),
            _ => bands.pick::<true, false>(&mut l.bound, head, &l.h, &y),
        };
        row.head += now.elapsed().as_nanos();
        row.ids.push(t);
        if t == 2 {
            break;
        }
    }
    team::set(false);
    row.skips = mem.skips;
    drop(mem);
    drop(kv);
    row.ns = start.elapsed().as_nanos();
    row
}
fn squared(x: &State, y: &State) -> f64 {
    x.iter()
        .zip(y)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum()
}
#[derive(Default)]
struct Metrics {
    power: f64,
    error: [f64; 6],
    same_power: f64,
    same_error: f64,
    repeated: usize,
}
fn trace(
    l: &Lab,
    c: &Case,
    ids: &[usize],
    maps: &[Map],
    metrics: &mut [Metrics; 6],
    cost: &mut [u128; 6],
) {
    let mut kv = Cache::new();
    let mut mem = History::default();
    let mut prev = [[0.; 288]; 6];
    let mut last = [[[0.; 288]; 6]; 2];
    let mut repeated = std::collections::BTreeMap::new();
    team::set(true);
    for (tick, &t) in c.p.iter().chain(ids.iter().take(ids.len() - 1)).enumerate() {
        l.panels.evolve::<false>(
            t,
            &mut kv,
            &l.first,
            &l.tiles,
            Simd,
            maps,
            &mut mem,
            &mut [0; 6],
            |j, x, y| {
                let d = &mut metrics[j];
                let power = squared(y, &[0.; 288]);
                d.power += power;
                d.error[0] += squared(y, &prev[j]);
                prev[j] = *y;
                for (i, mode) in [Orbit, Shuffled, Linear].into_iter().enumerate() {
                    d.error[i + 1] += squared(y, &maps[j].estimate(mode, x));
                }
                for (i, m) in [Flow, Scramble].into_iter().enumerate() {
                    d.error[i + 4] += squared(y, &maps[j].live(m, x, &mut last[i][j], tick));
                }
                if let Some(last) = repeated.insert((t, j), *y) {
                    d.same_power += power;
                    d.same_error += squared(y, &last);
                    d.repeated += 1;
                }
            },
        );
    }
    let mut kv = Cache::new();
    for &t in c.p.iter().chain(ids.iter().take(ids.len() - 1)) {
        l.panels.evolve::<true>(
            t,
            &mut kv,
            &l.first,
            &l.tiles,
            Simd,
            maps,
            &mut mem,
            cost,
            |_, _, _| {},
        );
    }
    team::set(false);
}
pub fn run(l: &mut Lab, head: &Head, all: &[Case], cache: &Path, out: &Path, mode: &str) {
    let start = Instant::now();
    let maps = fit(l, cache, all);
    let mut bands = head::Bands::new(&l.bound);
    println!("Field fit {:.2}s", start.elapsed().as_secs_f64());
    let mut log =
        String::from("case\tmode\trep\ttokens\tns\tbody\thead\tsame\tfirst\tskips\tsteps\n");
    let mut raw = String::new();
    let mut times =
        String::from("case\tmode\tsteps\tqkv\tattention\toutput\tgate_up\tactivation\tdown\n");
    let mut cost = [0; 6];
    let mut steps = 0;
    let mut metrics = std::array::from_fn(|_| Metrics::default());
    let modes: &[Mode] = if matches!(mode, "isolate" | "blind") {
        &[
            Dense, TeamDense, Simd, Fine, Spin, Q2, O2, G2, D2, Att2, Ffn2,
        ]
    } else if mode == "refine" {
        &[
            Dense, TeamDense, Simd, Orbit, Flow, Scramble, Two, Joint, Spin, Duet, Triple, Anchor,
        ]
    } else if matches!(mode, "confirm" | "fresh" | "curve" | "stress") {
        &[
            Dense, TeamDense, Simd, Two, Spin, Fine, Ramp, Bend, Cubic, Safe,
        ]
    } else {
        &[
            Dense, TeamDense, Simd, Replay, Slope, Orbit, Shuffled, Linear, LastWave, Byte, Two,
            Feed, Late,
        ]
    };
    for (i, original) in all.iter().enumerate() {
        let take = match mode {
            "blind" => original.set == "blind",
            "stress" | "isolate" => matches!(
                original.label.as_str(),
                "unseen2"
                    | "novel4"
                    | "prior-new0"
                    | "unseen3"
                    | "prior-extra1"
                    | "prior-final6"
                    | "fresh4"
            ),
            "probe" => i < 3,
            "fresh" => original.set == "fresh",
            "check" | "refine" | "curve" => original.set == "dev",
            "confirm" => original.set == "test",
            _ => false,
        };
        if !take {
            continue;
        }
        let c = Case {
            label: original.label.clone(),
            p: original.p.clone(),
            limit: if matches!(mode, "stress" | "isolate" | "blind") {
                original.limit
            } else if matches!(mode, "confirm" | "fresh") {
                48
            } else {
                32
            },
            set: original.set,
        };
        let mut prior = Vec::new();
        let n = modes.len();
        for rep in 0..2 {
            let mut trials: Vec<_> = (0..n).map(|_| ResultRow::default()).collect();
            for k in 0..n {
                let j = (i + if rep == 0 { k } else { n - 1 - k }) % n;
                trials[j] = decode(l, head, &mut bands, &c, modes[j], &maps);
            }
            let gold = &trials[0].ids;
            assert_eq!(gold, &trials[1].ids);
            for (m, row) in modes.iter().zip(&trials) {
                let same = gold == &row.ids;
                let first = if same {
                    0
                } else {
                    1 + row.ids.iter().zip(gold).take_while(|(a, b)| a == b).count()
                };
                let count = row.ids.len() - usize::from(row.ids.last() == Some(&2));
                writeln!(
                    log,
                    "{}\t{m:?}\t{rep}\t{count}\t{}\t{}\t{}\t{}\t{first}\t{}\t{}",
                    c.label,
                    row.ns,
                    row.body,
                    row.head,
                    usize::from(same),
                    row.skips,
                    c.p.len() - 1 + row.ids.len()
                )
                .unwrap();
                if rep == 0 {
                    writeln!(
                        raw,
                        "{}\t{m:?}\t{:?}\t{}\t{:?}",
                        c.label, c.p, c.limit, row.ids
                    )
                    .unwrap();
                    prior.push(row.ids.clone());
                }
            }
            if rep == 1 {
                for (a, b) in prior.iter().zip(&trials) {
                    assert_eq!(a, &b.ids);
                }
                trace(l, &c, gold, &maps, &mut metrics, &mut cost);
                if matches!(
                    mode,
                    "curve" | "confirm" | "fresh" | "stress" | "isolate" | "blind"
                ) {
                    team::set(true);
                    for (&m, r) in modes.iter().zip(&trials).skip(2) {
                        let mut kv = Cache::new();
                        let mut mem = History::default();
                        let mut components = [0; 6];
                        for &t in c.p.iter().chain(r.ids.iter().take(r.ids.len() - 1)) {
                            l.panels.evolve::<true>(
                                t,
                                &mut kv,
                                &l.first,
                                &l.tiles,
                                m,
                                &maps,
                                &mut mem,
                                &mut components,
                                |_, _, _| {},
                            );
                        }
                        write!(times, "{}\t{m:?}\t{}", c.label, c.p.len() + r.ids.len() - 1)
                            .unwrap();
                        for ns in components {
                            write!(times, "\t{ns}").unwrap();
                        }
                        times.push('\n');
                    }
                    team::set(false);
                }
                steps += c.p.len() + gold.len() - 1;
            }
        }
    }
    let mut audit = String::from(
        "layer\tsteps\tprevious\torbit\tshuffle\tlinear\tflow\tscramble\trepeats\tsame_id\n",
    );
    for (i, d) in metrics.iter().enumerate() {
        write!(audit, "{}\t{}", i + 1, steps).unwrap();
        for e in d.error {
            write!(audit, "\t{:.6}", e / d.power).unwrap();
        }
        writeln!(
            audit,
            "\t{}\t{:.6}",
            d.repeated,
            d.same_error / d.same_power
        )
        .unwrap();
    }
    let mut profile = String::from("component\tsteps\tns\n");
    for (name, ns) in [
        "qkv",
        "attention",
        "output",
        "gate_up",
        "activation",
        "down",
    ]
    .iter()
    .zip(cost)
    {
        writeln!(profile, "{name}\t{steps}\t{ns}").unwrap();
    }
    if times.lines().count() > 1 {
        fs::write(out.join("components.tsv"), times).unwrap();
    }
    for (file, data) in [
        ("output.ids", raw),
        ("trials.tsv", log),
        ("error.tsv", audit),
        ("profile.tsv", profile),
    ] {
        fs::write(out.join(file), data).unwrap();
    }
}
