use super::*;
use model::{SearchWeights, ALL_GROUPS, D, GROUPS};
use std::{collections::BTreeSet, hint::black_box, io::Write as IoWrite, time::Duration};
#[path = "field_fit.rs"]
mod field_fit;
use field_fit::Readout;

const HEADER: &str = "id\tfamily\tstage\trms\tworst_layer\tffn_us\tfine_ffn_us\tffn_ratio\tstress_matches\tstress_total\ttok_s\tdense_tok_s\tteam_tok_s\tfine_tok_s\tx_dense\tx_team\tx_fine\trefreshes\tfit_s";
const ERROR_LIMIT: f64 = 0.01;
const STRESS: [&str; 7] = [
    "unseen2",
    "novel4",
    "prior-new0",
    "unseen3",
    "prior-extra1",
    "prior-final6",
    "fresh4",
];
const FAMILY: [&str; 7] = [
    "layout",
    "precision",
    "sparse",
    "field",
    "delta",
    "dynamic",
    "flow",
];

#[derive(Clone, Copy, Debug)]
struct Config {
    family: u8,
    kernel: u8,
    keep: u8,
    basis: u8,
    rank: u8,
    refresh: u8,
    gate: u8,
    down: u8,
    layers: u8,
}
impl Config {
    fn id(self) -> String {
        format!(
            "f{}-k{}-n{}-b{}-r{}-t{}-g{}-d{}-l{}",
            self.family,
            self.kernel,
            self.keep,
            self.basis,
            self.rank,
            self.refresh,
            self.gate,
            self.down,
            self.layers
        )
    }
}
fn base(family: u8) -> Config {
    Config {
        family,
        kernel: 4,
        keep: 24,
        basis: 4,
        rank: 0,
        refresh: 0,
        gate: 0,
        down: 0,
        layers: 63,
    }
}
fn fast() -> Vec<Config> {
    let mut a = vec![];
    for kernel in [4, 1, 2, 3, 8, 16, 24] {
        a.push(Config { kernel, ..base(0) });
    }
    for (gate, down) in [(10, 0), (0, 10), (25, 25), (50, 50)] {
        a.push(Config {
            gate,
            down,
            ..base(1)
        });
    }
    for keep in [23, 20, 12] {
        a.push(Config { keep, ..base(2) });
        a.push(Config { keep, ..base(5) });
    }
    for (basis, rank, keep) in [
        (1, 24, 0),
        (2, 48, 0),
        (3, 48, 0),
        (4, 32, 0),
        (4, 32, 12),
        (2, 24, 20),
        (4, 24, 23),
    ] {
        a.push(Config {
            basis,
            rank,
            keep,
            ..base(3)
        });
    }
    for (basis, rank, refresh) in [(1, 24, 2), (4, 24, 2), (4, 48, 4), (2, 48, 4)] {
        a.push(Config {
            basis,
            rank,
            refresh,
            keep: 0,
            ..base(4)
        });
    }
    for gate in [10, 40, 80] {
        a.push(Config {
            basis: 4,
            rank: 24,
            refresh: 8,
            keep: 0,
            gate,
            ..base(4)
        });
    }
    for (basis, rank, keep) in [(1, 24, 0), (2, 24, 0), (3, 24, 0), (4, 24, 12), (2, 24, 23)] {
        a.push(Config {
            basis,
            rank,
            keep,
            ..base(6)
        });
    }
    a
}
fn grid() -> Vec<Config> {
    let mut a = fast();
    // First visit inexpensive exact-layout and small residual variants.
    // Interleave families and mask depths instead of spending hours on just one.
    for layers in [63, 32, 1, 48, 3, 21, 42, 16, 8, 4, 2, 7, 56, 31, 62, 15, 60] {
        for kernel in [8, 16, 24] {
            a.push(Config {
                kernel,
                layers,
                ..base(0)
            });
        }
        for kernel in [3, 4, 1, 2] {
            a.push(Config {
                kernel,
                layers,
                ..base(0)
            });
            for cut in [1, 3, 5, 10, 15, 25, 40, 60, 100] {
                for (gate, down) in [(cut, 0), (0, cut), (cut, cut)] {
                    a.push(Config {
                        kernel,
                        layers,
                        gate,
                        down,
                        ..base(1)
                    });
                }
            }
        }
        for keep in [23, 22, 21, 20, 18, 16, 12, 8, 4, 0] {
            a.push(Config {
                keep,
                layers,
                ..base(2)
            });
            a.push(Config {
                keep,
                layers,
                ..base(5)
            });
            for basis in [4, 2, 1, 3, 0] {
                for rank in [8, 16, 24, 32, 48, 64, 96] {
                    if (1..=3).contains(&basis) && rank > 48 {
                        continue;
                    }
                    a.push(Config {
                        keep,
                        basis,
                        rank,
                        layers,
                        ..base(3)
                    });
                    if rank <= 48 && [23, 20, 12, 0].contains(&keep) {
                        a.push(Config {
                            keep,
                            basis,
                            rank,
                            layers,
                            ..base(6)
                        });
                    }
                }
            }
        }
        for refresh in [2, 3, 4, 6, 8, 12, 16, 32] {
            for basis in [4, 2, 1, 3, 0] {
                for rank in [8, 16, 24, 32, 48, 64, 96] {
                    if (1..=3).contains(&basis) && rank > 48 {
                        continue;
                    }
                    a.push(Config {
                        keep: 0,
                        basis,
                        rank,
                        refresh,
                        layers,
                        ..base(4)
                    });
                }
            }
        }
        for refresh in [4, 8, 16, 32] {
            for gate in [5, 10, 20, 40, 60, 80] {
                for (basis, rank) in [(4, 16), (4, 32), (2, 24), (3, 24)] {
                    a.push(Config {
                        keep: 0,
                        basis,
                        rank,
                        refresh,
                        gate,
                        layers,
                        ..base(4)
                    });
                }
            }
        }
    }
    let mut seen = BTreeSet::new();
    a.retain(|c| seen.insert(c.id()));
    a
}

pub struct Frame {
    x: [State; 6],
    y: [State; 6],
    reset: bool,
}
struct Data {
    train: Vec<Frame>,
    screen: Vec<Frame>,
    banks: Vec<Vec<Vec<State>>>,
    order: [[usize; GROUPS]; 6],
}
fn capture(l: &Lab, path: &Path, all: &[Case]) -> Data {
    let mut train = vec![];
    let mut screen = vec![];
    let raw = fs::read_to_string(path.join("teacher.tsv")).unwrap();
    team::set(true);
    for (i, line) in raw.lines().enumerate() {
        if i % 32 != 0 && i % 32 != 16 {
            continue;
        }
        let dest = if i % 32 == 0 { &mut train } else { &mut screen };
        let mut seq = line.split('\t');
        let prefix: Vec<usize> = seq
            .next()
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        let mut ids = prefix;
        ids.extend(
            seq.take(12)
                .map(|s| s.split(',').next().unwrap().parse::<usize>().unwrap()),
        );
        let mut kv = Cache::new();
        for (t, &id) in ids.iter().enumerate() {
            if all.iter().any(|c| ids[..=t].starts_with(&c.p)) {
                break;
            }
            let mut frame = Frame {
                x: [[0.; D]; 6],
                y: [[0.; D]; 6],
                reset: t == 0,
            };
            l.panels.search_step(id, &mut kv, &l.first, |j, x| {
                let y = l.panels.reference_ffn(j, x);
                frame.x[j] = *x;
                frame.y[j] = y;
                y
            });
            dest.push(frame);
        }
    }
    assert!(train.len() > 100 && screen.len() > 100);
    let mut energy = [[0f64; GROUPS]; 6];
    for frame in train.iter().step_by(2) {
        for j in 0..6 {
            let h = l.panels.search_hidden(j, &frame.x[j]);
            let p = l.panels.group_energy(j, &h);
            for (e, v) in energy[j].iter_mut().zip(p) {
                *e += v;
            }
        }
    }
    team::set(false);
    let order = std::array::from_fn(|j| {
        let mut a = std::array::from_fn(|i| i);
        a.sort_by(|&i, &k| energy[j][k].total_cmp(&energy[j][i]).then(i.cmp(&k)));
        a
    });
    let banks = (0..6).map(|j| field_fit::banks(&train, j)).collect();
    println!(
        "Captured {} training and {} separate operator-screen steps | six layers",
        train.len(),
        screen.len()
    );
    Data {
        train,
        screen,
        banks,
        order,
    }
}
struct Candidate {
    cfg: Config,
    masks: [u32; 6],
    fields: Vec<Option<Readout>>,
}
impl Candidate {
    fn fit(cfg: Config, l: &Lab, weights: &SearchWeights, data: &Data) -> Self {
        let masks = std::array::from_fn(|j| {
            data.order[j][..cfg.keep as usize]
                .iter()
                .fold(0, |a, &i| a | (1 << i))
        });
        team::set(true);
        let fields = (0..6)
            .map(|j| {
                if cfg.rank == 0 || cfg.layers & (1 << j) == 0 {
                    return None;
                }
                let points = data.train.iter().map(|f| {
                    let partial = l
                        .panels
                        .candidate_ffn(weights, j, &f.x[j], masks[j], cfg.kernel, 0, 0, GROUPS);
                    (
                        f.x[j],
                        std::array::from_fn(|i| f.y[j][i] - partial[i]),
                        f.reset,
                    )
                });
                Some(Readout::fit(
                    &data.banks[j][cfg.basis as usize][..cfg.rank as usize],
                    points,
                    cfg.family == 6,
                ))
            })
            .collect();
        team::set(false);
        Self { cfg, masks, fields }
    }
    fn ffn(&self, f: &Fused, w: &SearchWeights, mem: &mut Memory, j: usize, x: &State) -> State {
        if self.cfg.layers & (1 << j) == 0 {
            return f.reference_ffn(j, x);
        }
        if self.cfg.family == 4 {
            let a = self.fields[j].as_ref().unwrap().apply(x);
            let drift = if self.cfg.gate == 0 {
                false
            } else {
                let mut error = 0.;
                let mut power = 0.;
                for (&u, &v) in x.iter().zip(&mem.anchor[j]) {
                    error += (u - v) * (u - v);
                    power += v * v;
                }
                let cutoff = self.cfg.gate as f32 / 100.;
                error > cutoff * cutoff * power.max(1e-20)
            };
            if mem.tick % self.cfg.refresh as usize == 0 || drift {
                let y = f.reference_ffn(j, x);
                mem.offset[j] = std::array::from_fn(|i| y[i] - a[i]);
                mem.anchor[j] = *x;
                mem.refreshes += 1;
                return y;
            }
            return std::array::from_fn(|i| mem.offset[j][i] + a[i]);
        }
        let mut y = f.candidate_ffn(
            w,
            j,
            x,
            if self.cfg.family == 5 {
                ALL_GROUPS
            } else {
                self.masks[j]
            },
            self.cfg.kernel,
            self.cfg.gate,
            self.cfg.down,
            if self.cfg.family == 5 {
                self.cfg.keep as usize
            } else {
                GROUPS
            },
        );
        if let Some(m) = &self.fields[j] {
            let p = if self.cfg.family == 6 {
                m.evolving(x, &mut mem.prev[j], mem.tick)
            } else {
                m.apply(x)
            };
            for i in 0..D {
                y[i] += p[i];
            }
        }
        y
    }
}
struct Memory {
    tick: usize,
    offset: [State; 6],
    refreshes: usize,
    prev: [State; 6],
    anchor: [State; 6],
}
impl Memory {
    fn new() -> Self {
        Self {
            tick: 0,
            offset: [[0.; D]; 6],
            refreshes: 0,
            prev: [[0.; D]; 6],
            anchor: [[0.; D]; 6],
        }
    }
    fn reset(&mut self) {
        self.tick = 0;
        self.offset = [[0.; D]; 6];
        self.prev = [[0.; D]; 6];
        self.anchor = [[0.; D]; 6];
    }
}
fn error(c: &Candidate, l: &Lab, w: &SearchWeights, frames: &[Frame]) -> (f64, f64) {
    let mut e = [0f64; 6];
    let mut p = [0f64; 6];
    let mut m = Memory::new();
    team::set(true);
    for f in frames {
        if f.reset {
            m.reset()
        }
        for j in 0..6 {
            let y = c.ffn(&l.panels, w, &mut m, j, &f.x[j]);
            for (&a, &b) in y.iter().zip(&f.y[j]) {
                e[j] += (a as f64 - b as f64).powi(2);
                p[j] += (b as f64).powi(2);
            }
        }
        m.tick += 1;
    }
    team::set(false);
    let rms = (e.iter().sum::<f64>() / p.iter().sum::<f64>()).sqrt();
    let worst = (0..6)
        .map(|j| (e[j] / p[j].max(1e-30)).sqrt())
        .fold(0., f64::max);
    if !rms.is_finite() || !worst.is_finite() {
        (f64::INFINITY, f64::INFINITY)
    } else {
        (rms, worst)
    }
}
fn time_ops(c: &Candidate, l: &Lab, w: &SearchWeights, frames: &[Frame]) -> (f64, f64) {
    let mut times = [0u128; 2];
    team::set(true);
    for rep in 0..3 {
        for j in [rep % 2, 1 - rep % 2] {
            let mut m = Memory::new();
            let t = Instant::now();
            for f in frames {
                if f.reset {
                    m.reset();
                }
                for k in 0..6 {
                    let x = black_box(&f.x[k]);
                    let y = if j == 0 {
                        l.panels.reference_ffn(k, x)
                    } else {
                        c.ffn(&l.panels, w, &mut m, k, x)
                    };
                    black_box(y);
                }
                m.tick += 1;
            }
            times[j] += t.elapsed().as_nanos();
        }
    }
    team::set(false);
    let us = |j: usize| times[j] as f64 / 1000. / (3 * frames.len()) as f64;
    (us(1), us(0))
}

#[derive(Default)]
struct Decode {
    ids: Vec<usize>,
    time: f64,
    refresh: usize,
}
impl Decode {
    fn count(&self) -> usize {
        self.ids.len() - usize::from(self.ids.last() == Some(&2))
    }
}
fn decode(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    case: &Case,
    mode: u8,
    cand: Option<(&Candidate, &SearchWeights)>,
) -> Decode {
    let start = Instant::now();
    let mut r = Decode::default();
    let mut kv = Cache::new();
    let mut mem = Memory::new();
    let mut old = waves::History::default();
    team::set(mode != 0);
    let mut t = case.p[0];
    for i in 0..case.limit + case.p.len() - 1 {
        let y = match mode {
            0 => l.dense.step(t, &mut kv),
            1 => l.exact(t, &mut kv),
            2 => l.panels.evolve::<false>(
                t,
                &mut kv,
                &l.first,
                &l.tiles,
                study::Mode::Fine,
                &[],
                &mut old,
                &mut [0; 6],
                |_, _, _| {},
            ),
            _ => {
                let (c, w) = cand.unwrap();
                let y = l.panels.search_step(t, &mut kv, &l.first, |j, x| {
                    c.ffn(&l.panels, w, &mut mem, j, x)
                });
                mem.tick += 1;
                y
            }
        };
        if i + 1 < case.p.len() {
            t = case.p[i + 1];
            continue;
        }
        t = match mode {
            0 => l.h.pick(&y),
            1 => l.bound.pick(&y),
            _ => bands.pick::<true, false>(&mut l.bound, head, &l.h, &y),
        };
        r.ids.push(t);
        if t == 2 {
            break;
        }
    }
    team::set(false);
    r.refresh = mem.refreshes;
    drop(mem);
    drop(kv);
    drop(old);
    r.time = start.elapsed().as_secs_f64();
    r
}
struct Reference<'a> {
    case: &'a Case,
    gold: Vec<usize>,
    dense: Decode,
    team: Decode,
    fine_match: bool,
}
fn reference<'a>(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    cases: Vec<&'a Case>,
) -> Vec<Reference<'a>> {
    cases
        .into_iter()
        .map(|case| {
            let dense = decode(l, head, bands, case, 0, None);
            let team = decode(l, head, bands, case, 1, None);
            let fine = decode(l, head, bands, case, 2, None);
            if case.set != "tt23-hold" {
                assert_eq!(dense.ids, team.ids, "TeamDense mismatch {}", case.label);
                assert_eq!(dense.ids, fine.ids, "Fine mismatch {}", case.label);
            }
            let fine_match = dense.ids == fine.ids;
            Reference {
                case,
                gold: dense.ids.clone(),
                dense,
                team,
                fine_match,
            }
        })
        .collect()
}
struct Generation {
    matches: usize,
    total: usize,
    rate: [f64; 4],
    refresh: usize,
    first: Vec<String>,
}
fn generate(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    w: &SearchWeights,
    c: &Candidate,
    refs: &[Reference],
) -> Generation {
    let mut time = [0.; 4];
    let mut n = [0; 4];
    let mut matches = 0;
    let mut refresh = 0;
    let mut first = vec![];
    for (i, r) in refs.iter().enumerate() {
        time[0] += r.dense.time;
        n[0] += r.dense.count();
        time[1] += r.team.time;
        n[1] += r.team.count();
        let mut passed = true;
        let mut failure = 0;
        for rep in 0..2 {
            for mode in [2 + (i + rep) % 2, 3 - (i + rep) % 2] {
                let a = decode(l, head, bands, r.case, mode as u8, Some((c, w)));
                time[mode] += a.time;
                n[mode] += a.count();
                if mode == 2 {
                    assert_eq!(a.ids == r.gold, r.fine_match);
                } else {
                    refresh += a.refresh;
                    if a.ids != r.gold {
                        passed = false;
                        failure = 1 + a
                            .ids
                            .iter()
                            .zip(&r.gold)
                            .take_while(|(a, b)| a == b)
                            .count();
                    }
                }
            }
        }
        matches += usize::from(passed);
        first.push(format!(
            "{}\t{}\t{}\t{}\t{}",
            r.case.label,
            usize::from(passed),
            failure,
            usize::from(r.fine_match),
            usize::from(r.team.ids == r.gold)
        ));
    }
    Generation {
        matches,
        total: refs.len(),
        rate: std::array::from_fn(|j| n[j] as f64 / time[j]),
        refresh,
        first,
    }
}
fn atomic(path: &Path, s: &str) {
    let tmp = path.with_extension("tmp");
    let mut f = fs::File::create(&tmp).unwrap();
    f.write_all(s.as_bytes()).unwrap();
    f.sync_all().unwrap();
    drop(f);
    fs::rename(&tmp, path).unwrap();
}
fn save_trial(
    out: &Path,
    cfg: Config,
    stage: &str,
    e: f64,
    worst: f64,
    t: f64,
    b: f64,
    g: Option<&Generation>,
    fit: f64,
    display: bool,
) {
    let (m, n, r, k, details) = match g {
        Some(g) => (g.matches, g.total, g.rate, g.refresh, g.first.join("\n")),
        None => (0, 0, [0.; 4], 0, String::new()),
    };
    let ratio = |a: f64, b: f64| if b > 0. { a / b } else { 0. };
    let line=format!("{}\t{}\t{}\t{:.9}\t{:.9}\t{:.4}\t{:.4}\t{:.5}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.5}\t{:.5}\t{:.5}\t{}\t{:.3}\n",
        cfg.id(),FAMILY[cfg.family as usize],stage,e,worst,t,b,ratio(t,b),m,n,r[3],r[0],r[1],r[2],ratio(r[3],r[0]),ratio(r[3],r[1]),ratio(r[3],r[2]),k,fit);
    if g.is_some() {
        atomic(
            &out.join("cases").join(format!("{}.tsv", cfg.id())),
            &format!("case\tmatch\tfirst_difference\tfine_match\tteam_match\n{details}\n"),
        );
    }
    atomic(
        &out.join("results").join(format!("{}.tsv", cfg.id())),
        &line,
    );
    if display || stage == "survivor" {
        println!(
            "{} {} {} | rms {:.5} | FFN {:.2}/{:.2} us | matches {}/{} | {:.0} tok/s | {:.3}x Fine",
            cfg.id(),
            FAMILY[cfg.family as usize],
            stage,
            e,
            t,
            b,
            m,
            n,
            r[3],
            ratio(r[3], r[2])
        );
    }
}
fn previous(out: &Path) -> Vec<(String, String, f64)> {
    fs::read_dir(out.join("results"))
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            if p.extension().and_then(|x| x.to_str()) != Some("tsv") {
                return None;
            }
            let s = fs::read_to_string(p).unwrap();
            let row: Vec<_> = s.trim_end().split('\t').collect();
            assert_eq!(row.len(), 19);
            Some((
                row[0].to_string(),
                row[2].to_string(),
                row[16].parse().unwrap(),
            ))
        })
        .collect()
}

pub fn run(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    cache: &Path,
    out: &Path,
    mode: &str,
    seconds: u64,
) {
    let start = Instant::now();
    for p in ["results", "cases"] {
        fs::create_dir_all(out.join(p)).unwrap();
    }
    atomic(&out.join("header.tsv"), &format!("{HEADER}\n"));
    let weights = SearchWeights::new(&l.panels);
    let data = capture(l, cache, all);
    let mut bands = head::Bands::new(&l.bound);
    let mut candidates = grid();
    let archived = previous(out);
    if mode == "validate" {
        let freeze = out.join("frozen.txt");
        let id = if freeze.exists() {
            fs::read_to_string(&freeze).unwrap().trim().to_string()
        } else {
            let mut winners: Vec<_> = archived.iter().filter(|r| r.1 == "survivor").collect();
            winners.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
            if winners.is_empty() {
                println!("No speed-and-stress survivor. Held-out prompts remain unused.");
                return;
            }
            // Retest the leading stress survivors on the stress cases plus
            // the eight already-used development prompts. Only then freeze one.
            let refs = reference(
                l,
                head,
                &mut bands,
                all.iter()
                    .filter(|c| STRESS.contains(&c.label.as_str()) || c.set == "dev")
                    .collect(),
            );
            assert_eq!(refs.len(), 15);
            let mut qualified = vec![];
            let mut table = String::from("id\tmatches\ttotal\ttok_s\tfine_tok_s\tx_fine\n");
            for r in winners.into_iter().take(12) {
                let cfg = candidates.iter().find(|c| c.id() == r.0).copied().unwrap();
                let cand = Candidate::fit(cfg, l, &weights, &data);
                let g = generate(l, head, &mut bands, &weights, &cand, &refs);
                let ratio = g.rate[3] / g.rate[2];
                writeln!(
                    table,
                    "{}\t{}\t{}\t{:.3}\t{:.3}\t{:.5}",
                    r.0, g.matches, g.total, g.rate[3], g.rate[2], ratio
                )
                .unwrap();
                if g.matches == g.total && ratio > 1.01 {
                    qualified.push((r.0.clone(), ratio));
                }
            }
            atomic(&out.join("promotion.tsv"), &table);
            let Some((id, _)) = qualified
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            else {
                println!("No promotion candidate passed all 15 replies and speed. Holdout remains unused.");
                return;
            };
            atomic(&freeze, &format!("{id}\n"));
            id
        };
        if out.join("validation.tsv").exists() {
            println!("Frozen validation is already complete.");
            return;
        }
        let cfg = candidates.iter().find(|c| c.id() == id).copied().unwrap();
        let cand = Candidate::fit(cfg, l, &weights, &data);
        let refs = reference(
            l,
            head,
            &mut bands,
            all.iter().filter(|c| c.set == "tt23-hold").collect(),
        );
        assert_eq!(refs.len(), 8);
        let g = generate(l, head, &mut bands, &weights, &cand, &refs);
        atomic(&out.join("validation.tsv"),&format!("id\tmatches\ttotal\ttok_s\tdense\tteam\tfine\tx_dense\tx_team\tx_fine\n{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.5}\t{:.5}\t{:.5}\n",id,g.matches,g.total,g.rate[3],g.rate[0],g.rate[1],g.rate[2],g.rate[3]/g.rate[0],g.rate[3]/g.rate[1],g.rate[3]/g.rate[2]));
        atomic(
            &out.join("validation-cases.tsv"),
            &format!(
                "case\tmatch\tfirst_difference\tfine_match\tteam_match\n{}\n",
                g.first.join("\n")
            ),
        );
        println!(
            "Frozen {} | {} / {} held-out | {:.0} tok/s | {:.2}x Dense | {:.3}x Fine",
            id,
            g.matches,
            g.total,
            g.rate[3],
            g.rate[3] / g.rate[0],
            g.rate[3] / g.rate[2]
        );
        return;
    }
    assert!(
        !out.join("frozen.txt").exists(),
        "Search has been frozen. Use a new session for further research with a new holdout."
    );
    if mode == "fast" {
        candidates = fast();
    }
    if mode == "smoke" {
        candidates = fast()
            .into_iter()
            .filter(|c| {
                (c.family == 0 && [4, 24].contains(&c.kernel))
                    || (c.family == 3 && c.keep == 12)
                    || (c.family == 4 && c.basis == 1)
                    || (c.family == 5 && c.keep == 23)
            })
            .collect();
    }
    let completed: BTreeSet<_> = archived.iter().map(|x| x.0.as_str()).collect();
    // Within a family that already passed stress, search its remaining variants first.
    // Ranking uses no held-out scores. Equal priorities preserve grid order.
    if mode == "exhaustive" {
        let wins: BTreeSet<_> = archived
            .iter()
            .filter(|r| r.1 == "survivor")
            .map(|r| r.0.split('-').next().unwrap())
            .collect();
        candidates.sort_by_key(|c| !wins.contains(format!("f{}", c.family).as_str()));
    }
    atomic(
        &out.join("plan.tsv"),
        &format!(
            "id\n{}\n",
            candidates
                .iter()
                .map(|c| c.id())
                .collect::<Vec<_>>()
                .join("\n")
        ),
    );
    let refs = reference(
        l,
        head,
        &mut bands,
        all.iter()
            .filter(|c| STRESS.contains(&c.label.as_str()))
            .collect(),
    );
    assert_eq!(refs.len(), 7);
    let mut done = 0;
    for cfg in candidates {
        if completed.contains(cfg.id().as_str()) {
            continue;
        }
        if start.elapsed() >= Duration::from_secs(seconds) {
            break;
        }
        let t = Instant::now();
        let c = Candidate::fit(cfg, l, &weights, &data);
        let fit = t.elapsed().as_secs_f64();
        let (e, worst) = error(&c, l, &weights, &data.screen);
        let numerical = worst <= ERROR_LIMIT;
        let (mut t, mut b) = if numerical || mode != "exhaustive" {
            time_ops(&c, l, &weights, &data.screen)
        } else {
            (0., 0.)
        };
        // Borderline measurements receive one additional balanced comparison.
        if numerical && t >= b * 0.95 && t <= b * 1.05 && b > 0. {
            let (a, cost) = time_ops(&c, l, &weights, &data.screen);
            t = (t + a) * 0.5;
            b = (b + cost) * 0.5;
        }
        let fast_enough = t > 0. && t < b * 0.99;
        let g = if numerical && fast_enough {
            Some(generate(l, head, &mut bands, &weights, &c, &refs))
        } else {
            None
        };
        let stage = if !numerical {
            "error"
        } else if !fast_enough {
            "time"
        } else if let Some(g) = &g {
            if g.matches != g.total {
                "stress"
            } else if g.rate[3] <= g.rate[2] * 1.01 {
                "endtime"
            } else {
                "survivor"
            }
        } else {
            unreachable!()
        };
        save_trial(
            out,
            cfg,
            stage,
            e,
            worst,
            t,
            b,
            g.as_ref(),
            fit,
            mode != "exhaustive" || done % 25 == 0,
        );
        done += 1;
    }
    println!(
        "TT23 {} | {} new candidates | {} total completed | {:.1}s | run again to resume",
        mode,
        done,
        completed.len() + done,
        start.elapsed().as_secs_f64()
    );
}
