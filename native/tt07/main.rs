#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
#[path = "../tt04/src/paths.rs"]
mod paths;
#[path = "../../src/vision.rs"]
mod vision;
mod model {
    include!("../tt04/baseline/model.rs");
    include!("../tt04/src/fused.rs");
    include!("../tt04/src/panel.rs");
    include!("../tt06/kernels.rs");
    include!("../tt06/lookup.rs");
    include!("body.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("cert.rs");
}
mod standard {
    include!("../tt04/src/shared.rs");
    pub const FIXTURES: [(&str, &[usize]); 3] = CASES;
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
use standard::FIXTURES as CASES;
mod team;
use head::{Head, Packed, Short};
use model::{Cache, Fused, State};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
use team::split;
mod bridge {
    include!("../tt06/bridge.rs");
    impl Bridge {
        pub fn take(self) -> Vec<State> {
            self.0
        }
    }
}
mod smol;
mod train;
fn best(x: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..x.len() {
        if x[i] > x[id] {
            id = i;
        }
    }
    id
}
fn words(v: &[&str], text: &str) -> Vec<usize> {
    let mut p = vec![1];
    for s in text.split_whitespace() {
        let word = format!("▁{s}");
        p.push(
            v.iter()
                .position(|&w| w == word)
                .unwrap_or_else(|| panic!("missing piece {word}")),
        );
    }
    p
}
fn prompts(v: &[&str]) -> Vec<(&'static str, Vec<usize>)> {
    let mut a: Vec<_> = CASES.iter().map(|&(s, p)| (s, p.to_vec())).collect();
    for (s, p) in [
        ("dog", "The dog went to the water"),
        ("friend", "My little friend had a red"),
        ("night", "One cold night the cat was"),
        ("morning", "The cat and the dog went"),
        ("river", "One day my friend and I"),
        ("color", "The little boy had a big red"),
        ("game", "It was time for the little"),
        ("rain", "There was water in the"),
        ("home", "A little girl went to the"),
    ] {
        a.push((s, words(v, p)));
    }
    a
}
fn prefix(d: &Fused, p: &[usize]) -> Cache {
    let mut kv = Cache::new();
    for &id in &p[..p.len() - 1] {
        d.step(id, &mut kv);
    }
    kv
}
const LONG: [&str; 8] = [
    "A man and a woman",
    "On a hot day the little dog",
    "I had a little red ball",
    "The boy was very happy",
    "One day a girl and a boy",
    "A small cat went to the house",
    "In the morning the sun was",
    "The little girl had a friend",
];
const EXTRA: [&str; 8] = [
    "It was cold in the house",
    "My friend had a big dog",
    "The boy went to the water",
    "One night a little girl",
    "A happy cat and a small dog",
    "There was a red ball",
    "The sun was hot and the water",
    "A man went to the house with a little",
];
const FINAL: [&str; 8] = [
    "A little boy had a dog",
    "The big red ball was in the water",
    "One day the cat and the girl",
    "The sun went down and it was",
    "A small girl had a friend",
    "On a cold night the little boy",
    "I went to the house and",
    "My little dog was happy",
];
struct Case {
    label: String,
    set: &'static str,
    p: Vec<usize>,
    limit: usize,
}
fn suite(v: &[&str]) -> Vec<Case> {
    let mut cases: Vec<_> = prompts(v)
        .into_iter()
        .map(|(label, p)| Case {
            label: label.into(),
            p,
            set: "short",
            limit: 32,
        })
        .collect();
    for (set, starts) in [
        ("long", LONG),
        ("extra", EXTRA),
        ("final", FINAL),
        (
            "fresh",
            [
                "A boy and his little dog",
                "The girl went to the river",
                "One cold morning the man",
                "The big cat had a little",
                "My dog and I went to the",
                "In a small house there was",
                "A red ball went into the water",
                "The little girl and her friend went",
            ],
        ),
    ] {
        for (i, s) in starts.into_iter().enumerate() {
            cases.push(Case {
                label: format!("{set}{i}"),
                p: words(v, s),
                set,
                limit: if set == "fresh" { 96 } else { 64 },
            });
        }
    }
    cases
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Dense,
    Fine,
    Reuse,
    Hierarchy,
    Adaptive,
    TeamBase,
    TeamTile,
    TeamDense,
    TeamFine,
    TeamPair,
    TeamQ8,
    Cert,
    Lookup,
    Flash,
    Stage1,
    Stage2,
    Anchor,
    Wave,
    Shuffle,
    Recover,
    Verified,
    TeamVerify,
    TeamFlash,
}
use Mode::*;
const MODES: [Mode; 23] = [
    Dense, Fine, Reuse, Hierarchy, Adaptive, TeamBase, TeamTile, TeamDense, TeamFine, TeamPair,
    TeamQ8, Cert, Lookup, Flash, Stage1, Stage2, Anchor, Wave, Shuffle, Recover, Verified,
    TeamVerify, TeamFlash,
];
const LONG_MODES: [Mode; 11] = [
    Dense, Fine, Reuse, Hierarchy, Adaptive, TeamBase, TeamTile, TeamDense, TeamFine, TeamPair,
    TeamQ8,
];
struct Lab<'a> {
    dense: Fused<'a>,
    panels: Fused<'a>,
    h: Packed,
    short: Short,
    table: model::Table,
    first: model::First,
    fit: train::Learned,
    cert: head::Cert,
    buf: Vec<f32>,
}
impl Lab<'_> {
    fn step(&mut self, a: Mode, t: usize, kv: &mut Cache) -> (usize, State) {
        let b = &self.fit;
        let y = match a {
            TeamTile => self.dense.step_mode::<1>(t, kv),
            Dense | Cert | TeamBase => self.dense.step(t, kv),
            Fine => self.panels.step_mode::<5>(t, kv),
            TeamQ8 => self.panels.step_mode::<3>(t, kv),
            TeamPair => self.panels.step_mode::<4>(t, kv),
            Reuse | TeamFine => self.panels.run::<0>(t, kv, &self.first, 6),
            Hierarchy => self.panels.run::<1>(t, kv, &self.first, 6),
            Adaptive => self.panels.run::<2>(t, kv, &self.first, 6),
            Lookup | TeamDense => self.dense.cached::<false>(t, kv, &self.table),
            Anchor => {
                let z = self.panels.run::<1>(t, kv, &self.first, 2);
                let delta = b.middle.apply(&z);
                std::array::from_fn(|i| z[i] + delta[i])
            }
            Flash | TeamFlash | Stage1 | Stage2 | Wave | Shuffle | Recover => {
                let x = self.dense.cached::<true>(t, kv, &self.table);
                let mut y = b.early.apply(&x);
                if matches!(a, Stage1 | Stage2 | Recover) {
                    b.first.add(&x, &mut y);
                }
                match a {
                    Stage2 => b.second.add(&x, &mut y),
                    Wave => b.wave.add(&x, &mut y),
                    Shuffle => b.shuffled.add(&x, &mut y),
                    Recover => b.recovery.add(&x, &mut y),
                    _ => {}
                }
                y
            }
            Verified | TeamVerify => unreachable!(),
        };
        let id = match a {
            Dense | TeamBase => self.h.pick(&y),
            Cert => self.cert.pick(&y),
            Flash | TeamFlash | Stage1 | Stage2 | Anchor | Wave | Shuffle | Recover => {
                self.short.pick(&y)
            }
            _ => self.h.quick(&y),
        };
        (id, y)
    }
    fn verified(
        &mut self,
        mut t: usize,
        kv: &mut Cache,
        f: &mut Cache,
        limit: usize,
    ) -> (Vec<usize>, usize, usize) {
        let mut ids = Vec::with_capacity(limit);
        let (mut proposed, mut accepted) = (0, 0);
        while ids.len() < limit {
            let n = (limit - ids.len() - 1).min(3);
            let mut seq = [t; 4];
            for j in 0..n {
                seq[j + 1] = self.step(Recover, seq[j], f).0;
            }
            proposed += n;
            let before = ids.len();
            let xs = self.dense.verify_batch(&seq[..=n], kv);
            let mut actual = [0; 4];
            self.h.joint(&xs, &mut self.buf, &mut actual[..=n], false);
            for j in 0..=n {
                t = actual[j];
                if t == 2 {
                    return (ids, accepted, proposed);
                }
                ids.push(t);
                if j == n || seq[j + 1] != t {
                    break;
                }
                accepted += 1;
            }
            let end = kv.position() - xs.len();
            let used = ids.len() - before;
            kv.rewind(end + used);
            if f.position() < end + used {
                self.dense.cached::<true>(seq[n], f, &self.table);
            }
            f.rewind(end + used);
        }
        (ids, accepted, proposed)
    }
}
#[derive(Default, Clone)]
struct Stat {
    n: u128,
    ns: u128,
    exact: usize,
    hit: usize,
    proposed: usize,
    accepted: usize,
    rates: Vec<f64>,
    loops: usize,
}
impl Stat {
    fn rate(&self) -> f64 {
        self.n as f64 * 1e9 / self.ns as f64
    }
}
fn render(ids: &[usize], v: &[&str]) -> String {
    ids.iter()
        .map(|&i| v[i])
        .collect::<String>()
        .replace('▁', " ")
        .replace("<0x0A>", "\n")
}
fn bench(
    lab: &mut Lab,
    cases: &[Case],
    modes: &[Mode],
    reps: usize,
    v: &[&str],
    log: &mut String,
    audit: &mut String,
    outputs: &mut String,
) -> (Vec<Stat>, usize) {
    let mut stats = vec![Stat::default(); modes.len()];
    let mut decisions = 0;
    for (c, case) in cases.iter().enumerate() {
        let p = &case.p;
        let mut kv = prefix(&lab.dense, p);
        let mut gold = vec![];
        let mut states = vec![];
        let mut t = *p.last().unwrap();
        for _ in 0..case.limit {
            let (id, x) = lab.step(Dense, t, &mut kv);
            if id == 2 {
                break;
            }
            states.push(x);
            gold.push(id);
            t = id;
        }
        assert!(!gold.is_empty());
        if case.set == "short" && c < 3 {
            let data =
                fs::read_to_string(format!("native/tt04/baseline/{}.ids", case.label)).unwrap();
            let expect: Vec<usize> = data
                .trim()
                .trim_matches(['[', ']'])
                .split(',')
                .map(|s| s.trim().parse().unwrap())
                .collect();
            assert_eq!(gold, expect[..case.limit]);
        }
        decisions += gold.len();
        writeln!(outputs, "## {} {}", case.label, render(&p[1..], v)).unwrap();
        let mut first = vec![vec![]; modes.len()];
        for rep in 0..reps {
            let mut rates = vec![0.; modes.len()];
            for order in 0..modes.len() {
                let i = (order + c * 2 + rep * 7) % modes.len();
                let a = modes[i];
                let mut kv = prefix(&lab.dense, p);
                let mut fast = if matches!(a, Verified | TeamVerify) {
                    Some(prefix(&lab.dense, p))
                } else {
                    None
                };
                let mut pending = *p.last().unwrap();
                let timer = Instant::now();
                team::set(matches!(
                    a,
                    TeamFine
                        | TeamBase
                        | TeamTile
                        | TeamDense
                        | TeamPair
                        | TeamQ8
                        | TeamVerify
                        | TeamFlash
                ));
                let (ids, accepted, proposed) = if let Some(f) = fast.as_mut() {
                    lab.verified(pending, &mut kv, f, case.limit)
                } else {
                    let mut ids = Vec::with_capacity(case.limit);
                    for _ in 0..case.limit {
                        pending = lab.step(a, pending, &mut kv).0;
                        if pending == 2 {
                            break;
                        }
                        ids.push(pending);
                    }
                    (ids, 0, 0)
                };
                team::set(false);
                let ns = timer.elapsed().as_nanos();
                if matches!(
                    a,
                    Dense | Cert | Lookup | TeamBase | TeamTile | TeamDense | Verified | TeamVerify
                ) {
                    assert_eq!(gold, ids, "{} {a:?}", case.label);
                }
                let s = &mut stats[i];
                if rep == 0 {
                    s.exact += usize::from(gold == ids);
                    s.loops +=
                        usize::from((3..=12).any(|k| ids.windows(2 * k).any(|w| w[..k] == w[k..])));
                    writeln!(outputs, "{a:?} {ids:?}\n{}\n", render(&ids, v)).unwrap();
                    first[i] = ids.clone();
                } else {
                    assert_eq!(first[i], ids);
                }
                let diff = (0..gold.len().max(ids.len()))
                    .find(|&k| gold.get(k) != ids.get(k))
                    .map_or(0, |i| i + 1);
                writeln!(
                    log,
                    "{}\t{}\t{a:?}\t{rep}\t{order}\t{}\t{ns}\t{diff}\t{accepted}\t{proposed}",
                    case.set,
                    case.label,
                    ids.len()
                )
                .unwrap();
                s.n += ids.len() as u128;
                s.ns += ns;
                s.proposed += proposed;
                s.accepted += accepted;
                rates[i] = ids.len() as f64 / ns as f64;
            }
            for (s, speed) in stats.iter_mut().zip(&rates) {
                s.rates.push(speed / rates[0]);
            }
        }
        let mut fine_states = vec![];
        for (i, &a) in modes.iter().enumerate() {
            if matches!(a, Verified | TeamVerify) {
                continue;
            }
            if matches!(a, Reuse | TeamFine) {
                assert_eq!(first[i], first[1], "reuse vs fine");
            }
            team::set(matches!(
                a,
                TeamFine
                    | TeamBase
                    | TeamTile
                    | TeamDense
                    | TeamPair
                    | TeamQ8
                    | TeamVerify
                    | TeamFlash
            ));
            let mut hit = 0;
            let mut maxerr = 0f32;
            let mut cache = prefix(&lab.dense, p);
            let mut pending = *p.last().unwrap();
            for (j, &id) in gold.iter().enumerate() {
                let (guess, y) = lab.step(a, pending, &mut cache);
                if a == Cert {
                    assert_eq!(lab.h.pick(&y), guess);
                    lab.cert.check(&lab.h, &lab.fit.order);
                }
                if matches!(a, Dense | Lookup | Cert | TeamBase | TeamTile | TeamDense) {
                    assert_eq!(y.map(f32::to_bits), states[j].map(f32::to_bits));
                }
                if a == Fine {
                    fine_states.push(y.map(f32::to_bits));
                }
                if matches!(a, Reuse | TeamFine) {
                    assert_eq!(y.map(f32::to_bits), fine_states[j]);
                }
                for (&u, &z) in y.iter().zip(&states[j]) {
                    assert!(u.is_finite());
                    maxerr = maxerr.max((u - z).abs());
                }
                hit += usize::from(guess == id);
                pending = id;
            }
            team::set(false);
            stats[i].hit += hit;
            writeln!(
                audit,
                "{}\t{}\t{a:?}\t{}\t{hit}\t{maxerr:.9}",
                case.set,
                case.label,
                gold.len()
            )
            .unwrap();
        }
    }
    let base = stats[0].rate();
    println!(
        "{} | {} starts | {decisions} decisions | 5x {:.0} 13x {:.0} tok/s",
        cases[0].set,
        cases.len(),
        base * 5.,
        base * 13.
    );
    println!("mode           tok/s   pooled median    IDs or drafts   replies loops");
    for (s, a) in stats.iter_mut().zip(modes) {
        s.rates.sort_by(f64::total_cmp);
        let k = s.rates.len();
        let median = (s.rates[k / 2] + s.rates[(k - 1) / 2]) * 0.5;
        let met = if matches!(a, Verified | TeamVerify) {
            format!("{}/{}", s.accepted, s.proposed)
        } else {
            format!("{}/{decisions}", s.hit)
        };
        println!(
            "{:12} {:7.1}  {:.3}x {:.3}x   {:15} {}/{}   {}",
            format!("{a:?}"),
            s.rate(),
            s.rate() / base,
            median,
            met,
            s.exact,
            cases.len(),
            s.loops
        );
    }
    (stats, decisions)
}
fn overall(out: &Path, replies: usize, groups: [(Vec<Stat>, usize); 3]) {
    assert_eq!(MODES[..LONG_MODES.len()], LONG_MODES);
    let total: usize = groups.iter().map(|x| x.1).sum();
    let mut table=String::from("mode\toutputs\tns\ttokens_s\tratio_dense\tratio_fine\tsame_id\tpositions\tidentical\treplies\n");
    let mut pooled = vec![];
    for (i, &mode) in LONG_MODES.iter().enumerate() {
        let mut agg = Stat::default();
        for (group, _) in &groups {
            let s = &group[i];
            agg.n += s.n;
            agg.ns += s.ns;
            agg.hit += s.hit;
            agg.exact += s.exact;
        }
        pooled.push((mode, agg));
    }
    let base = pooled[0].1.rate();
    let fine = pooled[1].1.rate();
    for (a, s) in &pooled {
        writeln!(
            table,
            "{a:?}\t{}\t{}\t{:.3}\t{:.5}\t{:.5}\t{}\t{total}\t{}\t{replies}",
            s.n,
            s.ns,
            s.rate(),
            s.rate() / base,
            s.rate() / fine,
            s.hit,
            s.exact
        )
        .unwrap();
    }
    fs::write(out.join("overall.tsv"), table).unwrap();
    println!("Overall | {replies} starts | {total} positions | Dense {base:.1} | TT06 Fine {fine:.1} tok/s");
    for (title, reference_only) in [
        ("Dense arithmetic", true),
        ("All replies and IDs matched", false),
    ] {
        let (mode, s) = pooled
            .iter()
            .filter(|(a, s)| {
                s.exact == replies
                    && s.hit == total
                    && (!reference_only || matches!(a, Dense | TeamBase | TeamTile | TeamDense))
            })
            .max_by(|a, b| a.1.rate().total_cmp(&b.1.rate()))
            .unwrap();
        println!(
            "{title} | {mode:?} {:.1} tok/s | {:.3}x dense | {:.3}x TT06 Fine",
            s.rate(),
            s.rate() / base,
            s.rate() / fine
        );
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[2]);
    vision::verify();
    model::check_digits();
    let m = gguf::Model::open(Path::new(&args[1])).unwrap();
    let raw = fs::read(&args[1]).unwrap();
    let v = model::vocab(&raw);
    let cases = suite(&v);
    let start = Instant::now();
    let dense = Fused::new(&m);
    let mut panels = Fused::new(&m);
    let bytes = panels.pack_panels();
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    let fit = train::train(&dense, &panels, &mut h, &head, &v, &cases);
    let mut hot = fit.order[..1024].to_vec();
    hot.sort_unstable();
    let short = Short::new(&head, &h, &hot);
    let table = model::Table::new(&dense, short.tokens());
    let first = model::First::new(&panels, short.tokens());
    let cert = head::Cert::new(&head, &h, &fit.order);
    let buf = vec![0.; h.scores.len() * 4];
    let mut lab = Lab {
        dense,
        panels,
        h,
        short,
        table,
        first,
        fit,
        cert,
        buf,
    };
    println!(
        "TinyStories | {bytes} B packed | setup and calibration {:.2}s",
        start.elapsed().as_secs_f64()
    );
    team::set(true);
    team::set(false);
    let mut log = String::from(
        "set\tprompt\tmode\trep\torder\toutputs\tns\tfirst_difference\taccepted\tproposed\n",
    );
    let mut audit = String::from("set\tprompt\tmode\tpositions\tsame_id\tmax_abs_hidden_error\n");
    let mut outputs = String::new();
    let short = bench(
        &mut lab,
        &cases[..12],
        &MODES,
        3,
        &v,
        &mut log,
        &mut audit,
        &mut outputs,
    );
    println!(
        "Cert | {:.2}% of head blocks omitted including fallback work",
        100. * lab.cert.skipped as f64 * 2. / (lab.cert.calls * 15072 * 9) as f64
    );
    println!("Long includes long, extra and final");
    let long = bench(
        &mut lab,
        &cases[12..36],
        &LONG_MODES,
        1,
        &v,
        &mut log,
        &mut audit,
        &mut outputs,
    );
    let fresh = bench(
        &mut lab,
        &cases[36..],
        &LONG_MODES,
        1,
        &v,
        &mut log,
        &mut audit,
        &mut outputs,
    );
    overall(out, cases.len(), [short, long, fresh]);
    for (file, data) in [
        ("decode.tsv", log),
        ("audit.tsv", audit),
        ("outputs.txt", outputs),
    ] {
        fs::write(out.join(file), data).unwrap();
    }
    if args.len() > 3 {
        smol::run(Path::new(&args[3]), out);
    } else {
        println!("H skipped | no SmolLM2 file");
    }
    println!("TT07 complete | dense controls and verified replies passed | approximate modes are empirical");
}
