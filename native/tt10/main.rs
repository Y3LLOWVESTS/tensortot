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
    include!("../tt07/body.rs");
    include!("../tt09/attention.rs");
    include!("fast.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("../tt07/cert.rs");
    include!("../tt08/bound.rs");
    include!("early_head.rs");
}
mod standard {
    include!("../tt04/src/shared.rs");
    pub const FIXTURES: [(&str, &[usize]); 3] = CASES;
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
use standard::FIXTURES as CASES;
#[path = "../tt07/team.rs"]
mod team;
use head::{Head, Packed, Short};
use model::{Cache, Fused, State};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
use team::split;
mod bridge {
    include!("../tt06/bridge.rs");
    impl Bridge {
        pub fn weights(&self) -> &[State] {
            &self.0
        }
        pub fn take(self) -> Vec<State> {
            self.0
        }
    }
}
mod common;
mod empty;
mod extended;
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
struct Case {
    label: String,
    p: Vec<usize>,
    limit: usize,
    set: &'static str,
}
fn suite(v: &[&str]) -> Vec<Case> {
    let mut cases: Vec<_> = prompts(v)
        .into_iter()
        .map(|(s, p)| Case {
            label: s.into(),
            p,
            limit: 32,
            set: "old",
        })
        .collect();
    for (i, text) in [
        "One day the bird went to the tree",
        "A white dog sat by the water",
        "My little friend saw a green boat",
        "The black cat was under the tree",
        "My father and I saw a little fish",
        "The old man went to the beach",
    ]
    .iter()
    .enumerate()
    {
        let p = words(v, text);
        assert!(cases.iter().all(|c| c.p != p));
        cases.push(Case {
            label: format!("fresh{i}"),
            p,
            limit: 64,
            set: "fresh",
        });
    }
    cases
}
#[derive(Copy, Clone, PartialEq, Debug)]
enum Mode {
    Dense,
    TeamDense,
    TeamFine,
    Flash,
    Stage1,
    Stage2,
    Wave,
    Shuffle,
    Recover,
    Memory,
    Scout,
    Anchor,
    Late,
    GuardFlash,
    GuardMemory,
    Q8,
    Pair,
    Hybrid,
    Replay,
    Stable,
    Front,
    Rapid,
    GuardRapid,
    ShortOnly,
    Q8Short,
}
use Mode::*;
const DRAFT: &[Mode] = &[
    Flash, Stage1, Stage2, Wave, Shuffle, Recover, Memory, Scout, Anchor, Late,
];
const MODES: &[Mode] = &[
    Dense,
    TeamDense,
    TeamFine,
    Flash,
    Stage1,
    Stage2,
    Wave,
    Shuffle,
    Recover,
    Memory,
    Scout,
    Anchor,
    Late,
    GuardFlash,
    GuardMemory,
    Q8,
    Pair,
    Hybrid,
    Replay,
    Stable,
    Front,
    Rapid,
    GuardRapid,
    ShortOnly,
    Q8Short,
];
struct Lab<'a> {
    direct: head::Direct,
    dense: Fused<'a>,
    panels: Fused<'a>,
    scout: Fused<'a>,
    h: Packed,
    short: Short,
    fit: train::Learned,
    table: model::Table,
    first: model::First,
    blank: model::First,
    tiles: model::Stripes,
    bound: head::Envelope,
}
fn draft(b: &train::Learned, a: Mode, x: &State, prev: &State) -> State {
    let mut y = b.early.apply(x);
    if matches!(a, Stage1 | Stage2 | Recover) {
        b.first.add(x, &mut y);
    }
    match a {
        Stage2 => b.second.add(x, &mut y),
        Wave => b.wave.add(x, &mut y),
        Shuffle => b.shuffled.add(x, &mut y),
        Recover => b.recovery.add(x, &mut y),
        Memory | GuardMemory => {
            let dz = b.memory.apply(prev);
            for i in 0..288 {
                y[i] += dz[i];
            }
        }
        _ => {}
    }
    y
}
impl Lab<'_> {
    fn project(&self, a: Mode, t: usize, kv: &mut Cache, prev: &State) -> State {
        match a {
            Scout => self.fit.scout.apply(&self.scout.step_mode::<3>(t, kv)),
            Anchor | Late => {
                let z = self
                    .panels
                    .run::<1>(t, kv, &self.blank, if a == Late { 4 } else { 2 });
                let delta = if a == Late {
                    self.fit.late.apply(&z)
                } else {
                    self.fit.middle.apply(&z)
                };
                std::array::from_fn(|i| z[i] + delta[i])
            }
            _ => draft(
                &self.fit,
                a,
                &self.dense.cached::<true>(t, kv, &self.table),
                prev,
            ),
        }
    }
    fn decode(&mut self, a: Mode, mut t: usize, limit: usize, pref: &Cache) -> Run {
        let mut kv = pref.fork();
        let mut prev = [0.; 288];
        let mut ids = Vec::with_capacity(limit);
        let mut pending = Vec::with_capacity(limit);
        let mut recovered = 0;
        let mut extra = 0;
        let start = Instant::now();
        team::set(a != Dense);
        for _ in 0..limit {
            let id = match a {
                ShortOnly => self.short.pick(&self.dense.striped::<false, true, false>(
                    t,
                    &mut kv,
                    &self.table,
                    &self.first,
                    &mut self.tiles,
                )),
                Q8Short => self.short.pick(&self.panels.resume::<1, 1, 1>(
                    t,
                    &mut kv,
                    &self.table,
                    &self.first,
                    &mut self.tiles,
                    |_| {},
                )),
                Rapid => {
                    let x = self.panels.resume::<3, 0, 0>(
                        t,
                        &mut kv,
                        &self.table,
                        &self.first,
                        &mut self.tiles,
                        |_| {},
                    );
                    self.direct.pick(&x)
                }
                GuardRapid => {
                    let mut proposal = usize::MAX;
                    let y = self.panels.resume::<3, 3, 3>(
                        t,
                        &mut kv,
                        &self.table,
                        &self.first,
                        &mut self.tiles,
                        |x| {
                            proposal = self.direct.pick(x);
                        },
                    );
                    let winner = self.bound.hinted::<true>(&y, proposal, &self.short);
                    recovered += (proposal != winner) as usize;
                    winner
                }
                Dense => self.h.pick(&self.dense.step(t, &mut kv)),
                TeamDense => self.bound.pick(&self.dense.striped::<false, true, false>(
                    t,
                    &mut kv,
                    &self.table,
                    &self.first,
                    &mut self.tiles,
                )),
                TeamFine => self.bound.pick(&self.panels.striped::<true, true, false>(
                    t,
                    &mut kv,
                    &self.table,
                    &self.first,
                    &mut self.tiles,
                )),
                GuardFlash | GuardMemory => {
                    let mut proposal = usize::MAX;
                    let y = self.dense.resume::<0, 3, 3>(
                        t,
                        &mut kv,
                        &self.table,
                        &self.first,
                        &mut self.tiles,
                        |x| {
                            proposal = self.short.pick(&draft(&self.fit, a, x, &prev));
                        },
                    );
                    let winner = self.bound.hinted::<false>(&y, proposal, &self.short);
                    recovered += (proposal != winner) as usize;
                    prev = y;
                    winner
                }
                Q8 | Pair | Hybrid | Replay | Stable | Front => {
                    let y = match a {
                        Q8 => self.panels.resume::<1, 1, 1>(
                            t,
                            &mut kv,
                            &self.table,
                            &self.first,
                            &mut self.tiles,
                            |_| {},
                        ),
                        Hybrid => self.panels.resume::<2, 1, 2>(
                            t,
                            &mut kv,
                            &self.table,
                            &self.first,
                            &mut self.tiles,
                            |_| {},
                        ),
                        Front => self.panels.resume::<3, 4, 3>(
                            t,
                            &mut kv,
                            &self.table,
                            &self.first,
                            &mut self.tiles,
                            |_| {},
                        ),
                        Stable => self.panels.resume::<3, 2, 3>(
                            t,
                            &mut kv,
                            &self.table,
                            &self.first,
                            &mut self.tiles,
                            |_| {},
                        ),
                        _ => self.panels.resume::<2, 2, 2>(
                            t,
                            &mut kv,
                            &self.table,
                            &self.first,
                            &mut self.tiles,
                            |_| {},
                        ),
                    };
                    if a == Replay {
                        pending.push(t);
                        let candidate = self.h.quick(&y);
                        if self.h.close() {
                            // Repair all cached keys and values back to the last dense checkpoint.
                            // Earlier emitted IDs are fixed. A margin is a heuristic, never a certificate.
                            kv.rewind(kv.position() - pending.len());
                            extra += pending.len();
                            let mut state = [0.; 288];
                            for u in pending.drain(..) {
                                state = self.dense.striped::<false, true, false>(
                                    u,
                                    &mut kv,
                                    &self.table,
                                    &self.first,
                                    &mut self.tiles,
                                );
                            }
                            let chosen = self.bound.pick(&state);
                            recovered += (candidate != chosen) as usize;
                            chosen
                        } else {
                            candidate
                        }
                    } else {
                        self.bound.pick(&y)
                    }
                }
                _ => {
                    let y = self.project(a, t, &mut kv, &prev);
                    prev = y;
                    self.short.pick(&y)
                }
            };
            ids.push(id);
            t = id;
            if id == 2 {
                break;
            }
        }
        team::set(false);
        Run {
            ids,
            ns: start.elapsed().as_nanos(),
            recovered,
            extra,
        }
    }
}
struct Run {
    ids: Vec<usize>,
    ns: u128,
    recovered: usize,
    extra: usize,
}
#[derive(Default, Clone)]
struct Audit {
    hit: usize,
    full: usize,
    top8: usize,
    withheld: usize,
    changed: usize,
    checked: usize,
    skip: usize,
}
fn audit(lab: &mut Lab, cases: &[Case], out: &Path) {
    let mut log=String::from("set\tmode\tsteps\tin_short\tshort_hits\tfull_hits\ttop8_short\tfull_only_hits\tshort_only_hits\tverified\textra_rows_saved\n");
    for set in ["old", "fresh"] {
        let mut rapid = 0;
        let mut rapid_rows = 0;
        let mut ordinary_rows = 0;
        let mut covered = 0;
        let mut n = 0;
        let mut stats = vec![Audit::default(); DRAFT.len()];
        for case in cases.iter().filter(|c| c.set == set) {
            let mut kv = prefix(&lab.dense, &case.p);
            let mut drafts: Vec<_> = DRAFT.iter().map(|_| kv.fork()).collect();
            let mut rapidkv = kv.fork();
            let mut prev = [0.; 288];
            let mut t = *case.p.last().unwrap();
            team::set(true);
            for _ in 0..case.limit {
                let y = lab.dense.step(t, &mut kv);
                let gold = lab.h.pick(&y);
                assert_eq!(lab.bound.pick(&y), gold);
                lab.bound.audit(&lab.h);
                let rows = lab.bound.scanned;
                ordinary_rows += rows;
                let z = lab.panels.resume::<3, 0, 0>(
                    t,
                    &mut rapidkv,
                    &lab.table,
                    &lab.first,
                    &mut lab.tiles,
                    |_| {},
                );
                let guess = lab.direct.pick(&z);
                rapid += (guess == gold) as usize;
                assert_eq!(lab.bound.hinted::<true>(&y, guess, &lab.short), gold);
                lab.bound.audit(&lab.h);
                rapid_rows += lab.bound.scanned;
                let at = lab.short.tokens().binary_search(&gold).ok();
                assert_eq!(lab.short.pick(&y) == gold, at.is_some());
                covered += at.is_some() as usize;
                n += 1;
                for (i, &mode) in DRAFT.iter().enumerate() {
                    let s = &mut stats[i];
                    let z = lab.project(mode, t, &mut drafts[i], &prev);
                    let id = lab.short.pick(&z);
                    let full = lab.h.quick(&z);
                    s.hit += (id == gold) as usize;
                    s.full += (full == gold) as usize;
                    s.withheld += (full == gold && id != gold) as usize;
                    s.changed += (full != gold && id == gold) as usize;
                    if let Some(j) = at {
                        let logits = &lab.short.logits;
                        let rank = logits
                            .iter()
                            .enumerate()
                            .filter(|&(k, v)| *v > logits[j] || (*v == logits[j] && k < j))
                            .count();
                        s.top8 += (rank < 8) as usize;
                    }
                    let guarded = lab.bound.hinted::<false>(&y, id, &lab.short);
                    assert_eq!(guarded, gold, "guard mismatch {mode:?}");
                    s.checked += 1;
                    s.skip += rows - lab.bound.scanned;
                }
                t = gold;
                prev = y;
                if t == 2 {
                    break;
                }
            }
            team::set(false);
        }
        println!("{set} | Rapid {rapid}/{n} on dense prefixes | guarded head {rapid_rows} rows vs {ordinary_rows} with 256 seeds");
        for (&a, s) in DRAFT.iter().zip(&stats) {
            writeln!(
                log,
                "{set}\t{a:?}\t{n}\t{covered}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                s.hit, s.full, s.top8, s.withheld, s.changed, s.checked, s.skip
            )
            .unwrap();
            if a == Flash {
                println!("{set} | {n} decisions | winner in shortlist {covered} | Flash {} short, {} all rows, {} top eight | {} guarded modes passed",s.hit,s.full,s.top8,DRAFT.len());
            }
        }
    }
    fs::write(out.join("audit.tsv"), log).unwrap();
}

#[derive(Clone, Default)]
struct Stat {
    tokens: usize,
    ns: u128,
    match_count: usize,
    recovered: usize,
    extra: usize,
}
impl Stat {
    fn rate(&self) -> f64 {
        self.tokens as f64 * 1e9 / self.ns as f64
    }
}
fn score(lab: &mut Lab, cases: &[Case], out: &Path, reps: usize) {
    let mut trials = String::from(
        "set\tcase\tmode\trep\toutputs\tns\texact\tfirst_diff_1based\tcorrections\treplayed\n",
    );
    let mut outputs = String::new();
    let mut stats = vec![vec![Stat::default(); MODES.len()]; 3];
    for (k, case) in cases.iter().enumerate() {
        let pref = prefix(&lab.dense, &case.p);
        let t = *case.p.last().unwrap();
        let mut records = vec![];
        let mut gold = vec![];
        let mut initial = vec![vec![]; MODES.len()];
        for r in 0..reps {
            for j in 0..MODES.len() {
                let i = (k * 7 + if r % 2 == 0 { j } else { MODES.len() - 1 - j }) % MODES.len();
                let a = MODES[i];
                let Run {
                    ids,
                    ns,
                    recovered,
                    extra,
                } = lab.decode(a, t, case.limit, &pref);
                if r == 0 {
                    initial[i] = ids.clone();
                } else {
                    assert_eq!(initial[i], ids, "nonrepeatable {a:?} {}", case.label);
                }
                if a == Dense {
                    gold = ids.clone();
                }
                let tokens = ids.len() - (ids.last() == Some(&2)) as usize;
                for g in [(case.set == "fresh") as usize, 2] {
                    let s = &mut stats[g][i];
                    s.tokens += tokens;
                    s.ns += ns;
                    s.recovered += recovered;
                    s.extra += extra;
                }
                records.push((i, r, tokens, ns, recovered, extra));
            }
        }
        for (i, &a) in MODES.iter().enumerate() {
            let ids = &initial[i];
            let same = ids == &gold;
            if a == GuardRapid {
                assert_eq!(ids, &initial[2], "guard altered three-digit result");
            }
            if matches!(a, TeamDense | GuardFlash | GuardMemory) {
                assert!(same, "{a:?} mismatch {}", case.label);
            }
            for g in [(case.set == "fresh") as usize, 2] {
                stats[g][i].match_count += same as usize;
            }
            let diff = (0..ids.len().max(gold.len()))
                .find(|&x| ids.get(x) != gold.get(x))
                .map_or(0, |x| x + 1);
            let eos = ids.last() == Some(&2);
            let stop = if eos { "eos" } else { "limit" };
            writeln!(outputs,"{{\"case\":\"{}\",\"set\":\"{}\",\"mode\":\"{a:?}\",\"prompt\":{:?},\"cap\":{},\"ids\":{:?},\"stop\":\"{stop}\"}}",case.label,case.set,case.p,case.limit,&ids[..ids.len()-eos as usize]).unwrap();
            for &(idx, r, tokens, ns, recovered, extra) in &records {
                if idx == i {
                    writeln!(
                        trials,
                        "{}\t{}\t{a:?}\t{r}\t{tokens}\t{ns}\t{}\t{diff}\t{recovered}\t{extra}",
                        case.set, case.label, same as usize
                    )
                    .unwrap();
                }
            }
        }
    }
    let mut summary=String::from("set\tmode\ttokens\tns\ttokens_s\tvs_dense\tvs_team_dense\tsame\treplies\tcorrections\treplayed\n");
    for (g, set) in ["old", "fresh", "pooled"].iter().enumerate() {
        let n = cases.iter().filter(|c| c.set == *set || g == 2).count();
        let row = &stats[g];
        let d = row[0].rate();
        let td = row[1].rate();
        if g == 2 {
            println!("TinyStories | {n} starts x {reps} runs | tok/s | vs Dense | vs TeamDense | whole replies");
        }
        for (a, s) in MODES.iter().zip(row) {
            let rate = s.rate();
            writeln!(
                summary,
                "{set}\t{a:?}\t{}\t{}\t{rate:.1}\t{:.4}\t{:.4}\t{}\t{n}\t{}\t{}",
                s.tokens,
                s.ns,
                rate / d,
                rate / td,
                s.match_count,
                s.recovered,
                s.extra
            )
            .unwrap();
            if g == 2
                && !matches!(
                    a,
                    Stage1
                        | Stage2
                        | Shuffle
                        | Recover
                        | Scout
                        | Anchor
                        | Late
                        | ShortOnly
                        | Q8Short
                )
            {
                println!(
                    "{:12} {:>8.1} {:>7.3}x {:>7.3}x {:>4}/{n}",
                    format!("{a:?}"),
                    rate,
                    rate / d,
                    rate / td,
                    s.match_count
                );
            }
        }
    }
    fs::write(out.join("decode.tsv"), trials).unwrap();
    fs::write(out.join("outputs.jsonl"), outputs).unwrap();
    fs::write(out.join("rates.tsv"), summary).unwrap();
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let out = Path::new(&a[2]);
    let reps = a[3].parse::<usize>().unwrap();
    assert!((1..=5).contains(&reps));
    vision::verify();
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let v = model::vocab(&raw);
    let cases = suite(&v);
    let start = Instant::now();
    let dense = Fused::new(&m);
    let mut panels = Fused::new(&m);
    panels.pack_panels();
    let mut scout = Fused::new(&m);
    scout.keep_first();
    scout.pack_panels();
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    team::set(true);
    let fit = train::train(&dense, &panels, &scout, &mut h, &head, &v, &cases);
    let mut hot = fit.order[..1024].to_vec();
    hot.sort_unstable();
    let short = Short::new(&head, &h, &hot);
    let table = model::Table::new(&dense, short.tokens());
    let first = model::First::new(&panels, short.tokens());
    let blank = model::First::new(&panels, &[]);
    let bound = head::Envelope::new(&head, &h, &fit.order);
    team::set(false);
    let direct = head::Direct::new(&head, &h, &fit.order, &fit.early);
    let mut lab = Lab {
        direct,
        dense,
        panels,
        scout,
        h,
        short,
        fit,
        table,
        first,
        blank,
        tiles: model::Stripes::new(),
        bound,
    };
    println!(
        "Setup {:.2}s | input IDs only | next-token tests follow dense history",
        start.elapsed().as_secs_f64()
    );
    if a[4] == "empty" {
        let mut known = extended::more(&v);
        known.extend(cases);
        empty::run(&mut lab, &v, out, &known);
        return;
    }
    audit(&mut lab, &cases, out);
    score(&mut lab, &cases, out, reps);
    let jobs = common::jobs();
    let mut results = vec![];
    for j in jobs.iter().filter(|j| j.model == "tiny") {
        let pref = prefix(&lab.dense, &j.prompt);
        for (mode, name) in [
            (Dense, "Dense"),
            (GuardFlash, "GuardFlash"),
            (Pair, "Pair"),
            (Replay, "Replay"),
            (Front, "Front"),
            (GuardRapid, "GuardRapid"),
        ] {
            let r = lab.decode(mode, *j.prompt.last().unwrap(), j.cap, &pref);
            results.push((j, name, r.ids, r.ns));
        }
    }
    common::save(out, "tiny", &results);
    let mut more = extended::more(&v);
    for c in &mut more {
        if c.set == "fresh" {
            c.label.insert_str(0, "tt09-");
        }
    }
    if a[4] == "full" {
        more.extend(cases);
    } else {
        more.retain(|c| c.label == "long1");
    }
    for (i, c) in more.iter().enumerate() {
        assert!(more[..i]
            .iter()
            .all(|prev| prev.p != c.p && prev.label != c.label));
    }
    stress(&mut lab, &more, out);
    if a[4] == "full" {
        empty::run(&mut lab, &v, out, &more);
    }
}

fn stress(lab: &mut Lab, cases: &[Case], out: &Path) {
    let mut s = String::from("case\tmode\tsteps\tmatch\tfirst_1based\texpected\tgot\tns\n");
    let modes = [TeamDense, TeamFine, GuardRapid, Pair, Front, Replay];
    let mut same = [0usize; 6];
    let mut n = 0;
    for c in cases {
        let pref = prefix(&lab.dense, &c.p);
        let t = *c.p.last().unwrap();
        let mut gold = vec![];
        let mut fine = vec![];
        for (i, &a) in modes.iter().enumerate() {
            let r = lab.decode(a, t, c.limit, &pref);
            if i == 0 {
                gold = r.ids.clone();
                n += gold.len();
            }
            if i == 1 {
                fine = r.ids.clone();
            }
            if i == 2 {
                assert_eq!(r.ids, fine);
            }
            let first = (0..r.ids.len().max(gold.len())).find(|&j| gold.get(j) != r.ids.get(j));
            same[i] += first.is_none() as usize;
            let token = |ids: &Vec<usize>| {
                first
                    .and_then(|p| ids.get(p))
                    .map_or(String::new(), |x| x.to_string())
            };
            writeln!(
                s,
                "{}\t{a:?}\t{}\t{}\t{}\t{}\t{}\t{}",
                c.label,
                r.ids.len(),
                first.is_none() as usize,
                first.map_or(0, |j| j + 1),
                token(&gold),
                token(&r.ids),
                r.ns
            )
            .unwrap();
        }
    }
    println!(
        "Additional check | {n} decisions | {} starts | {}",
        cases.len(),
        modes
            .iter()
            .zip(same)
            .skip(1)
            .map(|(a, k)| format!("{a:?} {k}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    fs::write(out.join("stress.tsv"), s).unwrap();
}
