#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
#[path = "../../src/vision.rs"]
mod vision;
mod model {
    include!("../tt04/baseline/model.rs");
    include!("../tt04/src/fused.rs");
    include!("../tt04/src/panel.rs");
    include!("../tt06/kernels.rs");
    include!("../tt06/lookup.rs");
    include!("../tt07/body.rs");
    include!("attention.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("../tt08/bound.rs");
    include!("readout.rs");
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
use std::{env, fs, path::Path, time::Instant};
use team::split;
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
const CAL: &[&str] = &[
    "The sun was hot",
    "A man had a small",
    "It was time to go",
    "My friend and I",
    "There was a big red",
    "The cat was very",
    "The dog was little",
    "The man went to the",
    "One day a little",
    "It was a cold",
    "My little cat had",
    "A big dog was",
    "The water was very",
    "One night a man",
    "There was a little",
    "The sun went to",
];
fn calibration(d: &Fused, h: &mut Packed, v: &[&str], cases: &[Case]) -> Vec<usize> {
    let mut freq = vec![0u32; head::ROWS];
    for s in CAL {
        let p = words(v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        let mut kv = prefix(d, &p);
        let mut t = *p.last().unwrap();
        for _ in 0..64 {
            let x = d.step(t, &mut kv);
            t = h.pick(&x);
            let mut ranks: Vec<_> = (0..freq.len()).collect();
            ranks.select_nth_unstable_by(64, |&a, &b| {
                h.scores[b].total_cmp(&h.scores[a]).then(a.cmp(&b))
            });
            for &j in &ranks[..64] {
                freq[j] += 1;
            }
            if t == 2 {
                break;
            }
        }
    }
    let mut order: Vec<_> = (0..freq.len()).collect();
    order.sort_unstable_by_key(|&j| (std::cmp::Reverse(freq[j]), j));
    order
}
struct Lab<'a> {
    d: Fused<'a>,
    panels: Fused<'a>,
    first: model::First,
    table: model::Table,
    h: Packed,
    bound: head::Envelope,
}
mod smol {
    include!("../tt07/smol.rs");
    include!("compact.rs");
}
mod field;
mod trial;
use trial::{Ledger, Record, Trial};
const MODES: [&str; 7] = [
    "BoundDense",
    "StripeDense",
    "BoundFine",
    "StripeFine",
    "TeamStripeFine",
    "TeamDirectFine",
    "TeamStripeDense",
];
impl Lab<'_> {
    fn step(&self, arm: usize, id: usize, k: &mut Cache, s: &mut model::Stripes) -> State {
        match arm {
            0 => self.d.cached::<false>(id, k, &self.table),
            1 => self
                .d
                .striped::<false, false, true>(id, k, &self.table, &self.first, s),
            2 => self.panels.run::<0>(id, k, &self.first, 6),
            3 => self
                .panels
                .striped::<true, false, true>(id, k, &self.table, &self.first, s),
            4 => self
                .panels
                .striped::<true, true, true>(id, k, &self.table, &self.first, s),
            5 => self
                .panels
                .striped::<true, true, false>(id, k, &self.table, &self.first, s),
            6 => self
                .d
                .striped::<false, true, true>(id, k, &self.table, &self.first, s),
            _ => unreachable!(),
        }
    }
    fn decode(&mut self, c: &Case, arm: usize, s: &mut model::Stripes) -> Record {
        let mut k = prefix(&self.d, &c.p);
        let mut t = *c.p.last().unwrap();
        trial::measure(c.limit, || {
            if k.position() == c.p.len() - 1 && matches!(arm, 1 | 3 | 4 | 6) {
                s.prefix(&k);
            }
            let x = self.step(arm, t, &mut k, s);
            t = self.bound.pick(&x);
            t
        })
    }
    fn check(&mut self, c: &Case, which: usize, ids: &[usize], s: &mut model::Stripes) {
        let mut k = prefix(&self.d, &c.p);
        let mut alt = prefix(&self.d, &c.p);
        s.prefix(&alt);
        let mut t = *c.p.last().unwrap();
        team::set(true);
        for &want in ids {
            let x = self.step(if which == 1 || which == 6 { 0 } else { 2 }, t, &mut k, s);
            let y = self.step(which, t, &mut alt, s);
            assert_eq!(
                x.map(f32::to_bits),
                y.map(f32::to_bits),
                "state {}",
                c.label
            );
            Fused::compare_cache(&k, &alt);
            t = self.h.quick(&x);
            assert_eq!(t, want);
            assert_eq!(self.bound.pick(&y), t);
            self.bound.audit(&self.h);
        }
        team::set(false);
    }
}
fn tiny(path: &Path, out: &Path, full: bool, probe: bool, book: &mut Ledger) {
    let start = Instant::now();
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let mut cases = suite(&v);
    assert_eq!(cases.len(), 44);
    for (i, s) in [
        "The little dog and the cat went to",
        "My friend and I had a big red ball",
        "One day the sun went down and",
        "A little girl was very happy with her",
        "The man and the boy went to the river",
        "It was a cold morning and my dog",
        "In the house there was a big",
        "One night the little boy went to the water",
    ]
    .into_iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        cases.push(Case {
            label: format!("new{i}"),
            set: "new",
            p,
            limit: 112,
        });
    }
    assert_eq!(cases.len(), 52);
    for (i, s) in [
        "A little fish went under the boat",
        "The old man sat by the river",
        "The blue bird was in the tree",
        "One night the wind was cold",
        "A dog found a little red ball",
        "The black cat sat at the door",
        "My father and I went to the beach",
        "The little boy saw a white bird",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(!cases.iter().any(|c| c.p == p));
        cases.push(Case {
            p,
            label: format!("hold{i}"),
            set: "hold",
            limit: 96,
        });
    }
    if !full {
        cases = cases
            .into_iter()
            .enumerate()
            .filter(|(i, _)| {
                matches!(
                    i,
                    0 | 1 | 2 | 7 | 12 | 20 | 28 | 35 | 36 | 39 | 44 | 47 | 52..=59
                )
            })
            .map(|(_, c)| c)
            .collect();
    }
    let d = Fused::new(&m);
    let mut panels = Fused::new(&m);
    panels.pack_panels();
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    team::set(true);
    let rank = calibration(&d, &mut h, &v, &cases);
    let mut hot = rank[..1024].to_vec();
    hot.sort_unstable();
    let ids = Short::new(&head, &h, &hot);
    let table = model::Table::new(&d, ids.tokens());
    let first = model::First::new(&panels, ids.tokens());
    team::set(false);
    let bound = head::Envelope::new(&head, &h, &rank);
    let mut lab = Lab {
        d,
        panels,
        first,
        table,
        h,
        bound,
    };
    let mut s = model::Stripes::new();
    println!(
        "Tiny | {:.2}s setup | {} starts | 884736 B extra striped keys",
        start.elapsed().as_secs_f64(),
        cases.len()
    );
    let warm = Case {
        label: "warm".into(),
        p: words(&v, CAL[0]),
        set: "warm",
        limit: 24,
    };
    for a in 0..MODES.len() {
        lab.decode(&warm, a, &mut s);
    }
    let mut bench = Trial::new("tiny", &MODES, &[0, 0, 2, 2, 2, 2, 0]);
    let mut audit = 0;
    for (idx, c) in cases.iter().enumerate() {
        assert!(c.limit + c.p.len() <= 128);
        let replies = bench.play(c, idx, book, |a| lab.decode(c, a, &mut s));
        if idx < 3 {
            let f = match idx {
                0 => include_str!("../tt04/baseline/story.ids"),
                1 => include_str!("../tt04/baseline/forest.ids"),
                _ => include_str!("../tt04/baseline/boy.ids"),
            };
            let gold: Vec<usize> = f
                .trim()
                .trim_matches(&['[', ']'][..])
                .split(',')
                .take(32)
                .map(|v| v.trim().parse().unwrap())
                .collect();
            assert_eq!(&replies[0].ids[..32], gold);
        }
        if matches!(c.label.as_str(), "boy" | "new0" | "hold0") {
            for a in [1, 3, 4, 5, 6] {
                lab.check(c, a, &replies[a].ids, &mut s);
                audit += replies[a].ids.len();
            }
        }
    }
    bench.show();
    println!(
        "Tiny | {} state + new KV + full head audits, 3 frozen prefixes",
        audit
    );
    if probe {
        let query = |p: &[usize]| {
            let mut k = prefix(&lab.d, p);
            let x = lab.d.step(*p.last().unwrap(), &mut k);
            Head::query(&x)
        };
        team::set(true);
        let train: Vec<_> = CAL.iter().take(8).map(|s| query(&words(&v, s))).collect();
        let test: Vec<_> = cases
            .iter()
            .filter(|c| c.set == "hold")
            .map(|c| query(&c.p))
            .collect();
        team::set(false);
        field::screen("tiny", out, head.field_rows(), train, test);
    }
}
fn main() {
    let a: Vec<_> = env::args().collect();
    assert_eq!(a.len(), 5);
    let out = Path::new(&a[3]);
    let mut book = Ledger::new();
    vision::verify();
    model::check_digits();
    let probe = a[4] != "speed";
    if a[4] != "smol" {
        tiny(Path::new(&a[1]), out, a[4] == "full", probe, &mut book);
    }
    if !a[2].is_empty() && a[4] != "tiny" {
        smol::test(Path::new(&a[2]), out, probe, &mut book);
    }
    book.save(out);
}
