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
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("bound.rs");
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
const NAMES: [&str; 4] = ["TeamDense", "BoundDense", "TeamFine", "BoundFine"];
#[derive(Default)]
struct Reply {
    ids: Vec<usize>,
    ns: u128,
    head_ns: u128,
    skip: usize,
    calls: usize,
}
impl Lab<'_> {
    fn body(&self, fine: bool, t: usize, k: &mut Cache) -> State {
        if fine {
            self.panels.run::<0>(t, k, &self.first, 6)
        } else {
            self.d.cached::<false>(t, k, &self.table)
        }
    }
    fn live(&mut self, c: &Case, mode: usize) -> Reply {
        let mut k = prefix(&self.d, &c.p);
        let mut t = *c.p.last().unwrap();
        let mut r = Reply {
            ids: Vec::with_capacity(c.limit),
            ..Reply::default()
        };
        let clock = Instant::now();
        team::set(true);
        for _ in 0..c.limit {
            let x = self.body(mode >= 2, t, &mut k);
            let stamp = Instant::now();
            if mode % 2 == 1 {
                t = self.bound.pick(&x);
                r.skip += head::ROWS - self.bound.scanned;
            } else {
                t = self.h.quick(&x);
            }
            r.head_ns += stamp.elapsed().as_nanos();
            r.calls += 1;
            if t == 2 {
                break;
            }
            r.ids.push(t);
        }
        team::set(false);
        r.ns = clock.elapsed().as_nanos();
        r
    }
    fn audit(&mut self, c: &Case, fine: bool, ids: &[usize]) -> (usize, usize) {
        let mut k = prefix(&self.d, &c.p);
        let mut t = *c.p.last().unwrap();
        let (mut discarded, mut calls) = (0, 0);
        team::set(true);
        for i in 0..c.limit {
            let x = self.body(fine, t, &mut k);
            let full = self.h.quick(&x);
            let guess = self.bound.pick(&x);
            assert_eq!(full, guess, "{} at {i}", c.label);
            self.bound.audit(&self.h);
            discarded += head::ROWS - self.bound.scanned;
            calls += 1;
            if full == 2 {
                assert_eq!(i, ids.len());
                break;
            }
            assert_eq!(full, ids[i]);
            t = full;
        }
        team::set(false);
        (discarded, calls)
    }
}
#[derive(Default)]
struct Stats {
    ns: u128,
    head_ns: u128,
    outputs: usize,
    exact: usize,
    rows: usize,
    calls: usize,
    ratios: Vec<f64>,
}
impl Stats {
    fn rate(&self) -> f64 {
        self.outputs as f64 * 1e9 / self.ns as f64
    }
}
fn report(title: &str, s: &mut [Stats; 4], starts: usize) {
    println!("{title} | {starts} prompts | tok/s | vs paired control | head us/step | rows skipped | dense replies");
    for i in 0..4 {
        let ratio = s[i].rate() / s[i & !1].rate();
        let a = &mut s[i];
        a.ratios.sort_by(f64::total_cmp);
        let m = a.ratios.len() / 2;
        let med = (a.ratios[m - 1] + a.ratios[m]) * 0.5;
        println!(
            "{:11} {:7.1}   {:.3}x (median {:.3}x)   {:6.1}    {:5.1}%     {}/{}",
            NAMES[i],
            a.rate(),
            ratio,
            med,
            a.head_ns as f64 / 1000. / a.calls as f64,
            100. * a.rows as f64 / (head::ROWS * a.calls) as f64,
            a.exact,
            starts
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
    let start = Instant::now();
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
    let begin = Instant::now();
    let bound = head::Envelope::new(&head, &h, &rank);
    println!(
        "Frozen tables | {:.2}s setup including {:.1}ms bound construction",
        start.elapsed().as_secs_f64(),
        begin.elapsed().as_secs_f64() * 1000.
    );
    let mut lab = Lab {
        d,
        panels,
        first,
        table,
        h,
        bound,
    };
    // A calibration start warms each code path. It never contributes timing.
    let warm = Case {
        label: "warm".into(),
        p: words(&v, CAL[0]),
        set: "cal",
        limit: 12,
    };
    for a in 0..4 {
        lab.live(&warm, a);
    }
    let mut log=String::from("set\tprompt\trep\torder\tmode\toutputs\tns\thead_ns\tcalls\trows_skipped\tfirst_difference_vs_dense\n");
    let mut audit = String::from("set\tprompt\tbody\tdecisions\trows_checked\trows_excluded\n");
    let mut legacy: [Stats; 4] = Default::default();
    let mut new: [Stats; 4] = Default::default();
    let mut all: [Stats; 4] = Default::default();
    let (mut total, mut excluded) = (0usize, 0usize);
    for (idx, c) in cases.iter().enumerate() {
        let mut k = prefix(&lab.d, &c.p);
        let mut t = *c.p.last().unwrap();
        let mut gold = Vec::new();
        team::set(true);
        for _ in 0..c.limit {
            t = lab.h.pick(&lab.d.step(t, &mut k));
            if t == 2 {
                break;
            }
            gold.push(t);
        }
        team::set(false);
        assert!(!gold.is_empty());
        if idx < 3 {
            let data = fs::read_to_string(format!("native/tt04/baseline/{}.ids", c.label)).unwrap();
            let expected: Vec<usize> = data
                .trim()
                .trim_matches(['[', ']'])
                .split(',')
                .map(|s| s.trim().parse().unwrap())
                .collect();
            assert_eq!(gold, expected[..c.limit]);
        }
        let mut first: [Vec<usize>; 4] = Default::default();
        for rep in 0..2 {
            let mut trial: [Reply; 4] = Default::default();
            let mut order = [0, 1, 2, 3];
            if idx % 2 == 1 {
                order.rotate_left(2);
            }
            if idx % 4 >= 2 {
                order.swap(0, 1);
                order.swap(2, 3);
            }
            if rep == 1 {
                order.reverse();
            }
            for (pos, mode) in order.into_iter().enumerate() {
                let r = lab.live(c, mode);
                if rep == 0 {
                    first[mode] = r.ids.clone();
                } else {
                    assert_eq!(first[mode], r.ids);
                }
                if mode < 2 {
                    assert_eq!(r.ids, gold, "dense {}", c.label);
                }
                let diff = (0..gold.len().max(r.ids.len()))
                    .find(|&j| gold.get(j) != r.ids.get(j))
                    .map_or(0, |i| i + 1);
                writeln!(
                    log,
                    "{}\t{}\t{rep}\t{pos}\t{}\t{}\t{}\t{}\t{}\t{}\t{diff}",
                    c.set,
                    c.label,
                    NAMES[mode],
                    r.ids.len(),
                    r.ns,
                    r.head_ns,
                    r.calls,
                    r.skip
                )
                .unwrap();
                trial[mode] = r;
            }
            for mode in 0..4 {
                let r = &trial[mode];
                let reference = &trial[mode & !1];
                assert_eq!(reference.ids, r.ids, "paired winner {}", c.label);
                for a in [
                    &mut all[mode],
                    if idx < 44 {
                        &mut legacy[mode]
                    } else {
                        &mut new[mode]
                    },
                ] {
                    a.ns += r.ns;
                    a.head_ns += r.head_ns;
                    a.outputs += r.ids.len();
                    a.calls += r.calls;
                    a.rows += r.skip;
                    if rep == 0 && r.ids == gold {
                        a.exact += 1;
                    }
                    a.ratios.push(reference.ns as f64 / r.ns as f64);
                }
            }
        }
        for i in [0, 2] {
            let (skipped, n) = lab.audit(c, i == 2, &first[i]);
            total += n;
            excluded += skipped;
            writeln!(
                audit,
                "{}\t{}\t{}\t{n}\t{}\t{skipped}",
                c.set,
                c.label,
                NAMES[i],
                head::ROWS * n
            )
            .unwrap();
        }
        if idx == 43 {
            report("TT07 suite", &mut legacy, 44);
        }
    }
    report("New 112-token cap", &mut new, 8);
    report("Combined", &mut all, 52);
    println!("PASS | {total} paired decisions across both bodies | {} row checks | {excluded} omitted rows audited",total*head::ROWS);
    fs::write(out.join("decode.tsv"), log).unwrap();
    fs::write(out.join("audit.tsv"), audit).unwrap();
}
