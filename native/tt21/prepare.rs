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
    include!("../tt10/fast.rs");
    include!("../tt11/verify/twin.rs");
    include!("../tt11/fold/attention.rs");
    include!("../tt12/body/dual.rs");
    include!("../tt15/body/kernel.rs");
    include!("../tt15/body/vector.rs");
    include!("../tt15/body/step.rs");
    include!("../tt18/relay/cache.rs");
    include!("../tt20/field/address.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("../tt06/short.rs");
    include!("../tt07/cert.rs");
    include!("../tt08/bound.rs");
    include!("../tt10/early_head.rs");
    include!("../tt11/distill/direct.rs");
    include!("../tt12/head/bands.rs");
    include!("../tt16/decode/rim.rs");
    include!("../tt20/repair/roster.rs");
    include!("../tt20/repair/seeded.rs");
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
#[path = "../tt10/extended.rs"]
mod extended;
mod train {
    include!("../tt20d/strict/calibrate.rs");
    pub fn reject_overlap(cases: &[Case], v: &[&str]) {
        for t in CAL {
            let p = words(v, t);
            assert!(cases.iter().all(|c| c.p != p), "TT10 calibration overlap");
        }
    }
}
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
#[path = "../tt16/field/fit.rs"]
mod distill;
#[path = "../tt16/field/mod.rs"]
mod field;
mod teacher;
#[cfg(tt21)]
mod branch {
    include!("../tt20d/strict/teacher.rs");
    include!("cached.rs");
}
#[cfg(tt21)]
mod context;
#[cfg(tt21)]
mod field21;
#[cfg(tt21)]
mod screen;
#[cfg(tt21)]
mod topics;
mod fold {
    include!("../tt11/fold/mod.rs");
    include!("../tt12/field/residual.rs");
    include!("../tt16/decode/span.rs");
    pub fn partial(f: &Fold, t: usize, e: &State, a: &State) -> [f32; 256] {
        f.scores(t, e, a)
    }
}
mod compiler {
    include!("../tt16/field/compiler.rs");
    include!("../tt19/draft/pack.rs");
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let out = Path::new(&a[2]);

    vision::verify();
    field::verify();
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let v = model::vocab(&raw);
    let cases = suite(&v);
    let start = Instant::now();
    let mut more = extended::more(&v);
    for c in &mut more {
        c.label = format!("prior-{}", c.label);
    }
    let mut fresh = Vec::new();
    for (i, text) in [
        "The old man and the white dog saw a bird",
        "My little fish was in a green boat",
        "A boy and a girl sat under a tree",
        "One cold morning my father went to the water",
        "The dog went to the door with the cat",
        "A little bird was on the red ball",
        "The girl and my friend saw the boat",
        "One night the man went down to the river",
    ]
    .iter()
    .enumerate()
    {
        fresh.push(Case {
            p: words(&v, text),
            label: format!("unseen{i}"),
            limit: 64,
            set: "unseen",
        });
    }
    let mut confirm = vec![];
    for (i, t) in [
        "The girl saw a bird by the water",
        "My father was in the little red boat",
        "The old dog sat under a big tree",
        "One morning the little boy found a fish",
        "A small black cat saw the white dog",
        "A cold wind went over the water",
        "My friend was happy with the little bird",
        "The man found a green ball in the house",
    ]
    .iter()
    .enumerate()
    {
        confirm.push(Case {
            label: format!("confirm{i}"),
            p: words(&v, t),
            limit: 64,
            set: "confirmation",
        });
    }
    let mut novel = vec![];
    for (i, t) in [
        "One night the white dog found a little fish",
        "A green bird sat by my father",
        "The little girl was happy in the sun",
        "The big black dog went under the boat",
        "One day my friend saw a white ball",
        "My little cat was by the door",
        "The old man had a small green boat",
        "A cold morning at the beach",
    ]
    .iter()
    .enumerate()
    {
        novel.push(Case {
            label: format!("novel{i}"),
            p: words(&v, t),
            limit: 64,
            set: "tt12",
        });
    }
    for (i, t) in [
        "The little white dog saw a green bird",
        "My friend went to the beach with a cat",
        "A small boy found a black ball",
        "One day the fish saw the boat",
        "The girl and the old man sat by the river",
        "My father had a little white boat",
        "One cold night the bird went to the house",
        "The dog and the girl saw a red fish",
    ]
    .iter()
    .enumerate()
    {
        novel.push(Case {
            label: format!("tt13-{i}"),
            p: words(&v, t),
            limit: 96,
            set: "tt13",
        });
    }
    let mut hold: Vec<_> = include_str!("../tt15/profile/additional.tsv")
        .lines()
        .map(|line| {
            let (name, s) = line.split_once(char::from(9)).unwrap();
            Case {
                label: name.into(),
                p: words(&v, s),
                limit: 96,
                set: "tt15",
            }
        })
        .collect();
    for (i, p) in [
        "A white bird and a black dog went to the river",
        "The man had a little house by the beach",
        "A small cat went to the green door",
        "My friend saw the boy with a red boat",
        "The fish was in the water by the tree",
        "One cold night a girl saw a little bird",
        "The old man sat in the small boat",
        "One day the little dog had a white ball",
    ]
    .iter()
    .enumerate()
    {
        hold.push(Case {
            label: format!("relay{i}"),
            p: words(&v, p),
            limit: 96,
            set: "tt17",
        });
    }
    let mut new_cases = Vec::new();
    for (i, s) in [
        "The red boat was by the green tree",
        "One morning the black cat and I went to the beach",
        "A bird sat on the door of the little house",
        "My friend found a white ball under the boat",
        "A cold wind went over the old house",
        "The dog saw a little fish in the river",
        "My father and the girl went to the door",
        "One day a man saw a boy with a green ball",
        "My little bird went under the boat at night",
        "The old dog sat by the red door in the sun",
        "A cold wind went over the beach at night",
        "One day I saw my friend with a big fish",
        "The small girl saw a bird in the house",
        "A man and a boy went to the river with a dog",
    ]
    .iter()
    .enumerate()
    {
        new_cases.push(Case {
            label: format!("tt19-{i}"),
            p: words(&v, s),
            limit: 96,
            set: "tt19",
        });
    }
    let mut blind = Vec::new();
    for (i, text) in [
        "One day by the river the cat and the dog saw a boy",
        "A boy with a green ball sat by the little house",
        "The white bird went to my friend in the boat",
        "My father was happy and I found the little dog",
        "One night I saw a black cat by the water",
        "The little man went under the old tree",
        "A little fish went to the girl in the boat",
        "My father and I found a red ball by the door",
    ]
    .iter()
    .enumerate()
    {
        blind.push(Case {
            label: format!("tt20-{i}"),
            p: words(&v, text),
            limit: 96,
            set: "tt20",
        });
    }
    let mut unseen = Vec::new();
    for (i, p) in [
        "A white cat sat by the water with my friend",
        "My little dog was happy on the green boat",
        "One cold night the man saw a bird at the door",
        "My father and a little boy found a fish",
        "One morning a black dog and a girl went to the river",
        "A boy sat by a green tree with a little red ball",
        "There was a small house by the river under a tree",
        "The old man and I saw a white bird on the boat",
    ]
    .iter()
    .enumerate()
    {
        unseen.push(Case {
            label: format!("second-{i}"),
            p: words(&v, p),
            limit: 96,
            set: "second",
        });
    }
    let mut test = Vec::new();
    for (i, p) in [
        "The little dog and my father went to the river",
        "One morning a small white bird saw a cat",
        "There was a green ball under the boat",
        "The man was happy with a little dog",
        "A girl and a boy went to the house",
        "My friend and I sat under the tree",
        "One night a little fish saw the boat",
        "The big black cat was by the door",
    ]
    .iter()
    .enumerate()
    {
        test.push(Case {
            label: format!("tt21-{i}"),
            p: words(&v, p),
            limit: 48,
            set: "tt21",
        });
    }
    let mut all = Vec::new();
    for c in cases
        .iter()
        .chain(&more)
        .chain(&fresh)
        .chain(&confirm)
        .chain(&novel)
        .chain(&hold)
        .chain(&new_cases)
        .chain(&blind)
        .chain(&unseen)
        .chain(&test)
    {
        assert!(
            !all.iter().any(|o: &Case| o.p == c.p),
            "duplicate {}",
            c.label
        );
        all.push(Case {
            label: c.label.clone(),
            p: c.p.clone(),
            limit: c.limit,
            set: c.set,
        });
    }
    // Minimal pairs used only in the first-decision intervention.
    let mut paired = Vec::new();
    for (i, tail) in [
        "went to the river and saw a bird",
        "sat under the tree with a little dog",
        "went to the river with the red ball",
        "had a little dog and a black cat",
        "went to the house and saw a friend",
        "was happy with a fish in the water",
        "had a red ball and a green boat",
        "saw a white cat by the little house",
    ]
    .iter()
    .enumerate()
    {
        for subject in ["boy", "girl"] {
            let mut p = words(&v, &format!("A little {subject} {tail}"));
            assert_eq!(v[29889], ".");
            p.push(29889);
            assert!(p.len() >= 13 && all.iter().all(|c| c.p != p));
            paired.push(Case {
                label: format!("pair-{i}-{subject}"),
                p,
                limit: 1,
                set: "paired",
            });
        }
    }
    for pair in paired.chunks_exact(2) {
        assert_eq!(&pair[0].p[4..], &pair[1].p[4..]);
        assert_ne!(pair[0].p[3], pair[1].p[3]);
    }
    for (i, tail) in [
        "went to the little house by the river",
        "was happy with the little black dog by the tree",
        "sat by the tree and saw a fish",
        "had a friend with a little red boat",
        "saw a little bird under the green tree",
        "and a little cat went to the river",
        "found a red ball by the old tree",
        "was in a big boat with a friend",
    ]
    .iter()
    .enumerate()
    {
        for subject in ["boy", "girl"] {
            let mut p = words(&v, &format!("One day a {subject} {tail}"));
            p.push(29889);
            assert!(p.len() >= 14 && all.iter().all(|c| c.p != p));
            paired.push(Case {
                label: format!("new-{i}-{subject}"),
                p,
                limit: 1,
                set: "transfer",
            });
        }
    }
    for pair in paired[16..].chunks_exact(2) {
        assert_eq!(&pair[0].p[5..], &pair[1].p[5..]);
        assert_ne!(pair[0].p[4], pair[1].p[4]);
    }
    let count = all.len();
    for c in &paired {
        all.push(Case {
            label: c.label.clone(),
            p: c.p.clone(),
            set: c.set,
            limit: c.limit,
        });
    }
    train::reject_overlap(&all, &v);
    let dense = Fused::new(&m);
    let mut panels = Fused::new(&m);
    panels.pack_panels();
    let mut scout = Fused::new(&m);
    scout.keep_first();
    scout.pack_panels();
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    team::set(true);
    let fit = train::train(&dense, &panels, &scout, &mut h, &head, &v, &all);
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
    fresh.extend(confirm);
    assert_eq!(count, 152);
    let sets: [&[Case]; 9] = [
        &cases, &fresh, &novel, &more, &hold, &new_cases, &blind, &unseen, &test,
    ];
    let mut prompts = String::new();
    for (idx, group) in sets.iter().enumerate() {
        for c in *group {
            writeln!(
                prompts,
                "{idx}\t{}\t{}\t{}",
                c.label,
                c.limit,
                c.p.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .unwrap();
        }
    }
    #[cfg(tt21)]
    if a.len() > 3 {
        let cache = Path::new(&a[3]);
        assert_eq!(
            fs::read_to_string(cache.join("prompts.tsv")).unwrap(),
            prompts
        );
        screen::run(&mut lab, &head, &v, &paired, &all, sets, cache, out, &a[4]);
        return;
    }
    fs::write(out.join("prompts.tsv"), prompts).unwrap();
    teacher::generate(&mut lab, &v, &all, out);
    println!("Prepared in {:.2}s", start.elapsed().as_secs_f64());
}
