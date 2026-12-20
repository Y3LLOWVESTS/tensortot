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
use std::{env, fmt::Write as _, fs, path::Path};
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
    include!("../tt10/train.rs");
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
mod branch {
    include!("../tt20/field/learner.rs");
    include!("diagnose.rs");
}
#[path = "../tt16/field/fit.rs"]
mod distill;
#[path = "../tt16/field/mod.rs"]
mod field;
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
    let lessons = branch::Lessons::collect(&mut lab, &v, &cases);
    let recall = lessons.train(6);
    let more = lessons.train(4);
    branch::diagnose(&lessons, &[more, recall], Path::new(&a[3]), out);
}
