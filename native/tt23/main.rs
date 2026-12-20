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
    include!("../tt22/body.rs");
    include!("operator.rs");
    include!("forward.rs");
    include!("../tt22/pairs.rs");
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
#[path = "../tt22/curvature.rs"]
mod curvature;
#[path = "../tt16/field/fit.rs"]
mod distill;
#[path = "../tt16/field/mod.rs"]
mod field;
#[path = "../tt22/phase.rs"]
mod phase;
#[path = "../tt22/study.rs"]
mod study;
#[path = "../tt22/waves.rs"]
mod waves;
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
mod search;
fn main() {
    let a: Vec<_> = env::args().collect();
    let out = Path::new(&a[2]);

    vision::verify();
    field::verify();
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let v = model::vocab(&raw);
    let cache = Path::new(&a[3]);
    let mut all: Vec<Case> = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|line| {
            let cols: Vec<_> = line.split('\t').collect();
            Case {
                label: cols[1].into(),
                p: cols[3].split(',').map(|x| x.parse().unwrap()).collect(),
                limit: cols[2].parse().unwrap(),
                set: match cols[0] {
                    "7" => "dev",
                    "8" => "test",
                    _ => "other",
                },
            }
        })
        .collect();
    assert_eq!(all.len(), 152);
    phase::check();
    for (i, text) in [
        "The little fish saw a big red",
        "My friend went to the water",
        "A bird sat on my little",
        "The boy had a friend named",
        "The little cat went with the",
        "The big dog and the girl went",
        "My little friend found a small",
        "A girl saw the sun and",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, text);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("wave-{i}"),
            p,
            limit: 48,
            set: "fresh",
        });
    }
    for (i, text) in [
        "My little dog saw the sun",
        "One cold morning the water was",
        "There was a little bird and my",
        "My friend had a cat named",
        "A man and a girl sat on",
        "The bird was very happy and",
        "One day my little fish went",
        "The red sun was hot and the",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, text);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("ridge-{i}"),
            p,
            limit: 64,
            set: "blind",
        });
    }
    for (i, text) in [
        "My little boy saw a bird in the",
        "The girl went with her dog to",
        "One morning the little cat found",
        "There was a fish in the water and",
        "The man and his friend had a little",
        "A little bird saw the big dog and",
        "My friend and the little girl went",
        "The happy boy went to the tree and",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, text);
        assert!(all.iter().all(|c| c.p != p), "TT23 duplicate input");
        all.push(Case {
            label: format!("tt23-hold-{i}"),
            p,
            limit: 64,
            set: "tt23-hold",
        });
    }
    let start = Instant::now();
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
    println!("Setup {:.2}s", start.elapsed().as_secs_f64());
    search::run(
        &mut lab,
        &head,
        &all,
        cache,
        out,
        &a[4],
        a[5].parse().unwrap(),
    );
}
