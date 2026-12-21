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
    include!("../tt23/operator.rs");
    include!("../tt23/forward.rs");
    include!("../tt22/pairs.rs");
    include!("../tt18/relay/cache.rs");
    include!("../tt20/field/address.rs");
    include!("../tt19/verify/pair.rs");
    include!("../tt24/weights.rs");
    include!("../tt33/body.rs");
    include!("encoder.rs");
    include!("action.rs");
    include!("step.rs");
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
mod branch {
    include!("../tt20d/strict/teacher.rs");
    include!("../tt21/cached.rs");
}
#[path = "../tt21/context.rs"]
mod context;
mod engine {
    include!("../tt24/engine.rs");
    include!("trial.rs");
}
fn main() {
    let a: Vec<_> = env::args().collect();
    assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    let init = Instant::now();
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let v = model::vocab(&raw);
    let cache = Path::new(&a[3]);
    let mut all: Vec<Case> = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|line| {
            let c: Vec<_> = line.split('\t').collect();
            Case {
                label: c[1].into(),
                p: c[3].split(',').map(|x| x.parse().unwrap()).collect(),
                limit: c[2].parse().unwrap(),
                set: if c[0] == "7" { "dev" } else { "old" },
            }
        })
        .collect();
    assert_eq!(all.len(), 152);
    for (i, s) in [
        "One day a little dog saw my red boat",
        "The girl and a small bird went to the water",
        "My father found a black cat by the river",
        "A little boy sat with his friend under a tree",
        "The old man saw the red ball on the boat",
        "One morning my friend found a white fish",
        "A big dog went to the house with a girl",
        "The little bird saw a green tree by the door",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt24-new-{i}"),
            p,
            limit: 64,
            set: "blind",
        });
    }
    for (i, s) in [
        "A white fish saw the little boy",
        "The green tree was by my house",
        "My red boat went to the water",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt32-fresh-{i}"),
            p,
            limit: 32,
            set: "tt32-fresh",
        });
    }
    for (i, s) in [
        "My friend saw a white bird by the green tree",
        "The little dog sat by the boat with a boy",
        "A black cat went to the river with my father",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt33-new-{i}"),
            p,
            limit: 64,
            set: "tt33",
        });
    }
    for (i, s) in [
        "My little cat saw a green bird by the river",
        "One day the boy found a white boat under a tree",
        "A red fish went to the water with my friend",
    ]
    .iter()
    .enumerate()
    {
        let p = words(&v, s);
        assert!(all.iter().all(|c| c.p != p));
        all.push(Case {
            label: format!("tt34-new-{i}"),
            p,
            limit: 64,
            set: "tt34",
        });
    }
    train::reject_overlap(&all, &v);
    vision::verify();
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
    engine::direct(&mut lab, &head, &all, Path::new(&a[2]), &a[4], init);
}
