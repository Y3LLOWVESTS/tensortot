#![allow(dead_code)]
#[path = "../../../src/blocks.rs"]
mod blocks;
#[path = "../../../src/gguf.rs"]
mod gguf;
#[path = "../../../src/vision.rs"]
mod vision;
mod model {
    include!("../../tt04/baseline/model.rs");
    include!("../../tt04/src/fused.rs");
    include!("../../tt04/src/panel.rs");
    include!("../../tt06/kernels.rs");
    include!("../../tt06/lookup.rs");
    include!("../../tt07/body.rs");
    include!("../../tt09/attention.rs");
    include!("../../tt10/fast.rs");
    include!("../../tt11/verify/twin.rs");
    include!("../../tt11/fold/attention.rs");
    include!("../body/dual.rs");
    include!("fence.rs");
}
mod head {
    include!("../../tt04/baseline/projection.rs");
    include!("../../tt04/src/packed.rs");
    include!("../../tt04/src/joint.rs");
    include!("../../tt06/short.rs");
    include!("../../tt07/cert.rs");
    include!("../../tt08/bound.rs");
    include!("../head/bands.rs");
    pub fn codes(s: &State) -> [i8; 288] {
        let mut out = [0; 288];
        for (v, x) in out.chunks_exact_mut(32).zip(s.chunks_exact(32)) {
            v.copy_from_slice(&Input::make(x).q);
        }
        out
    }
}
mod standard {
    include!("../../tt04/src/shared.rs");
    pub const FIXTURES: [(&str, &[usize]); 3] = CASES;
    pub fn run<F: Fn(usize, &mut [f32]) + Sync>(out: &mut [f32], f: F) {
        split(out, f)
    }
}
#[path = "../../tt07/team.rs"]
mod team;
use head::{Head, Packed};
use model::{Cache, Fused, State};
use std::{env, fmt::Write as _, fs, path::Path};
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
fn prefix(d: &Fused, p: &[usize]) -> Cache {
    let mut kv = Cache::new();
    for &id in &p[..p.len() - 1] {
        d.step(id, &mut kv);
    }
    kv
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[2]);
    let path = Path::new(&args[1]);
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let d = Fused::new(&m);
    let mut p = Fused::new(&m);
    p.pack_panels();
    let first = model::First::new(&p, &[]);
    let tiles = model::Stripes::new();
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    let mut cases: Vec<_> = include_str!("starts.tsv")
        .lines()
        .map(|line| {
            let a: Vec<_> = line.split('\t').collect();
            let ids = a[3]
                .split(',')
                .map(|t| t.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            (
                a[0].to_owned(),
                a[1].to_owned(),
                a[2].parse::<usize>().unwrap(),
                ids,
            )
        })
        .collect();
    for (i, text) in [
        "The man and the dog went to the house",
        "A little green bird found a red ball",
        "The white cat was in a boat with a fish",
        "My father saw a boy under the tree",
        "One day a happy girl saw the beach",
        "It was a cold night by the river",
        "The little dog and my friend went to the door",
        "One morning the small bird went to the water",
    ]
    .iter()
    .enumerate()
    {
        let a = words(&v, text);
        assert!(cases.iter().all(|c| c.3 != a));
        cases.push(("additional".into(), format!("extra{i}"), 96, a));
    }
    for (i, text) in [
        "My friend found a white boat by the water",
        "A small fish saw the big green bird",
        "One night the old man and the boy went to the house",
        "The little cat sat with the girl by the door",
        "A cold wind went over the big tree",
        "The black dog went to the house with a red ball",
        "My little friend and I saw a boat",
        "It was time for the boy and the girl",
    ]
    .iter()
    .enumerate()
    {
        let a = words(&v, text);
        assert!(cases.iter().all(|c| c.3 != a));
        cases.push(("holdout".into(), format!("hold{i}"), 96, a));
    }
    let mut rows = String::from("set\tcase\tn\tmixed_match\tpaired_match\tfence_match\tguard_match\tretries\tchanged\tstop\n");
    let mut changes=String::from("case\tstep\tdense\tmixed\tpaired\tfence\tpaired_on_mixed\tmixed_on_paired\tq8_changes\tmax_delta\tdense_gap\tapprox_gap\n");
    let mut ids = String::new();
    let mut total = [0; 4];
    let mut work = 0;
    let mut decisions = 0;
    team::set(true);
    for (group, label, cap, start) in &cases {
        let warm = group == "warm" || group == "extended";
        let mut base = if warm {
            prefix(&d, start)
        } else {
            Cache::new()
        };
        let mut km = base.fork();
        let mut kp = base.fork();
        let mut kf = base.fork();
        let mut checkpoint = [0.; 288];
        let (mut retries, mut changed_ids) = (0, 0);
        if !warm {
            for &t in &start[..start.len() - 1] {
                d.step(t, &mut base);
                p.paired::<true>(t, &mut km, &first, &tiles);
                p.paired::<false>(t, &mut kp, &first, &tiles);
                p.fence::<true>(t, &mut kf, &first, &tiles, &mut checkpoint);
                kp.same_position(&kf, kp.position() - 1);
            }
        }
        let mut t = *start.last().unwrap();
        let mut ok = [true; 4];
        let mut golds = Vec::new();
        for step in 1..=*cap {
            let y = d.step(t, &mut base);
            let ym = p.paired::<true>(t, &mut km, &first, &tiles);
            let yp = p.paired::<false>(t, &mut kp, &first, &tiles);
            let yf = p.fence::<false>(t, &mut kf, &first, &tiles, &mut checkpoint);
            kp.same_position(&kf, kp.position() - 1);
            let gold = h.pick(&y);
            let [a, b, c] = [&ym, &yp, &yf].map(|r| h.pick(r));
            let i = head.row(c);
            let runner = h
                .scores
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, x)| *x)
                .fold(f32::NEG_INFINITY, f32::max);
            let guarded = if h.scores[i] - runner <= 0.1 {
                retries += 1;
                let fixed = p.resume_last(checkpoint);
                let id = h.pick(&fixed);
                assert_eq!(fixed.map(f32::to_bits), yp.map(f32::to_bits));
                changed_ids += usize::from(id != c);
                id
            } else {
                c
            };
            golds.push(gold);
            decisions += 1;
            for (flag, id) in ok.iter_mut().zip([a, b, c, guarded]) {
                *flag &= gold == id;
            }
            if a != gold || b != gold || c != gold {
                let mut u = km.fork();
                u.rewind(u.position() - 1);
                let mut w = kp.fork();
                w.rewind(w.position() - 1);
                let pm = h.pick(&p.paired::<false>(t, &mut u, &first, &tiles));
                let mp = h.pick(&p.paired::<true>(t, &mut w, &first, &tiles));
                let approx = if a != gold { &ym } else { &yf };
                let changed = head::codes(approx)
                    .iter()
                    .zip(head::codes(&yp))
                    .filter(|(x, y)| **x != *y)
                    .count();
                let err = approx
                    .iter()
                    .zip(yp)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                let rival = if a != gold {
                    a
                } else if b != gold {
                    b
                } else {
                    c
                };
                let mut gap = |x: &State| {
                    h.pick(x);
                    h.scores[head.row(gold)] - h.scores[head.row(rival)]
                };
                writeln!(changes,"{label}\t{step}\t{gold}\t{a}\t{b}\t{c}\t{pm}\t{mp}\t{changed}\t{err:.9}\t{:.9}\t{:.9}",gap(&y),gap(approx)).unwrap();
            }
            t = gold;
            if t == 2 {
                break;
            }
        }
        for (x, f) in total.iter_mut().zip(ok) {
            *x += f as usize;
        }
        work += retries;
        let [a, b, c, g] = ok.map(usize::from);
        writeln!(
            rows,
            "{group}\t{label}\t{}\t{a}\t{b}\t{c}\t{g}\t{retries}\t{changed_ids}\t{}",
            golds.len(),
            if t == 2 { "eos" } else { "limit" }
        )
        .unwrap();
        writeln!(ids, "{label}\t{start:?}\t{cap}\t{golds:?}").unwrap();
    }
    team::set(false);
    fs::write(out.join("repair.tsv"), rows).unwrap();
    fs::write(out.join("changes.tsv"), changes).unwrap();
    fs::write(out.join("repair.ids"), ids).unwrap();
    println!("Repair | {decisions} decisions on Dense histories | {} starts | Mixed {} Paired {} Fence {} Guard {} | {work} retries | full head, no speed claim",cases.len(),total[0],total[1],total[2],total[3]);
}
