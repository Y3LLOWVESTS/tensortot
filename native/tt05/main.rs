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
    include!("live.rs");
    include!("../tt04/src/panel.rs");
    include!("../tt04/src/expanded.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
}
include!("../tt04/src/shared.rs");
use head::{Head, Packed};
use model::{Cache, Fused, State};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
mod field;
fn best(s: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..s.len() {
        if s[i] > s[id] {
            id = i
        }
    }
    id
}
fn refs(name: &str) -> Vec<usize> {
    let raw = fs::read_to_string(format!("native/tt04/baseline/{name}.ids")).unwrap();
    let ids: Vec<_> = raw
        .trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(|i| i.trim().parse().unwrap())
        .collect();
    assert_eq!(ids.len(), LIMIT);
    ids
}
#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    method: usize,
    k: usize,
    mask: u8,
}
const fn arm(name: &'static str, method: usize, k: usize, mask: u8) -> Arm {
    Arm {
        name,
        method,
        k,
        mask,
    }
}
const ARMS: [Arm; 11] = [
    arm("dense", 3, 0, 0),
    arm("mapped2", 3, 2, 63),
    arm("mapped0", 3, 0, 63),
    arm("mapped6", 3, 6, 63),
    arm("middle2", 3, 2, 30),
    arm("last2", 3, 2, 32),
    arm("orbit2", 0, 2, 63),
    arm("shuffle2", 1, 2, 63),
    arm("signed2", 2, 2, 63),
    arm("pca2", 4, 2, 63),
    arm("verified4", 3, 2, 63),
];
const VERIFIED: usize = 10;
const N: usize = 32;
fn prefix(d: &Fused, p: &[usize]) -> Cache {
    let mut kv = Cache::new();
    for &t in &p[..p.len() - 1] {
        d.step(t, &mut kv);
    }
    kv
}
fn verified(
    d: &Fused,
    b: &[field::Bank],
    h: &mut Packed,
    kv: &mut Cache,
    draft: &mut Cache,
    p: &[usize],
    buf: &mut [f32],
) -> (Vec<usize>, usize, usize) {
    let mut ids = Vec::with_capacity(N);
    let mut t = *p.last().unwrap();
    let (mut accepted, mut proposed) = (0, 0);
    while ids.len() < N {
        let n = 4.min(N - ids.len());
        let mut seq = [0; 5];
        seq[0] = t;
        for i in 0..n {
            seq[i + 1] = h.pick(&field::step(d, b, ARMS[1], seq[i], draft));
        }
        proposed += n;
        let states = d.verify_batch(&seq[..n], kv);
        let mut truth = [0; 4];
        h.joint(&states, buf, &mut truth[..n], false);
        for j in 0..n {
            t = truth[j];
            if t == 2 {
                return (ids, accepted, proposed);
            }
            ids.push(t);
            if seq[j + 1] != t {
                break;
            }
            accepted += 1;
        }
        let pos = p.len() - 1 + ids.len();
        kv.rewind(pos);
        draft.rewind(pos);
    }
    (ids, accepted, proposed)
}
fn render(ids: &[usize], v: &[&str]) -> String {
    ids.iter()
        .map(|&i| v[i])
        .collect::<String>()
        .replace('▁', " ")
        .replace("<0x0A>", "\n")
}
fn main() {
    let a: Vec<_> = env::args().collect();
    let out = Path::new(&a[2]);
    let m = gguf::Model::open(Path::new(&a[1])).unwrap();
    let raw = fs::read(&a[1]).unwrap();
    let vocab = model::vocab(&raw);
    let head = Head::new(m.get("output.weight").unwrap().data(&m));
    let mut h = Packed::from_head(&head);
    let d = Fused::new(&m);
    vision::verify();
    let started = Instant::now();
    let banks = field::fit(&d, &mut h, &vocab, out);
    println!(
        "Calibration + fits + operator screen {:.2}s",
        started.elapsed().as_secs_f64()
    );
    let mut buf = vec![0.; 4 * h.scores.len()];
    let mut log = String::from(
        "prompt\tarm\trep\toutputs\tdecode_ns\taccepted\tproposed\tfirst_difference_1based\teos\n",
    );
    let mut audit = String::from("prompt\tarm\tcompared\tsame_id\tmax_score_error\n");
    let mut replies = String::new();
    let mut totals = [[0u128; 7]; ARMS.len()];
    let mut flags = [[0usize; 2]; ARMS.len()];
    let mut pairs: Vec<Vec<f64>> = vec![vec![]; ARMS.len()];
    for (c, (name, p)) in field::prompts(&vocab).into_iter().enumerate() {
        let mut kv = prefix(&d, &p);
        let mut t = *p.last().unwrap();
        let mut gold = vec![];
        let mut scores = vec![];
        for _ in 0..N {
            let x = d.step(t, &mut kv);
            t = h.pick(&x);
            if t == 2 {
                break;
            }
            gold.push(t);
            scores.push(h.scores.clone());
        }
        assert!(!gold.is_empty());
        if c < 3 {
            assert_eq!(gold, refs(name)[..N]);
        }
        writeln!(replies, "## {name}  {}\n", render(&p[1..], &vocab)).unwrap();
        for i in 0..VERIFIED {
            let mut kv = prefix(&d, &p);
            let mut hit = 0;
            let mut err = 0f32;
            for j in 0..gold.len() {
                let token = if j == 0 {
                    *p.last().unwrap()
                } else {
                    gold[j - 1]
                };
                let x = field::step(&d, &banks, ARMS[i], token, &mut kv);
                let id = h.pick(&x);
                hit += usize::from(id == gold[j]);
                for (&u, &v) in h.scores.iter().zip(&scores[j]) {
                    assert!(u.is_finite());
                    err = err.max((u - v).abs());
                }
            }
            totals[i][2] += hit as u128;
            totals[i][3] += gold.len() as u128;
            writeln!(
                audit,
                "{name}\t{}\t{}\t{hit}\t{err}",
                ARMS[i].name,
                gold.len()
            )
            .unwrap();
        }
        let mut previous = vec![vec![]; ARMS.len()];
        for rep in 0..3 {
            let mut rates = [0.; ARMS.len()];
            for j in 0..ARMS.len() {
                let i = (j + c * 2 + rep * 4) % ARMS.len();
                let a = ARMS[i];
                let mut kv = prefix(&d, &p);
                let mut draft = if i == VERIFIED {
                    Some(prefix(&d, &p))
                } else {
                    None
                };
                let start = Instant::now();
                let (ids, acc, prop) = if let Some(ref mut draft) = draft {
                    verified(&d, &banks, &mut h, &mut kv, draft, &p, &mut buf)
                } else {
                    let mut ids = Vec::with_capacity(N);
                    let mut t = *p.last().unwrap();
                    for _ in 0..N {
                        t = h.pick(&field::step(&d, &banks, a, t, &mut kv));
                        if t == 2 {
                            break;
                        }
                        ids.push(t);
                    }
                    (ids, 0, 0)
                };
                let ns = start.elapsed().as_nanos();
                if i == 0 || i == VERIFIED {
                    assert_eq!(ids, gold, "{name} {}", a.name);
                }
                if rep == 0 {
                    let shown = render(&ids, &vocab);
                    flags[i][0] += usize::from(shown.trim().is_empty());
                    flags[i][1] += usize::from(ids.windows(8).any(|w| w[..4] == w[4..]));
                    writeln!(replies, "{} {:?}\n{}\n", a.name, ids, render(&ids, &vocab)).unwrap();
                    previous[i] = ids.clone();
                } else {
                    assert_eq!(ids, previous[i]);
                }
                let first = (0..ids.len().max(gold.len()))
                    .find(|&j| ids.get(j) != gold.get(j))
                    .map_or(0, |j| j + 1);
                writeln!(
                    log,
                    "{name}\t{}\t{rep}\t{}\t{ns}\t{acc}\t{prop}\t{first}\t{}",
                    a.name,
                    ids.len(),
                    ids.len() < N
                )
                .unwrap();
                let z = &mut totals[i];
                z[0] += ids.len() as u128;
                z[1] += ns;
                z[4] += u128::from(first == 0 && rep == 0);
                z[5] += acc as u128;
                z[6] += prop as u128;
                rates[i] = ids.len() as f64 / ns as f64;
            }
            for i in 0..ARMS.len() {
                pairs[i].push(rates[i] / rates[0]);
            }
        }
    }
    for (name, s) in [
        ("decode.tsv", log),
        ("audit.tsv", audit),
        ("outputs.txt", replies),
    ] {
        fs::write(out.join(name), s).unwrap();
    }
    let speed = |i: usize| totals[i][0] as f64 * 1e9 / totals[i][1] as f64;
    println!(
        "Mode         tok/s  pooled  median  same-prefix IDs  identical replies   blank  loop"
    );
    for (i, a) in ARMS.iter().enumerate() {
        let z = totals[i];
        pairs[i].sort_by(f64::total_cmp);
        let audit = if i == VERIFIED {
            format!("draft {}/{}", z[5], z[6])
        } else {
            format!("{}/{}", z[2], z[3])
        };
        println!(
            "{:12} {:5.1}  {:.3}x  {:.3}x  {:16} {}/6                 {}      {}",
            a.name,
            speed(i),
            speed(i) / speed(0),
            (pairs[i][8] + pairs[i][9]) / 2.,
            audit,
            z[4],
            flags[i][0],
            flags[i][1]
        );
    }
    println!("Dense and verified4 IDs PASS | all other arms approximate");
}
