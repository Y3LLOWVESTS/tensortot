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
    include!("kernels.rs");
    include!("lookup.rs");
}
mod head {
    include!("../tt04/baseline/projection.rs");
    include!("../tt04/src/packed.rs");
    include!("../tt04/src/joint.rs");
    include!("short.rs");
}
include!("../tt04/src/shared.rs");
use head::{Head, Packed, Short};
use model::{Cache, Fused, State};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
mod bridge;
mod confirm;
mod draft;
const N: usize = 32;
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
#[derive(Default)]
struct Output {
    ids: Vec<usize>,
    accepted: usize,
    drafted: usize,
    rounds: usize,
    eos: bool,
}
const DIRECT: usize = 11;
const FINE: usize = 10;
const GUARD: usize = 7;
const LOOKUP: usize = 8;
const FLASH: usize = 9;
const FIELD: usize = 12;
const SCOUT_VERIFY: usize = 13;
const FLASH_VERIFY: usize = 14;
const ARMS: [&str; 15] = [
    "dense",
    "tile",
    "q8",
    "residual",
    "short",
    "q8short",
    "scout",
    "guard",
    "lookup",
    "flash",
    "fine",
    "suffix",
    "field",
    "scoutVerify",
    "flashVerify",
];
struct Lab<'a> {
    d: Fused<'a>,
    scout: Fused<'a>,
    panels: Fused<'a>,
    head: Packed,
    short: Short,
    table: model::Table,
    retries: usize,
    bank: draft::Bank,
    scratch: Vec<f32>,
}
impl Lab<'_> {
    fn predict(&mut self, arm: usize, t: usize, kv: &mut Cache) -> (usize, State) {
        let x = match arm {
            1 => self.d.step_mode::<1>(t, kv),
            2 | 5 => self.panels.step_mode::<3>(t, kv),
            FINE => self.panels.step_mode::<5>(t, kv),
            3 | GUARD => self.panels.step_mode::<4>(t, kv),
            6 => self.bank.bridge.apply(&self.scout.step_mode::<3>(t, kv)),
            LOOKUP => self.d.cached::<false>(t, kv, &self.table),
            FLASH => self
                .bank
                .early
                .apply(&self.d.cached::<true>(t, kv, &self.table)),
            _ => self.d.step(t, kv),
        };
        let id = match arm {
            0 => self.head.pick(&x),
            4 | 5 | 6 | FLASH => self.short.pick(&x),
            _ => self.head.quick(&x),
        };
        if arm == GUARD && self.head.close() {
            self.retries += 1;
            kv.rewind(kv.position() - 1);
            let y = self.d.step(t, kv);
            return (self.head.quick(&y), y);
        }
        (id, x)
    }
    fn generate(
        &mut self,
        arm: usize,
        p: &[usize],
        mut kv: Cache,
        mut fast: Option<Cache>,
    ) -> (Output, u128) {
        let start = Instant::now();
        let mut o = Output {
            ids: Vec::with_capacity(N),
            ..Output::default()
        };
        let mut t = *p.last().unwrap();
        if arm < DIRECT {
            for _ in 0..N {
                t = self.predict(arm, t, &mut kv).0;
                if t == 2 {
                    o.eos = true;
                    break;
                }
                o.ids.push(t);
            }
        } else {
            let mut prior = None;
            let mut history = p.to_vec();
            while o.ids.len() < N {
                let remaining = N - o.ids.len() - 1;
                let guesses = if let Some(ref mut f) = fast {
                    let mut g = vec![];
                    let mut pending = t;
                    for _ in 0..remaining.min(3) {
                        pending = self
                            .predict(if arm == SCOUT_VERIFY { 6 } else { FLASH }, pending, f)
                            .0;
                        g.push(pending);
                    }
                    g
                } else {
                    self.bank
                        .propose(&history, prior.as_ref(), arm == FIELD, remaining)
                };

                if guesses.is_empty() {
                    let x = self.d.step(t, &mut kv);
                    t = self.head.quick(&x);
                    if t == 2 {
                        o.eos = true;
                        break;
                    }
                    prior = Some(x);
                    o.ids.push(t);
                    history.push(t);
                    continue;
                }
                o.drafted += guesses.len();
                o.rounds += 1;
                let mut seq = vec![t];
                seq.extend_from_slice(&guesses);
                let states = self.d.verify_batch(&seq, &mut kv);
                let mut ids = [0; 8];
                self.head
                    .joint(&states, &mut self.scratch, &mut ids[..seq.len()], false);
                for j in 0..seq.len() {
                    t = ids[j];
                    if t == 2 {
                        o.eos = true;
                        break;
                    }
                    prior = Some(states[j]);
                    o.ids.push(t);
                    history.push(t);
                    if guesses.get(j) != Some(&t) {
                        break;
                    }
                    o.accepted += 1;
                }
                if o.eos {
                    break;
                }
                kv.rewind(history.len() - 1);
                if let Some(ref mut f) = fast {
                    let consumed = history.len() - 1;
                    if consumed > f.position() {
                        // All guesses matched. Consume the last guess before using the bonus ID.
                        let last = *guesses.last().unwrap();
                        if arm == SCOUT_VERIFY {
                            self.scout.step_mode::<3>(last, f);
                        } else {
                            self.d.cached::<true>(last, f, &self.table);
                        }
                    }
                    f.rewind(consumed);
                }
            }
        }
        (o, start.elapsed().as_nanos())
    }
}
fn reference(d: &Fused, h: &mut Packed, p: &[usize]) -> (Vec<usize>, Vec<State>, [u128; 2]) {
    let mut kv = prefix(d, p);
    let mut t = *p.last().unwrap();
    let (mut ids, mut states, mut time) = (vec![], vec![], [0u128; 2]);
    for _ in 0..N {
        let begin = Instant::now();
        let x = d.step(t, &mut kv);
        time[0] += begin.elapsed().as_nanos();
        let begin = Instant::now();
        t = h.pick(&x);
        time[1] += begin.elapsed().as_nanos();
        if t == 2 {
            break;
        }
        ids.push(t);
        states.push(x);
    }
    (ids, states, time)
}
fn verify_anchor(name: &str, ids: &[usize]) {
    let raw = fs::read_to_string(format!("native/tt04/baseline/{name}.ids")).unwrap();
    let expected: Vec<usize> = raw
        .trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(|v| v.trim().parse().unwrap())
        .collect();
    assert_eq!(ids, &expected[..N]);
}
fn audit(
    lab: &mut Lab,
    p: &[usize],
    gold: &[usize],
    states: &[State],
    log: &mut String,
    name: &str,
) -> [usize; DIRECT] {
    let mut matches = [0; DIRECT];

    for arm in 0..DIRECT {
        let mut refkv = if arm == 1 || arm == LOOKUP {
            Some(prefix(&lab.d, p))
        } else {
            None
        };
        let mut kv = prefix(&lab.d, p);
        let (mut err, mut base) = (0f64, 0f64);
        for (j, &target) in gold.iter().enumerate() {
            let t = if j == 0 {
                *p.last().unwrap()
            } else {
                gold[j - 1]
            };
            let (id, x) = lab.predict(arm, t, &mut kv);
            if arm <= 1 || arm == LOOKUP {
                assert_eq!(id, target);
                assert_eq!(x.map(f32::to_bits), states[j].map(f32::to_bits));
                if let Some(ref mut cache) = refkv {
                    lab.d.step(t, cache);
                    Fused::compare_cache(cache, &kv);
                }
            }
            if arm == 4 {
                lab.head.pick(&x);
                for (&i, &score) in lab.bank.hot.iter().zip(&lab.short.logits) {
                    assert_eq!(score.to_bits(), lab.head.scores[i].to_bits());
                }
            }
            for (&a, &b) in x.iter().zip(&states[j]) {
                assert!(a.is_finite());
                err += (a as f64 - b as f64).powi(2);
                base += (b as f64).powi(2);
            }
            matches[arm] += usize::from(id == target);
        }
        writeln!(
            log,
            "{name}\t{}\t{}\t{}\t{:.9}",
            ARMS[arm],
            gold.len(),
            matches[arm],
            (err / base).sqrt()
        )
        .unwrap();
    }
    matches
}
#[derive(Clone, Default)]
struct Stats {
    tokens: u128,
    ns: u128,
    exact: usize,
    hits: usize,
    accepted: usize,
    proposed: usize,
    paired: Vec<f64>,
    blanks: usize,
    loops: usize,
}
impl Stats {
    fn speed(&self) -> f64 {
        self.tokens as f64 * 1e9 / self.ns as f64
    }
}
fn render(ids: &[usize], v: &[&str]) -> String {
    ids.iter()
        .map(|&i| v[i])
        .collect::<String>()
        .replace('▁', " ")
        .replace("<0x0A>", "\n")
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[2]);
    let model = gguf::Model::open(Path::new(&args[1])).unwrap();
    let data = fs::read(&args[1]).unwrap();
    let v = model::vocab(&data);
    let tests = prompts(&v);
    vision::verify();
    model::check_digits();
    let d = Fused::new(&model);
    let full = Head::new(model.get("output.weight").unwrap().data(&model));
    let mut h = Packed::from_head(&full);
    let setup = Instant::now();
    let mut panels = Fused::new(&model);
    let bytes = panels.pack_panels();
    let pack_ms = setup.elapsed().as_secs_f64() * 1000.;
    let fit = Instant::now();
    let mut scout = Fused::new(&model);
    scout.keep_first();
    scout.pack_panels();
    let bank = draft::Bank::fit(&d, &scout, &mut h, &v, &tests);
    let short = Short::new(&full, &h, &bank.hot);
    let table = model::Table::new(&d, short.tokens());
    println!("Q4 panel roundtrip PASS | {bytes} B | setup {pack_ms:.1} ms | calibration {} decisions in {:.2}s",bank.count,fit.elapsed().as_secs_f64());
    let scratch = vec![0.; 4 * h.scores.len()];
    let mut lab = Lab {
        scout,
        d,
        panels,
        head: h,
        bank,
        short,
        table,
        retries: 0,
        scratch,
    };
    let mut log=String::from("set\tprompt\tarm\trep\torder\ttokens\tns\taccepted\tproposed\trounds\tfirst_difference\teos\tdense_retries\n");
    let mut audit_log = String::from("prompt\tarm\tpositions\tequal\trelative_l2\n");
    let mut examples = String::new();
    for (set, group) in ["TT05", "new"].into_iter().zip(tests.chunks_exact(6)) {
        let mut stats = vec![Stats::default(); ARMS.len()];
        let mut times = [0u128; 2];
        let mut n = 0;
        for (c, (name, p)) in group.iter().enumerate() {
            let (gold, states, time) = reference(&lab.d, &mut lab.head, p);
            assert!(!gold.is_empty());
            if set == "TT05" && c < 3 {
                verify_anchor(name, &gold);
            }
            n += gold.len();
            times[0] += time[0];
            times[1] += time[1];
            let counts = audit(&mut lab, p, &gold, &states, &mut audit_log, name);
            for (s, m) in stats.iter_mut().zip(counts) {
                s.hits += m;
            }
            writeln!(examples, "## {name} | {}", render(&p[1..], &v)).unwrap();
            let mut first = vec![vec![]; ARMS.len()];
            for rep in 0..3 {
                let mut rates = vec![0.; ARMS.len()];
                for order in 0..ARMS.len() {
                    let i = (order + rep * 5 + c * 2) % ARMS.len();
                    let a = ARMS[i];
                    let kv = prefix(&lab.d, p);
                    let fast = (i == SCOUT_VERIFY || i == FLASH_VERIFY).then(|| prefix(&lab.d, p));
                    lab.retries = 0;
                    let (o, ns) = lab.generate(i, p, kv, fast);
                    let ids = o.ids;
                    if i <= 1 || i == LOOKUP || i >= DIRECT {
                        assert_eq!(ids, gold, "{name} {a}");
                    }
                    assert_eq!(o.eos, ids.len() < N);
                    let s = &mut stats[i];
                    if rep == 0 {
                        s.exact += usize::from(ids == gold);
                        let text = render(&ids, &v);
                        s.blanks += usize::from(text.trim().is_empty());
                        s.loops += usize::from(
                            (3..=12).any(|k| ids.windows(2 * k).any(|w| w[..k] == w[k..])),
                        );
                        writeln!(examples, "{a} {ids:?}\n{text}\n").unwrap();
                        first[i] = ids.clone();
                    } else {
                        assert_eq!(ids, first[i]);
                    }
                    let diff = (0..gold.len().max(ids.len()))
                        .find(|&j| gold.get(j) != ids.get(j))
                        .map_or(0, |j| j + 1);
                    writeln!(
                        log,
                        "{set}\t{name}\t{a}\t{rep}\t{order}\t{}\t{ns}\t{}\t{}\t{}\t{diff}\t{}\t{}",
                        ids.len(),
                        o.accepted,
                        o.drafted,
                        o.rounds,
                        o.eos,
                        lab.retries
                    )
                    .unwrap();
                    s.ns += ns;
                    s.tokens += ids.len() as u128;
                    s.accepted += o.accepted;
                    s.proposed += o.drafted;
                    rates[i] = ids.len() as f64 / ns as f64;
                }
                for (i, s) in stats.iter_mut().enumerate() {
                    s.paired.push(rates[i] / rates[0]);
                }
            }
        }
        let dense = stats[0].speed();
        println!(
            "{set} | dense profile body {:.1} head {:.1} us/decision | 5x {:.0} 13x {:.0} tok/s",
            times[0] as f64 / n as f64 / 1e3,
            times[1] as f64 / n as f64 / 1e3,
            5. * dense,
            13. * dense
        );
        println!("mode         tok/s  ratio  median   IDs or accepted   replies blank loop");
        for (i, s) in stats.iter_mut().enumerate() {
            s.paired.sort_by(f64::total_cmp);
            let metric = if i >= DIRECT {
                format!("draft {}/{}", s.accepted, s.proposed)
            } else {
                format!("{}/{n}", s.hits)
            };
            println!(
                "{:10} {:7.1} {:.3}x {:.3}x   {:17} {}/6     {}     {}",
                ARMS[i],
                s.speed(),
                s.speed() / dense,
                (s.paired[8] + s.paired[9]) * 0.5,
                metric,
                s.exact,
                s.blanks,
                s.loops
            );
        }
    }
    for (name, s) in [
        ("audit.tsv", audit_log),
        ("decode.tsv", log),
        ("outputs.txt", examples),
    ] {
        fs::write(out.join(name), s).unwrap();
    }
    confirm::run(&mut lab, &v, out);
    println!("TT06 ID checks PASS | dense, tile, lookup and verified paths | all other modes approximate");
}
