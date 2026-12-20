use super::*;
use std::{
    collections::{BTreeMap, HashMap},
    hint::black_box,
    time::Duration,
};

const STRESS: [&str; 7] = [
    "unseen2",
    "novel4",
    "prior-new0",
    "unseen3",
    "prior-extra1",
    "prior-final6",
    "fresh4",
];
const VOC: usize = 32000;
const FEATURES: usize = 12;
#[path = "residual.rs"]
mod residual;
const MASK: u64 = (1 << 60) - 1;
const HEADER:&str="id\tfamily\twidth\tmin_support\tweight\trepair\tdecisions\thits\tcovered\tmatches\tprompts\ttok_s\tdense_tok_s\tteam_tok_s\tx_dense\tx_team\tstep_us\tchecks\treplayed\tfirst_error\tgate";
#[derive(Clone, Default)]
struct Carry {
    suffix: u64,
    subject: usize,
    recent: usize,
    pos: usize,
    phase: [u32; 2],
    wave: [i32; 2],
    model_wave: [i32; 2],
}
impl Carry {
    #[inline]
    fn push(&mut self, t: usize, anchors: &[bool], drives: &[[i32; 2]]) {
        self.suffix = ((self.suffix << 15) | t as u64) & MASK;
        if anchors[t] {
            if self.subject == 0 {
                self.subject = t;
            }
            self.recent = t;
        }
        self.pos += 1;
        let v = (t as u32).wrapping_mul(0x9e3779b9);
        self.phase[0] = self.phase[0].wrapping_add(v);
        self.phase[1] = self.phase[1].wrapping_sub(v.rotate_left(11));
        let a = (v >> 24) as i32 - 128;
        let b = ((v >> 16) & 255) as i32 - 128;
        self.wave[0] = (self.wave[0] * 3) / 4 + a;
        self.wave[1] = (self.wave[1] * 15) / 16 + b;
        self.model_wave[0] = self.model_wave[0] * 3 / 4 + drives[t][0];
        self.model_wave[1] = self.model_wave[1] * 15 / 16 + drives[t][1];
    }
    #[inline]
    fn vector(&self, drives: &[[i32; 2]]) -> residual::Vector {
        let d = drives[(self.suffix & 32767) as usize];
        [
            self.model_wave[0] / 4,
            self.model_wave[1] / 12,
            self.wave[0] / 4,
            self.wave[1] / 12,
            (self.phase[0] >> 24) as i32 - 128,
            d[0],
            d[1],
            (self.pos.min(128) as i32 - 64) * 2,
        ]
        .map(|i| i.clamp(-128, 128) as i16)
    }
    fn key(&self, k: usize) -> u64 {
        let t = self.suffix & 32767;
        match k {
            0 => t,
            1 => self.suffix & ((1 << 30) - 1),
            2 => self.suffix & ((1 << 45) - 1),
            3 => self.suffix,
            4 => t | ((self.subject as u64) << 15),
            5 => t | ((self.recent as u64) << 15),
            6 => t | (((self.wave[0] + 2048).clamp(0, 4095) as u64 / 128) << 15),
            7 => t | (((self.wave[1] + 4096).clamp(0, 8191) as u64 / 512) << 15),
            8 => t | (((self.phase[0].wrapping_sub(self.phase[1]) >> 29) as u64) << 15),
            9 => t | ((self.pos.min(127) as u64 / 8) << 15),
            10 => t | (((self.model_wave[0] + 2048).clamp(0, 4095) as u64 / 128) << 15),
            11 => t | (((self.model_wave[1] + 4096).clamp(0, 8191) as u64 / 512) << 15),
            _ => unreachable!(),
        }
    }
}
#[derive(Default)]
struct Acc {
    n: u32,
    rows: BTreeMap<u16, (u64, u64)>,
}
struct Row {
    n: u32,
    items: Vec<(u16, i32, i32)>,
}
struct Fields {
    maps: [HashMap<u64, Row>; FEATURES],
    anchors: Vec<bool>,
    drives: Vec<[i32; 2]>,
    fallback: Row,
    readout: residual::Readout,
}
impl Fields {
    fn fit(cache: &Path, all: &[Case], v: &[&str], drives: Vec<[i32; 2]>) -> Self {
        let mut anchors = vec![false; VOC];
        for noun in [
            "boy", "girl", "man", "dog", "cat", "bird", "fish", "friend", "mother", "father",
            "tree", "boat",
        ] {
            anchors[words(v, noun)[1]] = true;
        }
        let mut maps: [HashMap<u64, Acc>; FEATURES] = std::array::from_fn(|_| HashMap::new());
        let mut global = Acc::default();
        let s = fs::read_to_string(cache.join("teacher.tsv")).unwrap();
        let mut count = 0;
        let mut examples = Vec::new();
        for line in s.lines() {
            let mut f = line.split('\t');
            let mut prefix: Vec<usize> = f
                .next()
                .unwrap()
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect();
            let mut h = Carry::default();
            for &t in &prefix {
                h.push(t, &anchors, &drives);
            }
            for line in f {
                assert!(
                    all.iter().all(|c| !prefix.starts_with(&c.p)),
                    "teacher overlap"
                );
                let top: Vec<(u16, u64)> = line
                    .split(',')
                    .map(|x| {
                        let (id, gap) = x.split_once(':').unwrap_or((x, "0"));
                        (id.parse().unwrap(), gap.parse::<u64>().unwrap())
                    })
                    .collect();
                assert_eq!(top.len(), 16);
                let gold = top[0].0;
                let add = |r: &mut Acc| {
                    r.n += 1;
                    for &(id, gap) in &top {
                        let e = r.rows.entry(id).or_default();
                        e.0 += 8_388_608 / (256 + gap).pow(2);
                        if id == gold {
                            e.1 += 128;
                        }
                    }
                };
                add(&mut global);
                for (k, map) in maps.iter_mut().enumerate() {
                    add(map.entry(h.key(k)).or_default());
                }
                examples.push(residual::Example {
                    key: h.key(0),
                    x: h.vector(&drives),
                    top,
                });
                h.push(gold as usize, &anchors, &drives);
                prefix.push(gold as usize);
                count += 1;
            }
        }
        assert_eq!(count, 32705);
        fn compile(a: Acc) -> Row {
            let soft: u64 = a.rows.values().map(|x| x.0).sum();
            let mut items: Vec<_> = a
                .rows
                .into_iter()
                .map(|(id, (s, g))| {
                    (
                        id,
                        (4096 * s / soft.max(1)) as i32,
                        (4096 * g / (a.n as u64 * 128)) as i32,
                    )
                })
                .collect();
            items.sort_unstable_by_key(|&(id, s, g)| (std::cmp::Reverse(s + g), id));
            items.truncate(64);
            Row { n: a.n, items }
        }
        let maps: [HashMap<u64, Row>; FEATURES] =
            maps.map(|m| m.into_iter().map(|(k, a)| (k, compile(a))).collect());
        let readout = residual::Readout::fit(&examples, |key, id| {
            maps[0]
                .get(&key)
                .and_then(|r| r.items.iter().find(|e| e.0 == id))
                .map_or(4, |e| e.1 + e.2)
        });
        println!(
            "TT24 field fit | {count} teacher decisions | contextual rows {}",
            maps.iter().map(HashMap::len).sum::<usize>()
        );
        Self {
            maps,
            anchors,
            drives,
            fallback: compile(global),
            readout,
        }
    }
    #[inline]
    fn row(&self, h: &Carry, k: usize, min: u32) -> Option<&Row> {
        self.maps[k].get(&h.key(k)).filter(|r| r.n >= min)
    }
}
#[derive(Clone, Copy, Debug)]
struct Config {
    family: u8,
    width: u8,
    min: u8,
    weight: u8,
    repair: u16,
}
impl Config {
    fn id(self) -> String {
        format!(
            "f{}-w{}-n{}-b{}-r{}",
            self.family, self.width, self.min, self.weight, self.repair
        )
    }
    fn name(self) -> &'static str {
        [
            "suffix-route",
            "subject-route",
            "wave-route",
            "suffix-blend",
            "context-blend",
            "phase-blend",
            "wide-residual",
            "all-fields",
            "weight-wave",
            "weight-context",
            "gradient-readout",
            "gradient-wide",
        ][self.family as usize]
    }
    fn order(self) -> &'static [usize] {
        match self.family {
            0 => &[3, 2, 1],
            1 => &[4, 5, 1],
            2 => &[6, 7, 8, 1],
            3 => &[1, 2, 3],
            4 => &[1, 4, 5, 9],
            5 => &[1, 6, 7, 8],
            6 => &[1, 2, 4, 6, 7],
            7 => &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            8 => &[1, 10, 11],
            9 => &[1, 2, 4, 5, 10, 11],
            10 => &[1, 4, 10, 11],
            _ => &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        }
    }
}
struct Scratch {
    score: Vec<i32>,
    touched: Vec<u16>,
}
impl Scratch {
    fn new() -> Self {
        Self {
            score: vec![0; VOC],
            touched: Vec::with_capacity(768),
        }
    }
    fn reset(&mut self) {
        for id in self.touched.drain(..) {
            self.score[id as usize] = 0;
        }
    }
    fn add(&mut self, r: &Row, c: Config, weight: i32) {
        for &(id, s, g) in r.items.iter().take(c.width as usize) {
            let add = (s * (8 - c.weight as i32) + g * c.weight as i32) * weight + 1;
            let v = &mut self.score[id as usize];
            if *v == 0 {
                self.touched.push(id);
            }
            *v += add;
        }
    }
}
#[derive(Default)]
struct Pick {
    token: usize,
    margin: u32,
    covered: bool,
}
fn choose(f: &Fields, h: &Carry, c: Config, s: &mut Scratch, gold: Option<usize>) -> Pick {
    let base = f.row(h, 0, 1).unwrap_or(&f.fallback);
    let mut best = (0i32, usize::MAX);
    let mut second = 0i32;
    let mut covered = false;
    let mut visit = |id: usize, score: i32| {
        if Some(id) == gold {
            covered = true;
        }
        if score > best.0 || (score == best.0 && id < best.1) {
            second = best.0;
            best = (score, id);
        } else {
            second = second.max(score);
        }
    };
    if c.family < 3 {
        let r = c
            .order()
            .iter()
            .find_map(|&k| f.row(h, k, c.min as u32))
            .unwrap_or(base);
        for &(id, a, b) in r.items.iter().take(c.width as usize) {
            visit(
                id as usize,
                a * (8 - c.weight as i32) + b * c.weight as i32 + 1,
            );
        }
    } else {
        s.reset();
        s.add(base, c, 4);
        for &k in c.order() {
            if let Some(r) = f.row(h, k, c.min as u32) {
                let weight = if k == 1 || k == 2 { 4 } else { 2 };
                s.add(r, c, weight);
            }
        }
        let x = h.vector(&f.drives);
        for &id in &s.touched {
            let raw = s.score[id as usize];
            let val = if c.family >= 10 {
                f.readout
                    .correct(id as usize, &x, raw, if c.family == 10 { 2 } else { 4 })
            } else {
                raw
            };
            visit(id as usize, val);
        }
    }
    Pick {
        token: best.1,
        margin: ((best.0 - second) as u64 * 1000 / best.0.max(1) as u64) as u32,
        covered,
    }
}
fn configs(fast: bool) -> Vec<Config> {
    let mut a = vec![];
    for family in 0..12 {
        for width in [4, 16, 32, 64] {
            for min in [2, 4, 8, 16] {
                for weight in [0, 4, 8] {
                    if fast && !([4, 32].contains(&width) && [4].contains(&min) && weight == 4) {
                        continue;
                    }
                    for repair in [0, 50, 200, 1001] {
                        if fast
                            && repair != 0
                            && !(width == 32
                                && [0, 4, 7, 10].contains(&family)
                                && [200, 1001].contains(&repair))
                        {
                            continue;
                        }
                        if !fast
                            && repair != 0
                            && !(width >= 16 && [4, 8].contains(&min) && weight == 4)
                        {
                            continue;
                        }
                        a.push(Config {
                            family,
                            width,
                            min,
                            weight,
                            repair,
                        });
                    }
                }
            }
        }
    }
    a.sort_by_key(|c| (c.repair != 0, c.width, c.family, c.min, c.weight, c.repair));
    a
}
struct Reply {
    ids: Vec<usize>,
    seconds: f64,
    checks: usize,
    replayed: usize,
}
fn original(l: &mut Lab, c: &Case, team_on: bool) -> Reply {
    let start = Instant::now();
    team::set(team_on);
    let mut kv = Cache::new();
    let mut ids = Vec::with_capacity(c.limit);
    let mut t = c.p[0];
    for i in 0..c.p.len() + c.limit - 1 {
        let y = if team_on {
            l.exact(t, &mut kv)
        } else {
            l.dense.step(t, &mut kv)
        };
        if i + 1 < c.p.len() {
            t = c.p[i + 1];
            continue;
        }
        t = if team_on {
            l.bound.pick(&y)
        } else {
            l.h.pick(&y)
        };
        ids.push(t);
        if t == 2 {
            break;
        }
    }
    drop(kv);
    team::set(false);
    Reply {
        ids,
        seconds: start.elapsed().as_secs_f64(),
        checks: 0,
        replayed: 0,
    }
}
fn generate(l: &mut Lab, f: &Fields, c: Config, p: &Case) -> Reply {
    let start = Instant::now();
    let mut h = Carry::default();
    let mut s = Scratch::new();
    let mut prefix = p.p.clone();
    prefix.reserve(p.limit);
    for &t in &prefix {
        h.push(t, &f.anchors, &f.drives);
    }
    let mut kv = None;
    let mut consumed = 0;
    let mut checks = 0;
    for _ in 0..p.limit {
        let pred = choose(f, &h, c, &mut s, None);
        let mut t = pred.token;
        if c.repair > 0 && pred.margin < c.repair as u32 {
            checks += 1;
            let k = kv.get_or_insert_with(Cache::new);
            team::set(true);
            while consumed < prefix.len() {
                let y = l.exact(prefix[consumed], k);
                consumed += 1;
                if consumed == prefix.len() {
                    t = l.bound.pick(&y);
                }
            }
            team::set(false);
        }
        prefix.push(t);
        h.push(t, &f.anchors, &f.drives);
        if t == 2 {
            break;
        }
    }
    let ids = prefix.split_off(p.p.len());
    drop(kv);
    drop(s);
    drop(prefix);
    Reply {
        ids,
        seconds: start.elapsed().as_secs_f64(),
        checks,
        replayed: consumed,
    }
}
struct Ref<'a> {
    p: &'a Case,
    gold: Vec<usize>,
    dense: f64,
    team: f64,
}
fn references<'a>(l: &mut Lab, cases: impl Iterator<Item = &'a Case>) -> Vec<Ref<'a>> {
    cases
        .map(|p| {
            let d = original(l, p, false);
            let t = original(l, p, true);
            assert_eq!(d.ids, t.ids, "TeamDense mismatch {}", p.label);
            Ref {
                p,
                gold: d.ids,
                dense: d.seconds,
                team: t.seconds,
            }
        })
        .collect()
}
fn atomic(p: &Path, s: &str) {
    let t = p.with_extension("tmp");
    fs::write(&t, s).unwrap();
    fs::rename(t, p).unwrap();
}
#[derive(Clone)]
struct ResultRow {
    c: Config,
    rate: f64,
    x: f64,
    hit: usize,
    cover: usize,
    matched: usize,
    n: usize,
}
fn trial(l: &mut Lab, f: &Fields, c: Config, r: &[Ref], out: &Path) -> ResultRow {
    let mut count = 0;
    let mut hit = 0;
    let mut cover = 0;
    let mut s = Scratch::new();
    for a in r {
        let mut h = Carry::default();
        for &t in &a.p.p {
            h.push(t, &f.anchors, &f.drives);
        }
        for &g in &a.gold {
            let p = choose(f, &h, c, &mut s, Some(g));
            hit += usize::from(p.token == g);
            cover += usize::from(p.covered);
            count += 1;
            h.push(g, &f.anchors, &f.drives);
        }
    }
    let repeats = if c.repair == 0 { 24 } else { 2 };
    let mut n = 0;
    let mut secs = 0.;
    let mut checks = 0;
    let mut replayed = 0;
    let mut matched = 0;
    let mut first = 0;
    let mut details = String::from("case\tmatch\tfirst_difference\tgold_ids\tgenerated_ids\n");
    for a in r {
        let mut same = true;
        for rep in 0..repeats {
            let x = generate(l, f, c, a.p);
            n += x.ids.len();
            secs += x.seconds;
            checks += x.checks;
            replayed += x.replayed;
            same &= x.ids == a.gold;
            if rep == 0 {
                let d = if x.ids == a.gold {
                    0
                } else {
                    1 + x
                        .ids
                        .iter()
                        .zip(&a.gold)
                        .take_while(|(v, w)| v == w)
                        .count()
                };
                first += d;
                let _ = writeln!(
                    details,
                    "{}\t{}\t{}\t{:?}\t{:?}",
                    a.p.label,
                    usize::from(x.ids == a.gold),
                    d,
                    a.gold,
                    x.ids
                );
            }
            black_box(x.ids);
        }
        matched += usize::from(same);
    }
    let rate = n as f64 / secs;
    let dense = count as f64 / r.iter().map(|x| x.dense).sum::<f64>();
    let team = count as f64 / r.iter().map(|x| x.team).sum::<f64>();
    let x = rate / dense;
    let gate = if matched == r.len() && x >= 600. {
        "600x"
    } else if matched == r.len() && x >= 88. {
        "88x"
    } else if matched == r.len() && x >= 53. {
        "53x"
    } else {
        "NONE"
    };
    let row=format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\n",c.id(),c.name(),c.width,c.min,c.weight,c.repair,count,hit,cover,matched,r.len(),rate,dense,team,x,rate/team,1e6/rate,checks,replayed,first,gate);
    atomic(&out.join(format!("{}.ids", c.id())), &details);
    atomic(&out.join(format!("{}.tsv", c.id())), &row);
    ResultRow {
        c,
        rate,
        x,
        hit,
        cover,
        matched,
        n: r.len(),
    }
}
pub fn run(
    l: &mut Lab,
    all: &[Case],
    v: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
    seconds: u64,
) {
    let f = Fields::fit(cache, all, v, l.dense.field_drives());
    let test = all
        .iter()
        .filter(|p| STRESS.contains(&p.label.as_str()) || p.set == "dev");
    let r = references(l, test);
    assert_eq!(r.len(), 15);
    let dense = r.iter().map(|r| r.gold.len()).sum::<usize>() as f64
        / r.iter().map(|r| r.dense).sum::<f64>();
    println!(
        "Dense {:.1} tok/s | budgets 53x {:.3}us | 88x {:.3}us | 600x {:.3}us",
        dense,
        1e6 / dense / 53.,
        1e6 / dense / 88.,
        1e6 / dense / 600.
    );
    let dir = out.join("results");
    fs::create_dir_all(&dir).unwrap();
    atomic(&out.join("header.tsv"), &format!("{HEADER}\n"));
    let start = Instant::now();
    let mut plan = configs(mode != "exhaustive");
    if mode == "validate" {
        let id = fs::read_to_string(out.join("winner"))
            .expect("No stress-qualified winner; cannot validate");
        let c = configs(false)
            .into_iter()
            .find(|c| c.id() == id.trim())
            .unwrap();
        let refs = references(l, all.iter());
        let val = out.join("validation");
        fs::create_dir_all(&val).unwrap();
        let m = trial(l, &f, c, &refs, &val);
        println!(
            "Full suite {} | {}/{} | {:.1}x Dense | {:.0} tok/s",
            c.id(),
            m.matched,
            m.n,
            m.x,
            m.rate
        );
        return;
    }
    if mode == "smoke" {
        plan.truncate(8);
    }
    println!(
        "{} configurations | autonomous generation plus separate reference-history audit",
        plan.len()
    );
    let mut completed = 0;
    let mut best_hit = 0;
    for c in plan {
        if start.elapsed() > Duration::from_secs(seconds) {
            break;
        }
        if dir.join(format!("{}.tsv", c.id())).exists() {
            continue;
        }
        let m = trial(l, &f, c, &r, &dir);
        completed += 1;
        if m.hit > best_hit || completed <= 8 || completed % 25 == 0 || m.matched == m.n {
            best_hit = best_hit.max(m.hit);
            println!(
                "{} {} | {:.0} tok/s {:.1}x | draft hits {} cover {} | {}/{} replies",
                c.id(),
                c.name(),
                m.rate,
                m.x,
                m.hit,
                m.cover,
                m.matched,
                m.n
            );
        }
    }
    let mut eligible: Vec<(f64, String)> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension()?.to_str()? != "tsv" {
                return None;
            }
            let s = fs::read_to_string(p).ok()?;
            let a: Vec<_> = s.trim_end().split('\t').collect();
            if a.len() == 21 && a[20] != "NONE" {
                Some((a[14].parse().ok()?, a[0].into()))
            } else {
                None
            }
        })
        .collect();
    eligible.sort_by(|a, b| b.0.total_cmp(&a.0));
    if let Some((x, id)) = eligible.first() {
        if !out.join("winner").exists() {
            atomic(&out.join("winner"), &format!("{id}\n"));
        }
        println!("Stress gate passed {id} {x:.2}x | frozen winner available for full validation");
    } else {
        println!("No 53x / 88x / 600x exact stress gate met.");
    }
    println!(
        "New trials {completed} | search {:.1}s",
        start.elapsed().as_secs_f64()
    );
}
