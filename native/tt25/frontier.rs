// TT25: speed-constrained local search over TT24's actual field models.
const FRONT_HEADER: &str = "id\tparent\tdepth\tdecisions\thits\tcovered\treplies\tprompts\tprefix_hits\ttok_s\tdense_tok_s\tx_dense\taccepted";
#[derive(Clone, Copy, Debug)]
struct Variant {
    c: Config,
    base: u8,
    ctx: u8,
    trust: u8,
    gain: i8,
    extra: u8,
}
impl Variant {
    fn seed(c: Config) -> Self {
        assert_eq!(c.repair, 0);
        Self {
            c,
            base: 4,
            ctx: 2,
            trust: 0,
            gain: 0,
            extra: 0,
        }
    }
    fn id(self) -> String {
        format!(
            "{}-a{}-c{}-t{}-g{}-e{}",
            self.c.id(),
            self.base,
            self.ctx,
            self.trust,
            self.gain,
            self.extra
        )
    }
    fn parse(id: &str) -> Self {
        // signed gain is encoded as g+number or g-number via a separate split.
        let (left, right) = id.split_once("-g").unwrap();
        let (g, e) = right.split_once("-e").unwrap();
        let a: Vec<_> = left.split('-').collect();
        assert_eq!(a.len(), 8);
        let num = |i: usize| a[i][1..].parse::<u8>().unwrap();
        let c = Config {
            family: num(0),
            width: num(1),
            min: num(2),
            weight: num(3),
            repair: num(4) as u16,
        };
        let v = Self {
            c,
            base: num(5),
            ctx: num(6),
            trust: num(7),
            gain: g.parse().unwrap(),
            extra: e.parse().unwrap(),
        };
        assert_eq!(v.id(), id);
        v
    }
    fn original(self) -> bool {
        self.base == 4 && self.ctx == 2 && self.trust == 0 && self.gain == 0 && self.extra == 0
    }
}
fn weighted_add(s: &mut Scratch, r: &Row, v: Variant, w: i32) {
    let weight = match v.trust {
        1 => w * (1 + (r.n >= 8) as i32 + (r.n >= 32) as i32),
        2 => w * (1 + (r.n < 8) as i32),
        3 => w * (1 + (r.n >= 16) as i32),
        _ => w,
    };
    s.add(r, v.c, weight);
}
fn select(f: &Fields, h: &Carry, v: Variant, s: &mut Scratch, gold: Option<usize>) -> Pick {
    if v.original() {
        return choose(f, h, v.c, s, gold);
    }
    let c = v.c;
    let base = f.row(h, 0, 1).unwrap_or(&f.fallback);
    let mut best = (0i32, usize::MAX);
    let mut second = 0;
    let mut covered = false;
    let gain = if c.family == 10 {
        2
    } else if c.family == 11 {
        4
    } else {
        0
    } + v.gain as i32;
    let x = if gain != 0 {
        h.vector(&f.drives)
    } else {
        [0; residual::N]
    };
    let mut visit = |id: usize, raw: i32| {
        covered |= Some(id) == gold;
        let score = if gain == 0 {
            raw
        } else {
            f.readout.correct(id, &x, raw, gain)
        };
        if score > best.0 || (score == best.0 && id < best.1) {
            second = best.0;
            best = (score, id);
        } else {
            second = second.max(score);
        }
    };
    if c.family < 3 && v.extra == 0 {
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
        if c.family < 3 {
            let r = c
                .order()
                .iter()
                .find_map(|&k| f.row(h, k, c.min as u32))
                .unwrap_or(base);
            weighted_add(s, r, v, v.base as i32);
        } else {
            weighted_add(s, base, v, v.base as i32);
            for &k in c.order() {
                if let Some(r) = f.row(h, k, c.min as u32) {
                    weighted_add(s, r, v, if k == 1 || k == 2 { 4 } else { v.ctx as i32 });
                }
            }
        }
        if v.extra > 0 {
            if let Some(r) = f.row(h, v.extra as usize, c.min as u32) {
                weighted_add(s, r, v, 2);
            }
        }
        for &id in &s.touched {
            visit(id as usize, s.score[id as usize]);
        }
    }
    Pick {
        token: best.1,
        margin: ((best.0 - second) as u64 * 1000 / best.0.max(1) as u64) as u32,
        covered,
    }
}
fn emit(f: &Fields, v: Variant, p: &Case) -> Reply {
    let start = Instant::now();
    let mut h = Carry::default();
    let mut s = Scratch::new();
    let mut ids = Vec::with_capacity(p.limit);
    for &t in &p.p {
        h.push(t, &f.anchors, &f.drives);
    }
    for _ in 0..p.limit {
        let t = select(f, &h, v, &mut s, None).token;
        ids.push(t);
        h.push(t, &f.anchors, &f.drives);
        if t == 2 {
            break;
        }
    }
    drop(s);
    Reply {
        ids,
        seconds: start.elapsed().as_secs_f64(),
        checks: 0,
        replayed: 0,
    }
}
#[derive(Clone)]
struct Record {
    v: Variant,
    parent: String,
    depth: usize,
    n: usize,
    hit: usize,
    cover: usize,
    matched: usize,
    prompts: usize,
    prefix: usize,
    rate: f64,
    dense: f64,
    x: f64,
    accepted: bool,
}
impl Record {
    fn line(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.8}\t{}\n",
            self.v.id(),
            self.parent,
            self.depth,
            self.n,
            self.hit,
            self.cover,
            self.matched,
            self.prompts,
            self.prefix,
            self.rate,
            self.dense,
            self.x,
            usize::from(self.accepted)
        )
    }
    fn read(line: &str) -> Self {
        let a: Vec<_> = line.split('\t').collect();
        assert_eq!(a.len(), 13);
        let n = |i: usize| a[i].parse::<usize>().unwrap();
        Self {
            v: Variant::parse(a[0]),
            parent: a[1].into(),
            depth: n(2),
            n: n(3),
            hit: n(4),
            cover: n(5),
            matched: n(6),
            prompts: n(7),
            prefix: n(8),
            rate: a[9].parse().unwrap(),
            dense: a[10].parse().unwrap(),
            x: a[11].parse().unwrap(),
            accepted: n(12) == 1,
        }
    }
}
fn benchmark(
    f: &Fields,
    v: Variant,
    refs: &[Ref],
    parent: String,
    depth: usize,
    floor: f64,
) -> Record {
    let mut hit = 0;
    let mut cover = 0;
    let mut n = 0;
    let mut s = Scratch::new();
    for r in refs {
        let mut h = Carry::default();
        for &t in &r.p.p {
            h.push(t, &f.anchors, &f.drives);
        }
        for &g in &r.gold {
            let p = select(f, &h, v, &mut s, Some(g));
            hit += usize::from(p.token == g);
            cover += usize::from(p.covered);
            n += 1;
            h.push(g, &f.anchors, &f.drives);
        }
    }
    let mut matched = 0;
    let mut prefix = 0;
    let mut tokens = [0; 2];
    let mut secs = [0.; 2];
    for r in refs {
        let mut same = true;
        for k in 0..16 {
            let a = emit(f, v, r.p);
            tokens[k / 8] += a.ids.len();
            secs[k / 8] += a.seconds;
            same &= a.ids == r.gold;
            if k == 0 {
                prefix += a
                    .ids
                    .iter()
                    .zip(&r.gold)
                    .take_while(|(a, b)| a == b)
                    .count();
            }
            black_box(a.ids);
        }
        matched += usize::from(same);
    }
    let rate = (tokens[0] as f64 / secs[0]).min(tokens[1] as f64 / secs[1]);
    let dense = n as f64 / refs.iter().map(|r| r.dense).sum::<f64>();
    let x = rate / dense;
    Record {
        v,
        parent,
        depth,
        n,
        hit,
        cover,
        matched,
        prompts: refs.len(),
        prefix,
        rate,
        dense,
        x,
        accepted: x >= floor,
    }
}
fn mutate(p: &Record) -> Vec<Variant> {
    let v = p.v;
    let mut rank = Vec::new();
    let mut cov = Vec::new();
    // Fix selection errors by adjusting weights, confidence support, and
    // the learned residual. Fix misses by widening or adding one field.
    for d in [-1i8, 1] {
        let mut x = v;
        x.c.weight = (v.c.weight as i8 + d).clamp(0, 8) as u8;
        rank.push(x);
        let mut x = v;
        x.gain = (v.gain + d).clamp(-4, 4);
        rank.push(x);
        if v.c.family >= 3 || v.extra > 0 {
            let mut x = v;
            x.base = (v.base as i8 + d).clamp(1, 8) as u8;
            rank.push(x);
            let mut x = v;
            x.ctx = (v.ctx as i8 + d).clamp(1, 4) as u8;
            rank.push(x);
        }
        let mut x = v;
        x.c.min = (v.c.min as i8 + d).clamp(1, 16) as u8;
        cov.push(x);
        let mut x = v;
        x.c.width = (v.c.width as i16 + 8 * d as i16).clamp(4, 64) as u8;
        cov.push(x);
    }
    if v.c.family >= 3 || v.extra > 0 {
        for trust in [0, 1, 2, 3] {
            let mut x = v;
            x.trust = trust;
            rank.push(x);
        }
    }
    for extra in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
        if extra != 0 && v.c.family >= 3 && v.c.order().contains(&(extra as usize)) {
            continue;
        }
        let mut x = v;
        x.extra = extra;
        cov.push(x);
    }
    if p.cover - p.hit >= p.n - p.cover {
        rank.extend(cov);
        rank
    } else {
        cov.extend(rank);
        cov
    }
}
fn leaders(rows: &[Record]) -> Vec<Record> {
    // Preserve distinct search objectives and families rather than rewarding
    // speed alone. Only admitted (in-range) records may become parents.
    let high: Vec<_> = rows.iter().filter(|r| r.accepted).collect();
    let mut result = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    for objective in 0..4 {
        let mut a = high.clone();
        a.sort_by(|a, b| {
            match objective {
                0 => (b.matched, b.hit, b.prefix, b.cover)
                    .cmp(&(a.matched, a.hit, a.prefix, a.cover))
                    .then_with(|| b.x.total_cmp(&a.x)),
                1 => (b.cover, b.hit, b.prefix)
                    .cmp(&(a.cover, a.hit, a.prefix))
                    .then_with(|| b.x.total_cmp(&a.x)),
                2 => (b.matched, b.prefix, b.hit)
                    .cmp(&(a.matched, a.prefix, a.hit))
                    .then_with(|| b.x.total_cmp(&a.x)),
                _ => b.x.total_cmp(&a.x).then_with(|| b.hit.cmp(&a.hit)),
            }
            .then_with(|| a.v.id().cmp(&b.v.id()))
        });
        for r in a.iter().take(4) {
            if used.insert(r.v.id()) {
                result.push((*r).clone());
            }
        }
    }
    for family in 0..12 {
        if let Some(r) = high
            .iter()
            .filter(|r| r.v.c.family == family)
            .max_by(|a, b| {
                (a.matched, a.hit, a.cover, a.prefix)
                    .cmp(&(b.matched, b.hit, b.cover, b.prefix))
                    .then_with(|| a.x.total_cmp(&b.x))
            })
        {
            if used.insert(r.v.id()) {
                result.push((*r).clone());
            }
        }
    }
    result
}
fn seed_records(dir: &Path, floor: f64) -> Vec<Record> {
    let mut rows = Vec::new();
    for d in [
        Path::new("evidence/tt24/fast/results"),
        Path::new("evidence/tt24/expanded/results"),
        dir,
    ] {
        if !d.is_dir() {
            continue;
        }
        let mut paths: Vec<_> = fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("tsv"))
            .collect();
        paths.sort();
        for p in paths {
            let s = fs::read_to_string(p).unwrap();
            let a: Vec<_> = s.trim_end().split('\t').collect();
            if a.len() != 21 || a[5] != "0" {
                continue;
            }
            let n = |i: usize| a[i].parse::<usize>().unwrap();
            let x = a[14].parse::<f64>().unwrap();
            if x < floor {
                continue;
            }
            let c = Config {
                family: a[0].split('-').next().unwrap()[1..].parse().unwrap(),
                width: n(2) as u8,
                min: n(3) as u8,
                weight: n(4) as u8,
                repair: 0,
            };
            rows.push(Record {
                v: Variant::seed(c),
                parent: "SEED".into(),
                depth: 0,
                n: n(6),
                hit: n(7),
                cover: n(8),
                matched: n(9),
                prompts: n(10),
                prefix: 0,
                rate: a[11].parse().unwrap(),
                dense: a[12].parse().unwrap(),
                x,
                accepted: true,
            });
        }
    }
    // De-duplicate archived vs live rows; speed is remeasured, never inherited.
    rows.sort_by(|a, b| a.v.id().cmp(&b.v.id()).then_with(|| b.x.total_cmp(&a.x)));
    rows.dedup_by(|a, b| a.v.id() == b.v.id());
    leaders(&rows)
}
fn save_rows(out: &Path, rows: &[Record]) {
    let mut ledger = format!("{FRONT_HEADER}\n");
    let mut pool = ledger.clone();
    let mut front = ledger.clone();
    for r in rows {
        let line = r.line();
        ledger.push_str(&line);
        if r.accepted {
            pool.push_str(&line);
        }
    }
    for r in leaders(rows) {
        front.push_str(&r.line());
    }
    atomic(&out.join("ledger.tsv"), &ledger);
    atomic(&out.join("high.tsv"), &pool);
    atomic(&out.join("frontier.tsv"), &front);
}
pub fn frontier_run(
    l: &mut Lab,
    all: &[Case],
    v: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
    seconds: u64,
    floor: u32,
    cap: usize,
    seed_dir: &Path,
) {
    let floor = floor as f64;
    let f = Fields::fit(cache, all, v, l.dense.field_drives());
    let test = all
        .iter()
        .filter(|p| STRESS.contains(&p.label.as_str()) || p.set == "dev");
    let refs = references(l, test);
    assert_eq!(refs.len(), 15);
    let dense = refs.iter().map(|r| r.gold.len()).sum::<usize>() as f64
        / refs.iter().map(|r| r.dense).sum::<f64>();
    println!(
        "TT25 | strict floor {floor:.0}x | Dense {dense:.1} tok/s | budget {:.3} us/token",
        1e6 / dense / floor
    );
    if mode == "validate" {
        let id = fs::read_to_string(out.join("winner")).expect("No high-range stress winner");
        let all_refs = references(l, all.iter());
        let r = benchmark(
            &f,
            Variant::parse(id.trim()),
            &all_refs,
            "VALIDATE".into(),
            0,
            floor,
        );
        atomic(
            &out.join("validation.tsv"),
            &format!("{FRONT_HEADER}\n{}", r.line()),
        );
        println!(
            "Full validation: {}/{} replies | {:.1}x | {}",
            r.matched,
            r.prompts,
            r.x,
            if r.accepted && r.matched == r.prompts {
                "PASS"
            } else {
                "FAIL"
            }
        );
        return;
    }
    let mut rows: Vec<Record> = fs::read_to_string(out.join("ledger.tsv"))
        .ok()
        .map(|s| s.lines().skip(1).map(Record::read).collect())
        .unwrap_or_default();
    let mut seen: std::collections::BTreeSet<_> = rows.iter().map(|r| r.v.id()).collect();
    let start = Instant::now();
    let mut trials = 0;
    let mut admitted = 0;
    let seeds = seed_records(seed_dir, floor);
    println!(
        "{} selected TT24 seeds | {} previous trials | {} retained",
        seeds.len(),
        rows.len(),
        rows.iter().filter(|r| r.accepted).count()
    );
    let mut queue: std::collections::VecDeque<_> = seeds
        .into_iter()
        .map(|s| (s.v, "SEED".to_string(), 0))
        .collect();
    loop {
        if start.elapsed() > Duration::from_secs(seconds) || (cap > 0 && trials >= cap) {
            break;
        }
        if queue.is_empty() {
            let parents = leaders(&rows);
            let mut children: Vec<_> = parents.iter().map(|p| mutate(p).into_iter()).collect();
            loop {
                let mut any = false;
                for (p, it) in parents.iter().zip(children.iter_mut()) {
                    if let Some(v) = it.next() {
                        any = true;
                        if !seen.contains(&v.id()) {
                            queue.push_back((v, p.v.id(), p.depth + 1));
                        }
                    }
                }
                if !any {
                    break;
                }
            }
            if queue.is_empty() {
                println!("High-range frontier exhausted; floor unchanged.");
                break;
            }
        }
        let (v, parent, depth) = queue.pop_front().unwrap();
        if !seen.insert(v.id()) {
            continue;
        }
        let r = benchmark(&f, v, &refs, parent, depth, floor);
        trials += 1;
        let best = rows
            .iter()
            .filter(|x| x.accepted)
            .map(|x| x.hit)
            .max()
            .unwrap_or(0);
        if r.accepted {
            admitted += 1;
            if r.hit > best || admitted <= 6 || admitted % 25 == 0 || r.matched == r.prompts {
                println!(
                    "HIGH {} | {:.0}x | hits {}/{} | cover {}/{} | replies {}/{} | parent {}",
                    r.v.id(),
                    r.x,
                    r.hit,
                    r.n,
                    r.cover,
                    r.n,
                    r.matched,
                    r.prompts,
                    r.parent
                );
            }
        }
        let winner = r.accepted && r.matched == r.prompts;
        rows.push(r);
        save_rows(out, &rows);
        if winner {
            atomic(&out.join("winner"), &format!("{}\n", v.id()));
            println!("High-range stress gate passed; frozen for full validation.");
            break;
        }
    }
    save_rows(out, &rows);
    println!(
        "New trials {trials} | retained {admitted} | below floor {} (not promoted) | total high {}",
        trials - admitted,
        rows.iter().filter(|r| r.accepted).count()
    );
}
