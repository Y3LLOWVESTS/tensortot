use model::{order40, Bench};
const ARMS: [&str; 3] = ["Three", "Relay", "Flow"];
struct Lab<'a> {
    dense: Fused<'a>,
    panels: Fused<'a>,
    table: Table,
    first: First,
    tiles: Stripes,
    head: Head,
    packed: Packed,
    bound: Envelope,
    bands: Bands,
}
// Use TT34's 16 seed texts and top-64 frequency order. Omit its unused bridge fits.
fn fit(d: &Fused, h: &mut Packed, v: &[&str], all: &[Case]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut freq = vec![0u32; h.scores.len()];
    let mut training = vec![];
    let mut ix: Vec<usize> = (0..freq.len()).collect();
    let mut count = 0;
    for &text in CAL {
        let mut p = words(v, text);
        let mut kv = Cache::new();
        for &t in &p[..p.len() - 1] {
            black_box(d.step(t, &mut kv));
        }
        for _ in 0..64 {
            if all.iter().any(|c| p.starts_with(&c.p)) {
                break;
            }
            let y = d.step(*p.last().unwrap(), &mut kv);
            let token = h.pick(&y);
            ix.select_nth_unstable_by(64, |&a, &b| {
                h.scores[b].total_cmp(&h.scores[a]).then(a.cmp(&b))
            });
            for &j in &ix[..64] {
                freq[j] += 1
            }
            count += 1;
            if token == 2
                || all.iter().any(|c| {
                    p.len() + 1 == c.p.len() && c.p.starts_with(&p) && c.p.last() == Some(&token)
                })
            {
                break;
            }
            p.push(token);
        }
        assert!(p.len() >= 4 && !all.iter().any(|c| p.starts_with(&c.p)));
        training.push(p)
    }
    ix.sort_unstable_by_key(|&i| (std::cmp::Reverse(freq[i]), i));
    println!(
        "Calibration | {count} steps | {} training starts",
        training.len()
    );
    (ix, training)
}
fn make_lab<'a>(m: &'a gguf::Model, v: &[&str], cases: &[Case]) -> (Lab<'a>, Vec<Vec<usize>>) {
    let dense = Fused::new(m);
    let mut panels = Fused::new(m);
    panels.pack_panels();
    let head = Head::new(m.get("output.weight").unwrap().data(m));
    let mut packed = Packed::from_head(&head);
    team::set(true);
    let (order, prompts) = fit(&dense, &mut packed, v, cases);
    let mut hot = order[..1024].to_vec();
    hot.sort_unstable();
    let short = Short::new(&head, &packed, &hot);
    let table = Table::new(&dense, short.tokens());
    let first = First::new(&panels, short.tokens());
    let bound = Envelope::new(&head, &packed, &order);
    let bands = Bands::new(&bound);
    team::set(false);
    (
        Lab {
            dense,
            panels,
            table,
            first,
            tiles: Stripes::new(),
            head,
            packed,
            bound,
            bands,
        },
        prompts,
    )
}
fn freeze(l: &mut Lab, train: &[Vec<usize>], out: &Path) -> Plan {
    team::set(true);
    let mut log=String::from("operation\tvariant\tpairs_per_pass\tpass1_ns\tpass2_ns\tmedian1_ns\tmedian2_ns\tlocal_win\n");
    let mut plan = l.panels.tune40(&l.first, train, &mut log);
    let mut states = vec![];
    for seq in train.iter().take(4) {
        let mut kv = Cache::new();
        for (t, &token) in seq.iter().take(20).enumerate() {
            let y = l.panels.digits33::<3>(token, &mut kv, &l.first);
            if t % 2 == 1 {
                let pick = l.packed.pick(&y);
                states.push((y, pick))
            }
        }
    }
    let mut b = Bench::new();
    for pass in 0..2 {
        for k in 0..states.len() {
            let i = if pass == 0 { k } else { states.len() - 1 - k };
            let (s, gold) = &states[i];
            for slot in 0..2 {
                let m = order40(i, slot, 2, pass);
                let timer = Instant::now();
                let token = if m == 0 {
                    l.bands
                        .pick::<true, false>(&mut l.bound, &l.head, &l.packed, s)
                } else {
                    l.bands.workers40(&mut l.bound, &l.head, s)
                };
                black_box(token);
                b.add(pass, m, timer.elapsed().as_nanos());
                assert_eq!(token, *gold, "head during calibration at {i}");
            }
        }
    }
    plan.head = b.choose(&mut log, "head", &["bounded", "parallel"]) == 1;
    team::set(false);
    fs::write(out.join("calibration.tsv"), log).unwrap();
    let s = format!(
        "layers={:?} (0 Three, 1 Relay, 2 Coupled) | prefix={} refs={} parallel_head={}",
        plan.layers, plan.prefill, plan.tags, plan.head
    );
    fs::write(out.join("schedule.txt"), format!("{s}\n")).unwrap();
    println!("Frozen | {s}");
    plan
}
fn reference(l: &mut Lab, c: &Case, parallel: bool) -> (Vec<usize>, u128) {
    let clock = Instant::now();
    team::set(parallel);
    let mut kv = Cache::new();
    let mut ids = Vec::with_capacity(c.limit);
    let mut t = c.p[0];
    for i in 0..c.p.len() + c.limit - 1 {
        let y = if parallel {
            l.dense
                .striped::<false, true, false>(t, &mut kv, &l.table, &l.first, &mut l.tiles)
        } else {
            l.dense.step(t, &mut kv)
        };
        if i + 1 < c.p.len() {
            t = c.p[i + 1];
            continue;
        }
        t = if parallel {
            l.bound.pick(&y)
        } else {
            l.packed.pick(&y)
        };
        ids.push(t);
        if t == 2 {
            break;
        }
    }
    drop(kv);
    team::set(false);
    (ids, clock.elapsed().as_nanos())
}
fn audit(l: &mut Lab, c: &Case, gold: &[usize], plan: &Plan, log: &mut String) -> usize {
    let mut kv = Cache::new();
    let mut b = Live::new();
    let mut d = Live::new();
    let pre = c.p.len() - 1;
    l.panels.start40(&c.p[..pre], &mut d, &l.first, plan);
    let mut wrong = 0;
    let mut first_bad = 0;
    let relay = Plan::relay();
    for (pos, &id) in
        c.p.iter()
            .chain(gold.iter().take(gold.len() - 1))
            .enumerate()
    {
        let y = l.panels.digits33::<3>(id, &mut kv, &l.first);
        let z = l.panels.flow40(id, &mut b, &l.first, &relay);
        eqstate(&y, &z, c, pos, "Relay");
        b.compare(&l.first, &kv, pos);
        if pos >= pre {
            let a = l.panels.flow40(id, &mut d, &l.first, plan);
            eqstate(&y, &a, c, pos, "Flow");
            let exact = l.packed.pick(&y);
            let bound = l
                .bands
                .pick::<true, true>(&mut l.bound, &l.head, &l.packed, &y);
            assert_eq!(bound, exact, "bounded head {} pos {pos}", c.label);
            let local = l.bands.workers40(&mut l.bound, &l.head, &y);
            assert_eq!(local, exact, "parallel head {} pos {pos}", c.label);
            if exact != gold[pos - pre] {
                wrong += 1;
                if first_bad == 0 {
                    first_bad = pos - pre + 1
                }
            }
        }
        d.compare(&l.first, &kv, pos)
    }
    assert_eq!(d.position(), kv.position());
    assert_eq!(b.position(), kv.position());
    writeln!(
        log,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\tPASS\tPASS",
        c.label,
        kv.position(),
        gold.len(),
        d.hits(),
        wrong,
        first_bad,
        pre
    )
    .unwrap();
    wrong
}
fn eqstate(y: &State, z: &State, c: &Case, t: usize, arm: &str) {
    if let Some(j) = y
        .iter()
        .zip(z)
        .position(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
    {
        panic!("{} {arm} hidden {t} coordinate {j}", c.label)
    }
}
struct Reply {
    ids: Vec<usize>,
    all: u128,
    pre: u128,
    body: u128,
    head: u128,
}
// No reference IDs, fitting data or other request's history are arguments.
fn decode<const M: usize>(l: &mut Lab, c: &Case, p: &Plan) -> Reply {
    let timer = Instant::now();
    team::set(true);
    let mut ids = Vec::with_capacity(c.limit);
    let mut kv = (M == 0).then(Cache::new);
    let mut flow = (M != 0).then(Live::new);
    let prefix = &c.p[..c.p.len() - 1];
    if M == 0 {
        let k = kv.as_mut().unwrap();
        for &id in prefix {
            black_box(l.panels.digits33::<3>(id, k, &l.first));
        }
    } else {
        l.panels
            .start40(prefix, flow.as_mut().unwrap(), &l.first, p);
    }
    let pre = timer.elapsed().as_nanos();
    let (mut body, mut head) = (0, 0);
    let mut token = *c.p.last().unwrap();
    for _ in 0..c.limit {
        let a = Instant::now();
        let y = if M == 0 {
            l.panels
                .digits33::<3>(token, kv.as_mut().unwrap(), &l.first)
        } else {
            l.panels.flow40(token, flow.as_mut().unwrap(), &l.first, p)
        };
        let b = Instant::now();
        token = if M == 2 && p.head {
            l.bands.workers40(&mut l.bound, &l.head, &y)
        } else {
            l.bands
                .pick::<true, false>(&mut l.bound, &l.head, &l.packed, &y)
        };
        let end = Instant::now();
        body += (b - a).as_nanos();
        head += (end - b).as_nanos();
        ids.push(token);
        if token == 2 {
            break;
        }
    }
    let pos = if M == 0 {
        kv.as_ref().unwrap().position()
    } else {
        flow.as_ref().unwrap().position()
    };
    assert_eq!(pos, prefix.len() + ids.len());
    drop(kv);
    drop(flow);
    team::set(false);
    Reply {
        ids,
        all: timer.elapsed().as_nanos(),
        pre,
        body,
        head,
    }
}

#[derive(Default)]
struct Total {
    ids: usize,
    non_eos: usize,
    complete: usize,
    tries: usize,
    wins: usize,
    pre: u128,
    body: u128,
    head: u128,
    time: [u128; 2],
    ratios: Vec<f64>,
}
impl Total {
    fn add(&mut self, z: &Reply, pass: usize, match_all: bool, base: u128) {
        self.ids += z.ids.len();
        self.non_eos += z.ids.len() - usize::from(z.ids.last() == Some(&2));
        self.complete += match_all as usize;
        self.tries += 1;
        self.time[pass] += z.all;
        self.pre += z.pre;
        self.body += z.body;
        self.head += z.head;
        self.wins += usize::from(z.all < base);
        self.ratios.push(base as f64 / z.all as f64)
    }
    fn ns(&self) -> u128 {
        self.time.iter().sum()
    }
    fn rate(&self) -> f64 {
        1e9 * self.ids as f64 / self.ns() as f64
    }
    fn output(&self) -> f64 {
        1e9 * self.non_eos as f64 / self.ns() as f64
    }
    fn median(&self) -> f64 {
        let mut r = self.ratios.clone();
        r.sort_unstable_by(f64::total_cmp);
        (r[(r.len() - 1) / 2] + r[r.len() / 2]) / 2.
    }
}
fn run40(path: &Path, out: &Path, cache: &Path) {
    let start = Instant::now();
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let prompts = cases(cache, &v);
    let (mut l, train) = make_lab(&m, &v, &prompts);
    drop(v);
    drop(raw);
    let setup = start.elapsed().as_nanos();
    let profiling = Instant::now();
    let flow = freeze(&mut l, &train, out);
    let tune = profiling.elapsed().as_nanos();
    let relay = Plan::relay();
    let warm = Case {
        p: train[0][..4].to_vec(),
        set: "cal",
        limit: 2,
        label: "warm".into(),
    };
    drop(train);
    drop(decode::<0>(&mut l, &warm, &relay));
    drop(decode::<1>(&mut l, &warm, &relay));
    drop(decode::<2>(&mut l, &warm, &flow));
    println!("Setup {:.2}s | scheduling {:.2}s | 16 historical + 8 reserved starts | two mirrored passes",setup as f64/1e9,tune as f64/1e9);
    let mut refs = vec![];
    let mut ref_log = String::from("set\tcase\tprompt\tlimit\tdense_ns\tteam_ns\tids\n");
    let (mut ds, mut ts, mut n) = (0u128, 0u128, 0usize);
    for case in &prompts {
        assert!(case.p.len() + case.limit <= 129 && case.limit > 0 && !case.p.is_empty());
        let (d, ns) = reference(&mut l, case, false);
        let (t, parallel) = reference(&mut l, case, true);
        assert_eq!(d, t, "Dense vs TeamDense {}", case.label);
        assert!(!d.is_empty());
        writeln!(
            ref_log,
            "{}\t{}\t{:?}\t{}\t{ns}\t{parallel}\t{:?}",
            case.set, case.label, case.p, case.limit, d
        )
        .unwrap();
        n += d.len();
        ds += ns;
        ts += parallel;
        refs.push(d)
    }
    fs::write(out.join("references.tsv"), ref_log).unwrap();
    let dense = n as f64 * 1e9 / ds as f64;
    let par = n as f64 * 1e9 / ts as f64;
    let mut checks=String::from("case\tpositions\tdecisions\tvalue_references\tthree_wrong\tfirst_wrong_1based\tprefix\tkv_bits\thead\n");
    let mut errors = 0;
    team::set(true);
    for (c, gold) in prompts.iter().zip(&refs) {
        errors += audit(&mut l, c, gold, &flow, &mut checks)
    }
    team::set(false);
    fs::write(out.join("audit.tsv"), checks).unwrap();
    println!("Audit | {n} decisions | all six KV writes match Three | both heads match exhaustive | Three vs Dense {errors} errors");
    let mut log=String::from("pass\torder\tset\tcase\tarm\telapsed_ns\tpre_ns\tbody_ns\thead_ns\tmatched\tfirst_diff_1based\tstop\tids\n");
    let mut sums: [[Total; 3]; 3] = Default::default();
    let mut same = [true; 3];
    let mut prior = vec![[vec![], vec![], vec![]]; prompts.len()];
    for pass in 0..2 {
        for k in 0..prompts.len() {
            let i = if pass == 0 { k } else { prompts.len() - 1 - k };
            let c = &prompts[i];
            let g = usize::from(c.set == "reserved");
            let mut replies: [Option<Reply>; 3] = Default::default();
            for slot in 0..3 {
                let a = order40(i, slot, 3, pass);
                replies[a] = Some(match a {
                    0 => decode::<0>(&mut l, c, &relay),
                    1 => decode::<1>(&mut l, c, &relay),
                    _ => decode::<2>(&mut l, c, &flow),
                });
            }
            let replies = replies.map(Option::unwrap);
            for slot in 0..3 {
                let a = order40(i, slot, 3, pass);
                let z = &replies[a];
                let hit = z.ids == refs[i];
                let diff = if hit {
                    0
                } else {
                    1 + z
                        .ids
                        .iter()
                        .zip(&refs[i])
                        .take_while(|(a, b)| a == b)
                        .count()
                };
                let stop = if z.ids.last() == Some(&2) {
                    "eos"
                } else {
                    assert_eq!(z.ids.len(), c.limit);
                    "limit"
                };
                same[a] &= z.ids == replies[0].ids;
                if pass == 0 {
                    prior[i][a] = z.ids.clone()
                } else {
                    same[a] &= prior[i][a] == z.ids
                }
                for j in [g, 2] {
                    sums[j][a].add(z, pass, hit, replies[0].all)
                }
                writeln!(
                    log,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{diff}\t{stop}\t{:?}",
                    pass + 1,
                    slot + 1,
                    c.set,
                    c.label,
                    ARMS[a],
                    z.all,
                    z.pre,
                    z.body,
                    z.head,
                    hit,
                    z.ids
                )
                .unwrap();
            }
        }
    }
    fs::write(out.join("replies.tsv"), log).unwrap();
    println!(
        "Reference | Dense {dense:.1} | TeamDense {par:.1} tok/s | 400x budget {:.3} us",
        1e6 / (400. * dense)
    );
    let mut groups=String::from("set\tarm\tids\tnon_eos\tmatched\treplies\tpass1_ns\tpass2_ns\tmedian_ratio\twins\tid_s\toutput_s\tpre_ns\tbody_ns\thead_ns\n");
    for (j, label) in ["historical", "reserved", "all"].iter().enumerate() {
        for (a, z) in sums[j].iter().enumerate() {
            writeln!(
                groups,
                "{label}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{}\t{:.2}\t{:.2}\t{}\t{}\t{}",
                ARMS[a],
                z.ids,
                z.non_eos,
                z.complete,
                z.tries,
                z.time[0],
                z.time[1],
                z.median(),
                z.wins,
                z.rate(),
                z.output(),
                z.pre,
                z.body,
                z.head
            )
            .unwrap();
        }
    }
    fs::write(out.join("groups.tsv"), groups).unwrap();
    let rows = &sums[2];
    let base = &rows[0];
    let reserved = &sums[1];
    let valid = |a: usize| {
        errors == 0
            && same[a]
            && rows[a].tries == 2 * prompts.len()
            && rows[a].complete == rows[a].tries
            && rows[a].ids == 2 * n
    };
    let mut best = 0;
    let mut result=String::from("arm\tagreement\tfaster_pass1\tfaster_pass2\treserved_ok\tmedian_ok\tpromote\tsetup_ns\textra_schedule_ns\n");
    for (a, z) in rows.iter().enumerate() {
        let us = |t: u128| t as f64 / (1000. * z.ids as f64);
        let [s1, s2] = std::array::from_fn(|p| base.time[p] as f64 / z.time[p] as f64);
        let extra = if a == 2 { tune } else { 0 };
        let aok = valid(0) && valid(a);
        let win = |p: usize| 100 * z.time[p] <= 97 * base.time[p];
        let reserve = reserved[a].ns() <= reserved[0].ns();
        let good = aok && win(0) && win(1) && reserve && z.median() > 1.;
        writeln!(
            result,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            ARMS[a],
            aok,
            win(0),
            win(1),
            reserve,
            z.median() > 1.,
            good,
            setup,
            extra
        )
        .unwrap();
        println!("{:<5} {:7.1} tok/s ({:.1} excl EOS) | {:.2}x Dense {:.2}x Team | {}/{} replies | pre/body/head {:.2}/{:.2}/{:.2} us",ARMS[a],z.rate(),z.output(),z.rate()/dense,z.rate()/par,z.complete,z.tries,us(z.pre),us(z.body),us(z.head));
        if a != 0 {
            if good && z.ns() < rows[best].ns() {
                best = a
            }
            println!("      vs Three {s1:.3}x / {s2:.3}x | median {:.3}x | wins {}/{} | reserved {:.3}x | {}",z.median(),z.wins,z.tries,reserved[0].ns() as f64/reserved[a].ns() as f64,if !aok{"AGREEMENT FAILED"}else if good{"PASS"}else{"NO REPEATABLE GAIN"});
        }
    }
    fs::write(out.join("verdict.tsv"), result).unwrap();
    if !valid(0) {
        println!("HOLD | Three diverged from Dense or failed to repeat. No exact-output claim.");
    } else if best == 0 {
        println!("KEEP Three | neither candidate cleared all accuracy and timing checks");
    } else {
        let z = &rows[best];
        let amortize = if best == 2 {
            (tune * z.ids as u128).div_ceil(base.ns() - z.ns())
        } else {
            0
        };
        println!("ADVANCE {} | sample gain {:.3}x | scheduling break-even {amortize} IDs | 400x sample goal {}",ARMS[best],z.rate()/base.rate(),if z.rate()>=400.*dense{"MET"}else{"NOT MET"});
    }
}
