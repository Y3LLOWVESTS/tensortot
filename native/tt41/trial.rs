use model::Route41 as Route;
const NAMES41: [&str; 3] = ["Flow", "Ring", "Field"];
fn prompts41(cache: &Path, v: &[&str]) -> Vec<Case> {
    let mut all = cases(cache, v);
    // TT40's 24 prompts remain intact. Reserve eight newly pinned starts.
    for a in &mut all {
        if a.set == "reserved" {
            a.set = "prior"
        }
    }
    let known: Vec<Vec<usize>> = fs::read_to_string(cache.join("prompts.tsv"))
        .unwrap()
        .lines()
        .map(|s| {
            s.split('\t')
                .nth(3)
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    let training: Vec<Vec<usize>> = fs::read_to_string(cache.join("teacher.tsv"))
        .unwrap()
        .lines()
        .map(|s| {
            s.split('\t')
                .next()
                .unwrap()
                .split(',')
                .map(|v| v.parse().unwrap())
                .collect()
        })
        .collect();
    for row in include_str!("reserved.tsv").lines() {
        let mut f = row.split('\t');
        let label = format!("tt41-{}", f.next().unwrap());
        let limit: usize = f.next().unwrap().parse().unwrap();
        let mut p = vec![1];
        for s in f.next().unwrap().split_whitespace() {
            p.push(if let Some(id) = s.strip_prefix('#') {
                id.parse().unwrap()
            } else {
                words(v, s)[1]
            })
        }
        assert!(f.next().is_none() && p.len() + limit <= 129 && p.iter().all(|&i| i < v.len()));
        assert!(
            !all.iter().any(|c| c.p == p)
                && !known.contains(&p)
                && !training.contains(&p)
                && !CAL.iter().any(|s| words(v, s) == p),
            "reserved overlap {label}"
        );
        all.push(Case {
            label,
            p,
            limit,
            set: "reserved",
        });
    }
    assert_eq!(all.len(), 32);
    all
}
fn flow_plan41() -> Plan {
    Plan {
        layers: [1; 6],
        tags: false,
        prefill: true,
        head: true,
    }
}
struct Engine41 {
    bank: Bank41,
    head: Head41,
}
fn pick41(l: &mut Lab, e: &Engine41, x: &State, r: &Route) -> usize {
    if r.head {
        e.head.pick(&l.bands, &mut l.bound, &l.head, x)
    } else {
        l.bands.workers40(&mut l.bound, &l.head, x)
    }
}
fn pure41(r: &Route) -> bool {
    r.q.iter().chain(&r.o).chain(&r.ff).all(|&k| k == 0)
}
fn approximate41(r: &Route) -> bool {
    r.q.iter().chain(&r.o).chain(&r.ff).any(|&k| k >= 2)
}
fn forward41(l: &Lab, e: &Engine41, id: usize, live: &mut Live, r: &Route) -> State {
    if pure41(r) {
        l.panels.flow40(id, live, &l.first, &flow_plan41())
    } else {
        l.panels.step41(&e.bank, id, live, &l.first, r)
    }
}
fn decode41(l: &mut Lab, e: &Engine41, c: &Case, r: &Route) -> Reply {
    let start = Instant::now();
    team::set(true);
    let mut live = Live::new();
    let mut ids = Vec::with_capacity(c.limit);
    let prefix = &c.p[..c.p.len() - 1];
    l.panels
        .start40(prefix, &mut live, &l.first, &flow_plan41());
    let pre = start.elapsed().as_nanos();
    let mut t = *c.p.last().unwrap();
    let (mut body, mut head) = (0, 0);
    for _ in 0..c.limit {
        let a = Instant::now();
        let x = forward41(l, e, t, &mut live, r);
        let b = Instant::now();
        t = pick41(l, e, &x, r);
        let done = Instant::now();
        body += (b - a).as_nanos();
        head += (done - b).as_nanos();
        ids.push(t);
        if t == 2 {
            break;
        }
    }
    assert_eq!(live.position(), prefix.len() + ids.len());
    drop(live);
    team::set(false);
    Reply {
        ids,
        all: start.elapsed().as_nanos(),
        pre,
        body,
        head,
    }
}
fn tune_head41(l: &mut Lab, e: &Engine41, train: &[Vec<usize>], log: &mut String) -> bool {
    let mut states = vec![];
    for seq in train.iter().take(4) {
        let mut kv = Live::new();
        for (i, &token) in seq.iter().take(16).enumerate() {
            let y = l.panels.flow40(token, &mut kv, &l.first, &flow_plan41());
            if i % 2 == 1 {
                let gold = l.packed.pick(&y);
                states.push((y, gold))
            }
        }
    }
    let mut b = Bench::new();
    for pass in 0..2 {
        for j in 0..states.len() {
            let i = if pass == 0 { j } else { states.len() - 1 - j };
            let (x, gold) = &states[i];
            for s in 0..2 {
                let m = order40(i, s, 2, pass);
                let a = Instant::now();
                let got = pick41(
                    l,
                    e,
                    x,
                    &Route {
                        head: m == 1,
                        ..Route::flow()
                    },
                );
                black_box(got);
                b.add(pass, m, a.elapsed().as_nanos());
                assert_eq!(*gold, got, "head calibration {i}");
            }
        }
    }
    // Match the body evidence column format.
    let mut temp = String::new();
    let selected = b.choose(&mut temp, "head", &["0", "1"]);
    for line in temp.lines() {
        writeln!(
            log,
            "{line}\t{}",
            line.split('\t').nth(1).unwrap() == selected.to_string()
        )
        .unwrap()
    }
    selected == 1
}
fn retreat41(
    l: &mut Lab,
    e: &Engine41,
    train: &[Vec<usize>],
    base: &Route,
    mut candidate: Route,
    v: &[&str],
    log: &mut String,
) -> Route {
    // An independent calibration-only whole-reply check. One retreat from
    // direct 16-bit to the exact schedule, then one retreat from Carry.
    let pilot: Vec<_> = CAL
        .iter()
        .take(8)
        .enumerate()
        .map(|(i, s)| Case {
            label: format!("cal-{i}"),
            p: words(v, s),
            limit: 48,
            set: "cal",
        })
        .collect();
    assert_eq!(train.len(), 16);
    let gold: Vec<_> = pilot.iter().map(|c| decode41(l, e, c, base).ids).collect();
    for attempt in 0..3 {
        if !approximate41(&candidate) {
            writeln!(log, "{attempt}\texact\t8\t8").unwrap();
            return candidate;
        }
        let hits = pilot
            .iter()
            .zip(&gold)
            .filter(|(c, g)| decode41(l, e, c, &candidate).ids == **g)
            .count();
        writeln!(log, "{attempt}\tapproximate\t{hits}\t8").unwrap();
        if hits == 8 {
            return candidate;
        }
        for (k, r) in candidate.ff.iter_mut().zip(base.ff) {
            if *k == 3 {
                *k = r
            }
        }
        if attempt == 1 {
            // Remove all remaining altered float rounding after a failed retry.
            candidate = *base;
        }
    }
    *base
}
fn audit41(
    l: &mut Lab,
    e: &Engine41,
    c: &Case,
    gold: &[usize],
    paths: &[Route; 3],
    log: &mut String,
) -> (usize, usize) {
    let mut control = Cache::new();
    let mut forced = Live::new();
    let mut selected = Live::new();
    let mut fast = Live::new();
    let pre = c.p.len() - 1;
    for k in [&mut selected, &mut fast] {
        l.panels.start40(&c.p[..pre], k, &l.first, &flow_plan41())
    }
    let mut dense_wrong = 0;
    let mut field_wrong = 0;
    let mut drift = 0f32;
    let mut first = 0usize;
    for (t, &id) in
        c.p.iter()
            .chain(gold.iter().take(gold.len() - 1))
            .enumerate()
    {
        let y = l.panels.digits33::<3>(id, &mut control, &l.first);
        let z = l
            .panels
            .step41(&e.bank, id, &mut forced, &l.first, &Route::ring());
        eqstate(&y, &z, c, t, "forced ring");
        forced.compare(&l.first, &control, t);
        if t >= pre {
            let r = forward41(l, e, id, &mut selected, &paths[1]);
            eqstate(&y, &r, c, t, "selected ring");
            let a = forward41(l, e, id, &mut fast, &paths[2]);
            assert!(
                a.iter().all(|x| x.is_finite()),
                "Field nonfinite {} {t}",
                c.label
            );
            for (&x, &z) in y.iter().zip(&a) {
                drift = drift.max((x - z).abs())
            }
            if !approximate41(&paths[2]) {
                eqstate(&y, &a, c, t, "exact field");
            }
            let exact = l.packed.pick(&y);
            let bound = l
                .bands
                .pick::<true, true>(&mut l.bound, &l.head, &l.packed, &y);
            assert_eq!(bound, exact, "TT40 bound {} {t}", c.label);
            assert_eq!(l.bands.workers40(&mut l.bound, &l.head, &y), exact);
            assert_eq!(
                e.head.pick(&l.bands, &mut l.bound, &l.head, &y),
                exact,
                "ring head {} {t}",
                c.label
            );
            dense_wrong += usize::from(exact != gold[t - pre]);
            let pick = pick41(l, e, &a, &paths[2]);
            let exhaustive = l.packed.pick(&a);
            assert_eq!(pick, exhaustive, "Field head {} {t}", c.label);
            if pick != gold[t - pre] {
                field_wrong += 1;
                if first == 0 {
                    first = t - pre + 1
                }
            }
        }
        if t < pre || !approximate41(&paths[2]) {
            fast.compare(&l.first, &control, t);
        }
        selected.compare(&l.first, &control, t)
    }
    assert_eq!(selected.position(), control.position());
    assert_eq!(fast.position(), control.position());
    writeln!(
        log,
        "{}\t{}\t{}\t{}\t{}\t{}\t{:.9}\tPASS\tPASS",
        c.label,
        control.position(),
        gold.len(),
        dense_wrong,
        field_wrong,
        first,
        drift
    )
    .unwrap();
    (dense_wrong, field_wrong)
}
fn describe41(r: &Route) -> String {
    format!(
        "qkv={:?} output={:?} ffn={:?} ring_head={}",
        r.q, r.o, r.ff, r.head
    )
}
fn run41(path: &Path, out: &Path, cache: &Path) {
    let start = Instant::now();
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let prompts = prompts41(cache, &v);
    let (mut l, train) = make_lab(&m, &v, &prompts);
    let common = start.elapsed().as_nanos();
    let clock = Instant::now();
    let e = Engine41 {
        bank: Bank41::new(&l.panels),
        head: Head41::new(&l.bound),
    };
    let encode = clock.elapsed().as_nanos();
    println!("Ring layout | {} body bytes and {} bound bytes | inverse PASS | setup {:.2}s encode {:.2} ms",e.bank.bytes(),e.head.bytes(),common as f64/1e9,encode as f64/1e6);
    let tune_start = Instant::now();
    team::set(true);
    let mut report=String::from("operation\tmode\tpairs_per_pass\tpass1_ns\tpass2_ns\tmedian1_ns\tmedian2_ns\texact_choice\tfield_choice\n");
    let (mut exact, mut fast) = l.panels.tune41(&e.bank, &l.first, &train, &mut report);
    exact.head = tune_head41(&mut l, &e, &train, &mut report);
    fast.head = exact.head;
    team::set(false);
    let mut retreat = String::from("attempt\tkind\tmatches\tstarts\n");
    fast = retreat41(&mut l, &e, &train, &exact, fast, &v, &mut retreat);
    drop(v);
    drop(raw);
    let tune = tune_start.elapsed().as_nanos();
    fs::write(out.join("calibration.tsv"), report).unwrap();
    fs::write(out.join("retreat.tsv"), retreat).unwrap();
    let paths = [Route::flow(), exact, fast];
    let mut config = String::from("0 Flow, 1 Ring, 2 Carry24, 3 Wide16\n");
    for (a, r) in paths.iter().enumerate() {
        let s = format!("{} | {}", NAMES41[a], describe41(r));
        println!("{s}");
        writeln!(config, "{s}").unwrap()
    }
    fs::write(out.join("schedule.txt"), config).unwrap();
    println!(
        "Frozen | tune {:.2}s | {} starts (24 TT40, 8 fresh) | two mirrored passes",
        tune as f64 / 1e9,
        prompts.len()
    );
    let warm = Case {
        label: "warm".into(),
        set: "cal",
        p: train[0][..4].to_vec(),
        limit: 2,
    };
    for r in &paths {
        drop(decode41(&mut l, &e, &warm, r))
    }
    let mut refs = vec![];
    let (mut ds, mut ts, mut n) = (0u128, 0u128, 0usize);
    let mut ref_log = String::from("set\tcase\tprompt\tlimit\tdense_ns\tteam_ns\tids\n");
    for c in &prompts {
        assert!(c.p.len() + c.limit <= 129);
        let (d, a) = reference(&mut l, c, false);
        let (t, b) = reference(&mut l, c, true);
        assert_eq!(d, t, "Dense vs TeamDense {}", c.label);
        assert!(!d.is_empty());
        writeln!(
            ref_log,
            "{}\t{}\t{:?}\t{}\t{a}\t{b}\t{:?}",
            c.set, c.label, c.p, c.limit, d
        )
        .unwrap();
        n += d.len();
        ds += a;
        ts += b;
        refs.push(d);
    }
    fs::write(out.join("references.tsv"), ref_log).unwrap();
    let (dense, teamrate) = (1e9 * n as f64 / ds as f64, 1e9 * n as f64 / ts as f64);
    let mut trace=String::from("case\tpositions\tdecisions\tthree_wrong\tfield_wrong\tfirst_field_wrong\tfield_max_hidden_abs_delta\tring_kv_and_hidden\thead\n");
    let (mut errors, mut field_wrong) = (0, 0);
    team::set(true);
    for (c, g) in prompts.iter().zip(&refs) {
        let (x, y) = audit41(&mut l, &e, c, g, &paths, &mut trace);
        errors += x;
        field_wrong += y
    }
    team::set(false);
    fs::write(out.join("audit.tsv"), trace).unwrap();
    println!("Audit | {n} decisions | exact Ring state and KV PASS | both heads exhaustive PASS | Three/Dense errors {errors} | Field/Dense {field_wrong}");
    let mut replies=String::from("pass\torder\tset\tcase\tarm\telapsed_ns\tpre_ns\tbody_ns\thead_ns\tcomplete\tfirst_diff_1based\tids\n");
    let mut sum: [[Total; 3]; 3] = Default::default();
    let mut repeat = [true; 3];
    let mut prior = vec![[vec![], vec![], vec![]]; prompts.len()];
    for pass in 0..2 {
        for k in 0..prompts.len() {
            let i = if pass == 0 { k } else { prompts.len() - 1 - k };
            let c = &prompts[i];
            let g = usize::from(c.set == "reserved");
            let mut z: [Option<Reply>; 3] = Default::default();
            for s in 0..3 {
                let a = order40(i, s, 3, pass);
                z[a] = Some(decode41(&mut l, &e, c, &paths[a]))
            }
            let z = z.map(Option::unwrap);
            for s in 0..3 {
                let a = order40(i, s, 3, pass);
                let r = &z[a];
                let hit = r.ids == refs[i];
                let diff = if hit {
                    0
                } else {
                    r.ids
                        .iter()
                        .zip(&refs[i])
                        .take_while(|(u, v)| u == v)
                        .count()
                        + 1
                };
                if pass == 0 {
                    prior[i][a] = r.ids.clone()
                } else {
                    repeat[a] &= r.ids == prior[i][a]
                }
                for j in [g, 2] {
                    sum[j][a].add(r, pass, hit, z[0].all)
                }
                writeln!(
                    replies,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{diff}\t{:?}",
                    pass + 1,
                    s + 1,
                    c.set,
                    c.label,
                    NAMES41[a],
                    r.all,
                    r.pre,
                    r.body,
                    r.head,
                    hit,
                    r.ids
                )
                .unwrap();
            }
        }
    }
    fs::write(out.join("replies.tsv"), replies).unwrap();
    println!(
        "Dense {dense:.1} | TeamDense {teamrate:.1} | 10x Dense target {:.1} tok/s",
        10. * dense
    );
    let mut groups=String::from("set\tarm\tids\tmatched\treplies\tpass1_ns\tpass2_ns\tmedian_vs_flow\twins\ttok_s\tnon_eos_s\tpre_ns\tbody_ns\thead_ns\n");
    for (i, name) in ["historical", "reserved", "all"].iter().enumerate() {
        for (a, x) in sum[i].iter().enumerate() {
            writeln!(
                groups,
                "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{}",
                NAMES41[a],
                x.ids,
                x.complete,
                x.tries,
                x.time[0],
                x.time[1],
                x.median(),
                x.wins,
                x.rate(),
                x.output(),
                x.pre,
                x.body,
                x.head
            )
            .unwrap();
        }
    }
    fs::write(out.join("groups.tsv"), groups).unwrap();
    let all = &sum[2];
    let base = &all[0];
    let mut best = 0;
    let mut verdict = String::from(
        "arm\tfull_agreement\tbit_contract\tpass1_win\tpass2_win\treserved_ok\tpromote\n",
    );
    let valid = |a: usize| {
        errors == 0
            && repeat[a]
            && all[a].ids == 2 * n
            && all[a].complete == all[a].tries
            && all[a].tries == 2 * prompts.len()
            && (a != 2 || field_wrong == 0)
    };
    for (a, x) in all.iter().enumerate() {
        let us = |ns: u128| ns as f64 / (1000. * x.ids as f64);
        let p = x.time[0] * 100 <= base.time[0] * 97;
        let q = x.time[1] * 100 <= base.time[1] * 97;
        let reserve = sum[1][a].ns() <= sum[1][0].ns();
        let good = a != 0 && valid(0) && valid(a) && p && q && reserve && x.median() > 1.;
        let bits = !approximate41(&paths[a]);
        writeln!(
            verdict,
            "{}\t{}\t{}\t{p}\t{q}\t{reserve}\t{good}",
            NAMES41[a],
            valid(a),
            if bits {
                "exact-wrt-Three"
            } else {
                "sample-only"
            }
        )
        .unwrap();
        println!("{:<5} {:8.1} tok/s | {:.2}x Dense {:.2}x Team | {}/{} replies | pre/body/head {:.2}/{:.2}/{:.2} us | {}",NAMES41[a],x.rate(),x.rate()/dense,x.rate()/teamrate,x.complete,x.tries,us(x.pre),us(x.body),us(x.head),if bits{"state exact"}else{"rounding changed"});
        if a > 0 {
            println!(
                "      vs Flow {:.3}x / {:.3}x | median {:.3}x | reserved {:.3}x | {}",
                base.time[0] as f64 / x.time[0] as f64,
                base.time[1] as f64 / x.time[1] as f64,
                x.median(),
                sum[1][0].ns() as f64 / sum[1][a].ns() as f64,
                if good { "PASS" } else { "NO PROMOTION" }
            )
        }
        if good && x.ns() < all[best].ns() {
            best = a
        }
    }
    fs::write(out.join("verdict.tsv"), verdict).unwrap();
    if best == 0 {
        println!("KEEP Flow | no qualifying gain")
    } else {
        let x = &all[best];
        println!(
            "ADVANCE {} | {:.3}x Flow | {:.2}x Dense | encode+tune break-even {} IDs | {}",
            NAMES41[best],
            x.rate() / base.rate(),
            x.rate() / dense,
            ((encode + tune) * x.ids as u128).div_ceil(base.ns() - x.ns()),
            if approximate41(&paths[best]) {
                "sample agreement only"
            } else {
                "bit-preserved context"
            }
        );
    }
}
