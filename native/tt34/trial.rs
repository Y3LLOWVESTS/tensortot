use model::{History34, Program34, NAMES34};

struct Result34 {
    ids: Vec<usize>,
    elapsed: u128,
    pre: u128,
    body: u128,
    head: u128,
}
fn decode34<const M: usize>(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    programs: &[Program34],
    p: &Case,
) -> Result34 {
    let start = Instant::now();
    team::set(true);
    let mut kv = Cache::new();
    let mut ids = Vec::with_capacity(p.limit);
    let forward = |t, k: &mut Cache| {
        if M == 0 {
            l.panels.digits33::<3>(t, k, &l.first)
        } else {
            programs[M - 1].step::<M, false>(&l.panels, t, k, &l.first, None)
        }
    };
    for &id in &p.p[..p.p.len() - 1] {
        let _ = forward(id, &mut kv);
    }
    let pre = start.elapsed().as_nanos();
    let (mut body, mut head_ns) = (0, 0);
    let mut t = *p.p.last().unwrap();
    for _ in 0..p.limit {
        let clock = Instant::now();
        let y = forward(t, &mut kv);
        body += clock.elapsed().as_nanos();
        let clock = Instant::now();
        t = bands.pick::<true, false>(&mut l.bound, head, &l.h, &y);
        head_ns += clock.elapsed().as_nanos();
        ids.push(t);
        if t == 2 {
            break;
        }
    }
    assert_eq!(kv.position(), p.p.len() + ids.len() - 1);
    drop(kv);
    team::set(false);
    Result34 {
        ids,
        elapsed: start.elapsed().as_nanos(),
        pre,
        body,
        head: head_ns,
    }
}

fn audit34(
    l: &mut Lab,
    head: &Head,
    bands: &mut head::Bands,
    maps: &[Program34],
    refs: &[(usize, Ref)],
    out: &Path,
) -> usize {
    let mut trace=String::from("case\tpositions\tlayer0_qkv_table_hits\tdecisions\tthree_wrong_vs_dense\thidden_kv_bits\tbounded_head\n");
    let mut history = History34::default();
    let mut positions = 0;
    let mut disagreements = 0;
    team::set(true);
    for (_, r) in refs {
        let p = r.p;
        history.reset();
        let start = history.table_hits;
        let mut caches: [Cache; 4] = std::array::from_fn(|_| Cache::new());
        let mut wrong = 0;
        // Gold is read only in this untimed audit. The last output is
        // scored and never fed back, exactly as in independent generation.
        for (i, &t) in
            p.p.iter()
                .chain(r.gold.iter().take(r.gold.len() - 1))
                .enumerate()
        {
            let y = l.panels.digits33::<3>(t, &mut caches[0], &l.first);
            assert!(y.iter().all(|v| v.is_finite()));
            let other = [
                maps[0].step::<1, false>(&l.panels, t, &mut caches[1], &l.first, None),
                maps[1].step::<2, true>(&l.panels, t, &mut caches[2], &l.first, Some(&mut history)),
                maps[2].step::<3, false>(&l.panels, t, &mut caches[3], &l.first, None),
            ];
            for (j, state) in other.iter().enumerate() {
                let diff = state
                    .iter()
                    .zip(&y)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert!(
                    diff.is_none(),
                    "{} {} position {} hidden mismatch {:?}",
                    p.label,
                    NAMES34[j + 1],
                    i,
                    diff
                );
                Fused::compare_cache(&caches[0], &caches[j + 1]);
            }
            if i + 1 >= p.p.len() {
                let gold = r.gold[i + 1 - p.p.len()];
                let pick = bands.pick::<true, false>(&mut l.bound, head, &l.h, &y);
                let full = l.h.pick(&y);
                assert_eq!(pick, full, "head mismatch {} position {}", p.label, i);
                wrong += usize::from(pick != gold);
            }
        }
        let total = p.p.len() + r.gold.len() - 1;
        assert!(caches.iter().all(|k| k.position() == total));
        positions += total;
        disagreements += wrong;
        writeln!(
            trace,
            "{}\t{}\t{}\t{}\t{}\tPASS\tPASS",
            p.label,
            total,
            history.table_hits - start,
            r.gold.len(),
            wrong
        )
        .unwrap();
    }
    team::set(false);
    atomic(&out.join("audit.tsv"), &trace);
    atomic(&out.join("temporal.tsv"), &history.report());
    println!("Fixed prefixes | {positions} positions | final state and all 6 KV writes bit-identical to Three | {} layer-0 table hits | Three vs Dense {disagreements} wrong",history.table_hits);
    disagreements
}

#[derive(Clone, Default)]
struct Sum34 {
    ns: [u128; 2],
    tok: usize,
    replies: usize,
    matched: usize,
    pre: u128,
    body: u128,
    head: u128,
    wins: usize,
    stable: bool,
}
impl Sum34 {
    fn time(&self) -> u128 {
        self.ns.iter().sum()
    }
    fn rate(&self) -> f64 {
        1e9 * self.tok as f64 / self.time() as f64
    }
    fn add(&mut self, pass: usize, z: &Result34, correct: bool, control: u128, repeat: bool) {
        if self.replies == 0 {
            self.stable = true;
        }
        self.stable &= repeat;
        self.ns[pass] += z.elapsed;
        self.replies += 1;
        self.tok += z.ids.len();
        self.matched += usize::from(correct);
        self.wins += usize::from(correct && z.elapsed < control);
        self.pre += z.pre;
        self.body += z.body;
        self.head += z.head;
    }
}
fn compare34(control: &Sum34, test: &Sum34) -> [f64; 2] {
    std::array::from_fn(|p| control.ns[p] as f64 / test.ns[p] as f64)
}

pub fn direct(l: &mut Lab, head: &Head, all: &[Case], out: &Path, mode: &str, init: Instant) {
    assert!(mode == "micro" || mode == "full");
    let mut bands = head::Bands::new(&l.bound);
    let setup = init.elapsed().as_secs_f64();
    let mut programs = Vec::new();
    let mut layout=String::from("layout\tlayer\tmatrix\trows\tcols\tthree_code_B\tcode_B\tshared_scale_B\tpairs\tequal\tabs_delta_le1\toutside_signed4\n");
    let mut encode_ns = [0u128; 4];
    for m in 1..=3 {
        let clock = Instant::now();
        let mut p = Program34::encode(&l.panels, m);
        encode_ns[m] = clock.elapsed().as_nanos();
        p.check(&l.panels);
        layout.push_str(&p.log);
        programs.push(p);
    }
    atomic(&out.join("layouts.tsv"), &layout);
    let f = &programs[2];
    let a = &programs[1];
    println!(
        "Setup {:.2}s | {} body coefficients checked per layout | {} shared scale bytes",
        setup,
        2 * f.pairs,
        f.scales
    );
    println!("Codes only | Three/Fold4 {} B | Bytes/Delta8 {} B | encode Bytes/Delta8/Fold4 {:.2}/{:.2}/{:.2} ms",f.code,a.code,encode_ns[1]as f64/1e6,encode_ns[2]as f64/1e6,encode_ns[3]as f64/1e6);
    println!(
        "Row differences | zero {:.2}% | within one {:.2}% | outside signed 4-bit {:.2}%",
        100. * f.same as f64 / f.pairs as f64,
        100. * f.small as f64 / f.pairs as f64,
        100. * f.wide as f64 / f.pairs as f64
    );
    let labels = [
        "tt32-old",
        "tt32-repeat",
        "stress",
        "tt33",
        "tt34",
        "other",
        "all",
    ];
    let mut groups: [Vec<&Case>; 6] = std::array::from_fn(|_| vec![]);
    for p in all {
        let stress = STRESS.contains(&p.label.as_str());
        let g = if p.set == "tt34" {
            4
        } else if p.set == "tt33" {
            3
        } else if p.set == "tt32-fresh" {
            1
        } else if (stress || p.set == "dev") && groups[0].len() < 3 {
            0
        } else if stress {
            2
        } else if mode == "full" {
            5
        } else {
            continue;
        };
        assert!(!p.p.is_empty() && p.limit > 0 && p.p.len() + p.limit <= 129);
        groups[g].push(p);
    }
    let counts = groups.each_ref().map(Vec::len);
    assert_eq!(&counts[..5], &[3, 3, 4, 3, 3]);
    let mut refs = vec![];
    let mut goldlog = String::from("group\tcase\tprompt\tlimit\tdense_ns\tteam_ns\tids\n");
    let (mut ds, mut ts, mut n) = (0., 0., 0usize);
    for (g, ps) in groups.iter().enumerate() {
        for a in references(l, ps.iter().copied()) {
            assert!(!a.gold.is_empty());
            ds += a.dense;
            ts += a.team;
            n += a.gold.len();
            writeln!(
                goldlog,
                "{}\t{}\t{:?}\t{}\t{}\t{}\t{:?}",
                labels[g],
                a.p.label,
                a.p.p,
                a.p.limit,
                (a.dense * 1e9).round() as u128,
                (a.team * 1e9).round() as u128,
                a.gold
            )
            .unwrap();
            refs.push((g, a));
        }
    }
    atomic(&out.join("references.tsv"), &goldlog);
    let starts = refs.len();
    let dense = n as f64 / ds;
    let team = n as f64 / ts;
    println!("TT34 | {starts} starts, 2 mirrored passes | {n} decisions per reference pass | Dense {:.1} TeamDense {:.1} | 400x {:.3} us",dense,team,2500./dense);
    let errors = audit34(l, head, &mut bands, &programs, &refs, out);
    let mut runs=String::from("group\tcase\tpass\torder\tarm\ttokens\ttotal_ns\tpre_ns\tbody_ns\thead_ns\tmatch\tfirst_error\trepeat_ok\tids\n");
    let mut sums = vec![vec![Sum34::default(); 4]; 7];
    let mut prior = vec![vec![vec![]; 4]; starts];
    let mut same34 = true;
    for pass in 0..2 {
        for step in 0..starts {
            let i = if pass == 0 { step } else { starts - step - 1 };
            let (g, r) = &refs[i];
            let mut answers: [Option<(usize, Result34)>; 4] = std::array::from_fn(|_| None);
            for slot in 0..4 {
                let m = (i + if pass == 0 { slot } else { 3 - slot }) % 4;
                let y = match m {
                    0 => decode34::<0>(l, head, &mut bands, &programs, r.p),
                    1 => decode34::<1>(l, head, &mut bands, &programs, r.p),
                    2 => decode34::<2>(l, head, &mut bands, &programs, r.p),
                    _ => decode34::<3>(l, head, &mut bands, &programs, r.p),
                };
                answers[m] = Some((slot, y));
            }
            let ctrl = &answers[0].as_ref().unwrap().1;
            for (m, item) in answers.iter().enumerate() {
                let (slot, z) = item.as_ref().unwrap();
                let correct = z.ids == r.gold;
                same34 &= z.ids == ctrl.ids;
                if pass == 0 {
                    prior[i][m] = z.ids.clone();
                }
                let repeat = z.ids == prior[i][m];
                let first = if correct {
                    0
                } else {
                    1 + z
                        .ids
                        .iter()
                        .zip(&r.gold)
                        .take_while(|(x, y)| x == y)
                        .count()
                };
                for index in [*g, 6] {
                    sums[index][m].add(pass, z, correct, ctrl.elapsed, repeat);
                }
                writeln!(
                    runs,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
                    labels[*g],
                    r.p.label,
                    pass + 1,
                    slot + 1,
                    NAMES34[m],
                    z.ids.len(),
                    z.elapsed,
                    z.pre,
                    z.body,
                    z.head,
                    correct as usize,
                    first,
                    repeat as usize,
                    z.ids
                )
                .unwrap();
            }
        }
    }
    atomic(&out.join("replies.tsv"), &runs);
    let mut log=String::from("group\tarm\tmatches\treplies\ttokens\ttok_s\tvs_three_time\tpass1_ns\tpass2_ns\twins_vs_three\tstable\tencode_ns\n");
    for (g, rows) in sums.iter().enumerate() {
        for (m, z) in rows.iter().enumerate() {
            if z.replies == 0 {
                continue;
            }
            writeln!(
                log,
                "{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.5}\t{}\t{}\t{}\t{}\t{}",
                labels[g],
                NAMES34[m],
                z.matched,
                z.replies,
                z.tok,
                z.rate(),
                rows[0].time() as f64 / z.time() as f64,
                z.ns[0],
                z.ns[1],
                z.wins,
                z.stable as usize,
                encode_ns[m]
            )
            .unwrap();
        }
    }
    atomic(&out.join("groups.tsv"), &log);
    let rows = &sums[6];
    let ctrl = &rows[0];
    let valid = errors == 0
        && same34
        && rows.iter().all(|z| {
            z.stable && z.replies == 2 * starts && z.matched == z.replies && z.tok == 2 * n
        });
    for (m, z) in rows.iter().enumerate() {
        let us = |ns: u128| ns as f64 / (1000. * z.tok as f64);
        println!("{:7} {:7.1} tok/s | {:.2}x Dense {:.2}x Team | {}/{} replies | pre/body/head {:.2}/{:.2}/{:.2} us",NAMES34[m],z.rate(),z.rate()/dense,z.rate()/team,z.matched,z.replies,us(z.pre),us(z.body),us(z.head));
    }
    println!(
        "Agreement gate {} | independent runs equal Three {} | 400x sample target {}",
        if valid { "PASS" } else { "FAIL" },
        same34,
        if valid && rows[2..].iter().any(|z| z.rate() >= 400. * dense) {
            "MET"
        } else {
            "NOT MET"
        }
    );
    if valid {
        for m in 1..=3 {
            let z = &rows[m];
            let [p, q] = compare34(ctrl, z);
            let win = z.ns[0] < ctrl.ns[0] && z.ns[1] < ctrl.ns[1];
            let saved = ctrl.time().saturating_sub(z.time());
            let cost = if win && saved > 0 {
                format!("{} tokens", (encode_ns[m] * z.tok as u128).div_ceil(saved))
            } else {
                "n/a".into()
            };
            println!(
                "{} vs Three | {:.3}x / {:.3}x | {}/{} paired wins | {} | encode break-even {}",
                NAMES34[m],
                p,
                q,
                z.wins,
                z.replies,
                if win {
                    "FASTER BOTH"
                } else {
                    "NO REPEATABLE WIN"
                },
                cost
            );
        }
        let [p, q] = compare34(&rows[1], &rows[2]);
        println!("Delta8 vs equal-size Bytes | {:.3}x / {:.3}x", p, q);
    } else {
        println!("No speed verdict. Inspect audit.tsv and replies.tsv for the first mismatch.");
    }
}
