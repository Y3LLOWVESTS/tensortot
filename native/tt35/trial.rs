// The timer measures each whole projection from a normalized input.
// Captures, diagnostics, table-builder selection and scalar audits are separate.
fn prep35<const B: usize>(xs: &[State], log: &mut String) -> Builder35 {
    let mut elapsed = [0u128; 2];
    for pass in 0..2 {
        for ix in 0..xs.len() {
            let i = if pass == 0 { ix } else { xs.len() - 1 - ix };
            let d = inputs35(&xs[i]);
            for slot in 0..2 {
                let j = (slot + i + pass) % 2;
                let which = [Builder35::Parallel, Builder35::Gray][j];
                let clock = Instant::now();
                let t = construct35::<B>(black_box(&d), which);
                black_box(&t);
                elapsed[j] += clock.elapsed().as_nanos();
            }
        }
    }
    let which = if elapsed[1] < elapsed[0] {
        Builder35::Gray
    } else {
        Builder35::Parallel
    };
    writeln!(
        log,
        "{}\t{}\t{}\t{}\t{}",
        if B == 32 { "Full16" } else { "Half8" },
        xs.len() * 2,
        elapsed[0],
        elapsed[1],
        which.label()
    )
    .unwrap();
    which
}
#[derive(Default)]
struct Costs35 {
    digit: u128,
    build: u128,
    lookup: u128,
}
fn costs35<const B: usize>(
    p: View35,
    x: &State,
    gold: &[f32; F],
    builder: Builder35,
    i: usize,
    sum: &mut Costs35,
) {
    let start = Instant::now();
    let q = inputs35(black_box(x));
    black_box(&q);
    let ready = Instant::now();
    let table = construct35::<B>(&q, builder);
    black_box(&table);
    let run = Instant::now();
    let out = apply35(p, &table);
    black_box(&out);
    let done = Instant::now();
    sum.digit += (ready - start).as_nanos();
    sum.build += (run - ready).as_nanos();
    sum.lookup += (done - run).as_nanos();
    bits35(gold, &out, "prebuilt", i);
}
#[derive(Clone, Copy, Default)]
struct Total35 {
    ns: [u128; 2],
    wins: usize,
    spend: u128,
}
impl Total35 {
    fn total(&self) -> u128 {
        self.ns[0] + self.ns[1]
    }
    fn qualifies(&self, base: &Self) -> bool {
        (0..2).all(|j| self.ns[j] * 100 <= base.ns[j] * 95)
    }
    fn us(&self) -> f64 {
        self.total() as f64 / (2. * N35 as f64 * 1000.)
    }
}
fn verdict35(t: &[Total35; 3], cost: &[Costs35; 2], e: &Eligibility35) -> String {
    let winner = (1..3)
        .filter(|&a| t[a].qualifies(&t[0]))
        .min_by_key(|&a| t[a].total());
    if let Some(i) = winner {
        let saving = t[0].total() - t[i].total();
        return format!("ADVANCE {} | >=5% less time on both passes | encode break-even {} projections | confirm on layer 5",ARMS35[i],(t[i].spend*(2*N35)as u128).div_ceil(saving));
    }
    let fast = (1..3).min_by_key(|&a| t[a].total()).unwrap();
    let c = &cost[fast - 1];
    let budget = t[0].total() as f64 * 0.95 / 2.;
    let eligible = e.blocks.iter().sum::<usize>() as f64 / (N35 * B35 * 3) as f64;
    // Optimistic screening only: assume all kernel time scales with
    // lookup count and a narrow lookup halves that cost. Ignore routing.
    let idealized = (c.digit + c.build) as f64 + c.lookup as f64 * (1. - 0.5 * eligible);
    let next = if idealized <= budget && eligible > 0. {
        "TT36 compact lookup may repay the gap"
    } else if (c.digit + c.lookup) as f64 <= budget {
        "profile palette construction before another lookup trial"
    } else {
        "prioritize TT37 handoff with Three"
    };
    format!("KEEP Three | neither palette saved 5% in both passes | {next}")
}
fn report35(
    out: &Path,
    w: &Matrix,
    prog: &Program35,
    xs: &[State],
    ids: &[usize],
    encode_ns: u128,
) {
    assert_eq!((xs.len(), ids.len()), (N35, N35));
    let view = prog.view();
    let mut e = Eligibility35::default();
    let mut expected = Vec::with_capacity(N35);
    for (i, x) in xs.iter().enumerate() {
        expected.push(audit35(w, prog, x, i, &mut e));
    }
    let mut builders_log = String::from("arm\tbuilds_each\tparallel_ns\tgray_ns\tchoice\n");
    let builders = [
        prep35::<32>(xs, &mut builders_log),
        prep35::<16>(xs, &mut builders_log),
    ];
    let mut costs = [Costs35::default(), Costs35::default()];
    for (i, x) in xs.iter().enumerate() {
        costs35::<32>(view, x, &expected[i], builders[0], i, &mut costs[0]);
        costs35::<16>(view, x, &expected[i], builders[1], i, &mut costs[1]);
    }
    for a in 0..3 {
        let y = run_arm35(a, w, view, &xs[0], &builders);
        bits35(&expected[0], &y, ARMS35[a], 0);
    }
    let mut samples = [[[0u128; 3]; N35]; 2];
    for pass in 0..2 {
        for k in 0..N35 {
            let i = if pass == 0 { k } else { N35 - 1 - k };
            let x = black_box(&xs[i]);
            for slot in 0..3 {
                let a = (i + if pass == 0 { slot } else { 2 - slot }) % 3;
                let start = Instant::now();
                let y = run_arm35(a, w, view, x, &builders);
                black_box(&y);
                let ns = start.elapsed().as_nanos();
                bits35(&expected[i], &y, ARMS35[a], i);
                assert!(ns > 0);
                samples[pass][i][a] = ns;
            }
        }
    }
    crate::team::set(false);
    let mut timings =
        String::from("pass\tfixture\ttraining_line\tfirst_arm\tthree_ns\tfull16_ns\thalf8_ns\n");
    let mut t = [Total35::default(); 3];
    for pass in 0..2 {
        for k in 0..N35 {
            let i = if pass == 0 { k } else { N35 - 1 - k };
            let ns = samples[pass][i];
            for j in 0..3 {
                t[j].ns[pass] += ns[j];
                t[j].wins += usize::from(ns[j] < ns[0]);
                if j != 0 {
                    t[j].spend = encode_ns;
                }
            }
            writeln!(
                timings,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                pass + 1,
                i,
                ids[i],
                ARMS35[(i + 2 * pass) % 3],
                ns[0],
                ns[1],
                ns[2]
            )
            .unwrap();
        }
    }
    let mut report=String::from("arm\tbuilder\tpass1_ns\tpass2_ns\tpaired_wins\tmean_us\tspeed1\tspeed2\tdiagnostic_digit_ns\tdiagnostic_build_ns\tdiagnostic_prebuilt_ns\ttable_bytes\tpromote\n");
    for j in 0..3 {
        let a = t[j];
        let ratios: [f64; 2] = std::array::from_fn(|k| t[0].ns[k] as f64 / a.ns[k] as f64);
        let (builder, cost, extra) = if j == 0 {
            (
                "native",
                String::from("NA\tNA\tNA"),
                String::from("four workers"),
            )
        } else {
            let c = &costs[j - 1];
            let div = N35 as f64 * 1000.;
            (
                builders[j - 1].label(),
                format!("{}\t{}\t{}", c.digit, c.build, c.lookup),
                format!(
                    "build {:.2} prebuilt {:.2} us | {}/{} wins",
                    c.build as f64 / div,
                    c.lookup as f64 / div,
                    a.wins,
                    2 * N35
                ),
            )
        };
        let bytes = [
            0,
            std::mem::size_of::<Tables35<32>>(),
            std::mem::size_of::<Tables35<16>>(),
        ][j];
        writeln!(
            report,
            "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.6}\t{:.6}\t{}\t{}\t{}",
            ARMS35[j],
            builder,
            a.ns[0],
            a.ns[1],
            a.wins,
            a.us(),
            ratios[0],
            ratios[1],
            cost,
            bytes,
            a.qualifies(&t[0])
        )
        .unwrap();
        println!(
            "{:<6} {:>8.3} us | {:.3}x / {:.3}x Three | {builder} | {extra}",
            ARMS35[j],
            a.us(),
            ratios[0],
            ratios[1]
        );
    }
    let mut audit=format!("metric\tvalue\ninverse_codes\t{}\nscale_words\t{}\ninteger_dots_per_palette\t{}\nscaled_rows_per_palette\t{}\ngated_outputs_per_palette_per_pass\t{}\ntotal_timed_calls\t{}\n",2*F*D,2*F*B35,N35*2*F*B35*3,N35*2*F,N35*F,6*N35);
    for j in 0..3 {
        writeln!(
            audit,
            "eligible_quartets_{}\t{}\neligible_blocks_{}\t{}",
            j, e.quartets[j], j, e.blocks[j]
        )
        .unwrap();
    }
    writeln!(
        audit,
        "quartets_per_digit\t{}\nblocks_per_digit\t{}\nall_three_eligible\t{}\nagreement\tPASS",
        N35 * B35 * 8,
        N35 * B35,
        e.together
    )
    .unwrap();
    writeln!(audit, "process_peak_rss_bytes\t{}", peak35()).unwrap();
    let eligible = e.blocks.iter().sum::<usize>();
    println!("Bit agreement PASS | {} integer dots per palette | compact eligibility {eligible}/{} digit blocks",N35*2*F*B35*3,N35*B35*3);
    fs::write(out.join("builders.tsv"), builders_log).unwrap();
    fs::write(out.join("samples.tsv"), timings).unwrap();
    fs::write(out.join("projection.tsv"), report).unwrap();
    fs::write(out.join("audit.tsv"), audit).unwrap();
    println!("{}", verdict35(&t, &costs, &e));
}
pub fn run35(path: &Path, out: &Path, cache: &Path, digest: &str) {
    let start = Instant::now();
    let gg = Model::open(path).unwrap();
    let prompts = prompts35(cache, &vocab(gg.raw35()));
    let mut net = Fused::new(&gg);
    net.keep_first();
    let w = &net.0.layers[0].gate;
    let compile = Instant::now();
    let prog = Program35::compile(w, digest);
    let encode_ns = compile.elapsed().as_nanos();
    let check = Instant::now();
    prog.verify(w);
    extreme35();
    let verify_ns = check.elapsed().as_nanos();
    net.pack_panels();
    crate::team::set(true);
    let mut kv = Cache::new();
    let mut xs = Vec::with_capacity(N35);
    let mut ids = Vec::with_capacity(N35);
    for (line, p) in prompts {
        let x = capture35(&net, &p, &mut kv);
        assert!(
            x.iter().all(|v| v.is_finite()),
            "nonfinite input on training line {line}"
        );
        xs.push(x);
        ids.push(line);
    }
    drop(kv);
    crate::team::set(false);
    let setup = start.elapsed().as_nanos();
    let info=format!("metric\tvalue\n{}encode_ns\t{}\nverify_ns\t{}\nsetup_including_capture_ns\t{}\nprepared_digits_bytes\t{}\nfixture_bytes\t{}\n",prog.header.summary(),encode_ns,verify_ns,setup,std::mem::size_of::<Input35>(),std::mem::size_of_val(&xs[..]));
    fs::write(out.join("layout.tsv"), info).unwrap();
    println!("TT35 | layer 0 gate/up | {N35} inputs x 2 passes | {} B codes | encode {:.2} ms | setup {:.2} s",prog.header.code_len,encode_ns as f64/1e6,setup as f64/1e9);
    crate::team::set(true);
    report35(out, &net.0.layers[0].gate, &prog, &xs, &ids, encode_ns);
}
