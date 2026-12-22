const METHODS: [&str; 5] = ["Dense", "CPU-Flow", "GPU02-Q4", "Context05", "Flow05"];
#[derive(Default)]
struct Stats {
    ns: [u128; 2],
    emitted: usize,
    ids: usize,
    matched: usize,
    commands: usize,
    dev: u128,
    enc: u128,
    missing: bool,
    drift: [f32; 6],
    positions: usize,
    first: String,
    hot_hits: usize,
}
impl Stats {
    fn rate(&self) -> f64 {
        self.emitted as f64 * 1e9 / self.ns.iter().sum::<u128>() as f64
    }
    fn good(&self, n: usize) -> bool {
        self.matched == n && self.drift.into_iter().all(|x| x <= 1e-3)
    }
}
fn main() {
    let argv: Vec<_> = std::env::args().collect();
    assert!(
        argv.len() == 5 && matches!(argv[4].as_str(), "micro" | "full"),
        "Use bash scripts/gpu05.sh micro"
    );
    let out = Path::new(&argv[2]);
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    vision::verify();
    let tic = Instant::now();
    let path = Path::new(&argv[1]);
    let m = gguf::Model::open(path).unwrap();
    model::Fused::new(&m).relay_check05();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let mut all = prompts41(Path::new(&argv[3]), &v);
    let (mut l, train) = make_lab(&m, &v, &all);
    drop(v);
    drop(raw);
    let plan = Plan {
        layers: [1; 6],
        tags: false,
        prefill: true,
        head: true,
    };
    let warm = Case {
        label: "warm".into(),
        p: train[0][..4].to_vec(),
        set: "cal",
        limit: 5,
    };
    if argv[4] == "micro" {
        let mut i = 0;
        all.retain(|_| {
            let keep = [0, 7, 16, 23, 24, 26, 30, 31].contains(&i);
            i += 1;
            keep
        });
    }
    let cases = 2 * all.len();
    let mut gpu = objc::rc::autoreleasepool(|| apple::Gpu::new(&l.dense, &l.head, &l.first));
    println!(
        "Setup {:.2}s | {} starts at original limits | mirrored passes | batch one",
        tic.elapsed().as_secs_f64(),
        all.len()
    );
    let gold = reference(&mut l, &warm, false).0;
    drop(decode::<2>(&mut l, &warm, &plan));
    for layout in 0..3 {
        drop(gpu.run(&warm, layout, 8, true));
        let one = gpu.run(&warm, layout, 1, true);
        let eight = gpu.run(&warm, layout, 8, true);
        assert_eq!(
            one.ids, eight.ids,
            "Chunk-dependent decisions on calibration"
        );
        let profile = gpu.profile(&warm, layout, &eight);
        println!("{} calibration | 1 vs 8 positions per submit {:.0}/{:.0} us per request | split device body/head {profile} | Dense agreement {}",METHODS[layout+2],one.ns as f64/1e3,eight.ns as f64/1e3,eight.ids==gold);
    }
    let mut stats: [Stats; 5] = Default::default();
    let mut rows=String::from("pass\tcase\tset\tmethod\tprompt\tlimit\tdecisions\temitted\twall_ns\tdevice_ns\tencode_ns\tsubmits\tcomplete\tfirst_diff_1based\tcommon_input_positions\tkv_max_by_layer\tids\n");
    let mut fixed: Vec<Vec<usize>> = vec![vec![]; all.len()];
    for pass in 0..2 {
        for k in 0..all.len() {
            let index = if pass == 0 { k } else { all.len() - 1 - k };
            let c = &all[index];
            let (gold, elapsed) = reference(&mut l, c, false);
            if pass == 0 {
                fixed[index] = gold.clone()
            } else {
                assert_eq!(fixed[index], gold, "Dense repeat {}", c.label)
            }
            let mut kv = Cache::new();
            for &t in c.p.iter().chain(gold.iter().take(gold.len() - 1)) {
                black_box(l.dense.step(t, &mut kv));
            }
            for slot in 0..5 {
                let method = if slot == 0 {
                    0
                } else if pass == 0 {
                    1 + (index + slot - 1) % 4
                } else {
                    1 + (index + 4 - slot) % 4
                };
                let s = &mut stats[method];
                let (ids, ns, dev, enc, cmd) = match method {
                    0 => (gold.clone(), elapsed, 0, 0, 0),
                    1 => {
                        let r = decode::<2>(&mut l, c, &plan);
                        (r.ids, r.all, 0, 0, 0)
                    }
                    _ => {
                        let r = gpu.run(c, method - 2, 8, pass == 0);
                        s.hot_hits += r.hot_hits;
                        (r.ids, r.ns, r.device_ns, r.encode_ns, r.commands)
                    }
                };
                let common = gold.iter().zip(&ids).take_while(|(a, b)| a == b).count();
                let matched = ids == gold;
                let aligned = c.p.len() - 1 + (common + 1).min(ids.len()).min(gold.len());
                let mut drift = [0f32; 6];
                if method >= 2 {
                    drift = kv.drift02(gpu.kv(), aligned);
                    for (a, b) in s.drift.iter_mut().zip(drift) {
                        *a = a.max(b);
                    }
                    s.positions += aligned;
                    s.missing |= dev == 0;
                }
                if !matched && s.first.is_empty() {
                    s.first = format!(
                        "{} at decision {} | Dense {:?} got {:?}",
                        c.label,
                        common + 1,
                        gold.get(common),
                        ids.get(common)
                    );
                }
                let emitted = ids.iter().filter(|&&t| t != 2).count();
                s.matched += matched as usize;
                s.ns[pass] += ns;
                s.emitted += emitted;
                s.ids += ids.len();
                s.commands += cmd;
                s.dev += dev;
                s.enc += enc;
                writeln!(
                    rows,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:?}",
                    pass + 1,
                    c.label,
                    c.set,
                    METHODS[method],
                    c.p.len(),
                    c.limit,
                    ids.len(),
                    emitted,
                    ns,
                    dev,
                    enc,
                    cmd,
                    matched,
                    if matched { 0 } else { common + 1 },
                    aligned,
                    drift,
                    ids
                )
                .unwrap();
            }
        }
        println!(
            "Pass {} complete | {} requests per method",
            pass + 1,
            all.len()
        );
        fs::write(out.join("replies.tsv"), &rows).unwrap();
    }
    let flow = &stats[1];
    let goal = 10. * flow.rate();
    assert!(goal > 0.);
    println!("Wall includes prompt, generation and readback | excludes EOS from token count | 10x Flow {:.1} tok/s ({:.2} us/token)",goal,1e6/goal);
    for (i, s) in stats.iter().enumerate() {
        println!("{:<10} {:9.1} tok/s | {:.4}x Flow | {}/{} complete vs Dense | {} emitted / {} decisions",METHODS[i],s.rate(),s.rate()/flow.rate(),s.matched,cases,s.emitted,s.ids);
        if !s.first.is_empty() {
            println!("  First difference {}", s.first)
        }
        if i < 2 {
            continue;
        }
        let us = |n: u128| n as f64 / 1e3 / s.emitted.max(1) as f64;
        let device = if s.missing {
            "n/a".to_string()
        } else {
            format!("{:.2}", us(s.dev))
        };
        let peak = s.drift.into_iter().fold(0f32, f32::max);
        println!("  Wall/device/encode {:.2}/{}/{:.2} us per emitted token | {} submits | {} aligned KV positions x6 | max |diff| {:.3e}",us(s.ns[0]+s.ns[1]),device,us(s.enc),s.commands,s.positions,peak);
        let base = &stats[2];
        let gain = [0, 1].map(|p| base.ns[p] as f64 / s.ns[p] as f64);
        let ok = s.good(cases) && flow.good(cases) && base.good(cases);
        println!(
            "  vs GPU02 {:.3}x / {:.3}x | hot QKV hits {} | {}",
            gain[0],
            gain[1],
            s.hot_hits,
            if !ok {
                "FAIL agreement"
            } else if gain.iter().all(|&x| x >= 1.03) {
                "ADVANCE GPU sample"
            } else {
                "KEEP GPU02"
            }
        );
        let ratios = [0, 1].map(|p| flow.ns[p] as f64 / s.ns[p] as f64);
        let verdict = if !ok {
            "FAIL agreement"
        } else if ratios.iter().all(|&x| x >= 10.) {
            "10x SAMPLE PASS"
        } else if ratios.iter().all(|&x| x > 1.) {
            "BEATS FLOW | below 10x"
        } else {
            "KEEP CPU"
        };
        println!(
            "  Pass wall ratios {:.4}x / {:.4}x | {}",
            ratios[0], ratios[1], verdict
        );
    }
    let relay = [0, 1].map(|p| stats[3].ns[p] as f64 / stats[4].ns[p] as f64);
    println!(
        "Flow05 vs Context05 | relay wall ratios {:.3}x / {:.3}x | {}",
        relay[0],
        relay[1],
        if stats[3].good(cases) && stats[4].good(cases) {
            "sample agreement"
        } else {
            "diagnostic only"
        }
    );
    println!("Measured sample only | no backend change");
}
