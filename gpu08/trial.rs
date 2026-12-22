const METHODS08: [&str; 5] = ["Context05", "Orbit08", "FlatOrbit", "Bands08", "FlatBands"];
#[derive(Default)]
struct Stats08 {
    wall: [u128; 2],
    dev: [u128; 2],
    enc: u128,
    decisions: usize,
    emitted: usize,
    ok: usize,
    exact: usize,
    max_err: f32,
    missing: bool,
}
impl Stats08 {
    fn passes(&self, n: usize) -> bool {
        self.ok == n && self.exact == n && self.max_err <= 1e-3 && !self.missing && self.emitted > 0
    }
    fn ratios(&self, reference: &Self) -> ([f64; 2], [f64; 2]) {
        let div = |a: u128, b: u128| if b == 0 { 0.0 } else { a as f64 / b as f64 };
        (
            [0, 1].map(|i| div(reference.wall[i], self.wall[i])),
            [0, 1].map(|i| div(reference.dev[i], self.dev[i])),
        )
    }
}
fn main() {
    let argv: Vec<_> = std::env::args().collect();
    assert!(argv.len() == 5 && matches!(argv[4].as_str(), "audit" | "micro"));
    let out = Path::new(&argv[2]);
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    vision::verify();
    let path = field::Path08::fixed();
    let m = gguf::Model::open(Path::new(&argv[1])).unwrap();
    let raw = fs::read(&argv[1]).unwrap();
    let v = model::vocab(&raw);
    let all = prompts41(Path::new(&argv[3]), &v);
    let planes = pack::Planes::new(&Fused::new(&m).image02());
    println!(
        "GPU08 | 12 residual updates | {} packed Q4 blocks checked | {} B extra planes",
        planes.scales.len(),
        (planes.codes.len() + planes.scales.len()) * 4
    );
    if argv[4] == "audit" {
        println!("Rust algebra check only | Dense prefixes | independent caches | no GPU timing");
        check::run(&m, &all, out, &path);
        return;
    }
    if metal::Device::system_default().is_none() {
        eprintln!("GPU08 stopped | No Metal device exposed. Use Terminal on the Mac for micro. Use audit for the Rust algebra check.");
        std::process::exit(3);
    }
    let (mut lab, train) = make_lab(&m, &v, &all);
    drop(v);
    drop(raw);
    let mut gpu = objc::rc::autoreleasepool(|| {
        apple::Gpu::new(&lab.dense, &lab.head, &lab.first, &path, &planes)
    });
    drop(planes);
    let warm = Case {
        label: "warm".into(),
        p: train[0][..4].to_vec(),
        set: "cal",
        limit: 5,
    };
    let gold = reference(&mut lab, &warm, false).0;
    let mut active = Vec::new();
    let mut warm_bits = Vec::new();
    for method in [0usize, 3, 4, 1, 2] {
        if !gpu.available(method) {
            continue;
        }
        let test = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let r = gpu.run(&warm, method, 8, true);
            let state = gpu.bits(warm.p.len() + r.ids.len() - 1);
            (r, state)
        }));
        let name = METHODS08[method];
        let Ok((r, bits)) = test else {
            assert_ne!(method, 0, "Context05 failed");
            println!("{name} skipped | GPU warmup error");
            continue;
        };
        if method == 0 {
            assert_eq!(r.ids, gold, "Context05 warmup changed");
            warm_bits = bits.clone();
        }
        if r.ids != gold || bits != warm_bits {
            println!(
                "{name} rejected on warmup | IDs {} | KV and final state {}",
                r.ids == gold,
                bits == warm_bits
            );
            continue;
        }
        active.push(method);
    }
    assert!(
        active.iter().any(|&m| m == 1 || m == 3),
        "Neither rotating path passed warmup"
    );
    let selected = [0usize, 16, 31];
    println!("GPU only | 3 requests capped at 16 decisions | two mirrored passes | ordinary decision dispatches 45 / 4 / 33 (Context / Orbit / Bands)");
    let mut stats: [Stats08; 5] = Default::default();
    let mut rows=String::from("pass\tcase\tmethod\tprompt\temitted\tdecisions\twall_ns\tdevice_ns\tencode_ns\tsubmits\tdense_id_match\tmax_kv_abs\tcontext_bits_match\tids\n");
    let mut failed = [false; 5];
    for pass in 0..2 {
        for k in 0..selected.len() {
            let idx = if pass == 0 { k } else { selected.len() - 1 - k };
            let src = &all[selected[idx]];
            let c = Case {
                label: src.label.clone(),
                p: src.p.clone(),
                set: src.set,
                limit: src.limit.min(16),
            };
            let gold = reference(&mut lab, &c, false).0;
            let mut kv = Cache::new();
            for &id in c.p.iter().chain(gold.iter().take(gold.len() - 1)) {
                black_box(lab.dense.step(id, &mut kv));
            }
            let mut records = Vec::new();
            let mut snapshots: [Option<Vec<u32>>; 5] = Default::default();
            for j in 0..active.len() {
                let slot = if pass == 0 { j } else { active.len() - j - 1 };
                let method = active[(idx + slot) % active.len()];
                if failed[method] {
                    continue;
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let r = gpu.run(&c, method, 8, true);
                    let common = gold.iter().zip(&r.ids).take_while(|(a, b)| a == b).count();
                    let aligned = c.p.len() - 1 + (common + 1).min(r.ids.len()).min(gold.len());
                    let err = kv
                        .drift02(gpu.kv(), aligned)
                        .into_iter()
                        .fold(0f32, f32::max);
                    if r.ids == gold {
                        snapshots[method] = Some(gpu.bits(aligned));
                    }
                    (r, err)
                }));
                match result {
                    Ok((r, err)) => records.push((method, r, err)),
                    Err(_) => {
                        assert_ne!(method, 0, "Context05 run failed");
                        failed[method] = true;
                        println!(
                            "{} execution failed, continuing with other paths",
                            METHODS08[method]
                        );
                    }
                }
            }
            for (i, r, err) in records {
                let same = r.ids == gold;
                let bits = snapshots[i]
                    .as_ref()
                    .zip(snapshots[0].as_ref())
                    .is_some_and(|(a, b)| a == b);
                let n = r.ids.iter().filter(|&&t| t != 2).count();
                let s = &mut stats[i];
                s.wall[pass] += r.ns;
                s.dev[pass] += r.device_ns;
                s.enc += r.encode_ns;
                s.missing |= r.device_ns == 0;
                s.emitted += n;
                s.decisions += r.ids.len();
                s.ok += same as usize;
                s.exact += bits as usize;
                s.max_err = s.max_err.max(err);
                writeln!(
                    rows,
                    "{}\t{}\t{}\t{}\t{n}\t{}\t{}\t{}\t{}\t{}\t{same}\t{err:.6e}\t{bits}\t{:?}",
                    pass + 1,
                    c.label,
                    METHODS08[i],
                    c.p.len(),
                    r.ids.len(),
                    r.ns,
                    r.device_ns,
                    r.encode_ns,
                    r.commands,
                    r.ids
                )
                .unwrap();
            }
        }
        fs::write(out.join("replies.tsv"), &rows).unwrap();
    }
    let total = 2 * selected.len();
    let ctrl = &stats[0];
    for &i in &active {
        if failed[i] {
            continue;
        }
        let (wr, dr) = stats[i].ratios(ctrl);
        let s = &stats[i];
        let per = |v: u128| v as f64 / (1000. * s.emitted.max(1) as f64);
        let valid = s.passes(total) && ctrl.passes(total);
        let win = wr.iter().all(|&x| x >= 1.03) && dr.iter().all(|&x| x > 1.);
        let status = if !valid {
            "REJECT: audit/timestamps"
        } else if i == 0 {
            "CONTROL"
        } else if win {
            "ADVANCE sample"
        } else {
            "KEEP Context05"
        };
        println!("{:<10} {:7.1} tok/s | {}/{} replies | {}/{} exact KV+end | {:.2} us GPU/token | wall {:.3}/{:.3}x | device {:.3}/{:.3}x | {status}",METHODS08[i],1e6/per(s.wall.iter().sum()),s.ok,total,s.exact,total,per(s.dev.iter().sum()),wr[0],wr[1],dr[0],dr[1]);
    }
    for i in [1, 3] {
        if stats[i].passes(total) && stats[i + 1].passes(total) {
            let (w, d) = stats[i].ratios(&stats[i + 1]);
            println!(
                "{} vs flat geometry | wall {:.3}/{:.3}x | device {:.3}/{:.3}x",
                METHODS08[i], w[0], w[1], d[0], d[1]
            );
        }
    }
    println!("Rates include prefill and readback. Greedy GPU decoding only. No backend change.");
    assert!(ctrl.passes(total), "Invalid control");
    assert!(
        [1, 3].iter().any(|&m| stats[m].passes(total)),
        "No exact rotating GPU path on this sample"
    );
}
