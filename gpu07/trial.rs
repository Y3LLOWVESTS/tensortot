const METHODS: [&str; 4] = ["GPU02-Q4", "Context05", "Pair07", "PairNorm07"];

#[derive(Default)]
struct Stats {
    wall: [u128; 2],
    device: [u128; 2],
    encode: u128,
    emitted: usize,
    decisions: usize,
    matched: usize,
    commands: usize,
    peak: f32,
    bitwise: usize,
    missing_time: bool,
}

fn active_bits(gpu: &apple::Gpu, n: usize) -> Vec<u32> {
    let kv = gpu.kv();
    let mut bits = Vec::with_capacity(2 * 6 * n * 288);
    for bank in 0..12 {
        let start = bank * 128 * 288;
        bits.extend(kv[start..start+n*288].iter().map(|x| x.to_bits()));
    }
    bits
}

fn main() {
    let argv: Vec<_> = std::env::args().collect();
    assert!(argv.len() == 5 && argv[4] == "micro");
    let out = Path::new(&argv[2]);
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    vision::verify();
    let tic = Instant::now();
    let path = Path::new(&argv[1]);
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let all = prompts41(Path::new(&argv[3]), &v);
    let (mut l, train) = make_lab(&m, &v, &all);
    drop(v);
    drop(raw);
    let mut gpu = objc::rc::autoreleasepool(|| apple::Gpu::new(&l.dense, &l.head, &l.first));
    let warm = Case { label: "warm".into(), p: train[0][..4].to_vec(), set: "cal", limit: 5 };
    let gold = reference(&mut l, &warm, false).0;
    for layout in 0..4 {
        let run = gpu.run(&warm, layout, 8, true);
        assert_eq!(run.ids, gold, "{} warmup IDs differ", METHODS[layout]);
    }
    let selected = [0usize,7,16,23,24,26,30,31];
    println!("Setup {:.2}s | 8 original requests | mirrored passes | GPU inference only; Dense untimed audit",tic.elapsed().as_secs_f64());

    let mut stats: [Stats; 4] = Default::default();
    let mut rows = String::from("pass\tcase\tmethod\tprompt\tdecisions\temitted\twall_ns\tdevice_ns\tencode_ns\tcommands\tmatch_dense\tmax_kv_error\tbitwise_context\tids\n");
    for pass in 0..2 {
        for step in 0..selected.len() {
            let index = if pass == 0 { step } else { selected.len()-1-step };
            let c = &all[selected[index]];
            let gold = reference(&mut l, c, false).0;
            let mut kv = Cache::new();
            for &t in c.p.iter().chain(gold.iter().take(gold.len()-1)) {
                black_box(l.dense.step(t, &mut kv));
            }
            let mut snapshots: [Option<Vec<u32>>;4] = Default::default();
            let mut records = Vec::new();
            for slot in 0..4 {
                let method = if pass == 0 { (index+slot)%4 } else { (index+3-slot)%4 };
                let run = gpu.run(c,method,8,true);
                let matched = run.ids == gold;
                let common = gold.iter().zip(&run.ids).take_while(|(a,b)| a==b).count();
                let aligned = c.p.len()-1+(common+1).min(run.ids.len()).min(gold.len());
                let peak = kv.drift02(gpu.kv(),aligned).into_iter().fold(0f32,f32::max);
                if matched {
                    snapshots[method] = Some(active_bits(&gpu, c.p.len()+gold.len()-1));
                }
                let emitted = run.ids.iter().filter(|&&id|id!=2).count();
                let s = &mut stats[method];
                s.wall[pass]+=run.ns;
                s.device[pass]+=run.device_ns;
                s.encode+=run.encode_ns;
                s.emitted+=emitted;
                s.decisions+=run.ids.len();
                s.matched+=matched as usize;
                s.commands+=run.commands;
                s.peak=s.peak.max(peak);
                s.missing_time|=run.device_ns==0;
                records.push((method,run,matched,emitted,peak));
            }
            for (method,run,matched,emitted,peak) in records {
                let exact = snapshots[method].as_ref().zip(snapshots[1].as_ref())
                    .map_or(false,|(a,b)|a==b);
                stats[method].bitwise+=exact as usize;
                writeln!(rows,"{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{}\t{:?}",
                    pass+1,c.label,METHODS[method],c.p.len(),run.ids.len(),emitted,run.ns,run.device_ns,
                    run.encode_ns,run.commands,matched,peak,exact,run.ids).unwrap();
            }
        }
        println!("Pass {} complete",pass+1);
        fs::write(out.join("replies.tsv"),&rows).unwrap();
    }
    let base = &stats[1];
    let total = 2*selected.len();
    let good = |s: &Stats| s.matched==total && s.peak<=1e-3 && !s.missing_time && s.emitted>0;
    for (i,s) in stats.iter().enumerate() {
        let wall = s.wall.iter().sum::<u128>();
        let dev = s.device.iter().sum::<u128>();
        let rate = s.emitted as f64*1e9/wall as f64;
        let per = |x:u128| x as f64/1000./s.emitted.max(1) as f64;
        let ratios = [0,1].map(|p|base.wall[p] as f64/s.wall[p] as f64);
        let device_ratios = [0,1].map(|p|base.device[p] as f64/s.device[p].max(1) as f64);
        let eligible = good(s) && good(base) && good(&stats[0]) && s.bitwise==total;
        let verdict = if i<2 { "CONTROL" }
            else if !eligible { "KEEP CONTEXT | audit/timing gate" }
            else if ratios.iter().all(|&x|x>=1.03) && device_ratios.iter().all(|&x|x>1.) { "ADVANCE GPU SAMPLE" }
            else {"KEEP CONTEXT"};
        println!("{:<11} {:8.1} tok/s | {}/{} Dense replies | {}/{} bitwise Context KV | {} emitted / {} decisions | max KV drift {:.3e}",METHODS[i],rate,s.matched,total,s.bitwise,total,s.emitted,s.decisions,s.peak);
        println!("  wall/device/encode {:.2}/{:.2}/{:.2} us/token | {} submits | wall vs Context {:.3}x/{:.3}x | device {:.3}x/{:.3}x | {}",per(wall),per(dev),per(s.encode),s.commands,ratios[0],ratios[1],device_ratios[0],device_ratios[1],verdict);
    }
    println!("All original weights retained; paired field is an extra benchmark copy. No backend change.");
}
