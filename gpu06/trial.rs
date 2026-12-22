fn main() {
    let argv: Vec<_> = std::env::args().collect();
    assert_eq!(argv.len(),5);
    let out = Path::new(&argv[2]);
    vision::verify();
    let path = Path::new(&argv[1]);
    let m = gguf::Model::open(path).unwrap();
    let raw = fs::read(path).unwrap();
    let v = model::vocab(&raw);
    let all = prompts41(Path::new(&argv[3]), &v);
    let (l, _) = make_lab(&m, &v, &all);
    drop(v); drop(raw);
    let mut gpu = objc::rc::autoreleasepool(|| apple::Gpu::new(&l.dense,&l.head,&l.first));
    let mut detail = String::from("layout\tcase\tphase\tposition\tlayer\tkernel\tdevice_ns\twall_ns\n");
    let mut summary = String::from("layout\tkernel\tphase\tcalls\tdevice_ns\tus_per_call\tshare_pct\n");
    for layout in 0..3 {
        let name = ["GPU02-Q4","Context05","Flow05"][layout];
        let mut sums = [[0u128;15];2];
        let mut calls = [[0usize;15];2];
        let mut normal = 0u128;
        let mut normal_wall = 0u128;
        let mut emitted = 0usize;
        let mut split_wall = 0u128;
        for index in [0usize,16,31] {
            let src = &all[index];
            let c = Case { label: src.label.clone(), p: src.p.clone(), set: src.set, limit: src.limit.min(16) };
            drop(gpu.run(&c,layout,8,true));
            let baseline = gpu.run(&c,layout,8,true);
            assert!(baseline.device_ns>0);
            normal += baseline.device_ns; normal_wall += baseline.ns;
            emitted += baseline.ids.iter().filter(|&&id| id!=2).count();
            for (pos,layer,k,dev,wall) in gpu.dissect06(&c,layout,&baseline) {
                let phase = usize::from(pos+1>=c.p.len());
                sums[phase][k]+=dev; calls[phase][k]+=1; split_wall+=wall;
                writeln!(detail,"{name}\t{index}\t{}\t{pos}\t{layer}\t{}\t{dev}\t{wall}",["prefill","decode"][phase],apple::Gpu::kernel06(k)).unwrap();
            }
        }
        let total: u128 = sums.iter().flatten().sum();
        assert!(emitted>0 && total>0);
        println!("{name} | 3 requests | {emitted} emitted | GPU replay IDs and active KV bitwise PASS");
        println!("  normal wall/device {:.2}/{:.2} us/emitted | split device {:.2} us/emitted | split/normal device {:.3}x | split wall {:.2}s",normal_wall as f64/1000./emitted as f64,normal as f64/1000./emitted as f64,total as f64/1000./emitted as f64,total as f64/normal as f64,split_wall as f64/1e9);
        let mut rank: Vec<_> = (0..15).filter(|&k| calls[0][k]+calls[1][k]>0).collect();
        rank.sort_by_key(|&k| std::cmp::Reverse(sums[0][k]+sums[1][k]));
        for k in rank {
            let ns=sums[0][k]+sums[1][k];
            println!("  {:12} {:7.2} us/emitted | {:5.2}% split device | {} calls",apple::Gpu::kernel06(k),ns as f64/1000./emitted as f64,100.*ns as f64/total as f64,calls[0][k]+calls[1][k]);
            for phase in 0..2 { if calls[phase][k]>0 {
                writeln!(summary,"{name}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}",apple::Gpu::kernel06(k),["prefill","decode"][phase],calls[phase][k],sums[phase][k],sums[phase][k] as f64/1000./calls[phase][k] as f64,100.*sums[phase][k] as f64/total as f64).unwrap();
            }}
        }
        fs::write(out.join("kernels.tsv"),&detail).unwrap();
        fs::write(out.join("ranking.tsv"),&summary).unwrap();
    }
    println!("Split timings include per-command device overhead; not native kernel counters. No backend change.");
}
