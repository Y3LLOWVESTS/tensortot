use super::*;
fn prompt(d: &Fused, p: &[usize], expand: bool) -> Cache {
    let mut kv = Cache::new();
    for &id in &p[..p.len() - 1] {
        if expand {
            d.expanded(id, &mut kv);
        } else {
            d.step(id, &mut kv);
        }
    }
    kv
}
fn propose(history: &[usize], cap: usize) -> Vec<usize> {
    for k in (2..=history.len().min(6)).rev() {
        if let Some(i) = history[..history.len() - 1]
            .windows(k)
            .rposition(|p| p == &history[history.len() - k..])
        {
            return history[i + k..]
                .iter()
                .copied()
                .take(cap)
                .take_while(|&v| v != 2)
                .collect();
        }
    }
    vec![]
}
fn decode(
    d: &Fused,
    h: &mut Packed,
    kv: &mut Cache,
    history: &mut Vec<usize>,
    arm: usize,
    scratch: &mut [f32],
) -> [usize; 3] {
    let start = history.len();
    let mut info = [0; 3];
    while history.len() < start + LIMIT {
        let pending = *history.last().unwrap();
        let available = start + LIMIT - history.len();
        let draft = if arm == 3 {
            propose(history, 8.min(available - 1))
        } else {
            vec![]
        };
        if draft.len() < 3 {
            let y = if arm == 2 {
                d.expanded(pending, kv)
            } else {
                d.step(pending, kv)
            };
            let id = if arm == 0 { h.pick(&y) } else { h.quick(&y) };
            if id == 2 {
                break;
            }
            history.push(id);
            continue;
        }
        info[0] += 1;
        info[1] += draft.len();
        let mut input = vec![pending];
        input.extend(&draft);
        let states = d.verify_batch(&input, kv);
        let mut ids = [0; 9];
        h.joint(&states, scratch, &mut ids[..input.len()], false);
        for j in 0..input.len() {
            if ids[j] == 2 {
                return info;
            }
            history.push(ids[j]);
            if draft.get(j) != Some(&ids[j]) {
                break;
            }
            info[2] += 1;
        }
        kv.rewind(history.len() - 1);
    }
    info
}
pub fn run(m: &gguf::Model, d: &Fused, h: &mut Packed, head: &mut Head, out: &Path) {
    let t = Instant::now();
    let mut larger = Fused::new(m);
    let size = larger.unpack();
    let prep = t.elapsed().as_secs_f64() * 1e3;
    let mut tab =
        String::from("prompt\trep\torder\tarm\ttokens\tns\tdraft_rounds\tproposed\taccepted\n");
    let mut sums = [0u128; 4];
    let mut ratios: [Vec<f64>; 3] = std::array::from_fn(|_| vec![]);
    let mut scratch = vec![0.; 4 * h.scores.len()];
    let mut screen = [0; 3];
    let mut n = 0;
    let mut stats = [0; 3];
    let mut near = 0.;
    let mut full = vec![0.; VOC];
    let arms = ["tt03", "fast_pick", "byte_body", "suffix"];
    for (case, (name, p)) in CASES.into_iter().enumerate() {
        let truth = refs(name);
        let mut a = prompt(d, p, false);
        let mut b = prompt(&larger, p, true);
        let mut pending = *p.last().unwrap();
        for (i, &goal) in truth.iter().enumerate() {
            let x = d.step(pending, &mut a);
            let y = larger.expanded(pending, &mut b);
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            head.apply(&x, true, &mut full);
            assert_eq!(h.quick(&y), goal);
            h.verify(head, &full);
            assert_eq!(best(&full), goal);
            if name == "boy" && i == 1 {
                near = full[471] - full[750];
            }
            if i % 8 == 0 {
                let v = head.screen(&x, &h.scores);
                for j in 0..3 {
                    screen[j] += v[j];
                }
                n += h.scores.len();
            }
            pending = goal;
        }
        let mut warm = prompt(d, p, false);
        let mut r = p.to_vec();
        decode(d, h, &mut warm, &mut r, 3, &mut scratch);
        assert_eq!(&r[p.len()..], truth);
        for rep in 0..4 {
            let mut ns = [0; 4];
            for order in 0..4 {
                let arm = (rep + case + order) % 4;
                let dec = if arm == 2 { &larger } else { d };
                let mut kv = prompt(dec, p, arm == 2);
                let mut history = p.to_vec();
                history.reserve(LIMIT);
                let start = Instant::now();
                let info = decode(dec, h, &mut kv, &mut history, arm, &mut scratch);
                ns[arm] = start.elapsed().as_nanos();
                assert_eq!(&history[p.len()..], truth, "{name} {}", arms[arm]);
                sums[arm] += ns[arm];
                for k in 0..3 {
                    stats[k] += info[k];
                }
                writeln!(
                    tab,
                    "{name}\t{rep}\t{order}\t{}\t{LIMIT}\t{}\t{}\t{}\t{}",
                    arms[arm], ns[arm], info[0], info[1], info[2]
                )
                .unwrap();
            }
            for i in 1..4 {
                ratios[i - 1].push(ns[0] as f64 / ns[i] as f64);
            }
        }
    }
    fs::write(out.join("decode.tsv"), tab).unwrap();
    let rate = sums.map(|s| 768e9 / s as f64);
    println!("Exact 768 tokens/arm | TT03 {:.1} fast-pick {:.1} byte-body {:.1} suffix {:.1} tok/s | 6144000 bit-equal scores + IDs PASS",rate[0],rate[1],rate[2],rate[3]);
    let med = ratios.map(|mut v| {
        v.sort_by(f64::total_cmp);
        (v[5] + v[6]) / 2.
    });
    println!("Paired median vs TT03 {:.3}x / {:.3}x / {:.3}x | suffix accepted {}/{} in {} rounds | boy gap {near:.6}",med[0],med[1],med[2],stats[2],stats[1],stats[0]);
    let mut report = format!(
        "byte_body_bytes={size} packed_plus_scales_bytes={} setup_incl_decoder_ms={prep:.3}\n",
        size / 36 * 22
    );
    for (i, j) in [0, 6, 8].into_iter().enumerate() {
        writeln!(
            report,
            "prefix={j} rows={} of {n} upper_saved_code_pct={:.4}",
            screen[i],
            100. * screen[i] as f64 * (9 - j) as f64 / (9 * n) as f64
        )
        .unwrap();
    }
    fs::write(out.join("head.txt"), report).unwrap();
    println!("Body +{} bytes, setup {prep:.1} ms | free incumbent rows excludable after 0/6/8 blocks {:.2}% / {:.2}% / {:.2}%",size-size/36*22,100.*screen[0] as f64/n as f64,100.*screen[1] as f64/n as f64,100.*screen[2] as f64/n as f64);
    verifier(d, h, &mut scratch, out);
}
fn verifier(d: &Fused, h: &mut Packed, scratch: &mut [f32], out: &Path) {
    let mut log = String::from("prompt\tdepth\trep\tserial_ns\tbatch_ns\tjoint_ns\n");
    let mut sums = [0u128; 3];
    for (c, (name, p)) in CASES.into_iter().enumerate() {
        let truth = refs(name);
        let mut stream = p.to_vec();
        stream.extend(&truth);
        for delta in [0, 24] {
            let depth = p.len() - 1 + delta;
            let mut kv = prompt(d, &stream[..=depth], false);
            let input = &stream[depth..depth + 17];
            let goal = &truth[delta..delta + 17];
            let mut ids = [0; 17];
            let states = d.verify_batch(input, &mut kv);
            h.joint(&states, scratch, &mut ids, true);
            assert_eq!(ids, goal);
            kv.rewind(depth);
            for (&t, s) in input.iter().zip(&states) {
                assert_eq!(d.step(t, &mut kv).map(f32::to_bits), s.map(f32::to_bits));
            }
            let mut wrong = input.to_vec();
            wrong[9] = (wrong[9] + 1) % VOC;
            kv.rewind(depth);
            let x = d.verify_batch(&wrong, &mut kv);
            h.joint(&x, scratch, &mut ids, false);
            assert_eq!(ids[..9], goal[..9]);
            assert_ne!(ids[8], wrong[9]);
            kv.rewind(depth + 9);
            for j in 9..17 {
                assert_eq!(h.pick(&d.step(input[j], &mut kv)), goal[j]);
            }
            for rep in 0..3 {
                let mut ns = [0; 3];
                for o in 0..3 {
                    let a = (o + rep + c + delta / 24) % 3;
                    kv.rewind(depth);
                    let t = Instant::now();
                    if a == 0 {
                        let mut pending = input[0];
                        for id in &mut ids {
                            pending = h.pick(&d.step(pending, &mut kv));
                            *id = pending;
                        }
                    } else {
                        let states = d.verify_batch(input, &mut kv);
                        if a == 1 {
                            for (id, x) in ids.iter_mut().zip(&states) {
                                *id = h.pick(x);
                            }
                        } else {
                            h.joint(&states, scratch, &mut ids, false);
                        }
                    }
                    ns[a] = t.elapsed().as_nanos();
                    assert_eq!(ids, goal);
                    sums[a] += ns[a];
                }
                writeln!(
                    log,
                    "{name}\t{depth}\t{rep}\t{}\t{}\t{}",
                    ns[0], ns[1], ns[2]
                )
                .unwrap();
            }
        }
    }
    fs::write(out.join("verify.tsv"), log).unwrap();
    println!("Ideal m=16 only | previous {:.3}x joint {:.3}x vs serial | joint 10x budget {:+.2} ms | rollback PASS",sums[0] as f64/sums[1] as f64,sums[0] as f64/sums[2] as f64,(sums[0] as f64/10.-sums[2] as f64)/18e6);
}
