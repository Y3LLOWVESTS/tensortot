use crate::{
    fs,
    head::Packed,
    model::{Cache, Fused},
    refs, Instant, Path, CASES,
};
use std::fmt::Write;
pub fn run(d: &Fused, h: &mut Packed, out: &Path) {
    let mut tsv = String::from("case\tdepth\tm\trep\tserial_ns\tverify_ns\n");
    for m in [4, 8, 16, 32] {
        let n = m + 1;
        let mut sum = [0u128; 2];
        for (case, (name, prompt)) in CASES.iter().enumerate() {
            let truth = refs(name);
            let mut stream = prompt.to_vec();
            stream.extend(&truth);
            let mut kv = Cache::new();
            for delta in [0, 24] {
                kv.rewind(0);
                let depth = prompt.len() - 1 + delta;
                for &id in &stream[..depth] {
                    d.step(id, &mut kv);
                }
                let input = &stream[depth..depth + n];
                let goal = &truth[delta..delta + n];
                let states = d.verify_batch(input, &mut kv);
                kv.rewind(depth);
                for i in 0..n {
                    let answer = d.step(input[i], &mut kv);
                    assert_eq!(states[i].map(f32::to_bits), answer.map(f32::to_bits));
                    assert_eq!(h.pick(&answer), goal[i]);
                }
                let j = m / 2;
                let mut wrong = input.to_vec();
                wrong[j + 1] = (wrong[j + 1] + 1) % 32000;
                kv.rewind(depth);
                let revised = d.verify_batch(&wrong, &mut kv);
                for i in 0..=j {
                    assert_eq!(h.pick(&revised[i]), goal[i]);
                }
                kv.rewind(depth + j + 1);
                assert_eq!(h.pick(&d.step(goal[j], &mut kv)), goal[j + 1]);
                let mut ids = vec![0; n];
                for rep in 0..3 {
                    let mut pair = [0; 2];
                    for ord in 0..2 {
                        let arm = (ord + rep + case + delta / 24) % 2;
                        kv.rewind(depth);
                        let start = Instant::now();
                        if arm == 0 {
                            let mut pending = input[0];
                            for id in &mut ids {
                                pending = h.pick(&d.step(pending, &mut kv));
                                *id = pending;
                            }
                        } else {
                            let batch = d.verify_batch(input, &mut kv);
                            for (id, y) in ids.iter_mut().zip(&batch) {
                                *id = h.pick(y);
                            }
                        }
                        pair[arm] = start.elapsed().as_nanos();
                        assert_eq!(ids, goal);
                        sum[arm] += pair[arm];
                    }
                    writeln!(
                        tsv,
                        "{name}\t{depth}\t{m}\t{}\t{}\t{}",
                        rep + 1,
                        pair[0],
                        pair[1]
                    )
                    .unwrap();
                }
            }
        }
        let serial = sum[0] as f64 / 18e6;
        let verify = sum[1] as f64 / 18e6;
        println!("m={m} positions={n} serial_ms={serial:.3} verify_ms={verify:.3} free_perfect_x={:.3} budget10_ms={:.3}",serial/verify,serial/10.-verify);
    }
    fs::write(out.join("verify.tsv"), tsv).unwrap();
    println!("all states, greedy IDs and rollback PASS | oracle only");
}
