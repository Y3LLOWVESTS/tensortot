#![allow(dead_code)]
mod access;
mod blocks;
mod fit;
mod gguf;
mod paths;
mod verify;
mod vision;
mod model {
    include!("../baseline/model.rs");
    include!("fused.rs");
    include!("panel.rs");
}
mod head {
    include!("../baseline/projection.rs");
    include!("packed.rs");
}
include!("shared.rs");
use head::{Head, Packed};
use model::{Cache, Decoder, Fused, VOC};
use std::{env, fmt::Write as _, fs, path::Path, time::Instant};
fn best(s: &[f32]) -> usize {
    let mut id = 0;
    for i in 1..s.len() {
        if s[i] > s[id] {
            id = i
        }
    }
    id
}
fn refs(name: &str) -> Vec<usize> {
    let raw = fs::read_to_string(format!("baseline/{name}.ids")).unwrap();
    let ids: Vec<_> = raw
        .trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(|i| i.trim().parse().unwrap())
        .collect();
    assert_eq!(ids.len(), LIMIT);
    ids
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let out = Path::new(&args[2]);
    let m = gguf::Model::open(Path::new(&args[1])).unwrap();
    let w = m.get("output.weight").unwrap().data(&m);
    let mut h = Head::new(w);
    let base = Decoder::new(&m);
    let started = Instant::now();
    let d = Fused::new(&m);
    let mut fast = Packed::from_head(&h);
    println!(
        "TT03 setup including second decoder {:.2} ms",
        started.elapsed().as_secs_f64() * 1000.
    );
    let mut s = vec![0.; VOC];
    let mut samples = String::from("prompt\trep\torder\tarm\tcommitted\tprefill_ns\tdecode_ns\n");
    let mut elapsed = [0u128; 3];
    let mut phase = [0u128; 2];
    let vocab_bytes = fs::read(&args[1]).unwrap();
    let vocab = model::vocab(&vocab_bytes);
    match args[3].as_str() {
        "verify" => {
            verify::run(&d, &mut fast, out);
            return;
        }
        "field" => {
            vision::verify();
            fit::run(&d, &mut fast, vocab.as_slice(), out);
            return;
        }
        "decode" => {}
        _ => panic!("expected decode, field or verify"),
    }
    for (p, (name, ids)) in CASES.iter().enumerate() {
        let r = refs(name);
        for (what, v) in [("prompt", &ids[1..]), ("reply", &r[..])] {
            let t = v
                .iter()
                .map(|&i| vocab[i])
                .collect::<String>()
                .replace('▁', " ")
                .replace("<0x0A>", "\n");
            let bytes = if what == "prompt" {
                t.strip_prefix(' ').unwrap()
            } else {
                &t
            };
            fs::write(out.join(format!("{name}.{what}")), bytes).unwrap();
        }
        let mut a = Cache::new();
        let mut b = Cache::new();
        for (i, t) in ids.iter().chain(r.iter().take(LIMIT - 1)).enumerate() {
            let x = base.step(*t, &mut a);
            let y = d.step(*t, &mut b);
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits), "state {i}");
            if i + 1 >= ids.len() {
                h.apply(&x, true, &mut s);
                let id = fast.pick(&y);
                fast.verify(&h, &s);
                if *name == "boy" && i == ids.len() {
                    println!(
                        "boy decision 2 | logit(was)-logit(had) = {:.7}",
                        s[471] - s[750]
                    );
                }
                assert_eq!(best(&s), id);
                assert_eq!(id, r[i + 1 - ids.len()]);
            }
        }
        let mut local = [0u128; 3];
        for rep in 0..3 {
            for ord in 0..3 {
                let arm = (ord + rep + p) % 3;
                let mut kv = Cache::new();
                let mut pending = *ids.last().unwrap();
                let mut output = Vec::with_capacity(LIMIT);
                let step = |t, c: &mut Cache| {
                    if arm == 0 {
                        base.step(t, c)
                    } else {
                        d.step(t, c)
                    }
                };
                let start = Instant::now();
                for &v in &ids[..ids.len() - 1] {
                    std::hint::black_box(step(v, &mut kv));
                }
                let decode = Instant::now();
                for _ in 0..LIMIT {
                    let x = step(pending, &mut kv);
                    let id = if arm == 2 {
                        fast.pick(&x)
                    } else {
                        h.apply(&x, true, &mut s);
                        best(&s)
                    };
                    if id == 2 {
                        break;
                    }
                    output.push(id);
                    pending = id;
                }
                let ns = decode.elapsed().as_nanos();
                assert_eq!(output, r);
                local[arm] += ns;
                writeln!(
                    samples,
                    "{name}\t{}\t{}\t{}\t{}\t{}\t{ns}",
                    rep + 1,
                    ord + 1,
                    ["tt02", "fused", "tt03"][arm],
                    output.len(),
                    (decode - start).as_nanos()
                )
                .unwrap();
            }
        }
        println!(
            "{name} TT02 {:.2} fused {:.2} TT03 {:.2}",
            192e9 / local[0] as f64,
            192e9 / local[1] as f64,
            192e9 / local[2] as f64
        );
        for j in 0..3 {
            elapsed[j] += local[j];
        }
        let mut kv = Cache::new();
        for &v in &ids[..ids.len() - 1] {
            d.step(v, &mut kv);
        }
        let mut t = *ids.last().unwrap();
        for goal in r {
            let start = Instant::now();
            let x = d.step(t, &mut kv);
            let mid = Instant::now();
            t = fast.pick(&x);
            phase[1] += mid.elapsed().as_nanos();
            phase[0] += (mid - start).as_nanos();
            assert_eq!(goal, t);
        }
    }
    fs::write(out.join("decode.tsv"), samples).unwrap();
    println!("576 tokens/arm | TT02 {:.2} fused {:.2} TT03 {:.2} tok/s | {:.3}x | 6144000 scores bit-equal + IDs PASS",576e9/elapsed[0] as f64,576e9/elapsed[1] as f64,576e9/elapsed[2] as f64,elapsed[0] as f64/elapsed[2] as f64);
    println!(
        "Separate TT03 profile (us/token) body {:.1} head+pick {:.1}",
        phase[0] as f64 / 192000.,
        phase[1] as f64 / 192000.
    );
}
