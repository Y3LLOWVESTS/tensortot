#![allow(dead_code)]
#[path = "../../src/blocks.rs"]
mod blocks;
#[path = "../../src/gguf.rs"]
mod gguf;
mod model {
    include!("../tt04/baseline/model.rs");
    include!("../tt04/src/fused.rs");
    fn project_mode<const M: usize, const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
        assert_eq!(M, 0);
        mul(w, x)
    }
    include!("probe/trace.rs");
    impl Cache {
        pub fn reset(&mut self, n: usize) {
            self.pos = n;
        }
        pub fn index(&self) -> usize {
            self.pos
        }
    }
    impl Fused<'_> {
        pub fn lens(&self, id: usize, kv: &mut Cache, w: usize, l: usize) -> [State; 7] {
            self.0.trace(id, kv, w, l)
        }
    }
}
mod head {
    include!("../tt04/baseline/projection.rs");
}
include!("../tt04/src/shared.rs");
use std::{env, fmt::Write as _, fs, path::Path};
fn main() {
    let args: Vec<_> = env::args().collect();
    let m = gguf::Model::open(Path::new(&args[1])).unwrap();
    let raw = fs::read(&args[1]).unwrap();
    let v = model::vocab(&raw);
    let d = model::Fused::new(&m);
    let mut h = head::Head::new(m.get("output.weight").unwrap().data(&m));
    let mut scores = vec![0f32; 32000];
    let mut out=String::from("case\tstep\twinning_id\tmargin\tlayer1\tlayer2\tlayer3\tlayer4\tlayer5\tlayer6\tbefore_ff6\tw1\tw2\tw4\tw8\tw16\tself1\tself2\tself3\tself4\tself5\tself6\n");
    let mut hits = [0; 18];
    for (name, p) in CASES {
        let mut kv = model::Cache::new();
        for &id in &p[..p.len() - 1] {
            d.step(id, &mut kv);
        }
        let mut t = *p.last().unwrap();
        for step in 1..=8 {
            let mut lens = Vec::new();
            let pos = kv.index();
            let stages = d.lens(t, &mut kv, 128, 6);
            lens.extend(stages);
            for w in [1, 2, 4, 8, 16] {
                kv.reset(pos);
                lens.push(d.lens(t, &mut kv, w, 6)[5]);
            }
            for l in 0..6 {
                kv.reset(pos);
                lens.push(d.lens(t, &mut kv, 1, l)[5]);
            }
            kv.reset(pos);
            let exact = d.step(t, &mut kv);
            assert_eq!(exact.map(f32::to_bits), stages[5].map(f32::to_bits));
            let mut winner = |y: &model::State| {
                h.apply(y, true, &mut scores);
                let mut a = 0;
                let mut b = f32::NEG_INFINITY;
                for i in 1..scores.len() {
                    if scores[i] > scores[a] {
                        b = scores[a];
                        a = i;
                    } else {
                        b = b.max(scores[i]);
                    }
                }
                (a, scores[a] - b)
            };
            let (id, g) = winner(&exact);
            write!(out, "{name}\t{step}\t{id}\t{g:.6}").unwrap();
            let mut names = Vec::new();
            for (j, y) in lens.iter().enumerate() {
                let guess = winner(y).0;
                hits[j] += (guess == id) as usize;
                write!(out, "\t{guess}").unwrap();
                if j < 7 {
                    names.push(v[guess]);
                }
            }
            if step == 1 {
                println!(
                    "{name} | layers {:?} | before last FFN {:?} | margin {g:.3}",
                    &names[..6],
                    names[6]
                );
            }
            out.push('\n');
            t = id;
            if t == 2 {
                break;
            }
        }
    }
    println!(
        "24 decisions | layers {:?} | before last FFN {} | windows {:?} | self only per layer {:?}",
        &hits[..6],
        hits[6],
        &hits[7..12],
        &hits[12..]
    );
    fs::write(Path::new(&args[2]).join("probe.tsv"), out).unwrap();
}
