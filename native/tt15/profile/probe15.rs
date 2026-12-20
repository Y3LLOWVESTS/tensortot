#![allow(dead_code)]
#[path = "../../../src/blocks.rs"]
mod blocks;
#[path = "../../../src/gguf.rs"]
mod gguf;
fn split<F: Fn(usize, &mut [f32])>(a: &mut [f32], f: F) {
    f(0, a);
}
mod head {
    include!("../../tt04/baseline/projection.rs");
}
mod model {
    include!("../../tt04/baseline/model.rs");
    #[derive(Clone, Default)]
    struct Motion15 {
        transitions: usize,
        same: usize,
        blocks: usize,
        sq: f64,
        diff: f64,
        parallel: f64,
    }
    impl Motion15 {
        fn add(&mut self, a: &State, b: &State) {
            self.transitions += 1;
            let mut aa = 0.;
            let mut ab = 0.;
            let mut bb = 0.;
            for (x, y) in a.chunks_exact(32).zip(b.chunks_exact(32)) {
                let mut n = 0;
                for (&i, &j) in x.iter().zip(y) {
                    if i.to_bits() == j.to_bits() {
                        n += 1;
                    }
                    let (u, v) = (i as f64, j as f64);
                    aa += u * u;
                    ab += u * v;
                    bb += v * v;
                    self.diff += (u - v) * (u - v);
                }
                self.same += n;
                self.blocks += (n == 32) as usize;
            }
            self.sq += bb;
            if aa > 0. {
                self.parallel += ab * ab / aa;
            }
        }
    }
    impl Decoder<'_> {
        pub fn structure15(
            &self,
            h: &mut crate::head::Head,
            out: &std::path::Path,
            starts: &[Vec<usize>],
        ) {
            use std::fmt::Write as _;
            let mut logits = vec![0.; VOC];
            let mut moves = vec![Motion15::default(); 2 * L + 1];
            for p in starts.iter().take(6) {
                let mut c = Cache::new();
                let (&mut_id, pre) = p.split_last().unwrap();
                let mut id = mut_id;
                for &i in pre {
                    self.step(i, &mut c);
                }
                let mut last = None;
                for _ in 0..32 {
                    let t = c.pos;
                    let x = self.step(id, &mut c);
                    if let Some(prev) = last {
                        for l in 0..L {
                            let b = l * MAX + t;
                            moves[l * 2].add(&c.key[b - 1], &c.key[b]);
                            moves[l * 2 + 1].add(&c.value[b - 1], &c.value[b]);
                        }
                        moves[2 * L].add(&prev, &x);
                    }
                    last = Some(x);
                    h.apply(&x, false, &mut logits);
                    id = 0;
                    for j in 1..VOC {
                        if logits[j] > logits[id] {
                            id = j;
                        }
                    }
                    if id == 2 {
                        break;
                    }
                }
            }
            let mut s=String::from("layer\tstate\tpairs\tcoordinates\texact\tblocks\texact_blocks\trms_delta_over_signal\tbest_scalar_relative_rms\n");
            for (i, a) in moves.iter().enumerate() {
                let name = if i == 2 * L {
                    "final"
                } else if i % 2 == 0 {
                    "key"
                } else {
                    "value"
                };
                let n = a.transitions * D;
                assert!(a.sq > 0.);
                writeln!(
                    s,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}",
                    if i == 2 * L { 0 } else { i / 2 + 1 },
                    name,
                    a.transitions,
                    n,
                    a.same,
                    n / 32,
                    a.blocks,
                    (a.diff / a.sq).sqrt(),
                    (1. - a.parallel / a.sq).max(0.).sqrt()
                )
                .unwrap();
            }
            std::fs::write(out.join("motion.tsv"), s).unwrap();
            let mut s = String::from("layer\tmatrix\trows\tenergy_rank\trank12_energy_ceiling\n");
            for (l, b) in self.layers.iter().enumerate() {
                for (name, m, off, count, width) in [
                    ("q", &b.q, 0, D, D),
                    ("k", &b.k, 0, D, D),
                    ("v", &b.v, 0, D, D),
                    ("o", &b.o, 0, D, D),
                    ("gate", &b.gate, 0, F, D),
                    ("up", &b.up, 0, F, D),
                    ("down", &b.down, 0, D, F),
                ] {
                    let mut a = vec![vec![0.; width]; 64];
                    let stride = width / 32 * 18;
                    for (i, v) in a.iter_mut().enumerate() {
                        let j = off + (2 * i + 1) * count / 128;
                        expand(&m.data[j * stride..][..stride], v);
                    }
                    let mut tr = 0.;
                    let mut fro = 0.;
                    for (i, v) in a.iter().enumerate() {
                        for (j, w) in a[..=i].iter().enumerate() {
                            let z: f64 = v.iter().zip(w).map(|(&x, &y)| x as f64 * y as f64).sum();
                            if i == j {
                                tr += z;
                                fro += z * z;
                            } else {
                                fro += 2. * z * z;
                            }
                        }
                    }
                    let r = tr * tr / fro;
                    assert!(r.is_finite() && r > 0.);
                    writeln!(
                        s,
                        "{}\t{}\t64\t{:.5}\t{:.5}",
                        l + 1,
                        name,
                        r,
                        (12. / r).sqrt().min(1.)
                    )
                    .unwrap();
                }
            }
            std::fs::write(out.join("rank.tsv"), s).unwrap();
        }
    }
}
fn main() {
    use std::path::Path;
    let a: Vec<_> = std::env::args().collect();
    let file = Path::new(&a[1]);
    let m = gguf::Model::open(file).unwrap();
    let bytes = std::fs::read(file).unwrap();
    let v = model::vocab(&bytes);
    let d = model::Decoder::new(&m);
    let mut head = head::Head::new(m.get("output.weight").unwrap().data(&m));
    let starts: Vec<Vec<usize>> = include_str!("additional.tsv")
        .lines()
        .map(|p| {
            let mut ids = vec![1];
            for w in p.split_once('\t').unwrap().1.split_whitespace() {
                let key = format!("▁{w}");
                ids.push(
                    v.iter()
                        .position(|&s| s == key)
                        .unwrap_or_else(|| panic!("missing {w}")),
                );
            }
            ids
        })
        .collect();
    assert_eq!(starts.len(), 8);
    d.structure15(&mut head, Path::new(&a[2]), &starts);
}
