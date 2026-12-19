// Designed 768 x 128 operator. Compile once. Run using suffix moments.
// The input/output dimensions mirror the real gate slice. All amplitudes here are synthetic.
use crate::vision::{angle, wave, H, U};
const N: usize = 128;
const PAIRS: usize = 384;
type Row = [i64; N];
struct Arc {
    base: i64,
    slope: i64,
    bends: Vec<(usize, i64)>,
}
impl Arc {
    fn compile(w: &Row) -> Self {
        let mut bends = Vec::new();
        for i in 1..N - 1 {
            let d = w[i - 1] - 2 * w[i] + w[i + 1];
            if d != 0 {
                bends.push((i, d))
            }
        }
        Self {
            base: w[0],
            slope: w[1] - w[0],
            bends,
        }
    }
    fn project(&self, total: i64, ramp: &Row) -> i64 {
        let mut y = self.base * total + self.slope * ramp[0];
        for &(j, d) in &self.bends {
            y += d * ramp[j]
        }
        y
    }
}
fn sample(id: usize, j: u32, side: u32) -> i64 {
    wave(
        angle(j).wrapping_add(side),
        (id % 8) as u32,
        j,
        U.wrapping_mul(128 + j)
            .wrapping_add(if id >= 8 { H / 2 } else { 0 }),
    ) as i64
}
type Terms = [(usize, i64); 4];
fn compile() -> (Vec<Arc>, Vec<Terms>) {
    let arcs = (0..16)
        .map(|id| {
            let w = std::array::from_fn(|i| sample(id, (i + 1) as u32, 0));
            Arc::compile(&w)
        })
        .collect();
    let mut seed = 0x1a2b3c4du32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let terms = (0..PAIRS)
        .map(|p| {
            std::array::from_fn(|t| {
                let id = (p * 5 + t * 3) % 16;
                let a = (1 + next() % 63) as i64;
                (id, if next() & 1 == 0 { a } else { -a })
            })
        })
        .collect();
    (arcs, terms)
}
fn apply(arcs: &[Arc], terms: &[Terms], x: &Row) -> Vec<[i64; 2]> {
    let mut ramp = [0; N];
    let mut sum = 0;
    let mut s = 0;
    for i in (0..N).rev() {
        ramp[i] = s;
        sum += x[i];
        s += sum;
    }
    let z: Vec<_> = arcs.iter().map(|a| a.project(sum, &ramp)).collect();
    combine(terms, &z)
}
fn combine(terms: &[Terms], z: &[i64]) -> Vec<[i64; 2]> {
    terms
        .iter()
        .map(|pair| {
            let mut eo = [0; 2];
            for &(id, amp) in pair {
                eo[id % 2] += amp * z[id]
            }
            [eo[0] + eo[1], eo[0] - eo[1]]
        })
        .collect()
}
pub fn verify() {
    let (arcs, terms) = compile();
    let x: Row = std::array::from_fn(|i| ((i * 41 + 23) % 255) as i64 - 127);
    let out = apply(&arcs, &terms, &x);
    for (p, pair) in terms.iter().enumerate() {
        for (dot, side) in [0, H].into_iter().enumerate() {
            let mut y = 0;
            for (i, &v) in x.iter().enumerate() {
                let w: i64 = pair
                    .iter()
                    .map(|&(id, a)| a * sample(id, (i + 1) as u32, side))
                    .sum();
                y += w * v;
            }
            assert_eq!(out[p][dot], y);
        }
    }
    let bends: usize = arcs.iter().map(|v| v.bends.len()).sum();
    let products = arcs.len() * 2 + bends + 4 * PAIRS;
    println!("designed_field shape=768x128 waves={} bends={bends} dense_products={} direct_products={products} scores_equal=768",arcs.len(),2*PAIRS*N);
}

pub fn time() {
    use std::{hint::black_box, time::Instant};
    let (arcs, terms) = compile();
    let bank: Vec<Row> = (0..16)
        .map(|id| std::array::from_fn(|i| sample(id, (i + 1) as u32, 0)))
        .collect();
    let full: Vec<[Row; 2]> = terms
        .iter()
        .map(|p| {
            [0, H].map(|side| {
                std::array::from_fn(|i| {
                    p.iter()
                        .map(|&(id, a)| a * sample(id, (i + 1) as u32, side))
                        .sum()
                })
            })
        })
        .collect();
    let input: [Row; 8] = std::array::from_fn(|k| {
        std::array::from_fn(|i| ((i * 41 + 23 + 29 * k) % 255) as i64 - 127)
    });
    let dot = |w: &Row, x: &Row| -> i64 { w.iter().zip(x).map(|(a, b)| a * b).sum() };
    let eval = |mode: usize, x: &Row| -> Vec<[i64; 2]> {
        match mode {
            0 => full
                .iter()
                .map(|p| [dot(&p[0], x), dot(&p[1], x)])
                .collect(),
            1 => {
                let z: Vec<i64> = bank.iter().map(|b| dot(b, x)).collect();
                combine(&terms, &z)
            }
            _ => apply(&arcs, &terms, x),
        }
    };
    for x in &input {
        let dense = eval(0, x);
        assert_eq!(eval(1, x), dense);
        assert_eq!(eval(2, x), dense);
    }
    let mut ns = [[0u128; 6]; 3];
    for (k, order) in [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
        [1, 0, 2],
        [0, 2, 1],
    ]
    .into_iter()
    .enumerate()
    {
        for mode in order {
            let start = Instant::now();
            for i in 0..128 {
                black_box(eval(mode, black_box(&input[i % 8])));
            }
            ns[mode][k] = start.elapsed().as_nanos() / 128;
        }
    }
    println!(
        "designed_i64 ns_per_projection dense={:?} bank={:?} bends={:?} inputs=8",
        ns[0], ns[1], ns[2]
    );
}
