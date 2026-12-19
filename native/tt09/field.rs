// Diagnostic only. All geometry is integer. The adapter below tests how much of
// an actual vocabulary lies outside the reach of low-rank dot-product bounds.
use crate::vision::{angle, wave, H, U};
use std::{fmt::Write as _, fs, path::Path, time::Instant};
fn spiral(d: usize) -> Vec<Vec<f64>> {
    assert_eq!(d % 2, 0);
    (1..=8u32)
        .map(|freq| {
            (0..d)
                .map(|i| {
                    let j = 1 + (((i % (d / 2)) as u64 * 128) / (d / 2) as u64) as u32;
                    let off = (128 + j).wrapping_mul(U);
                    let a = angle(j);
                    let left = wave(a, freq, j, off);
                    let right = wave(a.wrapping_add(H), freq, j, off);
                    assert_eq!(right, if freq % 2 == 1 { -left } else { left });
                    (if i < d / 2 { left } else { right }) as f64
                })
                .collect()
        })
        .collect()
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut s = [0.; 8];
    for (a, b) in x.chunks_exact(8).zip(y.chunks_exact(8)) {
        for i in 0..8 {
            s[i] += a[i] * b[i];
        }
    }
    s.iter().sum()
}
fn remove(v: &mut [f64], u: &[f64]) {
    let c = dot(v, u);
    for (x, y) in v.iter_mut().zip(u) {
        *x -= c * y;
    }
}
fn orthogonal(rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = vec![];
    for mut v in rows {
        for _ in 0..2 {
            for u in &basis {
                remove(&mut v, u);
            }
        }
        let z = dot(&v, &v).sqrt();
        assert!(z > 1e-9);
        for x in &mut v {
            *x /= z;
        }
        assert!((dot(&v, &v) - 1.).abs() < 1e-10);
        for u in &basis {
            assert!(dot(u, &v).abs() < 1e-10);
        }
        basis.push(v);
    }
    basis
}
fn encode(v: &[f64], basis: &[Vec<f64>]) -> ([f64; 8], f64) {
    let mut z = [0f64; 8];
    for (i, u) in basis.iter().enumerate() {
        z[i] = dot(v, u);
    }
    let r = (dot(v, v) - dot(&z, &z)).max(0.).sqrt();
    (z, r)
}
pub fn screen(
    model: &str,
    out: &Path,
    rows: Vec<Vec<f64>>,
    train: Vec<Vec<f64>>,
    test: Vec<Vec<f64>>,
) {
    let now = Instant::now();
    let d = rows[0].len();
    assert!(
        d % 8 == 0
            && train.len() == 8
            && test.len() == 8
            && rows.iter().chain(&train).chain(&test).all(|x| x.len() == d)
    );
    let fields = spiral(d);
    let mut order: Vec<_> = (0..d).collect();
    let mut seed = 13u32;
    for i in (1..d).rev() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        order.swap(i, seed as usize % (i + 1));
    }
    let shuffled = fields
        .iter()
        .map(|v| order.iter().map(|&i| v[i]).collect())
        .collect();
    let mut pair = vec![];
    for v in &train[..4] {
        for sign in [-1., 1.] {
            pair.push(
                (0..d)
                    .map(|i| v[i] + sign * v[(i + d / 2) % d])
                    .collect::<Vec<_>>(),
            );
        }
    }
    let mean: Vec<f64> = (0..d).map(|i| train.iter().map(|r| r[i]).sum()).collect();
    let exact: Vec<_> = test
        .iter()
        .map(|q| rows.iter().map(|w| dot(w, q)).collect::<Vec<_>>())
        .collect();
    let top: Vec<_> = exact
        .iter()
        .map(|s| s.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        .collect();
    let mut log = String::from(
        "basis\trank\tcase\trows\texcluded\tquery_energy_fraction\tprojection_bytes_f32\n",
    );
    let mut msg = String::new();
    for (name, input) in [
        ("norm", vec![]),
        ("spiral", fields),
        ("shuffled", shuffled),
        ("mean", vec![mean]),
        ("paired", pair),
        ("learned", train),
    ] {
        let basis = orthogonal(input);
        let q: Vec<_> = test.iter().map(|x| encode(x, &basis)).collect();
        let mut skip = [0usize; 8];
        for (j, w) in rows.iter().enumerate() {
            let (coord, r) = encode(w, &basis);
            for i in 0..8 {
                let bound = dot(&coord, &q[i].0) + r * q[i].1;
                let upper = bound + 1e-7 * (1. + bound.abs());
                assert!(exact[i][j] <= upper, "geometry at {j}");
                skip[i] += usize::from(upper < top[i]);
            }
        }
        for i in 0..8 {
            let share = dot(&q[i].0, &q[i].0) / dot(&test[i], &test[i]);
            let bytes = 4 * (rows.len() * (basis.len() + 1) + basis.len() * d);
            writeln!(
                log,
                "{name}\t{}\t{i}\t{}\t{}\t{share:.6}\t{bytes}",
                basis.len(),
                rows.len(),
                skip[i]
            )
            .unwrap();
        }
        write!(
            msg,
            " {name}={:.2}%",
            100. * skip.iter().sum::<usize>() as f64 / (8 * rows.len()) as f64
        )
        .unwrap();
    }
    fs::write(out.join(format!("{model}-field.tsv")), log).unwrap();
    println!(
        "{model} | optimistic row exclusions |{msg} ({:.2}s probe)",
        now.elapsed().as_secs_f64()
    );
}
