fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
// Training-only ordinary low-rank control. Four covariance power steps with reorthogonalization.
fn pca(train: &[Sample], mx: &Vector) -> Table {
    let x: Table = train
        .iter()
        .map(|r| r.x.iter().zip(mx).map(|(x, m)| *x as f64 - m).collect())
        .collect();
    let mut basis: Table = vec![];
    for k in 0..16 {
        let mut v = x[(k * 13) % x.len()].clone();
        for _ in 0..4 {
            let mut w = vec![0.; D];
            for s in &x {
                let c = dot(s, &v);
                for (a, b) in w.iter_mut().zip(s) {
                    *a += c * b;
                }
            }
            for _ in 0..2 {
                for b in &basis {
                    let c = dot(b, &w);
                    for (a, t) in w.iter_mut().zip(b) {
                        *a -= c * t;
                    }
                }
            }
            let n = dot(&w, &w).sqrt();
            assert!(n > 1e-14);
            for a in &mut w {
                *a /= n;
            }
            v = w;
        }
        basis.push(v);
    }
    basis
}
// Map signed activation coordinates to fixed samples, never move the dots.
// Largest |PC| gets largest |triangle| by the rearrangement inequality.
fn coordinates(mode: &str, side: usize, axes: &Table) -> Table {
    let raw = paths::bank(mode, side);
    raw.iter()
        .enumerate()
        .map(|(i, w)| {
            let pc = &axes[2 * (i % 8) + side];
            if mode == "axes" {
                return pc.clone();
            }
            if !matches!(mode, "mapped" | "signed") {
                return w.iter().map(|&v| v as f64).collect();
            }
            let mut cols: Vec<_> = (0..D).collect();
            cols.sort_by(|&a, &b| pc[b].abs().total_cmp(&pc[a].abs()));
            let mut ticks: Vec<_> = (0..D).filter(|&j| w[j] != 0).collect();
            ticks.sort_by_key(|&j| std::cmp::Reverse(w[j].abs()));
            let mut v = vec![0.; D];
            for (idx, j) in cols.into_iter().zip(ticks) {
                let polarity = if pc[idx].is_sign_negative() { -1 } else { 1 };
                let flip = polarity * w[j].signum();
                let coeff = if mode == "signed" {
                    w[j].signum()
                } else {
                    w[j]
                };
                v[idx] = (flip * coeff) as f64;
            }
            v
        })
        .collect()
}
