use std::arch::x86_64::*;
const RANK32: usize = 128;
const P32: usize = 81;
const RANKS32: [usize; 5] = [8, 16, 32, 64, 128];
type Latent32 = [f32; RANK32];
type Small32 = [f32; 64];
type Feature32 = [f32; P32];

#[inline]
fn dot32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut i = 0;
    let mut v = unsafe { _mm256_setzero_ps() };
    unsafe {
        while i + 8 <= a.len() {
            v = _mm256_add_ps(
                v,
                _mm256_mul_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i)),
                    _mm256_loadu_ps(b.as_ptr().add(i)),
                ),
            );
            i += 8;
        }
    }
    let mut q = [0.; 8];
    unsafe {
        _mm256_storeu_ps(q.as_mut_ptr(), v);
    }
    let mut s = q.iter().sum::<f32>();
    for j in i..a.len() {
        s += a[j] * b[j];
    }
    s
}
fn training32(s: &branch::Sample) -> bool {
    s.stream % 8 == 0
}
fn subtract32(x: &mut State, b: &State) {
    let k = dot32(x, b);
    for (a, y) in x.iter_mut().zip(b) {
        *a -= k * y;
    }
}
// Weighted pivoted Gram-Schmidt: select the largest remaining difference
// direction, then strip its shared component from every training pair.
fn basis32(weights: &[State], map: &[usize], samples: &[branch::Sample]) -> Vec<State> {
    let mut pool = Vec::<State>::new();
    for (i, s) in samples.iter().filter(|s| training32(s)).enumerate() {
        if i % 4 != 0 {
            continue;
        }
        let a = &weights[map[s.top[0].0]];
        for &(b, gap) in &s.top[1..4] {
            let b = &weights[map[b]];
            let scale = (1. + gap as f32 / 256.).sqrt().recip();
            pool.push(std::array::from_fn(|j| (a[j] - b[j]) * scale));
        }
    }
    let mut basis = Vec::<State>::new();
    for _ in 0..RANK32 {
        let (index, peak) = pool
            .iter()
            .enumerate()
            .map(|(i, x)| (i, dot32(x, x)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .unwrap();
        assert!(peak > 1e-10, "difference basis exhausted");
        let mut b = pool[index];
        for a in &basis {
            subtract32(&mut b, a);
        }
        let norm = dot32(&b, &b).sqrt();
        assert!(norm > 1e-6);
        for x in &mut b {
            *x /= norm;
        }
        for x in &mut pool {
            subtract32(x, &b);
        }
        basis.push(b);
    }
    for (i, a) in basis.iter().enumerate() {
        assert!((dot32(a, a) - 1.).abs() < 0.001);
        for b in &basis[..i] {
            assert!(dot32(a, b).abs() < 0.001);
        }
    }
    println!(
        "Difference field | {} calibration pair directions | {} orthogonal coordinates",
        pool.len(),
        basis.len()
    );
    basis
}
fn features32(h: &Trail, m: &Model26) -> Feature32 {
    let mut x = [0.; P32];
    x[0] = 1.;
    for (i, v) in h.h.vector(&m.f.drives).into_iter().enumerate() {
        x[1 + i] = v as f32 / 128.;
    }
    let f = h.g.coordinates32();
    // Antipodal sum/difference: an invertible re-expression of Gate's
    // paired channels, not a claim that the learned weights are symmetric.
    for i in 0..32 {
        x[9 + 2 * i] = (f[2 * i] + f[2 * i + 1]) * 0.5;
        x[10 + 2 * i] = (f[2 * i] - f[2 * i + 1]) * 0.5;
    }
    let phase = h.h.phase[0].wrapping_sub(h.h.phase[1]);
    for (j, k) in [1u32, 2, 3, 4].into_iter().enumerate() {
        let a = phase.wrapping_mul(k);
        x[73 + j * 2] = vision::tri(a) as f32 / 32767.;
        x[74 + j * 2] = vision::tri(a.wrapping_add(vision::H / 2)) as f32 / 32767.;
    }
    x
}
struct Record32 {
    token: usize,
    x: Feature32,
    y: State,
}
struct Geometry32 {
    basis: Vec<State>,
    mean: State,
    row: Vec<Latent32>,
    bias: Vec<f32>,
    map: Vec<usize>,
    first: Vec<usize>,
    residual_norm: Vec<[f32; 2]>,
}
impl Geometry32 {
    fn coords(&self, x: &State) -> Latent32 {
        let z: State = std::array::from_fn(|i| x[i] - self.mean[i]);
        std::array::from_fn(|j| dot32(&self.basis[j], &z))
    }
    fn score(&self, t: usize, z: &[f32], rank: usize) -> f32 {
        let i = self.map[t];
        self.bias[i] + dot32(&self.row[i][..rank], &z[..rank])
    }
    fn residual_screen(
        &self,
        x: &State,
        z: &Latent32,
        picks: [usize; 5],
        exact: &[f32],
    ) -> ([usize; 2], [usize; 2]) {
        let mut left = [0; 2];
        let mut violations = [0; 2];
        let mut rx: State = std::array::from_fn(|i| x[i] - self.mean[i]);
        for j in 0..64 {
            for (a, b) in rx.iter_mut().zip(&self.basis[j]) {
                *a -= z[j] * b;
            }
            if j != 31 && j != 63 {
                continue;
            }
            let k = usize::from(j == 63);
            let rank = j + 1;
            let rnorm = dot32(&rx, &rx).sqrt();
            let leak = (0..rank)
                .map(|i| dot32(&rx, &self.basis[i]).powi(2))
                .sum::<f32>()
                .sqrt();
            let incumbent = exact[self.map[picks[k + 2]]];
            for (i, w) in self.row.iter().enumerate() {
                let u = self.bias[i] + dot32(&w[..rank], &z[..rank]);
                let radius = self.residual_norm[i][k] * rnorm
                    + dot32(&w[..rank], &w[..rank]).sqrt() * leak
                    + 0.02;
                let upper = u + radius;
                left[k] += usize::from(upper >= incumbent);
                violations[k] += usize::from(upper < exact[i]);
            }
        }
        (left, violations)
    }
    fn oracle(&self, z: &Latent32) -> [usize; 5] {
        let mut best = [(f32::NEG_INFINITY, usize::MAX); 5];
        for (i, w) in self.row.iter().enumerate() {
            let t = self.first[i];
            let mut s = self.bias[i];
            let mut start = 0;
            for (j, rank) in RANKS32.into_iter().enumerate() {
                s += dot32(&w[start..rank], &z[start..rank]);
                start = rank;
                if s > best[j].0 || (s == best[j].0 && t < best[j].1) {
                    best[j] = (s, t);
                }
            }
        }
        best.map(|a| a.1)
    }
}
struct Field32 {
    g: Geometry32,
    anchors: Vec<Small32>,
    coeff: Vec<Feature32>,
    norm: Feature32,
    hot: Vec<usize>,
}
impl Field32 {
    fn estimate(&self, h: &Trail, m: &Model26, rank: usize) -> Small32 {
        let mut x = features32(h, m);
        for (a, b) in x.iter_mut().zip(self.norm) {
            *a *= b;
        }
        let token = (h.h.suffix & 32767) as usize;
        let mut z = self.anchors[token];
        for i in 0..rank {
            z[i] += dot32(&self.coeff[i], &x);
        }
        z
    }
    fn pick(&self, m: &Model26, h: &Trail, s: &mut Scratch, v: Variant, rank: usize) -> usize {
        let z = self.estimate(h, m, rank);
        let base = select(&m.f, &h.h, v, s, None);
        let peak = s.score[base.token].max(1) as f32;
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        let mut visit = |id: usize| {
            // Keep a small causal frequency prior; no Gate adjustment in
            // addition to the shared coordinates.
            let relative = (s.score[id] as f32 / peak).max(1. / 64.);
            let score = self.g.score(id, &z, rank) + 0.5 * relative.ln();
            if score > best.0 || (score == best.0 && id < best.1) {
                best = (score, id);
            }
        };
        for &id in &s.touched {
            visit(id as usize);
        }
        for &id in &self.hot {
            if s.score[id] == 0 {
                visit(id);
            }
        }
        assert!(best.1 < VOC);
        best.1
    }
}
fn fit32(m: &Model26, l: &mut Lab, samples: &[branch::Sample], all: &[Case]) -> Field32 {
    let (weights, map) = m.head.weights32();
    let basis = basis32(&weights, &map, samples);
    let mut records = Vec::new();
    let mut h = Trail::default();
    let mut k = Cache::new();
    let mut stream = usize::MAX;
    let mut y = [0.; 288];
    let mut mean = [0f64; 288];
    let mut freq = vec![0usize; VOC];
    team::set(true);
    for s in samples.iter().filter(|s| training32(s)) {
        assert!(all.iter().all(|c| !s.past.starts_with(&c.p)));
        if s.stream != stream {
            stream = s.stream;
            h = Trail::default();
            k = Cache::new();
            for &id in &s.past {
                h.add(m, id, true);
                y = m.body(l, id, &mut k);
            }
        } else {
            let id = *s.past.last().unwrap();
            h.add(m, id, true);
            y = m.body(l, id, &mut k);
        }
        assert_eq!(k.position(), s.past.len());
        assert_eq!(l.h.pick(&y), s.top[0].0, "teacher mismatch stream {stream}");
        let y = head::Head::effective32(&y);
        for (a, b) in mean.iter_mut().zip(y) {
            *a += b as f64;
        }
        freq[s.top[0].0] += 1;
        records.push(Record32 {
            token: *s.past.last().unwrap(),
            x: features32(&h, m),
            y,
        });
    }
    team::set(false);
    let n = records.len();
    assert!(n > 0);
    let mean = mean.map(|x| (x / n as f64) as f32);
    let mut first = vec![usize::MAX; weights.len()];
    for (t, &r) in map.iter().enumerate() {
        first[r] = first[r].min(t);
    }
    assert!(first.iter().all(|&t| t < VOC));
    let row: Vec<Latent32> = weights
        .iter()
        .map(|w| std::array::from_fn(|i| dot32(w, &basis[i])))
        .collect();
    let bias = weights.iter().map(|w| dot32(w, &mean)).collect();
    let residual_norm: Vec<[f32; 2]> = weights
        .iter()
        .zip(&row)
        .map(|(w, c)| {
            let mut r = *w;
            let mut norms = [0.; 2];
            for i in 0..64 {
                for (a, b) in r.iter_mut().zip(&basis[i]) {
                    *a -= c[i] * b;
                }
                if i == 31 || i == 63 {
                    norms[usize::from(i == 63)] = dot32(&r, &r).sqrt();
                }
            }
            norms
        })
        .collect();
    let g = Geometry32 {
        basis,
        mean,
        row,
        bias,
        map,
        first,
        residual_norm,
    };
    let targets: Vec<Small32> = records
        .iter()
        .map(|r| {
            let z: State = std::array::from_fn(|i| r.y[i] - g.mean[i]);
            std::array::from_fn(|j| dot32(&g.basis[j], &z))
        })
        .collect();
    let mut anchors = vec![[0.; 64]; VOC];
    let mut count = vec![0usize; VOC];
    let mut squares = [0f64; P32];
    for (r, z) in records.iter().zip(&targets) {
        count[r.token] += 1;
        for (a, b) in anchors[r.token].iter_mut().zip(z) {
            *a += b;
        }
        for (a, b) in squares.iter_mut().zip(r.x) {
            *a += (b as f64).powi(2);
        }
    }
    for (a, &c) in anchors.iter_mut().zip(&count) {
        for x in a {
            *x /= (c + 4) as f32;
        }
    }
    let norm = squares.map(|v| ((v / n as f64).sqrt().max(0.1)).recip() as f32);
    // Small ridge system; shared residual fits in coordinate space, not per-token logits.
    let mut a = vec![[0f64; P32]; P32];
    let mut b = vec![[0f64; 64]; P32];
    for (r, z) in records.iter().zip(&targets) {
        let x: [f64; P32] = std::array::from_fn(|i| (r.x[i] * norm[i]) as f64);
        for i in 0..P32 {
            for j in 0..P32 {
                a[i][j] += x[i] * x[j];
            }
            for j in 0..64 {
                b[i][j] += x[i] * (z[j] - anchors[r.token][j]) as f64;
            }
        }
    }
    for i in 0..P32 {
        a[i][i] += 16.;
    }
    // Deterministic Gauss-Jordan on positive-definite regularized system.
    for i in 0..P32 {
        let d = a[i][i];
        assert!(d.is_finite() && d > 0.);
        for j in i..P32 {
            a[i][j] /= d;
        }
        for y in &mut b[i] {
            *y /= d;
        }
        for k in 0..P32 {
            if k == i {
                continue;
            }
            let c = a[k][i];
            for j in i..P32 {
                a[k][j] -= c * a[i][j];
            }
            for j in 0..64 {
                b[k][j] -= c * b[i][j];
            }
        }
    }
    let coeff: Vec<Feature32> = (0..64)
        .map(|j| std::array::from_fn(|i| b[i][j] as f32))
        .collect();
    let mut hot: Vec<usize> = (0..VOC).filter(|&i| freq[i] > 0).collect();
    hot.sort_unstable_by_key(|&t| (std::cmp::Reverse(freq[t]), t));
    hot.truncate(16);
    println!("Shared fit | {} teacher decisions | {} token anchors | {} coefficients | {} projected rows",n,count.iter().filter(|&&n|n>0).count(),64*P32,g.row.len());
    Field32 {
        g,
        anchors,
        coeff,
        norm,
        hot,
    }
}
impl Model26<'_> {
    fn shared_reply32(&self, p: &Case, v: Variant, f: &Field32, rank: usize) -> Vec<usize> {
        let mut h = Trail::default();
        let mut s = Scratch::new();
        let mut ids = Vec::with_capacity(p.limit);
        for &t in &p.p {
            h.add(self, t, true);
        }
        for _ in 0..p.limit {
            let t = f.pick(self, &h, &mut s, v, rank);
            ids.push(t);
            if t == 2 {
                break;
            }
            h.add(self, t, true);
        }
        ids
    }
    fn shared_proof32(&mut self, l: &mut Lab, p: &Case, v: Variant, f: &Field32) -> Stats {
        let start = Instant::now();
        team::set(true);
        let mut z = Stats::default();
        let mut k = Cache::new();
        let mut h = Trail::default();
        let mut s = Scratch::new();
        let mut t = *p.p.last().unwrap();
        for &id in &p.p[..p.p.len() - 1] {
            self.body(l, id, &mut k);
        }
        for &id in &p.p {
            h.add(self, id, true);
        }
        z.pre = start.elapsed().as_nanos();
        while z.ids.len() < p.limit {
            let mark = Instant::now();
            let hint = f.pick(self, &h, &mut s, v, 64);
            z.draft += mark.elapsed().as_nanos();
            let mark = Instant::now();
            let y = self.body(l, t, &mut k);
            z.body += mark.elapsed().as_nanos();
            let mark = Instant::now();
            t = self
                .bands
                .seeded::<true, false>(&mut l.bound, self.head, &l.h, &y, hint);
            z.head += mark.elapsed().as_nanos();
            z.ids.push(t);
            z.changed += usize::from(hint != t);
            if t == 2 {
                break;
            }
            let mark = Instant::now();
            h.add(self, t, true);
            z.draft += mark.elapsed().as_nanos();
        }
        drop(k);
        drop(s);
        team::set(false);
        z.ns = start.elapsed().as_nanos();
        z
    }
}
fn prefix_audit32(m: &Model26, l: &mut Lab, f: &Field32, r: &[Ref], v: Variant, log: &mut String) {
    let mut hit = [0usize; 10];
    let mut survives = [0usize; 2];
    let mut violations = [0usize; 2];
    let mut n = 0;
    let mut err = [0f64; 2];
    let mut energy = [0f64; 2];
    team::set(true);
    for a in r {
        let mut k = Cache::new();
        let mut h = Trail::default();
        let mut s = Scratch::new();
        let mut y = [0.; 288];
        for &t in &a.p.p {
            y = m.body(l, t, &mut k);
            h.add(m, t, true);
        }
        for (i, &gold) in a.gold.iter().enumerate() {
            assert_eq!(l.h.pick(&y), gold, "oracle body mismatch {}", a.p.label);
            let q = head::Head::effective32(&y);
            let oracle = f.g.coords(&q);
            let picks = f.g.oracle(&oracle);
            let (remain, bad) = f.g.residual_screen(&q, &oracle, picks, &l.h.scores);
            for j in 0..2 {
                survives[j] += remain[j];
                violations[j] += bad[j];
            }
            let gate = m.predict(&h, &mut s, v, true).0;
            let base = select(&m.f, &h.h, v, &mut s, None);
            let eligible = s.score[gold] > 0 && s.score[gold] >= s.score[base.token] / 32;
            let expanded = s.score[gold] > 0 || f.hot.contains(&gold);
            let mut best = (f32::NEG_INFINITY, usize::MAX);
            for t in s
                .touched
                .iter()
                .map(|&id| id as usize)
                .chain(f.hot.iter().copied())
            {
                let score = f.g.score(t, &oracle, 32);
                if score > best.0 || (score == best.0 && t < best.1) {
                    best = (score, t);
                }
            }
            let a32 = f.pick(m, &h, &mut s, v, 32);
            let a64 = f.pick(m, &h, &mut s, v, 64);
            let z = f.estimate(&h, m, 64);
            for (j, rank) in [32, 64].into_iter().enumerate() {
                for k in 0..rank {
                    err[j] += f64::from(z[k] - oracle[k]).powi(2);
                    energy[j] += f64::from(oracle[k]).powi(2);
                }
            }
            for (j, t) in [
                gate, picks[0], picks[1], picks[2], picks[3], picks[4], best.1, a32, a64,
            ]
            .into_iter()
            .enumerate()
            {
                hit[j] += usize::from(t == gold);
            }
            hit[9] += usize::from(expanded);
            n += 1;
            writeln!(
                log,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                a.p.label,
                i,
                gold,
                gate,
                picks[0],
                picks[1],
                picks[2],
                picks[3],
                picks[4],
                best.1,
                a32,
                a64,
                usize::from(eligible),
                usize::from(expanded)
            )
            .unwrap();
            if i + 1 < a.gold.len() {
                h.add(m, gold, true);
                y = m.body(l, gold, &mut k);
            }
        }
    }
    team::set(false);
    println!("Reference prefix | {} decisions | Gate {} | Oracle8/16/32/64/128 {}/{}/{}/{}/{} | Oracle32 expanded {} | Shared32 {} | Shared64 {} | expanded coverage {}",n,hit[0],hit[1],hit[2],hit[3],hit[4],hit[5],hit[6],hit[7],hit[8],hit[9]);
    println!("Residual bound audit | rank32 mean survivors {:.1} | rank64 {:.1} | violations {:?} (diagnostic, not certificate)",survives[0] as f64/n as f64,survives[1] as f64/n as f64,violations);
    println!(
        "Predicted coordinate relative RMS error | 32 {:.4} | 64 {:.4}",
        (err[0] / energy[0].max(1e-12)).sqrt(),
        (err[1] / energy[1].max(1e-12)).sqrt()
    );
}
fn run32(
    m: &mut Model26,
    l: &mut Lab,
    f: &Field32,
    r: &[Ref],
    v: Variant,
    mode: &str,
    log: &mut String,
    label: &str,
) {
    let n: usize = r.iter().map(|a| a.gold.len()).sum();
    let dense = n as f64 / r.iter().map(|a| a.dense).sum::<f64>();
    let team = n as f64 / r.iter().map(|a| a.team).sum::<f64>();
    let names = ["Proof24", "Gate24", "Shared32", "Shared64", "SharedProof"];
    let reps = if mode == "full" { 1 } else { 2 };
    let expected = r.len() * reps;
    let mut sum = [[0u128; 7]; 5];
    for (i, a) in r.iter().enumerate() {
        for pass in 0..reps {
            for offset in 0..5 {
                let j = (i + if pass == 0 { offset } else { 4 - offset }) % 5;
                let z = if j == 0 {
                    m.checked(l, a.p, v, 1)
                } else if j == 4 {
                    m.shared_proof32(l, a.p, v, f)
                } else {
                    let start = Instant::now();
                    let mut ids = Vec::new();
                    for _ in 0..12 {
                        ids = black_box(match j {
                            1 => m.draft(a.p, v, true, false),
                            2 => m.shared_reply32(a.p, v, f, 32),
                            _ => m.shared_reply32(a.p, v, f, 64),
                        });
                    }
                    Stats {
                        ids,
                        ns: start.elapsed().as_nanos() / 12,
                        ..Stats::default()
                    }
                };
                let same = z.ids == a.gold;
                let first = if same {
                    0
                } else {
                    1 + z
                        .ids
                        .iter()
                        .zip(&a.gold)
                        .take_while(|(x, y)| x == y)
                        .count()
                };
                writeln!(
                    log,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
                    label,
                    a.p.label,
                    names[j],
                    pass,
                    z.ids.len(),
                    z.ns,
                    usize::from(same),
                    first,
                    z.ids
                )
                .unwrap();
                for (k, x) in [
                    z.ids.len() as u128,
                    z.ns,
                    same as u128,
                    z.pre,
                    z.draft,
                    z.body,
                    z.head,
                ]
                .into_iter()
                .enumerate()
                {
                    sum[j][k] += x;
                }
            }
        }
    }
    println!(
        "{label} | {} starts | {} decisions | Dense {:.1} | TeamDense {:.1} | 400x {:.3} us",
        r.len(),
        n,
        dense,
        team,
        2500. / dense
    );
    for (j, t) in sum.iter().enumerate() {
        let rate = t[0] as f64 * 1e9 / t[1] as f64;
        let us = |k: usize| t[k] as f64 / t[0] as f64 / 1000.;
        println!("{} {:.1} tok/s {:.2}x Dense {:.2}x Team | {}/{} | pre/draft/body/head {:.2}/{:.2}/{:.2}/{:.2} us",names[j],rate,rate/dense,rate/team,t[2],expected,us(3),us(4),us(5),us(6));
        if j == 2 || j == 3 {
            println!(
                "{} 400x sample target: {}",
                names[j],
                if t[2] == expected as u128 && rate / dense >= 400. {
                    "MET (unverified sample only)"
                } else {
                    "NOT MET"
                }
            );
        }
    }
    assert_eq!(sum[0][2], expected as u128, "Proof24 failed");
    assert_eq!(sum[4][2], expected as u128, "SharedProof failed");
}
pub fn direct(
    l: &mut Lab,
    head: &Head,
    all: &[Case],
    tokens: &[&str],
    cache: &Path,
    out: &Path,
    mode: &str,
) {
    let start = Instant::now();
    let f = Fields::fit(cache, all, tokens, l.dense.field_drives());
    let (lessons, samples) = branch::Lessons::restore(l, all, cache);
    let branch = lessons.train(6);
    let mut labels = vec![1023; VOC];
    for (i, &t) in branch.vocabulary().iter().enumerate() {
        labels[t] = i;
    }
    let mut m = Model26 {
        branch,
        address: lessons.tables,
        labels,
        f,
        g: learn(&samples),
        plan: model::Plan::new(&l.dense),
        bands: head::Bands::new(&l.bound),
        head,
    };
    let v = recipe(0);
    let fit = fit32(&m, l, &samples, all);
    println!(
        "Fit {:.2}s | frozen before evaluation",
        start.elapsed().as_secs_f64()
    );
    let mut audit=String::from("case\tstep\tgold\tgate\toracle8\toracle16\toracle32\toracle64\toracle128\toracle32_expanded\tshared32\tshared64\tgate_eligible\texpanded\n");
    let mut log = String::from("group\tcase\tmode\tpass\tcount\tns\tmatch\tfirst_error\tids\n");
    let r = references(
        l,
        all.iter()
            .filter(|p| {
                p.set != "tt32-fresh"
                    && (mode == "full" || STRESS.contains(&p.label.as_str()) || p.set == "dev")
            })
            .take(if mode == "micro" { 3 } else { all.len() }),
    );
    println!("Historical audit");
    prefix_audit32(&m, l, &fit, &r, v, &mut audit);
    run32(&mut m, l, &fit, &r, v, mode, &mut log, "historical");
    let fresh = references(l, all.iter().filter(|p| p.set == "tt32-fresh"));
    println!("Fresh audit");
    prefix_audit32(&m, l, &fit, &fresh, v, &mut audit);
    run32(&mut m, l, &fit, &fresh, v, mode, &mut log, "fresh");
    atomic(&out.join("oracle.tsv"), &audit);
    atomic(&out.join("replies.tsv"), &log);
}
