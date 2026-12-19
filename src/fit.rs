use crate::{
    blocks::codes,
    vision::{angle, wave, H},
};
const S: i128 = 1 << 20;
const N: usize = 128;
type Row = [i128; N];
fn round(a: i128, d: i128) -> i128 {
    a.signum() * ((a.abs() + d / 2) / d)
}
fn row(f: impl Fn(usize) -> i128) -> Row {
    std::array::from_fn(f)
}
fn dot(a: &Row, b: &Row) -> i128 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn basis(k: u32, p: u32) -> Row {
    row(|i| {
        let j = i as u32 + 1;
        wave(angle(j), k, j, p)
    })
}
fn library(parity: u32) -> Vec<Row> {
    let mut out = Vec::new();
    for k in (parity..8).step_by(2) {
        for p in [0, H / 2] {
            let b = basis(k, p);
            if dot(&b, &b) != 0 && !out.contains(&b) && !out.contains(&row(|i| -b[i])) {
                out.push(b)
            }
        }
    }
    out
}
#[derive(Clone, Copy)]
struct Fit {
    pred: Row,
    num: Row,
    n: usize,
}
fn fit(y: &Row, bank: &[Row]) -> [Fit; 3] {
    let mut f = Fit {
        pred: [0; N],
        num: [0; N],
        n: 0,
    };
    let mut output = [f; 3];
    let mut used = 0u16;
    for (slot, limit) in [1, 2, 4].into_iter().enumerate() {
        while f.n < limit {
            let residual = row(|i| y[i] - f.pred[i]);
            let mut best = dot(&residual, &residual);
            let mut winner = None;
            for (id, b) in bank.iter().enumerate() {
                if used & (1 << id) != 0 {
                    continue;
                }
                let c = round(S * dot(&residual, b), dot(b, b));
                i32::try_from(c).expect("coefficient out of range");
                let err = row(|i| residual[i] - round(c * b[i], S));
                let cost = dot(&err, &err);
                if cost < best {
                    best = cost;
                    winner = Some((id, c))
                }
            }
            let Some((id, c)) = winner else { break };
            used |= 1 << id;
            f.n += 1;
            for (i, &b) in bank[id].iter().enumerate() {
                let d = c * b;
                f.num[i] += d;
                f.pred[i] += round(d, S);
            }
        }
        output[slot] = f;
    }
    output
}
fn simple(y: &Row) -> [Row; 3] {
    let t = row(|i| 2 * i as i128 - 127);
    let a = y.iter().sum::<i128>();
    let n = N as i128;
    let b = dot(y, &t);
    let d = dot(&t, &t);
    [
        [0; N],
        [round(a, n); N],
        row(|i| round(a * d + n * t[i] * b, n * d)),
    ]
}
#[derive(Default, Clone, Copy)]
struct Stats {
    l1: i128,
    nz: usize,
    worst: i128,
    terms: usize,
    num_nz: usize,
}
impl Stats {
    fn count(&mut self, y: i128, p: i128) {
        let e = y - p;
        i8::try_from(e).expect("correction out of range");
        assert_eq!(p + e, y);
        self.nz += usize::from(e != 0);
        self.l1 += e.abs();
        self.worst = self.worst.max(e.abs());
    }
}
pub fn run(name: &str, data: &[u8], stride: usize, nrows: usize) {
    assert!(
        stride >= 72
            && stride.is_multiple_of(18)
            && nrows.is_multiple_of(2)
            && data.len() >= stride * nrows
    );
    let even = library(0);
    let odd = library(1);
    let positive = basis(2, 0);
    assert_eq!(fit(&positive, &even)[0].pred, positive);
    let mut scores = [Stats::default(); 9];
    for pair in 0..nrows / 2 {
        let read = |r: usize| {
            let at = (2 * pair + r) * stride;
            let mut out = [0i128; N];
            for (g, b) in data[at..at + 72].chunks_exact(18).enumerate() {
                for (j, v) in codes(b).into_iter().enumerate() {
                    out[g * 32 + j] = v.into()
                }
            }
            out
        };
        let a = read(0);
        let c = read(1);
        for y in [&a, &c] {
            for (k, p) in simple(y).iter().enumerate() {
                for i in 0..N {
                    scores[k].count(y[i], p[i])
                }
            }
        }
        for mode in 0..2 {
            let idx = |i| if mode == 0 { i } else { (53 * i + 17) % N };
            let e = fit(&row(|i| a[idx(i)] + c[idx(i)]), &even);
            let o = fit(&row(|i| a[idx(i)] - c[idx(i)]), &odd);
            for k in 0..3 {
                let s = &mut scores[3 + 3 * mode + k];
                s.terms += e[k].n + o[k].n;
                for (y, sign) in [(&a, 1i128), (&c, -1i128)] {
                    for i in 0..N {
                        let v = y[idx(i)];
                        s.count(v, round(e[k].pred[i] + sign * o[k].pred[i], 2));
                        let pred = e[k].num[i] + sign * o[k].num[i];
                        let r = 2 * S * v - pred;
                        s.num_nz += usize::from(r != 0);
                        assert_eq!(pred + r, 2 * S * v);
                    }
                }
            }
        }
    }
    let l1 = scores.map(|s| s.l1);
    let s = scores[5];
    // Mode + term counts + two u8 correction counts + original 8 scales.
    let bytes = 20 * nrows / 2 + 5 * s.terms + 2 * s.nz;
    println!("fit {name} codes={} simple={:?} wave={:?} perm={:?} k4_nz={} k4_max={} k4_num_nz={} k4_terms={} k4_bytes_est={} raw={}",nrows*N,&l1[..3],&l1[3..6],&l1[6..],s.nz,s.worst,s.num_nz,s.terms,bytes,nrows*72);
}
