pub type Grid = [i64; 256];
pub type Input = [i64; 32];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Family {
    Constant = 1,
    Row,
    Plane,
    D8,
    D32,
    Stair,
}
use Family::*;
pub const FAMILIES: [Family; 6] = [Constant, Row, Plane, D8, D32, Stair];
impl Family {
    pub fn name(self) -> &'static str {
        ["C1", "C1row", "F0", "F1/8", "F1/32", "F2"][self as usize - 1]
    }
    pub fn d(self) -> i64 {
        match self {
            D8 => 8,
            D32 => 32,
            _ => 1,
        }
    }
    pub fn width(self) -> usize {
        if self.d() == 1 {
            1
        } else {
            2
        }
    }
    pub fn params(self) -> usize {
        match self {
            Constant => 2,
            Row => 8,
            Stair => 7,
            _ => 6,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub kind: Family,
    pub a: i64,
    pub b: i64,
    pub g: i64,
    pub t: i64,
    pub rows: [i64; 8],
}
impl Field {
    pub fn new(kind: Family) -> Self {
        Self {
            kind,
            a: 0,
            b: 0,
            g: 0,
            t: 0,
            rows: [0; 8],
        }
    }
    pub fn h(&self, k: i64) -> i64 {
        if self.kind == Stair {
            (self.g * k + self.t).div_euclid(32)
        } else {
            self.g * k
        }
    }
    pub fn pred(&self, i: usize) -> i64 {
        self.a + self.b * (i / 32) as i64 + self.h((i % 32) as i64) + self.rows[i / 32]
    }
    pub fn errors(&self, q: &Grid) -> Grid {
        std::array::from_fn(|i| self.kind.d() * q[i] - self.pred(i))
    }
    // Moment recurrence and sparse corrections without expanding the grid.
    pub fn dot(&self, x: &Input, errors: &[(usize, i64)]) -> [i64; 8] {
        let a: i64 = x.iter().sum();
        let h = if self.kind == Stair {
            x.iter()
                .enumerate()
                .map(|(k, v)| self.h(k as i64) * v)
                .sum::<i64>()
        } else {
            self.g * x.iter().enumerate().map(|(k, v)| k as i64 * v).sum::<i64>()
        };
        let mut p = self.a * a + h;
        let mut y = std::array::from_fn(|r| {
            let v = p + self.rows[r] * a;
            p += self.b * a;
            v
        });
        for &(i, e) in errors {
            y[i / 32] += e * x[i % 32];
        }
        for v in &mut y {
            assert_eq!(*v % self.kind.d(), 0);
            *v /= self.kind.d();
        }
        y
    }
}
fn round(n: i128, d: i128) -> i128 {
    let (v, r) = (n.div_euclid(d), n.rem_euclid(d));
    v + i128::from(2 * r > d || (2 * r == d && v % 2 != 0))
}
// Centered coordinates have squared norms 256*21 and 256*341.
pub fn moments(q: &Grid) -> (i128, i128, i128) {
    let (mut sum, mut sq, mut u, mut v) = (0i128, 0i128, 0i128, 0i128);
    for (i, &z) in q.iter().enumerate() {
        let z = z as i128;
        sum += z;
        sq += z * z;
        u += (2 * (i / 32) as i128 - 7) * z;
        v += (2 * (i % 32) as i128 - 31) * z;
    }
    (u, v, 256 * sq - sum * sum)
}
fn mode(values: &mut [i64]) -> i64 {
    values.sort_unstable();
    let (mut best, mut freq, mut n) = (values[0], 0, 0);
    for i in 0..values.len() {
        if i == 0 || values[i] != values[i - 1] {
            n = 0;
        }
        n += 1;
        if n > freq {
            freq = n;
            best = values[i];
        }
    }
    best
}
pub fn cost(kind: Family, k: usize) -> usize {
    1 + kind.params()
        + if k == 0 {
            0
        } else {
            k * kind.width() + (2 + k).min(32)
        }
}
pub fn fit(q: &Grid, kind: Family) -> Field {
    let mut f = Field::new(kind);
    if kind == Row {
        for (r, row) in q.chunks_exact(32).enumerate() {
            let mut a: [i64; 32] = row.try_into().unwrap();
            f.rows[r] = mode(&mut a);
        }
        return f;
    }
    let mut best = None;
    let mut try_shape = |b, g, t| {
        f.b = b;
        f.g = g;
        f.t = t;
        f.a = 0;
        let mut z = f.errors(q);
        let mean = round(z.iter().map(|&v| v as i128).sum(), 256) as i64;
        let common = mode(&mut z);
        for a in [common, mean, z[127]] {
            let k = 256 - (z.partition_point(|&v| v <= a) - z.partition_point(|&v| v < a));
            if kind.width() == 1 && (z[0] - a < -128 || z[255] - a > 127) {
                continue;
            }
            let key = (cost(kind, k), k, a, b, g, t);
            if best.as_ref().is_none_or(|(old, _)| key < *old) {
                f.a = a;
                best = Some((key, f.clone()));
            }
        }
    };
    let (u, v, _) = moments(q);
    let d = kind.d() as i128;
    let b = round(2 * u * d, 256 * 21) as i64;
    let g = round(2 * v * d, 256 * 341) as i64;
    match kind {
        Constant => try_shape(0, 0, 0),
        Stair => {
            for p in [-8, -4, -2, 2, 4, 8] {
                for t in [0, 16] {
                    for db in -1..=1 {
                        try_shape(b + db, p, t);
                    }
                }
            }
        }
        _ => {
            for db in -1..=1 {
                for dg in -1..=1 {
                    try_shape(b + db, g + dg, 0);
                }
            }
        }
    }
    best.unwrap().1
}
