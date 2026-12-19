// Two opposite samples of the fixed-point field, and a permutation control.
// The float adapter only quantizes embeddings and reads the integer responses.
type Trace = [i32; 32];
struct Basis {
    w: [[i16; 288]; 32],
    cached: Vec<Trace>,
}
impl Basis {
    fn new(f: &Fold, shuffled: bool) -> Self {
        let w = std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                let col = if shuffled { (i * 109 + 37) % 288 } else { i };
                let j = (col % 128) as u32;
                let phase = vision::angle(j).wrapping_add((col / 128) as u32 * 37 * vision::U);
                let offset = (k as u32 / 2) * 11 * vision::U;
                let n = (k as u32 / 2 + 1) * 2;
                let a = vision::wave(phase, n, j, offset);
                let b = vision::wave(phase, n + 1, j, offset);
                let other = phase.wrapping_add(vision::H);
                assert_eq!(a, vision::wave(other, n, j, offset));
                assert_eq!(-b, vision::wave(other, n + 1, j, offset));
                ((a + if k % 2 == 0 { b } else { -b }) / 512) as i16
            })
        });
        let mut r = Self {
            w,
            cached: vec![[0; 32]; f.offset.len()],
        };
        for (token, &idx) in f.map.iter().enumerate() {
            if idx != usize::MAX {
                r.cached[idx] = r.project(&f.first.embedding(token));
            }
        }
        r
    }
    fn project(&self, e: &State) -> Trace {
        let q = e.map(|x| (x * 2048.).round().clamp(-127., 127.) as i32);
        std::array::from_fn(|k| {
            self.w[k]
                .iter()
                .zip(q)
                .map(|(&x, y)| i32::from(x) * y)
                .sum::<i32>()
                / 1024
        })
    }
}
#[derive(Default)]
pub struct History {
    prev: Option<usize>,
    state: Trace,
}
struct Features {
    keys: [usize; 2],
    v: [f32; 32],
}
const HASH: usize = 2048;
const START: usize = 2 * HASH;
impl History {
    fn advance(&mut self, f: &Fold, b: Option<&Basis>, token: usize, e: &State) -> Features {
        let prev = self.prev.replace(token).unwrap_or(32000);
        let keys = [token % HASH, HASH + ((prev * 1009 + token * 7919) % HASH)];
        let mut v = [0.; 32];
        if let Some(b) = b {
            let q = b
                .cached
                .get(f.map[token])
                .copied()
                .unwrap_or_else(|| b.project(e));
            let mut ss = 1.;
            for i in 0..32 {
                self.state[i] = (3 * self.state[i] + q[i]) / 4;
                v[i] = self.state[i] as f32;
                ss += v[i] * v[i];
            }
            let g = 1.5 / ss.sqrt();
            for x in &mut v {
                *x *= g;
            }
        }
        Features { keys, v }
    }
}
struct Model {
    map: Vec<Row>,
    basis: Option<Basis>,
}
pub struct Corrections([Model; 3]);
impl Model {
    fn apply(&self, x: &Features, mut s: Row) -> Row {
        for &i in &x.keys {
            for (a, &b) in s.iter_mut().zip(&self.map[i]) {
                *a += b;
            }
        }
        if self.basis.is_some() {
            for (&v, r) in x.v.iter().zip(&self.map[START..]) {
                for j in 0..256 {
                    s[j] += v * r[j];
                }
            }
        }
        s
    }
    fn fit(&mut self, samples: &[(Features, Row, usize)]) {
        let mut total = vec![[0.; 256]; self.map.len()];
        for pass in 0..5 {
            for i in 0..samples.len() {
                let (x, s, y) = &samples[(i + pass * 887) % samples.len()];
                let mut scores = self.apply(x, *s);
                let gold = scores[*y];
                scores[*y] = f32::NEG_INFINITY;
                let z = best(&scores);
                let gap = scores[z] + 1. - gold;
                if gap <= 0. {
                    continue;
                }
                let rate = (gap / (4. + 2. * x.v.iter().map(|v| v * v).sum::<f32>())).min(0.6);
                for &key in &x.keys {
                    self.map[key][*y] += rate;
                    self.map[key][z] -= rate;
                }
                if self.basis.is_some() {
                    for (r, &v) in self.map[START..].iter_mut().zip(&x.v) {
                        r[*y] += rate * v;
                        r[z] -= rate * v;
                    }
                }
            }
            for (tot, r) in total.iter_mut().zip(&self.map) {
                for j in 0..256 {
                    tot[j] += 0.2 * r[j];
                }
            }
        }
        self.map = total;
    }
}
impl Fold {
    pub fn learn(
        &self,
        traj: &[(usize, bool, State, State)],
        samples: &[(State, usize)],
    ) -> Corrections {
        assert_eq!(traj.len(), samples.len());
        let base: Vec<_> = traj
            .iter()
            .map(|(t, _, e, a)| self.scores(*t, e, a))
            .collect();
        Corrections(std::array::from_fn(|mode| {
            let mut model = Model {
                map: vec![[0.; 256]; START + 32],
                basis: (mode != 0).then(|| Basis::new(self, mode == 2)),
            };
            let mut h = History::default();
            let mut rows = Vec::new();
            for (i, (t, start, e, _)) in traj.iter().enumerate() {
                if *start {
                    h = History::default();
                }
                let x = h.advance(self, model.basis.as_ref(), *t, e);
                if let Some(y) = self.ids.iter().position(|&id| id == samples[i].1) {
                    rows.push((x, base[i], y));
                }
            }
            model.fit(&rows);
            model
        }))
    }
    pub fn corrected(
        &self,
        l: &Lab,
        c: &Corrections,
        k: usize,
        h: &mut History,
        t: usize,
        kv: &mut Cache,
    ) -> usize {
        let (e, a) = l.panels.context(t, kv, &self.first, &l.tiles);
        let m = &c.0[k];
        let x = h.advance(self, m.basis.as_ref(), t, &e);
        self.ids[best(&m.apply(&x, self.scores(t, &e, &a)))]
    }
}
