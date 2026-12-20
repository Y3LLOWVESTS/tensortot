// Construct an orthogonal basis from uncentered calibration states.
// The starting directions use fixed integer wave samples. Every power
// iteration removes components in the span already used.
const RANK15: usize = 96;
fn inner15(a: &State, b: &State) -> f32 {
    let mut y = [0f32; 8];
    for (x, z) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for j in 0..8 {
            y[j] += x[j] * z[j];
        }
    }
    y.iter().sum()
}
fn fit15(data: &[State]) -> Vec<State> {
    let mut gram = vec![[0f32; D]; D];
    for x in data {
        for (r, &a) in gram.iter_mut().zip(x) {
            for i in 0..D {
                r[i] += a * x[i];
            }
        }
    }
    let mut basis = Vec::<State>::new();
    let waves: Vec<_> = (0..2)
        .flat_map(|s| crate::paths::bank("orbit", s))
        .collect();
    for j in 0..RANK15 {
        let mut v: State =
            std::array::from_fn(|k| waves[j % waves.len()][(k + j * 7) % D] as f32 / 32768.);
        v[j] += 0.25;
        for _ in 0..5 {
            let mut z: State = std::array::from_fn(|k| inner15(&gram[k], &v));
            for _ in 0..2 {
                for r in &basis {
                    let p = inner15(&z, r);
                    for k in 0..D {
                        z[k] -= p * r[k];
                    }
                }
            }
            let inv = inner15(&z, &z).sqrt().recip();
            assert!(inv.is_finite());
            v = z.map(|x| x * inv);
        }
        basis.push(v);
    }
    basis
}
#[repr(C, align(32))]
struct Cluster {
    codes: [[u8; 32]; 24],
    d: [[f32; 8]; 3],
}
pub struct Subspace {
    basis: Vec<State>,
    rows: Vec<Cluster>,
    pub exact: usize,
    pub touched: usize,
}
impl Subspace {
    pub fn new(h: &Head, e: &Envelope, data: &[State]) -> Self {
        let basis = fit15(data);
        let mut rows = Vec::new();
        for rr in e.order.chunks_exact(8) {
            let mut b = Cluster {
                codes: [[0; 32]; 24],
                d: [[0.; 8]; 3],
            };
            for (lane, &r) in rr.iter().enumerate() {
                let w = weight(h, r).map(|v| v as f32);
                let z: [f32; 96] = std::array::from_fn(|j| inner15(&w, &basis[j]));
                for (k, chunk) in z.chunks_exact(32).enumerate() {
                    let d = chunk.iter().fold(1e-18f32, |a, x| a.max(x.abs())) / 31.;
                    b.d[k][lane] = d;
                    for (i, &x) in chunk.iter().enumerate() {
                        b.codes[8 * k + i / 4][4 * lane + i % 4] =
                            ((x / d).round().clamp(-31., 31.) as i32 + 31) as u8;
                    }
                }
            }
            rows.push(b);
        }
        Self {
            basis,
            rows,
            exact: 0,
            touched: 0,
        }
    }
    pub fn pick(&mut self, e: &mut Envelope, h: &Head, x: &State, pad: f32) -> usize {
        let q: [Input; 9] = std::array::from_fn(|j| Input::make(&x[j * 32..][..32]));
        e.score(&q, 0, FIRST);
        let (mut win, mut token) = (f32::NEG_INFINITY, usize::MAX);
        for i in 0..FIRST {
            if e.scores[i] > win || (e.scores[i] == win && e.ids[i] < token) {
                win = e.scores[i];
                token = e.ids[i];
            }
        }
        let v: State = std::array::from_fn(|i| q[i / 32].q[i % 32] as f32 * q[i / 32].d);
        let mut z = 0f64;
        let mut sq = 0f64;
        for i in 0..D {
            let a = q[i / 32].q[i % 32] as f64 * q[i / 32].d as f64;
            z += e.anchor[i] * a;
            sq += a * a;
        }
        let norm = sq.sqrt();
        let cut = e.bands.partition_point(|b| {
            (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + 1e-5 * (1. + norm)
                < win as f64
        });
        let end = U - GROUP * cut;
        self.exact = FIRST;
        self.touched = end;
        let mut groups = [[0i8; 32]; 3];
        let mut bias = [0i32; 3];
        let mut factor = [0f32; 3];
        for k in 0..3 {
            let proj: [f32; 32] = std::array::from_fn(|i| inner15(&self.basis[k * 32 + i], &v));
            let d = proj.iter().fold(1e-18f32, |a, x| a.max(x.abs())) / 63.;
            factor[k] = d;
            groups[k] = proj.map(|x| (x / d).round().clamp(-63., 63.) as i8);
            bias[k] = groups[k].iter().map(|&x| x as i32 * 31).sum();
        }
        // Each partial accumulator holds at most eight products of 62 by 63.
        let rows = &self.rows;
        if end > FIRST {
            crate::split(&mut e.scores[FIRST..end], |off, dst| unsafe {
                for (i, s) in dst.chunks_exact_mut(8).enumerate() {
                    let b = &rows[(FIRST + off) / 8 + i];
                    let mut score = _mm256_setzero_ps();
                    for k in 0..3 {
                        let mut acc = [_mm256_setzero_si256(); 2];
                        for j in 0..8 {
                            let w = _mm256_load_si256(b.codes[k * 8 + j].as_ptr().cast());
                            let a = _mm256_set1_epi32(
                                groups[k].as_ptr().cast::<i32>().add(j).read_unaligned(),
                            );
                            acc[j % 2] = _mm256_add_epi16(acc[j % 2], _mm256_maddubs_epi16(w, a));
                        }
                        let v = acc.map(|x| _mm256_madd_epi16(x, _mm256_set1_epi16(1)));
                        let dot = _mm256_sub_epi32(
                            _mm256_add_epi32(v[0], v[1]),
                            _mm256_set1_epi32(bias[k]),
                        );
                        let scale = _mm256_mul_ps(
                            _mm256_load_ps(b.d[k].as_ptr()),
                            _mm256_set1_ps(factor[k]),
                        );
                        score = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale, score);
                    }
                    _mm256_storeu_ps(s.as_mut_ptr(), score);
                }
            });
        }
        for i in (FIRST..end).step_by(8) {
            let mut mask = unsafe {
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                    _mm256_loadu_ps(e.scores[i..].as_ptr()),
                    _mm256_set1_ps(win - pad),
                )) as u32
            };
            while mask != 0 {
                let j = i + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if e.scores[j] < win - pad {
                    continue;
                }
                self.exact += 1;
                let r = e.order[j];
                let mut a = [0.];
                fast_project(
                    &h.packed[r * 306..][..306],
                    &h.unique_scales[r * 9..][..9],
                    &q,
                    &mut a,
                );
                if a[0] > win || (a[0] == win && e.ids[j] < token) {
                    win = a[0];
                    token = e.ids[j];
                }
            }
        }
        token
    }
}
