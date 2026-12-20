// One scale per residual row. Split each row into a common direction,
// a signed four-bit approximation and a per-row error radius.
#[repr(C, align(32))]
struct Bucket {
    scale: [f32; 8],
    anchor: [f32; 8],
    error: [f32; 8],
    size: [f32; 8],
    codes: [[u8; 32]; 36],
}
pub struct Filter {
    rows: Vec<Bucket>,
    pub exact: usize,
    pub touched: usize,
}
impl Filter {
    pub fn new(h: &Head, e: &Envelope) -> Self {
        let mut rows = Vec::new();
        let aa = product(&e.anchor, &e.anchor);
        for group in e.order.chunks_exact(8) {
            let mut b = Bucket {
                scale: [0.; 8],
                anchor: [0.; 8],
                error: [0.; 8],
                size: [0.; 8],
                codes: [[0; 32]; 36],
            };
            for (j, &r) in group.iter().enumerate() {
                let w = weight(h, r);
                b.anchor[j] = (product(&w, &e.anchor) / aa) as f32;
                let v: Vector = std::array::from_fn(|i| w[i] - b.anchor[j] as f64 * e.anchor[i]);
                let d = (v.iter().fold(1e-20f64, |s, x| s.max(x.abs())) / 7.) as f32;
                b.scale[j] = d;
                let (mut err, mut sq) = (0., 0.);
                for (i, &y) in v.iter().enumerate() {
                    let z = (y / d as f64).round().clamp(-7., 7.) as i32;
                    let est = z as f64 * d as f64;
                    err += (est - y).powi(2);
                    sq += est * est;
                    b.codes[i / 8][j * 4 + i % 4] |= ((z + 7) as u8) << (4 * (i / 4 % 2));
                }
                b.error[j] = err.sqrt() as f32;
                b.size[j] = sq.sqrt() as f32;
                assert!(b.size[j] < 2. && b.error[j] < 1.);
            }
            rows.push(b);
        }
        Self {
            rows,
            exact: 0,
            touched: 0,
        }
    }
    pub fn pick<const AUDIT: bool>(
        &mut self,
        e: &mut Envelope,
        h: &Head,
        p: &Packed,
        x: &State,
    ) -> usize {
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
        let peak = v.iter().fold(1e-18f32, |s, x| s.max(x.abs()));
        let d = peak / 15.;
        let small = v.map(|o| (o / d).round().clamp(-15., 15.) as i8);
        let mut z = 0f64;
        let mut sq = 0f64;
        let mut err = 0f64;
        let mut bias = 0i32;
        for i in 0..D {
            let a = q[i / 32].q[i % 32] as f64 * q[i / 32].d as f64;
            z += a * e.anchor[i];
            sq += a * a;
            err += (a - d as f64 * small[i] as f64).powi(2);
            bias += small[i] as i32 * 7;
        }
        let norm = sq.sqrt();
        assert!(norm.is_finite() && norm <= 1e7 && win.is_finite());
        let slack = 4e-5 * (1. + norm);
        let cut = e.bands.partition_point(|b| {
            (if z >= 0. { b.hi } else { b.lo }) * z + b.radius * norm + slack < win as f64
        });
        let end = U - cut * GROUP;
        let error = err.sqrt() as f32;
        self.touched = end;
        self.exact = FIRST;
        if end > FIRST {
            let rows = &self.rows;
            crate::split(&mut e.scores[FIRST..end], |start, out| unsafe {
                for (j, s) in out.chunks_exact_mut(8).enumerate() {
                    let b = &rows[(start + FIRST) / 8 + j];
                    let mut sums = [_mm256_setzero_si256(); 4];
                    let mask = _mm256_set1_epi8(15);
                    for block in 0..9 {
                        for i in 0..4 {
                            let a = block * 4 + i;
                            let w = _mm256_load_si256(b.codes[a].as_ptr().cast());
                            let x = small.as_ptr().add(8 * a).cast::<i32>();
                            let p = _mm256_maddubs_epi16(
                                _mm256_and_si256(w, mask),
                                _mm256_set1_epi32(x.read_unaligned()),
                            );
                            let q = _mm256_maddubs_epi16(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask),
                                _mm256_set1_epi32(x.add(1).read_unaligned()),
                            );
                            sums[i] = _mm256_add_epi16(sums[i], _mm256_add_epi16(p, q));
                        }
                    }
                    let sum = _mm256_add_epi16(
                        _mm256_add_epi16(sums[0], sums[1]),
                        _mm256_add_epi16(sums[2], sums[3]),
                    );
                    let dot = _mm256_sub_epi32(
                        _mm256_madd_epi16(sum, _mm256_set1_epi16(1)),
                        _mm256_set1_epi32(bias),
                    );
                    let ld = |v: &[f32; 8]| _mm256_loadu_ps(v.as_ptr());
                    let a = _mm256_mul_ps(_mm256_set1_ps(d), ld(&b.scale));
                    let mid = _mm256_fmadd_ps(
                        a,
                        _mm256_cvtepi32_ps(dot),
                        _mm256_mul_ps(ld(&b.anchor), _mm256_set1_ps(z as f32)),
                    );
                    let pad = _mm256_fmadd_ps(
                        ld(&b.error),
                        _mm256_set1_ps(norm as f32),
                        _mm256_fmadd_ps(
                            ld(&b.size),
                            _mm256_set1_ps(error),
                            _mm256_set1_ps(slack as f32),
                        ),
                    );
                    _mm256_storeu_ps(s.as_mut_ptr(), _mm256_add_ps(mid, pad));
                }
            });
        }
        if AUDIT {
            for i in 0..U {
                let score = p.scores[e.order[i]];
                if i < FIRST {
                    assert_eq!(score.to_bits(), e.scores[i].to_bits());
                } else if i < end {
                    assert!(score <= e.scores[i]);
                } else {
                    assert!(score < win);
                }
            }
        }
        for i in (FIRST..end).step_by(8) {
            let mut bits = unsafe {
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(
                    _mm256_loadu_ps(e.scores[i..].as_ptr()),
                    _mm256_set1_ps(win),
                )) as u32
            };
            while bits != 0 {
                let j = i + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if e.scores[j] < win {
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
                if AUDIT {
                    assert_eq!(a[0].to_bits(), p.scores[r].to_bits());
                }
                if a[0] > win || (a[0] == win && e.ids[j] < token) {
                    win = a[0];
                    token = e.ids[j];
                }
            }
        }
        token
    }
}
