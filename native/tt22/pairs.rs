// Reuse TT12's packed matrix, handing both sides of each channel to the same worker.
fn paired_gate<const N: usize>(w: &Matrix, x: &State) -> [f32; F] {
    const BLOCKS: usize = D / 32;
    assert_eq!(w.data.len(), 2 * F * BLOCKS * 16);
    assert_eq!(w.scales.len(), 2 * F * BLOCKS);
    let digits: [Digits; BLOCKS] = std::array::from_fn(|j| quant::<N>(&x[32 * j..32 * j + 32]));
    let mut out = [0.; F];
    crate::split(&mut out, |start, ys| unsafe {
        for (r, o) in ys.chunks_exact_mut(8).enumerate() {
            let mut a = [_mm256_setzero_ps(); 2];
            for (j, d) in digits.iter().enumerate() {
                for h in 0..2 {
                    let i = (start + 8 * r + h * F) * BLOCKS + 8 * j;
                    let v = dual_code::<N>(w.data.as_ptr().add(16 * i), d);
                    let factor = _mm256_mul_ps(
                        _mm256_loadu_ps(w.scales.as_ptr().add(i)),
                        _mm256_set1_ps(d.scale),
                    );
                    a[h] = _mm256_add_ps(a[h], _mm256_mul_ps(v, factor));
                }
            }
            _mm256_storeu_ps(o.as_mut_ptr(), gate8(a[0], a[1]));
        }
    });
    out
}
// Two simultaneous phase components, same multiply and add order as the control.
fn rotary(q: &mut State, k: &mut State, r: &[(f32, f32); H / 2]) {
    unsafe {
        for j in (0..H).step_by(8) {
            let c = _mm256_setr_ps(
                r[j / 2].1,
                r[j / 2].1,
                r[j / 2 + 1].1,
                r[j / 2 + 1].1,
                r[j / 2 + 2].1,
                r[j / 2 + 2].1,
                r[j / 2 + 3].1,
                r[j / 2 + 3].1,
            );
            let s = _mm256_setr_ps(
                -r[j / 2].0,
                r[j / 2].0,
                -r[j / 2 + 1].0,
                r[j / 2 + 1].0,
                -r[j / 2 + 2].0,
                r[j / 2 + 2].0,
                -r[j / 2 + 3].0,
                r[j / 2 + 3].0,
            );
            for v in [&mut *q, &mut *k] {
                for i in (j..D).step_by(H) {
                    let p = v.as_mut_ptr().add(i);
                    let x = _mm256_loadu_ps(p);
                    let z = _mm256_add_ps(
                        _mm256_mul_ps(c, x),
                        _mm256_mul_ps(s, _mm256_permute_ps::<0xb1>(x)),
                    );
                    _mm256_storeu_ps(p, z);
                }
            }
        }
    }
}
// Softmax shares the TT15 gate range reduction. Scores are shifted by their max.
#[inline(always)]
unsafe fn exp8(x: __m256) -> __m256 {
    let f = |a| _mm256_set1_ps(a);
    if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(x, f(-80.))) != 0 {
        let a = std::mem::transmute::<__m256, [f32; 8]>(x);
        return std::mem::transmute::<[f32; 8], __m256>(a.map(f32::exp));
    }
    let n = _mm256_cvtps_epi32(_mm256_mul_ps(x, f(std::f32::consts::LOG2_E)));
    let z = _mm256_cvtepi32_ps(n);
    let r = _mm256_fnmadd_ps(
        z,
        f(1.4286068e-6),
        _mm256_fnmadd_ps(z, f(0.693145751953125), x),
    );
    let mut y = f(1. / 5040.);
    for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        y = _mm256_fmadd_ps(y, r, f(c));
    }
    let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        n,
        _mm256_set1_epi32(127),
    )));

    _mm256_mul_ps(power, y)
}
// Value reduction uses six explicit AVX registers per head.
#[inline]
fn lanes(q: &State, k: &Cache, b: usize, t: usize, head: usize, dst: &mut [f32]) {
    let h = head * H;
    let count = t + 1;
    let mut scores = [0f32; MAX];
    let den = (H as f32).sqrt();
    let query = &q[h..h + H];
    for (j, v) in scores[..count].iter_mut().enumerate() {
        let key = &k.key[b + j][h..h + H];
        *v = dot(query, key) / den;
    }
    let peak = scores[..count]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    scores[count..(count + 7) / 8 * 8].fill(peak);
    for a in scores[..(count + 7) / 8 * 8].chunks_exact_mut(8) {
        unsafe {
            _mm256_storeu_ps(
                a.as_mut_ptr(),
                exp8(_mm256_sub_ps(
                    _mm256_loadu_ps(a.as_ptr()),
                    _mm256_set1_ps(peak),
                )),
            );
        }
    }
    let sum: f32 = scores[..count].iter().sum();
    let mut a = [0f32; H];
    unsafe {
        let mut v = [_mm256_setzero_ps(); 6];
        for (j, &s) in scores[..count].iter().enumerate() {
            let w = _mm256_set1_ps(s / sum);
            let row = &k.value[b + j][h..h + H];
            for i in 0..6 {
                v[i] = _mm256_add_ps(
                    v[i],
                    _mm256_mul_ps(w, _mm256_loadu_ps(row.as_ptr().add(8 * i))),
                );
            }
        }
        for i in 0..6 {
            _mm256_storeu_ps(a.as_mut_ptr().add(8 * i), v[i]);
        }
    }
    dst.copy_from_slice(&a);
}
