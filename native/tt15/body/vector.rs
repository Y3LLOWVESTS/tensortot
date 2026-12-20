// exp(r) on [-ln(2)/2,ln(2)/2], degree 7, followed by an exact power of two.
// Outside the normal range use the same scalar expression as the control.
#[inline(always)]
unsafe fn gate8(g: __m256, u: __m256) -> __m256 {
    let f = |a| _mm256_set1_ps(a);
    let x = _mm256_sub_ps(f(0.), g);
    if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
        _mm256_andnot_ps(f(-0.), g),
        f(80.),
    )) != 0
    {
        let a = std::mem::transmute::<__m256, [f32; 8]>(g);
        let b = std::mem::transmute::<__m256, [f32; 8]>(u);
        return std::mem::transmute::<[f32; 8], __m256>(std::array::from_fn(|i| {
            a[i] / (1. + (-a[i]).exp()) * b[i]
        }));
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
    _mm256_mul_ps(
        u,
        _mm256_div_ps(g, _mm256_add_ps(f(1.), _mm256_mul_ps(power, y))),
    )
}
#[inline]
fn activate(g: &[f32; 2 * F]) -> [f32; F] {
    let mut a = [0.; F];
    unsafe {
        for i in (0..F).step_by(8) {
            let x = _mm256_loadu_ps(g.as_ptr().add(i));
            let y = _mm256_loadu_ps(g.as_ptr().add(i + F));
            _mm256_storeu_ps(a.as_mut_ptr().add(i), gate8(x, y));
        }
    }
    a
}
// Value reduction uses six explicit AVX registers per head.
#[inline]
fn horizontal(q: &State, k: &Cache, b: usize, t: usize, head: usize, dst: &mut [f32]) {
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
    let mut sum = 0.;
    for v in &mut scores[..count] {
        *v = (*v - peak).exp();
        sum += *v;
    }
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
