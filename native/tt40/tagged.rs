// TT22 lane arithmetic with the value source selected by a layer-zero tag.
#[inline]
fn tagged(
    q0: &Tags,
    first: &First,
    q: &State,
    k: &Cache,
    b: usize,
    t: usize,
    head: usize,
    dst: &mut [f32],
) {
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
                wave_exp::<0>(_mm256_sub_ps(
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
            let row = &resolve(first, q0, k, j)[h..h + H];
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
