// Every byte is an index. The even bytes select planes 0 and 1,
// the odd bytes select 2 and 3. Each lane of the 128-bit shuffle
// sees the entire table. No coefficient array is reconstructed.
#[inline(always)]
unsafe fn mix35(table: __m128i, even: __m256i, odd: __m256i) -> __m256i {
    let t = _mm256_broadcastsi128_si256(table);
    let a = _mm256_maddubs_epi16(_mm256_shuffle_epi8(t, even), _mm256_set1_epi16(0x0401));
    let b = _mm256_maddubs_epi16(_mm256_shuffle_epi8(t, odd), _mm256_set1_epi16(0x0802));
    _mm256_add_epi16(a, b)
}
#[inline(always)]
unsafe fn integer35<const B: usize>(w: &Codes35, t: &Table35<B>) -> [__m256i; 3] {
    let mask = _mm256_set1_epi8(15);
    let mut lo = [_mm256_setzero_si256(); 3];
    let mut hi = lo;
    for g in 0..8 {
        let raw = _mm256_load_si256(w.0[g].as_ptr().cast());
        let even = _mm256_and_si256(raw, mask);
        let odd = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
        for d in 0..3 {
            let [l, h] = read_ink35(&t.entries[g][d]);
            lo[d] = _mm256_add_epi16(lo[d], mix35(l, even, odd));
            hi[d] = _mm256_add_epi16(hi[d], mix35(h, even, odd));
        }
    }
    // Unsigned byte-plane sums are <= 8*15*255 = 30600. Recombine
    // modulo 2^16. Since |floor(P/2)| <= 256 the true signed sum
    // is within +/-30720. Widen it BEFORE applying the offset.
    std::array::from_fn(|d| _mm256_add_epi16(lo[d], _mm256_slli_epi16::<8>(hi[d])))
}
#[inline(always)]
unsafe fn widen35<const H: bool>(acc: __m256i, bias: i32) -> __m256i {
    let v = if H {
        _mm256_extracti128_si256::<1>(acc)
    } else {
        _mm256_castsi256_si128(acc)
    };
    _mm256_add_epi32(_mm256_cvtepi16_epi32(v), _mm256_set1_epi32(bias))
}
#[inline(always)]
unsafe fn combine35<const H: bool>(z: &[__m256i; 3], offset: &[i32; 3]) -> __m256 {
    let value = |d: usize| _mm256_cvtepi32_ps(widen35::<H>(z[d], offset[d]));
    let y = _mm256_add_ps(value(0), _mm256_mul_ps(value(1), _mm256_set1_ps(1. / 254.)));
    _mm256_add_ps(
        y,
        _mm256_mul_ps(value(2), _mm256_set1_ps(1. / (254. * 254.))),
    )
}
#[inline(always)]
unsafe fn stripe35<const B: usize>(
    view: View35,
    table: &Tables35<B>,
    stripe: usize,
    half: usize,
    side: usize,
) -> [__m256; 2] {
    let mut running = [_mm256_setzero_ps(); 2];
    for (b, t) in table.iter().enumerate() {
        let idx = (stripe * B35 + b) * 2 + side;
        let z = integer35(&view.words[idx][half], t);
        let scale = &view.scales[idx].0;
        let fac = _mm256_set1_ps(t.scale);
        let low = _mm256_mul_ps(fac, _mm256_loadu_ps(scale.as_ptr().add(half * 16)));
        let high = _mm256_mul_ps(fac, _mm256_loadu_ps(scale.as_ptr().add(half * 16 + 8)));
        running[0] = _mm256_add_ps(
            running[0],
            _mm256_mul_ps(combine35::<false>(&z, &t.offset), low),
        );
        running[1] = _mm256_add_ps(
            running[1],
            _mm256_mul_ps(combine35::<true>(&z, &t.offset), high),
        );
    }
    running
}
#[inline]
fn apply35<const B: usize>(v: View35, t: &Tables35<B>) -> [f32; F] {
    let mut out = [0.; F];
    crate::split(&mut out, |start, ys| unsafe {
        // Four workers get exactly six 32-row stripes apiece.
        for (i, slice) in ys.chunks_exact_mut(32).enumerate() {
            let stripe = start / 32 + i;
            for half in 0..2 {
                let g = stripe35(v, t, stripe, half, 0);
                let u = stripe35(v, t, stripe, half, 1);
                let p = slice.as_mut_ptr().add(16 * half);
                _mm256_storeu_ps(p, gate8(g[0], u[0]));
                _mm256_storeu_ps(p.add(8), gate8(g[1], u[1]));
            }
        }
    });
    out
}
