// TT34, Intel model adapter. The code arithmetic is integer. Floating point
// begins at the original Three digit combination and row scale boundary.
#[derive(Clone, Copy)]
struct Input34 {
    x: Digits,
    start: [__m256i; 3],
}
#[inline(always)]
unsafe fn seed34<const M: usize>(c: &Code) -> __m256i {
    // Two independent half dots per output row. Each uses positions 0,1
    // or 2,3 of each quartet. Sum the input offset once for all rows.
    let v = _mm256_loadu_si256(c.q.as_ptr().cast());
    let s = _mm256_maddubs_epi16(_mm256_set1_epi8(8), v);
    let four = _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    let two = _mm_add_epi16(four, _mm_srli_si128::<8>(four));
    let one = _mm_add_epi16(two, _mm_srli_si128::<4>(two));
    let a = _mm_sub_epi16(_mm_setzero_si128(), _mm_shuffle_epi32::<0>(one));
    let b = if M == 1 { a } else { _mm_add_epi16(a, a) };
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
}
#[inline(always)]
unsafe fn input34<const M: usize>(x: Digits) -> Input34 {
    let start = [
        seed34::<M>(&x.high),
        seed34::<M>(&x.low),
        seed34::<M>(&x.tail),
    ];
    Input34 { x, start }
}
#[inline(always)]
unsafe fn add34(s: &mut [__m256i; 3], w: __m256i, x: &Digits, k: usize) {
    for (i, c) in [&x.high, &x.low, &x.tail].iter().enumerate() {
        let q = _mm256_set1_epi32(c.q[k]);
        s[i] = _mm256_add_epi16(s[i], _mm256_maddubs_epi16(w, q));
    }
}

#[inline(always)]
unsafe fn finish34<const M: usize>(s: __m256i) -> __m256i {
    let z = _mm256_madd_epi16(s, _mm256_set1_epi16(1));
    if M == 1 {
        z
    } else {
        // [A,Delta] -> [A,A+Delta]. Integrate the responses only.
        _mm256_add_epi32(z, _mm256_permute2x128_si256::<0x08>(z, z))
    }
}

// Safety: exactly 4 (Fold4) or 8 (Bytes / Delta8) aligned Plane34 values
// must be readable. Each coefficient in a maddubs pair is at most 31.
// Each final centered half is at most 16*15*128 in magnitude. Intermediate
// adds in the i16 ring are intentional. The final signed lift is unique.
#[inline(always)]
unsafe fn integer34<const M: usize>(p: *const Plane34, q: &Input34) -> [__m256i; 3] {
    let mut s = q.start;
    if M == 3 {
        for k in 0..4 {
            let raw = _mm256_load_si256(p.add(k).cast());
            let mask = _mm256_set1_epi8(15);
            let a = _mm256_and_si256(raw, mask);
            let r = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
            // r = (b-a) mod 16. The carry distinguishes the two possible
            // signed differences. Keep the +16 bias for unsigned maddubs.
            let carry = _mm256_cmpgt_epi8(_mm256_add_epi8(a, r), mask);
            let d = _mm256_or_si256(r, _mm256_andnot_si256(carry, _mm256_set1_epi8(16)));
            add34(&mut s, _mm256_permute2x128_si256::<0x20>(a, d), &q.x, k);
            add34(&mut s, _mm256_permute2x128_si256::<0x31>(a, d), &q.x, k + 4);
        }
    } else {
        for k in 0..8 {
            add34(&mut s, _mm256_load_si256(p.add(k).cast()), &q.x, k);
        }
    }
    [
        finish34::<M>(s[0]),
        finish34::<M>(s[1]),
        finish34::<M>(s[2]),
    ]
}
#[inline(always)]
unsafe fn value34<const M: usize>(p: *const Plane34, q: &Input34) -> __m256 {
    let [a, b, c] = integer34::<M>(p, q);
    let first = _mm256_add_ps(
        _mm256_cvtepi32_ps(a),
        _mm256_mul_ps(_mm256_cvtepi32_ps(b), _mm256_set1_ps(1. / 254.)),
    );
    _mm256_add_ps(
        first,
        _mm256_mul_ps(_mm256_cvtepi32_ps(c), _mm256_set1_ps(1. / (254. * 254.))),
    )
}
impl Map34 {
    // Only encoded planes, shared original scales and activations enter
    // this function. No Matrix or raw checkpoint argument is available.
    #[inline]
    fn project<const M: usize, const WIDTH: usize, const OUT: usize, const GATE: bool>(
        &self,
        scales: &[f32],
        x: &[f32],
    ) -> [f32; OUT] {
        let sides = if GATE { 2 } else { 1 };
        let stride = if M == 3 { 4 } else { 8 };
        assert!(M >= 1 && M <= 3 && OUT % 32 == 0 && WIDTH * 32 == x.len() && x.len() == self.cols);
        assert_eq!(self.rows, sides * OUT);
        assert_eq!(self.data.len(), stride * (self.rows / 8) * WIDTH);
        assert_eq!(scales.len(), self.rows * WIDTH);
        let q: [Input34; WIDTH] =
            std::array::from_fn(|j| unsafe { input34::<M>(quant::<3>(&x[j * 32..][..32])) });
        let mut out = [0.; OUT];
        crate::split(&mut out, |start, ys| unsafe {
            for (rr, dst) in ys.chunks_exact_mut(8).enumerate() {
                let row = start + rr * 8;
                let mut acc = [_mm256_setzero_ps(); 2];
                for (j, d) in q.iter().enumerate() {
                    for h in 0..sides {
                        let t = ((row + h * OUT) / 8) * WIDTH + j;
                        let w = self.data.as_ptr().add(t * stride);
                        let v = value34::<M>(w, d);
                        let factor = _mm256_mul_ps(
                            _mm256_loadu_ps(scales.as_ptr().add(8 * t)),
                            _mm256_set1_ps(d.x.scale),
                        );
                        acc[h] = _mm256_add_ps(acc[h], _mm256_mul_ps(v, factor));
                    }
                }
                let y = if GATE { gate8(acc[0], acc[1]) } else { acc[0] };
                _mm256_storeu_ps(dst.as_mut_ptr(), y);
            }
        });
        out
    }
}
#[cfg(test)]
include!("checks.rs");
