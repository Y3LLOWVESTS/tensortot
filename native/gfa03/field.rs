use crate::codec::*;
use std::arch::x86_64::*;

// Each 128-bit half covers one quartet. Build the first eight subset sums,
// then the other eight by the antipodal complement identity.
struct Pair {
    lo: __m256i,
    hi: __m256i,
}
pub struct Bank {
    tables: Vec<Pair>,
    pub sums: Vec<i32>,
}
pub fn subset(x: &[i8]) -> [i16; 16] {
    let mut lut = [0i16; 16];
    let sum = x.iter().map(|&v| v as i16).sum::<i16>();
    for m in 1usize..8 {
        lut[m] = lut[m & (m - 1)] + x[m.trailing_zeros() as usize] as i16;
    }
    for m in 0..8 {
        lut[15 - m] = sum - lut[m];
    }
    lut
}
impl Bank {
    pub fn new(x: &[i8]) -> Self {
        assert_eq!(x.len(), WIDTH);
        let tables = x
            .chunks_exact(8)
            .map(|a| {
                let (mut lo, mut hi) = ([0u8; 32], [0u8; 32]);
                for (i, v) in subset(&a[..4])
                    .into_iter()
                    .chain(subset(&a[4..]))
                    .enumerate()
                {
                    [lo[i], hi[i]] = v.to_le_bytes();
                }
                // These are bitwise moves between equal-sized, initialized types.
                unsafe {
                    Pair {
                        lo: std::mem::transmute::<[u8; 32], __m256i>(lo),
                        hi: std::mem::transmute::<[u8; 32], __m256i>(hi),
                    }
                }
            })
            .collect();
        Self {
            tables,
            sums: crate::sums(x),
        }
    }
}
#[inline(always)]
unsafe fn lookup(t: &Pair, m: __m128i) -> (__m256i, __m256i) {
    let idx = _mm256_and_si256(
        _mm256_set1_epi8(15),
        _mm256_set_m128i(_mm_srli_epi16::<4>(m), m),
    );
    let l = _mm256_shuffle_epi8(t.lo, idx);
    let h = _mm256_shuffle_epi8(t.hi, idx);
    (_mm256_unpacklo_epi8(l, h), _mm256_unpackhi_epi8(l, h))
}
#[inline(always)]
unsafe fn merge(v: __m256i) -> __m256i {
    _mm256_add_epi32(
        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)),
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v)),
    )
}
// P is always three or four. Each half accumulates at most
// 16 * 128 * 15 = 30,720, so the i16 lanes cannot overflow.
#[inline(always)]
pub unsafe fn dot<const P: usize>(
    data: &mut &[u8],
    bank: &Bank,
    idx: usize,
    x: &[i8],
) -> [i32; 16] {
    let c = take(data, if P == 3 { 8 } else { 0 });
    let masks = take(data, 64 * P);
    let mut lo = _mm256_setzero_si256();
    let mut hi = lo;
    let mut correction = [0; 16];
    let mut base = [0; 16];
    let mut n = 0usize;
    if P == 3 {
        for r in 0..16 {
            base[r] = nibble(c, r) as i32 - 3;
            correction[r] = base[r] * bank.sums[idx];
        }
    }
    for g in 0..4 {
        let t = &bank.tables[4 * idx + g];
        let mut flags = _mm_set1_epi8(-1);
        let mut a = _mm256_setzero_si256();
        let mut b = a;
        for p in (0..P).rev() {
            // The exact-length slice above has 4*P consecutive 16-byte loads.
            let m = _mm_loadu_si128(masks.as_ptr().add(16 * (g * P + p)).cast());
            flags = _mm_and_si128(flags, m);
            let (u, v) = lookup(t, m);
            a = _mm256_add_epi16(_mm256_add_epi16(a, a), u);
            b = _mm256_add_epi16(_mm256_add_epi16(b, b), v);
        }
        lo = _mm256_add_epi16(lo, a);
        hi = _mm256_add_epi16(hi, b);
        if P == 3 {
            let bytes: [u8; 16] = std::mem::transmute(flags);
            for r in 0..16 {
                let mut bits = bytes[r];
                while bits != 0 {
                    let k = g * 8 + bits.trailing_zeros() as usize;
                    let e = nibble(data, n) as i32 - base[r] - 7;
                    correction[r] += e * x[32 * idx + k] as i32;
                    n += 1;
                    bits &= bits - 1;
                }
            }
        }
    }
    take(data, n.div_ceil(2));
    let l: [i32; 8] = std::mem::transmute(merge(lo));
    let h: [i32; 8] = std::mem::transmute(merge(hi));
    for i in 0..8 {
        correction[i] += l[i];
        correction[i + 8] += h[i];
    }
    correction
}
