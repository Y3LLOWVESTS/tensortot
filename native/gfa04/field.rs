include!("../gfa03/field.rs");

// For each 8-bit escape mask, map set positions to contiguous exception indices.
// pshufb zeros the lanes whose selector has bit 7 set.
const fn ranks() -> [i64; 256] {
    let mut table = [0; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut sel = [128u8; 8];
        let (mut j, mut count) = (0, 0u8);
        while j < 8 {
            if (m >> j) & 1 != 0 {
                sel[j] = count;
                count += 1;
            }
            j += 1;
        }
        table[m] = i64::from_le_bytes(sel);
        m += 1;
    }
    table
}
static RANK: [i64; 256] = ranks();

// Expand up to eight packed nibbles starting at either half-byte.
// A short last word is zero extended, never read past the slice.
#[inline(always)]
unsafe fn expand(data: &[u8], n: usize, bits: u8, offset: i32) -> __m128i {
    let tail = &data[n / 2..];
    let mut buf = [0u8; 8];
    let size = tail.len().min(5);
    buf[..size].copy_from_slice(&tail[..size]);
    let word = _mm_cvtsi32_si128((u64::from_le_bytes(buf) >> ((n & 1) * 4)) as i32);
    let q = _mm_and_si128(_mm_unpacklo_epi8(word, _mm_srli_epi16::<4>(word)), _mm_set1_epi8(15));
    let error = _mm_sub_epi8(q, _mm_set1_epi8(offset as i8));
    _mm_shuffle_epi8(error, _mm_cvtsi64_si128(RANK[bits as usize]))
}

// Same mask bank and nibble stream as GFA03. Two rows share the input octet.
#[inline(always)]
pub unsafe fn hybrid_dot(
    data: &mut &[u8],
    bank: &Bank,
    idx: usize,
    x: &[i8],
) -> [i32; 16] {
    const P: usize = 3;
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
            let at = 32 * idx + 8 * g;
            let octet = i64::from_le_bytes(std::array::from_fn(|i| x[at + i] as u8));
            let act = _mm256_cvtepi8_epi16(_mm_set1_epi64x(octet));
            for r in (0..16).step_by(2) {
                let a = expand(data, n, bytes[r], base[r] + 7);
                n += bytes[r].count_ones() as usize;
                let b = expand(data, n, bytes[r+1], base[r+1] + 7);
                n += bytes[r+1].count_ones() as usize;
                let err = _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(a, b));
                let p = _mm256_madd_epi16(err, act);
                let sums: [i32; 8] = std::mem::transmute(p);
                correction[r] += sums[..4].iter().sum::<i32>();
                correction[r+1] += sums[4..].iter().sum::<i32>();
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
