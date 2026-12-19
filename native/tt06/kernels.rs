// Experimental CPU adapter for the frozen TinyStories model.
use std::arch::x86_64::*;

impl Fused<'_> {
    pub fn step_mode<const M: usize>(&self, t: usize, kv: &mut Cache) -> State {
        self.0.fused::<M>(t, kv, 0, None, |_, _, _, _, _| {})
    }
    pub fn pack_panels(&mut self) -> usize {
        let mut bytes = 0;
        for l in &mut self.0.layers {
            for (m, n) in [
                (&mut l.q, 9),
                (&mut l.o, 9),
                (&mut l.gate, 9),
                (&mut l.down, 24),
            ] {
                let mut data = Vec::with_capacity(m.scales.len() * 16);
                let mut scales = Vec::with_capacity(m.scales.len());
                for base in (0..m.scales.len()).step_by(8 * n) {
                    for j in 0..n {
                        for r in 0..8 {
                            scales.push(m.scales[base + r * n + j]);
                        }
                        for g in 0..4 {
                            for r in 0..8 {
                                let p = 18 * (base + r * n + j) + 2 + g * 4;
                                data.extend_from_slice(&m.data[p..p + 4]);
                            }
                        }
                    }
                }
                assert_eq!(data.len(), 16 * m.scales.len());
                assert_eq!(scales.len(), m.scales.len());
                // Lossless layout invariant. Both nibbles and the original block scale must survive.
                for (i, q) in m.data.chunks_exact(18).enumerate() {
                    let a = (i / n / 8 * n + i % n) * 8;
                    let r = i / n % 8;
                    assert_eq!(m.scales[i].to_bits(), scales[a + r].to_bits());
                    for k in 0..16 {
                        assert_eq!(q[k + 2], data[a * 16 + k / 4 * 32 + r * 4 + k % 4]);
                    }
                }
                bytes += data.len() + scales.len() * 4;
                m.data = data;
                m.scales = scales;
            }
        }
        bytes
    }
    pub fn compare_cache(a: &Cache, b: &Cache) {
        assert_eq!(a.pos, b.pos);
        for l in 0..L {
            let t = l * MAX + a.pos - 1;
            for (x, y) in [(&a.key[t], &b.key[t]), (&a.value[t], &b.value[t])] {
                assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
            }
        }
    }
}
#[inline]
fn project_mode<const M: usize, const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    match M {
        0 => mul(w, x),
        1 => tile(w, x),
        3 => integer::<1, N>(w, x),
        4 => integer::<2, N>(w, x),
        5 => integer::<3, N>(w, x),
        _ => unreachable!(),
    }
}

// Four outputs at a time. Shift both nibbles into the sign position and divide
// the scale by 16. Preserve the baseline's 16 accumulation lanes and reduction order.
fn tile<const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    let n = x.len() / 32;
    assert!(
        N % 16 == 0 && n * 32 == x.len() && w.data.len() == 18 * N * n && w.scales.len() == N * n
    );
    let mut out = [0.; N];
    crate::split(&mut out, |start, ys| unsafe {
        let mask = _mm_set1_epi8(-16);
        let flip = _mm_set1_epi8(-128);
        let zero = _mm256_setzero_ps();
        for (r, dst) in ys.chunks_exact_mut(4).enumerate() {
            let mut a = [zero; 4];
            let mut b = a;
            for j in 0..n {
                let u = x.as_ptr().add(j * 32);
                let v0 = _mm256_loadu_ps(u);
                let v1 = _mm256_loadu_ps(u.add(8));
                let v2 = _mm256_loadu_ps(u.add(16));
                let v3 = _mm256_loadu_ps(u.add(24));
                for k in 0..4 {
                    let i = (start + 4 * r + k) * n + j;
                    let q = _mm_loadu_si128(w.data.as_ptr().add(i * 18 + 2).cast());
                    let s = _mm256_set1_ps(*w.scales.get_unchecked(i) * (1. / 16.));
                    for (raw, x0, x1) in [(_mm_slli_epi16::<4>(q), v0, v1), (q, v2, v3)] {
                        let bits = _mm_xor_si128(_mm_and_si128(raw, mask), flip);
                        let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bits));
                        let hi =
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(bits)));
                        a[k] = _mm256_add_ps(a[k], _mm256_mul_ps(_mm256_mul_ps(s, lo), x0));
                        b[k] = _mm256_add_ps(b[k], _mm256_mul_ps(_mm256_mul_ps(s, hi), x1));
                    }
                }
            }
            let mut sum = _mm_setzero_ps();
            for v in [a, b] {
                let lo = _mm256_unpacklo_ps(v[0], v[1]);
                let hi = _mm256_unpackhi_ps(v[0], v[1]);
                let lo2 = _mm256_unpacklo_ps(v[2], v[3]);
                let hi2 = _mm256_unpackhi_ps(v[2], v[3]);
                let c = [
                    _mm256_shuffle_ps::<68>(lo, lo2),
                    _mm256_shuffle_ps::<238>(lo, lo2),
                    _mm256_shuffle_ps::<68>(hi, hi2),
                    _mm256_shuffle_ps::<238>(hi, hi2),
                ];
                for z in c {
                    sum = _mm_add_ps(sum, _mm256_castps256_ps128(z));
                }
                for z in c {
                    sum = _mm_add_ps(sum, _mm256_extractf128_ps::<1>(z));
                }
            }
            _mm_storeu_ps(dst.as_mut_ptr(), sum);
        }
    });
    out
}

#[derive(Clone, Copy, Default)]
struct Code {
    q: [i32; 8],
    bias: i32,
}
#[derive(Clone, Copy, Default)]
struct Digits {
    high: Code,
    low: Code,
    tail: Code,
    scale: f32,
}
#[inline]
unsafe fn pack_code(v: [__m256i; 4]) -> Code {
    // Pack four vectors in coordinate order, undoing the 128-bit lane interleave.
    let lo = _mm256_packs_epi32(v[0], v[1]);
    let hi = _mm256_packs_epi32(v[2], v[3]);
    let raw = _mm256_packs_epi16(lo, hi);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let q = _mm256_permutevar8x32_epi32(raw, order);
    let p = _mm256_maddubs_epi16(_mm256_set1_epi8(8), q);
    let s = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    let half = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    let two = _mm_hadd_epi32(half, half);
    Code {
        q: std::mem::transmute::<__m256i, [i32; 8]>(q),
        bias: _mm_cvtsi128_si32(_mm_hadd_epi32(two, two)),
    }
}
#[inline]
fn quant<const PLANES: usize>(x: &[f32]) -> Digits {
    assert_eq!(x.len(), 32);
    unsafe {
        let chunks: [__m256; 4] = std::array::from_fn(|j| _mm256_loadu_ps(x.as_ptr().add(j * 8)));
        let mask = _mm256_set1_ps(-0.);
        let mut max = _mm256_setzero_ps();
        for y in chunks {
            max = _mm256_max_ps(max, _mm256_andnot_ps(mask, y));
        }
        let a = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
        let b = _mm_max_ps(a, _mm_movehl_ps(a, a));
        let peak = _mm_cvtss_f32(_mm_max_ss(b, _mm_shuffle_ps::<85>(b, b)));
        if peak == 0. {
            return Digits::default();
        }
        let inv = _mm256_set1_ps(127. / peak);
        let mut hi = [_mm256_setzero_si256(); 4];
        let mut lo = hi;
        let mut tail = hi;
        for j in 0..4 {
            let z = _mm256_mul_ps(chunks[j], inv);
            hi[j] = _mm256_cvtps_epi32(z);
            if PLANES >= 2 {
                let diff = _mm256_sub_ps(z, _mm256_cvtepi32_ps(hi[j]));
                let scaled = _mm256_mul_ps(diff, _mm256_set1_ps(254.));
                lo[j] = _mm256_cvtps_epi32(scaled);
                if PLANES == 3 {
                    let last = _mm256_sub_ps(scaled, _mm256_cvtepi32_ps(lo[j]));
                    tail[j] = _mm256_cvtps_epi32(_mm256_mul_ps(last, _mm256_set1_ps(254.)));
                }
            }
        }
        Digits {
            high: pack_code(hi),
            tail: if PLANES == 3 {
                pack_code(tail)
            } else {
                Code::default()
            },
            low: if PLANES >= 2 {
                pack_code(lo)
            } else {
                Code::default()
            },
            scale: peak / 127.,
        }
    }
}
pub fn check_digits() {
    for seed in 0..16 {
        let x: [f32; 32] =
            std::array::from_fn(|i| (((47 * i + seed * 13) % 257) as f32 - 128.) * 0.015625);
        let p = quant::<3>(&x);
        let mut sums = [0i32; 3];
        for i in 0..32 {
            let h = p.high.q[i / 4].to_ne_bytes()[i % 4] as i8;
            let l = p.low.q[i / 4].to_ne_bytes()[i % 4] as i8;
            let last = p.tail.q[i / 4].to_ne_bytes()[i % 4] as i8;
            sums[2] += 8 * last as i32;
            let y = p.scale * (h as f32 + l as f32 / 254.);
            assert!((x[i] - y).abs() < p.scale / 508. + 1e-6);
            assert!(
                (x[i] - (y + p.scale * last as f32 / (254. * 254.))).abs()
                    < p.scale / (508. * 254.) + 1e-6
            );
            sums[0] += 8 * h as i32;
            sums[1] += 8 * l as i32;
        }
        assert_eq!(sums, [p.high.bias, p.low.bias, p.tail.bias]);
    }
}
// Each signed i16 lane contains at most 16 products of magnitude <= 15*127.
// Widen before combining lanes. Subtract 8*sum(q) to undo the nibble bias.
#[inline(always)]
unsafe fn dot_panel(block: &[__m256i; 8], c: &Code) -> __m256 {
    let mut s = _mm256_setzero_si256();
    for k in 0..8 {
        let v = _mm256_set1_epi32(c.q[k]);
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(block[k], v));
    }
    let v = _mm256_madd_epi16(s, _mm256_set1_epi16(1));
    _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(c.bias)))
}
fn integer<const PLANES: usize, const N: usize>(w: &Matrix, x: &[f32]) -> [f32; N] {
    let n = x.len() / 32;
    assert!(
        n <= 24
            && N % 32 == 0
            && n * 32 == x.len()
            && w.data.len() == 16 * N * n
            && w.scales.len() == N * n
    );
    let mut q = [Digits::default(); 24];
    for (v, g) in q.iter_mut().zip(x.chunks_exact(32)) {
        *v = quant::<PLANES>(g);
    }
    let mut out = [0.; N];
    crate::split(&mut out, |start, ys| unsafe {
        let mask = _mm256_set1_epi8(15);
        for (r, dst) in ys.chunks_exact_mut(8).enumerate() {
            let mut sum = _mm256_setzero_ps();
            for (j, p) in q[..n].iter().enumerate() {
                let idx = ((start / 8 + r) * n + j) * 8;
                let mut codes = [_mm256_setzero_si256(); 8];
                for k in 0..4 {
                    let z = _mm256_loadu_si256(w.data.as_ptr().add(idx * 16 + k * 32).cast());
                    codes[k] = _mm256_and_si256(z, mask);
                    codes[k + 4] = _mm256_and_si256(_mm256_srli_epi16::<4>(z), mask);
                }
                let mut val = dot_panel(&codes, &p.high);
                if PLANES >= 2 {
                    val = _mm256_add_ps(
                        val,
                        _mm256_mul_ps(dot_panel(&codes, &p.low), _mm256_set1_ps(1. / 254.)),
                    );
                }
                if PLANES == 3 {
                    val = _mm256_add_ps(
                        val,
                        _mm256_mul_ps(
                            dot_panel(&codes, &p.tail),
                            _mm256_set1_ps(1. / (254. * 254.)),
                        ),
                    );
                }
                let s = _mm256_mul_ps(
                    _mm256_loadu_ps(w.scales.as_ptr().add(idx)),
                    _mm256_set1_ps(p.scale),
                );
                sum = _mm256_add_ps(sum, _mm256_mul_ps(s, val));
            }
            _mm256_storeu_ps(dst.as_mut_ptr(), sum);
        }
    });
    out
}

impl Fused<'_> {
    pub fn keep_first(&mut self) {
        self.0.layers.truncate(1);
    }
}
impl Cache {
    pub fn position(&self) -> usize {
        self.pos
    }
}
