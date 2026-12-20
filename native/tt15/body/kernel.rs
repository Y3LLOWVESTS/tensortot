// TT15 AVX2 adapter. Each nibble in the packed word represents a
// two's complement coefficient in [-8,7]. Rows retain their own scale.
#[repr(C, align(32))]
struct Octet {
    words: [[i16; 16]; 4],
    scale: [f32; 8],
}
struct Strip {
    groups: Vec<Octet>,
    n: usize,
    rows: usize,
}
struct Stack {
    q: Strip,
    o: Strip,
    g: Strip,
    d: Strip,
}
pub struct Plan(Vec<Stack>);
impl Plan {
    pub fn new(m: &Fused) -> Self {
        Self(
            m.0.layers
                .iter()
                .map(|l| Stack {
                    q: Strip::pack(&l.q, D),
                    o: Strip::pack(&l.o, D),
                    g: Strip::pack(&l.gate, D),
                    d: Strip::pack(&l.down, F),
                })
                .collect(),
        )
    }
}
impl Strip {
    fn pack(m: &Matrix, dim: usize) -> Self {
        let n = dim / 32;
        let rows = m.scales.len() / n;
        assert_eq!(rows % 32, 0);
        assert_eq!(m.data.len(), rows * n * 18);
        let mut groups = Vec::with_capacity(rows / 8 * n);
        for r in (0..rows).step_by(8) {
            for j in 0..n {
                let mut item = Octet {
                    words: [[0; 16]; 4],
                    scale: [0.; 8],
                };
                for lane in 0..8 {
                    let idx = (r + lane) * n + j;
                    item.scale[lane] = m.scales[idx];
                    let bytes = &m.data[idx * 18 + 2..][..16];
                    for c in 0..32 {
                        let v = ((bytes[c % 16] >> (c / 16 * 4)) & 15) ^ 8;
                        item.words[c / 8][2 * lane + c % 2] |= (v as i16) << ((c % 8 / 2) * 4);
                    }
                    for c in 0..32 {
                        let code = ((item.words[c / 8][2 * lane + c % 2] << (12 - (c % 8 / 2) * 4))
                            >> 12) as i8;
                        assert_eq!(code, ((bytes[c % 16] >> (c / 16 * 4)) & 15) as i8 - 8);
                    }
                }
                groups.push(item);
            }
        }
        Self { groups, n, rows }
    }
}
#[derive(Clone, Copy, Default)]
struct WordInput {
    bias: i32,
    pairs: [i32; 16],
    scale: f32,
}
#[inline(always)]
unsafe fn pack_word(x: *const f32) -> WordInput {
    let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.add(8 * i)));
    let mut m = _mm256_setzero_ps();
    for a in v {
        m = _mm256_max_ps(m, _mm256_andnot_ps(_mm256_set1_ps(-0.), a));
    }
    let a = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    let b = _mm_max_ps(a, _mm_movehl_ps(a, a));
    let peak = _mm_cvtss_f32(_mm_max_ss(b, _mm_shuffle_ps::<85>(b, b)));
    if peak == 0. {
        return WordInput::default();
    }
    let inv = _mm256_set1_ps(32767. / peak);
    let t = v.map(|p| _mm256_cvtps_epi32(_mm256_mul_ps(p, inv)));
    let halves =
        [0, 2].map(|j| _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(t[j], t[j + 1])));
    let pairs = std::mem::transmute::<[__m256i; 2], [i32; 16]>(halves);
    let mut bias = 0;
    for i in 0..4 {
        for j in 0..3 {
            let x = pairs[i * 4 + j];
            bias += 8 * ((x as i16 as i32) + (x >> 16));
        }
    }
    WordInput {
        pairs,
        bias,
        scale: peak / 32767.,
    }
}
#[inline(always)]
unsafe fn word_dot(w: &Octet, q: &WordInput) -> __m256 {
    let mut a = [_mm256_setzero_si256(); 4];
    for i in 0..4 {
        let s = _mm256_load_si256(w.words[i].as_ptr().cast());
        let x = |j: usize| _mm256_set1_epi32(q.pairs[4 * i + j]);
        let code = [
            _mm256_srai_epi16::<12>(_mm256_slli_epi16::<12>(s)),
            _mm256_srai_epi16::<12>(_mm256_slli_epi16::<8>(s)),
            _mm256_srai_epi16::<12>(_mm256_slli_epi16::<4>(s)),
            _mm256_srai_epi16::<12>(s),
        ];
        for j in 0..4 {
            a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(code[j], x(j)));
        }
    }
    let sum = _mm256_add_epi32(_mm256_add_epi32(a[0], a[1]), _mm256_add_epi32(a[2], a[3]));
    _mm256_cvtepi32_ps(sum)
}
impl Strip {
    #[inline]
    fn apply<const OUT: usize, const MASK: bool>(&self, x: &[f32]) -> [f32; OUT] {
        let n = self.n;
        assert!(
            self.rows == OUT && self.groups.len() == n * OUT / 8 && n <= 24 && n * 32 == x.len()
        );
        let mut q = [WordInput::default(); 24];
        for (r, g) in q.iter_mut().zip(x.chunks_exact(32)) {
            *r = unsafe { pack_word(g.as_ptr()) };
        }
        let mut out = [0.; OUT];
        crate::split(&mut out, |start, dst| unsafe {
            for (row, y) in dst.chunks_exact_mut(8).enumerate() {
                let mut sum = _mm256_setzero_ps();
                let w = self.groups.as_ptr().add((start / 8 + row) * n);
                for (i, z) in q[..n].iter().enumerate() {
                    let m = &*w.add(i);
                    let factor =
                        _mm256_mul_ps(_mm256_load_ps(m.scale.as_ptr()), _mm256_set1_ps(z.scale));
                    sum = _mm256_fmadd_ps(
                        factor,
                        if MASK { masked(m, z) } else { word_dot(m, z) },
                        sum,
                    );
                }
                _mm256_storeu_ps(y.as_mut_ptr(), sum);
            }
        });
        out
    }
}
// Use the packed positions as fixed powers of 16. The top nibble is signed,
// the other three are offset by eight. Undo those offsets after the dot.
#[inline(always)]
unsafe fn masked(w: &Octet, q: &WordInput) -> __m256 {
    let mut a = [_mm256_setzero_si256(); 4];
    for i in 0..4 {
        let v = _mm256_load_si256(w.words[i].as_ptr().cast());
        let s = _mm256_xor_si256(v, _mm256_set1_epi16(0x888));
        let w = [
            _mm256_and_si256(s, _mm256_set1_epi16(15)),
            _mm256_and_si256(s, _mm256_set1_epi16(240)),
            _mm256_and_si256(s, _mm256_set1_epi16(3840)),
            _mm256_srai_epi16::<12>(v),
        ];
        for j in 0..4 {
            a[j] = _mm256_add_epi32(
                a[j],
                _mm256_madd_epi16(w[j], _mm256_set1_epi32(q.pairs[i * 4 + j])),
            );
        }
    }
    let x = _mm256_add_epi32(a[0], _mm256_srai_epi32::<4>(a[1]));
    let y = _mm256_add_epi32(a[3], _mm256_srai_epi32::<8>(a[2]));
    _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_add_epi32(x, y),
        _mm256_set1_epi32(q.bias),
    ))
}
