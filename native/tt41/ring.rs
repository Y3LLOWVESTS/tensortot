// TT41. Each byte contains two original Q4 codes, sixteen rows per vector.
// A group contains two adjacent coordinates at each end of the block.
#[derive(Clone)]
#[repr(C, align(32))]
pub struct Tile41(pub [[u8; 32]; 8]);
#[derive(Clone)]
struct Mat41 {
    tiles: Vec<Tile41>,
    scales: Vec<[f32; 16]>,
    rows: usize,
    n: usize,
}
impl Mat41 {
    fn from_packed(w: &Matrix, cols: usize) -> Self {
        let n = cols / 32;
        assert!(n > 0 && cols == n * 32 && w.scales.len() % n == 0);
        let rows = w.scales.len() / n;
        assert!(rows % 16 == 0 && w.data.len() == rows * n * 16);
        let source = |r: usize, b: usize, c: usize| -> u8 {
            let ix = ((r / 8 * n + b) * 4 + (c % 16) / 4) * 32 + r % 8 * 4 + c % 4;
            (w.data[ix] >> (4 * (c / 16))) & 15
        };
        let mut tiles = Vec::with_capacity(rows / 16 * n);
        let mut scales = Vec::with_capacity(rows / 16 * n);
        for r in (0..rows).step_by(16) {
            for b in 0..n {
                let t = Tile41(std::array::from_fn(|g| {
                    std::array::from_fn(|k| {
                        let row = r + k / 2;
                        let c = 2 * g + k % 2;
                        source(row, b, c) | (source(row, b, c + 16) << 4)
                    })
                }));
                let s = std::array::from_fn(|k| w.scales[((r + k) / 8 * n + b) * 8 + (r + k) % 8]);
                // An inverse traversal of the permanent addresses. No inverse
                // or coefficient array is available to the execution kernel.
                for k in 0..16 {
                    assert_eq!(
                        s[k].to_bits(),
                        w.scales[((r + k) / 8 * n + b) * 8 + (r + k) % 8].to_bits()
                    );
                    for c in 0..32 {
                        let code = (t.0[(c % 16) / 2][2 * k + c % 2] >> (4 * (c / 16))) & 15;
                        assert_eq!(code, source(r + k, b, c), "row {} block {b} col {c}", r + k);
                    }
                }
                tiles.push(t);
                scales.push(s);
            }
        }
        Self {
            tiles,
            scales,
            rows,
            n,
        }
    }
    fn bytes(&self) -> usize {
        self.tiles.len() * std::mem::size_of::<Tile41>() + self.scales.len() * 64
    }
}
#[derive(Clone, Copy)]
struct Ink41 {
    p: [[i16; 16]; 3],
    bias: [i32; 3],
    scale: f32,
    wide: [i32; 16],
    wide_bias: i32,
}
impl Ink41 {
    #[inline(always)]
    fn from_digits<const M: usize>(d: Digits) -> Self {
        let codes = [d.high, d.low, d.tail];
        let p = std::array::from_fn(|j| {
            std::array::from_fn(|k| (codes[j].q[k / 2] as u32 >> (16 * (k % 2))) as i16)
        });
        let mut a = Self {
            p,
            bias: codes.map(|v| v.bias),
            scale: d.scale,
            wide: [0; 16],
            wide_bias: 0,
        };
        if M == 1 {
            // z = 254*h + l. Even with signed-byte endpoints |z| <= 32640.
            for j in 0..16 {
                let h = p[0][j].to_le_bytes().map(|i| i as i8 as i32);
                let l = p[1][j].to_le_bytes().map(|i| i as i8 as i32);
                let x = 254 * h[0] + l[0];
                let y = 254 * h[1] + l[1];
                a.wide[j] = i32::from_le_bytes([x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8]);
            }
            a.wide_bias = 254 * codes[0].bias + codes[1].bias;
        }
        a
    }
    #[inline]
    fn make<const M: usize>(x: &[f32]) -> Self {
        if M != 2 {
            return Self::from_digits::<M>(quant::<3>(x));
        }
        // A direct 16-bit activation field uses one signed integer per
        // coordinate. A distinct approximation arm, never called bit exact.
        assert_eq!(x.len(), 32);
        unsafe {
            let v: [__m256; 4] = std::array::from_fn(|k| _mm256_loadu_ps(x.as_ptr().add(8 * k)));
            let mut a = _mm256_setzero_ps();
            for y in v {
                a = _mm256_max_ps(a, _mm256_andnot_ps(_mm256_set1_ps(-0.), y))
            }
            let a = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let a = _mm_max_ps(a, _mm_movehl_ps(a, a));
            let peak = _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps::<85>(a, a)));
            let mut out = Self {
                p: [[0; 16]; 3],
                bias: [0; 3],
                scale: peak / 32767.,
                wide: [0; 16],
                wide_bias: 0,
            };
            if peak != 0. {
                let inv = _mm256_set1_ps(32767. / peak);
                let [a, b, c, d] = v.map(|y| _mm256_cvtps_epi32(_mm256_mul_ps(y, inv)));
                let u = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(a, b));
                let v = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(c, d));
                _mm256_storeu_si256(out.wide.as_mut_ptr().cast(), u);
                _mm256_storeu_si256(out.wide.as_mut_ptr().add(8).cast(), v);
                let pair = _mm256_add_epi32(
                    _mm256_madd_epi16(u, _mm256_set1_epi16(8)),
                    _mm256_madd_epi16(v, _mm256_set1_epi16(8)),
                );
                let q: [i32; 8] = std::mem::transmute(pair);
                out.wide_bias = q.iter().sum();
            }
            out
        }
    }
}
#[inline(always)]
unsafe fn lift41<const HI: bool>(a: __m256i, bias: i32) -> __m256i {
    let a = _mm256_sub_epi16(a, _mm256_set1_epi16(bias as i16));
    let v = if HI {
        _mm256_extracti128_si256::<1>(a)
    } else {
        _mm256_castsi256_si128(a)
    };
    let v = _mm256_cvtepi16_epi32(v);
    // The mathematical range is [-32512,32768]. +32768 is the sole
    // ambiguous signed lift and can occur only for 32 input bytes all -128.
    if bias == -32768 {
        _mm256_add_epi32(
            v,
            _mm256_and_si256(
                _mm256_cmpeq_epi32(v, _mm256_set1_epi32(-32768)),
                _mm256_set1_epi32(65536),
            ),
        )
    } else {
        v
    }
}
#[inline(always)]
unsafe fn ring3(t: &Tile41, d: &Ink41) -> [__m256i; 3] {
    let mut acc = [_mm256_setzero_si256(); 3];
    let mask = _mm256_set1_epi8(15);
    for k in 0..8 {
        let v = _mm256_load_si256(t.0[k].as_ptr().cast());
        let lo = _mm256_and_si256(v, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
        for j in 0..3 {
            let a = _mm256_maddubs_epi16(lo, _mm256_set1_epi16(d.p[j][k]));
            let b = _mm256_maddubs_epi16(hi, _mm256_set1_epi16(d.p[j][k + 8]));
            acc[j] = _mm256_add_epi16(acc[j], _mm256_add_epi16(a, b));
        }
    }
    acc
}
#[inline(always)]
unsafe fn shade<const HI: bool>(z: [__m256i; 3], d: &Ink41) -> __m256 {
    let x = |j| _mm256_cvtepi32_ps(lift41::<HI>(z[j], d.bias[j]));
    let a = _mm256_add_ps(x(0), _mm256_mul_ps(x(1), _mm256_set1_ps(1. / 254.)));
    _mm256_add_ps(a, _mm256_mul_ps(x(2), _mm256_set1_ps(1. / 64516.)))
}
#[inline(always)]
unsafe fn shade_wide<const M: usize>(t: &Tile41, d: &Ink41) -> [__m256; 2] {
    let mask = _mm256_set1_epi16(15);
    let mut s = [_mm256_setzero_si256(); 2];
    let mut tail = _mm256_setzero_si256();
    for k in 0..8 {
        let raw = _mm256_load_si256(t.0[k].as_ptr().cast());
        let a = _mm256_set1_epi32(d.wide[k]);
        let b = _mm256_set1_epi32(d.wide[k + 8]);
        let u = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(raw));
        let v = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(raw));
        for (j, w) in [u, v].into_iter().enumerate() {
            let lo = _mm256_and_si256(w, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask);
            s[j] = _mm256_add_epi32(
                s[j],
                _mm256_add_epi32(_mm256_madd_epi16(lo, a), _mm256_madd_epi16(hi, b)),
            );
        }
        if M == 1 {
            let mask = _mm256_set1_epi8(15);
            let lo = _mm256_and_si256(raw, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
            tail = _mm256_add_epi16(
                tail,
                _mm256_add_epi16(
                    _mm256_maddubs_epi16(lo, _mm256_set1_epi16(d.p[2][k])),
                    _mm256_maddubs_epi16(hi, _mm256_set1_epi16(d.p[2][k + 8])),
                ),
            );
        }
    }
    // Each vector contains eight complete row sums. The centered
    // high-part dot is bounded by 32*8*32640, and the radix-254 result
    // (including the last digit) still fits i32.
    for j in 0..2 {
        s[j] = _mm256_sub_epi32(s[j], _mm256_set1_epi32(d.wide_bias));
        if M == 1 {
            let t = if j == 0 {
                lift41::<false>(tail, d.bias[2])
            } else {
                lift41::<true>(tail, d.bias[2])
            };
            s[j] = _mm256_add_epi32(_mm256_mullo_epi32(s[j], _mm256_set1_epi32(254)), t);
        }
    }
    s.map(|v| {
        let x = _mm256_cvtepi32_ps(v);
        if M == 1 {
            _mm256_mul_ps(x, _mm256_set1_ps(1. / 64516.))
        } else {
            x
        }
    })
}
#[inline(always)]
unsafe fn shade41<const M: usize>(t: &Tile41, d: &Ink41) -> [__m256; 2] {
    if M == 0 {
        let v = ring3(t, d);
        [shade::<false>(v, d), shade::<true>(v, d)]
    } else {
        shade_wide::<M>(t, d)
    }
}
#[inline(always)]
unsafe fn accumulate41<'a, const M: usize>(
    map: &Mat41,
    tile: usize,
    q: impl Iterator<Item = &'a Ink41>,
) -> [__m256; 2] {
    let mut acc = [_mm256_setzero_ps(); 2];
    for (j, d) in q.enumerate() {
        let i = tile * map.n + j;
        let v = shade41::<M>(&map.tiles[i], d);
        let s = &map.scales[i];
        for k in 0..2 {
            let factor = _mm256_mul_ps(
                _mm256_loadu_ps(s.as_ptr().add(8 * k)),
                _mm256_set1_ps(d.scale),
            );
            acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(v[k], factor));
        }
    }
    acc
}
#[inline]
fn projection41<const M: usize, const OUT: usize>(w: &Mat41, x: &[f32]) -> [f32; OUT] {
    assert_eq!(w.rows, OUT);
    assert_eq!(x.len(), 32 * w.n);
    let blank = Ink41::from_digits::<0>(Digits::default());
    let mut input = [blank; 24];
    for (d, g) in input.iter_mut().zip(x.chunks_exact(32)) {
        *d = Ink41::make::<M>(g)
    }
    let mut buf = [0.; 3 * D + 32];
    assert!(OUT <= 3 * D && OUT % 16 == 0);
    let end = (OUT / 16).next_multiple_of(4) * 16;
    crate::split(&mut buf[..end], |start, out| unsafe {
        for (i, o) in out.chunks_exact_mut(16).enumerate() {
            let tile = start / 16 + i;
            if tile >= OUT / 16 {
                break;
            }
            let v = accumulate41::<M>(w, tile, input[..w.n].iter());
            _mm256_storeu_ps(o.as_mut_ptr(), v[0]);
            _mm256_storeu_ps(o.as_mut_ptr().add(8), v[1]);
        }
    });
    buf[..OUT].try_into().unwrap()
}
// Six 32-coordinate blocks per worker with cache-line padding.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Packet41([Ink41; 6]);
#[inline]
fn ff41<const M: usize>(gate: &Mat41, down: &Mat41, u: &State, x: &mut State) {
    assert_eq!((gate.rows, gate.n, down.rows, down.n), (2 * F, 9, D, 24));
    let q: [Ink41; 9] = std::array::from_fn(|i| Ink41::make::<M>(&u[32 * i..][..32]));
    let mut packet = [Packet41([Ink41::from_digits::<0>(Digits::default()); 6]); 4];
    crate::team::typed(&mut packet, |worker, part| unsafe {
        for (i, d) in part[0].0.iter_mut().enumerate() {
            let mut hidden = [0.; 32];
            let tile = (worker * 6 + i) * 2;
            for k in 0..2 {
                let a = accumulate41::<M>(gate, tile + k, q.iter());
                let b = accumulate41::<M>(gate, tile + k + F / 16, q.iter());
                for j in 0..2 {
                    _mm256_storeu_ps(hidden.as_mut_ptr().add(16 * k + 8 * j), gate8(a[j], b[j]))
                }
            }
            *d = Ink41::make::<M>(&hidden)
        }
    });
    // Padding only the worker ranges, not the matrix. Every row uses all 24 input blocks.
    let mut residual = [0.; 320];
    residual[..D].copy_from_slice(x);
    crate::split(&mut residual, |start, out| unsafe {
        for (i, o) in out.chunks_exact_mut(16).enumerate() {
            let tile = start / 16 + i;
            if tile >= D / 16 {
                break;
            }
            let v = accumulate41::<M>(down, tile, packet.iter().flat_map(|p| p.0.iter()));
            for k in 0..2 {
                let p = o.as_mut_ptr().add(8 * k);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), v[k]))
            }
        }
    });
    x.copy_from_slice(&residual[..D])
}
// One digit for the bounded output head. The input is canonical little-endian.
#[inline(always)]
pub unsafe fn head_dot41(t: &Tile41, p: &[i16; 16], bias: i32) -> [__m256i; 2] {
    let mut a = _mm256_setzero_si256();
    let mask = _mm256_set1_epi8(15);
    for k in 0..8 {
        let w = _mm256_load_si256(t.0[k].as_ptr().cast());
        let lo = _mm256_and_si256(w, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask);
        a = _mm256_add_epi16(
            a,
            _mm256_add_epi16(
                _mm256_maddubs_epi16(lo, _mm256_set1_epi16(p[k])),
                _mm256_maddubs_epi16(hi, _mm256_set1_epi16(p[k + 8])),
            ),
        );
    }
    [lift41::<false>(a, bias), lift41::<true>(a, bias)]
}
