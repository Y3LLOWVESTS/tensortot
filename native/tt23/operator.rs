// All floating-point operations in this file belong to the comparison adapter.
// The GGUF scales and nibble order are inherited from the checked TT06 layout.
pub const SEARCH_LAYERS: usize = L;
pub const GROUPS: usize = F / 32;

struct Expanded(Vec<u8>, Vec<i16>);
impl Expanded {
    fn new(w: &Matrix) -> Self {
        let mut a = Vec::with_capacity(w.data.len() * 2);
        for p in w.data.chunks_exact(32) {
            a.extend(p.iter().map(|b| b & 15));
            a.extend(p.iter().map(|b| b >> 4));
        }
        // Store adjacent signed weight pairs across eight rows, in coordinate
        // order. A 24-bit activation code fits in two signed 16-bit pieces.
        let mut pairs = Vec::with_capacity(w.data.len() * 2);
        for p in w.data.chunks_exact(128) {
            for col in (0..32).step_by(2) {
                for r in 0..8 {
                    for j in col..col + 2 {
                        let k = j % 16;
                        pairs.push(
                            ((p[k / 4 * 32 + r * 4 + k % 4] >> (4 * (j / 16))) & 15) as i16 - 8,
                        );
                    }
                }
            }
        }
        Self(a, pairs)
    }
}
pub struct SearchWeights(Vec<(Expanded, Expanded)>);
impl SearchWeights {
    pub fn new(f: &Fused) -> Self {
        Self(
            f.0.layers
                .iter()
                .map(|l| (Expanded::new(&l.gate), Expanded::new(&l.down)))
                .collect(),
        )
    }
}

#[inline(always)]
unsafe fn expanded_dot<const N: usize>(p: *const u8, d: &Digits) -> __m256 {
    let mut sums = [_mm256_setzero_si256(); 3];
    let digits = [&d.high, &d.low, &d.tail];
    for k in 0..4 {
        let lo = _mm256_loadu_si256(p.add(k * 64).cast());
        let hi = _mm256_loadu_si256(p.add(k * 64 + 32).cast());
        for j in 0..N {
            let a = _mm256_maddubs_epi16(lo, _mm256_set1_epi32(digits[j].q[k]));
            let b = _mm256_maddubs_epi16(hi, _mm256_set1_epi32(digits[j].q[k + 4]));
            sums[j] = _mm256_add_epi16(sums[j], _mm256_add_epi16(a, b));
        }
    }
    let value = |i: usize| {
        let v = _mm256_madd_epi16(sums[i], _mm256_set1_epi16(1));
        _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(digits[i].bias)))
    };
    let mut v = value(0);
    if N >= 2 {
        v = _mm256_add_ps(v, _mm256_mul_ps(value(1), _mm256_set1_ps(1. / 254.)));
    }
    if N == 3 {
        v = _mm256_add_ps(
            v,
            _mm256_mul_ps(value(2), _mm256_set1_ps(1. / (254. * 254.))),
        );
    }
    v
}

struct SearchInput {
    digits: Vec<Digits>,
    short: Vec<bool>,
    radix: Vec<([i32; 16], [i32; 16])>,
}
impl SearchInput {
    fn new(x: &[f32], threshold: u8, merged: bool) -> Self {
        let digits: Vec<_> = x.chunks_exact(32).map(quant::<3>).collect();
        let peak = digits.iter().map(|d| d.scale).fold(0., f32::max);
        let cutoff = peak * f32::from(threshold) / 100.;
        let short = digits
            .iter()
            .map(|d| threshold != 0 && d.scale <= cutoff)
            .collect();
        let radix = if merged {
            digits
                .iter()
                .map(|d| {
                    let pair = |i: usize| {
                        let h = d.high.q[i / 4].to_ne_bytes()[i % 4] as i8 as i16;
                        let l = d.low.q[i / 4].to_ne_bytes()[i % 4] as i8 as i16;
                        let t = d.tail.q[i / 4].to_ne_bytes()[i % 4] as i8 as i16;
                        (254 * h + l, t)
                    };
                    let encode =
                        |a: i16, b: i16| (a as u16 as u32 | ((b as u16 as u32) << 16)) as i32;
                    (
                        std::array::from_fn(|j| encode(pair(2 * j).0, pair(2 * j + 1).0)),
                        std::array::from_fn(|j| encode(pair(2 * j).1, pair(2 * j + 1).1)),
                    )
                })
                .collect()
        } else {
            vec![]
        };
        Self {
            digits,
            short,
            radix,
        }
    }
}

#[inline(always)]
unsafe fn radix_dot(p: *const i16, q: &([i32; 16], [i32; 16])) -> __m256 {
    let mut a = _mm256_setzero_si256();
    let mut b = a;
    for j in 0..16 {
        let w = _mm256_loadu_si256(p.add(j * 16).cast());
        a = _mm256_add_epi32(a, _mm256_madd_epi16(w, _mm256_set1_epi32(q.0[j])));
        b = _mm256_add_epi32(b, _mm256_madd_epi16(w, _mm256_set1_epi32(q.1[j])));
    }
    // |integer dot| <= 32*8*127*(254^2+254+1) < i32::MAX.
    let n = _mm256_add_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(254)), b);
    _mm256_mul_ps(_mm256_cvtepi32_ps(n), _mm256_set1_ps(1. / (254. * 254.)))
}

#[inline(always)]
unsafe fn search_dot(
    w: &Matrix,
    ex: &Expanded,
    q: &SearchInput,
    row: usize,
    mask: u32,
    mode: u8,
) -> __m256 {
    let n = q.digits.len();
    let mut sum = _mm256_setzero_ps();
    for (j, d) in q.digits.iter().enumerate() {
        if mask & (1 << j) == 0 {
            continue;
        }
        let i = row * n + 8 * j;
        let v = if mode == 2 {
            radix_dot(ex.1.as_ptr().add(32 * i), &q.radix[j])
        } else {
            match (mode == 1, q.short[j]) {
                (true, true) => expanded_dot::<2>(ex.0.as_ptr().add(32 * i), d),
                (true, false) => expanded_dot::<3>(ex.0.as_ptr().add(32 * i), d),
                (false, true) => dual_code::<2>(w.data.as_ptr().add(16 * i), d),
                (false, false) => dual_code::<3>(w.data.as_ptr().add(16 * i), d),
            }
        };
        let factor = _mm256_mul_ps(
            _mm256_loadu_ps(w.scales.as_ptr().add(i)),
            _mm256_set1_ps(d.scale),
        );
        sum = _mm256_add_ps(sum, _mm256_mul_ps(v, factor));
    }
    sum
}

pub const ALL_GROUPS: u32 = (1 << GROUPS) - 1;
impl Fused<'_> {
    pub fn reference_ffn(&self, l: usize, x: &State) -> State {
        let layer = &self.0.layers[l];
        tandem::<3, D>(
            &layer.down,
            &activate(&tandem::<3, { 2 * F }>(&layer.gate, x)),
        )
    }
    pub fn search_hidden(&self, l: usize, x: &State) -> [f32; F] {
        activate(&tandem::<3, { 2 * F }>(&self.0.layers[l].gate, x))
    }
    pub fn group_energy(&self, l: usize, h: &[f32; F]) -> [f64; GROUPS] {
        // Training-only importance. The squared output norm of each actual
        // 32-neuron contribution includes the original down projection.
        let w = &self.0.layers[l].down;
        let q = SearchInput::new(h, 0, false);
        let mut energy = [0.; GROUPS];
        for j in 0..GROUPS {
            let mut sum = 0.;
            for row in (0..D).step_by(8) {
                let i = row * GROUPS + j * 8;
                unsafe {
                    let v = dual_code::<3>(w.data.as_ptr().add(16 * i), &q.digits[j]);
                    let factor = _mm256_mul_ps(
                        _mm256_loadu_ps(w.scales.as_ptr().add(i)),
                        _mm256_set1_ps(q.digits[j].scale),
                    );
                    let a: [f32; 8] = std::mem::transmute(_mm256_mul_ps(v, factor));
                    sum += a.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
                }
            }
            energy[j] = sum;
        }
        energy
    }
    pub fn candidate_ffn(
        &self,
        weights: &SearchWeights,
        l: usize,
        x: &State,
        mask: u32,
        kernel: u8,
        gate_cut: u8,
        down_cut: u8,
        dynamic_keep: usize,
    ) -> State {
        if mask == 0 {
            return [0.; D];
        }
        let layer = &self.0.layers[l];
        if mask == ALL_GROUPS
            && kernel == 0
            && gate_cut == 0
            && down_cut == 0
            && dynamic_keep == GROUPS
        {
            return self.reference_ffn(l, x);
        }
        let (ge, de) = &weights.0[l];
        let gm = if kernel & 8 != 0 { 2 } else { kernel & 1 };
        let dm = if kernel & 16 != 0 {
            2
        } else {
            (kernel >> 1) & 1
        };
        let gq = SearchInput::new(x, gate_cut, gm == 2);
        let mut h = [0.; F];
        // Opposite members of the gate/up pair share the input digits.
        crate::split(&mut h, |start, ys| unsafe {
            for (j, dst) in ys.chunks_exact_mut(8).enumerate() {
                let row = start + 8 * j;
                if mask & (1 << (row / 32)) == 0 {
                    continue;
                }
                let a = search_dot(&layer.gate, ge, &gq, row, (1 << (D / 32)) - 1, gm);
                let b = search_dot(&layer.gate, ge, &gq, row + F, (1 << (D / 32)) - 1, gm);
                _mm256_storeu_ps(dst.as_mut_ptr(), gate8(a, b));
            }
        });
        let mask = if dynamic_keep < GROUPS {
            // Runtime salience. Keep the strongest activated blocks and only
            // visit their down-projection contributions.
            let energy: [f32; GROUPS] =
                std::array::from_fn(|j| h[32 * j..32 * j + 32].iter().map(|v| v * v).sum());
            let mut order: [usize; GROUPS] = std::array::from_fn(|j| j);
            order.sort_unstable_by(|&a, &b| energy[b].total_cmp(&energy[a]).then(a.cmp(&b)));
            order[..dynamic_keep].iter().fold(0, |a, &j| a | (1 << j))
        } else {
            mask
        };
        let dq = SearchInput::new(&h, down_cut, dm == 2);
        let mut y = [0.; D];
        crate::split(&mut y, |start, ys| unsafe {
            for (j, dst) in ys.chunks_exact_mut(8).enumerate() {
                let v = search_dot(&layer.down, de, &dq, start + 8 * j, mask, dm);
                _mm256_storeu_ps(dst.as_mut_ptr(), v);
            }
        });
        y
    }
}
