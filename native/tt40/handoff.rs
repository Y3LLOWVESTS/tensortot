// The six 112-byte blocks owned by each worker occupy 672 bytes. Add
// 32 bytes of end padding so adjacent writers cannot share a cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct Bundle([Digits; 6]);
type Bridge40 = [Bundle; 4];
const _: () =
    assert!(std::mem::size_of::<Digits>() == 112 && std::mem::size_of::<Bridge40>() == 2816);

#[inline(always)]
unsafe fn lift(s: [__m256i; 3], d: &Digits) -> __m256 {
    let value = |i: usize, bias| {
        _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_madd_epi16(s[i], _mm256_set1_epi16(1)),
            _mm256_set1_epi32(bias),
        ))
    };
    let a = _mm256_add_ps(
        value(0, d.high.bias),
        _mm256_mul_ps(value(1, d.low.bias), _mm256_set1_ps(1. / 254.)),
    );
    _mm256_add_ps(
        a,
        _mm256_mul_ps(value(2, d.tail.bias), _mm256_set1_ps(1. / 64516.)),
    )
}
// Evaluate two independent panels with each of the 24 input broadcasts.
// lo and hi select positions 0..15 and 16..31, respectively. A pair is
// bounded by 3840 and each widened half-sum by 30720 before centering.
#[inline(always)]
unsafe fn coupled(a: *const u8, b: *const u8, d: &Digits) -> [__m256; 2] {
    let mask = _mm256_set1_epi8(15);
    let mut s = [_mm256_setzero_si256(); 3];
    let mut t = s;
    for k in 0..4 {
        let wa = _mm256_loadu_si256(a.add(k * 32).cast());
        let wb = _mm256_loadu_si256(b.add(k * 32).cast());
        for (index, u, v) in [
            (k, wa, wb),
            (
                k + 4,
                _mm256_srli_epi16::<4>(wa),
                _mm256_srli_epi16::<4>(wb),
            ),
        ] {
            let x = _mm256_and_si256(u, mask);
            let y = _mm256_and_si256(v, mask);
            for (j, c) in [&d.high, &d.low, &d.tail].into_iter().enumerate() {
                let broadcast = _mm256_set1_epi32(c.q[index]);
                s[j] = _mm256_add_epi16(s[j], _mm256_maddubs_epi16(x, broadcast));
                t[j] = _mm256_add_epi16(t[j], _mm256_maddubs_epi16(y, broadcast));
            }
        }
    }
    [lift(s, d), lift(t, d)]
}
#[inline(always)]
unsafe fn calc8<const SHARE: bool>(gate: &Matrix, row: usize, input: &[Digits; 9]) -> __m256 {
    let mut a = _mm256_setzero_ps();
    let mut b = a;
    for (j, d) in input.iter().enumerate() {
        let i = row * 9 + j * 8;
        let h = i + F * 9;
        let p = gate.data.as_ptr().add(i * 16);
        let r = gate.data.as_ptr().add(h * 16);
        let [x, y] = if SHARE {
            coupled(p, r, d)
        } else {
            [dual_code::<3>(p, d), dual_code::<3>(r, d)]
        };
        let scale = |id| {
            _mm256_mul_ps(
                _mm256_loadu_ps(gate.scales.as_ptr().add(id)),
                _mm256_set1_ps(d.scale),
            )
        };
        a = _mm256_add_ps(a, _mm256_mul_ps(x, scale(i)));
        b = _mm256_add_ps(b, _mm256_mul_ps(y, scale(h)));
    }
    gate8(a, b)
}
#[inline]
fn produce<const SHARE: bool>(gate: &Matrix, u: &State, out: &mut Bridge40) {
    assert_eq!(gate.data.len(), 2 * F * 9 * 16);
    assert_eq!(gate.scales.len(), 2 * F * 9);
    let q: [Digits; 9] = std::array::from_fn(|b| quant::<3>(&u[b * 32..][..32]));
    crate::team::typed(out, |worker, s| {
        for (block, d) in s[0].0.iter_mut().enumerate() {
            let first = (worker * 6 + block) * 32;
            let mut hidden = [0.; 32];
            for k in 0..4 {
                unsafe {
                    _mm256_storeu_ps(
                        hidden.as_mut_ptr().add(k * 8),
                        calc8::<SHARE>(gate, first + 8 * k, &q),
                    );
                }
            }
            *d = quant::<3>(&hidden);
        }
    });
}
#[inline]
fn consume(down: &Matrix, ready: &Bridge40, x: &mut State) {
    assert_eq!(down.data.len(), D * 24 * 16);
    assert_eq!(down.scales.len(), D * 24);
    // The publication barrier is complete. Every output still uses all 24 blocks.
    crate::split(x, |start, part| unsafe {
        for (r, o) in part.chunks_exact_mut(8).enumerate() {
            let mut acc = _mm256_setzero_ps();
            let mut i = (start + r * 8) * 24;
            for b in ready {
                for q in &b.0 {
                    let value = dual_code::<3>(down.data.as_ptr().add(16 * i), q);
                    let scale = _mm256_mul_ps(
                        _mm256_loadu_ps(down.scales.as_ptr().add(i)),
                        _mm256_set1_ps(q.scale),
                    );
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(value, scale));
                    i += 8;
                }
            }
            _mm256_storeu_ps(
                o.as_mut_ptr(),
                _mm256_add_ps(_mm256_loadu_ps(o.as_ptr()), acc),
            );
        }
    });
}
#[inline]
fn ff_control(layer: &Layer, u: &State, x: &mut State) {
    let a = paired_gate::<3>(&layer.gate, u);
    let down = tandem::<3, D>(&layer.down, &a);
    for j in 0..D {
        x[j] += down[j]
    }
}
#[inline]
fn ff40<const M: usize>(layer: &Layer, u: &State, x: &mut State) {
    if M == 0 {
        return ff_control(layer, u, x);
    }
    let mut buf = Bridge40::default();
    if M == 1 {
        produce::<false>(&layer.gate, u, &mut buf)
    } else {
        produce::<true>(&layer.gate, u, &mut buf)
    }
    consume(&layer.down, &buf, x)
}
fn prepared_check(layer: &Layer, u: &State) {
    let a = paired_gate::<3>(&layer.gate, u);
    let mut buf = Bridge40::default();
    for mode in [1, 2] {
        if mode == 1 {
            produce::<false>(&layer.gate, u, &mut buf)
        } else {
            produce::<true>(&layer.gate, u, &mut buf)
        }
        for (j, g) in a.chunks_exact(32).enumerate() {
            let r = quant::<3>(g);
            let v = &buf[j / 6].0[j % 6];
            assert_eq!(
                v.scale.to_bits(),
                r.scale.to_bits(),
                "handoff scale block {j}"
            );
            for (s, t) in [(&r.high, &v.high), (&r.low, &v.low), (&r.tail, &v.tail)] {
                assert_eq!(s.q, t.q, "handoff digit block {j}");
                assert_eq!(s.bias, t.bias, "handoff bias block {j}");
            }
        }
    }
}
fn routed(kind: u8, layer: &Layer, u: &State, x: &mut State) {
    match kind {
        0 => ff40::<0>(layer, u, x),
        1 => ff40::<1>(layer, u, x),
        2 => ff40::<2>(layer, u, x),
        _ => unreachable!(),
    }
}
