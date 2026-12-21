// Full16 stores two byte tables for floor(P/2). Half8 stores the first
// eight signed P values and forms the opposite half in registers.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Ink35<const B: usize>([u8; B]);
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Table35<const B: usize> {
    entries: [[Ink35<B>; 3]; 8],
    offset: [i32; 3],
    scale: f32,
}
type Tables35<const B: usize> = [Table35<B>; B35];
type Input35 = [Digits; B35];
#[derive(Clone, Copy, PartialEq)]
enum Builder35 {
    Gray,
    Parallel,
}
impl Builder35 {
    fn label(self) -> &'static str {
        match self {
            Self::Gray => "gray",
            Self::Parallel => "parallel",
        }
    }
}
fn direct35(x: [i8; 4], m: usize) -> i16 {
    x.into_iter()
        .enumerate()
        .map(|(i, v)| {
            if m & (1 << i) != 0 {
                i16::from(v)
            } else {
                -i16::from(v)
            }
        })
        .sum()
}
fn gray35(x: [i8; 4]) -> [i16; 8] {
    let mut p = [0i16; 8];
    p[0] = -x.iter().map(|v| i16::from(*v)).sum::<i16>();
    let mut prev = 0;
    for t in 1usize..8 {
        let m = t ^ (t >> 1);
        let flip = prev ^ m;
        debug_assert_eq!(flip.count_ones(), 1);
        let step = 2 * i16::from(x[flip.trailing_zeros() as usize]);
        p[m] = p[prev] + if m & flip != 0 { step } else { -step };
        prev = m;
    }
    p
}
#[inline(always)]
unsafe fn parallel35(word: i32) -> __m128i {
    // All combinations of signs for the first three coordinates.
    let x = _mm_cvtepi8_epi16(_mm_cvtsi32_si128(word));
    let a = _mm_shuffle_epi8(x, _mm_set1_epi16(0x0100));
    let b = _mm_shuffle_epi8(x, _mm_set1_epi16(0x0302));
    let c = _mm_shuffle_epi8(x, _mm_set1_epi16(0x0504));
    let d = _mm_shuffle_epi8(x, _mm_set1_epi16(0x0706));
    let ab = _mm_add_epi16(
        _mm_sign_epi16(a, _mm_setr_epi16(-1, 1, -1, 1, -1, 1, -1, 1)),
        _mm_sign_epi16(b, _mm_setr_epi16(-1, -1, 1, 1, -1, -1, 1, 1)),
    );
    let cd = _mm_sub_epi16(
        _mm_sign_epi16(c, _mm_setr_epi16(-1, -1, -1, -1, 1, 1, 1, 1)),
        d,
    );
    _mm_add_epi16(ab, cd)
}
#[inline(always)]
unsafe fn expand_palette35(p: __m128i) -> [__m128i; 2] {
    // P(15-m) = -P(m), then arithmetic right shift, including negative odds.
    // Physical address 8+j holds the logical complement of j.
    let opp = _mm_sub_epi16(_mm_setzero_si128(), p);
    let l = _mm_srai_epi16::<1>(p);
    let h = _mm_srai_epi16::<1>(opp);
    let mask = _mm_set1_epi16(255);
    [
        _mm_packus_epi16(_mm_and_si128(l, mask), _mm_and_si128(h, mask)),
        _mm_packs_epi16(_mm_srai_epi16::<8>(l), _mm_srai_epi16::<8>(h)),
    ]
}
#[inline(always)]
unsafe fn ink35<const B: usize, const GRAY: bool>(word: i32) -> Ink35<B> {
    assert!(B == 16 || B == 32);
    let p = if GRAY {
        let a = gray35(word.to_le_bytes().map(|v| v as i8));
        _mm_loadu_si128(a.as_ptr().cast())
    } else {
        parallel35(word)
    };
    let mut o = Ink35([0; B]);
    if B == 16 {
        _mm_store_si128(o.0.as_mut_ptr().cast(), p);
    } else {
        let [lo, hi] = expand_palette35(p);
        _mm_store_si128(o.0.as_mut_ptr().cast(), lo);
        _mm_store_si128(o.0.as_mut_ptr().add(16).cast(), hi);
    }
    o
}
#[inline(always)]
unsafe fn read_ink35<const B: usize>(p: &Ink35<B>) -> [__m128i; 2] {
    assert!(B == 16 || B == 32);
    let a = _mm_load_si128(p.0.as_ptr().cast());
    if B == 16 {
        expand_palette35(a)
    } else {
        [a, _mm_load_si128(p.0.as_ptr().add(16).cast())]
    }
}
// All masks in a quartet share the same parity r=S mod 2. After
// replacing P by floor(P/2) the correction is (15*r-S)/2 exactly.
#[inline(always)]
fn offset35(c: &Code) -> i32 {
    let odd =
        c.q.iter()
            .map(|&x| {
                let v = x ^ (x >> 16);
                (v ^ (v >> 8)) & 1
            })
            .sum::<i32>();
    (15 * odd - c.bias / 8) / 2
}
#[inline]
fn build35<const B: usize, const GRAY: bool>(d: &Input35) -> Tables35<B> {
    std::array::from_fn(|i| {
        let x = &d[i];
        let channels = [&x.high, &x.low, &x.tail];
        Table35 {
            entries: std::array::from_fn(|g| {
                std::array::from_fn(|ch| unsafe { ink35::<B, GRAY>(channels[ch].q[g]) })
            }),
            offset: channels.map(offset35),
            scale: x.scale,
        }
    })
}
#[inline]
fn construct35<const B: usize>(d: &Input35, builder: Builder35) -> Tables35<B> {
    match builder {
        Builder35::Parallel => build35::<B, false>(d),
        Builder35::Gray => build35::<B, true>(d),
    }
}
