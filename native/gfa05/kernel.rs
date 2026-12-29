// Keep the original packed projection as the independent timing and bitwise reference.
include!("../glimmer04/main.rs");
use crate::codec::{WIDTH, ROW, BLOCKS, code};

#[derive(Clone, Copy, Default)]
struct Slot {
    u: i32,
    v: i32,
    value: f32,
}
pub const CACHE: usize = 256 * BLOCKS * std::mem::size_of::<Slot>();
const LIMIT: usize = 8;
#[derive(Clone, Copy, Default)]
struct Change {
    count: usize,
    deltas: [(u8, i16); LIMIT],
}
fn changes(prev: &[i8], next: &[i8]) -> [Change; BLOCKS] {
    assert_eq!(next.len(), WIDTH);
    std::array::from_fn(|i| {
        let mut c = Change::default();
        if prev.is_empty() {
            c.count = LIMIT + 1;
            return c;
        }
        let at = i * 256;
        if prev[at..at+256] == next[at..at+256] { return c; }
        for k in 0..256 {
            let d = next[at+k] as i16 - prev[at+k] as i16;
            if d == 0 { continue; }
            c.count += 1;
            if c.count > LIMIT { break; }
            c.deltas[c.count-1] = (k as u8, d);
        }
        c
    })
}

// One 256-weight block. Loads stay inside a 144-byte block and a full WIDTH input.
#[inline(always)]
unsafe fn fresh(b: &[u8], i: usize, x: &Input) -> (i32,i32) {
    let mask = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut v = 0i32;
    for p in 0..4 {
        let bytes = _mm256_loadu_si256(b.as_ptr().add(16+32*p).cast());
        let low = _mm256_and_si256(bytes, mask);
        let high = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask);
        for (g,w) in [(2*p,low), (2*p+1,high)] {
            let (s,z) = scale_min(&b[4..16],g);
            let a = _mm256_loadu_si256(x.q.as_ptr().add(i*256+32*g).cast());
            let quads = _mm256_madd_epi16(_mm256_maddubs_epi16(w,a),ones);
            acc = _mm256_add_epi32(acc,_mm256_mullo_epi32(quads,_mm256_set1_epi32(s)));
            v += z*x.sums[8*i+g];
        }
    }
    (horizontal(acc),v)
}
#[inline(always)]
unsafe fn update(b: &[u8], i: usize, x: &Input, ch: &Change, slot: &mut Slot) {
    if ch.count == 0 { return; }
    if ch.count > LIMIT {
        (slot.u,slot.v) = fresh(b,i,x);
    } else {
        for &(k,d) in &ch.deltas[..ch.count] {
            let g = k as usize / 32;
            let q = code(b,g,k as usize % 32) as i32;
            let (s,z) = scale_min(&b[4..16],g);
            slot.u += s*q*i32::from(d);
            slot.v += z*i32::from(d);
        }
    }
    // Return to the model's rounding order only after the exact integer update.
    let bits = i32::from_le_bytes(b[..4].try_into().unwrap());
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    let d = _mm_cvtss_f32(dm);
    let m = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm,dm));
    slot.value = d * slot.u as f32 - m * slot.v as f32;
}
pub fn replay<const REUSE: bool>(raw: &crate::Pair, xs: &[Vec<i8>], out: &mut [f32]) {
    assert_eq!(out.len(), xs.len()*256);
    assert!(raw.iter().all(|a| a.len() == 128 * ROW));
    let mut cache = vec![Slot::default(); if REUSE {256*BLOCKS} else {0}];
    for (t,q) in xs.iter().enumerate() {
        assert_eq!(q.len(), WIDTH);
        let input = [Input { q: q.clone(), sums: crate::sums(q) }];
        let y = &mut out[t*256..][..256];
        let rows = raw.iter().flat_map(|s| s.chunks_exact(ROW));
        if !REUSE {
            for (dst,row) in y.iter_mut().zip(rows) {
                *dst = unsafe { project::<1>(row, &input)[0] };
            }
            continue;
        }
        let changes = changes(if t == 0 { &[] } else { &xs[t-1] },q);
        for (r,row) in rows.enumerate() {
            let mut total = 0f32;
            for (i,b) in row.chunks_exact(BLOCK).enumerate() {
                let slot = &mut cache[r*BLOCKS+i];
                unsafe { update(b,i,&input[0],&changes[i],slot); }
                total += slot.value;
            }
            y[r] = total;
        }
    }
}
pub fn stats(xs: &[Vec<i8>]) -> [usize; 4] {
    let mut counts = [0; 4];
    for pair in xs.windows(2) {
        counts[0] += pair[0].iter().zip(&pair[1]).filter(|(a,b)| a != b).count();
        for ch in changes(&pair[0], &pair[1]) {
            counts[if ch.count == 0 {1} else if ch.count <= LIMIT {2} else {3}] += 1;
        }
    }
    counts
}
