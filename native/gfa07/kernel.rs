include!("../gfa05/kernel.rs");
use crate::{Batch, N, ROWS};

#[derive(Default, Clone, Copy)]
struct Plan {
    full: [usize; N],
    nf: usize,
    sparse: [usize; N],
    ns: usize,
}

// Unpack each pair of groups once for every lane needing a full refresh.
// Caller has validated the checkpoint row length, feature bits and input width.
#[inline(always)]
unsafe fn refresh(b: &[u8], i: usize, inputs: &[Input; N], p: &Plan, slots: &mut [Slot; N]) {
    let mask = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_si256(); N];
    let mut mins = [0i32; N];
    for k in 0..4 {
        let bytes = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * k).cast());
        let low = _mm256_and_si256(bytes, mask);
        let high = _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask);
        for (g, w) in [(2 * k, low), (2 * k + 1, high)] {
            let (s, z) = scale_min(&b[4..16], g);
            let sc = _mm256_set1_epi32(s);
            for &l in &p.full[..p.nf] {
                let a = _mm256_loadu_si256(inputs[l].q.as_ptr().add(i * 256 + g * 32).cast());
                let q = _mm256_madd_epi16(_mm256_maddubs_epi16(w, a), ones);
                acc[l] = _mm256_add_epi32(acc[l], _mm256_mullo_epi32(q, sc));
                mins[l] += z * inputs[l].sums[i * 8 + g];
            }
        }
    }
    let bits = i32::from_le_bytes(b[..4].try_into().unwrap());
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    let d = _mm_cvtss_f32(dm);
    let m = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
    for &l in &p.full[..p.nf] {
        let u = horizontal(acc[l]);
        let v = mins[l];
        slots[l] = Slot {
            u,
            v,
            value: d * u as f32 - m * v as f32,
        };
    }
}

pub fn run<const MODE: usize>(raw: &crate::Pair, xs: &Batch, out: &mut [f32]) -> usize {
    let steps = xs[0].len();
    assert_eq!(out.len(), steps * N * ROWS);
    assert!(raw.iter().all(|v| v.len() == 128 * ROW));
    let blocks = ROWS * BLOCKS;
    if MODE == 0 || MODE == 2 {
        for (lane, y) in xs.iter().zip(out.chunks_exact_mut(steps * ROWS)) {
            if MODE == 0 {
                replay::<false>(raw, lane, y);
            } else {
                replay::<true>(raw, lane, y);
            }
        }
        return steps * N * blocks;
    }
    let mut cache = vec![[Slot::default(); N]; if MODE == 1 { 0 } else { blocks }];
    let mut valid = false;
    let mut visits = 0;
    for t in 0..steps {
        let inputs: [Input; N] = std::array::from_fn(|l| {
            let q = &xs[l][t];
            assert_eq!(q.len(), WIDTH);
            Input {
                q: q.clone(),
                sums: crate::sums(q),
            }
        });
        let mut plans = [Plan::default(); BLOCKS];
        let mut diff = [[Change::default(); BLOCKS]; N];
        let mut active = 0;
        let mut full = 0;
        if MODE != 1 {
            for l in 0..N {
                diff[l] = changes(if valid { &xs[l][t - 1] } else { &[] }, &xs[l][t]);
                for (i, p) in plans.iter_mut().enumerate() {
                    match diff[l][i].count {
                        0 => (),
                        1..=LIMIT => {
                            p.sparse[p.ns] = l;
                            p.ns += 1;
                        }
                        _ => {
                            p.full[p.nf] = l;
                            p.nf += 1;
                            full += 1;
                        }
                    }
                }
            }
            active = plans.iter().filter(|p| p.nf + p.ns > 0).count();
        }
        // Keep the first cold cache. A dense bypass invalidates all slots.
        // Re-enter through a complete cache build on the next step.
        let bypass = MODE == 1 || (MODE == 4 && valid && full * 10 >= 9 * N * BLOCKS);
        visits += if bypass { blocks } else { active * ROWS };
        for (r, row) in raw.iter().flat_map(|v| v.chunks_exact(ROW)).enumerate() {
            let y = if bypass {
                unsafe { project::<N>(row, &inputs) }
            } else {
                let mut total = [0f32; N];
                for (i, p) in plans.iter().enumerate() {
                    let slots = &mut cache[r * BLOCKS + i];
                    if p.nf + p.ns > 0 {
                        let b = &row[i * BLOCK..][..BLOCK];
                        if p.nf > 0 {
                            unsafe { refresh(b, i, &inputs, p, slots) }
                        }
                        for &l in &p.sparse[..p.ns] {
                            unsafe { update(b, i, &inputs[l], &diff[l][i], &mut slots[l]) }
                        }
                    }
                    for l in 0..N {
                        total[l] += slots[l].value;
                    }
                }
                total
            };
            for l in 0..N {
                out[(l * steps + t) * ROWS + r] = y[l];
            }
        }
        valid = !bypass;
    }
    visits
}
