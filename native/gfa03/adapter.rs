// Isolate model floating-point arithmetic. Reuse the existing AVX2/F16C
// single-position kernel verbatim, including its per-block rounding.
#[allow(dead_code)]
mod packed {
    include!("../glimmer04/main.rs");
    pub fn run(x: &[i8], src: &[Vec<u8>; 2], out: &mut [f32]) {
        assert_eq!(x.len(), super::WIDTH);
        let input = [Input {
            q: x.to_vec(),
            sums: crate::sums(x),
        }];
        for (y, row) in out
            .iter_mut()
            .zip(src.iter().flat_map(|v| v.chunks_exact(super::ROW)))
        {
            *y = unsafe { project::<1>(row, &input)[0] };
        }
    }
}
use crate::{
    codec::*,
    field::{self, Bank},
};
pub use packed::run;
use std::arch::x86_64::*;
pub fn apply<const P: usize, const AUDIT: bool>(
    x: &[i8],
    bank: &Bank,
    mut bytes: &[u8],
    raw: &[u8],
    out: &mut [f32],
) {
    assert!(P == 3 || P == 4);
    assert_eq!(x.len(), WIDTH);
    assert_eq!(out.len() % 16, 0);
    for (stripe, rows) in out.chunks_exact_mut(16).enumerate() {
        let mut y = [0f32; 16];
        for b in 0..BLOCKS {
            let hdr = take(&mut bytes, 256);
            let mut u = [0i32; 16];
            let mut v = [0i32; 16];
            for j in 0..8 {
                let idx = b * 8 + j;
                let dots = unsafe { field::dot::<P>(&mut bytes, bank, idx, x) };
                for r in 0..16 {
                    if AUDIT {
                        let row = &raw[stripe * STRIPE + r * ROW + b * 144..];
                        let expected: i32 = (0..32)
                            .map(|k| code(row, j, k) as i32 * x[idx * 32 + k] as i32)
                            .sum();
                        assert_eq!(
                            dots[r], expected,
                            "stripe {stripe} row {r} block {b} group {j}"
                        );
                    }
                    let h = &hdr[r * 16 + 4..];
                    let a = h[j % 4];
                    let z = h[4 + j % 4];
                    let extra = h[8 + j % 4];
                    let (scale, min) = if j < 4 {
                        (a & 63, z & 63)
                    } else {
                        (
                            (extra & 15) | ((a >> 6) << 4),
                            (extra >> 4) | ((z >> 6) << 4),
                        )
                    };
                    u[r] += i32::from(scale) * dots[r];
                    v[r] += i32::from(min) * bank.sums[idx];
                }
            }
            for r in 0..16 {
                let bits = i32::from_le_bytes(hdr[16 * r..][..4].try_into().unwrap());
                unsafe {
                    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
                    let d = _mm_cvtss_f32(dm);
                    let m = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
                    y[r] += d * u[r] as f32 - m * v[r] as f32;
                }
            }
        }
        rows.copy_from_slice(&y);
    }
    assert!(bytes.is_empty());
}
